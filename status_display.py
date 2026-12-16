#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Live status dashboard for the multi-agent optimization framework.

Reads workspace journal files to display a clear-and-redraw status view.

Standalone usage:
    python status_display.py tasks/fft_gpu/workspaces/
    python status_display.py --refresh 5 tasks/fft_gpu/workspaces/
"""

import argparse
import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

from leaderboard import format_model_id


# ---------------------------------------------------------------------------
# Journal parsing
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"^\[[\d\- :]+\].*?\]\s*\[(\w+)\]\s*(.*)")
_RESULT_RE = re.compile(r"^\[[\d\- :]+\].*?(?:→|->)\s*(.*)")
_SUCCESS_METRIC_RE = re.compile(r'SUCCESS,\s*(-?[\d.]+(?:[eE][+-]?\d+)?)')
_INIT_TIME_RE = re.compile(r"^\[([\d\- :]+)\]")


def _read_agent_model(ws_dir: str) -> dict:
    """Read the producing model block from a worker's agent_config.json.

    agent_wrappers writes agent_config.json (with the resolved ``model``
    block) into each worker's log dir at launch, so no separate attribution
    file is needed. Returns {} when absent or unreadable.
    """
    cfg_path = os.path.join(ws_dir, "agent_config.json")
    if not os.path.isfile(cfg_path):
        return {}
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            model = json.load(f).get("model", {})
        return model if isinstance(model, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def scan_workspace(ws_dir: str, higher_is_better: bool = False) -> dict:
    """Read a workspace's journal.txt and extract current status."""
    ws_id = os.path.basename(ws_dir)
    journal = os.path.join(ws_dir, "journal.txt")
    has_result = os.path.isfile(os.path.join(ws_dir, "result.json"))

    info = {
        "workspace_id": ws_id,
        "state": "starting",
        "state_detail": "",
        "eval_count": 0,
        "best_metric": None,
        "has_result": has_result,
        "start_time": None,
        "model": _read_agent_model(ws_dir),
    }

    if not os.path.isfile(journal):
        info["state"] = "no journal"
        return info

    try:
        with open(journal, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        info["state"] = "read error"
        return info

    for line in lines:
        line = line.rstrip()
        if not line:
            continue

        if info["start_time"] is None:
            m = _INIT_TIME_RE.match(line)
            if m and "[INIT]" in line:
                info["start_time"] = m.group(1)

        if "[MCP] run_evaluation" in line:
            info["eval_count"] += 1

        sm = _SUCCESS_METRIC_RE.search(line)
        if sm:
            try:
                metric = float(sm.group(1))
            except ValueError:
                continue
            if math.isnan(metric) or math.isinf(metric):
                continue
            if info["best_metric"] is None:
                info["best_metric"] = metric
            elif higher_is_better and metric > info["best_metric"]:
                info["best_metric"] = metric
            elif not higher_is_better and metric < info["best_metric"]:
                info["best_metric"] = metric

    last_event = ""
    for line in reversed(lines):
        line = line.rstrip()
        if not line or line.startswith("#") or re.fullmatch(r"=+", line):
            continue
        last_event = line
        break

    if not last_event:
        return info

    tag_match = _TAG_RE.match(last_event)
    result_match = _RESULT_RE.match(last_event)

    if tag_match:
        tag = tag_match.group(1)
        detail = tag_match.group(2).strip()
        if tag == "INIT":
            info["state"] = "starting"
            info["state_detail"] = detail[:60]
        elif tag == "THINK":
            info["state"] = "thinking"
            paren_end = detail.find(")")
            info["state_detail"] = detail[paren_end + 2:paren_end + 50] if paren_end >= 0 else detail[:50]
        elif tag == "TOOL":
            info["state"] = "tool"
            info["state_detail"] = detail[:50]
        elif tag == "MCP":
            info["state"] = "evaluating"
            info["state_detail"] = detail[:50]
        elif tag == "TEXT":
            info["state"] = "responding"
            info["state_detail"] = detail[:50]
        elif tag == "DONE":
            info["state"] = "done"
            info["state_detail"] = detail[:50]
        elif tag == "COMPACT":
            info["state"] = "compacting"
            info["state_detail"] = detail[:50]
        elif tag == "ERROR":
            info["state"] = "error"
            info["state_detail"] = detail[:50]
        elif tag == "TASK":
            info["state"] = "subagent"
            info["state_detail"] = detail[:50]
        elif tag == "TURN":
            info["state"] = "working"
            info["state_detail"] = detail[:50]
        elif tag == "RETRY":
            info["state"] = "retrying"
            info["state_detail"] = detail[:50]
        elif tag == "WRAPUP":
            info["state"] = "wrapup"
            info["state_detail"] = ""
        elif tag in ("PROMPT", "UNKNOWN"):
            info["state"] = "working"
            info["state_detail"] = ""
        else:
            info["state"] = tag.lower()
            info["state_detail"] = detail[:50]
    elif result_match:
        result_text = result_match.group(1).strip()
        if "SUCCESS" in result_text:
            info["state"] = "eval ok"
        elif "FAILURE" in result_text:
            info["state"] = "eval fail"
        else:
            info["state"] = "result"
        info["state_detail"] = result_text[:50]

    return info


def scan_generation(workspace_path: str, gen_prefix: str,
                    higher_is_better: bool = False) -> list[dict]:
    """Scan all workspaces matching a generation prefix."""
    results = []
    ws_path = Path(workspace_path)
    for d in sorted(ws_path.iterdir()):
        if d.is_dir() and d.name.startswith(gen_prefix):
            results.append(scan_workspace(str(d), higher_is_better=higher_is_better))
    return results


def read_ideas(workspace_path: str) -> dict[str, str]:
    """Read cluster descriptions from leaderboard.json."""
    lb_path = os.path.join(workspace_path, "leaderboard.json")
    if not os.path.isfile(lb_path):
        return {}
    try:
        with open(lb_path, "r") as f:
            data = json.load(f)
        return data.get("cluster_descriptions", {})
    except (json.JSONDecodeError, OSError):
        return {}


def read_leaderboard_meta(workspace_path: str, gen_prefix: str = "") -> dict:
    """Read higher_is_better and cluster map from leaderboard.json.

    For completed candidates the cluster comes directly from the leaderboard.
    For the current generation (matching gen_prefix) whose candidates haven't
    been evaluated yet, the cluster is inferred from the orchestrator's
    round-robin assignment pattern over the cluster IDs that have descriptions
    but no candidates.
    """
    lb_path = os.path.join(workspace_path, "leaderboard.json")
    if not os.path.isfile(lb_path):
        return {"higher_is_better": False, "cluster_map": {}}
    try:
        with open(lb_path, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"higher_is_better": False, "cluster_map": {}}

    higher_is_better = data.get("higher_is_better", False)
    clusters = data.get("clusters", {})
    cluster_map: dict[str, int] = {}

    populated_cluster_ids: set[int] = set()
    for cluster_id_str, candidates in clusters.items():
        try:
            cluster_id = int(cluster_id_str)
        except (ValueError, TypeError):
            continue
        for c in candidates:
            ws_id = c.get("workspace_id", "")
            if ws_id:
                cluster_map[ws_id] = cluster_id
                populated_cluster_ids.add(cluster_id)

    if gen_prefix:
        all_desc_ids = set()
        for k in data.get("cluster_descriptions", {}):
            try:
                all_desc_ids.add(int(k))
            except (ValueError, TypeError):
                pass
        empty_ids = sorted(all_desc_ids - populated_cluster_ids)

        if empty_ids:
            ws_path = Path(workspace_path)
            gen_dirs = sorted(
                d.name for d in ws_path.iterdir()
                if d.is_dir() and d.name.startswith(gen_prefix)
            )
            for i, ws_name in enumerate(gen_dirs):
                if ws_name not in cluster_map:
                    cluster_map[ws_name] = empty_ids[i % len(empty_ids)]

    return {"higher_is_better": higher_is_better, "cluster_map": cluster_map}


def read_overall_best(workspace_path: str, higher_is_better: bool = False) -> tuple:
    """Read best metric from leaderboard.json. Returns (metric, workspace_id) or (None, None)."""
    lb_path = os.path.join(workspace_path, "leaderboard.json")
    if not os.path.isfile(lb_path):
        return None, None
    try:
        with open(lb_path, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None, None

    best_metric = None
    best_ws = None
    for cluster_candidates in data.get("clusters", {}).values():
        for c in cluster_candidates:
            if not c.get("success", False):
                continue
            m = c.get("metric")
            if m is None:
                continue
            if isinstance(m, float) and (math.isinf(m) or math.isnan(m)):
                continue
            if best_metric is None:
                best_metric = m
                best_ws = c.get("workspace_id", "")
            elif higher_is_better and m > best_metric:
                best_metric = m
                best_ws = c.get("workspace_id", "")
            elif not higher_is_better and m < best_metric:
                best_metric = m
                best_ws = c.get("workspace_id", "")

    return best_metric, best_ws


def detect_latest_generation(workspace_path: str) -> str | None:
    """Find the latest generation prefix from workspace directories."""
    ws_path = Path(workspace_path)
    if not ws_path.is_dir():
        return None
    gen_prefixes = set()
    for d in ws_path.iterdir():
        m = re.match(r"gen(\d+)-", d.name)
        if d.is_dir() and m:
            gen_prefixes.add((int(m.group(1)), m.group(0)))
    if not gen_prefixes:
        return None
    return max(gen_prefixes, key=lambda x: x[0])[1]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_STATE_SYMBOLS = {
    "starting": ".",
    "thinking": "~",
    "tool": "T",
    "evaluating": "E",
    "eval ok": "+",
    "eval fail": "!",
    "responding": "R",
    "wrapup": "W",
    "done": "D",
    "working": ".",
    "no journal": "?",
    "read error": "?",
    "result": ".",
    "compacting": "C",
    "error": "X",
    "subagent": "S",
    "retrying": "r",
}


_MODEL_COL_WIDTH = 18


def _format_metric(value: float | None) -> str:
    if value is None:
        return "--"
    if abs(value) >= 1000:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def render_status(
    gen_number: int,
    workspaces: list[dict],
    ideas: dict[str, str],
    overall_best: tuple,
    cluster_map: dict[str, int] | None = None,
    elapsed_seconds: float = 0,
    timeout_seconds: float = 0,
    terminal_width: int = 120,
    higher_is_better: bool = False,
) -> str:
    """Format the status display as a string."""
    lines: list[str] = []
    sep = "=" * min(terminal_width, 80)

    done_count = sum(1 for w in workspaces if w["state"] == "done" or w["has_result"])
    total = len(workspaces)

    elapsed_m = int(elapsed_seconds // 60)
    remaining_m = max(0, int((timeout_seconds - elapsed_seconds) // 60)) if timeout_seconds > 0 else 0
    time_str = f"{elapsed_m}m elapsed"
    if timeout_seconds > 0:
        time_str += f" | {remaining_m}m remaining"

    lines.append(sep)
    lines.append(f"Generation {gen_number} | {time_str} | {done_count}/{total} done")
    lines.append(sep)

    # Only show ideas used by this generation's workers
    cmap = cluster_map or {}
    current_ws_ids = {w["workspace_id"] for w in workspaces}
    active_cluster_ids = {str(cid) for ws_id, cid in cmap.items() if ws_id in current_ws_ids}
    gen_ideas = {k: v for k, v in ideas.items() if k in active_cluster_ids} if active_cluster_ids else ideas

    if gen_ideas:
        lines.append("")
        lines.append("Ideas:")
        for cid in sorted(gen_ideas.keys(), key=lambda k: int(k) if k.isdigit() else k):
            desc = gen_ideas[cid]
            max_desc = max(20, terminal_width - 10)
            if len(desc) > max_desc:
                desc = desc[:max_desc - 3] + "..."
            lines.append(f"  [{cid}] {desc}")

    lines.append("")
    lines.append("Workers:")
    mw = _MODEL_COL_WIDTH
    header = f"  {'ID':<14} {'Idea':>4}  {'Model':<{mw}}  {'Evals':>5}  {'Best':>8}  State"
    lines.append(header)
    lines.append(
        f"  {'-'*14} {'----':>4}  {'-'*mw}  {'-----':>5}  {'--------':>8}  {'-----'}"
    )

    gen_best_metric = None
    gen_best_ws = None
    model_counts: dict[str, int] = {}

    for w in workspaces:
        ws_id = w["workspace_id"]
        idea = str(cmap.get(ws_id, "?"))
        model_id = format_model_id(w.get("model", {}))
        model_counts[model_id] = model_counts.get(model_id, 0) + 1
        model_col = model_id if len(model_id) <= mw else model_id[:mw - 3] + "..."
        eval_count = w["eval_count"]
        best = _format_metric(w["best_metric"])
        sym = _STATE_SYMBOLS.get(w["state"], "?")
        detail = w["state_detail"]
        if w["state"] == "done":
            state_str = "[DONE]"
        elif w["state"] == "wrapup":
            state_str = "[WRAPUP]"
        elif w["state"] == "error":
            state_str = f"[X] {detail}"
        elif w["state"] == "compacting":
            state_str = "[C] compacting context..."
        elif w["state"] == "subagent":
            state_str = f"[S] {detail}"
        else:
            state_str = f"[{sym}] {detail}"

        max_state = max(10, terminal_width - 45 - (mw + 2))
        if len(state_str) > max_state:
            state_str = state_str[:max_state - 3] + "..."

        lines.append(
            f"  {ws_id:<14} {idea:>4}  {model_col:<{mw}}  "
            f"{eval_count:>5}  {best:>8}  {state_str}"
        )

        if w["best_metric"] is not None:
            if gen_best_metric is None:
                gen_best_metric = w["best_metric"]
                gen_best_ws = ws_id
            elif higher_is_better and w["best_metric"] > gen_best_metric:
                gen_best_metric = w["best_metric"]
                gen_best_ws = ws_id
            elif not higher_is_better and w["best_metric"] < gen_best_metric:
                gen_best_metric = w["best_metric"]
                gen_best_ws = ws_id

    lines.append("")
    if model_counts:
        dist = ", ".join(f"{mid} x{n}" for mid, n in model_counts.items())
        lines.append(f"Models: {dist}")
    gen_best_str = f"{_format_metric(gen_best_metric)} ({gen_best_ws})" if gen_best_metric is not None else "--"
    overall_metric, overall_ws = overall_best
    overall_str = f"{_format_metric(overall_metric)} ({overall_ws})" if overall_metric is not None else "--"
    lines.append(f"Gen best: {gen_best_str}  |  Overall best: {overall_str}")
    lines.append(sep)

    return "\n".join(lines)


def clear_and_draw(text: str) -> None:
    """Clear terminal and print the status text."""
    print("\033[2J\033[H" + text, flush=True)


# ---------------------------------------------------------------------------
# StatusDisplay -- daemon thread for embedded use
# ---------------------------------------------------------------------------

class StatusDisplay:
    """Periodically redraws the status display by reading journal files."""

    def __init__(self, refresh_interval: float = 2.0):
        self._refresh = refresh_interval
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._workspace_path: str = ""
        self._gen_prefix: str = ""
        self._gen_number: int = 0
        self._start_time: float = 0
        self._timeout: float = 0
        self._ideas: dict[str, str] = {}
        self._cluster_map: dict[str, int] = {}
        self._higher_is_better: bool = False

    def start(
        self,
        workspace_path: str,
        gen_prefix: str,
        gen_number: int = 0,
        timeout: float = 0,
        ideas: dict[str, str] | None = None,
        cluster_map: dict[str, int] | None = None,
        higher_is_better: bool = False,
    ) -> None:
        if self._thread is not None and self._thread.is_alive():
            self.stop()
        self._workspace_path = workspace_path
        self._gen_prefix = gen_prefix
        self._gen_number = gen_number
        self._start_time = time.time()
        self._timeout = timeout
        self._ideas = ideas or {}
        self._cluster_map = cluster_map or {}
        self._higher_is_better = higher_is_better
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        print("\033[2J\033[H", end="", flush=True)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._draw()
            except Exception:
                pass
            self._stop_event.wait(self._refresh)

    def _draw(self) -> None:
        workspaces = scan_generation(
            self._workspace_path, self._gen_prefix,
            higher_is_better=self._higher_is_better,
        )
        if not workspaces:
            return

        meta = read_leaderboard_meta(self._workspace_path, gen_prefix=self._gen_prefix)
        hib = meta["higher_is_better"]
        cmap = self._cluster_map or meta["cluster_map"]

        ideas = self._ideas or read_ideas(self._workspace_path)
        overall_best = read_overall_best(self._workspace_path, higher_is_better=hib)
        elapsed = time.time() - self._start_time
        tw = shutil.get_terminal_size((120, 40)).columns
        text = render_status(
            self._gen_number, workspaces, ideas, overall_best,
            cluster_map=cmap,
            elapsed_seconds=elapsed, timeout_seconds=self._timeout,
            terminal_width=tw,
            higher_is_better=hib,
        )
        clear_and_draw(text)


# ---------------------------------------------------------------------------
# Standalone main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Live status dashboard for the multi-agent optimization framework."
    )
    parser.add_argument("workspace", help="Path to the workspaces directory")
    parser.add_argument("--refresh", type=float, default=2.0, help="Refresh interval in seconds (default: 2)")
    parser.add_argument("--gen", type=str, default=None, help="Generation prefix to monitor (e.g. gen00-). Auto-detects if omitted.")
    args = parser.parse_args()

    workspace_path = os.path.abspath(args.workspace)
    if not os.path.isdir(workspace_path):
        print(f"Error: {workspace_path} is not a directory")
        return

    fixed_gen = args.gen
    start_time = time.time()

    try:
        while True:
            gen_prefix = fixed_gen or detect_latest_generation(workspace_path)
            tw = shutil.get_terminal_size((120, 40)).columns
            sep = "=" * min(tw, 80)

            if gen_prefix is None:
                clear_and_draw(
                    f"{sep}\n"
                    f"Waiting for workers to start...\n"
                    f"Monitoring: {workspace_path}\n"
                    f"{sep}"
                )
                time.sleep(args.refresh)
                continue

            gen_number = int(m.group()) if (m := re.search(r"\d+", gen_prefix)) else 0

            meta = read_leaderboard_meta(workspace_path, gen_prefix=gen_prefix)
            higher_is_better = meta["higher_is_better"]
            cluster_map = meta["cluster_map"]

            workspaces = scan_generation(
                workspace_path, gen_prefix,
                higher_is_better=higher_is_better,
            )

            if not workspaces:
                clear_and_draw(
                    f"{sep}\n"
                    f"Generation {gen_number} | Waiting for workspace directories...\n"
                    f"Monitoring: {workspace_path}\n"
                    f"{sep}"
                )
                time.sleep(args.refresh)
                continue

            ideas = read_ideas(workspace_path)
            overall_best = read_overall_best(workspace_path, higher_is_better=higher_is_better)
            elapsed = time.time() - start_time
            text = render_status(
                gen_number, workspaces, ideas, overall_best,
                cluster_map=cluster_map,
                elapsed_seconds=elapsed,
                terminal_width=tw,
                higher_is_better=higher_is_better,
            )
            clear_and_draw(text)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        print("\033[2J\033[H", end="")
        print("Stopped.")


if __name__ == "__main__":
    main()
