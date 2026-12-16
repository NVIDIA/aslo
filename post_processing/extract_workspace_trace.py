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

"""Convert worker journal.txt files into a Chrome JSON trace for Perfetto UI.

Usage:
    python extract_workspace_trace.py tasks/fft_gpu/workspaces/
    python extract_workspace_trace.py tasks/fft_gpu/workspaces/ -o trace.json
    python extract_workspace_trace.py tasks/fft_gpu/workspaces/ --gen gen00-
"""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path


_TAG_RE = re.compile(r"^\[[\d\- :]+\].*?\]\s*\[(\w+)\]\s*(.*)")
_RESULT_RE = re.compile(r"^\[[\d\- :]+\].*?(?:→|->)\s*(.*)")
_TS_RE = re.compile(r"^\[([\d\- :]+)\]")
_SUCCESS_METRIC_RE = re.compile(r"SUCCESS,\s*(-?[\d.]+(?:[eE][+-]?\d+)?)")
_THINK_CHARS_RE = re.compile(r"\((\d+) chars?\)")

_INSTANT_TAGS = {"INIT", "DONE", "ERROR", "RETRY", "WRAPUP", "INTERRUPT"}
_DURATION_BACKWARD_TAGS = {"THINK", "COMPACT", "COMPACT_SUMMARY"}
_TOOL_TAGS = {"TOOL", "MCP"}
_SKIP_TAGS = {"CONTROL_REQ", "CONTROL_RSP", "PROMPT", "UNKNOWN"}

_CNAME = {
    "think": "rail_response",           # blue
    "tool": "good",                     # dark green
    "eval": "rail_load",                # teal-green
    "wait": "thread_state_sleeping",    # light gray
    "retry": "cq_build_failed",         # light red
    "text": "rail_idle",                # amber
    "compact": "generic_work",          # gray
    "subagent": "thread_state_runnable",  # blue-gray
    "lifecycle": "thread_state_running",  # light green
    "error": "terrible",                # dark red
}


def _ts_to_us(ts_str: str) -> int | None:
    """Parse 'YYYY-MM-DD HH:MM:SS' to epoch microseconds."""
    ts_str = ts_str.strip()
    if not ts_str:
        return None
    try:
        dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
        return int(dt.timestamp() * 1_000_000)
    except ValueError:
        return None


def _parse_journal(journal_path: str) -> list[tuple[int, str, str]]:
    """Parse a journal.txt into (timestamp_us, tag, detail) tuples.

    Result arrow lines get tag="RESULT".
    """
    events: list[tuple[int, str, str]] = []
    try:
        with open(journal_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return events

    for line in lines:
        line = line.rstrip()
        if not line or line.startswith("#") or re.fullmatch(r"=+", line):
            continue

        ts_match = _TS_RE.match(line)
        if not ts_match:
            continue
        ts = _ts_to_us(ts_match.group(1))
        if ts is None:
            continue

        tag_match = _TAG_RE.match(line)
        result_match = _RESULT_RE.match(line)

        if tag_match:
            tag = tag_match.group(1)
            detail = tag_match.group(2).strip()
            events.append((ts, tag, detail))
        elif result_match:
            detail = result_match.group(1).strip()
            events.append((ts, "RESULT", detail))

    return events


def _extract_tool_name(detail: str) -> str:
    """Extract a short tool name from TOOL/MCP detail text."""
    for prefix in ("Shell: ", "Read: ", "Write: ", "Edit: ", "Glob(", "Grep("):
        if detail.startswith(prefix):
            name = prefix.rstrip("(: ")
            suffix = detail[len(prefix):].split("\n")[0][:40]
            return f"{name}: {suffix}" if suffix else name

    colon = detail.find(":")
    if 0 < colon < 30:
        return detail[:colon].strip()
    return detail[:40] if detail else "tool"


def _ev(base: dict, cat: str) -> dict:
    """Attach cname to a trace event based on its category."""
    cname = _CNAME.get(cat)
    if cname:
        base["cname"] = cname
    return base


def _emit_api_wait(trace, pid, tid, start_ts, end_ts, retry_count):
    """Emit an API wait block with retry info baked into the name."""
    if start_ts is None or start_ts >= end_ts:
        return
    if retry_count > 0:
        name = f"api ({retry_count} retries)"
        args = {"retries": retry_count}
        cat = "retry"
    else:
        name = "api"
        args = {}
        cat = "wait"
    trace.append(_ev({
        "ph": "X",
        "pid": pid, "tid": tid,
        "ts": start_ts, "dur": end_ts - start_ts,
        "name": name, "cat": cat,
        "args": args,
    }, cat))


def _worker_events(
    events: list[tuple[int, str, str]],
    pid: int,
    tid: int,
) -> list[dict]:
    """Convert parsed journal events into Chrome trace events."""
    trace: list[dict] = []
    last_completed_ts: int | None = None
    pending_tool: tuple[int, str, str] | None = None
    retry_count: int = 0

    for ts, tag, detail in events:
        if tag in _SKIP_TAGS:
            continue

        if tag == "INIT":
            trace.append(_ev({
                "ph": "I", "s": "t",
                "pid": pid, "tid": tid, "ts": ts,
                "name": "init", "cat": "lifecycle",
                "args": {"detail": detail[:80]},
            }, "lifecycle"))
            last_completed_ts = ts
            retry_count = 0
            continue

        if tag in ("DONE", "WRAPUP", "INTERRUPT"):
            _emit_api_wait(trace, pid, tid, last_completed_ts, ts, retry_count)
            retry_count = 0
            trace.append(_ev({
                "ph": "I", "s": "t",
                "pid": pid, "tid": tid, "ts": ts,
                "name": tag.lower(), "cat": "lifecycle",
                "args": {"detail": detail[:80]},
            }, "lifecycle"))
            last_completed_ts = ts
            continue

        if tag == "ERROR":
            trace.append(_ev({
                "ph": "I", "s": "t",
                "pid": pid, "tid": tid, "ts": ts,
                "name": "error", "cat": "lifecycle",
                "args": {"detail": detail[:120]},
            }, "error"))
            continue

        if tag == "RETRY":
            retry_count += 1
            trace.append(_ev({
                "ph": "I", "s": "t",
                "pid": pid, "tid": tid, "ts": ts,
                "name": "retry", "cat": "retry",
                "args": {"detail": detail[:80], "attempt": retry_count},
            }, "retry"))
            continue

        if tag in _TOOL_TAGS:
            if pending_tool is not None and last_completed_ts is not None:
                pt_ts = pending_tool[0]
                _emit_api_wait(trace, pid, tid, last_completed_ts, pt_ts, retry_count)
                retry_count = 0
                last_completed_ts = pt_ts

            pending_tool = (ts, tag, detail)
            continue

        if tag == "RESULT":
            if pending_tool is not None:
                pt_ts, pt_tag, pt_detail = pending_tool
                tool_name = _extract_tool_name(pt_detail)
                cat = "eval" if pt_tag == "MCP" else "tool"
                dur = max(1, ts - pt_ts)
                trace.append(_ev({
                    "ph": "X",
                    "pid": pid, "tid": tid,
                    "ts": pt_ts, "dur": dur,
                    "name": tool_name, "cat": cat,
                    "args": {"result": detail[:120]},
                }, cat))
                pending_tool = None

            

            last_completed_ts = ts
            retry_count = 0
            continue

        if tag == "THINK":
            if last_completed_ts is not None and last_completed_ts < ts:
                if retry_count > 0:
                    _emit_api_wait(trace, pid, tid, last_completed_ts, ts, retry_count)
                else:
                    trace.append(_ev({
                        "ph": "X",
                        "pid": pid, "tid": tid,
                        "ts": last_completed_ts,
                        "dur": ts - last_completed_ts,
                        "name": "think", "cat": "think",
                        "args": _think_args(detail),
                    }, "think"))
            retry_count = 0
            last_completed_ts = ts
            continue

        if tag in ("COMPACT", "COMPACT_SUMMARY"):
            if last_completed_ts is not None and last_completed_ts < ts:
                trace.append(_ev({
                    "ph": "X",
                    "pid": pid, "tid": tid,
                    "ts": last_completed_ts,
                    "dur": ts - last_completed_ts,
                    "name": "compact", "cat": "compact",
                    "args": {"detail": detail[:80]},
                }, "compact"))
            last_completed_ts = ts
            retry_count = 0
            continue

        if tag == "TEXT":
            if pending_tool is not None:
                pending_tool = None
            _emit_api_wait(trace, pid, tid, last_completed_ts, ts, retry_count)
            retry_count = 0
            trace.append(_ev({
                "ph": "I", "s": "t",
                "pid": pid, "tid": tid, "ts": ts,
                "name": "text", "cat": "text",
                "args": {"text": detail[:120]},
            }, "text"))
            last_completed_ts = ts
            continue

        if tag == "TASK":
            if last_completed_ts is not None and last_completed_ts < ts:
                trace.append(_ev({
                    "ph": "X",
                    "pid": pid, "tid": tid,
                    "ts": last_completed_ts,
                    "dur": ts - last_completed_ts,
                    "name": "subagent", "cat": "subagent",
                    "args": {"detail": detail[:80]},
                }, "subagent"))
            last_completed_ts = ts
            retry_count = 0
            continue

        if tag == "TURN":
            last_completed_ts = ts
            retry_count = 0
            continue

    return trace


def _think_args(detail: str) -> dict:
    args: dict = {}
    m = _THINK_CHARS_RE.search(detail)
    if m:
        args["chars"] = int(m.group(1))
    paren_end = detail.find(")")
    if paren_end >= 0 and paren_end + 2 < len(detail):
        args["summary"] = detail[paren_end + 2:paren_end + 100]
    return args


def detect_generations(workspace_path: Path) -> list[str]:
    """Find all generation prefixes sorted numerically."""
    gen_prefixes: dict[int, str] = {}
    for d in workspace_path.iterdir():
        m = re.match(r"gen(\d+)-", d.name)
        if d.is_dir() and m:
            gen_num = int(m.group(1))
            if gen_num not in gen_prefixes:
                gen_prefixes[gen_num] = m.group(0)
    return [gen_prefixes[k] for k in sorted(gen_prefixes)]


def _higher_is_better(ws: Path) -> bool:
    """The run's metric direction, from its leaderboard.json. Without a
    readable one, lower is better."""
    try:
        leaderboard = json.loads((ws / "leaderboard.json").read_text(encoding="utf-8"))
        return bool(leaderboard.get("higher_is_better", False))
    except (OSError, ValueError, AttributeError):
        return False


def build_trace(workspace_path: str, gen_filter: str | None = None) -> list[dict]:
    ws = Path(workspace_path)
    if not ws.is_dir():
        raise FileNotFoundError(f"Not a directory: {workspace_path}")
    higher_is_better = _higher_is_better(ws)

    if gen_filter:
        generations = [gen_filter]
    else:
        generations = detect_generations(ws)

    if not generations:
        raise RuntimeError(f"No genNN- directories found in {workspace_path}")

    task_name = ws.parent.name if ws.name == "workspaces" else ws.name
    trace: list[dict] = []

    for gen_idx, gen_prefix in enumerate(generations):
        gen_num = int(m.group(1)) if (m := re.search(r"(\d+)", gen_prefix)) else gen_idx
        pid = gen_num

        trace.append({
            "ph": "M", "pid": pid, "tid": 0,
            "name": "process_name",
            "args": {"name": f"{task_name} gen{gen_num:02d}"},
        })

        worker_dirs = sorted(
            d for d in ws.iterdir()
            if d.is_dir() and d.name.startswith(gen_prefix)
        )

        all_parsed: list[tuple[int, list[tuple[int, str, str]]]] = []
        for tid, worker_dir in enumerate(worker_dirs):
            ws_id = worker_dir.name
            trace.append({
                "ph": "M", "pid": pid, "tid": tid,
                "name": "thread_name",
                "args": {"name": ws_id},
            })

            journal = worker_dir / "journal.txt"
            if not journal.is_file():
                continue

            events = _parse_journal(str(journal))
            all_parsed.append((tid, events))

        gen_best: dict = {"value": None}
        all_worker_traces: list[tuple[int, list[dict]]] = []
        for tid, events in all_parsed:
            worker_trace = _worker_events(events, pid, tid)
            all_worker_traces.append((tid, worker_trace))

        # Collect SUCCESS results across all workers, sorted by time,
        # to build a single monotonic "best metric" counter for the generation.
        success_events: list[tuple[int, float]] = []
        for tid, events in all_parsed:
            for ts, tag, detail in events:
                if tag == "RESULT":
                    sm = _SUCCESS_METRIC_RE.search(detail)
                    if sm:
                        try:
                            success_events.append((ts, float(sm.group(1))))
                        except ValueError:
                            pass
        success_events.sort()

        gen_best_val: float | None = None
        for ts, metric in success_events:
            if gen_best_val is None or (
                metric > gen_best_val if higher_is_better else metric < gen_best_val
            ):
                gen_best_val = metric
                trace.append({
                    "ph": "C",
                    "pid": pid, "tid": 0, "ts": ts,
                    "name": "best metric", "cat": "metric",
                    "args": {"best": metric},
                })

        for tid, worker_trace in all_worker_traces:
            trace.extend(worker_trace)

    return trace


def main():
    parser = argparse.ArgumentParser(
        description="Convert worker journals to a Perfetto/Chrome trace JSON."
    )
    parser.add_argument("workspace", help="Path to the workspaces directory")
    parser.add_argument("-o", "--output", default=None, help="Output JSON file (default: <workspace>/trace.json)")
    parser.add_argument("--gen", default=None, help="Generation prefix to export (e.g. gen00-). Exports all if omitted.")
    args = parser.parse_args()

    workspace_path = os.path.abspath(args.workspace)
    trace = build_trace(workspace_path, gen_filter=args.gen)

    output = args.output or os.path.join(workspace_path, "trace.json")
    with open(output, "w") as f:
        json.dump(trace, f, separators=(",", ":"))

    size_mb = os.path.getsize(output) / (1024 * 1024)
    print(f"Wrote {len(trace)} events to {output} ({size_mb:.1f} MB)")
    print(f"Open at: https://ui.perfetto.dev/")


if __name__ == "__main__":
    main()
