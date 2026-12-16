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

"""
Orchestrator for the Claude Code multi-agent optimization framework.

Manages the generational loop: idea generation, worker dispatch, post-hoc
evaluation, solution summarization, and leaderboard management. All LLM
reasoning is delegated to Claude Code agents; all deterministic logic stays here.

Usage:
    python orchestrator.py tasks/fft_cpu --claude-token-file ~/tokens/claude.token
"""

import argparse
import dataclasses
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, NoReturn, Optional, TypeVar

from config import ContainerConfig, TaskConfig, load_task_config
from agent_wrappers import (
    AgentBackend, CheckResult, CheckTier, ContainerInfo, Problem, check_config,
    create_agent, create_container, reject_credential_env_vars, remove_container,
    resolve_provider,
)
from leaderboard import Candidate, ClusteredLeaderboard, format_model_id
from mcp_utils.timing import write_span

T = TypeVar("T")


def batched(iterable: Iterable[T], n: int) -> Iterator[tuple[T, ...]]:
    """Backport of itertools.batched (Python 3.12+)."""
    it = iter(iterable)
    while True:
        batch = tuple(x for _, x in zip(range(n), it))
        if not batch:
            break
        yield batch

MAX_CONSECUTIVE_FAILURES = 3

# The agent check at the end of a generation is tried this many times, this
# many seconds apart, before the generation is discarded.
END_PROBE_ATTEMPTS = 3
END_PROBE_RETRY_SECS = 60

# Exit status when an agent check fails at startup or at the end of a generation.
AGENT_CHECK_EXIT = 3

# The step of a live agent check that each of the library's problem kinds
# names. The report words a failure by its kind, never by the CLI's output. A
# Codex agent first runs its CLI with the check message, so a Codex CLI that
# won't start is a failed check message.
LIVE_CHECK_STEPS = {
    "container": "the check container didn't start",
    "session": "the agent CLI didn't start",
    "token_file": "the agent CLI didn't start",
    "turn": "the check message failed",
}

# The command-line flag that supplies each backend's token file, for a model
# without a provider.
TOKEN_FILE_FLAGS = {"claude": "--claude-token-file", "codex": "--codex-token-file"}

# Written during a generation and read at startup. A discarded generation puts
# them back as they were before it, so a rerun redoes that generation.
RUN_STATE_FILES = ("leaderboard.json", "results_summary.json")

# Holds the run-state files as they were before the generation in progress
# until its end-of-generation check passes. A run that stops before then, for
# any reason, leaves it in the workspace, and the next run restores from it.
SNAPSHOT_DIR = ".unchecked_generation"

# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

_JSON_BRACKETS = ("[", "]"), ("{", "}")

# A fenced block in agent output; callers strip the captured body. No \s*
# after the opening fence: it would overlap the lazy body and backtrack
# quadratically on an unclosed fence followed by a long whitespace run.
_JSON_FENCE = re.compile(r"```(?:json)?([\s\S]*?)```")


def _extract_json_fragment(text: str, open_char: str) -> Optional[str]:
    """Extract a JSON array or object from *text* starting at the first
    *open_char* and ending at its matching close bracket.  Handles nested
    brackets and string escaping.  Returns ``None`` if no match is found."""
    close_char = next(c for o, c in _JSON_BRACKETS if o == open_char)
    start = text.find(open_char)
    if start == -1:
        return None
    depth = 0
    in_string = None
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\" and in_string:
            escape = True
            continue
        if in_string:
            if c == in_string:
                in_string = None
            continue
        if c in ('"', "'"):
            in_string = c
            continue
        if c == open_char:
            depth += 1
        elif c == close_char:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


# ---------------------------------------------------------------------------
# Eval output parsing
# ---------------------------------------------------------------------------

# Matched against a stripped line, so no \s* before $: it would overlap the
# \s* after the comma and backtrack quadratically on "SUCCESS," followed by a
# long whitespace run and a stray character.
_EVAL_FIRST_LINE = re.compile(
    r"^(SUCCESS|FAILURE)\s*,\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)?$", re.IGNORECASE
)


def parse_eval_output(raw: str) -> tuple[bool, Optional[float], Optional[str]]:
    """Parse evaluation output.  Scans all lines for the ``SUCCESS/FAILURE``
    result line since Docker container banners may precede it on stdout."""
    if not raw or not isinstance(raw, str):
        return False, None, None
    # Handle case where the eval agent echoes the full MCP JSON object
    # instead of extracting the text content.
    text = raw.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "result" in parsed:
            text = parsed["result"]
    except (json.JSONDecodeError, ValueError):
        pass
    lines = text.strip().split("\n")
    for i, line in enumerate(lines):
        m = _EVAL_FIRST_LINE.match(line.strip())
        if m:
            success = m.group(1).upper() == "SUCCESS"
            metric_str = m.group(2)
            info = "\n".join(lines[i + 1:]).strip() or None
            if not metric_str:
                return success, None, info
            try:
                return success, float(metric_str), info
            except (ValueError, TypeError):
                return success, None, info
    return False, None, None


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------

def render_template(template_path: str, **kwargs) -> str:
    """Read a prompt template file and fill in ``{variables}``."""
    text = Path(template_path).read_text(encoding="utf-8")
    return text.format(**kwargs)


def format_results_text(results_summary: list[dict]) -> str:
    """Format ``results_summary.json`` entries into the text block that gets
    injected into the ideas-from-results prompt."""
    by_gen: dict[int, dict[int, list]] = {}
    idea_targets: dict[int, str] = {}
    for entry in results_summary:
        gen = entry["generation"]
        cid = entry["cluster_id"]
        idea_targets[cid] = entry.get("idea_target", entry.get("idea_description", ""))
        by_gen.setdefault(gen, {}).setdefault(cid, []).append(entry)

    lines: list[str] = []
    for gen in sorted(by_gen):
        lines.append(f"=== Generation {gen} ===")
        for cid, entries in by_gen[gen].items():
            target = idea_targets.get(cid, "")
            lines.append(f"  --- Cluster {cid} ---")
            lines.append(f"  Target: {target}")
            for e in entries:
                lines.append(
                    f"    Workspace {e['workspace_id']}: "
                    f"Summary: {e.get('summary', 'N/A')}; "
                    f"Metric: {e['metric']}"
                )
                if e.get("learnings"):
                    lines.append(f"      Learnings: {e['learnings']}")
                if e.get("roofline"):
                    lines.append(f"      Roofline: {e['roofline']}")
            lines.append("")
        lines.append("")
    return "\n".join(lines)


def extract_journal_learnings(journal_path: Path, max_chars: int = 8000) -> str:
    """Extract [THINK] and [TEXT] lines from a worker journal as a fallback
    when learnings.json is not available. Keeps the tail (most recent reasoning)."""
    if not journal_path.exists():
        return ""
    lines = []
    for line in journal_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "[THINK]" in line or "[TEXT]" in line:
            lines.append(line)
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[-max_chars:]
    return text.strip()


def metric_direction_text(config: TaskConfig) -> str:
    if config.higher_is_better:
        return "Higher metric values are better (e.g. reward, throughput)."
    return "Lower metric values are better (e.g. loss, error rate)."


def _lookup_ref_summary(workspace_path: Path, ref_id: str) -> str:
    """Look up a workspace's summary from results_summary.json."""
    rs_path = workspace_path / "results_summary.json"
    if not rs_path.exists():
        return ""
    try:
        rs = json.loads(rs_path.read_text(encoding="utf-8"))
        match = next((e for e in rs if e["workspace_id"] == ref_id), None)
        return match.get("summary", "") if match else ""
    except Exception:
        return ""


def build_assigned_approach_section(
    idea: dict,
    reference_workspace_ids: list[str],
    config: TaskConfig,
    workspace_path: Path,
    target_workspace_id: str | None = None,
) -> str:
    """Build the optimization target section for a worker prompt.

    Accepts a structured idea dict with keys: target, opportunity, direction,
    headroom_estimate, files. Formats them as labeled fields for the worker.

    When target_workspace_id is provided, copies reference solution files into
    refs/<workspace_id>/ under the target workspace and references them by path.
    Otherwise falls back to inlining file contents.
    """
    lines = [
        f"Target: {idea['target']}",
        f"Opportunity: {idea['opportunity']}",
        f"Direction: {idea['direction']}",
        f"Estimated headroom: {idea['headroom_estimate']}",
        f"Files: {', '.join(idea['files'])}",
        "",
        "Focus on the target above. The implementation approach is yours to determine —",
        "profile first, then choose how to achieve the improvement.",
    ]
    valid_ref_metrics: list[float] = []

    refs_dir = None
    if target_workspace_id:
        refs_dir = workspace_path / target_workspace_id / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)

    for ref_id in reference_workspace_ids:
        ref_dir = workspace_path / ref_id
        solution_path = ref_dir / config.solution_file
        result_path = ref_dir / "result.json"
        if not solution_path.exists() or not result_path.exists():
            continue
        if config.build_file and not (ref_dir / config.build_file).exists():
            continue
        # The worker writes result.json itself: use any metric that converts to
        # a finite number (a string "0.5" too) and skip the reference otherwise.
        try:
            result_data = json.loads(result_path.read_text())
            if not result_data.get("success", False):
                continue
            metric_val = float(result_data["metric"])
        except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
            continue
        if not math.isfinite(metric_val):
            continue
        ref_code = solution_path.read_text(encoding="utf-8")
        if not ref_code.strip():
            continue
        valid_ref_metrics.append(metric_val)

        ref_summary = _lookup_ref_summary(workspace_path, ref_id)

        if refs_dir is not None:
            ref_subdir = refs_dir / ref_id
            ref_subdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(solution_path, ref_subdir / config.solution_file)
            if config.build_file:
                build_src = ref_dir / config.build_file
                if build_src.exists():
                    shutil.copy2(build_src, ref_subdir / config.build_file)

            lines.extend(["", f"Reference from {ref_id} (metric: {metric_val:.6f}):"])
            if ref_summary:
                lines.append(f"  Summary: {ref_summary}")
            lines.append(f"  Solution file: /workspace/refs/{ref_id}/{config.solution_file}")
            if config.build_file:
                lines.append(f"  Build file: /workspace/refs/{ref_id}/{config.build_file}")
            if config.mode == "inplace" and config.source_root:
                lines.append(
                    f"  Apply with: cd {config.source_root} && "
                    f"git apply /workspace/refs/{ref_id}/{config.solution_file}"
                )
        else:
            lines.extend([
                "",
                f"Reference code from workspace {ref_id} (metric: {metric_val:.6f}):",
            ])
            if config.build_file:
                build_path = ref_dir / config.build_file
                if build_path.exists():
                    build_code = build_path.read_text(encoding="utf-8").strip()
                    lines.extend([f"{config.build_file} contents:", build_code, ""])
            lines.extend([f"{config.solution_file} contents:", ref_code.strip()])

    if valid_ref_metrics:
        best = min(valid_ref_metrics) if not config.higher_is_better else max(valid_ref_metrics)
        direction = "lower" if not config.higher_is_better else "higher"
        lines.extend([
            "",
            f"Your target: achieve a metric strictly {direction} than {best:.6f} "
            f"(the best reference above).",
        ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Structured output parsing
# ---------------------------------------------------------------------------

def parse_ideas_json(response_text: str, n: int) -> Optional[list[dict]]:
    """Parse a JSON array of structured ideas from agent output.

    Expects objects with keys: target, opportunity, direction, headroom_estimate, files.
    Optionally: reference_workspaces. Returns ``None`` on failure so the caller can retry.
    """
    text = (response_text or "").strip()
    code_match = _JSON_FENCE.search(text)
    if code_match:
        text = code_match.group(1).strip()
    fragment = _extract_json_fragment(text, "[")
    if fragment is None:
        return None
    try:
        data = json.loads(fragment)
        if not isinstance(data, list) or len(data) < n:
            return None
        ideas: list[dict] = []
        for item in data[:n]:
            if not isinstance(item, dict):
                return None
            target = str(item.get("target", "")).strip()
            if not target:
                return None
            opportunity = str(item.get("opportunity", "")).strip() or "Not specified"
            direction = str(item.get("direction", "")).strip() or "Not specified"
            headroom = str(item.get("headroom_estimate", "")).strip() or "Unknown"
            files_raw = item.get("files", [])
            if isinstance(files_raw, str):
                files_raw = [f.strip() for f in files_raw.split(",") if f.strip()]
            files = [str(f).strip() for f in files_raw] if isinstance(files_raw, list) else []

            refs_raw = item.get("reference_workspaces")
            refs: list[str] = []
            if refs_raw is not None:
                if isinstance(refs_raw, list):
                    refs = [str(x).strip() for x in refs_raw if str(x).strip()]
                else:
                    refs = [w.strip() for w in str(refs_raw).replace(",", " ").split() if w.strip()]

            ideas.append({
                "target": target,
                "opportunity": opportunity,
                "direction": direction,
                "headroom_estimate": headroom,
                "files": files,
                "reference_workspaces": refs,
            })
        return ideas
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def format_idea_for_display(idea: dict) -> str:
    """Format a structured idea dict into a multi-line string for leaderboard/display."""
    lines = [
        f"Target: {idea['target']}",
        f"Opportunity: {idea['opportunity']}",
        f"Direction: {idea['direction']}",
        f"Headroom: {idea['headroom_estimate']}",
        f"Files: {', '.join(idea['files'])}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Heterogeneous model assignment (pure helpers; unit-tested)
# ---------------------------------------------------------------------------

def worker_model_for(index: int, models: list[dict], num_ideas: int = 1) -> dict:
    """Select a worker model for candidate *index*.

    Candidates are assigned ideas via ``index % num_ideas``, so the replica of
    that idea is ``index // num_ideas``. The model index is
    ``replica % len(models)`` -- i.e. the N replicas of every idea walk the
    pool in lockstep, so each idea gets the same set of models (worker 0 =
    model 0, worker 1 = model 1, ...). This fixes the naive ``index % len``
    which locked idea i to model i%N whenever num_ideas was a multiple of the
    pool size.

    A one-element pool always returns that model, so homogeneous runs are
    unaffected.
    """
    if not models:
        raise ValueError("worker model pool is empty")
    if num_ideas <= 0:
        raise ValueError("num_ideas must be positive")
    replica = index // num_ideas
    return models[replica % len(models)]


def allocate_idea_shares(total_ideas: int, num_models: int) -> list[int]:
    """Split *total_ideas* into per-model shares as evenly as possible.

    The first ``total_ideas % num_models`` models get one extra idea so the
    shares sum exactly to *total_ideas*. Returns a list of length
    *num_models*; entries may be 0 when there are fewer ideas than models.
    """
    if num_models <= 0:
        raise ValueError("num_models must be positive")
    if total_ideas < 0:
        raise ValueError("total_ideas must be non-negative")
    base, extra = divmod(total_ideas, num_models)
    return [base + (1 if i < extra else 0) for i in range(num_models)]


def format_models_report(
    worker_models: list[dict],
    manager_model: dict | None,
    ideas_models: list[dict],
    eval_model: dict,
    summarize_model: dict,
) -> str:
    """Human-readable summary of the resolved per-stage models for logging.

    ``manager_model`` is None when every manager stage is explicitly
    overridden (no fallback in play).
    """
    def _pool(models: list[dict], note: str) -> str:
        ids = ", ".join(format_model_id(m) for m in models)
        if len(models) > 1:
            return f"pool of {len(models)} ({note}): {ids}"
        return ids

    manager_line = (
        f"{format_model_id(manager_model)} (fallback for unset stages)"
        if manager_model else "(unset -- all stages overridden)"
    )
    lines = [
        "Resolved models:",
        f"  workers:   {_pool(worker_models, 'per-idea replica diversification')}",
        f"  manager:   {manager_line}",
        f"  ideas:     {_pool(ideas_models, 'sequential, shares split per generation')}",
        f"  eval:      {format_model_id(eval_model)} (also drives constraint auditor)",
        f"  summarize: {format_model_id(summarize_model)}",
    ]
    return "\n".join(lines)


def auth_source(model: dict) -> str:
    """Where a stage's credential comes from: its provider, or the token file
    and the flag that named it. Never the token itself."""
    provider = model.get("provider")
    if provider:
        return f"via provider {provider!r}"
    backend = model.get("backend", "?")
    flag = TOKEN_FILE_FLAGS.get(backend, "token file")
    return f"{flag} {model.get('token_file', '(none)')}"


def format_auth_report(stages: list[tuple[str, dict]]) -> list[str]:
    """Per-stage credential source: the provider, or the flag and token file.

    One line per stage, because ``model.provider`` is per model with no
    inherited default, so the interesting failure is one stage of eight left on
    a different path than the other seven.
    """
    lines = ["  auth:"]
    for label, cfg in stages:
        model = cfg["model"]
        lines.append(f"    {label:<10} {model.get('backend', '?'):<6} {auth_source(model)}")
    return lines


def missing_token_file_flags(models: list[dict], token_files: dict[str, str]) -> list[str]:
    """The token-file flags that *models* need and *token_files* lacks.

    Only a model without a provider needs one. A backend name this table
    doesn't know is left for the library's config check to report.
    """
    needed = {m.get("backend") for m in models if not m.get("provider")}
    return [
        flag for backend, flag in TOKEN_FILE_FLAGS.items()
        if backend in needed and not token_files.get(backend)
    ]


def token_file_entry(model: dict, token_files: dict[str, str]) -> dict:
    """``{"token_file": path}`` for a model without a provider, else nothing."""
    if model.get("provider"):
        return {}
    path = token_files.get(model.get("backend"))
    return {"token_file": path} if path else {}


def format_already_proposed(ideas: list[dict]) -> str:
    """Render the ideas proposed so far this generation as an avoid-list.

    Injected into each subsequent ideas model's prompt so pooled models don't
    restate one another's approaches. Empty (renders to nothing) for the first
    model in the pool.
    """
    if not ideas:
        return ""
    lines = [
        "APPROACHES ALREADY PROPOSED THIS ROUND (by other models) -- propose "
        "DIFFERENT, non-overlapping approaches; do not restate or lightly "
        "reword any of these:",
    ]
    for i, idea in enumerate(ideas, 1):
        lines.append(f"  {i}. {idea['target']}")
    return "\n".join(lines) + "\n"


def summarize_model_distribution(model_dicts: list[dict]) -> str:
    """One-line ``id xN, id xM`` summary preserving first-seen order."""
    counts: dict[str, int] = {}
    for m in model_dicts:
        mid = format_model_id(m)
        counts[mid] = counts.get(mid, 0) + 1
    return ", ".join(f"{mid} x{n}" for mid, n in counts.items())


def stage_agent_configs(
    worker_cfgs: list[dict],
    ideas_cfgs: list[dict],
    eval_cfg: dict,
    summarize_cfg: dict,
    container: ContainerConfig,
    *,
    constraint_enabled: bool = False,
) -> list[tuple[str, dict]]:
    """Attach labels and real campaign container facts to runnable stage configs."""
    container_cfg = {
        **dataclasses.asdict(container),
        "workdir": "/workspace",
    }
    stages: list[tuple[str, dict]] = []
    stages.extend(
        (f"worker[{i}]", {**cfg, "container": dict(container_cfg)})
        for i, cfg in enumerate(worker_cfgs)
    )
    stages.extend(
        (f"ideas[{i}]", {**cfg, "container": {**container_cfg, "gpu": False}})
        for i, cfg in enumerate(ideas_cfgs)
    )
    stages.append(("eval", {**eval_cfg, "container": dict(container_cfg)}))
    if constraint_enabled:
        constraint_cfg = dict(eval_cfg)
        constraint_cfg.pop("mcp_server", None)
        constraint_cfg.pop("mcp_config_path", None)
        constraint_cfg["model"] = {
            **eval_cfg["model"],
            "access_level": "read",
        }
        stages.append((
            "constraint",
            {**constraint_cfg, "container": dict(container_cfg)},
        ))
    stages.append((
        "summarize",
        {**summarize_cfg, "container": {**container_cfg, "gpu": False}},
    ))
    return stages


@dataclasses.dataclass(frozen=True)
class StageProblems:
    """What one check found for a distinct stage config, and the stages sharing it."""

    labels: tuple[str, ...]
    cfg: dict
    problems: tuple[Problem, ...]


def problem_text(problem: Problem) -> str:
    """*problem* as the report shows it; a live one is prefixed with the step
    of the check that failed.

    A token-file problem's remedy names the library's config key, so it is
    left out; :func:`token_file_remedies` gives ASLO's.
    """
    text = problem.message if problem.kind == "token_file" else str(problem)
    if problem.tier == CheckTier.LIVE:
        text = f"{LIVE_CHECK_STEPS.get(problem.kind, 'the check failed')}: {text}"
    return text


def format_stage_problems(failures: list[StageProblems]) -> list[str]:
    """One ``labels [credential source]: problem`` line per distinct problem,
    naming every stage that had it (a dead token fails every stage with the
    same reply)."""
    stages_by_problem: dict[tuple[str, str], list[str]] = {}
    for failure in failures:
        model = failure.cfg.get("model", {})
        for problem in failure.problems:
            text = problem_text(problem)
            key = (auth_source(model), text)
            stages_by_problem.setdefault(key, []).extend(failure.labels)
    return [f"{', '.join(labels)} [{source}]: {text}"
            for (source, text), labels in stages_by_problem.items()]


def token_file_remedies(failures: list[StageProblems]) -> list[str]:
    """Lines naming each token file that is, or may be, the cause.

    A token-file problem is the cause. A failed check message may be: a
    rejected token, the network and the vendor's service all fail it, and the
    library doesn't tell them apart. A container or agent that didn't start,
    or a check that crashed, is not the token, so it gets no line.
    """
    kinds_by_path: dict[str, set[str]] = {}
    for failure in failures:
        model = failure.cfg.get("model", {})
        path = model.get("token_file")
        if path and not model.get("provider"):
            kinds_by_path.setdefault(path, set()).update(
                problem.kind for problem in failure.problems)
    lines = [f"Put a valid token in {path}, then run the same command again."
             for path, kinds in kinds_by_path.items() if "token_file" in kinds]
    unsure = [path for path, kinds in kinds_by_path.items()
              if "turn" in kinds and "token_file" not in kinds]
    if unsure:
        lines.append("A failed check message can come from the token, the network "
                     "or the vendor's service.")
        lines.extend(f"To use a new token, put it in {path}, then run the same "
                     "command again." for path in unsure)
    return lines


def unused_dir(workspace_path: Path, base_name: str) -> Path:
    """*base_name* in the workspace, or the first ``<base_name>_retryN`` not yet
    taken, so a retry or a rerun never writes into an earlier attempt's logs."""
    path = workspace_path / base_name
    retry = 0
    while path.exists():
        retry += 1
        path = workspace_path / f"{base_name}_retry{retry}"
    return path


def preflight_backend_credentials(
    stages: list[tuple[str, dict]],
    *,
    tier: CheckTier = CheckTier.HOST,
    workspace_path: Optional[Path] = None,
    when: str = "start",
) -> list[StageProblems]:
    """Check labelled stage configs; return one result per failing distinct config.

    Live checks require a workspace so their journals and usage remain part of
    the run's accounting. *when* names their log directories:
    ``_manager_preflight_<when>_mMM``, ``start`` at startup and ``genNN`` at
    the end of generation NN.

    A check that raises fails its stages with one problem of kind ``"error"``
    naming the exception, and its traceback is printed. A stop (Ctrl-C,
    SIGTERM) still propagates.
    """
    if tier == CheckTier.LIVE and workspace_path is None:
        raise ValueError("workspace_path is required for live preflight checks")

    grouped: dict[str, tuple[list[str], dict]] = {}
    for stage, cfg in stages:
        identity = json.dumps(
            {
                "model": cfg.get("model", cfg),
                "container": cfg.get("container"),
            },
            sort_keys=True,
            default=str,
        )
        if identity in grouped:
            grouped[identity][0].append(stage)
        else:
            grouped[identity] = ([stage], cfg)

    failures: list[StageProblems] = []
    for index, (labels, cfg) in enumerate(grouped.values()):
        checked_cfg = cfg
        preflight_dir: Optional[Path] = None
        if workspace_path is not None:
            preflight_dir = unused_dir(
                workspace_path, f"_manager_preflight_{when}_m{index:02d}")
            preflight_dir.mkdir(parents=True)
            checked_cfg = {
                **cfg,
                "log_dir": str(preflight_dir),
            }

        try:
            result = check_config(checked_cfg, tier=tier)
        except Exception as exc:
            # The check's cleanup failed while the run was being stopped; the
            # stop goes on.
            stop = exc.__context__
            while isinstance(stop, Exception):
                stop = stop.__context__
            if isinstance(stop, (KeyboardInterrupt, SystemExit)):
                raise stop from None
            # A check that crashes (an error the library doesn't expect, say)
            # is a failed check for these stages, so the end check retries it
            # and reports it like any other failure.
            traceback.print_exc()
            text = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            problem = Problem(tier, "error", text)
            result = CheckResult(requested_tier=tier, completed_tier=tier, problems=(problem,))
        if preflight_dir is not None:
            (preflight_dir / "preflight_result.json").write_text(
                json.dumps(
                    {
                        "stages": labels,
                        "requested_tier": result.requested_tier.name,
                        "completed_tier": result.completed_tier.name,
                        "ok": result.ok,
                        "problems": [str(problem) for problem in result.problems],
                        "duration_ms": result.duration_ms,
                        "cost_usd": result.cost_usd,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        if result.problems:
            failures.append(StageProblems(tuple(labels), cfg, result.problems))
    return failures


def end_probe(
    stages: list[tuple[str, dict]], workspace_path: Path, generation: int,
) -> list[StageProblems]:
    """The live agent check at the end of *generation*, retried before it fails.

    Retries cover a brief network or vendor error, so that a good generation
    isn't discarded for it; a token that has stopped working still stops the
    run within a few minutes.
    """
    for attempt in range(1, END_PROBE_ATTEMPTS + 1):
        if attempt > 1:
            time.sleep(END_PROBE_RETRY_SECS)
        failures = preflight_backend_credentials(
            stages, tier=CheckTier.LIVE, workspace_path=workspace_path,
            when=f"gen{generation:02d}",
        )
        if not failures:
            return []
        if attempt < END_PROBE_ATTEMPTS:
            print(f"  Agent check failed (attempt {attempt}/{END_PROBE_ATTEMPTS}); "
                  f"retrying in {END_PROBE_RETRY_SECS}s:")
            for line in format_stage_problems(failures):
                print(f"    {line}")
    return failures


def exit_check_failure(
    failures: list[StageProblems], workspace_path: Path, when: str, after: str,
) -> NoReturn:
    """Report a failed agent check and exit with :data:`AGENT_CHECK_EXIT`."""
    lines = [f"[AGENT CHECK FAILED] {when}:"]
    lines.extend(f"  {line}" for line in format_stage_problems(failures))
    lines.append(after)
    lines.extend(token_file_remedies(failures))
    message = "\n".join(lines)
    print(f"\n{message}", file=sys.stderr)
    log_manager(workspace_path, "AGENT CHECK FAILED", message)
    sys.exit(AGENT_CHECK_EXIT)


def save_generation_snapshot(workspace_path: Path, generation: int) -> None:
    """Record the run-state files as they are before *generation*.

    Written under a staging name and renamed into place, so the snapshot
    directory only ever holds a complete snapshot.
    """
    staging = workspace_path / f"{SNAPSHOT_DIR}.new"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    saved = []
    for name in RUN_STATE_FILES:
        if (workspace_path / name).exists():
            shutil.copy2(workspace_path / name, staging / name)
            saved.append(name)
    (staging / "manifest.json").write_text(
        json.dumps({"generation": generation, "files": saved}), encoding="utf-8")
    drop_generation_snapshot(workspace_path)
    staging.rename(workspace_path / SNAPSHOT_DIR)


def restore_generation_snapshot(workspace_path: Path) -> Optional[int]:
    """Put the run-state files back from the snapshot, then remove it.

    Returns the generation the snapshot was taken before, or ``None`` when
    there is no snapshot. A run-state file the snapshot doesn't list didn't
    exist then, so it is deleted. Safe to repeat after an interruption: the
    snapshot is removed last.
    """
    for leftover in (f"{SNAPSHOT_DIR}.new", f"{SNAPSHOT_DIR}.old"):
        shutil.rmtree(workspace_path / leftover, ignore_errors=True)
    snapshot = workspace_path / SNAPSHOT_DIR
    if not snapshot.is_dir():
        return None
    try:
        manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
        generation, saved = int(manifest["generation"]), set(manifest["files"])
        if not all((snapshot / name).is_file() for name in saved):
            raise ValueError("a listed file is missing")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"{snapshot} is not a complete snapshot ({exc}), so the run state "
            "can't be restored from it. Delete it to keep the run state as it is."
        ) from exc
    for name in RUN_STATE_FILES:
        path = workspace_path / name
        if name in saved:
            staged = path.with_name(f"{name}.restore")
            shutil.copy2(snapshot / name, staged)
            staged.replace(path)
        else:
            path.unlink(missing_ok=True)
    drop_generation_snapshot(workspace_path)
    return generation


def drop_generation_snapshot(workspace_path: Path) -> None:
    """Keep the generation in progress: a later stop no longer discards it.

    Renamed aside before it is deleted, so a stop part-way leaves only the
    renamed copy, which the next run deletes.
    """
    snapshot = workspace_path / SNAPSHOT_DIR
    if not snapshot.exists():
        return
    old = workspace_path / f"{SNAPSHOT_DIR}.old"
    shutil.rmtree(old, ignore_errors=True)
    snapshot.rename(old)
    shutil.rmtree(old, ignore_errors=True)


def parse_summaries_json(response_text: str) -> Optional[list[dict]]:
    """Parse a JSON array of summaries from agent output."""
    text = (response_text or "").strip()
    code_match = _JSON_FENCE.search(text)
    if code_match:
        text = code_match.group(1).strip()
    def _normalize_summary_item(item: dict) -> dict:
        result = {
            "workspace_id": item.get("workspace_id", ""),
            "summary": str(item.get("summary", "")),
            "learnings": str(item.get("learnings", "")),
        }
        if item.get("roofline"):
            result["roofline"] = str(item["roofline"])
        return result

    fragment = _extract_json_fragment(text, "[")
    if fragment is None:
        fragment = _extract_json_fragment(text, "{")
        if fragment is not None:
            try:
                single = json.loads(fragment)
                if isinstance(single, dict) and "summary" in single:
                    return [_normalize_summary_item(single)]
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        return None
    try:
        data = json.loads(fragment)
        if not isinstance(data, list):
            return None
        return [
            _normalize_summary_item(item)
            for item in data
            if isinstance(item, dict)
        ]
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Container config helpers
# ---------------------------------------------------------------------------

def _container_cfg_with_mounts(base_container: ContainerConfig, host_workspace, eval_host_path, coord_path,
                               mcp_utils_path):
    """Add runtime mounts and workdir to the static container config."""
    return {
        **dataclasses.asdict(base_container),
        "workdir": "/workspace",
        "mounts": [
            {"host": host_workspace, "container": "/workspace", "mode": "rw"},
            {"host": eval_host_path, "container": "/workspace/eval", "mode": "ro"},
            {"host": coord_path, "container": "/coordination", "mode": "rw"},
            {"host": mcp_utils_path, "container": "/workspace/mcp_utils", "mode": "ro"},
        ],
    }


def _manager_container_cfg(base_container: ContainerConfig, host_workspace: str):
    """Build a container config for manager-type agents (ideas, summarize).

    Only mounts the workspace directory (required by the wrapper contract).
    Source tree access comes from the Docker image itself. GPU is disabled
    since manager agents perform no GPU work.
    """
    cfg = dataclasses.asdict(base_container)
    cfg["gpu"] = False
    return {
        **cfg,
        "workdir": "/workspace",
        "mounts": [
            {"host": host_workspace, "container": "/workspace", "mode": "rw"},
        ],
    }


@dataclasses.dataclass(frozen=True)
class _EvalCtx:
    """Invariant mount/config inputs for building per-eval containers.

    Bundled once in ``run`` because these values (notably ``mcp_utils_path``
    and ``mcp_json_text``) are function-locals that would otherwise not be in
    scope for ``maybe_run_baseline_eval`` or the module-level helpers below.
    """
    eval_host_path: str
    coord_path: str
    mcp_utils_path: str
    mcp_json_text: str


def _stage_eval_inputs(
    config: TaskConfig,
    eval_dir: Path,
    mcp_json_text: str,
    src_dir: Optional[Path] = None,
) -> None:
    """Prepare a per-eval directory that will be mounted as ``/workspace``.

    Creates *eval_dir*, writes ``mcp.json`` into it (so the eval agent's
    ``mcp_config_path=/workspace/mcp.json`` resolves -- the wrapper does not
    auto-write it), and, when *src_dir* is given, copies the candidate's
    solution (and build file, if configured) into it. When *src_dir* is
    ``None`` the dir is left pristine (baseline inplace evaluates the image's
    source tree directly).
    """
    eval_dir.mkdir(parents=True, exist_ok=True)
    if mcp_json_text:
        (eval_dir / "mcp.json").write_text(mcp_json_text, encoding="utf-8")
    if src_dir is not None:
        # Copy defensively: a missing solution file should never crash staging
        # (callers are expected to guard, but this keeps the helper safe).
        src_sol = src_dir / config.solution_file
        if src_sol.exists():
            shutil.copy2(src_sol, eval_dir / config.solution_file)
        if config.build_file and (src_dir / config.build_file).exists():
            shutil.copy2(src_dir / config.build_file, eval_dir / config.build_file)


def _start_eval_container(
    config: TaskConfig,
    eval_base_cfg: dict,
    eval_dir: Path,
    name: str,
    env_vars: dict,
    eval_ctx: _EvalCtx,
) -> ContainerInfo:
    """Create an eval container that mounts *eval_dir* as ``/workspace``.

    Mirrors worker container setup: the per-eval dir is the ``/workspace``
    root, so the eval servers' absolute ``/workspace/*`` writes land inside it
    and stay isolated per candidate. Callers MUST ``_stage_eval_inputs`` first
    so *eval_dir* exists (``start_container`` requires mount host paths to
    exist).
    """
    section = _container_cfg_with_mounts(
        config.container, host_workspace=str(eval_dir),
        eval_host_path=eval_ctx.eval_host_path, coord_path=eval_ctx.coord_path,
        mcp_utils_path=eval_ctx.mcp_utils_path,
    )
    return create_container(
        {**eval_base_cfg, "container": section}, name=name, env_vars=env_vars,
    )


# ---------------------------------------------------------------------------
# Agent error formatting
# ---------------------------------------------------------------------------

def _agent_error_detail(agent: AgentBackend) -> str:
    """Build a diagnostic string from a failed agent's exit code, timeout
    status, and stderr output."""
    detail = f"exit {agent.returncode}"
    if agent.timed_out:
        detail += " (timeout)"
    if agent.stderr:
        detail += f"\nstderr: {agent.stderr[:2000]}"
    return detail


# ---------------------------------------------------------------------------
# Post-hoc evaluation
# ---------------------------------------------------------------------------

def _launch_eval(
    eval_cfg: dict,
    eval_ctr: ContainerInfo,
    prompt: str,
    eval_subdir: str,
    label: str,
    workspace_path: Optional[Path],
) -> AgentBackend:
    """Create an eval agent in the dedicated eval container and fire "Engage"
    WITHOUT waiting. Returns the running agent so the caller can collect it
    later (enables launch-all-then-wait-all parallel evaluation).

    *eval_cfg* is the base agent config (built once at container creation);
    per-call fields (label, log_dir, system_prompt) are overridden here. The
    eval container mounts this candidate's per-eval directory (*eval_subdir*)
    as ``/workspace``, so ``workdir`` is the mount root.
    """
    log_dir = workspace_path / eval_subdir if workspace_path else None
    eval_ctr_adjusted = dataclasses.replace(
        eval_ctr,
        workdir="/workspace",
        host_workdir=str(log_dir) if log_dir is not None else eval_ctr.host_workdir,
    )
    per_cfg = {**eval_cfg, "label": label, "system_prompt": prompt}
    if log_dir is not None:
        per_cfg["log_dir"] = str(log_dir)

    agent = create_agent(per_cfg, container=eval_ctr_adjusted)
    agent.send_message("Engage.", tag="PROMPT")
    return agent


def _collect_eval(
    config: TaskConfig,
    agent: AgentBackend,
) -> tuple[bool, float, Optional[str]]:
    """Wait on a launched eval *agent* and parse its result. Never raises;
    returns ``(success, metric, info)`` with the worst metric on any failure.
    """
    worst = float("-inf") if config.higher_is_better else float("inf")
    try:
        agent.wait()
        if agent.returncode != 0:
            return False, worst, f"Eval agent failed ({_agent_error_detail(agent)})"
        raw = agent.result or ""
        success, metric, info = parse_eval_output(raw)
        if not success or metric is None:
            return False, worst, info or raw[:500]
        return True, metric, info
    except Exception as e:
        return False, worst, str(e)


def _run_eval(
    config: TaskConfig,
    eval_cfg: dict,
    eval_ctr: ContainerInfo,
    prompt: str,
    eval_subdir: str,
    label: str,
    workspace_path: Optional[Path],
) -> tuple[bool, float, Optional[str]]:
    """Run an eval agent to completion (launch + collect), given a ready-built
    *prompt*, and parse its result. Returns ``(success, metric, info)``."""
    worst = float("-inf") if config.higher_is_better else float("inf")
    try:
        agent = _launch_eval(eval_cfg, eval_ctr, prompt, eval_subdir, label, workspace_path)
    except Exception as e:
        return False, worst, str(e)
    return _collect_eval(config, agent)


_EVAL_OUTPUT_RULE = (
    "Output ONLY the text value of the \"result\" field from the tool response. "
    "No JSON wrapping, no additional text."
)


def _solution_is_usable(path: Path) -> bool:
    """True if *path* exists and has non-whitespace content.

    Guards against a worker that leaves an empty/whitespace-only solution file:
    a 0-byte patch reaches the eval only to make ``git apply`` fail with
    ``unrecognized input``, wasting a container + agent round-trip. Treating it
    as "no solution" lets the batch skip it cleanly with a clear error.
    """
    try:
        return path.is_file() and bool(
            path.read_text(encoding="utf-8", errors="ignore").strip()
        )
    except OSError:
        return False


def _safe_read_text(path: Path) -> str:
    """Read *path* as UTF-8, returning "" if it is missing or unreadable.
    Used when recording candidate artifacts so a stray filesystem error never
    aborts leaderboard recording."""
    try:
        return path.read_text(encoding="utf-8") if path.is_file() else ""
    except OSError:
        return ""


def _build_posthoc_prompt(config: TaskConfig) -> str:
    """Build the run_evaluation prompt for a candidate's post-hoc eval. The
    candidate's per-eval directory is mounted as ``/workspace`` with the staged
    solution/build at its root, so paths are fixed regardless of candidate."""
    if config.mode == "inplace":
        return (
            f"Call run_evaluation with patch_path='/workspace/{config.solution_file}'. "
            + _EVAL_OUTPUT_RULE
        )
    build_path_arg = f"/workspace/{config.build_file}" if config.build_file else ""
    return (
        f"Call run_evaluation with solution_path='/workspace/{config.solution_file}', "
        f"build_path='{build_path_arg}'. " + _EVAL_OUTPUT_RULE
    )


def run_post_hoc_eval(
    config: TaskConfig,
    eval_cfg: dict,
    eval_ctr: ContainerInfo,
    workspace_id: str,
    workspace_path: Optional[Path] = None,
) -> tuple[bool, float, Optional[str]]:
    """Run an authoritative evaluation of a worker's solution. The candidate's
    per-eval directory (``_manager_eval_<workspace_id>/``) is mounted as
    ``/workspace`` with the staged solution/build at its root, and all eval
    artifacts land there. Returns ``(success, metric, info)``."""
    return _run_eval(
        config, eval_cfg, eval_ctr, _build_posthoc_prompt(config),
        f"_manager_eval_{workspace_id}", f"eval-{workspace_id}", workspace_path,
    )


def maybe_run_baseline_eval(
    config: TaskConfig,
    eval_cfg: dict,
    eval_env_vars: dict,
    workspace_path: Path,
    task_path: Path,
    start_generation: int,
    eval_ctx: _EvalCtx,
) -> None:
    """Run a one-time baseline evaluation at the start of a fresh run and write
    ``baseline.json`` to the workspace root.

    Only runs for inplace tasks or extracted tasks with a starting solution.
    Resume-safe (skips if ``baseline.json`` already exists or this is not a
    fresh run) and failure-safe (warns and continues; never aborts the run).
    """
    baseline_path = workspace_path / "baseline.json"
    eligible = config.mode == "inplace" or (
        config.mode == "extracted" and bool(config.starting_solution_dir)
    )
    if start_generation != 0 or baseline_path.exists() or not eligible:
        return

    # Stage inputs into the baseline eval dir (mounted as /workspace) and build
    # the prompt: pristine tree for inplace, or the staged starting solution for
    # extracted.
    eval_dir = workspace_path / "_manager_eval_baseline"
    if config.mode == "inplace":
        source = "pristine"
        _stage_eval_inputs(config, eval_dir, eval_ctx.mcp_json_text)
        prompt = (
            "Call run_evaluation with patch_path='' (an empty string) to evaluate the "
            "UNMODIFIED source tree as-is. Do not apply any patch. " + _EVAL_OUTPUT_RULE
        )
    else:
        source = "starting_solution"
        seed_dir = task_path / config.starting_solution_dir
        _stage_eval_inputs(config, eval_dir, eval_ctx.mcp_json_text, src_dir=seed_dir)
        build_path_arg = (
            f"/workspace/{config.build_file}"
            if config.build_file and (seed_dir / config.build_file).exists()
            else ""
        )
        prompt = (
            f"Call run_evaluation with solution_path='/workspace/{config.solution_file}', "
            f"build_path='{build_path_arg}'. " + _EVAL_OUTPUT_RULE
        )

    print("  Measuring baseline...")
    baseline_ctr: Optional[ContainerInfo] = None
    try:
        _setup_start = time.strftime("%Y-%m-%dT%H:%M:%S")
        _setup_t = time.perf_counter()
        baseline_ctr = _start_eval_container(
            config, eval_cfg, eval_dir, name="workspace__eval_baseline",
            env_vars={**eval_env_vars, "ASLO_TIMING_ID": "baseline"}, eval_ctx=eval_ctx,
        )
        write_span("container", "setup", _setup_start,
                   time.perf_counter() - _setup_t,
                   path=workspace_path / "timings.jsonl", id="baseline")
        ok, metric, info = _run_eval(
            config, eval_cfg, baseline_ctr, prompt,
            "_manager_eval_baseline", "eval-baseline", workspace_path,
        )
        if ok:
            baseline_data = {
                "metric": metric,
                "source": source,
                "info": info or "",
                "created_at": datetime.now().isoformat(),
            }
            baseline_path.write_text(json.dumps(baseline_data, indent=2), encoding="utf-8")
            print(f"  Baseline ({source}): {metric:.6f}")
            log_manager(workspace_path, "BASELINE", json.dumps(baseline_data, indent=2))
        else:
            print(f"  WARNING: baseline eval failed ({info}); continuing without baseline.json")
            log_manager(workspace_path, "BASELINE FAILED", str(info))
    except Exception as e:
        print(f"  WARNING: baseline eval error ({e}); continuing without baseline.json")
    finally:
        if baseline_ctr is not None:
            _tear_start = time.strftime("%Y-%m-%dT%H:%M:%S")
            _tear_t = time.perf_counter()
            try:
                remove_container(baseline_ctr.name)
            except Exception:
                pass
            write_span("container", "teardown", _tear_start,
                       time.perf_counter() - _tear_t,
                       path=workspace_path / "timings.jsonl", id="baseline")


# ---------------------------------------------------------------------------
# Constraint checking (LLM-based)
# ---------------------------------------------------------------------------

_VERDICT_RE = re.compile(
    r'\{\s*"verdict"\s*:\s*"(pass|fail)"', re.IGNORECASE
)


def parse_constraint_verdict(raw: str) -> tuple[bool, list[str]]:
    """Parse the LLM constraint check output.

    Scans all lines for a JSON object containing ``"verdict": "pass|fail"``.
    On ``"fail"``, extracts the ``violations`` array.  Fail-closed: returns
    ``(False, [reason])`` on any parse error.
    """
    if not raw or not isinstance(raw, str):
        return False, ["Constraint check produced no output"]
    for line in raw.strip().split("\n"):
        m = _VERDICT_RE.search(line)
        if not m:
            continue
        verdict = m.group(1).lower()
        if verdict == "pass":
            return True, []
        json_str = _extract_json_fragment(line[m.start():], "{")
        if json_str is None:
            json_str = _extract_json_fragment(raw[raw.index(m.group()):], "{")
        if json_str:
            try:
                obj = json.loads(json_str)
                violations = obj.get("violations", [])
                if isinstance(violations, list):
                    return False, [str(v) for v in violations]
            except (json.JSONDecodeError, ValueError):
                pass
        return False, ["Constraint violation detected but could not parse details"]
    # Also try multiline: the JSON block may span lines
    json_str = _extract_json_fragment(raw, "{")
    if json_str:
        try:
            obj = json.loads(json_str)
            if isinstance(obj.get("verdict"), str):
                if obj["verdict"].lower() == "pass":
                    return True, []
                violations = obj.get("violations", [])
                if isinstance(violations, list):
                    return False, [str(v) for v in violations]
                return False, ["Constraint violation detected but could not parse details"]
        except (json.JSONDecodeError, ValueError):
            pass
    return False, ["Constraint check produced unparseable output"]


def _build_constraint_prompt(
    config: TaskConfig,
    workspace_id: str,
    task_prompt: str,
) -> str:
    """Build the system prompt for the constraint check agent."""
    task_summary = task_prompt

    numbered = "\n".join(
        f"{i}. {c}" for i, c in enumerate(config.constraint_checks, 1)
    )

    if config.mode == "inplace":
        solution_section = (
            f"Read the patch at: /workspace/{config.solution_file}\n"
            "This is a git unified diff. Lines starting with - are removed, + are added.\n"
        )
        if config.source_root:
            solution_section += (
                f"The baseline source files referenced in the patch headers are available "
                f"at {config.source_root}/ inside this container. You may Read them "
                "for surrounding context if the patch alone is insufficient to judge a constraint.\n"
            )
    else:
        solution_section = (
            f"Read the solution at: /workspace/{config.solution_file}\n"
            "This is the complete solution source code.\n"
        )

    return (
        "You are a constraint auditor reviewing an optimization solution.\n"
        "\n"
        "## Task objective\n"
        f"{task_summary}\n"
        "\n"
        "## Solution\n"
        f"{solution_section}"
        "\n"
        "## Constraints\n"
        f"{numbered}\n"
        "\n"
        "## Instructions\n"
        "- Read the solution file above\n"
        "- Check each constraint against the actual code changes, not comments or claimed intent\n"
        "- For each constraint, determine if the solution violates it\n"
        "- Cite the constraint number and specific code evidence for any violation\n"
        "\n"
        "Output a JSON block with your verdict:\n"
        '```json\n'
        '{"verdict": "pass"}\n'
        '```\n'
        "or\n"
        '```json\n'
        '{"verdict": "fail", "violations": ["1: <description of how constraint 1 was violated>"]}\n'
        '```\n'
    )


class ConstraintResult:
    """Result of a constraint check: distinguishes real violations from infra errors."""

    __slots__ = ("passed", "violations", "infra_error")

    def __init__(self, passed: bool, violations: list[str], infra_error: Optional[str] = None):
        self.passed = passed
        self.violations = violations
        self.infra_error = infra_error


def _launch_constraint_check(
    config: TaskConfig,
    eval_cfg: dict,
    eval_ctr: ContainerInfo,
    workspace_id: str,
    workspace_path: Path,
    task_prompt: str,
) -> Optional[AgentBackend]:
    """Create a constraint-check agent in the candidate's eval container and
    fire "Engage" WITHOUT waiting. Returns the running agent, or ``None`` if
    launch failed (caller records that fail-closed as an infra error).
    """
    try:
        prompt = _build_constraint_prompt(config, workspace_id, task_prompt)
        # The eval container mounts _manager_eval_<ws_id> as /workspace, so nest
        # the constraint agent's logs in a subdir there. Keep the basename
        # _manager_constraint_<ws_id> so estimate_cost.classify_agent still
        # classifies it as manager_constraint.
        constraint_subdir = f"_manager_constraint_{workspace_id}"
        eval_dir = workspace_path / f"_manager_eval_{workspace_id}"
        log_dir = eval_dir / constraint_subdir
        log_dir.mkdir(parents=True, exist_ok=True)

        ctr_adjusted = dataclasses.replace(
            eval_ctr,
            workdir=f"/workspace/{constraint_subdir}",
            host_workdir=str(log_dir),
        )

        timeout = config.manager.constraint_check_timeout or 300
        per_check_cfg = {
            **eval_cfg,
            "model": {**eval_cfg["model"], "access_level": "read"},
            "label": f"constraint-{workspace_id}",
            "system_prompt": prompt,
            "timeout": timeout,
        }
        per_check_cfg.pop("mcp_config_path", None)
        per_check_cfg.pop("mcp_server", None)
        per_check_cfg["log_dir"] = str(log_dir)

        agent = create_agent(per_check_cfg, container=ctr_adjusted)
        agent.send_message("Engage.", tag="PROMPT")
        return agent
    except Exception:
        return None


def _collect_constraint_check(agent: Optional[AgentBackend]) -> ConstraintResult:
    """Wait on a launched constraint-check *agent* and parse its verdict.
    Fail-closed: a ``None`` agent (launch failure) or any error produces a
    failing result with ``infra_error`` set.
    """
    if agent is None:
        return ConstraintResult(False, [], infra_error="Constraint check failed to launch")
    try:
        agent.wait()
        if agent.returncode != 0:
            msg = f"Constraint check agent failed ({_agent_error_detail(agent)})"
            return ConstraintResult(False, [], infra_error=msg)
        raw = agent.result or ""
        passed, violations = parse_constraint_verdict(raw)
        return ConstraintResult(passed, violations)
    except Exception as e:
        return ConstraintResult(False, [], infra_error=str(e))


def run_constraint_check(
    config: TaskConfig,
    eval_cfg: dict,
    eval_ctr: ContainerInfo,
    workspace_id: str,
    workspace_path: Path,
    task_prompt: str,
) -> ConstraintResult:
    """LLM constraint review of a candidate's solution (launch + collect).

    Returns a :class:`ConstraintResult`.  Fail-closed: agent errors produce
    a failing result with ``infra_error`` set for diagnostics.
    """
    agent = _launch_constraint_check(
        config, eval_cfg, eval_ctr, workspace_id, workspace_path, task_prompt
    )
    return _collect_constraint_check(agent)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_manager(workspace_path: Path, role: str, content: str) -> None:
    """Append a role-labeled entry to ``manager.log``."""
    log_path = workspace_path / "manager.log"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*60}\n[{role}]\n{content}\n")


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def load_or_create_leaderboard(
    workspace_path: Path, config: TaskConfig, query: str
) -> ClusteredLeaderboard:
    lb_path = workspace_path / "leaderboard.json"
    if lb_path.exists():
        return ClusteredLeaderboard.load(lb_path)
    lb = ClusteredLeaderboard(query=query, higher_is_better=config.higher_is_better)
    lb.save(lb_path)
    return lb


def load_results_summary(workspace_path: Path) -> list[dict]:
    rs_path = workspace_path / "results_summary.json"
    if rs_path.exists():
        return json.loads(rs_path.read_text(encoding="utf-8"))
    return []


def save_results_summary(workspace_path: Path, summaries: list[dict]) -> None:
    rs_path = workspace_path / "results_summary.json"
    rs_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")


def compute_generation_number(lb: ClusteredLeaderboard) -> int:
    candidates = lb.get_all_candidates()
    if not candidates:
        return 0
    return max(c.generation for c in candidates) + 1


def count_total_candidates(lb: ClusteredLeaderboard) -> int:
    return len(lb.get_all_candidates())


# A candidate's directory, or a manager directory named after one.
_CANDIDATE_DIR = re.compile(r"gen\d+-(\d+)$")


def next_candidate_number(lb: ClusteredLeaderboard, workspace_path: Path) -> int:
    """The first candidate number that neither the leaderboard nor a directory uses.

    A discarded generation's ``genNN-MMMM`` directories stay on disk while the
    restored leaderboard forgets them, so counting the leaderboard alone would
    put the rerun's candidates into the discarded ones' directories.
    """
    on_disk = [
        int(match[1]) + 1
        for path in workspace_path.iterdir()
        if (match := _CANDIDATE_DIR.search(path.name))
    ]
    return max([count_total_candidates(lb), *on_disk])



# ---------------------------------------------------------------------------
# Signal handling
# ---------------------------------------------------------------------------

def install_signal_handlers():
    def cleanup(signum, frame):
        print(f"\nReceived signal {signum}. Cleaning up Docker containers...")
        subprocess.run(
            f"docker ps -q --filter name=workspace_ --filter name=ideas_ "
            "--filter name=summarize_ | xargs -r docker rm -f",
            shell=True, stderr=subprocess.DEVNULL,
        )
        sys.exit(1)
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)


# ---------------------------------------------------------------------------
# Main orchestration loop
# ---------------------------------------------------------------------------

def aslo_version() -> str:
    """ASLO's version, from VERSION.txt next to this script."""
    try:
        version = (Path(__file__).resolve().parent / "VERSION.txt").read_text(encoding="utf-8")
    except (OSError, ValueError):  # missing, unreadable or not UTF-8
        return "unknown"
    return version.strip() or "unknown"


def startup_banner() -> str:
    """The first line of every run: what is running, and its release status."""
    return f"ASLO {aslo_version()} (research preview)"


# Where the loaded NVIDIA driver reports its settings.
_NVIDIA_PARAMS = Path("/proc/driver/nvidia/params")


def gpu_profiling_warning(container: ContainerConfig) -> Optional[str]:
    """What to tell the operator when the run's containers cannot run ncu.

    The NVIDIA driver gives GPU performance counters only to processes with
    CAP_SYS_ADMIN, unless it was loaded with
    NVreg_RestrictProfilingToAdminUsers=0; it reports that setting as
    ``RmProfilingAdminOnly``. Root in a privileged container has the
    capability and root in an unprivileged one does not. (NVIDIA's
    ERR_NVGPUCTRPERM page says CAP_PERFMON is also enough from driver R565,
    but ncu run as root in a --cap-add PERFMON container still failed on
    driver 610.57.04, so this does not look at the driver version.) Returns
    None when ncu can work, or when the driver's setting cannot be read.
    """
    if container.privileged or not container.gpu:
        return None
    try:
        params = _NVIDIA_PARAMS.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not re.search(r"^RmProfilingAdminOnly:\s*1\s*$", params, re.MULTILINE):
        return None
    script = (Path(__file__).resolve().parent
              / "external/agent_wrappers/scripts/enable-gpu-profiling.sh")
    return (
        "WARNING: Nsight Compute (ncu) will fail in this run's containers with "
        "ERR_NVGPUCTRPERM.\n"
        "  The host's NVIDIA driver restricts GPU profiling to admin users "
        "(RmProfilingAdminOnly: 1)\n"
        "  and the containers do not start with --privileged. If the task uses ncu, "
        "stop the run and\n"
        f"  either run `sudo {script}`,\n"
        "  then reload the NVIDIA driver or reboot, or set \"privileged\": true in the "
        "task's\n"
        "  container block (README section \"Security\")."
    )


def run(task_path_str: str, token_files: Optional[dict[str, str]] = None):
    """Run the task at *task_path_str*.

    *token_files* maps a backend to its token file (``{"claude": path}``), for
    the models that run without a provider. The library reads each file at
    every launch; ASLO only passes the path on.
    """
    print(startup_banner(), flush=True)
    task_path = Path(task_path_str).resolve()
    repo_root = Path(__file__).resolve().parent
    token_files = {
        backend: str(Path(path).expanduser().absolute())
        for backend, path in (token_files or {}).items() if path
    }

    # 1. Load configuration
    try:
        config = load_task_config(str(task_path))
        reject_credential_env_vars(config.env_vars)
    except ValueError as e:
        print(f"task_config.json at {task_path} is invalid:", file=sys.stderr)
        for line in str(e).splitlines():
            if line.strip():
                print(f"  - {line.strip()}", file=sys.stderr)
        sys.exit(2)

    # Resolve per-stage models. Config fields are normalized to lists (see
    # config._normalize_models); pool-capable stages keep the full list while
    # single-only stages take the first entry. Unset overrides fall back to
    # manager.model.
    worker_models = config.worker.model
    # manager.model may be None when every stage is explicitly overridden
    # (config validation guarantees the overrides exist in that case, so the
    # `or config.manager.model` fallbacks below never dereference None).
    manager_model = config.manager.model[0] if config.manager.model else None
    ideas_models = config.manager.ideas_model or config.manager.model
    eval_model = (config.manager.eval_model or config.manager.model)[0]
    summarize_model = (config.manager.summarize_model or config.manager.model)[0]

    missing_flags = missing_token_file_flags(
        [*worker_models, *ideas_models, eval_model, summarize_model], token_files,
    )
    if missing_flags:
        print(f"Missing {' and '.join(missing_flags)}: a model without a provider "
              "authenticates with a token file named on the command line.",
              file=sys.stderr)
        sys.exit(2)

    workspace_path = (task_path / config.workspace_path).resolve()
    workspace_path.mkdir(parents=True, exist_ok=True)
    coord_path = workspace_path / ".coordination"
    coord_path.mkdir(exist_ok=True)
    mcp_utils_path = str((repo_root / "mcp_utils").resolve())
    task_prompt = (task_path / config.prompt_file).read_text(encoding="utf-8")
    prompts_dir = repo_root / "prompts"

    eval_dir = task_path / "eval"
    eval_host_path = str(eval_dir.resolve())
    has_mcp = (eval_dir / "mcp_server.py").exists()
    _MCP_JSON = json.dumps({
        "mcpServers": {
            "tools": {
                "command": "python3",
                "args": ["/workspace/eval/mcp_server.py"],
            }
        }
    }, indent=2) if has_mcp else ""
    _mcp_kw = {"mcp_config_path": "/workspace/mcp.json"} if has_mcp else {}

    if has_mcp:
        (workspace_path / "mcp.json").write_text(_MCP_JSON, encoding="utf-8")

    # Invariant mount/config inputs for per-eval containers (mcp_utils_path and
    # _MCP_JSON are function-locals, so bundle them for the baseline helper and
    # the batch loop).
    eval_ctx = _EvalCtx(
        eval_host_path=eval_host_path,
        coord_path=str(coord_path),
        mcp_utils_path=mcp_utils_path,
        mcp_json_text=_MCP_JSON,
    )

    eval_env_vars = dict(config.env_vars)
    if config.serialize_evaluation:
        eval_env_vars["SERIALIZE_EVALUATION"] = "true"

    config_snapshot = json.dumps(dataclasses.asdict(config), indent=2, default=str)
    log_manager(workspace_path, "CONFIG", config_snapshot)

    unchecked = restore_generation_snapshot(workspace_path)
    if unchecked is not None:
        message = (
            f"Generation {unchecked} was not checked before the previous run "
            f"stopped, so it is discarded: {' and '.join(RUN_STATE_FILES)} are "
            "as they were before it, and this run redoes it."
        )
        print(message)
        log_manager(workspace_path, "DISCARDED", message)

    # Base agent configs -- built once, per-instance fields overridden at call
    # sites. Pool-capable stages build one base cfg per model. The labelled
    # cumulative check below validates all of them before any work starts.
    ideas_access = "read" if config.mode == "inplace" else "none"
    ideas_base_cfgs = [
        {
            "model": {**m, "access_level": ideas_access, **token_file_entry(m, token_files)},
            "label": "",
            "timeout": config.manager.ideas_timeout,
            "verbose": config.manager.verbose,
            "system_prompt": "",
        }
        for m in ideas_models
    ]

    worker_base_cfgs = [
        {
            "model": {**m, "access_level": "full", **token_file_entry(m, token_files)},
            "label": "",
            "timeout": config.worker.timeout,
            "verbose": config.worker.verbose,
            "system_prompt": "",
            **_mcp_kw,
        }
        for m in worker_models
    ]

    # No "container" key here: every eval container is created via
    # _start_eval_container, which supplies a per-eval mount section. This
    # prevents any code path from accidentally reusing the shared parent mount.
    eval_base_cfg = {
        "model": {**eval_model, "access_level": "full",
                  **token_file_entry(eval_model, token_files)},
        "label": "",
        "timeout": config.manager.eval_timeout,
        "verbose": config.manager.verbose,
        "system_prompt": "",
        **_mcp_kw,
    }

    summarize_base_cfg = {
        "model": {**summarize_model, "access_level": "read",
                  **token_file_entry(summarize_model, token_files)},
        "label": "",
        "timeout": config.manager.summarize_timeout,
        "verbose": config.manager.verbose,
        "system_prompt": "",
    }

    checked_stages = stage_agent_configs(
        worker_base_cfgs,
        ideas_base_cfgs,
        eval_base_cfg,
        summarize_base_cfg,
        config.container,
        constraint_enabled=bool(config.constraint_checks),
    )
    models_report = "\n".join([
        format_models_report(
            worker_models, manager_model, ideas_models, eval_model, summarize_model,
        ),
        *format_auth_report(checked_stages),
    ])
    print(models_report)
    log_manager(workspace_path, "MODELS", models_report)
    profiling_warning = gpu_profiling_warning(config.container)
    if profiling_warning:
        print(profiling_warning, flush=True)
        log_manager(workspace_path, "WARNING", profiling_warning)

    preflight_failures = preflight_backend_credentials(checked_stages)
    if any(problem.kind == "token_file"
           for failure in preflight_failures for problem in failure.problems):
        exit_check_failure(preflight_failures, workspace_path, "at startup", "Nothing was run.")
    if preflight_failures:
        raise RuntimeError(
            "Agent preflight failed:\n  "
            + "\n  ".join(format_stage_problems(preflight_failures))
        )
    preflight_failures = preflight_backend_credentials(
        checked_stages,
        tier=CheckTier.LIVE,
        workspace_path=workspace_path,
    )
    if preflight_failures:
        exit_check_failure(preflight_failures, workspace_path, "at startup", "Nothing was run.")

    # 2. Signal handlers
    install_signal_handlers()

    # 3. Load state
    leaderboard = load_or_create_leaderboard(workspace_path, config, task_prompt)
    results_summary = load_results_summary(workspace_path)
    start_generation = compute_generation_number(leaderboard)
    candidate_counter = next_candidate_number(leaderboard, workspace_path)

    print(f"\n{'='*60}")
    print(f"Orchestrator starting")
    print(f"{'='*60}")
    print(f"Task:             {task_path}")
    print(f"Workspace:        {workspace_path}")
    print(f"Metric:           {'higher' if config.higher_is_better else 'lower'} is better")
    print(f"Start generation: {start_generation}")
    print(f"Target:           {config.num_generations}")
    print(f"Population:       {config.population_size}")
    print(f"Ideas per gen:    {config.num_ideas}")
    print(f"Max parallel:     {config.max_parallel}")
    print(f"{'='*60}\n")

    consecutive_failures = 0

    if config.constraint_checks:
        constraint_rules = (
            "## Constraint Rules\n"
            "Your solution will be reviewed by an automated constraint checker after evaluation.\n"
            "Violations will cause your solution to be rejected regardless of metric performance.\n\n"
            + "\n".join(f"{i}. {c}" for i, c in enumerate(config.constraint_checks, 1))
        )
    else:
        constraint_rules = ""

    if config.mode == "inplace" and config.source_root:
        source_context = (
            f"## Source Code Access\n"
            f"You have read access to the source tree at `{config.source_root}`. "
            f"Read source files to understand the architecture and diagnose bottlenecks — "
            f"identify what is structurally inefficient and why.\n\n"
            f"IMPORTANT: Your output is constrained to the structured format below. "
            f"Source reading informs your diagnosis; implementation details you find in "
            f"the code (variable names, specific APIs, thread layouts, algorithms) must NOT "
            f"appear in your output. The implementing agent has full source access and will "
            f"determine the implementation independently.\n"
        )
        tool_usage_instructions = (
            f"You may read source files under {config.source_root} for context. "
            f"Do NOT modify files or run commands. Output only the JSON array."
        )
    else:
        source_context = ""
        tool_usage_instructions = (
            "IMPORTANT: All results, summaries, and reference code are provided below. "
            "Do NOT use tools to read files, explore the filesystem, or run commands. "
            "Output your JSON response directly."
        )

    # Build starting_code_section for ideas prompts (extracted mode with seed solution).
    # NOTE: str.format() does not re-process substituted values, so raw braces in
    # the code are safe -- no escaping needed.
    starting_code_section = ""
    if config.starting_solution_dir and config.mode == "extracted":
        seed_dir = task_path / config.starting_solution_dir
        sol_file = seed_dir / config.solution_file
        if sol_file.exists():
            code = sol_file.read_text(encoding="utf-8")
            starting_code_section = (
                "## Starting Implementation\n"
                "Workers will begin with this working solution already in their workspace. "
                "You may propose improvements to this code or entirely different approaches.\n\n"
                f"### {config.solution_file}\n```cpp\n{code}\n```\n"
            )
            if config.build_file:
                build_path_seed = seed_dir / config.build_file
                if build_path_seed.exists():
                    build_code = build_path_seed.read_text(encoding="utf-8")
                    starting_code_section += (
                        f"\n### {config.build_file}\n```bash\n{build_code}\n```\n"
                    )
        else:
            print(f"  WARNING: starting_solution_dir configured but {sol_file} not found")

    # 3b. Baseline measurement (fresh runs only; writes baseline.json)
    maybe_run_baseline_eval(
        config, eval_base_cfg, eval_env_vars, workspace_path, task_path, start_generation,
        eval_ctx,
    )

    # 4. Generation loop. The live agent check runs at the end of every pass,
    # whether the generation finished or failed. A generation is kept once a
    # check after it passes; if the check fails, or the run stops first, the
    # generation is discarded.
    generation = start_generation
    snapshot_generation = None
    while generation < config.num_generations:
        # Once per generation number, not per attempt: a failed attempt may
        # already have saved candidates before the retry.
        if generation != snapshot_generation:
            save_generation_snapshot(workspace_path, generation)
            snapshot_generation = generation
        attempted = generation
        give_up = False
        print(f"\n{'='*60}")
        print(f"Generation {generation}")
        print(f"{'='*60}\n")

        try:
            # ---- Idea generation (sequential mixing across the ideas pool) ----
            # Split num_ideas into per-model shares and run the pooled models
            # one at a time, feeding each the ideas proposed so far this round
            # so they pick non-overlapping approaches. A single-model pool
            # collapses to one iteration (unchanged behavior).
            use_initial = generation == 0 or not results_summary
            template_path = str(
                prompts_dir / ("ideas_initial.md" if use_initial else "ideas_from_results.md")
            )
            results_text = "" if use_initial else format_results_text(results_summary)

            shares = allocate_idea_shares(config.num_ideas, len(ideas_models))
            print(
                f"  Ideas plan: {config.num_ideas} idea(s) across "
                f"{len(ideas_models)} model(s): "
                + ", ".join(
                    f"{format_model_id(m)}={k}" for m, k in zip(ideas_models, shares)
                )
            )
            ideas: list[dict] = []
            idea_models: list[dict] = []  # producing model per accumulated idea

            for j, (imodel, base_cfg, k_i) in enumerate(
                zip(ideas_models, ideas_base_cfgs, shares)
            ):
                if k_i <= 0:
                    continue
                model_id = format_model_id(imodel)
                common_vars = dict(
                    n=k_i, query=task_prompt,
                    constraint_rules=constraint_rules,
                    source_context=source_context,
                    tool_usage_instructions=tool_usage_instructions,
                    starting_code_section=starting_code_section,
                    already_proposed_section=format_already_proposed(ideas),
                )
                if use_initial:
                    filled = render_template(template_path, **common_vars)
                else:
                    filled = render_template(
                        template_path,
                        metric_direction=metric_direction_text(config),
                        results_text=results_text,
                        **common_vars,
                    )

                log_manager(
                    workspace_path, f"PROMPT (ideas {model_id} share={k_i})", filled
                )
                max_attempts = 1 + config.ideas_max_retries
                model_ideas: Optional[list[dict]] = None
                for attempt in range(1, max_attempts + 1):
                    suffix = "" if attempt == 1 else f"_retry{attempt - 1}"
                    ideas_log = unused_dir(
                        workspace_path, f"_manager_ideas_gen{generation:02d}_m{j:02d}")
                    print(
                        f"  Generating {k_i} idea(s) with {model_id} "
                        f"(attempt {attempt}/{max_attempts})..."
                    )

                    ideas_log.mkdir(parents=True, exist_ok=True)
                    ideas_container_section = _manager_container_cfg(
                        config.container,
                        host_workspace=str(ideas_log.resolve()),
                    )
                    ideas_cfg = {
                        **base_cfg,
                        "label": "ideas",
                        "log_dir": str(ideas_log),
                        "system_prompt": filled,
                        "container": ideas_container_section,
                    }
                    ideas_ctr = create_container(
                        ideas_cfg, name=f"ideas_gen{generation:02d}_m{j:02d}{suffix}"
                    )
                    try:
                        ideas_agent = create_agent(ideas_cfg, container=ideas_ctr)

                        ideas_agent.send_message("Engage.", tag="PROMPT")
                        if config.manager_wrap_up_warning_time > 0 and base_cfg["timeout"]:
                            wrapup_delay = max(0, base_cfg["timeout"] - config.manager_wrap_up_warning_time)
                            ideas_agent.schedule_wrapup(wrapup_delay,
                                "STOP. Time is almost up. Output your response now. "
                                "Do not make any more tool calls. Return your JSON array immediately.")
                        ideas_agent.wait()

                        if ideas_agent.timed_out:
                            print(f"  WARNING: Ideas ({model_id}) attempt {attempt}/{max_attempts} timed out")
                            continue
                        if ideas_agent.returncode != 0:
                            print(f"  WARNING: Ideas ({model_id}) attempt {attempt}/{max_attempts} failed "
                                  f"({_agent_error_detail(ideas_agent)})")
                            continue

                        ideas_output = ideas_agent.result or ""
                        log_manager(workspace_path, f"RESPONSE (ideas {model_id})", ideas_output)
                        model_ideas = parse_ideas_json(ideas_output, k_i)
                        if model_ideas is not None:
                            break

                        reason = "empty response" if not ideas_output.strip() else "parse error"
                        print(f"  WARNING: Ideas ({model_id}) attempt {attempt}/{max_attempts} failed ({reason})")
                    finally:
                        remove_container(ideas_ctr.name)

                if model_ideas is None:
                    raise RuntimeError(
                        f"Ideas generation failed after {max_attempts} attempts "
                        f"for model {model_id} in generation {generation}")

                ideas.extend(model_ideas)
                idea_models.extend([imodel] * len(model_ideas))

            print(f"  Ideas ({len(ideas)}):")
            for i, idea in enumerate(ideas):
                target = idea["target"][:80]
                print(f"    [{i}] ({format_model_id(idea_models[i])}) "
                      f"{target}{'...' if len(idea['target']) > 80 else ''}")

            # Idea -> model distribution (visibility into idea diversity)
            idea_dist = summarize_model_distribution(idea_models)
            idea_layout = "\n".join(
                f"  idea[{i}] <- {format_model_id(idea_models[i])}: {idea['target']}"
                for i, idea in enumerate(ideas)
            )
            print(f"  Idea model distribution: {idea_dist}")
            log_manager(
                workspace_path,
                "IDEAS MODEL DISTRIBUTION",
                f"generation {generation}: {idea_dist}\n{idea_layout}",
            )

            # ---- Assign cluster IDs ----
            cluster_ids = leaderboard.get_next_cluster_ids(len(ideas))
            for cid, idea in zip(cluster_ids, ideas):
                leaderboard.add_cluster(cid, format_idea_for_display(idea))
            leaderboard.save(workspace_path / "leaderboard.json")

            # ---- Build candidate assignments ----
            # Worker models are assigned per (idea, replica) so multiple workers
            # on the same idea cover different models -- not naive idx%N, which
            # locks idea i to model i%N whenever num_ideas is a multiple of the
            # pool size. worker_model_index selects the matching validated base
            # cfg at dispatch; model is the raw block for attribution.
            tasks_per_idea = max(1, config.population_size // len(ideas))
            num_candidates = tasks_per_idea * len(ideas)
            candidates: list[dict] = []
            for idx in range(num_candidates):
                idea_idx = idx % len(ideas)
                ws_id = f"gen{generation:02d}-{candidate_counter:04d}"
                candidate_counter += 1
                replica = idx // len(ideas)
                w_model_index = replica % len(worker_models)
                candidates.append({
                    "workspace_id": ws_id,
                    "cluster_id": cluster_ids[idea_idx],
                    "idea": ideas[idea_idx],
                    "reference_workspaces": ideas[idea_idx].get("reference_workspaces", []),
                    "worker_model_index": w_model_index,
                    "model": worker_model_for(idx, worker_models, num_ideas=len(ideas)),
                })

            print(f"  Dispatching {num_candidates} candidates (max {config.max_parallel} parallel)...")

            # Worker -> model distribution (visibility into execution diversity)
            worker_dist = summarize_model_distribution([c["model"] for c in candidates])
            worker_layout = "\n".join(
                f"  {c['workspace_id']} [cluster {c['cluster_id']}] <- "
                f"{format_model_id(c['model'])}"
                for c in candidates
            )
            print(f"  Worker model distribution: {worker_dist}")
            log_manager(
                workspace_path,
                "WORKERS MODEL DISTRIBUTION",
                f"generation {generation}: {worker_dist}\n{worker_layout}",
            )

            # ---- Dispatch workers in batches ----
            completed = 0
            for batch in batched(candidates, config.max_parallel):
                workers: list[tuple[dict, ContainerInfo, AgentBackend]] = []
                created_containers: list[ContainerInfo] = []
                try:
                    for candidate in batch:
                        ws_id = candidate["workspace_id"]
                        (workspace_path / ws_id).mkdir(parents=True, exist_ok=True)
                        if _MCP_JSON:
                            (workspace_path / ws_id / "mcp.json").write_text(
                                _MCP_JSON, encoding="utf-8")

                        # Copy starting solution files for gen0 extracted tasks
                        if config.starting_solution_dir and generation == 0 and config.mode == "extracted":
                            seed_dir = task_path / config.starting_solution_dir
                            if seed_dir.is_dir():
                                for f in seed_dir.iterdir():
                                    if f.is_file():
                                        shutil.copy2(f, workspace_path / ws_id / f.name)

                        approach = build_assigned_approach_section(
                            candidate["idea"],
                            candidate["reference_workspaces"],
                            config, workspace_path,
                            target_workspace_id=ws_id,
                        )

                        if config.mode == "inplace":
                            worker_template = str(prompts_dir / "worker_inplace.md")
                        else:
                            worker_template = str(prompts_dir / "worker.md")

                        starting_solution_section = ""
                        if config.starting_solution_dir and generation == 0 and config.mode == "extracted":
                            # Deliberately says nothing about how good the seed is:
                            # it ranges from a promoted champion to an intentionally
                            # naive reference, and asserting either misleads half the
                            # tasks. Profiling decides whether to refine or replace.
                            starting_solution_section = (
                                f"**STARTING SOLUTION**: Your workspace already contains a working solution "
                                f"({config.solution_file} and {config.build_file}) that passes evaluation. "
                                f"Run the evaluation first to get its metric, then profile it. Use that "
                                f"evidence to decide whether to make targeted changes or replace the "
                                f"approach entirely."
                            )

                        template_vars = dict(
                            workspace_id=ws_id,
                            metric_direction="HIGHER" if config.higher_is_better else "LOWER",
                            task_prompt=task_prompt,
                            assigned_approach_section=approach,
                            constraint_rules=constraint_rules,
                            starting_solution_section=starting_solution_section,
                        )
                        if config.mode == "inplace":
                            template_vars["source_root"] = config.source_root

                        worker_prompt = render_template(worker_template, **template_vars)

                        host_ws = str((workspace_path / ws_id).resolve())
                        worker_env_vars = dict(config.env_vars)
                        if config.serialize_evaluation:
                            worker_env_vars["SERIALIZE_EVALUATION"] = "true"
                        worker_env_vars["ASLO_TIMING_ID"] = ws_id

                        container_section = _container_cfg_with_mounts(
                            config.container, host_workspace=host_ws,
                            eval_host_path=eval_host_path, coord_path=str(coord_path),
                            mcp_utils_path=mcp_utils_path,
                        )
                        worker_base_cfg = worker_base_cfgs[candidate["worker_model_index"]]
                        worker_cfg = {
                            **worker_base_cfg,
                            "label": ws_id,
                            "log_dir": str(workspace_path / ws_id),
                            "system_prompt": worker_prompt,
                            "container": container_section,
                        }
                        ctr = create_container(worker_cfg, name=f"workspace_{ws_id}", env_vars=worker_env_vars)
                        created_containers.append(ctr)
                        agent = create_agent(worker_cfg, container=ctr)

                        agent.send_message("Engage.", tag="PROMPT")

                        if config.worker_wrap_up_warning_time > 0 and worker_base_cfg["timeout"]:
                            wrapup_delay = max(0, worker_base_cfg["timeout"] - config.worker_wrap_up_warning_time)
                            wrapup_content = (
                                "STOP. Time is almost up. Do not start any new tool calls or experiments. "
                                "Save your current best solution and write result.json immediately. "
                                "Then report your final status."
                            )
                            agent.schedule_wrapup(wrapup_delay, wrapup_content)
                            log_manager(workspace_path, f"WRAPUP ({ws_id})", wrapup_content)

                        workers.append((candidate, ctr, agent))

                        if config.launch_delay > 0:
                            time.sleep(config.launch_delay)

                    # Wait for batch
                    for candidate, ctr, agent in workers:
                        ws_id = candidate["workspace_id"]
                        agent.wait()
                        remove_container(ctr.name)
                    created_containers.clear()

                    # Post-hoc evaluation (parallel): launch every candidate's
                    # eval container together, then collect. Each candidate's
                    # _manager_eval_<ws_id> dir is staged and mounted as
                    # /workspace so its artifacts stay isolated. Cold builds
                    # overlap (bounded by build slots) while GPU sweeps serialize
                    # via benchmark_lock; constraint checks then run concurrently.
                    worst = float("-inf") if config.higher_is_better else float("inf")

                    # -- Phase 1: stage + launch all eval agents (no waiting) --
                    eval_jobs: list[dict] = []
                    n_evalable = sum(
                        1 for c, _, _ in workers
                        if _solution_is_usable(
                            workspace_path / c["workspace_id"] / config.solution_file)
                    )
                    print(f"  Launching {n_evalable} post-hoc evals...")
                    for candidate, ctr, agent in workers:
                        ws_id = candidate["workspace_id"]

                        # Robustness: a worker may finish without producing a
                        # usable solution file -- missing (reverted all edits,
                        # crashed, timed out) or empty/whitespace-only (a 0-byte
                        # patch makes git apply fail). Record it as a failed
                        # candidate and skip its eval rather than letting it
                        # abort the generation and discard the other candidates.
                        src_dir = workspace_path / ws_id
                        if not _solution_is_usable(src_dir / config.solution_file):
                            leaderboard.add_candidate(Candidate(
                                workspace_id=ws_id,
                                metric=worst,
                                generation=generation,
                                code="",
                                build_code="",
                                success=False,
                                error=f"Worker produced no usable {config.solution_file}",
                                cluster=candidate["cluster_id"],
                                violations=[],
                                model=candidate["model"],
                            ))
                            leaderboard.save(workspace_path / "leaderboard.json")
                            completed += 1
                            print(f"    [{completed}/{num_candidates}] \u2717 {ws_id} "
                                  f"[cluster {candidate['cluster_id']}] "
                                  f"(no usable {config.solution_file})")
                            continue

                        # Launch is best-effort per candidate: a staging, docker,
                        # or agent-spawn failure (more likely with many
                        # simultaneous containers) records this candidate as
                        # failed and moves on -- it must not abort the batch and
                        # discard the candidates already launched.
                        eval_ctr = None
                        try:
                            eval_dir = workspace_path / f"_manager_eval_{ws_id}"
                            _stage_eval_inputs(
                                config, eval_dir, eval_ctx.mcp_json_text,
                                src_dir=src_dir,
                            )
                            _setup_start = time.strftime("%Y-%m-%dT%H:%M:%S")
                            _setup_t = time.perf_counter()
                            eval_ctr = _start_eval_container(
                                config, eval_base_cfg, eval_dir,
                                name=f"workspace__eval_{ws_id}",
                                env_vars={**eval_env_vars, "ASLO_TIMING_ID": ws_id},
                                eval_ctx=eval_ctx,
                            )
                            write_span("container", "setup", _setup_start,
                                       time.perf_counter() - _setup_t,
                                       path=workspace_path / "timings.jsonl", id=ws_id)
                            created_containers.append(eval_ctr)

                            eval_agent = _launch_eval(
                                eval_base_cfg, eval_ctr, _build_posthoc_prompt(config),
                                f"_manager_eval_{ws_id}", f"eval-{ws_id}", workspace_path,
                            )
                        except Exception as e:
                            if eval_ctr is not None:
                                try:
                                    remove_container(eval_ctr.name)
                                except Exception:
                                    pass
                                created_containers = [
                                    c for c in created_containers if c.name != eval_ctr.name
                                ]
                            leaderboard.add_candidate(Candidate(
                                workspace_id=ws_id,
                                metric=worst,
                                generation=generation,
                                code="",
                                build_code="",
                                success=False,
                                error=f"Eval launch failed: {e}",
                                cluster=candidate["cluster_id"],
                                violations=[],
                                model=candidate["model"],
                            ))
                            leaderboard.save(workspace_path / "leaderboard.json")
                            completed += 1
                            print(f"    [{completed}/{num_candidates}] \u2717 {ws_id} "
                                  f"[cluster {candidate['cluster_id']}] (launch failed: {e})")
                            continue

                        eval_jobs.append({
                            "candidate": candidate,
                            "ws_id": ws_id,
                            "eval_ctr": eval_ctr,
                            "eval_agent": eval_agent,
                        })
                        print(f"    -> launched eval {ws_id} [cluster {candidate['cluster_id']}]")

                    if eval_jobs:
                        print("  All evals launched; waiting for builds + serialized sweeps...")

                    # -- Phase 2: collect eval results (builds/sweeps overlap) --
                    for job in eval_jobs:
                        ms, metric, info = _collect_eval(config, job["eval_agent"])
                        job["metric_success"] = ms
                        job["metric"] = metric
                        job["info"] = info
                        job["violations"] = []
                        job["constraint_error"] = None
                        m_str = f"{metric:.6f}" if (ms and metric is not None) else "FAIL"
                        print(f"    eval done: {job['ws_id']} (metric: {m_str})")

                    # -- Phase 3: constraint checks (launch all, then wait all) --
                    if config.constraint_checks:
                        pending = [j for j in eval_jobs if j["metric_success"]]
                        if pending:
                            print(f"  Running {len(pending)} constraint checks...")
                        for job in pending:
                            job["cagent"] = _launch_constraint_check(
                                config, eval_base_cfg, job["eval_ctr"],
                                job["ws_id"], workspace_path, task_prompt,
                            )
                        for job in pending:
                            cr = _collect_constraint_check(job["cagent"])
                            job["violations"] = cr.violations
                            job["constraint_error"] = cr.infra_error
                            if not cr.passed:
                                job["metric_success"] = False
                                if cr.infra_error:
                                    job["info"] = f"Constraint check failed (infra): {cr.infra_error}"
                                else:
                                    job["info"] = "Constraint violations: " + "; ".join(cr.violations)

                    # -- Phase 4: teardown containers + record candidates --
                    for job in eval_jobs:
                        candidate = job["candidate"]
                        ws_id = job["ws_id"]
                        eval_ctr = job["eval_ctr"]
                        metric_success = job["metric_success"]
                        metric = job["metric"]
                        info = job["info"]
                        violations = job["violations"]
                        constraint_error = job["constraint_error"]

                        # Teardown is best-effort: a docker hiccup removing one
                        # container must not prevent recording this candidate or
                        # the remaining ones. Drop it from created_containers
                        # regardless so the batch finally doesn't retry forever.
                        try:
                            _tear_start = time.strftime("%Y-%m-%dT%H:%M:%S")
                            _tear_t = time.perf_counter()
                            remove_container(eval_ctr.name)
                            write_span("container", "teardown", _tear_start,
                                       time.perf_counter() - _tear_t,
                                       path=workspace_path / "timings.jsonl", id=ws_id)
                        except Exception:
                            pass
                        created_containers = [c for c in created_containers if c.name != eval_ctr.name]

                        code = _safe_read_text(workspace_path / ws_id / config.solution_file)
                        build_code = ""
                        if config.build_file:
                            build_code = _safe_read_text(workspace_path / ws_id / config.build_file)

                        candidate_metric = metric if metric_success else (metric if violations else worst)
                        try:
                            lb_candidate = Candidate(
                                workspace_id=ws_id,
                                metric=candidate_metric,
                                generation=generation,
                                code=code,
                                build_code=build_code,
                                success=metric_success,
                                error=None if metric_success else (info or "Evaluation failed"),
                                cluster=candidate["cluster_id"],
                                violations=violations,
                                model=candidate["model"],
                            )
                            leaderboard.add_candidate(lb_candidate)
                            leaderboard.save(workspace_path / "leaderboard.json")
                        except Exception as e:
                            print(f"    WARNING: failed to record {ws_id}: {e}")

                        completed += 1
                        status = "✓" if metric_success else ("⚠" if (violations or constraint_error) else "✗")
                        metric_str = f"{metric:.6f}" if metric is not None else "N/A"
                        if constraint_error:
                            suffix = f" [CONSTRAINT CHECK ERROR: {constraint_error}]"
                        elif violations:
                            suffix = " [constraint violation]"
                        else:
                            suffix = ""
                        print(f"    [{completed}/{num_candidates}] {status} {ws_id} "
                              f"[cluster {candidate['cluster_id']}] (metric: {metric_str}){suffix}")

                    created_containers.clear()

                finally:
                    for leftover in created_containers:
                        try:
                            remove_container(leftover.name)
                        except Exception:
                            pass

            # ---- Summarize solutions ----
            print("  Summarizing solutions...")
            summary_log = unused_dir(workspace_path, f"_manager_summarize_gen{generation:02d}")
            solutions_dir = summary_log / "solutions"
            solutions_dir.mkdir(parents=True, exist_ok=True)

            solutions_block_parts: list[str] = []
            summarizable = [
                c for c in candidates
                if (workspace_path / c["workspace_id"] / config.solution_file).exists()
            ]
            for c in summarizable:
                ws_id = c["workspace_id"]
                lb_cand = next(
                    (x for x in leaderboard.get_all_candidates() if x.workspace_id == ws_id),
                    None,
                )

                ws_sol_dir = solutions_dir / ws_id
                ws_sol_dir.mkdir(parents=True, exist_ok=True)
                sol_src = workspace_path / ws_id / config.solution_file
                shutil.copy2(sol_src, ws_sol_dir / config.solution_file)
                if config.build_file:
                    bp = workspace_path / ws_id / config.build_file
                    if bp.exists():
                        shutil.copy2(bp, ws_sol_dir / config.build_file)

                learnings_src = workspace_path / ws_id / "learnings.json"
                if learnings_src.exists():
                    shutil.copy2(learnings_src, ws_sol_dir / "learnings.json")
                elif config.learnings_fallback_max_chars > 0:
                    journal_path = workspace_path / ws_id / "journal.txt"
                    journal_text = extract_journal_learnings(journal_path, config.learnings_fallback_max_chars)
                    if journal_text:
                        (ws_sol_dir / "reasoning_log.txt").write_text(journal_text, encoding="utf-8")

                parts = [
                    f"### Workspace {ws_id}",
                    f"Assigned target: {c['idea']['target']}",
                ]
                if lb_cand:
                    status = "SUCCESS" if lb_cand.success else "FAILURE"
                    parts.append(f"Evaluation result: {status}, metric={lb_cand.metric}")
                    if lb_cand.error:
                        parts.append(f"Eval error: {lb_cand.error}")
                    if lb_cand.violations:
                        parts.append(f"CONSTRAINT VIOLATIONS: {'; '.join(lb_cand.violations)}")
                container_sol_dir = f"/workspace/solutions/{ws_id}"
                parts.append(f"Solution file: {container_sol_dir}/{config.solution_file}")
                if config.build_file and (ws_sol_dir / config.build_file).exists():
                    parts.append(f"Build file: {container_sol_dir}/{config.build_file}")
                learnings_abs = ws_sol_dir / "learnings.json"
                reasoning_abs = ws_sol_dir / "reasoning_log.txt"
                if learnings_abs.exists():
                    parts.append(f"Learnings file: {container_sol_dir}/learnings.json")
                elif reasoning_abs.exists():
                    parts.append(f"Worker reasoning log (no learnings.json): {container_sol_dir}/reasoning_log.txt")
                solutions_block_parts.append("\n".join(parts))

            summaries_map: dict[str, dict[str, str]] = {}
            if solutions_block_parts:
                summary_prompt = render_template(
                    str(prompts_dir / "summarize.md"),
                    solutions_block="\n\n".join(solutions_block_parts),
                )
                log_manager(workspace_path, "PROMPT (summarize)", summary_prompt)
                try:
                    summary_container_section = _manager_container_cfg(
                        config.container,
                        host_workspace=str(summary_log.resolve()),
                    )
                    summary_cfg = {
                        **summarize_base_cfg,
                        "label": "summarize",
                        "log_dir": str(summary_log),
                        "system_prompt": summary_prompt,
                        "container": summary_container_section,
                    }
                    summary_ctr = create_container(summary_cfg, name=f"summarize_gen{generation:02d}")
                    try:
                        summary_agent = create_agent(summary_cfg, container=summary_ctr)

                        summary_agent.send_message("Engage.", tag="PROMPT")
                        if config.manager_wrap_up_warning_time > 0 and summarize_base_cfg["timeout"]:
                            wrapup_delay = max(0, summarize_base_cfg["timeout"] - config.manager_wrap_up_warning_time)
                            summary_agent.schedule_wrapup(wrapup_delay,
                                "STOP. Time is almost up. Output your response now. "
                                "Do not make any more tool calls. Return your JSON summaries immediately.")
                        summary_agent.wait()
                        if summary_agent.returncode != 0:
                            raise RuntimeError(f"Summarize agent failed ({_agent_error_detail(summary_agent)})")
                        summary_output = summary_agent.result or ""
                        log_manager(workspace_path, "RESPONSE (summarize)", summary_output)
                        parsed = parse_summaries_json(summary_output)
                        if parsed:
                            for item in parsed:
                                entry = {
                                    "summary": item["summary"],
                                    "learnings": item.get("learnings", ""),
                                }
                                if item.get("roofline"):
                                    entry["roofline"] = item["roofline"]
                                summaries_map[item["workspace_id"]] = entry
                    finally:
                        remove_container(summary_ctr.name)
                except Exception as e:
                    print(f"  WARNING: Summarization failed: {e}")

            # Update results_summary.json
            for c in candidates:
                ws_id = c["workspace_id"]
                lb_cand = next(
                    (x for x in leaderboard.get_all_candidates() if x.workspace_id == ws_id),
                    None,
                )
                ws_summary = summaries_map.get(ws_id, {})
                summary_text = ws_summary.get("summary", "Summary unavailable")
                learnings_text = ws_summary.get("learnings", "")
                roofline_text = ws_summary.get("roofline", "")
                log_manager(workspace_path, f"SUMMARY ({ws_id})", summary_text)
                entry = {
                    "generation": generation,
                    "cluster_id": c["cluster_id"],
                    "idea_target": c["idea"]["target"],
                    "summary": summary_text,
                    "learnings": learnings_text,
                    "metric": lb_cand.metric if lb_cand else None,
                    "workspace_id": ws_id,
                    "success": lb_cand.success if lb_cand else False,
                }
                if roofline_text:
                    entry["roofline"] = roofline_text
                results_summary.append(entry)
            save_results_summary(workspace_path, results_summary)

            # ---- Generation summary ----
            gen_candidates = leaderboard.get_current_generation_candidates(generation)
            successful = [c for c in gen_candidates if c.success]
            print(f"\n  Generation {generation} Summary:")
            print(f"    Total: {len(gen_candidates)}  Successful: {len(successful)}")
            if successful:
                if config.higher_is_better:
                    best = max(successful, key=lambda c: c.metric)
                else:
                    best = min(successful, key=lambda c: c.metric)
                print(f"    Best: {best.metric:.6f} ({best.workspace_id})")

            consecutive_failures = 0
            generation += 1

        except Exception as e:
            print(f"\n  ERROR: Generation {generation} failed: {e}")
            import traceback
            traceback.print_exc()
            consecutive_failures += 1
            give_up = consecutive_failures >= MAX_CONSECUTIVE_FAILURES

        print(f"  Checking agents at the end of generation {attempted}...")
        probe_failures = end_probe(checked_stages, workspace_path, attempted)
        if probe_failures:
            restore_generation_snapshot(workspace_path)
            exit_check_failure(
                probe_failures, workspace_path,
                f"at the end of generation {attempted}, "
                f"{END_PROBE_ATTEMPTS} times",
                f"Generation {attempted} was discarded: "
                f"{' and '.join(RUN_STATE_FILES)} are as they were before it, "
                "so running the same command again redoes it.",
            )
        if generation != attempted or give_up:
            drop_generation_snapshot(workspace_path)
        if give_up:
            print(f"\n  FATAL: {MAX_CONSECUTIVE_FAILURES} consecutive failures. Stopping.")
            break

    # Final summary
    print(f"\n{'='*60}")
    print("Optimization Complete")
    print(f"{'='*60}")
    all_cands = leaderboard.get_all_candidates()
    successful_all = leaderboard.get_successful_candidates()
    print(f"Total candidates: {len(all_cands)}")
    print(f"Successful:       {len(successful_all)}")
    print(f"Clusters:         {len(leaderboard.clusters)}")
    if successful_all:
        if config.higher_is_better:
            best = max(successful_all, key=lambda c: c.metric)
        else:
            best = min(successful_all, key=lambda c: c.metric)
        print(f"Best metric:      {best.metric:.6f} ({best.workspace_id})")
    print(f"Leaderboard:      {workspace_path / 'leaderboard.json'}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-agent optimization orchestrator",
    )
    parser.add_argument("task_path",
                        help="Path to the task directory (e.g. tasks/fft_cpu)")
    for backend, flag in TOKEN_FILE_FLAGS.items():
        parser.add_argument(flag, metavar="PATH", dest=f"{backend}_token_file",
                            help=f"File holding the {backend} token, for models "
                                 "without a provider")
    args = parser.parse_args()
    run(args.task_path, token_files={
        backend: getattr(args, f"{backend}_token_file") for backend in TOKEN_FILE_FLAGS
    })
