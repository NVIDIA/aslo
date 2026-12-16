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

"""Agent-based baseline runner for the GPU FFT task.

Drives one agent through every eval-server MCP tool (run_evaluation,
run_on_gpu, nsys, ncu, disasm, ncu_source, get_metric_info) via the full
agent_wrappers pipeline: Docker container provisioning, CLI agent launch, and
MCP stdio transport.  Validates permissions, sandboxing, and credential setup
-- the same path real orchestration runs use.

Prerequisites:
    - Python >= 3.10 with ``pip install -e external/agent_wrappers/``
    - Docker with nvidia-container-toolkit
    - ``agent_fft_gpu`` image built via tasks/fft_gpu/docker/build_agent_container.sh
    - Without --provider, a token file for the backend, named with
      --claude-token-file or --codex-token-file (see "Credentials" in the ASLO
      README)

Usage:
    python3 profile_worker.py [solution_dir] [--label <label>] \\
        --backend claude|codex [--model <name>] [--provider <name>] [--timeout <seconds>] \\
        [--claude-token-file <path>] [--codex-token-file <path>]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from agent_wrappers import (
    CheckTier,
    check_config,
    create_agent,
    create_container,
    remove_container,
)

_SCRIPT_DIR = Path(__file__).resolve().parent
_EVAL_DIR = (_SCRIPT_DIR / ".." / "eval").resolve()
_IMAGE = "agent_fft_gpu"


def _task_privileged() -> bool:
    """``container.privileged`` of this task's task_config.json, so the
    baseline's containers start the way the orchestrator's do."""
    spec = importlib.util.spec_from_file_location(
        "aslo_config", _SCRIPT_DIR.parent.parent.parent / "config.py")
    aslo_config = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = aslo_config
    spec.loader.exec_module(aslo_config)
    return aslo_config.load_task_config(str(_SCRIPT_DIR.parent)).container.privileged


_MODEL_DEFAULTS: dict[str, dict] = {
    "claude": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
    "codex": {"backend": "codex", "name": "gpt-6-astra", "effort": "xhigh"},
}

_DEFAULT_TIMEOUT = 1800

_MCP_JSON = json.dumps(
    {
        "mcpServers": {
            "tools": {
                "command": "python3",
                "args": ["/workspace/eval/mcp_server.py"],
            }
        }
    },
    indent=2,
)

_SYSTEM_PROMPT = """\
You have MCP tools. Execute these steps in order:
1. Call run_evaluation(solution_path="/workspace/solution.cu", build_path="/workspace/build.sh").
2. Call run_on_gpu(command="nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv", cwd="/workspace").
3. Call run_nsys_profile(solution_path="/workspace/solution.cu", build_path="/workspace/build.sh", extra_args="").
4. Call run_ncu_profile(solution_path="/workspace/solution.cu", build_path="/workspace/build.sh", extra_args="").
5. Call run_cuda_disasm(solution_path="/workspace/solution.cu", build_path="/workspace/build.sh").
6. Call run_ncu_source(solution_path="/workspace/solution.cu", build_path="/workspace/build.sh").
7. Call get_metric_info().
In your final message, paste each tool's result field verbatim under these exact headers.
Plain text only: no code fences, no Markdown, and nothing before the first header.
=== EVAL ===
<result>
=== RUN_ON_GPU ===
<result>
=== NSYS ===
<result>
=== NCU ===
<result>
=== DISASM ===
<result>
=== NCU_SOURCE ===
<result>
=== METRIC_INFO ===
<result>"""

# Global for signal handler access
_active_container: str | None = None


def _cleanup_handler(signum, _frame):
    if _active_container:
        remove_container(_active_container)
    sys.exit(1)


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# ---- Preflight ----

def _check_solution(solution_dir: Path) -> None:
    for name in ("solution.cu", "build.sh"):
        if not (solution_dir / name).is_file():
            print(f"ERROR: {name} not found in {solution_dir}", file=sys.stderr)
            sys.exit(1)


# ---- Result parsing ----

_SECTION_HEADERS = {
    "=== EVAL ===": "eval",
    "=== RUN_ON_GPU ===": "run_on_gpu",
    "=== NSYS ===": "nsys",
    "=== NCU ===": "ncu",
    "=== DISASM ===": "disasm",
    "=== NCU_SOURCE ===": "ncu_source",
    "=== METRIC_INFO ===": "metric_info",
}

# A line that only opens or closes a Markdown code block: ``` or ```text.
_FENCE_LINE = re.compile(r"```[\w.+-]*")


def _split_sections(raw: str) -> dict[str, str]:
    """Split agent output on the === <TOOL> === headers, dropping code-fence lines."""
    sections: dict[str, str] = {}
    current_key: str | None = None
    current_lines: list[str] = []

    for line in raw.splitlines():
        stripped = line.strip()
        header_key = _SECTION_HEADERS.get(stripped)
        if header_key is not None:
            if current_key:
                sections[current_key] = "\n".join(current_lines).strip()
            current_key = header_key
            current_lines = []
        elif current_key is not None and not _FENCE_LINE.fullmatch(stripped):
            current_lines.append(line)

    if current_key:
        sections[current_key] = "\n".join(current_lines).strip()

    return sections


def _tool_ok(text: str) -> bool:
    """Whether a profiler tool result indicates success.

    nsys/ncu/ncu_source results carry a timing prefix
    (``LOCK_START ... EVAL_DURATION ...``) *before* any ``FAILURE:``/timeout
    marker, so a plain ``startswith("FAILURE")`` misses them. Scan lines and
    treat any FAILURE/TIMEOUT/"timed out" marker anywhere as a failure.
    """
    if not text:
        return False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("FAILURE") or s.startswith("TIMEOUT,") or "timed out after" in s:
            return False
    return True


def _run_on_gpu_ok(text: str) -> bool:
    """Whether run_on_gpu ran its command to a zero exit.

    The result's header line is ``EXIT <code>`` (or ``TIMEOUT, ...``); a
    nonzero exit carries no FAILURE marker, so _tool_ok alone would pass it.
    """
    return _tool_ok(text) and re.search(r"^\s*EXIT 0\s*$", text, re.M) is not None


def _parse_eval_metric(eval_text: str) -> tuple[bool, float, float]:
    """Extract success, candidate_us, reference_us from eval output."""
    first_line = eval_text.split("\n")[0] if eval_text else ""
    if not first_line.startswith("SUCCESS"):
        return False, 0.0, 0.0

    try:
        candidate_us = float(first_line.split(",")[1].strip())
    except (IndexError, ValueError):
        return False, 0.0, 0.0

    ref_match = re.search(r"REFERENCE\s+avg_us=([\d.]+)", eval_text)
    ref_us = float(ref_match.group(1)) if ref_match else 0.0
    return True, candidate_us, ref_us


def _write_results(
    output_dir: Path,
    sections: dict[str, str],
    eval_ok: bool,
    candidate_us: float,
    ref_us: float,
    elapsed: float,
    backend: str,
    model: str,
    cost_usd: float | None,
    duration_ms: int | None,
) -> bool:
    """Write per-tool output files and summary.txt; return whether all passed."""
    eval_text = sections.get("eval", "")
    run_on_gpu_text = sections.get("run_on_gpu", "")
    nsys_text = sections.get("nsys", "")
    ncu_text = sections.get("ncu", "")
    disasm_text = sections.get("disasm", "")
    ncu_source_text = sections.get("ncu_source", "")
    metric_text = sections.get("metric_info", "")

    run_on_gpu_ok = _run_on_gpu_ok(run_on_gpu_text)
    nsys_ok = _tool_ok(nsys_text)
    ncu_ok = _tool_ok(ncu_text)
    disasm_ok = _tool_ok(disasm_text)
    ncu_source_ok = _tool_ok(ncu_source_text)
    # get_metric_info returns JSON with a "metric_name" key. Match the key
    # rather than parse: the agent's retyped copy can garble a character.
    metric_ok = '"metric_name"' in metric_text

    if eval_text:
        _write(output_dir / "eval.txt", f"--- Run 1 ---\n{eval_text}\n")
        _write(output_dir / "eval" / "run_01" / "result.txt", eval_text)

    if run_on_gpu_text:
        _write(output_dir / "run_on_gpu.txt", run_on_gpu_text)

    if nsys_text:
        _write(output_dir / "nsys" / "nsys_summary.txt", nsys_text)

    if ncu_text:
        _write(output_dir / "ncu" / "ncu_summary.txt", ncu_text)

    if disasm_text:
        _write(output_dir / "disasm" / "disasm_summary.txt", disasm_text)

    if ncu_source_text:
        _write(output_dir / "ncu_source" / "ncu_source_summary.txt", ncu_source_text)

    if metric_text:
        _write(output_dir / "metric_info.json", metric_text)

    lines = [
        f"Profile run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total elapsed: {elapsed:.0f}s ({elapsed / 60:.1f}m)",
        f"Backend: {backend} ({model})",
    ]
    if duration_ms is not None:
        lines.append(f"Agent duration: {duration_ms}ms")
    if cost_usd is not None:
        lines.append(f"Agent cost: ${cost_usd:.4f}")
    lines.append("")

    status = "SUCCESS" if eval_ok else "FAILURE"
    lines.append(f"Eval: {status} (1/1 runs passed)" if eval_ok else f"Eval: {status}")
    lines.append(f"  Candidate mean: {candidate_us:.2f} us")
    lines.append(f"  Reference mean: {ref_us:.2f} us (fp32 cuFFT)")
    if ref_us > 0:
        lines.append(f"  Ratio: {candidate_us / ref_us:.2f}x vs fp32 cuFFT")
    lines.append("")
    lines.append(f"run_on_gpu: {'SUCCESS' if run_on_gpu_ok else 'FAILED'}")
    lines.append(f"nsys: {'SUCCESS' if nsys_ok else 'FAILED'}")
    lines.append(f"ncu: {'SUCCESS' if ncu_ok else 'FAILED'}")
    lines.append(f"disasm: {'SUCCESS' if disasm_ok else 'FAILED'}")
    lines.append(f"ncu_source: {'SUCCESS' if ncu_source_ok else 'FAILED'}")
    lines.append(f"metric_info: {'SUCCESS' if metric_ok else 'FAILED'}")
    lines.append("")

    all_ok = (eval_ok and run_on_gpu_ok and nsys_ok and ncu_ok and disasm_ok
              and ncu_source_ok and metric_ok)
    lines.append(f"Overall: {'ALL PASSED' if all_ok else 'FAILURES DETECTED'}")

    _write(output_dir / "summary.txt", "\n".join(lines) + "\n")
    return all_ok


# ---- Main ----

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run baseline eval+profile through the agent workflow.",
    )
    p.add_argument(
        "--label",
        help="Optional run label (default: <task>_<backend>_<timestamp>)",
    )
    p.add_argument(
        "solution_dir", nargs="?", default=str(_SCRIPT_DIR / "naive"),
        help="Directory with solution.cu + build.sh (default: baseline/naive/)",
    )
    p.add_argument(
        "--backend", choices=["claude", "codex"], default="claude",
        help="Agent backend (default: claude)",
    )
    p.add_argument("--model", help="Override default model name")
    p.add_argument("--provider", help="Route through a configured provider")
    for backend in ("claude", "codex"):
        p.add_argument(f"--{backend}-token-file", metavar="PATH",
                       help=f"File holding the {backend} token, without --provider")
    p.add_argument(
        "--timeout", type=int, default=_DEFAULT_TIMEOUT,
        help=f"Agent timeout in seconds (default: {_DEFAULT_TIMEOUT})",
    )
    args = p.parse_args()
    if args.provider and not args.model:
        p.error("--provider requires an explicit --model")
    if not args.provider and not getattr(args, f"{args.backend}_token_file"):
        p.error(f"--{args.backend}-token-file is required without --provider")
    if not args.label:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.label = f"{_SCRIPT_DIR.parent.name}_{args.backend}_{timestamp}"
    return args


def main() -> None:
    global _active_container
    args = parse_args()

    solution_dir = Path(args.solution_dir).resolve()
    output_dir = _SCRIPT_DIR / "runs" / args.label

    # -- Preflight --
    _check_solution(solution_dir)

    if output_dir.exists():
        print(
            f"ERROR: Output directory already exists: {output_dir}\n"
            f"Remove it first or choose a different label.",
            file=sys.stderr,
        )
        sys.exit(1)

    # -- Model config --
    model_block = dict(_MODEL_DEFAULTS[args.backend])
    if args.model:
        model_block["name"] = args.model
    if args.provider:
        model_block["provider"] = args.provider
    else:
        token_file = getattr(args, f"{args.backend}_token_file")
        model_block["token_file"] = str(Path(token_file).expanduser().absolute())

    try:
        privileged = _task_privileged()
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot load {_SCRIPT_DIR.parent / 'task_config.json'}:\n{exc}",
              file=sys.stderr)
        sys.exit(1)

    preflight_config = {
        "model": {**model_block, "access_level": "full"},
        "container": {"image": _IMAGE, "privileged": privileged},
    }
    def problem_text(problem) -> str:
        # A token-file problem's remedy names the library's config key.
        if problem.kind != "token_file":
            return str(problem)
        path = model_block["token_file"]
        return (f"{problem.message}. Put a valid token in {path}, then run the "
                "same command again.")

    config_check = check_config(preflight_config, tier=CheckTier.CONFIG)
    if not config_check.ok:
        print("ERROR: Agent config validation failed:", file=sys.stderr)
        for problem in config_check.problems:
            print(f"  {problem_text(problem)}", file=sys.stderr)
        sys.exit(1)

    preflight = check_config(preflight_config, tier=CheckTier.LIVE)
    if not preflight.ok:
        print("ERROR: Agent preflight failed:", file=sys.stderr)
        for problem in preflight.problems:
            print(f"  {problem_text(problem)}", file=sys.stderr)
        sys.exit(1)

    # -- Prepare host workspace --
    output_dir.mkdir(parents=True)
    for subdir in ["eval/run_01", "nsys", "ncu", "disasm", "ncu_source", "mcp_utils"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    coord_dir = output_dir / ".coordination"
    coord_dir.mkdir(exist_ok=True)

    shutil.copy2(solution_dir / "solution.cu", output_dir / "solution.cu")
    shutil.copy2(solution_dir / "build.sh", output_dir / "build.sh")
    (output_dir / "mcp.json").write_text(_MCP_JSON, encoding="utf-8")

    # -- Agent config --
    _MCP_UTILS_DIR = (_SCRIPT_DIR / ".." / ".." / ".." / "mcp_utils").resolve()
    container_section = {
        "image": _IMAGE,
        "memory": "16g",
        "pids_limit": 4096,
        "gpu": True,
        "privileged": privileged,
        "workdir": "/workspace",
        "mounts": [
            {"host": str(output_dir), "container": "/workspace", "mode": "rw"},
            {"host": str(_EVAL_DIR), "container": "/workspace/eval", "mode": "ro"},
            {"host": str(coord_dir), "container": "/coordination", "mode": "rw"},
            {"host": str(_MCP_UTILS_DIR), "container": "/workspace/mcp_utils", "mode": "ro"},
        ],
    }

    agent_cfg = {
        "model": {**model_block, "access_level": "full"},
        "label": args.label,
        "log_dir": str(output_dir),
        "timeout": args.timeout,
        "verbose": True,
        "system_prompt": _SYSTEM_PROMPT,
        "mcp_config_path": "/workspace/mcp.json",
        "container": container_section,
    }

    container_name = f"workspace_baseline_{args.label}"
    env_vars = {
        "SERIALIZE_EVALUATION": "true",
        "FFT_LOG2_N": os.environ.get("FFT_LOG2_N", "25"),
        "FFT_SNR_DB": os.environ.get("FFT_SNR_DB", "100"),
    }

    # -- Run --
    signal.signal(signal.SIGINT, _cleanup_handler)
    signal.signal(signal.SIGTERM, _cleanup_handler)

    start_time = time.time()
    _log(f"=== Agent baseline: {args.label} ===")
    _log(f"Backend:  {args.backend} ({model_block['name']})")
    _log(f"Solution: {solution_dir}")
    _log(f"Output:   {output_dir}")
    _log(f"Timeout:  {args.timeout}s")

    ctr = None
    try:
        _log("Creating container...")
        ctr = create_container(agent_cfg, name=container_name, env_vars=env_vars)
        _active_container = ctr.name

        _log("Creating agent...")
        agent = create_agent(agent_cfg, container=ctr)

        _log("Sending prompt...")
        agent.send_message("Engage.", tag="PROMPT")

        _log("Waiting for agent...")
        agent.wait()

        elapsed = time.time() - start_time

        if agent.timed_out:
            _log(f"ERROR: Agent timed out after {args.timeout}s")
            _write(output_dir / "run.log", agent.result or "(no output)")
            sys.exit(1)

        if agent.returncode != 0:
            stderr_snip = (agent.stderr or "")[:500]
            _log(f"ERROR: Agent failed (rc={agent.returncode}, stderr={stderr_snip})")
            _write(output_dir / "run.log", agent.result or "(no output)")
            sys.exit(1)

        raw = agent.result or ""
        _write(output_dir / "run.log", raw)

        # -- Parse and write results --
        sections = _split_sections(raw)

        if not sections.get("eval"):
            _log("WARNING: Could not parse agent output into sections.")
            _log("Full output saved to run.log. Check journal.txt for details.")
            _write(
                output_dir / "summary.txt",
                f"PARSE FAILURE: Agent output did not contain expected headers.\n"
                f"See run.log and journal.txt for raw output.\n"
                f"Elapsed: {elapsed:.0f}s\n",
            )
            sys.exit(1)

        eval_ok, candidate_us, ref_us = _parse_eval_metric(sections["eval"])

        all_ok = _write_results(
            output_dir,
            sections,
            eval_ok,
            candidate_us,
            ref_us,
            elapsed,
            args.backend,
            model_block["name"],
            agent.cost_usd,
            agent.duration_ms,
        )

        _log(f"Done in {elapsed:.0f}s -- "
             f"{'ALL PASSED' if all_ok else 'FAILURES DETECTED'}")
        _log(f"Results: {output_dir}")
        _log(f"Summary: {output_dir / 'summary.txt'}")

        sys.exit(0 if all_ok else 1)

    except FileNotFoundError as e:
        _log(f"ERROR: {e}")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        _log(f"ERROR: Docker command failed: {e}")
        sys.exit(1)
    finally:
        if ctr:
            _log("Removing container...")
            remove_container(ctr.name)
            _active_container = None


if __name__ == "__main__":
    main()
