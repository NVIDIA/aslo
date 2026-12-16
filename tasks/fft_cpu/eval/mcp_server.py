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

"""MCP eval server for the CPU FFT optimization task.

This is the single source of truth for evaluation. It provides two interfaces:
  - MCP tools (run_evaluation, get_metric_info, run_perf_profile,
    run_perf_hotspots, run_perf_cache_misses, run_perf_annotate) for
    Claude Code / Codex workers
  - Plain Python functions (same names) for direct orchestrator calls

Two-stage build:
  1. Agent's build.sh compiles solution.cpp into solution.so
  2. Eval links harness.cu + solution.so into the benchmark binary with nvcc.
     The candidate runs on the CPU; the harness uses the GPU only to generate
     inputs and compute its double-precision cuFFT correctness reference.

Usage as MCP server:  python mcp_server.py
Usage as module:      from mcp_server import run_evaluation, get_metric_info
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, "/workspace")
from mcp_utils.perf import perf_stat_profile, perf_report_profile, perf_annotate_profile
from mcp_utils.locks import benchmark_lock
from mcp_utils.locked_command import run_locked_command
from mcp_utils.helpers import make_timing_prefix

# FFT_LOG2_N is the single source of truth for the transform size (N = 2^n).
# It is set via task_config.json env_vars and forwarded into the container; the
# harness is compiled with -DFFT_N_LOG2=<n> below so this value drives the
# actual benchmark, the metric description, and everything downstream. Kept
# <= 30 because the harness uses int indexing.
FFT_LOG2_N = int(os.getenv("FFT_LOG2_N", "25"))
FFT_N = 1 << FFT_LOG2_N

# FFT_SNR_DB is the correctness accuracy requirement (positive dB). It is set via
# task_config.json env_vars and forwarded into the container; the harness is
# compiled with -DFFT_TOLERANCE_DB=-<snr> below so a candidate must match a
# double-precision cuFFT reference with relative L2 error at or below that
# threshold.
FFT_SNR_DB = float(os.getenv("FFT_SNR_DB", "100"))
FFT_TOLERANCE_DB = -FFT_SNR_DB  # rel-L2 error threshold in dB (negative)

METRIC_INFO = {
    "higher_is_better": False,
    "metric_name": "avg_duration_us",
    "description": f"Average single-threaded CPU execution time in microseconds for a forward "
                   f"complex FFT of size 2^{FFT_LOG2_N} ({FFT_N:,}). Lower is better. A fresh "
                   f"random input is generated each iteration; output must match a "
                   f"double-precision cuFFT reference with relative L2 error at or below "
                   f"{FFT_TOLERANCE_DB:.1f} dB (SNR {FFT_SNR_DB:.1f} dB) on every iteration.",
}

# The harness is compiled straight from the read-only /workspace/eval mount and
# never copied into the build directory, so nothing build.sh does (or leaves
# running) can edit it, e.g. to pin its input seed.
HARNESS_PATH = "/workspace/eval/harness.cu"

LINK_CMD = [
    "nvcc", "-O2",
    "-o", "benchmark",
    f"-DFFT_N_LOG2={FFT_LOG2_N}",
    f"-DFFT_TOLERANCE_DB={FFT_TOLERANCE_DB}",
    HARNESS_PATH, "./solution.so",
    "-lcufft",
    "-lcurand",
    "-Xlinker", "-rpath,$ORIGIN",
]

BUILD_TIMEOUT = 60
LINK_TIMEOUT = 60
BENCHMARK_TIMEOUT = 300  # seconds (input regen + fp64 cuFFT reference + check run every iteration)
PERF_TIMEOUT = 180
PERF_RECORD_TIMEOUT = 180
# The perf tools rerun the benchmark under perf. They build it with fewer
# warmup and scored iterations (still >= the harness's 5 s minimum loop time,
# so fast candidates get the same sample count) so that any candidate that fits
# BENCHMARK_TIMEOUT also fits the perf timeouts and holds the lock for less.
PERF_LOOP_DEFINES = ["-DFFT_MIN_BENCH_ITERS=3", "-DFFT_WARMUP_ITERS=1"]
PERF_OUTPUT_LIMIT = 6000
# run_on_cpu: caps how long a worker may hold the shared benchmark lock for an
# ad-hoc shell command. Keep this short -- it is for quick tests, not for full
# timing runs (use run_evaluation / the perf tools for those).
CPU_COMMAND_TIMEOUT = 15  # seconds

DIAGNOSTIC_OUTPUT_LIMIT = 1000
COMPILATION_STDERR_LIMIT = 2000


def format_clean_output(text: str) -> str:
    return text.strip()


def format_diagnostic_output(text: str, max_chars: int = DIAGNOSTIC_OUTPUT_LIMIT) -> str:
    return text[:max_chars]


def _build_benchmark(solution_path: str, build_path: str,
                     link_extra: list[str] | None = None) -> tuple[str, str]:
    """Build and link the benchmark binary. Returns (build_dir, benchmark_path).

    link_extra is appended to LINK_CMD (e.g. PERF_LOOP_DEFINES). Raises
    RuntimeError on failure. Caller is responsible for cleaning up build_dir via
    shutil.rmtree.
    """
    harness_path = HARNESS_PATH

    if not os.path.isfile(solution_path):
        raise RuntimeError(f"Solution file not found: {solution_path}")
    if not os.path.isfile(harness_path):
        raise RuntimeError(f"Harness file not found: {harness_path}")
    if not build_path:
        raise RuntimeError("build_path is required for CPU FFT evaluation.")
    if not os.path.isfile(build_path):
        raise RuntimeError(f"Build file not found: {build_path}")

    build_dir = tempfile.mkdtemp(prefix="fft_cpu_eval_")
    try:
        shutil.copy2(solution_path, os.path.join(build_dir, "solution.cpp"))
        shutil.copy2(build_path, os.path.join(build_dir, "build.sh"))
        os.chmod(os.path.join(build_dir, "build.sh"), 0o755)

        try:
            build_result = subprocess.run(
                ["bash", "build.sh"],
                cwd=build_dir, capture_output=True, text=True, timeout=BUILD_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"build.sh timed out after {BUILD_TIMEOUT}s.")

        if build_result.returncode != 0:
            stderr = format_diagnostic_output(build_result.stderr, COMPILATION_STDERR_LIMIT)
            raise RuntimeError(f"BUILD ERROR (exit code {build_result.returncode}):\n{stderr}")

        so_path = os.path.join(build_dir, "solution.so")
        if not os.path.isfile(so_path):
            combined = format_diagnostic_output(
                f"stdout:\n{build_result.stdout}\nstderr:\n{build_result.stderr}",
                COMPILATION_STDERR_LIMIT,
            )
            raise RuntimeError(f"build.sh succeeded but solution.so was not produced.\n{combined}")

        try:
            link_result = subprocess.run(
                LINK_CMD + (link_extra or []), cwd=build_dir, capture_output=True, text=True,
                timeout=LINK_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Linking timed out after {LINK_TIMEOUT}s.")

        if link_result.returncode != 0:
            stderr = format_diagnostic_output(link_result.stderr, COMPILATION_STDERR_LIMIT)
            raise RuntimeError(f"LINK ERROR (exit code {link_result.returncode}):\n{stderr}")

        return build_dir, os.path.join(build_dir, "benchmark")
    except:
        shutil.rmtree(build_dir, ignore_errors=True)
        raise


def _build_for_perf(solution_path, build_path, subdir):
    """Build benchmark in /workspace/.perf/<subdir>/ for stable perf symbol resolution."""
    harness_path = HARNESS_PATH
    for label, path in [("Solution", solution_path), ("Harness", harness_path), ("Build", build_path)]:
        if not path: raise RuntimeError(f"{label} path is required.")
        if not os.path.isfile(path): raise RuntimeError(f"{label} file not found: {path}")
    build_dir = f"/workspace/.perf/{subdir}"
    if os.path.exists(build_dir):
        shutil.rmtree(build_dir)
    os.makedirs(build_dir)
    shutil.copy2(solution_path, os.path.join(build_dir, "solution.cpp"))
    shutil.copy2(build_path, os.path.join(build_dir, "build.sh"))
    os.chmod(os.path.join(build_dir, "build.sh"), 0o755)
    try:
        r = subprocess.run(["bash", "build.sh"], cwd=build_dir, capture_output=True, text=True, timeout=BUILD_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"build.sh timed out after {BUILD_TIMEOUT}s.")
    if r.returncode != 0:
        raise RuntimeError(f"BUILD ERROR (exit {r.returncode}):\n{format_diagnostic_output(r.stderr, COMPILATION_STDERR_LIMIT)}")
    if not os.path.isfile(os.path.join(build_dir, "solution.so")):
        raise RuntimeError("build.sh succeeded but solution.so was not produced.")
    try:
        r = subprocess.run(LINK_CMD + PERF_LOOP_DEFINES, cwd=build_dir, capture_output=True,
                           text=True, timeout=LINK_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Linking timed out after {LINK_TIMEOUT}s.")
    if r.returncode != 0:
        raise RuntimeError(f"LINK ERROR (exit {r.returncode}):\n{format_diagnostic_output(r.stderr, COMPILATION_STDERR_LIMIT)}")
    return build_dir, os.path.join(build_dir, "benchmark")


def _evaluate(solution_path: str, build_path: str) -> str:
    build_dir = None
    try:
        build_dir, benchmark_path = _build_benchmark(solution_path, build_path)

        with benchmark_lock() as lock_start:
            try:
                run_result = subprocess.run(
                    [benchmark_path], cwd=build_dir,
                    capture_output=True, text=True, timeout=BENCHMARK_TIMEOUT,
                )
            except subprocess.TimeoutExpired:
                run_result = None
            timing_prefix = make_timing_prefix(lock_start, time.time())

        if run_result is None:
            return (
                f"FAILURE,\nERROR: Benchmark timed out after {BENCHMARK_TIMEOUT}s. "
                f"Implementation is too slow or hung.\n\n{timing_prefix}"
            )

        stdout = run_result.stdout
        stderr = run_result.stderr

        if "CORRECTNESS FAIL" in stdout:
            return f"FAILURE,\nCORRECTNESS ERROR:\n{timing_prefix}{format_clean_output(stdout)}"

        if run_result.returncode != 0:
            return (
                f"FAILURE,\nBENCHMARK ERROR (exit code {run_result.returncode}):\n"
                f"{timing_prefix}stdout:\n{format_diagnostic_output(stdout)}\nstderr:\n{format_diagnostic_output(stderr)}"
            )

        match = re.search(r"CANDIDATE\s+avg_us=([\d.]+)", stdout)
        if not match:
            return (
                f"FAILURE,\nERROR: Could not parse benchmark output.\n"
                f"{timing_prefix}stdout:\n{format_diagnostic_output(stdout)}"
            )

        avg_us = float(match.group(1))
        return f"SUCCESS, {avg_us:.1f}\n\n{timing_prefix}{format_clean_output(stdout)}"

    except RuntimeError as e:
        return f"FAILURE,\n{e}"
    except Exception as e:
        import traceback
        return f"FAILURE,\nERROR: {e}\n\n{traceback.format_exc()}"
    finally:
        if build_dir:
            shutil.rmtree(build_dir, ignore_errors=True)


def run_evaluation(solution_path: str, build_path: str) -> str:
    """Run the evaluation against a solution file.

    Args:
        solution_path: Absolute path to the solution file (e.g. /workspace/solution.cpp).
        build_path: Absolute path to the build script (e.g. /workspace/build.sh).

    Returns:
        A string starting with SUCCESS or FAILURE.
        SUCCESS format: "SUCCESS, <metric>"
        FAILURE format: "FAILURE, <error>"
    """
    return _evaluate(solution_path, build_path)


def run_on_cpu(command: str, cwd: str = "/workspace") -> str:
    """Run a shell command with EXCLUSIVE use of the benchmark lock.

    Use this for ANY run of your own code -- a custom test binary, an ad-hoc
    microbenchmark, your own timing loop, a quick correctness check, etc. It
    acquires the same serialization lock the eval and perf tools use, so your
    run never overlaps another worker's timed measurement and nobody's timing
    gets disturbed. Do NOT run tests or benchmarks directly in the shell --
    that bypasses the lock. Compiling in the shell is fine.

    The command is hard-capped at 15 seconds: if it has not finished by then it
    (and any child processes) are killed and the lock is released immediately.
    This tool is for quick tests only; use run_evaluation or the perf tools for
    full timing/profiling runs.

    Args:
        command: The shell command to run (executed via /bin/sh -c).
        cwd: Working directory for the command (default /workspace).

    Returns:
        A string with an "EXIT <code>" (or "TIMEOUT, ...") header, the lock
        timing prefix, and the command's stdout and stderr.
    """
    return run_locked_command(command, cwd, CPU_COMMAND_TIMEOUT,
                              output_limit=DIAGNOSTIC_OUTPUT_LIMIT)


def run_perf_profile(solution_path: str, build_path: str, extra_args: str) -> str:
    """Profile with perf stat -d (detailed). Shows cycles, IPC, L1/LLC cache miss rates,
    branch misses, and top-down analysis (frontend/backend bound)."""
    build_dir = None
    try:
        build_dir, benchmark_path = _build_benchmark(solution_path, build_path,
                                                     link_extra=PERF_LOOP_DEFINES)
        with benchmark_lock() as lock_start:
            result = perf_stat_profile(
                [benchmark_path], build_dir, "/workspace/perf_stat.txt",
                extra_args=extra_args or "", timeout=PERF_TIMEOUT,
                limit=PERF_OUTPUT_LIMIT)
            timing = make_timing_prefix(lock_start, time.time())
        return timing + result
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"
    finally:
        if build_dir:
            shutil.rmtree(build_dir, ignore_errors=True)


def run_perf_hotspots(solution_path: str, build_path: str) -> str:
    """Profile function-level CPU hotspots using perf record + perf report.
    Shows which functions consume the most CPU cycles. Runs a full benchmark
    to collect enough samples for reliable attribution."""
    try:
        build_dir, benchmark_path = _build_for_perf(solution_path, build_path, "hotspots")
        with benchmark_lock() as lock_start:
            result = perf_report_profile(
                [benchmark_path], build_dir, build_dir,
                "/workspace/perf_hotspots.txt",
                event="cycles:u", timeout=PERF_RECORD_TIMEOUT,
                limit=PERF_OUTPUT_LIMIT)
            timing = make_timing_prefix(lock_start, time.time())
        return timing + result
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def run_perf_cache_misses(solution_path: str, build_path: str) -> str:
    """Profile per-function cache miss attribution using perf record + perf report.
    Shows which functions cause the most cache misses. Compare with run_perf_hotspots
    to identify whether a function is memory-bound or compute-bound."""
    try:
        build_dir, benchmark_path = _build_for_perf(solution_path, build_path, "cache")
        with benchmark_lock() as lock_start:
            result = perf_report_profile(
                [benchmark_path], build_dir, build_dir,
                "/workspace/perf_cache_misses.txt",
                event="cache-misses:u", timeout=PERF_RECORD_TIMEOUT,
                limit=PERF_OUTPUT_LIMIT)
            timing = make_timing_prefix(lock_start, time.time())
        return timing + result
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def run_perf_annotate(solution_path: str, build_path: str, symbol: str) -> str:
    """Annotate a specific function with per-instruction cycle attribution.
    Shows where within the function CPU time is spent. Use run_perf_hotspots first
    to identify the hot function, then pass its name as the symbol parameter.
    Example: run_perf_annotate(solution_path, build_path, "fft_run")"""
    if not symbol:
        symbol = "fft_forward"
    try:
        build_dir, benchmark_path = _build_for_perf(solution_path, build_path, "annotate")
        with benchmark_lock() as lock_start:
            result = perf_annotate_profile(
                [benchmark_path], build_dir, build_dir,
                "/workspace/perf_annotate.txt", symbol,
                event="cycles:u", timeout=PERF_RECORD_TIMEOUT,
                limit=PERF_OUTPUT_LIMIT)
            timing = make_timing_prefix(lock_start, time.time())
        return timing + result
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def get_metric_info() -> str:
    """Return JSON metadata about the evaluation metric."""
    return json.dumps(METRIC_INFO)


if __name__ == "__main__":
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP(name="eval")
    mcp.tool()(run_evaluation)
    mcp.tool()(run_on_cpu)
    mcp.tool()(run_perf_profile)
    mcp.tool()(run_perf_hotspots)
    mcp.tool()(run_perf_cache_misses)
    mcp.tool()(run_perf_annotate)
    mcp.tool()(get_metric_info)
    mcp.run(transport="stdio")
