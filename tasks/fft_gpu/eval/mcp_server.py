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

"""MCP eval server for the GPU FFT optimization task.

This is the single source of truth for evaluation. It provides two interfaces:
  - MCP tools (run_evaluation, get_metric_info) for Claude Code workers
  - Plain Python functions (same names) for direct orchestrator calls

Two-stage build:
  1. Agent's build.sh compiles solution.cu into solution.so
  2. Eval links harness.cu + solution.so into the benchmark binary

Usage as MCP server:  python mcp_server.py
Usage as module:      from mcp_server import run_evaluation, get_metric_info
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import sys

sys.path.insert(0, "/workspace")
from mcp_utils.nsys import nsys_profile
from mcp_utils.ncu import ncu_profile, ncu_run, ncu_report_path, remove_ncu_reports
from mcp_utils.cuda_disasm import (cuda_disasm_profile, cuda_disasm_run,
                                   kernel_filter_names, parse_annotated_sass,
                                   detect_cuda_arch)
from mcp_utils.ncu_source import (ncu_source_rows,
                                  merge_sampling_with_annotated_sass,
                                  diagnose_empty_profile)
from mcp_utils.locks import benchmark_lock
from mcp_utils.locked_command import run_locked_command
from mcp_utils.helpers import save_report, make_timing_prefix, private_tmp_dir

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
    "description": f"Average GPU execution time in microseconds for a forward complex FFT "
                   f"of size 2^{FFT_LOG2_N} ({FFT_N:,}). Lower is better. Performance reference: "
                   f"single-precision cuFFT. "
                   f"A fresh random input is generated on-device each iteration; output must "
                   f"match a double-precision cuFFT reference with relative L2 error at or "
                   f"below {FFT_TOLERANCE_DB:.1f} dB (SNR {FFT_SNR_DB:.1f} dB) on every iteration.",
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

BUILD_TIMEOUT = 60   # seconds
LINK_TIMEOUT = 60    # seconds
BENCHMARK_TIMEOUT = 300  # seconds (cuFFT reference + input regen + reduction now run every iteration)
NSYS_TIMEOUT = 180   # seconds
NCU_TIMEOUT = 300    # seconds

# ncu profiles every kernel launch with many replay passes, so running the full
# default scoring loop (plus warmup) under ncu would blow NCU_TIMEOUT. ncu builds
# a shortened binary via -D overrides -- a few iterations still cover every
# unique kernel. eval/nsys do NOT set these, so they use the harness defaults
# (full loop).
NCU_MIN_BENCH_SECONDS = 5.0
NCU_MIN_BENCH_ITERS = 3
NCU_WARMUP_ITERS = 1
# --set full replays each profiled launch many times (once per metric section),
# so each profiled kernel costs ~1-3s of wall time. Without a cap ncu would
# profile every launch of every kernel (incl. the per-iteration cuFFT reference
# and cuRAND), blowing NCU_TIMEOUT. With --filter-mode per-launch-config this
# caps profiles PER unique kernel-config: section profiling only needs one
# launch per config (ncu replays that launch for every section), so keep this
# tiny -- extra launches just re-measure the same config. (PC sampling in
# run_ncu_source is statistical and wants more; that path uses its own value.)
NCU_PROFILE_LAUNCHES = 2

# run_on_gpu: caps how long a worker may hold the shared GPU lock for an
# ad-hoc shell command. Keep this short -- it is for staging/testing, not for
# full timing runs (use run_evaluation / the profiler tools for those).
GPU_COMMAND_TIMEOUT = 15  # seconds

# Disassembly / source-correlated profiling (run_cuda_disasm, run_ncu_source).
# cuobjdump/nvdisasm are read-only and GPU-free, so disasm is cheap. ncu PC
# sampling runs the (fixed adaptive-timing) benchmark under instrumentation,
# so it is sized generously even though -c caps the profiled launches.
CUDA_DISASM_TIMEOUT = 300
NCU_SOURCE_TIMEOUT = 1800
# PC sampling is statistical; -c caps the number of profiled kernel launches.
NCU_SOURCE_LAUNCHES = 10
# Report-name stem (fft_gpu has a single source file, solution.cu).
DISASM_NAME = "solution"

DIAGNOSTIC_OUTPUT_LIMIT = 1000
COMPILATION_STDERR_LIMIT = 3000  # nvcc can be verbose


def format_clean_output(text: str) -> str:
    """Format expected/structured output by removing trailing whitespace.

    Use for harness output where we expect clean, structured results.
    """
    return text.strip()


def format_diagnostic_output(text: str, max_chars: int = DIAGNOSTIC_OUTPUT_LIMIT) -> str:
    """Format potentially verbose output for diagnostic purposes.

    Use for error scenarios where output might be long/corrupted.
    Truncates to manageable length while preserving diagnostic value.
    """
    return text[:max_chars]


def _build_benchmark(solution_path: str, build_path: str,
                     nvcc_append: str = "") -> tuple[str, str]:
    """Build and link the benchmark binary. Returns (build_dir, benchmark_path).

    Raises RuntimeError on failure. Caller is responsible for cleaning up
    build_dir via shutil.rmtree.

    nvcc_append: when set, exported as NVCC_APPEND_FLAGS for both the agent's
    build.sh and the harness link, so flags (e.g. --generate-line-info for the
    disassembly tools) ride on top of the agent's exact compile command without
    parsing or rewriting build.sh.
    """
    harness_path = HARNESS_PATH

    if not os.path.isfile(solution_path):
        raise RuntimeError(f"Solution file not found: {solution_path}")
    if not os.path.isfile(harness_path):
        raise RuntimeError(f"Harness file not found: {harness_path}")
    if not build_path:
        raise RuntimeError("build_path is required for GPU FFT evaluation.")
    if not os.path.isfile(build_path):
        raise RuntimeError(f"Build file not found: {build_path}")

    env = dict(os.environ)
    if nvcc_append:
        env["NVCC_APPEND_FLAGS"] = (
            (env.get("NVCC_APPEND_FLAGS", "") + " " + nvcc_append).strip()
        )

    build_dir = tempfile.mkdtemp(prefix="fft_gpu_eval_")
    try:
        shutil.copy2(solution_path, os.path.join(build_dir, "solution.cu"))
        shutil.copy2(build_path, os.path.join(build_dir, "build.sh"))
        os.chmod(os.path.join(build_dir, "build.sh"), 0o755)

        try:
            build_result = subprocess.run(
                ["bash", "build.sh"],
                cwd=build_dir, capture_output=True, text=True,
                timeout=BUILD_TIMEOUT, env=env,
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
                LINK_CMD, cwd=build_dir, capture_output=True, text=True,
                timeout=LINK_TIMEOUT, env=env,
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


def _build_with_lineinfo(solution_path: str, build_path: str) -> tuple[str, str, str]:
    """Build with --generate-line-info appended (best-effort for source markers).

    Returns (build_dir, benchmark_path, status). --generate-line-info only adds
    source line tables (it does not change codegen), so the resulting solution.so
    is the agent's scored binary plus //## File ..., line N markers. Falls back
    to a plain build if the line-info build fails (e.g. a flag collision), in
    which case the status reports annotation OFF.
    """
    try:
        build_dir, bench = _build_benchmark(solution_path, build_path,
                                            nvcc_append="--generate-line-info")
        return (build_dir, bench,
                "Source line info: ON (SASS annotated with //## File ..., line N)")
    except RuntimeError as e:
        reason = str(e).splitlines()[0][:300]
        build_dir, bench = _build_benchmark(solution_path, build_path)
        return (build_dir, bench,
                f"Source line info: OFF (line-info build failed -- {reason}; "
                f"using scored build)")


def _evaluate(solution_path: str, build_path: str) -> str:
    """Build and benchmark the candidate's solution."""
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
                timing = make_timing_prefix(lock_start, time.time())
                return (
                    f"FAILURE,\nERROR: Benchmark timed out after {BENCHMARK_TIMEOUT}s. "
                    f"Implementation is too slow or hung.\n\n{timing}"
                )
            timing = make_timing_prefix(lock_start, time.time())

        stdout = run_result.stdout
        stderr = run_result.stderr

        if "CORRECTNESS FAIL" in stdout:
            return f"FAILURE,\nCORRECTNESS ERROR:\n{timing}{format_clean_output(stdout)}"

        if run_result.returncode != 0:
            return (
                f"FAILURE,\nBENCHMARK ERROR (exit code {run_result.returncode}):\n"
                f"{timing}stdout:\n{format_diagnostic_output(stdout)}\nstderr:\n{format_diagnostic_output(stderr)}"
            )

        match = re.search(r"CANDIDATE\s+avg_us=([\d.]+)", stdout)
        if not match:
            return (
                f"FAILURE,\nERROR: Could not parse benchmark output.\n"
                f"{timing}stdout:\n{format_diagnostic_output(stdout)}"
            )

        avg_us = float(match.group(1))
        return f"SUCCESS, {avg_us:.1f}\n\n{timing}{format_clean_output(stdout)}"

    except RuntimeError as e:
        return f"FAILURE,\n{e}"
    except Exception as e:
        import traceback
        return f"FAILURE,\nERROR: {e}\n\n{traceback.format_exc()}"
    finally:
        if build_dir:
            shutil.rmtree(build_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Public API (importable by orchestrator, exposed as MCP tools for workers)
# ---------------------------------------------------------------------------

def run_evaluation(solution_path: str, build_path: str) -> str:
    """Run the evaluation against a solution file.

    Args:
        solution_path: Absolute path to the solution file (e.g. /workspace/solution.cu).
        build_path: Absolute path to the build script (e.g. /workspace/build.sh).

    Returns:
        A string starting with SUCCESS or FAILURE.
        SUCCESS format: "SUCCESS, <metric>"
        FAILURE format: "FAILURE, <error>"
    """
    return _evaluate(solution_path, build_path)


def run_on_gpu(command: str, cwd: str = "/workspace") -> str:
    """Run a shell command with EXCLUSIVE access to the GPU.

    Use this for ANY direct GPU interaction -- running a compiled binary, an
    ad-hoc microbenchmark, nvidia-smi, compute-sanitizer, a quick correctness
    check, etc. It acquires the same serialization lock the eval/profiler tools
    use, so your run never collides with other workers and nobody's timing
    measurements get corrupted. Do NOT run GPU work directly in the shell --
    that bypasses the lock.

    The command is hard-capped at 15 seconds: if it has not finished by then it
    (and any child processes) are killed and the GPU lock is released
    immediately. This tool is for staging and quick tests only; use
    run_evaluation or the profiler tools for full timing/profiling runs.

    Args:
        command: The shell command to run (executed via /bin/sh -c).
        cwd: Working directory for the command (default /workspace).

    Returns:
        A string with an "EXIT <code>" (or "TIMEOUT, ...") header, the GPU lock
        timing prefix, and the command's stdout and stderr.
    """
    return run_locked_command(command, cwd, GPU_COMMAND_TIMEOUT,
                              output_limit=DIAGNOSTIC_OUTPUT_LIMIT,
                              lock_label="GPU")


def run_nsys_profile(solution_path: str, build_path: str, extra_args: str = "") -> str:
    """Profile the solution using Nsight Systems (nsys).

    Builds the benchmark binary, then runs nsys to collect a system-level
    trace with CUDA API statistics, kernel timelines, and GPU utilization.
    Returns a structured markdown summary when available, raw output otherwise.

    Args:
        solution_path: Absolute path to the solution file (e.g. /workspace/solution.cu).
        build_path: Absolute path to the build script (e.g. /workspace/build.sh).
        extra_args: Nsys flags. Pass "" for sensible defaults, or provide custom flags to
            replace defaults entirely (e.g. "profile --stats=true --cuda-memory-usage=true").

    Returns:
        The nsys profiling summary (structured markdown when parseable), or a FAILURE message.
    """
    build_dir = None
    try:
        build_dir, benchmark_path = _build_benchmark(solution_path, build_path)

        with benchmark_lock() as lock_start:
            result = nsys_profile([benchmark_path], cwd=build_dir,
                                  report_path="/workspace/nsys_report.txt",
                                  extra_args=extra_args, timeout=NSYS_TIMEOUT)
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


def _candidate_kernels(so_path: str, arch: str,
                       annotate_source: bool = False):
    """Disassemble solution.so and derive the candidate's own kernel symbols.

    Returns (kernel_filter_names, sass_struct). Because we disassemble the
    candidate's shared object, only its kernels appear -- cuFFT, cuRAND, and the
    harness reduction kernels live in the benchmark binary / linked libraries
    and are excluded automatically (no denylist needed). Used to build the ncu
    --kernel-id filter so profiling targets candidate kernels only.
    """
    run = cuda_disasm_run(so_path, arch=arch, mode="sass",
                          annotate_source=annotate_source,
                          timeout=CUDA_DISASM_TIMEOUT)
    sass_struct = parse_annotated_sass(run.get("sass_annotated") or "")
    return kernel_filter_names(list(sass_struct)), sass_struct


def run_ncu_profile(solution_path: str, build_path: str,
                    extra_args: str = "", kernels: str = "") -> str:
    """Profile the solution using Nsight Compute (ncu).

    Builds the benchmark binary, then runs ncu to collect detailed per-kernel
    metrics including occupancy, memory throughput, warp stall reasons, and
    instruction mix. Returns a structured markdown summary when available.

    Args:
        solution_path: Absolute path to the solution file (e.g. /workspace/solution.cu).
        build_path: Absolute path to the build script (e.g. /workspace/build.sh).
        extra_args: Ncu flags. Pass "" for sensible defaults (--set full),
            or provide custom flags to replace defaults entirely, including
            the kernel filter (from `kernels`): add your own (e.g.
            `-k regex:stockham -c 1`) or every launch of every kernel is
            profiled. Output is raw ncu text (truncated inline; full text in
            the report file).
        kernels: Comma-separated kernel names to filter (e.g. "stockham,radix4").
            Pass "" to auto-derive the candidate's own kernels from the
            solution.so disassembly (excludes cuFFT/cuRAND/harness kernels);
            falls back to all kernels only if the candidate defines none.

    Returns:
        The ncu profiling summary (structured markdown when parseable), or a FAILURE message.
    """
    build_dir = None
    try:
        # Shorten the scoring loop for ncu (it profiles every launch with many
        # replay passes); a few iterations still cover every unique kernel.
        build_dir, benchmark_path = _build_benchmark(
            solution_path, build_path,
            nvcc_append=(f"-DFFT_MIN_BENCH_SECONDS={NCU_MIN_BENCH_SECONDS} "
                         f"-DFFT_MIN_BENCH_ITERS={NCU_MIN_BENCH_ITERS} "
                         f"-DFFT_WARMUP_ITERS={NCU_WARMUP_ITERS}"),
        )

        # Restrict profiling to the candidate's own kernels. Without a filter
        # ncu profiles every launch -- including the per-iteration cuFFT
        # reference and cuRAND -- and --set full replay over all of them blows
        # NCU_TIMEOUT. Deriving names from solution.so excludes library/harness
        # kernels automatically. Falls back to all kernels only when the
        # candidate has no custom kernels (e.g. a cuFFT passthrough); the
        # launch cap keeps that bounded.
        if kernels:
            kernel_list = [k.strip() for k in kernels.split(",") if k.strip()]
        else:
            so_path = os.path.join(build_dir, "solution.so")
            kernel_list, _ = _candidate_kernels(so_path, detect_cuda_arch())
            kernel_list = kernel_list or None

        with benchmark_lock() as lock_start:
            result = ncu_profile([benchmark_path], cwd=build_dir,
                                 report_path="/workspace/ncu_report.txt",
                                 extra_args=extra_args, kernels=kernel_list,
                                 launch_count=NCU_PROFILE_LAUNCHES,
                                 timeout=NCU_TIMEOUT)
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


def run_cuda_disasm(solution_path: str, build_path: str, mode: str = "both",
                    lineinfo: bool = True, arch: str = "") -> str:
    """Dump CUDA GPU device disassembly (PTX and SASS) for the solution kernels.

    Builds solution.so via your build.sh, then runs `cuobjdump`/`nvdisasm` on it
    (no GPU run, no replay, no benchmark lock -- cheap and safe to call anytime).

    `mode` is "sass", "ptx", or "both" (default).
    `arch` overrides the SASS architecture (e.g. "sm_90", "sm_120"); empty
    auto-detects the GPU running the eval.
    `lineinfo` (default True) rebuilds with --generate-line-info appended to your
    build.sh (via NVCC_APPEND_FLAGS) so the SASS is annotated with "//## File ...,
    line N" source markers. This does not change codegen; set False to skip it.

    Returns a compact per-kernel summary (REG/SHARED/spills, instruction count, a
    functional-category breakdown, and the full opcode histogram) and writes the
    FULL disassembly to greppable files:
      /workspace/cuda_disasm_solution.sass.txt
      /workspace/cuda_disasm_solution.ptx.txt
    Diff the SASS before/after a change instead of guessing ptxas behavior.

    Args:
        solution_path: Absolute path to the solution file (e.g. /workspace/solution.cu).
        build_path: Absolute path to the build script (e.g. /workspace/build.sh).
        mode: "sass", "ptx", or "both" (default).
        lineinfo: Annotate SASS with source markers (default True).
        arch: SASS architecture override; empty auto-detects.
    """
    build_dir = None
    try:
        if lineinfo:
            build_dir, _bench, status = _build_with_lineinfo(solution_path, build_path)
            annotate = status.startswith("Source line info: ON")
        else:
            build_dir, _bench = _build_benchmark(solution_path, build_path)
            status = "Source line info: OFF (lineinfo=False)"
            annotate = False

        so_path = os.path.join(build_dir, "solution.so")
        sass_path = f"/workspace/cuda_disasm_{DISASM_NAME}.sass.txt"
        ptx_path = f"/workspace/cuda_disasm_{DISASM_NAME}.ptx.txt"
        disasm_arch = arch or detect_cuda_arch()

        out = cuda_disasm_profile(
            so_path, sass_path, ptx_path,
            arch=disasm_arch, mode=mode, annotate_source=annotate,
            timeout=CUDA_DISASM_TIMEOUT)
        return f"Arch: {disasm_arch}\n{status}\n\n{out}"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"
    finally:
        if build_dir:
            shutil.rmtree(build_dir, ignore_errors=True)


def run_ncu_source(solution_path: str, build_path: str, kernels: str = "",
                   top_n: int = 15, arch: str = "") -> str:
    """Correlate per-instruction warp-stall PC sampling with CUDA source lines.

    Answers "which source line / SASS instruction is the bottleneck, and why" for
    a compute-bound kernel. GPU-locked (runs an Nsight Compute PC-sampling pass),
    so it is heavier than run_cuda_disasm but lighter than run_ncu_profile's full
    section sweep. The source mapping comes from a --generate-line-info rebuild of
    solution.cu (line info does not change codegen), and sampling runs against
    that same binary.

    The device kernel symbol(s) are auto-derived from the disassembly to build the
    ncu filter; pass `kernels` (comma-separated substrings) to override. `top_n`
    caps the inline hotspot tables. `arch` overrides the SASS architecture; empty
    auto-detects the running GPU.

    Returns, inline: the top source lines and top individual instructions by
    warp-state samples, each with its dominant stall reason. The full
    per-instruction listing (source-interleaved SASS annotated with samples +
    stalls) is written to /workspace/ncu_source_solution.txt.

    Note: per-instruction PC sampling is generally unavailable for kernels
    launched via a CUDA graph; if you capture a graph, use run_ncu_profile /
    run_nsys_profile instead.

    Args:
        solution_path: Absolute path to the solution file (e.g. /workspace/solution.cu).
        build_path: Absolute path to the build script (e.g. /workspace/build.sh).
        kernels: Comma-separated kernel name substrings to profile. Empty derives
            them from the disassembled kernels.
        top_n: Number of rows in the inline hotspot tables (default 15).
        arch: SASS architecture override; empty auto-detects.
    """
    build_dir = None
    report_path = f"/workspace/ncu_source_{DISASM_NAME}.txt"
    try:
        build_dir, benchmark_path, src_status = _build_with_lineinfo(
            solution_path, build_path)
        so_path = os.path.join(build_dir, "solution.so")
        disasm_arch = arch or detect_cuda_arch()

        # Source map: structure the line-info build's annotated SASS. Sampling
        # itself runs against the same binary below. The ncu kernel filter is
        # derived from the same disassembly (candidate kernels only) via the
        # shared helper, unless the caller overrides it.
        klist, sass_struct = _candidate_kernels(so_path, disasm_arch,
                                                 annotate_source=True)
        if not sass_struct:
            src_status = ("Source line info: OFF (no annotated SASS produced; "
                          "sampling-only)")
        if kernels:
            klist = [k.strip() for k in kernels.split(",") if k.strip()]
        if not klist:
            return (f"FAILURE: no kernel symbol to profile. {src_status}. "
                    "Pass kernels=\"<device kernel substring>\" to override.")
        regex = "|".join(re.escape(k) for k in klist)

        rep_base = os.path.join(private_tmp_dir(), "ncu_source")
        extra = (f"--section SourceCounters --kernel-id ::regex:{regex}: "
                 f"-c {NCU_SOURCE_LAUNCHES} -f -o {rep_base}")
        with benchmark_lock() as lock_start:
            # ncu runs via sudo and writes a root-owned report; clear any stale
            # one first so a prior run's file cannot block this -o.
            remove_ncu_reports(rep_base)
            raw = ncu_run([benchmark_path], build_dir, extra_args=extra,
                          timeout=NCU_SOURCE_TIMEOUT)
            timing = make_timing_prefix(lock_start, time.time())
        if raw.startswith("FAILURE"):
            save_report(raw, report_path)
            return timing + raw

        sampling, serr = ncu_source_rows(ncu_report_path(rep_base),
                                         timeout=CUDA_DISASM_TIMEOUT)
        if serr:
            save_report(raw + "\n\n" + serr, report_path)
            help_msg = diagnose_empty_profile(raw, DISASM_NAME, klist, report_path)
            if help_msg:
                return timing + help_msg
            return timing + f"{serr}\n\nProfiler ran but the source page could "\
                            f"not be imported (see {report_path})."
        result = merge_sampling_with_annotated_sass(sass_struct, sampling, top_n=top_n)
        save_report(result["full"], report_path)
        parts = [f"Arch: {disasm_arch}", src_status, result["summary"]]
        if result["warnings"]:
            parts.append("Warnings:\n"
                         + "\n".join(f"  - {w}" for w in result["warnings"]))
        parts.append(f"Full per-instruction listing: {report_path}")
        return timing + "\n\n".join(parts)
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"
    finally:
        if build_dir:
            shutil.rmtree(build_dir, ignore_errors=True)


def get_metric_info() -> str:
    """Return JSON metadata about the evaluation metric.

    Returns:
        JSON string with keys: higher_is_better, metric_name, description.
    """
    return json.dumps(METRIC_INFO)


# ---------------------------------------------------------------------------
# MCP server (only activated when run as __main__)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP(name="eval")
    mcp.tool()(run_evaluation)
    mcp.tool()(run_on_gpu)
    mcp.tool()(run_nsys_profile)
    mcp.tool()(run_ncu_profile)
    mcp.tool()(run_cuda_disasm)
    mcp.tool()(run_ncu_source)
    mcp.tool()(get_metric_info)
    mcp.run(transport="stdio")
