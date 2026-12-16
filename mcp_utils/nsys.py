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

"""Nsight Systems (nsys) runner and output summarizer."""

import os
import re
import shutil
import subprocess
from typing import Optional

from mcp_utils.helpers import (
    format_tool_output, nsight_tmpdir, private_tmp_dir, save_report, timeout_output,
)


def _default_nsys_args() -> list[str]:
    return [
        "profile", "--stats=true",
        "-o", os.path.join(private_tmp_dir(), "nsys_report"),
        "--force-overwrite=true",
    ]


def nsys_run(cmd: list[str], cwd: str, extra_args: str = "",
             timeout: int = 900,
             default_nsys_args: Optional[list[str]] = None) -> str:
    """Run nsys wrapping a command. Returns raw merged stdout+stderr.

    If extra_args is set, uses those as nsys flags (e.g. "profile --cuda-memory-usage=true").
    Otherwise uses default_nsys_args (or built-in defaults: profile --stats=true ...).
    The benchmark cmd is always appended after nsys flags.

    Returns "FAILURE: ..." string on timeout or non-zero exit (with diagnostic output).
    Returns raw profiler output on success.
    The default report and nsys's scratch files (TMPDIR) stay in private_tmp_dir().
    """
    nsys_bin = shutil.which("nsys") or "nsys"

    if extra_args:
        full_cmd = [nsys_bin] + extra_args.split() + cmd
    else:
        args = default_nsys_args if default_nsys_args is not None else _default_nsys_args()
        full_cmd = [nsys_bin] + args + cmd

    try:
        result = subprocess.run(
            full_cmd, cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout,
            env={**os.environ, "TMPDIR": nsight_tmpdir(as_root=False)},
        )
    except subprocess.TimeoutExpired as e:
        partial = timeout_output(e)
        return f"FAILURE: nsys timed out after {timeout}s.\n\n{partial[:2000]}"

    if result.returncode != 0:
        return f"FAILURE: nsys exited with code {result.returncode}\n\n{result.stdout[:4000]}"

    return result.stdout


def nsys_profile(cmd: list[str], cwd: str, report_path: str,
                 extra_args: str = "", timeout: int = 900,
                 default_nsys_args: Optional[list[str]] = None) -> str:
    """Run nsys, summarize, save full output, and return formatted result.

    Combines nsys_run + nsys_summarize + format_tool_output into a single call.
    Returns the formatted result string (without timing prefix -- caller
    prepends timing separately).
    """
    raw = nsys_run(cmd, cwd, extra_args=extra_args, timeout=timeout,
                   default_nsys_args=default_nsys_args)
    if raw.startswith("FAILURE"):
        save_report(raw, report_path)
        return raw
    sfn = nsys_summarize if not extra_args else None
    return format_tool_output(raw, report_path, summary_fn=sfn)


def nsys_summarize(raw_output: str) -> Optional[str]:
    """Parse nsys stats output into structured markdown sections.

    Looks for all known table types in the output and includes whatever is present:
    - cuda_gpu_kern_sum -> kernel timing table (sorted by total time)
    - nvtx_sum -> NVTX range summary (user-instrumented phase timing)
    - cuda_api_sum -> CUDA API call breakdown

    Returns None if no parseable tables found.
    """
    sections = []

    cuda_api_section = _summarize_cuda_api(raw_output)
    if cuda_api_section:
        sections.append(cuda_api_section)

    nvtx_section = _summarize_nvtx(raw_output)
    if nvtx_section:
        sections.append(nvtx_section)

    kernel_section = _summarize_kernels(raw_output)
    if kernel_section:
        sections.append(kernel_section)

    if not sections:
        return None
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Internal parsers
# ---------------------------------------------------------------------------


def _parse_nsys_table(raw_output: str, table_marker: str) -> list[tuple]:
    """Parse an nsys stats table by its section marker (e.g., 'cuda_api_sum').

    Returns list of (time_pct, total_ns, instances, avg_ns, name) tuples.
    """
    try:
        match = re.search(
            table_marker + r".*?\n"
            r".*?Time \(%\)\s+Total Time.*?\n"
            r"\s*-+\s+-+.*?\n"
            r"(.*?)(?:\n\n|\Z)",
            raw_output, re.DOTALL,
        )
        if not match:
            return []

        rows = []
        for line in match.group(1).strip().splitlines():
            line = line.strip()
            if not line or line.startswith("-"):
                continue
            parts = line.split()
            if len(parts) < 9:
                continue
            try:
                time_pct = float(parts[0])
                total_ns = int(parts[1])
                instances = int(parts[2])
                avg_ns = float(parts[3])
                name = " ".join(parts[8:])
                rows.append((time_pct, total_ns, instances, avg_ns, name))
            except (ValueError, IndexError):
                continue
        return rows
    except Exception:
        return []


def _parse_nvtx_table(raw_output: str) -> list[tuple]:
    """Parse the nvtx_sum table which has Style and Range columns."""
    try:
        match = re.search(
            r"nvtx_sum.*?\n"
            r".*?Time \(%\)\s+Total Time.*?Range.*?\n"
            r"\s*-+\s+-+.*?\n"
            r"(.*?)(?:\n\n|\Z)",
            raw_output, re.DOTALL,
        )
        if not match:
            return []

        rows = []
        for line in match.group(1).strip().splitlines():
            line = line.strip()
            if not line or line.startswith("-"):
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            try:
                time_pct = float(parts[0])
                total_ns = int(parts[1])
                instances = int(parts[2])
                avg_ns = float(parts[3])
                name = parts[-1]
                rows.append((time_pct, total_ns, instances, avg_ns, name))
            except (ValueError, IndexError):
                continue
        return rows
    except Exception:
        return []


def _summarize_kernels(raw_output: str) -> Optional[str]:
    """Format cuda_gpu_kern_sum into a markdown table."""
    rows = _parse_nsys_table(raw_output, r"cuda_gpu_kern_sum")
    if not rows:
        return None

    rows.sort(key=lambda r: r[1], reverse=True)

    lines = ["## nsys Kernel Summary (all kernels by total time)", ""]
    lines.append(
        "| Kernel | Instances | Total (us) | Avg (us) | Time% |"
    )
    lines.append(
        "|--------|-----------|------------|----------|-------|"
    )
    for time_pct, total_ns, instances, avg_ns, name in rows:
        clean = _clean_kernel_name(name)
        total_us = total_ns / 1000.0
        avg_us = avg_ns / 1000.0
        lines.append(
            f"| {clean:<50s} | {instances:>9d} | {total_us:>10.2f} | {avg_us:>8.2f} | {time_pct:>5.1f}% |"
        )

    return "\n".join(lines)


def _summarize_nvtx(raw_output: str) -> Optional[str]:
    """Format nvtx_sum into a markdown table."""
    nvtx_rows = _parse_nvtx_table(raw_output)
    if not nvtx_rows:
        return None

    lines = ["## NVTX Range Summary (user-instrumented phase timing)", ""]
    lines.append(f"| {'Range':<40s} | Calls | Avg (us) | Total (us) | Pct   |")
    lines.append(f"|{'-'*42}|-------|----------|------------|-------|")
    for pct, total_ns, instances, avg_ns, name in nvtx_rows:
        total_us = total_ns / 1000.0
        avg_us = avg_ns / 1000.0
        clean = name.lstrip(":")
        lines.append(f"| {clean:<40s} | {instances:>5d} | {avg_us:>8.1f} | {total_us:>10.1f} | {pct:>4.1f}% |")

    return "\n".join(lines)


def _summarize_cuda_api(raw_output: str) -> Optional[str]:
    """Format cuda_api_sum into a markdown table, filtering sync calls."""
    api_rows = _parse_nsys_table(raw_output, r"cuda_api_sum")
    if not api_rows:
        return None

    filtered = [(pct, ns, n, avg, name) for pct, ns, n, avg, name in api_rows
                if "EventSynchronize" not in name and "DeviceSynchronize" not in name]
    if not filtered:
        return None

    lines = ["## CUDA API Summary (CPU time in CUDA driver calls)", ""]
    lines.append(f"| {'API':<40s} | Calls | Total (us) | Avg (us) |")
    lines.append(f"|{'-'*42}|-------|------------|----------|")
    for _, total_ns, instances, avg_ns, name in filtered[:15]:
        total_us = total_ns / 1000.0
        avg_us = avg_ns / 1000.0
        lines.append(f"| {name:<40s} | {instances:>5d} | {total_us:>10.1f} | {avg_us:>8.1f} |")

    return "\n".join(lines)


def _clean_kernel_name(raw_name: str) -> str:
    """Strip void prefix, namespaces, template args, and function args for readability."""
    name = raw_name.strip()
    # An anonymous namespace demangles as "(anonymous namespace)::" (c++filt)
    # or "<unnamed>::" (ncu, nsys); either would be cut as args/template args.
    name = re.sub(r"(\(anonymous namespace\)|<unnamed>)::", "", name)
    name = re.sub(r"^void\s+", "", name)
    name = re.sub(r"<.*", "", name)
    name = re.sub(r"\(.*", "", name)
    parts = name.rsplit("::", 1)
    return parts[-1].strip() if parts else name.strip()
