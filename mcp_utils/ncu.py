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

"""Nsight Compute (ncu) runner and output summarizer."""

import os
import re
import shutil
import subprocess
from typing import Optional

from mcp_utils.helpers import (
    format_tool_output, nsight_tmpdir, private_tmp_dir, save_report, timeout_output,
)

# ncu appends its own extension to the -o path: ".ncu-rep" (ncu 2026.2) or
# ".ncu-repz" (ncu 2026.3.1).
NCU_REPORT_EXTS = (".ncu-rep", ".ncu-repz")


def ncu_report_path(base: str) -> str:
    """Path of the report ncu wrote for ``-o base``.

    Returns whichever of ``base.ncu-rep`` / ``base.ncu-repz`` exists (ncu writes
    one), else ``base.ncu-rep``, so a missing report still fails at import with
    ncu's own "could not open report file" error.
    """
    for ext in NCU_REPORT_EXTS:
        if os.path.exists(base + ext):
            return base + ext
    return base + NCU_REPORT_EXTS[0]


def remove_ncu_reports(base: str) -> None:
    """Delete any report an earlier ``-o base`` run left, in either format.

    Reports are root-owned (ncu runs via sudo), so this uses sudo where it is
    available. Best-effort and silent.
    """
    sudo = shutil.which("sudo")
    prefix = [sudo] if sudo else []
    try:
        subprocess.run(prefix + ["rm", "-f"] + [base + ext for ext in NCU_REPORT_EXTS],
                       check=False, capture_output=True, timeout=10)
    except Exception:
        pass


def ncu_run(cmd: list[str], cwd: str, extra_args: str = "",
            kernels: Optional[list[str]] = None,
            launch_count: Optional[int] = None,
            timeout: int = 1200,
            replay_mode: str = "kernel",
            import_rep: bool = True,
            env: Optional[dict] = None) -> str:
    """Run ncu wrapping a command. Returns raw output (or imported rep text).

    Uses sudo for hardware counter access and -E to preserve the environment.
    Optional env overrides the inherited environment for profiling and report import.
    If extra_args is set, uses those as raw ncu flags; kernels, launch_count,
    replay_mode and import_rep are then ignored.
    Otherwise builds ncu command from replay_mode + --set full.
    If kernels is provided, adds --kernel-id regex filter.
    If kernels is None, profiles all launches (no filter).
    If launch_count is set, adds -c N so at most N launches per unique
    kernel-config (per --filter-mode) are profiled -- caps ncu cost.
    If import_rep=True, runs ncu --import on the saved report for text output.
    The default report and ncu's scratch files (TMPDIR) stay in private_tmp_dir().

    Returns "FAILURE: ..." on timeout/error, raw output on success.
    """
    ncu_bin = shutil.which("ncu") or "ncu"
    sudo_ncu = ["sudo", "-E", "env", f"TMPDIR={nsight_tmpdir(as_root=True)}", ncu_bin]
    report_base = os.path.join(private_tmp_dir(), "ncu_report")

    if extra_args:
        full_cmd = sudo_ncu + extra_args.split() + cmd
    else:
        ncu_args = sudo_ncu + [
            "--set", "full",
            "--replay-mode", replay_mode,
            "--filter-mode", "per-launch-config",
            "-f", "-o", report_base,
        ]
        if launch_count:
            ncu_args.extend(["-c", str(launch_count)])
        if kernels:
            kernel_regex = "|".join(kernels)
            ncu_args.extend(["--kernel-id", f"::regex:{kernel_regex}:1"])
        full_cmd = ncu_args + cmd

    run_env = {**os.environ, **env} if env else None
    try:
        result = subprocess.run(
            full_cmd, cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout, env=run_env,
        )
    except subprocess.TimeoutExpired as e:
        partial = timeout_output(e)
        return f"FAILURE: ncu timed out after {timeout}s.\n\n{partial[:2000]}"

    if result.returncode != 0:
        return f"FAILURE: ncu exited with code {result.returncode}\n\n{result.stdout[:4000]}"

    raw_output = result.stdout

    if import_rep and not extra_args:
        try:
            import_result = subprocess.run(
                [ncu_bin, "--import", ncu_report_path(report_base)],
                capture_output=True, text=True, timeout=60, env=run_env,
            )
            if import_result.returncode == 0 and import_result.stdout.strip():
                raw_output = import_result.stdout
        except Exception:
            pass

    return raw_output


_KERNEL_FILTER_FLAGS = ("-k", "--kernel-name", "--kernel-id")


def _has_kernel_filter(extra_args: str) -> bool:
    """True if raw ncu flags already select kernels (-k/--kernel-name/--kernel-id)."""
    return any(tok.split("=", 1)[0] in _KERNEL_FILTER_FLAGS
               or (tok.startswith("-k") and not tok.startswith("--"))  # -kNAME
               for tok in extra_args.split())


def ncu_profile(cmd: list[str], cwd: str, report_path: str,
                extra_args: str = "", kernels: Optional[list[str]] = None,
                launch_count: Optional[int] = None,
                timeout: int = 1200, replay_mode: str = "kernel",
                import_rep: bool = True,
                env: Optional[dict] = None) -> str:
    """Run ncu, summarize, save full output, and return formatted result.

    Combines ncu_run + ncu_summarize + format_tool_output into a single call.
    Returns the formatted result string (without timing prefix -- caller
    prepends timing separately).
    Optional env overrides the inherited environment, as in ncu_run.
    """
    raw = ncu_run(cmd, cwd, extra_args=extra_args, kernels=kernels,
                  launch_count=launch_count,
                  timeout=timeout, replay_mode=replay_mode,
                  import_rep=import_rep, env=env)
    # extra_args replaces the whole default command, kernel filter included.
    # Say so when that silently widened the profile to every kernel.
    note = ""
    if extra_args and kernels and not _has_kernel_filter(extra_args):
        note = ("NOTE: no kernel filter was applied. `extra_args` replaces the "
                "whole default ncu command, including the kernel filter (from "
                "`kernels`), so kernels are profiled unfiltered. Add your own to "
                "extra_args, e.g. `-k regex:<name> -c 1`.\n\n")
    if raw.startswith("FAILURE"):
        save_report(raw, report_path)
        return note + raw
    sfn = ncu_summarize if not extra_args else None
    return note + format_tool_output(raw, report_path, summary_fn=sfn)


def ncu_summarize(raw_output: str) -> Optional[str]:
    """Parse ncu output into per-kernel structured summaries.

    Per kernel: Speed of Light, Launch Config, Occupancy, Compute Workload,
    Memory Workload, Warp State, Headroom, Top optimization opportunities.
    """
    try:
        sig_pattern = re.compile(
            r"^(\s+(?:void\s+)?\S+.*?\(\d+,\s*\d+,\s*\d+\)x\(\d+,\s*\d+,\s*\d+\).*?)$",
            re.MULTILINE,
        )
        splits = sig_pattern.split(raw_output)

        kernels = []
        for i in range(1, len(splits), 2):
            sig_line = splits[i].strip()
            body = splits[i + 1] if i + 1 < len(splits) else ""
            if "Section:" in body:
                kernels.append((sig_line, sig_line + "\n" + body))

        if not kernels:
            return None

        seen = {}
        for name, text in kernels:
            clean = _clean_kernel_name(name)
            if clean not in seen:
                seen[clean] = (name, text)

        summaries = ["## ncu Kernel Summary", ""]
        any_content = False
        for clean_name in seen:
            orig_name, text = seen[clean_name]
            s = _summarize_ncu_kernel(orig_name, text)
            if s:
                summaries.append(s)
                any_content = True

        return "\n".join(summaries) if any_content else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_ncu_metric(text: str, pattern: str) -> Optional[str]:
    """Extract a single metric value from ncu section text."""
    try:
        m = re.search(pattern, text)
        return m.group(1).strip() if m else None
    except Exception:
        return None


def _extract_ncu_advisories(text: str) -> tuple[list[tuple], list[str]]:
    """Extract OPT/INF advisory strings, prioritizing those with Est. Speedup."""
    advisories = []
    speedup_entries = []

    for m in re.finditer(
        r"(OPT|INF)\s+(Est\. Speedup:\s*([\d.]+)%)?\s*(.*?)(?=\n\s*(?:OPT|INF|Section:|\n\n)|\Z)",
        text, re.DOTALL,
    ):
        kind = m.group(1)
        speedup_str = m.group(3)
        body = re.sub(r"\s+", " ", m.group(4)).strip()
        if not body:
            continue
        sent_end = re.search(r"\.\s", body[10:])
        if sent_end and sent_end.start() + 10 < 200:
            body = body[:sent_end.start() + 11]
        else:
            body = body[:200]
        if speedup_str:
            try:
                speedup_entries.append((float(speedup_str), body))
            except ValueError:
                advisories.append(f"{kind}: {body}")
        else:
            advisories.append(f"{kind}: {body}")

    speedup_entries.sort(key=lambda x: x[0], reverse=True)
    return speedup_entries[:3], advisories[:3]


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


def _summarize_ncu_kernel(kernel_name: str, section_text: str) -> Optional[str]:
    """Parse a single kernel's ncu section into a structured summary."""
    lines = []
    lines.append(f"### Kernel: {_clean_kernel_name(kernel_name)}")
    lines.append("")

    compute_pct = _extract_ncu_metric(section_text, r"Compute \(SM\) Throughput\s+%\s+([\d.]+)")
    memory_pct = _extract_ncu_metric(section_text, r"Memory Throughput\s+%\s+([\d.]+)")
    dram_pct = _extract_ncu_metric(section_text, r"DRAM Throughput\s+%\s+([\d.]+)")
    l1_pct = _extract_ncu_metric(section_text, r"L1/TEX Cache Throughput\s+%\s+([\d.]+)")
    l2_pct = _extract_ncu_metric(section_text, r"L2 Cache Throughput\s+%\s+([\d.]+)")

    if compute_pct or memory_pct:
        lines.append("Speed of Light:")
        if compute_pct:
            lines.append(f"  Compute (SM) throughput:  {compute_pct}% of peak")
        if memory_pct:
            lines.append(f"  Memory throughput:        {memory_pct}% of peak")
        if dram_pct:
            lines.append(f"  DRAM throughput:           {dram_pct}% of peak")
        if l1_pct:
            lines.append(f"  L1/TEX throughput:        {l1_pct}% of peak")
        if l2_pct:
            lines.append(f"  L2 throughput:            {l2_pct}% of peak")

        try:
            c = float(compute_pct or 0)
            m_val = float(memory_pct or 0)
            bottleneck = max(c, m_val)
            if bottleneck < 60:
                bound = "latency-bound (both compute and memory < 60%)"
            elif c > m_val:
                bound = "compute-bound"
            else:
                bound = "memory-bound"
            lines.append(f"  Bottleneck:               {bound}")
        except ValueError:
            pass
        lines.append("")

    duration = _extract_ncu_metric(section_text, r"Duration\s+us\s+([\d.]+)")
    block_size = _extract_ncu_metric(section_text, r"Block Size\s+([\d]+)")
    grid_size = _extract_ncu_metric(section_text, r"Grid Size\s+([\d]+)")
    regs = _extract_ncu_metric(section_text, r"Registers Per Thread\s+register/thread\s+([\d]+)")
    shared_static = _extract_ncu_metric(section_text, r"Static Shared Memory Per Block\s+(?:byte|Kbyte)/block\s+([\d.]+)")
    shared_dynamic = _extract_ncu_metric(section_text, r"Dynamic Shared Memory Per Block\s+(?:byte|Kbyte)/block\s+([\d.]+)")

    if duration or block_size:
        lines.append("Launch Configuration:")
        if duration:
            lines.append(f"  Duration:          {duration} us")
        if block_size:
            lines.append(f"  Block size:        {block_size}")
        if grid_size:
            lines.append(f"  Grid size:         {grid_size}")
        if regs:
            lines.append(f"  Registers/thread:  {regs}")
        if shared_static or shared_dynamic:
            lines.append(f"  Shared memory:     {shared_static or '0'} (static) + {shared_dynamic or '0'} (dynamic)")
        lines.append("")

    achieved_occ = _extract_ncu_metric(section_text, r"Achieved Occupancy\s+%\s+([\d.]+)")
    theoretical_occ = _extract_ncu_metric(section_text, r"Theoretical Occupancy\s+%\s+([\d.]+)")
    block_limit_regs = _extract_ncu_metric(section_text, r"Block Limit Registers\s+block\s+(\d+)")

    if achieved_occ or theoretical_occ:
        lines.append("Occupancy:")
        if achieved_occ:
            lines.append(f"  Achieved:     {achieved_occ}%")
        if theoretical_occ:
            lines.append(f"  Theoretical:  {theoretical_occ}%")
        if block_limit_regs and regs:
            lines.append(f"  Limiter:      registers ({regs} regs -> max {block_limit_regs} blocks/SM)")
        lines.append("")

    ipc = _extract_ncu_metric(section_text, r"Executed Ipc Active\s+inst/cycle\s+([\d.]+)")
    issue_busy = _extract_ncu_metric(section_text, r"Issue Slots Busy\s+%\s+([\d.]+)")
    pipe_match = re.search(r"INF\s+(.*?is the highest-utilized pipeline.*?)(?:\n|$)", section_text)

    if ipc or issue_busy:
        lines.append("Compute Workload:")
        if ipc:
            lines.append(f"  Executed IPC Active:      {ipc}")
        if issue_busy:
            lines.append(f"  Issue Slots Busy:         {issue_busy}%")
        if pipe_match:
            pipe_text = re.sub(r"\s+", " ", pipe_match.group(1)).strip()
            sent_end = re.search(r"\.\s", pipe_text)
            if sent_end:
                pipe_text = pipe_text[:sent_end.start() + 1]
            else:
                pipe_text = pipe_text[:120]
            lines.append(f"  Highest pipeline:         {pipe_text}")
        lines.append("")

    mem_throughput_abs = _extract_ncu_metric(section_text, r"Memory Throughput\s+[TGM]byte/s\s+([\d.]+)")
    mem_unit = _extract_ncu_metric(section_text, r"Memory Throughput\s+([TGM]byte/s)")
    l2_hit = _extract_ncu_metric(section_text, r"L2 Hit Rate\s+%\s+([\d.]+)")
    mem_busy = _extract_ncu_metric(section_text, r"Mem Pipes Busy\s+%\s+([\d.]+)")

    if mem_throughput_abs or l2_hit or mem_busy:
        lines.append("Memory Workload:")
        if mem_throughput_abs and mem_unit:
            lines.append(f"  Throughput:       {mem_throughput_abs} {mem_unit}")
        if l2_hit:
            lines.append(f"  L2 hit rate:      {l2_hit}%")
        if mem_busy:
            lines.append(f"  Mem Pipes Busy:   {mem_busy}%")
        lines.append("")

    active_threads = _extract_ncu_metric(section_text, r"Avg\. Active Threads Per Warp\s+([\d.]+)")
    warp_cycles = _extract_ncu_metric(section_text, r"Warp Cycles Per Issued Instruction\s+cycle\s+([\d.]+)")

    if active_threads or warp_cycles:
        lines.append("Warp State:")
        if active_threads:
            lines.append(f"  Avg Active Threads/Warp:  {active_threads} / 32")
        if warp_cycles:
            lines.append(f"  Warp Cycles/Issued Inst:  {warp_cycles}")
        lines.append("")

    if compute_pct or memory_pct:
        try:
            c = float(compute_pct or 0)
            m_val = float(memory_pct or 0)
            bottleneck_pct = max(c, m_val)
            headroom = 100.0 - bottleneck_pct
            bound_label = "compute-bound" if c > m_val else "memory-bound"
            if bottleneck_pct < 60:
                bound_label = "latency-bound"
            lines.append("Headroom:")
            lines.append(f"  Bottleneck utilization:  {bottleneck_pct:.1f}% ({bound_label})")
            lines.append(f"  Headroom:                {headroom:.1f}%")
            lines.append("")
        except ValueError:
            pass

    speedup_entries, advisory_strings = _extract_ncu_advisories(section_text)

    if speedup_entries:
        lines.append("Top optimization opportunities (from ncu):")
        for i, (spd, body) in enumerate(speedup_entries, 1):
            lines.append(f"  {i}. Est. Speedup {spd:.1f}%: {body}")
        lines.append("")

    if advisory_strings:
        lines.append("Advisories:")
        for adv in advisory_strings:
            lines.append(f"  - {adv}")
        lines.append("")

    if len(lines) <= 2:
        return None
    return "\n".join(lines)
