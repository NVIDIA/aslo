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

"""Linux perf runner utilities for CPU profiling."""

import glob as globmod
import os
import platform
import shutil
import subprocess
from typing import Optional

from mcp_utils.helpers import save_report, format_tool_output, timeout_output


# ASLO runs agents as non-root users inside containers that are privileged or
# have CAP_PERFMON. Elevation is still required to access CPU performance
# counters when perf_event_paranoid blocks unprivileged collection. Report and
# annotate use the same prefix so they can read the root-owned perf.data
# produced by record.
_PERF_CMD = ["sudo", "-E", "perf"]


def perf_stat(cmd: list[str], cwd: str, extra_args: str = "",
              timeout: int = 180, env: Optional[dict] = None) -> str:
    """Run perf stat -d on a command. Returns merged output.

    If extra_args is provided, uses those as the full perf invocation
    (e.g. "stat -e cache-misses,instructions --"). Otherwise uses perf stat -d.

    Returns "FAILURE: ..." on timeout/error, raw output on success.
    """
    if extra_args:
        full_cmd = _PERF_CMD + extra_args.split() + cmd
    else:
        full_cmd = _PERF_CMD + ["stat", "-d", "--"] + cmd

    run_env = _build_env(env)
    try:
        result = subprocess.run(
            full_cmd, cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout, env=run_env,
        )
    except subprocess.TimeoutExpired as e:
        partial = timeout_output(e)
        return f"FAILURE: perf stat timed out after {timeout}s.\n\n{partial[:2000]}"

    output = result.stdout
    if result.returncode != 0:
        return f"FAILURE: perf stat exited with code {result.returncode}\n\n{output[:4000]}"

    if "perf_event_open" in output or "Permission denied" in output:
        output += "\n\nHINT: Run container with --cap-add SYS_ADMIN --cap-add SYS_PTRACE or --privileged."

    return output


def perf_record(cmd: list[str], cwd: str, event: str = "cycles:u",
                freq: int = 997, timeout: int = 180,
                env: Optional[dict] = None,
                output_path: Optional[str] = None) -> str:
    """Run perf record on a command. Returns path to perf.data file.

    The cmd should be the full command to profile (including any ld-linux wrapper).

    Returns "FAILURE: ..." on timeout/error, path to perf.data on success.
    """
    perf_data = output_path or os.path.join(cwd, "perf.data")
    record_cmd = _PERF_CMD + [
        "record",
        "-e", event,
        "-F", str(freq),
        f"--output={perf_data}",
        "--",
    ] + cmd

    run_env = _build_env(env)
    try:
        result = subprocess.run(
            record_cmd, cwd=cwd,
            capture_output=True, text=True,
            timeout=timeout, env=run_env,
        )
    except subprocess.TimeoutExpired:
        return f"FAILURE: perf record timed out after {timeout}s."

    if result.returncode != 0:
        return f"FAILURE: perf record exited with code {result.returncode}\n\nSTDERR:\n{result.stderr[:2000]}"

    return perf_data


def perf_report(perf_data: str, cwd: str,
                report_args: Optional[list[str]] = None) -> str:
    """Run perf report on a perf.data file. Returns text report.

    Returns "FAILURE: ..." on error, report text on success.
    """
    if report_args is None:
        report_args = ["--stdio", "--no-children", "-n"]

    report_cmd = _PERF_CMD + ["report", "-i", perf_data] + report_args
    try:
        result = subprocess.run(
            report_cmd, cwd=cwd,
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "FAILURE: perf report timed out."

    if result.returncode != 0:
        return f"FAILURE: perf report exited with code {result.returncode}\n\n{result.stderr[:1000]}"

    return result.stdout


def perf_annotate(perf_data: str, symbol: str, cwd: str) -> str:
    """Run perf annotate for a specific symbol. Returns annotated output.

    Returns "FAILURE: ..." on error, annotation text on success.
    """
    ann_cmd = _PERF_CMD + [
        "annotate",
        "-i", perf_data,
        "--stdio",
        f"--symbol={symbol}",
        "--percent-type=local-period",
    ]
    try:
        result = subprocess.run(
            ann_cmd, cwd=cwd,
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "FAILURE: perf annotate timed out."

    if result.returncode != 0:
        return f"FAILURE: perf annotate exited with code {result.returncode}\n\n{result.stderr[:1000]}"

    return result.stdout


def perf_stat_profile(cmd: list[str], cwd: str, report_path: str,
                      extra_args: str = "", timeout: int = 180,
                      limit: int = 6000, env: Optional[dict] = None) -> str:
    """Run perf stat, save full output, and return formatted result.

    Returns the formatted result string (without timing prefix -- caller
    prepends timing separately).
    """
    raw = perf_stat(cmd, cwd, extra_args=extra_args, timeout=timeout, env=env)
    if raw.startswith("FAILURE"):
        save_report(raw, report_path)
        return raw
    return format_tool_output(raw, report_path, limit)


def perf_report_profile(cmd: list[str], cwd: str, build_dir: str,
                        report_path: str, event: str = "cycles:u",
                        freq: int = 997, timeout: int = 180,
                        limit: int = 6000, env: Optional[dict] = None,
                        output_path: Optional[str] = None) -> str:
    """Run perf record + report with ld_linux wrapper, save, and return formatted result.

    Handles prepare_ld_linux_wrapper setup and cleanup internally.
    The cmd should be the unwrapped command (e.g. [benchmark_path] + args).
    build_dir is used to set up the ld_linux wrapper for stable symbol resolution.
    """
    ld_linux, libs_dir = prepare_ld_linux_wrapper(build_dir)
    wrapped_cmd = [ld_linux, "--library-path", libs_dir] + cmd
    try:
        perf_data = perf_record(wrapped_cmd, cwd, event=event, freq=freq,
                                timeout=timeout, env=env, output_path=output_path)
        if perf_data.startswith("FAILURE"):
            return perf_data
        report = perf_report(perf_data, cwd)
        if report.startswith("FAILURE"):
            return report
        return format_tool_output(report, report_path, limit)
    finally:
        shutil.rmtree(libs_dir, ignore_errors=True)


def perf_annotate_profile(cmd: list[str], cwd: str, build_dir: str,
                          report_path: str, symbol: str,
                          event: str = "cycles:u", freq: int = 997,
                          timeout: int = 180, limit: int = 6000,
                          env: Optional[dict] = None,
                          output_path: Optional[str] = None) -> str:
    """Run perf record + annotate with ld_linux wrapper, save, and return formatted result.

    Handles prepare_ld_linux_wrapper setup and cleanup internally.
    The cmd should be the unwrapped command (e.g. [benchmark_path] + args).
    build_dir is used to set up the ld_linux wrapper for stable symbol resolution.
    """
    ld_linux, libs_dir = prepare_ld_linux_wrapper(build_dir)
    wrapped_cmd = [ld_linux, "--library-path", libs_dir] + cmd
    try:
        perf_data = perf_record(wrapped_cmd, cwd, event=event, freq=freq,
                                timeout=timeout, env=env, output_path=output_path)
        if perf_data.startswith("FAILURE"):
            return perf_data
        ann = perf_annotate(perf_data, symbol, cwd)
        if ann.startswith("FAILURE"):
            return ann
        return format_tool_output(ann, report_path, limit)
    finally:
        shutil.rmtree(libs_dir, ignore_errors=True)


def prepare_ld_linux_wrapper(build_dir: str) -> tuple[str, str]:
    """Copy system libs for stable perf symbol resolution (overlayfs workaround).

    Auto-detects architecture via platform.machine() to find the correct
    /usr/lib/<multiarch-tuple>/ path (aarch64-linux-gnu, x86_64-linux-gnu, etc).
    Copies lib*.so* and ld-*.so* into build_dir/libs/.
    Returns (ld_linux_path, libs_dir) for use in perf record commands.
    """
    libs_dir = os.path.join(build_dir, "libs")
    os.makedirs(libs_dir, exist_ok=True)

    multiarch = _get_multiarch_tuple()
    sys_lib_dir = f"/usr/lib/{multiarch}"

    for lib in globmod.glob(f"{sys_lib_dir}/lib*.so*"):
        try:
            shutil.copy2(lib, libs_dir)
        except (OSError, IOError):
            pass
    for lib in globmod.glob(f"{sys_lib_dir}/ld-*.so*"):
        try:
            shutil.copy2(lib, libs_dir)
        except (OSError, IOError):
            pass

    machine = platform.machine()
    if machine == "aarch64":
        ld_name = "ld-linux-aarch64.so.1"
    elif machine in ("x86_64", "AMD64"):
        ld_name = "ld-linux-x86-64.so.2"
    else:
        ld_name = f"ld-linux-{machine}.so.1"

    ld_linux = os.path.join(libs_dir, ld_name)
    return ld_linux, libs_dir


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_multiarch_tuple() -> str:
    machine = platform.machine()
    if machine == "aarch64":
        return "aarch64-linux-gnu"
    elif machine in ("x86_64", "AMD64"):
        return "x86_64-linux-gnu"
    else:
        return f"{machine}-linux-gnu"


def _build_env(env: Optional[dict]) -> Optional[dict]:
    if not env:
        return None
    run_env = os.environ.copy()
    run_env.update(env)
    return run_env
