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

"""Common helper utilities for ASLO eval servers."""

import atexit
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from datetime import datetime
from typing import Callable, Optional


_private_tmp: Optional[str] = None


def private_tmp_dir() -> str:
    """This process's private directory for profiler reports and scratch files.

    Created on first use with ``tempfile.mkdtemp`` (mode 0700, owned by this
    process's user; again if it was removed or replaced) and removed at exit,
    so nothing lands at a fixed /tmp path that another local user could create
    first, replace, or read. ncu runs as root via sudo and can still write here.
    """
    global _private_tmp
    if _private_tmp is None or not _is_own_private_dir(_private_tmp):
        _private_tmp = tempfile.mkdtemp(prefix="aslo_mcp_")
        atexit.register(_remove_private_tmp, _private_tmp)
    return _private_tmp


def _is_own_private_dir(path: str) -> bool:
    """True if path is still a real directory (not a symlink) that this user
    owns and nobody else can access. If it was removed and something else now
    has its name, private_tmp_dir() makes a new one instead of reusing it."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()
            and not st.st_mode & 0o077)


def nsight_tmpdir(as_root: bool) -> str:
    """TMPDIR for one ncu/nsys run: a subdirectory of ``private_tmp_dir()``.

    Without TMPDIR, Nsight tools keep scratch files and locks in the shared
    /tmp/nvidia. Root-run ncu creates its ``$TMPDIR/nvidia`` mode 0755, which
    would block an unprivileged nsys from creating its own subdirectory there,
    so root and unprivileged runs get separate directories. sudo drops TMPDIR
    (glibc does for setuid programs), so pass it with ``sudo -E env TMPDIR=...``.
    """
    path = os.path.join(private_tmp_dir(), "root" if as_root else "user")
    os.makedirs(path, mode=0o700, exist_ok=True)
    return path


def _remove_private_tmp(path: str) -> None:
    """Delete a private_tmp_dir() at exit. It holds root-owned ncu files, so
    use sudo where it works without a password. Best-effort and silent."""
    sudo = shutil.which("sudo")
    if sudo:
        try:
            subprocess.run([sudo, "-n", "rm", "-rf", path],
                           check=False, capture_output=True, timeout=30)
        except Exception:
            pass
    shutil.rmtree(path, ignore_errors=True)


def save_report(content: str, path: str) -> None:
    """Write profiler/build output to a file (silently ignores errors)."""
    try:
        with open(path, "w") as f:
            f.write(content)
    except Exception:
        pass


def timeout_output(e: subprocess.TimeoutExpired) -> str:
    """Partial output captured before a subprocess timeout, as text.

    TimeoutExpired carries bytes even when the run used text=True.
    """
    out = e.stdout
    if isinstance(out, bytes):
        return out.decode(errors="replace")
    return out or ""


def make_timing_prefix(start: float, end: float) -> str:
    """Format LOCK_START/LOCK_END/EVAL_DURATION prefix string."""
    duration_ms = (end - start) * 1000
    return (
        f"LOCK_START: {_format_timestamp(start)} "
        f"LOCK_END: {_format_timestamp(end)} "
        f"EVAL_DURATION: {duration_ms:.1f}ms\n\n"
    )


def truncate_output(text: str, limit: int = 4000,
                    skip_markers: Optional[list[str]] = None) -> str:
    """Smart truncation: skips benchmark preamble, keeps profiler output.

    If skip_markers provided, jumps past them to show useful content.
    """
    if skip_markers:
        for marker in skip_markers:
            m = re.search(marker, text)
            if m:
                start = max(0, m.start() - 200)
                chunk = text[start:start + limit]
                if start > 0:
                    chunk = f"[...skipped {start} chars of benchmark output...]\n\n" + chunk
                if start + limit < len(text):
                    chunk += "\n\n[...truncated...]"
                return chunk

    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[...truncated...]"


def format_tool_output(output: str, report_path: str,
                       limit: int = 4000,
                       summary_fn: Optional[Callable[[str], Optional[str]]] = None) -> str:
    """Save full output to report_path, return a truncated version with breadcrumb.

    1. Saves full output to report_path via save_report.
    2. If summary_fn is provided and returns non-None, uses that as the body.
    3. Otherwise truncates output to limit chars.
    4. Appends "Full report saved to: <path>" breadcrumb.
    """
    save_report(output, report_path)

    if summary_fn:
        summary = summary_fn(output)
        if summary:
            return summary + f"\n\nFull report saved to: {report_path}"

    if len(output) > limit:
        output = output[:limit] + "\n\n[truncated]"

    return output + f"\n\nFull report saved to: {report_path}"



def _format_timestamp(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')
