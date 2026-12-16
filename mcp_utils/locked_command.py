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

"""Run an agent's ad-hoc shell command under the benchmark lock.

Backs the tasks' run_on_gpu / run_on_cpu MCP tools: the command holds the same
lock as the eval and profiler tools, so it never overlaps another worker's
timed run, and a hard cap bounds how long it can hold that lock.
"""

import os
import signal
import subprocess
import time

from mcp_utils.helpers import make_timing_prefix
from mcp_utils.locks import benchmark_lock


def run_locked_command(command: str, cwd: str, timeout: float,
                       output_limit: int = 1000,
                       lock_label: str = "benchmark") -> str:
    """Run *command* via /bin/sh while holding benchmark_lock, capped at *timeout* s.

    Returns an ``EXIT <code>`` (or ``TIMEOUT, ...``) header, the lock timing
    prefix, and the command's stdout/stderr, each cut to *output_limit* chars.
    Returns ``FAILURE, ...`` if the lock cannot be taken or the command cannot
    be started. *lock_label* only names the lock in the timeout message.
    """
    try:
        with benchmark_lock() as lock_start:
            proc = subprocess.Popen(
                command, shell=True, cwd=cwd,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True,
            )
            try:
                out, err = proc.communicate(timeout=timeout)
                rc = proc.returncode
                timed_out = False
            except subprocess.TimeoutExpired:
                # SIGKILL the whole process group so a hung binary (a
                # grandchild of /bin/sh) is actually terminated before the
                # lock is released -- killing only the shell parent would leak it.
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                out, err = proc.communicate()
                rc = None
                timed_out = True
            timing = make_timing_prefix(lock_start, time.time())
    except RuntimeError as e:
        return f"FAILURE,\n{e}"
    except Exception as e:
        import traceback
        return f"FAILURE,\nERROR: {e}\n\n{traceback.format_exc()}"

    header = (
        f"TIMEOUT, command exceeded {timeout}s and was killed "
        f"({lock_label} lock released)."
        if timed_out else f"EXIT {rc}"
    )
    return (
        f"{header}\n\n{timing}"
        f"stdout:\n{out[:output_limit]}\n\n"
        f"stderr:\n{err[:output_limit]}"
    )
