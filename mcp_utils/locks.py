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

"""Synchronization primitives for serialized benchmarking.

The orchestrator sets SERIALIZE_EVALUATION=true and mounts /coordination/
when tasks need serialized execution. These context managers check the env var
internally so task code can use them unconditionally without branching.
"""

import fcntl
import os
import time
from contextlib import contextmanager


@contextmanager
def benchmark_lock(lock_path: str = "/coordination/.benchmark_lock"):
    """Acquire exclusive benchmark lock if SERIALIZE_EVALUATION=true.

    No-op (yields immediately) if env var is not set.
    Always yields lock_start_time (float) -- even on no-op, yields time.time()
    so make_timing_prefix() always works.
    """
    if os.getenv("SERIALIZE_EVALUATION") != "true":
        yield time.time()
        return

    fd = None
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY)
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n{time.time()}\n".encode())
    except (OSError, IOError) as e:
        if fd is not None:
            os.close(fd)
        raise RuntimeError(f"Failed to acquire benchmark lock: {e}")
    # Release even when the body raises: the MCP server outlives a failed tool
    # call, so a skipped release would hold the lock (shared by every
    # container) until that server exits.
    try:
        yield time.time()
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except (OSError, IOError):
            pass
        os.close(fd)  # also drops the flock if the unlock failed


@contextmanager
def build_slot(max_slots: int = 16,
               path_template: str = "/coordination/.build_slot_{i}"):
    """Acquire one of N build slots if SERIALIZE_EVALUATION=true.

    No-op if env var is not set. When active: spins with 0.5s sleep if all busy.
    Always yields slot index (int) or None on no-op.
    """
    if os.getenv("SERIALIZE_EVALUATION") != "true":
        yield None
        return

    fd = None
    try:
        while True:
            for i in range(max_slots):
                lock_path = path_template.format(i=i)
                fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (BlockingIOError, OSError):
                    os.close(fd)
                    fd = None
                    continue
                # Outside the try: an OSError from the body must propagate,
                # not be taken for a busy slot.
                yield i
                return
            time.sleep(0.5)
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            except (OSError, IOError):
                pass
