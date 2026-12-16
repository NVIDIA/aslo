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

"""Reusable phase-timing (span) utilities for ASLO eval servers."""
import functools
import json
import os
import time
from contextlib import contextmanager

_TIMINGS_FILE = os.environ.get("ASLO_TIMINGS_FILE", "/workspace/timings.jsonl")
_ID = os.environ.get("ASLO_TIMING_ID", "")   # generic run identifier stamped on every span
_sub_start: dict[str, str] = {}   # subtask -> ISO start (first occurrence this call)
_sub_dur: dict[str, float] = {}   # subtask -> accumulated seconds


def reset_subtasks() -> None:
    _sub_start.clear()
    _sub_dur.clear()


@contextmanager
def time_phase(subtask: str):
    """Accumulate wall time of the block under *subtask*; record its first start."""
    _sub_start.setdefault(subtask, time.strftime("%Y-%m-%dT%H:%M:%S"))
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _sub_dur[subtask] = _sub_dur.get(subtask, 0.0) + (time.perf_counter() - t0)


def append_span(entry: dict, path: str | None = None) -> None:
    """Append one span object as a JSONL line. Never raises.

    Reads the module global _TIMINGS_FILE at call time (not a default arg) so
    tests can monkeypatch timing._TIMINGS_FILE.
    """
    try:
        with open(path or _TIMINGS_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def write_span(task: str, subtask: str, start: str, duration: float,
               path: str | None = None, **context) -> None:
    """Build a uniform span dict and append it as one JSONL line. Shared by the
    MCP emit path and (host-side) the orchestrator, so the schema + writer live
    in exactly one place."""
    append_span({
        "task": task,
        "subtask": subtask,
        "start": start,
        "duration": round(duration, 3),
        **context,
    }, path=path)


def _emit_spans(task: str, **context) -> None:
    for subtask, dur in _sub_dur.items():
        write_span(task, subtask, _sub_start[subtask], dur, id=_ID, **context)


def timed_tool(fn):
    """Decorate an MCP tool: reset accumulators, run, emit one span line per
    accumulated subtask -- task=fn.__name__, subtask=build/run, id=_ID.

    functools.wraps keeps the original name/signature/doc so FastMCP
    (inspect.signature follows __wrapped__) sees the real tool schema.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        reset_subtasks()
        try:
            return fn(*args, **kwargs)
        finally:
            _emit_spans(fn.__name__)
    return wrapper
