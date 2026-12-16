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

"""Compilation-database (compile_commands.json) introspection.

Task-agnostic helpers shared by the GPU disassembly / source-profiling tools
(run_cuda_disasm, run_ncu_source): given a build directory and a source name,
resolve the matching compile_commands.json entry, the compiled object it
produces, and a throwaway ``--generate-line-info`` recompile of that single
translation unit.

This consumes the standard JSON Compilation Database (emitted by CMake, Ninja,
Bear, Meson, ...), so nothing here is CMake- or project-specific beyond the
build directory the caller points at. Resolution is deterministic: a `source`
matches by exact/suffix source path, by object (-o) path, or by bare basename
(extension optional). There is intentionally no fuzzy substring match -- an
unknown/ambiguous name returns an actionable error instead of guessing.
"""

import json
import os
import shlex
import subprocess
from typing import Optional

from mcp_utils.helpers import private_tmp_dir, save_report

# Suffixes stripped when reducing a name/object to its translation-unit stem.
_OBJ_SUFFIXES = (".cu.o", ".cu", ".o")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve_compile_entry(build_dir: str, source: str) -> dict:
    """Resolve a `source` name to its single compile_commands.json entry.

    `source` may be a bare basename (extension optional, e.g. ``channel_eq`` /
    ``channel_eq.cu`` / ``channel_eq.cu.o``), a partial or absolute source path,
    or an object (-o) path used to disambiguate a source compiled into several
    targets. Matching is deterministic (component-aligned; no fuzzy substring).

    Raises RuntimeError with an actionable message:
      * no match  -> lists the available .cu sources, and
      * ambiguous -> lists the candidate object paths to re-call with.
    The caller surfaces this verbatim as the tool's ``FAILURE:`` result.
    """
    entries = _load_compile_commands(build_dir)
    q = _norm(source)
    if not q:
        raise RuntimeError(
            "a `source` kernel name is required (no default). Pass the .cu you "
            "are working on -- a bare name or any path.\n"
            f"Available .cu sources: {_cu_sources(entries)}")

    hits = [e for e in entries if _matches(e, q)]
    # Collapse entries that resolve to the same object (a DB may list a TU more
    # than once with an identical -o); those are not a real ambiguity.
    uniq: dict = {}
    for e in hits:
        uniq.setdefault(entry_object_path(e) or id(e), e)
    hits = list(uniq.values())

    if not hits:
        raise RuntimeError(
            f"could not resolve source='{source}' (no match).\n"
            f"Available .cu sources: {_cu_sources(entries)}")
    if len(hits) > 1:
        cands = "\n".join(f"  {entry_object_path(e)}" for e in hits)
        raise RuntimeError(
            f"source='{source}' is ambiguous; it matches multiple objects:\n"
            f"{cands}\n"
            "Re-call with a longer path or one of the object paths above.")
    return hits[0]


def entry_object_path(entry: dict) -> str:
    """Absolute path to the entry's compiled object (its -o argument).

    compile_commands.json conventionally records -o relative to the entry's
    ``directory``; cuobjdump runs with no cwd and needs an absolute path, so we
    resolve it here. Returns "" when the entry has no -o.
    """
    argv = _entry_argv(entry)
    out = ""
    if "-o" in argv:
        i = argv.index("-o")
        if i + 1 < len(argv):
            out = argv[i + 1]
    if not out:
        return ""
    if os.path.isabs(out):
        return out
    directory = entry.get("directory") or ""
    return os.path.normpath(os.path.join(directory, out)) if directory else out


def entry_stem(entry: dict) -> str:
    """Translation-unit stem, e.g. ``channel_eq`` from ``channel_eq.cu``."""
    return _stem(os.path.basename(_norm(entry.get("file", ""))))


def compile_lineinfo_object(entry: dict, *, timeout: int,
                            log_path: Optional[str] = None,
                            out_dir: Optional[str] = None) -> tuple:
    """Recompile one TU with ``--generate-line-info`` into a throwaway object.

    Reuses the entry's own compile command (so flags/includes/gencode match the
    scored build exactly), redirects -o into ``out_dir`` (default:
    ``private_tmp_dir()``), and appends
    ``--generate-line-info`` -- the scored build objects are untouched. This
    lets the disassembler emit ``//## File ..., line N`` source markers.

    Returns ``(temp_obj_path, None)`` on success or ``(None, reason)`` on
    failure (writing the compiler output to ``log_path`` when provided).
    """
    argv = _entry_argv(entry)
    if not argv:
        return None, "compile entry has neither 'arguments' nor 'command'"

    stem = entry_stem(entry)
    temp_obj = os.path.join(out_dir or private_tmp_dir(),
                            f"cuda_disasm_lineinfo_{stem}.cu.o")
    if "-o" in argv:
        oi = argv.index("-o")
        if oi + 1 < len(argv):
            argv[oi + 1] = temp_obj
    else:
        argv += ["-o", temp_obj]
    argv.append("--generate-line-info")

    try:
        r = subprocess.run(argv, cwd=entry.get("directory") or None,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"lineinfo recompile timed out after {timeout}s"
    except Exception as e:  # pragma: no cover - defensive
        return None, f"lineinfo recompile failed to launch: {e}"
    if r.returncode != 0 or not os.path.isfile(temp_obj):
        if log_path:
            save_report(r.stdout, log_path)
            return None, f"lineinfo recompile exit {r.returncode} (see {log_path})"
        return None, f"lineinfo recompile exit {r.returncode}"
    return temp_obj, None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_compile_commands(build_dir: str) -> list:
    ccjson = os.path.join(build_dir, "compile_commands.json")
    if not os.path.isfile(ccjson):
        raise RuntimeError(f"compile_commands.json not found at {ccjson}")
    try:
        with open(ccjson) as f:
            return json.load(f)
    except Exception as e:
        raise RuntimeError(f"could not read compile_commands.json: {e}")


def _entry_argv(entry: dict) -> list:
    """The compile argv, from either the 'arguments' list or 'command' string."""
    if entry.get("arguments"):
        return list(entry["arguments"])
    if entry.get("command"):
        return shlex.split(entry["command"])
    return []


def _norm(path: str) -> str:
    return (path or "").strip()


def _stem(name: str) -> str:
    """Strip a trailing .cu.o / .cu / .o from a basename-ish string."""
    for suf in _OBJ_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def _cu_sources(entries: list) -> list:
    """Sorted unique .cu basename stems in the compile DB (for error messages)."""
    names = set()
    for e in entries:
        base = os.path.basename(_norm(e.get("file", "")))
        if base.endswith(".cu"):
            names.add(base[: -len(".cu")])
    return sorted(names)


def _matches(entry: dict, q: str) -> bool:
    """Deterministic match of query `q` against one compile entry."""
    file = _norm(entry.get("file", ""))
    out = entry_object_path(entry)
    # Component-aligned path / object-path suffix (full, partial, absolute, or
    # object form -- the object form disambiguates same-source-multiple-targets).
    for cand in (file, out):
        if cand and (cand == q or cand.endswith("/" + q)):
            return True
    # Bare name with optional extension (the common case). Only when `q` has no
    # directory component, so a path query never collapses to a basename match.
    if "/" not in q and file and _stem(q) == _stem(os.path.basename(file)):
        return True
    return False
