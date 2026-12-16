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

"""Task configuration loader for Agentic System Level Optimizer (ASLO).

The dataclass tree in this module is the authoritative schema for
``task_config.json``. The orchestrator consumes the typed ``TaskConfig``
directly; external consumers can call ``validate_raw_config`` with a raw
dict and get back a list of human-readable schema errors.

Schema shape (all nested classes are dataclasses; JSON mirrors the structure
1:1):

    TaskConfig
      container: ContainerConfig
      worker:    WorkerConfig      # .model: list of model blocks (pool)
      manager:   ManagerConfig     # .model + optional per-stage overrides
      <top-level task + evolution-loop fields>

Model fields (``worker.model``, ``manager.model`` and the optional
``manager.{ideas,eval,summarize}_model`` overrides) are overloaded: JSON may
supply a single object or a list, and ``_normalize_models`` wraps a single
object into a one-element list before validation. Pool-capable fields
(``worker.model``, ``manager.ideas_model``) may hold several models; the
single-only fields reject a multi-entry list.

``_validate_and_build`` is one generic recursive walker that handles
validation and construction for every dataclass in the tree. Strict: unknown
keys at any nesting level are rejected (catches typos and old-schema leaks).
"""

import copy
import json
import types
import typing
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Schema dataclasses (mirror the JSON structure)
# ---------------------------------------------------------------------------


@dataclass
class ContainerConfig:
    image: str
    memory: str
    pids_limit: int
    gpu: bool
    # True starts the task's containers with --privileged. agent_wrappers'
    # README ("Container privileges") lists the Docker flags each value means.
    privileged: bool = False


@dataclass
class WorkerConfig:
    # Overloaded: JSON may supply a single object or a list; both are
    # normalized to a list before validation (see _normalize_models). A list
    # is a model pool (execution diversity), round-robined across the
    # population; a single object is just a pool of one.
    model: list
    timeout: float | None = None
    verbose: bool = False


@dataclass
class ManagerConfig:
    # Single fallback model for any manager stage not overridden below.
    # Overloaded like WorkerConfig.model but single-only (a multi-entry list
    # is rejected). Optional only when ideas_model, eval_model, AND
    # summarize_model are all set (nothing left to fall back for); otherwise
    # required. Enforced in _check_model_semantics.
    model: list | None = None
    # Optional per-stage overrides. ideas_model is pool-capable (idea
    # diversity); eval_model (also drives the constraint auditor) and
    # summarize_model are single-only. Unset stages fall back to `model`.
    ideas_model: list | None = None
    eval_model: list | None = None
    summarize_model: list | None = None
    eval_timeout: float | None = None
    ideas_timeout: float | None = None
    summarize_timeout: float | None = None
    constraint_check_timeout: float | None = None
    verbose: bool = False


@dataclass
class TaskConfig:
    # Required nested blocks (no defaults; must be declared first in a
    # dataclass since Python forbids non-default fields after defaulted ones).
    container: ContainerConfig
    worker: WorkerConfig
    manager: ManagerConfig

    # --- Task definition ---
    solution_file: str = "solution.py"
    build_file: str = ""
    mode: str = "extracted"        # "extracted" (default) or "inplace"
    source_root: str = ""          # e.g. "/opt/nvidia/cuBB" for inplace tasks
    starting_solution_dir: str = ""  # relative path to dir with seed files (extracted mode only)
    prompt_file: str = "prompt.md"
    constraint_checks: list[str] = field(default_factory=list)
    env_vars: dict = field(default_factory=dict)

    # --- Orchestration timing ---
    worker_wrap_up_warning_time: int = 0
    manager_wrap_up_warning_time: int = 0
    ideas_max_retries: int = 2

    # --- Evolution loop ---
    higher_is_better: bool = False
    population_size: int = 5
    num_ideas: int = 5
    num_generations: int = 20
    max_parallel: int = 5
    launch_delay: float = 0.0
    serialize_evaluation: bool = False

    # --- Paths ---
    workspace_path: str = "workspaces"

    # --- Summarization ---
    learnings_fallback_max_chars: int = 8000


# ---------------------------------------------------------------------------
# Leaf-type resolution helpers
# ---------------------------------------------------------------------------
# SchemaEntry describes how to runtime-check a single field annotation:
#   - expected_types: tuple of classes to pass to isinstance()
#   - reject_bool:    if True, reject values of type bool even when they would
#                     pass isinstance(int) — bool is a subclass of int in
#                     Python, and we don't want `pids_limit: true` to
#                     silently validate as a valid int.
SchemaEntry = tuple[tuple[type, ...], bool]


_ANNOTATION_TO_RUNTIME: dict[type, SchemaEntry] = {
    str: ((str,), False),
    int: ((int,), True),          # bool subclass of int; reject explicitly
    float: ((int, float), True),  # JSON numbers round-trip to int or float
    bool: ((bool,), False),
}


def _expected_runtime_type_core(annotation) -> SchemaEntry:
    """Map a plain annotation (no Optional wrapping) to a SchemaEntry.

    Used as the inner of ``_expected_runtime_type``; exposed separately so
    the Optional-handling logic can recurse without double-wrapping.
    """
    if annotation in _ANNOTATION_TO_RUNTIME:
        return _ANNOTATION_TO_RUNTIME[annotation]
    if typing.get_origin(annotation) is list:
        return (list,), False
    return (annotation,), False


def _unwrap_optional(annotation) -> tuple[object, bool]:
    """Return ``(inner_annotation, is_optional)``.

    For ``T | None`` / ``Optional[T]`` returns ``(T, True)``; otherwise
    returns ``(annotation, False)``. Only recognizes two-arm unions of the
    form ``(T, NoneType)``.
    """
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return annotation, False


def _expected_runtime_type(annotation) -> SchemaEntry:
    """Leaf-type resolver understanding ``Optional[T]`` as well as plain T."""
    inner, optional = _unwrap_optional(annotation)
    expected, reject_bool = _expected_runtime_type_core(inner)
    if optional:
        expected = expected + (type(None),)
    return expected, reject_bool


def _type_ok(value, expected_types: tuple[type, ...], reject_bool: bool) -> bool:
    if reject_bool and isinstance(value, bool):
        return False
    return isinstance(value, expected_types)


def _type_names(expected_types: tuple[type, ...]) -> str:
    return " or ".join(t.__name__ for t in expected_types)


# ---------------------------------------------------------------------------
# Generic recursive validator + constructor
# ---------------------------------------------------------------------------


def _validate_and_build(cls, value, path: str, errors: list[str]):
    """Validate ``value`` (a dict) against dataclass ``cls``.

    Collects human-readable errors into the shared ``errors`` list. Returns
    a fully-constructed dataclass instance on success; returns ``None`` if
    any validation error occurred (either in ``cls`` or in any nested
    dataclass reached via recursion).

    Applies strict mode at every nesting level: unknown keys in ``value``
    that don't correspond to a field of ``cls`` are reported as errors.
    """
    if not isinstance(value, dict):
        errors.append(
            f"{path or 'task_config'} must be an object "
            f"(got {type(value).__name__})"
        )
        return None

    kwargs: dict = {}
    hints = typing.get_type_hints(cls)

    # Strict: reject unknown keys up front. Catches typos like "timout" that
    # would otherwise be silently dropped while the real field fell back to
    # its default. Applied at every nesting level.
    known = {f.name for f in fields(cls)}
    for key in value:
        if key not in known:
            errors.append(
                f"{(path + '.' + key) if path else key}: unknown field"
            )

    for f in fields(cls):
        key = f.name
        subpath = f"{path}.{key}" if path else key
        if key not in value:
            # Absent field: error only if the dataclass has no default.
            if f.default is MISSING and f.default_factory is MISSING:
                errors.append(f"{subpath} is required")
            continue
        raw = value[key]
        annotation = hints[key]
        inner, is_optional = _unwrap_optional(annotation)

        if is_dataclass(inner):
            # Nested dataclass (optional or required).
            if raw is None and is_optional:
                kwargs[key] = None
            else:
                built = _validate_and_build(inner, raw, subpath, errors)
                if built is not None:
                    kwargs[key] = built
        else:
            # Leaf primitive (Optional or not). _expected_runtime_type
            # handles Optional wrapping internally so None values are
            # accepted for Optional leaves.
            expected, reject_bool = _expected_runtime_type(annotation)
            if _type_ok(raw, expected, reject_bool):
                kwargs[key] = raw
            else:
                errors.append(
                    f"{subpath} must be {_type_names(expected)} "
                    f"(got {type(raw).__name__})"
                )

    if errors:
        return None
    try:
        return cls(**kwargs)
    except TypeError as e:
        # Defensive backstop: kwargs were filtered to known fields and any
        # required absences were already reported. If we still land here the
        # most useful thing to do is surface the raw TypeError so the bug is
        # findable.
        errors.append(f"{path or 'task_config'}: {e}")
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _strip_line_comments(raw: str) -> str:
    """Strip // line comments from JSON."""
    lines = []
    for line in raw.splitlines():
        if line.lstrip().startswith("//"):
            continue
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Model-field overloading (single object OR list -> normalized list)
# ---------------------------------------------------------------------------
# Every model-bearing field accepts either a single object or a list in JSON
# and is normalized to a list before validation, so a single model is just a
# one-element pool and the rest of the machinery has a single code path.
#
# Each entry is (parent_key, field_key, pool_capable): pool_capable fields may
# hold more than one model; single-only fields reject a multi-entry list.
_MODEL_FIELDS: list[tuple[str, str, bool]] = [
    ("worker", "model", True),
    ("manager", "model", False),
    ("manager", "ideas_model", True),
    ("manager", "eval_model", False),
    ("manager", "summarize_model", False),
]


def _normalize_models(data: dict) -> None:
    """Wrap bare-object model fields into single-element lists, in place.

    Guards every hop with ``isinstance(..., dict)`` so a malformed parent or a
    non-object/non-list value is left untouched for the generic validator to
    report with its normal error message.
    """
    if not isinstance(data, dict):
        return
    for parent_key, field_key, _pool in _MODEL_FIELDS:
        parent = data.get(parent_key)
        if not isinstance(parent, dict):
            continue
        value = parent.get(field_key)
        if isinstance(value, dict):
            parent[field_key] = [value]


def _check_model_semantics(data: dict, errors: list[str]) -> None:
    """Structural checks on normalized model lists (elements + arity).

    Backend/model-key validity is intentionally NOT checked here; that is
    ``agent_wrappers``' responsibility, exercised eagerly by the orchestrator
    via ``check_config``. This keeps ``config.py`` dependency-free.
    """
    if not isinstance(data, dict):
        return
    for parent_key, field_key, pool_capable in _MODEL_FIELDS:
        parent = data.get(parent_key)
        if not isinstance(parent, dict):
            continue
        value = parent.get(field_key)
        if value is None or not isinstance(value, list):
            # Absent (optional), or a non-list the generic validator flags.
            continue
        path = f"{parent_key}.{field_key}"
        for i, element in enumerate(value):
            if not isinstance(element, dict):
                errors.append(f"{path}[{i}] must be an object")
            elif "token_file" in element:
                errors.append(
                    f"{path}[{i}].token_file: token files are given on the command "
                    "line (--claude-token-file, --codex-token-file), not in the "
                    "task config"
                )
        if pool_capable:
            if len(value) == 0:
                errors.append(f"{path} must list at least one model")
        elif len(value) != 1:
            errors.append(
                f"{path} accepts a single model only (got {len(value)})"
            )

    # manager.model is the fallback for any manager stage without its own
    # override, so it is required UNLESS every stage is explicitly overridden
    # (then there is nothing to fall back for and no ambiguity).
    manager = data.get("manager")
    if isinstance(manager, dict) and manager.get("model") is None:
        missing = [
            k for k in ("ideas_model", "eval_model", "summarize_model")
            if not manager.get(k)
        ]
        if missing:
            errors.append(
                "manager.model is required unless ideas_model, eval_model, and "
                f"summarize_model are all set (missing: {', '.join(missing)})"
            )


def _validate_config_dict(data: dict, errors: list[str]) -> "TaskConfig | None":
    """Normalize, validate, and (on success) construct a ``TaskConfig``.

    Mutates ``data`` in place (normalization). Callers that don't own ``data``
    must pass a copy. Returns the constructed config, or ``None`` if any error
    was collected.
    """
    _normalize_models(data)
    config = _validate_and_build(TaskConfig, data, "", errors)
    _check_model_semantics(data, errors)
    if errors:
        return None
    return config


def load_task_config(task_path: str) -> TaskConfig:
    """Load and validate ``task_path/task_config.json``.

    Returns a fully-constructed ``TaskConfig``. Raises ``ValueError`` on any
    validation failure; the exception message is the newline-joined list of
    error strings (no preamble — the caller is expected to add a
    human-friendly header identifying the offending config's path).
    """
    path = Path(task_path) / "task_config.json"
    raw = path.read_text(encoding="utf-8")
    cleaned = _strip_line_comments(raw)
    data = json.loads(cleaned)
    errors: list[str] = []
    config = _validate_config_dict(data, errors)
    if errors or config is None:
        raise ValueError("\n".join(errors) if errors else "task_config is invalid")
    return config


def validate_raw_config(task_cfg: dict) -> list[str]:
    """Validate a raw ``task_config.json`` dict against the schema.

    Returns a list of human-readable error strings (empty = valid). Does
    not construct a ``TaskConfig``; use ``load_task_config`` for that. The
    input dict is not mutated (normalization runs on a deep copy).
    """
    errors: list[str] = []
    _validate_config_dict(copy.deepcopy(task_cfg), errors)
    return errors
