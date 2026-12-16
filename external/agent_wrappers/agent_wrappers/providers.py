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

"""Provider registry -- named gateway definitions loaded from JSON files.

A task selects a gateway with one key on the model it applies to::

    {"backend": "claude", "name": "claude-opus-5-5", "provider": "my_gateway"}

``my_gateway`` names a file on the search path. The file holds the facts a
CLI cannot infer for a gateway route -- the route string, the context window,
the reasoning-effort ceiling, and which backend the route is used on. Those
facts are measured, not declared by whoever writes the task, which is why they
live here rather than in a task config: a window is either right or the run dies
on ``context_window_exceeded``, and there is nothing for a task to have an
opinion about.

Provider files are therefore the single source of truth. A task names a
provider, a model, and an effort preference, and nothing else. There is no
task-level override of a route or a window.

Search order
------------

``AGENT_WRAPPERS_PROVIDERS`` is an ``os.pathsep``-separated list of directories
searched before the bundled ``providers/`` directory, so a site can add its own
gateway or shadow a bundled one without editing the package. First match wins.

Only files directly in a searched directory are providers. Bundled provider
files are site-local and are left out of source releases, so a released
``providers/`` directory holds only ``examples/``, a reference file that is
never loaded.

Backend pairing
---------------

Each entry names exactly one ``backend``. A route that is worth running on both
gets one entry per pairing rather than a list, because the per-backend facts
genuinely differ and a single row cannot state them: the two CLIs do not even
share an effort vocabulary (Claude Code accepts ``max`` and rejects ``none``;
Codex accepts ``none`` and defaults to a ``max`` many routes refuse), and the
same route can accept different efforts through each CLI. One entry per
pairing keeps every field unambiguous, which
is what lets ``efforts`` name the exact set that pairing accepts -- required on
codex entries, and optional on claude ones because Claude Code owns the flag
until the route is non-Anthropic and starts validating it too.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from agent_wrappers.backend_specs import BACKEND_SPECS

_SEARCH_PATH_ENV = "AGENT_WRAPPERS_PROVIDERS"
_BUNDLED_DIR = Path(__file__).resolve().parent / "providers"

_PROVIDER_KEYS = frozenset({"base_url", "api_key_env", "wire_api", "models"})
_REQUIRED_PROVIDER_KEYS = frozenset({"base_url", "api_key_env", "models"})

_ENTRY_KEYS = frozenset({"route", "context_window", "efforts", "backend"})
_REQUIRED_ENTRY_KEYS = frozenset({"route", "context_window", "backend"})

# Keys that would mean someone pasted the secret itself into a provider file.
# Provider files are checked into source control and the resolved provider is
# written to log_dir/provider_resolved.json on every run.
_SECRET_SHAPED_KEYS = frozenset({"api_key", "token", "auth_token", "secret", "key"})

# Ordered lowest to highest. `max` is the top rung and a literal some routes
# want -- a route can accept it while rejecting a rung below it -- while Codex
# sends it as a default most gateways refuse. Ordering is what lets a requested effort
# snap into whatever set a route actually accepts.
EFFORT_ORDER = ("none", "low", "medium", "high", "xhigh", "max")
_VALID_EFFORTS = frozenset(EFFORT_ORDER)

_KNOWN_BACKENDS = frozenset(BACKEND_SPECS)

# Codex reserves its built-in provider ids; reusing one shadows the built-in.
# The filename becomes that id, so the constraint lands on the filename.
_RESERVED_PROVIDER_IDS = frozenset({"openai", "oss", "azure"})

# Codex's two wire formats. They are not interchangeable: this Codex speaks
# `responses`, and a gateway that only offers chat completions needs saying so.
_VALID_WIRE_APIS = frozenset({"responses", "chat"})
_DEFAULT_WIRE_API = "responses"

_ENV_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PROVIDER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# Claude Code applies Math.max(1e5, window), so a lower declared value is
# silently raised and the file would be stating something untrue.
_CLAUDE_CONTEXT_FLOOR = 100_000
_ANTHROPIC_PLAIN_WINDOW = 200_000
_ANTHROPIC_1M_WINDOW = 1_000_000
_ONE_M_SUFFIX = "[1m]"

# Keyed by (name, search path) so a test that repoints the search path sees its
# own files rather than a neighbour's. Not keyed by mtime: a caller that edits a
# file in place mid-process must call clear_cache().
_CACHE: dict[tuple, dict] = {}


class ProviderError(ValueError):
    """A provider file is missing, malformed, or does not cover the request.

    A ValueError subclass so existing ``except ValueError`` handlers around
    config validation keep working, while callers that want to distinguish a
    registry problem from any other bad config can.
    """


def clear_cache() -> None:
    """Drop memoized provider files. For tests that rewrite files in place."""
    _CACHE.clear()


def provider_search_path() -> list[Path]:
    """Directories searched for provider files, in precedence order.

    ``AGENT_WRAPPERS_PROVIDERS`` entries come first so a site can shadow a
    bundled provider, then the bundled directory. Blank segments are dropped so
    a trailing separator is harmless.
    """
    dirs = [
        Path(part) for part in os.environ.get(_SEARCH_PATH_ENV, "").split(os.pathsep)
        if part.strip()
    ]
    dirs.append(_BUNDLED_DIR)
    return dirs


def available_providers() -> list[str]:
    """Provider names discoverable on the search path, sorted and deduplicated.

    A name shadowed by an earlier directory is listed once, since it resolves
    once.
    """
    names: set[str] = set()
    for directory in provider_search_path():
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            if _PROVIDER_NAME_RE.match(path.stem):
                names.add(path.stem)
    return sorted(names)


def _find_provider_file(name: str) -> Path:
    for directory in provider_search_path():
        candidate = directory / f"{name}.json"
        if candidate.is_file():
            return candidate
    known = available_providers()
    raise ProviderError(
        f"Unknown provider {name!r}. Known: {', '.join(known) or '(none)'}. "
        f"Searched: {', '.join(str(d) for d in provider_search_path())}. "
        f"Add a directory to {_SEARCH_PATH_ENV} to register your own."
    )


def _validate_entry(name: str, key: str, entry: object) -> None:
    """Validate one ``models`` entry of a provider file.

    Independent of what is running: every rule is a property of the route paired
    with the entry's own declared ``backend``, so a file validates once at load
    rather than differently per invocation.
    """
    where = f"{name}.json models[{key!r}]"
    if not isinstance(entry, dict):
        raise ProviderError(
            f"{where} must be an object with 'route', 'context_window', and "
            f"'backend'."
        )

    unknown = set(entry) - _ENTRY_KEYS
    if unknown:
        raise ProviderError(
            f"Unknown keys in {where}: {', '.join(sorted(unknown))}. "
            f"Allowed: {', '.join(sorted(_ENTRY_KEYS))}"
        )
    missing = sorted(_REQUIRED_ENTRY_KEYS - set(entry))
    if missing:
        raise ProviderError(f"{where} is missing: {', '.join(missing)}")

    route = entry["route"]
    if not isinstance(route, str) or not route.strip():
        raise ProviderError(f"{where}.route must be a non-empty string")

    backend = entry["backend"]
    if not isinstance(backend, str) or backend not in _KNOWN_BACKENDS:
        raise ProviderError(
            f"{where}.backend must be one of: "
            f"{', '.join(sorted(_KNOWN_BACKENDS))}. Got {backend!r}. A route "
            f"worth running on both gets one entry per pairing."
        )

    window = entry["context_window"]
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ProviderError(
            f"{where}.context_window must be a positive integer. Neither CLI can "
            f"infer a window for a gateway route: codex leaves it unset and dies "
            f"on context_window_exceeded, and Claude Code silently clamps to "
            f"{_ANTHROPIC_PLAIN_WINDOW}."
        )

    is_1m = route.endswith(_ONE_M_SUFFIX)
    if is_1m and backend == "codex":
        raise ProviderError(
            f"{where}.route uses the '{_ONE_M_SUFFIX}' suffix, which is a Claude "
            f"Code convention it strips before sending. The codex backend would "
            f"forward the literal string and the gateway would reject it, so "
            f"backend cannot be 'codex'."
        )

    if backend == "claude":
        if window < _CLAUDE_CONTEXT_FLOOR:
            raise ProviderError(
                f"{where}.context_window={window} is below the "
                f"{_CLAUDE_CONTEXT_FLOOR} floor Claude Code enforces, which would "
                f"silently raise it."
            )
        # For Anthropic routes the window is set by the presence of the [1m]
        # suffix, not by CLAUDE_CODE_MAX_CONTEXT_TOKENS, which is inert there.
        # Requiring agreement stops the file drifting from what Claude Code will
        # actually enforce.
        if _is_anthropic_route(route):
            expected = _ANTHROPIC_1M_WINDOW if is_1m else _ANTHROPIC_PLAIN_WINDOW
            if window != expected:
                suffix_note = (
                    f"a '{_ONE_M_SUFFIX}' route must declare {_ANTHROPIC_1M_WINDOW}"
                    if is_1m else
                    f"a plain Anthropic route must declare "
                    f"{_ANTHROPIC_PLAIN_WINDOW}; append '{_ONE_M_SUFFIX}' to the "
                    f"route for {_ANTHROPIC_1M_WINDOW}"
                )
                raise ProviderError(
                    f"{where}.context_window={window} disagrees with route "
                    f"{route!r}: {suffix_note}."
                )

    # `efforts` lists every value the pairing accepts, not a ceiling. A ceiling
    # cannot describe a route that accepts rungs on both sides of one it
    # rejects. Codex must have the list because
    # it defaults to a `max` most routes refuse; Claude Code owns the flag on
    # Anthropic routes and needs none, but a non-Anthropic route reached through
    # it does validate the value, so the field is allowed there too.
    efforts = entry.get("efforts")
    if efforts is None:
        if backend == "codex":
            raise ProviderError(
                f"{where}.efforts is required when backend is 'codex'. Codex "
                f"defaults to 'max', which most routes reject, so the accepted "
                f"set has to be stated per route rather than assumed."
            )
        return

    if not isinstance(efforts, list) or not efforts:
        raise ProviderError(
            f"{where}.efforts must be a non-empty list of effort names, got "
            f"{efforts!r}. Allowed: {', '.join(EFFORT_ORDER)}"
        )
    unknown = [e for e in efforts if e not in _VALID_EFFORTS]
    if unknown:
        raise ProviderError(
            f"Invalid {where}.efforts entries {unknown!r}. "
            f"Allowed: {', '.join(EFFORT_ORDER)}"
        )
    if len(set(efforts)) != len(efforts):
        raise ProviderError(f"{where}.efforts repeats a value: {efforts!r}.")
    if backend == "claude" and "none" in efforts:
        raise ProviderError(
            f"{where}.efforts lists 'none', which Claude Code rejects before "
            f"the request leaves the CLI. List only what the CLI and the route "
            f"both accept."
        )


def _is_anthropic_route(route: str) -> str:
    """Return the route with any ``[1m]`` suffix stripped, if it is Anthropic.

    Returns an empty string for non-Anthropic routes. Matches both gateway routes
    (``vendor/anthropic/claude-opus-5``) and bare first-party-style names
    (``claude-opus-5``), because Claude Code normalizes the former back to the
    latter before deciding what window to enforce.
    """
    bare = route[: -len(_ONE_M_SUFFIX)] if route.endswith(_ONE_M_SUFFIX) else route
    if "anthropic/" in bare or bare.split("/")[-1].startswith("claude-"):
        return bare
    return ""


def _validate_provider_file(name: str, path: Path, data: object) -> dict:
    """Validate a parsed provider file and return it with ``name`` filled in.

    ``name`` is not a field in the file -- it is the filename, so there is one
    place to change it and no way for the two to disagree. Callers still get it
    on the returned dict because Codex uses it as the provider table id.
    """
    if not isinstance(data, dict):
        raise ProviderError(f"{path} must contain a JSON object")

    secret_shaped = {k for k in data if k.lower() in _SECRET_SHAPED_KEYS}
    if secret_shaped:
        raise ProviderError(
            f"{path} must not contain the secret itself (found: "
            f"{', '.join(sorted(secret_shaped))}). Use 'api_key_env' to name the "
            f"environment variable holding it."
        )

    if "name" in data:
        raise ProviderError(
            f"{path} must not declare 'name': the filename is the provider name, "
            f"so a 'name' field could disagree with how tasks refer to it."
        )

    unknown = set(data) - _PROVIDER_KEYS
    if unknown:
        raise ProviderError(
            f"Unknown keys in {path}: {', '.join(sorted(unknown))}. "
            f"Allowed: {', '.join(sorted(_PROVIDER_KEYS))}"
        )
    missing = sorted(_REQUIRED_PROVIDER_KEYS - set(data))
    if missing:
        raise ProviderError(f"{path} is missing: {', '.join(missing)}")

    base_url = data["base_url"]
    if not isinstance(base_url, str) or not base_url.strip():
        raise ProviderError(f"{path}: base_url must be a non-empty string")

    api_key_env = data["api_key_env"]
    if not isinstance(api_key_env, str) or not _ENV_VAR_RE.match(api_key_env):
        raise ProviderError(
            f"{path}: api_key_env={api_key_env!r} must be a valid environment "
            f"variable name matching {_ENV_VAR_RE.pattern}. It is expanded by a "
            f"shell inside the container, so it cannot be arbitrary text."
        )

    wire_api = data.get("wire_api", _DEFAULT_WIRE_API)
    if wire_api not in _VALID_WIRE_APIS:
        raise ProviderError(
            f"{path}: wire_api={wire_api!r} must be one of "
            f"{', '.join(sorted(_VALID_WIRE_APIS))}"
        )

    models = data["models"]
    if not isinstance(models, dict):
        raise ProviderError(f"{path}: models must be an object of name -> entry")
    if not models:
        raise ProviderError(
            f"{path}: models must not be empty. An empty map would send "
            f"first-party model names to the gateway, which returns 404."
        )
    for key, entry in models.items():
        _validate_entry(name, key, entry)

    return {
        "name": name,
        "base_url": base_url,
        "api_key_env": api_key_env,
        "wire_api": wire_api,
        "models": models,
        "source": str(path),
    }


def load_provider(name: str) -> dict:
    """Load, validate, and memoize the named provider file.

    The returned dict carries ``name`` (from the filename), ``wire_api``
    (defaulted), and ``source`` (the file it came from, for the resolution
    record) alongside the file's own fields.
    """
    if not isinstance(name, str) or not _PROVIDER_NAME_RE.match(name):
        raise ProviderError(
            f"provider={name!r} must match {_PROVIDER_NAME_RE.pattern}: it is a "
            f"filename on the provider search path, and Codex's provider table id."
        )
    if name in _RESERVED_PROVIDER_IDS:
        raise ProviderError(
            f"provider={name!r} is a codex built-in provider id, and using it "
            f"would shadow the built-in. Rename the provider file."
        )

    cache_key = (name, tuple(str(d) for d in provider_search_path()))
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached

    path = _find_provider_file(name)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProviderError(f"{path} is not valid JSON: {exc}") from exc

    provider = _validate_provider_file(name, path, data)
    _CACHE[cache_key] = provider
    return provider


def resolve_provider(config: dict) -> tuple[dict, str, dict]:
    """Resolve ``model.provider`` to ``(provider, route, entry)``.

    Returns ``({}, "", {})`` when no provider is named, which is the first-party
    path where ``model.name`` is already the name to send.

    Called from both ``check_config`` and the backend constructors. Failing
    closed in both paths means a direct constructor call cannot let an unmapped
    name reach the gateway as a 404.
    """
    model = config.get("model") or {}
    name = model.get("provider") or ""
    if not name:
        return {}, "", {}

    provider = load_provider(name)
    model_name = model.get("name") or ""
    if not model_name:
        raise ProviderError(
            f"model.name is required when model.provider={name!r} is set, so it "
            f"can be resolved to a gateway route."
        )

    entry = provider["models"].get(model_name)
    if entry is None:
        raise ProviderError(
            f"model.name={model_name!r} is not in provider {name!r}. "
            f"Known: {_summarize(sorted(provider['models']))}"
        )

    backend = model.get("backend") or ""
    if backend and backend != entry["backend"]:
        raise ProviderError(
            f"model.name={model_name!r} in provider {name!r} is a "
            f"{entry['backend']!r} entry, not {backend!r}. "
            f"{_alternatives_hint(provider, model_name, backend)}"
        )

    return provider, entry["route"], entry


def _summarize(names: list[str], limit: int = 12) -> str:
    """Join *names*, truncating past *limit*.

    A provider can hold a hundred entries, and an error that pastes all of them
    buries the sentence explaining what went wrong.
    """
    if len(names) <= limit:
        return ", ".join(names)
    return f"{', '.join(names[:limit])}, and {len(names) - limit} more"


def _alternatives_hint(provider: dict, model_name: str, backend: str) -> str:
    """Name the sibling entries that would work, for a backend mismatch.

    Since each entry names one backend, a route usable from both appears twice
    under suffixed keys, so the fix for a mismatch is usually one suffix away and
    worth spelling out rather than making the reader diff the provider file.

    The stem walk is what finds it: dropping trailing ``-`` segments off the
    requested name turns ``open-model-claude`` into ``open-model``, which matches
    the ``open-model-codex`` sibling. Without it a name whose backend suffix is wrong
    has no literal prefix match and the hint degrades to listing the whole
    provider.
    """
    usable = sorted(
        key for key, entry in provider["models"].items()
        if entry["backend"] == backend
    )
    if not usable:
        return f"No entry in this provider works on {backend!r}."

    stem = model_name
    while stem:
        near = [key for key in usable if key != model_name and key.startswith(stem)]
        if near:
            return f"Try: {_summarize(near)}"
        stem = stem.rpartition("-")[0]
    return f"Models available on {backend!r}: {_summarize(usable)}"


def resolve_effort(requested: str, allowed: Optional[list] = None) -> str:
    """The effort actually sent, snapped into what the route accepts.

    *allowed* is an entry's ``efforts`` list, or ``None`` when the route states
    no vocabulary and the CLI owns the flag.

    ``max`` means "the most this route offers", so it lands on the highest
    allowed rung rather than on the literal string -- which is how a task can
    ask for maximum reasoning without knowing that one route spells it
    ``xhigh`` and another spells it ``max``.

    Any other value steps *down* to the nearest allowed rung and never up, so a
    task asking for less is not silently billed for more. Stepping up happens
    only when nothing lower exists, because sending an unsupported value fails
    the turn outright and a more expensive answer beats no answer.

    A value this ladder does not know is returned unchanged, so it fails at the
    gateway rather than being quietly rewritten.
    """
    if not requested or not allowed:
        return requested
    ranked = sorted(allowed, key=EFFORT_ORDER.index)
    if requested == "max":
        return ranked[-1]
    if requested in ranked:
        return requested
    if requested not in _VALID_EFFORTS:
        return requested
    wanted = EFFORT_ORDER.index(requested)
    lower = [e for e in ranked if EFFORT_ORDER.index(e) < wanted]
    return lower[-1] if lower else ranked[0]


def resolution_record(
    provider: dict, route: str, entry: dict, effort: str = "",
) -> dict:
    """The facts a run resolved to, for ``log_dir/provider_resolved.json``.

    The agent config written next to this stays exactly what the caller wrote,
    so without this record a run is only reproducible for as long as the
    provider file is unchanged. Claude's route is recoverable from ``modelUsage``
    in the journal; Codex's was recoverable from nothing.

    Carries ``api_key_env`` (the variable's name) and never its value.
    """
    record = {
        "provider": provider["name"],
        "source": provider.get("source", ""),
        "base_url": provider["base_url"],
        "api_key_env": provider["api_key_env"],
        "wire_api": provider.get("wire_api", _DEFAULT_WIRE_API),
        "route": route,
        "context_window": entry["context_window"],
        "backend": entry["backend"],
        "efforts": entry.get("efforts"),
    }
    if effort:
        record["effort"] = effort
    return record


def write_resolution_record(
    log_dir: Optional[Path],
    provider: dict,
    route: str,
    entry: dict,
    effort: str = "",
) -> None:
    """Write the resolution record beside ``agent_config.json``.

    On the first-party path this *removes* any record instead of skipping the
    write, so that the file's absence means what it is read as meaning. Skipping
    leaves a stale record behind whenever a log_dir is reused with a config that
    dropped its provider -- an ``agent_config.json`` naming no provider next to a
    record naming a gateway route, which is worse than no record at all.
    """
    if not log_dir:
        return
    path = Path(log_dir) / "provider_resolved.json"
    if not provider:
        path.unlink(missing_ok=True)
        return
    path.write_text(
        json.dumps(resolution_record(provider, route, entry, effort), indent=2),
        encoding="utf-8",
    )
