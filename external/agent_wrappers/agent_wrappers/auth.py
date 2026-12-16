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

"""Shared credential policy: the ambient guard, provider keys and token files.

A first-party run authenticates only with the token in ``model.token_file``.
The library reads that file only when it starts a CLI process, and sets the
contents, stripped of surrounding whitespace, as the vendor's variable
(``BackendSpec.credential_env``) in that process's environment. It keeps no
copy, and outside a launch it checks only the file's metadata. Nothing here
reads, copies or refreshes a CLI's own login files.
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agent_wrappers.backend_specs import BACKEND_SPECS
from agent_wrappers.providers import available_providers, resolve_provider


AMBIENT_GUARD_ENV_BY_BACKEND = {
    "claude": (
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    ),
    "codex": (
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
    ),
}
"""Exported variables that outrank or redirect a first-party token, so a run
without ``model.provider`` refuses to start while one is set. The token
variables are not here: an exported token is neither rejected nor used,
because the library sets the variable from ``model.token_file``. A provider's
``api_key_env`` may not name any of these for its backend, nor any
first-party token variable (``validation.py``)."""


@dataclass(frozen=True)
class CredentialIssue:
    """One missing or incoherent credential prerequisite."""

    message: str
    remedy: str = ""

    def __str__(self) -> str:
        return f"{self.message} ({self.remedy})" if self.remedy else self.message


class TokenFileError(FileNotFoundError):
    """A ``model.token_file`` the library cannot use.

    :attr:`issue` holds the message and the remedy apart, so a caller that
    supplies the file another way (a command-line flag, say) can word its own
    remedy.
    """

    def __init__(self, issue: CredentialIssue):
        super().__init__(str(issue))
        self.issue = issue


def check_ambient_credentials(
    config: dict,
    env: Mapping[str, str] | None = None,
) -> None:
    """Reject ambient credentials when no provider is declared."""
    if (config.get("model") or {}).get("provider"):
        return
    environment = os.environ if env is None else env
    backend = config.get("model", {}).get("backend", "")
    found = [
        name
        for name in AMBIENT_GUARD_ENV_BY_BACKEND.get(backend, ())
        if environment.get(name)
    ]
    if not found:
        return
    raise ValueError(
        f"Ambient credentials found for backend {backend!r} with no "
        f"model.provider: {', '.join(found)}. This is not an auth path. Unset "
        f"{'it' if len(found) == 1 else 'them'}: a run without a provider "
        f"authenticates only with model.token_file, and a gateway key is named "
        f"by setting model.provider to a provider "
        f"(available: {', '.join(available_providers()) or 'none'})."
    )


def provider_key_issue(
    config: dict,
    *,
    env: Mapping[str, str] | None = None,
) -> CredentialIssue | None:
    """Return an issue when a declared provider's key is unavailable."""
    provider, _route, _entry = resolve_provider(config)
    if not provider:
        return None
    return resolved_provider_key_issue(provider, env=env)


def resolved_provider_key_issue(
    provider: Mapping[str, str],
    *,
    env: Mapping[str, str] | None = None,
) -> CredentialIssue | None:
    """Return an issue when a resolved provider's key is unavailable."""
    environment = os.environ if env is None else env
    api_key_env = provider["api_key_env"]
    if environment.get(api_key_env):
        return None
    return CredentialIssue(
        f"{api_key_env!r}, named by provider {provider['name']!r}, is unset or empty",
        f"export {api_key_env}, or remove model.provider and set model.token_file",
    )


def require_provider_key(
    config: dict,
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Raise when a declared provider's key is unavailable."""
    issue = provider_key_issue(config, env=env)
    if issue:
        raise ValueError(str(issue))


def require_resolved_provider_key(
    provider: Mapping[str, str],
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Raise when an already-resolved provider's key is unavailable."""
    issue = resolved_provider_key_issue(provider, env=env)
    if issue:
        raise ValueError(str(issue))


# ---------------------------------------------------------------------------
# Token files
# ---------------------------------------------------------------------------


def _token_problem(backend: str, path: Path, text: str) -> CredentialIssue:
    spec = BACKEND_SPECS[backend]
    return CredentialIssue(
        f"{backend} token file {str(path)!r} {text}; it should hold one {spec.token_kind}",
        spec.token_hint,
    )


def _token_file(
    config: dict, backend: str | None = None,
) -> tuple[Path | None, CredentialIssue | None]:
    """Check the file named by ``model.token_file`` without opening it.

    Returns the file's path, or ``None`` and the first problem found. Only
    the file's metadata is checked: that it exists, is a regular file, is
    not readable by group or others, is readable, and is not empty. Every
    message names the backend, the path and the kind of token expected.
    """
    model = config.get("model") or {}
    backend = backend or model.get("backend", "")
    spec = BACKEND_SPECS[backend]
    raw = model.get("token_file")
    if not raw or not isinstance(raw, str):
        return None, CredentialIssue(
            f"no model.token_file for backend {backend!r}", spec.token_hint,
        )

    path = Path(raw).expanduser().absolute()
    try:
        info = path.stat()
    except FileNotFoundError:
        return None, _token_problem(backend, path, "does not exist")
    except OSError as exc:
        return None, _token_problem(backend, path, f"cannot be read ({exc.strerror})")
    if not stat.S_ISREG(info.st_mode):
        return None, _token_problem(backend, path, "is not a regular file")
    if info.st_mode & (stat.S_IRGRP | stat.S_IROTH):
        return None, _token_problem(
            backend, path, "is readable by group or others (chmod 600 it)",
        )
    if not os.access(path, os.R_OK):
        return None, _token_problem(
            backend, path, f"cannot be read ({os.strerror(errno.EACCES)})",
        )
    if info.st_size == 0:
        return None, _token_problem(backend, path, "is empty")
    return path, None


def token_file_issue(
    config: dict, *, backend: str | None = None,
) -> CredentialIssue | None:
    """Return an issue when a provider-less config's token file is unusable.

    Checks the file's metadata only and never opens it. ``None`` with a
    provider, which authenticates with its key instead. *backend* defaults
    to ``model.backend``.
    """
    if (config.get("model") or {}).get("provider"):
        return None
    _path, issue = _token_file(config, backend)
    return issue


def _read_token(config: dict, *, backend: str | None = None) -> str:
    """Return the contents of ``model.token_file`` for one launch.

    The only place the library reads a token. It decodes the file as UTF-8
    and removes surrounding whitespace, and does nothing else with the value:
    the caller sets it as the CLI's variable and keeps no copy. Read on every
    launch, so a launch picks up a file replaced since the last one.

    Raises :class:`TokenFileError` with the issue :func:`token_file_issue`
    reports when the file fails that check, and when it cannot be read or
    decoded or nothing is left after stripping. *backend* defaults to
    ``model.backend``.
    """
    path, issue = _token_file(config, backend)
    if issue:
        raise TokenFileError(issue)
    backend = backend or (config.get("model") or {}).get("backend", "")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise TokenFileError(
            _token_problem(backend, path, f"cannot be read ({exc.strerror})")
        ) from None
    # Decoded inside the try but reported after it: a UnicodeDecodeError
    # carries the file's bytes, and raising inside the except would chain it
    # onto the error as its context.
    try:
        token = data.decode("utf-8").strip()
    except UnicodeDecodeError:
        token = None
    del data
    if token is None:
        raise TokenFileError(_token_problem(backend, path, "is not UTF-8 text"))
    if not token:
        raise TokenFileError(_token_problem(backend, path, "is empty"))
    return token
