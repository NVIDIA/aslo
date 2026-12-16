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

"""Dependency-light specifications for supported agent backends."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackendSpec:
    """Declarative facts shared by policy, preflight, and a CLI adapter."""

    name: str
    cli: str
    cli_install_hint: str
    token_hint: str
    """How to create a first-party token and hand it to the library."""
    default_image: str
    credential_env: str
    """The vendor's variable for a first-party token, which the CLI reads."""
    token_kind: str
    """What messages call the token."""


CLAUDE = BackendSpec(
    name="claude",
    cli="claude",
    cli_install_hint=("npm install -g @anthropic-ai/claude-code, or "
                      "curl -fsSL https://claude.ai/install.sh | bash"),
    token_hint=("run 'claude setup-token', save the token to a file (chmod 600) "
                "and set model.token_file, or set model.provider"),
    default_image="agent-worker-claude",
    credential_env="CLAUDE_CODE_OAUTH_TOKEN",
    token_kind="Claude Code OAuth token",
)

CODEX = BackendSpec(
    name="codex",
    cli="codex",
    cli_install_hint="npm install -g @openai/codex",
    token_hint=("create a Codex access token in your ChatGPT workspace settings, "
                "save it to a file (chmod 600) and set model.token_file, or set "
                "model.provider"),
    default_image="agent-worker-codex",
    credential_env="CODEX_ACCESS_TOKEN",
    token_kind="Codex access token",
)

BACKEND_SPECS: dict[str, BackendSpec] = {
    CLAUDE.name: CLAUDE,
    CODEX.name: CODEX,
}

FIRST_PARTY_TOKEN_ENV: tuple[str, ...] = tuple(
    spec.credential_env for spec in BACKEND_SPECS.values()
)
"""Every backend's first-party token variable. Provider-mode children never
see any of them: Codex reads ``CODEX_ACCESS_TOKEN`` even under ephemeral
credential storage, so an exported token would otherwise reach a gateway turn."""


def resolved_image(config: dict, *, fallback: str | None = None) -> str:
    """Return the explicit or backend-default image for *config*."""
    container = config.get("container") or {}
    explicit = container.get("image")
    if explicit:
        return str(explicit)

    backend = (config.get("model") or {}).get("backend", "")
    if not backend and fallback:
        return fallback
    try:
        return BACKEND_SPECS[backend].default_image
    except KeyError as exc:
        raise ValueError(f"Unknown backend {backend!r}") from exc
