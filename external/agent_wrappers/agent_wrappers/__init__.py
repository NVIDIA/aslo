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

"""agent_wrappers -- unified interface for multiple agent CLI backends."""

from agent_wrappers.auth import TokenFileError, check_ambient_credentials
from agent_wrappers.backend_specs import (
    BACKEND_SPECS,
    CLAUDE,
    CODEX,
    BackendSpec,
    resolved_image,
)
from agent_wrappers.container import ContainerInfo, reject_credential_env_vars
from agent_wrappers.preflight import (
    CheckResult,
    CheckTier,
    Problem,
    check_config,
)
from agent_wrappers.providers import (
    ProviderError,
    available_providers,
    load_provider,
    resolve_provider,
)
from agent_wrappers.wrapper import (
    AgentBackend,
    create_agent,
    create_container,
    load_config,
    remove_container,
)
from agent_wrappers.claude_cli import (
    ClaudeAgent,
    PermissionModeError,
    create_claude_container,
    remove_claude_container,
)
from agent_wrappers.codex_cli import (
    CodexAgent,
    create_codex_container,
    remove_codex_container,
)

__all__ = [
    "AgentBackend",
    "BACKEND_SPECS",
    "BackendSpec",
    "CLAUDE",
    "ClaudeAgent",
    "CODEX",
    "CheckResult",
    "CheckTier",
    "CodexAgent",
    "PermissionModeError",
    "ContainerInfo",
    "ProviderError",
    "Problem",
    "available_providers",
    "TokenFileError",
    "check_ambient_credentials",
    "check_config",
    "create_agent",
    "create_claude_container",
    "create_codex_container",
    "create_container",
    "load_config",
    "load_provider",
    "remove_claude_container",
    "remove_codex_container",
    "remove_container",
    "reject_credential_env_vars",
    "resolve_provider",
    "resolved_image",
]
