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

"""Machine-independent validation for agent configuration dictionaries."""

from __future__ import annotations

from agent_wrappers.auth import AMBIENT_GUARD_ENV_BY_BACKEND
from agent_wrappers.backend_specs import BACKEND_SPECS, FIRST_PARTY_TOKEN_ENV
from agent_wrappers.providers import available_providers, resolve_provider


CONFIG_KEYS = frozenset({
    "config_version",
    "model",
    "container",
    "label",
    "log_dir",
    "timeout",
    "verbose",
    "system_prompt",
    "add_dirs",
    "mcp_server",
    "mcp_config_path",
})

MODEL_KEYS_SHARED = frozenset({
    "backend",
    "name",
    "effort",
    "access_level",
    "provider",
    "token_file",
})

MODEL_KEYS_BY_BACKEND = {
    "claude": frozenset({
        "max_thinking_tokens",
        "max_output_tokens",
        "show_thinking_summaries",
        "permission_mode",
    }),
    "codex": frozenset({
        "config_overrides",
    }),
}

VALID_ACCESS_LEVELS = frozenset({"none", "read", "full"})
VALID_PERMISSION_MODES = frozenset({"bypass", "auto"})
KNOWN_BACKENDS = frozenset(BACKEND_SPECS)


def _validate_provider(config: dict, backend: str) -> None:
    """Resolve the selected provider and check backend credential coherence."""
    provider, _route, _entry = resolve_provider(config)
    if not provider:
        return

    api_key_env = provider["api_key_env"]
    use_instead = (
        f"Use a distinct name such as 'PROVIDER_API_KEY' in "
        f"{provider.get('source') or 'the provider file'}."
    )
    if api_key_env in AMBIENT_GUARD_ENV_BY_BACKEND.get(backend, ()):
        raise ValueError(
            f"provider {provider['name']!r} declares api_key_env={api_key_env!r}, "
            f"which the ambient-credential guard rejects for backend {backend!r}. "
            f"That would make it both the declared provider key and a guard "
            f"trigger. {use_instead}"
        )
    # Checked across backends: provider mode strips every first-party token
    # variable from the CLI's environment, so the key would never arrive.
    if api_key_env in FIRST_PARTY_TOKEN_ENV:
        raise ValueError(
            f"provider {provider['name']!r} declares api_key_env={api_key_env!r}, "
            f"a first-party token variable, which provider mode removes from the "
            f"CLI's environment. {use_instead}"
        )


def _validate_credential_source(model: dict, backend: str) -> None:
    """Require exactly one of ``model.provider`` and ``model.token_file``."""
    if model.get("provider"):
        if "token_file" in model:
            raise ValueError(
                "model.token_file and model.provider cannot both be set: a "
                "provider authenticates with the key its api_key_env names. "
                "Remove one of them."
            )
        return
    token_file = model.get("token_file")
    if token_file is None or token_file == "":
        raise ValueError(
            f"model.token_file is required without model.provider "
            f"({BACKEND_SPECS[backend].token_hint})"
        )
    if not isinstance(token_file, str):
        raise ValueError(
            f"model.token_file must be a path string, got {type(token_file).__name__}"
        )


def _validate_keys(config: dict) -> None:
    """Reject unknown top-level keys and unknown model-block keys."""
    if "provider" in config:
        raise ValueError(
            "Top-level 'provider' is no longer a config key. Gateways are now "
            "named per model: set model.provider to a provider name and delete "
            "the block. Routes, context windows, and effort ceilings come from "
            f"the provider file. Available: "
            f"{', '.join(available_providers()) or 'none'}."
        )

    unknown_top = set(config) - CONFIG_KEYS
    if unknown_top:
        raise ValueError(
            f"Unknown top-level config keys: {', '.join(sorted(unknown_top))}. "
            f"Allowed: {', '.join(sorted(CONFIG_KEYS))}"
        )

    model = config.get("model", {})
    if not isinstance(model, dict):
        raise ValueError("'model' config block must be a dict")

    backend = model.get("backend", "")
    allowed_model = MODEL_KEYS_SHARED | MODEL_KEYS_BY_BACKEND.get(backend, set())
    unknown_model = set(model) - allowed_model
    if unknown_model:
        raise ValueError(
            f"Unknown keys in 'model' block: {', '.join(sorted(unknown_model))}. "
            f"Allowed: {', '.join(sorted(allowed_model))}"
        )

    access_level = model.get("access_level", "full")
    if access_level not in VALID_ACCESS_LEVELS:
        raise ValueError(
            f"Invalid access_level={access_level!r}. "
            f"Must be one of: {', '.join(sorted(VALID_ACCESS_LEVELS))}"
        )

    permission_mode = model.get("permission_mode", "auto")
    if permission_mode not in VALID_PERMISSION_MODES:
        raise ValueError(
            f"Invalid permission_mode={permission_mode!r}. "
            f"Must be one of: {', '.join(sorted(VALID_PERMISSION_MODES))}"
        )


def validate_config(config: dict) -> None:
    """Validate the machine-independent parts of an agent config."""
    if not isinstance(config, dict):
        raise ValueError("agent config must be a dict")
    model = config.get("model", {})
    if not isinstance(model, dict):
        raise ValueError("'model' config block must be a dict")
    backend = model.get("backend", "")
    if backend not in KNOWN_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r} "
            f"(supported: {', '.join(sorted(KNOWN_BACKENDS))})"
        )

    _validate_keys(config)
    _validate_provider(config, backend)
    _validate_credential_source(model, backend)

    if "container" in config and not isinstance(config["container"], dict):
        raise ValueError("'container' config block must be a dict")

    has_mcp = config.get("mcp_server") or config.get("mcp_config_path")
    access_level = model.get("access_level", "full")
    if has_mcp and access_level != "full":
        raise ValueError(
            f"MCP requires access_level='full', got access_level={access_level!r}. "
            f"MCP tools cannot run with restricted access."
        )
