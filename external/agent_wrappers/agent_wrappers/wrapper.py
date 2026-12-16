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

"""Agent wrapper layer -- config loading, backend protocol, and factory.

Provides a unified interface for creating agent sessions and containers
across supported backends (Claude Code CLI and Codex CLI).

Usage::

    from agent_wrappers import load_config, create_container, create_agent

    config = load_config("path/to/config.json")
    ctr = create_container(config)
    agent = create_agent(config, container=ctr)
    agent.send_message("Do something")
    agent.wait()
    print(agent.result)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional, runtime_checkable

from agent_wrappers.auth import check_ambient_credentials
from agent_wrappers.container import remove_container
from agent_wrappers.validation import KNOWN_BACKENDS, validate_config

try:
    from typing import Protocol
except ImportError:
    from typing_extensions import Protocol

if TYPE_CHECKING:
    from agent_wrappers.container import ContainerInfo


_CURRENT_CONFIG_VERSION = 1

@runtime_checkable
class AgentBackend(Protocol):
    """Common interface that all agent backends must satisfy.

    Properties are only meaningful after :meth:`wait` returns.
    """

    def send_message(self, content: str, tag: str = "PROMPT") -> None:
        """Send a user message to the agent."""
        ...

    def schedule_wrapup(self, delay: float, content: str) -> None:
        """Schedule a wrapup message to be injected after *delay* seconds."""
        ...

    def wait(self) -> None:
        """Block until the agent session completes."""
        ...

    @property
    def result(self) -> Optional[str]: ...

    @property
    def cost_usd(self) -> Optional[float]: ...

    @property
    def duration_ms(self) -> Optional[int]: ...

    @property
    def num_turns(self) -> Optional[int]: ...

    @property
    def timed_out(self) -> bool: ...

    @property
    def returncode(self) -> Optional[int]: ...

    @property
    def stderr(self) -> Optional[str]: ...


def load_config(path: str | Path) -> dict:
    """Read and validate an agent config JSON file.

    Checks ``config_version`` and ``model.backend`` are present and
    recognised.  Returns the parsed dict.

    Raises:
        FileNotFoundError: If *path* does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
        ValueError: If required fields are missing or the version is
            unsupported.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        config = json.load(f)

    if "config_version" not in config:
        raise ValueError(f"Missing 'config_version' in {path}")
    if config["config_version"] != _CURRENT_CONFIG_VERSION:
        raise ValueError(
            f"Unsupported config_version={config['config_version']} "
            f"(expected {_CURRENT_CONFIG_VERSION}) in {path}"
        )

    model = config.get("model")
    if not isinstance(model, dict) or "backend" not in model:
        raise ValueError(f"Missing 'model.backend' in {path}")
    if model["backend"] not in KNOWN_BACKENDS:
        raise ValueError(
            f"Unknown backend {model['backend']!r} in {path} "
            f"(supported: {', '.join(sorted(KNOWN_BACKENDS))})"
        )
    validate_config(config)
    return config


def create_container(
    config: dict,
    name: Optional[str] = None,
    env_vars: Optional[dict[str, str]] = None,
) -> "ContainerInfo":
    """Create a container from a config dict.

    Reads ``config["model"]["backend"]`` to select the backend's container
    implementation.  The full config dict is passed through so the backend
    can read ``config["container"]`` for infrastructure settings.

    Returns:
        A :class:`~agent_wrappers.container.ContainerInfo` with the
        container name, workdir, and host_workdir populated.
    """
    model = config.get("model", {})
    backend = model.get("backend", "")
    if backend not in KNOWN_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r} "
            f"(supported: {', '.join(sorted(KNOWN_BACKENDS))})"
        )

    # The guard only, not full validation: this function skips validation today
    # and real callers pass container-only configs that would newly fail it.
    check_ambient_credentials(config)

    if backend == "claude":
        from agent_wrappers.claude_cli import create_claude_container
        return create_claude_container(config, name=name, env_vars=env_vars)
    if backend == "codex":
        from agent_wrappers.codex_cli import create_codex_container
        return create_codex_container(config, name=name, env_vars=env_vars)

    raise ValueError(f"No container implementation for backend {backend!r}")


def create_agent(
    config: dict,
    container: Optional["ContainerInfo"] = None,
    workspace_dir: Optional[str] = None,
    env_vars: Optional[dict[str, str]] = None,
) -> AgentBackend:
    """Create an agent backend from a config dict.

    Reads ``config["model"]["backend"]`` to select the implementation.
    Session settings (label, log_dir, timeout, etc.) are read from the
    config dict by the backend.  Container-specific runtime values come
    from *container*.

    Args:
        config: The full config dict with model, session, and optionally
            container settings.
        container: A :class:`~agent_wrappers.container.ContainerInfo` from
            :func:`create_container`.  Provides container_name and workdir.
        workspace_dir: Working directory for host-only execution (no
            container).  Ignored when *container* is provided.
        env_vars: Extra environment for a host run, the counterpart of
            ``create_container(env_vars=)``: a host run otherwise sees only
            an allowlisted part of this process's environment. The same
            credential-shaped names are rejected. Not allowed with
            *container*, which already has its own.
    """
    validate_config(config)
    check_ambient_credentials(config)

    backend = config.get("model", {}).get("backend", "")
    if backend == "claude":
        from agent_wrappers.claude_cli import ClaudeAgent
        return ClaudeAgent(config, container=container,
                           workspace_dir=workspace_dir, env_vars=env_vars)
    if backend == "codex":
        from agent_wrappers.codex_cli import CodexAgent
        return CodexAgent(config, container=container,
                          workspace_dir=workspace_dir, env_vars=env_vars)

    raise ValueError(f"No implementation for backend {backend!r}")
