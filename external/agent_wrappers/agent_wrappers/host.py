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

"""The environment and config directory of a host (non-container) run.

A container run sees what its image sets plus what the library forwards. A
host run is made to see the same: an allowlisted slice of this process's
environment stands in for the image's ``ENV``, the library adds its own
variables, and the CLI gets a fresh config directory, so nothing from the
operator's shell, ``~/.claude`` or ``~/.codex`` (a stored login, settings,
hooks, instructions) reaches it. Anything task-specific is passed explicitly
through ``create_agent(env_vars=)``, as ``create_container(env_vars=)`` does
for a container.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

HOST_ENV_NAMES = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TZ", "TMPDIR", "TERM",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
})
"""Variables a host run inherits from this process: locale, identity, proxies
and certificate bundles, plus every ``LC_*``."""

HOST_ENV_PREFIXES = ("LC_",)

HOST_ENV_DEFAULTS = {"DISABLE_AUTOUPDATER": "1"}
"""Set on every host run, as the images set them with ``ENV``."""

CONFIG_DIR_PREFIX = "agent-wrappers-"


def config_dir_base() -> Path:
    """Where host runs' config directories go: ``~/.cache/agent-wrappers``.

    Not the system temp directory: Codex refuses to create its helper
    commands (``apply_patch`` on the shell's PATH) under one.
    """
    return Path.home() / ".cache" / "agent-wrappers"


def new_config_dir() -> tempfile.TemporaryDirectory:
    """A fresh, private (0700) config directory for one host launch.

    The caller removes it when the run ends; Python removes any left at exit.
    It never holds the token, which reaches the CLI only as a variable.
    """
    base = config_dir_base()
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=CONFIG_DIR_PREFIX, dir=base)


def host_env(
    variables: Mapping[str, str],
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The complete environment for one host launch.

    The allowlisted part of *base* (default ``os.environ``), then
    :data:`HOST_ENV_DEFAULTS`, then *variables*, which win. Returns a new
    dict; ``os.environ`` is never written.
    """
    source = os.environ if base is None else base
    env = {
        name: value for name, value in source.items()
        if name in HOST_ENV_NAMES or name.startswith(HOST_ENV_PREFIXES)
    }
    env.update(HOST_ENV_DEFAULTS)
    env.update(variables)
    return env
