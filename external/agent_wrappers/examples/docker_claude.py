#!/usr/bin/env python3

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

"""Docker Claude example with MCP.

Runs a Claude agent inside a Docker container that calls an MCP tool
and verifies the result.  Demonstrates the container lifecycle with
proper cleanup in a ``try``/``finally`` block.

Build the shared CPU image first (contains both pinned CLIs)::

    bash examples/build_container.sh

The runner passes AGENT_WRAPPERS_EXAMPLE_IMAGE as the verified image ID.
Direct invocation resolves the shared CPU tag to an immutable ID; set
that variable to a retained build record's image_id to reuse an exact image.

Prerequisites:
    pip install -e .
    --claude-token-file PATH # a file holding a `claude setup-token` token; it is
                             # passed into the container by name at each launch.
                             # Or export your provider's key for provider mode.
    docker                   # Docker daemon must be running
"""

import os
import sys
from pathlib import Path

from agent_wrappers import create_agent, create_container, remove_container
from container_image import resolve_image
from provider_block import auth_kwargs, mode_banner

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "output" / "docker_claude"
WORKSPACE_DIR = SCRIPT_DIR / "output" / "docker_claude_workspace"

LABEL = "docker_claude"
PERMISSION_MODE = os.environ.get("PERMISSION_MODE", "auto")

config = {
    "config_version": 1,
    "model": {
        "backend": "claude",
        "name": os.environ.get("CLAUDE_MODEL", "claude-opus-5-5"),
        "effort": "low",
        "access_level": "full",
        "permission_mode": PERMISSION_MODE,
        **auth_kwargs("claude"),
    },
    "label": LABEL,
    "container": {
        "image": resolve_image(),
        "gpu": False,
        "memory": "4g",
        "pids_limit": 4096,
        "workdir": "/workspace",
        "mounts": [
            {"host": str(WORKSPACE_DIR), "container": "/workspace", "mode": "rw"},
        ],
    },
    "log_dir": str(OUTPUT_DIR),
    # Generous for a two-turn tool call, because a gateway adds a round trip on
    # every request and 60s left provider mode timing out on the slower routes.
    "timeout": 120,
    "system_prompt": "Answer concisely. When asked to call a tool, call it and report only the result.",
    "mcp_server": str(SCRIPT_DIR / "example_mcp_server.py"),
}

print(f"[{LABEL}] Claude in Docker with MCP ({config['model']['name']}, 120s timeout, "
      f"permission_mode={PERMISSION_MODE})")
print(f"[{LABEL}] Serving from: {mode_banner()}")
print(f"[{LABEL}] Image: {config['container']['image']}")
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ctr = None
try:
    ctr = create_container(config)
    print(f"[{LABEL}] Container: {ctr.name}")

    agent = create_agent(config, container=ctr)
    agent.send_message(
        "Call the add_numbers tool with a=17 and b=25. "
        "Report ONLY the exact result returned by the tool, nothing else."
    )
    agent.wait()

    print(f"[{LABEL}] Result:    {agent.result}")
    print(f"[{LABEL}] Exit code: {agent.returncode}")
    print(f"[{LABEL}] Cost:      ${agent.cost_usd}")
    print(f"[{LABEL}] Timed out: {agent.timed_out}")

    ok = True
    if agent.returncode != 0:
        print(f"[{LABEL}] FAIL: non-zero exit code. stderr: {agent.stderr}")
        ok = False
    if agent.timed_out:
        print(f"[{LABEL}] FAIL: agent timed out")
        ok = False
    if not agent.result or "42" not in agent.result:
        print(f"[{LABEL}] FAIL: expected '42' in result, got: {agent.result}")
        ok = False

    if ok:
        print(f"[{LABEL}] PASS")
    else:
        sys.exit(1)
finally:
    if ctr:
        remove_container(ctr.name)
        print(f"[{LABEL}] Container {ctr.name} removed.")
