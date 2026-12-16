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

"""Example MCP server used by the runnable example scripts.

Provides an ``add_numbers`` tool that returns a deterministic result,
allowing the example scripts to verify the full MCP round-trip.

Copy this file and add your own tools to create a custom MCP server.
The agent config references it via the ``mcp_server`` key::

    "mcp_server": "/path/to/my_server.py"

Requires ``mcp[cli]`` (``pip install "mcp[cli]"``).
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("example-tools")


@mcp.tool()
def add_numbers(a: int, b: int) -> str:
    """Add two numbers and return the result as a string."""
    return str(a + b)


if __name__ == "__main__":
    mcp.run(transport="stdio")
