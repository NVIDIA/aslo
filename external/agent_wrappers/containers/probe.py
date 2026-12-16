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

"""No-network runtime inventory. Run with the image's venv Python."""
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys


def output(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def main():
    tools = ("bash", "sh", "sudo", "useradd", "groupadd", "usermod", "chown",
             "find", "stat", "timeout", "ps", "mount", "git", "curl", "rg", "python3")
    found = {name: shutil.which(name) for name in tools}
    if not all(found.values()):
        raise RuntimeError(f"Missing runtime tools: {found}")
    result = {
        "claude": output("claude", "--version"),
        "codex": output("codex", "--version"),
        "node": output("node", "--version"),
        "npm": output("npm", "--version"),
        "python": platform.python_version(),
        "mcp": importlib.metadata.version("mcp"),
        "ripgrep": output("rg", "--version"),
        "tools": found,
    }
    # Importing the package tests more than merely finding its metadata.
    import mcp.server.fastmcp  # noqa: F401
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        result.update(cuda=output("nvcc", "--version"),
                      nsight_systems=output("nsys", "--version"),
                      nsight_compute=output("ncu", "--version"))
        result["nvidia_packages"] = output(
            "dpkg-query", "-W", "-f=${Package}=${Version}\\n", "nsight-*")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
