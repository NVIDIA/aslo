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

"""Resolve the already-built CPU image for the Docker examples (stdlib only)."""

import os
import re
import subprocess


_IMAGE_ID = re.compile(r"sha256:[a-f0-9]{64}")


def resolve_image() -> str:
    """Use the runner's build ID, or inspect the shared tag for direct usage.

    Direct scripts never build or pull. Resolve the tag before container creation
    so a later retag cannot change the image selected by this invocation.
    """
    supplied = os.environ.get("AGENT_WRAPPERS_EXAMPLE_IMAGE")
    if supplied is not None:
        if not _IMAGE_ID.fullmatch(supplied):
            raise ValueError("AGENT_WRAPPERS_EXAMPLE_IMAGE must be an immutable sha256 image ID")
        return supplied

    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", "agent_wrappers_cpu:latest"],
            text=True, capture_output=True, check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "Cannot inspect agent_wrappers_cpu:latest. Run bash examples/build_container.sh "
            "first and ensure Docker is available."
        ) from exc
    image_id = result.stdout.strip()
    if not _IMAGE_ID.fullmatch(image_id):
        raise RuntimeError("Docker returned an invalid immutable CPU image ID")
    return image_id
