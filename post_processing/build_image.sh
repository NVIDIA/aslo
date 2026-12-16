#!/bin/bash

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

# Build the generic post-processing agent image (aslo_post_processing).
#
# Building this image installs the agent CLIs (Claude Code + Codex) from npm.
# The image is used by aslo post-processing tools that drive an LLM agent --
# currently the Phase 2 step of extract_evolutions.py. It needs no SDK source
# or GPU, so the build context is just this directory.
#
# Usage: ./build_image.sh

set -e

IMAGE_NAME="aslo_post_processing"
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

echo "Building $IMAGE_NAME from $SCRIPT_DIR/Dockerfile"
docker build -t "$IMAGE_NAME" -f "$SCRIPT_DIR/Dockerfile" "$SCRIPT_DIR"

echo
echo "Image built: $IMAGE_NAME"
echo "Used by: extract_evolutions.py Phase 2 (default --image)."
