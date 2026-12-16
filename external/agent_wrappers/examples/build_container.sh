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

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Usage: bash build_container.sh [--fresh]
# Build the shared CPU image containing both pinned CLIs. --fresh pulls the
# declared bases and disables the layer cache; it does not upgrade the pins.
# Successful stdout is the shared builder's JSON record. Logs and retained
# evidence paths are written to stderr. No pytest or test runner is involved.
for arg in "$@"; do
    case "$arg" in
        --fresh) ;;
        *)
            echo "Unknown option: $arg" >&2
            echo "Usage: bash build_container.sh [--fresh]" >&2
            exit 1 ;;
    esac
done

exec bash "$SCRIPT_DIR/../containers/build.sh" cpu "$@"
