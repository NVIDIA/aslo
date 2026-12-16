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

# Generic post-processing agent image (aslo_post_processing).
#
# A self-contained image with the agent CLIs (Claude Code + Codex) and the
# tools they need, usable by any aslo post-processing tool. The post-processing
# agent only reads/writes text files in the mounted /workspace bundle, so this
# image deliberately has NO task source tree, NO build steps, and NO GPU
# dependency. The CUDA base is used only to match the project's GPU agent
# images: the same digest-pinned ACAR 26.2 CUDA 13.3 / Ubuntu 24.04 base as
# tasks/fft_gpu/docker/dockerfile_agent_container; keep them in sync.
#
# Build: ./build_image.sh  (tags this as aslo_post_processing)

FROM nvcr.io/nvidia/cuda:13.3.0-devel-ubuntu24.04@sha256:ef2203909e80b8b976cfc672f7e2ae2b00bc0e25c404ee86d89e10a3802f1c52

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    curl \
    git \
    ripgrep \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04 marks the system Python as externally managed (PEP 668).
# Pins match external/agent_wrappers/containers/versions.json.
RUN pip3 install --break-system-packages "mcp[cli]==1.30.0"

# Install Node, then Claude Code + Codex for in-container agent execution,
# with auto-updates off so the pinned versions stay put. The Node tarball is
# checksummed (values from nodejs.org/dist/v22.23.2/SHASUMS256.txt) so a
# tampered or re-published download fails the build.
# Pins match external/agent_wrappers/containers/versions.json.
ENV DISABLE_AUTOUPDATER=1 \
    DISABLE_UPDATES=1
RUN case "$(dpkg --print-architecture)" in \
        arm64) NODE_TARBALL=node-v22.23.2-linux-arm64.tar.gz \
               NODE_SHA256=013b59cfd2819703a6f4a14ab891fc46fc2a4e3f5bcd92de3fb4929b43e35b30 ;; \
        amd64) NODE_TARBALL=node-v22.23.2-linux-x64.tar.gz \
               NODE_SHA256=b294a556e639d64338823920e5866c21c02741742d2e1529ee1a225c1ec9252a ;; \
        *) echo "Unsupported architecture: $(dpkg --print-architecture)" >&2; exit 1 ;; \
    esac \
    && curl -fsSL -o /tmp/node.tar.gz "https://nodejs.org/dist/v22.23.2/$NODE_TARBALL" \
    && echo "$NODE_SHA256  /tmp/node.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/node.tar.gz -C /usr/local --strip-components=1 --no-same-owner \
    && rm /tmp/node.tar.gz \
    && npm install -g @anthropic-ai/claude-code@2.1.322 @openai/codex@0.167.0
