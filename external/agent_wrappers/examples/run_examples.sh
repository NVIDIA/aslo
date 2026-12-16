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

# Usage:
#   bash run_examples.sh --claude-token-file ~/tokens/claude.token --codex-token-file ~/tokens/codex.token
#   bash run_examples.sh --claude-token-file ~/tokens/claude.token host_claude   # one example
#   bash run_examples.sh --fresh ... docker_claude   # rebuild the declared pins
#   PERMISSION_MODE=bypass bash run_examples.sh ...  # Claude examples in bypass mode
#   CODEX_MODEL=<model> bash run_examples.sh --codex-token-file ~/tokens/codex.token host_codex
#   PROVIDER_API_KEY=<key> bash run_examples.sh      # provider mode; see provider_block.py
#
# Models default to Opus 5.5 and GPT-6 Astra. CLAUDE_MODEL / CODEX_MODEL override
# them; in provider mode they must name entries in the provider's file.
#
# Docker examples share one CPU build and run its verified immutable image ID.
# --fresh forwards --pull --no-cache through the shared builder; pins remain
# unchanged. Host-only selections do not contact Docker, even with --fresh.
#
# Host examples need their CLI on PATH; Docker examples use the image's CLIs.
# Exporting a provider's key selects provider mode (provider_block.py says how
# the provider is chosen). Otherwise, or with --first-party, the examples run
# first-party: each example's backend then needs its token file,
# --claude-token-file or --codex-token-file, a file holding just the token
# (chmod 600). A missing one fails before anything runs; nothing is taken from
# the environment.
# PERMISSION_MODE defaults to auto; bypass launches Claude with
# --dangerously-skip-permissions.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PERMISSION_MODE="${PERMISSION_MODE:-auto}"
export CLAUDE_MODEL="${CLAUDE_MODEL:-claude-opus-5-5}"
export CODEX_MODEL="${CODEX_MODEL:-gpt-6-astra}"

FRESH_BUILD=false
NAMED_EXAMPLES=()
# Passed to every example; provider_block.py reads them.
AUTH_ARGS=()
CLAUDE_TOKEN_FILE=""
CODEX_TOKEN_FILE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --fresh) FRESH_BUILD=true ;;
        --first-party) AUTH_ARGS+=("$1") ;;
        --claude-token-file=*|--codex-token-file=*)
            set -- "${1%%=*}" "${1#*=}" "${@:2}"
            continue ;;
        --claude-token-file|--codex-token-file)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "$1 needs a path" >&2
                exit 1
            fi
            if [ "$1" = --claude-token-file ]; then CLAUDE_TOKEN_FILE="$2"; else CODEX_TOKEN_FILE="$2"; fi
            AUTH_ARGS+=("$1" "$2")
            shift ;;
        -*)
            echo "Unknown option: $1" >&2
            echo "Available options: --fresh, --first-party, --claude-token-file PATH, --codex-token-file PATH" >&2
            exit 1 ;;
        *) NAMED_EXAMPLES+=("$1") ;;
    esac
    shift
done

ALL_EXAMPLES=(host_claude host_codex docker_claude docker_codex)
if [ ${#NAMED_EXAMPLES[@]} -gt 0 ]; then
    EXAMPLES=("${NAMED_EXAMPLES[@]}")
else
    EXAMPLES=("${ALL_EXAMPLES[@]}")
fi

# Validate the complete selection before inspecting infrastructure.
NEED_DOCKER=false
for ex in "${EXAMPLES[@]}"; do
    case "$ex" in
        host_claude|host_codex) ;;
        docker_claude|docker_codex) NEED_DOCKER=true ;;
        *)
            echo "Unknown example: $ex" >&2
            echo "Available: ${ALL_EXAMPLES[*]}" >&2
            exit 1 ;;
    esac
done

DOCKER_OK=false
if [ "$NEED_DOCKER" = true ]; then
    if command -v docker &>/dev/null && docker info &>/dev/null; then
        DOCKER_OK=true
    fi
fi

RUNNABLE=()
SKIPPED=()
NEED_DOCKER=false
for ex in "${EXAMPLES[@]}"; do
    case "$ex" in
        host_*)
            backend="${ex#host_}"
            if command -v "$backend" &>/dev/null; then
                RUNNABLE+=("$ex")
            else
                SKIPPED+=("$ex (needs $backend CLI on PATH)")
            fi ;;
        docker_*)
            if [ "$DOCKER_OK" = true ]; then
                RUNNABLE+=("$ex")
                NEED_DOCKER=true
            else
                SKIPPED+=("$ex (needs Docker CLI and a running daemon)")
            fi ;;
    esac
done

if [ ${#RUNNABLE[@]} -eq 0 ]; then
    echo "No examples can run with current infrastructure."
    echo "Skipped: ${SKIPPED[*]}"
    exit 1
fi

# Decided before any image is built, so a missing token file or provider key
# fails fast.
CREDENTIALS="$(PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -c '
import sys
from provider_block import mode_banner
try:
    print(mode_banner())
except ValueError as exc:
    sys.exit(f"Provider selection: {exc}")
' ${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"})"
case "$CREDENTIALS" in
    first-party*)
        MISSING=""
        for ex in "${RUNNABLE[@]}"; do
            case "${ex#*_}" in
                claude) [ -n "$CLAUDE_TOKEN_FILE" ] || MISSING="${MISSING/ --claude-token-file/} --claude-token-file" ;;
                codex) [ -n "$CODEX_TOKEN_FILE" ] || MISSING="${MISSING/ --codex-token-file/} --codex-token-file" ;;
            esac
        done
        if [ -n "$MISSING" ]; then
            echo "First-party examples need${MISSING}: a file holding just the token, chmod 600" >&2
            echo "('claude setup-token' for Claude; a Codex access token from your ChatGPT" >&2
            echo "workspace settings for Codex). Or export a provider's key for provider mode." >&2
            exit 1
        fi
        NEEDED=""
        for ex in "${RUNNABLE[@]}"; do NEEDED="$NEEDED ${ex#*_}"; done
        PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -c '
import sys
from provider_block import token_file_problems
problems = token_file_problems(sorted(set(sys.argv[1].split())), sys.argv[2:])
for problem in problems:
    print(problem, file=sys.stderr)
sys.exit(1 if problems else 0)
' "$NEEDED" ${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"} || exit 1 ;;
    *)  # Provider mode: EXAMPLE_PROVIDER can name one whose key is not exported.
        PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -c '
import sys
from provider_block import provider_key_problem
problem = provider_key_problem()
if problem:
    sys.exit(problem)
' ${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"} || exit 1 ;;
esac

if [ "$NEED_DOCKER" = true ]; then
    BUILD_FLAGS=()
    if [ "$FRESH_BUILD" = true ]; then BUILD_FLAGS+=(--fresh); fi
    echo "── Preparing shared CPU image ──"
    BUILD_RECORD="$(bash "$SCRIPT_DIR/build_container.sh" ${BUILD_FLAGS[@]+"${BUILD_FLAGS[@]}"})"
    # The builder retains the full record; display only its path and image ID.
    AGENT_WRAPPERS_EXAMPLE_IMAGE="$(python3 -c '
import json, re, sys
try:
    records = json.load(sys.stdin)
    if not isinstance(records, list) or len(records) != 1:
        raise ValueError("expected one CPU build record")
    record = records[0]
    if record["status"] != "passed" or record["plan"]["kind"] != "cpu":
        raise ValueError("expected a verified CPU build")
    image_id = record["image_id"]
    if not isinstance(image_id, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
        raise ValueError("expected an immutable image ID")
except (ValueError, KeyError, TypeError) as exc:
    sys.exit(f"Invalid example build record: {exc}")
if record.get("record"):
    print("Build record: " + record["record"], file=sys.stderr)
print(image_id)
' <<< "$BUILD_RECORD")"
    export AGENT_WRAPPERS_EXAMPLE_IMAGE
    echo "Examples image: $AGENT_WRAPPERS_EXAMPLE_IMAGE"
elif [ "$FRESH_BUILD" = true ]; then
    echo "Note: --fresh ignored; no Docker examples are being run."
fi

case "$CREDENTIALS" in
    first-party*) echo "Credentials: $CREDENTIALS (validated by each example)" ;;
    *) echo "Credentials: $CREDENTIALS (provider mode)" ;;
esac
echo "Permission mode (Claude): $PERMISSION_MODE"
echo ""

PASSED=()
FAILED=()
for ex in "${RUNNABLE[@]}"; do
    echo "── Running: $ex ──"
    if python3 "$SCRIPT_DIR/${ex}.py" ${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"}; then
        PASSED+=("$ex")
    else
        FAILED+=("$ex")
    fi
    echo ""
done

echo "========================================"
echo "Results:"
if [ ${#PASSED[@]} -gt 0 ]; then echo "  Passed:  ${PASSED[*]}"; fi
if [ ${#FAILED[@]} -gt 0 ]; then echo "  Failed:  ${FAILED[*]}"; fi
if [ ${#SKIPPED[@]} -gt 0 ]; then echo "  Skipped: ${SKIPPED[*]}"; fi
echo "========================================"

if [ ${#FAILED[@]} -gt 0 ]; then exit 1; fi
# An explicitly requested example must run to report successful completion.
if [ ${#NAMED_EXAMPLES[@]} -gt 0 ] && [ ${#SKIPPED[@]} -gt 0 ]; then exit 1; fi
