#!/usr/bin/env bash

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

# install-agent-apparmor.sh
#
# Installs a single AppArmor profile ("agent-bwrap") that permits unprivileged
# user-namespace creation for the Codex CLI's bundled bubblewrap (bwrap)
# sandbox, in BOTH deployment contexts:
#
#   * HOST:      auto-applies whenever codex's vendored bwrap execs, so a plain
#                `codex sandbox ...` / `codex exec --sandbox read-only` works.
#   * CONTAINER: reference it explicitly at launch:
#                  docker run --security-opt apparmor=agent-bwrap \
#                             --security-opt seccomp=unconfined ...
#
# WHY: On Ubuntu 24.04+ / kernel 6.x the host enforces
#   kernel.apparmor_restrict_unprivileged_userns = 1
# which blocks unprivileged user-namespace creation. bwrap then fails with
#   "bwrap: No permissions to create a new namespace ..."   (in containers)
#   "bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted" (on host)
# and the agent silently sees none of its input files (e.g. the constraint
# auditor fabricates a verdict).
#
# This profile is the TARGETED alternative to the blunt global workaround
#   sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
# which disables the protection host-wide AND does not survive a reboot. Here
# the global restriction stays enforced; only codex's bwrap (host) or opted-in
# containers gain userns. The profile lives in /etc/apparmor.d, so
# apparmor.service reloads it on every boot.
#
# IMPORTANT (containers only): the AppArmor profile alone is NOT sufficient
# inside Docker. Docker's default seccomp profile also blocks the userns
# syscalls, so agent containers must ALSO be launched with:
#   --security-opt seccomp=unconfined
# (or a custom seccomp profile allowing clone/clone3/unshare namespace flags).
# The host has no seccomp layer, so no seccomp change is needed there.
#
# Usage:
#   sudo ./install-agent-apparmor.sh          # install / reload
#   sudo ./install-agent-apparmor.sh --remove # uninstall
#
set -euo pipefail

PROFILE_NAME="agent-bwrap"
PROFILE_PATH="/etc/apparmor.d/${PROFILE_NAME}"
LEGACY_NAME="agent-container"
LEGACY_PATH="/etc/apparmor.d/${LEGACY_NAME}"

log() { printf '%s\n' "$*"; }
err() { printf 'Error: %s\n' "$*" >&2; }

if [[ ${EUID} -ne 0 ]]; then
    err "must run as root (try: sudo $0)"
    exit 1
fi

if ! command -v apparmor_parser >/dev/null 2>&1; then
    err "apparmor_parser not found. Install AppArmor first (e.g. apt-get install apparmor)."
    exit 1
fi

# -- remove the superseded agent-container profile, if present -------------
remove_legacy() {
    if [[ -f "${LEGACY_PATH}" ]]; then
        apparmor_parser -R "${LEGACY_PATH}" 2>/dev/null || true
        rm -f "${LEGACY_PATH}"
        log "Removed superseded ${LEGACY_NAME} profile."
    fi
}

# -- uninstall ------------------------------------------------------------
if [[ "${1:-}" == "--remove" ]]; then
    remove_legacy
    if [[ -f "${PROFILE_PATH}" ]]; then
        apparmor_parser -R "${PROFILE_PATH}" 2>/dev/null || true
        rm -f "${PROFILE_PATH}"
        log "Removed ${PROFILE_NAME} profile."
    else
        log "${PROFILE_NAME} profile not installed; nothing to do."
    fi
    exit 0
fi

# -- install --------------------------------------------------------------
remove_legacy

log "Writing AppArmor profile -> ${PROFILE_PATH}"
cat > "${PROFILE_PATH}" <<'EOF'
abi <abi/4.0>,
include <tunables/global>

# agent-bwrap: grants unprivileged user-namespace creation to the Codex CLI's
# bundled bubblewrap helper.
#
# The attachment path (the glob after the profile name) makes this AUTO-APPLY
# on the host whenever codex's vendored bwrap execs -- so `codex sandbox` and
# `codex exec --sandbox read-only` work directly on the host.
#
# The SAME profile can be applied to a container via
#   docker run --security-opt apparmor=agent-bwrap ...
# in which case it confines the whole container (attachment path is ignored).
# Containers additionally require --security-opt seccomp=unconfined.
#
# flags=(unconfined) keeps behaviour otherwise unrestricted (matching the
# practical permissiveness these trusted build agents already run with); the
# explicit `userns` rule is what satisfies
# kernel.apparmor_restrict_unprivileged_userns=1.
profile agent-bwrap /**/codex-resources/bwrap flags=(unconfined) {
  userns,
}
EOF

log "Loading profile"
apparmor_parser -r -W "${PROFILE_PATH}"

if aa-status 2>/dev/null | grep -qw "${PROFILE_NAME}"; then
    log "Success: '${PROFILE_NAME}' AppArmor profile is loaded and persists across reboots."
else
    err "profile written and parsed but not visible in aa-status; check 'aa-status'."
    exit 1
fi

cat <<EOF

Done.
  * Host:      'codex sandbox' / 'codex exec --sandbox read-only' now work directly.
  * Container: launch with BOTH options:

      docker run \\
        --security-opt apparmor=${PROFILE_NAME} \\
        --security-opt seccomp=unconfined \\
        ...

(The global kernel.apparmor_restrict_unprivileged_userns setting is left
unchanged; only codex's bwrap / opted-in containers gain user-namespace access.)
EOF
