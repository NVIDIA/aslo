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

# enable-gpu-profiling.sh
#
# Example host setup for agent containers that start without --privileged
# (the default; "privileged": true in the container config adds it): lets
# Nsight Compute (ncu) read GPU performance counters there.
#
# WHY: the NVIDIA driver gives GPU performance counters only to processes
# with CAP_SYS_ADMIN, unless its kernel module is loaded with
#   NVreg_RestrictProfilingToAdminUsers=0
# Root in a --privileged container has that capability. Root in an
# unprivileged one does not, so ncu fails there with ERR_NVGPUCTRPERM.
#
# This script writes that option to /etc/modprobe.d, where the driver reads it
# each time it loads. A driver that is already loaded keeps its setting until
# it is reloaded (no process may be using the GPU) or the host reboots; if the
# initramfs loads the driver, rebuild it first (update-initramfs -u -k all).
#
# CPU performance counters (perf) need nothing from this script: an
# unprivileged container gets CAP_PERFMON (the README says what that needs
# from the host).
#
# Usage:
#   sudo ./enable-gpu-profiling.sh            # install
#   sudo ./enable-gpu-profiling.sh --remove   # uninstall
#   ./enable-gpu-profiling.sh --status        # the loaded driver's setting
#
set -euo pipefail

CONF_PATH="/etc/modprobe.d/nvidia-agent-profiling.conf"
PARAMS_PATH="/proc/driver/nvidia/params"

log() { printf '%s\n' "$*"; }
err() { printf 'Error: %s\n' "$*" >&2; }

# The loaded driver reports the option as RmProfilingAdminOnly (1 = admin only).
status() {
    local value
    if [[ ! -r "${PARAMS_PATH}" ]]; then
        log "Loaded driver: none (${PARAMS_PATH} not found)."
        return
    fi
    value="$(awk '$1 == "RmProfilingAdminOnly:" {print $2}' "${PARAMS_PATH}")"
    case "${value}" in
        0) log "Loaded driver: GPU profiling is open to all users (RmProfilingAdminOnly: 0)." ;;
        1) log "Loaded driver: GPU profiling is restricted to admin users (RmProfilingAdminOnly: 1)." ;;
        *) log "Loaded driver: RmProfilingAdminOnly not reported in ${PARAMS_PATH}." ;;
    esac
}

next_step() {
    log "Reload the NVIDIA driver or reboot for the loaded driver to match"
    log "(if the initramfs loads the driver, run update-initramfs -u -k all first)."
}

case "${1:-}" in
    --status)
        if [[ -f "${CONF_PATH}" ]]; then
            log "Installed: ${CONF_PATH}"
        else
            log "Not installed: ${CONF_PATH}"
        fi
        status
        exit 0
        ;;
    ""|--remove) ;;
    *)
        err "unknown option: $1 (expected --remove or --status)"
        exit 2
        ;;
esac

if [[ ${EUID} -ne 0 ]]; then
    err "must run as root (try: sudo $0${*:+ $*})"
    exit 1
fi

if [[ "${1:-}" == "--remove" ]]; then
    if [[ -f "${CONF_PATH}" ]]; then
        rm -f "${CONF_PATH}"
        log "Removed ${CONF_PATH}."
        status
        next_step
    else
        log "${CONF_PATH} not installed; nothing to do."
    fi
    exit 0
fi

log "Writing ${CONF_PATH}"
cat > "${CONF_PATH}" <<'EOF'
# Written by agent_wrappers' scripts/enable-gpu-profiling.sh.
# Lets processes without CAP_SYS_ADMIN (agent containers started without
# --privileged) read GPU performance counters, which Nsight Compute needs.
options nvidia NVreg_RestrictProfilingToAdminUsers=0
EOF
chmod 0644 "${CONF_PATH}"

status
next_step
