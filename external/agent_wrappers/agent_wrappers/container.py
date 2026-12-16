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

"""Generic container types and shared provisioning for agent_wrappers.

Backend-agnostic dataclass representing a running container, plus shared
helpers for creating containers and provisioning non-root agent users.
Backend-specific logic (setting the credential variable, agent launch) lives in the
backend module (e.g., claude_cli.py, codex_cli.py).
"""

import json
import os
import posixpath
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Optional

from agent_wrappers.auth import AMBIENT_GUARD_ENV_BY_BACKEND
from agent_wrappers.backend_specs import resolved_image
from agent_wrappers.providers import resolve_provider


AGENT_BWRAP_PROFILE = "agent-bwrap"
"""Name of the AppArmor profile that grants unprivileged user-namespace
creation to the Codex CLI's bundled bubblewrap sandbox.  Installed
out-of-band via ``scripts/install-agent-apparmor.sh``."""


# Anything ending in one of these is a credential, and env_vars is the one
# channel that puts NAME=VALUE on the docker argv. Kept as a suffix match
# rather than a fixed list so a provider variable nobody anticipated is still
# caught.
_CREDENTIAL_KEY_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_KEY")

# Variables that are not secrets themselves but redirect or replace the
# configured credential, such as ANTHROPIC_BASE_URL, which would send the
# token to another host. OPENAI_BASE_URL is Codex's counterpart for its
# built-in provider.
_CREDENTIAL_ROUTE_NAMES = frozenset(
    {name for names in AMBIENT_GUARD_ENV_BY_BACKEND.values() for name in names}
    | {"OPENAI_BASE_URL"}
)

# Paths where a CLI keeps its login and state inside the container. A mount
# covering one would hand the container whatever login the host keeps there,
# and let the CLI write its session state onto the host.
_CREDENTIAL_PATH_NAMES = frozenset({".claude", ".claude.json", ".codex", "anthropic"})


def remove_container(name: str, timeout: int = 30) -> None:
    """Remove a Docker container by name."""
    subprocess.run(
        ["docker", "rm", "-f", name],
        capture_output=True,
        timeout=timeout,
    )


def _provider_key_env(config: dict) -> str:
    """The env var holding the key for this config's provider, or ``""``.

    Resolves rather than reading a config field, so a container built from a
    config that names a provider rejects the same variable the agent will
    later read. ``""`` is the first-party path.
    """
    provider, _route, _entry = resolve_provider(config)
    return provider.get("api_key_env", "") if provider else ""


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# For ``docker inspect``: the names in a container's Config.Env as a JSON
# list. Each value is dropped inside Docker, so none is ever read here.
_ENV_NAMES_TEMPLATE = (
    '[{{range $i, $e := .Config.Env}}{{if $i}},{{end}}'
    '{{json (index (split $e "=") 0)}}{{end}}]'
)


def exec_env(
    values: Mapping[str, str],
    base: Optional[Mapping[str, str]] = None,
) -> tuple[list[str], dict[str, str]]:
    """Pass *values* to one ``docker exec`` by name only.

    Returns the ``-e NAME`` flags for the exec argv and the environment to pass
    as ``subprocess``'s ``env=`` for that one call. Docker copies each value
    from the calling process's environment, so it is never on the argv, never
    in ``docker inspect`` (an exec is not part of ``Config.Env``), and only the
    exec'd process tree has it, not the container's PID 1.

    The environment is a new dict built from *base* (default ``os.environ``);
    ``os.environ`` itself is never written. Writing it would leak the value
    into every later child of this process, and concurrent agents with
    different values would overwrite each other.
    """
    bad = sorted(name for name in values if not _ENV_NAME.fullmatch(name))
    if bad:
        raise ValueError(f"invalid environment variable names: {', '.join(bad)}")
    flags: list[str] = []
    for name in values:
        flags.extend(["-e", name])
    env = dict(os.environ if base is None else base)
    env.update(values)
    return flags, env


def is_credential_env_name(name: str, api_key_env: Optional[str] = None) -> bool:
    """Whether *name* is credential-shaped, routes a credential, or is *api_key_env*."""
    return (
        name.upper().endswith(_CREDENTIAL_KEY_SUFFIXES)
        or name in _CREDENTIAL_ROUTE_NAMES
        or name == api_key_env
    )


def container_env_names(container_name: str, timeout: int = 30) -> tuple[str, ...]:
    """Names of the variables in a container's own environment, sorted.

    That is the image's ``ENV`` plus what ``docker run -e`` set: what a process
    started by a plain ``docker exec`` sees. A value passed to one exec
    (:func:`exec_env`) is not part of it, so a credential never is.

    Raises:
        RuntimeError: If Docker does not answer with a list of names. Going on
            without them would start MCP servers in a different environment
            than the task expects, without a sign of it.
    """
    result = subprocess.run(
        ["docker", "inspect", "--format", _ENV_NAMES_TEMPLATE, container_name],
        capture_output=True, text=True, timeout=timeout,
    )
    try:
        names = json.loads(result.stdout) if result.returncode == 0 else None
    except (TypeError, ValueError):
        names = None
    if not isinstance(names, list):
        raise RuntimeError(
            f"docker inspect did not list the environment of container "
            f"{container_name!r}: {(result.stderr or result.stdout or '').strip()[:300]}"
        )
    return tuple(sorted({
        name for name in names
        if isinstance(name, str) and _ENV_NAME.fullmatch(name)
    }))


def reject_credential_env_vars(
    env_vars: Optional[dict[str, str]],
    api_key_env: Optional[str] = None,
) -> None:
    """Reject credential-shaped and credential-routing names in *env_vars*.

    ``env_vars`` renders ``NAME=VALUE`` onto the docker argv for a container,
    and for Codex, on host and in a container, the same dict is flattened into
    ``mcp_servers.tools.env.NAME=VALUE`` config overrides on the CLI's argv. A
    secret passed here would be captured verbatim by anything logging the
    launch. The library forwards credentials by name at each launch instead
    (:func:`exec_env`).

    The ambient-guard variables are rejected too, credential-shaped or not:
    ``ANTHROPIC_BASE_URL`` would send a first-party token to another host, and
    ``CLAUDE_CODE_USE_BEDROCK`` would replace it.

    Args:
        env_vars: The caller-supplied environment mapping.
        api_key_env: The resolved provider key name, rejected even if it does
            not look credential-shaped.
    """
    if not env_vars:
        return
    bad = sorted(
        name for name in env_vars if is_credential_env_name(name, api_key_env)
    )
    if bad:
        raise ValueError(
            f"Credential-shaped names in env_vars: {', '.join(bad)}. env_vars "
            f"puts NAME=VALUE on a command line, so the value would be recorded "
            f"verbatim, and the library sets credentials and their routes "
            f"itself. Set model.token_file or model.provider instead."
        )


def reject_credential_covering_mounts(mounts: list[dict]) -> None:
    """Reject mounts that would sit on top of a CLI's login and state.

    A mount at the agent's home, or at a CLI config directory under it, gives
    the container whatever login the host keeps in the mounted directory,
    which could outrank the configured token, and has the CLI write its session
    state onto the *host*, where every other container sharing that mount can
    read it.
    """
    for mount in mounts:
        raw = (mount.get("container") or "").strip()
        if not raw:
            continue
        parts = PurePosixPath(posixpath.normpath(raw)).parts
        covers_home = (
            parts == ("/",)
            or parts == ("/", "root")
            or (parts[:2] == ("/", "home") and len(parts) <= 3)
        )
        covers_config = parts[-1:] == (".config",) and (
            parts[:-1] == ("/", "root")
            or (parts[:2] == ("/", "home") and len(parts) == 4)
        )
        if covers_home or covers_config or _CREDENTIAL_PATH_NAMES.intersection(parts):
            raise ValueError(
                f"mount container path {raw!r} covers the agent home or a "
                f"CLI config directory, which would share a login and session "
                f"state with the host; mount a subdirectory instead"
            )


def exec_or_raise(
    args: list[str],
    *,
    what: str,
    stdin_text: Optional[str] = None,
    timeout: int = 30,
) -> None:
    """Run a docker command, raising with stderr when it fails."""
    result = subprocess.run(
        args, input=stdin_text, text=True, capture_output=True, timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{what} failed: {result.stderr.strip()}")


def agent_bwrap_profile_available() -> bool:
    """True if the agent-bwrap AppArmor profile is installed on the host.

    Checks for the profile file (world-readable).  The orchestrator runs
    non-root and cannot read ``/sys/kernel/security/apparmor/profiles``, so
    file presence is the signal.  The install script writes AND loads the
    profile, and ``apparmor.service`` reloads ``/etc/apparmor.d/*`` on boot,
    so presence normally implies loaded.
    """
    return Path(f"/etc/apparmor.d/{AGENT_BWRAP_PROFILE}").exists()


@dataclass
class ContainerInfo:
    """Result of container creation -- holds runtime values needed by agents.

    This is a pure data type with no Docker commands or backend-specific
    logic. Container lifecycle operations (remove, exec, write_file) are
    module-level functions in the backend that created the container.
    """

    name: str
    """Docker container name."""

    workdir: str
    """Container-side process working directory (used for ``docker exec -w``)."""

    host_workdir: str
    """Host-side path of the workdir mount (for writing files that appear
    inside the container via bind mount)."""

    env_vars: dict[str, str] = field(default_factory=dict)
    """Environment variables that were set on the container at creation time.
    Backends that don't automatically inherit env in MCP server subprocesses
    (e.g. Codex) use this to propagate env into MCP server config."""

    exec_user: Optional[str] = None
    """UID for running the agent process (e.g. ``"1234"``).  Populated by
    :func:`start_container`.  ``None`` only when no container is used."""

    exec_home: Optional[str] = None
    """Home directory for the agent user inside the container.  Populated by
    :func:`start_container`.  Where the CLI keeps its state."""

    apparmor_profile: Optional[str] = None
    """Name of the AppArmor profile the container was launched under, or
    ``None`` if none was applied.  Set to :data:`AGENT_BWRAP_PROFILE` when
    :func:`start_container` is called with ``apply_bwrap_profile=True`` and
    the profile is installed on the host.  Backends use this to tell whether
    the bwrap userns sandbox will work inside the container."""

    env_names: tuple[str, ...] = ()
    """Names of every variable in the container's own environment: the
    image's ``ENV`` plus what creation set.  Populated for a Codex container
    only (:func:`container_env_names`): Codex starts an MCP server without
    them, so its backend names them in the server's config for Codex to pass
    on."""

    def host_path(self, container_path: str) -> Optional[str]:
        """Resolve a container path to its host-side equivalent via the
        workdir mount.  Returns ``None`` if the path is not under workdir."""
        if container_path == self.workdir:
            return self.host_workdir
        prefix = self.workdir.rstrip("/") + "/"
        if container_path.startswith(prefix):
            relative = container_path[len(prefix):]
            return f"{self.host_workdir.rstrip('/')}/{relative}"
        return None


# ---------------------------------------------------------------------------
# Shared container provisioning
# ---------------------------------------------------------------------------

def get_agent_uid_gid() -> tuple[int, int, str]:
    """Return (uid, gid, username) for the container agent process.

    Uses the host user's identity so bind-mount permissions work
    transparently.  Falls back to uid/gid 1000 if the host is root
    (some agent CLIs reject uid 0).
    """
    import pwd
    host_uid = os.getuid()
    host_gid = os.getgid()
    if host_uid == 0:
        return 1000, 1000, "agent"
    username = pwd.getpwuid(host_uid).pw_name
    return host_uid, host_gid, username


def provision_agent_user(
    container_name: str, uid: int, gid: int, username: str,
    timeout: int = 30,
) -> str:
    """Provision a non-root user inside the container and return its home path.

    Runs a single idempotent POSIX sh script as root that:
      - Creates the user/group via useradd if the uid doesn't exist
      - Parses the existing home if it does
      - Grants the uid passwordless sudo (if sudo is installed)

    The sudoers rule names the uid (``#<uid>``), not *username*: when the image
    already has an account at that uid (e.g. Ubuntu 24.04's ``ubuntu`` at
    1000), that account is reused under its own name, and a rule for
    *username* would not match it. The rule file is named after the uid too,
    because sudo skips ``/etc/sudoers.d`` files whose names contain a ``.``.

    Args:
        timeout: Seconds to allow the provisioning ``docker exec`` before
            raising :class:`subprocess.TimeoutExpired`.  Under heavy
            concurrent container creation the exec can be slow, so callers
            on busy hosts may need to raise this.
    """
    script = f"""
set -e
if getent passwd {uid} >/dev/null 2>&1; then
    HOME_DIR=$(getent passwd {uid} | cut -d: -f6)
else
    if ! getent group {gid} >/dev/null 2>&1; then
        groupadd -g {gid} {username}
    fi
    useradd -m -u {uid} -g {gid} -s /bin/sh {username}
    HOME_DIR=$(getent passwd {uid} | cut -d: -f6)
fi
if command -v sudo >/dev/null 2>&1 && [ -d /etc/sudoers.d ]; then
    echo '#{uid} ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/agent-{uid}
    chmod 0440 /etc/sudoers.d/agent-{uid}
fi
echo "$HOME_DIR"
"""
    result = subprocess.run(
        ["docker", "exec", container_name, "sh", "-c", script],
        capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to provision agent user in {container_name}: "
            f"{result.stderr.strip()}"
        )
    return result.stdout.strip().split("\n")[-1]


def _host_workdir_for(mounts: list[dict], workdir: str) -> str:
    """The host path of the first mount whose container path is *workdir*."""
    host_workdir = next(
        (mount["host"] for mount in mounts
         if mount.get("container", "").rstrip("/") == workdir.rstrip("/")),
        None,
    )
    if host_workdir is None:
        raise ValueError(
            f"workdir {workdir!r} does not match any mount's container path. "
            f"Mounts: {[m.get('container') for m in mounts]}"
        )
    return host_workdir


def start_container(
    config: dict,
    name: Optional[str] = None,
    env_vars: Optional[dict[str, str]] = None,
    default_image: str = "agent-worker",
    apply_bwrap_profile: bool = False,
) -> ContainerInfo:
    """Create a Docker container and provision a non-root agent user.

    Extracts ``config["container"]`` settings (mounts, workdir, image, gpu,
    memory, pids_limit, privileged), starts the container, provisions a
    non-root user matching the host UID/GID, and returns a populated
    :class:`ContainerInfo`.

    ``container.privileged`` (default False) selects the container's security
    flags:

    - False: ``--cap-add PERFMON``, so perf can read CPU performance counters
      (Docker's seccomp profile blocks ``perf_event_open`` without that
      capability).
    - True: ``--privileged`` in its place.

    With *apply_bwrap_profile* and the profile installed, either setting adds
    ``--security-opt apparmor=agent-bwrap``, and False also adds
    ``--security-opt seccomp=unconfined``: the bwrap sandbox needs both, and
    ``--privileged`` already implies the second.

    Args:
        config: Full agent config dict containing a ``"container"`` key.
        name: Docker container name (auto-generated if omitted).
        env_vars: Environment variables to set on the container.
        default_image: Fallback image name when ``config["container"]["image"]``
            is not specified.
        apply_bwrap_profile: When True and the :data:`AGENT_BWRAP_PROFILE`
            profile is installed on the host, launch the container under it
            (``--security-opt apparmor=agent-bwrap``) so the Codex bwrap
            sandbox can create user namespaces.  Only Codex needs this; the
            Claude backend does not use bwrap.

    Returns:
        A :class:`ContainerInfo` with ``exec_user`` and ``exec_home``
        populated from the provisioned user.
    """
    from uuid import uuid4

    container_cfg = config.get("container", {})
    mounts = container_cfg.get("mounts", [])
    workdir = container_cfg.get("workdir", "/workspace")
    image = resolved_image(config, fallback=default_image)
    use_gpu = container_cfg.get("gpu", False)
    memory_limit = container_cfg.get("memory", "16g")
    pids_limit = container_cfg.get("pids_limit", 4096)
    provision_timeout = container_cfg.get("provision_timeout", 30)
    privileged = container_cfg.get("privileged", False)
    if not isinstance(privileged, bool):
        raise ValueError(
            f"container.privileged must be true or false, got {privileged!r}"
        )

    container_name = name or f"agent_{uuid4().hex[:8]}"

    host_workdir = _host_workdir_for(mounts, workdir)

    for mount in mounts:
        host_path = mount.get("host", "")
        if not Path(host_path).exists():
            raise ValueError(f"Mount host path does not exist: {host_path}")

    reject_credential_covering_mounts(mounts)

    gpu_flags: list[str] = []
    if use_gpu:
        gpu_flags = [
            "--runtime=nvidia", "--gpus", "all",
            "-e", "NVIDIA_VISIBLE_DEVICES=all",
        ]

    reject_credential_env_vars(env_vars, _provider_key_env(config))

    env_flags: list[str] = []
    if env_vars:
        for key, value in env_vars.items():
            env_flags.extend(["-e", f"{key}={value}"])

    mount_flags: list[str] = []
    for mount in mounts:
        h = mount["host"]
        c = mount["container"]
        m = mount.get("mode", "rw")
        mount_flags.extend(["-v", f"{h}:{c}:{m}"])

    # An unprivileged container gets CAP_PERFMON in place of --privileged:
    # Docker's seccomp profile blocks perf_event_open without it.
    security_flags = ["--privileged"] if privileged else ["--cap-add", "PERFMON"]

    # Codex's bwrap sandbox needs unprivileged userns, which the host's
    # kernel.apparmor_restrict_unprivileged_userns gate denies unless the
    # process is confined by a profile that grants it, and which Docker's
    # seccomp profile blocks as well.  --privileged already provides
    # seccomp=unconfined; an unprivileged container needs it spelled out.
    apparmor_profile: Optional[str] = None
    if apply_bwrap_profile and agent_bwrap_profile_available():
        apparmor_profile = AGENT_BWRAP_PROFILE
        security_flags += ["--security-opt", f"apparmor={AGENT_BWRAP_PROFILE}"]
        if not privileged:
            security_flags += ["--security-opt", "seccomp=unconfined"]

    subprocess.run(
        ["docker", "rm", "-f", container_name],
        capture_output=True, timeout=30,
    )
    subprocess.run(
        ["docker", "run", "-d", "--name", container_name,
         *gpu_flags,
         *env_flags,
         *security_flags,
         *mount_flags,
         "--memory", memory_limit,
         "--pids-limit", str(pids_limit),
         image, "sleep", "infinity"],
        check=True, capture_output=True, text=True,
    )

    uid, gid, username = get_agent_uid_gid()
    # The container is now running.  If provisioning fails (e.g. the docker
    # exec times out under heavy concurrent load), tear the container down
    # before propagating the error so callers that never receive a
    # ContainerInfo cannot leak an orphaned, still-running container.
    try:
        exec_home = provision_agent_user(
            container_name, uid, gid, username, timeout=provision_timeout,
        )
    except BaseException:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True, timeout=30,
        )
        raise
    exec_user = str(uid)

    return ContainerInfo(
        name=container_name,
        workdir=workdir,
        host_workdir=host_workdir,
        env_vars=dict(env_vars or {}),
        exec_user=exec_user,
        exec_home=exec_home,
        apparmor_profile=apparmor_profile,
    )
