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

"""Cumulative configuration and runtime readiness checks."""

from __future__ import annotations

import shutil
import string
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any
from uuid import uuid4

from agent_wrappers.auth import (
    TokenFileError,
    check_ambient_credentials,
    provider_key_issue,
    token_file_issue,
)
from agent_wrappers.backend_specs import BACKEND_SPECS
from agent_wrappers.validation import validate_config


_VERIFY_CONTAINER_PREFIX = "aw_verify_"
LIVE_CHECK_TIMEOUT = 120
LIVE_CHECK_PROMPT = "Reply with OK and nothing else."


class CheckTier(IntEnum):
    """Highest cumulative readiness tier to execute."""

    CONFIG = 0
    HOST = 1
    LIVE = 2


@dataclass(frozen=True)
class Problem:
    """One fatal reason the requested configuration cannot safely run."""

    tier: CheckTier
    kind: str
    message: str
    remedy: str = ""

    def __str__(self) -> str:
        return f"{self.message} ({self.remedy})" if self.remedy else self.message


@dataclass(frozen=True)
class CheckResult:
    """Structured result from :func:`check_config`."""

    requested_tier: CheckTier
    completed_tier: CheckTier
    problems: tuple[Problem, ...] = ()
    duration_ms: int | None = None
    cost_usd: float | None = None

    @property
    def ok(self) -> bool:
        return not self.problems

    def raise_for_errors(self) -> None:
        """Raise ``ValueError`` when any fatal problem was found."""
        if self.problems:
            raise ValueError("; ".join(str(problem) for problem in self.problems))


def _config_result(config: dict, requested: CheckTier) -> CheckResult:
    try:
        validate_config(config)
    except (TypeError, ValueError) as exc:
        return CheckResult(
            requested,
            CheckTier.CONFIG,
            (Problem(CheckTier.CONFIG, "config", str(exc)),),
        )
    return CheckResult(requested, CheckTier.CONFIG)


def _docker_problem() -> Problem | None:
    """Why ``docker info`` failed, or None when the daemon answers."""
    try:
        completed = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            return Problem(
                CheckTier.HOST,
                "docker",
                f"Docker daemon is unavailable{f': {detail}' if detail else ''}",
                "start Docker and ensure the current user can access its daemon",
            )
    except FileNotFoundError:
        return Problem(
            CheckTier.HOST,
            "docker",
            "docker executable not found",
            "install Docker and put docker on PATH",
        )
    except subprocess.TimeoutExpired:
        return Problem(
            CheckTier.HOST,
            "docker",
            "docker info timed out after 10 seconds",
            "check whether the Docker daemon is responsive",
        )
    return None


def _host_problems(
    config: dict,
    *,
    env: Mapping[str, str] | None,
    which: Callable[[str], str | None],
) -> tuple[Problem, ...]:
    from agent_wrappers.container import (
        AGENT_BWRAP_PROFILE,
        agent_bwrap_profile_available,
    )
    problems: list[Problem] = []
    ambient_failed = False
    try:
        check_ambient_credentials(config, env=env)
    except ValueError as exc:
        problems.append(Problem(CheckTier.HOST, "credential", str(exc)))
        ambient_failed = True

    container_mode = "container" in config
    if not ambient_failed:
        key = provider_key_issue(config, env=env)
        if key:
            problems.append(Problem(CheckTier.HOST, "credential", key.message, key.remedy))
    # Its own kind, so a caller that hands the file over by another route (a
    # command-line flag, say) can tell it apart and name that instead.
    issue = token_file_issue(config)
    if issue:
        problems.append(Problem(
            CheckTier.HOST, "token_file", issue.message, issue.remedy,
        ))

    backend = (config.get("model") or {}).get("backend", "")
    info = BACKEND_SPECS[backend]
    if container_mode:
        docker = _docker_problem()
        if docker is not None:
            problems.append(docker)
    elif which(info.cli) is None:
        problems.append(Problem(
            CheckTier.HOST,
            "cli",
            f"{info.cli!r} executable not found on PATH",
            info.cli_install_hint,
        ))

    access_level = (config.get("model") or {}).get("access_level", "full")
    if backend == "codex" and access_level == "read" and not agent_bwrap_profile_available():
        problems.append(Problem(
            CheckTier.HOST,
            "sandbox",
            f"{AGENT_BWRAP_PROFILE} AppArmor profile is required for Codex read access",
            "run agent_wrappers/scripts/install-agent-apparmor.sh",
        ))

    return tuple(problems)


_REPLY_EXCERPT = 200


def _is_ok_reply(reply: Any) -> bool:
    """True only when the whole reply is ``OK``, ignoring case and punctuation.

    A positive check on the answer is the only reliable signal: Claude can exit
    0 on a failed turn, and a substring test would pass an error that merely
    contains the letters (``CLAUDE_CODE_OAUTH_TOKEN`` contains ``OK``).
    Punctuation is stripped from both ends so ``OK.`` and a markdown ``**OK**``
    both pass, but nothing else may surround it.
    """
    if not isinstance(reply, str):
        return False
    return reply.strip().strip(string.punctuation + string.whitespace).lower() == "ok"


def _excerpt(reply: Any) -> str:
    """The reply as shown in a failed check's Problem, truncated for the reader."""
    if not isinstance(reply, str) or not reply.strip():
        return "no reply"
    text = reply.strip()
    if len(text) > _REPLY_EXCERPT:
        text = text[:_REPLY_EXCERPT] + "..."
    return repr(text)


def _live_problem(kind: str, exc: Exception) -> Problem:
    """The LIVE step *kind* that raised *exc*.

    The token file is read only when the CLI starts, so a file that passed the
    HOST check's metadata test can fail here; that is reported as its own kind,
    with the backend's remedy, as the HOST check would.
    """
    if isinstance(exc, TokenFileError):
        return Problem(CheckTier.LIVE, "token_file", exc.issue.message, exc.issue.remedy)
    return Problem(CheckTier.LIVE, kind, str(exc))


def _live_result(config: dict, requested: CheckTier) -> CheckResult:
    from agent_wrappers.wrapper import create_agent, create_container, remove_container

    probe = dict(config)
    for key in (
        "label",
        "system_prompt",
        "add_dirs",
        "mcp_server",
        "mcp_config_path",
    ):
        probe.pop(key, None)
    probe["label"] = "preflight"
    probe["timeout"] = LIVE_CHECK_TIMEOUT

    container_mode = "container" in probe
    container_name: str | None = None
    agent: Any = None

    with tempfile.TemporaryDirectory(prefix="agent-wrapper-check-") as workspace:
        if container_mode:
            container_cfg = dict(probe.get("container") or {})
            workdir = container_cfg.get("workdir", "/workspace")
            container_cfg["workdir"] = workdir
            container_cfg["mounts"] = [{
                "host": workspace,
                "container": workdir,
                "mode": "rw",
            }]
            probe["container"] = container_cfg
            container_name = f"{_VERIFY_CONTAINER_PREFIX}{uuid4().hex[:10]}"

        try:
            if container_mode:
                try:
                    container = create_container(probe, name=container_name)
                except Exception as exc:
                    return CheckResult(
                        requested,
                        CheckTier.LIVE,
                        (_live_problem("container", exc),),
                    )
                try:
                    agent = create_agent(probe, container=container)
                except Exception as exc:
                    return CheckResult(
                        requested,
                        CheckTier.LIVE,
                        (_live_problem("session", exc),),
                    )
            else:
                try:
                    agent = create_agent(probe, workspace_dir=workspace)
                except Exception as exc:
                    return CheckResult(
                        requested,
                        CheckTier.LIVE,
                        (_live_problem("session", exc),),
                    )

            try:
                agent.send_message(LIVE_CHECK_PROMPT)
                agent.wait()
                if agent.timed_out:
                    raise TimeoutError(
                        f"live check timed out after {LIVE_CHECK_TIMEOUT} seconds"
                    )
                reply = agent.result
                if agent.returncode not in (None, 0):
                    detail = agent.stderr or f"agent exited with code {agent.returncode}"
                    # A rejected token can exit nonzero with empty stderr and
                    # the vendor's error only in the reply.
                    if isinstance(reply, str) and reply.strip():
                        detail = f"{detail.rstrip()}; reply {_excerpt(reply)}"
                    raise RuntimeError(detail)
                if not _is_ok_reply(reply):
                    raise RuntimeError(
                        f"live check expected the reply OK, got {_excerpt(reply)}"
                    )
            except Exception as exc:
                return CheckResult(
                    requested,
                    CheckTier.LIVE,
                    (_live_problem("turn", exc),),
                    duration_ms=getattr(agent, "duration_ms", None),
                    cost_usd=getattr(agent, "cost_usd", None),
                )

            return CheckResult(
                requested,
                CheckTier.LIVE,
                duration_ms=agent.duration_ms,
                cost_usd=agent.cost_usd,
            )
        finally:
            if container_name is not None:
                # A removal that fails (Docker slow to answer, say) must not
                # replace the result the check already has.
                try:
                    remove_container(container_name)
                except Exception as exc:
                    print(f"    [preflight] removing check container {container_name} "
                          f"failed: {exc}")


def check_config(
    config: dict,
    *,
    tier: CheckTier = CheckTier.CONFIG,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] | None = None,
) -> CheckResult:
    """Check whether one config can run through the requested cumulative tier.

    *env* stands in for this process's environment in the ambient-credential
    and provider-key checks. The HOST tier also checks the metadata of
    ``model.token_file``, without opening it, for host and container configs
    alike, and reports a problem with it as kind ``"token_file"`` with the
    backend's ``token_hint`` as the remedy. The LIVE tier reports a token file
    its launch cannot read the same way.
    """
    try:
        requested = CheckTier(tier)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unknown check tier: {tier!r}") from exc

    config_result = _config_result(config, requested)
    if not config_result.ok or requested == CheckTier.CONFIG:
        return config_result

    host_problems = _host_problems(
        config,
        env=env,
        which=shutil.which if which is None else which,
    )
    if host_problems or requested == CheckTier.HOST:
        return CheckResult(requested, CheckTier.HOST, host_problems)

    return _live_result(config, requested)
