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

"""Codex CLI integration using ``codex exec``.

This backend intentionally targets Codex's non-interactive one-turn runner.
Unlike Claude's stream-json mode, ``codex exec`` does not accept user
messages after the turn has started, so ``schedule_wrapup`` is journaled as
an unsupported steering request rather than injected into the live turn.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import queue
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from agent_wrappers.auth import (
    _read_token,
    require_provider_key,
    require_resolved_provider_key,
    TokenFileError,
    token_file_issue,
)
from agent_wrappers.backend_specs import CODEX, FIRST_PARTY_TOKEN_ENV
from agent_wrappers.container import (
    AGENT_BWRAP_PROFILE,
    agent_bwrap_profile_available,
    exec_env,
    is_credential_env_name,
    reject_credential_env_vars,
)
from agent_wrappers.host import host_env, new_config_dir
from agent_wrappers.journal import (
    JOURNAL_FILE,
    SYSTEM_PROMPT_FILE,
    drop_model_catalog_noise,
    is_model_catalog_noise,
    redact,
)
from agent_wrappers.prompts import with_access_notice
from agent_wrappers.providers import (
    resolve_effort,
    resolve_provider,
    write_resolution_record,
)

if TYPE_CHECKING:
    from agent_wrappers.container import ContainerInfo


logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _warn_missing_bwrap_profile_once() -> None:
    """Log the missing-profile warning at most once per process."""
    logger.warning(
        "agent-bwrap AppArmor profile not available; codex read-only "
        "sandbox cannot read files (auditor would fabricate verdicts). "
        "Falling back to full access. Install via "
        "agent_wrappers/scripts/install-agent-apparmor.sh."
    )


_TS_FMT = "%Y-%m-%d %H:%M:%S"
_TS_BLANK = "                   "

_SHORT_LIMIT = 100
_DEFAULT_LIMIT = 200
_TOOL_RESULT_LIMIT = 300

_DEFAULT_IMAGE = CODEX.default_image

# The --output-last-message file. In a container, Codex writes it in the
# workspace and the host reads it through the mount, so both paths use it.
_LAST_MESSAGE_FILE = "last_message.txt"

# The codex exec --json event for a finished item.
_ITEM_COMPLETED = "item.completed"

# Account-level extensions the CLI otherwise downloads at startup from the
# ChatGPT login: app tools (codex_apps), remote plugins and the plugin catalog.
# Never wanted in a wrapper-driven run; rendered as the final --config args in
# _build_command so a caller's config_overrides cannot re-enable them.
_ACCOUNT_EXTENSIONS_OFF = {
    "features": {"apps": False, "plugins": False, "remote_plugin": False},
}


JOURNAL_HEADER = """\
# Codex Agent Journal
#
# Timestamps:
#   Column 1 [wall_clock] -- when the stream processor logged this event
#   Column 2 [json_time]  -- originator's timestamp when present
#
# Stdin tags:
#   [PROMPT]      -- initial task prompt sent to codex exec
#   [WRAPUP]      -- scheduled wrap-up request recorded locally
#   [UNSUPPORTED] -- behavior requested through AgentBackend but not supported by codex exec
#
# Stdout tags:
#   [INIT]    -- thread/session start
#   [TURN]    -- turn start
#   [THINK]   -- reasoning summary item
#   [TEXT]    -- model's conversational text output
#   [MCP]     -- MCP tool invocation
#   [TOOL]    -- shell/file/web/todo activity
#     ->      -- tool result returned to the model
#   [DONE]    -- turn completed
#   [ERROR]   -- reported error or failed turn
#   [UNKNOWN] -- unrecognized event type
#
# ---
"""


class JSONLReader(threading.Thread):
    """Read stripped lines from a stream and place them on a queue."""

    def __init__(self, stream, q: queue.Queue):
        super().__init__(daemon=True)
        self.stream = stream
        self.queue = q

    def run(self):
        try:
            for line in self.stream:
                stripped = line if isinstance(line, str) else line.decode()
                stripped = stripped.strip()
                if stripped:
                    self.queue.put(stripped)
        finally:
            self.queue.put(None)


def _truncate(text: str, limit: int = _DEFAULT_LIMIT, ellipsis: bool = False) -> str:
    if not text or len(text) <= limit:
        return text
    if ellipsis:
        return text[:limit - 3] + "..."
    return text[:limit]


def _first_line(text: str, limit: int = _SHORT_LIMIT) -> str:
    if not text:
        return ""
    return text.split("\n")[0][:limit]


def _json_timestamp(event: dict) -> str:
    ts_str = event.get("timestamp")
    if ts_str:
        try:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            return dt.strftime(_TS_FMT)
        except (ValueError, TypeError):
            pass
    return _TS_BLANK


def _dual_timestamp(event: dict | None = None) -> str:
    wall = datetime.now().strftime(_TS_FMT)
    jts = _json_timestamp(event or {})
    return f"[{wall}][{jts}]"


def _toml_value(value) -> str:
    """Render a JSON-like Python value as a TOML inline value."""
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        parts = []
        for key, child in value.items():
            parts.append(f"{_toml_key(str(key))} = {_toml_value(child)}")
        return "{" + ", ".join(parts) + "}"
    raise TypeError(f"Unsupported Codex config override value: {value!r}")


def _toml_key(key: str) -> str:
    if key.replace("_", "").replace("-", "").isalnum():
        return key
    return json.dumps(key)


def _flatten_config_overrides(prefix: str, value, out: list[str]) -> None:
    if isinstance(value, dict):
        if prefix and not value:
            out.append(f"{prefix}={{}}")
            return
        for key, child in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            _flatten_config_overrides(next_prefix, child, out)
    else:
        if not prefix:
            raise ValueError("Codex config overrides must be a dict")
        out.append(f"{prefix}={_toml_value(value)}")


def _effective_effort(effort: str, provider: dict, entry: dict) -> str:
    """The reasoning effort actually sent, snapped to the route's own set.

    The task states a preference and the provider file states what the route
    takes, so neither alone says what ran. Shared by the override builder and
    the resolution record so the recorded value cannot drift from the sent one.
    """
    if not effort:
        return ""
    if not provider:
        return effort
    return resolve_effort(effort, entry.get("efforts"))


def _provider_overrides(
    provider: dict, route: str, entry: dict, effort: str,
) -> dict:
    """Codex config overrides for provider mode. Empty without a provider.

    Each key is required rather than tuning:

    - ``cli_auth_credentials_store`` keeps provider runs out of persistent
      first-party auth storage, including Codex's recovery after a gateway 401.
    - ``model_providers.<id>.name`` -- Codex rejects an empty display name with
      "provider name must not be empty".
    - ``wire_api`` -- what the gateway speaks. Defaults to ``responses``, which
      is what this Codex speaks; the completions wire format is
      not interchangeable, so a gateway offering only chat completions has to
      say so in its provider file.
    - ``base_url`` gets the ``/v1`` suffix Codex does not append itself.
    - ``env_key`` names the variable holding the key, so Codex reads it from the
      environment rather than the command line.
    - ``review_model`` should never fire, since ``/review`` is interactive and
      this wrapper uses ``codex exec``, but pinning it removes any dependence on
      whether it inherits ``model`` when unset. There is deliberately no
      ``compact_model``: it is not a key, and compaction already runs on the
      session's own model, which is the mapped route.
    - ``model_context_window`` because Codex warns "Model metadata for <route>
      not found. Defaulting to fallback metadata" and then dies on
      ``context_window_exceeded``. The auto-compact limit is derived from it so
      compaction fires before the wall rather than at it.
    - ``model_reasoning_effort`` snapped to the route's accepted values;
      some gateway routes reject a requested ``max``.
    """
    if not provider:
        return {}

    window = int(entry["context_window"])
    overrides: dict = {
        "cli_auth_credentials_store": "ephemeral",
        "model_provider": provider["name"],
        "model_providers": {
            provider["name"]: {
                "name": provider["name"],
                "base_url": provider["base_url"].rstrip("/") + "/v1",
                "env_key": provider["api_key_env"],
                "wire_api": provider.get("wire_api", "responses"),
            },
        },
        "review_model": route,
        "model_context_window": window,
        "model_auto_compact_token_limit": int(window * 0.9),
    }
    if effort:
        overrides["model_reasoning_effort"] = _effective_effort(
            effort, provider, entry,
        )
    return overrides


def _codex_config_args(config_overrides: dict) -> list[str]:
    rendered: list[str] = []
    _flatten_config_overrides("", config_overrides, rendered)
    args: list[str] = []
    for item in rendered:
        args.extend(["--config", item])
    return args


def _item_text(item: dict) -> str:
    if not isinstance(item, dict):
        return ""
    text = item.get("text")
    if isinstance(text, str):
        return text
    return ""


def _content_blocks_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif "text" in block:
                parts.append(str(block.get("text", "")))
        elif isinstance(block, str):
            parts.append(block)
    return "\n".join(p for p in parts if p)


def _mcp_result_summary(item: dict, verbose: bool = False) -> str:
    if item.get("error"):
        message = item.get("error", {}).get("message", "")
        return "failed: " + _truncate(str(message), _TOOL_RESULT_LIMIT, ellipsis=True)
    result = item.get("result")
    if not isinstance(result, dict):
        return ""
    structured = result.get("structured_content")
    if structured is not None:
        text = json.dumps(structured, separators=(",", ":"))
    else:
        text = _content_blocks_to_text(result.get("content"))
    if verbose:
        return text.strip()
    return _truncate(text.strip().split("\n")[0], _TOOL_RESULT_LIMIT, ellipsis=True)


def _format_command_item(item: dict, verbose: bool = False) -> str:
    command = str(item.get("command", ""))
    status = item.get("status", "")
    output = str(item.get("aggregated_output", ""))
    if status == "completed" and output:
        if verbose:
            return f"Shell: {command}\n       -> {output.strip()}"
        return f"Shell: {_truncate(command, _SHORT_LIMIT)}"
    return f"Shell: {_truncate(command, _SHORT_LIMIT)}"


def _format_file_change(item: dict) -> str:
    changes = item.get("changes")
    if not isinstance(changes, list):
        return "Edit"
    parts = []
    for change in changes[:5]:
        if isinstance(change, dict):
            kind = change.get("kind", "?")
            path = change.get("path", "?")
            parts.append(f"{kind}:{path}")
    suffix = "" if len(changes) <= 5 else f" +{len(changes) - 5} more"
    return "Edit: " + ", ".join(parts) + suffix


def _format_event(event: dict, verbose: bool = False) -> Optional[str]:
    ts = _dual_timestamp(event)
    etype = event.get("type", "")

    if etype == "thread.started":
        tid = str(event.get("thread_id", ""))[:12]
        return f"{ts} [INIT] thread={tid}"

    if etype == "turn.started":
        return f"{ts} [TURN] started"

    if etype == "turn.completed":
        usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
        total = sum(
            int(usage.get(k, 0) or 0)
            for k in ("input_tokens", "output_tokens", "reasoning_output_tokens")
        )
        return f"{ts} [DONE] tokens={total} usage={json.dumps(usage, separators=(',', ':'))}"

    if etype == "turn.failed":
        err = event.get("error", {})
        message = err.get("message", "") if isinstance(err, dict) else str(err)
        return f"{ts} [ERROR] turn failed: {_truncate(message, _DEFAULT_LIMIT, ellipsis=True)}"

    if etype == "error":
        message = event.get("message", "")
        return f"{ts} [ERROR] {_truncate(str(message), _DEFAULT_LIMIT, ellipsis=True)}"

    if etype in {"item.started", "item.updated", _ITEM_COMPLETED}:
        item = event.get("item", {})
        if not isinstance(item, dict):
            return f"{ts} [UNKNOWN] {etype} malformed item"
        itype = item.get("type", "")
        status = item.get("status", "")

        if itype == "agent_message":
            text = _item_text(item)
            return f"{ts} [TEXT] {text if verbose else _truncate(text)}"

        if itype == "reasoning":
            text = _item_text(item)
            if verbose:
                return f"{ts} [THINK] ({len(text)} chars)\n{text}"
            return f"{ts} [THINK] ({len(text)} chars) {_first_line(text)}"

        if itype == "mcp_tool_call":
            server = item.get("server", "?")
            tool = item.get("tool", "?")
            args = item.get("arguments")
            args_str = ""
            if args is not None:
                args_str = json.dumps(args, separators=(",", ":"))
                if not verbose:
                    args_str = _truncate(args_str, _SHORT_LIMIT, ellipsis=True)
            line = f"{ts} [MCP] {tool}"
            if server and server != "?":
                line += f" ({server})"
            if args_str:
                line += f": {args_str}"
            if etype == _ITEM_COMPLETED:
                summary = _mcp_result_summary(item, verbose=verbose)
                if summary:
                    line += f"\n{ts}   -> {summary}"
            elif status:
                line += f" [{status}]"
            return line

        if itype == "command_execution":
            line = f"{ts} [TOOL] {_format_command_item(item, verbose=verbose)}"
            if etype == _ITEM_COMPLETED and item.get("aggregated_output"):
                output = str(item.get("aggregated_output", "")).strip()
                if output:
                    if verbose:
                        line += f"\n{ts}   -> {output}"
                    else:
                        first = output.splitlines()[0]
                        line += (
                            f"\n{ts}   -> "
                            f"{_truncate(first, _TOOL_RESULT_LIMIT, ellipsis=True)}"
                        )
            return line

        if itype == "file_change":
            return f"{ts} [TOOL] {_format_file_change(item)}"

        if itype == "web_search":
            query = str(item.get("query", ""))
            return f"{ts} [TOOL] WebSearch: {_truncate(query, _SHORT_LIMIT, ellipsis=True)}"

        if itype == "todo_list":
            items = item.get("items", [])
            done = sum(1 for i in items if isinstance(i, dict) and i.get("completed"))
            total = len(items) if isinstance(items, list) else 0
            return f"{ts} [TASK] todo {done}/{total}"

        if itype == "error":
            message = item.get("message", "")
            return f"{ts} [ERROR] {_truncate(str(message), _DEFAULT_LIMIT, ellipsis=True)}"

        return f"{ts} [UNKNOWN] {etype} item_type={itype}"

    return f"{ts} [UNKNOWN] type={etype} keys={list(event.keys())}"


def _print_console_summary(event: dict, prefix: str) -> None:
    etype = event.get("type", "")
    if etype != _ITEM_COMPLETED:
        return
    item = event.get("item", {})
    if not isinstance(item, dict):
        return
    itype = item.get("type")
    if itype == "mcp_tool_call":
        tool = item.get("tool", "?")
        print(f"{prefix}[mcp] {tool}")
        summary = _mcp_result_summary(item)
        if summary:
            print(f"{prefix}  -> {_truncate(summary)}")
    elif itype == "command_execution":
        print(f"{prefix}[tool] {_format_command_item(item)}")
    elif itype == "error":
        msg = str(item.get("message", ""))
        if msg.startswith("Ignoring unknown `features` requirement `browser_use_external`"):
            return
        print(f"{prefix}[error] {_truncate(msg)}")


class CodexAgent:
    """A Codex agent session backed by one ``codex exec`` process.

    Without ``model.provider``, ``model.token_file`` is read at launch and
    passed as ``CODEX_ACCESS_TOKEN``. A host run gets a fresh ``CODEX_HOME``
    and an allowlisted environment (:mod:`agent_wrappers.host`) plus
    *env_vars*, which also reach the MCP servers this class configures, as a
    container's ``env_vars`` do. In a container those servers also get the
    container's other variables, the image's ``ENV`` among them
    (:meth:`_forward_container_env`).
    """

    def __init__(
        self,
        config: dict,
        container: Optional["ContainerInfo"] = None,
        workspace_dir: Optional[str] = None,
        env_vars: Optional[dict[str, str]] = None,
    ):
        self._config = config
        model_opts = config.get("model", {})

        self._label = config.get("label", "")
        log_dir = config.get("log_dir")
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._verbose = config.get("verbose", False)

        self._container_name = container.name if container else ""
        self._workspace_dir = container.workdir if container else workspace_dir
        self._host_workdir = container.host_workdir if container else workspace_dir
        self._container = container
        self._exec_user = container.exec_user if container else None
        self._exec_home = container.exec_home if container else None
        self._timeout = config.get("timeout")

        self._system_prompt = config.get("system_prompt", "")
        # Resolved here rather than in _build_command so the config dict written
        # to agent_config.json keeps the native name.
        self._provider, self._provider_route, self._provider_entry = (
            resolve_provider(config)
        )
        # The provider key the journal filter removes by value, captured so it
        # need not re-read the environment per line. A first-party token is
        # masked by its shape alone (journal.JOURNAL_CREDENTIAL_SHAPES).
        self._journal_secrets: tuple[str, ...] = (
            (os.environ.get(self._provider["api_key_env"], ""),)
            if self._provider else ()
        )
        if env_vars and container is not None:
            raise ValueError("env_vars is for host runs; a container's environment "
                             "comes from create_container(env_vars=)")
        reject_credential_env_vars(env_vars, (self._provider or {}).get("api_key_env"))
        self._env_vars = dict(container.env_vars if container else env_vars or {})
        self._config_dir = None
        self._dropped_noise_lines = 0
        self._model = self._provider_route or model_opts.get("name", "")
        self._effort = model_opts.get("effort", "")
        self._access_level = model_opts.get("access_level", "full")
        self._config_overrides = model_opts.get("config_overrides") or {}

        self._skip_git_repo_check = True
        self._ephemeral = True
        self._ignore_user_config = True
        self._ignore_rules = True

        self._add_dirs = config.get("add_dirs") or []
        self._mcp_server = config.get("mcp_server", "")
        self._mcp_config_path_override = config.get("mcp_config_path", "")

        self._result_text: Optional[str] = None
        self._cost_usd: Optional[float] = None
        self._duration_ms: Optional[int] = None
        self._num_turns: Optional[int] = None
        self._usage: Optional[dict] = None
        self._thread_id: Optional[str] = None
        self._stderr_output: Optional[str] = None
        self._timed_out: bool = False
        self._returncode: Optional[int] = None

        self._proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._wrapup_timer: Optional[threading.Timer] = None
        self._start_time: Optional[float] = None
        self._prompt_sent = False
        self._completed = False
        self._last_agent_message = ""
        self._journal_lock = threading.Lock()

        if not self._workspace_dir:
            raise ValueError("workspace_dir (or container) is required for CodexAgent")
        if not isinstance(self._config_overrides, dict):
            raise ValueError("model.config_overrides must be a dict")

        if self._access_level == "none":
            # Preserve explicit developer-instruction precedence before prepending.
            self._system_prompt = with_access_notice(
                self._config_overrides.get("developer_instructions", self._system_prompt),
                self._access_level,
            )
        self._mcp_config_overrides: dict = {}
        self._prepare_workspace_files()
        self._prepare_log_files()

    # -- Public API ---------------------------------------------------------

    def send_message(self, content: str, tag: str = "PROMPT") -> None:
        if self._prompt_sent:
            raise RuntimeError("codex exec cannot accept another message during an active turn")
        self._prompt_sent = True
        self._log_synthetic(tag, content)
        self._launch(content)

    def schedule_wrapup(self, delay: float, content: str) -> None:
        self._wrapup_timer = threading.Timer(delay, self._fire_wrapup, args=[content])
        self._wrapup_timer.daemon = True
        self._wrapup_timer.start()

    def wait(self) -> None:
        if not self._proc:
            raise RuntimeError("send_message() must be called before wait() for CodexAgent")
        if self._timeout is not None and self._start_time is not None:
            elapsed = time.monotonic() - self._start_time
            remaining = max(0, self._timeout - elapsed)
        else:
            remaining = None
        try:
            self._proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            self._timed_out = True
            self._interrupt_process()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._kill_process()
                self._proc.wait()
        self._returncode = self._proc.returncode
        try:
            # Codex logs the catalog failure to stderr, which is read here in
            # one shot rather than passing through the journal queue, so the
            # filter has to be applied on both streams.
            stderr_text = redact(self._proc.stderr.read(), *self._journal_secrets)
            stderr_text, dropped = drop_model_catalog_noise(stderr_text)
            self._dropped_noise_lines += dropped
            self._stderr_output = stderr_text
        except Exception:
            self._stderr_output = None
        if self._wrapup_timer is not None:
            self._wrapup_timer.cancel()
        if self._reader is not None:
            self._reader.join(timeout=5)
        if self._start_time is not None:
            self._duration_ms = int((time.monotonic() - self._start_time) * 1000)
        self._read_result_file()
        self._close_config_dir()
        self._completed = True

    @property
    def result(self) -> Optional[str]:
        return self._result_text

    @property
    def returncode(self) -> Optional[int]:
        return self._returncode if self._proc is None else self._proc.returncode

    @property
    def stderr(self) -> Optional[str]:
        return self._stderr_output

    @property
    def timed_out(self) -> bool:
        return self._timed_out

    @property
    def cost_usd(self) -> Optional[float]:
        return self._cost_usd

    @property
    def duration_ms(self) -> Optional[int]:
        return self._duration_ms

    @property
    def num_turns(self) -> Optional[int]:
        return self._num_turns

    @property
    def usage(self) -> Optional[dict]:
        """Codex token usage from the turn.completed event, when available."""
        return self._usage

    def _effective_effort(self) -> str:
        return _effective_effort(
            self._effort, self._provider, self._provider_entry,
        )

    # -- Workspace setup ----------------------------------------------------

    def _prepare_workspace_files(self) -> None:
        if self._log_dir:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            (self._log_dir / "agent_config.json").write_text(
                redact(json.dumps(self._config, indent=2, default=str),
                       *self._journal_secrets),
                encoding="utf-8",
            )
            # agent_config.json holds the provider's name; this holds what it
            # resolved to. Codex leaves no trace of the route anywhere else --
            # Claude at least reports it in the journal's modelUsage.
            write_resolution_record(
                self._log_dir, self._provider, self._provider_route,
                self._provider_entry, self._effective_effort(),
            )
            if self._system_prompt:
                (self._log_dir / SYSTEM_PROMPT_FILE).write_text(
                    redact(self._system_prompt, *self._journal_secrets),
                    encoding="utf-8",
                )

        if self._mcp_server:
            host_script = Path(self._mcp_server)
            if not host_script.exists():
                raise FileNotFoundError(f"MCP server script not found: {self._mcp_server}")
            script_content = host_script.read_text(encoding="utf-8")
            self._write_to_workdir("mcp_server.py", script_content)
            mcp_entry: dict = {
                "command": "python3",
                "args": ["mcp_server.py"],
                "cwd": self._workspace_dir,
                "required": True,
                "tool_timeout_sec": 3600,
            }
            if self._env_vars:
                mcp_entry["env"] = dict(self._env_vars)
            self._forward_container_env("tools", mcp_entry)
            self._mcp_config_overrides = {
                "mcp_servers": {"tools": mcp_entry}
            }
        elif self._mcp_config_path_override:
            self._mcp_config_overrides = self._load_mcp_config_override(
                self._mcp_config_path_override,
            )

    def _write_to_workdir(self, filename: str, content: str) -> None:
        if self._host_workdir:
            host_path = Path(self._host_workdir) / filename
            host_path.parent.mkdir(parents=True, exist_ok=True)
            host_path.write_text(content, encoding="utf-8")

    def _load_mcp_config_override(self, path: str) -> dict:
        cfg_path = Path(path)
        if not cfg_path.exists() and self._container is not None:
            host_path = self._container.host_path(path)
            if host_path:
                cfg_path = Path(host_path)
        if not cfg_path.exists() and self._container is not None:
            mounts = self._config.get("container", {}).get("mounts", [])
            for mount in mounts:
                container_mount = mount.get("container", "").rstrip("/")
                if path == container_mount or path.startswith(container_mount + "/"):
                    relative = path[len(container_mount):].lstrip("/")
                    candidate = Path(mount["host"]) / relative
                    if candidate.exists():
                        cfg_path = candidate
                        break
        if not cfg_path.exists():
            raise FileNotFoundError(f"MCP config not found: {path}")
        if cfg_path.suffix.lower() != ".json":
            raise ValueError("CodexAgent only supports JSON mcp_config_path conversion")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        servers = data.get("mcpServers")
        if not isinstance(servers, dict):
            raise ValueError("mcp_config_path must contain an mcpServers object")
        converted: dict = {"mcp_servers": {}}
        for name, server in servers.items():
            if not isinstance(server, dict):
                continue
            entry = {}
            for key in ("command", "args", "env", "cwd", "enabled_tools", "disabled_tools",
                        "tool_timeout_sec", "startup_timeout_sec"):
                if key in server:
                    entry[key] = server[key]
            entry.setdefault("tool_timeout_sec", 3600)
            if self._env_vars:
                merged = dict(self._env_vars)
                merged.update(entry.get("env", {}))
                entry["env"] = merged
            self._forward_container_env(name, entry)
            if entry:
                converted["mcp_servers"][name] = entry
        return converted

    def _forward_container_env(self, server: str, entry: dict) -> None:
        """Name the container's variables in an MCP server entry's ``env_vars``.

        Codex starts an MCP server with a short default environment (``PATH``,
        ``HOME`` and a few more) plus the entry's ``env``, where Claude Code
        passes its whole environment. A server Codex starts therefore misses
        the image's ``ENV``, such as ``LD_LIBRARY_PATH`` or
        ``CUDA_MODULE_LOADING``, and can behave and measure differently from
        the same server under Claude. Codex copies each variable named in
        ``env_vars`` from its own environment, which in a container is the
        container's, so naming them closes the gap, and only names go on the
        command line.

        Left out: what the entry's ``env`` already sets, and credential-shaped
        names. The launch credential is not in the container's environment in
        the first place (:func:`~agent_wrappers.container.exec_env`).

        An ``env_vars`` list the caller gave for *server* in
        ``config_overrides`` is kept, ahead of the forwarded names: this
        entry is merged over the caller's and would otherwise replace it.
        """
        if self._container is None:
            return
        api_key_env = (self._provider or {}).get("api_key_env")
        literal = entry.get("env") or {}
        caller = self._caller_env_vars(server)
        listed = {item.get("name") if isinstance(item, dict) else item for item in caller}
        names = [
            name for name in self._container.env_names
            if name not in literal and name not in listed
            and not is_credential_env_name(name, api_key_env)
        ]
        if names:
            entry["env_vars"] = [*caller, *names]

    def _caller_env_vars(self, server: str) -> list:
        """The ``env_vars`` list ``config_overrides`` gives for an MCP server,
        in its nested or its dotted form."""
        servers = self._config_overrides.get("mcp_servers")
        nested = servers.get(server) if isinstance(servers, dict) else None
        found = nested.get("env_vars") if isinstance(nested, dict) else None
        if not isinstance(found, list):
            found = self._config_overrides.get(f"mcp_servers.{server}.env_vars")
        return list(found) if isinstance(found, list) else []

    # -- Launch and process management --------------------------------------

    def _launch(self, content: str) -> None:
        prompt = self._build_prompt(content)
        result_path = self._last_message_process_path()
        # A reused log_dir or workspace can hold a previous run's reply, which a
        # turn that never writes one would otherwise report as its own.
        self._last_message_host_path().unlink(missing_ok=True)
        args = self._build_command(result_path)
        self._start_time = time.monotonic()

        # The token file is read per launch, so each turn picks up a replaced
        # file, and no copy of the token is kept. The value is only set in the
        # new process's environment.
        credential = self._credential()

        if self._container_name:
            exec_flags, env = exec_env(credential)
            cmd = ["docker", "exec", "-i", *exec_flags]
            if self._exec_user:
                cmd.extend(["-u", self._exec_user])
            if self._exec_home:
                cmd.extend(["-e", f"HOME={self._exec_home}"])
            if self._workspace_dir:
                cmd.extend(["-w", self._workspace_dir])
            cmd.extend([self._container_name, *args])
            cwd = None
        else:
            cmd = args
            cwd = self._workspace_dir
            env = self._host_env(credential)

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=cwd,
                env=env,
            )
        except BaseException:
            self._close_config_dir()
            raise
        assert self._proc.stdin is not None
        self._proc.stdin.write(prompt)
        self._proc.stdin.close()

        self._reader = threading.Thread(target=self._run_stream_processor, daemon=True)
        self._reader.start()

    def _build_prompt(self, content: str) -> str:
        # System instructions are passed through developer_instructions config.
        return content

    def _sandbox_read_only_supported(self) -> bool:
        """Whether codex's read-only (bwrap) sandbox can actually read files.

        The sandbox relies on unprivileged user namespaces, which the host
        gates behind the agent-bwrap AppArmor profile.  In container mode the
        container must have been launched under that profile; in host mode the
        profile's attachment glob auto-applies to codex's vendored bwrap.
        """
        if self._container is not None:
            return self._container.apparmor_profile == AGENT_BWRAP_PROFILE
        return agent_bwrap_profile_available()

    def _sandbox_mode(self) -> str:
        """The ``--sandbox`` value for this access level.

        ``read`` needs the read-only sandbox to work; without it, it warns
        once and runs unsandboxed.
        """
        if self._access_level == "none":
            return "read-only"
        if self._access_level == "read":
            if self._sandbox_read_only_supported():
                return "read-only"
            _warn_missing_bwrap_profile_once()
        return "danger-full-access"  # "full", or "read" without bwrap

    def _build_command(self, result_path: Path) -> list[str]:
        args = [
            "codex",
            "exec",
            "--json",
            "--color", "never",
            "--output-last-message", str(result_path),
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--skip-git-repo-check",
        ]
        if self._model:
            args.extend(["--model", self._model])
        args.extend(["--sandbox", self._sandbox_mode()])
        if self._workspace_dir:
            args.extend(["--cd", self._workspace_dir])
        for d in self._add_dirs:
            args.extend(["--add-dir", d])

        overrides = dict(self._config_overrides)
        if self._effort and not self._provider:
            overrides.setdefault(
                "model_reasoning_effort", self._effort,
            )
        overrides.setdefault("approval_policy", "never")
        if self._access_level == "none":
            features = overrides.setdefault("features", {})
            if isinstance(features, dict):
                features.setdefault("shell_tool", False)
        if self._system_prompt:
            if self._access_level == "none":
                overrides["developer_instructions"] = self._system_prompt
            else:
                overrides.setdefault("developer_instructions", self._system_prompt)
        # Merged last so an explicit config_overrides entry cannot silently
        # redirect the provider table or unclamp the effort.
        overrides = _deep_merge(overrides, _provider_overrides(
            self._provider, self._provider_route, self._provider_entry,
            self._effort,
        ))
        overrides = _deep_merge(overrides, self._mcp_config_overrides)
        args.extend(_codex_config_args(overrides))
        # Appended rather than merged: Codex applies --config last-wins, and a
        # dotted caller key such as "features.apps" would bypass a dict merge.
        args.extend(_codex_config_args(_ACCOUNT_EXTENSIONS_OFF))
        args.extend(_codex_config_args({"shell_environment_policy": {
            "exclude": self._shell_env_exclude(overrides),
        }}))
        return args

    def _shell_env_exclude(self, overrides: dict) -> list[str]:
        """The shell tool's exclude list: the caller's patterns plus every secret.

        Codex's default policy passes ``*TOKEN*`` and ``*KEY*`` variables to the
        agent's shell commands, so without this an agent running ``env`` sees
        the first-party token or the gateway key. Rendered last for the same
        reason as the account extensions, and merged rather than replacing so
        a caller's own exclusions survive; both the nested and the dotted form
        of the caller's key are read.
        """
        caller: list = []
        policy = overrides.get("shell_environment_policy")
        if isinstance(policy, dict) and isinstance(policy.get("exclude"), list):
            caller.extend(policy["exclude"])
        dotted = overrides.get("shell_environment_policy.exclude")
        if isinstance(dotted, list):
            caller.extend(dotted)
        secrets = list(FIRST_PARTY_TOKEN_ENV)
        if self._provider:
            secrets.append(self._provider["api_key_env"])
        merged: list[str] = []
        for name in [*caller, *secrets]:
            if isinstance(name, str) and name not in merged:
                merged.append(name)
        return merged

    def _credential(self) -> dict[str, str]:
        """This launch's one credential variable.

        The provider key under the name the provider file gives it, which Codex
        reads through ``env_key``, or the token as ``CODEX_ACCESS_TOKEN``.
        """
        if self._provider:
            require_resolved_provider_key(self._provider)
            api_key_env = self._provider["api_key_env"]
            return {api_key_env: os.environ[api_key_env]}
        return {CODEX.credential_env: _read_token(self._config, backend=CODEX.name)}

    def _host_env(self, credential: dict[str, str]) -> dict[str, str]:
        """The host run's environment, with a fresh ``CODEX_HOME`` opened for it.

        Provider turns also select ephemeral auth storage in their command
        overrides, so they never load or persist a first-party login.
        """
        variables = dict(credential)
        self._close_config_dir()
        self._config_dir = new_config_dir()
        variables["CODEX_HOME"] = self._config_dir.name
        # The caller's variables first, so the library's win.
        return host_env({**self._env_vars, **variables})

    def _close_config_dir(self) -> None:
        """Remove the host run's ``CODEX_HOME``, if one is open."""
        if self._config_dir is not None:
            self._config_dir.cleanup()
            self._config_dir = None

    def _interrupt_process(self) -> None:
        if not self._proc:
            return
        if self._container_name:
            subprocess.run(
                ["docker", "exec", self._container_name, "pkill", "-INT", "-f", "codex"],
                capture_output=True, timeout=5,
            )
        else:
            self._proc.send_signal(signal.SIGINT)

    def _kill_process(self) -> None:
        if not self._proc:
            return
        if self._container_name:
            subprocess.run(
                ["docker", "exec", self._container_name, "pkill", "-KILL", "-f", "codex"],
                capture_output=True, timeout=5,
            )
        self._proc.kill()

    def _last_message_host_path(self) -> Path:
        if self._container_name and self._host_workdir:
            return Path(self._host_workdir) / _LAST_MESSAGE_FILE
        if self._log_dir:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            return self._log_dir / _LAST_MESSAGE_FILE
        if self._host_workdir:
            return Path(self._host_workdir) / ".codex_last_message.txt"
        return Path(_LAST_MESSAGE_FILE)

    def _last_message_process_path(self) -> Path:
        if self._container_name and self._workspace_dir:
            return Path(self._workspace_dir) / _LAST_MESSAGE_FILE
        return self._last_message_host_path()

    # -- Journaling ---------------------------------------------------------

    def _prepare_log_files(self) -> None:
        if not self._log_dir:
            return
        self._log_dir.mkdir(parents=True, exist_ok=True)
        (self._log_dir / "journal_stdout.jsonl").write_text("", encoding="utf-8")
        (self._log_dir / "journal_stdin.jsonl").write_text("", encoding="utf-8")
        (self._log_dir / JOURNAL_FILE).write_text(JOURNAL_HEADER, encoding="utf-8")

    def _log_synthetic(self, tag: str, content: str) -> None:
        # Through the same filter as the CLI's own lines, so every journal
        # line is filtered.
        content = redact(content, *self._journal_secrets)
        event = {
            "type": "synthetic",
            "tag": tag,
            "message": {"role": "user", "content": content},
            "timestamp": datetime.now().isoformat(),
        }
        if self._log_dir:
            line = json.dumps(event)
            with self._journal_lock:
                with open(self._log_dir / "journal_stdin.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                with open(self._log_dir / JOURNAL_FILE, "a", encoding="utf-8") as fh:
                    if tag == "PROMPT":
                        divider = "=" * 60
                        fh.write(
                            f"{_dual_timestamp(event)} [PROMPT]\n"
                            f"{divider}\n{content.strip()}\n{divider}\n"
                        )
                    elif tag == "WRAPUP":
                        fh.write(
                            f"{_dual_timestamp(event)} [WRAPUP] "
                            f"{content if self._verbose else _truncate(content)}\n"
                        )
                    else:
                        fh.write(
                            f"{_dual_timestamp(event)} [{tag}] "
                            f"{content if self._verbose else _truncate(content)}\n"
                        )

    def _fire_wrapup(self, content: str) -> None:
        self._log_synthetic("WRAPUP", content)
        self._log_synthetic(
            "UNSUPPORTED",
            "codex exec does not support injecting wrapup text into an active turn",
        )

    def _run_stream_processor(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        prefix = f"    [{self._label}]"
        q: queue.Queue = queue.Queue()
        stdout_reader = JSONLReader(self._proc.stdout, q)
        stdout_reader.start()

        while True:
            raw_line = q.get()
            if raw_line is None:
                break

            # The single point every line passes through, so this covers both
            # journal files, the parsed event feeding the console summary, the
            # malformed-line fallback below, and anything derived from the journals.
            raw_line = redact(raw_line, *self._journal_secrets)
            if is_model_catalog_noise(raw_line):
                self._dropped_noise_lines += 1
                continue

            if self._log_dir:
                with self._journal_lock:
                    with open(self._log_dir / "journal_stdout.jsonl", "a", encoding="utf-8") as fh:
                        fh.write(raw_line + "\n")

            try:
                event = json.loads(raw_line)
            except json.JSONDecodeError:
                if self._log_dir:
                    with self._journal_lock:
                        with open(self._log_dir / JOURNAL_FILE, "a", encoding="utf-8") as fh:
                            fh.write(
                                f"{_dual_timestamp()} [UNKNOWN] malformed JSONL: "
                                f"{_truncate(raw_line)}\n"
                            )
                continue

            if event.get("type") == "thread.started":
                self._thread_id = event.get("thread_id")
            elif event.get("type") == _ITEM_COMPLETED:
                item = event.get("item", {})
                if isinstance(item, dict) and item.get("type") == "agent_message":
                    self._last_agent_message = item.get("text", "")
            elif event.get("type") == "turn.completed":
                self._usage = event.get("usage")
                self._num_turns = 1

            _print_console_summary(event, prefix)
            if self._log_dir:
                formatted = _format_event(event, verbose=self._verbose)
                if formatted:
                    with self._journal_lock:
                        with open(self._log_dir / JOURNAL_FILE, "a", encoding="utf-8") as fh:
                            fh.write(formatted + "\n")

    def _read_result_file(self) -> None:
        result_path = self._last_message_host_path()
        text = None
        try:
            if result_path.exists():
                text = result_path.read_text(encoding="utf-8")
        except OSError:
            text = None
        if text is not None:
            # The file is the CLI's own copy of the reply, so unlike the event
            # stream it has not been through redaction yet. It may sit under
            # log_dir, so the redacted text replaces it there too.
            redacted = redact(text, *self._journal_secrets)
            if redacted != text:
                try:
                    result_path.write_text(redacted, encoding="utf-8")
                except OSError:
                    pass
            self._result_text = redacted
        elif self._last_agent_message:
            self._result_text = self._last_agent_message


def _deep_merge(left: dict, right: dict) -> dict:
    merged = dict(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def create_codex_container(
    config: dict,
    name: Optional[str] = None,
    env_vars: Optional[dict[str, str]] = None,
) -> "ContainerInfo":
    """Create and start a Docker container for a Codex agent.

    Provisions a non-root agent user.  Nothing is written into the container:
    without ``model.provider`` each launch sets the token as
    ``CODEX_ACCESS_TOKEN`` in the environment of a value-less
    ``docker exec -e``; with one, it sets the provider key under its own name
    the same way.

    Returns a :class:`~agent_wrappers.container.ContainerInfo`.

    Raises:
        TokenFileError: If no ``model.provider`` is named and
            ``model.token_file`` fails the metadata check.
        ValueError: If ``model.provider`` is named and its key is unset or
            empty.
    """
    from agent_wrappers.container import (
        container_env_names, remove_container, start_container,
    )

    require_provider_key(config)
    # Checked now so a bad file fails before a container exists. Only the
    # file's metadata; each launch reads the token.
    issue = token_file_issue(config, backend="codex")
    if issue:
        raise TokenFileError(issue)

    container = start_container(
        config, name=name, env_vars=dict(env_vars or {}),
        default_image=_DEFAULT_IMAGE,
        apply_bwrap_profile=True,
    )
    # For CodexAgent._forward_container_env. As with a failed provisioning,
    # a caller that gets no ContainerInfo must not be left with a container.
    try:
        container.env_names = container_env_names(container.name)
    except BaseException:
        remove_container(container.name)
        raise
    return container


def remove_codex_container(name: str, timeout: int = 30) -> None:
    """Compatibility alias for the shared container cleanup."""
    from agent_wrappers.container import remove_container

    remove_container(name, timeout=timeout)
