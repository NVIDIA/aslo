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

"""Claude Code CLI integration — process launching, stream-json parsing, and output monitoring.

All interaction with the ``claude`` CLI binary is encapsulated here so
the orchestrator only deals with high-level operations via :class:`ClaudeAgent`.

Claude Code stream-json events follow the Anthropic Messages API structure:
  - assistant messages contain content blocks (thinking, tool_use, text)
  - user messages carry tool_result blocks
  - system/init and result events bookend the session
"""

from __future__ import annotations

import contextlib
import json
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
from agent_wrappers.backend_specs import CLAUDE
from agent_wrappers.host import host_env, new_config_dir
from agent_wrappers.journal import JOURNAL_FILE, SYSTEM_PROMPT_FILE, redact
from agent_wrappers.prompts import with_access_notice
from agent_wrappers.providers import (
    resolve_effort,
    resolve_provider,
    write_resolution_record,
)

if TYPE_CHECKING:
    from agent_wrappers.container import ContainerInfo


# ---------------------------------------------------------------------------
# Generic JSONL reader thread
# ---------------------------------------------------------------------------


class JSONLReader(threading.Thread):
    """Read lines from a stream and put them on a queue. Sends a sentinel on EOF.

    Each item placed on the queue is a ``(tag, line)`` tuple where *line* is
    a stripped JSON string, or ``None`` as the EOF sentinel.
    """

    def __init__(self, stream, q: queue.Queue, tag: str):
        super().__init__(daemon=True)
        self.stream = stream
        self.queue = q
        self.tag = tag

    def run(self):
        try:
            while True:
                line = self.stream.readline()
                if not line:
                    break
                stripped = line if isinstance(line, str) else line.decode()
                stripped = stripped.strip()
                if stripped:
                    self.queue.put((self.tag, stripped))
        finally:
            self.queue.put((self.tag, None))


# ---------------------------------------------------------------------------
# Stream-json event parsing — stateless helpers
# ---------------------------------------------------------------------------


def _get_content_blocks(event: dict) -> list[dict]:
    """Extract the content block list from an assistant or user event."""
    msg = event.get("message", {})
    content = msg.get("content", [])
    if isinstance(content, list):
        return content
    return []


def _friendly_tool_name(raw_name: str) -> str:
    """Turn ``mcp__eval__run_eval`` into ``run_eval`` and ``Bash`` into ``Shell``."""
    if raw_name.startswith("mcp__"):
        parts = raw_name.split("__", 2)
        return parts[2] if len(parts) == 3 else raw_name
    _ALIASES = {"Bash": "Shell", "StrReplaceBasedEditTool": "Edit"}
    return _ALIASES.get(raw_name, raw_name)


# Common truncation limits
_SHORT_LIMIT = 100   # For tool descriptions, commands
_DEFAULT_LIMIT = 200 # For most content (text, wrapup, console)
_TOOL_RESULT_LIMIT = 300  # For tool/MCP results (need more space for JSON errors)


def _truncate(text: str, limit: int = _DEFAULT_LIMIT, ellipsis: bool = False) -> str:
    """Truncate text, optionally adding ellipsis."""
    if not text or len(text) <= limit:
        return text
    if ellipsis:
        return text[:limit-3] + "..."
    return text[:limit]


def _first_line(text: str, limit: int = _SHORT_LIMIT) -> str:
    """Extract and truncate the first line of text."""
    if not text:
        return ""
    return text.split("\n")[0][:limit]


def _blocks_text(content) -> str:
    """Return *content* as text: a string as is, a list of content blocks as
    its text blocks that are not blank, joined by newlines (the Agent tool's
    ``tool_use_result`` holds one), anything else as ``""``."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = (str(part.get("text") or "") for part in content
                 if isinstance(part, dict) and part.get("type") == "text")
        return "\n".join(text for text in texts if text.strip())
    return ""


def extract_tool_description(event: dict, verbose: bool = False) -> str:
    """Return a human-readable description from an assistant tool_use event."""
    for block in _get_content_blocks(event):
        if block.get("type") != "tool_use":
            continue
        raw_name = block.get("name", "unknown")
        friendly = _friendly_tool_name(raw_name)
        inp = block.get("input", {})
        desc = inp.get("description", "")
        cmd = inp.get("command", "")
        if verbose:
            if desc and cmd:
                return f"{friendly}: {desc}\n       $ {cmd}"
            if desc:
                return f"{friendly}: {desc}"
            if cmd:
                return f"{friendly}: {cmd}"
        else:
            if desc and cmd:
                return f"{friendly}: {_truncate(desc, _SHORT_LIMIT)}\n       $ {_truncate(cmd, _SHORT_LIMIT)}"
            if desc:
                return f"{friendly}: {_truncate(desc, _SHORT_LIMIT)}"
            if cmd:
                return f"{friendly}: {_truncate(cmd, _SHORT_LIMIT)}"
        path = inp.get("path", "") or inp.get("file_path", "") or inp.get("solution_path", "")
        if path:
            return f"{friendly}: {path}"
        if inp:
            args_str = json.dumps(inp, separators=(",", ":"))
            if not verbose:
                args_str = _truncate(args_str, _SHORT_LIMIT, ellipsis=True)
            return f"{friendly}({args_str})"
        return friendly
    return "unknown"


def extract_tool_result_summary(event: dict, verbose: bool = False) -> str:
    """Return a result summary from a user tool_result event."""
    raw_content, is_error = _tool_result_blocks_text(event)
    tur = event.get("tool_use_result")
    if isinstance(tur, str) and ("Error" in tur or "error" in tur):
        is_error = True
    if not raw_content:
        raw_content = _tool_use_result_text(tur)
    return _render_tool_result(raw_content, is_error, verbose)


def _tool_result_blocks_text(event: dict) -> tuple[str, bool]:
    """The text of an event's tool_result blocks (a later block's text
    replaces an earlier one's) and whether any block is an error."""
    raw_content, is_error = "", False
    for block in _get_content_blocks(event):
        if block.get("type") != "tool_result":
            continue
        if block.get("is_error"):
            is_error = True
        raw_content = _tool_result_content_text(block.get("content", ""), raw_content)
    return raw_content, is_error


def _tool_result_content_text(content, current: str) -> str:
    """The text one tool_result block's *content* gives: a string as is; for
    a list, its first text part that is not blank, or else the tools it
    references; otherwise *current* unchanged."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return current
    text, tool_refs = current, []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and str(part.get("text") or "").strip():
            text = part["text"]
            break
        if part.get("type") == "tool_reference":
            tool_refs.append(part.get("tool_name", "?"))
    if not text and tool_refs:
        return "tools: " + ", ".join(tool_refs)
    return text


def _tool_use_result_text(tur) -> str:
    """The text of an event's ``tool_use_result``, used when its tool_result
    blocks have none: a string as is, a dict's ``structuredContent`` result
    or else its content, anything else ``""``."""
    if isinstance(tur, str):
        return tur
    if not isinstance(tur, dict):
        return ""
    sc = tur.get("structuredContent")
    if isinstance(sc, dict):
        return str(sc.get("result", ""))
    return _blocks_text(tur.get("content", ""))


def _render_tool_result(raw_content: str, is_error: bool, verbose: bool) -> str:
    """Format a tool result's text for the journal and console."""
    if not raw_content:
        return ""
    if verbose:
        if is_error:
            return "failed:\n" + raw_content.strip()
        return raw_content.strip()
    if is_error:
        lines = raw_content.strip().split("\n")
        last_meaningful = [l for l in lines if l.strip()][-3:]
        return "failed: " + " | ".join(l.strip()[:_SHORT_LIMIT] for l in last_meaningful)
    first_line = raw_content.split("\n")[0].strip()
    return _truncate(first_line, _SHORT_LIMIT, ellipsis=True)


def _is_tool_use_event(event: dict) -> bool:
    if event.get("type") != "assistant":
        return False
    return any(b.get("type") == "tool_use" for b in _get_content_blocks(event))



def _is_tool_result_event(event: dict) -> bool:
    if event.get("type") != "user":
        return False
    return "tool_use_result" in event or any(
        b.get("type") == "tool_result" for b in _get_content_blocks(event)
    )


# ---------------------------------------------------------------------------
# Journal formatting
# ---------------------------------------------------------------------------

_TS_FMT = "%Y-%m-%d %H:%M:%S"
_TS_BLANK = "                   "


def _json_timestamp(event: dict) -> str:
    ts_str = event.get("timestamp")
    if ts_str:
        try:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            return dt.strftime(_TS_FMT)
        except (ValueError, TypeError):
            pass
    ts_ms = event.get("timestamp_ms")
    if ts_ms:
        return datetime.fromtimestamp(ts_ms / 1000).strftime(_TS_FMT)
    return _TS_BLANK


def _dual_timestamp(event: dict) -> str:
    wall = datetime.now().strftime(_TS_FMT)
    jts = _json_timestamp(event)
    return f"[{wall}][{jts}]"


JOURNAL_HEADER = """\
# Claude Code Agent Journal
#
# Timestamps:
#   Column 1 [wall_clock] — when the stream processor logged this event
#   Column 2 [json_time]  — originator's timestamp (Claude for stdout, us for stdin)
#
# Stdin tags (what we send to Claude):
#   [CONTROL_REQ] — SDK handshake request
#   [PROMPT]      — initial task prompt
#   [WRAPUP]      — wrap-up prompt injected (time almost up)
#
# Stdout tags (what Claude sends back):
#   [CONTROL_RSP] — SDK handshake response
#   [INIT]        — session start: model, session id, connected MCP servers
#   [THINK]       — extended thinking. Two forms:
#                     * content: "(char count) first line summary" of a thinking block
#                     * heartbeat: "heartbeat ~N thinking tokens (+delta)" — a live
#                       token estimate streamed while the model reasons (cumulative
#                       ~N, this-tick +delta). Heartbeats precede the content line.
#   [MCP]         — MCP tool invocation (external tool provided via MCP server)
#   [TOOL]        — built-in tool invocation (Bash, Read, Edit, etc.)
#     →           — tool result returned to the model (indented under its [MCP]/[TOOL])
#   [TEXT]        — model's conversational text output
#   [DONE]        — session ended: duration, cost, turns, and final output (includes is_error=true if interrupted)
#   [COMPACT]         — context compaction (start + done with pre_tokens count)
#   [COMPACT_SUMMARY] — compaction summary injected (char count + first line)
#   [INTERRUPT]       — request interrupted (timeout or abort)
#   [RETRY]           — API retry (overload or transient error)
#   [TASK]            — subagent lifecycle (started, progress, notification)
#
# [UNKNOWN] — unrecognized event type (logged for future handling)
# [FORMAT_ERROR] — an event this journal could not format (the raw event is
#                  still in journal_stdout.jsonl or journal_stdin.jsonl)
#
# ---
"""


def _format_event(event: dict, verbose: bool = False) -> Optional[str]:
    """Format a single stream-json event as a human-readable journal line."""
    etype = event.get("type", "")
    subtype = event.get("subtype", "")
    ts = _dual_timestamp(event)

    journal_tag = event.get("_journal_tag")
    if journal_tag == "PROMPT":
        content = event.get("message", {}).get("content", "")
        divider = "=" * 60
        return f"{ts} [PROMPT]\n{divider}\n{content.strip()}\n{divider}"

    if journal_tag == "WRAPUP":
        content = event.get("message", {}).get("content", "")
        return f"{ts} [WRAPUP] {content if verbose else _truncate(content)}"

    if etype == "control_request":
        req_subtype = event.get("request", {}).get("subtype", "")
        return f"{ts} [CONTROL_REQ] subtype={req_subtype}"

    if etype == "control_response":
        rsp_subtype = event.get("response", {}).get("subtype", "")
        return f"{ts} [CONTROL_RSP] subtype={rsp_subtype}"

    if etype == "system" and subtype == "init":
        model = event.get("model", "")
        session = event.get("session_id", "")[:8]
        mcp = event.get("mcp_servers", [])
        mcp_str = ", ".join(s.get("name", "?") for s in mcp) if mcp else "none"
        return f"{ts} [INIT] model={model} session={session} mcp=[{mcp_str}]"

    if etype == "system" and subtype == "status":
        status = event.get("status")
        if status == "compacting":
            return f"{ts} [COMPACT] starting (context will be summarized)"
        return None

    if etype == "system" and subtype == "compact_boundary":
        meta = event.get("compact_metadata", {})
        trigger = meta.get("trigger", "?")
        pre_tokens = meta.get("pre_tokens", 0)
        return f"{ts} [COMPACT] done trigger={trigger} pre_tokens={pre_tokens:,}"

    if etype == "system" and subtype == "api_retry":
        return f"{ts} [RETRY] API retry"

    if etype == "system" and subtype == "thinking_tokens":
        # Live heartbeat streamed while the model reasons. estimated_tokens is
        # cumulative for the current thinking block; estimated_tokens_delta is
        # this tick. Rendered statelessly: one heartbeat event -> one line.
        total = event.get("estimated_tokens", 0)
        delta = event.get("estimated_tokens_delta", 0)
        return f"{ts} [THINK] heartbeat ~{total} thinking tokens (+{delta})"

    if etype == "system" and subtype == "task_started":
        desc = event.get("description", "")
        tid = event.get("task_id", "")[:12]
        return f"{ts} [TASK] started {_truncate(desc, _SHORT_LIMIT)!r} ({tid})"

    if etype == "system" and subtype == "task_progress":
        desc = event.get("description", "")
        usage = event.get("usage", {})
        tool = event.get("last_tool_name", "")
        tokens = usage.get("total_tokens", 0)
        tools = usage.get("tool_uses", 0)
        return f"{ts} [TASK] progress {_truncate(desc, _SHORT_LIMIT)!r} tool={tool} tokens={tokens} tools={tools}"

    if etype == "system" and subtype == "task_notification":
        status = event.get("status", "")
        usage = event.get("usage", {})
        tokens = usage.get("total_tokens", 0)
        tools = usage.get("tool_uses", 0)
        dur = usage.get("duration_ms", 0)
        return f"{ts} [TASK] {status} tokens={tokens} tools={tools} duration={dur}ms"

    if etype == "assistant":
        for block in _get_content_blocks(event):
            btype = block.get("type")
            if btype == "thinking":
                text = block.get("thinking", "")
                if verbose:
                    return f"{ts} [THINK] ({len(text)} chars)\n{text}"
                first_line = _first_line(text)
                return f"{ts} [THINK] ({len(text)} chars) {first_line}"
            if btype == "tool_use":
                name = block.get("name", "unknown")
                tag = "[MCP]" if name.startswith("mcp__") else "[TOOL]"
                desc = extract_tool_description(event, verbose=verbose)
                return f"{ts} {tag} {desc}"
            if btype == "text":
                text = block.get("text", "")
                return f"{ts} [TEXT] {text if verbose else _truncate(text)}"
        return None

    if etype == "user" and _is_tool_result_event(event):
        summary = extract_tool_result_summary(event, verbose=verbose)
        if not summary:
            return None
        if verbose:
            return f"{ts}   → {summary}"
        return f"{ts}   → {_truncate(summary, _TOOL_RESULT_LIMIT)}"

    if etype == "user":
        content = _get_content_blocks(event)
        text = ""
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                break
        if event.get("isSynthetic"):
            return f"{ts} [COMPACT_SUMMARY] ({len(text)} chars) {_first_line(text)}"
        if "interrupted" in text.lower():
            return f"{ts} [INTERRUPT] request interrupted"
        return None

    if etype == "result":
        is_err = event.get("is_error", False)
        duration = event.get("duration_ms", 0)
        cost = event.get("total_cost_usd", 0)
        turns = event.get("num_turns", 0)
        err_marker = " is_error=true" if is_err else ""
        result_text = event.get("result", "")
        if not verbose:
            result_text = _truncate(result_text)
        return f"{ts} [DONE] duration={duration}ms cost=${cost:.4f} turns={turns}{err_marker} | {result_text}"

    return f"{ts} [UNKNOWN] type={etype} subtype={subtype} keys={list(event.keys())}"


def _describe_error(event: dict, exc: Exception) -> str:
    """The event's type and the exception as one short ASCII line, which any
    console or journal file can take."""
    text = f"type={event.get('type')!r} {type(exc).__name__}: {exc}"
    return _truncate(text.encode("ascii", "backslashreplace").decode("ascii"))


def _format_error_line(event: dict, exc: Exception) -> str:
    """Journal line for an event :func:`_format_event` raised on. Uses only
    the wall clock, since the event's own timestamp may be what failed."""
    wall = datetime.now().strftime(_TS_FMT)
    return f"[{wall}][{_TS_BLANK}] [FORMAT_ERROR] {_describe_error(event, exc)}"


def _print_console_summary(event: dict, prefix: str) -> None:
    etype = event.get("type", "")
    if _is_tool_use_event(event):
        desc = extract_tool_description(event)
        print(f"{prefix}[tool] {desc}")
    elif _is_tool_result_event(event):
        summary = extract_tool_result_summary(event)
        if summary:
            print(f"{prefix}  → {_truncate(summary)}")
    elif etype == "result" and event.get("is_error"):
        print(f"{prefix}[error] {_truncate(event.get('result', ''))}")


# The stream processor's per-line steps. Display is guarded: the processor is
# the only thing that captures the result and closes stdin, so an event shape
# a formatter does not handle must not end it, or the session runs to its
# timeout and loses its result.

def _parse_event(raw_line: str) -> Optional[dict]:
    """The JSON object on *raw_line*, or ``None`` if it holds anything else."""
    try:
        event = json.loads(raw_line)
    except (ValueError, RecursionError):
        # ValueError covers JSONDecodeError and an over-long integer;
        # RecursionError is nesting too deep to decode.
        return None
    return event if isinstance(event, dict) else None


def _console_summary(event: dict, prefix: str) -> None:
    """:func:`_print_console_summary`, which must not raise: if it does, print
    a one-line note instead."""
    try:
        _print_console_summary(event, prefix)
    except Exception as e:
        try:
            print(f"{prefix}[display error] {_describe_error(event, e)}")
        except Exception:
            pass  # stdout itself is unusable; the journals keep the event


def _journal_text(event: dict, verbose: bool) -> Optional[str]:
    """:func:`_format_event`, or a ``[FORMAT_ERROR]`` line if it raises."""
    try:
        return _format_event(event, verbose=verbose)
    except Exception as e:
        return _format_error_line(event, e)


def _write_line(fh, line: str) -> None:
    """Append *line* to the journal file *fh*, if there is one."""
    if fh:
        fh.write(line + "\n")
        fh.flush()


def _sh_quote(s: str) -> str:
    """Shell-quote a string for safe embedding in sh -c commands."""
    return "'" + s.replace("'", "'\\''") + "'"


def _provider_env(provider: dict, route: str, entry: dict) -> dict[str, str]:
    """Non-secret environment for provider mode, keyed by variable name.

    Empty without a provider: the default path must set none of these.

    Every entry is load-bearing rather than tuning:

    - ``ANTHROPIC_DEFAULT_*_MODEL`` pin Claude Code's built-in background
      defaults, which are native names with no gateway route. Unpinned, session
      titling emits ``[claude-code:unrecognized_model]``. All three point at the
      main model's route, so ``models`` only needs the models a task names.
    - ``CLAUDE_CODE_MAX_CONTEXT_TOKENS`` is inert for Anthropic routes, which
      Claude Code normalizes back to a recognized ``claude-`` name, but
      load-bearing for every other route. Set unconditionally rather than
      branching on route shape.
    - ``CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS`` is required, not hygiene: some
      gateway routes reject Claude Code's ``clear_thinking`` context-management
      beta with a 400, and ``MAX_THINKING_TOKENS`` does not fix it.
    - ``CLAUDE_CODE_NO_MODEL_FALLBACK`` stops an overload retarget landing on an
      unmapped native name.
    """
    if not provider:
        return {}
    return {
        "ANTHROPIC_BASE_URL": provider["base_url"],
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": route,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": route,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": route,
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(entry["context_window"]),
        "CLAUDE_CODE_NO_MODEL_FALLBACK": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    }


def _build_claude_argv(
    *,
    permission_mode: str,
    mcp_config_path: str,
    access_level: str,
    model: str,
    effort: str,
    system_prompt: str,
    add_dirs: list[str],
    show_thinking_summaries: bool,
    quote,
    system_prompt_file: bool = True,
) -> list[str]:
    """Build the ``claude`` CLI argv list.

    Pure function (no I/O) so flag construction can be unit-tested without
    launching a process.  *quote* shell-quotes values that may be embedded in
    a ``sh -c`` command (identity for the host path).

    The permission flag is chosen from *permission_mode*:
      - ``"auto"`` (default) -> ``--permission-mode auto``
      - anything else (``"bypass"``) -> ``--dangerously-skip-permissions``

    ``--setting-sources user`` is always passed, so settings load only from
    the CLI's own config directory (a fresh one on host, the agent's empty
    home in a container). A ``.claude/settings.json`` in the working directory
    or a parent would otherwise apply, and an agent can write one into its
    own workspace: its ``apiKeyHelper`` outranks the token and its
    ``env.ANTHROPIC_BASE_URL`` sends the token elsewhere. It also stops the
    workspace's ``CLAUDE.md`` loading. ``--bare`` is never passed: it ignores
    ``CLAUDE_CODE_OAUTH_TOKEN``.
    """
    if permission_mode == "auto":
        parts = ["claude", "-p", "--permission-mode", "auto"]
    else:
        parts = ["claude", "-p", "--dangerously-skip-permissions"]
    parts.extend(["--setting-sources", "user"])
    # Load only the wrapper's MCP config, never user- or project-scope
    # servers.
    parts.append("--strict-mcp-config")
    if mcp_config_path:
        parts.extend(["--mcp-config", quote(mcp_config_path)])
    if access_level == "none":
        parts.extend(["--tools", quote("")])
    elif access_level == "read":
        # allowedTools grants permission; it does not remove other tools in
        # auto/bypass mode. Restrict the inventory as well as allowing reads.
        parts.extend(["--tools", quote("Read,Grep,Glob")])
        for tool in ("Read", "Grep", "Glob"):
            parts.extend(["--allowedTools", quote(tool)])
    if model:
        parts.extend(["--model", quote(model)])
    if effort:
        parts.extend(["--effort", effort])
    if system_prompt:
        if system_prompt_file:
            parts.extend(["--append-system-prompt-file", SYSTEM_PROMPT_FILE])
        else:
            parts.extend(["--append-system-prompt", quote(system_prompt)])
    for d in add_dirs:
        parts.extend(["--add-dir", quote(d)])
    if show_thinking_summaries:
        parts.extend(["--thinking-display", "summarized"])
    parts.extend([
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
    ])
    return parts


# ---------------------------------------------------------------------------
# ClaudeAgent — the main interface
# ---------------------------------------------------------------------------


class PermissionModeError(RuntimeError):
    """Raised when Claude Code fails to enter the requested permission mode."""


class ClaudeAgent:
    """A Claude Code agent session with bidirectional stream-json I/O.

    Manages the Claude Code CLI process, stdin/stdout pipes, stream
    processing, and journal logging. Supports both host and container
    execution.

    Reads all settings from the *config* dict:

    - ``config["label"]``, ``config["log_dir"]``, ``config["verbose"]``
    - ``config["timeout"]``, ``config["system_prompt"]``
    - ``config["model"]["name"]`` → ``--model``
    - ``config["model"]["effort"]`` → ``--effort``
    - ``config["model"]["max_thinking_tokens"]``, ``config["model"]["max_output_tokens"]``
    - ``config["model"]["show_thinking_summaries"]`` (default ``True``): when
      set, passes ``--thinking-display summarized`` so the API returns plain-
      text thinking summaries instead of the new ``"omitted"`` default on Opus
      4.7 (and to bypass the CLI's redact-thinking beta header on 4.6). The
      flag is hidden from ``claude --help`` but is the CLI's first-class knob
      for the API's ``thinking.display`` field.
    - ``config["model"]["access_level"]`` (``"none"``/``"read"``/``"full"``)
      → ``--tools ""`` / read-only tool inventory / no restriction
    - ``config["model"]["permission_mode"]`` (``"auto"`` (default) / ``"bypass"``):
      ``"auto"`` launches with ``--permission-mode auto``; ``"bypass"``
      launches with ``--dangerously-skip-permissions``. If the CLI reports a
      mode other than ``auto`` or ``bypassPermissions`` within 5 seconds of
      the first message, :meth:`send_message` restarts the session up to
      five times and then raises :class:`PermissionModeError`.
    - ``config["add_dirs"]`` → ``--add-dir``
    - ``config["mcp_server"]`` → copied to workdir, ``mcp.json`` auto-generated;
      ``--strict-mcp-config`` is always passed, so no other MCP servers load
    - ``config["model"]["token_file"]`` → read at each launch and passed as
      ``CLAUDE_CODE_OAUTH_TOKEN`` (without ``model.provider``)

    Runtime values come from *container* (or *workspace_dir* for host-only).
    A host run gets a fresh ``CLAUDE_CONFIG_DIR`` and an allowlisted
    environment (:mod:`agent_wrappers.host`) plus *env_vars*.
    """

    def __init__(
        self,
        config: dict,
        container: Optional["ContainerInfo"] = None,
        workspace_dir: Optional[str] = None,
        env_vars: Optional[dict[str, str]] = None,
    ):
        from agent_wrappers.container import (  # noqa: F811
            ContainerInfo,
            reject_credential_env_vars,
        )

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
        # Resolved here rather than in _launch so _build_claude_argv stays pure
        # and the config dict written to agent_config.json keeps the native name.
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
        self._env_vars = dict(env_vars or {})
        self._config_dir = None
        self._model = self._provider_route or model_opts.get("name", "")
        # Claude Code owns --effort on Anthropic routes, so most entries state
        # no set and the request goes through untouched. A non-Anthropic route
        # reached through Claude Code does validate it -- some reject low and
        # medium outright -- so where an entry names its set, snap into it
        # rather than letting the turn 400.
        self._effort = resolve_effort(
            model_opts.get("effort", ""),
            (self._provider_entry or {}).get("efforts"),
        )
        self._max_thinking_tokens = model_opts.get("max_thinking_tokens", 0)
        self._max_output_tokens = model_opts.get("max_output_tokens", 0)
        self._show_thinking_summaries = model_opts.get("show_thinking_summaries", True)
        self._access_level = model_opts.get("access_level", "full")
        self._requested_permission_mode = model_opts.get("permission_mode", "auto")
        self._add_dirs = config.get("add_dirs") or []
        self._mcp_server = config.get("mcp_server", "")
        self._mcp_config_path_override = config.get("mcp_config_path", "")

        self._result_text: Optional[str] = None
        self._cost_usd: Optional[float] = None
        self._duration_ms: Optional[int] = None
        self._num_turns: Optional[int] = None
        self._is_error: Optional[bool] = None
        self._stderr_output: Optional[str] = None
        self._timed_out: bool = False
        self._perm_mode_verified: bool = False
        self._wrapup_timer: Optional[threading.Timer] = None

        if self._system_prompt and not self._workspace_dir:
            raise ValueError("workspace_dir (or container) is required when system_prompt is set")

        self._system_prompt = with_access_notice(self._system_prompt, self._access_level)
        self._mcp_config_path = ""
        self._prepare_workspace_files()

        try:
            self._start_session()
        except BaseException:
            # A CLI that started but never finished the handshake still holds
            # the token; stop it before removing the directory it writes into.
            if getattr(self, "_proc", None) is not None:
                self._teardown_session()
            self._close_config_dir()
            raise

    # -- Session lifecycle ---------------------------------------------------

    def _start_session(self) -> None:
        """Launch claude, send the init handshake, start the stream processor."""
        self._permission_mode: Optional[str] = None
        self._perm_status_event = threading.Event()
        self._perm_status_received = False
        self._init_event = threading.Event()
        self._stream_error: Optional[BaseException] = None
        self._result_text = None
        self._cost_usd = None
        self._duration_ms = None
        self._num_turns = None
        self._is_error = None

        self._proc = self._launch()
        self._start_time = time.monotonic()

        read_fd, self._stdin_pipe_write = os.pipe()
        # This file owns the read end from here on. Only it closes the
        # descriptor: closing the bare number as well would let the file
        # close it again later, by when something else may hold that number.
        self._stdin_pipe_file = os.fdopen(read_fd, "r")

        self._send_json({
            "type": "control_request",
            "request": {
                "subtype": "initialize",
                "request_id": "init_1",
                "hooks": {},
                "sdk_mcp_servers": [],
            },
        })

        self._reader = threading.Thread(
            target=self._run_stream_processor,
            daemon=True,
        )
        self._reader.start()

        if not self._init_event.wait(timeout=30):
            raise RuntimeError(
                "Claude Code did not respond to initialize within 30s"
            )
        if self._stream_error is not None:
            raise RuntimeError(
                f"The Claude stream processor failed: {self._stream_error!r}"
            ) from self._stream_error

    def _teardown_session(self) -> None:
        """Clean up a failed session. Order avoids blocking the stdin reader.

        Tolerates a session that failed partway through starting.
        """
        try:
            os.close(getattr(self, "_stdin_pipe_write", -1))
            self._stdin_pipe_write = -1
        except OSError:
            pass

        if self._container_name:
            try:
                subprocess.run(
                    ["docker", "exec", self._container_name,
                     "pkill", "-f", "claude"],
                    capture_output=True, timeout=5,
                )
            except Exception:
                pass

        try:
            self._proc.kill()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

        if getattr(self, "_reader", None) is not None:
            self._reader.join(timeout=5)

        pipe_file = getattr(self, "_stdin_pipe_file", None)
        if pipe_file is not None:
            pipe_file.close()

        if self._container_name:
            try:
                home = self._exec_home or "/root"
                subprocess.run(
                    ["docker", "exec", self._container_name,
                     "rm", "-rf", f"{home}/.claude", f"{home}/.claude.json"],
                    capture_output=True, timeout=5,
                )
            except Exception:
                pass
        # A host relaunch gets a fresh directory from _launch.
        self._close_config_dir()

    def _close_config_dir(self) -> None:
        """Remove the host run's config directory, if one is open."""
        if self._config_dir is not None:
            self._config_dir.cleanup()
            self._config_dir = None

    # -- Workspace file setup -----------------------------------------------

    def _prepare_workspace_files(self) -> None:
        """Write system_prompt.txt and MCP files to the workdir before launch."""
        if self._log_dir:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            (self._log_dir / "agent_config.json").write_text(
                redact(json.dumps(self._config, indent=2, default=str),
                       *self._journal_secrets),
                encoding="utf-8",
            )
            # agent_config.json holds the provider's name; this holds what it
            # resolved to, so the run stays readable after the provider file
            # changes. No-op on the first-party path.
            write_resolution_record(
                self._log_dir, self._provider, self._provider_route,
                self._provider_entry, self._effort,
            )

        if self._system_prompt:
            self._write_to_workdir(SYSTEM_PROMPT_FILE, self._system_prompt)
            # Keep a copy in log_dir so the prompt is preserved alongside
            # journal output even if the workspace is cleaned up later.
            # Skip when log_dir is the same as the workdir (already written).
            if self._log_dir and (
                not self._host_workdir or self._log_dir != Path(self._host_workdir)
            ):
                self._log_dir.mkdir(parents=True, exist_ok=True)
                (self._log_dir / SYSTEM_PROMPT_FILE).write_text(
                    redact(self._system_prompt, *self._journal_secrets),
                    encoding="utf-8",
                )

        if self._mcp_server:
            host_script = Path(self._mcp_server)
            if not host_script.exists():
                raise FileNotFoundError(
                    f"MCP server script not found: {self._mcp_server}"
                )
            script_content = host_script.read_text(encoding="utf-8")
            self._write_to_workdir("mcp_server.py", script_content)

            mcp_json = json.dumps({
                "mcpServers": {
                    "tools": {
                        "command": "python3",
                        "args": ["mcp_server.py"],
                    }
                }
            }, indent=2)
            self._write_to_workdir("mcp.json", mcp_json)
            self._mcp_config_path = "mcp.json"
        elif self._mcp_config_path_override:
            self._mcp_config_path = self._mcp_config_path_override

    def _write_to_workdir(self, filename: str, content: str) -> None:
        """Write a file to the workspace via the host-side bind mount path."""
        if self._host_workdir:
            host_path = Path(self._host_workdir) / filename
            host_path.parent.mkdir(parents=True, exist_ok=True)
            host_path.write_text(content, encoding="utf-8")

    # -- Public API ---------------------------------------------------------

    def send_message(self, content: str, tag: str = "PROMPT") -> None:
        """Send a user message to the agent. *tag* controls journal formatting.

        On the first call, waits up to 5 seconds for Claude Code to report a
        ``permissionMode`` other than ``auto`` or ``bypassPermissions`` (for
        example ``default``).  If it does, tears down the session, starts a
        fresh one and resends the message.  If the mode is still wrong after
        the fifth restart, raises :class:`PermissionModeError`.
        """
        self._send_json({
            "type": "user",
            "message": {"role": "user", "content": content},
            "_journal_tag": tag,
        })

        # Only check on the first message.  Once verified, all
        # subsequent calls (including wrapup) skip straight through.
        if self._perm_mode_verified:
            return

        # Claude Code has a bug where --permission-mode auto is
        # silently dropped ~6% of the time.  When this happens,
        # a system/status event with permissionMode="default" is
        # emitted shortly after the first user message.  Passing
        # sessions never emit this event.  We wait up to 5 seconds
        # for it: if it doesn't arrive, the mode held and we
        # proceed.  If it does, we tear down, clean the container
        # state, and retry with a fresh session.
        _PERM_MODE_RETRIES = 5
        for attempt in range(_PERM_MODE_RETRIES + 1):
            self._perm_status_event.wait(timeout=5)

            if not self._perm_status_received:
                # No override arrived -- the requested mode held.
                self._perm_mode_verified = True
                return

            print(f"    [{self._label}] permissionMode overridden to "
                  f"{self._permission_mode!r}, retrying "
                  f"({attempt + 1}/{_PERM_MODE_RETRIES})...")
            if attempt >= _PERM_MODE_RETRIES:
                raise PermissionModeError(
                    f"permissionMode={self._permission_mode!r} "
                    f"after {_PERM_MODE_RETRIES} retries"
                )
            try:
                self._teardown_session()
                self._start_session()
            except Exception as e:
                # Nothing usable is left to continue with, and a token file
                # that went bad must surface as the FileNotFoundError it is. A
                # relaunched CLI that never finished its handshake still holds
                # the token, so stop it too (this also closes its directory).
                print(f"    [{self._label}] relaunch failed: {e}")
                self._teardown_session()
                raise
            self._send_json({
                "type": "user",
                "message": {"role": "user", "content": content},
                "_journal_tag": tag,
            })

    def schedule_wrapup(self, delay: float, content: str) -> None:
        """Schedule a wrapup message to be injected after *delay* seconds."""
        self._wrapup_timer = threading.Timer(
            delay, self._fire_wrapup, args=[content],
        )
        self._wrapup_timer.daemon = True
        self._wrapup_timer.start()

    def wait(self) -> None:
        """Wait for the agent to finish.  Handles the full shutdown sequence."""
        if self._timeout is not None:
            elapsed = time.monotonic() - self._start_time
            remaining = max(0, self._timeout - elapsed)
        else:
            remaining = None
        try:
            self._proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            self._timed_out = True
            if self._container_name:
                subprocess.run(
                    ["docker", "exec", self._container_name, "pkill", "-INT", "-f", "claude"],
                    capture_output=True, timeout=5,
                )
            else:
                self._proc.send_signal(signal.SIGINT)
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        try:
            self._stderr_output = redact(
                self._proc.stderr.read(), *self._journal_secrets,
            )
        except Exception:
            self._stderr_output = None
        if self._wrapup_timer is not None:
            self._wrapup_timer.cancel()
        if self._stdin_pipe_write >= 0:
            os.close(self._stdin_pipe_write)
            self._stdin_pipe_write = -1
        if self._reader is not None:
            self._reader.join(timeout=5)
        self._stdin_pipe_file.close()
        self._close_config_dir()

    @property
    def result(self) -> Optional[str]:
        """Final text result.  ``None`` until the session completes."""
        return self._result_text

    @property
    def returncode(self) -> Optional[int]:
        """Process exit code.  ``None`` until the process exits."""
        return self._proc.returncode

    @property
    def stderr(self) -> Optional[str]:
        """Captured stderr output.  Available after :meth:`wait` completes."""
        return self._stderr_output

    @property
    def timed_out(self) -> bool:
        """Whether the process was killed due to timeout."""
        return self._timed_out

    @property
    def permission_mode(self) -> Optional[str]:
        """The permissionMode Claude Code reported when it was neither
        ``auto`` nor ``bypassPermissions``, or ``None``."""
        return self._permission_mode

    @property
    def cost_usd(self) -> Optional[float]:
        """Total API cost in USD.  ``None`` until the session completes."""
        return self._cost_usd

    @property
    def duration_ms(self) -> Optional[int]:
        """Session duration in milliseconds.  ``None`` until the session completes."""
        return self._duration_ms

    @property
    def num_turns(self) -> Optional[int]:
        """Number of agent turns.  ``None`` until the session completes."""
        return self._num_turns

    # -- Private implementation ---------------------------------------------

    def _fire_wrapup(self, content: str) -> None:
        try:
            self.send_message(content, tag="WRAPUP")
        except Exception as e:
            is_closed = isinstance(e, BrokenPipeError) or (
                isinstance(e, ValueError) and "closed file" in str(e)
            )
            if not is_closed:
                print(f"    [{self._label}] wrapup failed: {e}")

    def _send_json(self, obj: dict) -> None:
        """Write a JSON message to Claude's stdin and the logging pipe."""
        tag = obj.pop("_journal_tag", None)
        line = json.dumps(obj) + "\n"

        self._proc.stdin.write(line)
        self._proc.stdin.flush()

        if self._stdin_pipe_write >= 0:
            if tag:
                obj["_journal_tag"] = tag
            obj["timestamp"] = datetime.now().isoformat()
            pipe_line = json.dumps(obj) + "\n"
            os.write(self._stdin_pipe_write, pipe_line.encode())

    def _launch(self) -> subprocess.Popen:
        """Launch the Claude Code process (host or container)."""
        quote = _sh_quote if self._container_name else lambda s: s

        parts = _build_claude_argv(
            permission_mode=self._requested_permission_mode,
            mcp_config_path=self._mcp_config_path,
            access_level=self._access_level,
            model=self._model,
            effort=self._effort,
            system_prompt=self._system_prompt,
            add_dirs=self._add_dirs,
            show_thinking_summaries=self._show_thinking_summaries,
            quote=quote,
            system_prompt_file=bool(self._workspace_dir),
        )

        provider_env = _provider_env(
            self._provider, self._provider_route, self._provider_entry,
        )
        # The token file is read per launch, so a relaunch picks up a replaced
        # file, and no copy of the token is kept. The value is only set in the
        # new process's environment.
        if self._provider:
            require_resolved_provider_key(self._provider)
            credential = {"ANTHROPIC_AUTH_TOKEN": os.environ[self._provider["api_key_env"]]}
        else:
            credential = {CLAUDE.credential_env: _read_token(self._config, backend=CLAUDE.name)}

        if self._container_name:
            from agent_wrappers.container import exec_env

            exec_flags, exec_environment = exec_env(credential)
            export_parts = []
            if self._max_thinking_tokens > 0 or self._max_output_tokens > 0:
                export_parts.append("export CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING=1")
            if self._max_thinking_tokens > 0:
                export_parts.append(f"export MAX_THINKING_TOKENS={self._max_thinking_tokens}")
            if self._max_output_tokens > 0:
                export_parts.append(f"export CLAUDE_CODE_MAX_OUTPUT_TOKENS={self._max_output_tokens}")
            for key, value in provider_env.items():
                export_parts.append(f"export {key}={_sh_quote(value)}")
            claude_cmd = " ".join(parts)
            if export_parts:
                inner_cmd = " && ".join(export_parts) + " && exec " + claude_cmd
            else:
                inner_cmd = "exec " + claude_cmd
            cmd = ["docker", "exec", "-i", *exec_flags]
            if self._exec_user:
                cmd.extend(["-u", self._exec_user])
            if self._exec_home:
                cmd.extend(["-e", f"HOME={self._exec_home}"])
            if self._workspace_dir:
                cmd.extend(["-w", self._workspace_dir])
            cmd.extend([self._container_name, "sh", "-c", inner_cmd])
            return subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                env=exec_environment,
            )
        else:
            variables: dict[str, str] = {}
            if self._max_thinking_tokens > 0 or self._max_output_tokens > 0:
                variables["CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING"] = "1"
            if self._max_thinking_tokens > 0:
                variables["MAX_THINKING_TOKENS"] = str(self._max_thinking_tokens)
            if self._max_output_tokens > 0:
                variables["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self._max_output_tokens)
            variables.update(provider_env)
            variables.update(credential)
            self._close_config_dir()
            self._config_dir = new_config_dir()
            variables["CLAUDE_CONFIG_DIR"] = self._config_dir.name
            try:
                return subprocess.Popen(
                    parts,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    cwd=self._workspace_dir,
                    # The caller's variables first, so the library's win.
                    env=host_env({**self._env_vars, **variables}),
                )
            except BaseException:
                self._close_config_dir()
                raise

    def _run_stream_processor(self) -> None:
        """Drain the stdout + stdin queues, write journal files, capture result.

        However this thread ends, it closes the CLI's stdin and releases
        :meth:`_start_session`'s handshake wait. An error it cannot handle,
        such as a journal write on a full disk, then ends the session at once
        instead of leaving it to run to its timeout.
        """
        # A relaunch replaces self._proc and self._init_event; this thread
        # must only ever close and release its own session's.
        proc, init_event = self._proc, self._init_event
        try:
            self._drain_streams()
        except BaseException as e:
            if self._init_event is init_event:  # not replaced by a relaunch
                self._stream_error = e
            raise
        finally:
            init_event.set()
            try:
                proc.stdin.close()
            except OSError:
                pass

    def _drain_streams(self) -> None:
        """Hand every stdout and stdin line to :meth:`_handle_line` until
        both streams end."""
        q: queue.Queue = queue.Queue()

        stdout_reader = JSONLReader(self._proc.stdout, q, "stdout")
        stdout_reader.start()

        stdin_reader = JSONLReader(self._stdin_pipe_file, q, "stdin")
        stdin_reader.start()

        with self._open_journals() as journals:
            sentinels_received = 0
            while sentinels_received < 2:
                tag, raw_line = q.get()
                if raw_line is None:
                    sentinels_received += 1
                else:
                    self._handle_line(tag, raw_line, journals)

    @contextlib.contextmanager
    def _open_journals(self):
        """Yield the stdout, stdin and text journal files (all ``None``
        without a log_dir) and close them afterwards."""
        if self._log_dir is None:
            yield None, None, None
            return
        self._log_dir.mkdir(parents=True, exist_ok=True)
        # A lone surrogate (a \ud83d escape from an emoji cut in half)
        # cannot be encoded as UTF-8; journal.txt writes it escaped rather
        # than fail. The .jsonl files are safe: raw lines keep the escape
        # as text.
        with (
            open(self._log_dir / "journal_stdout.jsonl", "w", encoding="utf-8") as stdout_fh,
            open(self._log_dir / "journal_stdin.jsonl", "w", encoding="utf-8") as stdin_fh,
            open(self._log_dir / JOURNAL_FILE, "w", encoding="utf-8",
                 errors="backslashreplace") as txt_fh,
        ):
            txt_fh.write(JOURNAL_HEADER)
            txt_fh.flush()
            yield stdout_fh, stdin_fh, txt_fh

    def _handle_line(self, tag: str, raw_line: str, journals) -> None:
        """Journal one stdout or stdin line and act on the event it holds."""
        stdout_fh, stdin_fh, txt_fh = journals
        # The single point every line passes through. Redacting here
        # rather than at the writes covers all three journal files, the
        # parsed event that feeds the console summary, and anything
        # derived from the journals.
        raw_line = redact(raw_line, *self._journal_secrets)
        event = _parse_event(raw_line)
        if event is None:
            return
        if tag == "stdout":
            _write_line(stdout_fh, raw_line)
            _console_summary(event, f"    [{self._label}]")
            self._capture_state(event)
        elif tag == "stdin":
            _write_line(stdin_fh, raw_line)
        if txt_fh:
            formatted = _journal_text(event, self._verbose)
            if formatted:
                _write_line(txt_fh, formatted)

    def _capture_state(self, event: dict) -> None:
        """Act on a stdout event: the handshake, the permission mode, the result."""
        etype = event.get("type")
        if etype == "control_response":
            # Unblock _start_session() once Claude responds to the SDK
            # handshake.
            self._init_event.set()
        elif etype == "system":
            # Detect permission mode problems.  The CLI
            # reports permissionMode on system events:
            #   "bypassPermissions" — --dangerously-skip-permissions accepted
            #   "auto" — --permission-mode auto accepted
            #   "default" — neither flag was honored (failure)
            perm = event.get("permissionMode")
            if perm and perm not in ("auto", "bypassPermissions"):
                self._permission_mode = perm
                self._perm_status_received = True
                self._perm_status_event.set()
        elif etype == "result":
            self._result_text = event.get("result", "")
            self._cost_usd = event.get("total_cost_usd", 0.0)
            self._duration_ms = event.get("duration_ms", 0)
            self._num_turns = event.get("num_turns", 0)
            self._is_error = event.get("is_error", False)
            try:
                self._proc.stdin.close()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Container management — Claude-specific Docker operations
# ---------------------------------------------------------------------------

_DEFAULT_IMAGE = CLAUDE.default_image


def create_claude_container(
    config: dict,
    name: Optional[str] = None,
    env_vars: Optional[dict[str, str]] = None,
) -> "ContainerInfo":
    """Create and start a Docker container for a Claude Code agent.

    Reads ``config["container"]`` for mounts, GPU, memory, image, and
    workdir settings.  Provisions a non-root agent user.  Nothing is written
    into the container: without ``model.provider`` each launch sets the token
    as ``CLAUDE_CODE_OAUTH_TOKEN`` in the environment of a value-less
    ``docker exec -e``; with one, it sets the provider key as
    ``ANTHROPIC_AUTH_TOKEN`` the same way.

    Returns a :class:`~agent_wrappers.container.ContainerInfo`.

    Raises:
        TokenFileError: If no ``model.provider`` is named and
            ``model.token_file`` fails the metadata check.
        ValueError: If ``model.provider`` is named and its key is unset or
            empty, or if workdir is not under any configured mount.
    """
    from agent_wrappers.container import start_container

    require_provider_key(config)
    # Checked now so a bad file fails before a container exists. Only the
    # file's metadata; each launch reads the token.
    issue = token_file_issue(config, backend="claude")
    if issue:
        raise TokenFileError(issue)

    return start_container(
        config, name=name, env_vars=env_vars,
        default_image=_DEFAULT_IMAGE,
    )


def remove_claude_container(name: str, timeout: int = 30) -> None:
    """Compatibility alias for the shared container cleanup."""
    from agent_wrappers.container import remove_container

    remove_container(name, timeout=timeout)


def container_write_file(
    name: str, container_path: str, content: str,
    owner_uid: Optional[str] = None,
) -> None:
    """Write content to a file inside a running container via ``docker exec``.

    Content goes over stdin, not in a heredoc on the command line, where it
    would be visible to ``ps`` inside the container and to ``docker inspect``
    outside it.

    If *owner_uid* is provided, the file is chowned to that uid after writing
    so the agent process can modify it.
    """
    from agent_wrappers.container import exec_or_raise

    parent = str(Path(container_path).parent)
    exec_or_raise(
        ["docker", "exec", name, "mkdir", "-p", parent],
        what=f"creating {parent}",
    )
    exec_or_raise(
        ["docker", "exec", "-i", name,
         "sh", "-c", f"cat > {_sh_quote(container_path)}"],
        what=f"writing {container_path}", stdin_text=content,
    )
    if owner_uid:
        exec_or_raise(
            ["docker", "exec", name,
             "chown", f"{owner_uid}:{owner_uid}", container_path],
            what=f"chowning {container_path}",
        )


def container_exec(
    name: str, cmd: list[str], **kwargs,
) -> subprocess.CompletedProcess:
    """Run a command inside a container via ``docker exec``."""
    return subprocess.run(
        ["docker", "exec", name, *cmd],
        **kwargs,
    )
