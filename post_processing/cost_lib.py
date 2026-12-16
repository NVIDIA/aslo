#!/usr/bin/env python3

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

"""Shared accounting for recorded Claude and Codex agent journals."""

import json
import math
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

LITELLM_PRICING_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
# Per-user cache: a fixed /tmp path could be pre-created by another local user.
CACHE_FILE = (Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
              / "aslo" / "litellm_pricing.json")
CACHE_TTL_SECONDS = 86400
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "cache_creation_tokens",
                "output_tokens", "reasoning_tokens")


@dataclass
class AgentUsage:
    path: str
    backend: str
    model: str
    role: str
    generation: str
    agent_id: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    computed_cost: Optional[float] = None
    reported_cost: Optional[float] = None
    selected_cost: Optional[float] = None
    cost_source: str = "unknown"
    complete: bool = False
    components: list[dict] = field(default_factory=list)
    started_at: Optional[str] = None
    ended_at: Optional[str] = None


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return value
    return None


def fetch_pricing() -> dict:
    """Use a cached price table; never substitute another model's rates."""
    cached = {}
    try:
        cached = json.loads(CACHE_FILE.read_text())
        if not isinstance(cached, dict):
            cached = {}
        if cached and time.time() - CACHE_FILE.stat().st_mtime < CACHE_TTL_SECONDS:
            return cached
    except (OSError, ValueError):
        pass
    try:
        with urllib.request.urlopen(LITELLM_PRICING_URL, timeout=30) as resp:
            data = json.loads(resp.read())
        if not isinstance(data, dict):
            raise ValueError("pricing response is not an object")
        try:
            CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            CACHE_FILE.write_text(json.dumps(data))
        except OSError as exc:
            print(f"Warning: could not cache pricing: {exc}", file=sys.stderr)
        return data
    except Exception as exc:
        print(f"Warning: could not refresh pricing ({exc}); "
              f"{'using cached rates' if cached else 'estimates unavailable'}", file=sys.stderr)
        return cached


def get_model_pricing(pricing_data: dict, model_name: str) -> dict:
    base = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model_name)
    rates = pricing_data.get(model_name, pricing_data.get(base, {}))
    return rates if isinstance(rates, dict) else {}


def compute_cost(usage: AgentUsage, pricing: dict) -> Optional[float]:
    """Base-rate token estimate. Reasoning is already part of output tokens."""
    input_tokens = usage.input_tokens
    if usage.backend == "codex":
        input_tokens -= usage.cached_input_tokens + usage.cache_creation_tokens
    elif usage.backend != "claude":
        return None
    charges = (
        (input_tokens, "input_cost_per_token"),
        (usage.cached_input_tokens, "cache_read_input_token_cost"),
        (usage.cache_creation_tokens, "cache_creation_input_token_cost"),
        (usage.output_tokens, "output_cost_per_token"),
    )
    total = 0.0
    for count, key in charges:
        if _number(count) is None:
            return None
        if not count:
            continue
        rate = _number(pricing.get(key))
        if rate is None:
            return None
        total += count * rate
    return total


def classify_agent(dirpath: str) -> tuple[str, str, str]:
    name = os.path.basename(dirpath)
    # A startup preflight (_start_) is overhead; the check at the end of
    # generation NN (_genNN_) belongs to that generation.
    if name.startswith("_manager_preflight_"):
        match = re.match(r"_manager_preflight_(gen\d+)_", name)
        return "manager_preflight", match[1] if match else "overhead", name
    if name.startswith("_manager_") and "baseline" in name:
        return "manager_baseline", "overhead", name
    match = re.fullmatch(r"_manager_(\w+)_(gen\d+)(?:-\d+)?(?:_m\d+)?(?:_retry\d+)?", name)
    if match:
        return f"manager_{match[1]}", match[2], name
    match = re.fullmatch(r"(gen\d+)-\d+", name)
    if match:
        return "worker", match[1], name
    return "unknown", "overhead", name


def _events(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event


def _tokens(data: dict, backend: str) -> tuple[dict, bool]:
    if backend == "codex":
        names = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
                 "output_tokens", "reasoning_output_tokens")
        required = ("input_tokens", "output_tokens")
    else:
        names = ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens",
                 "outputTokens", "thinkingTokens")
        if "inputTokens" not in data:
            names = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
                     "output_tokens", "thinking_tokens")
        required = (names[0], names[3])
    valid = all(key in data for key in required)
    tokens = {}
    for target, source in zip(TOKEN_FIELDS, names):
        value = data.get(source, 0)
        if _number(value) is None or int(value) != value:
            valid = False
            value = 0
        tokens[target] = value
    return tokens, valid


def _component(model, data, backend, reported=None):
    tokens, valid = _tokens(data, backend)
    return {"model": model, "tokens": tokens, "usage_complete": valid,
            "reported_cost": _number(reported)}


def _claude_components(path, model):
    # Results are cumulative within a session, including error results.
    sessions = {}
    pending = set()
    for event in _events(path):
        session = event.get("session_id") or "session"
        kind = event.get("type")
        if kind == "result":
            sessions.setdefault(session, []).append(event)
            pending.discard(session)
        elif kind in ("assistant", "user", "stream_event") or (
                kind == "system" and event.get("subtype") == "init"):
            pending.add(session)
    components = []
    for history in sessions.values():
        # Reported cost and modelUsage are cumulative; top-level usage is
        # per turn. Keep the latest cumulative snapshot and add usage only
        # from subsequent results that lack a cumulative snapshot.
        anchor = next((i for i in range(len(history) - 1, -1, -1)
                       if _number(history[i].get("total_cost_usd")) is not None
                       or history[i].get("modelUsage")), None)
        tail = history if anchor is None else history[anchor + 1:]
        components.extend(_component(model, event.get("usage") or {}, "claude")
                          for event in tail)
        if anchor is None:
            continue
        event = history[anchor]
        models = event.get("modelUsage") or {}
        parts = [_component(name, data, "claude", data.get("costUSD"))
                 for name, data in models.items() if isinstance(data, dict)]
        reported = _number(event.get("total_cost_usd"))
        if reported is not None:
            parts_total = sum(p["reported_cost"] or 0 for p in parts)
            if parts and all(p["reported_cost"] is not None for p in parts) and math.isclose(
                    parts_total, reported, rel_tol=1e-9, abs_tol=1e-9):
                components.extend(parts)
            else:
                # The session total is authoritative. Do not attribute a
                # multi-model discrepancy to the configured model alone.
                label = next(iter(models)) if len(models) == 1 else model
                if len(models) > 1:
                    label = "unallocated session (" + ", ".join(sorted(models)) + ")"
                part = _component(label, event.get("usage") or {}, "claude", reported)
                if parts:
                    part["tokens"] = {key: sum(p["tokens"][key] for p in parts)
                                      for key in TOKEN_FIELDS}
                components.append(part)
        elif parts:
            components.extend(parts)
        else:
            components.append(_component(model, event.get("usage") or {}, "claude"))
    # A prior cumulative result does not cover an interrupted follow-up turn
    # or a different session that never produced its own result.
    components.extend(_component(model, {}, "claude") for _ in pending)
    return components


def _codex_components(path, model):
    components = []
    seen = set()
    thread_id = None
    pending = False
    for event in _events(path):
        kind = event.get("type")
        if kind == "thread.started":
            thread_id = event.get("thread_id")
        elif kind == "turn.started":
            pending = True
        elif kind == "turn.completed":
            pending = False
            # Equal usage values do not identify duplicate turns.
            identity = event.get("turn_id") or event.get("id")
            if identity is not None:
                key = (thread_id, identity)
                if key in seen:
                    continue
                seen.add(key)
            components.append(_component(event.get("model") or model,
                                         event.get("usage") or {}, "codex"))
        elif kind == "turn.failed":
            pending = False
            components.append(_component(model, event.get("usage") or {}, "codex"))
    if pending:
        components.append(_component(model, {}, "codex"))
    return components


def _journal_times(directory):
    start = end = None
    try:
        with (Path(directory) / "journal.txt").open(encoding="utf-8") as stream:
            for line in stream:
                match = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]", line)
                if match:
                    start = start or match[1]
                    end = match[1]
    except OSError:
        pass
    return start, end


def parse_workspace(workspace_dir: str) -> Optional[AgentUsage]:
    directory = Path(workspace_dir)
    journal = directory / "journal_stdout.jsonl"
    if not journal.is_file():
        return None
    try:
        config = json.loads((directory / "agent_config.json").read_text())
        model = config.get("model") or {}
    except (OSError, ValueError):
        model = {}
    backend = model.get("backend", "unknown")
    name = model.get("name", "unknown")
    role, generation, agent_id = classify_agent(workspace_dir)
    usage = AgentUsage(workspace_dir, backend, name, role, generation, agent_id)
    if backend == "claude":
        usage.components = _claude_components(journal, name)
    elif backend == "codex":
        usage.components = _codex_components(journal, name)
    if not usage.components:
        usage.components = [_component(name, {}, backend)]
    for key in TOKEN_FIELDS:
        setattr(usage, key, sum(p["tokens"][key] for p in usage.components))
    if all(p["reported_cost"] is not None for p in usage.components):
        usage.reported_cost = sum(p["reported_cost"] for p in usage.components)
    usage.started_at, usage.ended_at = _journal_times(directory)
    return usage


def find_workspaces(root_dir: str) -> list[str]:
    """Find both sibling and nested agents; do not follow directory symlinks."""
    return sorted(dirpath for dirpath, _, filenames in os.walk(root_dir)
                  if "journal_stdout.jsonl" in filenames)


def _generation_to_int(generation: str) -> Optional[int]:
    match = re.fullmatch(r"gen(\d+)", generation)
    return int(match[1]) if match else None


def load_run_costs(workspace_dir: str, pricing_data: Optional[dict] = None) -> dict:
    """One accounting result for text, JSON, and plots; includes failed attempts."""
    agents = [parse_workspace(path) for path in find_workspaces(workspace_dir)]
    agents = [a for a in agents if a is not None]
    needs_pricing = any(p["reported_cost"] is None and p["usage_complete"]
                        for a in agents for p in a.components)
    if pricing_data is None:
        pricing_data = fetch_pricing() if needs_pricing else {}
    by_generation = defaultdict(float)
    by_role = defaultdict(float)
    by_model = defaultdict(float)
    rates_used = {}
    unknown = []
    sources = defaultdict(int)
    overhead = 0.0
    for agent in agents:
        amounts = []
        estimates = []
        agent_sources = set()
        for part in agent.components:
            reported = part["reported_cost"]
            amount = reported
            source = "reported" if reported is not None else "unknown"
            if reported is None and part["usage_complete"]:
                rates = get_model_pricing(pricing_data, part["model"])
                token_usage = AgentUsage(agent.path, agent.backend, part["model"],
                                         agent.role, agent.generation, agent.agent_id,
                                         **part["tokens"])
                amount = compute_cost(token_usage, rates)
                rates_used[part["model"]] = {key: value for key, value in rates.items()
                                            if "cost" in key and isinstance(value, (int, float))}
                if amount is not None:
                    source = "estimated"
                    estimates.append(amount)
            part["selected_cost"] = amount
            part["cost_source"] = source
            agent_sources.add(source)
            if amount is not None:
                amounts.append(amount)
                by_model[part["model"]] += amount
        agent.complete = "unknown" not in agent_sources
        agent.selected_cost = sum(amounts) if amounts else None
        agent.computed_cost = sum(estimates) if estimates else None
        agent.cost_source = next(iter(agent_sources)) if len(agent_sources) == 1 else "mixed"
        sources[agent.cost_source] += 1
        if not agent.complete:
            unknown.append(agent.path)
        amount = agent.selected_cost or 0.0
        by_role[agent.role] += amount
        gen = _generation_to_int(agent.generation)
        if gen is None:
            overhead += amount
        else:
            by_generation[gen] += amount

    # Map overhead to the first generation milestone after its recorded end.
    # Never use filesystem mtimes.
    generation_ends = {}
    for agent in agents:
        gen = _generation_to_int(agent.generation)
        if gen is not None and agent.ended_at:
            generation_ends[gen] = max(generation_ends.get(gen, ""), agent.ended_at)
    overhead_by_generation = defaultdict(float)
    unassigned_overhead = 0.0
    for agent in agents:
        if _generation_to_int(agent.generation) is not None:
            continue
        amount = agent.selected_cost or 0.0
        target = next((gen for gen, end in sorted(generation_ends.items())
                       if agent.ended_at and agent.ended_at <= end), None)
        if target is None:
            unassigned_overhead += amount
        else:
            overhead_by_generation[target] += amount
    return {
        "agents": agents,
        "total_cost": sum(a.selected_cost or 0.0 for a in agents),
        "complete": not unknown,
        "unknown_cost_agents": unknown,
        "cost_sources": dict(sources),
        "by_generation": dict(sorted(by_generation.items())),
        "by_role": dict(sorted(by_role.items())),
        "by_model": dict(sorted(by_model.items())),
        "overhead_cost": overhead,
        "overhead_by_generation": dict(overhead_by_generation),
        "unassigned_overhead_cost": unassigned_overhead,
        "pricing": {"source": LITELLM_PRICING_URL, "rates": rates_used} if rates_used else None,
    }


def costs_by_generation(workspace_dir: str, pricing_data: dict) -> dict[int, float]:
    """Generation costs, excluding the separately reported overhead bucket."""
    return load_run_costs(workspace_dir, pricing_data)["by_generation"]
