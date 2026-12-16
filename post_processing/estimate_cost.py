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

"""Report recorded agent costs, preferring reported amounts over token estimates."""

import argparse
import json
import os
import statistics
import sys

from cost_lib import load_run_costs


def format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n:,.0f} ({n/1_000_000:.1f}M)"
    if n >= 1_000:
        return f"{n:,.0f} ({n/1_000:.0f}K)"
    return f"{n:,}"


def print_summary(report: dict):
    agents = report["agents"]
    if not agents:
        print("No agent workspaces found.")
        return
    print("=" * 70)
    print(f"{'RECORDED AGENT COST SUMMARY':^70}")
    print("=" * 70)
    print(f"Total agents:       {len(agents)}")
    qualifier = "" if report["complete"] else " (known subtotal; incomplete)"
    print(f"Total cost:         ${report['total_cost']:.2f}{qualifier}")
    print("Cost sources:      " + ", ".join(f"{n} {kind}" for kind, n in report["cost_sources"].items()))
    for heading, key in (("By Model", "by_model"), ("By Role", "by_role"),
                         ("All Agents by Generation", "by_generation")):
        print(f"\n--- {heading} ---")
        for label, cost in report[key].items():
            name = f"gen{label:02d}" if key == "by_generation" else label
            print(f"  {name:<30} ${cost:>10.2f}")
        if key == "by_generation":
            print(f"  {'baseline/preflight/other overhead':<30} ${report['overhead_cost']:>10.2f}")
    worker_costs = [a.selected_cost for a in agents
                    if a.role == "worker" and a.complete and a.selected_cost is not None]
    if worker_costs:
        print("\n--- Worker Cost Distribution ---")
        print(f"  Min: ${min(worker_costs):.2f}   Median: ${statistics.median(worker_costs):.2f}"
              f"   Mean: ${statistics.mean(worker_costs):.2f}   Max: ${max(worker_costs):.2f}")
    print("\n--- Token Totals ---")
    for label, key in (("Input", "input_tokens"), ("Cached input", "cached_input_tokens"),
                       ("Cache creation", "cache_creation_tokens"), ("Output", "output_tokens"),
                       ("Reasoning (included in output)", "reasoning_tokens")):
        print(f"  {label:<31} {format_tokens(sum(getattr(a, key) for a in agents))}")
    print("\nIncludes recorded failures, retries, and nested constraint audits.")
    print("Reported amounts are CLI-reported costs, not subscription invoices.")
    if report["pricing"]:
        print("Token estimates use the recorded model's standard rates from LiteLLM;")
        print("request-specific context, cache-duration, region, or speed adjustments may not be represented.")
    if not report["complete"]:
        print(f"Unknown/partial cost in {len(report['unknown_cost_agents'])} agent journals:")
        for path in report["unknown_cost_agents"]:
            print(f"  {path}")


def print_json(report: dict):
    output = {key: value for key, value in report.items() if key != "agents"}
    output.update({"schema_version": 2, "scope": "recorded agent sessions",
                   "total_agents": len(report["agents"]), "agents": []})
    for agent in report["agents"]:
        output["agents"].append({
            "id": agent.agent_id, "path": agent.path, "backend": agent.backend,
            "model": agent.model, "role": agent.role, "generation": agent.generation,
            "computed_cost": agent.computed_cost, "reported_cost": agent.reported_cost,
            "selected_cost": agent.selected_cost, "cost_source": agent.cost_source,
            "complete": agent.complete, "components": agent.components,
            "tokens": {"input": agent.input_tokens, "cached_input": agent.cached_input_tokens,
                       "cache_creation": agent.cache_creation_tokens, "output": agent.output_tokens,
                       "reasoning": agent.reasoning_tokens},
        })
    print(json.dumps(output, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Root directory containing agent workspaces")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of a formatted table")
    args = parser.parse_args()
    if not os.path.isdir(args.directory):
        print(f"Error: {args.directory} is not a directory", file=sys.stderr)
        return 1
    print("Scanning recorded agent journals...", file=sys.stderr)
    report = load_run_costs(args.directory)
    print_json(report) if args.json else print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
