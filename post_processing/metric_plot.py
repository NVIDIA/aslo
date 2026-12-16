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

"""Plot cumulative-best metric vs generation and vs cumulative cost.

Given one or more finished run workspace directories (each containing a
``leaderboard.json`` and the ``genNN-MMMM/`` agent workspaces), this builds two
stacked plots into a single self-contained HTML file:

  1. Cumulative-best metric vs generation (categorical x-axis, with an optional
     ``baseline`` entry first).
  2. Cumulative-best metric vs cumulative cost (linear x-axis; the running sum
     of per-generation cost, before and including each generation).

Each run is a separate colored series so runs can be compared (e.g. a Claude
run vs a Codex run). The metric is the cumulative best-so-far (min or max per
the run's ``higher_is_better``). Per-generation cost includes all agents
(workers and every ``_manager_*``). Rendering uses Plotly.js loaded from a CDN
(no Python plotting dependency), mirroring the ``extract_evolutions.py``
``lineage.html`` viewer.

Usage:
    python3 post_processing/metric_plot.py tasks/fft_gpu/workspaces_log2_25
    python3 post_processing/metric_plot.py run_a run_b -o compare.html
"""

import argparse
import json
import math
from html import escape
import os
import sys
from pathlib import Path
from typing import Optional

from cost_lib import load_run_costs


# Versioned Plotly build from the official CDN (same CDN-at-open-time pattern as
# the mermaid viewer in extract_evolutions.py).
PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def _as_bool(value) -> bool:
    """Coerce leaderboard's possibly-stringified booleans to bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _as_float(value) -> Optional[float]:
    """Parse a possibly-stringified metric to float, or None if not numeric."""
    if value is None:
        return None
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def load_baseline_metric(run_dir: Path) -> Optional[float]:
    """Return baseline.json's numeric metric for this run, or None.

    Mirrors extract_evolutions.resolve_baseline: the authoritative anchor is a
    ``baseline.json`` in the run dir with a numeric ``metric``.
    """
    b_path = run_dir / "baseline.json"
    if not b_path.exists():
        return None
    try:
        data = json.loads(b_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, OSError):
        return None
    return _as_float(data.get("metric")) if isinstance(data, dict) else None


def best_metric_by_generation(run_dir: Path) -> tuple[dict[int, float], bool]:
    """Best successful metric per int generation for a run.

    Returns ``(best_by_gen, higher_is_better)``. Only successful candidates with
    a parseable numeric metric are considered.
    """
    lb_path = run_dir / "leaderboard.json"
    leaderboard = json.loads(lb_path.read_text(encoding="utf-8"))
    higher_is_better = _as_bool(leaderboard.get("higher_is_better", False))

    best: dict[int, float] = {}
    for members in leaderboard.get("clusters", {}).values():
        for c in members:
            if not _as_bool(c.get("success", False)):
                continue
            metric = _as_float(c.get("metric"))
            if metric is None:
                continue
            gen = _as_float(c.get("generation"))
            if gen is None or gen < 0 or not gen.is_integer():
                continue
            gen = int(gen)
            cur = best.get(gen)
            if cur is None or (metric > cur if higher_is_better else metric < cur):
                best[gen] = metric
    return best, higher_is_better


def build_run_series(run_dir: Path, pricing_data: Optional[dict] = None,
                     label: Optional[str] = None,
                     include_baseline: bool = True) -> Optional[dict]:
    """Assemble the cumulative metric/cost series for one run.

    *label* overrides the legend name (defaults to the run directory name).
    When *include_baseline* is false, cumulative best uses generation metrics
    only; recorded baseline evaluation costs still count.

    Returns a dict with keys: ``label``, ``higher_is_better``, ``categories``
    (x labels for plot 1), ``metrics`` (cumulative best), ``costs`` (cumulative
    cost, baseline at 0). Returns None if the run has no plottable data.
    """
    lb_path = run_dir / "leaderboard.json"
    if not lb_path.is_file():
        print(f"WARNING: no leaderboard.json in {run_dir}, skipping", file=sys.stderr)
        return None
    try:
        best_by_gen, higher_is_better = best_metric_by_generation(run_dir)
    except (json.JSONDecodeError, ValueError, OSError) as e:
        print(f"WARNING: could not read {lb_path} ({e}), skipping", file=sys.stderr)
        return None

    baseline_metric = load_baseline_metric(run_dir) if include_baseline else None
    accounting = load_run_costs(str(run_dir), pricing_data)
    cost_by_gen = dict(accounting["by_generation"])
    for gen, amount in accounting["overhead_by_generation"].items():
        cost_by_gen[gen] = cost_by_gen.get(gen, 0.0) + amount

    gens = set(best_by_gen) | set(cost_by_gen)
    if not gens and baseline_metric is None and not accounting["agents"]:
        print(f"WARNING: no metrics or costs found for {run_dir}, skipping", file=sys.stderr)
        return None
    max_gen = max(gens) if gens else -1

    categories: list[str] = []
    metrics: list[Optional[float]] = []
    costs: list[float] = []

    # Optional baseline anchor: seeds the cumulative best and sits at cost 0.
    running_best: Optional[float] = None
    if baseline_metric is not None:
        running_best = baseline_metric
        categories.append("baseline")
        metrics.append(running_best)
        costs.append(0.0)

    running_cost = 0.0
    for gen in range(0, max_gen + 1):
        gen_best = best_by_gen.get(gen)
        if gen_best is not None:
            if running_best is None or (
                gen_best > running_best if higher_is_better else gen_best < running_best
            ):
                running_best = gen_best
        running_cost += cost_by_gen.get(gen, 0.0)

        categories.append(f"gen{gen}")
        metrics.append(running_best)
        costs.append(running_cost)

    if accounting["unassigned_overhead_cost"]:
        categories.append("unassigned overhead")
        metrics.append(running_best)
        costs.append(running_cost + accounting["unassigned_overhead_cost"])

    return {
        "label": label or run_dir.name,
        "higher_is_better": higher_is_better,
        "categories": categories,
        "metrics": metrics,
        "costs": costs,
        "accounting": {key: value for key, value in accounting.items() if key != "agents"},
    }


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="{plotly_cdn}"></script>
<style>
  html, body {{ margin: 0; font-family: system-ui, sans-serif; }}
  .plot {{ width: 100%; height: 49vh; }}
</style>
</head>
<body>
{accounting_notes}
<div id="plot_gen" class="plot"></div>
<div id="plot_cost" class="plot"></div>
<script>
  const runs = {runs_json};
  const categoryOrder = {category_order_json};
  const yTitle = {y_title_json};
  const yrefValues = {yref_values_json};
  const yrefLabels = {yref_labels_json};
  const xrefCats = {xref_cats_json};
  const xrefLabels = {xref_labels_json};
  const costPercent = {cost_percent_json};
  const maxCost = {max_cost_json};
  const LINE_WIDTH = 4;
  const MARKER_SIZE = 11;
  const LEGEND = {{ font: {{ size: 20 }} }};
  const REF_LABEL_FONT = {{ size: 18, color: "#555" }};
  // Axis tick labels stay at a base size; axis titles and the plot title are
  // bold and a step larger. Bold via <b> tags (works across Plotly versions).
  const TICK_FONT = {{ size: 14 }};
  const AXIS_TITLE_FONT = {{ size: 18 }};
  const PLOT_TITLE_FONT = {{ size: 28 }};
  const bold = (s) => "<b>" + s + "</b>";
  const axisTitle = (s) => ({{ text: bold(s), font: AXIS_TITLE_FONT }});
  const plotTitle = (s) => ({{ text: bold(s), font: PLOT_TITLE_FONT }});

  // Horizontal (metric-axis) reference lines span the full plot width via
  // xref "paper"; label right-aligned just above the line. These apply to both
  // plots (metric is the shared y-axis).
  const hRefShapes = yrefValues.map(v => ({{
    type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: v, y1: v,
    line: {{ color: "#555", width: 2, dash: "dash" }}, layer: "below",
  }}));
  const hRefAnnotations = yrefValues.map((v, i) => ({{
    xref: "paper", x: 1, yref: "y", y: v, text: bold(yrefLabels[i]),
    showarrow: false, xanchor: "right", yanchor: "bottom",
    font: REF_LABEL_FONT,
  }}));

  // Vertical (generation-based) reference lines span the full height via yref
  // "paper"; label at the top. These only apply to the generation plot, whose
  // x-axis is the generation category (the cost plot's x-axis is not
  // generation, so a generation line has no meaning there).
  const vRefShapes = xrefCats.map(c => ({{
    type: "line", xref: "x", x0: c, x1: c, yref: "paper", y0: 0, y1: 1,
    line: {{ color: "#555", width: 2, dash: "dot" }}, layer: "below",
  }}));
  const vRefAnnotations = xrefCats.map((c, i) => ({{
    xref: "x", x: c, yref: "paper", y: 1, text: bold(xrefLabels[i]),
    showarrow: false, xanchor: "left", yanchor: "top",
    font: REF_LABEL_FONT,
  }}));

  const genTraces = runs.map(r => ({{
    type: "scatter", mode: "lines+markers",
    name: r.label, x: r.categories, y: r.metrics,
    customdata: r.costs,
    line: {{ width: LINE_WIDTH }}, marker: {{ size: MARKER_SIZE }},
    hovertemplate:
      "<b>%{{fullData.name}}</b><br>%{{x}}<br>metric: %{{y}}<br>cum cost: $%{{customdata:.2f}}<extra></extra>",
  }}));

  const costTraces = runs.map(r => ({{
    type: "scatter", mode: "lines+markers",
    name: r.label,
    x: costPercent ? r.costs.map(c => maxCost > 0 ? 100 * (c / maxCost) : 0) : r.costs,
    y: r.metrics,
    customdata: r.categories.map((category, i) => [category, r.costs[i]]),
    line: {{ width: LINE_WIDTH }}, marker: {{ size: MARKER_SIZE }},
    hovertemplate:
      "<b>%{{fullData.name}}</b><br>%{{customdata[0]}}<br>metric: %{{y}}" +
      (costPercent ? "<br>relative cost: %{{x:.2f}}%" : "") +
      "<br>cum cost: $%{{customdata[1]:.2f}}<extra></extra>",
  }}));

  Plotly.newPlot("plot_gen", genTraces, {{
    title: plotTitle("Cumulative best metric vs generation"),
    xaxis: {{ title: axisTitle("Generation"), tickfont: TICK_FONT, type: "category",
              categoryorder: "array", categoryarray: categoryOrder }},
    yaxis: {{ title: axisTitle(yTitle), tickfont: TICK_FONT }},
    legend: LEGEND,
    shapes: hRefShapes.concat(vRefShapes),
    annotations: hRefAnnotations.concat(vRefAnnotations),
    hovermode: "closest", margin: {{ t: 70 }},
  }}, {{ responsive: true }});

  Plotly.newPlot("plot_cost", costTraces, {{
    title: plotTitle(costPercent ? "Cumulative best metric vs relative cumulative cost" :
                                   "Cumulative best metric vs cumulative cost"),
    xaxis: {{ title: axisTitle(costPercent ? "Cumulative cost (% of overall maximum)" :
                                            "Cumulative cost (USD)"),
              tickfont: TICK_FONT, ticksuffix: costPercent ? "%" : "" }},
    yaxis: {{ title: axisTitle(yTitle), tickfont: TICK_FONT }},
    legend: LEGEND, shapes: hRefShapes, annotations: hRefAnnotations,
    hovermode: "closest", margin: {{ t: 70 }},
  }}, {{ responsive: true }});
</script>
</body>
</html>
"""


def _category_order(runs: list[dict]) -> list[str]:
    """Ordered union of all runs' x categories: baseline, gen0, gen1, ..."""
    has_baseline = any(r["categories"] and r["categories"][0] == "baseline" for r in runs)
    max_gen = -1
    for r in runs:
        for cat in r["categories"]:
            if cat.startswith("gen"):
                try:
                    max_gen = max(max_gen, int(cat[3:]))
                except ValueError:
                    pass
    order = ["baseline"] if has_baseline else []
    order.extend(f"gen{g}" for g in range(0, max_gen + 1))
    if any("unassigned overhead" in r["categories"] for r in runs):
        order.append("unassigned overhead")
    return order


def render_html(runs: list[dict], title: str, ylabel: Optional[str] = None,
                yref_values: Optional[list[float]] = None,
                yref_labels: Optional[list[str]] = None,
                xref_values: Optional[list[float]] = None,
                xref_labels: Optional[list[str]] = None,
                cost_percent: bool = False) -> str:
    """Render the two-plot HTML document for the given run series.

    *ylabel* overrides the y-axis title; when omitted, a direction label is
    derived from the first run's ``higher_is_better`` (runs are assumed to share
    a metric direction).

    *yref_values*/*yref_labels* draw labeled horizontal (metric-axis) reference
    lines (e.g. a cuFFT baseline) on both plots.

    *xref_values*/*xref_labels* draw labeled vertical, generation-based
    reference lines on the generation plot only (values are generation numbers,
    mapped to the ``genN`` categories).

    *cost_percent* scales the cost axis by the largest cumulative cost across
    all runs. Dollar amounts remain in the data and tooltips. All-zero costs
    are displayed at 0%.
    """
    if len({r["higher_is_better"] for r in runs}) > 1:
        raise ValueError("Cannot compare runs with different metric directions")
    max_cost = max((cost for run in runs for cost in run["costs"]), default=0.0)
    notes = ["Costs cover recorded agents, including failures, retries, nested audits, and overhead.",
             "Reported costs are preferred; token estimates use standard model rates and may omit "
             "request-specific pricing adjustments. These are not subscription invoices.",
             "When included, the baseline is a zero-cost metric reference. Baseline evaluation and preflight costs "
             "accrue at the next recorded generation milestone. Unplaced overhead is shown separately."]
    if cost_percent:
        notes.append(f"Cost axis: 100% = ${max_cost:,.2f}, the largest recorded cumulative cost "
                     "across all plotted runs." if max_cost > 0 else
                     "All recorded costs are zero; cost-axis points are shown at 0%.")
    for run in runs:
        account = run["accounting"]
        basis = ", ".join(f"{count} {source}" for source, count in account["cost_sources"].items())
        status = "" if account["complete"] else " (partial: unknown costs remain)"
        notes.append(f"{run['label']}: ${account['total_cost']:.2f}{status}; {basis}.")
    accounting_notes = '<p style="margin:16px 24px;font-size:14px">' + "<br>".join(
        escape(note) for note in notes) + "</p>"
    if ylabel:
        y_title = ylabel
    else:
        higher_is_better = runs[0]["higher_is_better"]
        y_title = "metric (higher is better)" if higher_is_better else "metric (lower is better)"
    # Generation reference values are given as numbers; map them to the
    # categorical x labels used by the generation plot.
    xref_cats = [f"gen{int(v)}" for v in (xref_values or [])]
    return _HTML_TEMPLATE.format(
        title=escape(title),
        accounting_notes=accounting_notes,
        plotly_cdn=PLOTLY_CDN,
        runs_json=json.dumps(runs, allow_nan=False).replace("<", "\\u003c"),
        category_order_json=json.dumps(_category_order(runs)),
        y_title_json=json.dumps(y_title),
        yref_values_json=json.dumps(yref_values or []),
        yref_labels_json=json.dumps(yref_labels or []),
        xref_cats_json=json.dumps(xref_cats),
        xref_labels_json=json.dumps(xref_labels or []),
        cost_percent_json=json.dumps(cost_percent),
        max_cost_json=json.dumps(max_cost, allow_nan=False),
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot cumulative-best metric vs generation and vs cumulative cost.")
    parser.add_argument("workspaces", nargs="+",
                        help="One or more run workspace directories (each with a leaderboard.json)")
    parser.add_argument("-o", "--output", default="metric_plot.html",
                        help="Output HTML file (default: metric_plot.html)")
    parser.add_argument("--title", default="Metric vs generation / cost",
                        help="Plot page title")
    parser.add_argument("--ylabel", default=None,
                        help="Y-axis label (default: derived from higher_is_better)")
    parser.add_argument("--no-baseline", action="store_true",
                        help="Omit the baseline sample and compute cumulative best from generation metrics only; "
                             "recorded costs still count")
    parser.add_argument("--cost-percent", action="store_true",
                        help="Show cumulative cost as a percentage of the highest cost across all plotted runs "
                             "(default: USD)")
    parser.add_argument("--labels", nargs="+", default=None, metavar="LABEL",
                        help="Legend labels, one per workspace in the same order "
                             "(default: each run's directory name)")
    parser.add_argument("--yref-values", nargs="+", type=float, default=None, metavar="Y",
                        help="Horizontal reference line value(s) on the metric axis, "
                             "drawn on both plots (e.g. a cuFFT baseline)")
    parser.add_argument("--yref-labels", nargs="+", default=None, metavar="LABEL",
                        help="Label(s) for the horizontal reference line(s), one per "
                             "--yref-values")
    parser.add_argument("--xref-values", nargs="+", type=float, default=None, metavar="GEN",
                        help="Vertical, generation-based reference line value(s) "
                             "(generation numbers), drawn on the generation plot only")
    parser.add_argument("--xref-labels", nargs="+", default=None, metavar="LABEL",
                        help="Label(s) for the vertical reference line(s), one per "
                             "--xref-values")
    args = parser.parse_args(argv)

    if args.labels is not None and len(args.labels) != len(args.workspaces):
        print(f"ERROR: --labels has {len(args.labels)} entries but "
              f"{len(args.workspaces)} workspaces were given", file=sys.stderr)
        return 2

    yref_values = args.yref_values or []
    yref_labels = args.yref_labels or []
    if len(yref_values) != len(yref_labels):
        print(f"ERROR: --yref-values has {len(yref_values)} entries but "
              f"--yref-labels has {len(yref_labels)}", file=sys.stderr)
        return 2

    xref_values = args.xref_values or []
    xref_labels = args.xref_labels or []
    if len(xref_values) != len(xref_labels):
        print(f"ERROR: --xref-values has {len(xref_values)} entries but "
              f"--xref-labels has {len(xref_labels)}", file=sys.stderr)
        return 2


    runs: list[dict] = []
    for i, ws in enumerate(args.workspaces):
        run_dir = Path(ws).resolve()
        if not run_dir.is_dir():
            print(f"WARNING: {run_dir} is not a directory, skipping", file=sys.stderr)
            continue
        print(f"Processing {run_dir}...", flush=True)
        label = args.labels[i] if args.labels is not None else None
        series = build_run_series(run_dir, label=label, include_baseline=not args.no_baseline)
        if series is not None:
            runs.append(series)

    if not runs:
        print("ERROR: no plottable runs found", file=sys.stderr)
        return 1

    html = render_html(runs, args.title, args.ylabel,
                       yref_values, yref_labels, xref_values, xref_labels,
                       cost_percent=args.cost_percent)
    output = os.path.abspath(args.output)
    with open(output, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Wrote {len(runs)} run(s) to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
