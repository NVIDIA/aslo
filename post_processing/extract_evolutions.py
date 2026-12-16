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

"""Evolutions extractor for Agentic System Level Optimizer (ASLO) runs.

Reads a finished task workspace (the directory containing ``leaderboard.json``,
``results_summary.json``, the ``genNN-MMMM/`` workspaces and optionally
``baseline.json``) and produces an ``evolutions_bundle/`` for a downstream
integration agent.

The unit of extraction is a *generational leap* ("evolution"): one candidate
that measurably improved over what it built on. Impact is the metric-only
marginal delta of a candidate over the best of its immediate ``refs/`` (root
candidates anchor to ``baseline.json`` when present, otherwise unanchored).

Two phases:
  * Phase 1 (deterministic, no LLM): build the lineage DAG, compute marginal
    deltas, select evolutions (rank or decompose), and stage full solutions +
    context into ``<out>/analysis`` and ``<out>/evidence``. Emits
    ``analysis/lineage.json``, ``analysis/lineage.mermaid`` and
    ``analysis/quant_digest.json``.
  * Phase 2 (LLM agent): reads the staged material and writes the human/agent
    facing bundle (``evolutions/NN-slug.md``, ``OVERVIEW.md``, ``dead_ends.md``,
    ``manifest.json``). Skipped with ``--analysis-only``.

Usage:
    python post_processing/extract_evolutions.py tasks/fft_gpu/workspaces \
        --claude-token-file ~/tokens/claude.token
    python post_processing/extract_evolutions.py tasks/fft_gpu/workspaces --solution best \
        --claude-token-file ~/tokens/claude.token
    python post_processing/extract_evolutions.py tasks/fft_gpu/workspaces --analysis-only
"""

import argparse
import json
import math
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Standalone defaults for the Phase 2 extraction agent.
#
# This script is intentionally self-contained: it does NOT read a task's
# task_config.json. Everything metric-related is taken from the run's own
# artifacts (leaderboard.json), and the extraction agent's runtime knobs are
# the constants below, overridable via CLI flags. The agent only reads/writes
# text files in the bundle, so it needs no GPU, build tools, or task source.
# ---------------------------------------------------------------------------

# Extraction agent presets, selected by --model. Pick a backend by name; the
# concrete model and reasoning effort are fixed to the project's standard
# settings.
MODEL_PRESETS = {
    "claude": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
    "codex": {"backend": "codex", "name": "gpt-6-astra", "effort": "xhigh"},
}
DEFAULT_MODEL = "claude"
DEFAULT_TIMEOUT = 3600.0
# Generic post-processing agent image with the agent CLI installed. Build it
# once with post_processing/build_image.sh.
DEFAULT_AGENT_IMAGE = "aslo_post_processing"
DEFAULT_CONTAINER_MEMORY = "8g"
DEFAULT_CONTAINER_PIDS_LIMIT = 4096


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"^gen\d+-\d+$")

# Profiling artifacts a worker may leave in its workspace, copied as reading
# context for the Phase 2 agent.
_PROFILE_GLOBS = (
    "ncu_report.txt", "nsys_report.txt", "perf_report.txt",
    "ncu_profile_*.txt", "nsys_profile_*.txt", "perf_*.txt",
    "benchmark_*.log",
)


def _slugify(text: str, max_len: int = 48) -> str:
    """Lowercase, hyphenated slug suitable for a filename stem."""
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    if len(text) > max_len:
        text = text[:max_len].rstrip("-")
    return text or "evolution"


def _is_improvement(base: float, metric: float, higher_is_better: bool) -> float:
    """Signed marginal improvement of *metric* over *base* (positive = better)."""
    return (metric - base) if higher_is_better else (base - metric)


def _metric_direction_text(higher_is_better: bool) -> str:
    if higher_is_better:
        return "Higher metric values are better (e.g. reward, throughput)."
    return "Lower metric values are better (e.g. loss, latency, error rate)."


def _better(a: float, b: float, higher_is_better: bool) -> bool:
    """True if metric *a* is better than metric *b*."""
    return a > b if higher_is_better else a < b


def _sig_decimals(value: float, sig: int = 3) -> int:
    """Decimal places needed so ``|value|`` shows at least *sig* significant
    digits. Large magnitudes need no decimals (their integer part already
    carries enough digits); small magnitudes get extra places so e.g. 0.0123
    still renders three figures instead of collapsing to 0.0."""
    if value == 0 or not math.isfinite(value):
        return 0
    int_digits = math.floor(math.log10(abs(value))) + 1
    return max(0, sig - int_digits)


def _fmt_metric(value: Optional[float], sig: int = 3,
                decimals: Optional[int] = None) -> str:
    """Format a metric value, never in scientific notation. By default uses at
    least *sig* significant digits for this value alone; pass *decimals* to
    force a fixed number of decimal places (for a uniform format across nodes)."""
    if value is None or not math.isfinite(value):
        return "n/a"
    if decimals is None:
        decimals = _sig_decimals(value, sig)
    return f"{value:.{decimals}f}"


def _fmt_delta(value: Optional[float], sig: int = 3,
               decimals: Optional[int] = None) -> str:
    """Like :func:`_fmt_metric` but always carries an explicit sign (for edge
    Δ labels)."""
    if value is None or not math.isfinite(value):
        return "n/a"
    if decimals is None:
        decimals = _sig_decimals(value, sig)
    return f"{value:+.{decimals}f}"


_SOLUTION_SKIP_SUFFIXES = {".so", ".o", ".a", ".json", ".log", ".txt", ".jsonl"}


def detect_solution_suffix(run: "Run") -> str:
    """Determine the evidence file extension from the run's own artifacts.

    Looks for a solution file in the workspaces; falls back to sniffing the
    leaderboard code (a unified diff -> .patch). Keeps the script standalone
    (no task_config.json needed just to learn the file type).
    """
    for ws_id in run.candidates:
        wsdir = run.dir / ws_id
        if not wsdir.is_dir():
            continue
        for pattern in ("solution.*", "best_solution.*"):
            for f in sorted(wsdir.glob(pattern)):
                if f.is_file() and f.suffix and f.suffix not in _SOLUTION_SKIP_SUFFIXES:
                    return f.suffix
    for ws_id in run.candidates:
        code = run.code_of(ws_id)
        if code:
            head = code.lstrip()[:64]
            return ".patch" if head.startswith(("diff --git", "--- ")) else ".txt"
    return ".txt"


# ---------------------------------------------------------------------------
# Run loading
# ---------------------------------------------------------------------------

class Run:
    """Parsed, in-memory view of a finished run's artifacts."""

    def __init__(self, workspace_dir: Path):
        self.dir = workspace_dir
        lb_path = workspace_dir / "leaderboard.json"
        if not lb_path.exists():
            raise FileNotFoundError(f"leaderboard.json not found in {workspace_dir}")
        self.leaderboard = json.loads(lb_path.read_text(encoding="utf-8"))
        self.higher_is_better: bool = bool(self.leaderboard.get("higher_is_better", False))
        self.query: str = self.leaderboard.get("query", "")
        self.cluster_descriptions: dict = self.leaderboard.get("cluster_descriptions", {})

        rs_path = workspace_dir / "results_summary.json"
        rs_list = json.loads(rs_path.read_text(encoding="utf-8")) if rs_path.exists() else []
        self.results_summary: dict[str, dict] = {e["workspace_id"]: e for e in rs_list}

        # Candidate index: workspace_id -> candidate dict.
        self.candidates: dict[str, dict] = {}
        for cid, members in self.leaderboard.get("clusters", {}).items():
            for c in members:
                self.candidates[c["workspace_id"]] = {
                    "workspace_id": c["workspace_id"],
                    "metric": c.get("metric"),
                    "generation": c.get("generation", 0),
                    "cluster": int(cid) if str(cid).lstrip("-").isdigit() else cid,
                    "success": bool(c.get("success", False)),
                    "violations": c.get("violations", []) or [],
                    "code": c.get("code", "") or "",
                }

        # baseline.json (authoritative pristine / starting metric).
        self.baseline: Optional[dict] = None
        b_path = workspace_dir / "baseline.json"
        if b_path.exists():
            try:
                self.baseline = json.loads(b_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, ValueError):
                self.baseline = None

        self._refs_cache: dict[str, list[str]] = {}
        self._referenced: Optional[set[str]] = None

    # -- accessors -----------------------------------------------------------

    def refs_of(self, ws_id: str) -> list[str]:
        """Immediate ref workspace ids for *ws_id*, read from its refs/ dir."""
        if ws_id in self._refs_cache:
            return self._refs_cache[ws_id]
        refs_dir = self.dir / ws_id / "refs"
        out: list[str] = []
        if refs_dir.is_dir():
            for child in sorted(refs_dir.iterdir()):
                if child.is_dir() and _WS_RE.match(child.name):
                    out.append(child.name)
        self._refs_cache[ws_id] = out
        return out

    def idea_target(self, ws_id: str) -> str:
        """The assigned idea target for a candidate (results_summary, then
        the cluster description's Target line)."""
        rs = self.results_summary.get(ws_id, {})
        if rs.get("idea_target"):
            return rs["idea_target"]
        cand = self.candidates.get(ws_id, {})
        desc = self.cluster_descriptions.get(str(cand.get("cluster")), "")
        if desc:
            first = desc.splitlines()[0].strip()
            return first[len("Target:"):].strip() if first.startswith("Target:") else first
        return ""

    def code_of(self, ws_id: str) -> str:
        """Full solution text for a candidate: leaderboard 'code', falling back
        to the workspace solution file."""
        cand = self.candidates.get(ws_id, {})
        if cand.get("code"):
            return cand["code"]
        return ""

    def successful(self) -> dict[str, dict]:
        return {w: c for w, c in self.candidates.items() if c["success"] and c["metric"] is not None}

    def referenced_ids(self) -> set[str]:
        if self._referenced is None:
            ref_set: set[str] = set()
            for w in self.candidates:
                ref_set.update(self.refs_of(w))
            self._referenced = ref_set
        return self._referenced


# ---------------------------------------------------------------------------
# Baseline sourcing
# ---------------------------------------------------------------------------

def resolve_baseline(run: Run) -> tuple[Optional[float], str]:
    """Return ``(baseline_metric, baseline_source)``.

    The authoritative baseline is ``baseline.json`` (written by the orchestrator
    at the start of a fresh inplace / starting-solution run). When it is absent
    there is no trustworthy pristine anchor, so we report ``none`` and root
    candidates are left unanchored (we deliberately do not scrape a baseline
    from worker prose, which produces false positives).
    """
    if run.baseline and isinstance(run.baseline.get("metric"), (int, float)):
        return float(run.baseline["metric"]), run.baseline.get("source", "pristine")
    return None, "none"


# ---------------------------------------------------------------------------
# Lineage DAG + marginal deltas
# ---------------------------------------------------------------------------

def build_lineage(run: Run, baseline_metric: Optional[float], baseline_source: str) -> dict:
    """Build the lineage DAG with per-node marginal deltas.

    Returns a dict with keys: higher_is_better, baseline, nodes, edges, roots,
    leaves.
    """
    hib = run.higher_is_better
    succ = run.successful()
    referenced = run.referenced_ids()

    nodes: dict[str, dict] = {}
    edges: list[dict] = []

    for ws_id, cand in succ.items():
        metric = cand["metric"]
        all_refs = run.refs_of(ws_id)
        # Only successful refs that we actually have metrics for can anchor.
        base_candidates = [r for r in all_refs if r in succ]

        base_ref: Optional[str] = None
        base_metric: Optional[float] = None
        if base_candidates:
            base_ref = min(
                base_candidates,
                key=lambda r: (-succ[r]["metric"]) if hib else succ[r]["metric"],
            )
            base_metric = succ[base_ref]["metric"]
        elif baseline_metric is not None:
            base_ref = "baseline"
            base_metric = baseline_metric

        marginal = (
            round(_is_improvement(base_metric, metric, hib), 4) if base_metric is not None else None
        )
        is_root = len(base_candidates) == 0

        nodes[ws_id] = {
            "generation": cand["generation"],
            "cluster": cand["cluster"],
            "idea_target": run.idea_target(ws_id),
            "summary": (run.results_summary.get(ws_id, {}) or {}).get("summary", "") or "",
            "metric": metric,
            "success": True,
            "violations": cand["violations"],
            "built_on": all_refs,
            "base_ref": base_ref,
            "base_metric": base_metric,
            "marginal_delta": marginal,
            "is_root": is_root,
            "is_leaf": ws_id not in referenced,
        }
        for r in all_refs:
            edges.append({
                "from": ws_id,
                "to": r,
                "is_base": (r == base_ref),
                "child_marginal_delta": marginal if r == base_ref else None,
            })

    roots = sorted(w for w, n in nodes.items() if n["is_root"])
    leaves = sorted(w for w, n in nodes.items() if n["is_leaf"])

    return {
        "higher_is_better": hib,
        "baseline": {"metric": baseline_metric, "source": baseline_source},
        "nodes": nodes,
        "edges": edges,
        "roots": roots,
        "leaves": leaves,
    }


def render_mermaid(lineage: dict, focus: Optional[set] = None,
                   eid_by_ws: Optional[dict] = None) -> str:
    """Render the lineage DAG as a mermaid flowchart.

    When *focus* (a set of workspace ids) is given, the graph is scoped to just
    those nodes plus what they built on, and the focus nodes are emphasized --
    this keeps the picture readable instead of drawing the whole run. Without
    *focus* the full successful-candidate DAG is drawn.
    """
    nodes = lineage["nodes"]
    base_metric = lineage["baseline"]["metric"]
    base_src = lineage["baseline"]["source"]

    if focus is not None:
        focus = {w for w in focus if w in nodes}
        include = set(focus)
        for ws in focus:
            include.update(r for r in nodes[ws]["built_on"] if r in nodes)
    else:
        focus = set()
        include = set(nodes)

    def nid(ws: str) -> str:
        return ws.replace("-", "_")

    lines = ["flowchart TD"]

    has_baseline_edge = base_metric is not None and any(
        nodes[ws]["base_ref"] == "baseline" for ws in include)

    # One uniform decimal count for every block in this diagram: take the most
    # any single drawn value needs to show 3 significant digits, then apply it
    # to all node labels AND the edge Δ labels so the numbers line up.
    shown_values = [nodes[ws]["metric"] for ws in include]
    if has_baseline_edge:
        shown_values.append(base_metric)
    decimals = max(
        (_sig_decimals(v) for v in shown_values if v is not None and math.isfinite(v)),
        default=0,
    )

    if has_baseline_edge:
        lines.append(
            f'  baseline["baseline ({base_src})\\n{_fmt_metric(base_metric, decimals=decimals)}"]')

    for ws in sorted(include):
        n = nodes[ws]
        prefix = f"#{eid_by_ws[ws]} " if (eid_by_ws and ws in eid_by_ws) else ""
        lines.append(
            f'  {nid(ws)}["{prefix}{ws}\\n{_fmt_metric(n["metric"], decimals=decimals)}"]')

    # Edge labels show the raw change in the metric value (child - base), so the
    # sign matches the node numbers: the value going down shows a negative Δ.
    # "Better or worse" is conveyed by the metric-direction note in the viewer,
    # not by the sign here (avoids an arrow-to-a-lower-number reading as "+").
    for ws in sorted(include):
        n = nodes[ws]
        if n["base_ref"] == "baseline" and base_metric is not None:
            raw = n["metric"] - base_metric
            lines.append(f'  baseline -->|"Δ{_fmt_delta(raw, decimals=decimals)}"| {nid(ws)}')
        for r in n["built_on"]:
            if r not in include:
                continue
            if r == n["base_ref"]:
                raw = n["metric"] - nodes[r]["metric"]
                lines.append(f'  {nid(r)} -->|"Δ{_fmt_delta(raw, decimals=decimals)}"| {nid(ws)}')
            else:
                lines.append(f"  {nid(r)} -.-> {nid(ws)}")

    if focus:
        lines.append("  classDef sel stroke-width:4px,font-weight:bold;")
        lines.append("  class " + ",".join(nid(ws) for ws in sorted(focus)) + " sel;")
    return "\n".join(lines) + "\n"


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evolution lineage</title>
<style>
  html, body {{ margin: 0; height: 100%; font-family: system-ui, sans-serif; }}
  #toolbar {{ padding: 6px 10px; border-bottom: 1px solid #ccc; font-size: 13px; }}
  #toolbar button {{ font-size: 13px; margin-right: 6px; }}
  #graph {{ width: 100%; height: calc(100vh - 40px); overflow: hidden; }}
  #graph svg {{ width: 100%; height: 100%; }}
  #tip {{ position: fixed; z-index: 10; max-width: 460px; padding: 8px 10px;
    background: rgba(20, 20, 20, 0.95); color: #fff; font-size: 12px;
    line-height: 1.45; border-radius: 6px; pointer-events: none; display: none;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.35); }}
</style>
</head>
<body>
<div id="toolbar">
  Lineage DAG &mdash; <strong>{direction}</strong>. Node = metric; edge Δ = change vs base. Hover a node for its solution summary. Drag to pan, scroll to zoom.
  <button onclick="zoom(1.2)">+</button>
  <button onclick="zoom(0.8)">&minus;</button>
  <button onclick="reset()">reset</button>
</div>
<div id="graph"><pre class="mermaid">
{diagram}
</pre></div>
<div id="tip"></div>
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  import svgPanZoom from "https://cdn.jsdelivr.net/npm/svg-pan-zoom@3.6.1/+esm";
  mermaid.initialize({{ startOnLoad: false, securityLevel: "loose",
    maxTextSize: 5000000, maxEdges: 100000, flowchart: {{ useMaxWidth: false }} }});
  await mermaid.run();
  // Attach the per-node solution summary as a hover tooltip (keeps the node
  // boxes compact). Mermaid draws labels as HTML inside a <foreignObject> that
  // sits on top of the box, so set BOTH an SVG <title> (first child, for the
  // shape) and an HTML title attribute on the label content (for the overlay).
  const summaries = {tooltips_json};
  const keys = Object.keys(summaries);
  // Instant custom tooltip that follows the cursor (native SVG <title> has a
  // ~1s delay). Match each node group to its summary by substring (the node id
  // contains the workspace id regardless of mermaid's id wrapper).
  const tip = document.getElementById("tip");
  const showTip = (text, x, y) => {{
    tip.textContent = text;
    tip.style.display = "block";
    const pad = 14;
    const r = tip.getBoundingClientRect();
    let nx = x + pad, ny = y + pad;
    if (nx + r.width > window.innerWidth) nx = x - r.width - pad;
    if (ny + r.height > window.innerHeight) ny = y - r.height - pad;
    tip.style.left = Math.max(0, nx) + "px";
    tip.style.top = Math.max(0, ny) + "px";
  }};
  const hideTip = () => {{ tip.style.display = "none"; }};
  document.querySelectorAll("#graph svg g.node, #graph svg .node").forEach(g => {{
    const id = g.id || "";
    const key = keys.find(k => id.includes(k));
    if (!key) return;
    const text = summaries[key];
    g.style.cursor = "help";
    g.addEventListener("mouseenter", e => showTip(text, e.clientX, e.clientY));
    g.addEventListener("mousemove", e => showTip(text, e.clientX, e.clientY));
    g.addEventListener("mouseleave", hideTip);
  }});
  const svg = document.querySelector("#graph svg");
  window._pz = svgPanZoom(svg, {{ controlIconsEnabled: false, fit: true, center: true,
    minZoom: 0.05, maxZoom: 50 }});
  window.zoom = f => window._pz.zoomBy(f);
  window.reset = () => {{ window._pz.resetZoom(); window._pz.center(); window._pz.fit(); }};
</script>
</body>
</html>
"""


def render_html(mermaid_text: str, higher_is_better: bool = False,
                tooltips: Optional[dict] = None) -> str:
    """Self-contained HTML viewer for the lineage DAG (mermaid + pan/zoom via
    CDN). Open it in any browser -- no local headless Chrome needed.

    *tooltips* maps a mermaid node id (the workspace id with ``-`` replaced by
    ``_``) to a solution-summary string shown as a hover tooltip.
    """
    direction = "higher is better" if higher_is_better else "lower is better"
    tooltips_json = json.dumps(tooltips or {})
    return _HTML_TEMPLATE.format(
        diagram=mermaid_text.strip(), direction=direction, tooltips_json=tooltips_json)


# ---------------------------------------------------------------------------
# Evolution selection
# ---------------------------------------------------------------------------

def select_rank(run: Run, lineage: dict, top_k: int, min_delta: float) -> list[str]:
    """Rank mode: top-k evolutions by marginal_delta (anchored first), filling
    remaining slots with the best unanchored candidates by absolute metric."""
    hib = run.higher_is_better
    nodes = lineage["nodes"]

    anchored = [
        (w, n) for w, n in nodes.items()
        if n["marginal_delta"] is not None and n["marginal_delta"] > min_delta and not n["violations"]
    ]
    anchored.sort(key=lambda kv: kv[1]["marginal_delta"], reverse=True)

    selected = [w for w, _ in anchored[:top_k]]

    if len(selected) < top_k:
        unanchored = [
            (w, n) for w, n in nodes.items()
            if n["marginal_delta"] is None and not n["violations"] and w not in selected
        ]
        unanchored.sort(key=lambda kv: kv[1]["metric"], reverse=hib)
        for w, _ in unanchored[: top_k - len(selected)]:
            selected.append(w)

    return selected


def select_decompose(run: Run, lineage: dict, target: str) -> tuple[list[str], str]:
    """Decompose mode: the dominant improvement spine of the chosen solution.

    Walks the ``base_ref`` chain (each node's best-metric immediate ref) from
    *target* down to its root, yielding a bounded, ordered chain of the leaps
    that led to the solution (roots first, target last). Each node still
    records its full ``built_on`` set in the digest, so combination ingredients
    remain visible without exploding the chain into the whole ancestry DAG.
    """
    nodes = lineage["nodes"]
    if target == "best":
        succ = run.successful()
        if not succ:
            raise ValueError("no successful candidates to pick a 'best' solution from")
        target = min(succ, key=lambda w: (-succ[w]["metric"]) if run.higher_is_better else succ[w]["metric"])
    if target not in nodes:
        raise ValueError(f"solution {target} not found among successful candidates")

    spine: list[str] = []
    seen: set[str] = set()
    cur: Optional[str] = target
    while cur and cur in nodes and cur not in seen:
        spine.append(cur)
        seen.add(cur)
        base_ref = nodes[cur]["base_ref"]
        cur = base_ref if (base_ref and base_ref in nodes) else None

    ordered = sorted(spine, key=lambda w: (nodes[w]["generation"], nodes[w]["metric"]))
    return ordered, target


# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------

def stage_evolutions(run: Run, lineage: dict, selected: list[str], out_dir: Path,
                     solution_suffix: str) -> list[dict]:
    """Write evidence/ (full solutions + base) and analysis/staged/ (context)
    for each selected evolution. Returns the per-evolution digest entries."""
    nodes = lineage["nodes"]
    evidence_dir = out_dir / "evidence"
    staged_dir = out_dir / "analysis" / "staged"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    staged_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    used_slugs: set[str] = set()

    for i, ws_id in enumerate(selected, start=1):
        n = nodes[ws_id]
        eid = f"{i:02d}"
        slug = _slugify(n["idea_target"] or ws_id)
        if slug in used_slugs:
            slug = f"{slug}-{ws_id}"
        used_slugs.add(slug)
        stem = f"{eid}-{slug}"

        files: dict = {}

        # Evidence: full solution.
        sol_code = run.code_of(ws_id)
        if sol_code:
            sol_name = f"{stem}.solution{solution_suffix}"
            (evidence_dir / sol_name).write_text(sol_code, encoding="utf-8")
            files["solution"] = f"evidence/{sol_name}"

        # Evidence: the base it built on (omit for baseline / unanchored roots).
        base_ref = n["base_ref"]
        if base_ref and base_ref != "baseline":
            base_code = run.code_of(base_ref)
            if base_code:
                base_name = f"{stem}.base{solution_suffix}"
                (evidence_dir / base_name).write_text(base_code, encoding="utf-8")
                files["base"] = f"evidence/{base_name}"

        # Context for the agent to read while writing the markdown.
        ctx_dir = staged_dir / stem
        ctx_dir.mkdir(parents=True, exist_ok=True)

        rs_entry = run.results_summary.get(ws_id)
        if rs_entry is not None:
            (ctx_dir / "results_summary.json").write_text(
                json.dumps(rs_entry, indent=2), encoding="utf-8")
            files["results_summary"] = f"analysis/staged/{stem}/results_summary.json"

        learnings_src = run.dir / ws_id / "learnings.json"
        if learnings_src.exists():
            shutil.copy2(learnings_src, ctx_dir / "learnings.json")
            files["learnings"] = f"analysis/staged/{stem}/learnings.json"

        profiling: list[str] = []
        prof_dir = ctx_dir / "profiling"
        for pattern in _PROFILE_GLOBS:
            for src in sorted((run.dir / ws_id).glob(pattern)):
                prof_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, prof_dir / src.name)
                profiling.append(f"analysis/staged/{stem}/profiling/{src.name}")
        if profiling:
            files["profiling"] = profiling

        entries.append({
            "id": eid,
            "slug": slug,
            "stem": stem,
            "workspace_id": ws_id,
            "cluster": n["cluster"],
            "idea_target": n["idea_target"],
            "generation": n["generation"],
            "candidate_metric": n["metric"],
            "base_metric": n["base_metric"],
            "base_ref": base_ref,
            "built_on": n["built_on"],
            "marginal_delta": n["marginal_delta"],
            "measured": n["marginal_delta"] is not None,
            "violations": n["violations"],
            "files": files,
        })
    return entries


def collect_dead_ends(run: Run) -> list[dict]:
    """Raw material for dead_ends.md: learnings failure_modes/blockers across
    all candidates, plus constraint-violating candidates."""
    out: list[dict] = []
    for ws_id, cand in run.candidates.items():
        entry: dict = {}
        learnings_src = run.dir / ws_id / "learnings.json"
        if learnings_src.exists():
            try:
                data = json.loads(learnings_src.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, ValueError):
                data = None
            # The worker writes learnings.json itself; anything but an object
            # is ignored, and the candidate's violations are still kept.
            if isinstance(data, dict):
                fm = data.get("failure_modes") or []
                bl = data.get("blockers") or []
                if fm:
                    entry["failure_modes"] = fm
                if bl:
                    entry["blockers"] = bl
        if cand["violations"]:
            entry["violations"] = cand["violations"]
        if entry:
            entry["workspace_id"] = ws_id
            entry["idea_target"] = run.idea_target(ws_id)
            entry["metric"] = cand["metric"]
            out.append(entry)
    return out


# ---------------------------------------------------------------------------
# Phase 1 driver
# ---------------------------------------------------------------------------

def run_phase1(run: Run, args, out_dir: Path) -> dict:
    """Build lineage, select evolutions, stage material, and write the
    analysis/ artifacts. Returns the quant_digest dict."""
    analysis_dir = out_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    baseline_metric, baseline_source = resolve_baseline(run)
    lineage = build_lineage(run, baseline_metric, baseline_source)

    mode = "decompose" if args.solution else "rank"
    source_solution = None
    if mode == "decompose":
        selected, source_solution = select_decompose(run, lineage, args.solution)
    else:
        selected = select_rank(run, lineage, args.top_k, args.min_delta)

    # Lineage artifacts. lineage.json keeps the FULL DAG; the rendered diagram
    # (mermaid + html viewer) is scoped to the selected evolutions so it stays
    # readable, with the selected nodes labeled by evolution id and emphasized.
    eid_by_ws = {ws: f"{i:02d}" for i, ws in enumerate(selected, start=1)}
    focused_mermaid = render_mermaid(lineage, focus=set(selected), eid_by_ws=eid_by_ws)

    # Hover tooltips for the focused HTML: the solution summary of each node
    # drawn (selected nodes + the immediate refs they build on). Keyed by the
    # mermaid node id (workspace id with '-' -> '_').
    nodes = lineage["nodes"]
    drawn = set(selected)
    for ws in selected:
        drawn.update(r for r in nodes[ws]["built_on"] if r in nodes)
    tooltips = {
        ws.replace("-", "_"): nodes[ws]["summary"]
        for ws in drawn if nodes[ws].get("summary")
    }

    (analysis_dir / "lineage.json").write_text(json.dumps(lineage, indent=2), encoding="utf-8")
    (analysis_dir / "lineage.mermaid").write_text(render_mermaid(lineage), encoding="utf-8")
    (analysis_dir / "lineage.focused.mermaid").write_text(focused_mermaid, encoding="utf-8")
    (analysis_dir / "lineage.html").write_text(
        render_html(focused_mermaid, run.higher_is_better, tooltips), encoding="utf-8")

    # Problem statement for the agent (from the leaderboard query).
    if run.query:
        (analysis_dir / "problem_statement.md").write_text(run.query, encoding="utf-8")

    suffix = detect_solution_suffix(run)
    evolutions = stage_evolutions(run, lineage, selected, out_dir, suffix)
    dead_ends = collect_dead_ends(run)
    (analysis_dir / "dead_ends_input.json").write_text(
        json.dumps(dead_ends, indent=2), encoding="utf-8")

    succ = run.successful()
    best_metric = None
    if succ:
        best_metric = max((c["metric"] for c in succ.values())) if run.higher_is_better \
            else min((c["metric"] for c in succ.values()))

    digest = {
        "task": run.dir.parent.name,
        "metric_name": None,
        "higher_is_better": run.higher_is_better,
        "baseline_metric": baseline_metric,
        "baseline_source": baseline_source,
        "best_metric": best_metric,
        "mode": mode,
        "source_solution": source_solution,
        "num_successful_candidates": len(succ),
        "evolutions": evolutions,
        "dead_ends_input": "analysis/dead_ends_input.json",
    }
    (analysis_dir / "quant_digest.json").write_text(json.dumps(digest, indent=2), encoding="utf-8")
    return digest


# ---------------------------------------------------------------------------
# Phase 2 driver (LLM agent)
# ---------------------------------------------------------------------------

def _render_prompt(path: Path, **kwargs) -> str:
    return path.read_text(encoding="utf-8").format(**kwargs)


def _image_exists(image: str) -> bool:
    """True if a local Docker image with this name/tag is present."""
    import subprocess
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True, timeout=30,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _agent_error(agent) -> str:
    detail = f"exit {getattr(agent, 'returncode', '?')}"
    if getattr(agent, "timed_out", False):
        detail += " (timeout)"
    stderr = getattr(agent, "stderr", None)
    if stderr:
        detail += f"\nstderr: {stderr[:2000]}"
    return detail


def run_phase2(run: Run, args, out_dir: Path, digest: dict) -> int:
    """Drive the containerized extraction agent to write the bundle. Returns a
    process-style exit code (0 = success).

    Self-contained: the only external dependency is the agent_wrappers
    framework primitives. Model/timeout/image come from this script's defaults
    (overridable via CLI), never from a task_config.json.
    """
    # Imported lazily so --analysis-only never needs the agent stack / Docker.
    from agent_wrappers import (
        CheckTier, TokenFileError, check_config, create_agent, create_container,
        remove_container,
    )

    # Phase 2 requires a working agent image. Fail early with an actionable
    # message instead of a cryptic Docker error from create_container.
    if not _image_exists(DEFAULT_AGENT_IMAGE):
        print(f"  ERROR: Docker image {DEFAULT_AGENT_IMAGE!r} not found. "
              "Build it with post_processing/build_image.sh.", file=sys.stderr)
        return 1

    prompt_path = Path(__file__).resolve().parent / "prompts" / "extract_evolutions.md"

    model = dict(MODEL_PRESETS[args.model])
    model["access_level"] = "full"
    token_file = getattr(args, f"{model['backend']}_token_file")
    model["token_file"] = str(Path(token_file).expanduser().absolute())

    system_prompt = _render_prompt(
        prompt_path,
        mode=digest["mode"],
        source_solution=digest["source_solution"] or "none",
        metric_direction=_metric_direction_text(run.higher_is_better),
        top_k=args.top_k,
        baseline_metric=digest["baseline_metric"],
        baseline_source=digest["baseline_source"],
        best_metric=digest["best_metric"],
        num_evolutions=len(digest["evolutions"]),
    )

    container_section = {
        "image": DEFAULT_AGENT_IMAGE,
        "memory": DEFAULT_CONTAINER_MEMORY,
        "pids_limit": DEFAULT_CONTAINER_PIDS_LIMIT,
        "gpu": False,
        "workdir": "/workspace",
        "mounts": [{"host": str(out_dir), "container": "/workspace", "mode": "rw"}],
    }
    agent_cfg = {
        "model": model,
        "label": "extract",
        "timeout": args.timeout,
        "verbose": args.verbose,
        "system_prompt": system_prompt,
        "container": container_section,
    }
    # This run has written out_dir, so the rerun needs --force.
    rerun = "the same command again" if args.force else "the same command again with --force"
    problems = check_config(agent_cfg, tier=CheckTier.HOST).problems
    if problems:
        print("  ERROR: agent check failed:", file=sys.stderr)
        for problem in problems:
            if problem.kind == "token_file":
                # The library's remedy names its config key; give ASLO's instead.
                path = model["token_file"]
                print(f"    {problem.message}. Put a valid token in {path}, then "
                      f"run {rerun}.", file=sys.stderr)
            else:
                print(f"    {problem}", file=sys.stderr)
        return 1
    agent_cfg["log_dir"] = str(out_dir / "analysis" / "_agent_log")

    print(f"  Running extraction agent ({digest['mode']} mode, "
          f"{len(digest['evolutions'])} evolutions, image={DEFAULT_AGENT_IMAGE})...")
    ctr = create_container(agent_cfg, name="extract_evolutions")
    try:
        try:
            agent = create_agent(agent_cfg, container=ctr)
            agent.send_message("Engage.", tag="PROMPT")
        except TokenFileError as exc:
            # The launch reads the token file, which the check above only
            # looked at; reported as that check reports it.
            print(f"  ERROR: agent check failed:\n    {exc.issue.message}. Put a valid "
                  f"token in {model['token_file']}, then run {rerun}.",
                  file=sys.stderr)
            return 1
        agent.wait()
        if agent.returncode != 0:
            print(f"  ERROR: extraction agent failed ({_agent_error(agent)})", file=sys.stderr)
            return 1
    finally:
        try:
            remove_container(ctr.name)
        except Exception:
            pass

    manifest = out_dir / "manifest.json"
    if not manifest.exists():
        print(f"  ERROR: agent finished but {manifest} was not written", file=sys.stderr)
        return 1
    print(f"  Bundle written to {out_dir}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract generational 'evolutions' from a finished aslo run.")
    parser.add_argument("workspace_dir", help="Path to the run's workspaces directory")
    parser.add_argument("--solution", metavar="genXX-MMMM|best",
                        help="Decompose mode: extract the ancestry of this solution "
                             "('best' picks the global best). Omit for rank mode.")
    parser.add_argument("--top-k", type=int, default=8,
                        help="Rank mode: number of top evolutions (default 8)")
    parser.add_argument("--min-delta", type=float, default=0.0,
                        help="Drop leaps whose marginal_delta is <= this (noise gate)")
    parser.add_argument("--out", help="Output bundle dir (default <workspace_dir>/evolutions_bundle)")
    parser.add_argument("--force", action="store_true",
                        help="Allow writing into a non-empty output dir")
    parser.add_argument("--analysis-only", action="store_true",
                        help="Run Phase 1 only (no LLM agent / Docker)")
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS), default=DEFAULT_MODEL,
                        help="Extraction agent backend: 'claude' (opus 5.5, xhigh) or "
                             f"'codex' (gpt-6-astra, xhigh). Default {DEFAULT_MODEL}.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help=f"Extraction agent timeout in seconds (default {DEFAULT_TIMEOUT:g})")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose extraction agent logging")
    for backend in ("claude", "codex"):
        parser.add_argument(f"--{backend}-token-file", metavar="PATH",
                            help=f"File holding the {backend} token, for --model {backend}")
    args = parser.parse_args(argv)
    backend = MODEL_PRESETS[args.model]["backend"]
    if not args.analysis_only and not getattr(args, f"{backend}_token_file"):
        parser.error(f"--{backend}-token-file is required unless --analysis-only")

    workspace_dir = Path(args.workspace_dir).resolve()
    if not workspace_dir.is_dir():
        print(f"ERROR: {workspace_dir} is not a directory", file=sys.stderr)
        return 2

    out_dir = Path(args.out).resolve() if args.out else (workspace_dir / "evolutions_bundle")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"ERROR: output dir {out_dir} is not empty (use --force to overwrite)", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        run = Run(workspace_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    print(f"Extracting evolutions from {workspace_dir}")
    digest = run_phase1(run, args, out_dir)
    print(f"  Phase 1: {len(digest['evolutions'])} evolutions selected "
          f"(baseline={digest['baseline_metric']} [{digest['baseline_source']}], "
          f"best={digest['best_metric']})")
    print(f"  Analysis artifacts in {out_dir / 'analysis'}")

    if args.analysis_only:
        print("  --analysis-only: skipping extraction agent.")
        return 0

    return run_phase2(run, args, out_dir, digest)


if __name__ == "__main__":
    sys.exit(main())
