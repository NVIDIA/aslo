# Post-processing tools

Standalone, post-hoc tools that turn a finished aslo run into useful artifacts.
Each reads only a run's own `workspaces/` directory (the dir containing
`leaderboard.json`, `results_summary.json`, the `genNN-MMMM/` worker dirs, and
optionally `baseline.json`) -- none of them read a task's `task_config.json`.

Run them from the `aslo/` repo root, e.g.:

```bash
python3 post_processing/estimate_cost.py tasks/fft_gpu/workspaces
```

| Tool | What it does | Needs Docker? |
| --- | --- | --- |
| `extract_evolutions.py` | Extract a run's measurable "evolutions" into an `evolutions_bundle/` | Phase 2 only |
| `estimate_cost.py` | Estimate API costs from agent token usage | No |
| `metric_plot.py` | Plot cumulative-best metric vs generation and vs cumulative cost | No |
| `extract_workspace_trace.py` | Export worker journals to a Chrome/Perfetto trace | No |

`estimate_cost.py` and `metric_plot.py` share their pricing/parsing primitives
via `cost_lib.py`, so the LiteLLM pricing lookup and token accounting live in
one place.

## Post-processing image

Tools that drive an LLM agent (currently `extract_evolutions.py` Phase 2) run
that agent inside a generic container image, `aslo_post_processing`, whose
build installs the agent CLIs (Claude Code + Codex) from npm. Build it once:

```bash
./build_image.sh
```

The agent only reads/writes text files in the mounted bundle, so the image has
no task source, no build steps, and no GPU dependency (the CUDA base just
matches the project's GPU agent images: ACAR 26.2's CUDA 13.3 on Ubuntu
24.04). `extract_evolutions.py` always uses
this image for Phase 2.

## extract_evolutions.py

Turns a finished run into an `evolutions_bundle/` -- a structured set of the
run's measurable "generational leaps" (evolutions) for a downstream integration
agent to consume.

```bash
python3 post_processing/extract_evolutions.py <workspace_dir> \
    --claude-token-file ~/tokens/claude.token [options]
```

`<workspace_dir>` (required) is the run's `workspaces/` directory. Phase 2
needs the token file for the `--model` backend (see
[Credentials](../README.md#credentials)); `--analysis-only` needs none.

### Modes

- **rank** (default): the top-k evolutions across the whole run by marginal
  delta (anchored leaps first; remaining slots filled by the best unanchored
  roots by absolute metric).
- **decompose** (`--solution <genXX-MMMM|best>`): the dominant `base_ref` spine
  from a chosen solution back to its root -- the ordered chain of leaps that
  produced it (`best` picks the global best).

### Phases

- **Phase 1** (deterministic, no LLM): loads the run, resolves the baseline
  (`baseline.json` else unanchored), builds the lineage DAG, computes per-node
  marginal deltas, selects evolutions, stages full solutions + context, and
  writes the `analysis/` artifacts. This is all `--analysis-only` does, and it
  runs with plain Python (no Docker).
- **Phase 2** (LLM agent in the `aslo_post_processing` container): reads the
  staged material and writes the human/agent-facing bundle. Skipped under
  `--analysis-only`. Validates that `manifest.json` was produced.

### Options

- `--solution <genXX-MMMM|best>` -- decompose mode (omit for rank mode).
- `--top-k N` -- rank mode: number of top evolutions (default 8).
- `--min-delta X` -- drop leaps whose marginal delta <= X (noise gate).
- `--out DIR` -- output bundle dir (default `<workspace_dir>/evolutions_bundle`).
- `--force` -- allow writing into a non-empty out dir.
- `--analysis-only` -- Phase 1 only; no Docker/agent.
- `--model {claude,codex}` -- extraction agent backend: `claude` (opus 5.5,
  xhigh) or `codex` (gpt-6-astra, xhigh). Default `claude`.
- `--claude-token-file PATH`, `--codex-token-file PATH` -- the token file for
  the `--model` backend; required unless `--analysis-only`.
- `--timeout SEC` -- agent timeout (default 3600).
- `--verbose` -- verbose agent logging.

### Outputs (`evolutions_bundle/`)

- `analysis/quant_digest.json` -- deterministic ranked evolutions + run-level
  metrics (the source of truth Phase 2 reads).
- `analysis/lineage.json` -- full DAG; `lineage.mermaid` -- full diagram;
  `lineage.focused.mermaid` + `lineage.html` -- selection-scoped diagram with a
  pan/zoom viewer (hover a node to see its solution summary).
- `analysis/staged/<NN-slug>/` -- per-evolution context (learnings,
  results_summary, profiling).
- `analysis/dead_ends_input.json`, `analysis/problem_statement.md`.
- `evidence/<NN-slug>.solution.<ext>` / `.base.<ext>` -- full solution code
  staged by Phase 1 (extension auto-detected from the run: `.cu`, `.patch`, ...).
- Agent-written (Phase 2): `manifest.json`, `OVERVIEW.md`,
  `evolutions/<NN-slug>.md` (one per evolution), `dead_ends.md`.

For runs without `baseline.json`, gen0 roots are "unanchored" (no marginal
delta) -- this is expected.

## estimate_cost.py

Estimates API costs from agent workspace `journal_stdout.jsonl` files.

```bash
python3 post_processing/estimate_cost.py <workspace_directory>
```

The script scans every `journal_stdout.jsonl`, including nested constraint
agents and older runs with sibling constraint directories. Failures and retries
count toward the total. Claude's final cumulative reported cost per session is
preferred, including zero and error results; multiple model entries are included
without also adding the session total. Codex completion events contribute token
usage once per turn, with reasoning included in output rather than charged again.

Both tools use the same selected cost for every journal: reported cost when
available, otherwise a standard-rate token estimate for the recorded model.
Output identifies reported, estimated, and unknown amounts. Missing usage or
pricing stays unknown; a partial total is labeled as a known subtotal. These
figures cover recorded agents and are not subscription invoices.
Interrupted Claude follow-up turns keep the last reported subtotal and mark
the journal incomplete until a result covers the subsequent activity.
When cumulative Claude costs and model usage are absent, token estimates sum
per-turn result usage, including turns after the last available cumulative result.

```bash
# Estimate costs for a completed run
python3 post_processing/estimate_cost.py tasks/fft_gpu/workspaces

# JSON output for scripting
python3 post_processing/estimate_cost.py tasks/fft_gpu/workspaces --json
```

Output includes total cost, breakdowns by model, role, and generation across
all agents, a separate overhead bucket, worker cost distribution, and token
totals. `--json` writes only JSON to stdout; progress and warnings go to stderr.
JSON retains `computed_cost` and `reported_cost`, and adds `selected_cost`, its
source, completeness, and the rates used. Reported-only costs need no price lookup.

Pricing data is fetched from LiteLLM's GitHub-hosted model pricing JSON and
cached at `~/.cache/aslo/litellm_pricing.json` (under `$XDG_CACHE_HOME` when
set) for 24 hours. A failed refresh uses an available cached table; absent model
rates are never replaced by another model's prices. Token estimates use standard
input, cache-read, cache-write, and output rates. Aggregate usage does not
establish request-specific context, cache-duration, region, or speed
adjustments, so estimated amounts are labeled accordingly.

## metric_plot.py

Plots how the best metric progresses across a run, and how much it cost to get
there. Takes one or more run `workspaces/` directories and writes a single
self-contained HTML file with two stacked plots:

1. Cumulative-best metric vs generation (categorical x-axis; if a run has a
   `baseline.json` with a numeric metric, it appears first as a `baseline`
   point).
2. Cumulative-best metric vs cumulative cost (the running sum of per-generation
   cost, before and including each generation; the baseline point, if any, sits
   at cost 0). Recorded baseline and preflight costs, including restart
   preflights, accrue at the next generation milestone according to journal
   timestamps. Costs without a known position appear in an `unassigned overhead`
   point at the end, preserving the final cost total without inventing a generation.

```bash
# Single run
python3 post_processing/metric_plot.py tasks/fft_gpu/workspaces_log2_25

# Compare multiple runs, custom legends, y-axis label, and a cuFFT reference line
python3 post_processing/metric_plot.py \
    tasks/fft_gpu/workspaces_log2_25 \
    tasks/fft_gpu/workspaces_log2_25_opus_9gen \
    --labels "Codex gpt-6-astra" "Claude opus-5-5" \
    --ylabel "Latency (us)" \
    --yref-values 529 --yref-labels "cuFFT (529 us)" \
    -o compare.html
```

- Positional `workspaces` -- one or more run directories (each with a
  `leaderboard.json`). Runs without one are skipped with a warning.
- `-o, --output` -- output HTML file (default `metric_plot.html`).
- `--title` -- page title.
- `--no-baseline` -- omit the baseline sample from both plots and compute
  cumulative best using generation metrics only. By default the baseline is
  included when available. Recorded baseline evaluation costs still count.
- `--cost-percent` -- show the cost axis as `100 × cumulative cost / maximum cost`,
  using one maximum across all plotted runs. The highest cost point is 100%;
  all-zero costs appear at 0%. The default axis uses USD. Dollar amounts remain
  in tooltips and accounting summaries; the generation plot is unchanged.
- `--ylabel` -- y-axis label (default derived from `higher_is_better`).
- `--labels` -- legend labels, one per workspace in the same order (default:
  each run's directory name). Put this flag last, after the workspaces.
- `--yref-values` / `--yref-labels` -- draw labeled horizontal (metric-axis)
  reference line(s) on both plots (e.g. a cuFFT baseline).
- `--xref-values` / `--xref-labels` -- draw labeled vertical, generation-based
  reference line(s) on the generation plot only (values are generation numbers).
  Each `*-values`/`*-labels` pair must be the same length.

The metric is the cumulative best-so-far (min or max per each run's
`higher_is_better` from its `leaderboard.json`); the y-axis direction label
must agree across runs. Per-generation cost includes all agents (workers and
every `_manager_*`), using the same accounting as `estimate_cost.py`. The final
cumulative dollar cost equals the report's known total, including overhead. The HTML
states the cost basis and whether any journal has unknown costs.

Rendering uses Plotly.js loaded from a CDN (like the `lineage.html` viewer), so
there is no Python plotting dependency. The data is embedded inline in the HTML,
but opening the file needs internet access to fetch the Plotly script from the
CDN.

## extract_workspace_trace.py

Converts worker `journal.txt` files into a Chrome JSON trace for the Perfetto
UI, so a run can be inspected as a timeline.

```bash
python3 post_processing/extract_workspace_trace.py tasks/fft_gpu/workspaces
python3 post_processing/extract_workspace_trace.py tasks/fft_gpu/workspaces -o trace.json
python3 post_processing/extract_workspace_trace.py tasks/fft_gpu/workspaces --gen gen00-
```

- `-o, --output` -- output JSON file (default `<workspace>/trace.json`).
- `--gen` -- generation prefix to export (e.g. `gen00-`); exports all if omitted.

Open the resulting JSON at <https://ui.perfetto.dev/>.
