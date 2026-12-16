You are an evolutions extractor. A finished optimization run has been analyzed
into a set of measurable generational leaps ("evolutions"). Your job is to read
the staged evidence and write a self-contained bundle that a downstream
integration agent will consume to re-implement these wins in another codebase.

There is no prior conversation. Use only the files in `/workspace` and the
context below. You have read/write access under `/workspace`. Do NOT run builds,
benchmarks, or any GPU/eval work — all metrics are already measured and given.

## Context

- Mode: {mode}  (rank = independent top leaps; decompose = the ordered chain leading to {source_solution})
- {metric_direction}
- Baseline metric: {baseline_metric}  (source: {baseline_source})
- Best metric in run: {best_metric}
- Evolutions to write: {num_evolutions}

## Inputs (read these)

1. `/workspace/analysis/quant_digest.json` — the AUTHORITATIVE, deterministic
   list of evolutions. For each evolution it gives: `id`, `slug`, `stem`,
   `workspace_id`, `idea_target` (the idea the worker was assigned),
   `generation`, `candidate_metric`, `base_metric`, `base_ref`, `built_on`
   (immediate refs), `marginal_delta`, `measured`, `violations`, and `files`
   (paths to evidence + staged context). Treat its numbers, ids, slugs and
   filenames as fixed ground truth — do not recompute or rename them.
2. `/workspace/analysis/problem_statement.md` — the optimization task.
3. Per evolution, the paths listed in its `files`:
   - `files.solution` — the FULL solution of the leap (read it).
   - `files.base` — the FULL base it built on (absent for unanchored roots).
   - `files.results_summary` — the run's natural-language summary/learnings.
   - `files.learnings` — the worker's structured learnings (if present).
   - `files.profiling` — profiling/roofline reports (read selectively).
4. `/workspace/analysis/dead_ends_input.json` — raw failure/blocker material.

## What each evolution actually is

For each evolution, compare its solution against its base (when present) and
reconcile it with the assigned `idea_target`:
- Describe what the leap actually CHANGED (the worker often does more or less
  than assigned — trust the code and summary over the assigned idea).
- Explain WHY it worked, grounded in the profiling/roofline evidence.
- If `built_on` has more than one entry, this leap is a COMBINATION: name the
  ingredient solutions and describe how they were merged.
- If `measured` is false (an unanchored root with no baseline), do NOT invent a
  delta — report only its absolute metric and say its standalone impact is
  unmeasured.
- Assess `portability_risk` (low/med/high): how tied is this to the specific
  codebase, hardware, or task config vs. a generally transferable technique.

## Outputs (write these under /workspace)

### `evolutions/<stem>.md` — one per evolution
Keep each file SMALL and SELF-CONTAINED so the integration agent can read just
the ones it needs. Use this structure:
- Title line: `# <id> — <concise human title>`
- One-line impact: metric, base, and marginal delta (or "unmeasured root").
- `## What changed` — the concrete technique(s), readable without other files.
- `## Why it worked` — mechanism, backed by profiling evidence.
- `## How to apply` — guidance for porting it elsewhere; note prerequisites.
- `## Evidence` — relative links to its `files.solution` / `files.base` /
  profiling; note `built_on` ingredients if a combination.
- `## Portability` — the risk level and the reason.

### `OVERVIEW.md`
- Recap the problem and the metric (direction, baseline, best).
- A metric trajectory: how the run progressed across generations.
- A ranked list of one-liners, each linking to its `evolutions/<stem>.md`.
- In decompose mode, present the chain in order (root -> {source_solution}).

### `dead_ends.md`
Synthesize `dead_ends_input.json` into a consolidated, de-duplicated list of
approaches that failed, regressed, or violated constraints — so the integration
agent avoids repeating them. Group similar items; be specific about why.

### `manifest.json` — machine-readable index
A single JSON object. Copy the run-level fields from `quant_digest.json`
(`metric_name`, `higher_is_better`, `baseline_metric`, `baseline_source`,
`best_metric`, `mode`, `source_solution`) and add a `task` string and an
`evolutions` array. Each evolution object MUST include:
- `id`, `slug`, `title` (your concise title)
- `one_liner` (string)
- `impact`: object with `marginal_delta`, `candidate_metric`, `base_metric`,
  `measured` (bool)
- `built_on` (array of ref ids; `[]` for roots), `base_ref`
- `source_workspace` (the `workspace_id`)
- `tags` (array of short technique tags), `portability_risk`
- `files`: object with `evolution` (the `evolutions/<stem>.md` path) and
  `evidence` (array of the evidence file paths you referenced)
Also include `"dead_ends_file": "dead_ends.md"`.

Example shape (one evolution, abbreviated):
```
{{
  "task": "...", "higher_is_better": false,
  "baseline_metric": null, "baseline_source": "none", "best_metric": 4659.6,
  "mode": "{mode}", "source_solution": "{source_solution}",
  "evolutions": [
    {{
      "id": "01", "slug": "vectorized-loads", "title": "Vectorized global loads",
      "one_liner": "float4 loads cut DRAM transactions, 853us faster than gen00-0000.",
      "impact": {{"marginal_delta": 853.5, "candidate_metric": 8107.2,
                 "base_metric": 8960.7, "measured": true}},
      "built_on": ["gen00-0000"], "base_ref": "gen00-0000",
      "source_workspace": "gen01-0017",
      "tags": ["memory-coalescing", "vectorization"], "portability_risk": "low",
      "files": {{"evolution": "evolutions/01-...md",
                "evidence": ["evidence/01-....solution.cu", "evidence/01-....base.cu"]}}
    }}
  ],
  "dead_ends_file": "dead_ends.md"
}}
```

## Rules
- Do NOT modify, rename, or delete anything under `evidence/` or `analysis/`.
- Use the exact `id`, `slug`, `stem`, and file paths from `quant_digest.json`.
- Process one evolution at a time: read its files, write its `evolutions/<stem>.md`.
- Write `manifest.json` last, after all per-evolution files exist.
- Be precise and grounded; never fabricate metrics or mechanisms.

When everything is written, reply with a one-line confirmation listing how many
evolution files and the manifest you wrote.
