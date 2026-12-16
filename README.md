# ASLO for Aerial

> **ASLO 0.2 is a research preview and the initial release of the tool under
> the Apache 2.0 license.** It is still evolving:
>
> - The config format, task layout and command lines may change between
>   versions.
> - It has been validated on a limited set of Ubuntu-based platforms.
> - Results vary with the model, the task and the run.

ASLO (Agentic System Level Optimizer) deploys parallel coding agents (Claude
Code, Codex) to optimize latency-critical C/C++/CUDA code. A manager agent
diagnoses bottlenecks; workers implement and benchmark fixes inside Docker
containers; results feed a generational loop that converges on the
lowest-latency correct solution. An LLM constraint auditor rejects
benchmark-gaming shortcuts, ensuring optimizations generalize beyond the test
harness.

Two optimization modes:

- **Extracted** -- agents write standalone solutions to self-contained
  performance challenges (e.g., the fastest FFT).
- **Inplace** -- agents edit source files directly inside a pre-built
  production codebase (e.g., NVIDIA Aerial cuPHY from
  [Aerial CUDA-Accelerated RAN (ACAR)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)),
  compile, profile with nsys/ncu/perf, and iterate autonomously, producing
  reviewable git patches backed by incremental cmake/ninja rebuilds.

## Prerequisites

This project depends on [`agent_wrappers`](external/agent_wrappers), which
manages agent lifecycle and Docker containers, and sets each CLI's credential
variable. If `external/agent_wrappers` is empty, run
`git submodule update --init`. Then, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e "./external/agent_wrappers[mcp]"
bash external/agent_wrappers/examples/run_examples.sh \
    --claude-token-file ~/tokens/claude.token \
    --codex-token-file ~/tokens/codex.token
```

The `.venv` lives at the aslo root (ignored by Git); activate it before running
`run.sh` or `orchestrator.py`.

Running the examples verifies that your token files (see
[Credentials](#credentials)) authenticate the agent backends (Claude Code
and/or Codex) and that Docker is working. To verify a gateway route instead,
register a [provider](#external-providers) and export its key first.
See the [agent_wrappers README](external/agent_wrappers/README.md) for
providers, extras, and troubleshooting (use the aslo root `.venv` above rather
than one inside `external/agent_wrappers`).

> **Agent CLI terms:** ASLO can use Anthropic's Claude Code CLI and OpenAI's
> Codex CLI as agent backends. Neither is included in or distributed with ASLO.
> The Dockerfiles in this repository download them from npm
> (`@anthropic-ai/claude-code`, `@openai/codex`) when you build the task and
> post-processing images, so those images contain both CLIs. Claude Code is
> proprietary Anthropic software. Use of both CLIs is subject to
> [Anthropic's](https://code.claude.com/docs/en/legal-and-compliance) and
> [OpenAI's](https://openai.com/policies/) terms, respectively, for the account
> you use. You are responsible for reviewing and accepting those terms before
> using ASLO with either CLI.

GPU tasks (e.g., `fft_gpu`) additionally require an
NVIDIA GPU and
[nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the host. GPU tooling (CUDA toolkit, nsys, ncu) is built into each task's
Docker image. The GPU task images use ACAR 26.2's CUDA 13.3 / Ubuntu 24.04
base, so the host driver must support CUDA 13.3. `fft_cpu` also needs the GPU
and the same CUDA base: its candidate runs on the CPU, but its harness
generates inputs and its double-precision cuFFT correctness reference on the
GPU. The `fft_cpu` image installs perf for the build host's kernel, so build it
on a host running the same kernel as the hosts that will run it (a kernel
Ubuntu 24.04 packages linux-tools for). The ACAR inplace examples build on
ACAR's own devel image instead.

ASLO starts its containers with `--cap-add PERFMON` (see
[`task_config.json`](#task_configjson)), which needs Docker Engine 23.0 or
later and Linux 5.8 or later on the host. An Ubuntu generic kernel older than
6.8.0-98 (24.04) or 5.15.0-170 (22.04) also refuses perf in these containers
at Ubuntu's default `kernel.perf_event_paranoid=4`
([Launchpad bug 2131046](https://bugs.launchpad.net/bugs/2131046), which
lists the fixed versions of Ubuntu's other kernels): update the kernel or
set `kernel.perf_event_paranoid=3` on the host.

## Credentials

Claude and Codex agents authenticate with a token file that you pass on the
command line:

| Backend | Flag |
|---------|------|
| `claude` | `--claude-token-file PATH` |
| `codex` | `--codex-token-file PATH` |

    ./run.sh tasks/fft_gpu --claude-token-file ~/tokens/claude.token

Pass the flag for each backend your task uses; models that go through a
[provider](#external-providers) don't need one. To create the token files, see
agent_wrappers' [Creating a token file](external/agent_wrappers/README.md#creating-a-token-file).
Use your own token; don't share token files or use them to run agents for
other people.

If a token stops working during a run, the run stops with
`[AGENT CHECK FAILED]` at the end of the generation it was running and discards
that generation. Put a valid token in the file and run the same command again;
it redoes that generation and continues from there.

The token-file flags only supply credentials: `task_config.json` selects the
backend, and the shipped tasks use Claude. To run a task with Codex:

1. In `task_config.json`, set `worker.model` and `manager.model` (and any
   `manager.ideas_model`, `manager.eval_model` or `manager.summarize_model`
   override) to a Codex model, e.g.
   `{"backend": "codex", "name": "gpt-6-astra", "effort": "xhigh"}`.
   Remove the Claude-only keys (`max_thinking_tokens`, `max_output_tokens`,
   `permission_mode`, `show_thinking_summaries`); validation rejects them in a
   Codex model block.
2. Install the `agent-bwrap` AppArmor profile on the host once, from the ASLO
   root: `sudo external/agent_wrappers/scripts/install-agent-apparmor.sh`.
   Codex's read-only sandbox, which the summarize stage and the constraint
   auditor use, needs it, and the startup preflight fails without it. Claude
   does not use it. The profile changes how Codex containers start (see
   [Security](#security)).
3. Pass `--codex-token-file` instead of `--claude-token-file`.

## Quick start

> **GPU profiling:** ASLO starts its containers without Docker's
> `--privileged` flag. For Nsight Compute (ncu) to work in them, run
> `sudo external/agent_wrappers/scripts/enable-gpu-profiling.sh` once on the
> host, then reload the NVIDIA driver or reboot. The orchestrator prints a
> warning at startup when a GPU task runs on a host that still needs this. See
> [Security](#security) for what an agent can do in its container.

### Extracted task (fft_gpu)

```bash
# 1. Build the task's Docker image
cd tasks/fft_gpu/docker
./build_agent_container.sh
cd ../../..

# 2. Run (see Credentials for the token file)
python3 orchestrator.py tasks/fft_gpu --claude-token-file ~/tokens/claude.token
```

### Inplace tasks

Inplace tasks edit source files directly inside a pre-built production codebase.
The Docker image bakes in the full source tree, so the build step is heavier and
requires access to that codebase. ACAR releases include inplace examples,
with their own instructions for building and running them (see
[Inplace mode](#inplace-mode)). A task can live outside this repository; pass
its directory to the orchestrator:

```bash
python3 orchestrator.py /path/to/task_dir --claude-token-file ~/tokens/claude.token
```

### Outputs and monitoring

For any task, outputs land in `<task_dir>/workspaces/` (configurable via
`workspace_path` in the task config):

- `genNN-MMMM/` directories with solution files, `result.json`, and journal logs
- `leaderboard.json` -- best candidates per idea cluster
- `results_summary.json` -- per-candidate summaries across all generations

Single-agent baseline runners write labeled results under
`tasks/<task>/baseline/runs/<label>/`. Pass `--label <label>` to name a run;
otherwise the runner generates `<task>_<backend>_<YYYYMMDD_HHMMSS>`. Baseline
run outputs are gitignored. The ACAR inplace examples document their own
baseline output locations.

View the leaderboard in a browser (starts a local server at
`http://localhost:8000`):

```bash
python3 view_leaderboard.py -w tasks/fft_gpu/workspaces
# optional: --port 9000
```

Monitor live worker progress in a second terminal:

```bash
python3 status_display.py tasks/fft_gpu/workspaces
```

**Resuming:** re-run the same command after an interruption. The orchestrator
detects the existing `leaderboard.json` and continues from there; a generation
that hadn't finished, including its agent check, is redone.

## How it works

```
orchestrator.py
  ├─ Idea generation       LLM agent proposes optimization targets
  ├─ Worker agents         full coding agents: compile, profile, edit, iterate
  ├─ Post-hoc eval         re-evaluates in a dedicated container (authoritative metric)
  ├─ Constraint auditor    LLM agent reviews code against task rules, rejects gaming
  ├─ Summarization         separate LLM agent extracts learnings for the next generation
  └─ Leaderboard           clusters candidates by idea, tracks best metric
```

Each generation proceeds through six phases:

1. **Idea generation** -- an LLM agent proposes `num_ideas` distinct
   optimization targets. Each idea specifies a bottleneck, structural
   inefficiency, direction, estimated headroom, and relevant source files.
   Subsequent generations incorporate learnings from prior workers' results.
2. **Worker dispatch** -- ideas are distributed across workers
   (`population_size / num_ideas` workers per idea), launched in batches of
   `max_parallel`. Each worker is a full coding agent CLI session (Claude Code
   or Codex) inside a Docker container: it autonomously writes code, compiles,
   profiles, fixes issues, and iterates. Workers benchmark their solutions via
   MCP (Model Context Protocol) evaluation tools.
3. **Post-hoc evaluation** -- after each batch of workers completes, the
   orchestrator re-evaluates every candidate in a separate dedicated container
   to produce the authoritative metric, independent of the worker's environment.
4. **Constraint auditing** (if configured) -- a separate LLM agent reads the
   actual code changes (the full source for extracted tasks, or the git diff
   for inplace tasks), checks each task constraint against concrete code
   evidence, and rejects solutions that game the benchmark. If the auditor's
   output can't be parsed, the candidate is rejected rather than allowed through.
5. **Summarization** -- a separate LLM agent reads all solutions, extracts
   structured learnings (with fallback to worker reasoning logs), and writes
   concise summaries. These learnings are fed forward so each generation
   builds on what previous agents explored and discovered.
6. **Leaderboard update** -- candidates are clustered by idea; the best
   metric per cluster and overall is tracked in `leaderboard.json`.

## Profile-driven methodology

The system separates **diagnosis** (what is slow and why) from **implementation**
(how to fix it). This separation is enforced at the prompt level:

**Idea generation: structured triage, not implementation design.** The idea
agent identifies optimization targets as structured objects -- bottleneck location,
structural inefficiency, estimated headroom, and relevant files -- but is
explicitly prohibited from prescribing implementations (no APIs, no code
snippets, no parallelization strategies). Workers receive a diagnosis and
determine the approach independently.

**Workers: profile first, then implement.** Before writing any optimization,
workers profile their target to determine where the bottleneck actually is.
If profiling reveals no meaningful headroom (target is already near theoretical
peak), the worker documents the finding and finishes early rather than spending
the full time budget on a dead end.

**Workers: validate improvements.** After a successful optimization, workers
re-profile to confirm the speedup comes from the intended component, not a
measurement artifact.

**Structured learnings across generations.** Each worker writes a
`learnings.json` before finishing: failure modes, blockers, non-obvious
constraints, and per-kernel roofline analysis. The summarization agent extracts
these and feeds them into the next generation's idea prompt, so future
agents don't rediscover known dead ends. The ideas-from-results prompt is
roofline-aware -- if a target is known to be near peak throughput (>85% of
roofline), the idea agent will not propose further optimization of it.

## Optimization modes

### Inplace

Workers edit source files directly inside a pre-built production source tree
(e.g., NVIDIA Aerial cuPHY at `/opt/nvidia/cuBB`). The container image
pre-builds the full source tree and creates a synthetic git baseline. Agents
explore the tree, edit source files in-place, and call `run_evaluation()`. The
eval server runs a targeted cmake/ninja rebuild (recompiling only affected
shared libraries and the benchmark binary), executes the benchmark across all
configured patterns, validates correctness, and captures the agent's changes
as `solution.patch` (`git diff HEAD`). Post-hoc evaluation replays the patch
against a clean tree to confirm reproducibility.

Use this mode to optimize latency in an existing production codebase. Set
`mode: "inplace"` and `source_root` in the task config.

### Extracted

Workers write a standalone solution file (e.g., `solution.cpp`, `solution.cu`).
The eval server compiles, validates correctness, and benchmarks. Use this mode
for self-contained performance challenges, such as implementing the fastest
FFT.

Tasks can optionally provide a starting solution (`starting_solution_dir` in
config) so that workers begin with a known-good implementation and improve it,
rather than writing from scratch.

## Example tasks

Constraint checks prevent benchmark-specific gaming, ensuring optimizations
generalize beyond the test configurations.

### Extracted mode

| Task | Target | Language | Metric |
|------|--------|----------|--------|
| `fft_cpu` | Forward complex FFT on CPU (single-threaded) | C++ | avg duration (us), lower is better |
| `fft_gpu` | Forward complex FFT on GPU | CUDA | avg duration (us), lower is better |

See [`tasks/fft_cpu/README.md`](tasks/fft_cpu/README.md) and
[`tasks/fft_gpu/README.md`](tasks/fft_gpu/README.md) for each task's verification
loop and reference timings (CPU FFT libraries single-threaded, and cuFFT).

### Inplace mode

Inplace examples for ACAR (cuPHY) ship with ACAR itself, starting with ACAR
26.3; see the latest release in the
[ACAR repository](https://github.com/NVIDIA/aerial-cuda-accelerated-ran).
This version of ASLO is compatible with the ACAR 26.3 release examples.

Inplace tasks operate on the full cuPHY source tree. Typically, each
evaluation rebuilds the affected shared libraries, runs the benchmark with
many iterations per configuration, and gates on correctness before reporting
timing, with nsys/ncu/perf profiling exposed to agents as MCP tools.

## Measurement integrity

The system is designed for optimization decisions based on microsecond-level
timing differences. Three features ensure metrics are trustworthy:

- **Post-hoc evaluation** -- every candidate is re-evaluated in a dedicated
  container, independent of the worker's environment, producing the
  authoritative metric.
- **Serialized benchmarking** -- when `serialize_evaluation` is enabled
  (recommended for GPU tasks), evaluations are locked to one-at-a-time via
  `fcntl.flock` on a shared coordination volume, eliminating timing noise
  from resource contention.
- **LLM constraint auditing** -- a separate LLM agent reads the actual code
  changes and checks each plain-English constraint rule against concrete code
  evidence. This catches "fast but cheating" optimizations (caching across
  iterations, hardcoding benchmark values, exploiting harness-specific
  patterns) that pass all functional tests. Because constraints are
  plain-English statements in the task config, domain engineers can add new
  rules without writing validation code.

## Post-processing

Post-hoc tools that turn a finished run's `workspaces/` directory into useful
artifacts live in [`post_processing/`](post_processing/):

- `extract_evolutions.py` -- extract a run's measurable "evolutions" into an
  `evolutions_bundle/` for a downstream integration agent.
- `estimate_cost.py` -- estimate API costs from agent token usage.
- `extract_workspace_trace.py` -- export worker journals to a Chrome/Perfetto trace.

Tools that drive an LLM agent run it inside the generic `aslo_post_processing`
container image (build once with `post_processing/build_image.sh`). See
[`post_processing/README.md`](post_processing/README.md) for full usage.

## Repository layout

```
├── orchestrator.py              # Generational loop, Docker lifecycle, constraint checks
├── config.py                    # TaskConfig dataclass tree + task_config.json loader
├── leaderboard.py               # Clustered leaderboard (candidates, persistence)
├── view_leaderboard.py          # Local HTTP viewer for leaderboard.json
├── status_display.py            # Live terminal dashboard for monitoring workers
├── run.sh                       # Entry point: ./run.sh tasks/<task_name> [token-file flags]
├── external/agent_wrappers/     # agent_wrappers: agent lifecycle, Docker, credentials
├── post_processing/             # Post-hoc tools (see post_processing/README.md)
│   ├── extract_evolutions.py    # Extract a run's "evolutions" bundle (LLM Phase 2)
│   ├── estimate_cost.py         # API cost estimation from workspace journals
│   ├── extract_workspace_trace.py # Export journals to Chrome trace JSON (chrome://tracing)
│   ├── Dockerfile               # Generic post-processing agent image (aslo_post_processing)
│   ├── build_image.sh           # Build the aslo_post_processing image
│   └── prompts/extract_evolutions.md  # Phase 2 extraction agent prompt
├── prompts/
│   ├── worker.md                # Worker system prompt (extracted mode)
│   ├── worker_inplace.md        # Worker system prompt (inplace mode)
│   ├── ideas_initial.md         # Manager: first-generation idea prompt
│   ├── ideas_from_results.md    # Manager: subsequent-generation idea prompt
│   └── summarize.md             # Manager: summarize implementations
└── tasks/
    ├── fft_cpu/                    # FFT optimization (CPU, C++)
    └── fft_gpu/                    # FFT optimization (GPU, CUDA)
```

## Creating a new task

The easiest way to create a new task is to point an AI agent at an existing
task (e.g., `tasks/fft_gpu/`) as a model and explain what you want to
optimize. Focus on the validation and constraints -- how to determine
correctness and what the metric is.

Every task is a self-contained directory (conventionally under `tasks/`; any
path can be passed to `orchestrator.py`). The structure:

```
tasks/<task_name>/
  task_config.json              required -- orchestrator configuration
  prompt.md                     required -- describes the optimization target for workers
  eval/                         required -- mounted at /workspace/eval in containers
    mcp_server.py               optional -- auto-detected; if present, wired as MCP server
    ...                         task-specific eval tooling (build scripts, configs, etc.)
  docker/
    dockerfile_agent_container  required -- container image definition
    build_agent_container.sh    required -- image build script
```

The orchestrator auto-detects `eval/mcp_server.py` and generates MCP wiring at
runtime. The prompt file defaults to `prompt.md` (configurable via
`prompt_file` in the task config). The eval directory is always mounted at
`/workspace/eval` (read-only). See `tasks/fft_gpu/` for a complete example of
an extracted task and the ACAR examples ([Inplace mode](#inplace-mode)) for
inplace tasks.

### `task_config.json`

The authoritative schema lives in `config.py` (`TaskConfig` dataclass tree).
The orchestrator validates it at startup with strict mode -- unknown keys are
rejected and missing required fields produce clear error messages.

Only `container`, `worker`, and `manager` are required; everything else has
defaults. Minimal example:

```jsonc
{
  "container": {
    "image": "agent_fft_gpu",
    "memory": "16g",
    "pids_limit": 4096,
    "gpu": true
  },
  "worker": {
    "model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
    "timeout": 1200
  },
  "manager": {
    "model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"}
  },

  // Task-specific (defaults shown in config.py)
  "solution_file": "solution.cu",
  "build_file": "build.sh",
  "mode": "extracted",
  "serialize_evaluation": true,
  "population_size": 16,
  "num_ideas": 8,
  "num_generations": 4,
  "max_parallel": 16
}
```

The `model` block is passed through verbatim to `agent_wrappers` -- see its
README for valid backends, model names, and all model keys. See
`tasks/fft_gpu/task_config.json` for a complete real-world example, or
`config.py` for the full schema with all defaults.

`"privileged"` in the `container` block (default `false`) sets how every
container of an orchestrator run starts, and of the `fft_cpu` and `fft_gpu`
baseline runners:

| `privileged` | Every container | Codex containers also get |
|--------------|-----------------|---------------------------|
| `false` | `--cap-add PERFMON` | `--security-opt apparmor=agent-bwrap --security-opt seccomp=unconfined` |
| `true` | `--privileged` | `--security-opt apparmor=agent-bwrap` |

The Codex column applies only when the host has the `agent-bwrap` AppArmor
profile, which Codex's read-only stages (summarize, the constraint auditor)
require (see [Credentials](#credentials)).
With `false`, perf needs no host change on a current kernel (see
[Prerequisites](#prerequisites)), and ncu needs the host's
NVIDIA driver to allow GPU profiling without `CAP_SYS_ADMIN`:
`external/agent_wrappers/scripts/enable-gpu-profiling.sh` is an example that
sets it. `true` needs no host change for ncu, but gives an agent root-level
access to the host (see [Security](#security)). Post-processing containers
always start without `--privileged`.

Known costs of `false`, measured on an Ubuntu 24.04 arm64 host: only one
`perf record` can run on the host at a time (ASLO's perf tools already take
turns when `serialize_evaluation` is `true`), perf has no tracepoint events
or kernel symbol names, and `numactl` fails (`get_mempolicy: Operation not
permitted`) under Docker's seccomp profile (every container except a Codex
one on a host with the `agent-bwrap` profile). Anything else that needs a
capability Docker does not grant by default also needs `true`.

Startup validates every stage's model, credentials, Docker prerequisites, and
sandbox requirements, then runs one short real turn for each distinct runtime
configuration. Probe journals are stored in `_manager_preflight_*` directories
under the configured workspace so their token usage remains in run accounting.

#### External providers

A model without `provider` authenticates with a token file (see
[Credentials](#credentials)). Adding `provider` to a model routes it through an
external gateway instead -- what CI uses, since it has no token files:

```jsonc
{
  "worker": {
    "model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "low",
              "provider": "my_gateway"}
  }
}
```

The `model` block is passed through to `agent_wrappers`, which owns providers
entirely -- see the
[agent_wrappers README](external/agent_wrappers/README.md#providers)
and its [provider documentation](external/agent_wrappers/docs/providers.md),
which covers writing a provider file for your gateway.
Two consequences: under a provider `name` is a key from the provider's file
rather than a first-party model name, and the `effort` you write may not be the
one sent.

Things to keep in mind:

- **Export the provider's key in the shell you launch `orchestrator.py` from**
  (the variable its file names in `api_key_env`). It is forwarded into containers by name;
  `env_vars` rejects credential-shaped names.
- **`provider` is per model block.** Stages without their own block inherit
  whichever one they fall back to, so `tasks/fft_gpu` covers five stages with
  two declarations.
- **The startup `[MODELS]` report names each stage's credential**: its provider,
  or the token-file flag and path, so a half-converted config shows up before it
  costs anything.

An unexported key, an unknown provider, an unmapped model name, or a model named
on the wrong backend all fail the preflight at startup rather than partway into
a generation.

#### Heterogeneous models (model pools)

Every `model` field is overloaded: supply a **single object** (homogeneous, the
default) or a **list of objects** (a model pool). A single object is treated as
a one-element pool, so existing configs keep working unchanged. Mixing model
families (e.g. Claude Fable, Claude Opus, GPT-5.6) tends to produce more
complete optimizations -- different models surface different ideas and
implement them differently.

Stages differ in whether they are pool-capable:

| Stage | Field | Pool? | Behavior |
|-------|-------|-------|----------|
| Workers | `worker.model` | yes | Assigned per (idea, replica) so multiple workers on the same idea cover different models (execution diversity). |
| Ideas | `manager.ideas_model` | yes | Pooled models run **sequentially**; each sees the ideas already proposed this round and is told to avoid overlap. `num_ideas` is split into even per-model shares (remainder to earlier models). |
| Manager fallback | `manager.model` | no | Single. Used by any manager stage without its own override. |
| Eval + constraint audit | `manager.eval_model` | no | Single, shared by both (one container). Kept fixed for comparable, consistent scoring -- pooled auditors are intentionally not supported. |
| Summarize | `manager.summarize_model` | no | Single. |

Unset overrides (`ideas_model`, `eval_model`, `summarize_model`) fall back to
`manager.model`. Single-only fields reject a multi-entry list at load time.
`manager.model` is required unless all three overrides are set (with every
stage explicitly overridden there is nothing left to fall back for, so it may
be omitted).

At startup the orchestrator prints and logs (`manager.log`, `[MODELS]`) the
resolved model per stage, and each generation logs the idea->model and
worker->model distributions (`[IDEAS MODEL DISTRIBUTION]`,
`[WORKERS MODEL DISTRIBUTION]`). Each candidate records its producing worker
model, surfaced as `backend/name/effort` in the leaderboard viewer and live
status dashboard.

**Cross-backend requirement:** every backend used by any pool must be able to
authenticate. For a model without `provider` that means the token-file flag for
its backend (`--claude-token-file`, `--codex-token-file`); for a model with one,
the provider's key. Since it is per model, a pool can mix the two. The orchestrator preflights whichever applies to
each and fails fast at startup rather than partway into a generation.

```jsonc
"worker": {
  "model": [
    {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
    {"backend": "codex",  "name": "gpt-6-astra",     "effort": "xhigh"},
    {"backend": "claude", "name": "claude-fable-5"}
  ]
},
"manager": {
  "model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
  "ideas_model": [
    {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
    {"backend": "codex",  "name": "gpt-6-astra",     "effort": "xhigh"}
  ]
  // eval_model / summarize_model omitted -> fall back to manager.model
}
```

> **Claude permission mode:** Claude agents launch with
> `--permission-mode auto` by default. To use `--dangerously-skip-permissions`
> instead, set `"permission_mode": "bypass"` on every Claude model entry: each
> entry of `worker.model` and `manager.model`, and, when they are set, of
> `manager.ideas_model`, `manager.eval_model` and `manager.summarize_model`.
>
> ```jsonc
> "worker":  { "model": { "backend": "claude", "name": "...", "permission_mode": "bypass" } },
> "manager": { "model": { "backend": "claude", "name": "...", "permission_mode": "bypass" } }
> ```

### Eval MCP server

The eval MCP server is the single source of truth for evaluation. The
interface is flexible -- each task defines whatever tools make sense for its
workload. The only requirement is the return format convention for evaluation:

```
SUCCESS, <metric>
FAILURE, <error>
```

Tasks follow these patterns:

```python
# Extracted tasks (fft_cpu, fft_gpu)
def run_evaluation(solution_path: str, build_path: str) -> str: ...

# Inplace tasks (e.g., the ACAR examples)
# "" (default) evaluates the live tree; a path applies that patch to a clean tree first
def run_evaluation(patch_path: str = "") -> str: ...

# Metric metadata (all tasks)
def get_metric_info() -> str: ...
#   Returns: {"higher_is_better": false, "metric_name": "...", "description": "..."}
```

Tasks may expose additional MCP tools for profiling (e.g., `run_nsys_profile`,
`run_ncu_profile`, `run_perf_profile`, `run_perf_hotspots`) enabling agents to
do profile-guided optimization rather than blind trial-and-error.

### Docker image requirements

The image must have:

1. All task-specific dependencies -- compilation toolchains (g++, nvcc, cmake),
   profiling tools (nsys, ncu, perf), and any libraries the workload requires.
2. An agent CLI installed (e.g., Claude Code, Codex), with Claude's
   auto-updates disabled (`DISABLE_AUTOUPDATER=1`, `DISABLE_UPDATES=1`).
3. `mcp[cli]` 1.x installed, pinned to the `mcp` version below (currently
   `pip install "mcp[cli]==1.30.0"`; on Ubuntu 24.04 the system Python also
   needs `--break-system-packages`). The FFT eval servers import
   `mcp.server.fastmcp`, which mcp 2.x removed.
4. A working Python 3 interpreter.
5. `sudo` -- `mcp_utils` runs ncu and perf as `sudo -E`, and agent_wrappers
   grants the agent user passwordless sudo only when sudo is installed.

`mcp_utils` writes profiler reports and Nsight scratch files (`TMPDIR`) to a
private directory per MCP server process (mode 0700, removed at exit), not to
fixed `/tmp` paths. It is still built for agent containers: it relies on
passwordless sudo, and its timing runs rely on the `/coordination` lock to keep
other work off the GPU.

The agent images (task and post-processing) pin Node, the agent CLIs and `mcp`
to the versions in `external/agent_wrappers/containers/versions.json`,
the toolchain agent_wrappers is tested against; keep new images on the same pins.

For inplace tasks, the image also pre-builds the full source tree and
initializes a git baseline.

The orchestrator mounts:
- The candidate workspace directory at `/workspace` (read-write).
- The eval directory at `/workspace/eval` (read-only).
- `mcp_utils/` at `/workspace/mcp_utils` (read-only).
- A shared coordination directory at `/coordination` (read-write) -- used for
  benchmark serialization locks when `serialize_evaluation` is enabled.

## Contribution Guidelines
- This project is not accepting contributions at this time.

## Security
- Vulnerability disclosure: [SECURITY.md](SECURITY.md)
- **Do not file public issues for security reports.**

**Container privileges.** By default, ASLO starts every agent container
without Docker's `--privileged` flag. So that the CPU and GPU profilers work,
each container gets the `PERFMON` capability and the agent user gets
passwordless sudo. On a host with the `agent-bwrap` AppArmor profile, a Codex
container also runs with Docker's seccomp filter off and without Docker's
default AppArmor confinement, which Codex's own sandbox needs. These containers
are not a hardened sandbox: treat an agent as root inside its container.
`PERFMON` is not limited to the container: with it, perf in a container can
also measure the host's other processes. The host step for ncu applies to the
whole host: it lets every user and container read GPU performance counters,
which the NVIDIA driver restricts to admin users by default.

Setting `"privileged": true` in the task's `container` block (see
[`task_config.json`](#task_configjson)) starts the containers with
`--privileged` instead. An agent in such a container has root-level access to
the host. Use it only on a machine where that is acceptable, such as a
dedicated development or lab system.

Task eval code (`tasks/<task>/eval/`) and `mcp_utils/` are code the operator
chooses to run. ASLO runs them inside the worker and evaluation containers,
with the privileges described above. The orchestrator also imports `mcp_utils`
on the host. ASLO does not check these directories for changes. Review this
code before running it, especially any task you did not write, and keep
`tasks/` and `mcp_utils/` where only you can change them. The eval directory
and `mcp_utils/` are mounted read-only to prevent accidental edits, but that
is not a security boundary: root in a container started with
`"privileged": true` can remount them writable.

If you received ASLO as a release archive rather than cloning it from GitHub,
confirm the archive's SHA-256 before you use it (and before extracting any
later release) against the value NVIDIA gives you separately from the
archive, for example in the delivery email:

```bash
echo "<SHA-256 from NVIDIA>  aslo-<version>.tar.gz" | sha256sum -c -
# macOS: replace sha256sum with shasum -a 256
```

Do not rely only on a `.sha256` file that arrives with the archive: anyone who
could change the archive could change that file too. If the values differ, do
not use the archive and contact NVIDIA.

## License
This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

The `external/agent_wrappers` directory contains NVIDIA's agent_wrappers
library, which is developed in its own NVIDIA repository and is also licensed
under the Apache License 2.0. Its complete source is included in this
distribution under `external/agent_wrappers`, and its license is at
[external/agent_wrappers/LICENSE](external/agent_wrappers/LICENSE).

**Note**: Some dependencies may have different licenses. The Docker images used by this project download NVIDIA and third-party software governed by their own licenses and terms.
