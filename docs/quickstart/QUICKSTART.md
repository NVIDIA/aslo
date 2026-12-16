# ASLO 0.2 Quick Start Guide

Tested on Ubuntu 24.04, arm64 (aarch64), NVIDIA GH200 480GB, driver 610.57.04, 2026-11-05.

Research preview: see the note at the top of the README.

ASLO (Agentic System Level Optimizer) runs parallel coding agents that optimize
latency-critical C/C++/CUDA code: a manager agent proposes ideas, workers
implement and benchmark them in Docker containers, and a generational loop keeps
the fastest correct solution. This guide checks your machine, sets up ASLO 0.2
and runs the example task `fft_gpu`, in which Claude agents write a fast forward
FFT for one NVIDIA GPU; you end with a leaderboard and every candidate solution.

## Requirements

| Requirement | How to check | What you should see |
|---|---|---|
| OS and CPU architecture | `uname -sm` | `Linux aarch64` (arm64) or `Linux x86_64` (amd64); this guide was tested on arm64, Ubuntu 24.04. |
| GPU and driver | `nvidia-smi` | Your NVIDIA GPU, and in the header a CUDA version of 13.3 or later (`CUDA Version`, or `CUDA UMD Version` on newer drivers). [Driver downloads](https://www.nvidia.com/en-us/drivers/), [install guide](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/). |
| Docker | `docker info` | No permission error, without `sudo`. [Install](https://docs.docker.com/engine/install/), then [use as non-root](https://docs.docker.com/engine/install/linux-postinstall/). |
| NVIDIA Container Toolkit | `docker info` | `nvidia` on the `Runtimes:` line: ASLO starts GPU containers with `--runtime=nvidia`. [Install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). |
| Git | `git --version` | A version, such as `git version 2.43.0` on the test machine. Only step 1 uses it. [Install](https://git-scm.com/downloads). |
| Python | `python3 --version`; `import` line below | `Python 3.10` or later; the `import` line prints nothing when the [venv](https://docs.python.org/3/library/venv.html) module works (Debian and Ubuntu need `python3-venv`). |
| Disk space | The `df` line below | Room for two images (13.6 GB, 1.5 GB) and a run's output (4.2 GB for 3 generations), all measured on the test machine. |
| Network | The loop below | A status other than `000` for every host. Builds also use Ubuntu's apt mirrors; the leaderboard page, cdn.jsdelivr.net. |
| Claude CLI | `claude --version` | A version, such as `2.1.318 (Claude Code)` on the test machine. Only step 4 uses it. [Setup](https://code.claude.com/docs/en/setup). |
| Anthropic account | `claude setup-token` (step 4) | A token, after you approve access in the browser; needs a Claude subscription. Anthropic's terms apply (README "Prerequisites"). |

Run these in the folder where you will clone the release:

```bash
df -h "$(docker info --format '{{.DockerRootDir}}')" .
python3 -c 'import ensurepip, venv'
for h in pypi.org registry.npmjs.org registry-1.docker.io nvcr.io nodejs.org \
    developer.nvidia.com api.anthropic.com; do
  curl -so /dev/null -m 10 -w "%{http_code} $h\n" "https://$h/"
done
```

Any status other than `000`, `404` included, means the host answered.

## Steps

### 1. Get the release

In a folder you can write to, clone ASLO from GitHub and check out the
release tag, `0.2.0`:

```bash
git clone https://github.com/NVIDIA/aslo.git aslo && cd aslo && git checkout 0.2.0
```

Git notes that you are in a `detached HEAD` state, then prints
`HEAD is now at ... Release 0.2`. Later commands run in `aslo/`.

### 2. Allow GPU profiling in containers

ASLO's containers start without Docker's `--privileged` flag, and by default
the NVIDIA driver lets only admin users read the GPU performance counters that
the workers' Nsight Compute (ncu) tools need. If
`grep RmProfilingAdminOnly /proc/driver/nvidia/params` prints
`RmProfilingAdminOnly: 0`, skip this step. Otherwise, once per machine (this
opens the counters to every user and container on it):

```bash
sudo external/agent_wrappers/scripts/enable-gpu-profiling.sh && sudo reboot
```

After the reboot, return to `aslo/`; the `grep` should now end in `0`. If
you cannot use `sudo` or reboot, set `"privileged": true` in the `container`
block of `tasks/fft_gpu/task_config.json` instead; agents then have root-level
access to the host (README section "Security").

### 3. Install

Create a Python environment at the release root and install the agent library
(seconds):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e "./external/agent_wrappers[mcp]"
python3 -c "from agent_wrappers import available_providers; print(available_providers())"
```

`[]` should print last. In every new terminal, `cd` to `aslo/` and run
`source .venv/bin/activate` first.

### 4. Set up credentials

Agents use a long-lived Claude token kept in a file only you can read. ASLO gets
only the file's path, so the token stays out of commands, shell history and
logs. Create the token:

```bash
claude setup-token
```

After you approve access in the browser, it prints a token starting `sk-ant-oat`
and saves it nowhere. Run this, paste the token, press Enter, then Ctrl-D:

```bash
(umask 077 && mkdir -p ~/tokens && install -m 600 /dev/null ~/tokens/claude.token && \
  cat > ~/tokens/claude.token)
```

`ls -l ~/tokens/claude.token` should show `-rw-------`. Use your own token; don't
share the file.

### 5. Check agents and Docker

This builds a CPU-only image, `agent_wrappers_cpu`, and asks Claude in a
container to add two numbers through a tool. It checks Docker and your token,
not the GPU:

```bash
bash external/agent_wrappers/examples/run_examples.sh --claude-token-file ~/tokens/claude.token docker_claude
```

Naming `docker_claude` runs only the Claude example; without it the script also
wants a Codex token. While it builds, it prints only a log path; the whole check
took under a minute on the test machine. You should see `[docker_claude] PASS`
and, at the end, a `Passed:` line naming `docker_claude`.

### 6. Build the example

Build the `fft_gpu` image, with the CUDA 13.3 toolkit, profilers and agent CLIs:

```bash
(cd tasks/fft_gpu/docker && ./build_agent_container.sh)
```

This takes a few minutes, plus a 3.8 GB download of the CUDA base image the first
time (64 s on the test machine, base already present). Then check that a
container from it sees the GPU (seconds):

```bash
docker run --rm --runtime=nvidia --gpus all agent_fft_gpu nvidia-smi -L
```

You should see a CUDA banner (`CUDA Version 13.3.0`), then
`GPU 0: <your GPU's name> ...`.

### 7. Start the run

A run takes hours, so start it in a session that survives logging out, such as
`tmux`. ASLO force-removes running containers whose names contain `workspace_`,
`ideas_` or `summarize_` when you stop a run, and same-named containers when it
starts its own, so run one ASLO run per Docker host and nothing else with such
names. With the venv active:

```bash
python3 orchestrator.py tasks/fft_gpu --claude-token-file ~/tokens/claude.token
```

The shipped run has 4 generations of 16 workers; the 3-generation reference run
took 6 h 20 min.

### 8. Recognize a healthy start

1. At once, `ASLO 0.2 (research preview)`, then `Resolved models:` (each stage,
   your token file's path). If `WARNING: Nsight Compute (ncu) will fail`
   follows, press Ctrl-C and redo step 2.
2. Quiet: ASLO checks the token and Docker, then runs one short turn in each of
   5 container setups, some with the GPU (`docker ps` shows `aw_verify_...`).
   Nothing prints unless a check has trouble.
3. The `Orchestrator starting` block; its `Target:` line shows 4 and
   `Population:` 16.
4. `Measuring baseline...`, then `Baseline (starting_solution):` and the naive
   solution's time in µs, printed like `5881.600000` (the reference run's value).
5. `Generation 0` and `Generating 8 idea(s) ...`, then quiet again: the ideas
   agent prints nothing (`docker ps` shows `ideas_gen00_m00`). This may last up
   to 2 hours per attempt.
6. `Ideas (8):`, `Dispatching 16 candidates ...`, then `[gen00-0000][tool] ...`
   lines as workers start; on the test machine they started about 10 s apart, the first
   about 3 minutes after launch.

### 9. Monitor and find results

In a second terminal (in `aslo/`, venv active), watch the workers; it shows
`Waiting for workers to start...` until they do:

```bash
python3 status_display.py tasks/fft_gpu/workspaces
```

For the leaderboard, run this and open `http://localhost:8000` on the same
machine:

```bash
python3 view_leaderboard.py -w tasks/fft_gpu/workspaces
```

The run's terminal shows a line per candidate, such as `[3/16] ✓ gen00-0002
[cluster 1] (metric: ...)` (`⚠` constraint violation, `✗` failure), then
`Generation N Summary:` with its `Best:`; a finished run prints `Optimization
Complete` and `Best metric:`. Results are in `tasks/fft_gpu/workspaces/`:
`leaderboard.json`, `results_summary.json`, `manager.log`, and a `genNN-MMMM/`
folder per candidate with its `solution.cu`, `result.json` and `journal.txt`.

### 10. Stop and resume

To stop, press Ctrl-C in the run's terminal. After the `Orchestrator starting`
block, you should see `Received signal 2. Cleaning up Docker containers...` and
the removed containers' IDs.

To resume, run the same `python3 orchestrator.py ...` command. ASLO reruns its
start-up checks, keeps the baseline and `leaderboard.json`, and redoes the
unfinished generation (`Generation N was not checked ...`).

## Where to go next

- Your own task: the ASLO New Task Guide, and the README section "Creating a
  new task".
- Other example tasks (`fft_cpu`, ACAR inplace): README sections "Example
  tasks" and "Quick start".
- Other backends: README sections "Credentials" (Codex), "External providers"
  and "Heterogeneous models (model pools)".

<!-- page-break -->

## Reference results

### fft_gpu: Claude Opus 5.5, 3 generations

![fft_gpu: best accepted solution by generation](images/fft_gpu-opus-3gen.png)

| Metric | Baseline | Best | Improvement | Wall-clock time | Cost (API list-price equivalent) |
|---|---|---|---|---|---|
| Average GPU time of one forward FFT, N = 2^25, µs (lower is better) | 5,881.6 µs | 333.4 µs | 17.6× | 6 h 20 min | $926.78 |

16 workers per generation (8 ideas, 2 workers per idea) on claude-opus-5-5 at
max effort, and the manager (ideas, evaluation and constraint audit, summaries)
at xhigh, as shipped; 3 generations instead of the shipped 4. All agents used a
first-party Claude token.

*This is a run for 3 generations.*

### fft_cpu: Claude Opus 5.5, 3 generations

![fft_cpu: best accepted solution by generation](images/fft_cpu-opus-3gen.png)

| Metric | Baseline | Best | Improvement | Wall-clock time | Cost (API list-price equivalent) |
|---|---|---|---|---|---|
| Average time of one single-threaded CPU forward FFT, N = 2^25, µs (lower is better) | 4,680,218.4 µs (4.68 s) | 87,716.0 µs (87.7 ms) | 53.4× | 5 h 55 min | $1,064.47 |

16 workers per generation (8 ideas, 2 workers per idea) on claude-opus-5-5 at
max effort, and the manager (ideas, evaluation and constraint audit, summaries)
at xhigh, as shipped; 3 generations instead of the shipped 4. All agents used a
first-party Claude token.

*This is a run for 3 generations.*
