# ASLO 0.2 New Task Guide

Tested on Ubuntu 24.04.3 LTS, aarch64, NVIDIA GH200 480GB, driver 610.57.04, 2026-11-05.

Research preview: see the note at the top of the README.

A task tells ASLO what to optimize, how to check and time a candidate, and which rules candidates
must follow. This guide builds and checks one, CRC24A (a 24-bit CRC from 5G NR). Run commands
from the release root with `.venv` active; `<token-file>` is your Claude token file.

## What a task is

A task is a folder. Workers, the ideas agent and the judge read its `prompt.md`. Workers call
`run_evaluation` in its `eval/mcp_server.py`; ASLO calls it again for the metric that counts, then
an LLM judge reads the solution file. A candidate is two files: the solution and its `build.sh`.

```text
tasks/crc24a/
  task_config.json          run settings, read when a run starts
  prompt.md                 the task, as the agents read it
  eval/harness.cpp          test bench: checks and times a candidate (eval/ is mounted read-only)
  eval/mcp_server.py        auto-detected; the functions it registers become MCP tools
  docker/                   the image every agent runs in, and the script that builds it
  baseline/                 starting solution (naive/) and baseline runner (copied from fft_cpu)
```

## The three decisions

| Decision | CRC24A's choice |
|---|---|
| **Metric** and **test bench** | Average microseconds per `crc24a` call on a 64 KiB buffer, lower is better, measured by a test bench that fills a fresh random buffer each iteration. |
| **Correctness rule** | Bit-exact match every iteration with the test bench's bit-by-bit reference, computed before the call; plus the check value: the CRC of ASCII `123456789` is `0xCDE703`. |
| **Judge constraints** | CPU only and single-threaded; each call computes its buffer's CRC afresh, with only input-independent tables built outside it; no external CRC libraries; no printing or tampering with the test bench; `build.sh` only compiles `solution.cpp`. |

**Whatever a program can check belongs in the test bench; the judge covers only what a program
can't.** A cached answer fails the fresh buffer, and a changed input fails the reference taken
before the call, so the test bench catches both. The judge covers threads, hidden work, outside
libraries, and anything in `solution.cpp` or `build.sh` that tampers with the test bench.

## Build the task files

Create the folders, and copy the files this guide adapts from `fft_cpu`:

```bash
mkdir -p tasks/crc24a/{eval,docker,baseline/naive}
cp tasks/fft_cpu/docker/dockerfile_agent_container tasks/crc24a/docker/
cp tasks/fft_cpu/baseline/{run_profile.sh,profile_worker.py} tasks/crc24a/baseline/
```

**The test bench, `eval/harness.cpp`,** is a C++ program linked against the candidate. After
`#include`s for `<chrono>`, `<cstdint>`, `<cstdio>`, `<random>` and `<vector>`:

```cpp
extern "C" uint32_t crc24a(const uint8_t *data, size_t len);  // the candidate
using CrcFn = uint32_t (*)(const uint8_t *, size_t);
using Clock = std::chrono::steady_clock;
static int fail(const char *why) { printf("CORRECTNESS FAIL %s\n", why); return 1; }
```

```cpp
// Bit-by-bit CRC24A (TS 38.212 5.1): generator 0x864CFB, init 0, MSB first, no final XOR.
static uint32_t reference(const uint8_t *data, size_t len) {
    uint32_t crc = 0;
    for (size_t i = 0; i < len; i++) {
        crc ^= uint32_t(data[i]) << 16;
        for (int bit = 0; bit < 8; bit++) crc = (crc << 1) ^ ((crc & 0x800000) ? 0x864CFB : 0);
    }
    return crc & 0xFFFFFF;
}
```

```cpp
static int benchmark(CrcFn candidate, CrcFn ref) {
    if (candidate((const uint8_t *)"123456789", 9) != 0xCDE703) return fail("check value");
    std::mt19937_64 rng(std::random_device{}()); std::vector<uint8_t> buf(64 * 1024);
    double total_us = 0; int iters = 0;
    for (auto t = Clock::now(); Clock::now() - t < std::chrono::seconds(5); iters++) {
        for (auto &b : buf) b = uint8_t(rng());             // a fresh buffer every iteration
        uint32_t want = ref(buf.data(), buf.size());        // before the call can modify buf
        auto t0 = Clock::now();
        uint32_t crc = candidate(buf.data(), buf.size());   // the only timed work
        total_us += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        if (crc != want) return fail("random buffer");
    }
    printf("CANDIDATE avg_us=%.3f iters=%d\n", total_us / iters, iters);
    return 0;
}
int main() { return benchmark(crc24a, reference); }
```

**The eval MCP server, `eval/mcp_server.py`,** builds the candidate, compiles the test bench from
the eval folder (never copied to where `build.sh` runs), and times it under the examples' lock.
It accepts exactly one `CANDIDATE` line, since the candidate could print one too; the judge's
rules cover what that can't.

```python
import json, re, shutil, subprocess, sys, tempfile
sys.path.insert(0, "/workspace")  # mcp_utils is mounted at /workspace/mcp_utils
from mcp_utils.locks import benchmark_lock
LINK = "g++ -O2 -o benchmark /workspace/eval/harness.cpp ./solution.so -Wl,-rpath,$ORIGIN".split()

def _run(cmd, cwd):  # raises on failure, with the output as the reason
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout}{r.stderr}")
    return r.stdout
```

```python
def _build(solution_path, build_path, build_dir):
    shutil.copy(solution_path, f"{build_dir}/solution.cpp")
    shutil.copy(build_path, f"{build_dir}/build.sh")
    _run(["bash", "build.sh"], build_dir)  # makes solution.so
    _run(LINK, build_dir)

def _time(build_dir):
    with benchmark_lock():
        out = _run(["./benchmark"], build_dir)
    (avg_us,) = re.findall(r"CANDIDATE avg_us=([\d.]+)", out)  # exactly one, or it raises
    return f"SUCCESS, {avg_us}\n{out}"
```

```python
def run_evaluation(solution_path: str, build_path: str) -> str:
    """Build, check and time a candidate. Returns 'SUCCESS, <avg_us>' or 'FAILURE,' and why."""
    try:
        with tempfile.TemporaryDirectory() as build_dir:
            _build(solution_path, build_path, build_dir)
            return _time(build_dir)
    except Exception as e:
        return f"FAILURE,\n{e}"
```

Put `SUCCESS, <number>` alone on the result's first line. `get_metric_info()` also has a
one-line docstring, and returns
`json.dumps({"higher_is_better": False, "metric_name": "avg_us", "description": "Microseconds per crc24a call, 64 KiB buffer"})`.
End with `fft_cpu`'s `if __name__ == "__main__":` block, which starts the server, keeping only
these two of its seven `mcp.tool()` lines.

**`prompt.md`** needs four short sections. *Objective:* make `crc24a` fast; the metric, lower
is better. *Interface:* `solution.cpp` defines
`extern "C" uint32_t crc24a(const uint8_t *data, size_t len);` (with the CRC's definition and
check value); `build.sh` compiles it into `solution.so` in the current directory.
*Constraints:* the judge's, in its words, and the test bench's (a new buffer every call,
checked bit-exactly). *Evaluation:* `mcp__tools__run_evaluation` with
`solution_path="/workspace/solution.cpp"` and `build_path="/workspace/build.sh"` returns
`SUCCESS, <avg_us>` or `FAILURE,` and why.

**`task_config.json`** sets the three required blocks and what differs from `config.py`'s
defaults:

```json
{
  "container": {"image": "agent_crc24a", "memory": "16g", "pids_limit": 4096, "gpu": false},
  "worker": {"model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"}},
  "manager": {"model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"}},
  "solution_file": "solution.cpp", "build_file": "build.sh",
  "starting_solution_dir": "baseline/naive", "serialize_evaluation": true,
  "constraint_checks": [
    "CPU only and single-threaded: no threads, OpenMP or other parallelism.",
    "Each call computes the CRC afresh; only input-independent tables may be built outside it.",
    "No external CRC libraries: only C/C++ standard headers and architecture intrinsics.",
    "The solution prints nothing and doesn't tamper with the test bench, its output or timing.",
    "/workspace/build.sh only compiles solution.cpp into solution.so: no other code or libraries."
  ]
}
```

The judge is pointed at the solution file only, so the `build.sh` rule gives its path.
`serialize_evaluation` turns the lock on. The starting solution goes to the first workers and is
scored when a run starts. `higher_is_better` (default `false`) must agree with `get_metric_info`.

**The Dockerfile** is your copy of `fft_cpu`'s, which installs pinned `mcp[cli]`, Node and agent
CLIs. Replace everything from the comment above `FROM` to the end of the
`apt-get install` command with the pinned Ubuntu base (`cpu_base` in
`external/agent_wrappers/containers/versions.json`):

```dockerfile
FROM ubuntu:24.04@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    g++ python3 python3-pip ca-certificates curl git ripgrep sudo procps \
    && rm -rf /var/lib/apt/lists/*
```

`docker/build_agent_container.sh` tags the image with the name in `task_config.json`:

```bash
#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
docker build "$@" -t agent_crc24a -f "$SCRIPT_DIR/dockerfile_agent_container" "$SCRIPT_DIR"
```

**The starting solution:** `baseline/naive/solution.cpp` is the test bench's `reference` with
`static uint32_t reference` renamed `extern "C" uint32_t crc24a`, after `#include <cstddef>` and
`<cstdint>`. `baseline/naive/build.sh` is `#!/bin/bash` and
`g++ -O2 -march=native -fPIC -shared -o solution.so solution.cpp`.

**Or hand the work to a coding agent:** give it this guide and this prompt, brackets filled in.

```text
Create an ASLO extracted-mode task in tasks/<task-name>/ that optimizes <function, file>, adapting
the CRC24A example in the attached ASLO New Task Guide (CPU only; tools: run_evaluation and
get_metric_info). Metric and test bench: <what to time, on what input, lower or higher better>.
Correctness rule: <what the test bench checks every iteration>. Judge constraints: <rules a
program can't check>. Then run steps 1 and 2 of the guide's "Check the task", with a deliberately
wrong solution of your own.
```

## Check the task

**1. Build the image.** It takes about a minute; its last lines should name `agent_crc24a:latest`.

```bash
bash tasks/crc24a/docker/build_agent_container.sh
```

**2. Score the starting solution and a wrong one,** calling the server's functions in the image,
with `eval/` and `mcp_utils/` mounted where ASLO mounts them. No agent runs.

```bash
check() {
  docker run --rm -v "$1:/workspace/sol:ro" -v "$PWD/tasks/crc24a/eval:/workspace/eval:ro" \
    -v "$PWD/mcp_utils:/workspace/mcp_utils:ro" agent_crc24a python3 -c "import sys
sys.path.insert(0, '/workspace/eval'); import mcp_server as m; print(m.get_metric_info())
print(m.run_evaluation('/workspace/sol/solution.cpp', '/workspace/sol/build.sh'))"
}
check "$PWD/tasks/crc24a/baseline/naive"
wrong=$(mktemp -d) && cp tasks/crc24a/baseline/naive/* "$wrong"/
sed -i 's/0x864CFB/0x864CFA/' "$wrong"/solution.cpp && check "$wrong"
```

The starting solution should print the metric's JSON, then `SUCCESS, <microseconds>` after about
5 seconds; the wrong one (a polynomial bit flipped) fails at once with `FAILURE,` and
`CORRECTNESS FAIL`.

**3. Do a baseline run:** a standalone, single-agent run that proves the task's MCP tools work.
The runner you copied from `fft_cpu` reads only `container.privileged` from
`task_config.json`, so in `tasks/crc24a/baseline/profile_worker.py` set
`_IMAGE = "agent_crc24a"` and `"gpu": False`; in
`_SYSTEM_PROMPT`, delete steps 2 to 6 (step 7 becomes 2) and every header except
`=== EVAL ===` and `=== METRIC_INFO ===`, each with its `<result>` line; delete the two `FFT_`
lines in `env_vars`, the "Run on CPU" summary line and the four "Perf" ones; and set
`all_ok = eval_ok and metric_ok` (or the run always ends `FAILURES DETECTED`). Then run:

```bash
tasks/crc24a/baseline/run_profile.sh --claude-token-file <token-file>
```

It takes under a minute; you should see `Done in <N>s -- ALL PASSED` (results in
`tasks/crc24a/baseline/runs/crc24a_claude_<YYYYMMDD_HHMMSS>/`).

## The first real run

Time and cost grow with `num_generations`, the workers per generation
(`max(1, population_size // num_ideas) * num_ideas`, `max_parallel` at a time, each up to
`worker.timeout` seconds), and each `model` block's model and effort. Each generation also runs
an ideas agent, a summarize agent, a re-evaluation agent per candidate and a judge per passing
one. The defaults (20 generations of 5 workers, no worker time limit) are big. Start small:
replace the `worker` and `manager` lines with these six lines.

```json
  "worker": {"model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
             "timeout": 3600},
  "manager": {"model": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
              "eval_timeout": 1800, "ideas_timeout": 7200, "summarize_timeout": 3600},
  "worker_wrap_up_warning_time": 600,
  "num_generations": 1, "num_ideas": 2, "population_size": 2, "max_parallel": 2,
```

That is two workers of up to an hour each. Start the run, and estimate its cost once it ends:

```bash
python3 orchestrator.py tasks/crc24a --claude-token-file <token-file>
python3 post_processing/estimate_cost.py tasks/crc24a/workspaces
```

You should see `Baseline (starting_solution): <metric>`, one generation, and `Optimization
Complete`, then a `Total cost:` line. To watch or resume a run, see the README's "Outputs and
monitoring". On a shared host, note that stopping a run with Ctrl-C removes every running container
whose name contains `workspace_`, `ideas_` or `summarize_`, other users' included.

**Where next:** GPU tasks (`"gpu": true`, the pinned CUDA base): `tasks/fft_gpu` and the README's
"Prerequisites". Inplace tasks, which patch a source tree in the image: the ACAR
examples (the README's "Inplace mode") and "Optimization modes". Profiling tools for the MCP server: `tasks/fft_cpu` and "Eval MCP server".
