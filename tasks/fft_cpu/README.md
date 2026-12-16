# fft_cpu — single-threaded CPU FFT

An ASLO extracted-mode task: write the fastest single-threaded forward
complex-to-complex FFT on the CPU (C++). `prompt.md` is what agents see.

**Metric:** average `fft_forward` time in microseconds, lower is better. The
score is absolute; there is no reference timing (the fp64 cuFFT reference only
checks correctness).

## Regime

| | |
|---|---|
| Transform | 1D forward C2C, single precision, out-of-place, N = 2^`FFT_LOG2_N` (default 2^25 = 33,554,432, the same size as `fft_gpu`) |
| Interface | `fft_init(int N)` (untimed) and `fft_forward(const float* in, float* out)` (timed), interleaved complex host buffers |
| Rules | single-threaded, CPU only, no external FFT library; see `constraint_checks` in `task_config.json` |
| Correctness | worst-case relative L2 error against an fp64 cuFFT reference at or below -`FFT_SNR_DB` dB (default 100) |
| Platform | measured on GH200 (Grace, Neoverse V2); the harness also needs the GPU |
| Image | `agent_fft_cpu`: the same pinned CUDA 13.3 / Ubuntu 24.04 base as `fft_gpu`, plus perf |

## Verification

`eval/harness.cu` is built on `fft_gpu`'s verification loop, with the candidate
on the CPU. Every scored iteration generates a fresh random input with cuRAND
(seeded per run, after `fft_init`, so inputs can't be predicted), computes a
double-precision cuFFT transform of it on the GPU as the reference, times the
candidate's `fft_forward` on the CPU (the scored time), and checks its error on
the GPU. Any iteration over the threshold fails the run. The loop runs for at
least 5 s and 10 iterations, after 3 warmup iterations. Each result prints its
`INPUT seed=`; rebuilding the harness with `-DFFT_SEED=<seed>` reproduces that
run's inputs and errors.

## Reference points

These numbers play no part in scoring. They bracket the benchmark with two CPU
FFT libraries: FFTW, the widely used open-source library, at the fast end, and
NVIDIA's NVPL FFT at the slow end. A solution faster than FFTW beats both.

| Implementation | Version | Mean time per FFT | Worst-case error vs fp64 |
|---|---|---|---|
| FFTW (`FFTW_MEASURE` plan) | 3.3.10, Ubuntu 24.04 package (NEON) | ~270 ms (266–273) | -134.5 dB |
| NVPL FFT | 0.6.0 | ~765 ms (760–772) | -114.6 dB |
| `baseline/naive` (radix-2 from `prompt.md`) | - | ~4.71 s | -138.0 dB |

For comparison, on the same GH200's H100, `fft_gpu`'s single-precision cuFFT
takes ~531 µs per transform at this size (its harness's `REFERENCE` timing) and
scores -129.0 dB against the fp64 reference as a passthrough candidate; see
`tasks/fft_gpu/README.md`.

How they were measured (October 2026): each library was linked into a
scratch-only passthrough `solution.cpp` (`fftwf_plan_dft_1d(..., FFTW_FORWARD,
FFTW_MEASURE)` in `fft_init`, `fftwf_execute_dft` in `fft_forward`) and run
through this task's `run_evaluation` in a scratch image built on
`agent_fft_cpu` with the libraries added, pinned to one core
(`--cpuset-cpus=8`), with the default settings. Times are the means of
three runs (range in parentheses); errors are the worst case over each run's
iterations and were the same to 0.1 dB in every run. FFTW's plan came from
saved `FFTW_MEASURE` wisdom; NVPL ignores planner flags. Neither library is
part of this repository or the task image, and solutions must not call either.

NVPL FFT is NVIDIA's CPU FFT library, but its documentation says single
transforms above about 50K points are not fully optimized and recommends one
thread per CPU core for best performance, so a single-threaded 2^25 transform
is a weak spot for it.

## Running the task

```bash
# From the ASLO repo root, on a GH200 (aarch64) host with nvidia-container-toolkit
tasks/fft_cpu/docker/build_agent_container.sh
python3 orchestrator.py tasks/fft_cpu --claude-token-file ~/tokens/claude.token
```

`baseline/naive/` is the starting solution and the leaderboard anchor.
`baseline/run_profile.sh` drives one agent through every eval-server tool
(`run_evaluation`, `run_on_cpu`, the perf tools and `get_metric_info`) as an
end-to-end check of the container and tooling. fft_cpu has no ncu tool, so
the orchestrator's startup warning about Nsight Compute does not apply to it.
