# fft_gpu — CUDA FFT

An ASLO extracted-mode task: write the fastest forward complex-to-complex FFT on
one NVIDIA GPU (CUDA). `prompt.md` is what agents see.

**Metric:** average `fft_forward` GPU time in microseconds (CUDA events), lower
is better. The score is absolute; the single-precision cuFFT time each
evaluation also reports (`REFERENCE avg_us`) is context only.

## Regime

| | |
|---|---|
| Transform | 1D forward C2C, single precision, out-of-place, N = 2^`FFT_LOG2_N` (default 2^25 = 33,554,432, the same size as `fft_cpu`) |
| Interface | `fft_init(int N)` (untimed) and `fft_forward(const float2* in, float2* out)` (timed), device buffers |
| Rules | one GPU, no cuFFT or other FFT library, all work finished before `fft_forward` returns; see `constraint_checks` in `task_config.json` |
| Correctness | worst-case relative L2 error against an fp64 cuFFT reference at or below -`FFT_SNR_DB` dB (default 100) |
| Platform | measured on GH200 (H100, sm90) |
| Image | `agent_fft_gpu`: the pinned ACAR 26.2 CUDA 13.3 / Ubuntu 24.04 devel base (with Nsight Compute) plus Nsight Systems |

## Verification

`eval/harness.cu` is the verification loop that `tasks/fft_cpu`'s harness is
built on. Every scored iteration generates a fresh random input with cuRAND
(seeded per run, after `fft_init`, so inputs can't be predicted), times fp32
cuFFT on it for the `REFERENCE` line, computes a double-precision cuFFT
transform of it as the correctness reference, then times the candidate's
`fft_forward` on its own (the scored time) and checks its error on the GPU. Any iteration over the threshold
fails the run. The loop runs for at least 5 s and 100 iterations, after 5
warmup iterations. Each result prints its `INPUT seed=`; rebuilding the harness
with `-DFFT_SEED=<seed>` reproduces that run's inputs and errors.

## Reference points

These numbers play no part in scoring.

| Implementation | Version | Mean time per FFT | Worst-case error vs fp64 |
|---|---|---|---|
| cuFFT, fp32 (a passthrough `solution.cu` calling `cufftExecC2C`) | CUDA 13.3 (cuFFT 12.3.0) | ~537 µs (534–538) | -129.0 dB |
| `baseline/naive` (radix-2 from `prompt.md`) | - | ~5.77 ms (5.76–5.79) | -131.0 dB |

The harness's own `REFERENCE` timing of the same fp32 cuFFT transform read ~531
µs in these runs; the passthrough adds the candidate's call path.

For comparison, the faster of the two single-threaded CPU libraries measured for
`fft_cpu` on the same machine (FFTW 3.3.10) takes ~270 ms per transform on one
Grace core; see `tasks/fft_cpu/README.md`.

How they were measured (October 2026): `run_evaluation` in the `agent_fft_gpu`
image on a GH200 with the default settings (N = 2^25, `FFT_SNR_DB` = 100). Times
are the means of three runs (range in parentheses); errors are the worst case
over each run's iterations and were the same to 0.1 dB in every run.

## Running the task

```bash
# From the ASLO repo root, on a host with an NVIDIA GPU and nvidia-container-toolkit
cd tasks/fft_gpu/docker && ./build_agent_container.sh && cd ../../..
python3 orchestrator.py tasks/fft_gpu --claude-token-file ~/tokens/claude.token
```

`baseline/naive/` is the starting solution and the leaderboard anchor.
`baseline/run_profile.sh` drives one agent through every eval-server tool
(`run_evaluation`, `run_on_gpu`, the profilers and `get_metric_info`) on
`baseline/naive/` by default, as an end-to-end check of the container and
tooling. Its ncu steps need the host step in the main README's Quick start
(GPU profiling) unless the task sets `"privileged": true`; the runner does
not print the orchestrator's startup warning.
