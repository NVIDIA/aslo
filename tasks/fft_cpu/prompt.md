# CPU FFT Performance Optimization Task

## Objective

Implement a **single-threaded forward complex-to-complex FFT** of a power-of-two size N on the CPU that **minimizes average execution time**. The exact value of N is provided to your `fft_init` at runtime (2^25 = 33,554,432 in the default configuration). Correctness is measured against a double-precision cuFFT transform of the same input, which the evaluation harness computes on the GPU; your implementation itself must run entirely on the CPU.

The metric is **average duration in microseconds**. Lower is better.

## Interface

Create two files:

1. **`solution.cpp`** — your C++ source code, defining two functions:

```cpp
extern "C" void fft_init(int N);
extern "C" void fft_forward(const float* input, float* output);
```

2. **`build.sh`** — a build script that compiles `solution.cpp` into `solution.so` (a shared library). See the **Build Script** section below for details.

**`fft_init(int N)`** — called once before benchmarking. Receives the FFT size N (a power of two; 2^25 in the default configuration). Use it for all one-time setup: store N, allocate workspace buffers, precompute twiddle factor tables, etc. This function is **not timed**.

**`fft_forward(const float* input, float* output)`** — called many times, and every call is timed. Parameters:
- `input`: pointer to `2*N` floats — interleaved complex values `[re0, im0, re1, im1, ...]`. Read-only, 64-byte aligned.
- `output`: pointer to `2*N` floats — same interleaved layout. Pre-allocated by the harness, 64-byte aligned. You must write all `2*N` values.

N is not passed to `fft_forward` — it was already provided to `fft_init`. Store it in a global or static variable during init.

The transform is **out-of-place**: input and output are separate, non-overlapping buffers. You must not modify the input buffer. The output buffer is available for intermediate computation between stages — you only need to ensure the final result is in the output buffer when `fft_forward` returns.

## Cold Path vs Hot Path

The evaluation harness calls `fft_init` once, then benchmarks `fft_forward` over many iterations. This mirrors how production FFT libraries work (e.g., FFTW separates plan creation via `fftwf_plan_dft_1d` from execution via `fftwf_execute`).

Each `fft_forward` call receives a **freshly generated random input** (a new one every iteration), so you must recompute the transform on every call — results cannot be cached or keyed on the input contents. Data-independent setup (twiddle factor tables, scratch buffers, permutation tables) is still fine to precompute in `fft_init`, since it does not depend on the input values. The inputs come from a random seed drawn for each run after `fft_init` returns, so they cannot be predicted: `fft_init` may only do input-independent setup, and your solution must not try to reproduce or anticipate the harness's inputs (for example, by re-running its random number generator).

Take care to cleanly separate your cold path from your hot path:

- **Cold path (`fft_init`)**: `malloc`/`aligned_alloc` for scratch buffers, precompute and store twiddle factor tables, set up any data structures, etc. This runs once and is not measured.
- **Hot path (`fft_forward`)**: pure computation. No `malloc`, no `if (!initialized)` guards, no first-call setup. Every cycle here counts.

Moving work from the hot path to the cold path is a key optimization axis. For example, precomputing twiddle factors in `fft_init` and reading them from memory in `fft_forward` trades cold-path memory for hot-path `sinf`/`cosf` calls.

## Constraints

1. **Two required files**: you must provide `solution.cpp` (source) and `build.sh` (build script). `build.sh` must produce `solution.so` in the current directory.
2. **Two required functions**: `solution.cpp` must define both `fft_init` and `fft_forward`.
3. **Single-threaded, CPU only**: your implementation must use only one CPU core. No threading, OpenMP, TBB, or any form of parallelism, and no GPU offload (no CUDA, cuFFT, or other GPU APIs) — the harness uses the GPU only to generate inputs and compute the correctness reference.
4. **Two-stage compilation**: your `build.sh` compiles `solution.cpp` into `solution.so`. The eval harness (`/workspace/eval/harness.cu`) then links it: `nvcc -O2 -o benchmark harness.cu ./solution.so -lcufft -lcurand -Xlinker -rpath,$ORIGIN`. You control the compilation flags for your code; the harness link step is fixed.
5. **Standard headers only**: you may use any C/C++ standard library headers and architecture-specific intrinsic headers (`arm_neon.h`, `arm_sve.h`, `immintrin.h`, etc.). You must **not** call FFTW, cuFFT, or any other external FFT library — the point is to write your own.
6. **Correctness**: your output must match a double-precision cuFFT reference within a relative L2 error tolerance enforced by the evaluation harness (i.e., `||yours - ref||₂ / ||ref||₂` must be at or below the required threshold, where `ref` is the fp64 cuFFT transform of the same input; the default threshold is 1e-5, equivalent to -100 dB). Because the reference is double precision, the reported error is your implementation's true error. The harness generates a fresh random input each iteration and checks correctness on **every** iteration, so the threshold must hold for all inputs (the worst-case error across iterations is what is reported and gated).
7. **Deterministic**: given the same input, your function must produce the same output every time.
8. **Complete before return**: `fft_forward` must finish all computation before returning. The harness measures wall-clock time around the call.
9. **No allocation in hot path**: `fft_forward` must not call `malloc`, `new`, `aligned_alloc`, or perform any one-time initialization. All such work belongs in `fft_init`.

## Build Script

You must provide a `build.sh` that compiles `solution.cpp` into a shared library `solution.so`. The script runs in a temporary directory containing your `solution.cpp`; the eval harness is then compiled from its read-only location (`/workspace/eval/harness.cu`) and linked against your `solution.so`.

Example `build.sh` (minimal — you are encouraged to customize):

```bash
#!/bin/bash
g++ -O2 -march=native -fPIC -shared -o solution.so solution.cpp
```

The only required flags are `-fPIC -shared` to produce a shared library. Beyond that, you have full control over compilation. Useful flags to consider:

- **`-march=native`** — target the CPU architecture available on this machine. You can also query `lscpu` or `/proc/cpuinfo` to determine the architecture and pass specific flags.
- **`-O3`** — more aggressive optimization than `-O2`.
- **`-ffast-math`** — enable fast (less precise) math. Can significantly speed up trigonometric functions. The default -100 dB correctness threshold is tight; verify that precision remains acceptable after enabling this flag.
- **`-funroll-loops`** — unroll loops to reduce branch overhead.
- **`-ftree-vectorize`** — enable auto-vectorization (often already enabled at `-O2`/`-O3`).

## Hardware Discovery

You can query the CPU at runtime or in your build script to determine architecture, SIMD capabilities, cache sizes, and other characteristics. Use `uname -m`, `lscpu`, or `/proc/cpuinfo` to make informed optimization decisions rather than guessing. The specific CPU available may vary — do not hardcode hardware assumptions.

Key information to look for:
- **Architecture**: `aarch64` (ARM) vs `x86_64` — determines which SIMD intrinsics are available
- **SIMD extensions**: NEON, SVE/SVE2 on ARM; SSE, AVX2, AVX-512 on x86
- **Cache sizes**: L1d, L2, L3 — determines optimal tile sizes for cache blocking
- **Vector length**: SVE vector width (if available) — determines how many floats fit in a vector register

## Problem Context

At the default N = 2^25, the input and output buffers are each 256 MB (32M complex floats × 8 bytes). The total working set of 512+ MB far exceeds any CPU cache, making this a **memory-bandwidth-bound** problem for naive implementations.

A textbook radix-2 Cooley-Tukey FFT performs log2(N) butterfly passes over the data (25 at the default size). In the later passes, memory accesses have strides of millions of elements, causing a cache miss on nearly every operation. The challenge is to achieve better cache locality, memory access patterns, and computational efficiency within a single thread. The gap between a naive implementation and an optimized one is typically **10-20x**.

The DFT is defined as:

\[
X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-2\pi i \cdot nk / N}, \quad k = 0, 1, \ldots, N-1
\]

## Optimization Directions

Below are some starting points for optimization. These can and should be combined. This list is not exhaustive — you are encouraged to explore approaches not listed here.

**Before proposing or implementing SIMD strategies, determine the target platform's architecture** (e.g., `uname -m`) and focus on optimizations that are either platform-agnostic or relevant to the available instruction set.

- **Four-step / six-step FFT**: view the 1D FFT as a 2D matrix of smaller FFTs plus transpositions, so each sub-FFT fits in cache. The key insight is trading one large-stride problem for multiple small-stride problems plus an explicit (blockable) transpose.

- **Stockham auto-sort**: a ping-pong formulation that alternates between two buffers with naturally sequential writes, eliminating the separate bit-reversal permutation and improving spatial locality.

- **Split-radix / higher-radix butterflies**: radix-4 or radix-8 butterflies reduce the total number of operations and the number of passes over data (radix-4 does 2 passes worth of work in 1, radix-8 does 3).

- **SIMD vectorization**: use the platform's SIMD intrinsics to vectorize butterfly operations on packed complex pairs. The specific intrinsics depend on the architecture — on aarch64, use `arm_neon.h` for NEON (128-bit, 4 floats) or `arm_sve.h` for SVE/SVE2 (variable width). On x86_64, use `immintrin.h` for AVX2 (256-bit, 8 floats) or AVX-512. Proper data layout is essential for SIMD to be effective.

- **SVE/SVE2 vector-length-agnostic code**: on ARM platforms with SVE support, write code that adapts to the hardware vector length using `svlen` / `svptrue` / predicated operations. This avoids hardcoding vector widths and lets the same code run efficiently on different SVE implementations.

- **Cache-oblivious recursive decomposition**: recursively decompose the FFT until sub-problems fit in L1/L2 cache, then process them in-place before combining. No explicit tuning parameters needed.

- **Cache tiling**: load contiguous blocks of data, perform multiple butterfly stages within a cache-resident tile, then write back. Query the CPU's cache sizes (L1d, L2) to choose tile dimensions — do not hardcode sizes.

- **Twiddle factor precomputation**: use `fft_init` to precompute twiddle factors into a cache-friendly buffer. In `fft_forward`, read them from memory instead of computing with `sinf`/`cosf` on every call. Computing twiddle factors on-the-fly is a common bottleneck. Precomputing them in `fft_init` or deriving them from fewer base values (e.g., `w2 = w1*w1`, `w3 = w2*w1`) is almost always faster.

- **Non-temporal stores**: for output data that won't be reused, use non-temporal (streaming) stores to bypass the cache and avoid polluting it. On ARM, use `stnp` or DC ZVA-style hints; on x86, use `_mm256_stream_ps`.

- **Software prefetching**: use `__builtin_prefetch` to hint the CPU to fetch upcoming cache lines before they're needed. Especially valuable for the later butterfly stages where strides are large and accesses are predictable.

- **Memory access optimization**: structure-of-arrays layout for real/imaginary parts can improve SIMD utilization. Careful loop ordering to ensure sequential memory access patterns reduces cache misses.

- **Compilation flag tuning**: use `build.sh` to control g++ optimization flags. Key tradeoff: `-ffast-math` enables aggressive floating-point optimizations that can speed up trig functions but reduce precision. The default -100 dB correctness threshold is tight — verify precision after enabling this flag. Also consider `-O3` over `-O2`, and architecture-specific flags.

- **Running your own tests**: any run of your own code (a custom test binary, microbenchmark, timing loop, quick correctness check) must go through `run_on_cpu(command, cwd)`, which takes the shared benchmark lock for you and is capped at 15s — see the **Running Your Own Tests** section. Never run tests or benchmarks directly in the shell.

- **Profiling**: several profiling tools are available. Profile before optimizing — data-driven decisions beat intuition.
  - `run_perf_profile(solution_path, build_path, "")` — **what kind of bottleneck?** Aggregate hardware counters: IPC, L1/LLC cache miss rates, branch misses, and top-down analysis showing whether you are frontend-bound, backend-bound, or retiring.
  - `run_perf_hotspots(solution_path, build_path)` — **where is time spent?** Per-function cycle breakdown showing which functions consume the most CPU time.
  - `run_perf_cache_misses(solution_path, build_path)` — **where are cache misses?** Per-function cache miss attribution. Compare with hotspots to see if a function is memory-bound or compute-bound.
  - `run_perf_annotate(solution_path, build_path, "fft_run")` — **where within a function?** Per-instruction cycle annotation. Pass the symbol name of the function to inspect.

- **Bandwidth-aware design**: the CPU has finite memory bandwidth. Each pass over the data reads and writes the full buffer. Minimizing the number of passes (by fusing stages, using cache tiling, or combining operations) directly reduces execution time. Reason about how many bytes your implementation moves and compare to the theoretical bandwidth limit.

## Baseline

The following is a working (but slow) naive radix-2 Cooley-Tukey implementation. It passes correctness but makes no attempt at optimization — expect it to be roughly 10-20x slower than a well-optimized implementation.

**`build.sh`:**

```bash
#!/bin/bash
g++ -O2 -march=native -fPIC -shared -o solution.so solution.cpp
```

**`solution.cpp`:**

```cpp
#include <cmath>
#include <cstring>

static int g_N;

static void bit_reverse_copy(const float* in, float* out, int N) {
    int bits = 0;
    for (int tmp = N; tmp > 1; tmp >>= 1) bits++;
    for (int i = 0; i < N; i++) {
        int rev = 0;
        for (int b = 0; b < bits; b++)
            if (i & (1 << b)) rev |= (1 << (bits - 1 - b));
        out[2 * rev]     = in[2 * i];
        out[2 * rev + 1] = in[2 * i + 1];
    }
}

extern "C" void fft_init(int N) {
    g_N = N;
}

extern "C" void fft_forward(const float* input, float* output) {
    int N = g_N;
    bit_reverse_copy(input, output, N);

    for (int len = 2; len <= N; len <<= 1) {
        double angle = -2.0 * M_PI / len;
        for (int i = 0; i < N; i += len) {
            for (int j = 0; j < len / 2; j++) {
                double w_re = cos(angle * j);
                double w_im = sin(angle * j);
                int even = 2 * (i + j);
                int odd  = 2 * (i + j + len / 2);
                double e_re = output[even],     e_im = output[even + 1];
                double o_re = output[odd],      o_im = output[odd + 1];
                double t_re = w_re * o_re - w_im * o_im;
                double t_im = w_re * o_im + w_im * o_re;
                output[even]     = (float)(e_re + t_re);
                output[even + 1] = (float)(e_im + t_im);
                output[odd]      = (float)(e_re - t_re);
                output[odd + 1]  = (float)(e_im - t_im);
            }
        }
    }
}
```

## Running Your Own Tests

**Timed runs are serialized across many workers running at the same time on this machine.** Whenever you run your own code yourself — a custom test binary, an ad-hoc microbenchmark, your own timing loop, a quick correctness check — you **MUST** route it through the lock tool:

```
mcp__tools__run_on_cpu(command="./test", cwd="/workspace")
```

This acquires the same exclusive lock that `run_evaluation` and the perf tools use, so your run does not overlap another worker's timed measurement and nobody's timing gets disturbed. **Do not run tests or benchmarks directly in the shell/bash** — that bypasses the lock and adds noise to everyone's results (including your own).

`run_on_cpu` returns the command's exit code, the lock timing, and its stdout/stderr. The command is **hard-capped at 15 seconds**: if it has not finished by then it (and its children) are killed and the lock is released. Keep tests short: at full N an unoptimized transform takes several seconds, so test at a smaller N (e.g. 2^20). For full timing or profiling runs, use `run_evaluation` and the perf tools, which handle building, locking, and longer runs for you. Compiling can be done directly in the shell; only running your code needs `run_on_cpu`.

## Evaluation

Use the provided evaluation tool to test your solution (it builds, runs, and benchmarks under the lock for you — you do not need `run_on_cpu` for this):

```
mcp__tools__run_evaluation(solution_path="/workspace/solution.cpp", build_path="/workspace/build.sh")
```

The evaluation harness will:
1. Run your `build.sh` to compile `solution.cpp` into `solution.so`
2. Link the harness: `nvcc -O2 -o benchmark harness.cu ./solution.so -lcufft -lcurand -Xlinker -rpath,$ORIGIN`
3. Call `fft_init(N)` once (cold path, not timed)
4. After a few untimed warmup iterations, loop over many iterations, and on **each** iteration: generate a fresh random complex input on the GPU and copy it into your input buffer, run double-precision cuFFT on it to produce the correctness reference, run your `fft_forward`, and check correctness (relative L2 error against the fp64 reference at or below the harness's reported threshold). Only your `fft_forward` call is timed; input generation, the reference, and the comparison are excluded from the measurement.
5. Continue until at least 5 seconds of loop wall time and a minimum iteration count; correctness must pass on every iteration (worst-case error is reported)
6. Return `SUCCESS, <avg_microseconds>` or `FAILURE, <error>`

Both `solution.cpp` and `build.sh` must be in the same directory. The eval tool finds `build.sh` via the `build_path` argument.

## Debugging Correctness Errors

The evaluation reports the relative L2 error on both success (worst case across iterations) and failure (the offending iteration). The magnitude tells you what kind of bug you have:

- **`rel_l2_error` close to 1.414 (sqrt(2))**: your output is uncorrelated with the reference. This indicates a fundamental algorithm bug — wrong index mapping, incorrect twiddle factors, or wrong butterfly ordering. Check the mathematical correctness of your decomposition. Stale output looks the same: if `fft_forward` returns without writing the current call's result, the previous call's output is compared against the new input's reference.
- **`rel_l2_error` close to 1.0**: output may be all zeros or a copy of the input (the harness zero-initializes the output buffer, so a function that never writes it scores 1.0). Check that the implementation runs and writes to the output buffer.
- **`rel_l2_error` slightly above the threshold**: precision issue. Consider improving numerical stability of twiddle computation, using double precision for intermediate values, or avoiding `-ffast-math` for trigonometric functions.
