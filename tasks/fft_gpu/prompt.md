# GPU FFT Performance Optimization Task

## Objective

Implement a **forward complex-to-complex FFT** of a power-of-two size N on the GPU that **minimizes average execution time**. The exact value of N is provided to your `fft_init` at runtime. Your implementation competes against cuFFT — NVIDIA's highly optimized GPU FFT library. Single-precision cuFFT is the performance baseline; a double-precision cuFFT transform of the same input is the correctness reference.

The metric is **average GPU duration in microseconds**. Lower is better.

## Interface

Create two files:

1. **`solution.cu`** — your CUDA source code, defining two functions:

```cuda
void fft_init(int N);
void fft_forward(const float2* input, float2* output);
```

2. **`build.sh`** — a build script that compiles `solution.cu` into `solution.so` (a shared library). See the **Build Script** section below for details.

**`fft_init(int N)`** — called once before benchmarking. Receives the FFT size N (a power of two). Use it for all one-time setup: store N, allocate workspace buffers via `cudaMalloc`, precompute twiddle factor tables, create CUDA streams, etc. This function is **not timed**.

**`fft_forward(const float2* input, float2* output)`** — called many times, and every call is timed. Parameters:
- `input`: **device pointer** to `N` values of type `float2` — each element holds one complex number (`input[i].x` = real, `input[i].y` = imaginary). Read-only, allocated via `cudaMalloc`. This is the same type as cuFFT's `cufftComplex`.
- `output`: **device pointer** to `N` values of `float2` — same layout. Pre-allocated by the harness. You must write all `N` values.

N is not passed to `fft_forward` — it was already provided to `fft_init`. Store it in a global or static variable during init.

The transform is **out-of-place**: input and output are separate, non-overlapping device buffers. You must not modify the input buffer. The output buffer is available for intermediate computation between stages — you only need to ensure the final result is in the output buffer when `fft_forward` returns. Your function must synchronize before returning (the harness measures time around the call using CUDA events, so all GPU work must complete before `fft_forward` returns).

## Cold Path vs Hot Path

The evaluation harness calls `fft_init` once, then benchmarks `fft_forward` over many iterations. This mirrors how production FFT libraries work (e.g., cuFFT separates plan creation via `cufftPlan1d` from execution via `cufftExecC2C`).

Each `fft_forward` call receives a **freshly generated random input** (a new one every iteration), so you must recompute the transform on every call — results cannot be cached or keyed on the input contents. Data-independent setup (twiddle factor tables, plans, CUDA graphs) is still fine to precompute in `fft_init`, since it does not depend on the input values. The inputs come from a random seed drawn for each run after `fft_init` returns, so they cannot be predicted: `fft_init` may only do input-independent setup, and your solution must not try to reproduce or anticipate the harness's inputs (for example, by re-running its random number generator).

Take care to cleanly separate your cold path from your hot path:

- **Cold path (`fft_init`)**: `cudaMalloc` for scratch buffers, precompute and store twiddle factor tables, set up any data structures, launch GPU kernels for precomputation, capture CUDA graphs, etc. This runs once and is not measured.
- **Hot path (`fft_forward`)**: pure computation. Launch kernels, perform the transform, synchronize. No `cudaMalloc`, no `if (!initialized)` guards, no first-call setup. Every cycle here counts.

Moving work from the hot path to the cold path is a key optimization axis. For example, precomputing twiddle factors in `fft_init` and reading them from a device buffer in `fft_forward` trades cold-path memory for hot-path `sincosf` calls.

## Constraints

1. **Two required files**: you must provide `solution.cu` (source) and `build.sh` (build script). `build.sh` must produce `solution.so` in the current directory.
2. **Two required functions**: `solution.cu` must define both `fft_init` and `fft_forward`.
3. **Single GPU**: your implementation runs on one NVIDIA GPU. Query the device to determine its architecture and capabilities. You may launch any number of threads, blocks, and streams on that GPU.
4. **Two-stage compilation**: your `build.sh` compiles `solution.cu` into `solution.so`. The eval harness (`/workspace/eval/harness.cu`) then links it: `nvcc -O2 -o benchmark harness.cu ./solution.so -lcufft -lcurand -Xlinker -rpath,$ORIGIN`. You control the compilation flags for your code; the harness link step is fixed.
5. **CUDA headers only**: you may use any CUDA runtime/device headers and C/C++ standard library headers. You must **not** call cuFFT or any other external FFT library — the point is to write your own.
6. **Correctness**: your output must match a double-precision cuFFT reference within a relative L2 error tolerance enforced by the evaluation harness (i.e., `||yours - ref||₂ / ||ref||₂` must be at or below the required threshold, where `ref` is the fp64 cuFFT transform of the same input). Because the reference is double precision, the reported error is your implementation's true error, not its distance from another single-precision FFT. The harness generates a fresh random input each iteration and checks correctness on **every** iteration, so the threshold must hold for all inputs (the worst-case error across iterations is what is reported and gated).
7. **Deterministic**: given the same input, your function must produce the same output every time.
8. **Synchronization**: `fft_forward` must call `cudaDeviceSynchronize()` (or equivalent) before returning so that all GPU work is complete when the function exits.
9. **No allocation in hot path**: `fft_forward` must not call `cudaMalloc`, `cudaFree`, or perform any one-time initialization. All such work belongs in `fft_init`.

## Build Script

You must provide a `build.sh` that compiles `solution.cu` into a shared library `solution.so`. The script runs in a temporary directory containing your `solution.cu`; the eval harness is then compiled from its read-only location (`/workspace/eval/harness.cu`) and linked against your `solution.so`.

Example `build.sh` (minimal — you are encouraged to customize):

```bash
#!/bin/bash
nvcc -O2 -arch=native -Xcompiler -fPIC -shared -o solution.so solution.cu
```

The only required flags are `-Xcompiler -fPIC -shared` to produce a shared library. Beyond that, you have full control over compilation. Useful flags to consider:

- **`-arch=native`** — target the GPU architecture available on this machine. You can also query `nvidia-smi` or use `cudaGetDeviceProperties` to determine the compute capability and pass the specific `-arch=sm_XX` flag.
- **`-O3`** — more aggressive optimization than `-O2`.
- **`--use_fast_math`** — enable fast (less precise) math intrinsics. Can significantly speed up `sincosf`, `__fmaf_rn`, etc.
- **`--ftz=true`** — flush denormals to zero, avoiding slow denormal handling.
- **`--maxrregcount=N`** — limit registers per thread to control occupancy.
- **`--prec-div=false`** — use fast reciprocal for division.

## Hardware Discovery

You can query the GPU at runtime or in your build script to determine architecture, shared memory size, L2 cache size, memory bandwidth, SM count, and other capabilities. Use `nvidia-smi`, `cudaGetDeviceProperties`, or `nvcc --ptxas-options=-v` to make informed optimization decisions rather than guessing. The specific GPU available may vary — do not hardcode hardware assumptions.

## Problem Context

The input and output buffers are each `N × 8` bytes of GPU global memory (one `float2` per element) — for example, 256 MB each at N = 2^25 (33.5M complex floats × 8 bytes). A naive GPU FFT that launches one kernel per butterfly stage (`log2(N)` stages for radix-2) incurs significant kernel launch overhead and poor memory access patterns.

The key challenge on a GPU is different from a CPU: you have massive parallelism (thousands of threads) but must carefully manage **shared memory** (limited per block), **global memory coalescing** (adjacent threads must access adjacent addresses), **warp divergence** (threads in a warp should follow the same path), and **kernel launch overhead** (fewer, larger kernels are better than many small ones).

A well-optimized GPU FFT processes small sub-FFTs entirely in shared memory or registers, then combines them with a small number of global memory passes. The gap between a naive per-stage kernel and an optimized implementation is typically **10-50x**.

The DFT is defined as:

\[
X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-2\pi i \cdot nk / N}, \quad k = 0, 1, \ldots, N-1
\]

## Optimization Directions

Below are some starting points for optimization. These can and should be combined. This list is not exhaustive — you are encouraged to explore approaches not listed here.

- **Four-step (Bailey) FFT**: decompose the 1D FFT of size N as a 2D matrix. Perform sub-FFTs along one dimension in shared memory, apply twiddle factors, transpose, then sub-FFTs along the other dimension. This approach minimizes global memory passes for large N by converting the 1D problem into smaller independent sub-FFTs that fit in shared memory.

- **Stockham auto-sort FFT**: a ping-pong formulation that alternates between two buffers, reading from one and writing to the other with naturally coalesced access. Eliminates the need for a separate bit-reversal permutation. Fuse multiple Stockham passes into a shared-memory mega-kernel to minimize global memory traffic.

- **Shared memory tiling**: load contiguous blocks of data into shared memory, perform multiple butterfly stages there (avoiding repeated global memory round-trips), then write back. Shared memory has ~100x lower latency than global memory. The sub-FFT size is limited by shared memory capacity per block (query the device for exact limits).

- **Warp-shuffle FFT**: for sub-FFTs of size ≤32 (warp size), use `__shfl_xor_sync` or `__shfl_sync` to exchange data between threads within a warp without shared memory. This avoids bank conflicts entirely and has the lowest latency of any data exchange mechanism.

- **Coalesced global memory access**: ensure that consecutive threads in a warp read/write consecutive memory addresses. In the butterfly pattern, this means choosing the right loop ordering and data layout so that thread `t` accesses element `t` (not element `t * stride`).

- **Mixed-radix decomposition**: use higher-radix butterflies (radix-4, radix-8, radix-16, or higher) to reduce the number of stages. Fewer stages means fewer global memory passes and fewer kernel launches. Choose the radix that best balances shared memory usage against the number of global passes for your target N.

- **Register-level FFT**: compute small FFTs (size 2-16) entirely in registers within a single thread, then combine via shared memory or shuffles. This maximizes instruction-level parallelism and minimizes memory traffic.

- **Hierarchical decomposition**: decompose the large FFT into thread-level (registers), block-level (shared memory), and grid-level (global memory) stages. Each level handles the sub-FFTs that fit its memory tier, minimizing data movement between tiers.

- **Twiddle factor precomputation**: use `fft_init` to precompute twiddle factors into a device buffer. In `fft_forward`, read them via `__ldg` for L2-cached access instead of computing with `sincosf` on every call. Computing twiddle factors on-the-fly with `sincosf` in the hot path is a common bottleneck. Precomputing them in `fft_init` or deriving them from fewer base values (e.g. `w2 = w1*w1`, `w3 = w2*w1`) is almost always faster.

- **Minimizing kernel launches and global memory passes**: each kernel launch costs overhead, and each global-memory pass reads/writes the full buffer. Fewer kernel launches reduces overhead, but CUDA graph capture can mitigate launch costs for multi-kernel approaches. Focus on minimizing total global memory traffic rather than a specific kernel count.

- **Cooperative groups for single-kernel FFT**: use `cooperative_groups::grid::sync()` to synchronize across all blocks within a single kernel launch, eliminating kernel launch overhead entirely. This requires launching with `cudaLaunchCooperativeKernel` and staying within the GPU's occupancy limits, but enables a zero-launch-overhead FFT where all stages execute in one kernel.

- **Inline PTX assembly**: for final-mile optimization, use inline PTX via `asm volatile(...)` for fine-grained control over memory operations. Key opportunities: `ld.global.nc` for non-cached loads of input data that won't be reused, `st.streaming` for write-through stores on output, and `fma.rn.f32` for fused twiddle multiply-accumulate chains. This is most effective after the algorithm is already well-optimized.

- **CUDA graph capture**: capture multi-kernel launch sequences as a CUDA graph in `fft_init` and replay with `cudaGraphLaunch` in `fft_forward` to eliminate per-call launch overhead. This is especially effective when the kernel sequence is fixed across calls.

- **Coalesced tile transposes**: when accessing columns of a row-major matrix, consecutive threads read addresses separated by the row stride, wasting most of each cache line. An explicit tile transpose kernel via shared memory converts column access into row access, making subsequent kernels fully coalesced. This is often worth the extra kernel launch.

- **Bandwidth-aware design**: the GPU has finite memory bandwidth. Each global memory pass reads or writes the full buffer. Minimizing the number of global passes (by fusing stages, using shared memory, or combining operations) directly reduces execution time. Reason about how many bytes your implementation moves and compare to the theoretical bandwidth limit (query the device).

- **Running your own GPU tests**: any ad-hoc GPU run (a custom test binary, microbenchmark, `nvidia-smi`, `compute-sanitizer`, etc.) must go through `run_on_gpu(command, cwd)`, which grabs the shared GPU lock for you and is capped at 15s — see the **GPU Access Policy** section. Never launch GPU work directly in the shell.

- **Profiling with Nsight tools**: profiling tools are available as MCP tools that handle building, GPU exclusivity, and output collection automatically. Use `run_nsys_profile(solution_path, build_path, "")` for system-level traces (kernel timelines, CUDA API statistics, GPU utilization). Use `run_ncu_profile(solution_path, build_path, "")` for detailed per-kernel metrics (occupancy, memory throughput, warp stall reasons, instruction mix). Pass `""` for `extra_args` to use sensible defaults, or pass custom flags to replace defaults entirely, including the kernel filter (from `kernels`), so add your own (e.g. `run_ncu_profile(solution_path, build_path, "--metrics dram__throughput.avg.pct_of_peak_sustained_elapsed -k regex:stockham -c 1")`). After achieving a correct solution, profile it before attempting further optimizations — data-driven optimization is far more effective than intuition. Profiles of the benchmark binary also include the harness's own kernels (cuRAND input generation, the single- and double-precision cuFFT transforms, and the correctness reduction); the double-precision cuFFT kernels are the correctness reference, not a performance target.

- **Disassembly and source-level profiling**: two additional MCP tools localize a profiling verdict down to specific source lines and the SASS they emit.
  - `run_cuda_disasm(solution_path, build_path)` — dump your kernels' **PTX and SASS** (GPU device disassembly; no GPU run, no lock, ~seconds). Returns a per-kernel **summary** (registers, shared memory, instruction count, spill markers, a functional-category breakdown — `fp`/`int`/`convert`/`memory`/… summing to the total — and the full opcode histogram) and writes the full disassembly to greppable files you can `rg`: `/workspace/cuda_disasm_solution.sass.txt` and `/workspace/cuda_disasm_solution.ptx.txt`. The SASS is annotated with `//## File ..., line N` source markers (your `build.sh` is rebuilt with `--generate-line-info` appended; this does not change codegen). Use `mode="sass"`/`"ptx"`/`"both"`. Diff the SASS before/after a change instead of guessing register pressure, spills, or instruction selection — such guesses repeatedly prove wrong.
  - `run_ncu_source(solution_path, build_path)` — **per-instruction warp-stall PC sampling fused with source lines**: which `file:line` (and which SASS instruction) actually burns cycles, and the dominant *stall reason* there (`long_scoreboard` = global/memory latency, `short_scoreboard` = shared/MIO, `mio_throttle`/`lg_throttle` = memory-pipe pressure, `barrier`/`wait` = sync/fixed-latency deps; `selected`/`not_selected` just mean the line issues a lot). GPU-locked (runs an Nsight Compute sampling pass) but lighter than `run_ncu_profile`. Returns inline the **top source lines** (samples aggregated across the instructions a line generates — the "which line costs" answer) and the **top individual instructions**, each with its stall reason; the full per-instruction listing is written to `/workspace/ncu_source_solution.txt`. The kernels to profile are auto-derived from the disassembly; pass `kernels="<substr1,substr2>"` to narrow. **Note**: per-instruction PC sampling is generally unavailable for kernels launched via a **CUDA graph** — if you capture a graph, use `run_ncu_profile` / `run_nsys_profile` instead.

- **Mixed-precision and tensor cores**: the correctness threshold may still allow selective use of reduced precision. FP32 butterfly arithmetic is the safe default. FP16 can be used for **intermediate global memory buffers** between stages — convert FP32 results to FP16 before writing to global memory, and convert back to FP32 after reading — reducing memory traffic at the cost of precision. The added error grows with N and with how many stages store reduced precision, so whether it meets the requirement depends on your design and the configured threshold: measure your rel-L2 error against the value the harness reports rather than assuming. The same applies to tensor-core paths (`wmma`, `mma.sync`), which operate in reduced precision — evaluate them empirically instead of assuming they pass or fail.

- **Compilation flag tuning**: use `build.sh` to control nvcc optimization flags. Key tradeoff: `--maxrregcount=N` controls register pressure vs occupancy — lower values force more concurrent blocks but may cause register spills that hurt performance. Profile with `nvcc --ptxas-options=-v` to see register usage and spills, then tune N accordingly. Also consider `-O3` over `-O2`, and `--use_fast_math` for faster trig functions (the correctness threshold may tolerate some reduced precision — verify against the harness).

## Baseline

The following is a working (but slow) naive GPU radix-2 Cooley-Tukey implementation. It launches one bit-reversal kernel plus one kernel per butterfly stage (`log2(N)` stages), with no shared memory usage. Expect it to be 10-50x slower than cuFFT.

**`build.sh`:**

```bash
#!/bin/bash
nvcc -O2 -arch=native -Xcompiler -fPIC -shared -o solution.so solution.cu
```

**`solution.cu`:**

```cuda
#include <cmath>
#include <cuda_runtime.h>

static int g_N;

__global__ void bit_reverse_copy_kernel(const float2* in, float2* out, int N, int bits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int rev = 0;
    for (int b = 0; b < bits; b++)
        if (i & (1 << b)) rev |= (1 << (bits - 1 - b));
    out[rev] = in[i];
}

__global__ void butterfly_kernel(float2* data, int N, int half_len, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    int group = idx / half_len;
    int j = idx % half_len;
    int even = group * len + j;
    int odd  = even + half_len;

    float angle = -2.0f * M_PI * j / len;
    float w_re, w_im;
    sincosf(angle, &w_im, &w_re);

    float2 e = data[even];
    float2 o = data[odd];
    float t_re = w_re * o.x - w_im * o.y;
    float t_im = w_re * o.y + w_im * o.x;

    data[even] = make_float2(e.x + t_re, e.y + t_im);
    data[odd]  = make_float2(e.x - t_re, e.y - t_im);
}

void fft_init(int N) {
    g_N = N;
}

void fft_forward(const float2* input, float2* output) {
    int N = g_N;
    int bits = 0;
    for (int tmp = N; tmp > 1; tmp >>= 1) bits++;

    int threads = 256;
    int blocks_br = (N + threads - 1) / threads;
    bit_reverse_copy_kernel<<<blocks_br, threads>>>(input, output, N, bits);

    int blocks_bf = (N / 2 + threads - 1) / threads;
    for (int len = 2; len <= N; len <<= 1) {
        butterfly_kernel<<<blocks_bf, threads>>>(output, N, len / 2, len);
    }

    cudaDeviceSynchronize();
}
```

## GPU Access Policy

**The GPU is shared and access is serialized across many workers running at the same time.** Whenever you run *anything* on the GPU yourself — testing a compiled binary, an ad-hoc microbenchmark, your own timing harness, `nvidia-smi`, `compute-sanitizer`, `cuda-memcheck`, a quick correctness check — you **MUST** route it through the GPU-lock tool:

```
mcp__tools__run_on_gpu(command="nvcc -O3 -arch=native test.cu -o test && ./test", cwd="/workspace")
```

This acquires the same exclusive GPU lock that `run_evaluation` and the profiler tools use, so your run does not collide with other workers and nobody's timing measurements get corrupted. **Do not run GPU work directly in the shell/bash** — that bypasses the lock and invalidates everyone's results (including your own).

`run_on_gpu` returns the command's exit code, the GPU-lock timing, and its stdout/stderr. The command is **hard-capped at 15 seconds**: if it has not finished by then it (and its children) are killed and the lock is released. This tool is for staging and quick tests only — for full timing or profiling runs, use `run_evaluation` and the profiler tools below, which handle building, GPU exclusivity, and longer runs for you. Building/compiling that does not touch the GPU can be done directly in the shell; only the GPU-touching step needs `run_on_gpu`.

## Evaluation

Use the provided evaluation tool to test your solution (it builds, runs, and benchmarks under the GPU lock for you — you do not need `run_on_gpu` for this):

```
mcp__tools__run_evaluation(solution_path="/workspace/solution.cu", build_path="/workspace/build.sh")
```

The evaluation harness will:
1. Run your `build.sh` to compile `solution.cu` into `solution.so`
2. Link the harness: `nvcc -O2 -o benchmark harness.cu ./solution.so -lcufft -lcurand -Xlinker -rpath,$ORIGIN`
3. Call `fft_init(N)` once (cold path, not timed)
4. Loop over many iterations, and on **each** iteration: generate a fresh random complex input on-device, time single-precision cuFFT on it for the reference time, run double-precision cuFFT on it to produce the correctness reference, run your `fft_forward`, and check correctness (relative L2 error against the fp64 reference at or below the harness's reported threshold). Only your `fft_forward` call is timed for the metric; input generation, the cuFFT runs, and the comparison are excluded from the measurement.
5. Continue until at least 5 seconds of loop wall time and a minimum iteration count; correctness must pass on every iteration (worst-case error is reported)
6. Return `SUCCESS, <avg_microseconds>` or `FAILURE, <error>`

Both `solution.cu` and `build.sh` must be in the same directory. The eval tool finds `build.sh` via the `build_path` argument.

On success, the evaluation also reports the single-precision cuFFT reference time for the same transform. Use this to gauge how much headroom remains and to set optimization targets.

## Debugging Correctness Errors

The evaluation reports the relative L2 error on both success (worst case across iterations) and failure (the offending iteration). The magnitude tells you what kind of bug you have:

- **`rel_l2_error` close to 1.414 (sqrt(2))**: your output is uncorrelated with the reference. This indicates a fundamental algorithm bug — wrong index mapping, incorrect twiddle factors, or wrong butterfly ordering. Check the mathematical correctness of your decomposition. Stale output looks the same: if `fft_forward` returns without writing the current call's result, the previous call's output is compared against the new input's reference.
- **`rel_l2_error` close to 1.0**: output may be all zeros or a copy of the input (for example, if your kernels never ran). Check that kernels launch successfully and synchronize.
- **`rel_l2_error` slightly above the threshold**: precision issue. Consider improving numerical stability of twiddle computation or avoiding `--use_fast_math` for trigonometric functions.
