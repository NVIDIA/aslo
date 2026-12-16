/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * CPU FFT benchmark harness.
 *
 * Two-stage build:
 *   1. Agent's build.sh compiles solution.cpp into solution.so
 *   2. Harness links: nvcc -O2 -o benchmark -DFFT_N_LOG2=<n> -DFFT_TOLERANCE_DB=<db>
 *        harness.cu ./solution.so -lcufft -lcurand -Xlinker -rpath,$ORIGIN
 *
 * Same verification loop as tasks/fft_gpu/eval/harness.cu. The candidate runs
 * on the CPU; the GPU only generates inputs and computes and checks the
 * reference, all outside the timed region.
 *
 * Every benchmark iteration uses a FRESH random input, so a candidate cannot
 * cache or over-fit to a single fixed input. Inputs come from the same cuRAND
 * generator as fft_gpu, seeded per run after fft_init, so they cannot be
 * predicted either.
 * Correctness is measured against a double-precision (Z2Z) cuFFT transform of
 * the same input, so the reported error is the candidate's true error.
 *
 * Steps:
 *   1. Cold path (not timed): create the cuRAND generator and the fp64 cuFFT
 *      plan, allocate device buffers and page-locked host buffers, call the
 *      candidate's fft_init, then seed the generator with a per-run random seed.
 *   2. Warmup: a few untimed gen/reference/candidate iterations.
 *   3. Per-iteration loop (correctness + timing fused), run until the loop's
 *      cumulative wall time reaches MIN_BENCH_SECONDS and at least
 *      MIN_BENCH_ITERS iterations have completed:
 *        a. generate a fresh random complex input on-device and copy it to
 *           the host input buffer                                 [untimed]
 *        b. compute the fp64 cuFFT reference for this input      [untimed]
 *        c. time the candidate's fft_forward (input -> output)    [the metric]
 *        d. copy the output to the device and compute relative
 *           L2(output, fp64 reference) via a deterministic two-stage
 *           reduction; fail if any iteration exceeds the tolerance
 *           (correctness = worst case)                            [untimed]
 *   4. Print structured results to stdout (input seed, CANDIDATE avg, and the
 *      worst-case relative L2).
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <random>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <curand.h>

extern "C" void fft_init(int N);
extern "C" void fft_forward(const float* input, float* output);

// FFT_N_LOG2 is injected by the eval server (-DFFT_N_LOG2=<n>, from the
// FFT_LOG2_N env var / task_config.json); the default here keeps the harness
// compilable standalone. FFT_N stays int (sizes are kept <= 2^30).
#ifndef FFT_N_LOG2
#define FFT_N_LOG2 25
#endif
static constexpr int FFT_N = 1 << FFT_N_LOG2;
// FFT_TOLERANCE_DB is injected by the eval server (-DFFT_TOLERANCE_DB=<db>, from
// the FFT_SNR_DB env var / task_config.json, negated); the default here keeps the
// harness compilable standalone and matches the config default (SNR 100 dB).
#ifndef FFT_TOLERANCE_DB
#define FFT_TOLERANCE_DB -100.0
#endif
static constexpr double TOLERANCE_DB = FFT_TOLERANCE_DB;
// The scoring loop runs until its cumulative wall time (input generation +
// reference + candidate + correctness check for every iteration) reaches
// MIN_BENCH_SECONDS AND at least MIN_BENCH_ITERS iterations have completed.
// These (and WARMUP_ITERS) are injectable (-DFFT_MIN_BENCH_SECONDS /
// -DFFT_MIN_BENCH_ITERS / -DFFT_WARMUP_ITERS) without a code edit. The
// defaults are lower than fft_gpu's because one CPU transform takes hundreds of
// milliseconds rather than hundreds of microseconds.
#ifndef FFT_MIN_BENCH_SECONDS
#define FFT_MIN_BENCH_SECONDS 5.0
#endif
#ifndef FFT_MIN_BENCH_ITERS
#define FFT_MIN_BENCH_ITERS 10
#endif
#ifndef FFT_WARMUP_ITERS
#define FFT_WARMUP_ITERS 3
#endif
static constexpr double MIN_BENCH_SECONDS = FFT_MIN_BENCH_SECONDS;
static constexpr int MIN_BENCH_ITERS = FFT_MIN_BENCH_ITERS;
static constexpr int WARMUP_ITERS = FFT_WARMUP_ITERS;
// The input generator's seed is drawn per run, after fft_init returns, and is
// printed with the results, so a candidate can neither predict nor precompute
// the inputs. -DFFT_SEED=<n> pins it to reproduce a run.
static unsigned long long draw_seed() {
#ifdef FFT_SEED
    return (unsigned long long)(FFT_SEED);
#else
    std::random_device rd;
    return ((unsigned long long)rd() << 32) | rd();
#endif
}

// Reduction launch config. REDUCE_BLOCKS bounds the size of the partials buffer
// and the work of the single-block finalize kernel.
static constexpr int REDUCE_THREADS = 256;
static constexpr int REDUCE_BLOCKS = 1024;

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

#define CUFFT_CHECK(call) do { \
    cufftResult err = (call); \
    if (err != CUFFT_SUCCESS) { \
        fprintf(stderr, "cuFFT error at %s:%d: %d\n", __FILE__, __LINE__, err); \
        exit(1); \
    } \
} while(0)

#define CURAND_CHECK(call) do { \
    curandStatus_t err = (call); \
    if (err != CURAND_STATUS_SUCCESS) { \
        fprintf(stderr, "cuRAND error at %s:%d: %d\n", __FILE__, __LINE__, err); \
        exit(1); \
    } \
} while(0)

// Map cuRAND's (0,1] uniform output into (-1,1] (broadband input, as in fft_gpu).
__global__ void to_signed(float* data, size_t count) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < count; i += stride) {
        data[i] = 2.0f * data[i] - 1.0f;
    }
}

// Widen the fp32 input to fp64 for the double-precision reference transform.
__global__ void to_double(const float* in, double* out, size_t count) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < count; i += stride) {
        out[i] = (double)in[i];
    }
}

// Stage 1 of the relative-L2 reduction: each block reduces its grid-stride slice
// and writes one (num, den) partial pair. num = sum (cand-ref)^2, den = sum ref^2.
// Accumulated in double for precision at tight tolerances.
__global__ void rel_l2_partials(const float* cand, const double* ref,
                                size_t count, double* partials) {
    __shared__ double s_num[REDUCE_THREADS];
    __shared__ double s_den[REDUCE_THREADS];

    double num = 0.0, den = 0.0;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < count; i += stride) {
        double c = (double)cand[i];
        double r = ref[i];
        double diff = c - r;
        num += diff * diff;
        den += r * r;
    }
    s_num[threadIdx.x] = num;
    s_den[threadIdx.x] = den;
    __syncthreads();

    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_num[threadIdx.x] += s_num[threadIdx.x + off];
            s_den[threadIdx.x] += s_den[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = s_num[0];
        partials[gridDim.x + blockIdx.x] = s_den[0];
    }
}

// Stage 2: a single block sums the partials in fixed index order (deterministic)
// into accum[0]=num, accum[1]=den.
__global__ void rel_l2_finalize(const double* partials, int nblocks, double* accum) {
    __shared__ double s_num[REDUCE_THREADS];
    __shared__ double s_den[REDUCE_THREADS];

    double num = 0.0, den = 0.0;
    for (int i = threadIdx.x; i < nblocks; i += blockDim.x) {
        num += partials[i];
        den += partials[nblocks + i];
    }
    s_num[threadIdx.x] = num;
    s_den[threadIdx.x] = den;
    __syncthreads();

    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_num[threadIdx.x] += s_num[threadIdx.x + off];
            s_den[threadIdx.x] += s_den[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        accum[0] = s_num[0];
        accum[1] = s_den[0];
    }
}

// Host buffer for the candidate: page-aligned (so also the 64-byte alignment the
// interface promises), first touched on the CPU, then page-locked so the
// per-iteration copies are DMA transfers that neither run on the CPU nor show
// up in perf profiles of the candidate.
static float* alloc_host(size_t bytes) {
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t padded = (bytes + page - 1) / page * page;
    void* ptr = aligned_alloc(page, padded);
    if (!ptr) {
        fprintf(stderr, "ERROR: aligned_alloc failed for %zu bytes\n", padded);
        exit(1);
    }
    memset(ptr, 0, padded);
    CUDA_CHECK(cudaHostRegister(ptr, padded, cudaHostRegisterDefault));
    return static_cast<float*>(ptr);
}

static void free_host(float* ptr) {
    cudaHostUnregister(ptr);
    free(ptr);
}

int main() {
    const size_t float_count = 2 * (size_t)FFT_N;
    const size_t bytes = float_count * sizeof(float);

    // --- 1. Cold path (not timed): RNG, plan, buffers, candidate init, seed ---
    curandGenerator_t gen;
    CURAND_CHECK(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_PHILOX4_32_10));

    cufftHandle plan64;
    CUFFT_CHECK(cufftPlan1d(&plan64, FFT_N, CUFFT_Z2Z, 1));

    float *d_input, *d_output;
    double2 *d_reference64;
    double *d_partials, *d_accum;
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMalloc(&d_reference64, float_count * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_partials, 2 * (size_t)REDUCE_BLOCKS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_accum, 2 * sizeof(double)));

    float* h_input = alloc_host(bytes);
    float* h_output = alloc_host(bytes);

    // Generate a fresh random input on-device into d_input, mapped to (-1,1],
    // and copy it to the candidate's host input buffer. Reproducible from the
    // printed seed (-DFFT_SEED).
    auto gen_input = [&]() {
        CURAND_CHECK(curandGenerateUniform(gen, d_input, float_count));
        to_signed<<<REDUCE_BLOCKS, REDUCE_THREADS>>>(d_input, float_count);
        CUDA_CHECK(cudaMemcpy(h_input, d_input, bytes, cudaMemcpyDeviceToHost));
    };

    // Double-precision cuFFT of the current d_input, in place in d_reference64:
    // the correctness reference.
    auto reference64 = [&]() {
        to_double<<<REDUCE_BLOCKS, REDUCE_THREADS>>>(
            d_input, (double*)d_reference64, float_count);
        CUFFT_CHECK(cufftExecZ2Z(plan64, (cufftDoubleComplex*)d_reference64,
                                 (cufftDoubleComplex*)d_reference64, CUFFT_FORWARD));
    };

    fft_init(FFT_N);

    const unsigned long long seed = draw_seed();
    CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(gen, seed));

    // --- 2. Warmup (not timed) ---
    for (int i = 0; i < WARMUP_ITERS; i++) {
        gen_input();
        reference64();
        fft_forward(h_input, h_output);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // --- 3. Per-iteration correctness + timing loop ---
    double total_cand_us = 0.0;
    int iters = 0;
    double max_rel_err = 0.0;
    bool failed = false;

    auto loop_start = std::chrono::steady_clock::now();
    while (true) {
        // a. fresh random input on the host (untimed)
        gen_input();

        // b. fp64 correctness reference (untimed); finish all GPU work before
        //    the timed call so nothing overlaps the candidate
        reference64();
        CUDA_CHECK(cudaDeviceSynchronize());

        // c. time the candidate (the metric)
        auto t0 = std::chrono::steady_clock::now();
        fft_forward(h_input, h_output);
        auto t1 = std::chrono::steady_clock::now();
        total_cand_us += std::chrono::duration<double, std::micro>(t1 - t0).count();

        // d. correctness vs the fp64 reference on-device (untimed),
        //    deterministic two-stage reduction
        CUDA_CHECK(cudaMemcpy(d_output, h_output, bytes, cudaMemcpyHostToDevice));
        rel_l2_partials<<<REDUCE_BLOCKS, REDUCE_THREADS>>>(
            d_output, (const double*)d_reference64, float_count, d_partials);
        rel_l2_finalize<<<1, REDUCE_THREADS>>>(d_partials, REDUCE_BLOCKS, d_accum);
        double accum[2];
        CUDA_CHECK(cudaMemcpy(accum, d_accum, 2 * sizeof(double), cudaMemcpyDeviceToHost));

        double rel_err = (accum[1] == 0.0) ? ((accum[0] == 0.0) ? 0.0 : 1e30)
                                           : sqrt(accum[0] / accum[1]);
        if (rel_err > max_rel_err) max_rel_err = rel_err;

        double tolerance_linear = pow(10.0, TOLERANCE_DB / 20.0);
        if (std::isnan(rel_err) || rel_err > tolerance_linear) {
            double rel_err_db = 20.0 * log10(rel_err);
            printf("CORRECTNESS FAIL rel_l2_error=%.6e (%.1f dB) required=%.1f dB "
                   "size=%d iter=%d\n",
                   rel_err, rel_err_db, TOLERANCE_DB, FFT_N, iters);
            failed = true;
            break;
        }

        iters++;
        // Gate on the cumulative wall time of the whole scoring loop (gen +
        // reference + candidate + correctness), not just candidate time.
        double loop_elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - loop_start).count();
        if (loop_elapsed_s >= MIN_BENCH_SECONDS && iters >= MIN_BENCH_ITERS) break;
    }

    // --- 4. Report ---
    printf("INPUT seed=%llu\n", seed);
    if (!failed) {
        double max_rel_err_db = 20.0 * log10(max_rel_err);
        printf("CORRECTNESS PASS max_rel_l2_error=%.6e (%.1f dB) required=%.1f dB iters=%d\n",
               max_rel_err, max_rel_err_db, TOLERANCE_DB, iters);
        printf("CANDIDATE avg_us=%.1f iters=%d\n", total_cand_us / iters, iters);
    }

    curandDestroyGenerator(gen);
    CUFFT_CHECK(cufftDestroy(plan64));
    free_host(h_input);
    free_host(h_output);
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_reference64);
    cudaFree(d_partials);
    cudaFree(d_accum);
    return failed ? 1 : 0;
}
