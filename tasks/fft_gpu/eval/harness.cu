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
 * GPU FFT benchmark harness.
 *
 * Linked against the candidate's solution.so (built by its build.sh):
 *   nvcc -O2 -o benchmark -DFFT_N_LOG2=<n> -DFFT_TOLERANCE_DB=<db>
 *     harness.cu ./solution.so -lcufft -lcurand -Xlinker -rpath,$ORIGIN
 *
 * Every benchmark iteration uses a FRESH random input generated on-device, so a
 * candidate cannot cache or over-fit to a single fixed input. The generator is
 * seeded per run after fft_init, so the inputs cannot be predicted either.
 *
 * Correctness is measured against a double-precision (Z2Z) cuFFT transform of
 * the same input, so the reported error is the candidate's true error rather
 * than its distance from another single-precision FFT. The single-precision
 * (C2C) cuFFT transform is run only to time the reference. Both transforms
 * share one cuFFT work area, and the fp64 one runs in place, to keep the
 * harness's GPU footprint down.
 *
 * Steps:
 *   1. Cold path (not timed): create the cuRAND generator and the cuFFT plans,
 *      allocate device buffers, call the candidate's fft_init, then seed the
 *      generator with a per-run random seed.
 *   2. Warmup: a few untimed gen/reference/candidate iterations.
 *   3. Per-iteration loop (correctness + timing fused), run until the loop's
 *      cumulative wall time reaches MIN_BENCH_SECONDS and at least
 *      MIN_BENCH_ITERS iterations have completed:
 *        a. generate a fresh random complex input on-device      [untimed]
 *        b. time fp32 cuFFT (input -> d_reference) for this input
 *        c. compute the fp64 cuFFT reference for this input      [untimed]
 *        d. time the candidate's fft_forward (input -> output)    [the metric]
 *        e. compute relative L2(output, fp64 reference) on-device [untimed]
 *           via a deterministic two-stage reduction; fail if any
 *           iteration exceeds the tolerance (correctness = worst case).
 *   4. Print structured results to stdout (input seed, CANDIDATE avg,
 *      REFERENCE avg, and the worst-case relative L2).
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <random>
#include <cuda_runtime.h>
#include <cufft.h>
#include <curand.h>

extern void fft_init(int N);
extern void fft_forward(const float2* input, float2* output);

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
// -DFFT_MIN_BENCH_ITERS / -DFFT_WARMUP_ITERS) so the eval server can shorten the
// loop for profiling (e.g. ncu, which profiles every launch) without a code
// edit; eval/nsys use the defaults below.
#ifndef FFT_MIN_BENCH_SECONDS
#define FFT_MIN_BENCH_SECONDS 5.0
#endif
#ifndef FFT_MIN_BENCH_ITERS
#define FFT_MIN_BENCH_ITERS 100
#endif
#ifndef FFT_WARMUP_ITERS
#define FFT_WARMUP_ITERS 5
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

// Map cuRAND's (0,1] uniform output into (-1,1], matching the broadband input
// the original host generator produced (uniform in [-1,1)).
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

int main() {
    const size_t float_count = 2 * (size_t)FFT_N;

    // --- 1. Cold path (not timed): RNG, plans, buffers, candidate init, seed ---
    curandGenerator_t gen;
    CURAND_CHECK(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_PHILOX4_32_10));

    // The fp32 (timed) and fp64 (correctness) plans run back to back on the
    // same stream, so they can share one work area sized for the larger.
    cufftHandle plan, plan64;
    size_t work32 = 0, work64 = 0;
    CUFFT_CHECK(cufftCreate(&plan));
    CUFFT_CHECK(cufftCreate(&plan64));
    CUFFT_CHECK(cufftSetAutoAllocation(plan, 0));
    CUFFT_CHECK(cufftSetAutoAllocation(plan64, 0));
    CUFFT_CHECK(cufftMakePlan1d(plan, FFT_N, CUFFT_C2C, 1, &work32));
    CUFFT_CHECK(cufftMakePlan1d(plan64, FFT_N, CUFFT_Z2Z, 1, &work64));
    void* d_work;
    CUDA_CHECK(cudaMalloc(&d_work, work32 > work64 ? work32 : work64));
    CUFFT_CHECK(cufftSetWorkArea(plan, d_work));
    CUFFT_CHECK(cufftSetWorkArea(plan64, d_work));

    float2 *d_input, *d_output, *d_reference;
    double2 *d_reference64;
    double *d_partials, *d_accum;
    CUDA_CHECK(cudaMalloc(&d_input, float_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, float_count * sizeof(float)));
    // Zeroed once so a candidate that never writes its output scores rel-L2 1.0.
    CUDA_CHECK(cudaMemset(d_output, 0, float_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_reference, float_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_reference64, float_count * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_partials, 2 * (size_t)REDUCE_BLOCKS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_accum, 2 * sizeof(double)));

    // Generate a fresh random input on-device into d_input, mapped to (-1,1].
    // Reproducible from the printed seed (-DFFT_SEED).
    auto gen_input = [&]() {
        CURAND_CHECK(curandGenerateUniform(gen, (float*)d_input, float_count));
        to_signed<<<REDUCE_BLOCKS, REDUCE_THREADS>>>((float*)d_input, float_count);
    };

    // Double-precision cuFFT of the current d_input, in place in d_reference64:
    // the correctness reference.
    auto reference64 = [&]() {
        to_double<<<REDUCE_BLOCKS, REDUCE_THREADS>>>(
            (const float*)d_input, (double*)d_reference64, float_count);
        CUFFT_CHECK(cufftExecZ2Z(plan64, (cufftDoubleComplex*)d_reference64,
                                 (cufftDoubleComplex*)d_reference64, CUFFT_FORWARD));
    };

    fft_init(FFT_N);

    const unsigned long long seed = draw_seed();
    CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(gen, seed));

    // --- 2. Warmup (not timed) ---
    for (int i = 0; i < WARMUP_ITERS; i++) {
        gen_input();
        CUFFT_CHECK(cufftExecC2C(plan, (cufftComplex*)d_input,
                                 (cufftComplex*)d_reference, CUFFT_FORWARD));
        reference64();
        fft_forward(d_input, d_output);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // --- 3. Per-iteration correctness + timing loop ---
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    double total_cand_us = 0.0;
    double total_ref_us = 0.0;
    int iters = 0;
    double max_rel_err = 0.0;
    bool failed = false;

    auto loop_start = std::chrono::steady_clock::now();
    while (true) {
        // a. fresh random input (untimed)
        gen_input();

        // b. time fp32 cuFFT for this input (reported as the reference time).
        //    Runs before the fp64 transform so profilers that keep the first
        //    launch of each kernel name show the fp32 cuFFT kernels.
        float ms = 0.0f;
        CUDA_CHECK(cudaEventRecord(ev_start));
        CUFFT_CHECK(cufftExecC2C(plan, (cufftComplex*)d_input,
                                 (cufftComplex*)d_reference, CUFFT_FORWARD));
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        total_ref_us += (double)ms * 1000.0;

        // c. fp64 correctness reference (untimed). Wait for it to finish so a
        //    candidate on its own (non-blocking) stream cannot overlap it and
        //    hide part of its runtime before ev_start.
        reference64();
        CUDA_CHECK(cudaDeviceSynchronize());

        // d. time the candidate (the metric)
        CUDA_CHECK(cudaEventRecord(ev_start));
        fft_forward(d_input, d_output);
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        total_cand_us += (double)ms * 1000.0;

        // e. correctness vs the fp64 reference on-device (untimed),
        //    deterministic two-stage reduction
        rel_l2_partials<<<REDUCE_BLOCKS, REDUCE_THREADS>>>(
            (const float*)d_output, (const double*)d_reference64, float_count, d_partials);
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
        // reference + candidate + correctness), not just candidate GPU time.
        double loop_elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - loop_start).count();
        if (loop_elapsed_s >= MIN_BENCH_SECONDS && iters >= MIN_BENCH_ITERS) break;
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    // --- 4. Report ---
    printf("INPUT seed=%llu\n", seed);
    if (!failed) {
        double max_rel_err_db = 20.0 * log10(max_rel_err);
        printf("CORRECTNESS PASS max_rel_l2_error=%.6e (%.1f dB) required=%.1f dB iters=%d\n",
               max_rel_err, max_rel_err_db, TOLERANCE_DB, iters);
        printf("CANDIDATE avg_us=%.1f iters=%d\n", total_cand_us / iters, iters);
        printf("REFERENCE avg_us=%.1f iters=%d\n", total_ref_us / iters, iters);
    }

    curandDestroyGenerator(gen);
    CUFFT_CHECK(cufftDestroy(plan));
    CUFFT_CHECK(cufftDestroy(plan64));
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_reference);
    cudaFree(d_reference64);
    cudaFree(d_work);
    cudaFree(d_partials);
    cudaFree(d_accum);
    return failed ? 1 : 0;
}
