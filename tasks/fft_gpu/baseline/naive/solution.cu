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

// Naive GPU radix-2 Cooley-Tukey FFT: one bit-reversal kernel plus one kernel
// per butterfly stage (log2(N) stages), all in global memory, twiddles computed
// on the fly. This is the baseline documented in prompt.md -- it satisfies the
// task constraints (no cuFFT) and is deliberately unoptimized.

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
