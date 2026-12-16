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

// Naive CPU radix-2 Cooley-Tukey FFT: a bit-reversal copy followed by log2(N)
// butterfly passes, twiddles computed on the fly. This is the baseline
// documented in prompt.md -- it satisfies the task constraints (no external FFT
// library, single-threaded, CPU only) and is deliberately unoptimized.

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
