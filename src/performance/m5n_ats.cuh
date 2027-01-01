/* SPDX-License-Identifier: MIT
   ATS score-tree and short-attention tiling adapted from Megla123/Scream-P100,
   engine-m5n/src/m5n_atw.cuh at 3d47b7a266fd8e5b5eecd33b1e7d10b3a6afd6ad.
   Integration, bounds and V synchronization adapted for Golden A.

MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 Megla123 (the Tesla P100 port; see NOTICE.md)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#pragma once
#include "m5n_kern.cuh"

namespace m5n {

static_assert(ITOP == 2048 && QHC == 8 && HD == 256, "ATS T=1 layout");
constexpr int ATS_MIN = 128;
constexpr int ATS_MAX = ITOP;
constexpr int ATS_MIN_CTX = 4 * ITOP;

inline bool ats_eligible(int pos, int ctx, int local_rows, bool kv_ram, bool attn2,
                         int graphs, bool capturing) {
    // Compare the zero-based index before adding one, even for malformed inputs.
    return pos >= ATS_MIN - 1 && pos < ATS_MAX && ctx >= ATS_MIN_CTX &&
           pos < local_rows && !kv_ram && attn2 && graphs == 0 && !capturing;
}

// Adapted from upstream half_trees: assign one score per surviving lane.
// Keep the lower subtree as the left operand, as in Golden A's lane-0 tree.
template <int Offset>
__device__ __forceinline__ void ats_half_trees(float* x, int lane) {
    const bool high = lane & Offset;
#pragma unroll
    for (int i = 0; i < Offset; ++i) {
        const float keep = high ? x[i + Offset] : x[i];
        const float send = high ? x[i] : x[i + Offset];
        const float other = __shfl_xor_sync(0xffffffffu, send, Offset);
        x[i] = high ? other + keep : keep + other;
    }
    if constexpr (Offset > 1) ats_half_trees<Offset / 2>(x, lane);
}

// One warp shares four K rows across all eight heads; Q is cached per CTA.
__global__ void __launch_bounds__(256) k_ats_scores(
    const float* __restrict__ q, const __half* __restrict__ key, int n,
    float* __restrict__ scores) {
    __shared__ float qs[QHC][HD];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int h = 0; h < QHC; ++h) qs[h][t] = q[h * HD + t];
    __syncthreads();

    for (int p0 = 4 * (warp * gridDim.x + blockIdx.x); p0 < n; p0 += 32 * gridDim.x) {
        float kv[4][8], dot[4 * QHC];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = min(p0 + k, n - 1);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                kv[k][j] = __half2float(key[(size_t) p * HD + lane + 32 * j]);
        }
#pragma unroll
        for (int h = 0; h < QHC; ++h) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float d = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) d = fmaf(qs[h][lane + 32 * j], kv[k][j], d);
                dot[k * QHC + h] = d;
            }
        }
        ats_half_trees<16>(dot, lane);
        const int p = p0 + (lane >> 3);
        if (p < n) scores[(lane & 7) * ITOP + p] = dot[0] * (1.f / 16.f);
    }
}

// Golden A's per-thread softmax sums (t, t+256, ...) and block_sum tree.
__global__ void __launch_bounds__(256) k_ats_weights(
    int n, float* __restrict__ scores, float* __restrict__ sums) {
    __shared__ float red[32];
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float* s = scores + h * ITOP;
    float mx = -INFINITY;
    for (int p = t; p < n; p += 256) mx = fmaxf(mx, s[p]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();

    float sum = 0.f;
    for (int p = t; p < n; p += 256) {
        const float e = s[p] == -INFINITY ? 0.f : expf(s[p] - mx);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    if (t == 0) sums[h] = sum;
}

constexpr int ATS_VALUE_DIMS = 16, ATS_VALUE_HEADS = 4, ATS_VALUE_ROWS = 32;

// One CTA shares V across four heads. Barriers protect each tile on sm_60;
// there is no warp-to-warp polling, nor any read of tail positions.
__global__ void __launch_bounds__(ATS_VALUE_DIMS * ATS_VALUE_HEADS) k_ats_values(
    const __half* __restrict__ value, int n, const float* __restrict__ weights,
    const float* __restrict__ sums, float* __restrict__ out) {
    constexpr int D = ATS_VALUE_DIMS, H = ATS_VALUE_HEADS, R = ATS_VALUE_ROWS;
    __shared__ float vv[R][D], ee[H][R];
    const int t = threadIdx.x, d = t % D, h = t / D;
    const int dim0 = blockIdx.x * D, head0 = blockIdx.y * H;
    float acc = 0.f;
    for (int p0 = 0; p0 < n; p0 += R) {
        const int count = min(n - p0, R);
        for (int r = h; r < count; r += H)
            vv[r][d] = __half2float(value[(size_t) (p0 + r) * HD + dim0 + d]);
        for (int i = t; i < H * R; i += D * H)
            if (i % R < count) ee[i / R][i % R] = weights[(head0 + i / R) * ITOP + p0 + i % R];
        __syncthreads();
        for (int r = 0; r < count; ++r) {
            const float e = ee[h][r];
            if (e != 0.f) acc = fmaf(e, vv[r][d], acc);
        }
        __syncthreads();
    }
    out[(head0 + h) * HD + dim0 + d] = acc / sums[head0 + h];
}

}  // namespace m5n