#pragma once
#include "m5n_kern.cuh"
#include "m5n_wr3.cuh"

namespace m5n {
static_assert(GHC == 12 && GK == 128 && GV == 64 && GR == 3 && GCONV == 4 && N == 3072);

// Each float4 has one writer. This runs only after every recurrence block
// has finished reading the old convolution history on the same stream.
__device__ __forceinline__ void gdps_commit(float* dst, const float* src) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < GCH_C * 3 / 4;
         i += gridDim.x * blockDim.x)
        reinterpret_cast<float4*>(dst)[i] = __ldg(reinterpret_cast<const float4*>(src) + i);
}


template <int T>
__global__ void __launch_bounds__(256) k_gdps_step(float* __restrict__ S, const float* __restrict__ gy, const float* __restrict__ w, const float* __restrict__ cst,
                                                  float* __restrict__ cnew, const float* __restrict__ dtb, const float* __restrict__ A, float* __restrict__ go, float* __restrict__ csave,
                                                  float* __restrict__ ssave) {
    __shared__ float4 kq[T][GR + 1][GK / 4];
    __shared__ float vv[T][GR][GV / 4], gb[T][GR + 1];
    const int h = blockIdx.x, b = blockIdx.y, th = threadIdx.x, lane = th & 31, wp = th >> 5, jb = (th - 192) >> 2, part = th & 3;
    const size_t at = ((size_t) h * GV + b * (GV / 4) + jb) * GK + part * 32;
    float r[32];
    if (wp >= 6) load32_4(r, S + at);
    else if (wp < 4 || th < 128 + GR * GV / 4) {
        const int vi = th - 128, n = wp < 4 ? 4 : 1;   // (a v lane: one channel)
        const int base = wp < 3 ? GQ_C + (wp * GHC + h) * GK + lane : wp == 3 ? h * GK + lane : GQ_C + GKK_C + ((vi >> 4) * GHC + h) * GV + b * (GV / 4) + (vi & 15);
        const bool wr = wp >= 4 || wp == b;
        float v[4][T];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= n) break;
            const int ch = base + 32 * i;
            float s0 = cst[3 * ch], s1 = cst[3 * ch + 1], s2 = cst[3 * ch + 2];
            const float w0 = __ldg(w + 4 * ch), w1 = __ldg(w + 4 * ch + 1), w2 = __ldg(w + 4 * ch + 2), w3 = __ldg(w + 4 * ch + 3);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float xi = __ldg(gy + (size_t) t * GROWS_C + ch);
                float a = s0 * w0;
                a = fmaf(s1, w1, a);
                a = fmaf(s2, w2, a);
                a = fmaf(xi, w3, a);
                s0 = s1, s1 = s2, s2 = xi;
                v[i][t] = silu(a);
                if (csave && wr) {
                    float* const sv = csave + (size_t) t * GCH_C * 3 + 3 * ch;
                    sv[0] = s0, sv[1] = s1, sv[2] = s2;
                }
            }
            if (wr) cnew[3 * ch] = s0, cnew[3 * ch + 1] = s1, cnew[3 * ch + 2] = s2;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (wp < 4) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss = fmaf(v[i][t], v[i][t], ss);
                const float sc = 1.f / fmaxf(sqrtf(warp_sum(ss)), 1e-6f);
#pragma unroll
                for (int i = 0; i < 4; ++i) ((float*) kq[t][wp])[lane + 32 * i] = v[i][t] * sc;
            } else vv[t][vi >> 4][vi & 15] = v[0][t];
        }
    } else if (th - 176 < T * (GR + 1)) {
        const int t = (th - 176) / (GR + 1), s = (th - 176) % (GR + 1);
        const float x = gy[(size_t) t * GROWS_C + GCH_C + GZ_C + s * GHC + h];
        gb[t][s] = s < GR ? sigm(x) : expf(softplus(x + dtb[h]) * A[h]);
    }
    __syncthreads();
    if (wp < 6) return;
#pragma unroll T
    for (int t = 0; t < T; ++t) {
        const float dec = gb[t][GR];
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] *= dec;
#pragma unroll 4
        for (int s = 0; s < GR + 1; ++s) {
            float k[32];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 u = kq[t][s][part * 8 + i];
                k[4 * i] = u.x, k[4 * i + 1] = u.y, k[4 * i + 2] = u.z, k[4 * i + 3] = u.w;
            }
            const float sk = dot32_4(r, k);
            if (s == GR) {
                if (part == 0) go[(size_t) t * GZ_C + h * GV + b * (GV / 4) + jb] = sk * rsqrtf((float) GK);
                break;
            }
            const float d = (vv[t][s][jb] - sk) * gb[t][s];
#pragma unroll
            for (int i = 0; i < 32; ++i) r[i] = fmaf(k[i], d, r[i]);
        }
        if (ssave) store32_4(ssave + (size_t) t * GHC * GV * GK + at, r);
    }
    store32_4(S + at, r);
}

__global__ void __launch_bounds__(512) k_gdps_r2(const float* o,const float* z,
        const float* nw,float eps,const uint16_t* W,float* out, unsigned long long* inbox, const unsigned* seq, int slots, int stride, float* cst, const float* cnew) {
    gdps_commit(cst, cnew);
    static_assert(GHC==12 && GV==64 && GZ_C==768 && N%16==0);
    __shared__ float4 tile[GZ_C/4];
    float* y=reinterpret_cast<float*>(tile);
    const int lane=threadIdx.x&31,h=threadIdx.x>>5,r=blockIdx.x*16+h;
    const uint4* w=reinterpret_cast<const uint4*>(W)+r*96+lane;
    uint4 pack[3];
#pragma unroll
    for(int j=0;j<3;j++) pack[j]=__ldg(w+32*j);
    if(h<GHC){
    const int i0 = h * GV + lane, i1 = i0 + 32;
    const float a = o[i0] * silu(z[i0]), b = o[i1] * silu(z[i1]);
    const float sc = rsqrtf(warp_sum(fmaf(b, b, a * a)) / GV + eps);
    y[i0] = a * sc * nw[i0];
    y[i1] = b * sc * nw[i1];
    }
    __syncthreads();
    float t=0.f;
#pragma unroll
    for(int j=0;j<3;j++){
        const int c=lane+j*32;
        const float4 xa=tile[2*c],xb=tile[2*c+1];
        const uint4 q=pack[j];
            t = fmaf(__uint_as_float(q.x << 16), xa.x, t);
            t = fmaf(__uint_as_float(q.x & 0xffff0000u), xa.y, t);
            t = fmaf(__uint_as_float(q.y << 16), xa.z, t);
            t = fmaf(__uint_as_float(q.y & 0xffff0000u), xa.w, t);
            t = fmaf(__uint_as_float(q.z << 16), xb.x, t);
            t = fmaf(__uint_as_float(q.z & 0xffff0000u), xb.y, t);
            t = fmaf(__uint_as_float(q.w << 16), xb.z, t);
            t = fmaf(__uint_as_float(q.w & 0xffff0000u), xb.w, t);

    }
    t=warp_sum(t);
    __shared__ float ready[16];
    if(!lane) ready[h]=t;
    __syncthreads();
    if(threadIdx.x<16){
        const unsigned epoch=*seq;
        const int row=blockIdx.x*16+threadIdx.x;
        const float value=ready[threadIdx.x];
        out[row]=value;
        inbox[(size_t)(epoch%slots)*stride+row]=((unsigned long long)(epoch+1)<<32)|__float_as_uint(value);
    }
}
__global__ void k_gdps_out_T(const float* __restrict__ go, const float* __restrict__ gy, const float* __restrict__ nw, float* __restrict__ gn, float eps, float* cst, const float* cnew) {
    gdps_commit(cst, cnew);
    const int tok = blockIdx.x, lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    if (h >= GHC) return;
    const float* o = go + (size_t) tok * GZ_C;
    const float* z = gy + (size_t) tok * GROWS_C + GCH_C;
    const int i0 = h * GV + lane, i1 = i0 + 32;
    const float a = o[i0] * silu(z[i0]), b = o[i1] * silu(z[i1]);
    const float sc = rsqrtf(warp_sum(fmaf(b, b, a * a)) / GV + eps);
    gn[(size_t) tok * GZ_C + i0] = a * sc * nw[i0];
    gn[(size_t) tok * GZ_C + i1] = b * sc * nw[i1];
}
template <int T, int RPW>
__global__ void __launch_bounds__(256) k_gdps_q8(
    const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int nrows,
    const float* __restrict__ go, const float* __restrict__ gy, const float* __restrict__ nw, float eps,
    float* __restrict__ y, int ldy, float* cst, const float* cnew) {
    constexpr int ncols = GZ_C, nc16 = ncols / 16, nb = ncols / 32;
    __shared__ float4 xs4[T * 4 * nc16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int r0 = (blockIdx.x * warps + warp) * RPW;
    gdps_commit(cst, cnew);
    for (int q = warp; q < T * GHC; q += warps) {
        const int t = q / GHC, i0 = (q % GHC) * GV + lane, i1 = i0 + 32;
        const float* o = go + (size_t) t * GZ_C;
        const float* z = gy + (size_t) t * GROWS_C + GCH_C;
        const float a = o[i0] * silu(z[i0]), b = o[i1] * silu(z[i1]);
        const float sc = rsqrtf(warp_sum(fmaf(b, b, a * a)) / GV + eps);
        ((float*) &xs4[(t * 4 + ((i0 >> 2) & 3)) * nc16 + (i0 >> 4)])[i0 & 3] = a * sc * nw[i0];
        ((float*) &xs4[(t * 4 + ((i1 >> 2) & 3)) * nc16 + (i1 >> 4)])[i1 & 3] = b * sc * nw[i1];
    }
    __syncthreads();
    if (r0 >= nrows) return;
    const uint4* w = (const uint4*) (Q + (size_t) r0 * ncols);
    const uint16_t* sc = S + (size_t) r0 * nb;
    float s[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) s[r][t] = 0.f;
    for (int c = lane; c < nc16; c += 32) {
        uint4 q[RPW];
        float e[RPW], f[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const bool in = r0 + r < nrows;
            q[r] = in ? __ldg(w + (size_t) r * nc16 + c) : make_uint4(0u, 0u, 0u, 0u);
            const float d = in ? h16f(sc + (size_t) r * nb + (c >> 1)) : 0.f;
            e[r] = d * 0.00390625f, f[r] = d * -32896.f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 xx[T];
#pragma unroll
            for (int t = 0; t < T; ++t) xx[t] = xs4[(t * 4 + i) * nc16 + c];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t a = (i == 0 ? q[r].x : i == 1 ? q[r].y : i == 2 ? q[r].z : q[r].w) ^ 0x80808080u;
                const float w0 = q8w(a, 0, e[r], f[r]), w1 = q8w(a, 1, e[r], f[r]), w2 = q8w(a, 2, e[r], f[r]), w3 = q8w(a, 3, e[r], f[r]);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    s[r][t] = fmaf(w0, xx[t].x, s[r][t]);
                    s[r][t] = fmaf(w1, xx[t].y, s[r][t]);
                    s[r][t] = fmaf(w2, xx[t].z, s[r][t]);
                    s[r][t] = fmaf(w3, xx[t].w, s[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = warp_sum(s[r][t]);
            if (lane == 0 && r0 + r < nrows) {
                float* o = y + (size_t) t * ldy + r0 + r;
                *o = v;
            }
        }
}
}  // namespace m5n
