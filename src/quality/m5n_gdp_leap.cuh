#pragma once
// Included inside namespace m5n, after iq_long.cuh and iq.cuh.
static_assert(GK == 128 && GV == 64 && GR == 3 && GCONV == 4 && N % 256 == 0,
              "GDP leap is specialized for Golden's GDP layout");

// A warp owns a projection row. Its leader starts loading the next stage's
// weights and history before the dot, then updates that channel exactly once.
struct GdpLeapConv {
    float4 w;
    float s0, s1, s2;

    __device__ __forceinline__ void load(int ch, const float* wc, const float* state) {
        w = __ldg(reinterpret_cast<const float4*>(wc) + ch);
        const float* s = state + 3 * ch;
        s0 = s[0]; s1 = s[1]; s2 = s[2];
    }

    __device__ __forceinline__ float apply(int ch, float x, float* state) const {
        float a = s0 * w.x;
        a = fmaf(s1, w.y, a);
        a = fmaf(s2, w.z, a);
        a = fmaf(x, w.w, a);
        float* s = state + 3 * ch;
        s[0] = s1; s[1] = s2; s[2] = x;
        return silu(a);
    }
};

template <int RPW>
__global__ void __launch_bounds__(256) k_gdp_leap_bf16(
    const uint16_t* __restrict__ W, int nrows, const float* __restrict__ x,
    float* __restrict__ gy, int ch0, const float* __restrict__ cw,
    float* __restrict__ cst, float* __restrict__ raw) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (r0 >= nrows) return;
    constexpr int ncols = N;
    GdpLeapConv conv[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
        if (lane == 0 && r0 + r < nrows && ch0 + r0 + r < GCH_C)
            conv[r].load(ch0 + r0 + r, cw, cst);
    const int nc8 = ncols >> 3;
    const uint4* w = (const uint4*) (W + (size_t) r0 * ncols);
    const float4* x4 = (const float4*) x;
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = 0.f;
#pragma unroll 4
    for (int c = lane; c < nc8; c += 32) {
        const float4 xa = __ldg(x4 + 2 * c), xb = __ldg(x4 + 2 * c + 1);
        uint4 q[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r] = r0 + r < nrows ? __ldg(w + (size_t) r * nc8 + c) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            float t = s[r];
            t = fmaf(__uint_as_float(q[r].x << 16), xa.x, t);
            t = fmaf(__uint_as_float(q[r].x & 0xffff0000u), xa.y, t);
            t = fmaf(__uint_as_float(q[r].y << 16), xa.z, t);
            t = fmaf(__uint_as_float(q[r].y & 0xffff0000u), xa.w, t);
            t = fmaf(__uint_as_float(q[r].z << 16), xb.x, t);
            t = fmaf(__uint_as_float(q[r].z & 0xffff0000u), xb.y, t);
            t = fmaf(__uint_as_float(q[r].w << 16), xb.z, t);
            t = fmaf(__uint_as_float(q[r].w & 0xffff0000u), xb.w, t);
            s[r] = t;
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = warp_sum(s[r]);
        if (lane == 0 && r0 + r < nrows) {
            const int ch = ch0 + r0 + r;
            if (ch < GCH_C)
                raw[ch] = conv[r].apply(ch, v, cst);
            else
                gy[ch] = v;
        }
    }
}

#ifndef IQ_Q4_FAST
__global__ void k_gdp_leap_q4(
    const uint8_t* w, const float* x, const float* __restrict__ cw,
    float* __restrict__ cst, float* __restrict__ raw) {
    const int row=blockIdx.x*8+(threadIdx.x>>5),lane=threadIdx.x&31;
    const int ch = GQ_C + row;
    GdpLeapConv conv;
    if (lane == 0) conv.load(ch, cw, cst);
    const auto* base=w+size_t(row)*(N/256)*144;
    float sum=0;
#pragma unroll 2
    for(int b=0;b<N/256;b++){
        const int offset=b*256+8*lane;
        const float4 v=__ldg(reinterpret_cast<const float4*>(x+offset));
        const float4 z=__ldg(reinterpret_cast<const float4*>(x+offset+4));
        const float a[]={v.x,v.y,v.z,v.w,z.x,z.y,z.z,z.w};
#pragma unroll
        for(int j=0;j<8;j++) sum=fmaf(long_k_weight(base+b*144,8*lane+j),a[j],sum);
    }
    sum=warp_sum(sum);
    if (lane == 0) raw[ch] = conv.apply(ch, sum, cst);
}
#else
__global__ void k_gdp_leap_q4(
    const uint8_t* w, const float* x, const float* __restrict__ cw,
    float* __restrict__ cst, float* __restrict__ raw) {
    const int row=blockIdx.x*8+(threadIdx.x>>5),lane=threadIdx.x&31;
    const int ch = GQ_C + row;
    GdpLeapConv conv;
    if (lane == 0) conv.load(ch, cw, cst);
    const int g=lane>>2,qoff=16+32*(g>>1)+8*(lane&3),nsh=(g&1)*4;
    const auto* base=w+size_t(row)*(N/256)*144;
    float sum=0;
#pragma unroll 2
    for(int b=0;b<N/256;b++){
        const int offset=b*256+8*lane;
        const float4 v=__ldg(reinterpret_cast<const float4*>(x+offset));
        const float4 z=__ldg(reinterpret_cast<const float4*>(x+offset+4));
        const float a[]={v.x,v.y,v.z,v.w,z.x,z.y,z.z,z.w};
        const LongKBlock k=long_k_block(base+b*144,g,qoff,nsh);
#pragma unroll
        for(int j=0;j<8;j++) sum=fmaf(k.weight(j),a[j],sum);
    }
    sum=warp_sum(sum);
    if (lane == 0) raw[ch] = conv.apply(ch, sum, cst);
}
#endif

__global__ void k_gdp_leap_q5(
    const uint8_t* w, int cols, const float* x, const float* __restrict__ cw,
    float* __restrict__ cst, float* __restrict__ raw) {
    int r=blockIdx.x*8+(threadIdx.x>>5),l=threadIdx.x&31;
    const int ch = GQ_C + r;
    GdpLeapConv conv;
    if (l == 0) conv.load(ch, cw, cst);
    const auto* p=w+size_t(r)*(cols/256)*176;
    float sum=0;
    for(int j=0;j<cols/256;j++){
#ifdef IQ_Q5_PACKED
        // Every lane uses the same scale bytes; decode the three words once per block.
        const auto* b=p+176*j;
        const uint4 v=__ldg(reinterpret_cast<const uint4*>(b));
        const float d=__half2float(__ushort_as_half(v.x&65535));
        const float m=__half2float(__ushort_as_half(v.x>>16));
        const unsigned hi=b[16+l];
        const unsigned sl=v.y&0x3f3f3f3f, ml=v.z&0x3f3f3f3f;
        const unsigned sh=(v.w&0x0f0f0f0f)|((v.y>>2)&0x30303030);
        const unsigned mh=((v.w>>4)&0x0f0f0f0f)|((v.z>>2)&0x30303030);
#pragma unroll
        for(int g=0;g<8;g++){
            const int shift=(g&3)*8;
            const int sc=((g<4?sl:sh)>>shift)&63;
            const int mn=((g<4?ml:mh)>>shift)&63;
            const int q=((b[48+32*(g/2)+l]>>(4*(g&1)))&15)|(((hi>>g)&1)<<4);
            sum=fmaf(d*float(sc*q)-m*float(mn),x[256*j+32*g+l],sum);
        }
#else
#pragma unroll
        for(int g=0;g<8;g++)sum=fmaf(q5val(p+176*j,g,l),x[256*j+32*g+l],sum);
#endif
    }
    sum=warp_sum(sum);
    if (l == 0) raw[ch] = conv.apply(ch, sum, cst);
}

__device__ __forceinline__ void gdp_leap_load32(float (&r)[32], const float* p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = reinterpret_cast<const float4*>(p)[i];
        r[4 * i] = v.x; r[4 * i + 1] = v.y; r[4 * i + 2] = v.z; r[4 * i + 3] = v.w;
    }
}

__global__ void __launch_bounds__(64) k_gdp_leap_core4(
    float* __restrict__ S, const float* __restrict__ raw, const float* __restrict__ ba,
    const float* __restrict__ dtb, const float* __restrict__ A, float* __restrict__ o) {
    const int h = blockIdx.x, t = threadIdx.x, j = blockIdx.y * 16 + (t >> 2), part = t & 3;
    float* const Sh = S + ((size_t) h * GV + j) * GK + part * 32;
    float r[32];
    load32_4(r, Sh);
    // Every row tile of a head normalizes that head's three K rows and Q.
    // The four tiles have disjoint recurrence state and never synchronize with each other.
    __shared__ __align__(16) float kq[GR + 1][GK];
    const int lane = t & 31;
#pragma unroll
    for (int pair = 0; pair < (GR + 1) / 2; ++pair) {
        const int row = 2 * pair + (t >> 5);
        const int base = row == GR ? h * GK : GQ_C + (row * GHC + h) * GK;
        float v[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = raw[base + lane + 32 * i];
            ss = fmaf(v[i], v[i], ss);
        }
        const float sc = 1.f / fmaxf(sqrtf(warp_sum(ss)), 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) kq[row][lane + 32 * i] = v[i] * sc;
    }
    __syncthreads();

    const float g = softplus(ba[GR * GHC + h] + dtb[h]) * A[h];
    const float dec = expf(g);
#pragma unroll
    for (int i = 0; i < 32; ++i) r[i] *= dec;
#pragma unroll
    for (int s = 0; s < GR; ++s) {
        const float beta = sigm(ba[s * GHC + h]);
        float k[32];
        gdp_leap_load32(k, kq[s] + part * 32);
        const float sk = dot32_4(r, k);
        const float d = (raw[GQ_C + GKK_C + (s * GHC + h) * GV + j] - sk) * beta;
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] = fmaf(k[i], d, r[i]);
    }
    float q[32];
    gdp_leap_load32(q, kq[GR] + part * 32);
    const float v = dot32_4(r, q) * rsqrtf((float) GK);
    store32_4(Sh, r);
    if (part == 0) o[h * GV + j] = v;
}
