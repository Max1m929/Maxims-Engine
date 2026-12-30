// Included inside namespace m5n after ord_key and router2_body.
static_assert(NE == 512 && TK == 10, "Top16 router requires 16 warps and 10 picks");

__device__ __forceinline__ unsigned long long router_top16_exchange(
    unsigned long long key, int stride, bool keep_larger) {
    const auto peer = __shfl_xor_sync(0xffffffffu, key, stride);
    return (keep_larger ? key < peer : key > peer) ? peer : key;
}

// All NE threads participate. The return value is uniform across the block.
__device__ __forceinline__ bool router_top16(float score, int* pick) {
    __shared__ unsigned long long leaders[NE / 32][16];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned bits = __float_as_uint(score);
    // Legacy float comparisons are not a total order on NaNs. A real -inf
    // also collides with the legacy marker for a pick already removed.
    const bool legacy = (bits & 0x7fffffffu) > 0x7f800000u || bits == 0xff800000u;
    const float ordered = (bits & 0x7fffffffu) == 0 ? 0.f : score;
    unsigned long long key = ((unsigned long long)ord_key(ordered) << 32) | ~uint32_t(t);

    // Descending bitonic sort within each warp. Only ranks 0..15 can survive.
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int stride = size >> 1; stride; stride >>= 1)
            key = router_top16_exchange(key, stride, ((lane & size) == 0) == ((lane & stride) == 0));
    }
    if (lane < 16) leaders[warp][lane] = key;
    if (__syncthreads_or(legacy)) return false;

    // Pair two descending lists, reversing the right list to make a bitonic
    // sequence. After the stride-16 compare, the left half contains the top 16.
    // Each warp writes only its own pair's left list; the next level waits.
#pragma unroll
    for (int gap = 1; gap <= 8; gap <<= 1) {
        if (warp < NE / (64 * gap)) {
            const int left = 2 * gap * warp;
            key = lane < 16 ? leaders[left][lane] : leaders[left + gap][31 - lane];
            key = router_top16_exchange(key, 16, lane < 16);
#pragma unroll
            for (int stride = 8; stride; stride >>= 1)
                key = router_top16_exchange(key, stride, (lane & stride) == 0);
            if (gap == 8) {
                if (lane < TK) pick[lane] = int(~uint32_t(key));
            } else if (lane < 16) {
                leaders[left][lane] = key;
            }
        }
        __syncthreads();
    }
    return true;
}
