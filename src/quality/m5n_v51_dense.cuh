#pragma once

#include "gguf_min.hpp"

#include <cuda_fp16.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace m5n::v51 {
constexpr size_t min_weights = 1u << 20;

struct Stats {
    bool enabled = false;
    size_t matrices = 0, bf16_weights = 0, native_weights = 0, readback_bytes = 0;
    double max_error = 0;
};

inline bool requested(const char* env) {
    return env && std::strcmp(env, "1") == 0;
}

// On-disk sources which v5all already widens to a BF16 Mat16. This allowlist
// does not authorize converting a packed Mat16; its caller passes !keep_q8.
inline bool bf16_stage(unsigned type) {
    return type == q4e::G_BF16 || type == q4e::G_Q4_K || type == q4e::G_Q5_K ||
           type == q4e::G_Q6_K || type == q4e::G_IQ4_XS;
}

template<class Parts>
bool eligible(const Parts& parts, int64_t rows, int64_t cols) {
    if (parts.empty() || rows <= 0 || rows > INT_MAX || cols <= 0 || cols > INT_MAX ||
        cols % 32 || size_t(rows) * cols < min_weights)
        return false;
    bool bf16 = false;
    for (const auto& p : parts) {
        const auto& t = *p.t;
        if (!bf16_stage(t.type) && t.type != q4e::G_Q8_0)
            return false;
        const int row_multiple = t.type == q4e::G_BF16 ? 1 : t.type == q4e::G_Q8_0 ? 32 : 256;
        if (t.ne[2] != 1 || t.ne[3] != 1 || !t.data ||
            p.nc != cols || p.nr <= 0 || p.nr > t.ne[1] || p.r0 < 0 || p.r0 > t.ne[1] - p.nr ||
            p.nc > t.ne[0] || p.c0 < 0 || p.c0 > t.ne[0] - p.nc || p.c0 % 32 ||
            t.ne[0] % row_multiple)
            return false;
        bf16 |= bf16_stage(t.type);
    }
    return bf16;
}

inline float bf16_at(const uint8_t* src) {
    uint16_t bf;
    std::memcpy(&bf, src, sizeof(bf));
    const uint32_t bits = uint32_t(bf) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Standard Q8_0 block layout split into the engine's q and s planes.
// The FP16 prefill path must also be able to represent the reconstructed weights.
inline double pack_block(const uint8_t* src, int8_t* q, uint16_t& scale, const std::string& name) {
    float values[32];
    float peak = 0.f;
    for (int j = 0; j < 32; ++j) {
        values[j] = bf16_at(src + 2 * j);
        const float mag = std::fabs(values[j]);
        if (!(mag <= 65504.f))
            throw std::runtime_error(name + ": V51Q8 BF16 value outside finite FP16 range");
        peak = std::max(peak, mag);
    }

    const double ideal = double(peak) / 127.;
    const __half stored = __float2half_rn(float(ideal));
    scale = __half_as_ushort(stored);
    const double decoded = __half2float(stored);
    if (!scale) {
        // A zero scale represents the entire block as zero, including underflow.
        std::memset(q, 0, 32);
        return peak;
    }
    const double bound = 0.5 * ideal + 127. * std::abs(decoded - ideal) + ideal * 1e-5;
    double max_error = 0.;
    for (int j = 0; j < 32; ++j) {
        const float rounded = std::round((values[j] * 127.f) / peak);
        q[j] = static_cast<int8_t>(rounded);
        const double value = decoded * q[j];
        const double error = std::abs(double(values[j]) - value);
        if (!(error <= bound && std::abs(value) <= 65504.))
            throw std::runtime_error(name + ": V51Q8 weight reconstruction check failed");
        max_error = std::max(max_error, error);
    }
    return max_error;
}

template<class Parts, class Widen>
void pack(const Parts& parts, size_t cols, int8_t* q, uint16_t* scales, Stats& stats, Widen widen) {
    for (const auto& p : parts) {
        const auto& t = *p.t;
        const size_t n = size_t(p.nr) * cols;
        if (t.type == q4e::G_Q8_0) {
            const size_t row_bytes = t.row_bytes();
            const size_t slice = (p.c0 / 32) * 34;
            for (int64_t r = 0; r < p.nr; ++r) {
                const uint8_t* src = t.data + size_t(p.r0 + r) * row_bytes + slice;
                for (size_t col = 0; col < cols; col += 32, src += 34, q += 32, ++scales) {
                    std::memcpy(scales, src, 2);
                    std::memcpy(q, src + 2, 32);
                }
            }
            stats.native_weights += n;
        } else {
            const auto bf16 = widen(t, p.r0, p.nr, p.c0, p.nc);
            for (size_t off = 0; off < n; off += 32, q += 32, ++scales) {
                const auto* src = reinterpret_cast<const uint8_t*>(bf16.data() + off);
                stats.max_error = std::max(stats.max_error, pack_block(src, q, *scales, t.name));
            }
            stats.bf16_weights += n;
        }
    }
}
}  // namespace m5n::v51
