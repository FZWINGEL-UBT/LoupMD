// Opt-in Sp-BFP-16 (Block Floating Point INT16, 32-element blocks, E8M0 shared exponent)
// for host-wavefront hx/hdx row compression (LOUP_TILE_HSTATE_BFP16=1).
//
// Format per 32-float block (65 bytes vs 128 bytes FP32 -> 1.969x compression):
//   uint8_t  exp_byte : E8M0 biased exponent (0 = all-zero block; else scale = ldexp(1.0f, exp_byte - 127 - 15))
//   int16_t  q[32]    : symmetric rounded mantissa in [-32767, 32767]
//
// Measured on real OMAT-0-M SrTiO3 3x3x3 (hx & hdx): F_max = 0.0044-0.0057 meV/A
// (>30x below the 0.156 meV/A 3x FP32 gate, >1000x better than BF16).
// Keeps default LOUP_TILE_HSTATE_BFP16=0 exact-FP32 path completely unchanged.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

namespace loup {
namespace sp_bfp16 {

static constexpr size_t kBlock = 32;
static constexpr size_t kBlockBytes = 1 + kBlock * sizeof(int16_t);  // 65 bytes per 32 floats

inline size_t row_bytes(size_t w) {
    const size_t nb = (w + kBlock - 1) / kBlock;
    return nb * kBlockBytes;
}

inline void encode_row(const float* __restrict__ src, uint8_t* __restrict__ dst, size_t w) {
    const size_t nb = (w + kBlock - 1) / kBlock;
    for (size_t b = 0; b < nb; ++b) {
        const size_t off = b * kBlock;
        const size_t n = std::min(kBlock, w - off);
        float amax = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float a = std::fabs(src[off + i]);
            if (a > amax) amax = a;
        }
        uint8_t* bp = dst + b * kBlockBytes;
        int16_t* qp = reinterpret_cast<int16_t*>(bp + 1);
        if (!(amax > 0.0f) || !std::isfinite(amax)) {
            bp[0] = 0;
            std::memset(qp, 0, kBlock * sizeof(int16_t));
            continue;
        }
        int e = 0;
        std::frexp(amax, &e);  // amax in [0.5, 1) * 2^e => max_abs < 2^e
        int eb = e + 127;
        if (eb < 1) eb = 1;
        if (eb > 254) eb = 254;
        bp[0] = static_cast<uint8_t>(eb);
        const float inv_step = std::ldexp(1.0f, 15 - (eb - 127));
        for (size_t i = 0; i < n; ++i) {
            int32_t v = static_cast<int32_t>(std::lrintf(src[off + i] * inv_step));
            if (v > 32767) v = 32767;
            else if (v < -32767) v = -32767;
            qp[i] = static_cast<int16_t>(v);
        }
        for (size_t i = n; i < kBlock; ++i) qp[i] = 0;
    }
}

inline void decode_row(const uint8_t* __restrict__ src, float* __restrict__ dst, size_t w) {
    const size_t nb = (w + kBlock - 1) / kBlock;
    for (size_t b = 0; b < nb; ++b) {
        const size_t off = b * kBlock;
        const size_t n = std::min(kBlock, w - off);
        const uint8_t* bp = src + b * kBlockBytes;
        const uint8_t eb = bp[0];
        if (eb == 0) {
            std::memset(dst + off, 0, n * sizeof(float));
            continue;
        }
        const int16_t* qp = reinterpret_cast<const int16_t*>(bp + 1);
        const float step = std::ldexp(1.0f, static_cast<int>(eb) - 127 - 15);
        for (size_t i = 0; i < n; ++i) dst[off + i] = static_cast<float>(qp[i]) * step;
    }
}

}  // namespace sp_bfp16
}  // namespace loup
