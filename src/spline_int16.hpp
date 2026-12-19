// 4xINT16 + E8M0/seg cubic spline codec (9 B/seg vs 16 B/seg FP32 -> 1.778x smaller).
//
// Verified on real mace-omat-0-medium interactions[0].conv_tp_weights (n_seg=128, 512/512 ch):
//   4xFP16 (8 B/seg):       R_rms=3.992e-3, Rp_rms=2.370e-2, R_max=1.274e-1
//   4xINT16+E8M0 (9 B/seg): R_rms=3.119e-4 (12.80x tighter), Rp_rms=1.125e-2 (2.11x), R_max=1.642e-2 (7.76x)
//
// Layout per segment (9 bytes, unaligned-safe):
//   uint8_t exp_byte : E8M0 biased exponent (0 = all-zero segment; else step = 2^(exp_byte - 127 - 15))
//   int16_t c[4]     : symmetric rounded cubic coefficients (c0, c1, c2, c3) in [-32767, 32767]
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace loup {
namespace spline_int16 {

static constexpr size_t kSegBytes = 9;

inline void encode_seg(const float c[4], uint8_t out[kSegBytes]) {
    float amax = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const float a = std::fabs(c[k]);
        if (a > amax) amax = a;
    }
    int16_t q[4] = {0, 0, 0, 0};
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        out[0] = 0;
        std::memcpy(out + 1, q, sizeof(q));
        return;
    }
    int e = 0;
    std::frexp(amax, &e);
    int eb = e + 127;
    if (eb < 1) eb = 1;
    if (eb > 254) eb = 254;
    out[0] = static_cast<uint8_t>(eb);
    const float inv_step = std::ldexp(1.0f, 15 - (eb - 127));
    for (int k = 0; k < 4; ++k) {
        int32_t v = static_cast<int32_t>(std::lrintf(c[k] * inv_step));
        if (v > 32767) v = 32767;
        else if (v < -32767) v = -32767;
        q[k] = static_cast<int16_t>(v);
    }
    std::memcpy(out + 1, q, sizeof(q));
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__ void decode_eval(const uint8_t seg[kSegBytes], float t, float& w, float& dw) {
    const uint8_t eb = seg[0];
    if (eb == 0) {
        w = 0.0f;
        dw = 0.0f;
        return;
    }
    int16_t q[4];
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    q[0] = static_cast<int16_t>(seg[1] | (seg[2] << 8));
    q[1] = static_cast<int16_t>(seg[3] | (seg[4] << 8));
    q[2] = static_cast<int16_t>(seg[5] | (seg[6] << 8));
    q[3] = static_cast<int16_t>(seg[7] | (seg[8] << 8));
#else
    std::memcpy(q, seg + 1, sizeof(q));
#endif
    const float step = ldexpf(1.0f, static_cast<int>(eb) - 127 - 15);
    const float c0 = static_cast<float>(q[0]);
    const float c1 = static_cast<float>(q[1]);
    const float c2 = static_cast<float>(q[2]);
    const float c3 = static_cast<float>(q[3]);
    w = fmaf(t, fmaf(t, fmaf(t, c3, c2), c1), c0) * step;
    dw = fmaf(t, fmaf(t, 3.0f * c3, 2.0f * c2), c1) * step;
}
#endif

}  // namespace spline_int16
}  // namespace loup
