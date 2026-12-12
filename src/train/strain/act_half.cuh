// 16-bit storage helpers (BF16 / FP16) & mma.sync.m16n8k16 Tensor Core primitives for [N, 16, 64] tensors (LST_ACT_HALF=1|2).
// Mode 1: __nv_bfloat16 (identical FP32 exponent range -> zero overflow/underflow risk).
// Mode 2: __half (10-bit mantissa -> 8x finer precision where values fit in [6e-8, 65504]).
// All accumulations, weights, [N, 64] features, forces, loss, gradients, and optimizer stay 100% FP32.
#pragma once
#include "gpu_compat.cuh"
#if !defined(LOUP_HIP)
#include <cuda_fp8.h>
#endif
#include <cstdint>
#include <type_traits>

// HIP-safe launch bounds: drop NVIDIA-tuned minBlocksPerSM on AMD so LLVM AMDGPU
// does not aggressively spill VGPRs chasing SM-specific occupancy targets, while keeping
// exact workgroup size (n) and 100% unchanged __launch_bounds__(n, m) on CUDA.
#ifndef LST_LB
#if defined(LOUP_HIP)
#define LST_LB(n, ...) __launch_bounds__(n)
#else
#define LST_LB(n, ...) __launch_bounds__(n, __VA_ARGS__)
#endif
#endif

namespace lst {
namespace ah {

template <typename H>
__device__ __forceinline__ float to_f(H x) {
    if constexpr (std::is_same<H, float>::value) return x;
    else if constexpr (std::is_same<H, __nv_bfloat16>::value) return __bfloat162float(x);
    else if constexpr (std::is_same<H, __half>::value) return __half2float(x);
    else return static_cast<float>(x);
}

template <typename T, typename H>
__device__ __forceinline__ T ld_a16(const H* __restrict__ p, long idx) {
    if constexpr (std::is_same<H, T>::value) return p[idx];
    else return static_cast<T>(to_f(p[idx]));
}

template <typename H, typename T>
__device__ __forceinline__ void st_a16(H* __restrict__ p, long idx, T v) {
    if constexpr (std::is_same<H, T>::value) p[idx] = v;
    else if constexpr (std::is_same<H, __nv_bfloat16>::value) p[idx] = __float2bfloat16_rn(static_cast<float>(v));
    else if constexpr (std::is_same<H, __half>::value) p[idx] = __float2half_rn(static_cast<float>(v));
    else p[idx] = static_cast<H>(v);
}

template <typename H>
__device__ __forceinline__ H from_f(float v) {
    if constexpr (std::is_same<H, __nv_bfloat16>::value) return __float2bfloat16_rn(v);
    else if constexpr (std::is_same<H, __half>::value) return __float2half_rn(v);
    else return static_cast<H>(v);
}

template <typename H>
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    if constexpr (std::is_same<H, __nv_bfloat16>::value) {
#if defined(LOUP_HIP)
        const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(lo, hi));
#else
        const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
#endif
        return *reinterpret_cast<const uint32_t*>(&v);
    } else {
        const __half2 v = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&v);
    }
}

template <typename H>
__device__ __forceinline__ float2 unpack2(uint32_t u) {
    if constexpr (std::is_same<H, __nv_bfloat16>::value) {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    } else {
        return __half22float2(*reinterpret_cast<const __half2*>(&u));
    }
}

// Wave 26: Per-(node, m) 8-bit quantization helpers for backward-only GA_buf (k_slot_xd_opt_v3).
// FP8 E4M3 uses 1-cycle native hardware cvt on sm_89/sm_120; INT8 uses symmetric [-127, 127].
#if defined(LOUP_HIP)
// Portable OCP FP8 E4M3FN (satfinite, RNE) conversion for AMD HIP across gfx90a/gfx942/gfx1100.
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_sat(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t ax = u & 0x7fffffffu;
    if (ax > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);   // NaN
    if (ax >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);  // >= 448.0 -> saturate
    if (ax < 0x3b000000u) {
        if (ax <= 0x3a800000u) return sign;
        return static_cast<uint8_t>(sign | 0x01u);
    }
    const int exp32 = static_cast<int>(ax >> 23);
    if (exp32 < 121) {
        const uint32_t mant = (ax & 0x007fffffu) | 0x00800000u;
        const int shift = 141 - exp32;
        const uint32_t q = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        const uint32_t round_up = (rem > half) || (rem == half && (q & 1u));
        return static_cast<uint8_t>(sign | (q + round_up));
    }
    const uint32_t e4 = static_cast<uint32_t>(exp32 - 120);
    const uint32_t m23 = ax & 0x007fffffu;
    const uint32_t m3 = m23 >> 20;
    const uint32_t rem = m23 & 0x000fffffu;
    const uint32_t round_up = (rem > 0x00080000u) || (rem == 0x00080000u && (m3 & 1u));
    uint32_t res = ((e4 << 3) | m3) + round_up;
    if (res >= 0x7fu) res = 0x7eu;
    return static_cast<uint8_t>(sign | res);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t mag = b & 0x7fu;
    if (mag == 0x7fu) return __uint_as_float(sign | 0x7fc00000u);
    const uint32_t e4 = mag >> 3;
    const uint32_t m3 = mag & 0x7u;
    if (e4 == 0u) {
        const float v = static_cast<float>(m3) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    return __uint_as_float(sign | ((e4 + 120u) << 23) | (m3 << 20));
}

__device__ __forceinline__ uint16_t pack_ga_fp8(float g_scaled, float a_scaled) {
    return static_cast<uint16_t>(f32_to_fp8_e4m3_sat(g_scaled)) |
           (static_cast<uint16_t>(f32_to_fp8_e4m3_sat(a_scaled)) << 8);
}
__device__ __forceinline__ __half2 unpack_ga_fp8_h2(uint16_t u) {
    return __floats2half2_rn(fp8_e4m3_to_f32(static_cast<uint8_t>(u & 0xffu)),
                             fp8_e4m3_to_f32(static_cast<uint8_t>(u >> 8)));
}
__device__ __forceinline__ float2 unpack_ga_fp8(uint16_t u) {
    return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(u & 0xffu)),
                       fp8_e4m3_to_f32(static_cast<uint8_t>(u >> 8)));
}
#else
__device__ __forceinline__ uint16_t pack_ga_fp8(float g_scaled, float a_scaled) {
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(g_scaled, a_scaled), __NV_SATFINITE, __NV_E4M3));
}
__device__ __forceinline__ __half2 unpack_ga_fp8_h2(uint16_t u) {
    return static_cast<__half2>(
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u), __NV_E4M3));
}
__device__ __forceinline__ float2 unpack_ga_fp8(uint16_t u) {
    return __half22float2(unpack_ga_fp8_h2(u));
}
#endif
__device__ __forceinline__ uint16_t pack_ga_i8(float g_scaled, float a_scaled) {
    const int gi = max(-127, min(127, __float2int_rn(g_scaled)));
    const int ai = max(-127, min(127, __float2int_rn(a_scaled)));
    return static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(gi))) |
           (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(ai))) << 8);
}
__device__ __forceinline__ float2 unpack_ga_i8(uint16_t u) {
    const int8_t gi = static_cast<int8_t>(u & 0xffu);
    const int8_t ai = static_cast<int8_t>(u >> 8);
    return make_float2(static_cast<float>(gi), static_cast<float>(ai));
}

template <typename H>
__device__ __forceinline__ uint32_t pack2_raw(H lo, H hi) {
    static_assert(sizeof(H) == 2, "pack2_raw expects 16-bit half/bfloat16");
    if constexpr (std::is_same<H, __nv_bfloat16>::value) {
        const __nv_bfloat162 v = __halves2bfloat162(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&v);
    } else {
        const __half2 v = __halves2half2(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&v);
    }
}

template <typename H>
__device__ __forceinline__ uint32_t ld_h2(const H* __restrict__ p, long pair_idx) {
    return reinterpret_cast<const uint32_t*>(p)[pair_idx];
}

template <typename H>
__device__ __forceinline__ void st_h2(H* __restrict__ p, long pair_idx, uint32_t v) {
    reinterpret_cast<uint32_t*>(p)[pair_idx] = v;
}

#if defined(LOUP_HIP)
// Portable wave64-safe 32-lane sub-group equivalents of NVIDIA mma.sync / ldmatrix / cvt.tf32
// preserving exact fragment layouts and FP32 accumulation on AMD GPUs.
__device__ __forceinline__ const void* shfl_ptr32(const void* p, int srcLane) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = loup_shfl32(static_cast<uint32_t>(u), srcLane);
    const uint32_t hi = loup_shfl32(static_cast<uint32_t>(u >> 32), srcLane);
    return reinterpret_cast<const void*>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
}

template <typename H>
__device__ __forceinline__ void mma_16x8x16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tl = lane & 3;
    const int a_base = g << 2;
    const int b_col0 = (2 * tl) << 2;
    const int b_col1 = (2 * tl + 1) << 2;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const float2 A0 = unpack2<H>(loup_shfl32(a0, a_base | kk));
        const float2 A1 = unpack2<H>(loup_shfl32(a1, a_base | kk));
        const float2 B0 = unpack2<H>(loup_shfl32(b0, b_col0 | kk));
        const float2 B1 = unpack2<H>(loup_shfl32(b0, b_col1 | kk));
        c[0] = fmaf(A0.x, B0.x, fmaf(A0.y, B0.y, c[0]));
        c[1] = fmaf(A0.x, B1.x, fmaf(A0.y, B1.y, c[1]));
        c[2] = fmaf(A1.x, B0.x, fmaf(A1.y, B0.y, c[2]));
        c[3] = fmaf(A1.x, B1.x, fmaf(A1.y, B1.y, c[3]));

        const float2 A2 = unpack2<H>(loup_shfl32(a2, a_base | kk));
        const float2 A3 = unpack2<H>(loup_shfl32(a3, a_base | kk));
        const float2 B2 = unpack2<H>(loup_shfl32(b1, b_col0 | kk));
        const float2 B3 = unpack2<H>(loup_shfl32(b1, b_col1 | kk));
        c[0] = fmaf(A2.x, B2.x, fmaf(A2.y, B2.y, c[0]));
        c[1] = fmaf(A2.x, B3.x, fmaf(A2.y, B3.y, c[1]));
        c[2] = fmaf(A3.x, B2.x, fmaf(A3.y, B2.y, c[2]));
        c[3] = fmaf(A3.x, B3.x, fmaf(A3.y, B3.y, c[3]));
    }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tl = lane & 3;
    r0 = reinterpret_cast<const uint32_t*>(shfl_ptr32(p, g))[tl];
    r1 = reinterpret_cast<const uint32_t*>(shfl_ptr32(p, 8 + g))[tl];
    r2 = reinterpret_cast<const uint32_t*>(shfl_ptr32(p, 16 + g))[tl];
    r3 = reinterpret_cast<const uint32_t*>(shfl_ptr32(p, 24 + g))[tl];
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* p) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tl = lane & 3;
    const int r = 2 * tl;
    auto load_pair = [&](int base) -> uint32_t {
        const uint16_t lo = reinterpret_cast<const uint16_t*>(shfl_ptr32(p, base + r))[g];
        const uint16_t hi = reinterpret_cast<const uint16_t*>(shfl_ptr32(p, base + r + 1))[g];
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    };
    r0 = load_pair(0);
    r1 = load_pair(8);
    r2 = load_pair(16);
    r3 = load_pair(24);
}

__device__ __forceinline__ uint32_t cvt_tf32(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (u & 0x007fffffu) ? ((u & 0xffffe000u) | 0x00400000u) : u;
    }
    return (u + 0x00001000u) & 0xffffe000u;
}

__device__ __forceinline__ void mma_tf32_16x8x8(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tl = lane & 3;
    const int a_base = g << 2;
    const int b_col0 = (2 * tl) << 2;
    const int b_col1 = (2 * tl + 1) << 2;
    const float fa0 = __uint_as_float(a0), fa1 = __uint_as_float(a1);
    const float fa2 = __uint_as_float(a2), fa3 = __uint_as_float(a3);
    const float fb0 = __uint_as_float(b0), fb1 = __uint_as_float(b1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float A0 = loup_shfl32(fa0, a_base | k);
        const float A1 = loup_shfl32(fa1, a_base | k);
        const float B0 = loup_shfl32(fb0, b_col0 | k);
        const float B1 = loup_shfl32(fb0, b_col1 | k);
        c[0] = fmaf(A0, B0, c[0]);
        c[1] = fmaf(A0, B1, c[1]);
        c[2] = fmaf(A1, B0, c[2]);
        c[3] = fmaf(A1, B1, c[3]);

        const float A2 = loup_shfl32(fa2, a_base | k);
        const float A3 = loup_shfl32(fa3, a_base | k);
        const float B2 = loup_shfl32(fb1, b_col0 | k);
        const float B3 = loup_shfl32(fb1, b_col1 | k);
        c[0] = fmaf(A2, B2, c[0]);
        c[1] = fmaf(A2, B3, c[1]);
        c[2] = fmaf(A3, B2, c[2]);
        c[3] = fmaf(A3, B3, c[3]);
    }
}
#else
template <typename H>
__device__ __forceinline__ void mma_16x8x16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    if constexpr (std::is_same<H, __nv_bfloat16>::value) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const uint32_t addr = smem_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* p) {
    const uint32_t addr = smem_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ uint32_t cvt_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32_16x8x8(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

}  // namespace ah
}  // namespace lst
