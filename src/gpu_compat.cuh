#pragma once
// Device-only GPU portability layer for NVIDIA CUDA and AMD ROCm/HIP.
//
// ZERO host/STL dependencies: this header is embedded directly by NVRTC and HIPRTC JIT
// (via Makefile JIT_HDRS) as well as included by ahead-of-time .cu / .cuh translation units.
//
// Wavefront / warp contract (mirrors LoupDFT src/core/gpu_api.hpp):
//   - All kernels operate on logical 32-lane groups (LOUP_WARP_SIZE == 32).
//   - On NVIDIA (CUDA), that is a 32-lane hardware warp.
//   - On AMD CDNA (gfx90a, gfx942; wave64), a 32-lane group is half a wavefront; on AMD RDNA
//     (gfx1100; wave32), it is a full wavefront.
//   - Every shuffle, ballot, predicate, and warp-sync primitive below confines exchanges to
//     the caller's 32-lane sub-group (or smaller power-of-two width), so identical kernel logic
//     is wave32- and wave64-safe.
//   - Under !defined(LOUP_HIP) every primitive expands to the exact original CUDA intrinsic,
//     keeping CUDA PTX/SASS unchanged.

#if defined(LOUP_HIP) || defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__) || defined(__HIPCC_RTC__)
#ifndef LOUP_HIP
#define LOUP_HIP 1
#endif
#endif

// Runtime & half/bf16 headers (skipped inside NVRTC / HIPRTC where device builtins are preloaded).
#if defined(LOUP_HIP)
#if !defined(__HIPCC_RTC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#endif
#else
#if !defined(__CUDACC_RTC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#endif
#endif

// Logical warp / sub-group width used by all LoupMD kernels (never derive 32 from hardware warpSize).
#ifndef LOUP_WARP_SIZE
#define LOUP_WARP_SIZE 32
#endif

// HIP-only __launch_bounds__: HIP-Clang compiles unbounded kernels assuming 1024-thread workgroups,
// capping CDNA at 128 VGPRs/lane and causing register spills. On CUDA this expands to nothing so
// nvcc's register allocation and SASS remain untouched.
#if defined(LOUP_HIP)
#define LOUP_HIP_BOUNDS(n) __launch_bounds__(n)
#define LOUP_HIP_BOUNDS2(n, m) __launch_bounds__(n, m)
#else
#define LOUP_HIP_BOUNDS(n)
#define LOUP_HIP_BOUNDS2(n, m)
#endif

// BFloat16 type and conversion compatibility on HIP (non-RTC; hip_bf16.h defines __hip_bfloat16).
#if defined(LOUP_HIP) && !defined(__HIPCC_RTC__)
using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;

__host__ __device__ __forceinline__ __hip_bfloat16 __float2bfloat16_rn(float f) {
    return __float2bfloat16(f);
}
#endif

// Cache-hint load intrinsics (__ldcs, __ldcg) for arbitrary types on HIP (ROCm headers only
// provide non-template overloads for __half / __half2; non-template overloads remain preferred).
#if defined(LOUP_HIP) && (defined(__HIPCC__) || defined(__HIPCC_RTC__) || defined(__HIP_DEVICE_COMPILE__))
template <typename T>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}
template <typename T>
__device__ __forceinline__ T __ldcg(const T* ptr) {
    return *ptr;
}
#endif

// -----------------------------------------------------------------------------
// Wave64-safe 32-lane warp/sub-group primitives
// -----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)

template <typename T>
__device__ __forceinline__ T loup_shfl_xor32(T v, int laneMask) {
#if defined(LOUP_HIP)
    return __shfl_xor(v, laneMask, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, laneMask);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_xor_w(T v, int laneMask, int width) {
#if defined(LOUP_HIP)
    return __shfl_xor(v, laneMask, width);
#else
    return __shfl_xor_sync(0xffffffffu, v, laneMask, width);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_xor_mask(unsigned mask32, T v, int laneMask, int width = 32) {
#if defined(LOUP_HIP)
    (void)mask32;
    return __shfl_xor(v, laneMask, width);
#else
    return __shfl_xor_sync(mask32, v, laneMask, width);
#endif
}

// 16-lane lower-half butterfly reduction (e.g. gen_product.py `if (c < 16)` where lanes 16..31 are inactive).
template <typename T>
__device__ __forceinline__ T loup_shfl_xor16_low(T v, int laneMask) {
#if defined(LOUP_HIP)
    return __shfl_xor(v, laneMask, 16);
#else
    return __shfl_xor_sync(0x0000ffffu, v, laneMask);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_down32(T v, unsigned delta) {
#if defined(LOUP_HIP)
    return __shfl_down(v, static_cast<int>(delta), 32);
#else
    return __shfl_down_sync(0xffffffffu, v, delta);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_down_w(T v, unsigned delta, int width) {
#if defined(LOUP_HIP)
    return __shfl_down(v, static_cast<int>(delta), width);
#else
    return __shfl_down_sync(0xffffffffu, v, delta, width);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_down_mask(unsigned mask32, T v, unsigned delta, int width = 32) {
#if defined(LOUP_HIP)
    (void)mask32;
    return __shfl_down(v, static_cast<int>(delta), width);
#else
    return __shfl_down_sync(mask32, v, delta, width);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_up32(T v, unsigned delta) {
#if defined(LOUP_HIP)
    return __shfl_up(v, static_cast<int>(delta), 32);
#else
    return __shfl_up_sync(0xffffffffu, v, delta);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_up_w(T v, unsigned delta, int width) {
#if defined(LOUP_HIP)
    return __shfl_up(v, static_cast<int>(delta), width);
#else
    return __shfl_up_sync(0xffffffffu, v, delta, width);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_up_mask(unsigned mask32, T v, unsigned delta, int width = 32) {
#if defined(LOUP_HIP)
    (void)mask32;
    return __shfl_up(v, static_cast<int>(delta), width);
#else
    return __shfl_up_sync(mask32, v, delta, width);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl32(T v, int srcLane) {
#if defined(LOUP_HIP)
    return __shfl(v, srcLane, 32);
#else
    return __shfl_sync(0xffffffffu, v, srcLane);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_w(T v, int srcLane, int width) {
#if defined(LOUP_HIP)
    return __shfl(v, srcLane, width);
#else
    return __shfl_sync(0xffffffffu, v, srcLane, width);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_shfl_mask(unsigned mask32, T v, int srcLane, int width = 32) {
#if defined(LOUP_HIP)
    (void)mask32;
    return __shfl(v, srcLane, width);
#else
    return __shfl_sync(mask32, v, srcLane, width);
#endif
}

__device__ __forceinline__ unsigned loup_ballot32(int pred) {
#if defined(LOUP_HIP)
    // wave64: upper 32 bits belong to lanes 32..63; wave32: upper 32 bits are 0 and __lane_id() < 32
    return static_cast<unsigned>(__ballot(pred) >> (__lane_id() & 32));
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

__device__ __forceinline__ unsigned loup_ballot32_mask(unsigned mask32, int pred) {
#if defined(LOUP_HIP)
    return loup_ballot32(pred) & mask32;
#else
    return __ballot_sync(mask32, pred);
#endif
}

__device__ __forceinline__ bool loup_any32(int pred) {
#if defined(LOUP_HIP)
    return loup_ballot32(pred) != 0u;
#else
    return __any_sync(0xffffffffu, pred) != 0;
#endif
}

__device__ __forceinline__ bool loup_any32_mask(unsigned mask32, int pred) {
#if defined(LOUP_HIP)
    return loup_ballot32_mask(mask32, pred) != 0u;
#else
    return __any_sync(mask32, pred) != 0;
#endif
}

__device__ __forceinline__ bool loup_all32(int pred) {
#if defined(LOUP_HIP)
    return loup_ballot32(pred) == 0xffffffffu;
#else
    return __all_sync(0xffffffffu, pred) != 0;
#endif
}

__device__ __forceinline__ bool loup_all32_mask(unsigned mask32, int pred) {
#if defined(LOUP_HIP)
    return loup_ballot32_mask(mask32, pred) == mask32;
#else
    return __all_sync(mask32, pred) != 0;
#endif
}

__device__ __forceinline__ unsigned loup_activemask32() {
#if defined(LOUP_HIP)
    return loup_ballot32(1);
#else
    return __activemask();
#endif
}

__device__ __forceinline__ void loup_sync32() {
#if defined(LOUP_HIP)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#else
    __syncwarp();
#endif
}

__device__ __forceinline__ void loup_sync32_mask(unsigned mask32) {
#if defined(LOUP_HIP)
    (void)mask32;
    loup_sync32();
#else
    __syncwarp(mask32);
#endif
}

template <typename T>
__device__ __forceinline__ T loup_reduce_max32(T v) {
#if defined(LOUP_HIP)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const T o = __shfl_xor(v, off, 32);
        if (o > v) v = o;
    }
    return v;
#else
    return __reduce_max_sync(0xffffffffu, v);
#endif
}

#endif  // device compilers
