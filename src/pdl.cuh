// p11 (H100 only): programmatic dependent launch for the per-step kernel chain of the ILMLIP students.
//
// A converted kernel calls pdl_trigger() first (its dependents may be scheduled once every one of its CTAs is
// resident) and pdl_wait() after its weight staging, before its first read of anything an earlier kernel wrote.
// Its launcher calls pdl_launch(), which on a cc 9.0 device with LOUP_PDL=1 launches with programmatic stream
// serialization, so its CTAs and their weight staging overlap the previous kernel's last wave. pdl_wait() waits for
// the previous grid to complete with its memory visible, so the arithmetic and its order are unchanged.
//
// The device calls compile only for sm_90 (other GPUs: no instruction, the SASS is unchanged) unless the build defines
// LOUP_PDL_ALL_ARCH (a test build for sm_120 correctness runs, enabled there with LOUP_PDL=force).
// p34: on by default on cc 9.0 since the H200 screen of 29 November 2026 (with the A100's launch defaults, sto / salt /
// n3 0.983-0.991 of their step, water 1.003-1.007; ledger ilm-h200-defaults); LOUP_PDL=0 gives the plain <<<>>>
// launches.
#pragma once
#include "gpu_api.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace loup {

__device__ __forceinline__ void pdl_wait() {
#if !defined(LOUP_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || (defined(LOUP_PDL_ALL_ARCH) && __CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if !defined(LOUP_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || (defined(LOUP_PDL_ALL_ARCH) && __CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

inline bool pdl_enabled() {
#if defined(LOUP_HIP)
    return false;
#else
    static const bool v = [] {
        const char* e = std::getenv("LOUP_PDL");
        if (e && e[0] == '0') return false;
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
            return false;
        if (!e || !e[0] || (e[0] == '1' && e[1] == 0)) return maj == 9 && min == 0;
#ifdef LOUP_PDL_ALL_ARCH
        if (std::strcmp(e, "force") == 0) return maj >= 9;
#endif
        return false;
    }();
    return v;
#endif
}

template <typename... P, typename... A>
inline void pdl_launch(void (*k)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, A... a) {
#if !defined(LOUP_HIP)
    if (pdl_enabled()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = st;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        const cudaError_t err = cudaLaunchKernelEx(&cfg, k, a...);
        if (err == cudaSuccess) return;
        (void)cudaGetLastError();  // not accepted here: the plain launch below, reported once
        static bool told = false;
        if (!told) {
            told = true;
            std::fprintf(stderr, "[loupmd] LOUP_PDL: programmatic launch refused (%s); plain launches\n",
                         cudaGetErrorString(err));
        }
    }
#endif
    k<<<grid, block, smem, st>>>(a...);
}

}  // namespace loup
