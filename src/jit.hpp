#pragma once
// Run-time kernel compiler (JIT_DESIGN.md). Builds a kernel source with NVRTC (CUDA) or HIPRTC (ROCm/HIP) for the
// current GPU, keeps the binary in a disk cache, and returns kernel handles. The RTC library is loaded with dlopen
// (LOUP_NVRTC / LOUP_HIPRTC, else libnvrtc.so.13/.12 on CUDA or libhiprtc.so.7/.so on HIP), so the library gains no
// link dependency; without it, or on any failure, build() returns an empty list and the caller keeps its ahead-of-time
// kernel.
#include <string>
#include <vector>

#include "gpu_api.hpp"

namespace loup {
namespace jit {

struct Header {
    const char* name;  // the include name the sources use ("kernels_common.cuh")
    const char* text;
};

// The kernel headers compiled into the library (Makefile: jit_src/*.inc).
const std::vector<Header>& embedded_headers();

// What the JIT compiles (LOUP_JIT, read once): 0 nothing; unset (default) the kernels the library has no instance
// for (stage 2: conv layers of other widths; stage 3: products of models outside the build set); 1 also layer 0's
// kernels (stage 1, a tie).
int level();
inline bool enabled() { return level() >= 2; }  // layer 0 too

// Kernels for `name_exprs` (NVRTC name expressions, e.g. "first_bwd_edge_kernel<2, true, false, 0>"), in that order,
// as handles for cudaLaunchKernel / cudaFuncSetAttribute. Compiled once per (source, headers, options, NVRTC version,
// GPU architecture): in memory for the process, on disk in <LOUP_CACHE_DIR or ~/.cache/loupmd>/jit/. Empty on failure;
// `err` (nullable) then says why. Never unloaded (the handles stay valid for the process).
std::vector<const void*> build(const std::string& tag, const std::string& src, const std::vector<Header>& headers,
                               const std::vector<std::string>& name_exprs, std::string* err = nullptr);

// Statistics of this process's build() calls (tests, LOUP_DEBUG_JIT): compiles run, disk-cache hits, memory hits.
struct Stats {
    int compiled = 0, disk_hits = 0, memory_hits = 0, failures = 0;
};
Stats stats();

// Whether `fn` is a kernel handle returned by build() (always false on CUDA where cudaLaunchKernel handles both
// ahead-of-time stubs and cudaKernel_t uniformly).
bool is_handle(const void* fn);

// Launch a kernel handle `fn` that may be EITHER a handle returned by build() OR an ahead-of-time __global__ function
// pointer. On CUDA this is plain cudaLaunchKernel; on HIP it dispatches JIT hipFunction_t handles to
// hipModuleLaunchKernel and AOT stubs to hipLaunchKernel.
#if !defined(LOUP_HIP)
inline cudaError_t launch(const void* fn, dim3 grid, dim3 block, void** args, size_t smem, cudaStream_t stream) {
    return cudaLaunchKernel(fn, grid, block, args, smem, stream);
}
inline cudaError_t set_max_dynamic_smem(const void* fn, int smem) {
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
#else
cudaError_t launch(const void* fn, dim3 grid, dim3 block, void** args, size_t smem, cudaStream_t stream);
cudaError_t set_max_dynamic_smem(const void* fn, int smem);
#endif

inline cudaError_t launch_any(const void* fn, dim3 grid, dim3 block, void** args, size_t smem, cudaStream_t stream) {
    return launch(fn, grid, block, args, smem, stream);
}

}  // namespace jit
}  // namespace loup
