#pragma once
// Host + device GPU API portability header for LoupMD (CUDA <-> AMD ROCm/HIP).
//
// Include this header across src/ instead of raw <cuda_runtime.h>, <cublas_v2.h>, <cuda_fp16.h>,
// or <cuda_bf16.h>. Under !defined(LOUP_HIP), it simply includes the standard CUDA headers with
// zero behavioral or codegen change. Under defined(LOUP_HIP), it maps CUDA runtime, event, stream,
// graph, device, module, and cuBLAS symbols to their HIP / hipBLAS equivalents.
//
// Mirrors LoupDFT src/core/gpu_api.hpp design philosophy.

#include "gpu_compat.cuh"

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(LOUP_HIP)
// ----------------------------------------------------------------------------- AMD ROCm / HIP
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#include <hipfft/hipfft.h>

#define LOUP_GPU_VENDOR "HIP"

// Runtime types
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaGraphNode_t = hipGraphNode_t;
using cudaGraphEdgeData = hipGraphEdgeData;
using cudaKernelNodeParams = hipKernelNodeParams;
using cudaStreamCaptureMode = hipStreamCaptureMode;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaDataType = hipDataType;
using cudaDataType_t = hipDataType;
using cudaHostFn_t = hipHostFn_t;

// Driver/module compatibility types
using CUmodule = hipModule_t;
using CUfunction = hipFunction_t;
using CUdeviceptr = hipDeviceptr_t;
using CUstream = hipStream_t;
using CUresult = hipError_t;
#ifndef CUDA_SUCCESS
#define CUDA_SUCCESS hipSuccess
#endif

// Error codes & runtime enums
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorUnknown hipErrorUnknown
#define cudaErrorInvalidResourceHandle hipErrorInvalidResourceHandle

#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyHostToHost hipMemcpyHostToHost
#define cudaMemcpyDefault hipMemcpyDefault

#define cudaEventDefault hipEventDefault
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaStreamDefault hipStreamDefault
#define cudaStreamNonBlocking hipStreamNonBlocking

#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaStreamCaptureStatusInvalidated hipStreamCaptureStatusInvalidated
#define cudaStreamAddCaptureDependencies hipStreamAddCaptureDependencies
#define cudaStreamSetCaptureDependencies hipStreamSetCaptureDependencies

#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostAllocPortable hipHostAllocPortable
#define cudaHostAllocWriteCombined hipHostAllocWriteCombined

#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMaxThreadsPerBlock hipDeviceAttributeMaxThreadsPerBlock
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrPciBusId hipDeviceAttributePciBusId
#define cudaDevAttrPciDeviceId hipDeviceAttributePciDeviceId
#define cudaDevAttrPciDomainId hipDeviceAttributePciDomainId

#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout

#define CUDA_R_32F HIP_R_32F
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_64F HIP_R_64F

namespace loup {

// C++ template / overload adapters for HIP runtime functions whose signatures differ slightly
// from CUDA 12/13 (typed pointer overloads, function-pointer overloads, 3- vs 5-arg graph
// instantiate, and CUDA 13 edgeData capture-info parameters).

template <typename T>
inline hipError_t loup_hip_malloc_host(T** ptr, size_t size) {
    return ::hipHostMalloc(reinterpret_cast<void**>(ptr), size, hipHostMallocDefault);
}

template <typename T>
inline hipError_t loup_hip_host_get_device_pointer(T** dev_ptr, void* host_ptr, unsigned int flags) {
    return ::hipHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), host_ptr, flags);
}

template <typename T>
inline hipError_t loup_hip_func_set_attribute(T func, hipFuncAttribute attr, int value) {
    return ::hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

template <typename T>
inline hipError_t loup_hip_func_get_attributes(hipFuncAttributes* attr, T func) {
    return ::hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}

template <typename T>
inline hipError_t loup_hip_launch_kernel(T func, dim3 grid, dim3 block, void** args,
                                         size_t shared_mem = 0, hipStream_t stream = nullptr) {
    return ::hipLaunchKernel(reinterpret_cast<const void*>(func), grid, block, args, shared_mem, stream);
}

inline hipError_t loup_hip_graph_instantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                             unsigned long long flags) {
    return ::hipGraphInstantiateWithFlags(exec, graph, flags);
}

inline hipError_t loup_hip_graph_instantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                             hipGraphNode_t* err_node, char* log_buf, size_t buf_size) {
    return ::hipGraphInstantiate(exec, graph, err_node, log_buf, buf_size);
}

inline hipError_t loup_hip_stream_get_capture_info(
    hipStream_t stream, hipStreamCaptureStatus* status, unsigned long long* id = nullptr,
    hipGraph_t* graph = nullptr, const hipGraphNode_t** deps = nullptr,
    const hipGraphEdgeData** edge_data = nullptr, size_t* num_deps = nullptr) {
    if (edge_data) *edge_data = nullptr;
    return ::hipStreamGetCaptureInfo_v2(stream, status, id, graph, deps, num_deps);
}

inline hipError_t loup_hip_stream_update_capture_deps(
    hipStream_t stream, hipGraphNode_t* deps, const hipGraphEdgeData* /*edge_data*/,
    size_t num_deps, unsigned int flags = 0) {
    return ::hipStreamUpdateCaptureDependencies(stream, deps, num_deps, flags);
}

inline hipError_t loup_hip_stream_update_capture_deps(
    hipStream_t stream, hipGraphNode_t* deps, size_t num_deps, unsigned int flags = 0) {
    return ::hipStreamUpdateCaptureDependencies(stream, deps, num_deps, flags);
}

}  // namespace loup

// Runtime functions
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetErrorString hipGetErrorString

#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaHostAlloc hipHostAlloc
#define cudaFreeHost hipHostFree
#define cudaMallocHost loup::loup_hip_malloc_host
#define cudaHostGetDevicePointer loup::loup_hip_host_get_device_pointer
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemGetInfo hipMemGetInfo

#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamBeginCaptureToGraph hipStreamBeginCaptureToGraph
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamGetCaptureInfo loup::loup_hip_stream_get_capture_info
#define cudaStreamUpdateCaptureDependencies loup::loup_hip_stream_update_capture_deps

#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime

#define cudaGraphCreate hipGraphCreate
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphInstantiate loup::loup_hip_graph_instantiate
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphAddKernelNode hipGraphAddKernelNode
#define cudaLaunchHostFunc hipLaunchHostFunc

#define cudaFuncSetAttribute loup::loup_hip_func_set_attribute
#define cudaFuncGetAttributes loup::loup_hip_func_get_attributes
#define cudaLaunchKernel loup::loup_hip_launch_kernel
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor

// BLAS (hipBLAS over rocBLAS)
using cublasHandle_t = hipblasHandle_t;
using cublasStatus_t = hipblasStatus_t;
using cublasOperation_t = hipblasOperation_t;
using cublasComputeType_t = hipblasComputeType_t;
using cublasMath_t = hipblasMath_t;

#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_C HIPBLAS_OP_C
#define CUBLAS_DEFAULT_MATH HIPBLAS_DEFAULT_MATH
// rocBLAS uses exact IEEE FP32/FP64 under HIPBLAS_DEFAULT_MATH and does not implement
// HIPBLAS_PEDANTIC_MATH (returns NOT_SUPPORTED); map pedantic requests to DEFAULT_MATH.
#define CUBLAS_PEDANTIC_MATH HIPBLAS_DEFAULT_MATH
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_PEDANTIC HIPBLAS_COMPUTE_32F_PEDANTIC
#define CUBLAS_COMPUTE_32F_FAST_16BF HIPBLAS_COMPUTE_32F_FAST_16BF
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F_FAST_TF32
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT

#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasGetStream hipblasGetStream
#define cublasSetMathMode hipblasSetMathMode
#define cublasSetWorkspace hipblasSetWorkspace
#define cublasSgemm hipblasSgemm
#define cublasDgemm hipblasDgemm
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasDgemmStridedBatched hipblasDgemmStridedBatched
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define cublasSaxpy hipblasSaxpy
#define cublasDaxpy hipblasDaxpy

#if defined(__HIPCC__)
#include "hip_cub_compat.cuh"
#endif

#else
// ----------------------------------------------------------------------------- NVIDIA CUDA
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define LOUP_GPU_VENDOR "CUDA"
#endif

namespace loup {

// Opaque FFT plan handle type: pointer (`hipfftHandle`) on HIP, `int` (`cufftHandle`) on CUDA.
#if defined(LOUP_HIP)
using GpuFftHandle = hipfftHandle;
inline constexpr GpuFftHandle kNullFftHandle = nullptr;
#else
using GpuFftHandle = int;
inline constexpr GpuFftHandle kNullFftHandle = 0;
#endif

inline constexpr bool loup_is_hip() {
#if defined(LOUP_HIP)
    return true;
#else
    return false;
#endif
}

// Human- and cache-key-friendly GPU architecture identifier:
//   HIP:  `prop.gcnArchName` (e.g. "gfx942" or "gfx942:sramecc+:xnack-"; set strip_features=true
//         for the base target name like "gfx942").
//   CUDA: "sm_<major><minor>" (e.g. "sm_120").
inline std::string loup_device_arch_name(int device = -1, bool strip_features = false) {
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) return "";
    }
#if defined(LOUP_HIP)
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) return "";
    std::string arch(prop.gcnArchName);
    if (strip_features) {
        const size_t colon = arch.find(':');
        if (colon != std::string::npos) arch.resize(colon);
    }
    return arch;
#else
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return "";
    (void)strip_features;
    return "sm_" + std::to_string(maj * 10 + min);
#endif
}

}  // namespace loup
