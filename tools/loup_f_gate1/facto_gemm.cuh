#pragma once
#include "facto_base.cuh"
#include <cublas_v2.h>
#include <stdexcept>
#include <type_traits>

namespace loup_f::facto {

// Reduce the four disjoint QKV dot products only once. The result occupies
// the first plane; the remaining planes immediately become gate scratch.
__global__ inline void combine_qkv(int count,float* partial) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t<count) {
        double sum=0;
        #pragma unroll
        for (int j=0;j<4;++j) sum+=partial[t+j*count];
        partial[t]=float(sum);
    }
}

// Liu et al., arXiv:2611.03276 §2.1: radial and atom-wise linear maps.
// One owner per serial execution lane. Initialize before graph capture and
// keep the workspace alive until all captured uses have finished.
class Gemm {
    cublasHandle_t handle_ = nullptr;
    void* workspace_ = nullptr;
    static constexpr size_t workspace_bytes = 4 << 20;

    static void check(cublasStatus_t status) {
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error(cublasGetStatusString(status));
    }

    // Row-major C = op(A) op(B) + beta C. cuBLAS sees C^T, so exchange
    // the operands. W[in,out] and its SOAP gradient are used in place.
    template<class R>
    void product(int m, int n, int k, const R* a, bool ta, const R* b, bool tb,
                 R* c, R beta = 0) const {
        constexpr bool single = std::is_same_v<R,float>;
        static_assert(single || std::is_same_v<R,double>);
        constexpr auto type = single ? CUDA_R_32F : CUDA_R_64F;
        constexpr auto compute = single ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_64F_PEDANTIC;
        const R one = 1;
        check(cublasGemmEx(handle_, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                           ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k,
                           &one, b, type, tb ? k : n, a, type, ta ? m : k,
                           &beta, c, type, n, compute, CUBLAS_GEMM_DEFAULT));
    }

public:
    Gemm() = default;
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;
    ~Gemm() { destroy(); }

    void init(cudaStream_t stream = nullptr) {
        if (!handle_) {
            check(cublasCreate(&handle_));
            check(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
            const auto err = cudaMalloc(&workspace_, workspace_bytes);
            if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
        }
        bind(stream);
    }

    // Rebind only between serialized phases. Setting the stream resets
    // cuBLAS's workspace, so install the persistent buffer afterwards.
    void bind(cudaStream_t stream) {
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
        // cuBLAS does not inherit the caller's --default-stream mode.
        if (!stream) stream = cudaStreamPerThread;
#endif
        check(cublasSetStream(handle_, stream));
        check(cublasSetWorkspace(handle_, workspace_, workspace_bytes));
    }

    void destroy() {
        if (handle_) cublasDestroy(handle_);
        if (workspace_) cudaFree(workspace_);
        handle_ = nullptr;
        workspace_ = nullptr;
    }

    // Stack [value; tangent] along the row dimension when the tape permits.
    template<class R>
    void forward(int n, int in, int out, View<R> x, const R* w, View<R> y) const {
        if (!n) return;
        const bool stacked = y.d && x.d == x.v + size_t(n)*in && y.d == y.v + size_t(n)*out;
        product(stacked ? 2*n : n, out, in, x.v, false, w, false, y.v);
        if (y.d && !stacked) product(n, out, in, x.d, false, w, false, y.d);
    }

    // Liu et al., Eq. 5. Long scalar projections feed every subsequent
    // virial derivative. Limit the FP32 accumulation depth to 96 in both
    // primal and tangent. This partitions only the forward contraction;
    // neither X^T dY nor dY W^T reduces along this axis.
    template<class R>
    void qkv(int n, View<R> x, const R* w, View<R> y, cudaStream_t st) const {
        if constexpr (std::is_same_v<R,float>) {
            constexpr int in=384, out=640, parts=4, width=in/parts;
            const int rows=y.d ? 2*n : n;
            const float one=1, zero=0;
            check(cublasSgemmStridedBatched(handle_,CUBLAS_OP_N,CUBLAS_OP_N,
                  out,rows,width,&one,w,out,out*width,x.v,in,width,&zero,
                  y.v,out,out*rows,parts));
            const int count=rows*out;
            combine_qkv<<<(count+255)/256,256,0,st>>>(count,y.v);
        } else forward(n,384,640,x,w,y);
    }

    // Dual reverse: gw += X^T dot(barY) + dot(X)^T barY. Storing adjoints
    // as [tangent; value] folds both terms into a single reduction. Compute
    // it before overwriting bx so the input storage can be reused.
    template<class R>
    void reverse(int n, int in, int out, View<R> x, const R* w, View<R> by,
                 View<R> bx, decltype(x.v) gw = nullptr) const {
        if (!n) return;
        const bool stacked = by.d && by.v == by.d + size_t(n)*out;
        if (gw) {
            const bool fused = stacked && x.d == x.v + size_t(n)*in;
            product(in, out, fused ? 2*n : n, x.v, true, by.d, false, gw, R(1));
            if (x.d && !fused) product(in, out, n, x.d, true, by.v, false, gw, R(1));
        }
        if (!bx.v) return;
        if (stacked && bx.d && bx.v == bx.d + size_t(n)*in) {
            product(2*n, in, out, by.d, false, w, true, bx.d);
        } else {
            product(n, in, out, by.v, false, w, true, bx.v);
            if (bx.d) product(n, in, out, by.d, false, w, true, bx.d);
        }
    }
};

} // namespace loup_f::facto
