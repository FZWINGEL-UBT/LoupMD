#pragma once
// SOAP block engine of the CUDA fine-tune trainer: MuonAdam._soap (loupgym/fasttrain/muon.py) step by step on block
// stacks [b, m, n] of float32 weights, with its state in S = double (soap_f64, the default) or float. Per step t
// (global, 1-based) and block:
//   G = S(clip * grad) (the block's strided view);  L = b2 L + (1-b2) G G^T;  R = b2 R + (1-b2) G^T G;
//   when (t-1) % soap_every == 0: Q_L, Q_R = eigenvectors of L + 1e-12 I and R + 1e-12 I (cuSOLVER syevd, ascending
//     eigenvalues), or Jacobi sweeps on Q^T L Q started from the previous Q (lrsk_opt::jacobi_global, stopped for
//     the whole stack at once, as muon._jacobi does); V is kept;
//   M = b1 M + (1-b1) G;  V = b2 V + (1-b2) (Q_L^T G Q_R)^2;
//   U = Q_L [(Q_L^T M Q_R / (1-b1^t)) / (sqrt(V / (1-b2^t)) + eps)] Q_R^T;  w -= lr * muon_lr_mult * float(U) (+ EMA).
// A side wider than soap_max_dim (> 0) keeps the identity basis: no statistics, no eigensolver, no GEMMs. The GEMMs
// are cuBLAS strided-batched calls on contiguous [b, m, n] buffers; G and the GEMM scratch are shared by the blocks.
// A soap value or a side the engine cannot run throws std::invalid_argument (an option error); a missing cuSOLVER
// throws CusolverMissing; anything else std::runtime_error.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "mace_ft_cusolver.hpp"
#include "mace_ft_opt_config.h"
#include "train/lrsk/lrsk_full_soap.cuh"

namespace loup_ft {

// A block stack of one tensor: element (k, i, j) of the [b, m, n] view is at off + k*sb + i*sm + j*sn.
// pm / pn (precondition the m / n side) are set by SoapEngine::init from soap_max_dim.
struct SoapBlock { int param; int b, m, n; int64_t off, sb, sm, sn; bool pm, pn; };
// The tensor a block reads and writes, indexed by SoapBlock::param; ema may be null. lr is the tensor's rate.
struct SoapBlockIO { float* val; const float* grad; float* ema; double lr; };

namespace soap_k {

inline unsigned grid(int64_t n) { return (unsigned)std::max<int64_t>(1, std::min<int64_t>((n + 255) / 256, 4096)); }

#define SOAP_LOOP(e, total) \
    for (int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; e < (total); e += (int64_t)gridDim.x * blockDim.x)

// G[k, i, j] = S(clip * grad(view)); with M also M = b1 M + (1-b1) G (M.mul_(b1).add_(G, alpha=1-b1)).
template <typename S>
__global__ void gather(SoapBlock blk, const float* __restrict__ grad, const float* __restrict__ clip,
                       S* __restrict__ G, S* __restrict__ M, S b1, S omb1) {
    const int64_t total = (int64_t)blk.b * blk.m * blk.n;
    SOAP_LOOP(e, total) {
        const int64_t j = e % blk.n, r = e / blk.n, i = r % blk.m, k = r / blk.m;
        float g = grad[blk.off + k * blk.sb + i * blk.sm + j * blk.sn];
        if (clip) g *= *clip;
        const S gs = (S)g;
        G[e] = gs;
        if (M) M[e] = M[e] * b1 + omb1 * gs;
    }
}

// V = b2 V + (1-b2) Gr^2 (V.mul_(b2).addcmul_(Gr, Gr, value=1-b2)).
template <typename S>
__global__ void second_moment(int64_t total, const S* __restrict__ Gr, S* __restrict__ V, S b2, S omb2) {
    SOAP_LOOP(e, total) {
        const S g = Gr[e];
        V[e] = V[e] * b2 + omb2 * g * g;
    }
}

// out = (Mr / bc1) / (sqrt(V / bc2) + eps), the update in the rotated basis.
template <typename S>
__global__ void precondition(int64_t total, const S* __restrict__ Mr, const S* __restrict__ V, S* __restrict__ out,
                             S bc1, S bc2, S eps) {
    SOAP_LOOP(e, total) out[e] = (Mr[e] / bc1) / (lrsk_opt::o_sqrt<S>(V[e] / bc2) + eps);
}

// w = w + alpha * float(U) with alpha = -lr * mult (P_.add_(U.to(float32), alpha=...): one fused multiply-add, as
// torch's CUDA add); then ema -= (1 - d_ema) * (ema - w) when an EMA is given.
template <typename S>
__global__ void apply(SoapBlock blk, const S* __restrict__ U, float* __restrict__ val, float* __restrict__ ema,
                      const float* __restrict__ ema_omd, float alpha) {
    const int64_t total = (int64_t)blk.b * blk.m * blk.n;
    SOAP_LOOP(e, total) {
        const int64_t j = e % blk.n, r = e / blk.n, i = r % blk.m, k = r / blk.m;
        const int64_t x = blk.off + k * blk.sb + i * blk.sm + j * blk.sn;
        const float p = fmaf(alpha, (float)U[e], val[x]);
        val[x] = p;
        if (ema) ema[x] -= *ema_omd * (ema[x] - p);
    }
}

// Q[k] = I for the stack [b, d, d].
template <typename S>
__global__ void eye(int64_t total, int d, S* __restrict__ Q) {
    SOAP_LOOP(e, total) {
        const int64_t r = e % ((int64_t)d * d);
        Q[e] = (r / d == r % d) ? S(1) : S(0);
    }
}

// A[k] = L[k] + shift I (torch.linalg.eigh's input, L + 1e-12 I).
template <typename S>
__global__ void shifted(int64_t total, int d, const S* __restrict__ L, S* __restrict__ A, S shift) {
    SOAP_LOOP(e, total) {
        const int64_t r = e % ((int64_t)d * d);
        A[e] = (r / d == r % d) ? L[e] + shift : L[e];
    }
}

// Q[k] = A[k]^T: cuSOLVER writes the eigenvectors as the columns of a column-major matrix, i.e. the rows of A.
template <typename S>
__global__ void transpose(int64_t total, int d, const S* __restrict__ A, S* __restrict__ Q) {
    SOAP_LOOP(e, total) {
        const int64_t dd = (int64_t)d * d, r = e % dd;
        Q[e] = A[(e - r) + (r % d) * d + r / d];
    }
}

// conv[k] = 1 when matrix k of the stack B [b, d, d] passes muon._jacobi's test: off-diagonal part squared
// <= tol^2 * |B|^2. One block of 256 threads per matrix.
template <typename S>
__global__ void __launch_bounds__(256) jacobi_converged(const S* __restrict__ B, int d, double tol,
                                                        int* __restrict__ conv) {
    __shared__ double red[2][8];
    const S* Bk = B + (int64_t)blockIdx.x * d * d;
    double off = 0.0, tot = 0.0;
    for (int e = threadIdx.x; e < d * d; e += blockDim.x) {
        const double x = (double)Bk[e];
        tot += x * x;
        if (e / d != e % d) off += x * x;
    }
    for (int o = 16; o > 0; o >>= 1) {
        off += __shfl_xor_sync(0xffffffffu, off, o);
        tot += __shfl_xor_sync(0xffffffffu, tot, o);
    }
    if ((threadIdx.x & 31) == 0) {
        red[0][threadIdx.x >> 5] = off;
        red[1][threadIdx.x >> 5] = tot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        off = tot = 0.0;
        for (int w = 0; w < 8; ++w) {
            off += red[0][w];
            tot += red[1][w];
        }
        conv[blockIdx.x] = off <= tol * tol * tot;
    }
}

// One cyclic sweep of jacobi_global (B = Q^T L Q and Q in place) on every matrix of the stack, unless all of them
// passed the test: muon._jacobi stops the stack as a whole, so a matrix that converged early keeps rotating while
// another one has not (a sweep more can still swap its columns into ascending order).
template <typename S>
__global__ void __launch_bounds__(256) jacobi_sweep(S* B, S* Q, int d, int b, const int* __restrict__ conv) {
    __shared__ int all;
    if (threadIdx.x == 0) {
        int a = 1;
        for (int k = 0; k < b; ++k) a &= conv[k];
        all = a;
    }
    __syncthreads();
    if (all) return;
    const int64_t o = (int64_t)blockIdx.x * d * d;
    lrsk_opt::jacobi_global<S>(B + o, Q + o, d, 1, 0.0);  // tol 0: no test of its own
}

#undef SOAP_LOOP

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("SOAP: ") + what + ": " + cudaGetErrorString(e));
}
inline void check(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("SOAP: ") + what + ": cuBLAS status " + std::to_string((int)s));
}
inline void check(cusolverStatus_t s, const char* what) {
    if (s != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string("SOAP: ") + what + ": cuSOLVER status " + std::to_string((int)s));
}

inline cublasStatus_t gemm_sb(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                              const double* alpha, const double* A, int lda, long long sa, const double* B, int ldb,
                              long long sb, const double* beta, double* C, int ldc, long long sc, int batch) {
    return cublasDgemmStridedBatched(h, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch);
}
inline cublasStatus_t gemm_sb(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                              const float* alpha, const float* A, int lda, long long sa, const float* B, int ldb,
                              long long sb, const float* beta, float* C, int ldc, long long sc, int batch) {
    return cublasSgemmStridedBatched(h, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch);
}

// Row-major C[k] = alpha op(A[k]) op(B[k]) + beta C[k] over `batch` contiguous matrices: op(A) is M x K and op(B)
// K x N, ta / tb transpose the stored matrix. cuBLAS is column-major, so it computes C^T = op(B)^T op(A)^T.
template <typename S>
void rm_gemm(cublasHandle_t h, bool ta, bool tb, int M, int N, int K, S alpha, const S* A, const S* B, S beta, S* C,
             int batch) {
    check(gemm_sb(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, tb ? K : N,
                  (long long)K * N, A, ta ? M : K, (long long)M * K, &beta, C, N, (long long)M * N, batch),
          "strided-batched GEMM");
}

}  // namespace soap_k

class SoapEngine {
 public:
    SoapEngine() = default;
    SoapEngine(const SoapEngine&) = delete;
    SoapEngine& operator=(const SoapEngine&) = delete;
    ~SoapEngine() { release(); }

    // Validates cfg, plans the blocks and allocates the state (zero moments and statistics, identity bases). Opens
    // cuSOLVER when a side is preconditioned with eigh. cublas and stream stay the caller's.
    void init(const std::vector<SoapBlock>& blocks, const MaceFtOptConfig& cfg, cublasHandle_t cublas,
              cudaStream_t stream) {
        release();
        validate(cfg);
        cfg_ = cfg;
        cublas_ = cublas;
        stream_ = stream;
        f64_ = cfg.soap_f64 != 0;
        const size_t es = f64_ ? sizeof(double) : sizeof(float);
        size_t mn_max = 0, dd_max = 0;
        int d_max = 0;
        try {
            for (const SoapBlock& in : blocks) {
                if (in.b < 1 || in.m < 1 || in.n < 1 || in.param < 0)
                    throw std::runtime_error("SOAP: a block needs b, m, n >= 1 and a tensor index >= 0");
                Blk k;
                k.s = in;
                k.s.pm = !(cfg.soap_max_dim > 0 && in.m > cfg.soap_max_dim);
                k.s.pn = !(cfg.soap_max_dim > 0 && in.n > cfg.soap_max_dim);
                k.side[0].d = in.m;
                k.side[0].on = k.s.pm;
                k.side[1].d = in.n;
                k.side[1].on = k.s.pn;
                for (Side& s : k.side) {
                    if (!s.on) continue;
                    if (cfg.soap_jacobi && s.d > 256)
                        throw std::invalid_argument("SOAP: soap_eig='jacobi' handles sides up to 256 (a side here is "
                                                    + std::to_string(s.d) + " wide); set soap_max_dim <= 256 or use "
                                                    "eigh");
                    dd_max = std::max(dd_max, (size_t)in.b * s.d * s.d);
                    d_max = std::max(d_max, s.d);
                    s.info = n_eig_;
                    n_eig_ += in.b;
                }
                mn_max = std::max(mn_max, (size_t)in.b * in.m * in.n);
                blk_.push_back(k);
            }
            if (!cfg.soap_jacobi && n_eig_ > 0) {
                const CusolverApi& api = cusolver_api();
                soap_k::check(api.create(&solver_), "cusolverDnCreate");
                soap_k::check(api.set_stream(solver_, stream_), "cusolverDnSetStream");
                soap_k::check(api.create_params(&solver_params_), "cusolverDnCreateParams");
            }
            for (Blk& k : blk_) {
                const size_t mn = (size_t)k.s.b * k.s.m * k.s.n;
                k.M = zeros(mn * es, "the first moments");
                k.V = zeros(mn * es, "the second moments");
                for (Side& s : k.side) {
                    if (!s.on) continue;
                    const int64_t dd = (int64_t)k.s.b * s.d * s.d;
                    s.stat = zeros(dd * es, "the statistics L, R");
                    s.Q = alloc(dd * es, "the bases");
                    if (f64_) soap_k::eye<double><<<soap_k::grid(dd), 256, 0, stream_>>>(dd, s.d, (double*)s.Q);
                    else soap_k::eye<float><<<soap_k::grid(dd), 256, 0, stream_>>>(dd, s.d, (float*)s.Q);
                }
            }
            G_ = alloc(mn_max * es, "the gradient buffer");
            T_ = alloc(mn_max * es, "the GEMM scratch");
            X_ = alloc(mn_max * es, "the GEMM scratch");
            if (n_eig_ > 0) {
                E1_ = alloc(dd_max * es, "the eigensolver scratch");
                if (cfg.soap_jacobi) {
                    E2_ = alloc(dd_max * es, "the Jacobi scratch");
                    int b_max = 1;
                    for (const Blk& k : blk_) b_max = std::max(b_max, k.s.b);
                    conv_ = (int*)alloc((size_t)b_max * sizeof(int), "the Jacobi convergence flags");
                }
            }
            if (solver_) {
                W_ = alloc((size_t)d_max * es, "the eigenvalues");
                info_ = (int*)alloc((size_t)n_eig_ * sizeof(int), "the cuSOLVER status");
                const CusolverApi& api = cusolver_api();
                const cudaDataType dt = f64_ ? CUDA_R_64F : CUDA_R_32F;
                size_t dev = 0, host = 0;
                for (const Blk& k : blk_)
                    for (const Side& s : k.side) {
                        if (!s.on) continue;
                        size_t dv = 0, hs = 0;
                        soap_k::check(api.syevd_buffer(solver_, solver_params_, CUSOLVER_EIG_MODE_VECTOR,
                                                       CUBLAS_FILL_MODE_LOWER, s.d, dt, E1_, s.d, dt, W_, dt, &dv, &hs),
                                      "cusolverDnXsyevd_bufferSize");
                        dev = std::max(dev, dv);
                        host = std::max(host, hs);
                    }
                work_bytes_ = dev;
                work_ = alloc(dev, "the cuSOLVER workspace");
                host_work_.resize(host);
            }
            soap_k::check(cudaEventCreate(&ev0_), "cudaEventCreate");
            soap_k::check(cudaEventCreate(&ev1_), "cudaEventCreate");
            soap_k::check(cudaGetLastError(), "state set-up");
            soap_k::check(cudaStreamSynchronize(stream_), "state set-up");
        } catch (...) {
            release();
            throw;
        }
        ready_ = true;
    }

    // One SOAP step of every block. t: global step (1-based); io: indexed by SoapBlock::param; d_clip: device scalar
    // multiplying the gradients (header sc[0]) or null; d_ema_omd: device scalar 1 - d_ema (sc[3]) or null (no EMA).
    void step(int t, const std::vector<SoapBlockIO>& io, const float* d_clip, const float* d_ema_omd) {
        if (!ready_) throw std::runtime_error("SOAP: step before init");
        if (t < 1) throw std::runtime_error("SOAP: the step counter starts at 1");
        for (const Blk& k : blk_)
            if (k.s.param >= (int)io.size() || !io[k.s.param].val || !io[k.s.param].grad)
                throw std::runtime_error("SOAP: no weights or gradient for tensor " + std::to_string(k.s.param));
        soap_k::check(cublasSetStream(cublas_, stream_), "cublasSetStream");
        if (f64_) step_impl<double>(t, io, d_clip, d_ema_omd);
        else step_impl<float>(t, io, d_clip, d_ema_omd);
    }

    size_t state_bytes() const { return bytes_; }  // everything allocated: state, scratch and cuSOLVER workspace
    int unpreconditioned_sides() const {           // of the 2 sides per block stack
        int c = 0;
        for (const Blk& k : blk_) c += !k.side[0].on + !k.side[1].on;
        return c;
    }
    double last_refresh_ms() const { return refresh_ms_; }  // the last refresh of all blocks (0 before the first)

    // The bases of block `block` as float64, Q_L [b, m, m] and Q_R [b, n, n] (null skips one). For tests.
    void copy_basis(int block, double* QL_host, double* QR_host) const {
        const Blk& k = blk_.at((size_t)block);
        soap_k::check(cudaStreamSynchronize(stream_), "copy_basis");
        for (int i = 0; i < 2; ++i) {
            double* out = i ? QR_host : QL_host;
            if (!out) continue;
            const Side& s = k.side[i];
            const size_t dd = (size_t)k.s.b * s.d * s.d;
            if (!s.on) {
                for (size_t e = 0; e < dd; ++e) out[e] = ((e % ((size_t)s.d * s.d)) % (s.d + 1) == 0) ? 1.0 : 0.0;
            } else if (f64_) {
                soap_k::check(cudaMemcpy(out, s.Q, dd * sizeof(double), cudaMemcpyDeviceToHost), "copy_basis");
            } else {
                std::vector<float> tmp(dd);
                soap_k::check(cudaMemcpy(tmp.data(), s.Q, dd * sizeof(float), cudaMemcpyDeviceToHost), "copy_basis");
                std::copy(tmp.begin(), tmp.end(), out);
            }
        }
    }

 private:
    struct Side {
        int d = 0;
        bool on = false;         // preconditioned; else the identity basis and no statistics
        void* stat = nullptr;    // L (left side) or R (right side), [b, d, d]
        void* Q = nullptr;       // [b, d, d]
        int info = 0;            // first cuSOLVER status slot of this side
    };
    struct Blk {
        SoapBlock s{};
        Side side[2];            // 0: the m side (L, Q_L), 1: the n side (R, Q_R)
        void* M = nullptr;       // [b, m, n]
        void* V = nullptr;       // [b, m, n], in the rotated basis
    };

    static std::string num(double x) {
        char b[32];
        snprintf(b, sizeof b, "%g", x);
        return b;
    }

    static void validate(const MaceFtOptConfig& c) {
        auto bad = [](const std::string& what) { throw std::invalid_argument("SOAP: " + what); };
        if (c.soap_every < 1) bad("soap_every must be >= 1, got " + std::to_string(c.soap_every));
        if (!(c.soap_beta1 >= 0.0 && c.soap_beta1 < 1.0) || !(c.soap_beta2 >= 0.0 && c.soap_beta2 < 1.0))
            bad("soap_betas must lie in [0, 1), got (" + num(c.soap_beta1) + ", " + num(c.soap_beta2) + ")");
        if (!(c.soap_eps > 0.0 && std::isfinite(c.soap_eps))) bad("soap_eps must be positive, got " + num(c.soap_eps));
        if (!(c.muon_lr_mult > 0.0 && std::isfinite(c.muon_lr_mult)))
            bad("muon_lr_mult must be positive, got " + num(c.muon_lr_mult));
        if (c.soap_max_dim < 0) bad("soap_max_dim must be >= 0, got " + std::to_string(c.soap_max_dim));
        if (c.soap_jacobi) {  // the Jacobi options are read only by the jacobi refresh
            if (!(c.jacobi_tol > 0.0 && std::isfinite(c.jacobi_tol)))
                bad("the Jacobi tolerance (LOUP_SOAP_TOL) must be positive and finite, got " + num(c.jacobi_tol));
            if (c.jacobi_sweeps < 1) bad("jacobi_sweeps must be >= 1, got " + std::to_string(c.jacobi_sweeps));
        }
    }

    void* alloc(size_t bytes, const char* what) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, std::max<size_t>(bytes, 1));
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            char msg[256];
            snprintf(msg, sizeof msg, "SOAP: could not allocate %.1f MB for %s on the GPU (%s; the optimizer state "
                     "holds %.1f MB so far)", bytes / 1e6, what, cudaGetErrorString(e), bytes_ / 1e6);
            throw std::runtime_error(msg);
        }
        ptrs_.push_back(p);
        bytes_ += bytes;
        return p;
    }
    void* zeros(size_t bytes, const char* what) {
        void* p = alloc(bytes, what);
        soap_k::check(cudaMemsetAsync(p, 0, bytes, stream_), "cudaMemsetAsync");
        return p;
    }

    void release() noexcept {
        if (solver_ || solver_params_) {
            const CusolverApi& api = cusolver_api();  // loaded, since a handle exists
            if (solver_params_) api.destroy_params(solver_params_);
            if (solver_) api.destroy(solver_);
        }
        for (void* p : ptrs_) cudaFree(p);
        if (ev0_) cudaEventDestroy(ev0_);
        if (ev1_) cudaEventDestroy(ev1_);
        ptrs_.clear();
        blk_.clear();
        host_work_.clear();
        solver_ = nullptr;
        solver_params_ = nullptr;
        ev0_ = ev1_ = nullptr;
        G_ = T_ = X_ = E1_ = E2_ = W_ = work_ = nullptr;
        info_ = conv_ = nullptr;
        work_bytes_ = bytes_ = 0;
        n_eig_ = 0;
        refresh_ms_ = 0.0;
        ready_ = false;
    }

    // Q_L^T A Q_R (fwd) or Q_L A Q_R^T for one block, through the scratch s0, s1; A itself when both bases are I.
    template <typename S>
    const S* rotate(const Blk& k, const S* A, S* s0, S* s1, bool fwd) {
        const int b = k.s.b, m = k.s.m, n = k.s.n;
        const bool l = k.side[0].on, r = k.side[1].on;
        if (l) soap_k::rm_gemm<S>(cublas_, fwd, false, m, n, m, S(1), (const S*)k.side[0].Q, A, S(0), s0, b);
        if (r) soap_k::rm_gemm<S>(cublas_, false, !fwd, m, n, n, S(1), l ? s0 : A, (const S*)k.side[1].Q, S(0),
                                  l ? s1 : s0, b);
        return (l && r) ? s1 : (l || r) ? s0 : A;
    }

    template <typename S>
    void refresh_side(const Blk& k, const Side& s) {
        const int b = k.s.b, d = s.d;
        const int64_t total = (int64_t)b * d * d;
        S* Q = (S*)s.Q;
        S* E1 = (S*)E1_;
        if (cfg_.soap_jacobi) {  // B = Q^T L Q (muon._jacobi: no shift), then sweeps that start from Q
            S* B = (S*)E2_;
            soap_k::rm_gemm<S>(cublas_, true, false, d, d, d, S(1), Q, (const S*)s.stat, S(0), E1, b);
            soap_k::rm_gemm<S>(cublas_, false, false, d, d, d, S(1), E1, Q, S(0), B, b);
            for (int sw = 0; sw < cfg_.jacobi_sweeps; ++sw) {  // a sweep after convergence returns at once
                soap_k::jacobi_converged<S><<<b, 256, 0, stream_>>>(B, d, cfg_.jacobi_tol, conv_);
                soap_k::jacobi_sweep<S><<<b, 256, 0, stream_>>>(B, Q, d, b, conv_);
            }
            return;
        }
        const CusolverApi& api = cusolver_api();
        const cudaDataType dt = f64_ ? CUDA_R_64F : CUDA_R_32F;
        soap_k::shifted<S><<<soap_k::grid(total), 256, 0, stream_>>>(total, d, (const S*)s.stat, E1, S(1e-12));
        for (int j = 0; j < b; ++j)
            soap_k::check(api.syevd(solver_, solver_params_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, d, dt,
                                    E1 + (int64_t)j * d * d, d, dt, W_, dt, work_, work_bytes_,
                                    host_work_.empty() ? nullptr : host_work_.data(), host_work_.size(),
                                    info_ + s.info + j),
                          "cusolverDnXsyevd");
        soap_k::transpose<S><<<soap_k::grid(total), 256, 0, stream_>>>(total, d, E1, Q);
    }

    // All blocks' bases, timed; checks cuSOLVER's status (one synchronisation per refresh).
    template <typename S>
    void refresh(int t) {
        soap_k::check(cudaEventRecord(ev0_, stream_), "cudaEventRecord");
        for (const Blk& k : blk_)
            for (const Side& s : k.side)
                if (s.on) refresh_side<S>(k, s);
        soap_k::check(cudaGetLastError(), "refresh kernels");
        soap_k::check(cudaEventRecord(ev1_, stream_), "cudaEventRecord");
        soap_k::check(cudaEventSynchronize(ev1_), "refresh");
        float ms = 0.0f;
        soap_k::check(cudaEventElapsedTime(&ms, ev0_, ev1_), "cudaEventElapsedTime");
        refresh_ms_ = ms;
        if (!solver_) return;
        std::vector<int> info((size_t)n_eig_);
        soap_k::check(cudaMemcpy(info.data(), info_, info.size() * sizeof(int), cudaMemcpyDeviceToHost), "refresh");
        for (int i = 0; i < n_eig_; ++i)
            if (info[i] != 0)
                throw std::runtime_error("SOAP: cuSOLVER syevd failed (info " + std::to_string(info[i]) +
                                         ") on matrix " + std::to_string(i) + " of the refresh at step " +
                                         std::to_string(t));
    }

    template <typename S>
    void step_impl(int t, const std::vector<SoapBlockIO>& io, const float* d_clip, const float* d_ema_omd) {
        const S b1 = (S)cfg_.soap_beta1, b2 = (S)cfg_.soap_beta2;
        const S omb1 = (S)(1.0 - cfg_.soap_beta1), omb2 = (S)(1.0 - cfg_.soap_beta2);
        S* G = (S*)G_;
        S* T = (S*)T_;
        S* X = (S*)X_;
        // 1. The statistics take this step's gradient before the refresh sees them.
        for (const Blk& k : blk_) {
            if (!k.side[0].on && !k.side[1].on) continue;
            const int b = k.s.b, m = k.s.m, n = k.s.n;
            soap_k::gather<S><<<soap_k::grid((int64_t)b * m * n), 256, 0, stream_>>>(k.s, io[k.s.param].grad, d_clip,
                                                                                      G, (S*)nullptr, b1, omb1);
            if (k.side[0].on) soap_k::rm_gemm<S>(cublas_, false, true, m, m, n, omb2, G, G, b2, (S*)k.side[0].stat, b);
            if (k.side[1].on) soap_k::rm_gemm<S>(cublas_, true, false, n, n, m, omb2, G, G, b2, (S*)k.side[1].stat, b);
        }
        soap_k::check(cudaGetLastError(), "gather");
        // 2. The bases, every soap_every steps from the first.
        if ((t - 1) % cfg_.soap_every == 0 && n_eig_ > 0) refresh<S>(t);
        // 3. Moments, update and weights. G is gathered again (step 1 shared its buffer between the blocks).
        const S bc1 = (S)(1.0 - std::pow(cfg_.soap_beta1, (double)t));
        const S bc2 = (S)(1.0 - std::pow(cfg_.soap_beta2, (double)t));
        const S eps = (S)cfg_.soap_eps;
        for (const Blk& k : blk_) {
            const SoapBlockIO& p = io[k.s.param];
            const int64_t mn = (int64_t)k.s.b * k.s.m * k.s.n;
            const unsigned gr = soap_k::grid(mn);
            soap_k::gather<S><<<gr, 256, 0, stream_>>>(k.s, p.grad, d_clip, G, (S*)k.M, b1, omb1);
            const S* Gr = rotate<S>(k, G, T, X, true);
            soap_k::second_moment<S><<<gr, 256, 0, stream_>>>(mn, Gr, (S*)k.V, b2, omb2);
            const S* Mr = rotate<S>(k, (const S*)k.M, T, X, true);
            soap_k::precondition<S><<<gr, 256, 0, stream_>>>(mn, Mr, (const S*)k.V, G, bc1, bc2, eps);
            const S* U = rotate<S>(k, G, T, X, false);
            soap_k::apply<S><<<gr, 256, 0, stream_>>>(k.s, U, p.val, d_ema_omd ? p.ema : nullptr, d_ema_omd,
                                                      (float)(-p.lr * cfg_.muon_lr_mult));
        }
        soap_k::check(cudaGetLastError(), "update kernels");
    }

    MaceFtOptConfig cfg_{};
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool f64_ = true, ready_ = false;
    std::vector<Blk> blk_;
    std::vector<void*> ptrs_;              // every allocation, freed by release()
    size_t bytes_ = 0;
    void *G_ = nullptr, *T_ = nullptr, *X_ = nullptr;   // [max b*m*n]: gradient, GEMM scratch
    void *E1_ = nullptr, *E2_ = nullptr;   // [max b*d*d]: eigensolver / Jacobi scratch
    cusolverDnHandle_t solver_ = nullptr;
    cusolverDnParams_t solver_params_ = nullptr;
    void *W_ = nullptr, *work_ = nullptr;  // eigenvalues [max d], cuSOLVER device workspace
    size_t work_bytes_ = 0;
    std::vector<char> host_work_;
    int* info_ = nullptr;                  // cuSOLVER status per eigendecomposition of a refresh
    int* conv_ = nullptr;                  // [max b]: Jacobi convergence flags of the stack in a refresh
    int n_eig_ = 0;                        // matrices per refresh (b per preconditioned side)
    cudaEvent_t ev0_ = nullptr, ev1_ = nullptr;
    double refresh_ms_ = 0.0;
};

}  // namespace loup_ft
