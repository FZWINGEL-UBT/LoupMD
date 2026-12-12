// Full Pure-CUDA Foundation MACE Fine-Tuning Engine (src/train/mace_ft_train.cu -> libloupmd_ft.so).
// Zero PyTorch dependency: reads any arch=generic .loup bundle, runs exact forward + 1st-order force backward +
// 2nd-order double-backprop (d(L_E + L_F)/dW) across all layer kinds 0..4 (OMAT-0, MP-0, MPtrj, MatPES, MH-1,
// OFF23/OFF24, OMOL-0, and local trunk of POLAR-1), updates weights with GPU AdamW + Anchor + EMA, and writes
// a verified .loup bundle directly.
#include "gpu_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "mace_ft_bundle.cuh"
#include "mace_ft_gconv.cuh"
#include "mace_ft_kernels.cuh"
#include "mace_ft_prod_jit.cuh"
#include "mace_ft_types.hpp"
#include "polar.hpp"
#include "../lrsk/lrsk_full_soap.cuh"  // blocked SOAP + cautious Adam (shared with the LR-SK / Loup-T trainers)

namespace loup {
cudaError_t device_malloc(void** p, size_t bytes) { return cudaMalloc(p, bytes); }
}  // namespace loup

namespace loup_ft {

#define FT_CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) \
        throw std::runtime_error("cuBLAS error status=" + std::to_string((int)_s)); \
} while (0)

struct BatchGraphGPU {
    int G = 0;  // number of frames in batch
    int N = 0;  // total atoms
    int E = 0;  // total directed edges
    int* d_species = nullptr;      // [N]
    int* d_atom_graph = nullptr;   // [N]
    int* d_graph_natoms = nullptr; // [G]
    float* d_graph_w = nullptr;    // [G]
    int* d_senders = nullptr;      // [E]
    int* d_receivers = nullptr;    // [E]
    float4* d_vec_len = nullptr;   // [E] (rx-sx, ry-sy, rz-sz, r)
    double* d_E_ref = nullptr;     // [G]
    float* d_F_ref = nullptr;      // [3*N]
    double* d_pos64 = nullptr;     // [3*N] (PolarLR)
    int* d_graph_eoff = nullptr;   // [G+1] edge offsets (the edges of a frame are contiguous)
    double* d_inv_vol = nullptr;   // [G] 1/V (0 without a periodic cell)
    double* d_S_ref = nullptr;     // [9*G] reference stress (eV/A^3, ASE sign); null without
    float* d_S_mask = nullptr;     // [G] 1 where frame g has a stress label and a cell
    std::vector<int> h_graph_natoms;
    std::vector<double> h_cells;   // [9*G] (PolarLR)
};

struct TrainerFT {
    ModelFT model;
    std::unique_ptr<loup::PolarLR> polar_lr;
    int polar_alloc_N = 0;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    int device_id = 0;

    // Pre-allocated workspace for current max (N_cap, E_cap, G_cap)
    int N_cap = 0, E_cap = 0, G_cap = 0;
    std::vector<LayerActFT> acts;
    std::vector<std::vector<float*>> dh_lr;  // [n_layers][lmax_out+1] when has_lr
    double* d_F_lr = nullptr;                // [3*N] when has_lr
    float* d_h0 = nullptr;         // [N, C0]
    float* d_bar_h0 = nullptr;     // [N, C0]
    float* d_edge_dvec = nullptr;  // [3*E]
    float* d_bar_edge_dvec = nullptr; // [3*E]
    double* d_E_pred = nullptr;    // [G]
    float* d_F_pred = nullptr;     // [3*N]
    float* d_bar_E = nullptr;      // [G]
    float* d_bar_F = nullptr;      // [3*N]
    double* d_S_pred = nullptr;    // [9*G] predicted stress (eV/A^3), when want_stress
    float* d_bar_W = nullptr;      // [9*G] stress-loss adjoint of the per-frame virial sum
    double* d_loss_acc = nullptr;  // [4]: energy, force, stress terms
    double* d_gnorm_acc = nullptr; // [1]
    std::vector<void*> ws_allocs;

    // Cached batch graph upload buffers
    BatchGraphGPU bg;
    std::vector<void*> bg_allocs;

    // Pre-compiled product kernels per layer
    std::vector<const ProdFTKernels*> prod_k;

    int opt_step = 0;
    std::string last_err;

    // Optimizer time: CUDA events around each mace_ft_step; a step's time is read at the next step or query, when it
    // has finished (the backward passes between steps synchronize anyway)
    cudaEvent_t ev_opt0 = nullptr, ev_opt1 = nullptr;
    bool opt_timing_pending = false;
    double opt_ms_total = 0.0;
    int64_t opt_steps_timed = 0;

    void fold_opt_time() {
        if (!opt_timing_pending) return;
        float ms = 0.0f;
        FT_CUDA_CHECK(cudaEventSynchronize(ev_opt1));
        FT_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_opt0, ev_opt1));
        opt_ms_total += (double)ms;
        ++opt_steps_timed;
        opt_timing_pending = false;
    }

    void timed_optimizer_step(float lr_head, float lr_trunk, float max_grad_norm, float anchor_weight,
                              float ema_decay_cap) {
        if (!ev_opt0) {
            FT_CUDA_CHECK(cudaEventCreate(&ev_opt0));
            FT_CUDA_CHECK(cudaEventCreate(&ev_opt1));
        }
        fold_opt_time();
        FT_CUDA_CHECK(cudaEventRecord(ev_opt0, stream));
        optimizer_step(lr_head, lr_trunk, max_grad_norm, anchor_weight, ema_decay_cap);
        FT_CUDA_CHECK(cudaEventRecord(ev_opt1, stream));
        opt_timing_pending = true;
    }

    TrainerFT() = default;
    ~TrainerFT() { destroy(); }

    void free_ws() {
        for (void* p : ws_allocs) if (p) cudaFree(p);
        ws_allocs.clear();
        acts.clear();
        dh_lr.clear();
        d_F_lr = nullptr;
        d_h0 = d_bar_h0 = d_edge_dvec = d_bar_edge_dvec = d_F_pred = d_bar_E = d_bar_F = nullptr;
        d_E_pred = d_loss_acc = d_gnorm_acc = d_S_pred = nullptr;
        d_bar_W = nullptr;
        N_cap = E_cap = G_cap = 0;
    }

    void free_bg() {
        for (void* p : bg_allocs) if (p) cudaFree(p);
        bg_allocs.clear();
        bg = BatchGraphGPU{};
    }

    void destroy() {
        if (ev_opt0) { cudaEventDestroy(ev_opt0); ev_opt0 = nullptr; }
        if (ev_opt1) { cudaEventDestroy(ev_opt1); ev_opt1 = nullptr; }
        opt_timing_pending = false;
        free_soap();
        polar_lr.reset();
        polar_alloc_N = 0;
        free_ws();
        free_bg();
        free_model_ft(model);
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
    }

    template <typename T>
    T* ws_alloc(int64_t count) {
        T* p = nullptr;
        FT_CUDA_CHECK(cudaMalloc(&p, std::max<int64_t>(count, 1) * sizeof(T)));
        ws_allocs.push_back(p);
        return p;
    }

    void ensure_workspace(int N, int E, int G) {
        if (N <= N_cap && E <= E_cap && G <= G_cap) return;
        free_ws();
        N_cap = std::max(N, 64);
        E_cap = std::max(E, 256);
        G_cap = std::max(G, 8);
        const int64_t Nc = N_cap, Ec = E_cap, Gc = G_cap;

        d_h0 = ws_alloc<float>(Nc * model.C0);
        d_bar_h0 = ws_alloc<float>(Nc * model.C0);
        d_edge_dvec = ws_alloc<float>(3 * Ec);
        d_bar_edge_dvec = ws_alloc<float>(3 * Ec);
        d_E_pred = ws_alloc<double>(Gc);
        d_F_pred = ws_alloc<float>(3 * Nc);
        d_bar_E = ws_alloc<float>(Gc);
        d_bar_F = ws_alloc<float>(3 * Nc);
        d_S_pred = ws_alloc<double>(9 * Gc);
        d_bar_W = ws_alloc<float>(9 * Gc);
        d_loss_acc = ws_alloc<double>(4);
        d_gnorm_acc = ws_alloc<double>(1);
        if (model.has_lr) {
            d_F_lr = ws_alloc<double>(3 * Nc);
            dh_lr.resize(model.n_layers);
            for (int t = 0; t < model.n_layers; ++t) {
                const LayerFT& L = model.layers[t];
                dh_lr[t].resize(L.lmax_out + 1, nullptr);
                for (int l = 0; l <= L.lmax_out; ++l)
                    dh_lr[t][l] = ws_alloc<float>(Nc * dimL(l) * L.C_out);
            }
        }

        acts.resize(model.n_layers);
        for (int t = 0; t < model.n_layers; ++t) {
            const LayerFT& L = model.layers[t];
            LayerActFT& A = acts[t];
            for (int l = 0; l <= L.lmax_x; ++l) {
                const int64_t sz = Nc * dimL(l) * L.C_x;
                A.x[l] = ws_alloc<float>(sz);
                A.dx[l] = ws_alloc<float>(sz);
                A.bar_x[l] = ws_alloc<float>(sz);
                A.tan_x[l] = ws_alloc<float>(sz);
            }
            if (L.first_hidden) {
                const int64_t K = (int64_t)model.S * L.Jp;
                for (int l = 0; l < 4; ++l) {
                    const int64_t sz = Nc * dimL(l) * K;
                    A.S0[l] = ws_alloc<float>(sz);
                    A.dS0[l] = ws_alloc<float>(sz);
                    A.bar_S0[l] = ws_alloc<float>(sz);
                    A.tan_S0[l] = ws_alloc<float>(sz);
                }
            } else {
                for (int l = 0; l < 4; ++l) {
                    const int64_t sz = Nc * dimL(l) * L.n_l3[l] * L.C_x;
                    A.mid[l] = ws_alloc<float>(sz);
                    A.dmid[l] = ws_alloc<float>(sz);
                    A.bar_mid[l] = ws_alloc<float>(sz);
                    A.tan_mid[l] = ws_alloc<float>(sz);
                }
            }
            if (L.kind >= 2) {
                A.D = ws_alloc<float>(Nc);
                A.dD = ws_alloc<float>(Nc);
                A.bar_D = ws_alloc<float>(Nc);
                A.tan_D = ws_alloc<float>(Nc);
            }
            for (int l = 0; l < 4; ++l) {
                const int64_t sz = Nc * dimL(l) * L.lin_cols[l];
                A.lin[l] = ws_alloc<float>(sz);
                A.dlin[l] = ws_alloc<float>(sz);
                A.bar_lin[l] = ws_alloc<float>(sz);
                A.tan_lin[l] = ws_alloc<float>(sz);
            }
            if (L.kind == 4) {
                for (int l = 0; l <= L.lmax_x; ++l) {
                    const int64_t sz = Nc * dimL(l) * L.lin_cols[l];
                    A.res[l] = ws_alloc<float>(sz);
                    A.dpre[l] = ws_alloc<float>(sz);
                    A.bar_res[l] = ws_alloc<float>(sz);
                    A.tan_pre[l] = ws_alloc<float>(sz);
                }
                for (int l = 0; l < 4; ++l) {
                    const int64_t sz = Nc * dimL(l) * L.C_msg;
                    A.gout[l] = ws_alloc<float>(sz);
                    A.dgout[l] = ws_alloc<float>(sz);
                    A.bar_gout[l] = ws_alloc<float>(sz);
                    A.tan_gout[l] = ws_alloc<float>(sz);
                }
            }
            for (int l = 0; l < 4; ++l) {
                const int64_t sz = Nc * dimL(l) * L.C_msg;
                A.msgf[l] = ws_alloc<float>(sz);
                A.dmsgf[l] = ws_alloc<float>(sz);
                A.bar_msgf[l] = ws_alloc<float>(sz);
                A.tan_msgf[l] = ws_alloc<float>(sz);
            }
            for (int l = 0; l <= L.lmax_out; ++l) {
                const int64_t sz = Nc * dimL(l) * L.C_out;
                A.y[l] = ws_alloc<float>(sz);
                A.dy[l] = ws_alloc<float>(sz);
                A.bar_y[l] = ws_alloc<float>(sz);
                A.tan_y[l] = ws_alloc<float>(sz);
                A.hout[l] = ws_alloc<float>(sz);
                A.dhout[l] = ws_alloc<float>(sz);
                A.bar_hout[l] = ws_alloc<float>(sz);
                A.tan_hout[l] = ws_alloc<float>(sz);
            }
            if (L.readout >= 1) {
                const int64_t sz = Nc * L.ro_H;
                A.hid = ws_alloc<float>(sz);
                A.pre1 = ws_alloc<float>(sz);
                A.act1 = ws_alloc<float>(sz);
                A.dhid1 = ws_alloc<float>(sz);
                A.tan_dhid1 = ws_alloc<float>(sz);
                if (L.readout == 2) {
                    A.pre2 = ws_alloc<float>(sz);
                    A.act2 = ws_alloc<float>(sz);
                    A.dhid2 = ws_alloc<float>(sz);
                    A.tan_dhid2 = ws_alloc<float>(sz);
                }
            }
        }
    }

    // Row-major cuBLAS GEMM wrappers (NO TF32 — pedantic FP32)
    void gemm_nn(int M, int N, int K, const float* A, const float* B, float* C, float beta = 0.0f) {
        const float one = 1.0f;
        FT_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &beta, C, N));
    }
    void gemm_nt(int M, int N, int K, const float* A, const float* B, float* C, float beta = 0.0f) {
        const float one = 1.0f;
        FT_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, B, K, A, K, &beta, C, N));
    }
    void gemm_tn(int M, int N, int K, const float* A, const float* B, float* C, float beta = 0.0f) {
        const float one = 1.0f;
        FT_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &one, B, N, A, M, &beta, C, N));
    }

    void species_mm_fwd(int N, int Mdeg, int K, int J, const float* X, const float* W, float* Y, float beta = 0.0f) {
        dim3 blk(std::min(256, ((J + 31) / 32) * 32));
        dim3 grd((J + blk.x - 1) / blk.x, N * Mdeg);
        species_mm_fwd_kernel<<<grd, blk, 0, stream>>>(N, Mdeg, K, J, bg.d_species, X, W, beta, Y);
    }
    void species_mm_bwd_x(int N, int Mdeg, int K, int J, const float* dY, const float* W, float* dX, float beta = 0.0f) {
        dim3 blk(std::min(256, ((K + 31) / 32) * 32));
        dim3 grd((K + blk.x - 1) / blk.x, N * Mdeg);
        species_mm_bwd_x_kernel<<<grd, blk, 0, stream>>>(N, Mdeg, K, J, bg.d_species, dY, W, beta, dX);
    }
    void species_mm_grad_w(int N, int Mdeg, int K, int J, const float* X, const float* dY, float* dW) {
        dim3 blk(std::min(256, ((J + 31) / 32) * 32));
        dim3 grd((J + blk.x - 1) / blk.x, K, model.S);
        species_mm_grad_w_kernel<<<grd, blk, 0, stream>>>(N, Mdeg, K, J, bg.d_species, X, dY, dW);
    }

    const float* pval(int idx) const { return model.params[idx].d_val; }
    float* pgrad(int idx) const { return model.params[idx].d_grad; }
    bool ptrain(int idx) const { return idx >= 0 && model.params[idx].trainable; }

    // Launchers for JIT product kernels
    void launch_prod_fwd(int t, int N) {
        const LayerFT& L = model.layers[t];
        LayerActFT& A = acts[t];
        const ProdFTKernels* pk = prod_k[t];
        int C = L.C_msg;
        const float* Dp = (L.kind == 2 || L.kind == 3) ? A.D : nullptr;
        const float* w = pval(L.p_prod_w);
        int64_t ws = L.prod_species ? (int64_t)L.prod_segw * C : 0;
        const int* sp = bg.d_species;
        const float* ro_null = nullptr;
        double* en_null = nullptr;
        dim3 grd(N, (C + 127) / 128), blk(128);
        if (L.lmax_out == 0) {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp, &A.y[0], &ro_null, &en_null};
            FT_CUDA_CHECK(loup::jit::launch(pk->fwd, grd, blk, args, 0, stream));
        } else if (L.lmax_out == 1) {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp, &A.y[0], &A.y[1], &ro_null, &en_null};
            FT_CUDA_CHECK(loup::jit::launch(pk->fwd, grd, blk, args, 0, stream));
        } else {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp, &A.y[0], &A.y[1], &A.y[2], &ro_null, &en_null};
            FT_CUDA_CHECK(loup::jit::launch(pk->fwd, grd, blk, args, 0, stream));
        }
    }

    void launch_prod_bwd(int t, int N, float* const gin[3], float* dm[4], float* dD_out) {
        const LayerFT& L = model.layers[t];
        LayerActFT& A = acts[t];
        const ProdFTKernels* pk = prod_k[t];
        int C = L.C_msg;
        const float* Dp = (L.kind == 2 || L.kind == 3) ? A.D : nullptr;
        const float* w = pval(L.p_prod_w);
        int64_t ws = L.prod_species ? (int64_t)L.prod_segw * C : 0;
        const int* sp = bg.d_species;
        const float* gseed_null = nullptr;
        float* g0 = gin[0]; float* g1 = gin[1]; float* g2 = gin[2];
        dim3 grd(N, (C + 127) / 128), blk(128);
        if (L.lmax_out == 0) {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp, &g0, &dm[0], &dm[1], &dm[2], &dm[3], &dD_out, &gseed_null};
            FT_CUDA_CHECK(loup::jit::launch(pk->bwd, grd, blk, args, 0, stream));
        } else if (L.lmax_out == 1) {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp, &g0, &g1, &dm[0], &dm[1], &dm[2], &dm[3], &dD_out, &gseed_null};
            FT_CUDA_CHECK(loup::jit::launch(pk->bwd, grd, blk, args, 0, stream));
        } else {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp, &g0, &g1, &g2, &dm[0], &dm[1], &dm[2], &dm[3], &dD_out, &gseed_null};
            FT_CUDA_CHECK(loup::jit::launch(pk->bwd, grd, blk, args, 0, stream));
        }
    }

    void launch_prod_gradw(int t, int N) {
        const LayerFT& L = model.layers[t];
        if (!ptrain(L.p_prod_w)) return;
        LayerActFT& A = acts[t];
        const ProdFTKernels* pk = prod_k[t];
        int C = L.C_msg;
        const float* Dp = (L.kind == 2 || L.kind == 3) ? A.D : nullptr;
        int64_t ws = L.prod_species ? (int64_t)L.prod_segw * C : 0;
        const int* sp = bg.d_species;
        float* gw = pgrad(L.p_prod_w);
        dim3 grd(N, (C + 127) / 128), blk(128);
        if (L.lmax_out == 0) {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &ws, &sp, &A.bar_y[0], &gw};
            FT_CUDA_CHECK(loup::jit::launch(pk->gradw, grd, blk, args, 0, stream));
        } else if (L.lmax_out == 1) {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &ws, &sp, &A.bar_y[0], &A.bar_y[1], &gw};
            FT_CUDA_CHECK(loup::jit::launch(pk->gradw, grd, blk, args, 0, stream));
        } else {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &ws, &sp, &A.bar_y[0], &A.bar_y[1], &A.bar_y[2], &gw};
            FT_CUDA_CHECK(loup::jit::launch(pk->gradw, grd, blk, args, 0, stream));
        }
    }

    void launch_prod_bwd2(int t, int N) {
        const LayerFT& L = model.layers[t];
        LayerActFT& A = acts[t];
        const ProdFTKernels* pk = prod_k[t];
        int C = L.C_msg;
        const float* Dp = (L.kind == 2 || L.kind == 3) ? A.D : nullptr;
        const float* tdD = (L.kind == 2 || L.kind == 3) ? A.tan_D : nullptr;
        float* bD = (L.kind == 2 || L.kind == 3) ? A.bar_D : nullptr;
        const float* w = pval(L.p_prod_w);
        float* gw = ptrain(L.p_prod_w) ? pgrad(L.p_prod_w) : nullptr;
        int64_t ws = L.prod_species ? (int64_t)L.prod_segw * C : 0;
        const int* sp = bg.d_species;
        dim3 grd(N, (C + 127) / 128), blk(128);
        if (L.lmax_out == 0) {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp,
                            &A.dy[0], &A.tan_msgf[0], &A.tan_msgf[1], &A.tan_msgf[2], &A.tan_msgf[3], &tdD,
                            &A.tan_y[0], &A.bar_msgf[0], &A.bar_msgf[1], &A.bar_msgf[2], &A.bar_msgf[3], &bD, &gw};
            FT_CUDA_CHECK(loup::jit::launch(pk->bwd2, grd, blk, args, 0, stream));
        } else if (L.lmax_out == 1) {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp,
                            &A.dy[0], &A.dy[1], &A.tan_msgf[0], &A.tan_msgf[1], &A.tan_msgf[2], &A.tan_msgf[3], &tdD,
                            &A.tan_y[0], &A.tan_y[1], &A.bar_msgf[0], &A.bar_msgf[1], &A.bar_msgf[2], &A.bar_msgf[3], &bD, &gw};
            FT_CUDA_CHECK(loup::jit::launch(pk->bwd2, grd, blk, args, 0, stream));
        } else {
            void* args[] = {&N, &C, &A.msgf[0], &A.msgf[1], &A.msgf[2], &A.msgf[3], &Dp, &w, &ws, &sp,
                            &A.dy[0], &A.dy[1], &A.dy[2], &A.tan_msgf[0], &A.tan_msgf[1], &A.tan_msgf[2], &A.tan_msgf[3], &tdD,
                            &A.tan_y[0], &A.tan_y[1], &A.tan_y[2], &A.bar_msgf[0], &A.bar_msgf[1], &A.bar_msgf[2], &A.bar_msgf[3], &bD, &gw};
            FT_CUDA_CHECK(loup::jit::launch(pk->bwd2, grd, blk, args, 0, stream));
        }
    }

    // ----------------------------------------------------------------------- PASS 1 (Forward) + PASS 2 (1st-order Force Backward)
    void forward_and_force_backward() {
        const int N = bg.N, E = bg.E, G = bg.G;
        FT_CUDA_CHECK(cudaMemsetAsync(d_E_pred, 0, (size_t)G * sizeof(double), stream));
        FT_CUDA_CHECK(cudaMemsetAsync(d_F_pred, 0, (size_t)3 * N * sizeof(float), stream));
        FT_CUDA_CHECK(cudaMemsetAsync(d_edge_dvec, 0, (size_t)3 * E * sizeof(float), stream));

        // E0 energy
        add_e0_kernel<<<(N + 255) / 256, 256, 0, stream>>>(N, bg.d_species, bg.d_atom_graph, model.d_e0, d_E_pred);
        // Embedding gather -> d_h0 [N, C0]
        gather_emb_fwd_kernel<<<((int64_t)N * model.C0 + 255) / 256, 256, 0, stream>>>(
            N, model.C0, bg.d_species, pval(model.p_embedding), d_h0);

        // Frozen ZBL pair contribution
        if (model.zbl.enabled && E > 0) {
            ft_zbl_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
                E, model.S, model.zbl, bg.d_senders, bg.d_receivers, bg.d_vec_len,
                bg.d_species, bg.d_atom_graph, d_E_pred, d_edge_dvec);
        }

        // Zero dhout before forward readouts seed it
        for (int t = 0; t < model.n_layers; ++t) {
            const LayerFT& L = model.layers[t];
            LayerActFT& A = acts[t];
            for (int l = 0; l <= L.lmax_out; ++l)
                FT_CUDA_CHECK(cudaMemsetAsync(A.dhout[l], 0, (size_t)N * dimL(l) * L.C_out * sizeof(float), stream));
            if (L.kind >= 2) {
                FT_CUDA_CHECK(cudaMemsetAsync(A.D, 0, (size_t)N * sizeof(float), stream));
                FT_CUDA_CHECK(cudaMemsetAsync(A.dD, 0, (size_t)N * sizeof(float), stream));
            }
        }

        // ---- PASS 1: Forward t = 0 .. n_layers-1 ----
        for (int t = 0; t < model.n_layers; ++t) {
            const LayerFT& L = model.layers[t];
            LayerActFT& A = acts[t];
            float* h_in[3] = {
                t == 0 ? d_h0 : acts[t - 1].hout[0],
                t == 0 ? nullptr : (L.lmax_in >= 1 ? acts[t - 1].hout[1] : nullptr),
                t == 0 ? nullptr : (L.lmax_in >= 2 ? acts[t - 1].hout[2] : nullptr),
            };

            // 1) linear_up: x[l] = h_in[l] @ W_up[l] (needed when !first_hidden, or kind==4 for W_res)
            if (!L.first_hidden || L.kind == 4) {
                for (int l = 0; l <= L.lmax_x; ++l)
                    gemm_nn(N * dimL(l), L.C_x, L.C_in, h_in[l], pval(L.p_W_up[l]), A.x[l], 0.0f);
            }

            // 2) conv -> mid (or first_hidden -> S0) + D, then W_lin / first_C0 -> lin
            if (L.first_hidden) {
                const int K = model.S * L.Jp;
                for (int l = 0; l < 4; ++l)
                    FT_CUDA_CHECK(cudaMemsetAsync(A.S0[l], 0, (size_t)N * dimL(l) * K * sizeof(float), stream));
                if (E > 0) {
                    const int blk = std::min(256, std::max(32, ((L.Jp + 31) / 32) * 32));
                    ft_first_fwd_kernel<<<E, blk, 0, stream>>>(
                        E, model.S, L.intervals, L.J, L.Jp, L.grid, model.sh_perm, L.pair_sym,
                        bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline,
                        L.kind >= 2 ? 1 : 0, A.S0[0], A.S0[1], A.S0[2], A.S0[3], L.kind >= 2 ? A.D : nullptr);
                }
                for (int l = 0; l < 4; ++l)
                    gemm_nn(N * dimL(l), L.lin_cols[l], K, A.S0[l], pval(L.p_first_C0[l]), A.lin[l], 0.0f);
            } else {
                for (int l = 0; l < 4; ++l)
                    FT_CUDA_CHECK(cudaMemsetAsync(A.mid[l], 0, (size_t)N * dimL(l) * L.n_l3[l] * L.C_x * sizeof(float), stream));
                if (E > 0) {
                    const int blk = std::min(256, std::max(32, ((L.C_x + 31) / 32) * 32));
                    if (L.lmax_x == 0)
                        ft_gconv_fwd_kernel<0><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], nullptr, nullptr, A.mid[0], A.mid[1], A.mid[2], A.mid[3], L.kind >= 2 ? A.D : nullptr);
                    else if (L.lmax_x == 1)
                        ft_gconv_fwd_kernel<1><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], A.x[1], nullptr, A.mid[0], A.mid[1], A.mid[2], A.mid[3], L.kind >= 2 ? A.D : nullptr);
                    else
                        ft_gconv_fwd_kernel<2><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], A.x[1], A.x[2], A.mid[0], A.mid[1], A.mid[2], A.mid[3], L.kind >= 2 ? A.D : nullptr);
                }
                for (int l = 0; l < 4; ++l)
                    gemm_nn(N * dimL(l), L.lin_cols[l], L.n_l3[l] * L.C_x, A.mid[l], pval(L.p_W_lin[l]), A.lin[l], 0.0f);
            }

            // 3) message transform: lin -> msgf
            if (L.kind == 0 || L.kind == 2) {
                for (int l = 0; l < 4; ++l)
                    species_mm_fwd(N, dimL(l), L.C_msg, L.C_msg, A.lin[l], pval(L.p_W_skip_msg[l]), A.msgf[l], 0.0f);
            } else if (L.kind == 1 || L.kind == 3) {
                for (int l = 0; l < 4; ++l)
                    FT_CUDA_CHECK(cudaMemcpyAsync(A.msgf[l], A.lin[l], (size_t)N * dimL(l) * L.C_msg * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, stream));
            } else {  // kind == 4
                for (int l = 0; l <= L.lmax_x; ++l)
                    gemm_nn(N * dimL(l), L.lin_cols[l], L.C_x, A.x[l], pval(L.p_W_res[l]), A.res[l], 0.0f);
                dim3 blk(std::min(256, L.C_msg));
                dim3 grd(N, (L.C_msg + blk.x - 1) / blk.x);
                ft_gate_fwd_kernel<<<grd, blk, 0, stream>>>(
                    N, L.C_msg, L.lmax_x, A.D, L.alpha, L.beta, L.gate_cs, L.gate_cg,
                    A.lin[0], A.lin[1], A.lin[2], A.lin[3],
                    A.res[0], L.lmax_x >= 1 ? A.res[1] : nullptr, L.lmax_x >= 2 ? A.res[2] : nullptr,
                    A.gout[0], A.gout[1], A.gout[2], A.gout[3]);
                for (int l = 0; l < 4; ++l)
                    gemm_nn(N * dimL(l), L.C_msg, L.C_msg, A.gout[l], pval(L.p_W_2[l]), A.msgf[l], 0.0f);
            }

            // 4) symmetric contraction product: msgf (+ D for kind 2/3) -> y
            launch_prod_fwd(t, N);

            // 5) post-product W_p + skip W_sc -> hout
            for (int l = 0; l <= L.lmax_out; ++l) {
                gemm_nn(N * dimL(l), L.C_out, L.C_out, A.y[l], pval(L.p_W_p[l]), A.hout[l], 0.0f);
                if (L.sc_has[l]) {
                    if (L.sc_species)
                        species_mm_fwd(N, dimL(l), L.C_in, L.C_out, h_in[l], pval(L.p_W_sc[l]), A.hout[l], 1.0f);
                    else
                        gemm_nn(N * dimL(l), L.C_out, L.C_in, h_in[l], pval(L.p_W_sc[l]), A.hout[l], 1.0f);
                }
            }

            // 6) readout -> graph_E & seed dhout[0]
            if (L.readout == 0) {
                const int blk = std::min(256, std::max(32, ((L.C_out + 31) / 32) * 32));
                ft_ro_linear_fwd_bwd_kernel<<<N, blk, 0, stream>>>(
                    N, L.C_out, bg.d_atom_graph, A.hout[0], pval(L.p_ro_w), A.dhout[0], d_E_pred);
            } else if (L.readout == 1) {
                gemm_nn(N, L.ro_H, L.C_out, A.hout[0], pval(L.p_ro_W1), A.hid, 0.0f);
                ft_ro_mlp_fwd_bwd_kernel<<<((int64_t)N * L.ro_H + 255) / 256, 256, 0, stream>>>(
                    N, L.ro_H, L.ro_act_c, bg.d_atom_graph, A.hid, pval(L.p_ro_b1), pval(L.p_ro_W2),
                    A.pre1, A.act1, A.dhid1, d_E_pred, 1);
                gemm_nt(N, L.C_out, L.ro_H, A.dhid1, pval(L.p_ro_W1), A.dhout[0], 1.0f);
            } else if (L.readout == 2) {
                const int H = L.ro_H;
                gemm_nn(N, H, L.C_out, A.hout[0], pval(L.p_ro_W1), A.hid, 0.0f);
                ft_ro_mlp_fwd_bwd_kernel<<<((int64_t)N * H + 255) / 256, 256, 0, stream>>>(
                    N, H, L.ro_act_c, bg.d_atom_graph, A.hid, pval(L.p_ro_b1), nullptr,
                    A.pre1, A.act1, nullptr, nullptr, 0);
                gemm_nn(N, H, H, A.act1, pval(L.p_ro_Wm), A.hid, 0.0f);  // reuse A.hid for pre2_raw
                ft_ro_mlp_fwd_bwd_kernel<<<((int64_t)N * H + 255) / 256, 256, 0, stream>>>(
                    N, H, L.ro_act_c, bg.d_atom_graph, A.hid, pval(L.p_ro_bm), pval(L.p_ro_W2),
                    A.pre2, A.act2, A.dhid2, d_E_pred, 1);
                // dhid1 = (dhid2 @ Wm^T) * c * dsilu(pre1)
                gemm_nt(N, H, H, A.dhid2, pval(L.p_ro_Wm), A.hid, 0.0f);  // A.hid now holds dh_mid = dhid2 @ Wm^T!
                ft_ro_act_mul_kernel<<<((int64_t)N * H + 255) / 256, 256, 0, stream>>>(
                    (int64_t)N * H, L.ro_act_c, A.pre1, A.hid, A.dhid1);
                gemm_nt(N, L.C_out, H, A.dhid1, pval(L.p_ro_W1), A.dhout[0], 1.0f);
            }
        }

        // ---- Optional PolarLR (POLAR-1-S/M/L): exact E_lr, F_lr, and dh_lr[t][l] per frame ----
        if (polar_lr && bg.d_pos64 && !bg.h_cells.empty()) {
            FT_CUDA_CHECK(cudaMemsetAsync(d_F_lr, 0, (size_t)3 * N * sizeof(double), stream));
            for (int t = 0; t < model.n_layers; ++t) {
                const LayerFT& L = model.layers[t];
                for (int l = 0; l <= L.lmax_out; ++l)
                    FT_CUDA_CHECK(cudaMemsetAsync(dh_lr[t][l], 0, (size_t)N * dimL(l) * L.C_out * sizeof(float), stream));
            }
            auto noop = []() {};
            auto noop_i = [](int) {};
            auto gemm_cb = [&](bool transB, int M, int Nc, int Kc, float alpha, const float* A, int lda,
                               const float* B, int ldb, float beta, float* C_out, int ldc) {
                FT_CUBLAS_CHECK(cublasSgemm(cublas, transB ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                                            Nc, M, Kc, &alpha, B, ldb, A, lda, &beta, C_out, ldc));
            };
            int a0 = 0;
            for (int g = 0; g < G; ++g) {
                const int Ng = bg.h_graph_natoms[g];
                polar_lr->set_cell(bg.h_cells.data() + 9 * g);
                if (Ng != polar_alloc_N) {
                    polar_lr->alloc_system(Ng);
                    polar_alloc_N = Ng;
                }
                std::vector<std::vector<float*>> h_sub(model.n_layers), dh_sub(model.n_layers);
                for (int t = 0; t < model.n_layers; ++t) {
                    const LayerFT& L = model.layers[t];
                    h_sub[t].resize(L.lmax_out + 1);
                    dh_sub[t].resize(L.lmax_out + 1);
                    for (int l = 0; l <= L.lmax_out; ++l) {
                        const int64_t off = (int64_t)a0 * dimL(l) * L.C_out;
                        h_sub[t][l] = acts[t].hout[l] + off;
                        dh_sub[t][l] = dh_lr[t][l] + off;
                    }
                }
                polar_lr->record(stream, Ng, gemm_cb, noop, noop_i, noop,
                                 bg.d_species + a0, bg.d_pos64 + 3 * a0,
                                 h_sub, dh_sub, d_E_pred + g, d_F_lr + 3 * a0, 0, nullptr, nullptr);
                a0 += Ng;
            }
            const float one = 1.0f;
            for (int t = 0; t < model.n_layers; ++t) {
                const LayerFT& L = model.layers[t];
                for (int l = 0; l <= L.lmax_out; ++l)
                    FT_CUBLAS_CHECK(cublasSaxpy(cublas, N * dimL(l) * L.C_out, &one, dh_lr[t][l], 1, acts[t].dhout[l], 1));
            }
            add_f64_to_f32_kernel<<<(3 * N + 255) / 256, 256, 0, stream>>>(3 * N, d_F_lr, d_F_pred);
        }

        // ---- PASS 2: 1st-order Backward t = n_layers-1 .. 0 -> edge_dvec -> F_pred ----
        for (int t = model.n_layers - 1; t >= 0; --t) {
            const LayerFT& L = model.layers[t];
            LayerActFT& A = acts[t];
            float* dh_in[3] = {
                t == 0 ? nullptr : acts[t - 1].dhout[0],
                t == 0 ? nullptr : (L.lmax_in >= 1 ? acts[t - 1].dhout[1] : nullptr),
                t == 0 ? nullptr : (L.lmax_in >= 2 ? acts[t - 1].dhout[2] : nullptr),
            };

            // 1) W_p^T -> dy, W_sc^T -> dh_in
            for (int l = 0; l <= L.lmax_out; ++l) {
                gemm_nt(N * dimL(l), L.C_out, L.C_out, A.dhout[l], pval(L.p_W_p[l]), A.dy[l], 0.0f);
                if (L.sc_has[l] && t > 0) {
                    if (L.sc_species)
                        species_mm_bwd_x(N, dimL(l), L.C_in, L.C_out, A.dhout[l], pval(L.p_W_sc[l]), dh_in[l], 1.0f);
                    else
                        gemm_nt(N * dimL(l), L.C_in, L.C_out, A.dhout[l], pval(L.p_W_sc[l]), dh_in[l], 1.0f);
                }
            }

            // 2) product backward: dy -> dmsgf (+ dD for kind 2/3)
            launch_prod_bwd(t, N, A.dy, A.dmsgf, (L.kind == 2 || L.kind == 3) ? A.dD : nullptr);

            // 3) message transform backward: dmsgf -> dlin (+ dpre, dD for kind 4)
            if (L.kind == 0 || L.kind == 2) {
                for (int l = 0; l < 4; ++l)
                    species_mm_bwd_x(N, dimL(l), L.C_msg, L.C_msg, A.dmsgf[l], pval(L.p_W_skip_msg[l]), A.dlin[l], 0.0f);
            } else if (L.kind == 1 || L.kind == 3) {
                for (int l = 0; l < 4; ++l)
                    FT_CUDA_CHECK(cudaMemcpyAsync(A.dlin[l], A.dmsgf[l], (size_t)N * dimL(l) * L.C_msg * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, stream));
            } else {  // kind == 4
                for (int l = 0; l < 4; ++l)
                    gemm_nt(N * dimL(l), L.C_msg, L.C_msg, A.dmsgf[l], pval(L.p_W_2[l]), A.dgout[l], 0.0f);
                dim3 blk(std::min(256, L.C_msg));
                dim3 grd(N, (L.C_msg + blk.x - 1) / blk.x);
                ft_gate_bwd_kernel<<<grd, blk, 0, stream>>>(
                    N, L.C_msg, L.lmax_x, A.D, L.alpha, L.beta, L.gate_cs, L.gate_cg,
                    A.lin[0], A.lin[1], A.lin[2], A.lin[3],
                    A.res[0], L.lmax_x >= 1 ? A.res[1] : nullptr, L.lmax_x >= 2 ? A.res[2] : nullptr,
                    A.dgout[0], A.dgout[1], A.dgout[2], A.dgout[3],
                    A.dpre[0], L.lmax_x >= 1 ? A.dpre[1] : nullptr, L.lmax_x >= 2 ? A.dpre[2] : nullptr,
                    A.dlin[0], A.dlin[1], A.dlin[2], A.dlin[3], A.dD);
            }

            // 4) W_lin^T / first_C0^T -> dmid / dS0, then edge_dvec + dx
            if (L.first_hidden) {
                const int K = model.S * L.Jp;
                for (int l = 0; l < 4; ++l)
                    gemm_nt(N * dimL(l), K, L.lin_cols[l], A.dlin[l], pval(L.p_first_C0[l]), A.dS0[l], 0.0f);
                if (E > 0) {
                    const int blk = std::min(256, std::max(32, ((L.Jp + 31) / 32) * 32));
                    ft_first_bwd_kernel<<<E, blk, 0, stream>>>(
                        E, model.S, L.intervals, L.J, L.Jp, L.grid, model.sh_perm, L.pair_sym,
                        bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                        A.dS0[0], A.dS0[1], A.dS0[2], A.dS0[3], L.kind >= 2 ? A.dD : nullptr, d_edge_dvec);
                }
            } else {
                for (int l = 0; l < 4; ++l)
                    gemm_nt(N * dimL(l), L.n_l3[l] * L.C_x, L.lin_cols[l], A.dlin[l], pval(L.p_W_lin[l]), A.dmid[l], 0.0f);
                for (int l = 0; l <= L.lmax_x; ++l)
                    FT_CUDA_CHECK(cudaMemsetAsync(A.dx[l], 0, (size_t)N * dimL(l) * L.C_x * sizeof(float), stream));
                if (L.kind == 4) {
                    for (int l = 0; l <= L.lmax_x; ++l)
                        gemm_nt(N * dimL(l), L.C_x, L.lin_cols[l], A.dpre[l], pval(L.p_W_res[l]), A.dx[l], 1.0f);
                }
                if (E > 0) {
                    const int blk = std::min(256, std::max(32, ((L.C_x + 31) / 32) * 32));
                    float* dx0 = t > 0 ? A.dx[0] : nullptr;
                    float* dx1 = (t > 0 && L.lmax_x >= 1) ? A.dx[1] : nullptr;
                    float* dx2 = (t > 0 && L.lmax_x >= 2) ? A.dx[2] : nullptr;
                    if (L.lmax_x == 0)
                        ft_gconv_bwd_kernel<0><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], nullptr, nullptr, A.dmid[0], A.dmid[1], A.dmid[2], A.dmid[3],
                            L.kind >= 2 ? A.dD : nullptr, dx0, nullptr, nullptr, d_edge_dvec);
                    else if (L.lmax_x == 1)
                        ft_gconv_bwd_kernel<1><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], A.x[1], nullptr, A.dmid[0], A.dmid[1], A.dmid[2], A.dmid[3],
                            L.kind >= 2 ? A.dD : nullptr, dx0, dx1, nullptr, d_edge_dvec);
                    else
                        ft_gconv_bwd_kernel<2><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], A.x[1], A.x[2], A.dmid[0], A.dmid[1], A.dmid[2], A.dmid[3],
                            L.kind >= 2 ? A.dD : nullptr, dx0, dx1, dx2, d_edge_dvec);
                }
                if (t > 0) {
                    for (int l = 0; l <= L.lmax_x; ++l)
                        gemm_nt(N * dimL(l), L.C_in, L.C_x, A.dx[l], pval(L.p_W_up[l]), dh_in[l], 1.0f);
                }
            }
        }

        // Scatter edge_dvec -> atomic forces F_pred
        if (E > 0) {
            scatter_forces_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
                E, bg.d_senders, bg.d_receivers, d_edge_dvec, d_F_pred);
        }
        if (want_stress) compute_stress();
    }

    // Per-frame stress sigma = (1/V) sym(sum_e dE/dv_e (x) v_e) from the force pass's edge gradients (network and
    // frozen ZBL). PolarLR's k-space energy has no edge form here, so stress is refused for long-range models.
    bool want_stress = false;
    void require_stress_ok() const {
        if (model.has_lr)
            throw std::runtime_error("mace_ft: stress is not supported for long-range (PolarLR) models; "
                                     "train them without a stress loss (w_s = 0, no stress output)");
    }
    void compute_stress() {
        require_stress_ok();
        if (bg.G <= 0) return;
        virial_per_graph_kernel<<<bg.G, 256, 0, stream>>>(bg.d_graph_eoff, bg.d_vec_len, d_edge_dvec, bg.d_inv_vol,
                                                          d_S_pred);
        FT_CUDA_CHECK(cudaGetLastError());
    }

    // ----------------------------------------------------------------------- PASS 3 (Exact Double-Backprop: Phase 3a UP + Phase 3b DOWN)
    void double_backward(bool force_loss_on, bool stress_loss_on = false) {
        const int N = bg.N, E = bg.E;
        // Force and stress losses both act on the edge gradients edge_dvec = dE/dv_e. Their adjoints seed
        // bar_edge_dvec (force: gathered from bar_F; stress: bar_W v_e), which phase 3a propagates; from here on
        // has_force_loss means "an edge-gradient loss is on".
        const bool has_force_loss = force_loss_on || stress_loss_on;

        // Zero all bar_* and tan_* accumulators
        FT_CUDA_CHECK(cudaMemsetAsync(d_bar_h0, 0, (size_t)N * model.C0 * sizeof(float), stream));
        for (int t = 0; t < model.n_layers; ++t) {
            const LayerFT& L = model.layers[t];
            LayerActFT& A = acts[t];
            for (int l = 0; l <= L.lmax_x; ++l) {
                const size_t sz = (size_t)N * dimL(l) * L.C_x * sizeof(float);
                FT_CUDA_CHECK(cudaMemsetAsync(A.bar_x[l], 0, sz, stream));
                FT_CUDA_CHECK(cudaMemsetAsync(A.tan_x[l], 0, sz, stream));
            }
            if (L.first_hidden) {
                const size_t sz = (size_t)N * model.S * L.Jp * sizeof(float);
                for (int l = 0; l < 4; ++l) {
                    FT_CUDA_CHECK(cudaMemsetAsync(A.bar_S0[l], 0, dimL(l) * sz, stream));
                    FT_CUDA_CHECK(cudaMemsetAsync(A.tan_S0[l], 0, dimL(l) * sz, stream));
                }
            } else {
                for (int l = 0; l < 4; ++l) {
                    const size_t sz = (size_t)N * dimL(l) * L.n_l3[l] * L.C_x * sizeof(float);
                    FT_CUDA_CHECK(cudaMemsetAsync(A.bar_mid[l], 0, sz, stream));
                    FT_CUDA_CHECK(cudaMemsetAsync(A.tan_mid[l], 0, sz, stream));
                }
            }
            if (L.kind >= 2) {
                FT_CUDA_CHECK(cudaMemsetAsync(A.bar_D, 0, (size_t)N * sizeof(float), stream));
                FT_CUDA_CHECK(cudaMemsetAsync(A.tan_D, 0, (size_t)N * sizeof(float), stream));
            }
            for (int l = 0; l < 4; ++l) {
                const size_t sz = (size_t)N * dimL(l) * L.lin_cols[l] * sizeof(float);
                FT_CUDA_CHECK(cudaMemsetAsync(A.bar_lin[l], 0, sz, stream));
                FT_CUDA_CHECK(cudaMemsetAsync(A.tan_lin[l], 0, sz, stream));
            }
            if (L.kind == 4) {
                for (int l = 0; l <= L.lmax_x; ++l) {
                    const size_t sz = (size_t)N * dimL(l) * L.lin_cols[l] * sizeof(float);
                    FT_CUDA_CHECK(cudaMemsetAsync(A.bar_res[l], 0, sz, stream));
                    FT_CUDA_CHECK(cudaMemsetAsync(A.tan_pre[l], 0, sz, stream));
                }
                for (int l = 0; l < 4; ++l) {
                    const size_t sz = (size_t)N * dimL(l) * L.C_msg * sizeof(float);
                    FT_CUDA_CHECK(cudaMemsetAsync(A.bar_gout[l], 0, sz, stream));
                    FT_CUDA_CHECK(cudaMemsetAsync(A.tan_gout[l], 0, sz, stream));
                }
            }
            for (int l = 0; l < 4; ++l) {
                const size_t sz = (size_t)N * dimL(l) * L.C_msg * sizeof(float);
                FT_CUDA_CHECK(cudaMemsetAsync(A.bar_msgf[l], 0, sz, stream));
                FT_CUDA_CHECK(cudaMemsetAsync(A.tan_msgf[l], 0, sz, stream));
            }
            for (int l = 0; l <= L.lmax_out; ++l) {
                const size_t sz = (size_t)N * dimL(l) * L.C_out * sizeof(float);
                FT_CUDA_CHECK(cudaMemsetAsync(A.bar_y[l], 0, sz, stream));
                FT_CUDA_CHECK(cudaMemsetAsync(A.tan_y[l], 0, sz, stream));
                FT_CUDA_CHECK(cudaMemsetAsync(A.bar_hout[l], 0, sz, stream));
                FT_CUDA_CHECK(cudaMemsetAsync(A.tan_hout[l], 0, sz, stream));
            }
            if (L.readout >= 1) {
                FT_CUDA_CHECK(cudaMemsetAsync(A.tan_dhid1, 0, (size_t)N * L.ro_H * sizeof(float), stream));
                if (L.readout == 2)
                    FT_CUDA_CHECK(cudaMemsetAsync(A.tan_dhid2, 0, (size_t)N * L.ro_H * sizeof(float), stream));
            }
        }

        // ---- PHASE 3a (UP: t = 0 .. n_layers-1): Reverse of Pass 2 (force loss) ----
        if (has_force_loss && E > 0) {
            if (force_loss_on)
                gather_bar_edge_dvec_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
                    E, bg.d_senders, bg.d_receivers, d_bar_F, d_bar_edge_dvec);
            else
                FT_CUDA_CHECK(cudaMemsetAsync(d_bar_edge_dvec, 0, (size_t)3 * E * sizeof(float), stream));
            if (stress_loss_on)
                add_stress_bar_edge_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
                    E, bg.d_receivers, bg.d_atom_graph, bg.d_vec_len, d_bar_W, d_bar_edge_dvec);

            for (int t = 0; t < model.n_layers; ++t) {
                const LayerFT& L = model.layers[t];
                LayerActFT& A = acts[t];
                float* tan_hin[3] = {
                    t == 0 ? nullptr : acts[t - 1].tan_hout[0],
                    t == 0 ? nullptr : (L.lmax_in >= 1 ? acts[t - 1].tan_hout[1] : nullptr),
                    t == 0 ? nullptr : (L.lmax_in >= 2 ? acts[t - 1].tan_hout[2] : nullptr),
                };

                // 1) Reverse of W_up^T + gconv_bwd + W_lin^T (or first_bwd + first_C0^T)
                if (L.first_hidden) {
                    const int K = model.S * L.Jp;
                    const int blk = std::min(256, std::max(32, ((L.Jp + 31) / 32) * 32));
                    ft_first_bwd2_kernel<<<E, blk, 0, stream>>>(
                        E, model.S, L.intervals, L.J, L.Jp, L.grid, model.sh_perm, L.pair_sym,
                        bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                        d_bar_edge_dvec, A.tan_S0[0], A.tan_S0[1], A.tan_S0[2], A.tan_S0[3],
                        L.kind >= 2 ? A.tan_D : nullptr);
                    for (int l = 0; l < 4; ++l) {
                        gemm_nn(N * dimL(l), L.lin_cols[l], K, A.tan_S0[l], pval(L.p_first_C0[l]), A.tan_lin[l], 1.0f);
                        if (ptrain(L.p_first_C0[l]))
                            gemm_tn(K, L.lin_cols[l], N * dimL(l), A.tan_S0[l], A.dlin[l], pgrad(L.p_first_C0[l]), 1.0f);
                    }
                } else {
                    // Reverse of dh_in += dx @ W_up^T (for t > 0)
                    if (t > 0) {
                        for (int l = 0; l <= L.lmax_x; ++l) {
                            gemm_nn(N * dimL(l), L.C_x, L.C_in, tan_hin[l], pval(L.p_W_up[l]), A.tan_x[l], 1.0f);
                            if (ptrain(L.p_W_up[l]))
                                gemm_tn(L.C_in, L.C_x, N * dimL(l), tan_hin[l], A.dx[l], pgrad(L.p_W_up[l]), 1.0f);
                        }
                    }
                    // Reverse of dx += dpre @ W_res^T (for kind == 4)
                    if (L.kind == 4) {
                        for (int l = 0; l <= L.lmax_x; ++l) {
                            gemm_nn(N * dimL(l), L.lin_cols[l], L.C_x, A.tan_x[l], pval(L.p_W_res[l]), A.tan_pre[l], 1.0f);
                            if (ptrain(L.p_W_res[l]))
                                gemm_tn(L.C_x, L.lin_cols[l], N * dimL(l), A.tan_x[l], A.dpre[l], pgrad(L.p_W_res[l]), 1.0f);
                        }
                    }
                    // Reverse of gconv_bwd -> tan_mid, tan_D, and force-loss part of bar_x!
                    const int blk = std::min(256, std::max(32, ((L.C_x + 31) / 32) * 32));
                    if (L.lmax_x == 0)
                        ft_gconv_bwd2_kernel<0><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], nullptr, nullptr, A.tan_x[0], nullptr, nullptr,
                            A.dmid[0], A.dmid[1], A.dmid[2], A.dmid[3],
                            nullptr, nullptr, nullptr, nullptr, d_bar_edge_dvec,
                            A.tan_mid[0], A.tan_mid[1], A.tan_mid[2], A.tan_mid[3],
                            A.bar_x[0], nullptr, nullptr, L.kind >= 2 ? A.tan_D : nullptr);
                    else if (L.lmax_x == 1)
                        ft_gconv_bwd2_kernel<1><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], A.x[1], nullptr, A.tan_x[0], A.tan_x[1], nullptr,
                            A.dmid[0], A.dmid[1], A.dmid[2], A.dmid[3],
                            nullptr, nullptr, nullptr, nullptr, d_bar_edge_dvec,
                            A.tan_mid[0], A.tan_mid[1], A.tan_mid[2], A.tan_mid[3],
                            A.bar_x[0], A.bar_x[1], nullptr, L.kind >= 2 ? A.tan_D : nullptr);
                    else
                        ft_gconv_bwd2_kernel<2><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, L.kind >= 2 ? 1 : 0,
                            A.x[0], A.x[1], A.x[2], A.tan_x[0], A.tan_x[1], A.tan_x[2],
                            A.dmid[0], A.dmid[1], A.dmid[2], A.dmid[3],
                            nullptr, nullptr, nullptr, nullptr, d_bar_edge_dvec,
                            A.tan_mid[0], A.tan_mid[1], A.tan_mid[2], A.tan_mid[3],
                            A.bar_x[0], A.bar_x[1], A.bar_x[2], L.kind >= 2 ? A.tan_D : nullptr);

                    // Reverse of dmid = dlin @ W_lin^T
                    for (int l = 0; l < 4; ++l) {
                        const int Kl = L.n_l3[l] * L.C_x;
                        gemm_nn(N * dimL(l), L.lin_cols[l], Kl, A.tan_mid[l], pval(L.p_W_lin[l]), A.tan_lin[l], 1.0f);
                        if (ptrain(L.p_W_lin[l]))
                            gemm_tn(Kl, L.lin_cols[l], N * dimL(l), A.tan_mid[l], A.dlin[l], pgrad(L.p_W_lin[l]), 1.0f);
                    }
                }

                // 2) Reverse of message transform backward: tan_lin (+ tan_pre, tan_D) -> tan_msgf
                if (L.kind == 0 || L.kind == 2) {
                    for (int l = 0; l < 4; ++l) {
                        species_mm_fwd(N, dimL(l), L.C_msg, L.C_msg, A.tan_lin[l], pval(L.p_W_skip_msg[l]), A.tan_msgf[l], 1.0f);
                        if (ptrain(L.p_W_skip_msg[l]))
                            species_mm_grad_w(N, dimL(l), L.C_msg, L.C_msg, A.tan_lin[l], A.dmsgf[l], pgrad(L.p_W_skip_msg[l]));
                    }
                } else if (L.kind == 1 || L.kind == 3) {
                    for (int l = 0; l < 4; ++l)
                        FT_CUDA_CHECK(cudaMemcpyAsync(A.tan_msgf[l], A.tan_lin[l], (size_t)N * dimL(l) * L.C_msg * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, stream));
                } else {  // kind == 4
                    dim3 blk(std::min(256, L.C_msg));
                    dim3 grd(N, (L.C_msg + blk.x - 1) / blk.x);
                    ft_gate_bwd2_kernel<<<grd, blk, 0, stream>>>(
                        N, L.C_msg, L.lmax_x, A.D, L.alpha, L.beta, L.gate_cs, L.gate_cg,
                        A.lin[0], A.lin[1], A.lin[2], A.lin[3],
                        A.res[0], L.lmax_x >= 1 ? A.res[1] : nullptr, L.lmax_x >= 2 ? A.res[2] : nullptr,
                        A.dgout[0], A.dgout[1], A.dgout[2], A.dgout[3],
                        nullptr, nullptr, nullptr, nullptr,
                        A.tan_pre[0], L.lmax_x >= 1 ? A.tan_pre[1] : nullptr, L.lmax_x >= 2 ? A.tan_pre[2] : nullptr,
                        A.tan_lin[0], A.tan_lin[1], A.tan_lin[2], A.tan_lin[3], A.tan_D,
                        A.tan_gout[0], A.tan_gout[1], A.tan_gout[2], A.tan_gout[3],
                        A.bar_lin[0], A.bar_lin[1], A.bar_lin[2], A.bar_lin[3],
                        A.bar_res[0], L.lmax_x >= 1 ? A.bar_res[1] : nullptr, L.lmax_x >= 2 ? A.bar_res[2] : nullptr,
                        A.bar_D);
                    // Reverse of dgout = dmsgf @ W_2^T
                    for (int l = 0; l < 4; ++l) {
                        gemm_nn(N * dimL(l), L.C_msg, L.C_msg, A.tan_gout[l], pval(L.p_W_2[l]), A.tan_msgf[l], 1.0f);
                        if (ptrain(L.p_W_2[l]))
                            gemm_tn(L.C_msg, L.C_msg, N * dimL(l), A.tan_gout[l], A.dmsgf[l], pgrad(L.p_W_2[l]), 1.0f);
                    }
                }

                // 3) Reverse of product backward (Dual-number HVP): tan_msgf (+ tan_D) -> tan_y, bar_msgf, bar_D, grad(prod_w)
                launch_prod_bwd2(t, N);

                // 4) Reverse of dy = dhout @ W_p^T and dh_in += dhout @ W_sc^T -> tan_hout
                for (int l = 0; l <= L.lmax_out; ++l) {
                    gemm_nn(N * dimL(l), L.C_out, L.C_out, A.tan_y[l], pval(L.p_W_p[l]), A.tan_hout[l], 1.0f);
                    if (ptrain(L.p_W_p[l]))
                        gemm_tn(L.C_out, L.C_out, N * dimL(l), A.tan_y[l], A.dhout[l], pgrad(L.p_W_p[l]), 1.0f);
                    if (L.sc_has[l] && t > 0) {
                        if (L.sc_species) {
                            species_mm_fwd(N, dimL(l), L.C_in, L.C_out, tan_hin[l], pval(L.p_W_sc[l]), A.tan_hout[l], 1.0f);
                            if (ptrain(L.p_W_sc[l]))
                                species_mm_grad_w(N, dimL(l), L.C_in, L.C_out, tan_hin[l], A.dhout[l], pgrad(L.p_W_sc[l]));
                        } else {
                            gemm_nn(N * dimL(l), L.C_out, L.C_in, tan_hin[l], pval(L.p_W_sc[l]), A.tan_hout[l], 1.0f);
                            if (ptrain(L.p_W_sc[l]))
                                gemm_tn(L.C_in, L.C_out, N * dimL(l), tan_hin[l], A.dhout[l], pgrad(L.p_W_sc[l]), 1.0f);
                        }
                    }
                }

                // 5) Reverse of readout 1st-bwd: tan_hout[0] -> tan_dhid1 (and grad_W1 from force loss)
                if (L.readout >= 1) {
                    gemm_nn(N, L.ro_H, L.C_out, A.tan_hout[0], pval(L.p_ro_W1), A.tan_dhid1, 1.0f);
                    if (ptrain(L.p_ro_W1))
                        gemm_tn(L.C_out, L.ro_H, N, A.tan_hout[0], A.dhid1, pgrad(L.p_ro_W1), 1.0f);
                }
            }
        }

        // ---- PHASE 3b (DOWN: t = n_layers-1 .. 0): Reverse of Pass 1 (energy loss + force-loss bar_act) ----
        if (polar_lr && !dh_lr.empty()) {
            for (int t = 0; t < model.n_layers; ++t) {
                const LayerFT& L = model.layers[t];
                for (int l = 0; l <= L.lmax_out; ++l) {
                    const int stride = dimL(l) * L.C_out;
                    add_scaled_by_barE_kernel<<<((int64_t)N * stride + 255) / 256, 256, 0, stream>>>(
                        N, stride, bg.d_atom_graph, d_bar_E, dh_lr[t][l], acts[t].bar_hout[l]);
                }
            }
        }
        for (int t = model.n_layers - 1; t >= 0; --t) {
            const LayerFT& L = model.layers[t];
            LayerActFT& A = acts[t];
            float* h_in[3] = {
                t == 0 ? d_h0 : acts[t - 1].hout[0],
                t == 0 ? nullptr : (L.lmax_in >= 1 ? acts[t - 1].hout[1] : nullptr),
                t == 0 ? nullptr : (L.lmax_in >= 2 ? acts[t - 1].hout[2] : nullptr),
            };
            float* bar_hin[3] = {
                t == 0 ? d_bar_h0 : acts[t - 1].bar_hout[0],
                t == 0 ? nullptr : (L.lmax_in >= 1 ? acts[t - 1].bar_hout[1] : nullptr),
                t == 0 ? nullptr : (L.lmax_in >= 2 ? acts[t - 1].bar_hout[2] : nullptr),
            };

            // 1) Readout bwd2 (combines bar_E AND tan_dhout/tan_dhid1!) -> bar_hout[0] & readout grad_W
            if (L.readout == 0) {
                ft_ro_linear_bwd2_kernel<<<(L.C_out + 255) / 256, 256, 0, stream>>>(
                    N, L.C_out, bg.d_atom_graph, d_bar_E, A.hout[0], pval(L.p_ro_w),
                    has_force_loss ? A.tan_hout[0] : nullptr, A.bar_hout[0],
                    ptrain(L.p_ro_w) ? pgrad(L.p_ro_w) : nullptr);
            } else if (L.readout == 1) {
                const int H = L.ro_H;
                // Reuse A.hid as bar_pre1
                ft_ro_mlp_final_bwd2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
                    N, H, L.ro_act_c, bg.d_atom_graph, d_bar_E, A.pre1, A.act1, pval(L.p_ro_W2),
                    has_force_loss ? A.tan_dhid1 : nullptr, A.hid,
                    ptrain(L.p_ro_b1) ? pgrad(L.p_ro_b1) : nullptr,
                    ptrain(L.p_ro_W2) ? pgrad(L.p_ro_W2) : nullptr);
                gemm_nt(N, L.C_out, H, A.hid, pval(L.p_ro_W1), A.bar_hout[0], 1.0f);
                if (ptrain(L.p_ro_W1))
                    gemm_tn(L.C_out, H, N, A.hout[0], A.hid, pgrad(L.p_ro_W1), 1.0f);
            } else if (L.readout == 2) {
                const int H = L.ro_H;
                // Note: A.hid currently holds dh_mid = dhid2 @ Wm^T from Pass 1!
                // Stage-1 force-loss tangent -> tan_dh_mid (put in A.tan_dhid2 temporarily) & bar_pre1 (need bar_act1 first!)
                // Wait: tan_dhid2 comes from tan_dh_mid @ Wm!
                // Step 1: tan_dh_mid = tan_dhid1 * c * dsilu(pre1) -> put in A.tan_dhid2 (Wait: we need bar_act1 too)
                // Let's do it cleanly in 2 steps:
                //   a) tan_dh_mid = tan_dhid1 * c * dsilu(pre1) -> stored in A.dhid1 (no longer needed!)
                //   b) tan_dhid2 = tan_dh_mid @ Wm; grad_Wm += tan_dh_mid^T @ dhid2
                //   c) final_bwd2(bar_E, pre2, act2, W2, tan_dhid2) -> bar_pre2 (stored in A.pre2), grad_bm, grad_W2
                //   d) bar_act1 = bar_pre2 @ Wm^T; grad_Wm += act1^T @ bar_pre2
                //   e) mid_bwd2(pre1, dh_mid=A.hid, bar_act1=A.act2, tan_dhid1) -> bar_pre1 (stored in A.pre1), grad_b1
                //   f) bar_hout[0] += bar_pre1 @ W1^T; grad_W1 += hout[0]^T @ bar_pre1
                if (has_force_loss) {
                    ft_ro_act_mul_kernel<<<((int64_t)N * H + 255) / 256, 256, 0, stream>>>(
                        (int64_t)N * H, L.ro_act_c, A.pre1, A.tan_dhid1, A.dhid1);  // A.dhid1 = tan_dh_mid
                    gemm_nn(N, H, H, A.dhid1, pval(L.p_ro_Wm), A.tan_dhid2, 0.0f);
                    if (ptrain(L.p_ro_Wm))
                        gemm_tn(H, H, N, A.dhid1, A.dhid2, pgrad(L.p_ro_Wm), 1.0f);
                }
                // Reuse A.dhid2 as bar_pre2
                ft_ro_mlp_final_bwd2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
                    N, H, L.ro_act_c, bg.d_atom_graph, d_bar_E, A.pre2, A.act2, pval(L.p_ro_W2),
                    has_force_loss ? A.tan_dhid2 : nullptr, A.dhid2,
                    ptrain(L.p_ro_bm) ? pgrad(L.p_ro_bm) : nullptr,
                    ptrain(L.p_ro_W2) ? pgrad(L.p_ro_W2) : nullptr);
                // bar_act1 -> A.act2
                gemm_nt(N, H, H, A.dhid2, pval(L.p_ro_Wm), A.act2, 0.0f);
                if (ptrain(L.p_ro_Wm))
                    gemm_tn(H, H, N, A.act1, A.dhid2, pgrad(L.p_ro_Wm), 1.0f);
                // mid_bwd2 -> bar_pre1 in A.dhid1, grad_b1
                ft_ro_mlp_mid_bwd2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
                    N, H, L.ro_act_c, A.pre1, A.hid, A.act2,
                    has_force_loss ? A.tan_dhid1 : nullptr, A.dhid1, A.tan_dhid2,
                    ptrain(L.p_ro_b1) ? pgrad(L.p_ro_b1) : nullptr);
                gemm_nt(N, L.C_out, H, A.dhid1, pval(L.p_ro_W1), A.bar_hout[0], 1.0f);
                if (ptrain(L.p_ro_W1))
                    gemm_tn(L.C_out, H, N, A.hout[0], A.dhid1, pgrad(L.p_ro_W1), 1.0f);
            }

            // 2) Reverse of hout = y @ W_p + h_in @ W_sc
            for (int l = 0; l <= L.lmax_out; ++l) {
                gemm_nt(N * dimL(l), L.C_out, L.C_out, A.bar_hout[l], pval(L.p_W_p[l]), A.bar_y[l], 1.0f);
                if (ptrain(L.p_W_p[l]))
                    gemm_tn(L.C_out, L.C_out, N * dimL(l), A.y[l], A.bar_hout[l], pgrad(L.p_W_p[l]), 1.0f);
                if (L.sc_has[l]) {
                    if (L.sc_species) {
                        species_mm_bwd_x(N, dimL(l), L.C_in, L.C_out, A.bar_hout[l], pval(L.p_W_sc[l]), bar_hin[l], 1.0f);
                        if (ptrain(L.p_W_sc[l]))
                            species_mm_grad_w(N, dimL(l), L.C_in, L.C_out, h_in[l], A.bar_hout[l], pgrad(L.p_W_sc[l]));
                    } else {
                        gemm_nt(N * dimL(l), L.C_in, L.C_out, A.bar_hout[l], pval(L.p_W_sc[l]), bar_hin[l], 1.0f);
                        if (ptrain(L.p_W_sc[l]))
                            gemm_tn(L.C_in, L.C_out, N * dimL(l), h_in[l], A.bar_hout[l], pgrad(L.p_W_sc[l]), 1.0f);
                    }
                }
            }

            // 3) Reverse of product forward: bar_y -> grad(prod_w) + bar_msgf_from_E (+ bar_D_from_E)
            launch_prod_gradw(t, N);
            {
                // gprod_bwd overwrites dm (doesn't +=), so write into A.dmsgf (now dead!) and add into A.bar_msgf!
                launch_prod_bwd(t, N, A.bar_y, A.dmsgf, (L.kind == 2 || L.kind == 3) ? A.bar_D : nullptr);
                for (int l = 0; l < 4; ++l) {
                    const float one = 1.0f;
                    FT_CUBLAS_CHECK(cublasSaxpy(cublas, N * dimL(l) * L.C_msg, &one, A.dmsgf[l], 1, A.bar_msgf[l], 1));
                }
            }

            // 4) Reverse of message transform forward: bar_msgf -> bar_lin (+ bar_res, bar_D for kind 4)
            if (L.kind == 0 || L.kind == 2) {
                for (int l = 0; l < 4; ++l) {
                    species_mm_bwd_x(N, dimL(l), L.C_msg, L.C_msg, A.bar_msgf[l], pval(L.p_W_skip_msg[l]), A.bar_lin[l], 1.0f);
                    if (ptrain(L.p_W_skip_msg[l]))
                        species_mm_grad_w(N, dimL(l), L.C_msg, L.C_msg, A.lin[l], A.bar_msgf[l], pgrad(L.p_W_skip_msg[l]));
                }
            } else if (L.kind == 1 || L.kind == 3) {
                for (int l = 0; l < 4; ++l) {
                    const float one = 1.0f;
                    FT_CUBLAS_CHECK(cublasSaxpy(cublas, N * dimL(l) * L.C_msg, &one, A.bar_msgf[l], 1, A.bar_lin[l], 1));
                }
            } else {  // kind == 4
                for (int l = 0; l < 4; ++l) {
                    gemm_nt(N * dimL(l), L.C_msg, L.C_msg, A.bar_msgf[l], pval(L.p_W_2[l]), A.bar_gout[l], 1.0f);
                    if (ptrain(L.p_W_2[l]))
                        gemm_tn(L.C_msg, L.C_msg, N * dimL(l), A.gout[l], A.bar_msgf[l], pgrad(L.p_W_2[l]), 1.0f);
                }
                // Reuse A.dpre and A.dlin (dead now!) for gate_bwd(bar_gout), then axpy into bar_res & bar_lin!
                dim3 blk(std::min(256, L.C_msg));
                dim3 grd(N, (L.C_msg + blk.x - 1) / blk.x);
                ft_gate_bwd_kernel<<<grd, blk, 0, stream>>>(
                    N, L.C_msg, L.lmax_x, A.D, L.alpha, L.beta, L.gate_cs, L.gate_cg,
                    A.lin[0], A.lin[1], A.lin[2], A.lin[3],
                    A.res[0], L.lmax_x >= 1 ? A.res[1] : nullptr, L.lmax_x >= 2 ? A.res[2] : nullptr,
                    A.bar_gout[0], A.bar_gout[1], A.bar_gout[2], A.bar_gout[3],
                    A.dpre[0], L.lmax_x >= 1 ? A.dpre[1] : nullptr, L.lmax_x >= 2 ? A.dpre[2] : nullptr,
                    A.dlin[0], A.dlin[1], A.dlin[2], A.dlin[3], A.bar_D);
                const float one = 1.0f;
                for (int l = 0; l < 4; ++l)
                    FT_CUBLAS_CHECK(cublasSaxpy(cublas, N * dimL(l) * L.lin_cols[l], &one, A.dlin[l], 1, A.bar_lin[l], 1));
                for (int l = 0; l <= L.lmax_x; ++l)
                    FT_CUBLAS_CHECK(cublasSaxpy(cublas, N * dimL(l) * L.lin_cols[l], &one, A.dpre[l], 1, A.bar_res[l], 1));
            }

            // 5) Reverse of lin = mid @ W_lin (or S0 @ first_C0) and res = x @ W_res
            if (L.first_hidden) {
                const int K = model.S * L.Jp;
                for (int l = 0; l < 4; ++l) {
                    if (ptrain(L.p_first_C0[l]))
                        gemm_tn(K, L.lin_cols[l], N * dimL(l), A.S0[l], A.bar_lin[l], pgrad(L.p_first_C0[l]), 1.0f);
                }
                if (L.kind == 4) {
                    for (int l = 0; l <= L.lmax_x; ++l) {
                        gemm_nt(N * dimL(l), L.C_x, L.lin_cols[l], A.bar_res[l], pval(L.p_W_res[l]), A.bar_x[l], 1.0f);
                        if (ptrain(L.p_W_res[l]))
                            gemm_tn(L.C_x, L.lin_cols[l], N * dimL(l), A.x[l], A.bar_res[l], pgrad(L.p_W_res[l]), 1.0f);
                    }
                    // Also backprop bar_x through W_up[0] into bar_hin[0] (embedding)!
                    for (int l = 0; l <= L.lmax_x; ++l) {
                        gemm_nt(N * dimL(l), L.C_in, L.C_x, A.bar_x[l], pval(L.p_W_up[l]), bar_hin[l], 1.0f);
                        if (ptrain(L.p_W_up[l]))
                            gemm_tn(L.C_in, L.C_x, N * dimL(l), h_in[l], A.bar_x[l], pgrad(L.p_W_up[l]), 1.0f);
                    }
                }
            } else {
                for (int l = 0; l < 4; ++l) {
                    const int Kl = L.n_l3[l] * L.C_x;
                    gemm_nt(N * dimL(l), Kl, L.lin_cols[l], A.bar_lin[l], pval(L.p_W_lin[l]), A.bar_mid[l], 1.0f);
                    if (ptrain(L.p_W_lin[l]))
                        gemm_tn(Kl, L.lin_cols[l], N * dimL(l), A.mid[l], A.bar_lin[l], pgrad(L.p_W_lin[l]), 1.0f);
                }
                if (L.kind == 4) {
                    for (int l = 0; l <= L.lmax_x; ++l) {
                        gemm_nt(N * dimL(l), L.C_x, L.lin_cols[l], A.bar_res[l], pval(L.p_W_res[l]), A.bar_x[l], 1.0f);
                        if (ptrain(L.p_W_res[l]))
                            gemm_tn(L.C_x, L.lin_cols[l], N * dimL(l), A.x[l], A.bar_res[l], pgrad(L.p_W_res[l]), 1.0f);
                    }
                }
                // Reverse of gconv forward: bar_mid -> bar_x += G^T(R*Y; bar_mid)
                if (E > 0) {
                    const int blk = std::min(256, std::max(32, ((L.C_x + 31) / 32) * 32));
                    if (L.lmax_x == 0)
                        ft_gconv_bwd2_kernel<0><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, 0,
                            A.x[0], nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            A.bar_mid[0], A.bar_mid[1], A.bar_mid[2], A.bar_mid[3], nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            A.bar_x[0], nullptr, nullptr, nullptr);
                    else if (L.lmax_x == 1)
                        ft_gconv_bwd2_kernel<1><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, 0,
                            A.x[0], A.x[1], nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            A.bar_mid[0], A.bar_mid[1], A.bar_mid[2], A.bar_mid[3], nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            A.bar_x[0], A.bar_x[1], nullptr, nullptr);
                    else
                        ft_gconv_bwd2_kernel<2><<<E, blk, 0, stream>>>(
                            E, L.C_x, model.S, L.intervals, L.Q1, L.grid, model.sh_perm, L.pair_sym,
                            bg.d_senders, bg.d_receivers, bg.d_vec_len, bg.d_species, L.d_spline, 0,
                            A.x[0], A.x[1], A.x[2], nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            A.bar_mid[0], A.bar_mid[1], A.bar_mid[2], A.bar_mid[3], nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            A.bar_x[0], A.bar_x[1], A.bar_x[2], nullptr);
                }
                // Reverse of x = h_in @ W_up
                for (int l = 0; l <= L.lmax_x; ++l) {
                    gemm_nt(N * dimL(l), L.C_in, L.C_x, A.bar_x[l], pval(L.p_W_up[l]), bar_hin[l], 1.0f);
                    if (ptrain(L.p_W_up[l]))
                        gemm_tn(L.C_in, L.C_x, N * dimL(l), h_in[l], A.bar_x[l], pgrad(L.p_W_up[l]), 1.0f);
                }
            }
        }

        // Embedding gradient
        if (ptrain(model.p_embedding)) {
            scatter_emb_bwd_kernel<<<((int64_t)N * model.C0 + 255) / 256, 256, 0, stream>>>(
                N, model.C0, bg.d_species, d_bar_h0, pgrad(model.p_embedding));
        }
    }

    void configure_strategy(const std::string& strategy) {
        free_soap();  // the optimizer state follows the trainable set
        for (auto& p : model.params) p.trainable = false;
        const int last = model.n_layers - 1;
        for (int t = 0; t < model.n_layers; ++t) {
            const LayerFT& L = model.layers[t];
            auto set = [&](int idx) { if (idx >= 0) model.params[idx].trainable = true; };
            if (strategy == "readout") {
                set(L.p_ro_w); set(L.p_ro_W1); set(L.p_ro_b1); set(L.p_ro_Wm); set(L.p_ro_bm); set(L.p_ro_W2);
                if (t == last) {
                    for (int l = 0; l <= L.lmax_out; ++l) set(L.p_W_p[l]);
                }
            } else if (strategy == "top") {
                set(L.p_ro_w); set(L.p_ro_W1); set(L.p_ro_b1); set(L.p_ro_Wm); set(L.p_ro_bm); set(L.p_ro_W2);
                for (int l = 0; l <= L.lmax_out; ++l) set(L.p_W_p[l]);
                if (t == last) {
                    for (int l = 0; l <= L.lmax_x; ++l) { set(L.p_W_up[l]); set(L.p_W_res[l]); }
                    for (int l = 0; l < 4; ++l) { set(L.p_first_C0[l]); set(L.p_W_lin[l]); set(L.p_W_skip_msg[l]); set(L.p_W_2[l]); }
                    set(L.p_prod_w);
                    for (int l = 0; l < 3; ++l) set(L.p_W_sc[l]);
                }
            } else if (strategy == "full") {
                set(model.p_embedding);
                for (int l = 0; l <= L.lmax_x; ++l) { set(L.p_W_up[l]); set(L.p_W_res[l]); }
                for (int l = 0; l < 4; ++l) { set(L.p_first_C0[l]); set(L.p_W_lin[l]); set(L.p_W_skip_msg[l]); set(L.p_W_2[l]); }
                set(L.p_prod_w);
                for (int l = 0; l <= L.lmax_out; ++l) set(L.p_W_p[l]);
                for (int l = 0; l < 3; ++l) set(L.p_W_sc[l]);
                set(L.p_ro_w); set(L.p_ro_W1); set(L.p_ro_b1); set(L.p_ro_Wm); set(L.p_ro_bm); set(L.p_ro_W2);
            } else {
                throw std::runtime_error("mace_ft: unknown strategy " + strategy);
            }
        }
    }

    void upload_batch(int G, int N, int E, const int* species, const int* atom_graph, const int* graph_natoms,
                      const float* graph_w, const int* senders, const int* receivers, const float* vec_len_4,
                      const double* E_ref, const float* F_ref,
                      const double* pos64 = nullptr, const double* cells = nullptr,
                      const double* S_ref = nullptr, const float* S_mask = nullptr) {
        free_bg();
        // Per-frame edge offsets (edges must be grouped by frame, as collate_graphs writes them) and 1/V.
        std::vector<int> eoff(G + 1, 0);
        {
            std::vector<int> cnt(G, 0);
            int prev = 0;
            for (int e = 0; e < E; ++e) {
                const int g = atom_graph[receivers[e]];
                if (g < prev || g < 0 || g >= G)
                    throw std::runtime_error("mace_ft: edges must be grouped by frame in frame order");
                prev = g;
                ++cnt[g];
            }
            for (int g = 0; g < G; ++g) eoff[g + 1] = eoff[g] + cnt[g];
        }
        std::vector<double> inv_vol(G, 0.0);
        if (cells) {
            for (int g = 0; g < G; ++g) {
                const double* c = cells + 9 * g;
                const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                                   c[2] * (c[3] * c[7] - c[4] * c[6]);
                inv_vol[g] = std::fabs(det) > 1e-9 ? 1.0 / std::fabs(det) : 0.0;
            }
        }
        std::vector<float> mask(G, 0.0f);
        if (S_ref) {
            for (int g = 0; g < G; ++g)
                mask[g] = (inv_vol[g] > 0.0 && (!S_mask || S_mask[g] != 0.0f)) ? 1.0f : 0.0f;
        }
        bg.G = G; bg.N = N; bg.E = E;
        auto up = [&](const void* src, size_t bytes) -> void* {
            void* p = nullptr;
            FT_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
            if (src && bytes) FT_CUDA_CHECK(cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, stream));
            bg_allocs.push_back(p);
            return p;
        };
        bg.d_species = (int*)up(species, (size_t)N * sizeof(int));
        bg.d_atom_graph = (int*)up(atom_graph, (size_t)N * sizeof(int));
        bg.d_graph_natoms = (int*)up(graph_natoms, (size_t)G * sizeof(int));
        bg.d_graph_w = (float*)up(graph_w, (size_t)G * sizeof(float));
        bg.d_senders = (int*)up(senders, (size_t)E * sizeof(int));
        bg.d_receivers = (int*)up(receivers, (size_t)E * sizeof(int));
        bg.d_vec_len = (float4*)up(vec_len_4, (size_t)E * sizeof(float4));
        bg.d_E_ref = (double*)up(E_ref, (size_t)G * sizeof(double));
        bg.d_F_ref = (float*)up(F_ref, (size_t)3 * N * sizeof(float));
        bg.h_graph_natoms.assign(graph_natoms, graph_natoms + G);
        if (pos64) bg.d_pos64 = (double*)up(pos64, (size_t)3 * N * sizeof(double));
        if (cells) bg.h_cells.assign(cells, cells + 9 * G);
        bg.d_graph_eoff = (int*)up(eoff.data(), (size_t)(G + 1) * sizeof(int));
        bg.d_inv_vol = (double*)up(inv_vol.data(), (size_t)G * sizeof(double));
        bg.d_S_mask = (float*)up(mask.data(), (size_t)G * sizeof(float));
        if (S_ref) bg.d_S_ref = (double*)up(S_ref, (size_t)9 * G * sizeof(double));
        ensure_workspace(N, E, G);
        // The host vectors above are uploaded asynchronously from pageable memory (staged before return), so they
        // may go out of scope here.
    }

    void zero_grads() {
        for (auto& p : model.params) {
            if (p.trainable && p.numel > 0)
                FT_CUDA_CHECK(cudaMemsetAsync(p.d_grad, 0, (size_t)p.numel * sizeof(float), stream));
        }
    }

    // Loss of the uploaded batch (G frames, frame weight gw[g] = graph_w):
    //   L = w_e/G sum_g gw (dE_g/N_g)^2 + w_f/(3N) sum_a gw |dF_a|^2 + w_s/G sum_g gw m_g mean_ab dS_g,ab^2,
    // m_g = 1 where frame g has a stress label; gradients scaled by inv_accum. Returns L; terms[3] = (L_E, L_F, L_S).
    double compute_loss_and_backward(float w_e, float w_f, float inv_accum, float w_s = 0.0f, double* terms = nullptr) {
        const bool stress_loss = (w_s > 0.0f) && bg.d_S_ref != nullptr;
        if (stress_loss) require_stress_ok();
        want_stress = stress_loss;
        forward_and_force_backward();
        want_stress = false;
        FT_CUDA_CHECK(cudaMemsetAsync(d_loss_acc, 0, 4 * sizeof(double), stream));
        FT_CUDA_CHECK(cudaMemsetAsync(d_bar_E, 0, (size_t)bg.G * sizeof(float), stream));
        FT_CUDA_CHECK(cudaMemsetAsync(d_bar_F, 0, (size_t)3 * bg.N * sizeof(float), stream));

        if (w_e > 0.0f) {
            energy_loss_kernel<<<(bg.G + 63) / 64, 64, 0, stream>>>(
                bg.G, w_e, inv_accum, d_E_pred, bg.d_E_ref, bg.d_graph_natoms, bg.d_graph_w, d_bar_E, d_loss_acc + 0);
        }
        if (w_f > 0.0f) {
            force_loss_kernel<<<(3 * bg.N + 255) / 256, 256, 0, stream>>>(
                bg.N, w_f, inv_accum, d_F_pred, bg.d_F_ref, bg.d_atom_graph, bg.d_graph_w, d_bar_F, d_loss_acc + 1);
        }
        if (stress_loss) {
            stress_loss_kernel<<<(bg.G + 63) / 64, 64, 0, stream>>>(
                bg.G, w_s, inv_accum, d_S_pred, bg.d_S_ref, bg.d_S_mask, bg.d_graph_w, bg.d_inv_vol, d_bar_W,
                d_loss_acc + 2);
        }
        double_backward(w_f > 0.0f, stress_loss);
        double lh[4] = {0, 0, 0, 0};
        FT_CUDA_CHECK(cudaMemcpyAsync(lh, d_loss_acc, 4 * sizeof(double), cudaMemcpyDeviceToHost, stream));
        FT_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (terms) { terms[0] = lh[0]; terms[1] = lh[1]; terms[2] = lh[2]; }
        return lh[0] + lh[1] + lh[2];
    }

    // ------------------------------------------------------------------- optimizer: blocked SOAP + cautious Adam
    // kind 0: the original scale-invariant AdamW (anchor after the clip). kind 1: SOAP on the weight matrices, one
    // eigenbasis per block (each e3nn degree has its own tensor in the .loup layout; species-stacked tensors and the
    // per-path rows of W_lin get a block each), cautious (AMSGrad) Adam on the rest (species embedding, readouts,
    // tensors with a side below min_soap_side); the kernels are lrsk_full_soap.cuh's. The anchor's gradient is added
    // before the clip, as a loss term (anchor * mean((w - w0)^2)).
    struct OptCfg {
        int kind = 0;
        double soap_b1 = 0.995, soap_b2 = 0.995, adam_b1 = 0.9, adam_b2 = 0.99, eps = 1e-8;
        double weight_decay = 0.0;  // decoupled, SOAP blocks only
        int soap_every = 10, soap_max_dim = 128, sweeps_warm = 4, sweeps_cold = 30;
        double soap_lr_mult = 1.5;
        int cautious = 1, amsgrad = 1;
        int lr_scale_mode = 0;  // 0: rms/0.1 capped at 1 (as kind 0), 1: rms, 2: 1
        int min_soap_side = 4;
        int clip_norm_mode = 0;  // 0: norm of the gradients times each tensor's lr factor (as kind 0), 1: raw norm
        // 1: split a matrix side longer than soap_max_dim into near-equal tiles of at most soap_max_dim (a block-diagonal
        // Kronecker preconditioner, every side rotated); 0: leave such sides unrotated (one-sided or plain Adam)
        int soap_split = 1;
    } ocfg;
    double last_gnorm = 0.0;  // kind 0: global gradient norm of the last step (the clip's input)
    struct SoapState {
        bool ready = false;
        std::vector<lrsk_opt::PDesc<float>> pd;
        std::vector<int> pd_param;  // pdesc index -> model param index
        lrsk_opt::PDesc<float>* d_pd = nullptr;
        lrsk_opt::SoapMat* d_mats = nullptr;
        int2 *d_units = nullptr, *d_eunits = nullptr;
        int *d_soap_pids = nullptr, *d_adam_pids = nullptr;
        int n_units = 0, n_eunits = 0, n_soap = 0, n_adam = 0, n_mats = 0;
        float* d_ws = nullptr;
        float* d_sc = nullptr;
        double* d_norm2 = nullptr;
        size_t eig_smem = 0;
        long ws_floats = 0, extra_floats = 0;
        int max_side = 0;
        double trunk_ratio = -1.0;
        int step = 0;
        std::vector<lrsk_opt::SoapMat> h_mats;
        std::vector<void*> allocs;
    } soap;

    void free_soap() {
        for (void* p : soap.allocs) if (p) cudaFree(p);
        soap = SoapState{};
    }

    struct Blk { long off; int rows, cols; long ld; };  // row-major tile: element (i, j) at off + i * ld + j
    // SOAP blocks of model param idx (empty: Adam). Shapes from the layer descriptors; a tensor whose blocks do not
    // cover it exactly stays with Adam. With soap_split, sides above soap_max_dim are cut into near-equal tiles.
    std::vector<Blk> soap_blocks(int idx) const {
        std::vector<Blk> out;
        const ParamTensor& P = model.params[idx];
        auto cuts = [&](int d) {
            std::vector<std::pair<int, int>> v;  // (start, length)
            const int md = ocfg.soap_max_dim;
            // tiles narrower than min_soap_side would only multiply the blocks: such a max dim leaves sides unrotated
            const int k = (ocfg.soap_split && md >= std::max(1, ocfg.min_soap_side) && d > md) ? (d + md - 1) / md : 1;
            for (int t = 0, s = 0; t < k; ++t) {
                const int len = d / k + (t < d % k ? 1 : 0);
                v.emplace_back(s, len);
                s += len;
            }
            return v;
        };
        auto mat = [&](int nb, int r, int c) {
            if (nb <= 0 || r <= 0 || c <= 0 || (long)nb * r * c != P.numel) return false;
            if (std::min(r, c) < ocfg.min_soap_side) return false;
            const auto rc = cuts(r), cc = cuts(c);
            for (int b = 0; b < nb; ++b)
                for (const auto& ri : rc)
                    for (const auto& ci : cc)
                        out.push_back(Blk{(long)b * r * c + (long)ri.first * c + ci.first, ri.second, ci.second, (long)c});
            return true;
        };
        for (const LayerFT& L : model.layers) {
            for (int l = 0; l < 3; ++l) {
                if (idx == L.p_W_up[l]) { mat(1, L.C_in, L.C_x); return out; }
                if (idx == L.p_W_res[l]) { mat(1, L.C_x, L.lin_cols[l]); return out; }
                if (idx == L.p_W_p[l]) { mat(1, L.C_out, L.C_out); return out; }
                if (idx == L.p_W_sc[l]) {
                    const long per = (long)L.C_in * L.C_out;
                    if (per > 0 && P.numel % per == 0) mat((int)(P.numel / per), L.C_in, L.C_out);
                    return out;
                }
            }
            for (int l = 0; l < 4; ++l) {
                if (idx == L.p_first_C0[l]) { mat(model.S, L.Jp, L.lin_cols[l]); return out; }
                if (idx == L.p_W_lin[l]) { mat(L.n_l3[l], L.C_x, L.lin_cols[l]); return out; }
                if (idx == L.p_W_skip_msg[l]) { mat(model.S, L.C_msg, L.C_msg); return out; }
                if (idx == L.p_W_2[l]) { mat(1, L.C_msg, L.C_msg); return out; }
            }
            if (idx == L.p_prod_w) {
                const long per = (long)L.prod_segw * L.C_msg;
                if (per > 0 && P.numel % per == 0) mat((int)(P.numel / per), L.prod_segw, L.C_msg);
                return out;
            }
        }
        return out;  // embedding, readouts: Adam
    }

    float param_lr_factor(const ParamTensor& p) const {
        if (ocfg.lr_scale_mode == 1) return p.rms > 0.0f ? p.rms : 1.0f;
        if (ocfg.lr_scale_mode == 2) return 1.0f;
        return p.lr_scale;
    }

    void setup_soap() {
        free_soap();
        auto dalloc = [&](size_t bytes) {
            void* p = nullptr;
            FT_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
            FT_CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(bytes, 16)));
            soap.allocs.push_back(p);
            return p;
        };
        auto al16 = [](long x) { return (x + 15L) & ~15L; };
        std::vector<lrsk_opt::SoapMat> mats;
        std::vector<int2> hu, he;
        std::vector<int> sp, ap;
        long ws = 0;
        for (int i = 0; i < (int)model.params.size(); ++i) {
            ParamTensor& P = model.params[i];
            if (!P.trainable || P.numel == 0) continue;
            const std::vector<Blk> blks = soap_blocks(i);
            lrsk_opt::PDesc<float> d{};
            d.p = P.d_val; d.g = P.d_grad; d.ema = P.d_ema; d.m = P.d_m; d.v = P.d_v; d.n = P.numel;
            d.is_soap = blks.empty() ? 0 : 1;
            d.lr_scale = 1.0f;
            const int pid = (int)soap.pd.size();
            if (d.is_soap) {
                d.dir = (float*)dalloc((size_t)P.numel * sizeof(float));
                soap.extra_floats += P.numel;
                sp.push_back(pid);
                for (const Blk& b : blks) {
                    lrsk_opt::SoapMat mt{};
                    mt.param = pid;
                    mt.off = b.off;
                    if (b.rows <= b.cols) { mt.m = b.rows; mt.n = b.cols; mt.xi = b.ld; mt.xj = 1; }
                    else { mt.m = b.cols; mt.n = b.rows; mt.xi = 1; mt.xj = b.ld; }
                    mt.pm = (ocfg.soap_max_dim == 0 || mt.m <= ocfg.soap_max_dim) ? 1 : 0;
                    mt.pn = (ocfg.soap_max_dim == 0 || mt.n <= ocfg.soap_max_dim) ? 1 : 0;
                    mt.use_smem = (mt.m <= lrsk_opt::TS && (!mt.pn || mt.n <= lrsk_opt::TS)) ? 1 : 0;
                    mt.nch = (mt.use_smem && !mt.pn && mt.n > lrsk_opt::TS) ? ((mt.n + lrsk_opt::TS - 1) / lrsk_opt::TS) : 1;
                    if (mt.pm) {
                        mt.Lm = ws; ws = al16(ws + (long)mt.m * mt.m);
                        mt.Qm = ws; ws = al16(ws + (long)mt.m * mt.m);
                        mt.Bm = ws; ws = al16(ws + (long)mt.m * mt.m);
                        if (mt.nch > 1) { mt.Lp = ws; ws = al16(ws + (long)mt.nch * mt.m * mt.m); }
                    }
                    if (mt.pn) {
                        mt.Rn = ws; ws = al16(ws + (long)mt.n * mt.n);
                        mt.Qn = ws; ws = al16(ws + (long)mt.n * mt.n);
                        mt.Bn = ws; ws = al16(ws + (long)mt.n * mt.n);
                    }
                    mt.V = ws; ws = al16(ws + (long)mt.m * mt.n);
                    if (!mt.use_smem) {  // apply: m x n; eigen refresh: d x d of a preconditioned side only
                        const long mn = std::max((long)mt.m * mt.n, std::max(mt.pm ? (long)mt.m * mt.m : 0L,
                                                                              mt.pn ? (long)mt.n * mt.n : 0L));
                        mt.W1 = ws; ws = al16(ws + mn); mt.W2 = ws; ws = al16(ws + mn);
                        mt.W3 = ws; ws = al16(ws + mn); mt.W4 = ws; ws = al16(ws + mn);
                    }
                    soap.max_side = std::max(soap.max_side, mt.n);
                    if (std::getenv("LOUP_FT_SOAP_VERBOSE"))
                        std::fprintf(stderr, "soap block %s off %ld: %d x %d (rotated %s%s)\n", P.bundle_key.c_str(),
                                     (long)b.off, b.rows, b.cols, mt.pm ? "m" : "", mt.pn ? "n" : "");
                    const int mid = (int)mats.size();
                    mats.push_back(mt);
                    for (int ch = 0; ch < mt.nch; ++ch) hu.push_back(make_int2(mid, ch));
                    if (mt.pm) he.push_back(make_int2(mid, 0));
                    if (mt.pn) he.push_back(make_int2(mid, 1));
                }
            } else {
                if (ocfg.amsgrad) {
                    d.vmax = (float*)dalloc((size_t)P.numel * sizeof(float));
                    soap.extra_floats += P.numel;
                }
                ap.push_back(pid);
            }
            soap.pd.push_back(d);
            soap.pd_param.push_back(i);
        }
        soap.n_soap = (int)sp.size();
        soap.n_adam = (int)ap.size();
        soap.n_mats = (int)mats.size();
        soap.h_mats = mats;
        soap.n_units = (int)hu.size();
        soap.n_eunits = (int)he.size();
        soap.ws_floats = ws;
        soap.d_pd = (lrsk_opt::PDesc<float>*)dalloc(soap.pd.size() * sizeof(lrsk_opt::PDesc<float>));
        if (!sp.empty()) {
            soap.d_soap_pids = (int*)dalloc(sp.size() * sizeof(int));
            FT_CUDA_CHECK(cudaMemcpy(soap.d_soap_pids, sp.data(), sp.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (!ap.empty()) {
            soap.d_adam_pids = (int*)dalloc(ap.size() * sizeof(int));
            FT_CUDA_CHECK(cudaMemcpy(soap.d_adam_pids, ap.data(), ap.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (!mats.empty()) {
            soap.d_mats = (lrsk_opt::SoapMat*)dalloc(mats.size() * sizeof(lrsk_opt::SoapMat));
            FT_CUDA_CHECK(cudaMemcpy(soap.d_mats, mats.data(), mats.size() * sizeof(lrsk_opt::SoapMat), cudaMemcpyHostToDevice));
            soap.d_units = (int2*)dalloc(hu.size() * sizeof(int2));
            FT_CUDA_CHECK(cudaMemcpy(soap.d_units, hu.data(), hu.size() * sizeof(int2), cudaMemcpyHostToDevice));
            if (!he.empty()) {
                soap.d_eunits = (int2*)dalloc(he.size() * sizeof(int2));
                FT_CUDA_CHECK(cudaMemcpy(soap.d_eunits, he.data(), he.size() * sizeof(int2), cudaMemcpyHostToDevice));
            }
            soap.d_ws = (float*)dalloc((size_t)std::max(ws, 1L) * sizeof(float));
            for (const auto& mt : mats) {
                if (mt.pm) lrsk_opt::k_init_eye<float><<<(mt.m * mt.m + 127) / 128, 128, 0, stream>>>(soap.d_ws + mt.Qm, mt.m);
                if (mt.pn) lrsk_opt::k_init_eye<float><<<(mt.n * mt.n + 127) / 128, 128, 0, stream>>>(soap.d_ws + mt.Qn, mt.n);
            }
        }
        int max_d = 0;
        for (const auto& e : he) max_d = std::max(max_d, e.y == 0 ? mats[e.x].m : mats[e.x].n);
        soap.eig_smem = 2u * lrsk_opt::TS * lrsk_opt::LDV * sizeof(float);
#if !defined(LOUP_HIP)
        if (max_d > lrsk_opt::TS && max_d <= 128) {
            soap.eig_smem = std::max(soap.eig_smem, (size_t)128u * 129u * sizeof(float));
            FT_CUDA_CHECK(cudaFuncSetAttribute(lrsk_opt::k_soap_eig<float>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int)soap.eig_smem));
        }
#else
        (void)max_d;
#endif
        soap.d_sc = (float*)dalloc(8 * sizeof(float));
        soap.d_norm2 = (double*)dalloc(sizeof(double));
        soap.trunk_ratio = -1.0;
        soap.step = 0;
        soap.ready = true;
        FT_CUDA_CHECK(cudaGetLastError());
    }

    void soap_step(float lr_head, float lr_trunk, float max_grad_norm, float anchor_weight, float ema_decay_cap) {
        if (!soap.ready) setup_soap();
        const double ratio = lr_head > 0.0f ? (double)lr_trunk / (double)lr_head : 1.0;
        if (ratio != soap.trunk_ratio) {  // per-tensor step factors: head/trunk ratio times the folded-scale factor
            for (size_t k = 0; k < soap.pd.size(); ++k) {
                const ParamTensor& P = model.params[soap.pd_param[k]];
                soap.pd[k].lr_scale = (float)((P.is_head ? 1.0 : ratio) * param_lr_factor(P));
                if (!(soap.pd[k].lr_scale > 0.0f)) soap.pd[k].lr_scale = 1e-30f;  // 0 would mean 1 in the kernels
            }
            FT_CUDA_CHECK(cudaMemcpyAsync(soap.d_pd, soap.pd.data(), soap.pd.size() * sizeof(lrsk_opt::PDesc<float>),
                                          cudaMemcpyHostToDevice, stream));
            soap.trunk_ratio = ratio;
        }
        ++soap.step;
        ++opt_step;
        int64_t total_trainable = 0;
        for (const auto& p : soap.pd) total_trainable += p.n;
        if (anchor_weight > 0.0f && total_trainable > 0) {
            const float coeff = 2.0f * anchor_weight / (float)total_trainable;
            for (const auto& p : model.params) {
                if (!p.trainable || p.numel == 0) continue;
                anchor_grad_kernel<<<(unsigned)((p.numel + 255) / 256), 256, 0, stream>>>(p.numel, coeff, p.d_val,
                                                                                         p.d_anchor, p.d_grad);
            }
        }
        const int np = (int)soap.pd.size();
        FT_CUDA_CHECK(cudaMemsetAsync(soap.d_norm2, 0, sizeof(double), stream));
        if (ocfg.clip_norm_mode == 1) {
            lrsk_opt::k_grad_norm2<float><<<dim3(4, (unsigned)np), 256, 0, stream>>>(soap.d_pd, np, soap.d_norm2);
        } else {  // the folded tensors' raw gradients are 1/scale too large: weigh them as kind 0 does
            for (const auto& p : model.params) {
                if (!p.trainable || p.numel == 0) continue;
                grad_norm_sq_kernel<<<(unsigned)((p.numel + 255) / 256), 256, 0, stream>>>(p.numel, param_lr_factor(p),
                                                                                          p.d_grad, soap.d_norm2);
            }
        }
        lrsk_opt::k_opt_prep<float><<<1, 1, 0, stream>>>(soap.d_norm2, (double)max_grad_norm, (double)lr_head,
                                                         ocfg.adam_b1, ocfg.adam_b2, ocfg.soap_b1, ocfg.soap_b2,
                                                         (double)ema_decay_cap, soap.step, soap.d_sc);
        if (soap.n_adam > 0)
            lrsk_opt::k_caut_adam_compact<float><<<soap.n_adam, 256, 0, stream>>>(
                soap.d_pd, soap.d_adam_pids, soap.d_sc, ocfg.adam_b1, ocfg.adam_b2, ocfg.eps, ocfg.cautious);
        if (soap.n_soap > 0 && soap.n_units > 0) {
            const double lr_s = (double)lr_head * ocfg.soap_lr_mult;
            lrsk_opt::k_soap_prep_params<float><<<dim3(4, (unsigned)soap.n_soap), 256, 0, stream>>>(
                soap.d_pd, soap.d_soap_pids, soap.d_sc, (double)lr_head, ocfg.soap_lr_mult, ocfg.weight_decay, ocfg.soap_b1);
            const int refresh = ((soap.step - 1) % std::max(1, ocfg.soap_every) == 0) ? 1 : 0;
            const size_t smem = 2u * lrsk_opt::TS * lrsk_opt::LDV * sizeof(float);
            lrsk_opt::k_soap_a<float><<<soap.n_units, 256, smem, stream>>>(soap.d_mats, soap.d_units, soap.d_pd, soap.d_sc,
                                                                           soap.d_ws, lr_s, ocfg.soap_b2, ocfg.eps, refresh);
            if (refresh) {
                const int maxsw = soap.step <= 1 ? ocfg.sweeps_cold : ocfg.sweeps_warm;
                if (soap.n_eunits > 0)
                    lrsk_opt::k_soap_eig<float><<<soap.n_eunits, 256, soap.eig_smem, stream>>>(soap.d_mats, soap.d_eunits,
                                                                                             soap.d_ws, maxsw, 1e-4);
                lrsk_opt::k_soap_ap<float><<<soap.n_units, 256, smem, stream>>>(soap.d_mats, soap.d_units, soap.d_pd,
                                                                               soap.d_sc, soap.d_ws, lr_s, ocfg.soap_b2, ocfg.eps);
            }
        }
        FT_CUDA_CHECK(cudaGetLastError());
        zero_grads();
    }

    void optimizer_step(float lr_head, float lr_trunk, float max_grad_norm, float anchor_weight, float ema_decay_cap) {
        if (ocfg.kind == 1) {
            // SOAP rotates whole blocks, so a zero gradient alone does not keep an element still: the frozen elements
            // (0.0.5's radial-bias rows) leave the gradient, its norm and the preconditioner statistics, and go back
            // to their pretrained values after the step, as in the AdamW step below
            for (const auto& p : model.params) {
                if (!p.trainable || p.numel == 0) continue;
                for (const auto& fr : p.frozen)
                    FT_CUDA_CHECK(cudaMemsetAsync(p.d_grad + fr.first, 0, (size_t)fr.second * sizeof(float), stream));
            }
            soap_step(lr_head, lr_trunk, max_grad_norm, anchor_weight, ema_decay_cap);
            restore_frozen();
            return;
        }
        ++opt_step;
        FT_CUDA_CHECK(cudaMemsetAsync(d_gnorm_acc, 0, sizeof(double), stream));
        int64_t total_trainable = 0;
        for (const auto& p : model.params) {
            if (!p.trainable || p.numel == 0) continue;
            for (const auto& fr : p.frozen)  // frozen elements: no gradient, so no part in the clipping norm either
                FT_CUDA_CHECK(cudaMemsetAsync(p.d_grad + fr.first, 0, (size_t)fr.second * sizeof(float), stream));
            total_trainable += p.numel;
            grad_norm_sq_kernel<<<(unsigned)((p.numel + 255) / 256), 256, 0, stream>>>(p.numel, param_lr_factor(p), p.d_grad, d_gnorm_acc);
        }
        double gnorm_sq = 0.0;
        FT_CUDA_CHECK(cudaMemcpyAsync(&gnorm_sq, d_gnorm_acc, sizeof(double), cudaMemcpyDeviceToHost, stream));
        FT_CUDA_CHECK(cudaStreamSynchronize(stream));
        const float gnorm = (float)std::sqrt(std::max(0.0, gnorm_sq));
        last_gnorm = (double)gnorm;
        const float g_scale = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / (gnorm + 1e-8f)) : 1.0f;

        const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 1e-6f;
        const float bc1 = 1.0f / (1.0f - std::pow(beta1, (float)opt_step));
        const float bc2 = 1.0f / (1.0f - std::pow(beta2, (float)opt_step));
        const float ema_d = std::min(ema_decay_cap, (1.0f + (float)opt_step) / (10.0f + (float)opt_step));
        const float anchor_coeff = (anchor_weight > 0.0f && total_trainable > 0)
                                       ? (2.0f * anchor_weight / (float)total_trainable)
                                       : 0.0f;

        for (auto& p : model.params) {
            if (!p.trainable || p.numel == 0) continue;
            const float lr = (p.is_head ? lr_head : lr_trunk) * param_lr_factor(p);
            adamw_ema_anchor_kernel<<<(unsigned)((p.numel + 255) / 256), 256, 0, stream>>>(
                p.numel, lr, beta1, beta2, eps, wd, bc1, bc2, g_scale, anchor_coeff, ema_d,
                p.d_val, p.d_grad, p.d_m, p.d_v, p.d_ema, p.d_anchor);
        }
        // weight decay still moves a zero-gradient element; frozen ones go back to their pretrained values
        restore_frozen();
    }

    // Frozen elements back to their pretrained values (the anchor), in the weights and in their EMA.
    void restore_frozen() {
        for (auto& p : model.params) {
            if (!p.trainable || p.numel == 0) continue;
            for (const auto& fr : p.frozen) {
                const size_t bytes = (size_t)fr.second * sizeof(float);
                FT_CUDA_CHECK(cudaMemcpyAsync(p.d_val + fr.first, p.d_anchor + fr.first, bytes, cudaMemcpyDeviceToDevice, stream));
                FT_CUDA_CHECK(cudaMemcpyAsync(p.d_ema + fr.first, p.d_anchor + fr.first, bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
};

}  // namespace loup_ft

// =========================================================================== C ABI (ctypes-callable, zero PyTorch!)
extern "C" {

void* mace_ft_create(const char* bundle_path, const char* strategy, int device_id, char* err_buf, int err_len) {
    try {
        FT_CUDA_CHECK(cudaSetDevice(device_id));
        auto* tr = new loup_ft::TrainerFT();
        tr->device_id = device_id;
        FT_CUBLAS_CHECK(cublasCreate(&tr->cublas));
        FT_CUBLAS_CHECK(cublasSetMathMode(tr->cublas, CUBLAS_PEDANTIC_MATH));
        loup_ft::load_model_ft(bundle_path, tr->model);
        if (tr->model.has_lr) {
            loup::Bundle b(bundle_path);
            tr->polar_lr = std::make_unique<loup::PolarLR>();
            tr->polar_lr->load(b, tr->model.S, tr->model.n_layers);
            tr->polar_lr->disable_h2_row();
        }
        tr->prod_k.resize(tr->model.n_layers);
        for (int t = 0; t < tr->model.n_layers; ++t)
            tr->prod_k[t] = &loup_ft::get_prod_ft_kernels(tr->model.layers[t]);
        tr->configure_strategy(strategy ? strategy : "full");
        return tr;
    } catch (const std::exception& e) {
        if (err_buf && err_len > 0) snprintf(err_buf, (size_t)err_len, "%s", e.what());
        return nullptr;
    }
}

void mace_ft_destroy(void* handle) {
    delete reinterpret_cast<loup_ft::TrainerFT*>(handle);
}

int mace_ft_info(void* handle, int* out_S, int* out_n_layers, int* out_has_lr, int* out_n_params,
                 int64_t* out_trainable_elems, int64_t* out_total_elems, double* out_rmax) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    if (out_S) *out_S = tr->model.S;
    if (out_n_layers) *out_n_layers = tr->model.n_layers;
    if (out_has_lr) *out_has_lr = tr->model.has_lr;
    if (out_n_params) *out_n_params = (int)tr->model.params.size();
    int64_t tr_el = 0, tot_el = 0;
    for (const auto& p : tr->model.params) {
        tot_el += p.numel;
        if (p.trainable) tr_el += p.numel;
    }
    if (out_trainable_elems) *out_trainable_elems = tr_el;
    if (out_total_elems) *out_total_elems = tot_el;
    if (out_rmax) *out_rmax = (double)tr->model.r_max;
    return 0;
}

int mace_ft_set_e0(void* handle, const double* e0_host) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    try {
        tr->model.e0.assign(e0_host, e0_host + tr->model.S);
        FT_CUDA_CHECK(cudaMemcpy(tr->model.d_e0, e0_host, (size_t)tr->model.S * sizeof(double), cudaMemcpyHostToDevice));
        return 0;
    } catch (...) { return -1; }
}

int mace_ft_get_e0(void* handle, double* e0_host) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    memcpy(e0_host, tr->model.e0.data(), (size_t)tr->model.S * sizeof(double));
    return 0;
}

int mace_ft_eval_batch(void* handle, int G, int N, int E,
                       const int* species, const int* atom_graph, const int* graph_natoms,
                       const float* graph_w, const int* senders, const int* receivers, const float* vec_len_4,
                       const double* pos64, const double* cells,
                       int use_ema, double* out_E_pred, float* out_F_pred) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    try {
        // Optional EMA swap
        std::vector<float*> orig_vals;
        if (use_ema) {
            orig_vals.reserve(tr->model.params.size());
            for (auto& p : tr->model.params) { orig_vals.push_back(p.d_val); p.d_val = p.d_ema; }
        }
        tr->upload_batch(G, N, E, species, atom_graph, graph_natoms, graph_w, senders, receivers, vec_len_4,
                         nullptr, nullptr, pos64, cells);
        tr->forward_and_force_backward();
        FT_CUDA_CHECK(cudaMemcpy(out_E_pred, tr->d_E_pred, (size_t)G * sizeof(double), cudaMemcpyDeviceToHost));
        FT_CUDA_CHECK(cudaMemcpy(out_F_pred, tr->d_F_pred, (size_t)3 * N * sizeof(float), cudaMemcpyDeviceToHost));
        if (use_ema) {
            for (size_t i = 0; i < tr->model.params.size(); ++i) tr->model.params[i].d_val = orig_vals[i];
        }
        return 0;
    } catch (const std::exception& e) {
        tr->last_err = e.what();
        return -1;
    }
}

// As mace_ft_eval_batch, plus the stress [9G] (eV/A^3, ASE sign, row-major) when out_S is not null (needs cells;
// frames without a cell get 0). Refused for long-range (PolarLR) models when out_S is given.
int mace_ft_eval_batch2(void* handle, int G, int N, int E,
                        const int* species, const int* atom_graph, const int* graph_natoms,
                        const float* graph_w, const int* senders, const int* receivers, const float* vec_len_4,
                        const double* pos64, const double* cells,
                        int use_ema, double* out_E_pred, float* out_F_pred, double* out_S_pred) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    std::vector<float*> orig_vals;
    try {
        if (use_ema) {
            orig_vals.reserve(tr->model.params.size());
            for (auto& p : tr->model.params) { orig_vals.push_back(p.d_val); p.d_val = p.d_ema; }
        }
        tr->upload_batch(G, N, E, species, atom_graph, graph_natoms, graph_w, senders, receivers, vec_len_4,
                         nullptr, nullptr, pos64, cells);
        tr->want_stress = out_S_pred != nullptr;
        tr->forward_and_force_backward();
        tr->want_stress = false;
        FT_CUDA_CHECK(cudaMemcpy(out_E_pred, tr->d_E_pred, (size_t)G * sizeof(double), cudaMemcpyDeviceToHost));
        FT_CUDA_CHECK(cudaMemcpy(out_F_pred, tr->d_F_pred, (size_t)3 * N * sizeof(float), cudaMemcpyDeviceToHost));
        if (out_S_pred)
            FT_CUDA_CHECK(cudaMemcpy(out_S_pred, tr->d_S_pred, (size_t)9 * G * sizeof(double), cudaMemcpyDeviceToHost));
        if (use_ema)
            for (size_t i = 0; i < tr->model.params.size(); ++i) tr->model.params[i].d_val = orig_vals[i];
        return 0;
    } catch (const std::exception& e) {
        tr->want_stress = false;
        if (use_ema && orig_vals.size() == tr->model.params.size())
            for (size_t i = 0; i < tr->model.params.size(); ++i) tr->model.params[i].d_val = orig_vals[i];
        tr->last_err = e.what();
        return -1;
    }
}

// As mace_ft_backward_batch, plus a stress loss: S_ref [9G] (eV/A^3, ASE sign; null = no stress labels), S_mask [G]
// (1 where frame g has a stress label; null = all frames that have a cell), weight w_s. graph_w [G] is the per-frame
// weight of all three terms. out_terms [3] (optional) receives the energy, force and stress terms of the loss.
int mace_ft_backward_batch2(void* handle, int G, int N, int E,
                            const int* species, const int* atom_graph, const int* graph_natoms,
                            const float* graph_w, const int* senders, const int* receivers, const float* vec_len_4,
                            const double* pos64, const double* cells,
                            const double* E_ref, const float* F_ref, const double* S_ref, const float* S_mask,
                            float w_e, float w_f, float w_s, float inv_accum, double* out_loss, double* out_terms) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    try {
        tr->upload_batch(G, N, E, species, atom_graph, graph_natoms, graph_w, senders, receivers, vec_len_4,
                         E_ref, F_ref, pos64, cells, w_s > 0.0f ? S_ref : nullptr, S_mask);
        const double l = tr->compute_loss_and_backward(w_e, w_f, inv_accum, w_s, out_terms);
        if (out_loss) *out_loss = l;
        return 0;
    } catch (const std::exception& e) {
        tr->last_err = e.what();
        return -1;
    }
}

// Whole-tensor access (finite-difference checks, tests): val / grad [numel] (either may be null).
int mace_ft_param_get(void* handle, int idx, float* out_val, float* out_grad) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || idx < 0 || idx >= (int)tr->model.params.size()) return -1;
    const auto& p = tr->model.params[idx];
    try {
        if (out_val) FT_CUDA_CHECK(cudaMemcpy(out_val, p.d_val, (size_t)p.numel * sizeof(float), cudaMemcpyDeviceToHost));
        if (out_grad) FT_CUDA_CHECK(cudaMemcpy(out_grad, p.d_grad, (size_t)p.numel * sizeof(float), cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception& e) { tr->last_err = e.what(); return -1; }
}

int mace_ft_param_set(void* handle, int idx, const float* val) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || idx < 0 || idx >= (int)tr->model.params.size()) return -1;
    const auto& p = tr->model.params[idx];
    try {
        FT_CUDA_CHECK(cudaMemcpy(p.d_val, val, (size_t)p.numel * sizeof(float), cudaMemcpyHostToDevice));
        return 0;
    } catch (const std::exception& e) { tr->last_err = e.what(); return -1; }
}

// Optimizer choice. kind 0: the original AdamW (default), kind 1: blocked SOAP + cautious Adam. cfg (ncfg values, the
// rest keep their defaults): soap_b1, soap_b2, adam_b1, adam_b2, eps, weight_decay, soap_every, soap_max_dim,
// sweeps_warm, sweeps_cold, soap_lr_mult, cautious, amsgrad, lr_scale_mode, min_soap_side, clip_norm_mode,
// soap_split. Resets the SOAP state
// (call before the first step).
int mace_ft_set_optimizer(void* handle, int kind, const double* cfg, int ncfg) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || kind < 0 || kind > 1) return -1;
    try {
        auto& o = tr->ocfg;
        o = loup_ft::TrainerFT::OptCfg{};
        o.kind = kind;
        double* dv[] = {&o.soap_b1, &o.soap_b2, &o.adam_b1, &o.adam_b2, &o.eps, &o.weight_decay};
        int* iv[] = {&o.soap_every, &o.soap_max_dim, &o.sweeps_warm, &o.sweeps_cold};
        for (int i = 0; i < ncfg && cfg; ++i) {
            const double x = cfg[i];
            if (i < 6) *dv[i] = x;
            else if (i < 10) *iv[i - 6] = (int)x;
            else if (i == 10) o.soap_lr_mult = x;
            else if (i == 11) o.cautious = (int)x;
            else if (i == 12) o.amsgrad = (int)x;
            else if (i == 13) o.lr_scale_mode = (int)x;
            else if (i == 14) o.min_soap_side = (int)x;
            else if (i == 15) o.clip_norm_mode = (int)x;
            else if (i == 16) o.soap_split = (int)x;
        }
        if (o.lr_scale_mode < 0 || o.lr_scale_mode > 2) throw std::runtime_error("mace_ft: lr_scale_mode must be 0, 1 or 2");
        if (o.soap_every < 1) o.soap_every = 1;
        tr->free_soap();
        if (kind == 1) tr->setup_soap();
        return 0;
    } catch (const std::exception& e) { tr->last_err = e.what(); return -1; }
}

// out[8]: n_soap_tensors, n_adam_tensors, n_blocks, workspace floats, extra state floats (dir, vmax), max block side,
// soap-preconditioned sides, kind
int mace_ft_optimizer_info(void* handle, int64_t* out) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || !out) return -1;
    out[0] = tr->soap.n_soap; out[1] = tr->soap.n_adam; out[2] = tr->soap.n_mats;
    out[3] = tr->soap.ws_floats; out[4] = tr->soap.extra_floats; out[5] = tr->soap.max_side;
    out[6] = tr->soap.n_eunits; out[7] = tr->ocfg.kind;
    return 0;
}

// Diagnostics. The GPU time of the optimizer steps so far (ms, summed) and their number; waits for the last one.
int mace_ft_optimizer_time(void* handle, double* out_ms, int64_t* out_steps) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || !out_ms || !out_steps) return -1;
    try { tr->fold_opt_time(); }
    catch (const std::exception& e) { tr->last_err = e.what(); return -1; }
    *out_ms = tr->opt_ms_total;
    *out_steps = tr->opt_steps_timed;
    return 0;
}

// Diagnostics. The global gradient norm the last step clipped (weighted as the clip mode says).
double mace_ft_last_grad_norm(void* handle) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1.0;
    if (tr->ocfg.kind == 1 && tr->soap.ready) {
        double n2 = 0.0;
        if (cudaMemcpy(&n2, tr->soap.d_norm2, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return -1.0;
        return std::sqrt(std::max(0.0, n2));
    }
    return tr->last_gnorm;
}

// SOAP block k: meta[8] = param (model index), offset, m, n, pm, pn, xi, xj (oriented, m <= n); copies the left
// statistics / basis (m x m) and right ones (n x n) of the preconditioned sides and V (m x n) where pointers are given.
int mace_ft_soap_block(void* handle, int k, int64_t* meta, float* Lm, float* Qm, float* Rn, float* Qn, float* V) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || !tr->soap.ready || k < 0 || k >= (int)tr->soap.h_mats.size()) return -1;
    const auto& mt = tr->soap.h_mats[k];
    try {
        FT_CUDA_CHECK(cudaStreamSynchronize(tr->stream));
        if (meta) {
            const int64_t v[8] = {tr->soap.pd_param[mt.param], mt.off, mt.m, mt.n, mt.pm, mt.pn, mt.xi, mt.xj};
            std::memcpy(meta, v, sizeof(v));
        }
        auto cp = [&](float* dst, long off, long count) {
            if (dst) FT_CUDA_CHECK(cudaMemcpy(dst, tr->soap.d_ws + off, count * sizeof(float), cudaMemcpyDeviceToHost));
        };
        if (mt.pm) { cp(Lm, mt.Lm, (long)mt.m * mt.m); cp(Qm, mt.Qm, (long)mt.m * mt.m); }
        if (mt.pn) { cp(Rn, mt.Rn, (long)mt.n * mt.n); cp(Qn, mt.Qn, (long)mt.n * mt.n); }
        cp(V, mt.V, (long)mt.m * mt.n);
        return 0;
    } catch (const std::exception& e) { tr->last_err = e.what(); return -1; }
}

// Overwrite tensor idx's accumulated gradient (tests drive the optimizer with chosen gradients).
int mace_ft_param_set_grad(void* handle, int idx, const float* g) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || idx < 0 || idx >= (int)tr->model.params.size()) return -1;
    const auto& p = tr->model.params[idx];
    try {
        FT_CUDA_CHECK(cudaMemcpy(p.d_grad, g, (size_t)p.numel * sizeof(float), cudaMemcpyHostToDevice));
        return 0;
    } catch (const std::exception& e) { tr->last_err = e.what(); return -1; }
}

int mace_ft_zero_grad(void* handle) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    try { tr->zero_grads(); return 0; } catch (...) { return -1; }
}

int mace_ft_backward_batch(void* handle, int G, int N, int E,
                           const int* species, const int* atom_graph, const int* graph_natoms,
                           const float* graph_w, const int* senders, const int* receivers, const float* vec_len_4,
                           const double* pos64, const double* cells,
                           const double* E_ref, const float* F_ref,
                           float w_e, float w_f, float inv_accum, double* out_loss) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    try {
        tr->upload_batch(G, N, E, species, atom_graph, graph_natoms, graph_w, senders, receivers, vec_len_4,
                         E_ref, F_ref, pos64, cells);
        const double l = tr->compute_loss_and_backward(w_e, w_f, inv_accum);
        if (out_loss) *out_loss = l;
        return 0;
    } catch (const std::exception& e) {
        tr->last_err = e.what();
        return -1;
    }
}

int mace_ft_step(void* handle, float lr_head, float lr_trunk, float max_grad_norm, float anchor_weight, float ema_decay_cap) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    try { tr->timed_optimizer_step(lr_head, lr_trunk, max_grad_norm, anchor_weight, ema_decay_cap); return 0; }
    catch (const std::exception& e) { tr->last_err = e.what(); return -1; }
}

int mace_ft_save(void* handle, const char* out_path, int use_ema) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr) return -1;
    try { loup_ft::save_model_ft(tr->model, out_path, use_ema != 0); return 0; }
    catch (const std::exception& e) { tr->last_err = e.what(); return -1; }
}

// Introspection helpers for exact finite-difference gradient verification!
int mace_ft_param_meta(void* handle, int idx, char* name_buf, int name_len, int64_t* out_numel, int* out_trainable) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || idx < 0 || idx >= (int)tr->model.params.size()) return -1;
    const auto& p = tr->model.params[idx];
    if (name_buf && name_len > 0) snprintf(name_buf, (size_t)name_len, "%s", p.bundle_key.c_str());
    if (out_numel) *out_numel = p.numel;
    if (out_trainable) *out_trainable = p.trainable ? 1 : 0;
    return 0;
}

int mace_ft_param_get_elem(void* handle, int idx, int64_t elem, float* out_val, float* out_grad) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || idx < 0 || idx >= (int)tr->model.params.size()) return -1;
    const auto& p = tr->model.params[idx];
    if (elem < 0 || elem >= p.numel) return -1;
    if (out_val) FT_CUDA_CHECK(cudaMemcpy(out_val, p.d_val + elem, sizeof(float), cudaMemcpyDeviceToHost));
    if (out_grad) FT_CUDA_CHECK(cudaMemcpy(out_grad, p.d_grad + elem, sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

int mace_ft_param_set_elem(void* handle, int idx, int64_t elem, float val) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    if (!tr || idx < 0 || idx >= (int)tr->model.params.size()) return -1;
    const auto& p = tr->model.params[idx];
    if (elem < 0 || elem >= p.numel) return -1;
    FT_CUDA_CHECK(cudaMemcpy(p.d_val + elem, &val, sizeof(float), cudaMemcpyHostToDevice));
    return 0;
}

const char* mace_ft_last_error(void* handle) {
    auto* tr = reinterpret_cast<loup_ft::TrainerFT*>(handle);
    return tr ? tr->last_err.c_str() : "null handle";
}

}  // extern "C"
