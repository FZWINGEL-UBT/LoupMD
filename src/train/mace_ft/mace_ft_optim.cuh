#pragma once
// Optimizer of the CUDA fine-tune trainer: the stored configuration and, for soap (OptimFT::build / step), the plan
// of SOAP block stacks (mace_ft_soap.cuh's engine), the Adam part on the other tensors (the distillation header's
// k_caut_adam_compact) and the learning-rate groups. adamw and adam keep TrainerFT::optimizer_step's kernel.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mace_ft_kernels.cuh"
#include "mace_ft_opt_config.h"
#include "mace_ft_soap.cuh"
#include "mace_ft_types.hpp"
#include "train/lrsk/lrsk_full_soap.cuh"

namespace loup_ft {

enum OptKind { OPT_ADAMW = 0, OPT_ADAM = 1, OPT_SOAP = 2 };

// The defaults are the constants optimizer_step used before the options existed.
inline MaceFtOptConfig default_opt_config() {
    MaceFtOptConfig c{};
    c.kind = OPT_ADAMW;
    c.beta1 = 0.9f; c.beta2 = 0.999f; c.eps = 1e-8f; c.weight_decay = 1e-6f;
    c.soap_beta1 = 0.95; c.soap_beta2 = 0.95; c.soap_eps = 1e-8; c.muon_lr_mult = 1.0; c.jacobi_tol = 1e-7;
    c.soap_every = 10; c.soap_f64 = 1; c.soap_jacobi = 0; c.soap_max_dim = 0; c.jacobi_sweeps = 30;
    return c;
}

// grad += coeff (val - anchor): the anchor term of the loss, which the soap step adds before the clip norm.
__global__ void add_anchor_grad_kernel(int64_t n, float coeff, const float* __restrict__ val,
                                       const float* __restrict__ anchor, float* __restrict__ grad) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) grad[i] += coeff * (val[i] - anchor[i]);
}

struct CudaFree {
    void operator()(void* p) const noexcept { cudaFree(p); }
};
using DevPtr = std::unique_ptr<void, CudaFree>;
struct CudaEventDestroy {
    void operator()(cudaEvent_t e) const noexcept { cudaEventDestroy(e); }
};
using EventPtr = std::unique_ptr<CUevent_st, CudaEventDestroy>;

struct OptimFT {
    MaceFtOptConfig cfg = default_opt_config();

    // soap only, set up by build(). plan: the SOAP block stacks in tensor order (SoapBlock::param indexes
    // ModelFT::params); every other trainable tensor is an Adam tensor of its learning-rate group.
    struct Group { bool is_head; float lr_scale; int adam0, n_adam; };  // adam0, n_adam: its range of adam_pids
    std::vector<SoapBlock> plan;
    std::vector<Group> groups;
    std::unique_ptr<SoapEngine> soap;
    int refreshes = 0;
    int64_t soap_tensors = 0, soap_weights = 0, adam_tensors = 0, adam_weights = 0, total_trainable = 0;

    // Device memory the optimizer allocated besides the engine's: descriptors, scalars, AMSGrad maxima.
    size_t state_bytes() const { return (soap ? soap->state_bytes() : 0) + own_bytes_; }

    // Time of all soap steps so far, refreshes included (ms, CUDA events on the stream around each step). The last
    // step's time is read here or at the next step, so a step does not wait for its own end.
    double opt_ms() {
        settle_opt_time();
        return opt_ms_;
    }

    // The plan (block table of the design, §2), the Adam descriptors, the groups and the engine's state. Throws with
    // the engine's message on a bad soap value (SoapEngine::init validates them) and on a missing cuSOLVER.
    void build(ModelFT& model, cublasHandle_t cublas, cudaStream_t stream) {
        const int P = (int)model.params.size();
        std::vector<std::vector<SoapBlock>> blocks((size_t)P);
        auto add = [&](int idx, int b, int m, int n) {  // a contiguous [b, m, n] stack over the whole tensor
            if (idx < 0 || !model.params[idx].trainable || model.params[idx].numel == 0) return;
            if ((int64_t)b * m * n != model.params[idx].numel)
                throw std::runtime_error("mace_ft soap: " + model.params[idx].bundle_key + " has " +
                                         std::to_string(model.params[idx].numel) + " elements, not " +
                                         std::to_string(b) + " x " + std::to_string(m) + " x " + std::to_string(n));
            blocks[idx].push_back(SoapBlock{idx, b, m, n, 0, (int64_t)m * n, n, 1, true, true});
        };
        for (const LayerFT& L : model.layers) {
            const int Ss = L.sc_species ? model.S : 1, Sp = L.prod_species ? model.S : 1;
            // A first_hidden layer computes lin from first_C0 and never reads W_lin, nor W_up unless kind 4 needs x
            // for W_res: those tensors get no gradient, so they stay with Adam (a zero step) and hold no SOAP state.
            for (int l = 0; l <= L.lmax_x; ++l) {
                if (!L.first_hidden || L.kind == 4) add(L.p_W_up[l], 1, L.C_in, L.C_x);
                add(L.p_W_res[l], 1, L.C_x, L.lin_cols[l]);
            }
            for (int l = 0; l < 4; ++l) {
                // W_lin [n_l3 C_x, lin_cols] is path-major: lin = mid W_lin, and the conv forward stores path slot k,
                // channel c at column k C_x + c of mid (ft_gconv_fwd_kernel: l3_slot * C + c). So path k's block
                // [C_x, lin_cols] is rows k C_x .. (k + 1) C_x - 1: batch stride C_x lin_cols.
                if (!L.first_hidden) add(L.p_W_lin[l], L.n_l3[l], L.C_x, L.lin_cols[l]);
                add(L.p_W_skip_msg[l], model.S, L.C_msg, L.C_msg);
                add(L.p_W_2[l], 1, L.C_msg, L.C_msg);
            }
            for (int l = 0; l < 3; ++l) {
                add(L.p_W_p[l], 1, L.C_out, L.C_out);
                add(L.p_W_sc[l], Ss, L.C_in, L.C_out);
            }
            // prod_w [Sp, segw, C_msg] holds the factored contraction weights (sc_factored.fold_weights: w' = w K per
            // output irrep), whose rows do not keep e3nn's weights_max (SOAP on PyTorch) apart from the lower orders
            // (Adam): within an output irrep the degree-3 rows interleave with the degree-2 ones (MH-1 and OMAT-0
            // layer 0, output 0e: degrees 1 2 3 2 3 2 3 2 3 3 3 3 3), so no strided view holds the highest-
            // correlation rows. Each species' whole [segw, C_msg] is one block.
            add(L.p_prod_w, Sp, L.prod_segw, L.C_msg);
        }

        std::vector<lrsk_opt::PDesc<float>> desc;
        std::vector<std::vector<int>> members;  // per group: indices into desc
        int64_t adam_elems = 0;
        for (int i = 0; i < P; ++i) {
            ParamTensor& p = model.params[i];
            if (!p.trainable || p.numel == 0) continue;
            total_trainable += p.numel;
            size_t g = 0;
            while (g < groups.size() && !(groups[g].is_head == p.is_head && groups[g].lr_scale == p.lr_scale)) ++g;
            if (g == groups.size()) {
                groups.push_back(Group{p.is_head, p.lr_scale, 0, 0});
                members.emplace_back();
            }
            if (!blocks[i].empty()) {
                plan.insert(plan.end(), blocks[i].begin(), blocks[i].end());
                ++soap_tensors;
                soap_weights += p.numel;
                continue;
            }
            members[g].push_back((int)desc.size());
            desc.push_back(lrsk_opt::PDesc<float>{p.d_val, p.d_grad, p.d_ema, p.d_m, p.d_v, nullptr, nullptr,
                                                  (long)p.numel, 0, 0});
            ++adam_tensors;
            adam_weights += p.numel;
            adam_elems += p.numel;
        }

        norm_ = alloc(sizeof(double), "the gradient norm");
        sc_ = alloc(8 * std::max<size_t>(groups.size(), 1) * sizeof(float), "the step scalars");
        if (cfg.amsgrad && adam_elems > 0) {
            vmax_ = alloc((size_t)adam_elems * sizeof(float), "the AMSGrad maxima");
            soap_k::check(cudaMemsetAsync(vmax_.get(), 0, (size_t)adam_elems * sizeof(float), stream), "cudaMemset");
            int64_t o = 0;
            for (auto& d : desc) {
                d.vmax = (float*)vmax_.get() + o;
                o += d.n;
            }
        }
        std::vector<int> pids;
        for (size_t g = 0; g < groups.size(); ++g) {
            groups[g].adam0 = (int)pids.size();
            groups[g].n_adam = (int)members[g].size();
            pids.insert(pids.end(), members[g].begin(), members[g].end());
        }
        if (!desc.empty()) {
            desc_ = alloc(desc.size() * sizeof(desc[0]), "the Adam descriptors");
            pids_ = alloc(pids.size() * sizeof(int), "the Adam descriptors");
            soap_k::check(cudaMemcpy(desc_.get(), desc.data(), desc.size() * sizeof(desc[0]), cudaMemcpyHostToDevice),
                          "cudaMemcpy");
            soap_k::check(cudaMemcpy(pids_.get(), pids.data(), pids.size() * sizeof(int), cudaMemcpyHostToDevice),
                          "cudaMemcpy");
        }
        io_.assign((size_t)P, SoapBlockIO{nullptr, nullptr, nullptr, 0.0});
        for (const SoapBlock& b : plan) {
            const ParamTensor& p = model.params[b.param];
            io_[b.param] = SoapBlockIO{p.d_val, p.d_grad, p.d_ema, 0.0};
        }

        for (EventPtr* e : {&opt_ev0_, &opt_ev1_}) {
            cudaEvent_t ev = nullptr;
            soap_k::check(cudaEventCreate(&ev), "cudaEventCreate");
            e->reset(ev);
        }
        soap = std::make_unique<SoapEngine>();
        soap->init(plan, cfg, cublas, stream);  // validates the soap values (an empty plan too)
        pre_sides_ = 2 * (int)plan.size() - soap->unpreconditioned_sides();
        const char* dbg = std::getenv("LOUP_DEBUG_SOAP");
        debug_ = dbg && *dbg && *dbg != '0';
        fprintf(stderr,
                "mace_ft soap: SOAP on %lld tensors (%lld weights, %zu block stacks), Adam on %lld (%lld) in %zu "
                "learning-rate groups; %s %s; state %.1f MB; %d of %zu sides unpreconditioned (soap_max_dim %d)\n",
                (long long)soap_tensors, (long long)soap_weights, plan.size(), (long long)adam_tensors,
                (long long)adam_weights, groups.size(), cfg.soap_f64 ? "float64" : "float32",
                cfg.soap_jacobi ? "jacobi" : "eigh", state_bytes() / 1e6, soap->unpreconditioned_sides(),
                2 * plan.size(), cfg.soap_max_dim);
    }

    // One soap step at global step t (1-based, increasing). d_gnorm_acc: the trainer's norm accumulator, or null
    // (the optimizer's own then). After a step that throws part-way the state is no longer consistent (statistics
    // or moments may hold this step's gradient already), so every later step is refused.
    void step(ModelFT& model, int t, float lr_head, float lr_trunk, float max_grad_norm, float anchor_weight,
              float ema_cap, double* d_gnorm_acc, cudaStream_t stream) {
        if (!soap) throw std::runtime_error("mace_ft: the soap optimizer is not set up");
        if (failed_)
            throw std::runtime_error("mace_ft soap: an earlier step failed part-way, so the optimizer state is no "
                                     "longer consistent; create a new trainer");
        if (t <= last_t_)
            throw std::runtime_error("mace_ft soap: step " + std::to_string(t) + " after step " +
                                     std::to_string(last_t_));
        try {
            settle_opt_time();
            soap_k::check(cudaEventRecord(opt_ev0_.get(), stream), "cudaEventRecord");
            step_impl(model, t, lr_head, lr_trunk, max_grad_norm, anchor_weight, ema_cap,
                      d_gnorm_acc ? d_gnorm_acc : (double*)norm_.get(), stream);
            soap_k::check(cudaEventRecord(opt_ev1_.get(), stream), "cudaEventRecord");
            opt_pending_ = true;
        } catch (...) {
            failed_ = true;
            throw;
        }
        last_t_ = t;
    }

 private:
    void settle_opt_time() {
        if (!opt_pending_) return;
        opt_pending_ = false;
        float ms = 0.0f;
        soap_k::check(cudaEventSynchronize(opt_ev1_.get()), "cudaEventSynchronize");
        soap_k::check(cudaEventElapsedTime(&ms, opt_ev0_.get(), opt_ev1_.get()), "cudaEventElapsedTime");
        opt_ms_ += ms;
    }

    DevPtr alloc(size_t bytes, const char* what) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, std::max<size_t>(bytes, 1));
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            throw std::runtime_error(std::string("mace_ft soap: could not allocate ") + what + " on the GPU (" +
                                     cudaGetErrorString(e) + ")");
        }
        own_bytes_ += bytes;
        return DevPtr(p);
    }

    void step_impl(ModelFT& model, int t, float lr_head, float lr_trunk, float max_grad_norm, float anchor_weight,
                   float ema_cap, double* d_norm, cudaStream_t stream) {
        // 1-3. The anchor term (the same coefficient as the AdamW path), the frozen elements' gradients zeroed (after
        // the anchor, so they stay zero whatever the values), and the clip norm of grad * lr_scale.
        soap_k::check(cudaMemsetAsync(d_norm, 0, sizeof(double), stream), "cudaMemsetAsync");
        const float coeff = (anchor_weight > 0.0f && total_trainable > 0)
                                ? (2.0f * anchor_weight / (float)total_trainable) : 0.0f;
        for (ParamTensor& p : model.params) {
            if (!p.trainable || p.numel == 0) continue;
            const unsigned grid = (unsigned)((p.numel + 255) / 256);
            if (coeff > 0.0f)
                add_anchor_grad_kernel<<<grid, 256, 0, stream>>>(p.numel, coeff, p.d_val, p.d_anchor, p.d_grad);
            for (const auto& fr : p.frozen)
                soap_k::check(cudaMemsetAsync(p.d_grad + fr.first, 0, (size_t)fr.second * sizeof(float), stream),
                              "cudaMemsetAsync");
            grad_norm_sq_kernel<<<grid, 256, 0, stream>>>(p.numel, p.lr_scale, p.d_grad, d_norm);
        }
        // 4. Per learning-rate group: clip factor, bias corrections and EMA decay into the group's scalars, then the
        // group's Adam tensors (k_caut_adam_compact scales the gradient by sc[0] itself).
        float* sc = (float*)sc_.get();
        for (size_t g = 0; g < groups.size(); ++g) {
            const Group& G = groups[g];
            const float lr = (G.is_head ? lr_head : lr_trunk) * G.lr_scale;
            lrsk_opt::k_opt_prep<float><<<1, 1, 0, stream>>>(d_norm, max_grad_norm, lr, cfg.beta1, cfg.beta2,
                                                            cfg.soap_beta1, cfg.soap_beta2, ema_cap, t, sc + 8 * g);
            if (G.n_adam > 0)
                lrsk_opt::k_caut_adam_compact<float><<<G.n_adam, 256, 0, stream>>>(
                    (const lrsk_opt::PDesc<float>*)desc_.get(), (const int*)pids_.get() + G.adam0, sc + 8 * g,
                    cfg.beta1, cfg.beta2, cfg.eps, cfg.cautious);
        }
        soap_k::check(cudaGetLastError(), "the Adam part");
        // 5. Every SOAP block at once, each at its tensor's group rate: the engine multiplies by muon_lr_mult itself
        // (SoapEngine's apply, alpha = -lr * muon_lr_mult), so the rate here is the group's, as MuonAdam's lr.
        // The clip factor and the EMA's 1 - decay are the same in every group's scalars (sc[0], sc[3]).
        if (!plan.empty()) {
            for (const SoapBlock& b : plan) {
                const ParamTensor& p = model.params[b.param];
                io_[b.param].lr = (double)((p.is_head ? lr_head : lr_trunk) * p.lr_scale);
            }
            const bool refresh = pre_sides_ > 0 && (t - 1) % cfg.soap_every == 0;
            soap->step(t, io_, sc, sc + 3);
            if (refresh) {
                ++refreshes;
                if (refreshes == 1 || debug_)
                    fprintf(stderr, "mace_ft soap: refresh of %d sides at step %d took %.1f ms\n", pre_sides_, t,
                            soap->last_refresh_ms());
            }
        }
        // 6-7. The frozen elements back to their pretrained values, then every trainable gradient to zero.
        for (ParamTensor& p : model.params) {
            if (!p.trainable || p.numel == 0) continue;
            for (const auto& fr : p.frozen) {
                const size_t bytes = (size_t)fr.second * sizeof(float);
                soap_k::check(cudaMemcpyAsync(p.d_val + fr.first, p.d_anchor + fr.first, bytes,
                                              cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync");
                soap_k::check(cudaMemcpyAsync(p.d_ema + fr.first, p.d_anchor + fr.first, bytes,
                                              cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync");
            }
            soap_k::check(cudaMemsetAsync(p.d_grad, 0, (size_t)p.numel * sizeof(float), stream), "cudaMemsetAsync");
        }
        soap_k::check(cudaGetLastError(), "the soap step");
    }

    DevPtr norm_, sc_, vmax_, desc_, pids_;
    EventPtr opt_ev0_, opt_ev1_;   // around the last step; opt_pending_ until its time is added to opt_ms_
    double opt_ms_ = 0.0;
    bool opt_pending_ = false;
    size_t own_bytes_ = 0;
    std::vector<SoapBlockIO> io_;  // indexed by tensor; lr set per step
    int pre_sides_ = 0;            // preconditioned sides: a refresh step runs an eigensolver when > 0
    int last_t_ = 0;
    bool failed_ = false, debug_ = false;
};

}  // namespace loup_ft
