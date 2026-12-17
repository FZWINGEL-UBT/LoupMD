#pragma once
// ============================================================================
// loup_f_soap.cuh — Self-contained GPU Blocked-SOAP + Cautious AMSGrad-Adam
// + Grad-Clip + EMA Host Wrapper for Loup-F v2 Gate 1.
//
// Reuses the battle-tested CUDA Block-Jacobi SOAP kernels from LoupMD
// (`src/train/lrsk/lrsk_full_soap.cuh`, Wave 14.3 + Wave 39) with Loup-proven
// defaults: coupled SOAP betas (0.995/0.995), soap_lr_mult=1.5, refresh=10,
// cautious AMSGrad-Adam on embeddings/T_m/biases/readouts, grad_clip=1.0.
// ============================================================================

#include "loup_f_soap_kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace loup_f_g1 {

#ifndef LFG1_CUDA_CHECK
#define LFG1_CUDA_CHECK(call)                                                    \
    do {                                                                         \
        cudaError_t err__ = (call);                                              \
        if (err__ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(err__));                             \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)
#endif

struct SoapOptConfig {
    double adam_b1      = 0.90;
    double adam_b2      = 0.99;
    double adam_eps     = 1e-8;
    int    cautious     = 1;
    bool   active_caution = false;
    bool   active_soap = false;
    bool   soap_guard = false;
    bool   soap_center = false;
    bool   soap_audit = false;
    double soap_b1      = 0.995;
    double soap_b2      = 0.995;
    double soap_eps     = 1e-8;
    double soap_lr_mult = 1.5;
    double soap_wd      = 0.0;
    int    soap_refresh = 10;
    int    soap_max_dim = 128;
    int    jacobi_sw    = 10;
    double jacobi_tol   = 1e-6;
    double grad_clip    = 1.0;
    double ema_decay    = 0.98;
};

template <typename T>
class LoupFSoapOptimizer {
public:
    SoapOptConfig cfg;
    std::vector<lrsk_opt::PDesc<T>> h_desc;
    std::vector<int> h_adam_pids, h_soap_pids;
    std::vector<lrsk_opt::SoapMat> h_mats;
    std::vector<int2> h_units, h_eig_units;
    int tiny_count = 0, thin_count = 0;

    lrsk_opt::PDesc<T>* d_desc = nullptr;
    int *d_adam_pids = nullptr, *d_soap_pids = nullptr;
    lrsk_opt::SoapMat* d_mats = nullptr;
    int2 *d_units = nullptr, *d_eig_units = nullptr;
    T *d_ws = nullptr, *d_sc = nullptr;
    double* d_norm2 = nullptr;
    unsigned* d_peaks = nullptr;
    std::vector<float> peaks;

    std::vector<T*> owned_bufs;
    long ws_elems = 0;
    int adam_blocks = 0, adam_split_blocks = 0;
    size_t smem_a = 0, smem_eig = 0;
    bool compact_eig = false;
    bool finalized = false;

    ~LoupFSoapOptimizer() { destroy(); }

    void destroy() {
        for (T* p : owned_bufs) if (p) cudaFree(p);
        owned_bufs.clear();
        if (d_desc) { cudaFree(d_desc); d_desc = nullptr; }
        if (d_adam_pids) { cudaFree(d_adam_pids); d_adam_pids = nullptr; }
        if (d_soap_pids) { cudaFree(d_soap_pids); d_soap_pids = nullptr; }
        if (d_mats) { cudaFree(d_mats); d_mats = nullptr; }
        if (d_units) { cudaFree(d_units); d_units = nullptr; }
        if (d_eig_units) { cudaFree(d_eig_units); d_eig_units = nullptr; }
        if (d_ws) { cudaFree(d_ws); d_ws = nullptr; }
        if (d_sc) { cudaFree(d_sc); d_sc = nullptr; }
        if (d_norm2) { cudaFree(d_norm2); d_norm2 = nullptr; }
        if (d_peaks) { cudaFree(d_peaks); d_peaks = nullptr; }
        peaks.clear();
        h_desc.clear(); h_adam_pids.clear(); h_soap_pids.clear();
        h_mats.clear(); h_units.clear(); h_eig_units.clear();
        tiny_count = thin_count = 0;
        ws_elems = 0;
        adam_blocks = adam_split_blocks = 0;
        finalized = false;
    }

    // Register a contiguous GPU parameter array. Returns param id.
    int add_param(T* d_p, T* d_g, T* d_ema, long n, bool is_soap, int is_ro = 0) {
        if (n <= 0) return -1;
        lrsk_opt::PDesc<T> pd{};
        pd.p = d_p; pd.g = d_g; pd.ema = d_ema; pd.n = n;
        pd.is_soap = is_soap ? 1 : 0;
        pd.is_ro = is_ro;
        auto alloc_z = [&](long cnt) -> T* {
            T* ptr = nullptr;
            LFG1_CUDA_CHECK(cudaMalloc(&ptr, (size_t)cnt * sizeof(T)));
            LFG1_CUDA_CHECK(cudaMemset(ptr, 0, (size_t)cnt * sizeof(T)));
            owned_bufs.push_back(ptr);
            return ptr;
        };
        pd.m = alloc_z(n);
        if (is_soap) {
            pd.dir = alloc_z(n);
        } else {
            pd.v = alloc_z(n);
            pd.vmax = alloc_z(n);
        }
        int pid = (int)h_desc.size();
        h_desc.push_back(pd);
        if (is_soap) h_soap_pids.push_back(pid);
        else h_adam_pids.push_back(pid);
        return pid;
    }

    // Register a 2D matrix block (rows x cols, row-major) inside a SOAP param.
    void add_soap_block(int pid, long off, int rows, int cols) {
        if (pid < 0 || rows <= 0 || cols <= 0) return;
        lrsk_opt::SoapMat mt{};
        mt.param = pid;
        mt.off = off;
        // Orient so m <= n (required by lrsk_full_soap.cuh)
        if (rows <= cols) {
            mt.m = rows; mt.n = cols; mt.xi = cols; mt.xj = 1;
        } else {
            mt.m = cols; mt.n = rows; mt.xi = 1; mt.xj = cols;
        }
        mt.pm = (mt.m >= 2 && mt.m <= cfg.soap_max_dim) ? 1 : 0;
        mt.pn = (mt.n >= 2 && mt.n <= cfg.soap_max_dim) ? 1 : 0;
        mt.use_smem = (mt.m <= lrsk_opt::TS && (!mt.pn || mt.n <= lrsk_opt::TS)) ? 1 : 0;
        mt.nch = (mt.use_smem && !mt.pn && mt.n > lrsk_opt::TS) ? ((mt.n + lrsk_opt::TS - 1) / lrsk_opt::TS) : 1;
        mt.to_dir = 0;
        mt.active_only = cfg.active_soap;
        mt.guard = cfg.soap_guard;

        auto reserve = [&](long cnt) -> long {
            long o = ws_elems;
            ws_elems += cnt;
            return o;
        };
        mt.V = reserve((long)mt.m * mt.n);
        if (mt.pm) {
            mt.Lm = reserve((long)mt.m * mt.m);
            mt.Qm = reserve((long)mt.m * mt.m);
            mt.Bm = reserve((long)mt.m * mt.m);
            if (mt.nch > 1) mt.Lp = reserve((long)mt.nch * mt.m * mt.m);
        }
        if (mt.pn) {
            mt.Rn = reserve((long)mt.n * mt.n);
            mt.Qn = reserve((long)mt.n * mt.n);
            mt.Bn = reserve((long)mt.n * mt.n);
        }
        if (!mt.use_smem) {
            int dm = std::max(mt.m, mt.n);
            long sq = std::max((long)mt.m * mt.n, (long)dm * dm);
            mt.W1 = reserve(sq); mt.W2 = reserve(sq);
            mt.W3 = reserve(sq); mt.W4 = reserve(sq);
        }

        int mid = (int)h_mats.size();
        h_mats.push_back(mt);
        for (int ch = 0; ch < mt.nch; ++ch) h_units.push_back(make_int2(mid, ch));
        if (mt.pm) h_eig_units.push_back(make_int2(mid, 0));
        if (mt.pn) h_eig_units.push_back(make_int2(mid, 1));
    }

    void finalize() {
        if (finalized) return;
        LFG1_CUDA_CHECK(cudaMalloc(&d_desc, std::max<size_t>(1, h_desc.size()) * sizeof(lrsk_opt::PDesc<T>)));
        if (!h_desc.empty())
            LFG1_CUDA_CHECK(cudaMemcpy(d_desc, h_desc.data(), h_desc.size() * sizeof(lrsk_opt::PDesc<T>), cudaMemcpyHostToDevice));
        if (!h_adam_pids.empty()) {
            // Keep the original pid list. Only large models append a packed
            // (pid, tile) schedule and sign counts, optionally support.
            for (int pid : h_adam_pids) {
                const long n = h_desc[pid].n;
                if (n > lrsk_opt::kAdamLocal)
                    adam_split_blocks += (std::min<long>(n, lrsk_opt::kAdamStride) + 255) / 256;
                else
                    ++adam_blocks;
            }
            adam_blocks += adam_split_blocks;
            const size_t extra = adam_split_blocks ? 2 * adam_blocks + (1+cfg.active_caution)*h_desc.size() : 0;
            LFG1_CUDA_CHECK(cudaMalloc(&d_adam_pids, (h_adam_pids.size() + extra) * sizeof(int)));
            LFG1_CUDA_CHECK(cudaMemcpy(d_adam_pids, h_adam_pids.data(), h_adam_pids.size() * sizeof(int), cudaMemcpyHostToDevice));
            if (adam_split_blocks) {
                std::vector<int> tiles;
                tiles.reserve(2 * adam_blocks);
                for (int pid : h_adam_pids) {
                    const long n = h_desc[pid].n;
                    if (n <= lrsk_opt::kAdamLocal) continue;
                    for (int off = 0; off < n && off < lrsk_opt::kAdamStride; off += 256)
                        tiles.insert(tiles.end(), {pid, off});
                }
                for (int pid : h_adam_pids)
                    if (h_desc[pid].n <= lrsk_opt::kAdamLocal) tiles.insert(tiles.end(), {pid, 0});
                LFG1_CUDA_CHECK(cudaMemcpy(d_adam_pids + h_adam_pids.size(), tiles.data(), tiles.size() * sizeof(int), cudaMemcpyHostToDevice));
            }
        }
        if (!h_soap_pids.empty()) {
            LFG1_CUDA_CHECK(cudaMalloc(&d_soap_pids, h_soap_pids.size() * sizeof(int)));
            LFG1_CUDA_CHECK(cudaMemcpy(d_soap_pids, h_soap_pids.data(), h_soap_pids.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (!h_mats.empty()) {
            if (cfg.soap_audit) {
                peaks.resize(h_mats.size());
                LFG1_CUDA_CHECK(cudaMalloc(&d_peaks,peaks.size()*sizeof(unsigned)));
                LFG1_CUDA_CHECK(cudaMemset(d_peaks,0,peaks.size()*sizeof(unsigned)));
                for (size_t j=0;j<h_mats.size();++j) h_mats[j].peak=d_peaks+j;
            }
            LFG1_CUDA_CHECK(cudaMalloc(&d_mats, h_mats.size() * sizeof(lrsk_opt::SoapMat)));
            LFG1_CUDA_CHECK(cudaMemcpy(d_mats, h_mats.data(), h_mats.size() * sizeof(lrsk_opt::SoapMat), cudaMemcpyHostToDevice));
        }
        if (!h_units.empty()) {
            if constexpr (std::is_same_v<T, float>) {
                // Subdivide only the independent update grid; matrix offsets,
                // chunk order within Lp and the eigensolver grid stay intact.
                auto thin = [&](int2 u) {
                    const auto& a = h_mats[u.x];
                    const int m = a.m, n = a.n;
                    return a.pm && a.pn && !a.to_dir && m <= 16 && n <= 128 &&
                           4*m*n + m*m + n*(n+1) <= 2 * lrsk_opt::TS * lrsk_opt::LDV;
                };
                auto mid = std::partition(h_units.begin(), h_units.end(), [&](int2 u) {
                    return h_mats[u.x].n <= 5 && thin(u);
                });
                tiny_count = int(mid - h_units.begin());
                thin_count = int(std::partition(mid, h_units.end(), thin) - mid);
            }
            LFG1_CUDA_CHECK(cudaMalloc(&d_units, h_units.size() * sizeof(int2)));
            LFG1_CUDA_CHECK(cudaMemcpy(d_units, h_units.data(), h_units.size() * sizeof(int2), cudaMemcpyHostToDevice));
        }
        if (!h_eig_units.empty()) {
            LFG1_CUDA_CHECK(cudaMalloc(&d_eig_units, h_eig_units.size() * sizeof(int2)));
            LFG1_CUDA_CHECK(cudaMemcpy(d_eig_units, h_eig_units.data(), h_eig_units.size() * sizeof(int2), cudaMemcpyHostToDevice));
        }
        if (ws_elems > 0) {
            LFG1_CUDA_CHECK(cudaMalloc(&d_ws, (size_t)ws_elems * sizeof(T)));
            LFG1_CUDA_CHECK(cudaMemset(d_ws, 0, (size_t)ws_elems * sizeof(T)));
            for (const auto& mt : h_mats) {
                if (mt.pm) {
                    int nb = (mt.m * mt.m + 255) / 256;
                    lrsk_opt::k_init_eye<T><<<nb, 256>>>(d_ws + mt.Qm, mt.m);
                }
                if (mt.pn) {
                    int nb = (mt.n * mt.n + 255) / 256;
                    lrsk_opt::k_init_eye<T><<<nb, 256>>>(d_ws + mt.Qn, mt.n);
                }
            }
            LFG1_CUDA_CHECK(cudaDeviceSynchronize());
        }
        LFG1_CUDA_CHECK(cudaMalloc(&d_sc, 8 * sizeof(T)));
        LFG1_CUDA_CHECK(cudaMalloc(&d_norm2, sizeof(double)));

        smem_a = (size_t)(2 * lrsk_opt::TS * lrsk_opt::LDV) * sizeof(T);
        smem_eig = smem_a;
        // One launch covers both sides of all active matrices. Compact FP32
        // tiles include Qt; any larger side keeps the entire grid generic.
        // FP64 and dimensions above 128 use global Jacobi scratch.
        if constexpr (std::is_same<T, float>::value) {
            int max_d = 0;
            bool shared_large = false;
            for (const auto& u : h_eig_units) {
                const auto& mt = h_mats[u.x];
                const int d = u.y == 0 ? mt.m : mt.n;
                max_d = std::max(max_d, d);
                shared_large |= d > lrsk_opt::TS && d <= 128;
            }
            compact_eig = max_d > lrsk_opt::TS && max_d <= lrsk_opt::kSoapCompactDim;
            if (shared_large) {
                const int tile = compact_eig ? lrsk_opt::kSoapCompactFloats : 128 * lrsk_opt::kSoapLD128;
                smem_eig = std::max(smem_a, tile * sizeof(float));
            }
        }
        // Dynamic shared memory above the 48 KiB default requires an explicit
        // per-function opt-in on Ada (sm_89) and later. FP64 needs it for ALL
        // THREE kernels (smem_a = 2*64*68*8 = 69632 B); FP32 needs it for the
        // large-d eig path (128*129*4 = 66048 B). Set it whenever required.
        auto opt_in = [&](const void* fn, size_t smem) {
            if (smem > 48 * 1024) {
                LFG1_CUDA_CHECK(cudaFuncSetAttribute(
                    fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
            }
        };
        opt_in((const void*)lrsk_opt::k_soap_a<T>, smem_a);
        opt_in((const void*)lrsk_opt::k_soap_ap<T>, smem_a);
        if (compact_eig)
            opt_in((const void*)lrsk_opt::k_soap_eig<T, false, false, true>, smem_eig);
        else
            opt_in((const void*)lrsk_opt::k_soap_eig<T>, smem_eig);
        finalized = true;
    }

    void matrix_pass(double lr, bool covariance, bool apply) {
        if constexpr (std::is_same_v<T, float>) {
            // n <= 5: all four rectangles and both bases fit in 155 words,
            // with at most 25 outputs per stage (one warp rather than eight).
            if (tiny_count)
                lrsk_opt::k_soap_thin<true><<<tiny_count, 32, 160 * sizeof(float)>>>(
                    d_mats, d_units, d_desc, d_sc, d_ws, lr, cfg.soap_b2, cfg.soap_eps, covariance, apply);
            if (thin_count)
                lrsk_opt::k_soap_thin<false><<<thin_count, 256, smem_a>>>(
                    d_mats, d_units + tiny_count, d_desc, d_sc, d_ws, lr, cfg.soap_b2, cfg.soap_eps, covariance, apply);
        }
        const int offset = tiny_count + thin_count, count = (int)h_units.size() - offset;
        if (!count) return;
        if (covariance)
            lrsk_opt::k_soap_a<T><<<count, 256, smem_a>>>(
                d_mats, d_units + offset, d_desc, d_sc, d_ws, lr, cfg.soap_b2, cfg.soap_eps, !apply);
        else
            lrsk_opt::k_soap_ap<T><<<count, 256, smem_a>>>(
                d_mats, d_units + offset, d_desc, d_sc, d_ws, lr, cfg.soap_b2, cfg.soap_eps);
    }

    template<bool Active>
    void adam_step(const int* tiles,int* totals) {
        lrsk_opt::k_caut_adam_compact<T,Active><<<adam_blocks,256>>>(
            d_desc,d_adam_pids,d_sc,cfg.adam_b1,cfg.adam_b2,cfg.adam_eps,cfg.cautious,tiles,totals);
        if (totals)
            lrsk_opt::k_caut_adam_apply<T,Active><<<adam_split_blocks,256>>>(
                d_desc,tiles,totals,d_sc,cfg.adam_eps);
    }

    // Read only at evaluation boundaries. Positive floats have the same
    // ordering as their unsigned representations, including across chunks.
    void collect_peaks() {
        if (!d_peaks) return;
        const size_t bytes=peaks.size()*sizeof(unsigned);
        LFG1_CUDA_CHECK(cudaMemcpy(peaks.data(),d_peaks,bytes,cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemsetAsync(d_peaks,0,bytes));
    }

    void step(double lr, int step_t) {
        if (!finalized) finalize();
        if (h_desc.empty()) return;

        LFG1_CUDA_CHECK(cudaMemset(d_norm2, 0, sizeof(double)));
        dim3 gnorm(4, (unsigned)h_desc.size(), 1);
        lrsk_opt::k_grad_norm2<T><<<gnorm, 256>>>(d_desc, (int)h_desc.size(), d_norm2);
        lrsk_opt::k_opt_prep<T><<<1, 1>>>(
            d_norm2, cfg.grad_clip, lr, cfg.adam_b1, cfg.adam_b2,
            cfg.soap_b1, cfg.soap_b2, cfg.ema_decay, step_t, cfg.soap_center, d_sc);

        if (adam_blocks) {
            const int* tiles = adam_split_blocks ? d_adam_pids + h_adam_pids.size() : nullptr;
            int* totals = adam_split_blocks && cfg.cautious ? d_adam_pids + h_adam_pids.size() + 2 * adam_blocks : nullptr;
            if (totals) LFG1_CUDA_CHECK(cudaMemsetAsync(totals,0,(1+cfg.active_caution)*h_desc.size()*sizeof(int)));
            if (cfg.active_caution) adam_step<true>(tiles,totals);
            else adam_step<false>(tiles,totals);
        }
        if (!h_soap_pids.empty() && !h_units.empty()) {
            dim3 gprep(4, (unsigned)h_soap_pids.size(), 1);
            lrsk_opt::k_soap_prep_params<T><<<gprep, 256>>>(
                d_desc, d_soap_pids, d_sc, lr, cfg.soap_lr_mult, cfg.soap_wd, cfg.soap_b1);
            const int do_ref = ((step_t == 1) || (step_t % std::max(1, cfg.soap_refresh) == 0)) ? 1 : 0;
            const double eff_lr = lr * cfg.soap_lr_mult;
            matrix_pass(eff_lr, true, !do_ref);
            if (do_ref) {
                if (!h_eig_units.empty()) {
                    if (compact_eig)
                        lrsk_opt::k_soap_eig<T, false, false, true><<<(int)h_eig_units.size(), 256, smem_eig>>>(
                            d_mats, d_eig_units, d_ws, cfg.jacobi_sw, cfg.jacobi_tol);
                    else
                        lrsk_opt::k_soap_eig<T><<<(int)h_eig_units.size(), 256, smem_eig>>>(
                            d_mats, d_eig_units, d_ws, cfg.jacobi_sw, cfg.jacobi_tol);
                }
                matrix_pass(eff_lr, false, true);
            }
        }
    }
};

} // namespace loup_f_g1
