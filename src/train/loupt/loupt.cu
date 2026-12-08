// Loup-T native trainer: a CUDA C++ trainer without PyTorch (owner, 30 Nov 2026). Spec: plans/loup-t-spec.md.
//
// Build (WSL):  nvcc -O3 -std=c++17 -arch=sm_120 src/train/loupt/loupt.cu -lcublas -o build/loupt_train
//               (-DLOUPT_F64 for the float64 build used by --gradcheck)
// Usage: loupt_train --train train.xyz --valid valid.xyz [--test t.xyz] [--extra name=path ...] --out DIR
//        [model: --rc 4.0 --nb 8 --lmax 2 --C 32 --K2 16 --K3 0 --H 64 --layer2 none|S --Cm 16 --H2 32 ...]
//        [recipe: --epochs 1200 --bs 4 --lr-peak 0.008 --lr-final 1e-4 --w-stress 30 --w-ei 1 --mol-loss 18 ...]
//        --gradcheck  (float64 build): forces, stress and parameter gradients against central differences, and frame 0's
//                     energy under a rotation
//        --k3g 123:8,233:8  generic triple products of layer 1's l projections (Gaunt-coupled, trainer only); a path's
//                           /xyz (e.g. 123:8/ppp) puts slots on the power spectrum's P (p) / Q (q) columns, n = new

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "loupt_host.hpp"
#include "loupt_kernels.cuh"
#include "loupt_fused.cuh"
#if !defined(LOUPT_F64) && (!defined(LOUPT_NO_TC) || defined(LOUPT_ENABLE_WS))
#ifdef LOUPT_WS_SPLIT
#define LOUPT_WS_HOST_ONLY
#endif
#include <cub/cub.cuh>
#include "loupt_ws.cuh"
#ifndef LOUPT_WS_SPLIT
#include "loupt_ws_part.cu"
#endif
#endif
#if LOUPT_MAXL > 3 && !defined(LOUPT_NO_TC) && !defined(LOUPT_F64)
#error "-DLOUPT_MAXL=4 is a trainer build: add -DLOUPT_NO_TC (the engine's per-l arrays stop at l 3)"
#endif
#ifndef LOUPT_NO_TC
#include "loupt_tc.cuh"
#include "loupt_tc_b2s.cuh"
#include "loupt_tc_b2e.cuh"
#include "loupt_tc_b2v.cuh"
#include "loupt_tc_b2vt.cuh"
#include "loupt_tc_b2vt_c16.cuh"
#include "loupt_tc_b2p.cuh"
#include "loupt_tc_v16.cuh"
#endif
#include "../lrsk/lrsk_full_soap.cuh"

#define CK(x)                                                                                          \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)
#define CKB(x)                                                                                \
    do {                                                                                      \
        cublasStatus_t s_ = (x);                                                              \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                    \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s_);    \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace loupt {

#ifdef LOUPT_F64
using Real = double;
#else
using Real = float;
#endif

using Clock = std::chrono::steady_clock;
inline double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
inline int nblk(long n, int b = 256) { return (int)((n + b - 1) / b); }

template <typename U>
struct Buf {
    U* p = nullptr;
    size_t n = 0;
    void alloc(size_t m) {
        if (m <= n) return;
        if (p) CK(cudaFree(p));
        CK(cudaMalloc(&p, std::max<size_t>(m, 1) * sizeof(U)));
        n = m;
    }
    void zero(size_t m, cudaStream_t s) { if (m) CK(cudaMemsetAsync(p, 0, m * sizeof(U), s)); }
    void up(const std::vector<U>& h) { alloc(h.size()); if (!h.empty()) CK(cudaMemcpy(p, h.data(), h.size() * sizeof(U), cudaMemcpyHostToDevice)); }
    void down(std::vector<U>& h, size_t m) const { h.resize(m); if (m) CK(cudaMemcpy(h.data(), p, m * sizeof(U), cudaMemcpyDeviceToHost)); }
    void release() { if (p) { cudaFree(p); p = nullptr; n = 0; } }
    ~Buf() { if (p) cudaFree(p); }
};

// row-major C[M,N] = alpha op(A) op(B) + beta C
template <typename T>
void gemm(cublasHandle_t h, bool tA, bool tB, int M, int N, int K, T alpha, const T* A, int lda, const T* B, int ldb, T beta, T* C, int ldc);
template <>
void gemm<float>(cublasHandle_t h, bool tA, bool tB, int M, int N, int K, float alpha, const float* A, int lda, const float* B, int ldb,
                 float beta, float* C, int ldc) {
    if (M == 0 || N == 0) return;
    CKB(cublasSgemm(h, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc));
}
template <>
void gemm<double>(cublasHandle_t h, bool tA, bool tB, int M, int N, int K, double alpha, const double* A, int lda, const double* B,
                  int ldb, double beta, double* C, int ldc) {
    if (M == 0 || N == 0) return;
    CKB(cublasDgemm(h, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc));
}
#if !defined(LOUPT_F64) && (!defined(LOUPT_NO_TC) || defined(LOUPT_ENABLE_WS))
#include "loupt_ws_md.cuh"
#endif

// ============================================================================================ options
struct Opts {
    double rc = 4.0, rc1 = 0.0, rc2 = 0.0, warp = 2.0, a0 = 0.05, kappa = 16.0;
    double ron = 0.0, ron2 = -1.0;  // --ron / --ron2: flat-top switch onsets (0: polynomial envelope; ron2 -1: as ron)
    int ang_lmin = 1;  // --rc-ang-lmin L: --rc-ang switches l >= L only
    double rc_ang = 0.0, ron_ang = -1.0;  // --rc-ang / --ron-ang: layer 1's l >= 1 harmonics off from ron_ang to rc_ang (0: off)
    std::string b2v_terms = "dtlg";  // --b2v-terms: B2-V filters kept (d Wvd, t Wvt, l Wvl, g Wvg); others frozen at 0
    int b2v_bilin = 0;  // --b2v-bilin 1: zero-extra-edge B2-V bilinear/quadratic invariants (xm*ms, ms*ms, cross-channel v)
    int l0 = 0, l0dip = 1, l0c = 0;  // --l0 nb0 (MicroHop-L layer 0: linear sender features inside --r0; 0 off), --l0-dip
    int l0dir = 0;  // --l0-dir 1: + directional sender columns tau_e = p_j . u_e (A1, 3 Dec 2026)
    int l0quad = 0; // --l0-quad 1: + quadrupole sender columns q_e = Q_j : s_2(u_e) (A1, 4 Dec 2026)
    int l0vec = 0;  // --l0-vec Cv0: A1 Form (b) vector sender columns T[lm, c, a, n] recoupled via CG into A[0..min(L,2)]
    int l0mlp = 0, l0mlpc = 1;  // --l0-mlp H0 --l0-mlp-c C0nl: nonlinear per-atom L0 SiLU MLP (0 off; --l0-c -1: MLP-only L0)
    int l0sweepb = 0;  // --l0-sweepb 1: A10 Layer 0+ Sweep B code-weighted moments p_i = sum R_p(r) c_j u_ij (feeds --l0-vec)
    double r0b = 4.0;  // --r0b: Sweep B cutoff (in (0, rc])
    int l0cs = 0;  // --l0-cs 1: --l0-c also mixes the sender-species one-hot columns (no per-species blocks: C1 sees c0 nb columns)
    double r0 = 3.1, r0_short = 0.0;  // --l0-c c0: compressed columns; --r0-short: optional second short-range L0 bank (Idea 4)
    int basis_r2 = 0;  // --basis-r2 1: E1 solid harmonics Y_lm(vec/rc) + s=(r/rc)^2 radial (zero rsqrtf in L1/B2-V/B2-S)
    std::string hub;  // --hub Z,Z: HubNet, only these species carry energy and send layer-2 features (B2-V)
    int hub_mode = 0;  // --hub-mode: 0 as --hub says; 1 all keep layer-1 energy, layer 2 hub-hub; 2 ... only hubs receive layer 2
    std::string l1_lmax1_z;  // --l1-lmax1-z Z,Z: zero layer-1 l >= 2 channels for listed receiver species (e.g. 38 for Sr)
    int nb = 8, L = 2, C = 32, K2 = 16, K3 = 0, H = 64, softnorm = 1;
    int k3p = 2;  // --k3-paths: 2 = p M q and tr(A B C) a k; 1 = p M q only (PQ2 carries R112 alone); 3 = p M q and
                  // tr(A^3) (PQ2 carries R112 and A222); 4 = 3 + |M(a) p|^2 (five-body, same projections)
    int pblock = 0, pR = 16;
    int var = 0, Cm = 16, Cv = 8, Cq = 0, nb2 = 4, H2 = 32, C2 = 32, K2e = 16;
    int qk_dim = 0;  // --qk-dim Dk: SpeedForce Q.K edge gate on B2-R (0 off, 1..8)
    int b2r_sp = 0;  // --b2r-sp 1: symmetric pair-species, 2: directed (zi*S+zj) radial kernels in B2-R
    int b2r_x = 0;   // --b2r-x 1: cross-scalar / induced-scalar invariants in B2-R (phi*phi + q_a*phi_b for H2>0; pol*phi for H2==0)
    int b2r_dq = 0;  // --b2r-dq 1: symmetric l=1<->l=2 dipole-quadrupole edge transport + cross-order l=1x2 receiver couplings
    int b2r_vr = 0;  // --b2r-vr 1: separate receiver dipole (Wvr) & quadrupole (Wqr) frames in B2-R
    int b2r_efg = 0; // --b2r-efg 1|2: charge+dipole Electric Field Gradient (Cq==0, 1: Ct=Cv, 2: Ct=Cm; zero send_Q!)
    int b2r_t3 = 0;  // --b2r-t3 1: cubic l=2 EFG/quadrupole Tr(A B C) invariants (+ E^2:T on Cq>0); 0 extra edges!
    int l2_rv = 0;   // --l2-rv Crv: multi-probe local-frame receiver dipoles (0..4, 0=default Cv; B2-R & B2-V, 0 extra edges)
    int l2_rq = 0;   // --l2-rq Crq: multi-probe local-frame receiver quadrupoles (0..4, 0=default Cq; B2-R incl. Cq==0, 0 extra edges)
    int l2_skip = 0; // --l2-skip 1: direct linear skip readout u2lin[S, D2f] . mvec on H2>0 (B2-R & B2-V)
    int l1_eqgate = 0; // --l1-eqgate 1: nonlinear Hh-gated & CG-coupled equivariant messages (vs, vr, qs, qr; L=1 can generate l=2!)
    int l1_gram = 0;   // --l1-gram 1: full symmetric Layer-1 Gram matrix V_a . V_b (a<=b, K2*(K2+1)/2 invariants from K2 cols!)
    double b2r_rband = 0.0;  // --b2r-rband R: FMR-3 C^2 quintic taper at [R-w, R] for dropped far channels (>0 enables)
    double b2r_band_w = 0.4; // --b2r-band-w W: taper width in Angstrom (default 0.4)
    int b2r_far_cm = -1, b2r_far_cv = -1, b2r_far_ct = -1; // --b2r-far-cm/cv/ct: channels kept in far band (<0 keeps all)
    std::string b2r_far_quiet_z; // --b2r-far-quiet-z Z,Z: sender species whose all B2-R channels taper out beyond rband (U6)
    int b2r_iter = 1; // --b2r-iter 1|2: FMR-3 Part B damped O(3)-equivariant multipole relay pass
    int nbv = 0;  // --nbv: B2-V layer 2's own radial count (0: --nb); layer 1 keeps --nb
    int esched = 0;  // --e-sched: 0 step (we 1 -> 4000 at the tail), 1 geometric we 1 -> 4000, 2 we 0.1 -> 4000 and wf 100 -> 30
    int rr = 0;   // --rad-rank R: layer 1's learned rank-R radial (Wr per receiver species and sender column; 0: off)
    double z_c = 10.0;
    std::string rs_pair;
    std::string rc_pair;  // --rc-pair Za-Zb=rc,...: per-species-pair cut-offs (loupt_host.hpp rc_pair_table)
    int zbl = 1;
    std::string train, valid, test;
    std::vector<std::pair<std::string, std::string>> extra;
    double mol_loss = 0.0;
    std::vector<std::pair<std::string, double>> regime_w;
    std::vector<std::string> scale_excl;
    int epochs = 100, bs = 4, seed = 1;
    // defaults of the FastLR-SK driver (tools/dev/lrsk_experiments/lrsk_full_trainer.py)
    double lr_peak = 0.008, lr_final = 1e-4, w_stress = 30.0, w_ei = 1.0, weight_decay = 2e-4, grad_clip = 1.0;
    // --rad-prior LAM [--rad-prior-sn SN] [--rad-prior-sl SL] (3 Dec 2026; after the regularity priors of linear ACE,
    // arXiv 2601.15072): an extra gradient LAM (exp(SN^2 n^2 + SL^2 l^2) - 1) w on the radial weights (C1_l's rows by
    // their Chebyshev degree n and the layer's l; W2's rows by n), so high radial degrees pay more. Not part of the
    // printed loss nor of --gradcheck. 0: off.
    double rad_prior = 0.0, rad_prior_sn = 0.5, rad_prior_sl = 0.0;
    double ema = 0.0;  // --ema: the weights' EMA decay cap (0: max(0.94, 0.99^bs)); the final weights are the EMA's
    int soap_every = 0, soap_max_dim = 128;  // soap_every 0: max(4, min(16, 12 / max(1, bs / 2)))
    std::string out = "loupt_out", name = "loupt", dump_pred;
    int gradcheck = 0, max_train = 0, print_every = 0;
    std::string gc_w;  // gradcheck loss weights "we,wf,ws,wei,wm"
    double gc_h = 1e-5;  // gradcheck parameter step (relative); 1e-6 sits on the round-off floor of the water loss
    std::string bench;   // "nx,ny,nz": time a force pass on the first --train frame repeated so (no training)
    int bench_steps = 100;
    // --md-init: Langevin stability blocks on one frame of this file with the --load weights (no training)
    std::string md_init, md_rep = "1,1,1", md_dump;
    int md_frame = 0, md_blocks = 10, md_seed = 1, md_dump_every = 50;
    double md_temp = 300.0, md_ramp = 0.0, md_dt = 0.5, md_ps = 2.0, md_friction = 0.002, md_check = 100.0, md_tmax = 3.0;
    int phase_times = 0;  // --phase-times: time each phase of every training step (synchronises per step)
    int round16 = 0;      // --round16: also evaluate with the weight matrices rounded to FP16 numbers
    int g16 = 0;          // --g16: layer 1's G rounded to binary16 in the forward (the engine's k3 at bit 15); the
                          // gradient passes straight through (training: robustness to it; evaluation: its cost)
    std::string r16only;  // --r16-only name,name,...: --round16 rounds only these slots (which matrix is sensitive)
    std::string load;     // --load PATH: load a .loupt checkpoint before evaluating / training
    std::set<std::string> given;  // the options given on the command line (--load: they must match the checkpoint's)
    std::string k3g;      // --k3g "l1l2l3:K,...": generic Gaunt triple products (trainer only)
    int opt = 0;          // --opt soap (0, default) | muon (1) | soapmuon (2, SOAP's update orthogonalised) | kron (3,
                          // PSGD-Kron): the optimizer of the matrices (the rest: cautious Adam)
    double kron_plr = 0.1;  // --kron-plr: PSGD-Kron's preconditioner step
    double muon_b = 0.95; // --muon-b: Muon's momentum (Nesterov)
    int polish = 0, polish_m = 20;  // --polish N: N full-batch L-BFGS iterations after the run (memory --polish-m)
    // --polish-mode readout|lm|both (3 Dec 2026, optimizer-limit diagnostic; usually with --load and --epochs 0): on the
    // tail loss (we 4000, wf 100, ws max(w_stress, 30); residuals over the whole training set) (a) the exact weighted
    // least-squares solve of the linear head (u, u2, Wt) and/or (b) Levenberg-Marquardt over all parameters: J^T u exact
    // through the trainer's reverse pass with injected adjoints, J v by central differences, damped Gauss-Newton system by
    // preconditioned CG (Marquardt scaling from a Hutchinson estimate of diag J^T J), Nielsen damping updates.
    std::string polish_mode;
    int lm_iters = 30, lm_cg = 60, lm_hutch = 16, lm_check = 0;  // LM iterations, CG cap, Hutchinson probes, adjoint tests
    double lm_eps = 0.0;    // relative central-difference step of J v (0: 1e-3 float32 / 1e-6 float64)
    // --tail-rc RT [--tail-k K] [--tail-amp A] (3 Dec 2026, after PENNe's explicit pair terms, arXiv 2612.04288): a learned
    // two-body radial term out to RT beside the many-body model, E_t = sum_pairs sum_k Wt[p(z_i, z_j), k] b_k(r),
    // b_k = A (1 - (r / RT)^2)^3 T_k(2 r / RT - 1). Trainer only (the engine does not run it yet). 0: off.
    double tail_rc = 0.0, tail_amp = 0.02;
    int tail_k = 8;
    // --q16 F (3 Dec 2026): FP16-weight training (straight-through) from fraction F of the epochs on (0: all; -1 off).
    // The forward and both backward passes run on the weights the V16 engine reads at PD 2 (production 6857715): C1_0,
    // W1 istd, Wx and W3 (istd2 scaled) rounded to binary16, and the folded C1_l Wp_l^T (l >= 1) / C1_1 Wv^T rounded
    // once (a constant correction Gx D added beside A Wp^T); the gradient goes to the unrounded master weights. The
    // final weights carry the rounded direct matrices, so the engine's own rounding changes nothing. Needs softnorm 0.
    double q16 = -1.0;
};

// --tail-rc: the term is linear in Wt, so each atom's geometry is formed once: TE_i (energy), TF_i (its three force rows)
// and per frame TV (virial, sum vec (x) dE/dvec as the model's), each against the P K columns (P species pairs)
inline int tail_pid(int a, int b, int S) {
    if (a > b) std::swap(a, b);
    return a * S - a * (a - 1) / 2 + (b - a);
}
inline void tail_basis(double r, double rt, int K, double amp, double* b, double* db) {
    const double x = r / rt, u = 1.0 - x * x, fc = u * u * u, dfc = -6.0 * x * u * u / rt;
    const double t = 2.0 * x - 1.0, dtdr = 2.0 / rt;
    double Tm = 1.0, Tk = t, dTm = 0.0, dTk = 1.0;  // T_{k-1}, T_k and d/dt
    for (int k = 0; k < K; ++k) {
        const double Tv = k == 0 ? 1.0 : Tk, dTv = k == 0 ? 0.0 : dTk;
        b[k] = amp * fc * Tv;
        db[k] = amp * (dfc * Tv + fc * dTv * dtdr);
        if (k >= 1) {
            const double Tn = 2.0 * t * Tk - Tm, dTn = 2.0 * Tk + 2.0 * t * dTk - dTm;
            Tm = Tk; dTm = dTk; Tk = Tn; dTk = dTn;
        }
    }
}
struct TailGeo { std::vector<double> E, F, V; };
// run_bench: the replicated system's tail list made from the frame's own (build_edges is O(n^2) on 10^5 atoms)
static const EdgeList* g_tail_pre = nullptr;
static TailGeo tail_frame(const Frame& f, const Opts& o, int S) {
    const EdgeList L = (g_tail_pre && g_tail_pre->row.size() == (size_t)f.n + 1) ? *g_tail_pre : build_edges(f, o.tail_rc);
    const int K = o.tail_k, PK = S * (S + 1) / 2 * K, n = f.n;
    TailGeo g;
    g.E.assign((size_t)n * PK, 0.0); g.F.assign(3 * (size_t)n * PK, 0.0); g.V.assign(9 * (size_t)PK, 0.0);
    std::vector<double> b(K), db(K);
    for (size_t e = 0; e < L.rcv.size(); ++e) {
        const int i = L.rcv[e], j = L.snd[e];
        const double* v = &L.vec[3 * e];
        const double r = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        tail_basis(r, o.tail_rc, K, o.tail_amp, b.data(), db.data());
        const int c0 = tail_pid(f.sp[i], f.sp[j], S) * K;
        for (int k = 0; k < K; ++k) {
            const int c = c0 + k;
            g.E[(size_t)i * PK + c] += 0.5 * b[k];
            for (int a = 0; a < 3; ++a) {
                g.F[(3 * (size_t)i + a) * PK + c] -= db[k] * v[a] / r;  // vec = x_i - x_j: F_i = -sum_e phi' vec / r
                for (int q = 0; q < 3; ++q) g.V[(size_t)(3 * a + q) * PK + c] += 0.5 * db[k] * v[a] * v[q] / r;
            }
        }
    }
    return g;
}

// ============================================================================================ dataset
constexpr int kMaxB = 32;
struct BatchSeg {
    int B;
    int a0[kMaxB + 1], e0[kMaxB + 1], z0[kMaxB + 1], m0[kMaxB + 1];
    int da[kMaxB], de[kMaxB], dz[kMaxB], dm[kMaxB], fr[kMaxB];
};
__device__ __forceinline__ int seg_of(const int* off, int B, int x) {
    int k = 0;
    while (k + 1 < B && x >= off[k + 1]) ++k;
    return k;
}

// --rad-prior: g += lam (exp(s2n n^2 + s2l) - 1) p, n = (i / cols) % nbm (s2l already holds sigma_l^2 l^2)
template <typename T>
__global__ void k_rad_prior(T* __restrict__ g, const T* __restrict__ p, long n, int cols, int nbm, double lam, double s2n,
                            double s2l) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        const int deg = (int)((i / cols) % nbm);
        const double f = lam * (exp(s2n * (double)deg * (double)deg + s2l) - 1.0);
        g[i] += (T)(f * (double)p[i]);
    }
}

template <typename T>
struct Dataset {
    int nf = 0, Na = 0, Ne = 0, Nz = 0, Nm = 0, S = 0;
    std::vector<int> na, ne, nz, nm, da, de, dz, dm;
    std::vector<double> Eraw;               // REF_energy
    std::vector<double> Fraw, Sraw;         // forces [Na*3], stress [nf*9]
    std::vector<int> hasS_h, sp_h;          // per frame, per atom species
    std::vector<double> w_h, vol_h;         // regime weights, volumes
    std::vector<std::string> regime;
    Buf<int> zsp, rowstart, mol, rcv, snd, rev, zedge, hasS, hasEI;
    Buf<T> sw, ez, Fz, Fref, ei, arms, vec, dsw, Eref, Sref, vol, w, Vz, nat, G, Gv;
    // a label's loss is on when any frame carries it; frames without it are masked (hasS / hasEI_h / nm) and the
    // batch normalisations count the labelled frames only (all frames labelled: the same numbers as before)
    bool has_ei = false, has_mol = false, has_S = false;
    bool ei_mixed = false;           // some frames have REF_ei, some not: per-batch mask bhasEI
    std::vector<int> hasEI_h;        // per frame
    int tPK = 0;          // --tail-rc: P K columns (0: off)
    Buf<T> tE, tF, tV;    // [Na, PK], [3 Na, PK], [9 nf, PK]
};

struct HostFrameData {
    EdgeList L;
    FrameZbl Z;
    std::vector<double> arms;
    std::vector<int> mol;
    int n_mol = 0;
    bool has_mol = false;
    TailGeo tail;
};

// Eref[f] = E_f - sum_i e0[z_i]
template <typename T>
void set_eref(Dataset<T>& ds, const std::vector<double>& e0) {
    std::vector<T> h(ds.nf);
    for (int f = 0; f < ds.nf; ++f) {
        double s = 0.0;
        for (int a = 0; a < ds.na[f]; ++a) s += e0[ds.sp_h[ds.da[f] + a]];
        h[f] = (T)(ds.Eraw[f] - s);
    }
    ds.Eref.up(h);
}

template <typename T>
void build_dataset(Dataset<T>& ds, const std::vector<Frame>& fs, const Opts& o, const ZblCfg& zc, const std::vector<double>& e0,
                   const std::vector<EdgeList>* pre = nullptr) {
    const int nf = (int)fs.size();
    std::vector<HostFrameData> hd(nf);
    const int nth = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t)
        th.emplace_back([&, t]() {
            for (int f = t; f < nf; f += nth) {
                hd[f].L = pre ? (*pre)[f] : build_edges(fs[f], o.rc);
                hd[f].Z = frame_zbl(fs[f], hd[f].L, zc);
                hd[f].has_mol = mol_arms(fs[f], hd[f].arms, hd[f].mol, hd[f].n_mol);
                if (o.tail_rc > 0.0) hd[f].tail = tail_frame(fs[f], o, zc.S);
            }
        });
    for (auto& x : th) x.join();
    ds.nf = nf;
    ds.S = zc.S;
    ds.na.resize(nf); ds.ne.resize(nf); ds.nz.resize(nf); ds.nm.resize(nf);
    ds.da.resize(nf); ds.de.resize(nf); ds.dz.resize(nf); ds.dm.resize(nf);
    int a = 0, e = 0, z = 0, m = 0;
    for (int f = 0; f < nf; ++f) {
        ds.da[f] = a; ds.de[f] = e; ds.dz[f] = z; ds.dm[f] = m;
        ds.na[f] = fs[f].n; ds.ne[f] = (int)hd[f].L.rcv.size(); ds.nz[f] = (int)hd[f].Z.edge.size(); ds.nm[f] = hd[f].n_mol;
        a += ds.na[f]; e += ds.ne[f]; z += ds.nz[f]; m += ds.nm[f];
    }
    ds.Na = a; ds.Ne = e; ds.Nz = z; ds.Nm = m;
    std::vector<int> zsp(a), rowstart(a), mol(a, -1), rcv(e), snd(e), rev(e), zedge(z), hasS(nf);
    std::vector<T> sw(a), ez(a), Fz(3 * (size_t)a), Fref(3 * (size_t)a), ei(a, (T)0), arms(3 * (size_t)a, (T)0), vec(3 * (size_t)e),
        dsw(3 * (size_t)z), Eref(nf), Sref(9 * (size_t)nf, (T)0), vol(nf), w(nf), Vz(9 * (size_t)nf), nat(nf);
    ds.hasEI_h.assign(nf, 0);
    ds.Eraw.resize(nf); ds.Fraw.resize(3 * (size_t)a); ds.Sraw.assign(9 * (size_t)nf, 0.0); ds.hasS_h.resize(nf); ds.sp_h.resize(a);
    ds.w_h.resize(nf); ds.vol_h.resize(nf); ds.regime.resize(nf);
    for (int f = 0; f < nf; ++f) {
        const Frame& F = fs[f];
        const HostFrameData& H = hd[f];
        const int ao = ds.da[f], eo = ds.de[f], zo = ds.dz[f];
        double e0s = 0.0;
        for (int i = 0; i < F.n; ++i) {
            zsp[ao + i] = F.sp[i];
            ds.sp_h[ao + i] = F.sp[i];
            rowstart[ao + i] = H.L.row[i];
            sw[ao + i] = (T)H.Z.sw[i];
            ez[ao + i] = (T)H.Z.ez[i];
            for (int k = 0; k < 3; ++k) {
                Fz[3 * (ao + i) + k] = (T)H.Z.F[3 * i + k];
                Fref[3 * (ao + i) + k] = F.has_F ? (T)F.F[3 * i + k] : (T)0;
                ds.Fraw[3 * (size_t)(ao + i) + k] = F.has_F ? F.F[3 * i + k] : 0.0;
            }
            if (F.has_ei) ei[ao + i] = (T)F.ei[i];
            if (H.has_mol) {
                mol[ao + i] = H.mol[i];
                for (int k = 0; k < 3; ++k) arms[3 * (ao + i) + k] = (T)H.arms[3 * i + k];
            }
            e0s += e0[F.sp[i]];
        }
        if (F.has_ei) {  // centre the node energies per species: the loss changes by a constant, its gradient not at all
            std::vector<double> s(zc.S, 0.0), c(zc.S, 0.0);
            for (int i = 0; i < F.n; ++i) { s[F.sp[i]] += F.ei[i]; c[F.sp[i]] += 1.0; }
            for (int i = 0; i < F.n; ++i) ei[ao + i] = (T)(F.ei[i] - s[F.sp[i]] / c[F.sp[i]]);
        }
        if (F.has_ei) ds.has_ei = true;
        if (H.has_mol) ds.has_mol = true;
        if (F.has_S) ds.has_S = true;
        ds.hasEI_h[f] = F.has_ei ? 1 : 0;
        for (int k = 0; k < ds.ne[f]; ++k) {
            rcv[eo + k] = H.L.rcv[k]; snd[eo + k] = H.L.snd[k]; rev[eo + k] = H.L.rev[k];
            const double sc = H.L.sc.empty() ? 1.0 : H.L.sc[k];  // --rc-pair
            for (int c = 0; c < 3; ++c) vec[3 * (size_t)(eo + k) + c] = (T)(H.L.vec[3 * k + c] * sc);
        }
        for (int k = 0; k < ds.nz[f]; ++k) {
            zedge[zo + k] = H.Z.edge[k];
            for (int c = 0; c < 3; ++c) dsw[3 * (size_t)(zo + k) + c] = (T)H.Z.dsw[3 * k + c];
        }
        ds.Eraw[f] = F.E;
        Eref[f] = (T)(F.E - e0s);
        hasS[f] = F.has_S ? 1 : 0;
        ds.hasS_h[f] = hasS[f];
        for (int k = 0; k < 9; ++k) { Sref[9 * f + k] = (T)F.S[k]; ds.Sraw[9 * f + k] = F.S[k]; Vz[9 * f + k] = (T)H.Z.vir[k]; }
        vol[f] = (T)F.vol;
        ds.vol_h[f] = F.vol;
        w[f] = (T)F.w;
        ds.w_h[f] = F.w;
        ds.regime[f] = F.regime;
        nat[f] = (T)F.n;
    }
    ds.zsp.up(zsp); ds.rowstart.up(rowstart); ds.mol.up(mol); ds.rcv.up(rcv); ds.snd.up(snd); ds.rev.up(rev); ds.zedge.up(zedge);
    ds.hasS.up(hasS); ds.hasEI.up(ds.hasEI_h);
    ds.ei_mixed = ds.has_ei && std::count(ds.hasEI_h.begin(), ds.hasEI_h.end(), 1) != nf;
    ds.sw.up(sw); ds.ez.up(ez); ds.Fz.up(Fz); ds.Fref.up(Fref); ds.ei.up(ei); ds.arms.up(arms); ds.vec.up(vec); ds.dsw.up(dsw);
    ds.Eref.up(Eref); ds.Sref.up(Sref); ds.vol.up(vol); ds.w.up(w); ds.Vz.up(Vz); ds.nat.up(nat);
    if (o.tail_rc > 0.0) {
        const int PK = zc.S * (zc.S + 1) / 2 * o.tail_k;
        ds.tPK = PK;
        std::vector<T> tE((size_t)a * PK), tF(3 * (size_t)a * PK), tV(9 * (size_t)nf * PK);
        for (int f = 0; f < nf; ++f) {
            const TailGeo& g = hd[f].tail;
            const size_t ao = ds.da[f];
            for (size_t k = 0; k < g.E.size(); ++k) tE[ao * PK + k] = (T)g.E[k];
            for (size_t k = 0; k < g.F.size(); ++k) tF[3 * ao * PK + k] = (T)g.F[k];
            for (size_t k = 0; k < g.V.size(); ++k) tV[9 * (size_t)f * PK + k] = (T)g.V[k];
        }
        ds.tE.up(tE); ds.tF.up(tF); ds.tV.up(tV);
    }
}

// batch gathers
template <typename T>
__global__ void k_gather_atoms(BatchSeg bs, const int* zsp, const int* rowstart, const int* mol, const T* sw, const T* ez, const T* Fz,
                               const T* Fref, const T* ei, const T* arms, int* bz, int* brow, int* bmol, int* bafr, T* bsw, T* bez,
                               T* bFz, T* bFref, T* bei, T* barms) {
    const int N = bs.a0[bs.B];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int k = seg_of(bs.a0, bs.B, i);
    const int d = bs.da[k] + (i - bs.a0[k]);
    bz[i] = zsp[d];
    brow[i] = rowstart[d] + bs.e0[k];
    if (i == N - 1) brow[N] = bs.e0[bs.B];
    bmol[i] = mol[d] >= 0 ? mol[d] + bs.m0[k] : -1;
    bafr[i] = k;
    bsw[i] = sw[d]; bez[i] = ez[d]; bei[i] = ei[d];
    for (int c = 0; c < 3; ++c) { bFz[3 * i + c] = Fz[3 * d + c]; bFref[3 * i + c] = Fref[3 * d + c]; barms[3 * i + c] = arms[3 * d + c]; }
}
template <typename T>
__global__ void k_gather_edges(BatchSeg bs, const int* rcv, const int* snd, const int* rev, const T* vec, int* brcv, int* bsnd,
                               int* brev, T* bvec) {
    const int E = bs.e0[bs.B];
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const int k = seg_of(bs.e0, bs.B, e);
    const int d = bs.de[k] + (e - bs.e0[k]);
    brcv[e] = rcv[d] + bs.a0[k];
    bsnd[e] = snd[d] + bs.a0[k];
    brev[e] = rev[d] + bs.e0[k];
    for (int c = 0; c < 3; ++c) bvec[3 * e + c] = vec[3 * d + c];
}
template <typename T>
__global__ void k_gather_zbl(BatchSeg bs, const int* zedge, const T* dsw, int* bzedge, T* bdsw) {
    const int Z = bs.z0[bs.B];
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= Z) return;
    const int k = seg_of(bs.z0, bs.B, t);
    const int d = bs.dz[k] + (t - bs.z0[k]);
    bzedge[t] = zedge[d] + bs.e0[k];
    for (int c = 0; c < 3; ++c) bdsw[3 * t + c] = dsw[3 * d + c];
}
template <typename T>
__global__ void k_gather_frames(BatchSeg bs, const T* Eref, const T* Sref, const T* vol, const T* w, const T* nat, const int* hasS,
                                const int* hasEI, const T* Vz, T* bE, T* bS, T* bvol, T* bw, T* bnat, int* bhasS, int* bhasEI,
                                T* bVz, int* baoff, int* mol_g, int* nmolg) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int M = bs.m0[bs.B];
    if (t < bs.B) {
        const int f = bs.fr[t];
        bE[t] = Eref[f]; bvol[t] = vol[f]; bw[t] = w[f]; bnat[t] = nat[f]; bhasS[t] = hasS[f];
        if (hasEI && bhasEI) bhasEI[t] = hasEI[f];
        for (int c = 0; c < 9; ++c) { bS[9 * t + c] = Sref[9 * f + c]; bVz[9 * t + c] = Vz[9 * f + c]; }
        nmolg[t] = bs.m0[t + 1] - bs.m0[t];
    }
    if (t <= bs.B) baoff[t] = bs.a0[t];
    if (t < M) mol_g[t] = seg_of(bs.m0, bs.B, t);
}

// ============================================================================================ model
// --opt muon (Jordan et al. 2024; Moonlight's scale 0.2 sqrt(max(rows, cols)), so that Adam's learning rates carry
// over): Nesterov momentum of the clipped gradient, normalised, five quintic Newton-Schulz steps (3.4445, -4.7750,
// 2.0315) towards the nearest semi-orthogonal matrix, decoupled weight decay, the weights' EMA as elsewhere. One CTA per
// matrix, oriented m <= n (element (i, j) at i xi + j xj); X, Y [m n], A, B [m m] in the workspace.
struct MuonMat { int param, m, n; long xi, xj, X, Y, A, B; };
// --opt kron (PSGD-Kron, see Opts::opt): one CTA of 256 threads per matrix, everything in the global workspace
struct KronMat { int param, m, n; long xi, xj, Ql, Qr, G, A, B, P, T1, T2, T3; };
__device__ __forceinline__ unsigned long long kr_mix(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
template <typename T>
__device__ T kr_normal(unsigned long long key) {
    const unsigned long long h1 = kr_mix(key), h2 = kr_mix(h1 ^ 0x5851f42d4c957f2dULL);
    const double u1 = ((double)(h1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    const double u2 = ((double)(h2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (T)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}
template <typename T>  // C[R x N] = sum_k A(r, k) B(k, c), A(r, k) at A[r ar + k ak], B(k, c) at B[k bk + c bc]; C apart
__device__ void kr_mm(T* C, int R, int N, int K, const T* A, long ar, long ak, const T* B, long bk, long bc) {
    for (int t = threadIdx.x; t < R * N; t += blockDim.x) {
        const int r = t / N, c = t % N;
        T s = (T)0;
        for (int k = 0; k < K; ++k) s += A[r * ar + k * ak] * B[k * bk + c * bc];
        C[t] = s;
    }
    __syncthreads();
}
template <typename T>
__device__ T kr_bsum(T v, T* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    T r = (T)0;
    for (int w = 0; w < 8; ++w) r += red[w];
    __syncthreads();
    return r;
}
template <typename T>
__device__ T kr_bmax(T v, T* red) {
    for (int o = 16; o > 0; o >>= 1) { const T w = __shfl_xor_sync(0xffffffffu, v, o); v = w > v ? w : v; }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    T r = red[0];
    for (int w = 1; w < 8; ++w) r = red[w] > r ? red[w] : r;
    __syncthreads();
    return r;
}
// Q -= plr triu(T1 - T2) Q / lb(T1 + T2) (d x d, d <= 256); T1, T2 overwritten, T3 scratch
template <typename T>
__device__ void kr_qupd(T* Q, T* T1, T* T2, T* T3, int d, T plr, T* red, T* sx, T* sy, int* si) {
    T mx = (T)0;
    for (int t = threadIdx.x; t < d * d; t += blockDim.x) {
        const T a = T1[t], b = T2[t];
        T1[t] = a - b;
        T2[t] = a + b;
        const T ab = a + b < (T)0 ? -(a + b) : a + b;
        mx = ab > mx ? ab : mx;
    }
    const T nrm = kr_bmax(mx, red);
    if (!(nrm > (T)0)) return;
    if (threadIdx.x < d) {  // column norms of T2 / nrm
        T s = (T)0;
        for (int i = 0; i < d; ++i) { const T v = T2[i * d + threadIdx.x] / nrm; s += v * v; }
        sx[threadIdx.x] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int b = 0;
        for (int j = 1; j < d; ++j) if (sx[j] > sx[b]) b = j;
        *si = b;
    }
    __syncthreads();
    const int ib = *si;
    if (threadIdx.x < d) {  // x = (column ib)^T A
        T s = (T)0;
        for (int i = 0; i < d; ++i) s += (T2[i * d + ib] / nrm) * (T2[i * d + threadIdx.x] / nrm);
        sy[threadIdx.x] = s;
    }
    __syncthreads();
    const T xn = sqrt(kr_bsum(threadIdx.x < d ? sy[threadIdx.x] * sy[threadIdx.x] : (T)0, red));
    T yk = (T)0;
    if (threadIdx.x < d && xn > (T)0) {
        for (int j = 0; j < d; ++j) yk += sy[j] * T2[threadIdx.x * d + j] / nrm;
        yk /= xn;
    }
    const T lb = sqrt(kr_bsum(yk * yk, red)) * nrm;
    const T f = plr / (lb > (T)1e-30 ? lb : (T)1e-30);
    for (int t = threadIdx.x; t < d * d; t += blockDim.x) {
        const int r = t / d, c = t % d;
        T s = (T)0;
        for (int k = r; k < d; ++k) s += T1[r * d + k] * Q[k * d + c];
        T3[t] = f * s;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < d * d; t += blockDim.x) Q[t] -= T3[t];
    __syncthreads();
}
template <typename T>
__global__ void __launch_bounds__(256) k_kron(const lrsk_opt::PDesc<T>* __restrict__ d, const KronMat* __restrict__ mats,
                                             const T* __restrict__ sc, T* __restrict__ ws, double lr, double wd, double b1,
                                             double inv_bc1, double plr, int do_upd, int init, unsigned long long seed) {
    __shared__ T red[8], sx[256], sy[256];
    __shared__ int si;
    const KronMat mt = mats[blockIdx.x];
    const lrsk_opt::PDesc<T> q = d[mt.param];
    const int m = mt.m, n = mt.n, mn = m * n;
    T* Ql = ws + mt.Ql;
    T* Qr = ws + mt.Qr;
    T* G = ws + mt.G;
    T* A = ws + mt.A;
    T* B = ws + mt.B;
    T* P = ws + mt.P;
    T* T1 = ws + mt.T1;
    T* T2 = ws + mt.T2;
    T* T3 = ws + mt.T3;
    const T coef = sc[0], bb = (T)b1, ibc = (T)inv_bc1;
    T s4 = (T)0;
    for (int t = threadIdx.x; t < mn; t += blockDim.x) {
        const int i = t / n, j = t % n;
        const long e = (long)i * mt.xi + (long)j * mt.xj;
        const T g = q.g[e] * coef;
        const T mo = bb * q.m[e] + ((T)1 - bb) * g;
        q.m[e] = mo;
        const T gg = mo * ibc;
        G[t] = gg;
        s4 += gg * gg * gg * gg;
    }
    __syncthreads();
    if (init) {
        const T mean4 = kr_bsum(s4, red) / (T)mn;
        const T qs = mean4 > (T)0 ? (T)pow((double)mean4, -1.0 / 16.0) : (T)1;
        for (int t = threadIdx.x; t < m * m; t += blockDim.x) Ql[t] = (t / m == t % m) ? qs : (T)0;
        for (int t = threadIdx.x; t < n * n; t += blockDim.x) Qr[t] = (t / n == t % n) ? qs : (T)0;
        __syncthreads();
    }
    if (do_upd) {
        kr_mm<T>(P, m, n, m, Ql, m, 1, G, n, 1);  // P = Ql G
        kr_mm<T>(A, m, n, n, P, n, 1, Qr, 1, n);  // A = P Qr^T
        const unsigned long long key0 = kr_mix(seed ^ (0x632be59bd9b4e019ULL * (unsigned long long)(blockIdx.x + 1)));
        for (int t = threadIdx.x; t < mn; t += blockDim.x) B[t] = kr_normal<T>(key0 + (unsigned long long)t);
        __syncthreads();
        for (int j = threadIdx.x; j < n; j += blockDim.x)  // B <- Ql^-T B (Ql^T lower triangular: rows top down)
            for (int i = 0; i < m; ++i) {
                T v = B[i * n + j];
                for (int k = 0; k < i; ++k) v -= Ql[k * m + i] * B[k * n + j];
                B[i * n + j] = v / Ql[i * m + i];
            }
        __syncthreads();
        for (int i = threadIdx.x; i < m; i += blockDim.x)  // B <- B Qr^-1 (Qr upper triangular: columns left to right)
            for (int j = 0; j < n; ++j) {
                T v = B[i * n + j];
                for (int k = 0; k < j; ++k) v -= B[i * n + k] * Qr[k * n + j];
                B[i * n + j] = v / Qr[j * n + j];
            }
        __syncthreads();
        kr_mm<T>(T1, m, m, n, A, n, 1, A, 1, n);  // A A^T
        kr_mm<T>(T2, m, m, n, B, n, 1, B, 1, n);  // B B^T
        kr_qupd<T>(Ql, T1, T2, T3, m, (T)plr, red, sx, sy, &si);
        kr_mm<T>(T1, n, n, m, A, 1, n, A, n, 1);  // A^T A
        kr_mm<T>(T2, n, n, m, B, 1, n, B, n, 1);  // B^T B
        kr_qupd<T>(Qr, T1, T2, T3, n, (T)plr, red, sx, sy, &si);
    }
    kr_mm<T>(P, m, n, m, Ql, m, 1, G, n, 1);  // Ql G
    kr_mm<T>(A, m, n, m, Ql, 1, m, P, n, 1);  // Ql^T Ql G
    kr_mm<T>(P, m, n, n, A, n, 1, Qr, 1, n);  // ... Qr^T
    kr_mm<T>(A, m, n, n, P, n, 1, Qr, n, 1);  // ... Qr
    T ss = (T)0;
    for (int t = threadIdx.x; t < mn; t += blockDim.x) ss += A[t] * A[t];
    const T rms = sqrt(kr_bsum(ss, red) / (T)mn);
    const T clipf = rms > (T)1.1 ? (T)1.1 / rms : (T)1;
    const T step = (T)lr * clipf;
    const T dec = wd > 0.0 ? (T)(1.0 - lr * wd) : (T)1;
    const T omd = sc[3];
    for (int t = threadIdx.x; t < mn; t += blockDim.x) {
        const int i = t / n, j = t % n;
        const long e = (long)i * mt.xi + (long)j * mt.xj;
        const T pn = q.p[e] * dec - step * A[t];
        q.p[e] = pn;
        if (q.ema) q.ema[e] -= omd * (q.ema[e] - pn);
    }
}
template <typename T>
__global__ void k_axpy1(long n, const T* __restrict__ x, T* __restrict__ y) {  // y += x
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) y[t] += x[t];
}
// --polish-mode: the loss kernel's outputs from given adjoints (dL/dE_frame, dL/dF, dL/dVirial), so that tangent() +
// reverse_params() give J^T u for any residual-space vector u
template <typename T>
__global__ void k_polish_adj(int N, int B, const int* __restrict__ afr, const T* __restrict__ aE, const T* __restrict__ aF,
                             const T* __restrict__ aV, T* __restrict__ bar_en, T* __restrict__ dF, T* __restrict__ dV) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        bar_en[i] = aE[afr[i]];
        for (int a = 0; a < 3; ++a) dF[3 * i + a] = aF[3 * i + a];
    }
    if (i < B)
        for (int t = 0; t < 9; ++t) dV[9 * i + t] = aV[9 * i + t];
}
template <typename T>
__global__ void __launch_bounds__(256) k_muon(const lrsk_opt::PDesc<T>* __restrict__ d, const MuonMat* __restrict__ mats,
                                             const T* __restrict__ sc, T* __restrict__ ws, double lr, double wd, double beta,
                                             int from_dir) {
    __shared__ double red[8];
    const MuonMat mt = mats[blockIdx.x];
    const lrsk_opt::PDesc<T> q = d[mt.param];
    const int tid = threadIdx.x, m = mt.m, n = mt.n, mn = m * n;
    T* X = ws + mt.X;
    T* Y = ws + mt.Y;
    T* A = ws + mt.A;
    T* B = ws + mt.B;
    const T coef = sc[0], b = (T)beta;
    double acc = 0.0;
    for (int t = tid; t < mn; t += 256) {
        const int i = t / n, j = t % n;
        const long e = (long)i * mt.xi + (long)j * mt.xj;
        T u;
        if (from_dir) {  // --opt soapmuon: SOAP's update (its prep did the weight decay and the momentum)
            u = q.dir[e];
        } else {
            const T g = q.g[e] * coef;
            const T mo = b * q.m[e] + g;
            q.m[e] = mo;
            u = g + b * mo;
        }
        X[t] = u;
        acc += (double)u * (double)u;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    double tot = 0.0;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const T inv = (T)(1.0 / (sqrt(tot) + 1e-7));
    for (int t = tid; t < mn; t += 256) X[t] *= inv;
    __syncthreads();
    const T ca = (T)3.4445, cb = (T)-4.7750, cc = (T)2.0315;
    for (int it = 0; it < 5; ++it) {
        for (int t = tid; t < m * m; t += 256) {  // A = X X^T
            const int i = t / m, j = t % m;
            T s = (T)0;
            for (int k = 0; k < n; ++k) s += X[i * n + k] * X[j * n + k];
            A[t] = s;
        }
        __syncthreads();
        for (int t = tid; t < m * m; t += 256) {  // B = cb A + cc A A
            const int i = t / m, j = t % m;
            T s = (T)0;
            for (int k = 0; k < m; ++k) s += A[i * m + k] * A[k * m + j];
            B[t] = cb * A[t] + cc * s;
        }
        __syncthreads();
        for (int t = tid; t < mn; t += 256) {  // Y = ca X + B X
            const int i = t / n, j = t % n;
            T s = (T)0;
            for (int k = 0; k < m; ++k) s += B[i * m + k] * X[k * n + j];
            Y[t] = ca * X[t] + s;
        }
        __syncthreads();
        T* tmp = X; X = Y; Y = tmp;
    }
    const T step = (T)(lr * 0.2 * sqrt((double)(m > n ? m : n)));
    const T dec = (wd > 0.0 && !from_dir) ? (T)(1.0 - lr * wd) : (T)1;
    const T omd = sc[3];
    for (int t = tid; t < mn; t += 256) {
        const int i = t / n, j = t % n;
        const long e = (long)i * mt.xi + (long)j * mt.xj;
        const T pn = q.p[e] * dec - step * X[t];
        q.p[e] = pn;
        if (q.ema) q.ema[e] -= omd * (q.ema[e] - pn);
    }
}

template <typename T>
struct Model {
    Opts o;
    Dims D{};
    Dims D2{};  // layer 2's dims: D, but with nb = --nbv for B2-V (its radial filters W2 / Wvd / Wvt / Wvl / Wvg)
    ProjLayout P{};
    int S = 0;
    std::vector<int> zs;
    int hubm = 0;  // --hub: bit s set for hub species (0: off)
    int hubsend = 0;  // the species that send layer-2 features under --hub (0: all)
    int l1_lmax1_m = 0;  // --l1-lmax1-z: bit s set for receiver species restricted to Layer-1 lmax=1
    int l1_lmax1_keep = 0;  // bitmask of species that keep Layer-1 l >= 2 (inverse of l1_lmax1_m)
    T scale = 1, sigma0 = 1;
    cudaStream_t st{};
    cublasHandle_t cb{};
    // parameters
    struct Slot { std::string name; long off, n; int rows, cols, soap; };
    std::vector<Slot> slots;
    long ntot = 0;
    int iWl0 = -1, iWl0v = -1, iWsb = -1, iC1v[3] = {-1, -1, -1};
    int iC1[kNL], iWp[kNL], iW1, ial, iu, iWx = -1, ibx = -1, iW2 = -1, iW3 = -1, ial2 = -1, iu2 = -1;
#if LOUPT_MAXL >= 4
#define LOUPT_L_NEG1 {-1, -1, -1, -1, -1}
#else
#define LOUPT_L_NEG1 {-1, -1, -1, -1}
#endif
    int iW01 = -1, ib01 = -1, iW02 = -1, iC1nl[kNL] = LOUPT_L_NEG1;  // --l0-mlp
    int iC2[kNL] = LOUPT_L_NEG1, iU2[kNL] = LOUPT_L_NEG1, iV2[kNL] = LOUPT_L_NEG1;  // B2-E
    int iWvs = -1, iWvr = -1, iWvd = -1, iWvt = -1, iWvl = -1, iWvg = -1;                 // B2-V
    int iWv1 = -1, iWvc = -1, iWvq = -1;                                                  // B2-VT
    int iWss = -1, iWsd = -1, iWdd1 = -1, iWdd2 = -1;                                     // B2-P / B2-Q / B2-R
    int iWqs = -1, iWqr = -1, iWsq = -1, iWqq1 = -1, iWqq2 = -1, iWdq1 = -1, iWdq2 = -1;  // B2-R quadrupole (--Cq, --b2r-dq, --b2r-vr)
    int iW0 = -1, iWsa = -1, iUp = -1, iVp = -1;                                          // B2-Q
    int iWpol = -1, ibpol = -1, iu2lin = -1;                                              // B2-R (H2 == 0) / --l2-skip 1
    int iWrels = -1, iWrelv = -1;                                                         // FMR-3 Part B (--b2r-iter 2)
    int iWq = -1, ibq = -1, iWk = -1, ibk = -1;                                           // B2-R Q.K edge gate (--qk-dim)
    int iWev = -1, iWeq = -1, iWeqg = -1, ibeqg = -1;                                     // Wave 11 (--l1-eqgate 1)
    int iWpi[3] = {-1, -1, -1}, iWpo[3] = {-1, -1, -1}, iWlin[3] = {-1, -1, -1};          // P-block
    Buf<T> p, g, ema, mm, vv, vmax, dir;
    Buf<T> mu, istd, istd2, e0z;
    // optimizer
    Buf<lrsk_opt::PDesc<T>> pdesc;
    Buf<int> soap_pids, adam_pids;
    int n_soap = 0, n_adam = 0;
    Buf<MuonMat> d_muon;
    Buf<T> muon_ws;
    int n_muon = 0;
    Buf<KronMat> d_kron;
    Buf<T> kron_ws;
    int n_kron = 0;
    std::mt19937_64 kron_rng{20261202};
    std::vector<lrsk_opt::SoapMat> mats;
    Buf<lrsk_opt::SoapMat> d_mats;
    Buf<int2> units, eunits;
    int n_units = 0, n_eunits = 0;
    Buf<T> soap_ws, opt_sc;
    Buf<double> norm2, loss_acc;
    size_t eig_smem = 0;
    bool eig_qs = false;  // k_soap_eig<T, true>: Q^T of the 128-dim Jacobi in shared memory
    bool eig_g128 = false;  // k_soap_eig<T, false, true>: opt-in shared memory under 128 x 129 floats (T4)
    int step = 0;
    double soap_b1 = 0.98, soap_b2 = 0.98, adam_b1 = 0.85, adam_b2 = 0.96, ema_dmax = 0.96;
    // capacity
    int Ncap = 0, Ecap = 0, Bcap = 0, Zcap = 0, Mcap = 0;
    int dup = 2;  // rows per atom of the per-atom work: primal + tangent (1: force passes only, --bench)
    // batch arrays
    Buf<int> bz, brow, bmol, bafr, brcv, bsnd, brev, bzedge, bhasS, baoff, mol_g, nmolg;
    Buf<int> bhasEI;                  // per batch frame, only for a dataset with mixed REF_ei (ei_mask)
    int nS_b = 0, nmol_b = 0, nei_b = 0;  // the batch's frames with stress, frames with molecules, atoms with REF_ei
    bool ei_mask = false;
    Buf<T> bsw, bez, bFz, bFref, bei, barms, bvec, bdsw, bE, bS, bvol, bw, bnat, bVz, bG;
    Buf<double> besc;  // --rc-pair: per-edge rc / rc_ab of the batch (d_pair_esc)
    // per-atom work
    Buf<T> Gx[kNL], A[kNL], Ah[kNL], Ab[kNL], Ahb[kNL], PQ[kNL], PQb[kNL], Gxb[kNL];
    Buf<T> Ap[kNL], Apb[kNL], PU[kNL], PUb[kNL], PB[kNL], PBb[kNL];  // P-block
    Buf<T> dG, Gd, qf, X, Xn, Xb, Xnb, Z1, Hh, Hb, Z1b, Eml;
    Buf<T> xm, xmb, G2, G2b, mvec, mb, In2, In2b, Z2, H2h, H2b, Z2b;
    Buf<T> Bb, Bd, G2e[kNL], G2eb[kNL], A2[kNL], A2b[kNL], PQ2[kNL], PQ2b[kNL];  // B2-E
    Buf<T> vs, vsb, vr, vrb, Gvd, Gvdb, Gvt, Gvtb, Gvl, Gvlb, Gvg, Gvgb, vd1, vd1b, vd2, vd2b;  // B2-V
    Buf<T> msend, msendb, Mvt, dMvt, V1, V1b, Vc, Vcb, Vq, Vqb, PQ1, PQ1b, PQc, PQcb, PQq, PQqb;  // B2-VT
    Buf<T> rphi, rphib, rE, rEb, qs, qsb, qr, qrb, rT, rTb, pol, polb, rQ, rQb, rK, rKb;          // B2-R (Schur-Polar / QMP-2H / QK / Quad)
    Buf<T> rphi0, rE0, xm1, vs1, xm1b, vs1b, rphib_rel, rEb_rel;                                  // FMR-3 Part B (--b2r-iter 2)
    Buf<T> eqev, eqevb, eqeq, eqeqb, eqg, eqgb;                                                   // Wave 11 (--l1-eqgate 1)
    Buf<T> F, vir_a, dF, enode, bar_en, swdot, al, be, g_e, Eg, Vg, dV, eps;
    Buf<T> gs_sum, gs_cnt, gs_grad, dnet, dtrq;
    Buf<T> feat, featd, fbar;  // MicroHop-L layer 0: w_j, its tangent, d L / d w_j
    Buf<T> pdir, pdird, pbar;  // --l0-dir / --l0-vec: p_j [Fpv][3], its tangent, d L / d p_j
    Buf<T> qdir, qdird, qbar;  // --l0-quad: Q_j [Fqd][5], its tangent, d L / d Q_j
    Buf<T> bGv, Gvd_l0, Gvc, Gvdc, dGv, Gvcb, Gvcb2, Gvx[3], Gvxb[3];  // --l0-vec (Form b)
    Buf<T> Z0nl, H0nl, cnl, cnlb, Gnl, dGnl2, Gnlx[kNL], Gnlxb[kNL];   // --l0-mlp
    Buf<T> Gc, Gdc, dGf, dGc2;  // --l0-c: compressed G and Gd, the full adjoint, both halves' compressed adjoint
    Buf<T> Gr, Gdr, dGr, dGr2;  // --rad-rank: projected G and Gd, the primal adjoint, both halves' adjoint
    int iWr = -1;
    int iWt = -1, tPK = 0;   // --tail-rc: Wt [P, K], P K columns
    Buf<T> bTE, bTF, bTV, et;
    bool q16D = false;                    // --q16: the fold corrections below are added in the passes
    Buf<T> q16Dp[kNL], q16Dvs, q16Dvr, q16pm;  // r16(C1_l Wp_l^T) - C1_l Wp_l^T [ssn][np_l]; C1_1 Wvs^T, Wvr^T [ssn][Cv]; master copy

    int R(int l, int N) const { return N * (2 * l + 1); }
    int nbe() const { return o.rr > 0 ? o.rr : o.nb; }  // radial columns per block that C1 sees
    Dims Dr() const { Dims d = D; d.nb = nbe(); return d; }
    int l2_crv() const { return o.l2_rv > 0 ? o.l2_rv : o.Cv; }
    int l2_crq() const { return o.l2_rq > 0 ? o.l2_rq : o.Cq; }
    int b2r_ct_v() const { return b2r_ct(o.Cm, o.Cv, o.Cq, o.b2r_efg); }
    int b2r_cdq_v() const { return (o.b2r_dq && o.Cv > 0 && o.Cq > 0) ? std::min(o.Cv, o.Cq) : ((o.Cq == 0 && o.b2r_efg > 0 && o.Cv > 0) ? o.Cv : 0); }
    int b2r_cm_rel_v() const { return (o.b2r_rband > 0.0 && o.b2r_far_cm >= 0) ? std::min(o.b2r_far_cm, o.Cm) : o.Cm; }
    int b2r_cv_rel_v() const { return (o.b2r_rband > 0.0 && o.b2r_far_cv >= 0) ? std::min(o.b2r_far_cv, o.Cv) : o.Cv; }
    Dims b2r_rel_dims() const {
        Dims dr = D;
        dr.Cq = 0; dr.b2r_efg = 0; dr.b2r_dq = 0; dr.b2r_rband = 0.0; dr.b2r_far_qmask = 0;
        if (b2r_cv_rel_v() == 0) dr.Cv = 0;
        return dr;
    }
    bool l2_use_vr() const { return (o.var == 3 && o.Cv > 0) || (o.var == 7 && (o.b2r_vr || o.l2_rv > 0) && o.Cv > 0); }
    bool l2_use_qr() const { return (o.var == 7) && ((o.b2r_vr && o.Cq > 0) || o.l2_rq > 0); }
    int eqg_nv_out() const { return (o.Cv > 0 ? o.Cv : 0) + (l2_use_vr() ? l2_crv() : 0); }
    int eqg_nq_out() const { return (o.var == 7) ? ((o.Cq > 0 ? o.Cq : 0) + (l2_use_qr() ? l2_crq() : 0)) : 0; }
    int eqg_ng() const {
        const int gv = 4 + (o.L >= 2 ? 1 : 0);
        const int gq = (o.L >= 2 ? 2 : 0) + 2;
        return eqg_nv_out() * gv + eqg_nq_out() * gq;
    }
    T* par(int idx) { return p.p + slots[idx].off; }
    T* grd(int idx) { return g.p + slots[idx].off; }

    int add(const std::string& nm, int rows, int cols, int soap) {
        slots.push_back(Slot{nm, ntot, (long)rows * cols, rows, cols, soap});
        ntot += (long)rows * cols;
        return (int)slots.size() - 1;
    }

    void setup_dims(const Opts& op, const std::vector<int>& zs_) {
        o = op;
        if (o.rc1 <= 0.0) o.rc1 = o.rc;
        if (o.rc1 > o.rc + 1e-9) die("--rc1 must be <= --rc (the edge list, and so layer 1, is cut at --rc)");
        if (o.rc2 <= 0.0) o.rc2 = o.rc;
        if (o.rc2 > o.rc + 1e-9) die("--rc2 must be <= --rc");
        if (o.rc2 < o.rc - 1e-9 && o.var != 3 && o.var != 7) die("--rc2 < --rc is only implemented for --layer2 V or R");
        if (o.ron2 < 0.0) o.ron2 = (o.rc2 >= o.rc1 - 1e-9) ? o.ron : 0.0;
        if (o.ron < 0.0 || o.ron >= o.rc1) die("--ron must be in [0, rc)");
        if (o.ron2 >= o.rc2) die("--ron2 must be < --rc2");
        if (std::fabs(o.rc2 - o.rc1) < 1e-12 && std::fabs(o.ron2 - o.ron) > 1e-12)
            die("--ron2 must equal --ron when rc2 = rc (the switch is keyed by the cutoff)");
        for (char c : o.b2v_terms)
            if (!std::strchr("dtlg", c)) die("--b2v-terms takes letters of dtlg", o.b2v_terms);
        if (o.b2v_terms != "dtlg" && o.var != 3) die("--b2v-terms is for --layer2 V");
        if (o.l0 < 0 || o.l0 > kMaxNB0) die("--l0 takes 0..6 (layer-0 radial functions)");
        // layer 0 walks the full list (to --rc) and keeps r < r0, so r0 may exceed layer 1's --rc1 (3 Dec 2026)
        if (o.l0 && (o.r0 <= 0.0 || o.r0 > o.rc + 1e-9)) die("--r0 must be in (0, rc]");
        if (o.r0_short > 0.0 && (!o.l0 || o.r0_short >= o.r0 - 1e-9)) die("--r0-short needs --l0 and 0 < r0-short < r0");
        if (o.l0 && ((o.ron > 0.0 && (T)o.r0 == (T)o.rc1) || (o.ron2 > 0.0 && (T)o.r0 == (T)o.rc2)))
            die("--r0 must differ from a cutoff with a flat-top switch (the switch is keyed by the cutoff)");
        if (o.r0_short > 0.0 && ((o.ron > 0.0 && (T)o.r0_short == (T)o.rc1) || (o.ron2 > 0.0 && (T)o.r0_short == (T)o.rc2)))
            die("--r0-short must differ from a cutoff with a flat-top switch");
        {
            const double sw[4] = {(double)(T)o.rc1, o.ron, (double)(T)o.rc2, o.ron2};
            const int on = (o.ron > 0.0 || o.ron2 > 0.0) ? 1 : 0;
            CK(cudaMemcpyToSymbol(c_sw, sw, sizeof(sw)));
            CK(cudaMemcpyToSymbol(c_sw_on, &on, sizeof(on)));
        }
        {
            if (o.rc_ang > 0.0) {
                if (o.ron_ang < 0.0) o.ron_ang = std::max(0.0, o.rc_ang - 0.6);
                if (o.rc_ang >= o.rc1 - 1e-9) die("--rc-ang must be < --rc");
                if (o.ron_ang >= o.rc_ang) die("--ron-ang must be < --rc-ang");
                if (o.var != 0 && std::fabs(o.rc2 - o.rc1) < 1e-9)
                    die("--rc-ang needs --rc2 < --rc (the switch is keyed by layer 1's cutoff)");
                if (o.l0 && o.l0dip && (T)o.r0 == (T)o.rc1) die("--rc-ang with --l0-dip needs --r0 != --rc");
            }
            const double an[3] = {(double)(T)o.rc1, o.ron_ang, o.rc_ang};
            const int aon = o.rc_ang > 0.0 ? 1 : 0;
            CK(cudaMemcpyToSymbol(c_ang, an, sizeof(an)));
            CK(cudaMemcpyToSymbol(c_ang_on, &aon, sizeof(aon)));
            if (o.ang_lmin < 1 || o.ang_lmin > o.L) die("--rc-ang-lmin takes 1 .. lmax");
            const int lm0 = o.ang_lmin * o.ang_lmin;
            CK(cudaMemcpyToSymbol(c_ang_lm0, &lm0, sizeof(lm0)));
            CK(cudaMemcpyToSymbol(c_basis_r2, &o.basis_r2, sizeof(o.basis_r2)));
        }
        zs = zs_;
        S = (int)zs.size();
        if (S > kMaxS) die("too many species (max 4)");
        {  // --rc-pair: rc / rc_ab by species index pair
            double sc[kMaxS * kMaxS];
            for (int a = 0; a < kMaxS; ++a)
                for (int b = 0; b < kMaxS; ++b)
                    sc[a * kMaxS + b] = (a < S && b < S) ? o.rc / rc_pair(zs[a], zs[b], o.rc) : 1.0;
            const int on = rc_pair_table().empty() ? 0 : 1;
            CK(cudaMemcpyToSymbol(c_pair_sc, sc, sizeof(sc)));
            CK(cudaMemcpyToSymbol(c_pair_on, &on, sizeof(on)));
            if (on) {
                std::printf("--rc-pair: rc_ab");
                for (int a = 0; a < S; ++a)
                    for (int b = a; b < S; ++b) std::printf(" %d-%d %.2f", zs[a], zs[b], rc_pair(zs[a], zs[b], o.rc));
                std::printf(" (basis rc %.2f)\n", o.rc);
            }
        }
        hubm = 0; hubsend = 0;
        if (o.hub_mode && o.hub.empty()) die("--hub-mode needs --hub");
        if (!o.hub.empty()) {
            if (o.var != 3) die("--hub (HubNet) is for --layer2 V");
            size_t a0 = 0;
            while (a0 <= o.hub.size()) {
                size_t b0 = o.hub.find(',', a0);
                if (b0 == std::string::npos) b0 = o.hub.size();
                const std::string tok = o.hub.substr(a0, b0 - a0);
                const auto it = std::find(zs.begin(), zs.end(), std::atoi(tok.c_str()));
                if (it == zs.end()) die("--hub: atomic number not in the training set:", tok);
                hubm |= 1 << (int)(it - zs.begin());
                a0 = b0 + 1;
            }
            if (hubm == (1 << S) - 1) die("--hub: every species is a hub (drop --hub)");
            if (o.hub_mode < 0 || o.hub_mode > 2) die("--hub-mode takes 0, 1 or 2");
            std::printf("HubNet mode %d: %s\n", o.hub_mode,
                        o.hub_mode == 0 ? "only hubs carry energy and send layer-2 features"
                        : o.hub_mode == 1 ? "every atom keeps its layer-1 energy; layer 2 among hubs only"
                                          : "every atom keeps its layer-1 energy and sends; only hubs receive layer 2");
            hubsend = o.hub_mode == 2 ? 0 : hubm;
            std::printf("HubNet: hub species");
            for (int q = 0; q < S; ++q)
                if ((hubm >> q) & 1) std::printf(" Z%d", zs[q]);
            std::printf(" (only they carry energy and send layer-2 features)%s\n",
                        o.w_ei > 0.0 ? "; --w-ei > 0 fits the others' node energies with 0" : "");
        }
        if (o.L > kMaxL || o.nb > kMaxNB) die("lmax <= 3 (4 in a -DLOUPT_MAXL=4 build) and nb <= 12");
        l1_lmax1_m = 0; l1_lmax1_keep = 0;
        if (!o.l1_lmax1_z.empty()) {
            if (o.L < 2) die("--l1-lmax1-z requires --lmax >= 2");
            size_t a0 = 0;
            while (a0 <= o.l1_lmax1_z.size()) {
                size_t b0 = o.l1_lmax1_z.find(',', a0);
                if (b0 == std::string::npos) b0 = o.l1_lmax1_z.size();
                const std::string tok = o.l1_lmax1_z.substr(a0, b0 - a0);
                if (!tok.empty()) {
                    const auto it = std::find(zs.begin(), zs.end(), std::atoi(tok.c_str()));
                    if (it == zs.end()) die("--l1-lmax1-z: atomic number not in the training set:", tok);
                    l1_lmax1_m |= 1 << (int)(it - zs.begin());
                }
                a0 = b0 + 1;
            }
            l1_lmax1_keep = ((1 << S) - 1) & ~l1_lmax1_m;
            if (l1_lmax1_m && l1_lmax1_keep == 0) die("--l1-lmax1-z: all species masked (use --lmax 1)");
            if (l1_lmax1_m) {
                std::printf("Layer-1 lmax=1 species mask:");
                for (int q = 0; q < S; ++q)
                    if ((l1_lmax1_m >> q) & 1) std::printf(" Z%d", zs[q]);
                std::printf("\n");
            }
        }
        if (o.L > 3 && (o.pblock || o.var == 2)) die("lmax 4 is for the power spectrum paths (not --pblock, B2-E)");
        D.S = S; D.L = o.L; D.nlm = (o.L + 1) * (o.L + 1); D.nb = o.nb; D.C = o.C; D.K2 = o.K2; D.l1_gram = o.l1_gram;
        if (o.l1_gram < 0 || o.l1_gram > 1) die("--l1-gram takes 0 or 1");
        if (o.k3p < 1 || o.k3p > 4) die("--k3-paths takes 1, 2, 3 or 4");
        D.n3 = (o.K3 > 0 && o.L >= 2) ? o.k3p : 0;
        D.K3 = D.n3 ? o.K3 : 0;
        const int nu2_n = l1_nu2_cnt(o.K2, o.l1_gram);
        D.H = o.H; D.Din = o.C + o.L * nu2_n + (D.n3 == 4 ? 3 : D.n3 >= 2 ? 2 : D.n3) * D.K3;
        D.var = o.var; D.Cm = o.Cm; D.Cv = o.Cv; D.Cq = o.Cq; D.nb2 = o.nb2; D.H2 = o.H2; D.C2 = o.C2; D.K2e = o.K2e;
        D.qk_dim = o.qk_dim; D.b2v_bilin = o.b2v_bilin; D.b2r_sp = o.b2r_sp; D.b2r_x = o.b2r_x; D.b2r_dq = o.b2r_dq; D.b2r_vr = o.b2r_vr; D.b2r_efg = o.b2r_efg; D.b2r_t3 = o.b2r_t3;
        D.l2_rv = o.l2_rv; D.l2_rq = o.l2_rq; D.l2_skip = o.l2_skip;
        D.b2r_rband = o.b2r_rband; D.b2r_band_w = o.b2r_band_w;
        D.b2r_far_cm = o.b2r_far_cm; D.b2r_far_cv = o.b2r_far_cv; D.b2r_far_ct = o.b2r_far_ct;
        D.b2r_iter = o.b2r_iter;
        D.b2r_cm_rel = b2r_cm_rel_v();
        D.b2r_cv_rel = b2r_cv_rel_v();
        D.b2r_far_qmask = 0;
        if (!o.b2r_far_quiet_z.empty()) {
            const char* p = o.b2r_far_quiet_z.c_str();
            while (*p) {
                if (*p == ',') { ++p; continue; }
                char* e = nullptr;
                const long zv = std::strtol(p, &e, 10);
                if (e == p || zv <= 0) die("--b2r-far-quiet-z: comma-separated atomic numbers Z (e.g. 1)");
                for (int q = 0; q < S; ++q) if (zs[q] == (int)zv) D.b2r_far_qmask |= (1 << q);
                p = e;
            }
        }
        D.nb0 = o.l0; D.l0dip = o.l0 ? o.l0dip : 0; D.l0r2 = (o.l0 && o.r0_short > 0.0) ? 1 : 0;
        if (D.l0dip < 0 || D.l0dip > 2) die("--l0-dip takes 0, 1 (dipole) or 2 (dipole + quadrupole invariants)");
        D.Fq = o.l0 ? (D.l0r2 ? 2 : 1) * S * o.l0 + (D.l0dip >= 1 ? S * (S + 1) / 2 : 0) + (D.l0dip >= 2 ? S * (S + 1) / 2 : 0) : 0;
        if (o.l0dir && !o.l0) die("--l0-dir needs --l0");
        if (o.l0dir < 0 || o.l0dir > 1) die("--l0-dir takes 0 or 1 (dipole columns)");
        if (o.l0quad && !o.l0) die("--l0-quad needs --l0");
        if (o.l0quad < 0 || o.l0quad > 1) die("--l0-quad takes 0 or 1 (quadrupole columns)");
        if (o.l0vec && !o.l0) die("--l0-vec needs --l0");
        if (o.l0vec < 0 || o.l0vec > 4) die("--l0-vec takes 0 .. 4");
        if (o.l0vec && o.rr > 0) die("--l0-vec: drop --rad-rank");
        if (o.l0mlp && !o.l0) die("--l0-mlp needs --l0");
        if (o.l0mlp < 0 || o.l0mlp > 64) die("--l0-mlp takes 0 .. 64");
        if (o.l0mlp && (o.l0mlpc < 1 || o.l0mlpc > 4)) die("--l0-mlp-c takes 1 .. 4");
        if (o.l0mlp && o.rr > 0) die("--l0-mlp: drop --rad-rank");
        if (o.l0sweepb < 0 || o.l0sweepb > 1) die("--l0-sweepb takes 0 or 1");
        if (o.l0sweepb && (!o.l0 || !o.l0mlp || !o.l0vec)) die("--l0-sweepb requires --l0, --l0-mlp > 0, and --l0-vec > 0");
        if (o.l0sweepb && o.l0dir) die("--l0-sweepb: drop --l0-dir");
        if (o.l0sweepb && (o.r0b <= 0.0 || o.r0b > o.rc + 1e-9)) die("--r0b must be in (0, rc]");
        if (o.l0sweepb && ((o.ron > 0.0 && (T)o.r0b == (T)o.rc1) || (o.ron2 > 0.0 && (T)o.r0b == (T)o.rc2)))
            die("--r0b must differ from a cutoff with a flat-top switch");
        D.l0mlp = o.l0mlp; D.l0mlpc = o.l0mlp ? o.l0mlpc : 0;
        D.l0only_mlp = (o.l0c == -1 && o.l0mlp > 0) ? 1 : 0;
        D.l0sweepb = o.l0sweepb; D.nbb = o.l0sweepb ? 4 : 0;
        if (o.l0c == -1 && !o.l0mlp) die("--l0-c -1 needs --l0-mlp > 0");
        if (D.l0only_mlp && (o.l0dir || o.l0quad || o.l0cs)) die("--l0-c -1 (MLP-only L0) requires --l0-dir 0 --l0-quad 0 --l0-cs 0");
        D.Fd = o.l0dir ? S * o.l0 : 0;
        D.Fqd = o.l0quad ? S * o.l0 : 0;
        D.Fpv = o.l0sweepb ? o.l0vec : ((o.l0dir || o.l0vec > 0) ? S * o.l0 : 0);
        D.l0vec = o.l0vec;
        D.F = D.l0only_mlp ? S : (S + D.Fq + D.Fd + D.Fqd);
        if (o.l0c > 0 && !o.l0) die("--l0-c needs --l0");
        if (o.l0cs && o.l0c <= 0) die("--l0-cs needs --l0-c > 0");
        if (o.l0c < -1 || (o.l0 && o.l0c > 0 && o.l0c >= (o.l0cs ? D.F : D.Fq + D.Fd + D.Fqd))) die("--l0-c takes 1 .. (compressed input columns - 1), or -1 with --l0-mlp");
        D.c0 = (o.l0 && o.l0c > 0) ? o.l0c : 0;
        D.Sp = (D.c0 && o.l0cs) ? 0 : S;  // columns passed through uncompressed (the species one-hot unless --l0-cs)
        D.Fw = D.F - D.Sp;                 // columns Wl0 mixes (Fq, or S + Fq with --l0-cs)
        D.Fc = D.c0 ? D.Sp + D.c0 : D.F;
        if (D.c0) std::printf("layer 0 compressed (--l0-c%s): %d columns -> %d learned columns; C1 sees %d columns a species block\n",
                              o.l0cs ? ", species too" : "", D.Fw, D.c0, D.Fc * o.nb);
        if (o.l0) std::printf("layer 0 (MicroHop-L): nb0 %d r0 %.3f dip %d -> %d sender columns (%d sp + %d feat + %d dir + %d quad; vec %d; mlp %d->%d%s; sweepb %d r0b %.3f)\n",
                              o.l0, o.r0, D.l0dip, D.F, S, D.Fq, D.Fd, D.Fqd, D.l0vec, D.l0mlp, D.l0mlpc, D.l0only_mlp ? " ONLY" : "", D.l0sweepb, o.r0b);
        D.D2f = (o.var == 1) ? o.Cm
              : (o.var == 2 ? o.C2 + o.L * o.K2e
              : (o.var == 3 ? b2v_d2f(o.Cm, o.Cv, o.b2v_bilin, o.l2_rv)
              : (o.var == 4 ? o.nb2 * (o.Cm + o.Cv) + 5 * o.Cv
              : (o.var == 7 && o.H2 > 0 ? b2r_d2f(o.Cm, o.Cv, o.Cq, o.b2r_x, o.b2r_dq, o.l2_rv, o.l2_rq, o.b2r_efg, o.b2r_t3) : 0))));
        if (o.b2v_bilin && o.var != 3) die("--b2v-bilin is for --layer2 V");
        if (o.b2v_bilin < 0 || o.b2v_bilin > 1) die("--b2v-bilin takes 0 or 1");
        if (o.b2r_sp && o.var != 7) die("--b2r-sp is for --layer2 R");
        if (o.b2r_sp < 0 || o.b2r_sp > 2) die("--b2r-sp takes 0, 1 (sym) or 2 (dir)");
        if (o.b2r_sp == 2 && o.qk_dim > 0) die("--b2r-sp 2 requires --qk-dim 0");
        if (o.b2r_x && o.var != 7) die("--b2r-x is for --layer2 R");
        if (o.b2r_x < 0 || o.b2r_x > 1) die("--b2r-x takes 0 or 1");
        if (o.b2r_dq && o.var != 7) die("--b2r-dq is for --layer2 R");
        if (o.b2r_dq < 0 || o.b2r_dq > 1) die("--b2r-dq takes 0 or 1");
        if (o.b2r_dq && (o.Cv <= 0 || o.Cq <= 0)) die("--b2r-dq requires Cv > 0 and Cq > 0");
        if (o.b2r_vr && o.var != 7) die("--b2r-vr is for --layer2 R");
        if (o.b2r_vr < 0 || o.b2r_vr > 1) die("--b2r-vr takes 0 or 1");
        if (o.b2r_vr && o.Cv <= 0 && o.Cq <= 0) die("--b2r-vr requires Cv > 0 or Cq > 0");
        if (o.b2r_efg < 0 || o.b2r_efg > 2) die("--b2r-efg takes 0, 1 (Ct=Cv) or 2 (Ct=Cm)");
        if (o.b2r_efg && o.var != 7) die("--b2r-efg is for --layer2 R");
        if (o.b2r_efg && (o.Cq > 0 || o.Cv <= 0 || o.b2r_dq > 0 || o.qk_dim > 0)) die("--b2r-efg requires Cq == 0, Cv > 0, no --b2r-dq, no --qk-dim");
        if (o.b2r_efg && b2r_ct_v() > 8) die("--b2r-efg Ct must be <= 8");
        if (o.b2r_t3 < 0 || o.b2r_t3 > 1) die("--b2r-t3 takes 0 or 1");
        if (o.b2r_t3 && o.var != 7) die("--b2r-t3 is for --layer2 R");
        if (o.b2r_rband < 0.0) die("--b2r-rband must be >= 0");
        if (o.b2r_rband > 0.0) {
            if (o.var != 7) die("--b2r-rband is for --layer2 R");
            if (o.qk_dim > 0) die("--b2r-rband requires --qk-dim 0");
            if (o.b2r_band_w <= 0.0 || o.b2r_rband <= o.b2r_band_w) die("--b2r-rband must be > --b2r-band-w > 0");
            if (o.b2r_rband > o.rc2 + 1e-9) die("--b2r-rband must be <= rc2");
        }
        if (o.b2r_iter < 1 || o.b2r_iter > 2) die("--b2r-iter takes 1 or 2");
        if (o.b2r_iter > 1) {
            if (o.var != 7) die("--b2r-iter > 1 is for --layer2 R");
            if (o.qk_dim > 0) die("--b2r-iter > 1 requires --qk-dim 0");
            if (b2r_cm_rel_v() <= 0) die("--b2r-iter 2 requires at least 1 kept far scalar channel (--b2r-far-cm != 0)");
        }
        if (o.l2_rv < 0 || o.l2_rv > 4) die("--l2-rv takes 0 .. 4");
        if (o.l2_rv && o.var != 3 && o.var != 7) die("--l2-rv is for --layer2 V or R");
        if (o.l2_rv && (o.Cv <= 0 || o.L < 1)) die("--l2-rv requires Cv > 0 and --lmax >= 1");
        if (o.l2_rv && o.var == 3 && (o.l2_rv < o.Cv || o.b2v_bilin)) die("--l2-rv on B2-V requires l2-rv >= Cv and no --b2v-bilin");
        if (o.l2_rq < 0 || o.l2_rq > 4) die("--l2-rq takes 0 .. 4");
        if (o.l2_rq && o.var != 7) die("--l2-rq is for --layer2 R");
        if (o.l2_rq && ((o.L < 2 && !(o.L >= 1 && o.l1_eqgate)) || (o.Cq <= 0 && o.Cv <= 0))) die("--l2-rq requires --lmax >= 2 (or --lmax 1 --l1-eqgate 1) and (Cq > 0 or Cv > 0)");
        if (o.l2_skip < 0 || o.l2_skip > 1) die("--l2-skip takes 0 or 1");
        if (o.l2_skip && ((o.var != 3 && o.var != 7) || o.H2 <= 0)) die("--l2-skip requires --layer2 V or R with --H2 > 0");
        if (o.l1_eqgate < 0 || o.l1_eqgate > 1) die("--l1-eqgate takes 0 or 1");
        if (o.l1_eqgate && (o.var != 3 && o.var != 7)) die("--l1-eqgate is for --layer2 V or R");
        if (o.l1_eqgate && (o.L < 1 || eqg_ng() <= 0)) die("--l1-eqgate requires --lmax >= 1 and at least one equivariant channel");
        if (o.Cq && o.var != 7) die("--Cq is for --layer2 R");
        if (o.Cq < 0 || o.Cq > 8) die("--Cq takes 0 .. 8");
        if (o.Cq > 0 && ((o.L < 2 && !(o.L >= 1 && o.l1_eqgate)) || o.Cq > o.Cm)) die("--Cq requires --lmax >= 2 (or --lmax 1 --l1-eqgate 1) and Cq <= Cm");
        if (o.nbv && (o.var != 3 || o.nbv < 1 || o.nbv > kMaxNB)) die("--nbv is for --layer2 V and takes 1 .. 12");
        D2 = D;
        if (o.var == 3 && o.nbv) D2.nb = o.nbv;
        if (o.var == 1 && (o.nb * o.Cm > 256 || o.Cm > 32)) die("B2-S needs nb * Cm <= 256 and Cm <= 32");
        if (o.var == 2 && (o.Cm > 32 || D.nlm * o.nb * o.Cm > 256 * kG2eAcc)) die("B2-E needs Cm <= 32 and nlm nb Cm <= 6144");
        if (o.var == 3 && (o.L < 1 || o.Cv < 1 || o.Cv > o.Cm || D2.nb * o.Cm > 256 || o.Cm > 32))
            die("B2-V needs L >= 1, 1 <= Cv <= Cm <= 32, nb (--nbv) * Cm <= 256");
        if (o.var == 4 && (o.L < 1 || o.Cv < 1 || o.Cm < 1 || o.nb2 < 1 || o.nb2 > kMaxNB))
            die("B2-VT needs L >= 1, Cv >= 1, Cm >= 1, 1 <= nb2 <= 12");
        if (o.var == 5 && (o.L < 1 || o.Cv < 0 || o.Cv > o.Cm || o.Cv > 16 || o.Cm < 1 || o.Cm > 32 || o.nb2 < 1 || o.nb2 > kMaxNB))
            die("B2-P needs L >= 1, 0 <= Cv <= min(Cm, 16), 1 <= Cm <= 32, 1 <= nb2 <= 12");
        if (o.var == 6 && (o.L < 1 || o.Cv < 0 || o.Cv > o.Cm || o.Cv > 16 || o.Cm < 1 || o.Cm > 32 || o.nb2 < 1 || o.nb2 > kMaxNB))
            die("B2-Q needs L >= 1, 0 <= Cv <= min(Cm, 16), 1 <= Cm <= 32, 1 <= nb2 <= 12");
        if (o.var == 7 && (o.L < 1 || o.Cv < 0 || o.Cv > o.Cm || o.Cv > 16 || o.Cm < 1 || o.Cm > 32 || o.nb2 < 1 || o.nb2 > kMaxNB || o.H2 < 0))
            die("B2-R needs L >= 1, 0 <= Cv <= min(Cm, 16), 1 <= Cm <= 32, 1 <= nb2 <= 12, H2 >= 0");
        if (o.qk_dim && o.var != 7) die("--qk-dim is for --layer2 R");
        if (o.qk_dim < 0 || o.qk_dim > 8) die("--qk-dim takes 0 .. 8");
        for (int l = 0; l < kNL; ++l) P.np[l] = 0;
        for (int l = 1; l <= o.L; ++l) P.np[l] = l1_nu2_cols(o.K2, o.l1_gram);
        if (D.n3) { P.np[1] += 2 * D.K3; P.np[2] += (D.n3 == 2 ? 4 : D.n3 >= 3 ? 2 : 1) * D.K3; }
        P.ng = 0; P.gx0 = D.Din; P.galias = 0;
        if (!o.k3g.empty()) {
            // --k3g "l1l2l3:K,...": K new columns of PQ_l1, PQ_l2, PQ_l3 each (after the power spectrum's and the K3
            // paths'), coupled to a scalar by the Gaunt table of sh_poly itself (sphere quadrature, exact to degree 15)
            if (o.pblock || o.var == 2) die("--k3g is for the power spectrum paths (not --pblock, B2-E)");
            size_t q0 = 0;
            while (q0 < o.k3g.size()) {
                size_t q1 = o.k3g.find(',', q0);
                if (q1 == std::string::npos) q1 = o.k3g.size();
                const std::string t = o.k3g.substr(q0, q1 - q0);
                q0 = q1 + 1;
                if (t.size() < 5 || t[3] != ':') die("--k3g takes l1l2l3:K,... (e.g. 123:8,233:8)");
                if (P.ng == kMaxGP) die("--k3g: at most 8 paths");
                GPath& g = P.gp[P.ng++];
                for (int s3 = 0; s3 < 3; ++s3) {
                    g.l[s3] = t[s3] - '0';
                    if (g.l[s3] < 1 || g.l[s3] > o.L) die("--k3g: every l in 1..lmax");
                }
                const int l1 = g.l[0], l2 = g.l[1], l3 = g.l[2];
                if ((l1 + l2 + l3) % 2 || l3 > l1 + l2 || l3 < std::abs(l1 - l2))
                    die("--k3g: l1 l2 l3 must couple to a scalar (triangle, even sum)");
                g.K = std::atoi(t.c_str() + 4);
                if (g.K < 1 || g.K > 64) die("--k3g: K in 1..64");
                // optional /xyz: slot s on n (K new columns), p (the power spectrum's P columns of l_s), q (its Q columns)
                const size_t sl = t.find('/');
                if (sl != std::string::npos && t.size() != sl + 4) die("--k3g: l1l2l3:K/xyz, x y z in n (new), p (P), q (Q)");
                g.alias = 0;
                for (int s3 = 0; s3 < 3; ++s3) {
                    const char ch = sl == std::string::npos ? 'n' : t[sl + 1 + s3];
                    if (ch == 'p' || ch == 'q') {
                        if (g.K > o.K2) die("--k3g: slots on P / Q take K <= K2");
                        g.off[s3] = ch == 'p' ? 0 : o.K2;
                        g.alias |= 1 << s3;
                    } else if (ch == 'n') {
                        g.off[s3] = P.np[g.l[s3]]; P.np[g.l[s3]] += g.K;
                    } else {
                        die("--k3g: slot letters n, p, q");
                    }
                }
                P.galias |= g.alias;
                g.x0 = D.Din;
                D.Din += g.K;
            }
            // Gaunt table: Gauss-Legendre in z (16 nodes) x 32 equal steps in phi, averages over the sphere
            const int nzq = 16, nph = 32, nq = nzq * nph;
            const double kPi = 3.14159265358979323846;
            std::vector<double> u(3 * (size_t)nq), wq(nq), Yh;
            for (int a = 0; a < nzq; ++a) {
                double x = std::cos(kPi * (a + 0.75) / (nzq + 0.5)), dp = 1.0;
                for (int itn = 0; itn < 100; ++itn) {
                    double p0 = 1.0, p1 = x;
                    for (int n = 2; n <= nzq; ++n) { const double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2; }
                    dp = nzq * (x * p1 - p0) / (x * x - 1.0);
                    const double dx = p1 / dp;
                    x -= dx;
                    if (std::fabs(dx) < 1e-15) {
                        p0 = 1.0; p1 = x;
                        for (int n = 2; n <= nzq; ++n) { const double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2; }
                        dp = nzq * (x * p1 - p0) / (x * x - 1.0);
                        break;
                    }
                }
                const double w = 2.0 / ((1.0 - x * x) * dp * dp), sr = std::sqrt(std::max(0.0, 1.0 - x * x));
                for (int b = 0; b < nph; ++b) {
                    const double ph = 2.0 * kPi * (b + 0.5) / nph;
                    const int q = a * nph + b;
                    u[3 * q] = sr * std::cos(ph); u[3 * q + 1] = sr * std::sin(ph); u[3 * q + 2] = x;
                    wq[q] = w / (2.0 * nph);
                }
            }
            {
                double *du = nullptr, *dY = nullptr;
                CK(cudaMalloc(&du, u.size() * sizeof(double)));
                CK(cudaMalloc(&dY, (size_t)nq * kMaxLM * sizeof(double)));
                CK(cudaMemcpy(du, u.data(), u.size() * sizeof(double), cudaMemcpyHostToDevice));
                k_sh_points<<<(nq + 127) / 128, 128>>>(nq, du, dY);
                CK(cudaGetLastError());
                Yh.resize((size_t)nq * kMaxLM);
                CK(cudaMemcpy(Yh.data(), dY, Yh.size() * sizeof(double), cudaMemcpyDeviceToHost));
                CK(cudaFree(du)); CK(cudaFree(dY));
            }
            const int nlm_l = (o.L + 1) * (o.L + 1);
            double orth = 0.0;  // component normalisation: <Y_i Y_j> = delta_ij
            for (int a = 0; a < nlm_l; ++a)
                for (int b = 0; b < nlm_l; ++b) {
                    double acc = 0.0;
                    for (int q = 0; q < nq; ++q) acc += wq[q] * Yh[(size_t)q * kMaxLM + a] * Yh[(size_t)q * kMaxLM + b];
                    orth = std::max(orth, std::fabs(acc - (a == b ? 1.0 : 0.0)));
                }
            if (orth > 1e-9) die("--k3g: the harmonics are not component-normalised on the quadrature");
            std::vector<double> gv;
            std::vector<int> gi;
            for (int pth = 0; pth < P.ng; ++pth) {
                GPath& g = P.gp[pth];
                g.e0 = (int)gv.size();
                const int b1 = g.l[0] * g.l[0], b2 = g.l[1] * g.l[1], b3 = g.l[2] * g.l[2];
                for (int a = 0; a < 2 * g.l[0] + 1; ++a)
                    for (int b = 0; b < 2 * g.l[1] + 1; ++b)
                        for (int c = 0; c < 2 * g.l[2] + 1; ++c) {
                            double acc = 0.0;
                            for (int q = 0; q < nq; ++q) {
                                const double* y = Yh.data() + (size_t)q * kMaxLM;
                                acc += wq[q] * y[b1 + a] * y[b2 + b] * y[b3 + c];
                            }
                            if (std::fabs(acc) > 1e-12) { gv.push_back(acc); gi.push_back(a | (b << 8) | (c << 16)); }
                        }
                g.ne = (int)gv.size() - g.e0;
                if (g.ne == 0) die("--k3g: a path with an empty Gaunt table");
                if (std::getenv("LOUPT_K3G_DUMP"))  // the table for the engine's generated contractions
                    for (int e = g.e0; e < g.e0 + g.ne; ++e)
                        std::printf("GAUNT %d%d%d %d %d %d %.17g\n", g.l[0], g.l[1], g.l[2], gi[e] & 255, (gi[e] >> 8) & 255, gi[e] >> 16, gv[e]);
                std::printf("--k3g path (%d %d %d) K %d: %d Gaunt entries, X columns %d..%d, slots at columns %d %d %d%s\n", g.l[0],
                            g.l[1], g.l[2], g.K, g.ne, g.x0, g.x0 + g.K - 1, g.off[0], g.off[1], g.off[2], g.alias ? " (aliased)" : "");
            }
            if ((int)gv.size() > kMaxGE) die("--k3g: Gaunt table over 3072 entries");
            CK(cudaMemcpyToSymbol(c_gval, gv.data(), gv.size() * sizeof(double)));
            CK(cudaMemcpyToSymbol(c_gidx, gi.data(), gi.size() * sizeof(int)));
            std::printf("--k3g: quadrature orthonormality %.2e; Din %d (was %d)\n", orth, D.Din, P.gx0);
        }
        const int ssn = S * D.Fc * nbe();
        for (int l = 0; l <= o.L; ++l) iC1[l] = add("C1_" + std::to_string(l), ssn, o.C, 1);
        if (D.l0vec > 0) {
            if (D.l0sweepb) iWsb = add("Wsb", S * S * D.l0vec, D.l0mlpc * D.nbb, 1);
            else iWl0v = add("Wl0v", D.l0vec, D.Fpv, 1);
            const int lv_max = std::min(o.L, 2);
            for (int l = 0; l <= lv_max; ++l)
                iC1v[l] = add("C1v_" + std::to_string(l), S * l0v_fv(o.L, D.l0vec, l) * o.nb, o.C, 1);
        }
        if (D.l0mlp > 0) {
            iW01 = add("W01", S * D.l0mlp, D.Fq, 1);
            ib01 = add("b01", S, D.l0mlp, 0);
            iW02 = add("W02", S * D.l0mlpc, D.l0mlp, 1);
            for (int l = 0; l <= o.L; ++l)
                iC1nl[l] = add("C1nl_" + std::to_string(l), S * D.l0mlpc * o.nb, o.C, 1);
        }
        if (o.rr > 0) {
            if (o.rr >= o.nb) die("--rad-rank must be below --nb");
            if (o.var == 2) die("--rad-rank is not implemented for --layer2 E");
            iWr = add("Wr", S * D.Fc * o.rr, o.nb, 0);
        }
        if (o.pblock) {
            if (o.L < 2) die("--pblock requires lmax >= 2");
            if (o.pR <= 0) die("--pR must be positive");
            const int nout[3] = {3, 2, 3};
            for (int l = 0; l <= 2; ++l) {
                iWpi[l] = add("Wpi_" + std::to_string(l), 2 * o.pR, o.C, 1);
                iWpo[l] = add("Wpo_" + std::to_string(l), o.C, nout[l] * o.pR, 1);
                iWlin[l] = add("Wlin_" + std::to_string(l), o.C, o.C, 1);
            }
        }
        for (int l = 1; l <= o.L; ++l) iWp[l] = add("Wp_" + std::to_string(l), P.np[l], o.C, 1);
        iW1 = add("W1", o.H, D.Din, 1);
        ial = add("alpha", S, o.H, 0);
        iu = add("u", S, o.H, 0);
        if (o.var >= 1) {
            iWx = add("Wx", o.Cm, o.H, 1);
            ibx = add("bx", S, o.Cm, 0);
            if (o.var == 1 || o.var == 3) iW2 = add("W2", D2.nb, o.Cm, 0);
            if (o.var == 3) {
                iWvs = add("Wvs", o.Cv, o.C, 1);
                iWvr = add("Wvr", l2_crv(), o.C, 1);
                iWvd = add("Wvd", D2.nb, o.Cv, 0);
                iWvt = add("Wvt", D2.nb, o.Cv, 0);
                iWvl = add("Wvl", D2.nb, o.Cv, 0);
                iWvg = add("Wvg", D2.nb, o.Cv, 0);
            }
            if (o.var == 4) {
                iWvs = add("Wvs", o.Cv, o.C, 1);
                iWvr = add("Wvr", o.Cv, o.C, 1);
                iWv1 = add("Wv1", 2 * o.Cv, o.nb2 * (o.Cm + o.Cv), 1);
                iWvc = add("Wvc", 2 * o.Cv, o.nb2 * o.Cv, 1);
                iWvq = add("Wvq", 2 * o.Cv, o.nb2 * o.Cv, 1);
            }
            if (o.var == 5) {
                if (o.Cv > 0) iWvs = add("Wvs", o.Cv, o.C, 1);
                iWss = add("Wss", o.nb2, o.Cm, 0);
                if (o.Cv > 0) {
                    iWsd = add("Wsd", o.nb2, o.Cv, 0);
                    iWdd1 = add("Wdd1", o.nb2, o.Cv, 0);
                    iWdd2 = add("Wdd2", o.nb2, o.Cv, 0);
                }
            }
            if (o.var == 6) {
                const int Sp = S * (S + 1) / 2;
                if (o.Cv > 0) iWvs = add("Wvs", o.Cv, o.C, 1);
                iW0 = add("W0", Sp * o.nb2, o.Cm, 0);
                iWsa = add("Wsa", Sp * o.nb2, o.Cm, 0);
                iWss = add("Wss", Sp * o.nb2, o.Cm, 0);
                if (o.Cv > 0) {
                    iWsd = add("Wsd", Sp * o.nb2, o.Cv, 0);
                    iWdd1 = add("Wdd1", Sp * o.nb2, o.Cv, 0);
                    iWdd2 = add("Wdd2", Sp * o.nb2, o.Cv, 0);
                }
                iUp = add("Up", Sp, o.Cm, 0);
                iVp = add("Vp", Sp, o.Cm, 0);
            }
            if (o.var == 7) {
                const int Sp2 = b2r_sp_cnt(o.b2r_sp, S);
                if (o.Cv > 0) iWvs = add("Wvs", o.Cv, o.C, 1);
                if (l2_use_vr()) iWvr = add("Wvr", l2_crv(), o.C, 1);
                if (o.Cq > 0 && o.L >= 2) iWqs = add("Wqs", o.Cq, o.C, 1);
                if (l2_use_qr() && o.L >= 2) iWqr = add("Wqr", l2_crq(), o.C, 1);
                iWss = add("Wss", Sp2 * o.nb2, o.Cm, 0);
                if (o.Cv > 0) {
                    iWsd = add("Wsd", Sp2 * o.nb2, o.Cv, 0);
                    iWdd1 = add("Wdd1", Sp2 * o.nb2, o.Cv, 0);
                    iWdd2 = add("Wdd2", Sp2 * o.nb2, o.Cv, 0);
                }
                const int Ct = b2r_ct_v(), Cdq = b2r_cdq_v();
                if (Ct > 0) iWsq = add("Wsq", Sp2 * o.nb2, Ct, 0);
                if (o.Cq > 0) {
                    iWqq1 = add("Wqq1", Sp2 * o.nb2, o.Cq, 0);
                    iWqq2 = add("Wqq2", Sp2 * o.nb2, o.Cq, 0);
                }
                if (Cdq > 0) {
                    iWdq1 = add("Wdq1", Sp2 * o.nb2, Cdq, 0);
                    iWdq2 = add("Wdq2", Sp2 * o.nb2, Cdq, 0);
                }
                if (o.H2 == 0) {
                    const int Npol = b2r_npol(o.Cm, o.Cv, o.Cq, o.b2r_x, o.b2r_dq, o.l2_rv, o.l2_rq, o.b2r_efg, o.b2r_t3);
                    iWpol = add("Wpol", Npol, o.H, 1);
                    ibpol = add("bpol", S, Npol, 0);
                }
                if (o.qk_dim > 0) {
                    const int QK = o.Cm * o.qk_dim;
                    iWq = add("Wq", QK, o.H, 1);
                    ibq = add("bq", S, QK, 0);
                    iWk = add("Wk", QK, o.H, 1);
                    ibk = add("bk", S, QK, 0);
                }
                if (o.b2r_iter == 2) {
                    iWrels = add("Wrels", S * b2r_cm_rel_v(), o.Cm, 0);
                    if (b2r_cv_rel_v() > 0) iWrelv = add("Wrelv", S * b2r_cv_rel_v(), o.Cv, 0);
                }
            }
            if (o.l1_eqgate > 0) {
                iWev = add("Wev", 4, o.C, 1);
                if (o.L >= 2) iWeq = add("Weq", 2, o.C, 1);
                iWeqg = add("Weqg", eqg_ng(), o.H, 1);
                ibeqg = add("beqg", S, eqg_ng(), 0);
            }
            if (o.var == 2) {
                for (int l = 0; l <= o.L; ++l) iC2[l] = add("C2_" + std::to_string(l), o.nb * o.Cm, o.C2, 1);
                for (int l = 1; l <= o.L; ++l) {
                    iU2[l] = add("U2_" + std::to_string(l), o.K2e, o.C2, 1);
                    iV2[l] = add("V2_" + std::to_string(l), o.K2e, o.C, 1);
                }
            }
            if (o.var != 5 && o.var != 6 && !(o.var == 7 && o.H2 == 0)) {
                iW3 = add("W3", o.H2, o.H + D.D2f, 1);
                ial2 = add("alpha2", S, o.H2, 0);
                iu2 = add("u2", S, o.H2, 0);
                if (o.l2_skip) iu2lin = add("u2lin", S, D.D2f, 0);
            }
        }
        if (D.c0) iWl0 = add("Wl0", D.c0, D.Fw, 0);
        if (o.tail_rc > 0.0) {
            if (!rc_pair_table().empty()) die("--tail-rc with --rc-pair is not supported");
            tPK = S * (S + 1) / 2 * o.tail_k;
            iWt = add("Wt", S * (S + 1) / 2, o.tail_k, 0);
        }
        CK(cudaStreamCreate(&st));
        CKB(cublasCreate(&cb));
        CKB(cublasSetStream(cb, st));
        p.alloc(ntot); g.alloc(ntot);
        g.zero(ntot, st);
        std::vector<T> e0v(S, (T)0);
        e0z.up(e0v);
    }

    void init_params(uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<T> h(ntot, (T)0);
        auto fill = [&](int idx, double sd) {
            for (long k = 0; k < slots[idx].n; ++k) h[slots[idx].off + k] = (T)(sd * nd(rng));
        };
        for (int l = 0; l <= o.L; ++l) fill(iC1[l], 1.0 / std::sqrt((double)nbe()));
        if (o.rr > 0) fill(iWr, 1.0 / std::sqrt((double)o.nb));
        if (o.pblock) {
            const int nout[3] = {3, 2, 3};
            for (int l = 0; l <= 2; ++l) {
                fill(iWpi[l], 1.0 / std::sqrt((double)o.C));
                fill(iWpo[l], 0.1 / std::sqrt((double)(nout[l] * o.pR)));
                fill(iWlin[l], 0.1 / std::sqrt((double)o.C));
            }
        }
        for (int l = 1; l <= o.L; ++l) fill(iWp[l], 1.0 / std::sqrt((double)o.C));
        fill(iW1, 1.0 / std::sqrt((double)D.Din));
        fill(iu, 1.0 / std::sqrt((double)o.H));
        if (D.c0) fill(iWl0, 1.0 / std::sqrt((double)D.Fw));
        if (D.l0vec > 0) {
            if (D.l0sweepb) fill(iWsb, 0.5 / std::sqrt((double)(D.l0mlpc * D.nbb)));
            else fill(iWl0v, 1.0 / std::sqrt((double)D.Fpv));
            const int lv_max = std::min(o.L, 2);
            for (int l = 0; l <= lv_max; ++l) fill(iC1v[l], 0.5 / std::sqrt((double)o.nb));
        }
        if (D.l0mlp > 0) {
            fill(iW01, 1.0 / std::sqrt((double)D.Fq));
            fill(iW02, 1.0 / std::sqrt((double)D.l0mlp));
            for (int l = 0; l <= o.L; ++l) fill(iC1nl[l], 0.5 / std::sqrt((double)o.nb));
        }
        if (o.var >= 1) {
            fill(iWx, 1.0 / std::sqrt((double)o.H));
            if (o.var == 1 || o.var == 3) fill(iW2, 1.0 / std::sqrt((double)D2.nb));
            if (o.var == 3) {
                fill(iWvs, 1.0 / std::sqrt((double)o.C));
                fill(iWvr, 1.0 / std::sqrt((double)o.C));
                fill(iWvd, 1.0 / std::sqrt((double)D2.nb));
                fill(iWvt, 1.0 / std::sqrt((double)D2.nb));
                fill(iWvl, 1.0 / std::sqrt((double)D2.nb));
                fill(iWvg, 1.0 / std::sqrt((double)D2.nb));
            }
            if (o.var == 4) {
                fill(iWvs, 1.0 / std::sqrt((double)o.C));
                fill(iWvr, 1.0 / std::sqrt((double)o.C));
                fill(iWv1, 1.0 / std::sqrt((double)(o.nb2 * (o.Cm + o.Cv))));
                fill(iWvc, 1.0 / std::sqrt((double)(o.nb2 * o.Cv)));
                fill(iWvq, 1.0 / std::sqrt((double)(o.nb2 * o.Cv)));
            }
            if (o.var == 5) {
                if (o.Cv > 0) fill(iWvs, 1.0 / std::sqrt((double)o.C));
                fill(iWss, 0.1 / std::sqrt((double)(o.nb2 * o.Cm)));
                if (o.Cv > 0) {
                    fill(iWsd, 0.1 / std::sqrt((double)(o.nb2 * o.Cv)));
                    fill(iWdd1, 0.1 / std::sqrt((double)(o.nb2 * o.Cv)));
                    fill(iWdd2, 0.1 / std::sqrt((double)(o.nb2 * o.Cv)));
                }
            }
            if (o.var == 6) {
                if (o.Cv > 0) fill(iWvs, 1.0 / std::sqrt((double)o.C));
                fill(iW0, 0.5 / std::sqrt((double)o.nb2));
                fill(iWsa, 0.5 / std::sqrt((double)o.nb2));
                fill(iWss, 0.5 / std::sqrt((double)o.nb2));
                if (o.Cv > 0) {
                    fill(iWsd, 0.5 / std::sqrt((double)o.nb2));
                    fill(iWdd1, 0.5 / std::sqrt((double)o.nb2));
                    fill(iWdd2, 0.5 / std::sqrt((double)o.nb2));
                }
                fill(iUp, 0.1 / std::sqrt((double)o.Cm));
                fill(iVp, 0.1 / std::sqrt((double)o.Cm));
            }
            if (o.var == 7) {
                if (o.Cv > 0) fill(iWvs, 1.0 / std::sqrt((double)o.C));
                if (l2_use_vr()) fill(iWvr, 1.0 / std::sqrt((double)o.C));
                if (iWqs >= 0) fill(iWqs, 1.0 / std::sqrt((double)o.C));
                if (iWqr >= 0) fill(iWqr, 1.0 / std::sqrt((double)o.C));
                fill(iWss, 0.1 / std::sqrt((double)(o.nb2 * o.Cm)));
                if (o.Cv > 0) {
                    fill(iWsd, 0.1 / std::sqrt((double)(o.nb2 * o.Cv)));
                    fill(iWdd1, 0.1 / std::sqrt((double)(o.nb2 * o.Cv)));
                    fill(iWdd2, 0.1 / std::sqrt((double)(o.nb2 * o.Cv)));
                }
                const int Ct = b2r_ct_v(), Cdq = b2r_cdq_v();
                if (Ct > 0) fill(iWsq, 0.1 / std::sqrt((double)(o.nb2 * Ct)));
                if (o.Cq > 0) {
                    fill(iWqq1, 0.1 / std::sqrt((double)(o.nb2 * o.Cq)));
                    fill(iWqq2, 0.1 / std::sqrt((double)(o.nb2 * o.Cq)));
                }
                if (Cdq > 0) {
                    fill(iWdq1, 0.1 / std::sqrt((double)(o.nb2 * Cdq)));
                    fill(iWdq2, 0.1 / std::sqrt((double)(o.nb2 * Cdq)));
                }
                if (o.H2 == 0) fill(iWpol, 0.02 / std::sqrt((double)o.H));
                if (o.qk_dim > 0) {
                    fill(iWq, 0.2 / std::sqrt((double)o.H));
                    fill(iWk, 0.2 / std::sqrt((double)o.H));
                }
                if (o.b2r_iter == 2) {
                    fill(iWrels, 0.05 / std::sqrt((double)o.Cm));
                    if (iWrelv >= 0) fill(iWrelv, 0.05 / std::sqrt((double)o.Cv));
                }
            }
            if (o.l1_eqgate > 0) {
                const bool gen_q = (o.L == 1 && eqg_nq_out() > 0);
                fill(iWev, (gen_q ? 1.0 : 0.5) / std::sqrt((double)o.C));
                if (iWeq >= 0) fill(iWeq, 0.5 / std::sqrt((double)o.C));
                fill(iWeqg, (gen_q ? 0.3 : 0.02) / std::sqrt((double)o.H));
                if (gen_q) fill(ibeqg, 1.0);
            }
            if (o.var == 2) {
                for (int l = 0; l <= o.L; ++l) fill(iC2[l], 1.0 / std::sqrt((double)(o.nb * o.Cm)));
                for (int l = 1; l <= o.L; ++l) { fill(iU2[l], 1.0 / std::sqrt((double)o.C2)); fill(iV2[l], 1.0 / std::sqrt((double)o.C)); }
            }
            if (o.var != 5 && o.var != 6 && !(o.var == 7 && o.H2 == 0)) {
                fill(iW3, 1.0 / std::sqrt((double)(o.H + D.D2f)));
                fill(iu2, 0.1 / std::sqrt((double)o.H2));
                if (o.l2_skip) fill(iu2lin, 0.005 / std::sqrt((double)std::max(1, D.D2f)));
            }
        }
        p.up(h);
        std::vector<T> one(D.Din, (T)1), zero(D.Din, (T)0);
        mu.up(zero); istd.up(one);
        std::vector<T> one2(std::max(1, D.D2f), (T)1);
        istd2.up(one2);
    }

    void ensure_cap(int N, int E, int B, int Z, int M) {
        if (N <= Ncap && E <= Ecap && B <= Bcap && Z <= Zcap && M <= Mcap) return;
        N = std::max(N, Ncap); E = std::max(E, Ecap); B = std::max(B, Bcap); Z = std::max(Z, Zcap); M = std::max(M, Mcap);
        Ncap = N; Ecap = E; Bcap = B; Zcap = Z; Mcap = M;
        const size_t n2 = dup * (size_t)N;
        bz.alloc(N); brow.alloc(N + 1); bmol.alloc(N); bafr.alloc(N);
        brcv.alloc(E); bsnd.alloc(E); brev.alloc(E); bzedge.alloc(std::max(Z, 1)); bhasS.alloc(B); bhasEI.alloc(B); baoff.alloc(B + 1);
        mol_g.alloc(std::max(M, 1)); nmolg.alloc(B);
        bsw.alloc(N); bez.alloc(N); bFz.alloc(3 * (size_t)N); bFref.alloc(3 * (size_t)N); bei.alloc(N); barms.alloc(3 * (size_t)N);
        if (!rc_pair_table().empty()) {
            besc.alloc(E);
            CK(cudaMemcpyToSymbol(d_pair_esc, &besc.p, sizeof(besc.p)));
        }
        bvec.alloc(3 * (size_t)E); bdsw.alloc(3 * (size_t)std::max(Z, 1)); bE.alloc(B); bS.alloc(9 * (size_t)B); bvol.alloc(B);
        bw.alloc(B); bnat.alloc(B); bVz.alloc(9 * (size_t)B);
        const int ssn = S * D.Fc * nbe();
        for (int l = 0; l <= o.L; ++l) {
            const size_t r2 = dup * (size_t)R(l, N);
            Gx[l].alloc(r2 * ssn); Gxb[l].alloc(r2 * ssn);
            A[l].alloc(r2 * o.C); Ah[l].alloc(r2 * o.C); Ab[l].alloc(r2 * o.C); Ahb[l].alloc(r2 * o.C);
            if (l >= 1) { PQ[l].alloc(r2 * P.np[l]); PQb[l].alloc(r2 * P.np[l]); }
        }
        if (o.pblock) {
            const int nout[3] = {3, 2, 3};
            for (int l = 0; l <= o.L; ++l) {
                const size_t r2 = dup * (size_t)R(l, N);
                Ap[l].alloc(r2 * o.C); Apb[l].alloc(r2 * o.C);
                if (l <= 2) {
                    PU[l].alloc(r2 * 2 * o.pR); PUb[l].alloc(r2 * 2 * o.pR);
                    PB[l].alloc(r2 * nout[l] * o.pR); PBb[l].alloc(r2 * nout[l] * o.pR);
                }
            }
        }
        const size_t gsz = (size_t)N * D.nlm * D.F * o.nb;
        const size_t gszc = (size_t)N * D.nlm * D.Fc * o.nb;
        dG.alloc(gszc); Gd.alloc(gsz); qf.alloc(4 * (size_t)N);
        if (D.c0) { Gc.alloc(gszc); Gdc.alloc(gszc); dGf.alloc(gsz); dGc2.alloc(2 * gszc); }
        if (o.rr > 0) {
            const size_t gszr = (size_t)N * D.nlm * D.Fc * o.rr;
            Gr.alloc(gszr); Gdr.alloc(gszr); dGr.alloc(gszr); dGr2.alloc(2 * gszr);
        }
        if (D.Fq) { feat.alloc((size_t)N * D.Fq); featd.alloc((size_t)N * D.Fq); fbar.alloc((size_t)N * D.Fq); }
        if (D.Fpv) { pdir.alloc((size_t)N * D.Fpv * 3); pdird.alloc((size_t)N * D.Fpv * 3); pbar.alloc((size_t)(D.l0sweepb ? dup : 1) * N * D.Fpv * 3); }
        if (D.Fqd) { qdir.alloc((size_t)N * D.Fqd * 5); qdird.alloc((size_t)N * D.Fqd * 5); qbar.alloc((size_t)N * D.Fqd * 5); }
        if (D.l0vec > 0) {
            const int nlm_v = l0v_nlm(o.L), lv_max = std::min(o.L, 2);
            const size_t gvsz = (size_t)N * nlm_v * D.Fpv * 3 * o.nb;
            const size_t gvcsz = (size_t)N * nlm_v * D.l0vec * 3 * o.nb;
            if (!D.l0sweepb) { bGv.alloc(gvsz); Gvd_l0.alloc(gvsz); dGv.alloc(gvsz); }
            Gvc.alloc(gvcsz); Gvdc.alloc(gvcsz); Gvcb.alloc(gvcsz); Gvcb2.alloc(2 * gvcsz);
            for (int l = 0; l <= lv_max; ++l) {
                const size_t r2 = dup * (size_t)R(l, N);
                const int sv = S * l0v_fv(o.L, D.l0vec, l) * o.nb;
                Gvx[l].alloc(r2 * sv); Gvxb[l].alloc(r2 * sv);
            }
        }
        if (D.l0mlp > 0) {
            const size_t gnlsz = (size_t)N * D.nlm * D.l0mlpc * o.nb;
            Z0nl.alloc(n2 * D.l0mlp); H0nl.alloc(n2 * D.l0mlp);
            cnl.alloc(n2 * D.l0mlpc); cnlb.alloc(n2 * D.l0mlpc);
            Gnl.alloc(dup * gnlsz); dGnl2.alloc(dup * gnlsz);
            const int snl = S * D.l0mlpc * o.nb;
            for (int l = 0; l <= o.L; ++l) {
                const size_t r2 = dup * (size_t)R(l, N);
                Gnlx[l].alloc(r2 * snl); Gnlxb[l].alloc(r2 * snl);
            }
        }
        X.alloc(n2 * D.Din); Xn.alloc(n2 * D.Din); Xb.alloc(n2 * D.Din); Xnb.alloc(n2 * D.Din);
        Z1.alloc(n2 * o.H); Hh.alloc(n2 * o.H); Hb.alloc(n2 * o.H); Z1b.alloc(n2 * o.H); Eml.alloc(n2);
        if (o.var >= 1) {
            xm.alloc(n2 * o.Cm); xmb.alloc(n2 * o.Cm);
            if (o.var == 1 || o.var == 3) { G2.alloc(n2 * D2.nb * o.Cm); G2b.alloc(n2 * D2.nb * o.Cm); }
            if (o.var == 3) {
                vs.alloc(n2 * 3 * o.Cv); vsb.alloc(n2 * 3 * o.Cv);
                vr.alloc(n2 * 3 * l2_crv()); vrb.alloc(n2 * 3 * l2_crv());
                Gvd.alloc(n2 * D2.nb * o.Cv); Gvdb.alloc(n2 * D2.nb * o.Cv);
                Gvt.alloc(n2 * 3 * D2.nb * o.Cv); Gvtb.alloc(n2 * 3 * D2.nb * o.Cv);
                Gvl.alloc(n2 * 3 * D2.nb * o.Cv); Gvlb.alloc(n2 * 3 * D2.nb * o.Cv);
                Gvg.alloc(n2 * 3 * D2.nb * o.Cv); Gvgb.alloc(n2 * 3 * D2.nb * o.Cv);
                vd1.alloc(n2 * 3 * o.Cv); vd1b.alloc(n2 * 3 * o.Cv);
                vd2.alloc(n2 * 3 * o.Cv); vd2b.alloc(n2 * 3 * o.Cv);
            }
            if (o.var == 4) {
                const int M2 = o.Cm + 3 * o.Cv, B2 = 4 * o.nb2, Ns = o.nb2 * (o.Cm + o.Cv), Nc = o.nb2 * o.Cv;
                vs.alloc(n2 * 3 * o.Cv); vsb.alloc(n2 * 3 * o.Cv);
                vr.alloc(n2 * 3 * o.Cv); vrb.alloc(n2 * 3 * o.Cv);
                msend.alloc(n2 * M2); msendb.alloc(n2 * M2);
                Mvt.alloc(n2 * B2 * M2); dMvt.alloc(n2 * B2 * M2);
                V1.alloc(n2 * 3 * Ns); V1b.alloc(n2 * 3 * Ns);
                Vc.alloc(n2 * 3 * Nc); Vcb.alloc(n2 * 3 * Nc);
                Vq.alloc(n2 * 5 * Nc); Vqb.alloc(n2 * 5 * Nc);
                PQ1.alloc(n2 * 3 * 2 * o.Cv); PQ1b.alloc(n2 * 3 * 2 * o.Cv);
                PQc.alloc(n2 * 3 * 2 * o.Cv); PQcb.alloc(n2 * 3 * 2 * o.Cv);
                PQq.alloc(n2 * 5 * 2 * o.Cv); PQqb.alloc(n2 * 5 * 2 * o.Cv);
            }
            if ((o.var == 5 || o.var == 6) && o.Cv > 0) {
                vs.alloc(n2 * 3 * o.Cv); vsb.alloc(n2 * 3 * o.Cv);
            }
            if (o.var == 7) {
                rphi.alloc(n2 * o.Cm); rphib.alloc(n2 * o.Cm);
                if (o.Cv > 0) {
                    vs.alloc(n2 * 3 * o.Cv); vsb.alloc(n2 * 3 * o.Cv);
                    if (l2_use_vr()) { vr.alloc(n2 * 3 * l2_crv()); vrb.alloc(n2 * 3 * l2_crv()); }
                    rE.alloc(n2 * 3 * o.Cv); rEb.alloc(n2 * 3 * o.Cv);
                }
                const int Ct = b2r_ct_v();
                if (o.Cq > 0) {
                    qs.alloc(n2 * 5 * o.Cq); qsb.alloc(n2 * 5 * o.Cq);
                }
                if (Ct > 0) {
                    rT.alloc(n2 * 5 * Ct); rTb.alloc(n2 * 5 * Ct);
                }
                if (l2_use_qr()) { qr.alloc(n2 * 5 * l2_crq()); qrb.alloc(n2 * 5 * l2_crq()); }
                if (o.H2 == 0) {
                    const int Npol = b2r_npol(o.Cm, o.Cv, o.Cq, o.b2r_x, o.b2r_dq, o.l2_rv, o.l2_rq, o.b2r_efg, o.b2r_t3);
                    pol.alloc(n2 * Npol); polb.alloc(n2 * Npol);
                }
                if (o.qk_dim > 0) {
                    const int QK = o.Cm * o.qk_dim;
                    rQ.alloc(n2 * QK); rQb.alloc(n2 * QK);
                    rK.alloc(n2 * QK); rKb.alloc(n2 * QK);
                }
                if (o.b2r_iter == 2) {
                    rphi0.alloc(n2 * o.Cm);
                    xm1.alloc(n2 * o.Cm); xm1b.alloc(n2 * o.Cm);
                    rphib_rel.alloc(n2 * o.Cm);
                    if (o.Cv > 0) rE0.alloc(n2 * 3 * o.Cv);
                    if (b2r_cv_rel_v() > 0) {
                        vs1.alloc(n2 * 3 * o.Cv); vs1b.alloc(n2 * 3 * o.Cv);
                        rEb_rel.alloc(n2 * 3 * o.Cv);
                    }
                }
            }
            if (o.l1_eqgate > 0) {
                eqev.alloc(n2 * 3 * 4); eqevb.alloc(n2 * 3 * 4);
                if (o.L >= 2) { eqeq.alloc(n2 * 5 * 2); eqeqb.alloc(n2 * 5 * 2); }
                const int Ng = eqg_ng();
                eqg.alloc(n2 * Ng); eqgb.alloc(n2 * Ng);
            }
            if (o.var == 2) {
                const size_t nbs = (size_t)D.nlm * o.nb;
                Bb.alloc((size_t)E * nbs); if (dup == 2) Bd.alloc((size_t)E * nbs);
                for (int l = 0; l <= o.L; ++l) {
                    const size_t r2 = dup * (size_t)R(l, N);
                    G2e[l].alloc(r2 * o.nb * o.Cm); G2eb[l].alloc(r2 * o.nb * o.Cm);
                    A2[l].alloc(r2 * o.C2); A2b[l].alloc(r2 * o.C2);
                    if (l >= 1) { PQ2[l].alloc(r2 * 2 * o.K2e); PQ2b[l].alloc(r2 * 2 * o.K2e); }
                }
            }
            if (o.var != 5 && o.var != 6 && !(o.var == 7 && o.H2 == 0)) {
                mvec.alloc(n2 * D.D2f); mb.alloc(n2 * D.D2f);
                In2.alloc(n2 * (o.H + D.D2f)); In2b.alloc(n2 * (o.H + D.D2f));
                Z2.alloc(n2 * o.H2); H2h.alloc(n2 * o.H2); H2b.alloc(n2 * o.H2); Z2b.alloc(n2 * o.H2);
            }
        }
        F.alloc(3 * (size_t)N); vir_a.alloc(9 * (size_t)N); dF.alloc(3 * (size_t)N); enode.alloc(N); bar_en.alloc(N);
        swdot.alloc(N); al.alloc(N); be.alloc(N); g_e.alloc(3 * (size_t)E); Eg.alloc(B); Vg.alloc(9 * (size_t)B); dV.alloc(9 * (size_t)B);
        eps.alloc(9 * (size_t)B);
        gs_sum.alloc((size_t)B * S); gs_cnt.alloc((size_t)B * S); gs_grad.alloc((size_t)B * S);
        dnet.alloc(3 * (size_t)std::max(M, 1)); dtrq.alloc(3 * (size_t)std::max(M, 1));
        bG.alloc(gsz);
        if (iWt >= 0) {
            bTE.alloc((size_t)N * tPK); bTF.alloc(3 * (size_t)N * tPK); bTV.alloc(9 * (size_t)B * tPK); et.alloc(N);
        }
    }

    // Free large FP32 trainer scratch buffers before LOUPT_WS/MD allocates (keeps p, e0z, bzedge, bdsw!)
    void free_ws_scratch() {
        bz.release(); brow.release(); bmol.release(); bafr.release();
        brcv.release(); bsnd.release(); brev.release();
        bsw.release(); bez.release(); bFz.release(); bFref.release(); bei.release(); barms.release();
        bvec.release(); bE.release(); bS.release(); bvol.release(); bw.release(); bnat.release(); bVz.release();
        for (int l = 0; l <= o.L; ++l) {
            Gx[l].release(); Gxb[l].release(); A[l].release(); Ah[l].release(); Ab[l].release(); Ahb[l].release();
            if (l >= 1) { PQ[l].release(); PQb[l].release(); }
            Ap[l].release(); Apb[l].release(); PU[l].release(); PUb[l].release(); PB[l].release(); PBb[l].release();
            Gnlx[l].release(); Gnlxb[l].release(); G2e[l].release(); G2eb[l].release(); A2[l].release(); A2b[l].release();
            if (l >= 1) { PQ2[l].release(); PQ2b[l].release(); }
            if (l <= 2) { Gvx[l].release(); Gvxb[l].release(); }
        }
        dG.release(); Gd.release(); qf.release(); Gc.release(); Gdc.release(); dGf.release(); dGc2.release();
        Gr.release(); Gdr.release(); dGr.release(); dGr2.release();
        feat.release(); featd.release(); fbar.release();
        pdir.release(); pdird.release(); pbar.release();
        qdir.release(); qdird.release(); qbar.release();
        bGv.release(); Gvd_l0.release(); dGv.release(); Gvc.release(); Gvdc.release(); Gvcb.release(); Gvcb2.release();
        Z0nl.release(); H0nl.release(); cnl.release(); cnlb.release(); Gnl.release(); dGnl2.release();
        X.release(); Xn.release(); Xb.release(); Xnb.release();
        Z1.release(); Hh.release(); Hb.release(); Z1b.release(); Eml.release();
        xm.release(); xmb.release(); G2.release(); G2b.release();
        vs.release(); vsb.release(); vr.release(); vrb.release();
        Gvd.release(); Gvdb.release(); Gvt.release(); Gvtb.release(); Gvl.release(); Gvlb.release(); Gvg.release(); Gvgb.release();
        vd1.release(); vd1b.release(); vd2.release(); vd2b.release();
        msend.release(); msendb.release(); Mvt.release(); dMvt.release();
        V1.release(); V1b.release(); Vc.release(); Vcb.release(); Vq.release(); Vqb.release();
        PQ1.release(); PQ1b.release(); PQc.release(); PQcb.release(); PQq.release(); PQqb.release();
        rphi.release(); rphib.release(); rE.release(); rEb.release(); qs.release(); qsb.release();
        rT.release(); rTb.release(); qr.release(); qrb.release(); pol.release(); polb.release();
        rQ.release(); rQb.release(); rK.release(); rKb.release();
        eqev.release(); eqevb.release(); eqeq.release(); eqeqb.release(); eqg.release(); eqgb.release();
        Bb.release(); Bd.release(); mvec.release(); mb.release(); In2.release(); In2b.release();
        Z2.release(); H2h.release(); H2b.release(); Z2b.release();
        F.release(); vir_a.release(); dF.release(); enode.release(); bar_en.release();
        swdot.release(); al.release(); be.release(); g_e.release(); Eg.release(); Vg.release(); dV.release(); eps.release();
        bG.release(); bTE.release(); bTF.release(); bTV.release(); et.release();
        Ncap = Ecap = Bcap = Zcap = Mcap = 0;
    }

    // ------------------------------------------------------------------------------------- batch
    int N = 0, E = 0, B = 0, Ez = 0, M = 0;
    template <typename DS>
    BatchSeg make_seg(const DS& ds, const int* frames, int nB) {
        BatchSeg s{};
        s.B = nB;
        s.a0[0] = s.e0[0] = s.z0[0] = s.m0[0] = 0;
        for (int k = 0; k < nB; ++k) {
            const int f = frames[k];
            s.fr[k] = f; s.da[k] = ds.da[f]; s.de[k] = ds.de[f]; s.dz[k] = ds.dz[f]; s.dm[k] = ds.dm[f];
            s.a0[k + 1] = s.a0[k] + ds.na[f]; s.e0[k + 1] = s.e0[k] + ds.ne[f];
            s.z0[k + 1] = s.z0[k] + ds.nz[f]; s.m0[k + 1] = s.m0[k] + ds.nm[f];
        }
        return s;
    }
    void load_batch(const Dataset<T>& ds, const BatchSeg& s) {
        N = s.a0[s.B]; E = s.e0[s.B]; B = s.B; Ez = s.z0[s.B]; M = s.m0[s.B];
        ensure_cap(N, E, B, Ez, M);
        nS_b = nmol_b = nei_b = 0;
        for (int k = 0; k < s.B; ++k) {
            const int f = s.fr[k];
            nS_b += ds.hasS_h[f] ? 1 : 0;
            nmol_b += ds.nm[f] > 0 ? 1 : 0;
            nei_b += ds.hasEI_h[f] ? ds.na[f] : 0;
        }
        ei_mask = ds.ei_mixed;
        k_gather_atoms<T><<<nblk(N), 256, 0, st>>>(s, ds.zsp.p, ds.rowstart.p, ds.mol.p, ds.sw.p, ds.ez.p, ds.Fz.p, ds.Fref.p, ds.ei.p,
                                                  ds.arms.p, bz.p, brow.p, bmol.p, bafr.p, bsw.p, bez.p, bFz.p, bFref.p, bei.p, barms.p);
        k_gather_edges<T><<<nblk(E), 256, 0, st>>>(s, ds.rcv.p, ds.snd.p, ds.rev.p, ds.vec.p, brcv.p, bsnd.p, brev.p, bvec.p);
        if (!rc_pair_table().empty()) k_edge_pair_scale<<<nblk(E), 256, 0, st>>>(E, brcv.p, bsnd.p, bz.p, besc.p);
        if (Ez) k_gather_zbl<T><<<nblk(Ez), 256, 0, st>>>(s, ds.zedge.p, ds.dsw.p, bzedge.p, bdsw.p);
        k_gather_frames<T><<<nblk(std::max(M, B + 1)), 256, 0, st>>>(s, ds.Eref.p, ds.Sref.p, ds.vol.p, ds.w.p, ds.nat.p, ds.hasS.p,
                                                                     ds.hasEI.p, ds.Vz.p, bE.p, bS.p, bvol.p, bw.p, bnat.p, bhasS.p,
                                                                     bhasEI.p, bVz.p, baoff.p, mol_g.p, nmolg.p);
        // G of the batch: a copy of the dataset's rows (frames are contiguous per segment)
        const size_t blk = (size_t)D.nlm * D.F * o.nb;
        for (int k = 0; k < s.B; ++k)
            CK(cudaMemcpyAsync(bG.p + (size_t)s.a0[k] * blk, ds.G.p + (size_t)s.da[k] * blk, (size_t)(s.a0[k + 1] - s.a0[k]) * blk * sizeof(T),
                               cudaMemcpyDeviceToDevice, st));
        if (D.l0vec > 0 && !D.l0sweepb) {
            const size_t vblk = (size_t)l0v_nlm(o.L) * D.Fpv * 3 * o.nb;
            for (int k = 0; k < s.B; ++k)
                CK(cudaMemcpyAsync(bGv.p + (size_t)s.a0[k] * vblk, ds.Gv.p + (size_t)s.da[k] * vblk,
                                   (size_t)(s.a0[k + 1] - s.a0[k]) * vblk * sizeof(T), cudaMemcpyDeviceToDevice, st));
        }
        if (iWt >= 0) {
            if (ds.tPK != tPK) die("--tail-rc: the dataset has no tail geometry");
            const size_t pk = (size_t)tPK * sizeof(T);
            for (int k = 0; k < s.B; ++k) {
                const size_t na = (size_t)(s.a0[k + 1] - s.a0[k]);
                CK(cudaMemcpyAsync(bTE.p + (size_t)s.a0[k] * tPK, ds.tE.p + (size_t)s.da[k] * tPK, na * pk, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(bTF.p + 3 * (size_t)s.a0[k] * tPK, ds.tF.p + 3 * (size_t)s.da[k] * tPK, 3 * na * pk,
                                   cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(bTV.p + 9 * (size_t)k * tPK, ds.tV.p + 9 * (size_t)s.fr[k] * tPK, 9 * pk, cudaMemcpyDeviceToDevice, st));
            }
        }
        if (D.Fq)
            k_l0_feat<T><<<nblk(N, 128), 128, 0, st>>>(N, D, (T)o.r0, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, 0, nullptr, nullptr,
                                                       nullptr, feat.p, nullptr, pdir.p, nullptr, (T)o.r0_short, qdir.p, nullptr);
    }
    // layer 1's G (mode 0) or its tangent Gd (mode 1, along dF / eps) of the batch in the buffers
    void edge_G(int mode, T* out, T* outv = nullptr) {
        if (D.Fq) {
            k_l0_feat<T><<<nblk(N, 128), 128, 0, st>>>(N, D, (T)o.r0, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, mode,
                                                       mode ? dF.p : nullptr, mode ? eps.p : nullptr, mode ? bafr.p : nullptr,
                                                       feat.p, mode ? featd.p : nullptr, pdir.p, mode ? pdird.p : nullptr, (T)o.r0_short,
                                                       qdir.p, mode ? qdird.p : nullptr);
            if (D.F > S) {
                if (mode)
                    run_edge_Gf<T, 1>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, dF.p, eps.p, bafr.p, feat.p, featd.p, out, st,
                                      pdir.p, pdird.p, qdir.p, qdird.p);
                else
                    run_edge_Gf<T, 0>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, nullptr, nullptr, nullptr, feat.p, nullptr,
                                      out, st, pdir.p, nullptr, qdir.p, nullptr);
            } else if (mode) {
                run_edge_G<T, 1>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, dF.p, eps.p, bafr.p, out, st);
            } else {
                run_edge_G<T, 0>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, nullptr, nullptr, nullptr, out, st);
            }
            if (D.l0vec > 0 && !D.l0sweepb) {
                T* gv = outv ? outv : (mode ? Gvd_l0.p : bGv.p);
                if (mode)
                    k_edge_Gv<T, 1><<<N, 128, 0, st>>>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bvec.p, dF.p, eps.p, bafr.p, pdir.p, pdird.p, gv);
                else
                    k_edge_Gv<T, 0><<<N, 128, 0, st>>>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bvec.p, nullptr, nullptr, nullptr, pdir.p, nullptr, gv);
            }
        } else if (mode) {
            run_edge_G<T, 1>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, dF.p, eps.p, bafr.p, out, st);
        } else {
            run_edge_G<T, 0>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, nullptr, nullptr, nullptr, out, st);
        }
    }
    // G of a whole dataset (geometry only), batch by batch of consecutive frames
    void compute_G(Dataset<T>& ds) {
        const size_t blk = (size_t)D.nlm * D.F * o.nb;
        const bool pre_gv = (D.l0vec > 0 && !D.l0sweepb);
        const size_t vblk = pre_gv ? (size_t)l0v_nlm(o.L) * D.Fpv * 3 * o.nb : 0;
        ds.G.alloc((size_t)ds.Na * blk);
        if (pre_gv) ds.Gv.alloc((size_t)ds.Na * vblk);
        for (int f0 = 0; f0 < ds.nf; f0 += 16) {
            const int nB = std::min(16, ds.nf - f0);
            std::vector<int> fr(nB);
            for (int k = 0; k < nB; ++k) fr[k] = f0 + k;
            BatchSeg s = make_seg(ds, fr.data(), nB);
            N = s.a0[nB]; E = s.e0[nB]; B = nB; Ez = s.z0[nB]; M = s.m0[nB];
            ensure_cap(N, E, B, Ez, M);
            k_gather_atoms<T><<<nblk(N), 256, 0, st>>>(s, ds.zsp.p, ds.rowstart.p, ds.mol.p, ds.sw.p, ds.ez.p, ds.Fz.p, ds.Fref.p, ds.ei.p,
                                                      ds.arms.p, bz.p, brow.p, bmol.p, bafr.p, bsw.p, bez.p, bFz.p, bFref.p, bei.p, barms.p);
            k_gather_edges<T><<<nblk(E), 256, 0, st>>>(s, ds.rcv.p, ds.snd.p, ds.rev.p, ds.vec.p, brcv.p, bsnd.p, brev.p, bvec.p);
            if (!rc_pair_table().empty()) k_edge_pair_scale<<<nblk(E), 256, 0, st>>>(E, brcv.p, bsnd.p, bz.p, besc.p);
            edge_G(0, ds.G.p + (size_t)ds.da[f0] * blk, pre_gv ? ds.Gv.p + (size_t)ds.da[f0] * vblk : nullptr);
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
    }

    // ------------------------------------------------------------------------------------- forward
    T c0() const { return (T)(o.a0 / (double)sigma0); }
    T Ksn() const { return (T)((double)sigma0 * (double)sigma0 * o.kappa * o.kappa); }
    LPtr lp(Buf<T>* b) { LPtr x{}; for (int l = 0; l < kNL; ++l) x.p[l] = b[l].p; return x; }

    // layer 1 up to A (tangent = 1: the tangent rows from Gd)
    void l1_A(bool tangent) {
        const int ssn = S * D.Fc * nbe();
        const Dims Dk = Dr();
        const T* gsrc = tangent ? Gd.p : bG.p;
        if (D.c0) {  // --l0-c: the layer-0 columns mixed by the current Wl0
            T* gc = tangent ? Gdc.p : Gc.p;
            const long rows = (long)N * D.nlm;
            k_l0_compress<T><<<nblk(rows * D.Fc * o.nb), 256, 0, st>>>(rows, D, par(iWl0), gsrc, gc);
            gsrc = gc;
        }
        if (o.g16 && !tangent) {  // G (compressed: Gc) as binary16; idempotent, so repeated forwards of a batch agree
            const long ng = (long)N * D.nlm * (D.c0 ? D.Fc : D.F) * o.nb;
            k_round_half<T><<<nblk(ng), 256, 0, st>>>(ng, const_cast<T*>(gsrc));
        }
        if (o.rr > 0) {  // --rad-rank: the learned radial combinations
            T* gr = tangent ? Gdr.p : Gr.p;
            const long rows = (long)N * D.nlm;
            k_rad_proj<T><<<nblk(rows * D.Fc * o.rr), 256, 0, st>>>(rows, N, D, o.rr, bz.p, par(iWr), gsrc, gr);
            gsrc = gr;
        }
        for (int l = 0; l <= o.L; ++l) {
            const int r = R(l, N);
            const size_t ofs = tangent ? (size_t)r : 0;
            k_build_gx<T><<<nblk((long)r * ssn), 256, 0, st>>>(N, Dk, l, bz.p, gsrc, Gx[l].p + ofs * ssn);
            if (l >= 2 && l1_lmax1_m) l1_lmax1_mask(r, 2 * l + 1, ssn, Gx[l].p + ofs * ssn);
            gemm<T>(cb, false, false, r, o.C, ssn, (T)1, Gx[l].p + ofs * ssn, ssn, par(iC1[l]), o.C, (T)0, A[l].p + ofs * o.C, o.C);
        }
        if (D.l0mlp > 0) {
            const size_t gnlsz = (size_t)N * D.nlm * D.l0mlpc * o.nb;
            k_l0mlp_fwd<T><<<nblk(N, 128), 128, 0, st>>>(N, D.Fq, D.l0mlp, D.l0mlpc, bz.p, feat.p, tangent ? featd.p : nullptr,
                                                         par(iW01), par(ib01), par(iW02), Z0nl.p, H0nl.p, cnl.p, tangent ? 1 : 0);
            T* gnl_dst = Gnl.p + (tangent ? gnlsz : 0);
            if (tangent)
                k_edge_Gnl<T, 1><<<N, 128, 0, st>>>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bvec.p, dF.p, eps.p, bafr.p, cnl.p, gnl_dst);
            else
                k_edge_Gnl<T, 0><<<N, 128, 0, st>>>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bvec.p, nullptr, nullptr, nullptr, cnl.p, gnl_dst);
            Dims Dnl = D; Dnl.Fc = D.l0mlpc;
            const int snl = S * D.l0mlpc * o.nb;
            for (int l = 0; l <= o.L; ++l) {
                const int r = R(l, N);
                const size_t ofs = tangent ? (size_t)r : 0;
                k_build_gx<T><<<nblk((long)r * snl), 256, 0, st>>>(N, Dnl, l, bz.p, gnl_dst, Gnlx[l].p + ofs * snl);
                gemm<T>(cb, false, false, r, o.C, snl, (T)1, Gnlx[l].p + ofs * snl, snl, par(iC1nl[l]), o.C, (T)1, A[l].p + ofs * o.C, o.C);
            }
        }
        if (D.l0vec > 0) {
            const int nlm_v = l0v_nlm(o.L), lv_max = std::min(o.L, 2);
            const long vrows = (long)N * nlm_v;
            T* gvc = tangent ? Gvdc.p : Gvc.p;
            if (D.l0sweepb) {
                k_l0sb_fwd<T><<<nblk(N, 128), 128, 0, st>>>(N, D, (T)o.r0b, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, cnl.p, par(iWsb),
                                                            tangent ? 1 : 0, tangent ? dF.p : nullptr, tangent ? eps.p : nullptr,
                                                            tangent ? bafr.p : nullptr, pdir.p, tangent ? pdird.p : nullptr);
                if (tangent)
                    k_edge_Gv<T, 1><<<N, 128, 0, st>>>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bvec.p, dF.p, eps.p, bafr.p, pdir.p, pdird.p, gvc);
                else
                    k_edge_Gv<T, 0><<<N, 128, 0, st>>>(N, D, (T)o.rc1, (T)o.warp, brow.p, bsnd.p, bvec.p, nullptr, nullptr, nullptr, pdir.p, nullptr, gvc);
            } else {
                const T* gvsrc = tangent ? Gvd_l0.p : bGv.p;
                k_l0v_compress<T><<<nblk(vrows * D.l0vec * 3 * o.nb), 256, 0, st>>>(vrows, D.Fpv, D.l0vec, o.nb, par(iWl0v), gvsrc, gvc);
            }
            T* p0 = nullptr; T* p1 = nullptr; T* p2 = nullptr;
            for (int l = 0; l <= lv_max; ++l) {
                const int r = R(l, N), sv = S * l0v_fv(o.L, D.l0vec, l) * o.nb;
                const size_t ofs = tangent ? (size_t)r : 0;
                T* dst = Gvx[l].p + ofs * sv;
                CK(cudaMemsetAsync(dst, 0, (size_t)r * sv * sizeof(T), st));
                if (l == 0) p0 = dst; else if (l == 1) p1 = dst; else p2 = dst;
            }
            k_l0v_cg_fwd<T><<<nblk((long)N * D.l0vec * o.nb), 256, 0, st>>>(N, D, bz.p, gvc, p0, p1, p2);
            for (int l = 0; l <= lv_max; ++l) {
                const int r = R(l, N), sv = S * l0v_fv(o.L, D.l0vec, l) * o.nb;
                const size_t ofs = tangent ? (size_t)r : 0;
                gemm<T>(cb, false, false, r, o.C, sv, (T)1, Gvx[l].p + ofs * sv, sv, par(iC1v[l]), o.C, (T)1, A[l].p + ofs * o.C, o.C);
            }
        }
        if (l1_lmax1_m) {
            for (int l = 2; l <= o.L; ++l) {
                const int r = R(l, N);
                const size_t ofs = tangent ? (size_t)r : 0;
                l1_lmax1_mask(r, 2 * l + 1, o.C, A[l].p + ofs * o.C);
            }
        }
    }
    // atom-centered equivariant moment-refinement P-block: Ah -> Ap (forward / tangent) and Apb -> Ahb (reverse / dual)
    void pblock_fwd(bool tangent) {
        if (!o.pblock) return;
        const int nout[3] = {3, 2, 3};
        for (int l = 0; l <= 2; ++l) {
            const int r = R(l, N);
            const size_t ofs = tangent ? (size_t)r : 0;
            gemm<T>(cb, false, true, r, 2 * o.pR, o.C, (T)1, Ah[l].p + ofs * o.C, o.C, par(iWpi[l]), o.C, (T)0,
                    PU[l].p + ofs * 2 * o.pR, 2 * o.pR);
        }
        k_pblock_bilin_fwd<T><<<nblk((long)N * o.pR), 256, 0, st>>>(N, o.pR, lp(PU), lp(PB), tangent ? 1 : 0);
        for (int l = 0; l <= 2; ++l) {
            const int r = R(l, N), nb_l = nout[l] * o.pR;
            const size_t ofs = tangent ? (size_t)r : 0;
            CK(cudaMemcpyAsync(Ap[l].p + ofs * o.C, Ah[l].p + ofs * o.C, (size_t)r * o.C * sizeof(T), cudaMemcpyDeviceToDevice, st));
            gemm<T>(cb, false, true, r, o.C, o.C, (T)1, Ah[l].p + ofs * o.C, o.C, par(iWlin[l]), o.C, (T)1, Ap[l].p + ofs * o.C, o.C);
            gemm<T>(cb, false, true, r, o.C, nb_l, (T)1, PB[l].p + ofs * nb_l, nb_l, par(iWpo[l]), nb_l, (T)1, Ap[l].p + ofs * o.C, o.C);
        }
        if (o.L == 3) {
            const int r = R(3, N);
            const size_t ofs = tangent ? (size_t)r : 0;
            CK(cudaMemcpyAsync(Ap[3].p + ofs * o.C, Ah[3].p + ofs * o.C, (size_t)r * o.C * sizeof(T), cudaMemcpyDeviceToDevice, st));
        }
    }
    void pblock_bwd(bool dual) {
        if (!o.pblock) return;
        const int nout[3] = {3, 2, 3};
        for (int l = 0; l <= 2; ++l) {
            const int r = (dual ? 2 : 1) * R(l, N), nb_l = nout[l] * o.pR;
            CK(cudaMemcpyAsync(Ahb[l].p, Apb[l].p, (size_t)r * o.C * sizeof(T), cudaMemcpyDeviceToDevice, st));
            gemm<T>(cb, false, false, r, o.C, o.C, (T)1, Apb[l].p, o.C, par(iWlin[l]), o.C, (T)1, Ahb[l].p, o.C);
            if (dual) gemm<T>(cb, true, false, o.C, o.C, r, (T)1, Apb[l].p, o.C, Ah[l].p, o.C, (T)1, grd(iWlin[l]), o.C);
            gemm<T>(cb, false, false, r, nb_l, o.C, (T)1, Apb[l].p, o.C, par(iWpo[l]), nb_l, (T)0, PBb[l].p, nb_l);
            if (dual) gemm<T>(cb, true, false, o.C, nb_l, r, (T)1, Apb[l].p, o.C, PB[l].p, nb_l, (T)1, grd(iWpo[l]), nb_l);
        }
        k_pblock_bilin_bwd<T><<<nblk((long)N * o.pR), 256, 0, st>>>(N, o.pR, lp(PU), lp(PBb), lp(PUb), dual ? 1 : 0);
        for (int l = 0; l <= 2; ++l) {
            const int r = (dual ? 2 : 1) * R(l, N);
            gemm<T>(cb, false, false, r, o.C, 2 * o.pR, (T)1, PUb[l].p, 2 * o.pR, par(iWpi[l]), o.C, (T)1, Ahb[l].p, o.C);
            if (dual) gemm<T>(cb, true, false, 2 * o.pR, o.C, r, (T)1, PUb[l].p, 2 * o.pR, Ah[l].p, o.C, (T)1, grd(iWpi[l]), o.C);
        }
        if (o.L == 3) {
            const int r = (dual ? 2 : 1) * R(3, N);
            CK(cudaMemcpyAsync(Ahb[3].p, Apb[3].p, (size_t)r * o.C * sizeof(T), cudaMemcpyDeviceToDevice, st));
        }
    }
    // from A to h (both halves if tangent: the elementwise kernels recompute the primal rows, the GEMMs run the tangent rows)
    void l1_rest(bool tangent, int upto = 99) {
        k_softnorm_fwd<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D, o.softnorm, c0(), Ksn(), lp(A), lp(Ah), qf.p, tangent ? 1 : 0);
        if (upto <= 0) return;
        pblock_fwd(tangent);
        Buf<T>* Aeff = o.pblock ? Ap : Ah;
        for (int l = 1; l <= o.L; ++l) {
            const int r = R(l, N);
            const size_t ofs = tangent ? (size_t)r : 0;
            gemm<T>(cb, false, true, r, P.np[l], o.C, (T)1, Aeff[l].p + ofs * o.C, o.C, par(iWp[l]), o.C, (T)0, PQ[l].p + ofs * P.np[l], P.np[l]);
            if (q16D) {  // --q16: PQ = Gx r16(C1 Wp^T)
                const int ssn = S * D.Fc * nbe();
                gemm<T>(cb, false, false, r, P.np[l], ssn, (T)1, Gx[l].p + ofs * ssn, ssn, q16Dp[l].p, P.np[l], (T)1, PQ[l].p + ofs * P.np[l], P.np[l]);
            }
        }
        k_feat_fwd<T><<<nblk((long)N * D.Din * (tangent ? 2 : 1)), 256, 0, st>>>(N, D, P, lp(Aeff), lp(PQ), X.p, tangent ? 1 : 0);
        if (upto <= 1) return;
        k_norm<T><<<nblk((long)N * D.Din * (tangent ? 2 : 1)), 256, 0, st>>>(N, tangent ? 2L * N : (long)N, D.Din, X.p, mu.p, istd.p, Xn.p, 0);
        const size_t ofs = tangent ? (size_t)N : 0;
        gemm<T>(cb, false, true, N, o.H, D.Din, (T)1, Xn.p + ofs * D.Din, D.Din, par(iW1), D.Din, (T)0, Z1.p + ofs * o.H, o.H);
        k_bias_silu<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, bz.p, par(ial), Z1.p, Hh.p, tangent ? 1 : 0);
        k_head_fwd<T><<<nblk(N), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), Hh.p, Eml.p, tangent ? 1 : 0, 0);
    }
    // layer 2: xm, then the variant's features f2 (mvec), then the shared head (W3, alpha2, u2)
    // HubNet: zero non-hub rows (rows of K columns, `per` rows an atom)
    void hub_mask(long rows, int per, int K, T* Y) {
        if (hubsend) k_hub_mask<T><<<nblk(rows * K), 256, 0, st>>>(rows, N, per, K, bz.p, hubsend, Y);
    }
    void l1_lmax1_mask(long rows, int per, int K, T* Y) {
        if (l1_lmax1_m) k_hub_mask<T><<<nblk(rows * K), 256, 0, st>>>(rows, N, per, K, bz.p, l1_lmax1_keep, Y);
    }
    // Wave 11 (--l1-eqgate 1): nonlinear Hh-gated & CG-coupled equivariant messages (vs, vr, qs, qr)
    void eqgate_fwd(bool tangent) {
        if (!o.l1_eqgate) return;
        Buf<T>* Aeff = o.pblock ? Ap : Ah;
        const size_t ofs = tangent ? (size_t)N : 0;
        const int r1 = R(1, N), Ng = eqg_ng();
        const size_t o1 = tangent ? (size_t)r1 : 0;
        gemm<T>(cb, false, true, r1, 4, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWev), o.C, (T)0, eqev.p + o1 * 4, 4);
        if (o.L >= 2) {
            const int r2 = R(2, N);
            const size_t o2 = tangent ? (size_t)r2 : 0;
            gemm<T>(cb, false, true, r2, 2, o.C, (T)1, Aeff[2].p + o2 * o.C, o.C, par(iWeq), o.C, (T)0, eqeq.p + o2 * 2, 2);
        }
        gemm<T>(cb, false, true, N, Ng, o.H, (T)1, Hh.p + ofs * o.H, o.H, par(iWeqg), o.H, (T)0, eqg.p + ofs * Ng, Ng);
        if (!tangent) k_add_bias<T><<<nblk((long)N * Ng), 256, 0, st>>>(N, Ng, bz.p, par(ibeqg), eqg.p);
        const bool uvr = l2_use_vr(), uqr = l2_use_qr();
        const int Crv = uvr ? l2_crv() : 0;
        const int Cq_ = (o.var == 7) ? o.Cq : 0;
        const int Crq = (o.var == 7 && uqr) ? l2_crq() : 0;
        k_eqgate_fwd<T><<<nblk(N), 256, 0, st>>>(
            N, o.L, o.Cv, Crv, Cq_, Crq, Ng,
            eqev.p, o.L >= 2 ? eqeq.p : nullptr, eqg.p,
            o.Cv > 0 ? vs.p : nullptr, Crv > 0 ? vr.p : nullptr,
            Cq_ > 0 ? qs.p : nullptr, Crq > 0 ? qr.p : nullptr,
            tangent ? 1 : 0);
    }
    void eqgate_bwd(bool dual, size_t csm) {
        if (!o.l1_eqgate) return;
        const int n2 = dual ? 2 * N : N;
        const int Ng = eqg_ng();
        const bool uvr = l2_use_vr(), uqr = l2_use_qr();
        const int Crv = uvr ? l2_crv() : 0;
        const int Cq_ = (o.var == 7) ? o.Cq : 0;
        const int Crq = (o.var == 7 && uqr) ? l2_crq() : 0;
        k_eqgate_bwd<T><<<nblk(N), 256, 0, st>>>(
            N, o.L, o.Cv, Crv, Cq_, Crq, Ng,
            eqev.p, o.L >= 2 ? eqeq.p : nullptr, eqg.p,
            o.Cv > 0 ? vsb.p : nullptr, Crv > 0 ? vrb.p : nullptr,
            Cq_ > 0 ? qsb.p : nullptr, Crq > 0 ? qrb.p : nullptr,
            eqevb.p, o.L >= 2 ? eqeqb.p : nullptr, eqgb.p,
            dual ? 1 : 0);
        if (dual) {
            const int rpb = 32;
            gemm<T>(cb, true, false, Ng, o.H, n2, (T)1, eqgb.p, Ng, Hh.p, o.H, (T)1, grd(iWeqg), o.H);
            k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, Ng, S, bz.p, eqgb.p, nullptr, nullptr, nullptr, (T)1, grd(ibeqg), rpb);
        }
        gemm<T>(cb, false, false, n2, o.H, Ng, (T)1, eqgb.p, Ng, par(iWeqg), o.H, (T)1, Hb.p, o.H);
    }
    void l2_fwd(bool tangent) {
        if (o.var == 0) return;
        const size_t ofs = tangent ? (size_t)N : 0;
        const int ne = D2.nb * o.Cm, W = o.H + D.D2f;
        gemm<T>(cb, false, true, N, o.Cm, o.H, (T)1, Hh.p + ofs * o.H, o.H, par(iWx), o.H, (T)0, xm.p + ofs * o.Cm, o.Cm);
        if (!tangent) k_add_bias<T><<<nblk((long)N * o.Cm), 256, 0, st>>>(N, o.Cm, bz.p, par(ibx), xm.p);
        hub_mask(N, 1, o.Cm, xm.p + ofs * o.Cm);
        if (o.var == 1) {
            k_g2_fwd<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, brow.p, bsnd.p, bvec.p, xm.p, tangent ? 1 : 0, dF.p,
                                                            eps.p, bafr.p, G2.p + ofs * ne);
            k_m_fwd<T><<<nblk((long)N * o.Cm), 256, 0, st>>>(N, D, par(iW2), G2.p + ofs * ne, mvec.p + ofs * o.Cm);
        } else if (o.var == 3) {
            k_g2_fwd<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D2, (T)o.rc2, (T)o.warp, brow.p, bsnd.p, bvec.p, xm.p, tangent ? 1 : 0, dF.p,
                                                            eps.p, bafr.p, G2.p + ofs * ne);
            k_m_fwd<T><<<nblk((long)N * o.Cm), 256, 0, st>>>(N, D2, par(iW2), G2.p + ofs * ne, mvec.p + ofs * D.D2f, D.D2f);
            Buf<T>* Aeff = o.pblock ? Ap : Ah;
            const int r1 = R(1, N), Crv = l2_crv();
            const size_t o1 = tangent ? (size_t)r1 : 0;
            gemm<T>(cb, false, true, r1, o.Cv, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWvs), o.C, (T)0, vs.p + o1 * o.Cv, o.Cv);
            gemm<T>(cb, false, true, r1, Crv, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWvr), o.C, (T)0, vr.p + o1 * Crv, Crv);
            if (q16D) {  // --q16: v = Gx r16(C1_1 Wv^T)
                const int ssn = S * D.Fc * nbe();
                gemm<T>(cb, false, false, r1, o.Cv, ssn, (T)1, Gx[1].p + o1 * ssn, ssn, q16Dvs.p, o.Cv, (T)1, vs.p + o1 * o.Cv, o.Cv);
                gemm<T>(cb, false, false, r1, Crv, ssn, (T)1, Gx[1].p + o1 * ssn, ssn, q16Dvr.p, Crv, (T)1, vr.p + o1 * Crv, Crv);
            }
            eqgate_fwd(tangent);
            hub_mask(r1, 3, o.Cv, vs.p + o1 * o.Cv);
            k_gv_fwd<T><<<nblk((long)N * D2.nb * o.Cv), 256, 0, st>>>(N, D2, (T)o.rc2, (T)o.warp, brow.p, bsnd.p, bvec.p, xm.p, vs.p,
                                                                      tangent ? 1 : 0, dF.p, eps.p, bafr.p, Gvd.p, Gvt.p, Gvl.p, Gvg.p);
            const size_t ov = ofs * D2.nb * o.Cv;
            k_gv_contract_fwd<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D2, par(iWvd), par(iWvt), par(iWvl), par(iWvg),
                                                                       Gvd.p + ov, Gvt.p + 3 * ov, Gvl.p + 3 * ov, Gvg.p + 3 * ov,
                                                                       mvec.p + ofs * D.D2f, vd1.p + ofs * 3 * o.Cv, vd2.p + ofs * 3 * o.Cv);
            k_b2v_inv_fwd<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D, vr.p, vd1.p, vd2.p, mvec.p, tangent ? 1 : 0);
            if (o.l2_rv > 0)
                k_b2v_rv_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, vr.p, vd1.p, vd2.p, mvec.p, tangent ? 1 : 0);
            if (o.b2v_bilin)
                k_b2v_bilin_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, xm.p, vr.p, vd1.p, vd2.p, mvec.p, tangent ? 1 : 0);
        } else if (o.var == 4) {
            Buf<T>* Aeff = o.pblock ? Ap : Ah;
            const int r1 = R(1, N), r2q = 5 * N;
            const size_t o1 = tangent ? (size_t)r1 : 0, o2q = tangent ? (size_t)r2q : 0;
            const int M2 = o.Cm + 3 * o.Cv, B2 = 4 * o.nb2, Ns = o.nb2 * (o.Cm + o.Cv), Nc = o.nb2 * o.Cv;
            gemm<T>(cb, false, true, r1, o.Cv, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWvs), o.C, (T)0, vs.p + o1 * o.Cv, o.Cv);
            gemm<T>(cb, false, true, r1, o.Cv, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWvr), o.C, (T)0, vr.p + o1 * o.Cv, o.Cv);
            k_b2vt_pack_m<T><<<nblk((long)N * M2), 256, 0, st>>>(N, o.Cm, o.Cv, xm.p + ofs * o.Cm, vs.p + o1 * o.Cv, msend.p + ofs * M2);
            k_b2vt_gather<T><<<nblk((long)N * M2), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, brow.p, bsnd.p, bvec.p, msend.p,
                                                                 tangent ? 1 : 0, dF.p, eps.p, bafr.p, Mvt.p);
            k_b2vt_decomp_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, Mvt.p + ofs * B2 * M2, mvec.p + ofs * D.D2f,
                                                          V1.p + o1 * Ns, Vc.p + o1 * Nc, Vq.p + o2q * Nc);
            gemm<T>(cb, false, true, r1, 2 * o.Cv, Ns, (T)1, V1.p + o1 * Ns, Ns, par(iWv1), Ns, (T)0, PQ1.p + o1 * 2 * o.Cv, 2 * o.Cv);
            gemm<T>(cb, false, true, r1, 2 * o.Cv, Nc, (T)1, Vc.p + o1 * Nc, Nc, par(iWvc), Nc, (T)0, PQc.p + o1 * 2 * o.Cv, 2 * o.Cv);
            gemm<T>(cb, false, true, r2q, 2 * o.Cv, Nc, (T)1, Vq.p + o2q * Nc, Nc, par(iWvq), Nc, (T)0, PQq.p + o2q * 2 * o.Cv, 2 * o.Cv);
            k_b2vt_inv_fwd<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D, vr.p, PQ1.p, PQc.p, PQq.p, mvec.p, tangent ? 1 : 0);
        } else if (o.var == 5) {
            if (o.Cv > 0) {
                Buf<T>* Aeff = o.pblock ? Ap : Ah;
                const int r1 = R(1, N);
                const size_t o1 = tangent ? (size_t)r1 : 0;
                gemm<T>(cb, false, true, r1, o.Cv, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWvs), o.C, (T)0, vs.p + o1 * o.Cv, o.Cv);
            }
            k_b2p_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, scale, brow.p, bsnd.p, bvec.p, xm.p,
                                                  o.Cv > 0 ? vs.p : nullptr, par(iWss), o.Cv > 0 ? par(iWsd) : nullptr,
                                                  o.Cv > 0 ? par(iWdd1) : nullptr, o.Cv > 0 ? par(iWdd2) : nullptr,
                                                  tangent ? 1 : 0, dF.p, eps.p, bafr.p, Eml.p);
            return;
        } else if (o.var == 6) {
            if (o.Cv > 0) {
                Buf<T>* Aeff = o.pblock ? Ap : Ah;
                const int r1 = R(1, N);
                const size_t o1 = tangent ? (size_t)r1 : 0;
                gemm<T>(cb, false, true, r1, o.Cv, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWvs), o.C, (T)0, vs.p + o1 * o.Cv, o.Cv);
            }
            k_b2q_fwd<T><<<nblk((long)N * o.Cm), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, scale, bz.p, brow.p, bsnd.p, bvec.p, xm.p,
                                                               o.Cv > 0 ? vs.p : nullptr, par(iW0), par(iWsa), par(iWss),
                                                               o.Cv > 0 ? par(iWsd) : nullptr, o.Cv > 0 ? par(iWdd1) : nullptr,
                                                               o.Cv > 0 ? par(iWdd2) : nullptr, par(iUp), par(iVp),
                                                               tangent ? 1 : 0, dF.p, eps.p, bafr.p, Eml.p);
            return;
        } else if (o.var == 7) {
            Buf<T>* Aeff = o.pblock ? Ap : Ah;
            const int Crv = l2_crv(), Crq = l2_crq();
            const bool uvr = l2_use_vr(), uqr = l2_use_qr();
            if (o.Cv > 0) {
                const int r1 = R(1, N);
                const size_t o1 = tangent ? (size_t)r1 : 0;
                gemm<T>(cb, false, true, r1, o.Cv, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWvs), o.C, (T)0, vs.p + o1 * o.Cv, o.Cv);
                if (uvr)
                    gemm<T>(cb, false, true, r1, Crv, o.C, (T)1, Aeff[1].p + o1 * o.C, o.C, par(iWvr), o.C, (T)0, vr.p + o1 * Crv, Crv);
            }
            if (o.Cq > 0 || uqr) {
                const int r2 = R(2, N);
                const size_t o2 = tangent ? (size_t)r2 : 0;
                if (o.L >= 2) {
                    if (o.Cq > 0)
                        gemm<T>(cb, false, true, r2, o.Cq, o.C, (T)1, Aeff[2].p + o2 * o.C, o.C, par(iWqs), o.C, (T)0, qs.p + o2 * o.Cq, o.Cq);
                    if (uqr)
                        gemm<T>(cb, false, true, r2, Crq, o.C, (T)1, Aeff[2].p + o2 * o.C, o.C, par(iWqr), o.C, (T)0, qr.p + o2 * Crq, Crq);
                } else {
                    if (o.Cq > 0) CK(cudaMemsetAsync(qs.p + o2 * o.Cq, 0, (size_t)r2 * o.Cq * sizeof(T), st));
                    if (uqr) CK(cudaMemsetAsync(qr.p + o2 * Crq, 0, (size_t)r2 * Crq * sizeof(T), st));
                }
            }
            eqgate_fwd(tangent);
            if (o.qk_dim > 0) {
                const int QK = o.Cm * o.qk_dim;
                gemm<T>(cb, false, true, N, QK, o.H, (T)1, Hh.p + ofs * o.H, o.H, par(iWq), o.H, (T)0, rQ.p + ofs * QK, QK);
                gemm<T>(cb, false, true, N, QK, o.H, (T)1, Hh.p + ofs * o.H, o.H, par(iWk), o.H, (T)0, rK.p + ofs * QK, QK);
                if (!tangent) {
                    k_add_bias<T><<<nblk((long)N * QK), 256, 0, st>>>(N, QK, bz.p, par(ibq), rQ.p);
                    k_add_bias<T><<<nblk((long)N * QK), 256, 0, st>>>(N, QK, bz.p, par(ibk), rK.p);
                }
            }
            const int Ct = b2r_ct_v(), Cdq = b2r_cdq_v();
            if (o.b2r_iter == 1) {
                k_b2r_field_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, (T)o.rc2, (T)o.warp, bz.p, brow.p, bsnd.p, bvec.p, xm.p,
                                                            o.Cv > 0 ? vs.p : nullptr, o.Cq > 0 ? qs.p : nullptr,
                                                            par(iWss), o.Cv > 0 ? par(iWsd) : nullptr,
                                                            o.Cv > 0 ? par(iWdd1) : nullptr, o.Cv > 0 ? par(iWdd2) : nullptr,
                                                            Ct > 0 ? par(iWsq) : nullptr, o.Cq > 0 ? par(iWqq1) : nullptr,
                                                            o.Cq > 0 ? par(iWqq2) : nullptr,
                                                            Cdq > 0 ? par(iWdq1) : nullptr, Cdq > 0 ? par(iWdq2) : nullptr,
                                                            o.qk_dim > 0 ? rQ.p : nullptr, o.qk_dim > 0 ? rK.p : nullptr,
                                                            tangent ? 1 : 0, dF.p, eps.p, bafr.p, rphi.p,
                                                            o.Cv > 0 ? rE.p : nullptr, Ct > 0 ? rT.p : nullptr);
            } else {
                const int Cmr = b2r_cm_rel_v(), Cvr = b2r_cv_rel_v();
                const Dims Dr = b2r_rel_dims();
                k_b2r_field_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, (T)o.rc2, (T)o.warp, bz.p, brow.p, bsnd.p, bvec.p, xm.p,
                                                            o.Cv > 0 ? vs.p : nullptr, o.Cq > 0 ? qs.p : nullptr,
                                                            par(iWss), o.Cv > 0 ? par(iWsd) : nullptr,
                                                            o.Cv > 0 ? par(iWdd1) : nullptr, o.Cv > 0 ? par(iWdd2) : nullptr,
                                                            Ct > 0 ? par(iWsq) : nullptr, o.Cq > 0 ? par(iWqq1) : nullptr,
                                                            o.Cq > 0 ? par(iWqq2) : nullptr,
                                                            Cdq > 0 ? par(iWdq1) : nullptr, Cdq > 0 ? par(iWdq2) : nullptr,
                                                            nullptr, nullptr, tangent ? 1 : 0, dF.p, eps.p, bafr.p,
                                                            rphi0.p, o.Cv > 0 ? rE0.p : nullptr, Ct > 0 ? rT.p : nullptr);
                k_b2r_relay_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, bz.p, rphi0.p, o.Cv > 0 ? rE0.p : nullptr,
                                                            par(iWrels), iWrelv >= 0 ? par(iWrelv) : nullptr,
                                                            xm1.p, Cvr > 0 ? vs1.p : nullptr, tangent ? 1 : 0);
                k_b2r_field_fwd<T><<<nblk(N), 256, 0, st>>>(N, Dr, (T)o.rc2, (T)o.warp, bz.p, brow.p, bsnd.p, bvec.p, xm1.p,
                                                            Cvr > 0 ? vs1.p : nullptr, nullptr,
                                                            par(iWss), Cvr > 0 ? par(iWsd) : nullptr,
                                                            Cvr > 0 ? par(iWdd1) : nullptr, Cvr > 0 ? par(iWdd2) : nullptr,
                                                            nullptr, nullptr, nullptr, nullptr, nullptr,
                                                            nullptr, nullptr, tangent ? 1 : 0, dF.p, eps.p, bafr.p,
                                                            rphi.p, Cvr > 0 ? rE.p : nullptr, nullptr);
                k_b2r_add_masked<T><<<nblk(N), 256, 0, st>>>(N, o.Cm, Cmr, o.Cv, Cvr, tangent ? N : 0,
                                                             rphi0.p, rphi.p, o.Cv > 0 ? rE0.p : nullptr, o.Cv > 0 ? rE.p : nullptr);
            }
            if (o.H2 == 0) {
                const int Npol = b2r_npol(o.Cm, o.Cv, o.Cq, o.b2r_x, o.b2r_dq, o.l2_rv, o.l2_rq, o.b2r_efg, o.b2r_t3);
                gemm<T>(cb, false, true, N, Npol, o.H, (T)1, Hh.p + ofs * o.H, o.H, par(iWpol), o.H, (T)0, pol.p + ofs * Npol, Npol);
                if (!tangent) k_add_bias<T><<<nblk((long)N * Npol), 256, 0, st>>>(N, Npol, bz.p, par(ibpol), pol.p);
                k_b2r_quad_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, scale, xm.p, o.Cv > 0 ? vs.p : nullptr, o.Cq > 0 ? qs.p : nullptr,
                                                           uvr ? vr.p : nullptr, uqr ? qr.p : nullptr,
                                                           rphi.p, o.Cv > 0 ? rE.p : nullptr, Ct > 0 ? rT.p : nullptr,
                                                           pol.p, Eml.p, tangent ? 1 : 0);
                return;
            }
            k_b2r_inv_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, xm.p,
                                                      uvr ? vr.p : (o.Cv > 0 ? vs.p : nullptr),
                                                      uqr ? qr.p : (o.Cq > 0 ? qs.p : nullptr),
                                                      rphi.p, o.Cv > 0 ? rE.p : nullptr, Ct > 0 ? rT.p : nullptr,
                                                      mvec.p, tangent ? 1 : 0);
        } else {
            const int nbs = D.nlm * o.nb, K2e = o.K2e;
            k_edge_basis<T><<<nblk(E, 32 * kEbW<T>), 32 * kEbW<T>, 0, st>>>(E, D, (T)o.rc, (T)o.warp, brcv.p, bsnd.p, bvec.p, tangent ? 1 : 0, dF.p, eps.p,
                                                          bafr.p, tangent ? Bd.p : Bb.p);
            const size_t sm = (size_t)kG2eChunk * (2 * nbs + 2 * o.Cm) * sizeof(T);
            k_g2e_fwd<T><<<N, 256, sm, st>>>(N, D, brow.p, bsnd.p, Bb.p, Bd.p, xm.p, tangent ? 1 : 0, lp(G2e));
            for (int l = 0; l <= o.L; ++l) {
                const int r = R(l, N);
                const size_t ol = tangent ? (size_t)r : 0;
                gemm<T>(cb, false, false, r, o.C2, ne, (T)1, G2e[l].p + ol * ne, ne, par(iC2[l]), o.C2, (T)0, A2[l].p + ol * o.C2, o.C2);
                if (l >= 1) {
                    Buf<T>* Aeff = o.pblock ? Ap : Ah;
                    gemm<T>(cb, false, true, r, K2e, o.C2, (T)1, A2[l].p + ol * o.C2, o.C2, par(iU2[l]), o.C2, (T)0,
                            PQ2[l].p + ol * 2 * K2e, 2 * K2e);
                    gemm<T>(cb, false, true, r, K2e, o.C, (T)1, Aeff[l].p + ol * o.C, o.C, par(iV2[l]), o.C, (T)0,
                            PQ2[l].p + ol * 2 * K2e + K2e, 2 * K2e);
                }
            }
            k_f2_fwd<T><<<nblk((long)N * D.D2f * (tangent ? 2 : 1)), 256, 0, st>>>(N, D, lp(A2), lp(PQ2), mvec.p, tangent ? 1 : 0);
        }
        k_concat2<T><<<nblk((long)N * W), 256, 0, st>>>(N, o.H, D.D2f, Hh.p + ofs * o.H, mvec.p + ofs * D.D2f, istd2.p, In2.p + ofs * W);
        gemm<T>(cb, false, true, N, o.H2, W, (T)1, In2.p + ofs * W, W, par(iW3), W, (T)0, Z2.p + ofs * o.H2, o.H2);
        k_bias_silu<T><<<nblk((long)N * o.H2), 256, 0, st>>>(N, o.H2, bz.p, par(ial2), Z2.p, H2h.p, tangent ? 1 : 0);
        k_head_fwd<T><<<nblk(N), 256, 0, st>>>(N, o.H2, scale, bz.p, par(iu2), H2h.p, Eml.p, tangent ? 1 : 0, 1);
        if (o.l2_skip)
            k_head_fwd<T><<<nblk(N), 256, 0, st>>>(N, D.D2f, scale, bz.p, par(iu2lin), mvec.p, Eml.p, tangent ? 1 : 0, 1);
    }
    void b2r_field_bwd_exec(bool dual) {
        const int Ct = b2r_ct_v(), Cdq = b2r_cdq_v();
        const int rows = dual ? 2 * N : N;
        size_t sm_b2r = 0, sm_rel = 0;
        if (dual) {
            int ns_ = 0, nv_ = 0, nq_ = 0, ndq_ = 0;
            sm_b2r = b2r_bwd_smem_cfg<T>(D, ns_, nv_, nq_, ndq_);
        }
        if (o.b2r_iter == 2) {
            const int Cmr = b2r_cm_rel_v(), Cvr = b2r_cv_rel_v();
            const Dims Dr = b2r_rel_dims();
            if (dual) {
                int ns_ = 0, nv_ = 0, nq_ = 0, ndq_ = 0;
                sm_rel = b2r_bwd_smem_cfg<T>(Dr, ns_, nv_, nq_, ndq_);
            }
            k_b2r_mask_copy<T><<<nblk(rows), 256, 0, st>>>(rows, o.Cm, Cmr, o.Cv, Cvr,
                                                            rphib.p, rphib_rel.p,
                                                            o.Cv > 0 ? rEb.p : nullptr, Cvr > 0 ? rEb_rel.p : nullptr);
            if (!dual) {
                k_b2r_edge_force<T><<<nblk(E, 128), 128, 0, st>>>(E, Dr, (T)o.rc2, (T)o.warp, bz.p, brcv.p, bsnd.p, bvec.p, xm1.p,
                                                                  Cvr > 0 ? vs1.p : nullptr, nullptr,
                                                                  rphib_rel.p, Cvr > 0 ? rEb_rel.p : nullptr, nullptr,
                                                                  par(iWss), Cvr > 0 ? par(iWsd) : nullptr,
                                                                  Cvr > 0 ? par(iWdd1) : nullptr, Cvr > 0 ? par(iWdd2) : nullptr,
                                                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, g_e.p);
            }
            xm1b.zero((size_t)rows * o.Cm, st);
            if (Cvr > 0) vs1b.zero((size_t)rows * 3 * o.Cv, st);
            k_b2r_field_bwd<T><<<nblk(N), 256, sm_rel, st>>>(N, Dr, (T)o.rc2, (T)o.warp, bz.p, brow.p, bsnd.p, bvec.p, xm1.p,
                                                             Cvr > 0 ? vs1.p : nullptr, nullptr,
                                                             rphib_rel.p, Cvr > 0 ? rEb_rel.p : nullptr, nullptr,
                                                             par(iWss), Cvr > 0 ? par(iWsd) : nullptr,
                                                             Cvr > 0 ? par(iWdd1) : nullptr, Cvr > 0 ? par(iWdd2) : nullptr,
                                                             nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                             dual ? 1 : 0, dual ? dF.p : nullptr, dual ? eps.p : nullptr, dual ? bafr.p : nullptr,
                                                             xm1b.p, Cvr > 0 ? vs1b.p : nullptr, nullptr, nullptr, nullptr,
                                                             dual ? grd(iWss) : nullptr, (dual && Cvr > 0) ? grd(iWsd) : nullptr,
                                                             (dual && Cvr > 0) ? grd(iWdd1) : nullptr, (dual && Cvr > 0) ? grd(iWdd2) : nullptr,
                                                             nullptr, nullptr, nullptr, nullptr, nullptr);
            k_b2r_relay_bwd<T><<<nblk(N), 256, 0, st>>>(N, D, bz.p, rphi0.p, o.Cv > 0 ? rE0.p : nullptr,
                                                        par(iWrels), iWrelv >= 0 ? par(iWrelv) : nullptr,
                                                        xm1b.p, Cvr > 0 ? vs1b.p : nullptr,
                                                        rphib.p, o.Cv > 0 ? rEb.p : nullptr,
                                                        dual ? grd(iWrels) : nullptr, (dual && iWrelv >= 0) ? grd(iWrelv) : nullptr, dual ? 1 : 0);
        }
        if (!dual) {
            k_b2r_edge_force<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc2, (T)o.warp, bz.p, brcv.p, bsnd.p, bvec.p, xm.p,
                                                              o.Cv > 0 ? vs.p : nullptr, o.Cq > 0 ? qs.p : nullptr,
                                                              rphib.p, o.Cv > 0 ? rEb.p : nullptr, Ct > 0 ? rTb.p : nullptr,
                                                              par(iWss), o.Cv > 0 ? par(iWsd) : nullptr,
                                                              o.Cv > 0 ? par(iWdd1) : nullptr, o.Cv > 0 ? par(iWdd2) : nullptr,
                                                              Ct > 0 ? par(iWsq) : nullptr, o.Cq > 0 ? par(iWqq1) : nullptr,
                                                              o.Cq > 0 ? par(iWqq2) : nullptr,
                                                              Cdq > 0 ? par(iWdq1) : nullptr, Cdq > 0 ? par(iWdq2) : nullptr,
                                                              o.qk_dim > 0 ? rQ.p : nullptr, o.qk_dim > 0 ? rK.p : nullptr, g_e.p);
        }
        k_b2r_field_bwd<T><<<nblk(N), 256, sm_b2r, st>>>(N, D, (T)o.rc2, (T)o.warp, bz.p, brow.p, bsnd.p, bvec.p, xm.p,
                                                         o.Cv > 0 ? vs.p : nullptr, o.Cq > 0 ? qs.p : nullptr,
                                                         rphib.p, o.Cv > 0 ? rEb.p : nullptr, Ct > 0 ? rTb.p : nullptr,
                                                         par(iWss), o.Cv > 0 ? par(iWsd) : nullptr,
                                                         o.Cv > 0 ? par(iWdd1) : nullptr, o.Cv > 0 ? par(iWdd2) : nullptr,
                                                         Ct > 0 ? par(iWsq) : nullptr, o.Cq > 0 ? par(iWqq1) : nullptr,
                                                         o.Cq > 0 ? par(iWqq2) : nullptr,
                                                         Cdq > 0 ? par(iWdq1) : nullptr, Cdq > 0 ? par(iWdq2) : nullptr,
                                                         o.qk_dim > 0 ? rQ.p : nullptr, o.qk_dim > 0 ? rK.p : nullptr,
                                                         dual ? 1 : 0, dual ? dF.p : nullptr, dual ? eps.p : nullptr, dual ? bafr.p : nullptr,
                                                         xmb.p, o.Cv > 0 ? vsb.p : nullptr, o.Cq > 0 ? qsb.p : nullptr,
                                                         o.qk_dim > 0 ? rQb.p : nullptr, o.qk_dim > 0 ? rKb.p : nullptr,
                                                         dual ? grd(iWss) : nullptr, (dual && o.Cv > 0) ? grd(iWsd) : nullptr,
                                                         (dual && o.Cv > 0) ? grd(iWdd1) : nullptr, (dual && o.Cv > 0) ? grd(iWdd2) : nullptr,
                                                         (dual && Ct > 0) ? grd(iWsq) : nullptr, (dual && o.Cq > 0) ? grd(iWqq1) : nullptr,
                                                         (dual && o.Cq > 0) ? grd(iWqq2) : nullptr,
                                                         (dual && Cdq > 0) ? grd(iWdq1) : nullptr, (dual && Cdq > 0) ? grd(iWdq2) : nullptr);
    }
    // reverse of layer 2's head and layer 1's head into Hb (assign); leaves mb = df2. dual: both halves and the head's
    // parameter gradients (u2, alpha2, W3)
    void l2_head_bwd(bool dual) {
        const int W = o.H + D.D2f, rows = dual ? 2 * N : N, rpb = 32;  // species column sums: N / 32 blocks (256 rows a block left 90% of the SMs idle)
        const size_t csm = (size_t)S * std::max(o.H, std::max(o.H2, std::max(o.Cm, o.l2_skip ? D.D2f : 0))) * sizeof(T);
        k_head_bwd<T><<<nblk((long)N * o.H2), 256, 0, st>>>(N, o.H2, scale, bz.p, par(iu2), dual ? al.p : bsw.p, dual ? be.p : nullptr,
                                                             H2b.p, dual ? 1 : 0, 0);
        if (dual)
            k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, o.H2, S, bz.p, H2h.p, al.p, H2h.p + (size_t)N * o.H2, be.p, scale,
                                                                 grd(iu2), rpb);
        k_silu_bwd<T><<<nblk((long)N * o.H2), 256, 0, st>>>(N, o.H2, Z2.p, H2b.p, Z2b.p, dual ? 1 : 0);
        if (dual) {
            k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, o.H2, S, bz.p, Z2b.p, nullptr, nullptr, nullptr, (T)1, grd(ial2), rpb);
            gemm<T>(cb, true, false, o.H2, W, rows, (T)1, Z2b.p, o.H2, In2.p, W, (T)1, grd(iW3), W);
        }
        gemm<T>(cb, false, false, rows, W, o.H2, (T)1, Z2b.p, o.H2, par(iW3), W, (T)0, In2b.p, W);
        k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), dual ? al.p : bsw.p, dual ? be.p : nullptr, Hb.p,
                                                            dual ? 1 : 0, 0);
        k_split2<T><<<nblk((long)rows * W), 256, 0, st>>>(rows, o.H, D.D2f, In2b.p, istd2.p, Hb.p, mb.p);
        if (o.l2_skip) {
            k_head_bwd<T><<<nblk((long)N * D.D2f), 256, 0, st>>>(N, D.D2f, scale, bz.p, par(iu2lin), dual ? al.p : bsw.p, dual ? be.p : nullptr,
                                                                 mb.p, dual ? 1 : 0, 1);
            if (dual)
                k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, D.D2f, S, bz.p, mvec.p, al.p, mvec.p + (size_t)N * D.D2f, be.p, scale,
                                                                     grd(iu2lin), rpb);
        }
    }
    // B2-E reverse from mb = df2 to G2eb (rows: N or 2N); dual adds the parameter gradients of U2, V2, C2
    void l2e_bwd_to_G2eb(bool dual) {
        const int ne = o.nb * o.Cm, K2e = o.K2e;
        k_f2_bwd<T><<<nblk((long)N * D.D2f), 256, 0, st>>>(N, D, lp(PQ2), mb.p, lp(PQ2b), lp(A2b), dual ? 1 : 0);
        for (int l = 1; l <= o.L; ++l) {
            const int r = (dual ? 2 : 1) * R(l, N);
            Buf<T>* Aeff = o.pblock ? Ap : Ah;
            if (dual) {
                gemm<T>(cb, true, false, K2e, o.C2, r, (T)1, PQ2b[l].p, 2 * K2e, A2[l].p, o.C2, (T)1, grd(iU2[l]), o.C2);
                gemm<T>(cb, true, false, K2e, o.C, r, (T)1, PQ2b[l].p + K2e, 2 * K2e, Aeff[l].p, o.C, (T)1, grd(iV2[l]), o.C);
            }
            gemm<T>(cb, false, false, r, o.C2, K2e, (T)1, PQ2b[l].p, 2 * K2e, par(iU2[l]), o.C2, (T)0, A2b[l].p, o.C2);
        }
        for (int l = 0; l <= o.L; ++l) {
            const int r = (dual ? 2 : 1) * R(l, N);
            if (dual) gemm<T>(cb, true, false, ne, o.C2, r, (T)1, G2e[l].p, ne, A2b[l].p, o.C2, (T)1, grd(iC2[l]), o.C2);
            gemm<T>(cb, false, true, r, ne, o.C2, (T)1, A2b[l].p, o.C2, par(iC2[l]), o.C2, (T)0, G2eb[l].p, ne);
        }
    }
    // B2-E / B2-V's share of layer 1's Ahb/Apb (V2 or Wvs/Wvr projections), after layer 1's own Ahb/Apb GEMMs
    void l2e_add_Ahb(bool dual) {
        Buf<T>* Aeff = o.pblock ? Ap : Ah;
        Buf<T>* Aeffb = o.pblock ? Apb : Ahb;
        if (o.var == 2) {
            const int K2e = o.K2e;
            for (int l = 1; l <= o.L; ++l) {
                const int r = (dual ? 2 : 1) * R(l, N);
                gemm<T>(cb, false, false, r, o.C, K2e, (T)1, PQ2b[l].p + K2e, 2 * K2e, par(iV2[l]), o.C, (T)1, Aeffb[l].p, o.C);
            }
        } else if (o.var == 3 || o.var == 4) {
            const int r = (dual ? 2 : 1) * R(1, N), Crv = (o.var == 3) ? l2_crv() : o.Cv;
            if (dual) {
                gemm<T>(cb, true, false, o.Cv, o.C, r, (T)1, vsb.p, o.Cv, Aeff[1].p, o.C, (T)1, grd(iWvs), o.C);
                gemm<T>(cb, true, false, Crv, o.C, r, (T)1, vrb.p, Crv, Aeff[1].p, o.C, (T)1, grd(iWvr), o.C);
            }
            gemm<T>(cb, false, false, r, o.C, o.Cv, (T)1, vsb.p, o.Cv, par(iWvs), o.C, (T)1, Aeffb[1].p, o.C);
            gemm<T>(cb, false, false, r, o.C, Crv, (T)1, vrb.p, Crv, par(iWvr), o.C, (T)1, Aeffb[1].p, o.C);
        } else if (o.var == 5 || o.var == 6 || o.var == 7) {
            const int Crv = l2_crv(), Crq = l2_crq();
            const bool uvr = l2_use_vr(), uqr = l2_use_qr();
            if (o.Cv > 0) {
                const int r = (dual ? 2 : 1) * R(1, N);
                if (dual) gemm<T>(cb, true, false, o.Cv, o.C, r, (T)1, vsb.p, o.Cv, Aeff[1].p, o.C, (T)1, grd(iWvs), o.C);
                gemm<T>(cb, false, false, r, o.C, o.Cv, (T)1, vsb.p, o.Cv, par(iWvs), o.C, (T)1, Aeffb[1].p, o.C);
                if (o.var == 7 && uvr) {
                    if (dual) gemm<T>(cb, true, false, Crv, o.C, r, (T)1, vrb.p, Crv, Aeff[1].p, o.C, (T)1, grd(iWvr), o.C);
                    gemm<T>(cb, false, false, r, o.C, Crv, (T)1, vrb.p, Crv, par(iWvr), o.C, (T)1, Aeffb[1].p, o.C);
                }
            }
            if (o.var == 7 && o.L >= 2 && (o.Cq > 0 || uqr)) {
                const int r2 = (dual ? 2 : 1) * R(2, N);
                if (o.Cq > 0) {
                    if (dual) gemm<T>(cb, true, false, o.Cq, o.C, r2, (T)1, qsb.p, o.Cq, Aeff[2].p, o.C, (T)1, grd(iWqs), o.C);
                    gemm<T>(cb, false, false, r2, o.C, o.Cq, (T)1, qsb.p, o.Cq, par(iWqs), o.C, (T)1, Aeffb[2].p, o.C);
                }
                if (uqr) {
                    if (dual) gemm<T>(cb, true, false, Crq, o.C, r2, (T)1, qrb.p, Crq, Aeff[2].p, o.C, (T)1, grd(iWqr), o.C);
                    gemm<T>(cb, false, false, r2, o.C, Crq, (T)1, qrb.p, Crq, par(iWqr), o.C, (T)1, Aeffb[2].p, o.C);
                }
            }
        }
        if (o.l1_eqgate > 0) {
            const int r1 = (dual ? 2 : 1) * R(1, N);
            if (dual) gemm<T>(cb, true, false, 4, o.C, r1, (T)1, eqevb.p, 4, Aeff[1].p, o.C, (T)1, grd(iWev), o.C);
            gemm<T>(cb, false, false, r1, o.C, 4, (T)1, eqevb.p, 4, par(iWev), o.C, (T)1, Aeffb[1].p, o.C);
            if (o.L >= 2) {
                const int r2 = (dual ? 2 : 1) * R(2, N);
                if (dual) gemm<T>(cb, true, false, 2, o.C, r2, (T)1, eqeqb.p, 2, Aeff[2].p, o.C, (T)1, grd(iWeq), o.C);
                gemm<T>(cb, false, false, r2, o.C, 2, (T)1, eqeqb.p, 2, par(iWeq), o.C, (T)1, Aeffb[2].p, o.C);
            }
        }
    }
    // --q16 (Opts::q16): the fold corrections from the current weights, the direct matrices rounded in place
    void q16_fold() {
        const int ssn = S * D.Fc * nbe();
        auto fold = [&](Buf<T>& d, int ia, int ib, int np) {
            d.alloc((size_t)ssn * np);
            gemm<T>(cb, false, true, ssn, np, o.C, (T)1, par(ia), o.C, par(ib), o.C, (T)0, d.p, np);
            k_q16<T><<<nblk((long)ssn * np), 256, 0, st>>>((long)ssn * np, np, d.p, (const T*)nullptr, 0, 1);
        };
        for (int l = 1; l <= o.L; ++l) fold(q16Dp[l], iC1[l], iWp[l], P.np[l]);
        if (o.var == 3 && o.Cv > 0) { fold(q16Dvs, iC1[1], iWvs, o.Cv); fold(q16Dvr, iC1[1], iWvr, l2_crv()); }
        q16D = true;
    }
    void q16_round() {
        auto rq = [&](int idx, int cols, const T* sc, int c0) {
            if (idx < 0) return;
            const long n = slots[idx].n;
            k_q16<T><<<nblk(n), 256, 0, st>>>(n, cols, par(idx), sc, c0, 0);
        };
        rq(iC1[0], o.C, nullptr, 0);
        if (D.l0vec > 0) for (int l = 0; l <= std::min(o.L, 2); ++l) rq(iC1v[l], o.C, nullptr, 0);
        if (D.l0mlp > 0) for (int l = 0; l <= o.L; ++l) rq(iC1nl[l], o.C, nullptr, 0);
        rq(iW1, D.Din, istd.p, 0);
        rq(iWx, o.H, nullptr, 0);
        rq(iWpol, o.H, nullptr, 0);
        rq(iWq, o.H, nullptr, 0);
        rq(iWk, o.H, nullptr, 0);
        rq(iW3, o.H + D.D2f, istd2.p, o.H);
    }
    void q16_apply() {  // a training step's passes: master weights kept in q16pm
        q16pm.alloc(ntot);
        CK(cudaMemcpyAsync(q16pm.p, p.p, ntot * sizeof(T), cudaMemcpyDeviceToDevice, st));
        q16_fold();
        q16_round();
    }
    void q16_restore() {
        CK(cudaMemcpyAsync(p.p, q16pm.p, ntot * sizeof(T), cudaMemcpyDeviceToDevice, st));
        q16D = false;
    }
    // dL/dGx += PQb Dp^T (and vsb / vrb Dv^T at layer 1): rows r of layer l from row offset 0
    void q16_gxb(int l, int r) {
        if (!q16D || l < 1) return;
        const int ssn = S * D.Fc * nbe();
        gemm<T>(cb, false, true, r, ssn, P.np[l], (T)1, PQb[l].p, P.np[l], q16Dp[l].p, P.np[l], (T)1, Gxb[l].p, ssn);
        if (l == 1 && o.var == 3 && o.Cv > 0) {
            gemm<T>(cb, false, true, r, ssn, o.Cv, (T)1, vsb.p, o.Cv, q16Dvs.p, o.Cv, (T)1, Gxb[1].p, ssn);
            gemm<T>(cb, false, true, r, ssn, o.Cv, (T)1, vrb.p, o.Cv, q16Dvr.p, o.Cv, (T)1, Gxb[1].p, ssn);
        }
        if (l >= 2 && l1_lmax1_m) l1_lmax1_mask(r, 2 * l + 1, ssn, Gxb[l].p);
    }
    void forward() {
        l1_A(false);
        l1_rest(false);
        l2_fwd(false);
    }

    // ------------------------------------------------------------------------------------- forces
    void reverse_forces() {
        const int ssn = S * D.Fc * nbe();
        g_e.zero(3 * (size_t)E, st);
        if (o.var >= 1) {
            if (o.var == 5) {
                k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), bsw.p, nullptr, Hb.p, 0, 0);
                k_edge_force_b2p<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc, (T)o.warp, scale, brcv.p, bsnd.p, bvec.p, bsw.p, xm.p,
                                                                  o.Cv > 0 ? vs.p : nullptr, par(iWss), o.Cv > 0 ? par(iWsd) : nullptr,
                                                                  o.Cv > 0 ? par(iWdd1) : nullptr, o.Cv > 0 ? par(iWdd2) : nullptr, g_e.p);
                k_b2p_bwd<T><<<nblk(N), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, scale, brow.p, bsnd.p, bvec.p, xm.p,
                                                      o.Cv > 0 ? vs.p : nullptr, par(iWss), o.Cv > 0 ? par(iWsd) : nullptr,
                                                      o.Cv > 0 ? par(iWdd1) : nullptr, o.Cv > 0 ? par(iWdd2) : nullptr,
                                                      bsw.p, nullptr, 0, nullptr, nullptr, nullptr, xmb.p, o.Cv > 0 ? vsb.p : nullptr,
                                                      nullptr, nullptr, nullptr, nullptr);
            } else if (o.var == 6) {
                k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), bsw.p, nullptr, Hb.p, 0, 0);
                k_edge_force_b2q<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc, (T)o.warp, scale, bz.p, brcv.p, bsnd.p, bvec.p, bsw.p, xm.p,
                                                                  o.Cv > 0 ? vs.p : nullptr, par(iW0), par(iWsa), par(iWss),
                                                                  o.Cv > 0 ? par(iWsd) : nullptr, o.Cv > 0 ? par(iWdd1) : nullptr,
                                                                  o.Cv > 0 ? par(iWdd2) : nullptr, par(iUp), par(iVp), g_e.p);
                k_b2q_bwd<T><<<nblk((long)N * o.Cm), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, scale, bz.p, brow.p, bsnd.p, bvec.p, xm.p,
                                                                   o.Cv > 0 ? vs.p : nullptr, par(iW0), par(iWsa), par(iWss),
                                                                   o.Cv > 0 ? par(iWsd) : nullptr, o.Cv > 0 ? par(iWdd1) : nullptr,
                                                                   o.Cv > 0 ? par(iWdd2) : nullptr, par(iUp), par(iVp),
                                                                   bsw.p, nullptr, 0, nullptr, nullptr, nullptr, xmb.p, o.Cv > 0 ? vsb.p : nullptr,
                                                                   nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            } else if (o.var == 7 && o.H2 == 0) {
                const int Npol = b2r_npol(o.Cm, o.Cv, o.Cq, o.b2r_x, o.b2r_dq, o.l2_rv, o.l2_rq, o.b2r_efg, o.b2r_t3);
                const int Ct = b2r_ct_v(), Cdq = b2r_cdq_v();
                const bool uvr = l2_use_vr(), uqr = l2_use_qr();
                k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), bsw.p, nullptr, Hb.p, 0, 0);
                k_b2r_quad_bwd<T><<<nblk(N), 256, 0, st>>>(N, D, scale, xm.p, o.Cv > 0 ? vs.p : nullptr, o.Cq > 0 ? qs.p : nullptr,
                                                           uvr ? vr.p : nullptr, uqr ? qr.p : nullptr,
                                                           rphi.p, o.Cv > 0 ? rE.p : nullptr, Ct > 0 ? rT.p : nullptr,
                                                           pol.p, bsw.p, nullptr, 0,
                                                           rphib.p, o.Cv > 0 ? rEb.p : nullptr, Ct > 0 ? rTb.p : nullptr,
                                                           xmb.p, o.Cv > 0 ? vsb.p : nullptr, o.Cq > 0 ? qsb.p : nullptr,
                                                           uvr ? vrb.p : nullptr, uqr ? qrb.p : nullptr, polb.p);
                gemm<T>(cb, false, false, N, o.H, Npol, (T)1, polb.p, Npol, par(iWpol), o.H, (T)1, Hb.p, o.H);
                b2r_field_bwd_exec(false);
            } else {
            l2_head_bwd(false);
            if (o.var == 1) {
                k_m_bwd<T><<<nblk((long)N * o.nb * o.Cm), 256, 0, st>>>(N, D, par(iW2), mb.p, G2b.p);
                k_edge_force2<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc, (T)o.warp, brcv.p, bsnd.p, bvec.p, G2b.p, xm.p, g_e.p);
                k_xm_gather<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, brow.p, bsnd.p, bvec.p, G2b.p, 0, nullptr,
                                                                   nullptr, nullptr, xmb.p);
            } else if (o.var == 3) {
                k_b2v_inv_bwd<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D2, vr.p, vd1.p, vd2.p, mb.p, vrb.p, vd1b.p, vd2b.p, 0);
                if (o.l2_rv > 0)
                    k_b2v_rv_bwd<T><<<nblk(N), 256, 0, st>>>(N, D2, vr.p, vd1.p, vd2.p, mb.p, vrb.p, vd1b.p, vd2b.p, 0);
                if (o.b2v_bilin)
                    k_b2v_bilin_bwd<T><<<nblk(N), 256, 0, st>>>(N, D2, xm.p, vr.p, vd1.p, vd2.p, mvec.p, mb.p, vrb.p, vd1b.p, vd2b.p, 0);
                k_m_bwd<T><<<nblk((long)N * D2.nb * o.Cm), 256, 0, st>>>(N, D2, par(iW2), mb.p, G2b.p, D.D2f);
                k_edge_force2<T><<<nblk(E, 128), 128, 0, st>>>(E, D2, (T)o.rc2, (T)o.warp, brcv.p, bsnd.p, bvec.p, G2b.p, xm.p, g_e.p);
                k_xm_gather<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D2, (T)o.rc2, (T)o.warp, brow.p, bsnd.p, bvec.p, G2b.p, 0, nullptr,
                                                                   nullptr, nullptr, xmb.p);
                k_gv_contract_bwd<T><<<nblk((long)N * D2.nb * o.Cv), 256, 0, st>>>(N, D2, par(iWvd), par(iWvt), par(iWvl), par(iWvg),
                                                                                   mb.p, vd1b.p, vd2b.p, Gvdb.p, Gvtb.p, Gvlb.p, Gvgb.p);
                k_edge_force_v<T><<<nblk(E, 128), 128, 0, st>>>(E, D2, (T)o.rc2, (T)o.warp, brcv.p, bsnd.p, bvec.p,
                                                                Gvdb.p, Gvtb.p, Gvlb.p, Gvgb.p, xm.p, vs.p, g_e.p);
                k_v_gather<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D2, (T)o.rc2, (T)o.warp, brow.p, bsnd.p, bvec.p,
                                                                    Gvdb.p, Gvtb.p, Gvlb.p, Gvgb.p, 0, nullptr, nullptr, nullptr,
                                                                    vsb.p, xmb.p);
                if (o.b2v_bilin)
                    k_b2v_bilin_xmb_add<T><<<nblk(N), 256, 0, st>>>(N, D2, mvec.p, mb.p, xmb.p, 0);
                hub_mask(N, 1, o.Cm, xmb.p);
                hub_mask(R(1, N), 3, o.Cv, vsb.p);
            } else if (o.var == 4) {
                const int r1 = R(1, N), r2q = 5 * N;
                const int M2 = o.Cm + 3 * o.Cv, Ns = o.nb2 * (o.Cm + o.Cv), Nc = o.nb2 * o.Cv;
                k_b2vt_inv_bwd<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D, vr.p, PQ1.p, PQc.p, PQq.p, mb.p, vrb.p, PQ1b.p, PQcb.p, PQqb.p, 0);
                gemm<T>(cb, false, false, r1, Ns, 2 * o.Cv, (T)1, PQ1b.p, 2 * o.Cv, par(iWv1), Ns, (T)0, V1b.p, Ns);
                gemm<T>(cb, false, false, r1, Nc, 2 * o.Cv, (T)1, PQcb.p, 2 * o.Cv, par(iWvc), Nc, (T)0, Vcb.p, Nc);
                gemm<T>(cb, false, false, r2q, Nc, 2 * o.Cv, (T)1, PQqb.p, 2 * o.Cv, par(iWvq), Nc, (T)0, Vqb.p, Nc);
                k_b2vt_decomp_bwd<T><<<nblk(N), 256, 0, st>>>(N, D, mb.p, V1b.p, Vcb.p, Vqb.p, dMvt.p);
                k_edge_force_vt<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc, (T)o.warp, brcv.p, bsnd.p, bvec.p, dMvt.p, msend.p, g_e.p);
                k_b2vt_send_gather<T><<<nblk((long)N * M2), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, brow.p, bsnd.p, bvec.p, dMvt.p, 0,
                                                                          nullptr, nullptr, nullptr, msendb.p);
                k_b2vt_unpack_mb<T><<<nblk((long)N * M2), 256, 0, st>>>(N, o.Cm, o.Cv, msendb.p, xmb.p, vsb.p);
            } else if (o.var == 7) {
                const bool uvr = l2_use_vr(), uqr = l2_use_qr();
                const int Ct = b2r_ct_v(), Cdq = b2r_cdq_v();
                k_b2r_inv_bwd<T><<<nblk(N), 256, 0, st>>>(N, D, xm.p,
                                                          uvr ? vr.p : (o.Cv > 0 ? vs.p : nullptr),
                                                          uqr ? qr.p : (o.Cq > 0 ? qs.p : nullptr),
                                                          rphi.p, o.Cv > 0 ? rE.p : nullptr, Ct > 0 ? rT.p : nullptr,
                                                          mb.p, rphib.p, o.Cv > 0 ? rEb.p : nullptr, Ct > 0 ? rTb.p : nullptr,
                                                          xmb.p,
                                                          uvr ? vrb.p : (o.Cv > 0 ? vsb.p : nullptr),
                                                          uqr ? qrb.p : (o.Cq > 0 ? qsb.p : nullptr), 0);
                if (uvr && o.Cv > 0) vsb.zero((size_t)N * 3 * o.Cv, st);
                if (uqr && o.Cq > 0) qsb.zero((size_t)N * 5 * o.Cq, st);
                b2r_field_bwd_exec(false);
            } else {
                l2e_bwd_to_G2eb(false);
                k_g2e_force<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc, (T)o.warp, brcv.p, bsnd.p, bvec.p, lp(G2eb), xm.p, g_e.p);
                k_g2e_xm_gather<T><<<N, kXmW * 32, 0, st>>>(N, D, brow.p, bsnd.p, Bb.p, nullptr, lp(G2eb), 0, xmb.p);
            }
            }
            gemm<T>(cb, false, false, N, o.H, o.Cm, (T)1, xmb.p, o.Cm, par(iWx), o.H, (T)1, Hb.p, o.H);
            if (o.var == 7 && o.qk_dim > 0) {
                const int QK = o.Cm * o.qk_dim;
                gemm<T>(cb, false, false, N, o.H, QK, (T)1, rQb.p, QK, par(iWq), o.H, (T)1, Hb.p, o.H);
                gemm<T>(cb, false, false, N, o.H, QK, (T)1, rKb.p, QK, par(iWk), o.H, (T)1, Hb.p, o.H);
            }
            eqgate_bwd(false, 0);
        } else {
            k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), bsw.p, nullptr, Hb.p, 0, 0);
        }
        k_silu_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, Z1.p, Hb.p, Z1b.p, 0);
        gemm<T>(cb, false, false, N, D.Din, o.H, (T)1, Z1b.p, o.H, par(iW1), D.Din, (T)0, Xnb.p, D.Din);
        k_norm<T><<<nblk((long)N * D.Din), 256, 0, st>>>(N, N, D.Din, Xnb.p, mu.p, istd.p, Xb.p, 1);
        Buf<T>* Aeffb = o.pblock ? Apb : Ahb;
        if (D.l1_gram) for (int l = 1; l <= o.L; ++l) PQb[l].zero((size_t)R(l, N) * P.np[l], st);
        k_feat_bwd<T><<<nblk((long)N * D.Din), 256, 0, st>>>(N, D, P, lp(PQ), Xb.p, lp(PQb), lp(Aeffb), 0);
        if (P.galias) k_feat_bwd_gal<T><<<nblk((long)N * (D.Din - P.gx0)), 256, 0, st>>>(N, D, P, lp(PQ), Xb.p, lp(PQb), 0);
        for (int l = 1; l <= o.L; ++l)
            gemm<T>(cb, false, false, R(l, N), o.C, P.np[l], (T)1, PQb[l].p, P.np[l], par(iWp[l]), o.C, (T)0, Aeffb[l].p, o.C);
        l2e_add_Ahb(false);
        pblock_bwd(false);
        k_softnorm_bwd<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D, o.softnorm, c0(), Ksn(), lp(A), lp(Ahb), lp(Ab), qf.p, 0);
        if (l1_lmax1_m) {
            for (int l = 2; l <= o.L; ++l) l1_lmax1_mask(R(l, N), 2 * l + 1, o.C, Ab[l].p);
        }
        for (int l = 0; l <= o.L; ++l) {
            const int r = R(l, N);
            gemm<T>(cb, false, true, r, ssn, o.C, (T)1, Ab[l].p, o.C, par(iC1[l]), o.C, (T)0, Gxb[l].p, ssn);
            q16_gxb(l, r);
            k_extract_dG<T><<<nblk((long)r * D.Fc * nbe()), 256, 0, st>>>(N, Dr(), l, bz.p, Gxb[l].p, o.rr > 0 ? dGr.p : dG.p);
        }
        if (o.rr > 0) {  // --rad-rank: back through the learned radial combinations
            const long rows = (long)N * D.nlm;
            k_rad_back<T><<<nblk(rows * D.Fc * o.nb), 256, 0, st>>>(rows, N, D, o.rr, bz.p, par(iWr), dGr.p, dG.p);
        }
        if (D.c0)
            k_l0_expand<T><<<nblk((long)N * D.nlm * D.F * o.nb), 256, 0, st>>>((long)N * D.nlm, D, par(iWl0), dG.p, dGf.p);
        if (D.l0vec > 0) {
            const int nlm_v = l0v_nlm(o.L), lv_max = std::min(o.L, 2);
            for (int l = 0; l <= lv_max; ++l) {
                const int r = R(l, N), sv = S * l0v_fv(o.L, D.l0vec, l) * o.nb;
                gemm<T>(cb, false, true, r, sv, o.C, (T)1, Ab[l].p, o.C, par(iC1v[l]), o.C, (T)0, Gvxb[l].p, sv);
            }
            k_l0v_cg_bwd<T><<<nblk((long)N * D.l0vec * o.nb), 256, 0, st>>>(N, D, bz.p, Gvxb[0].p, Gvxb[1].p, lv_max >= 2 ? Gvxb[2].p : nullptr, Gvcb.p);
            if (!D.l0sweepb)
                k_l0v_expand<T><<<nblk((long)N * nlm_v * D.Fpv * 3 * o.nb), 256, 0, st>>>((long)N * nlm_v, D.Fpv, D.l0vec, o.nb, par(iWl0v), Gvcb.p, dGv.p);
        }
        if (D.l0mlp > 0) {
            Dims Dnl = D; Dnl.Fc = D.l0mlpc;
            const int snl = S * D.l0mlpc * o.nb;
            for (int l = 0; l <= o.L; ++l) {
                const int r = R(l, N);
                gemm<T>(cb, false, true, r, snl, o.C, (T)1, Ab[l].p, o.C, par(iC1nl[l]), o.C, (T)0, Gnlxb[l].p, snl);
                k_extract_dG<T><<<nblk((long)r * D.l0mlpc * o.nb), 256, 0, st>>>(N, Dnl, l, bz.p, Gnlxb[l].p, dGnl2.p);
            }
        }
        if (D.Fq) {
            fbar.zero((size_t)N * D.Fq, st);
            if (D.Fpv) pbar.zero((size_t)N * D.Fpv * 3, st);
            if (D.Fqd) qbar.zero((size_t)N * D.Fqd * 5, st);
            if (D.l0mlp > 0) cnlb.zero((size_t)N * D.l0mlpc, st);
            if (D.F > S)
                k_edge_force1f<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc1, (T)o.warp, brcv.p, bsnd.p, bz.p, bvec.p,
                                                                D.c0 ? dGf.p : dG.p, feat.p,
                                                                g_e.p, fbar.p, pdir.p, pbar.p, qdir.p, qbar.p);
            else
                k_edge_force1<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc1, (T)o.warp, brcv.p, bsnd.p, bz.p, bvec.p, dG.p, g_e.p);
            if (D.l0vec > 0) {
                k_edge_force1v<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc1, (T)o.warp, brcv.p, bsnd.p, bvec.p,
                                                                D.l0sweepb ? Gvcb.p : dGv.p, pdir.p, g_e.p, pbar.p);
                if (D.l0sweepb)
                    k_l0sb_force<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.r0b, (T)o.warp, brcv.p, bsnd.p, bz.p, bvec.p,
                                                                  cnl.p, par(iWsb), pbar.p, g_e.p, cnlb.p);
            }
            if (D.l0mlp > 0) {
                k_edge_force1nl<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc1, (T)o.warp, brcv.p, bsnd.p, bvec.p, dGnl2.p, cnl.p, g_e.p, cnlb.p);
                k_l0mlp_bwd<T><<<nblk(N, 128), 128, 0, st>>>(N, D.Fq, D.l0mlp, D.l0mlpc, bz.p, feat.p, nullptr, Z0nl.p, H0nl.p,
                                                             par(iW01), par(iW02), cnlb.p, fbar.p, nullptr, nullptr, nullptr, 0);
            }
            k_l0_force<T><<<nblk(N, 128), 128, 0, st>>>(N, D, (T)o.r0, (T)o.warp, brow.p, bsnd.p, bz.p, bvec.p, fbar.p, g_e.p, pbar.p,
                                                        (T)o.r0_short, qbar.p);
        } else {
            k_edge_force1<T><<<nblk(E, 128), 128, 0, st>>>(E, D, (T)o.rc1, (T)o.warp, brcv.p, bsnd.p, bz.p, bvec.p, dG.p, g_e.p);
        }
        if (Ez) k_zsw_force<T><<<nblk(Ez), 256, 0, st>>>(Ez, bzedge.p, brcv.p, bdsw.p, Eml.p, g_e.p, bz.p, bsnd.p);
        k_force_assemble<T><<<nblk(N), 256, 0, st>>>(N, brow.p, brev.p, bvec.p, g_e.p, bFz.p, F.p, vir_a.p, bz.p, bsnd.p);
        if (iWt >= 0) {  // --tail-rc: e_t = TE Wt, F += TF Wt (the virial after the reduce)
            gemm<T>(cb, false, false, N, 1, tPK, (T)1, bTE.p, tPK, par(iWt), 1, (T)0, et.p, 1);
            gemm<T>(cb, false, false, 3 * N, 1, tPK, (T)1, bTF.p, tPK, par(iWt), 1, (T)1, F.p, 1);
        }
        k_frame_reduce<T><<<B, 256, 0, st>>>(B, baoff.p, bz.p, bsw.p, Eml.p, bez.p, e0z.p, vir_a.p, bVz.p, Eg.p, Vg.p, enode.p,
                                             iWt >= 0 ? et.p : nullptr);
        if (iWt >= 0) gemm<T>(cb, false, false, 9 * B, 1, tPK, (T)1, bTV.p, tPK, par(iWt), 1, (T)1, Vg.p, 1);
    }

    // ------------------------------------------------------------------------------------- loss
    struct LossW { double we, wf, ws, wei, wm, net_s, trq_s; };
    void loss(const LossW& w) {
        k_loss_ef_s<T><<<nblk(std::max(N, B)), 256, 0, st>>>(N, B, std::max(1, nS_b), w.ws > 0 ? 1 : 0, w.we, w.wf, w.ws, bafr.p, bw.p, bnat.p, bvol.p, Eg.p, bE.p,
                                                           F.p, bFref.p, Vg.p, bS.p, bhasS.p, bar_en.p, dF.p, dV.p, loss_acc.p);
        if (w.wei > 0.0) {
            gs_sum.zero((size_t)B * S, st); gs_cnt.zero((size_t)B * S, st); gs_grad.zero((size_t)B * S, st);
            k_loss_ei_stats<T><<<nblk(N), 256, 0, st>>>(N, S, bafr.p, bz.p, enode.p, gs_sum.p, gs_cnt.p);
            k_loss_ei_grad1<T><<<nblk(N), 256, 0, st>>>(N, std::max(1, nei_b), ei_mask ? bhasEI.p : nullptr, S, w.wei, bafr.p, bz.p, bw.p, enode.p, bei.p, gs_sum.p, gs_cnt.p, gs_grad.p,
                                                        bar_en.p, loss_acc.p);
            k_loss_ei_grad2<T><<<nblk(N), 256, 0, st>>>(N, S, bafr.p, bz.p, gs_grad.p, bar_en.p);
        }
        if (w.wm > 0.0 && M > 0) {
            dnet.zero(3 * (size_t)M, st); dtrq.zero(3 * (size_t)M, st);
            k_loss_mol_accum<T><<<nblk(N), 256, 0, st>>>(N, bmol.p, barms.p, F.p, bFref.p, dnet.p, dtrq.p);
            k_loss_mol_loss<T><<<nblk(M), 256, 0, st>>>(M, std::max(1, nmol_b), w.wm, w.net_s, w.trq_s, mol_g.p, nmolg.p, bw.p, dnet.p, dtrq.p, loss_acc.p);
            k_loss_mol_grad<T><<<nblk(N), 256, 0, st>>>(N, std::max(1, nmol_b), w.wm, w.net_s, w.trq_s, bafr.p, bmol.p, nmolg.p, bw.p, barms.p, dnet.p,
                                                        dtrq.p, dF.p);
        }
    }

    // ------------------------------------------------------------------------------------- tangent and parameter reverse
    void tangent() {
        k_sym_eps<T><<<nblk(9 * B, 64), 64, 0, st>>>(B, dV.p, eps.p);
        edge_G(1, Gd.p);
        swdot.zero(N, st);
        if (Ez) k_zsw_tangent<T><<<nblk(Ez), 256, 0, st>>>(Ez, bzedge.p, brcv.p, bsnd.p, bvec.p, bdsw.p, dF.p, eps.p, bafr.p, swdot.p);
        k_alpha_beta<T><<<nblk(N), 256, 0, st>>>(N, bar_en.p, bsw.p, swdot.p, al.p, be.p);
        l1_A(true);
        l1_rest(true);
        l2_fwd(true);
    }
    void reverse_params() {
        const int ssn = S * D.Fc * nbe();
        const int n2 = 2 * N;
        const int npol_csm = (o.var == 7 && o.H2 == 0) ? b2r_npol(o.Cm, o.Cv, o.Cq, o.b2r_x, o.b2r_dq, o.l2_rv, o.l2_rq, o.b2r_efg, o.b2r_t3) : 0;
        const int qk_csm = (o.var == 7 && o.qk_dim > 0) ? (o.Cm * o.qk_dim) : 0;
        const int eqg_csm = o.l1_eqgate ? eqg_ng() : 0;
        const size_t csm = (size_t)S * std::max(o.H, std::max(o.H2, std::max(o.Cm, std::max(npol_csm, std::max(qk_csm, eqg_csm))))) * sizeof(T);
        const int rpb = 32;
        if (o.var >= 1) {
            if (o.var == 5) {
                k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), al.p, be.p, Hb.p, 1, 0);
                k_b2p_bwd<T><<<nblk(N), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, scale, brow.p, bsnd.p, bvec.p, xm.p,
                                                      o.Cv > 0 ? vs.p : nullptr, par(iWss), o.Cv > 0 ? par(iWsd) : nullptr,
                                                      o.Cv > 0 ? par(iWdd1) : nullptr, o.Cv > 0 ? par(iWdd2) : nullptr,
                                                      al.p, be.p, 1, dF.p, eps.p, bafr.p, xmb.p, o.Cv > 0 ? vsb.p : nullptr,
                                                      grd(iWss), o.Cv > 0 ? grd(iWsd) : nullptr,
                                                      o.Cv > 0 ? grd(iWdd1) : nullptr, o.Cv > 0 ? grd(iWdd2) : nullptr);
            } else if (o.var == 6) {
                k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), al.p, be.p, Hb.p, 1, 0);
                k_b2q_bwd<T><<<nblk((long)N * o.Cm), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, scale, bz.p, brow.p, bsnd.p, bvec.p, xm.p,
                                                                   o.Cv > 0 ? vs.p : nullptr, par(iW0), par(iWsa), par(iWss),
                                                                   o.Cv > 0 ? par(iWsd) : nullptr, o.Cv > 0 ? par(iWdd1) : nullptr,
                                                                   o.Cv > 0 ? par(iWdd2) : nullptr, par(iUp), par(iVp),
                                                                   al.p, be.p, 1, dF.p, eps.p, bafr.p, xmb.p, o.Cv > 0 ? vsb.p : nullptr,
                                                                   grd(iW0), grd(iWsa), grd(iWss), o.Cv > 0 ? grd(iWsd) : nullptr,
                                                                   o.Cv > 0 ? grd(iWdd1) : nullptr, o.Cv > 0 ? grd(iWdd2) : nullptr,
                                                                   grd(iUp), grd(iVp));
            } else if (o.var == 7 && o.H2 == 0) {
                const int Npol = b2r_npol(o.Cm, o.Cv, o.Cq, o.b2r_x, o.b2r_dq, o.l2_rv, o.l2_rq, o.b2r_efg, o.b2r_t3);
                const int Ct = b2r_ct_v();
                const bool uvr = l2_use_vr(), uqr = l2_use_qr();
                k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), al.p, be.p, Hb.p, 1, 0);
                k_b2r_quad_bwd<T><<<nblk(N), 256, 0, st>>>(N, D, scale, xm.p, o.Cv > 0 ? vs.p : nullptr, o.Cq > 0 ? qs.p : nullptr,
                                                           uvr ? vr.p : nullptr, uqr ? qr.p : nullptr,
                                                           rphi.p, o.Cv > 0 ? rE.p : nullptr, Ct > 0 ? rT.p : nullptr,
                                                           pol.p, al.p, be.p, 1,
                                                           rphib.p, o.Cv > 0 ? rEb.p : nullptr, Ct > 0 ? rTb.p : nullptr,
                                                           xmb.p, o.Cv > 0 ? vsb.p : nullptr, o.Cq > 0 ? qsb.p : nullptr,
                                                           uvr ? vrb.p : nullptr, uqr ? qrb.p : nullptr, polb.p);
                gemm<T>(cb, true, false, Npol, o.H, n2, (T)1, polb.p, Npol, Hh.p, o.H, (T)1, grd(iWpol), o.H);
                k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, Npol, S, bz.p, polb.p, nullptr, nullptr, nullptr, (T)1, grd(ibpol), rpb);
                gemm<T>(cb, false, false, n2, o.H, Npol, (T)1, polb.p, Npol, par(iWpol), o.H, (T)1, Hb.p, o.H);
                b2r_field_bwd_exec(true);
            } else {
            l2_head_bwd(true);
            if (o.var == 1) {
                k_w2_grad<T><<<nblk(n2, rpb), std::max(32, ((o.nb * o.Cm + 31) / 32) * 32), 0, st>>>(n2, D, mb.p, G2.p, grd(iW2), rpb);
                k_m_bwd<T><<<nblk((long)n2 * o.nb * o.Cm), 256, 0, st>>>(n2, D, par(iW2), mb.p, G2b.p);
                k_xm_gather<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, brow.p, bsnd.p, bvec.p, G2b.p, 1, dF.p, eps.p,
                                                                   bafr.p, xmb.p);
            } else if (o.var == 3) {
                k_b2v_inv_bwd<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D2, vr.p, vd1.p, vd2.p, mb.p, vrb.p, vd1b.p, vd2b.p, 1);
                if (o.l2_rv > 0)
                    k_b2v_rv_bwd<T><<<nblk(N), 256, 0, st>>>(N, D2, vr.p, vd1.p, vd2.p, mb.p, vrb.p, vd1b.p, vd2b.p, 1);
                if (o.b2v_bilin)
                    k_b2v_bilin_bwd<T><<<nblk(N), 256, 0, st>>>(N, D2, xm.p, vr.p, vd1.p, vd2.p, mvec.p, mb.p, vrb.p, vd1b.p, vd2b.p, 1);
                k_w2_grad<T><<<nblk(n2, rpb), std::max(32, ((D2.nb * o.Cm + 31) / 32) * 32), 0, st>>>(n2, D2, mb.p, G2.p, grd(iW2), rpb, D.D2f);
                k_m_bwd<T><<<nblk((long)n2 * D2.nb * o.Cm), 256, 0, st>>>(n2, D2, par(iW2), mb.p, G2b.p, D.D2f);
                k_xm_gather<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D2, (T)o.rc2, (T)o.warp, brow.p, bsnd.p, bvec.p, G2b.p, 1, dF.p, eps.p,
                                                                   bafr.p, xmb.p);
                k_wv_grad<T><<<nblk(n2, rpb), std::max(32, ((D2.nb * o.Cv + 31) / 32) * 32), 0, st>>>(
                    n2, D2, mb.p, vd1b.p, vd2b.p, Gvd.p, Gvt.p, Gvl.p, Gvg.p, grd(iWvd), grd(iWvt), grd(iWvl), grd(iWvg), rpb);
                k_gv_contract_bwd<T><<<nblk((long)n2 * D2.nb * o.Cv), 256, 0, st>>>(n2, D2, par(iWvd), par(iWvt), par(iWvl), par(iWvg),
                                                                                    mb.p, vd1b.p, vd2b.p, Gvdb.p, Gvtb.p, Gvlb.p, Gvgb.p);
                k_v_gather<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D2, (T)o.rc2, (T)o.warp, brow.p, bsnd.p, bvec.p,
                                                                    Gvdb.p, Gvtb.p, Gvlb.p, Gvgb.p, 1, dF.p, eps.p, bafr.p,
                                                                    vsb.p, xmb.p);
                if (o.b2v_bilin)
                    k_b2v_bilin_xmb_add<T><<<nblk(N), 256, 0, st>>>(N, D2, mvec.p, mb.p, xmb.p, 1);
                hub_mask(n2, 1, o.Cm, xmb.p);
                hub_mask(2L * R(1, N), 3, o.Cv, vsb.p);
            } else if (o.var == 4) {
                const int r1 = 2 * R(1, N), r2q = 2 * 5 * N;
                const int M2 = o.Cm + 3 * o.Cv, Ns = o.nb2 * (o.Cm + o.Cv), Nc = o.nb2 * o.Cv;
                k_b2vt_inv_bwd<T><<<nblk((long)N * o.Cv), 256, 0, st>>>(N, D, vr.p, PQ1.p, PQc.p, PQq.p, mb.p, vrb.p, PQ1b.p, PQcb.p, PQqb.p, 1);
                gemm<T>(cb, true, false, 2 * o.Cv, Ns, r1, (T)1, PQ1b.p, 2 * o.Cv, V1.p, Ns, (T)1, grd(iWv1), Ns);
                gemm<T>(cb, true, false, 2 * o.Cv, Nc, r1, (T)1, PQcb.p, 2 * o.Cv, Vc.p, Nc, (T)1, grd(iWvc), Nc);
                gemm<T>(cb, true, false, 2 * o.Cv, Nc, r2q, (T)1, PQqb.p, 2 * o.Cv, Vq.p, Nc, (T)1, grd(iWvq), Nc);
                gemm<T>(cb, false, false, r1, Ns, 2 * o.Cv, (T)1, PQ1b.p, 2 * o.Cv, par(iWv1), Ns, (T)0, V1b.p, Ns);
                gemm<T>(cb, false, false, r1, Nc, 2 * o.Cv, (T)1, PQcb.p, 2 * o.Cv, par(iWvc), Nc, (T)0, Vcb.p, Nc);
                gemm<T>(cb, false, false, r2q, Nc, 2 * o.Cv, (T)1, PQqb.p, 2 * o.Cv, par(iWvq), Nc, (T)0, Vqb.p, Nc);
                k_b2vt_decomp_bwd<T><<<nblk(n2), 256, 0, st>>>(n2, D, mb.p, V1b.p, Vcb.p, Vqb.p, dMvt.p);
                k_b2vt_send_gather<T><<<nblk((long)N * M2), 256, 0, st>>>(N, D, (T)o.rc, (T)o.warp, brow.p, bsnd.p, bvec.p, dMvt.p, 1,
                                                                          dF.p, eps.p, bafr.p, msendb.p);
                k_b2vt_unpack_mb<T><<<nblk((long)n2 * M2), 256, 0, st>>>(n2, o.Cm, o.Cv, msendb.p, xmb.p, vsb.p);
            } else if (o.var == 7) {
                const bool uvr = l2_use_vr(), uqr = l2_use_qr();
                const int Ct = b2r_ct_v();
                k_b2r_inv_bwd<T><<<nblk(N), 256, 0, st>>>(N, D, xm.p,
                                                          uvr ? vr.p : (o.Cv > 0 ? vs.p : nullptr),
                                                          uqr ? qr.p : (o.Cq > 0 ? qs.p : nullptr),
                                                          rphi.p, o.Cv > 0 ? rE.p : nullptr, Ct > 0 ? rT.p : nullptr,
                                                          mb.p, rphib.p, o.Cv > 0 ? rEb.p : nullptr, Ct > 0 ? rTb.p : nullptr,
                                                          xmb.p,
                                                          uvr ? vrb.p : (o.Cv > 0 ? vsb.p : nullptr),
                                                          uqr ? qrb.p : (o.Cq > 0 ? qsb.p : nullptr), 1);
                if (uvr && o.Cv > 0) vsb.zero((size_t)n2 * 3 * o.Cv, st);
                if (uqr && o.Cq > 0) qsb.zero((size_t)n2 * 5 * o.Cq, st);
                b2r_field_bwd_exec(true);
            } else {
                l2e_bwd_to_G2eb(true);
                k_g2e_xm_gather<T><<<N, kXmW * 32, 0, st>>>(N, D, brow.p, bsnd.p, Bb.p, Bd.p, lp(G2eb), 1, xmb.p);
            }
            }
            gemm<T>(cb, true, false, o.Cm, o.H, n2, (T)1, xmb.p, o.Cm, Hh.p, o.H, (T)1, grd(iWx), o.H);
            k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, o.Cm, S, bz.p, xmb.p, nullptr, nullptr, nullptr, (T)1, grd(ibx), rpb);
            gemm<T>(cb, false, false, n2, o.H, o.Cm, (T)1, xmb.p, o.Cm, par(iWx), o.H, (T)1, Hb.p, o.H);
            if (o.var == 7 && o.qk_dim > 0) {
                const int QK = o.Cm * o.qk_dim;
                gemm<T>(cb, true, false, QK, o.H, n2, (T)1, rQb.p, QK, Hh.p, o.H, (T)1, grd(iWq), o.H);
                k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, QK, S, bz.p, rQb.p, nullptr, nullptr, nullptr, (T)1, grd(ibq), rpb);
                gemm<T>(cb, false, false, n2, o.H, QK, (T)1, rQb.p, QK, par(iWq), o.H, (T)1, Hb.p, o.H);
                gemm<T>(cb, true, false, QK, o.H, n2, (T)1, rKb.p, QK, Hh.p, o.H, (T)1, grd(iWk), o.H);
                k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, QK, S, bz.p, rKb.p, nullptr, nullptr, nullptr, (T)1, grd(ibk), rpb);
                gemm<T>(cb, false, false, n2, o.H, QK, (T)1, rKb.p, QK, par(iWk), o.H, (T)1, Hb.p, o.H);
            }
            eqgate_bwd(true, csm);
        } else {
            k_head_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, scale, bz.p, par(iu), al.p, be.p, Hb.p, 1, 0);
        }
        k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, o.H, S, bz.p, Hh.p, al.p, Hh.p + (size_t)N * o.H, be.p, scale, grd(iu), rpb);
        k_silu_bwd<T><<<nblk((long)N * o.H), 256, 0, st>>>(N, o.H, Z1.p, Hb.p, Z1b.p, 1);
        k_species_colsum<T><<<nblk(N, rpb), 256, csm, st>>>(N, o.H, S, bz.p, Z1b.p, nullptr, nullptr, nullptr, (T)1, grd(ial), rpb);
        gemm<T>(cb, true, false, o.H, D.Din, n2, (T)1, Z1b.p, o.H, Xn.p, D.Din, (T)1, grd(iW1), D.Din);
        gemm<T>(cb, false, false, n2, D.Din, o.H, (T)1, Z1b.p, o.H, par(iW1), D.Din, (T)0, Xnb.p, D.Din);
        k_norm<T><<<nblk((long)n2 * D.Din), 256, 0, st>>>(n2, n2, D.Din, Xnb.p, mu.p, istd.p, Xb.p, 1);
        Buf<T>* Aeff = o.pblock ? Ap : Ah;
        Buf<T>* Aeffb = o.pblock ? Apb : Ahb;
        if (D.l1_gram) for (int l = 1; l <= o.L; ++l) PQb[l].zero((size_t)2 * R(l, N) * P.np[l], st);
        k_feat_bwd<T><<<nblk((long)N * D.Din), 256, 0, st>>>(N, D, P, lp(PQ), Xb.p, lp(PQb), lp(Aeffb), 1);
        if (P.galias) k_feat_bwd_gal<T><<<nblk((long)N * (D.Din - P.gx0)), 256, 0, st>>>(N, D, P, lp(PQ), Xb.p, lp(PQb), 1);
        for (int l = 1; l <= o.L; ++l) {
            const int r2 = 2 * R(l, N);
            gemm<T>(cb, true, false, P.np[l], o.C, r2, (T)1, PQb[l].p, P.np[l], Aeff[l].p, o.C, (T)1, grd(iWp[l]), o.C);
            gemm<T>(cb, false, false, r2, o.C, P.np[l], (T)1, PQb[l].p, P.np[l], par(iWp[l]), o.C, (T)0, Aeffb[l].p, o.C);
        }
        l2e_add_Ahb(true);
        pblock_bwd(true);
        k_softnorm_bwd<T><<<nblk((long)N * 32), 256, 0, st>>>(N, D, o.softnorm, c0(), Ksn(), lp(A), lp(Ahb), lp(Ab), qf.p, 1);
        if (l1_lmax1_m) {
            for (int l = 2; l <= o.L; ++l) l1_lmax1_mask(2L * R(l, N), 2 * l + 1, o.C, Ab[l].p);
        }
        for (int l = 0; l <= o.L; ++l) {
            const int r2 = 2 * R(l, N);
            gemm<T>(cb, true, false, ssn, o.C, r2, (T)1, Gx[l].p, ssn, Ab[l].p, o.C, (T)1, grd(iC1[l]), o.C);
        }
        if (D.l0mlp > 0) {
            Dims Dnl = D; Dnl.Fc = D.l0mlpc;
            const int snl = S * D.l0mlpc * o.nb;
            const size_t gnlsz = (size_t)N * D.nlm * D.l0mlpc * o.nb;
            for (int l = 0; l <= o.L; ++l) {
                const int r = R(l, N);
                gemm<T>(cb, true, false, snl, o.C, 2 * r, (T)1, Gnlx[l].p, snl, Ab[l].p, o.C, (T)1, grd(iC1nl[l]), o.C);
                gemm<T>(cb, false, true, 2 * r, snl, o.C, (T)1, Ab[l].p, o.C, par(iC1nl[l]), o.C, (T)0, Gnlxb[l].p, snl);
                k_extract_dG<T><<<nblk((long)r * D.l0mlpc * o.nb), 256, 0, st>>>(N, Dnl, l, bz.p, Gnlxb[l].p, dGnl2.p);
                k_extract_dG<T><<<nblk((long)r * D.l0mlpc * o.nb), 256, 0, st>>>(N, Dnl, l, bz.p, Gnlxb[l].p + (size_t)r * snl, dGnl2.p + gnlsz);
            }
            cnlb.zero(2 * (size_t)N * D.l0mlpc, st);
            k_edge_cnlb_dual<T><<<nblk(E, 128), 128, 0, st>>>(N, E, D, (T)o.rc1, (T)o.warp, brcv.p, bsnd.p, bvec.p, dF.p, eps.p, bafr.p, dGnl2.p, cnlb.p);
        }
        if (D.l0vec > 0) {
            const int nlm_v = l0v_nlm(o.L), lv_max = std::min(o.L, 2);
            const size_t gvcsz = (size_t)N * nlm_v * D.l0vec * 3 * o.nb;
            for (int l = 0; l <= lv_max; ++l) {
                const int r = R(l, N), sv = S * l0v_fv(o.L, D.l0vec, l) * o.nb;
                gemm<T>(cb, true, false, sv, o.C, 2 * r, (T)1, Gvx[l].p, sv, Ab[l].p, o.C, (T)1, grd(iC1v[l]), o.C);
                gemm<T>(cb, false, true, 2 * r, sv, o.C, (T)1, Ab[l].p, o.C, par(iC1v[l]), o.C, (T)0, Gvxb[l].p, sv);
            }
            const int sv0 = S * l0v_fv(o.L, D.l0vec, 0) * o.nb;
            const int sv1 = S * l0v_fv(o.L, D.l0vec, 1) * o.nb;
            const int sv2 = lv_max >= 2 ? S * l0v_fv(o.L, D.l0vec, 2) * o.nb : 0;
            k_l0v_cg_bwd<T><<<nblk((long)N * D.l0vec * o.nb), 256, 0, st>>>(N, D, bz.p, Gvxb[0].p, Gvxb[1].p, lv_max >= 2 ? Gvxb[2].p : nullptr, Gvcb2.p);
            k_l0v_cg_bwd<T><<<nblk((long)N * D.l0vec * o.nb), 256, 0, st>>>(
                N, D, bz.p, Gvxb[0].p + (size_t)R(0, N) * sv0, Gvxb[1].p + (size_t)R(1, N) * sv1,
                lv_max >= 2 ? Gvxb[2].p + (size_t)R(2, N) * sv2 : nullptr, Gvcb2.p + gvcsz);
            if (D.l0sweepb) {
                pbar.zero(2 * (size_t)N * D.l0vec * 3, st);
                k_edge_pbar_dual<T><<<nblk(E, 128), 128, 0, st>>>(N, E, D, (T)o.rc1, (T)o.warp, brcv.p, bsnd.p, bvec.p,
                                                                  dF.p, eps.p, bafr.p, Gvcb2.p, pbar.p);
                const int nw = S * S * D.l0vec * D.l0mlpc * D.nbb;
                const int nst = std::min(8, std::max(1, (int)(24576 / ((size_t)nw * sizeof(T)))));
                const size_t smem = (size_t)nst * nw * sizeof(T);
                k_l0sb_bwd<T><<<nblk(E, 128), 128, smem, st>>>(N, E, D, (T)o.r0b, (T)o.warp, brcv.p, bsnd.p, bz.p, bvec.p,
                                                               dF.p, eps.p, bafr.p, cnl.p, par(iWsb), pbar.p, grd(iWsb), cnlb.p, nst);
            } else {
                k_l0v_wgrad<T><<<D.l0vec * D.Fpv, 256, 0, st>>>((long)N * nlm_v, D.Fpv, D.l0vec, o.nb, Gvcb2.p, bGv.p, Gvd_l0.p, grd(iWl0v));
            }
        }
        if (D.l0mlp > 0) {
            k_l0mlp_bwd<T><<<nblk(N, 128), 128, 0, st>>>(N, D.Fq, D.l0mlp, D.l0mlpc, bz.p, feat.p, featd.p, Z0nl.p, H0nl.p,
                                                         par(iW01), par(iW02), cnlb.p, nullptr, grd(iW01), grd(ib01), grd(iW02), 1);
        }
        if (o.rr > 0) {  // --rad-rank: Wr from the projected adjoint (both halves) against the unprojected G and Gd
            const long rows = (long)N * D.nlm;
            const size_t gr = (size_t)rows * D.Fc * o.rr;
            const Dims Dk = Dr();
            for (int l = 0; l <= o.L; ++l) {
                const int r = R(l, N);
                gemm<T>(cb, false, true, 2 * r, ssn, o.C, (T)1, Ab[l].p, o.C, par(iC1[l]), o.C, (T)0, Gxb[l].p, ssn);
                q16_gxb(l, 2 * r);
                k_extract_dG<T><<<nblk((long)r * D.Fc * o.rr), 256, 0, st>>>(N, Dk, l, bz.p, Gxb[l].p, dGr2.p);
                k_extract_dG<T><<<nblk((long)r * D.Fc * o.rr), 256, 0, st>>>(N, Dk, l, bz.p, Gxb[l].p + (size_t)r * ssn, dGr2.p + gr);
            }
            const T* gp = D.c0 ? Gc.p : bG.p;
            const T* gt = D.c0 ? Gdc.p : Gd.p;
            k_rad_wgrad<T><<<S * D.Fc * o.rr * o.nb, 256, 0, st>>>(rows, N, D, o.rr, bz.p, dGr2.p, gp, gt, grd(iWr));
            if (D.c0)  // Wl0 below needs the unprojected adjoint of both halves
                k_rad_back<T><<<nblk(2 * rows * D.Fc * o.nb), 256, 0, st>>>(2 * rows, N, D, o.rr, bz.p, par(iWr), dGr2.p, dGc2.p);
        }
        if (D.c0) {  // Wl0: the adjoint of G' (Ab C1^T, both halves) against the full G (primal) and Gd (tangent)
            const size_t gc = (size_t)N * D.nlm * D.Fc * o.nb;
            if (o.rr == 0)
            for (int l = 0; l <= o.L; ++l) {
                const int r = R(l, N);
                gemm<T>(cb, false, true, 2 * r, ssn, o.C, (T)1, Ab[l].p, o.C, par(iC1[l]), o.C, (T)0, Gxb[l].p, ssn);
                q16_gxb(l, 2 * r);
                k_extract_dG<T><<<nblk((long)r * D.Fc * o.nb), 256, 0, st>>>(N, D, l, bz.p, Gxb[l].p, dGc2.p);
                k_extract_dG<T><<<nblk((long)r * D.Fc * o.nb), 256, 0, st>>>(N, D, l, bz.p, Gxb[l].p + (size_t)r * ssn, dGc2.p + gc);
            }
            k_l0_wgrad<T><<<D.c0 * D.Fw, 256, 0, st>>>((long)N * D.nlm, D, dGc2.p, bG.p, Gd.p, grd(iWl0));
        }
        if (iWt >= 0) {  // --tail-rc: dL/dWt = TE^T bar_en + TF^T dF + TV^T dV
            gemm<T>(cb, true, false, tPK, 1, N, (T)1, bTE.p, tPK, bar_en.p, 1, (T)1, grd(iWt), 1);
            gemm<T>(cb, true, false, tPK, 1, 3 * N, (T)1, bTF.p, tPK, dF.p, 1, (T)1, grd(iWt), 1);
            gemm<T>(cb, true, false, tPK, 1, 9 * B, (T)1, bTV.p, tPK, dV.p, 1, (T)1, grd(iWt), 1);
        }
    }

    // one training gradient (into g, which the caller zeroes)
    void grads(const LossW& w) {
        forward();
        reverse_forces();
        loss(w);
        tangent();
        reverse_params();
    }

    // ------------------------------------------------------------------------------------- optimizer
    std::vector<int> masked;  // --b2v-terms: slots frozen at 0
    std::vector<std::pair<long, long>> masked_rows;  // --hub: rows of u / u2 frozen at 0 (offset, length)
    void setup_opt(double weight_decay, double grad_clip_, int soap_every_, int soap_max_dim) {
        if (o.var == 3) {
            const std::pair<char, int> tm[4] = {{'d', iWvd}, {'t', iWvt}, {'l', iWvl}, {'g', iWvg}};
            for (const auto& q : tm)
                if (o.b2v_terms.find(q.first) == std::string::npos) {
                    masked.push_back(q.second);
                    CK(cudaMemsetAsync(p.p + slots[q.second].off, 0, slots[q.second].n * sizeof(T), st));
                }
        }
        if (hubm) {
            for (int q = 0; q < S; ++q)
                if (!((hubm >> q) & 1)) {
                    if (o.hub_mode == 0) masked_rows.push_back({slots[iu].off + (long)q * o.H, (long)o.H});
                    masked_rows.push_back({slots[iu2].off + (long)q * o.H2, (long)o.H2});
                }
            for (const auto& q : masked_rows) CK(cudaMemsetAsync(p.p + q.first, 0, q.second * sizeof(T), st));
        }
        wd = weight_decay; clip = grad_clip_; soap_every = soap_every_;
        ema.alloc(ntot); mm.alloc(ntot); vv.alloc(ntot); vmax.alloc(ntot); dir.alloc(ntot);
        mm.zero(ntot, st); vv.zero(ntot, st); vmax.zero(ntot, st); dir.zero(ntot, st);
        CK(cudaMemcpyAsync(ema.p, p.p, ntot * sizeof(T), cudaMemcpyDeviceToDevice, st));
        std::vector<lrsk_opt::PDesc<T>> pd(slots.size());
        std::vector<int> sp, ap;
        std::vector<int2> hu, he;
        long ws = 0;
        auto al16 = [](long x) { return (x + 15L) & ~15L; };
        std::vector<MuonMat> mu;
        long mws = 0;
        std::vector<KronMat> kr;
        long kws = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            const Slot& s = slots[i];
            lrsk_opt::PDesc<T> d{};
            d.p = p.p + s.off; d.g = g.p + s.off; d.ema = ema.p + s.off; d.m = mm.p + s.off; d.v = vv.p + s.off;
            d.vmax = vmax.p + s.off; d.dir = dir.p + s.off; d.n = s.n; d.is_soap = s.soap; d.is_ro = 0;
            pd[i] = d;
            if (s.soap && (o.opt == 1 || o.opt == 2)) {
                MuonMat mt{};
                mt.param = (int)i;
                if (s.rows <= s.cols) { mt.m = s.rows; mt.n = s.cols; mt.xi = s.cols; mt.xj = 1; }
                else { mt.m = s.cols; mt.n = s.rows; mt.xi = 1; mt.xj = s.cols; }
                const long mn = (long)mt.m * mt.n, mm2 = (long)mt.m * mt.m;
                mt.X = mws; mws = al16(mws + mn);
                mt.Y = mws; mws = al16(mws + mn);
                mt.A = mws; mws = al16(mws + mm2);
                mt.B = mws; mws = al16(mws + mm2);
                mu.push_back(mt);
            }
            if (s.soap && o.opt == 3) {
                KronMat mt{};
                mt.param = (int)i;
                if (s.rows <= s.cols) { mt.m = s.rows; mt.n = s.cols; mt.xi = s.cols; mt.xj = 1; }
                else { mt.m = s.cols; mt.n = s.rows; mt.xi = 1; mt.xj = s.cols; }
                if (mt.n > 256) die("--opt kron: matrices up to 256 on a side");
                const long mn = (long)mt.m * mt.n, nn = (long)mt.n * mt.n;
                mt.Ql = kws; kws = al16(kws + (long)mt.m * mt.m);
                mt.Qr = kws; kws = al16(kws + nn);
                mt.G = kws; kws = al16(kws + mn);
                mt.A = kws; kws = al16(kws + mn);
                mt.B = kws; kws = al16(kws + mn);
                mt.P = kws; kws = al16(kws + mn);
                mt.T1 = kws; kws = al16(kws + nn);
                mt.T2 = kws; kws = al16(kws + nn);
                mt.T3 = kws; kws = al16(kws + nn);
                kr.push_back(mt);
            } else if (s.soap && o.opt == 1) {
            } else if (s.soap) {
                sp.push_back((int)i);
                lrsk_opt::SoapMat mt{};
                mt.param = (int)i;
                mt.off = 0;
                mt.to_dir = o.opt == 2 ? 1 : 0;
                if (s.rows <= s.cols) { mt.m = s.rows; mt.n = s.cols; mt.xi = s.cols; mt.xj = 1; }
                else { mt.m = s.cols; mt.n = s.rows; mt.xi = 1; mt.xj = s.cols; }
                mt.pm = (soap_max_dim == 0 || mt.m <= soap_max_dim) ? 1 : 0;
                mt.pn = (soap_max_dim == 0 || mt.n <= soap_max_dim) ? 1 : 0;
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
                if (!mt.use_smem) {
                    const long mn = std::max((long)mt.m * mt.n, std::max((long)mt.m * mt.m, (long)mt.n * mt.n));
                    mt.W1 = ws; ws = al16(ws + mn); mt.W2 = ws; ws = al16(ws + mn);
                    mt.W3 = ws; ws = al16(ws + mn); mt.W4 = ws; ws = al16(ws + mn);
                }
                const int mid = (int)mats.size();
                mats.push_back(mt);
                for (int ch = 0; ch < mt.nch; ++ch) hu.push_back(make_int2(mid, ch));
                if (mt.pm) he.push_back(make_int2(mid, 0));
                if (mt.pn) he.push_back(make_int2(mid, 1));
            } else {
                ap.push_back((int)i);
            }
        }
        pdesc.up(pd);
        n_muon = (int)mu.size();
        if (n_muon) {
            d_muon.up(mu);
            muon_ws.alloc(mws);
            muon_ws.zero(mws, st);
            int mmax = 0;
            for (const auto& q : mu) mmax = std::max(mmax, q.m);
            if (o.opt == 2)
                std::printf("--opt soapmuon: %d matrices (smaller side up to %d), SOAP's update orthogonalised; the other parameters cautious Adam\n",
                            n_muon, mmax);
            else
                std::printf("--opt muon: %d matrices (smaller side up to %d), momentum %.3f; the other parameters cautious Adam\n",
                            n_muon, mmax, o.muon_b);
        }
        n_kron = (int)kr.size();
        if (n_kron) {
            d_kron.up(kr);
            kron_ws.alloc(kws);
            kron_ws.zero(kws, st);
            int nmax = 0;
            for (const auto& q : kr) nmax = std::max(nmax, q.n);
            std::printf("--opt kron: %d matrices (larger side up to %d), preconditioner step %.3g; the other parameters cautious Adam\n",
                        n_kron, nmax, o.kron_plr);
        }
        n_soap = (int)sp.size(); n_adam = (int)ap.size();
        soap_pids.up(sp); adam_pids.up(ap);
        if (!mats.empty()) d_mats.up(mats);
        n_units = (int)hu.size(); n_eunits = (int)he.size();
        units.up(hu); eunits.up(he);
        int max_d = 0;
        for (const auto& e : he) max_d = std::max(max_d, e.y == 0 ? mats[e.x].m : mats[e.x].n);
        eig_smem = 2u * lrsk_opt::TS * lrsk_opt::LDV * sizeof(T);
        if (std::is_same<T, float>::value && max_d > lrsk_opt::TS && max_d <= 128) {
            int dev = 0, optin = 0;
            CK(cudaGetDevice(&dev));
            CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
            const size_t qs = (size_t)(128u * 129u + 128u * 128u) * sizeof(T);
            eig_qs = qs <= (size_t)optin;
            eig_g128 = !eig_qs && (size_t)128u * 129u * sizeof(T) > (size_t)optin;  // T4: 64 KB, Jacobi in global memory
            if (!eig_g128) eig_smem = std::max(eig_smem, eig_qs ? qs : (size_t)128u * 129u * sizeof(T));
            if (eig_g128) {}
            else if (eig_qs)
                CK(cudaFuncSetAttribute(lrsk_opt::k_soap_eig<T, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)eig_smem));
            else
                CK(cudaFuncSetAttribute(lrsk_opt::k_soap_eig<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)eig_smem));
        }
        if (std::is_same<T, double>::value) {  // 2 TS LDV doubles exceed the default 48 KB (float64 build: checks only)
            const int sm = (int)(2u * lrsk_opt::TS * lrsk_opt::LDV * sizeof(T));
            CK(cudaFuncSetAttribute(lrsk_opt::k_soap_a<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            CK(cudaFuncSetAttribute(lrsk_opt::k_soap_ap<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            CK(cudaFuncSetAttribute(lrsk_opt::k_soap_eig<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        }
        if (ws > 0) {
            soap_ws.alloc(ws);
            soap_ws.zero(ws, st);
            for (const auto& mt : mats) {
                if (mt.pm) lrsk_opt::k_init_eye<T><<<(mt.m * mt.m + 127) / 128, 128, 0, st>>>(soap_ws.p + mt.Qm, mt.m);
                if (mt.pn) lrsk_opt::k_init_eye<T><<<(mt.n * mt.n + 127) / 128, 128, 0, st>>>(soap_ws.p + mt.Qn, mt.n);
            }
        }
        norm2.alloc(1); loss_acc.alloc(1); opt_sc.alloc(6);
    }
    double wd = 1e-4, clip = 1.0;
    int soap_every = 8;
    void opt_step(double lr) {
        step += 1;
        for (int si : masked) CK(cudaMemsetAsync(g.p + slots[si].off, 0, slots[si].n * sizeof(T), st));
        for (const auto& q : masked_rows) CK(cudaMemsetAsync(g.p + q.first, 0, q.second * sizeof(T), st));
        if (o.rad_prior > 0.0) {  // --rad-prior: C1_l rows (receiver, block, n) with n fastest (n = row % nb); W2 rows n
            auto pri = [&](int idx, int cols, int nbm, int l) {
                if (idx < 0) return;
                const Slot& s = slots[idx];
                const unsigned nblk = (unsigned)std::min<long>(1024, (s.n + 255) / 256);
                k_rad_prior<T><<<nblk, 256, 0, st>>>(g.p + s.off, p.p + s.off, (long)s.n, cols, nbm, o.rad_prior,
                                                     o.rad_prior_sn * o.rad_prior_sn,
                                                     o.rad_prior_sl * o.rad_prior_sl * (double)(l * l));
                CK(cudaGetLastError());
            };
            if (o.rr == 0)
                for (int l = 0; l <= o.L; ++l) pri(iC1[l], o.C, o.nb, l);
            pri(iW2, o.Cm, 1 << 30, 0);  // W2 [nb][Cm]: the row is n
        }
        norm2.zero(1, st);
        dim3 gn(4, (unsigned)slots.size());
        lrsk_opt::k_grad_norm2<T><<<gn, 256, 0, st>>>(pdesc.p, (int)slots.size(), norm2.p);
        lrsk_opt::k_opt_prep<T><<<1, 1, 0, st>>>(norm2.p, clip, lr, adam_b1, adam_b2, soap_b1, soap_b2, ema_dmax, step, opt_sc.p);
        if (n_adam > 0)
            lrsk_opt::k_caut_adam_compact<T><<<n_adam, 256, 0, st>>>(pdesc.p, adam_pids.p, opt_sc.p, adam_b1, adam_b2, 1e-8, 1);
        if (n_soap > 0 && n_units > 0) {
            dim3 sg(4, (unsigned)n_soap);
            lrsk_opt::k_soap_prep_params<T><<<sg, 256, 0, st>>>(pdesc.p, soap_pids.p, opt_sc.p, lr, 1.0, wd, soap_b1);
            const int refresh = ((step - 1) % soap_every == 0) ? 1 : 0;
            const size_t smem = 2u * lrsk_opt::TS * lrsk_opt::LDV * sizeof(T);
            lrsk_opt::k_soap_a<T><<<n_units, 256, smem, st>>>(d_mats.p, units.p, pdesc.p, opt_sc.p, soap_ws.p, lr, soap_b2, 1e-8, refresh);
            if (refresh) {
                const int maxsw = (step <= 1) ? 30 : 4;
                if (n_eunits > 0) {
                    if (eig_g128)
                        lrsk_opt::k_soap_eig<T, false, true><<<n_eunits, 256, eig_smem, st>>>(d_mats.p, eunits.p, soap_ws.p, maxsw, 1e-4);
                    else if (eig_qs)
                        lrsk_opt::k_soap_eig<T, true><<<n_eunits, 256, eig_smem, st>>>(d_mats.p, eunits.p, soap_ws.p, maxsw, 1e-4);
                    else
                        lrsk_opt::k_soap_eig<T><<<n_eunits, 256, eig_smem, st>>>(d_mats.p, eunits.p, soap_ws.p, maxsw, 1e-4);
                }
                lrsk_opt::k_soap_ap<T><<<n_units, 256, smem, st>>>(d_mats.p, units.p, pdesc.p, opt_sc.p, soap_ws.p, lr, soap_b2, 1e-8);
            }
        }
        if (n_muon > 0)
            k_muon<T><<<n_muon, 256, 0, st>>>(pdesc.p, d_muon.p, opt_sc.p, muon_ws.p, lr, wd, o.muon_b, o.opt == 2 ? 1 : 0);
        if (n_kron > 0) {
            const double prob = step <= 500 ? 1.0 : std::max(0.03, std::exp(-0.001 * (step - 500)));
            const int upd = (step == 1 || std::uniform_real_distribution<double>(0.0, 1.0)(kron_rng) < prob) ? 1 : 0;
            const double ibc = 1.0 / (1.0 - std::pow(0.9, (double)step));
            k_kron<T><<<n_kron, 256, 0, st>>>(pdesc.p, d_kron.p, opt_sc.p, kron_ws.p, lr, wd, 0.9, ibc, o.kron_plr, upd,
                                             step == 1 ? 1 : 0, (unsigned long long)o.seed * 1000003ULL + (unsigned long long)step);
        }
        for (const auto& q : masked_rows) {  // SOAP's rotations may leak a little into the frozen rows
            CK(cudaMemsetAsync(p.p + q.first, 0, q.second * sizeof(T), st));
            CK(cudaMemsetAsync(ema.p + q.first, 0, q.second * sizeof(T), st));
        }
    }
};

// ============================================================================================ evaluation
struct Metrics {
    double e_rmse = 0, f_rmse = 0, s_rmse = 0, f_mae = 0;
    int nfr = 0;
};

template <typename T>
Metrics evaluate(Model<T>& m, const Dataset<T>& ds, const std::vector<double>& e0, std::vector<double>* Epred = nullptr,
                 std::vector<double>* Fpred = nullptr, std::vector<double>* Vpred = nullptr) {
    Metrics r;
    double se = 0, sf = 0, af = 0, ss = 0;
    long nfc = 0, nsc = 0;
    const int bs = 8;
    if (Epred) Epred->assign(ds.nf, 0.0);
    if (Fpred) Fpred->assign(3 * (size_t)ds.Na, 0.0);
    if (Vpred) Vpred->assign(9 * (size_t)ds.nf, 0.0);
    std::vector<T> hE, hF, hV;
    for (int f0 = 0; f0 < ds.nf; f0 += bs) {
        const int nB = std::min(bs, ds.nf - f0);
        std::vector<int> fr(nB);
        for (int k = 0; k < nB; ++k) fr[k] = f0 + k;
        BatchSeg s = m.make_seg(ds, fr.data(), nB);
        m.load_batch(ds, s);
        m.forward();
        m.reverse_forces();
        m.Eg.down(hE, nB);
        m.F.down(hF, 3 * (size_t)m.N);
        m.Vg.down(hV, 9 * (size_t)nB);
        for (int k = 0; k < nB; ++k) {
            const int f = f0 + k;
            double e = (double)hE[k];
            for (int a = 0; a < ds.na[f]; ++a) e += e0[ds.sp_h[ds.da[f] + a]];
            if (Epred) (*Epred)[f] = e;
            const double de = (e - ds.Eraw[f]) / ds.na[f];
            se += de * de;
            for (int a = 0; a < ds.na[f]; ++a)
                for (int c = 0; c < 3; ++c) {
                    const double fp = (double)hF[3 * (size_t)(s.a0[k] + a) + c];
                    const double d = fp - ds.Fraw[3 * (size_t)(ds.da[f] + a) + c];
                    if (Fpred) (*Fpred)[3 * (size_t)(ds.da[f] + a) + c] = fp;
                    sf += d * d; af += std::fabs(d); ++nfc;
                }
            if (ds.hasS_h[f])  // stress = Vir / V (eV/A^3); RMSE in meV/A^3
                for (int c = 0; c < 9; ++c) {
                    const double d = (double)hV[9 * k + c] / ds.vol_h[f] - ds.Sraw[9 * f + c];
                    ss += d * d; ++nsc;
                }
            if (Vpred) for (int c = 0; c < 9; ++c) (*Vpred)[9 * f + c] = (double)hV[9 * k + c];
        }
    }
    r.nfr = ds.nf;
    r.e_rmse = std::sqrt(se / std::max(1, ds.nf)) * 1000.0;
    r.f_rmse = std::sqrt(sf / std::max(1L, nfc)) * 1000.0;
    r.f_mae = af / std::max(1L, nfc) * 1000.0;
    r.s_rmse = nsc ? std::sqrt(ss / nsc) * 1000.0 : 0.0;
    return r;
}

}  // namespace loupt

using namespace loupt;
using T = Real;

// ============================================================================================ CLI
static void setup_rc_pair(const Opts& o);

// The options that define a model's shape and geometry: a checkpoint records them ("opt KEY VALUE" lines) and --load
// adopts them (a command-line option that disagrees is an error)
struct ShapeOpt { const char* key; const char* flag; char kind; void* ptr; };
static std::vector<ShapeOpt> shape_opts(Opts& o) {
    return {{"rc", "--rc", 'd', &o.rc}, {"rc1", "--rc1", 'd', &o.rc1}, {"rc2", "--rc2", 'd', &o.rc2}, {"ron", "--ron", 'd', &o.ron},
            {"ron2", "--ron2", 'd', &o.ron2}, {"rc_ang", "--rc-ang", 'd', &o.rc_ang}, {"ron_ang", "--ron-ang", 'd', &o.ron_ang},
            {"rc_ang_lmin", "--rc-ang-lmin", 'i', &o.ang_lmin}, {"warp", "--warp", 'd', &o.warp}, {"a0", "--a0", 'd', &o.a0},
            {"kappa", "--kappa", 'd', &o.kappa}, {"l0", "--l0", 'i', &o.l0}, {"l0_dip", "--l0-dip", 'i', &o.l0dip},
            {"l0_c", "--l0-c", 'i', &o.l0c}, {"l0_dir", "--l0-dir", 'i', &o.l0dir}, {"l0_quad", "--l0-quad", 'i', &o.l0quad}, {"l0_vec", "--l0-vec", 'i', &o.l0vec}, {"l0_mlp", "--l0-mlp", 'i', &o.l0mlp}, {"l0_mlp_c", "--l0-mlp-c", 'i', &o.l0mlpc}, {"l0_sweepb", "--l0-sweepb", 'i', &o.l0sweepb}, {"r0b", "--r0b", 'd', &o.r0b}, {"l0_cs", "--l0-cs", 'i', &o.l0cs},
            {"r0", "--r0", 'd', &o.r0}, {"r0_short", "--r0-short", 'd', &o.r0_short}, {"hub", "--hub", 's', &o.hub}, {"hub_mode", "--hub-mode", 'i', &o.hub_mode},
            {"nb", "--nb", 'i', &o.nb}, {"lmax", "--lmax", 'i', &o.L}, {"l1_lmax1_z", "--l1-lmax1-z", 's', &o.l1_lmax1_z}, {"C", "--C", 'i', &o.C}, {"K2", "--K2", 'i', &o.K2},
            {"K3", "--K3", 'i', &o.K3}, {"H", "--H", 'i', &o.H}, {"softnorm", "--softnorm", 'i', &o.softnorm},
            {"k3_paths", "--k3-paths", 'i', &o.k3p}, {"k3g", "--k3g", 's', &o.k3g}, {"pblock", "--pblock", 'i', &o.pblock},
            {"pR", "--pR", 'i', &o.pR}, {"layer2", "--layer2", 'i', &o.var}, {"Cm", "--Cm", 'i', &o.Cm}, {"Cv", "--Cv", 'i', &o.Cv},
            {"nb2", "--nb2", 'i', &o.nb2}, {"H2", "--H2", 'i', &o.H2}, {"C2", "--C2", 'i', &o.C2}, {"K2e", "--K2e", 'i', &o.K2e},
            {"nbv", "--nbv", 'i', &o.nbv}, {"rad_rank", "--rad-rank", 'i', &o.rr}, {"z_c", "--z-c", 'd', &o.z_c},
            {"rs_pair", "--rs-pair", 's', &o.rs_pair}, {"rc_pair", "--rc-pair", 's', &o.rc_pair}, {"zbl", "--no-zbl", 'i', &o.zbl},
            {"tail_rc", "--tail-rc", 'd', &o.tail_rc}, {"tail_k", "--tail-k", 'i', &o.tail_k}, {"tail_amp", "--tail-amp", 'd', &o.tail_amp},
            {"b2v_terms", "--b2v-terms", 's', &o.b2v_terms}, {"b2v_bilin", "--b2v-bilin", 'i', &o.b2v_bilin}, {"basis_r2", "--basis-r2", 'i', &o.basis_r2},
            {"qk_dim", "--qk-dim", 'i', &o.qk_dim}, {"b2r_sp", "--b2r-sp", 'i', &o.b2r_sp}, {"b2r_x", "--b2r-x", 'i', &o.b2r_x}, {"b2r_dq", "--b2r-dq", 'i', &o.b2r_dq}, {"b2r_vr", "--b2r-vr", 'i', &o.b2r_vr}, {"b2r_efg", "--b2r-efg", 'i', &o.b2r_efg}, {"b2r_t3", "--b2r-t3", 'i', &o.b2r_t3}, {"l2_rv", "--l2-rv", 'i', &o.l2_rv}, {"l2_rq", "--l2-rq", 'i', &o.l2_rq}, {"l2_skip", "--l2-skip", 'i', &o.l2_skip}, {"l1_eqgate", "--l1-eqgate", 'i', &o.l1_eqgate}, {"l1_gram", "--l1-gram", 'i', &o.l1_gram}, {"Cq", "--Cq", 'i', &o.Cq},
            {"b2r_rband", "--b2r-rband", 'd', &o.b2r_rband}, {"b2r_band_w", "--b2r-band-w", 'd', &o.b2r_band_w}, {"b2r_far_cm", "--b2r-far-cm", 'i', &o.b2r_far_cm}, {"b2r_far_cv", "--b2r-far-cv", 'i', &o.b2r_far_cv}, {"b2r_far_ct", "--b2r-far-ct", 'i', &o.b2r_far_ct}, {"b2r_far_quiet_z", "--b2r-far-quiet-z", 's', &o.b2r_far_quiet_z}, {"b2r_iter", "--b2r-iter", 'i', &o.b2r_iter}};
}
static std::string shape_opt_str(const ShapeOpt& e) {
    char b[64];
    if (e.kind == 'd') { std::snprintf(b, sizeof(b), "%.17g", *(const double*)e.ptr); return b; }
    if (e.kind == 'i') { std::snprintf(b, sizeof(b), "%d", *(const int*)e.ptr); return b; }
    return "s:" + *(const std::string*)e.ptr;  // strings (possibly empty) as one token
}
// --load: adopt the checkpoint's shape options; refuse a command-line option that disagrees (--bench, which loads a
// checkpoint slot by slot into another layout, only warns). Checkpoints before 3 Dec 2026 have no record: warn.
static void apply_checkpoint_opts(Opts& o) {
    FILE* fp = std::fopen(o.load.c_str(), "rb");
    if (!fp) die("cannot open --load", o.load);
    std::map<std::string, std::string> rec;
    char tok[128], val[4096];
    while (std::fscanf(fp, "%127s", tok) == 1) {
        if (std::strcmp(tok, "params") == 0) break;
        if (std::strcmp(tok, "opt") == 0 && std::fscanf(fp, "%127s %4095s", tok, val) == 2) rec[tok] = val;
        for (int ch; (ch = std::fgetc(fp)) != EOF && ch != '\n';) {}
    }
    std::fclose(fp);
    if (rec.empty()) {
        std::printf("  --load: %s has no option record (written before 3 Dec 2026): the command line's shape options are "
                    "taken unchecked\n", o.load.c_str());
        return;
    }
    std::string adopted, missing;
    for (const ShapeOpt& e : shape_opts(o)) {
        const auto it = rec.find(e.key);
        if (it == rec.end()) { missing += std::string(" ") + e.key; continue; }
        const std::string cur = shape_opt_str(e);
        if (cur == it->second) continue;
        bool same = false;  // numbers: compare as numbers (a hand-edited record may print them differently)
        if (e.kind == 'd') same = std::strtod(it->second.c_str(), nullptr) == *(const double*)e.ptr;
        if (same) continue;
        if (o.given.count(e.flag)) {
            const std::string msg = std::string(e.flag) + ": the command line says " + cur + ", the checkpoint " + it->second +
                                    " (drop the option to adopt the checkpoint's)";
            if (o.bench.empty()) die("--load: shape option mismatch,", msg);
            std::printf("  --load (bench): %s\n", msg.c_str());
            continue;
        }
        if (e.kind == 'd') *(double*)e.ptr = std::strtod(it->second.c_str(), nullptr);
        else if (e.kind == 'i') *(int*)e.ptr = std::atoi(it->second.c_str());
        else *(std::string*)e.ptr = it->second.substr(2);
        adopted += std::string(" ") + e.key + "=" + it->second;
    }
    if (!adopted.empty()) std::printf("  --load: adopted the checkpoint's%s\n", adopted.c_str());
    if (!missing.empty()) std::printf("  --load: the checkpoint does not record%s (the command line's kept)\n", missing.c_str());
    setup_rc_pair(o);
}

static Opts parse(int argc, char** argv) {
    Opts o;
    auto need = [&](int& i) -> const char* { if (i + 1 >= argc) die("missing value for", argv[i]); return argv[++i]; };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        o.given.insert(a);
        if (a == "--train") o.train = need(i);
        else if (a == "--valid") o.valid = need(i);
        else if (a == "--test") o.test = need(i);
        else if (a == "--extra") { const std::string v = need(i); const size_t e = v.find('='); o.extra.emplace_back(v.substr(0, e), v.substr(e + 1)); }
        else if (a == "--out") o.out = need(i);
        else if (a == "--name") o.name = need(i);
        else if (a == "--dump-pred") o.dump_pred = need(i);
        else if (a == "--rc") o.rc = std::atof(need(i));
        else if (a == "--rc1") o.rc1 = std::atof(need(i));
        else if (a == "--rc2") o.rc2 = std::atof(need(i));
        else if (a == "--ron") o.ron = std::atof(need(i));
        else if (a == "--ron2") o.ron2 = std::atof(need(i));
        else if (a == "--rc-ang") o.rc_ang = std::atof(need(i));
        else if (a == "--ron-ang") o.ron_ang = std::atof(need(i));
        else if (a == "--rc-ang-lmin") o.ang_lmin = std::atoi(need(i));
        else if (a == "--b2v-terms") o.b2v_terms = need(i);
        else if (a == "--b2v-bilin") o.b2v_bilin = std::atoi(need(i));
        else if (a == "--l0") o.l0 = std::atoi(need(i));
        else if (a == "--r0") o.r0 = std::atof(need(i));
        else if (a == "--r0-short") o.r0_short = std::atof(need(i));
        else if (a == "--basis-r2") o.basis_r2 = std::atoi(need(i));
        else if (a == "--l0-dip") o.l0dip = std::atoi(need(i));
        else if (a == "--l0-c") o.l0c = std::atoi(need(i));
        else if (a == "--l0-cs") o.l0cs = std::atoi(need(i));
        else if (a == "--l0-dir") o.l0dir = std::atoi(need(i));
        else if (a == "--l0-quad") o.l0quad = std::atoi(need(i));
        else if (a == "--l0-vec") o.l0vec = std::atoi(need(i));
        else if (a == "--l0-mlp") o.l0mlp = std::atoi(need(i));
        else if (a == "--l0-mlp-c") o.l0mlpc = std::atoi(need(i));
        else if (a == "--l0-sweepb") o.l0sweepb = std::atoi(need(i));
        else if (a == "--r0b") o.r0b = std::atof(need(i));
        else if (a == "--hub") o.hub = need(i);
        else if (a == "--hub-mode") o.hub_mode = std::atoi(need(i));
        else if (a == "--warp") o.warp = std::atof(need(i));
        else if (a == "--a0") o.a0 = std::atof(need(i));
        else if (a == "--kappa") o.kappa = std::atof(need(i));
        else if (a == "--softnorm") o.softnorm = std::atoi(need(i));
        else if (a == "--nb") o.nb = std::atoi(need(i));
        else if (a == "--lmax") o.L = std::atoi(need(i));
        else if (a == "--C") o.C = std::atoi(need(i));
        else if (a == "--K2") o.K2 = std::atoi(need(i));
        else if (a == "--K3") o.K3 = std::atoi(need(i));
        else if (a == "--k3-paths") o.k3p = std::atoi(need(i));
        else if (a == "--k3g") o.k3g = need(i);
        else if (a == "--opt") { const std::string v = need(i); o.opt = v == "muon" ? 1 : (v == "soap" ? 0 : (v == "soapmuon" ? 2 : (v == "kron" ? 3 : -1))); if (o.opt < 0) die("--opt takes soap, muon, soapmuon or kron"); }
        else if (a == "--kron-plr") o.kron_plr = std::atof(need(i));
        else if (a == "--muon-b") o.muon_b = std::atof(need(i));
        else if (a == "--polish") o.polish = std::atoi(need(i));
        else if (a == "--polish-m") o.polish_m = std::atoi(need(i));
        else if (a == "--polish-mode") { o.polish_mode = need(i); if (o.polish_mode != "readout" && o.polish_mode != "lm" && o.polish_mode != "both") die("--polish-mode takes readout, lm or both"); }
        else if (a == "--lm-iters") o.lm_iters = std::atoi(need(i));
        else if (a == "--lm-cg") o.lm_cg = std::atoi(need(i));
        else if (a == "--lm-hutch") o.lm_hutch = std::atoi(need(i));
        else if (a == "--lm-check") o.lm_check = std::atoi(need(i));
        else if (a == "--lm-eps") o.lm_eps = std::atof(need(i));
        else if (a == "--H") o.H = std::atoi(need(i));
        else if (a == "--pblock") o.pblock = std::atoi(need(i));
        else if (a == "--pR") o.pR = std::atoi(need(i));
        else if (a == "--layer2") {
            std::string v = need(i);
            for (char& c : v) c = (char)std::toupper((unsigned char)c);
            const char* names[] = {"NONE", "S", "E", "V", "T", "P", "Q", "R"};
            o.var = -1;
            for (int k = 0; k < 8; ++k) if (v == names[k]) o.var = k;
            if (o.var < 0) die("--layer2 takes none, S, E, V, T, P, Q or R (any case); got", v);
        }
        else if (a == "--Cm") o.Cm = std::atoi(need(i));
        else if (a == "--qk-dim") o.qk_dim = std::atoi(need(i));
        else if (a == "--b2r-sp") o.b2r_sp = std::atoi(need(i));
        else if (a == "--b2r-x") o.b2r_x = std::atoi(need(i));
        else if (a == "--b2r-dq") o.b2r_dq = std::atoi(need(i));
        else if (a == "--b2r-vr") o.b2r_vr = std::atoi(need(i));
        else if (a == "--b2r-efg") o.b2r_efg = std::atoi(need(i));
        else if (a == "--b2r-t3") o.b2r_t3 = std::atoi(need(i));
        else if (a == "--b2r-rband") o.b2r_rband = std::atof(need(i));
        else if (a == "--b2r-band-w") o.b2r_band_w = std::atof(need(i));
        else if (a == "--b2r-far-cm") o.b2r_far_cm = std::atoi(need(i));
        else if (a == "--b2r-far-cv") o.b2r_far_cv = std::atoi(need(i));
        else if (a == "--b2r-far-ct") o.b2r_far_ct = std::atoi(need(i));
        else if (a == "--b2r-far-quiet-z") o.b2r_far_quiet_z = need(i);
        else if (a == "--b2r-iter") o.b2r_iter = std::atoi(need(i));
        else if (a == "--l2-rv") o.l2_rv = std::atoi(need(i));
        else if (a == "--l2-rq") o.l2_rq = std::atoi(need(i));
        else if (a == "--l2-skip") o.l2_skip = std::atoi(need(i));
        else if (a == "--l1-eqgate") o.l1_eqgate = std::atoi(need(i));
        else if (a == "--l1-gram") o.l1_gram = std::atoi(need(i));
        else if (a == "--l1-lmax1-z") o.l1_lmax1_z = need(i);
        else if (a == "--Cv") o.Cv = std::atoi(need(i));
        else if (a == "--Cq") o.Cq = std::atoi(need(i));
        else if (a == "--nb2") o.nb2 = std::atoi(need(i));
        else if (a == "--nbv") o.nbv = std::atoi(need(i));
        else if (a == "--rad-rank") o.rr = std::atoi(need(i));
        else if (a == "--H2") o.H2 = std::atoi(need(i));
        else if (a == "--C2") o.C2 = std::atoi(need(i));
        else if (a == "--K2e") o.K2e = std::atoi(need(i));
        else if (a == "--z-c") o.z_c = std::atof(need(i));
        else if (a == "--rs-pair") o.rs_pair = need(i);
        else if (a == "--rc-pair") o.rc_pair = need(i);
        else if (a == "--no-zbl") o.zbl = 0;
        else if (a == "--tail-rc") o.tail_rc = std::atof(need(i));
        else if (a == "--tail-k") o.tail_k = std::atoi(need(i));
        else if (a == "--tail-amp") o.tail_amp = std::atof(need(i));
        else if (a == "--q16") o.q16 = std::atof(need(i));
        else if (a == "--mol-loss") o.mol_loss = std::atof(need(i));
        else if (a == "--regime-weight") { const std::string v = need(i); const size_t e = v.find('='); o.regime_w.emplace_back(v.substr(0, e), std::atof(v.c_str() + e + 1)); }
        else if (a == "--scale-exclude-regime") o.scale_excl.push_back(need(i));
        else if (a == "--epochs") o.epochs = std::atoi(need(i));
        else if (a == "--bs") o.bs = std::atoi(need(i));
        else if (a == "--seed") o.seed = std::atoi(need(i));
        else if (a == "--lr-peak") o.lr_peak = std::atof(need(i));
        else if (a == "--lr-final") o.lr_final = std::atof(need(i));
        else if (a == "--w-stress") o.w_stress = std::atof(need(i));
        else if (a == "--w-ei") o.w_ei = std::atof(need(i));
        else if (a == "--e-sched") o.esched = std::atoi(need(i));
        else if (a == "--weight-decay") o.weight_decay = std::atof(need(i));
        else if (a == "--rad-prior") o.rad_prior = std::atof(need(i));
        else if (a == "--rad-prior-sn") o.rad_prior_sn = std::atof(need(i));
        else if (a == "--rad-prior-sl") o.rad_prior_sl = std::atof(need(i));
        else if (a == "--grad-clip") o.grad_clip = std::atof(need(i));
        else if (a == "--ema") o.ema = std::atof(need(i));
        else if (a == "--soap-every") o.soap_every = std::atoi(need(i));
        else if (a == "--max-train") o.max_train = std::atoi(need(i));
        else if (a == "--print-every") o.print_every = std::atoi(need(i));
        else if (a == "--gradcheck") o.gradcheck = 1;
        else if (a == "--gc-w") o.gc_w = need(i);
        else if (a == "--gc-h") o.gc_h = std::atof(need(i));
        else if (a == "--bench") o.bench = need(i);
        else if (a == "--bench-steps") o.bench_steps = std::atoi(need(i));
        else if (a == "--md-init") o.md_init = need(i);
        else if (a == "--md-frame") o.md_frame = std::atoi(need(i));
        else if (a == "--md-rep") o.md_rep = need(i);
        else if (a == "--md-blocks") o.md_blocks = std::atoi(need(i));
        else if (a == "--md-seed") o.md_seed = std::atoi(need(i));
        else if (a == "--md-temp") o.md_temp = std::atof(need(i));
        else if (a == "--md-ramp") o.md_ramp = std::atof(need(i));
        else if (a == "--md-dt") o.md_dt = std::atof(need(i));
        else if (a == "--md-ps") o.md_ps = std::atof(need(i));
        else if (a == "--md-friction") o.md_friction = std::atof(need(i));
        else if (a == "--md-check") o.md_check = std::atof(need(i));
        else if (a == "--md-tmax") o.md_tmax = std::atof(need(i));
        else if (a == "--md-dump") o.md_dump = need(i);
        else if (a == "--md-dump-every") o.md_dump_every = std::max(1, std::atoi(need(i)));
        else if (a == "--phase-times") o.phase_times = 1;
        else if (a == "--round16") o.round16 = 1;
        else if (a == "--g16") o.g16 = 1;
        else if (a == "--r16-only") { o.r16only = need(i); o.round16 = 1; }
        else if (a == "--load") o.load = need(i);
        else die("unknown option", a);
    }
    setup_rc_pair(o);
    return o;
}

// --rc-pair's table (from the command line or a --load checkpoint's option record)
static void setup_rc_pair(const Opts& o) {
    auto& t = rc_pair_table();
    t.clear();
    if (!o.rc_pair.empty()) {
        size_t p = 0;
        while (p < o.rc_pair.size()) {
            size_t e = o.rc_pair.find(',', p);
            if (e == std::string::npos) e = o.rc_pair.size();
            const std::string s = o.rc_pair.substr(p, e - p);
            int za = 0, zb = 0;
            double r = 0;
            if (std::sscanf(s.c_str(), "%d-%d=%lf", &za, &zb, &r) != 3 || r <= 0.5) die("bad --rc-pair entry", s);
            t[{std::min(za, zb), std::max(za, zb)}] = r;
            p = e + 1;
        }
    }
}

static ZblCfg make_zbl(const Opts& o, const std::vector<int>& zs) {
    ZblCfg zc;
    zc.S = (int)zs.size();
    zc.zs = zs;
    zc.z_c = o.z_c;
    zc.on = o.zbl != 0;
    zc.rs.assign(zc.S * zc.S, 0.0);
    for (int a = 0; a < zc.S; ++a)
        for (int b = 0; b < zc.S; ++b) zc.rs[a * zc.S + b] = 0.65 * (kCovRad[zs[a]] + kCovRad[zs[b]]);
    if (!o.rs_pair.empty()) {
        size_t p = 0;
        while (p < o.rs_pair.size()) {
            size_t e = o.rs_pair.find(',', p);
            if (e == std::string::npos) e = o.rs_pair.size();
            const std::string t = o.rs_pair.substr(p, e - p);
            int za = 0, zb = 0;
            double r = 0;
            if (std::sscanf(t.c_str(), "%d-%d=%lf", &za, &zb, &r) != 3) die("bad --rs-pair entry", t);
            const auto ia = std::find(zs.begin(), zs.end(), za), ib = std::find(zs.begin(), zs.end(), zb);
            if (ia != zs.end() && ib != zs.end()) {
                const int a = (int)(ia - zs.begin()), b = (int)(ib - zs.begin());
                zc.rs[a * zc.S + b] = zc.rs[b * zc.S + a] = r;
            }
            p = e + 1;
        }
    }
    return zc;
}

// calibration: sigma0 from A without the soft norm, mu / std of the features, RMS of layer 2's features
static void calibrate(Model<T>& m, const Dataset<T>& ds) {
    const int nfc = std::min(ds.nf, 64);
    const int sn = m.o.softnorm;
    // sigma0
    double qs = 0;
    long na = 0;
    std::vector<T> hq;
    m.o.softnorm = 0;
    for (int f0 = 0; f0 < nfc; f0 += 8) {
        const int nB = std::min(8, nfc - f0);
        std::vector<int> fr(nB);
        std::iota(fr.begin(), fr.end(), f0);
        m.load_batch(ds, m.make_seg(ds, fr.data(), nB));
        m.l1_A(false);
        m.l1_rest(false, 0);
        m.qf.down(hq, m.N);
        for (int i = 0; i < m.N; ++i) qs += (double)hq[i];
        na += m.N;
    }
    m.sigma0 = (T)std::sqrt(std::max(qs / std::max(1L, na), 1e-12));
    m.o.softnorm = sn;
    // feature mean / std
    const int Din = m.D.Din;
    std::vector<double> s1(Din, 0.0), s2(Din, 0.0);
    std::vector<T> hX;
    na = 0;
    for (int f0 = 0; f0 < nfc; f0 += 8) {
        const int nB = std::min(8, nfc - f0);
        std::vector<int> fr(nB);
        std::iota(fr.begin(), fr.end(), f0);
        m.load_batch(ds, m.make_seg(ds, fr.data(), nB));
        m.l1_A(false);
        m.l1_rest(false, 1);
        m.X.down(hX, (size_t)m.N * Din);
        for (int i = 0; i < m.N; ++i)
            for (int c = 0; c < Din; ++c) { const double x = hX[(size_t)i * Din + c]; s1[c] += x; s2[c] += x * x; }
        na += m.N;
    }
    std::vector<T> mu(Din), is(Din);
    for (int c = 0; c < Din; ++c) {
        const double mean = s1[c] / na, var = std::max(s2[c] / na - mean * mean, 1e-14);
        mu[c] = (T)mean;
        is[c] = (T)(1.0 / std::max(std::sqrt(var), 1e-7));
    }
    m.mu.up(mu); m.istd.up(is);
    if (m.o.var >= 1 && m.D.D2f > 0) {
        std::vector<double> r2(m.D.D2f, 0.0);
        std::vector<T> hm;
        na = 0;
        for (int f0 = 0; f0 < nfc; f0 += 8) {
            const int nB = std::min(8, nfc - f0);
            std::vector<int> fr(nB);
            std::iota(fr.begin(), fr.end(), f0);
            m.load_batch(ds, m.make_seg(ds, fr.data(), nB));
            m.forward();
            m.mvec.down(hm, (size_t)m.N * m.D.D2f);
            for (int i = 0; i < m.N; ++i)
                for (int c = 0; c < m.D.D2f; ++c) { const double x = hm[(size_t)i * m.D.D2f + c]; r2[c] += x * x; }
            na += m.N;
        }
        std::vector<T> i2(m.D.D2f);
        for (int c = 0; c < m.D.D2f; ++c) i2[c] = (T)(1.0 / std::max(std::sqrt(r2[c] / na), 1e-3));
        m.istd2.up(i2);
    }
    CK(cudaStreamSynchronize(m.st));
}

static std::vector<Frame> load_set(const std::string& path, const std::vector<int>& zs, const Opts& o) {
    auto fs = load_extxyz(path);
    assign_species(fs, zs);
    for (auto& f : fs) {
        f.w = 1.0;
        for (const auto& rw : o.regime_w)
            if (f.regime == rw.first) f.w = rw.second;
    }
    return fs;
}

// --tail-rc: the tail's forces and virial against central differences of its energy (positions; strain of positions and
// cell), random weights, the first frame. The parameter gradcheck cannot see a sign slip there (F enters the loss only).
static void tail_fd_check(const Frame& f0, const Opts& o, int S) {
    const int PK = S * (S + 1) / 2 * o.tail_k;
    std::mt19937_64 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> w(PK);
    for (auto& x : w) x = nd(rng);
    auto energy = [&](const Frame& f) {
        const TailGeo g = tail_frame(f, o, S);
        double e = 0.0;
        for (int i = 0; i < f.n; ++i) for (int c = 0; c < PK; ++c) e += g.E[(size_t)i * PK + c] * w[c];
        return e;
    };
    const TailGeo g = tail_frame(f0, o, S);
    const double h = 1e-5;
    double fmax = 0.0, ferr = 0.0;
    for (int i = 0; i < std::min(f0.n, 6); ++i)
        for (int a = 0; a < 3; ++a) {
            Frame fp = f0, fm = f0;
            fp.pos[3 * i + a] += h; fm.pos[3 * i + a] -= h;
            const double fd = -(energy(fp) - energy(fm)) / (2 * h);
            double an = 0.0;
            for (int c = 0; c < PK; ++c) an += g.F[(3 * (size_t)i + a) * PK + c] * w[c];
            fmax = std::max(fmax, std::fabs(fd)); ferr = std::max(ferr, std::fabs(fd - an));
        }
    double vmax = 0.0, verr = 0.0;
    const bool per = f0.pbc[0] && f0.pbc[1] && f0.pbc[2];
    if (per)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                auto strained = [&](double s) {
                    Frame f = f0;
                    for (int i = 0; i < f.n; ++i) f.pos[3 * i + a] += s * f0.pos[3 * i + b];
                    for (int t = 0; t < 3; ++t) f.cell[3 * t + a] += s * f0.cell[3 * t + b];
                    return f;
                };
                const double fd = (energy(strained(h)) - energy(strained(-h))) / (2 * h);
                double an = 0.0;
                for (int c = 0; c < PK; ++c) an += g.V[(size_t)(3 * a + b) * PK + c] * w[c];
                vmax = std::max(vmax, std::fabs(fd)); verr = std::max(verr, std::fabs(fd - an));
            }
    std::printf("tail FD check: |F| max %.3e, err %.3e; |V| max %.3e, err %.3e%s\n", fmax, ferr, vmax, verr,
                per ? "" : " (not periodic: virial skipped)");
}

// ----------------------------------------------------------------------------------------- gradient check
static int run_gradcheck(const Opts& o0) {
#ifndef LOUPT_F64
    die("--gradcheck needs the float64 build (-DLOUPT_F64)");
#endif
    Opts o = o0;
    auto all = load_extxyz(o.train);
    std::set<int> zset;
    for (auto& f : all) for (int z : f.Z) zset.insert(z);
    std::vector<int> zs(zset.begin(), zset.end());
    // 8 frames, one batch: k_sym_eps once ran 64-thread blocks counted for 256 and left eps entries >= 64 (B >= 8) unwritten; 2 frames never saw it
    const int gc_nf = std::getenv("GC_NF") ? std::max(1, std::atoi(std::getenv("GC_NF"))) : 8;
    std::vector<Frame> fs(all.begin(), all.begin() + std::min<size_t>(gc_nf, all.size()));
    assign_species(fs, zs);
    for (auto& f : fs) f.w = 1.0;
    const ZblCfg zc = make_zbl(o, zs);
    if (o.tail_rc > 0.0) tail_fd_check(fs[0], o, (int)zs.size());
    std::vector<double> e0(zs.size(), 0.0);
    Model<T> m;
    m.setup_dims(o, zs);
    m.init_params(o.seed);
    m.scale = (T)0.5;
    Dataset<T> ds;
    build_dataset(ds, fs, o, zc, e0);
    m.compute_G(ds);
    calibrate(m, ds);
    std::printf("gradcheck: %d frames, %d atoms, %d edges, %d switch edges, species %zu, params %ld\n", ds.nf, ds.Na, ds.Ne, ds.Nz,
                zs.size(), m.ntot);
    // random perturbation of the parameters so that no head starts at a special point
    {
        std::vector<T> h;
        m.p.down(h, m.ntot);
        std::mt19937_64 rng(7);
        std::normal_distribution<double> nd(0, 0.1);
        for (auto& x : h) x += (T)nd(rng);
        m.p.up(h);
    }
    // --q16: forces, virial and the parameter gradients all checked with the fold corrections on (held fixed)
    if (o.q16 >= 0.0) { m.q16_round(); m.q16_fold(); std::printf("gradcheck: --q16 fold corrections on (held fixed)\n"); }
    auto energy_of = [&](const std::vector<Frame>& fr1, double* vir = nullptr, std::vector<double>* F = nullptr) {
        Dataset<T> d1;
        build_dataset(d1, fr1, o, zc, e0);
        m.compute_G(d1);
        std::vector<int> idx(d1.nf);
        std::iota(idx.begin(), idx.end(), 0);
        m.load_batch(d1, m.make_seg(d1, idx.data(), d1.nf));
        m.forward();
        m.reverse_forces();
        std::vector<T> hE, hV, hF;
        m.Eg.down(hE, 1);
        if (vir) { m.Vg.down(hV, 9); for (int k = 0; k < 9; ++k) vir[k] = hV[k]; }
        if (F) { m.F.down(hF, 3 * (size_t)m.N); F->assign(hF.begin(), hF.end()); }
        return (double)hE[0];
    };
    // 1) forces and 2) stress on frame 0
    std::vector<Frame> f1(fs.begin(), fs.begin() + 1);
    double vir0[9];
    std::vector<double> F0;
    const double Egc0 = energy_of(f1, vir0, &F0);
    {
        const double ax[3] = {0.3, -0.5, 0.8}, an = 0.7;
        const double nn = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
        const double x = ax[0] / nn, y = ax[1] / nn, z = ax[2] / nn, cs = std::cos(an), sn = std::sin(an), oc = 1.0 - cs;
        const double Rm[9] = {cs + x * x * oc, x * y * oc - z * sn, x * z * oc + y * sn,
                              y * x * oc + z * sn, cs + y * y * oc, y * z * oc - x * sn,
                              z * x * oc - y * sn, z * y * oc + x * sn, cs + z * z * oc};
        std::vector<Frame> fr = f1;
        auto rot = [&](double* v) {
            const double a0 = v[0], a1 = v[1], a2 = v[2];
            for (int r = 0; r < 3; ++r) v[r] = Rm[3 * r] * a0 + Rm[3 * r + 1] * a1 + Rm[3 * r + 2] * a2;
        };
        for (int a = 0; a < fr[0].n; ++a) rot(fr[0].pos.data() + 3 * a);
        for (int r = 0; r < 3; ++r) rot(fr[0].cell + 3 * r);
        const double Er = energy_of(fr);
        std::printf("rotation: E %+.12e rotated %+.12e |diff| %.3e\n", Egc0, Er, std::fabs(Er - Egc0));
    }
    energy_of(f1, vir0, &F0);
    const double h = 1e-5;
    double fmax = 0, ferr = 0;
    for (int t = 0; t < 12; ++t) {
        const int a = (t * 53) % f1[0].n, c = t % 3;
        std::vector<Frame> fp = f1, fm = f1;
        fp[0].pos[3 * a + c] += h;
        fm[0].pos[3 * a + c] -= h;
        const double fd = -(energy_of(fp) - energy_of(fm)) / (2 * h);
        ferr = std::max(ferr, std::fabs(fd - F0[3 * a + c]));
        fmax = std::max(fmax, std::fabs(F0[3 * a + c]));
        std::printf("  F[%d,%d] analytic %+.10e  fd %+.10e  diff %.2e\n", a, c, F0[3 * a + c], fd, fd - F0[3 * a + c]);
    }
    std::printf("forces: max |diff| %.3e (max |F| %.3e)\n", ferr, fmax);
    double serr = 0, smax = 0;
    for (int ab = 0; ab < 9; ++ab) {
        const int a = ab / 3, b = ab % 3;
        if (b < a) continue;
        auto strained = [&](double s) {
            std::vector<Frame> q = f1;
            double eps[9] = {0};
            if (a == b) eps[3 * a + a] = s;
            else { eps[3 * a + b] = s / 2; eps[3 * b + a] = s / 2; }
            auto app = [&](double* x) {  // row vector x (I + eps)
                double y[3];
                for (int k = 0; k < 3; ++k) y[k] = x[k] + x[0] * eps[k] + x[1] * eps[3 + k] + x[2] * eps[6 + k];
                for (int k = 0; k < 3; ++k) x[k] = y[k];
            };
            for (int r = 0; r < 3; ++r) app(q[0].cell + 3 * r);
            for (int i = 0; i < q[0].n; ++i) app(&q[0].pos[3 * i]);
            q[0].vol = std::fabs(det3(q[0].cell));
            return energy_of(q);
        };
        const double fd = (strained(h) - strained(-h)) / (2 * h);
        serr = std::max(serr, std::fabs(fd - vir0[3 * a + b]));
        smax = std::max(smax, std::fabs(vir0[3 * a + b]));
        std::printf("  Vir[%d,%d] analytic %+.10e  fd %+.10e  diff %.2e\n", a, b, vir0[3 * a + b], fd, fd - vir0[3 * a + b]);
    }
    std::printf("virial: max |diff| %.3e (max |V| %.3e)\n", serr, smax);
    // 3) parameter gradients of the loss on both frames
    std::vector<int> idx(ds.nf);
    std::iota(idx.begin(), idx.end(), 0);
    typename Model<T>::LossW w{1.0, 100.0, 30.0, 1.0, 18.0, 0.7, 0.3};
    if (!o.gc_w.empty()) std::sscanf(o.gc_w.c_str(), "%lf,%lf,%lf,%lf,%lf", &w.we, &w.wf, &w.ws, &w.wei, &w.wm);
    if (!ds.has_mol) w.wm = 0;
    if (!ds.has_ei) w.wei = 0;
    std::printf("loss weights: E %g F %g S %g ei %g mol %g\n", w.we, w.wf, w.ws, w.wei, w.wm);
    m.setup_opt(0.0, 0.0, 8, 128);
    auto loss_of = [&]() {
        m.load_batch(ds, m.make_seg(ds, idx.data(), ds.nf));
        m.loss_acc.zero(1, m.st);
        m.forward();
        m.reverse_forces();
        m.loss(w);
        std::vector<double> l;
        m.loss_acc.down(l, 1);
        return l[0];
    };
    m.compute_G(ds);
    m.load_batch(ds, m.make_seg(ds, idx.data(), ds.nf));
    m.g.zero(m.ntot, m.st);
    m.loss_acc.zero(1, m.st);
    m.grads(w);
    {  // host check of the node-energy loss gradient (dl/de_node) against the device
        std::vector<T> en, bar, ref, Eg_, Er_, na_;
        std::vector<int> z, fr;
        m.enode.down(en, m.N); m.bar_en.down(bar, m.N); m.bei.down(ref, m.N);
        m.bz.down(z, m.N); m.bafr.down(fr, m.N); m.Eg.down(Eg_, m.B); m.bE.down(Er_, m.B); m.bnat.down(na_, m.B);
        const int S = m.S, Bn = m.B, Nn = m.N;
        std::vector<double> sum(Bn * S, 0.0), cnt(Bn * S, 0.0), gg(Bn * S, 0.0), hb(Nn, 0.0);
        for (int i = 0; i < Nn; ++i) { sum[fr[i] * S + z[i]] += en[i]; cnt[fr[i] * S + z[i]] += 1; }
        for (int i = 0; i < Nn; ++i) {
            const int g = fr[i];
            hb[i] = 2.0 * w.we / Bn * ((double)Eg_[g] - (double)Er_[g]) / ((double)na_[g] * na_[g]);
            if (w.wei > 0) {
                const int gs = g * S + z[i];
                const double d = (en[i] - sum[gs] / std::max(1.0, cnt[gs])) - ref[i];
                const double gr = 2.0 * (w.wei / Nn) * d;
                hb[i] += gr;
                gg[gs] += gr / std::max(1.0, cnt[gs]);
            }
        }
        if (w.wei > 0) for (int i = 0; i < Nn; ++i) hb[i] -= gg[fr[i] * S + z[i]];
        double mx = 0, mb = 0;
        for (int i = 0; i < Nn; ++i) { mx = std::max(mx, std::fabs(hb[i] - (double)bar[i])); mb = std::max(mb, std::fabs(hb[i])); }
        std::printf("node-energy loss gradient: host vs device max |diff| %.3e (max %.3e)\n", mx, mb);
    }
    std::vector<T> hg, hp;
    m.g.down(hg, m.ntot);
    m.p.down(hp, m.ntot);
    double worst = 0;
    for (const auto& s : m.slots) {
        double se = 0, sg = 0;
        for (int t = 0; t < 4; ++t) {
            const long k = s.off + (long)((t * 7919L) % s.n);
            std::vector<T> q = hp;
            const double hh = o.gc_h * std::max(1.0, std::fabs((double)hp[k]));
            q[k] = hp[k] + hh; m.p.up(q); const double lp = loss_of();
            q[k] = hp[k] - hh; m.p.up(q); const double lm = loss_of();
            const double fd = (lp - lm) / (2 * hh);
            se = std::max(se, std::fabs(fd - (double)hg[k]));
            sg = std::max(sg, std::fabs(fd));
        }
        m.p.up(hp);
        const double rel = se / std::max(sg, 1e-12);
        worst = std::max(worst, rel);
        std::printf("  %-8s max |fd| %.4e  max |diff| %.3e  rel %.2e\n", s.name.c_str(), sg, se, rel);
    }
    std::printf("parameter gradients: worst relative %.3e\n", worst);
    const bool ok = ferr <= 1e-6 * std::max(1.0, fmax) && serr <= 1e-6 * std::max(1.0, smax) && worst <= 1e-5;
    std::printf("GRADCHECK %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 2;
}

// ----------------------------------------------------------------------------------------- force-pass timing
// The trainer's own (unfused, cuBLAS) force pass on the first --train frame repeated nx x ny x nz times, random weights
// of the given shape: per step G from the edge vectors, the forward, the force and virial reverse. Edge vectors and
// the list are fixed (no positions, no rebuild, no ZBL pairs), so this is the model part of an MD step. A check first:
// the repeated system's energy per replica and replica 0's forces against the frame's own.
#if !defined(LOUPT_F64) && !defined(LOUPT_NO_TC)
// tensor-core fused pass (loupt_tc.cuh): one launch of kt_l1 for a shape. NWQ warps per block asked for (fewer where
// the block's shared memory would pass 160 KB); returns the shared memory per block. PE / PD: precision of the edge /
// dense products; ASM 1: forces assembled in the kernel (atomics into F; snd = senders), ASM 0: g_e written to g.
template <int L, int S, int PE, int PD, int ASM, int NWQ>
static size_t tc_go(int ntile, const int* ta, const int* tz, const tc::TcW& w, const int* row, const float4* vec4,
                    const float* sw, float* Eml, float* g, float* F, cudaStream_t st) {
    using Sh = tc::TcShape<L, S>;
    constexpr size_t PW = (size_t)Sh::PER_WARP_H * 2;
    constexpr int NW = (size_t)NWQ * PW <= 160 * 1024 ? NWQ : (2 * PW <= 160 * 1024 ? 2 : 1);
    const size_t smem = (size_t)NW * PW;
    if (ntile <= 0) return smem;
    static bool attr = false;
    if (!attr) {
        CK(cudaFuncSetAttribute(tc::kt_l1<L, S, NW, PE, PD, ASM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    tc::kt_l1<L, S, NW, PE, PD, ASM><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, sw, Eml, g, F);
    return smem;
}
using TcFn = size_t (*)(int, const int*, const int*, const tc::TcW&, const int*, const float4*, const float*, float*, float*,
                        float*, cudaStream_t);
static TcFn tc_pick(int L, int S, int pe, int pd, int asmb, int nw) {
#if !defined(LOUPT_ONLY_B2V) && !defined(LOUPT_ONLY_B2VT) && !defined(LOUPT_ONLY_B2VT16)
#define LOUPT_TC(LV, SV)                                                                    \
    if (L == LV && S == SV) {                                                               \
        if (pe == 3 && pd == 3 && !asmb) return tc_go<LV, SV, 3, 3, 0, 4>;                  \
        if (pe == 3 && pd == 2 && !asmb) return tc_go<LV, SV, 3, 2, 0, 4>;                  \
        if (pe == 1 && pd == 1 && !asmb) return tc_go<LV, SV, 1, 1, 0, 4>;                  \
        if (pe == 3 && pd == 3 && asmb && nw == 4) return tc_go<LV, SV, 3, 3, 1, 4>;        \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_go<LV, SV, 3, 2, 1, 4>;        \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_go<LV, SV, 3, 2, 1, 2>;        \
        if (pe == 3 && pd == 1 && asmb && nw == 4) return tc_go<LV, SV, 3, 1, 1, 4>;        \
        if (pe == 3 && pd == 1 && asmb && nw == 2) return tc_go<LV, SV, 3, 1, 1, 2>;        \
    }
    LOUPT_TC(1, 2) LOUPT_TC(2, 2) LOUPT_TC(3, 2) LOUPT_TC(1, 3) LOUPT_TC(2, 3) LOUPT_TC(3, 3)
#undef LOUPT_TC
#endif
    return nullptr;
}

template <int L, int S, int PE, int PD, int ASM, int NWQ, int K3 = 0, int PR = 0>
static size_t tc_b2s_go(int N, int ntile, const int* ta, const int* tz, const tc::TcW2s& w, const int* row, const float4* vec4,
                        const float* sw, float* Eml, tc::TcB2sBufs b, float* g, float* F, cudaStream_t st, cudaEvent_t ev1,
                        cudaEvent_t ev2, cudaEvent_t ev3) {
    using Sh = tc::TcShape<L, S>;
    constexpr int DT = Sh::DT + (K3 ? 2 : 0);
    constexpr int STG_K3_H = (DT * 4 * 32 * 2 > Sh::STG_H) ? (DT * 4 * 32 * 2) : Sh::STG_H;
    constexpr size_t PW = (size_t)(2 * Sh::G_H + STG_K3_H + 16) * 2;
    constexpr int NW = (size_t)NWQ * PW <= 158 * 1024 ? NWQ : (2 * PW <= 158 * 1024 ? 2 : 1);
    const size_t smem = (size_t)NW * PW;
    if (ntile <= 0) return smem;
    static bool attr = false;
    if (!attr) {
        CK(cudaFuncSetAttribute(tc::kt_b2s_k1<L, S, NW, PE, PD, K3, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CK(cudaFuncSetAttribute(tc::kt_b2s_k3<L, S, NW, PE, PD, ASM, K3, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    tc::kt_b2s_k1<L, S, NW, PE, PD, K3, PR><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, Eml, b);
    if (ev1) CK(cudaEventRecord(ev1, st));
    tc::kt_b2s_k2<PD><<<(ntile + 3) / 4, 128, 0, st>>>(ntile, ta, tz, w, row, vec4, sw, Eml, b);
    if (ev2) CK(cudaEventRecord(ev2, st));
    tc::kt_b2s_k2b<ASM><<<(N + 3) / 4, 128, 0, st>>>(N, w, row, vec4, b, g, F);
    if (ev3) CK(cudaEventRecord(ev3, st));
    tc::kt_b2s_k3<L, S, NW, PE, PD, ASM, K3, PR><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, b, g, F);
    return smem;
}
using TcB2sFn = size_t (*)(int, int, const int*, const int*, const tc::TcW2s&, const int*, const float4*, const float*, float*,
                           tc::TcB2sBufs, float*, float*, cudaStream_t, cudaEvent_t, cudaEvent_t, cudaEvent_t);
static TcB2sFn tc_b2s_pick(int L, int S, int K3, int PR, int pe, int pd, int asmb, int nw) {
#if !defined(LOUPT_ONLY_B2V) && !defined(LOUPT_ONLY_B2VT) && !defined(LOUPT_ONLY_B2VT16)
#define LOUPT_TC2S(LV, SV, KV, PRV)                                                                     \
    if (L == LV && S == SV && K3 == KV && PR == PRV) {                                                  \
        if (pe == 3 && pd == 2 && !asmb) return tc_b2s_go<LV, SV, 3, 2, 0, 4, KV, PRV>;                 \
        if (pe == 3 && pd == 3 && asmb && nw == 4) return tc_b2s_go<LV, SV, 3, 3, 1, 4, KV, PRV>;       \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_b2s_go<LV, SV, 3, 2, 1, 4, KV, PRV>;       \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_b2s_go<LV, SV, 3, 2, 1, 2, KV, PRV>;       \
        if (pe == 3 && pd == 1 && asmb && nw == 4) return tc_b2s_go<LV, SV, 3, 1, 1, 4, KV, PRV>;       \
        if (pe == 3 && pd == 1 && asmb && nw == 2) return tc_b2s_go<LV, SV, 3, 1, 1, 2, KV, PRV>;       \
    }
    LOUPT_TC2S(1, 2, 0, 0) LOUPT_TC2S(2, 2, 0, 0) LOUPT_TC2S(3, 2, 0, 0) LOUPT_TC2S(1, 3, 0, 0) LOUPT_TC2S(2, 3, 0, 0) LOUPT_TC2S(3, 3, 0, 0)
    LOUPT_TC2S(2, 2, 8, 0) LOUPT_TC2S(2, 3, 8, 0) LOUPT_TC2S(3, 3, 8, 0)
    LOUPT_TC2S(2, 2, 0, 16) LOUPT_TC2S(2, 3, 0, 16) LOUPT_TC2S(2, 2, 0, 32) LOUPT_TC2S(2, 3, 0, 32)
#undef LOUPT_TC2S
#endif
    return nullptr;
}

template <int L, int S, int PE, int PD, int ASM, int NWQ, int CV, int NB = 8, int PR = 0>
static size_t tc_b2v_go(int N, int ntile, const int* ta, const int* tz, const tc::TcW2v& w, const int* row, const float4* vec4,
                        const float* sw, float* Eml, tc::TcB2vBufs b, float* g, float* F, cudaStream_t st, cudaEvent_t ev1,
                        cudaEvent_t ev2, cudaEvent_t ev3) {
    constexpr size_t PW = (size_t)tc::b2v_per_warp_h<L, S, NB, PR>() * 2;
    constexpr int NW = (size_t)NWQ * PW <= 158 * 1024 ? NWQ : (2 * PW <= 158 * 1024 ? 2 : 1);
    const size_t smem = (size_t)NW * PW;
    if (ntile <= 0) return smem;
    static bool attr = false;
    if (!attr) {
        CK(cudaFuncSetAttribute(tc::kt_b2v_k1<L, S, NW, PE, PD, CV, NB, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CK(cudaFuncSetAttribute(tc::kt_b2v_k3<L, S, NW, PE, PD, ASM, CV, NB, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    tc::kt_b2v_k1<L, S, NW, PE, PD, CV, NB, PR><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, Eml, b);
    if (ev1) CK(cudaEventRecord(ev1, st));
    tc::kt_b2v_k2<PD, CV, NB><<<(ntile + 3) / 4, 128, 0, st>>>(ntile, ta, tz, w, row, vec4, sw, Eml, b);
    if (ev2) CK(cudaEventRecord(ev2, st));
    tc::kt_b2v_k2b<ASM, CV, NB><<<(N + 3) / 4, 128, 0, st>>>(N, w, row, vec4, b, g, F);
    if (ev3) CK(cudaEventRecord(ev3, st));
    tc::kt_b2v_k3<L, S, NW, PE, PD, ASM, CV, NB, PR><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, b, g, F);
    return smem;
}
using TcB2vFn = size_t (*)(int, int, const int*, const int*, const tc::TcW2v&, const int*, const float4*, const float*, float*,
                           tc::TcB2vBufs, float*, float*, cudaStream_t, cudaEvent_t, cudaEvent_t, cudaEvent_t);
static TcB2vFn tc_b2v_pick(int L, int S, int CV, int NB, int PR, int pe, int pd, int asmb, int nw) {
#if !defined(LOUPT_ONLY_B2VT) && !defined(LOUPT_ONLY_B2VT16)
#ifdef LOUPT_DEV_ONE
    if (L == 2 && S == 2 && CV == 4 && NB == 8 && PR == 0 && pe == 3 && pd == 2 && asmb && nw == 4)
        return tc_b2v_go<2, 2, 3, 2, 1, 4, 4, 8, 0>;
    if (L == 2 && S == 2 && CV == 8 && NB == 8 && PR == 0 && pe == 3 && pd == 2 && asmb && nw == 4)
        return tc_b2v_go<2, 2, 3, 2, 1, 4, 8, 8, 0>;
#else
#define LOUPT_TC2V(LV, SV, CVV)                                                                            \
    if (L == LV && S == SV && CV == CVV && NB == 8 && PR == 0) {                                           \
        if (pe == 3 && pd == 2 && !asmb) return tc_b2v_go<LV, SV, 3, 2, 0, 4, CVV, 8, 0>;                  \
        if (pe == 3 && pd == 3 && asmb && nw == 4) return tc_b2v_go<LV, SV, 3, 3, 1, 4, CVV, 8, 0>;        \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_b2v_go<LV, SV, 3, 2, 1, 4, CVV, 8, 0>;        \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_b2v_go<LV, SV, 3, 2, 1, 2, CVV, 8, 0>;        \
        if (pe == 3 && pd == 1 && asmb && nw == 4) return tc_b2v_go<LV, SV, 3, 1, 1, 4, CVV, 8, 0>;        \
        if (pe == 3 && pd == 1 && asmb && nw == 2) return tc_b2v_go<LV, SV, 3, 1, 1, 2, CVV, 8, 0>;        \
    }
    LOUPT_TC2V(1, 2, 4) LOUPT_TC2V(1, 2, 8) LOUPT_TC2V(1, 3, 4) LOUPT_TC2V(1, 3, 8)
    LOUPT_TC2V(2, 2, 4) LOUPT_TC2V(2, 2, 8) LOUPT_TC2V(2, 3, 4) LOUPT_TC2V(2, 3, 8)
#undef LOUPT_TC2V
#define LOUPT_TC2V_NB4(SV, CVV)                                                                            \
    if (L == 2 && S == SV && CV == CVV && NB == 4 && PR == 0) {                                            \
        if (pe == 3 && pd == 2 && !asmb) return tc_b2v_go<2, SV, 3, 2, 0, 4, CVV, 4, 0>;                   \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_b2v_go<2, SV, 3, 2, 1, 4, CVV, 4, 0>;         \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_b2v_go<2, SV, 3, 2, 1, 2, CVV, 4, 0>;         \
    }
    LOUPT_TC2V_NB4(2, 4) LOUPT_TC2V_NB4(2, 8) LOUPT_TC2V_NB4(3, 4) LOUPT_TC2V_NB4(3, 8)
#undef LOUPT_TC2V_NB4
#define LOUPT_TC2V_P1(SV, CVV, NBV)                                                                        \
    if (L == 2 && S == SV && CV == CVV && NB == NBV && PR == 16) {                                         \
        if (pe == 3 && pd == 2 && !asmb) return tc_b2v_go<2, SV, 3, 2, 0, 2, CVV, NBV, 16>;                \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_b2v_go<2, SV, 3, 2, 1, 4, CVV, NBV, 16>;      \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_b2v_go<2, SV, 3, 2, 1, 2, CVV, NBV, 16>;      \
    }
    LOUPT_TC2V_P1(2, 4, 8) LOUPT_TC2V_P1(2, 8, 8) LOUPT_TC2V_P1(3, 4, 8) LOUPT_TC2V_P1(3, 8, 8)
    LOUPT_TC2V_P1(3, 8, 4)
#undef LOUPT_TC2V_P1
#endif
#endif
    return nullptr;
}

template <int L, int S, int PE, int PD, int ASM, int NWQ, int CV, int NB, int NB2>
static size_t tc_b2vt_go(int N, int ntile, const int* ta, const int* tz, const tc::TcW2vt& w, const int* row, const float4* vec4,
                         const float* sw, float* Eml, tc::TcB2vtBufs b, float* g, float* F, cudaStream_t st, cudaEvent_t ev1,
                         cudaEvent_t ev2, cudaEvent_t ev3) {
    using Sh = tc::TcShape<L, S, NB>;
    constexpr size_t PW = (size_t)Sh::PER_WARP_H * 2;
    constexpr int NW = (size_t)NWQ * PW <= 158 * 1024 ? NWQ : (2 * PW <= 158 * 1024 ? 2 : 1);
    const size_t smem = (size_t)NW * PW;
    constexpr int NW2 = (CV == 4) ? 2 : 1;
    const size_t smem2 = tc::b2vt_k2_smem<CV, NB2, NW2>();
    if (ntile <= 0) return std::max(smem, smem2);
    static bool attr = false;
    if (!attr) {
        CK(cudaFuncSetAttribute(tc::kt_b2vt_k1<L, S, NW, PE, PD, CV, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CK(cudaFuncSetAttribute(tc::kt_b2vt_k2<PE, PD, CV, NB2, NW2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2));
        CK(cudaFuncSetAttribute(tc::kt_b2vt_k3<L, S, NW, PE, PD, CV, ASM, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    tc::kt_b2vt_k1<L, S, NW, PE, PD, CV, NB><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, Eml, b);
    if (ev1) CK(cudaEventRecord(ev1, st));
    tc::kt_b2vt_k2<PE, PD, CV, NB2, NW2><<<(ntile + NW2 - 1) / NW2, NW2 * 32, smem2, st>>>(ntile, ta, tz, w, row, vec4, sw, Eml, b);
    if (ev2) CK(cudaEventRecord(ev2, st));
    constexpr int M2 = 4 * CV;
    tc::kt_b2vt_k2b<CV, NB2, ASM><<<((long)N * M2 + 127) / 128, 128, 0, st>>>(N, w, row, vec4, g, F, b);
    if (ev3) CK(cudaEventRecord(ev3, st));
    tc::kt_b2vt_k3<L, S, NW, PE, PD, CV, ASM, NB><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, g, F, b);
    return std::max(smem, smem2);
}
using TcB2vtFn = size_t (*)(int, int, const int*, const int*, const tc::TcW2vt&, const int*, const float4*, const float*, float*,
                            tc::TcB2vtBufs, float*, float*, cudaStream_t, cudaEvent_t, cudaEvent_t, cudaEvent_t);
static TcB2vtFn tc_b2vt_pick(int L, int S, int CV, int NB, int NB2, int pe, int pd, int asmb, int nw) {
#if !defined(LOUPT_ONLY_B2V) && !defined(LOUPT_ONLY_B2VT16)
#define LOUPT_TC2VT(LV, SV, CVV, NBV, NB2V)                                                                     \
    if (L == LV && S == SV && CV == CVV && NB == NBV && NB2 == NB2V) {                                          \
        if (pe == 3 && pd == 2 && !asmb) return tc_b2vt_go<LV, SV, 3, 2, 0, 4, CVV, NBV, NB2V>;                 \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_b2vt_go<LV, SV, 3, 2, 1, 4, CVV, NBV, NB2V>;       \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_b2vt_go<LV, SV, 3, 2, 1, 2, CVV, NBV, NB2V>;       \
    }
    LOUPT_TC2VT(2, 2, 4, 8, 4) LOUPT_TC2VT(2, 2, 4, 8, 2) LOUPT_TC2VT(2, 2, 8, 8, 4)
    LOUPT_TC2VT(2, 3, 4, 8, 4) LOUPT_TC2VT(2, 3, 4, 8, 2) LOUPT_TC2VT(2, 3, 4, 4, 4)
    LOUPT_TC2VT(2, 3, 8, 8, 4) LOUPT_TC2VT(2, 3, 8, 4, 4)
    LOUPT_TC2VT(1, 2, 4, 8, 4) LOUPT_TC2VT(1, 3, 4, 8, 4)
#undef LOUPT_TC2VT
#endif
    return nullptr;
}

template <int L, int S, int PE, int PD, int ASM, int NWQ, int CV, int NB, int NB2, int PR>
static size_t tc_b2vt16_go(int N, int ntile, const int* ta, const int* tz, const tc::TcW2vt16& w,
                           const int* row1, const float4* vec4_1, const int* row, const float4* vec4,
                           const float* sw, float* Eml, tc::TcB2vt16Bufs b, float* g, float* F, cudaStream_t st,
                           cudaEvent_t ev1, cudaEvent_t ev2) {
    constexpr size_t PW = (size_t)tc::b2vt16_per_warp_h<L, S, NB, PR>() * 2;
    constexpr int NW = (size_t)NWQ * PW <= 158 * 1024 ? NWQ : (2 * PW <= 158 * 1024 ? 2 : 1);
    const size_t smem = (size_t)NW * PW;
    constexpr int NW2 = 1;
    const size_t smem2 = tc::b2vt16_k2_smem<CV, NB2, NW2>();
    if (ntile <= 0) return std::max(smem, smem2);
    static bool attr = false;
    if (!attr) {
        CK(cudaFuncSetAttribute(tc::kt_b2vt16_k1<L, S, NW, PE, PD, CV, NB, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CK(cudaFuncSetAttribute(tc::kt_b2vt16_k2<PE, PD, CV, NB2, NW2, ASM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2));
        CK(cudaFuncSetAttribute(tc::kt_b2vt16_k3<L, S, NW, PE, PD, CV, ASM, NB, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    tc::kt_b2vt16_k1<L, S, NW, PE, PD, CV, NB, PR><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row1, vec4_1, Eml, b);
    CK(cudaMemsetAsync(b.dMb, 0, (size_t)N * 4 * CV * sizeof(float), st));
    if (ev1) CK(cudaEventRecord(ev1, st));
    tc::kt_b2vt16_k2<PE, PD, CV, NB2, NW2, ASM><<<(ntile + NW2 - 1) / NW2, NW2 * 32, smem2, st>>>(ntile, ta, tz, w, row, vec4, sw, Eml, b, g, F);
    if (ev2) CK(cudaEventRecord(ev2, st));
    tc::kt_b2vt16_k3<L, S, NW, PE, PD, CV, ASM, NB, PR><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row1, vec4_1, g, F, b);
    return std::max(smem, smem2);
}
using TcB2vt16Fn = size_t (*)(int, int, const int*, const int*, const tc::TcW2vt16&, const int*, const float4*, const int*, const float4*,
                              const float*, float*, tc::TcB2vt16Bufs, float*, float*, cudaStream_t, cudaEvent_t, cudaEvent_t);
static TcB2vt16Fn tc_b2vt16_pick(int L, int S, int CV, int NB, int NB2, int PR, int pe, int pd, int asmb, int nw) {
#if !defined(LOUPT_ONLY_B2V) && !defined(LOUPT_ONLY_B2VT)
#define LOUPT_TC2VT16(SV, CVV, NBV, NB2V, PRV)                                                                            \
    if (L == 2 && S == SV && CV == CVV && NB == NBV && NB2 == NB2V && PR == PRV) {                                        \
        if (pe == 3 && pd == 2 && !asmb) return tc_b2vt16_go<2, SV, 3, 2, 0, 2, CVV, NBV, NB2V, PRV>;                     \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_b2vt16_go<2, SV, 3, 2, 1, 4, CVV, NBV, NB2V, PRV>;           \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_b2vt16_go<2, SV, 3, 2, 1, 2, CVV, NBV, NB2V, PRV>;           \
    }
#ifdef LOUPT_DEV_ONE
    if (L == 2 && S == 2 && CV == 4 && NB == 8 && NB2 == 4 && PR == 0 && pe == 3 && pd == 2 && asmb && nw == 2)
        return tc_b2vt16_go<2, 2, 3, 2, 1, 2, 4, 8, 4, 0>;
    if (L == 2 && S == 2 && CV == 4 && NB == 8 && NB2 == 4 && PR == 8 && pe == 3 && pd == 2 && asmb && nw == 2)
        return tc_b2vt16_go<2, 2, 3, 2, 1, 2, 4, 8, 4, 8>;
#else
    LOUPT_TC2VT16(2, 4, 8, 4, 8) LOUPT_TC2VT16(2, 4, 8, 2, 8) LOUPT_TC2VT16(2, 4, 4, 2, 8) LOUPT_TC2VT16(2, 8, 8, 4, 8)
    LOUPT_TC2VT16(3, 4, 8, 4, 8) LOUPT_TC2VT16(3, 4, 4, 4, 8) LOUPT_TC2VT16(3, 4, 4, 2, 8)
    LOUPT_TC2VT16(3, 8, 8, 4, 8) LOUPT_TC2VT16(3, 8, 4, 4, 8)
    LOUPT_TC2VT16(2, 4, 8, 4, 0) LOUPT_TC2VT16(3, 4, 8, 4, 0) LOUPT_TC2VT16(3, 4, 4, 4, 0)
#endif
#undef LOUPT_TC2VT16
#endif
    return nullptr;
}

template <int L, int S, int PE, int PD, int ASM, int NWQ, int CM, int CV, int NB, int NB2>
static size_t tc_b2p_go(int N, int ntile, const int* ta, const int* tz, const tc::TcW2p& w, const int* row, const float4* vec4,
                        const float* sw, float* Eml, tc::TcB2pBufs b, float* g, float* F, cudaStream_t st, cudaEvent_t ev1,
                        cudaEvent_t ev2) {
    using Sh = tc::TcShape<L, S, NB>;
    constexpr size_t PW = (size_t)Sh::PER_WARP_H * 2;
    constexpr int NW = (size_t)NWQ * PW <= 158 * 1024 ? NWQ : (2 * PW <= 158 * 1024 ? 2 : 1);
    const size_t smem = (size_t)NW * PW;
    if (ntile <= 0) return smem;
    static bool attr = false;
    if (!attr) {
        CK(cudaFuncSetAttribute(tc::kt_b2p_k1<L, S, NW, PE, PD, CM, CV, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CK(cudaFuncSetAttribute(tc::kt_b2p_k3<L, S, NW, PE, PD, CM, CV, ASM, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    tc::kt_b2p_k1<L, S, NW, PE, PD, CM, CV, NB><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, Eml, b);
    if (ev1) CK(cudaEventRecord(ev1, st));
    tc::kt_b2p_k2<CM, CV, NB2, ASM><<<(N * 8 + 127) / 128, 128, 0, st>>>(N, w, row, vec4, sw, Eml, g, F, b);
    if (ev2) CK(cudaEventRecord(ev2, st));
    tc::kt_b2p_k3<L, S, NW, PE, PD, CM, CV, ASM, NB><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, sw, g, F, b);
    return smem;
}
using TcB2pFn = size_t (*)(int, int, const int*, const int*, const tc::TcW2p&, const int*, const float4*, const float*, float*,
                           tc::TcB2pBufs, float*, float*, cudaStream_t, cudaEvent_t, cudaEvent_t);
static TcB2pFn tc_b2p_pick(int L, int S, int CM, int CV, int NB, int NB2, int pe, int pd, int asmb, int nw) {
#if !defined(LOUPT_ONLY_B2V) && !defined(LOUPT_ONLY_B2VT) && !defined(LOUPT_ONLY_B2VT16)
#define LOUPT_TC2P(LV, SV, CMV, CVV, NBV, NB2V)                                                                    \
    if (L == LV && S == SV && CM == CMV && CV == CVV && NB == NBV && NB2 == NB2V) {                                \
        if (pe == 3 && pd == 2 && !asmb) return tc_b2p_go<LV, SV, 3, 2, 0, 4, CMV, CVV, NBV, NB2V>;                \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_b2p_go<LV, SV, 3, 2, 1, 4, CMV, CVV, NBV, NB2V>;      \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_b2p_go<LV, SV, 3, 2, 1, 2, CMV, CVV, NBV, NB2V>;      \
    }
    LOUPT_TC2P(2, 2, 16, 8, 8, 4) LOUPT_TC2P(2, 3, 16, 8, 8, 4) LOUPT_TC2P(2, 3, 16, 8, 4, 4)
    LOUPT_TC2P(2, 3, 8, 8, 8, 4)
#undef LOUPT_TC2P
#endif
    return nullptr;
}

template <int L, int S, int PE, int PD, int ASM, int NWQ>
static size_t tc_b2e_go(int N, int ntile, const int* ta, const int* tz, const int* /*zsp*/, const tc::TcW2e& w, const int* row,
                        const float4* vec4, const float* sw, float* Eml, tc::TcB2eBufs b, float* g, float* F, cudaStream_t st,
                        cudaEvent_t ev1, cudaEvent_t ev2) {
    using Sh = tc::TcShape<L, S>;
    constexpr size_t PW = (size_t)Sh::PER_WARP_H * 2;
    constexpr int NW = (size_t)NWQ * PW <= 158 * 1024 ? NWQ : (2 * PW <= 158 * 1024 ? 2 : 1);
    const size_t smem = (size_t)NW * PW;
    constexpr int NW2 = tc::B2eK2Smem<L>::NW2;
    const size_t smem2 = tc::B2eK2Smem<L>::TOTAL_B;
    if (ntile <= 0) return std::max(smem, smem2);
    static bool attr = false;
    if (!attr) {
        CK(cudaFuncSetAttribute(tc::kt_b2e_k1<L, S, NW, PE, PD>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CK(cudaFuncSetAttribute(tc::kt_b2e_k2<L, PD, ASM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2));
        CK(cudaFuncSetAttribute(tc::kt_b2e_k3<L, S, NW, PE, PD, ASM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    CK(cudaMemsetAsync(b.dXmb, 0, (size_t)N * tc::kCmE * sizeof(float), st));
    tc::kt_b2e_k1<L, S, NW, PE, PD><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, Eml, b);
    if (ev1) CK(cudaEventRecord(ev1, st));
    tc::kt_b2e_k2<L, PD, ASM><<<ntile, NW2 * 32, smem2, st>>>(ntile, ta, tz, w, row, vec4, sw, Eml, b, g, F);
    if (ev2) CK(cudaEventRecord(ev2, st));
    tc::kt_b2e_k3<L, S, NW, PE, PD, ASM><<<(ntile + NW - 1) / NW, NW * 32, smem, st>>>(ntile, ta, tz, w, row, vec4, b, g, F);
    return std::max(smem, smem2);
}
using TcB2eFn = size_t (*)(int, int, const int*, const int*, const int*, const tc::TcW2e&, const int*, const float4*, const float*, float*,
                           tc::TcB2eBufs, float*, float*, cudaStream_t, cudaEvent_t, cudaEvent_t);
static TcB2eFn tc_b2e_pick(int L, int S, int pe, int pd, int asmb, int nw) {
#if !defined(LOUPT_ONLY_B2V) && !defined(LOUPT_ONLY_B2VT) && !defined(LOUPT_ONLY_B2VT16)
#define LOUPT_TC2E(LV, SV)                                                                     \
    if (L == LV && S == SV) {                                                                  \
        if (pe == 3 && pd == 2 && !asmb) return tc_b2e_go<LV, SV, 3, 2, 0, 4>;                 \
        if (pe == 3 && pd == 3 && asmb && nw == 4) return tc_b2e_go<LV, SV, 3, 3, 1, 4>;       \
        if (pe == 3 && pd == 2 && asmb && nw == 4) return tc_b2e_go<LV, SV, 3, 2, 1, 4>;       \
        if (pe == 3 && pd == 2 && asmb && nw == 2) return tc_b2e_go<LV, SV, 3, 2, 1, 2>;       \
        if (pe == 3 && pd == 1 && asmb && nw == 4) return tc_b2e_go<LV, SV, 3, 1, 1, 4>;       \
        if (pe == 3 && pd == 1 && asmb && nw == 2) return tc_b2e_go<LV, SV, 3, 1, 1, 2>;       \
    }
    LOUPT_TC2E(1, 2) LOUPT_TC2E(2, 2) LOUPT_TC2E(3, 2) LOUPT_TC2E(1, 3) LOUPT_TC2E(2, 3) LOUPT_TC2E(3, 3)
#undef LOUPT_TC2E
#endif
    return nullptr;
}

int g_v16_l2h = 0, g_v16_k3g = 0, g_v16_k3p = 0;  // see loupt_v16_go.cuh
int g_v16_ch = 0, g_v16_one = 0;  // LOUPT_V16_CH / LOUPT_V16_ONE (bench; see loupt_v16_go.cuh)
int g_v16_sb = 0;                  // LOUPT_V16_SB (bench, with CH at PD 2)
int g_v16_sb_env = 0;              // LOUPT_V16_SB was set: an SB no instance has is refused (v16_check_inst)
int g_v16_fuse0 = 0;               // LOUPT_V16_FUSE0=1 (bench, E4): k0b fused into the tail-table sweep (kt_v16_k0b_tail)
int g_v16_pair = 0;                // LOUPT_V16_PAIR (bench, with SB): k3's edge-paired binary16 contraction (OPT & 8192)
int g_v16_diet = 0;                // S-G width diets on the one-layer K3 fold (1 H 16, 6 C 8 K2 4, 15 + K3 4 H 16); lmax 1: 1, 6, 7 = C 8 K2 4 H 16
#include "loupt_v16_go.cuh"
int g_v16_shell = 0, g_v16_shell_es = 0;  // LOUPT_V16_SHELL=1 + --rc-ang (bench, A4): see loupt_v16_go.cuh
// LOUPT_V16_SHELL_K="U:LPA" (U 2 / 4, LPA 8 / 4): the batched shell sweeps kt_v16_shell_f2 / b2 (0: shell_f / _b(n));
// LOUPT_V16_SHELL_VEC=1: on the stored float4 shell list (g_v16_vecS) instead of its index list
int g_v16_shell_u = 0, g_v16_shell_lpa = 8, g_v16_shell_vec = 0;
const float4* g_v16_vecS = nullptr;
tc::V16Il g_v16_ilS = {nullptr, nullptr, nullptr};
const int* g_v16_rowS = nullptr;
tc::V16Il g_v16_il0 = {nullptr, nullptr, nullptr}, g_v16_il1 = {nullptr, nullptr, nullptr}, g_v16_il2 = {nullptr, nullptr, nullptr};  // bench index lists (bits 24-26)
#ifdef LOUPT_V16_SPLIT
#define LOUPT_V16_DECL(p) TcV16Fn tc_v16_pick_p##p(int, int, int, int, int, int, int, int);
LOUPT_V16_DECL(0) LOUPT_V16_DECL(1) LOUPT_V16_DECL(2) LOUPT_V16_DECL(3)
LOUPT_V16_DECL(4) LOUPT_V16_DECL(5) LOUPT_V16_DECL(6) LOUPT_V16_DECL(7)
#undef LOUPT_V16_DECL
static TcV16Fn tc_v16_pick(int L, int S, int C0, int CV, int NB, int NB0, int nw, int NB2) {
    static TcV16Fn (*const parts[])(int, int, int, int, int, int, int, int) = {
        tc_v16_pick_p0, tc_v16_pick_p1, tc_v16_pick_p2, tc_v16_pick_p3,
        tc_v16_pick_p4, tc_v16_pick_p5, tc_v16_pick_p6, tc_v16_pick_p7};
    static_assert(sizeof(parts) / sizeof(parts[0]) == kV16Parts, "kV16Parts");
    for (auto p : parts)
        if (TcV16Fn f = p(L, S, C0, CV, NB, NB0, nw, NB2)) return f;
    return nullptr;
}
#else
template <int... P>
static TcV16Fn tc_v16_pick_all(std::integer_sequence<int, P...>, int L, int S, int C0, int CV, int NB, int NB0, int nw, int NB2) {
    TcV16Fn f = nullptr;
    ((f = f ? f : tc_v16_pick_impl<P>(L, S, C0, CV, NB, NB0, nw, NB2)), ...);
    return f;
}
static TcV16Fn tc_v16_pick(int L, int S, int C0, int CV, int NB, int NB0, int nw, int NB2) {
    return tc_v16_pick_all(std::make_integer_sequence<int, kV16Parts>{}, L, S, C0, CV, NB, NB0, nw, NB2);
}
#endif
#endif

// --load: a checkpoint's scale, sigma0, e0, mu / istd (/ istd2) and parameters (after calibrate, which it overrides)
static void load_checkpoint(Model<T>& m, const Opts& o, const std::vector<int>& zs, std::vector<double>* e0_out = nullptr) {
    FILE* fp = std::fopen(o.load.c_str(), "rb");
    if (!fp) die("cannot open --load", o.load);
    char tok[128];
    struct FSlot { std::string name; long off; int rows, cols; };
    std::vector<FSlot> fslots;
    if (std::fscanf(fp, "%127s", tok) != 1 || std::strcmp(tok, "LOUPT1") != 0) die("bad checkpoint header", o.load);
    while (std::fscanf(fp, "%127s", tok) == 1) {
        if (std::strcmp(tok, "scale") == 0) { double v; if (std::fscanf(fp, "%lf", &v) == 1) m.scale = (T)v; }
        else if (std::strcmp(tok, "sigma0") == 0) { double v; if (std::fscanf(fp, "%lf", &v) == 1) m.sigma0 = (T)v; }
        else if (std::strcmp(tok, "e0") == 0) {
            std::vector<T> he0(zs.size());
            if (e0_out) e0_out->assign(zs.size(), 0.0);
            for (size_t k = 0; k < zs.size(); ++k) {
                double v;
                if (std::fscanf(fp, "%lf", &v) != 1) die("bad e0", o.load);
                he0[k] = (T)v;
                if (e0_out) (*e0_out)[k] = v;
            }
            m.e0z.up(he0);
        } else if (std::strcmp(tok, "slots") == 0) {
            int ns = 0; if (std::fscanf(fp, "%d", &ns) != 1) die("bad slots", o.load);
            for (int k = 0; k < ns; ++k) {
                char sn[64]; long off; int r, c;
                if (std::fscanf(fp, "%63s %ld %d %d", sn, &off, &r, &c) != 4) die("bad slot", o.load);
                fslots.push_back(FSlot{sn, off, r, c});
            }
        } else if (std::strcmp(tok, "mu") == 0) {
            std::vector<T> h(m.D.Din);
            for (int k = 0; k < m.D.Din; ++k) { double v; if (std::fscanf(fp, "%lf", &v) != 1) die("bad mu", o.load); h[k] = (T)v; }
            m.mu.up(h);
        } else if (std::strcmp(tok, "istd") == 0) {
            std::vector<T> h(m.D.Din);
            for (int k = 0; k < m.D.Din; ++k) { double v; if (std::fscanf(fp, "%lf", &v) != 1) die("bad istd", o.load); h[k] = (T)v; }
            m.istd.up(h);
        } else if (std::strcmp(tok, "istd2") == 0) {
            // one line, the saving model's D2f values (none for a one-layer checkpoint): parse what is there
            std::string line;
            for (int ch; (ch = std::fgetc(fp)) != EOF && ch != '\n';) line.push_back((char)ch);
            std::vector<T> h;
            const char* s = line.c_str();
            for (char* e = nullptr;; s = e) { const double v = std::strtod(s, &e); if (e == s) break; h.push_back((T)v); }
            if (m.D.D2f && (int)h.size() == m.D.D2f) m.istd2.up(h);
            else if ((int)h.size() != m.D.D2f) std::printf("  --load: istd2 has %zu values, the model %d: kept the model's\n", h.size(), m.D.D2f);
        } else if (std::strcmp(tok, "params") == 0) {
            long np = 0; if (std::fscanf(fp, "%ld", &np) != 1) die("bad param count", o.load);
            std::vector<double> hf(np);
            for (long k = 0; k < np; ++k) if (std::fscanf(fp, "%lf", &hf[k]) != 1) die("bad param", o.load);
            if (np == m.ntot) {
                std::vector<T> hp(hf.begin(), hf.end());
                m.p.up(hp);
            } else {
                // a checkpoint of another layout (a one-layer model into the bench's V model, whose one-layer pass zeroes
                // layer 2's head): copy the slots that match by name and shape, keep the model's for the rest
                if (fslots.empty() || o.bench.empty()) die("param count mismatch", o.load);
                std::vector<T> hp(m.ntot);
                CK(cudaMemcpy(hp.data(), m.p.p, sizeof(T) * m.ntot, cudaMemcpyDeviceToHost));
                std::string got, kept;
                for (const auto& ms : m.slots) {
                    const FSlot* f = nullptr;
                    for (const auto& fs : fslots) if (fs.name == ms.name) f = &fs;
                    if (f && f->rows == ms.rows && f->cols == ms.cols && f->off + ms.n <= np) {
                        for (long k = 0; k < ms.n; ++k) hp[ms.off + k] = (T)hf[f->off + k];
                        got += " " + ms.name;
                    } else {
                        kept += " " + ms.name;
                    }
                }
                m.p.up(hp);
                std::printf("  --load by slot (%ld params in the file, %ld in the model): loaded%s; model's own:%s\n", np, m.ntot,
                            got.c_str(), kept.c_str());
            }
            break;
        } else {
            int ch;
            while ((ch = std::fgetc(fp)) != EOF && ch != '\n') {}
        }
    }
    std::fclose(fp);
    std::printf("  loaded %s (%ld params)\n", o.load.c_str(), m.ntot);
}

static int run_bench(const Opts& o) {
    if (o.rr > 0 && !((std::getenv("LOUPT_WS") && std::atoi(std::getenv("LOUPT_WS")) != 0) && o.rr == 4 && o.nb <= 12))
        die("--bench: the engines have no --rad-rank layer 1 yet");
    auto all = load_extxyz(o.train);
    std::set<int> zset;
    for (auto& f : all) for (int z : f.Z) zset.insert(z);
    std::vector<int> zs(zset.begin(), zset.end());
    std::vector<Frame> one(all.begin(), all.begin() + 1);
    assign_species(one, zs);
    one[0].has_mol = false; one[0].has_ei = false; one[0].w = 1.0;
    int rep[3] = {1, 1, 1};
    if (std::sscanf(o.bench.c_str(), "%d,%d,%d", &rep[0], &rep[1], &rep[2]) != 3 || rep[0] < 1 || rep[1] < 1 || rep[2] < 1)
        die("--bench takes nx,ny,nz", o.bench);
    const int nc = rep[0] * rep[1] * rep[2];
    const EdgeList L0 = build_edges(one[0], o.rc);
    std::vector<Frame> big(1);
    std::vector<EdgeList> bl(1);
    replicate(one[0], L0, rep, big[0], bl[0]);
    big[0].w = 1.0;
    const ZblCfg zc = make_zbl(o, zs);
    std::vector<double> e0(zs.size(), 0.0);
    Model<T> m;
    m.setup_dims(o, zs);
    m.init_params(o.seed);
    m.scale = (T)1;
    m.dup = 1;
    Dataset<T> ds, d1;
    EdgeList Ltb;  // --tail-rc: the tail list of the replicated system, by replication
    if (o.tail_rc > 0.0) {
        Frame gtb;
        replicate(one[0], build_edges(one[0], o.tail_rc), rep, gtb, Ltb);
    }
    const bool ws_only = std::getenv("LOUPT_WS") && std::atoi(std::getenv("LOUPT_WS")) != 0;
    build_dataset(d1, one, o, zc, e0);
    const int ws_lite_env = std::getenv("LOUPT_WS_LITE") ? std::atoi(std::getenv("LOUPT_WS_LITE")) : 1;
    const bool ws_lite = ws_only && (ws_lite_env != 0) && !o.load.empty() && (d1.Nz == 0) && bl[0].sc.empty();
    if (!ws_lite) {
        if (o.tail_rc > 0.0) g_tail_pre = &Ltb;
        build_dataset(ds, big, o, zc, e0, &bl);
        g_tail_pre = nullptr;
        m.compute_G(ds);
    }
    m.compute_G(d1);
    calibrate(m, ws_lite ? d1 : ds);
    if (!o.load.empty()) load_checkpoint(m, o, zs);  // the check then runs on trained weights
    if (o.q16 >= 0.0) {  // --q16: the reference is the model as trained (rounded direct matrices, fold corrections)
        m.q16_round(); m.q16_fold();
        std::printf("--q16: trainer reference on the rounded weights and folds\n");
    }
    const int N = ws_lite ? big[0].n : ds.Na;
    const int Ne_b = ws_lite ? (int)bl[0].rcv.size() : ds.Ne;
    const int Nz_b = ws_lite ? 0 : ds.Nz;
    std::printf("bench: %d atoms (%d x %d x %d of %d), %d edges (%.2f per atom), %d switch edges; rc %.2f lmax %d C %d K2 %d K3 %d H %d "
                "layer2 %s; params %ld\n",
                N, rep[0], rep[1], rep[2], one[0].n, Ne_b, (double)Ne_b / N, Nz_b, o.rc, o.L, o.C, o.K2, m.D.K3, o.H,
                o.var == 1 ? "S" : (o.var == 2 ? "E" : "none"), m.ntot);
    int z0 = 0;
    // check: the frame alone, then the repeated system
    m.load_batch(d1, m.make_seg(d1, &z0, 1));
    m.forward(); m.reverse_forces();
    std::vector<T> hE1, hF1, hEb, hFb, hFz1, hsw1, hez1;
    m.Eg.down(hE1, 1); m.F.down(hF1, 3 * (size_t)one[0].n);
    if (ws_lite) {
        m.bFz.down(hFz1, 3 * (size_t)one[0].n);
        m.bsw.down(hsw1, (size_t)one[0].n);
        m.bez.down(hez1, (size_t)one[0].n);
        std::printf("check: E frame %.6f (ws-lite: tiled %d replicas from unit cell, 0 GB ds VRAM)\n", (double)hE1[0], nc);
    } else {
        m.load_batch(ds, m.make_seg(ds, &z0, 1));
        m.forward(); m.reverse_forces();
        m.Eg.down(hEb, 1); m.F.down(hFb, 3 * (size_t)one[0].n);
        double fd = 0, fm = 0;
        for (size_t k = 0; k < hF1.size(); ++k) { fd = std::max(fd, std::fabs((double)hF1[k] - (double)hFb[k])); fm = std::max(fm, std::fabs((double)hF1[k])); }
        std::printf("check: E frame %.6f, E repeated / %d %.6f; replica 0 forces max |diff| %.3e (max |F| %.3e)\n", (double)hE1[0], nc,
                    (double)hEb[0] / nc, fd, fm);
    }
    // timing
    auto step_G = [&]() { m.edge_G(0, m.bG.p); };  // with layer 0 (--l0): its features and G's feature columns
    if (!ws_only) {
        for (int w = 0; w < 5; ++w) { step_G(); m.forward(); m.reverse_forces(); }
        CK(cudaStreamSynchronize(m.st));
    }
    cudaEvent_t ev[4];
    for (auto& e : ev) CK(cudaEventCreate(&e));
    std::vector<double> tg, tf, tr, tt;
    const auto t0 = Clock::now();
    while (!ws_only && o.bench_steps > 0 && ((int)tt.size() < o.bench_steps || secs(t0) < 3.0)) {
        CK(cudaEventRecord(ev[0], m.st));
        step_G();
        CK(cudaEventRecord(ev[1], m.st));
        m.forward();
        CK(cudaEventRecord(ev[2], m.st));
        m.reverse_forces();
        CK(cudaEventRecord(ev[3], m.st));
        CK(cudaEventSynchronize(ev[3]));
        float a, b, c;
        CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b, ev[1], ev[2])); CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
        tg.push_back(a); tf.push_back(b); tr.push_back(c); tt.push_back(a + b + c);
    }
    CK(cudaGetLastError());
    auto med = [](std::vector<double> v) -> double {  // median of the second half (sustained); 0 when untimed
        if (v.empty()) return 0.0;
        v.erase(v.begin(), v.begin() + v.size() / 2);
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double ns = 1e6 / N;  // ms per step -> ns per atom-step
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    std::printf("force pass: %.3f ns/atom-step (G %.3f, forward %.3f, reverse %.3f); %zu steps in %.1f s; device memory used %.2f GB\n",
                med(tt) * ns, med(tg) * ns, med(tf) * ns, med(tr) * ns, tt.size(), secs(t0), (double)(tot - fr) / 1e9);
    // fused force pass (one-layer students): checked against the unfused pass on the same weights, then timed
    double f_ns = -1, f_k = -1, f_ferr = -1, f_eerr = -1;
#if !defined(LOUPT_F64) && (!defined(LOUPT_NO_TC) || defined(LOUPT_ENABLE_WS))
    if (const char* ews = std::getenv("LOUPT_WS"); ews && std::atoi(ews) != 0) {
        const bool two_l = (o.var == 3), b2p = (o.var == 5), b2r = (o.var == 7);
        const bool use_two_l_l1 = two_l || b2r;
        const bool l0dir = (o.l0dir != 0);
        const bool l0quad = (o.l0quad != 0);
        const bool l0sb = (o.l0sweepb > 0);
        const bool l0vec = (o.l0vec > 0);
        const bool has_k0p = l0dir || l0vec;
        const int c0nl = l0sb ? o.l0mlpc : 0;
        const int cv0 = l0vec ? o.l0vec : 0;
        const int l0s2_n = (l0sb && c0nl == 2) ? 1 : 0;
        const bool l0sb_same_rc1 = l0sb && (std::fabs(o.r0b - m.o.rc1) < 1e-6);
        const int S = m.S, C0 = l0sb ? 1 : m.D.c0, Sp = o.l0cs ? 0 : S, Fc = Sp + C0, nb = m.nbe(), nb0 = m.D.nb0;
        const int nb2 = (b2p || b2r) ? o.nb2 : (two_l ? m.D2.nb : 0);
        const int C = o.C, K2 = o.K2, K3 = m.D.K3, H = o.H, Din = m.D.Din, Cm = o.Cm, Cv = o.Cv, Cq = o.Cq, H2 = o.H2, D2f = (two_l || (b2r && H2 > 0)) ? m.D.D2f : 0;
        const int SNc = Fc * nb;
        const bool b2p_ok_dims = b2p && (((Cm == 1 || Cm == 2 || Cm == 4) && Cv == 0) || (Cm == 2 && Cv == 1)) && nb2 >= 1 && nb2 <= kMaxNB;
        const bool b2v_tl = two_l && (o.b2v_terms == "tl");
        const bool b2v_ok_dims = two_l && Cm == 4 && (H2 == 8 || H2 == 16) && nb2 == 2 &&
                                 ((Cv == 2 && o.b2v_terms == "dtlg") || ((Cv == 1 || Cv == 2) && b2v_tl));
        const bool b2r_ext_dims = (Cm == 2 && Cv == 1) || (Cm == 4 && Cv == 2);
        const bool b2r_has_ext_rx = (o.l2_rv > 0 || o.l2_rq > 0 || o.l2_skip > 0 || o.b2r_efg > 0 || o.b2r_t3 > 0);
        const bool b2r_h2_ok = (H2 == 0 || H2 == 8 || H2 == 16 || (H2 == 32 && o.b2r_x != 0 && b2r_has_ext_rx));
        const bool b2r_new_efg = b2r && Cq == 0 && o.b2r_efg > 0 && o.b2r_x != 0 && (H2 == 0 || H2 == 16 || H2 == 32) &&
                                 ((Cm == 2 && Cv == 2) || (Cm == 4 && Cv == 1 && o.b2r_efg == 1));
        const bool b2r_ok_dims = b2r && (((Cm == 2 && (Cv == 0 || Cv == 1)) || (Cm == 4 && (Cv == 0 || Cv == 2)) || b2r_new_efg) &&
                                 (Cq == 0 || (Cq == 1 && b2r_ext_dims && (o.L == 2 || o.l1_eqgate > 0))) &&
                                 ((!o.b2r_sp && !o.b2r_x && !o.b2r_vr) || b2r_ext_dims || b2r_new_efg) &&
                                 (!o.b2r_dq || (Cq == 1 && b2r_ext_dims && (o.L == 2 || o.l1_eqgate > 0))) &&
                                 b2r_h2_ok && nb2 >= 1 && nb2 <= kMaxNB);
        const bool l0sb_ok = l0sb && m.D.l0only_mlp && !m.D.l0dip && o.l0mlp == 16 &&
                             (o.l0mlpc == 1 || o.l0mlpc == 2) && o.l0vec == o.l0mlpc &&
                             nb0 == 4 && m.D.nbb == 4 && !l0dir && !l0quad && !o.l0cs &&
                             o.r0b <= o.r0 + 1e-6 && (o.var == 0 || o.l0mlpc == 1);
        const bool ok_l1 = (o.L == 1 && K3 == 0 && nb == 4 &&
                            (C0 == 0 || (nb0 >= 1 && nb0 <= kMaxNB0 && !m.D.l0dip && ((Sp == S && C0 == 1) || (Sp == 0 && C0 == 4)))) &&
                            ((C == 16 && K2 == 8 && H == 32) || (C == 8 && K2 == 4 && H == 16) || (o.l1_gram == 1 && C == 8 && K2 == 6 && H == 16)) &&
                            (o.var == 0 || b2v_ok_dims || b2r_ok_dims || (b2p && Cm == 1 && Cv == 0 && nb2 >= 1 && nb2 <= kMaxNB)));
        const bool l2_tc_sp = (Sp == S && (S == 2 || S == 3) && (C0 == 0 || (C0 == 1 && nb0 >= 1 && nb0 <= kMaxNB0 && !m.D.l0dip)));
        const int tc_diet = std::getenv("LOUPT_WS_TC_DIET") ? std::atoi(std::getenv("LOUPT_WS_TC_DIET")) : 1;
        const bool nb_ok_l2 = (nb == 4) || (nb == 8 && Sp == 2 && C0 == 0 && !o.basis_r2 && (two_l || b2r) && !l0vec);
        const bool ok_l2_c4 = (o.L == 2 && nb_ok_l2 && m.D.n3 == 3 &&
                               (((o.var == 0 || b2p_ok_dims || b2v_ok_dims || b2r_ok_dims) && C == 16 && K2 == 8 && K3 == 8 && H == 32 &&
                                 ((Sp == 0 && C0 == 4 && nb0 >= 1 && nb0 <= kMaxNB0 && !m.D.l0dip) || l2_tc_sp)) ||
                                ((o.var == 0 || b2p_ok_dims || b2v_ok_dims || b2r_ok_dims) && C == 8 && K2 == 4 && K3 == 4 && H == 16 &&
                                 ((Sp == 0 && C0 == 4 && nb0 >= 1 && nb0 <= kMaxNB0 && !m.D.l0dip) || (tc_diet && l2_tc_sp)))));
        const bool ok_l2_b2v = (o.L == 2 && (b2v_ok_dims || b2r_ok_dims || (b2p_ok_dims && !ok_l2_c4)) && !ok_l2_c4 &&
                                K3 == 4 && m.D.n3 == 3 && nb == 4 && C == 8 && K2 == 4 && H == 16 &&
                                Sp == S && (C0 == 0 || (C0 == 1 && nb0 >= 1 && nb0 <= kMaxNB0 && !m.D.l0dip)));
        const bool b2r_wave10_ok = b2r && (ok_l2_c4 || ok_l1) && (b2r_ext_dims || b2r_new_efg) && !l0vec && o.b2r_x != 0 && (H2 == 0 || H2 == 16 || H2 == 32) && o.l2_rv <= 4 && ((o.L == 2 || o.l1_eqgate > 0) ? o.l2_rq <= 3 : o.l2_rq == 0);
        const bool b2v_wave10_ok = two_l && (ok_l2_c4 || ok_l1) && b2v_tl && Cv == 1 && !l0vec && o.l2_rv <= 4;
        const bool eqgate_ok = (o.l1_eqgate == 1) && (ok_l2_c4 || ok_l1) && (two_l || b2r) && !l0vec && Cv > 0 && (two_l || b2r_ext_dims || b2r_new_efg);
        const int b2r_ct_v = b2r ? b2r_ct(Cm, Cv, Cq, o.b2r_efg) : 0;
        const bool b2r_efg_ok = (o.b2r_efg == 1 || o.b2r_efg == 2) && b2r && Cq == 0 && b2r_wave10_ok && (b2r_ct_v == 1 || b2r_ct_v == 2);
        const bool l1_gram_ok = (o.l1_gram == 1) && !l0vec && (two_l || b2r) &&
                                ((ok_l1 && !b2p) || (ok_l2_c4 && C == 16 && K2 == 8 && K3 == 8 && H == 32 && Sp == S && (C0 == 0 || C0 == 1)));
        if (o.softnorm != 0 || o.ron > 0.0 || o.pblock || !o.hub.empty() || !o.k3g.empty() || o.qk_dim > 0 || o.b2v_bilin > 0 ||
            ((o.l2_rv > 0 || o.l2_rq > 0) && !(b2r_wave10_ok || (b2v_wave10_ok && o.l2_rq == 0))) ||
            (o.l2_skip > 0 && !((b2r_wave10_ok && (H2 == 16 || H2 == 32)) || b2v_wave10_ok)) ||
            (o.l1_gram > 0 && !l1_gram_ok) || (o.l1_eqgate > 0 && !eqgate_ok) || (o.b2r_efg > 0 && !b2r_efg_ok) ||
            (o.b2r_sp == 2 && !(b2r && (b2r_ext_dims || b2r_new_efg))) || (o.b2r_t3 > 0 && !b2r_wave10_ok) ||
            (Cq > 0 && !(b2r && Cq == 1 && (ok_l2_c4 || (ok_l1 && o.l1_eqgate > 0)) && !l0vec)) ||
            ((o.l0mlp > 0 || o.l0sweepb > 0) && !l0sb_ok) ||
            (l0vec && !((o.l0vec == 1 || (l0sb_ok && o.l0vec == 2)) && !l0dir && C0 == 1 && Sp == S && (ok_l1 || ok_l2_c4))) ||
            (l0quad && !(C0 == 1 && Sp == S && (ok_l1 || ok_l2_c4))) ||
            (o.rr != 0 && !(o.rr == 4 && o.nb <= 12 && !l0vec && !l0sb)) ||
            (S != 2 && S != 3) || (!ok_l1 && !ok_l2_b2v && !ok_l2_c4))
            die("LOUPT_WS=1: unsupported model shape");
        if (o.load.empty() && m.iWt >= 0) {
            std::vector<T> hz; m.p.down(hz, m.ntot);
            bool zero = true;
            for (long k = 0; k < m.slots[m.iWt].n; ++k) zero = zero && hz[m.slots[m.iWt].off + k] == (T)0;
            if (zero) {
                std::mt19937_64 rng(o.seed + 977); std::normal_distribution<double> nd(0.0, 5.0);
                for (long k = 0; k < m.slots[m.iWt].n; ++k) hz[m.slots[m.iWt].off + k] = (T)nd(rng);
                m.p.up(hz);
            }
        }
        std::vector<T> Fref, Eref, hp, hmu, histd, histd2;
        if (ws_lite) {
            const int n1 = one[0].n;
            Fref.resize(3 * (size_t)N);
            for (int c = 0; c < nc; ++c)
                std::copy(hF1.begin(), hF1.end(), Fref.begin() + 3 * (size_t)c * n1);
            Eref = { (T)((double)hE1[0] * nc) };
        } else {
            m.forward(); m.reverse_forces();
            m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
        }
        m.p.down(hp, m.ntot); m.mu.down(hmu, (size_t)Din); m.istd.down(histd, (size_t)Din);
        if (two_l || (b2r && H2 > 0)) m.istd2.down(histd2, (size_t)D2f);

        // Build host-folded flat FP32 weights
        const int np1 = (o.l1_gram ? K2 : 2 * K2) + (o.L == 2 ? 2 * K3 : 0);
        const int np2 = o.L == 2 ? ((o.l1_gram ? K2 : 2 * K2) + 2 * K3) : 0;
        const int Crv = (o.l2_rv > 0) ? o.l2_rv : Cv;
        const int Crq = (o.l2_rq > 0) ? o.l2_rq : Cq;
        const bool b2r_use_vr = b2r && (o.b2r_vr || o.l2_rv > 0) && Cv > 0;
        const bool b2r_use_qr = b2r && ((o.b2r_vr && Cq > 0) || o.l2_rq > 0);
        const int c1v_cols = use_two_l_l1 ? 4 : (b2p && Cv > 0 ? Cv : 1);
        const int b2r_npol_v = (b2r && H2 == 0) ? b2r_npol(Cm, Cv, Cq, o.b2r_x, o.b2r_dq, o.l2_rv, o.l2_rq, o.b2r_efg, o.b2r_t3) : 1;
        std::vector<float> hC1_0((size_t)S * SNc * C), hC1F_1((size_t)S * SNc * np1), hC1F_2((size_t)S * SNc * std::max(np2, 1), 0.0f);
        std::vector<float> hC1V((size_t)S * SNc * c1v_cols, 0.0f), hC1V_tc((size_t)S * SNc * 6, 0.0f), hC1Vr2((size_t)S * SNc * 2, 0.0f);
        std::vector<float> hC1Q((size_t)S * SNc, 0.0f), hC1Qr((size_t)S * SNc, 0.0f), hC1Qr2((size_t)S * SNc * 2, 0.0f), hC1Q6((size_t)S * SNc * 6, 0.0f), hC1Ev((size_t)S * SNc * 4, 0.0f), hC1Eq((size_t)S * SNc * 2, 0.0f), hW1((size_t)Din * H), hAl((size_t)S * H);
        std::vector<float> hW3((size_t)(H + std::max(D2f, 1)) * std::max(H2, 1), 0.0f);
        std::vector<float> hU2lin_tl((size_t)S * 9, 0.0f);
        std::vector<float> hWpol((size_t)H * b2r_npol_v, 0.0f);
        std::vector<float> hWx_pad((size_t)4 * H, 0.0f), hBx_pad((size_t)S * 4, 0.0f);
        std::vector<float> hW0s((size_t)std::max(C0, 1) * S * std::max(nb0, 1), 0.0f);
        std::vector<float> hW0s_sh((size_t)std::max(C0, 1) * S * std::max(nb0, 1), 0.0f);
        std::vector<float> hW0d((size_t)std::max(C0, 1) * S * std::max(nb0, 1), 0.0f);
        std::vector<float> hW0qd((size_t)std::max(C0, 1) * S * std::max(nb0, 1), 0.0f);
        std::vector<float> hW0b((size_t)std::max(C0, 1) * S, 0.0f);
        const int fv1_v = (o.L >= 2) ? 2 : 1;
        const int n_vch = cv0 + l0s2_n;
        std::vector<float> hC1v_0((size_t)(l0vec ? n_vch * S * nb * C : 1), 0.0f);
        std::vector<float> hC1vF_1((size_t)(l0vec ? (cv0 * fv1_v + l0s2_n) * S * nb * np1 : 1), 0.0f);
        std::vector<float> hC1vF_2((size_t)((l0vec && o.L == 2) ? n_vch * S * nb * np2 : 1), 0.0f);
        std::vector<float> hC1vV((size_t)(l0vec ? S * fv1_v * nb * 4 : 1), 0.0f);
        {
            std::vector<float> c1_eff[3];
            auto get_c1 = [&](int l) -> const float* {
                if (!l0sb) return hp.data() + m.slots[m.iC1[l]].off;
                c1_eff[l].assign((size_t)S * SNc * C, 0.0f);
                const float* cs  = hp.data() + m.slots[m.iC1[l]].off;
                const float* cnl = hp.data() + m.slots[m.iC1nl[l]].off;
                const int spn = Sp * nb;
                for (int zi = 0; zi < S; ++zi) {
                    std::copy(cs + (size_t)zi * spn * C, cs + (size_t)(zi + 1) * spn * C,
                              c1_eff[l].data() + (size_t)zi * SNc * C);
                    // Slot S holds channel 0 of C1nl[l] (channel 1, if c0nl==2, goes into C1v chunk cv0!)
                    std::copy(cnl + (size_t)(zi * c0nl) * nb * C, cnl + (size_t)(zi * c0nl + 1) * nb * C,
                              c1_eff[l].data() + ((size_t)zi * SNc + spn) * C);
                }
                return c1_eff[l].data();
            };
            const float* c10 = get_c1(0);
            std::copy(c10, c10 + (size_t)S * SNc * C, hC1_0.begin());
            const float* c11 = get_c1(1);
            const float* wp1 = hp.data() + m.slots[m.iWp[1]].off;
            for (int zi = 0; zi < S; ++zi)
                for (int sn = 0; sn < SNc; ++sn)
                    for (int k = 0; k < np1; ++k) {
                        double s = 0.0;
                        for (int c = 0; c < C; ++c) s += (double)c11[((size_t)zi * SNc + sn) * C + c] * wp1[(size_t)k * C + c];
                        hC1F_1[((size_t)zi * SNc + sn) * np1 + k] = (float)s;
                    }
            if (o.L == 2) {
                const float* c12 = get_c1(2);
                const float* wp2 = hp.data() + m.slots[m.iWp[2]].off;
                for (int zi = 0; zi < S; ++zi)
                    for (int sn = 0; sn < SNc; ++sn)
                        for (int k = 0; k < np2; ++k) {
                            double s = 0.0;
                            for (int c = 0; c < C; ++c) s += (double)c12[((size_t)zi * SNc + sn) * C + c] * wp2[(size_t)k * C + c];
                            hC1F_2[((size_t)zi * SNc + sn) * np2 + k] = (float)s;
                        }
            }
            if (two_l) {
                const float* wvs = hp.data() + m.slots[m.iWvs].off;
                const float* wvr = hp.data() + m.slots[m.iWvr].off;
                for (int zi = 0; zi < S; ++zi)
                    for (int sn = 0; sn < SNc; ++sn) {
                        for (int q = 0; q < Cv; ++q) {
                            double ss = 0.0;
                            const float* ws_r = wvs + (size_t)q * C;
                            for (int c = 0; c < C; ++c) ss += (double)c11[((size_t)zi * SNc + sn) * C + c] * ws_r[c];
                            hC1V[((size_t)zi * SNc + sn) * 4 + q]    = (float)ss;
                            hC1V_tc[((size_t)zi * SNc + sn) * 6 + q] = (float)ss;
                        }
                        for (int q = 0; q < Crv; ++q) {
                            double sr = 0.0;
                            const float* wr_r = wvr + (size_t)q * C;
                            for (int c = 0; c < C; ++c) sr += (double)c11[((size_t)zi * SNc + sn) * C + c] * wr_r[c];
                            hC1V_tc[((size_t)zi * SNc + sn) * 6 + 2 + q] = (float)sr;
                            if (q < 2) hC1V[((size_t)zi * SNc + sn) * 4 + 2 + q] = (float)sr;
                            else       hC1Vr2[((size_t)zi * SNc + sn) * 2 + (q - 2)] = (float)sr;
                        }
                    }
                const float* w3 = hp.data() + m.slots[m.iW3].off;
                const int Wtot = H + D2f;
                if (b2v_tl) {
                    const bool ext_rv = (Cv == 1 && (o.l2_rv > 0 || o.l2_skip > 0));
                    const int d2_act = ext_rv ? 9 : (4 + 2 * Cv);
                    hW3.assign((size_t)(H + d2_act) * H2, 0.0f);
                    for (int h = 0; h < H2; ++h) {
                        for (int d = 0; d < H; ++d) hW3[(size_t)d * H2 + h] = w3[(size_t)h * Wtot + d];
                        for (int c = 0; c < 4; ++c) hW3[(size_t)(H + c) * H2 + h] = w3[(size_t)h * Wtot + H + c] * histd2[c];
                        for (int k = 0; k < Cv; ++k) {
                            const int s_vd1 = 4 + Cv + k, s_d11 = 4 + 3 * Cv + k;
                            hW3[(size_t)(H + 4 + k) * H2 + h]      = w3[(size_t)h * Wtot + H + s_vd1] * histd2[s_vd1];
                            hW3[(size_t)(H + 4 + Cv + k) * H2 + h] = w3[(size_t)h * Wtot + H + s_d11] * histd2[s_d11];
                        }
                        if (ext_rv) {
                            for (int a = 1; a < Crv; ++a) {
                                const int s_va = 4 + 6 * Cv + 2 * (a - 1);
                                hW3[(size_t)(H + 5 + a) * H2 + h] = w3[(size_t)h * Wtot + H + s_va] * histd2[s_va];
                            }
                        }
                    }
                    if (ext_rv && o.l2_skip) {
                        const float* u2l = hp.data() + m.slots[m.iu2lin].off;
                        for (int zi = 0; zi < S; ++zi) {
                            for (int c = 0; c < 4; ++c) hU2lin_tl[zi * 9 + c] = u2l[(size_t)zi * D2f + c];
                            hU2lin_tl[zi * 9 + 4] = u2l[(size_t)zi * D2f + 5];
                            hU2lin_tl[zi * 9 + 5] = u2l[(size_t)zi * D2f + 7];
                            for (int a = 1; a < Crv; ++a)
                                hU2lin_tl[zi * 9 + 5 + a] = u2l[(size_t)zi * D2f + 10 + 2 * (a - 1)];
                        }
                    }
                } else {
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < Wtot; ++d)
                            hW3[(size_t)d * H2 + h] = w3[(size_t)h * Wtot + d] * (d < H ? 1.0f : histd2[d - H]);
                }
            } else if (b2r) {
                if (Cv > 0) {
                    const float* wvs = hp.data() + m.slots[m.iWvs].off;
                    const float* wvr = b2r_use_vr ? (hp.data() + m.slots[m.iWvr].off) : nullptr;
                    for (int zi = 0; zi < S; ++zi)
                        for (int sn = 0; sn < SNc; ++sn) {
                            for (int q = 0; q < Cv; ++q) {
                                const float* ws_r = wvs + (size_t)q * C;
                                double ss = 0.0;
                                for (int c = 0; c < C; ++c) ss += (double)c11[((size_t)zi * SNc + sn) * C + c] * ws_r[c];
                                hC1V[((size_t)zi * SNc + sn) * 4 + q]    = (float)ss;
                                hC1V_tc[((size_t)zi * SNc + sn) * 6 + q] = (float)ss;
                            }
                            if (wvr) {
                                for (int q = 0; q < Crv; ++q) {
                                    const float* wr_r = wvr + (size_t)q * C;
                                    double sr = 0.0;
                                    for (int c = 0; c < C; ++c) sr += (double)c11[((size_t)zi * SNc + sn) * C + c] * wr_r[c];
                                    hC1V_tc[((size_t)zi * SNc + sn) * 6 + 2 + q] = (float)sr;
                                    if (q < 2) hC1V[((size_t)zi * SNc + sn) * 4 + 2 + q] = (float)sr;
                                    else       hC1Vr2[((size_t)zi * SNc + sn) * 2 + (q - 2)] = (float)sr;
                                }
                            }
                        }
                }
                if ((Cq == 1 || b2r_use_qr) && o.L == 2) {
                    const float* c12 = get_c1(2);
                    const float* wqs = (Cq == 1) ? (hp.data() + m.slots[m.iWqs].off) : nullptr;
                    const float* wqr = b2r_use_qr ? (hp.data() + m.slots[m.iWqr].off) : nullptr;
                    for (int zi = 0; zi < S; ++zi)
                        for (int sn = 0; sn < SNc; ++sn) {
                            if (wqs) {
                                double ss = 0.0;
                                for (int c = 0; c < C; ++c) ss += (double)c12[((size_t)zi * SNc + sn) * C + c] * wqs[c];
                                hC1Q[(size_t)zi * SNc + sn] = (float)ss;
                                hC1Q6[((size_t)zi * SNc + sn) * 6 + 0] = (float)ss;
                            }
                            if (wqr) {
                                for (int q = 0; q < Crq; ++q) {
                                    const float* rq_r = wqr + (size_t)q * C;
                                    double sr = 0.0;
                                    for (int c = 0; c < C; ++c) sr += (double)c12[((size_t)zi * SNc + sn) * C + c] * rq_r[c];
                                    hC1Q6[((size_t)zi * SNc + sn) * 6 + 1 + q] = (float)sr;
                                    if (q == 0) hC1Qr[(size_t)zi * SNc + sn] = (float)sr;
                                    else        hC1Qr2[((size_t)zi * SNc + sn) * 2 + (q - 1)] = (float)sr;
                                }
                            }
                        }
                }
                const float* wx = hp.data() + m.slots[m.iWx].off;
                const float* bx = hp.data() + m.slots[m.ibx].off;
                for (int c = 0; c < Cm; ++c)
                    for (int h = 0; h < H; ++h) hWx_pad[(size_t)c * H + h] = wx[(size_t)c * H + h];
                for (int zi = 0; zi < S; ++zi)
                    for (int c = 0; c < Cm; ++c) hBx_pad[(size_t)zi * 4 + c] = bx[(size_t)zi * Cm + c];
                if (H2 > 0) {
                    const float* w3 = hp.data() + m.slots[m.iW3].off;
                    const int Wtot = H + D2f;
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < Wtot; ++d)
                            hW3[(size_t)d * H2 + h] = w3[(size_t)h * Wtot + d] * (d < H ? 1.0f : histd2[d - H]);
                } else {
                    const float* wpol = hp.data() + m.slots[m.iWpol].off;
                    for (int p = 0; p < b2r_npol_v; ++p)
                        for (int hh = 0; hh < H; ++hh) hWpol[(size_t)hh * b2r_npol_v + p] = wpol[(size_t)p * H + hh];
                }
            } else if (b2p && Cv > 0) {
                const float* wvs = hp.data() + m.slots[m.iWvs].off;
                for (int zi = 0; zi < S; ++zi)
                    for (int sn = 0; sn < SNc; ++sn)
                        for (int q = 0; q < Cv; ++q) {
                            const float* wr = wvs + (size_t)q * C;
                            double s = 0.0;
                            for (int c = 0; c < C; ++c) s += (double)c11[((size_t)zi * SNc + sn) * C + c] * wr[c];
                            hC1V[((size_t)zi * SNc + sn) * Cv + q] = (float)s;
                        }
            }
            if (o.l1_eqgate > 0) {
                const float* wev = hp.data() + m.slots[m.iWev].off;
                for (int zi = 0; zi < S; ++zi)
                    for (int sn = 0; sn < SNc; ++sn)
                        for (int q = 0; q < 4; ++q) {
                            const float* wr = wev + (size_t)q * C;
                            double s = 0.0;
                            for (int c = 0; c < C; ++c) s += (double)c11[((size_t)zi * SNc + sn) * C + c] * wr[c];
                            hC1Ev[((size_t)zi * SNc + sn) * 4 + q] = (float)s;
                        }
                if (o.L == 2) {
                    const float* c12 = get_c1(2);
                    const float* weq = hp.data() + m.slots[m.iWeq].off;
                    for (int zi = 0; zi < S; ++zi)
                        for (int sn = 0; sn < SNc; ++sn)
                            for (int q = 0; q < 2; ++q) {
                                const float* wr = weq + (size_t)q * C;
                                double s = 0.0;
                                for (int c = 0; c < C; ++c) s += (double)c12[((size_t)zi * SNc + sn) * C + c] * wr[c];
                                hC1Eq[((size_t)zi * SNc + sn) * 2 + q] = (float)s;
                                hC1Q6[((size_t)zi * SNc + sn) * 6 + 4 + q] = (float)s;
                            }
                }
            }
            const float* w1 = hp.data() + m.slots[m.iW1].off;
            const float* al = hp.data() + m.slots[m.ial].off;
            for (int d = 0; d < Din; ++d)
                for (int h = 0; h < H; ++h) hW1[(size_t)d * H + h] = w1[(size_t)h * Din + d] * histd[d];
            for (int zi = 0; zi < S; ++zi)
                for (int h = 0; h < H; ++h) {
                    double s = al[(size_t)zi * H + h];
                    for (int d = 0; d < Din; ++d) s -= (double)hW1[(size_t)d * H + h] * hmu[d];
                    hAl[(size_t)zi * H + h] = (float)s;
                }
            if (C0 > 0 && !l0sb) {
                const float* wl0 = hp.data() + m.slots[m.iWl0].off;
                const int Fw = m.D.Fw, off_q = m.D.Fw - m.D.Fq - m.D.Fd - m.D.Fqd, off_d = m.D.Fw - m.D.Fd - m.D.Fqd, off_qd = m.D.Fw - m.D.Fqd;
                for (int c = 0; c < C0; ++c)
                    for (int s = 0; s < S; ++s) {
                        for (int n = 0; n < nb0; ++n) {
                            hW0s[(c * S + s) * nb0 + n] = (float)(kL0Q * (double)wl0[(size_t)c * Fw + off_q + s * nb0 + n]);
                            if (m.D.l0r2)
                                hW0s_sh[(c * S + s) * nb0 + n] = (float)(kL0Q * (double)wl0[(size_t)c * Fw + off_q + (S + s) * nb0 + n]);
                            if (l0dir)
                                hW0d[(c * S + s) * nb0 + n] = (float)(kL0P * (double)wl0[(size_t)c * Fw + off_d + s * nb0 + n]);
                            if (l0quad)
                                hW0qd[(c * S + s) * nb0 + n] = (float)(kL0Q2 * (double)wl0[(size_t)c * Fw + off_qd + s * nb0 + n]);
                        }
                        if (off_q) hW0b[c * S + s] = wl0[(size_t)c * Fw + s];
                    }
            }
            if (l0vec) {
                if (!l0sb) {
                    const float* wl0v = hp.data() + m.slots[m.iWl0v].off;
                    for (int s = 0; s < S; ++s)
                        for (int n = 0; n < nb0; ++n)
                            hW0d[s * nb0 + n] = (float)(kL0P * (double)wl0v[s * nb0 + n]);
                }
                const float* c1v0 = hp.data() + m.slots[m.iC1v[0]].off;
                for (int v = 0; v < cv0; ++v)
                    for (int zi = 0; zi < S; ++zi)
                        std::copy(c1v0 + (size_t)(zi * cv0 + v) * nb * C,
                                  c1v0 + (size_t)(zi * cv0 + v + 1) * nb * C,
                                  hC1v_0.data() + ((size_t)v * S + zi) * nb * C);
                if (l0s2_n) {
                    const float* cnl0 = hp.data() + m.slots[m.iC1nl[0]].off;
                    for (int zi = 0; zi < S; ++zi)
                        std::copy(cnl0 + (size_t)(zi * c0nl + 1) * nb * C,
                                  cnl0 + (size_t)(zi * c0nl + 2) * nb * C,
                                  hC1v_0.data() + ((size_t)cv0 * S + zi) * nb * C);
                }
                const float* c1v1 = hp.data() + m.slots[m.iC1v[1]].off;
                const float* wp1 = hp.data() + m.slots[m.iWp[1]].off;
                const int Fv1 = fv1_v * cv0;
                for (int v = 0; v < cv0; ++v)
                    for (int zi = 0; zi < S; ++zi)
                        for (int blk = 0; blk < fv1_v; ++blk)
                            for (int n = 0; n < nb; ++n) {
                                const size_t r_tr  = (size_t)(zi * Fv1 + blk * cv0 + v) * nb + n;
                                const size_t r_dst = (((size_t)v * S + zi) * fv1_v + blk) * nb + n;
                                for (int k = 0; k < np1; ++k) {
                                    double s = 0.0;
                                    for (int c = 0; c < C; ++c) s += (double)c1v1[r_tr * C + c] * wp1[(size_t)k * C + c];
                                    hC1vF_1[r_dst * np1 + k] = (float)s;
                                }
                            }
                if (l0s2_n) {
                    const float* cnl1 = hp.data() + m.slots[m.iC1nl[1]].off;
                    for (int zi = 0; zi < S; ++zi)
                        for (int n = 0; n < nb; ++n) {
                            const size_t r_tr  = (size_t)(zi * c0nl + 1) * nb + n;
                            const size_t r_dst = ((size_t)cv0 * S * fv1_v + zi) * nb + n;
                            for (int k = 0; k < np1; ++k) {
                                double s = 0.0;
                                for (int c = 0; c < C; ++c) s += (double)cnl1[r_tr * C + c] * wp1[(size_t)k * C + c];
                                hC1vF_1[r_dst * np1 + k] = (float)s;
                            }
                        }
                }
                if (o.L == 2) {
                    const float* c1v2 = hp.data() + m.slots[m.iC1v[2]].off;
                    const float* wp2 = hp.data() + m.slots[m.iWp[2]].off;
                    for (int v = 0; v < cv0; ++v)
                        for (int zi = 0; zi < S; ++zi)
                            for (int n = 0; n < nb; ++n) {
                                const size_t r_tr  = (size_t)(zi * cv0 + v) * nb + n;
                                const size_t r_dst = ((size_t)v * S + zi) * nb + n;
                                for (int k = 0; k < np2; ++k) {
                                    double s = 0.0;
                                    for (int c = 0; c < C; ++c) s += (double)c1v2[r_tr * C + c] * wp2[(size_t)k * C + c];
                                    hC1vF_2[r_dst * np2 + k] = (float)s;
                                }
                            }
                    if (l0s2_n) {
                        const float* cnl2 = hp.data() + m.slots[m.iC1nl[2]].off;
                        for (int zi = 0; zi < S; ++zi)
                            for (int n = 0; n < nb; ++n) {
                                const size_t r_tr  = (size_t)(zi * c0nl + 1) * nb + n;
                                const size_t r_dst = ((size_t)cv0 * S + zi) * nb + n;
                                for (int k = 0; k < np2; ++k) {
                                    double s = 0.0;
                                    for (int c = 0; c < C; ++c) s += (double)cnl2[r_tr * C + c] * wp2[(size_t)k * C + c];
                                    hC1vF_2[r_dst * np2 + k] = (float)s;
                                }
                            }
                    }
                }
                if (two_l) {
                    const float* wvs = hp.data() + m.slots[m.iWvs].off;
                    const float* wvr = hp.data() + m.slots[m.iWvr].off;
                    for (int zi = 0; zi < S; ++zi)
                        for (int r = 0; r < fv1_v * nb; ++r)
                            for (int q = 0; q < Cv; ++q) {
                                double ss = 0.0, sr = 0.0;
                                for (int c = 0; c < C; ++c) {
                                    const double cv = (double)c1v1[((size_t)zi * fv1_v * nb + r) * C + c];
                                    ss += cv * wvs[(size_t)q * C + c];
                                    sr += cv * wvr[(size_t)q * C + c];
                                }
                                hC1vV[((size_t)zi * fv1_v * nb + r) * 4 + q]     = (float)ss;
                                hC1vV[((size_t)zi * fv1_v * nb + r) * 4 + 2 + q] = (float)sr;
                            }
                } else if ((b2r || b2p) && Cv > 0) {
                    const float* wvs = hp.data() + m.slots[m.iWvs].off;
                    for (int zi = 0; zi < S; ++zi)
                        for (int r = 0; r < fv1_v * nb; ++r)
                            for (int q = 0; q < Cv; ++q) {
                                double ss = 0.0;
                                for (int c = 0; c < C; ++c)
                                    ss += (double)c1v1[((size_t)zi * fv1_v * nb + r) * C + c] * wvs[(size_t)q * C + c];
                                hC1vV[((size_t)zi * fv1_v * nb + r) * 4 + q] = (float)ss;
                            }
                }
            }
        }
        Buf<float> dC1_0, dC1F_1, dC1F_2, dC1V, dC1Vr2, dC1Q, dC1Qr, dC1Qr2, dC1Ev, dC1Eq, dW1, dAl, dW3, dU2lin_tl, dW0s, dW0b, dWpol, dWx_pad, dBx_pad, dWvt_pad, dWvl_pad;
        Buf<float> dC1v_0, dC1vF_1, dC1vF_2, dC1vV;
        dC1_0.up(hC1_0); dC1F_1.up(hC1F_1); dC1F_2.up(hC1F_2); dC1V.up(hC1V);
        if ((two_l || b2r_use_vr) && Crv > 2) dC1Vr2.up(hC1Vr2);
        if (b2v_wave10_ok && o.l2_skip) dU2lin_tl.up(hU2lin_tl);
        if (b2r && Cq == 1 && o.L == 2) dC1Q.up(hC1Q);
        if (b2r_use_qr && o.L == 2) { dC1Qr.up(hC1Qr); if (Crq > 1) dC1Qr2.up(hC1Qr2); }
        if (o.l1_eqgate > 0) { dC1Ev.up(hC1Ev); if (o.L == 2) dC1Eq.up(hC1Eq); }
        if (l0vec) { dC1v_0.up(hC1v_0); dC1vF_1.up(hC1vF_1); if (o.L == 2) dC1vF_2.up(hC1vF_2); dC1vV.up(hC1vV); }
        dW1.up(hW1); dAl.up(hAl); dW3.up(hW3); dW0s.up(hW0s); dW0b.up(hW0b);
        if (b2r) { dWx_pad.up(hWx_pad); dBx_pad.up(hBx_pad); if (H2 == 0) dWpol.up(hWpol); }
        if (b2v_tl && Cv == 1) {
            const float* wvt = hp.data() + m.slots[m.iWvt].off;
            const float* wvl = hp.data() + m.slots[m.iWvl].off;
            std::vector<float> hvt(4, 0.0f), hvl(4, 0.0f);
            hvt[0] = wvt[0]; hvt[2] = wvt[1];
            hvl[0] = wvl[0]; hvl[2] = wvl[1];
            dWvt_pad.up(hvt); dWvl_pad.up(hvl);
        }

        // Shared Chebyshev radial helper (with optional flat-top switch ron)
        auto eval_rad_bank = [&](double r, double rcut, double ron, int n_b, const double* wptr, double& V, double& dr) {
            if (rcut <= 0.0 || r >= rcut) return;
            const double t = r / rcut;
            const double t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
            double env = 1.0 - 21.0 * t5 + 35.0 * t6 - 15.0 * t7;
            double denv = -105.0 * t4 + 210.0 * t5 - 105.0 * t6;
            if (ron > 0.0) {
                const double w = rcut - ron;
                double uu = (r - ron) / w;
                uu = uu < 0.0 ? 0.0 : (uu > 1.0 ? 1.0 : uu);
                const double u2 = uu * uu, u3 = u2 * uu;
                env = (uu < 1.0) ? (1.0 - 10.0 * u3 + 15.0 * u3 * uu - 6.0 * u3 * u2) : 0.0;
                denv = (uu > 0.0 && uu < 1.0) ? ((-30.0 * u2 + 60.0 * u3 - 30.0 * u3 * uu) * rcut / w) : 0.0;
            }
            const double wrp = o.warp;
            double x, dx = 2.0;
            if (wrp == 0.0) {
                x = 2.0 * t - 1.0;
            } else {
                const double iden = 1.0 / (1.0 + wrp * t), opw = 1.0 + wrp;
                x = 2.0 * opw * t * iden - 1.0;
                dx = 2.0 * opw * iden * iden;
            }
            double tm2 = 1.0, tm1 = x, dm2 = 0.0, dm1 = 1.0;
            for (int n = 0; n < n_b; ++n) {
                double tn, dn;
                if (n == 0) { tn = 1.0; dn = 0.0; }
                else if (n == 1) { tn = x; dn = 1.0; }
                else {
                    tn = 2.0 * x * tm1 - tm2;
                    dn = 2.0 * x * dm1 + 2.0 * tm1 - dm2;
                    tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
                }
                const double w = wptr[n];
                V  += w * (tn * env);
                dr += w * ((dn * dx * env + tn * denv) / rcut);
            }
        };

        // Layer-0 __shared__ Hermite cubic spline tables in rational d^2 warp x = A*d^2/(d^2+s0)
        // Gives ~7x finer knot spacing on short covalent bonds (O-H, Ti-O) at NI=64 FP16 (15 KB smem)!
        const int k0_ni = (C0 == 4 && l0dir && S >= 3) ? 96 : 128;
        const int k0_ni16 = 64;
        const double k0_s0 = (o.warp > 0.0) ? 2.5 : 4.0;
        const double k0_A = C0 > 0 ? ((double)k0_ni * (o.r0 * o.r0 + k0_s0) / (o.r0 * o.r0)) : 1.0;
        const double k0_A16 = C0 > 0 ? ((double)k0_ni16 * (o.r0 * o.r0 + k0_s0) / (o.r0 * o.r0)) : 1.0;
        Buf<float4> dk0tab, dk0ptab, dk0qtab, d_sb_phi_f, d_sb_phis_f, d_sb_phi_64, d_sb_phis_64;
        Buf<uint2> dk0tab16, dk0ptab16, dk0qtab16;
        auto pk_f4_h2 = [](double a, double b, double c, double d) -> uint2 {
            auto cl = [](double x) { return (float)std::max(-65000.0, std::min(65000.0, x)); };
            __half h0 = __float2half_rn(cl(a)), h1 = __float2half_rn(cl(b));
            __half h2 = __float2half_rn(cl(c)), h3 = __float2half_rn(cl(d));
            uint16_t u0, u1, u2, u3;
            std::memcpy(&u0, &h0, 2); std::memcpy(&u1, &h1, 2);
            std::memcpy(&u2, &h2, 2); std::memcpy(&u3, &h3, 2);
            return make_uint2((uint32_t)u0 | ((uint32_t)u1 << 16), (uint32_t)u2 | ((uint32_t)u3 << 16));
        };
        if (C0 > 0) {
            const double r0d = o.r0, r0s = m.D.l0r2 ? o.r0_short : 0.0, r02 = r0d * r0d;
            auto rat_u = [&](double x, double A_, int ni_) {
                if (x <= 0.0) return 0.0;
                if (x >= (double)ni_) return r02;
                return k0_s0 * x / (A_ - x);
            };
            auto rat_dudx = [&](double x, double A_) { return k0_s0 * A_ / ((A_ - x) * (A_ - x)); };
            if (l0sb) {
                auto build_phi_tab = [&](double rcut, int ni_, double A_, std::vector<float4>& out) {
                    out.resize((size_t)4 * ni_);
                    for (int n = 0; n < 4; ++n) {
                        double w1[4] = {0.0, 0.0, 0.0, 0.0};
                        w1[n] = kL0Q;
                        auto vd_n = [&](double u, double dudx, double& V, double& D) {
                            const double r = std::sqrt(u);
                            V = 0.0; double dr = 0.0;
                            eval_rad_bank(r, rcut, 0.0, 4, w1, V, dr);
                            D = (r > 0.1) ? (dr / (2.0 * r) * dudx) : 0.0;
                        };
                        for (int i = 0; i < ni_; ++i) {
                            double V0, D0, V1, D1;
                            vd_n(rat_u(i, A_, ni_), rat_dudx(i, A_), V0, D0);
                            vd_n(rat_u(i + 1, A_, ni_), rat_dudx(i + 1, A_), V1, D1);
                            out[(size_t)n * ni_ + i] = make_float4((float)V0, (float)D0,
                                (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1), (float)(2.0 * (V0 - V1) + D0 + D1));
                        }
                    }
                };
                std::vector<float4> hp128, hp64, hps128, hps64;
                build_phi_tab(r0d, k0_ni, k0_A, hp128);
                build_phi_tab(r0d, k0_ni16, k0_A16, hp64);
                d_sb_phi_f.up(hp128); d_sb_phi_64.up(hp64);
                if (m.D.l0r2) {
                    build_phi_tab(r0s, k0_ni, k0_A, hps128);
                    build_phi_tab(r0s, k0_ni16, k0_A16, hps64);
                    d_sb_phis_f.up(hps128); d_sb_phis_64.up(hps64);
                }
            } else {
            std::vector<double> w_tmp(nb0), ws_tmp(nb0), wd_tmp(nb0), wqd_tmp(nb0);
            std::vector<float4> hk0((size_t)C0 * S * k0_ni);
            std::vector<float4> hkp((size_t)(has_k0p ? C0 * S * k0_ni : 1), make_float4(0, 0, 0, 0));
            std::vector<float4> hkq((size_t)(l0quad ? S * k0_ni : 1), make_float4(0, 0, 0, 0));
            std::vector<uint2> hk0_16((size_t)S * k0_ni16 * C0);
            std::vector<uint2> hkp_16((size_t)(has_k0p ? S * k0_ni16 * C0 : 1), make_uint2(0, 0));
            std::vector<uint2> hkq_16((size_t)(l0quad ? S * k0_ni16 : 1), make_uint2(0, 0));
            for (int c = 0; c < C0; ++c) {
                for (int s = 0; s < S; ++s) {
                    for (int n = 0; n < nb0; ++n) {
                        w_tmp[n]   = (double)hW0s[(c * S + s) * nb0 + n];
                        ws_tmp[n]  = (double)hW0s_sh[(c * S + s) * nb0 + n];
                        wd_tmp[n]  = (double)hW0d[(c * S + s) * nb0 + n];
                        wqd_tmp[n] = (double)hW0qd[(c * S + s) * nb0 + n];
                    }
                    auto k0_vd = [&](double u, double dudx, double& V, double& D) {
                        const double r = std::sqrt(u);
                        V = 0.0; double dr = 0.0;
                        eval_rad_bank(r, r0d, 0.0, nb0, w_tmp.data(), V, dr);
                        if (m.D.l0r2) eval_rad_bank(r, r0s, 0.0, nb0, ws_tmp.data(), V, dr);
                        D = (r > 0.1) ? (dr / (2.0 * r) * dudx) : 0.0;
                    };
                    auto kp_vd = [&](double u, double dudx, double& V, double& D) {
                        const double r = std::max(std::sqrt(u), 0.3);
                        double f = 0.0, df = 0.0;
                        eval_rad_bank(r, r0d, 0.0, nb0, wd_tmp.data(), f, df);
                        V = f / r;
                        D = ((r * df - f) / (2.0 * r * r * r)) * dudx;
                    };
                    auto kq_vd = [&](double u, double dudx, double& V, double& D) {
                        const double r = std::max(std::sqrt(u), 0.4);
                        const double r2 = r * r;
                        double f = 0.0, df = 0.0;
                        eval_rad_bank(r, r0d, 0.0, nb0, wqd_tmp.data(), f, df);
                        V = f / r2;
                        D = ((r * df - 2.0 * f) / (2.0 * r2 * r2)) * dudx;
                    };
                    for (int i = 0; i < k0_ni; ++i) {
                        double V0, D0, V1, D1;
                        k0_vd(rat_u(i, k0_A, k0_ni), rat_dudx(i, k0_A), V0, D0);
                        k0_vd(rat_u(i + 1, k0_A, k0_ni), rat_dudx(i + 1, k0_A), V1, D1);
                        hk0[(size_t)(c * S + s) * k0_ni + i] = make_float4((float)V0, (float)D0,
                            (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1), (float)(2.0 * (V0 - V1) + D0 + D1));
                        if (has_k0p) {
                            kp_vd(rat_u(i, k0_A, k0_ni), rat_dudx(i, k0_A), V0, D0);
                            kp_vd(rat_u(i + 1, k0_A, k0_ni), rat_dudx(i + 1, k0_A), V1, D1);
                            hkp[(size_t)(c * S + s) * k0_ni + i] = make_float4((float)V0, (float)D0,
                                (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1), (float)(2.0 * (V0 - V1) + D0 + D1));
                        }
                        if (l0quad && c == 0) {
                            kq_vd(rat_u(i, k0_A, k0_ni), rat_dudx(i, k0_A), V0, D0);
                            kq_vd(rat_u(i + 1, k0_A, k0_ni), rat_dudx(i + 1, k0_A), V1, D1);
                            hkq[(size_t)s * k0_ni + i] = make_float4((float)V0, (float)D0,
                                (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1), (float)(2.0 * (V0 - V1) + D0 + D1));
                        }
                    }
                    for (int i = 0; i < k0_ni16; ++i) {
                        double V0, D0, V1, D1;
                        k0_vd(rat_u(i, k0_A16, k0_ni16), rat_dudx(i, k0_A16), V0, D0);
                        k0_vd(rat_u(i + 1, k0_A16, k0_ni16), rat_dudx(i + 1, k0_A16), V1, D1);
                        hk0_16[(size_t)(s * k0_ni16 + i) * C0 + c] = pk_f4_h2(V0, D0,
                            3.0 * (V1 - V0) - 2.0 * D0 - D1, 2.0 * (V0 - V1) + D0 + D1);
                        if (has_k0p) {
                            kp_vd(rat_u(i, k0_A16, k0_ni16), rat_dudx(i, k0_A16), V0, D0);
                            kp_vd(rat_u(i + 1, k0_A16, k0_ni16), rat_dudx(i + 1, k0_A16), V1, D1);
                            hkp_16[(size_t)(s * k0_ni16 + i) * C0 + c] = pk_f4_h2(V0, D0,
                                3.0 * (V1 - V0) - 2.0 * D0 - D1, 2.0 * (V0 - V1) + D0 + D1);
                        }
                        if (l0quad && c == 0) {
                            kq_vd(rat_u(i, k0_A16, k0_ni16), rat_dudx(i, k0_A16), V0, D0);
                            kq_vd(rat_u(i + 1, k0_A16, k0_ni16), rat_dudx(i + 1, k0_A16), V1, D1);
                            hkq_16[(size_t)s * k0_ni16 + i] = pk_f4_h2(V0, D0,
                                3.0 * (V1 - V0) - 2.0 * D0 - D1, 2.0 * (V0 - V1) + D0 + D1);
                        }
                    }
                }
            }
            dk0tab.up(hk0); dk0tab16.up(hk0_16);
            if (has_k0p) { dk0ptab.up(hkp); dk0ptab16.up(hkp_16); }
            if (l0quad) { dk0qtab.up(hkq); dk0qtab16.up(hkq_16); }
            }
        }

        // B2-P __shared__ Hermite cubic spline table in u = r^2 (f_ss[Cm] | h_sd[Cv] | f_dd1[Cv] | h_dd2[Cv], 128 bins)
        // V11-1: Also packs SoA-paired FP16 tables pre-scaled by m.scale (5 KB smem, 2x LDS.128 + 1x LDS.64, FFMA2 on sm_100!)
        const int b2p_ni = 128;
        const double b2p_rc = b2p ? o.rc : 1.0;
        const bool b2p_same_r0 = b2p && C0 > 0 && std::fabs(o.r0 - b2p_rc) < 1e-6;
        Buf<float4> db2ptab;
        Buf<uint4> db2ptab16_01, db2ptab16_23;
        Buf<uint2> db2ptab16_4;
        auto clamp_h = [](double v) -> uint16_t {
            double c = std::max(-65000.0, std::min(65000.0, v));
            __half h = __float2half_rn((float)c);
            uint16_t u; std::memcpy(&u, &h, 2);
            return u;
        };
        auto pk_pair_h2 = [&](double a, double b) -> uint32_t {
            return (uint32_t)clamp_h(a) | ((uint32_t)clamp_h(b) << 16);
        };
        if (b2p) {
            const int ntab = Cm + 3 * Cv;
            const double du = b2p_rc * b2p_rc / b2p_ni;
            const float* wss = hp.data() + m.slots[m.iWss].off;
            const float* wsd = Cv > 0 ? (hp.data() + m.slots[m.iWsd].off) : nullptr;
            const float* wd1 = Cv > 0 ? (hp.data() + m.slots[m.iWdd1].off) : nullptr;
            const float* wd2 = Cv > 0 ? (hp.data() + m.slots[m.iWdd2].off) : nullptr;
            std::vector<float4> hb((size_t)ntab * b2p_ni);
            std::vector<double> wt(nb2);
            auto fill_b2p = [&](int slot, int mode, const double* wptr) {
                auto vd = [&](double u, double& V, double& D) {
                    const double r = (mode == 0) ? std::sqrt(u) : std::max(std::sqrt(u), 0.3);
                    double f = 0.0, df = 0.0;
                    eval_rad_bank(r, b2p_rc, o.ron2, nb2, wptr, f, df);
                    if (mode == 0) { V = f; D = (r > 0.1) ? (df / (2.0 * r) * du) : 0.0; }
                    else if (mode == 1) { V = f / r; D = ((r * df - f) / (2.0 * r * r * r)) * du; }
                    else { const double r2 = r * r; V = f / r2; D = ((r * df - 2.0 * f) / (2.0 * r2 * r2)) * du; }
                };
                for (int i = 0; i < b2p_ni; ++i) {
                    double V0, D0, V1, D1;
                    vd(i * du, V0, D0); vd((i + 1) * du, V1, D1);
                    hb[(size_t)slot * b2p_ni + i] = make_float4((float)V0, (float)D0,
                        (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1), (float)(2.0 * (V0 - V1) + D0 + D1));
                }
            };
            for (int c = 0; c < Cm; ++c) {
                for (int n = 0; n < nb2; ++n) wt[n] = (double)wss[n * Cm + c];
                fill_b2p(c, 0, wt.data());
            }
            for (int k = 0; k < Cv; ++k) {
                for (int n = 0; n < nb2; ++n) wt[n] = (double)wsd[n * Cv + k];
                fill_b2p(Cm + k, 1, wt.data());
                for (int n = 0; n < nb2; ++n) wt[n] = (double)wd1[n * Cv + k];
                fill_b2p(Cm + Cv + k, 0, wt.data());
                for (int n = 0; n < nb2; ++n) wt[n] = (double)wd2[n * Cv + k];
                fill_b2p(Cm + 2 * Cv + k, 2, wt.data());
            }
            db2ptab.up(hb);
            const double sc = (double)m.scale;
            if (Cm == 2 && Cv == 1) {
                std::vector<uint4> h01(b2p_ni), h23(b2p_ni);
                std::vector<uint2> h4(b2p_ni);
                for (int i = 0; i < b2p_ni; ++i) {
                    const float4 s0 = hb[0 * b2p_ni + i], s1 = hb[1 * b2p_ni + i];
                    const float4 s2 = hb[2 * b2p_ni + i], s3 = hb[3 * b2p_ni + i], s4 = hb[4 * b2p_ni + i];
                    h01[i] = make_uint4(pk_pair_h2(sc * s0.x, sc * s1.x), pk_pair_h2(sc * s0.y, sc * s1.y),
                                        pk_pair_h2(sc * s0.z, sc * s1.z), pk_pair_h2(sc * s0.w, sc * s1.w));
                    h23[i] = make_uint4(pk_pair_h2(sc * s2.x, sc * s3.x), pk_pair_h2(sc * s2.y, sc * s3.y),
                                        pk_pair_h2(sc * s2.z, sc * s3.z), pk_pair_h2(sc * s2.w, sc * s3.w));
                    h4[i]  = make_uint2(pk_pair_h2(sc * s4.x, sc * s4.y), pk_pair_h2(sc * s4.z, sc * s4.w));
                }
                db2ptab16_01.up(h01); db2ptab16_23.up(h23); db2ptab16_4.up(h4);
            } else if (Cm == 2 && Cv == 0) {
                std::vector<uint4> h01(b2p_ni);
                for (int i = 0; i < b2p_ni; ++i) {
                    const float4 s0 = hb[0 * b2p_ni + i], s1 = hb[1 * b2p_ni + i];
                    h01[i] = make_uint4(pk_pair_h2(sc * s0.x, sc * s1.x), pk_pair_h2(sc * s0.y, sc * s1.y),
                                        pk_pair_h2(sc * s0.z, sc * s1.z), pk_pair_h2(sc * s0.w, sc * s1.w));
                }
                db2ptab16_01.up(h01);
            } else if (Cm == 4 && Cv == 0) {
                std::vector<uint4> h01(b2p_ni), h23(b2p_ni);
                for (int i = 0; i < b2p_ni; ++i) {
                    const float4 s0 = hb[0 * b2p_ni + i], s1 = hb[1 * b2p_ni + i];
                    const float4 s2 = hb[2 * b2p_ni + i], s3 = hb[3 * b2p_ni + i];
                    h01[i] = make_uint4(pk_pair_h2(sc * s0.x, sc * s1.x), pk_pair_h2(sc * s0.y, sc * s1.y),
                                        pk_pair_h2(sc * s0.z, sc * s1.z), pk_pair_h2(sc * s0.w, sc * s1.w));
                    h23[i] = make_uint4(pk_pair_h2(sc * s2.x, sc * s3.x), pk_pair_h2(sc * s2.y, sc * s3.y),
                                        pk_pair_h2(sc * s2.z, sc * s3.z), pk_pair_h2(sc * s2.w, sc * s3.w));
                }
                db2ptab16_01.up(h01); db2ptab16_23.up(h23);
            } else {
                std::vector<uint2> h4(b2p_ni);
                for (int i = 0; i < b2p_ni; ++i) {
                    const float4 s0 = hb[i];
                    h4[i] = make_uint2(pk_pair_h2(sc * s0.x, sc * s0.y), pk_pair_h2(sc * s0.z, sc * s0.w));
                }
                db2ptab16_4.up(h4);
            }
        }

        // V15/V25/V26 B2-R (Schur-Polar / QMP-2H) unscaled FP16 SoA spline tables in u = r^2 (128 bins x Sp2 pair-species!)
        const int b2r_ni = 128;
        const double b2r_rc = b2r ? o.rc2 : 1.0;
        const bool tail_on_b2r = (o.tail_rc > 0.0 && m.iWt >= 0);
        const bool tail_same_r0_pre = tail_on_b2r && C0 > 0 && std::fabs(o.r0 - o.tail_rc) < 1e-6;
        const bool md_on_pre = std::getenv("LOUPT_WS_MD") && std::atoi(std::getenv("LOUPT_WS_MD")) != 0;
        const bool tail_diff_b2r_pre = tail_on_b2r && !tail_same_r0_pre && b2r && (b2r_rc < o.tail_rc - 1e-6) &&
                                       (std::getenv("LOUPT_WS_B2R_FTDIFF") ? (std::atoi(std::getenv("LOUPT_WS_B2R_FTDIFF")) != 0) : !md_on_pre);
        const bool b2r_band_split = b2r && !tail_diff_b2r_pre && o.b2r_rband > 0.0 && o.b2r_rband < b2r_rc - 1e-6 &&
                                    o.b2r_far_cm == 2 && o.b2r_far_cv == 0 && o.b2r_far_ct == 0 &&
                                    o.b2r_far_quiet_z.empty() && Cm == 2 && Cv == 1 &&
                                    (!std::getenv("LOUPT_WS_B2R_BAND_SPLIT") || std::atoi(std::getenv("LOUPT_WS_B2R_BAND_SPLIT")) != 0);
        const bool b2r_same_r0 = b2r && !b2r_band_split && C0 > 0 && std::fabs(o.r0 - b2r_rc) < 1e-6;
        Buf<uint4> db2rtab16_01, db2rtab16_23, db2rtab16_45, db2rtab16_67, db2rtab16_89, db2rtab16_q01, db2rtab16_dq, db2rtab16_dq1;
        Buf<uint2> db2rtab16_u2, db2rtab16_qu2;
        if (b2r) {
            const int Sp2 = b2r_sp_cnt(o.b2r_sp, S);
            const int Ct = b2r_ct(Cm, Cv, Cq, o.b2r_efg);
            const int Cdq = (o.b2r_dq && Cv > 0 && Cq > 0) ? std::min(Cv, Cq) : ((Cq == 0 && o.b2r_efg > 0 && Cv > 0) ? Cv : 0);
            const int ntab = Cm + 3 * Cv + Ct + 2 * Cq + 2 * Cdq;
            const double du = b2r_rc * b2r_rc / b2r_ni;
            const float* wss = hp.data() + m.slots[m.iWss].off;
            const float* wsd = Cv > 0 ? (hp.data() + m.slots[m.iWsd].off) : nullptr;
            const float* wd1 = Cv > 0 ? (hp.data() + m.slots[m.iWdd1].off) : nullptr;
            const float* wd2 = Cv > 0 ? (hp.data() + m.slots[m.iWdd2].off) : nullptr;
            const float* wsq = Ct > 0 ? (hp.data() + m.slots[m.iWsq].off) : nullptr;
            const float* wq1 = Cq > 0 ? (hp.data() + m.slots[m.iWqq1].off) : nullptr;
            const float* wq2 = Cq > 0 ? (hp.data() + m.slots[m.iWqq2].off) : nullptr;
            const float* wdq1 = Cdq > 0 ? (hp.data() + m.slots[m.iWdq1].off) : nullptr;
            const float* wdq2 = Cdq > 0 ? (hp.data() + m.slots[m.iWdq2].off) : nullptr;
            std::vector<float4> hb((size_t)Sp2 * ntab * b2r_ni);
            std::vector<double> wt(nb2);
            auto host_band_taper = [&](double r, double& wb, double& dwb) {
                const double r0b = o.b2r_rband - o.b2r_band_w;
                if (r <= r0b) { wb = 1.0; dwb = 0.0; return; }
                if (r >= o.b2r_rband) { wb = 0.0; dwb = 0.0; return; }
                const double tt = (r - r0b) / o.b2r_band_w, uu = 1.0 - tt, t2 = tt * tt;
                wb = 1.0 - t2 * tt * (10.0 - 15.0 * tt + 6.0 * t2);
                dwb = -30.0 * t2 * uu * uu / o.b2r_band_w;
            };
            auto fill_b2r = [&](int p_idx, int slot, int mode, const double* wptr, bool tapered) {
                auto vd = [&](double u, double& V, double& D) {
                    const double rmin = (mode == 3) ? 0.5 : ((mode == 4) ? 0.4 : 0.3);
                    const double r_raw = std::sqrt(u);
                    const double r = (mode == 0) ? r_raw : std::max(r_raw, rmin);
                    double f = 0.0, df = 0.0;
                    eval_rad_bank(r, b2r_rc, 0.0, nb2, wptr, f, df);
                    if (tapered && o.b2r_rband > 0.0 && r_raw > o.b2r_rband - o.b2r_band_w) {
                        if (r_raw >= o.b2r_rband) { f = 0.0; df = 0.0; }
                        else {
                            double wb, dwb;
                            host_band_taper(r_raw, wb, dwb);
                            df = wb * df + dwb * f;
                            f = wb * f;
                        }
                    }
                    if (mode == 0) { V = f; D = (r > 0.1) ? (df / (2.0 * r) * du) : 0.0; }
                    else if (mode == 1) { V = f / r; D = ((r * df - f) / (2.0 * r * r * r)) * du; }
                    else if (mode == 2) { const double r2 = r * r; V = f / r2; D = ((r * df - 2.0 * f) / (2.0 * r2 * r2)) * du; }
                    else if (mode == 4) { const double r2 = r * r, r3 = r2 * r; V = f / r3; D = ((r * df - 3.0 * f) / (2.0 * r3 * r2)) * du; }
                    else { const double r2 = r * r; V = f / (r2 * r2); D = ((r * df - 4.0 * f) / (2.0 * r2 * r2 * r2)) * du; }
                };
                const size_t base = ((size_t)p_idx * ntab + slot) * b2r_ni;
                for (int i = 0; i < b2r_ni; ++i) {
                    double V0, D0, V1, D1;
                    vd(i * du, V0, D0); vd((i + 1) * du, V1, D1);
                    hb[base + i] = make_float4((float)V0, (float)D0,
                        (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1), (float)(2.0 * (V0 - V1) + D0 + D1));
                }
            };
            const bool band_on = (o.b2r_rband > 0.0);
            for (int p = 0; p < Sp2; ++p) {
                const int po = p * nb2;
                for (int c = 0; c < Cm; ++c) {
                    const bool tap = band_on && o.b2r_far_cm >= 0 && c >= o.b2r_far_cm;
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wss[(po + n) * Cm + c];
                    fill_b2r(p, c, 0, wt.data(), tap);
                }
                for (int k = 0; k < Cv; ++k) {
                    const bool tap = band_on && o.b2r_far_cv >= 0 && k >= o.b2r_far_cv;
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wsd[(po + n) * Cv + k];
                    fill_b2r(p, Cm + k, 1, wt.data(), tap);
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wd1[(po + n) * Cv + k];
                    fill_b2r(p, Cm + Cv + k, 0, wt.data(), tap);
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wd2[(po + n) * Cv + k];
                    fill_b2r(p, Cm + 2 * Cv + k, 2, wt.data(), tap);
                }
                for (int k = 0; k < Ct; ++k) {
                    const bool tap = band_on && o.b2r_far_ct >= 0 && k >= o.b2r_far_ct;
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wsq[(po + n) * Ct + k];
                    fill_b2r(p, Cm + 3 * Cv + k, 2, wt.data(), tap);
                }
                for (int k = 0; k < Cq; ++k) {
                    const bool tap = band_on && o.b2r_far_ct >= 0 && k >= o.b2r_far_ct;
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wq1[(po + n) * Cq + k];
                    fill_b2r(p, Cm + 3 * Cv + Ct + k, 0, wt.data(), tap);
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wq2[(po + n) * Cq + k];
                    fill_b2r(p, Cm + 3 * Cv + Ct + Cq + k, 3, wt.data(), tap);
                }
                const int dq_off = Cm + 3 * Cv + Ct + 2 * Cq;
                for (int k = 0; k < Cdq; ++k) {
                    const bool tap = band_on && ((o.b2r_far_cv >= 0 && k >= o.b2r_far_cv) || (o.b2r_far_ct >= 0 && k >= o.b2r_far_ct));
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wdq1[(po + n) * Cdq + k];
                    fill_b2r(p, dq_off + k, 1, wt.data(), tap);
                    for (int n = 0; n < nb2; ++n) wt[n] = (double)wdq2[(po + n) * Cdq + k];
                    fill_b2r(p, dq_off + Cdq + k, 4, wt.data(), tap);
                }
            }
            auto pack_pair_tab = [&](int sa, int sb, Buf<uint4>& dst) {
                std::vector<uint4> h((size_t)Sp2 * b2r_ni);
                for (int p = 0; p < Sp2; ++p)
                    for (int i = 0; i < b2r_ni; ++i) {
                        const float4 a = hb[((size_t)p * ntab + sa) * b2r_ni + i];
                        const float4 b = hb[((size_t)p * ntab + sb) * b2r_ni + i];
                        h[(size_t)p * b2r_ni + i] = make_uint4(pk_pair_h2(a.x, b.x), pk_pair_h2(a.y, b.y),
                                                               pk_pair_h2(a.z, b.z), pk_pair_h2(a.w, b.w));
                    }
                dst.up(h);
            };
            auto pack_single_tab = [&](int sa, Buf<uint2>& dst) {
                std::vector<uint2> h((size_t)Sp2 * b2r_ni);
                for (int p = 0; p < Sp2; ++p)
                    for (int i = 0; i < b2r_ni; ++i) {
                        const float4 s = hb[((size_t)p * ntab + sa) * b2r_ni + i];
                        h[(size_t)p * b2r_ni + i] = make_uint2(pk_pair_h2(s.x, s.y), pk_pair_h2(s.z, s.w));
                    }
                dst.up(h);
            };
            pack_pair_tab(0, 1, db2rtab16_01);
            if (Cm == 4) pack_pair_tab(2, 3, db2rtab16_23);
            if (Cv == 1) {
                pack_pair_tab(Cm + 0, Cm + 1, (Cm == 4) ? db2rtab16_45 : db2rtab16_23);
                pack_single_tab(Cm + 2, db2rtab16_u2);
            } else if (Cv == 2) {
                pack_pair_tab(Cm + 0, Cm + 1, db2rtab16_45);
                pack_pair_tab(Cm + 2, Cm + 3, db2rtab16_67);
                pack_pair_tab(Cm + 4, Cm + 5, db2rtab16_89);
            }
            const int dq_off = Cm + 3 * Cv + Ct + 2 * Cq;
            if (Cq == 1) {
                pack_pair_tab(Cm + 3 * Cv + 0, Cm + 3 * Cv + 1, db2rtab16_q01);
                pack_single_tab(Cm + 3 * Cv + 2, db2rtab16_qu2);
                if (Cdq == 1) pack_pair_tab(dq_off + 0, dq_off + 1, db2rtab16_dq);
            } else if (o.b2r_efg > 0 && Ct > 0) {
                pack_pair_tab(Cm + 3 * Cv + 0, Cm + 3 * Cv + (Ct >= 2 ? 1 : 0), db2rtab16_q01);
                if (Cdq >= 1) pack_pair_tab(dq_off + 0, dq_off + Cdq + 0, db2rtab16_dq);
                if (Cdq == 2) pack_pair_tab(dq_off + 1, dq_off + Cdq + 1, db2rtab16_dq1);
            }
        }

        // V18/V27: 64-segment exact FP32 cubic spline in r for !basis_r2 (Water warp>0) L1 radial basis (nb == 4 or 8)
        Buf<float4> dl1rtab_f;
        if (o.rr == 4 || (!o.basis_r2 && (nb == 4 || nb == 8))) {
            const double rc1 = (double)m.o.rc1, irc1 = 1.0 / rc1, warp = (double)o.warp;
            auto eval_l1_phi = [&](double coord, double step_d, double ph[12], double dph[12]) {
                if (o.basis_r2) {
                    const double s = std::min(std::max(coord, 0.0), 1.0);
                    const double s2 = s * s, s3 = s2 * s;
                    const double env = (s < 1.0) ? (1.0 - 10.0 * s3 + 15.0 * s3 * s - 6.0 * s3 * s2) : 0.0;
                    const double denv = (s < 1.0) ? (-30.0 * s2 + 60.0 * s3 - 30.0 * s3 * s) : 0.0;
                    double x, dx = 2.0;
                    if (warp == 0.0) { x = 2.0 * s - 1.0; }
                    else {
                        const double iden = 1.0 / (1.0 + warp * s);
                        x = 2.0 * (1.0 + warp) * s * iden - 1.0;
                        dx = 2.0 * (1.0 + warp) * iden * iden;
                    }
                    double tm2 = 1.0, tm1 = x, dm2 = 0.0, dm1 = 1.0;
                    for (int n = 0; n < o.nb; ++n) {
                        double tn, dn;
                        if (n == 0) { tn = 1.0; dn = 0.0; }
                        else if (n == 1) { tn = x; dn = 1.0; }
                        else {
                            tn = 2.0 * x * tm1 - tm2;
                            dn = 2.0 * x * dm1 + 2.0 * tm1 - dm2;
                            tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
                        }
                        ph[n] = tn * env;
                        dph[n] = (dn * dx * env + tn * denv) * step_d;
                    }
                } else {
                    const double t = std::min(std::max(coord * irc1, 0.0), 1.0);
                    const double t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
                    const double env = (t < 1.0) ? (1.0 - 21.0 * t5 + 35.0 * t6 - 15.0 * t7) : 0.0;
                    const double denv = (t < 1.0) ? (-105.0 * t4 + 210.0 * t5 - 105.0 * t6) : 0.0;
                    double x, dx = 2.0;
                    if (warp == 0.0) { x = 2.0 * t - 1.0; }
                    else {
                        const double iden = 1.0 / (1.0 + warp * t);
                        x = 2.0 * (1.0 + warp) * t * iden - 1.0;
                        dx = 2.0 * (1.0 + warp) * iden * iden;
                    }
                    double tm2 = 1.0, tm1 = x, dm2 = 0.0, dm1 = 1.0;
                    for (int n = 0; n < o.nb; ++n) {
                        double tn, dn;
                        if (n == 0) { tn = 1.0; dn = 0.0; }
                        else if (n == 1) { tn = x; dn = 1.0; }
                        else {
                            tn = 2.0 * x * tm1 - tm2;
                            dn = 2.0 * x * dm1 + 2.0 * tm1 - dm2;
                            tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
                        }
                        ph[n] = tn * env;
                        dph[n] = (dn * dx * env + tn * denv) * irc1 * step_d;
                    }
                }
            };
            if (o.rr == 4) {
                constexpr int L1NI_PR = ws::WS_L1_PR_NI;
                const double step_d = o.basis_r2 ? (1.0 / L1NI_PR) : (rc1 / L1NI_PR);
                const float* wr = hp.data() + m.slots[m.iWr].off;
                std::vector<float4> hf((size_t)S * Fc * 4 * L1NI_PR);
                for (int i = 0; i < L1NI_PR; ++i) {
                    double p0[12], d0[12], p1[12], d1[12];
                    eval_l1_phi(i * step_d, step_d, p0, d0);
                    eval_l1_phi((i + 1) * step_d, step_d, p1, d1);
                    for (int zt = 0; zt < S; ++zt)
                        for (int fc = 0; fc < Fc; ++fc)
                            for (int q = 0; q < 4; ++q) {
                                const float* wrow = wr + (((size_t)zt * Fc + fc) * 4 + q) * o.nb;
                                double P0 = 0, D0 = 0, P1 = 0, D1 = 0;
                                for (int n = 0; n < o.nb; ++n) {
                                    const double w = (double)wrow[n];
                                    P0 += w * p0[n]; D0 += w * d0[n];
                                    P1 += w * p1[n]; D1 += w * d1[n];
                                }
                                hf[(((size_t)zt * Fc + fc) * 4 + q) * L1NI_PR + i] = make_float4((float)P0, (float)D0,
                                    (float)(3.0 * (P1 - P0) - 2.0 * D0 - D1),
                                    (float)(2.0 * (P0 - P1) + D0 + D1));
                            }
                }
                dl1rtab_f.up(hf);
            } else {
                constexpr int L1NI = 64;
                const double step_d = o.basis_r2 ? (1.0 / L1NI) : (rc1 / L1NI);
                std::vector<float4> hf((size_t)o.nb * L1NI);
                for (int i = 0; i < L1NI; ++i) {
                    double p0[12], d0[12], p1[12], d1[12];
                    eval_l1_phi(i * step_d, step_d, p0, d0);
                    eval_l1_phi((i + 1) * step_d, step_d, p1, d1);
                    for (int n = 0; n < o.nb; ++n) {
                        hf[n * L1NI + i] = make_float4((float)p0[n], (float)d0[n],
                            (float)(3.0 * (p1[n] - p0[n]) - 2.0 * d0[n] - d1[n]),
                            (float)(2.0 * (p0[n] - p1[n]) + d0[n] + d1[n]));
                    }
                }
                dl1rtab_f.up(hf);
            }
        }

        // Pair tail __shared__ spline table (uses exact same rational d^2 warp as k0 when fused into k0b_lpa8, else uniform d^2!)
        const bool tail_on = (o.tail_rc > 0.0 && m.iWt >= 0);
        const bool tail_same_r0 = tail_on && C0 > 0 && std::fabs(o.r0 - o.tail_rc) < 1e-6;
        const bool tail_same_b2p = tail_on && !tail_same_r0 && b2p && std::fabs(o.tail_rc - b2p_rc) < 1e-6;
        const bool tail_same_b2r = tail_on && !tail_same_r0 && b2r && std::fabs(o.tail_rc - b2r_rc) < 1e-6;
        const bool md_on = std::getenv("LOUPT_WS_MD") && std::atoi(std::getenv("LOUPT_WS_MD")) != 0;
        const bool tail_diff_b2r = tail_on && !tail_same_r0 && b2r && (b2r_rc < o.tail_rc - 1e-6) &&
                                   (std::getenv("LOUPT_WS_B2R_FTDIFF") ? (std::atoi(std::getenv("LOUPT_WS_B2R_FTDIFF")) != 0) : !md_on);
        const int tail_ni = tail_same_r0 ? k0_ni : 128;
        Buf<float4> dtab, dtab64;
        Buf<uint2> dtab16;
        if (tail_on) {
            std::vector<T> hw((size_t)m.slots[m.iWt].n);
            CK(cudaMemcpy(hw.data(), m.par(m.iWt), hw.size() * sizeof(T), cudaMemcpyDeviceToHost));
            const int K = o.tail_k, P = S * (S + 1) / 2;
            const double rt = o.tail_rc, rt2 = rt * rt, du = rt2 / tail_ni;
            auto t_rat_u = [&](double x, double A_, int ni_) {
                if (x <= 0.0) return 0.0;
                if (x >= (double)ni_) return rt2;
                return k0_s0 * x / (A_ - x);
            };
            auto t_rat_dudx = [&](double x, double A_) { return k0_s0 * A_ / ((A_ - x) * (A_ - x)); };
            std::vector<double> bb(K), db(K);
            auto vd = [&](int pp, double u, double dudx, double& V, double& D) {
                const double r = std::sqrt(u);
                tail_basis(std::min(r, rt), rt, K, o.tail_amp, bb.data(), db.data());
                V = 0.0; double dr = 0.0;
                for (int k = 0; k < K; ++k) { V += (double)hw[(size_t)pp * K + k] * bb[k]; dr += (double)hw[(size_t)pp * K + k] * db[k]; }
                if (r >= rt) { V = 0.0; dr = 0.0; }
                D = r > 1e-3 ? dr / (2.0 * r) * dudx : 0.0;
            };
            std::vector<float4> ht4((size_t)P * tail_ni), ht64((size_t)P * 64);
            for (int pp = 0; pp < P; ++pp) {
                for (int i = 0; i < tail_ni; ++i) {
                    double V0, D0, V1, D1;
                    if (tail_same_r0) {
                        vd(pp, t_rat_u(i, k0_A, tail_ni), t_rat_dudx(i, k0_A), V0, D0);
                        vd(pp, t_rat_u(i + 1, k0_A, tail_ni), t_rat_dudx(i + 1, k0_A), V1, D1);
                    } else {
                        vd(pp, i * du, du, V0, D0); vd(pp, (i + 1) * du, du, V1, D1);
                    }
                    ht4[(size_t)pp * tail_ni + i] = make_float4((float)V0, (float)D0,
                        (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1), (float)(2.0 * (V0 - V1) + D0 + D1));
                }
                if (tail_same_r0) {
                    for (int i = 0; i < 64; ++i) {
                        double V0, D0, V1, D1;
                        vd(pp, t_rat_u(i, k0_A16, 64), t_rat_dudx(i, k0_A16), V0, D0);
                        vd(pp, t_rat_u(i + 1, k0_A16, 64), t_rat_dudx(i + 1, k0_A16), V1, D1);
                        ht64[(size_t)pp * 64 + i] = make_float4((float)V0, (float)D0,
                            (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1), (float)(2.0 * (V0 - V1) + D0 + D1));
                    }
                }
            }
            dtab.up(ht4); dtab64.up(ht64);
            if (tail_same_b2p || tail_same_b2r || tail_diff_b2r) {
                std::vector<uint2> ht16((size_t)P * 128);
                for (size_t k = 0; k < ht4.size(); ++k) {
                    const float4 c = ht4[k];
                    ht16[k] = make_uint2(pk_pair_h2(c.x, c.y), pk_pair_h2(c.z, c.w));
                }
                dtab16.up(ht16);
            }
        }

        // Build V4 Hybrid neighbor lists: coalesced float4 warp-striped for short-range + 4 B/edge CSR for LPA=8 long-range!
        std::vector<int> hz, hrow, hsnd; std::vector<float> hvec;
        if (ws_lite) {
            hz = big[0].sp; hrow = bl[0].row; hsnd = bl[0].snd;
            hvec.resize(bl[0].vec.size());
            for (size_t k = 0; k < bl[0].vec.size(); ++k) hvec[k] = (float)bl[0].vec[k];
        } else {
            m.bz.down(hz, (size_t)N); m.brow.down(hrow, (size_t)N + 1);
            m.bsnd.down(hsnd, (size_t)m.E); m.bvec.down(hvec, 3 * (size_t)m.E);
        }
        ws::WsLists wl;
        const bool sep_tail = tail_on && !tail_same_r0;
        const bool sep_b2p = b2p && !b2p_same_r0;
        const bool sep_b2r = b2r && !b2r_same_r0;
        const bool use_morton = std::getenv("LOUPT_WS_MORTON") ? (std::atoi(std::getenv("LOUPT_WS_MORTON")) != 0) : false;
        const int deg_bucket = std::getenv("LOUPT_WS_DSORT") ? std::atoi(std::getenv("LOUPT_WS_DSORT")) : 0;
        ws::build_ws_lists(N, S, hz, big[0].pos, hrow, hsnd, hvec, o.r0, m.o.rc1, b2p ? b2p_rc : m.o.rc2, o.tail_rc,
                           Sp > 0, false, C0 > 0, two_l, sep_b2p || sep_b2r,
                           sep_tail ? &Ltb.row : nullptr, sep_tail ? &Ltb.snd : nullptr, sep_tail ? &Ltb.vec : nullptr, wl, use_morton, deg_bucket,
                           b2r_band_split ? o.b2r_rband : 0.0);
        if (!wl.ok) die("LOUPT_WS: >32 periodic shifts or Np >= 2^27");
        const int Np = wl.Np;
        const double e2_disp = (b2p_same_r0 || b2r_same_r0) ? wl.e0_pa : wl.e2_pa;
        std::printf("ws5: N=%d Np=%d (pad %.2f%%) | shifts=%d (err %.2e A) E4=%d M=%d DS=%d | L=%d Sp=%d C0=%d%s C=%d K2=%d K3=%d H=%d %s | e1=%.2f(pad %.3fx) e2=%.2f(pad %.3fx) e0=%.2f(CSR)\n",
                    N, Np, 100.0 * (Np - N) / N, wl.nsh, wl.worst_err, ws::kWsE4 ? 1 : 0, (use_morton || deg_bucket > 0) ? 1 : 0, deg_bucket,
                    o.L, Sp, C0, l0sb ? (c0nl == 2 ? "+sb2" : "+sb") : ((l0dir && l0quad) ? "+dir+quad" : (l0dir ? "+dir" : (l0quad ? "+quad" : ""))), C, K2, K3, H,
                    two_l ? "B2-V" : (b2r ? "B2-R" : (b2p ? "B2-P" : "1L")), wl.e1_pa, wl.pad1, e2_disp, wl.pad2, wl.e0_pa);

        // Permute per-atom ZBL inputs to sorted order
        std::vector<float> hFz, hsw, hez;
        if (ws_lite) {
            const int n1 = one[0].n;
            hFz.resize(3 * (size_t)N); hsw.resize((size_t)N); hez.resize((size_t)N);
            for (int c = 0; c < nc; ++c) {
                std::copy(hFz1.begin(), hFz1.end(), hFz.begin() + 3 * (size_t)c * n1);
                std::copy(hsw1.begin(), hsw1.end(), hsw.begin() + (size_t)c * n1);
                std::copy(hez1.begin(), hez1.end(), hez.begin() + (size_t)c * n1);
            }
        } else {
            m.bFz.down(hFz, 3 * (size_t)N); m.bsw.down(hsw, (size_t)N); m.bez.down(hez, (size_t)N);
        }
        std::vector<float> hFz_s(3 * (size_t)Np, 0.0f), hsw_s((size_t)Np, 0.0f), hez_s((size_t)Np, 0.0f);
        for (int i = 0; i < Np; ++i) {
            int oi = wl.perm[i];
            if (oi >= 0) {
                hFz_s[3 * i + 0] = hFz[3 * oi + 0]; hFz_s[3 * i + 1] = hFz[3 * oi + 1]; hFz_s[3 * i + 2] = hFz[3 * oi + 2];
                hsw_s[i] = hsw[oi]; hez_s[i] = hez[oi];
            }
        }
        bool has_sw = (m.Ez > 0);
        for (int i = 0; !has_sw && i < N; ++i) {
            if (hsw[i] != 1.0f || hez[i] != 0.0f || hFz[3*i+0] != 0.0f || hFz[3*i+1] != 0.0f || hFz[3*i+2] != 0.0f) has_sw = true;
        }
        const int dg_mode = std::getenv("LOUPT_WS_DG") ? std::atoi(std::getenv("LOUPT_WS_DG")) : 0;  // 0=FP32(PREC3), 1=FP16(PREC1), 2=FP16(PREC2)
        const int dm_fp16 = b2v_tl ? 1 : (std::getenv("LOUPT_WS_DM") ? std::atoi(std::getenv("LOUPT_WS_DM")) : 1);  // 0=FP32, 1=FP16
        const char* rep_env = std::getenv("LOUPT_WS_REPLAY");
        const bool rep_shape = ok_l2_c4 && use_two_l_l1 && C0 == 0 && nb == 4 && C == 16 && K2 == 8 && K3 == 8 && !o.l1_gram && dg_mode > 0;
        int ang_replay = 0;
        if (rep_env) {
            const int req = std::atoi(rep_env);
            if (rep_shape && ((req == 1 && (Sp == 2 || Sp == 3)) || (req == 2 && Sp == 2))) ang_replay = req;
        } else if (rep_shape && (Sp == 2 || Sp == 3)) {
            ang_replay = 1;
        }
        Buf<int> d_perm, d_blkz, d_zs, d_wo1, d_wo2, d_row0, d_row2, d_row2_near, d_rowt, d_rcvs, d_snds;
        Buf<float4> d_pos, d_sh, d_v1, d_v2, d_sp0, d_dSP0, d_vs, d_dVs, d_dGsp_f, d_dGc0_f, d_b2r_f, d_b2r_f0, d_b2r_f1, d_dsend_dir, d_dsend_dir_zero, d_Gvx, d_dGvx_f, d_sb_fbar_f;
        Buf<uint4> d_Hh, d_Sd, d_send_q, d_dsend_q, d_send_q1, d_dsend_q1, d_Vr, d_dVr, d_b2r_sendQ, d_b2r_dSendQ, d_b2r_Qr, d_b2r_dQr, d_PQ1, d_PQ2, d_dM_ab, d_dHh, d_dGsp_16, d_dGc0_16, d_dSP0_16, d_b2p16, d_rbar_q, d_rbar_q1, d_sq0_16, d_dSQ0_16, d_dGvx_16, d_sb_dsilu_16, d_sb_fbar_16;
        Buf<uint2> d_Sd_tc, d_PQ1_tc, d_PQ2_tc;
        Buf<uint32_t> d_il0, d_il2, d_ilt, d_e1, d_e2, d_send_vz, d_dsend_vz, d_dsend_vz1, d_dM_z, d_rbar_z, d_rbar_z1;
        Buf<float> d_Fzs, d_sws, d_ezs, d_Eml, d_et, d_Fs, d_F_rel, d_Eg, d_s0, d_dS0, d_sq0_f, d_dSQ0_f, d_xm, d_dXm, d_dM32, d_sb_dsilu_f;
        d_perm.up(wl.perm); d_blkz.up(wl.blk_z); d_zs.up(wl.z_sort);
        d_pos.up(wl.pos_s); d_sh.up(wl.sh);
        d_wo1.up(wl.wo1); d_v1.up(wl.v1); d_e1.up(wl.e1);
        if (C0 > 0) {
            d_row0.up(wl.row0); d_il0.up(wl.il0);
            if (has_k0p) {
                const int n_sp = std::max(C0, cv0);
                d_sp0.alloc((size_t)Np * n_sp);
                if (dg_mode == 0) d_dSP0.alloc((size_t)Np * n_sp);
                else              d_dSP0_16.alloc(std::max((size_t)Np * (C0 == 4 ? 2 : 1), (size_t)(Np / 2) * n_sp));
            }
            if (!l0dir) {
                const int n_s0 = std::max(C0, c0nl);
                d_s0.alloc((size_t)Np * n_s0); d_dS0.alloc((size_t)Np * n_s0);
            }
            if (l0sb) {
                if (dg_mode == 0) {
                    d_sb_dsilu_f.alloc((size_t)Np * 16);
                    d_sb_fbar_f.alloc((size_t)S * Np * (m.D.l0r2 ? 2 : 1));
                } else {
                    d_sb_dsilu_16.alloc((size_t)Np * 2);
                    d_sb_fbar_16.alloc((size_t)S * Np);  // uint4 for l0r2, >= uint2 for !l0r2
                }
            }
            if (l0vec) {
                const int nsl = (o.L == 2) ? 12 : 4;
                d_Gvx.alloc((size_t)n_vch * nsl * Np);
                if (dg_mode == 0) d_dGvx_f.alloc((size_t)n_vch * Np * nsl);
                else              d_dGvx_16.alloc((size_t)n_vch * Np * (nsl / 2));
            }
            if (l0quad) {
                if (dg_mode == 0) { d_sq0_f.alloc((size_t)Np * 5); d_dSQ0_f.alloc((size_t)Np * 5); }
                else              { d_sq0_16.alloc((size_t)Np); d_dSQ0_16.alloc((size_t)Np); }
            }
        }
        if (two_l) { d_wo2.up(wl.wo2); d_v2.up(wl.v2); d_e2.up(wl.e2); }
        if (sep_b2p || sep_b2r) {
            d_row2.up(wl.row2); d_il2.up(wl.il2);
            if (b2r_band_split && !wl.row2_near.empty()) d_row2_near.up(wl.row2_near);
        }
        if (sep_tail) { d_rowt.up(wl.rowt); d_ilt.up(wl.ilt); }
        if (m.Ez > 0) {
            std::vector<int> hrc; m.brcv.down(hrc, (size_t)m.E);
            std::vector<int> hrc_s((size_t)m.E), hsn_s((size_t)m.E);
            for (int e = 0; e < m.E; ++e) { hrc_s[e] = wl.inv[hrc[e]]; hsn_s[e] = wl.inv[hsnd[e]]; }
            d_rcvs.up(hrc_s); d_snds.up(hsn_s);
        }
        // Release ~8-12 GB of FP32 trainer scratch before WS/MD allocates (m.p/e0z/bzedge/bdsw kept intact!)
        m.free_ws_scratch();
        d_Fzs.up(hFz_s); d_sws.up(hsw_s); d_ezs.up(hez_s);
        d_Eml.alloc((size_t)Np); d_et.alloc((size_t)Np); d_Fs.alloc(3 * (size_t)Np); d_Eg.alloc(1);
        if (use_two_l_l1) {
            const int HB = H / 8;
            d_Hh.alloc((size_t)Np * HB); d_dHh.alloc((size_t)Np * HB);
            d_send_q.alloc((size_t)(b2r && Cq == 1 ? 2 : 1) * Np); d_send_vz.alloc((size_t)Np);
            d_dsend_q.alloc((size_t)Np); d_dsend_vz.alloc((size_t)Np);
            const int n_vr_sl = ((two_l || b2r_use_vr) && Crv > 2) ? 2 : 1;
            d_Vr.alloc((size_t)n_vr_sl * Np); d_dVr.alloc((size_t)n_vr_sl * Np);
            if (b2r) {
                d_dVr.zero((size_t)n_vr_sl * Np, m.st);
                if (Cq == 1) {
                    d_b2r_sendQ.alloc((size_t)Np); d_b2r_dSendQ.alloc((size_t)Np); d_b2r_dSendQ.zero((size_t)Np, m.st);
                }
                if (b2r_use_qr) {
                    d_b2r_Qr.alloc((size_t)Crq * Np); d_b2r_dQr.alloc((size_t)Crq * Np); d_b2r_dQr.zero((size_t)Crq * Np, m.st);
                }
                const bool q4d2q1 = (Cm == 4 && Cv == 2 && Cq == 1);
                const bool cv2e2  = (Cv == 2 && Cq == 0 && o.b2r_efg > 0);
                const bool q4d1e1 = (Cm == 4 && Cv == 1 && Cq == 0 && o.b2r_efg > 0);
                const bool rbar3  = (Cm == 4 && Cv == 2) || q4d1e1 || (Cm == 2 && Cv == 1 && (Cq == 1 || o.b2r_efg > 0));
                const int b2r_f_sl = cv2e2 ? 5 : ((q4d2q1 || (Cm == 2 && Cv == 1 && b2r_ct_v == 2)) ? 4 : 3);
                d_b2r_f.alloc((size_t)Np * b2r_f_sl);
                d_rbar_q.alloc((size_t)Np * ((q4d2q1 || cv2e2) ? 4 : (rbar3 ? 3 : 1))); d_rbar_z.alloc((size_t)Np);
                d_dsend_dir.alloc((size_t)Np * (q4d2q1 ? 4 : 3));
                if (o.b2r_iter == 2) {
                    const int cmr = m.b2r_cm_rel_v(), cvr = m.b2r_cv_rel_v();
                    if (!(Cm == 2 && Cv == 1 && Cq == 1 && cmr == 2 && (cvr == 0 || cvr == 1)))
                        die("LOUPT_WS --b2r-iter 2 currently supports Cm=2, Cv=1, Cq=1, Cmr=2, Cvr=0|1 only");
                    d_b2r_f0.alloc((size_t)Np * b2r_f_sl);
                    d_send_q1.alloc((size_t)Np);
                    d_rbar_q1.alloc((size_t)Np);
                    d_dsend_q1.alloc((size_t)Np);
                    d_F_rel.alloc(3 * (size_t)Np);
                    if (cvr > 0) {
                        d_b2r_f1.alloc((size_t)Np * 2);
                        d_rbar_z1.alloc((size_t)Np);
                        d_dsend_vz1.alloc((size_t)Np);
                        d_dsend_dir_zero.alloc((size_t)Np * 2);
                        d_dsend_dir_zero.zero((size_t)Np * 2, m.st);
                    }
                }
            } else {
                d_dM_ab.alloc((size_t)Np * 2); d_dM_z.alloc((size_t)Np); d_dM32.alloc((size_t)Np * 18);
            }
            if (ok_l2_c4) {
                const int ntiles = Np / 16;
                d_Sd_tc.alloc((size_t)ntiles * HB * 32);
                const size_t pq1_sz = (ang_replay == 1 && Sp == 2) ? ((size_t)ntiles * 3 * 32)
                                    : (ang_replay > 0)             ? ((size_t)ntiles * 3 * 2 * 32)
                                                                   : ((size_t)ntiles * 3 * (np1 / 8) * 32);
                const size_t pq2_sz = (ang_replay == 1 && Sp == 2) ? ((size_t)ntiles * 5 * 32)
                                    : (ang_replay > 0)             ? ((size_t)ntiles * 5 * 2 * 32)
                                                                   : ((size_t)ntiles * 5 * (np2 / 8) * 32);
                d_PQ1_tc.alloc(pq1_sz);
                d_PQ2_tc.alloc(pq2_sz);
            } else {
                d_Sd.alloc((size_t)Np * HB);
                d_PQ1.alloc((size_t)Np * (o.L == 2 ? (K2 == 8 ? 12 : 6) : ((K2 == 8 && !o.l1_gram) ? 6 : 3)));
                if (o.L == 2) d_PQ2.alloc((size_t)Np * (K2 == 8 ? 20 : 10));
            }
        } else if (b2p) {
            d_xm.alloc((size_t)Np * Cm); d_dXm.alloc((size_t)Np * Cm);
            if (Cv > 0) { d_vs.alloc((size_t)Np); d_dVs.alloc((size_t)Np); }
            if (o.L == 2 && Cm == 2 && Cv == 1 && dg_mode > 0) d_b2p16.alloc((size_t)Np);
            if (ok_l2_c4) {
                const int ntiles = Np / 16;
                d_Sd_tc.alloc((size_t)ntiles * (H / 8) * 32);
                d_PQ1_tc.alloc((size_t)ntiles * 3 * (np1 / 8) * 32);
                d_PQ2_tc.alloc((size_t)ntiles * 5 * (np2 / 8) * 32);
            } else {
                const int HB = H / 8;
                d_Sd.alloc((size_t)Np * HB);
                d_PQ1.alloc((size_t)Np * (o.L == 2 ? (K2 == 8 ? 12 : 6) : (K2 == 8 ? 6 : 3)));
                if (o.L == 2) d_PQ2.alloc((size_t)Np * (K2 == 8 ? 20 : 10));
            }
        }
        const int g_f4 = (o.L == 2) ? 9 : 4, g_u4 = (o.L == 2) ? 5 : 2;
        if (Sp > 0) {
            const int sp_slots = Sp * (nb / 4);
            if (dg_mode == 0) d_dGsp_f.alloc((size_t)sp_slots * Np * g_f4);
            else              d_dGsp_16.alloc((size_t)sp_slots * Np * g_u4);
        }
        if (C0 > 0) {
            if (dg_mode == 0) d_dGc0_f.alloc((size_t)Np * C0 * g_f4);
            else              d_dGc0_16.alloc((size_t)Np * C0 * g_u4);
        }

        Buf<uint2> d_eq_ev16, d_eq_evb16;
        Buf<uint32_t> d_eq_eq16, d_eq_eqb16;
        if (o.l1_eqgate > 0) {
            d_eq_ev16.alloc((size_t)3 * Np); d_eq_evb16.alloc((size_t)3 * Np);
            if (o.L == 2) { d_eq_eq16.alloc((size_t)5 * Np); d_eq_eqb16.alloc((size_t)5 * Np); }
        }
        // V5 Tensor-Core packed weight tables for ok_l2_c4 (uint4 for dg_mode==0 PREC=3, uint2 for dg_mode>=1 PREC=1/2)
        Buf<uint4> dTC4_C0, dTC4_C1, dTC4_C2, dTC4_C1V, dTC4_C1Ev, dTC4_C2Q, dTC4_W1, dTC4_W1T, dTC4_C0T, dTC4_C1T, dTC4_C2T;
        Buf<uint2> dTC2_C0, dTC2_C1, dTC2_C2, dTC2_C1V, dTC2_C1Ev, dTC2_C2Q, dTC2_W1, dTC2_W1T, dTC2_C0T, dTC2_C1T, dTC2_C2T;
        if (ok_l2_c4) {
            const int din_p = (Din + 15) / 16 * 16;
            auto pack_up = [&](auto& dst4, auto& dst2, auto fn) {
                if (dg_mode == 0) { std::vector<uint4> v; fn(v, true);  dst4.up(v); }
                else              { std::vector<uint2> v; fn(v, false); dst2.up(v); }
            };
            auto do_pack = [](auto& out, bool is4, const float* B, int Kr, int Nr, int ldb, int KP, int NP_, bool tr) {
                if constexpr (std::is_same_v<std::decay_t<decltype(out)>, std::vector<uint4>>) ws::ws_pack_b(B, Kr, Nr, ldb, KP, NP_, tr, out);
                else                                                                           ws::ws_pack_b_hi(B, Kr, Nr, ldb, KP, NP_, tr, out);
                (void)is4;
            };
            pack_up(dTC4_C0,  dTC2_C0,  [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1_0.data()  + (size_t)z*SNc*C,   SNc, C,   C,   16,  C,   false); });
            pack_up(dTC4_C1,  dTC2_C1,  [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1F_1.data() + (size_t)z*SNc*np1, SNc, np1, np1, 16,  np1, false); });
            pack_up(dTC4_C2,  dTC2_C2,  [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1F_2.data() + (size_t)z*SNc*np2, SNc, np2, np2, 16,  np2, false); });
            if (use_two_l_l1)
                pack_up(dTC4_C1V, dTC2_C1V, [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1V_tc.data() + (size_t)z*SNc*6, SNc, 6, 6, 16, 8, false); });
            else if (b2p && Cv > 0)
                pack_up(dTC4_C1V, dTC2_C1V, [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1V.data() + (size_t)z*SNc*Cv, SNc, 1, Cv, 16, 8, false); });
            if (o.l1_eqgate > 0)
                pack_up(dTC4_C1Ev, dTC2_C1Ev, [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1Ev.data() + (size_t)z*SNc*4, SNc, 4, 4, 16, 8, false); });
            if ((b2r && (Cq == 1 || b2r_use_qr)) || o.l1_eqgate > 0)
                pack_up(dTC4_C2Q, dTC2_C2Q, [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1Q6.data() + (size_t)z*SNc*6, SNc, 6, 6, 16, 8, false); });
            pack_up(dTC4_W1,  dTC2_W1,  [&](auto& v, bool f){ do_pack(v, f, hW1.data(), Din, H,   H, din_p, H,   false); });
            pack_up(dTC4_W1T, dTC2_W1T, [&](auto& v, bool f){ do_pack(v, f, hW1.data(), H,   Din, H, H,     Din, true);  });
            pack_up(dTC4_C0T, dTC2_C0T, [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1_0.data()  + (size_t)z*SNc*C,   C,   SNc, C,   16,    16,  true); });
            const int np1_p = (np1 + 15) / 16 * 16, np2_p = (np2 + 15) / 16 * 16;
            pack_up(dTC4_C1T, dTC2_C1T, [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1F_1.data() + (size_t)z*SNc*np1, np1, SNc, np1, np1_p, 16,  true); });
            pack_up(dTC4_C2T, dTC2_C2T, [&](auto& v, bool f){ for (int z=0; z<S; ++z) do_pack(v, f, hC1F_2.data() + (size_t)z*SNc*np2, np2, SNc, np2, np2_p, 16,  true); });
        }

        ws::WsWeights W{};
        W.S = S; W.Sp = Sp; W.C0 = C0; W.Fc = Fc; W.L = o.L; W.nb = nb; W.nb0 = nb0; W.nb2 = nb2;
        W.C = C; W.K2 = K2; W.K3 = K3; W.H = H; W.Cm = Cm; W.Cv = Cv; W.Cq = Cq; W.H2 = H2; W.Din = Din; W.D2f = D2f;
        W.Crv = Crv; W.Crq = Crq; W.b2r_npol_v = b2r_npol_v; W.eq_Ng = (o.l1_eqgate > 0) ? m.eqg_ng() : 0; W.b2r_efg = o.b2r_efg; W.b2r_sp = o.b2r_sp;
        W.two_l = two_l; W.b2p = b2p; W.b2r = b2r; W.b2r_x = (o.b2r_x != 0); W.b2r_dq = (o.b2r_dq != 0); W.b2r_vr = b2r_use_vr; W.b2r_use_qr = b2r_use_qr; W.b2r_t3 = (o.b2r_t3 > 0); W.l2_rv_on = (o.l2_rv > 0); W.l2_rq_on = (o.l2_rq > 0); W.l2_skip = (o.l2_skip > 0); W.l1_eqgate = (o.l1_eqgate > 0); W.b2v_tl = b2v_tl; W.l0cs = o.l0cs != 0; W.l0dir = l0dir; W.l0quad = l0quad; W.l0vec = l0vec; W.tail_on = tail_on; W.tail_same_r0 = tail_same_r0;
        W.basis_r2 = (o.basis_r2 != 0);
        W.l1_gram = (o.l1_gram > 0);
        W.sto_cap = (S == 3) && std::getenv("LOUPT_WS_STO_CAP") && std::atoi(std::getenv("LOUPT_WS_STO_CAP")) != 0;
        W.sto_cap_w = std::getenv("LOUPT_WS_STO_CAP_W") ? (float)std::atof(std::getenv("LOUPT_WS_STO_CAP_W")) : 0.10f;
        if (W.sto_cap && !ws::kWsStoCap) die("LOUPT_WS_STO_CAP=1 requires building with -DLOUPT_WS_ENABLE_STOCAP=1");
        W.l0vec_n = (uint8_t)cv0; W.l0s2_n = (uint8_t)l0s2_n;
        W.rc1 = (float)m.o.rc1; W.irc1 = 1.0f / W.rc1;
        W.rc2 = (two_l || b2p || b2r) ? (float)(b2p ? b2p_rc : m.o.rc2) : 1.0f; W.irc2 = 1.0f / W.rc2;
        W.ron2 = (two_l || b2p) ? (float)m.o.ron2 : 0.0f; W.iwid2 = (W.ron2 > 0.0f) ? (1.0f / (W.rc2 - W.ron2)) : 0.0f;
        W.s_on2 = (W.ron2 > 0.0f) ? ((W.ron2 * W.irc2) * (W.ron2 * W.irc2)) : 0.0f;
        W.isw2  = (W.s_on2 > 0.0f) ? (1.0f / (1.0f - W.s_on2)) : 0.0f;
        W.r0 = (float)o.r0; W.ir0 = C0 > 0 ? (1.0f / W.r0) : 0.0f;
        W.k0_ni = k0_ni; W.k0_r02 = (float)(o.r0 * o.r0);
        W.k0_s0 = (float)k0_s0; W.k0_A = (float)k0_A; W.k0_twoAs0 = (float)(2.0 * k0_A * k0_s0);
        W.k0tab = C0 > 0 ? dk0tab.p : nullptr;
        W.k0ptab = (C0 > 0 && has_k0p) ? dk0ptab.p : nullptr;
        W.k0qtab = (C0 > 0 && l0quad) ? dk0qtab.p : nullptr;
        W.k0_ni16 = k0_ni16; W.k0_A16 = (float)k0_A16; W.k0_twoAs0_16 = (float)(2.0 * k0_A16 * k0_s0);
        W.k0tab16 = C0 > 0 ? dk0tab16.p : nullptr;
        W.k0ptab16 = (C0 > 0 && has_k0p) ? dk0ptab16.p : nullptr;
        W.k0qtab16 = (C0 > 0 && l0quad) ? dk0qtab16.p : nullptr;
        W.sq0_f = (l0quad && dg_mode == 0) ? d_sq0_f.p : nullptr;
        W.sq0_16 = (l0quad && dg_mode >= 1) ? d_sq0_16.p : nullptr;
        W.dSQ0_f = (l0quad && dg_mode == 0) ? d_dSQ0_f.p : nullptr;
        W.dSQ0_16 = (l0quad && dg_mode >= 1) ? d_dSQ0_16.p : nullptr;
        W.C1v_0 = l0vec ? dC1v_0.p : nullptr;
        W.C1vF_1 = l0vec ? dC1vF_1.p : nullptr;
        W.C1vF_2 = (l0vec && o.L == 2) ? dC1vF_2.p : nullptr;
        W.C1vV = l0vec ? dC1vV.p : nullptr;
        W.Gvx = l0vec ? d_Gvx.p : nullptr;
        W.dGvx_f = (l0vec && dg_mode == 0) ? d_dGvx_f.p : nullptr;
        W.dGvx_16 = (l0vec && dg_mode >= 1) ? d_dGvx_16.p : nullptr;
        W.ttab64 = tail_on ? dtab64.p : nullptr;
        W.C1Vr2  = ((two_l || b2r_use_vr) && Crv > 2) ? dC1Vr2.p : nullptr;
        W.u2lin  = (o.l2_skip > 0) ? ((b2r && H2 > 0) ? m.par(m.iu2lin) : (b2v_wave10_ok ? dU2lin_tl.p : nullptr)) : nullptr;
        W.b2r_sendQ  = (b2r && Cq == 1) ? d_b2r_sendQ.p : nullptr;
        W.b2r_dSendQ = (b2r && Cq == 1) ? d_b2r_dSendQ.p : nullptr;
        W.b2r_Qr     = b2r_use_qr ? d_b2r_Qr.p : nullptr;
        W.b2r_dQr    = b2r_use_qr ? d_b2r_dQr.p : nullptr;
        W.C1Ev       = (o.l1_eqgate > 0) ? dC1Ev.p : nullptr;
        W.C1Eq       = (o.l1_eqgate > 0 && o.L == 2) ? dC1Eq.p : nullptr;
        W.Weqg       = (o.l1_eqgate > 0) ? m.par(m.iWeqg) : nullptr;
        W.beqg       = (o.l1_eqgate > 0) ? m.par(m.ibeqg) : nullptr;
        W.eq_ev16    = (o.l1_eqgate > 0) ? d_eq_ev16.p : nullptr;
        W.eq_eq16    = (o.l1_eqgate > 0 && o.L == 2) ? d_eq_eq16.p : nullptr;
        W.eq_evb16   = (o.l1_eqgate > 0) ? d_eq_evb16.p : nullptr;
        W.eq_eqb16   = (o.l1_eqgate > 0 && o.L == 2) ? d_eq_eqb16.p : nullptr;
        if (ok_l2_c4) {
            W.tc_C0   = (dg_mode == 0) ? (const void*)dTC4_C0.p  : (const void*)dTC2_C0.p;
            W.tc_C1   = (dg_mode == 0) ? (const void*)dTC4_C1.p  : (const void*)dTC2_C1.p;
            W.tc_C2   = (dg_mode == 0) ? (const void*)dTC4_C2.p  : (const void*)dTC2_C2.p;
            W.tc_C1V  = (dg_mode == 0) ? (const void*)dTC4_C1V.p : (const void*)dTC2_C1V.p;
            W.tc_C1Ev = (o.l1_eqgate > 0) ? ((dg_mode == 0) ? (const void*)dTC4_C1Ev.p : (const void*)dTC2_C1Ev.p) : nullptr;
            W.tc_C2Q  = ((b2r && (Cq == 1 || b2r_use_qr)) || o.l1_eqgate > 0) ? ((dg_mode == 0) ? (const void*)dTC4_C2Q.p : (const void*)dTC2_C2Q.p) : nullptr;
            W.C1Q     = (b2r && Cq == 1) ? dC1Q.p : nullptr;
            W.C1Qr    = b2r_use_qr ? dC1Qr.p : nullptr;
            W.C1Qr2   = (b2r_use_qr && Crq > 1) ? dC1Qr2.p : nullptr;
            W.tc_W1   = (dg_mode == 0) ? (const void*)dTC4_W1.p  : (const void*)dTC2_W1.p;
            W.tc_W1T = (dg_mode == 0) ? (const void*)dTC4_W1T.p : (const void*)dTC2_W1T.p;
            W.tc_C0T = (dg_mode == 0) ? (const void*)dTC4_C0T.p : (const void*)dTC2_C0T.p;
            W.tc_C1T = (dg_mode == 0) ? (const void*)dTC4_C1T.p : (const void*)dTC2_C1T.p;
            W.tc_C2T = (dg_mode == 0) ? (const void*)dTC4_C2T.p : (const void*)dTC2_C2T.p;
        }
        W.b2p_ni = b2p_ni; W.b2p_rc2 = (float)(b2p_rc * b2p_rc);
        W.b2p_idu = b2p ? (float)(b2p_ni / (b2p_rc * b2p_rc)) : 0.0f;
        W.b2ptab = b2p ? db2ptab.p : nullptr;
        W.b2ptab16_01 = (b2p && Cm >= 2) ? db2ptab16_01.p : nullptr;
        W.b2ptab16_23 = (b2p && (Cm == 4 || (Cm == 2 && Cv == 1))) ? db2ptab16_23.p : nullptr;
        W.b2ptab16_4  = (b2p && (Cm == 1 || (Cm == 2 && Cv == 1))) ? db2ptab16_4.p : nullptr;
        W.ttab16_128  = (tail_same_b2p || tail_same_b2r || tail_diff_b2r) ? dtab16.p : nullptr;
        W.b2r_ni = b2r_ni; W.b2r_rc2 = (float)(b2r_rc * b2r_rc);
        W.b2r_idu = b2r ? (float)(b2r_ni / (b2r_rc * b2r_rc)) : 0.0f;
        W.b2rtab16_01 = b2r ? db2rtab16_01.p : nullptr;
        W.b2rtab16_23 = (b2r && (Cm == 4 || Cv == 1)) ? db2rtab16_23.p : nullptr;
        W.b2rtab16_45 = (b2r && (Cv == 2 || (Cm == 4 && Cv == 1))) ? db2rtab16_45.p : nullptr;
        W.b2rtab16_67 = (b2r && Cv == 2) ? db2rtab16_67.p : nullptr;
        W.b2rtab16_89 = (b2r && Cv == 2) ? db2rtab16_89.p : nullptr;
        W.b2rtab16_u2 = (b2r && Cv == 1) ? db2rtab16_u2.p : nullptr;
        W.b2rtab16_q01 = (b2r && (Cq == 1 || (o.b2r_efg > 0 && b2r_ct_v > 0))) ? db2rtab16_q01.p : nullptr;
        W.b2rtab16_qu2 = (b2r && Cq == 1) ? db2rtab16_qu2.p : nullptr;
        W.b2rtab16_dq  = (b2r && ((Cq == 1 && o.b2r_dq) || (Cq == 0 && o.b2r_efg > 0 && Cv >= 1))) ? db2rtab16_dq.p : nullptr;
        W.b2rtab16_dq1 = (b2r && Cq == 0 && o.b2r_efg > 0 && Cv == 2) ? db2rtab16_dq1.p : nullptr;
        W.l1_idu = (o.rr == 4) ? (o.basis_r2 ? ((float)ws::WS_L1_PR_NI / (W.rc1 * W.rc1)) : ((float)ws::WS_L1_PR_NI / W.rc1))
                               : ((!o.basis_r2 && (nb == 4 || nb == 8)) ? (64.0f / W.rc1) : 0.0f);
        W.l1_pair_rtab = (o.rr == 4);
        W.l1rtab_f = (o.rr == 4 || (!o.basis_r2 && (nb == 4 || nb == 8))) ? dl1rtab_f.p : nullptr;
        W.zs = d_zs.p;
        W.b2r_iter = b2r ? o.b2r_iter : 1;
        W.b2r_cm_rel = b2r ? m.b2r_cm_rel_v() : 0;
        W.b2r_cv_rel = b2r ? m.b2r_cv_rel_v() : 0;
        W.b2r_Wrels = (b2r && o.b2r_iter == 2) ? m.par(m.iWrels) : nullptr;
        W.b2r_Wrelv = (b2r && o.b2r_iter == 2 && m.iWrelv >= 0) ? m.par(m.iWrelv) : nullptr;
        W.Wpol = (b2r && H2 == 0) ? dWpol.p : nullptr;
        W.bpol = (b2r && H2 == 0) ? m.par(m.ibpol) : nullptr;
        W.warp = (float)o.warp; W.scale = (float)m.scale;
        W.tail_ni = tail_ni; W.tail_rt2 = (float)(o.tail_rc * o.tail_rc);
        W.tail_idu = tail_on ? (float)(tail_ni / (o.tail_rc * o.tail_rc)) : 0.0f;
        W.C1_0 = dC1_0.p; W.C1F_1 = dC1F_1.p; W.C1F_2 = dC1F_2.p; W.C1V = dC1V.p;
        W.W1 = dW1.p; W.alpha = dAl.p; W.u1 = m.par(m.iu);
        if (b2r) { W.Wx = dWx_pad.p; W.bx = dBx_pad.p; }
        else if (two_l || b2p) { W.Wx = m.par(m.iWx); W.bx = m.par(m.ibx); }
        if (two_l) {
            W.W2 = m.par(m.iW2);
            W.Wvd = (b2v_tl && Cv == 1) ? nullptr : m.par(m.iWvd);
            W.Wvt = (b2v_tl && Cv == 1) ? dWvt_pad.p : m.par(m.iWvt);
            W.Wvl = (b2v_tl && Cv == 1) ? dWvl_pad.p : m.par(m.iWvl);
            W.Wvg = (b2v_tl && Cv == 1) ? nullptr : m.par(m.iWvg);
            W.W3 = dW3.p; W.al2 = m.par(m.ial2); W.u2 = m.par(m.iu2);
        } else if (b2r && H2 > 0) {
            W.W3 = dW3.p; W.al2 = m.par(m.ial2); W.u2 = m.par(m.iu2);
        }
        W.W0s = dW0s.p; W.W0b = o.l0cs ? dW0b.p : nullptr; W.ttab = tail_on ? dtab.p : nullptr;
        W.pos_s = d_pos.p; W.sh = d_sh.p;
        W.eid1 = d_e1.p; W.eid2 = two_l ? d_e2.p : nullptr;

        int cc_maj = 0; cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
        // V24b-K2: Arch-optimal L=1 fuse_dg: wins -2.4..-6.0% on sm_120 (RTX 5060 Ti) and on sm_80 !b2v_tl; unfused wins -0.033..-0.044 ns on sm_100 (B200)!
        const int fuse_dg = std::getenv("LOUPT_WS_FUSE_DG") ? std::atoi(std::getenv("LOUPT_WS_FUSE_DG")) : ((cc_maj >= 12 && o.L == 1) ? 1 : ((cc_maj == 8 && !b2v_tl) ? 1 : 0));
        const int use_sgi = std::getenv("LOUPT_WS_SGI") ? std::atoi(std::getenv("LOUPT_WS_SGI")) : (cc_maj >= 10 ? 1 : 0);
        const int use_hfma2 = std::getenv("LOUPT_WS_HFMA2") ? std::atoi(std::getenv("LOUPT_WS_HFMA2")) : (((C0 == 0 && !b2r && cc_maj >= 8) || (o.warp == 0.0 && cc_maj >= 10)) ? 1 : 0);
        const int carve_smem = std::getenv("LOUPT_WS_SMEM_CARVE") ? std::atoi(std::getenv("LOUPT_WS_SMEM_CARVE")) : 0;
        const int use_b2p16 = std::getenv("LOUPT_WS_B2P16") ? std::atoi(std::getenv("LOUPT_WS_B2P16")) : (dg_mode >= 1 ? 1 : 0);
        const bool b2p_f16 = b2p && (use_b2p16 != 0);
        const bool b2p_fuse_tail = b2p_f16 && tail_same_b2p;
        const bool b2r_fuse_tail = b2r && (tail_same_b2r || tail_diff_b2r);
        const bool b2r_fuse_tail_diff = b2r && tail_diff_b2r;
        const bool do_sep_tail = sep_tail && !b2p_fuse_tail && !b2r_fuse_tail;
        const int use_a3h2 = std::getenv("LOUPT_WS_A3H2") ? std::atoi(std::getenv("LOUPT_WS_A3H2")) : (dm_fp16 ? 1 : 0);
        const bool a3_h2 = two_l && (dm_fp16 != 0) && (use_a3h2 != 0);
        const bool do_fuse_dg = (fuse_dg != 0) && two_l && (o.L == 1) && !o.l1_eqgate && (dm_fp16 == 1) && (!b2v_tl || (W.basis_r2 && dg_mode < 2)) && (C == 8 || C == 16);
        const bool fuse_eg = (m.Ez == 0) && (!tail_on || tail_same_r0 || sep_tail) && (two_l || b2p || b2r || C0 > 0 || sep_tail);
        const int b32 = Np / 32, b64 = Np / 64, b128 = Np / 128;
        const int* b2p_row = (b2p_same_r0 || b2r_same_r0) ? d_row0.p : d_row2.p;
        const uint32_t* b2p_il = (b2p_same_r0 || b2r_same_r0) ? d_il0.p : d_il2.p;
        cudaEvent_t ew[8];
        for (auto& e : ew) CK(cudaEventCreate(&e));

        ws::WsLaunchCtx ctx{};
        ctx.Np = Np; ctx.b32 = b32; ctx.b64 = b64; ctx.b128 = b128;
        ctx.S = S; ctx.Sp = Sp; ctx.C0 = C0; ctx.C = C; ctx.H = H; ctx.H2 = H2; ctx.Cm = Cm; ctx.Cv = Cv; ctx.Cq = Cq; ctx.L = o.L; ctx.b2r_efg = o.b2r_efg; ctx.b2r_sp = o.b2r_sp;
        ctx.b2r_far_cm = o.b2r_far_cm; ctx.b2r_far_cv = o.b2r_far_cv; ctx.b2r_far_ct = o.b2r_far_ct; ctx.b2r_rband = o.b2r_rband;
        ctx.b2r_iter = b2r ? o.b2r_iter : 1; ctx.b2r_cm_rel = W.b2r_cm_rel; ctx.b2r_cv_rel = W.b2r_cv_rel;
        ctx.b2r_tile = std::getenv("LOUPT_WS_B2RB_TILE") ? std::atoi(std::getenv("LOUPT_WS_B2RB_TILE")) : 0;
        ctx.dg_mode = dg_mode; ctx.dm_fp16 = dm_fp16; ctx.carve_smem = carve_smem; ctx.Ez = m.Ez; ctx.ang_replay = ang_replay;
        ctx.l0dir = l0dir; ctx.l0quad = l0quad; ctx.l0vec = l0vec; ctx.two_l = two_l; ctx.use_two_l_l1 = use_two_l_l1;
        ctx.b2p = b2p; ctx.b2r = b2r; ctx.b2r_x = (o.b2r_x != 0); ctx.b2r_dq = (o.b2r_dq != 0); ctx.b2r_vr = b2r_use_vr; ctx.b2r_t3 = (o.b2r_t3 > 0); ctx.b2v_tl = b2v_tl; ctx.ok_l2_c4 = ok_l2_c4;
        ctx.has_sw = has_sw; ctx.b2p_f16 = b2p_f16; ctx.b2p_fuse_tail = b2p_fuse_tail; ctx.b2r_fuse_tail = b2r_fuse_tail; ctx.b2r_fuse_tail_diff = b2r_fuse_tail_diff;
        ctx.a3_h2 = a3_h2; ctx.do_fuse_dg = do_fuse_dg; ctx.use_sgi = use_sgi; ctx.use_hfma2 = use_hfma2;
        ctx.tail_on = tail_on; ctx.tail_same_r0 = tail_same_r0; ctx.do_sep_tail = do_sep_tail; ctx.fuse_eg = fuse_eg;
        ctx.first_run = true; ctx.st = m.st; ctx.W = W;
        ctx.sb.on = l0sb;
        if (l0sb) {
            ctx.sb.l0r2 = (m.D.l0r2 != 0);
            ctx.sb.same_rc1 = l0sb_same_rc1;
            ctx.sb.c0nl = c0nl; ctx.sb.cv0 = cv0;
            ctx.sb.r0s2 = m.D.l0r2 ? (float)(o.r0_short * o.r0_short) : 0.0f;
            ctx.sb.r0b = (float)o.r0b; ctx.sb.ir0b = 1.0f / (float)o.r0b;
            ctx.sb.phi_tab_f = d_sb_phi_f.p; ctx.sb.phis_tab_f = m.D.l0r2 ? d_sb_phis_f.p : nullptr;
            ctx.sb.phi_tab_64 = d_sb_phi_64.p; ctx.sb.phis_tab_64 = m.D.l0r2 ? d_sb_phis_64.p : nullptr;
            ctx.sb.W01 = m.par(m.iW01); ctx.sb.b01 = m.par(m.ib01); ctx.sb.W02 = m.par(m.iW02);
            ctx.sb.Wsb = m.par(m.iWsb);
            ctx.sb.dsilu_f = (dg_mode == 0) ? d_sb_dsilu_f.p : nullptr;
            ctx.sb.dsilu_16 = (dg_mode >= 1) ? d_sb_dsilu_16.p : nullptr;
            ctx.sb.fbar_f = (dg_mode == 0) ? d_sb_fbar_f.p : nullptr;
            ctx.sb.fbar_16 = (dg_mode >= 1) ? d_sb_fbar_16.p : nullptr;
        }
        ctx.blkz = d_blkz.p; ctx.perm = d_perm.p; ctx.zs = d_zs.p; ctx.wo1 = d_wo1.p; ctx.wo2 = d_wo2.p;
        ctx.row0 = d_row0.p; ctx.rowt = d_rowt.p; ctx.b2p_row = b2p_row; ctx.b2r_near = b2r_band_split ? d_row2_near.p : nullptr;
        ctx.zedge = m.bzedge.p; ctx.rcvs = d_rcvs.p; ctx.snds = d_snds.p;
        ctx.il0 = d_il0.p; ctx.ilt = d_ilt.p; ctx.b2p_il = b2p_il;
        ctx.v1 = d_v1.p; ctx.v2 = d_v2.p;
        ctx.sws = d_sws.p; ctx.ezs = d_ezs.p; ctx.e0z = m.e0z.p; ctx.Fzs = d_Fzs.p; ctx.bdsw = m.bdsw.p;
        ctx.s0 = d_s0.p; ctx.Eml = d_Eml.p; ctx.Eg = d_Eg.p; ctx.et = d_et.p; ctx.Fs = d_Fs.p;
        ctx.dS0 = d_dS0.p; ctx.xm = d_xm.p; ctx.dXm = d_dXm.p; ctx.dM32 = d_dM32.p;
        ctx.sp0 = d_sp0.p; ctx.dSP0 = d_dSP0.p; ctx.vs = d_vs.p; ctx.dVs = d_dVs.p;
        ctx.dGsp_f = d_dGsp_f.p; ctx.dGc0_f = d_dGc0_f.p; ctx.b2r_f = d_b2r_f.p; ctx.b2r_f0 = d_b2r_f0.p; ctx.b2r_f1 = d_b2r_f1.p; ctx.dsend_dir = d_dsend_dir.p; ctx.dsend_dir_zero = d_dsend_dir_zero.p;
        ctx.Hh = d_Hh.p; ctx.dHh = d_dHh.p; ctx.Sd = d_Sd.p; ctx.send_q = d_send_q.p; ctx.dsend_q = d_dsend_q.p;
        ctx.send_q1 = d_send_q1.p; ctx.dsend_q1 = d_dsend_q1.p;
        ctx.Vr = d_Vr.p; ctx.dVr = d_dVr.p; ctx.PQ1 = d_PQ1.p; ctx.PQ2 = d_PQ2.p; ctx.b2p16 = d_b2p16.p;
        ctx.dGsp_16 = d_dGsp_16.p; ctx.dGc0_16 = d_dGc0_16.p; ctx.dSP0_16 = d_dSP0_16.p;
        ctx.dM_ab = d_dM_ab.p; ctx.rbar_q = d_rbar_q.p; ctx.rbar_q1 = d_rbar_q1.p;
        ctx.send_vz = d_send_vz.p; ctx.dsend_vz = d_dsend_vz.p; ctx.dsend_vz1 = d_dsend_vz1.p; ctx.dM_z = d_dM_z.p; ctx.rbar_z = d_rbar_z.p; ctx.rbar_z1 = d_rbar_z1.p;
        ctx.Sd_tc = d_Sd_tc.p; ctx.PQ1_tc = d_PQ1_tc.p; ctx.PQ2_tc = d_PQ2_tc.p;
        ctx.F_rel = d_F_rel.p;

        auto run_k = [&](bool rec) {
            if (rec) CK(cudaEventRecord(ew[0], m.st));
            ws::ws_launch_k0(ctx);
            if (rec) CK(cudaEventRecord(ew[1], m.st));
            if (l0vec) ws::ws_launch_l1v_fwd(ctx);
            if (W.basis_r2) ws::ws_launch_l1_fwd_r2(ctx);
            else            ws::ws_launch_l1_fwd_r1(ctx);
            if (rec) CK(cudaEventRecord(ew[2], m.st));
            ws::ws_launch_l2_fwd(ctx);
            if (rec) CK(cudaEventRecord(ew[3], m.st));
            if (b2r || (two_l && !ctx.do_fuse_dg)) ws::ws_launch_l2_bwd_unfused(ctx);
            else if (two_l && ctx.do_fuse_dg)      ws::ws_launch_a3_fdg(ctx);
            if (rec) CK(cudaEventRecord(ew[4], m.st));
            if ((two_l && !ctx.do_fuse_dg) || b2p || b2r) ws::ws_launch_l1_dg(ctx);
            if (rec) CK(cudaEventRecord(ew[5], m.st));
            if (W.basis_r2) ws::ws_launch_l1_bwd_r2(ctx);
            else            ws::ws_launch_l1_bwd_r1(ctx);
            if (l0vec) ws::ws_launch_l1v_bwd(ctx);
            if (rec) CK(cudaEventRecord(ew[6], m.st));
            ws::ws_launch_k0b_tail(ctx);
            if (rec) CK(cudaEventRecord(ew[7], m.st));
            ctx.first_run = false;
        };
        auto run_zbl_red = [&]() { ws::ws_launch_zbl_red(ctx); };

        // Parity verification vs exact FP32 trainer!
        d_Eml.zero((size_t)Np, m.st);
        run_k(false); run_zbl_red();
        CK(cudaStreamSynchronize(m.st));
        CK(cudaGetLastError());
        std::vector<float> Fs_out, Eg_out;
        d_Fs.down(Fs_out, 3 * (size_t)Np); d_Eg.down(Eg_out, 1);
        double fe = 0, fs = 0, fr_s = 0, fsg = 0;
        for (int oi = 0; oi < N; ++oi) {
            int si = wl.inv[oi];
            for (int k = 0; k < 3; ++k) {
                const double r = (double)Fref[3 * oi + k], v = (double)Fs_out[3 * si + k], d = v - r;
                fe = std::max(fe, std::fabs(d)); fs += d * d; fr_s += r * r;
                fsg += d * (r >= 0 ? 1.0 : -1.0);
            }
        }
        const double frel = std::sqrt(fs / std::max(fr_s, 1e-300));
        const double rmsF = std::sqrt(fr_s / (3.0 * N));
        const double dev_mev = 1000.0 * frel * rmsF;
        const double eerr = std::fabs((double)Eg_out[0] - (double)Eref[0]) / N;
        std::printf("ws dev (dg%d dm%d): %.3f meV/A rms vs FP32 trainer (rmsF %.3f eV/A) | frel %.3e max|dF| %.3e eerr/atom %.3e\n",
                    dg_mode, dm_fp16, dev_mev, rmsF, frel, fe, eerr);
        if (const char* dump_p = std::getenv("LOUPT_WS_DUMP_EF"); dump_p && dump_p[0]) {
            std::vector<double> buf(2 + 6 * (size_t)N);
            buf[0] = (double)Eg_out[0]; buf[1] = (double)Eref[0];
            for (int oi = 0; oi < N; ++oi) {
                int si = wl.inv[oi];
                for (int k = 0; k < 3; ++k) {
                    buf[2 + 3 * (size_t)oi + k] = (double)Fs_out[3 * (size_t)si + k];
                    buf[2 + 3 * (size_t)N + 3 * (size_t)oi + k] = (double)Fref[3 * (size_t)oi + k];
                }
            }
            FILE* fp = std::fopen(dump_p, "wb");
            if (!fp) die("LOUPT_WS_DUMP_EF open failed", dump_p);
            std::fwrite(buf.data(), sizeof(double), buf.size(), fp);
            std::fclose(fp);
            for (auto& e : ew) CK(cudaEventDestroy(e));
            for (auto& e : ev) CK(cudaEventDestroy(e));
            return 0;
        }

        if (std::getenv("LOUPT_WS_AUTOTUNE") && std::atoi(std::getenv("LOUPT_WS_AUTOTUNE")) != 0) {
            auto measure_ms = [&]() -> double {
                for (int k = 0; k < 4; ++k) { run_k(false); if (!fuse_eg) run_zbl_red(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> ts(11);
                for (int k = 0; k < 11; ++k) {
                    CK(cudaEventRecord(ev[0], m.st));
                    run_k(false);
                    if (!fuse_eg) run_zbl_red();
                    CK(cudaEventRecord(ev[1], m.st));
                    CK(cudaEventSynchronize(ev[1]));
                    float ms = 0.0f;
                    CK(cudaEventElapsedTime(&ms, ev[0], ev[1]));
                    ts[k] = (double)ms;
                }
                std::sort(ts.begin(), ts.end());
                return ts[5];
            };
            const double def_ms = measure_ms();
            double best_ms = def_ms;
            if (b2r && Cm == 4 && Cv == 2 && (Cq == 1 || o.b2r_efg == 2)) {
                const int old_v = ctx.b2r_tile; ctx.b2r_tile = 1 - old_v;
                const double cand = measure_ms();
                if (cand <= 0.985 * best_ms) best_ms = cand; else ctx.b2r_tile = old_v;
            }
            if ((cc_maj >= 8 && !(C0 == 0 && !b2r && cc_maj >= 8) && !(o.warp == 0.0 && cc_maj >= 10)) || true) {
                const bool old_v = ctx.carve_smem; ctx.carve_smem = !old_v;
                const double cand = measure_ms();
                if (cand <= 0.985 * best_ms) best_ms = cand; else ctx.carve_smem = old_v;
            }
            if (two_l && o.L == 1 && !o.l1_eqgate && dm_fp16 == 1 && (!b2v_tl || (W.basis_r2 && dg_mode < 2)) && (C == 8 || C == 16)) {
                const bool old_v = ctx.do_fuse_dg; ctx.do_fuse_dg = !old_v;
                const double cand = measure_ms();
                if (cand <= 0.985 * best_ms) best_ms = cand; else ctx.do_fuse_dg = old_v;
            }
            if (two_l && W.basis_r2 && dg_mode < 2 && dm_fp16 == 1) {
                const bool old_v = ctx.use_hfma2; ctx.use_hfma2 = !old_v;
                const double cand = measure_ms();
                if (cand <= 0.985 * best_ms) best_ms = cand; else ctx.use_hfma2 = old_v;
            }
            std::printf("[ws autotune] def=%.3f ms -> best=%.3f ms (%.1f%%) | b2r_tile=%d carve=%d fuse_dg=%d hfma2=%d\n",
                        def_ms, best_ms, 100.0 * (def_ms - best_ms) / std::max(def_ms, 1e-12),
                        ctx.b2r_tile, ctx.carve_smem ? 1 : 0, ctx.do_fuse_dg ? 1 : 0, ctx.use_hfma2 ? 1 : 0);
        }

        // Clean timed loop (ZERO inner cudaEventRecord overhead; apples-to-apples with V16!)
        for (int k = 0; k < 5; ++k) { run_k(false); run_zbl_red(); }
        CK(cudaStreamSynchronize(m.st));
        std::vector<double> tk, tz_, ttot;
        const auto t1 = Clock::now();
        while (o.bench_steps > 0 && ((int)ttot.size() < o.bench_steps || secs(t1) < 3.0)) {
            CK(cudaEventRecord(ev[0], m.st));
            run_k(false);
            if (!fuse_eg) {
                CK(cudaEventRecord(ev[1], m.st));
                run_zbl_red();
            }
            CK(cudaEventRecord(ev[2], m.st));
            CK(cudaEventSynchronize(ev[2]));
            float tot_ms = 0.0f, a = 0.0f, b_ = 0.0f;
            CK(cudaEventElapsedTime(&tot_ms, ev[0], ev[2]));
            if (!fuse_eg) {
                CK(cudaEventElapsedTime(&a, ev[0], ev[1]));
                CK(cudaEventElapsedTime(&b_, ev[1], ev[2]));
            } else {
                a = tot_ms; b_ = 0.0f;
            }
            tk.push_back(a); tz_.push_back(b_); ttot.push_back(tot_ms);
        }
        // Separate per-kernel breakdown pass (20 steps, never pollutes total_ns!)
        std::vector<double> t0v, t1v, t2v, t3v, t4v, t5v, t6v;
        const int bd_steps = o.bench_steps > 0 ? std::min(20, o.bench_steps) : 0;
        for (int k = 0; k < bd_steps; ++k) {
            run_k(true); run_zbl_red();
            CK(cudaEventSynchronize(ew[7]));
            float d0, d1, d2, d3, d4, d5, d6;
            CK(cudaEventElapsedTime(&d0, ew[0], ew[1])); CK(cudaEventElapsedTime(&d1, ew[1], ew[2]));
            CK(cudaEventElapsedTime(&d2, ew[2], ew[3])); CK(cudaEventElapsedTime(&d3, ew[3], ew[4]));
            CK(cudaEventElapsedTime(&d4, ew[4], ew[5])); CK(cudaEventElapsedTime(&d5, ew[5], ew[6]));
            CK(cudaEventElapsedTime(&d6, ew[6], ew[7]));
            t0v.push_back(d0); t1v.push_back(d1); t2v.push_back(d2); t3v.push_back(d3);
            t4v.push_back(d4); t5v.push_back(d5); t6v.push_back(d6);
        }
        const double k_ns = tk.empty() ? 0.0 : med(tk) * ns;
        const double z_ns = tz_.empty() ? 0.0 : med(tz_) * ns;
        const double tot_ns = ttot.empty() ? 0.0 : med(ttot) * ns;
        const double b0 = t0v.empty() ? 0.0 : med(t0v) * ns, b1 = t1v.empty() ? 0.0 : med(t1v) * ns;
        const double b2 = t2v.empty() ? 0.0 : med(t2v) * ns, b3 = t3v.empty() ? 0.0 : med(t3v) * ns;
        const double b4 = t4v.empty() ? 0.0 : med(t4v) * ns, b5 = t5v.empty() ? 0.0 : med(t5v) * ns;
        const double b6 = t6v.empty() ? 0.0 : med(t6v) * ns;
        std::printf("ws (dg%d dm%d%s): kernel %.3f ns/atom-step (k0 %.3f l1f %.3f a3f %.3f a3b %.3f l1dg %.3f l1b %.3f k0b %.3f), zbl+red %.3f, total %.3f; %zu steps\n",
                    dg_mode, dm_fp16, fuse_eg ? " fEg" : "", k_ns, b0, b1, b2, b3, b4, b5, b6, z_ns, tot_ns, ttot.size());
        std::printf("RESULT_WS {\"name\": \"%s\", \"dg\": %d, \"dm\": %d, \"N\": %d, \"Np\": %d, \"kernel_ns\": %.4f, \"zbl_ns\": %.4f, \"total_ns\": %.4f, "
                    "\"k0_ns\": %.4f, \"l1f_ns\": %.4f, \"a3f_ns\": %.4f, \"a3b_ns\": %.4f, \"l1dg_ns\": %.4f, \"l1b_ns\": %.4f, \"k0b_ns\": %.4f, "
                    "\"dev_mev\": %.4f, \"frel\": %.3e, \"ferr\": %.3e, \"eerr\": %.3e, \"e1_pa\": %.3f, \"e2_pa\": %.3f, \"e0_pa\": %.3f}\n",
                    o.name.c_str(), dg_mode, dm_fp16, N, Np, k_ns, z_ns, tot_ns,
                    b0, b1, b2, b3, b4, b5, b6,
                    dev_mev, frel, fe, eerr, wl.e1_pa, wl.e2_pa, wl.e0_pa);
        if (const char* emd = std::getenv("LOUPT_WS_MD"); emd && std::atoi(emd) != 0) {
            ws::run_ws_md_bench(
                o.name.c_str(), N, Np, S, Sp, C0,
                two_l, b2p, b2r, b2p_same_r0, b2r_same_r0, do_sep_tail || b2r_fuse_tail_diff,
                m.o.rc1, b2p ? b2p_rc : m.o.rc2, o.r0, o.tail_rc,
                big[0].cell, big[0].pos, big[0].Z, wl, Fs_out, ctx, run_k, run_zbl_red,
                o.b2r_rband, b2r_band_split);
        }
        for (auto& e : ew) CK(cudaEventDestroy(e));
        for (auto& e : ev) CK(cudaEventDestroy(e));
        return 0;
    }
#endif
    if (o.var == 0) {
        m.forward(); m.reverse_forces();
        std::vector<T> Fref, Eref;
        m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
        std::vector<T> hp;
        m.p.down(hp, m.ntot);
        const int SN = m.S * o.nb, C = o.C, H = o.H, Din = m.D.Din;
        std::vector<T> fw;
        size_t oC1T[kNL] = {}, oWpT[kNL] = {}, oW1T = 0;
        for (int l = 0; l <= o.L; ++l) {
            oC1T[l] = fw.size();
            const T* c1 = hp.data() + m.slots[m.iC1[l]].off;
            for (int zi = 0; zi < m.S; ++zi)
                for (int c = 0; c < C; ++c)
                    for (int sn = 0; sn < SN; ++sn) fw.push_back(c1[((size_t)zi * SN + sn) * C + c]);
        }
        for (int l = 1; l <= o.L; ++l) {
            oWpT[l] = fw.size();
            const T* wp = hp.data() + m.slots[m.iWp[l]].off;
            const int np = m.P.np[l];
            for (int c = 0; c < C; ++c)
                for (int k = 0; k < np; ++k) fw.push_back(wp[(size_t)k * C + c]);
        }
        oW1T = fw.size();
        {
            const T* w1 = hp.data() + m.slots[m.iW1].off;
            for (int d = 0; d < Din; ++d)
                for (int h = 0; h < H; ++h) fw.push_back(w1[(size_t)h * Din + d]);
        }
        Buf<T> dfw;
        dfw.up(fw);
        FusedL1<T> w{};
        for (int l = 0; l <= o.L; ++l) { w.C1[l] = m.par(m.iC1[l]); w.C1T[l] = dfw.p + oC1T[l]; }
        for (int l = 1; l <= o.L; ++l) { w.Wp[l] = m.par(m.iWp[l]); w.WpT[l] = dfw.p + oWpT[l]; }
        w.W1 = m.par(m.iW1); w.W1T = dfw.p + oW1T; w.alpha = m.par(m.ial); w.u = m.par(m.iu); w.mu = m.mu.p; w.istd = m.istd.p;
        w.scale = m.scale; w.c0 = m.c0(); w.K = m.Ksn(); w.rc = (T)o.rc; w.warp = (T)o.warp; w.softnorm = o.softnorm;
        const FusedSmem FL = fused_layout(m.D, m.P);
        const int need = (m.D.nlm * SN + 31) / 32, cpl = C / 32;
        if (C % 32 || cpl > 2 || H > 128) die("the fused pass takes C 32 or 64 and H <= 128");
        const int gps[] = {2, 4, 5, 7, 8, 12, 16, 24};
        int gp = 0;
        for (int x : gps) if (x >= need) { gp = x; break; }
        if (!gp) die("the fused pass takes nlm * S * nb <= 768");
        const int warps_f = 4;
        const size_t smem = (size_t)warps_f * FL.per_warp * sizeof(T);
        int smax = 0, dev = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&smax, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        const bool kf_ok = smem <= (size_t)smax;
        if (!kf_ok) std::printf("fused pass skipped: %zu B of shared memory per block, this GPU has %d\n", smem, smax);
        auto launch = [&]() {
            if (!kf_ok) return;
            const dim3 grid(nblk(N, warps_f));
#define LOUPT_KF(GPV, CPLV)                                                                                                         \
    if (gp == GPV && cpl == CPLV) {                                                                                                 \
        static bool attr = false;                                                                                                   \
        if (!attr) { CK(cudaFuncSetAttribute(kf_l1<T, GPV, CPLV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smax)); attr = true; }       \
        kf_l1<T, GPV, CPLV><<<grid, warps_f * 32, smem, m.st>>>(N, m.D, m.P, w, FL, m.brow.p, m.bsnd.p, m.bz.p, m.bvec.p, m.bsw.p,     \
                                                                m.Eml.p, m.g_e.p);                                                  \
    }
#ifndef LOUPT_DEV_ONE
            LOUPT_KF(2, 1) LOUPT_KF(4, 1) LOUPT_KF(5, 1) LOUPT_KF(7, 1) LOUPT_KF(8, 1) LOUPT_KF(12, 1) LOUPT_KF(16, 1) LOUPT_KF(24, 1)
            LOUPT_KF(2, 2) LOUPT_KF(4, 2) LOUPT_KF(5, 2) LOUPT_KF(7, 2) LOUPT_KF(8, 2) LOUPT_KF(12, 2) LOUPT_KF(16, 2) LOUPT_KF(24, 2)
#endif
#undef LOUPT_KF
        };
        auto rest = [&]() {
            if (m.Ez) k_zsw_force<T><<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bdsw.p, m.Eml.p, m.g_e.p);
            k_force_assemble<T><<<nblk(N), 256, 0, m.st>>>(N, m.brow.p, m.brev.p, m.bvec.p, m.g_e.p, m.bFz.p, m.F.p, m.vir_a.p);
            k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                   m.Vg.p, m.enode.p);
        };
        m.g_e.zero(3 * (size_t)m.E, m.st);
        launch(); rest();
        CK(cudaStreamSynchronize(m.st));
        CK(cudaGetLastError());
        std::vector<T> Ff, Ef;
        m.F.down(Ff, 3 * (size_t)N); m.Eg.down(Ef, 1);
        double fm2 = 0;
        f_ferr = 0;
        for (size_t k = 0; k < Ff.size(); ++k) {
            f_ferr = std::max(f_ferr, std::fabs((double)Ff[k] - (double)Fref[k]));
            fm2 = std::max(fm2, std::fabs((double)Fref[k]));
        }
        f_eerr = std::fabs((double)Ef[0] - (double)Eref[0]) / N;
        std::printf("fused check: forces max |diff| %.3e (max |F| %.3e); energy |diff| / atom %.3e; smem %zu B per block, GP %d\n", f_ferr,
                    fm2, f_eerr, smem, gp);
        for (int k = 0; k < 5; ++k) { launch(); rest(); }
        CK(cudaStreamSynchronize(m.st));
        std::vector<double> fk, ftot;
        const auto t1 = Clock::now();
        while (o.bench_steps > 0 && ((int)ftot.size() < o.bench_steps || secs(t1) < 3.0)) {
            CK(cudaEventRecord(ev[0], m.st));
            launch();
            CK(cudaEventRecord(ev[1], m.st));
            rest();
            CK(cudaEventRecord(ev[2], m.st));
            CK(cudaEventSynchronize(ev[2]));
            float a, b;
            CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b, ev[1], ev[2]));
            fk.push_back(a); ftot.push_back(a + b);
        }
        CK(cudaGetLastError());
        f_ns = med(ftot) * ns; f_k = med(fk) * ns;
        std::printf("fused force pass: %.3f ns/atom-step (fused kernel %.3f, assemble + reduce %.3f); %zu steps\n", f_ns, f_k, f_ns - f_k,
                    ftot.size());
#if !defined(LOUPT_F64) && !defined(LOUPT_NO_TC)
        // tensor-core fused pass (kt_l1), shapes nb 8, C 32, K2 16, H 64, no nu3. Variants (PE, PD): (3, 3) on the
        // weights as trained; (3, 2) on weights rounded to FP16 numbers (W1 as W1 istd), against the unfused pass on
        // the same rounded weights; (1, 1) single products, a speed reference only.
        bool tc_ok = o.nb == 8 && C == 32 && o.K2 == 16 && H == 64 && m.D.K3 == 0 && m.S >= 2 && m.S <= 3 && o.L >= 1 && o.L <= 3;
        for (int l = 1; l <= o.L && tc_ok; ++l) tc_ok = m.P.np[l] == 32;
        if (tc_ok) {
            const int SNP = (SN + 15) / 16 * 16;
            std::vector<T> hmu, histd;
            m.mu.down(hmu, (size_t)Din);
            m.istd.down(histd, (size_t)Din);
            auto r16 = [](float x) { return __half2float(__float2half_rn(x)); };
            // fragment packs (uint4 and their uint2 high halves, same offsets) and alphaf of a weight vector
            struct Packs {
                std::vector<uint4> v4;
                std::vector<uint2> v2;
                std::vector<float> alphaf;
                size_t C1[4], C1T[4], WpT[4], Wp[4], W1T, W1;
            };
            auto build = [&](const std::vector<T>& hw) {
                Packs P{};
                auto add = [&](const float* B, int Kr, int Nr, int ldb, int KP, int NP_) {
                    const size_t o0 = P.v4.size();
                    tc::pack_b(B, Kr, Nr, ldb, KP, NP_, P.v4);
                    for (size_t k = o0; k < P.v4.size(); ++k) P.v2.push_back(make_uint2(P.v4[k].x, P.v4[k].y));
                    return o0;
                };
                std::vector<float> tmp;
                for (int l = 0; l <= o.L; ++l) {
                    const float* c1 = hw.data() + m.slots[m.iC1[l]].off;  // [S*SN, C]
                    P.C1[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) add(c1 + (size_t)zi * SN * C, SN, C, C, SNP, C);
                    P.C1T[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        tmp.assign((size_t)C * SN, 0.0f);
                        for (int sn = 0; sn < SN; ++sn)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * SN + sn] = c1[((size_t)zi * SN + sn) * C + c];
                        add(tmp.data(), C, SN, SN, C, SNP);
                    }
                }
                for (int l = 1; l <= o.L; ++l) {
                    const float* wp = hw.data() + m.slots[m.iWp[l]].off;  // [np, C]
                    const int np = m.P.np[l];
                    tmp.assign((size_t)C * np, 0.0f);
                    for (int k = 0; k < np; ++k)
                        for (int c = 0; c < C; ++c) tmp[(size_t)c * np + k] = wp[(size_t)k * C + c];
                    P.WpT[l] = add(tmp.data(), C, np, np, C, np);
                    P.Wp[l] = add(wp, np, C, C, np, C);
                }
                {
                    const float* w1 = hw.data() + m.slots[m.iW1].off;  // [H, Din]
                    std::vector<float> w1f((size_t)H * Din);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) w1f[(size_t)h * Din + d] = w1[(size_t)h * Din + d] * histd[d];
                    tmp.assign((size_t)Din * H, 0.0f);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) tmp[(size_t)d * H + h] = w1f[(size_t)h * Din + d];
                    P.W1T = add(tmp.data(), Din, H, H, Din, H);
                    P.W1 = add(w1f.data(), H, Din, Din, H, Din);
                    const float* al = hw.data() + m.slots[m.ial].off;  // [S, H]
                    P.alphaf.assign((size_t)m.S * H, 0.0f);
                    for (int z = 0; z < m.S; ++z)
                        for (int h = 0; h < H; ++h) {
                            double s = al[(size_t)z * H + h];
                            for (int d = 0; d < Din; ++d) s -= (double)w1f[(size_t)h * Din + d] * hmu[d];
                            P.alphaf[(size_t)z * H + h] = (float)s;
                        }
                }
                return P;
            };
            // the rounded weights: C1, Wp to FP16 numbers, W1 so that W1 istd is one
            std::vector<T> hpr = hp;
            for (int l = 0; l <= o.L; ++l) {
                const auto& s = m.slots[m.iC1[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            for (int l = 1; l <= o.L; ++l) {
                const auto& s = m.slots[m.iWp[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW1];
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < Din; ++d) {
                        T& x = hpr[s.off + (size_t)h * Din + d];
                        x = r16(x * histd[d]) / histd[d];
                    }
            }
            // reference on the rounded weights (then the trained weights back)
            CK(cudaMemcpy(m.p.p, hpr.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            m.forward(); m.reverse_forces();
            std::vector<T> FrefR, ErefR;
            m.F.down(FrefR, 3 * (size_t)N); m.Eg.down(ErefR, 1);
            CK(cudaMemcpy(m.p.p, hp.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            const Packs PT = build(hp), PR = build(hpr);
            Buf<uint4> d4t, d4r;
            Buf<uint2> d2t, d2r;
            Buf<float> dat, dar;
            d4t.up(PT.v4); d2t.up(PT.v2); dat.up(PT.alphaf);
            d4r.up(PR.v4); d2r.up(PR.v2); dar.up(PR.alphaf);
            auto weights = [&](bool rounded, int pd) {
                const Packs& P = rounded ? PR : PT;
                const void* base = pd >= 3 ? (const void*)(rounded ? d4r.p : d4t.p) : (const void*)(rounded ? d2r.p : d2t.p);
                const size_t es = pd >= 3 ? sizeof(uint4) : sizeof(uint2);
                auto at = [&](size_t off) { return (const void*)((const char*)base + off * es); };
                tc::TcW tw{};
                for (int l = 0; l <= o.L; ++l) { tw.C1[l] = at(P.C1[l]); tw.C1T[l] = at(P.C1T[l]); }
                for (int l = 1; l <= o.L; ++l) { tw.WpT[l] = at(P.WpT[l]); tw.Wp[l] = at(P.Wp[l]); }
                tw.W1T = at(P.W1T); tw.W1 = at(P.W1);
                tw.alpha = rounded ? dar.p : dat.p; tw.u = m.par(m.iu);
                tw.scale = m.scale; tw.c0 = m.c0(); tw.K = m.Ksn(); tw.rc = (float)o.rc; tw.warp = (float)o.warp; tw.softnorm = o.softnorm;
                return tw;
            };
            // packed edge vectors + (sender << 3 | sender_species) in one float4 per edge
            Buf<float4> dvec4;
            dvec4.alloc((size_t)m.E);
            tc::k_pack_edges<<<nblk(m.E), 256, 0, m.st>>>(m.E, m.bsnd.p, m.bz.p, m.bvec.p, dvec4.p);
            // species-sorted tiles of 16 atoms
            std::vector<int> hz;
            m.bz.down(hz, (size_t)N);
            std::vector<int> tat, tzv;
            for (int z = 0; z < m.S; ++z) {
                int k = 0;
                for (int i = 0; i < N; ++i)
                    if (hz[i] == z) {
                        if (k % 16 == 0) tzv.push_back(z);
                        tat.push_back(i);
                        ++k;
                    }
                while (k % 16) { tat.push_back(-1); ++k; }
            }
            const int ntile = (int)tzv.size();
            Buf<int> dta, dtz;
            dta.up(tat);
            dtz.up(tzv);
            auto assemble = [&]() {
                if (m.Ez) k_zsw_force<T><<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bdsw.p, m.Eml.p, m.g_e.p);
                k_force_assemble<T><<<nblk(N), 256, 0, m.st>>>(N, m.brow.p, m.brev.p, m.bvec.p, m.g_e.p, m.bFz.p, m.F.p, m.vir_a.p);
            };
            auto reduce = [&]() {
                k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                       m.Vg.p, m.enode.p);
            };
            // ASM 1: F starts from the ZBL pair forces, the kernel adds the edges, k_zsw_atomic the switch edges
            auto assemble_in = [&]() {
                if (m.Ez) tc::k_zsw_atomic<<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bsnd.p, m.bdsw.p, m.Eml.p, m.F.p);
            };
            struct Var { int pe, pd; bool rounded; int asmb, nw; };
            size_t smem_used = 0;
            for (const Var v : {Var{3, 3, false, 0, 4}, Var{3, 2, true, 0, 4}, Var{1, 1, false, 0, 4}, Var{3, 3, false, 1, 4},
                                Var{3, 2, true, 1, 4}, Var{3, 2, true, 1, 2}, Var{3, 1, true, 1, 4}, Var{3, 1, true, 1, 2}}) {
                TcFn fn = tc_pick(o.L, m.S, v.pe, v.pd, v.asmb, v.nw);
                smem_used = fn(0, nullptr, nullptr, tc::TcW{}, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m.st);
                const tc::TcW tw = weights(v.rounded, v.pd);
                auto tl = [&]() {
                    if (v.asmb)  // part of the kernel's cost: the force array is initialised every step
                        CK(cudaMemcpyAsync(m.F.p, m.bFz.p, 3 * (size_t)N * sizeof(T), cudaMemcpyDeviceToDevice, m.st));
                    fn(ntile, dta.p, dtz.p, tw, m.brow.p, dvec4.p, m.bsw.p, m.Eml.p, m.g_e.p, m.F.p, m.st);
                };
                auto asmf = [&]() { if (v.asmb) assemble_in(); else assemble(); };
                const std::vector<T>& Fr = v.rounded ? FrefR : Fref;
                const std::vector<T>& Er = v.rounded ? ErefR : Eref;
                m.g_e.zero(3 * (size_t)m.E, m.st);
                m.Eml.zero((size_t)N, m.st);
                tl(); asmf(); reduce();
                CK(cudaStreamSynchronize(m.st));
                CK(cudaGetLastError());
                std::vector<T> Ft, Et;
                m.F.down(Ft, 3 * (size_t)N); m.Eg.down(Et, 1);
                if (!std::isfinite((double)Et[0]) || !std::isfinite((double)Ft[0])) {
                    std::vector<T> hEml;
                    m.Eml.down(hEml, (size_t)N);
                    int n_nan_e = 0, first_e = -1, n_nan_f = 0, first_f = -1;
                    for (int i = 0; i < N; ++i) if (!std::isfinite((double)hEml[i])) { if (first_e < 0) first_e = i; ++n_nan_e; }
                    for (int i = 0; i < 3 * N; ++i) if (!std::isfinite((double)Ft[i])) { if (first_f < 0) first_f = i; ++n_nan_f; }
                    std::printf("  [DEBUG NaN] Et=%.6g Er=%.6g n_nan_e=%d(first=%d,Eml0=%.4g) n_nan_f=%d(first=%d) Ft0=(%.4g,%.4g,%.4g)\n",
                                (double)Et[0], (double)Er[0], n_nan_e, first_e, (double)hEml[0], n_nan_f, first_f,
                                (double)Ft[0], (double)Ft[1], (double)Ft[2]);
                }
                double fe = 0, fs = 0, fr = 0, fsg = 0;
                for (size_t k = 0; k < Ft.size(); ++k) {
                    const double d = (double)Ft[k] - (double)Fr[k];
                    fe = std::max(fe, std::fabs(d));
                    fs += d * d;
                    fr += (double)Fr[k] * (double)Fr[k];
                    fsg += d * (Fr[k] >= 0 ? 1.0 : -1.0);  // signed along the force: a coherent shrink shows here
                }
                const double ee = std::fabs((double)Et[0] - (double)Er[0]) / N;
                for (int k = 0; k < 5; ++k) { tl(); asmf(); reduce(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> fk2, fa2, fr2;
                const auto t2 = Clock::now();
                while (o.bench_steps > 0 && ((int)fk2.size() < o.bench_steps || secs(t2) < 3.0)) {
                    CK(cudaEventRecord(ev[0], m.st));
                    tl();
                    CK(cudaEventRecord(ev[1], m.st));
                    asmf();
                    CK(cudaEventRecord(ev[2], m.st));
                    reduce();
                    CK(cudaEventRecord(ev[3], m.st));
                    CK(cudaEventSynchronize(ev[3]));
                    float a, b, c;
                    CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b, ev[1], ev[2]));
                    CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
                    fk2.push_back(a); fa2.push_back(b); fr2.push_back(c);
                }
                CK(cudaGetLastError());
#ifdef LOUPT_TC_PROF
                {
                    unsigned long long pc[4];
                    CK(cudaMemcpyFromSymbol(pc, tc::g_tc_prof, sizeof(pc)));
                    const unsigned long long zero4[4] = {0, 0, 0, 0};
                    CK(cudaMemcpyToSymbol(tc::g_tc_prof, zero4, sizeof(zero4)));
                    const double tot = (double)(pc[0] + pc[1] + pc[2] + pc[3]);
                    std::printf("tc phases pe%d pd%d asm%d nw%d (warp cycles): edges->G %.1f%%, dense fwd %.1f%%, dense rev %.1f%%, "
                                "edges again %.1f%%; %.0f cycles per tile\n", v.pe, v.pd, v.asmb, v.nw, 100 * pc[0] / tot, 100 * pc[1] / tot,
                                100 * pc[2] / tot, 100 * pc[3] / tot, tot / std::max<double>(1.0, (double)ntile * (5 + fk2.size() + 1)));
                }
#endif
                const double frel = std::sqrt(fs / std::max(fr, 1e-300)), fmean = fsg / std::max<size_t>(Ft.size(), 1);
                std::printf("tc pe%d pd%d%s%s nw%d: kernel %.3f ns/atom-step, assemble %.3f, reduce (one block) %.3f; forces max |diff| %.3e, rms "
                            "diff / rms F %.3e, mean signed diff %.2e; energy |diff| / atom %.3e; %d tiles, smem %zu B per block; %zu steps\n",
                            v.pe, v.pd, v.rounded ? " (FP16 weights)" : "", v.asmb ? " [forces in kernel]" : "", v.nw, med(fk2) * ns,
                            med(fa2) * ns, med(fr2) * ns, fe, frel, fmean, ee, ntile, smem_used, fk2.size());
                std::printf("RESULT_TC {\"name\": \"%s\", \"pe\": %d, \"pd\": %d, \"rounded\": %d, \"asm\": %d, \"nw\": %d, \"kernel_ns\": "
                            "%.4f, \"assemble_ns\": %.4f, \"ferr\": %.3e, \"frel\": %.3e, \"eerr\": %.3e}\n",
                            o.name.c_str(), v.pe, v.pd, v.rounded ? 1 : 0, v.asmb, v.nw, med(fk2) * ns, med(fa2) * ns, fe, frel, ee);
            }
        }
#endif
    } else if (o.var == 1) {
#if !defined(LOUPT_F64) && !defined(LOUPT_NO_TC)
        const int SN = m.S * o.nb, C = o.C, H = o.H, Din = m.D.Din, Cm = o.Cm, H2 = o.H2, W = H + Cm, K3 = m.D.K3;
        const int PRv = o.pblock ? o.pR : 0;
        bool tc_ok = o.nb == 8 && C == 32 && o.K2 == 16 && H == 64 && (K3 == 0 || (K3 == 8 && m.D.n3 == 2)) && Cm == 16 && H2 == 32 &&
                     tc_b2s_pick(o.L, m.S, K3, PRv, 3, 2, 1, 4) != nullptr;
        if (tc_ok) {
            m.forward(); m.reverse_forces();
            std::vector<T> Fref, Eref, hp, hmu, histd, histd2;
            m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
            m.p.down(hp, m.ntot);
            m.mu.down(hmu, (size_t)Din);
            m.istd.down(histd, (size_t)Din);
            m.istd2.down(histd2, (size_t)Cm);
            const int SNP = (SN + 15) / 16 * 16;
            auto r16 = [](float x) { return __half2float(__float2half_rn(x)); };
            struct Packs2s {
                std::vector<uint4> v4;
                std::vector<uint2> v2;
                std::vector<float> alphaf;
                size_t C1[4], C1T[4], WpT[4], Wp[4], WpT3[4], Wp3[4], W1T, W1, WxT, Wx, W3T, W3;
                size_t WpiT[3], Wpi[3], WpoT[3], Wpo[3], WlinPT[3], WlinP[3];
            };
            auto build = [&](const std::vector<T>& hw) {
                Packs2s P{};
                auto add = [&](const float* B, int Kr, int Nr, int ldb, int KP, int NP_) {
                    const size_t o0 = P.v4.size();
                    tc::pack_b(B, Kr, Nr, ldb, KP, NP_, P.v4);
                    for (size_t k = o0; k < P.v4.size(); ++k) P.v2.push_back(make_uint2(P.v4[k].x, P.v4[k].y));
                    return o0;
                };
                std::vector<float> tmp;
                for (int l = 0; l <= o.L; ++l) {
                    const float* c1 = hw.data() + m.slots[m.iC1[l]].off;
                    P.C1[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) add(c1 + (size_t)zi * SN * C, SN, C, C, SNP, C);
                    P.C1T[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        tmp.assign((size_t)C * SN, 0.0f);
                        for (int sn = 0; sn < SN; ++sn)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * SN + sn] = c1[((size_t)zi * SN + sn) * C + c];
                        add(tmp.data(), C, SN, SN, C, SNP);
                    }
                }
                for (int l = 1; l <= o.L; ++l) {
                    const float* wp = hw.data() + m.slots[m.iWp[l]].off;
                    const int np2 = 32;
                    tmp.assign((size_t)C * np2, 0.0f);
                    for (int k = 0; k < np2; ++k)
                        for (int c = 0; c < C; ++c) tmp[(size_t)c * np2 + k] = wp[(size_t)k * C + c];
                    P.WpT[l] = add(tmp.data(), C, np2, np2, C, np2);
                    P.Wp[l] = add(wp, np2, C, C, np2, C);
                    if (K3 > 0 && (l == 1 || l == 2)) {
                        const int np3 = (l == 1) ? 2 * K3 : 4 * K3;
                        const float* wp3 = wp + (size_t)np2 * C;
                        tmp.assign((size_t)C * np3, 0.0f);
                        for (int k = 0; k < np3; ++k)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * np3 + k] = wp3[(size_t)k * C + c];
                        P.WpT3[l] = add(tmp.data(), C, np3, np3, C, np3);
                        P.Wp3[l] = add(wp3, np3, C, C, np3, C);
                    }
                }
                {
                    const float* w1 = hw.data() + m.slots[m.iW1].off;
                    std::vector<float> w1f((size_t)H * Din);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) w1f[(size_t)h * Din + d] = K3 > 0 ? w1[(size_t)h * Din + d] : w1[(size_t)h * Din + d] * histd[d];
                    tmp.assign((size_t)Din * H, 0.0f);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) tmp[(size_t)d * H + h] = w1f[(size_t)h * Din + d];
                    P.W1T = add(tmp.data(), Din, H, H, Din, H);
                    P.W1 = add(w1f.data(), H, Din, Din, H, Din);
                    const float* al = hw.data() + m.slots[m.ial].off;
                    P.alphaf.assign((size_t)m.S * H, 0.0f);
                    for (int z = 0; z < m.S; ++z)
                        for (int h = 0; h < H; ++h) {
                            double s = al[(size_t)z * H + h];
                            for (int d = 0; d < Din; ++d) s -= (double)w1[(size_t)h * Din + d] * histd[d] * hmu[d];
                            P.alphaf[(size_t)z * H + h] = (float)s;
                        }
                }
                {
                    const float* wx = hw.data() + m.slots[m.iWx].off;  // [Cm, H]
                    tmp.assign((size_t)H * Cm, 0.0f);
                    for (int c = 0; c < Cm; ++c)
                        for (int h = 0; h < H; ++h) tmp[(size_t)h * Cm + c] = wx[(size_t)c * H + h];
                    P.WxT = add(tmp.data(), H, Cm, Cm, H, Cm);
                    P.Wx = add(wx, Cm, H, H, Cm, H);
                }
                {
                    const float* w3 = hw.data() + m.slots[m.iW3].off;  // [H2, W]
                    std::vector<float> w3f((size_t)H2 * W);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) w3f[(size_t)h * W + d] = w3[(size_t)h * W + d] * (d < H ? 1.0f : histd2[d - H]);
                    tmp.assign((size_t)W * H2, 0.0f);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) tmp[(size_t)d * H2 + h] = w3f[(size_t)h * W + d];
                    P.W3T = add(tmp.data(), W, H2, H2, W, H2);
                    P.W3 = add(w3f.data(), H2, W, W, H2, W);
                }
                if (PRv > 0) {
                    const int nout[3] = {3, 2, 3};
                    for (int l = 0; l <= 2; ++l) {
                        const int npi = 2 * PRv, npo = nout[l] * PRv;
                        const float* wpi = hw.data() + m.slots[m.iWpi[l]].off;  // [2*PR, C]
                        tmp.assign((size_t)C * npi, 0.0f);
                        for (int r = 0; r < npi; ++r)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * npi + r] = wpi[(size_t)r * C + c];
                        P.WpiT[l] = add(tmp.data(), C, npi, npi, C, npi);
                        P.Wpi[l] = add(wpi, npi, C, C, npi, C);
                        const float* wpo = hw.data() + m.slots[m.iWpo[l]].off;  // [C, nout*PR]
                        tmp.assign((size_t)npo * C, 0.0f);
                        for (int r = 0; r < C; ++r)
                            for (int c = 0; c < npo; ++c) tmp[(size_t)c * C + r] = wpo[(size_t)r * npo + c];
                        P.WpoT[l] = add(tmp.data(), npo, C, C, npo, C);
                        P.Wpo[l] = add(wpo, C, npo, npo, C, npo);
                        const float* wlin = hw.data() + m.slots[m.iWlin[l]].off;  // [C, C]
                        std::vector<float> lp((size_t)C * C), lpt((size_t)C * C);
                        for (int r = 0; r < C; ++r)
                            for (int c = 0; c < C; ++c) {
                                const float v = wlin[(size_t)r * C + c] + (r == c ? 1.0f : 0.0f);
                                lp[(size_t)r * C + c] = v;
                                lpt[(size_t)c * C + r] = v;
                            }
                        P.WlinPT[l] = add(lpt.data(), C, C, C, C, C);
                        P.WlinP[l] = add(lp.data(), C, C, C, C, C);
                    }
                }
                return P;
            };
            std::vector<T> hpr = hp;
            for (int l = 0; l <= o.L; ++l) {
                const auto& s = m.slots[m.iC1[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            for (int l = 1; l <= o.L; ++l) {
                const auto& s = m.slots[m.iWp[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW1];
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < Din; ++d) {
                        T& x = hpr[s.off + (size_t)h * Din + d];
                        x = K3 > 0 ? r16(x) : r16(x * histd[d]) / histd[d];
                    }
            }
            {
                const auto& s = m.slots[m.iWx];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW3];
                for (int h = 0; h < H2; ++h)
                    for (int d = 0; d < W; ++d) {
                        T& x = hpr[s.off + (size_t)h * W + d];
                        const float sc = d < H ? 1.0f : histd2[d - H];
                        x = r16(x * sc) / sc;
                    }
            }
            if (PRv > 0) {
                for (int l = 0; l <= 2; ++l) {
                    for (int idx : {m.iWpi[l], m.iWpo[l]}) {
                        const auto& s = m.slots[idx];
                        for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
                    }
                    const auto& sl = m.slots[m.iWlin[l]];
                    for (int r = 0; r < C; ++r)
                        for (int c = 0; c < C; ++c) {
                            T& x = hpr[sl.off + (size_t)r * C + c];
                            const float id = (r == c ? 1.0f : 0.0f);
                            x = r16(x + id) - id;
                        }
                }
            }
            CK(cudaMemcpy(m.p.p, hpr.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            m.forward(); m.reverse_forces();
            std::vector<T> FrefR, ErefR;
            m.F.down(FrefR, 3 * (size_t)N); m.Eg.down(ErefR, 1);
            CK(cudaMemcpy(m.p.p, hp.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));

            const Packs2s PT = build(hp), PR = build(hpr);
            Buf<uint4> d4t, d4r;
            Buf<uint2> d2t, d2r;
            Buf<float> dat, dar;
            d4t.up(PT.v4); d2t.up(PT.v2); dat.up(PT.alphaf);
            d4r.up(PR.v4); d2r.up(PR.v2); dar.up(PR.alphaf);
            auto weights = [&](bool rounded, int pd) {
                const Packs2s& P = rounded ? PR : PT;
                const void* base = pd >= 3 ? (const void*)(rounded ? d4r.p : d4t.p) : (const void*)(rounded ? d2r.p : d2t.p);
                const size_t es = pd >= 3 ? sizeof(uint4) : sizeof(uint2);
                auto at = [&](size_t off) { return (const void*)((const char*)base + off * es); };
                tc::TcW2s tw{};
                for (int l = 0; l <= o.L; ++l) { tw.l1.C1[l] = at(P.C1[l]); tw.l1.C1T[l] = at(P.C1T[l]); }
                for (int l = 1; l <= o.L; ++l) {
                    tw.l1.WpT[l] = at(P.WpT[l]); tw.l1.Wp[l] = at(P.Wp[l]);
                    if (K3 > 0 && (l == 1 || l == 2)) { tw.WpT3[l] = at(P.WpT3[l]); tw.Wp3[l] = at(P.Wp3[l]); }
                }
                tw.l1.W1T = at(P.W1T); tw.l1.W1 = at(P.W1);
                tw.l1.alpha = rounded ? dar.p : dat.p; tw.l1.u = m.par(m.iu);
                tw.l1.scale = m.scale; tw.l1.c0 = m.c0(); tw.l1.K = m.Ksn(); tw.l1.rc = (float)o.rc; tw.l1.warp = (float)o.warp; tw.l1.softnorm = o.softnorm;
                tw.WxT = at(P.WxT); tw.Wx = at(P.Wx); tw.W3T = at(P.W3T); tw.W3 = at(P.W3);
                tw.bx = m.par(m.ibx); tw.W2 = m.par(m.iW2); tw.alpha2 = m.par(m.ial2); tw.u2 = m.par(m.iu2);
                tw.istd = K3 > 0 ? m.istd.p : nullptr;
                if (PRv > 0) {
                    for (int l = 0; l <= 2; ++l) {
                        tw.WpiT[l] = at(P.WpiT[l]); tw.Wpi[l] = at(P.Wpi[l]);
                        tw.WpoT[l] = at(P.WpoT[l]); tw.Wpo[l] = at(P.Wpo[l]);
                        tw.WlinPT[l] = at(P.WlinPT[l]); tw.WlinP[l] = at(P.WlinP[l]);
                    }
                }
                return tw;
            };
            Buf<float4> dvec4;
            dvec4.alloc((size_t)m.E);
            tc::k_pack_edges<<<nblk(m.E), 256, 0, m.st>>>(m.E, m.bsnd.p, m.bz.p, m.bvec.p, dvec4.p);
            std::vector<int> hz, tat, tzv;
            m.bz.down(hz, (size_t)N);
            for (int z = 0; z < m.S; ++z) {
                int k = 0;
                for (int i = 0; i < N; ++i)
                    if (hz[i] == z) {
                        if (k % 16 == 0) tzv.push_back(z);
                        tat.push_back(i);
                        ++k;
                    }
                while (k % 16) { tat.push_back(-1); ++k; }
            }
            const int ntile = (int)tzv.size();
            Buf<int> dta, dtz;
            dta.up(tat); dtz.up(tzv);
            const size_t gh_n = (size_t)ntile * m.D.nlm * 16 * SNP;
            const int DT = Din / 8;
            Buf<__half> bGh, bGl;
            Buf<float> bFeat, bF0, bSilud, bHb, bXmMb, bXmb, bPq3, bPq3b, bPu, bPb, bAp, bPub;
            Buf<uint32_t> bHhh, bHhl;
            bGh.alloc(gh_n); bGl.alloc(gh_n);
            bFeat.alloc((size_t)ntile * DT * 4 * 32); bF0.alloc((size_t)ntile * 4 * 32);
            bSilud.alloc((size_t)ntile * 8 * 4 * 32); bHb.alloc((size_t)ntile * 8 * 4 * 32);
            bHhh.alloc((size_t)ntile * 4 * 4 * 32); bHhl.alloc((size_t)ntile * 4 * 4 * 32);
            bXmMb.alloc((size_t)N * 32); bXmb.alloc((size_t)N * Cm);
            if (K3 > 0) { bPq3.alloc((size_t)ntile * 3328); bPq3b.alloc((size_t)ntile * 3328); }
            if (PRv > 0) {
                bPu.alloc((size_t)ntile * 9 * 16 * 2 * PRv);
                bPb.alloc((size_t)ntile * 24 * 16 * PRv);
                bAp.alloc((size_t)ntile * 9 * 16 * 32);
                bPub.alloc((size_t)ntile * 9 * 16 * 2 * PRv);
            }
            tc::TcB2sBufs bufs{bGh.p, bGl.p, bFeat.p, bF0.p, bSilud.p, bHhh.p, bHhl.p, bHb.p, bXmMb.p, bXmb.p, bPq3.p, bPq3b.p,
                               bPu.p, bPb.p, bAp.p, bPub.p};

            auto assemble = [&]() {
                if (m.Ez) k_zsw_force<T><<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bdsw.p, m.Eml.p, m.g_e.p);
                k_force_assemble<T><<<nblk(N), 256, 0, m.st>>>(N, m.brow.p, m.brev.p, m.bvec.p, m.g_e.p, m.bFz.p, m.F.p, m.vir_a.p);
            };
            auto assemble_in = [&]() {
                if (m.Ez) tc::k_zsw_atomic<<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bsnd.p, m.bdsw.p, m.Eml.p, m.F.p);
            };
            auto reduce = [&]() {
                k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                       m.Vg.p, m.enode.p);
            };
            cudaEvent_t eb[3];
            CK(cudaEventCreate(&eb[0])); CK(cudaEventCreate(&eb[1])); CK(cudaEventCreate(&eb[2]));
            struct Var { int pe, pd; bool rounded; int asmb, nw; };
            int optin_2s = 0, dev_2s = 0;
            CK(cudaGetDevice(&dev_2s));
            CK(cudaDeviceGetAttribute(&optin_2s, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_2s));
            for (const Var v : {Var{3, 2, true, 0, 4}, Var{3, 3, false, 1, 4}, Var{3, 2, true, 1, 4}, Var{3, 2, true, 1, 2},
                                Var{3, 1, true, 1, 4}, Var{3, 1, true, 1, 2}}) {
                TcB2sFn fn = tc_b2s_pick(o.L, m.S, K3, PRv, v.pe, v.pd, v.asmb, v.nw);
                const size_t smem_used = fn(N, 0, nullptr, nullptr, tc::TcW2s{}, nullptr, nullptr, nullptr, nullptr, bufs, nullptr, nullptr, m.st, nullptr, nullptr, nullptr);
                if (smem_used + 1024 > (size_t)optin_2s) continue;
                const tc::TcW2s tw = weights(v.rounded, v.pd);
                auto tl = [&](bool rec) {
                    if (v.asmb) CK(cudaMemcpyAsync(m.F.p, m.bFz.p, 3 * (size_t)N * sizeof(T), cudaMemcpyDeviceToDevice, m.st));
                    fn(N, ntile, dta.p, dtz.p, tw, m.brow.p, dvec4.p, m.bsw.p, m.Eml.p, bufs, m.g_e.p, m.F.p, m.st, rec ? eb[0] : nullptr,
                       rec ? eb[1] : nullptr, rec ? eb[2] : nullptr);
                };
                auto asmf = [&]() { if (v.asmb) assemble_in(); else assemble(); };
                const std::vector<T>& Fr = v.rounded ? FrefR : Fref;
                const std::vector<T>& Er = v.rounded ? ErefR : Eref;
                m.g_e.zero(3 * (size_t)m.E, m.st);
                m.Eml.zero((size_t)N, m.st);
                tl(false); asmf(); reduce();
                CK(cudaStreamSynchronize(m.st));
                CK(cudaGetLastError());
                std::vector<T> Ft, Et;
                m.F.down(Ft, 3 * (size_t)N); m.Eg.down(Et, 1);
                if (!std::isfinite((double)Et[0]) || !std::isfinite((double)Ft[0])) {
                    std::vector<T> hEml;
                    m.Eml.down(hEml, (size_t)N);
                    int n_nan_e = 0, first_e = -1, n_nan_f = 0, first_f = -1;
                    for (int i = 0; i < N; ++i) if (!std::isfinite((double)hEml[i])) { if (first_e < 0) first_e = i; ++n_nan_e; }
                    for (int i = 0; i < 3 * N; ++i) if (!std::isfinite((double)Ft[i])) { if (first_f < 0) first_f = i; ++n_nan_f; }
                    std::printf("  [DEBUG NaN] Et=%.6g Er=%.6g n_nan_e=%d(first=%d,Eml0=%.4g) n_nan_f=%d(first=%d) Ft0=(%.4g,%.4g,%.4g)\n",
                                (double)Et[0], (double)Er[0], n_nan_e, first_e, (double)hEml[0], n_nan_f, first_f,
                                (double)Ft[0], (double)Ft[1], (double)Ft[2]);
                }
                double fe = 0, fs = 0, fr = 0, fsg = 0;
                for (size_t k = 0; k < Ft.size(); ++k) {
                    const double d = (double)Ft[k] - (double)Fr[k];
                    fe = std::max(fe, std::fabs(d));
                    fs += d * d;
                    fr += (double)Fr[k] * (double)Fr[k];
                    fsg += d * (Fr[k] >= 0 ? 1.0 : -1.0);
                }
                const double ee = std::fabs((double)Et[0] - (double)Er[0]) / N;
                for (int k = 0; k < 5; ++k) { tl(false); asmf(); reduce(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> fk2, fa2, fr2, k1t, k2t, k2bt, k3t;
                const auto t2 = Clock::now();
                while (o.bench_steps > 0 && ((int)fk2.size() < o.bench_steps || secs(t2) < 3.0)) {
                    CK(cudaEventRecord(ev[0], m.st));
                    tl(true);
                    CK(cudaEventRecord(ev[1], m.st));
                    asmf();
                    CK(cudaEventRecord(ev[2], m.st));
                    reduce();
                    CK(cudaEventRecord(ev[3], m.st));
                    CK(cudaEventSynchronize(ev[3]));
                    float a, b_, c, d1, d2, d2b, d3;
                    CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b_, ev[1], ev[2]));
                    CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
                    CK(cudaEventElapsedTime(&d1, ev[0], eb[0])); CK(cudaEventElapsedTime(&d2, eb[0], eb[1]));
                    CK(cudaEventElapsedTime(&d2b, eb[1], eb[2])); CK(cudaEventElapsedTime(&d3, eb[2], ev[1]));
                    fk2.push_back(a); fa2.push_back(b_); fr2.push_back(c);
                    k1t.push_back(d1); k2t.push_back(d2); k2bt.push_back(d2b); k3t.push_back(d3);
                }
                const double frel = std::sqrt(fs / std::max(fr, 1e-300)), fmean = fsg / std::max<size_t>(Ft.size(), 1);
                std::printf("tc2s pe%d pd%d%s%s nw%d: kernel %.3f ns/atom-step (k1 %.3f k2 %.3f k2b %.3f k3 %.3f), assemble %.3f; forces max |diff| %.3e, rms "
                            "diff / rms F %.3e, mean signed diff %.2e; energy |diff| / atom %.3e; %d tiles, smem %zu B; %zu steps\n",
                            v.pe, v.pd, v.rounded ? " (FP16 weights)" : "", v.asmb ? " [forces in kernel]" : "", v.nw, med(fk2) * ns,
                            med(k1t) * ns, med(k2t) * ns, med(k2bt) * ns, med(k3t) * ns, med(fa2) * ns, fe, frel, fmean, ee, ntile, smem_used, fk2.size());
                std::printf("RESULT_TC2S {\"name\": \"%s\", \"pe\": %d, \"pd\": %d, \"rounded\": %d, \"asm\": %d, \"nw\": %d, \"kernel_ns\": "
                            "%.4f, \"k1_ns\": %.4f, \"k2_ns\": %.4f, \"k2b_ns\": %.4f, \"k3_ns\": %.4f, \"assemble_ns\": %.4f, \"ferr\": %.3e, \"frel\": %.3e, \"eerr\": %.3e}\n",
                            o.name.c_str(), v.pe, v.pd, v.rounded ? 1 : 0, v.asmb, v.nw, med(fk2) * ns, med(k1t) * ns, med(k2t) * ns, med(k2bt) * ns, med(k3t) * ns,
                            med(fa2) * ns, fe, frel, ee);
            }
            CK(cudaEventDestroy(eb[0])); CK(cudaEventDestroy(eb[1])); CK(cudaEventDestroy(eb[2]));
        }
#endif
    } else if (o.var == 2 && !o.K3 && o.nb == 8 && o.C == 32 && o.K2 == 16 && o.H == 64 && o.Cm == 16 && o.C2 == 32 && o.K2e == 16 &&
               o.H2 == 32 && o.L >= 1 && o.L <= 3 && m.S >= 2 && m.S <= 3) {
#if !defined(LOUPT_F64) && !defined(LOUPT_NO_TC)
        m.forward(); m.reverse_forces();
        CK(cudaStreamSynchronize(m.st));
        {
            const int S = m.S, SN = 8 * S, SNP = (SN + 15) / 16 * 16, Din = m.D.Din, Cm = o.Cm, C2 = o.C2, K2e = o.K2e, H2 = o.H2;
            const int D2f = m.D.D2f, Win2 = o.H + D2f;
            std::vector<T> hp, hmu, his, his2;
            m.p.down(hp, m.ntot); m.mu.down(hmu, Din); m.istd.down(his, Din); m.istd2.down(his2, D2f);
            auto sl = [&](int idx) { return hp.data() + m.slots[idx].off; };
            auto r16 = [](float x) { return __half2float(__float2half_rn(x)); };
            auto tr = [](const float* A, int r, int c) {
                std::vector<float> B((size_t)r * c);
                for (int i = 0; i < r; ++i) for (int j = 0; j < c; ++j) B[(size_t)j * r + i] = A[(size_t)i * c + j];
                return B;
            };
            std::vector<float> W1f((size_t)o.H * Din), alf((size_t)S * o.H);
            for (int h = 0; h < o.H; ++h) {
                double sh = 0.0;
                for (int d = 0; d < Din; ++d) {
                    const float w = sl(m.iW1)[h * Din + d] * his[d];
                    W1f[h * Din + d] = w;
                    sh += (double)w * hmu[d];
                }
                for (int z = 0; z < S; ++z) alf[z * o.H + h] = (float)(sl(m.ial)[z * o.H + h] - sh);
            }
            std::vector<float> W3f((size_t)H2 * Win2);
            for (int h = 0; h < H2; ++h)
                for (int q = 0; q < Win2; ++q) W3f[h * Win2 + q] = sl(m.iW3)[h * Win2 + q] * (q < o.H ? 1.0f : his2[q - o.H]);
            // full-precision reference (already in m.F / m.Eg from unfused pass above) + rounded-weight reference for PD 2 / 1
            std::vector<T> Fref, Eref, FrefR, ErefR;
            m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
            {
                std::vector<T> hpR = hp;
                auto rmat = [&](int idx) {
                    const auto& s = m.slots[idx];
                    for (long k = 0; k < s.n; ++k) hpR[s.off + k] = r16(hpR[s.off + k]);
                };
                for (int l = 0; l <= o.L; ++l) { rmat(m.iC1[l]); rmat(m.iC2[l]); }
                for (int l = 1; l <= o.L; ++l) { rmat(m.iWp[l]); rmat(m.iV2[l]); rmat(m.iU2[l]); }
                rmat(m.iWx);
                for (int h = 0; h < o.H; ++h)
                    for (int d = 0; d < Din; ++d) hpR[m.slots[m.iW1].off + h * Din + d] = r16(W1f[h * Din + d]) / his[d];
                for (int h = 0; h < H2; ++h)
                    for (int q = 0; q < Win2; ++q)
                        hpR[m.slots[m.iW3].off + h * Win2 + q] = r16(W3f[h * Win2 + q]) / (q < o.H ? 1.0f : his2[q - o.H]);
                CK(cudaMemcpy(m.p.p, hpR.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
                m.forward();
                m.reverse_forces();
                CK(cudaStreamSynchronize(m.st));
                m.F.down(FrefR, 3 * (size_t)N); m.Eg.down(ErefR, 1);
                CK(cudaMemcpy(m.p.p, hp.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            }
            struct Pack2e {
                Buf<uint4> C1[4], C1T[4], WpT[4], Wp[4], W1T, W1, WxT, Wx, V2T[4], V2[4];
                Buf<uint4> C2[4], C2T[4], U2T[4], U2[4], W3fT, W3f;
                Buf<uint2> C1h[4], C1Th[4], WpTh[4], Wph[4], W1Th, W1h, WxTh, Wxh, V2Th[4], V2h[4];
                Buf<uint2> C2h[4], C2Th[4], U2Th[4], U2h[4], W3fTh, W3fh;
                Buf<float> al;
            };
            auto pack = [&](bool rd, Pack2e& pk) {
                auto go = [&](const float* A, int Kr, int Nr, int ldb, int KP, int NP_, Buf<uint4>& d4, Buf<uint2>& d2) {
                    std::vector<float> Ar((size_t)Kr * Nr);
                    for (int k = 0; k < Kr; ++k) for (int n = 0; n < Nr; ++n) {
                        const float v = A[(size_t)k * ldb + n];
                        Ar[(size_t)k * Nr + n] = rd ? r16(v) : v;
                    }
                    std::vector<uint4> v4; std::vector<uint2> v2;
                    tc::pack_b(Ar.data(), Kr, Nr, Nr, KP, NP_, v4);
                    tc::pack_b_hi(Ar.data(), Kr, Nr, Nr, KP, NP_, v2);
                    d4.up(v4); d2.up(v2);
                };
                for (int l = 0; l <= o.L; ++l) {
                    std::vector<uint4> a4, b4; std::vector<uint2> a2, b2;
                    for (int z = 0; z < S; ++z) {
                        const float* c = sl(m.iC1[l]) + (size_t)z * SN * o.C;
                        std::vector<float> cr(SN * o.C);
                        for (int k = 0; k < SN * o.C; ++k) cr[k] = rd ? r16(c[k]) : c[k];
                        const auto ct = tr(cr.data(), SN, o.C);
                        tc::pack_b(cr.data(), SN, o.C, o.C, SNP, o.C, a4);
                        tc::pack_b_hi(cr.data(), SN, o.C, o.C, SNP, o.C, a2);
                        tc::pack_b(ct.data(), o.C, SN, SN, o.C, SNP, b4);
                        tc::pack_b_hi(ct.data(), o.C, SN, SN, o.C, SNP, b2);
                    }
                    pk.C1[l].up(a4); pk.C1h[l].up(a2); pk.C1T[l].up(b4); pk.C1Th[l].up(b2);
                    const auto c2t = tr(sl(m.iC2[l]), o.nb * Cm, C2);
                    go(sl(m.iC2[l]), o.nb * Cm, C2, C2, o.nb * Cm, C2, pk.C2[l], pk.C2h[l]);
                    go(c2t.data(), C2, o.nb * Cm, o.nb * Cm, C2, o.nb * Cm, pk.C2T[l], pk.C2Th[l]);
                }
                for (int l = 1; l <= o.L; ++l) {
                    const int np = 2 * o.K2;
                    const auto wpt = tr(sl(m.iWp[l]), np, o.C);
                    go(wpt.data(), o.C, np, np, o.C, np, pk.WpT[l], pk.WpTh[l]);
                    go(sl(m.iWp[l]), np, o.C, o.C, np, o.C, pk.Wp[l], pk.Wph[l]);
                    const auto v2t = tr(sl(m.iV2[l]), K2e, o.C);
                    go(v2t.data(), o.C, K2e, K2e, o.C, K2e, pk.V2T[l], pk.V2Th[l]);
                    go(sl(m.iV2[l]), K2e, o.C, o.C, K2e, o.C, pk.V2[l], pk.V2h[l]);
                    const auto u2t = tr(sl(m.iU2[l]), K2e, C2);
                    go(u2t.data(), C2, K2e, K2e, C2, K2e, pk.U2T[l], pk.U2Th[l]);
                    go(sl(m.iU2[l]), K2e, C2, C2, K2e, C2, pk.U2[l], pk.U2h[l]);
                }
                const auto w1t = tr(W1f.data(), o.H, Din);
                go(w1t.data(), Din, o.H, o.H, Din, o.H, pk.W1T, pk.W1Th);
                go(W1f.data(), o.H, Din, Din, o.H, Din, pk.W1, pk.W1h);
                const auto wxt = tr(sl(m.iWx), Cm, o.H);
                go(wxt.data(), o.H, Cm, Cm, o.H, Cm, pk.WxT, pk.WxTh);
                go(sl(m.iWx), Cm, o.H, o.H, Cm, o.H, pk.Wx, pk.Wxh);
                const auto w3ft = tr(W3f.data(), H2, Win2);
                go(w3ft.data(), Win2, H2, H2, Win2, H2, pk.W3fT, pk.W3fTh);
                go(W3f.data(), H2, Win2, Win2, H2, Win2, pk.W3f, pk.W3fh);
                if (!rd) {
                    pk.al.up(alf);
                } else {
                    std::vector<float> alfR((size_t)S * o.H);
                    for (int h = 0; h < o.H; ++h) {
                        double sh = 0.0;
                        for (int d = 0; d < Din; ++d) sh += (double)r16(W1f[h * Din + d]) * hmu[d];
                        for (int z = 0; z < S; ++z) alfR[z * o.H + h] = (float)(sl(m.ial)[z * o.H + h] - sh);
                    }
                    pk.al.up(alfR);
                }
            };
            Pack2e pkF, pkR;
            pack(false, pkF);
            pack(true, pkR);
            auto weights = [&](bool rd, int pd) {
                const Pack2e& pk = rd ? pkR : pkF;
                tc::TcW2e tw{};
                for (int l = 0; l <= o.L; ++l) {
                    tw.l1.C1[l] = pd >= 3 ? (const void*)pk.C1[l].p : pk.C1h[l].p;
                    tw.l1.C1T[l] = pd >= 3 ? (const void*)pk.C1T[l].p : pk.C1Th[l].p;
                    tw.C2[l] = pd >= 3 ? (const void*)pk.C2[l].p : pk.C2h[l].p;
                    tw.C2T[l] = pd >= 3 ? (const void*)pk.C2T[l].p : pk.C2Th[l].p;
                }
                for (int l = 1; l <= o.L; ++l) {
                    tw.l1.WpT[l] = pd >= 3 ? (const void*)pk.WpT[l].p : pk.WpTh[l].p;
                    tw.l1.Wp[l] = pd >= 3 ? (const void*)pk.Wp[l].p : pk.Wph[l].p;
                    tw.V2T[l] = pd >= 3 ? (const void*)pk.V2T[l].p : pk.V2Th[l].p;
                    tw.V2[l] = pd >= 3 ? (const void*)pk.V2[l].p : pk.V2h[l].p;
                    tw.U2T[l] = pd >= 3 ? (const void*)pk.U2T[l].p : pk.U2Th[l].p;
                    tw.U2[l] = pd >= 3 ? (const void*)pk.U2[l].p : pk.U2h[l].p;
                }
                tw.l1.W1T = pd >= 3 ? (const void*)pk.W1T.p : pk.W1Th.p;
                tw.l1.W1 = pd >= 3 ? (const void*)pk.W1.p : pk.W1h.p;
                tw.l1.alpha = pk.al.p;
                tw.l1.u = m.par(m.iu);
                tw.l1.scale = (float)m.scale; tw.l1.c0 = (float)m.c0(); tw.l1.K = (float)m.Ksn();
                tw.l1.rc = (float)o.rc; tw.l1.warp = (float)o.warp; tw.l1.softnorm = o.softnorm;
                tw.WxT = pd >= 3 ? (const void*)pk.WxT.p : pk.WxTh.p;
                tw.Wx = pd >= 3 ? (const void*)pk.Wx.p : pk.Wxh.p;
                tw.bx = m.par(m.ibx);
                tw.W3f = pd >= 3 ? (const void*)pk.W3f.p : pk.W3fh.p;
                tw.W3fT = pd >= 3 ? (const void*)pk.W3fT.p : pk.W3fTh.p;
                tw.alpha2 = m.par(m.ial2);
                tw.u2 = m.par(m.iu2);
                return tw;
            };
            Buf<float4> dvec4;
            dvec4.alloc(m.E);
            tc::k_pack_edges<<<nblk(m.E), 256, 0, m.st>>>(m.E, m.bsnd.p, m.bz.p, m.bvec.p, dvec4.p);
            std::vector<int> zh;
            m.bz.down(zh, N);
            std::vector<int> tat, tzv;
            for (int z = 0; z < S; ++z) {
                std::vector<int> ls;
                for (int i = 0; i < N; ++i) if (zh[i] == z) ls.push_back(i);
                for (size_t k = 0; k < ls.size(); k += 16) {
                    tzv.push_back(z);
                    for (int q = 0; q < 16; ++q) tat.push_back(k + q < ls.size() ? ls[k + q] : -1);
                }
            }
            const int ntile = (int)tzv.size();
            Buf<int> dta, dtz;
            dta.up(tat); dtz.up(tzv);
            const size_t gh_n = (size_t)ntile * m.D.nlm * 16 * SNP;
            const int DT = Din / 8;
            Buf<__half> bGh, bGl;
            Buf<float> bFeat, bF0, bF0a, bSilud, bHh, bHb, bXm, bXmb, bQ2, bQ2b, bFb2;
            bGh.alloc(gh_n); bGl.alloc(gh_n);
            bFeat.alloc((size_t)ntile * DT * 4 * 32); bF0.alloc((size_t)ntile * 4 * 32); bF0a.alloc(N);
            bSilud.alloc((size_t)ntile * 8 * 4 * 32);
            bHh.alloc((size_t)N * o.H); bHb.alloc((size_t)N * o.H);
            bXm.alloc((size_t)N * Cm); bXmb.alloc((size_t)N * Cm);
            bQ2.alloc((size_t)N * (m.D.nlm - 1) * K2e); bQ2b.alloc((size_t)N * (m.D.nlm - 1) * K2e);
            bFb2.alloc(N);
            tc::TcB2eBufs bufs{bGh.p, bGl.p, bFeat.p, bF0.p, bF0a.p, bSilud.p, bHh.p, bHb.p, bXm.p, bXmb.p, bQ2.p, bQ2b.p, bFb2.p};

            auto assemble = [&]() {
                if (m.Ez) k_zsw_force<T><<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bdsw.p, m.Eml.p, m.g_e.p);
                k_force_assemble<T><<<nblk(N), 256, 0, m.st>>>(N, m.brow.p, m.brev.p, m.bvec.p, m.g_e.p, m.bFz.p, m.F.p, m.vir_a.p);
            };
            auto assemble_in = [&]() {
                if (m.Ez) tc::k_zsw_atomic<<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bsnd.p, m.bdsw.p, m.Eml.p, m.F.p);
            };
            auto reduce = [&]() {
                k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                       m.Vg.p, m.enode.p);
            };
            cudaEvent_t eb[2];
            CK(cudaEventCreate(&eb[0])); CK(cudaEventCreate(&eb[1]));
            struct Var { int pe, pd; bool rounded; int asmb, nw; };
            int optin_2e = 0, dev_2e = 0;
            CK(cudaGetDevice(&dev_2e));
            CK(cudaDeviceGetAttribute(&optin_2e, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_2e));
            for (const Var v : {Var{3, 2, true, 0, 4}, Var{3, 3, false, 1, 4}, Var{3, 2, true, 1, 4}, Var{3, 2, true, 1, 2},
                                Var{3, 1, true, 1, 4}, Var{3, 1, true, 1, 2}}) {
                TcB2eFn fn = tc_b2e_pick(o.L, m.S, v.pe, v.pd, v.asmb, v.nw);
                const size_t smem_used = fn(N, 0, nullptr, nullptr, nullptr, tc::TcW2e{}, nullptr, nullptr, nullptr, nullptr, bufs, nullptr, nullptr, m.st, nullptr, nullptr);
                if (smem_used + 1024 > (size_t)optin_2e) continue;
                const tc::TcW2e tw = weights(v.rounded, v.pd);
                auto tl = [&](bool rec) {
                    if (v.asmb) CK(cudaMemcpyAsync(m.F.p, m.bFz.p, 3 * (size_t)N * sizeof(T), cudaMemcpyDeviceToDevice, m.st));
                    fn(N, ntile, dta.p, dtz.p, m.bz.p, tw, m.brow.p, dvec4.p, m.bsw.p, m.Eml.p, bufs, m.g_e.p, m.F.p, m.st,
                       rec ? eb[0] : nullptr, rec ? eb[1] : nullptr);
                };
                auto asmf = [&]() { if (v.asmb) assemble_in(); else assemble(); };
                const std::vector<T>& Fr = v.rounded ? FrefR : Fref;
                const std::vector<T>& Er = v.rounded ? ErefR : Eref;
                m.g_e.zero(3 * (size_t)m.E, m.st);
                m.Eml.zero((size_t)N, m.st);
                tl(false); asmf(); reduce();
                CK(cudaStreamSynchronize(m.st));
                CK(cudaGetLastError());
                std::vector<T> Ft, Et;
                m.F.down(Ft, 3 * (size_t)N); m.Eg.down(Et, 1);
                if (!std::isfinite((double)Et[0]) || !std::isfinite((double)Ft[0])) {
                    std::vector<T> hEml;
                    m.Eml.down(hEml, (size_t)N);
                    int n_nan_e = 0, first_e = -1, n_nan_f = 0, first_f = -1;
                    for (int i = 0; i < N; ++i) if (!std::isfinite((double)hEml[i])) { if (first_e < 0) first_e = i; ++n_nan_e; }
                    for (int i = 0; i < 3 * N; ++i) if (!std::isfinite((double)Ft[i])) { if (first_f < 0) first_f = i; ++n_nan_f; }
                    std::printf("  [DEBUG NaN] Et=%.6g Er=%.6g n_nan_e=%d(first=%d,Eml0=%.4g) n_nan_f=%d(first=%d) Ft0=(%.4g,%.4g,%.4g)\n",
                                (double)Et[0], (double)Er[0], n_nan_e, first_e, (double)hEml[0], n_nan_f, first_f,
                                (double)Ft[0], (double)Ft[1], (double)Ft[2]);
                }
                double fe = 0, fs = 0, fr = 0, fsg = 0;
                for (size_t k = 0; k < Ft.size(); ++k) {
                    const double d = (double)Ft[k] - (double)Fr[k];
                    fe = std::max(fe, std::fabs(d));
                    fs += d * d;
                    fr += (double)Fr[k] * (double)Fr[k];
                    fsg += d * (Fr[k] >= 0 ? 1.0 : -1.0);
                }
                const double ee = std::fabs((double)Et[0] - (double)Er[0]) / N;
                for (int k = 0; k < 5; ++k) { tl(false); asmf(); reduce(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> fk2, fa2, fr2, k1t, k2t, k3t;
                const auto t2 = Clock::now();
                while (o.bench_steps > 0 && ((int)fk2.size() < o.bench_steps || secs(t2) < 3.0)) {
                    CK(cudaEventRecord(ev[0], m.st));
                    tl(true);
                    CK(cudaEventRecord(ev[1], m.st));
                    asmf();
                    CK(cudaEventRecord(ev[2], m.st));
                    reduce();
                    CK(cudaEventRecord(ev[3], m.st));
                    CK(cudaEventSynchronize(ev[3]));
                    float a, b_, c, d1, d2, d3;
                    CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b_, ev[1], ev[2]));
                    CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
                    CK(cudaEventElapsedTime(&d1, ev[0], eb[0])); CK(cudaEventElapsedTime(&d2, eb[0], eb[1]));
                    CK(cudaEventElapsedTime(&d3, eb[1], ev[1]));
                    fk2.push_back(a); fa2.push_back(b_); fr2.push_back(c);
                    k1t.push_back(d1); k2t.push_back(d2); k3t.push_back(d3);
                }
                const double frel = std::sqrt(fs / std::max(fr, 1e-300)), fmean = fsg / std::max<size_t>(Ft.size(), 1);
                std::printf("tc2e pe%d pd%d%s%s nw%d: kernel %.3f ns/atom-step (k1 %.3f k2 %.3f k3 %.3f), assemble %.3f; forces max |diff| %.3e, rms "
                            "diff / rms F %.3e, mean signed diff %.2e; energy |diff| / atom %.3e; %d tiles, smem %zu B; %zu steps\n",
                            v.pe, v.pd, v.rounded ? " (FP16 weights)" : "", v.asmb ? " [forces in kernel]" : "", v.nw, med(fk2) * ns,
                            med(k1t) * ns, med(k2t) * ns, med(k3t) * ns, med(fa2) * ns, fe, frel, fmean, ee, ntile, smem_used, fk2.size());
                std::printf("RESULT_TC2E {\"name\": \"%s\", \"pe\": %d, \"pd\": %d, \"rounded\": %d, \"asm\": %d, \"nw\": %d, \"kernel_ns\": "
                            "%.4f, \"k1_ns\": %.4f, \"k2_ns\": %.4f, \"k3_ns\": %.4f, \"assemble_ns\": %.4f, \"ferr\": %.3e, \"frel\": %.3e, \"eerr\": %.3e}\n",
                            o.name.c_str(), v.pe, v.pd, v.rounded ? 1 : 0, v.asmb, v.nw, med(fk2) * ns, med(k1t) * ns, med(k2t) * ns, med(k3t) * ns,
                            med(fa2) * ns, fe, frel, ee);
            }
            CK(cudaEventDestroy(eb[0])); CK(cudaEventDestroy(eb[1]));
        }
#endif
    } else if (o.var == 3 && (o.C == 16 || o.C == 8)) {  // C 8: the S-G width diets
#if !defined(LOUPT_F64) && !defined(LOUPT_NO_TC)
        // V16 (loupt_tc_v16.cuh): compressed layer 0 (--l0-c, no dipoles), VT16 layer 1 (C 16, K2 8, H 32), B2-V layer 2
        // (Cm 16, H2 32) on an inner list with the flat-top switch; checked against the trainer on FP16-rounded weights
        const int C = o.C, H = o.H, Din = m.D.Din, Cm = o.Cm, Cv = o.Cv, H2 = o.H2, C0 = m.D.c0, Fc = m.D.Fc;
        const int SNc = Fc * o.nb, SNP = (SNc + 15) / 16 * 16;
        const int D2f = m.D.D2f, W = H + D2f, D2p = (D2f + 15) / 16 * 16, Wp_ = H + D2p;
        const int nb0 = C0 ? o.l0 : 1;
        // K3: --k3-paths 1, K3 8 only, on the fold (softnorm 0) of the C1 instance
        const bool fold_shape = (((m.S == 3 && C0 == 1) || (m.S == 2 && (C0 == 1 || C0 == 2)) || (m.S == 2 && C0 == 0 && o.nb == 8) ||
                                 (m.S == 4 && C0 == 0 && o.nb == 4)) && !o.l0cs) ||
                                (o.l0cs && (C0 * o.nb == 16 || (C0 == 4 && o.nb == 8)));  // with_cfg's K3 / PD 3 instances (--l0-cs: S 0; c0 4 nb 8: 32 G columns)
        // S-G width diets (3 Dec 2026): the one-layer K3 fold at lmax 2, S 0 c0 4 nb 4 (kt_v16_k1 / k3 OPT bits 22-25):
        // 1 = H 16; 6 = C 8 K2 4; 15 = C 8 K2 4 K3 4 H 16. -1: no V16 widths
        int diet = -1;
        {
            const int K3w = m.D.K3;
            if (C == 16 && o.K2 == 8 && (K3w == 0 || K3w == 8) && H == 32) diet = 0;
            else {
                const char* e1 = std::getenv("LOUPT_V16_ONE");
                const bool one = e1 && std::atoi(e1) != 0;
                const bool base = one && o.L == 2 && o.l0cs && C0 == 4 && o.nb == 4 && m.D.n3 == 3 && !o.softnorm && o.k3g.empty();
                if (base && C == 16 && o.K2 == 8 && K3w == 8 && H == 16) diet = 1;
                else if (base && C == 8 && o.K2 == 4 && K3w == 8 && H == 32) diet = 6;
                else if (base && C == 8 && o.K2 == 4 && K3w == 4 && H == 16) diet = 15;
                // lmax 1, no K3 (sub-1 ns track, 3 Dec 2026): 1 = H 16; 6 = C 8 K2 4; 7 = C 8 K2 4 H 16
                const bool base1 = one && o.L == 1 && o.l0cs && C0 == 4 && o.nb == 4 && K3w == 0 && !o.softnorm && o.k3g.empty();
                if (base1 && C == 16 && o.K2 == 8 && H == 16) diet = 1;
                else if (base1 && C == 8 && o.K2 == 4 && H == 32) diet = 6;
                else if (base1 && C == 8 && o.K2 == 4 && H == 16) diet = 7;
            }
        }
        const bool k3p = (m.D.K3 == 8 || (m.D.K3 == 4 && diet == 15)) && (m.D.n3 == 1 || m.D.n3 == 3) && !o.softnorm && fold_shape;
        const bool k3a = k3p && m.D.n3 == 3;  // + tr(A^3): Wp_2 32 rows (P | Q | R112 | A222)
        const bool k3g2 = o.k3g == "123:8/ppp,233:8/ppq" && k3a && o.L == 3 && o.K2 == 8;  // A2: OPT & 1536
        const bool k3g1 = (o.k3g == "123:8/ppp" && k3a && o.L == 3 && o.K2 == 8) || k3g2;  // OPT & 512 (no new columns)
        g_v16_diet = diet > 0 ? diet : 0;
        if (diet > 0) std::printf("v16 width diet %d (C %d K2 %d K3 %d H %d): OPT | %d << 22\n", diet, C, o.K2, m.D.K3, H, diet);
        const bool shape_ok = (o.k3g.empty() || k3g1) && (m.D.K3 == 0 || k3p) && !o.pblock && diet >= 0 && Cm == 16 && H2 == 32 && o.ron == 0.0 &&
                              (C0 > 0 ? !m.D.l0dip : m.D.Fq == 0) && o.hub.empty() && o.b2v_terms == "dtlg";
        TcV16Fn pick4 = shape_ok ? tc_v16_pick(o.L, o.l0cs ? 0 : m.S, C0, Cv, o.nb, nb0, 4, m.D2.nb) : nullptr;
        TcV16Fn pick2 = shape_ok ? tc_v16_pick(o.L, o.l0cs ? 0 : m.S, C0, Cv, o.nb, nb0, 2, m.D2.nb) : nullptr;
        if (!pick4 && !pick2) {
            std::printf("v16: no engine for this shape (C 16, K2 8, H 32, Cm 16, H2 32, lmax 2, S 3, nb 4, Cv 4, --l0-c 0..2, no dipoles)\n");
            std::fflush(stdout);
            std::exit(1);  // 3 Dec audit F11: scripts read rc 0 as a run
        } else {
            {  // LOUPT_V16_CH=1: chunked edges; LOUPT_V16_ONE=1 (implies CH): the one-layer pass, checked against this
               // model with layer 2's head output u2 zeroed (layer 2 then adds nothing to E or F)
                const char* ech = std::getenv("LOUPT_V16_CH");
                const char* eone = std::getenv("LOUPT_V16_ONE");
                g_v16_one = (eone && std::atoi(eone) != 0) ? 1 : 0;
                g_v16_ch = (g_v16_one || (ech && std::atoi(ech) != 0)) ? 1 : 0;
                const char* esb = std::getenv("LOUPT_V16_SB");  // with CH at PD 2: k3's lane-per-edge FP32 backward
                // the one-layer pass takes it by default (production since round k; LOUPT_V16_SB=0 turns it off)
                g_v16_sb = esb ? (std::atoi(esb) != 0 ? 1 : 0) : (g_v16_one ? 1 : 0);
                g_v16_sb_env = esb ? 1 : 0;
                // LOUPT_V16_PAIR=1 (with SB): list 1 sorted by sender species within each receiver, runs padded to even
                // length with dead records; k3 contracts dG for two edges a lane in binary16
                const char* epr = std::getenv("LOUPT_V16_PAIR");
                g_v16_pair = (g_v16_sb && epr && std::atoi(epr) != 0) ? 1 : 0;
                if (g_v16_pair) std::printf("v16 edge-paired binary16 k3 contraction (list 1 species-sorted, padded)\n");
                if (g_v16_one) {
                    std::vector<T> hz;
                    m.p.down(hz, m.ntot);
                    for (long k = 0; k < m.slots[m.iu2].n; ++k) hz[m.slots[m.iu2].off + k] = (T)0;
                    m.p.up(hz);
                }
                if (g_v16_ch || g_v16_one || g_v16_sb) std::printf("v16 chunked edges %d, one layer %d (u2 zeroed), lane-per-edge k3 %d\n", g_v16_ch, g_v16_one, g_v16_sb);
            }
            // random-weight bench (no --load): init_params leaves the pair tail's Wt at 0, so the engine's tail would be
            // checked against nothing (3 Dec audit F7); random Wt of a trained one's size here, the bench only (training's init unchanged)
            if (o.load.empty() && m.iWt >= 0) {
                std::vector<T> hz;
                m.p.down(hz, m.ntot);
                bool zero = true;
                for (long k = 0; k < m.slots[m.iWt].n; ++k) zero = zero && hz[m.slots[m.iWt].off + k] == (T)0;
                if (zero) {
                    std::mt19937_64 rng(o.seed + 977);
                    std::normal_distribution<double> nd(0.0, 5.0);  // trained Wt: |w| ~ 1-50 (kx7, --tail-amp 0.02)
                    for (long k = 0; k < m.slots[m.iWt].n; ++k) hz[m.slots[m.iWt].off + k] = (T)nd(rng);
                    m.p.up(hz);
                    std::printf("v16 bench: random Wt (N(0, 5), %ld weights) for the pair tail\n", (long)m.slots[m.iWt].n);
                }
            }
            m.forward(); m.reverse_forces();
            std::vector<T> Fref, Eref, hp, hmu, histd, histd2;
            m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
            m.p.down(hp, m.ntot);
            m.mu.down(hmu, (size_t)Din);
            m.istd.down(histd, (size_t)Din);
            m.istd2.down(histd2, (size_t)D2f);
            auto r16 = [](float x) { return __half2float(__float2half_rn(x)); };
            struct PacksV16 {
                std::vector<uint4> v4;
                std::vector<uint2> v2;
                std::vector<float> alphaf, alphax, w0s, w0b;  // alphax: W1 exact (PD 3)
                size_t C1[4], C1T[4], WpT[4], Wp[4], W1T, W1, WxT, Wx, WvT, Wv, W3T, W3;
                size_t C1F[4], C1FT[4], C1V, C1VT;  // hv 524288: Wp / Wv folded into C1 (from the unrounded weights)
            };
            auto build = [&](const std::vector<T>& hw) {
                PacksV16 P{};
                auto add = [&](const float* B, int Kr, int Nr, int ldb, int KP, int NP_) {
                    const size_t o0 = P.v4.size();
                    tc::pack_b(B, Kr, Nr, ldb, KP, NP_, P.v4);
                    for (size_t k = o0; k < P.v4.size(); ++k) P.v2.push_back(make_uint2(P.v4[k].x, P.v4[k].y));
                    return o0;
                };
                std::vector<float> tmp;
                for (int l = 0; l <= o.L; ++l) {
                    const float* c1 = hw.data() + m.slots[m.iC1[l]].off;  // [S][Fc nb][C]
                    P.C1[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) add(c1 + (size_t)zi * SNc * C, SNc, C, C, SNP, C);
                    P.C1T[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        tmp.assign((size_t)C * SNc, 0.0f);
                        for (int sn = 0; sn < SNc; ++sn)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * SNc + sn] = c1[((size_t)zi * SNc + sn) * C + c];
                        add(tmp.data(), C, SNc, SNc, (C + 15) / 16 * 16, SNP);  // C 8: K padded to 16 (zero rows)
                    }
                }
                for (int l = 1; l <= o.L; ++l) {
                    const float* wp = hw.data() + m.slots[m.iWp[l]].off;
                    const int np2 = 2 * o.K2;  // P | Q (the K3 rows past them are not used off the fold)
                    tmp.assign((size_t)C * np2, 0.0f);
                    for (int k = 0; k < np2; ++k)
                        for (int c = 0; c < C; ++c) tmp[(size_t)c * np2 + k] = wp[(size_t)k * C + c];
                    P.WpT[l] = add(tmp.data(), C, np2, np2, (C + 15) / 16 * 16, (np2 + 7) / 8 * 8);
                    P.Wp[l] = add(wp, np2, C, C, (np2 + 15) / 16 * 16, C);
                }
                {  // the fold (softnorm 0): C1F_l[z] = C1_l[z] Wp_l^T [SNc][16], C1V[z] = C1_1[z] [Wvs^T | Wvr^T] [SNc][2 Cv],
                   // in double from the unrounded weights (hp): FP16 rounding happens once, in the packing. k3p: Wp_1 has
                   // 32 rows (P | Q | P112 | Q112), Wp_2 24 (P | Q | R112); C1FT[l] then K 32 (zero rows past 24)
                    const int nv = 2 * Cv;
                    for (int l = 1; l <= o.L; ++l) {
                        const int np2 = 2 * o.K2 + ((k3p && l <= 2) ? (l == 1 || k3a ? 2 : 1) * m.D.K3 : 0), npk = (np2 + 15) / 16 * 16;  // l 3: P | Q
                        std::vector<float> f((size_t)SNc * np2), ft((size_t)np2 * SNc);
                        const float* c1 = hp.data() + m.slots[m.iC1[l]].off;
                        const float* wp = hp.data() + m.slots[m.iWp[l]].off;  // [np][C]
                        std::vector<std::vector<float>> fz(m.S);
                        P.C1F[l] = P.v4.size();
                        for (int zi = 0; zi < m.S; ++zi) {
                            for (int sn = 0; sn < SNc; ++sn)
                                for (int k = 0; k < np2; ++k) {
                                    double s = 0.0;
                                    for (int c = 0; c < C; ++c) s += (double)c1[((size_t)zi * SNc + sn) * C + c] * wp[(size_t)k * C + c];
                                    f[(size_t)sn * np2 + k] = (float)s;
                                }
                            fz[zi] = f;
                            add(f.data(), SNc, np2, np2, SNP, np2);
                        }
                        P.C1FT[l] = P.v4.size();
                        for (int zi = 0; zi < m.S; ++zi) {
                            for (int sn = 0; sn < SNc; ++sn)
                                for (int k = 0; k < np2; ++k) ft[(size_t)k * SNc + sn] = fz[zi][(size_t)sn * np2 + k];
                            add(ft.data(), np2, SNc, SNc, npk, SNP);
                        }
                    }
                    const float* c1 = hp.data() + m.slots[m.iC1[1]].off;
                    const float* wvs = hp.data() + m.slots[m.iWvs].off;  // [Cv][C]
                    const float* wvr = hp.data() + m.slots[m.iWvr].off;
                    std::vector<float> v((size_t)SNc * nv), vt((size_t)nv * SNc);
                    std::vector<std::vector<float>> vz(m.S);
                    P.C1V = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        for (int sn = 0; sn < SNc; ++sn)
                            for (int q = 0; q < nv; ++q) {
                                const float* wr = q < Cv ? wvs + (size_t)q * C : wvr + (size_t)(q - Cv) * C;
                                double s = 0.0;
                                for (int c = 0; c < C; ++c) s += (double)c1[((size_t)zi * SNc + sn) * C + c] * wr[c];
                                v[(size_t)sn * nv + q] = (float)s;
                            }
                        vz[zi] = v;
                        add(v.data(), SNc, nv, nv, SNP, nv);
                    }
                    P.C1VT = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        for (int sn = 0; sn < SNc; ++sn)
                            for (int q = 0; q < nv; ++q) vt[(size_t)q * SNc + sn] = vz[zi][(size_t)sn * nv + q];
                        add(vt.data(), nv, SNc, SNc, 16, SNP);
                    }
                }
                {
                    const float* w1 = hw.data() + m.slots[m.iW1].off;
                    std::vector<float> w1f((size_t)H * Din);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) w1f[(size_t)h * Din + d] = w1[(size_t)h * Din + d] * histd[d];
                    tmp.assign((size_t)Din * H, 0.0f);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) tmp[(size_t)d * H + h] = w1f[(size_t)h * Din + d];
                    P.W1T = add(tmp.data(), Din, H, H, (Din + 15) / 16 * 16, H);  // k3p: Din 40, rows 40-47 zero
                    P.W1 = add(w1f.data(), H, Din, Din, H, (Din + 7) / 8 * 8);  // lmax 1 C 8 K2 4: Din 12, two n tiles
                    const float* al = hw.data() + m.slots[m.ial].off;
                    P.alphaf.assign((size_t)m.S * H, 0.0f);
                    P.alphax.assign((size_t)m.S * H, 0.0f);
                    for (int z = 0; z < m.S; ++z)
                        for (int h = 0; h < H; ++h) {
                            double sx = al[(size_t)z * H + h];
                            for (int d = 0; d < Din; ++d) sx -= (double)w1f[(size_t)h * Din + d] * hmu[d];
                            P.alphax[(size_t)z * H + h] = (float)sx;
                            double s = al[(size_t)z * H + h];
                            for (int d = 0; d < Din; ++d) s -= (double)r16(w1f[(size_t)h * Din + d]) * hmu[d];  // the W1 the MMAs read (high halves): its rounding then multiplies x - mu, not x
                            P.alphaf[(size_t)z * H + h] = (float)s;
                        }
                }
                {
                    const float* wx = hw.data() + m.slots[m.iWx].off;  // [Cm][H]
                    tmp.assign((size_t)H * Cm, 0.0f);
                    for (int c = 0; c < Cm; ++c)
                        for (int h = 0; h < H; ++h) tmp[(size_t)h * Cm + c] = wx[(size_t)c * H + h];
                    P.WxT = add(tmp.data(), H, Cm, Cm, H, Cm);
                    P.Wx = add(wx, Cm, H, H, Cm, H);
                }
                {
                    const float* wvs = hw.data() + m.slots[m.iWvs].off;
                    const float* wvr = hw.data() + m.slots[m.iWvr].off;
                    std::vector<float> wv((size_t)(2 * Cv) * C), wvt((size_t)C * (2 * Cv));
                    for (int k = 0; k < Cv; ++k)
                        for (int c = 0; c < C; ++c) {
                            wv[(size_t)k * C + c] = wvs[(size_t)k * C + c];
                            wv[(size_t)(Cv + k) * C + c] = wvr[(size_t)k * C + c];
                            wvt[(size_t)c * (2 * Cv) + k] = wvs[(size_t)k * C + c];
                            wvt[(size_t)c * (2 * Cv) + Cv + k] = wvr[(size_t)k * C + c];
                        }
                    P.WvT = add(wvt.data(), C, 2 * Cv, 2 * Cv, (C + 15) / 16 * 16, 2 * Cv);
                    P.Wv = add(wv.data(), 2 * Cv, C, C, 16, C);
                }
                {
                    const float* w3 = hw.data() + m.slots[m.iW3].off;
                    std::vector<float> w3f((size_t)H2 * W);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) w3f[(size_t)h * W + d] = w3[(size_t)h * W + d] * (d < H ? 1.0f : histd2[d - H]);
                    tmp.assign((size_t)W * H2, 0.0f);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) tmp[(size_t)d * H2 + h] = w3f[(size_t)h * W + d];
                    P.W3T = add(tmp.data(), W, H2, H2, Wp_, H2);
                    P.W3 = add(w3f.data(), H2, W, W, H2, Wp_);
                }
                P.w0s.assign((size_t)std::max(C0, 1) * 16, 0.0f);
                P.w0b.assign((size_t)std::max(C0, 1) * 4, 0.0f);
                if (C0) {
                    // [C0][Fw]: Fw = Fq (Fq = S nb0), or S + Fq with --l0-cs (the species one-hot first: s_j's bias)
                    const float* wl0 = hw.data() + m.slots[m.iWl0].off;
                    const int Fw = m.D.Fw, off = m.D.Fw - m.D.Fq;
                    for (int c = 0; c < C0; ++c)
                        for (int s = 0; s < m.S; ++s) {
                            for (int n = 0; n < nb0; ++n)
                                P.w0s[(size_t)(c * 4 + s) * 4 + n] = (float)(kL0Q * (double)wl0[(size_t)c * Fw + off + s * nb0 + n]);
                            if (off) P.w0b[(size_t)c * 4 + s] = wl0[(size_t)c * Fw + s];
                        }
                }
                return P;
            };
            std::vector<T> hpr = hp;
            for (int l = 0; l <= o.L; ++l) {
                const auto& s = m.slots[m.iC1[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            for (int l = 1; l <= o.L; ++l) {
                const auto& s = m.slots[m.iWp[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW1];
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < Din; ++d) {
                        T& x = hpr[s.off + (size_t)h * Din + d];
                        x = r16(x * histd[d]) / histd[d];
                    }
            }
            for (int idx : {m.iWx, m.iWvs, m.iWvr}) {
                const auto& s = m.slots[idx];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW3];
                for (int h = 0; h < H2; ++h)
                    for (int d = 0; d < W; ++d) {
                        T& x = hpr[s.off + (size_t)h * W + d];
                        const float sc = d < H ? 1.0f : histd2[d - H];
                        x = r16(x * sc) / sc;
                    }
            }
            CK(cudaMemcpy(m.p.p, hpr.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            m.forward(); m.reverse_forces();
            std::vector<T> FrefR, ErefR;
            m.F.down(FrefR, 3 * (size_t)N); m.Eg.down(ErefR, 1);
            CK(cudaMemcpy(m.p.p, hp.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));

            const PacksV16 PT = build(hp), PR = build(hpr);
            Buf<uint2> d2t, d2r;
            Buf<uint4> d4t;
            Buf<float> dat, dar, dax, dw0t, dw0r, dw0b;
            d2t.up(PT.v2); dat.up(PT.alphaf); dw0t.up(PT.w0s); dw0b.up(PT.w0b);
            d2r.up(PR.v2); dar.up(PR.alphaf); dw0r.up(PR.w0s);
            d4t.up(PT.v4); dax.up(PT.alphax);
            // PD 2: high halves only; wide (hv 1048576, PD 3 in kt_v16_k1 / k3): the unrounded weights' uint4 packs (same
            // offsets), alpha exact; kt_v16_k2 / k2h's W3 stays uint2
            auto weights = [&](bool rounded, bool wide = false) {
                if (wide) rounded = false;
                const PacksV16& P = rounded ? PR : PT;
                const uint2* base = rounded ? d2r.p : d2t.p;
                auto at = [&](size_t off) { return wide ? (const void*)(d4t.p + off) : (const void*)(base + off); };
                auto at2 = [&](size_t off) { return (const void*)(base + off); };
                tc::TcW2v16 tw{};
                for (int l = 0; l <= o.L; ++l) { tw.l1.C1[l] = at(P.C1[l]); tw.l1.C1T[l] = at(P.C1T[l]); }
                for (int l = 1; l <= o.L; ++l) { tw.l1.WpT[l] = at(P.WpT[l]); tw.l1.Wp[l] = at(P.Wp[l]); }
                for (int l = 1; l <= o.L; ++l) { tw.C1F[l] = at(P.C1F[l]); tw.C1FT[l] = at(P.C1FT[l]); }
                tw.C1V = at(P.C1V); tw.C1VT = at(P.C1VT);
                tw.l1.W1T = at(P.W1T); tw.l1.W1 = at(P.W1);
                tw.l1.alpha = wide ? dax.p : rounded ? dar.p : dat.p; tw.l1.u = m.par(m.iu);
                tw.l1.scale = m.scale; tw.l1.c0 = m.c0(); tw.l1.K = m.Ksn();
                tw.l1.rc = (float)m.o.rc1; tw.l1.warp = (float)o.warp; tw.l1.softnorm = o.softnorm;
                tw.rc2 = (float)m.o.rc2; tw.ron2 = (float)m.o.ron2; tw.r0 = (float)o.r0;
                tw.ron_ang = (float)m.o.ron_ang; tw.rc_ang = (float)m.o.rc_ang;  // A4 shell (OPT & 16384 only)
                tw.ang_lm0 = m.o.ang_lmin * m.o.ang_lmin;
                tw.W0s = rounded ? dw0r.p : dw0t.p;
                tw.W0b = o.l0cs ? dw0b.p : nullptr;  // Wl0 stays FP32 in both references
                tw.WxT = at(P.WxT); tw.Wx = at(P.Wx); tw.WvT = at(P.WvT); tw.Wv = at(P.Wv);
                tw.W3T = at2(P.W3T); tw.W3 = at2(P.W3);
                tw.bx = m.par(m.ibx); tw.W2 = m.par(m.iW2);
                tw.Wvd = m.par(m.iWvd); tw.Wvt = m.par(m.iWvt); tw.Wvl = m.par(m.iWvl); tw.Wvg = m.par(m.iWvg);
                tw.alpha2 = m.par(m.ial2); tw.u2 = m.par(m.iu2);
                return tw;
            };
            // lists: the full one (layer 0), r < rc1 (layer 1), r < rc2 (layer 2); rows of one receiver stay contiguous
            Buf<float4> dvec4, dvec4_1, dvec4_2, dvec4_s;
            Buf<int> drow1, drow2, drow_s;
            // A4 shell (LOUPT_V16_SHELL=1 with --rc-ang): list 1 cut at rc_ang, the shell rc_ang <= r < rc1 its own list
            const bool shell = m.o.rc_ang > 0.0;
            g_v16_shell = 0; g_v16_shell_es = 0; g_v16_ilS = tc::V16Il{nullptr, nullptr, nullptr}; g_v16_rowS = nullptr;
            if (shell && !(o.l0cs && C0 == 4 && (m.D.nb == 4 || m.D.nb == 8) && g_v16_one && g_v16_ch && g_v16_sb && !g_v16_pair)) {
                std::fprintf(stderr, "LOUPT_V16_SHELL: needs --l0-cs with c0 4, nb 4 or 8, LOUPT_V16_CH=1 ONE=1 SB=1, no LOUPT_V16_PAIR\n");
                std::exit(1);
            }
            // --rc-ang-lmin >= 2: the band keeps l < L_min, so its edges stay in list 1 (to rc1) and the shell list is empty
            const bool shell_l = shell && m.o.ang_lmin == 1;
            const double rc1c = shell_l ? m.o.rc_ang : std::min(m.o.rc1, o.rc);
            int Es = 0;
            dvec4.alloc((size_t)m.E);
            tc::k_pack_edges<<<nblk(m.E), 256, 0, m.st>>>(m.E, m.bsnd.p, m.bz.p, m.bvec.p, dvec4.p);
            const bool sp1 = rc1c < o.rc - 1e-6 || g_v16_pair, sp2 = m.o.rc2 < o.rc - 1e-6;  // the paired list: its own
            int E1 = m.E, E2 = m.E;
            if (sp1 || sp2) {
                CK(cudaStreamSynchronize(m.st));
                std::vector<int> hrow;
                std::vector<float4> hvec;
                m.brow.down(hrow, (size_t)N + 1);
                dvec4.down(hvec, (size_t)m.E);
                auto cut = [&](double rcut, Buf<int>& drow, Buf<float4>& dv, bool pair = false, double rlo = 0.0) {
                    std::vector<int> hr((size_t)N + 1, 0);
                    std::vector<float4> hv;
                    hv.reserve((size_t)m.E + (pair ? 8 * (size_t)N : 0));
                    const float rsq = (float)(rcut * rcut), rlsq = (float)(rlo * rlo);
                    for (int i = 0; i < N; ++i) {
                        hr[i] = (int)hv.size();
                        if (pair) {  // by sender species (meta & 7), each species' run padded to even length (--l0-cs, no
                                     // species blocks in G: one run a receiver)
                            const bool bysp = !o.l0cs;
                            float4 dead;
                            dead.x = 1.0f; dead.y = 0.0f; dead.z = 0.0f;
                            const unsigned ones = 0xffffffffu;
                            std::memcpy(&dead.w, &ones, 4);
                            for (unsigned sp = 0; sp < (bysp ? 8u : 1u); ++sp) {
                                size_t n0 = hv.size();
                                for (int e = hrow[i]; e < hrow[i + 1]; ++e) {
                                    const float4 v = hvec[e];
                                    unsigned meta;
                                    std::memcpy(&meta, &v.w, 4);
                                    if ((!bysp || (meta & 7u) == sp) && v.x * v.x + v.y * v.y + v.z * v.z < rsq) hv.push_back(v);
                                }
                                if ((hv.size() - n0) & 1) hv.push_back(dead);
                            }
                            continue;
                        }
                        for (int e = hrow[i]; e < hrow[i + 1]; ++e) {
                            const float4 v = hvec[e];
                            const float rr = v.x * v.x + v.y * v.y + v.z * v.z;
                            if (rr < rsq && rr >= rlsq) hv.push_back(v);
                        }
                    }
                    hr[N] = (int)hv.size();
                    drow.up(hr); dv.up(hv);
                    return (int)hv.size();
                };
                if (sp1) E1 = cut(rc1c, drow1, dvec4_1, g_v16_pair != 0);
                if (shell) {
                    // --rc-ang-lmin >= 2: an empty shell list (rows only; the l = 0 / 1 band runs on list 1)
                    Es = cut(std::min(m.o.rc1, o.rc), drow_s, dvec4_s, false, shell_l ? m.o.rc_ang : 1e30);
                    if (shell_l)
                        std::printf("v16 shell: list 1 at rc_ang %.2f (ron_ang %.2f), shell %.2f <= r < %.2f: %.2f edges/atom\n",
                                    m.o.rc_ang, m.o.ron_ang, m.o.rc_ang, std::min(m.o.rc1, o.rc), (double)Es / N);
                    else
                        std::printf("v16 shell: --rc-ang-lmin %d: l >= %d off from %.2f to %.2f on list 1 (to %.2f), no shell list\n",
                                    m.o.ang_lmin, m.o.ang_lmin, m.o.ron_ang, m.o.rc_ang, std::min(m.o.rc1, o.rc));
                }
                if (g_v16_pair) std::printf("v16 paired list 1: %.2f records/atom (dead records included)\n", (double)E1 / N);
                if (sp2) E2 = cut(m.o.rc2, drow2, dvec4_2);
            }
            const int* p_row1 = sp1 ? drow1.p : m.brow.p;
            const float4* p_vec4_1 = sp1 ? dvec4_1.p : dvec4.p;
            const int* p_row2 = sp2 ? drow2.p : m.brow.p;
            const float4* p_vec4_2 = sp2 ? dvec4_2.p : dvec4.p;
            // the three lists as index lists (l2h bit 24: k0 / k0b on list 0; bit 25: k1 / k3 on list 1; bit 26: k2 / k2b on
            // list 2): sender << 5 | image code, the vector rebuilt from the frame's positions and one table of at most 32
            // shifts; refused (float4 lists kept) if an edge matches no shift
            Buf<unsigned> dil0, dil1, dil2, dil_s;
            Buf<float4> dpos4, dsh4;
            Buf<int> dtrow;          // --tail-rc: the full list at the tail cut-off (CSR) and its index entries
            Buf<unsigned> dtil;
            Buf<int> dtrowm;         // LOUPT_V16_FUSE0 (E4): per atom the first tail entry at r >= r0 (entries sorted by r)
            Buf<float4> dtab;        // the tail as per-pair cubics in r^2 (k_v16_tail_tab)
            const int tail_ni = 512;
            const int tail_lpa = std::getenv("LOUPT_V16_TAIL_LPA") ? std::atoi(std::getenv("LOUPT_V16_TAIL_LPA")) : 8;
            const bool tail_cheb = std::getenv("LOUPT_V16_TAIL_CHEB") && std::atoi(std::getenv("LOUPT_V16_TAIL_CHEB")) != 0;
            if (tail_lpa != 8 && tail_lpa != 16 && tail_lpa != 32) {
                std::fprintf(stderr, "LOUPT_V16_TAIL_LPA=%d: lanes an atom are 8, 16 or 32\n", tail_lpa);
                std::exit(1);
            }
            if (tail_cheb && o.tail_rc > 0.0 && m.S * (m.S + 1) / 2 * o.tail_k > 512) {  // k_v16_tail's sW[512]
                std::fprintf(stderr, "LOUPT_V16_TAIL_CHEB: %d species pairs x K %d > 512 weights (k_v16_tail's shared table); "
                                     "use the table form\n", m.S * (m.S + 1) / 2, o.tail_k);
                std::exit(1);
            }
            bool tail_on = false;
            double tail_epa = 0.0;
            g_v16_il0 = g_v16_il1 = g_v16_il2 = tc::V16Il{nullptr, nullptr, nullptr};
            {
                CK(cudaStreamSynchronize(m.st));
                std::vector<int> hz2;
                m.bz.down(hz2, (size_t)N);
                auto hbits_f = [](unsigned u) { float f; std::memcpy(&f, &u, 4); return f; };
                auto hbits_u = [](float f) { unsigned u; std::memcpy(&u, &f, 4); return u; };
                const Frame& fr = big[0];
                std::vector<float4> hpos((size_t)N), hsh;
                bool ok = fr.n == N && (size_t)N < (1u << 27);
                for (int a = 0; ok && a < N; ++a)
                    hpos[a] = make_float4((float)fr.pos[3 * a], (float)fr.pos[3 * a + 1], (float)fr.pos[3 * a + 2],
                                          hbits_f((unsigned)hz2[a]));
                double worst = 0.0;
                auto mk = [&](const int* drow, const float4* dv, int E, std::vector<unsigned>& hil) {
                    std::vector<int> hrow((size_t)N + 1);
                    std::vector<float4> hvec((size_t)E);
                    CK(cudaMemcpy(hrow.data(), drow, sizeof(int) * (N + 1), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hvec.data(), dv, sizeof(float4) * (size_t)E, cudaMemcpyDeviceToHost));
                    hil.assign((size_t)E, 0u);
                    for (int i = 0; ok && i < N; ++i)
                        for (int e = hrow[i]; ok && e < hrow[i + 1]; ++e) {
                            const float4 v = hvec[e];
                            if (hbits_u(v.w) == 0xffffffffu) { hil[e] = 0xffffffffu; continue; }  // a dead record (paired list)
                            const unsigned k = hbits_u(v.w) >> 3;
                            // vec = x_i - x_k(image) (build_edges), so the shift is vec - (x_i - x_k)
                            const double sx = v.x - (fr.pos[3 * i] - fr.pos[3 * k]), sy = v.y - (fr.pos[3 * i + 1] - fr.pos[3 * k + 1]),
                                         sz = v.z - (fr.pos[3 * i + 2] - fr.pos[3 * k + 2]);
                            int c = 0;
                            for (; c < (int)hsh.size(); ++c)
                                if (std::fabs(hsh[c].x - sx) + std::fabs(hsh[c].y - sy) + std::fabs(hsh[c].z - sz) < 1e-3) break;
                            if (c == (int)hsh.size()) {
                                if (c == 32) { ok = false; break; }
                                hsh.push_back(make_float4((float)sx, (float)sy, (float)sz, 0.0f));
                            }
                            hil[e] = (k << 5) | (unsigned)c;
                            const double rx = hpos[i].x - hpos[k].x + hsh[c].x - v.x, ry = hpos[i].y - hpos[k].y + hsh[c].y - v.y,
                                         rz = hpos[i].z - hpos[k].z + hsh[c].z - v.z;
                            worst = std::max(worst, std::sqrt(rx * rx + ry * ry + rz * rz));
                        }
                };
                std::vector<unsigned> h0, h1, h2;
                if (ok) mk(m.brow.p, dvec4.p, m.E, h0);
                if (ok && sp1) mk(drow1.p, dvec4_1.p, E1, h1);
                if (ok && sp2) mk(drow2.p, dvec4_2.p, E2, h2);
                std::vector<unsigned> hs_;
                if (ok && shell && Es > 0) mk(drow_s.p, dvec4_s.p, Es, hs_);
                std::vector<unsigned> ht;
                std::vector<int> htrow;
                if (ok && o.tail_rc > 0.0 && m.iWt >= 0) {  // --tail-rc: the pair term's own list (V16 index entries)
                    const EdgeList& Gt = Ltb;
                    bool tok = Gt.row.size() == (size_t)N + 1;
                    ht.assign(Gt.rcv.size(), 0u);
                    for (size_t e = 0; tok && e < Gt.rcv.size(); ++e) {
                        const int i = Gt.rcv[e], k = Gt.snd[e];
                        const double sx = Gt.vec[3 * e] - (fr.pos[3 * i] - fr.pos[3 * k]),
                                     sy = Gt.vec[3 * e + 1] - (fr.pos[3 * i + 1] - fr.pos[3 * k + 1]),
                                     sz = Gt.vec[3 * e + 2] - (fr.pos[3 * i + 2] - fr.pos[3 * k + 2]);
                        int c = 0;
                        for (; c < (int)hsh.size(); ++c)
                            if (std::fabs(hsh[c].x - sx) + std::fabs(hsh[c].y - sy) + std::fabs(hsh[c].z - sz) < 1e-3) break;
                        if (c == (int)hsh.size()) {
                            if (c == 32) { tok = false; break; }
                            hsh.push_back(make_float4((float)sx, (float)sy, (float)sz, 0.0f));
                        }
                        ht[e] = ((unsigned)k << 5) | (unsigned)c;
                    }
                    if (tok) { htrow = Gt.row; tail_on = true; tail_epa = (double)Gt.rcv.size() / N; }
                    else std::printf("v16 tail: list refused (atom order or more than 32 shifts); the bench runs without the tail\n");
                }
                if (ok) {
                    const size_t nsh = hsh.size();
                    hsh.resize(32, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
                    dpos4.up(hpos); dsh4.up(hsh); dil0.up(h0);
                    if (sp1) dil1.up(h1);
                    if (sp2) dil2.up(h2);
                    g_v16_il0 = {dil0.p, dpos4.p, dsh4.p};
                    g_v16_il1 = {sp1 ? dil1.p : dil0.p, dpos4.p, dsh4.p};
                    g_v16_il2 = {sp2 ? dil2.p : dil0.p, dpos4.p, dsh4.p};
                    if (shell) {
                        if (Es > 0) dil_s.up(hs_);
                        g_v16_ilS = {dil_s.p, dpos4.p, dsh4.p};
                        g_v16_rowS = drow_s.p;
                        g_v16_shell = 1;
                        g_v16_shell_es = Es > 0 ? 1 : 0;
                        g_v16_vecS = Es > 0 ? dvec4_s.p : nullptr;
                        g_v16_shell_u = 0; g_v16_shell_lpa = 8;
                        if (const char* sk = std::getenv("LOUPT_V16_SHELL_K")) {
                            int u = 0, lpa = 8;
                            if (std::sscanf(sk, "%d:%d", &u, &lpa) < 1 || !(u == 0 || u == 2 || u == 4) || !(lpa == 4 || lpa == 8)) {
                                std::fprintf(stderr, "LOUPT_V16_SHELL_K: \"U:LPA\" with U 0 / 2 / 4, LPA 4 / 8 (got %s)\n", sk);
                                std::exit(1);
                            }
                            g_v16_shell_u = u; g_v16_shell_lpa = lpa;
                        }
                        g_v16_shell_vec = std::getenv("LOUPT_V16_SHELL_VEC") && std::atoi(std::getenv("LOUPT_V16_SHELL_VEC")) != 0;
                        if (g_v16_shell_vec && !g_v16_shell_u) {
                            std::fprintf(stderr, "LOUPT_V16_SHELL_VEC=1 needs the batched sweeps (LOUPT_V16_SHELL_K=U:LPA)\n");
                            std::exit(1);
                        }
                        if (Es > 0)
                            std::printf("v16 shell sweeps: %s (%s list)\n",
                                        g_v16_shell_u ? (std::string("batched U ") + std::to_string(g_v16_shell_u) + " LPA " +
                                                         std::to_string(g_v16_shell_lpa)).c_str() : "shell_f / shell_b",
                                        g_v16_shell_vec ? "stored float4" : "index");
                    }
                    if (tail_on) {  // the table from the loaded Wt: Hermite cubics in u = r^2 (values and dV/du exact at the nodes)
                        std::vector<T> hw;
                        hw.resize((size_t)m.slots[m.iWt].n);
                        CK(cudaMemcpy(hw.data(), m.par(m.iWt), hw.size() * sizeof(T), cudaMemcpyDeviceToHost));
                        const int K = o.tail_k, P = m.S * (m.S + 1) / 2, NI = tail_ni;
                        const double rt = o.tail_rc, du = rt * rt / NI;
                        std::vector<double> bb(K), db(K);
                        auto vd = [&](int pp, double u, double& V, double& D) {  // V and dV/du * du
                            const double r = std::sqrt(u);
                            tail_basis(std::min(r, rt), rt, K, o.tail_amp, bb.data(), db.data());
                            V = 0.0; double dr = 0.0;
                            for (int k = 0; k < K; ++k) { V += (double)hw[(size_t)pp * K + k] * bb[k]; dr += (double)hw[(size_t)pp * K + k] * db[k]; }
                            if (r >= rt) { V = 0.0; dr = 0.0; }
                            D = r > 1e-3 ? dr / (2.0 * r) * du : 0.0;
                        };
                        std::vector<float4> ht4((size_t)P * NI);
                        for (int pp = 0; pp < P; ++pp)
                            for (int i = 0; i < NI; ++i) {
                                double V0, D0, V1, D1;
                                vd(pp, i * du, V0, D0); vd(pp, (i + 1) * du, V1, D1);
                                ht4[(size_t)pp * NI + i] = make_float4((float)V0, (float)D0, (float)(3.0 * (V1 - V0) - 2.0 * D0 - D1),
                                                                       (float)(2.0 * (V0 - V1) + D0 + D1));
                            }
                        dtab.up(ht4);
                    }
                    if (tail_on) { dtrow.up(htrow); dtil.up(ht); std::printf("v16 tail: rt %.2f, K %d, %.1f pairs/atom (full list, 4 B each)\n", o.tail_rc, o.tail_k, tail_epa); }
                    g_v16_fuse0 = 0;
                    if (const char* ef = std::getenv("LOUPT_V16_FUSE0"); ef && std::atoi(ef) != 0) {
                        // E4: k0b inside the tail-table sweep; its list (the full list at rt) must hold every edge inside r0
                        if (!tail_on || tail_cheb || C0 <= 0 || nb0 != 3 || !(C0 == 1 || C0 == 2 || C0 == 4) || !(o.r0 < o.tail_rc)) {
                            std::fprintf(stderr, "LOUPT_V16_FUSE0: needs the tail table (--tail-rc, not LOUPT_V16_TAIL_CHEB), layer 0 with "
                                                 "c0 1 / 2 / 4 and nb0 3, and r0 < tail rc (tail %d, c0 %d, nb0 %d, r0 %.2f)\n",
                                         (int)tail_on, C0, nb0, o.r0);
                            std::exit(1);
                        }
                        g_v16_fuse0 = 1;
                        // each receiver's tail entries by distance; rowm[i]: the first at r >= r0 + 1e-4 (the kernel tests u < r0^2)
                        std::vector<int> hm((size_t)N);
                        std::vector<std::pair<double, unsigned>> buf;
                        const EdgeList& Gt = Ltb;
                        for (int i = 0; i < N; ++i) {
                            buf.clear();
                            for (int e = htrow[i]; e < htrow[i + 1]; ++e) {
                                const double x = Gt.vec[3 * e], y = Gt.vec[3 * e + 1], z = Gt.vec[3 * e + 2];
                                buf.push_back({std::sqrt(x * x + y * y + z * z), ht[e]});
                            }
                            std::stable_sort(buf.begin(), buf.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
                            int mm = htrow[i];
                            for (size_t k = 0; k < buf.size(); ++k) {
                                ht[htrow[i] + k] = buf[k].second;
                                if (buf[k].first < o.r0 + 1e-4) mm = htrow[i] + (int)k + 1;
                            }
                            hm[i] = mm;
                        }
                        dtil.up(ht);
                        dtrowm.up(hm);
                        std::printf("v16 E4: k0b fused into the tail sweep (LOUPT_V16_FUSE0)\n");
                    }
                    std::printf("v16 index lists: 4 B an edge, %zu shifts, worst rebuilt-vector error %.2e A\n", nsh, worst);
                } else {
                    std::printf("v16 index lists: refused (atom order or more than 32 shifts); bits 24-26 run the float4 lists\n");
                }
            }
            std::printf("v16: layer 0 c0 %d (nb0 %d, r0 %.2f); rc1 %.2f: %.2f edges/atom; rc2 %.2f (ron2 %.2f): %.2f edges/atom; list %.2f\n",
                        C0, C0 ? nb0 : 0, C0 ? o.r0 : 0.0, m.o.rc1, (double)E1 / N, m.o.rc2, m.o.ron2, (double)E2 / N, (double)m.E / N);
            std::vector<int> hz, tat, tzv;
            m.bz.down(hz, (size_t)N);
            for (int z = 0; z < m.S; ++z) {
                int k = 0;
                for (int i = 0; i < N; ++i)
                    if (hz[i] == z) {
                        if (k % 16 == 0) tzv.push_back(z);
                        tat.push_back(i);
                        ++k;
                    }
                while (k % 16) { tat.push_back(-1); ++k; }
            }
            const int ntile = (int)tzv.size();
            Buf<int> dta, dtz;
            dta.up(tat); dtz.up(tzv);
            const size_t gh_n = (size_t)ntile * m.D.nlm * 16 * SNP;
            Buf<__half> bGh, bGl, bSend, bRecvB;
            Buf<float> bFeat, bF0, bSilud, bHb, bXmb, bVr, bVsb, bVrb, bS0, bDs, bAdj;
            Buf<uint32_t> bHhh, bHhl;
            const int sstr = Cv == 4 ? tc::b2v_send_stride<4>() : tc::b2v_send_stride<8>();
            const int rstr = Cv == 4 ? tc::b2v_recv_stride<4>() : tc::b2v_recv_stride<8>();
            bGh.alloc(gh_n); bGl.alloc(gh_n);
            // kt_v16_k1 / k3's feature tiles DTK (diets pad each group to 8 columns: lmax 1 C 8 K2 4 has Din 12, DTK 2)
            const int dt_k = (C == 8 ? 1 : 2) + (o.K2 == 4 ? 1 : o.L);
            const int dtk = std::max(Din / 8, dt_k + (m.D.K3 == 4 ? 1 : (k3p ? 1 : 0) + (k3a ? 1 : 0)) + (k3g1 ? 1 : 0) + (k3g2 ? 1 : 0));
            bFeat.alloc((size_t)ntile * dtk * 4 * 32); bF0.alloc((size_t)ntile * 4 * 32);
            bSilud.alloc((size_t)ntile * 4 * 4 * 32); bHb.alloc((size_t)ntile * 4 * 4 * 32);
            bHhh.alloc((size_t)ntile * 2 * 4 * 32); bHhl.alloc((size_t)ntile * 2 * 4 * 32);
            bSend.alloc((size_t)N * sstr); bRecvB.alloc((size_t)N * rstr);
            bXmb.alloc((size_t)N * 16);
            bVr.alloc((size_t)N * 3 * Cv); bVsb.alloc((size_t)N * 3 * Cv); bVrb.alloc((size_t)N * 3 * Cv);
            bS0.alloc((size_t)N * std::max(C0, 1)); bDs.alloc((size_t)N * std::max(C0, 1));
            bAdj.alloc(k3g1 ? (size_t)ntile * (k3g2 ? 22 : 15) * 4 * 32 : 1);  // g_v16_k3g is set per variant below
            tc::TcB2v16Bufs bufs{bGh.p, bGl.p, bFeat.p, bF0.p, bSilud.p, bHhh.p, bHhl.p, bHb.p, bSend.p, bRecvB.p,
                                 bXmb.p, bVr.p, bVsb.p, bVrb.p, bS0.p, bDs.p, bAdj.p};
            Buf<float> bShG0, bShDG0;  // A4 shell: G's and dG's l = 0 rows, [N * C0 nb] each
            if (shell) {
                if (!g_v16_shell) { std::fprintf(stderr, "LOUPT_V16_SHELL: needs the index lists (refused above)\n"); std::exit(1); }
                bShG0.alloc((size_t)N * C0 * m.D.nb); bShDG0.alloc((size_t)N * C0 * m.D.nb);
                if (!g_v16_shell_es) { CK(cudaMemset(bShG0.p, 0, sizeof(float) * (size_t)N * C0 * m.D.nb)); }
                bufs.dG0 = bShG0.p; bufs.dDG0 = bShDG0.p;
            }
            {
                // the engine's own memory: per-tile staging, per-atom layer state, the three edge lists (float4 + rows)
                const double tile_b = 4.0 * 32 * 4 * ((double)dtk + 1 + 4 + 4 + 2 + 2 + (k3g1 ? (k3g2 ? 22 : 15) : 0)) +
                                      2.0 * 2.0 * (double)m.D.nlm * 16 * SNP;
                const double atom_b = 2.0 * (sstr + rstr) + 4.0 * (16 + 9.0 * Cv + 2.0 * std::max(C0, 1)) + 8.0;  // + tile maps
                const double list_b = 16.0 * ((double)m.E + (sp1 ? E1 : 0) + (sp2 ? E2 : 0)) + 4.0 * (N + 1) * (1 + sp1 + sp2);
                const double tot = tile_b * ntile + atom_b * N + list_b;
                std::printf("v16 bytes/atom: tiles %.0f (%d tiles), state %.0f, lists %.0f (%.1f + %.1f + %.1f edges); total %.0f B = %.2f GB per 1M atoms\n",
                            tile_b * ntile / N, ntile, atom_b, list_b / N, (double)m.E / N, sp1 ? (double)E1 / N : 0.0,
                            sp2 ? (double)E2 / N : 0.0, tot / N, tot / N * 1e6 / 1e9);
            }
            const tc::TcW2v16* fuse_w = nullptr;  // E4: the variant's weights (W0s, r0, warp) for kt_v16_k0b_tail
            auto assemble_in = [&]() {  // ZBL switch edges; --tail-rc: the pair tail (timed with them, "zbl")
                if (m.Ez) tc::k_zsw_atomic<<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bsnd.p, m.bdsw.p, m.Eml.p, m.F.p);
                if (tail_on && g_v16_fuse0) {  // E4: the tail + layer 0's forces in one sweep (k0b skipped in the engine)
                    const float rt2 = (float)(o.tail_rc * o.tail_rc), idu = (float)(tail_ni / (o.tail_rc * o.tail_rc));
                    auto go = [&](auto kern) {
                        kern<<<(N + 31) / 32, 256, 0, m.st>>>(N, *fuse_w, dtrow.p, dtrowm.p, dtil.p, dpos4.p, dsh4.p, dtab.p, m.S, tail_ni, rt2, idu,
                                                              bDs.p, m.et.p, m.F.p);
                    };
                    if (C0 == 4) go(tc::kt_v16_k0b_tail<4, 3>);
                    else if (C0 == 2) go(tc::kt_v16_k0b_tail<2, 3>);
                    else go(tc::kt_v16_k0b_tail<1, 3>);
                }
                else if (tail_on && tail_cheb)
                    k_v16_tail<T><<<(int)(((long)N * 8 + 255) / 256), 256, 0, m.st>>>(N, dtrow.p, dtil.p, dpos4.p, dsh4.p, m.par(m.iWt), m.S,
                                                                                    o.tail_k, (float)o.tail_rc, (float)o.tail_amp, m.et.p, m.F.p);
                else if (tail_on) {  // default: the table (LOUPT_V16_TAIL_CHEB=1: the Chebyshev form), LOUPT_V16_TAIL_LPA lanes an atom
                    const float rt2 = (float)(o.tail_rc * o.tail_rc), idu = (float)(tail_ni / (o.tail_rc * o.tail_rc));
                    auto go = [&](auto kern, int lpa) {
                        kern<<<(int)(((long)N * lpa + 255) / 256), 256, 0, m.st>>>(N, dtrow.p, dtil.p, dpos4.p, dsh4.p, dtab.p, m.S, tail_ni,
                                                                                    rt2, idu, m.et.p, m.F.p);
                    };
                    if (tail_lpa == 32) go(k_v16_tail_tab<T, 32>, 32);
                    else if (tail_lpa == 16) go(k_v16_tail_tab<T, 16>, 16);
                    else go(k_v16_tail_tab<T, 8>, 8);
                }
            };
            auto reduce = [&]() {
                k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                       m.Vg.p, m.enode.p, tail_on ? m.et.p : nullptr);
            };
            cudaEvent_t eb[5];
            for (auto& e : eb) CK(cudaEventCreate(&e));
            int optin = 0, dev = 0;
            CK(cudaGetDevice(&dev));
            CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
            // nw 4; then nw 2 with g_v16_l2h (bit 0 k2h, bit 1 k2bh: two atoms a warp; bits 2 / 3 launch bounds 5 / 6)
            // LOUPT_V16_VARIANTS="nw:hv,..." picks the variants (default 4:0,2:0,2:2,2:3,2:19; launch bounds 5 / 6 (hv bits 2 / 3)
            // spill; bit 4: kt_v16_k2h's dVr prefetch and all-lane part 3).
            // Without it, Cv 4 models run the production variant, split binary16 PE 3 PD 2 (6857715), one and two layers.
            // Plain binary16 (+ bit 18 = 7119859; B200 round k: one layer 2.41 -> 2.08 ns) was the one-layer default for
            // an hour on 3 Dec and is not: on trained weights it is 8.4-9.7 meV/A rms off the FP32 trainer (km0; split
            // 2.7-3.4), 6.8-7.4 (kn0), 7.3-8.0 (kob, two layers), +1.3..2.9 meV/A in quadrature; the random-weight bench
            // had promised ~3. Other shapes keep the old list.
            std::vector<std::pair<int, int>> vlist = {{4, 0}, {2, 0}, {2, 2}, {2, 3}, {2, 19}};
            if (Cv == 4) vlist = {{2, 6857715}};
            if (const char* ev_ = std::getenv("LOUPT_V16_VARIANTS")) {
                vlist.clear();
                std::string sv(ev_);
                size_t p0 = 0;
                while (p0 < sv.size()) {
                    size_t p1 = sv.find(',', p0);
                    if (p1 == std::string::npos) p1 = sv.size();
                    const std::string it = sv.substr(p0, p1 - p0);
                    const size_t c = it.find(':');
                    if (c == std::string::npos) {
                        std::fprintf(stderr, "LOUPT_V16_VARIANTS: entry \"%s\" is not nw:hv\n", it.c_str());
                        std::exit(1);
                    }
                    vlist.push_back({std::atoi(it.substr(0, c).c_str()), std::atoi(it.substr(c + 1).c_str())});
                    p0 = p1 + 1;
                }
            }
            // the engine computes no virial: k_frame_reduce would sum the trainer's last per-atom virial (stale) into Vg
            // (3 Dec audit F9); zeroed, so the engine's Vg is 0, not the reference's
            m.vir_a.zero(9 * (size_t)N, m.st);
            std::printf("v16: the engine computes no virial (stress not computed; its Vg is zero)\n");
            for (size_t vv = 0; vv < vlist.size(); ++vv) {
                const int nw = vlist[vv].first, hv = vlist[vv].second;
                // layer 2's Cv 4 kernels (k2h / k2bh / k2bp and their bits: 1, 2, 4, 8, 16, 256, 512, 1024, 2^21, 2^22);
                // Cv 8 runs kt_v16_k2 / kt_v16_k2b with any of k1 / k3's bits
                constexpr int kL2Cv4 = 1 | 2 | 4 | 8 | 16 | 256 | 512 | 1024 | 2097152 | 4194304;
                if ((hv & kL2Cv4) && Cv != 4) {
                    std::printf("v16 nw%d h%d: layer 2's bits (%d) are Cv 4 only, skipped\n", nw, hv, hv & kL2Cv4);
                    continue;
                }
                if ((hv & 524288) && o.softnorm) {
                    std::printf("v16 nw%d h%d: the Wp / Wv fold (hv 524288) needs --softnorm 0, skipped\n", nw, hv);
                    continue;
                }
                if (k3p && !((hv & 524288) && (hv & 128) && (hv & 32) && (hv & 64))) {
                    std::printf("v16 nw%d h%d: K3 runs on the fold only (hv 524288 + 128 + 64 + 32), skipped\n", nw, hv);
                    continue;
                }
                if ((hv & 1048576) && !(nw == 2 && (hv & 524288) && (hv & 128) && (hv & 64) && (hv & 32) &&
                                        fold_shape)) {
                    std::printf("v16 nw%d h%d: PD 3 (hv 1048576) runs on the fold (nw 2, hv 524288 + 128 + 64 + 32; "
                                "bit 15 optional), skipped\n", nw, hv);
                    continue;
                }
                g_v16_l2h = hv;
                g_v16_k3p = k3p ? (k3a ? 2 : 1) : 0;
                g_v16_k3g = k3g2 ? 2 : (k3g1 ? 1 : 0);
                TcV16Fn fn = nw == 4 ? pick4 : pick2;
                if (!fn) continue;
                const size_t smem_used = fn(N, 0, nullptr, nullptr, tc::TcW2v16{}, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, nullptr, bufs, nullptr, m.st, nullptr);
                if (smem_used + 1024 > (size_t)optin) {
                    std::printf("v16 nw%d: %zu B shared memory a block > the device's %d B, skipped\n", nw, smem_used, optin);
                    continue;
                }
                const tc::TcW2v16 tw = (hv & 1048576) ? weights(false, true) : weights(true);
                fuse_w = &tw;
                auto tl = [&](bool rec) {
                    CK(cudaMemcpyAsync(m.F.p, m.bFz.p, 3 * (size_t)N * sizeof(T), cudaMemcpyDeviceToDevice, m.st));
                    fn(N, ntile, dta.p, dtz.p, tw, p_row1, p_vec4_1, p_row2, p_vec4_2, m.brow.p, dvec4.p, m.bz.p, m.bsw.p, m.Eml.p, bufs,
                       m.F.p, m.st, rec ? eb : nullptr);
                };
                m.Eml.zero((size_t)N, m.st);
                tl(false); assemble_in(); reduce();
                CK(cudaStreamSynchronize(m.st));
                CK(cudaGetLastError());
                std::vector<T> Ft, Et;
                m.F.down(Ft, 3 * (size_t)N); m.Eg.down(Et, 1);
                if (vv == 0 && C0 > 0) {  // scale of the layer-0 sender scalars s_j (FP16 hi / lo staging of phi s_j)
                    std::vector<float> hs;
                    bS0.down(hs, (size_t)N * C0);
                    for (int c = 0; c < C0; ++c) {
                        double ss = 0, mx = 0, mn = 1e300;
                        for (int i = 0; i < N; ++i) {
                            const double x = std::fabs((double)hs[(size_t)i * C0 + c]);
                            ss += x * x; mx = std::max(mx, x); mn = std::min(mn, x);
                        }
                        std::printf("v16 s0[%d]: rms %.3e, max %.3e, min %.3e\n", c, std::sqrt(ss / N), mx, mn);
                    }
                }
                auto cmp = [&](const std::vector<T>& Fr, const std::vector<T>& Er, double& fe, double& frel, double& fmean, double& ee) {
                    double fs = 0, fr = 0, fsg = 0;
                    fe = 0;
                    for (size_t k = 0; k < Ft.size(); ++k) {
                        const double d = (double)Ft[k] - (double)Fr[k];
                        fe = std::max(fe, std::fabs(d));
                        fs += d * d;
                        fr += (double)Fr[k] * (double)Fr[k];
                        fsg += d * (Fr[k] >= 0 ? 1.0 : -1.0);
                    }
                    frel = std::sqrt(fs / std::max(fr, 1e-300));
                    fmean = fsg / std::max<size_t>(Ft.size(), 1);
                    ee = std::fabs((double)Et[0] - (double)Er[0]) / N;
                };
                double fe, frel, fmean, ee, fe_u, frel_u, fmean_u, ee_u;
                cmp(FrefR, ErefR, fe, frel, fmean, ee);
                cmp(Fref, Eref, fe_u, frel_u, fmean_u, ee_u);
                {  // the deviation in meV/A (rms over force components, as the trainer's force RMSE) on this frame
                    double fr = 0;
                    for (size_t k = 0; k < Fref.size(); ++k) fr += (double)Fref[k] * (double)Fref[k];
                    const double rmsF = std::sqrt(fr / std::max<size_t>(Fref.size(), 1));
                    std::printf("v16 dev h%d: %.2f meV/A rms engine - FP32 trainer (frame rms F %.3f eV/A)\n", hv, 1000.0 * frel_u * rmsF, rmsF);
                }
                if (!std::isfinite((double)Et[0]) || !std::isfinite(frel)) std::printf("  v16: non-finite energy or forces (E %.6g)\n", (double)Et[0]);
                for (int k = 0; k < 5; ++k) { tl(false); assemble_in(); reduce(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> tk, ta_, t0v, t1v, t2v, t2bv, t3v, t0bv;
#ifdef LOUPT_TC_PROF
                {
                    const unsigned long long z16[16] = {};
                    CK(cudaMemcpyToSymbol(tc::g_tc_prof, z16, sizeof(z16)));
                }
#endif
                const auto t1 = Clock::now();
                while (o.bench_steps > 0 && ((int)tk.size() < o.bench_steps || secs(t1) < 3.0)) {
                    CK(cudaEventRecord(ev[0], m.st));
                    tl(true);
                    CK(cudaEventRecord(ev[1], m.st));
                    assemble_in();
                    CK(cudaEventRecord(ev[2], m.st));
                    reduce();
                    CK(cudaEventRecord(ev[3], m.st));
                    CK(cudaEventSynchronize(ev[3]));
                    float a, b_, d0, d1, d2, d2b, d3, d0b;
                    CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b_, ev[1], ev[2]));
                    CK(cudaEventElapsedTime(&d0, ev[0], eb[0])); CK(cudaEventElapsedTime(&d1, eb[0], eb[1]));
                    CK(cudaEventElapsedTime(&d2, eb[1], eb[2])); CK(cudaEventElapsedTime(&d2b, eb[2], eb[3]));
                    CK(cudaEventElapsedTime(&d3, eb[3], eb[4])); CK(cudaEventElapsedTime(&d0b, eb[4], ev[1]));
                    tk.push_back(a); ta_.push_back(b_);
                    t0v.push_back(d0); t1v.push_back(d1); t2v.push_back(d2); t2bv.push_back(d2b); t3v.push_back(d3); t0bv.push_back(d0b);
                }
#ifdef LOUPT_TC_PROF
                {
                    unsigned long long pc[16];
                    CK(cudaMemcpyFromSymbol(pc, tc::g_tc_prof, sizeof(pc)));
                    double s1 = 0, s3 = 0;
                    for (int k = 4; k < 10; ++k) s1 += (double)pc[k];
                    for (int k = 10; k < 16; ++k) s3 += (double)pc[k];
                    const double nt = (double)ntile * (double)std::max<size_t>(tk.size(), 1);
                    auto pct = [&](int k, double s) { return 100.0 * (double)pc[k] / std::max(s, 1.0); };
                    std::printf("v16 phases nw%d h%d: k1 %.0f warp cycles a tile: edge basis+stage %.1f%%, edge mma+G %.1f%%, G out %.1f%%, "
                                "dense fwd %.1f%%, head %.1f%% | k3 %.0f: Z1b+Xb %.1f%%, G in %.1f%%, dense rev %.1f%%, edge geo+stage %.1f%%, "
                                "edge mma+T %.1f%%, contract+atomics %.1f%%\n",
                                nw, hv, s1 / nt, pct(4, s1), pct(5, s1), pct(6, s1), pct(7, s1), pct(8, s1), s3 / nt, pct(10, s3), pct(11, s3),
                                pct(12, s3), pct(13, s3), pct(14, s3), pct(15, s3));
                }
#endif
                std::printf("v16 c0 %d nw%d h%d: kernel %.3f ns/atom-step (k0 %.3f k1 %.3f k2 %.3f k2b %.3f k3 %.3f k0b %.3f), zbl %.3f; "
                            "forces vs FP16-weight trainer: max |diff| %.3e, rms diff / rms F %.3e, mean signed %.2e, energy |diff| / atom %.3e; "
                            "vs FP32 weights: frel %.3e eerr %.3e mean signed %.2e; %d tiles, smem %zu B; %zu steps\n",
                            C0, nw, hv, med(tk) * ns, med(t0v) * ns, med(t1v) * ns, med(t2v) * ns, med(t2bv) * ns, med(t3v) * ns, med(t0bv) * ns,
                            med(ta_) * ns, fe, frel, fmean, ee, frel_u, ee_u, fmean_u, ntile, smem_used, tk.size());
                std::printf("RESULT_V16 {\"name\": \"%s\", \"c0\": %d, \"nw\": %d, \"l2h\": %d, \"N\": %d, \"kernel_ns\": %.4f, \"k0_ns\": %.4f, \"k1_ns\": %.4f, "
                            "\"k2_ns\": %.4f, \"k2b_ns\": %.4f, \"k3_ns\": %.4f, \"k0b_ns\": %.4f, \"zbl_ns\": %.4f, \"ferr\": %.3e, \"frel\": %.3e, "
                            "\"fmean\": %.3e, \"eerr\": %.3e, \"frel_fp32w\": %.3e, \"eerr_fp32w\": %.3e, \"fmean_fp32w\": %.3e, \"e1_per_atom\": %.3f, \"e2_per_atom\": %.3f, "
                            "\"smem\": %zu}\n",
                            o.name.c_str(), C0, nw, hv, N, med(tk) * ns, med(t0v) * ns, med(t1v) * ns, med(t2v) * ns, med(t2bv) * ns, med(t3v) * ns,
                            med(t0bv) * ns, med(ta_) * ns, fe, frel, fmean, ee, frel_u, ee_u, fmean_u, (double)E1 / N, (double)E2 / N, smem_used);
            }
            for (auto& e : eb) CK(cudaEventDestroy(e));
        }
#endif
    } else if (o.var == 3) {
#if !defined(LOUPT_F64) && !defined(LOUPT_NO_TC)
        const int SN = m.S * o.nb, C = o.C, H = o.H, Din = m.D.Din, Cm = o.Cm, Cv = o.Cv, H2 = o.H2;
        const int D2f = m.D.D2f, W = H + D2f, D2p = (D2f + 15) / 16 * 16, Wp_ = H + D2p;
        const int pR_eff = o.pblock ? o.pR : 0;
        bool tc_ok = m.o.rc2 >= o.rc - 1e-6 && m.D2.nb == o.nb && m.D.K3 == 0 && (o.nb == 8 || o.nb == 4) && C == 32 && o.K2 == 16 && H == 64 && Cm == 16 && H2 == 32 &&
                     (pR_eff == 0 || (pR_eff == 16 && o.L == 2)) &&
                     (tc_b2v_pick(o.L, m.S, Cv, o.nb, pR_eff, 3, 2, 1, 4) != nullptr ||
                      tc_b2v_pick(o.L, m.S, Cv, o.nb, pR_eff, 3, 2, 1, 2) != nullptr);
        if (tc_ok) {
            m.forward(); m.reverse_forces();
            std::vector<T> Fref, Eref, hp, hmu, histd, histd2;
            m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
            m.p.down(hp, m.ntot);
            m.mu.down(hmu, (size_t)Din);
            m.istd.down(histd, (size_t)Din);
            m.istd2.down(histd2, (size_t)D2f);
            const int SNP = (SN + 15) / 16 * 16;
            auto r16 = [](float x) { return __half2float(__float2half_rn(x)); };
            struct Packs2v {
                std::vector<uint4> v4;
                std::vector<uint2> v2;
                std::vector<float> alphaf;
                size_t C1[4], C1T[4], WpT[4], Wp[4], W1T, W1, WxT, Wx, WvT, Wv, W3T, W3;
                size_t WpiT[3], Wpi[3], WpoT[3], Wpo[3], WlinPT[3], WlinP[3];
            };
            auto build = [&](const std::vector<T>& hw) {
                Packs2v P{};
                auto add = [&](const float* B, int Kr, int Nr, int ldb, int KP, int NP_) {
                    const size_t o0 = P.v4.size();
                    tc::pack_b(B, Kr, Nr, ldb, KP, NP_, P.v4);
                    for (size_t k = o0; k < P.v4.size(); ++k) P.v2.push_back(make_uint2(P.v4[k].x, P.v4[k].y));
                    return o0;
                };
                std::vector<float> tmp;
                for (int l = 0; l <= o.L; ++l) {
                    const float* c1 = hw.data() + m.slots[m.iC1[l]].off;
                    P.C1[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) add(c1 + (size_t)zi * SN * C, SN, C, C, SNP, C);
                    P.C1T[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        tmp.assign((size_t)C * SN, 0.0f);
                        for (int sn = 0; sn < SN; ++sn)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * SN + sn] = c1[((size_t)zi * SN + sn) * C + c];
                        add(tmp.data(), C, SN, SN, C, SNP);
                    }
                }
                for (int l = 1; l <= o.L; ++l) {
                    const float* wp = hw.data() + m.slots[m.iWp[l]].off;
                    const int np2 = 32;
                    tmp.assign((size_t)C * np2, 0.0f);
                    for (int k = 0; k < np2; ++k)
                        for (int c = 0; c < C; ++c) tmp[(size_t)c * np2 + k] = wp[(size_t)k * C + c];
                    P.WpT[l] = add(tmp.data(), C, np2, np2, C, np2);
                    P.Wp[l] = add(wp, np2, C, C, np2, C);
                }
                {
                    const float* w1 = hw.data() + m.slots[m.iW1].off;
                    std::vector<float> w1f((size_t)H * Din);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) w1f[(size_t)h * Din + d] = w1[(size_t)h * Din + d] * histd[d];
                    tmp.assign((size_t)Din * H, 0.0f);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) tmp[(size_t)d * H + h] = w1f[(size_t)h * Din + d];
                    P.W1T = add(tmp.data(), Din, H, H, Din, H);
                    P.W1 = add(w1f.data(), H, Din, Din, H, Din);
                    const float* al = hw.data() + m.slots[m.ial].off;
                    P.alphaf.assign((size_t)m.S * H, 0.0f);
                    for (int z = 0; z < m.S; ++z)
                        for (int h = 0; h < H; ++h) {
                            double s = al[(size_t)z * H + h];
                            for (int d = 0; d < Din; ++d) s -= (double)w1f[(size_t)h * Din + d] * hmu[d];
                            P.alphaf[(size_t)z * H + h] = (float)s;
                        }
                }
                {
                    const float* wx = hw.data() + m.slots[m.iWx].off;
                    tmp.assign((size_t)H * Cm, 0.0f);
                    for (int c = 0; c < Cm; ++c)
                        for (int h = 0; h < H; ++h) tmp[(size_t)h * Cm + c] = wx[(size_t)c * H + h];
                    P.WxT = add(tmp.data(), H, Cm, Cm, H, Cm);
                    P.Wx = add(wx, Cm, H, H, Cm, H);
                }
                {
                    // Pack Wv = [Wvs; Wvr] of shape [2*Cv, C] (padded K=16 when 2*Cv=8) and WvT = [Wvs^T | Wvr^T] of shape [C, 2*Cv]
                    const float* wvs = hw.data() + m.slots[m.iWvs].off;
                    const float* wvr = hw.data() + m.slots[m.iWvr].off;
                    std::vector<float> wv((size_t)(2 * Cv) * C), wvt((size_t)C * (2 * Cv));
                    for (int k = 0; k < Cv; ++k)
                        for (int c = 0; c < C; ++c) {
                            wv[(size_t)k * C + c] = wvs[(size_t)k * C + c];
                            wv[(size_t)(Cv + k) * C + c] = wvr[(size_t)k * C + c];
                            wvt[(size_t)c * (2 * Cv) + k] = wvs[(size_t)k * C + c];
                            wvt[(size_t)c * (2 * Cv) + Cv + k] = wvr[(size_t)k * C + c];
                        }
                    P.WvT = add(wvt.data(), C, 2 * Cv, 2 * Cv, C, 2 * Cv);
                    P.Wv = add(wv.data(), 2 * Cv, C, C, 16, C);
                }
                {
                    const float* w3 = hw.data() + m.slots[m.iW3].off;
                    std::vector<float> w3f((size_t)H2 * W);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) w3f[(size_t)h * W + d] = w3[(size_t)h * W + d] * (d < H ? 1.0f : histd2[d - H]);
                    tmp.assign((size_t)W * H2, 0.0f);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) tmp[(size_t)d * H2 + h] = w3f[(size_t)h * W + d];
                    P.W3T = add(tmp.data(), W, H2, H2, Wp_, H2);
                    P.W3 = add(w3f.data(), H2, W, W, H2, Wp_);
                }
                if (pR_eff > 0) {
                    const int nout[3] = {3, 2, 3};
                    for (int l = 0; l < 3; ++l) {
                        const float* wpi = hw.data() + m.slots[m.iWpi[l]].off;  // [2*PR, C]
                        tmp.assign((size_t)C * (2 * pR_eff), 0.0f);
                        for (int k = 0; k < 2 * pR_eff; ++k)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * (2 * pR_eff) + k] = wpi[(size_t)k * C + c];
                        P.WpiT[l] = add(tmp.data(), C, 2 * pR_eff, 2 * pR_eff, C, 2 * pR_eff);
                        P.Wpi[l] = add(wpi, 2 * pR_eff, C, C, 2 * pR_eff, C);
                        const float* wpo = hw.data() + m.slots[m.iWpo[l]].off;  // [C, nout*PR]
                        const int np = nout[l] * pR_eff;
                        tmp.assign((size_t)np * C, 0.0f);
                        for (int c = 0; c < C; ++c)
                            for (int k = 0; k < np; ++k) tmp[(size_t)k * C + c] = wpo[(size_t)c * np + k];
                        P.WpoT[l] = add(tmp.data(), np, C, C, np, C);
                        P.Wpo[l] = add(wpo, C, np, np, C, np);
                        const float* wlin = hw.data() + m.slots[m.iWlin[l]].off;  // [C, C]
                        std::vector<float> lp((size_t)C * C), lpt((size_t)C * C);
                        for (int r = 0; r < C; ++r)
                            for (int c = 0; c < C; ++c) {
                                const float v = wlin[(size_t)r * C + c] + (r == c ? 1.0f : 0.0f);
                                lp[(size_t)r * C + c] = v;
                                lpt[(size_t)c * C + r] = v;
                            }
                        P.WlinPT[l] = add(lpt.data(), C, C, C, C, C);
                        P.WlinP[l] = add(lp.data(), C, C, C, C, C);
                    }
                }
                return P;
            };
            std::vector<T> hpr = hp;
            for (int l = 0; l <= o.L; ++l) {
                const auto& s = m.slots[m.iC1[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            for (int l = 1; l <= o.L; ++l) {
                const auto& s = m.slots[m.iWp[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW1];
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < Din; ++d) {
                        T& x = hpr[s.off + (size_t)h * Din + d];
                        x = r16(x * histd[d]) / histd[d];
                    }
            }
            for (int idx : {m.iWx, m.iWvs, m.iWvr}) {
                const auto& s = m.slots[idx];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            if (pR_eff > 0) {
                for (int l = 0; l < 3; ++l) {
                    for (int idx : {m.iWpi[l], m.iWpo[l]}) {
                        const auto& s = m.slots[idx];
                        for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
                    }
                    const auto& sl = m.slots[m.iWlin[l]];
                    for (int r = 0; r < C; ++r)
                        for (int c = 0; c < C; ++c) {
                            const float id = r == c ? 1.0f : 0.0f;
                            T& x = hpr[sl.off + (size_t)r * C + c];
                            x = r16(x + id) - id;
                        }
                }
            }
            {
                const auto& s = m.slots[m.iW3];
                for (int h = 0; h < H2; ++h)
                    for (int d = 0; d < W; ++d) {
                        T& x = hpr[s.off + (size_t)h * W + d];
                        const float sc = d < H ? 1.0f : histd2[d - H];
                        x = r16(x * sc) / sc;
                    }
            }
            CK(cudaMemcpy(m.p.p, hpr.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            m.forward(); m.reverse_forces();
            std::vector<T> FrefR, ErefR;
            m.F.down(FrefR, 3 * (size_t)N); m.Eg.down(ErefR, 1);
            CK(cudaMemcpy(m.p.p, hp.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));

            const Packs2v PT = build(hp), PR = build(hpr);
            Buf<uint4> d4t, d4r;
            Buf<uint2> d2t, d2r;
            Buf<float> dat, dar;
            d4t.up(PT.v4); d2t.up(PT.v2); dat.up(PT.alphaf);
            d4r.up(PR.v4); d2r.up(PR.v2); dar.up(PR.alphaf);
            auto weights = [&](bool rounded, int pd) {
                const Packs2v& P = rounded ? PR : PT;
                const void* base = pd >= 3 ? (const void*)(rounded ? d4r.p : d4t.p) : (const void*)(rounded ? d2r.p : d2t.p);
                const size_t es = pd >= 3 ? sizeof(uint4) : sizeof(uint2);
                auto at = [&](size_t off) { return (const void*)((const char*)base + off * es); };
                tc::TcW2v tw{};
                for (int l = 0; l <= o.L; ++l) { tw.l1.C1[l] = at(P.C1[l]); tw.l1.C1T[l] = at(P.C1T[l]); }
                for (int l = 1; l <= o.L; ++l) { tw.l1.WpT[l] = at(P.WpT[l]); tw.l1.Wp[l] = at(P.Wp[l]); }
                tw.l1.W1T = at(P.W1T); tw.l1.W1 = at(P.W1);
                tw.l1.alpha = rounded ? dar.p : dat.p; tw.l1.u = m.par(m.iu);
                tw.l1.scale = m.scale; tw.l1.c0 = m.c0(); tw.l1.K = m.Ksn(); tw.l1.rc = (float)o.rc; tw.l1.warp = (float)o.warp; tw.l1.softnorm = o.softnorm;
                tw.rc2 = (float)m.o.rc2;  // B2-V v3's k2 / k2b take 1 / rc2: unset (0) made every layer-2 phi 0 and dphi NaN (fz32)
                tw.WxT = at(P.WxT); tw.Wx = at(P.Wx); tw.WvT = at(P.WvT); tw.Wv = at(P.Wv);
                tw.W3T = at(P.W3T); tw.W3 = at(P.W3);
                tw.bx = m.par(m.ibx); tw.W2 = m.par(m.iW2);
                tw.Wvd = m.par(m.iWvd); tw.Wvt = m.par(m.iWvt); tw.Wvl = m.par(m.iWvl); tw.Wvg = m.par(m.iWvg);
                tw.alpha2 = m.par(m.ial2); tw.u2 = m.par(m.iu2);
                if (pR_eff > 0) {
                    for (int l = 0; l < 3; ++l) {
                        tw.WpiT[l] = at(P.WpiT[l]); tw.Wpi[l] = at(P.Wpi[l]);
                        tw.WpoT[l] = at(P.WpoT[l]); tw.Wpo[l] = at(P.Wpo[l]);
                        tw.WlinPT[l] = at(P.WlinPT[l]); tw.WlinP[l] = at(P.WlinP[l]);
                    }
                }
                return tw;
            };
            Buf<float4> dvec4;
            dvec4.alloc((size_t)m.E);
            tc::k_pack_edges<<<nblk(m.E), 256, 0, m.st>>>(m.E, m.bsnd.p, m.bz.p, m.bvec.p, dvec4.p);
            std::vector<int> hz, tat, tzv;
            m.bz.down(hz, (size_t)N);
            for (int z = 0; z < m.S; ++z) {
                int k = 0;
                for (int i = 0; i < N; ++i)
                    if (hz[i] == z) {
                        if (k % 16 == 0) tzv.push_back(z);
                        tat.push_back(i);
                        ++k;
                    }
                while (k % 16) { tat.push_back(-1); ++k; }
            }
            const int ntile = (int)tzv.size();
            Buf<int> dta, dtz;
            dta.up(tat); dtz.up(tzv);
            const size_t gh_n = (size_t)ntile * m.D.nlm * 16 * SNP;
            const int DT = Din / 8;
            Buf<__half> bGh, bGl, bSend, bRecvB;
            Buf<float> bFeat, bF0, bSilud, bHb, bXmb, bVr, bVsb, bVrb, bPu, bPb, bAp;
            Buf<uint32_t> bHhh, bHhl;
            const int sstr = Cv == 4 ? tc::b2v_send_stride<4>() : tc::b2v_send_stride<8>();
            const int rstr = Cv == 4 ? tc::b2v_recv_stride<4>() : tc::b2v_recv_stride<8>();
            bGh.alloc(gh_n); bGl.alloc(gh_n);
            bFeat.alloc((size_t)ntile * DT * 4 * 32); bF0.alloc((size_t)ntile * 4 * 32);
            bSilud.alloc((size_t)ntile * 8 * 4 * 32); bHb.alloc((size_t)ntile * 8 * 4 * 32);
            bHhh.alloc((size_t)ntile * 4 * 4 * 32); bHhl.alloc((size_t)ntile * 4 * 4 * 32);
            bSend.alloc((size_t)N * sstr); bRecvB.alloc((size_t)N * rstr);
            bXmb.alloc((size_t)N * Cm);
            bVr.alloc((size_t)N * 3 * Cv); bVsb.alloc((size_t)N * 3 * Cv); bVrb.alloc((size_t)N * 3 * Cv);
            if (pR_eff > 0) {
                bPu.alloc((size_t)ntile * 9 * 16 * 2 * pR_eff);
                bPb.alloc((size_t)ntile * 24 * 16 * pR_eff);
                bAp.alloc((size_t)ntile * 9 * 16 * 32);
            }
            tc::TcB2vBufs bufs{bGh.p, bGl.p, bFeat.p, bF0.p, bSilud.p, bHhh.p, bHhl.p, bHb.p,
                               bSend.p, bRecvB.p, bXmb.p, bVr.p, bVsb.p, bVrb.p, bPu.p, bPb.p, bAp.p};

            auto assemble = [&]() {
                if (m.Ez) k_zsw_force<T><<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bdsw.p, m.Eml.p, m.g_e.p);
                k_force_assemble<T><<<nblk(N), 256, 0, m.st>>>(N, m.brow.p, m.brev.p, m.bvec.p, m.g_e.p, m.bFz.p, m.F.p, m.vir_a.p);
            };
            auto assemble_in = [&]() {
                if (m.Ez) tc::k_zsw_atomic<<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bsnd.p, m.bdsw.p, m.Eml.p, m.F.p);
            };
            auto reduce = [&]() {
                k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                       m.Vg.p, m.enode.p);
            };
            cudaEvent_t eb[3];
            CK(cudaEventCreate(&eb[0])); CK(cudaEventCreate(&eb[1])); CK(cudaEventCreate(&eb[2]));
            struct Var { int pe, pd; bool rounded; int asmb, nw; };
            int optin_2v = 0, dev_2v = 0;
            CK(cudaGetDevice(&dev_2v));
            CK(cudaDeviceGetAttribute(&optin_2v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_2v));
            for (const Var v : {Var{3, 2, true, 0, 4}, Var{3, 3, false, 1, 4}, Var{3, 2, true, 1, 4}, Var{3, 2, true, 1, 2},
                                Var{3, 1, true, 1, 4}, Var{3, 1, true, 1, 2}}) {
                TcB2vFn fn = tc_b2v_pick(o.L, m.S, Cv, o.nb, pR_eff, v.pe, v.pd, v.asmb, v.nw);
                if (!fn) continue;
                const size_t smem_used = fn(N, 0, nullptr, nullptr, tc::TcW2v{}, nullptr, nullptr, nullptr, nullptr, bufs, nullptr, nullptr, m.st, nullptr, nullptr, nullptr);
                if (smem_used + 1024 > (size_t)optin_2v) continue;
                const tc::TcW2v tw = weights(v.rounded, v.pd);
                auto tl = [&](bool rec) {
                    if (v.asmb) CK(cudaMemcpyAsync(m.F.p, m.bFz.p, 3 * (size_t)N * sizeof(T), cudaMemcpyDeviceToDevice, m.st));
                    fn(N, ntile, dta.p, dtz.p, tw, m.brow.p, dvec4.p, m.bsw.p, m.Eml.p, bufs, m.g_e.p, m.F.p, m.st,
                       rec ? eb[0] : nullptr, rec ? eb[1] : nullptr, rec ? eb[2] : nullptr);
                };
                auto asmf = [&]() { if (v.asmb) assemble_in(); else assemble(); };
                const std::vector<T>& Fr = v.rounded ? FrefR : Fref;
                const std::vector<T>& Er = v.rounded ? ErefR : Eref;
                m.g_e.zero(3 * (size_t)m.E, m.st);
                m.Eml.zero((size_t)N, m.st);
                tl(false); asmf(); reduce();
                CK(cudaStreamSynchronize(m.st));
                CK(cudaGetLastError());
                std::vector<T> Ft, Et;
                m.F.down(Ft, 3 * (size_t)N); m.Eg.down(Et, 1);
                if (!std::isfinite((double)Et[0]) || !std::isfinite((double)Ft[0])) {
                    std::vector<T> hEml;
                    m.Eml.down(hEml, (size_t)N);
                    int n_nan_e = 0, first_e = -1, n_nan_f = 0, first_f = -1;
                    for (int i = 0; i < N; ++i) if (!std::isfinite((double)hEml[i])) { if (first_e < 0) first_e = i; ++n_nan_e; }
                    for (int i = 0; i < 3 * N; ++i) if (!std::isfinite((double)Ft[i])) { if (first_f < 0) first_f = i; ++n_nan_f; }
                    std::printf("  [DEBUG NaN] Et=%.6g Er=%.6g n_nan_e=%d(first=%d,Eml0=%.4g) n_nan_f=%d(first=%d) Ft0=(%.4g,%.4g,%.4g)\n",
                                (double)Et[0], (double)Er[0], n_nan_e, first_e, (double)hEml[0], n_nan_f, first_f,
                                (double)Ft[0], (double)Ft[1], (double)Ft[2]);
                }
                double fe = 0, fs = 0, fr = 0, fsg = 0;
                for (size_t k = 0; k < Ft.size(); ++k) {
                    const double d = (double)Ft[k] - (double)Fr[k];
                    fe = std::max(fe, std::fabs(d));
                    fs += d * d;
                    fr += (double)Fr[k] * (double)Fr[k];
                    fsg += d * (Fr[k] >= 0 ? 1.0 : -1.0);
                }
                const double ee = std::fabs((double)Et[0] - (double)Er[0]) / N;
                for (int k = 0; k < 5; ++k) { tl(false); asmf(); reduce(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> fk2, fa2, fr2, k1t, k2t, k2bt, k3t;
                const auto t1 = Clock::now();
                while (o.bench_steps > 0 && ((int)fk2.size() < o.bench_steps || secs(t1) < 2.5)) {
                    CK(cudaEventRecord(ev[0], m.st));
                    tl(true);
                    CK(cudaEventRecord(ev[1], m.st));
                    asmf();
                    CK(cudaEventRecord(ev[2], m.st));
                    reduce();
                    CK(cudaEventRecord(ev[3], m.st));
                    CK(cudaEventSynchronize(ev[3]));
                    float a, b_, c, d1, d2, d2b, d3;
                    CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b_, ev[1], ev[2]));
                    CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
                    CK(cudaEventElapsedTime(&d1, ev[0], eb[0])); CK(cudaEventElapsedTime(&d2, eb[0], eb[1]));
                    CK(cudaEventElapsedTime(&d2b, eb[1], eb[2])); CK(cudaEventElapsedTime(&d3, eb[2], ev[1]));
                    fk2.push_back(a); fa2.push_back(b_); fr2.push_back(c);
                    k1t.push_back(d1); k2t.push_back(d2); k2bt.push_back(d2b); k3t.push_back(d3);
                }
                const double frel = std::sqrt(fs / std::max(fr, 1e-300)), fmean = fsg / std::max<size_t>(Ft.size(), 1);
                std::printf("tc2v pe%d pd%d%s%s nw%d: kernel %.3f ns/atom-step (k1 %.3f k2 %.3f k2b %.3f k3 %.3f), assemble %.3f; forces max |diff| %.3e, rms "
                            "diff / rms F %.3e, mean signed diff %.2e; energy |diff| / atom %.3e; %d tiles, smem %zu B; %zu steps\n",
                            v.pe, v.pd, v.rounded ? " (FP16 weights)" : "", v.asmb ? " [forces in kernel]" : "", v.nw, med(fk2) * ns,
                            med(k1t) * ns, med(k2t) * ns, med(k2bt) * ns, med(k3t) * ns, med(fa2) * ns, fe, frel, fmean, ee, ntile, smem_used, fk2.size());
                std::printf("RESULT_TC2V {\"name\": \"%s\", \"pe\": %d, \"pd\": %d, \"rounded\": %d, \"asm\": %d, \"nw\": %d, \"kernel_ns\": "
                            "%.4f, \"k1_ns\": %.4f, \"k2_ns\": %.4f, \"k2b_ns\": %.4f, \"k3_ns\": %.4f, \"assemble_ns\": %.4f, \"ferr\": %.3e, \"frel\": %.3e, \"eerr\": %.3e}\n",
                            o.name.c_str(), v.pe, v.pd, v.rounded ? 1 : 0, v.asmb, v.nw, med(fk2) * ns, med(k1t) * ns, med(k2t) * ns, med(k2bt) * ns,
                            med(k3t) * ns, med(fa2) * ns, fe, frel, ee);
            }
            CK(cudaEventDestroy(eb[0])); CK(cudaEventDestroy(eb[1])); CK(cudaEventDestroy(eb[2]));
        }
#endif
    } else if (o.var == 4) {
#if !defined(LOUPT_F64) && !defined(LOUPT_NO_TC)
        const int SN = m.S * o.nb, C = o.C, H = o.H, Din = m.D.Din, Cs = o.Cm, Cv = o.Cv, H2 = o.H2;
        const int D2f = m.D.D2f, W = H + D2f, D2p = (D2f + 15) / 16 * 16, Wp_ = H + D2p;
        bool tc_ok = m.D.K3 == 0 && !o.pblock && (o.nb == 8 || o.nb == 4) && C == 32 && o.K2 == 16 && H == 64 && Cs == Cv && H2 == 32 &&
                     tc_b2vt_pick(o.L, m.S, Cv, o.nb, o.nb2, 3, 2, 1, 2) != nullptr;
        if (tc_ok) {
            m.forward(); m.reverse_forces();
            std::vector<T> Fref, Eref, hp, hmu, histd, histd2;
            m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
            m.p.down(hp, m.ntot);
            m.mu.down(hmu, (size_t)Din);
            m.istd.down(histd, (size_t)Din);
            m.istd2.down(histd2, (size_t)D2f);
            const int SNP = (SN + 15) / 16 * 16;
            auto r16 = [](float x) { return __half2float(__float2half_rn(x)); };
            struct Packs2vt {
                std::vector<uint4> v4;
                std::vector<uint2> v2;
                std::vector<float> alphaf;
                size_t C1[4], C1T[4], WpT[4], Wp[4], W1T, W1, WxT, Wx, WvT, Wv, Wv1T, Wv1, WvcT, Wvc, WvqT, Wvq, W3T, W3;
            };
            auto build = [&](const std::vector<T>& hw) {
                Packs2vt P{};
                auto add = [&](const float* B, int Kr, int Nr, int ldb, int KP, int NP_) {
                    const size_t o0 = P.v4.size();
                    tc::pack_b(B, Kr, Nr, ldb, KP, NP_, P.v4);
                    for (size_t k = o0; k < P.v4.size(); ++k) P.v2.push_back(make_uint2(P.v4[k].x, P.v4[k].y));
                    return o0;
                };
                std::vector<float> tmp;
                for (int l = 0; l <= o.L; ++l) {
                    const float* c1 = hw.data() + m.slots[m.iC1[l]].off;
                    P.C1[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) add(c1 + (size_t)zi * SN * C, SN, C, C, SNP, C);
                    P.C1T[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        tmp.assign((size_t)C * SN, 0.0f);
                        for (int sn = 0; sn < SN; ++sn)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * SN + sn] = c1[((size_t)zi * SN + sn) * C + c];
                        add(tmp.data(), C, SN, SN, C, SNP);
                    }
                }
                for (int l = 1; l <= o.L; ++l) {
                    const float* wp = hw.data() + m.slots[m.iWp[l]].off;
                    const int np2 = 32;
                    tmp.assign((size_t)C * np2, 0.0f);
                    for (int k = 0; k < np2; ++k)
                        for (int c = 0; c < C; ++c) tmp[(size_t)c * np2 + k] = wp[(size_t)k * C + c];
                    P.WpT[l] = add(tmp.data(), C, np2, np2, C, np2);
                    P.Wp[l] = add(wp, np2, C, C, np2, C);
                }
                {
                    const float* w1 = hw.data() + m.slots[m.iW1].off;
                    std::vector<float> w1f((size_t)H * Din);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) w1f[(size_t)h * Din + d] = w1[(size_t)h * Din + d] * histd[d];
                    tmp.assign((size_t)Din * H, 0.0f);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) tmp[(size_t)d * H + h] = w1f[(size_t)h * Din + d];
                    P.W1T = add(tmp.data(), Din, H, H, Din, H);
                    P.W1 = add(w1f.data(), H, Din, Din, H, Din);
                    const float* al = hw.data() + m.slots[m.ial].off;
                    P.alphaf.assign((size_t)m.S * H, 0.0f);
                    for (int z = 0; z < m.S; ++z)
                        for (int h = 0; h < H; ++h) {
                            double s = al[(size_t)z * H + h];
                            for (int d = 0; d < Din; ++d) s -= (double)w1f[(size_t)h * Din + d] * hmu[d];
                            P.alphaf[(size_t)z * H + h] = (float)s;
                        }
                }
                {
                    const float* wx = hw.data() + m.slots[m.iWx].off;  // [Cs, H]
                    tmp.assign((size_t)H * Cs, 0.0f);
                    for (int c = 0; c < Cs; ++c)
                        for (int h = 0; h < H; ++h) tmp[(size_t)h * Cs + c] = wx[(size_t)c * H + h];
                    P.WxT = add(tmp.data(), H, Cs, Cs, H, 8);
                    P.Wx = add(wx, Cs, H, H, 16, H);
                }
                {
                    const float* wvs = hw.data() + m.slots[m.iWvs].off;
                    const float* wvr = hw.data() + m.slots[m.iWvr].off;
                    std::vector<float> wv((size_t)(2 * Cv) * C), wvt((size_t)C * (2 * Cv));
                    for (int k = 0; k < Cv; ++k)
                        for (int c = 0; c < C; ++c) {
                            wv[(size_t)k * C + c] = wvs[(size_t)k * C + c];
                            wv[(size_t)(Cv + k) * C + c] = wvr[(size_t)k * C + c];
                            wvt[(size_t)c * (2 * Cv) + k] = wvs[(size_t)k * C + c];
                            wvt[(size_t)c * (2 * Cv) + Cv + k] = wvr[(size_t)k * C + c];
                        }
                    P.WvT = add(wvt.data(), C, 2 * Cv, 2 * Cv, C, 2 * Cv);
                    P.Wv = add(wv.data(), 2 * Cv, C, C, 16, C);
                }
                {
                    const int Ns = o.nb2 * (Cs + Cv), Nc = o.nb2 * Cv, NcP = std::max(16, Nc);
                    auto pack_w = [&](int idx, int K, int KP, size_t& oT, size_t& oN) {
                        const float* w = hw.data() + m.slots[idx].off;  // [2*Cv, K]
                        tmp.assign((size_t)K * (2 * Cv), 0.0f);
                        for (int r = 0; r < 2 * Cv; ++r)
                            for (int c = 0; c < K; ++c) tmp[(size_t)c * (2 * Cv) + r] = w[(size_t)r * K + c];
                        oT = add(tmp.data(), K, 2 * Cv, 2 * Cv, KP, 2 * Cv);
                        oN = add(w, 2 * Cv, K, K, 16, K);
                    };
                    pack_w(m.iWv1, Ns, Ns, P.Wv1T, P.Wv1);
                    pack_w(m.iWvc, Nc, NcP, P.WvcT, P.Wvc);
                    pack_w(m.iWvq, Nc, NcP, P.WvqT, P.Wvq);
                }
                {
                    const float* w3 = hw.data() + m.slots[m.iW3].off;
                    std::vector<float> w3f((size_t)H2 * W);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) w3f[(size_t)h * W + d] = w3[(size_t)h * W + d] * (d < H ? 1.0f : histd2[d - H]);
                    tmp.assign((size_t)W * H2, 0.0f);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) tmp[(size_t)d * H2 + h] = w3f[(size_t)h * W + d];
                    P.W3T = add(tmp.data(), W, H2, H2, Wp_, H2);
                    P.W3 = add(w3f.data(), H2, W, W, H2, Wp_);
                }
                return P;
            };
            std::vector<T> hpr = hp;
            for (int l = 0; l <= o.L; ++l) {
                const auto& s = m.slots[m.iC1[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            for (int l = 1; l <= o.L; ++l) {
                const auto& s = m.slots[m.iWp[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW1];
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < Din; ++d) {
                        T& x = hpr[s.off + (size_t)h * Din + d];
                        x = r16(x * histd[d]) / histd[d];
                    }
            }
            for (int idx : {m.iWx, m.iWvs, m.iWvr, m.iWv1, m.iWvc, m.iWvq}) {
                const auto& s = m.slots[idx];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW3];
                for (int h = 0; h < H2; ++h)
                    for (int d = 0; d < W; ++d) {
                        T& x = hpr[s.off + (size_t)h * W + d];
                        const float sc = d < H ? 1.0f : histd2[d - H];
                        x = r16(x * sc) / sc;
                    }
            }
            CK(cudaMemcpy(m.p.p, hpr.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            m.forward(); m.reverse_forces();
            std::vector<T> FrefR, ErefR;
            m.F.down(FrefR, 3 * (size_t)N); m.Eg.down(ErefR, 1);
            CK(cudaMemcpy(m.p.p, hp.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));

            const Packs2vt PT = build(hp), PR = build(hpr);
            Buf<uint4> d4t, d4r;
            Buf<uint2> d2t, d2r;
            Buf<float> dat, dar;
            d4t.up(PT.v4); d2t.up(PT.v2); dat.up(PT.alphaf);
            d4r.up(PR.v4); d2r.up(PR.v2); dar.up(PR.alphaf);
            auto weights = [&](bool rounded, int pd) {
                const Packs2vt& P = rounded ? PR : PT;
                const void* base = pd >= 3 ? (const void*)(rounded ? d4r.p : d4t.p) : (const void*)(rounded ? d2r.p : d2t.p);
                const size_t es = pd >= 3 ? sizeof(uint4) : sizeof(uint2);
                auto at = [&](size_t off) { return (const void*)((const char*)base + off * es); };
                tc::TcW2vt tw{};
                for (int l = 0; l <= o.L; ++l) { tw.l1.C1[l] = at(P.C1[l]); tw.l1.C1T[l] = at(P.C1T[l]); }
                for (int l = 1; l <= o.L; ++l) { tw.l1.WpT[l] = at(P.WpT[l]); tw.l1.Wp[l] = at(P.Wp[l]); }
                tw.l1.W1T = at(P.W1T); tw.l1.W1 = at(P.W1);
                tw.l1.alpha = rounded ? dar.p : dat.p; tw.l1.u = m.par(m.iu);
                tw.l1.scale = m.scale; tw.l1.c0 = m.c0(); tw.l1.K = m.Ksn();
                tw.l1.rc = (float)m.o.rc1; tw.l1.warp = (float)o.warp; tw.l1.softnorm = o.softnorm;
                tw.rc2 = (float)o.rc;
                tw.WxT = at(P.WxT); tw.Wx = at(P.Wx); tw.WvT = at(P.WvT); tw.Wv = at(P.Wv);
                tw.Wv1T = at(P.Wv1T); tw.Wv1 = at(P.Wv1); tw.WvcT = at(P.WvcT); tw.Wvc = at(P.Wvc);
                tw.WvqT = at(P.WvqT); tw.Wvq = at(P.Wvq);
                tw.W3T = at(P.W3T); tw.W3 = at(P.W3);
                tw.bx = m.par(m.ibx); tw.alpha2 = m.par(m.ial2); tw.u2 = m.par(m.iu2);
                return tw;
            };
            Buf<float4> dvec4;
            dvec4.alloc((size_t)m.E);
            tc::k_pack_edges<<<nblk(m.E), 256, 0, m.st>>>(m.E, m.bsnd.p, m.bz.p, m.bvec.p, dvec4.p);
            std::vector<int> hz, tat, tzv;
            m.bz.down(hz, (size_t)N);
            for (int z = 0; z < m.S; ++z) {
                int k = 0;
                for (int i = 0; i < N; ++i)
                    if (hz[i] == z) {
                        if (k % 16 == 0) tzv.push_back(z);
                        tat.push_back(i);
                        ++k;
                    }
                while (k % 16) { tat.push_back(-1); ++k; }
            }
            const int ntile = (int)tzv.size();
            Buf<int> dta, dtz;
            dta.up(tat); dtz.up(tzv);
            const size_t gh_n = (size_t)ntile * m.D.nlm * 16 * SNP;
            const int DT = Din / 8;
            Buf<__half> bGh, bGl, bMvt;
            Buf<float> bFeat, bF0, bSilud, bHb, bSend, bMb, bVr, bVrb;
            Buf<uint32_t> bHhh, bHhl;
            bGh.alloc(gh_n); bGl.alloc(gh_n);
            bFeat.alloc((size_t)ntile * DT * 4 * 32); bF0.alloc((size_t)ntile * 4 * 32);
            bSilud.alloc((size_t)ntile * 8 * 4 * 32); bHb.alloc((size_t)ntile * 8 * 4 * 32);
            bHhh.alloc((size_t)ntile * 4 * 4 * 32); bHhl.alloc((size_t)ntile * 4 * 4 * 32);
            bSend.alloc((size_t)N * 4 * Cv); bMb.alloc((size_t)N * 4 * Cv);
            bMvt.alloc((size_t)N * 4 * o.nb2 * 4 * Cv);
            bVr.alloc((size_t)N * 3 * Cv); bVrb.alloc((size_t)N * 3 * Cv);
            tc::TcB2vtBufs bufs{bGh.p, bGl.p, bFeat.p, bF0.p, bSilud.p, bHhh.p, bHhl.p, bHb.p, bSend.p, bMb.p, bMvt.p, bVr.p, bVrb.p};

            auto assemble = [&]() {
                if (m.Ez) k_zsw_force<T><<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bdsw.p, m.Eml.p, m.g_e.p);
                k_force_assemble<T><<<nblk(N), 256, 0, m.st>>>(N, m.brow.p, m.brev.p, m.bvec.p, m.g_e.p, m.bFz.p, m.F.p, m.vir_a.p);
            };
            auto assemble_in = [&]() {
                if (m.Ez) tc::k_zsw_atomic<<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bsnd.p, m.bdsw.p, m.Eml.p, m.F.p);
            };
            auto reduce = [&]() {
                k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                       m.Vg.p, m.enode.p);
            };
            cudaEvent_t eb[3];
            CK(cudaEventCreate(&eb[0])); CK(cudaEventCreate(&eb[1])); CK(cudaEventCreate(&eb[2]));
            struct Var { int pe, pd; bool rounded; int asmb, nw; };
            int optin_vt = 0, dev_vt = 0;
            CK(cudaGetDevice(&dev_vt));
            CK(cudaDeviceGetAttribute(&optin_vt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_vt));
            for (const Var v : {Var{3, 2, true, 0, 4}, Var{3, 2, true, 1, 4}, Var{3, 2, true, 1, 2}}) {
                TcB2vtFn fn = tc_b2vt_pick(o.L, m.S, Cv, o.nb, o.nb2, v.pe, v.pd, v.asmb, v.nw);
                if (!fn) continue;
                const size_t smem_used = fn(N, 0, nullptr, nullptr, tc::TcW2vt{}, nullptr, nullptr, nullptr, nullptr, bufs, nullptr, nullptr, m.st, nullptr, nullptr, nullptr);
                if (smem_used + 1024 > (size_t)optin_vt) continue;
                const tc::TcW2vt tw = weights(v.rounded, v.pd);
                auto tl = [&](bool rec) {
                    if (v.asmb) CK(cudaMemcpyAsync(m.F.p, m.bFz.p, 3 * (size_t)N * sizeof(T), cudaMemcpyDeviceToDevice, m.st));
                    fn(N, ntile, dta.p, dtz.p, tw, m.brow.p, dvec4.p, m.bsw.p, m.Eml.p, bufs, m.g_e.p, m.F.p, m.st,
                       rec ? eb[0] : nullptr, rec ? eb[1] : nullptr, rec ? eb[2] : nullptr);
                };
                auto asmf = [&]() { if (v.asmb) assemble_in(); else assemble(); };
                const std::vector<T>& Fr = v.rounded ? FrefR : Fref;
                const std::vector<T>& Er = v.rounded ? ErefR : Eref;
                m.g_e.zero(3 * (size_t)m.E, m.st);
                m.Eml.zero((size_t)N, m.st);
                tl(false); asmf(); reduce();
                CK(cudaStreamSynchronize(m.st));
                CK(cudaGetLastError());
                std::vector<T> Ft, Et;
                m.F.down(Ft, 3 * (size_t)N); m.Eg.down(Et, 1);
                if (!std::isfinite((double)Et[0]) || !std::isfinite((double)Ft[0])) {
                    std::vector<T> hEml;
                    m.Eml.down(hEml, (size_t)N);
                    int n_nan_e = 0, first_e = -1, n_nan_f = 0, first_f = -1;
                    for (int i = 0; i < N; ++i) if (!std::isfinite((double)hEml[i])) { if (first_e < 0) first_e = i; ++n_nan_e; }
                    for (int i = 0; i < 3 * N; ++i) if (!std::isfinite((double)Ft[i])) { if (first_f < 0) first_f = i; ++n_nan_f; }
                    std::printf("  [DEBUG NaN] Et=%.6g Er=%.6g n_nan_e=%d(first=%d,Eml0=%.4g) n_nan_f=%d(first=%d) Ft0=(%.4g,%.4g,%.4g)\n",
                                (double)Et[0], (double)Er[0], n_nan_e, first_e, (double)hEml[0], n_nan_f, first_f,
                                (double)Ft[0], (double)Ft[1], (double)Ft[2]);
                }
                double fe = 0, fs = 0, fr = 0, fsg = 0;
                for (size_t k = 0; k < Ft.size(); ++k) {
                    const double d = (double)Ft[k] - (double)Fr[k];
                    fe = std::max(fe, std::fabs(d));
                    fs += d * d;
                    fr += (double)Fr[k] * (double)Fr[k];
                    fsg += d * (Fr[k] >= 0 ? 1.0 : -1.0);
                }
                const double ee = std::fabs((double)Et[0] - (double)Er[0]) / N;
                for (int k = 0; k < 5; ++k) { tl(false); asmf(); reduce(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> fk2, fa2, fr2, k1t, k2t, k2bt, k3t;
                const auto t1 = Clock::now();
                while (o.bench_steps > 0 && ((int)fk2.size() < o.bench_steps || secs(t1) < 2.5)) {
                    CK(cudaEventRecord(ev[0], m.st));
                    tl(true);
                    CK(cudaEventRecord(ev[1], m.st));
                    asmf();
                    CK(cudaEventRecord(ev[2], m.st));
                    reduce();
                    CK(cudaEventRecord(ev[3], m.st));
                    CK(cudaEventSynchronize(ev[3]));
                    float a, b_, c, d1, d2, d2b, d3;
                    CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b_, ev[1], ev[2]));
                    CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
                    CK(cudaEventElapsedTime(&d1, ev[0], eb[0])); CK(cudaEventElapsedTime(&d2, eb[0], eb[1]));
                    CK(cudaEventElapsedTime(&d2b, eb[1], eb[2])); CK(cudaEventElapsedTime(&d3, eb[2], ev[1]));
                    fk2.push_back(a); fa2.push_back(b_); fr2.push_back(c);
                    k1t.push_back(d1); k2t.push_back(d2); k2bt.push_back(d2b); k3t.push_back(d3);
                }
                const double frel = std::sqrt(fs / std::max(fr, 1e-300)), fmean = fsg / std::max<size_t>(Ft.size(), 1);
                std::printf("tc2vt pe%d pd%d%s%s nw%d: kernel %.3f ns/atom-step (k1 %.3f k2 %.3f k2b %.3f k3 %.3f), assemble %.3f; forces max |diff| %.3e, rms "
                            "diff / rms F %.3e, mean signed diff %.2e; energy |diff| / atom %.3e; %d tiles, smem %zu B; %zu steps\n",
                            v.pe, v.pd, v.rounded ? " (FP16 weights)" : "", v.asmb ? " [forces in kernel]" : "", v.nw, med(fk2) * ns,
                            med(k1t) * ns, med(k2t) * ns, med(k2bt) * ns, med(k3t) * ns, med(fa2) * ns, fe, frel, fmean, ee, ntile, smem_used, fk2.size());
                std::printf("RESULT_TC2VT {\"name\": \"%s\", \"pe\": %d, \"pd\": %d, \"rounded\": %d, \"asm\": %d, \"nw\": %d, \"kernel_ns\": "
                            "%.4f, \"k1_ns\": %.4f, \"k2_ns\": %.4f, \"k2b_ns\": %.4f, \"k3_ns\": %.4f, \"assemble_ns\": %.4f, \"ferr\": %.3e, \"frel\": %.3e, \"eerr\": %.3e}\n",
                            o.name.c_str(), v.pe, v.pd, v.rounded ? 1 : 0, v.asmb, v.nw, med(fk2) * ns, med(k1t) * ns, med(k2t) * ns, med(k2bt) * ns, med(k3t) * ns,
                            med(fa2) * ns, fe, frel, ee);
            }
            CK(cudaEventDestroy(eb[0])); CK(cudaEventDestroy(eb[1])); CK(cudaEventDestroy(eb[2]));
        } else if (m.D.K3 == 0 && (o.nb == 8 || o.nb == 4) && C == 16 && o.K2 == 8 && H == 32 && Cs == Cv && H2 == 32 &&
                   (!o.pblock || (o.pblock == 1 && o.pR == 8)) &&
                   tc_b2vt16_pick(o.L, m.S, Cv, o.nb, o.nb2, o.pblock ? o.pR : 0, 3, 2, 1, 2) != nullptr) {
            const int pR_eff = o.pblock ? o.pR : 0;
            m.forward(); m.reverse_forces();
            std::vector<T> Fref, Eref, hp, hmu, histd, histd2;
            m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
            m.p.down(hp, m.ntot);
            m.mu.down(hmu, (size_t)Din);
            m.istd.down(histd, (size_t)Din);
            m.istd2.down(histd2, (size_t)D2f);
            const int SNP = (SN + 15) / 16 * 16;
            auto r16 = [](float x) { return __half2float(__float2half_rn(x)); };
            struct Packs2vt16 {
                std::vector<uint4> v4;
                std::vector<uint2> v2;
                std::vector<float> alphaf;
                size_t C1[4], C1T[4], WpT[4], Wp[4], W1T, W1, WxT, Wx, WvT, Wv, Wv1T, Wv1, WvcT, Wvc, WvqT, Wvq, W3T, W3;
                size_t WpiT[3], Wpi[3], WpoT[3], Wpo[3], WlinPT[3], WlinP[3];
            };
            auto build = [&](const std::vector<T>& hw) {
                Packs2vt16 P{};
                auto add = [&](const float* B, int Kr, int Nr, int ldb, int KP, int NP_) {
                    const size_t o0 = P.v4.size();
                    tc::pack_b(B, Kr, Nr, ldb, KP, NP_, P.v4);
                    for (size_t k = o0; k < P.v4.size(); ++k) P.v2.push_back(make_uint2(P.v4[k].x, P.v4[k].y));
                    return o0;
                };
                std::vector<float> tmp;
                for (int l = 0; l <= o.L; ++l) {
                    const float* c1 = hw.data() + m.slots[m.iC1[l]].off;
                    P.C1[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) add(c1 + (size_t)zi * SN * C, SN, C, C, SNP, C);
                    P.C1T[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        tmp.assign((size_t)C * SN, 0.0f);
                        for (int sn = 0; sn < SN; ++sn)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * SN + sn] = c1[((size_t)zi * SN + sn) * C + c];
                        add(tmp.data(), C, SN, SN, C, SNP);
                    }
                }
                for (int l = 1; l <= o.L; ++l) {
                    const float* wp = hw.data() + m.slots[m.iWp[l]].off;
                    const int np2 = 16;
                    tmp.assign((size_t)C * np2, 0.0f);
                    for (int k = 0; k < np2; ++k)
                        for (int c = 0; c < C; ++c) tmp[(size_t)c * np2 + k] = wp[(size_t)k * C + c];
                    P.WpT[l] = add(tmp.data(), C, np2, np2, C, np2);
                    P.Wp[l] = add(wp, np2, C, C, np2, C);
                }
                {
                    const float* w1 = hw.data() + m.slots[m.iW1].off;
                    std::vector<float> w1f((size_t)H * Din);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) w1f[(size_t)h * Din + d] = w1[(size_t)h * Din + d] * histd[d];
                    tmp.assign((size_t)Din * H, 0.0f);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) tmp[(size_t)d * H + h] = w1f[(size_t)h * Din + d];
                    P.W1T = add(tmp.data(), Din, H, H, Din, H);
                    P.W1 = add(w1f.data(), H, Din, Din, H, Din);
                    const float* al = hw.data() + m.slots[m.ial].off;
                    P.alphaf.assign((size_t)m.S * H, 0.0f);
                    for (int z = 0; z < m.S; ++z)
                        for (int h = 0; h < H; ++h) {
                            double s = al[(size_t)z * H + h];
                            for (int d = 0; d < Din; ++d) s -= (double)w1f[(size_t)h * Din + d] * hmu[d];
                            P.alphaf[(size_t)z * H + h] = (float)s;
                        }
                }
                {
                    const float* wx = hw.data() + m.slots[m.iWx].off;
                    tmp.assign((size_t)H * Cs, 0.0f);
                    for (int c = 0; c < Cs; ++c)
                        for (int h = 0; h < H; ++h) tmp[(size_t)h * Cs + c] = wx[(size_t)c * H + h];
                    P.WxT = add(tmp.data(), H, Cs, Cs, H, 8);
                    P.Wx = add(wx, Cs, H, H, 16, H);
                }
                {
                    const float* wvs = hw.data() + m.slots[m.iWvs].off;
                    const float* wvr = hw.data() + m.slots[m.iWvr].off;
                    std::vector<float> wv((size_t)(2 * Cv) * C), wvt((size_t)C * (2 * Cv));
                    for (int k = 0; k < Cv; ++k)
                        for (int c = 0; c < C; ++c) {
                            wv[(size_t)k * C + c] = wvs[(size_t)k * C + c];
                            wv[(size_t)(Cv + k) * C + c] = wvr[(size_t)k * C + c];
                            wvt[(size_t)c * (2 * Cv) + k] = wvs[(size_t)k * C + c];
                            wvt[(size_t)c * (2 * Cv) + Cv + k] = wvr[(size_t)k * C + c];
                        }
                    P.WvT = add(wvt.data(), C, 2 * Cv, 2 * Cv, C, 2 * Cv);
                    P.Wv = add(wv.data(), 2 * Cv, C, C, 16, C);
                }
                {
                    const int Ns = o.nb2 * (Cs + Cv), Nc = o.nb2 * Cv, NcP = std::max(16, Nc);
                    auto pack_w = [&](int idx, int K, int KP, size_t& oT, size_t& oN) {
                        const float* w = hw.data() + m.slots[idx].off;
                        tmp.assign((size_t)K * (2 * Cv), 0.0f);
                        for (int r = 0; r < 2 * Cv; ++r)
                            for (int c = 0; c < K; ++c) tmp[(size_t)c * (2 * Cv) + r] = w[(size_t)r * K + c];
                        oT = add(tmp.data(), K, 2 * Cv, 2 * Cv, KP, 2 * Cv);
                        oN = add(w, 2 * Cv, K, K, 16, K);
                    };
                    pack_w(m.iWv1, Ns, Ns, P.Wv1T, P.Wv1);
                    pack_w(m.iWvc, Nc, NcP, P.WvcT, P.Wvc);
                    pack_w(m.iWvq, Nc, NcP, P.WvqT, P.Wvq);
                }
                {
                    const float* w3 = hw.data() + m.slots[m.iW3].off;
                    std::vector<float> w3f((size_t)H2 * W);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) w3f[(size_t)h * W + d] = w3[(size_t)h * W + d] * (d < H ? 1.0f : histd2[d - H]);
                    tmp.assign((size_t)W * H2, 0.0f);
                    for (int h = 0; h < H2; ++h)
                        for (int d = 0; d < W; ++d) tmp[(size_t)d * H2 + h] = w3f[(size_t)h * W + d];
                    P.W3T = add(tmp.data(), W, H2, H2, Wp_, H2);
                    P.W3 = add(w3f.data(), H2, W, W, H2, Wp_);
                }
                if (pR_eff > 0) {
                    const int nout[3] = {3, 2, 3};
                    for (int l = 0; l < 3; ++l) {
                        const float* wpi = hw.data() + m.slots[m.iWpi[l]].off;
                        tmp.assign((size_t)C * (2 * pR_eff), 0.0f);
                        for (int k = 0; k < 2 * pR_eff; ++k)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * (2 * pR_eff) + k] = wpi[(size_t)k * C + c];
                        P.WpiT[l] = add(tmp.data(), C, 2 * pR_eff, 2 * pR_eff, C, 2 * pR_eff);
                        P.Wpi[l] = add(wpi, 2 * pR_eff, C, C, 2 * pR_eff, C);
                        const float* wpo = hw.data() + m.slots[m.iWpo[l]].off;
                        const int np = nout[l] * pR_eff, npK = (np + 15) / 16 * 16;
                        tmp.assign((size_t)np * C, 0.0f);
                        for (int c = 0; c < C; ++c)
                            for (int k = 0; k < np; ++k) tmp[(size_t)k * C + c] = wpo[(size_t)c * np + k];
                        P.WpoT[l] = add(tmp.data(), np, C, C, npK, C);
                        P.Wpo[l] = add(wpo, C, np, np, C, np);
                        const float* wlin = hw.data() + m.slots[m.iWlin[l]].off;
                        std::vector<float> lp((size_t)C * C), lpt((size_t)C * C);
                        for (int r = 0; r < C; ++r)
                            for (int c = 0; c < C; ++c) {
                                const float v = wlin[(size_t)r * C + c] + (r == c ? 1.0f : 0.0f);
                                lp[(size_t)r * C + c] = v;
                                lpt[(size_t)c * C + r] = v;
                            }
                        P.WlinPT[l] = add(lpt.data(), C, C, C, C, C);
                        P.WlinP[l] = add(lp.data(), C, C, C, C, C);
                    }
                }
                return P;
            };
            std::vector<T> hpr = hp;
            for (int l = 0; l <= o.L; ++l) {
                const auto& s = m.slots[m.iC1[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            for (int l = 1; l <= o.L; ++l) {
                const auto& s = m.slots[m.iWp[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW1];
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < Din; ++d) {
                        T& x = hpr[s.off + (size_t)h * Din + d];
                        x = r16(x * histd[d]) / histd[d];
                    }
            }
            for (int idx : {m.iWx, m.iWvs, m.iWvr, m.iWv1, m.iWvc, m.iWvq}) {
                const auto& s = m.slots[idx];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            if (pR_eff > 0) {
                for (int l = 0; l < 3; ++l) {
                    for (int idx : {m.iWpi[l], m.iWpo[l]}) {
                        const auto& s = m.slots[idx];
                        for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
                    }
                    const auto& sl = m.slots[m.iWlin[l]];
                    for (int r = 0; r < C; ++r)
                        for (int c = 0; c < C; ++c) {
                            const float id = r == c ? 1.0f : 0.0f;
                            T& x = hpr[sl.off + (size_t)r * C + c];
                            x = r16(x + id) - id;
                        }
                }
            }
            {
                const auto& s = m.slots[m.iW3];
                for (int h = 0; h < H2; ++h)
                    for (int d = 0; d < W; ++d) {
                        T& x = hpr[s.off + (size_t)h * W + d];
                        const float sc = d < H ? 1.0f : histd2[d - H];
                        x = r16(x * sc) / sc;
                    }
            }
            CK(cudaMemcpy(m.p.p, hpr.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            m.forward(); m.reverse_forces();
            std::vector<T> FrefR, ErefR;
            m.F.down(FrefR, 3 * (size_t)N); m.Eg.down(ErefR, 1);
            CK(cudaMemcpy(m.p.p, hp.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));

            const Packs2vt16 PT = build(hp), PR = build(hpr);
            Buf<uint4> d4t, d4r;
            Buf<uint2> d2t, d2r;
            Buf<float> dat, dar;
            d4t.up(PT.v4); d2t.up(PT.v2); dat.up(PT.alphaf);
            d4r.up(PR.v4); d2r.up(PR.v2); dar.up(PR.alphaf);
            auto weights = [&](bool rounded, int pd) {
                const Packs2vt16& P = rounded ? PR : PT;
                const void* base = pd >= 3 ? (const void*)(rounded ? d4r.p : d4t.p) : (const void*)(rounded ? d2r.p : d2t.p);
                const size_t es = pd >= 3 ? sizeof(uint4) : sizeof(uint2);
                auto at = [&](size_t off) { return (const void*)((const char*)base + off * es); };
                tc::TcW2vt16 tw{};
                for (int l = 0; l <= o.L; ++l) { tw.l1.C1[l] = at(P.C1[l]); tw.l1.C1T[l] = at(P.C1T[l]); }
                for (int l = 1; l <= o.L; ++l) { tw.l1.WpT[l] = at(P.WpT[l]); tw.l1.Wp[l] = at(P.Wp[l]); }
                tw.l1.W1T = at(P.W1T); tw.l1.W1 = at(P.W1);
                tw.l1.alpha = rounded ? dar.p : dat.p; tw.l1.u = m.par(m.iu);
                tw.l1.scale = m.scale; tw.l1.c0 = m.c0(); tw.l1.K = m.Ksn();
                tw.l1.rc = (float)m.o.rc1; tw.l1.warp = (float)o.warp; tw.l1.softnorm = o.softnorm;
                tw.rc2 = (float)o.rc;
                tw.WxT = at(P.WxT); tw.Wx = at(P.Wx); tw.WvT = at(P.WvT); tw.Wv = at(P.Wv);
                tw.Wv1T = at(P.Wv1T); tw.Wv1 = at(P.Wv1); tw.WvcT = at(P.WvcT); tw.Wvc = at(P.Wvc);
                tw.WvqT = at(P.WvqT); tw.Wvq = at(P.Wvq);
                tw.W3T = at(P.W3T); tw.W3 = at(P.W3);
                tw.bx = m.par(m.ibx); tw.alpha2 = m.par(m.ial2); tw.u2 = m.par(m.iu2);
                if (pR_eff > 0) {
                    for (int l = 0; l < 3; ++l) {
                        tw.WpiT[l] = at(P.WpiT[l]); tw.Wpi[l] = at(P.Wpi[l]);
                        tw.WpoT[l] = at(P.WpoT[l]); tw.Wpo[l] = at(P.Wpo[l]);
                        tw.WlinPT[l] = at(P.WlinPT[l]); tw.WlinP[l] = at(P.WlinP[l]);
                    }
                }
                return tw;
            };
            Buf<float4> dvec4, dvec4_1;
            Buf<int> drow1;
            dvec4.alloc((size_t)m.E);
            tc::k_pack_edges<<<nblk(m.E), 256, 0, m.st>>>(m.E, m.bsnd.p, m.bz.p, m.bvec.p, dvec4.p);
            const bool split_rc1 = (m.o.rc1 < o.rc - 1e-6);
            int E1_cnt = m.E;
            if (split_rc1) {
                CK(cudaStreamSynchronize(m.st));
                std::vector<int> hrow;
                std::vector<float4> hvec;
                m.brow.down(hrow, (size_t)N + 1);
                dvec4.down(hvec, (size_t)m.E);
                std::vector<int> hrow1((size_t)N + 1, 0);
                std::vector<float4> hvec1;
                hvec1.reserve((size_t)m.E);
                const float rc1_sq = (float)(m.o.rc1 * m.o.rc1);
                for (int i = 0; i < N; ++i) {
                    hrow1[i] = (int)hvec1.size();
                    for (int e = hrow[i]; e < hrow[i + 1]; ++e) {
                        const float4 v = hvec[e];
                        if (v.x * v.x + v.y * v.y + v.z * v.z < rc1_sq) hvec1.push_back(v);
                    }
                }
                hrow1[N] = (int)hvec1.size();
                E1_cnt = (int)hvec1.size();
                drow1.up(hrow1); dvec4_1.up(hvec1);
                std::printf("  split-list dual-cutoff: rc1=%.2f rc=%.2f -> L1 edges %d (%.2f/atom, %.1f%% of L2 %d)\n",
                            m.o.rc1, o.rc, E1_cnt, (double)E1_cnt / N, 100.0 * E1_cnt / std::max(m.E, 1), m.E);
            }
            const int* p_row1 = split_rc1 ? drow1.p : m.brow.p;
            const float4* p_vec4_1 = split_rc1 ? dvec4_1.p : dvec4.p;
            std::vector<int> hz, tat, tzv;
            m.bz.down(hz, (size_t)N);
            for (int z = 0; z < m.S; ++z) {
                int k = 0;
                for (int i = 0; i < N; ++i)
                    if (hz[i] == z) {
                        if (k % 16 == 0) tzv.push_back(z);
                        tat.push_back(i);
                        ++k;
                    }
                while (k % 16) { tat.push_back(-1); ++k; }
            }
            const int ntile = (int)tzv.size();
            Buf<int> dta, dtz;
            dta.up(tat); dtz.up(tzv);
            const size_t gh_n = (size_t)ntile * m.D.nlm * 16 * SNP;
            const int DT = Din / 8;
            Buf<__half> bGh, bGl;
            Buf<float> bFeat, bF0, bSilud, bHb, bSend, bMb, bVr, bVrb;
            Buf<uint32_t> bHhh, bHhl;
            bGh.alloc(gh_n); bGl.alloc(gh_n);
            bFeat.alloc((size_t)ntile * DT * 4 * 32); bF0.alloc((size_t)ntile * 4 * 32);
            bSilud.alloc((size_t)ntile * 4 * 4 * 32); bHb.alloc((size_t)ntile * 4 * 4 * 32);
            bHhh.alloc((size_t)ntile * 2 * 4 * 32); bHhl.alloc((size_t)ntile * 2 * 4 * 32);
            bSend.alloc((size_t)N * 4 * Cv); bMb.alloc((size_t)N * 4 * Cv);
            bVr.alloc((size_t)N * 3 * Cv); bVrb.alloc((size_t)N * 3 * Cv);
            tc::TcB2vt16Bufs bufs{bGh.p, bGl.p, bFeat.p, bF0.p, bSilud.p, bHhh.p, bHhl.p, bHb.p, bSend.p, bMb.p, bVr.p, bVrb.p};

            auto assemble = [&]() {
                if (m.Ez) k_zsw_force<T><<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bdsw.p, m.Eml.p, m.g_e.p);
                k_force_assemble<T><<<nblk(N), 256, 0, m.st>>>(N, m.brow.p, m.brev.p, m.bvec.p, m.g_e.p, m.bFz.p, m.F.p, m.vir_a.p);
            };
            auto assemble_in = [&]() {
                if (m.Ez) tc::k_zsw_atomic<<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bsnd.p, m.bdsw.p, m.Eml.p, m.F.p);
            };
            auto reduce = [&]() {
                k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                       m.Vg.p, m.enode.p);
            };
            cudaEvent_t eb[2];
            CK(cudaEventCreate(&eb[0])); CK(cudaEventCreate(&eb[1]));
            struct Var { int pe, pd; bool rounded; int asmb, nw; };
            int optin_vt = 0, dev_vt = 0;
            CK(cudaGetDevice(&dev_vt));
            CK(cudaDeviceGetAttribute(&optin_vt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_vt));
            for (const Var v : {Var{3, 2, true, 0, 2}, Var{3, 2, true, 1, 4}, Var{3, 2, true, 1, 2}}) {
                if (split_rc1 && !v.asmb) continue;
                TcB2vt16Fn fn = tc_b2vt16_pick(o.L, m.S, Cv, o.nb, o.nb2, pR_eff, v.pe, v.pd, v.asmb, v.nw);
                if (!fn) continue;
                const size_t smem_used = fn(N, 0, nullptr, nullptr, tc::TcW2vt16{}, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, bufs, nullptr, nullptr, m.st, nullptr, nullptr);
                if (smem_used + 1024 > (size_t)optin_vt) continue;
                const tc::TcW2vt16 tw = weights(v.rounded, v.pd);
                auto tl = [&](bool rec) {
                    if (v.asmb) CK(cudaMemcpyAsync(m.F.p, m.bFz.p, 3 * (size_t)N * sizeof(T), cudaMemcpyDeviceToDevice, m.st));
                    fn(N, ntile, dta.p, dtz.p, tw, p_row1, p_vec4_1, m.brow.p, dvec4.p, m.bsw.p, m.Eml.p, bufs, m.g_e.p, m.F.p, m.st,
                       rec ? eb[0] : nullptr, rec ? eb[1] : nullptr);
                };
                auto asmf = [&]() { if (v.asmb) assemble_in(); else assemble(); };
                const std::vector<T>& Fr = v.rounded ? FrefR : Fref;
                const std::vector<T>& Er = v.rounded ? ErefR : Eref;
                m.g_e.zero(3 * (size_t)m.E, m.st);
                m.Eml.zero((size_t)N, m.st);
                tl(false); asmf(); reduce();
                CK(cudaStreamSynchronize(m.st));
                CK(cudaGetLastError());
                std::vector<T> Ft, Et;
                m.F.down(Ft, 3 * (size_t)N); m.Eg.down(Et, 1);
                if (!std::isfinite((double)Et[0]) || !std::isfinite((double)Ft[0])) {
                    std::vector<T> hEml;
                    m.Eml.down(hEml, (size_t)N);
                    int n_nan_e = 0, first_e = -1, n_nan_f = 0, first_f = -1;
                    for (int i = 0; i < N; ++i) if (!std::isfinite((double)hEml[i])) { if (first_e < 0) first_e = i; ++n_nan_e; }
                    for (int i = 0; i < 3 * N; ++i) if (!std::isfinite((double)Ft[i])) { if (first_f < 0) first_f = i; ++n_nan_f; }
                    std::printf("  [DEBUG NaN] Et=%.6g Er=%.6g n_nan_e=%d(first=%d,Eml0=%.4g) n_nan_f=%d(first=%d) Ft0=(%.4g,%.4g,%.4g)\n",
                                (double)Et[0], (double)Er[0], n_nan_e, first_e, (double)hEml[0], n_nan_f, first_f,
                                (double)Ft[0], (double)Ft[1], (double)Ft[2]);
                }
                double fe = 0, fs = 0, fr = 0, fsg = 0;
                for (size_t k = 0; k < Ft.size(); ++k) {
                    const double d = (double)Ft[k] - (double)Fr[k];
                    fe = std::max(fe, std::fabs(d));
                    fs += d * d;
                    fr += (double)Fr[k] * (double)Fr[k];
                    fsg += d * (Fr[k] >= 0 ? 1.0 : -1.0);
                }
                const double ee = std::fabs((double)Et[0] - (double)Er[0]) / N;
                for (int k = 0; k < 5; ++k) { tl(false); asmf(); reduce(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> fk2, fa2, fr2, k1t, k2t, k3t;
                const auto t1 = Clock::now();
                while (o.bench_steps > 0 && ((int)fk2.size() < o.bench_steps || secs(t1) < 2.5)) {
                    CK(cudaEventRecord(ev[0], m.st));
                    tl(true);
                    CK(cudaEventRecord(ev[1], m.st));
                    asmf();
                    CK(cudaEventRecord(ev[2], m.st));
                    reduce();
                    CK(cudaEventRecord(ev[3], m.st));
                    CK(cudaEventSynchronize(ev[3]));
                    float a, b_, c, d1, d2, d3;
                    CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b_, ev[1], ev[2]));
                    CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
                    CK(cudaEventElapsedTime(&d1, ev[0], eb[0])); CK(cudaEventElapsedTime(&d2, eb[0], eb[1]));
                    CK(cudaEventElapsedTime(&d3, eb[1], ev[1]));
                    fk2.push_back(a); fa2.push_back(b_); fr2.push_back(c);
                    k1t.push_back(d1); k2t.push_back(d2); k3t.push_back(d3);
                }
                const double frel = std::sqrt(fs / std::max(fr, 1e-300)), fmean = fsg / std::max<size_t>(Ft.size(), 1);
                std::printf("tc2vt16 pe%d pd%d%s%s nw%d: kernel %.3f ns/atom-step (k1 %.3f k2 %.3f k3 %.3f), assemble %.3f; forces max |diff| %.3e, rms "
                            "diff / rms F %.3e, mean signed diff %.2e; energy |diff| / atom %.3e; %d tiles, smem %zu B; %zu steps\n",
                            v.pe, v.pd, v.rounded ? " (FP16 weights)" : "", v.asmb ? " [forces in kernel]" : "", v.nw, med(fk2) * ns,
                            med(k1t) * ns, med(k2t) * ns, med(k3t) * ns, med(fa2) * ns, fe, frel, fmean, ee, ntile, smem_used, fk2.size());
                std::printf("RESULT_TC2VT16 {\"name\": \"%s\", \"pe\": %d, \"pd\": %d, \"rounded\": %d, \"asm\": %d, \"nw\": %d, \"kernel_ns\": "
                            "%.4f, \"k1_ns\": %.4f, \"k2_ns\": %.4f, \"k3_ns\": %.4f, \"assemble_ns\": %.4f, \"ferr\": %.3e, \"frel\": %.3e, \"eerr\": %.3e}\n",
                            o.name.c_str(), v.pe, v.pd, v.rounded ? 1 : 0, v.asmb, v.nw, med(fk2) * ns, med(k1t) * ns, med(k2t) * ns, med(k3t) * ns,
                            med(fa2) * ns, fe, frel, ee);
            }
            CK(cudaEventDestroy(eb[0])); CK(cudaEventDestroy(eb[1]));
        }
#endif
    } else if (o.var == 5) {
#if !defined(LOUPT_F64) && !defined(LOUPT_NO_TC)
        const int SN = m.S * o.nb, C = o.C, H = o.H, Din = m.D.Din, Cm = o.Cm, Cv = o.Cv;
        bool tc_ok = m.D.K3 == 0 && !o.pblock && (o.nb == 8 || o.nb == 4) && C == 32 && o.K2 == 16 && H == 64 &&
                     tc_b2p_pick(o.L, m.S, Cm, Cv, o.nb, o.nb2, 3, 2, 1, 2) != nullptr;
        if (tc_ok) {
            m.forward(); m.reverse_forces();
            std::vector<T> Fref, Eref, hp, hmu, histd;
            m.F.down(Fref, 3 * (size_t)N); m.Eg.down(Eref, 1);
            m.p.down(hp, m.ntot);
            m.mu.down(hmu, (size_t)Din);
            m.istd.down(histd, (size_t)Din);
            const int SNP = (SN + 15) / 16 * 16;
            auto r16 = [](float x) { return __half2float(__float2half_rn(x)); };
            struct Packs2p {
                std::vector<uint4> v4;
                std::vector<uint2> v2;
                std::vector<float> alphaf;
                size_t C1[4], C1T[4], WpT[4], Wp[4], W1T, W1, WxT, Wx, WvsT, Wvs;
            };
            auto build = [&](const std::vector<T>& hw) {
                Packs2p P{};
                auto add = [&](const float* B, int Kr, int Nr, int ldb, int KP, int NP_) {
                    const size_t o0 = P.v4.size();
                    tc::pack_b(B, Kr, Nr, ldb, KP, NP_, P.v4);
                    for (size_t k = o0; k < P.v4.size(); ++k) P.v2.push_back(make_uint2(P.v4[k].x, P.v4[k].y));
                    return o0;
                };
                std::vector<float> tmp;
                for (int l = 0; l <= o.L; ++l) {
                    const float* c1 = hw.data() + m.slots[m.iC1[l]].off;
                    P.C1[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) add(c1 + (size_t)zi * SN * C, SN, C, C, SNP, C);
                    P.C1T[l] = P.v4.size();
                    for (int zi = 0; zi < m.S; ++zi) {
                        tmp.assign((size_t)C * SN, 0.0f);
                        for (int sn = 0; sn < SN; ++sn)
                            for (int c = 0; c < C; ++c) tmp[(size_t)c * SN + sn] = c1[((size_t)zi * SN + sn) * C + c];
                        add(tmp.data(), C, SN, SN, C, SNP);
                    }
                }
                for (int l = 1; l <= o.L; ++l) {
                    const float* wp = hw.data() + m.slots[m.iWp[l]].off;
                    const int np2 = 32;
                    tmp.assign((size_t)C * np2, 0.0f);
                    for (int k = 0; k < np2; ++k)
                        for (int c = 0; c < C; ++c) tmp[(size_t)c * np2 + k] = wp[(size_t)k * C + c];
                    P.WpT[l] = add(tmp.data(), C, np2, np2, C, np2);
                    P.Wp[l] = add(wp, np2, C, C, np2, C);
                }
                {
                    const float* w1 = hw.data() + m.slots[m.iW1].off;
                    std::vector<float> w1f((size_t)H * Din);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) w1f[(size_t)h * Din + d] = w1[(size_t)h * Din + d] * histd[d];
                    tmp.assign((size_t)Din * H, 0.0f);
                    for (int h = 0; h < H; ++h)
                        for (int d = 0; d < Din; ++d) tmp[(size_t)d * H + h] = w1f[(size_t)h * Din + d];
                    P.W1T = add(tmp.data(), Din, H, H, Din, H);
                    P.W1 = add(w1f.data(), H, Din, Din, H, Din);
                    const float* al = hw.data() + m.slots[m.ial].off;
                    P.alphaf.assign((size_t)m.S * H, 0.0f);
                    for (int z = 0; z < m.S; ++z)
                        for (int h = 0; h < H; ++h) {
                            double s = al[(size_t)z * H + h];
                            for (int d = 0; d < Din; ++d) s -= (double)w1f[(size_t)h * Din + d] * hmu[d];
                            P.alphaf[(size_t)z * H + h] = (float)s;
                        }
                }
                {
                    const float* wx = hw.data() + m.slots[m.iWx].off;
                    tmp.assign((size_t)H * Cm, 0.0f);
                    for (int c = 0; c < Cm; ++c)
                        for (int h = 0; h < H; ++h) tmp[(size_t)h * Cm + c] = wx[(size_t)c * H + h];
                    P.WxT = add(tmp.data(), H, Cm, Cm, H, Cm);
                    P.Wx = add(wx, Cm, H, H, 16, H);
                }
                {
                    const float* wvs = hw.data() + m.slots[m.iWvs].off;
                    tmp.assign((size_t)C * Cv, 0.0f);
                    for (int k = 0; k < Cv; ++k)
                        for (int c = 0; c < C; ++c) tmp[(size_t)c * Cv + k] = wvs[(size_t)k * C + c];
                    P.WvsT = add(tmp.data(), C, Cv, Cv, C, 8);
                    P.Wvs = add(wvs, Cv, C, C, 16, C);
                }
                return P;
            };
            std::vector<T> hpr = hp;
            for (int l = 0; l <= o.L; ++l) {
                const auto& s = m.slots[m.iC1[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            for (int l = 1; l <= o.L; ++l) {
                const auto& s = m.slots[m.iWp[l]];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            {
                const auto& s = m.slots[m.iW1];
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < Din; ++d) {
                        T& x = hpr[s.off + (size_t)h * Din + d];
                        x = r16(x * histd[d]) / histd[d];
                    }
            }
            for (int idx : {m.iWx, m.iWvs}) {
                const auto& s = m.slots[idx];
                for (long k = 0; k < (long)s.n; ++k) hpr[s.off + k] = r16(hpr[s.off + k]);
            }
            CK(cudaMemcpy(m.p.p, hpr.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
            m.forward(); m.reverse_forces();
            std::vector<T> FrefR, ErefR;
            m.F.down(FrefR, 3 * (size_t)N); m.Eg.down(ErefR, 1);
            CK(cudaMemcpy(m.p.p, hp.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));

            const Packs2p PT = build(hp), PR = build(hpr);
            Buf<uint4> d4t, d4r;
            Buf<uint2> d2t, d2r;
            Buf<float> dat, dar;
            d4t.up(PT.v4); d2t.up(PT.v2); dat.up(PT.alphaf);
            d4r.up(PR.v4); d2r.up(PR.v2); dar.up(PR.alphaf);
            auto weights = [&](bool rounded, int pd) {
                const Packs2p& P = rounded ? PR : PT;
                const void* base = pd >= 3 ? (const void*)(rounded ? d4r.p : d4t.p) : (const void*)(rounded ? d2r.p : d2t.p);
                const size_t es = pd >= 3 ? sizeof(uint4) : sizeof(uint2);
                auto at = [&](size_t off) { return (const void*)((const char*)base + off * es); };
                tc::TcW2p tw{};
                for (int l = 0; l <= o.L; ++l) { tw.l1.C1[l] = at(P.C1[l]); tw.l1.C1T[l] = at(P.C1T[l]); }
                for (int l = 1; l <= o.L; ++l) { tw.l1.WpT[l] = at(P.WpT[l]); tw.l1.Wp[l] = at(P.Wp[l]); }
                tw.l1.W1T = at(P.W1T); tw.l1.W1 = at(P.W1);
                tw.l1.alpha = rounded ? dar.p : dat.p; tw.l1.u = m.par(m.iu);
                tw.l1.scale = m.scale; tw.l1.c0 = m.c0(); tw.l1.K = m.Ksn();
                tw.l1.rc = (float)m.o.rc1; tw.l1.warp = (float)o.warp; tw.l1.softnorm = o.softnorm;
                tw.rc2 = (float)o.rc;
                tw.WxT = at(P.WxT); tw.Wx = at(P.Wx); tw.WvsT = at(P.WvsT); tw.Wvs = at(P.Wvs);
                tw.bx = m.par(m.ibx); tw.Wss = m.par(m.iWss);
                tw.Wsd = m.par(m.iWsd); tw.Wdd1 = m.par(m.iWdd1); tw.Wdd2 = m.par(m.iWdd2);
                return tw;
            };
            Buf<float4> dvec4;
            dvec4.alloc((size_t)m.E);
            tc::k_pack_edges<<<nblk(m.E), 256, 0, m.st>>>(m.E, m.bsnd.p, m.bz.p, m.bvec.p, dvec4.p);
            std::vector<int> hz, tat, tzv;
            m.bz.down(hz, (size_t)N);
            for (int z = 0; z < m.S; ++z) {
                int k = 0;
                for (int i = 0; i < N; ++i)
                    if (hz[i] == z) {
                        if (k % 16 == 0) tzv.push_back(z);
                        tat.push_back(i);
                        ++k;
                    }
                while (k % 16) { tat.push_back(-1); ++k; }
            }
            const int ntile = (int)tzv.size();
            Buf<int> dta, dtz;
            dta.up(tat); dtz.up(tzv);
            const size_t gh_n = (size_t)ntile * m.D.nlm * 16 * SNP;
            const int DT = Din / 8, sstr = Cm + 3 * Cv;
            Buf<__half> bGh, bGl;
            Buf<float> bFeat, bF0, bSilud, bSend, bMb;
            bGh.alloc(gh_n); bGl.alloc(gh_n);
            bFeat.alloc((size_t)ntile * DT * 4 * 32); bF0.alloc((size_t)ntile * 4 * 32);
            bSilud.alloc((size_t)ntile * 8 * 4 * 32);
            bSend.alloc((size_t)N * sstr); bMb.alloc((size_t)N * sstr);
            tc::TcB2pBufs bufs{bGh.p, bGl.p, bFeat.p, bF0.p, bSilud.p, bSend.p, bMb.p};

            auto assemble = [&]() {
                if (m.Ez) k_zsw_force<T><<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bdsw.p, m.Eml.p, m.g_e.p);
                k_force_assemble<T><<<nblk(N), 256, 0, m.st>>>(N, m.brow.p, m.brev.p, m.bvec.p, m.g_e.p, m.bFz.p, m.F.p, m.vir_a.p);
            };
            auto assemble_in = [&]() {
                if (m.Ez) tc::k_zsw_atomic<<<nblk(m.Ez), 256, 0, m.st>>>(m.Ez, m.bzedge.p, m.brcv.p, m.bsnd.p, m.bdsw.p, m.Eml.p, m.F.p);
            };
            auto reduce = [&]() {
                k_frame_reduce<T><<<1, 256, 0, m.st>>>(1, m.baoff.p, m.bz.p, m.bsw.p, m.Eml.p, m.bez.p, m.e0z.p, m.vir_a.p, m.bVz.p, m.Eg.p,
                                                       m.Vg.p, m.enode.p);
            };
            cudaEvent_t eb[2];
            CK(cudaEventCreate(&eb[0])); CK(cudaEventCreate(&eb[1]));
            struct Var { int pe, pd; bool rounded; int asmb, nw; };
            int optin_p = 0, dev_p = 0;
            CK(cudaGetDevice(&dev_p));
            CK(cudaDeviceGetAttribute(&optin_p, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_p));
            for (const Var v : {Var{3, 2, true, 0, 4}, Var{3, 2, true, 1, 4}, Var{3, 2, true, 1, 2}}) {
                TcB2pFn fn = tc_b2p_pick(o.L, m.S, Cm, Cv, o.nb, o.nb2, v.pe, v.pd, v.asmb, v.nw);
                if (!fn) continue;
                const size_t smem_used = fn(N, 0, nullptr, nullptr, tc::TcW2p{}, nullptr, nullptr, nullptr, nullptr, bufs, nullptr, nullptr, m.st, nullptr, nullptr);
                if (smem_used + 1024 > (size_t)optin_p) continue;
                const tc::TcW2p tw = weights(v.rounded, v.pd);
                auto tl = [&](bool rec) {
                    if (v.asmb) CK(cudaMemcpyAsync(m.F.p, m.bFz.p, 3 * (size_t)N * sizeof(T), cudaMemcpyDeviceToDevice, m.st));
                    fn(N, ntile, dta.p, dtz.p, tw, m.brow.p, dvec4.p, m.bsw.p, m.Eml.p, bufs, m.g_e.p, m.F.p, m.st,
                       rec ? eb[0] : nullptr, rec ? eb[1] : nullptr);
                };
                auto asmf = [&]() { if (v.asmb) assemble_in(); else assemble(); };
                const std::vector<T>& Fr = v.rounded ? FrefR : Fref;
                const std::vector<T>& Er = v.rounded ? ErefR : Eref;
                m.g_e.zero(3 * (size_t)m.E, m.st);
                m.Eml.zero((size_t)N, m.st);
                tl(false); asmf(); reduce();
                CK(cudaStreamSynchronize(m.st));
                CK(cudaGetLastError());
                std::vector<T> Ft, Et;
                m.F.down(Ft, 3 * (size_t)N); m.Eg.down(Et, 1);
                if (!std::isfinite((double)Et[0]) || !std::isfinite((double)Ft[0])) {
                    std::vector<T> hEml;
                    m.Eml.down(hEml, (size_t)N);
                    int n_nan_e = 0, first_e = -1, n_nan_f = 0, first_f = -1;
                    for (int i = 0; i < N; ++i) if (!std::isfinite((double)hEml[i])) { if (first_e < 0) first_e = i; ++n_nan_e; }
                    for (int i = 0; i < 3 * N; ++i) if (!std::isfinite((double)Ft[i])) { if (first_f < 0) first_f = i; ++n_nan_f; }
                    std::printf("  [DEBUG NaN] Et=%.6g Er=%.6g n_nan_e=%d(first=%d,Eml0=%.4g) n_nan_f=%d(first=%d) Ft0=(%.4g,%.4g,%.4g)\n",
                                (double)Et[0], (double)Er[0], n_nan_e, first_e, (double)hEml[0], n_nan_f, first_f,
                                (double)Ft[0], (double)Ft[1], (double)Ft[2]);
                }
                double fe = 0, fs = 0, fr = 0, fsg = 0;
                for (size_t k = 0; k < Ft.size(); ++k) {
                    const double d = (double)Ft[k] - (double)Fr[k];
                    fe = std::max(fe, std::fabs(d));
                    fs += d * d;
                    fr += (double)Fr[k] * (double)Fr[k];
                    fsg += d * (Fr[k] >= 0 ? 1.0 : -1.0);
                }
                const double ee = std::fabs((double)Et[0] - (double)Er[0]) / N;
                for (int k = 0; k < 5; ++k) { tl(false); asmf(); reduce(); }
                CK(cudaStreamSynchronize(m.st));
                std::vector<double> fk2, fa2, fr2, k1t, k2t, k3t;
                const auto t1 = Clock::now();
                while (o.bench_steps > 0 && ((int)fk2.size() < o.bench_steps || secs(t1) < 2.5)) {
                    CK(cudaEventRecord(ev[0], m.st));
                    tl(true);
                    CK(cudaEventRecord(ev[1], m.st));
                    asmf();
                    CK(cudaEventRecord(ev[2], m.st));
                    reduce();
                    CK(cudaEventRecord(ev[3], m.st));
                    CK(cudaEventSynchronize(ev[3]));
                    float a, b_, c, d1, d2, d3;
                    CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b_, ev[1], ev[2]));
                    CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
                    CK(cudaEventElapsedTime(&d1, ev[0], eb[0])); CK(cudaEventElapsedTime(&d2, eb[0], eb[1]));
                    CK(cudaEventElapsedTime(&d3, eb[1], ev[1]));
                    fk2.push_back(a); fa2.push_back(b_); fr2.push_back(c);
                    k1t.push_back(d1); k2t.push_back(d2); k3t.push_back(d3);
                }
                const double frel = std::sqrt(fs / std::max(fr, 1e-300)), fmean = fsg / std::max<size_t>(Ft.size(), 1);
                std::printf("tc2p pe%d pd%d%s%s nw%d: kernel %.3f ns/atom-step (k1 %.3f k2 %.3f k3 %.3f), assemble %.3f; forces max |diff| %.3e, rms "
                            "diff / rms F %.3e, mean signed diff %.2e; energy |diff| / atom %.3e; %d tiles, smem %zu B; %zu steps\n",
                            v.pe, v.pd, v.rounded ? " (FP16 weights)" : "", v.asmb ? " [forces in kernel]" : "", v.nw, med(fk2) * ns,
                            med(k1t) * ns, med(k2t) * ns, med(k3t) * ns, med(fa2) * ns, fe, frel, fmean, ee, ntile, smem_used, fk2.size());
                std::printf("RESULT_TC2P {\"name\": \"%s\", \"pe\": %d, \"pd\": %d, \"rounded\": %d, \"asm\": %d, \"nw\": %d, \"kernel_ns\": "
                            "%.4f, \"k1_ns\": %.4f, \"k2_ns\": %.4f, \"k3_ns\": %.4f, \"assemble_ns\": %.4f, \"ferr\": %.3e, \"frel\": %.3e, \"eerr\": %.3e}\n",
                            o.name.c_str(), v.pe, v.pd, v.rounded ? 1 : 0, v.asmb, v.nw, med(fk2) * ns, med(k1t) * ns, med(k2t) * ns, med(k3t) * ns,
                            med(fa2) * ns, fe, frel, ee);
            }
            CK(cudaEventDestroy(eb[0])); CK(cudaEventDestroy(eb[1]));
        }
#endif
    }
    std::printf("RESULT {\"name\": \"%s\", \"bench\": 1, \"N\": %d, \"edges_per_atom\": %.3f, \"params\": %ld, \"ns\": %.4f, \"ns_G\": %.4f, "
                "\"ns_fwd\": %.4f, \"ns_rev\": %.4f, \"fused_ns\": %.4f, \"fused_kernel_ns\": %.4f, \"fused_ferr\": %.3e}\n",
                o.name.c_str(), N, (double)ds.Ne / N, m.ntot, med(tt) * ns, med(tg) * ns, med(tf) * ns, med(tr) * ns, f_ns, f_k, f_ferr);
    return 0;
}

// ----------------------------------------------------------------------------------------- --polish-mode
// Optimizer-limit diagnostic (3 Dec 2026). Residuals over the whole training set, r = c (pred - ref) with the tail
// loss's weights (we 4000, wf 100, ws max(w_stress, 30), regime weights; set-wide normalisation), so L = |r|^2.
// Readout: the head (u, u2, Wt) enters r linearly; its columns of J by one forward difference each (exact up to
// rounding), then the weighted least-squares solve in float64. LM: J^T u exact (reverse pass with injected adjoints),
// J v by central differences, (J^T J + lambda D) d = -J^T r by preconditioned CG, D from a Hutchinson estimate of
// diag J^T J, Nielsen damping, accept on the true loss, early stop on valid F.
static bool chol_solve(std::vector<double>& A, std::vector<double>& b, int n) {  // A (n x n, row-major) overwritten
    for (int j = 0; j < n; ++j) {
        double s = A[(size_t)j * n + j];
        for (int k = 0; k < j; ++k) s -= A[(size_t)j * n + k] * A[(size_t)j * n + k];
        if (!(s > 0.0)) return false;
        const double d = std::sqrt(s);
        A[(size_t)j * n + j] = d;
        for (int i = j + 1; i < n; ++i) {
            double t = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) t -= A[(size_t)i * n + k] * A[(size_t)j * n + k];
            A[(size_t)i * n + j] = t / d;
        }
    }
    for (int i = 0; i < n; ++i) {
        double t = b[i];
        for (int k = 0; k < i; ++k) t -= A[(size_t)i * n + k] * b[k];
        b[i] = t / A[(size_t)i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double t = b[i];
        for (int k = i + 1; k < n; ++k) t -= A[(size_t)k * n + i] * b[k];
        b[i] = t / A[(size_t)i * n + i];
    }
    return true;
}

static void run_polish_mode(Model<T>& m, const Opts& o, Dataset<T>& dtr, const std::vector<Frame>& tr, const std::vector<int>& zs,
                            const std::vector<std::pair<std::string, std::vector<Frame>>>& sets,
                            std::vector<std::unique_ptr<Dataset<T>>>& dsets) {
    const auto tp = Clock::now();
    const long n = m.ntot;
    const int nf = dtr.nf, Na = dtr.Na;
    const double we = 4000.0, wf = 100.0;
    // stress rows by default (LOUPT_POLISH_STRESS=0 drops them). Caveat: the reverse pass's virial adjoint fails the float64
    // adjoint test on the nonlinear slots (~18% off, the linear pair tail Wt is exact); the readout builds its columns by
    // differences (exact), LM only gets an approximate gradient for the S rows and its accept/reject runs on the true loss
    const char* pse = std::getenv("LOUPT_POLISH_STRESS");
    const double ws = !(pse && pse[0] == '0') && dtr.has_S && o.w_stress > 0 ? std::max(o.w_stress, 30.0) : 0.0;
    const long nE = nf, nF = 3L * Na, nS = ws > 0 ? 9L * nf : 0, nr = nE + nF + nS;
    std::vector<T> hEref, hFref, hSref;
    dtr.Eref.down(hEref, nf);
    dtr.Fref.down(hFref, 3 * (size_t)Na);
    dtr.Sref.down(hSref, 9 * (size_t)nf);
    std::vector<double> cE(nf), cF(nf), cS(nf, 0.0);  // per frame: dr/dE_frame, dr/dF, dr/dVirial
    for (int f = 0; f < nf; ++f) {
        const double w = dtr.w_h[f];
        cE[f] = std::sqrt(we * w / nf) / dtr.na[f];
        cF[f] = std::sqrt(wf * w / (3.0 * Na));
        if (nS && dtr.hasS_h[f]) cS[f] = std::sqrt(ws * w / (9.0 * nf)) / dtr.vol_h[f];
    }
    // P: removes the per-species constant energies from the energy block, r_E -> (1 - Qb Qb^T) r_E, Qb an orthonormal
    // basis of the columns cE[f] n_{f, s} (the checkpoint's e0 and the trainer's e0 fit differ; e0 is refit afterwards)
    const int nsp = (int)zs.size();
    std::vector<std::vector<double>> Qb;  // orthonormal basis of span(Q) (modified Gram-Schmidt, rank-revealing:
    {                                      // a fixed stoichiometry makes the species columns collinear)
        std::vector<std::vector<double>> cols(nsp, std::vector<double>(nf, 0.0));
        for (int f = 0; f < nf; ++f)
            for (int a2 = 0; a2 < dtr.na[f]; ++a2) cols[dtr.sp_h[dtr.da[f] + a2]][f] += cE[f];
        for (auto& c : cols) {
            double n0 = 0.0;
            for (double x : c) n0 += x * x;
            n0 = std::sqrt(n0);
            if (n0 == 0.0) continue;
            for (int pass = 0; pass < 2; ++pass)
                for (const auto& q : Qb) {
                    double d = 0.0;
                    for (int f = 0; f < nf; ++f) d += q[f] * c[f];
                    for (int f = 0; f < nf; ++f) c[f] -= d * q[f];
                }
            double n1 = 0.0;
            for (double x : c) n1 += x * x;
            n1 = std::sqrt(n1);
            if (n1 <= 1e-9 * n0) continue;
            for (double& x : c) x /= n1;
            Qb.push_back(c);
        }
    }
    auto projE = [&](std::vector<double>& v) {  // on v[0 .. nf)
        for (const auto& q : Qb) {
            double d = 0.0;
            for (int f = 0; f < nf; ++f) d += q[f] * v[f];
            for (int f = 0; f < nf; ++f) v[f] -= d * q[f];
        }
    };
    int iva = -1;
    for (size_t k = 0; k < sets.size(); ++k) if (sets[k].first == "valid") iva = (int)k;
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    };
    auto mask = [&](std::vector<double>& v) {
        for (int si : m.masked) for (long i = 0; i < m.slots[si].n; ++i) v[m.slots[si].off + i] = 0.0;
        for (const auto& q : m.masked_rows) for (long i = 0; i < q.second; ++i) v[q.first + i] = 0.0;
    };
    auto upx = [&](const std::vector<double>& x) {
        std::vector<T> h(x.begin(), x.end());
        CK(cudaMemcpy(m.p.p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    };
    const int pb = 8;
    long npred = 0, njt = 0;
    std::vector<T> hE, hF, hV;
    auto resid = [&](std::vector<double>& r) {
        r.assign(nr, 0.0);
        for (int f0 = 0; f0 < nf; f0 += pb) {
            const int nB = std::min(pb, nf - f0);
            std::vector<int> fr(nB);
            std::iota(fr.begin(), fr.end(), f0);
            const BatchSeg s = m.make_seg(dtr, fr.data(), nB);
            m.load_batch(dtr, s);
            m.forward();
            m.reverse_forces();
            m.Eg.down(hE, nB);
            m.F.down(hF, 3 * (size_t)m.N);
            m.Vg.down(hV, 9 * (size_t)nB);
            for (int k = 0; k < nB; ++k) {
                const int f = f0 + k;
                r[f] = cE[f] * ((double)hE[k] - (double)hEref[f]);
                for (int a = 0; a < dtr.na[f]; ++a)
                    for (int c = 0; c < 3; ++c) {
                        const size_t gi = 3 * (size_t)(dtr.da[f] + a) + c;
                        r[nE + gi] = cF[f] * ((double)hF[3 * (size_t)(s.a0[k] + a) + c] - (double)hFref[gi]);
                    }
                if (nS && cS[f] != 0.0)
                    for (int t = 0; t < 9; ++t)
                        r[nE + nF + 9 * (size_t)f + t] =
                            cS[f] * (0.5 * ((double)hV[9 * k + t] + (double)hV[9 * k + 3 * (t % 3) + t / 3]) -
                                     (double)hSref[9 * (size_t)f + t] * dtr.vol_h[f]);
            }
        }
        projE(r);
        ++npred;
    };
    if (std::getenv("LOUPT_STRAIN_CHECK")) {  // debug: forward virial vs a central difference of E under vec -> (1 + t eps) vec
        const int nB = std::min(pb, nf);
        std::vector<int> fr(nB);
        std::iota(fr.begin(), fr.end(), 0);
        const BatchSeg s = m.make_seg(dtr, fr.data(), nB);
        m.load_batch(dtr, s);
        m.forward();
        m.reverse_forces();
        std::vector<T> V0, vec0, Ep, Em;
        m.Vg.down(V0, 9 * (size_t)nB);
        m.bvec.down(vec0, 3 * (size_t)m.E);
        std::mt19937 rng(7);
        std::normal_distribution<double> nd(0.0, 1.0);
        const bool disp = std::getenv("LOUPT_STRAIN_CHECK")[0] == '2';
        std::vector<int> hrcv, hsnd;
        m.brcv.down(hrcv, m.E);
        m.bsnd.down(hsnd, m.E);
        for (int rep = 0; rep < 3; ++rep) {
            double ep[9];
            for (int a = 0; a < 3; ++a)
                for (int b = a; b < 3; ++b) ep[3 * a + b] = ep[3 * b + a] = disp ? 0.0 : nd(rng);
            std::vector<T> hv(3 * (size_t)m.N, (T)0);
            if (disp) for (auto& x : hv) x = (T)nd(rng);
            double pred = 0.0;
            for (int k = 0; k < nB; ++k)
                for (int t = 0; t < 9; ++t) pred += ep[t] * (double)V0[9 * k + t];
            const double h = sizeof(T) == 4 ? 1e-3 : 1e-6;
            const size_t gsz = (size_t)m.N * m.D.nlm * m.D.F * m.o.nb;
            std::vector<T> Gtan, Gs[2];
            {
                std::vector<T> dv(9 * (size_t)nB);
                for (int k = 0; k < nB; ++k) for (int t = 0; t < 9; ++t) dv[9 * k + t] = (T)ep[t];
                m.dF.up(hv);
                m.dV.up(dv);
                k_sym_eps<T><<<nblk(9 * nB, 64), 64, 0, m.st>>>(nB, m.dV.p, m.eps.p);
                m.edge_G(1, m.Gd.p);
                CK(cudaStreamSynchronize(m.st));
                m.Gd.down(Gtan, gsz);
            }
            double Es[2] = {0.0, 0.0};
            for (int sg = 0; sg < 2; ++sg) {
                const double tt = sg ? -h : h;
                std::vector<T> v1(vec0);
                for (int e = 0; e < m.E; ++e)
                    for (int a = 0; a < 3; ++a) {
                        double d = 0.0;
                        for (int b = 0; b < 3; ++b) d += ep[3 * a + b] * (double)vec0[3 * e + b];
                        d += (double)hv[3 * (size_t)hsnd[e] + a] - (double)hv[3 * (size_t)hrcv[e] + a];
                        v1[3 * e + a] = (T)((double)vec0[3 * e + a] + tt * d);
                    }
                m.bvec.up(v1);
                m.edge_G(0, m.bG.p);
                CK(cudaStreamSynchronize(m.st));
                m.bG.down(Gs[sg], gsz);
                m.forward();
                m.reverse_forces();
                std::vector<T> Eh;
                m.Eg.down(Eh, nB);
                for (int k = 0; k < nB; ++k) Es[sg] += (double)Eh[k];
            }
            m.bvec.up(vec0);
            m.edge_G(0, m.bG.p);
            const double fd = (Es[0] - Es[1]) / (2.0 * h);
            {
                double num = 0.0, den = 0.0;
                for (size_t q = 0; q < gsz; ++q) {
                    const double g = ((double)Gs[0][q] - (double)Gs[1][q]) / (2.0 * h);
                    num += (g - (double)Gtan[q]) * (g - (double)Gtan[q]);
                    den += g * g;
                }
                std::printf("  strain-check %d: |Gd - dG/dt| / |dG/dt| %.2e (|dG/dt| %.3e)\n", rep, std::sqrt(num / std::max(den, 1e-300)),
                            std::sqrt(den));
                const int nlm = m.D.nlm, F = m.D.F, nbb = m.o.nb;
                for (int axis = 0; axis < 2; ++axis) {
                    const int nk = axis ? F : nlm;
                    std::vector<double> nu(nk, 0.0), de(nk, 0.0);
                    for (size_t q = 0; q < gsz; ++q) {
                        const size_t r1 = q / nbb;
                        const int f = (int)(r1 % F), lm = (int)((r1 / F) % nlm);
                        const int k = axis ? f : lm;
                        const double g = ((double)Gs[0][q] - (double)Gs[1][q]) / (2.0 * h);
                        nu[k] += (g - (double)Gtan[q]) * (g - (double)Gtan[q]);
                        de[k] += g * g;
                    }
                    std::printf("    by %s:", axis ? "F" : "lm");
                    for (int k = 0; k < nk; ++k) std::printf(" %.1e", std::sqrt(nu[k] / std::max(de[k], 1e-300)));
                    std::printf("\n");
                }
            }
            std::printf("  strain-check %d: sum V:eps %+.10e  dE/dt (FD) %+.10e  rel %.2e\n", rep, pred, fd,
                        std::fabs(pred - fd) / std::max(1e-30, std::fabs(fd)));
        }
        std::fflush(stdout);
    }
    Buf<T> gacc, aE, aF, aV;
    gacc.alloc(n);
    std::vector<double> uP;
    auto JT = [&](const std::vector<double>& u0, std::vector<double>& out) {  // J^T u at the uploaded weights
        uP = u0;
        projE(uP);
        const std::vector<double>& u = uP;
        gacc.zero(n, m.st);
        std::vector<T> ae, af, av;
        for (int f0 = 0; f0 < nf; f0 += pb) {
            const int nB = std::min(pb, nf - f0);
            std::vector<int> fr(nB);
            std::iota(fr.begin(), fr.end(), f0);
            const BatchSeg s = m.make_seg(dtr, fr.data(), nB);
            m.load_batch(dtr, s);
            m.g.zero(n, m.st);
            m.forward();
            m.reverse_forces();
            const int N = m.N;
            ae.assign(nB, (T)0); af.assign(3 * (size_t)N, (T)0); av.assign(9 * (size_t)nB, (T)0);
            for (int k = 0; k < nB; ++k) {
                const int f = f0 + k;
                ae[k] = (T)(cE[f] * u[f]);
                for (int a = 0; a < dtr.na[f]; ++a)
                    for (int c = 0; c < 3; ++c)
                        af[3 * (size_t)(s.a0[k] + a) + c] = (T)(cF[f] * u[nE + 3 * (size_t)(dtr.da[f] + a) + c]);
                if (nS && cS[f] != 0.0)
                    for (int t = 0; t < 9; ++t)
                        av[9 * (size_t)k + t] = (T)(cS[f] * 0.5 * (u[nE + nF + 9 * (size_t)f + t] + u[nE + nF + 9 * (size_t)f + 3 * (t % 3) + t / 3]));
            }
            aE.up(ae); aF.up(af); aV.up(av);
            k_polish_adj<T><<<nblk(std::max(N, nB)), 256, 0, m.st>>>(N, nB, m.bafr.p, aE.p, aF.p, aV.p, m.bar_en.p, m.dF.p, m.dV.p);
            m.tangent();
            m.reverse_params();
            k_axpy1<T><<<nblk(n), 256, 0, m.st>>>(n, m.g.p, gacc.p);
        }
        std::vector<T> h;
        gacc.down(h, n);
        out.assign(n, 0.0);
        for (long i = 0; i < n; ++i) out[i] = (double)h[i];
        mask(out);
        ++njt;
    };
    const double eps = o.lm_eps > 0.0 ? o.lm_eps : (std::is_same<T, double>::value ? 1e-6 : 1e-3);
    std::vector<double> rp_, rm_, xp_;
    auto Jv = [&](const std::vector<double>& x, const std::vector<double>& v, std::vector<double>& out) {  // restores x
        const double vn = std::sqrt(dot(v, v));
        out.assign(nr, 0.0);
        if (vn == 0.0) return;
        const double h = eps * std::max(std::sqrt(dot(x, x)), 1e-3) / vn;
        xp_ = x;
        for (long i = 0; i < n; ++i) xp_[i] += h * v[i];
        upx(xp_); resid(rp_);
        for (long i = 0; i < n; ++i) xp_[i] = x[i] - h * v[i];
        upx(xp_); resid(rm_);
        for (long i = 0; i < nr; ++i) out[i] = (rp_[i] - rm_[i]) / (2.0 * h);
        upx(x);
    };
    // stage report: e0 refit on the training residuals, F / E / S on every set, FP16-rounded weights too
    std::vector<double> zero_e0(zs.size(), 0.0);
    auto stage = [&](const std::string& label) {
        std::vector<double> Ep;
        auto e0fit = [&]() {
            evaluate(m, dtr, zero_e0, &Ep);
            std::vector<Frame> res;
            std::vector<const Frame*> rp;
            for (int f = 0; f < dtr.nf; ++f) {
                if (dtr.w_h[f] < 0.99) continue;
                Frame q;
                q.n = tr[f].n; q.sp = tr[f].sp; q.E = dtr.Eraw[f] - Ep[f];
                res.push_back(q);
            }
            for (auto& q : res) rp.push_back(&q);
            return fit_e0_minnorm(rp, (int)zs.size());
        };
        auto line = [&](const std::string& tag) {
            const std::vector<double> e0 = e0fit();
            const Metrics t = evaluate(m, dtr, e0);
            std::printf("  polish stage %-22s %-4s train F %.3f E %.3f S %.4f", label.c_str(), tag.c_str(), t.f_rmse, t.e_rmse, t.s_rmse);
            for (size_t k = 0; k < dsets.size(); ++k) {
                const Metrics r = evaluate(m, *dsets[k], e0);
                std::printf(" | %s F %.3f E %.3f S %.4f", sets[k].first.c_str(), r.f_rmse, r.e_rmse, r.s_rmse);
            }
            std::printf("\n");
        };
        line("fp32");
#ifndef LOUPT_F64
        if (o.round16) {
            std::vector<T> hp0, his, his2;
            m.p.down(hp0, n);
            m.istd.down(his, m.D.Din);
            if (m.D.D2f) m.istd2.down(his2, m.D.D2f);
            std::vector<T> hr = hp0;
            for (size_t si = 0; si < m.slots.size(); ++si) {
                const auto& s = m.slots[si];
                if (!s.soap) continue;
                for (int rr = 0; rr < s.rows; ++rr)
                    for (int c = 0; c < s.cols; ++c) {
                        T sc = (T)1;
                        if ((int)si == m.iW1) sc = his[c];
                        if ((int)si == m.iW3 && c >= o.H) sc = his2[c - o.H];
                        T& x = hr[s.off + (size_t)rr * s.cols + c];
                        if (std::fabs((double)x * (double)sc) > 32768.0) x = __half2float(__float2half_rn(x));
                        else x = __half2float(__float2half_rn(x * sc)) / sc;
                    }
            }
            CK(cudaMemcpy(m.p.p, hr.data(), n * sizeof(T), cudaMemcpyHostToDevice));
            line("r16");
            CK(cudaMemcpy(m.p.p, hp0.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        }
        if (o.softnorm == 0 && !o.pblock) {  // --q16's deployed form: rounded matrices + rounded fold products (C1 Wp^T, C1 Wv^T)
            std::vector<T> hp0;
            m.p.down(hp0, n);
            m.q16_round();
            m.q16_fold();
            line("q16");
            m.q16D = false;
            CK(cudaMemcpy(m.p.p, hp0.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        }
#endif
        std::fflush(stdout);
    };
    auto validF = [&]() { return iva >= 0 ? evaluate(m, *dsets[iva], zero_e0).f_rmse : 0.0; };
    std::vector<double> x(n);
    {
        std::vector<T> h;
        m.p.down(h, n);
        for (long i = 0; i < n; ++i) x[i] = (double)h[i];
    }
    std::vector<double> r;
    resid(r);
    double L = dot(r, r);
    std::printf("  polish-mode %s: %ld params, %ld residuals (%ld E, %ld F, %ld S), tail loss %.6g\n", o.polish_mode.c_str(), n, nr, nE, nF,
                nS, L);
    stage("loaded");
    // --lm-check K: adjoint tests u . (J v) [central differences] against (J^T u) . v, one random v per slot and K dense
    if (o.lm_check > 0) {
        std::mt19937_64 rg(12345);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> u(nr), v(n), jv, jtu;
        for (auto& q : u) q = nd(rg);
        if (const char* ub = std::getenv("LOUPT_LM_CHECK_BLOCK")) {  // E, F or S: u on that residual block only
            const std::string b(ub);
            for (long i = 0; i < nr; ++i) {
                const char blk = i < nE ? 'E' : (i < nE + nF ? 'F' : 'S');
                if (b.find(blk) == std::string::npos) u[i] = 0.0;
            }
        }
        JT(u, jtu);
        double worst = 0.0;
        auto test = [&](const std::string& nm) {
            mask(v);
            Jv(x, v, jv);
            const double a = dot(u, jv), b = dot(jtu, v);
            const double rel = std::fabs(a - b) / std::max(std::max(std::fabs(a), std::fabs(b)), 1e-300);
            worst = std::max(worst, rel);
            std::printf("  lm-check %-12s u.Jv %+.10e  JTu.v %+.10e  rel %.2e\n", nm.c_str(), a, b, rel);
        };
        for (size_t si = 0; si < m.slots.size(); ++si) {
            std::fill(v.begin(), v.end(), 0.0);
            for (long i = 0; i < m.slots[si].n; ++i) v[m.slots[si].off + i] = nd(rg);
            test(m.slots[si].name);
        }
        for (int k = 0; k < o.lm_check; ++k) {
            for (auto& q : v) q = nd(rg);
            test("dense" + std::to_string(k));
        }
        std::printf("  lm-check: worst rel %.2e over %zu slot and %d dense directions\n", worst, m.slots.size(), o.lm_check);
    }
    if (o.polish_mode == "readout" || o.polish_mode == "both") {
        const auto t1 = Clock::now();
        std::vector<long> lin;
        std::vector<char> frozen(n, 0);
        for (int si : m.masked) for (long i = 0; i < m.slots[si].n; ++i) frozen[m.slots[si].off + i] = 1;
        for (const auto& q : m.masked_rows) for (long i = 0; i < q.second; ++i) frozen[q.first + i] = 1;
        for (int si : {m.iu, m.iu2, m.iu2lin, m.iWt}) {
            if (si < 0) continue;
            for (long i = 0; i < m.slots[si].n; ++i)
                if (!frozen[m.slots[si].off + i]) lin.push_back(m.slots[si].off + i);
        }
        const int nl = (int)lin.size();
        std::vector<double> A((size_t)nr * nl), rq;
        for (int j = 0; j < nl; ++j) {
            const double h = 1.0 + std::fabs(x[lin[j]]);
            xp_ = x;
            xp_[lin[j]] += h;
            upx(xp_);
            resid(rq);
            for (long i = 0; i < nr; ++i) A[(size_t)i * nl + j] = (rq[i] - r[i]) / h;
        }
        std::vector<double> N((size_t)nl * nl, 0.0), b(nl, 0.0);
        for (long i = 0; i < nr; ++i) {
            const double* ai = &A[(size_t)i * nl];
            if (r[i] == 0.0 && ai[0] == 0.0) {
                bool z = true;
                for (int j = 0; j < nl && z; ++j) z = ai[j] == 0.0;
                if (z) continue;
            }
            for (int j = 0; j < nl; ++j) {
                b[j] -= ai[j] * r[i];
                const double aij = ai[j];
                if (aij == 0.0) continue;
                double* nj = &N[(size_t)j * nl];
                for (int k = 0; k <= j; ++k) nj[k] += aij * ai[k];
            }
        }
        double trN = 0.0;
        for (int j = 0; j < nl; ++j) trN += N[(size_t)j * nl + j];
        for (int j = 0; j < nl; ++j) for (int k = j + 1; k < nl; ++k) N[(size_t)j * nl + k] = N[(size_t)k * nl + j];
        const double mu = 1e-10 * trN / std::max(1, nl);
        for (int j = 0; j < nl; ++j) N[(size_t)j * nl + j] += mu;
        std::vector<double> d = b;
        if (!chol_solve(N, d, nl)) {
            std::printf("  readout: normal matrix not positive definite; skipped\n");
            upx(x);
        } else {
            double Lp = 0.0;  // the linear model's loss at the solution
            for (long i = 0; i < nr; ++i) {
                double t = r[i];
                const double* ai = &A[(size_t)i * nl];
                for (int j = 0; j < nl; ++j) t += ai[j] * d[j];
                Lp += t * t;
            }
            std::vector<double> xn = x;
            for (int j = 0; j < nl; ++j) xn[lin[j]] += d[j];
            upx(xn);
            std::vector<double> rn;
            resid(rn);
            const double Ln = dot(rn, rn);
            double dn = 0.0, xl = 0.0;
            for (int j = 0; j < nl; ++j) { dn += d[j] * d[j]; xl += x[lin[j]] * x[lin[j]]; }
            std::printf("  readout: %d linear head weights (u%s%s), solve %.1f s; tail loss %.6g -> %.6g (linear prediction %.6g); "
                        "|dw| / |w| %.3g\n",
                        nl, m.iu2 >= 0 ? ", u2" : "", m.iWt >= 0 ? ", Wt" : "", secs(t1), L, Ln, Lp, std::sqrt(dn / std::max(xl, 1e-300)));
            if (Ln <= L) { x = xn; r = rn; L = Ln; }
            else { std::printf("  readout: loss rose; kept the loaded head\n"); upx(x); }
            stage("readout");
        }
    }
    if (o.polish_mode == "lm" || o.polish_mode == "both") {
        const auto t1 = Clock::now();
        std::vector<double> g, D(n, 0.0), z(n), jz, hz;
        JT(r, g);
        // Marquardt scaling: Hutchinson estimate of diag(J^T J) with Rademacher probes
        std::mt19937_64 rg(777);
        const int nh = std::max(1, o.lm_hutch);
        for (int s = 0; s < nh; ++s) {
            for (auto& q : z) q = (rg() & 1) ? 1.0 : -1.0;
            mask(z);
            Jv(x, z, jz);
            JT(jz, hz);
            for (long i = 0; i < n; ++i) D[i] += z[i] * hz[i] / nh;
        }
        double dm = 0.0;
        long nd_ = 0;
        for (long i = 0; i < n; ++i) { D[i] = std::fabs(D[i]); if (D[i] > 0.0) { dm += D[i]; ++nd_; } }
        dm /= std::max(1L, nd_);
        for (long i = 0; i < n; ++i) D[i] = std::max(D[i], 1e-4 * dm);
        mask(D);
        double lam = 1e-3, nu = 2.0;
        double best_v = validF(), L_best = L;
        std::vector<double> x_best = x;
        int it = 0, since_best = 0, n_acc = 0;
        std::printf("  lm: start tail loss %.6g, valid F %.3f, |g| %.3g, diag mean %.3g (%d probes, %.1f s)\n", L, best_v,
                    std::sqrt(dot(g, g)), dm, nh, secs(t1));
        std::vector<double> dl(n), res(n), zz(n), pp(n), Ap(n), jp, hp, xn, rn;
        for (; it < o.lm_iters; ++it) {
            // PCG on (J^T J + lam D) dl = -g
            std::fill(dl.begin(), dl.end(), 0.0);
            for (long i = 0; i < n; ++i) res[i] = -g[i];
            for (long i = 0; i < n; ++i) zz[i] = D[i] > 0.0 ? res[i] / ((1.0 + lam) * D[i]) : 0.0;
            pp = zz;
            double rz = dot(res, zz);
            const double r0 = std::sqrt(dot(res, res));
            int k = 0;
            for (; k < o.lm_cg; ++k) {
                Jv(x, pp, jp);
                JT(jp, hp);
                for (long i = 0; i < n; ++i) Ap[i] = hp[i] + lam * D[i] * pp[i];
                const double pAp = dot(pp, Ap);
                if (!(pAp > 0.0)) break;
                const double al = rz / pAp;
                for (long i = 0; i < n; ++i) { dl[i] += al * pp[i]; res[i] -= al * Ap[i]; }
                if (std::sqrt(dot(res, res)) < 1e-3 * r0) { ++k; break; }
                for (long i = 0; i < n; ++i) zz[i] = D[i] > 0.0 ? res[i] / ((1.0 + lam) * D[i]) : 0.0;
                const double rzn = dot(res, zz);
                const double be = rzn / rz;
                rz = rzn;
                for (long i = 0; i < n; ++i) pp[i] = zz[i] + be * pp[i];
            }
            // A dl = -g - res; dl . (J^T J) dl = dl . A dl - lam dl . D dl
            double dAd = 0.0, dDd = 0.0, dg = 0.0;
            for (long i = 0; i < n; ++i) {
                dAd += dl[i] * (-g[i] - res[i]);
                dDd += dl[i] * D[i] * dl[i];
                dg += dl[i] * g[i];
            }
            const double pred = -(2.0 * dg + dAd - lam * dDd);
            xn = x;
            for (long i = 0; i < n; ++i) xn[i] += dl[i];
            upx(xn);
            resid(rn);
            const double Ln = dot(rn, rn);
            const double rho = pred > 0.0 ? (L - Ln) / pred : -1.0;
            const bool acc = std::isfinite(Ln) && Ln < L && rho > 0.0;
            if (acc) {
                const double Lold = L;
                x = xn; r = rn; L = Ln;
                JT(r, g);
                const double t = 2.0 * rho - 1.0;
                lam *= std::max(1.0 / 3.0, 1.0 - t * t * t);
                nu = 2.0;
                ++n_acc;
                (void)Lold;
            } else {
                upx(x);
                lam *= nu;
                nu *= 2.0;
            }
            const double vF = validF();
            if (acc && vF < best_v) { best_v = vF; x_best = x; L_best = L; since_best = 0; }
            else ++since_best;
            const double tF = evaluate(m, dtr, zero_e0).f_rmse;
            std::printf("    lm %3d | %6.1f s | cg %2d | %s rho %+.3f lam %.3g | tail loss %.6g | train F %.3f valid F %.3f\n", it + 1,
                        secs(t1), k, acc ? "acc" : "rej", rho, lam, L, tF, vF);
            std::fflush(stdout);
            if (lam > 1e12 || since_best >= 10) break;
        }
        std::printf("  lm: %d iterations (%d accepted), %ld residual passes, %ld reverse passes, %.1f s; tail loss %.6g (best-valid %.6g)\n",
                    std::min(it + 1, o.lm_iters), n_acc, npred, njt, secs(t1), L, L_best);
        stage("lm last");
        x = x_best;
        upx(x);
        stage("lm best-valid");
    }
    CK(cudaMemcpy(m.ema.p, m.p.p, n * sizeof(T), cudaMemcpyDeviceToDevice));
    std::printf("  polish-mode done in %.1f s\n", secs(tp));
}

// ----------------------------------------------------------------------------------------- MD stability (--md-init)
// Langevin blocks from fresh Maxwell-Boltzmann velocities on frame --md-frame of --md-init (repeated --md-rep), with the
// --load weights, as tools/fasttiers/ftbench.py blocks: BAOAB, friction --md-friction per fs, edges rebuilt every step.
// A block is blown when the energy, a force or the temperature turns non-finite or T exceeds --md-tmax times the set
// temperature (checked every --md-check fs; the onset is the end of the check interval it shows in). --md-ramp T1:
// the set temperature rises linearly from --md-temp to T1 over each block, so the onset temperature is a label.
// --train only gives the species order the checkpoint was trained with.
static int run_md(const Opts& o) {
    if (o.load.empty()) die("--md-init needs --load");
    std::vector<int> zs;
    {
        auto all = load_extxyz(o.train);
        std::set<int> zset;
        for (auto& f : all) for (int z : f.Z) zset.insert(z);
        zs.assign(zset.begin(), zset.end());
    }
    std::vector<Frame> one(1);
    {
        auto init = load_extxyz(o.md_init);
        if (o.md_frame < 0 || o.md_frame >= (int)init.size()) die("--md-frame out of range for", o.md_init);
        one[0] = init[o.md_frame];
    }
    for (int z : one[0].Z)
        if (!std::binary_search(zs.begin(), zs.end(), z)) die("--md-init has a species the --train set lacks:", o.md_init);
    assign_species(one, zs);
    int rep[3] = {1, 1, 1};
    if (std::sscanf(o.md_rep.c_str(), "%d,%d,%d", &rep[0], &rep[1], &rep[2]) != 3 || rep[0] < 1 || rep[1] < 1 || rep[2] < 1)
        die("--md-rep takes nx,ny,nz", o.md_rep);
    if (rep[0] * rep[1] * rep[2] > 1) {
        const EdgeList L0 = build_edges(one[0], o.rc);
        Frame g;
        EdgeList G;
        replicate(one[0], L0, rep, g, G);
        for (int k = 0; k < 3; ++k) g.pbc[k] = one[0].pbc[k];
        one[0] = g;
    }
    Frame& fr = one[0];
    fr.has_mol = false; fr.has_ei = false; fr.has_S = false; fr.has_F = false; fr.has_E = false; fr.w = 1.0;
    const int n = fr.n;
    const ZblCfg zc = make_zbl(o, zs);
    std::vector<double> e0(zs.size(), 0.0);
    Model<T> m;
    m.setup_dims(o, zs);
    m.init_params(o.seed);
    m.scale = (T)1;
    m.dup = 1;
    Dataset<T> ds;
    std::vector<EdgeList> pre(1);
    pre[0] = build_edges(fr, o.rc);
    build_dataset(ds, one, o, zc, e0, &pre);
    m.compute_G(ds);
    calibrate(m, ds);
    load_checkpoint(m, o, zs);
    const double conv = 9.648533212e-3, kB = 8.617333262e-5;  // eV/amu -> A^2/fs^2; eV/K
    std::vector<double> mass(n), x(3 * (size_t)n), v(3 * (size_t)n), F(3 * (size_t)n);
    for (int a = 0; a < n; ++a) mass[a] = kMass[fr.Z[a]];
    const std::vector<double> x0 = fr.pos;
    std::vector<T> hE, hF;
    double rmin = 0.0;
    auto force = [&](double& E) -> bool {  // F, E and rmin (shortest edge) at fr.pos
        pre[0] = build_edges(fr, o.rc);
        rmin = 1e30;
        for (size_t e = 0; e < pre[0].rcv.size(); ++e) {
            const double* d = &pre[0].vec[3 * e];
            rmin = std::min(rmin, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
        }
        build_dataset(ds, one, o, zc, e0, &pre);
        m.compute_G(ds);
        int z0 = 0;
        m.load_batch(ds, m.make_seg(ds, &z0, 1));
        m.forward();
        m.reverse_forces();
        m.Eg.down(hE, 1);
        m.F.down(hF, 3 * (size_t)n);
        E = (double)hE[0];
        bool ok = std::isfinite(E);
        for (size_t k = 0; k < F.size(); ++k) { F[k] = (double)hF[k]; ok = ok && std::isfinite(F[k]); }
        return ok;
    };
    auto temperature = [&]() {
        double s = 0.0;
        for (int a = 0; a < n; ++a)
            for (int k = 0; k < 3; ++k) s += mass[a] * v[3 * a + k] * v[3 * a + k];
        return s / conv / (3.0 * n * kB);
    };
    const double dt = o.md_dt, c1 = std::exp(-o.md_friction * dt), c2 = std::sqrt(1.0 - c1 * c1);
    const int ch = std::max(1, (int)std::lround(o.md_check / dt));
    const int nch = std::max(1, (int)std::lround(o.md_ps * 1000.0 / dt) / ch);
    const double T1 = o.md_ramp > 0.0 ? o.md_ramp : o.md_temp;
    auto tset = [&](long step) { return o.md_temp + (T1 - o.md_temp) * (double)step / (double)(nch * ch); };
    std::printf("md: %d atoms (%d x %d x %d of frame %d), rc %.2f, T %.0f -> %.0f K, dt %.2f fs, %d blocks of %.2f ps, friction %.4f/fs, "
                "blown at T > %.1f T_set (checked every %d steps)\n",
                n, rep[0], rep[1], rep[2], o.md_frame, o.rc, o.md_temp, T1, dt, o.md_blocks, nch * ch * dt / 1000.0, o.md_friction,
                o.md_tmax, ch);
    std::vector<long> onsets;
    std::vector<double> onsetT;
    int blown = 0;
    long steps = 0;
    double rmin_all = 1e30, fmax_all = 0.0, tsum = 0.0, tsum_n = 0.0;
    FILE* fp_dump = nullptr;
    if (!o.md_dump.empty()) {
        fp_dump = std::fopen(o.md_dump.c_str(), "w");
        if (!fp_dump) die("cannot open --md-dump", o.md_dump);
    }
    auto z_sym = [](int z) -> const char* {
        switch (z) { case 1: return "H"; case 6: return "C"; case 7: return "N"; case 8: return "O"; case 22: return "Ti"; case 38: return "Sr"; default: return "X"; }
    };
    const auto t0 = Clock::now();
    for (int b = 0; b < o.md_blocks; ++b) {
        std::mt19937_64 rng(1000003ull * (unsigned long long)o.md_seed + 7919ull * (unsigned long long)b + 17ull);
        std::normal_distribution<double> nd(0.0, 1.0);
        fr.pos = x0;
        for (int a = 0; a < n; ++a) {
            const double s = std::sqrt(kB * o.md_temp / mass[a] * conv);
            for (int k = 0; k < 3; ++k) v[3 * a + k] = s * nd(rng);
        }
        double E = 0.0;
        bool ok = force(E);
        long bad = -1;
        double Tbad = 0.0, Tnow = temperature(), rmin_b = rmin, fmax_b = 0.0;
        for (int c = 0; c < nch && bad < 0; ++c) {
            for (int s = 0; s < ch; ++s) {
                const long step = (long)c * ch + s;
                const double Ts = tset(step + 1);
                for (int a = 0; a < n; ++a) {
                    const double am = conv / mass[a], sg = c2 * std::sqrt(kB * Ts / mass[a] * conv);
                    for (int k = 0; k < 3; ++k) {
                        const size_t q = 3 * (size_t)a + k;
                        v[q] += 0.5 * dt * F[q] * am;
                        fr.pos[q] += 0.5 * dt * v[q];
                        v[q] = c1 * v[q] + sg * nd(rng);
                        fr.pos[q] += 0.5 * dt * v[q];
                    }
                }
                ok = force(E);
                for (int a = 0; a < n; ++a) {
                    const double am = conv / mass[a];
                    for (int k = 0; k < 3; ++k) v[3 * (size_t)a + k] += 0.5 * dt * F[3 * (size_t)a + k] * am;
                }
                ++steps;
                if (!ok) break;
                rmin_b = std::min(rmin_b, rmin);
                for (double f : F) fmax_b = std::max(fmax_b, std::fabs(f));
                if (fp_dump && (steps % o.md_dump_every == 0)) {
                    std::fprintf(fp_dump, "%d\nLattice=\"%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\" Properties=species:S:1:pos:R:3:REF_forces:R:3 energy=%.8f REF_energy=%.8f pbc=\"T T T\" regime=dagger\n",
                                 n, fr.cell[0], fr.cell[1], fr.cell[2], fr.cell[3], fr.cell[4], fr.cell[5], fr.cell[6], fr.cell[7], fr.cell[8], E, E);
                    for (int a = 0; a < n; ++a)
                        std::fprintf(fp_dump, "%s %.8f %.8f %.8f %.8f %.8f %.8f\n", z_sym(fr.Z[a]),
                                     fr.pos[3*a+0], fr.pos[3*a+1], fr.pos[3*a+2], F[3*a+0], F[3*a+1], F[3*a+2]);
                }
            }
            Tnow = temperature();
            const double Ts = tset((long)(c + 1) * ch);
            if (!ok || !std::isfinite(E) || !std::isfinite(Tnow) || Tnow > o.md_tmax * Ts) { bad = (long)(c + 1) * ch; Tbad = Ts; }
            else { tsum += Tnow / Ts; tsum_n += 1.0; }
        }
        rmin_all = std::min(rmin_all, rmin_b);
        fmax_all = std::max(fmax_all, fmax_b);
        if (bad >= 0) { ++blown; onsets.push_back(bad); onsetT.push_back(Tbad); }
        std::printf("  block %d: %s; rmin %.3f A, max |F| %.2f eV/A, T end %.0f K; %.1f s\n", b,
                    bad >= 0 ? ("blown at " + std::to_string(bad * dt) + " fs (T_set " + std::to_string((int)Tbad) + " K)").c_str() : "ok",
                    rmin_b, fmax_b, Tnow, secs(t0));
        std::fflush(stdout);
    }
    if (fp_dump) std::fclose(fp_dump);
    std::printf("RESULT_MD {\"load\": \"%s\", \"init\": \"%s\", \"frame\": %d, \"rep\": \"%s\", \"N\": %d, \"T0\": %.1f, \"T1\": %.1f, "
                "\"dt\": %.3f, \"ps\": %.3f, \"blocks\": %d, \"steps_per_block\": %d, \"check\": %d, \"blown\": %d, \"onsets\": [",
                o.load.c_str(), o.md_init.c_str(), o.md_frame, o.md_rep.c_str(), n, o.md_temp, T1, dt, nch * ch * dt / 1000.0, o.md_blocks,
                nch * ch, ch, blown);
    for (size_t k = 0; k < onsets.size(); ++k) std::printf("%s%ld", k ? ", " : "", onsets[k]);
    std::printf("], \"onset_T\": [");
    for (size_t k = 0; k < onsetT.size(); ++k) std::printf("%s%.1f", k ? ", " : "", onsetT[k]);
    std::printf("], \"rmin\": %.4f, \"fmax\": %.4f, \"T_ratio_mean\": %.4f, \"steps\": %ld, \"wall_s\": %.1f}\n", rmin_all, fmax_all,
                tsum_n > 0 ? tsum / tsum_n : 0.0, steps, secs(t0));
    return 0;
}

int main(int argc, char** argv) {
    Opts o = parse(argc, argv);
    if (o.train.empty()) die("--train is required");
    if (!o.load.empty()) apply_checkpoint_opts(o);
    if (o.gradcheck) return run_gradcheck(o);
    if (!o.md_init.empty()) return run_md(o);
    const bool wsb = std::getenv("LOUPT_WS") && std::atoi(std::getenv("LOUPT_WS")) != 0;
    const bool v16b = wsb || (o.var == 3 && (o.C == 16 || o.C == 8));  // (C 8: width diets) V16 (loupt_tc_v16.cuh) or WS (loupt_ws.cuh)
    if (!o.bench.empty() && (o.ron > 0.0 || (o.ron2 > 0.0 && !v16b)))
        die("--bench: the fused engines have no flat-top switch yet (V16: on layer 2 only)");
    if (!o.bench.empty() && o.b2v_terms != "dtlg" && !(o.b2v_terms == "tl" && std::getenv("LOUPT_WS") && std::atoi(std::getenv("LOUPT_WS")) != 0))
        die("--bench: the fused engines have no --b2v-terms yet");
    if (!o.bench.empty() && o.rc_ang > 0.0 && !(std::getenv("LOUPT_V16_SHELL") && std::atoi(std::getenv("LOUPT_V16_SHELL")) != 0))
        die("--bench: the fused engines have no --rc-ang yet (V16: LOUPT_V16_SHELL=1, the A4 shell)");
    if (!o.bench.empty() && o.l0cs && !v16b) die("--bench: of the fused engines only V16 has --l0-cs");
    if (!o.bench.empty() && o.l0dir && !wsb) die("--bench: the fused engines have no --l0-dir yet");
    if (!o.bench.empty() && o.l0quad && !wsb) die("--bench: the fused engines have no --l0-quad yet");
    if (!o.bench.empty() && o.l0vec && !wsb) die("--bench: the fused engines have no --l0-vec yet");
    if (!o.bench.empty() && o.l0mlp && !wsb) die("--bench: the fused engines have no --l0-mlp yet");
    if (!o.bench.empty() && o.l0sweepb && !wsb) die("--bench: the fused engines have no --l0-sweepb yet");
    if (!o.bench.empty() && o.qk_dim > 0) die("--bench: the fused engines have no --qk-dim yet");
    if (!o.bench.empty() && o.b2v_bilin > 0) die("--bench: the fused engines have no --b2v-bilin yet");
    if (!o.bench.empty() && ((o.l2_rv > 0 || o.l2_rq > 0 || o.l2_skip > 0 || o.l1_eqgate > 0 || o.b2r_efg > 0 || o.b2r_t3 > 0) && !wsb)) die("--bench: the fused engines have no --l2-rv/--l2-rq/--l2-skip/--l1-eqgate/--b2r-efg/--b2r-t3 yet");
    if (!o.bench.empty() && (o.b2r_dq > 0 || o.b2r_vr > 0) && !wsb) die("--bench: the fused engines have no --b2r-dq/--b2r-vr yet");
    if (!o.bench.empty() && (o.b2r_sp > 0 || o.b2r_x > 0 || o.Cq > 0) && !wsb) die("--bench: the fused engines have no --b2r-sp/--b2r-x/--Cq yet");
    if (!o.bench.empty() && ((o.b2r_rband > 0.0 && !wsb) || (o.b2r_rband > 0.0 && !o.b2r_far_quiet_z.empty()) || (o.b2r_iter > 1 && !wsb)))
        die("--bench: FMR-3 banded/relay B2-R requires LOUPT_WS=1 without --b2r-far-quiet-z");
    if (!o.bench.empty() && o.l0 && !(v16b && ((o.l0c >= 1 && !o.l0dip) || (wsb && o.l0sweepb && o.l0c == -1 && !o.l0dip))))
        die("--bench: the fused engines have no layer 0 (--l0) yet (V16: --l0-c with --l0-dip 0)");
    if (!o.bench.empty() && !o.hub.empty()) die("--bench: the fused engines have no HubNet (--hub) yet");
    if (!o.bench.empty() && !o.k3g.empty() && o.k3g != "123:8/ppp" && o.k3g != "123:8/ppp,233:8/ppq")
        die("--bench: of the --k3g paths the fused engines run 123:8/ppp and 123:8/ppp,233:8/ppq only (lmax 3, --k3-paths 3)");
    if (o.q16 >= 0.0 && (o.softnorm != 0 || o.pblock || o.polish > 0)) die("--q16 needs --softnorm 0, no --pblock, no --polish");
    if (o.q16 >= 0.0 && !o.polish_mode.empty()) die("--polish-mode: drop --q16 (a --load model keeps its rounded weights)");
    if (!o.bench.empty()) return run_bench(o);
    const auto t0 = Clock::now();
    auto tr_all = load_extxyz(o.train);
    std::set<int> zset;
    for (auto& f : tr_all) for (int z : f.Z) zset.insert(z);
    std::vector<int> zs(zset.begin(), zset.end());
    auto tr = load_set(o.train, zs, o);
    if (o.max_train > 0 && (int)tr.size() > o.max_train) tr.resize(o.max_train);
    std::vector<std::pair<std::string, std::vector<Frame>>> sets;
    if (!o.valid.empty()) sets.emplace_back("valid", load_set(o.valid, zs, o));
    if (!o.test.empty()) sets.emplace_back("test", load_set(o.test, zs, o));
    for (auto& e : o.extra) sets.emplace_back(e.first, load_set(e.second, zs, o));
    // scale frames, E0, force RMS, molecular scales
    std::vector<const Frame*> sc;
    for (auto& f : tr)
        if (std::find(o.scale_excl.begin(), o.scale_excl.end(), f.regime) == o.scale_excl.end()) sc.push_back(&f);
    const std::vector<double> e0p = fit_e0_minnorm(sc, (int)zs.size());
    double f2 = 0, nf2 = 0, mol_a = 0, mol_n = 0, mol_t = 0, ca = 0, cn = 0, ct = 0;
    for (const Frame* f : sc)
        for (double x : f->F) { f2 += x * x; nf2 += 1; }
    for (const Frame& fr : tr) {  // molecular scales over every training frame (loupgym ReferenceScales)
        const Frame* f = &fr;
        if (o.mol_loss > 0 && f->has_mol) {
            std::vector<double> arms;
            std::vector<int> ml;
            int nm = 0;
            mol_arms(*f, arms, ml, nm);
            std::vector<double> net(3 * (size_t)nm, 0.0), trq(3 * (size_t)nm, 0.0);
            for (int a = 0; a < f->n; ++a) {
                const double* F = &f->F[3 * a];
                const double* r = &arms[3 * a];
                const int mm = ml[a];
                for (int k = 0; k < 3; ++k) net[3 * mm + k] += F[k];
                trq[3 * mm] += r[1] * F[2] - r[2] * F[1];
                trq[3 * mm + 1] += r[2] * F[0] - r[0] * F[2];
                trq[3 * mm + 2] += r[0] * F[1] - r[1] * F[0];
                for (int k = 0; k < 3; ++k) { mol_a += F[k] * F[k]; ca += 1; }
            }
            for (double x : net) { mol_n += x * x; cn += 1; }
            for (double x : trq) { mol_t += x * x; ct += 1; }
        }
    }
    const double rms_f = std::sqrt(f2 / std::max(1.0, nf2));
    double net_s = 0, trq_s = 0;
    if (o.mol_loss > 0 && cn > 0) { net_s = (mol_a / ca) / (mol_n / cn); trq_s = (mol_a / ca) / (mol_t / ct); }
    const ZblCfg zc = make_zbl(o, zs);
    std::printf("loupt %s: %zu train frames (%zu scale), species", o.name.c_str(), tr.size(), sc.size());
    for (int z : zs) std::printf(" %d", z);
    std::printf(", rms_f %.4f, e0", rms_f);
    for (double e : e0p) std::printf(" %.4f", e);
    std::printf(", mol scales %.4g %.4g\n", net_s, trq_s);
    Model<T> m;
    m.setup_dims(o, zs);
    m.init_params(o.seed);
    m.scale = (T)rms_f;
    Dataset<T> dtr;
    build_dataset(dtr, tr, o, zc, e0p);
    std::vector<std::unique_ptr<Dataset<T>>> dsets;
    for (auto& s : sets) {
        dsets.emplace_back(new Dataset<T>());
        build_dataset(*dsets.back(), s.second, o, zc, e0p);
    }
    m.compute_G(dtr);
    for (auto& d : dsets) m.compute_G(*d);
    calibrate(m, dtr);
    std::vector<double> e0c;
    if (!o.load.empty()) {
        // training, --polish and the reports reference the energies to e0 (Eref = E - sum e0) and fit e0 again at the
        // end: the loaded model's own e0 goes into the references instead of the model, so it is not counted twice
        load_checkpoint(m, o, zs, &e0c);
        if (!e0c.empty()) {
            m.e0z.zero(zs.size(), m.st);
            set_eref(dtr, e0c);
            for (auto& d : dsets) set_eref(*d, e0c);
        }
    }
    std::printf("  model: rc %.2f nb %d lmax %d C %d K2 %d K3 %d H %d pblock %d(R%d) layer2 %s (Cm %d Cv %d H2 %d); params %ld; avg edges/atom %.2f; "
                "sigma0 %.4g; prep %.1f s\n",
                o.rc, o.nb, o.L, o.C, o.K2, m.D.K3, o.H, o.pblock, o.pR,
                o.var == 1 ? "S" : (o.var == 2 ? "E" : (o.var == 3 ? "V" : (o.var == 4 ? "T" : (o.var == 5 ? "P" : (o.var == 6 ? "Q" : (o.var == 7 ? "R" : "none")))))), o.Cm, o.Cv, o.H2, m.ntot,
                (double)dtr.Ne / dtr.Na, (double)m.sigma0, secs(t0));
    // optimizer, as the FastLR-SK driver (tools/dev/lrsk_experiments/lrsk_full_trainer.py)
    const int bs = o.bs;
    if (bs > kMaxB) die("--bs at most 32");
    if (o.soap_every <= 0) o.soap_every = std::max(4, std::min(16, 12 / std::max(1, bs / 2)));
    m.soap_b1 = m.soap_b2 = std::max(0.95, std::pow(0.995, bs));
    m.adam_b1 = std::max(0.85, std::pow(0.90, std::sqrt((double)bs)));
    m.adam_b2 = std::max(0.95, std::pow(0.99, bs));
    m.ema_dmax = std::max(0.94, std::pow(0.99, bs));
    if (o.ema > 0.0) {
        if (o.ema >= 1.0) die("--ema takes a decay in (0, 1)");
        m.ema_dmax = o.ema;
    }
    m.setup_opt(o.weight_decay, o.grad_clip, o.soap_every, o.soap_max_dim);
    const int Ntr = dtr.nf;
    const int spe = std::max(1, Ntr / bs);
    const double tail = std::max((double)(o.epochs - 10), std::floor(o.epochs * 0.85));
    auto lr_at = [&](double t) {
        const double pts[4][2] = {{0.0, o.lr_peak * 0.05}, {2.0, o.lr_peak}, {tail, o.lr_peak * 0.12}, {(double)o.epochs, o.lr_final}};
        if (t <= pts[0][0]) return pts[0][1];
        for (int k = 0; k < 3; ++k)
            if (t <= pts[k + 1][0]) return pts[k][1] + (pts[k + 1][1] - pts[k][1]) * (t - pts[k][0]) / std::max(pts[k + 1][0] - pts[k][0], 1e-12);
        return pts[3][1];
    };
    std::mt19937_64 rng(o.seed);
    std::vector<int> perm(Ntr);
    // --phase-times: events around each phase of a step; sums in ms, host time of the batch set-up apart
    constexpr int kPh = 7;
    static const char* ph_name[kPh] = {"load", "forward", "reverse_forces", "loss", "tangent", "reverse_params", "opt"};
    cudaEvent_t pev[kPh + 1];
    double ph_ms[kPh] = {0, 0, 0, 0, 0, 0, 0}, ph_host = 0.0;
    long ph_n = 0;
    if (o.phase_times)
        for (auto& e : pev) CK(cudaEventCreate(&e));
    const auto tt = Clock::now();
    for (int ep = 0; ep < o.epochs; ++ep) {
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        m.loss_acc.zero(1, m.st);
        for (int s = 0; s < spe; ++s) {
            const double t = ep + (double)s / spe;
            typename Model<T>::LossW w{};
            if (t < tail) { w.we = 1.0; w.wf = 100.0; w.ws = o.w_stress; w.wm = o.mol_loss; }
            else { w.we = 4000.0; w.wf = 100.0; w.ws = dtr.has_S && o.w_stress > 0 ? std::max(o.w_stress, 30.0) : 0.0; w.wm = o.mol_loss * 0.5; }
            if (o.esched > 0) {  // --e-sched: geometric weights up to the tail (DeepTensorMoment, arXiv 2611.40243, eq. S46)
                const double p = std::min(1.0, t / std::max(1e-9, tail));
                auto geo = [p](double a, double b) { return std::pow(a, 1.0 - p) * std::pow(b, p); };
                if (o.esched == 1) { w.we = geo(1.0, 4000.0); w.wf = 100.0; }      // energy ramps smoothly, forces fixed
                else { w.we = geo(0.1, 4000.0); w.wf = geo(100.0, 30.0); }        // both move (the paper's shape)
            }
            if (!dtr.has_S) w.ws = 0;
            if (o.w_ei > 0 && dtr.has_ei) {
                const double u = t / std::max(1.0, (double)o.epochs);
                w.wei = u <= 0.5 ? o.w_ei : (u < 0.85 ? o.w_ei * (1.0 - (u - 0.5) / 0.35) : 0.0);
            }
            if (!dtr.has_mol) w.wm = 0;
            w.net_s = net_s; w.trq_s = trq_s;
            const bool q16a = o.q16 >= 0.0 && ep >= o.q16 * o.epochs;  // --q16: this step's passes on the rounded weights
            if (!o.phase_times) {
                m.load_batch(dtr, m.make_seg(dtr, perm.data() + s * bs, bs));
                m.g.zero(m.ntot, m.st);
                if (q16a) m.q16_apply();
                m.grads(w);
                if (q16a) m.q16_restore();
                m.opt_step(lr_at(t));
                continue;
            }
            const auto th = Clock::now();
            const auto seg = m.make_seg(dtr, perm.data() + s * bs, bs);
            ph_host += secs(th);
            CK(cudaEventRecord(pev[0], m.st));
            m.load_batch(dtr, seg);
            m.g.zero(m.ntot, m.st);
            if (q16a) m.q16_apply();
            CK(cudaEventRecord(pev[1], m.st));
            m.forward();
            CK(cudaEventRecord(pev[2], m.st));
            m.reverse_forces();
            CK(cudaEventRecord(pev[3], m.st));
            m.loss(w);
            CK(cudaEventRecord(pev[4], m.st));
            m.tangent();
            CK(cudaEventRecord(pev[5], m.st));
            m.reverse_params();
            CK(cudaEventRecord(pev[6], m.st));
            if (q16a) m.q16_restore();
            m.opt_step(lr_at(t));
            CK(cudaEventRecord(pev[7], m.st));
            CK(cudaEventSynchronize(pev[7]));
            for (int k = 0; k < kPh; ++k) {
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, pev[k], pev[k + 1]));
                ph_ms[k] += ms;
            }
            ++ph_n;
        }
        const int pe = o.print_every > 0 ? o.print_every : std::max(1, o.epochs / 12);
        if ((ep + 1) % pe == 0 || ep + 1 == o.epochs || ep == 0) {
            std::vector<double> l;
            m.loss_acc.down(l, 1);
            CK(cudaGetLastError());
            std::printf("    ep %4d/%d | %6.1f s | loss %.5f\n", ep + 1, o.epochs, secs(tt), l[0] / spe);
            std::fflush(stdout);
        }
    }
    CK(cudaStreamSynchronize(m.st));
    const double train_s = secs(tt);
    if (o.phase_times && ph_n > 0) {
        double tot = 0.0;
        for (double v : ph_ms) tot += v;
        std::printf("  phase times per step (ms, %ld steps):", ph_n);
        for (int k = 0; k < kPh; ++k) std::printf(" %s %.3f", ph_name[k], ph_ms[k] / ph_n);
        std::printf(" | GPU sum %.3f | host seg %.3f\n", tot / ph_n, 1e3 * ph_host / ph_n);
        for (auto& e : pev) CK(cudaEventDestroy(e));
    }
    // EMA weights, then E0 on the residuals of the calibration frames (regime weight 1)
    CK(cudaMemcpy(m.p.p, m.ema.p, m.ntot * sizeof(T), cudaMemcpyDeviceToDevice));
    if (o.q16 >= 0.0) {  // --q16: the deployed weights (the engine's rounding then changes nothing) and the fold corrections
        m.q16_round(); m.q16_fold();
        std::printf("--q16: final weights rounded (C1_0, W1, Wx, W3), fold corrections on\n");
    }
    if (o.polish > 0) {
        // --polish N: full-batch L-BFGS (two-loop recursion, memory --polish-m, Armijo backtracking) on the tail's loss
        // (we 4000, wf 100, ws max(w_stress, 30), no weight decay) from the EMA weights; masked slots and rows stay put
        const auto tp = Clock::now();
        typename Model<T>::LossW w{};
        w.we = 4000.0; w.wf = 100.0;
        w.ws = dtr.has_S && o.w_stress > 0 ? std::max(o.w_stress, 30.0) : 0.0;
        w.wm = dtr.has_mol ? o.mol_loss * 0.5 : 0.0;
        w.net_s = net_s; w.trq_s = trq_s;
        const long n = m.ntot;
        Buf<T> gacc;
        gacc.alloc(n);
        std::vector<int> all(Ntr);
        std::iota(all.begin(), all.end(), 0);
        const int nbat = (Ntr + bs - 1) / bs;
        long nev = 0;
        auto fg = [&](const std::vector<double>& x, std::vector<double>& gx) -> double {
            std::vector<T> hx(x.begin(), x.end());
            CK(cudaMemcpy(m.p.p, hx.data(), n * sizeof(T), cudaMemcpyHostToDevice));
            gacc.zero(n, m.st);
            m.loss_acc.zero(1, m.st);
            for (int b = 0; b < nbat; ++b) {
                const int nb = std::min(bs, Ntr - b * bs);
                m.load_batch(dtr, m.make_seg(dtr, all.data() + (size_t)b * bs, nb));
                m.g.zero(n, m.st);
                m.grads(w);
                k_axpy1<T><<<nblk(n), 256, 0, m.st>>>(n, m.g.p, gacc.p);
            }
            std::vector<T> hg;
            gacc.down(hg, n);
            std::vector<double> l;
            m.loss_acc.down(l, 1);
            gx.assign(n, 0.0);
            for (long i = 0; i < n; ++i) gx[i] = (double)hg[i] / nbat;
            for (int si : m.masked) for (long i = 0; i < m.slots[si].n; ++i) gx[m.slots[si].off + i] = 0.0;
            for (const auto& q : m.masked_rows) for (long i = 0; i < q.second; ++i) gx[q.first + i] = 0.0;
            ++nev;
            return l[0] / nbat;
        };
        auto dot = [&](const std::vector<double>& a, const std::vector<double>& b) {
            double r = 0.0;
            for (long i = 0; i < n; ++i) r += a[i] * b[i];
            return r;
        };
        std::vector<double> x(n), gx, xn, gn, d(n), q(n);
        {
            std::vector<T> h;
            m.p.down(h, n);
            for (long i = 0; i < n; ++i) x[i] = (double)h[i];
        }
        double f = fg(x, gx);
        const double f0 = f;
        std::vector<std::vector<double>> Sm, Ym;
        std::vector<double> rho;
        const int M = std::max(1, o.polish_m);
        int it = 0;
        double t = 0.0;
        for (; it < o.polish; ++it) {
            q = gx;
            std::vector<double> al(Sm.size());
            for (int k = (int)Sm.size() - 1; k >= 0; --k) {
                al[k] = rho[k] * dot(Sm[k], q);
                for (long i = 0; i < n; ++i) q[i] -= al[k] * Ym[k][i];
            }
            double gam;
            if (!Sm.empty()) gam = dot(Sm.back(), Ym.back()) / std::max(dot(Ym.back(), Ym.back()), 1e-300);
            else {  // first step: at most 1e-3 on any parameter
                double gmax = 0.0;
                for (long i = 0; i < n; ++i) gmax = std::max(gmax, std::fabs(gx[i]));
                gam = 1e-3 / std::max(gmax, 1e-300);
            }
            for (long i = 0; i < n; ++i) q[i] *= gam;
            for (int k = 0; k < (int)Sm.size(); ++k) {
                const double be = rho[k] * dot(Ym[k], q);
                for (long i = 0; i < n; ++i) q[i] += Sm[k][i] * (al[k] - be);
            }
            for (long i = 0; i < n; ++i) d[i] = -q[i];
            double gd = dot(gx, d);
            if (!(gd < 0.0)) {  // not a descent direction: restart from the scaled gradient
                Sm.clear(); Ym.clear(); rho.clear();
                double gmax = 0.0;
                for (long i = 0; i < n; ++i) gmax = std::max(gmax, std::fabs(gx[i]));
                for (long i = 0; i < n; ++i) d[i] = -gx[i] * 1e-3 / std::max(gmax, 1e-300);
                gd = dot(gx, d);
            }
            t = 1.0;
            bool ok = false;
            double fn = f;
            for (int ls = 0; ls < 14; ++ls) {
                xn = x;
                for (long i = 0; i < n; ++i) xn[i] += t * d[i];
                fn = fg(xn, gn);
                if (std::isfinite(fn) && fn <= f + 1e-4 * t * gd) { ok = true; break; }
                t *= 0.3;
            }
            if (!ok) { std::printf("  polish: no decrease along the L-BFGS direction at iteration %d; stopping\n", it); break; }
            std::vector<double> sv(n), yv(n);
            for (long i = 0; i < n; ++i) { sv[i] = xn[i] - x[i]; yv[i] = gn[i] - gx[i]; }
            const double sy = dot(sv, yv);
            if (sy > 1e-12 * std::sqrt(dot(sv, sv) * dot(yv, yv))) {
                Sm.push_back(sv); Ym.push_back(yv); rho.push_back(1.0 / sy);
                if ((int)Sm.size() > M) { Sm.erase(Sm.begin()); Ym.erase(Ym.begin()); rho.erase(rho.begin()); }
            }
            x.swap(xn); gx.swap(gn); f = fn;
            if ((it + 1) % 25 == 0 || it == 0)
                std::printf("    polish %4d/%d | %6.1f s | loss %.5f (step %.3g, %ld passes)\n", it + 1, o.polish, secs(tp), f, t, nev);
        }
        {
            std::vector<T> hx(x.begin(), x.end());
            CK(cudaMemcpy(m.p.p, hx.data(), n * sizeof(T), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(m.ema.p, m.p.p, n * sizeof(T), cudaMemcpyDeviceToDevice));
        }
        std::printf("  polish: %d L-BFGS iterations, %ld full passes, %.1f s; tail loss %.5f -> %.5f\n", it, nev, secs(tp), f0, f);
    }
    if (!o.polish_mode.empty()) run_polish_mode(m, o, dtr, tr, zs, sets, dsets);
    std::vector<double> zero_e0(zs.size(), 0.0), Ep;
    evaluate(m, dtr, zero_e0, &Ep);
    std::vector<Frame> resid;
    std::vector<const Frame*> rp;
    for (int f = 0; f < dtr.nf; ++f) {
        if (dtr.w_h[f] < 0.99) continue;
        Frame q;
        q.n = tr[f].n; q.sp = tr[f].sp; q.E = dtr.Eraw[f] - Ep[f];
        resid.push_back(q);
    }
    for (auto& q : resid) rp.push_back(&q);
    const std::vector<double> e0f = (o.epochs == 0 && !e0c.empty()) ? e0c : fit_e0_minnorm(rp, (int)zs.size());
    std::printf("  trained in %.1f s (%.3f s/epoch); e0", train_s, train_s / std::max(1, o.epochs));
    for (double e : e0f) std::printf(" %.5f", e);
    std::printf("\n");
    auto dump_eval_set = [&](const char* nm, const Dataset<T>& ds) {
        std::vector<double> Ep_s, Fp_s;
        const Metrics r = evaluate(m, ds, e0f, &Ep_s, &Fp_s);
        std::printf("  [%s] E=%.3f meV/atom F=%.3f meV/A (MAE %.3f) S=%.4f meV/A^3 frames %d\n", nm, r.e_rmse, r.f_rmse, r.f_mae,
                    r.s_rmse, r.nfr);
        if (!o.dump_pred.empty()) {
            const std::string p = o.dump_pred + "_" + nm + ".bin";
            FILE* fp = std::fopen(p.c_str(), "wb");
            if (!fp) die("cannot write --dump-pred", p);
            const int32_t nf32 = ds.nf, na32 = ds.Na;
            std::fwrite(&nf32, sizeof(int32_t), 1, fp);
            std::fwrite(&na32, sizeof(int32_t), 1, fp);
            std::vector<int32_t> navec(ds.nf);
            for (int f = 0; f < ds.nf; ++f) navec[f] = ds.na[f];
            std::fwrite(navec.data(), sizeof(int32_t), ds.nf, fp);
            std::fwrite(ds.Eraw.data(), sizeof(double), ds.nf, fp);
            std::fwrite(Ep_s.data(), sizeof(double), ds.nf, fp);
            std::fwrite(ds.Fraw.data(), sizeof(double), 3 * (size_t)ds.Na, fp);
            std::fwrite(Fp_s.data(), sizeof(double), 3 * (size_t)ds.Na, fp);
            std::fclose(fp);
            std::printf("  dumped predictions -> %s (%d frames, %d atoms)\n", p.c_str(), nf32, na32);
        }
        return r;
    };
    auto rep = [&](const char* nm, const Dataset<T>& d) {
        return dump_eval_set(nm, d);
    };
    rep("train", dtr);
    std::string js = "{\"name\": \"" + o.name + "\", \"train_s\": " + std::to_string(train_s) + ", \"params\": " + std::to_string(m.ntot);
    for (size_t k = 0; k < dsets.size(); ++k) {
        const Metrics r = rep(sets[k].first.c_str(), *dsets[k]);
        js += ", \"" + sets[k].first + "_F\": " + std::to_string(r.f_rmse) + ", \"" + sets[k].first + "_E\": " + std::to_string(r.e_rmse) +
              ", \"" + sets[k].first + "_S\": " + std::to_string(r.s_rmse);
    }
    // --round16: the same model with every weight matrix rounded to FP16 numbers, as the tensor-core kernels read
    // them with one product less (W1 as W1 istd, W3's layer-2 columns as W3 istd2); the checkpoint keeps the weights
#ifndef LOUPT_F64
    if (o.round16) {
        std::vector<T> hp0, his, his2;
        m.p.down(hp0, m.ntot);
        m.istd.down(his, m.D.Din);
        if (m.D.D2f) m.istd2.down(his2, m.D.D2f);
        std::vector<T> hr = hp0;
        int n_ovf = 0;
        // --r16-only name,name,...: round only these slots (diagnostics: which matrix a model is sensitive in)
        auto r16_listed = [&](const std::string& nm) {
            if (o.r16only.empty()) return true;
            const std::string l = "," + o.r16only + ",";
            return l.find("," + nm + ",") != std::string::npos;
        };
        if (!o.r16only.empty()) std::printf("  --round16 restricted to slots %s\n", o.r16only.c_str());
        for (size_t si = 0; si < m.slots.size(); ++si) {
            const auto& s = m.slots[si];
            if (!s.soap) continue;  // matrices only; biases, u and alpha stay float32
            if (!r16_listed(s.name)) continue;
            for (int r = 0; r < s.rows; ++r)
                for (int c = 0; c < s.cols; ++c) {
                    T sc = (T)1;
                    if ((int)si == m.iW1) sc = his[c];
                    if ((int)si == m.iW3 && c >= o.H) sc = his2[c - o.H];
                    T& x = hr[s.off + (size_t)r * s.cols + c];
                    if (std::fabs((double)x * (double)sc) > 32768.0) {
                        x = __half2float(__float2half_rn(x));
                        ++n_ovf;
                    } else {
                        x = __half2float(__float2half_rn(x * sc)) / sc;
                    }
                }
        }
        CK(cudaMemcpy(m.p.p, hr.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
        std::printf("  FP16 weights (--round16, %d unfolded overflow entries):\n", n_ovf);
        for (size_t k = 0; k < dsets.size(); ++k) {
            const std::string nm = sets[k].first + " r16";
            const Metrics r = rep(nm.c_str(), *dsets[k]);
            js += ", \"" + sets[k].first + "_F_r16\": " + std::to_string(r.f_rmse) + ", \"" + sets[k].first + "_E_r16\": " +
                  std::to_string(r.e_rmse);
        }
        {
            std::vector<double> Ep16;
            evaluate(m, dtr, zero_e0, &Ep16);
            std::vector<Frame> res16;
            std::vector<const Frame*> rp16;
            for (int f = 0; f < dtr.nf; ++f) {
                if (dtr.w_h[f] < 0.99) continue;
                Frame q;
                q.n = tr[f].n; q.sp = tr[f].sp; q.E = dtr.Eraw[f] - Ep16[f];
                res16.push_back(q);
            }
            for (auto& q : res16) rp16.push_back(&q);
            const std::vector<double> e0r = fit_e0_minnorm(rp16, (int)zs.size());
            std::printf("  e0 refit on the rounded weights:");
            for (double e : e0r) std::printf(" %.5f", e);
            std::printf("\n");
            for (size_t k = 0; k < dsets.size(); ++k) {
                const Metrics r = evaluate(m, *dsets[k], e0r);
                std::printf("  [%s r16 e0] E=%.3f meV/atom\n", sets[k].first.c_str(), r.e_rmse);
                js += ", \"" + sets[k].first + "_E_r16e0\": " + std::to_string(r.e_rmse);
            }
        }
        CK(cudaMemcpy(m.p.p, hp0.data(), m.ntot * sizeof(T), cudaMemcpyHostToDevice));
    }
#endif
    js += "}";
    // checkpoint: header (text) + raw parameter block (skip redundant save on --epochs 0 --load --dump-pred)
    if (!(o.epochs == 0 && !o.load.empty() && !o.dump_pred.empty())) {
        if (std::system(("mkdir -p '" + o.out + "'").c_str()) != 0) die("cannot create", o.out);
        const std::string path = o.out + "/" + o.name + ".loupt";
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) die("cannot write", path);
        std::vector<T> hp, hmu, his, his2;
        m.p.down(hp, m.ntot); m.mu.down(hmu, m.D.Din); m.istd.down(his, m.D.Din);
        if (m.D.D2f) m.istd2.down(his2, m.D.D2f);
        std::fprintf(fp, "LOUPT1\nrc %.17g\nwarp %.17g\na0 %.17g\nkappa %.17g\nsoftnorm %d\nnb %d\nlmax %d\nC %d\nK2 %d\nK3 %d\nH %d\npblock %d\npR %d\n", o.rc,
                     o.warp, o.a0, o.kappa, o.softnorm, o.nb, o.L, o.C, o.K2, m.D.K3, o.H, o.pblock, o.pR);
        std::fprintf(fp, "layer2 %d\nCm %d\nCv %d\nH2 %d\nC2 %d\nK2e %d\nscale %.17g\nsigma0 %.17g\nz_c %.17g\nzbl %d\n", o.var, o.Cm, o.Cv, o.H2, o.C2,
                     o.K2e, (double)m.scale, (double)m.sigma0, o.z_c, o.zbl);
        if (m.D.n3 != 2) std::fprintf(fp, "k3paths %d\n", m.D.n3);  // older readers: two paths
        if (m.D2.nb != o.nb) std::fprintf(fp, "nbv %d\n", m.D2.nb);  // B2-V layer 2's own radial count (--nbv)
        if (o.rr > 0) std::fprintf(fp, "radrank %d\n", o.rr);  // C1 has rank columns per block; Wr maps nb to them
        {
            Opts oc = o;  // the options as given (setup_dims' derived defaults stay derived)
            for (const ShapeOpt& e : shape_opts(oc)) std::fprintf(fp, "opt %s %s\n", e.key, shape_opt_str(e).c_str());
        }
        std::fprintf(fp, "species");
        for (int z : zs) std::fprintf(fp, " %d", z);
        std::fprintf(fp, "\nrs");
        for (double r : zc.rs) std::fprintf(fp, " %.17g", r);
        std::fprintf(fp, "\ne0");
        for (double e : e0f) std::fprintf(fp, " %.17g", e);
        std::fprintf(fp, "\nslots %zu\n", m.slots.size());
        for (const auto& s : m.slots) std::fprintf(fp, "%s %ld %d %d\n", s.name.c_str(), s.off, s.rows, s.cols);
        std::fprintf(fp, "mu");
        for (T x : hmu) std::fprintf(fp, " %.17g", (double)x);
        std::fprintf(fp, "\nistd");
        for (T x : his) std::fprintf(fp, " %.17g", (double)x);
        std::fprintf(fp, "\nistd2");
        for (T x : his2) std::fprintf(fp, " %.17g", (double)x);
        std::fprintf(fp, "\nparams %ld\n", m.ntot);
        for (T x : hp) std::fprintf(fp, "%.17g\n", (double)x);
        std::fclose(fp);
        std::printf("  saved %s\n", path.c_str());
    }
    std::printf("RESULT %s\n", js.c_str());
    return 0;
}
