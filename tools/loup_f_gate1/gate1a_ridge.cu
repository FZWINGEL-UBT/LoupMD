// ============================================================================
// gate1a_ridge.cu — Gate 1A: P16 nested-feature linear-ridge diagnostic
//
// ONE trained P16 supermodel (p_dim=16, coll_on=1, tail_k=0) is the single
// frozen feature source for every row below: same Stage-1 trunk, packet
// emitter, Stage-2 radials, switch, standardization (mu1/istd1/scale) and
// per-head reference energies e0 (reference zero point). One full linear
// design (62 T_m columns + S chi columns) is extracted from the supermodel
// EMA weights with ALL T_m/chi coefficients zeroed in the baseline; that
// baseline is the S1-null reference (Stage 2 vanishes at theta_tm=chi=0).
// Rows are nested column subsets of that single design — NOT independent
// P8/P14/P16 retrains and NOT fresh random features per width:
//   S1-null reference | P8 nested (20 Tm) | P14 nested (36 Tm)
//   P16 nested (62 Tm) | P16+chi nested (62+S)
// Energy is exactly linear in (theta_tm, chi) for a frozen emitter, so the
// unit-coefficient columns are exact conservative E/F/S design columns
// (direct Stage-2 terms + full Stage-1 encoder pullback via eval_primal).
// Ridge is an exact FP64 column-scaled Cholesky solve over a lambda grid;
// fit weights/masks mirror the trainer loss exactly (see fit_and_eval_ridge).
//
// Modes (pick one; see --help):
//   * Train the P16+coll supermodel in-tool, then diagnose (--epochs ...).
//   * Diagnose a trained supermodel checkpoint (--load-ckpt ...).
//   * --smoke: synthetic data only (explicit opt-in; never used for real data).
// Checkpoint precision: LOUPFV3 stores d_P/d_E as FP64, so an FP32-trainer
// checkpoint widens losslessly into this FP64 tool and an FP64 checkpoint
// rounds to FP32 when loaded by the FP32 trainer. Both directions go through
// LoupFModel::read_ckpt_file / load_ckpt / save_ckpt and require the same
// LoupFConfig layout (same loup_f_model.cuh) as the writer.
//
// References: Loup_Foundation_Pareto.md §7.2; trainer in loup_f_train.cu.
// ============================================================================

#include "loup_f_model.cuh"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace loup_f_g1;

namespace {

// ---------------------------------------------------------------------------
// Design block: ONE full design (all 62 Tm + S chi columns), column-major.
// Rows are stored for every frame, but unlabelled rows are zeroed at
// extraction and are excluded by mask in both fit and evaluation.
// ---------------------------------------------------------------------------
struct DesignBlock {
    int n_cols = 0;                    // full design width (62 + S)
    int n_E = 0;                       // frames
    int n_F = 0;                       // atom components (3 * sum n)
    int n_S = 0;                       // 6 * frames
    std::vector<double> AE, AF, AS;    // column-major: col c at [c*n_rows + r]
    std::vector<double> yE, yF, yS;    // residual targets (ref - S1-null baseline)
    std::vector<int> fr_n;
    std::vector<int> fr_Foff;          // [n_E+1] component offset per frame
    std::vector<double> fr_w;          // per-frame weights (head_w * frame_w)
    std::vector<int> fr_hasE, fr_hasF, fr_hasS; // S already includes vol>1e-9 mask
};

struct RidgeMetrics {
    double E = std::numeric_limits<double>::quiet_NaN(); // meV/atom, NaN if unlabelled
    double F = std::numeric_limits<double>::quiet_NaN(); // meV/A
    double S = std::numeric_limits<double>::quiet_NaN(); // meV/A^3
    int nE = 0, nF = 0, nS = 0;
};

struct RidgeResult {
    std::string label;
    int n_cols = 0;
    double best_lam = 0.0;
    RidgeMetrics tr, va, te;
    double theta_norm = 0.0;
    std::vector<double> best_theta;    // subset order
    std::vector<double> col_scale;     // subset order, sqrt(ATA_cc)
};

bool all_finite(const std::vector<double>& v) {
    for (double x : v) if (!std::isfinite(x)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// P16 T_m layout descriptors, generated in exactly unpack_theta_tm(p_dim=16)
// order: even k=0,1 [S(5x5 upper), V(2x2 upper), Q], odd k=0,1 [C(5x2), D(2)].
// block: 0=S, 1=V, 2=Q, 3=C, 4=D.
// ---------------------------------------------------------------------------
struct TmDesc { int block, k, a, b; };

std::vector<TmDesc> p16_tm_descriptors() {
    std::vector<TmDesc> d;
    for (int k = 0; k < 2; ++k) {
        for (int a = 0; a < 5; ++a) for (int b = a; b < 5; ++b) d.push_back({0, k, a, b});
        for (int a = 0; a < 2; ++a) for (int b = a; b < 2; ++b) d.push_back({1, k, a, b});
        d.push_back({2, k, -1, -1});
    }
    for (int k = 0; k < 2; ++k) {
        for (int a = 0; a < 5; ++a) for (int b = 0; b < 2; ++b) d.push_back({3, k, a, b});
        for (int b = 0; b < 2; ++b) d.push_back({4, k, -1, b});
    }
    return d; // 2*(15+3+1) + 2*(10+2) = 62
}

// Nested restriction: a P16 Tm column belongs to the width-P sub-model iff its
// logical indices lie in that sub-model's block (ns = 2/3/5 scalars, q iff
// P>=14). Filtering the P16 order this way reproduces the native P8/P14 flat
// order exactly (verified by the 20/36/62 counts checked in main).
std::vector<int> nested_tm_cols(int p_dim, const std::vector<TmDesc>& descs) {
    const int ns = (p_dim == 8) ? 2 : ((p_dim == 14) ? 3 : 5);
    const bool has_q = (p_dim >= 14);
    std::vector<int> cols;
    for (int i = 0; i < (int)descs.size(); ++i) {
        const TmDesc& d = descs[i];
        bool inc = false;
        switch (d.block) {
            case 0: inc = (d.a < ns && d.b < ns); break;              // S
            case 1: inc = true; break;                                // V
            case 2: inc = has_q; break;                               // Q
            case 3: inc = (d.a < ns); break;                          // C
            case 4: inc = has_q; break;                               // D
        }
        if (inc) cols.push_back(i);
    }
    return cols;
}

// ---------------------------------------------------------------------------
// Column-scaled FP64 ridge: solve (ATA + lam*diag(ATA_cc+1e-12)) theta = ATy
// via the scaled system M = D^-1 ATA D^-1 + lam I, M u = D^-1 ATy (Cholesky
// M = L L^T), with u = D theta. CRITICAL: back substitution accumulates in
// the SCALED variable u and invD is applied ONCE, after the solve. Applying
// invD inside the back-substitution loop feeds mis-scaled components into
// L^T and corrupts every non-diagonal, unequal-scale system.
// ---------------------------------------------------------------------------
bool solve_ridge_fp64(int C, const std::vector<double>& ATA_in, const std::vector<double>& ATy_in,
                      double lam, std::vector<double>& theta_out) {
    theta_out.clear();
    if (C < 0 || (int)ATA_in.size() != C * C || (int)ATy_in.size() != C) return false;
    if (!std::isfinite(lam) || lam < 0.0) return false;
    if (!all_finite(ATA_in) || !all_finite(ATy_in)) return false;
    theta_out.assign(C, 0.0);
    if (C == 0) return true;

    std::vector<double> invD(C, 1.0);
    for (int c = 0; c < C; ++c) {
        double d = ATA_in[(size_t)c * C + c];
        invD[c] = 1.0 / std::sqrt(std::max(0.0, d) + 1e-12);
        if (!std::isfinite(invD[c])) return false;
    }
    std::vector<double> M((size_t)C * C, 0.0), rhs(C, 0.0);
    for (int a = 0; a < C; ++a) {
        rhs[a] = ATy_in[a] * invD[a];
        for (int b = 0; b < C; ++b)
            M[(size_t)a * C + b] = ATA_in[(size_t)a * C + b] * invD[a] * invD[b];
        M[(size_t)a * C + a] += lam;
    }
    std::vector<double> L((size_t)C * C, 0.0);
    for (int i = 0; i < C; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = M[(size_t)i * C + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * C + k] * L[(size_t)j * C + k];
            if (!std::isfinite(s)) return false;
            if (i == j) {
                if (s <= 1e-18) return false;
                L[(size_t)i * C + j] = std::sqrt(s);
            } else {
                L[(size_t)i * C + j] = s / L[(size_t)j * C + j];
            }
        }
    }
    std::vector<double> z(C, 0.0);
    for (int i = 0; i < C; ++i) {
        double s = rhs[i];
        for (int k = 0; k < i; ++k) s -= L[(size_t)i * C + k] * z[k];
        if (!std::isfinite(s)) return false;
        z[i] = s / L[(size_t)i * C + i];
    }
    // Back substitution in scaled variables u (NO invD here), unscale after.
    std::vector<double> u(C, 0.0);
    for (int i = C - 1; i >= 0; --i) {
        double s = z[i];
        for (int k = i + 1; k < C; ++k) s -= L[(size_t)k * C + i] * u[k];
        if (!std::isfinite(s)) return false;
        u[i] = s / L[(size_t)i * C + i];
        if (!std::isfinite(u[i])) return false;
    }
    for (int i = 0; i < C; ++i) {
        theta_out[i] = u[i] * invD[i];
        if (!std::isfinite(theta_out[i])) return false;
    }
    return true;
}

// Deterministic solver check: non-diagonal SPD system with unequal column
// scales (diag 4/9/16), several lambdas, residual against the EXPLICIT normal
// equations (ATA + lam*diag(ATA_cc+1e-12)) theta - ATy. The historical
// inside-the-loop invD bug fails this by orders of magnitude.
bool ridge_solver_selfcheck(double& worst_relres) {
    const int C = 3;
    const std::vector<double> ATA = {4.0, 1.0, 0.5,
                                     1.0, 9.0, -2.0,
                                     0.5, -2.0, 16.0};
    const std::vector<double> ATy = {1.0, -2.0, 3.0};
    worst_relres = 0.0;
    double ny = 0.0;
    for (double v : ATy) ny += v * v;
    ny = std::sqrt(ny);
    for (double lam : {0.0, 1e-6, 1e-2, 1.0}) {
        std::vector<double> th;
        if (!solve_ridge_fp64(C, ATA, ATy, lam, th)) return false;
        double nr = 0.0;
        for (int a = 0; a < C; ++a) {
            double r = lam * (ATA[(size_t)a * C + a] + 1e-12) * th[a] - ATy[a];
            for (int b = 0; b < C; ++b) r += ATA[(size_t)a * C + b] * th[b];
            if (!std::isfinite(r)) return false;
            nr += r * r;
        }
        double rel = std::sqrt(nr) / std::max(1.0, ny);
        worst_relres = std::max(worst_relres, rel);
    }
    return worst_relres < 1e-9;
}

// ---------------------------------------------------------------------------
// Chunked extraction of the ONE full design. full_param_cols are parameter
// offsets (theta_tm..., chi...); in the baseline they are ALL zeroed (S1-null
// reference of this supermodel), so targets/residuals are shared identically
// by every nested subset. Returns false on any non-finite design/target.
// ---------------------------------------------------------------------------
bool extract_linear_columns(LoupFModel<double>& model, const std::vector<Frame>& frames,
                            const std::vector<int>& full_param_cols,
                            const std::vector<double>& base_P_ema,
                            DesignBlock& blk, int chunk_sz = 32) {
    if (chunk_sz < 1 || frames.empty()) return false;
    if ((int)base_P_ema.size() != model.cfg.off.total || !all_finite(base_P_ema)) return false;
    for (int idx : full_param_cols)
        if (idx < 0 || idx >= model.cfg.off.total) return false;

    blk.n_cols = (int)full_param_cols.size();
    blk.n_E = (int)frames.size();
    blk.n_S = 6 * blk.n_E;
    blk.n_F = 0;
    blk.fr_n.assign(blk.n_E, 0);
    blk.fr_w.assign(blk.n_E, 0.0);
    blk.fr_hasE.assign(blk.n_E, 0);
    blk.fr_hasF.assign(blk.n_E, 0);
    blk.fr_hasS.assign(blk.n_E, 0);
    blk.fr_Foff.assign(blk.n_E + 1, 0);
    for (int b = 0; b < blk.n_E; ++b) {
        const Frame& f = frames[b];
        blk.fr_n[b] = f.n;
        blk.fr_w[b] = f.weight;
        blk.fr_hasE[b] = f.has_E ? 1 : 0;
        blk.fr_hasF[b] = f.has_F ? 1 : 0;
        blk.fr_hasS[b] = (f.has_S && f.vol > 1e-9) ? 1 : 0;
        blk.fr_Foff[b] = blk.n_F;
        blk.n_F += 3 * f.n;
    }
    blk.fr_Foff[blk.n_E] = blk.n_F;
    blk.yE.assign(blk.n_E, 0.0);
    blk.yF.assign(blk.n_F, 0.0);
    blk.yS.assign(blk.n_S, 0.0);
    blk.AE.assign((size_t)blk.n_cols * blk.n_E, 0.0);
    blk.AF.assign((size_t)blk.n_cols * blk.n_F, 0.0);
    blk.AS.assign((size_t)blk.n_cols * blk.n_S, 0.0);

    std::vector<double> P0 = base_P_ema;
    for (int idx : full_param_cols) P0[idx] = 0.0;
    LFG1_CUDA_CHECK(cudaMemcpy(model.d_P, P0.data(), P0.size() * sizeof(double), cudaMemcpyHostToDevice));

    DevBatch<double> batch;
    std::vector<double> E0, F0, W0, Eref, Fref, Sref, Ec, Fc, Wc;
    int f_off_global = 0;
    for (size_t b0 = 0; b0 < frames.size(); b0 += (size_t)chunk_sz) {
        size_t b1 = std::min(frames.size(), b0 + (size_t)chunk_sz);
        std::vector<const Frame*> ptrs;
        ptrs.reserve(b1 - b0);
        for (size_t b = b0; b < b1; ++b) ptrs.push_back(&frames[b]);
        batch.upload(ptrs, model.vocab);

        model.eval_primal(batch, model.d_P, true, false);
        LFG1_CUDA_CHECK(cudaDeviceSynchronize());
        E0.assign(batch.B, 0.0); F0.assign(3 * (size_t)batch.N, 0.0); W0.assign(6 * (size_t)batch.B, 0.0);
        Eref.assign(batch.B, 0.0); Fref.assign(3 * (size_t)batch.N, 0.0); Sref.assign(6 * (size_t)batch.B, 0.0);
        Ec.assign(batch.B, 0.0); Fc.assign(3 * (size_t)batch.N, 0.0); Wc.assign(6 * (size_t)batch.B, 0.0);
        LFG1_CUDA_CHECK(cudaMemcpy(E0.data(), model.d_E, batch.B * sizeof(double), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(F0.data(), model.d_F, 3 * (size_t)batch.N * sizeof(double), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(W0.data(), model.d_W6, 6 * (size_t)batch.B * sizeof(double), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(Eref.data(), batch.fr_Eref, batch.B * sizeof(double), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(Fref.data(), batch.at_Fref, 3 * (size_t)batch.N * sizeof(double), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(Sref.data(), batch.fr_Sref, 6 * (size_t)batch.B * sizeof(double), cudaMemcpyDeviceToHost));

        for (int b = 0; b < batch.B; ++b) {
            int gb = (int)b0 + b;
            if (blk.fr_hasE[gb])
                blk.yE[gb] = (Eref[b] - E0[b]) / ptrs[b]->n;
            if (blk.fr_hasS[gb])
                for (int k = 0; k < 6; ++k)
                    blk.yS[6 * gb + k] = (Sref[6 * b + k] - W0[6 * b + k]) / ptrs[b]->vol;
        }
        {
            int a_off_chunk = 0;
            for (int b = 0; b < batch.B; ++b) {
                if (blk.fr_hasF[(int)b0 + b])
                    for (int i = 0; i < 3 * ptrs[b]->n; ++i)
                        blk.yF[f_off_global + 3 * a_off_chunk + i] = Fref[3 * a_off_chunk + i] - F0[3 * a_off_chunk + i];
                a_off_chunk += ptrs[b]->n;
            }
        }

        for (int c = 0; c < blk.n_cols; ++c) {
            int idx = full_param_cols[c];
            double one = 1.0, zero = 0.0;
            LFG1_CUDA_CHECK(cudaMemcpy(model.d_P + idx, &one, sizeof(double), cudaMemcpyHostToDevice));
            model.eval_primal(batch, model.d_P, true, false);
            LFG1_CUDA_CHECK(cudaDeviceSynchronize());
            LFG1_CUDA_CHECK(cudaMemcpy(model.d_P + idx, &zero, sizeof(double), cudaMemcpyHostToDevice));
            LFG1_CUDA_CHECK(cudaMemcpy(Ec.data(), model.d_E, batch.B * sizeof(double), cudaMemcpyDeviceToHost));
            LFG1_CUDA_CHECK(cudaMemcpy(Fc.data(), model.d_F, 3 * (size_t)batch.N * sizeof(double), cudaMemcpyDeviceToHost));
            LFG1_CUDA_CHECK(cudaMemcpy(Wc.data(), model.d_W6, 6 * (size_t)batch.B * sizeof(double), cudaMemcpyDeviceToHost));
            // Zero rows of unlabelled frames: fit/eval masks exclude them anyway,
            // and zeroing keeps a stray NaN target from leaking into the design.
            for (int b = 0; b < batch.B; ++b) {
                int gb = (int)b0 + b;
                if (blk.fr_hasE[gb])
                    blk.AE[(size_t)c * blk.n_E + gb] = (Ec[b] - E0[b]) / ptrs[b]->n;
                if (blk.fr_hasS[gb])
                    for (int k = 0; k < 6; ++k)
                        blk.AS[(size_t)c * blk.n_S + 6 * gb + k] = (Wc[6 * b + k] - W0[6 * b + k]) / ptrs[b]->vol;
            }
            for (int b = 0; b < batch.B; ++b) {
                if (!blk.fr_hasF[(int)b0 + b]) continue;
                int off = blk.fr_Foff[(int)b0 + b] - blk.fr_Foff[b0];
                for (int i = 0; i < 3 * ptrs[b]->n; ++i)
                    blk.AF[(size_t)c * blk.n_F + blk.fr_Foff[(int)b0 + b] + i] = Fc[off + i] - F0[off + i];
            }
        }
        f_off_global += 3 * batch.N;
    }
    if (!all_finite(blk.AE) || !all_finite(blk.AF) || !all_finite(blk.AS) ||
        !all_finite(blk.yE) || !all_finite(blk.yF) || !all_finite(blk.yS))
        return false;
    return true;
}

// Masked, unweighted RMSE (meV/atom, meV/A, meV/A^3); NaN where unlabelled.
RidgeMetrics eval_subset(const DesignBlock& d, const std::vector<int>& cols,
                         const std::vector<double>& th) {
    RidgeMetrics m;
    const int C = (int)cols.size();
    double se = 0.0, sf = 0.0, ss = 0.0;
    for (int b = 0; b < d.n_E; ++b) {
        if (d.fr_hasE[b]) {
            double pred = 0.0;
            for (int c = 0; c < C; ++c) pred += d.AE[(size_t)cols[c] * d.n_E + b] * th[c];
            double err = pred - d.yE[b];
            se += err * err; ++m.nE;
        }
        if (d.fr_hasS[b]) {
            for (int k = 0; k < 6; ++k) {
                double pred = 0.0;
                for (int c = 0; c < C; ++c) pred += d.AS[(size_t)cols[c] * d.n_S + 6 * b + k] * th[c];
                double err = pred - d.yS[6 * b + k];
                ss += err * err; ++m.nS;
            }
        }
        if (d.fr_hasF[b]) {
            for (int i = d.fr_Foff[b]; i < d.fr_Foff[b + 1]; ++i) {
                double pred = 0.0;
                for (int c = 0; c < C; ++c) pred += d.AF[(size_t)cols[c] * d.n_F + i] * th[c];
                double err = pred - d.yF[i];
                sf += err * err; ++m.nF;
            }
        }
    }
    if (m.nE > 0) m.E = 1000.0 * std::sqrt(se / m.nE);
    if (m.nF > 0) m.F = 1000.0 * std::sqrt(sf / m.nF);
    if (m.nS > 0) m.S = 1000.0 * std::sqrt(ss / m.nS);
    return m;
}

bool required_finite(const RidgeMetrics& m, double wE, double wF) {
    if (wE > 0.0 && !std::isfinite(m.E)) return false;
    if (wF > 0.0 && !std::isfinite(m.F)) return false;
    return true;
}

// Fit one nested subset. Weighted normal equations mirror the trainer loss
// kernel k_g1_loss_and_seeds exactly, per frame b with weight wf:
//   E (has_E, wE>0): wf*wE * (err_E/N_b)^2          -> design rows already /N_b
//   F (has_F, wF>0): wf*wF/(3*N_b) * |err_F|^2
//   S (has_S&vol, wS>0): wf*wS/6 * |err_W/V|^2      -> design rows already /V
// Lambda selection: validation score F + 0.5*E over weighted-active metrics.
// Returns false if no lambda yields a finite solve with finite required
// train/validation metrics (never substitutes a default/perfect zero).
bool fit_and_eval_ridge(const std::string& label, const std::vector<int>& cols,
                        const DesignBlock& tr, const DesignBlock& va,
                        const DesignBlock* te_opt, double wE, double wF, double wS,
                        RidgeResult& res) {
    res = RidgeResult{};
    res.label = label;
    res.n_cols = (int)cols.size();
    const int C = (int)cols.size();
    for (int c : cols) if (c < 0 || c >= tr.n_cols) return false;

    if (C == 0) { // S1-null reference: baseline errors, no fit.
        std::vector<double> empty;
        res.tr = eval_subset(tr, cols, empty);
        res.va = eval_subset(va, cols, empty);
        if (!required_finite(res.tr, wE, wF) || !required_finite(res.va, wE, wF)) return false;
        if (te_opt) {
            res.te = eval_subset(*te_opt, cols, empty);
            if (!required_finite(res.te, wE, wF)) return false;
        }
        return true;
    }

    std::vector<double> ATA((size_t)C * C, 0.0), ATy(C, 0.0);
    for (int b = 0; b < tr.n_E; ++b) {
        const double wf = tr.fr_w[b];
        if (!std::isfinite(wf) || wf <= 0.0) return false;
        if (tr.fr_hasE[b] && wE > 0.0) {
            const double w = wf * wE;
            for (int a = 0; a < C; ++a) {
                double Aa = tr.AE[(size_t)cols[a] * tr.n_E + b];
                ATy[a] += w * Aa * tr.yE[b];
                for (int c = a; c < C; ++c)
                    ATA[(size_t)a * C + c] += w * Aa * tr.AE[(size_t)cols[c] * tr.n_E + b];
            }
        }
        if (tr.fr_hasF[b] && wF > 0.0) {
            const double w = wf * wF / (3.0 * tr.fr_n[b]);
            for (int i = tr.fr_Foff[b]; i < tr.fr_Foff[b + 1]; ++i) {
                for (int a = 0; a < C; ++a) {
                    double Aa = tr.AF[(size_t)cols[a] * tr.n_F + i];
                    ATy[a] += w * Aa * tr.yF[i];
                    for (int c = a; c < C; ++c)
                        ATA[(size_t)a * C + c] += w * Aa * tr.AF[(size_t)cols[c] * tr.n_F + i];
                }
            }
        }
        if (tr.fr_hasS[b] && wS > 0.0) {
            const double w = wf * wS / 6.0;
            for (int k = 0; k < 6; ++k) {
                int r = 6 * b + k;
                for (int a = 0; a < C; ++a) {
                    double Aa = tr.AS[(size_t)cols[a] * tr.n_S + r];
                    ATy[a] += w * Aa * tr.yS[r];
                    for (int c = a; c < C; ++c)
                        ATA[(size_t)a * C + c] += w * Aa * tr.AS[(size_t)cols[c] * tr.n_S + r];
                }
            }
        }
    }
    for (int a = 0; a < C; ++a)
        for (int c = a + 1; c < C; ++c) ATA[(size_t)c * C + a] = ATA[(size_t)a * C + c];
    if (!all_finite(ATA) || !all_finite(ATy)) return false;

    res.col_scale.assign(C, 0.0);
    for (int c = 0; c < C; ++c) res.col_scale[c] = std::sqrt(std::max(0.0, ATA[(size_t)c * C + c]));

    const double lams[9] = {1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0};
    double best_score = std::numeric_limits<double>::infinity();
    bool found = false;
    for (double lam : lams) {
        std::vector<double> th;
        if (!solve_ridge_fp64(C, ATA, ATy, lam, th)) continue;
        RidgeMetrics mtr = eval_subset(tr, cols, th);
        RidgeMetrics mva = eval_subset(va, cols, th);
        if (!required_finite(mtr, wE, wF) || !required_finite(mva, wE, wF)) continue;
        double score = 0.0;
        if (wF > 0.0) score += mva.F;
        if (wE > 0.0) score += 0.5 * mva.E;
        if (!std::isfinite(score)) continue;
        if (score < best_score) {
            best_score = score;
            found = true;
            res.best_lam = lam;
            res.tr = mtr; res.va = mva;
            res.best_theta = th;
        }
    }
    if (!found) return false;
    if (te_opt) {
        res.te = eval_subset(*te_opt, cols, res.best_theta);
        if (!required_finite(res.te, wE, wF)) return false;
    }
    double n2 = 0.0;
    for (double v : res.best_theta) n2 += v * v;
    res.theta_norm = std::sqrt(n2);
    if (!std::isfinite(res.theta_norm)) return false;
    return true;
}

// P14 coupling-block norms. Block membership is DERIVED from the P16 Tm
// descriptors of the nested P14 subset (subset position -> logical block),
// so the indices are true by construction for the reported theta ordering.
void print_p14_block_norms(const RidgeResult& r, const std::vector<int>& p14_cols,
                           const std::vector<TmDesc>& descs) {
    if (r.best_theta.size() != 36 || p14_cols.size() != 36) return;
    // block id -> (name, TmDesc::block): s-s=0, s-v=3, v-v=1, v-q=4, q-q=2
    struct Blk { const char* name; int block; int expect; };
    const Blk blks[5] = {{"s-s", 0, 12}, {"s-v", 3, 12}, {"v-v", 1, 6}, {"v-q", 4, 4}, {"q-q", 2, 2}};
    std::printf("\n[P14 nested coupling-block norms] (s-q = 0 by O(3) l_geom<=1 parity):\n");
    for (const auto& bl : blks) {
        double s1 = 0.0, s2 = 0.0;
        int cnt = 0;
        for (int i = 0; i < 36; ++i) {
            if (descs[p14_cols[i]].block != bl.block) continue;
            ++cnt;
            double t = r.best_theta[i];
            double d = r.col_scale[i] * t;
            s1 += t * t; s2 += d * d;
        }
        std::printf("  %-4s (%2d): ||theta||_2 = %8.4f   ||D*theta||_2 = %8.4f%s\n",
                    bl.name, cnt, std::sqrt(s1), std::sqrt(s2), (cnt == bl.expect) ? "" : "  [COUNT MISMATCH]");
    }
}

// ---------------------------------------------------------------------------
// Strict CLI helpers
// ---------------------------------------------------------------------------
bool parse_strict_long(const char* s, long& out) {
    if (!s || !*s) return false;
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' || v < INT_MIN || v > INT_MAX) return false;
    out = v;
    return true;
}
bool parse_strict_ull(const char* s, unsigned long long& out) {
    if (!s || !*s || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') return false;
    out = v;
    return true;
}
bool parse_strict_double(const char* s, double& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

void print_usage(std::FILE* fp) {
    std::fprintf(fp,
        "Gate 1A ridge — P16 nested-feature diagnostic (one trained P16+coll supermodel, EMA design)\n"
        "Train + diagnose in one invocation:\n"
        "  gate1a_ridge --train-head teacher=<TRAIN.xyz> --valid-head teacher=<VALID.xyz>\n"
        "               [--test-head teacher=<TEST.xyz>] --epochs 12 --batch 4 --seed 42\n"
        "               --s1-kind 1 --s1-regime 0 --p-dim 16 --coll 1 --sw-mode 2 --zbl 1\n"
        "               --H1 64 --H-exp 16 --rc1 4.2 --rc2 5.2\n"
        "               --basis-r2 0 --warp1 2 --warp2 2   (or --basis-r2 1 --warp1 0 --warp2 0)\n"
        "               --lr 0.003 --lr-final 0.0001 --ema 0.95 --wE 1 --wF 20 --wS 5\n"
        "               [--save-ckpt <P16.loupf>]\n"
        "Diagnose a trained supermodel (FP32 trainer or FP64 ridge checkpoint):\n"
        "  gate1a_ridge --load-ckpt <P16.loupf> --train-head teacher=<TRAIN.xyz> --valid-head teacher=<VALID.xyz>\n"
        "               [--test-head teacher=<TEST.xyz>] [--wE 1 --wF 20 --wS 5]\n"
        "Smoke (synthetic data only):  gate1a_ridge --smoke [--epochs N] [--save-ckpt <...>] \n"
        "Required in real mode: --train-head and --valid-head (distinct files; training\n"
        "data is never reused as validation). Train/valid/test values are head=<path>\n"
        "or a bare <path> (head \"default\"). Unknown/misspelled options are fatal.\n");
}

// A split must be non-empty, every frame labelled (E, F, or effective S),
// weights finite positive, label values finite. E/F required iff weighted.
bool validate_split(const std::vector<Frame>& frs, const char* name,
                    bool requireE, bool requireF, std::string& err) {
    if (frs.empty()) { err = std::string(name) + ": empty dataset (0 frames)"; return false; }
    int nE = 0, nF = 0, nS = 0;
    for (size_t i = 0; i < frs.size(); ++i) {
        const Frame& f = frs[i];
        std::string where = std::string(name) + " frame " + std::to_string(i);
        if (f.n <= 0 || (int)f.pos.size() != 3 * f.n || (int)f.Z.size() != f.n) {
            err = where + ": malformed frame geometry"; return false;
        }
        if (!std::isfinite(f.weight) || f.weight <= 0.0) { err = where + ": invalid frame weight"; return false; }
        bool s_eff = f.has_S && f.vol > 1e-9;
        if (!f.has_E && !f.has_F && !s_eff) { err = where + ": unlabelled frame (no E, F, or usable S)"; return false; }
        if (f.has_E) { if (!std::isfinite(f.E)) { err = where + ": non-finite E"; return false; } ++nE; }
        if (f.has_F) {
            if ((int)f.F.size() != 3 * f.n) { err = where + ": force size mismatch"; return false; }
            for (double v : f.F) if (!std::isfinite(v)) { err = where + ": non-finite force"; return false; }
            ++nF;
        }
        if (s_eff) {
            for (int k = 0; k < 9; ++k) if (!std::isfinite(f.S[k])) { err = where + ": non-finite stress"; return false; }
            ++nS;
        }
        for (double v : f.pos) if (!std::isfinite(v)) { err = where + ": non-finite position"; return false; }
    }
    if (requireE && nE == 0) { err = std::string(name) + ": no E-labelled frames (wE>0)"; return false; }
    if (requireF && nF == 0) { err = std::string(name) + ": no F-labelled frames (wF>0)"; return false; }
    return true;
}

bool parse_head_spec(const std::string& s, std::pair<std::string, std::string>& out, std::string& err) {
    size_t eq = s.find('=');
    if (eq == std::string::npos) { out = {"default", s}; }
    else { out = {s.substr(0, eq), s.substr(eq + 1)}; }
    if (out.first.empty() || out.second.empty()) {
        err = "invalid --*-head value '" + s + "' (expected head=<path> or <path>)";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    // ---- CLI defaults (trainer parity; supermodel arch fixed P16+coll) ----
    bool smoke = false;
    std::vector<std::pair<std::string, std::string>> train_heads, valid_heads, test_heads;
    std::map<int, int> lmax_overrides;
    std::string ckpt_path, save_ckpt;
    int epochs = 12, batch_size = 4, s1_kind = 0, s1_regime = 0, sw_mode = SW_ARITH;
    int p_dim_cli = 16, coll_cli = 1, tail_k_cli = 0;
    int basis_r2 = 1, zbl_on = 1, H1 = 64, H_exp = 16, k2_cap = 4;
    int soap_refresh = 10;
    double rc1 = 4.2, rc2 = 5.2, rc_tail = 5.5, warp1 = 0.0, warp2 = 0.0;
    double lr = 1e-2, lr_final = 1e-4, ema_decay = 0.98, beta1 = 0.995, beta2 = 0.995;
    double soap_lr_mult = 1.5, wd = 0.0;
    double wE = 1.0, wF = 20.0, wS = 5.0;
    uint64_t seed = 42;
    bool epochs_set = false;
    std::set<std::string> explicit_flags;

    std::string parse_err;
    for (int i = 1; i < argc && parse_err.empty(); ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(stdout); return 0; }
        auto need_val = [&](std::string& out) -> bool {
            if (i + 1 >= argc) { parse_err = "missing value for " + a; return false; }
            out = argv[++i];
            if (out.empty()) { parse_err = "empty value for " + a; return false; }
            explicit_flags.insert(a);
            return true;
        };
        auto get_int = [&](int& dest) -> bool {
            std::string v; if (!need_val(v)) return true;
            long x; if (!parse_strict_long(v.c_str(), x)) { parse_err = "invalid integer for " + a + ": '" + v + "'"; return false; }
            dest = (int)x; return true;
        };
        auto get_double = [&](double& dest) -> bool {
            std::string v; if (!need_val(v)) return true;
            if (!parse_strict_double(v.c_str(), dest)) { parse_err = "invalid number for " + a + ": '" + v + "'"; return false; }
            return true;
        };
        if (a == "--smoke") smoke = true;
        else if (a == "--train-head" || a == "--valid-head" || a == "--test-head") {
            std::string v; if (!need_val(v)) break;
            std::pair<std::string, std::string> kv;
            if (!parse_head_spec(v, kv, parse_err)) break;
            if (a == "--train-head") train_heads.push_back(kv);
            else if (a == "--valid-head") valid_heads.push_back(kv);
            else test_heads.push_back(kv);
        }
        else if (a == "--lmax-z") {
            std::string v; if (!need_val(v)) break;
            size_t eq = v.find('=');
            long z = 0, l = 0;
            if (eq == std::string::npos || !parse_strict_long(v.substr(0, eq).c_str(), z) ||
                !parse_strict_long(v.substr(eq + 1).c_str(), l) || z < 1 || z > MAX_Z || l < 2 || l > 4) {
                parse_err = "invalid --lmax-z '" + v + "' (expected Z=<lmax 2..4>)"; break;
            }
            lmax_overrides[(int)z] = (int)l;
        }
        else if (a == "--load-ckpt") { if (!need_val(ckpt_path)) break; }
        else if (a == "--save-ckpt" || a == "--save-s1-ckpt") { std::string v; if (!need_val(v)) break; save_ckpt = v; }
        else if (a == "--epochs") { if (get_int(epochs)) epochs_set = true; }
        else if (a == "--batch") { if (!get_int(batch_size)) break; }
        else if (a == "--s1-kind") { if (!get_int(s1_kind)) break; }
        else if (a == "--s1-regime") { if (!get_int(s1_regime)) break; }
        else if (a == "--p-dim") { if (!get_int(p_dim_cli)) break; }
        else if (a == "--coll") { if (!get_int(coll_cli)) break; }
        else if (a == "--sw-mode") { if (!get_int(sw_mode)) break; }
        else if (a == "--tail-k") { if (!get_int(tail_k_cli)) break; }
        else if (a == "--basis-r2") { if (!get_int(basis_r2)) break; }
        else if (a == "--zbl") { if (!get_int(zbl_on)) break; }
        else if (a == "--H1") { if (!get_int(H1)) break; }
        else if (a == "--H-exp") { if (!get_int(H_exp)) break; }
        else if (a == "--k2") { if (!get_int(k2_cap)) break; }
        else if (a == "--soap-refresh") { if (!get_int(soap_refresh)) break; }
        else if (a == "--warp1") { if (!get_double(warp1)) break; }
        else if (a == "--warp2") { if (!get_double(warp2)) break; }
        else if (a == "--rc1") { if (!get_double(rc1)) break; }
        else if (a == "--rc2") { if (!get_double(rc2)) break; }
        else if (a == "--tail-rc") { if (!get_double(rc_tail)) break; }
        else if (a == "--lr") { if (!get_double(lr)) break; }
        else if (a == "--lr-final") { if (!get_double(lr_final)) break; }
        else if (a == "--ema") { if (!get_double(ema_decay)) break; }
        else if (a == "--beta1") { if (!get_double(beta1)) break; }
        else if (a == "--beta2") { if (!get_double(beta2)) break; }
        else if (a == "--soap-lr-mult") { if (!get_double(soap_lr_mult)) break; }
        else if (a == "--wd") { if (!get_double(wd)) break; }
        else if (a == "--wE") { if (!get_double(wE)) break; }
        else if (a == "--wF") { if (!get_double(wF)) break; }
        else if (a == "--wS") { if (!get_double(wS)) break; }
        else if (a == "--seed") {
            std::string v; if (!need_val(v)) break;
            unsigned long long x;
            if (!parse_strict_ull(v.c_str(), x)) { parse_err = "invalid --seed '" + v + "'"; break; }
            seed = (uint64_t)x;
        }
        else {
            parse_err = "unknown option '" + a + "' (misspellings are fatal; see --help)";
        }
    }
    auto fatal = [&](const std::string& msg) -> int {
        std::fprintf(stderr, "gate1a_ridge: %s\n", msg.c_str());
        print_usage(stderr);
        return 1;
    };
    if (!parse_err.empty()) return fatal(parse_err);

    // ---- Range / mode validation ----
    if (epochs < 1 || batch_size < 1) return fatal("--epochs and --batch must be >= 1");
    if (s1_kind < 0 || s1_kind > 2 || s1_regime < 0 || s1_regime > 2) return fatal("--s1-kind/--s1-regime must be in 0..2");
    if (p_dim_cli != 16) return fatal("Gate 1A diagnostic is fixed to the P16 supermodel (--p-dim 16)");
    if (coll_cli != 1) return fatal("Gate 1A diagnostic requires coll enabled (--coll 1)");
    if (tail_k_cli != 0) return fatal("pair tail is excluded from the P16 nested diagnostic (--tail-k 0)");
    if (sw_mode < SW_NONE || sw_mode > SW_ARITH) return fatal("--sw-mode must be 0, 1 or 2");
    if (basis_r2 != 0 && basis_r2 != 1) return fatal("--basis-r2 must be 0 or 1");
    if (zbl_on != 0 && zbl_on != 1) return fatal("--zbl must be 0 or 1");
    if (warp1 < 0.0 || warp2 < 0.0) return fatal("--warp1/--warp2 must be >= 0");
    if (H1 < 1 || H_exp < 1 || k2_cap < 1 || soap_refresh < 1) return fatal("--H1/--H-exp/--k2/--soap-refresh must be >= 1");
    if (!(rc1 > 0.0) || !(rc2 > 0.0) || !(rc_tail > 0.0)) return fatal("--rc1/--rc2/--tail-rc must be > 0");
    if (!(lr > 0.0) || lr_final < 0.0) return fatal("--lr must be > 0 and --lr-final >= 0");
    if (ema_decay < 0.0 || ema_decay >= 1.0) return fatal("--ema must be in [0,1)");
    if (beta1 < 0.0 || beta1 >= 1.0 || beta2 < 0.0 || beta2 >= 1.0) return fatal("--beta1/--beta2 must be in [0,1)");
    if (!(soap_lr_mult > 0.0) || wd < 0.0) return fatal("--soap-lr-mult must be > 0 and --wd >= 0");
    if (wE < 0.0 || wF < 0.0 || wS < 0.0) return fatal("--wE/--wF/--wS must be >= 0");
    if (wE == 0.0 && wF == 0.0) return fatal("at least one of --wE/--wF must be > 0");

    const bool load_mode = !ckpt_path.empty();
    if (smoke) {
        if (!train_heads.empty() || !valid_heads.empty() || !test_heads.empty())
            return fatal("--smoke uses synthetic data only; remove --*-head data flags (or drop --smoke)");
        if (load_mode) return fatal("--smoke trains its own synthetic supermodel; remove --load-ckpt");
    } else {
        if (train_heads.empty()) return fatal("required: --train-head <head=path> (no synthetic fallback in real mode)");
        if (valid_heads.empty())
            return fatal("required: --valid-head <head=path> (training data is never reported as validation)");
        if (load_mode && epochs_set) return fatal("--epochs conflicts with --load-ckpt (diagnose-only mode); drop --epochs");
        if (!save_ckpt.empty() && save_ckpt == ckpt_path) return fatal("--save-ckpt must differ from --load-ckpt path");
        std::set<std::string> tr_paths, va_paths, te_paths;
        for (auto& kv : train_heads) tr_paths.insert(kv.second);
        for (auto& kv : valid_heads) va_paths.insert(kv.second);
        for (auto& kv : test_heads) te_paths.insert(kv.second);
        for (auto& p : va_paths) if (tr_paths.count(p)) return fatal("validation file also used for training: " + p);
        for (auto& p : te_paths) if (tr_paths.count(p) || va_paths.count(p)) return fatal("test file overlaps train/validation: " + p);
    }

    // Deterministic solver self-check (host-only, also exercised by --smoke).
    {
        double rel = 0.0;
        bool ok = ridge_solver_selfcheck(rel);
        std::printf("[RidgeSolverCheck] non-diagonal unequal-scale normal residual rel=%.3e [%s]\n",
                    rel, ok ? "PASS" : "FAIL");
        if (!ok) return fatal("ridge solver self-check failed");
    }

    cudaDeviceProp prop{};
    LFG1_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Loup-F Gate 1A: P16 nested-feature ridge diagnostic (%s, sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    // ---- Checkpoint preload: validate BEFORE reading data so frames are ----
    // ---- mapped strictly onto the checkpoint vocab (species by Z, heads ----
    // ---- by name, lmax/e0/standardization/scale from the checkpoint).   ----
    Vocab vocab;
    LoupFConfig ck_cfg{};
    bool have_ck_cfg = false;
    if (load_mode) {
        LoupFModel<double>::CkptData ck;
        std::string err;
        if (!LoupFModel<double>::read_ckpt_file(ckpt_path, ck, &err))
            return fatal("cannot read checkpoint: " + err);
        ck_cfg = ck.cfg;
        have_ck_cfg = true;
        if (ck_cfg.p_dim != 16) return fatal("--load-ckpt: diagnostic requires a trained P16 supermodel (ckpt p_dim=" +
                                              std::to_string(ck_cfg.p_dim) + ")");
        if (!ck_cfg.coll_on) return fatal("--load-ckpt: supermodel must have coll enabled (ckpt coll_on=0)");
        if (ck_cfg.tail_k != 0) return fatal("--load-ckpt: supermodel must have tail_k=0 (pair tail excluded)");
        if (!std::isfinite(ck_cfg.scale) || ck_cfg.S < 1 || ck_cfg.n_heads < 1) return fatal("--load-ckpt: invalid checkpoint config");
        {
            LoupFConfig recomputed = ck_cfg; // finalize_layout resets mu/istd in this copy only
            recomputed.finalize_layout();
            if (recomputed.off.total != ck_cfg.off.total || recomputed.off.theta_tm != ck_cfg.off.theta_tm ||
                recomputed.off.chi != ck_cfg.off.chi || recomputed.n_tm != 62 || recomputed.S != ck_cfg.S ||
                recomputed.n_heads != ck_cfg.n_heads)
                return fatal("--load-ckpt: corrupted offset table in checkpoint");
        }
        auto arch_int = [&](const char* flag, int cli, int ckpt) -> bool {
            if (explicit_flags.count(flag) && cli != ckpt) {
                parse_err = std::string(flag) + " conflicts with checkpoint (cli=" + std::to_string(cli) +
                            " ckpt=" + std::to_string(ckpt) + ")";
                return false;
            }
            return true;
        };
        auto arch_dbl = [&](const char* flag, double cli, double ckpt) -> bool {
            if (explicit_flags.count(flag) && std::fabs(cli - ckpt) > 1e-9) {
                parse_err = std::string(flag) + " conflicts with checkpoint";
                return false;
            }
            return true;
        };
        if (!arch_int("--s1-kind", s1_kind, ck_cfg.s1_kind) || !arch_int("--s1-regime", s1_regime, ck_cfg.s1_regime) ||
            !arch_int("--p-dim", p_dim_cli, ck_cfg.p_dim) || !arch_int("--coll", coll_cli, ck_cfg.coll_on) ||
            !arch_int("--sw-mode", sw_mode, ck_cfg.sw_mode) || !arch_int("--basis-r2", basis_r2, ck_cfg.basis_r2) ||
            !arch_int("--zbl", zbl_on, ck_cfg.zbl_on) || !arch_int("--H1", H1, ck_cfg.H1) ||
            !arch_int("--H-exp", H_exp, ck_cfg.H_exp) || !arch_int("--k2", k2_cap, ck_cfg.k2) ||
            !arch_dbl("--warp1", warp1, ck_cfg.warp1) || !arch_dbl("--warp2", warp2, ck_cfg.warp2) ||
            !arch_dbl("--rc1", rc1, ck_cfg.rc1) || !arch_dbl("--rc2", rc2, ck_cfg.rc2))
            return fatal(parse_err);
        for (auto& kv : lmax_overrides) {
            int s = -1;
            for (int i2 = 0; i2 < ck_cfg.S; ++i2) if (ck_cfg.sp_z[i2] == kv.first) s = i2;
            if (s < 0) return fatal("--lmax-z Z=" + std::to_string(kv.first) + " is not in the checkpoint vocab");
            if (ck_cfg.sp_lmax[s] != kv.second) return fatal("--lmax-z conflicts with checkpoint lmax for Z=" + std::to_string(kv.first));
        }
        vocab = ck.vocab; // includes checkpoint e0 reference zero point; never refit here
        if (vocab.S != ck_cfg.S || vocab.n_heads != ck_cfg.n_heads ||
            vocab.e0.size() != (size_t)ck_cfg.n_heads * (size_t)ck_cfg.S)
            return fatal("--load-ckpt: checkpoint vocab/e0 dimensions inconsistent with checkpoint config");
    }

    // ---- Data ----
    std::vector<Frame> tr_fr, va_fr, te_fr;
    if (smoke) {
        tr_fr = make_synthetic_dataset(vocab, 12, 4, 20261215ULL);
        va_fr = make_synthetic_dataset(vocab, 4, 2, 20269999ULL);
        te_fr = make_synthetic_dataset(vocab, 4, 2, 20267777ULL);
    } else {
        auto load_split = [&](const std::vector<std::pair<std::string, std::string>>& heads,
                              bool add_to_vocab, std::vector<Frame>& out, const char* name) -> bool {
            for (const auto& kv : heads) {
                std::vector<Frame> frs;
                std::string err;
                if (!read_extxyz_checked(kv.second, vocab, kv.first, 1.0, add_to_vocab, frs, &err)) {
                    parse_err = std::string(name) + ": " + err;
                    return false;
                }
                out.insert(out.end(), frs.begin(), frs.end());
            }
            return true;
        };
        // Train first (builds vocab in train mode); valid/test never extend it,
        // so unseen species/heads in any split are fatal (unknown Z in the
        // checkpoint vocab included). Positions are kept unwrapped exactly as
        // read; build_frame_csr performs the exact periodic image search.
        if (!load_split(train_heads, !load_mode, tr_fr, "train")) return fatal(parse_err);
        if (!load_split(valid_heads, false, va_fr, "valid")) return fatal(parse_err);
        if (!load_split(test_heads, false, te_fr, "test")) return fatal(parse_err);
    }
    if (!load_mode) apply_lmax_overrides(vocab, lmax_overrides);

    {
        std::string err;
        if (!validate_split(tr_fr, "train", wE > 0.0, wF > 0.0, err)) return fatal(err);
        if (!validate_split(va_fr, "valid", wE > 0.0, wF > 0.0, err)) return fatal(err);
        if (!te_fr.empty() && !validate_split(te_fr, "test", wE > 0.0, wF > 0.0, err)) return fatal(err);
    }

    // Neighbor/ZBL prep uses the checkpoint geometry in load mode.
    const double prep_rc1 = have_ck_cfg ? ck_cfg.rc1 : rc1;
    const double prep_rc2 = have_ck_cfg ? ck_cfg.rc2 : rc2;
    const bool prep_zbl = have_ck_cfg ? (ck_cfg.zbl_on != 0) : (zbl_on != 0);
    auto prep = [&](std::vector<Frame>& fl) {
        for (auto& f : fl) {
            build_frame_neighbors(f, prep_rc1, prep_rc2, 0.0);
            compute_frame_zbl(f, prep_zbl);
        }
    };
    prep(tr_fr); prep(va_fr); prep(te_fr);
    if (!load_mode) fit_per_head_e0(tr_fr, vocab); // trainer zero point; ckpt e0 preserved in load mode

    // ---- One trained P16+coll supermodel; design source is its EMA ----
    LoupFModel<double> supermodel;
    std::vector<double> ema_P;
    if (load_mode) {
        std::string err;
        if (!supermodel.load_ckpt(ckpt_path, &err)) return fatal("cannot load checkpoint: " + err);
        if (supermodel.cfg.p_dim != 16 || !supermodel.cfg.coll_on || supermodel.cfg.tail_k != 0)
            return fatal("--load-ckpt: loaded model is not a P16+coll supermodel");
        if (supermodel.vocab.S != vocab.S || supermodel.vocab.n_heads != vocab.n_heads ||
            supermodel.vocab.head_names != vocab.head_names || supermodel.vocab.sp_z != vocab.sp_z ||
            supermodel.vocab.sp_lmax != vocab.sp_lmax || supermodel.vocab.e0 != vocab.e0)
            return fatal("--load-ckpt: loaded vocab does not match checkpoint vocab used for the data");
        ema_P.assign(supermodel.cfg.off.total, 0.0);
        LFG1_CUDA_CHECK(cudaMemcpy(ema_P.data(), supermodel.d_ema, ema_P.size() * sizeof(double), cudaMemcpyDeviceToHost));
        std::printf("[LoadCkpt] %s params=%d S=%d heads=%d (EMA weights, ckpt e0/lmax/standardization/scale preserved)\n",
                    ckpt_path.c_str(), supermodel.cfg.off.total, supermodel.cfg.S, supermodel.cfg.n_heads);
        if (!save_ckpt.empty()) {
            if (!supermodel.save_ckpt(save_ckpt)) return fatal("failed to save checkpoint to " + save_ckpt);
            std::printf("[SaveCkpt] wrote %s\n", save_ckpt.c_str());
        }
    } else {
        LoupFConfig cfg{};
        cfg.s1_kind = s1_kind; cfg.s1_regime = s1_regime;
        cfg.p_dim = 16; cfg.coll_on = 1; cfg.tail_k = 0;
        cfg.sw_mode = sw_mode; cfg.basis_r2 = basis_r2;
        cfg.warp1 = warp1; cfg.warp2 = warp2; cfg.zbl_on = zbl_on;
        cfg.rc1 = rc1; cfg.rc2 = rc2; cfg.rc_tail = rc_tail;
        cfg.H1 = H1; cfg.H_exp = H_exp; cfg.k2 = k2_cap;
        cfg.scale = compute_train_force_rms(tr_fr);
        supermodel.init(cfg, vocab, seed);
        supermodel.fit_standardization_frames(tr_fr, 32);

        LoupFSoapOptimizer<double> opt;
        opt.cfg.soap_b1 = beta1; opt.cfg.soap_b2 = beta2;
        opt.cfg.ema_decay = ema_decay;
        opt.cfg.soap_lr_mult = soap_lr_mult;
        opt.cfg.soap_refresh = soap_refresh;
        opt.cfg.soap_wd = wd;
        supermodel.register_optimizer(opt);

        DevBatch<double> b_tr;
        std::vector<int> order(tr_fr.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
        Rng64 rng(seed + 777); // trainer shuffle stream
        const int n_steps_ep = ((int)tr_fr.size() + batch_size - 1) / batch_size;
        const int tot_steps = std::max(1, epochs * n_steps_ep);
        int gstep = 0;
        std::vector<const Frame*> ptrs;
        ptrs.reserve(batch_size);
        std::printf("[SupermodelTrain] P16+coll S1-kind=%d regime=%d epochs=%d batch=%d lr=%g->%g ema=%g wE/wF/wS=%g/%g/%g basis_r2=%d warp=%.3g/%.3g\n",
                    s1_kind, s1_regime, epochs, batch_size, lr, lr_final, ema_decay, wE, wF, wS,
                    basis_r2, warp1, warp2);
        for (int ep = 1; ep <= epochs; ++ep) {
            for (int i = (int)order.size() - 1; i > 0; --i)
                std::swap(order[i], order[(int)(rng.next() % (uint64_t)(i + 1))]);
            for (int b0 = 0; b0 < (int)order.size(); b0 += batch_size) {
                int b1 = std::min((int)order.size(), b0 + batch_size);
                ptrs.clear();
                for (int k = b0; k < b1; ++k) ptrs.push_back(&tr_fr[order[k]]);
                b_tr.upload(ptrs, vocab);
                supermodel.forward_backward_loss_async(b_tr, wE, wF, wS, true, nullptr);
                ++gstep;
                double frac = (double)gstep / (double)tot_steps;
                double warm = std::min(1.0, (double)gstep / std::max(1.0, 0.05 * tot_steps));
                double lr_c = lr_final + (lr - lr_final) * 0.5 * (1.0 + std::cos(3.141592653589793 * frac));
                opt.step(lr_c * warm, gstep);
            }
        }
        LFG1_CUDA_CHECK(cudaDeviceSynchronize());
        ema_P.assign(supermodel.cfg.off.total, 0.0);
        LFG1_CUDA_CHECK(cudaMemcpy(ema_P.data(), supermodel.d_ema, ema_P.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (!save_ckpt.empty()) {
            if (!supermodel.save_ckpt(save_ckpt)) return fatal("failed to save checkpoint to " + save_ckpt);
            std::printf("[SaveCkpt] wrote %s\n", save_ckpt.c_str());
        }
    }
    if ((int)ema_P.size() != supermodel.cfg.off.total || !all_finite(ema_P))
        return fatal("supermodel EMA weights are missing/non-finite");

    const LoupFConfig& scfg = supermodel.cfg;
    if (scfg.p_dim != 16 || !scfg.coll_on || scfg.tail_k != 0 || scfg.n_tm != 62)
        return fatal(std::string("internal: supermodel is not P16+coll (p_dim=") + std::to_string(scfg.p_dim) +
                     " coll=" + std::to_string(scfg.coll_on) + " tail=" + std::to_string(scfg.tail_k) +
                     " n_tm=" + std::to_string(scfg.n_tm) + ")");

    // ---- Nested subsets of the single full design ----
    const std::vector<TmDesc> descs = p16_tm_descriptors();
    if ((int)descs.size() != 62) return fatal("internal: P16 Tm descriptor count != 62");
    const std::vector<int> p8_cols = nested_tm_cols(8, descs);
    const std::vector<int> p14_cols = nested_tm_cols(14, descs);
    const std::vector<int> p16_cols = nested_tm_cols(16, descs);
    if ((int)p8_cols.size() != 20 || (int)p14_cols.size() != 36 || (int)p16_cols.size() != 62)
        return fatal("internal: nested Tm restriction counts are not 20/36/62");
    std::vector<int> p16chi_cols = p16_cols;
    for (int s = 0; s < scfg.S; ++s) p16chi_cols.push_back(62 + s);
    const int full_width = 62 + scfg.S;

    std::vector<int> full_param_cols;
    for (int i = 0; i < 62; ++i) full_param_cols.push_back(scfg.off.theta_tm + i);
    for (int s = 0; s < scfg.S; ++s) full_param_cols.push_back(scfg.off.chi + s);

    const bool has_test = !te_fr.empty();
    DesignBlock tr_blk, va_blk, te_blk;
    if (!extract_linear_columns(supermodel, tr_fr, full_param_cols, ema_P, tr_blk, 32) ||
        !extract_linear_columns(supermodel, va_fr, full_param_cols, ema_P, va_blk, 32) ||
        (has_test && !extract_linear_columns(supermodel, te_fr, full_param_cols, ema_P, te_blk, 32)))
        return fatal("design extraction produced non-finite values (train/valid/test)");
    if (tr_blk.n_cols != full_width || va_blk.n_cols != full_width)
        return fatal("internal: full design width mismatch");

    struct SubsetSpec { const char* label; std::vector<int> cols; };
    std::vector<SubsetSpec> subsets = {
        {"S1-null reference", {}},
        {"P8 nested Tm", p8_cols},
        {"P14 nested Tm", p14_cols},
        {"P16 nested Tm", p16_cols},
        {"P16+chi nested", p16chi_cols},
    };
    std::printf("\nP16 nested-feature diagnostic: one trained P16+coll supermodel (EMA), "
                "one design (%d Tm + %d chi columns), shared S1-null baseline and e0 zero point.\n"
                "Rows are nested Tm subsets of that design, not independent retrains.\n"
                "Frames train=%zu valid=%zu test=%zu | wE/wF/wS=%g/%g/%g\n",
                62, scfg.S, tr_fr.size(), va_fr.size(), te_fr.size(), wE, wF, wS);

    std::vector<RidgeResult> results;
    int p14_idx = -1;
    for (const auto& ss : subsets) {
        RidgeResult r;
        if (!fit_and_eval_ridge(ss.label, ss.cols, tr_blk, va_blk, has_test ? &te_blk : nullptr,
                                wE, wF, wS, r))
            return fatal("ridge fit failed (no finite solve / non-finite metrics) for subset: " + std::string(ss.label));
        if (std::string(ss.label) == "P14 nested Tm") p14_idx = (int)results.size();
        results.push_back(std::move(r));
    }

    if (has_test) {
        std::printf("\n%-25s | %4s | %8s | %10s | %10s | %10s | %10s | %10s | %8s\n",
                    "Model / Linear Head", "Cols", "Best lam", "Tr F(meV/A)", "Va F(meV/A)", "Te F(meV/A)",
                    "Tr E(meV/a)", "Va E(meV/a)", "||th||_2");
        std::printf("--------------------------+------+----------+------------+------------+------------+------------+------------+---------\n");
        for (const auto& r : results)
            std::printf("%-25s | %4d | %8.1e | %10.3f | %10.3f | %10.3f | %10.3f | %10.3f | %8.3f\n",
                        r.label.c_str(), r.n_cols, r.best_lam, r.tr.F, r.va.F, r.te.F, r.tr.E, r.va.E, r.theta_norm);
    } else {
        std::printf("\n%-25s | %4s | %8s | %11s | %11s | %11s | %11s | %8s\n",
                    "Model / Linear Head", "Cols", "Best lam", "Tr F(meV/A)", "Va F(meV/A)",
                    "Tr E(meV/a)", "Va E(meV/a)", "||th||_2");
        std::printf("--------------------------+------+----------+-------------+-------------+-------------+-------------+\n");
        for (const auto& r : results)
            std::printf("%-25s | %4d | %8.1e | %11.3f | %11.3f | %11.3f | %11.3f | %8.3f\n",
                        r.label.c_str(), r.n_cols, r.best_lam, r.tr.F, r.va.F, r.tr.E, r.va.E, r.theta_norm);
    }
    if (p14_idx >= 0) print_p14_block_norms(results[p14_idx], p14_cols, descs);

    // Stable per-probe summary lines for external parsers (units: E meV/atom,
    // F meV/A, S meV/A^3; NA when that label is absent on validation).
    // Solver/regularization details are on the separate [RidgeSolver] lines.
    {
        auto fm = [](double v, int n) -> std::string {
            if (n <= 0 || !std::isfinite(v)) return "NA";
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.4f", v);
            return buf;
        };
        const char* tags[5] = {"S1", "P8", "P14", "P16", "P16+chi"}; // subsets[] order
        std::printf("\n[RidgeSummary] validation metrics; units E=meV/atom F=meV/A S=meV/A^3\n");
        for (size_t i = 0; i < results.size() && i < 5; ++i) {
            const RidgeResult& r = results[i];
            std::printf("[Ridge] %s Va(E=%s F=%s S=%s)\n", tags[i],
                        fm(r.va.E, r.va.nE).c_str(), fm(r.va.F, r.va.nF).c_str(), fm(r.va.S, r.va.nS).c_str());
            char te_buf[128] = "";
            if (has_test)
                std::snprintf(te_buf, sizeof(te_buf), " Te(E=%s F=%s S=%s)",
                              fm(r.te.E, r.te.nE).c_str(), fm(r.te.F, r.te.nF).c_str(), fm(r.te.S, r.te.nS).c_str());
            std::printf("[RidgeSolver] %s lambda=%.8g regularization=lambda cols=%d theta_norm=%.6g Tr(E=%s F=%s S=%s)%s\n",
                        tags[i], r.best_lam, r.n_cols, r.theta_norm,
                        fm(r.tr.E, r.tr.nE).c_str(), fm(r.tr.F, r.tr.nF).c_str(), fm(r.tr.S, r.tr.nS).c_str(), te_buf);
        }
    }

    std::printf("\nGate 1A P16 nested-feature diagnostic: PASS (all subsets finite; S1-null is the reference row)\n");
    return 0;
}
