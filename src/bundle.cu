#include "bundle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace loup {

long long parse_int(const std::string& s) {
    size_t i = 0;
    bool neg = false;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) neg = s[i++] == '-';
    if (i == s.size()) throw std::runtime_error("bundle meta: not an integer: '" + s + "'");
    long long v = 0;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') throw std::runtime_error("bundle meta: not an integer: '" + s + "'");
        v = v * 10 + (s[i] - '0');
        if (v > (1LL << 53)) throw std::runtime_error("bundle meta: integer out of range: '" + s + "'");
    }
    return neg ? -v : v;
}

namespace {
struct FileCloser {
    void operator()(FILE* f) const { if (f) fclose(f); }
};

size_t dtype_size(DType d) {
    switch (d) {
        case DType::F32: return 4;
        case DType::F64: return 8;
        case DType::I32: return 4;
        case DType::U8: return 1;
    }
    return 0;
}
const char* dtype_name(DType d) {
    switch (d) {
        case DType::F32: return "f32";
        case DType::F64: return "f64";
        case DType::I32: return "i32";
        case DType::U8: return "u8";
    }
    return "?";
}

// Symmetric Jacobi eigensolver for small dense matrices (n <= 129, row-major A).
// Uses transposed V_T (each eigenvector is a contiguous row) for fast cache-friendly rotations.
// Outputs eigenvalues d[n] sorted descending and orthonormal eigenvectors V[n*n] (column k = V[i*n + k]).
void sym_eigh_desc(int n, std::vector<double> A, std::vector<double>& d, std::vector<double>& V) {
    std::vector<double> Vt((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) Vt[(size_t)i * n + i] = 1.0;
    double frob = 0.0;
    for (double x : A) frob += x * x;
    const double eps = 1e-14 * std::sqrt(frob + 1e-300);
    for (int sweep = 0; sweep < 30; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n; ++p) {
            const double* ap = A.data() + (size_t)p * n;
            for (int q = p + 1; q < n; ++q) max_off = std::max(max_off, std::abs(ap[q]));
        }
        if (max_off <= eps) break;
        const double thr = (sweep < 3) ? std::max(eps * 0.1, max_off * 1e-4) : (eps * 0.1);
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[(size_t)p * n + q];
                if (std::abs(apq) <= thr) continue;
                const double app = A[(size_t)p * n + p];
                const double aqq = A[(size_t)q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[(size_t)p * n + p] = app - t * apq;
                A[(size_t)q * n + q] = aqq + t * apq;
                A[(size_t)p * n + q] = 0.0;
                A[(size_t)q * n + p] = 0.0;
                double* row_p = A.data() + (size_t)p * n;
                double* row_q = A.data() + (size_t)q * n;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = row_p[r];
                    const double arq = row_q[r];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    row_p[r] = nrp;
                    row_q[r] = nrq;
                    A[(size_t)r * n + p] = nrp;
                    A[(size_t)r * n + q] = nrq;
                }
                double* vp = Vt.data() + (size_t)p * n;
                double* vq = Vt.data() + (size_t)q * n;
                for (int r = 0; r < n; ++r) {
                    const double vrp = vp[r];
                    const double vrq = vq[r];
                    vp[r] = c * vrp - s * vrq;
                    vq[r] = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return A[(size_t)a * n + a] > A[(size_t)b * n + b]; });
    d.resize(n);
    V.resize((size_t)n * n);
    for (int k = 0; k < n; ++k) {
        d[k] = A[(size_t)ord[k] * n + ord[k]];
        const double* vk = Vt.data() + (size_t)ord[k] * n;
        for (int i = 0; i < n; ++i) V[(size_t)i * n + k] = vk[i];
    }
}

// Thin QR factorization of M [m x k] via twice-reorthogonalized Modified Gram-Schmidt:
// M = Q @ R with Q [m x r_eff] strictly orthonormal (Q^T Q = I) and R [r_eff x k] upper triangular.
int thin_qr_mgs(int m, int k, const std::vector<double>& M, std::vector<double>& Q, std::vector<double>& R) {
    Q.assign((size_t)m * k, 0.0);
    R.assign((size_t)k * k, 0.0);
    std::vector<double> v(m);
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < m; ++i) v[i] = M[(size_t)i * k + j];
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                double dot = 0.0;
                for (int i = 0; i < m; ++i) dot += Q[(size_t)i * k + p] * v[i];
                R[(size_t)p * k + j] += dot;
                for (int i = 0; i < m; ++i) v[i] -= dot * Q[(size_t)i * k + p];
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < m; ++i) nrm += v[i] * v[i];
        nrm = std::sqrt(nrm);
        R[(size_t)j * k + j] = nrm;
        if (nrm > 1e-14) {
            const double inv = 1.0 / nrm;
            for (int i = 0; i < m; ++i) Q[(size_t)i * k + j] = v[i] * inv;
        }
    }
    return k;
}

inline int l0_pair_id(int psym, int n_pairs, int S, int sj, int si) {
    if (n_pairs == 1) return 0;
    if (psym == 1) {
        const int a = sj <= si ? sj : si;
        const int b = sj <= si ? si : sj;
        return a * S - a * (a - 1) / 2 + (b - a);
    }
    return sj * S + si;
}

// A2 / R5 #2 + W1B-RADIAL-1 (default ON, opt-out LOUP_L0_SOBOLEV=0) + W1B-RADIAL-2 (default ON, opt-out LOUP_L0_HW16=0):
// Load-time exact QR-stabilized C0-weighted orthogonal Layer-0 radial compaction on r >= 0.5 A.
// Factors M = Q_r R_r (cond(Q_r) = 1.0) so L0.spline_new = L0.spline @ Q_r has zero FP32 amplification
// and L0.first_C0_l_new = R_r @ (B @ C0_l) preserves exact C^2 smoothness, d/dr, and R(r_max)=0.
// Under LOUP_L0_SOBOLEV (default ON):
//   (a) Unlocks per_pair_qst when psym == 1 by expanding L0.spline Ptab -> S*S and setting L0.pair_sym = "0".
//   (b) Restricts odd-rank bump to r_in > 32 && r_in < 64 (keeps rk=21 -> K0=64 BK=32 aligned).
//   (c) Uses 3-pt Gauss-Legendre quadrature over [0.5, r_max] with floored 3D measure max(r^2, r_floor^2) dr,
//       folding linear W_skip_msg[t] + rel_r2dr output-norm balancing on kind=0/2 (OMAT/OFF) and raw C0 + r2dr on kind=4 (MH-1).
//   (d) Selects rank dynamically via a post-FP32 dual certificate (Sobolev H^1 RMS + core peak guard on r >= 0.50 A).
// Under LOUP_L0_HW16 (default ON when sobolev && r_in <= 32 && exact 2.5 A band knot exists):
//   Applies an exact 3-vector C^2 Hermite endpoint lock at r_split = 2.500000 A (iv_split - 1, tau = 1) +
//   G_C0-weighted outer-band (r >= 2.5 A) Sobolev eigenproblem in Stage-1's balanced (M, B) coordinates
//   (where B G_C0 B^T = I_rk, giving exact output orthogonality C1 C2^T = 0 and condition-1 QR factors Q1, Q2).
//   Dynamically selects r_out <= 16 via the same post-FP32 dual Sobolev certificate and zeroes columns [r_out..r_in-1]
//   on iv >= iv_split, unlocking the 16-lane half-warp L0 edge kernels (first_fwd_hw16_w1pack / first_bwd_edge_hw16).
void compact_l0_radial(std::map<std::string, BundleEntry>& entries, std::map<std::string, std::string>& meta) {
    const char* env = std::getenv("LOUP_L0_COMPACT");
    if (env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0))
        return;
    auto it_arch = meta.find("arch");
    if (it_arch == meta.end() || it_arch->second != "generic") return;
    auto it_fh = meta.find("L0.first_hidden");
    if (it_fh == meta.end() || parse_int(it_fh->second) != 1) return;
    meta["L0.hw16_iv_split"] = "0";
    meta["L0.hw16_r_out"] = "0";
    if (!entries.count("L0.spline") || !entries.count("L0.grid") || !entries.count("L0.first_C0_0") ||
        !entries.count("L0.first_C0_1") || !entries.count("L0.first_C0_2") || !entries.count("L0.first_C0_3"))
        return;
    if (!meta.count("S") || !meta.count("L0.intervals") || !meta.count("L0.J")) return;

    const int S = (int)parse_int(meta.at("S"));
    const int I = (int)parse_int(meta.at("L0.intervals"));
    const int J = (int)parse_int(meta.at("L0.J"));
    const int psym = meta.count("L0.pair_sym") ? (int)parse_int(meta.at("L0.pair_sym")) : 0;
    const int kind = meta.count("L0.kind") ? (int)parse_int(meta.at("L0.kind")) : -1;
    const int Jp = J - 1;
    if (Jp < 8 || Jp > 160 || S < 1 || I < 1) return;

    const BundleEntry& e_spl = entries.at("L0.spline");
    const BundleEntry& e_grid = entries.at("L0.grid");
    if (e_spl.dtype != DType::F32 || e_spl.dims.size() != 4 || e_grid.dtype != DType::F64 || e_grid.dims.size() != 2)
        return;
    const int Ptab = (int)e_spl.dims[0];
    if ((int)e_spl.dims[1] != I || (int)e_spl.dims[2] != J || (int)e_spl.dims[3] != 4) return;
    const int nb = (int)e_grid.dims[0];
    if (nb < 1 || e_grid.dims[1] != 3) return;

    const float* spl = reinterpret_cast<const float*>(e_spl.data.data());
    const double* g = reinterpret_cast<const double*>(e_grid.data.data());

    const float* c0_ptr[4];
    int nc[4];
    for (int l = 0; l < 4; ++l) {
        const BundleEntry& ec = entries.at("L0.first_C0_" + std::to_string(l));
        if (ec.dtype != DType::F32 || ec.dims.size() != 2 || (int)ec.dims[0] != S * Jp) return;
        c0_ptr[l] = reinterpret_cast<const float*>(ec.data.data());
        nc[l] = (int)ec.dims[1];
    }

    // Match generic.cu's dead trailing bias column check
    bool bias_zero = J > 2;
    for (int l = 0; l < 4 && bias_zero; ++l)
        for (int s = 0; s < S && bias_zero; ++s) {
            const float* row = c0_ptr[l] + ((size_t)s * Jp + (Jp - 1)) * nc[l];
            for (int j = 0; j < nc[l]; ++j)
                if (row[j] != 0.0f) { bias_zero = false; break; }
        }
    const int Jp_act = bias_zero ? Jp - 1 : Jp;
    if (Jp_act < 8) return;

    const char* lp_env = std::getenv("LOUP_LOW_PRECISION");
    const bool lp_on = lp_env && lp_env[0] &&
                       std::strcmp(lp_env, "0") != 0 && std::strcmp(lp_env, "off") != 0 && std::strcmp(lp_env, "false") != 0;

    // W1B-RADIAL-1: default ON (opt-out LOUP_L0_SOBOLEV=0/off/false)
    const char* sob_env = std::getenv("LOUP_L0_SOBOLEV");
    const bool sobolev = !(sob_env && sob_env[0] &&
                           (std::strcmp(sob_env, "0") == 0 || std::strcmp(sob_env, "off") == 0 ||
                            std::strcmp(sob_env, "false") == 0));

    // W1B-RADIAL-2: default ON on top of W1B-RADIAL-1 (opt-out LOUP_L0_HW16=0/off/false)
    const char* hw_env = std::getenv("LOUP_L0_HW16");
    const bool want_hw16 = sobolev && !(hw_env && hw_env[0] &&
                                        (std::strcmp(hw_env, "0") == 0 || std::strcmp(hw_env, "off") == 0 ||
                                         std::strcmp(hw_env, "false") == 0));

    double tol = lp_on ? 1e-5 : ((Jp_act > 96) ? 2e-6 : 3e-7);
    if (const char* te = std::getenv("LOUP_L0_COMPACT_TOL"); te && te[0]) {
        const double v = std::atof(te);
        if (v > 0.0 && v < 1e-1) tol = v;
    }

    double tol_rms = lp_on ? 7.5e-4 : 7.5e-6;
    if (const char* ste = std::getenv("LOUP_L0_SOBOLEV_TOL"); ste && ste[0]) {
        const double v = std::atof(ste);
        if (v > 0.0 && v < 1e-1) tol_rms = v;
    }
    double peak_mult = 4.0;
    if (const char* pm = std::getenv("LOUP_L0_SOBOLEV_PEAK_MULT"); pm && pm[0]) {
        const double v = std::atof(pm);
        if (v >= 1.0 && v <= 100.0) peak_mult = v;
    }
    const double tol_peak = tol_rms * peak_mult;

    double r_floor = 1.5;
    if (const char* rf = std::getenv("LOUP_L0_SOBOLEV_RFLOOR"); rf && rf[0]) {
        const double v = std::atof(rf);
        if (v >= 0.0 && v <= 4.0) r_floor = v;
    }

    const size_t pair_bytes = (size_t)I * J * 4 * sizeof(float);
    bool one_table = Ptab > 1;
    for (int pr = 1; pr < Ptab && one_table; ++pr)
        one_table = std::memcmp(spl, spl + (size_t)pr * I * J * 4, pair_bytes) == 0;

    // R4-MH1-2 + W1B-RADIAL-1 Fix (a):
    // Under LOUP_L0_SOBOLEV, per_pair_qst defaults ON for both LP=1 and LP=0 (respecting explicit LOUP_L0_QST=0)
    // and unlocks psym == 1 (Ptab == S*(S+1)/2) by expanding L0.spline to S*S ordered slabs + setting L0.pair_sym="0".
    const char* qst_env = std::getenv("LOUP_L0_QST");
    const bool want_qst = qst_env && qst_env[0]
        ? (std::strcmp(qst_env, "1") == 0 || std::strcmp(qst_env, "on") == 0 || std::strcmp(qst_env, "true") == 0)
        : (lp_on || sobolev);
    const bool psym_qst_ok = (psym == 0 && Ptab == S * S) ||
                             (sobolev && psym == 1 && Ptab == S * (S + 1) / 2);
    const bool per_pair_qst = want_qst && !one_table && psym_qst_ok && S > 1 && S <= 16;
    const bool shared_basis = one_table || (!per_pair_qst && psym == 1 && S > 1);

    // W1B-RADIAL-1 Fix (c): fold linear W_skip_msg[t] on kind=0/2 (OMAT/OFF); skip W_2 folding on kind=4 (MH-1).
    bool has_wsk = sobolev && (kind == 0 || kind == 2);
    const float* wsk_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    if (has_wsk) {
        for (int l = 0; l < 4; ++l) {
            auto it = entries.find("L0.W_skip_msg_" + std::to_string(l));
            if (it == entries.end() || it->second.dtype != DType::F32 || it->second.dims.size() != 3 ||
                (int)it->second.dims[0] != S || (int)it->second.dims[1] != nc[l] || (int)it->second.dims[2] != nc[l]) {
                has_wsk = false;
                break;
            }
            wsk_ptr[l] = reinterpret_cast<const float*>(it->second.data.data());
        }
    }
    const bool rel_r2dr = sobolev && has_wsk;

    // Interval list on r >= 0.5 A + exact 3-pt Gauss-Legendre quadrature metadata for sobolev mode
    static constexpr double kGL_U[3] = {
        0.5 * (1.0 - 0.77459666924148337704),
        0.5,
        0.5 * (1.0 + 0.77459666924148337704)
    };
    static constexpr double kGL_W[3] = {5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0};

    std::vector<int> iv05;
    std::vector<double> inv_h05;
    struct GLInterval {
        int iv;
        double ih;
        double t[3];
        double dmu[3];
    };
    std::vector<GLInterval> gl05;
    iv05.reserve(I);
    inv_h05.reserve(I);
    if (sobolev) gl05.reserve(I);

    int iv_split = -1;
    double ih_left = 0.0;
    int n_gl_out = 0;
    const double rf2 = r_floor * r_floor;
    int off = 0;
    for (int k = 0; k < nb; ++k) {
        const double a0 = g[3 * k], b0 = g[3 * k + 1];
        const int cnt = (int)g[3 * k + 2];
        const double h = (b0 - a0) / cnt;
        const double ih = 1.0 / h;
        if (k > 0 && std::abs(a0 - 2.5) < 1e-6) {
            iv_split = off;
            const double a_prev = g[3 * (k - 1)], b_prev = g[3 * (k - 1) + 1];
            const int cnt_prev = (int)g[3 * (k - 1) + 2];
            ih_left = (double)cnt_prev / (b_prev - a_prev);
        }
        for (int i = 0; i < cnt; ++i) {
            const double ra = a0 + i * h;
            const double rb = a0 + (i + 1) * h;
            if (rb >= 0.5) {
                iv05.push_back(off + i);
                inv_h05.push_back(ih);
                if (sobolev) {
                    const double r_lo = std::max(ra, 0.5);
                    const double h_eff = rb - r_lo;
                    if (h_eff > 1e-15) {
                        GLInterval gi;
                        gi.iv = off + i;
                        gi.ih = ih;
                        for (int q = 0; q < 3; ++q) {
                            const double rq = r_lo + h_eff * kGL_U[q];
                            gi.t[q] = (rq - ra) * ih;
                            const double mu_fl = std::max(rq * rq, rf2);
                            gi.dmu[q] = kGL_W[q] * h_eff * mu_fl;
                        }
                        if (iv_split > 0 && gi.iv >= iv_split) ++n_gl_out;
                        gl05.push_back(gi);
                    }
                }
            }
        }
        off += cnt;
    }
    if (iv05.empty() || off != I) return;
    if (sobolev && gl05.empty()) return;
    const int n05 = (int)iv05.size();
    const int n_gl = (int)gl05.size();
    const bool collect_hw16 = want_hw16 && iv_split > 0 && iv_split < I && n_gl_out > 0;

    // Per-(t, s, l) or per-(s, l) output Gram matrices G_c0 and exact square-root factors R [Jp_act x dl]
    // so ||x @ C0_eff_l||_2 == ||x @ R_l||_2 directly with ZERO subtraction cancellation!
    const int n_groups = shared_basis ? 1 : (per_pair_qst ? S * S : S);
    const int n_t_slots = has_wsk ? S : 1;
    auto c0_slot = [&](int t, int s, int l) -> size_t {
        return ((size_t)(has_wsk ? t : 0) * S + s) * 4 + l;
    };
    std::vector<std::vector<double>> G_c0_sl((size_t)n_t_slots * S * 4, std::vector<double>((size_t)Jp_act * Jp_act, 0.0));
    std::vector<std::vector<double>> R_sl((size_t)n_t_slots * S * 4);
    std::vector<int> d_sl((size_t)n_t_slots * S * 4, 0);

    for (int t = 0; t < n_t_slots; ++t) {
        for (int s = 0; s < S; ++s) {
            for (int l = 0; l < 4; ++l) {
                const size_t slot = c0_slot(t, s, l);
                auto& G = G_c0_sl[slot];
                const int ncol = nc[l];
                if (has_wsk) {
                    const float* wt = wsk_ptr[l] + (size_t)t * ncol * ncol;
                    std::vector<double> ceff((size_t)Jp_act * ncol, 0.0);
                    for (int i = 0; i < Jp_act; ++i) {
                        const float* ri = c0_ptr[l] + ((size_t)s * Jp + i) * ncol;
                        double* dst = &ceff[(size_t)i * ncol];
                        for (int k = 0; k < ncol; ++k) {
                            const double v = (double)ri[k];
                            if (v == 0.0) continue;
                            const float* wk = wt + (size_t)k * ncol;
                            for (int c = 0; c < ncol; ++c) dst[c] += v * (double)wk[c];
                        }
                    }
                    for (int i = 0; i < Jp_act; ++i) {
                        const double* ri = &ceff[(size_t)i * ncol];
                        for (int j = i; j < Jp_act; ++j) {
                            const double* rj = &ceff[(size_t)j * ncol];
                            double dot = 0.0;
                            for (int c = 0; c < ncol; ++c) dot += ri[c] * rj[c];
                            G[(size_t)i * Jp_act + j] = G[(size_t)j * Jp_act + i] = dot;
                        }
                    }
                } else {
                    for (int i = 0; i < Jp_act; ++i) {
                        const float* ri = c0_ptr[l] + ((size_t)s * Jp + i) * ncol;
                        for (int j = i; j < Jp_act; ++j) {
                            const float* rj = c0_ptr[l] + ((size_t)s * Jp + j) * ncol;
                            double dot = 0.0;
                            for (int c = 0; c < ncol; ++c) dot += (double)ri[c] * (double)rj[c];
                            G[(size_t)i * Jp_act + j] = G[(size_t)j * Jp_act + i] = dot;
                        }
                    }
                }
                std::vector<double> ev, U;
                sym_eigh_desc(Jp_act, G, ev, U);
                const double thr = 1e-15 * std::max(ev[0], 1e-30);
                int dl = 0;
                while (dl < Jp_act && ev[dl] > thr) ++dl;
                d_sl[slot] = dl;
                auto& Rl = R_sl[slot];
                Rl.resize((size_t)Jp_act * dl);
                for (int k = 0; k < dl; ++k) {
                    const double sk = std::sqrt(ev[k]);
                    for (int i = 0; i < Jp_act; ++i) Rl[(size_t)i * dl + k] = U[(size_t)i * Jp_act + k] * sk;
                }
            }
        }
    }

    struct GroupBasis {
        std::vector<double> G_c0;
        std::vector<double> G_phi_out;  // outer-band (r >= 2.5 A) Sobolev Gram for W1B-RADIAL-2
        std::vector<double> L_g;
        std::vector<double> T;
        std::vector<double> W;
        std::vector<double> sig;
        std::vector<int> prs;
        std::vector<int> senders;
        std::vector<std::pair<int, int>> st_pairs;  // (t, s) pairs for output space
        std::vector<double> v_scale;
        std::vector<double> s_scale;
        int r_min = 0;
    };
    std::vector<GroupBasis> groups(n_groups);

    // Shared helper: precompute orig_R and Sobolev H^1 RMS / peak reference scales for one group
    auto build_group_orig_R = [&](const GroupBasis& gb,
                                  std::vector<std::vector<double>>& orig_R,
                                  std::vector<double>& v_rms_ref,
                                  std::vector<double>& s_rms_ref,
                                  std::vector<double>& v_pk_ref,
                                  std::vector<double>& s_pk_ref) {
        const int n_pr = (int)gb.prs.size();
        const int n_sl = (int)gb.st_pairs.size() * 4;
        orig_R.assign(n_sl, {});
        v_rms_ref.assign(n_sl, 0.0);
        s_rms_ref.assign(n_sl, 0.0);
        v_pk_ref.assign(n_sl, 0.0);
        s_pk_ref.assign(n_sl, 0.0);
        for (size_t st_k = 0; st_k < gb.st_pairs.size(); ++st_k) {
            const int t_sp = gb.st_pairs[st_k].first;
            const int s_sp = gb.st_pairs[st_k].second;
            for (int l = 0; l < 4; ++l) {
                const int sl = (int)st_k * 4 + l;
                const size_t slot = c0_slot(t_sp, s_sp, l);
                const int dl = d_sl[slot];
                if (dl == 0) continue;
                const double* Rl = R_sl[slot].data();
                auto& dst = orig_R[sl];
                dst.assign((size_t)n_pr * n_gl * 4 * dl, 0.0);
                double vint = 0.0, sint = 0.0, vpk = 0.0, spk = 0.0;
                for (int pi = 0; pi < n_pr; ++pi) {
                    const int pr = gb.prs[pi];
                    for (int gi_idx = 0; gi_idx < n_gl; ++gi_idx) {
                        const auto& gi = gl05[gi_idx];
                        const float* row = spl + ((size_t)pr * I + gi.iv) * J * 4;
                        double* out = &dst[((size_t)pi * n_gl + gi_idx) * 4 * dl];
                        for (int j = 0; j < Jp_act; ++j) {
                            const double a = row[4 * j + 0], b = row[4 * j + 1], c = row[4 * j + 2], d = row[4 * j + 3];
                            const double* rj = Rl + (size_t)j * dl;
                            for (int col = 0; col < dl; ++col) {
                                const double rval = rj[col];
                                out[0 * dl + col] += a * rval;
                                out[1 * dl + col] += b * rval;
                                out[2 * dl + col] += c * rval;
                                out[3 * dl + col] += d * rval;
                            }
                        }
                        for (int q = 0; q < 3; ++q) {
                            const double t1 = gi.t[q], t2 = t1 * t1, t3 = t2 * t1;
                            double vn2 = 0.0, sn2 = 0.0;
                            for (int col = 0; col < dl; ++col) {
                                const double a = out[0 * dl + col], b = out[1 * dl + col];
                                const double c = out[2 * dl + col], d = out[3 * dl + col];
                                const double v = a + b * t1 + c * t2 + d * t3;
                                const double s = (b + 2.0 * c * t1 + 3.0 * d * t2) * gi.ih;
                                vn2 += v * v;
                                sn2 += s * s;
                            }
                            vint += gi.dmu[q] * vn2;
                            sint += gi.dmu[q] * sn2;
                            vpk = std::max(vpk, std::sqrt(vn2));
                            spk = std::max(spk, std::sqrt(sn2));
                        }
                    }
                }
                v_rms_ref[sl] = std::sqrt(std::max(vint, 1e-300));
                s_rms_ref[sl] = std::sqrt(std::max(sint, 1e-300));
                v_pk_ref[sl] = std::max(vpk, 1e-30);
                s_pk_ref[sl] = std::max(spk, 1e-30);
            }
        }
    };

    for (int grp = 0; grp < n_groups; ++grp) {
        auto& gb = groups[grp];
        gb.G_c0.assign((size_t)Jp_act * Jp_act, 0.0);
        if (shared_basis) {
            for (int s = 0; s < S; ++s) gb.senders.push_back(s);
            const int np = one_table ? 1 : Ptab;
            for (int pr = 0; pr < np; ++pr) gb.prs.push_back(pr);
            for (int s = 0; s < S; ++s) {
                if (has_wsk) {
                    for (int t = 0; t < S; ++t) gb.st_pairs.push_back({t, s});
                } else {
                    gb.st_pairs.push_back({0, s});
                }
            }
        } else if (per_pair_qst) {
            const int s = grp / S;
            const int t = grp % S;
            gb.senders.push_back(s);
            gb.prs.push_back(l0_pair_id(psym, Ptab, S, s, t));
            gb.st_pairs.push_back({has_wsk ? t : 0, s});
        } else {
            gb.senders.push_back(grp);
            for (int si = 0; si < S; ++si) {
                const int pr = l0_pair_id(psym, one_table ? 1 : Ptab, S, grp, si);
                if (std::find(gb.prs.begin(), gb.prs.end(), pr) == gb.prs.end()) gb.prs.push_back(pr);
            }
            if (has_wsk) {
                for (int t = 0; t < S; ++t) gb.st_pairs.push_back({t, grp});
            } else {
                gb.st_pairs.push_back({0, grp});
            }
        }
        for (const auto& ts_pair : gb.st_pairs) {
            for (int l = 0; l < 4; ++l) {
                const auto& Gl = G_c0_sl[c0_slot(ts_pair.first, ts_pair.second, l)];
                for (size_t k = 0; k < Gl.size(); ++k) gb.G_c0[k] += Gl[k];
            }
        }

        std::vector<double> Gv((size_t)Jp_act * Jp_act, 0.0);
        std::vector<double> Gs((size_t)Jp_act * Jp_act, 0.0);
        std::vector<double> Gv_out(collect_hw16 ? (size_t)Jp_act * Jp_act : 0, 0.0);
        std::vector<double> Gs_out(collect_hw16 ? (size_t)Jp_act * Jp_act : 0, 0.0);
        const int n_pr = (int)gb.prs.size();
        const int n_sl = (int)gb.st_pairs.size() * 4;
        gb.v_scale.assign(n_sl, 0.0);
        gb.s_scale.assign(n_sl, 0.0);

        auto add_outer_w = [&](std::vector<double>& G, const double* x, double w) {
            for (int i = 0; i < Jp_act; ++i) {
                const double wxi = w * x[i];
                double* row = G.data() + (size_t)i * Jp_act;
                for (int j = i; j < Jp_act; ++j) row[j] += wxi * x[j];
            }
        };

        std::vector<int> chk_idx;
        if (!sobolev) {
            // Original unweighted 64-interval Bernstein outer product
            std::vector<double> vc0(Jp_act), vc1(Jp_act), vc2(Jp_act), vc3(Jp_act);
            std::vector<double> sc0(Jp_act), sc1(Jp_act), sc2(Jp_act);
            const int max_chk = 64;
            if (n05 <= max_chk) {
                chk_idx.resize(n05);
                for (int i = 0; i < n05; ++i) chk_idx[i] = i;
            } else {
                chk_idx.reserve(max_chk);
                for (int i = 0; i < max_chk; ++i) chk_idx.push_back((int)((int64_t)i * (n05 - 1) / (max_chk - 1)));
            }
            const int n_chk = (int)chk_idx.size();
            for (int pr : gb.prs) {
                for (int ci = 0; ci < n_chk; ++ci) {
                    const int ii = chk_idx[ci];
                    const int iv = iv05[ii];
                    const double ih = inv_h05[ii];
                    const float* row = spl + ((size_t)pr * I + iv) * J * 4;
                    for (int j = 0; j < Jp_act; ++j) {
                        const double a = row[4 * j + 0], b = row[4 * j + 1], c = row[4 * j + 2], d = row[4 * j + 3];
                        vc0[j] = a;
                        vc1[j] = a + b / 3.0;
                        vc2[j] = a + (2.0 * b + c) / 3.0;
                        vc3[j] = a + b + c + d;
                        sc0[j] = b * ih;
                        sc1[j] = (b + c) * ih;
                        sc2[j] = (b + 2.0 * c + 3.0 * d) * ih;
                    }
                    add_outer_w(Gv, vc0.data(), 1.0);
                    add_outer_w(Gv, vc1.data(), 1.0);
                    add_outer_w(Gv, vc2.data(), 1.0);
                    add_outer_w(Gv, vc3.data(), 1.0);
                    add_outer_w(Gs, sc0.data(), 1.0);
                    add_outer_w(Gs, sc1.data(), 1.0);
                    add_outer_w(Gs, sc2.data(), 1.0);
                }
            }
        } else {
            // W1B-RADIAL-1 Fix (c): 3-pt Gauss-Legendre Floored-Sobolev Measure over all intervals on [0.5, r_max]
            const int n_pts = n_gl * 3;
            std::vector<double> val_buf((size_t)n_pts * Jp_act);
            std::vector<double> drv_buf((size_t)n_pts * Jp_act);
            std::vector<double> ev_buf(rel_r2dr ? n_pts : 0), es_buf(rel_r2dr ? n_pts : 0);

            auto median_of = [](std::vector<double> v) -> double {
                if (v.empty()) return 0.0;
                const size_t n = v.size();
                const size_t m = n / 2;
                std::nth_element(v.begin(), v.begin() + m, v.end());
                double med = v[m];
                if ((n & 1) == 0 && m > 0) {
                    double lo = *std::max_element(v.begin(), v.begin() + m);
                    med = 0.5 * (med + lo);
                }
                return med;
            };

            for (int pr : gb.prs) {
                for (int gi_idx = 0; gi_idx < n_gl; ++gi_idx) {
                    const auto& gi = gl05[gi_idx];
                    const float* row = spl + ((size_t)pr * I + gi.iv) * J * 4;
                    for (int q = 0; q < 3; ++q) {
                        const int pt = gi_idx * 3 + q;
                        const double t1 = gi.t[q];
                        const double t2 = t1 * t1;
                        const double t3 = t2 * t1;
                        double* vp = &val_buf[(size_t)pt * Jp_act];
                        double* dp = &drv_buf[(size_t)pt * Jp_act];
                        for (int j = 0; j < Jp_act; ++j) {
                            const double a = row[4 * j + 0], b = row[4 * j + 1], c = row[4 * j + 2], d = row[4 * j + 3];
                            vp[j] = a + b * t1 + c * t2 + d * t3;
                            dp[j] = (b + 2.0 * c * t1 + 3.0 * d * t2) * gi.ih;
                        }
                        if (rel_r2dr) {
                            double ev = 0.0, es = 0.0;
                            for (int i = 0; i < Jp_act; ++i) {
                                const double* grow = &gb.G_c0[(size_t)i * Jp_act];
                                double av = 0.0, as = 0.0;
                                for (int j = 0; j < Jp_act; ++j) {
                                    av += grow[j] * vp[j];
                                    as += grow[j] * dp[j];
                                }
                                ev += vp[i] * av;
                                es += dp[i] * as;
                            }
                            ev_buf[pt] = std::max(ev, 0.0);
                            es_buf[pt] = std::max(es, 0.0);
                        }
                    }
                }
                double floor_v = 0.0, floor_s = 0.0;
                if (rel_r2dr) {
                    floor_v = 0.01 * std::max(median_of(ev_buf), 1e-30);
                    floor_s = 0.01 * std::max(median_of(es_buf), 1e-30);
                }
                for (int gi_idx = 0; gi_idx < n_gl; ++gi_idx) {
                    const auto& gi = gl05[gi_idx];
                    const bool is_out = collect_hw16 && (gi.iv >= iv_split);
                    for (int q = 0; q < 3; ++q) {
                        const int pt = gi_idx * 3 + q;
                        const double wv = rel_r2dr ? (gi.dmu[q] / (ev_buf[pt] + floor_v)) : gi.dmu[q];
                        const double ws = rel_r2dr ? (gi.dmu[q] / (es_buf[pt] + floor_s)) : gi.dmu[q];
                        add_outer_w(Gv, &val_buf[(size_t)pt * Jp_act], wv);
                        add_outer_w(Gs, &drv_buf[(size_t)pt * Jp_act], ws);
                        if (is_out) {
                            // Outer band (r >= 2.5 A) has no repulsive core: use exact 3D volume measure r^2 dr
                            // directly so vanishing cutoff tails (r -> r_max) are never over-weighted by 1/(ev+floor).
                            add_outer_w(Gv_out, &val_buf[(size_t)pt * Jp_act], gi.dmu[q]);
                            add_outer_w(Gs_out, &drv_buf[(size_t)pt * Jp_act], gi.dmu[q]);
                        }
                    }
                }
            }
        }

        double tv = 0.0, ts = 0.0;
        for (int i = 0; i < Jp_act; ++i) {
            tv += Gv[(size_t)i * Jp_act + i];
            ts += Gs[(size_t)i * Jp_act + i];
        }
        tv = std::max(tv, 1e-300);
        ts = std::max(ts, 1e-300);

        std::vector<double> G_phi((size_t)Jp_act * Jp_act, 0.0);
        for (int i = 0; i < Jp_act; ++i)
            for (int j = i; j < Jp_act; ++j) {
                const double val = Gv[(size_t)i * Jp_act + j] / tv + Gs[(size_t)i * Jp_act + j] / ts;
                G_phi[(size_t)i * Jp_act + j] = G_phi[(size_t)j * Jp_act + i] = val;
            }
        if (collect_hw16) {
            double tvo = 0.0, tso = 0.0;
            for (int i = 0; i < Jp_act; ++i) {
                tvo += Gv_out[(size_t)i * Jp_act + i];
                tso += Gs_out[(size_t)i * Jp_act + i];
            }
            tvo = std::max(tvo, 1e-300);
            tso = std::max(tso, 1e-300);
            gb.G_phi_out.assign((size_t)Jp_act * Jp_act, 0.0);
            for (int i = 0; i < Jp_act; ++i)
                for (int j = i; j < Jp_act; ++j) {
                    const double val = Gv_out[(size_t)i * Jp_act + j] / tvo + Gs_out[(size_t)i * Jp_act + j] / tso;
                    gb.G_phi_out[(size_t)i * Jp_act + j] = gb.G_phi_out[(size_t)j * Jp_act + i] = val;
                }
        }

        std::vector<double> ev_p, U_p;
        sym_eigh_desc(Jp_act, G_phi, ev_p, U_p);
        gb.L_g.assign((size_t)Jp_act * Jp_act, 0.0);
        for (int k = 0; k < Jp_act; ++k) {
            const double sk = ev_p[k] > 0.0 ? std::sqrt(ev_p[k]) : 0.0;
            for (int i = 0; i < Jp_act; ++i) gb.L_g[(size_t)i * Jp_act + k] = U_p[(size_t)i * Jp_act + k] * sk;
        }
        gb.T.assign((size_t)Jp_act * Jp_act, 0.0);
        for (int i = 0; i < Jp_act; ++i)
            for (int j = 0; j < Jp_act; ++j) {
                double acc = 0.0;
                for (int m = 0; m < Jp_act; ++m) acc += gb.G_c0[(size_t)i * Jp_act + m] * gb.L_g[(size_t)m * Jp_act + j];
                gb.T[(size_t)i * Jp_act + j] = acc;
            }
        std::vector<double> H((size_t)Jp_act * Jp_act, 0.0);
        for (int i = 0; i < Jp_act; ++i)
            for (int j = i; j < Jp_act; ++j) {
                double acc = 0.0;
                for (int m = 0; m < Jp_act; ++m) acc += gb.L_g[(size_t)m * Jp_act + i] * gb.T[(size_t)m * Jp_act + j];
                H[(size_t)i * Jp_act + j] = H[(size_t)j * Jp_act + i] = acc;
            }
        std::vector<double> sig2;
        sym_eigh_desc(Jp_act, H, sig2, gb.W);
        gb.sig.resize(Jp_act);
        for (int k = 0; k < Jp_act; ++k) gb.sig[k] = sig2[k] > 0.0 ? std::sqrt(sig2[k]) : 0.0;

        // Build QR-stabilized (Q_r [Jp_act x rk], R_r [rk x rk], B [rk x Jp_act])
        auto build_QRB = [&](int r, std::vector<double>& Q_r, std::vector<double>& R_r, std::vector<double>& B) -> int {
            int rk = 0;
            const double s_thr = 1e-13 * std::max(gb.sig[0], 1e-30);
            while (rk < r && gb.sig[rk] > s_thr) ++rk;
            if (rk == 0) return 0;
            std::vector<double> M((size_t)Jp_act * rk, 0.0);
            B.assign((size_t)rk * Jp_act, 0.0);
            for (int k = 0; k < rk; ++k) {
                const double inv_s = 1.0 / gb.sig[k];
                for (int j = 0; j < Jp_act; ++j) {
                    double accM = 0.0, accB = 0.0;
                    for (int m = 0; m < Jp_act; ++m) {
                        const double wmk = gb.W[(size_t)m * Jp_act + k];
                        accM += gb.T[(size_t)j * Jp_act + m] * wmk;
                        accB += gb.L_g[(size_t)j * Jp_act + m] * wmk;
                    }
                    M[(size_t)j * rk + k] = accM * inv_s;
                    B[(size_t)k * Jp_act + j] = accB * inv_s;
                }
            }
            thin_qr_mgs(Jp_act, rk, M, Q_r, R_r);
            return rk;
        };

        if (!sobolev) {
            // Original post-FP32 Bernstein certificate
            const int n_chk = (int)chk_idx.size();
            std::vector<std::vector<double>> orig_R(n_sl);
            for (size_t st_k = 0; st_k < gb.st_pairs.size(); ++st_k) {
                const int t_sp = gb.st_pairs[st_k].first;
                const int s_sp = gb.st_pairs[st_k].second;
                for (int l = 0; l < 4; ++l) {
                    const int sl = (int)st_k * 4 + l;
                    const size_t slot = c0_slot(t_sp, s_sp, l);
                    const int dl = d_sl[slot];
                    if (dl == 0) continue;
                    const double* Rl = R_sl[slot].data();
                    auto& dst = orig_R[sl];
                    dst.assign((size_t)n_pr * n_chk * 4 * dl, 0.0);
                    double vs = 0.0, ss = 0.0;
                    for (int pi = 0; pi < n_pr; ++pi) {
                        const int pr = gb.prs[pi];
                        for (int ci = 0; ci < n_chk; ++ci) {
                            const int ii = chk_idx[ci];
                            const int iv = iv05[ii];
                            const double ih = inv_h05[ii];
                            const float* row = spl + ((size_t)pr * I + iv) * J * 4;
                            double* out = &dst[((size_t)pi * n_chk + ci) * 4 * dl];
                            for (int j = 0; j < Jp_act; ++j) {
                                const double a = row[4 * j + 0], b = row[4 * j + 1], c = row[4 * j + 2], d = row[4 * j + 3];
                                const double* rj = Rl + (size_t)j * dl;
                                for (int col = 0; col < dl; ++col) {
                                    const double rval = rj[col];
                                    out[0 * dl + col] += a * rval;
                                    out[1 * dl + col] += b * rval;
                                    out[2 * dl + col] += c * rval;
                                    out[3 * dl + col] += d * rval;
                                }
                            }
                            double n0 = 0.0, n3 = 0.0, ns0 = 0.0, ns2 = 0.0;
                            for (int col = 0; col < dl; ++col) {
                                const double a = out[0 * dl + col], b = out[1 * dl + col];
                                const double c = out[2 * dl + col], d = out[3 * dl + col];
                                const double v3 = a + b + c + d;
                                const double s0 = b * ih, s2 = (b + 2.0 * c + 3.0 * d) * ih;
                                n0 += a * a; n3 += v3 * v3; ns0 += s0 * s0; ns2 += s2 * s2;
                            }
                            vs = std::max(vs, std::sqrt(std::max(n0, n3)));
                            ss = std::max(ss, std::sqrt(std::max(ns0, ns2)));
                        }
                    }
                    gb.v_scale[sl] = vs;
                    gb.s_scale[sl] = ss;
                }
            }

            auto err_at = [&](int r) -> double {
                if (r >= Jp_act) return 0.0;
                std::vector<double> Q_r, R_r, B;
                const int rk = build_QRB(r, Q_r, R_r, B);
                if (rk == 0) return 1.0;

                std::vector<std::vector<double>> FR(n_sl);
                for (size_t st_k = 0; st_k < gb.st_pairs.size(); ++st_k) {
                    const int t_sp = gb.st_pairs[st_k].first;
                    const int s_sp = gb.st_pairs[st_k].second;
                    for (int l = 0; l < 4; ++l) {
                        const int sl = (int)st_k * 4 + l;
                        const size_t slot = c0_slot(t_sp, s_sp, l);
                        const int dl = d_sl[slot];
                        if (dl == 0) continue;
                        const double* Rl = R_sl[slot].data();
                        std::vector<double> BR((size_t)rk * dl, 0.0);
                        for (int k = 0; k < rk; ++k)
                            for (int j = 0; j < Jp_act; ++j) {
                                const double bkj = B[(size_t)k * Jp_act + j];
                                const double* rj = Rl + (size_t)j * dl;
                                double* bk = &BR[(size_t)k * dl];
                                for (int col = 0; col < dl; ++col) bk[col] += bkj * rj[col];
                            }
                        auto& fr = FR[sl];
                        fr.assign((size_t)rk * dl, 0.0);
                        for (int k = 0; k < rk; ++k)
                            for (int m = k; m < rk; ++m) {
                                const double rkm = R_r[(size_t)k * rk + m];
                                const double* bm = &BR[(size_t)m * dl];
                                double* fk = &fr[(size_t)k * dl];
                                for (int col = 0; col < dl; ++col) fk[col] += rkm * bm[col];
                            }
                    }
                }

                double worst = 0.0;
                std::vector<float> pf((size_t)rk * 4);
                std::vector<double> dc_buf;
                for (int pi = 0; pi < n_pr; ++pi) {
                    const int pr = gb.prs[pi];
                    for (int ci = 0; ci < n_chk; ++ci) {
                        const int ii = chk_idx[ci];
                        const int iv = iv05[ii];
                        const double ih = inv_h05[ii];
                        const float* row = spl + ((size_t)pr * I + iv) * J * 4;
                        for (int k = 0; k < rk; ++k) {
                            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                            for (int j = 0; j < Jp_act; ++j) {
                                const double qjk = Q_r[(size_t)j * rk + k];
                                c0 += (double)row[4 * j + 0] * qjk;
                                c1 += (double)row[4 * j + 1] * qjk;
                                c2 += (double)row[4 * j + 2] * qjk;
                                c3 += (double)row[4 * j + 3] * qjk;
                            }
                            pf[4 * k + 0] = (float)c0;
                            pf[4 * k + 1] = (float)c1;
                            pf[4 * k + 2] = (float)c2;
                            pf[4 * k + 3] = (float)c3;
                        }
                        for (size_t st_k = 0; st_k < gb.st_pairs.size(); ++st_k) {
                            const int t_sp = gb.st_pairs[st_k].first;
                            const int s_sp = gb.st_pairs[st_k].second;
                            for (int l = 0; l < 4; ++l) {
                                const int sl = (int)st_k * 4 + l;
                                const int dl = d_sl[c0_slot(t_sp, s_sp, l)];
                                const double vs = gb.v_scale[sl], ss = gb.s_scale[sl];
                                if (dl == 0 || (vs <= 1e-30 && ss <= 1e-30)) continue;
                                const double* oR = &orig_R[sl][((size_t)pi * n_chk + ci) * 4 * dl];
                                const double* fr = FR[sl].data();
                                dc_buf.assign((size_t)4 * dl, 0.0);
                                for (int col = 0; col < 4 * dl; ++col) dc_buf[col] = oR[col];
                                for (int k = 0; k < rk; ++k) {
                                    const double a = pf[4 * k + 0], b = pf[4 * k + 1], c = pf[4 * k + 2], d = pf[4 * k + 3];
                                    const double* fk = fr + (size_t)k * dl;
                                    for (int col = 0; col < dl; ++col) {
                                        const double fv = fk[col];
                                        dc_buf[0 * dl + col] -= a * fv;
                                        dc_buf[1 * dl + col] -= b * fv;
                                        dc_buf[2 * dl + col] -= c * fv;
                                        dc_buf[3 * dl + col] -= d * fv;
                                    }
                                }
                                double n0 = 0.0, n1 = 0.0, n2 = 0.0, n3 = 0.0, ns0 = 0.0, ns1 = 0.0, ns2 = 0.0;
                                for (int col = 0; col < dl; ++col) {
                                    const double a = dc_buf[0 * dl + col], b = dc_buf[1 * dl + col];
                                    const double c = dc_buf[2 * dl + col], d = dc_buf[3 * dl + col];
                                    const double v0 = a;
                                    const double v1 = a + b / 3.0;
                                    const double v2 = a + (2.0 * b + c) / 3.0;
                                    const double v3 = a + b + c + d;
                                    const double s0 = b * ih;
                                    const double s1 = (b + c) * ih;
                                    const double s2 = (b + 2.0 * c + 3.0 * d) * ih;
                                    n0 += v0 * v0; n1 += v1 * v1; n2 += v2 * v2; n3 += v3 * v3;
                                    ns0 += s0 * s0; ns1 += s1 * s1; ns2 += s2 * s2;
                                }
                                if (vs > 1e-30) worst = std::max(worst, std::sqrt(std::max(std::max(n0, n1), std::max(n2, n3))) / vs);
                                if (ss > 1e-30) worst = std::max(worst, std::sqrt(std::max(ns0, std::max(ns1, ns2))) / ss);
                                if (worst > tol) return worst;
                            }
                        }
                    }
                }
                return worst;
            };

            int r_est = 1;
            while (r_est < Jp_act && gb.sig[r_est] > gb.sig[0] * tol * 0.25) ++r_est;
            int r_found = Jp_act;
            if (err_at(r_est) <= tol) {
                int lo = 1, hi = r_est;
                while (lo < hi) {
                    const int mid = (lo + hi) / 2;
                    if (err_at(mid) <= tol) hi = mid;
                    else lo = mid + 1;
                }
                r_found = lo;
            } else {
                int prev = r_est;
                int step = 4;
                int hi = -1;
                while (prev < Jp_act) {
                    const int cand = std::min(Jp_act, prev + step);
                    if (cand == Jp_act) { hi = Jp_act; break; }
                    if (err_at(cand) <= tol) { hi = cand; break; }
                    prev = cand;
                    if (step < 16) step *= 2;
                }
                if (hi > 0 && hi < Jp_act) {
                    int lo = prev + 1;
                    while (lo < hi) {
                        const int mid = (lo + hi) / 2;
                        if (err_at(mid) <= tol) hi = mid;
                        else lo = mid + 1;
                    }
                    r_found = lo;
                }
            }
            gb.r_min = r_found;
        } else {
            // W1B-RADIAL-1 Fix (d): Dynamic Post-FP32 Dual Certificate (Sobolev H^1 RMS + core peak guard on r >= 0.50 A)
            std::vector<std::vector<double>> orig_R;
            std::vector<double> v_rms_ref, s_rms_ref, v_pk_ref, s_pk_ref;
            build_group_orig_R(gb, orig_R, v_rms_ref, s_rms_ref, v_pk_ref, s_pk_ref);

            auto cert_pass = [&](int r) -> bool {
                if (r >= Jp_act) return true;
                std::vector<double> Q_r, R_r, B;
                const int rk = build_QRB(r, Q_r, R_r, B);
                if (rk == 0) return false;

                std::vector<std::vector<double>> FR(n_sl);
                for (size_t st_k = 0; st_k < gb.st_pairs.size(); ++st_k) {
                    const int t_sp = gb.st_pairs[st_k].first;
                    const int s_sp = gb.st_pairs[st_k].second;
                    for (int l = 0; l < 4; ++l) {
                        const int sl = (int)st_k * 4 + l;
                        const size_t slot = c0_slot(t_sp, s_sp, l);
                        const int dl = d_sl[slot];
                        if (dl == 0) continue;
                        const double* Rl = R_sl[slot].data();
                        std::vector<double> BR((size_t)rk * dl, 0.0);
                        for (int k = 0; k < rk; ++k)
                            for (int j = 0; j < Jp_act; ++j) {
                                const double bkj = B[(size_t)k * Jp_act + j];
                                const double* rj = Rl + (size_t)j * dl;
                                double* bk = &BR[(size_t)k * dl];
                                for (int col = 0; col < dl; ++col) bk[col] += bkj * rj[col];
                            }
                        auto& fr = FR[sl];
                        fr.assign((size_t)rk * dl, 0.0);
                        for (int k = 0; k < rk; ++k)
                            for (int m = k; m < rk; ++m) {
                                const double rkm = R_r[(size_t)k * rk + m];
                                const double* bm = &BR[(size_t)m * dl];
                                double* fk = &fr[(size_t)k * dl];
                                for (int col = 0; col < dl; ++col) fk[col] += rkm * bm[col];
                            }
                    }
                }

                // Pre-project spline coefficients to FP32 once for all sl
                std::vector<float> pf_all((size_t)n_pr * n_gl * rk * 4);
                for (int pi = 0; pi < n_pr; ++pi) {
                    const int pr = gb.prs[pi];
                    for (int gi_idx = 0; gi_idx < n_gl; ++gi_idx) {
                        const float* row = spl + ((size_t)pr * I + gl05[gi_idx].iv) * J * 4;
                        float* pf = &pf_all[((size_t)pi * n_gl + gi_idx) * rk * 4];
                        for (int k = 0; k < rk; ++k) {
                            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                            for (int j = 0; j < Jp_act; ++j) {
                                const double qjk = Q_r[(size_t)j * rk + k];
                                c0 += (double)row[4 * j + 0] * qjk;
                                c1 += (double)row[4 * j + 1] * qjk;
                                c2 += (double)row[4 * j + 2] * qjk;
                                c3 += (double)row[4 * j + 3] * qjk;
                            }
                            pf[4 * k + 0] = (float)c0;
                            pf[4 * k + 1] = (float)c1;
                            pf[4 * k + 2] = (float)c2;
                            pf[4 * k + 3] = (float)c3;
                        }
                    }
                }

                std::vector<double> dc_buf;
                for (size_t st_k = 0; st_k < gb.st_pairs.size(); ++st_k) {
                    const int t_sp = gb.st_pairs[st_k].first;
                    const int s_sp = gb.st_pairs[st_k].second;
                    for (int l = 0; l < 4; ++l) {
                        const int sl = (int)st_k * 4 + l;
                        const int dl = d_sl[c0_slot(t_sp, s_sp, l)];
                        if (dl == 0) continue;
                        const double vlim2_int = (tol_rms * v_rms_ref[sl]) * (tol_rms * v_rms_ref[sl]);
                        const double slim2_int = (tol_rms * s_rms_ref[sl]) * (tol_rms * s_rms_ref[sl]);
                        const double vlim2_pk = (tol_peak * v_pk_ref[sl]) * (tol_peak * v_pk_ref[sl]);
                        const double slim2_pk = (tol_peak * s_pk_ref[sl]) * (tol_peak * s_pk_ref[sl]);
                        const double* fr = FR[sl].data();
                        dc_buf.resize((size_t)4 * dl);
                        double dv_int = 0.0, ds_int = 0.0;
                        for (int pi = 0; pi < n_pr; ++pi) {
                            for (int gi_idx = 0; gi_idx < n_gl; ++gi_idx) {
                                const auto& gi = gl05[gi_idx];
                                const double* oR = &orig_R[sl][((size_t)pi * n_gl + gi_idx) * 4 * dl];
                                const float* pf = &pf_all[((size_t)pi * n_gl + gi_idx) * rk * 4];
                                std::memcpy(dc_buf.data(), oR, (size_t)4 * dl * sizeof(double));
                                for (int k = 0; k < rk; ++k) {
                                    const double a = pf[4 * k + 0], b = pf[4 * k + 1];
                                    const double c = pf[4 * k + 2], d = pf[4 * k + 3];
                                    const double* fk = fr + (size_t)k * dl;
                                    for (int col = 0; col < dl; ++col) {
                                        const double fv = fk[col];
                                        dc_buf[0 * dl + col] -= a * fv;
                                        dc_buf[1 * dl + col] -= b * fv;
                                        dc_buf[2 * dl + col] -= c * fv;
                                        dc_buf[3 * dl + col] -= d * fv;
                                    }
                                }
                                for (int q = 0; q < 3; ++q) {
                                    const double t1 = gi.t[q], t2 = t1 * t1, t3 = t2 * t1;
                                    double dvn2 = 0.0, dsn2 = 0.0;
                                    for (int col = 0; col < dl; ++col) {
                                        const double a = dc_buf[0 * dl + col], b = dc_buf[1 * dl + col];
                                        const double c = dc_buf[2 * dl + col], d = dc_buf[3 * dl + col];
                                        const double dv = a + b * t1 + c * t2 + d * t3;
                                        const double ds = (b + 2.0 * c * t1 + 3.0 * d * t2) * gi.ih;
                                        dvn2 += dv * dv;
                                        dsn2 += ds * ds;
                                    }
                                    if (dvn2 > vlim2_pk || dsn2 > slim2_pk) return false;
                                    dv_int += gi.dmu[q] * dvn2;
                                    ds_int += gi.dmu[q] * dsn2;
                                }
                                if (dv_int > vlim2_int || ds_int > slim2_int) return false;
                            }
                        }
                    }
                }
                return true;
            };

            // Careful search avoiding tiny-sig FP32 amplification tail (MH-1 rk >= 44)
            int r_est = 1;
            while (r_est < Jp_act && gb.sig[r_est] > gb.sig[0] * tol_rms * 0.15) ++r_est;
            int r_found = Jp_act;
            if (cert_pass(r_est)) {
                int lo = 1, hi = r_est;
                while (lo < hi) {
                    const int mid = (lo + hi) / 2;
                    if (cert_pass(mid)) hi = mid;
                    else lo = mid + 1;
                }
                r_found = lo;
            } else {
                int prev = r_est;
                int hi = -1;
                while (prev < Jp_act) {
                    const int cand = std::min(Jp_act, prev + 2);
                    if (cand == Jp_act) { hi = Jp_act; break; }
                    if (cert_pass(cand)) { hi = cand; break; }
                    prev = cand;
                }
                if (hi > 0 && hi < Jp_act) {
                    int lo = prev + 1;
                    while (lo < hi) {
                        const int mid = (lo + hi) / 2;
                        if (cert_pass(mid)) hi = mid;
                        else lo = mid + 1;
                    }
                    r_found = lo;
                }
            }
            gb.r_min = r_found;
        }
    }

    int r_out = 1;
    for (const auto& gb : groups) r_out = std::max(r_out, gb.r_min);
    // W1B-RADIAL-1 Fix (b): only bump odd r_out for COLS=2 fast_ld2 (r_out > 32 && r_out < 64).
    // Keeps r_out <= 32 unbumped (e.g. MH-1 rk=21 -> K0=64 preserves exact BK=32 alignment).
    if ((r_out & 1) && r_out < Jp_act && r_out < 64 && (!sobolev || r_out > 32)) ++r_out;
    const bool unlocks_edge = (Jp_act > 96 && r_out <= 96);
    if (!unlocks_edge && r_out > Jp_act - 4) return;

    // W1B-RADIAL-2 (LOUP_L0_HW16): Stage 2 exact C^2 Hermite-locked outer-band (r >= 2.5 A) Sobolev compaction.
    // Runs only when Stage 1 reaches r_in (= r_out) <= 32, exact 2.5 A band knot exists, and each group owns one spline slab.
    struct Hw16Group {
        int rk = 0;
        int n_lock = 0;
        int r_hw_min = 17;
        std::vector<double> M;      // [Jp_act x rk]
        std::vector<double> B;      // [rk x Jp_act]
        std::vector<double> U_tot;  // [rk x rk], strictly orthogonal, cols [n_lock..rk-1] perp to {v0,v1,v2} at r=2.5^-
    };
    bool hw16_active = false;
    int hw16_r_out = 0;
    std::vector<Hw16Group> hw16_groups;
    bool all_single_pr = true;
    for (const auto& gb : groups)
        if (gb.prs.size() != 1) { all_single_pr = false; break; }

    if (collect_hw16 && r_out <= 32 && all_single_pr) {
        hw16_groups.resize(n_groups);
        bool hw16_ok = true;

        auto cert_stage2_group = [&](int grp, int r_hw,
                                     const std::vector<std::vector<double>>& orig_R,
                                     const std::vector<double>& v_rms_ref,
                                     const std::vector<double>& s_rms_ref,
                                     const std::vector<double>& v_pk_ref,
                                     const std::vector<double>& s_pk_ref) -> bool {
            const auto& gb = groups[grp];
            const auto& hg = hw16_groups[grp];
            const int rk = hg.rk;
            if (r_hw < hg.n_lock) return false;
            if (r_hw >= rk) return true;  // nothing zeroed; Stage 1 already certified rk
            const int r_keep = r_hw;
            const int r_tail = rk - r_keep;
            const int pr = gb.prs[0];

            // M1 = M @ U_tot[:, 0..r_keep-1], M2 = M @ U_tot[:, r_keep..rk-1]
            std::vector<double> M1((size_t)Jp_act * r_keep, 0.0), M2((size_t)Jp_act * r_tail, 0.0);
            for (int j = 0; j < Jp_act; ++j) {
                const double* mj = &hg.M[(size_t)j * rk];
                double* d1 = &M1[(size_t)j * r_keep];
                double* d2 = &M2[(size_t)j * r_tail];
                for (int m = 0; m < rk; ++m) {
                    const double v = mj[m];
                    const double* um = &hg.U_tot[(size_t)m * rk];
                    for (int k = 0; k < r_keep; ++k) d1[k] += v * um[k];
                    for (int k = 0; k < r_tail; ++k) d2[k] += v * um[r_keep + k];
                }
            }
            std::vector<double> Q1, R1, Q2, R2;
            thin_qr_mgs(Jp_act, r_keep, M1, Q1, R1);
            thin_qr_mgs(Jp_act, r_tail, M2, Q2, R2);

            // Pre-project FP32 spline coefficients (pf2 only for iv < iv_split; zero on iv >= iv_split)
            std::vector<float> pf1_all((size_t)n_gl * r_keep * 4);
            std::vector<float> pf2_all((size_t)n_gl * r_tail * 4, 0.0f);
            for (int gi_idx = 0; gi_idx < n_gl; ++gi_idx) {
                const int iv = gl05[gi_idx].iv;
                const float* row = spl + ((size_t)pr * I + iv) * J * 4;
                float* pf1 = &pf1_all[(size_t)gi_idx * r_keep * 4];
                for (int k = 0; k < r_keep; ++k) {
                    double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                    for (int j = 0; j < Jp_act; ++j) {
                        const double qjk = Q1[(size_t)j * r_keep + k];
                        c0 += (double)row[4 * j + 0] * qjk;
                        c1 += (double)row[4 * j + 1] * qjk;
                        c2 += (double)row[4 * j + 2] * qjk;
                        c3 += (double)row[4 * j + 3] * qjk;
                    }
                    pf1[4 * k + 0] = (float)c0; pf1[4 * k + 1] = (float)c1;
                    pf1[4 * k + 2] = (float)c2; pf1[4 * k + 3] = (float)c3;
                }
                if (iv < iv_split) {
                    float* pf2 = &pf2_all[(size_t)gi_idx * r_tail * 4];
                    for (int k = 0; k < r_tail; ++k) {
                        double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                        for (int j = 0; j < Jp_act; ++j) {
                            const double qjk = Q2[(size_t)j * r_tail + k];
                            c0 += (double)row[4 * j + 0] * qjk;
                            c1 += (double)row[4 * j + 1] * qjk;
                            c2 += (double)row[4 * j + 2] * qjk;
                            c3 += (double)row[4 * j + 3] * qjk;
                        }
                        pf2[4 * k + 0] = (float)c0; pf2[4 * k + 1] = (float)c1;
                        pf2[4 * k + 2] = (float)c2; pf2[4 * k + 3] = (float)c3;
                    }
                }
            }

            std::vector<double> dc_buf;
            for (size_t st_k = 0; st_k < gb.st_pairs.size(); ++st_k) {
                const int t_sp = gb.st_pairs[st_k].first;
                const int s_sp = gb.st_pairs[st_k].second;
                for (int l = 0; l < 4; ++l) {
                    const int sl = (int)st_k * 4 + l;
                    const size_t slot = c0_slot(t_sp, s_sp, l);
                    const int dl = d_sl[slot];
                    if (dl == 0) continue;
                    const double* Rl = R_sl[slot].data();
                    // BR = B @ Rl [rk x dl]
                    std::vector<double> BR((size_t)rk * dl, 0.0);
                    for (int k = 0; k < rk; ++k)
                        for (int j = 0; j < Jp_act; ++j) {
                            const double bkj = hg.B[(size_t)k * Jp_act + j];
                            const double* rj = Rl + (size_t)j * dl;
                            double* bk = &BR[(size_t)k * dl];
                            for (int col = 0; col < dl; ++col) bk[col] += bkj * rj[col];
                        }
                    // U1BR = U1^T @ BR [r_keep x dl], U2BR = U2^T @ BR [r_tail x dl]
                    std::vector<double> U1BR((size_t)r_keep * dl, 0.0), U2BR((size_t)r_tail * dl, 0.0);
                    for (int m = 0; m < rk; ++m) {
                        const double* um = &hg.U_tot[(size_t)m * rk];
                        const double* brm = &BR[(size_t)m * dl];
                        for (int k = 0; k < r_keep; ++k) {
                            const double u = um[k];
                            double* dst = &U1BR[(size_t)k * dl];
                            for (int col = 0; col < dl; ++col) dst[col] += u * brm[col];
                        }
                        for (int k = 0; k < r_tail; ++k) {
                            const double u = um[r_keep + k];
                            double* dst = &U2BR[(size_t)k * dl];
                            for (int col = 0; col < dl; ++col) dst[col] += u * brm[col];
                        }
                    }
                    // FR1 = R1 @ U1BR [r_keep x dl], FR2 = R2 @ U2BR [r_tail x dl]
                    std::vector<double> FR1((size_t)r_keep * dl, 0.0), FR2((size_t)r_tail * dl, 0.0);
                    for (int k = 0; k < r_keep; ++k)
                        for (int m = k; m < r_keep; ++m) {
                            const double rkm = R1[(size_t)k * r_keep + m];
                            const double* bm = &U1BR[(size_t)m * dl];
                            double* fk = &FR1[(size_t)k * dl];
                            for (int col = 0; col < dl; ++col) fk[col] += rkm * bm[col];
                        }
                    for (int k = 0; k < r_tail; ++k)
                        for (int m = k; m < r_tail; ++m) {
                            const double rkm = R2[(size_t)k * r_tail + m];
                            const double* bm = &U2BR[(size_t)m * dl];
                            double* fk = &FR2[(size_t)k * dl];
                            for (int col = 0; col < dl; ++col) fk[col] += rkm * bm[col];
                        }

                    const double vlim2_int = (tol_rms * v_rms_ref[sl]) * (tol_rms * v_rms_ref[sl]);
                    const double slim2_int = (tol_rms * s_rms_ref[sl]) * (tol_rms * s_rms_ref[sl]);
                    const double vlim2_pk = (tol_peak * v_pk_ref[sl]) * (tol_peak * v_pk_ref[sl]);
                    const double slim2_pk = (tol_peak * s_pk_ref[sl]) * (tol_peak * s_pk_ref[sl]);
                    dc_buf.resize((size_t)4 * dl);
                    double dv_int = 0.0, ds_int = 0.0;
                    for (int gi_idx = 0; gi_idx < n_gl; ++gi_idx) {
                        const auto& gi = gl05[gi_idx];
                        const double* oR = &orig_R[sl][(size_t)gi_idx * 4 * dl];
                        std::memcpy(dc_buf.data(), oR, (size_t)4 * dl * sizeof(double));
                        const float* pf1 = &pf1_all[(size_t)gi_idx * r_keep * 4];
                        for (int k = 0; k < r_keep; ++k) {
                            const double a = pf1[4 * k + 0], b = pf1[4 * k + 1];
                            const double c = pf1[4 * k + 2], d = pf1[4 * k + 3];
                            const double* fk = &FR1[(size_t)k * dl];
                            for (int col = 0; col < dl; ++col) {
                                const double fv = fk[col];
                                dc_buf[0 * dl + col] -= a * fv;
                                dc_buf[1 * dl + col] -= b * fv;
                                dc_buf[2 * dl + col] -= c * fv;
                                dc_buf[3 * dl + col] -= d * fv;
                            }
                        }
                        if (gi.iv < iv_split) {
                            const float* pf2 = &pf2_all[(size_t)gi_idx * r_tail * 4];
                            for (int k = 0; k < r_tail; ++k) {
                                const double a = pf2[4 * k + 0], b = pf2[4 * k + 1];
                                const double c = pf2[4 * k + 2], d = pf2[4 * k + 3];
                                const double* fk = &FR2[(size_t)k * dl];
                                for (int col = 0; col < dl; ++col) {
                                    const double fv = fk[col];
                                    dc_buf[0 * dl + col] -= a * fv;
                                    dc_buf[1 * dl + col] -= b * fv;
                                    dc_buf[2 * dl + col] -= c * fv;
                                    dc_buf[3 * dl + col] -= d * fv;
                                }
                            }
                        }
                        for (int q = 0; q < 3; ++q) {
                            const double t1 = gi.t[q], t2 = t1 * t1, t3 = t2 * t1;
                            double dvn2 = 0.0, dsn2 = 0.0;
                            for (int col = 0; col < dl; ++col) {
                                const double a = dc_buf[0 * dl + col], b = dc_buf[1 * dl + col];
                                const double c = dc_buf[2 * dl + col], d = dc_buf[3 * dl + col];
                                const double dv = a + b * t1 + c * t2 + d * t3;
                                const double ds = (b + 2.0 * c * t1 + 3.0 * d * t2) * gi.ih;
                                dvn2 += dv * dv;
                                dsn2 += ds * ds;
                            }
                            if (dvn2 > vlim2_pk || dsn2 > slim2_pk) return false;
                            dv_int += gi.dmu[q] * dvn2;
                            ds_int += gi.dmu[q] * dsn2;
                        }
                        if (dv_int > vlim2_int || ds_int > slim2_int) return false;
                    }
                }
            }
            return true;
        };

        for (int grp = 0; grp < n_groups && hw16_ok; ++grp) {
            const auto& gb = groups[grp];
            auto& hg = hw16_groups[grp];
            const int pr = gb.prs[0];
            int rk = 0;
            const double s_thr = 1e-13 * std::max(gb.sig[0], 1e-30);
            while (rk < r_out && gb.sig[rk] > s_thr) ++rk;
            hg.rk = rk;
            if (rk == 0) { hw16_ok = false; break; }

            hg.M.assign((size_t)Jp_act * rk, 0.0);
            hg.B.assign((size_t)rk * Jp_act, 0.0);
            for (int k = 0; k < rk; ++k) {
                const double inv_s = 1.0 / gb.sig[k];
                for (int j = 0; j < Jp_act; ++j) {
                    double accM = 0.0, accB = 0.0;
                    for (int m = 0; m < Jp_act; ++m) {
                        const double wmk = gb.W[(size_t)m * Jp_act + k];
                        accM += gb.T[(size_t)j * Jp_act + m] * wmk;
                        accB += gb.L_g[(size_t)j * Jp_act + m] * wmk;
                    }
                    hg.M[(size_t)j * rk + k] = accM * inv_s;
                    hg.B[(size_t)k * Jp_act + j] = accB * inv_s;
                }
            }

            // Left endpoint derivatives at r_split^- = 2.500000 A (iv_split - 1, tau = 1)
            const float* row_L = spl + ((size_t)pr * I + (iv_split - 1)) * J * 4;
            std::vector<double> phi_ep[3];
            for (int m = 0; m < 3; ++m) phi_ep[m].resize(Jp_act);
            const double ih_l2 = ih_left * ih_left;
            for (int j = 0; j < Jp_act; ++j) {
                const double a = row_L[4 * j + 0], b = row_L[4 * j + 1], c = row_L[4 * j + 2], d = row_L[4 * j + 3];
                phi_ep[0][j] = a + b + c + d;
                phi_ep[1][j] = (b + 2.0 * c + 3.0 * d) * ih_left;
                phi_ep[2][j] = (2.0 * c + 6.0 * d) * ih_l2;
            }

            // 3-vector C^2 Hermite endpoint lock E_lock = qr([M^T phi0, M^T phi1, M^T phi2])
            std::vector<std::vector<double>> E_lock;
            for (int m = 0; m < 3; ++m) {
                std::vector<double> v(rk, 0.0);
                for (int k = 0; k < rk; ++k) {
                    double dot = 0.0;
                    for (int j = 0; j < Jp_act; ++j) dot += hg.M[(size_t)j * rk + k] * phi_ep[m][j];
                    v[k] = dot;
                }
                double n0 = 0.0;
                for (double x : v) n0 += x * x;
                n0 = std::sqrt(n0);
                if (n0 < 1e-15) continue;
                for (double& x : v) x /= n0;
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& e : E_lock) {
                        double dot = 0.0;
                        for (int k = 0; k < rk; ++k) dot += e[k] * v[k];
                        for (int k = 0; k < rk; ++k) v[k] -= dot * e[k];
                    }
                }
                double nr = 0.0;
                for (double x : v) nr += x * x;
                nr = std::sqrt(nr);
                if (nr > 1e-12) {
                    for (double& x : v) x /= nr;
                    E_lock.push_back(std::move(v));
                }
            }
            hg.n_lock = (int)E_lock.size();
            const int d_perp = rk - hg.n_lock;
            hg.U_tot.assign((size_t)rk * rk, 0.0);
            for (int c = 0; c < hg.n_lock; ++c)
                for (int i = 0; i < rk; ++i) hg.U_tot[(size_t)i * rk + c] = E_lock[c][i];

            if (d_perp > 0) {
                // Orthogonal complement Q_perp [rk x d_perp] with twice-reorthogonalized MGS cleanup
                std::vector<double> P_perp((size_t)rk * rk, 0.0);
                for (int i = 0; i < rk; ++i) P_perp[(size_t)i * rk + i] = 1.0;
                for (const auto& e : E_lock)
                    for (int i = 0; i < rk; ++i)
                        for (int j = 0; j < rk; ++j) P_perp[(size_t)i * rk + j] -= e[i] * e[j];
                std::vector<double> ev_q, U_q;
                sym_eigh_desc(rk, P_perp, ev_q, U_q);
                std::vector<double> Q_perp((size_t)rk * d_perp, 0.0);
                for (int c = 0; c < d_perp; ++c) {
                    std::vector<double> v(rk);
                    for (int i = 0; i < rk; ++i) v[i] = U_q[(size_t)i * rk + c];
                    for (int pass = 0; pass < 2; ++pass) {
                        for (const auto& e : E_lock) {
                            double dot = 0.0;
                            for (int i = 0; i < rk; ++i) dot += e[i] * v[i];
                            for (int i = 0; i < rk; ++i) v[i] -= dot * e[i];
                        }
                        for (int p = 0; p < c; ++p) {
                            double dot = 0.0;
                            for (int i = 0; i < rk; ++i) dot += Q_perp[(size_t)i * d_perp + p] * v[i];
                            for (int i = 0; i < rk; ++i) v[i] -= dot * Q_perp[(size_t)i * d_perp + p];
                        }
                    }
                    double nr = 0.0;
                    for (double x : v) nr += x * x;
                    nr = std::sqrt(std::max(nr, 1e-300));
                    for (int i = 0; i < rk; ++i) Q_perp[(size_t)i * d_perp + c] = v[i] / nr;
                }

                // G_C0-weighted outer-band Sobolev Gram in balanced (M, B) coordinates (where B G_C0 B^T = I_rk)
                std::vector<double> GM((size_t)Jp_act * rk, 0.0);
                for (int i = 0; i < Jp_act; ++i) {
                    const double* gi_row = &gb.G_phi_out[(size_t)i * Jp_act];
                    for (int k = 0; k < rk; ++k) {
                        double acc = 0.0;
                        for (int j = 0; j < Jp_act; ++j) acc += gi_row[j] * hg.M[(size_t)j * rk + k];
                        GM[(size_t)i * rk + k] = acc;
                    }
                }
                std::vector<double> G_bal((size_t)rk * rk, 0.0);
                for (int a = 0; a < rk; ++a)
                    for (int b = a; b < rk; ++b) {
                        double acc = 0.0;
                        for (int i = 0; i < Jp_act; ++i) acc += hg.M[(size_t)i * rk + a] * GM[(size_t)i * rk + b];
                        G_bal[(size_t)a * rk + b] = G_bal[(size_t)b * rk + a] = acc;
                    }
                std::vector<double> GQ((size_t)rk * d_perp, 0.0);
                for (int i = 0; i < rk; ++i)
                    for (int c = 0; c < d_perp; ++c) {
                        double acc = 0.0;
                        for (int j = 0; j < rk; ++j) acc += G_bal[(size_t)i * rk + j] * Q_perp[(size_t)j * d_perp + c];
                        GQ[(size_t)i * d_perp + c] = acc;
                    }
                std::vector<double> H_perp((size_t)d_perp * d_perp, 0.0);
                for (int a = 0; a < d_perp; ++a)
                    for (int b = a; b < d_perp; ++b) {
                        double acc = 0.0;
                        for (int i = 0; i < rk; ++i) acc += Q_perp[(size_t)i * d_perp + a] * GQ[(size_t)i * d_perp + b];
                        H_perp[(size_t)a * d_perp + b] = H_perp[(size_t)b * d_perp + a] = acc;
                    }
                std::vector<double> lam, V_perp;
                sym_eigh_desc(d_perp, H_perp, lam, V_perp);
                for (int i = 0; i < rk; ++i)
                    for (int c = 0; c < d_perp; ++c) {
                        double acc = 0.0;
                        for (int m = 0; m < d_perp; ++m)
                            acc += Q_perp[(size_t)i * d_perp + m] * V_perp[(size_t)m * d_perp + c];
                        hg.U_tot[(size_t)i * rk + (hg.n_lock + c)] = acc;
                    }
            }

            std::vector<std::vector<double>> orig_R;
            std::vector<double> v_rms_ref, s_rms_ref, v_pk_ref, s_pk_ref;
            build_group_orig_R(gb, orig_R, v_rms_ref, s_rms_ref, v_pk_ref, s_pk_ref);

            // Both 16-lane half-warp kernels execute all 16 lanes in SIMT lockstep at zero extra cost,
            // so certify directly at the full half-warp width min(16, r_out) for maximum accuracy.
            const int r_target = std::min(16, r_out);
            if (!cert_stage2_group(grp, std::min(r_target, rk), orig_R, v_rms_ref, s_rms_ref, v_pk_ref, s_pk_ref)) {
                hw16_ok = false;
                break;
            }
            hg.r_hw_min = std::min(r_target, rk);
        }

        if (hw16_ok) {
            hw16_active = true;
            hw16_r_out = std::min(16, r_out);
        }
    }

    // Project L0.spline by Q_r (or split C^2-locked Q1/Q2 under hw16) and L0.first_C0_l by R_r @ (B @ C0_l)
    // W1B-RADIAL-1 Fix (a): expand Ptab -> S*S ordered (snd, rcv) slabs when per_pair_qst && psym == 1.
    const int J_new = r_out + 1;
    const int Ptab_out = per_pair_qst ? (S * S) : Ptab;
    const int psym_out = (per_pair_qst && psym == 1) ? 0 : psym;
    std::vector<float> new_spl((size_t)Ptab_out * I * J_new * 4, 0.0f);
    const size_t c0_rows = per_pair_qst ? (size_t)S * S * r_out : (size_t)S * r_out;
    std::vector<std::vector<float>> new_c0(4);
    for (int l = 0; l < 4; ++l) new_c0[l].assign(c0_rows * nc[l], 0.0f);

    for (int grp = 0; grp < n_groups; ++grp) {
        const auto& gb = groups[grp];
        std::vector<std::pair<int, int>> pr_map;  // (pr_in, pr_out)
        if (shared_basis) {
            for (int p = 0; p < Ptab_out; ++p) pr_map.push_back({one_table ? 0 : p, p});
        } else if (per_pair_qst) {
            pr_map.push_back({gb.prs[0], grp});
        } else {
            for (int p : gb.prs) pr_map.push_back({p, p});
        }

        const bool use_hw16_grp = hw16_active && hw16_r_out < hw16_groups[grp].rk;
        if (use_hw16_grp) {
            const auto& hg = hw16_groups[grp];
            const int rk = hg.rk;
            const int r_keep = hw16_r_out;
            const int r_tail = rk - r_keep;
            std::vector<double> M1((size_t)Jp_act * r_keep, 0.0), M2((size_t)Jp_act * r_tail, 0.0);
            for (int j = 0; j < Jp_act; ++j) {
                const double* mj = &hg.M[(size_t)j * rk];
                double* d1 = &M1[(size_t)j * r_keep];
                double* d2 = &M2[(size_t)j * r_tail];
                for (int m = 0; m < rk; ++m) {
                    const double v = mj[m];
                    const double* um = &hg.U_tot[(size_t)m * rk];
                    for (int k = 0; k < r_keep; ++k) d1[k] += v * um[k];
                    for (int k = 0; k < r_tail; ++k) d2[k] += v * um[r_keep + k];
                }
            }
            std::vector<double> Q1, R1, Q2, R2;
            thin_qr_mgs(Jp_act, r_keep, M1, Q1, R1);
            thin_qr_mgs(Jp_act, r_tail, M2, Q2, R2);

            for (const auto& pm : pr_map) {
                const int pr_in = pm.first;
                const int pr_out = pm.second;
                if (one_table && pr_out > 0) {
                    std::memcpy(&new_spl[(size_t)pr_out * I * J_new * 4], &new_spl[0], (size_t)I * J_new * 4 * sizeof(float));
                    continue;
                }
                for (int iv = 0; iv < I; ++iv) {
                    const float* src_row = spl + ((size_t)pr_in * I + iv) * J * 4;
                    float* dst_row = &new_spl[((size_t)pr_out * I + iv) * J_new * 4];
                    for (int k = 0; k < r_keep; ++k) {
                        double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                        for (int j = 0; j < Jp_act; ++j) {
                            const double qjk = Q1[(size_t)j * r_keep + k];
                            c0 += (double)src_row[4 * j + 0] * qjk;
                            c1 += (double)src_row[4 * j + 1] * qjk;
                            c2 += (double)src_row[4 * j + 2] * qjk;
                            c3 += (double)src_row[4 * j + 3] * qjk;
                        }
                        dst_row[4 * k + 0] = (float)c0; dst_row[4 * k + 1] = (float)c1;
                        dst_row[4 * k + 2] = (float)c2; dst_row[4 * k + 3] = (float)c3;
                    }
                    if (iv < iv_split) {
                        for (int k = 0; k < r_tail; ++k) {
                            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                            for (int j = 0; j < Jp_act; ++j) {
                                const double qjk = Q2[(size_t)j * r_tail + k];
                                c0 += (double)src_row[4 * j + 0] * qjk;
                                c1 += (double)src_row[4 * j + 1] * qjk;
                                c2 += (double)src_row[4 * j + 2] * qjk;
                                c3 += (double)src_row[4 * j + 3] * qjk;
                            }
                            const int dk = r_keep + k;
                            dst_row[4 * dk + 0] = (float)c0; dst_row[4 * dk + 1] = (float)c1;
                            dst_row[4 * dk + 2] = (float)c2; dst_row[4 * dk + 3] = (float)c3;
                        }
                    }
                    // Columns [r_keep .. r_out-1] stay 0.0f on iv >= iv_split
                    for (int c = 0; c < 4; ++c) dst_row[4 * r_out + c] = src_row[4 * (J - 1) + c];
                }
            }
            const size_t recv_base = per_pair_qst ? (size_t)(grp % S) * S * r_out : 0;
            for (int s : gb.senders) {
                for (int l = 0; l < 4; ++l) {
                    const int ncol = nc[l];
                    std::vector<double> BC((size_t)rk * ncol, 0.0);
                    for (int k = 0; k < rk; ++k)
                        for (int c = 0; c < ncol; ++c) {
                            double acc = 0.0;
                            for (int j = 0; j < Jp_act; ++j)
                                acc += hg.B[(size_t)k * Jp_act + j] * (double)c0_ptr[l][((size_t)s * Jp + j) * ncol + c];
                            BC[(size_t)k * ncol + c] = acc;
                        }
                    std::vector<double> C1((size_t)r_keep * ncol, 0.0), C2((size_t)r_tail * ncol, 0.0);
                    for (int m = 0; m < rk; ++m) {
                        const double* um = &hg.U_tot[(size_t)m * rk];
                        const double* bcm = &BC[(size_t)m * ncol];
                        for (int k = 0; k < r_keep; ++k) {
                            const double u = um[k];
                            double* dst = &C1[(size_t)k * ncol];
                            for (int c = 0; c < ncol; ++c) dst[c] += u * bcm[c];
                        }
                        for (int k = 0; k < r_tail; ++k) {
                            const double u = um[r_keep + k];
                            double* dst = &C2[(size_t)k * ncol];
                            for (int c = 0; c < ncol; ++c) dst[c] += u * bcm[c];
                        }
                    }
                    for (int k = 0; k < r_keep; ++k) {
                        float* dst = &new_c0[l][(recv_base + (size_t)s * r_out + k) * ncol];
                        for (int c = 0; c < ncol; ++c) {
                            double acc = 0.0;
                            for (int m = k; m < r_keep; ++m) acc += R1[(size_t)k * r_keep + m] * C1[(size_t)m * ncol + c];
                            dst[c] = (float)acc;
                        }
                    }
                    for (int k = 0; k < r_tail; ++k) {
                        float* dst = &new_c0[l][(recv_base + (size_t)s * r_out + r_keep + k) * ncol];
                        for (int c = 0; c < ncol; ++c) {
                            double acc = 0.0;
                            for (int m = k; m < r_tail; ++m) acc += R2[(size_t)k * r_tail + m] * C2[(size_t)m * ncol + c];
                            dst[c] = (float)acc;
                        }
                    }
                }
            }
        } else {
            int rk = 0;
            const double s_thr = 1e-13 * std::max(gb.sig[0], 1e-30);
            while (rk < r_out && gb.sig[rk] > s_thr) ++rk;
            std::vector<double> M((size_t)Jp_act * rk, 0.0), B((size_t)rk * Jp_act, 0.0);
            for (int k = 0; k < rk; ++k) {
                const double inv_s = 1.0 / gb.sig[k];
                for (int j = 0; j < Jp_act; ++j) {
                    double accM = 0.0, accB = 0.0;
                    for (int m = 0; m < Jp_act; ++m) {
                        const double wmk = gb.W[(size_t)m * Jp_act + k];
                        accM += gb.T[(size_t)j * Jp_act + m] * wmk;
                        accB += gb.L_g[(size_t)j * Jp_act + m] * wmk;
                    }
                    M[(size_t)j * rk + k] = accM * inv_s;
                    B[(size_t)k * Jp_act + j] = accB * inv_s;
                }
            }
            std::vector<double> Q_r, R_r;
            thin_qr_mgs(Jp_act, rk, M, Q_r, R_r);

            for (const auto& pm : pr_map) {
                const int pr_in = pm.first;
                const int pr_out = pm.second;
                if (one_table && pr_out > 0) {
                    std::memcpy(&new_spl[(size_t)pr_out * I * J_new * 4], &new_spl[0], (size_t)I * J_new * 4 * sizeof(float));
                    continue;
                }
                for (int iv = 0; iv < I; ++iv) {
                    const float* src_row = spl + ((size_t)pr_in * I + iv) * J * 4;
                    float* dst_row = &new_spl[((size_t)pr_out * I + iv) * J_new * 4];
                    for (int k = 0; k < rk; ++k) {
                        double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                        for (int j = 0; j < Jp_act; ++j) {
                            const double qjk = Q_r[(size_t)j * rk + k];
                            c0 += (double)src_row[4 * j + 0] * qjk;
                            c1 += (double)src_row[4 * j + 1] * qjk;
                            c2 += (double)src_row[4 * j + 2] * qjk;
                            c3 += (double)src_row[4 * j + 3] * qjk;
                        }
                        dst_row[4 * k + 0] = (float)c0;
                        dst_row[4 * k + 1] = (float)c1;
                        dst_row[4 * k + 2] = (float)c2;
                        dst_row[4 * k + 3] = (float)c3;
                    }
                    for (int c = 0; c < 4; ++c) dst_row[4 * r_out + c] = src_row[4 * (J - 1) + c];
                }
            }
            // Project raw unfolded C0_l via R_r @ (B @ C0_l) in two steps (zero 1/sig blowup!)
            // generic.cu folds W_skip_msg[t] onto L0.first_C0_l when L->skip_folded == 1.
            const size_t recv_base = per_pair_qst ? (size_t)(grp % S) * S * r_out : 0;
            for (int s : gb.senders) {
                for (int l = 0; l < 4; ++l) {
                    const int ncol = nc[l];
                    std::vector<double> BC((size_t)rk * ncol, 0.0);
                    for (int k = 0; k < rk; ++k)
                        for (int c = 0; c < ncol; ++c) {
                            double acc = 0.0;
                            for (int j = 0; j < Jp_act; ++j)
                                acc += B[(size_t)k * Jp_act + j] * (double)c0_ptr[l][((size_t)s * Jp + j) * ncol + c];
                            BC[(size_t)k * ncol + c] = acc;
                        }
                    for (int k = 0; k < rk; ++k) {
                        float* dst = &new_c0[l][(recv_base + (size_t)s * r_out + k) * ncol];
                        for (int c = 0; c < ncol; ++c) {
                            double acc = 0.0;
                            for (int m = k; m < rk; ++m) acc += R_r[(size_t)k * rk + m] * BC[(size_t)m * ncol + c];
                            dst[c] = (float)acc;
                        }
                    }
                }
            }
        }
    }

    {
        auto& ent = entries.at("L0.spline");
        ent.dims = {(uint64_t)Ptab_out, (uint64_t)I, (uint64_t)J_new, 4};
        ent.data.resize(new_spl.size() * sizeof(float));
        std::memcpy(ent.data.data(), new_spl.data(), ent.data.size());
    }
    for (int l = 0; l < 4; ++l) {
        auto& ent = entries.at("L0.first_C0_" + std::to_string(l));
        if (per_pair_qst)
            ent.dims = {(uint64_t)S, (uint64_t)((size_t)S * r_out), (uint64_t)nc[l]};
        else
            ent.dims = {(uint64_t)((size_t)S * r_out), (uint64_t)nc[l]};
        ent.data.resize(new_c0[l].size() * sizeof(float));
        std::memcpy(ent.data.data(), new_c0[l].data(), ent.data.size());
    }
    meta["L0.J"] = std::to_string(J_new);
    if (per_pair_qst) meta["L0.first_C0_recv"] = "1";
    if (psym_out != psym) meta["L0.pair_sym"] = std::to_string(psym_out);
    if (hw16_active) {
        meta["L0.hw16_iv_split"] = std::to_string(iv_split);
        meta["L0.hw16_r_out"] = std::to_string(hw16_r_out);
    }
    if (std::getenv("LOUP_DEBUG_SPLINE") || std::getenv("LOUP_DEBUG_LAB")) {
        const int k0_new = ((S * r_out + 15) / 16) * 16;
        if (sobolev) {
            std::fprintf(stderr,
                         "[loupmd] L0 radial compact (sobolev/%s%s): Jp %d -> %d, K0 -> %d "
                         "(tol_rms=%.2e, tol_pk=%.2e, r_floor=%.2f, S=%d, psym=%d->%d, c0_recv=%d, one_table=%d, "
                         "hw16=%d[iv=%d,r_out=%d])\n",
                         shared_basis ? "shared" : (per_pair_qst ? "per-pair-qst" : "per-sender"),
                         rel_r2dr ? "+rel_r2dr+Wsk" : "+r2dr",
                         Jp_act, r_out, k0_new, tol_rms, tol_peak, r_floor, S, psym, psym_out,
                         per_pair_qst ? 1 : 0, one_table ? 1 : 0,
                         hw16_active ? 1 : 0, hw16_active ? iv_split : 0, hw16_active ? hw16_r_out : 0);
        } else {
            std::fprintf(stderr, "[loupmd] L0 radial compact (%s): Jp %d -> %d, K0 -> %d (tol=%.1e, S=%d, psym=%d, one_table=%d)\n",
                         shared_basis ? "shared" : (per_pair_qst ? "per-pair-qst" : "per-sender"),
                         Jp_act, r_out, k0_new, tol, S, psym, one_table ? 1 : 0);
        }
    }
}


// ALG-1: 0-ULP Load-Time Homogeneous gprod Gauge (D_gate + D_prod + D_y + D_fm, NO Snake-Pi).
// Pure power-of-2 (ldexp) diagonal conjugation applied BEFORE GenericModel runs setup_chain_fold /
// setup_lr_fold / ro_folded. Exact 0-ULP mantissa preservation in FP32/FP64 even at 0.50-0.65 A contacts.
// Squeezes POLAR-1-S max|dmsgf| 7.3x (< binary16 2^12 limit) and balances MH-1/OMOL/POLAR channel scales.
void apply_alg1_gauge(std::map<std::string, BundleEntry>& entries, const std::map<std::string, std::string>& meta) {
    const char* alg_env = std::getenv("LOUP_ALG1_GAUGE");
    if (alg_env && alg_env[0] == '0') return;
    auto it_arch = meta.find("arch");
    if (it_arch == meta.end() || it_arch->second != "generic") return;
    if (!meta.count("n_layers")) return;
    const int n_layers = (int)parse_int(meta.at("n_layers"));
    const bool has_lr = meta.count("has_lr") && parse_int(meta.at("has_lr")) != 0;
    // Apply by default ONLY to PolarLR models (POLAR-1-S/M/L) where ALG-1 squeezes max|dmsgf| 7.3x
    // without disturbing fixed-scale hgemm2 split scales on non-LR models (e.g. MH-1).
    const bool force_all = alg_env && std::strcmp(alg_env, "all") == 0;
    if (!has_lr && !force_all) return;

    auto lookup_nu = [](const std::string& sig, int B) -> std::vector<int> {
        static const int nu_4715[5] = {1, 2, 2, 2, 2};
        static const int nu_6f19[15] = {1, 2, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 2};
        static const int nu_ae0a[13] = {1, 2, 3, 2, 3, 2, 3, 2, 3, 3, 3, 3, 3};
        static const int nu_00dc[49] = {
            1, 2, 3, 2, 3, 2, 3, 2, 3, 3, 3, 3, 3,
            1, 3, 3, 3, 3, 2, 3, 3, 3, 3, 2, 3, 3, 3, 2, 3,
            1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3
        };
        if (sig == "4715eda4cc3ebda5" && B == 5) return std::vector<int>(nu_4715, nu_4715 + 5);
        if (sig == "6f194247389dfa5c" && B == 15) return std::vector<int>(nu_6f19, nu_6f19 + 15);
        if (sig == "ae0a447b65f4fcd4" && B == 13) return std::vector<int>(nu_ae0a, nu_ae0a + 13);
        if (sig == "dd662f9d3a2b5b2b" && B == 29) return std::vector<int>(nu_00dc, nu_00dc + 29);
        if (sig == "00dc9085957f7969" && B == 49) return std::vector<int>(nu_00dc, nu_00dc + 49);
        return {};
    };

    auto get_f32_mut = [&](const std::string& name, float*& ptr, size_t& rows, size_t& cols) -> bool {
        auto it = entries.find(name);
        if (it == entries.end() || it->second.dtype != DType::F32 || it->second.dims.size() < 2) return false;
        cols = (size_t)it->second.dims.back();
        rows = it->second.count() / std::max<size_t>(cols, 1);
        ptr = reinterpret_cast<float*>(it->second.data.data());
        return cols > 0 && rows > 0;
    };

    auto col_norms = [](const float* M, size_t R, size_t C) {
        std::vector<double> n2(C, 0.0);
        for (size_t r = 0; r < R; ++r) {
            const float* row = M + r * C;
            for (size_t c = 0; c < C; ++c) n2[c] += (double)row[c] * (double)row[c];
        }
        for (size_t c = 0; c < C; ++c) n2[c] = std::max(std::sqrt(n2[c]), 1e-12);
        return n2;
    };
    auto row_norms = [](const float* M, size_t R, size_t C) {
        std::vector<double> n2(R, 0.0);
        for (size_t r = 0; r < R; ++r) {
            const float* row = M + r * C;
            double s = 0.0;
            for (size_t c = 0; c < C; ++c) s += (double)row[c] * (double)row[c];
            n2[r] = std::max(std::sqrt(s), 1e-12);
        }
        return n2;
    };
    auto scale_cols = [](float* M, size_t R, size_t C, const std::vector<int>& exps) {
        for (size_t r = 0; r < R; ++r) {
            float* row = M + r * C;
            for (size_t c = 0; c < C; ++c) {
                if (exps[c] != 0 && row[c] != 0.0f) row[c] = std::ldexp(row[c], exps[c]);
            }
        }
    };
    auto scale_rows = [](float* M, size_t R, size_t C, const std::vector<int>& exps) {
        for (size_t r = 0; r < R; ++r) {
            if (exps[r] == 0) continue;
            float* row = M + r * C;
            for (size_t c = 0; c < C; ++c) {
                if (row[c] != 0.0f) row[c] = std::ldexp(row[c], exps[r]);
            }
        }
    };

    for (int t = 0; t < n_layers; ++t) {
        const std::string p = "L" + std::to_string(t) + ".";
        if (!meta.count(p + "kind") || parse_int(meta.at(p + "kind")) != 4) continue;
        if (!meta.count(p + "gate_C") || !meta.count(p + "lmax_out") || !meta.count(p + "lmax_x")) continue;
        if (!meta.count(p + "prod_sig") || !meta.count(p + "prod_segments_w")) continue;
        const int C = (int)parse_int(meta.at(p + "gate_C"));
        const int lo = (int)parse_int(meta.at(p + "lmax_out"));
        const int lx = (int)parse_int(meta.at(p + "lmax_x"));
        const bool is_first = meta.count(p + "first_hidden") && parse_int(meta.at(p + "first_hidden")) != 0;
        const int B = (int)parse_int(meta.at(p + "prod_segments_w"));
        const std::vector<int> nus = lookup_nu(meta.at(p + "prod_sig"), B);
        if (nus.empty()) continue;
        int nu_max = 1;
        for (int v : nus) nu_max = std::max(nu_max, v);

        // Verify all required tensors exist before mutating any weight
        bool ok = entries.count(p + "prod_w") && entries.at(p + "prod_w").dtype == DType::F32 &&
                  entries.at(p + "prod_w").dims.size() == 3 && (int)entries.at(p + "prod_w").dims[1] == B &&
                  (int)entries.at(p + "prod_w").dims[2] == C;
        for (int l = 0; l < 4 && ok; ++l) {
            float* ptr = nullptr; size_t r = 0, c = 0;
            ok = get_f32_mut(p + "W_2_" + std::to_string(l), ptr, r, c) && r == (size_t)C && c == (size_t)C;
        }
        for (int l = 0; l <= lo && ok; ++l) {
            float* ptr = nullptr; size_t r = 0, c = 0;
            ok = get_f32_mut(p + "W_p_" + std::to_string(l), ptr, r, c) && r == (size_t)C;
        }
        for (int l = 1; l < 4 && ok; ++l) {
            float* ptr = nullptr; size_t r = 0, c = 0;
            const std::string wn = p + (is_first ? "first_C0_" : "W_lin_") + std::to_string(l);
            ok = get_f32_mut(wn, ptr, r, c) && c == (size_t)C;
            if (ok && l <= lx && entries.count(p + "W_res_" + std::to_string(l))) {
                ok = get_f32_mut(p + "W_res_" + std::to_string(l), ptr, r, c) && c == (size_t)C;
            }
        }
        if (!ok) continue;

        // 1. D_gate[l] (l=1..3): equilibrate ||W_lin[:,c]|| and ||W_2[c,:]||
        std::vector<int> dg[4];
        for (int l = 1; l < 4; ++l) {
            float *wlin = nullptr, *w2 = nullptr; size_t rl = 0, cl = 0, r2 = 0, c2 = 0;
            const std::string wn = p + (is_first ? "first_C0_" : "W_lin_") + std::to_string(l);
            get_f32_mut(wn, wlin, rl, cl);
            get_f32_mut(p + "W_2_" + std::to_string(l), w2, r2, c2);
            const auto c_wl = col_norms(wlin, rl, cl);
            const auto r_w2 = row_norms(w2, r2, c2);
            dg[l].resize(C, 0);
            for (int c = 0; c < C; ++c) {
                int s = (int)std::llround(0.5 * std::log2(r_w2[c] / c_wl[c]));
                dg[l][c] = std::max(-6, std::min(6, s));
            }
        }

        // 2. D_y (m[c]) and D_prod (k[c]) with strict FP32 exponent safety guard
        auto& e_pw = entries.at(p + "prod_w");
        const size_t Sp = (size_t)e_pw.dims[0];
        float* pw = reinterpret_cast<float*>(e_pw.data.data());
        std::vector<double> pw_max(C, 1e-30), wp_max(C, 1e-30), w2_col(C, 1e-30);
        for (size_t s = 0; s < Sp; ++s) {
            for (int b = 0; b < B; ++b) {
                const float* row = pw + (s * B + b) * C;
                for (int c = 0; c < C; ++c) pw_max[c] = std::max(pw_max[c], (double)std::fabs(row[c]));
            }
        }
        for (int l = 0; l <= lo; ++l) {
            float* wp = nullptr; size_t rp = 0, cp = 0;
            get_f32_mut(p + "W_p_" + std::to_string(l), wp, rp, cp);
            const auto rn = row_norms(wp, rp, cp);
            for (int c = 0; c < C; ++c) wp_max[c] = std::max(wp_max[c], rn[c]);
        }
        for (int l = 0; l < 4; ++l) {
            float* w2 = nullptr; size_t r2 = 0, c2 = 0;
            get_f32_mut(p + "W_2_" + std::to_string(l), w2, r2, c2);
            const auto cn = col_norms(w2, r2, c2);
            for (int c = 0; c < C; ++c) w2_col[c] = std::max(w2_col[c], cn[c]);
        }

        std::vector<int> m_exp(C, 0), k_exp(C, 0);
        const bool uniform_k = has_lr && n_layers > 1;  // Phase 2 Lock: uniform shift on POLAR-1-M/L
        const int lr_shift = has_lr ? 2 : 1;
        for (int c = 0; c < C; ++c) {
            double nz_min = 1e300, nz_max = 0.0;
            for (size_t s = 0; s < Sp; ++s) {
                for (int b = 0; b < B; ++b) {
                    const double v = std::fabs((double)pw[(s * B + b) * C + c]);
                    if (v > 0.0) { nz_min = std::min(nz_min, v); nz_max = std::max(nz_max, v); }
                }
            }
            if (nz_max == 0.0) { k_exp[c] = 0; m_exp[c] = 0; continue; }
            int mc = (int)std::llround(0.5 * std::log2(wp_max[c] / pw_max[c]));
            mc = std::max(-10, std::min(10, mc));
            int kc = uniform_k ? 2
                               : ((int)std::llround(0.25 * std::log2(std::max(pw_max[c] * wp_max[c], 1e-30) / w2_col[c])) + lr_shift);
            kc = std::max(-2, std::min(4, kc));
            const int min_e = (int)std::floor(std::log2(nz_min));
            const int max_e = (int)std::ceil(std::log2(nz_max));
            if (min_e - kc * nu_max + mc < -100) {
                const int delta = -100 - (min_e - kc * nu_max + mc);
                mc = std::min(10, mc + delta);
                if (min_e - kc * nu_max + mc < -100) {
                    kc = std::max(-2, (int)std::floor((double)(min_e + mc + 100) / (double)nu_max));
                }
            }
            if (max_e - kc + mc > 100) kc = std::min(4, kc + 2);
            m_exp[c] = mc;
            k_exp[c] = kc;
        }

        // Apply D_gate[1..3]
        for (int l = 1; l < 4; ++l) {
            float* ptr = nullptr; size_t r = 0, c = 0;
            const std::string wn = p + (is_first ? "first_C0_" : "W_lin_") + std::to_string(l);
            get_f32_mut(wn, ptr, r, c);
            scale_cols(ptr, r, c, dg[l]);
            if (l <= lx && get_f32_mut(p + "W_res_" + std::to_string(l), ptr, r, c)) {
                scale_cols(ptr, r, c, dg[l]);
            }
        }
        // Apply -D_gate[l] (rows) and +D_prod (cols) to W_2[l]
        for (int l = 0; l < 4; ++l) {
            float* w2 = nullptr; size_t r2 = 0, c2 = 0;
            get_f32_mut(p + "W_2_" + std::to_string(l), w2, r2, c2);
            for (int r = 0; r < C; ++r) {
                const int neg_dg = (l >= 1) ? -dg[l][r] : 0;
                float* row = w2 + (size_t)r * C;
                for (int c = 0; c < C; ++c) {
                    const int sh = neg_dg + k_exp[c];
                    if (sh != 0 && row[c] != 0.0f) row[c] = std::ldexp(row[c], sh);
                }
            }
        }
        // Apply -k*nu_b + m to prod_w
        for (size_t s = 0; s < Sp; ++s) {
            for (int b = 0; b < B; ++b) {
                float* row = pw + (s * B + b) * C;
                const int nu_b = nus[b];
                for (int c = 0; c < C; ++c) {
                    const int sh = -k_exp[c] * nu_b + m_exp[c];
                    if (sh != 0 && row[c] != 0.0f) row[c] = std::ldexp(row[c], sh);
                }
            }
        }
        // Apply -m to W_p[0..lo] rows
        std::vector<int> neg_m(C);
        for (int c = 0; c < C; ++c) neg_m[c] = -m_exp[c];
        for (int l = 0; l <= lo; ++l) {
            float* wp = nullptr; size_t rp = 0, cp = 0;
            get_f32_mut(p + "W_p_" + std::to_string(l), wp, rp, cp);
            scale_rows(wp, rp, cp, neg_m);
        }
    }

    // 3. PolarLR D_fm[l] (NO Snake-Pi): balance LR.mix_{t}_{l} cols vs LR.u{i}.Wnf_l @ dot_l^T rows
    if (has_lr && meta.count("LR.C") && meta.count("LR.lmax") && meta.count("LR.n_rec")) {
        const int C_lr = (int)parse_int(meta.at("LR.C"));
        const int lmax = (int)parse_int(meta.at("LR.lmax"));
        const int n_rec = (int)parse_int(meta.at("LR.n_rec"));
        for (int l = 0; l <= lmax; ++l) {
            bool ok = true;
            std::vector<double> mix_c(C_lr, 1e-12), wnf_r(C_lr, 1e-12);
            for (int t = 0; t < n_layers && ok; ++t) {
                float* M = nullptr; size_t r = 0, c = 0;
                ok = get_f32_mut("LR.mix_" + std::to_string(t) + "_" + std::to_string(l), M, r, c) && c == (size_t)C_lr;
                if (ok) {
                    const auto cn = col_norms(M, r, c);
                    for (int k = 0; k < C_lr; ++k) mix_c[k] = std::max(mix_c[k], cn[k]);
                }
            }
            for (int i = 0; i < n_rec && ok; ++i) {
                const std::string lp = "LR.u" + std::to_string(i) + ".";
                float *Wnf = nullptr, *dot = nullptr; size_t rw = 0, cw = 0, rd = 0, cd = 0;
                ok = get_f32_mut(lp + "Wnf_" + std::to_string(l), Wnf, rw, cw) &&
                     get_f32_mut(lp + "dot_" + std::to_string(l), dot, rd, cd) &&
                     rw == (size_t)C_lr && rd == (size_t)C_lr && cw == cd;
                if (ok && l <= 1) {
                    float* tpo = nullptr; size_t rt = 0, ct = 0;
                    ok = get_f32_mut(lp + "tpo_" + std::to_string(l), tpo, rt, ct) && rt == (size_t)C_lr;
                }
                if (ok) {
                    // Row norm of Wnf_l @ dot_l^T
                    const auto rn_w = row_norms(Wnf, rw, cw);
                    const auto cn_d = col_norms(dot, rd, cd);
                    double d_rms = 0.0;
                    for (size_t k = 0; k < cd; ++k) d_rms += cn_d[k] * cn_d[k];
                    d_rms = std::sqrt(std::max(d_rms / std::max<size_t>(cd, 1), 1e-24));
                    for (int r = 0; r < C_lr; ++r) wnf_r[r] = std::max(wnf_r[r], rn_w[r] * d_rms);
                }
            }
            if (!ok) continue;
            std::vector<int> p_fm(C_lr, 0), neg_p(C_lr, 0);
            for (int c = 0; c < C_lr; ++c) {
                int s = (int)std::llround(0.5 * std::log2(wnf_r[c] / mix_c[c]));
                p_fm[c] = std::max(-4, std::min(4, s));
                neg_p[c] = -p_fm[c];
            }
            for (int t = 0; t < n_layers; ++t) {
                float* M = nullptr; size_t r = 0, c = 0;
                get_f32_mut("LR.mix_" + std::to_string(t) + "_" + std::to_string(l), M, r, c);
                scale_cols(M, r, c, p_fm);
            }
            for (int i = 0; i < n_rec; ++i) {
                const std::string lp = "LR.u" + std::to_string(i) + ".";
                float* ptr = nullptr; size_t r = 0, c = 0;
                get_f32_mut(lp + "dot_" + std::to_string(l), ptr, r, c);
                scale_rows(ptr, r, c, neg_p);
                get_f32_mut(lp + "Wnf_" + std::to_string(l), ptr, r, c);
                scale_rows(ptr, r, c, neg_p);
                if (l <= 1 && get_f32_mut(lp + "tpo_" + std::to_string(l), ptr, r, c)) {
                    scale_rows(ptr, r, c, neg_p);
                }
            }
        }
    }
    if (std::getenv("LOUP_DEBUG_LAB")) {
        std::fprintf(stderr, "[loupmd] ALG-1 0-ULP homogeneous gprod gauge applied (n_layers=%d, has_lr=%d)\n",
                     n_layers, (int)has_lr);
    }
}

#ifndef LOUP_CONV_TABLE_FP32
// R5 #4: Load-time coarsened C^0-quadratic L1+ radial tables on r >= 1.5 A under LOUP_LOW_PRECISION=1.
// Writes exact quadratic coefficients (c3 = 0) interpolating (v_left, v_mid, v_right) of each coarsened
// interval for radial columns so GenericModel's CUBIC_PACKED8 check passes trivially and its lp_table /
// lp_table4 sweep produces the exact Coarse_k2 C^0-quadratic table with zero generic.cu edits.
void coarsen_lp_splines(std::map<std::string, BundleEntry>& entries, std::map<std::string, std::string>& meta) {
    bool lp_on = false;
    if (const char* e = std::getenv("LOUP_LAB_CONV_LP"); e && e[0]) {
        lp_on = (std::strcmp(e, "tbl") == 0 || std::strcmp(e, "h2bwd") == 0 || std::strcmp(e, "h2") == 0);
    } else if (const char* lp = std::getenv("LOUP_LOW_PRECISION"); lp && lp[0] &&
               std::strcmp(lp, "0") != 0 && std::strcmp(lp, "off") != 0 && std::strcmp(lp, "false") != 0) {
        lp_on = true;
    }
    if (!lp_on) return;

    int k_fac = 2;
    if (const char* ce = std::getenv("LOUP_LP_COARSE"); ce && ce[0]) {
        if (std::strcmp(ce, "0") == 0 || std::strcmp(ce, "1") == 0 || std::strcmp(ce, "off") == 0) return;
        k_fac = std::atoi(ce);
        if (k_fac < 2 || k_fac > 8) return;
    }
    auto it_arch = meta.find("arch");
    if (it_arch == meta.end() || it_arch->second != "generic") return;
    if (!meta.count("n_layers")) return;
    const int n_layers = (int)parse_int(meta.at("n_layers"));
    const char* pe = std::getenv("LOUP_CONV_PRUNE");
    const bool allow_prune = !(pe && pe[0] == '0');

    for (int t = 0; t < n_layers; ++t) {
        const std::string p = "L" + std::to_string(t) + ".";
        if (meta.count(p + "first_hidden") && parse_int(meta.at(p + "first_hidden")) != 0) continue;
        if (!meta.count(p + "C_x") || !meta.count(p + "lmax_x") || !meta.count(p + "n_paths")) continue;
        const int Cx_l = (int)parse_int(meta.at(p + "C_x"));
        const int lx_l = (int)parse_int(meta.at(p + "lmax_x"));
        const int np_l = (int)parse_int(meta.at(p + "n_paths"));
        const char* lx2_lp_env = std::getenv("LOUP_LX2_LP");
        const bool lx2_lp_ok = !(lx2_lp_env && lx2_lp_env[0] == '0');
        const bool ok_l1 = (lx_l == 1 && Cx_l == 128 && np_l == 10);
        const bool ok_l2 = lx2_lp_ok && (lx_l == 2 && (Cx_l == 128 || Cx_l == 224) && np_l == 17);
        if (!ok_l1 && !ok_l2) continue;
        if (!entries.count(p + "grid") || !entries.count(p + "spline")) continue;

        if (allow_prune) {
            bool dead = true;
            for (int l = 1; l < 4 && dead; ++l) {
                auto itw = entries.find(p + "W_lin_" + std::to_string(l));
                if (itw == entries.end() || itw->second.dtype != DType::F32) { dead = false; break; }
                const float* w = reinterpret_cast<const float*>(itw->second.data.data());
                const size_t nw = itw->second.count();
                for (size_t i = 0; i < nw; ++i)
                    if (w[i] != 0.0f) { dead = false; break; }
            }
            if (dead) continue;
        }

        auto& e_grid = entries.at(p + "grid");
        auto& e_spl = entries.at(p + "spline");
        if (e_grid.dtype != DType::F64 || e_grid.dims.size() != 2 || e_grid.dims[1] != 3) continue;
        if (e_spl.dtype != DType::F32 || e_spl.dims.size() != 4 || e_spl.dims[3] != 4) continue;

        const int nb = (int)e_grid.dims[0];
        const int Ptab = (int)e_spl.dims[0];
        const int I_old = (int)e_spl.dims[1];
        const int Q1 = (int)e_spl.dims[2];
        const int Q = np_l * Cx_l;
        if (Q1 < Q || nb < 1 || nb > 8) continue;

        const double* g_old = reinterpret_cast<const double*>(e_grid.data.data());
        std::vector<double> g_new((size_t)nb * 3);
        std::vector<int> off_old(nb), cnt_old(nb), off_new(nb), cnt_new(nb);
        int cur_old = 0, cur_new = 0;
        bool changed = false;
        for (int b = 0; b < nb; ++b) {
            const double a0 = g_old[3 * b], b0 = g_old[3 * b + 1];
            const int n0 = (int)g_old[3 * b + 2];
            int n1 = n0;
            if (a0 >= 1.5 - 1e-9 && n0 >= 2) {
                n1 = std::max(1, (n0 + k_fac - 1) / k_fac);
                if (n1 < n0) changed = true;
            }
            g_new[3 * b + 0] = a0;
            g_new[3 * b + 1] = b0;
            g_new[3 * b + 2] = (double)n1;
            off_old[b] = cur_old;
            cnt_old[b] = n0;
            off_new[b] = cur_new;
            cnt_new[b] = n1;
            cur_old += n0;
            cur_new += n1;
        }
        if (!changed || cur_old != I_old) continue;

        const float* spl_old = reinterpret_cast<const float*>(e_spl.data.data());
        std::vector<float> spl_new((size_t)Ptab * cur_new * Q1 * 4, 0.0f);

        auto eval_band = [&](int pr, int b, double r, int q, double& val, double& drv) {
            const double a0 = g_old[3 * b], b0 = g_old[3 * b + 1];
            const int n0 = cnt_old[b];
            const double inv_h = n0 / (b0 - a0);
            double u = (r - a0) * inv_h;
            if (u < 0.0) u = 0.0;
            int il = (int)u;
            if (il >= n0) il = n0 - 1;
            const double tau = u - il;
            const float* cf = spl_old + (((size_t)pr * I_old + (off_old[b] + il)) * Q1 + q) * 4;
            const double c0 = cf[0], c1 = cf[1], c2 = cf[2], c3 = cf[3];
            val = c0 + tau * (c1 + tau * (c2 + tau * c3));
            drv = (c1 + tau * (2.0 * c2 + 3.0 * tau * c3)) * inv_h;
        };

        for (int pr = 0; pr < Ptab; ++pr) {
            for (int b = 0; b < nb; ++b) {
                if (cnt_new[b] == cnt_old[b]) {
                    std::memcpy(&spl_new[((size_t)pr * cur_new + off_new[b]) * Q1 * 4],
                                &spl_old[((size_t)pr * I_old + off_old[b]) * Q1 * 4],
                                (size_t)cnt_old[b] * Q1 * 4 * sizeof(float));
                } else {
                    const double a0 = g_new[3 * b], b0 = g_new[3 * b + 1];
                    const int n1 = cnt_new[b];
                    const double h1 = (b0 - a0) / n1;
                    for (int i = 0; i < n1; ++i) {
                        const double rL = a0 + i * h1;
                        const double rM = a0 + (i + 0.5) * h1;
                        const double rR = (i == n1 - 1) ? b0 : (a0 + (i + 1.0) * h1);
                        float* dst_row = &spl_new[((size_t)pr * cur_new + (off_new[b] + i)) * Q1 * 4];
                        for (int q = 0; q < Q; ++q) {
                            double vL, dL, vM, dM, vR, dR;
                            eval_band(pr, b, rL, q, vL, dL);
                            eval_band(pr, b, rM, q, vM, dM);
                            eval_band(pr, b, rR, q, vR, dR);
                            dst_row[4 * q + 0] = (float)vL;
                            dst_row[4 * q + 1] = (float)(-3.0 * vL + 4.0 * vM - vR);
                            dst_row[4 * q + 2] = (float)(2.0 * vL - 4.0 * vM + 2.0 * vR);
                            dst_row[4 * q + 3] = 0.0f;
                        }
                        if (Q1 > Q) {
                            double vL, dL, vR, dR;
                            eval_band(pr, b, rL, Q, vL, dL);
                            eval_band(pr, b, rR, Q, vR, dR);
                            dst_row[4 * Q + 0] = (float)vL;
                            dst_row[4 * Q + 1] = (float)(dL * h1);
                            dst_row[4 * Q + 2] = (float)(3.0 * (vR - vL) - (2.0 * dL + dR) * h1);
                            dst_row[4 * Q + 3] = (float)(2.0 * (vL - vR) + (dL + dR) * h1);
                        }
                    }
                }
            }
        }

        e_grid.data.resize(g_new.size() * sizeof(double));
        std::memcpy(e_grid.data.data(), g_new.data(), e_grid.data.size());
        e_spl.dims = {(uint64_t)Ptab, (uint64_t)cur_new, (uint64_t)Q1, 4};
        e_spl.data.resize(spl_new.size() * sizeof(float));
        std::memcpy(e_spl.data.data(), spl_new.data(), e_spl.data.size());
        meta[p + "intervals"] = std::to_string(cur_new);

        if (std::getenv("LOUP_DEBUG_SPLINE") || std::getenv("LOUP_DEBUG_LAB")) {
            std::fprintf(stderr, "[loupmd] LP Coarse_k%d on L%d (r>=1.5A): intervals %d -> %d\n",
                         k_fac, t, I_old, cur_new);
        }
    }
}
#endif
}  // namespace

Bundle::Bundle(const char* path) : path_(path ? path : "") {
    std::unique_ptr<FILE, FileCloser> fp(fopen(path_.c_str(), "rb"));
    if (!fp) throw std::runtime_error("Cannot open .loup file: " + path_);
    if (fseek(fp.get(), 0, SEEK_END) != 0) throw std::runtime_error("Cannot seek .loup file: " + path_);
    const long size = ftell(fp.get());
    rewind(fp.get());
    if (size < 0) throw std::runtime_error("Cannot size .loup file: " + path_);
    uint64_t remaining = (uint64_t)size;
    auto read = [&](void* dst, size_t n, const char* what) {
        if (n > remaining || (n && fread(dst, 1, n, fp.get()) != n))
            throw std::runtime_error(path_ + ": truncated .loup bundle (reading " + what + ")");
        remaining -= n;
    };
    char magic[8];
    read(magic, 8, "magic");
    if (memcmp(magic, "LOUPC001", 8) != 0)
        throw std::runtime_error(path_ + ": not a LOUPC001 bundle (re-export it with python/loupmd.py)");
    uint32_t n_entries = 0;
    read(&n_entries, 4, "entry count");
    if (n_entries > 100000) throw std::runtime_error(path_ + ": implausible entry count");
    for (uint32_t e = 0; e < n_entries; ++e) {
        uint16_t name_len = 0;
        read(&name_len, 2, "entry name length");
        std::string name(name_len, '\0');
        read(&name[0], name_len, "entry name");
        uint8_t dt = 0, ndim = 0;
        read(&dt, 1, "dtype");
        read(&ndim, 1, "ndim");
        if (dt > 3) throw std::runtime_error(path_ + ": entry '" + name + "' has an unknown dtype");
        if (ndim > 8) throw std::runtime_error(path_ + ": entry '" + name + "' has too many dimensions");
        BundleEntry ent;
        ent.dtype = (DType)dt;
        ent.dims.resize(ndim);
        if (ndim) read(ent.dims.data(), 8 * (size_t)ndim, "dims");
        uint64_t bytes = dtype_size(ent.dtype);
        for (uint64_t d : ent.dims) {
            if (d != 0 && bytes > remaining / d) throw std::runtime_error(path_ + ": truncated .loup bundle (entry '" + name + "')");
            bytes *= d;
        }
        ent.data.resize((size_t)bytes);
        read(ent.data.data(), (size_t)bytes, name.c_str());
        if (!entries_.emplace(name, std::move(ent)).second)
            throw std::runtime_error(path_ + ": duplicate entry '" + name + "'");
    }
    char trailer[8];
    read(trailer, 8, "end marker");
    if (memcmp(trailer, "LOUPEND\0", 8) != 0) throw std::runtime_error(path_ + ": bad end marker");
    if (remaining != 0) throw std::runtime_error(path_ + ": trailing bytes after the end marker");

    auto it = entries_.find("meta");
    if (it == entries_.end() || it->second.dtype != DType::U8) throw std::runtime_error(path_ + ": no meta entry");
    const std::string text(it->second.data.begin(), it->second.data.end());
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) end = text.size();
        const std::string line = text.substr(pos, end - pos);
        pos = end + 1;
        if (line.empty()) continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) throw std::runtime_error(path_ + ": malformed meta line '" + line + "'");
        meta_[line.substr(0, eq)] = line.substr(eq + 1);
    }

    compact_l0_radial(entries_, meta_);
    apply_alg1_gauge(entries_, meta_);
#ifndef LOUP_CONV_TABLE_FP32
    coarsen_lp_splines(entries_, meta_);
#endif
}

const BundleEntry& Bundle::entry(const std::string& name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) throw std::runtime_error(path_ + ": missing entry '" + name + "'");
    return it->second;
}

const BundleEntry& Bundle::checked(const std::string& name, DType dt, const std::vector<int64_t>& shape) const {
    const BundleEntry& e = entry(name);
    if (e.dtype != dt)
        throw std::runtime_error(path_ + ": entry '" + name + "' is " + dtype_name(e.dtype) + ", expected " + dtype_name(dt));
    if (!shape.empty()) {
        bool ok = shape.size() == e.dims.size();
        for (size_t i = 0; ok && i < shape.size(); ++i) ok = shape[i] < 0 || (uint64_t)shape[i] == e.dims[i];
        if (!ok) {
            std::string got, want;
            for (uint64_t d : e.dims) got += std::to_string(d) + ",";
            for (int64_t d : shape) want += std::to_string(d) + ",";
            throw std::runtime_error(path_ + ": entry '" + name + "' has shape [" + got + "], expected [" + want + "]");
        }
    }
    return e;
}

template <typename T>
static std::vector<T> as_vec(const BundleEntry& e) {
    std::vector<T> v(e.count());
    if (!v.empty()) memcpy(v.data(), e.data.data(), v.size() * sizeof(T));
    return v;
}

std::vector<float> Bundle::f32(const std::string& name, const std::vector<int64_t>& shape) const {
    return as_vec<float>(checked(name, DType::F32, shape));
}
std::vector<double> Bundle::f64(const std::string& name, const std::vector<int64_t>& shape) const {
    return as_vec<double>(checked(name, DType::F64, shape));
}
std::vector<int32_t> Bundle::i32(const std::string& name, const std::vector<int64_t>& shape) const {
    return as_vec<int32_t>(checked(name, DType::I32, shape));
}

const std::string& Bundle::meta(const std::string& key) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) throw std::runtime_error(path_ + ": missing meta key '" + key + "'");
    return it->second;
}
int Bundle::meta_int(const std::string& key) const { return (int)parse_int(meta(key)); }
std::vector<int> Bundle::meta_ints(const std::string& key) const {
    std::vector<int> out;
    const std::string& s = meta(key);
    size_t pos = 0;
    while (pos <= s.size() && !s.empty()) {
        size_t end = s.find(',', pos);
        if (end == std::string::npos) end = s.size();
        out.push_back((int)parse_int(s.substr(pos, end - pos)));
        pos = end + 1;
    }
    return out;
}

}  // namespace loup
