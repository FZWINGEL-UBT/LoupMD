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

// A2 / R5 #2: Load-time exact QR-stabilized C0-weighted orthogonal Layer-0 radial compaction on r >= 0.5 A.
// Factors M = Q_r R_r (cond(Q_r) = 1.0) so L0.spline_new = L0.spline @ Q_r has zero FP32 amplification
// and L0.first_C0_l_new = R_r @ (B @ C0_l) preserves exact C^2 smoothness, d/dr, and R(r_max)=0.
// Unlocks first_bwd_edge_kernel (<=96) on OMOL-0 XL (129 -> 70/80) and compacts MH-1, OFF23-L, OFF24-M, POLAR-1-M/L.
void compact_l0_radial(std::map<std::string, BundleEntry>& entries, std::map<std::string, std::string>& meta) {
    const char* env = std::getenv("LOUP_L0_COMPACT");
    if (env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0))
        return;
    auto it_arch = meta.find("arch");
    if (it_arch == meta.end() || it_arch->second != "generic") return;
    auto it_fh = meta.find("L0.first_hidden");
    if (it_fh == meta.end() || parse_int(it_fh->second) != 1) return;
    if (!entries.count("L0.spline") || !entries.count("L0.grid") || !entries.count("L0.first_C0_0") ||
        !entries.count("L0.first_C0_1") || !entries.count("L0.first_C0_2") || !entries.count("L0.first_C0_3"))
        return;
    if (!meta.count("S") || !meta.count("L0.intervals") || !meta.count("L0.J")) return;

    const int S = (int)parse_int(meta.at("S"));
    const int I = (int)parse_int(meta.at("L0.intervals"));
    const int J = (int)parse_int(meta.at("L0.J"));
    const int psym = meta.count("L0.pair_sym") ? (int)parse_int(meta.at("L0.pair_sym")) : 0;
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

    // Default tolerance calibrated to strict 3x float32 force & stress gates across all foundation models:
    // 3e-7 for standard widths (Jp <= 65), 2e-6 for wide 1024-ch L0 (Jp > 96, unlocking <=96 edge-backward).
    // Under LOUP_LOW_PRECISION=1 (FP16 floor ~1e-4), 1e-5 is still 10x tighter than FP16 and drops MH-1
    // (K0: 208->96 with QST), OFF24-M (112->80), and OFF23-L (80->64) into first_bwd_edge_kernel (<=96).
    const char* lp_env = std::getenv("LOUP_LOW_PRECISION");
    const bool lp_on = lp_env && lp_env[0] &&
                       std::strcmp(lp_env, "0") != 0 && std::strcmp(lp_env, "off") != 0 && std::strcmp(lp_env, "false") != 0;
    double tol = lp_on ? 1e-5 : ((Jp_act > 96) ? 2e-6 : 3e-7);
    if (const char* te = std::getenv("LOUP_L0_COMPACT_TOL"); te && te[0]) {
        const double v = std::atof(te);
        if (v > 0.0 && v < 1e-1) tol = v;
    }

    const size_t pair_bytes = (size_t)I * J * 4 * sizeof(float);
    bool one_table = Ptab > 1;
    for (int pr = 1; pr < Ptab && one_table; ++pr)
        one_table = std::memcmp(spl, spl + (size_t)pr * I * J * 4, pair_bytes) == 0;

    // R4-MH1-2 (default ON under LP=1, opt-in LOUP_L0_QST=1 under LP=0, opt-out LOUP_L0_QST=0):
    // per-ordered-pair orthonormal radial basis Q_{s,t} with receiver-indexed C0_t.
    const char* qst_env = std::getenv("LOUP_L0_QST");
    const bool want_qst = qst_env && qst_env[0]
        ? (std::strcmp(qst_env, "1") == 0 || std::strcmp(qst_env, "on") == 0 || std::strcmp(qst_env, "true") == 0)
        : lp_on;
    const bool per_pair_qst = want_qst && !one_table && psym == 0 && S > 1 && S <= 16 && Ptab == S * S;
    const bool shared_basis = one_table || (psym == 1 && S > 1);

    std::vector<int> iv05;
    std::vector<double> inv_h05;
    iv05.reserve(I);
    inv_h05.reserve(I);
    int off = 0;
    for (int k = 0; k < nb; ++k) {
        const double a0 = g[3 * k], b0 = g[3 * k + 1];
        const int cnt = (int)g[3 * k + 2];
        const double h = (b0 - a0) / cnt;
        const double ih = 1.0 / h;
        for (int i = 0; i < cnt; ++i) {
            if (a0 + (i + 1) * h >= 0.5) {
                iv05.push_back(off + i);
                inv_h05.push_back(ih);
            }
        }
        off += cnt;
    }
    if (iv05.empty() || off != I) return;
    const int n05 = (int)iv05.size();

    // Per-sender, per-l Gram matrices G_c0_sl and exact square-root factors R_sl [Jp_act x d_sl]
    // so ||x @ C0_l||_2 == ||x @ R_sl||_2 directly with ZERO subtraction cancellation!
    const int n_groups = shared_basis ? 1 : (per_pair_qst ? S * S : S);
    std::vector<std::vector<double>> G_c0_sl((size_t)S * 4, std::vector<double>((size_t)Jp_act * Jp_act, 0.0));
    std::vector<std::vector<double>> R_sl((size_t)S * 4);
    std::vector<int> d_sl((size_t)S * 4, 0);
    for (int s = 0; s < S; ++s) {
        for (int l = 0; l < 4; ++l) {
            auto& G = G_c0_sl[(size_t)s * 4 + l];
            const int ncol = nc[l];
            for (int i = 0; i < Jp_act; ++i) {
                const float* ri = c0_ptr[l] + ((size_t)s * Jp + i) * ncol;
                for (int j = i; j < Jp_act; ++j) {
                    const float* rj = c0_ptr[l] + ((size_t)s * Jp + j) * ncol;
                    double dot = 0.0;
                    for (int c = 0; c < ncol; ++c) dot += (double)ri[c] * (double)rj[c];
                    G[(size_t)i * Jp_act + j] = G[(size_t)j * Jp_act + i] = dot;
                }
            }
            std::vector<double> ev, U;
            sym_eigh_desc(Jp_act, G, ev, U);
            const double thr = 1e-15 * std::max(ev[0], 1e-30);
            int dl = 0;
            while (dl < Jp_act && ev[dl] > thr) ++dl;
            d_sl[(size_t)s * 4 + l] = dl;
            auto& Rl = R_sl[(size_t)s * 4 + l];
            Rl.resize((size_t)Jp_act * dl);
            for (int k = 0; k < dl; ++k) {
                const double sk = std::sqrt(ev[k]);
                for (int i = 0; i < Jp_act; ++i) Rl[(size_t)i * dl + k] = U[(size_t)i * Jp_act + k] * sk;
            }
        }
    }

    struct GroupBasis {
        std::vector<double> G_c0;
        std::vector<double> L_g;
        std::vector<double> T;
        std::vector<double> W;
        std::vector<double> sig;
        std::vector<int> prs;
        std::vector<int> senders;
        std::vector<double> v_scale;
        std::vector<double> s_scale;
        int r_min = 0;
    };
    std::vector<GroupBasis> groups(n_groups);

    for (int grp = 0; grp < n_groups; ++grp) {
        auto& gb = groups[grp];
        gb.G_c0.assign((size_t)Jp_act * Jp_act, 0.0);
        if (shared_basis) {
            for (int s = 0; s < S; ++s) gb.senders.push_back(s);
            const int np = one_table ? 1 : Ptab;
            for (int pr = 0; pr < np; ++pr) gb.prs.push_back(pr);
        } else if (per_pair_qst) {
            const int s = grp / S;
            const int t = grp % S;
            gb.senders.push_back(s);
            gb.prs.push_back(l0_pair_id(psym, Ptab, S, s, t));
        } else {
            gb.senders.push_back(grp);
            for (int si = 0; si < S; ++si) {
                const int pr = l0_pair_id(psym, one_table ? 1 : Ptab, S, grp, si);
                if (std::find(gb.prs.begin(), gb.prs.end(), pr) == gb.prs.end()) gb.prs.push_back(pr);
            }
        }
        for (int s : gb.senders)
            for (int l = 0; l < 4; ++l) {
                const auto& Gl = G_c0_sl[(size_t)s * 4 + l];
                for (size_t k = 0; k < Gl.size(); ++k) gb.G_c0[k] += Gl[k];
            }

        std::vector<double> Gv((size_t)Jp_act * Jp_act, 0.0);
        std::vector<double> Gs((size_t)Jp_act * Jp_act, 0.0);
        gb.v_scale.assign(gb.senders.size() * 4, 0.0);
        gb.s_scale.assign(gb.senders.size() * 4, 0.0);

        std::vector<double> vc0(Jp_act), vc1(Jp_act), vc2(Jp_act), vc3(Jp_act);
        std::vector<double> sc0(Jp_act), sc1(Jp_act), sc2(Jp_act);
        auto add_outer = [&](std::vector<double>& G, const double* x) {
            for (int i = 0; i < Jp_act; ++i) {
                const double xi = x[i];
                double* row = G.data() + (size_t)i * Jp_act;
                for (int j = i; j < Jp_act; ++j) row[j] += xi * x[j];
            }
        };

        // Subsample evenly to at most 64 intervals (always including endpoints) for fast load.
        const int max_chk = 64;
        std::vector<int> chk_idx;
        if (n05 <= max_chk) {
            chk_idx.resize(n05);
            for (int i = 0; i < n05; ++i) chk_idx[i] = i;
        } else {
            chk_idx.reserve(max_chk);
            for (int i = 0; i < max_chk; ++i) chk_idx.push_back((int)((int64_t)i * (n05 - 1) / (max_chk - 1)));
        }
        const int n_chk = (int)chk_idx.size();
        const int n_pr = (int)gb.prs.size();
        const int n_sl = (int)gb.senders.size() * 4;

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
                add_outer(Gv, vc0.data());
                add_outer(Gv, vc1.data());
                add_outer(Gv, vc2.data());
                add_outer(Gv, vc3.data());
                add_outer(Gs, sc0.data());
                add_outer(Gs, sc1.data());
                add_outer(Gs, sc2.data());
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

        // Exact post-FP32-rounding Bernstein check in R_sl output space using the 4 monomial rows:
        // Precompute orig_R = spl[pr, iv, :, 0..3]^T @ R_sl ONCE (and extract v_scale/s_scale from it in O(dl)),
        // then for candidate rank r compute delta_c[0..3] = orig_R - pf[0..3] @ (R_r @ B @ R_sl).
        // Precompute orig_R[sl][pr_i * n_chk + ci][4 * dl]
        std::vector<std::vector<double>> orig_R(n_sl);
        for (size_t si_k = 0; si_k < gb.senders.size(); ++si_k) {
            const int s = gb.senders[si_k];
            for (int l = 0; l < 4; ++l) {
                const int sl = (int)si_k * 4 + l;
                const int dl = d_sl[(size_t)s * 4 + l];
                if (dl == 0) continue;
                const double* Rl = R_sl[(size_t)s * 4 + l].data();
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
            for (size_t si_k = 0; si_k < gb.senders.size(); ++si_k) {
                const int s = gb.senders[si_k];
                for (int l = 0; l < 4; ++l) {
                    const int sl = (int)si_k * 4 + l;
                    const int dl = d_sl[(size_t)s * 4 + l];
                    if (dl == 0) continue;
                    const double* Rl = R_sl[(size_t)s * 4 + l].data();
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
                    for (size_t si_k = 0; si_k < gb.senders.size(); ++si_k) {
                        const int s = gb.senders[si_k];
                        for (int l = 0; l < 4; ++l) {
                            const int sl = (int)si_k * 4 + l;
                            const int dl = d_sl[(size_t)s * 4 + l];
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

        // Note: err_at(r) can become non-monotonic at very large r where tiny sig[k] amplifies
        // FP32 rounding via 1/sig[k], so never jump blindly into the noisy tail.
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
    }

    int r_out = 1;
    for (const auto& gb : groups) r_out = std::max(r_out, gb.r_min);
    if ((r_out & 1) && r_out < Jp_act && r_out < 64) ++r_out;
    const bool unlocks_edge = (Jp_act > 96 && r_out <= 96);
    if (!unlocks_edge && r_out > Jp_act - 4) return;

    // Project L0.spline by Q_r and L0.first_C0_l by R_r @ (B @ C0_l)
    const int J_new = r_out + 1;
    std::vector<float> new_spl((size_t)Ptab * I * J_new * 4, 0.0f);
    const size_t c0_rows = per_pair_qst ? (size_t)S * S * r_out : (size_t)S * r_out;
    std::vector<std::vector<float>> new_c0(4);
    for (int l = 0; l < 4; ++l) new_c0[l].assign(c0_rows * nc[l], 0.0f);

    for (int grp = 0; grp < n_groups; ++grp) {
        const auto& gb = groups[grp];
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

        std::vector<int> prs_to_write;
        if (shared_basis) {
            prs_to_write.resize(Ptab);
            for (int p = 0; p < Ptab; ++p) prs_to_write[p] = p;
        } else {
            prs_to_write = gb.prs;
        }
        for (int pr : prs_to_write) {
            if (one_table && pr > 0) {
                std::memcpy(&new_spl[(size_t)pr * I * J_new * 4], &new_spl[0], (size_t)I * J_new * 4 * sizeof(float));
                continue;
            }
            for (int iv = 0; iv < I; ++iv) {
                const float* src_row = spl + ((size_t)pr * I + iv) * J * 4;
                float* dst_row = &new_spl[((size_t)pr * I + iv) * J_new * 4];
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
        // Project C0_l via R_r @ (B @ C0_l) in two steps (zero 1/sig blowup!)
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

    {
        auto& ent = entries.at("L0.spline");
        ent.dims = {(uint64_t)Ptab, (uint64_t)I, (uint64_t)J_new, 4};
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
    if (std::getenv("LOUP_DEBUG_SPLINE") || std::getenv("LOUP_DEBUG_LAB")) {
        const int k0_new = ((S * r_out + 15) / 16) * 16;
        std::fprintf(stderr, "[loupmd] L0 radial compact (%s): Jp %d -> %d, K0 -> %d (tol=%.1e, S=%d, psym=%d, one_table=%d)\n",
                     shared_basis ? "shared" : (per_pair_qst ? "per-pair-qst" : "per-sender"),
                     Jp_act, r_out, k0_new, tol, S, psym, one_table ? 1 : 0);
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
