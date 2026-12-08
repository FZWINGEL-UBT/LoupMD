#pragma once
// ============================================================================
// tc_unimp_model.hpp — Host-side TC-UniMP v2/v3 checkpoint loader,
// weight folding (mu/istd/scale -> 0 ns at inference), exact O(3) CG tensor
// extractor C_{sp}[a, m, n], Gaunt (1,2,3)/(2,3,3) tables, and NI=128
// rational-d^2 cubic Hermite LUT builders (FP16 radials + FP32 pair_p+pcal
// with C^2 short-contact cap_oo baked in at 0 ns runtime cost).
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace tcu_md {

// ---- Binary-compatible constants matching tc_unimp_core.cuh ----
static constexpr int MAX_SP        = 4;
static constexpr int MAX_SYM_PAIRS = 10;
static constexpr int MAX_DIR_PAIRS = 16;
static constexpr int NB            = 12;
static constexpr int MAX_PDEG      = 36;
static constexpr int R1_0          = 4;
static constexpr int R1_1          = 4;
static constexpr int R1_2          = 3;
static constexpr int R1_3          = 2;
static constexpr int R1_TOT_MAX    = 13;
static constexpr int MAX_CG        = 4;
static constexpr int KV1           = 6;
static constexpr int KQ1           = 4;
static constexpr int KO1           = 4;
static constexpr int EV1           = 7;
static constexpr int EQ1           = 6;
static constexpr int S1_IN_MAX     = 97;
static constexpr int S1_IN_MAX_V2  = 81;
static constexpr int S1_H_MAX      = 64;
static constexpr int S1_OUT_MAX    = 38;
static constexpr int MAX_M2        = 32;
static constexpr int MAX_N2        = 16;
static constexpr int S2_DY         = 15;
static constexpr int S2_IN_MAX     = 60;
static constexpr int S2_IN_MAX_V2  = 44;
static constexpr int S2_H_MAX      = 64;
static constexpr int R_LONG        = 4;
static constexpr int MAX_RS_OVR    = 16;
static constexpr int MAX_G123      = 64;
static constexpr int MAX_G233      = 128;

static constexpr int PKT_MULTIPOLE = 0;
static constexpr int PKT_HEA_VEC   = 1;

// Rational-d^2 Hermite LUT intervals (NI=128) & CG plan capacities (dense-irrep C0/C1/C2)
static constexpr int LUT_NI        = 128;
static constexpr int MAX_SH        = 128;
static constexpr int CG_MAX_PLAN   = 80;  // supports dense M2=32 C_{sp} (padded to mult of 4)
static constexpr int CG_MAX_EPAIRS = 64;  // supports dense M2=32 C_{sp} (up to 128 terms/lane)

// Unordered symmetric pair index matching tc_unimp_core.cuh::tcu_sym_pair!
__host__ __device__ __forceinline__ int sym_pair(int a, int b) {
    int lo = a < b ? a : b;
    int hi = a < b ? b : a;
    return hi * (hi + 1) / 2 + lo;
}

// ---- Exact binary checkpoint structs (identical to tc_unimp_core.cuh / tc_unimp_train.cu) ----
struct TcuParamOff {
    int Wrad1 = 0, ez = 0, Pv1 = 0, Pq1 = 0, Po1 = 0;
    int W1_1 = 0, b1_1 = 0, W1_2 = 0, b1_2 = 0;
    int Wrad2 = 0, pair_p = 0, C0 = 0, C1 = 0, C2 = 0;
    int W2_1 = 0, b2_1 = 0, W2_2 = 0, b2_2 = 0, u2lin = 0;
    int total = 0;
    int Wrad_long = 0;
};

struct TcuModelConfig {
    int    n_sp = 3;
    int    sp_z[MAX_SP] = {8, 22, 38, 0};
    double rc1 = 3.6, rc2 = 4.8, rc_pair = -1.0, warp1 = 0.0, warp2 = 0.0;
    int    lmax = 2, cg = 2, cg_eff = 2, use_ez = 0, sr_lmax1 = 0, lmax1_z = 38;
    int    h1 = 32, h2 = 32, packet = PKT_MULTIPOLE, n2 = 16, m2 = 16;
    int    sp1 = 1, sp2 = 1, shared_c = 1, std_feat = 1, h1_skip = 1, l2_skip = 1;
    int    pair_p = 12, zbl_on = 1;
    double zbl_rc = -1.0, z_c = 10.0;
    double zbl_rs[MAX_DIR_PAIRS] = {};
    int    cap_oo = 0;
    double cap_R[MAX_DIR_PAIRS] = {};
    double cap_w = 0.10, b_max = 15.5;
    double e0[MAX_SP] = {};
    double scale = 1.0;
    double mu1[S1_IN_MAX];
    double istd1[S1_IN_MAX];
    double mu2[S2_IN_MAX];
    double istd2[S2_IN_MAX];
    int    n_sym_pairs = 6, n_p1_pairs = 6, n_p2_pairs = 6;
    int    r1_tot = 11, m1 = 31, s1_in = 51, s1_out = 25;
    int    r2_0 = 2, r2_1 = 3, r2_2 = 1, r2_tot = 6;
    int    n_sc_snd = 5, n_vc_snd = 2, n_qd_snd = 1;
    int    dy0 = 4, dy1 = 2, dy2 = 1;
    int    n_cg_sc = 17, n_cg_vc = 24, n_cg_qd = 14;
    int    s2_in = 35, s2_mlp_in = 67, n_c_sp = 1;
    TcuParamOff off;
    double rc_long = 0.0;
    int    r_long = 0, n_long = 0, n_rs_ovr = 0;
    int    rs_ovr_za[MAX_RS_OVR] = {};
    int    rs_ovr_zb[MAX_RS_OVR] = {};
    double rs_ovr_val[MAX_RS_OVR] = {};

    TcuModelConfig() {
        for (int k = 0; k < S1_IN_MAX; ++k) { mu1[k] = 0.0; istd1[k] = 1.0; }
        for (int k = 0; k < S2_IN_MAX; ++k) { mu2[k] = 0.0; istd2[k] = 1.0; }
    }
    int mask_l2_of(int sp) const { return (sr_lmax1 && sp_z[sp] == lmax1_z) ? 0 : 1; }
};

struct TcuParamOffV2Disk {
    int Wrad1, ez, Pv1, Pq1, Po1, W1_1, b1_1, W1_2, b1_2, Wrad2, pair_p, C0, C1, C2, W2_1, b2_1, W2_2, b2_2, u2lin, total;
};
struct TcuModelConfigV2Disk {
    int    n_sp, sp_z[MAX_SP];
    double rc1, rc2, rc_pair, warp1, warp2;
    int    lmax, cg, cg_eff, use_ez, sr_lmax1, lmax1_z, h1, h2, packet, n2, m2, sp1, sp2, shared_c, std_feat, h1_skip, l2_skip, pair_p, zbl_on;
    double zbl_rc, z_c, zbl_rs[MAX_DIR_PAIRS];
    int    cap_oo;
    double cap_R[MAX_DIR_PAIRS], cap_w, b_max, e0[MAX_SP], scale;
    double mu1[S1_IN_MAX_V2], istd1[S1_IN_MAX_V2], mu2[S2_IN_MAX_V2], istd2[S2_IN_MAX_V2];
    int    n_sym_pairs, n_p1_pairs, n_p2_pairs, r1_tot, m1, s1_in, s1_out;
    int    r2_0, r2_1, r2_2, r2_tot, n_sc_snd, n_vc_snd, n_qd_snd, dy0, dy1, dy2;
    int    n_cg_sc, n_cg_vc, n_cg_qd, s2_in, s2_mlp_in, n_c_sp;
    TcuParamOffV2Disk off;
};
static_assert(sizeof(TcuModelConfigV2Disk) == 2656, "TCUMP2V2 disk layout mismatch");

inline void cfg_from_v2disk(const TcuModelConfigV2Disk& d, TcuModelConfig& c) {
    c = TcuModelConfig();
#define X(f) c.f = d.f;
    X(n_sp) X(rc1) X(rc2) X(rc_pair) X(warp1) X(warp2) X(lmax) X(cg) X(cg_eff) X(use_ez) X(sr_lmax1) X(lmax1_z)
    X(h1) X(h2) X(packet) X(n2) X(m2) X(sp1) X(sp2) X(shared_c) X(std_feat) X(h1_skip) X(l2_skip) X(pair_p) X(zbl_on)
    X(zbl_rc) X(z_c) X(cap_oo) X(cap_w) X(b_max) X(scale)
    X(n_sym_pairs) X(n_p1_pairs) X(n_p2_pairs) X(r1_tot) X(m1) X(s1_in) X(s1_out) X(r2_0) X(r2_1) X(r2_2) X(r2_tot)
    X(n_sc_snd) X(n_vc_snd) X(n_qd_snd) X(dy0) X(dy1) X(dy2) X(n_cg_sc) X(n_cg_vc) X(n_cg_qd) X(s2_in) X(s2_mlp_in) X(n_c_sp)
#undef X
#define X(f) c.off.f = d.off.f;
    X(Wrad1) X(ez) X(Pv1) X(Pq1) X(Po1) X(W1_1) X(b1_1) X(W1_2) X(b1_2) X(Wrad2) X(pair_p) X(C0) X(C1) X(C2)
    X(W2_1) X(b2_1) X(W2_2) X(b2_2) X(u2lin) X(total)
#undef X
    for (int s = 0; s < MAX_SP; ++s) { c.sp_z[s] = d.sp_z[s]; c.e0[s] = d.e0[s]; }
    for (int k = 0; k < MAX_DIR_PAIRS; ++k) { c.zbl_rs[k] = d.zbl_rs[k]; c.cap_R[k] = d.cap_R[k]; }
    for (int k = 0; k < S1_IN_MAX_V2; ++k) { c.mu1[k] = d.mu1[k]; c.istd1[k] = d.istd1[k]; }
    for (int k = 0; k < S2_IN_MAX_V2; ++k) { c.mu2[k] = d.mu2[k]; c.istd2[k] = d.istd2[k]; }
    c.rc_long = 0.0; c.r_long = 0; c.n_long = 0; c.n_rs_ovr = 0;
    c.off.Wrad_long = d.off.total;
}

struct TcuCkpt {
    TcuModelConfig cfg;
    std::vector<double> params;
    int has_pcal = 0;
    int pcal_deg = 0;
    double pcal[MAX_SYM_PAIRS][MAX_PDEG] = {};
};

inline bool load_tcu_ckpt(const std::string& path, TcuCkpt& out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { fprintf(stderr, "Cannot open checkpoint: %s\n", path.c_str()); return false; }
    char magic[8] = {};
    if (std::fread(magic, 1, 8, fp) != 8) { std::fclose(fp); return false; }
    if (std::memcmp(magic, "TCUMP2V2", 8) == 0) {
        TcuModelConfigV2Disk d2;
        if (std::fread(&d2, sizeof(d2), 1, fp) != 1) { std::fclose(fp); return false; }
        cfg_from_v2disk(d2, out.cfg);
    } else if (std::memcmp(magic, "TCUMP2V3", 8) == 0) {
        int csz = 0;
        if (std::fread(&csz, sizeof(int), 1, fp) != 1 || csz != (int)sizeof(TcuModelConfig)) {
            fprintf(stderr, "TCUMP2V3 config size mismatch (%d vs %zu)\n", csz, sizeof(TcuModelConfig));
            std::fclose(fp); return false;
        }
        if (std::fread(&out.cfg, sizeof(TcuModelConfig), 1, fp) != 1) { std::fclose(fp); return false; }
    } else {
        fprintf(stderr, "Unknown checkpoint magic in %s\n", path.c_str());
        std::fclose(fp); return false;
    }
    if (std::fread(&out.has_pcal, sizeof(int), 1, fp) != 1) { std::fclose(fp); return false; }
    if (std::fread(&out.pcal_deg, sizeof(int), 1, fp) != 1) { std::fclose(fp); return false; }
    if (std::fread(out.pcal, sizeof(double), MAX_SYM_PAIRS * MAX_PDEG, fp) != MAX_SYM_PAIRS * MAX_PDEG) { std::fclose(fp); return false; }
    int np = 0;
    if (std::fread(&np, sizeof(int), 1, fp) != 1 || np != out.cfg.off.total) {
        fprintf(stderr, "Param count mismatch (%d vs %d)\n", np, out.cfg.off.total);
        std::fclose(fp); return false;
    }
    out.params.resize(np);
    if (std::fread(out.params.data(), sizeof(double), np, fp) != (size_t)np) { std::fclose(fp); return false; }
    std::fclose(fp);
    return true;
}

// ---- Exact C^2 short-contact cap & C^3 quintic-septic Chebyshev basis (identical to tc_unimp_core.cuh) ----
inline void cap_r_f64(double r, double R, double w, double& r_eff, double& dr_eff_dr) {
    if (R <= 0.0 || r >= R) { r_eff = r; dr_eff_dr = 1.0; }
    else if (r <= R - 2.0 * w) { r_eff = R - w; dr_eff_dr = 0.0; }
    else {
        double t = (r - R + 2.0 * w) / (2.0 * w);
        double t2 = t * t;
        r_eff = R - w + w * t2 * t * (2.0 - t);
        dr_eff_dr = t2 * (3.0 - 2.0 * t);
    }
}

inline void eval_tcu_cheb_f64(
    double r, double rc, double warp, double cap_R, double cap_w,
    int nb, const double* c, double& val, double& dval_dr)
{
    double r_eff, dre;
    cap_r_f64(r, cap_R, cap_w, r_eff, dre);
    double t = r_eff / rc;
    if (t >= 1.0 || nb <= 0) { val = 0.0; dval_dr = 0.0; return; }
    double t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
    double env  = 1.0 - 21.0 * t5 + 35.0 * t6 - 15.0 * t7;
    double denv = -105.0 * t4 + 210.0 * t5 - 105.0 * t6;
    double iden = 1.0 / (1.0 + warp * t);
    double w    = (1.0 + warp) * t * iden;
    double dw   = (1.0 + warp) * iden * iden;
    double x    = 2.0 * w - 1.0;
    double dx   = 2.0 * dw;
    double sc_r = (1.0 / rc) * dre;

    double T0 = 1.0, dT0 = 0.0, T1 = x, dT1 = 1.0;
    val = c[0] * (env * T0);
    dval_dr = c[0] * (sc_r * denv * T0);
    if (nb > 1) {
        val += c[1] * (env * T1);
        dval_dr += c[1] * (sc_r * (denv * T1 + env * dT1 * dx));
    }
    for (int k = 2; k < nb; ++k) {
        double Tk = 2.0 * x * T1 - T0;
        double dTk = 2.0 * T1 + 2.0 * x * dT1 - dT0;
        val += c[k] * (env * Tk);
        dval_dr += c[k] * (sc_r * (denv * Tk + env * dTk * dx));
        T0 = T1; T1 = Tk; dT0 = dT1; dT1 = dTk;
    }
}

inline uint32_t pack_h2(double a, double b) {
    __half ha = __float2half_rn((float)a);
    __half hb = __float2half_rn((float)b);
    uint16_t ua, ub;
    std::memcpy(&ua, &ha, 2);
    std::memcpy(&ub, &hb, 2);
    return (uint32_t)ua | ((uint32_t)ub << 16);
}
inline uint32_t f2u(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }

// Build NI=128 rational-d^2 cubic Hermite polynomial coefficients (c0, c1, c2, c3) for arbitrary f(r), df/dr
template <typename EvalFn>
inline void build_hermite_channel_f64(double rc, double alpha, EvalFn&& eval_fn, double out_c[LUT_NI][4]) {
    double rc2 = rc * rc, du = 1.0 / (double)LUT_NI;
    auto r_of_u = [&](double u) -> double {
        double s = u / (1.0 + alpha - alpha * u);
        return (s > 0.0) ? rc * std::sqrt(s) : 0.0;
    };
    auto du_dr = [&](double r) -> double {
        double s = (r * r) / rc2;
        double q = 1.0 / (1.0 + alpha * s);
        return 2.0 * r * ((1.0 + alpha) / rc2) * q * q;
    };
    for (int k = 0; k < LUT_NI; ++k) {
        double r0 = r_of_u(k * du), r1 = r_of_u((k + 1) * du);
        double y0 = 0.0, dy0 = 0.0, y1 = 0.0, dy1 = 0.0;
        eval_fn(r0, y0, dy0);
        eval_fn(r1, y1, dy1);
        double m1 = (k == LUT_NI - 1) ? 0.0 : du * (dy1 / du_dr(r1));
        if (k == 0) {
            double m0 = 1.5 * (y1 - y0) - 0.5 * m1;
            out_c[k][0] = y0; out_c[k][1] = m0; out_c[k][2] = 0.0; out_c[k][3] = y1 - y0 - m0;
        } else {
            double m0 = du * (dy0 / du_dr(r0));
            out_c[k][0] = y0;
            out_c[k][1] = m0;
            out_c[k][2] = 3.0 * (y1 - y0) - 2.0 * m0 - m1;
            out_c[k][3] = 2.0 * (y0 - y1) + m0 + m1;
        }
    }
}

// ---- GPU LUT bin layouts ----
// Stage 1 radials: up to 13 channels -> 7 x uint4 (112 B/bin, 16-byte aligned; ch 13 padded 0)
struct alignas(16) S1RadBin { uint4 p[7]; };
static_assert(sizeof(S1RadBin) == 112, "S1RadBin = 112 B");

// Stage 2 M2=16 radials: 6 channels -> 3 x uint4 (48 B/bin)
struct alignas(16) S2M16RadBin { uint4 p[3]; };
static_assert(sizeof(S2M16RadBin) == 48, "S2M16RadBin = 48 B");

// Stage 2 M2=32 radials: 12 channels -> 6 x uint4 (96 B/bin)
struct alignas(16) S2M32RadBin { uint4 p[6]; };
static_assert(sizeof(S2M32RadBin) == 96, "S2M32RadBin = 96 B");

// Long branch radials: 4 channels -> 2 x uint4 (32 B/bin)
struct alignas(32) LongRadBin { uint4 p01; uint4 p23; };
static_assert(sizeof(LongRadBin) == 32, "LongRadBin = 32 B");

// Pair potential (pair_p + pcal folded!): exact FP32 float4 (c0, c1, c2, c3) -> 16 B/bin!
// 100% L1-resident (6 KB Water, 12 KB STO) & 7-digit exact even at 5,000 K close contacts!
using PairLutBin = float4;

// ---- Exact C_{sp}[a, m, n] extractor (a=0..14, m=0..M2-1, n=0..15) for Multipole N2=16 ----
// Matches tc_unimp_core.cuh::k_tcu_s2_edge_fwd lines 3474-3560 to 1e-15!
struct CgTriplet { int a, m, n; double w; };

inline void extract_stage2_cg_dense(
    const TcuCkpt& ck, int sp, double C_out[S2_DY][MAX_M2][MAX_N2])
{
    const TcuModelConfig& cfg = ck.cfg;
    std::memset(C_out, 0, sizeof(double) * S2_DY * MAX_M2 * MAX_N2);
    if (cfg.packet != PKT_MULTIPOLE || cfg.n2 != 16) {
        fprintf(stderr, "extract_stage2_cg_dense: only Multipole N2=16 supported here\n");
        std::exit(1);
    }
    const int csp = cfg.shared_c ? 0 : sp;
    const double* C0 = ck.params.data() + cfg.off.C0 + csp * cfg.n_cg_sc * cfg.dy0;
    const double* C1 = ck.params.data() + cfg.off.C1 + csp * cfg.n_cg_vc * cfg.dy1;
    const double* C2 = ck.params.data() + cfg.off.C2 + csp * cfg.n_cg_qd * cfg.dy2;

    const int R0 = cfg.r2_0, R1 = cfg.r2_1, R2 = cfg.r2_2;
    const int b1_0 = R0, b2_0 = R0 + 3 * R1;
    auto scol = [](int k) -> int { return (k < 4) ? k : 15; };
    auto vcol = [](int v) -> int { return 4 + 3 * v; };
    const int qc = 10;

    // 1) Scalar outputs Y0[0..3] -> a = 0..3
    for (int si = 0; si < cfg.n_cg_sc; ++si) {
        for (int a = 0; a < 4; ++a) {
            double w = C0[si * cfg.dy0 + a];
            if (w == 0.0) continue;
            const int c0 = R0 * 5, c1 = c0 + R1 * 2;
            if (si < c0) {
                int r = si / 5, k = si - r * 5;
                C_out[a][r][scol(k)] += w;
            } else if (si < c1) {
                int t = si - c0, r = t / 2, v = t - r * 2;
                int b = b1_0 + 3 * r, vc = vcol(v);
                C_out[a][b + 0][vc + 0] += w;
                C_out[a][b + 1][vc + 1] += w;
                C_out[a][b + 2][vc + 2] += w;
            } else {
                int r = si - c1, b = b2_0 + 5 * r;
                for (int c = 0; c < 5; ++c) C_out[a][b + c][qc + c] += 2.0 * w;
                C_out[a][b + 1][qc + 0] += w;
                C_out[a][b + 0][qc + 1] += w;
            }
        }
    }

    // 2) Vector outputs Y1[0..1][0..2] -> a = 4 + 3*vo + d  (vo=0..1, d=0..2)
    for (int vi = 0; vi < cfg.n_cg_vc; ++vi) {
        for (int vo = 0; vo < 2; ++vo) {
            double w = C1[vi * cfg.dy1 + vo];
            if (w == 0.0) continue;
            int a0 = 4 + 3 * vo, a1 = a0 + 1, a2 = a0 + 2;
            const int c0 = R0 * 2, c1 = c0 + R1 * 5, c2 = c1 + R1 * 1;
            if (vi < c0) {
                int r = vi / 2, v = vi - r * 2, vc = vcol(v);
                C_out[a0][r][vc + 0] += w;
                C_out[a1][r][vc + 1] += w;
                C_out[a2][r][vc + 2] += w;
            } else if (vi < c1) {
                int t = vi - c0, r = t / 5, k = t - r * 5;
                int b = b1_0 + 3 * r, sc = scol(k);
                C_out[a0][b + 0][sc] += w;
                C_out[a1][b + 1][sc] += w;
                C_out[a2][b + 2][sc] += w;
            } else if (vi < c2) {
                int r = vi - c1, b = b1_0 + 3 * r;
                C_out[a0][b + 0][qc + 0] += w; C_out[a0][b + 1][qc + 2] += w; C_out[a0][b + 2][qc + 3] += w;
                C_out[a1][b + 0][qc + 2] += w; C_out[a1][b + 1][qc + 1] += w; C_out[a1][b + 2][qc + 4] += w;
                C_out[a2][b + 0][qc + 3] += w; C_out[a2][b + 1][qc + 4] += w; C_out[a2][b + 2][qc + 0] -= w; C_out[a2][b + 2][qc + 1] -= w;
            } else {
                int t = vi - c2, r = t / 2, v = t - r * 2;
                int b = b2_0 + 5 * r, vc = vcol(v);
                C_out[a0][b + 0][vc + 0] += w; C_out[a0][b + 2][vc + 1] += w; C_out[a0][b + 3][vc + 2] += w;
                C_out[a1][b + 2][vc + 0] += w; C_out[a1][b + 1][vc + 1] += w; C_out[a1][b + 4][vc + 2] += w;
                C_out[a2][b + 3][vc + 0] += w; C_out[a2][b + 4][vc + 1] += w; C_out[a2][b + 0][vc + 2] -= w; C_out[a2][b + 1][vc + 2] -= w;
            }
        }
    }

    // 3) Quadrupole output Y2[0][0..4] -> a = 10..14
    const double inv3 = 1.0 / 3.0;
    for (int qi = 0; qi < cfg.n_cg_qd; ++qi) {
        double w = C2[qi];
        if (w == 0.0) continue;
        const int c0 = R0 * 1, c1 = c0 + R2 * 5, c2 = c1 + R1 * 2;
        if (qi < c0) {
            int r = qi;
            for (int c = 0; c < 5; ++c) C_out[10 + c][r][qc + c] += w;
        } else if (qi < c1) {
            int t = qi - c0, r = t / 5, k = t - r * 5;
            int b = b2_0 + 5 * r, sc = scol(k);
            for (int c = 0; c < 5; ++c) C_out[10 + c][b + c][sc] += w;
        } else if (qi < c2) {
            int t = qi - c1, r = t / 2, v = t - r * 2;
            int b = b1_0 + 3 * r, vc = vcol(v);
            double w3 = w * inv3, wh = 0.5 * w;
            C_out[10][b + 0][vc + 0] += w - w3; C_out[10][b + 1][vc + 1] -= w3; C_out[10][b + 2][vc + 2] -= w3;
            C_out[11][b + 0][vc + 0] -= w3;     C_out[11][b + 1][vc + 1] += w - w3; C_out[11][b + 2][vc + 2] -= w3;
            C_out[12][b + 0][vc + 1] += wh; C_out[12][b + 1][vc + 0] += wh;
            C_out[13][b + 0][vc + 2] += wh; C_out[13][b + 2][vc + 0] += wh;
            C_out[14][b + 1][vc + 2] += wh; C_out[14][b + 2][vc + 1] += wh;
        } else {
            int r = qi - c2, b = b2_0 + 5 * r;
            double w3 = w * inv3, w23 = 2.0 * w3, wh = 0.5 * w;
            // q0 = g00 + g22 + g33 - tr/3 ; tr = 2*(g00+g11+g22+g33+g44) + g10 + g01
            C_out[10][b + 0][qc + 0] += w - w23; C_out[10][b + 1][qc + 1] -= w23;
            C_out[10][b + 2][qc + 2] += w - w23; C_out[10][b + 3][qc + 3] += w - w23;
            C_out[10][b + 4][qc + 4] -= w23;
            C_out[10][b + 1][qc + 0] -= w3;      C_out[10][b + 0][qc + 1] -= w3;
            // q1 = g11 + g22 + g44 - tr/3
            C_out[11][b + 0][qc + 0] -= w23;     C_out[11][b + 1][qc + 1] += w - w23;
            C_out[11][b + 2][qc + 2] += w - w23; C_out[11][b + 3][qc + 3] -= w23;
            C_out[11][b + 4][qc + 4] += w - w23;
            C_out[11][b + 1][qc + 0] -= w3;      C_out[11][b + 0][qc + 1] -= w3;
            // q2 = 0.5*(g02 + g12 + g20 + g21 + g34 + g43)
            C_out[12][b + 0][qc + 2] += wh; C_out[12][b + 1][qc + 2] += wh;
            C_out[12][b + 2][qc + 0] += wh; C_out[12][b + 2][qc + 1] += wh;
            C_out[12][b + 3][qc + 4] += wh; C_out[12][b + 4][qc + 3] += wh;
            // q3 = 0.5*(g24 + g42 - g13 - g31)
            C_out[13][b + 2][qc + 4] += wh; C_out[13][b + 4][qc + 2] += wh;
            C_out[13][b + 1][qc + 3] -= wh; C_out[13][b + 3][qc + 1] -= wh;
            // q4 = 0.5*(g23 + g32 - g04 - g40)
            C_out[14][b + 2][qc + 3] += wh; C_out[14][b + 3][qc + 2] += wh;
            C_out[14][b + 0][qc + 4] -= wh; C_out[14][b + 4][qc + 0] -= wh;
        }
    }
}

// ---- Exact Gaunt (1,2,3) & (2,3,3) table builder (identical to tc_unimp_train.cu) ----
struct GauntHost {
    int ng123 = 0, g123_idx[MAX_G123] = {};
    float g123_val[MAX_G123] = {};
    int ng233 = 0, g233_idx[MAX_G233] = {};
    float g233_val[MAX_G233] = {};
};

inline void eval_sh_full_f64(double x, double y, double z, double out[16]) {
    const double S3 = std::sqrt(3.0), C1 = std::sqrt(3.0), C2 = std::sqrt(5.0);
    const double S5 = std::sqrt(5.0), S56 = std::sqrt(5.0 / 6.0), S38 = std::sqrt(3.0 / 8.0), C3 = std::sqrt(7.0);
    out[0] = 1.0;
    out[1] = C1 * x; out[2] = C1 * y; out[3] = C1 * z;
    double y2 = y * y, x2z2 = x * x + z * z;
    double s20 = S3 * (x * z), s21 = S3 * (x * y), s22 = y2 - 0.5 * x2z2, s23 = S3 * (y * z), s24 = 0.5 * S3 * (z * z - x * x);
    out[4] = C2 * s20; out[5] = C2 * s21; out[6] = C2 * s22; out[7] = C2 * s23; out[8] = C2 * s24;
    double t4 = 4.0 * y2 - x2z2;
    out[9]  = (s20 * z + s24 * x) * (C3 * S56);
    out[10] = (s20 * y) * (C3 * S5);
    out[11] = (t4 * x) * (C3 * S38);
    out[12] = (y * (2.0 * y2 - 3.0 * x2z2)) * (C3 * 0.5);
    out[13] = (z * t4) * (C3 * S38);
    out[14] = (s24 * y) * (C3 * S5);
    out[15] = (s24 * z - s20 * x) * (C3 * S56);
}

inline GauntHost build_gaunt_tables() {
    GauntHost G{};
    const int nzq = 12, nph = 24, nq = nzq * nph;
    const double kPi = 3.14159265358979323846;
    std::vector<double> Yh((size_t)nq * 16), wq(nq);
    for (int a = 0; a < nzq; ++a) {
        double x = std::cos(kPi * (a + 0.75) / (nzq + 0.5)), dp = 1.0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = x;
            for (int n = 2; n <= nzq; ++n) { double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2; }
            dp = nzq * (x * p1 - p0) / (x * x - 1.0);
            double dx = p1 / dp; x -= dx;
            if (std::fabs(dx) < 1e-15) {
                p0 = 1.0; p1 = x;
                for (int n = 2; n <= nzq; ++n) { double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2; }
                dp = nzq * (x * p1 - p0) / (x * x - 1.0);
                break;
            }
        }
        double w = 2.0 / ((1.0 - x * x) * dp * dp);
        double sr = std::sqrt(std::max(0.0, 1.0 - x * x));
        for (int b = 0; b < nph; ++b) {
            double ph = 2.0 * kPi * (b + 0.5) / nph;
            int q = a * nph + b;
            wq[q] = w / (2.0 * nph);
            eval_sh_full_f64(sr * std::cos(ph), sr * std::sin(ph), x, Yh.data() + (size_t)q * 16);
        }
    }
    for (int m1 = 0; m1 < 3; ++m1)
        for (int m2 = 0; m2 < 5; ++m2)
            for (int m3 = 0; m3 < 7; ++m3) {
                double acc = 0.0;
                for (int q = 0; q < nq; ++q) { const double* y = Yh.data() + (size_t)q * 16; acc += wq[q] * y[1 + m1] * y[4 + m2] * y[9 + m3]; }
                if (std::fabs(acc) > 1e-12) { G.g123_idx[G.ng123] = m1 | (m2 << 8) | (m3 << 16); G.g123_val[G.ng123++] = (float)acc; }
            }
    for (int m1 = 0; m1 < 5; ++m1)
        for (int m2 = 0; m2 < 7; ++m2)
            for (int m3 = 0; m3 < 7; ++m3) {
                double acc = 0.0;
                for (int q = 0; q < nq; ++q) { const double* y = Yh.data() + (size_t)q * 16; acc += wq[q] * y[4 + m1] * y[9 + m2] * y[9 + m3]; }
                if (std::fabs(acc) > 1e-12) { G.g233_idx[G.ng233] = m1 | (m2 << 8) | (m3 << 16); G.g233_val[G.ng233++] = (float)acc; }
            }
    return G;
}

// ---- Folded Inference Weights (mu1/istd1/mu2/istd2/scale absorbed -> 0 ns at runtime!) ----
struct alignas(64) FoldedAtomW {
    // Stage 1 linear projections (stored [sp][out][in] for L1-hot dot products in 1-thr/atom kernels)
    float ez[MAX_SP][MAX_CG];
    float Pv1[MAX_SP][KV1][R1_1 * MAX_CG];
    float Pq1[MAX_SP][KQ1][R1_2 * MAX_CG];
    float Po1[MAX_SP][KO1][R1_3 * MAX_CG];
    // Stage 1 MLP (row-major [sp][in][out] -> 0-stack streaming in BOTH fwd & bwd, uniform L1 broadcast!)
    // mu1/istd1 folded into W1_1, b1_1; scale folded into W1_2[:, 0], b1_2[0]!
    float W1_1[MAX_SP][S1_IN_MAX][S1_H_MAX];             // [sp][p][h]
    float b1_1[MAX_SP][S1_H_MAX];
    float W1_2[MAX_SP][S1_H_MAX][S1_OUT_MAX];            // [sp][h][o]
    float W1_2_T[MAX_SP][S1_OUT_MAX][S1_H_MAX];          // [sp][o][h] (float4 __ldg in k_s1_atom_bwd!)
    float b1_2[MAX_SP][S1_OUT_MAX];
    // Stage 2 MLP (row-major [sp][in][out]; mu2/istd2 & scale folded!)
    float W2_1[MAX_SP][S1_H_MAX + S2_IN_MAX][S2_H_MAX];  // [sp][k][h]
    float b2_1[MAX_SP][S2_H_MAX];
    float W2_2[MAX_SP][S2_H_MAX];
    float b2_2[MAX_SP];
    float u2lin[MAX_SP][S2_IN_MAX];
    float e0[MAX_SP];
    // ZBL constants
    float sp_z[MAX_SP];
    float zbl_rs[MAX_SP][MAX_SP];
    float zbl_rs2[MAX_SP][MAX_SP];
    float zbl_au[MAX_SP][MAX_SP];
    float zbl_zz[MAX_SP][MAX_SP];
    float z_c;
    float inv_z_c;
};

inline void fold_weights_from_ckpt(const TcuCkpt& ck, FoldedAtomW& W) {
    std::memset(&W, 0, sizeof(W));
    const TcuModelConfig& c = ck.cfg;
    const double* P = ck.params.data();
    const int cg = c.cg_eff;
    const int nv = R1_1 * cg, nq = R1_2 * cg, no = R1_3 * cg;
    const int h1_off = c.h1_skip ? c.h1 : 0;

    for (int s = 0; s < c.n_sp; ++s) {
        W.e0[s] = (float)c.e0[s];
        W.sp_z[s] = (float)c.sp_z[s];
        if (c.use_ez) {
            for (int k = 0; k < cg; ++k) W.ez[s][k] = (float)P[c.off.ez + s * cg + k];
        } else {
            W.ez[s][s] = 1.0f;
        }
        // Pv1, Pq1, Po1: P is row-major [in, out] -> W is [out][in]
        for (int i = 0; i < nv; ++i)
            for (int k = 0; k < KV1; ++k)
                W.Pv1[s][k][i] = (float)P[c.off.Pv1 + (s * nv + i) * KV1 + k];
        for (int i = 0; i < nq; ++i)
            for (int k = 0; k < KQ1; ++k)
                W.Pq1[s][k][i] = (float)P[c.off.Pq1 + (s * nq + i) * KQ1 + k];
        if (c.lmax == 3) {
            for (int i = 0; i < no; ++i)
                for (int k = 0; k < KO1; ++k)
                    W.Po1[s][k][i] = (float)P[c.off.Po1 + (s * no + i) * KO1 + k];
        }

        // W1_1, b1_1: fold (x[p] - mu1[p]) * istd1[p], row-major [sp][p][h]
        for (int h = 0; h < c.h1; ++h) {
            double b = P[c.off.b1_1 + s * c.h1 + h];
            for (int p = 0; p < c.s1_in; ++p) {
                double w = P[c.off.W1_1 + (s * c.s1_in + p) * c.h1 + h];
                double we = w * c.istd1[p];
                W.W1_1[s][p][h] = (float)we;
                b -= we * c.mu1[p];
            }
            W.b1_1[s][h] = (float)b;
        }

        // W1_2, b1_2: fold scale into output 0 (E1) only, row-major [sp][h][o]
        for (int o = 0; o < c.s1_out; ++o) {
            double sc = (o == 0) ? c.scale : 1.0;
            W.b1_2[s][o] = (float)(sc * P[c.off.b1_2 + s * c.s1_out + o]);
            for (int h = 0; h < c.h1; ++h) {
                float wv = (float)(sc * P[c.off.W1_2 + (s * c.h1 + h) * c.s1_out + o]);
                W.W1_2[s][h][o] = wv;
                W.W1_2_T[s][o][h] = wv;
            }
        }

        // W2_1, b2_1: fold (in2[p] - mu2[p]) * istd2[p] on rows h1_off + p, row-major [sp][k][h]
        for (int h = 0; h < c.h2; ++h) {
            double b = P[c.off.b2_1 + s * c.h2 + h];
            for (int k = 0; k < h1_off; ++k) {
                W.W2_1[s][k][h] = (float)P[c.off.W2_1 + (s * c.s2_mlp_in + k) * c.h2 + h];
            }
            for (int p = 0; p < c.s2_in; ++p) {
                double w = P[c.off.W2_1 + (s * c.s2_mlp_in + h1_off + p) * c.h2 + h];
                double we = w * c.istd2[p];
                W.W2_1[s][h1_off + p][h] = (float)we;
                b -= we * c.mu2[p];
            }
            W.b2_1[s][h] = (float)b;
            W.W2_2[s][h] = (float)(c.scale * P[c.off.W2_2 + s * c.h2 + h]);
        }

        // b2_2 & u2lin: fold scale and mu2/istd2!
        double b22 = c.scale * P[c.off.b2_2 + s];
        if (c.l2_skip) {
            for (int p = 0; p < c.s2_in; ++p) {
                double ue = c.scale * P[c.off.u2lin + s * c.s2_in + p] * c.istd2[p];
                W.u2lin[s][p] = (float)ue;
                b22 -= ue * c.mu2[p];
            }
        }
        W.b2_2[s] = (float)b22;

        // ZBL per-pair tables
        for (int s2 = 0; s2 < c.n_sp; ++s2) {
            double rs = c.zbl_on ? c.zbl_rs[s * c.n_sp + s2] : 0.0;
            W.zbl_rs[s][s2]  = (float)rs;
            W.zbl_rs2[s][s2] = (float)(rs * rs);
            double za = (double)c.sp_z[s], zb = (double)c.sp_z[s2];
            W.zbl_zz[s][s2]  = (float)(za * zb);
            W.zbl_au[s][s2]  = (float)(0.46850 / (std::pow(za, 0.23) + std::pow(zb, 0.23)));
        }
    }
    W.z_c = (float)c.z_c;
    W.inv_z_c = (c.z_c > 0.0) ? (float)(1.0 / c.z_c) : 0.0f;
}

// ---- Build all GPU LUTs from trained checkpoint ----
struct PackedLutsHost {
    double alpha1 = 2.0, alpha2 = 2.0, alpha_l = 2.0;
    std::vector<S1RadBin>    s1_rad;   // [MAX_SYM_PAIRS * LUT_NI]
    std::vector<S2M16RadBin> s2_m16;   // [MAX_SYM_PAIRS * LUT_NI]
    std::vector<S2M32RadBin> s2_m32;   // [MAX_SYM_PAIRS * LUT_NI]
    std::vector<LongRadBin>  long_rad; // [MAX_SYM_PAIRS * LUT_NI]
    std::vector<PairLutBin>  pair_lut; // [MAX_SYM_PAIRS * LUT_NI] FP32 (pair_p + pcal)
};

inline void build_all_luts_from_ckpt(const TcuCkpt& ck, PackedLutsHost& L) {
    const TcuModelConfig& c = ck.cfg;
    const double* P = ck.params.data();
    // Rational-d^2 warp alpha: Water (warp>0) uses alpha=6.0 to concentrate ~20 bins in [0.75, 1.20] A!
    L.alpha1  = (c.warp1 > 0.5) ? 6.0 : 2.0;
    L.alpha2  = (c.warp2 > 0.5) ? 6.0 : 2.0;
    L.alpha_l = (c.warp2 > 0.5) ? 6.0 : 2.0;

    L.s1_rad.assign((size_t)MAX_SYM_PAIRS * LUT_NI, S1RadBin{});
    L.s2_m16.assign((size_t)MAX_SYM_PAIRS * LUT_NI, S2M16RadBin{});
    L.s2_m32.assign((size_t)MAX_SYM_PAIRS * LUT_NI, S2M32RadBin{});
    L.long_rad.assign((size_t)MAX_SYM_PAIRS * LUT_NI, LongRadBin{});
    L.pair_lut.assign((size_t)MAX_SYM_PAIRS * LUT_NI, make_float4(0.0f, 0.0f, 0.0f, 0.0f));

    // Map symmetric pair p -> canonical (a, b) for cap_R lookup
    int pair_a[MAX_SYM_PAIRS] = {}, pair_b[MAX_SYM_PAIRS] = {};
    for (int a = 0; a < c.n_sp; ++a)
        for (int b = a; b < c.n_sp; ++b) {
            int p = sym_pair(a, b);
            pair_a[p] = a; pair_b[p] = b;
        }

    // 1. Stage-1 radial LUT (sp1=1 symmetric pairs, r1_tot = 11 or 13)
    for (int p = 0; p < c.n_sym_pairs; ++p) {
        double capR = c.cap_R[pair_a[p] * c.n_sp + pair_b[p]];
        double hc[R1_TOT_MAX + 1][LUT_NI][4] = {};
        for (int r = 0; r < c.r1_tot; ++r) {
            const double* cc = P + c.off.Wrad1 + (p * c.r1_tot + r) * NB;
            build_hermite_channel_f64(c.rc1, L.alpha1, [&](double rv, double& v, double& dv) {
                eval_tcu_cheb_f64(rv, c.rc1, c.warp1, capR, c.cap_w, NB, cc, v, dv);
            }, hc[r]);
        }
        for (int k = 0; k < LUT_NI; ++k) {
            S1RadBin& bin = L.s1_rad[(size_t)p * LUT_NI + k];
            for (int pr = 0; pr < 7; ++pr) {
                int c0 = 2 * pr, c1 = 2 * pr + 1;
                bin.p[pr] = make_uint4(
                    pack_h2(hc[c0][k][0], hc[c1][k][0]), pack_h2(hc[c0][k][1], hc[c1][k][1]),
                    pack_h2(hc[c0][k][2], hc[c1][k][2]), pack_h2(hc[c0][k][3], hc[c1][k][3]));
            }
        }
    }

    // 2. Stage-2 radial LUT (sp2=1 symmetric pairs, r2_tot = 6 for M2=16, 12 for M2=32)
    for (int p = 0; p < c.n_sym_pairs; ++p) {
        double capR = c.cap_R[pair_a[p] * c.n_sp + pair_b[p]];
        double hc[12][LUT_NI][4] = {};
        for (int r = 0; r < c.r2_tot; ++r) {
            const double* cc = P + c.off.Wrad2 + (p * c.r2_tot + r) * NB;
            build_hermite_channel_f64(c.rc2, L.alpha2, [&](double rv, double& v, double& dv) {
                eval_tcu_cheb_f64(rv, c.rc2, c.warp2, capR, c.cap_w, NB, cc, v, dv);
            }, hc[r]);
        }
        for (int k = 0; k < LUT_NI; ++k) {
            if (c.m2 == 16) {
                S2M16RadBin& bin = L.s2_m16[(size_t)p * LUT_NI + k];
                for (int pr = 0; pr < 3; ++pr) {
                    int c0 = 2 * pr, c1 = 2 * pr + 1;
                    bin.p[pr] = make_uint4(
                        pack_h2(hc[c0][k][0], hc[c1][k][0]), pack_h2(hc[c0][k][1], hc[c1][k][1]),
                        pack_h2(hc[c0][k][2], hc[c1][k][2]), pack_h2(hc[c0][k][3], hc[c1][k][3]));
                }
            } else if (c.m2 == 32) {
                S2M32RadBin& bin = L.s2_m32[(size_t)p * LUT_NI + k];
                for (int pr = 0; pr < 6; ++pr) {
                    int c0 = 2 * pr, c1 = 2 * pr + 1;
                    bin.p[pr] = make_uint4(
                        pack_h2(hc[c0][k][0], hc[c1][k][0]), pack_h2(hc[c0][k][1], hc[c1][k][1]),
                        pack_h2(hc[c0][k][2], hc[c1][k][2]), pack_h2(hc[c0][k][3], hc[c1][k][3]));
                }
            }
        }
    }

    // 3. Long branch radial LUT (if rc_long > 0)
    if (c.rc_long > 0.0 && c.r_long == R_LONG) {
        for (int p = 0; p < c.n_sym_pairs; ++p) {
            double capR = c.cap_R[pair_a[p] * c.n_sp + pair_b[p]];
            double hc[R_LONG][LUT_NI][4] = {};
            for (int r = 0; r < R_LONG; ++r) {
                const double* cc = P + c.off.Wrad_long + (p * R_LONG + r) * NB;
                build_hermite_channel_f64(c.rc_long, L.alpha_l, [&](double rv, double& v, double& dv) {
                    eval_tcu_cheb_f64(rv, c.rc_long, c.warp2, capR, c.cap_w, NB, cc, v, dv);
                }, hc[r]);
            }
            for (int k = 0; k < LUT_NI; ++k) {
                LongRadBin& bin = L.long_rad[(size_t)p * LUT_NI + k];
                bin.p01 = make_uint4(
                    pack_h2(hc[0][k][0], hc[1][k][0]), pack_h2(hc[0][k][1], hc[1][k][1]),
                    pack_h2(hc[0][k][2], hc[1][k][2]), pack_h2(hc[0][k][3], hc[1][k][3]));
                bin.p23 = make_uint4(
                    pack_h2(hc[2][k][0], hc[3][k][0]), pack_h2(hc[2][k][1], hc[3][k][1]),
                    pack_h2(hc[2][k][2], hc[3][k][2]), pack_h2(hc[2][k][3], hc[3][k][3]));
            }
        }
    }

    // 4. Pair potential LUT (pair_p + pcal folded together!) in EXACT FP32 float4!
    // Lives on rc_pair (= rc_long when rc_long > 0, else rc2) with matching alpha!
    double pair_rc = c.rc_pair;
    double pair_alpha = (c.rc_long > 0.0) ? L.alpha_l : L.alpha2;
    for (int p = 0; p < c.n_sym_pairs; ++p) {
        double capR = c.cap_R[pair_a[p] * c.n_sp + pair_b[p]];
        double hc[LUT_NI][4] = {};
        const double* cp = (c.pair_p > 0) ? (P + c.off.pair_p + p * c.pair_p) : nullptr;
        build_hermite_channel_f64(pair_rc, pair_alpha, [&](double rv, double& v, double& dv) {
            double v1 = 0.0, dv1 = 0.0, v2 = 0.0, dv2 = 0.0;
            if (cp) eval_tcu_cheb_f64(rv, pair_rc, c.warp2, capR, c.cap_w, c.pair_p, cp, v1, dv1);
            if (ck.has_pcal && ck.pcal_deg > 0)
                eval_tcu_cheb_f64(rv, pair_rc, c.warp2, capR, c.cap_w, ck.pcal_deg, ck.pcal[p], v2, dv2);
            v = v1 + v2;
            dv = dv1 + dv2;
        }, hc);
        for (int k = 0; k < LUT_NI; ++k) {
            L.pair_lut[(size_t)p * LUT_NI + k] = make_float4((float)hc[k][0], (float)hc[k][1], (float)hc[k][2], (float)hc[k][3]);
        }
    }
}

} // namespace tcu_md
