#pragma once
// TC-UniMP v2 (+ TC-UniMP-Lite) Screen-1 Fast Pure-CUDA Conservative Trainer Core
// Zero-Spill (STACK: 0) Warp-Tile-Per-Atom Edge Kernels + cuBLAS-Ready Layouts
// Exact Primal E/F/Virial + Reverse-over-Forward Dual<Real> Parameter Gradients
// Preserves 100% of mathematical formulas, CLI options, and TCUMP2V2 checkpoint layout.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <string>

#ifdef TCU_F64
using TcuReal = double;
#else
using TcuReal = float;
#endif

// =============================================================================
// Compile-Time Upper Bounds & Mode Constants (100% compatible with TCUMP2V2)
// =============================================================================
constexpr int TCU_MAX_SP        = 4;
constexpr int TCU_MAX_SYM_PAIRS = 10;   // S*(S+1)/2 for S <= 4
constexpr int TCU_MAX_DIR_PAIRS = 16;   // S*S for S <= 4
constexpr int TCU_NB            = 12;   // degree-12 Chebyshev basis
constexpr int TCU_MAX_PDEG      = 36;   // up to 36-term post-training E/F/S pair calibration

// Stage 1: R = (4,4,3) [L=2, 11 splines, M1=31] or (4,4,3,2) [L=3, 13 splines, M1=45]
constexpr int TCU_R1_0          = 4;
constexpr int TCU_R1_1          = 4;
constexpr int TCU_R1_2          = 3;
constexpr int TCU_R1_3          = 2;
constexpr int TCU_R1_TOT_MAX    = 13;
constexpr int TCU_M1_L2         = 31;
constexpr int TCU_M1_MAX        = 45;
constexpr int TCU_MAX_CG        = 4;
constexpr int TCU_KV1           = 6;
constexpr int TCU_KQ1           = 4;
constexpr int TCU_KO1           = 4;
constexpr int TCU_EV1           = 7;    // 6 projected vectors + q[0]*v[0]
constexpr int TCU_EQ1           = 6;    // 4 projected quads + sym0(v0,v0) + sym0(v0,v1)
constexpr int TCU_S1_IN_MAX     = 97;   // 16 + 21 + 10 + 8 + 4 + (10 + 6 + 6) + 16 (two-scale long branch 4*cg)
constexpr int TCU_S1_IN_MAX_V2  = 81;   // legacy TCUMP2V2 checkpoint layout
constexpr int TCU_S1_H_MAX      = 64;
constexpr int TCU_S1_OUT_MAX    = 38;   // 25 (mp16), 17 (lite8), 37 (hea-vec)

// Stage 2: M2 in {8 (2s+2p), 16 (2s+3p+1d), 32 (5s+4p+3d)}
constexpr int TCU_MAX_M2        = 32;
constexpr int TCU_MAX_R2        = 12;
constexpr int TCU_MAX_N2        = 16;
constexpr int TCU_MAX_CG_SC     = 36;
constexpr int TCU_MAX_CG_VC     = 44;
constexpr int TCU_MAX_CG_QD     = 32;
constexpr int TCU_MAX_DY0       = 4;
constexpr int TCU_MAX_DY1       = 5;
constexpr int TCU_MAX_DY2       = 1;
constexpr int TCU_S2_IN_MAX     = 60;   // 35 (mp16), 13 (lite8), 41 (hea-vec) + 16 (two-scale long branch 4*cg)
constexpr int TCU_S2_IN_MAX_V2  = 44;   // legacy TCUMP2V2 checkpoint layout

// Two-scale scalar long branch (--rc-long): 4 scalar radial channels per symmetric species pair
constexpr int TCU_R_LONG        = 4;
constexpr int TCU_MAX_RS_OVR    = 16;   // max --rs-pair overrides (Z-pairs)
constexpr int TCU_S2_H_MAX      = 64;

constexpr int TCU_PKT_MULTIPOLE = 0;    // N2=16: [q0..3, p0(3), p1(3), Q0(5), 1.0]; N2=8: [q0..1, p0(3), p1(3)]
constexpr int TCU_PKT_HEA_VEC   = 1;    // N2=16: [q0, p0..4(15)]

constexpr int TCU_MAX_G123      = 64;
constexpr int TCU_MAX_G233      = 128;

// Device constant memory for exact Gaunt (1,2,3) and (2,3,3) tables
__constant__ int    c_tcu_ng123;
__constant__ int    c_tcu_g123_idx[TCU_MAX_G123];
__constant__ double c_tcu_g123_val[TCU_MAX_G123];
__constant__ int    c_tcu_ng233;
__constant__ int    c_tcu_g233_idx[TCU_MAX_G233];
__constant__ double c_tcu_g233_val[TCU_MAX_G233];

// Optional post-training 36-term E/F/S pair calibration residual (zero during training)
__constant__ int    c_tcu_has_pcal;
__constant__ int    c_tcu_pcal_deg;
__constant__ double c_tcu_pcal[TCU_MAX_SYM_PAIRS][TCU_MAX_PDEG];

// ZBL universal constants
__constant__ double c_tcu_zbl_c[4] = {0.18175, 0.50986, 0.28022, 0.02817};
__constant__ double c_tcu_zbl_d[4] = {3.19980, 0.94229, 0.40290, 0.20162};
constexpr double TCU_ZBL_KE = 14.39964547842567;

// =============================================================================
// Unordered pair helper & Model Config / Parameter Offset Layout (BINARY-IDENTICAL)
// =============================================================================
__host__ __device__ __forceinline__ int tcu_sym_pair(int a, int b) {
    int lo = a < b ? a : b;
    int hi = a < b ? b : a;
    return hi * (hi + 1) / 2 + lo;
}

struct TcuParamOff {
    int Wrad1  = 0; // [n_p1_pairs][r1_tot][TCU_NB]
    int ez     = 0; // [n_sp][cg_eff] if use_ez else 0
    int Pv1    = 0; // [n_sp][4*cg_eff][TCU_KV1]
    int Pq1    = 0; // [n_sp][3*cg_eff][TCU_KQ1]
    int Po1    = 0; // [n_sp][2*cg_eff][TCU_KO1] if lmax==3 else 0
    int W1_1   = 0; // [n_sp][s1_in][h1]
    int b1_1   = 0; // [n_sp][h1]
    int W1_2   = 0; // [n_sp][h1][s1_out]
    int b1_2   = 0; // [n_sp][s1_out]
    int Wrad2  = 0; // [n_p2_pairs][r2_tot][TCU_NB]
    int pair_p = 0; // [n_sym_pairs][pair_p_deg]
    int C0     = 0; // [n_c_sp][n_cg_sc][dy0] if dy0>0 else 0
    int C1     = 0; // [n_c_sp][n_cg_vc][dy1] if dy1>0 else 0
    int C2     = 0; // [n_c_sp][n_cg_qd][dy2] if dy2>0 else 0
    int W2_1   = 0; // [n_sp][s2_mlp_in][h2]
    int b2_1   = 0; // [n_sp][h2]
    int W2_2   = 0; // [n_sp][h2]
    int b2_2   = 0; // [n_sp]
    int u2lin  = 0; // [n_sp][s2_in] if l2_skip else 0
    int total  = 0;
    int Wrad_long = 0; // [n_sym_pairs][TCU_R_LONG][TCU_NB] if rc_long > 0 (allocated LAST, before total)
};

struct TcuModelConfig {
    int    n_sp      = 3;
    int    sp_z[TCU_MAX_SP] = {8, 22, 38, 0};
    double rc1       = 3.6;
    double rc2       = 4.8;
    double rc_pair   = -1.0;               // <= 0 -> rc2; > 0 -> separate cutoff for pair_p & pcal
    double warp1     = 0.0;
    double warp2     = 0.0;
    int    lmax      = 2;                  // 2 or 3
    int    cg        = 2;                  // 2, 3, or 4
    int    cg_eff    = 2;                  // min(n_sp, cg)
    int    use_ez    = 0;                  // 1 if n_sp > cg else 0
    int    sr_lmax1  = 0;                  // 0 or 1
    int    lmax1_z   = 38;                 // Z masked to lmax=1 when sr_lmax1=1
    int    h1        = 32;                 // <= 64
    int    h2        = 32;                 // <= 64
    int    packet    = TCU_PKT_MULTIPOLE;  // 0=multipole, 1=hea-vec
    int    n2        = 16;                 // 8 or 16
    int    m2        = 16;                 // 8, 16, or 32
    int    sp1       = 1;                  // 1=symmetric, 2=directed
    int    sp2       = 1;                  // 1=symmetric, 2=directed
    int    shared_c  = 1;                  // 1=shared C, 0=per-species C_z
    int    std_feat  = 1;                  // 1=standardize in1/in2, 0=raw
    int    h1_skip   = 1;                  // 1=concat Stage-1 hidden into Stage-2 MLP
    int    l2_skip   = 1;                  // 1=linear skip u2lin * in2_n into E2
    int    pair_p    = 12;                 // trainable degree (<= 36)
    int    zbl_on    = 1;
    double zbl_rc    = -1.0;               // -1: Loup-T 0.65*(rcov_i+rcov_j); 0: off; >0: uniform
    double z_c       = 10.0;
    double zbl_rs[TCU_MAX_DIR_PAIRS] = {};
    int    cap_oo    = 0;                  // 0 or 1 (C^2 STO short-contact cap)
    double cap_R[TCU_MAX_DIR_PAIRS] = {};
    double cap_w     = 0.10;
    double b_max     = 15.5;               // soft-bound norm ceiling (<= 16)
    double e0[TCU_MAX_SP] = {};
    double scale     = 1.0;                // output energy scale (rms_f during training)
    double mu1[TCU_S1_IN_MAX];
    double istd1[TCU_S1_IN_MAX];
    double mu2[TCU_S2_IN_MAX];
    double istd2[TCU_S2_IN_MAX];

    // Derived runtime dims
    int n_sym_pairs  = 6;
    int n_p1_pairs   = 6;
    int n_p2_pairs   = 6;
    int r1_tot       = 11;
    int m1           = 31;
    int s1_in        = 51;
    int s1_out       = 25;
    int r2_0         = 2, r2_1 = 3, r2_2 = 1, r2_tot = 6;
    int n_sc_snd     = 5, n_vc_snd = 2, n_qd_snd = 1;
    int dy0          = 4, dy1 = 2, dy2 = 1;
    int n_cg_sc      = 17, n_cg_vc = 24, n_cg_qd = 14;
    int s2_in        = 35;
    int s2_mlp_in    = 67;
    int n_c_sp       = 1;
    TcuParamOff off;

    // ---- v3 extensions (appended; legacy TCUMP2V2 checkpoints convert via TcuModelConfigV2Disk) ----
    double rc_long   = 0.0;                // > 0 -> two-scale scalar long branch (4*cg_eff invariants -> in1 & in2)
    int    r_long    = 0;                  // TCU_R_LONG if rc_long > 0 else 0
    int    n_long    = 0;                  // r_long * cg_eff (appended columns in in1 and in2)
    int    n_rs_ovr  = 0;                  // --rs-pair per-Z-pair ZBL cutoff overrides
    int    rs_ovr_za[TCU_MAX_RS_OVR] = {};
    int    rs_ovr_zb[TCU_MAX_RS_OVR] = {};
    double rs_ovr_val[TCU_MAX_RS_OVR] = {};

    __host__ __device__ TcuModelConfig() {
        for (int k = 0; k < TCU_S1_IN_MAX; ++k) { mu1[k] = 0.0; istd1[k] = 1.0; }
        for (int k = 0; k < TCU_S2_IN_MAX; ++k) { mu2[k] = 0.0; istd2[k] = 1.0; }
    }

    __host__ void reset_std() {
        for (int k = 0; k < TCU_S1_IN_MAX; ++k) { mu1[k] = 0.0; istd1[k] = 1.0; }
        for (int k = 0; k < TCU_S2_IN_MAX; ++k) { mu2[k] = 0.0; istd2[k] = 1.0; }
    }

    __host__ void finalize(const double* cov_rad_table) {
        if (n_sp < 1 || n_sp > TCU_MAX_SP) { fprintf(stderr, "Bad n_sp=%d\n", n_sp); std::exit(1); }
        if (lmax != 2 && lmax != 3) { fprintf(stderr, "Bad lmax=%d (need 2 or 3)\n", lmax); std::exit(1); }
        if (cg < 1 || cg > TCU_MAX_CG) { fprintf(stderr, "Bad cg=%d (need 1..4)\n", cg); std::exit(1); }
        if (h1 < 1 || h1 > TCU_S1_H_MAX) { fprintf(stderr, "Bad h1=%d\n", h1); std::exit(1); }
        if (h2 < 1 || h2 > TCU_S2_H_MAX) { fprintf(stderr, "Bad h2=%d\n", h2); std::exit(1); }
        if (packet == TCU_PKT_HEA_VEC) n2 = 16;
        if (n2 != 8 && n2 != 16) { fprintf(stderr, "Bad n2=%d (need 8 or 16)\n", n2); std::exit(1); }
        if (m2 != 8 && m2 != 16 && m2 != 32) { fprintf(stderr, "Bad m2=%d (need 8, 16, or 32)\n", m2); std::exit(1); }
        if (sp1 != 1 && sp1 != 2) { fprintf(stderr, "Bad sp1=%d (need 1 or 2)\n", sp1); std::exit(1); }
        if (sp2 != 1 && sp2 != 2) { fprintf(stderr, "Bad sp2=%d (need 1 or 2)\n", sp2); std::exit(1); }
        if (std_feat != 0 && std_feat != 1) { fprintf(stderr, "Bad std_feat=%d (need 0 or 1)\n", std_feat); std::exit(1); }
        if (h1_skip != 0 && h1_skip != 1) { fprintf(stderr, "Bad h1_skip=%d (need 0 or 1)\n", h1_skip); std::exit(1); }
        if (l2_skip != 0 && l2_skip != 1) { fprintf(stderr, "Bad l2_skip=%d (need 0 or 1)\n", l2_skip); std::exit(1); }
        if (pair_p < 0 || pair_p > TCU_MAX_PDEG) { fprintf(stderr, "Bad pair_p=%d\n", pair_p); std::exit(1); }

        if (!(rc_long > 0.0)) rc_long = 0.0;
        if (rc_pair <= 0.0) rc_pair = (rc_long > 0.0) ? std::max(rc2, rc_long) : rc2;
        if (n_rs_ovr < 0 || n_rs_ovr > TCU_MAX_RS_OVR) { fprintf(stderr, "Bad n_rs_ovr=%d\n", n_rs_ovr); std::exit(1); }

        n_sym_pairs = n_sp * (n_sp + 1) / 2;
        n_p1_pairs  = (sp1 == 1) ? n_sym_pairs : (n_sp * n_sp);
        n_p2_pairs  = (sp2 == 1) ? n_sym_pairs : (n_sp * n_sp);
        use_ez      = (n_sp > cg) ? 1 : 0;
        cg_eff      = use_ez ? cg : n_sp;
        r_long      = (rc_long > 0.0) ? TCU_R_LONG : 0;
        n_long      = r_long * cg_eff;

        r1_tot = (lmax == 3) ? 13 : 11;
        m1     = (lmax == 3) ? 45 : 31;
        s1_in  = TCU_R1_0 * cg_eff + 21 + 10 + 8 + 4 + ((lmax == 3) ? (10 + 6 + 6) : 0);

        if (packet == TCU_PKT_HEA_VEC) {
            s1_out   = 1 + 1 + 5 * TCU_EV1; // 37
            n_sc_snd = 1; n_vc_snd = 5; n_qd_snd = 0;
            dy0 = 0; dy1 = 5; dy2 = 0;
            s2_in = 1 + 15 + 25; // 41
            b_max = 16.0;
        } else if (n2 == 8) {
            s1_out   = 1 + 2 + 2 * TCU_EV1; // 17
            n_sc_snd = 2; n_vc_snd = 2; n_qd_snd = 0;
            dy0 = 1; dy1 = 2; dy2 = 0;
            s2_in = 1 + 2 + 3 + 4 + 3; // 13
            b_max = 16.0;
        } else {
            s1_out   = 1 + 4 + 2 * TCU_EV1 + TCU_EQ1; // 25
            n_sc_snd = 5; n_vc_snd = 2; n_qd_snd = 1;
            dy0 = 4; dy1 = 2; dy2 = 1;
            s2_in = 4 + 4 + 3 + 4 + 1 + 1 + 3 + 3 + 4 + 3 + 4 + 1; // 35
            b_max = 15.5; // sqrt(15.5^2 + 1^2) = 15.53 < 16
        }
        // Two-scale long branch: append 4*cg_eff scalars G_long to BOTH in1 and in2 (standardized by mu/istd)
        s1_in += n_long;
        s2_in += n_long;
        if (s1_in > TCU_S1_IN_MAX || s2_in > TCU_S2_IN_MAX) {
            fprintf(stderr, "Bad s1_in=%d / s2_in=%d (max %d / %d)\n", s1_in, s2_in, TCU_S1_IN_MAX, TCU_S2_IN_MAX); std::exit(1);
        }
        s2_mlp_in = (h1_skip ? h1 : 0) + s2_in;

        if (m2 == 8)       { r2_0 = 2; r2_1 = 2; r2_2 = 0; r2_tot = 4; }
        else if (m2 == 16) { r2_0 = 2; r2_1 = 3; r2_2 = 1; r2_tot = 6; }
        else               { r2_0 = 5; r2_1 = 4; r2_2 = 3; r2_tot = 12; }

        n_cg_sc = r2_0 * n_sc_snd + r2_1 * n_vc_snd + r2_2 * n_qd_snd;
        n_cg_vc = r2_0 * n_vc_snd + r2_1 * n_sc_snd + r2_1 * n_qd_snd + r2_2 * n_vc_snd;
        n_cg_qd = r2_0 * n_qd_snd + r2_2 * n_sc_snd + r2_1 * n_vc_snd + r2_2 * n_qd_snd;
        n_c_sp  = shared_c ? 1 : n_sp;

        // ZBL pair cutoffs & optional C^2 short-contact cap
        zbl_on = (zbl_rc == 0.0) ? 0 : 1;
        for (int a = 0; a < n_sp; ++a) {
            for (int b = 0; b < n_sp; ++b) {
                int za = sp_z[a], zb = sp_z[b];
                double rs = 0.0;
                if (zbl_on) {
                    if (zbl_rc > 0.0) rs = zbl_rc;
                    else rs = 0.65 * (cov_rad_table[za] + cov_rad_table[zb]);
                }
                double cr = 0.0;
                if (cap_oo) {
                    int zlo = std::min(za, zb), zhi = std::max(za, zb);
                    if (zlo == 22 && zhi == 22) cr = 3.44;
                    else if (zlo == 22 && zhi == 38) cr = 2.80;
                    else if (zlo == 38 && zhi == 38) cr = 3.23;
                    else if (zlo == 8  && zhi == 8) {
                        cr = 2.12;
                        if (zbl_on) rs = std::max(rs, 2.12);
                    }
                }
                zbl_rs[a * n_sp + b] = rs;
                cap_R[a * n_sp + b]  = cr;
            }
        }
        // --rs-pair per-species-pair ZBL cutoff overrides (Loup-T syntax; applied symmetrically, override wins)
        for (int k = 0; k < n_rs_ovr; ++k) {
            int a = -1, b = -1;
            for (int s = 0; s < n_sp; ++s) {
                if (sp_z[s] == rs_ovr_za[k]) a = s;
                if (sp_z[s] == rs_ovr_zb[k]) b = s;
            }
            if (a < 0 || b < 0) continue; // Z-pair not present in this dataset
            double v = std::max(0.0, rs_ovr_val[k]);
            zbl_rs[a * n_sp + b] = v;
            zbl_rs[b * n_sp + a] = v;
            if (v > 0.0) zbl_on = 1;
        }

        // Exact contiguous parameter offsets (zero wasted padding!)
        int cur = 0;
        auto alloc = [&](int n) { int o = cur; cur += n; return o; };
        off.Wrad1  = alloc(n_p1_pairs * r1_tot * TCU_NB);
        off.ez     = alloc(use_ez ? (n_sp * cg_eff) : 0);
        off.Pv1    = alloc(n_sp * (TCU_R1_1 * cg_eff) * TCU_KV1);
        off.Pq1    = alloc(n_sp * (TCU_R1_2 * cg_eff) * TCU_KQ1);
        off.Po1    = alloc((lmax == 3) ? (n_sp * (TCU_R1_3 * cg_eff) * TCU_KO1) : 0);
        off.W1_1   = alloc(n_sp * s1_in * h1);
        off.b1_1   = alloc(n_sp * h1);
        off.W1_2   = alloc(n_sp * h1 * s1_out);
        off.b1_2   = alloc(n_sp * s1_out);
        off.Wrad2  = alloc(n_p2_pairs * r2_tot * TCU_NB);
        off.pair_p = alloc(n_sym_pairs * pair_p);
        off.C0     = alloc((dy0 > 0) ? (n_c_sp * n_cg_sc * dy0) : 0);
        off.C1     = alloc((dy1 > 0) ? (n_c_sp * n_cg_vc * dy1) : 0);
        off.C2     = alloc((dy2 > 0) ? (n_c_sp * n_cg_qd * dy2) : 0);
        off.W2_1   = alloc(n_sp * s2_mlp_in * h2);
        off.b2_1   = alloc(n_sp * h2);
        off.W2_2   = alloc(n_sp * h2);
        off.b2_2   = alloc(n_sp);
        off.u2lin  = alloc(l2_skip ? (n_sp * s2_in) : 0);
        off.Wrad_long = alloc(r_long ? (n_sym_pairs * TCU_R_LONG * TCU_NB) : 0); // appended -> rc_long=0 layout unchanged
        off.total  = cur;
    }

    __host__ double max_rc() const {
        double r = std::max(std::max(rc1, rc2), rc_pair);
        if (rc_long > 0.0) r = std::max(r, rc_long);
        if (zbl_on) {
            for (int k = 0; k < n_sp * n_sp; ++k) r = std::max(r, zbl_rs[k]);
        }
        return r;
    }

    __host__ __device__ __forceinline__ int mask_l2_of(int sp) const {
        return (sr_lmax1 && sp_z[sp] == lmax1_z) ? 0 : 1;
    }
};

// Compact kernel config (omits 2 KB mu1/istd1/mu2/istd2 arrays for tiny CONSTANT[0] in edge kernels!)
struct TcuEdgeCfg {
    int n_sp, cg_eff, use_ez, sr_lmax1, lmax1_z, lmax;
    int sp1, sp2, n_sym_pairs, n_p1_pairs, n_p2_pairs;
    int packet, n2, m2, r2_0, r2_1, r2_2, r2_tot;
    int dy0, dy1, dy2, n_cg_sc, n_cg_vc, n_cg_qd;
    int pair_p, zbl_on;
    int sp_z[TCU_MAX_SP];
    double z_c, cap_w, rc_pair, warp2;
    double zbl_rs[TCU_MAX_DIR_PAIRS];
    double cap_R[TCU_MAX_DIR_PAIRS];
    TcuParamOff off;

    __host__ static TcuEdgeCfg from(const TcuModelConfig& c) {
        TcuEdgeCfg e{};
        e.n_sp = c.n_sp; e.cg_eff = c.cg_eff; e.use_ez = c.use_ez;
        e.sr_lmax1 = c.sr_lmax1; e.lmax1_z = c.lmax1_z; e.lmax = c.lmax;
        e.sp1 = c.sp1; e.sp2 = c.sp2;
        e.n_sym_pairs = c.n_sym_pairs; e.n_p1_pairs = c.n_p1_pairs; e.n_p2_pairs = c.n_p2_pairs;
        e.packet = c.packet; e.n2 = c.n2; e.m2 = c.m2;
        e.r2_0 = c.r2_0; e.r2_1 = c.r2_1; e.r2_2 = c.r2_2; e.r2_tot = c.r2_tot;
        e.dy0 = c.dy0; e.dy1 = c.dy1; e.dy2 = c.dy2;
        e.n_cg_sc = c.n_cg_sc; e.n_cg_vc = c.n_cg_vc; e.n_cg_qd = c.n_cg_qd;
        e.pair_p = c.pair_p; e.zbl_on = c.zbl_on;
        for (int s = 0; s < TCU_MAX_SP; ++s) e.sp_z[s] = c.sp_z[s];
        e.z_c = c.z_c; e.cap_w = c.cap_w; e.rc_pair = c.rc_pair; e.warp2 = c.warp2;
        for (int k = 0; k < TCU_MAX_DIR_PAIRS; ++k) { e.zbl_rs[k] = c.zbl_rs[k]; e.cap_R[k] = c.cap_R[k]; }
        e.off = c.off;
        return e;
    }

    __device__ __forceinline__ int mask_l2_of(int sp) const {
        return (sr_lmax1 && sp_z[sp] == lmax1_z) ? 0 : 1;
    }
};

// =============================================================================
// Dual<Real>, RevAdj<Real>, Dn3<Real>, and Math / Warp Primitives
// =============================================================================
template <typename T>
struct Dual {
    T v, d;
    __host__ __device__ __forceinline__ Dual() : v((T)0), d((T)0) {}
    __host__ __device__ __forceinline__ Dual(T vv) : v(vv), d((T)0) {}
    __host__ __device__ __forceinline__ Dual(T vv, T dd) : v(vv), d(dd) {}
    __host__ __device__ __forceinline__ Dual operator+(const Dual& o) const { return {v + o.v, d + o.d}; }
    __host__ __device__ __forceinline__ Dual operator-(const Dual& o) const { return {v - o.v, d - o.d}; }
    __host__ __device__ __forceinline__ Dual operator-() const { return {-v, -d}; }
    __host__ __device__ __forceinline__ Dual operator*(const Dual& o) const { return {v * o.v, v * o.d + d * o.v}; }
    __host__ __device__ __forceinline__ Dual operator*(T c) const { return {v * c, d * c}; }
};

template <typename T>
struct RevAdj {
    T bv, bd;
    __host__ __device__ __forceinline__ RevAdj() : bv((T)0), bd((T)0) {}
    __host__ __device__ __forceinline__ RevAdj(T v, T d) : bv(v), bd(d) {}
};

template <typename T>
struct Dn3 {
    T v, d[3];
    __host__ __device__ __forceinline__ Dn3() : v((T)0), d{(T)0, (T)0, (T)0} {}
    __host__ __device__ __forceinline__ Dn3(T vv) : v(vv), d{(T)0, (T)0, (T)0} {}
    __host__ __device__ __forceinline__ Dn3(T vv, T d0, T d1, T d2) : v(vv), d{d0, d1, d2} {}
    __host__ __device__ __forceinline__ Dn3 operator+(const Dn3& o) const {
        return {v + o.v, d[0] + o.d[0], d[1] + o.d[1], d[2] + o.d[2]};
    }
    __host__ __device__ __forceinline__ Dn3 operator-(const Dn3& o) const {
        return {v - o.v, d[0] - o.d[0], d[1] - o.d[1], d[2] - o.d[2]};
    }
    __host__ __device__ __forceinline__ Dn3 operator*(const Dn3& o) const {
        return {v * o.v, v * o.d[0] + d[0] * o.v, v * o.d[1] + d[1] * o.v, v * o.d[2] + d[2] * o.v};
    }
    __host__ __device__ __forceinline__ Dn3 operator*(T c) const {
        return {v * c, d[0] * c, d[1] * c, d[2] * c};
    }
};

template <typename T>
__device__ __forceinline__ void addA(RevAdj<T>& dst, const RevAdj<T>& src, T sc = (T)1) {
    dst.bv += sc * src.bv;
    dst.bd += sc * src.bd;
}

template <typename T>
__device__ __forceinline__ void adj_mul(const Dual<T>& a, const Dual<T>& b, RevAdj<T>& aa, RevAdj<T>& ab, const RevAdj<T>& az) {
    aa.bv += az.bv * b.v + az.bd * b.d;
    aa.bd += az.bd * b.v;
    ab.bv += az.bv * a.v + az.bd * a.d;
    ab.bd += az.bd * a.v;
}

template <typename T>
__device__ __forceinline__ T tcu_exp(T x) { return exp(x); }
template <> __device__ __forceinline__ float tcu_exp<float>(float x) { return expf(x); }

template <typename T>
__device__ __forceinline__ T tcu_sqrt(T x) { return sqrt(x); }
template <> __device__ __forceinline__ float tcu_sqrt<float>(float x) { return sqrtf(x); }

template <typename T>
__device__ __forceinline__ T tcu_rsqrt(T x) { return rsqrt(x); }
template <> __device__ __forceinline__ float tcu_rsqrt<float>(float x) { return rsqrtf(x); }

template <typename T>
__device__ __forceinline__ Dual<T> silu_dual(const Dual<T>& x) {
    T sig = (T)1 / ((T)1 + tcu_exp(-x.v));
    T ds  = sig * ((T)1 + x.v * ((T)1 - sig));
    return {x.v * sig, ds * x.d};
}

template <typename T>
__device__ __forceinline__ void adj_silu(const Dual<T>& x, RevAdj<T>& ax, const RevAdj<T>& az) {
    T sig   = (T)1 / ((T)1 + tcu_exp(-x.v));
    T onems = (T)1 - sig;
    T ds    = sig * ((T)1 + x.v * onems);
    T d2s   = sig * onems * ((T)2 + x.v * ((T)1 - (T)2 * sig));
    ax.bv += az.bv * ds + az.bd * d2s * x.d;
    ax.bd += az.bd * ds;
}

template <typename T>
__device__ __forceinline__ Dual<T> rsqrt_dual(const Dual<T>& u) {
    T s = tcu_rsqrt(u.v);
    T ds = (T)(-0.5) * s * s * s;
    return {s, ds * u.d};
}

template <typename T>
__device__ __forceinline__ void adj_rsqrt(const Dual<T>& u, RevAdj<T>& au, const RevAdj<T>& az) {
    T s   = tcu_rsqrt(u.v);
    T s3  = s * s * s;
    T ds  = (T)(-0.5) * s3;
    T d2s = (T)(0.75) * s3 * s * s;
    au.bv += az.bv * ds + az.bd * d2s * u.d;
    au.bd += az.bd * ds;
}

template <typename T>
__device__ __forceinline__ T tcu_warp_sum(T v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Register-safe 5-way select / accumulate (prevents NVCC local stack spills on runtime index!)
template <typename N>
__device__ __forceinline__ N tcu_sel5(const N p[5], int idx) {
    return (idx == 0) ? p[0] : ((idx == 1) ? p[1] : ((idx == 2) ? p[2] : ((idx == 3) ? p[3] : p[4])));
}
template <typename T>
__device__ __forceinline__ void tcu_add5_r(T p[5], int idx, T v) {
    if (idx == 0) p[0] += v;
    else if (idx == 1) p[1] += v;
    else if (idx == 2) p[2] += v;
    else if (idx == 3) p[3] += v;
    else p[4] += v;
}
template <typename T>
__device__ __forceinline__ void tcu_add5_a(RevAdj<T> p[5], int idx, const RevAdj<T>& v) {
    if (idx == 0) addA(p[0], v);
    else if (idx == 1) addA(p[1], v);
    else if (idx == 2) addA(p[2], v);
    else if (idx == 3) addA(p[3], v);
    else addA(p[4], v);
}

// =============================================================================
// C^2 Short-Contact Radius Cap & Zero-Array Chebyshev SoA Writer
// =============================================================================
template <typename Real>
__host__ __device__ __forceinline__ void cap_r_primal(Real r, Real R, Real w, Real& r_eff, Real& dr_eff_dr) {
    if (R <= (Real)0 || r >= R) {
        r_eff = r;
        dr_eff_dr = (Real)1;
    } else if (r <= R - (Real)2 * w) {
        r_eff = R - w;
        dr_eff_dr = (Real)0;
    } else {
        Real t = (r - R + (Real)2 * w) / ((Real)2 * w);
        Real t2 = t * t;
        r_eff = R - w + w * t2 * t * ((Real)2 - t);
        dr_eff_dr = t2 * ((Real)3 - (Real)2 * t);
    }
}

// Writes Chebyshev basis & derivative (with dr_eff_dr folded in) directly into SoA [nb, E] with 0 stack!
template <typename Real>
__device__ __forceinline__ void cheb_lin_store_soa(
    int e, int E, Real r_eff, Real dr_eff_dr, Real inv_rc, Real warp, int nb,
    Real* __restrict__ B_soa, Real* __restrict__ dB_soa)
{
    Real t = r_eff * inv_rc;
    if (t >= (Real)1) {
        for (int k = 0; k < nb; ++k) {
            B_soa[(size_t)k * E + e]  = (Real)0;
            dB_soa[(size_t)k * E + e] = (Real)0;
        }
        return;
    }
    Real t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
    Real env  = (Real)1 - (Real)21 * t5 + (Real)35 * t6 - (Real)15 * t7;
    Real denv = (Real)(-105) * t4 + (Real)210 * t5 - (Real)105 * t6;
    Real den  = (Real)1 + warp * t;
    Real iden = (Real)1 / den;
    Real w    = ((Real)1 + warp) * t * iden;
    Real dw   = ((Real)1 + warp) * iden * iden;
    Real x    = (Real)2 * w - (Real)1;
    Real dx   = (Real)2 * dw;
    Real scale_r = inv_rc * dr_eff_dr;

    Real T0 = (Real)1, dT0 = (Real)0;
    Real T1 = x,       dT1 = (Real)1;
    if (nb > 0) {
        B_soa[e]  = env * T0;
        dB_soa[e] = scale_r * (denv * T0);
    }
    if (nb > 1) {
        B_soa[(size_t)E + e]  = env * T1;
        dB_soa[(size_t)E + e] = scale_r * (denv * T1 + env * dT1 * dx);
    }
    for (int k = 2; k < nb; ++k) {
        Real Tk  = (Real)2 * x * T1 - T0;
        Real dTk = (Real)2 * T1 + (Real)2 * x * dT1 - dT0;
        B_soa[(size_t)k * E + e]  = env * Tk;
        dB_soa[(size_t)k * E + e] = scale_r * (denv * Tk + env * dTk * dx);
        T0 = T1; T1 = Tk; dT0 = dT1; dT1 = dTk;
    }
}

// =============================================================================
// Orthonormal l=3 Spherical Harmonics & Cartesian Quadrupole -> Y2 Isometry
// =============================================================================
template <typename Real, typename N>
__host__ __device__ __forceinline__ void eval_sh3(const N& x, const N& y, const N& z, N out[7]) {
    const Real S3  = (Real)1.7320508075688772935;
    const Real S5  = (Real)2.2360679774997896964;
    const Real S56 = (Real)0.91287092917527685576;
    const Real S38 = (Real)0.61237243569579452455;
    const Real C3  = (Real)2.6457513110645905905;
    N y2   = y * y;
    N x2z2 = x * x + z * z;
    N s20  = (x * z) * S3;
    N s24  = (z * z - x * x) * ((Real)0.5 * S3);
    N t4   = y2 * (Real)4 - x2z2;
    out[0] = (s20 * z + s24 * x) * (C3 * S56);
    out[1] = (s20 * y) * (C3 * S5);
    out[2] = (t4 * x) * (C3 * S38);
    out[3] = (y * (y2 * (Real)2 - x2z2 * (Real)3)) * (C3 * (Real)0.5);
    out[4] = (z * t4) * (C3 * S38);
    out[5] = (s24 * y) * (C3 * S5);
    out[6] = (s24 * z - s20 * x) * (C3 * S56);
}

__host__ inline void eval_sh_full_host(double x, double y, double z, double out[16]) {
    const double S3 = std::sqrt(3.0), C1 = std::sqrt(3.0), C2 = std::sqrt(5.0);
    out[0] = 1.0;
    out[1] = C1 * x; out[2] = C1 * y; out[3] = C1 * z;
    double y2 = y * y, x2z2 = x * x + z * z;
    double s20 = S3 * (x * z), s21 = S3 * (x * y), s22 = y2 - 0.5 * x2z2, s23 = S3 * (y * z),
           s24 = 0.5 * S3 * (z * z - x * x);
    out[4] = C2 * s20; out[5] = C2 * s21; out[6] = C2 * s22; out[7] = C2 * s23; out[8] = C2 * s24;
    double y3[7];
    eval_sh3<double, double>(x, y, z, y3);
    for (int m = 0; m < 7; ++m) out[9 + m] = y3[m];
}

template <typename Real, typename N>
__device__ __forceinline__ void cart_q_to_sh2(const N q[5], N p2[5]) {
    const Real S2  = (Real)1.4142135623730950488;
    const Real S15 = (Real)1.2247448713915890491;
    const Real S05 = (Real)0.7071067811865475244;
    p2[0] = q[3] * S2;
    p2[1] = q[2] * S2;
    p2[2] = q[1] * S15;
    p2[3] = q[4] * S2;
    p2[4] = (q[0] * (Real)(-2) - q[1]) * S05;
}

template <typename Real>
__device__ __forceinline__ void cart_q_to_sh2_bwd_primal(const Real dp2[5], Real dq[5]) {
    const Real S2  = (Real)1.4142135623730950488;
    const Real S15 = (Real)1.2247448713915890491;
    const Real S05 = (Real)0.7071067811865475244;
    dq[0] += -S2  * dp2[4];
    dq[1] +=  S15 * dp2[2] - S05 * dp2[4];
    dq[2] +=  S2  * dp2[1];
    dq[3] +=  S2  * dp2[0];
    dq[4] +=  S2  * dp2[3];
}

template <typename Real>
__device__ __forceinline__ void cart_q_to_sh2_bwd_dual(const RevAdj<Real> ap2[5], RevAdj<Real> aq[5]) {
    const Real S2  = (Real)1.4142135623730950488;
    const Real S15 = (Real)1.2247448713915890491;
    const Real S05 = (Real)0.7071067811865475244;
    addA(aq[0], ap2[4], -S2);
    addA(aq[1], ap2[2],  S15);
    addA(aq[1], ap2[4], -S05);
    addA(aq[2], ap2[1],  S2);
    addA(aq[3], ap2[0],  S2);
    addA(aq[4], ap2[3],  S2);
}

// =============================================================================
// O(3) Tensor Contraction Primitives (Primal, Primal-Bwd, Dual-Fwd, Dual-Rev)
// =============================================================================
template <typename Real>
__device__ __forceinline__ Real q_frob_primal(const Real a[5], const Real b[5]) {
    Real az = -a[0] - a[1], bz = -b[0] - b[1];
    return a[0]*b[0] + a[1]*b[1] + az*bz + (Real)2*(a[2]*b[2] + a[3]*b[3] + a[4]*b[4]);
}

template <typename Real>
__device__ __forceinline__ Dual<Real> q_frob_dual(const Dual<Real> a[5], const Dual<Real> b[5]) {
    Dual<Real> az = -(a[0] + a[1]), bz = -(b[0] + b[1]);
    return a[0]*b[0] + a[1]*b[1] + az*bz + (a[2]*b[2] + a[3]*b[3] + a[4]*b[4]) * (Real)2;
}

template <typename Real>
__device__ __forceinline__ void q_frob_bwd_primal(Real g, const Real a[5], const Real b[5], Real da[5], Real db[5]) {
    Real az = -a[0] - a[1], bz = -b[0] - b[1];
    da[0] += g*(b[0] - bz); da[1] += g*(b[1] - bz);
    da[2] += (Real)2*g*b[2]; da[3] += (Real)2*g*b[3]; da[4] += (Real)2*g*b[4];
    db[0] += g*(a[0] - az); db[1] += g*(a[1] - az);
    db[2] += (Real)2*g*a[2]; db[3] += (Real)2*g*a[3]; db[4] += (Real)2*g*a[4];
}

template <typename Real>
__device__ __forceinline__ void q_frob_bwd_dual(
    const RevAdj<Real>& ag, const Dual<Real> a[5], const Dual<Real> b[5], RevAdj<Real> aa[5], RevAdj<Real> ab[5])
{
    Dual<Real> az = -(a[0] + a[1]), bz = -(b[0] + b[1]);
    RevAdj<Real> aaz, abz, ag2(ag.bv * (Real)2, ag.bd * (Real)2);
    adj_mul(a[0], b[0], aa[0], ab[0], ag);
    adj_mul(a[1], b[1], aa[1], ab[1], ag);
    adj_mul(az,   bz,   aaz,   abz,   ag);
    addA(aa[0], aaz, (Real)-1); addA(aa[1], aaz, (Real)-1);
    addA(ab[0], abz, (Real)-1); addA(ab[1], abz, (Real)-1);
    adj_mul(a[2], b[2], aa[2], ab[2], ag2);
    adj_mul(a[3], b[3], aa[3], ab[3], ag2);
    adj_mul(a[4], b[4], aa[4], ab[4], ag2);
}

template <typename Real>
__device__ __forceinline__ Real vQv_primal(const Real va[3], const Real Q[5], const Real vb[3]) {
    return Q[0]*(va[0]*vb[0] - va[2]*vb[2]) + Q[1]*(va[1]*vb[1] - va[2]*vb[2])
         + Q[2]*(va[0]*vb[1] + va[1]*vb[0]) + Q[3]*(va[0]*vb[2] + va[2]*vb[0]) + Q[4]*(va[1]*vb[2] + va[2]*vb[1]);
}

template <typename Real>
__device__ __forceinline__ Dual<Real> vQv_dual(const Dual<Real> va[3], const Dual<Real> Q[5], const Dual<Real> vb[3]) {
    return Q[0]*(va[0]*vb[0] - va[2]*vb[2]) + Q[1]*(va[1]*vb[1] - va[2]*vb[2])
         + Q[2]*(va[0]*vb[1] + va[1]*vb[0]) + Q[3]*(va[0]*vb[2] + va[2]*vb[0]) + Q[4]*(va[1]*vb[2] + va[2]*vb[1]);
}

template <typename Real>
__device__ __forceinline__ void vQv_bwd_primal(
    Real g, const Real va[3], const Real Q[5], const Real vb[3], Real dva[3], Real dQ[5], Real dvb[3])
{
    Real qz = -Q[0] - Q[1];
    dQ[0] += g*(va[0]*vb[0] - va[2]*vb[2]);
    dQ[1] += g*(va[1]*vb[1] - va[2]*vb[2]);
    dQ[2] += g*(va[0]*vb[1] + va[1]*vb[0]);
    dQ[3] += g*(va[0]*vb[2] + va[2]*vb[0]);
    dQ[4] += g*(va[1]*vb[2] + va[2]*vb[1]);
    dva[0] += g*(Q[0]*vb[0] + Q[2]*vb[1] + Q[3]*vb[2]);
    dva[1] += g*(Q[2]*vb[0] + Q[1]*vb[1] + Q[4]*vb[2]);
    dva[2] += g*(Q[3]*vb[0] + Q[4]*vb[1] + qz  *vb[2]);
    dvb[0] += g*(Q[0]*va[0] + Q[2]*va[1] + Q[3]*va[2]);
    dvb[1] += g*(Q[2]*va[0] + Q[1]*va[1] + Q[4]*va[2]);
    dvb[2] += g*(Q[3]*va[0] + Q[4]*va[1] + qz  *va[2]);
}

template <typename Real>
__device__ __forceinline__ void vQv_bwd_dual(
    const RevAdj<Real>& ag, const Dual<Real> va[3], const Dual<Real> Q[5], const Dual<Real> vb[3],
    RevAdj<Real> ava[3], RevAdj<Real> aQ[5], RevAdj<Real> avb[3])
{
    Dual<Real> d0 = va[0]*vb[0] - va[2]*vb[2];
    Dual<Real> d1 = va[1]*vb[1] - va[2]*vb[2];
    Dual<Real> d2 = va[0]*vb[1] + va[1]*vb[0];
    Dual<Real> d3 = va[0]*vb[2] + va[2]*vb[0];
    Dual<Real> d4 = va[1]*vb[2] + va[2]*vb[1];
    RevAdj<Real> ad0, ad1, ad2, ad3, ad4;
    adj_mul(Q[0], d0, aQ[0], ad0, ag);
    adj_mul(Q[1], d1, aQ[1], ad1, ag);
    adj_mul(Q[2], d2, aQ[2], ad2, ag);
    adj_mul(Q[3], d3, aQ[3], ad3, ag);
    adj_mul(Q[4], d4, aQ[4], ad4, ag);
    RevAdj<Real> madz(-(ad0.bv + ad1.bv), -(ad0.bd + ad1.bd));
    adj_mul(va[0], vb[0], ava[0], avb[0], ad0);
    adj_mul(va[1], vb[1], ava[1], avb[1], ad1);
    adj_mul(va[2], vb[2], ava[2], avb[2], madz);
    adj_mul(va[0], vb[1], ava[0], avb[1], ad2); adj_mul(va[1], vb[0], ava[1], avb[0], ad2);
    adj_mul(va[0], vb[2], ava[0], avb[2], ad3); adj_mul(va[2], vb[0], ava[2], avb[0], ad3);
    adj_mul(va[1], vb[2], ava[1], avb[2], ad4); adj_mul(va[2], vb[1], ava[2], avb[1], ad4);
}

template <typename Real>
__device__ __forceinline__ Real trQ3_primal(const Real Q[5]) {
    Real q0 = Q[0], q1 = Q[1], q2 = Q[2], q3 = Q[3], q4 = Q[4], qz = -q0 - q1;
    return (Real)3*(q0*q1*qz + (q0 + q1)*q2*q2 - q1*q3*q3 - q0*q4*q4) + (Real)6*q2*q3*q4;
}

template <typename Real>
__device__ __forceinline__ Dual<Real> trQ3_dual(const Dual<Real> Q[5]) {
    Dual<Real> q0 = Q[0], q1 = Q[1], q2 = Q[2], q3 = Q[3], q4 = Q[4], qz = -(q0 + q1);
    return (q0*q1*qz + (q0 + q1)*q2*q2 - q1*q3*q3 - q0*q4*q4) * (Real)3 + q2*q3*q4 * (Real)6;
}

template <typename Real>
__device__ __forceinline__ void trQ3_bwd_primal(Real g, const Real Q[5], Real dQ[5]) {
    Real q0 = Q[0], q1 = Q[1], q2 = Q[2], q3 = Q[3], q4 = Q[4];
    dQ[0] += g * (Real)3 * (-q1*q1 - (Real)2*q0*q1 + q2*q2 - q4*q4);
    dQ[1] += g * (Real)3 * (-q0*q0 - (Real)2*q0*q1 + q2*q2 - q3*q3);
    dQ[2] += g * (Real)6 * ((q0 + q1)*q2 + q3*q4);
    dQ[3] += g * (Real)6 * (-q1*q3 + q2*q4);
    dQ[4] += g * (Real)6 * (-q0*q4 + q2*q3);
}

template <typename Real>
__device__ __forceinline__ void trQ3_bwd_dual(const RevAdj<Real>& ag, const Dual<Real> Q[5], RevAdj<Real> aQ[5]) {
    RevAdj<Real> ag3(ag.bv*(Real)3, ag.bd*(Real)3);
    RevAdj<Real> ag3n(-ag.bv*(Real)3, -ag.bd*(Real)3);
    RevAdj<Real> ag6(ag.bv*(Real)6, ag.bd*(Real)6);
    Dual<Real> q0 = Q[0], q1 = Q[1], q2 = Q[2], q3 = Q[3], q4 = Q[4];
    Dual<Real> q01 = q0*q1, q0p1 = q0 + q1, qz = -q0p1;
    Dual<Real> q2sq = q2*q2, q3sq = q3*q3, q4sq = q4*q4, q23 = q2*q3;
    RevAdj<Real> aq01, aqz, aq0p1, aq2sq, aq3sq, aq4sq, aq23;
    adj_mul(q01,  qz,   aq01,  aqz,   ag3);
    adj_mul(q0p1, q2sq, aq0p1, aq2sq, ag3);
    adj_mul(q1,   q3sq, aQ[1], aq3sq, ag3n);
    adj_mul(q0,   q4sq, aQ[0], aq4sq, ag3n);
    adj_mul(q23,  q4,   aq23,  aQ[4], ag6);
    adj_mul(q2,   q3,   aQ[2], aQ[3], aq23);
    adj_mul(q4,   q4,   aQ[4], aQ[4], aq4sq);
    adj_mul(q3,   q3,   aQ[3], aQ[3], aq3sq);
    adj_mul(q2,   q2,   aQ[2], aQ[2], aq2sq);
    addA(aQ[0], aq0p1); addA(aQ[0], aqz, (Real)-1);
    addA(aQ[1], aq0p1); addA(aQ[1], aqz, (Real)-1);
    adj_mul(q0,   q1,   aQ[0], aQ[1], aq01);
}

template <typename Real, typename N>
__device__ __forceinline__ void q_mul_v(const N Q[5], const N v[3], N out[3]) {
    N qz = -(Q[0] + Q[1]);
    out[0] = Q[0]*v[0] + Q[2]*v[1] + Q[3]*v[2];
    out[1] = Q[2]*v[0] + Q[1]*v[1] + Q[4]*v[2];
    out[2] = Q[3]*v[0] + Q[4]*v[1] + qz  *v[2];
}

template <typename Real>
__device__ __forceinline__ void q_mul_v_bwd_primal(
    const Real dout[3], const Real Q[5], const Real v[3], Real dQ[5], Real dv[3])
{
    Real qz = -Q[0] - Q[1];
    dQ[0] += dout[0]*v[0] - dout[2]*v[2];
    dQ[1] += dout[1]*v[1] - dout[2]*v[2];
    dQ[2] += dout[0]*v[1] + dout[1]*v[0];
    dQ[3] += dout[0]*v[2] + dout[2]*v[0];
    dQ[4] += dout[1]*v[2] + dout[2]*v[1];
    dv[0] += dout[0]*Q[0] + dout[1]*Q[2] + dout[2]*Q[3];
    dv[1] += dout[0]*Q[2] + dout[1]*Q[1] + dout[2]*Q[4];
    dv[2] += dout[0]*Q[3] + dout[1]*Q[4] + dout[2]*qz;
}

template <typename Real>
__device__ __forceinline__ void q_mul_v_bwd_dual(
    const RevAdj<Real> aout[3], const Dual<Real> Q[5], const Dual<Real> v[3],
    RevAdj<Real> aQ[5], RevAdj<Real> av[3])
{
    Dual<Real> qz = -(Q[0] + Q[1]);
    RevAdj<Real> aqz;
    adj_mul(Q[0], v[0], aQ[0], av[0], aout[0]);
    adj_mul(Q[2], v[1], aQ[2], av[1], aout[0]);
    adj_mul(Q[3], v[2], aQ[3], av[2], aout[0]);
    adj_mul(Q[2], v[0], aQ[2], av[0], aout[1]);
    adj_mul(Q[1], v[1], aQ[1], av[1], aout[1]);
    adj_mul(Q[4], v[2], aQ[4], av[2], aout[1]);
    adj_mul(Q[3], v[0], aQ[3], av[0], aout[2]);
    adj_mul(Q[4], v[1], aQ[4], av[1], aout[2]);
    adj_mul(qz,   v[2], aqz,   av[2], aout[2]);
    addA(aQ[0], aqz, (Real)-1);
    addA(aQ[1], aqz, (Real)-1);
}

template <typename Real, typename N>
__device__ __forceinline__ void sym0_vv(const N va[3], const N vb[3], N out[5]) {
    N dot3 = (va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]) * (Real)(1.0 / 3.0);
    out[0] = va[0]*vb[0] - dot3;
    out[1] = va[1]*vb[1] - dot3;
    out[2] = (va[0]*vb[1] + va[1]*vb[0]) * (Real)0.5;
    out[3] = (va[0]*vb[2] + va[2]*vb[0]) * (Real)0.5;
    out[4] = (va[1]*vb[2] + va[2]*vb[1]) * (Real)0.5;
}

template <typename Real>
__device__ __forceinline__ void sym0_vv_bwd_primal(
    const Real dout[5], const Real va[3], const Real vb[3], Real dva[3], Real dvb[3])
{
    Real t = -(dout[0] + dout[1]) * (Real)(1.0 / 3.0);
    Real m00 = dout[0] + t, m11 = dout[1] + t, m22 = t;
    Real m01 = (Real)0.5 * dout[2], m02 = (Real)0.5 * dout[3], m12 = (Real)0.5 * dout[4];
    dva[0] += m00*vb[0] + m01*vb[1] + m02*vb[2];
    dva[1] += m01*vb[0] + m11*vb[1] + m12*vb[2];
    dva[2] += m02*vb[0] + m12*vb[1] + m22*vb[2];
    dvb[0] += m00*va[0] + m01*va[1] + m02*va[2];
    dvb[1] += m01*va[0] + m11*va[1] + m12*va[2];
    dvb[2] += m02*va[0] + m12*va[1] + m22*va[2];
}

template <typename Real>
__device__ __forceinline__ void sym0_vv_bwd_dual(
    const RevAdj<Real> aout[5], const Dual<Real> va[3], const Dual<Real> vb[3],
    RevAdj<Real> ava[3], RevAdj<Real> avb[3])
{
    Real inv3 = (Real)(1.0 / 3.0);
    RevAdj<Real> adot(-(aout[0].bv + aout[1].bv)*inv3, -(aout[0].bd + aout[1].bd)*inv3);
    RevAdj<Real> h2((Real)0.5*aout[2].bv, (Real)0.5*aout[2].bd);
    RevAdj<Real> h3((Real)0.5*aout[3].bv, (Real)0.5*aout[3].bd);
    RevAdj<Real> h4((Real)0.5*aout[4].bv, (Real)0.5*aout[4].bd);
    adj_mul(va[0], vb[0], ava[0], avb[0], aout[0]);
    adj_mul(va[1], vb[1], ava[1], avb[1], aout[1]);
    adj_mul(va[0], vb[0], ava[0], avb[0], adot);
    adj_mul(va[1], vb[1], ava[1], avb[1], adot);
    adj_mul(va[2], vb[2], ava[2], avb[2], adot);
    adj_mul(va[0], vb[1], ava[0], avb[1], h2); adj_mul(va[1], vb[0], ava[1], avb[0], h2);
    adj_mul(va[0], vb[2], ava[0], avb[2], h3); adj_mul(va[2], vb[0], ava[2], avb[0], h3);
    adj_mul(va[1], vb[2], ava[1], avb[2], h4); adj_mul(va[2], vb[1], ava[2], avb[1], h4);
}

// =============================================================================
// Edge Tangent Precompute Kernel (computes tux, tuy, tuz, dr_tan once per batch!)
// =============================================================================
template <typename Real>
__global__ void k_tcu_fill_edge_tangents(
    int E,
    const int* __restrict__ ei, const int* __restrict__ ej, const int* __restrict__ ef,
    const Real* __restrict__ dx_a, const Real* __restrict__ dy_a, const Real* __restrict__ dz_a,
    const Real* __restrict__ ux_a, const Real* __restrict__ uy_a, const Real* __restrict__ uz_a,
    const Real* __restrict__ invr_a,
    const Real* __restrict__ u_r, const Real* __restrict__ u_eps,
    Real* __restrict__ tux, Real* __restrict__ tuy, Real* __restrict__ tuz, Real* __restrict__ dr_tan)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    int i = ei[e], j = ej[e], f = ef[e];
    const Real* ue = u_eps + 9 * f;
    Real dx = dx_a[e], dy = dy_a[e], dz = dz_a[e];
    Real tdx = (u_r[3*j + 0] - u_r[3*i + 0]) + ue[0]*dx + ue[1]*dy + ue[2]*dz;
    Real tdy = (u_r[3*j + 1] - u_r[3*i + 1]) + ue[3]*dx + ue[4]*dy + ue[5]*dz;
    Real tdz = (u_r[3*j + 2] - u_r[3*i + 2]) + ue[6]*dx + ue[7]*dy + ue[8]*dz;
    Real ux = ux_a[e], uy = uy_a[e], uz = uz_a[e], invr = invr_a[e];
    Real dr = ux*tdx + uy*tdy + uz*tdz;
    dr_tan[e] = dr;
    tux[e] = invr * (tdx - ux * dr);
    tuy[e] = invr * (tdy - uy * dr);
    tuz[e] = invr * (tdz - uz * dr);
}

// =============================================================================
// ZBL Pair Helper & Compact-CSR ZBL Kernels (0 B stack, skips loops when Ez==0!)
// =============================================================================
template <typename Real>
__device__ __forceinline__ void zbl_pair_dev(Real r, Real zz, Real au, Real rs, Real& v, Real& dv_dr) {
    Real u = r / rs;
    if (u >= (Real)1) { v = (Real)0; dv_dr = (Real)0; return; }
    Real u2 = u * u, u5 = u2 * u2 * u, u6 = u5 * u;
    Real tau  = (Real)1 - (Real)28 * u6 + (Real)48 * u6 * u - (Real)21 * u6 * u2;
    Real dtau = ((Real)(-168) * u5 + (Real)336 * u6 - (Real)168 * u6 * u) / rs;
    Real x = r / au;
    Real ph = (Real)0, dph = (Real)0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        Real ex = (Real)c_tcu_zbl_c[k] * tcu_exp(-(Real)c_tcu_zbl_d[k] * x);
        ph  += ex;
        dph += (-(Real)c_tcu_zbl_d[k] / au) * ex;
    }
    Real c = (Real)(0.5 * TCU_ZBL_KE) * zz;
    Real ir = (Real)1 / r;
    v     = c * ir * ph * tau;
    dv_dr = c * (-ph * tau * ir * ir + (dph * tau + ph * dtau) * ir);
}

template <typename Real>
__global__ void k_tcu_zbl_eval(
    int N, int Ez, TcuEdgeCfg cfg,
    const int* __restrict__ row_z, const int* __restrict__ col_z, const int* __restrict__ spj_z,
    const Real* __restrict__ dx_z, const Real* __restrict__ dy_z, const Real* __restrict__ dz_z,
    const int* __restrict__ atom_sp,
    Real* __restrict__ Ezbl_out, Real* __restrict__ sw_out, Real* __restrict__ dsw_fac_out,
    Real* __restrict__ F_atom, Real* __restrict__ vir_atom)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (!cfg.zbl_on || Ez == 0) {
        Ezbl_out[i] = (Real)0; sw_out[i] = (Real)1; dsw_fac_out[i] = (Real)0;
        #pragma unroll
        for (int k = 0; k < 9; ++k) vir_atom[9 * i + k] = (Real)0;
        return;
    }
    int spi = atom_sp[i];
    int e0 = row_z[i], e1 = row_z[i + 1];
    if (e0 == e1) {
        Ezbl_out[i] = (Real)0; sw_out[i] = (Real)1; dsw_fac_out[i] = (Real)0;
        #pragma unroll
        for (int k = 0; k < 9; ++k) vir_atom[9 * i + k] = (Real)0;
        return;
    }
    Real Zi = (Real)cfg.sp_z[spi];
    Real Zi23 = (Real)pow((double)Zi, 0.23);
    Real ez = (Real)0, fx = (Real)0, fy = (Real)0, fz = (Real)0;
    Real vr[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = (Real)0;

    for (int e = e0; e < e1; ++e) {
        int j = col_z[e], spj = spj_z[e];
        Real rs = (Real)cfg.zbl_rs[spi * cfg.n_sp + spj];
        if (rs <= (Real)0) continue;
        Real dx = dx_z[e], dy = dy_z[e], dz = dz_z[e];
        Real r2 = dx*dx + dy*dy + dz*dz;
        if (r2 > (Real)1e-12 && r2 < rs * rs) {
            Real r = tcu_sqrt(r2), invr = (Real)1 / r;
            Real Zj = (Real)cfg.sp_z[spj];
            Real au = (Real)(0.46850 / ((double)Zi23 + pow((double)Zj, 0.23)));
            Real v, dv;
            zbl_pair_dev(r, Zi * Zj, au, rs, v, dv);
            ez += v;
            Real sc = dv * invr;
            Real gx = sc * dx, gy = sc * dy, gz = sc * dz;
            fx += gx; fy += gy; fz += gz;
            atomicAdd(&F_atom[3 * j + 0], -gx);
            atomicAdd(&F_atom[3 * j + 1], -gy);
            atomicAdd(&F_atom[3 * j + 2], -gz);
            vr[0] += gx*dx; vr[1] += gx*dy; vr[2] += gx*dz;
            vr[3] += gy*dx; vr[4] += gy*dy; vr[5] += gy*dz;
            vr[6] += gz*dx; vr[7] += gz*dy; vr[8] += gz*dz;
        }
    }
    Real zc = (Real)cfg.z_c;
    Real x = ez / zc;
    Real sw, dsw_fac;
    if (x <= (Real)0)      { sw = (Real)1; dsw_fac = (Real)0; }
    else if (x >= (Real)1) { sw = (Real)0; dsw_fac = (Real)0; }
    else {
        Real x2 = x * x, x3 = x2 * x;
        sw = (Real)1 - (Real)10 * x3 + (Real)15 * x3 * x - (Real)6 * x3 * x2;
        dsw_fac = ((Real)(-30) * x2 + (Real)60 * x3 - (Real)30 * x3 * x) / zc;
    }
    Ezbl_out[i] = ez;
    sw_out[i] = sw;
    dsw_fac_out[i] = dsw_fac;
    if (fx != (Real)0) atomicAdd(&F_atom[3 * i + 0], fx);
    if (fy != (Real)0) atomicAdd(&F_atom[3 * i + 1], fy);
    if (fz != (Real)0) atomicAdd(&F_atom[3 * i + 2], fz);
    #pragma unroll
    for (int k = 0; k < 9; ++k) vir_atom[9 * i + k] = vr[k];
}

// Primal ZBL switch derivative force: Eml_i * dsw_fac_i * dv_zbl * u_ij (launched only if Ez > 0)
template <typename Real>
__global__ void k_tcu_zbl_sw_bwd(
    int Ez, TcuEdgeCfg cfg,
    const int* __restrict__ ei_z, const int* __restrict__ ej_z, const int* __restrict__ spj_z,
    const Real* __restrict__ dx_z, const Real* __restrict__ dy_z, const Real* __restrict__ dz_z,
    const int* __restrict__ atom_sp,
    const Real* __restrict__ Eml_in, const Real* __restrict__ dsw_fac_in,
    Real* __restrict__ F_atom, Real* __restrict__ vir_atom)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= Ez) return;
    int i = ei_z[e];
    Real eml_dsw = Eml_in[i] * dsw_fac_in[i];
    if (eml_dsw == (Real)0) return;
    int j = ej_z[e], spi = atom_sp[i], spj = spj_z[e];
    Real rs = (Real)cfg.zbl_rs[spi * cfg.n_sp + spj];
    if (rs <= (Real)0) return;
    Real dx = dx_z[e], dy = dy_z[e], dz = dz_z[e];
    Real r2 = dx*dx + dy*dy + dz*dz;
    if (r2 <= (Real)1e-12 || r2 >= rs * rs) return;
    Real r = tcu_sqrt(r2), invr = (Real)1 / r;
    Real Zi = (Real)cfg.sp_z[spi], Zj = (Real)cfg.sp_z[spj];
    Real au = (Real)(0.46850 / (pow((double)Zi, 0.23) + pow((double)Zj, 0.23)));
    Real v, dv;
    zbl_pair_dev(r, Zi * Zj, au, rs, v, dv);
    Real sc = eml_dsw * dv * invr;
    Real gx = sc * dx, gy = sc * dy, gz = sc * dz;
    atomicAdd(&F_atom[3 * i + 0],  gx); atomicAdd(&F_atom[3 * i + 1],  gy); atomicAdd(&F_atom[3 * i + 2],  gz);
    atomicAdd(&F_atom[3 * j + 0], -gx); atomicAdd(&F_atom[3 * j + 1], -gy); atomicAdd(&F_atom[3 * j + 2], -gz);
    atomicAdd(&vir_atom[9 * i + 0], gx*dx); atomicAdd(&vir_atom[9 * i + 1], gx*dy); atomicAdd(&vir_atom[9 * i + 2], gx*dz);
    atomicAdd(&vir_atom[9 * i + 3], gy*dx); atomicAdd(&vir_atom[9 * i + 4], gy*dy); atomicAdd(&vir_atom[9 * i + 5], gy*dz);
    atomicAdd(&vir_atom[9 * i + 6], gz*dx); atomicAdd(&vir_atom[9 * i + 7], gz*dy); atomicAdd(&vir_atom[9 * i + 8], gz*dz);
}

// Dual ZBL switch adjoint -> stacked aE_ml[2, N] (aE_ml_v at 0, aE_ml_d at N)
template <typename Real>
__global__ void k_tcu_zbl_dual(
    int N, int Ez, TcuEdgeCfg cfg,
    const int* __restrict__ row_z, const int* __restrict__ col_z, const int* __restrict__ spj_z,
    const Real* __restrict__ dx_z, const Real* __restrict__ dy_z, const Real* __restrict__ dz_z,
    const int* __restrict__ atom_sp, const int* __restrict__ atom_frame,
    const Real* __restrict__ fwE, const Real* __restrict__ u_r, const Real* __restrict__ u_eps,
    const Real* __restrict__ sw_in, const Real* __restrict__ dsw_fac_in,
    Real* __restrict__ aE_ml_v, Real* __restrict__ aE_ml_d)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int f = atom_frame[i];
    if (!cfg.zbl_on || Ez == 0) {
        aE_ml_v[i] = fwE[f];
        aE_ml_d[i] = (Real)1;
        return;
    }
    Real sw = sw_in[i];
    Real dsw = (Real)0;
    Real dsw_fac = dsw_fac_in[i];
    if (dsw_fac != (Real)0) {
        int spi = atom_sp[i];
        Real Zi = (Real)cfg.sp_z[spi];
        Real Zi23 = (Real)pow((double)Zi, 0.23);
        const Real* ue = u_eps + 9 * f;
        Real uix = u_r[3*i + 0], uiy = u_r[3*i + 1], uiz = u_r[3*i + 2];
        Real dez = (Real)0;
        for (int e = row_z[i]; e < row_z[i + 1]; ++e) {
            int j = col_z[e], spj = spj_z[e];
            Real rs = (Real)cfg.zbl_rs[spi * cfg.n_sp + spj];
            if (rs <= (Real)0) continue;
            Real dx = dx_z[e], dy = dy_z[e], dz = dz_z[e];
            Real r2 = dx*dx + dy*dy + dz*dz;
            if (r2 > (Real)1e-12 && r2 < rs * rs) {
                Real r = tcu_sqrt(r2), invr = (Real)1 / r;
                Real Zj = (Real)cfg.sp_z[spj];
                Real au = (Real)(0.46850 / ((double)Zi23 + pow((double)Zj, 0.23)));
                Real v, dv;
                zbl_pair_dev(r, Zi * Zj, au, rs, v, dv);
                Real tdx = (u_r[3*j + 0] - uix) + ue[0]*dx + ue[1]*dy + ue[2]*dz;
                Real tdy = (u_r[3*j + 1] - uiy) + ue[3]*dx + ue[4]*dy + ue[5]*dz;
                Real tdz = (u_r[3*j + 2] - uiz) + ue[6]*dx + ue[7]*dy + ue[8]*dz;
                Real dr_tan = (dx*tdx + dy*tdy + dz*tdz) * invr;
                dez += dv * dr_tan;
            }
        }
        dsw = dsw_fac * dez;
    }
    aE_ml_v[i] = fwE[f] * sw + dsw;
    aE_ml_d[i] = sw;
}

// =============================================================================
// Pair Potential Kernels (pair_p primal, pair_p dual rev, and eval-only pcal)
// Completely decoupled from Stage-2 kernels -> 0 B stack for ALL pair_p <= 36!
// =============================================================================
template <typename Real>
__global__ void k_tcu_pair_p_primal(
    int N, int Ep, TcuEdgeCfg cfg,
    const int* __restrict__ row_p, const int* __restrict__ col_p, const int* __restrict__ spj_p,
    const Real* __restrict__ dx_p, const Real* __restrict__ dy_p, const Real* __restrict__ dz_p,
    const Real* __restrict__ ux_p, const Real* __restrict__ uy_p, const Real* __restrict__ uz_p,
    const Real* __restrict__ B_p, const Real* __restrict__ dB_p,
    const int* __restrict__ atom_sp, const Real* __restrict__ sw_in, const Real* __restrict__ P,
    Real* __restrict__ epair_out, Real* __restrict__ F_atom, Real* __restrict__ vir_atom)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;
    int i = warp_id;
    int sp = atom_sp[i];
    Real sw = sw_in[i];
    int e0 = row_p[i], e1 = row_p[i + 1];
    int pdeg = cfg.pair_p;
    const Real* cp_base = P + cfg.off.pair_p;

    Real ep = (Real)0, fx = (Real)0, fy = (Real)0, fz = (Real)0;
    Real vr[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = (Real)0;

    for (int e = e0 + lane; e < e1; e += 32) {
        int j = col_p[e], spj = spj_p[e];
        int symp = tcu_sym_pair(sp, spj);
        const Real* cp = cp_base + symp * pdeg;
        Real vp = (Real)0, dvp = (Real)0;
        for (int b = 0; b < pdeg; ++b) {
            Real c = cp[b];
            vp  += c * B_p[(size_t)b * Ep + e];
            dvp += c * dB_p[(size_t)b * Ep + e];
        }
        ep += (Real)0.5 * vp;
        Real sc = (Real)0.5 * sw * dvp;
        Real gx = sc * ux_p[e], gy = sc * uy_p[e], gz = sc * uz_p[e];
        fx += gx; fy += gy; fz += gz;
        atomicAdd(&F_atom[3 * j + 0], -gx);
        atomicAdd(&F_atom[3 * j + 1], -gy);
        atomicAdd(&F_atom[3 * j + 2], -gz);
        Real dx = dx_p[e], dy = dy_p[e], dz = dz_p[e];
        vr[0] += gx*dx; vr[1] += gx*dy; vr[2] += gx*dz;
        vr[3] += gy*dx; vr[4] += gy*dy; vr[5] += gy*dz;
        vr[6] += gz*dx; vr[7] += gz*dy; vr[8] += gz*dz;
    }

    ep = tcu_warp_sum(ep);
    fx = tcu_warp_sum(fx); fy = tcu_warp_sum(fy); fz = tcu_warp_sum(fz);
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = tcu_warp_sum(vr[k]);
    if (lane == 0) {
        epair_out[i] = ep;
        if (fx != (Real)0) atomicAdd(&F_atom[3 * i + 0], fx);
        if (fy != (Real)0) atomicAdd(&F_atom[3 * i + 1], fy);
        if (fz != (Real)0) atomicAdd(&F_atom[3 * i + 2], fz);
        #pragma unroll
        for (int k = 0; k < 9; ++k) vir_atom[9 * i + k] += vr[k];
    }
}

template <typename Real>
__global__ void k_tcu_pair_p_dual_rev(
    int Ep, TcuEdgeCfg cfg,
    const int* __restrict__ ei_p, const int* __restrict__ spj_p,
    const Real* __restrict__ B_p, const Real* __restrict__ dB_p, const Real* __restrict__ dr_tan_p,
    const int* __restrict__ atom_sp,
    const Real* __restrict__ aE_ml_v, const Real* __restrict__ aE_ml_d,
    Real* __restrict__ Gout)
{
    extern __shared__ unsigned char smem_raw[];
    Real* s_gp = reinterpret_cast<Real*>(smem_raw);
    const int pdeg = cfg.pair_p;
    const int tot_p = cfg.n_sym_pairs * pdeg;
    for (int t = threadIdx.x; t < tot_p; t += blockDim.x) s_gp[t] = (Real)0;
    __syncthreads();

    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < Ep) {
        int i = ei_p[e];
        int symp = tcu_sym_pair(atom_sp[i], spj_p[e]);
        Real bv = (Real)0.5 * aE_ml_v[i];
        Real bd = (Real)0.5 * aE_ml_d[i] * dr_tan_p[e];
        int base = symp * pdeg;
        for (int b = 0; b < pdeg; ++b) {
            Real gw = bv * B_p[(size_t)b * Ep + e] + bd * dB_p[(size_t)b * Ep + e];
            if (gw != (Real)0) atomicAdd(&s_gp[base + b], gw);
        }
    }
    __syncthreads();
    Real* g_dst = Gout + cfg.off.pair_p;
    for (int t = threadIdx.x; t < tot_p; t += blockDim.x) {
        Real v = s_gp[t];
        if (v != (Real)0) atomicAdd(&g_dst[t], v);
    }
}

// Eval-only post-training 36-term pair calibration (NEVER called during training; 0 B stack!)
template <typename Real>
__global__ void k_tcu_pcal_eval(
    int N, TcuEdgeCfg cfg,
    const int* __restrict__ row_p, const int* __restrict__ col_p, const int* __restrict__ spj_p,
    const Real* __restrict__ dx_p, const Real* __restrict__ dy_p, const Real* __restrict__ dz_p,
    const int* __restrict__ atom_sp, const Real* __restrict__ sw_in,
    Real* __restrict__ epair_io, Real* __restrict__ F_atom, Real* __restrict__ vir_atom)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int sp = atom_sp[i];
    Real sw = sw_in[i];
    Real rc_p = (Real)cfg.rc_pair, inv_rc_p = (Real)(1.0 / cfg.rc_pair), warp2 = (Real)cfg.warp2;
    Real cap_w = (Real)cfg.cap_w;
    int pdeg = c_tcu_pcal_deg;

    Real ep = (Real)0, fx = (Real)0, fy = (Real)0, fz = (Real)0;
    Real vr[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = (Real)0;

    for (int e = row_p[i]; e < row_p[i + 1]; ++e) {
        Real dx = dx_p[e], dy = dy_p[e], dz = dz_p[e];
        Real r2 = dx*dx + dy*dy + dz*dz;
        if (r2 <= (Real)1e-12) continue;
        Real r = tcu_sqrt(r2), invr = (Real)1 / r;
        int j = col_p[e], spj = spj_p[e];
        Real r_eff, dre;
        cap_r_primal(r, (Real)cfg.cap_R[sp * cfg.n_sp + spj], cap_w, r_eff, dre);
        if (r_eff >= rc_p) continue;
        Real t = r_eff * inv_rc_p;
        Real t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
        Real env  = (Real)1 - (Real)21 * t5 + (Real)35 * t6 - (Real)15 * t7;
        Real denv = (Real)(-105) * t4 + (Real)210 * t5 - (Real)105 * t6;
        Real iden = (Real)1 / ((Real)1 + warp2 * t);
        Real w    = ((Real)1 + warp2) * t * iden;
        Real dw   = ((Real)1 + warp2) * iden * iden;
        Real x    = (Real)2 * w - (Real)1, dx_t = (Real)2 * dw;
        Real scale_r = inv_rc_p * dre;
        int symp = tcu_sym_pair(sp, spj);

        Real T0 = (Real)1, dT0 = (Real)0, T1 = x, dT1 = (Real)1;
        Real vp = (Real)0, dvp = (Real)0;
        if (pdeg > 0) {
            Real c = (Real)c_tcu_pcal[symp][0];
            vp  += c * (env * T0);
            dvp += c * (scale_r * (denv * T0));
        }
        if (pdeg > 1) {
            Real c = (Real)c_tcu_pcal[symp][1];
            vp  += c * (env * T1);
            dvp += c * (scale_r * (denv * T1 + env * dT1 * dx_t));
        }
        for (int k = 2; k < pdeg; ++k) {
            Real Tk  = (Real)2 * x * T1 - T0;
            Real dTk = (Real)2 * T1 + (Real)2 * x * dT1 - dT0;
            Real c = (Real)c_tcu_pcal[symp][k];
            vp  += c * (env * Tk);
            dvp += c * (scale_r * (denv * Tk + env * dTk * dx_t));
            T0 = T1; T1 = Tk; dT0 = dT1; dT1 = dTk;
        }
        ep += (Real)0.5 * vp;
        Real sc = (Real)0.5 * sw * dvp * invr;
        Real gx = sc * dx, gy = sc * dy, gz = sc * dz;
        fx += gx; fy += gy; fz += gz;
        atomicAdd(&F_atom[3 * j + 0], -gx);
        atomicAdd(&F_atom[3 * j + 1], -gy);
        atomicAdd(&F_atom[3 * j + 2], -gz);
        vr[0] += gx*dx; vr[1] += gx*dy; vr[2] += gx*dz;
        vr[3] += gy*dx; vr[4] += gy*dy; vr[5] += gy*dz;
        vr[6] += gz*dx; vr[7] += gz*dy; vr[8] += gz*dz;
    }
    epair_io[i] += ep;
    if (fx != (Real)0) atomicAdd(&F_atom[3 * i + 0], fx);
    if (fy != (Real)0) atomicAdd(&F_atom[3 * i + 1], fy);
    if (fz != (Real)0) atomicAdd(&F_atom[3 * i + 2], fz);
    #pragma unroll
    for (int k = 0; k < 9; ++k) vir_atom[9 * i + k] += vr[k];
}

// =============================================================================
// TWO-SCALE SCALAR LONG BRANCH (--rc-long) — 1 warp/atom, register tiles, 0 B STACK!
//   G_long[i, r, c] = sum_{j in N_long(i)} phi^long_{sym(z_i,z_j), r}(r_ij) * e_{z_j}[c]
//   phi^long_{p,r}(r) = sum_b Wrad_long[p][r][b] * env(t) T_b(x(t)),  t = r_eff / rc_long (warp2)
//   e_{z}[c] = ez[z][c] if use_ez else delta(c, z).  Glong layout: [2, N, r_long*cg_eff], q = r*cg + c
// G_long is appended (raw -> standardized) to the tail of BOTH in1 (Stage-1) and in2 (Stage-2).
// =============================================================================
template <typename Real, bool DUAL>
__global__ void k_tcu_long_fwd(
    int N, int El, TcuEdgeCfg cfg,
    const int* __restrict__ row_l, const int* __restrict__ spj_l,
    const Real* __restrict__ B_l, const Real* __restrict__ dB_l, const Real* __restrict__ drt_l,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    Real* __restrict__ Glong)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;
    const int i  = warp_id;
    const int sp = atom_sp[i];
    const int cg = cfg.cg_eff;
    const int use_ez = cfg.use_ez;
    const Real* Wl = P + cfg.off.Wrad_long;
    const Real* ez_all = P + cfg.off.ez;

    Real av[TCU_R_LONG][TCU_MAX_CG], ad[TCU_R_LONG][TCU_MAX_CG];
    #pragma unroll
    for (int r = 0; r < TCU_R_LONG; ++r)
        #pragma unroll
        for (int c = 0; c < TCU_MAX_CG; ++c) { av[r][c] = (Real)0; ad[r][c] = (Real)0; }

    const int e_end = row_l[i + 1];
    for (int e = row_l[i] + lane; e < e_end; e += 32) {
        const int spj = spj_l[e];
        const Real* wr = Wl + tcu_sym_pair(sp, spj) * (TCU_R_LONG * TCU_NB);
        Real ec[TCU_MAX_CG];
        #pragma unroll
        for (int c = 0; c < TCU_MAX_CG; ++c)
            ec[c] = (c < cg) ? (use_ez ? ez_all[spj * cg + c] : ((c == spj) ? (Real)1 : (Real)0)) : (Real)0;
        Real Bb[TCU_NB], dBb[TCU_NB];
        #pragma unroll
        for (int b = 0; b < TCU_NB; ++b) {
            Bb[b] = B_l[(size_t)b * El + e];
            dBb[b] = DUAL ? dB_l[(size_t)b * El + e] : (Real)0;
        }
        const Real drt = DUAL ? drt_l[e] : (Real)0;
        #pragma unroll
        for (int r = 0; r < TCU_R_LONG; ++r) {
            Real pv = (Real)0, pd = (Real)0;
            #pragma unroll
            for (int b = 0; b < TCU_NB; ++b) {
                const Real w = wr[r * TCU_NB + b];
                pv += w * Bb[b];
                if constexpr (DUAL) pd += w * dBb[b];
            }
            if constexpr (DUAL) pd *= drt;
            #pragma unroll
            for (int c = 0; c < TCU_MAX_CG; ++c) {
                av[r][c] += pv * ec[c];
                if constexpr (DUAL) ad[r][c] += pd * ec[c];
            }
        }
    }

    const int nq = TCU_R_LONG * cg;
    #pragma unroll
    for (int r = 0; r < TCU_R_LONG; ++r)
        #pragma unroll
        for (int c = 0; c < TCU_MAX_CG; ++c) {
            if (c < cg) {
                Real v = tcu_warp_sum(av[r][c]);
                Real d = DUAL ? tcu_warp_sum(ad[r][c]) : (Real)0;
                if (lane == 0) {
                    Glong[(size_t)i * nq + r * cg + c] = v;
                    if constexpr (DUAL) Glong[(size_t)N * nq + (size_t)i * nq + r * cg + c] = d;
                }
            }
        }
}

// Raw G_long -> standardized tail columns of in1 (stage=1) or s2_x/in2 (stage=2) + optional raw dumps (1 thread/(i,q))
template <typename Real, bool DUAL>
__global__ void k_tcu_long_emit(
    int N, int stage, TcuModelConfig cfg,
    const Real* __restrict__ Glong, Real* __restrict__ x_out, Real* __restrict__ raw_out)
{
    const int nq = cfg.n_long;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * nq) return;
    const int i = idx / nq, q = idx - i * nq;
    const Real gv = Glong[idx];
    const Real gd = DUAL ? Glong[(size_t)N * nq + idx] : (Real)0;
    if (stage == 1) {
        const int col = cfg.s1_in - nq + q;
        const Real istd = (Real)cfg.istd1[col];
        const size_t o = (size_t)i * cfg.s1_in + col;
        if (raw_out) raw_out[(size_t)i * TCU_S1_IN_MAX + col] = gv;
        x_out[o] = (gv - (Real)cfg.mu1[col]) * istd;
        if constexpr (DUAL) x_out[(size_t)N * cfg.s1_in + o] = gd * istd;
    } else {
        const int col = cfg.s2_in - nq + q;
        const int h1_off = cfg.h1_skip ? cfg.h1 : 0;
        const Real istd = (Real)cfg.istd2[col];
        const size_t o = (size_t)i * cfg.s2_mlp_in + h1_off + col;
        if (raw_out) raw_out[(size_t)i * TCU_S2_IN_MAX + col] = gv;
        x_out[o] = (gv - (Real)cfg.mu2[col]) * istd;
        if constexpr (DUAL) x_out[(size_t)N * cfg.s2_mlp_in + o] = gd * istd;
    }
}

// dG_long_tot = dG_long|in1 (din1 * istd1) + dG_long|in2 ((ds2_x + sc * u2lin) * istd2)
// Primal: din1 & ds2_x already carry sw (via E1/H1/B & E2 heads); u2lin term carries sw*scale (as k_tcu_s2_inv_bwd).
// Dual:   stacked [2,N,*] adjoints; u2lin term uses aE2_v / aE2_d (as k_tcu_s2_inv_bwd<DUAL>).
template <typename Real, bool DUAL>
__global__ void k_tcu_long_collect_adj(
    int N, TcuModelConfig cfg,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ din1, const Real* __restrict__ ds2_x,
    const Real* __restrict__ sw_or_aE2_v, const Real* __restrict__ aE2_d,
    Real* __restrict__ dGlong)
{
    const int nq = cfg.n_long;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * nq) return;
    const int i = idx / nq, q = idx - i * nq;
    const int c1 = cfg.s1_in - nq + q;
    const int c2 = cfg.s2_in - nq + q;
    const int h1_off = cfg.h1_skip ? cfg.h1 : 0;
    const Real u = cfg.l2_skip ? P[cfg.off.u2lin + atom_sp[i] * cfg.s2_in + c2] : (Real)0;
    const Real sc_v = (!DUAL) ? (sw_or_aE2_v[i] * (Real)cfg.scale) : sw_or_aE2_v[i];
    const size_t o1 = (size_t)i * cfg.s1_in + c1;
    const size_t o2 = (size_t)i * cfg.s2_mlp_in + h1_off + c2;
    const Real is1 = (Real)cfg.istd1[c1], is2 = (Real)cfg.istd2[c2];
    dGlong[idx] = din1[o1] * is1 + (ds2_x[o2] + sc_v * u) * is2;
    if constexpr (DUAL) {
        const Real sc_d = aE2_d[i];
        dGlong[(size_t)N * nq + idx] = din1[(size_t)N * cfg.s1_in + o1] * is1
                                     + (ds2_x[(size_t)N * cfg.s2_mlp_in + o2] + sc_d * u) * is2;
    }
}

// Primal long-branch backward -> exact radial forces F_i += g, F_j -= g, virial g (x) d (1 warp/atom, 0 B STACK!)
template <typename Real>
__global__ void k_tcu_long_bwd_primal(
    int N, int El, TcuEdgeCfg cfg,
    const int* __restrict__ row_l, const int* __restrict__ col_l, const int* __restrict__ spj_l,
    const Real* __restrict__ dx_l, const Real* __restrict__ dy_l, const Real* __restrict__ dz_l,
    const Real* __restrict__ ux_l, const Real* __restrict__ uy_l, const Real* __restrict__ uz_l,
    const Real* __restrict__ dB_l,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ dGlong,
    Real* __restrict__ F_atom, Real* __restrict__ vir_atom)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;
    const int i  = warp_id;
    const int sp = atom_sp[i];
    const int cg = cfg.cg_eff;
    const int use_ez = cfg.use_ez;
    const int nq = TCU_R_LONG * cg;
    const Real* Wl = P + cfg.off.Wrad_long;
    const Real* ez_all = P + cfg.off.ez;

    Real g[TCU_R_LONG][TCU_MAX_CG];
    #pragma unroll
    for (int r = 0; r < TCU_R_LONG; ++r)
        #pragma unroll
        for (int c = 0; c < TCU_MAX_CG; ++c)
            g[r][c] = (c < cg) ? dGlong[(size_t)i * nq + r * cg + c] : (Real)0;

    Real fx = (Real)0, fy = (Real)0, fz = (Real)0;
    Real vr[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = (Real)0;

    const int e_end = row_l[i + 1];
    for (int e = row_l[i] + lane; e < e_end; e += 32) {
        const int j = col_l[e], spj = spj_l[e];
        const Real* wr = Wl + tcu_sym_pair(sp, spj) * (TCU_R_LONG * TCU_NB);
        Real ec[TCU_MAX_CG];
        #pragma unroll
        for (int c = 0; c < TCU_MAX_CG; ++c)
            ec[c] = (c < cg) ? (use_ez ? ez_all[spj * cg + c] : ((c == spj) ? (Real)1 : (Real)0)) : (Real)0;
        Real dBb[TCU_NB];
        #pragma unroll
        for (int b = 0; b < TCU_NB; ++b) dBb[b] = dB_l[(size_t)b * El + e];
        Real c_rad = (Real)0;
        #pragma unroll
        for (int r = 0; r < TCU_R_LONG; ++r) {
            Real a_r = (Real)0;
            #pragma unroll
            for (int c = 0; c < TCU_MAX_CG; ++c) a_r += g[r][c] * ec[c];
            Real dph = (Real)0;
            #pragma unroll
            for (int b = 0; b < TCU_NB; ++b) dph += wr[r * TCU_NB + b] * dBb[b];
            c_rad += a_r * dph;
        }
        const Real gx = c_rad * ux_l[e], gy = c_rad * uy_l[e], gz = c_rad * uz_l[e];
        fx += gx; fy += gy; fz += gz;
        atomicAdd(&F_atom[3 * j + 0], -gx);
        atomicAdd(&F_atom[3 * j + 1], -gy);
        atomicAdd(&F_atom[3 * j + 2], -gz);
        const Real dx = dx_l[e], dy = dy_l[e], dz = dz_l[e];
        vr[0] += gx*dx; vr[1] += gx*dy; vr[2] += gx*dz;
        vr[3] += gy*dx; vr[4] += gy*dy; vr[5] += gy*dz;
        vr[6] += gz*dx; vr[7] += gz*dy; vr[8] += gz*dz;
    }

    fx = tcu_warp_sum(fx); fy = tcu_warp_sum(fy); fz = tcu_warp_sum(fz);
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = tcu_warp_sum(vr[k]);
    if (lane == 0) {
        if (fx != (Real)0) atomicAdd(&F_atom[3 * i + 0], fx);
        if (fy != (Real)0) atomicAdd(&F_atom[3 * i + 1], fy);
        if (fz != (Real)0) atomicAdd(&F_atom[3 * i + 2], fz);
        #pragma unroll
        for (int k = 0; k < 9; ++k) vir_atom[9 * i + k] += vr[k];
    }
}

// Dual long-branch reverse -> CTA-SMEM g_Wrad_long + g_ez (1 warp/atom, 0 B STACK!)
//   forward:  Gv += phi_v e,  Gd += (dphi * dr_tan) e
//   reverse:  a_phi.bv = sum_c aGv e_c, a_phi.bd = sum_c aGd e_c
//             gW[b] += a_phi.bv B_b + a_phi.bd dr_tan dB_b ;  g_ez[c] += sum_r aGv[r,c] phi_v + aGd[r,c] phi_d
template <typename Real>
__global__ void k_tcu_long_dual_rev(
    int N, int El, TcuEdgeCfg cfg,
    const int* __restrict__ row_l, const int* __restrict__ spj_l,
    const Real* __restrict__ B_l, const Real* __restrict__ dB_l, const Real* __restrict__ drt_l,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ aGlong,
    Real* __restrict__ Gout)
{
    extern __shared__ unsigned char smem_raw[];
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_wl    = cfg.n_sym_pairs * TCU_R_LONG * TCU_NB;
    const int n_ez    = cfg.use_ez ? (cfg.n_sp * cfg.cg_eff) : 0;
    Real* s_gW  = reinterpret_cast<Real*>(smem_raw);
    Real* s_gez = s_gW + n_wl;
    for (int t = threadIdx.x; t < n_wl + n_ez; t += blockDim.x) s_gW[t] = (Real)0;
    __syncthreads();

    const int i = blockIdx.x * n_warps + (threadIdx.x >> 5);
    if (i < N) {
        const int sp = atom_sp[i];
        const int cg = cfg.cg_eff;
        const int use_ez = cfg.use_ez;
        const int nq = TCU_R_LONG * cg;
        const Real* Wl = P + cfg.off.Wrad_long;
        const Real* ez_all = P + cfg.off.ez;

        Real gv[TCU_R_LONG][TCU_MAX_CG], gd[TCU_R_LONG][TCU_MAX_CG];
        #pragma unroll
        for (int r = 0; r < TCU_R_LONG; ++r)
            #pragma unroll
            for (int c = 0; c < TCU_MAX_CG; ++c) {
                const size_t o = (size_t)i * nq + r * cg + c;
                gv[r][c] = (c < cg) ? aGlong[o] : (Real)0;
                gd[r][c] = (c < cg) ? aGlong[(size_t)N * nq + o] : (Real)0;
            }

        const int e_end = row_l[i + 1];
        for (int e = row_l[i] + lane; e < e_end; e += 32) {
            const int spj  = spj_l[e];
            const int symp = tcu_sym_pair(sp, spj);
            const Real* wr = Wl + symp * (TCU_R_LONG * TCU_NB);
            const Real drt = drt_l[e];
            Real ec[TCU_MAX_CG];
            #pragma unroll
            for (int c = 0; c < TCU_MAX_CG; ++c)
                ec[c] = (c < cg) ? (use_ez ? ez_all[spj * cg + c] : ((c == spj) ? (Real)1 : (Real)0)) : (Real)0;
            Real Bb[TCU_NB], dBb[TCU_NB];
            #pragma unroll
            for (int b = 0; b < TCU_NB; ++b) {
                Bb[b]  = B_l[(size_t)b * El + e];
                dBb[b] = dB_l[(size_t)b * El + e];
            }
            Real gc[TCU_MAX_CG];
            #pragma unroll
            for (int c = 0; c < TCU_MAX_CG; ++c) gc[c] = (Real)0;

            #pragma unroll
            for (int r = 0; r < TCU_R_LONG; ++r) {
                Real bv = (Real)0, bd = (Real)0;
                #pragma unroll
                for (int c = 0; c < TCU_MAX_CG; ++c) { bv += gv[r][c] * ec[c]; bd += gd[r][c] * ec[c]; }
                const Real bdd = bd * drt;
                Real* dst = s_gW + (symp * TCU_R_LONG + r) * TCU_NB;
                if (bv != (Real)0 || bdd != (Real)0) {
                    #pragma unroll
                    for (int b = 0; b < TCU_NB; ++b) {
                        const Real gw = bv * Bb[b] + bdd * dBb[b];
                        if (gw != (Real)0) atomicAdd(&dst[b], gw);
                    }
                }
                if (use_ez) {
                    Real pv = (Real)0, pd = (Real)0;
                    #pragma unroll
                    for (int b = 0; b < TCU_NB; ++b) {
                        const Real w = wr[r * TCU_NB + b];
                        pv += w * Bb[b];
                        pd += w * dBb[b];
                    }
                    pd *= drt;
                    #pragma unroll
                    for (int c = 0; c < TCU_MAX_CG; ++c) gc[c] += gv[r][c] * pv + gd[r][c] * pd;
                }
            }
            if (use_ez) {
                Real* gez = s_gez + spj * cg;
                #pragma unroll
                for (int c = 0; c < TCU_MAX_CG; ++c)
                    if (c < cg && gc[c] != (Real)0) atomicAdd(&gez[c], gc[c]);
            }
        }
    }

    __syncthreads();
    Real* g_wl = Gout + cfg.off.Wrad_long;
    for (int t = threadIdx.x; t < n_wl; t += blockDim.x) {
        const Real v = s_gW[t];
        if (v != (Real)0) atomicAdd(&g_wl[t], v);
    }
    if (n_ez > 0) {
        Real* g_ez = Gout + cfg.off.ez;
        for (int t = threadIdx.x; t < n_ez; t += blockDim.x) {
            const Real v = s_gez[t];
            if (v != (Real)0) atomicAdd(&g_ez[t], v);
        }
    }
}

// =============================================================================
// STAGE-1 WARP-PER-ATOM EDGE KERNELS (0 B STACK!)
// =============================================================================

// Primal (DUAL=false) and Dual (DUAL=true) Stage-1 Edge Forward -> cuBLAS-ready G1_0..G1_3
template <typename Real, int LMAX, bool DUAL>
__global__ void k_tcu_s1_edge_fwd(
    int N, int E1, TcuEdgeCfg cfg,
    const int* __restrict__ row1, const int* __restrict__ spj1,
    const Real* __restrict__ ux1, const Real* __restrict__ uy1, const Real* __restrict__ uz1,
    const Real* __restrict__ B1, const Real* __restrict__ dB1,
    const Real* __restrict__ tux1, const Real* __restrict__ tuy1, const Real* __restrict__ tuz1,
    const Real* __restrict__ dr_tan1,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    Real* __restrict__ G1_0, Real* __restrict__ G1_1, Real* __restrict__ G1_2, Real* __restrict__ G1_3)
{
    constexpr int M1     = (LMAX == 3) ? TCU_M1_MAX : TCU_M1_L2;
    constexpr int M1_STR = (LMAX == 3) ? 46 : 33; // odd/padded to avoid SMEM bank conflicts
    constexpr int R1_TOT = (LMAX == 3) ? 13 : 11;
    constexpr int N_ACC  = (M1 * TCU_MAX_CG + 31) / 32; // 4 for L=2, 6 for L=3

    extern __shared__ unsigned char smem_raw[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int n_warps     = blockDim.x >> 5;
    const int i           = blockIdx.x * n_warps + warp_in_cta;
    if (i >= N) return;

    // Warp-local SMEM partition: s_Av[16][M1_STR], (opt s_Ad[16][M1_STR]), s_ez[16][4], s_spj[16]
    const size_t a_elems = (size_t)16 * M1_STR;
    const size_t warp_reals = (DUAL ? 2 * a_elems : a_elems) + 64;
    Real* w_base = reinterpret_cast<Real*>(smem_raw) + (size_t)warp_in_cta * warp_reals;
    Real* s_Av   = w_base;
    Real* s_Ad   = DUAL ? (w_base + a_elems) : nullptr;
    Real* s_ez   = w_base + (DUAL ? 2 * a_elems : a_elems);
    int*  s_spj  = reinterpret_cast<int*>(reinterpret_cast<Real*>(smem_raw) + (size_t)n_warps * warp_reals) + warp_in_cta * 16;

    const int sp = atom_sp[i];
    const int cg = cfg.cg_eff;
    const int mask_l2 = cfg.mask_l2_of(sp);
    const int n_tot = M1 * cg;

    Real acc_v[N_ACC];
    Real acc_d[N_ACC];
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) { acc_v[k] = (Real)0; acc_d[k] = (Real)0; }

    const int e_start = row1[i], e_end = row1[i + 1];
    const Real* Wrad1 = P + cfg.off.Wrad1;
    const Real* ez_all = P + cfg.off.ez;

    for (int e_base = e_start; e_base < e_end; e_base += 16) {
        int cnt = e_end - e_base;
        if (cnt > 16) cnt = 16;

        // Lanes 0..cnt-1 evaluate A[0..M1-1] directly into s_Av/s_Ad (0 local stack arrays!)
        if (lane < cnt) {
            int e = e_base + lane;
            int spj = spj1[e];
            int p1 = (cfg.sp1 == 1) ? tcu_sym_pair(sp, spj) : (sp * cfg.n_sp + spj);
            const Real* wr = Wrad1 + (p1 * R1_TOT) * TCU_NB;
            Real* av = s_Av + lane * M1_STR;
            Real* ad = DUAL ? (s_Ad + lane * M1_STR) : nullptr;

            Real uxv = ux1[e], uyv = uy1[e], uzv = uz1[e];
            Real uxd = DUAL ? tux1[e] : (Real)0;
            Real uyd = DUAL ? tuy1[e] : (Real)0;
            Real uzd = DUAL ? tuz1[e] : (Real)0;
            Real drt = DUAL ? dr_tan1[e] : (Real)0;

            auto eval_phi = [&](int r_idx, Real& pv, Real& pd) {
                const Real* wr_r = wr + r_idx * TCU_NB;
                pv = (Real)0; pd = (Real)0;
                #pragma unroll
                for (int b = 0; b < TCU_NB; ++b) {
                    Real w = wr_r[b];
                    pv += w * B1[(size_t)b * E1 + e];
                    if constexpr (DUAL) pd += w * dB1[(size_t)b * E1 + e];
                }
                if constexpr (DUAL) pd *= drt;
            };

            // l = 0 (4 channels)
            #pragma unroll
            for (int r = 0; r < TCU_R1_0; ++r) {
                Real pv, pd; eval_phi(r, pv, pd);
                av[r] = pv;
                if constexpr (DUAL) ad[r] = pd;
            }
            // l = 1 (4 channels)
            #pragma unroll
            for (int r = 0; r < TCU_R1_1; ++r) {
                Real pv, pd; eval_phi(4 + r, pv, pd);
                int b = 4 + 3 * r;
                av[b + 0] = pv * uxv; av[b + 1] = pv * uyv; av[b + 2] = pv * uzv;
                if constexpr (DUAL) {
                    ad[b + 0] = pv * uxd + pd * uxv;
                    ad[b + 1] = pv * uyd + pd * uyv;
                    ad[b + 2] = pv * uzd + pd * uzv;
                }
            }
            if (mask_l2) {
                const Real one3 = (Real)(1.0 / 3.0);
                Real qxx_v = uxv*uxv - one3, qyy_v = uyv*uyv - one3;
                Real qxy_v = uxv*uyv, qxz_v = uxv*uzv, qyz_v = uyv*uzv;
                Real qxx_d = DUAL ? ((Real)2 * uxv * uxd) : (Real)0;
                Real qyy_d = DUAL ? ((Real)2 * uyv * uyd) : (Real)0;
                Real qxy_d = DUAL ? (uxv * uyd + uxd * uyv) : (Real)0;
                Real qxz_d = DUAL ? (uxv * uzd + uxd * uzv) : (Real)0;
                Real qyz_d = DUAL ? (uyv * uzd + uyd * uzv) : (Real)0;
                #pragma unroll
                for (int r = 0; r < TCU_R1_2; ++r) {
                    Real pv, pd; eval_phi(8 + r, pv, pd);
                    int b = 16 + 5 * r;
                    av[b + 0] = pv * qxx_v; av[b + 1] = pv * qyy_v;
                    av[b + 2] = pv * qxy_v; av[b + 3] = pv * qxz_v; av[b + 4] = pv * qyz_v;
                    if constexpr (DUAL) {
                        ad[b + 0] = pv * qxx_d + pd * qxx_v;
                        ad[b + 1] = pv * qyy_d + pd * qyy_v;
                        ad[b + 2] = pv * qxy_d + pd * qxy_v;
                        ad[b + 3] = pv * qxz_d + pd * qxz_v;
                        ad[b + 4] = pv * qyz_d + pd * qyz_v;
                    }
                }
                if constexpr (LMAX == 3) {
                    if constexpr (!DUAL) {
                        Real y3[7];
                        eval_sh3<Real, Real>(uxv, uyv, uzv, y3);
                        #pragma unroll
                        for (int r = 0; r < TCU_R1_3; ++r) {
                            Real pv, pd; eval_phi(11 + r, pv, pd);
                            int b = 31 + 7 * r;
                            #pragma unroll
                            for (int m = 0; m < 7; ++m) av[b + m] = pv * y3[m];
                        }
                    } else {
                        Dual<Real> y3[7];
                        eval_sh3<Real, Dual<Real>>(Dual<Real>(uxv, uxd), Dual<Real>(uyv, uyd), Dual<Real>(uzv, uzd), y3);
                        #pragma unroll
                        for (int r = 0; r < TCU_R1_3; ++r) {
                            Real pv, pd; eval_phi(11 + r, pv, pd);
                            int b = 31 + 7 * r;
                            #pragma unroll
                            for (int m = 0; m < 7; ++m) {
                                av[b + m] = pv * y3[m].v;
                                ad[b + m] = pv * y3[m].d + pd * y3[m].v;
                            }
                        }
                    }
                }
            }
            if (cfg.use_ez) {
                for (int c = 0; c < cg; ++c) s_ez[lane * 4 + c] = ez_all[spj * cg + c];
            } else {
                s_spj[lane] = spj;
            }
        }
        __syncwarp();

        // All 32 lanes cooperatively accumulate G1[m][c] in registers!
        #pragma unroll
        for (int k = 0; k < N_ACC; ++k) {
            int idx = lane + 32 * k;
            if (idx < n_tot) {
                int m = idx / cg;
                int c = idx - m * cg;
                if (mask_l2 || m < 16) {
                    if (cfg.use_ez) {
                        for (int t = 0; t < cnt; ++t) {
                            Real ez_c = s_ez[t * 4 + c];
                            acc_v[k] += s_Av[t * M1_STR + m] * ez_c;
                            if constexpr (DUAL) acc_d[k] += s_Ad[t * M1_STR + m] * ez_c;
                        }
                    } else {
                        for (int t = 0; t < cnt; ++t) {
                            if (s_spj[t] == c) {
                                acc_v[k] += s_Av[t * M1_STR + m];
                                if constexpr (DUAL) acc_d[k] += s_Ad[t * M1_STR + m];
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
    }

    // Store directly to cuBLAS-ready G1_0[2,N,4*cg], G1_1[2,3N,4*cg], G1_2[2,5N,3*cg], G1_3[2,7N,2*cg]
    const size_t st0 = (size_t)N * (4 * cg);
    const size_t st1 = (size_t)(3 * N) * (4 * cg);
    const size_t st2 = (size_t)(5 * N) * (3 * cg);
    const size_t st3 = (size_t)(7 * N) * (2 * cg);

    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) {
        int idx = lane + 32 * k;
        if (idx < n_tot) {
            int m = idx / cg;
            int c = idx - m * cg;
            if (m < 4) {
                size_t o = (size_t)i * (4 * cg) + m * cg + c;
                G1_0[o] = acc_v[k];
                if constexpr (DUAL) G1_0[st0 + o] = acc_d[k];
            } else if (m < 16) {
                int rm = m - 4;
                int r = rm / 3, d = rm - r * 3;
                size_t o = (size_t)(i * 3 + d) * (4 * cg) + r * cg + c;
                G1_1[o] = acc_v[k];
                if constexpr (DUAL) G1_1[st1 + o] = acc_d[k];
            } else if (m < 31) {
                int rm = m - 16;
                int r = rm / 5, d = rm - r * 5;
                size_t o = (size_t)(i * 5 + d) * (3 * cg) + r * cg + c;
                G1_2[o] = mask_l2 ? acc_v[k] : (Real)0;
                if constexpr (DUAL) G1_2[st2 + o] = mask_l2 ? acc_d[k] : (Real)0;
            } else if constexpr (LMAX == 3) {
                int rm = m - 31;
                int r = rm / 7, d = rm - r * 7;
                size_t o = (size_t)(i * 7 + d) * (2 * cg) + r * cg + c;
                G1_3[o] = mask_l2 ? acc_v[k] : (Real)0;
                if constexpr (DUAL) G1_3[st3 + o] = mask_l2 ? acc_d[k] : (Real)0;
            }
        }
    }
}

// Primal Stage-1 Edge Backward -> Forces & Virial (1 warp/atom, 0 B STACK!)
template <typename Real, int LMAX>
__global__ void k_tcu_s1_edge_bwd_primal(
    int N, int E1, TcuEdgeCfg cfg,
    const int* __restrict__ row1, const int* __restrict__ col1, const int* __restrict__ spj1,
    const Real* __restrict__ dx1, const Real* __restrict__ dy1, const Real* __restrict__ dz1,
    const Real* __restrict__ ux1, const Real* __restrict__ uy1, const Real* __restrict__ uz1,
    const Real* __restrict__ invr1, const Real* __restrict__ B1, const Real* __restrict__ dB1,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ dG1_0, const Real* __restrict__ dG1_1,
    const Real* __restrict__ dG1_2, const Real* __restrict__ dG1_3,
    Real* __restrict__ F_atom, Real* __restrict__ vir_atom)
{
    constexpr int M1     = (LMAX == 3) ? TCU_M1_MAX : TCU_M1_L2;
    constexpr int R1_TOT = (LMAX == 3) ? 13 : 11;

    extern __shared__ unsigned char smem_raw[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int n_warps     = blockDim.x >> 5;
    const int i           = blockIdx.x * n_warps + warp_in_cta;
    if (i >= N) return;

    Real* s_dG1 = reinterpret_cast<Real*>(smem_raw) + (size_t)warp_in_cta * (M1 * TCU_MAX_CG);
    const int sp = atom_sp[i];
    const int cg = cfg.cg_eff;
    const int mask_l2 = cfg.mask_l2_of(sp);
    const int n_tot = M1 * cg;

    // Cooperatively load dG1[m][c] into warp SMEM
    for (int idx = lane; idx < n_tot; idx += 32) {
        int m = idx / cg, c = idx - m * cg;
        Real val = (Real)0;
        if (m < 4) {
            val = dG1_0[(size_t)i * (4 * cg) + m * cg + c];
        } else if (m < 16) {
            int rm = m - 4; int r = rm / 3, d = rm - r * 3;
            val = dG1_1[(size_t)(i * 3 + d) * (4 * cg) + r * cg + c];
        } else if (mask_l2 && m < 31) {
            int rm = m - 16; int r = rm / 5, d = rm - r * 5;
            val = dG1_2[(size_t)(i * 5 + d) * (3 * cg) + r * cg + c];
        } else if constexpr (LMAX == 3) {
            if (mask_l2 && m >= 31) {
                int rm = m - 31; int r = rm / 7, d = rm - r * 7;
                val = dG1_3[(size_t)(i * 7 + d) * (2 * cg) + r * cg + c];
            }
        }
        s_dG1[m * TCU_MAX_CG + c] = val;
    }
    __syncwarp();

    const Real* Wrad1 = P + cfg.off.Wrad1;
    const Real* ez_all = P + cfg.off.ez;
    Real fx = (Real)0, fy = (Real)0, fz = (Real)0;
    Real vr[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = (Real)0;

    for (int e = row1[i] + lane; e < row1[i + 1]; e += 32) {
        int j = col1[e], spj = spj1[e];
        int p1 = (cfg.sp1 == 1) ? tcu_sym_pair(sp, spj) : (sp * cfg.n_sp + spj);
        const Real* wr = Wrad1 + (p1 * R1_TOT) * TCU_NB;

        Real ez0 = (Real)0, ez1 = (Real)0, ez2 = (Real)0, ez3 = (Real)0;
        if (cfg.use_ez) {
            const Real* ezp = ez_all + spj * cg;
            if (cg > 0) ez0 = ezp[0];
            if (cg > 1) ez1 = ezp[1];
            if (cg > 2) ez2 = ezp[2];
            if (cg > 3) ez3 = ezp[3];
        }
        auto get_dA = [&](int m) -> Real {
            const Real* rowm = s_dG1 + m * TCU_MAX_CG;
            if (!cfg.use_ez) return rowm[spj];
            Real acc = rowm[0] * ez0;
            if (cg > 1) acc += rowm[1] * ez1;
            if (cg > 2) acc += rowm[2] * ez2;
            if (cg > 3) acc += rowm[3] * ez3;
            return acc;
        };
        auto eval_phi_dphi = [&](int r_idx, Real& ph, Real& dph) {
            const Real* wr_r = wr + r_idx * TCU_NB;
            ph = (Real)0; dph = (Real)0;
            #pragma unroll
            for (int b = 0; b < TCU_NB; ++b) {
                Real w = wr_r[b];
                ph  += w * B1[(size_t)b * E1 + e];
                dph += w * dB1[(size_t)b * E1 + e];
            }
        };

        Real ux = ux1[e], uy = uy1[e], uz = uz1[e], invr = invr1[e];
        Real c_rad = (Real)0, gux = (Real)0, guy = (Real)0, guz = (Real)0;

        #pragma unroll
        for (int r = 0; r < TCU_R1_0; ++r) {
            Real ph, dph; eval_phi_dphi(r, ph, dph);
            c_rad += get_dA(r) * dph;
        }
        #pragma unroll
        for (int r = 0; r < TCU_R1_1; ++r) {
            Real ph, dph; eval_phi_dphi(4 + r, ph, dph);
            int b = 4 + 3 * r;
            Real ax = get_dA(b + 0), ay = get_dA(b + 1), az = get_dA(b + 2);
            c_rad += (ax*ux + ay*uy + az*uz) * dph;
            gux += ax * ph; guy += ay * ph; guz += az * ph;
        }
        if (mask_l2) {
            const Real one3 = (Real)(1.0 / 3.0);
            Real qxx = ux*ux - one3, qyy = uy*uy - one3, qxy = ux*uy, qxz = ux*uz, qyz = uy*uz;
            #pragma unroll
            for (int r = 0; r < TCU_R1_2; ++r) {
                Real ph, dph; eval_phi_dphi(8 + r, ph, dph);
                int b = 16 + 5 * r;
                Real d0 = get_dA(b+0), d1 = get_dA(b+1), d2 = get_dA(b+2), d3 = get_dA(b+3), d4 = get_dA(b+4);
                c_rad += (d0*qxx + d1*qyy + d2*qxy + d3*qxz + d4*qyz) * dph;
                gux += ph * ((Real)2*d0*ux + d2*uy + d3*uz);
                guy += ph * ((Real)2*d1*uy + d2*ux + d4*uz);
                guz += ph * (d3*ux + d4*uy);
            }
            if constexpr (LMAX == 3) {
                Dn3<Real> ux_d(ux, (Real)1, (Real)0, (Real)0);
                Dn3<Real> uy_d(uy, (Real)0, (Real)1, (Real)0);
                Dn3<Real> uz_d(uz, (Real)0, (Real)0, (Real)1);
                Dn3<Real> y3[7];
                eval_sh3<Real, Dn3<Real>>(ux_d, uy_d, uz_d, y3);
                #pragma unroll
                for (int r = 0; r < TCU_R1_3; ++r) {
                    Real ph, dph; eval_phi_dphi(11 + r, ph, dph);
                    int b = 31 + 7 * r;
                    #pragma unroll
                    for (int m = 0; m < 7; ++m) {
                        Real am = get_dA(b + m);
                        c_rad += am * y3[m].v * dph;
                        Real ap = am * ph;
                        gux += ap * y3[m].d[0];
                        guy += ap * y3[m].d[1];
                        guz += ap * y3[m].d[2];
                    }
                }
            }
        }
        Real gdot = gux*ux + guy*uy + guz*uz;
        Real gx = c_rad * ux + invr * (gux - gdot * ux);
        Real gy = c_rad * uy + invr * (guy - gdot * uy);
        Real gz = c_rad * uz + invr * (guz - gdot * uz);
        fx += gx; fy += gy; fz += gz;
        atomicAdd(&F_atom[3 * j + 0], -gx);
        atomicAdd(&F_atom[3 * j + 1], -gy);
        atomicAdd(&F_atom[3 * j + 2], -gz);
        Real dx = dx1[e], dy = dy1[e], dz = dz1[e];
        vr[0] += gx*dx; vr[1] += gx*dy; vr[2] += gx*dz;
        vr[3] += gy*dx; vr[4] += gy*dy; vr[5] += gy*dz;
        vr[6] += gz*dx; vr[7] += gz*dy; vr[8] += gz*dz;
    }

    fx = tcu_warp_sum(fx); fy = tcu_warp_sum(fy); fz = tcu_warp_sum(fz);
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = tcu_warp_sum(vr[k]);
    if (lane == 0) {
        if (fx != (Real)0) atomicAdd(&F_atom[3 * i + 0], fx);
        if (fy != (Real)0) atomicAdd(&F_atom[3 * i + 1], fy);
        if (fz != (Real)0) atomicAdd(&F_atom[3 * i + 2], fz);
        #pragma unroll
        for (int k = 0; k < 9; ++k) vir_atom[9 * i + k] += vr[k];
    }
}

// Dual Stage-1 Edge Reverse -> CTA-SMEM g_Wrad1 + g_ez (1 warp/atom, 0 B STACK!)
template <typename Real, int LMAX>
__global__ void k_tcu_s1_dual_edge_rev(
    int N, int E1, TcuEdgeCfg cfg,
    const int* __restrict__ row1, const int* __restrict__ spj1,
    const Real* __restrict__ ux1, const Real* __restrict__ uy1, const Real* __restrict__ uz1,
    const Real* __restrict__ B1, const Real* __restrict__ dB1,
    const Real* __restrict__ tux1, const Real* __restrict__ tuy1, const Real* __restrict__ tuz1,
    const Real* __restrict__ dr_tan1,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ aG1_0, const Real* __restrict__ aG1_1,
    const Real* __restrict__ aG1_2, const Real* __restrict__ aG1_3,
    Real* __restrict__ Gout)
{
    constexpr int M1     = (LMAX == 3) ? TCU_M1_MAX : TCU_M1_L2;
    constexpr int R1_TOT = (LMAX == 3) ? 13 : 11;

    extern __shared__ unsigned char smem_raw[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int n_warps     = blockDim.x >> 5;
    const int n_w1        = cfg.n_p1_pairs * R1_TOT * TCU_NB;
    const int n_ez        = cfg.use_ez ? (cfg.n_sp * cfg.cg_eff) : 0;

    Real* sm_r    = reinterpret_cast<Real*>(smem_raw);
    Real* s_aG1v  = sm_r + (size_t)warp_in_cta * (2 * M1 * TCU_MAX_CG);
    Real* s_aG1d  = s_aG1v + M1 * TCU_MAX_CG;
    Real* s_gW1   = sm_r + (size_t)n_warps * (2 * M1 * TCU_MAX_CG);
    Real* s_gez   = s_gW1 + n_w1;

    for (int t = threadIdx.x; t < n_w1 + n_ez; t += blockDim.x) s_gW1[t] = (Real)0;
    __syncthreads();

    const int i = blockIdx.x * n_warps + warp_in_cta;
    if (i < N) {
        const int sp = atom_sp[i];
        const int cg = cfg.cg_eff;
        const int mask_l2 = cfg.mask_l2_of(sp);
        const int n_tot = M1 * cg;
        const size_t st0 = (size_t)N * (4 * cg);
        const size_t st1 = (size_t)(3 * N) * (4 * cg);
        const size_t st2 = (size_t)(5 * N) * (3 * cg);
        const size_t st3 = (size_t)(7 * N) * (2 * cg);

        for (int idx = lane; idx < n_tot; idx += 32) {
            int m = idx / cg, c = idx - m * cg;
            Real vv = (Real)0, vd = (Real)0;
            if (m < 4) {
                size_t o = (size_t)i * (4 * cg) + m * cg + c;
                vv = aG1_0[o]; vd = aG1_0[st0 + o];
            } else if (m < 16) {
                int rm = m - 4; int r = rm / 3, d = rm - r * 3;
                size_t o = (size_t)(i * 3 + d) * (4 * cg) + r * cg + c;
                vv = aG1_1[o]; vd = aG1_1[st1 + o];
            } else if (mask_l2 && m < 31) {
                int rm = m - 16; int r = rm / 5, d = rm - r * 5;
                size_t o = (size_t)(i * 5 + d) * (3 * cg) + r * cg + c;
                vv = aG1_2[o]; vd = aG1_2[st2 + o];
            } else if constexpr (LMAX == 3) {
                if (mask_l2 && m >= 31) {
                    int rm = m - 31; int r = rm / 7, d = rm - r * 7;
                    size_t o = (size_t)(i * 7 + d) * (2 * cg) + r * cg + c;
                    vv = aG1_3[o]; vd = aG1_3[st3 + o];
                }
            }
            s_aG1v[m * TCU_MAX_CG + c] = vv;
            s_aG1d[m * TCU_MAX_CG + c] = vd;
        }
        __syncwarp();

        const Real* Wrad1 = P + cfg.off.Wrad1;
        const Real* ez_all = P + cfg.off.ez;

        for (int e = row1[i] + lane; e < row1[i + 1]; e += 32) {
            int spj = spj1[e];
            int p1 = (cfg.sp1 == 1) ? tcu_sym_pair(sp, spj) : (sp * cfg.n_sp + spj);
            const Real* wr = Wrad1 + (p1 * R1_TOT) * TCU_NB;
            Real drt = dr_tan1[e];
            Dual<Real> ux(ux1[e], tux1[e]), uy(uy1[e], tuy1[e]), uz(uz1[e], tuz1[e]);

            Real ez0 = (Real)0, ez1 = (Real)0, ez2 = (Real)0, ez3 = (Real)0;
            Real gc0 = (Real)0, gc1 = (Real)0, gc2 = (Real)0, gc3 = (Real)0;
            if (cfg.use_ez) {
                const Real* ezp = ez_all + spj * cg;
                if (cg > 0) ez0 = ezp[0];
                if (cg > 1) ez1 = ezp[1];
                if (cg > 2) ez2 = ezp[2];
                if (cg > 3) ez3 = ezp[3];
            }

            auto eval_phi_dual = [&](int r_idx) -> Dual<Real> {
                const Real* wr_r = wr + r_idx * TCU_NB;
                Real pv = (Real)0, pd = (Real)0;
                #pragma unroll
                for (int b = 0; b < TCU_NB; ++b) {
                    Real w = wr_r[b];
                    pv += w * B1[(size_t)b * E1 + e];
                    pd += w * dB1[(size_t)b * E1 + e];
                }
                return Dual<Real>(pv, pd * drt);
            };

            auto accum_comp = [&](int m, const Dual<Real>& phi_r, const Dual<Real>& ang_d, RevAdj<Real>& aphi_r) {
                const Real* gv = s_aG1v + m * TCU_MAX_CG;
                const Real* gd = s_aG1d + m * TCU_MAX_CG;
                Real aAv, aAd;
                if (cfg.use_ez) {
                    Dual<Real> Am = phi_r * ang_d;
                    aAv = gv[0] * ez0; aAd = gd[0] * ez0;
                    gc0 += gv[0] * Am.v + gd[0] * Am.d;
                    if (cg > 1) { aAv += gv[1] * ez1; aAd += gd[1] * ez1; gc1 += gv[1] * Am.v + gd[1] * Am.d; }
                    if (cg > 2) { aAv += gv[2] * ez2; aAd += gd[2] * ez2; gc2 += gv[2] * Am.v + gd[2] * Am.d; }
                    if (cg > 3) { aAv += gv[3] * ez3; aAd += gd[3] * ez3; gc3 += gv[3] * Am.v + gd[3] * Am.d; }
                } else {
                    aAv = gv[spj]; aAd = gd[spj];
                }
                aphi_r.bv += aAv * ang_d.v + aAd * ang_d.d;
                aphi_r.bd += aAd * ang_d.v;
            };

            auto flush_wr = [&](int r_idx, const RevAdj<Real>& aphi_r) {
                Real* dst = s_gW1 + (p1 * R1_TOT + r_idx) * TCU_NB;
                Real bv = aphi_r.bv, bd = aphi_r.bd * drt;
                #pragma unroll
                for (int b = 0; b < TCU_NB; ++b) {
                    Real gw = bv * B1[(size_t)b * E1 + e] + bd * dB1[(size_t)b * E1 + e];
                    if (gw != (Real)0) atomicAdd(&dst[b], gw);
                }
            };

            // l = 0
            #pragma unroll
            for (int r = 0; r < TCU_R1_0; ++r) {
                Dual<Real> phi_r = cfg.use_ez ? eval_phi_dual(r) : Dual<Real>();
                RevAdj<Real> aphi_r;
                accum_comp(r, phi_r, Dual<Real>((Real)1, (Real)0), aphi_r);
                flush_wr(r, aphi_r);
            }
            // l = 1
            #pragma unroll
            for (int r = 0; r < TCU_R1_1; ++r) {
                Dual<Real> phi_r = cfg.use_ez ? eval_phi_dual(4 + r) : Dual<Real>();
                RevAdj<Real> aphi_r;
                int b = 4 + 3 * r;
                accum_comp(b + 0, phi_r, ux, aphi_r);
                accum_comp(b + 1, phi_r, uy, aphi_r);
                accum_comp(b + 2, phi_r, uz, aphi_r);
                flush_wr(4 + r, aphi_r);
            }
            if (mask_l2) {
                Dual<Real> one3((Real)(1.0 / 3.0), (Real)0);
                Dual<Real> qxx = ux*ux - one3, qyy = uy*uy - one3, qxy = ux*uy, qxz = ux*uz, qyz = uy*uz;
                #pragma unroll
                for (int r = 0; r < TCU_R1_2; ++r) {
                    Dual<Real> phi_r = cfg.use_ez ? eval_phi_dual(8 + r) : Dual<Real>();
                    RevAdj<Real> aphi_r;
                    int b = 16 + 5 * r;
                    accum_comp(b + 0, phi_r, qxx, aphi_r);
                    accum_comp(b + 1, phi_r, qyy, aphi_r);
                    accum_comp(b + 2, phi_r, qxy, aphi_r);
                    accum_comp(b + 3, phi_r, qxz, aphi_r);
                    accum_comp(b + 4, phi_r, qyz, aphi_r);
                    flush_wr(8 + r, aphi_r);
                }
                if constexpr (LMAX == 3) {
                    Dual<Real> y3[7];
                    eval_sh3<Real, Dual<Real>>(ux, uy, uz, y3);
                    #pragma unroll
                    for (int r = 0; r < TCU_R1_3; ++r) {
                        Dual<Real> phi_r = cfg.use_ez ? eval_phi_dual(11 + r) : Dual<Real>();
                        RevAdj<Real> aphi_r;
                        int b = 31 + 7 * r;
                        #pragma unroll
                        for (int m = 0; m < 7; ++m) accum_comp(b + m, phi_r, y3[m], aphi_r);
                        flush_wr(11 + r, aphi_r);
                    }
                }
            }
            if (cfg.use_ez) {
                Real* gez = s_gez + spj * cg;
                if (cg > 0 && gc0 != (Real)0) atomicAdd(&gez[0], gc0);
                if (cg > 1 && gc1 != (Real)0) atomicAdd(&gez[1], gc1);
                if (cg > 2 && gc2 != (Real)0) atomicAdd(&gez[2], gc2);
                if (cg > 3 && gc3 != (Real)0) atomicAdd(&gez[3], gc3);
            }
        }
    }

    __syncthreads();
    Real* g_wr = Gout + cfg.off.Wrad1;
    for (int t = threadIdx.x; t < n_w1; t += blockDim.x) {
        Real v = s_gW1[t];
        if (v != (Real)0) atomicAdd(&g_wr[t], v);
    }
    if (cfg.use_ez) {
        Real* g_ez = Gout + cfg.off.ez;
        for (int t = threadIdx.x; t < n_ez; t += blockDim.x) {
            Real v = s_gez[t];
            if (v != (Real)0) atomicAdd(&g_ez[t], v);
        }
    }
}

// =============================================================================
// STAGE-1 ATOM INVARIANT, SILU, AND PACKET KERNELS (0 B STACK!)
// =============================================================================
template <typename Real, int LMAX, bool DUAL>
__global__ void k_tcu_s1_inv_fwd(
    int N, TcuModelConfig cfg,
    const Real* __restrict__ G1_0, const Real* __restrict__ V1,
    const Real* __restrict__ Q1, const Real* __restrict__ O1,
    Real* __restrict__ in1_n_out, Real* __restrict__ in1_raw_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int cg = cfg.cg_eff;
    const int s1_in = cfg.s1_in;
    const size_t stG0 = (size_t)N * (4 * cg);
    const size_t stV  = (size_t)(3 * N) * TCU_KV1;
    const size_t stQ  = (size_t)(5 * N) * TCU_KQ1;
    const size_t stO  = (size_t)(7 * N) * TCU_KO1;
    const size_t stIn = (size_t)N * s1_in;

    int p = 0;
    auto emit_r = [&](Real raw) {
        if (in1_raw_out) in1_raw_out[(size_t)i * TCU_S1_IN_MAX + p] = raw;
        in1_n_out[(size_t)i * s1_in + p] = (raw - (Real)cfg.mu1[p]) * (Real)cfg.istd1[p];
        ++p;
    };
    auto emit_d = [&](const Dual<Real>& raw) {
        Real istd = (Real)cfg.istd1[p];
        in1_n_out[(size_t)i * s1_in + p]        = (raw.v - (Real)cfg.mu1[p]) * istd;
        in1_n_out[stIn + (size_t)i * s1_in + p] = raw.d * istd;
        ++p;
    };

    auto load_v_r = [&](int a, Real out[3]) {
        out[0] = V1[(size_t)(i * 3 + 0) * TCU_KV1 + a];
        out[1] = V1[(size_t)(i * 3 + 1) * TCU_KV1 + a];
        out[2] = V1[(size_t)(i * 3 + 2) * TCU_KV1 + a];
    };
    auto load_v_d = [&](int a, Dual<Real> out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)(i * 3 + d) * TCU_KV1 + a;
            out[d] = Dual<Real>(V1[o], V1[stV + o]);
        }
    };
    auto load_q_r = [&](int a, Real out[5]) {
        #pragma unroll
        for (int c = 0; c < 5; ++c) out[c] = Q1[(size_t)(i * 5 + c) * TCU_KQ1 + a];
    };
    auto load_q_d = [&](int a, Dual<Real> out[5]) {
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            size_t o = (size_t)(i * 5 + c) * TCU_KQ1 + a;
            out[c] = Dual<Real>(Q1[o], Q1[stQ + o]);
        }
    };

    // 1. l=0 scalars (4 * cg)
    for (int k = 0; k < 4 * cg; ++k) {
        size_t o = (size_t)i * (4 * cg) + k;
        if constexpr (!DUAL) emit_r(G1_0[o]);
        else                 emit_d(Dual<Real>(G1_0[o], G1_0[stG0 + o]));
    }
    // 2. v[a] . v[b] (21)
    #pragma unroll 1
    for (int a = 0; a < TCU_KV1; ++a) {
        #pragma unroll 1
        for (int b = a; b < TCU_KV1; ++b) {
            if constexpr (!DUAL) {
                Real va[3], vb[3]; load_v_r(a, va); load_v_r(b, vb);
                emit_r(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
            } else {
                Dual<Real> va[3], vb[3]; load_v_d(a, va); load_v_d(b, vb);
                emit_d(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
            }
        }
    }
    // 3. q_frob(q[a], q[b]) (10)
    #pragma unroll 1
    for (int a = 0; a < TCU_KQ1; ++a) {
        #pragma unroll 1
        for (int b = a; b < TCU_KQ1; ++b) {
            if constexpr (!DUAL) {
                Real qa[5], qb[5]; load_q_r(a, qa); load_q_r(b, qb);
                emit_r(q_frob_primal(qa, qb));
            } else {
                Dual<Real> qa[5], qb[5]; load_q_d(a, qa); load_q_d(b, qb);
                emit_d(q_frob_dual(qa, qb));
            }
        }
    }
    // 4. vQv(v[k], q[k], v[k]) (4)
    #pragma unroll
    for (int k = 0; k < TCU_KQ1; ++k) {
        if constexpr (!DUAL) {
            Real vk[3], qk[5]; load_v_r(k, vk); load_q_r(k, qk);
            emit_r(vQv_primal(vk, qk, vk));
        } else {
            Dual<Real> vk[3], qk[5]; load_v_d(k, vk); load_q_d(k, qk);
            emit_d(vQv_dual(vk, qk, vk));
        }
    }
    // 5. Cross vQv (4): (0,0,4), (1,1,5), (2,2,4), (3,3,5)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int vc = (k & 1) ? 5 : 4;
        if constexpr (!DUAL) {
            Real va[3], qb[5], vcc[3]; load_v_r(k, va); load_q_r(k, qb); load_v_r(vc, vcc);
            emit_r(vQv_primal(va, qb, vcc));
        } else {
            Dual<Real> va[3], qb[5], vcc[3]; load_v_d(k, va); load_q_d(k, qb); load_v_d(vc, vcc);
            emit_d(vQv_dual(va, qb, vcc));
        }
    }
    // 6. trQ3(q[k]) (4)
    #pragma unroll
    for (int k = 0; k < TCU_KQ1; ++k) {
        if constexpr (!DUAL) {
            Real qk[5]; load_q_r(k, qk); emit_r(trQ3_primal(qk));
        } else {
            Dual<Real> qk[5]; load_q_d(k, qk); emit_d(trQ3_dual(qk));
        }
    }
    // 7. L=3 invariants (10 + 6 + 6 = 22)
    if constexpr (LMAX == 3) {
        #pragma unroll
        for (int a = 0; a < TCU_KO1; ++a) {
            for (int b = a; b < TCU_KO1; ++b) {
                if constexpr (!DUAL) {
                    Real acc = (Real)0;
                    #pragma unroll
                    for (int m = 0; m < 7; ++m)
                        acc += O1[(size_t)(i * 7 + m) * TCU_KO1 + a] * O1[(size_t)(i * 7 + m) * TCU_KO1 + b];
                    emit_r(acc);
                } else {
                    Dual<Real> acc;
                    #pragma unroll
                    for (int m = 0; m < 7; ++m) {
                        size_t oa = (size_t)(i * 7 + m) * TCU_KO1 + a;
                        size_t ob = (size_t)(i * 7 + m) * TCU_KO1 + b;
                        acc = acc + Dual<Real>(O1[oa], O1[stO + oa]) * Dual<Real>(O1[ob], O1[stO + ob]);
                    }
                    emit_d(acc);
                }
            }
        }
        const int g123_v[6] = {0, 1, 2, 3, 4, 5};
        const int g123_q[6] = {0, 1, 2, 3, 0, 2};
        const int g123_o[6] = {0, 1, 2, 3, 1, 3};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int iv = g123_v[k], iq = g123_q[k], io = g123_o[k];
            if constexpr (!DUAL) {
                Real qk[5], p2[5]; load_q_r(iq, qk); cart_q_to_sh2<Real, Real>(qk, p2);
                Real acc = (Real)0;
                for (int g = 0; g < c_tcu_ng123; ++g) {
                    int idx = c_tcu_g123_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    acc += (Real)c_tcu_g123_val[g] * V1[(size_t)(i * 3 + m1) * TCU_KV1 + iv]
                         * tcu_sel5(p2, m2) * O1[(size_t)(i * 7 + m3) * TCU_KO1 + io];
                }
                emit_r(acc);
            } else {
                Dual<Real> qk[5], p2[5]; load_q_d(iq, qk); cart_q_to_sh2<Real, Dual<Real>>(qk, p2);
                Dual<Real> acc;
                for (int g = 0; g < c_tcu_ng123; ++g) {
                    int idx = c_tcu_g123_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    size_t ov = (size_t)(i * 3 + m1) * TCU_KV1 + iv;
                    size_t oo = (size_t)(i * 7 + m3) * TCU_KO1 + io;
                    Dual<Real> vv(V1[ov], V1[stV + ov]), vo(O1[oo], O1[stO + oo]);
                    acc = acc + (vv * tcu_sel5(p2, m2) * vo) * (Real)c_tcu_g123_val[g];
                }
                emit_d(acc);
            }
        }
        const int g233_q[6]  = {0, 1, 2, 3, 0, 1};
        const int g233_o1[6] = {0, 1, 2, 3, 0, 2};
        const int g233_o2[6] = {0, 1, 2, 3, 1, 3};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int iq = g233_q[k], io1 = g233_o1[k], io2 = g233_o2[k];
            if constexpr (!DUAL) {
                Real qk[5], p2[5]; load_q_r(iq, qk); cart_q_to_sh2<Real, Real>(qk, p2);
                Real acc = (Real)0;
                for (int g = 0; g < c_tcu_ng233; ++g) {
                    int idx = c_tcu_g233_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    acc += (Real)c_tcu_g233_val[g] * tcu_sel5(p2, m1)
                         * O1[(size_t)(i * 7 + m2) * TCU_KO1 + io1] * O1[(size_t)(i * 7 + m3) * TCU_KO1 + io2];
                }
                emit_r(acc);
            } else {
                Dual<Real> qk[5], p2[5]; load_q_d(iq, qk); cart_q_to_sh2<Real, Dual<Real>>(qk, p2);
                Dual<Real> acc;
                for (int g = 0; g < c_tcu_ng233; ++g) {
                    int idx = c_tcu_g233_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    size_t oo1 = (size_t)(i * 7 + m2) * TCU_KO1 + io1;
                    size_t oo2 = (size_t)(i * 7 + m3) * TCU_KO1 + io2;
                    Dual<Real> vo1(O1[oo1], O1[stO + oo1]), vo2(O1[oo2], O1[stO + oo2]);
                    acc = acc + (tcu_sel5(p2, m1) * vo1 * vo2) * (Real)c_tcu_g233_val[g];
                }
                emit_d(acc);
            }
        }
    }
}

// Stage-1 Invariants Backward -> writes dG1_0, adds into dV1, dQ1, writes dO1 (0 B STACK!)
template <typename Real, int LMAX, bool DUAL>
__global__ void k_tcu_s1_inv_bwd(
    int N, TcuModelConfig cfg,
    const Real* __restrict__ V1, const Real* __restrict__ Q1, const Real* __restrict__ O1,
    const Real* __restrict__ din1_n,
    Real* __restrict__ dG1_0, Real* __restrict__ dV1, Real* __restrict__ dQ1, Real* __restrict__ dO1)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int cg = cfg.cg_eff;
    const int s1_in = cfg.s1_in;
    const size_t stG0 = (size_t)N * (4 * cg);
    const size_t stV  = (size_t)(3 * N) * TCU_KV1;
    const size_t stQ  = (size_t)(5 * N) * TCU_KQ1;
    const size_t stO  = (size_t)(7 * N) * TCU_KO1;
    const size_t stIn = (size_t)N * s1_in;

    if constexpr (LMAX == 3) {
        #pragma unroll
        for (int m = 0; m < 7; ++m)
            #pragma unroll
            for (int a = 0; a < TCU_KO1; ++a) {
                size_t o = (size_t)(i * 7 + m) * TCU_KO1 + a;
                dO1[o] = (Real)0;
                if constexpr (DUAL) dO1[stO + o] = (Real)0;
            }
    }

    int p = 0;
    auto next_r = [&]() -> Real {
        Real g = din1_n[(size_t)i * s1_in + p] * (Real)cfg.istd1[p];
        ++p;
        return g;
    };
    auto next_a = [&]() -> RevAdj<Real> {
        Real istd = (Real)cfg.istd1[p];
        size_t o = (size_t)i * s1_in + p;
        ++p;
        return RevAdj<Real>(din1_n[o] * istd, din1_n[stIn + o] * istd);
    };

    auto load_v_r = [&](int a, Real out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) out[d] = V1[(size_t)(i * 3 + d) * TCU_KV1 + a];
    };
    auto load_v_d = [&](int a, Dual<Real> out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)(i * 3 + d) * TCU_KV1 + a;
            out[d] = Dual<Real>(V1[o], V1[stV + o]);
        }
    };
    auto add_dv_r = [&](int a, const Real dv[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) dV1[(size_t)(i * 3 + d) * TCU_KV1 + a] += dv[d];
    };
    auto add_dv_a = [&](int a, const RevAdj<Real> av[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)(i * 3 + d) * TCU_KV1 + a;
            dV1[o] += av[d].bv; dV1[stV + o] += av[d].bd;
        }
    };
    auto load_q_r = [&](int a, Real out[5]) {
        #pragma unroll
        for (int c = 0; c < 5; ++c) out[c] = Q1[(size_t)(i * 5 + c) * TCU_KQ1 + a];
    };
    auto load_q_d = [&](int a, Dual<Real> out[5]) {
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            size_t o = (size_t)(i * 5 + c) * TCU_KQ1 + a;
            out[c] = Dual<Real>(Q1[o], Q1[stQ + o]);
        }
    };
    auto add_dq_r = [&](int a, const Real dq[5]) {
        #pragma unroll
        for (int c = 0; c < 5; ++c) dQ1[(size_t)(i * 5 + c) * TCU_KQ1 + a] += dq[c];
    };
    auto add_dq_a = [&](int a, const RevAdj<Real> aq[5]) {
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            size_t o = (size_t)(i * 5 + c) * TCU_KQ1 + a;
            dQ1[o] += aq[c].bv; dQ1[stQ + o] += aq[c].bd;
        }
    };

    // 1. l=0 scalars -> dG1_0
    for (int k = 0; k < 4 * cg; ++k) {
        size_t o = (size_t)i * (4 * cg) + k;
        if constexpr (!DUAL) dG1_0[o] = next_r();
        else { RevAdj<Real> ag = next_a(); dG1_0[o] = ag.bv; dG1_0[stG0 + o] = ag.bd; }
    }
    // 2. v[a] . v[b]
    #pragma unroll 1
    for (int a = 0; a < TCU_KV1; ++a) {
        #pragma unroll 1
        for (int b = a; b < TCU_KV1; ++b) {
            if constexpr (!DUAL) {
                Real g = next_r();
                Real va[3], vb[3]; load_v_r(a, va); load_v_r(b, vb);
                Real dva[3] = {g*vb[0], g*vb[1], g*vb[2]};
                Real dvb[3] = {g*va[0], g*va[1], g*va[2]};
                add_dv_r(a, dva); add_dv_r(b, dvb);
            } else {
                RevAdj<Real> ag = next_a();
                Dual<Real> va[3], vb[3]; load_v_d(a, va); load_v_d(b, vb);
                RevAdj<Real> ava[3], avb[3];
                #pragma unroll
                for (int d = 0; d < 3; ++d) adj_mul(va[d], vb[d], ava[d], avb[d], ag);
                add_dv_a(a, ava); add_dv_a(b, avb);
            }
        }
    }
    // 3. q_frob(q[a], q[b])
    #pragma unroll 1
    for (int a = 0; a < TCU_KQ1; ++a) {
        #pragma unroll 1
        for (int b = a; b < TCU_KQ1; ++b) {
            if constexpr (!DUAL) {
                Real g = next_r();
                Real qa[5], qb[5], dqa[5] = {}, dqb[5] = {};
                load_q_r(a, qa); load_q_r(b, qb);
                q_frob_bwd_primal(g, qa, qb, dqa, dqb);
                add_dq_r(a, dqa); add_dq_r(b, dqb);
            } else {
                RevAdj<Real> ag = next_a();
                Dual<Real> qa[5], qb[5]; RevAdj<Real> aqa[5], aqb[5];
                load_q_d(a, qa); load_q_d(b, qb);
                q_frob_bwd_dual(ag, qa, qb, aqa, aqb);
                add_dq_a(a, aqa); add_dq_a(b, aqb);
            }
        }
    }
    // 4. vQv(v[k], q[k], v[k])
    #pragma unroll
    for (int k = 0; k < TCU_KQ1; ++k) {
        if constexpr (!DUAL) {
            Real g = next_r();
            Real vk[3], qk[5], dvk[3] = {}, dqk[5] = {};
            load_v_r(k, vk); load_q_r(k, qk);
            vQv_bwd_primal(g, vk, qk, vk, dvk, dqk, dvk);
            add_dv_r(k, dvk); add_dq_r(k, dqk);
        } else {
            RevAdj<Real> ag = next_a();
            Dual<Real> vk[3], qk[5]; RevAdj<Real> avk[3], aqk[5];
            load_v_d(k, vk); load_q_d(k, qk);
            vQv_bwd_dual(ag, vk, qk, vk, avk, aqk, avk);
            add_dv_a(k, avk); add_dq_a(k, aqk);
        }
    }
    // 5. Cross vQv
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int vc = (k & 1) ? 5 : 4;
        if constexpr (!DUAL) {
            Real g = next_r();
            Real va[3], qb[5], vcc[3], dva[3] = {}, dqb[5] = {}, dvc[3] = {};
            load_v_r(k, va); load_q_r(k, qb); load_v_r(vc, vcc);
            vQv_bwd_primal(g, va, qb, vcc, dva, dqb, dvc);
            add_dv_r(k, dva); add_dq_r(k, dqb); add_dv_r(vc, dvc);
        } else {
            RevAdj<Real> ag = next_a();
            Dual<Real> va[3], qb[5], vcc[3]; RevAdj<Real> ava[3], aqb[5], avc[3];
            load_v_d(k, va); load_q_d(k, qb); load_v_d(vc, vcc);
            vQv_bwd_dual(ag, va, qb, vcc, ava, aqb, avc);
            add_dv_a(k, ava); add_dq_a(k, aqb); add_dv_a(vc, avc);
        }
    }
    // 6. trQ3(q[k])
    #pragma unroll
    for (int k = 0; k < TCU_KQ1; ++k) {
        if constexpr (!DUAL) {
            Real g = next_r();
            Real qk[5], dqk[5] = {}; load_q_r(k, qk);
            trQ3_bwd_primal(g, qk, dqk);
            add_dq_r(k, dqk);
        } else {
            RevAdj<Real> ag = next_a();
            Dual<Real> qk[5]; RevAdj<Real> aqk[5]; load_q_d(k, qk);
            trQ3_bwd_dual(ag, qk, aqk);
            add_dq_a(k, aqk);
        }
    }
    // 7. L=3 invariants backward
    if constexpr (LMAX == 3) {
        #pragma unroll
        for (int a = 0; a < TCU_KO1; ++a) {
            for (int b = a; b < TCU_KO1; ++b) {
                if constexpr (!DUAL) {
                    Real g = next_r();
                    #pragma unroll
                    for (int m = 0; m < 7; ++m) {
                        size_t oa = (size_t)(i * 7 + m) * TCU_KO1 + a;
                        size_t ob = (size_t)(i * 7 + m) * TCU_KO1 + b;
                        Real va = O1[oa], vb = O1[ob];
                        dO1[oa] += g * vb; dO1[ob] += g * va;
                    }
                } else {
                    RevAdj<Real> ag = next_a();
                    #pragma unroll
                    for (int m = 0; m < 7; ++m) {
                        size_t oa = (size_t)(i * 7 + m) * TCU_KO1 + a;
                        size_t ob = (size_t)(i * 7 + m) * TCU_KO1 + b;
                        Dual<Real> va(O1[oa], O1[stO + oa]), vb(O1[ob], O1[stO + ob]);
                        RevAdj<Real> aoa, aob;
                        adj_mul(va, vb, aoa, aob, ag);
                        dO1[oa] += aoa.bv; dO1[stO + oa] += aoa.bd;
                        dO1[ob] += aob.bv; dO1[stO + ob] += aob.bd;
                    }
                }
            }
        }
        const int g123_v[6] = {0, 1, 2, 3, 4, 5};
        const int g123_q[6] = {0, 1, 2, 3, 0, 2};
        const int g123_o[6] = {0, 1, 2, 3, 1, 3};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int iv = g123_v[k], iq = g123_q[k], io = g123_o[k];
            if constexpr (!DUAL) {
                Real gk = next_r();
                Real qk[5], p2[5], dp2[5] = {}, dq[5] = {};
                load_q_r(iq, qk); cart_q_to_sh2<Real, Real>(qk, p2);
                for (int g = 0; g < c_tcu_ng123; ++g) {
                    int idx = c_tcu_g123_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    Real gv = gk * (Real)c_tcu_g123_val[g];
                    size_t ov = (size_t)(i * 3 + m1) * TCU_KV1 + iv;
                    size_t oo = (size_t)(i * 7 + m3) * TCU_KO1 + io;
                    Real vv = V1[ov], vp = tcu_sel5(p2, m2), vo = O1[oo];
                    dV1[ov] += gv * vp * vo;
                    tcu_add5_r(dp2, m2, gv * vv * vo);
                    dO1[oo] += gv * vv * vp;
                }
                cart_q_to_sh2_bwd_primal(dp2, dq);
                add_dq_r(iq, dq);
            } else {
                RevAdj<Real> agk = next_a();
                Dual<Real> qk[5], p2[5]; RevAdj<Real> ap2[5], aq[5];
                load_q_d(iq, qk); cart_q_to_sh2<Real, Dual<Real>>(qk, p2);
                for (int g = 0; g < c_tcu_ng123; ++g) {
                    int idx = c_tcu_g123_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    Real gv = (Real)c_tcu_g123_val[g];
                    RevAdj<Real> agv(agk.bv * gv, agk.bd * gv);
                    size_t ov = (size_t)(i * 3 + m1) * TCU_KV1 + iv;
                    size_t oo = (size_t)(i * 7 + m3) * TCU_KO1 + io;
                    Dual<Real> vv(V1[ov], V1[stV + ov]), vp = tcu_sel5(p2, m2), vo(O1[oo], O1[stO + oo]);
                    Dual<Real> vvp = vv * vp;
                    RevAdj<Real> avvp, avo, avv, avp;
                    adj_mul(vvp, vo, avvp, avo, agv);
                    adj_mul(vv, vp, avv, avp, avvp);
                    dV1[ov] += avv.bv; dV1[stV + ov] += avv.bd;
                    tcu_add5_a(ap2, m2, avp);
                    dO1[oo] += avo.bv; dO1[stO + oo] += avo.bd;
                }
                cart_q_to_sh2_bwd_dual(ap2, aq);
                add_dq_a(iq, aq);
            }
        }
        const int g233_q[6]  = {0, 1, 2, 3, 0, 1};
        const int g233_o1[6] = {0, 1, 2, 3, 0, 2};
        const int g233_o2[6] = {0, 1, 2, 3, 1, 3};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int iq = g233_q[k], io1 = g233_o1[k], io2 = g233_o2[k];
            if constexpr (!DUAL) {
                Real gk = next_r();
                Real qk[5], p2[5], dp2[5] = {}, dq[5] = {};
                load_q_r(iq, qk); cart_q_to_sh2<Real, Real>(qk, p2);
                for (int g = 0; g < c_tcu_ng233; ++g) {
                    int idx = c_tcu_g233_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    Real gv = gk * (Real)c_tcu_g233_val[g];
                    size_t oo1 = (size_t)(i * 7 + m2) * TCU_KO1 + io1;
                    size_t oo2 = (size_t)(i * 7 + m3) * TCU_KO1 + io2;
                    Real vp = tcu_sel5(p2, m1), vo1 = O1[oo1], vo2 = O1[oo2];
                    tcu_add5_r(dp2, m1, gv * vo1 * vo2);
                    dO1[oo1] += gv * vp * vo2;
                    dO1[oo2] += gv * vp * vo1;
                }
                cart_q_to_sh2_bwd_primal(dp2, dq);
                add_dq_r(iq, dq);
            } else {
                RevAdj<Real> agk = next_a();
                Dual<Real> qk[5], p2[5]; RevAdj<Real> ap2[5], aq[5];
                load_q_d(iq, qk); cart_q_to_sh2<Real, Dual<Real>>(qk, p2);
                for (int g = 0; g < c_tcu_ng233; ++g) {
                    int idx = c_tcu_g233_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    Real gv = (Real)c_tcu_g233_val[g];
                    RevAdj<Real> agv(agk.bv * gv, agk.bd * gv);
                    size_t oo1 = (size_t)(i * 7 + m2) * TCU_KO1 + io1;
                    size_t oo2 = (size_t)(i * 7 + m3) * TCU_KO1 + io2;
                    Dual<Real> vp = tcu_sel5(p2, m1), vo1(O1[oo1], O1[stO + oo1]), vo2(O1[oo2], O1[stO + oo2]);
                    Dual<Real> po1 = vp * vo1;
                    RevAdj<Real> apo1, avo2, avp, avo1;
                    adj_mul(po1, vo2, apo1, avo2, agv);
                    adj_mul(vp, vo1, avp, avo1, apo1);
                    tcu_add5_a(ap2, m1, avp);
                    dO1[oo1] += avo1.bv; dO1[stO + oo1] += avo1.bd;
                    dO1[oo2] += avo2.bv; dO1[stO + oo2] += avo2.bd;
                }
                cart_q_to_sh2_bwd_dual(ap2, aq);
                add_dq_a(iq, aq);
            }
        }
    }
}

// Stage-1 Bias + SiLU Forward (1 thread per (i, h), 0 B STACK!)
template <typename Real, bool DUAL>
__global__ void k_tcu_s1_silu_fwd(
    int N, int h1, const int* __restrict__ atom_sp, const Real* __restrict__ b1_1,
    Real* __restrict__ pre1_io, Real* __restrict__ H1_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * h1;
    if (idx >= tot) return;
    int i = idx / h1, h = idx - i * h1;
    int sp = atom_sp[i];
    Real pv = pre1_io[idx] + b1_1[sp * h1 + h];
    pre1_io[idx] = pv;
    Real sig = (Real)1 / ((Real)1 + tcu_exp(-pv));
    H1_out[idx] = pv * sig;
    if constexpr (DUAL) {
        Real pd = pre1_io[(size_t)tot + idx];
        Real ds = sig * ((Real)1 + pv * ((Real)1 - sig));
        H1_out[(size_t)tot + idx] = ds * pd;
    }
}

// Stage-1 SiLU Backward (+ optional h1_skip add from ds2_x[:, 0..h1-1], 0 B STACK!)
template <typename Real, bool DUAL>
__global__ void k_tcu_s1_silu_bwd(
    int N, int h1, int h1_skip, int s2_mlp_in,
    const Real* __restrict__ pre1_in, const Real* __restrict__ dH1_w12,
    const Real* __restrict__ ds2_x, Real* __restrict__ dpre1_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * h1;
    if (idx >= tot) return;
    int i = idx / h1, h = idx - i * h1;
    Real pv = pre1_in[idx];
    Real sig = (Real)1 / ((Real)1 + tcu_exp(-pv));
    Real onems = (Real)1 - sig;
    Real ds = sig * ((Real)1 + pv * onems);

    Real ahv = dH1_w12[idx];
    if (h1_skip) ahv += ds2_x[(size_t)i * s2_mlp_in + h];

    if constexpr (!DUAL) {
        dpre1_out[idx] = ahv * ds;
    } else {
        Real pd = pre1_in[(size_t)tot + idx];
        Real ahd = dH1_w12[(size_t)tot + idx];
        if (h1_skip) ahd += ds2_x[(size_t)N * s2_mlp_in + (size_t)i * s2_mlp_in + h];
        Real d2s = sig * onems * ((Real)2 + pv * ((Real)1 - (Real)2 * sig));
        dpre1_out[idx]               = ahv * ds + ahd * d2s * pd;
        dpre1_out[(size_t)tot + idx] = ahd * ds;
    }
}

// Stage-1 Bias2 + Equivariant Sender Packet Forward (writes B_raw and soft-bounded B; 0 B STACK!)
template <typename Real, bool DUAL>
__global__ void k_tcu_s1_pkt_fwd(
    int N, TcuModelConfig cfg,
    const int* __restrict__ atom_sp, const Real* __restrict__ b1_2,
    const Real* __restrict__ V1, const Real* __restrict__ Q1,
    Real* __restrict__ z1_io, Real* __restrict__ E1_out,
    Real* __restrict__ Braw_out, Real* __restrict__ B_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int sp = atom_sp[i];
    const int s1_out = cfg.s1_out;
    const int n2 = cfg.n2;
    const size_t stZ = (size_t)N * s1_out;
    const size_t stV = (size_t)(3 * N) * TCU_KV1;
    const size_t stQ = (size_t)(5 * N) * TCU_KQ1;
    const size_t stB = (size_t)N * n2;

    // Add b1_2 bias into z1_v in-place
    const Real* b2p = b1_2 + sp * s1_out;
    Real* z1v = z1_io + (size_t)i * s1_out;
    const Real* z1d = DUAL ? (z1_io + stZ + (size_t)i * s1_out) : nullptr;
    for (int j = 0; j < s1_out; ++j) z1v[j] += b2p[j];
    if constexpr (!DUAL) {
        E1_out[i] = (Real)cfg.scale * z1v[0];
    }

    // ev6 = q[0] * v[0]
    Real ev6_v[3], ev6_d[3] = {};
    if constexpr (!DUAL) {
        Real v0[3], q0[5];
        #pragma unroll
        for (int d = 0; d < 3; ++d) v0[d] = V1[(size_t)(i * 3 + d) * TCU_KV1 + 0];
        #pragma unroll
        for (int c = 0; c < 5; ++c) q0[c] = Q1[(size_t)(i * 5 + c) * TCU_KQ1 + 0];
        q_mul_v<Real, Real>(q0, v0, ev6_v);
    } else {
        Dual<Real> v0[3], q0[5], ev6[3];
        #pragma unroll
        for (int d = 0; d < 3; ++d) { size_t o = (size_t)(i * 3 + d) * TCU_KV1 + 0; v0[d] = Dual<Real>(V1[o], V1[stV + o]); }
        #pragma unroll
        for (int c = 0; c < 5; ++c) { size_t o = (size_t)(i * 5 + c) * TCU_KQ1 + 0; q0[c] = Dual<Real>(Q1[o], Q1[stQ + o]); }
        q_mul_v<Real, Dual<Real>>(q0, v0, ev6);
        #pragma unroll
        for (int d = 0; d < 3; ++d) { ev6_v[d] = ev6[d].v; ev6_d[d] = ev6[d].d; }
    }

    auto get_ev_v = [&](int k, int d) -> Real { return (k < TCU_KV1) ? V1[(size_t)(i * 3 + d) * TCU_KV1 + k] : ev6_v[d]; };
    auto get_ev_d = [&](int k, int d) -> Real { return (k < TCU_KV1) ? V1[stV + (size_t)(i * 3 + d) * TCU_KV1 + k] : ev6_d[d]; };

    Real* br_v = Braw_out + (size_t)i * n2;
    Real* br_d = DUAL ? (Braw_out + stB + (size_t)i * n2) : nullptr;
    Real* bo_v = B_out + (size_t)i * n2;
    Real* bo_d = DUAL ? (B_out + stB + (size_t)i * n2) : nullptr;

    Real r2_v = (Real)0, r2_d = (Real)0;
    int n_dyn = n2;

    if (cfg.packet == TCU_PKT_HEA_VEC) {
        Real x0v = z1v[1], x0d = DUAL ? z1d[1] : (Real)0;
        br_v[0] = x0v; r2_v += x0v * x0v;
        if constexpr (DUAL) { br_d[0] = x0d; r2_d += (Real)2 * x0v * x0d; }
        for (int vc = 0; vc < 5; ++vc) {
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                Real av = (Real)0, ad = (Real)0;
                #pragma unroll
                for (int k = 0; k < TCU_EV1; ++k) {
                    Real zv = z1v[2 + vc * TCU_EV1 + k], ev = get_ev_v(k, d);
                    av += zv * ev;
                    if constexpr (DUAL) ad += zv * get_ev_d(k, d) + z1d[2 + vc * TCU_EV1 + k] * ev;
                }
                int idx = 1 + 3 * vc + d;
                br_v[idx] = av; r2_v += av * av;
                if constexpr (DUAL) { br_d[idx] = ad; r2_d += (Real)2 * av * ad; }
            }
        }
    } else if (n2 == 8) {
        for (int c = 0; c < 2; ++c) {
            Real xv = z1v[1 + c], xd = DUAL ? z1d[1 + c] : (Real)0;
            br_v[c] = xv; r2_v += xv * xv;
            if constexpr (DUAL) { br_d[c] = xd; r2_d += (Real)2 * xv * xd; }
        }
        for (int vc = 0; vc < 2; ++vc) {
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                Real av = (Real)0, ad = (Real)0;
                #pragma unroll
                for (int k = 0; k < TCU_EV1; ++k) {
                    Real zv = z1v[3 + vc * TCU_EV1 + k], ev = get_ev_v(k, d);
                    av += zv * ev;
                    if constexpr (DUAL) ad += zv * get_ev_d(k, d) + z1d[3 + vc * TCU_EV1 + k] * ev;
                }
                int idx = 2 + 3 * vc + d;
                br_v[idx] = av; r2_v += av * av;
                if constexpr (DUAL) { br_d[idx] = ad; r2_d += (Real)2 * av * ad; }
            }
        }
    } else {
        n_dyn = 15;
        for (int c = 0; c < 4; ++c) {
            Real xv = ((c == sp) ? (Real)1 : (Real)0) + z1v[1 + c];
            Real xd = DUAL ? z1d[1 + c] : (Real)0;
            br_v[c] = xv; r2_v += xv * xv;
            if constexpr (DUAL) { br_d[c] = xd; r2_d += (Real)2 * xv * xd; }
        }
        for (int vc = 0; vc < 2; ++vc) {
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                Real av = (Real)0, ad = (Real)0;
                #pragma unroll
                for (int k = 0; k < TCU_EV1; ++k) {
                    Real zv = z1v[5 + vc * TCU_EV1 + k], ev = get_ev_v(k, d);
                    av += zv * ev;
                    if constexpr (DUAL) ad += zv * get_ev_d(k, d) + z1d[5 + vc * TCU_EV1 + k] * ev;
                }
                int idx = 4 + 3 * vc + d;
                br_v[idx] = av; r2_v += av * av;
                if constexpr (DUAL) { br_d[idx] = ad; r2_d += (Real)2 * av * ad; }
            }
        }
        // Quadrupole eq4 = sym0(v0,v0), eq5 = sym0(v0,v1)
        if constexpr (!DUAL) {
            Real v0[3], v1[3], eq4[5], eq5[5], Q0[5];
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                v0[d] = V1[(size_t)(i * 3 + d) * TCU_KV1 + 0];
                v1[d] = V1[(size_t)(i * 3 + d) * TCU_KV1 + 1];
            }
            sym0_vv<Real, Real>(v0, v0, eq4);
            sym0_vv<Real, Real>(v0, v1, eq5);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                Real acc = z1v[19 + 4] * eq4[c] + z1v[19 + 5] * eq5[c];
                #pragma unroll
                for (int k = 0; k < TCU_KQ1; ++k) acc += z1v[19 + k] * Q1[(size_t)(i * 5 + c) * TCU_KQ1 + k];
                Q0[c] = acc; br_v[10 + c] = acc;
            }
            r2_v += q_frob_primal(Q0, Q0);
        } else {
            Dual<Real> v0[3], v1[3], eq4[5], eq5[5], Q0[5];
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                size_t o0 = (size_t)(i * 3 + d) * TCU_KV1 + 0;
                size_t o1 = (size_t)(i * 3 + d) * TCU_KV1 + 1;
                v0[d] = Dual<Real>(V1[o0], V1[stV + o0]);
                v1[d] = Dual<Real>(V1[o1], V1[stV + o1]);
            }
            sym0_vv<Real, Dual<Real>>(v0, v0, eq4);
            sym0_vv<Real, Dual<Real>>(v0, v1, eq5);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                Dual<Real> acc = Dual<Real>(z1v[19 + 4], z1d[19 + 4]) * eq4[c]
                               + Dual<Real>(z1v[19 + 5], z1d[19 + 5]) * eq5[c];
                #pragma unroll
                for (int k = 0; k < TCU_KQ1; ++k) {
                    size_t oq = (size_t)(i * 5 + c) * TCU_KQ1 + k;
                    acc = acc + Dual<Real>(z1v[19 + k], z1d[19 + k]) * Dual<Real>(Q1[oq], Q1[stQ + oq]);
                }
                Q0[c] = acc; br_v[10 + c] = acc.v; br_d[10 + c] = acc.d;
            }
            Dual<Real> qf = q_frob_dual(Q0, Q0);
            r2_v += qf.v; r2_d += qf.d;
        }
    }

    Real inv_bmax2 = (Real)(1.0 / (cfg.b_max * cfg.b_max));
    if constexpr (!DUAL) {
        Real s_bnd = tcu_rsqrt((Real)1 + r2_v * inv_bmax2);
        for (int n = 0; n < n_dyn; ++n) bo_v[n] = s_bnd * br_v[n];
        if (cfg.packet == TCU_PKT_MULTIPOLE && n2 == 16) bo_v[15] = (Real)1;
    } else {
        Dual<Real> u_bnd((Real)1 + r2_v * inv_bmax2, r2_d * inv_bmax2);
        Dual<Real> s_bnd = rsqrt_dual(u_bnd);
        for (int n = 0; n < n_dyn; ++n) {
            Dual<Real> bn = s_bnd * Dual<Real>(br_v[n], br_d[n]);
            bo_v[n] = bn.v; bo_d[n] = bn.d;
        }
        if (cfg.packet == TCU_PKT_MULTIPOLE && n2 == 16) {
            bo_v[15] = (Real)1; bo_d[15] = (Real)0;
        }
    }
}

// Stage-1 Equivariant Sender Packet Backward (overwrites dB_io in-place with dB_raw, writes dz1, initializes dV1 & dQ1; 0 B STACK!)
template <typename Real, bool DUAL>
__global__ void k_tcu_s1_pkt_bwd(
    int N, TcuModelConfig cfg,
    const Real* __restrict__ V1, const Real* __restrict__ Q1,
    const Real* __restrict__ z1_in, const Real* __restrict__ Braw_in,
    const Real* __restrict__ sw_or_aE_v, const Real* __restrict__ aE_d,
    Real* __restrict__ dB_io, Real* __restrict__ dz1_out,
    Real* __restrict__ dV1_out, Real* __restrict__ dQ1_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int s1_out = cfg.s1_out;
    const int n2 = cfg.n2;
    const size_t stZ = (size_t)N * s1_out;
    const size_t stV = (size_t)(3 * N) * TCU_KV1;
    const size_t stQ = (size_t)(5 * N) * TCU_KQ1;
    const size_t stB = (size_t)N * n2;

    // Zero dV1[i] and dQ1[i]
    #pragma unroll
    for (int d = 0; d < 3; ++d)
        #pragma unroll
        for (int k = 0; k < TCU_KV1; ++k) {
            size_t o = (size_t)(i * 3 + d) * TCU_KV1 + k;
            dV1_out[o] = (Real)0;
            if constexpr (DUAL) dV1_out[stV + o] = (Real)0;
        }
    #pragma unroll
    for (int c = 0; c < 5; ++c)
        #pragma unroll
        for (int k = 0; k < TCU_KQ1; ++k) {
            size_t o = (size_t)(i * 5 + c) * TCU_KQ1 + k;
            dQ1_out[o] = (Real)0;
            if constexpr (DUAL) dQ1_out[stQ + o] = (Real)0;
        }

    const Real* br_v = Braw_in + (size_t)i * n2;
    const Real* br_d = DUAL ? (Braw_in + stB + (size_t)i * n2) : nullptr;
    Real* db_v = dB_io + (size_t)i * n2;
    Real* db_d = DUAL ? (dB_io + stB + (size_t)i * n2) : nullptr;

    const bool is_mp16 = (cfg.packet == TCU_PKT_MULTIPOLE && n2 == 16);
    const int n_dyn = is_mp16 ? 15 : n2;
    const Real inv_bmax2 = (Real)(1.0 / (cfg.b_max * cfg.b_max));

    // 1. Soft-bound backward (writes dB_raw in-place into db_v / db_d!)
    if constexpr (!DUAL) {
        Real r2_pkt = (Real)0;
        int n_euc = is_mp16 ? 10 : n_dyn;
        for (int n = 0; n < n_euc; ++n) r2_pkt += br_v[n] * br_v[n];
        if (is_mp16) {
            Real bq[5];
            #pragma unroll
            for (int c = 0; c < 5; ++c) bq[c] = br_v[10 + c];
            r2_pkt += q_frob_primal(bq, bq);
        }
        Real s_bnd = tcu_rsqrt((Real)1 + r2_pkt * inv_bmax2);
        Real ds = (Real)0;
        for (int n = 0; n < n_dyn; ++n) ds += db_v[n] * br_v[n];
        Real dr2 = ds * (Real)(-0.5) * inv_bmax2 * s_bnd * s_bnd * s_bnd;
        for (int n = 0; n < n_euc; ++n) db_v[n] = s_bnd * db_v[n] + (Real)2 * dr2 * br_v[n];
        if (is_mp16) {
            Real bq[5], dbq[5];
            #pragma unroll
            for (int c = 0; c < 5; ++c) { bq[c] = br_v[10 + c]; dbq[c] = s_bnd * db_v[10 + c]; }
            q_frob_bwd_primal(dr2, bq, bq, dbq, dbq);
            #pragma unroll
            for (int c = 0; c < 5; ++c) db_v[10 + c] = dbq[c];
        }
    } else {
        Dual<Real> r2_pkt;
        int n_euc = is_mp16 ? 10 : n_dyn;
        for (int n = 0; n < n_euc; ++n) {
            Dual<Real> bn(br_v[n], br_d[n]);
            r2_pkt = r2_pkt + bn * bn;
        }
        if (is_mp16) {
            Dual<Real> bq[5];
            #pragma unroll
            for (int c = 0; c < 5; ++c) bq[c] = Dual<Real>(br_v[10 + c], br_d[10 + c]);
            r2_pkt = r2_pkt + q_frob_dual(bq, bq);
        }
        Dual<Real> u_bnd = Dual<Real>((Real)1) + r2_pkt * inv_bmax2;
        Dual<Real> s_bnd = rsqrt_dual(u_bnd);
        RevAdj<Real> as_bnd;
        for (int n = 0; n < n_dyn; ++n) {
            RevAdj<Real> ab(db_v[n], db_d[n]), abr;
            adj_mul(s_bnd, Dual<Real>(br_v[n], br_d[n]), as_bnd, abr, ab);
            db_v[n] = abr.bv; db_d[n] = abr.bd;
        }
        RevAdj<Real> au_bnd;
        adj_rsqrt(u_bnd, au_bnd, as_bnd);
        RevAdj<Real> ar2(au_bnd.bv * inv_bmax2, au_bnd.bd * inv_bmax2);
        for (int n = 0; n < n_euc; ++n) {
            RevAdj<Real> abr(db_v[n], db_d[n]);
            Dual<Real> bn(br_v[n], br_d[n]);
            adj_mul(bn, bn, abr, abr, ar2);
            db_v[n] = abr.bv; db_d[n] = abr.bd;
        }
        if (is_mp16) {
            Dual<Real> bq[5]; RevAdj<Real> abq[5];
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                bq[c]  = Dual<Real>(br_v[10 + c], br_d[10 + c]);
                abq[c] = RevAdj<Real>(db_v[10 + c], db_d[10 + c]);
            }
            q_frob_bwd_dual(ar2, bq, bq, abq, abq);
            #pragma unroll
            for (int c = 0; c < 5; ++c) { db_v[10 + c] = abq[c].bv; db_d[10 + c] = abq[c].bd; }
        }
    }

    // 2. Backprop through equivariant sender packet gates -> dz1, dV1, dQ1
    const Real* z1v = z1_in + (size_t)i * s1_out;
    const Real* z1d = DUAL ? (z1_in + stZ + (size_t)i * s1_out) : nullptr;
    Real* dz1v = dz1_out + (size_t)i * s1_out;
    Real* dz1d = DUAL ? (dz1_out + stZ + (size_t)i * s1_out) : nullptr;

    dz1v[0] = sw_or_aE_v[i] * (Real)cfg.scale;
    if constexpr (DUAL) dz1d[0] = aE_d[i] * (Real)cfg.scale;

    // Recompute ev6 = q[0] * v[0]
    Real v0_v[3], q0_v[5], ev6_v[3];
    Dual<Real> v0_d[3], q0_d[5], ev6_d[3];
    if constexpr (!DUAL) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) v0_v[d] = V1[(size_t)(i * 3 + d) * TCU_KV1 + 0];
        #pragma unroll
        for (int c = 0; c < 5; ++c) q0_v[c] = Q1[(size_t)(i * 5 + c) * TCU_KQ1 + 0];
        q_mul_v<Real, Real>(q0_v, v0_v, ev6_v);
    } else {
        #pragma unroll
        for (int d = 0; d < 3; ++d) { size_t o = (size_t)(i * 3 + d) * TCU_KV1 + 0; v0_d[d] = Dual<Real>(V1[o], V1[stV + o]); }
        #pragma unroll
        for (int c = 0; c < 5; ++c) { size_t o = (size_t)(i * 5 + c) * TCU_KQ1 + 0; q0_d[c] = Dual<Real>(Q1[o], Q1[stQ + o]); }
        q_mul_v<Real, Dual<Real>>(q0_d, v0_d, ev6_d);
    }

    Real dev6_r[3] = {};
    RevAdj<Real> aev6[3];

    auto bwd_vec_gates = [&](int n_vc, int z_off, int b_off) {
        for (int vc = 0; vc < n_vc; ++vc) {
            #pragma unroll
            for (int k = 0; k < TCU_EV1; ++k) {
                int zi = z_off + vc * TCU_EV1 + k;
                if constexpr (!DUAL) {
                    Real gz = (Real)0, w = z1v[zi];
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) {
                        Real db = db_v[b_off + 3 * vc + d];
                        if (k < TCU_KV1) {
                            size_t ov = (size_t)(i * 3 + d) * TCU_KV1 + k;
                            gz += db * V1[ov];
                            dV1_out[ov] += db * w;
                        } else {
                            gz += db * ev6_v[d];
                            dev6_r[d] += db * w;
                        }
                    }
                    dz1v[zi] = gz;
                } else {
                    Dual<Real> zw(z1v[zi], z1d[zi]);
                    RevAdj<Real> az;
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) {
                        RevAdj<Real> ab(db_v[b_off + 3 * vc + d], db_d[b_off + 3 * vc + d]);
                        if (k < TCU_KV1) {
                            size_t ov = (size_t)(i * 3 + d) * TCU_KV1 + k;
                            Dual<Real> evk(V1[ov], V1[stV + ov]);
                            RevAdj<Real> aevk;
                            adj_mul(zw, evk, az, aevk, ab);
                            dV1_out[ov] += aevk.bv; dV1_out[stV + ov] += aevk.bd;
                        } else {
                            adj_mul(zw, ev6_d[d], az, aev6[d], ab);
                        }
                    }
                    dz1v[zi] = az.bv; dz1d[zi] = az.bd;
                }
            }
        }
    };

    if (cfg.packet == TCU_PKT_HEA_VEC) {
        dz1v[1] = db_v[0]; if constexpr (DUAL) dz1d[1] = db_d[0];
        bwd_vec_gates(5, 2, 1);
    } else if (n2 == 8) {
        dz1v[1] = db_v[0]; dz1v[2] = db_v[1];
        if constexpr (DUAL) { dz1d[1] = db_d[0]; dz1d[2] = db_d[1]; }
        bwd_vec_gates(2, 3, 2);
    } else {
        for (int c = 0; c < 4; ++c) {
            dz1v[1 + c] = db_v[c];
            if constexpr (DUAL) dz1d[1 + c] = db_d[c];
        }
        bwd_vec_gates(2, 5, 4);

        // Quadrupole gates z1[19..24] * eq[0..5] -> B_raw[10..14]
        if constexpr (!DUAL) {
            Real v1[3], eq4[5], eq5[5], deq4[5] = {}, deq5[5] = {};
            #pragma unroll
            for (int d = 0; d < 3; ++d) v1[d] = V1[(size_t)(i * 3 + d) * TCU_KV1 + 1];
            sym0_vv<Real, Real>(v0_v, v0_v, eq4);
            sym0_vv<Real, Real>(v0_v, v1,   eq5);
            #pragma unroll
            for (int k = 0; k < TCU_EQ1; ++k) {
                Real gz = (Real)0, w = z1v[19 + k];
                #pragma unroll
                for (int c = 0; c < 5; ++c) {
                    Real db = db_v[10 + c];
                    if (k < TCU_KQ1) {
                        size_t oq = (size_t)(i * 5 + c) * TCU_KQ1 + k;
                        gz += db * Q1[oq];
                        dQ1_out[oq] += db * w;
                    } else if (k == 4) {
                        gz += db * eq4[c]; deq4[c] += db * w;
                    } else {
                        gz += db * eq5[c]; deq5[c] += db * w;
                    }
                }
                dz1v[19 + k] = gz;
            }
            Real dv0[3] = {}, dv1[3] = {};
            sym0_vv_bwd_primal(deq4, v0_v, v0_v, dv0, dv0);
            sym0_vv_bwd_primal(deq5, v0_v, v1,   dv0, dv1);
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                dV1_out[(size_t)(i * 3 + d) * TCU_KV1 + 0] += dv0[d];
                dV1_out[(size_t)(i * 3 + d) * TCU_KV1 + 1] += dv1[d];
            }
        } else {
            Dual<Real> v1[3], eq4[5], eq5[5];
            RevAdj<Real> aeq4[5], aeq5[5];
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                size_t o1 = (size_t)(i * 3 + d) * TCU_KV1 + 1;
                v1[d] = Dual<Real>(V1[o1], V1[stV + o1]);
            }
            sym0_vv<Real, Dual<Real>>(v0_d, v0_d, eq4);
            sym0_vv<Real, Dual<Real>>(v0_d, v1,   eq5);
            #pragma unroll
            for (int k = 0; k < TCU_EQ1; ++k) {
                Dual<Real> zw(z1v[19 + k], z1d[19 + k]);
                RevAdj<Real> az;
                #pragma unroll
                for (int c = 0; c < 5; ++c) {
                    RevAdj<Real> ab(db_v[10 + c], db_d[10 + c]);
                    if (k < TCU_KQ1) {
                        size_t oq = (size_t)(i * 5 + c) * TCU_KQ1 + k;
                        Dual<Real> eqk(Q1[oq], Q1[stQ + oq]);
                        RevAdj<Real> aeqk;
                        adj_mul(zw, eqk, az, aeqk, ab);
                        dQ1_out[oq] += aeqk.bv; dQ1_out[stQ + oq] += aeqk.bd;
                    } else if (k == 4) {
                        adj_mul(zw, eq4[c], az, aeq4[c], ab);
                    } else {
                        adj_mul(zw, eq5[c], az, aeq5[c], ab);
                    }
                }
                dz1v[19 + k] = az.bv; dz1d[19 + k] = az.bd;
            }
            RevAdj<Real> av0[3], av1[3];
            sym0_vv_bwd_dual(aeq4, v0_d, v0_d, av0, av0);
            sym0_vv_bwd_dual(aeq5, v0_d, v1,   av0, av1);
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                size_t o0 = (size_t)(i * 3 + d) * TCU_KV1 + 0;
                size_t o1 = (size_t)(i * 3 + d) * TCU_KV1 + 1;
                dV1_out[o0] += av0[d].bv; dV1_out[stV + o0] += av0[d].bd;
                dV1_out[o1] += av1[d].bv; dV1_out[stV + o1] += av1[d].bd;
            }
        }
    }

    // Backprop ev6 = q[0] * v[0] -> dQ1[0], dV1[0]
    if constexpr (!DUAL) {
        Real dq0[5] = {}, dv0[3] = {};
        q_mul_v_bwd_primal(dev6_r, q0_v, v0_v, dq0, dv0);
        #pragma unroll
        for (int c = 0; c < 5; ++c) dQ1_out[(size_t)(i * 5 + c) * TCU_KQ1 + 0] += dq0[c];
        #pragma unroll
        for (int d = 0; d < 3; ++d) dV1_out[(size_t)(i * 3 + d) * TCU_KV1 + 0] += dv0[d];
    } else {
        RevAdj<Real> aq0[5], av0[3];
        q_mul_v_bwd_dual(aev6, q0_d, v0_d, aq0, av0);
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            size_t oq = (size_t)(i * 5 + c) * TCU_KQ1 + 0;
            dQ1_out[oq] += aq0[c].bv; dQ1_out[stQ + oq] += aq0[c].bd;
        }
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t ov = (size_t)(i * 3 + d) * TCU_KV1 + 0;
            dV1_out[ov] += av0[d].bv; dV1_out[stV + ov] += av0[d].bd;
        }
    }
}

// =============================================================================
// STAGE-2 COMPILE-TIME TRAITS & ZERO-ARRAY PACKET COLUMN MAPPERS
// =============================================================================
template <int M2> struct TcuM2Traits;
template <> struct TcuM2Traits<8>  { static constexpr int R0 = 2, R1 = 2, R2 = 0, RTOT = 4;  };
template <> struct TcuM2Traits<16> { static constexpr int R0 = 2, R1 = 3, R2 = 1, RTOT = 6;  };
template <> struct TcuM2Traits<32> { static constexpr int R0 = 5, R1 = 4, R2 = 3, RTOT = 12; };

template <int N2>
__device__ __forceinline__ int tcu_scol(int pkt, int k) {
    if constexpr (N2 == 8) return k;
    else return (pkt == TCU_PKT_HEA_VEC) ? 0 : ((k < 4) ? k : 15);
}
template <int N2>
__device__ __forceinline__ int tcu_vcol(int pkt, int v) {
    if constexpr (N2 == 8) return 2 + 3 * v;
    else return (pkt == TCU_PKT_HEA_VEC) ? (1 + 3 * v) : (4 + 3 * v);
}
template <int N2>
__device__ __forceinline__ int tcu_qcol(int /*pkt*/, int /*q*/) {
    return 10;
}

// =============================================================================
// STAGE-2 WARP-PER-ATOM EDGE FORWARD + DIRECT CG BLOCK EXTRACTION (0 B STACK, ZERO G2 DRAM WRITE!)
// =============================================================================
template <typename Real, int M2, int N2, bool DUAL>
__global__ void k_tcu_s2_edge_fwd(
    int N, int E2, TcuEdgeCfg cfg,
    const int* __restrict__ row2, const int* __restrict__ col2, const int* __restrict__ spj2,
    const Real* __restrict__ ux2, const Real* __restrict__ uy2, const Real* __restrict__ uz2,
    const Real* __restrict__ B2, const Real* __restrict__ dB2,
    const Real* __restrict__ tux2, const Real* __restrict__ tuy2, const Real* __restrict__ tuz2,
    const Real* __restrict__ dr_tan2,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ B_in,
    Real* __restrict__ sc_out, Real* __restrict__ vc_out, Real* __restrict__ qd_out)
{
    constexpr int R0     = TcuM2Traits<M2>::R0;
    constexpr int R1     = TcuM2Traits<M2>::R1;
    constexpr int R2     = TcuM2Traits<M2>::R2;
    constexpr int RTOT   = TcuM2Traits<M2>::RTOT;
    constexpr int M2_STR = M2 + 1;
    constexpr int N2_STR = N2 + 1;
    constexpr int N_ACC  = (M2 * N2) / 32; // exact: 2, 4, 8, or 16
    constexpr int LOG_N2 = (N2 == 16) ? 4 : 3;

    extern __shared__ unsigned char smem_raw[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int n_warps     = blockDim.x >> 5;
    const int i           = blockIdx.x * n_warps + warp_in_cta;
    if (i >= N) return;

    // Warp SMEM union: Phase 1 uses s_Av[16][M2_STR]+s_Bv[16][N2_STR] (+ _d if DUAL), Phase 2 reuses as s_G2v/d[M2][N2_STR]
    constexpr size_t a_elems = (size_t)16 * M2_STR;
    constexpr size_t b_elems = (size_t)16 * N2_STR;
    constexpr size_t half_reals = a_elems + b_elems;
    constexpr size_t warp_reals = DUAL ? (2 * half_reals) : half_reals;

    Real* w_base = reinterpret_cast<Real*>(smem_raw) + (size_t)warp_in_cta * warp_reals;
    Real* s_Av   = w_base;
    Real* s_Bv   = w_base + a_elems;
    Real* s_Ad   = DUAL ? (w_base + half_reals) : nullptr;
    Real* s_Bd   = DUAL ? (w_base + half_reals + a_elems) : nullptr;
    int*  s_j    = reinterpret_cast<int*>(reinterpret_cast<Real*>(smem_raw) + (size_t)n_warps * warp_reals) + warp_in_cta * 16;

    const int sp = atom_sp[i];
    const Real* Wrad2 = P + cfg.off.Wrad2;
    const size_t stB_in = (size_t)N * N2;

    Real gv[N_ACC], gd[N_ACC];
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) { gv[k] = (Real)0; gd[k] = (Real)0; }

    const int my_n  = lane & (N2 - 1);
    const int my_m0 = lane >> LOG_N2;
    constexpr int m_step = 32 >> LOG_N2; // 2 for N2=16, 4 for N2=8

    const int e_start = row2[i], e_end = row2[i + 1];
    for (int e_base = e_start; e_base < e_end; e_base += 16) {
        int cnt = e_end - e_base;
        if (cnt > 16) cnt = 16;

        // Lanes 0..cnt-1 compute A2[0..M2-1] directly into warp SMEM
        if (lane < cnt) {
            int e = e_base + lane;
            s_j[lane] = col2[e];
            int spj = spj2[e];
            int p2 = (cfg.sp2 == 1) ? tcu_sym_pair(sp, spj) : (sp * cfg.n_sp + spj);
            const Real* wr = Wrad2 + (p2 * RTOT) * TCU_NB;
            Real* av = s_Av + lane * M2_STR;
            Real* ad = DUAL ? (s_Ad + lane * M2_STR) : nullptr;

            Real uxv = ux2[e], uyv = uy2[e], uzv = uz2[e];
            Real uxd = DUAL ? tux2[e] : (Real)0;
            Real uyd = DUAL ? tuy2[e] : (Real)0;
            Real uzd = DUAL ? tuz2[e] : (Real)0;
            Real drt = DUAL ? dr_tan2[e] : (Real)0;

            auto eval_phi = [&](int r_idx, Real& pv, Real& pd) {
                const Real* wr_r = wr + r_idx * TCU_NB;
                pv = (Real)0; pd = (Real)0;
                #pragma unroll
                for (int b = 0; b < TCU_NB; ++b) {
                    Real w = wr_r[b];
                    pv += w * B2[(size_t)b * E2 + e];
                    if constexpr (DUAL) pd += w * dB2[(size_t)b * E2 + e];
                }
                if constexpr (DUAL) pd *= drt;
            };

            #pragma unroll
            for (int r = 0; r < R0; ++r) {
                Real pv, pd; eval_phi(r, pv, pd);
                av[r] = pv;
                if constexpr (DUAL) ad[r] = pd;
            }
            #pragma unroll
            for (int r = 0; r < R1; ++r) {
                Real pv, pd; eval_phi(R0 + r, pv, pd);
                int b = R0 + 3 * r;
                av[b + 0] = pv * uxv; av[b + 1] = pv * uyv; av[b + 2] = pv * uzv;
                if constexpr (DUAL) {
                    ad[b + 0] = pv * uxd + pd * uxv;
                    ad[b + 1] = pv * uyd + pd * uyv;
                    ad[b + 2] = pv * uzd + pd * uzv;
                }
            }
            if constexpr (R2 > 0) {
                const Real one3 = (Real)(1.0 / 3.0);
                Real qxx_v = uxv*uxv - one3, qyy_v = uyv*uyv - one3;
                Real qxy_v = uxv*uyv, qxz_v = uxv*uzv, qyz_v = uyv*uzv;
                Real qxx_d = DUAL ? ((Real)2 * uxv * uxd) : (Real)0;
                Real qyy_d = DUAL ? ((Real)2 * uyv * uyd) : (Real)0;
                Real qxy_d = DUAL ? (uxv * uyd + uxd * uyv) : (Real)0;
                Real qxz_d = DUAL ? (uxv * uzd + uxd * uzv) : (Real)0;
                Real qyz_d = DUAL ? (uyv * uzd + uyd * uzv) : (Real)0;
                #pragma unroll
                for (int r = 0; r < R2; ++r) {
                    Real pv, pd; eval_phi(R0 + R1 + r, pv, pd);
                    int b = R0 + 3 * R1 + 5 * r;
                    av[b + 0] = pv * qxx_v; av[b + 1] = pv * qyy_v;
                    av[b + 2] = pv * qxy_v; av[b + 3] = pv * qxz_v; av[b + 4] = pv * qyz_v;
                    if constexpr (DUAL) {
                        ad[b + 0] = pv * qxx_d + pd * qxx_v;
                        ad[b + 1] = pv * qyy_d + pd * qyy_v;
                        ad[b + 2] = pv * qxy_d + pd * qxy_v;
                        ad[b + 3] = pv * qxz_d + pd * qxz_v;
                        ad[b + 4] = pv * qyz_d + pd * qyz_v;
                    }
                }
            }
        }
        __syncwarp();

        // Coalesced cooperative load of B_in[s_j[t], 0..N2-1] across all 32 lanes
        for (int idx = lane; idx < cnt * N2; idx += 32) {
            int t = idx >> LOG_N2;
            int n = idx & (N2 - 1);
            int j = s_j[t];
            size_t o = (size_t)j * N2 + n;
            s_Bv[t * N2_STR + n] = B_in[o];
            if constexpr (DUAL) s_Bd[t * N2_STR + n] = B_in[stB_in + o];
        }
        __syncwarp();

        // Cooperative outer-product accumulate into registers (zero SMEM atomics, zero bank conflicts!)
        for (int t = 0; t < cnt; ++t) {
            Real bv = s_Bv[t * N2_STR + my_n];
            Real bd = DUAL ? s_Bd[t * N2_STR + my_n] : (Real)0;
            const Real* av_t = s_Av + t * M2_STR;
            const Real* ad_t = DUAL ? (s_Ad + t * M2_STR) : nullptr;
            #pragma unroll
            for (int k = 0; k < N_ACC; ++k) {
                int m = my_m0 + k * m_step;
                Real av = av_t[m];
                gv[k] += av * bv;
                if constexpr (DUAL) gd[k] += av * bd + ad_t[m] * bv;
            }
        }
        __syncwarp();
    }

    // Phase 2: Reuse warp SMEM as s_G2[M2][N2_STR] and extract (sc, vc, qd) directly to cuBLAS buffers!
    constexpr size_t g2_elems = (size_t)M2 * N2_STR;
    Real* s_G2v = w_base;
    Real* s_G2d = DUAL ? (w_base + g2_elems) : nullptr;
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) {
        int m = my_m0 + k * m_step;
        s_G2v[m * N2_STR + my_n] = gv[k];
        if constexpr (DUAL) s_G2d[m * N2_STR + my_n] = gd[k];
    }
    __syncwarp();

    const int pkt = cfg.packet;
    const int n_sc = (N2 == 8) ? 2 : ((pkt == TCU_PKT_HEA_VEC) ? 1 : 5);
    const int n_vc = (N2 == 8) ? 2 : ((pkt == TCU_PKT_HEA_VEC) ? 5 : 2);
    const int n_qd = (N2 == 16 && pkt == TCU_PKT_MULTIPOLE) ? 1 : 0;
    constexpr int b1_0 = R0;
    constexpr int b2_0 = R0 + 3 * R1;

    auto extract_pass = [&](const Real* G, Real* sc_dst, Real* vc_dst, Real* qd_dst) {
        auto g = [&](int m, int n) -> Real { return G[m * N2_STR + n]; };
        if (cfg.dy0 > 0) {
            const int n_cg_sc = cfg.n_cg_sc;
            const int c0 = R0 * n_sc, c1 = c0 + R1 * n_vc;
            for (int si = lane; si < n_cg_sc; si += 32) {
                Real val;
                if (si < c0) {
                    int r = si / n_sc, k = si - r * n_sc;
                    val = g(r, tcu_scol<N2>(pkt, k));
                } else if (si < c1) {
                    int t = si - c0, r = t / n_vc, v = t - r * n_vc;
                    int b = b1_0 + 3 * r, vc = tcu_vcol<N2>(pkt, v);
                    val = g(b + 0, vc + 0) + g(b + 1, vc + 1) + g(b + 2, vc + 2);
                } else {
                    int r = si - c1;
                    int b = b2_0 + 5 * r, qc = tcu_qcol<N2>(pkt, 0);
                    val = (g(b+0, qc+0) + g(b+1, qc+1) + g(b+2, qc+2) + g(b+3, qc+3) + g(b+4, qc+4)) * (Real)2
                        + g(b+1, qc+0) + g(b+0, qc+1);
                }
                sc_dst[(size_t)i * n_cg_sc + si] = val;
            }
        }
        if (cfg.dy1 > 0) {
            const int n_cg_vc = cfg.n_cg_vc;
            const int c0 = R0 * n_vc, c1 = c0 + R1 * n_sc, c2 = c1 + R1 * n_qd;
            for (int vi = lane; vi < n_cg_vc; vi += 32) {
                Real v0, v1, v2;
                if (vi < c0) {
                    int r = vi / n_vc, v = vi - r * n_vc, vc = tcu_vcol<N2>(pkt, v);
                    v0 = g(r, vc + 0); v1 = g(r, vc + 1); v2 = g(r, vc + 2);
                } else if (vi < c1) {
                    int t = vi - c0, r = t / n_sc, k = t - r * n_sc;
                    int b = b1_0 + 3 * r, sc = tcu_scol<N2>(pkt, k);
                    v0 = g(b + 0, sc); v1 = g(b + 1, sc); v2 = g(b + 2, sc);
                } else if (vi < c2) {
                    int r = vi - c1;
                    int b = b1_0 + 3 * r, qc = tcu_qcol<N2>(pkt, 0);
                    v0 = g(b+0, qc+0) + g(b+1, qc+2) + g(b+2, qc+3);
                    v1 = g(b+0, qc+2) + g(b+1, qc+1) + g(b+2, qc+4);
                    v2 = g(b+0, qc+3) + g(b+1, qc+4) - g(b+2, qc+0) - g(b+2, qc+1);
                } else {
                    int t = vi - c2, r = t / n_vc, v = t - r * n_vc;
                    int b = b2_0 + 5 * r, vc = tcu_vcol<N2>(pkt, v);
                    v0 = g(b+0, vc+0) + g(b+2, vc+1) + g(b+3, vc+2);
                    v1 = g(b+2, vc+0) + g(b+1, vc+1) + g(b+4, vc+2);
                    v2 = g(b+3, vc+0) + g(b+4, vc+1) - g(b+0, vc+2) - g(b+1, vc+2);
                }
                vc_dst[(size_t)(i * 3 + 0) * n_cg_vc + vi] = v0;
                vc_dst[(size_t)(i * 3 + 1) * n_cg_vc + vi] = v1;
                vc_dst[(size_t)(i * 3 + 2) * n_cg_vc + vi] = v2;
            }
        }
        if (cfg.dy2 > 0) {
            const int n_cg_qd = cfg.n_cg_qd;
            const int c0 = R0 * n_qd, c1 = c0 + R2 * n_sc, c2 = c1 + R1 * n_vc;
            const Real inv3 = (Real)(1.0 / 3.0);
            for (int qi = lane; qi < n_cg_qd; qi += 32) {
                Real q0, q1, q2, q3, q4;
                if (qi < c0) {
                    int r = qi, qc = tcu_qcol<N2>(pkt, 0);
                    q0 = g(r, qc+0); q1 = g(r, qc+1); q2 = g(r, qc+2); q3 = g(r, qc+3); q4 = g(r, qc+4);
                } else if (qi < c1) {
                    int t = qi - c0, r = t / n_sc, k = t - r * n_sc;
                    int b = b2_0 + 5 * r, sc = tcu_scol<N2>(pkt, k);
                    q0 = g(b+0, sc); q1 = g(b+1, sc); q2 = g(b+2, sc); q3 = g(b+3, sc); q4 = g(b+4, sc);
                } else if (qi < c2) {
                    int t = qi - c1, r = t / n_vc, v = t - r * n_vc;
                    int b = b1_0 + 3 * r, vc = tcu_vcol<N2>(pkt, v);
                    Real tr3 = (g(b+0, vc+0) + g(b+1, vc+1) + g(b+2, vc+2)) * inv3;
                    q0 = g(b+0, vc+0) - tr3;
                    q1 = g(b+1, vc+1) - tr3;
                    q2 = (g(b+0, vc+1) + g(b+1, vc+0)) * (Real)0.5;
                    q3 = (g(b+0, vc+2) + g(b+2, vc+0)) * (Real)0.5;
                    q4 = (g(b+1, vc+2) + g(b+2, vc+1)) * (Real)0.5;
                } else {
                    int r = qi - c2;
                    int b = b2_0 + 5 * r, qc = tcu_qcol<N2>(pkt, 0);
                    Real tr = (g(b+0, qc+0) + g(b+1, qc+1) + g(b+2, qc+2) + g(b+3, qc+3) + g(b+4, qc+4)) * (Real)2
                            + g(b+1, qc+0) + g(b+0, qc+1);
                    Real tr3 = tr * inv3;
                    q0 = g(b+0, qc+0) + g(b+2, qc+2) + g(b+3, qc+3) - tr3;
                    q1 = g(b+1, qc+1) + g(b+2, qc+2) + g(b+4, qc+4) - tr3;
                    q2 = (g(b+0, qc+2) + g(b+1, qc+2) + g(b+2, qc+0) + g(b+2, qc+1) + g(b+3, qc+4) + g(b+4, qc+3)) * (Real)0.5;
                    q3 = (g(b+2, qc+4) + g(b+4, qc+2) - g(b+1, qc+3) - g(b+3, qc+1)) * (Real)0.5;
                    q4 = (g(b+2, qc+3) + g(b+3, qc+2) - g(b+0, qc+4) - g(b+4, qc+0)) * (Real)0.5;
                }
                qd_dst[(size_t)(i * 5 + 0) * n_cg_qd + qi] = q0;
                qd_dst[(size_t)(i * 5 + 1) * n_cg_qd + qi] = q1;
                qd_dst[(size_t)(i * 5 + 2) * n_cg_qd + qi] = q2;
                qd_dst[(size_t)(i * 5 + 3) * n_cg_qd + qi] = q3;
                qd_dst[(size_t)(i * 5 + 4) * n_cg_qd + qi] = q4;
            }
        }
    };

    extract_pass(s_G2v, sc_out, vc_out, qd_out);
    if constexpr (DUAL) {
        extract_pass(s_G2d,
                     sc_out ? (sc_out + (size_t)N * cfg.n_cg_sc) : nullptr,
                     vc_out ? (vc_out + (size_t)(3 * N) * cfg.n_cg_vc) : nullptr,
                     qd_out ? (qd_out + (size_t)(5 * N) * cfg.n_cg_qd) : nullptr);
    }
}

// =============================================================================
// STAGE-2 CG SCATTER (Exact Linear Transpose of CG Extract: 0 SMEM, 0 Atomics, 0 B STACK!)
// =============================================================================
template <typename Real, int M2, int N2, bool DUAL>
__global__ void k_tcu_s2_cg_scatter(
    int N, TcuEdgeCfg cfg,
    const Real* __restrict__ dsc_in, const Real* __restrict__ dvc_in, const Real* __restrict__ dqd_in,
    Real* __restrict__ dG2_out)
{
    constexpr int R0   = TcuM2Traits<M2>::R0;
    constexpr int R1   = TcuM2Traits<M2>::R1;
    constexpr int R2   = TcuM2Traits<M2>::R2;
    constexpr int MN   = M2 * N2;
    constexpr int LOG_N2 = (N2 == 16) ? 4 : 3;

    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;
    const int i = warp_id;

    const int pkt = cfg.packet;
    const int n_sc = (N2 == 8) ? 2 : ((pkt == TCU_PKT_HEA_VEC) ? 1 : 5);
    const int n_vc = (N2 == 8) ? 2 : ((pkt == TCU_PKT_HEA_VEC) ? 5 : 2);
    const int n_qd = (N2 == 16 && pkt == TCU_PKT_MULTIPOLE) ? 1 : 0;
    const int n_cg_sc = cfg.n_cg_sc, n_cg_vc = cfg.n_cg_vc, n_cg_qd = cfg.n_cg_qd;
    const int dy0 = cfg.dy0, dy1 = cfg.dy1, dy2 = cfg.dy2;
    const Real inv3 = (Real)(1.0 / 3.0);

    auto eval_entry = [&](int m, int n, const Real* dsc, const Real* dvc, const Real* dqd) -> Real {
        // Classify row m -> (rtype, r, rc)
        int rtype, r, rc;
        if (m < R0) { rtype = 0; r = m; rc = 0; }
        else if (m < R0 + 3 * R1) { rtype = 1; int t = m - R0; r = t / 3; rc = t - r * 3; }
        else { rtype = 2; int t = m - R0 - 3 * R1; r = t / 5; rc = t - r * 5; }

        // Classify col n -> (ctype, ci, cc)
        int ctype, ci, cc;
        if constexpr (N2 == 8) {
            if (n < 2) { ctype = 0; ci = n; cc = 0; }
            else { ctype = 1; int t = n - 2; ci = t / 3; cc = t - ci * 3; }
        } else {
            if (pkt == TCU_PKT_HEA_VEC) {
                if (n == 0) { ctype = 0; ci = 0; cc = 0; }
                else { ctype = 1; int t = n - 1; ci = t / 3; cc = t - ci * 3; }
            } else {
                if (n < 4) { ctype = 0; ci = n; cc = 0; }
                else if (n == 15) { ctype = 0; ci = 4; cc = 0; }
                else if (n < 10) { ctype = 1; int t = n - 4; ci = t / 3; cc = t - ci * 3; }
                else { ctype = 2; ci = 0; cc = n - 10; }
            }
        }

        auto get_sc = [&](int si) -> Real { return dsc[(size_t)i * n_cg_sc + si]; };
        auto get_vc = [&](int vi, int d) -> Real { return dvc[(size_t)(i * 3 + d) * n_cg_vc + vi]; };
        auto get_qd = [&](int qi, int c) -> Real { return dqd[(size_t)(i * 5 + c) * n_cg_qd + qi]; };

        if (rtype == 0) {
            if (ctype == 0) return (dy0 > 0) ? get_sc(r * n_sc + ci) : (Real)0;
            if (ctype == 1) return (dy1 > 0) ? get_vc(r * n_vc + ci, cc) : (Real)0;
            return (dy2 > 0) ? get_qd(r * n_qd + ci, cc) : (Real)0;
        }
        if (rtype == 1) {
            if (ctype == 0) return (dy1 > 0) ? get_vc(R0 * n_vc + r * n_sc + ci, rc) : (Real)0;
            if (ctype == 1) {
                Real val = (Real)0;
                if (rc == cc) {
                    if (dy0 > 0) val += get_sc(R0 * n_sc + r * n_vc + ci);
                    if (dy2 > 0) {
                        int qi = R0 * n_qd + R2 * n_sc + r * n_vc + ci;
                        Real q0 = get_qd(qi, 0), q1 = get_qd(qi, 1);
                        Real t = -(q0 + q1) * inv3;
                        val += t + ((rc == 0) ? q0 : ((rc == 1) ? q1 : (Real)0));
                    }
                } else if (dy2 > 0) {
                    int qi = R0 * n_qd + R2 * n_sc + r * n_vc + ci;
                    int s = rc + cc; // (0,1)->1->c2; (0,2)->2->c3; (1,2)->3->c4
                    val = (Real)0.5 * get_qd(qi, s + 1);
                }
                return val;
            }
            // rtype==1, ctype==2
            if (dy1 <= 0) return (Real)0;
            int vi = R0 * n_vc + R1 * n_sc + r * n_qd + ci;
            if (rc == 0) return (cc == 0) ? get_vc(vi, 0) : ((cc == 2) ? get_vc(vi, 1) : ((cc == 3) ? get_vc(vi, 2) : (Real)0));
            if (rc == 1) return (cc == 2) ? get_vc(vi, 0) : ((cc == 1) ? get_vc(vi, 1) : ((cc == 4) ? get_vc(vi, 2) : (Real)0));
            return (cc == 3) ? get_vc(vi, 0) : ((cc == 4) ? get_vc(vi, 1) : ((cc == 0 || cc == 1) ? -get_vc(vi, 2) : (Real)0));
        }
        // rtype == 2
        if (ctype == 0) return (dy2 > 0) ? get_qd(R0 * n_qd + r * n_sc + ci, rc) : (Real)0;
        if (ctype == 1) {
            if (dy1 <= 0) return (Real)0;
            int vi = R0 * n_vc + R1 * n_sc + R1 * n_qd + r * n_vc + ci;
            if (cc == 0) return (rc == 0) ? get_vc(vi, 0) : ((rc == 2) ? get_vc(vi, 1) : ((rc == 3) ? get_vc(vi, 2) : (Real)0));
            if (cc == 1) return (rc == 2) ? get_vc(vi, 0) : ((rc == 1) ? get_vc(vi, 1) : ((rc == 4) ? get_vc(vi, 2) : (Real)0));
            return (rc == 3) ? get_vc(vi, 0) : ((rc == 4) ? get_vc(vi, 1) : ((rc == 0 || rc == 1) ? -get_vc(vi, 2) : (Real)0));
        }
        // rtype==2, ctype==2
        Real gs = (dy0 > 0) ? get_sc(R0 * n_sc + R1 * n_vc + r * n_qd + ci) : (Real)0;
        Real q0 = (Real)0, q1 = (Real)0, q2 = (Real)0, q3 = (Real)0, q4 = (Real)0;
        if (dy2 > 0) {
            int qi = R0 * n_qd + R2 * n_sc + R1 * n_vc + r * n_qd + ci;
            q0 = get_qd(qi, 0); q1 = get_qd(qi, 1); q2 = get_qd(qi, 2); q3 = get_qd(qi, 3); q4 = get_qd(qi, 4);
        }
        Real t = -(q0 + q1) * inv3;
        if (rc == cc) {
            Real base = (Real)2 * (gs + t);
            if (rc == 0 || rc == 3) return base + q0;
            if (rc == 1 || rc == 4) return base + q1;
            return base + q0 + q1; // rc == 2
        }
        if ((rc == 0 && cc == 1) || (rc == 1 && cc == 0)) return gs + t;
        if ((rc == 0 && cc == 2) || (rc == 1 && cc == 2) || (rc == 2 && cc == 0) ||
            (rc == 2 && cc == 1) || (rc == 3 && cc == 4) || (rc == 4 && cc == 3)) return (Real)0.5 * q2;
        if ((rc == 2 && cc == 4) || (rc == 4 && cc == 2)) return (Real)0.5 * q3;
        if ((rc == 1 && cc == 3) || (rc == 3 && cc == 1)) return (Real)(-0.5) * q3;
        if ((rc == 2 && cc == 3) || (rc == 3 && cc == 2)) return (Real)0.5 * q4;
        if ((rc == 0 && cc == 4) || (rc == 4 && cc == 0)) return (Real)(-0.5) * q4;
        return (Real)0;
    };

    const size_t stG2 = (size_t)N * MN;
    const Real* dsc_d = (DUAL && dsc_in) ? (dsc_in + (size_t)N * n_cg_sc) : nullptr;
    const Real* dvc_d = (DUAL && dvc_in) ? (dvc_in + (size_t)(3 * N) * n_cg_vc) : nullptr;
    const Real* dqd_d = (DUAL && dqd_in) ? (dqd_in + (size_t)(5 * N) * n_cg_qd) : nullptr;

    for (int idx = lane; idx < MN; idx += 32) {
        int m = idx >> LOG_N2;
        int n = idx & (N2 - 1);
        dG2_out[(size_t)i * MN + idx] = eval_entry(m, n, dsc_in, dvc_in, dqd_in);
        if constexpr (DUAL) {
            dG2_out[stG2 + (size_t)i * MN + idx] = eval_entry(m, n, dsc_d, dvc_d, dqd_d);
        }
    }
}

// =============================================================================
// STAGE-2 WARP-PER-ATOM EDGE BACKWARD (PRIMAL) & DUAL EDGE REVERSE (0 B STACK!)
// =============================================================================
template <typename Real, int M2, int N2>
__global__ void k_tcu_s2_edge_bwd_primal(
    int N, int E2, TcuEdgeCfg cfg,
    const int* __restrict__ row2, const int* __restrict__ col2, const int* __restrict__ spj2,
    const Real* __restrict__ dx2, const Real* __restrict__ dy2, const Real* __restrict__ dz2,
    const Real* __restrict__ ux2, const Real* __restrict__ uy2, const Real* __restrict__ uz2,
    const Real* __restrict__ invr2, const Real* __restrict__ B2, const Real* __restrict__ dB2,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ B_in, const Real* __restrict__ dG2_in,
    Real* __restrict__ dB_out, Real* __restrict__ F_atom, Real* __restrict__ vir_atom)
{
    constexpr int R0     = TcuM2Traits<M2>::R0;
    constexpr int R1     = TcuM2Traits<M2>::R1;
    constexpr int R2     = TcuM2Traits<M2>::R2;
    constexpr int RTOT   = TcuM2Traits<M2>::RTOT;
    constexpr int N2_STR = N2 + 1;
    constexpr int LOG_N2 = (N2 == 16) ? 4 : 3;

    extern __shared__ unsigned char smem_raw[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int n_warps     = blockDim.x >> 5;
    const int i           = blockIdx.x * n_warps + warp_in_cta;
    if (i >= N) return;

    Real* s_dG2 = reinterpret_cast<Real*>(smem_raw) + (size_t)warp_in_cta * (M2 * N2_STR);
    const Real* dg2_src = dG2_in + (size_t)i * (M2 * N2);
    for (int idx = lane; idx < M2 * N2; idx += 32) {
        int m = idx >> LOG_N2, n = idx & (N2 - 1);
        s_dG2[m * N2_STR + n] = dg2_src[idx];
    }
    __syncwarp();

    const int sp = atom_sp[i];
    const Real* Wrad2 = P + cfg.off.Wrad2;
    Real fx = (Real)0, fy = (Real)0, fz = (Real)0;
    Real vr[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = (Real)0;

    for (int e = row2[i] + lane; e < row2[i + 1]; e += 32) {
        int j = col2[e], spj = spj2[e];
        int p2 = (cfg.sp2 == 1) ? tcu_sym_pair(sp, spj) : (sp * cfg.n_sp + spj);
        const Real* wr = Wrad2 + (p2 * RTOT) * TCU_NB;
        const Real* bj = B_in + (size_t)j * N2;

        Real dbj[N2];
        #pragma unroll
        for (int n = 0; n < N2; ++n) dbj[n] = (Real)0;

        auto eval_phi_dphi = [&](int r_idx, Real& ph, Real& dph) {
            const Real* wr_r = wr + r_idx * TCU_NB;
            ph = (Real)0; dph = (Real)0;
            #pragma unroll
            for (int b = 0; b < TCU_NB; ++b) {
                Real w = wr_r[b];
                ph  += w * B2[(size_t)b * E2 + e];
                dph += w * dB2[(size_t)b * E2 + e];
            }
        };
        auto proc_row = [&](int m, Real Am) -> Real {
            const Real* g_row = s_dG2 + m * N2_STR;
            Real dAm = (Real)0;
            #pragma unroll
            for (int n = 0; n < N2; ++n) {
                Real g = g_row[n];
                dAm    += g * bj[n];
                dbj[n] += g * Am;
            }
            return dAm;
        };

        Real ux = ux2[e], uy = uy2[e], uz = uz2[e], invr = invr2[e];
        Real c_rad = (Real)0, gux = (Real)0, guy = (Real)0, guz = (Real)0;

        #pragma unroll 1
        for (int r = 0; r < R0; ++r) {
            Real ph, dph; eval_phi_dphi(r, ph, dph);
            c_rad += proc_row(r, ph) * dph;
        }
        #pragma unroll 1
        for (int r = 0; r < R1; ++r) {
            Real ph, dph; eval_phi_dphi(R0 + r, ph, dph);
            int b = R0 + 3 * r;
            Real ax = proc_row(b + 0, ph * ux);
            Real ay = proc_row(b + 1, ph * uy);
            Real az = proc_row(b + 2, ph * uz);
            c_rad += (ax*ux + ay*uy + az*uz) * dph;
            gux += ax * ph; guy += ay * ph; guz += az * ph;
        }
        if constexpr (R2 > 0) {
            const Real one3 = (Real)(1.0 / 3.0);
            Real qxx = ux*ux - one3, qyy = uy*uy - one3, qxy = ux*uy, qxz = ux*uz, qyz = uy*uz;
            #pragma unroll 1
            for (int r = 0; r < R2; ++r) {
                Real ph, dph; eval_phi_dphi(R0 + R1 + r, ph, dph);
                int b = R0 + 3 * R1 + 5 * r;
                Real d0 = proc_row(b + 0, ph * qxx);
                Real d1 = proc_row(b + 1, ph * qyy);
                Real d2 = proc_row(b + 2, ph * qxy);
                Real d3 = proc_row(b + 3, ph * qxz);
                Real d4 = proc_row(b + 4, ph * qyz);
                c_rad += (d0*qxx + d1*qyy + d2*qxy + d3*qxz + d4*qyz) * dph;
                gux += ph * ((Real)2*d0*ux + d2*uy + d3*uz);
                guy += ph * ((Real)2*d1*uy + d2*ux + d4*uz);
                guz += ph * (d3*ux + d4*uy);
            }
        }
        Real gdot = gux*ux + guy*uy + guz*uz;
        Real gx = c_rad * ux + invr * (gux - gdot * ux);
        Real gy = c_rad * uy + invr * (guy - gdot * uy);
        Real gz = c_rad * uz + invr * (guz - gdot * uz);
        fx += gx; fy += gy; fz += gz;
        atomicAdd(&F_atom[3 * j + 0], -gx);
        atomicAdd(&F_atom[3 * j + 1], -gy);
        atomicAdd(&F_atom[3 * j + 2], -gz);
        Real dx = dx2[e], dy = dy2[e], dz = dz2[e];
        vr[0] += gx*dx; vr[1] += gx*dy; vr[2] += gx*dz;
        vr[3] += gy*dx; vr[4] += gy*dy; vr[5] += gy*dz;
        vr[6] += gz*dx; vr[7] += gz*dy; vr[8] += gz*dz;

        Real* dbj_dst = dB_out + (size_t)j * N2;
        #pragma unroll
        for (int n = 0; n < N2; ++n) {
            if (dbj[n] != (Real)0) atomicAdd(&dbj_dst[n], dbj[n]);
        }
    }

    fx = tcu_warp_sum(fx); fy = tcu_warp_sum(fy); fz = tcu_warp_sum(fz);
    #pragma unroll
    for (int k = 0; k < 9; ++k) vr[k] = tcu_warp_sum(vr[k]);
    if (lane == 0) {
        if (fx != (Real)0) atomicAdd(&F_atom[3 * i + 0], fx);
        if (fy != (Real)0) atomicAdd(&F_atom[3 * i + 1], fy);
        if (fz != (Real)0) atomicAdd(&F_atom[3 * i + 2], fz);
        #pragma unroll
        for (int k = 0; k < 9; ++k) vir_atom[9 * i + k] += vr[k];
    }
}

// Dual Stage-2 Edge Reverse -> aB_j + CTA-SMEM g_Wrad2 (1 warp/atom, 0 B STACK!)
template <typename Real, int M2, int N2>
__global__ void k_tcu_s2_dual_edge_rev(
    int N, int E2, TcuEdgeCfg cfg,
    const int* __restrict__ row2, const int* __restrict__ col2, const int* __restrict__ spj2,
    const Real* __restrict__ ux2, const Real* __restrict__ uy2, const Real* __restrict__ uz2,
    const Real* __restrict__ B2, const Real* __restrict__ dB2,
    const Real* __restrict__ tux2, const Real* __restrict__ tuy2, const Real* __restrict__ tuz2,
    const Real* __restrict__ dr_tan2,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ B_d_in, const Real* __restrict__ aG2_in,
    Real* __restrict__ aB_d_out, Real* __restrict__ Gout)
{
    constexpr int R0     = TcuM2Traits<M2>::R0;
    constexpr int R1     = TcuM2Traits<M2>::R1;
    constexpr int R2     = TcuM2Traits<M2>::R2;
    constexpr int RTOT   = TcuM2Traits<M2>::RTOT;
    constexpr int N2_STR = N2 + 1;
    constexpr int LOG_N2 = (N2 == 16) ? 4 : 3;

    extern __shared__ unsigned char smem_raw[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int n_warps     = blockDim.x >> 5;
    const int n_w2        = cfg.n_p2_pairs * RTOT * TCU_NB;

    Real* sm_r    = reinterpret_cast<Real*>(smem_raw);
    Real* s_aG2v  = sm_r + (size_t)warp_in_cta * (2 * M2 * N2_STR);
    Real* s_aG2d  = s_aG2v + M2 * N2_STR;
    Real* s_gW2   = sm_r + (size_t)n_warps * (2 * M2 * N2_STR);

    for (int t = threadIdx.x; t < n_w2; t += blockDim.x) s_gW2[t] = (Real)0;
    __syncthreads();

    const int i = blockIdx.x * n_warps + warp_in_cta;
    if (i < N) {
        const size_t stG2 = (size_t)N * (M2 * N2);
        const size_t stB  = (size_t)N * N2;
        const Real* ag2v_src = aG2_in + (size_t)i * (M2 * N2);
        const Real* ag2d_src = aG2_in + stG2 + (size_t)i * (M2 * N2);
        for (int idx = lane; idx < M2 * N2; idx += 32) {
            int m = idx >> LOG_N2, n = idx & (N2 - 1);
            s_aG2v[m * N2_STR + n] = ag2v_src[idx];
            s_aG2d[m * N2_STR + n] = ag2d_src[idx];
        }
        __syncwarp();

        const int sp = atom_sp[i];
        const Real* Wrad2 = P + cfg.off.Wrad2;

        for (int e = row2[i] + lane; e < row2[i + 1]; e += 32) {
            int j = col2[e], spj = spj2[e];
            int p2 = (cfg.sp2 == 1) ? tcu_sym_pair(sp, spj) : (sp * cfg.n_sp + spj);
            const Real* wr = Wrad2 + (p2 * RTOT) * TCU_NB;
            const Real* bjv = B_d_in + (size_t)j * N2;
            const Real* bjd = B_d_in + stB + (size_t)j * N2;
            Real drt = dr_tan2[e];
            Dual<Real> ux(ux2[e], tux2[e]), uy(uy2[e], tuy2[e]), uz(uz2[e], tuz2[e]);

            Real abjv[N2], abjd[N2];
            #pragma unroll
            for (int n = 0; n < N2; ++n) { abjv[n] = (Real)0; abjd[n] = (Real)0; }

            auto eval_phi_dual = [&](int r_idx) -> Dual<Real> {
                const Real* wr_r = wr + r_idx * TCU_NB;
                Real pv = (Real)0, pd = (Real)0;
                #pragma unroll 4
                for (int b = 0; b < TCU_NB; ++b) {
                    Real w = wr_r[b];
                    pv += w * B2[(size_t)b * E2 + e];
                    pd += w * dB2[(size_t)b * E2 + e];
                }
                return Dual<Real>(pv, pd * drt);
            };
            auto proc_comp = [&](int m, const Dual<Real>& phi_r, const Dual<Real>& ang_d, RevAdj<Real>& aphi_r) {
                Dual<Real> Am = phi_r * ang_d;
                const Real* gv_row = s_aG2v + m * N2_STR;
                const Real* gd_row = s_aG2d + m * N2_STR;
                Real aAv = (Real)0, aAd = (Real)0;
                #pragma unroll
                for (int n = 0; n < N2; ++n) {
                    Real gv = gv_row[n], gd = gd_row[n];
                    Real bv = bjv[n], bd = bjd[n];
                    abjv[n] += gv * Am.v + gd * Am.d;
                    abjd[n] += gd * Am.v;
                    aAv     += gv * bv + gd * bd;
                    aAd     += gd * bv;
                }
                aphi_r.bv += aAv * ang_d.v + aAd * ang_d.d;
                aphi_r.bd += aAd * ang_d.v;
            };
            auto flush_wr = [&](int r_idx, const RevAdj<Real>& aphi_r) {
                Real* dst = s_gW2 + (p2 * RTOT + r_idx) * TCU_NB;
                Real bv = aphi_r.bv, bd = aphi_r.bd * drt;
                #pragma unroll 4
                for (int b = 0; b < TCU_NB; ++b) {
                    Real gw = bv * B2[(size_t)b * E2 + e] + bd * dB2[(size_t)b * E2 + e];
                    if (gw != (Real)0) atomicAdd(&dst[b], gw);
                }
            };

            #pragma unroll 1
            for (int r = 0; r < R0; ++r) {
                Dual<Real> phi_r = eval_phi_dual(r);
                RevAdj<Real> aphi_r;
                proc_comp(r, phi_r, Dual<Real>((Real)1, (Real)0), aphi_r);
                flush_wr(r, aphi_r);
            }
            #pragma unroll 1
            for (int r = 0; r < R1; ++r) {
                Dual<Real> phi_r = eval_phi_dual(R0 + r);
                RevAdj<Real> aphi_r;
                int b = R0 + 3 * r;
                proc_comp(b + 0, phi_r, ux, aphi_r);
                proc_comp(b + 1, phi_r, uy, aphi_r);
                proc_comp(b + 2, phi_r, uz, aphi_r);
                flush_wr(R0 + r, aphi_r);
            }
            if constexpr (R2 > 0) {
                const Dual<Real> one3((Real)(1.0 / 3.0), (Real)0);
                #pragma unroll 1
                for (int r = 0; r < R2; ++r) {
                    Dual<Real> phi_r = eval_phi_dual(R0 + R1 + r);
                    RevAdj<Real> aphi_r;
                    int b = R0 + 3 * R1 + 5 * r;
                    proc_comp(b + 0, phi_r, ux * ux - one3, aphi_r);
                    proc_comp(b + 1, phi_r, uy * uy - one3, aphi_r);
                    proc_comp(b + 2, phi_r, ux * uy,        aphi_r);
                    proc_comp(b + 3, phi_r, ux * uz,        aphi_r);
                    proc_comp(b + 4, phi_r, uy * uz,        aphi_r);
                    flush_wr(R0 + R1 + r, aphi_r);
                }
            }

            Real* abjv_dst = aB_d_out + (size_t)j * N2;
            Real* abjd_dst = aB_d_out + stB + (size_t)j * N2;
            #pragma unroll
            for (int n = 0; n < N2; ++n) {
                if (abjv[n] != (Real)0) atomicAdd(&abjv_dst[n], abjv[n]);
                if (abjd[n] != (Real)0) atomicAdd(&abjd_dst[n], abjd[n]);
            }
        }
    }

    __syncthreads();
    Real* g_wr = Gout + cfg.off.Wrad2;
    for (int t = threadIdx.x; t < n_w2; t += blockDim.x) {
        Real v = s_gW2[t];
        if (v != (Real)0) atomicAdd(&g_wr[t], v);
    }
}

// =============================================================================
// STAGE-2 ATOM INVARIANT, HEAD, AND BIAS-GRAD KERNELS (0 B STACK!)
// =============================================================================
template <typename Real, bool DUAL>
__global__ void k_tcu_s2_inv_fwd(
    int N, TcuModelConfig cfg,
    const Real* __restrict__ Y0, const Real* __restrict__ Y1, const Real* __restrict__ Y2,
    const Real* __restrict__ B_in, const Real* __restrict__ H1_in,
    Real* __restrict__ s2_x_out, Real* __restrict__ in2_raw_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int dy0 = cfg.dy0, dy1 = cfg.dy1, dy2 = cfg.dy2;
    const int n2 = cfg.n2, h1 = cfg.h1;
    const int h1_off = cfg.h1_skip ? h1 : 0;
    const int s2_mlp_in = cfg.s2_mlp_in;
    const size_t stY0 = (size_t)N * dy0;
    const size_t stY1 = (size_t)(3 * N) * dy1;
    const size_t stY2 = (size_t)(5 * N) * dy2;
    const size_t stB  = (size_t)N * n2;
    const size_t stH1 = (size_t)N * h1;
    const size_t stX  = (size_t)N * s2_mlp_in;

    // Copy H1 into s2_x[:, 0..h1-1] if h1_skip
    if (cfg.h1_skip) {
        for (int h = 0; h < h1; ++h) {
            size_t src = (size_t)i * h1 + h;
            size_t dst = (size_t)i * s2_mlp_in + h;
            s2_x_out[dst] = H1_in[src];
            if constexpr (DUAL) s2_x_out[stX + dst] = H1_in[stH1 + src];
        }
    }

    int p = 0;
    auto emit_r = [&](Real raw) {
        if (in2_raw_out) in2_raw_out[(size_t)i * TCU_S2_IN_MAX + p] = raw;
        s2_x_out[(size_t)i * s2_mlp_in + h1_off + p] = (raw - (Real)cfg.mu2[p]) * (Real)cfg.istd2[p];
        ++p;
    };
    auto emit_d = [&](const Dual<Real>& raw) {
        Real istd = (Real)cfg.istd2[p];
        size_t o = (size_t)i * s2_mlp_in + h1_off + p;
        s2_x_out[o]       = (raw.v - (Real)cfg.mu2[p]) * istd;
        s2_x_out[stX + o] = raw.d * istd;
        ++p;
    };

    auto load_ye_r = [&](int a, Real out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) out[d] = Y1[(size_t)(i * 3 + d) * dy1 + a];
    };
    auto load_ye_d = [&](int a, Dual<Real> out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)(i * 3 + d) * dy1 + a;
            out[d] = Dual<Real>(Y1[o], Y1[stY1 + o]);
        }
    };
    auto load_bv_r = [&](int off, Real out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) out[d] = B_in[(size_t)i * n2 + off + d];
    };
    auto load_bv_d = [&](int off, Dual<Real> out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)i * n2 + off + d;
            out[d] = Dual<Real>(B_in[o], B_in[stB + o]);
        }
    };

    if (cfg.packet == TCU_PKT_HEA_VEC) {
        if constexpr (!DUAL) emit_r(B_in[(size_t)i * n2 + 0]);
        else                 emit_d(Dual<Real>(B_in[(size_t)i * n2 + 0], B_in[stB + (size_t)i * n2 + 0]));
        for (int a = 0; a < 5; ++a)
            for (int b = a; b < 5; ++b) {
                if constexpr (!DUAL) {
                    Real va[3], vb[3]; load_ye_r(a, va); load_ye_r(b, vb);
                    emit_r(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                } else {
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_ye_d(b, vb);
                    emit_d(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                }
            }
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 5; ++b) {
                if constexpr (!DUAL) {
                    Real va[3], vb[3]; load_ye_r(a, va); load_bv_r(1 + 3 * b, vb);
                    emit_r(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                } else {
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_bv_d(1 + 3 * b, vb);
                    emit_d(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                }
            }
    } else if (n2 == 8) {
        if constexpr (!DUAL) {
            emit_r(Y0[(size_t)i * dy0 + 0]);
            emit_r(B_in[(size_t)i * n2 + 0]);
            emit_r(B_in[(size_t)i * n2 + 1]);
        } else {
            emit_d(Dual<Real>(Y0[(size_t)i * dy0 + 0], Y0[stY0 + (size_t)i * dy0 + 0]));
            emit_d(Dual<Real>(B_in[(size_t)i * n2 + 0], B_in[stB + (size_t)i * n2 + 0]));
            emit_d(Dual<Real>(B_in[(size_t)i * n2 + 1], B_in[stB + (size_t)i * n2 + 1]));
        }
        for (int a = 0; a < 2; ++a)
            for (int b = a; b < 2; ++b) {
                if constexpr (!DUAL) {
                    Real va[3], vb[3]; load_ye_r(a, va); load_ye_r(b, vb);
                    emit_r(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                } else {
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_ye_d(b, vb);
                    emit_d(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                }
            }
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                if constexpr (!DUAL) {
                    Real va[3], vb[3]; load_ye_r(a, va); load_bv_r(2 + 3 * b, vb);
                    emit_r(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                } else {
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_bv_d(2 + 3 * b, vb);
                    emit_d(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                }
            }
        for (int a = 0; a < 2; ++a)
            for (int b = a; b < 2; ++b) {
                if constexpr (!DUAL) {
                    Real va[3], vb[3]; load_bv_r(2 + 3 * a, va); load_bv_r(2 + 3 * b, vb);
                    emit_r(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                } else {
                    Dual<Real> va[3], vb[3]; load_bv_d(2 + 3 * a, va); load_bv_d(2 + 3 * b, vb);
                    emit_d(va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]);
                }
            }
    } else {
        // Multipole N2=16 (35 invariants)
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            size_t o = (size_t)i * dy0 + a;
            if constexpr (!DUAL) emit_r(Y0[o]);
            else                 emit_d(Dual<Real>(Y0[o], Y0[stY0 + o]));
        }
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            size_t o = (size_t)i * n2 + a;
            if constexpr (!DUAL) emit_r(B_in[o]);
            else                 emit_d(Dual<Real>(B_in[o], B_in[stB + o]));
        }
        if constexpr (!DUAL) {
            Real ye0[3], ye1[3], bp0[3], bp1[3], yt[5], bq[5];
            load_ye_r(0, ye0); load_ye_r(1, ye1);
            load_bv_r(4, bp0); load_bv_r(7, bp1);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                yt[c] = Y2[(size_t)(i * 5 + c) * dy2 + 0];
                bq[c] = B_in[(size_t)i * n2 + 10 + c];
            }
            auto dot3 = [](const Real a[3], const Real b[3]) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
            emit_r(dot3(ye0, ye0)); emit_r(dot3(ye0, ye1)); emit_r(dot3(ye1, ye1));
            emit_r(dot3(ye0, bp0)); emit_r(dot3(ye0, bp1)); emit_r(dot3(ye1, bp0)); emit_r(dot3(ye1, bp1));
            emit_r(q_frob_primal(yt, yt)); emit_r(q_frob_primal(yt, bq));
            emit_r(vQv_primal(ye0, yt, ye0)); emit_r(vQv_primal(ye0, yt, ye1)); emit_r(vQv_primal(ye1, yt, ye1));
            emit_r(vQv_primal(bp0, yt, bp0)); emit_r(vQv_primal(bp0, yt, bp1)); emit_r(vQv_primal(bp1, yt, bp1));
            emit_r(vQv_primal(ye0, yt, bp0)); emit_r(vQv_primal(ye0, yt, bp1));
            emit_r(vQv_primal(ye1, yt, bp0)); emit_r(vQv_primal(ye1, yt, bp1));
            emit_r(vQv_primal(ye0, bq, ye0)); emit_r(vQv_primal(ye0, bq, ye1)); emit_r(vQv_primal(ye1, bq, ye1));
            emit_r(vQv_primal(ye0, bq, bp0)); emit_r(vQv_primal(ye0, bq, bp1));
            emit_r(vQv_primal(ye1, bq, bp0)); emit_r(vQv_primal(ye1, bq, bp1));
            emit_r(trQ3_primal(yt));
        } else {
            Dual<Real> ye0[3], ye1[3], bp0[3], bp1[3], yt[5], bq[5];
            load_ye_d(0, ye0); load_ye_d(1, ye1);
            load_bv_d(4, bp0); load_bv_d(7, bp1);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                size_t oy = (size_t)(i * 5 + c) * dy2 + 0;
                size_t ob = (size_t)i * n2 + 10 + c;
                yt[c] = Dual<Real>(Y2[oy], Y2[stY2 + oy]);
                bq[c] = Dual<Real>(B_in[ob], B_in[stB + ob]);
            }
            auto dot3 = [](const Dual<Real> a[3], const Dual<Real> b[3]) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
            emit_d(dot3(ye0, ye0)); emit_d(dot3(ye0, ye1)); emit_d(dot3(ye1, ye1));
            emit_d(dot3(ye0, bp0)); emit_d(dot3(ye0, bp1)); emit_d(dot3(ye1, bp0)); emit_d(dot3(ye1, bp1));
            emit_d(q_frob_dual(yt, yt)); emit_d(q_frob_dual(yt, bq));
            emit_d(vQv_dual(ye0, yt, ye0)); emit_d(vQv_dual(ye0, yt, ye1)); emit_d(vQv_dual(ye1, yt, ye1));
            emit_d(vQv_dual(bp0, yt, bp0)); emit_d(vQv_dual(bp0, yt, bp1)); emit_d(vQv_dual(bp1, yt, bp1));
            emit_d(vQv_dual(ye0, yt, bp0)); emit_d(vQv_dual(ye0, yt, bp1));
            emit_d(vQv_dual(ye1, yt, bp0)); emit_d(vQv_dual(ye1, yt, bp1));
            emit_d(vQv_dual(ye0, bq, ye0)); emit_d(vQv_dual(ye0, bq, ye1)); emit_d(vQv_dual(ye1, bq, ye1));
            emit_d(vQv_dual(ye0, bq, bp0)); emit_d(vQv_dual(ye0, bq, bp1));
            emit_d(vQv_dual(ye1, bq, bp0)); emit_d(vQv_dual(ye1, bq, bp1));
            emit_d(trQ3_dual(yt));
        }
    }
}

// Stage-2 Invariants Backward -> writes dY0, dY1, dY2, dB_out (self term, initializes dB_out; 0 B STACK!)
template <typename Real, bool DUAL>
__global__ void k_tcu_s2_inv_bwd(
    int N, TcuModelConfig cfg,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ Y1, const Real* __restrict__ Y2, const Real* __restrict__ B_in,
    const Real* __restrict__ ds2_x,
    const Real* __restrict__ sw_or_aE2_v, const Real* __restrict__ aE2_d,
    Real* __restrict__ dY0, Real* __restrict__ dY1, Real* __restrict__ dY2, Real* __restrict__ dB_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int sp = atom_sp[i];
    const int dy0 = cfg.dy0, dy1 = cfg.dy1, dy2 = cfg.dy2;
    const int n2 = cfg.n2, s2_in = cfg.s2_in;
    const int h1_off = cfg.h1_skip ? cfg.h1 : 0;
    const int s2_mlp_in = cfg.s2_mlp_in;
    const size_t stY0 = (size_t)N * dy0;
    const size_t stY1 = (size_t)(3 * N) * dy1;
    const size_t stY2 = (size_t)(5 * N) * dy2;
    const size_t stB  = (size_t)N * n2;
    const size_t stX  = (size_t)N * s2_mlp_in;

    const Real* u2 = cfg.l2_skip ? (P + cfg.off.u2lin + sp * s2_in) : nullptr;
    const Real sc_v = (!DUAL) ? (sw_or_aE2_v[i] * (Real)cfg.scale) : sw_or_aE2_v[i];
    const Real sc_d = DUAL ? aE2_d[i] : (Real)0;

    // Zero outputs for atom i
    for (int a = 0; a < dy0; ++a) {
        size_t o = (size_t)i * dy0 + a;
        dY0[o] = (Real)0; if constexpr (DUAL) dY0[stY0 + o] = (Real)0;
    }
    for (int d = 0; d < 3; ++d)
        for (int a = 0; a < dy1; ++a) {
            size_t o = (size_t)(i * 3 + d) * dy1 + a;
            dY1[o] = (Real)0; if constexpr (DUAL) dY1[stY1 + o] = (Real)0;
        }
    for (int c = 0; c < 5; ++c)
        for (int a = 0; a < dy2; ++a) {
            size_t o = (size_t)(i * 5 + c) * dy2 + a;
            dY2[o] = (Real)0; if constexpr (DUAL) dY2[stY2 + o] = (Real)0;
        }
    for (int n = 0; n < n2; ++n) {
        size_t o = (size_t)i * n2 + n;
        dB_out[o] = (Real)0; if constexpr (DUAL) dB_out[stB + o] = (Real)0;
    }

    int p = 0;
    auto next_r = [&]() -> Real {
        Real acc = ds2_x[(size_t)i * s2_mlp_in + h1_off + p];
        if (u2) acc += sc_v * u2[p];
        Real g = acc * (Real)cfg.istd2[p];
        ++p;
        return g;
    };
    auto next_a = [&]() -> RevAdj<Real> {
        size_t o = (size_t)i * s2_mlp_in + h1_off + p;
        Real av = ds2_x[o], ad = ds2_x[stX + o];
        if (u2) { Real u = u2[p]; av += sc_v * u; ad += sc_d * u; }
        Real istd = (Real)cfg.istd2[p];
        ++p;
        return RevAdj<Real>(av * istd, ad * istd);
    };

    auto load_ye_r = [&](int a, Real out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) out[d] = Y1[(size_t)(i * 3 + d) * dy1 + a];
    };
    auto load_ye_d = [&](int a, Dual<Real> out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)(i * 3 + d) * dy1 + a;
            out[d] = Dual<Real>(Y1[o], Y1[stY1 + o]);
        }
    };
    auto add_dye_r = [&](int a, const Real dv[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) dY1[(size_t)(i * 3 + d) * dy1 + a] += dv[d];
    };
    auto add_dye_a = [&](int a, const RevAdj<Real> av[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)(i * 3 + d) * dy1 + a;
            dY1[o] += av[d].bv; dY1[stY1 + o] += av[d].bd;
        }
    };
    auto load_bv_r = [&](int off, Real out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) out[d] = B_in[(size_t)i * n2 + off + d];
    };
    auto load_bv_d = [&](int off, Dual<Real> out[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)i * n2 + off + d;
            out[d] = Dual<Real>(B_in[o], B_in[stB + o]);
        }
    };
    auto add_dbv_r = [&](int off, const Real dv[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) dB_out[(size_t)i * n2 + off + d] += dv[d];
    };
    auto add_dbv_a = [&](int off, const RevAdj<Real> av[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            size_t o = (size_t)i * n2 + off + d;
            dB_out[o] += av[d].bv; dB_out[stB + o] += av[d].bd;
        }
    };

    if (cfg.packet == TCU_PKT_HEA_VEC) {
        if constexpr (!DUAL) dB_out[(size_t)i * n2 + 0] = next_r();
        else { RevAdj<Real> ag = next_a(); dB_out[(size_t)i * n2 + 0] = ag.bv; dB_out[stB + (size_t)i * n2 + 0] = ag.bd; }
        for (int a = 0; a < 5; ++a)
            for (int b = a; b < 5; ++b) {
                if constexpr (!DUAL) {
                    Real g = next_r();
                    Real va[3], vb[3]; load_ye_r(a, va); load_ye_r(b, vb);
                    Real da[3] = {g*vb[0], g*vb[1], g*vb[2]}, db[3] = {g*va[0], g*va[1], g*va[2]};
                    add_dye_r(a, da); add_dye_r(b, db);
                } else {
                    RevAdj<Real> ag = next_a();
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_ye_d(b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) adj_mul(va[d], vb[d], aa[d], ab[d], ag);
                    add_dye_a(a, aa); add_dye_a(b, ab);
                }
            }
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 5; ++b) {
                if constexpr (!DUAL) {
                    Real g = next_r();
                    Real va[3], vb[3]; load_ye_r(a, va); load_bv_r(1 + 3 * b, vb);
                    Real da[3] = {g*vb[0], g*vb[1], g*vb[2]}, db[3] = {g*va[0], g*va[1], g*va[2]};
                    add_dye_r(a, da); add_dbv_r(1 + 3 * b, db);
                } else {
                    RevAdj<Real> ag = next_a();
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_bv_d(1 + 3 * b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) adj_mul(va[d], vb[d], aa[d], ab[d], ag);
                    add_dye_a(a, aa); add_dbv_a(1 + 3 * b, ab);
                }
            }
    } else if (n2 == 8) {
        if constexpr (!DUAL) {
            dY0[(size_t)i * dy0 + 0] = next_r();
            dB_out[(size_t)i * n2 + 0] = next_r();
            dB_out[(size_t)i * n2 + 1] = next_r();
        } else {
            RevAdj<Real> g0 = next_a(), g1 = next_a(), g2 = next_a();
            dY0[(size_t)i * dy0 + 0] = g0.bv; dY0[stY0 + (size_t)i * dy0 + 0] = g0.bd;
            dB_out[(size_t)i * n2 + 0] = g1.bv; dB_out[stB + (size_t)i * n2 + 0] = g1.bd;
            dB_out[(size_t)i * n2 + 1] = g2.bv; dB_out[stB + (size_t)i * n2 + 1] = g2.bd;
        }
        for (int a = 0; a < 2; ++a)
            for (int b = a; b < 2; ++b) {
                if constexpr (!DUAL) {
                    Real g = next_r();
                    Real va[3], vb[3]; load_ye_r(a, va); load_ye_r(b, vb);
                    Real da[3] = {g*vb[0], g*vb[1], g*vb[2]}, db[3] = {g*va[0], g*va[1], g*va[2]};
                    add_dye_r(a, da); add_dye_r(b, db);
                } else {
                    RevAdj<Real> ag = next_a();
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_ye_d(b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) adj_mul(va[d], vb[d], aa[d], ab[d], ag);
                    add_dye_a(a, aa); add_dye_a(b, ab);
                }
            }
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                if constexpr (!DUAL) {
                    Real g = next_r();
                    Real va[3], vb[3]; load_ye_r(a, va); load_bv_r(2 + 3 * b, vb);
                    Real da[3] = {g*vb[0], g*vb[1], g*vb[2]}, db[3] = {g*va[0], g*va[1], g*va[2]};
                    add_dye_r(a, da); add_dbv_r(2 + 3 * b, db);
                } else {
                    RevAdj<Real> ag = next_a();
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_bv_d(2 + 3 * b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) adj_mul(va[d], vb[d], aa[d], ab[d], ag);
                    add_dye_a(a, aa); add_dbv_a(2 + 3 * b, ab);
                }
            }
        for (int a = 0; a < 2; ++a)
            for (int b = a; b < 2; ++b) {
                if constexpr (!DUAL) {
                    Real g = next_r();
                    Real va[3], vb[3]; load_bv_r(2 + 3 * a, va); load_bv_r(2 + 3 * b, vb);
                    Real da[3] = {g*vb[0], g*vb[1], g*vb[2]}, db[3] = {g*va[0], g*va[1], g*va[2]};
                    add_dbv_r(2 + 3 * a, da); add_dbv_r(2 + 3 * b, db);
                } else {
                    RevAdj<Real> ag = next_a();
                    Dual<Real> va[3], vb[3]; load_bv_d(2 + 3 * a, va); load_bv_d(2 + 3 * b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) adj_mul(va[d], vb[d], aa[d], ab[d], ag);
                    add_dbv_a(2 + 3 * a, aa); add_dbv_a(2 + 3 * b, ab);
                }
            }
    } else {
        // Multipole N2=16 (35 invariants)
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            size_t o = (size_t)i * dy0 + a;
            if constexpr (!DUAL) dY0[o] = next_r();
            else { RevAdj<Real> ag = next_a(); dY0[o] = ag.bv; dY0[stY0 + o] = ag.bd; }
        }
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            size_t o = (size_t)i * n2 + a;
            if constexpr (!DUAL) dB_out[o] = next_r();
            else { RevAdj<Real> ag = next_a(); dB_out[o] = ag.bv; dB_out[stB + o] = ag.bd; }
        }
        if constexpr (!DUAL) {
            Real ye0[3], ye1[3], bp0[3], bp1[3], yt[5], bq[5];
            Real dye0[3] = {}, dye1[3] = {}, dbp0[3] = {}, dbp1[3] = {}, dyt[5] = {}, dbq[5] = {};
            load_ye_r(0, ye0); load_ye_r(1, ye1); load_bv_r(4, bp0); load_bv_r(7, bp1);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                yt[c] = Y2[(size_t)(i * 5 + c) * dy2 + 0];
                bq[c] = B_in[(size_t)i * n2 + 10 + c];
            }
            auto bwd_dot = [](Real g, const Real a[3], const Real b[3], Real da[3], Real db[3]) {
                #pragma unroll
                for (int d = 0; d < 3; ++d) { da[d] += g * b[d]; db[d] += g * a[d]; }
            };
            bwd_dot(next_r(), ye0, ye0, dye0, dye0); bwd_dot(next_r(), ye0, ye1, dye0, dye1); bwd_dot(next_r(), ye1, ye1, dye1, dye1);
            bwd_dot(next_r(), ye0, bp0, dye0, dbp0); bwd_dot(next_r(), ye0, bp1, dye0, dbp1);
            bwd_dot(next_r(), ye1, bp0, dye1, dbp0); bwd_dot(next_r(), ye1, bp1, dye1, dbp1);
            q_frob_bwd_primal(next_r(), yt, yt, dyt, dyt);
            q_frob_bwd_primal(next_r(), yt, bq, dyt, dbq);
            vQv_bwd_primal(next_r(), ye0, yt, ye0, dye0, dyt, dye0);
            vQv_bwd_primal(next_r(), ye0, yt, ye1, dye0, dyt, dye1);
            vQv_bwd_primal(next_r(), ye1, yt, ye1, dye1, dyt, dye1);
            vQv_bwd_primal(next_r(), bp0, yt, bp0, dbp0, dyt, dbp0);
            vQv_bwd_primal(next_r(), bp0, yt, bp1, dbp0, dyt, dbp1);
            vQv_bwd_primal(next_r(), bp1, yt, bp1, dbp1, dyt, dbp1);
            vQv_bwd_primal(next_r(), ye0, yt, bp0, dye0, dyt, dbp0);
            vQv_bwd_primal(next_r(), ye0, yt, bp1, dye0, dyt, dbp1);
            vQv_bwd_primal(next_r(), ye1, yt, bp0, dye1, dyt, dbp0);
            vQv_bwd_primal(next_r(), ye1, yt, bp1, dye1, dyt, dbp1);
            vQv_bwd_primal(next_r(), ye0, bq, ye0, dye0, dbq, dye0);
            vQv_bwd_primal(next_r(), ye0, bq, ye1, dye0, dbq, dye1);
            vQv_bwd_primal(next_r(), ye1, bq, ye1, dye1, dbq, dye1);
            vQv_bwd_primal(next_r(), ye0, bq, bp0, dye0, dbq, dbp0);
            vQv_bwd_primal(next_r(), ye0, bq, bp1, dye0, dbq, dbp1);
            vQv_bwd_primal(next_r(), ye1, bq, bp0, dye1, dbq, dbp0);
            vQv_bwd_primal(next_r(), ye1, bq, bp1, dye1, dbq, dbp1);
            trQ3_bwd_primal(next_r(), yt, dyt);

            add_dye_r(0, dye0); add_dye_r(1, dye1);
            add_dbv_r(4, dbp0); add_dbv_r(7, dbp1);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                dY2[(size_t)(i * 5 + c) * dy2 + 0] = dyt[c];
                dB_out[(size_t)i * n2 + 10 + c]    = dbq[c];
            }
        } else {
            Dual<Real> yt[5], bq[5];
            RevAdj<Real> ayt[5], abq[5];
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                size_t oy = (size_t)(i * 5 + c) * dy2 + 0;
                size_t ob = (size_t)i * n2 + 10 + c;
                yt[c] = Dual<Real>(Y2[oy], Y2[stY2 + oy]);
                bq[c] = Dual<Real>(B_in[ob], B_in[stB + ob]);
            }
            #pragma unroll 1
            for (int a = 0; a < 2; ++a)
                #pragma unroll 1
                for (int b = a; b < 2; ++b) {
                    RevAdj<Real> ag = next_a();
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_ye_d(b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) adj_mul(va[d], vb[d], aa[d], ab[d], ag);
                    add_dye_a(a, aa); add_dye_a(b, ab);
                }
            #pragma unroll 1
            for (int a = 0; a < 2; ++a)
                #pragma unroll 1
                for (int b = 0; b < 2; ++b) {
                    RevAdj<Real> ag = next_a();
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_bv_d(4 + 3 * b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) adj_mul(va[d], vb[d], aa[d], ab[d], ag);
                    add_dye_a(a, aa); add_dbv_a(4 + 3 * b, ab);
                }
            q_frob_bwd_dual(next_a(), yt, yt, ayt, ayt);
            q_frob_bwd_dual(next_a(), yt, bq, ayt, abq);
            #pragma unroll 1
            for (int a = 0; a < 2; ++a)
                #pragma unroll 1
                for (int b = a; b < 2; ++b) {
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_ye_d(b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    vQv_bwd_dual(next_a(), va, yt, vb, aa, ayt, ab);
                    add_dye_a(a, aa); add_dye_a(b, ab);
                }
            #pragma unroll 1
            for (int a = 0; a < 2; ++a)
                #pragma unroll 1
                for (int b = a; b < 2; ++b) {
                    Dual<Real> va[3], vb[3]; load_bv_d(4 + 3 * a, va); load_bv_d(4 + 3 * b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    vQv_bwd_dual(next_a(), va, yt, vb, aa, ayt, ab);
                    add_dbv_a(4 + 3 * a, aa); add_dbv_a(4 + 3 * b, ab);
                }
            #pragma unroll 1
            for (int a = 0; a < 2; ++a)
                #pragma unroll 1
                for (int b = 0; b < 2; ++b) {
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_bv_d(4 + 3 * b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    vQv_bwd_dual(next_a(), va, yt, vb, aa, ayt, ab);
                    add_dye_a(a, aa); add_dbv_a(4 + 3 * b, ab);
                }
            #pragma unroll 1
            for (int a = 0; a < 2; ++a)
                #pragma unroll 1
                for (int b = a; b < 2; ++b) {
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_ye_d(b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    vQv_bwd_dual(next_a(), va, bq, vb, aa, abq, ab);
                    add_dye_a(a, aa); add_dye_a(b, ab);
                }
            #pragma unroll 1
            for (int a = 0; a < 2; ++a)
                #pragma unroll 1
                for (int b = 0; b < 2; ++b) {
                    Dual<Real> va[3], vb[3]; load_ye_d(a, va); load_bv_d(4 + 3 * b, vb);
                    RevAdj<Real> aa[3], ab[3];
                    vQv_bwd_dual(next_a(), va, bq, vb, aa, abq, ab);
                    add_dye_a(a, aa); add_dbv_a(4 + 3 * b, ab);
                }
            trQ3_bwd_dual(next_a(), yt, ayt);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                size_t oy = (size_t)(i * 5 + c) * dy2 + 0;
                size_t ob = (size_t)i * n2 + 10 + c;
                dY2[oy] = ayt[c].bv; dY2[stY2 + oy] = ayt[c].bd;
                dB_out[ob] = abq[c].bv; dB_out[stB + ob] = abq[c].bd;
            }
        }
    }
}

// Primal Stage-2 Head Forward + dpre2 Backward (0 B STACK!)
template <typename Real>
__global__ void k_tcu_s2_head_primal(
    int N, TcuModelConfig cfg,
    const int* __restrict__ atom_sp, const Real* __restrict__ P,
    const Real* __restrict__ pre2_in, const Real* __restrict__ s2_x_in,
    const Real* __restrict__ E1_in, const Real* __restrict__ epair_in,
    const Real* __restrict__ Ezbl_in, const Real* __restrict__ sw_in,
    Real* __restrict__ Eml_out, Real* __restrict__ Eatom_out, Real* __restrict__ dpre2_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int sp = atom_sp[i];
    const int h2 = cfg.h2, s2_in = cfg.s2_in, h1_off = cfg.h1_skip ? cfg.h1 : 0, s2_mlp_in = cfg.s2_mlp_in;
    const Real* b1 = P + cfg.off.b2_1 + sp * h2;
    const Real* W2 = P + cfg.off.W2_2 + sp * h2;
    const Real  b2 = P[cfg.off.b2_2 + sp];
    const Real sw = sw_in[i];
    const Real scale = (Real)cfg.scale;
    const Real sw_sc = sw * scale;

    const Real* pre_i = pre2_in + (size_t)i * h2;
    Real* dpre_i = dpre2_out + (size_t)i * h2;
    Real E2_raw = b2;
    for (int h = 0; h < h2; ++h) {
        Real p = pre_i[h] + b1[h];
        Real sig = (Real)1 / ((Real)1 + tcu_exp(-p));
        Real w2h = W2[h];
        E2_raw += w2h * (p * sig);
        dpre_i[h] = sw_sc * w2h * sig * ((Real)1 + p * ((Real)1 - sig));
    }
    if (cfg.l2_skip) {
        const Real* u2 = P + cfg.off.u2lin + sp * s2_in;
        const Real* in2_i = s2_x_in + (size_t)i * s2_mlp_in + h1_off;
        for (int k = 0; k < s2_in; ++k) E2_raw += u2[k] * in2_i[k];
    }
    Real ep = epair_in ? epair_in[i] : (Real)0;
    Real Eml = E1_in[i] + scale * E2_raw + ep;
    Eml_out[i]   = Eml;
    Eatom_out[i] = Ezbl_in[i] + sw * Eml;
}

// Dual Stage-2 Head Activation + Adjoint (1 thread per (i, h), produces H2[2,N,h2], apre2[2,N,h2], aE2[2,N]; 0 B STACK!)
template <typename Real>
__global__ void k_tcu_s2_head_dual(
    int N, int h2, Real scale,
    const int* __restrict__ atom_sp,
    const Real* __restrict__ b2_1, const Real* __restrict__ W2_2,
    const Real* __restrict__ pre2_in,
    const Real* __restrict__ aE_ml_v, const Real* __restrict__ aE_ml_d,
    Real* __restrict__ H2_out, Real* __restrict__ apre2_out,
    Real* __restrict__ aE2_v_out, Real* __restrict__ aE2_d_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * h2;
    if (idx >= tot) return;
    int i = idx / h2, h = idx - i * h2;
    int sp = atom_sp[i];

    Real aev = aE_ml_v[i] * scale;
    Real aed = aE_ml_d[i] * scale;
    if (h == 0) {
        aE2_v_out[i] = aev;
        aE2_d_out[i] = aed;
    }

    Dual<Real> p(pre2_in[idx] + b2_1[sp * h2 + h], pre2_in[(size_t)tot + idx]);
    Real sig   = (Real)1 / ((Real)1 + tcu_exp(-p.v));
    Real onems = (Real)1 - sig;
    Real ds    = sig * ((Real)1 + p.v * onems);
    Real d2s   = sig * onems * ((Real)2 + p.v * ((Real)1 - (Real)2 * sig));

    H2_out[idx]               = p.v * sig;
    H2_out[(size_t)tot + idx] = ds * p.d;

    Real w2h = W2_2[sp * h2 + h];
    Real ahv = aev * w2h;
    Real ahd = aed * w2h;
    apre2_out[idx]               = ahv * ds + ahd * d2s * p.d;
    apre2_out[(size_t)tot + idx] = ahd * ds;
}

// Per-species bias gradient accumulator: dst[col] += sum_{row=0}^{n_s-1} src[row * D + col] (0 atomics, 0 B STACK!)
template <typename Real>
__global__ void k_tcu_accum_bias_sp(
    int n_s, int D, const Real* __restrict__ src, Real* __restrict__ dst)
{
    int col = blockIdx.x;
    if (col >= D) return;
    int tid = threadIdx.x;
    Real acc = (Real)0;
    for (int r = tid; r < n_s; r += blockDim.x) acc += src[(size_t)r * D + col];
    acc = tcu_warp_sum(acc);
    __shared__ Real sm[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        int nw = blockDim.x >> 5;
        Real tot = (Real)0;
        for (int w = 0; w < nw; ++w) tot += sm[w];
        dst[col] += tot;
    }
}
