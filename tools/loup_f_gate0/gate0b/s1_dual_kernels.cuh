#pragma once
// ============================================================================
// s1_dual_kernels.cuh — Gate 0B Dual-Regime Stage-1 Kernels (S1-A, S1-B, S1-C)
// across S_cell in {3, 12, 30, 89}:
//   - S1-A: C_g=1, R=(8,6,4,4,2) [24], M1=92, dG1=192 B FP16 (92+pad+sig = 12 uint4)
//   - S1-B: C_g=1, R=(6,5,4,3,2) [20], M1=80, dG1=160 B FP16 (10 uint4) + 4 B sig[N]
//   - S1-C: C_g=2, R=(4,4,3,2,1) [14], M1=54, dG1=224 B FP16 (2 x 7 uint4 w/ sig)
//
// Three radial evaluation regimes (mathematically identical when G_pair = psi_i . psi_j):
//   - REGIME_A (0): Active-pair direct FP16-cubic LUT [N_pair * 64 * (R_tot/2)]
//   - REGIME_B_PAIRGATE (1): Shared 16-basis LUT (8 KB L1) + __constant__ M[R_tot][16]
//                            + symmetric G_pair[N_pair][16] FP16 (128 KB L2 at S=89)
//   - REGIME_B_FACTOR   (2): Shared 16-basis LUT (8 KB L1) + __constant__ M[R_tot][16]
//                            + rank-2 per-element psi[S][2][16] FP16 (5.7 KB L1 at S=89!)
//
// Features:
//   - Per-Z lmax(Z) in {2, 3, 4} early-exit masking (forward skips unused l;
//     backward evaluates l iff max(lmax_i, lmax_j) >= l -> exact Newton-3rd-law!)
//   - Warp-aligned 32-atom species tiling + mixed-species tile path (0 wasted 128-pad!)
//   - Zero-atomic backward force + Voigt-6 virial replay, 0 B stack!
//
// References:
//   - LoupMD-tcunimp/src/tcunimp/tc_unimp_s1_kernels.cuh
// ============================================================================

#include "../common/cuda_helpers.cuh"
#include "../common/spline_lut.hpp"
#include "s1_sh4.cuh"
#include <type_traits>

namespace loup_f {

static constexpr int S1_MAX_SP    = 96;
static constexpr int S1_N_BASIS   = 16; // 8 uint4 per bin -> 8 KB total shared basis LUT!
static constexpr int S1_RANK_FACT = 2;  // rank-2 per-element factorized gate -> 5.7 KB at S=89!

static constexpr int REGIME_A          = 0;
static constexpr int REGIME_B_PAIRGATE = 1;
static constexpr int REGIME_B_FACTOR   = 2;

// Layout traits for S1-A (0), S1-B (1), S1-C (2)
template <int KIND> struct S1Cfg;

template <> struct S1Cfg<0> { // S1-A: 192 B FP16 dG1 (sig inline)
    static constexpr const char* NAME = "S1-A";
    static constexpr int CG = 1;
    static constexpr int R0 = 8, R1 = 6, R2 = 4, R3 = 4, R4 = 2;
    static constexpr int RTOT = 24, NU4 = 12;
    static constexpr int OFF1 = 8, OFF2 = 26, OFF3 = 46, OFF4 = 74;
    static constexpr int M1 = 92, M1_STR = 94, M1_U4 = 12; // 12*16 = 192 B
    static constexpr bool SEP_SIG = false;
};

template <> struct S1Cfg<1> { // S1-B: 160 B FP16 dG1 + separate 4 B sig[N]
    static constexpr const char* NAME = "S1-B";
    static constexpr int CG = 1;
    static constexpr int R0 = 6, R1 = 5, R2 = 4, R3 = 3, R4 = 2;
    static constexpr int RTOT = 20, NU4 = 10;
    static constexpr int OFF1 = 6, OFF2 = 21, OFF3 = 41, OFF4 = 62;
    static constexpr int M1 = 80, M1_STR = 82, M1_U4 = 10; // 10*16 = 160 B + 4 B
    static constexpr bool SEP_SIG = true;
};

template <> struct S1Cfg<2> { // S1-C: C_g=2, 224 B FP16 dG1 (2 x 7 uint4, sig inline)
    static constexpr const char* NAME = "S1-C";
    static constexpr int CG = 2;
    static constexpr int R0 = 4, R1 = 4, R2 = 3, R3 = 2, R4 = 1;
    static constexpr int RTOT = 14, NU4 = 7;
    static constexpr int OFF1 = 4, OFF2 = 16, OFF3 = 31, OFF4 = 45;
    static constexpr int M1 = 54, M1_STR = 56, M1_U4 = 7;  // 2 * 7 * 16 = 224 B
    static constexpr bool SEP_SIG = false;
};

struct S1DualConst {
    int   n_sp;
    float rc1_2;
    float c_a1;
    float c_u1;
    int   sp_lmax[S1_MAX_SP];
    float ez[S1_MAX_SP][2];
    float M_mix[24][S1_N_BASIS]; // 1,536 B constant mixing matrix for Regime B!
    float4 shifts[27];
};

__constant__ S1DualConst d_S1C;

// ============================================================================
// Device radial evaluators for Regime A / Regime B-PairGate / Regime B-Factor
// ============================================================================
template <typename Cfg, int REGIME, bool DER>
__device__ __forceinline__ void eval_s1_radial(
    int spi, int spj, int lk, float xi,
    const uint4* __restrict__ lut_pair_h16,   // Regime A: [n_pairs * LUT_NI * NU4]
    const uint4* __restrict__ lut_basis_h16,  // Regime B: [LUT_NI * 8] (8 KB!)
    const uint4* __restrict__ g_pair_h16,     // Regime B-PairGate: [n_pairs * 2]
    const uint4* __restrict__ psi_sp_h16,     // Regime B-Factor:   [S * 4] (2 rank x 2 uint4)
    float p_out[Cfg::RTOT],
    float dp_out[Cfg::RTOT])
{
    if constexpr (REGIME == REGIME_A) {
        const uint4* bin = lut_pair_h16 + ((size_t)sym_pair(spi, spj, d_S1C.n_sp) * LUT_NI + lk) * Cfg::NU4;
        #pragma unroll
        for (int u = 0; u < Cfg::NU4; ++u) {
            if constexpr (DER)
                md_eval_h2_lut(__ldg(&bin[u]), xi, p_out[2*u], dp_out[2*u], p_out[2*u+1], dp_out[2*u+1]);
            else
                md_eval_h2_val(__ldg(&bin[u]), xi, p_out[2*u], p_out[2*u+1]);
        }
    } else {
        // Evaluate shared 16-basis LUT (8 KB L1-resident!)
        float bv[S1_N_BASIS], dbv[S1_N_BASIS];
        const uint4* bbin = lut_basis_h16 + (size_t)lk * (S1_N_BASIS / 2);
        #pragma unroll
        for (int u = 0; u < S1_N_BASIS / 2; ++u) {
            if constexpr (DER)
                md_eval_h2_lut(__ldg(&bbin[u]), xi, bv[2*u], dbv[2*u], bv[2*u+1], dbv[2*u+1]);
            else
                md_eval_h2_val(__ldg(&bbin[u]), xi, bv[2*u], bv[2*u+1]);
        }
        // Symmetric element-pair gate g[0..15]
        float g[S1_N_BASIS];
        if constexpr (REGIME == REGIME_B_PAIRGATE) {
            const uint4* gp = g_pair_h16 + (size_t)sym_pair(spi, spj, d_S1C.n_sp) * 2;
            md_unpack_u4_scaled(__ldg(&gp[0]), 1.0f, g + 0);
            md_unpack_u4_scaled(__ldg(&gp[1]), 1.0f, g + 8);
        } else {
            // Rank-2 Hadamard factorized gate: g[b] = psi[spi][0][b]*psi[spj][0][b] + psi[spi][1][b]*psi[spj][1][b]
            float pi0[8], pi1[8], pj0[8], pj1[8];
            md_unpack_u4_scaled(__ldg(&psi_sp_h16[spi * 4 + 0]), 1.0f, pi0);
            md_unpack_u4_scaled(__ldg(&psi_sp_h16[spj * 4 + 0]), 1.0f, pj0);
            md_unpack_u4_scaled(__ldg(&psi_sp_h16[spi * 4 + 2]), 1.0f, pi1);
            md_unpack_u4_scaled(__ldg(&psi_sp_h16[spj * 4 + 2]), 1.0f, pj1);
            #pragma unroll
            for (int b = 0; b < 8; ++b) g[b] = fmaf(pi0[b], pj0[b], pi1[b] * pj1[b]);

            md_unpack_u4_scaled(__ldg(&psi_sp_h16[spi * 4 + 1]), 1.0f, pi0);
            md_unpack_u4_scaled(__ldg(&psi_sp_h16[spj * 4 + 1]), 1.0f, pj0);
            md_unpack_u4_scaled(__ldg(&psi_sp_h16[spi * 4 + 3]), 1.0f, pi1);
            md_unpack_u4_scaled(__ldg(&psi_sp_h16[spj * 4 + 3]), 1.0f, pj1);
            #pragma unroll
            for (int b = 0; b < 8; ++b) g[8 + b] = fmaf(pi0[b], pj0[b], pi1[b] * pj1[b]);
        }

        // Modulate basis by symmetric gate g[b], then mix with __constant__ M_mix[r][b]
        #pragma unroll
        for (int b = 0; b < S1_N_BASIS; ++b) {
            bv[b] *= g[b];
            if constexpr (DER) dbv[b] *= g[b];
        }
        #pragma unroll
        for (int r = 0; r < Cfg::RTOT; ++r) {
            float sv = 0.0f, sdv = 0.0f;
            #pragma unroll
            for (int b = 0; b < S1_N_BASIS; ++b) {
                const float mrb = d_S1C.M_mix[r][b];
                sv = fmaf(mrb, bv[b], sv);
                if constexpr (DER) sdv = fmaf(mrb, dbv[b], sdv);
            }
            p_out[r] = sv;
            if constexpr (DER) dp_out[r] = sdv;
        }
    }
}

// ============================================================================
// 1. k_s1_dual_fwd: 64 thr/CTA (4 atoms/CTA, 16 lanes/atom), 0 B STACK,
//    0 SMEM atomics, per-Z lmax(Z) early-exit, packs scaled FP16 dG1 directly!
//    (Fuses invariant energy E1_i + adjoint dG1 pack for end-to-end Gate 0B check.)
// ============================================================================
// Native MD supplies analytic radial coefficients and FP32 site state,
// bypassing the Gate 0 quadratic test readout and packed-gradient storage.
struct PackedS1 { static constexpr bool ordered = false, asymmetric = false; };
template <int KIND, int REGIME, class Geometry = PackedS1>
__global__ void __launch_bounds__(64, 2) k_s1_dual_fwd(
    int N,
    const int* __restrict__ row1,
    const uint32_t* __restrict__ col1,
    const float4* __restrict__ pos_s,
    const uint4* __restrict__ lut_pair_h16,
    const uint4* __restrict__ lut_basis_h16,
    const uint4* __restrict__ g_pair_h16,
    const uint4* __restrict__ psi_sp_h16,
    const float* __restrict__ W_inv,        // [S * RTOT * CG] O(3)-invariant weights
    float* __restrict__ E1_out,             // [N]
    uint4* __restrict__ dG1_h16_out,        // [CG, N, M1_U4]
    float* __restrict__ dG1_sig_out,        // [N] (only used when SEP_SIG = true, i.e. S1-B)
    Geometry geometry = {})
{
    constexpr bool native = !std::is_same_v<Geometry, PackedS1>;
    using Cfg = S1Cfg<KIND>;
    constexpr int M1     = Cfg::M1;
    constexpr int M1_STR = Cfg::M1_STR;
    constexpr int CG     = Cfg::CG;
    constexpr int N_TOT  = M1 * CG;
    constexpr int N_ACC  = (N_TOT + 15) / 16; // 6 (S1-A), 5 (S1-B), 7 (S1-C) -> 0 B stack!

    union AtomSmem {
        float A[16][M1_STR]; // [k][m], slot [M1] holds spj
        float G1[M1][CG];
    };
    __shared__ AtomSmem sm[4];

    const int a_slot = threadIdx.x >> 4; // 0..3
    const int k      = threadIdx.x & 15; // 0..15
    const int i      = (blockIdx.x << 2) + a_slot;
    const bool valid = (i < N);
    if (((blockIdx.x << 2) + (a_slot & ~1)) >= N) return;

    float4 ri{};
    int spi = d_S1C.n_sp;
    if (valid) {
        if constexpr (native) spi = geometry.species[i];
        else { ri = __ldg(&pos_s[i]); spi = (int)__float_as_uint(ri.w); }
    }
    const bool live_i = valid && (spi < d_S1C.n_sp);

    const int lmax_i = live_i ? d_S1C.sp_lmax[spi] : 0;
    const int e_beg  = live_i ? __ldg(&row1[i]) : 0;
    const int e_end  = live_i ? __ldg(&row1[i + 1]) : 0;
    const int n_ed   = e_end - e_beg;
    const int n0     = __shfl_sync(LF_FULL, n_ed, 0);
    const int n1     = __shfl_sync(LF_FULL, n_ed, 16);
    const int max_ed = (n0 > n1) ? n0 : n1;

    float acc[N_ACC];
    #pragma unroll
    for (int q = 0; q < N_ACC; ++q) acc[q] = 0.0f;

    const float rc1_2 = d_S1C.rc1_2, c_a1 = d_S1C.c_a1, c_u1 = d_S1C.c_u1;

    for (int off = 0; off < max_ed; off += 16) {
        int cnt = n_ed - off;
        if (cnt < 0) cnt = 0;
        if (cnt > 16) cnt = 16;
        int spj_loc = -1;

        if (live_i && k < cnt) {
            const int e = e_beg + off + k;
            const uint32_t eid = __ldg(&col1[e]);
            float dx, dy, dz;
            int spj;
            if constexpr (native) {
                const float4 v = geometry.vec[e];
                dx = v.x; dy = v.y; dz = v.z;
                spj = geometry.species[eid];
            } else {
                const float4 rj = __ldg(&pos_s[eid >> 5]);
                const float4 sh = d_S1C.shifts[eid & 31u];
                dx = (rj.x + sh.x) - ri.x;
                dy = (rj.y + sh.y) - ri.y;
                dz = (rj.z + sh.z) - ri.z;
                spj = (int)__float_as_uint(rj.w);
            }
            const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            bool active = r2 > 1e-12f && r2 < rc1_2;
            if constexpr (Geometry::asymmetric)
                active = active && geometry.template in_shell<Cfg::RTOT>(spi,spj,r2);
            if (active) {
                spj_loc = spj;
                const float invr = rsqrtf(r2);
                const float ux = dx * invr, uy = dy * invr, uz = dz * invr;
                const float qv = md_rcp_nr(fmaf(c_a1, r2, 1.0f));
                const float xf = (c_u1 * r2) * qv;
                const int lk   = min(max((int)xf, 0), LUT_NI - 1);
                const float xi = xf - (float)lk;

                float pv[Cfg::RTOT], dp_dum[Cfg::RTOT];
                if constexpr (native) geometry.template radial<Cfg::RTOT>(spi, spj, r2, pv, dp_dum);
                else eval_s1_radial<Cfg, REGIME, false>(
                    spi, spj, lk, xi, lut_pair_h16, lut_basis_h16, g_pair_h16, psi_sp_h16, pv, dp_dum);

                if constexpr (Geometry::ordered) {
                    #pragma unroll
                    for (int r=0;r<Cfg::RTOT;++r) pv[r]*=geometry.weight(spi,spj,r);
                }
                float* dst = sm[a_slot].A[k];
                // l = 0
                #pragma unroll
                for (int r = 0; r < Cfg::R0; ++r) dst[r] = pv[r];
                // l = 1
                #pragma unroll
                for (int r = 0; r < Cfg::R1; ++r) {
                    const float pr = pv[Cfg::R0 + r];
                    dst[Cfg::OFF1 + 3*r + 0] = pr * ux;
                    dst[Cfg::OFF1 + 3*r + 1] = pr * uy;
                    dst[Cfg::OFF1 + 3*r + 2] = pr * uz;
                }
                // l = 2 (always active for lmax >= 2)
                float y2[5];
                eval_sh2_val(ux, uy, uz, y2);
                #pragma unroll
                for (int r = 0; r < Cfg::R2; ++r) {
                    const float pr = pv[Cfg::R0 + Cfg::R1 + r];
                    #pragma unroll
                    for (int m = 0; m < 5; ++m) dst[Cfg::OFF2 + 5*r + m] = pr * y2[m];
                }
                // l = 3 (early-exit if lmax_i < 3!)
                if (lmax_i >= 3) {
                    float y3[7];
                    eval_sh3_val(ux, uy, uz, y3);
                    #pragma unroll
                    for (int r = 0; r < Cfg::R3; ++r) {
                        const float pr = pv[Cfg::R0 + Cfg::R1 + Cfg::R2 + r];
                        #pragma unroll
                        for (int m = 0; m < 7; ++m) dst[Cfg::OFF3 + 7*r + m] = pr * y3[m];
                    }
                }
                // l = 4 (early-exit if lmax_i < 4!)
                if (lmax_i >= 4) {
                    float y4[9];
                    eval_sh4_val(ux, uy, uz, y4);
                    #pragma unroll
                    for (int r = 0; r < Cfg::R4; ++r) {
                        const float pr = pv[Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + r];
                        #pragma unroll
                        for (int m = 0; m < 9; ++m) dst[Cfg::OFF4 + 9*r + m] = pr * y4[m];
                    }
                }
            }
        }
        sm[a_slot].A[k][M1] = __int_as_float(spj_loc);
        LF_WSYNC();

        if (live_i && cnt > 0) {
            const int m_lim = (lmax_i >= 4) ? M1 : ((lmax_i >= 3) ? Cfg::OFF4 : Cfg::OFF3);
            for (int t = 0; t < cnt; ++t) {
                const float* av = sm[a_slot].A[t];
                const int spj = __float_as_int(av[M1]);
                if (spj < 0) continue;
                if constexpr (CG == 1) {
                    const float ez0 = d_S1C.ez[spj][0];
                    #pragma unroll
                    for (int q = 0; q < N_ACC; ++q) {
                        const int m = k + (q << 4);
                        if (m < m_lim) acc[q] = fmaf(av[m], ez0, acc[q]);
                    }
                } else {
                    const int c = k & 1; // CG == 2 -> c = (k + 16*q) % 2 = k & 1!
                    const float ezc = (c == 0) ? d_S1C.ez[spj][0] : d_S1C.ez[spj][1];
                    #pragma unroll
                    for (int q = 0; q < N_ACC; ++q) {
                        const int idx = k + (q << 4);
                        const int m = idx >> 1;
                        if (m < m_lim) acc[q] = fmaf(av[m], ezc, acc[q]);
                    }
                }
            }
        }
        LF_WSYNC();
    }

    if constexpr (native) {
        if (live_i) {
            #pragma unroll
            for (int q = 0; q < N_ACC; ++q) {
                const int m = k + (q << 4);
                if (m < N_TOT) geometry.env[(size_t)i * N_TOT + m] = acc[q];
            }
        }
        return;
    }

    // Store G1 into SMEM union, compute E1_i and dG1_i = W_inv * G1_i, pack to FP16 uint4!
    if (live_i) {
        const int m_lim = (lmax_i >= 4) ? M1 : ((lmax_i >= 3) ? Cfg::OFF4 : Cfg::OFF3);
        #pragma unroll
        for (int q = 0; q < N_ACC; ++q) {
            const int idx = k + (q << 4);
            if (idx < N_TOT) {
                const int m = (CG == 1) ? idx : (idx >> 1);
                const int c = (CG == 1) ? 0   : (idx & 1);
                sm[a_slot].G1[m][c] = (m < m_lim) ? acc[q] : 0.0f;
            }
        }
    }
    LF_WSYNC();

    const uint32_t hmask = ((a_slot & 1) == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    if (!live_i) {
        if (valid && k == 0) {
            E1_out[i] = 0.0f;
            if constexpr (Cfg::SEP_SIG) dG1_sig_out[i] = 1.0f;
        }
        if (valid) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int c = 0; c < CG; ++c)
                if (k < Cfg::M1_U4) dG1_h16_out[((size_t)c * N + i) * Cfg::M1_U4 + k] = z4;
        }
        return;
    }

    // Map component m -> radial channel r in [0, RTOT) for invariant quadratic weight W_inv[spi][r][c]
    auto rad_of_m = [](int m) -> int {
        if (m < Cfg::OFF1) return m;
        if (m < Cfg::OFF2) return Cfg::R0 + (m - Cfg::OFF1) / 3;
        if (m < Cfg::OFF3) return Cfg::R0 + Cfg::R1 + (m - Cfg::OFF2) / 5;
        if (m < Cfg::OFF4) return Cfg::R0 + Cfg::R1 + Cfg::R2 + (m - Cfg::OFF3) / 7;
        return Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + (m - Cfg::OFF4) / 9;
    };

    float e_lane = 0.0f;
    #pragma unroll
    for (int c = 0; c < CG; ++c) {
        // Compute dG = W_inv * G1 in-place in sm[a_slot].G1[m][c] and track max abs across 16 lanes
        float amax = 0.0f;
        for (int m = k; m < M1; m += 16) {
            const float g = sm[a_slot].G1[m][c];
            const int r = rad_of_m(m);
            const float w = __ldg(&W_inv[((size_t)spi * Cfg::RTOT + r) * CG + c]);
            const float dg = w * g;
            e_lane = fmaf(0.5f * g, dg, e_lane);
            sm[a_slot].G1[m][c] = dg;
            amax = fmaxf(amax, fabsf(dg));
        }
        // Sub-warp max reduction across 16 lanes
        amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 1));
        LF_WSYNC();

        float sig = fminf(fmaxf(amax * (1.0f / 64.0f), 6.103515625e-5f), 65504.0f);
        float sig_q = Cfg::SEP_SIG ? sig : __half2float(__float2half_rn(sig));
        float inv_s = 1.0f / sig_q;

        if constexpr (Cfg::SEP_SIG) {
            if (k == 0) dG1_sig_out[i] = sig_q;
        }
        if (k < Cfg::M1_U4) {
            const int m0 = k * 8;
            float v[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                int m = m0 + t;
                v[t] = (m < M1) ? (sm[a_slot].G1[m][c] * inv_s) : 0.0f;
            }
            if constexpr (!Cfg::SEP_SIG) {
                if (k == Cfg::M1_U4 - 1) v[7] = sig_q; // store inline scale in final half!
            }
            dG1_h16_out[((size_t)c * N + i) * Cfg::M1_U4 + k] =
                md_pack_h8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        }
    }

    e_lane += __shfl_xor_sync(hmask, e_lane, 8);
    e_lane += __shfl_xor_sync(hmask, e_lane, 4);
    e_lane += __shfl_xor_sync(hmask, e_lane, 2);
    e_lane += __shfl_xor_sync(hmask, e_lane, 1);
    if (k == 0) E1_out[i] = e_lane;
}

// ============================================================================
// 2. k_s1_dual_bwd: 64 thr/CTA (4 atoms/CTA, 16 lanes/atom), ZERO FORCE ATOMICS,
//    0 B STACK, symmetric max(lmax_i, lmax_j) early-exit for exact Newton-3rd-law!
// ============================================================================
template <int KIND, int REGIME, bool DO_VIRIAL, class Geometry = PackedS1>
__global__ void __launch_bounds__(64, 4) k_s1_dual_bwd(
    int N,
    const int* __restrict__ row1,
    const uint32_t* __restrict__ col1,
    const float4* __restrict__ pos_s,
    const uint4* __restrict__ lut_pair_h16,
    const uint4* __restrict__ lut_basis_h16,
    const uint4* __restrict__ g_pair_h16,
    const uint4* __restrict__ psi_sp_h16,
    const uint4* __restrict__ dG1_h16_in,
    const float* __restrict__ dG1_sig_in,
    float4* __restrict__ F_out,
    double* __restrict__ W_out, Geometry geometry = {})
{
    constexpr bool native = !std::is_same_v<Geometry, PackedS1>;
    using Cfg = S1Cfg<KIND>;
    constexpr int M1    = Cfg::M1;
    constexpr int CG    = Cfg::CG;
    constexpr int M1_U4 = Cfg::M1_U4;

    __shared__ float sm_dG[4][CG][M1];

    const int a_slot = threadIdx.x >> 4;
    const int k      = threadIdx.x & 15;
    const int i      = (blockIdx.x << 2) + a_slot;
    const bool valid = (i < N);
    if (((blockIdx.x << 2) + (a_slot & ~1)) >= N) return;

    float4 ri{};
    int spi = d_S1C.n_sp;
    if (valid) {
        if constexpr (native) spi = geometry.species[i];
        else { ri = __ldg(&pos_s[i]); spi = (int)__float_as_uint(ri.w); }
    }
    const bool live_i = valid && (spi < d_S1C.n_sp);

    // Unpack atom i's dG1 slices once into SMEM
    if constexpr (native) {
        static_assert(CG == 1);
        if (live_i)
            for (int m = k; m < M1; m += 16) sm_dG[a_slot][0][m] = geometry.grad[(size_t)i*M1 + m];
    } else if (live_i) {
        #pragma unroll
        for (int c = 0; c < CG; ++c) {
            const uint4* src = dG1_h16_in + ((size_t)c * N + i) * M1_U4;
            float sig_i;
            uint4 u_last = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (Cfg::SEP_SIG) {
                sig_i = __ldg(&dG1_sig_in[i]);
            } else {
                u_last = __ldg(&src[M1_U4 - 1]);
                sig_i = __half2float(__high2half(*reinterpret_cast<const __half2*>(&u_last.w)));
            }
            if (k < M1_U4) {
                uint4 uv = (!Cfg::SEP_SIG && k == M1_U4 - 1) ? u_last : __ldg(&src[k]);
                float vals[8];
                md_unpack_u4_scaled(uv, sig_i, vals);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    int m = k * 8 + t;
                    if (m < M1) sm_dG[a_slot][c][m] = vals[t];
                }
            }
        }
    }
    LF_WSYNC();

    if (!live_i) {
        if (valid && k == 0) F_out[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    const uint32_t hmask = ((a_slot & 1) == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    const int lmax_i = d_S1C.sp_lmax[spi];
    const int e_beg  = __ldg(&row1[i]);
    const int e_end  = __ldg(&row1[i + 1]);
    const float rc1_2 = d_S1C.rc1_2, c_a1 = d_S1C.c_a1, c_u1 = d_S1C.c_u1;

    float ez_i[CG];
    #pragma unroll
    for (int c = 0; c < CG; ++c) ez_i[c] = d_S1C.ez[spi][c];

    float fx = 0.f, fy = 0.f, fz = 0.f;
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f, w4 = 0.f, w5 = 0.f;

    for (int e = e_beg + k; e < e_end; e += 16) {
        const uint32_t eid = __ldg(&col1[e]);
        const int j = native ? int(eid) : int(eid >> 5);
        float dx, dy, dz;
        int spj;
        if constexpr (native) {
            const float4 v = geometry.vec[e];
            dx = v.x; dy = v.y; dz = v.z;
            spj = geometry.species[j];
        } else {
            const float4 rj = __ldg(&pos_s[j]);
            const float4 sh = d_S1C.shifts[eid & 31u];
            dx = (rj.x + sh.x) - ri.x;
            dy = (rj.y + sh.y) - ri.y;
            dz = (rj.z + sh.z) - ri.z;
            spj = (int)__float_as_uint(rj.w);
        }
        const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (r2 <= 1e-12f || r2 >= rc1_2) continue;
        if constexpr (Geometry::asymmetric)
            if (!geometry.template in_shell<Cfg::RTOT>(spi,spj,r2)) continue;
        const int lmax_pair = max(lmax_i, d_S1C.sp_lmax[spj]);
        const float invr = rsqrtf(r2);
        const float ux = dx * invr, uy = dy * invr, uz = dz * invr;
        const float qv = md_rcp_nr(fmaf(c_a1, r2, 1.0f));
        const float xf = (c_u1 * r2) * qv;
        const int lk   = min(max((int)xf, 0), LUT_NI - 1);
        const float xi = xf - (float)lk;
        const float dxf_dr = (2.0f * c_u1) * (r2 * invr) * (qv * qv);

        float pv[Cfg::RTOT], dpv[Cfg::RTOT];
        float rev[Cfg::RTOT], drev[Cfg::RTOT];
        if constexpr (Geometry::asymmetric) geometry.template radial<Cfg::RTOT>(spi,spj,r2,pv,dpv,rev,drev);
        else if constexpr (native) geometry.template radial<Cfg::RTOT>(spi, spj, r2, pv, dpv);
        else eval_s1_radial<Cfg, REGIME, true>(
            spi, spj, lk, xi, lut_pair_h16, lut_basis_h16, g_pair_h16, psi_sp_h16, pv, dpv);

        float ez_j[CG];
        #pragma unroll
        for (int c = 0; c < CG; ++c) ez_j[c] = d_S1C.ez[spj][c];

        // V19 folds the entire directed chemical weight into each polynomial.
        // Retain distinct endpoint derivatives until after angular parity.
        auto get_dA_i = [&](int m,int r) -> float {
            if constexpr (Geometry::ordered) return sm_dG[a_slot][0][m]*geometry.weight(spi,spj,r);
            if constexpr (CG == 1) return sm_dG[a_slot][0][m] * ez_j[0];
            else return fmaf(sm_dG[a_slot][0][m], ez_j[0], sm_dG[a_slot][1][m] * ez_j[1]);
        };

        // Load atom j's dG1 scale(s)
        const uint4* dGj0 = native ? nullptr : dG1_h16_in + (size_t)j * M1_U4;
        const uint4* dGj1 = (CG > 1) ? (dG1_h16_in + ((size_t)N + j) * M1_U4) : nullptr;
        uint4 ulast0 = make_uint4(0u, 0u, 0u, 0u), ulast1 = make_uint4(0u, 0u, 0u, 0u);
        float sig_j0 = 0.f, sig_j1 = 0.f;
        if constexpr (native) {
            sig_j0 = ez_i[0];
        } else if constexpr (Cfg::SEP_SIG) {
            sig_j0 = __ldg(&dG1_sig_in[j]) * ez_i[0];
        } else {
            ulast0 = __ldg(&dGj0[M1_U4 - 1]);
            sig_j0 = __half2float(__high2half(*reinterpret_cast<const __half2*>(&ulast0.w))) * ez_i[0];
            if constexpr (CG > 1) {
                ulast1 = __ldg(&dGj1[M1_U4 - 1]);
                sig_j1 = __half2float(__high2half(*reinterpret_cast<const __half2*>(&ulast1.w))) * ez_i[1];
            }
        }

        // Unpack needed uint4 slices of j into flat array dj[M1_U4*8] (skipping l=3/4 uint4s if lmax_pair < 3/4!)
        // Use compile-time loop so compiler keeps live subset in registers with 0 stack!
        auto load_dj_blk = [&](int u_idx, float out[8]) {
            uint4 uv0 = (!Cfg::SEP_SIG && u_idx == M1_U4 - 1) ? ulast0 : __ldg(&dGj0[u_idx]);
            md_unpack_u4_scaled(uv0, sig_j0, out);
            if constexpr (CG > 1) {
                float tmp[8];
                uint4 uv1 = (u_idx == M1_U4 - 1) ? ulast1 : __ldg(&dGj1[u_idx]);
                md_unpack_u4_scaled(uv1, sig_j1, tmp);
                #pragma unroll
                for (int t = 0; t < 8; ++t) out[t] += tmp[t];
            }
        };

        // Helper to stream scalar dj[m] from cached 8-float block without register array indexing
        int cur_blk = -1;
        float blk_v[8] = {};
        auto get_dj = [&](int m,int r) -> float {
            if constexpr (Geometry::ordered) return geometry.grad[(size_t)j*M1+m]*geometry.weight(spj,spi,r);
            if constexpr (native) return geometry.grad[(size_t)j*M1 + m] * ez_i[0];
            int b = m >> 3;
            if (b != cur_blk) { load_dj_blk(b, blk_v); cur_blk = b; }
            int t = m & 7;
            return (t==0)?blk_v[0]:(t==1)?blk_v[1]:(t==2)?blk_v[2]:(t==3)?blk_v[3]:
                   (t==4)?blk_v[4]:(t==5)?blk_v[5]:(t==6)?blk_v[6]:blk_v[7];
        };

        float c_rad = 0.0f, gux = 0.0f, guy = 0.0f, guz = 0.0f;
        auto directed = [&](int m,int c,float parity) -> float2 {
            float ai=sm_dG[a_slot][0][m], aj=parity*get_dj(m,c);
            return make_float2(fmaf(ai,pv[c],aj*rev[c]),fmaf(ai,dpv[c],aj*drev[c]));
        };

        // l = 0 (parity +1)
        #pragma unroll
        for (int r = 0; r < Cfg::R0; ++r) {
            if constexpr (Geometry::asymmetric) c_rad+=directed(r,r,1.f).y;
            else c_rad=fmaf(get_dA_i(r,r)+get_dj(r,r),dpv[r],c_rad);
        }

        // l = 1 (parity -1)
        #pragma unroll
        for (int r = 0; r < Cfg::R1; ++r) {
            const int b = Cfg::OFF1 + 3 * r;
            const int c=Cfg::R0+r;
            if constexpr (Geometry::asymmetric) {
                float2 x=directed(b,c,-1.f),y=directed(b+1,c,-1.f),z=directed(b+2,c,-1.f);
                gux+=x.x; guy+=y.x; guz+=z.x;
                c_rad+=x.y*ux+y.y*uy+z.y*uz;
                continue;
            }
            const float ax = get_dA_i(b+0,c) - get_dj(b+0,c);
            const float ay = get_dA_i(b+1,c) - get_dj(b+1,c);
            const float az = get_dA_i(b+2,c) - get_dj(b+2,c);
            const float pr = pv[Cfg::R0 + r], dpr = dpv[Cfg::R0 + r];
            c_rad = fmaf(ax*ux + ay*uy + az*uz, dpr, c_rad);
            gux = fmaf(ax, pr, gux); guy = fmaf(ay, pr, guy); guz = fmaf(az, pr, guz);
        }

        // l = 2 (parity +1)
        {
            Dn3<float> y2[5];
            eval_sh2_dn3(ux, uy, uz, y2);
            #pragma unroll
            for (int r = 0; r < Cfg::R2; ++r) {
                const int b = Cfg::OFF2 + 5 * r;
                const float pr = pv[Cfg::R0 + Cfg::R1 + r], dpr = dpv[Cfg::R0 + Cfg::R1 + r];
                #pragma unroll
                for (int m = 0; m < 5; ++m) {
                    const int c=Cfg::R0+Cfg::R1+r;
                    float ap;
                    if constexpr (Geometry::asymmetric) {
                        float2 a=directed(b+m,c,1.f);
                        c_rad=fmaf(a.y,y2[m].v,c_rad); ap=a.x;
                    } else {
                        const float am = get_dA_i(b+m,c) + get_dj(b+m,c);
                        c_rad = fmaf(am * y2[m].v, dpr, c_rad);
                        ap = am * pr;
                    }
                    gux = fmaf(ap, y2[m].dx, gux);
                    guy = fmaf(ap, y2[m].dy, guy);
                    guz = fmaf(ap, y2[m].dz, guz);
                }
            }
        }

        // l = 3 (parity -1, symmetric early-exit!)
        if (lmax_pair >= 3) {
            Dn3<float> y3[7];
            eval_sh3_dn3(ux, uy, uz, y3);
            #pragma unroll
            for (int r = 0; r < Cfg::R3; ++r) {
                const int b = Cfg::OFF3 + 7 * r;
                const float pr = pv[Cfg::R0 + Cfg::R1 + Cfg::R2 + r];
                const float dpr = dpv[Cfg::R0 + Cfg::R1 + Cfg::R2 + r];
                #pragma unroll
                for (int m = 0; m < 7; ++m) {
                    const int c=Cfg::R0+Cfg::R1+Cfg::R2+r;
                    float ap;
                    if constexpr (Geometry::asymmetric) {
                        float2 a=directed(b+m,c,-1.f);
                        c_rad=fmaf(a.y,y3[m].v,c_rad); ap=a.x;
                    } else {
                        const float am = get_dA_i(b+m,c) - get_dj(b+m,c);
                        c_rad = fmaf(am * y3[m].v, dpr, c_rad);
                        ap = am * pr;
                    }
                    gux = fmaf(ap, y3[m].dx, gux);
                    guy = fmaf(ap, y3[m].dy, guy);
                    guz = fmaf(ap, y3[m].dz, guz);
                }
            }
        }

        // l = 4 (parity +1, symmetric early-exit!)
        if (lmax_pair >= 4) {
            Dn3<float> y4[9];
            eval_sh4_dn3(ux, uy, uz, y4);
            #pragma unroll
            for (int r = 0; r < Cfg::R4; ++r) {
                const int b = Cfg::OFF4 + 9 * r;
                const float pr = pv[Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + r];
                const float dpr = dpv[Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + r];
                #pragma unroll
                for (int m = 0; m < 9; ++m) {
                    const int c=Cfg::R0+Cfg::R1+Cfg::R2+Cfg::R3+r;
                    float ap;
                    if constexpr (Geometry::asymmetric) {
                        float2 a=directed(b+m,c,1.f);
                        c_rad=fmaf(a.y,y4[m].v,c_rad); ap=a.x;
                    } else {
                        const float am = get_dA_i(b+m,c) + get_dj(b+m,c);
                        c_rad = fmaf(am * y4[m].v, dpr, c_rad);
                        ap = am * pr;
                    }
                    gux = fmaf(ap, y4[m].dx, gux);
                    guy = fmaf(ap, y4[m].dy, guy);
                    guz = fmaf(ap, y4[m].dz, guz);
                }
            }
        }

        const float c_rad_r = c_rad * (native ? 2.0f * r2 * invr : dxf_dr);
        const float gdot = gux * ux + guy * uy + guz * uz;
        const float gx = fmaf(c_rad_r, ux, invr * (gux - gdot * ux));
        const float gy = fmaf(c_rad_r, uy, invr * (guy - gdot * uy));
        const float gz = fmaf(c_rad_r, uz, invr * (guz - gdot * uz));
        fx += gx; fy += gy; fz += gz;

        if constexpr (DO_VIRIAL) {
            w0 = fmaf(0.5f * gx, dx, w0); w1 = fmaf(0.5f * gy, dy, w1); w2 = fmaf(0.5f * gz, dz, w2);
            w3 = fmaf(0.5f * gx, dy, w3); w4 = fmaf(0.5f * gx, dz, w4); w5 = fmaf(0.5f * gy, dz, w5);
        }
    }

    auto hw_red = [&](float v) -> float {
        v += __shfl_xor_sync(hmask, v, 8);
        v += __shfl_xor_sync(hmask, v, 4);
        v += __shfl_xor_sync(hmask, v, 2);
        v += __shfl_xor_sync(hmask, v, 1);
        return v;
    };
    fx = hw_red(fx); fy = hw_red(fy); fz = hw_red(fz);
    if (k == 0) F_out[i] = make_float4(fx, fy, fz, 0.0f);
    if constexpr (DO_VIRIAL) {
        w0 = hw_red(w0); w1 = hw_red(w1); w2 = hw_red(w2);
        w3 = hw_red(w3); w4 = hw_red(w4); w5 = hw_red(w5);
        if (k == 0) {
            atomicAdd(&W_out[0], (double)w0); atomicAdd(&W_out[1], (double)w1); atomicAdd(&W_out[2], (double)w2);
            atomicAdd(&W_out[3], (double)w3); atomicAdd(&W_out[4], (double)w4); atomicAdd(&W_out[5], (double)w5);
        }
    }
}

// ============================================================================
// 3. Exact FP64 Host Reference Oracle for Gate 0B (used for FD gradcheck,
//    O(3) invariance, and Regime A vs B-PairGate vs B-Factorized parity)
// ============================================================================
template <int KIND>
inline void eval_s1_fp64_host(
    const PeriodicCell& cell, double rc1, double c_a1,
    const std::vector<int>& row1, const std::vector<uint32_t>& col1,
    const std::vector<int>& sp_lmax,
    const std::vector<double>& ez,          // [S * CG]
    const std::vector<CubicBinF64>& basis_f64, // [LUT_NI * 16]
    const double M_mix[24][S1_N_BASIS],
    const std::vector<double>& g_pair_f64,  // [n_pairs * 16]
    const std::vector<double>& W_inv,       // [S * RTOT * CG]
    double& E_tot_out,
    std::vector<double>& F_out)
{
    using Cfg = S1Cfg<KIND>;
    const int N = cell.N, S = cell.S;
    const double rc1_2 = rc1 * rc1;
    const double c_u1 = double(LUT_NI) * (1.0 + c_a1 * rc1_2) / rc1_2;

    std::vector<double> G1((size_t)N * Cfg::M1 * Cfg::CG, 0.0);
    std::vector<double> dG1((size_t)N * Cfg::M1 * Cfg::CG, 0.0);

    auto eval_rad_f64 = [&](int spi, int spj, int lk, double xi, double pv[Cfg::RTOT], double dpv[Cfg::RTOT]) {
        double bv[S1_N_BASIS], dbv[S1_N_BASIS];
        const int pid = sym_pair(spi, spj, S);
        for (int b = 0; b < S1_N_BASIS; ++b) {
            eval_cubic_f64(basis_f64[(size_t)lk * S1_N_BASIS + b], xi, bv[b], dbv[b]);
            double g = g_pair_f64[(size_t)pid * S1_N_BASIS + b];
            bv[b] *= g; dbv[b] *= g;
        }
        for (int r = 0; r < Cfg::RTOT; ++r) {
            double sv = 0.0, sdv = 0.0;
            for (int b = 0; b < S1_N_BASIS; ++b) {
                sv += M_mix[r][b] * bv[b];
                sdv += M_mix[r][b] * dbv[b];
            }
            pv[r] = sv; dpv[r] = sdv;
        }
    };

    // Pass 1: Forward G1
    for (int i = 0; i < N; ++i) {
        const int spi = cell.sp[i];
        const int lmax_i = sp_lmax[spi];
        const double rix = cell.pos[3*i+0], riy = cell.pos[3*i+1], riz = cell.pos[3*i+2];
        for (int e = row1[i]; e < row1[i + 1]; ++e) {
            const uint32_t eid = col1[e];
            const int j = (int)(eid >> 5), sc = (int)(eid & 31u);
            const double dx = (cell.pos[3*j+0] + cell.shifts[3*sc+0]) - rix;
            const double dy = (cell.pos[3*j+1] + cell.shifts[3*sc+1]) - riy;
            const double dz = (cell.pos[3*j+2] + cell.shifts[3*sc+2]) - riz;
            const double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 <= 1e-18 || r2 >= rc1_2) continue;
            const int spj = cell.sp[j];
            const double invr = 1.0 / std::sqrt(r2);
            const double ux = dx * invr, uy = dy * invr, uz = dz * invr;
            const double qv = 1.0 / (1.0 + c_a1 * r2);
            const double xf = c_u1 * r2 * qv;
            int lk = std::min(std::max((int)xf, 0), LUT_NI - 1);
            double xi = xf - (double)lk;

            double pv[Cfg::RTOT], dpv[Cfg::RTOT];
            eval_rad_f64(spi, spj, lk, xi, pv, dpv);

            double A[Cfg::M1] = {};
            for (int r = 0; r < Cfg::R0; ++r) A[r] = pv[r];
            for (int r = 0; r < Cfg::R1; ++r) {
                A[Cfg::OFF1 + 3*r + 0] = pv[Cfg::R0 + r] * ux;
                A[Cfg::OFF1 + 3*r + 1] = pv[Cfg::R0 + r] * uy;
                A[Cfg::OFF1 + 3*r + 2] = pv[Cfg::R0 + r] * uz;
            }
            double y2[5]; eval_sh2_val(ux, uy, uz, y2);
            for (int r = 0; r < Cfg::R2; ++r)
                for (int m = 0; m < 5; ++m) A[Cfg::OFF2 + 5*r + m] = pv[Cfg::R0 + Cfg::R1 + r] * y2[m];
            if (lmax_i >= 3) {
                double y3[7]; eval_sh3_val(ux, uy, uz, y3);
                for (int r = 0; r < Cfg::R3; ++r)
                    for (int m = 0; m < 7; ++m) A[Cfg::OFF3 + 7*r + m] = pv[Cfg::R0 + Cfg::R1 + Cfg::R2 + r] * y3[m];
            }
            if (lmax_i >= 4) {
                double y4[9]; eval_sh4_val(ux, uy, uz, y4);
                for (int r = 0; r < Cfg::R4; ++r)
                    for (int m = 0; m < 9; ++m) A[Cfg::OFF4 + 9*r + m] = pv[Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + r] * y4[m];
            }
            for (int c = 0; c < Cfg::CG; ++c) {
                const double ezc = ez[(size_t)spj * Cfg::CG + c];
                for (int m = 0; m < Cfg::M1; ++m)
                    G1[((size_t)i * Cfg::M1 + m) * Cfg::CG + c] += A[m] * ezc;
            }
        }
    }

    auto rad_of_m = [](int m) -> int {
        if (m < Cfg::OFF1) return m;
        if (m < Cfg::OFF2) return Cfg::R0 + (m - Cfg::OFF1) / 3;
        if (m < Cfg::OFF3) return Cfg::R0 + Cfg::R1 + (m - Cfg::OFF2) / 5;
        if (m < Cfg::OFF4) return Cfg::R0 + Cfg::R1 + Cfg::R2 + (m - Cfg::OFF3) / 7;
        return Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + (m - Cfg::OFF4) / 9;
    };

    E_tot_out = 0.0;
    for (int i = 0; i < N; ++i) {
        const int spi = cell.sp[i];
        for (int m = 0; m < Cfg::M1; ++m) {
            const int r = rad_of_m(m);
            for (int c = 0; c < Cfg::CG; ++c) {
                const double g = G1[((size_t)i * Cfg::M1 + m) * Cfg::CG + c];
                const double w = W_inv[((size_t)spi * Cfg::RTOT + r) * Cfg::CG + c];
                const double dg = w * g;
                dG1[((size_t)i * Cfg::M1 + m) * Cfg::CG + c] = dg;
                E_tot_out += 0.5 * g * dg;
            }
        }
    }

    // Pass 2: Zero-atomic symmetric force replay
    F_out.assign(3 * N, 0.0);
    for (int i = 0; i < N; ++i) {
        const int spi = cell.sp[i];
        const int lmax_i = sp_lmax[spi];
        const double rix = cell.pos[3*i+0], riy = cell.pos[3*i+1], riz = cell.pos[3*i+2];
        double fx = 0.0, fy = 0.0, fz = 0.0;
        for (int e = row1[i]; e < row1[i + 1]; ++e) {
            const uint32_t eid = col1[e];
            const int j = (int)(eid >> 5), sc = (int)(eid & 31u);
            const double dx = (cell.pos[3*j+0] + cell.shifts[3*sc+0]) - rix;
            const double dy = (cell.pos[3*j+1] + cell.shifts[3*sc+1]) - riy;
            const double dz = (cell.pos[3*j+2] + cell.shifts[3*sc+2]) - riz;
            const double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 <= 1e-18 || r2 >= rc1_2) continue;
            const int spj = cell.sp[j];
            const int lmax_pair = std::max(lmax_i, sp_lmax[spj]);
            const double invr = 1.0 / std::sqrt(r2);
            const double ux = dx * invr, uy = dy * invr, uz = dz * invr;
            const double qv = 1.0 / (1.0 + c_a1 * r2);
            const double xf = c_u1 * r2 * qv;
            int lk = std::min(std::max((int)xf, 0), LUT_NI - 1);
            double xi = xf - (double)lk;
            double dxf_dr = 2.0 * c_u1 * (r2 * invr) * qv * qv;

            double pv[Cfg::RTOT], dpv[Cfg::RTOT];
            eval_rad_f64(spi, spj, lk, xi, pv, dpv);

            auto dAi = [&](int m) -> double {
                double s = 0.0;
                for (int c = 0; c < Cfg::CG; ++c)
                    s += dG1[((size_t)i * Cfg::M1 + m) * Cfg::CG + c] * ez[(size_t)spj * Cfg::CG + c];
                return s;
            };
            auto dAj = [&](int m) -> double {
                double s = 0.0;
                for (int c = 0; c < Cfg::CG; ++c)
                    s += dG1[((size_t)j * Cfg::M1 + m) * Cfg::CG + c] * ez[(size_t)spi * Cfg::CG + c];
                return s;
            };

            double c_rad = 0.0, gux = 0.0, guy = 0.0, guz = 0.0;
            for (int r = 0; r < Cfg::R0; ++r) c_rad += (dAi(r) + dAj(r)) * dpv[r];
            for (int r = 0; r < Cfg::R1; ++r) {
                int b = Cfg::OFF1 + 3*r;
                double ax = dAi(b+0)-dAj(b+0), ay = dAi(b+1)-dAj(b+1), az = dAi(b+2)-dAj(b+2);
                c_rad += (ax*ux + ay*uy + az*uz) * dpv[Cfg::R0 + r];
                gux += ax * pv[Cfg::R0 + r]; guy += ay * pv[Cfg::R0 + r]; guz += az * pv[Cfg::R0 + r];
            }
            {
                Dn3<double> y2[5]; eval_sh2_dn3(ux, uy, uz, y2);
                for (int r = 0; r < Cfg::R2; ++r) {
                    int b = Cfg::OFF2 + 5*r;
                    double pr = pv[Cfg::R0 + Cfg::R1 + r], dpr = dpv[Cfg::R0 + Cfg::R1 + r];
                    for (int m = 0; m < 5; ++m) {
                        double am = dAi(b+m) + dAj(b+m);
                        c_rad += am * y2[m].v * dpr;
                        gux += am * pr * y2[m].dx; guy += am * pr * y2[m].dy; guz += am * pr * y2[m].dz;
                    }
                }
            }
            if (lmax_pair >= 3) {
                Dn3<double> y3[7]; eval_sh3_dn3(ux, uy, uz, y3);
                for (int r = 0; r < Cfg::R3; ++r) {
                    int b = Cfg::OFF3 + 7*r;
                    double pr = pv[Cfg::R0 + Cfg::R1 + Cfg::R2 + r], dpr = dpv[Cfg::R0 + Cfg::R1 + Cfg::R2 + r];
                    for (int m = 0; m < 7; ++m) {
                        double am = dAi(b+m) - dAj(b+m);
                        c_rad += am * y3[m].v * dpr;
                        gux += am * pr * y3[m].dx; guy += am * pr * y3[m].dy; guz += am * pr * y3[m].dz;
                    }
                }
            }
            if (lmax_pair >= 4) {
                Dn3<double> y4[9]; eval_sh4_dn3(ux, uy, uz, y4);
                for (int r = 0; r < Cfg::R4; ++r) {
                    int b = Cfg::OFF4 + 9*r;
                    double pr = pv[Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + r];
                    double dpr = dpv[Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + r];
                    for (int m = 0; m < 9; ++m) {
                        double am = dAi(b+m) + dAj(b+m);
                        c_rad += am * y4[m].v * dpr;
                        gux += am * pr * y4[m].dx; guy += am * pr * y4[m].dy; guz += am * pr * y4[m].dz;
                    }
                }
            }
            double c_rad_r = c_rad * dxf_dr;
            double gdot = gux*ux + guy*uy + guz*uz;
            fx += c_rad_r * ux + invr * (gux - gdot * ux);
            fy += c_rad_r * uy + invr * (guy - gdot * uy);
            fz += c_rad_r * uz + invr * (guz - gdot * uz);
        }
        F_out[3*i+0] = fx; F_out[3*i+1] = fy; F_out[3*i+2] = fz;
    }
}

} // namespace loup_f
