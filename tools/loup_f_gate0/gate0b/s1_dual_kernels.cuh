#pragma once
// ============================================================================
// s1_dual_kernels.cuh — Gate 0B Dual-Regime Stage-1 Kernels v2 (SASS-Optimized)
// across S1-A / S1-B / S1-C and S_cell in {3, 12, 30, 89}:
//   - S1-A: C_g=1, R=(8,6,4,4,2) [24], M1=92, dG1=192 B FP16 (92+pad+sig = 12 uint4)
//   - S1-B: C_g=1, R=(6,5,4,3,2) [20], M1=80, dG1=160 B FP16 (10 uint4) + 4 B sig[N]
//   - S1-C: C_g=2, R=(4,4,3,2,1) [14], M1=54, dG1=224 B FP16 (2 x 7 uint4 w/ sig)
//
// v2 Register & FMA Optimizations:
//   1. Never materializes pv[24]/dpv[24] upfront (saves 48 live regs!):
//      - Regime A evaluates each uint4 radial pair on-the-fly inside its l-block.
//      - Regime B computes modulated bv[16]/dbv[16] in 2-float chunks (4 temp regs
//        instead of 32 for pi0/pi1/pj0/pj1) and contracts M_mix[r] . bv/dbv inside
//        each l-block -> lmax < 3/4 skips R3/R4 M_mix contractions completely!
//   2. Streams eval_sh2_m_dn3 / eval_sh3_m_dn3 / eval_sh4_m_dn3 1 component at a
//      time (4 live regs instead of 20-36) -> clears the 128-reg occupancy cliff
//      (<= 96-112 regs, 2x occupancy on Ada/Ampere, STACK = 0 B)!
//
// References:
//   - LoupMD-tcunimp/src/tcunimp/tc_unimp_s1_kernels.cuh
// ============================================================================

#include "../common/cuda_helpers.cuh"
#include "../common/spline_lut.hpp"
#include "s1_sh4.cuh"

namespace loup_f {

static constexpr int S1_MAX_SP    = 96;
static constexpr int S1_N_BASIS   = 16; // 8 uint4 per bin -> 8 KB total shared basis LUT!
static constexpr int S1_RANK_FACT = 2;  // rank-2 per-element factorized gate -> 5.7 KB at S=89!

static constexpr int REGIME_A          = 0;
static constexpr int REGIME_B_PAIRGATE = 1;
static constexpr int REGIME_B_FACTOR   = 2;

template <int KIND> struct S1Cfg;

template <> struct S1Cfg<0> { // S1-A: 192 B FP16 dG1 (sig inline)
    static constexpr const char* NAME = "S1-A";
    static constexpr int CG = 1;
    static constexpr int R0 = 8, R1 = 6, R2 = 4, R3 = 4, R4 = 2;
    static constexpr int RTOT = 24, NU4 = 12;
    static constexpr int OFF1 = 8, OFF2 = 26, OFF3 = 46, OFF4 = 74;
    static constexpr int M1 = 92, M1_STR = 94, M1_U4 = 12;
    static constexpr bool SEP_SIG = false;
};

template <> struct S1Cfg<1> { // S1-B: 160 B FP16 dG1 + separate 4 B sig[N]
    static constexpr const char* NAME = "S1-B";
    static constexpr int CG = 1;
    static constexpr int R0 = 6, R1 = 5, R2 = 4, R3 = 3, R4 = 2;
    static constexpr int RTOT = 20, NU4 = 10;
    static constexpr int OFF1 = 6, OFF2 = 21, OFF3 = 41, OFF4 = 62;
    static constexpr int M1 = 80, M1_STR = 82, M1_U4 = 10;
    static constexpr bool SEP_SIG = true;
};

template <> struct S1Cfg<2> { // S1-C: C_g=2, 224 B FP16 dG1 (2 x 7 uint4, sig inline)
    static constexpr const char* NAME = "S1-C";
    static constexpr int CG = 2;
    static constexpr int R0 = 4, R1 = 4, R2 = 3, R3 = 2, R4 = 1;
    static constexpr int RTOT = 14, NU4 = 7;
    static constexpr int OFF1 = 4, OFF2 = 16, OFF3 = 31, OFF4 = 45;
    static constexpr int M1 = 54, M1_STR = 56, M1_U4 = 7;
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
// Streamed Regime-B modulated basis builder (no 32-reg pi/pj peak!)
// Modulates bv[b] *= g[b] (and dbv[b] *= g[b] if DER) in 2-float chunks.
// ============================================================================
__device__ __forceinline__ uint32_t u4_lane(uint4 u, int sub) {
    return (sub == 0) ? u.x : ((sub == 1) ? u.y : ((sub == 2) ? u.z : u.w));
}

template <int REGIME, bool DER>
__device__ __forceinline__ void eval_s1_basis_mod(
    int spi, int spj, int lk, float xi,
    const uint4* __restrict__ lut_basis_h16,
    const uint4* __restrict__ g_pair_h16,
    const uint4* __restrict__ psi_sp_h16,
    float bv[S1_N_BASIS],
    float dbv[S1_N_BASIS])
{
    const uint4* bbin = lut_basis_h16 + (size_t)lk * (S1_N_BASIS / 2);
    if constexpr (REGIME == REGIME_B_PAIRGATE) {
        const uint4* gp = g_pair_h16 + (size_t)sym_pair(spi, spj, d_S1C.n_sp) * 2;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 gu = __ldg(&gp[half]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int u = half * 4 + s;
                const float2 g2 = md_u2f2(u4_lane(gu, s));
                float v0, v1, dv0 = 0.f, dv1 = 0.f;
                if constexpr (DER) md_eval_h2_lut(__ldg(&bbin[u]), xi, v0, dv0, v1, dv1);
                else md_eval_h2_val(__ldg(&bbin[u]), xi, v0, v1);
                bv[2*u + 0] = v0 * g2.x;
                bv[2*u + 1] = v1 * g2.y;
                if constexpr (DER) {
                    dbv[2*u + 0] = dv0 * g2.x;
                    dbv[2*u + 1] = dv1 * g2.y;
                }
            }
        }
    } else {
        // Rank-2 factorized gate streamed 1 half-chunk (8 channels) at a time -> only 4 uint4 live!
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 pi0 = __ldg(&psi_sp_h16[spi * 4 + 0 + half]);
            const uint4 pj0 = __ldg(&psi_sp_h16[spj * 4 + 0 + half]);
            const uint4 pi1 = __ldg(&psi_sp_h16[spi * 4 + 2 + half]);
            const uint4 pj1 = __ldg(&psi_sp_h16[spj * 4 + 2 + half]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int u = half * 4 + s;
                const float2 a0 = md_u2f2(u4_lane(pi0, s));
                const float2 b0 = md_u2f2(u4_lane(pj0, s));
                const float2 a1 = md_u2f2(u4_lane(pi1, s));
                const float2 b1 = md_u2f2(u4_lane(pj1, s));
                const float gx = fmaf(a0.x, b0.x, a1.x * b1.x);
                const float gy = fmaf(a0.y, b0.y, a1.y * b1.y);
                float v0, v1, dv0 = 0.f, dv1 = 0.f;
                if constexpr (DER) md_eval_h2_lut(__ldg(&bbin[u]), xi, v0, dv0, v1, dv1);
                else md_eval_h2_val(__ldg(&bbin[u]), xi, v0, v1);
                bv[2*u + 0] = v0 * gx;
                bv[2*u + 1] = v1 * gy;
                if constexpr (DER) {
                    dbv[2*u + 0] = dv0 * gx;
                    dbv[2*u + 1] = dv1 * gy;
                }
            }
        }
    }
}

// On-the-fly single radial channel (val [+ der]) with ZERO upfront pv[24]/dpv[24] array!
// For Regime A, caches the most recently unpacked pair (2u, 2u+1) in 4 scalar regs.
template <int REGIME, bool DER>
struct RadStream {
    const uint4* bin_a;
    float xi;
    int cached_u;
    float c_v0, c_v1, c_dv0, c_dv1;
    float bv[REGIME == REGIME_A ? 1 : S1_N_BASIS];
    float dbv[(REGIME == REGIME_A || !DER) ? 1 : S1_N_BASIS];

    template <typename Cfg>
    __device__ __forceinline__ void init(
        int spi, int spj, int lk, float xi_in,
        const uint4* __restrict__ lut_pair_h16,
        const uint4* __restrict__ lut_basis_h16,
        const uint4* __restrict__ g_pair_h16,
        const uint4* __restrict__ psi_sp_h16)
    {
        xi = xi_in;
        cached_u = -1;
        c_v0 = c_v1 = c_dv0 = c_dv1 = 0.0f;
        if constexpr (REGIME == REGIME_A) {
            bin_a = lut_pair_h16 + ((size_t)sym_pair(spi, spj, d_S1C.n_sp) * LUT_NI + lk) * Cfg::NU4;
        } else {
            bin_a = nullptr;
            eval_s1_basis_mod<REGIME, DER>(spi, spj, lk, xi_in, lut_basis_h16, g_pair_h16, psi_sp_h16, bv, dbv);
        }
    }

    __device__ __forceinline__ void eval_r(int r, float& pr, float& dpr) {
        if constexpr (REGIME == REGIME_A) {
            const int u = r >> 1;
            if (u != cached_u) {
                if constexpr (DER) md_eval_h2_lut(__ldg(&bin_a[u]), xi, c_v0, c_dv0, c_v1, c_dv1);
                else md_eval_h2_val(__ldg(&bin_a[u]), xi, c_v0, c_v1);
                cached_u = u;
            }
            pr  = (r & 1) ? c_v1  : c_v0;
            if constexpr (DER) dpr = (r & 1) ? c_dv1 : c_dv0;
        } else {
            float sv = 0.0f, sdv = 0.0f;
            #pragma unroll
            for (int b = 0; b < S1_N_BASIS; ++b) {
                const float mrb = d_S1C.M_mix[r][b];
                sv = fmaf(mrb, bv[b], sv);
                if constexpr (DER) sdv = fmaf(mrb, dbv[b], sdv);
            }
            pr = sv;
            if constexpr (DER) dpr = sdv;
        }
    }
};

// ============================================================================
// 1. k_s1_dual_fwd v2: 64 thr/CTA (4 atoms/CTA, 16 lanes/atom), 0 B STACK,
//    0 SMEM atomics, per-Z lmax(Z) early-exit skips R3/R4 M_mix contractions!
// ============================================================================
template <int KIND, int REGIME>
__global__ void __launch_bounds__(64, 2) k_s1_dual_fwd(
    int N,
    const int* __restrict__ row1,
    const uint32_t* __restrict__ col1,
    const float4* __restrict__ pos_s,
    const uint4* __restrict__ lut_pair_h16,
    const uint4* __restrict__ lut_basis_h16,
    const uint4* __restrict__ g_pair_h16,
    const uint4* __restrict__ psi_sp_h16,
    const float* __restrict__ W_inv,        // [S * RTOT * CG]
    float* __restrict__ E1_out,             // [N]
    uint4* __restrict__ dG1_h16_out,        // [CG, N, M1_U4]
    float* __restrict__ dG1_sig_out)        // [N] (only when SEP_SIG = true)
{
    using Cfg = S1Cfg<KIND>;
    constexpr int M1     = Cfg::M1;
    constexpr int M1_STR = Cfg::M1_STR;
    constexpr int CG     = Cfg::CG;
    constexpr int N_TOT  = M1 * CG;
    constexpr int N_ACC  = (N_TOT + 15) / 16;

    union AtomSmem {
        float A[16][M1_STR];
        float G1[M1][CG];
    };
    __shared__ AtomSmem sm[4];

    const int a_slot = threadIdx.x >> 4;
    const int k      = threadIdx.x & 15;
    const int i      = (blockIdx.x << 2) + a_slot;
    const bool valid = (i < N);
    if (((blockIdx.x << 2) + (a_slot & ~1)) >= N) return;

    float4 ri = valid ? __ldg(&pos_s[i]) : make_float4(0.f, 0.f, 0.f, 0.f);
    int spi   = valid ? (int)__float_as_uint(ri.w) : d_S1C.n_sp;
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
            const uint32_t eid = __ldg(&col1[e_beg + off + k]);
            const int j  = (int)(eid >> 5);
            const int sc = (int)(eid & 31u);
            const float4 rj = __ldg(&pos_s[j]);
            const float4 sh = d_S1C.shifts[sc];
            const float dx = (rj.x + sh.x) - ri.x;
            const float dy = (rj.y + sh.y) - ri.y;
            const float dz = (rj.z + sh.z) - ri.z;
            const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            if (r2 > 1e-12f && r2 < rc1_2) {
                const int spj = (int)__float_as_uint(rj.w);
                spj_loc = spj;
                const float invr = rsqrtf(r2);
                const float ux = dx * invr, uy = dy * invr, uz = dz * invr;
                const float qv = md_rcp_nr(fmaf(c_a1, r2, 1.0f));
                const float xf = (c_u1 * r2) * qv;
                const int lk   = min(max((int)xf, 0), LUT_NI - 1);
                const float xi = xf - (float)lk;

                RadStream<REGIME, false> rs;
                rs.template init<Cfg>(spi, spj, lk, xi, lut_pair_h16, lut_basis_h16, g_pair_h16, psi_sp_h16);

                float* dst = sm[a_slot].A[k];
                float pr, dp_dum;
                // l = 0
                #pragma unroll
                for (int r = 0; r < Cfg::R0; ++r) {
                    rs.eval_r(r, pr, dp_dum);
                    dst[r] = pr;
                }
                // l = 1
                #pragma unroll
                for (int r = 0; r < Cfg::R1; ++r) {
                    rs.eval_r(Cfg::R0 + r, pr, dp_dum);
                    dst[Cfg::OFF1 + 3*r + 0] = pr * ux;
                    dst[Cfg::OFF1 + 3*r + 1] = pr * uy;
                    dst[Cfg::OFF1 + 3*r + 2] = pr * uz;
                }
                // l = 2
                {
                    float y2[5];
                    eval_sh2_val(ux, uy, uz, y2);
                    #pragma unroll
                    for (int r = 0; r < Cfg::R2; ++r) {
                        rs.eval_r(Cfg::R0 + Cfg::R1 + r, pr, dp_dum);
                        #pragma unroll
                        for (int m = 0; m < 5; ++m) dst[Cfg::OFF2 + 5*r + m] = pr * y2[m];
                    }
                }
                // l = 3 (early-exit skips BOTH SH3 and R3 M_mix contractions!)
                if (lmax_i >= 3) {
                    float y3[7];
                    eval_sh3_val(ux, uy, uz, y3);
                    #pragma unroll
                    for (int r = 0; r < Cfg::R3; ++r) {
                        rs.eval_r(Cfg::R0 + Cfg::R1 + Cfg::R2 + r, pr, dp_dum);
                        #pragma unroll
                        for (int m = 0; m < 7; ++m) dst[Cfg::OFF3 + 7*r + m] = pr * y3[m];
                    }
                }
                // l = 4 (early-exit skips BOTH SH4 and R4 M_mix contractions!)
                if (lmax_i >= 4) {
                    float y4[9];
                    eval_sh4_val(ux, uy, uz, y4);
                    #pragma unroll
                    for (int r = 0; r < Cfg::R4; ++r) {
                        rs.eval_r(Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + r, pr, dp_dum);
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
                    const int c = k & 1;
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
                if (k == Cfg::M1_U4 - 1) v[7] = sig_q;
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
// 2. k_s1_dual_bwd v2: 64 thr/CTA (4 atoms/CTA, 16 lanes/atom), ZERO FORCE ATOMICS,
//    0 B STACK, streamed per-l radial + single-component SH2/SH3/SH4 Dn3 ->
//    <= 96-112 regs across ALL layouts & regimes (2x SM occupancy on Ada/Ampere!)
// ============================================================================
template <int KIND, int REGIME, bool DO_VIRIAL>
__global__ void __launch_bounds__(64, 8) k_s1_dual_bwd(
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
    double* __restrict__ W_out)
{
    using Cfg = S1Cfg<KIND>;
    constexpr int M1    = Cfg::M1;
    constexpr int CG    = Cfg::CG;
    constexpr int M1_U4 = Cfg::M1_U4;

    __shared__ float sm_dG[4][CG][M1];
    // Transposed bank-conflict-free SMEM for Regime-B modulated basis (frees 32 regs/thread -> <= 96 regs!)
    __shared__ float sm_bv[REGIME == REGIME_A ? 1 : S1_N_BASIS][64];
    __shared__ float sm_dbv[REGIME == REGIME_A ? 1 : S1_N_BASIS][64];

    const int a_slot = threadIdx.x >> 4;
    const int k      = threadIdx.x & 15;
    const int i      = (blockIdx.x << 2) + a_slot;
    const bool valid = (i < N);
    if (((blockIdx.x << 2) + (a_slot & ~1)) >= N) return;

    float4 ri = valid ? __ldg(&pos_s[i]) : make_float4(0.f, 0.f, 0.f, 0.f);
    int spi   = valid ? (int)__float_as_uint(ri.w) : d_S1C.n_sp;
    const bool live_i = valid && (spi < d_S1C.n_sp);

    if (live_i) {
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

    #pragma unroll 1
    for (int e = e_beg + k; e < e_end; e += 16) {
        const uint32_t eid = __ldg(&col1[e]);
        const int j  = (int)(eid >> 5);
        const int sc = (int)(eid & 31u);
        const float4 rj = __ldg(&pos_s[j]);
        const float4 sh = d_S1C.shifts[sc];
        const float dx = (rj.x + sh.x) - ri.x;
        const float dy = (rj.y + sh.y) - ri.y;
        const float dz = (rj.z + sh.z) - ri.z;
        const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (r2 <= 1e-12f || r2 >= rc1_2) continue;

        const int spj = (int)__float_as_uint(rj.w);
        const int lmax_pair = max(lmax_i, d_S1C.sp_lmax[spj]);
        const float invr = rsqrtf(r2);
        const float ux = dx * invr, uy = dy * invr, uz = dz * invr;
        const float qv = md_rcp_nr(fmaf(c_a1, r2, 1.0f));
        const float xf = (c_u1 * r2) * qv;
        const int lk   = min(max((int)xf, 0), LUT_NI - 1);
        const float xi = xf - (float)lk;
        const float dxf_dr = (2.0f * c_u1) * (r2 * invr) * (qv * qv);

        const uint4* bin_a = nullptr;
        int cached_u = -1;
        float c_v0 = 0.f, c_v1 = 0.f, c_dv0 = 0.f, c_dv1 = 0.f;
        if constexpr (REGIME == REGIME_A) {
            bin_a = lut_pair_h16 + ((size_t)sym_pair(spi, spj, d_S1C.n_sp) * LUT_NI + lk) * Cfg::NU4;
        } else {
            const uint4* bbin = lut_basis_h16 + (size_t)lk * (S1_N_BASIS / 2);
            if constexpr (REGIME == REGIME_B_PAIRGATE) {
                const uint4* gp = g_pair_h16 + (size_t)sym_pair(spi, spj, d_S1C.n_sp) * 2;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 gu = __ldg(&gp[half]);
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int u = half * 4 + s;
                        const float2 g2 = md_u2f2(u4_lane(gu, s));
                        float v0, dv0, v1, dv1;
                        md_eval_h2_lut(__ldg(&bbin[u]), xi, v0, dv0, v1, dv1);
                        sm_bv[2*u + 0][threadIdx.x]  = v0  * g2.x;
                        sm_bv[2*u + 1][threadIdx.x]  = v1  * g2.y;
                        sm_dbv[2*u + 0][threadIdx.x] = dv0 * g2.x;
                        sm_dbv[2*u + 1][threadIdx.x] = dv1 * g2.y;
                    }
                }
            } else {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 pi0 = __ldg(&psi_sp_h16[spi * 4 + 0 + half]);
                    const uint4 pj0 = __ldg(&psi_sp_h16[spj * 4 + 0 + half]);
                    const uint4 pi1 = __ldg(&psi_sp_h16[spi * 4 + 2 + half]);
                    const uint4 pj1 = __ldg(&psi_sp_h16[spj * 4 + 2 + half]);
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int u = half * 4 + s;
                        const float2 a0 = md_u2f2(u4_lane(pi0, s));
                        const float2 b0 = md_u2f2(u4_lane(pj0, s));
                        const float2 a1 = md_u2f2(u4_lane(pi1, s));
                        const float2 b1 = md_u2f2(u4_lane(pj1, s));
                        const float gx = fmaf(a0.x, b0.x, a1.x * b1.x);
                        const float gy = fmaf(a0.y, b0.y, a1.y * b1.y);
                        float v0, dv0, v1, dv1;
                        md_eval_h2_lut(__ldg(&bbin[u]), xi, v0, dv0, v1, dv1);
                        sm_bv[2*u + 0][threadIdx.x]  = v0  * gx;
                        sm_bv[2*u + 1][threadIdx.x]  = v1  * gy;
                        sm_dbv[2*u + 0][threadIdx.x] = dv0 * gx;
                        sm_dbv[2*u + 1][threadIdx.x] = dv1 * gy;
                    }
                }
            }
        }
        auto eval_r = [&](int r, float& pr_o, float& dpr_o) {
            if constexpr (REGIME == REGIME_A) {
                const int u = r >> 1;
                if (u != cached_u) {
                    md_eval_h2_lut(__ldg(&bin_a[u]), xi, c_v0, c_dv0, c_v1, c_dv1);
                    cached_u = u;
                }
                pr_o  = (r & 1) ? c_v1  : c_v0;
                dpr_o = (r & 1) ? c_dv1 : c_dv0;
            } else {
                float sv = 0.0f, sdv = 0.0f;
                #pragma unroll 4
                for (int b = 0; b < S1_N_BASIS; ++b) {
                    const float mrb = d_S1C.M_mix[r][b];
                    sv  = fmaf(mrb, sm_bv[b][threadIdx.x],  sv);
                    sdv = fmaf(mrb, sm_dbv[b][threadIdx.x], sdv);
                }
                pr_o = sv; dpr_o = sdv;
            }
        };

        float ez_j[CG];
        #pragma unroll
        for (int c = 0; c < CG; ++c) ez_j[c] = d_S1C.ez[spj][c];

        auto get_dA_i = [&](int m) -> float {
            if constexpr (CG == 1) return sm_dG[a_slot][0][m] * ez_j[0];
            else return fmaf(sm_dG[a_slot][0][m], ez_j[0], sm_dG[a_slot][1][m] * ez_j[1]);
        };

        const uint4* dGj0 = dG1_h16_in + (size_t)j * M1_U4;
        const uint4* dGj1 = (CG > 1) ? (dG1_h16_in + ((size_t)N + j) * M1_U4) : nullptr;
        uint4 ulast0 = make_uint4(0u, 0u, 0u, 0u), ulast1 = make_uint4(0u, 0u, 0u, 0u);
        float sig_j0 = 0.f, sig_j1 = 0.f;
        if constexpr (Cfg::SEP_SIG) {
            sig_j0 = __ldg(&dG1_sig_in[j]) * ez_i[0];
        } else {
            ulast0 = __ldg(&dGj0[M1_U4 - 1]);
            sig_j0 = __half2float(__high2half(*reinterpret_cast<const __half2*>(&ulast0.w))) * ez_i[0];
            if constexpr (CG > 1) {
                ulast1 = __ldg(&dGj1[M1_U4 - 1]);
                sig_j1 = __half2float(__high2half(*reinterpret_cast<const __half2*>(&ulast1.w))) * ez_i[1];
            }
        }

        int cur_blk = -1;
        float blk_v[8] = {};
        auto get_dj = [&](int m) -> float {
            int b = m >> 3;
            if (b != cur_blk) {
                uint4 uv0 = (!Cfg::SEP_SIG && b == M1_U4 - 1) ? ulast0 : __ldg(&dGj0[b]);
                md_unpack_u4_scaled(uv0, sig_j0, blk_v);
                if constexpr (CG > 1) {
                    float tmp[8];
                    uint4 uv1 = (b == M1_U4 - 1) ? ulast1 : __ldg(&dGj1[b]);
                    md_unpack_u4_scaled(uv1, sig_j1, tmp);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) blk_v[t] += tmp[t];
                }
                cur_blk = b;
            }
            int t = m & 7;
            return (t==0)?blk_v[0]:(t==1)?blk_v[1]:(t==2)?blk_v[2]:(t==3)?blk_v[3]:
                   (t==4)?blk_v[4]:(t==5)?blk_v[5]:(t==6)?blk_v[6]:blk_v[7];
        };

        float c_rad = 0.0f, gux = 0.0f, guy = 0.0f, guz = 0.0f;
        float pr, dpr;

        // l = 0 (parity +1) — #pragma unroll 1 prevents cross-r hoisting -> <= 96 regs, STACK=0!
        #pragma unroll 1
        for (int r = 0; r < Cfg::R0; ++r) {
            eval_r(r, pr, dpr);
            c_rad = fmaf(get_dA_i(r) + get_dj(r), dpr, c_rad);
        }

        // l = 1 (parity -1)
        #pragma unroll 1
        for (int r = 0; r < Cfg::R1; ++r) {
            eval_r(Cfg::R0 + r, pr, dpr);
            const int b = Cfg::OFF1 + 3 * r;
            const float ax = get_dA_i(b+0) - get_dj(b+0);
            const float ay = get_dA_i(b+1) - get_dj(b+1);
            const float az = get_dA_i(b+2) - get_dj(b+2);
            c_rad = fmaf(fmaf(ax, ux, fmaf(ay, uy, az * uz)), dpr, c_rad);
            gux = fmaf(ax, pr, gux); guy = fmaf(ay, pr, guy); guz = fmaf(az, pr, guz);
        }

        // Helper: accumulate 1 single-component Dn3 into (sv, gx, gy, gz) with only 4 live regs!
        auto acc_dn = [&](float am, const Dn3<float>& ym, float& sv, float& ax, float& ay, float& az) {
            sv = fmaf(am, ym.v, sv);
            ax = fmaf(am, ym.dx, ax);
            ay = fmaf(am, ym.dy, ay);
            az = fmaf(am, ym.dz, az);
        };

        // l = 2 (parity +1, streamed single-component SH2 -> 4 live Dn3 regs!)
        #pragma unroll 1
        for (int r = 0; r < Cfg::R2; ++r) {
            eval_r(Cfg::R0 + Cfg::R1 + r, pr, dpr);
            const int b = Cfg::OFF2 + 5 * r;
            float sv = 0.f, ax = 0.f, ay = 0.f, az = 0.f;
            acc_dn(get_dA_i(b+0) + get_dj(b+0), eval_sh2_m_dn3<0>(ux, uy, uz), sv, ax, ay, az);
            acc_dn(get_dA_i(b+1) + get_dj(b+1), eval_sh2_m_dn3<1>(ux, uy, uz), sv, ax, ay, az);
            acc_dn(get_dA_i(b+2) + get_dj(b+2), eval_sh2_m_dn3<2>(ux, uy, uz), sv, ax, ay, az);
            acc_dn(get_dA_i(b+3) + get_dj(b+3), eval_sh2_m_dn3<3>(ux, uy, uz), sv, ax, ay, az);
            acc_dn(get_dA_i(b+4) + get_dj(b+4), eval_sh2_m_dn3<4>(ux, uy, uz), sv, ax, ay, az);
            c_rad = fmaf(sv, dpr, c_rad);
            gux = fmaf(ax, pr, gux); guy = fmaf(ay, pr, guy); guz = fmaf(az, pr, guz);
        }

        // l = 3 (parity -1, symmetric early-exit skips BOTH SH3 and R3 M_mix contractions!)
        if (lmax_pair >= 3) {
            #pragma unroll 1
            for (int r = 0; r < Cfg::R3; ++r) {
                eval_r(Cfg::R0 + Cfg::R1 + Cfg::R2 + r, pr, dpr);
                const int b = Cfg::OFF3 + 7 * r;
                float sv = 0.f, ax = 0.f, ay = 0.f, az = 0.f;
                acc_dn(get_dA_i(b+0) - get_dj(b+0), eval_sh3_m_dn3<0>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+1) - get_dj(b+1), eval_sh3_m_dn3<1>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+2) - get_dj(b+2), eval_sh3_m_dn3<2>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+3) - get_dj(b+3), eval_sh3_m_dn3<3>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+4) - get_dj(b+4), eval_sh3_m_dn3<4>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+5) - get_dj(b+5), eval_sh3_m_dn3<5>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+6) - get_dj(b+6), eval_sh3_m_dn3<6>(ux, uy, uz), sv, ax, ay, az);
                c_rad = fmaf(sv, dpr, c_rad);
                gux = fmaf(ax, pr, gux); guy = fmaf(ay, pr, guy); guz = fmaf(az, pr, guz);
            }
        }

        // l = 4 (parity +1, symmetric early-exit skips BOTH SH4 and R4 M_mix contractions!)
        if (lmax_pair >= 4) {
            #pragma unroll 1
            for (int r = 0; r < Cfg::R4; ++r) {
                eval_r(Cfg::R0 + Cfg::R1 + Cfg::R2 + Cfg::R3 + r, pr, dpr);
                const int b = Cfg::OFF4 + 9 * r;
                float sv = 0.f, ax = 0.f, ay = 0.f, az = 0.f;
                acc_dn(get_dA_i(b+0) + get_dj(b+0), eval_sh4_m_dn3<0>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+1) + get_dj(b+1), eval_sh4_m_dn3<1>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+2) + get_dj(b+2), eval_sh4_m_dn3<2>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+3) + get_dj(b+3), eval_sh4_m_dn3<3>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+4) + get_dj(b+4), eval_sh4_m_dn3<4>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+5) + get_dj(b+5), eval_sh4_m_dn3<5>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+6) + get_dj(b+6), eval_sh4_m_dn3<6>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+7) + get_dj(b+7), eval_sh4_m_dn3<7>(ux, uy, uz), sv, ax, ay, az);
                acc_dn(get_dA_i(b+8) + get_dj(b+8), eval_sh4_m_dn3<8>(ux, uy, uz), sv, ax, ay, az);
                c_rad = fmaf(sv, dpr, c_rad);
                gux = fmaf(ax, pr, gux); guy = fmaf(ay, pr, guy); guz = fmaf(az, pr, guz);
            }
        }

        const float c_rad_r = c_rad * dxf_dr;
        const float gdot = fmaf(gux, ux, fmaf(guy, uy, guz * uz));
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
// 3. Exact FP64 Host Reference Oracle for Gate 0B (unchanged contract)
// ============================================================================
template <int KIND>
inline void eval_s1_fp64_host(
    const PeriodicCell& cell, double rc1, double c_a1,
    const std::vector<int>& row1, const std::vector<uint32_t>& col1,
    const std::vector<int>& sp_lmax,
    const std::vector<double>& ez,
    const std::vector<CubicBinF64>& basis_f64,
    const double M_mix[24][S1_N_BASIS],
    const std::vector<double>& g_pair_f64,
    const std::vector<double>& W_inv,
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
