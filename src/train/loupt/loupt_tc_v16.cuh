#pragma once
// Loup-T V16: the candidate student's fused force pass (1 Dec 2026).
//   layer 0 (MicroHop-L, compressed --l0-c C0): s_j[c] = sum_{k: r_jk < r0} sum_n W0s[c][z_k][n] phi0_n(r_jk)
//       (W0s = kL0Q Wl0, standard envelope at r0; no dipole features)
//   layer 1 (VT16 shapes: C 16, K2 8, H 32, lmax 2): G_i[lm][f][n] over list1 (r < rc1) with sender columns
//       f < S one-hot species and f = S + c the features phi_n(r_ij) s_j[c] (C1 sees S + C0 blocks of nb rows)
//   layer 2 (B2-V v3 with Cm 16, Cv in {4, 8}, H2 32) over list2 (r < rc2) with a flat-top switch from ron2
// Six kernels per force pass, forces assembled in the kernels (ASM 1):
//   kt_v16_k0   s_j (8 lanes an atom), zeroes dDs
//   kt_v16_k1   L1 edges -> G (feature blocks staged as phi s_j) + dense forward -> E1, xm (FP16), vs (FP16), vr
//   kt_v16_k2   layer-2 gather + head 2 (generated from kt_b2v_k2: H 32, flat-top radial)  [loupt_tc_v16_l2.cuh]
//   kt_v16_k2b  layer-2 forces + xmb / vsb (generated from kt_b2v_k2b: flat-top radial)  [loupt_tc_v16_l2.cuh]
//   kt_v16_k2h / kt_v16_k2bh  the same with two atoms a warp, Cv 4 (inner lists of ~16 edges)  [loupt_tc_v16_l2h.cuh]
//   kt_v16_k3   Z1b (xmb Wx) + L1 dense reverse -> dG + L1 edges backward; dE/ds_j into dDs (atomics)
//   kt_v16_k0b  layer-0 forces from dDs (8 lanes an atom, gather over the symmetric list, no atomics)

#include "loupt_tc_b2v.cuh"
#include "loupt_tc_b2vt_c16.cuh"
#include "loupt_tc_k3g_gen.cuh"

namespace loupt {
namespace tc {

// -DLOUPT_TC_PROF: per-phase warp cycles of kt_v16_k1 (g_tc_prof[4..9]) and kt_v16_k3 ([10..15]), summed in registers and
// added once a warp (diagnostic builds only: the clock reads order the instructions around them)
#ifdef LOUPT_TC_PROF
#define V16P_INIT                       \
    long long tp_ = clock64();          \
    unsigned long long pa_[6] = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
#define V16P(k)                                         \
    {                                                   \
        const long long t_ = clock64();                 \
        pa_[k] += (unsigned long long)(t_ - tp_);       \
        tp_ = t_;                                       \
    }
#define V16P_FLUSH(base)                                                          \
    if (lane == 0) {                                                              \
        atomicAdd(&g_tc_prof[(base) + 0], pa_[0]); atomicAdd(&g_tc_prof[(base) + 1], pa_[1]); \
        atomicAdd(&g_tc_prof[(base) + 2], pa_[2]); atomicAdd(&g_tc_prof[(base) + 3], pa_[3]); \
        atomicAdd(&g_tc_prof[(base) + 4], pa_[4]); atomicAdd(&g_tc_prof[(base) + 5], pa_[5]); \
    }
#else
#define V16P_INIT
#define V16P(k)
#define V16P_FLUSH(base)
#endif

// 16-byte asynchronous global -> shared copies (sm_80+): the copy of a tile's G overlaps k3's first dense steps
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr(s)), "l"(g));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

struct TcW2v16 {
    TcW l1;              // C1[l]: [S][SNP(Fc nb)/16 ks][2 nt][32], C1T[l]: [S][1 ks][SNP/8 nt][32]; l1.rc = rc1
    float rc2, ron2;      // layer-2 cutoff and flat-top start (0: the standard envelope)
    float r0;             // layer-0 cutoff
    const float* W0s;     // [C0][4][4] = kL0Q Wl0[c][Sp' + s nb0 + n], zero past S / nb0 (Sp' = S with --l0-cs, else 0)
    const float* W0b;     // --l0-cs: [C0][4] = Wl0[c][s], s_j's sender-species term (the one-hot mixed in); else null
    const void* WxT;      // [32 (H)][16 (Cm)]
    const void* Wx;       // [16][32]
    const void* WvT;      // [16][2 CV] = [Wvs^T | Wvr^T]
    const void* Wv;       // [2 CV (pad 16)][16]
    const void* W3T;      // [32 + D2P][32]
    const void* W3;       // [32][32 + D2P]
    const float* bx;      // [S * 16]
    const float* W2;      // [NB * 16]
    const float *Wvd, *Wvt, *Wvl, *Wvg;  // [NB * CV]
    const float* alpha2;  // [S * 32]
    const float* u2;      // [S * 32]
    // OPT & 64 (softnorm 0 only): Wp and Wv folded into C1, so P / Q and vr come from G in one product each
    // OPT & 128 (--k3-paths 1, K3 8): C1F[1] has 4 n tiles (P | Q | P112 | Q112), C1F[2] 3 (P | Q | R112), and C1FT[l]
    // 2 k steps (K = 32: the same columns, R112's padded with zero rows)
    const void* C1F[4];   // l 1, 2: [S][SNP/16 ks][2 nt][32]   B = C1_l[z] Wp_l^T        [K = sn][N = p]
    const void* C1FT[4];  // l 1, 2: [S][1 ks][SNP/8 nt][32]    B = (C1_l[z] Wp_l^T)^T    [K = p][N = sn]
    const void* C1V;      // [S][SNP/16 ks][2 CV/8 nt][32]      B = C1_1[z] WvT           [K = sn][N = 2 CV]
    const void* C1VT;     // [S][1 ks][SNP/8 nt][32]            B = (C1_1[z] WvT)^T       [K = 2 CV (pad 16)][N = sn]
    float ron_ang, rc_ang;  // A4 shell (OPT & 16384): list 1's l >= 1 harmonics times s(r), 1 below ron_ang, 0 at rc_ang
    int ang_lm0;            // L_min^2 of --rc-ang-lmin (1: l >= 1); 4 selects the OPT & 32768 kernels (band on l >= 2)
};

struct TcB2v16Bufs {
    __half* dGh;     // [ntile * G_H]
    __half* dGl;     // [ntile * G_H]
    float* dFeat;    // [ntile * DT * 4 * 32] (DT 4; 5 with OPT & 128)
    float* dF0;      // [ntile * 4 * 32]
    float* dSilud;   // [ntile * 4 * 4 * 32]
    uint32_t* dHhh;  // [ntile * 2 * 4 * 32]
    uint32_t* dHhl;  // [ntile * 2 * 4 * 32]
    float* dHb;      // [ntile * 4 * 4 * 32]
    __half* dSend;   // [N * SSTR] FP16: [0..15] xm (+ bx), [16 + m CV + k] vs[m][k]
    __half* dRecvB;  // [N * RSTR] FP16
    float* dXmb;     // [N * 16]
    float* dVr;      // [N * 3 * CV]
    float* dVsb;     // [N * 3 * CV]
    float* dVrb;     // [N * 3 * CV]
    float* dS0;      // [N * C0]  layer-0 features s_j
    float* dDs;      // [N * C0]  dE / ds_j
    float* dAdj;     // [ntile * 15 * 4 * 32] k3 scratch: the (1 2 3) triple's adjoints of P1 / P2 / P3 (OPT & 512)
    // pk (LOUPT_V16_PACK, Cv 4, the PL + P3 k2h and k2bp forms only; 2 Dec 2026): lane-owned 16-byte slots, so a
    // layer-2 lane reads its share of a row in one or two loads instead of 5 / 8 (LoupMD's I_pack4 rows):
    //   dSend  slot k (halves 8k .. 8k + 7):  xm[4k .. 4k + 3], xm[k] (copy), vs[0][k], vs[1][k], vs[2][k]
    //   dRecvB slot k (halves 8k .. 8k + 7):  mb[4k .. 4k + 3], md[k], d1b[0][k], d1b[1][k], d1b[2][k];
    //          halves 32 + 4k .. + 3:          d2b[0][k], d2b[1][k], d2b[2][k], 0
    // k1 writes xm and vs; the xm[k] copies are written by k2h for its own atoms (in k1 they made it spill 16 B, sm_80
    // lmax 2 OPT 451), and k2h's own gathers take xm[k] from the edge group's first lane by shuffle (v16_pk_xk); k2bp,
    // after k2h, reads the copies (the shuffle cost it 0.15 ns on the A100). lmax 2 only (see tc_v16_go).
    int pk;
    float* dG0;   // A4 shell (LOUPT_V16_SHELL): [N * C0 NB] the shell's l = 0 row of G (kt_v16_shell_f; k1 adds it)
    float* dDG0;  // [N * C0 NB] dE / dG's l = 0 row (k3 writes it; kt_v16_shell_b reads it)
    // [N] the ZBL switch weight sw_i (tc_v16_go sets it): the one-layer k3 (ONE) seeds its head backward with
    // scale sw_i u1, as k_frame_reduce weights Eml by sw_i (two layers: kt_v16_k2's dHb carries it)
    const float* sw;
};
// packed dSend positions (pk): xm[c]; vs[m][k]
__device__ __forceinline__ int v16_pk_xm(int c) { return 8 * (c >> 2) + (c & 3); }
__device__ __forceinline__ int v16_pk_vs(int m, int k) { return 8 * k + 5 + m; }
// xm[k4] of the row whose slot-k4 xm halves this lane holds (xu: xm[4 k4 .. 4 k4 + 3]); gm: the 4 lanes of the edge
__device__ __forceinline__ __half v16_pk_xk(uint2 xu, int lane, unsigned gm) {
    const int src = lane & ~3, k4 = lane & 3;
    const uint32_t a = __shfl_sync(gm, xu.x, src), b = __shfl_sync(gm, xu.y, src);
    const uint32_t w = (k4 & 2) ? b : a;
    const __half2 h = *reinterpret_cast<const __half2*>(&w);
    return (k4 & 1) ? __high2half(h) : __low2half(h);
}

// radial basis with the trainer's flat-top switch (ron > 0: env = 1 - 10u^3 + 15u^4 - 6u^5, u = (r - ron) / (rc - ron),
// iwid = 1 / (rc - ron); the Chebyshev argument stays t = r / rc); ron = 0: the standard envelope
template <int NB = kNB>
__device__ __forceinline__ void radial_val_tc_ft(float r, float irc, float ron, float iwid, float warp, float (&phi)[kMaxNB]) {
    float t = r * irc;
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    float env;
    if (ron > 0.0f) {
        float u = (r - ron) * iwid;
        u = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
        env = 1.0f - u * u * u * (10.0f - u * (15.0f - 6.0f * u));
    } else {
        const float t2 = t * t, t4 = t2 * t2, t5 = t4 * t;
        env = (t < 1.0f) ? (1.0f - t5 * (21.0f - t * (35.0f - 15.0f * t))) : 0.0f;
    }
    const float iden = fast_rcp(1.0f + warp * t);
    const float w = ((1.0f + warp) * t) * iden;
    const float x = 2.0f * w - 1.0f;
    float tm2 = 1.0f, tm1 = x;
    phi[0] = env;
    phi[1] = x * env;
#pragma unroll
    for (int n = 2; n < NB; ++n) {
        const float tn = 2.0f * x * tm1 - tm2;
        tm2 = tm1; tm1 = tn;
        phi[n] = tn * env;
    }
}
template <int NB = kNB>
__device__ __forceinline__ void radial_tc_ft(float r, float irc, float ron, float iwid, float warp, float (&phi)[kMaxNB],
                                             float (&dphi)[kMaxNB]) {
    float t = r * irc;
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    float env, denv;  // denv = d env / dr
    if (ron > 0.0f) {
        float u = (r - ron) * iwid;
        u = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
        const float omu = 1.0f - u;
        env = 1.0f - u * u * u * (10.0f - u * (15.0f - 6.0f * u));
        denv = -30.0f * u * u * omu * omu * iwid;
    } else {
        const float t2 = t * t, t4 = t2 * t2, t5 = t4 * t, omt = 1.0f - t;
        env = (t < 1.0f) ? (1.0f - t5 * (21.0f - t * (35.0f - 15.0f * t))) : 0.0f;
        denv = (t < 1.0f) ? (-105.0f * t4 * omt * omt * irc) : 0.0f;
    }
    const float iden = fast_rcp(1.0f + warp * t);
    const float w = ((1.0f + warp) * t) * iden;
    const float dw = ((1.0f + warp) * iden) * iden;
    const float x = 2.0f * w - 1.0f, dx_env_irc = 2.0f * dw * env * irc;
    float tm2 = 1.0f, tm1 = x, dm2 = 0.0f, dm1 = 1.0f;
    phi[0] = env;
    dphi[0] = denv;
    phi[1] = x * env;
    dphi[1] = dx_env_irc + x * denv;
#pragma unroll
    for (int n = 2; n < NB; ++n) {
        const float tn = 2.0f * x * tm1 - tm2;
        const float dn = 2.0f * tm1 + 2.0f * x * dm1 - dm2;
        tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
        phi[n] = tn * env;
        dphi[n] = dn * dx_env_irc + tn * denv;
    }
}

// stage one edge (lane = edge): Y as stage_edge; the Phi row has S + C0 blocks of NB: block s (sender species) = phi,
// blocks S + c = phi s_j[c], the rest zero. Inactive lanes have phi = 0 (and s = -1). PF: the Phi row's split (PE by
// default; kt_v16_k1 at PE < 3 uses Phi as the B operand without its low halves, so it stages Phi rounded to nearest,
// PF 1: the split's high half alone is Phi truncated toward zero)
template <int L, int S, int C0, int PE, int NB, int PF = PE>
__device__ __forceinline__ void stage_edge_v16(const Stg<L, S + C0, NB>& st, int e, const float (&Y)[16], const float* phi, int s,
                                               const float* sj) {
    using Sh = TcShape<L, S + C0, NB>;
    uint32_t h[8], l[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (2 * k < Sh::NLM) split<PE>(Y[2 * k], Y[2 * k + 1], h[k], l[k]);
        else h[k] = l[k] = 0u;
    }
    *reinterpret_cast<uint4*>(st.yh(e, 0)) = make_uint4(h[0], h[1], h[2], h[3]);
    *reinterpret_cast<uint4*>(st.yh(e, 8)) = make_uint4(h[4], h[5], h[6], h[7]);
    if constexpr (PE >= 2) {
        *reinterpret_cast<uint4*>(st.yl(e, 0)) = make_uint4(l[0], l[1], l[2], l[3]);
        *reinterpret_cast<uint4*>(st.yl(e, 8)) = make_uint4(l[4], l[5], l[6], l[7]);
    }
    // block b's halves: (n 0, 1) and (n 2, 3) [and (4, 5), (6, 7) for NB 8]
    if constexpr (NB == 8) {
        uint32_t ph[4], pl[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) split<PF>(phi[2 * k], phi[2 * k + 1], ph[k], pl[k]);
#pragma unroll
        for (int sb = 0; sb < Sh::NTS; ++sb) {
            uint4 vh = make_uint4(0u, 0u, 0u, 0u), vl = make_uint4(0u, 0u, 0u, 0u);
            if (sb < S) {
                if (sb == s) { vh = make_uint4(ph[0], ph[1], ph[2], ph[3]); vl = make_uint4(pl[0], pl[1], pl[2], pl[3]); }
            } else if (sb < S + C0) {
                const float q = sj[sb - S];
                uint32_t a[4], c[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) split<PF>(phi[2 * k] * q, phi[2 * k + 1] * q, a[k], c[k]);
                vh = make_uint4(a[0], a[1], a[2], a[3]); vl = make_uint4(c[0], c[1], c[2], c[3]);
            }
            *reinterpret_cast<uint4*>(st.fh(e, 8 * sb)) = vh;
            if constexpr (PF >= 2) *reinterpret_cast<uint4*>(st.fl(e, 8 * sb)) = vl;
        }
    } else {  // NB == 4: blocks 2 sb and 2 sb + 1 in one 8-half chunk
        uint32_t ph[2], pl[2];
        split<PF>(phi[0], phi[1], ph[0], pl[0]);
        split<PF>(phi[2], phi[3], ph[1], pl[1]);
        auto blk = [&](int bk, uint32_t& h0, uint32_t& h1, uint32_t& l0, uint32_t& l1) {
            h0 = h1 = l0 = l1 = 0u;
            if (bk < S) {
                if (bk == s) { h0 = ph[0]; h1 = ph[1]; l0 = pl[0]; l1 = pl[1]; }
            } else if (bk < S + C0) {
                const float q = sj[bk - S];
                split<PF>(phi[0] * q, phi[1] * q, h0, l0);
                split<PF>(phi[2] * q, phi[3] * q, h1, l1);
            }
        };
#pragma unroll
        for (int sb = 0; sb < Sh::NTS; ++sb) {
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            blk(2 * sb, a0, a1, c0, c1);
            blk(2 * sb + 1, a2, a3, c2, c3);
            *reinterpret_cast<uint4*>(st.fh(e, 8 * sb)) = make_uint4(a0, a1, a2, a3);
            if constexpr (PF >= 2) *reinterpret_cast<uint4*>(st.fl(e, 8 * sb)) = make_uint4(c0, c1, c2, c3);
        }
    }
}

// --k3-paths 1 (OPT & 128): the three-body feature T = p^T M(r) q a k, with M(r) = sum_m r_m E_m the trainer's l2mat (the
// symmetric traceless matrix of r's 5 l = 2 components); s_m = p^T E_m q, so T = sum_m r_m s_m (4 pairs a thread: the
// accumulator layout's atoms g8, g8 + 8 and columns 2 t4, 2 t4 + 1)
__device__ __forceinline__ void k3_smat(const float (&p)[3][4], const float (&q)[3][4], float (&sm)[5][4]) {
    const float is2 = 0.70710678118654752440f, is6 = 0.40824829046386301637f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float p0 = p[0][e], p1 = p[1][e], p2 = p[2][e], q0 = q[0][e], q1 = q[1][e], q2 = q[2][e];
        sm[0][e] = is2 * (p0 * q2 + p2 * q0);
        sm[1][e] = is2 * (p0 * q1 + p1 * q0);
        sm[2][e] = is6 * (2.0f * p1 * q1 - p0 * q0 - p2 * q2);
        sm[3][e] = is2 * (p1 * q2 + p2 * q1);
        sm[4][e] = is2 * (p2 * q2 - p0 * q0);
    }
}
// T's adjoints with respect to p and q: pb = x M(r) q, qb = x M(r) p (M symmetric)
__device__ __forceinline__ void k3_mvec(const float (&r)[5][4], const float (&x)[4], const float (&p)[3][4], const float (&q)[3][4],
                                        float (&pb)[3][4], float (&qb)[3][4]) {
    const float is2 = 0.70710678118654752440f, is6 = 0.40824829046386301637f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float r0 = r[0][e], r1 = r[1][e], r2 = r[2][e], r3 = r[3][e], r4 = r[4][e], xe = x[e];
        const float m00 = -is6 * r2 - is2 * r4, m11 = 2.0f * is6 * r2, m22 = -is6 * r2 + is2 * r4;
        const float m01 = is2 * r1, m02 = is2 * r0, m12 = is2 * r3;
        const float p0 = p[0][e], p1 = p[1][e], p2 = p[2][e], q0 = q[0][e], q1 = q[1][e], q2 = q[2][e];
        pb[0][e] = xe * (m00 * q0 + m01 * q1 + m02 * q2);
        pb[1][e] = xe * (m01 * q0 + m11 * q1 + m12 * q2);
        pb[2][e] = xe * (m02 * q0 + m12 * q1 + m22 * q2);
        qb[0][e] = xe * (m00 * p0 + m01 * p1 + m02 * p2);
        qb[1][e] = xe * (m01 * p0 + m11 * p1 + m12 * p2);
        qb[2][e] = xe * (m02 * p0 + m12 * p1 + m22 * p2);
    }
}

// --k3-paths 3 (OPT & 256): tr(M(a)^3) = sum_m a_m g_m with g_m = <M(a)^2, E_m>; its adjoint is 3 x g_m
__device__ __forceinline__ void k3_a2g(const float (&a)[5][4], float (&g)[5][4]) {
    const float is2 = 0.70710678118654752440f, is6 = 0.40824829046386301637f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float a0 = a[0][e], a1 = a[1][e], a2 = a[2][e], a3 = a[3][e], a4 = a[4][e];
        const float m00 = -is6 * a2 - is2 * a4, m11 = 2.0f * is6 * a2, m22 = -is6 * a2 + is2 * a4;
        const float m01 = is2 * a1, m02 = is2 * a0, m12 = is2 * a3;
        const float s00 = m00 * m00 + m01 * m01 + m02 * m02, s11 = m01 * m01 + m11 * m11 + m12 * m12;
        const float s22 = m02 * m02 + m12 * m12 + m22 * m22;
        const float s01 = m00 * m01 + m01 * m11 + m02 * m12, s02 = m00 * m02 + m01 * m12 + m02 * m22;
        const float s12 = m01 * m02 + m11 * m12 + m12 * m22;
        g[0][e] = 2.0f * is2 * s02;
        g[1][e] = 2.0f * is2 * s01;
        g[2][e] = is6 * (2.0f * s11 - s00 - s22);
        g[3][e] = 2.0f * is2 * s12;
        g[4][e] = is2 * (s22 - s00);
    }
}

// Index list (2 Dec 2026): an edge as 4 B (sender << 5 | image code) instead of a 16 B float4; its vector is rebuilt from
// the positions (16 B an atom, L2-resident) and a table of at most 32 lattice shifts. Above ~100K atoms the float4 lists
// stream from DRAM in every kernel that walks them (k0 / k0b at 164K atoms: ~400 B an atom, x3 against 40K).
struct V16Il {
    const unsigned* il;  // [E] sender << 5 | code
    const float4* pos;   // [N] x, y, z, species (as bits)
    const float4* sh;    // [32] shift vectors
};
// F[3 j .. 3 j + 2] += (x, y, z). On sm_90+ (H100 / H200, B200, sm_120) one of the three adds is a vector add of two
// floats (red.global.add.v2.f32, which needs 8-byte alignment): (x, y) for even j, (y, z) for odd j, so two atomics instead
// of three with F's layout unchanged (3 Dec 2026). Earlier GPUs: three scalar atomics. L: the calling instance's lmax; on
// sm_100 the lmax 2 instances keep three scalar atomics (B200 round g: k3 1.063 -> 1.044 ns without the vector add at
// lmax 2, lmax 3 a tie, the lmax 1 demo +1%).
#ifndef LOUPT_K3_TWO_MINL
#define LOUPT_K3_TWO_MINL 2
#endif
template <int L = 0>
__device__ __forceinline__ void v16_add3(float* F, int j, float x, float y, float z) {
    float* p = F + 3 * (size_t)j;
#ifdef V16_ABL_NOATOM  // timing ablation only (wrong forces): every v16_add3 atomic kept out, an upper bound of what
    if (__float_as_uint(x + y + z) != 0x7fc00123u) return;  // cluster-local force sums could save
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    constexpr bool v2 = L != 2;
#else
    constexpr bool v2 = true;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(LOUPT_NO_V2ATOM)
    if constexpr (!v2) {
        atomicAdd(p, x); atomicAdd(p + 1, y); atomicAdd(p + 2, z);
    } else if (j & 1) {
        atomicAdd(p, x);
        atomicAdd(reinterpret_cast<float2*>(p + 1), make_float2(y, z));
    } else {
        atomicAdd(reinterpret_cast<float2*>(p), make_float2(x, y));
        atomicAdd(p + 2, z);
    }
#else
    atomicAdd(p, x); atomicAdd(p + 1, y); atomicAdd(p + 2, z);
#endif
}

// An edge record fetched in two stages (k1's chunked loop, k3's lane-per-edge loop; 3 Dec 2026): stage 1 loads the index (u) or
// the float4 record, a pass before stage 2 gathers the sender's position and shift, so the two dependent loads of an
// index-list edge no longer wait back to back in one pass
struct V16Pend {
    float4 v;      // the float4 record (no index list) or the dead record
    unsigned u;    // index-list entry
    int ri;        // the receiver's atom
    int af;        // the lane-per-edge loops' atom slot (16: none)
    bool live;
};
__device__ __forceinline__ float4 v16_dead_rec() { return make_float4(1.0f, 0.0f, 0.0f, __uint_as_float(0xffffffffu)); }
__device__ __forceinline__ void v16_pend_issue(const float4* __restrict__ vec4, const V16Il& x, int e, bool live, int ri,
                                               V16Pend& P) {
    P.live = live;
    P.ri = ri;
    P.v = v16_dead_rec();
    P.u = 0u;
    if (x.il) {
        if (live) P.u = __ldg(x.il + e);
    } else if (live) {
        P.v = __ldg(vec4 + e);
    }
}
template <bool PAD = false>  // PAD: an index entry of all ones is a dead record (the edge-paired list 1, OPT & 8192)
__device__ __forceinline__ float4 v16_pend_finish(const V16Il& x, const V16Pend& P) {
    if (x.il && P.live && (!PAD || P.u != 0xffffffffu)) {
        const unsigned k = P.u >> 5;
        const float4 pi = __ldg(x.pos + P.ri), pk = __ldg(x.pos + k), s = __ldg(x.sh + (P.u & 31u));
        return make_float4(pi.x - pk.x + s.x, pi.y - pk.y + s.y, pi.z - pk.z + s.z,
                           __uint_as_float((k << 3) | (__float_as_uint(pk.w) & 7u)));
    }
    return P.v;
}
template <bool IL, bool PAD = false>  // PAD: see v16_pend_finish
__device__ __forceinline__ float4 v16_edge(const float4* __restrict__ vec4, const V16Il& x, int e, const float4& pi) {
    if constexpr (IL) {
        const unsigned u = __ldg(x.il + e);
        if (PAD && u == 0xffffffffu) return v16_dead_rec();
        const unsigned k = u >> 5;
        const float4 pk = __ldg(x.pos + k), s = __ldg(x.sh + (u & 31u));
        return make_float4(pi.x - pk.x + s.x, pi.y - pk.y + s.y, pi.z - pk.z + s.z,  // vec = x_i - x_k(image)
                           __uint_as_float((k << 3) | (__float_as_uint(pk.w) & 7u)));
    } else {
        return __ldg(vec4 + e);
    }
}

// ========================================================================= Kernel 0: layer-0 features s_j (8 lanes an atom)
// U > 1: a lane's edges e, e + 8, ... in batches of U, the batch's records loaded before their use (same sums, same
// order); one record at a time left each lane waiting on every load (stall sampling, 1 Dec: 34 cycles a issue)
template <int C0, int NB0, int U = 1, bool IL = false>
__global__ void __launch_bounds__(256) kt_v16_k0(int N, TcW2v16 w2, const int* __restrict__ row, const float4* __restrict__ vec4,
                                                 const int* __restrict__ zat, float* __restrict__ dS0, float* __restrict__ dDs,
                                                 V16Il xl) {
    constexpr unsigned FULL = 0xffffffffu;
    __shared__ float sW[C0 * 16];
    if (threadIdx.x < C0 * 16) sW[threadIdx.x] = w2.W0s[threadIdx.x];
    __syncthreads();
    const int j = blockIdx.x * 32 + (threadIdx.x >> 3), k8 = threadIdx.x & 7;
    const float r0 = w2.r0, ir0 = 1.0f / r0, r0sq = r0 * r0, warp = w2.l1.warp;
    float acc[C0];
#pragma unroll
    for (int c = 0; c < C0; ++c) acc[c] = 0.0f;
    if (j < N) {
        const float4 pj = IL ? __ldg(xl.pos + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int e1 = __ldg(row + j + 1);
        for (int e = __ldg(row + j) + k8; e < e1; e += 8 * U) {
            float4 vb[U];
#pragma unroll
            for (int t = 0; t < U; ++t) {
                vb[t] = make_float4(1.0e10f, 0.0f, 0.0f, 0.0f);  // beyond r0: skipped
                if (e + 8 * t < e1) vb[t] = v16_edge<IL>(vec4, xl, e + 8 * t, pj);
            }
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const float4 v = vb[t];
                const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
                if (r2 >= r0sq) continue;
                const int zk = (int)(__float_as_uint(v.w) & 7u);
                const float r = r2 * fast_rsqrt(r2);
                float phi[kMaxNB];
                radial_val_tc<NB0>(r, ir0, warp, phi);
#pragma unroll
                for (int c = 0; c < C0; ++c)
#pragma unroll
                    for (int n = 0; n < NB0; ++n) acc[c] += sW[(c * 4 + zk) * 4 + n] * phi[n];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C0; ++c) {
        acc[c] += __shfl_xor_sync(FULL, acc[c], 4);
        acc[c] += __shfl_xor_sync(FULL, acc[c], 2);
        acc[c] += __shfl_xor_sync(FULL, acc[c], 1);
    }
    if (j < N && k8 < C0) {
        float a = acc[0];
#pragma unroll
        for (int c = 1; c < C0; ++c) if (k8 == c) a = acc[c];
        if (w2.W0b) a += __ldg(w2.W0b + k8 * 4 + __ldg(zat + j));  // --l0-cs: constant in the positions (k0b unchanged)
        dS0[(size_t)j * C0 + k8] = a;
        dDs[(size_t)j * C0 + k8] = 0.0f;
    }
}

// ========================================================================= Kernel 0b: layer-0 forces (8 lanes an atom)
// F_j -= sum_{k: r_jk < r0} (sum_c dDs_j[c] A_c + dDs_k[c] B_c) u_jk,
//   A_c = sum_n W0s[c][z_k][n] phi0_n'(r_jk) (j receives from k), B_c = sum_n W0s[c][z_j][n] phi0_n'(r_jk) (k from j)
template <int C0, int NB0, int U = 1, bool IL = false>
__global__ void __launch_bounds__(256) kt_v16_k0b(int N, TcW2v16 w2, const int* __restrict__ row, const float4* __restrict__ vec4,
                                                  const int* __restrict__ zat, const float* __restrict__ dDs, float* __restrict__ F,
                                                  V16Il xl) {
    constexpr unsigned FULL = 0xffffffffu;
    __shared__ float sW[C0 * 16];
    if (threadIdx.x < C0 * 16) sW[threadIdx.x] = w2.W0s[threadIdx.x];
    __syncthreads();
    const int j = blockIdx.x * 32 + (threadIdx.x >> 3), k8 = threadIdx.x & 7;
    const float r0 = w2.r0, ir0 = 1.0f / r0, r0sq = r0 * r0, warp = w2.l1.warp;
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if (j < N) {
        const int zj = __ldg(zat + j);
        float dsj[C0];
#pragma unroll
        for (int c = 0; c < C0; ++c) dsj[c] = __ldg(dDs + (size_t)j * C0 + c);
        const float4 pj = IL ? __ldg(xl.pos + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int e1 = __ldg(row + j + 1);
        for (int e = __ldg(row + j) + k8; e < e1; e += 8 * U) {
            float4 vb[U];
            float dkb[U][C0];
            if constexpr (IL) {
                // index list: the sender k is in the entry itself, so its dDs loads beside its position instead of after
                // it (3 Dec 2026: index -> position -> dDs was three dependent loads a batch); dDs of edges beyond r0 is
                // loaded too but never used (same sums)
                unsigned ub[U];
#pragma unroll
                for (int t = 0; t < U; ++t) ub[t] = (e + 8 * t < e1) ? __ldg(xl.il + e + 8 * t) : 0xffffffffu;
#pragma unroll
                for (int t = 0; t < U; ++t) {
                    vb[t] = make_float4(1.0e10f, 0.0f, 0.0f, 0.0f);  // beyond r0: skipped
#pragma unroll
                    for (int c = 0; c < C0; ++c) dkb[t][c] = 0.0f;
                    if (ub[t] != 0xffffffffu) {
                        const unsigned k = ub[t] >> 5;
                        const float4 pk = __ldg(xl.pos + k), s = __ldg(xl.sh + (ub[t] & 31u));
#pragma unroll
                        for (int c = 0; c < C0; ++c) dkb[t][c] = __ldg(dDs + (size_t)k * C0 + c);
                        vb[t] = make_float4(pj.x - pk.x + s.x, pj.y - pk.y + s.y, pj.z - pk.z + s.z,
                                            __uint_as_float((k << 3) | (__float_as_uint(pk.w) & 7u)));
                    }
                }
            } else {
#pragma unroll
                for (int t = 0; t < U; ++t) {
                    vb[t] = make_float4(1.0e10f, 0.0f, 0.0f, 0.0f);  // beyond r0: skipped
                    if (e + 8 * t < e1) vb[t] = v16_edge<IL>(vec4, xl, e + 8 * t, pj);
                }
#pragma unroll
                for (int t = 0; t < U; ++t) {  // the senders' dDs, all of the batch's before their use
                    const float4 v = vb[t];
                    const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
                    const int k = (int)(__float_as_uint(v.w) >> 3);
#pragma unroll
                    for (int c = 0; c < C0; ++c) dkb[t][c] = r2 < r0sq ? __ldg(dDs + (size_t)k * C0 + c) : 0.0f;
                }
            }
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const float4 v = vb[t];
                const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
                if (r2 >= r0sq) continue;
                const unsigned meta = __float_as_uint(v.w);
                const int zk = (int)(meta & 7u);
                const float ir = fast_rsqrt(r2), r = r2 * ir;
                float phi[kMaxNB], dphi[kMaxNB];
                radial_tc<NB0>(r, ir0, warp, phi, dphi);
                float coef = 0.0f;
#pragma unroll
                for (int c = 0; c < C0; ++c) {
                    float a = 0.0f, bb = 0.0f;
#pragma unroll
                    for (int n = 0; n < NB0; ++n) {
                        a += sW[(c * 4 + zk) * 4 + n] * dphi[n];
                        bb += sW[(c * 4 + zj) * 4 + n] * dphi[n];
                    }
                    coef += dsj[c] * a + dkb[t][c] * bb;
                }
                coef *= ir;
                fx += coef * v.x; fy += coef * v.y; fz += coef * v.z;
            }
        }
    }
    fx += __shfl_xor_sync(FULL, fx, 4); fx += __shfl_xor_sync(FULL, fx, 2); fx += __shfl_xor_sync(FULL, fx, 1);
    fy += __shfl_xor_sync(FULL, fy, 4); fy += __shfl_xor_sync(FULL, fy, 2); fy += __shfl_xor_sync(FULL, fy, 1);
    fz += __shfl_xor_sync(FULL, fz, 4); fz += __shfl_xor_sync(FULL, fz, 2); fz += __shfl_xor_sync(FULL, fz, 1);
    if (j < N && k8 < 3) F[3 * (size_t)j + k8] -= (k8 == 0 ? fx : (k8 == 1 ? fy : fz));
}

// ========================================================================= E4: k0b fused into the tail-table sweep
// (LOUPT_V16_FUSE0=1, 3 Dec 2026). One pass over the tail's index list (the full list at rt >= r0, 8 lanes an atom,
// receiver-owned): every edge with u = r^2 < rt^2 adds the tail table's V / dV (k_v16_tail_tab), every edge with u < r0^2
// k0b's force (dDs of the receiver and of the sender, the same radial_tc and sums as kt_v16_k0b). et and F written once.
// The host sorts each receiver's entries by distance and gives rowm[g], the first entry at r >= r0 (+ 1e-4): entries
// [row[g], rowm[g]) run with layer 0's force (R0), the rest the tail alone, so a warp runs the r0 block only while one of
// its atoms still has r0 edges (one loop with a test per edge ran it on almost every batch). U records a lane a batch,
// loaded before their use (index -> position; the senders' dDs in the R0 loop).
template <int C0, int NB0, int U, bool R0>
__device__ __forceinline__ void v16_k0bt_loop(int qa, int qb, const unsigned* __restrict__ il, const float4* __restrict__ pos,
                                              const float4* __restrict__ sh, const float4* __restrict__ tab, int S, int NI,
                                              float rt2, float idu, const float* __restrict__ dDs, const float* sW,
                                              float r0sq, float ir0, float warp, float4 pi, int zi, const float (&dsj)[C0],
                                              float& e, float& fx, float& fy, float& fz) {
    for (int q = qa; q < qb; q += 8 * U) {
        unsigned ub[U];
#pragma unroll
        for (int t = 0; t < U; ++t) ub[t] = (q + 8 * t < qb) ? __ldg(il + q + 8 * t) : 0xffffffffu;
        float4 vb[U];
#pragma unroll
        for (int t = 0; t < U; ++t) {
            vb[t] = make_float4(1.0e10f, 0.0f, 0.0f, 0.0f);  // beyond rt: skipped
            if (ub[t] != 0xffffffffu) {
                const unsigned k = ub[t] >> 5;
                const float4 pk = __ldg(pos + k), s = __ldg(sh + (ub[t] & 31u));
                vb[t] = make_float4(pi.x - pk.x + s.x, pi.y - pk.y + s.y, pi.z - pk.z + s.z,
                                    __uint_as_float((k << 3) | (__float_as_uint(pk.w) & 7u)));
            }
        }
        float dkb[U][R0 ? C0 : 1];
        if constexpr (R0) {
#pragma unroll
            for (int t = 0; t < U; ++t) {  // the senders' dDs inside r0, all of the batch's before their use
                const float4 v = vb[t];
                const float u = v.x * v.x + v.y * v.y + v.z * v.z;
                const int k = (int)(__float_as_uint(v.w) >> 3);
#pragma unroll
                for (int c = 0; c < C0; ++c) dkb[t][c] = u < r0sq ? __ldg(dDs + (size_t)k * C0 + c) : 0.0f;
            }
        }
#pragma unroll
        for (int t = 0; t < U; ++t) {
            const float4 v = vb[t];
            const float u = v.x * v.x + v.y * v.y + v.z * v.z;
            if (u >= rt2) continue;
            const int zk = (int)(__float_as_uint(v.w) & 7u);
            // the tail (k_v16_tail_tab): V = a + f (b + f (c + f d)) on interval i of u, F -= 2 dV/du vec
            const int a = min(zi, zk), b = max(zi, zk);
            const float tt = u * idu;
            const int i = min((int)tt, NI - 1);
            const float f = tt - (float)i;
            const float4 cf = __ldg(tab + (a * S - a * (a - 1) / 2 + (b - a)) * NI + i);
            e += 0.5f * fmaf(f, fmaf(f, fmaf(f, cf.w, cf.z), cf.y), cf.x);
            float coef = 2.0f * fmaf(f, fmaf(f, 3.0f * cf.w, 2.0f * cf.z), cf.y) * idu;
            if constexpr (R0) {
                if (u < r0sq) {  // layer 0's force (kt_v16_k0b): coef += (sum_c dDs_j[c] A_c + dDs_k[c] B_c) / r
                    const float ir = fast_rsqrt(u), r = u * ir;
                    float phi[kMaxNB], dphi[kMaxNB];
                    radial_tc<NB0>(r, ir0, warp, phi, dphi);
                    float c0 = 0.0f;
#pragma unroll
                    for (int c = 0; c < C0; ++c) {
                        float aa = 0.0f, bb = 0.0f;
#pragma unroll
                        for (int n = 0; n < NB0; ++n) {
                            aa += sW[(c * 4 + zk) * 4 + n] * dphi[n];
                            bb += sW[(c * 4 + zi) * 4 + n] * dphi[n];
                        }
                        c0 += dsj[c] * aa + dkb[t][c] * bb;
                    }
                    coef = fmaf(c0, ir, coef);
                }
            }
            fx = fmaf(-coef, v.x, fx); fy = fmaf(-coef, v.y, fy); fz = fmaf(-coef, v.z, fz);
        }
    }
}
// ========================================================================= A4: radial-only outer shell (LOUPT_V16_SHELL)
// --rc-ang (3 Dec 2026): list 1 is cut at rc_ang, k1 / k3 multiply its l >= 1 harmonics by the smoothstep s(r) (1 below
// ron_ang, 0 at rc_ang; the trainer's edge_geo form), and the edges rc_ang <= r < rc1 (the shell list, symmetric, index
// entries) add only their l = 0 term phi_n(r) s_k[c] to G's lm 0 row (Y00 = 1): kt_v16_shell_f before k1 sums it per
// receiver into dG0, k1's store_G adds dG0 to the row; k3 writes the row's adjoint dDG0, kt_v16_shell_b (after k3, before
// k0b) gathers both directions of each pair on the owner: forces and dE/ds_j without atomics. S 0, C0 4, NB 4 / 8
// (dG0 / dDG0 rows [c][n], C0 NB floats an atom). --rc-ang-lmin 2: the band switches l >= 2 only, list 1 runs to rc1
// and the shell list is empty (kernels not launched).
__device__ __forceinline__ void v16_ang_sw(float r, float ron, float rca, float& s, float& ds) {
    s = 1.0f; ds = 0.0f;
    if (r >= rca) {
        s = 0.0f;
    } else if (r > ron) {
        const float iw = 1.0f / (rca - ron), q = (r - ron) * iw, q2 = q * q, q3 = q2 * q;
        s = 1.0f - 10.0f * q3 + 15.0f * q3 * q - 6.0f * q3 * q2;
        ds = (-30.0f * q2 + 60.0f * q3 - 30.0f * q3 * q) * iw;
    }
}
template <int C0, int NB>
__global__ void __launch_bounds__(256) kt_v16_shell_f(int N, TcW2v16 w2, const int* __restrict__ row, V16Il xl,
                                                      const float* __restrict__ dS0, float* __restrict__ G0) {
    static_assert(C0 == 4 && (NB == 4 || NB == 8), "the shell: c0 4, nb 4 / 8");
    constexpr unsigned FULL = 0xffffffffu;
    const int i = blockIdx.x * 32 + (threadIdx.x >> 3), k8 = threadIdx.x & 7;
    const bool act = i < N;  // no early return: the group's shuffles use the full mask
    const float irc = 1.0f / w2.l1.rc, warp = w2.l1.warp;
    float acc[C0][NB];
#pragma unroll
    for (int c = 0; c < C0; ++c)
#pragma unroll
        for (int n = 0; n < NB; ++n) acc[c][n] = 0.0f;
    if (act) {
        const float4 pi = __ldg(xl.pos + i);
        const int e1 = __ldg(row + i + 1);
        for (int e = __ldg(row + i) + k8; e < e1; e += 8) {
            const float4 v = v16_edge<true>(nullptr, xl, e, pi);
            const int k = (int)(__float_as_uint(v.w) >> 3);
            const float4 q = __ldg(reinterpret_cast<const float4*>(dS0) + k);
            const float r = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
            float phi[kMaxNB];
            radial_val_tc<NB>(r, irc, warp, phi);
#pragma unroll
            for (int n = 0; n < NB; ++n) {
                acc[0][n] = fmaf(q.x, phi[n], acc[0][n]);
                acc[1][n] = fmaf(q.y, phi[n], acc[1][n]);
                acc[2][n] = fmaf(q.z, phi[n], acc[2][n]);
                acc[3][n] = fmaf(q.w, phi[n], acc[3][n]);
            }
        }
    }
#pragma unroll
    for (int o = 4; o; o >>= 1)
#pragma unroll
        for (int c = 0; c < C0; ++c)
#pragma unroll
            for (int n = 0; n < NB; ++n) acc[c][n] += __shfl_xor_sync(FULL, acc[c][n], o);
    if (act && k8 == 0) {
        float4* o = reinterpret_cast<float4*>(G0 + (size_t)(C0 * NB) * i);
#pragma unroll
        for (int c = 0; c < C0; ++c)
#pragma unroll
            for (int g = 0; g < NB / 4; ++g)
                o[c * (NB / 4) + g] = make_float4(acc[c][4 * g], acc[c][4 * g + 1], acc[c][4 * g + 2], acc[c][4 * g + 3]);
    }
}
// owner j, its shell row (v = x_j - x_k): edge j <- k adds dG0_j . (s_k x dphi) u, edge k <- j dG0_k . (s_j x dphi) (-u)
// to dE/dx_j; dE/ds_j[c] += sum_n dG0_k[c n] phi_n. F_j and dDs_j by the group's first lane, no atomics (stream order)
// a float4 load the compiler may not hoist out of the loop (kt_v16_shell_b: dG0_j re-read from L1 each edge, 16 registers
// held across the loop spilled the sums at 64 registers)
__device__ __forceinline__ float4 v16_ldg4_nh(const float4* p) {
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
template <int C0, int NB>
__global__ void __launch_bounds__(256, 4) kt_v16_shell_b(int N, TcW2v16 w2, const int* __restrict__ row, V16Il xl,
                                                      const float* __restrict__ dS0, const float* __restrict__ dG0,
                                                      float* __restrict__ dDs, float* __restrict__ F) {
    static_assert(C0 == 4 && NB == 4, "the shell: c0 4, nb 4");
    constexpr unsigned FULL = 0xffffffffu;
    const int j = blockIdx.x * 32 + (threadIdx.x >> 3), k8 = threadIdx.x & 7;
    const bool act = j < N;
    const float irc = 1.0f / w2.l1.rc, warp = w2.l1.warp;
    float dd0 = 0.0f, dd1 = 0.0f, dd2 = 0.0f, dd3 = 0.0f, fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if (act) {
        const float4 pj = __ldg(xl.pos + j);
        const float4* gj4 = reinterpret_cast<const float4*>(dG0) + 4 * (size_t)j;
        const float4 qj = __ldg(reinterpret_cast<const float4*>(dS0) + j);
        const int e1 = __ldg(row + j + 1);
#pragma unroll 1
        for (int e = __ldg(row + j) + k8; e < e1; e += 8) {
            const float4 v = v16_edge<true>(nullptr, xl, e, pj);
            const int k = (int)(__float_as_uint(v.w) >> 3);
            const float4 qk = __ldg(reinterpret_cast<const float4*>(dS0) + k);
            const float4* gk4 = reinterpret_cast<const float4*>(dG0) + 4 * (size_t)k;
            const float r2 = v.x * v.x + v.y * v.y + v.z * v.z, ir = rsqrtf(r2), r = r2 * ir;
            float phi[kMaxNB], dphi[kMaxNB];
            radial_tc<NB>(r, irc, warp, phi, dphi);
            float t0, t1, t2, t3;  // t_n = sum_c dG0_j[c n] s_k[c] + dG0_k[c n] s_j[c]
            {
                const float4 a = v16_ldg4_nh(gj4), b = __ldg(gk4);
                t0 = a.x * qk.x + b.x * qj.x; t1 = a.y * qk.x + b.y * qj.x; t2 = a.z * qk.x + b.z * qj.x; t3 = a.w * qk.x + b.w * qj.x;
                dd0 += b.x * phi[0] + b.y * phi[1] + b.z * phi[2] + b.w * phi[3];
            }
            {
                const float4 a = v16_ldg4_nh(gj4 + 1), b = __ldg(gk4 + 1);
                t0 += a.x * qk.y + b.x * qj.y; t1 += a.y * qk.y + b.y * qj.y; t2 += a.z * qk.y + b.z * qj.y; t3 += a.w * qk.y + b.w * qj.y;
                dd1 += b.x * phi[0] + b.y * phi[1] + b.z * phi[2] + b.w * phi[3];
            }
            asm volatile("" ::: "memory");  // channels 2, 3 loaded after 0, 1 are used: 64 registers, no spill
            {
                const float4 a = v16_ldg4_nh(gj4 + 2), b = __ldg(gk4 + 2);
                t0 += a.x * qk.z + b.x * qj.z; t1 += a.y * qk.z + b.y * qj.z; t2 += a.z * qk.z + b.z * qj.z; t3 += a.w * qk.z + b.w * qj.z;
                dd2 += b.x * phi[0] + b.y * phi[1] + b.z * phi[2] + b.w * phi[3];
            }
            {
                const float4 a = v16_ldg4_nh(gj4 + 3), b = __ldg(gk4 + 3);
                t0 += a.x * qk.w + b.x * qj.w; t1 += a.y * qk.w + b.y * qj.w; t2 += a.z * qk.w + b.z * qj.w; t3 += a.w * qk.w + b.w * qj.w;
                dd3 += b.x * phi[0] + b.y * phi[1] + b.z * phi[2] + b.w * phi[3];
            }
            const float cf = (t0 * dphi[0] + t1 * dphi[1] + t2 * dphi[2] + t3 * dphi[3]) * ir;
            fx = fmaf(-cf, v.x, fx); fy = fmaf(-cf, v.y, fy); fz = fmaf(-cf, v.z, fz);
        }
    }
#pragma unroll
    for (int o = 4; o; o >>= 1) {
        fx += __shfl_xor_sync(FULL, fx, o); fy += __shfl_xor_sync(FULL, fy, o); fz += __shfl_xor_sync(FULL, fz, o);
        dd0 += __shfl_xor_sync(FULL, dd0, o); dd1 += __shfl_xor_sync(FULL, dd1, o);
        dd2 += __shfl_xor_sync(FULL, dd2, o); dd3 += __shfl_xor_sync(FULL, dd3, o);
    }
    if (act && k8 == 0) {
        F[3 * (size_t)j] += fx; F[3 * (size_t)j + 1] += fy; F[3 * (size_t)j + 2] += fz;
        float4* d = reinterpret_cast<float4*>(dDs) + j;
        const float4 o = *d;
        *d = make_float4(o.x + dd0, o.y + dd1, o.z + dd2, o.w + dd3);
    }
}

// NB 8 (kt_v16_shell_b's sums for any NB % 4 == 0): t_n over NB, the rows [c][n] read a float4 at a time
template <int C0, int NB>
__global__ void __launch_bounds__(256, 2) kt_v16_shell_bn(int N, TcW2v16 w2, const int* __restrict__ row, V16Il xl,
                                                       const float* __restrict__ dS0, const float* __restrict__ dG0,
                                                       float* __restrict__ dDs, float* __restrict__ F) {
    static_assert(C0 == 4 && NB % 4 == 0 && NB <= kMaxNB, "the shell (generic): c0 4, nb a multiple of 4");
    constexpr int NQ = NB / 4;
    constexpr unsigned FULL = 0xffffffffu;
    const int j = blockIdx.x * 32 + (threadIdx.x >> 3), k8 = threadIdx.x & 7;
    const bool act = j < N;
    const float irc = 1.0f / w2.l1.rc, warp = w2.l1.warp;
    float dd[C0], fx = 0.0f, fy = 0.0f, fz = 0.0f;
#pragma unroll
    for (int c = 0; c < C0; ++c) dd[c] = 0.0f;
    if (act) {
        const float4 pj = __ldg(xl.pos + j);
        const float4* gj4 = reinterpret_cast<const float4*>(dG0) + C0 * NQ * (size_t)j;
        const float4 qj4 = __ldg(reinterpret_cast<const float4*>(dS0) + j);
        const float qj[4] = {qj4.x, qj4.y, qj4.z, qj4.w};
        const int e1 = __ldg(row + j + 1);
#pragma unroll 1
        for (int e = __ldg(row + j) + k8; e < e1; e += 8) {
            const float4 v = v16_edge<true>(nullptr, xl, e, pj);
            const int k = (int)(__float_as_uint(v.w) >> 3);
            const float4 qk4 = __ldg(reinterpret_cast<const float4*>(dS0) + k);
            const float qk[4] = {qk4.x, qk4.y, qk4.z, qk4.w};
            const float4* gk4 = reinterpret_cast<const float4*>(dG0) + C0 * NQ * (size_t)k;
            const float r2 = v.x * v.x + v.y * v.y + v.z * v.z, ir = rsqrtf(r2), r = r2 * ir;
            float phi[kMaxNB], dphi[kMaxNB];
            radial_tc<NB>(r, irc, warp, phi, dphi);
            float t[NB];  // t_n = sum_c dG0_j[c n] s_k[c] + dG0_k[c n] s_j[c]
#pragma unroll
            for (int c = 0; c < C0; ++c) {
#pragma unroll
                for (int g = 0; g < NQ; ++g) {
                    const float4 a = v16_ldg4_nh(gj4 + c * NQ + g), b = __ldg(gk4 + c * NQ + g);
                    const float u0 = a.x * qk[c] + b.x * qj[c], u1 = a.y * qk[c] + b.y * qj[c];
                    const float u2 = a.z * qk[c] + b.z * qj[c], u3 = a.w * qk[c] + b.w * qj[c];
                    if (c == 0) { t[4 * g] = u0; t[4 * g + 1] = u1; t[4 * g + 2] = u2; t[4 * g + 3] = u3; }
                    else { t[4 * g] += u0; t[4 * g + 1] += u1; t[4 * g + 2] += u2; t[4 * g + 3] += u3; }
                    dd[c] += b.x * phi[4 * g] + b.y * phi[4 * g + 1] + b.z * phi[4 * g + 2] + b.w * phi[4 * g + 3];
                }
                asm volatile("" ::: "memory");  // one channel's rows at a time
            }
            float cf = t[0] * dphi[0];
#pragma unroll
            for (int n = 1; n < NB; ++n) cf += t[n] * dphi[n];
            cf *= ir;
            fx = fmaf(-cf, v.x, fx); fy = fmaf(-cf, v.y, fy); fz = fmaf(-cf, v.z, fz);
        }
    }
#pragma unroll
    for (int o = 4; o; o >>= 1) {
        fx += __shfl_xor_sync(FULL, fx, o); fy += __shfl_xor_sync(FULL, fy, o); fz += __shfl_xor_sync(FULL, fz, o);
#pragma unroll
        for (int c = 0; c < C0; ++c) dd[c] += __shfl_xor_sync(FULL, dd[c], o);
    }
    if (act && k8 == 0) {
        F[3 * (size_t)j] += fx; F[3 * (size_t)j + 1] += fy; F[3 * (size_t)j + 2] += fz;
        float4* d = reinterpret_cast<float4*>(dDs) + j;
        const float4 o = *d;
        *d = make_float4(o.x + dd[0], o.y + dd[1], o.z + dd[2], o.w + dd[3]);
    }
}

// ------------------------------------------------------------------------- A4 shell, batched sweeps (3 Dec 2026)
// Round s (Modal): kt_v16_shell_f / _b cost ~9 / ~24 ps a shell edge on the B200 (41 edges an atom), against ~4 for a tail
// edge: one edge a lane a pass, its loads back to back (index -> position / s_k / dG0_k -> math), the sums latency-bound.
// shell_f2 / shell_b2: U edges a lane a pass, their records issued before their use (index entries, then positions, s_k
// and, in b2, a prefetch of dG0_k's line into L1), LPA lanes an atom (8 or 4), IL false: the stored float4 shell list
// (16 B an edge, no position gather); f2 ends in a reduce-scatter (each lane stores C0 NB / LPA of G's l = 0 row) instead
// of an all-reduce of all C0 NB sums. Same sums as shell_f / _b(n) in another order (LOUPT_V16_SHELL_K="U:LPA",
// LOUPT_V16_SHELL_VEC=1; see loupt_v16_go.cuh).
// a[0 .. M / LPA) <- the group's sums of a[kl M / LPA ..]: halves exchanged, highest lane bit first
template <int M, int O>
__device__ __forceinline__ void v16_rs_step(float (&a)[M], int kl) {
    if constexpr (O > 0) {
        constexpr unsigned FULL = 0xffffffffu;
        constexpr int H = M / 2;
        const bool up = (kl & O) != 0;
        float b[H];
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float send = up ? a[i] : a[i + H];
            const float keep = up ? a[i + H] : a[i];
            b[i] = keep + __shfl_xor_sync(FULL, send, O);
        }
        if constexpr (H > 1) v16_rs_step<H, O / 2>(b, kl);
#pragma unroll
        for (int i = 0; i < H; ++i) a[i] = b[i];
    }
}
// the edge record of shell entry e (dead: far away, sender 0): IL from the index entry u, else the stored float4
template <bool IL>
__device__ __forceinline__ float4 v16_sh_rec(const float4* __restrict__ vec4, const V16Il& x, bool live, unsigned u,
                                             const float4& rv, const float4& pi) {
    if (!live) return make_float4(1.0e10f, 0.0f, 0.0f, 0.0f);
    if constexpr (IL) {
        const unsigned k = u >> 5;
        const float4 pk = __ldg(x.pos + k), s = __ldg(x.sh + (u & 31u));
        return make_float4(pi.x - pk.x + s.x, pi.y - pk.y + s.y, pi.z - pk.z + s.z,
                           __uint_as_float((k << 3) | (__float_as_uint(pk.w) & 7u)));
    } else {
        return rv;
    }
}
template <int C0, int NB, int U, int LPA, bool IL>
__global__ void __launch_bounds__(256) kt_v16_shell_f2(int N, TcW2v16 w2, const int* __restrict__ row, V16Il xl,
                                                       const float4* __restrict__ vecS, const float* __restrict__ dS0,
                                                       float* __restrict__ G0) {
    static_assert(C0 == 4 && (NB == 4 || NB == 8) && (LPA == 4 || LPA == 8), "the shell: c0 4, nb 4 / 8");
    constexpr int M = C0 * NB, MO = M / LPA;
    const int i = blockIdx.x * (256 / LPA) + (int)(threadIdx.x / LPA), kl = (int)(threadIdx.x % LPA);
    const bool act = i < N;  // no early return: the group's shuffles use the full mask
    const float irc = 1.0f / w2.l1.rc, warp = w2.l1.warp;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if (act) {
        const float4 pi = IL ? __ldg(xl.pos + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int e1 = __ldg(row + i + 1);
#pragma unroll 1
        for (int e = __ldg(row + i) + kl; e < e1; e += LPA * U) {
            unsigned ub[U];
            float4 rb[U];
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const bool lv = e + LPA * t < e1;
                ub[t] = 0u; rb[t] = make_float4(1.0e10f, 0.0f, 0.0f, 0.0f);
                if constexpr (IL) { if (lv) ub[t] = __ldg(xl.il + e + LPA * t); }
                else { if (lv) rb[t] = __ldg(vecS + e + LPA * t); }
            }
            float4 vb[U], qb[U];
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const bool lv = e + LPA * t < e1;
                vb[t] = v16_sh_rec<IL>(vecS, xl, lv, ub[t], rb[t], pi);
                const int k = IL ? (int)(ub[t] >> 5) : (int)(__float_as_uint(rb[t].w) >> 3);
                qb[t] = lv ? __ldg(reinterpret_cast<const float4*>(dS0) + k) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const float4 v = vb[t], q = qb[t];
                const float r = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
                float phi[kMaxNB];
                radial_val_tc<NB>(r, irc, warp, phi);  // r beyond rc (dead records): env 0
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    acc[0 * NB + n] = fmaf(q.x, phi[n], acc[0 * NB + n]);
                    acc[1 * NB + n] = fmaf(q.y, phi[n], acc[1 * NB + n]);
                    acc[2 * NB + n] = fmaf(q.z, phi[n], acc[2 * NB + n]);
                    acc[3 * NB + n] = fmaf(q.w, phi[n], acc[3 * NB + n]);
                }
            }
        }
    }
    v16_rs_step<M, LPA / 2>(acc, kl);
    if (act) {
        float* o = G0 + (size_t)M * i + kl * MO;
        if constexpr (MO == 2) {
            *reinterpret_cast<float2*>(o) = make_float2(acc[0], acc[1]);
        } else {
#pragma unroll
            for (int g = 0; g < MO / 4; ++g)
                reinterpret_cast<float4*>(o)[g] = make_float4(acc[4 * g], acc[4 * g + 1], acc[4 * g + 2], acc[4 * g + 3]);
        }
    }
}
__device__ __forceinline__ void v16_prefetch_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" ::"l"(p)); }
template <int C0, int NB, int U, int LPA, bool IL>
__global__ void __launch_bounds__(256, 2) kt_v16_shell_b2(int N, TcW2v16 w2, const int* __restrict__ row, V16Il xl,
                                                          const float4* __restrict__ vecS, const float* __restrict__ dS0,
                                                          const float* __restrict__ dG0, float* __restrict__ dDs,
                                                          float* __restrict__ F) {
    static_assert(C0 == 4 && (NB == 4 || NB == 8) && (LPA == 4 || LPA == 8), "the shell: c0 4, nb 4 / 8");
    constexpr int NQ = NB / 4;
    constexpr unsigned FULL = 0xffffffffu;
    const int j = blockIdx.x * (256 / LPA) + (int)(threadIdx.x / LPA), kl = (int)(threadIdx.x % LPA);
    const bool act = j < N;
    const float irc = 1.0f / w2.l1.rc, warp = w2.l1.warp;
    float dd[C0], fx = 0.0f, fy = 0.0f, fz = 0.0f;
#pragma unroll
    for (int c = 0; c < C0; ++c) dd[c] = 0.0f;
    if (act) {
        const float4 pj = IL ? __ldg(xl.pos + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* gj4 = reinterpret_cast<const float4*>(dG0) + C0 * NQ * (size_t)j;
        const float4 qj4 = __ldg(reinterpret_cast<const float4*>(dS0) + j);
        const float qj[4] = {qj4.x, qj4.y, qj4.z, qj4.w};
        const int e1 = __ldg(row + j + 1);
#pragma unroll 1
        for (int e = __ldg(row + j) + kl; e < e1; e += LPA * U) {
            unsigned ub[U];
            float4 rb[U];
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const bool lv = e + LPA * t < e1;
                ub[t] = 0u; rb[t] = make_float4(1.0e10f, 0.0f, 0.0f, 0.0f);
                if constexpr (IL) { if (lv) ub[t] = __ldg(xl.il + e + LPA * t); }
                else { if (lv) rb[t] = __ldg(vecS + e + LPA * t); }
            }
            float4 vb[U], qb[U];
            int kb[U];
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const bool lv = e + LPA * t < e1;
                kb[t] = IL ? (int)(ub[t] >> 5) : (int)(__float_as_uint(rb[t].w) >> 3);
                if (lv) v16_prefetch_l1(reinterpret_cast<const float4*>(dG0) + C0 * NQ * (size_t)kb[t]);
                vb[t] = v16_sh_rec<IL>(vecS, xl, lv, ub[t], rb[t], pj);
                qb[t] = lv ? __ldg(reinterpret_cast<const float4*>(dS0) + kb[t]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int t = 0; t < U; ++t) {
                if (e + LPA * t >= e1) continue;
                const float4 v = vb[t];
                const float qk[4] = {qb[t].x, qb[t].y, qb[t].z, qb[t].w};
                const float4* gk4 = reinterpret_cast<const float4*>(dG0) + C0 * NQ * (size_t)kb[t];
                const float r2 = v.x * v.x + v.y * v.y + v.z * v.z, ir = rsqrtf(r2), r = r2 * ir;
                float phi[kMaxNB], dphi[kMaxNB];
                radial_tc<NB>(r, irc, warp, phi, dphi);
                float tn[NB];  // t_n = sum_c dG0_j[c n] s_k[c] + dG0_k[c n] s_j[c]
#pragma unroll
                for (int c = 0; c < C0; ++c) {
#pragma unroll
                    for (int g = 0; g < NQ; ++g) {
                        const float4 a = v16_ldg4_nh(gj4 + c * NQ + g), b = __ldg(gk4 + c * NQ + g);
                        const float u0 = a.x * qk[c] + b.x * qj[c], u1 = a.y * qk[c] + b.y * qj[c];
                        const float u2 = a.z * qk[c] + b.z * qj[c], u3 = a.w * qk[c] + b.w * qj[c];
                        if (c == 0) { tn[4 * g] = u0; tn[4 * g + 1] = u1; tn[4 * g + 2] = u2; tn[4 * g + 3] = u3; }
                        else { tn[4 * g] += u0; tn[4 * g + 1] += u1; tn[4 * g + 2] += u2; tn[4 * g + 3] += u3; }
                        dd[c] += b.x * phi[4 * g] + b.y * phi[4 * g + 1] + b.z * phi[4 * g + 2] + b.w * phi[4 * g + 3];
                    }
                }
                float cf = tn[0] * dphi[0];
#pragma unroll
                for (int n = 1; n < NB; ++n) cf += tn[n] * dphi[n];
                cf *= ir;
                fx = fmaf(-cf, v.x, fx); fy = fmaf(-cf, v.y, fy); fz = fmaf(-cf, v.z, fz);
            }
        }
    }
#pragma unroll
    for (int o = LPA / 2; o; o >>= 1) {
        fx += __shfl_xor_sync(FULL, fx, o); fy += __shfl_xor_sync(FULL, fy, o); fz += __shfl_xor_sync(FULL, fz, o);
#pragma unroll
        for (int c = 0; c < C0; ++c) dd[c] += __shfl_xor_sync(FULL, dd[c], o);
    }
    if (act && kl == 0) {
        F[3 * (size_t)j] += fx; F[3 * (size_t)j + 1] += fy; F[3 * (size_t)j + 2] += fz;
        float4* d = reinterpret_cast<float4*>(dDs) + j;
        const float4 o = *d;
        *d = make_float4(o.x + dd[0], o.y + dd[1], o.z + dd[2], o.w + dd[3]);
    }
}

template <int C0, int NB0, int U = 4>
__global__ void __launch_bounds__(256) kt_v16_k0b_tail(int N, TcW2v16 w2, const int* __restrict__ row, const int* __restrict__ rowm,
                                                       const unsigned* __restrict__ il, const float4* __restrict__ pos,
                                                       const float4* __restrict__ sh, const float4* __restrict__ tab, int S, int NI,
                                                       float rt2, float idu, const float* __restrict__ dDs, float* __restrict__ et,
                                                       float* __restrict__ F) {
    constexpr unsigned FULL = 0xffffffffu;
    __shared__ float sW[C0 * 16];
    if (threadIdx.x < C0 * 16) sW[threadIdx.x] = w2.W0s[threadIdx.x];
    __syncthreads();
    const int g = blockIdx.x * 32 + (threadIdx.x >> 3), sub = threadIdx.x & 7;
    const bool act = g < N;  // no early return: the group's shuffles below use the full mask
    const float r0 = w2.r0, ir0 = 1.0f / r0, r0sq = r0 * r0, warp = w2.l1.warp;
    const float4 pi = act ? __ldg(pos + g) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int zi = (int)(__float_as_uint(pi.w) & 7u);
    float dsj[C0];
#pragma unroll
    for (int c = 0; c < C0; ++c) dsj[c] = act ? __ldg(dDs + (size_t)g * C0 + c) : 0.0f;
    float e = 0.0f, fx = 0.0f, fy = 0.0f, fz = 0.0f;
    const int q0 = act ? __ldg(row + g) : 0, qm = act ? __ldg(rowm + g) : 0, q1 = act ? __ldg(row + g + 1) : 0;
    v16_k0bt_loop<C0, NB0, U, true>(q0 + sub, qm, il, pos, sh, tab, S, NI, rt2, idu, dDs, sW, r0sq, ir0, warp, pi, zi, dsj, e, fx, fy, fz);
    v16_k0bt_loop<C0, NB0, U, false>(qm + sub, q1, il, pos, sh, tab, S, NI, rt2, idu, dDs, sW, r0sq, ir0, warp, pi, zi, dsj, e, fx, fy, fz);
    for (int o = 4; o; o >>= 1) {
        e += __shfl_xor_sync(FULL, e, o);
        fx += __shfl_xor_sync(FULL, fx, o);
        fy += __shfl_xor_sync(FULL, fy, o);
        fz += __shfl_xor_sync(FULL, fz, o);
    }
    if (act && sub == 0) {
        et[g] = e;
        F[3 * (size_t)g] += fx; F[3 * (size_t)g + 1] += fy; F[3 * (size_t)g + 2] += fz;
    }
}

// shared memory of one tile (halves) with TW warps on it: G / dG (hi, lo), a staging area a warp, a zero row
template <int L, int SF, int NB, int TW>
__host__ __device__ constexpr int v16_tile_h() {
    using Sh = TcShape16<L, SF, NB>;
    return 2 * Sh::G_H + TW * Sh::STG_H + 16;
}
// the dense reverse's lm rows of warp sub of a tile (TW 2: lm 0-3 (l 0, 1) and 4-8 (l 2))
template <int TW>
__device__ __forceinline__ bool v16_owns_lm(int lm, int sub) {
    if constexpr (TW == 1) return true;
    else return ((lm < 4 || (lm >= 9 && lm < 13)) ? 0 : 1) == sub;  // L 3: lm 9-12 to warp 0, 13-15 to warp 1
}
// Barrier of one tile's TW warps. Barrier IDs are immediates: an ID in a register makes ptxas reserve all 16 barriers of
// the block ("used 16 barriers"), which on sm_89 (leto) left one block an SM and made TW 2 twice as slow (1 Dec).
template <int TPB, int TW>
__device__ __forceinline__ void v16_tile_bar(int tib) {
    if constexpr (TW == 1) {
        __syncwarp();
    } else if constexpr (TPB == 1) {
        __syncthreads();
    } else if constexpr (TPB == 2) {
        if (tib == 0) asm volatile("bar.sync 1, %0;" ::"n"(TW * 32) : "memory");
        else asm volatile("bar.sync 2, %0;" ::"n"(TW * 32) : "memory");
    } else {
        static_assert(TPB <= 4, "v16_tile_bar: at most four tiles a block");
        switch (tib) {
            case 0: asm volatile("bar.sync 1, %0;" ::"n"(TW * 32) : "memory"); break;
            case 1: asm volatile("bar.sync 2, %0;" ::"n"(TW * 32) : "memory"); break;
            case 2: asm volatile("bar.sync 3, %0;" ::"n"(TW * 32) : "memory"); break;
            default: asm volatile("bar.sync 4, %0;" ::"n"(TW * 32) : "memory"); break;
        }
    }
}

// Producer / consumer form of v16_tile_bar (TW 2): warp 1 arrives (its earlier shared stores become visible to warp 0
// at warp 0's bar.sync on the same ID) and goes on, warp 0 waits.
template <int TPB, int TW>
__device__ __forceinline__ void v16_tile_arrive(int tib, int sub) {
    static_assert(TW == 2, "v16_tile_arrive: two warps a tile");
    if constexpr (TPB == 1) {
        if (sub == 0) asm volatile("bar.sync 1, 64;" ::: "memory");
        else asm volatile("bar.arrive 1, 64;" ::: "memory");
    } else if constexpr (TPB == 2) {
        if (tib == 0) {
            if (sub == 0) asm volatile("bar.sync 1, 64;" ::: "memory");
            else asm volatile("bar.arrive 1, 64;" ::: "memory");
        } else {
            if (sub == 0) asm volatile("bar.sync 2, 64;" ::: "memory");
            else asm volatile("bar.arrive 2, 64;" ::: "memory");
        }
    } else {
        static_assert(TPB <= 4, "v16_tile_arrive: at most four tiles a block");
        switch (tib) {
            case 0: if (sub == 0) asm volatile("bar.sync 1, 64;" ::: "memory"); else asm volatile("bar.arrive 1, 64;" ::: "memory"); break;
            case 1: if (sub == 0) asm volatile("bar.sync 2, 64;" ::: "memory"); else asm volatile("bar.arrive 2, 64;" ::: "memory"); break;
            case 2: if (sub == 0) asm volatile("bar.sync 3, 64;" ::: "memory"); else asm volatile("bar.arrive 3, 64;" ::: "memory"); break;
            default: if (sub == 0) asm volatile("bar.sync 4, 64;" ::: "memory"); else asm volatile("bar.arrive 4, 64;" ::: "memory"); break;
        }
    }
}

// unroll factors of k1's chunked and k3's lane-per-edge pass loops (1: none). A factor of the records' pipeline depth
// lets ptxas rename cur / nxt, rn / rm and ac / an / am instead of moving them (ncu, B200 round g: MOV 38% of the hot k3
// region around the rotation)
#ifndef LOUPT_K1_UNR
#define LOUPT_K1_UNR 1
#endif
#ifndef LOUPT_K3_UNR
#define LOUPT_K3_UNR 1
#endif
#define LOUPT_PRAGMA_(x) _Pragma(#x)
#define LOUPT_UNROLL(n) LOUPT_PRAGMA_(unroll n)

// ========================================================================= Kernel 1: L1 edges (+ layer-0 feature blocks) -> G + dense fwd + head 1
// TW warps a tile: the edges (by atoms) and the copy of G out are split between them; the dense forward and the head
// run on the tile's first warp.
// PK: write dSend in the packed layout (TcB2v16Bufs::pk; a template so that the old layout's instances keep their code:
// a runtime pk cost lmax 3's k1 26% on the A100)
// LOUPT_K1_MINB: minimum resident blocks of k1's NW 2 instances. 9 on sm_100 (B200: k1 110 -> 96 registers + 16 B stack,
// 8 -> 9 blocks an SM, k1 -4% at 320K; Modal B200, 2 Dec 2026). Elsewhere unset: no second launch-bounds argument at all,
// since an explicit 1 changed nvcc's allocation (k1 to 192 registers, +45% on the B200)
// B200 round g (3 Dec 2026): the one-layer lmax 3 instance runs faster at 8 (k1 0.992 -> 0.953 ns, 96 registers with
// 48-56 B of stack at 9), lmax 2 slower (0.960 -> 0.992), 7 the same as 8: so 8 for one-layer lmax >= 3, else 9.
// -DLOUPT_K1_MINB=n sets every instance.
#ifdef LOUPT_K1_MINB
#define LOUPT_K1_LB(NW, L, ONE) __launch_bounds__(NW * 32, NW == 2 ? LOUPT_K1_MINB : 1)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
#define LOUPT_K1_LB(NW, L, ONE) __launch_bounds__(NW * 32, NW == 2 ? ((ONE) && (L) >= 3 ? 8 : 9) : 1)
#else
#define LOUPT_K1_LB(NW, L, ONE) __launch_bounds__(NW * 32)
#endif
// ONE: the one-layer student (no layer 2): no vector sends (C1V / Wv), no dSend / dVr / dHhh / dHhl rows, no xm; k3's
// head gradient is scale u1 (kt_v16_k3<..., ONE>)
template <int L, int S, int C0, int NW, int PE, int PD, int CV, int NB, int OPT = 0, int TW = 1, bool PK = false, bool ONE = false>
__global__ void LOUPT_K1_LB(NW, L, ONE) kt_v16_k1(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v16 w2,
    const int* __restrict__ row1, const float4* __restrict__ vec4_1, float* __restrict__ Eml, TcB2v16Bufs b, V16Il xl) {
    constexpr int SF = S + C0;
    using Sh = TcShape16<L, SF, NB>;
    // OPT bits 22-25 (S-G width diets, 3 Dec 2026; the one-layer K3 fold, lmax 2): 1 << 22 H 16 (the head's 2 n tiles),
    // 1 << 23 C 8 (l = 0 one n tile), 1 << 24 K2 4 (P | Q in one n tile, the l 1 and l 2 features in one feature tile),
    // 1 << 25 K3 4 (P112 | Q112 and R112 | A222 in one n tile each, the two three-body features in one tile); a packed
    // tile's halves meet by a lane shuffle (xor 2: columns 0-3 on t4 0 / 1, 4-7 on t4 2 / 3)
    constexpr int DW = (OPT >> 22) & 15;
    constexpr bool DH16 = (DW & 1) != 0, DC8 = (DW & 2) != 0, DK24 = (DW & 4) != 0, DK34 = (DW & 8) != 0;
    constexpr int NLM = Sh::NLM, DK = Sh::DK, CT = DC8 ? 1 : Sh::CT, DT = DK24 ? CT + 1 : Sh::DT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr int NH = DH16 ? 2 : 4;  // the head's n tiles (H / 8)
    static_assert(TW == 1 || (TW == 2 && NW % 2 == 0), "two warps a tile: NW even");
    static_assert((OPT & 8192) == 0 || (OPT & 2048) != 0, "the edge-paired list 1 (dead records) with the chunked loop only");
    // OPT & 8: persistent warps (grid = the resident blocks; a warp's tiles tile, tile + gridDim.x TPB, ...): the next
    // tile's atoms are loaded during the edges, its rows during the dense forward's start and its first records during
    // the head, so its edge loop starts on loaded records (stall sampling, 1 Dec: ~30% of k1's samples were waits in
    // the tile-start chain tatom -> row1 -> records -> s_j)
    static_assert((OPT & 8) == 0 || (TW == 1 && (OPT & 2) != 0), "k1 persistent tiles: one warp a tile, raw records");
    constexpr bool PT = (OPT & 8) != 0;
    constexpr bool FOLD = (OPT & 64) != 0;  // softnorm 0: Wp / Wv folded into C1 (w2.C1F, w2.C1V)
    // OPT & 128 (with 64): --k3-paths 1, K3 8: the features p112^T M(r112) q112, a fifth feature tile (Din 40)
    constexpr bool K3P = (OPT & 128) != 0;
    static_assert(!K3P || FOLD, "the three-body features run on the fold");
    // OPT & 256 (with 128): --k3-paths 3: also tr(M(a222)^3) a k, a sixth feature tile (Din 48); C1F[2] 4 n tiles
    constexpr bool K3A = (OPT & 256) != 0;
    static_assert(!K3A || K3P, "tr(A^3) runs with the p M q path");
    // OPT & 512 (with 128, lmax 3): --k3g 123:8/ppp, sum G(a b c) P1_a P2_b P3_c of the power spectrum's P columns, a
    // feature tile after K3's (FG)
    constexpr bool G1 = (OPT & 512) != 0;
    static_assert(!G1 || (K3P && L == 3), "the (1 2 3) triple runs on the K3 fold at lmax 3");
    constexpr int FG = CT + L + 1 + (K3A ? 1 : 0);
    // OPT & 1024 (with 512): --k3g 123:8/ppp,233:8/ppq, also sum G(b c d) P2_b P3_c Q3_d (feature tile FG + 1)
    constexpr bool G2 = (OPT & 1024) != 0;
    static_assert(!G2 || G1, "the (2 3 3) triple runs with the (1 2 3) one");
    // lmax 1 (no K3, 3 Dec 2026, the sub-1 ns B200 track): H 16, C 8 K2 4 (the l 1 features in columns 0-3 of tile CT)
    static_assert(DW == 0 || (FOLD && !G1 && (OPT & 16) == 0 && ((K3P && K3A && L == 2) || (!K3P && L == 1 && !DK34))),
                  "width diets: the one-layer K3 fold at lmax 2 (--k3-paths 3) or the lmax 1 fold, silu' stored");
    static_assert(!DK34 || DK24, "K3 4 packs with K2 4");
    constexpr int DTK = DT + (DK34 ? 1 : (K3P ? 1 : 0) + (K3A ? 1 : 0)) + (G1 ? 1 : 0) + (G2 ? 1 : 0), DKK = (DTK + 1) / 2;
    constexpr int XK3A = DK34 ? DT : DT + 1;  // the tr(A^3) feature tile (diets; the K3 p M q tile is DT)
    constexpr int TPB = NW / TW, PTH = v16_tile_h<L, SF, NB, TW>();
    constexpr int SSTR = b2v_send_stride<CV>();
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int sub = wid % TW, tib = wid / TW;
    int tile = blockIdx.x * TPB + tib;
    if (tile >= ntile) return;
    V16P_INIT
    // the tile's species, loaded before the record chain: read at the loop's top it was issued after the prologue's
    // records and its first use waited (ncu on the A100, 2 Dec: 3.9% of k1's stall samples). lmax 2 only: at lmax 3
    // the early load cost k1 2.15 -> 2.63 ns on the A100 (ks1, 2 Dec), at lmax 2 it gained 0.01-0.02 ns
    constexpr bool HZ = (L == 2);
    int zt_n = HZ ? __ldg(tz + tile) : 0;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)tib * PTH;
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, SF, NB> st{sGl + Sh::G_H + sub * Sh::STG_H};
    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;

    int my0 = 0, my1 = 0, myi = 0;  // myi: lane l < 16's atom (the index list's receiver)
    if (lane < 16) {
        const int i = tatom[tile * 16 + lane];
        if (i >= 0) { my0 = __ldg(row1 + i); my1 = __ldg(row1 + i + 1); myi = i; }
    }
    auto seek = [&](int& ca, int& cc, int& ce) {  // atoms sub, sub + TW, ... of the tile
        while (cc >= ce && (ca += TW) < 16) { cc = __shfl_sync(FULL, my0, ca); ce = __shfl_sync(FULL, my1, ca); }
    };
    auto first = [&](int& ca, int& cc, int& ce) {
        ca = sub; cc = __shfl_sync(FULL, my0, sub); ce = __shfl_sync(FULL, my1, sub);
        seek(ca, cc, ce);
    };
    // one edge record of atom ca: the float4 list, or the index list (xl.il, warp-uniform) with ca's position
    auto rec = [&](int ca, int e, bool live, float4& v) {
        if (xl.il) {
            const int ri = __shfl_sync(FULL, myi, ca & 15);
            if (live) v = v16_edge<true, (OPT & 8192) != 0>(vec4_1, xl, e, __ldg(xl.pos + ri));
        } else if (live) {
            v = __ldg(vec4_1 + e);
        }
    };
    const float irc = 1.0f / w.rc;
    struct EV { float x, y, z; int s, j; float q[C0 > 0 ? C0 : 1]; };
    auto load = [&](int ca, int cc, int ce, EV& r) {
        r.x = 1.0f; r.y = 0.0f; r.z = 0.0f; r.s = -1; r.j = 0;
#pragma unroll
        for (int c = 0; c < (C0 > 0 ? C0 : 1); ++c) r.q[c] = 0.0f;
        const bool live = ca < 16 && lane < ce - cc;
        float4 v = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        rec(ca, cc + lane, live, v);
        if (live) {
            const unsigned meta = __float_as_uint(v.w);
            r.x = v.x; r.y = v.y; r.z = v.z;
            r.s = (int)(meta & 7u);
            r.j = (int)(meta >> 3);
#pragma unroll
            for (int c = 0; c < C0; ++c) r.q[c] = __ldg(b.dS0 + (size_t)r.j * C0 + c);
        }
    };
    // OPT & 2: the raw edge records two passes ahead (decoded one pass later: an early decode waits for the load) and
    // s_j one pass ahead (s_j's address needs the record); a record of all-ones meta is no edge
    auto load_r = [&](int ca, int cc, int ce, float4& v) {
        v = make_float4(1.0f, 0.0f, 0.0f, __uint_as_float(0xffffffffu));
        rec(ca, cc + lane, ca < 16 && lane < ce - cc, v);
    };
    auto decode = [&](const float4& v, EV& r) {
        const unsigned meta = __float_as_uint(v.w);
        const bool ok = meta != 0xffffffffu;
        r.x = v.x; r.y = v.y; r.z = v.z;
        r.s = ok ? (int)(meta & 7u) : -1;
        r.j = ok ? (int)(meta >> 3) : 0;
#pragma unroll
        for (int c = 0; c < (C0 > 0 ? C0 : 1); ++c) r.q[c] = 0.0f;
    };
    auto load_q = [&](EV& r) {
        if (r.s >= 0) {
#pragma unroll
            for (int c = 0; c < C0; ++c) r.q[c] = __ldg(b.dS0 + (size_t)r.j * C0 + c);
        }
    };

    // OPT & 2048 (CH): the edges in chunks of <= 16 (one MMA k step), two chunks a pass; consecutive atoms' chunks share
    // a pass (a pass an atom left half the lanes idle at ~15 edges an atom: SrTiO3 at rc 3.6, leto 2 Dec)
    constexpr bool CH = (OPT & 2048) != 0;
    static_assert(!CH || ((OPT & 2) != 0 && !PT), "k1 chunked edges: raw-record prefetch, no persistent tiles");
    constexpr bool SHELL = (OPT & 16384) != 0;  // A4 shell (see kt_v16_shell_f)
    static_assert(!SHELL || (CH && S == 0 && C0 == 4 && (NB == 4 || NB == 8)), "the shell: chunked k1, S 0, c0 4, nb 4 / 8");
    int ca, cc, ce;
    first(ca, cc, ce);
    EV cur, nxt;
    float4 rn, rm;  // OPT & 2: raw records of the pass after cur and of the one after that
    int na = ca, nc = cc + 32, nce = ce;
    if constexpr (CH) {
        (void)nce;
    } else if constexpr ((OPT & 2) != 0) {
        seek(na, nc, nce);
        load_r(ca, cc, ce, rn);
        decode(rn, cur);
        load_q(cur);
        load_r(na, nc, nce, rn);
    } else {
        load(ca, cc, ce, cur);
    }
    const int tstep = gridDim.x * TPB;
    for (;;) {  // the warp's tiles (one unless PT)
    const int zt = HZ ? zt_n : tz[tile];
    const int* ta = tatom + tile * 16;
    const int next = tile + tstep;
    const bool more = PT && next < ntile;
    int ta_n = -1;  // PT: the next tile's atoms
    if constexpr (PT) {
        if (more && lane < 16) ta_n = __ldg(tatom + (size_t)next * 16 + lane);
        if (HZ && more) zt_n = __ldg(tz + next);
    }

    // 1. L1 edges (r < rc1) -> G
    // ARV (LOUPT_K1_ARRIVE, TW 2, chunked edges, OPT & 32): each warp writes its atoms' G to global from the fragments
    // (h + l / 2048 rounded, as the copy did), and the tile barrier becomes producer / consumer: warp 1 arrives and
    // exits, only warp 0 (the dense forward's) waits. The copy after the barrier and warp 1's wait go (ncu, B200 round g:
    // 25% of k1's stall samples sat on the barrier)
#ifdef LOUPT_K1_ARRIVE
    constexpr bool ARV = TW == 2 && PD >= 2 && (OPT & 32) != 0 && (OPT & 2048) != 0;
#else
    constexpr bool ARV = false;
#endif
    auto rnd_hl = [](uint32_t h, uint32_t l) {
        __half2 hh, ll;
        *reinterpret_cast<uint32_t*>(&hh) = h;
        *reinterpret_cast<uint32_t*>(&ll) = l;
        const float2 fh = __half22float2(hh), fl = __half22float2(ll);
        return h2u(__floats2half2_rn(fh.x + fl.x * (1.0f / 2048.0f), fh.y + fl.y * (1.0f / 2048.0f)));
    };
    auto store_G = [&](int a, float (&G)[NTS][4]) {
        uint32_t* gG = reinterpret_cast<uint32_t*>(b.dGh + (size_t)tile * Sh::G_H);
        if constexpr (SHELL) {  // the shell's l = 0 sums (row lm 0: lanes g8 0, columns 8 j + 2 t4 of C0 NB)
            const int ia = ta[a];
            if (g8 == 0 && ia >= 0) {
#pragma unroll
                for (int j = 0; j < NTS; ++j) {
                    const float2 g0 = __ldg(reinterpret_cast<const float2*>(b.dG0 + (size_t)(C0 * NB) * ia + 8 * j + 2 * t4));
                    G[j][0] += g0.x; G[j][1] += g0.y;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NTS; ++j) {
            const int sn = 8 * j + 2 * t4;
            uint32_t h, l;
            if (g8 < NLM) {
                split<PD>(G[j][0], G[j][1], h, l);
                const int o = Sh::gofs(g8, a, sn);
                *reinterpret_cast<uint32_t*>(sGh + o) = h;
                if constexpr (PD >= 2) *reinterpret_cast<uint32_t*>(sGl + o) = l;
                if constexpr (ARV) gG[o >> 1] = rnd_hl(h, l);
            }
            if (g8 + 8 < NLM) {
                split<PD>(G[j][2], G[j][3], h, l);
                const int o = Sh::gofs(g8 + 8, a, sn);
                *reinterpret_cast<uint32_t*>(sGh + o) = h;
                if constexpr (PD >= 2) *reinterpret_cast<uint32_t*>(sGl + o) = l;
                if constexpr (ARV) gG[o >> 1] = rnd_hl(h, l);
            }
        }
    };
    if constexpr (CH) {
        // chunks of this warp's atoms (a = sub, sub + TW, ...; at least one each, so every atom's G is stored): lane a < 16
        // holds atom a's count; chunk k's atom is the number of atoms whose inclusive chunk count is <= k
        int n_a = 0, nch = 0;
        if (lane < 16) {
            n_a = my1 - my0;
            nch = (lane % TW == sub) ? max(1, (n_a + 15) >> 4) : 0;
        }
        int incl = nch;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int t = __shfl_up_sync(FULL, incl, d);
            if (lane >= d) incl += t;
        }
        const int pre = incl - nch, total = __shfl_sync(FULL, incl, 15), npass = (total + 1) >> 1;
        auto katom = [&](int k) { return __popc(__ballot_sync(FULL, lane < 16 && incl <= k)); };
        // (a two-stage record fetch as in k3's lane-per-edge loop cost k1 +3% on leto, 3 Dec 2026: kept one stage here)
        auto crec = [&](int p, float4& v) {  // this lane's raw record of pass p (chunk 2 p + lane / 16)
            const int k = 2 * p + (lane >> 4);
            const int a0 = katom(2 * p), a1 = katom(2 * p + 1);
            const int a = (lane < 16 ? a0 : a1) & 15;
            const int q = k - __shfl_sync(FULL, pre, a);
            const int ne_ = __shfl_sync(FULL, n_a, a) - 16 * q;
            const int e = __shfl_sync(FULL, my0, a) + 16 * q + (lane & 15);
            v = make_float4(1.0f, 0.0f, 0.0f, __uint_as_float(0xffffffffu));
            rec(a, e, k < total && (lane & 15) < ne_, v);
        };
        crec(0, rn);
        decode(rn, cur);
        load_q(cur);
        crec(1, rn);
        int curA = -1;
        float G[NTS][4], Gx[NTS][4];
        zero(G); zero(Gx);
        LOUPT_UNROLL(LOUPT_K1_UNR)
        for (int p = 0; p < npass; ++p) {
            crec(p + 2, rm);
            decode(rn, nxt);
            load_q(nxt);
            {
                float Y[16], phi[kMaxNB];
#pragma unroll
                for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                if (cur.s >= 0) edge_basis<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, Y, phi);
                if constexpr (SHELL) {  // list 1 is cut at rc_ang: Y_lm s(r) for l >= 1 (OPT & 32768: l >= 2, --rc-ang-lmin 2)
                    if (cur.s >= 0) {
                        float sw, dsw;
                        v16_ang_sw(sqrtf(cur.x * cur.x + cur.y * cur.y + cur.z * cur.z), w2.ron_ang, w2.rc_ang, sw, dsw);
#pragma unroll
                        for (int lm = ((OPT & 32768) ? 4 : 1); lm < NLM; ++lm) Y[lm] *= sw;
                    }
                }
                stage_edge_v16<L, S, C0, PE, NB, (PE >= 3 ? PE : 1)>(st, lane, Y, phi, cur.s, cur.q);
            }
            __syncwarp();
            V16P(0)
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k = 2 * p + ks;
                if (k >= total) break;
                const int A = katom(k);
                if (A != curA) {
                    if (curA >= 0) {
                        fin(G, Gx);
                        store_G(curA, G);
                        zero(G); zero(Gx);
                    }
                    curA = A;
                }
                uint32_t ah[4], al[4];
                const int ea = 16 * ks + r8 + 8 * (mat >> 1), la = 8 * (mat & 1);
                ldsm4t(ah, st.yh(ea, la));
                if constexpr (PE >= 2) ldsm4t(al, st.yl(ea, la));
                const int eb = 16 * ks + r8 + 8 * (mat & 1);
#pragma unroll
                for (int jp = 0; jp < NTS / 2; ++jp) {
                    uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                    const int sb = 16 * jp + 8 * (mat >> 1);
                    ldsm4t(bh, st.fh(eb, sb));
                    if constexpr (PE >= 3) ldsm4t(bl, st.fl(eb, sb));
                    mma_p<PE>(G[2 * jp], Gx[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    mma_p<PE>(G[2 * jp + 1], Gx[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
            }
            __syncwarp();
            V16P(1)
            cur = nxt;
            rn = rm;
        }
        if (curA >= 0) {
            fin(G, Gx);
            store_G(curA, G);
        }
    } else {
        for (int a = sub; a < 16; a += TW) {
            float G[NTS][4], Gx[NTS][4];
            zero(G); zero(Gx);
            while (ca == a) {
                const int ne = min(32, ce - cc);
                int ma = 16, mc = 0, mce = 0;
                if constexpr ((OPT & 2) != 0) {
                    ma = na; mc = nc + 32; mce = nce;
                    seek(ma, mc, mce);
                    load_r(ma, mc, mce, rm);
                    decode(rn, nxt);
                    load_q(nxt);
                } else {
                    na = ca; nc = cc + 32; nce = ce;
                    seek(na, nc, nce);
                    load(na, nc, nce, nxt);
                }
                {
                    float Y[16], phi[kMaxNB];
#pragma unroll
                    for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                    for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                    if (lane < ne) edge_basis<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, Y, phi);
                    stage_edge_v16<L, S, C0, PE, NB, (PE >= 3 ? PE : 1)>(st, lane, Y, phi, lane < ne ? cur.s : -1, cur.q);
                }
                __syncwarp();
                V16P(0)
                const int nks = (ne + 15) >> 4;
                for (int ks = 0; ks < nks; ++ks) {
                    uint32_t ah[4], al[4];
                    const int ea = 16 * ks + r8 + 8 * (mat >> 1), la = 8 * (mat & 1);
                    ldsm4t(ah, st.yh(ea, la));
                    if constexpr (PE >= 2) ldsm4t(al, st.yl(ea, la));
                    const int eb = 16 * ks + r8 + 8 * (mat & 1);
#pragma unroll
                    for (int jp = 0; jp < NTS / 2; ++jp) {
                        uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                        const int sb = 16 * jp + 8 * (mat >> 1);
                        ldsm4t(bh, st.fh(eb, sb));
                        if constexpr (PE >= 3) ldsm4t(bl, st.fl(eb, sb));
                        mma_p<PE>(G[2 * jp], Gx[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                        mma_p<PE>(G[2 * jp + 1], Gx[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                    }
                }
                __syncwarp();
                V16P(1)
                ca = na; cc = nc; ce = nce; cur = nxt;
                if constexpr ((OPT & 2) != 0) { na = ma; nc = mc; nce = mce; rn = rm; }
            }
            fin(G, Gx);
#pragma unroll
            for (int j = 0; j < NTS; ++j) {
                const int sn = 8 * j + 2 * t4;
                uint32_t h, l;
                if (g8 < NLM) {
                    split<PD>(G[j][0], G[j][1], h, l);
                    *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(g8, a, sn)) = h;
                    if constexpr (PD >= 2) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(g8, a, sn)) = l;
                }
                if (g8 + 8 < NLM) {
                    split<PD>(G[j][2], G[j][3], h, l);
                    *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(g8 + 8, a, sn)) = h;
                    if constexpr (PD >= 2) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(g8 + 8, a, sn)) = l;
                }
            }
            V16P(1)
        }
    }
    if constexpr (ARV) {
        v16_tile_arrive<TPB, TW>(tib, sub);
        if (sub != 0) {
            V16P_FLUSH(4)
            return;
        }
    } else {
    v16_tile_bar<TPB, TW>(tib);
    {
        constexpr int N4 = Sh::G_H / 8;
        uint4* dstH = reinterpret_cast<uint4*>(b.dGh + (size_t)tile * Sh::G_H);
        const uint4* srcH = reinterpret_cast<const uint4*>(sGh);
        if constexpr (PD >= 2 && (OPT & 32) != 0) {
            // OPT & 32: k3 reads G as one binary16 rounded to nearest (h + l / 2048): the high halves alone are G
            // truncated toward zero, which shrank the forces by 0.1% (mean signed -1.04e-3 on leto, 1 Dec)
            const uint4* srcL = reinterpret_cast<const uint4*>(sGl);
            auto rn = [](uint32_t h, uint32_t l) {
                __half2 hh, ll;
                *reinterpret_cast<uint32_t*>(&hh) = h;
                *reinterpret_cast<uint32_t*>(&ll) = l;
                const float2 fh = __half22float2(hh), fl = __half22float2(ll);
                return h2u(__floats2half2_rn(fh.x + fl.x * (1.0f / 2048.0f), fh.y + fl.y * (1.0f / 2048.0f)));
            };
            for (int k = sub * 32 + lane; k < N4; k += TW * 32) {
                const uint4 hv = srcH[k], lv = srcL[k];
                dstH[k] = make_uint4(rn(hv.x, lv.x), rn(hv.y, lv.y), rn(hv.z, lv.z), rn(hv.w, lv.w));
            }
        } else {
            for (int k = sub * 32 + lane; k < N4; k += TW * 32) dstH[k] = srcH[k];
        }
        if constexpr (PD >= 2) {
            if constexpr ((OPT & 32) == 0) {  // OPT & 32: k3 recomputes A from G's high halves only
                uint4* dstL = reinterpret_cast<uint4*>(b.dGl + (size_t)tile * Sh::G_H);
                const uint4* srcL = reinterpret_cast<const uint4*>(sGl);
                for (int k = sub * 32 + lane; k < N4; k += TW * 32) dstL[k] = srcL[k];
            }
        }
    }
    }  // ARV
    V16P(2)
    if constexpr (TW > 1) {
        if (sub != 0) {  // the dense forward and the head run on the tile's first warp
            V16P_FLUSH(4)
            return;
        }
    }
    int my0n = 0, my1n = 0, myin = 0;  // PT: the next tile's rows
    if constexpr (PT) {
        if (ta_n >= 0) { my0n = __ldg(row1 + ta_n); my1n = __ldg(row1 + ta_n + 1); myin = ta_n; }
    }

    // 2. Dense forward (C 16, K2 8, H 32)
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);
    auto load_A = [&](int lm, float (&A)[CT][4]) {
        float Ax[CT][4];
        zero(A); zero(Ax);
        const int l = l_of<float>(lm);
#pragma unroll
        for (int ks = 0; ks < KSN; ++ks) {
            uint32_t ah[4], al[4];
            ldsm4(ah, sGh + Sh::gofs(lm, arow, 16 * ks + acol));
            if (PD >= 2) ldsm4(al, sGl + Sh::gofs(lm, arow, 16 * ks + acol));
            const size_t pb = ((size_t)(zt * KSN + ks) * CT) * 32 + lane;
#pragma unroll
            for (int j = 0; j < CT; ++j) mma_w<PD>(A[j], Ax[j], ah, al, ldw<PD>(w.C1[l], pb + j * 32));
        }
        fin(A, Ax);
    };
    auto load_PQ = [&](int l, const float (&A)[CT][4], float (&P)[2][4]) {
        float Px[2][4];
        zero(P); zero(Px);
        uint32_t ah[4], al[4];
        frag<PD>(A[0], A[1], ah, al);
#pragma unroll
        for (int j = 0; j < 2; ++j) mma_w<PD>(P[j], Px[j], ah, al, ldw<PD>(w.WpT[l], j * 32 + lane));
        fin(P, Px);
    };
    // OPT & 64: R = G Wb for a folded weight Wb ([S][KSN][NT][32], NT = R's n tiles)
    auto load_GW = [&](int lm, const void* Wb, auto& R) {
        constexpr int NT = (int)(sizeof(R) / sizeof(R[0]));
        float Rx[NT][4];
        zero(R); zero(Rx);
#pragma unroll
        for (int ks = 0; ks < KSN; ++ks) {
            uint32_t ah[4], al[4];
            ldsm4(ah, sGh + Sh::gofs(lm, arow, 16 * ks + acol));
            if (PD >= 2) ldsm4(al, sGl + Sh::gofs(lm, arow, 16 * ks + acol));
            const size_t pb = ((size_t)(zt * KSN + ks) * NT) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NT; ++j) mma_w<PD>(R[j], Rx[j], ah, al, ldw<PD>(Wb, pb + j * 32));
        }
        fin(R, Rx);
    };

    float F0 = 1.0f, F1a = 0.0f, F1 = 1.0f, F1b = 0.0f;
    uint32_t xnh[DKK][4], xnl[DKK][4];
    constexpr int NVT = (2 * CV) / 8;  // 1 (CV 4) or 2 (CV 8)
    {
        float* sVraw = reinterpret_cast<float*>(st.b);
        float feat[2 * DKK][4];  // K3P: tile 5 stays zero (the head's third k step) unless K3A
        zero(feat);
        float pk[3][4], qk[3][4], sk[5][4];  // K3P: p112 / q112 of the l 1 rows, then s_m(p, q) for the l 2 rows
        float ak[5][4];  // K3A: a222 of the l 2 rows
        float g1k[3][4], g1s[7][4];  // G1: P1 of the l 1 rows, then S_c = sum G P1_a P2_b
        float g2h[5][4], g2r[7][4], g2s[7][4];  // G2: P2 of the l 2 rows, P3 / Q3 of the l 3 rows
        zero(g1s);
        float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
        for (int lm = 0; lm < NLM; ++lm) {
            const int l = l_of<float>(lm);
            if constexpr (DK24) {  // width diets (lmax 2, K3 fold): packed P | Q tiles, see DW
                if (l == 0) {
                    float A[CT][4];
                    load_A(lm, A);
#pragma unroll
                    for (int j = 0; j < CT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) feat[j][e] = A[j][e];
                } else if (!K3P && l == 1) {  // lmax 1: P | Q one tile, no K3
                    float P[1][4];
                    load_GW(lm, w2.C1F[1], P);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float o = __shfl_xor_sync(FULL, P[0][e], 2);
                        if (t4 < 2) feat[CT][e] += P[0][e] * o;  // the l 1 features: columns 0-3 (4-7 stay zero)
                    }
                } else if (!K3P) {
                } else if (l == 1) {
                    const int m = lm - 1;
                    float P[DK34 ? 2 : 3][4];  // P | Q, then P112 | Q112 (K3 4) or P112, Q112
                    load_GW(lm, w2.C1F[1], P);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float o = __shfl_xor_sync(FULL, P[0][e], 2);
                        if (t4 < 2) feat[CT][e] += P[0][e] * o;  // the l 1 features: columns 0-3 of the tile
                        if constexpr (DK34) {
                            const float o3 = __shfl_xor_sync(FULL, P[1][e], 2);
                            pk[m][e] = t4 < 2 ? P[1][e] : o3;
                            qk[m][e] = t4 < 2 ? o3 : P[1][e];
                        } else {
                            pk[m][e] = P[1][e];
                            qk[m][e] = P[DK34 ? 1 : 2][e];
                        }
                    }
                    if (m == 2) k3_smat(pk, qk, sk);  // symmetric in p, q: valid on every lane
                } else {
                    const int m = lm - 4;
                    float P[DK34 ? 2 : 3][4];  // P | Q, then R112 | A222 (K3 4) or R112, A222
                    load_GW(lm, w2.C1F[2], P);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float o = __shfl_xor_sync(FULL, P[0][e], 2);
                        if (t4 >= 2) feat[CT][e] += P[0][e] * o;  // the l 2 features: columns 4-7
                        if constexpr (DK34) {
                            if (t4 < 2) feat[DT][e] += P[1][e] * sk[m][e];  // p M q on columns 0-3 (R112 there)
                            ak[m][e] = P[1][e];                              // A222 on columns 4-7
                        } else {
                            feat[DT][e] += P[1][e] * sk[m][e];
                            ak[m][e] = P[DK34 ? 1 : 2][e];
                        }
                    }
                    if (m == 4) {
                        float gk[5][4];
                        k3_a2g(ak, gk);
#pragma unroll
                        for (int mm = 0; mm < 5; ++mm)
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                if (!DK34 || t4 >= 2) feat[XK3A][e] += ak[mm][e] * gk[mm][e];
                    }
                }
                continue;
            }
            if constexpr (FOLD) {  // softnorm 0: no norms, P / Q and vr straight from G
                if (l == 0) {
                    float A[CT][4];
                    load_A(lm, A);
#pragma unroll
                    for (int j = 0; j < CT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) feat[j][e] = A[j][e];
                } else if (K3P && l == 1) {
                    const int m = lm - 1;
                    float P[4][4];
                    load_GW(lm, w2.C1F[1], P);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        feat[CT][e] += P[0][e] * P[1][e];
                        pk[m][e] = P[2][e];
                        qk[m][e] = P[3][e];
                    }
                    if constexpr (G1) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) g1k[m][e] = P[0][e];
                    }
                    if constexpr (!ONE) {
                        float vr_t[NVT][4];
                        load_GW(lm, w2.C1V, vr_t);
#pragma unroll
                        for (int j = 0; j < NVT; ++j)
#pragma unroll
                            for (int e = 0; e < 4; ++e) sVraw[((m * NVT + j) * 4 + e) * 32 + lane] = vr_t[j][e];
                    }
                    if (m == 2) k3_smat(pk, qk, sk);
                } else if (K3P && l == 2) {
                    const int m = lm - 4;
                    float P[K3A ? 4 : 3][4];
                    load_GW(lm, w2.C1F[2], P);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        feat[CT + 1][e] += P[0][e] * P[1][e];
                        feat[CT + L][e] += P[2][e] * sk[m][e];
                    }
                    if constexpr (G1) k3g123_s(m, g1k, P[0], g1s);
                    if constexpr (G2) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) g2h[m][e] = P[0][e];
                    }
                    if constexpr (K3A) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) ak[m][e] = P[K3A ? 3 : 0][e];
                        if (m == 4) {
                            float gk[5][4];
                            k3_a2g(ak, gk);
#pragma unroll
                            for (int mm = 0; mm < 5; ++mm)
#pragma unroll
                                for (int e = 0; e < 4; ++e) feat[CT + L + 1][e] += ak[mm][e] * gk[mm][e];
                        }
                    }
                } else {
                    float P[2][4];
                    load_GW(lm, w2.C1F[l], P);
#pragma unroll
                    for (int e = 0; e < 4; ++e) feat[CT + (l - 1)][e] += P[0][e] * P[1][e];
                    if constexpr (G1) {
                        if (l == 3) {
                            const int m3 = l == 3 ? lm - 9 : 0;
#pragma unroll
                            for (int e = 0; e < 4; ++e) feat[FG][e] += g1s[m3][e] * P[0][e];
                        }
                    }
                    if constexpr (G2) {
                        if (l == 3) {
                            const int m3 = lm - 9;
#pragma unroll
                            for (int e = 0; e < 4; ++e) { g2r[m3][e] = P[0][e]; g2s[m3][e] = P[1][e]; }
                            if (m3 == 6) k3g233_t(g2h, g2r, g2s, feat[FG + 1]);
                        }
                    }
                    if (!ONE && l == 1) {
                        const int m = lm - 1;
                        float vr_t[NVT][4];
                        load_GW(lm, w2.C1V, vr_t);
#pragma unroll
                        for (int j = 0; j < NVT; ++j)
#pragma unroll
                            for (int e = 0; e < 4; ++e) sVraw[((m * NVT + j) * 4 + e) * 32 + lane] = vr_t[j][e];
                    }
                }
                continue;
            }
            float A[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                q0 += A[j][0] * A[j][0] + A[j][1] * A[j][1];
                q1 += A[j][2] * A[j][2] + A[j][3] * A[j][3];
            }
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < CT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) feat[j][e] = A[j][e];
            } else {
                float P[2][4];
                load_PQ(l, A, P);
#pragma unroll
                for (int e = 0; e < 4; ++e) feat[CT + (l - 1)][e] += P[0][e] * P[1][e];
                if (!ONE && l == 1) {
                    const int m = lm - 1;
                    float vr_t[NVT][4], vx[NVT][4];
                    zero(vr_t); zero(vx);
                    uint32_t ah[4], al[4];
                    frag<PD>(A[0], A[1], ah, al);
#pragma unroll
                    for (int j = 0; j < NVT; ++j) mma_w<PD>(vr_t[j], vx[j], ah, al, ldw<PD>(w2.WvT, j * 32 + lane));
                    fin(vr_t, vx);
#pragma unroll
                    for (int j = 0; j < NVT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) sVraw[((m * NVT + j) * 4 + e) * 32 + lane] = vr_t[j][e];
                }
            }
        }
        q0 += __shfl_xor_sync(FULL, q0, 1); q0 += __shfl_xor_sync(FULL, q0, 2);
        q1 += __shfl_xor_sync(FULL, q1, 1); q1 += __shfl_xor_sync(FULL, q1, 2);
        const float DA = (float)(NLM * kC16);
        if (w.softnorm) {
            float f2;
            sn_F<float>(q0 / DA, w.c0, w.K, F0, F1a, f2);
            sn_F<float>(q1 / DA, w.c0, w.K, F1, F1b, f2);
        }
        float* fdst = b.dF0 + (size_t)tile * 4 * 32 + lane;
        fdst[0] = F0; fdst[32] = F1a; fdst[64] = F1; fdst[96] = F1b;
        // softnormed vs -> FP16 dSend[16 + m CV + k], vr -> dVr
#pragma unroll
        for (int m = 0; m < (ONE ? 0 : 3); ++m) {
            if constexpr (CV == 8) {
                const float s00 = sVraw[((m * 2 + 0) * 4 + 0) * 32 + lane], s01 = sVraw[((m * 2 + 0) * 4 + 1) * 32 + lane];
                const float s02 = sVraw[((m * 2 + 0) * 4 + 2) * 32 + lane], s03 = sVraw[((m * 2 + 0) * 4 + 3) * 32 + lane];
                const float r00 = sVraw[((m * 2 + 1) * 4 + 0) * 32 + lane], r01 = sVraw[((m * 2 + 1) * 4 + 1) * 32 + lane];
                const float r02 = sVraw[((m * 2 + 1) * 4 + 2) * 32 + lane], r03 = sVraw[((m * 2 + 1) * 4 + 3) * 32 + lane];
                if (ia0 >= 0) {
                    *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * 8 + 2 * t4) = __float22half2_rn(make_float2(s00 * F0, s01 * F0));
                    *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 8 + 2 * t4) = make_float2(r00 * F0, r01 * F0);
                }
                if (ia1 >= 0) {
                    *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * 8 + 2 * t4) = __float22half2_rn(make_float2(s02 * F1, s03 * F1));
                    *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 8 + 2 * t4) = make_float2(r02 * F1, r03 * F1);
                }
            } else {
                const float v00 = sVraw[(m * 4 + 0) * 32 + lane], v01 = sVraw[(m * 4 + 1) * 32 + lane];
                const float v02 = sVraw[(m * 4 + 2) * 32 + lane], v03 = sVraw[(m * 4 + 3) * 32 + lane];
                if (PK && t4 < 2) {  // vs[m][k] at 8 k + 5 + m, k = 2 t4, 2 t4 + 1
                    const int k = 2 * t4;
                    if (ia0 >= 0) {
                        __half* d = b.dSend + (size_t)ia0 * SSTR;
                        d[v16_pk_vs(m, k)] = __float2half_rn(v00 * F0); d[v16_pk_vs(m, k + 1)] = __float2half_rn(v01 * F0);
                    }
                    if (ia1 >= 0) {
                        __half* d = b.dSend + (size_t)ia1 * SSTR;
                        d[v16_pk_vs(m, k)] = __float2half_rn(v02 * F1); d[v16_pk_vs(m, k + 1)] = __float2half_rn(v03 * F1);
                    }
                } else if (t4 < 2) {
                    if (ia0 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * 4 + 2 * t4) = __float22half2_rn(make_float2(v00 * F0, v01 * F0));
                    if (ia1 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * 4 + 2 * t4) = __float22half2_rn(make_float2(v02 * F1, v03 * F1));
                } else {
                    if (ia0 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)) = make_float2(v00 * F0, v01 * F0);
                    if (ia1 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)) = make_float2(v02 * F1, v03 * F1);
                }
            }
        }
        float* ft = b.dFeat + (size_t)tile * DTK * 4 * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < DKK; ++ks) {
            const int j0 = 2 * ks, j1 = 2 * ks + 1;
            const float fa0 = j0 < CT ? F0 : F0 * F0, fb0_ = j0 < CT ? F1 : F1 * F1;
            const float fa1 = j1 < CT ? F0 : F0 * F0, fb1_ = j1 < CT ? F1 : F1 * F1;
            float x0[4] = {feat[j0][0] * fa0, feat[j0][1] * fa0, feat[j0][2] * fb0_, feat[j0][3] * fb0_};
            float x1[4] = {feat[j1][0] * fa1, feat[j1][1] * fa1, feat[j1][2] * fb1_, feat[j1][3] * fb1_};
            frag<PD>(x0, x1, xnh[ks], xnl[ks]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                ft[(j0 * 4 + e) * 32] = feat[j0][e];
                if (j1 < DTK) ft[(j1 * 4 + e) * 32] = feat[j1][e];
            }
        }
    }
    V16P(3)
    float4 r0n = make_float4(1.0f, 0.0f, 0.0f, __uint_as_float(0xffffffffu));  // PT: the next tile's first records
    if constexpr (PT) {
        if (more) {
            my0 = my0n; my1 = my1n; myi = myin;
            first(ca, cc, ce);
            na = ca; nc = cc + 32; nce = ce;
            seek(na, nc, nce);
            load_r(ca, cc, ce, r0n);
            load_r(na, nc, nce, rn);
        }
    }

    // 3. Head 1 (H 32) -> E1, dSilud, dHhh / dHhl; xm = h1 WxT + bx (Cm 16) -> FP16 dSend[0..15]
    const float* al1 = w.alpha + zt * (8 * NH);
    const float* u1 = w.u + zt * (8 * NH);
    float z1[NH][4], z1x[NH][4];
    zero(z1); zero(z1x);
#pragma unroll
    for (int ks = 0; ks < DKK; ++ks) {  // W1T: [DKK ks][NH nt] (K3P: rows 40-47 zero; K3A: Din 48)
        const size_t pb = (size_t)ks * NH * 32 + lane;
#pragma unroll
        for (int j = 0; j < NH; ++j) mma_w<PD>(z1[j], z1x[j], xnh[ks], xnl[ks], ldw<PD>(w.W1T, pb + j * 32));
    }
    fin(z1, z1x);

    float e0 = 0.0f, e1 = 0.0f;
    float h1[4][4];
    float* sdDst = b.dSilud + (size_t)tile * 4 * 4 * 32 + lane;
#pragma unroll
    for (int j = 0; j < NH; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int h = 8 * j + 2 * t4 + c;
            const float a1 = __ldg(al1 + h), u1v = __ldg(u1 + h);
            float sa0, da0, sa1, da1;
            silu_fast(z1[j][c] + a1, sa0, da0);
            silu_fast(z1[j][2 + c] + a1, sa1, da1);
            h1[j][c] = sa0; h1[j][2 + c] = sa1;
            e0 += u1v * sa0; e1 += u1v * sa1;
            if constexpr ((OPT & 16) == 0) {  // OPT & 16: kt_v16_k3 recomputes silu' from dFeat and dF0
                sdDst[(j * 4 + c) * 32] = da0;
                sdDst[(j * 4 + 2 + c) * 32] = da1;
            }
        }
    }
    e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
    e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
    if (t4 == 0) {
        if (ia0 >= 0) Eml[ia0] = w.scale * e0;
        if (ia1 >= 0) Eml[ia1] = w.scale * e1;
    }

    if constexpr (!ONE) {
    uint32_t hh[2][4], hl[2][4];
    frag<PD>(h1[0], h1[1], hh[0], hl[0]);
    frag<PD>(h1[2], h1[3], hh[1], hl[1]);
    uint32_t* hhDst = b.dHhh + (size_t)tile * 2 * 4 * 32 + lane;
    uint32_t* hlDst = b.dHhl + (size_t)tile * 2 * 4 * 32 + lane;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            hhDst[(ks * 4 + e) * 32] = hh[ks][e];
            if constexpr (PD >= 2) hlDst[(ks * 4 + e) * 32] = hl[ks][e];
        }

    float xm[2][4], xmx[2][4];
    zero(xm); zero(xmx);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int j = 0; j < 2; ++j) mma_w<PD>(xm[j], xmx[j], hh[ks], hl[ks], ldw<PD>(w2.WxT, (ks * 2 + j) * 32 + lane));
    fin(xm, xmx);
    const float* bx = w2.bx + zt * kCm;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = 8 * j + 2 * t4;
        const float b0 = __ldg(bx + c), b1 = __ldg(bx + c + 1);
        const int pc = PK ? v16_pk_xm(c) : c;  // xm[c], xm[c + 1]: one slot (c even)
        if (ia0 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + pc) = __float22half2_rn(make_float2(xm[j][0] + b0, xm[j][1] + b1));
        if (ia1 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + pc) = __float22half2_rn(make_float2(xm[j][2] + b0, xm[j][3] + b1));
    }
    }  // !ONE
    V16P(4)
    if (!more) break;
    decode(r0n, cur);
    load_q(cur);
    tile = next;
    }  // tiles
    V16P_FLUSH(4)
}

// ========================================================================= Kernel 3: Z1b + L1 dense reverse -> dG + L1 edges backward (ASM)
// TW warps a tile (TW 2 needs OPT & 1): the G copy, the dense reverse (by lm rows) and the edges (by atoms) are split
// between them; Z1b, Xb and the softnorm dot are computed by each.
#ifdef LOUPT_K3_MINB  // a -DLOUPT_K3_MINB=n build: n at every lmax
#define LOUPT_K3_MB(L) LOUPT_K3_MINB
#endif
#ifndef LOUPT_K3_MINB  // minimum resident blocks of k3's NW 2 instances: 6 on sm_80 (k3 at 168 registers: k3 -10..-13%,
                       // every point -2..-4% on the A100, deviation unchanged; fourth A100 job, 2 Dec), 1 elsewhere
                       // (sm_89 holds lmax 3 at 3 blocks by shared memory, and the cap cost its k3 +3..6%: v16_p40)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
#define LOUPT_K3_MINB 7  // was 6; 7 (and 8, the same times): k3 -10% again, u3r 9.04 -> 8.72 ns, one-layer rc 3.6
                         // 3.99 -> 3.76, deviation unchanged (A100 80GB PCIe, 2 Dec night, results/20261202-205051)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
#define LOUPT_K3_MINB 7  // sm_100 (B200): 151 -> 128 registers + 16 B stack, 6 -> 7 blocks an SM, k3 -10.6% (Modal B200, 2 Dec)
#else
#define LOUPT_K3_MINB 1
#endif
#endif
// sm_100 default: 9 blocks at lmax 2 (B200 round j, 3 Dec: k3 1.038 -> 1.006 ns, step -1.1%; lmax 3 at 9: +4.7%, so 7)
#ifndef LOUPT_K3_MB
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
#define LOUPT_K3_MB(L) ((L) == 2 ? 9 : LOUPT_K3_MINB)
#else
#define LOUPT_K3_MB(L) LOUPT_K3_MINB
#endif
#endif
// nb >= 8 keeps LOUPT_K3_MINB: at lmax 2 the 9-block cap (96 registers on sm_100a) spilled ~25 LDL / STL into each edge
// pass of the SB backward (census, 3 Dec); nb 4 unchanged
#define LOUPT_K3_MBN(L, NB) ((NB) >= 8 ? LOUPT_K3_MINB : LOUPT_K3_MB(L))
template <int L, int S, int C0, int NW, int PE, int PD, int CV, int NB, int OPT = 0, int TW = 1, bool ONE = false>
__global__ void __launch_bounds__(NW * 32, NW == 2 ? LOUPT_K3_MBN(L, NB) : 1) kt_v16_k3(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v16 w2,
    const int* __restrict__ row1, const float4* __restrict__ vec4_1, float* __restrict__ F, TcB2v16Bufs b, V16Il xl) {
    constexpr int SF = S + C0;
    using Sh = TcShape16<L, SF, NB>;
    constexpr int DW = (OPT >> 22) & 15;  // width diets: see kt_v16_k1
    constexpr bool DH16 = (DW & 1) != 0, DC8 = (DW & 2) != 0, DK24 = (DW & 4) != 0, DK34 = (DW & 8) != 0;
    constexpr int NLM = Sh::NLM, CT = DC8 ? 1 : Sh::CT, DT = DK24 ? CT + 1 : Sh::DT, KSN = Sh::KSN, NTS = Sh::NTS, TS = Sh::TS;
    constexpr int NH = DH16 ? 2 : 4, KH = NH / 2;  // the head's n tiles; Z1b's k steps
    static_assert(TW == 1 || (TW == 2 && (OPT & 1) && NW % 2 == 0), "two warps a tile: NW even, G by cp.async");
    constexpr bool FOLD = (OPT & 64) != 0;  // softnorm 0: Wp / Wv folded into C1 (w2.C1F / C1FT, w2.C1V / C1VT)
    constexpr bool K3P = (OPT & 128) != 0;  // with 64: --k3-paths 1, K3 8 (see kt_v16_k1)
    static_assert(!K3P || (FOLD && (OPT & 16) == 0), "the three-body features run on the fold, without OPT 16");
    constexpr bool K3A = (OPT & 256) != 0;  // with 128: --k3-paths 3 (tr(M(a)^3), see kt_v16_k1)
    static_assert(!K3A || K3P, "tr(A^3) runs with the p M q path");
    constexpr bool G1 = (OPT & 512) != 0;  // with 128, lmax 3: --k3g 123:8/ppp (see kt_v16_k1)
    static_assert(!G1 || (K3P && L == 3), "the (1 2 3) triple runs on the K3 fold at lmax 3");
    constexpr int FG = CT + L + 1 + (K3A ? 1 : 0);
    constexpr bool G2 = (OPT & 1024) != 0;  // with 512: + 233:8/ppq (see kt_v16_k1)
    static_assert(!G2 || G1, "the (2 3 3) triple runs with the (1 2 3) one");
    constexpr int NADJ = G2 ? 22 : 15;  // b.dAdj rows a tile: P1 / P2 / P3 (15), + Q3 (7)
    // lmax 1 (no K3, 3 Dec 2026, the sub-1 ns B200 track): H 16, C 8 K2 4 (the l 1 features in columns 0-3 of tile CT)
    static_assert(DW == 0 || (FOLD && !G1 && (OPT & 16) == 0 && ((K3P && K3A && L == 2) || (!K3P && L == 1 && !DK34))),
                  "width diets: the one-layer K3 fold at lmax 2 (--k3-paths 3) or the lmax 1 fold, silu' stored");
    static_assert(!DK34 || DK24, "K3 4 packs with K2 4");
    constexpr int DTK = DT + (DK34 ? 1 : (K3P ? 1 : 0) + (K3A ? 1 : 0)) + (G1 ? 1 : 0) + (G2 ? 1 : 0);
    constexpr int XK3A = DK34 ? DT : DT + 1;  // diets: the tr(A^3) feature tile (p M q: DT)
    // C1F[1] / C1F[2]'s n tiles: (P | Q | P112 | Q112), (P | Q | R112 | A222); K2 4: P | Q one tile; K3 4: the pairs too
    constexpr int NT1 = DK34 ? 2 : (DK24 ? (K3P ? 3 : 1) : 4);  // lmax 1 (no K3): P | Q only
    constexpr int NT2 = DK34 ? 2 : (DK24 ? (K3A ? 3 : 2) : (K3A ? 4 : 3));
    constexpr int TPB = NW / TW, PTH = v16_tile_h<L, SF, NB, TW>();
    constexpr int SSTR = b2v_send_stride<CV>();
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int sub = wid % TW, tib = wid / TW;
    const int tile = blockIdx.x * TPB + tib;
    if (tile >= ntile) return;
    V16P_INIT
    auto tbar = [&]() { v16_tile_bar<TPB, TW>(tib); };  // the TW warps of this tile

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)tib * PTH;
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, SF, NB> st{sGl + Sh::G_H + sub * Sh::STG_H};
    __half* sZero = sGl + Sh::G_H + TW * Sh::STG_H;
    float* sT = reinterpret_cast<float*>(st.b);
    // OPT & 4096 (SB): the L1 edges backward one edge a lane in FP32 (no staging, no MMAs): with G's 16 columns and k3
    // reading only G's high halves (OPT & 32), dG's row lm goes to the row's own hi and lo slots as FP32 (512 B each:
    // columns 0-7 / 8-15 of the tile's 16 atoms), written in place as the dense reverse finishes the row
    constexpr bool SB = (OPT & 4096) != 0;
    // NB 8 (S 0 C0 4: 32 columns): each slot holds 16 of the row's FP32 columns, atom a's at floats 16 a .. 16 a + 15
    static_assert(!SB || ((OPT & 32) != 0 && FOLD && Sh::SN == Sh::SNP && (NTS == 2 || NTS == 4) && (NB == 4 || S == 0)),
                  "k3 lane-per-edge backward: G high halves only, fold, 16 / 32 columns (no padding), NB 4 or S 0");
    constexpr int HC = 4 * NTS;  // FP32 columns of an atom in one slot (half the row's): 8 at 16 columns, 16 at 32
    auto sb_row = [&](int lm, int j) { return reinterpret_cast<float*>((j == 0 ? sGh : sGl) + lm * (16 * Sh::SNP)); };
    // OPT & 8192 (SP, with SB): two edges a lane in binary16 (HFMA2) for the dG contraction; list 1 sorted by sender species
    // within each receiver, every (receiver, species) run padded to even length with dead records (bench: LOUPT_V16_PAIR)
    constexpr bool SP = (OPT & 8192) != 0;
    static_assert(!SP || (SB && NB == 4), "the edge-paired backward runs on the lane-per-edge one, NB 4");
    constexpr bool SHELL = (OPT & 16384) != 0;  // A4 shell (see kt_v16_shell_f)
    static_assert(!SHELL || (SB && !SP && S == 0 && C0 == 4 && (NB == 4 || NB == 8)), "the shell: lane-per-edge k3, S 0, c0 4, nb 4 / 8");
    static_assert((OPT & 32768) == 0 || (SHELL && L >= 2), "--rc-ang-lmin 2 (OPT & 32768): the shell at lmax >= 2");
    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    if (lane < 8) reinterpret_cast<uint32_t*>(sZero)[lane] = 0u;

    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        const int i = ta[lane];
        myi = i;
        if (i >= 0) { my0 = __ldg(row1 + i); my1 = __ldg(row1 + i + 1); }
    }
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const float irc = 1.0f / w.rc;

    // L1 edge-loop helpers and state (atoms sub, sub + TW, ... of the tile). OPT & 4: the loop's prologue (the first two
    // passes' raw records, then the first pass's decode and s_j) runs before the dense reverse, which hides its chain of
    // loads (stall sampling, 1 Dec: the prologue's waits were ~20% of k3's samples when it ran after the dense reverse)
    auto seek = [&](int& ca_, int& cc_, int& ce_) {
        while (cc_ >= ce_ && (ca_ += TW) < 16) { cc_ = __shfl_sync(FULL, my0, ca_); ce_ = __shfl_sync(FULL, my1, ca_); }
    };
    struct EV { float x, y, z; int s, j; float q[C0 > 0 ? C0 : 1]; };
    // one edge record of atom ca_: the float4 list, or the index list (xl.il, warp-uniform) with ca_'s position
    auto rec = [&](int ca_, int e, bool live, float4& v) {
        if (xl.il) {
            const int ri = __shfl_sync(FULL, myi, ca_ & 15);
            if (live) v = v16_edge<true, (OPT & 8192) != 0>(vec4_1, xl, e, __ldg(xl.pos + ri));
        } else if (live) {
            v = __ldg(vec4_1 + e);
        }
    };
    auto load = [&](int ca_, int cc_, int ce_, EV& r) {
        r.x = 1.0f; r.y = 0.0f; r.z = 0.0f; r.s = -1; r.j = 0;
#pragma unroll
        for (int c = 0; c < (C0 > 0 ? C0 : 1); ++c) r.q[c] = 0.0f;
        const bool live = ca_ < 16 && lane < ce_ - cc_;
        float4 v = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        rec(ca_, cc_ + lane, live, v);
        if (live) {
            const unsigned meta = __float_as_uint(v.w);
            r.x = v.x; r.y = v.y; r.z = v.z;
            r.s = (int)(meta & 7u);
            r.j = (int)(meta >> 3);
#pragma unroll
            for (int c = 0; c < C0; ++c) r.q[c] = __ldg(b.dS0 + (size_t)r.j * C0 + c);
        }
    };
    // OPT & 2: the raw edge records two passes ahead (decoded one pass later: an early decode waits for the load)
    // and s_j one pass ahead (s_j's address needs the record); a record of all-ones meta is no edge
    auto load_r = [&](int ca_, int cc_, int ce_, float4& v) {
        v = make_float4(1.0f, 0.0f, 0.0f, __uint_as_float(0xffffffffu));
        rec(ca_, cc_ + lane, ca_ < 16 && lane < ce_ - cc_, v);
    };
    auto decode = [&](const float4& v, EV& r) {
        const unsigned meta = __float_as_uint(v.w);
        const bool ok = meta != 0xffffffffu;
        r.x = v.x; r.y = v.y; r.z = v.z;
        r.s = ok ? (int)(meta & 7u) : -1;
        r.j = ok ? (int)(meta >> 3) : 0;
#pragma unroll
        for (int c = 0; c < (C0 > 0 ? C0 : 1); ++c) r.q[c] = 0.0f;
    };
    auto load_q = [&](EV& r) {
        if (r.s >= 0) {
#pragma unroll
            for (int c = 0; c < C0; ++c) r.q[c] = __ldg(b.dS0 + (size_t)r.j * C0 + c);
        }
    };
    static_assert((OPT & 4) == 0 || (OPT & 2) != 0, "k3: the early prologue needs the raw-record prefetch");
    int ca = sub, cc = 0, ce = 0, na = 0, nc = 0, nce = 0;
    EV cur, nxt;
    float4 rn, rm, r0;  // OPT & 2: raw records of the pass after cur and of the one after that; r0: the first pass's
    auto prologue_a = [&]() {
        ca = sub; cc = __shfl_sync(FULL, my0, sub); ce = __shfl_sync(FULL, my1, sub);
        seek(ca, cc, ce);
        na = ca; nc = cc + 32; nce = ce;
        seek(na, nc, nce);
        load_r(ca, cc, ce, r0);
        load_r(na, nc, nce, rn);
    };
    auto prologue_b = [&]() {
        decode(r0, cur);
        load_q(cur);
    };

    if constexpr (OPT & 1) {  // G (hi, lo) -> shared memory, asynchronous: waited for before the dense reverse
        constexpr int N4 = Sh::G_H / 8;
        const uint4* srcH = reinterpret_cast<const uint4*>(b.dGh + (size_t)tile * Sh::G_H);
        uint4* dstH = reinterpret_cast<uint4*>(sGh);
#pragma unroll
        for (int k = sub * 32 + lane; k < N4; k += TW * 32) cp_async16(dstH + k, srcH + k);
        if constexpr (PD >= 2 && (OPT & 32) == 0) {
            const uint4* srcL = reinterpret_cast<const uint4*>(b.dGl + (size_t)tile * Sh::G_H);
            uint4* dstL = reinterpret_cast<uint4*>(sGl);
#pragma unroll
            for (int k = sub * 32 + lane; k < N4; k += TW * 32) cp_async16(dstL + k, srcL + k);
        }
    }

    // 1. Z1b = dSilud * (dHb + xmb Wx) (H 32: 4 n-tiles, 2 k steps)
    uint32_t zbh[2][4], zbl[2][4];
    {
        float m0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!ONE && ia0 >= 0) {
            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia0 * kCm + 2 * t4));
            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia0 * kCm + 8 + 2 * t4));
            m0[0] = a0.x; m0[1] = a0.y; m1[0] = a1.x; m1[1] = a1.y;
        }
        if (!ONE && ia1 >= 0) {
            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia1 * kCm + 2 * t4));
            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia1 * kCm + 8 + 2 * t4));
            m0[2] = a0.x; m0[3] = a0.y; m1[2] = a1.x; m1[3] = a1.y;
        }
        uint32_t mh[4], ml[4];
        frag<PD>(m0, m1, mh, ml);
        const float* hbSrc = b.dHb + (size_t)tile * 4 * 4 * 32 + lane;
        float sd[4][4];  // silu'(z1 + alpha) of the head 1
        if constexpr ((OPT & 16) != 0) {
            // recomputed as kt_v16_k1 does (same fragments and products: the same values) from dFeat and dF0, which
            // the dense reverse reads anyway; saves dSilud's write and read (256 B an atom)
            const float* fq = b.dF0 + (size_t)tile * 4 * 32 + lane;
            const float G0 = fq[0], G1 = fq[64];
            const float* ftq = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
            constexpr int DK1 = Sh::DK;
            uint32_t xh[DK1][4], xl[DK1][4];
#pragma unroll
            for (int ks = 0; ks < DK1; ++ks) {
                const int j0 = 2 * ks, j1 = 2 * ks + 1;
                const float fa0 = j0 < CT ? G0 : G0 * G0, fb0_ = j0 < CT ? G1 : G1 * G1;
                const float fa1 = j1 < CT ? G0 : G0 * G0, fb1_ = j1 < CT ? G1 : G1 * G1;
                float x0[4] = {ftq[(j0 * 4 + 0) * 32] * fa0, ftq[(j0 * 4 + 1) * 32] * fa0,
                               ftq[(j0 * 4 + 2) * 32] * fb0_, ftq[(j0 * 4 + 3) * 32] * fb0_};
                float x1[4] = {ftq[(j1 * 4 + 0) * 32] * fa1, ftq[(j1 * 4 + 1) * 32] * fa1,
                               ftq[(j1 * 4 + 2) * 32] * fb1_, ftq[(j1 * 4 + 3) * 32] * fb1_};
                frag<PD>(x0, x1, xh[ks], xl[ks]);
            }
            float z1[4][4], z1x[4][4];
            zero(z1); zero(z1x);
#pragma unroll
            for (int ks = 0; ks < DK1; ++ks) {
                const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_w<PD>(z1[j], z1x[j], xh[ks], xl[ks], ldw<PD>(w.W1T, pb + j * 32));
            }
            fin(z1, z1x);
            const float* al1 = w.alpha + zt * kH16;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float a1 = __ldg(al1 + 8 * j + 2 * t4 + c);
                    float s_, d0, d1;
                    silu_fast(z1[j][c] + a1, s_, d0);
                    silu_fast(z1[j][2 + c] + a1, s_, d1);
                    sd[j][c] = d0; sd[j][2 + c] = d1;
                }
        } else {
            const float* sdSrc = b.dSilud + (size_t)tile * 4 * 4 * 32 + lane;
#pragma unroll
            for (int j = 0; j < NH; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) sd[j][e] = sdSrc[(j * 4 + e) * 32];
        }
        float hb[4][4], hbx[4][4];
        zero(hb); zero(hbx);
        if constexpr (ONE) {  // one layer: dE/dh1 = scale sw_i u1 (kt_v16_k1's Eml, weighted by sw_i in k_frame_reduce)
            const float* u1 = w.u + zt * (8 * NH);
            const float s0 = ia0 >= 0 ? __ldg(b.sw + ia0) : 0.0f, s1 = ia1 >= 0 ? __ldg(b.sw + ia1) : 0.0f;
#pragma unroll
            for (int j = 0; j < NH; ++j) {
                const float ua = w.scale * __ldg(u1 + 8 * j + 2 * t4), ub = w.scale * __ldg(u1 + 8 * j + 2 * t4 + 1);
                hb[j][0] = ua * s0 * sd[j][0]; hb[j][1] = ub * s0 * sd[j][1]; hb[j][2] = ua * s1 * sd[j][2]; hb[j][3] = ub * s1 * sd[j][3];
            }
            (void)hbSrc; (void)mh; (void)ml;
        } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], mh, ml, ldw<PD>(w2.Wx, j * 32 + lane));
        fin(hb, hbx);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) hb[j][e] = (hb[j][e] + hbSrc[(j * 4 + e) * 32]) * sd[j][e];
        }
        frag<PD>(hb[0], hb[1], zbh[0], zbl[0]);
        frag<PD>(hb[2], hb[3], zbh[1], zbl[1]);
    }

    // 2. Xb = Z1b W1 (DT 4 tiles; 5 with K3P; H 16: one k step)
    float xb[DTK][4], xbx[DTK][4];
    zero(xb); zero(xbx);
#pragma unroll
    for (int ks = 0; ks < KH; ++ks) {
        const size_t pb = (size_t)ks * DTK * 32 + lane;
#pragma unroll
        for (int j = 0; j < DTK; ++j) mma_w<PD>(xb[j], xbx[j], zbh[ks], zbl[ks], ldw<PD>(w.W1, pb + j * 32));
    }
    fin(xb, xbx);
    if constexpr ((OPT & 4) != 0) prologue_a();

    const float* fsrc = b.dF0 + (size_t)tile * 4 * 32 + lane;
    const float F0 = fsrc[0], F1a = fsrc[32], F1 = fsrc[64], F1b = fsrc[96];
    V16P(0)

    if constexpr (OPT & 1) {
        cp_async_wait_all();
    } else {
        constexpr int N4 = Sh::G_H / 8;
        uint4* dstH = reinterpret_cast<uint4*>(sGh);
        const uint4* srcH = reinterpret_cast<const uint4*>(b.dGh + (size_t)tile * Sh::G_H);
        for (int k = lane; k < N4; k += 32) dstH[k] = srcH[k];
        if constexpr (PD >= 2 && (OPT & 32) == 0) {
            uint4* dstL = reinterpret_cast<uint4*>(sGl);
            const uint4* srcL = reinterpret_cast<const uint4*>(b.dGl + (size_t)tile * Sh::G_H);
            for (int k = lane; k < N4; k += 32) dstL[k] = srcL[k];
        }
    }
    tbar();
    V16P(1)
    if constexpr ((OPT & 4) != 0) prologue_b();

    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);
    auto load_A = [&](int lm, float (&A)[CT][4]) {  // OPT & 32: from G's high halves (k1 stores no low halves)
        float Ax[CT][4];
        zero(A); zero(Ax);
        const int l = l_of<float>(lm);
#pragma unroll
        for (int ks = 0; ks < KSN; ++ks) {
            uint32_t ah[4], al[4] = {0u, 0u, 0u, 0u};
            ldsm4(ah, sGh + Sh::gofs(lm, arow, 16 * ks + acol));
            if (PD >= 2 && (OPT & 32) == 0) ldsm4(al, sGl + Sh::gofs(lm, arow, 16 * ks + acol));
            const size_t pb = ((size_t)(zt * KSN + ks) * CT) * 32 + lane;
#pragma unroll
            for (int j = 0; j < CT; ++j) mma_w<PD>(A[j], Ax[j], ah, al, ldw<PD>(w.C1[l], pb + j * 32));
        }
        fin(A, Ax);
    };
    auto load_PQ = [&](int l, const float (&A)[CT][4], float (&P)[2][4]) {
        float Px[2][4];
        zero(P); zero(Px);
        uint32_t ah[4], al[4];
        frag<PD>(A[0], A[1], ah, al);
#pragma unroll
        for (int j = 0; j < 2; ++j) mma_w<PD>(P[j], Px[j], ah, al, ldw<PD>(w.WpT[l], j * 32 + lane));
        fin(P, Px);
    };
    // OPT & 64: R = G Wb for a folded weight Wb ([S][KSN][NT][32]); OPT & 32: G's high halves only, as load_A
    auto load_GW = [&](int lm, const void* Wb, auto& R) {
        constexpr int NT = (int)(sizeof(R) / sizeof(R[0]));
        float Rx[NT][4];
        zero(R); zero(Rx);
#pragma unroll
        for (int ks = 0; ks < KSN; ++ks) {
            uint32_t ah[4], al[4] = {0u, 0u, 0u, 0u};
            ldsm4(ah, sGh + Sh::gofs(lm, arow, 16 * ks + acol));
            if (PD >= 2 && (OPT & 32) == 0) ldsm4(al, sGl + Sh::gofs(lm, arow, 16 * ks + acol));
            const size_t pb = ((size_t)(zt * KSN + ks) * NT) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NT; ++j) mma_w<PD>(R[j], Rx[j], ah, al, ldw<PD>(Wb, pb + j * 32));
        }
        fin(R, Rx);
    };
    // K3P: n tiles j0 .. j0 + NT - 1 of a folded weight with ntt n tiles
    auto load_GWt = [&](int lm, const void* Wb, int ntt, int j0, auto& R) {
        constexpr int NT = (int)(sizeof(R) / sizeof(R[0]));
        float Rx[NT][4];
        zero(R); zero(Rx);
#pragma unroll
        for (int ks = 0; ks < KSN; ++ks) {
            uint32_t ah[4], al[4] = {0u, 0u, 0u, 0u};
            ldsm4(ah, sGh + Sh::gofs(lm, arow, 16 * ks + acol));
            if (PD >= 2 && (OPT & 32) == 0) ldsm4(al, sGl + Sh::gofs(lm, arow, 16 * ks + acol));
            const size_t pb = ((size_t)(zt * KSN + ks) * ntt + j0) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NT; ++j) mma_w<PD>(R[j], Rx[j], ah, al, ldw<PD>(Wb, pb + j * 32));
        }
        fin(R, Rx);
    };
    // OPT & 64: the adjoint of G's row lm, gb (NTS n tiles of 8 sn), into sGh (/ sGl for PE 3) as the unfolded path stores it
    auto store_gb = [&](int lm, float (&gb)[NTS][4]) {
        __syncwarp();
        if constexpr (SB) {  // FP32 rows for the lane-per-edge backward: columns 8 j' .. 8 j' + 7 of row lm in half j' of the
                             // row's hi / lo slots (sGh / sGl), atom a's 8 at floats 8 a .. 8 a + 7 (see sb_row)
#pragma unroll
            for (int j = 0; j < NTS; ++j) {
                float* rw = sb_row(lm, (8 * j) / HC) + (8 * j) % HC + 2 * t4;  // HC 8: slot j, columns 2 t4
                *reinterpret_cast<float2*>(rw + HC * g8) = make_float2(gb[j][0], gb[j][1]);
                *reinterpret_cast<float2*>(rw + HC * (g8 + 8)) = make_float2(gb[j][2], gb[j][3]);
            }
            return;
        }
#pragma unroll
        for (int j = 0; j < NTS; ++j) {
            const int sn = 8 * j + 2 * t4;
            uint32_t h, lo;
            split<(PE >= 3 ? 2 : 1)>(gb[j][0], gb[j][1], h, lo);
            *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8, sn)) = h;
            if constexpr (PE >= 3) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8, sn)) = lo;
            split<(PE >= 3 ? 2 : 1)>(gb[j][2], gb[j][3], h, lo);
            *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8 + 8, sn)) = h;
            if constexpr (PE >= 3) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8 + 8, sn)) = lo;
        }
    };

    {
        const float* fts = b.dFeat + (size_t)tile * DTK * 4 * 32 + lane;
        float sdot0 = 0.0f, sdot1 = 0.0f;
        if constexpr (!FOLD) {  // OPT & 64 runs with softnorm 0 only: F0 = F1 = 1, no softnorm dot
#pragma unroll
        for (int j = 0; j < DT; ++j) {
            const float f00 = fts[(j * 4 + 0) * 32], f01 = fts[(j * 4 + 1) * 32];
            const float f10 = fts[(j * 4 + 2) * 32], f11 = fts[(j * 4 + 3) * 32];
            const float mult = (j < CT) ? 1.0f : 2.0f;
            const float fa0 = (j < CT) ? F0 : F0 * F0, fa1 = (j < CT) ? F1 : F1 * F1;
            sdot0 += mult * (xb[j][0] * f00 * fa0 + xb[j][1] * f01 * fa0);
            sdot1 += mult * (xb[j][2] * f10 * fa1 + xb[j][3] * f11 * fa1);
            xb[j][0] *= fa0; xb[j][1] *= fa0; xb[j][2] *= fa1; xb[j][3] *= fa1;
        }
        if (!ONE && 2 * t4 < CV) {
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                auto vsp = [&](int ia) {  // vs[m][2 t4 .. + 1] of atom ia, either layout
                    const __half* s = b.dSend + (size_t)ia * SSTR;
                    if (CV == 4 && b.pk) return make_float2(__half2float(__ldg(s + v16_pk_vs(m, 2 * t4))), __half2float(__ldg(s + v16_pk_vs(m, 2 * t4 + 1))));
                    return __half22float2(__ldg(reinterpret_cast<const __half2*>(s + 16 + m * CV + 2 * t4)));
                };
                if (ia0 >= 0) {
                    const float2 vs0 = vsp(ia0);
                    const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * CV + 2 * t4));
                    const float2 vr0 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)ia0 * 3 + m) * CV + 2 * t4));
                    const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * CV + 2 * t4));
                    sdot0 += vs0.x * vsb0.x + vs0.y * vsb0.y + vr0.x * vrb0.x + vr0.y * vrb0.y;
                }
                if (ia1 >= 0) {
                    const float2 vs1 = vsp(ia1);
                    const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * CV + 2 * t4));
                    const float2 vr1 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)ia1 * 3 + m) * CV + 2 * t4));
                    const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * CV + 2 * t4));
                    sdot1 += vs1.x * vsb1.x + vs1.y * vsb1.y + vr1.x * vrb1.x + vr1.y * vrb1.y;
                }
            }
        }
        sdot0 += __shfl_xor_sync(FULL, sdot0, 1); sdot0 += __shfl_xor_sync(FULL, sdot0, 2);
        sdot1 += __shfl_xor_sync(FULL, sdot1, 1); sdot1 += __shfl_xor_sync(FULL, sdot1, 2);
        }
        const float DA = (float)(NLM * kC16);
        const float c_sn0 = (w.softnorm && F0 > 0.0f) ? (2.0f * F1a * (sdot0 / F0) / DA) : 0.0f;
        const float c_sn1 = (w.softnorm && F1 > 0.0f) ? (2.0f * F1b * (sdot1 / F1) / DA) : 0.0f;

        // K3P: the three-body columns' adjoints before the rows: p112 / q112's (l 1 rows) need r112, r112's (l 2 rows)
        // p112 / q112; each warp recomputes the columns it needs from G (KSN 1: a few products a row)
        float pbk[3][4], qbk[3][4], rbk[5][4], abk[5][4];  // abk: K3A's a222 adjoints (l 2 warp)
        // G1: the triple's bars of P1 / P2 / P3 (lm rows 1-15) go to b.dAdj in the pre-pass and are read back by row
        float* adj = b.dAdj + (size_t)tile * NADJ * 4 * 32 + lane;  // G2: rows 15-21 Q3's bars
        if constexpr (K3P && DK24) {  // width diets: every warp forms all the bars (packed tiles, see kt_v16_k1)
            float pk[3][4], qk[3][4], rk[5][4], ak[5][4];
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                if constexpr (DK34) {  // P112 | Q112 in tile 1
                    float R[1][4];
                    load_GWt(1 + m, w2.C1F[1], NT1, 1, R);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float o = __shfl_xor_sync(FULL, R[0][e], 2);
                        pk[m][e] = t4 < 2 ? R[0][e] : o;
                        qk[m][e] = t4 < 2 ? o : R[0][e];
                    }
                } else {
                    float R[2][4];
                    load_GWt(1 + m, w2.C1F[1], NT1, 1, R);
#pragma unroll
                    for (int e = 0; e < 4; ++e) { pk[m][e] = R[0][e]; qk[m][e] = R[1][e]; }
                }
            }
#pragma unroll
            for (int m = 0; m < 5; ++m) {
                float R[DK34 ? 1 : 2][4];
                load_GWt(4 + m, w2.C1F[2], NT2, 1, R);
#pragma unroll
                for (int e = 0; e < 4; ++e) { rk[m][e] = R[0][e]; ak[m][e] = R[DK34 ? 0 : 1][e]; }
            }
            float sk[5][4], gk[5][4];
            k3_smat(pk, qk, sk);
            k3_a2g(ak, gk);
#pragma unroll
            for (int m = 0; m < 5; ++m)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    rbk[m][e] = xb[DT][e] * sk[m][e];               // K3 4: valid on t4 0 / 1 (columns 0-3)
                    abk[m][e] = 3.0f * xb[XK3A][e] * gk[m][e];      // K3 4: valid on t4 2 / 3
                }
            if constexpr (DK34) {  // p112b / q112b need r112 and p M q's bar of the lane's column k: lanes t4 2 / 3 take them
                                   // from their partner
                float rr[5][4], xx[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float xo = __shfl_xor_sync(FULL, xb[DT][e], 2);
                    xx[e] = t4 < 2 ? xb[DT][e] : xo;
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        const float ro = __shfl_xor_sync(FULL, rk[m][e], 2);
                        rr[m][e] = t4 < 2 ? rk[m][e] : ro;
                    }
                }
                k3_mvec(rr, xx, pk, qk, pbk, qbk);
            } else {
                k3_mvec(rk, xb[DT], pk, qk, pbk, qbk);
            }
            if constexpr (TW == 2) tbar();
        } else if constexpr (K3P) {
            float pk[3][4], qk[3][4];
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                float R[2][4];
                load_GWt(1 + m, w2.C1F[1], 4, 2, R);
#pragma unroll
                for (int e = 0; e < 4; ++e) { pk[m][e] = R[0][e]; qk[m][e] = R[1][e]; }
            }
            if (TW == 1 || sub == 1) {
                float sk[5][4];
                k3_smat(pk, qk, sk);
#pragma unroll
                for (int m = 0; m < 5; ++m)
#pragma unroll
                    for (int e = 0; e < 4; ++e) rbk[m][e] = xb[CT + L][e] * sk[m][e];
                if constexpr (K3A) {
                    float ak[5][4], gk[5][4];
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        float R[1][4];
                        load_GWt(4 + m, w2.C1F[2], NT2, 3, R);
#pragma unroll
                        for (int e = 0; e < 4; ++e) ak[m][e] = R[0][e];
                    }
                    k3_a2g(ak, gk);
#pragma unroll
                    for (int m = 0; m < 5; ++m)
#pragma unroll
                        for (int e = 0; e < 4; ++e) abk[m][e] = 3.0f * xb[CT + L + 1][e] * gk[m][e];
                }
            }
            if (TW == 1 || sub == 0) {
                float rk[5][4];
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                    float R[1][4];
                    load_GWt(4 + m, w2.C1F[2], NT2, 2, R);
#pragma unroll
                    for (int e = 0; e < 4; ++e) rk[m][e] = R[0][e];
                }
                k3_mvec(rk, xb[CT + L], pk, qk, pbk, qbk);
            }
            if constexpr (G1) {  // P1 / P2 / P3 recomputed from G (tile 0 of each fold), then t's bars
                float p1[3][4], p2[5][4], p3[7][4];
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    float R[1][4];
                    load_GWt(1 + m, w2.C1F[1], 4, 0, R);
#pragma unroll
                    for (int e = 0; e < 4; ++e) p1[m][e] = R[0][e];
                }
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                    float R[1][4];
                    load_GWt(4 + m, w2.C1F[2], NT2, 0, R);
#pragma unroll
                    for (int e = 0; e < 4; ++e) p2[m][e] = R[0][e];
                }
                float q3[7][4];  // G2: Q3 (C1F[3]'s second tile)
#pragma unroll
                for (int m = 0; m < 7; ++m) {
                    float R[G2 ? 2 : 1][4];
                    load_GWt(9 + m, w2.C1F[3], 2, 0, R);
#pragma unroll
                    for (int e = 0; e < 4; ++e) { p3[m][e] = R[0][e]; if constexpr (G2) q3[m][e] = R[G2 ? 1 : 0][e]; }
                }
                float gb1[3][4], gb2[5][4], gb3[7][4];
                k3g123_adj(xb[FG], p1, p2, p3, gb1, gb2, gb3);
                float gq3[7][4];
                if constexpr (G2) {
                    float bh[5][4], br[7][4];
                    k3g233_adj(xb[FG + 1], p2, p3, q3, bh, br, gq3);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
#pragma unroll
                        for (int m = 0; m < 5; ++m) gb2[m][e] += bh[m][e];
#pragma unroll
                        for (int m = 0; m < 7; ++m) gb3[m][e] += br[m][e];
                    }
                }
                if (TW == 1 || sub == 0) {  // TW 2: both warps hold the same values; one writes
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
#pragma unroll
                        for (int m = 0; m < 3; ++m) adj[((0 + m) * 4 + e) * 32] = gb1[m][e];
#pragma unroll
                        for (int m = 0; m < 5; ++m) adj[((3 + m) * 4 + e) * 32] = gb2[m][e];
#pragma unroll
                        for (int m = 0; m < 7; ++m) adj[((8 + m) * 4 + e) * 32] = gb3[m][e];
                        if constexpr (G2) {
#pragma unroll
                            for (int m = 0; m < 7; ++m) adj[((15 + m) * 4 + e) * 32] = gq3[m][e];
                        }
                    }
                }
            }
            // TW 2: the other warp's rows of G are read above, and the lm loop overwrites each row with its adjoint
            // (store_gb): wait for both warps' reads first
            if constexpr (TW == 2) tbar();
        }

#pragma unroll
        for (int lm = 0; lm < NLM; ++lm) {
            if (!v16_owns_lm<TW>(lm, sub)) continue;
            const int l = l_of<float>(lm);
            if constexpr (FOLD) {
                // l 0: dG = xb C1^T (no A: softnorm 0); l >= 1: P / Q = G C1F recomputed, dG = (xb Q, xb P) C1F^T
                // (+ vb C1V^T on l 1): no A, no Wp / Wv products
                float gb[NTS][4], gbx[NTS][4];
                zero(gb); zero(gbx);
                const size_t pbT = (size_t)(zt * NTS) * 32 + lane;
                uint32_t ah[4], al[4];
                if (l == 0) {
                    // C 8: C1T[0]'s rows 8-15 are zero (the host pads K to 16), so xb[1] (the next tile) adds nothing
                    frag<PD>(xb[0], xb[1], ah, al);
#pragma unroll
                    for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w.C1T[0], pbT + j * 32));
                } else if constexpr (DK24) {
                    // width diets: P | Q one tile; dG = (Pb | Qb | the K3 bars) C1FT[l], K = 16 (K3 4) or 24 (K3 8, 2 k steps)
                    float PQ[1][4];
                    load_GWt(lm, w2.C1F[l], l == 1 ? NT1 : NT2, 0, PQ);
                    const bool own = (l == 1) == (t4 < 2);  // this lane's tile-CT column is the row's own l
                    const int m1 = l == 1 ? lm - 1 : 0, m2 = l == 2 ? lm - 4 : 0;
                    float pqb[4], k0[4], k1[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float o = __shfl_xor_sync(FULL, PQ[0][e], 2);   // Q on t4 0 / 1, P on t4 2 / 3
                        const float xo = __shfl_xor_sync(FULL, xb[CT][e], 2);
                        pqb[e] = (own ? xb[CT][e] : xo) * o;                 // Pb = x Q, Qb = x P
                        if constexpr (!K3P) {  // lmax 1: C1FT[1] K 8 (rows 8-15 zero), one k step
                            k0[e] = 0.0f;
                            k1[e] = 0.0f;
                        } else if constexpr (DK34) {
                            k0[e] = l == 1 ? (t4 < 2 ? pbk[m1][e] : qbk[m1][e]) : (t4 < 2 ? rbk[m2][e] : abk[m2][e]);
                            k1[e] = 0.0f;
                        } else {
                            k0[e] = l == 1 ? pbk[m1][e] : rbk[m2][e];
                            k1[e] = l == 1 ? qbk[m1][e] : abk[m2][e];
                        }
                    }
                    constexpr int KS3 = (DK34 || !K3P) ? 1 : 2;  // C1FT[l]: [S][KS3 ks][NTS][32]
                    const size_t pb0 = (size_t)(zt * KS3 * NTS) * 32 + lane;
                    frag<PD>(pqb, k0, ah, al);
#pragma unroll
                    for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w2.C1FT[l], pb0 + j * 32));
                    if constexpr (KS3 == 2) {
                        float zz[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        frag<PD>(k1, zz, ah, al);
#pragma unroll
                        for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w2.C1FT[l], pb0 + (NTS + j) * 32));
                    }
                } else {
                    float P[2][4], pqb[2][4];
                    if constexpr (K3P) load_GWt(lm, w2.C1F[l], l == 1 ? 4 : (l == 2 ? NT2 : 2), 0, P);
                    else load_GW(lm, w2.C1F[l], P);
                    const int fj = CT + (l - 1);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        pqb[0][e] = xb[fj][e] * P[1][e];
                        pqb[1][e] = xb[fj][e] * P[0][e];
                    }
                    if constexpr (G1) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) pqb[0][e] += adj[((lm - 1) * 4 + e) * 32];  // rows 1-15 = slots 0-14
                    }
                    if constexpr (G2) {
                        if (l == 3) {
#pragma unroll
                            for (int e = 0; e < 4; ++e) pqb[1][e] += adj[((15 + lm - 9) * 4 + e) * 32];  // Q3's bar
                        }
                    }
                    frag<PD>(pqb[0], pqb[1], ah, al);
                    if (K3P && l <= 2) {  // C1FT[l]: [S][2 ks][NTS][32]; k step 1: (p112b, q112b) on l 1, (r112b, 0) on l 2
                        // (l 3: the plain C1FT[3], one k step, below)
                        // (K3A: (r112b, a222b))
                        const size_t pb0 = (size_t)(zt * 2 * NTS) * 32 + lane;
#pragma unroll
                        for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w2.C1FT[l], pb0 + j * 32));
                        const int m1 = l == 1 ? lm - 1 : 0, m2 = l == 2 ? lm - 4 : 0;
                        float k0[4], k1[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            k0[e] = l == 1 ? pbk[m1][e] : rbk[m2][e];
                            k1[e] = l == 1 ? qbk[m1][e] : (K3A ? abk[m2][e] : 0.0f);
                        }
                        frag<PD>(k0, k1, ah, al);
#pragma unroll
                        for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w2.C1FT[l], pb0 + (NTS + j) * 32));
                    } else {
#pragma unroll
                        for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w2.C1FT[l], pbT + j * 32));
                    }
                    if (!ONE && l == 1) {
                        const int m = lm - 1;
                        float vb0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vb1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        if constexpr (CV == 8) {
                            if (ia0 >= 0) {
                                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                                const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                                vb0[0] = a0.x; vb0[1] = a0.y; vb1[0] = a1.x; vb1[1] = a1.y;
                            }
                            if (ia1 >= 0) {
                                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                                const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                                vb0[2] = a0.x; vb0[3] = a0.y; vb1[2] = a1.x; vb1[3] = a1.y;
                            }
                        } else {
                            const float* src = t4 < 2 ? b.dVsb : b.dVrb;
                            const int k2 = 2 * (t4 & 1);
                            if (ia0 >= 0) {
                                const float2 a = __ldg(reinterpret_cast<const float2*>(src + ((size_t)ia0 * 3 + m) * 4 + k2));
                                vb0[0] = a.x; vb0[1] = a.y;
                            }
                            if (ia1 >= 0) {
                                const float2 a = __ldg(reinterpret_cast<const float2*>(src + ((size_t)ia1 * 3 + m) * 4 + k2));
                                vb0[2] = a.x; vb0[3] = a.y;
                            }
                        }
                        uint32_t vh[4], vl[4];
                        frag<PD>(vb0, vb1, vh, vl);
#pragma unroll
                        for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], vh, vl, ldw<PD>(w2.C1VT, pbT + j * 32));
                    }
                }
                fin(gb, gbx);
                store_gb(lm, gb);
                continue;
            }
            float A[CT][4], Ab[CT][4], Abx[CT][4];
            load_A(lm, A);
            zero(Ab); zero(Abx);
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < CT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) Ab[j][e] = xb[j][e];
            } else {
                float P[2][4], pqb[2][4];
                load_PQ(l, A, P);
                const int fj = CT + (l - 1);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    pqb[0][e] = xb[fj][e] * P[1][e];
                    pqb[1][e] = xb[fj][e] * P[0][e];
                }
                uint32_t ah[4], al[4];
                frag<PD>(pqb[0], pqb[1], ah, al);
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], Abx[j], ah, al, ldw<PD>(w.Wp[l], j * 32 + lane));
                if (!ONE && l == 1) {
                    const int m = lm - 1;
                    float vb0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vb1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (CV == 8) {
                        if (ia0 >= 0) {
                            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                            vb0[0] = a0.x * F0; vb0[1] = a0.y * F0; vb1[0] = a1.x * F0; vb1[1] = a1.y * F0;
                        }
                        if (ia1 >= 0) {
                            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                            vb0[2] = a0.x * F1; vb0[3] = a0.y * F1; vb1[2] = a1.x * F1; vb1[3] = a1.y * F1;
                        }
                    } else {
                        if (t4 < 2) {
                            if (ia0 >= 0) {
                                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 4 + 2 * t4));
                                vb0[0] = a0.x * F0; vb0[1] = a0.y * F0;
                            }
                            if (ia1 >= 0) {
                                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 4 + 2 * t4));
                                vb0[2] = a0.x * F1; vb0[3] = a0.y * F1;
                            }
                        } else {
                            if (ia0 >= 0) {
                                const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)));
                                vb0[0] = a1.x * F0; vb0[1] = a1.y * F0;
                            }
                            if (ia1 >= 0) {
                                const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)));
                                vb0[2] = a1.x * F1; vb0[3] = a1.y * F1;
                            }
                        }
                    }
                    uint32_t vh[4], vl[4];
                    frag<PD>(vb0, vb1, vh, vl);
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], Abx[j], vh, vl, ldw<PD>(w2.Wv, j * 32 + lane));
                }
                fin(Ab, Abx);
            }
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                Ab[j][0] += c_sn0 * A[j][0]; Ab[j][1] += c_sn0 * A[j][1];
                Ab[j][2] += c_sn1 * A[j][2]; Ab[j][3] += c_sn1 * A[j][3];
            }
            float gb[NTS][4], gbx[NTS][4];
            zero(gb); zero(gbx);
            uint32_t ah[4], al[4];
            frag<PD>(Ab[0], Ab[1], ah, al);
            const size_t pb = (size_t)(zt * NTS) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w.C1T[l], pb + j * 32));
            fin(gb, gbx);
            __syncwarp();
#pragma unroll
            for (int j = 0; j < NTS; ++j) {
                const int sn = 8 * j + 2 * t4;
                uint32_t h, lo;
                split<(PE >= 3 ? 2 : 1)>(gb[j][0], gb[j][1], h, lo);
                *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8, sn)) = h;
                if constexpr (PE >= 3) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8, sn)) = lo;
                split<(PE >= 3 ? 2 : 1)>(gb[j][2], gb[j][3], h, lo);
                *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8 + 8, sn)) = h;
                if constexpr (PE >= 3) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8 + 8, sn)) = lo;
            }
        }
    }
    tbar();
    V16P(2)
    if constexpr (SHELL) {  // row lm 0 of dG (FP32 in sb_row) for kt_v16_shell_b: atom a's C0 NB columns, HC a slot
        if (sub == 0) {
            const int a = lane & 15, jj = lane >> 4, ia = ta[a];
            if (ia >= 0) {
                const float* rw = sb_row(0, jj) + HC * a;
                float4* o = reinterpret_cast<float4*>(b.dDG0 + (size_t)(C0 * NB) * ia + HC * jj);
#pragma unroll
                for (int q = 0; q < HC / 4; ++q) o[q] = *reinterpret_cast<const float4*>(rw + 4 * q);
            }
        }
    }

    // 3. L1 edges backward (r < rc1): forces by atomics on senders, a warp reduction on the receiver; dE/ds_j -> dDs
    //    (atoms sub, sub + TW, ... of the tile)
    if (lane < 8) reinterpret_cast<uint32_t*>(sZero)[lane] = 0u;
    __syncwarp();
    // OPT & 2048 (CH): chunks of <= 16 edges, two a pass (see kt_v16_k1); lanes 0-15 hold chunk 2 p (atom A0), lanes
    // 16-31 chunk 2 p + 1 (atom A1), each MMA row block q of a pass reads its own atom's adjoint rows
    constexpr bool CH = (OPT & 2048) != 0;
    static_assert(!CH || ((OPT & 2) != 0 && (OPT & 4) == 0), "k3 chunked edges: raw-record prefetch, prologue here");
    static_assert(!SB || ((OPT & 2) != 0 && (OPT & 4) == 0), "k3 lane-per-edge backward: raw-record prefetch, prologue here");
    if constexpr (SP) {
        // OPT & 8192 (SP): edges a and b of one receiver and one sender species on a lane (list 1 sorted and padded, so pairs
        // 2k, 2k + 1 of a receiver share dG's rows); geometry and the tail in FP32, the dG contraction in binary16 with both
        // edges in one half2 (HFMA2, each dG value broadcast from its row's half2). Census 3 Dec 2026: 286.5 -> 192.5 SASS a
        // lane-edge on sm_80, 228.5 -> 191 on sm_100a; per-edge force error 5.7e-4 relative (FP32 1.9e-7)
        // 1. this warp's atoms' dG rows to binary16 in place: atom a's 8 columns of row lm, slot j (floats 8 a .. 8 a + 7)
        //    as 4 half2 in floats 8 a .. 8 a + 3, scaled by 2^k so that the atom's max |dG| is in [2^10, 2^11)
        float isc = 1.0f;  // lanes a and a + 16: atom a's 1 / scale
        {
            const int a = lane & 15, j = lane >> 4;
            const bool mine = (a % TW) == sub;
            float mx = 0.0f;
            if (mine) {
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) {
                    const float* rw = sb_row(lm, j) + 8 * a;
                    const float4 x0 = *reinterpret_cast<const float4*>(rw), x1 = *reinterpret_cast<const float4*>(rw + 4);
                    mx = fmaxf(mx, fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                                         fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w)))));
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 16));
            int k = 10 - ((int)((__float_as_uint(mx) >> 23) & 255u) - 127);
            k = k < -120 ? -120 : (k > 120 ? 120 : k);
            const float sc = __uint_as_float((unsigned)(127 + k) << 23);
            isc = __uint_as_float((unsigned)(127 - k) << 23);
            if (mine) {
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) {
                    float* rw = sb_row(lm, j) + 8 * a;
                    const float4 x0 = *reinterpret_cast<const float4*>(rw), x1 = *reinterpret_cast<const float4*>(rw + 4);
                    const __half2 h0 = __floats2half2_rn(x0.x * sc, x0.y * sc), h1 = __floats2half2_rn(x0.z * sc, x0.w * sc),
                                  h2 = __floats2half2_rn(x1.x * sc, x1.y * sc), h3 = __floats2half2_rn(x1.z * sc, x1.w * sc);
                    uint4 u;
                    u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
                    u.z = *reinterpret_cast<const uint32_t*>(&h2); u.w = *reinterpret_cast<const uint32_t*>(&h3);
                    *reinterpret_cast<uint4*>(rw) = u;
                }
            }
            __syncwarp();
        }
        // 2. pairs packed 32 a pass over atoms sub, sub + TW, ... (flat pair f = 32 p + lane); receivers' sums as in SB
        int n_a = 0, ne = 0;
        if (lane < 16) {
            n_a = (my1 - my0) >> 1;
            ne = (lane % TW == sub) ? n_a : 0;
        }
        int incl = ne;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int t = __shfl_up_sync(FULL, incl, d);
            if (lane >= d) incl += t;
        }
        const int pre = incl - ne, total = __shfl_sync(FULL, incl, 15), npass = (total + 31) >> 5;
        auto fpend = [&](int p, V16Pend& PA, V16Pend& PB) {  // stage 1 of flat pair 32 p + lane's two records
            const int f = 32 * p + lane;
            int a = 0;
#pragma unroll
            for (int stp = 8; stp >= 1; stp >>= 1) {
                const int iv = __shfl_sync(FULL, incl, a + stp - 1);
                if (iv <= f) a += stp;
            }
            const bool live = f < total;
            const int e = __shfl_sync(FULL, my0, a & 15) + 2 * (f - __shfl_sync(FULL, pre, a & 15));
            const int ri = __shfl_sync(FULL, myi, a & 15);
            v16_pend_issue(vec4_1, xl, e, live, ri, PA);
            v16_pend_issue(vec4_1, xl, e + 1, live, ri, PB);
            PA.af = live ? a : 16;
        };
        int an = 16, am = 16, ac = 16;
        constexpr bool TWO = L >= LOUPT_K3_TWO_MINL;
        V16Pend PA, PB;
        EV curb, nxtb;
        float4 rnb, rmb;
        fpend(0, PA, PB);
        rn = v16_pend_finish(xl, PA); rnb = v16_pend_finish<true>(xl, PB);
        ac = PA.af;
        decode(rn, cur); decode(rnb, curb);
        load_q(cur); load_q(curb);
        fpend(1, PA, PB);
        rn = v16_pend_finish(xl, PA); rnb = v16_pend_finish<true>(xl, PB);
        an = PA.af;
        if constexpr (TWO) fpend(2, PA, PB);
        const int cq = NB * S;
        constexpr int RS = 8 * Sh::SNP;  // a row's stride in floats (= half2)
        LOUPT_UNROLL(LOUPT_K3_UNR)
        for (int p = 0; p < npass; ++p) {
            if constexpr (!TWO) fpend(p + 2, PA, PB);
            rm = v16_pend_finish(xl, PA); rmb = v16_pend_finish<true>(xl, PB);
            am = PA.af;
            if constexpr (TWO) fpend(p + 3, PA, PB);
            decode(rn, nxt); decode(rnb, nxtb);
            load_q(nxt); load_q(nxtb);
            const int s = cur.s;
            const bool bl = curb.s >= 0;
            const float iscl = __shfl_sync(FULL, isc, ac & 15);
            float fx = 0.0f, fy = 0.0f, fz = 0.0f;
            if (s >= 0) {
                GeoTc ga, gb;
                float Ya[16], Yb[16], pa[kMaxNB], pb[kMaxNB];
                edge_geo_tc<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, ga, Ya, pa);
                edge_geo_tc<L, NB>(curb.x, curb.y, curb.z, irc, w.warp, gb, Yb, pb);
                V16P(3)
                __half2 Y2[NLM], p2[4];
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) Y2[lm] = __floats2half2_rn(Ya[lm], Yb[lm]);
#pragma unroll
                for (int n = 0; n < 4; ++n) p2[n] = __floats2half2_rn(pa[n], pb[n]);
                // blocks: k < KS the sender's species block (weight 1), then channel c's block (weight q_c of the sender)
                constexpr int KS = S > 0 ? 1 : 0, NBK = KS + C0;
                const float* rb[NBK > 0 ? NBK : 1];
                __half2 wq[C0 > 0 ? C0 : 1];
                if constexpr (KS) rb[0] = sb_row(0, (NB * s) >> 3) + 8 * ac + (((NB * s) & 7) >> 1);
#pragma unroll
                for (int c = 0; c < C0; ++c) {
                    const int cc = NB * (S + c);
                    rb[KS + c] = sb_row(0, cc >> 3) + 8 * ac + ((cc & 7) >> 1);
                    wq[c] = __floats2half2_rn(cur.q[c], curb.q[c]);
                }
                const __half2 z2 = __float2half2_rn(0.0f);
                __half2 tv2[NLM], U2[NBK > 0 ? NBK : 1][4];
#pragma unroll
                for (int k = 0; k < NBK; ++k) { U2[k][0] = z2; U2[k][1] = z2; U2[k][2] = z2; U2[k][3] = z2; }
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) {
                    __half2 t = z2;
#pragma unroll
                    for (int k = 0; k < NBK; ++k) {
                        const uint2 us = *reinterpret_cast<const uint2*>(rb[k] + lm * RS);
                        const __half2 g01 = *reinterpret_cast<const __half2*>(&us.x), g23 = *reinterpret_cast<const __half2*>(&us.y);
                        const __half2 g[4] = {__low2half2(g01), __high2half2(g01), __low2half2(g23), __high2half2(g23)};
                        __half2 a = __hmul2(g[0], p2[0]);
#pragma unroll
                        for (int n = 1; n < 4; ++n) a = __hfma2(g[n], p2[n], a);
                        if (k < KS) t = __hadd2(t, a);
                        else t = __hfma2(wq[k - KS], a, t);
#pragma unroll
                        for (int n = 0; n < 4; ++n) U2[k][n] = __hfma2(Y2[lm], g[n], U2[k][n]);
                    }
                    tv2[lm] = t;
                }
                // the FP32 tail of one edge (h 0: edge a, 1: edge b), unscaled by iscl at the end; dd[c]: dE/ds_j[c]
                auto tail = [&](int h, const GeoTc& g, const float (&ph)[kMaxNB], const EV& r, float& ox, float& oy, float& oz,
                                float (&dd)[C0 > 0 ? C0 : 1]) {
                    float tv[16];
#pragma unroll
                    for (int lm = 0; lm < NLM; ++lm) { const float2 f2 = __half22float2(tv2[lm]); tv[lm] = h ? f2.y : f2.x; }
                    float gx, gy, gz;
                    sh_contract<L>(g.u, tv, gx, gy, gz);
                    const float sl = g.u[0] * gx + g.u[1] * gy + g.u[2] * gz;
                    float bs = 0.0f;
#pragma unroll
                    for (int k = 0; k < NBK; ++k) {
                        float u[4];
#pragma unroll
                        for (int n = 0; n < 4; ++n) { const float2 f2 = __half22float2(U2[k][n]); u[n] = h ? f2.y : f2.x; }
                        const float ud = u[0] * g.dphi[0] + u[1] * g.dphi[1] + u[2] * g.dphi[2] + u[3] * g.dphi[3];
                        if (k < KS) {
                            bs += ud;
                        } else {
                            bs += r.q[k - KS] * ud;
                            dd[k - KS] = (u[0] * ph[0] + u[1] * ph[1] + u[2] * ph[2] + u[3] * ph[3]) * iscl;
                        }
                    }
                    const float cu = bs - g.ir * sl;
                    ox = (g.ir * gx + cu * g.u[0]) * iscl;
                    oy = (g.ir * gy + cu * g.u[1]) * iscl;
                    oz = (g.ir * gz + cu * g.u[2]) * iscl;
                };
                float dda[C0 > 0 ? C0 : 1], ddb[C0 > 0 ? C0 : 1], bx, by, bz;
                tail(0, ga, pa, cur, fx, fy, fz, dda);
                tail(1, gb, pb, curb, bx, by, bz, ddb);
                V16P(4)
#pragma unroll
                for (int c = 0; c < C0; ++c) atomicAdd(b.dDs + (size_t)cur.j * C0 + c, dda[c]);
                v16_add3<L>(F, cur.j, fx, fy, fz);
                if (bl) {
#pragma unroll
                    for (int c = 0; c < C0; ++c) atomicAdd(b.dDs + (size_t)curb.j * C0 + c, ddb[c]);
                    v16_add3<L>(F, curb.j, bx, by, bz);
                    fx += bx; fy += by; fz += bz;
                }
            }
            const int pa_ = __shfl_up_sync(FULL, ac, 1);
            const bool head = lane == 0 || pa_ != ac;
            const unsigned later = __ballot_sync(FULL, head) & ~((2u << lane) - 1u);
            const int send = later ? __ffs(later) - 1 : 32;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float x = __shfl_down_sync(FULL, fx, o), y = __shfl_down_sync(FULL, fy, o), z = __shfl_down_sync(FULL, fz, o);
                if (lane + o < send) { fx += x; fy += y; fz += z; }
            }
            const int ia = __shfl_sync(FULL, myi, ac & 15);
            if (ac < 16 && head) v16_add3<L>(F, ia, -fx, -fy, -fz);
            V16P(5)
            cur = nxt; curb = nxtb;
            rn = rm; rnb = rmb;
            ac = an;
            an = am;
        }
    } else if constexpr (SB) {
        // OPT & 4096 (SB): one edge a lane in FP32, the warp's atoms' edges packed 32 a pass (flat index f = 32 p + lane over
        // atoms sub, sub + TW, ... in order); the receivers' sums by a segmented reduction over the lanes
        int n_a = 0, ne = 0;
        if (lane < 16) {
            n_a = my1 - my0;
            ne = (lane % TW == sub) ? n_a : 0;
        }
        int incl = ne;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int t = __shfl_up_sync(FULL, incl, d);
            if (lane >= d) incl += t;
        }
        const int pre = incl - ne, total = __shfl_sync(FULL, incl, 15), npass = (total + 31) >> 5;
        // flat edge f's atom: the number of atoms whose inclusive count is <= f (binary search on lanes 0-15); 16: none
        auto fpend = [&](int p, V16Pend& P) {  // stage 1 of flat edge 32 p + lane's record
            const int f = 32 * p + lane;
            int a = 0;
#pragma unroll
            for (int stp = 8; stp >= 1; stp >>= 1) {
                const int iv = __shfl_sync(FULL, incl, a + stp - 1);
                if (iv <= f) a += stp;
            }
            const bool live = f < total;
            const int e = __shfl_sync(FULL, my0, a & 15) + f - __shfl_sync(FULL, pre, a & 15);
            const int ri = __shfl_sync(FULL, myi, a & 15);
            v16_pend_issue(vec4_1, xl, e, live, ri, P);
            P.af = live ? a : 16;
        };
        int an = 16, am = 16, ac = 16;
        // two-stage record fetch from lmax LOUPT_K3_TWO_MINL on (B200 round f, 3 Dec: lmax 2 / 3 gained with it and the
        // float2 atomics, the lmax 1 no-layer-0 demo lost 4%); below, pass p + 2's record in one stage
        constexpr bool TWO = L >= LOUPT_K3_TWO_MINL;
        V16Pend P2;
        fpend(0, P2);
        rn = v16_pend_finish(xl, P2);
        ac = P2.af;
        decode(rn, cur);
        load_q(cur);
        fpend(1, P2);
        rn = v16_pend_finish(xl, P2);
        an = P2.af;
        if constexpr (TWO) fpend(2, P2);
        const int cq = NB * S;
        LOUPT_UNROLL(LOUPT_K3_UNR)
        for (int p = 0; p < npass; ++p) {
            if constexpr (!TWO) fpend(p + 2, P2);
            rm = v16_pend_finish(xl, P2);  // flat pass p + 2 (TWO: its index loaded a pass ago)
            am = P2.af;
            if constexpr (TWO) fpend(p + 3, P2);
            decode(rn, nxt);
            load_q(nxt);
            const int s = cur.s;
            float fx = 0.0f, fy = 0.0f, fz = 0.0f;
            if (s >= 0) {
                // dE/dY_lm = sum_n phi_n (dG[lm][s n] + q dG[lm][C0 n]); dE/dPhi_c = sum_lm Y_lm dG[lm][c] for the sender's
                // block (c = NB s + n) and the layer-0 block (c = NB S + n), from the FP32 rows of sb_row
                GeoTc geo;
                float Y[16], phi[kMaxNB];
                edge_geo_tc<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, geo, Y, phi);
                V16P(3)  // SB phases: 3 record fetch + geometry, 4 rows + contraction, 5 atomics + receivers' sums
              if constexpr (S == 0) {
                // --l0-cs (S 0): C0 channel blocks, channel c's weighted by the sender's s_j[c]; NB in float4 groups (columns
                // NB c .. NB c + NB - 1 of the row, slot (NB c) / HC)
                // NB >= 8 (FU): each channel's U row is reduced (dE/dr radial sum, dE/ds_j atomic) right after its lm loop,
                // so NB floats of U live instead of C0 NB (nb 8 lmax 2: k3 spilled 104 B on sm_80, 112-160 B on sm_100a,
                // 3 Dec); same sums in the same order. NB 4 keeps the two-loop form (its SASS unchanged).
                constexpr bool FU = NB >= 8;
                float tv[16], U[FU ? 1 : (C0 > 0 ? C0 : 1)][NB];
                float bs = 0.0f;
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) tv[lm] = 0.0f;
                float sw = 1.0f, dsw = 0.0f;  // SHELL: the band s(r) on l >= 1 (OPT & 32768: l >= 2)
                constexpr int LM0 = (OPT & 32768) ? 4 : 1;
                if constexpr (SHELL) v16_ang_sw(fast_rcp(geo.ir), w2.ron_ang, w2.rc_ang, sw, dsw);
#pragma unroll
                for (int c = 0; c < C0; ++c) {
                    const int cc = NB * c;
                    const int cu_ = FU ? 0 : c;
                    const float* rc_ = sb_row(0, cc / HC) + HC * ac + (cc % HC);
#pragma unroll
                    for (int n = 0; n < NB; ++n) U[cu_][n] = 0.0f;
#pragma unroll
                    for (int lm = 0; lm < NLM; ++lm) {
                        const float yl = (SHELL && lm >= LM0) ? sw * Y[lm] : Y[lm];
                        float d = 0.0f;
#pragma unroll
                        for (int g = 0; g < NB / 4; ++g) {
                            const float4 g4 = *reinterpret_cast<const float4*>(rc_ + 4 * g + lm * (8 * Sh::SNP));
                            const float e = g4.x * phi[4 * g] + g4.y * phi[4 * g + 1] + g4.z * phi[4 * g + 2] + g4.w * phi[4 * g + 3];
                            d = g == 0 ? e : d + e;
                            U[cu_][4 * g] += yl * g4.x; U[cu_][4 * g + 1] += yl * g4.y;
                            U[cu_][4 * g + 2] += yl * g4.z; U[cu_][4 * g + 3] += yl * g4.w;
                        }
                        tv[lm] += cur.q[c] * d;
                    }
                    if constexpr (FU) {
                        float ud = U[0][0] * geo.dphi[0], up = U[0][0] * phi[0];
#pragma unroll
                        for (int n = 1; n < NB; ++n) { ud += U[0][n] * geo.dphi[n]; up += U[0][n] * phi[n]; }
                        bs += cur.q[c] * ud;
                        atomicAdd(b.dDs + (size_t)cur.j * C0 + c, up);
                    }
                }
                float bsw = 0.0f;  // SHELL: d s / dr sum_{l >= 1} Y_lm t_lm (radial), t_lm s (angular)
                if constexpr (SHELL) {
#pragma unroll
                    for (int lm = LM0; lm < NLM; ++lm) { bsw += Y[lm] * tv[lm]; tv[lm] *= sw; }
                    bsw *= dsw;
                }
                float gx, gy, gz;
                sh_contract<L>(geo.u, tv, gx, gy, gz);
                const float sl = geo.u[0] * gx + geo.u[1] * gy + geo.u[2] * gz;
                if constexpr (!FU) {
#pragma unroll
                    for (int c = 0; c < C0; ++c) {
                        float ud = U[c][0] * geo.dphi[0], up = U[c][0] * phi[0];
#pragma unroll
                        for (int n = 1; n < NB; ++n) { ud += U[c][n] * geo.dphi[n]; up += U[c][n] * phi[n]; }
                        bs += cur.q[c] * ud;
                        atomicAdd(b.dDs + (size_t)cur.j * C0 + c, up);
                    }
                }
                const float cu = bs + bsw - geo.ir * sl;
                fx = geo.ir * gx + cu * geo.u[0];
                fy = geo.ir * gy + cu * geo.u[1];
                fz = geo.ir * gz + cu * geo.u[2];
                V16P(4)
                v16_add3<L>(F, cur.j, fx, fy, fz);
              } else {
                const int cs = NB * s;
                const float* rs = sb_row(0, cs >> 3) + 8 * ac + (cs & 7);
                const float* rq = sb_row(0, cq >> 3) + 8 * ac + (cq & 7);
                const float qv = C0 > 0 ? cur.q[0] : 0.0f;
                float tv[16], ts[4] = {0.0f, 0.0f, 0.0f, 0.0f}, tq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                // sm_100 (B200): packed FP32 (FFMA2 / FMUL2, two FMAs an instruction; nvcc emits none by itself, census
                // 3 Dec 2026): the radial channels in pairs (0, 1) and (2, 3), 10 instructions an lm instead of 17
                {
                    const float2 p01 = make_float2(phi[0], phi[1]), p23 = make_float2(phi[2], phi[3]);
                    float2 s01 = make_float2(0.0f, 0.0f), s23 = s01, q01 = s01, q23 = s01;
#pragma unroll
                    for (int lm = 0; lm < NLM; ++lm) {
                        const float4 gs = *reinterpret_cast<const float4*>(rs + lm * (8 * Sh::SNP));
                        const float2 gs01 = make_float2(gs.x, gs.y), gs23 = make_float2(gs.z, gs.w);
                        float2 a = __ffma2_rn(gs23, p23, __fmul2_rn(gs01, p01));
                        const float2 yy = make_float2(Y[lm], Y[lm]);
                        s01 = __ffma2_rn(yy, gs01, s01);
                        s23 = __ffma2_rn(yy, gs23, s23);
                        if constexpr (C0 > 0) {
                            const float4 gq = *reinterpret_cast<const float4*>(rq + lm * (8 * Sh::SNP));
                            const float2 gq01 = make_float2(gq.x, gq.y), gq23 = make_float2(gq.z, gq.w);
                            a = __ffma2_rn(make_float2(qv, qv), __ffma2_rn(gq23, p23, __fmul2_rn(gq01, p01)), a);
                            q01 = __ffma2_rn(yy, gq01, q01);
                            q23 = __ffma2_rn(yy, gq23, q23);
                        }
                        tv[lm] = a.x + a.y;
                    }
                    ts[0] = s01.x; ts[1] = s01.y; ts[2] = s23.x; ts[3] = s23.y;
                    tq[0] = q01.x; tq[1] = q01.y; tq[2] = q23.x; tq[3] = q23.y;
                }
#else
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) {
                    const float4 gs = *reinterpret_cast<const float4*>(rs + lm * (8 * Sh::SNP));
                    float t = gs.x * phi[0] + gs.y * phi[1] + gs.z * phi[2] + gs.w * phi[3];
                    ts[0] += Y[lm] * gs.x; ts[1] += Y[lm] * gs.y; ts[2] += Y[lm] * gs.z; ts[3] += Y[lm] * gs.w;
                    if constexpr (C0 > 0) {
                        const float4 gq = *reinterpret_cast<const float4*>(rq + lm * (8 * Sh::SNP));
                        t += qv * (gq.x * phi[0] + gq.y * phi[1] + gq.z * phi[2] + gq.w * phi[3]);
                        tq[0] += Y[lm] * gq.x; tq[1] += Y[lm] * gq.y; tq[2] += Y[lm] * gq.z; tq[3] += Y[lm] * gq.w;
                    }
                    tv[lm] = t;
                }
#endif
                float gx, gy, gz;
                sh_contract<L>(geo.u, tv, gx, gy, gz);
                const float sl = geo.u[0] * gx + geo.u[1] * gy + geo.u[2] * gz;
                float bs = ts[0] * geo.dphi[0] + ts[1] * geo.dphi[1] + ts[2] * geo.dphi[2] + ts[3] * geo.dphi[3];
                if constexpr (C0 > 0) {
                    bs += qv * (tq[0] * geo.dphi[0] + tq[1] * geo.dphi[1] + tq[2] * geo.dphi[2] + tq[3] * geo.dphi[3]);
                    atomicAdd(b.dDs + (size_t)cur.j * C0, tq[0] * phi[0] + tq[1] * phi[1] + tq[2] * phi[2] + tq[3] * phi[3]);
                }
                const float cu = bs - geo.ir * sl;
                fx = geo.ir * gx + cu * geo.u[0];
                fy = geo.ir * gy + cu * geo.u[1];
                fz = geo.ir * gz + cu * geo.u[2];
                V16P(4)
                v16_add3<L>(F, cur.j, fx, fy, fz);
              }
            }
            // the receivers: lanes of one atom are consecutive; segmented sums, then each segment's first lane. The
            // segment's end from one ballot of the heads (was a shuffle of ac at each of the five steps: ncu, B200 round
            // g, 3 Dec: the sums were 11% of k3's instructions, a quarter of them SHFL); the same sums bit for bit
            const int pa = __shfl_up_sync(FULL, ac, 1);
            const bool head = lane == 0 || pa != ac;
            const unsigned later = __ballot_sync(FULL, head) & ~((2u << lane) - 1u);  // heads after this lane
            const int send = later ? __ffs(later) - 1 : 32;  // this lane's segment ends before lane send
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float x = __shfl_down_sync(FULL, fx, o), y = __shfl_down_sync(FULL, fy, o), z = __shfl_down_sync(FULL, fz, o);
                if (lane + o < send) { fx += x; fy += y; fz += z; }
            }
            const int ia = __shfl_sync(FULL, myi, ac & 15);
            if (ac < 16 && head) v16_add3<L>(F, ia, -fx, -fy, -fz);
            V16P(5)
            cur = nxt;
            rn = rm;
            ac = an;
            an = am;
        }
    } else if constexpr (CH) {
        int n_a = 0, nch = 0;
        if (lane < 16) {
            n_a = my1 - my0;
            nch = (lane % TW == sub) ? ((n_a + 15) >> 4) : 0;
        }
        int incl = nch;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int t = __shfl_up_sync(FULL, incl, d);
            if (lane >= d) incl += t;
        }
        const int pre = incl - nch, total = __shfl_sync(FULL, incl, 15), npass = (total + 1) >> 1;
        auto katom = [&](int k) { return __popc(__ballot_sync(FULL, lane < 16 && incl <= k)); };
        auto crec = [&](int p, float4& v) {
            const int k = 2 * p + (lane >> 4);
            const int a0 = katom(2 * p), a1 = katom(2 * p + 1);
            const int a = (lane < 16 ? a0 : a1) & 15;
            const int q = k - __shfl_sync(FULL, pre, a);
            const int ne_ = __shfl_sync(FULL, n_a, a) - 16 * q;
            const int e = __shfl_sync(FULL, my0, a) + 16 * q + (lane & 15);
            v = make_float4(1.0f, 0.0f, 0.0f, __uint_as_float(0xffffffffu));
            rec(a, e, k < total && (lane & 15) < ne_, v);
        };
        crec(0, rn);
        decode(rn, cur);
        load_q(cur);
        crec(1, rn);
        for (int p = 0; p < npass; ++p) {
            crec(p + 2, rm);
            decode(rn, nxt);
            load_q(nxt);
            const int A0 = katom(2 * p), A1 = katom(2 * p + 1);
            const bool two = 2 * p + 1 < total;
            const int s = cur.s;
            float fx = 0.0f, fy = 0.0f, fz = 0.0f;
            GeoTc geo;
            float Y[16], phi[kMaxNB];
#pragma unroll
            for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
            for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
            if (s >= 0) edge_geo_tc<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, geo, Y, phi);
            stage_edge_v16<L, S, C0, PE, NB>(st, lane, Y, phi, s, cur.q);
            __syncwarp();
            V16P(3)
            const int nq = two ? 2 : 1;
            for (int q = 0; q < nq; ++q) {
                const int a = q == 0 ? A0 : A1;
                float T1[2][4], T1x[2][4], T2[NTS][4], T2x[NTS][4];
                zero(T1); zero(T1x); zero(T2); zero(T2x);
                const int eb = 16 * q + r8 + 8 * (mat & 1);
#pragma unroll
                for (int ks = 0; ks < KSN; ++ks) {
                    uint32_t ah[4], al[4];
                    const int sb = 16 * ks + 8 * (mat >> 1);
                    ldsm4(ah, st.fh(eb, sb));
                    if constexpr (PE >= 2) ldsm4(al, st.fl(eb, sb));
                    const int lm = r8 + 8 * (mat >> 1), sn = 16 * ks + 8 * (mat & 1);
                    uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                    const __half* pH = lm < NLM ? (sGh + Sh::gofs(lm, a, sn)) : sZero;
                    ldsm4(bh, pH);
                    if constexpr (PE >= 3) {
                        const __half* pL = lm < NLM ? (sGl + Sh::gofs(lm, a, sn)) : sZero;
                        ldsm4(bl, pL);
                    }
                    mma_p<PE>(T1[0], T1x[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    mma_p<PE>(T1[1], T1x[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                {
                    uint32_t ah[4], al[4];
                    const int lb = 8 * (mat >> 1);
                    ldsm4(ah, st.yh(eb, lb));
                    if constexpr (PE >= 2) ldsm4(al, st.yl(eb, lb));
                    const int lm = r8 + 8 * (mat & 1);
#pragma unroll
                    for (int jp = 0; jp < NTS / 2; ++jp) {
                        const int sn = 16 * jp + 8 * (mat >> 1);
                        uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                        const __half* pH = lm < NLM ? (sGh + Sh::gofs(lm, a, sn)) : sZero;
                        ldsm4t(bh, pH);
                        if constexpr (PE >= 3) {
                            const __half* pL = lm < NLM ? (sGl + Sh::gofs(lm, a, sn)) : sZero;
                            ldsm4t(bl, pL);
                        }
                        mma_p<PE>(T2[2 * jp], T2x[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                        mma_p<PE>(T2[2 * jp + 1], T2x[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                    }
                }
                fin(T1, T1x); fin(T2, T2x);
                if (q == 0) __syncwarp();
                const int q0 = 16 * q + g8, q1 = q0 + 8;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = 8 * j + 2 * t4;
                    *reinterpret_cast<float2*>(sT + Sh::tofs(q0, c)) = make_float2(T1[j][0], T1[j][1]);
                    *reinterpret_cast<float2*>(sT + Sh::tofs(q1, c)) = make_float2(T1[j][2], T1[j][3]);
                }
#pragma unroll
                for (int j = 0; j < NTS; ++j) {
                    const int c = 16 + 8 * j + 2 * t4;
                    *reinterpret_cast<float2*>(sT + Sh::tofs(q0, c)) = make_float2(T2[j][0], T2[j][1]);
                    *reinterpret_cast<float2*>(sT + Sh::tofs(q1, c)) = make_float2(T2[j][2], T2[j][3]);
                }
            }
            __syncwarp();
            V16P(4)
            if (s >= 0) {
                const float* tr = sT + lane * TS;
                const int sw_ = Sh::tsw(lane);
                float gx, gy, gz, bs = 0.0f;
                float tv[(NLM + 3) / 4 * 4];
#pragma unroll
                for (int q = 0; q < (NLM + 3) / 4; ++q) {
                    const float4 v4 = *reinterpret_cast<const float4*>(tr + ((4 * q) ^ sw_));
                    tv[4 * q] = v4.x; tv[4 * q + 1] = v4.y; tv[4 * q + 2] = v4.z; tv[4 * q + 3] = v4.w;
                }
                sh_contract<L>(geo.u, tv, gx, gy, gz);
                const float sl = geo.u[0] * gx + geo.u[1] * gy + geo.u[2] * gz;
                if constexpr (S > 0) {
                    const int c2 = 16 + NB * s;
#pragma unroll
                    for (int q = 0; q < NB / 4; ++q) {
                        const float4 v4 = *reinterpret_cast<const float4*>(tr + ((c2 + 4 * q) ^ sw_));
                        bs += v4.x * geo.dphi[4 * q] + v4.y * geo.dphi[4 * q + 1] + v4.z * geo.dphi[4 * q + 2] + v4.w * geo.dphi[4 * q + 3];
                    }
                }
#pragma unroll
                for (int c = 0; c < C0; ++c) {
                    const int cc2 = 16 + NB * (S + c);
                    float dsum = 0.0f, psum = 0.0f;
#pragma unroll
                    for (int q = 0; q < NB / 4; ++q) {
                        const float4 v4 = *reinterpret_cast<const float4*>(tr + ((cc2 + 4 * q) ^ sw_));
                        dsum += v4.x * geo.dphi[4 * q] + v4.y * geo.dphi[4 * q + 1] + v4.z * geo.dphi[4 * q + 2] + v4.w * geo.dphi[4 * q + 3];
                        psum += v4.x * phi[4 * q] + v4.y * phi[4 * q + 1] + v4.z * phi[4 * q + 2] + v4.w * phi[4 * q + 3];
                    }
                    bs += cur.q[c] * dsum;
                    atomicAdd(b.dDs + (size_t)cur.j * C0 + c, psum);
                }
                const float cu = bs - geo.ir * sl;
                fx = geo.ir * gx + cu * geo.u[0];
                fy = geo.ir * gy + cu * geo.u[1];
                fz = geo.ir * gz + cu * geo.u[2];
                v16_add3<L>(F, cur.j, fx, fy, fz);
            }
            {  // the receivers: each half warp's sum (one sum when both chunks are one atom's)
#pragma unroll
                for (int o = 8; o >= 1; o >>= 1) {
                    fx += __shfl_xor_sync(FULL, fx, o);
                    fy += __shfl_xor_sync(FULL, fy, o);
                    fz += __shfl_xor_sync(FULL, fz, o);
                }
                const bool same = two && A0 == A1;
                if (same) {
                    fx += __shfl_xor_sync(FULL, fx, 16);
                    fy += __shfl_xor_sync(FULL, fy, 16);
                    fz += __shfl_xor_sync(FULL, fz, 16);
                }
                const int ia = __shfl_sync(FULL, myi, (lane < 16 ? A0 : A1) & 15);
                if ((lane & 15) == 0 && (lane == 0 || (two && !same))) {
                    v16_add3<L>(F, ia, -fx, -fy, -fz);
                }
            }
            __syncwarp();
            V16P(5)
            cur = nxt;
            rn = rm;
        }
    } else {
        if constexpr ((OPT & 2) != 0) {
            if constexpr ((OPT & 4) == 0) { prologue_a(); prologue_b(); }
        } else {
            ca = sub; cc = __shfl_sync(FULL, my0, sub); ce = __shfl_sync(FULL, my1, sub);
            seek(ca, cc, ce);
            load(ca, cc, ce, cur);
        }
        while (ca < 16) {
            const int a = ca, ne = min(32, ce - cc);
            int ma = 16, mc = 0, mce = 0;
            if constexpr ((OPT & 2) != 0) {
                ma = na; mc = nc + 32; mce = nce;
                seek(ma, mc, mce);
                load_r(ma, mc, mce, rm);
                decode(rn, nxt);
                load_q(nxt);
            } else {
                na = ca; nc = cc + 32; nce = ce;
                seek(na, nc, nce);
                load(na, nc, nce, nxt);
            }
            {
                const int s = lane < ne ? cur.s : -1;
                GeoTc geo;
                float Y[16], phi[kMaxNB];
#pragma unroll
                for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                if (s >= 0) edge_geo_tc<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, geo, Y, phi);
                stage_edge_v16<L, S, C0, PE, NB>(st, lane, Y, phi, s, cur.q);
                __syncwarp();
                V16P(3)
                const int nq = (ne + 15) >> 4;
                for (int q = 0; q < nq; ++q) {
                    float T1[2][4], T1x[2][4], T2[NTS][4], T2x[NTS][4];
                    zero(T1); zero(T1x); zero(T2); zero(T2x);
                    const int eb = 16 * q + r8 + 8 * (mat & 1);
#pragma unroll
                    for (int ks = 0; ks < KSN; ++ks) {
                        uint32_t ah[4], al[4];
                        const int sb = 16 * ks + 8 * (mat >> 1);
                        ldsm4(ah, st.fh(eb, sb));
                        if constexpr (PE >= 2) ldsm4(al, st.fl(eb, sb));
                        const int lm = r8 + 8 * (mat >> 1), sn = 16 * ks + 8 * (mat & 1);
                        uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                        const __half* pH = lm < NLM ? (sGh + Sh::gofs(lm, a, sn)) : sZero;
                        ldsm4(bh, pH);
                        if constexpr (PE >= 3) {
                            const __half* pL = lm < NLM ? (sGl + Sh::gofs(lm, a, sn)) : sZero;
                            ldsm4(bl, pL);
                        }
                        mma_p<PE>(T1[0], T1x[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                        mma_p<PE>(T1[1], T1x[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                    }
                    {
                        uint32_t ah[4], al[4];
                        const int lb = 8 * (mat >> 1);
                        ldsm4(ah, st.yh(eb, lb));
                        if constexpr (PE >= 2) ldsm4(al, st.yl(eb, lb));
                        const int lm = r8 + 8 * (mat & 1);
#pragma unroll
                        for (int jp = 0; jp < NTS / 2; ++jp) {
                            const int sn = 16 * jp + 8 * (mat >> 1);
                            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                            const __half* pH = lm < NLM ? (sGh + Sh::gofs(lm, a, sn)) : sZero;
                            ldsm4t(bh, pH);
                            if constexpr (PE >= 3) {
                                const __half* pL = lm < NLM ? (sGl + Sh::gofs(lm, a, sn)) : sZero;
                                ldsm4t(bl, pL);
                            }
                            mma_p<PE>(T2[2 * jp], T2x[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                            mma_p<PE>(T2[2 * jp + 1], T2x[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                        }
                    }
                    fin(T1, T1x); fin(T2, T2x);
                    if (q == 0) __syncwarp();
                    const int q0 = 16 * q + g8, q1 = q0 + 8;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int c = 8 * j + 2 * t4;
                        *reinterpret_cast<float2*>(sT + Sh::tofs(q0, c)) = make_float2(T1[j][0], T1[j][1]);
                        *reinterpret_cast<float2*>(sT + Sh::tofs(q1, c)) = make_float2(T1[j][2], T1[j][3]);
                    }
#pragma unroll
                    for (int j = 0; j < NTS; ++j) {
                        const int c = 16 + 8 * j + 2 * t4;
                        *reinterpret_cast<float2*>(sT + Sh::tofs(q0, c)) = make_float2(T2[j][0], T2[j][1]);
                        *reinterpret_cast<float2*>(sT + Sh::tofs(q1, c)) = make_float2(T2[j][2], T2[j][3]);
                    }
                }
                __syncwarp();
                V16P(4)
                float fx = 0.0f, fy = 0.0f, fz = 0.0f;
                if (s >= 0) {
                    const float* tr = sT + lane * TS;
                    const int sw_ = Sh::tsw(lane);
                    float gx, gy, gz, bs = 0.0f;
                    float tv[(NLM + 3) / 4 * 4];
#pragma unroll
                    for (int q = 0; q < (NLM + 3) / 4; ++q) {
                        const float4 v4 = *reinterpret_cast<const float4*>(tr + ((4 * q) ^ sw_));
                        tv[4 * q] = v4.x; tv[4 * q + 1] = v4.y; tv[4 * q + 2] = v4.z; tv[4 * q + 3] = v4.w;
                    }
                    sh_contract<L>(geo.u, tv, gx, gy, gz);
                    const float sl = geo.u[0] * gx + geo.u[1] * gy + geo.u[2] * gz;
                    if constexpr (S > 0) {  // the sender's one-hot block (none with --l0-cs: S 0)
                        const int c2 = 16 + NB * s;
#pragma unroll
                        for (int q = 0; q < NB / 4; ++q) {
                            const float4 v4 = *reinterpret_cast<const float4*>(tr + ((c2 + 4 * q) ^ sw_));
                            bs += v4.x * geo.dphi[4 * q] + v4.y * geo.dphi[4 * q + 1] + v4.z * geo.dphi[4 * q + 2] + v4.w * geo.dphi[4 * q + 3];
                        }
                    }
#pragma unroll
                    for (int c = 0; c < C0; ++c) {
                        const int cc2 = 16 + NB * (S + c);
                        float dsum = 0.0f, psum = 0.0f;
#pragma unroll
                        for (int q = 0; q < NB / 4; ++q) {
                            const float4 v4 = *reinterpret_cast<const float4*>(tr + ((cc2 + 4 * q) ^ sw_));
                            dsum += v4.x * geo.dphi[4 * q] + v4.y * geo.dphi[4 * q + 1] + v4.z * geo.dphi[4 * q + 2] + v4.w * geo.dphi[4 * q + 3];
                            psum += v4.x * phi[4 * q] + v4.y * phi[4 * q + 1] + v4.z * phi[4 * q + 2] + v4.w * phi[4 * q + 3];
                        }
                        bs += cur.q[c] * dsum;
#ifdef V16_ABL_NOATOM  // timing ablation only: the sender atomics kept out (wrong forces)
                        if (__float_as_uint(psum) == 0x7fc00123u)
#endif
                        atomicAdd(b.dDs + (size_t)cur.j * C0 + c, psum);
                    }
                    const float cu = bs - geo.ir * sl;
                    fx = geo.ir * gx + cu * geo.u[0];
                    fy = geo.ir * gy + cu * geo.u[1];
                    fz = geo.ir * gz + cu * geo.u[2];
                    float* fj = F + 3 * cur.j;
#ifdef V16_ABL_NOATOM
                    if (__float_as_uint(fx + fy + fz) == 0x7fc00123u)
#endif
                    { atomicAdd(fj, fx); atomicAdd(fj + 1, fy); atomicAdd(fj + 2, fz); }
                }
                {
                    const bool h16 = (lane & 16) != 0, h8 = (lane & 8) != 0;
                    const float p0 = __shfl_xor_sync(FULL, h16 ? fx : fz, 16);
                    const float p1 = __shfl_xor_sync(FULL, h16 ? fy : 0.0f, 16);
                    const float v0 = (h16 ? fz : fx) + p0, v1 = (h16 ? 0.0f : fy) + p1;
                    float v = (h8 ? v1 : v0) + __shfl_xor_sync(FULL, h8 ? v0 : v1, 8);
                    v += __shfl_xor_sync(FULL, v, 4);
                    v += __shfl_xor_sync(FULL, v, 2);
                    v += __shfl_xor_sync(FULL, v, 1);
                    const int ia = __shfl_sync(FULL, myi, a);
                    if ((lane & 7) == 0 && lane < 24) atomicAdd(F + 3 * ia + (lane >> 3), -v);
                }
                __syncwarp();
                V16P(5)
            }
            ca = na; cc = nc; ce = nce; cur = nxt;
            if constexpr ((OPT & 2) != 0) { na = ma; nc = mc; nce = mce; rn = rm; }
        }
    }
    V16P_FLUSH(10)
}

}  // namespace tc
}  // namespace loupt

#include "loupt_tc_v16_l2.cuh"
#include "loupt_tc_v16_l2h.cuh"
#include "loupt_tc_v16_l2t.cuh"
