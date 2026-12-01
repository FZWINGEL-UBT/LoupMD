#pragma once
// Loup-T: fused 3-kernel zero-atomic two-layer pass for B2-P (Single-Pass Bilinear Multipole 2-Hop).
// Fixed L1 shapes: C=32, K2=16, K3=0, H=64, NB in {4, 8}, L in {1, 2}, S in {1..4}.
// Layer 2 shapes: Cm in {8, 16}, Cv in {4, 8} (Cv <= Cm), NB2 in {2, 4}; supports Dual-Cutoff (w2.l1.rc = rc1 <= w2.rc2 = rc).
//
// Three kernels per force pass (ZERO k2b, ZERO Head-2 MLP, ZERO atomicAdd in Layer 2!):
//   kt_b2p_k1: L1 edges (r < rc1) -> G + L1 dense fwd -> E1, dSilud, dSend[Cm + 3*Cv]
//   kt_b2p_k2: SINGLE-PASS zero-atomic pair energy + direct force + xmb + vsb!
//   kt_b2p_k3: Hb = sc*sw*u1 + xmb Wx + L1 dense rev (incl. vsb Wvs) -> dG + L1 edges bwd (r < rc1)

#include "loupt_tc_b2s.cuh"

namespace loupt {
namespace tc {

struct TcW2p {
    TcW l1;               // l1.rc = rc1
    float rc2;            // Layer 2 cutoff (rc >= rc1)
    const void* WxT;      // [64][Cm] (Cm in {8, 16})
    const void* Wx;       // [16][64] (padded to 16 rows when Cm=8)
    const void* WvsT;     // [32][8]  (padded to 8 cols when Cv=4)
    const void* Wvs;      // [16][32] (padded to 16 rows)
    const float* bx;      // [S * Cm]
    const float* Wss;     // [NB2 * Cm]
    const float* Wsd;     // [NB2 * Cv]
    const float* Wdd1;    // [NB2 * Cv]
    const float* Wdd2;    // [NB2 * Cv]
};

struct TcB2pBufs {
    __half* dGh;     // [ntile * G_H]
    __half* dGl;     // [ntile * G_H]
    float* dFeat;    // [ntile * DT * 4 * 32]
    float* dF0;      // [ntile * 4 * 32]
    float* dSilud;   // [ntile * 8 * 4 * 32]
    float* dSend;    // [N * (Cm + 3*Cv)]: [0..Cm-1] xm, [Cm + m*Cv + k] vs[m][k]
    float* dMb;      // [N * (Cm + 3*Cv)]: [0..Cm-1] xmb, [Cm + m*Cv + k] vsb[m][k]
};

// ========================================================================= Kernel 1: L1 forward + dSend[Cm + 3*Cv]
template <int L, int S, int NW, int PE, int PD, int CM, int CV, int NB = 8>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2p_k1(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2p w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, float* __restrict__ Eml, TcB2pBufs b) {
    using Sh = TcShape<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, DK = DT / 2, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr int SSTR = CM + 3 * CV;
    constexpr int NXM = CM / 8;  // 1 (CM=8) or 2 (CM=16)
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * Sh::PER_WARP_H;
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, S, NB> st{sGl + Sh::G_H};
    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;

    int my0 = 0, my1 = 0;
    if (lane < 16) {
        const int i = ta[lane];
        if (i >= 0) { my0 = __ldg(row + i); my1 = __ldg(row + i + 1); }
    }
    auto seek = [&](int& ca, int& cc, int& ce) {
        while (cc >= ce && ++ca < 16) { cc = __shfl_sync(FULL, my0, ca); ce = __shfl_sync(FULL, my1, ca); }
    };
    auto first = [&](int& ca, int& cc, int& ce) {
        ca = 0; cc = __shfl_sync(FULL, my0, 0); ce = __shfl_sync(FULL, my1, 0);
        seek(ca, cc, ce);
    };
    const float irc = 1.0f / w.rc, rc1_sq = w.rc * w.rc;
    auto load = [&](int ca, int cc, int ce, EIn& r) {
        r.x = 1.0f; r.y = 0.0f; r.z = 0.0f; r.s = -1; r.j = 0;
        if (ca < 16 && lane < ce - cc) {
            const float4 v = __ldg(vec4 + cc + lane);
            const unsigned meta = __float_as_uint(v.w);
            r.x = v.x; r.y = v.y; r.z = v.z;
            r.s = (v.x * v.x + v.y * v.y + v.z * v.z < rc1_sq) ? (int)(meta & 7u) : -1;
        }
    };

    // 1. L1 edges -> G
    {
        int ca, cc, ce;
        first(ca, cc, ce);
        EIn cur;
        load(ca, cc, ce, cur);
        for (int a = 0; a < 16; ++a) {
            float G[NTS][4], Gx[NTS][4];
            zero(G); zero(Gx);
            while (ca == a) {
                const int ne = min(32, ce - cc);
                int na = ca, nc = cc + 32, nce = ce;
                seek(na, nc, nce);
                EIn nxt;
                load(na, nc, nce, nxt);
                const bool act = (lane < ne && cur.s >= 0);
                if (__any_sync(FULL, act)) {
                    float Y[16], phi[kMaxNB];
#pragma unroll
                    for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                    for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                    if (act) edge_basis<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, Y, phi);
                    stage_edge<L, S, PE, NB>(st, lane, Y, phi, act ? cur.s : -1);
                    __syncwarp();
                    const int nks = (ne + 15) >> 4;
                    for (int ks = 0; ks < nks; ++ks) {
                        uint32_t ah[4], al[4];
                        const int ea = 16 * ks + r8 + 8 * (mat >> 1), la = 8 * (mat & 1);
                        ldsm4t(ah, st.yh(ea, la));
                        if (PE >= 2) ldsm4t(al, st.yl(ea, la));
                        const int eb = 16 * ks + r8 + 8 * (mat & 1);
#pragma unroll
                        for (int jp = 0; jp < NTS / 2; ++jp) {
                            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                            const int sb = 16 * jp + 8 * (mat >> 1);
                            ldsm4t(bh, st.fh(eb, sb));
                            if (PE >= 3) ldsm4t(bl, st.fl(eb, sb));
                            mma_p<PE>(G[2 * jp], Gx[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                            mma_p<PE>(G[2 * jp + 1], Gx[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                        }
                    }
                    __syncwarp();
                }
                ca = na; cc = nc; ce = nce; cur = nxt;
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
        }
    }
    __syncwarp();
    {
        constexpr int N4 = Sh::G_H / 8;
        uint4* dstH = reinterpret_cast<uint4*>(b.dGh + (size_t)tile * Sh::G_H);
        const uint4* srcH = reinterpret_cast<const uint4*>(sGh);
        for (int k = lane; k < N4; k += 32) dstH[k] = srcH[k];
        if constexpr (PD >= 2) {
            uint4* dstL = reinterpret_cast<uint4*>(b.dGl + (size_t)tile * Sh::G_H);
            const uint4* srcL = reinterpret_cast<const uint4*>(sGl);
            for (int k = lane; k < N4; k += 32) dstL[k] = srcL[k];
        }
    }

    // 2. Dense forward + vs projection from l=1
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
    auto load_PQ = [&](int l, const float (&A)[CT][4], float (&P)[4][4]) {
        float Px[4][4];
        zero(P); zero(Px);
#pragma unroll
        for (int ks = 0; ks < kC / 16; ++ks) {
            uint32_t ah[4], al[4];
            frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
            const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(P[j], Px[j], ah, al, ldw<PD>(w.WpT[l], pb + j * 32));
        }
        fin(P, Px);
    };

    float F0 = 1.0f, F1a = 0.0f, F1 = 1.0f, F1b = 0.0f;
    uint32_t xnh[DK][4], xnl[DK][4];
    float* sVraw = reinterpret_cast<float*>(st.b);
    {
        float feat[DT][4];
        zero(feat);
        float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
        for (int lm = 0; lm < NLM; ++lm) {
            const int l = l_of<float>(lm);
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
                float P[4][4];
                load_PQ(l, A, P);
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) feat[4 + 2 * (l - 1) + j][e] += P[j][e] * P[j + 2][e];
                if (l == 1) {
                    const int m = lm - 1;
                    float V[1][4], Vx[1][4];
                    zero(V); zero(Vx);
#pragma unroll
                    for (int ks = 0; ks < kC / 16; ++ks) {
                        uint32_t ah[4], al[4];
                        frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
                        const size_t pb = (size_t)ks * 32 + lane;
                        mma_w<PD>(V[0], Vx[0], ah, al, ldw<PD>(w2.WvsT, pb));
                    }
                    fin(V, Vx);
#pragma unroll
                    for (int e = 0; e < 4; ++e) sVraw[(m * 4 + e) * 32 + lane] = V[0][e];
                }
            }
        }
        q0 += __shfl_xor_sync(FULL, q0, 1); q0 += __shfl_xor_sync(FULL, q0, 2);
        q1 += __shfl_xor_sync(FULL, q1, 1); q1 += __shfl_xor_sync(FULL, q1, 2);
        const float DA = (float)(NLM * kC);
        if (w.softnorm) {
            float f2;
            sn_F<float>(q0 / DA, w.c0, w.K, F0, F1a, f2);
            sn_F<float>(q1 / DA, w.c0, w.K, F1, F1b, f2);
        }
        float* f0Dst = b.dF0 + (size_t)tile * 4 * 32 + lane;
        f0Dst[0] = F0; f0Dst[32] = F1a; f0Dst[64] = F1; f0Dst[96] = F1b;
        const float ff0 = F0 * F0, ff1 = F1 * F1;
        float* fDst = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < DT; ++j) {
            const float s0 = j < 4 ? F0 : ff0, s1 = j < 4 ? F1 : ff1;
            feat[j][0] *= s0; feat[j][1] *= s0; feat[j][2] *= s1; feat[j][3] *= s1;
            fDst[(j * 4 + 0) * 32] = feat[j][0]; fDst[(j * 4 + 1) * 32] = feat[j][1];
            fDst[(j * 4 + 2) * 32] = feat[j][2]; fDst[(j * 4 + 3) * 32] = feat[j][3];
        }
        const int k = 2 * t4;
        if (k < CV) {
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float v0 = sVraw[(m * 4 + 0) * 32 + lane] * F0, v1 = sVraw[(m * 4 + 1) * 32 + lane] * F0;
                const float v2 = sVraw[(m * 4 + 2) * 32 + lane] * F1, v3 = sVraw[(m * 4 + 3) * 32 + lane] * F1;
                if (ia0 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia0 * SSTR + CM + m * CV + k) = make_float2(v0, v1);
                if (ia1 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia1 * SSTR + CM + m * CV + k) = make_float2(v2, v3);
            }
        }
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) frag<PD>(feat[2 * ks], feat[2 * ks + 1], xnh[ks], xnl[ks]);
    }

    // 3. MLP1 forward -> E1, dSilud, xm[CM]
    {
        const float* alp = w.alpha + zt * kH;
        const float* uu = w.u + zt * kH;
        float* sd = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
        float e0 = 0.0f, e1 = 0.0f;
        float xm[NXM][4], xmx[NXM][4];
        zero(xm); zero(xmx);
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
            float z[4][4], zx[4][4];
            zero(z); zero(zx);
#pragma unroll
            for (int ks = 0; ks < DK; ++ks) {
                const size_t pb = ((size_t)ks * 8 + 4 * jh) * 32 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_w<PD>(z[j], zx[j], xnh[ks], xnl[ks], ldw<PD>(w.W1T, pb + j * 32));
            }
            fin(z, zx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = 4 * jh + j;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int h = 8 * jj + 2 * t4 + c;
                    const float al_ = __ldg(alp + h), u_ = __ldg(uu + h);
                    float sa, da, sz, dz;
                    silu_fast(z[j][c] + al_, sa, da);
                    silu_fast(z[j][2 + c] + al_, sz, dz);
                    e0 += u_ * sa; e1 += u_ * sz;
                    sd[(jj * 4 + c) * 32] = da; sd[(jj * 4 + 2 + c) * 32] = dz;
                    z[j][c] = sa; z[j][2 + c] = sz;
                }
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t hh[4], hl[4];
                frag<PD>(z[2 * k], z[2 * k + 1], hh, hl);
                const size_t pbx = (size_t)(2 * jh + k) * NXM * 32 + lane;
#pragma unroll
                for (int j = 0; j < NXM; ++j) mma_w<PD>(xm[j], xmx[j], hh, hl, ldw<PD>(w2.WxT, pbx + j * 32));
            }
        }
        e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
        e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
        if (t4 == 0) {
            if (ia0 >= 0) Eml[ia0] = w.scale * e0;
            if (ia1 >= 0) Eml[ia1] = w.scale * e1;
        }
        fin(xm, xmx);
        const float* bx = w2.bx + zt * CM;
#pragma unroll
        for (int j = 0; j < NXM; ++j) {
            const int c = 8 * j + 2 * t4;
            const float b0 = __ldg(bx + c), b1 = __ldg(bx + c + 1);
            if (ia0 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia0 * SSTR + c) = make_float2(xm[j][0] + b0, xm[j][1] + b1);
            if (ia1 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia1 * SSTR + c) = make_float2(xm[j][2] + b0, xm[j][3] + b1);
        }
    }
}

// ========================================================================= Kernel 2: SINGLE-PASS ZERO-ATOMIC B2-P!
// 1 warp per 4 atoms (8 lanes per atom -> each lane owns 1 Cv channel and CM/8 scalar channels).
template <int CM, int CV, int NB2, int ASM = 1>
__global__ void __launch_bounds__(128) kt_b2p_k2(
    int N, TcW2p w2, const int* __restrict__ row, const float4* __restrict__ vec4,
    const float* __restrict__ sw, float* __restrict__ Eml, float* __restrict__ g, float* __restrict__ F, TcB2pBufs b) {
    constexpr int SSTR = CM + 3 * CV;
    constexpr unsigned FULL = 0xffffffffu;
    __shared__ float sWss[NB2 * CM];
    __shared__ float sWsd[NB2 * CV], sWdd1[NB2 * CV], sWdd2[NB2 * CV];
    const int tid = threadIdx.x;
    if (tid < NB2 * CM) sWss[tid] = w2.Wss[tid];
    if (tid < NB2 * CV) {
        sWsd[tid] = w2.Wsd[tid]; sWdd1[tid] = w2.Wdd1[tid]; sWdd2[tid] = w2.Wdd2[tid];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int i = (blockIdx.x * 128 + tid) / 8;  // 8 lanes per atom
    const int k8 = lane & 7;
    if (i >= N) return;

    const float irc2 = 1.0f / w2.rc2, warp = w2.l1.warp, sc = w2.l1.scale;
    const float swi = __ldg(sw + i);
    const float* si = b.dSend + (size_t)i * SSTR;
    const float qi0 = __ldg(si + k8);
    const float qi1 = (CM == 16) ? __ldg(si + 8 + k8) : 0.0f;
    float pi0 = 0.0f, pi1 = 0.0f, pi2 = 0.0f;
    if (k8 < CV) {
        pi0 = __ldg(si + CM + 0 * CV + k8);
        pi1 = __ldg(si + CM + 1 * CV + k8);
        pi2 = __ldg(si + CM + 2 * CV + k8);
    }

    float e_acc = 0.0f, fx_acc = 0.0f, fy_acc = 0.0f, fz_acc = 0.0f;
    float qb0 = 0.0f, qb1 = 0.0f, pb0 = 0.0f, pb1 = 0.0f, pb2 = 0.0f;
    const int e0 = __ldg(row + i), e1 = __ldg(row + i + 1);
    for (int e = e0; e < e1; ++e) {
        const float4 v = __ldg(vec4 + e);
        const int j = (int)(__float_as_uint(v.w) >> 3);
        const float r = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
        const float ir = 1.0f / r;
        const float ux = v.x * ir, uy = v.y * ir, uz = v.z * ir;
        float t = fminf(fmaxf(r * irc2, 0.0f), 1.0f);
        const float t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
        const float env = (t < 1.0f) ? (1.0f - 21.0f * t5 + 35.0f * t6 - 15.0f * t7) : 0.0f;
        const float denv = (t < 1.0f) ? (-105.0f * t4 + 210.0f * t5 - 105.0f * t6) : 0.0f;
        const float den = 1.0f + warp * t, iden = 1.0f / den;
        const float x = 2.0f * (1.0f + warp) * t * iden - 1.0f, dx = 2.0f * (1.0f + warp) * iden * iden;
        float phi[NB2], dphi[NB2];
        float tm2 = 1.0f, tm1 = x, dm2 = 0.0f, dm1 = 1.0f;
#pragma unroll
        for (int n = 0; n < NB2; ++n) {
            float tn, dn;
            if (n == 0) { tn = 1.0f; dn = 0.0f; }
            else if (n == 1) { tn = x; dn = 1.0f; }
            else { tn = 2.0f * x * tm1 - tm2; dn = 2.0f * tm1 + 2.0f * x * dm1 - dm2; tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn; }
            phi[n] = tn * env;
            dphi[n] = (dn * dx * env + tn * denv) * irc2;
        }
        const float* sj = b.dSend + (size_t)j * SSTR;
        const float swj = __ldg(sw + j);
        const float we = 0.5f * sc * (swi + swj);
        const float qj0 = __ldg(sj + k8);
        float fss0 = 0.0f, dfss0 = 0.0f, fss1 = 0.0f, dfss1 = 0.0f;
#pragma unroll
        for (int n = 0; n < NB2; ++n) {
            const float w0 = sWss[n * CM + k8];
            fss0 += w0 * phi[n]; dfss0 += w0 * dphi[n];
            if constexpr (CM == 16) {
                const float w1 = sWss[n * CM + 8 + k8];
                fss1 += w1 * phi[n]; dfss1 += w1 * dphi[n];
            }
        }
        e_acc += fss0 * qi0 * qj0;
        float s_rad = dfss0 * qi0 * qj0;
        qb0 += we * fss0 * qj0;
        if constexpr (CM == 16) {
            const float qj1 = __ldg(sj + 8 + k8);
            e_acc += fss1 * qi1 * qj1;
            s_rad += dfss1 * qi1 * qj1;
            qb1 += we * fss1 * qj1;
        }
        float gux = 0.0f, guy = 0.0f, guz = 0.0f;
        if (k8 < CV) {
            float fsd = 0.0f, dfsd = 0.0f, fdd1 = 0.0f, dfdd1 = 0.0f, fdd2 = 0.0f, dfdd2 = 0.0f;
#pragma unroll
            for (int n = 0; n < NB2; ++n) {
                const int nk = n * CV + k8;
                const float ph = phi[n], dph = dphi[n];
                fsd += sWsd[nk] * ph; dfsd += sWsd[nk] * dph;
                fdd1 += sWdd1[nk] * ph; dfdd1 += sWdd1[nk] * dph;
                fdd2 += sWdd2[nk] * ph; dfdd2 += sWdd2[nk] * dph;
            }
            const float pj0 = __ldg(sj + CM + 0 * CV + k8);
            const float pj1 = __ldg(sj + CM + 1 * CV + k8);
            const float pj2 = __ldg(sj + CM + 2 * CV + k8);
            const float a = pi0 * ux + pi1 * uy + pi2 * uz;
            const float b_ = pj0 * ux + pj1 * uy + pj2 * uz;
            const float d = pi0 * pj0 + pi1 * pj1 + pi2 * pj2;
            e_acc += fsd * (qi0 * b_ - qj0 * a) + fdd1 * d + fdd2 * a * b_;
            s_rad += dfsd * (qi0 * b_ - qj0 * a) + dfdd1 * d + dfdd2 * a * b_;
            gux = fsd * (qi0 * pj0 - qj0 * pi0) + fdd2 * (b_ * pi0 + a * pj0);
            guy = fsd * (qi0 * pj1 - qj0 * pi1) + fdd2 * (b_ * pi1 + a * pj1);
            guz = fsd * (qi0 * pj2 - qj0 * pi2) + fdd2 * (b_ * pi2 + a * pj2);
            qb0 += we * fsd * b_;
            const float c_u = -fsd * qj0 + fdd2 * b_;
            pb0 += we * (c_u * ux + fdd1 * pj0);
            pb1 += we * (c_u * uy + fdd1 * pj1);
            pb2 += we * (c_u * uz + fdd1 * pj2);
        }
        if constexpr (ASM == 0) {
            s_rad += __shfl_xor_sync(FULL, s_rad, 4); s_rad += __shfl_xor_sync(FULL, s_rad, 2); s_rad += __shfl_xor_sync(FULL, s_rad, 1);
            gux += __shfl_xor_sync(FULL, gux, 4); gux += __shfl_xor_sync(FULL, gux, 2); gux += __shfl_xor_sync(FULL, gux, 1);
            guy += __shfl_xor_sync(FULL, guy, 4); guy += __shfl_xor_sync(FULL, guy, 2); guy += __shfl_xor_sync(FULL, guy, 1);
            guz += __shfl_xor_sync(FULL, guz, 4); guz += __shfl_xor_sync(FULL, guz, 2); guz += __shfl_xor_sync(FULL, guz, 1);
            if (k8 == 0) {
                const float gu_u = gux * ux + guy * uy + guz * uz;
                const float wt = 0.5f * sc * swi;
                g[3 * e + 0] += wt * (s_rad * ux + ir * (gux - gu_u * ux));
                g[3 * e + 1] += wt * (s_rad * uy + ir * (guy - gu_u * uy));
                g[3 * e + 2] += wt * (s_rad * uz + ir * (guz - gu_u * uz));
            }
        } else {
            const float gu_u = gux * ux + guy * uy + guz * uz;
            fx_acc -= we * (s_rad * ux + ir * (gux - gu_u * ux));
            fy_acc -= we * (s_rad * uy + ir * (guy - gu_u * uy));
            fz_acc -= we * (s_rad * uz + ir * (guz - gu_u * uz));
        }
    }
    // Write xmb, vsb (no atomics!)
    float* mb = b.dMb + (size_t)i * SSTR;
    mb[k8] = qb0;
    if constexpr (CM == 16) mb[8 + k8] = qb1;
    if (k8 < CV) {
        mb[CM + 0 * CV + k8] = pb0;
        mb[CM + 1 * CV + k8] = pb1;
        mb[CM + 2 * CV + k8] = pb2;
    }
    // Reduce E2_i and F2_i across 8 lanes -> ZERO atomicAdd!
    e_acc += __shfl_xor_sync(FULL, e_acc, 4); e_acc += __shfl_xor_sync(FULL, e_acc, 2); e_acc += __shfl_xor_sync(FULL, e_acc, 1);
    if constexpr (ASM == 1) {
        fx_acc += __shfl_xor_sync(FULL, fx_acc, 4); fx_acc += __shfl_xor_sync(FULL, fx_acc, 2); fx_acc += __shfl_xor_sync(FULL, fx_acc, 1);
        fy_acc += __shfl_xor_sync(FULL, fy_acc, 4); fy_acc += __shfl_xor_sync(FULL, fy_acc, 2); fy_acc += __shfl_xor_sync(FULL, fy_acc, 1);
        fz_acc += __shfl_xor_sync(FULL, fz_acc, 4); fz_acc += __shfl_xor_sync(FULL, fz_acc, 2); fz_acc += __shfl_xor_sync(FULL, fz_acc, 1);
    }
    if (k8 == 0) {
        Eml[i] += 0.5f * sc * e_acc;
        if constexpr (ASM == 1) {
            F[3 * i + 0] += fx_acc;
            F[3 * i + 1] += fy_acc;
            F[3 * i + 2] += fz_acc;
        }
    }
}

// ========================================================================= Kernel 3: L1 dense reverse + L1 edges bwd (r < rc1)
template <int L, int S, int NW, int PE, int PD, int CM, int CV, int ASM = 1, int NB = 8>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2p_k3(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2p w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, const float* __restrict__ sw,
    float* __restrict__ g, float* __restrict__ F, TcB2pBufs b) {
    using Sh = TcShape<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS, TS = Sh::TS;
    constexpr int SSTR = CM + 3 * CV;
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * Sh::PER_WARP_H;
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, S, NB> st{sGl + Sh::G_H};
    float* sT = reinterpret_cast<float*>(st.b);
    __half* sZero = st.b + Sh::STG_H;
    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const float irc = 1.0f / w.rc, rc1_sq = w.rc * w.rc;
    const float sw0 = ia0 >= 0 ? __ldg(sw + ia0) : 0.0f;
    const float sw1 = ia1 >= 0 ? __ldg(sw + ia1) : 0.0f;

    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        myi = ta[lane];
        if (myi >= 0) { my0 = __ldg(row + myi); my1 = __ldg(row + myi + 1); }
    }

    {
        constexpr int N4 = Sh::G_H / 8;
        const uint4* srcH = reinterpret_cast<const uint4*>(b.dGh + (size_t)tile * Sh::G_H);
        uint4* dstH = reinterpret_cast<uint4*>(sGh);
        for (int k = lane; k < N4; k += 32) dstH[k] = srcH[k];
        if constexpr (PD >= 2) {
            const uint4* srcL = reinterpret_cast<const uint4*>(b.dGl + (size_t)tile * Sh::G_H);
            uint4* dstL = reinterpret_cast<uint4*>(sGl);
            for (int k = lane; k < N4; k += 32) dstL[k] = srcL[k];
        }
    }
    if (lane < 8) reinterpret_cast<uint32_t*>(sZero)[lane] = 0u;
    __syncwarp();

    // 2. Hb = sc*sw*u1 + xmb @ Wx -> Z1b -> Xb
    float xb[DT][4], xbx[DT][4];
    zero(xb); zero(xbx);
    {
        float x0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int c = 2 * t4;
        if (ia0 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * SSTR + c)); x0[0] = v.x; x0[1] = v.y; }
        if (ia1 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * SSTR + c)); x0[2] = v.x; x0[3] = v.y; }
        if constexpr (CM == 16) {
            if (ia0 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * SSTR + 8 + c)); x1[0] = v.x; x1[1] = v.y; }
            if (ia1 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * SSTR + 8 + c)); x1[2] = v.x; x1[3] = v.y; }
        }
        uint32_t xbh[4], xbl[4];
        frag<PD>(x0, x1, xbh, xbl);
        const float* sd = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
        const float* u1 = w.u + zt * kH;
        const float sc = w.scale;
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
            float z1b[4][4], z1bx[4][4];
            zero(z1b); zero(z1bx);
            const size_t pbx = (size_t)(4 * jh) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(z1b[j], z1bx[j], xbh, xbl, ldw<PD>(w2.Wx, pbx + j * 32));
            fin(z1b, z1bx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = 4 * jh + j;
                const int h = 8 * jj + 2 * t4;
                const float u0_ = __ldg(u1 + h), u1_ = __ldg(u1 + h + 1);
                z1b[j][0] = (z1b[j][0] + sc * sw0 * u0_) * sd[(jj * 4 + 0) * 32];
                z1b[j][1] = (z1b[j][1] + sc * sw0 * u1_) * sd[(jj * 4 + 1) * 32];
                z1b[j][2] = (z1b[j][2] + sc * sw1 * u0_) * sd[(jj * 4 + 2) * 32];
                z1b[j][3] = (z1b[j][3] + sc * sw1 * u1_) * sd[(jj * 4 + 3) * 32];
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t ah[4], al[4];
                frag<PD>(z1b[2 * k], z1b[2 * k + 1], ah, al);
                const size_t pb = (size_t)(2 * jh + k) * DT * 32 + lane;
#pragma unroll
                for (int j = 0; j < DT; ++j) mma_w<PD>(xb[j], xbx[j], ah, al, ldw<PD>(w.W1, pb + j * 32));
            }
        }
        fin(xb, xbx);
    }

    const float* f0Src = b.dF0 + (size_t)tile * 4 * 32 + lane;
    const float F0 = f0Src[0], F1a = f0Src[32], F1 = f0Src[64], F1b = f0Src[96];
    const float* fSrc = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
    float sdot0 = 0.0f, sdot1 = 0.0f;
#pragma unroll
    for (int j = 0; j < DT; ++j) {
        const float mul = j < 4 ? 1.0f : 2.0f;
        sdot0 += mul * (xb[j][0] * fSrc[(j * 4 + 0) * 32] + xb[j][1] * fSrc[(j * 4 + 1) * 32]);
        sdot1 += mul * (xb[j][2] * fSrc[(j * 4 + 2) * 32] + xb[j][3] * fSrc[(j * 4 + 3) * 32]);
    }
    {
        const int k = 2 * t4;
        if (k < CV) {
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                if (ia0 >= 0) {
                    const float2 vs0 = __ldg(reinterpret_cast<const float2*>(b.dSend + (size_t)ia0 * SSTR + CM + m * CV + k));
                    const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * SSTR + CM + m * CV + k));
                    sdot0 += vs0.x * vsb0.x + vs0.y * vsb0.y;
                }
                if (ia1 >= 0) {
                    const float2 vs1 = __ldg(reinterpret_cast<const float2*>(b.dSend + (size_t)ia1 * SSTR + CM + m * CV + k));
                    const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * SSTR + CM + m * CV + k));
                    sdot1 += vs1.x * vsb1.x + vs1.y * vsb1.y;
                }
            }
        }
    }
    sdot0 += __shfl_xor_sync(FULL, sdot0, 1); sdot0 += __shfl_xor_sync(FULL, sdot0, 2);
    sdot1 += __shfl_xor_sync(FULL, sdot1, 1); sdot1 += __shfl_xor_sync(FULL, sdot1, 2);
    const float DA = (float)(NLM * kC);
    const float c_sn0 = (w.softnorm && F0 > 0.0f) ? (2.0f * F1a * (sdot0 / F0) / DA) : 0.0f;
    const float c_sn1 = (w.softnorm && F1 > 0.0f) ? (2.0f * F1b * (sdot1 / F1) / DA) : 0.0f;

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
    auto load_PQ = [&](int l, const float (&A)[CT][4], float (&P)[4][4]) {
        float Px[4][4];
        zero(P); zero(Px);
#pragma unroll
        for (int ks = 0; ks < kC / 16; ++ks) {
            uint32_t ah[4], al[4];
            frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
            const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(P[j], Px[j], ah, al, ldw<PD>(w.WpT[l], pb + j * 32));
        }
        fin(P, Px);
    };

    {
#pragma unroll
        for (int lm = 0; lm < NLM; ++lm) {
            const int l = l_of<float>(lm);
            float A[CT][4], Ab[CT][4], Abx[CT][4];
            load_A(lm, A);
            zero(Ab); zero(Abx);
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < CT; ++j) {
                    Ab[j][0] = xb[j][0]; Ab[j][1] = xb[j][1]; Ab[j][2] = xb[j][2]; Ab[j][3] = xb[j][3];
                }
            } else {
                float P[4][4];
                load_PQ(l, A, P);
                float pqb[4][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int fj = 4 + 2 * (l - 1) + j;
                    pqb[j][0] = xb[fj][0] * P[j + 2][0] * F0; pqb[j][1] = xb[fj][1] * P[j + 2][1] * F0;
                    pqb[j][2] = xb[fj][2] * P[j + 2][2] * F1; pqb[j][3] = xb[fj][3] * P[j + 2][3] * F1;
                    pqb[j + 2][0] = xb[fj][0] * P[j][0] * F0; pqb[j + 2][1] = xb[fj][1] * P[j][1] * F0;
                    pqb[j + 2][2] = xb[fj][2] * P[j][2] * F1; pqb[j + 2][3] = xb[fj][3] * P[j][3] * F1;
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(pqb[2 * ks], pqb[2 * ks + 1], ah, al);
                    const size_t pb = (size_t)ks * CT * 32 + lane;
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], Abx[j], ah, al, ldw<PD>(w.Wp[l], pb + j * 32));
                }
                if (l == 1) {
                    const int m = lm - 1;
                    float vb0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vb1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const int k = 2 * t4;
                    if (k < CV) {
                        if (ia0 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * SSTR + CM + m * CV + k)); vb0[0] = v.x; vb0[1] = v.y; }
                        if (ia1 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * SSTR + CM + m * CV + k)); vb0[2] = v.x; vb0[3] = v.y; }
                    }
                    uint32_t ah[4], al[4];
                    frag<PD>(vb0, vb1, ah, al);
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], Abx[j], ah, al, ldw<PD>(w2.Wvs, lane + j * 32));
                }
                fin(Ab, Abx);
            }
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                Ab[j][0] = F0 * Ab[j][0] + c_sn0 * A[j][0];
                Ab[j][1] = F0 * Ab[j][1] + c_sn0 * A[j][1];
                Ab[j][2] = F1 * Ab[j][2] + c_sn1 * A[j][2];
                Ab[j][3] = F1 * Ab[j][3] + c_sn1 * A[j][3];
            }
            float gb[NTS][4], gbx[NTS][4];
            zero(gb); zero(gbx);
#pragma unroll
            for (int ks = 0; ks < CT / 2; ++ks) {
                uint32_t ah[4], al[4];
                frag<PD>(Ab[2 * ks], Ab[2 * ks + 1], ah, al);
                const size_t pb = ((size_t)(zt * (CT / 2) + ks) * NTS) * 32 + lane;
#pragma unroll
                for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w.C1T[l], pb + j * 32));
            }
            fin(gb, gbx);
            __syncwarp();
#pragma unroll
            for (int j = 0; j < NTS; ++j) {
                const int sn = 8 * j + 2 * t4;
                uint32_t h, lo;
                split<PE>(gb[j][0], gb[j][1], h, lo);
                *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8, sn)) = h;
                if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8, sn)) = lo;
                split<PE>(gb[j][2], gb[j][3], h, lo);
                *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8 + 8, sn)) = h;
                if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8 + 8, sn)) = lo;
            }
        }
    }
    __syncwarp();

    // 3. Pure L1 edge backward (skips r >= rc1)
    auto seek = [&](int& ca, int& cc, int& ce) {
        while (cc >= ce && ++ca < 16) { cc = __shfl_sync(FULL, my0, ca); ce = __shfl_sync(FULL, my1, ca); }
    };
    auto first = [&](int& ca, int& cc, int& ce) {
        ca = 0; cc = __shfl_sync(FULL, my0, 0); ce = __shfl_sync(FULL, my1, 0);
        seek(ca, cc, ce);
    };
    auto load = [&](int ca, int cc, int ce, EIn& r) {
        r.x = 1.0f; r.y = 0.0f; r.z = 0.0f; r.s = -1; r.j = 0;
        if (ca < 16 && lane < ce - cc) {
            const float4 v = __ldg(vec4 + cc + lane);
            const unsigned meta = __float_as_uint(v.w);
            r.x = v.x; r.y = v.y; r.z = v.z;
            r.s = (v.x * v.x + v.y * v.y + v.z * v.z < rc1_sq) ? (int)(meta & 7u) : -1;
            if constexpr (ASM == 1) r.j = (int)(meta >> 3);
        }
    };
    constexpr int NTL = NLM <= 8 ? 1 : 2;
    {
        int ca, cc, ce;
        first(ca, cc, ce);
        EIn cur;
        load(ca, cc, ce, cur);
        while (ca < 16) {
            const int a = ca, ne = min(32, ce - cc), c0 = cc;
            int na = ca, nc = cc + 32, nce = ce;
            seek(na, nc, nce);
            EIn nxt;
            load(na, nc, nce, nxt);
            const bool act = (lane < ne && cur.s >= 0);
            if (__any_sync(FULL, act)) {
                GeoTc geo;
                const int s = act ? cur.s : -1;
                {
                    float Y[16], phi[kMaxNB];
#pragma unroll
                    for (int q = 0; q < 16; ++q) Y[q] = 0.0f;
#pragma unroll
                    for (int q = 0; q < kMaxNB; ++q) phi[q] = 0.0f;
                    if (act) edge_geo_tc<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, geo, Y, phi);
                    stage_edge<L, S, PE, NB>(st, lane, Y, phi, s);
                }
                __syncwarp();
                const int nms = (ne + 15) >> 4;
                for (int ms = 0; ms < nms; ++ms) {
                    float T1[NTL][4], T1x[NTL][4], T2[NTS][4], T2x[NTS][4];
                    zero(T1); zero(T1x); zero(T2); zero(T2x);
                    const int ea = 16 * ms + arow;
#pragma unroll
                    for (int ks = 0; ks < KSN; ++ks) {
                        uint32_t ah[4], al[4], bh[4], bl[4] = {0u, 0u, 0u, 0u};
                        ldsm4(ah, st.fh(ea, 16 * ks + acol));
                        if (PE >= 2) ldsm4(al, st.fl(ea, 16 * ks + acol));
                        const int lmb = r8 + 8 * (mat >> 1), snb = 16 * ks + 8 * (mat & 1);
                        ldsm4(bh, lmb < NLM ? sGh + Sh::gofs(lmb, a, snb) : sZero);
                        if (PE >= 3) ldsm4(bl, lmb < NLM ? sGl + Sh::gofs(lmb, a, snb) : sZero);
                        mma_p<PE>(T1[0], T1x[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                        if (NTL == 2) mma_p<PE>(T1[NTL - 1], T1x[NTL - 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                    }
                    {
                        uint32_t ah[4], al[4];
                        ldsm4(ah, st.yh(ea, acol));
                        if (PE >= 2) ldsm4(al, st.yl(ea, acol));
                        const int lmb = r8 + 8 * (mat & 1);
#pragma unroll
                        for (int jp = 0; jp < NTS / 2; ++jp) {
                            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                            const int snb = 16 * jp + 8 * (mat >> 1);
                            ldsm4t(bh, lmb < NLM ? sGh + Sh::gofs(lmb, a, snb) : sZero);
                            if (PE >= 3) ldsm4t(bl, lmb < NLM ? sGl + Sh::gofs(lmb, a, snb) : sZero);
                            mma_p<PE>(T2[2 * jp], T2x[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                            mma_p<PE>(T2[2 * jp + 1], T2x[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                        }
                    }
                    fin(T1, T1x); fin(T2, T2x);
                    __syncwarp();
                    const int q0 = 16 * ms + g8, q1 = q0 + 8;
#pragma unroll
                    for (int j = 0; j < NTL; ++j) {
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
                float fx = 0.0f, fy = 0.0f, fz = 0.0f;
                if (act) {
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
                    const int c2 = 16 + NB * s;
#pragma unroll
                    for (int q = 0; q < NB / 4; ++q) {
                        const float4 v4 = *reinterpret_cast<const float4*>(tr + ((c2 + 4 * q) ^ sw_));
                        bs += v4.x * geo.dphi[4 * q] + v4.y * geo.dphi[4 * q + 1] + v4.z * geo.dphi[4 * q + 2] + v4.w * geo.dphi[4 * q + 3];
                    }
                    const float cu = bs - geo.ir * sl;
                    fx = geo.ir * gx + cu * geo.u[0];
                    fy = geo.ir * gy + cu * geo.u[1];
                    fz = geo.ir * gz + cu * geo.u[2];
                    if constexpr (ASM == 0) {
                        const int e = c0 + lane;
                        g[3 * e + 0] += fx; g[3 * e + 1] += fy; g[3 * e + 2] += fz;
                    } else {
                        float* fj = F + 3 * cur.j;
                        atomicAdd(fj, fx); atomicAdd(fj + 1, fy); atomicAdd(fj + 2, fz);
                    }
                }
                if constexpr (ASM == 1) {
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
            }
            ca = na; cc = nc; ce = nce; cur = nxt;
        }
    }
}

}  // namespace tc
}  // namespace loupt
