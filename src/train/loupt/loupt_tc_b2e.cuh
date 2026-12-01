#pragma once
// Loup-T: fused tensor-core two-layer pass for B2-E (equivariant aggregation of scalar senders on the shared edges).
// Fixed shapes: nb 8, C 32, K2 16, K3 0, H 64, Cm 16, C2 32, K2e 16, H2 32, lmax 1..3, S 1..4.
//
// Three kernels per force pass (ZERO DRAM traffic for G2e / A2 / A2b / G2eb):
//   kt_b2e_k1: L1 edges -> G (dGh/dGl) + L1 dense fwd -> E1, dFeat, dF0, dF0a, dSilud, dHh, dXm, dQ2 (A[lm] V2_l^T)
//   kt_b2e_k2: 1 warp/atom: TC G2e = Y^T(phi*Xm) -> in-smem A2 -> PQ2 -> Head2 fwd/bwd -> A2b -> G2eb -> TC L2 forces + xmb scatter
//   kt_b2e_k3: Hb = dHb_l2 + xmb Wx + L1 dense rev (+ dFb2 softnorm + F * dQ2b V2_l) -> dG + pure L1 edge backward
//
// W3f folds istd2 into the last D2f columns of W3 so In2 = [Hh | f2] and In2b = [Hb_l2 | f2b] without extra scaling.

#include "loupt_tc.cuh"

namespace loupt {
namespace tc {

constexpr int kCmE = 16, kC2 = 32, kK2e = 16, kH2E = 32;

struct TcW2e {
    TcW l1;
    const void* WxT;      // [64][16]  -> 4 ks x 2 nt
    const void* Wx;       // [16][64]  -> 1 ks x 8 nt
    const void* V2T[4];   // per l>=1: [32][16] -> 2 ks x 2 nt
    const void* V2[4];    // per l>=1: [16][32] -> 1 ks x 4 nt
    const void* C2[4];    // per l: [128][32] -> 8 ks x 4 nt
    const void* C2T[4];   // per l: [32][128] -> 2 ks x 16 nt
    const void* U2T[4];   // per l>=1: [32][16] -> 2 ks x 2 nt
    const void* U2[4];    // per l>=1: [16][32] -> 1 ks x 4 nt
    const void* W3fT;     // [WIN2][32] -> (WIN2/16) ks x 4 nt (istd2 folded into last D2f rows)
    const void* W3f;      // [32][WIN2] -> 2 ks x (WIN2/8) nt (istd2 folded into last D2f cols)
    const float* bx;      // [S * 16]
    const float* alpha2;  // [S * 32]
    const float* u2;      // [S * 32]
};

struct TcB2eBufs {
    __half* dGh;     // [ntile * G_H]
    __half* dGl;     // [ntile * G_H]
    float* dFeat;    // [ntile * DT * 4 * 32]
    float* dF0;      // [ntile * 4 * 32]
    float* dF0a;     // [N]
    float* dSilud;   // [ntile * 8 * 4 * 32]
    float* dHh;      // [N * 64]
    float* dHb;      // [N * 64] (Head2 + E1 head grad)
    float* dXm;      // [N * 16]
    float* dXmb;     // [N * 16] (zeroed before k2, scattered by atomicAdd)
    float* dQ2;      // [N * (NLM - 1) * 16]
    float* dQ2b;     // [N * (NLM - 1) * 16]
    float* dFb2;     // [N]
};

// ========================================================================= Kernel 1: L1 forward + xm + dQ2 + dHh
template <int L, int S, int NW, int PE, int PD>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2e_k1(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2e w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, float* __restrict__ Eml, TcB2eBufs b) {
    using Sh = TcShape<L, S>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, DK = Sh::DK, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * Sh::PER_WARP_H;
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, S> st{sGl + Sh::G_H};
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
    const float irc = 1.0f / w.rc;
    auto load = [&](int ca, int cc, int ce, EIn& r) {
        r.x = 1.0f; r.y = 0.0f; r.z = 0.0f; r.s = -1; r.j = 0;
        if (ca < 16 && lane < ce - cc) {
            const float4 v = __ldg(vec4 + cc + lane);
            const unsigned meta = __float_as_uint(v.w);
            r.x = v.x; r.y = v.y; r.z = v.z;
            r.s = (int)(meta & 7u);
        }
    };

    // edges -> G
    {
        int ca, cc, ce;
        first(ca, cc, ce);
        EIn cur;
        load(ca, cc, ce, cur);
        for (int a = 0; a < 16; ++a) {
            float G[NTS][4], Gx[NTS][4];
            zero(G);
            zero(Gx);
            while (ca == a) {
                const int ne = min(32, ce - cc);
                int na = ca, nc = cc + 32, nce = ce;
                seek(na, nc, nce);
                EIn nxt;
                load(na, nc, nce, nxt);
                {
                    float Y[16], phi[kMaxNB];
#pragma unroll
                    for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                    for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                    if (lane < ne) edge_basis<L>(cur.x, cur.y, cur.z, irc, w.warp, Y, phi);
                    stage_edge<L, S, PE>(st, lane, Y, phi, lane < ne ? cur.s : -1);
                }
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
    // save swizzled G to global for K3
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

    // dense forward + Q2_raw = A[lm] @ V2_l^T
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);
    auto load_A = [&](int lm, float (&A)[CT][4]) {
        float Ax[CT][4];
        zero(A);
        zero(Ax);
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
        zero(P);
        zero(Px);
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
                    for (int e = 0; e < 4; ++e) feat[CT + 2 * (l - 1) + j][e] += P[j][e] * P[j + 2][e];
                // Q2_raw = A[lm] @ V2_l^T (K = 32, N = 16) -> dQ2[ia, lm - 1, 0..15]
                float q2[2][4], q2x[2][4];
                zero(q2);
                zero(q2x);
#pragma unroll
                for (int ks = 0; ks < kC / 16; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
                    const size_t pb = (size_t)ks * 2 * 32 + lane;
                    mma_w<PD>(q2[0], q2x[0], ah, al, ldw<PD>(w2.V2T[l], pb));
                    mma_w<PD>(q2[1], q2x[1], ah, al, ldw<PD>(w2.V2T[l], pb + 32));
                }
                fin(q2, q2x);
                const int idx = lm - 1;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = 8 * j + 2 * t4;
                    if (ia0 >= 0) *reinterpret_cast<float2*>(b.dQ2 + ((size_t)ia0 * (NLM - 1) + idx) * kK2e + c) = make_float2(q2[j][0], q2[j][1]);
                    if (ia1 >= 0) *reinterpret_cast<float2*>(b.dQ2 + ((size_t)ia1 * (NLM - 1) + idx) * kK2e + c) = make_float2(q2[j][2], q2[j][3]);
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
        float* fdst = b.dF0 + (size_t)tile * 4 * 32 + lane;
        fdst[0] = F0; fdst[32] = F1a; fdst[64] = F1; fdst[96] = F1b;
        if (t4 == 0) {
            if (ia0 >= 0) b.dF0a[ia0] = F0;
            if (ia1 >= 0) b.dF0a[ia1] = F1;
        }
        float* ft = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) {
            const int j0 = 2 * ks, j1 = 2 * ks + 1;
            const float fa0 = j0 < CT ? F0 : F0 * F0, fb0_ = j0 < CT ? F1 : F1 * F1;
            const float fa1 = j1 < CT ? F0 : F0 * F0, fb1_ = j1 < CT ? F1 : F1 * F1;
            float x0[4] = {feat[j0][0] * fa0, feat[j0][1] * fa0, feat[j0][2] * fb0_, feat[j0][3] * fb0_};
            float x1[4] = {feat[j1][0] * fa1, feat[j1][1] * fa1, feat[j1][2] * fb1_, feat[j1][3] * fb1_};
            frag<PD>(x0, x1, xnh[ks], xnl[ks]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                ft[(j0 * 4 + e) * 32] = feat[j0][e];
                ft[(j1 * 4 + e) * 32] = feat[j1][e];
            }
        }
    }

    // MLP1 forward -> E1, dSilud, dHh[ia], and xm = Hh Wx^T + bx
    {
        const float* alp = w.alpha + zt * kH;
        const float* uu = w.u + zt * kH;
        float* sd = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
        float e0 = 0.0f, e1 = 0.0f;
        float xm[2][4], xmx[2][4];
        zero(xm);
        zero(xmx);
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
            float z[4][4], zx[4][4];
            zero(z);
            zero(zx);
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
                const int h0 = 8 * jj + 2 * t4;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int h = h0 + c;
                    const float al_ = __ldg(alp + h), u_ = __ldg(uu + h);
                    float sa, da, sz, dz;
                    silu_fast(z[j][c] + al_, sa, da);
                    silu_fast(z[j][2 + c] + al_, sz, dz);
                    e0 += u_ * sa;
                    e1 += u_ * sz;
                    sd[(jj * 4 + c) * 32] = da;
                    sd[(jj * 4 + 2 + c) * 32] = dz;
                    z[j][c] = sa;
                    z[j][2 + c] = sz;
                }
                if (ia0 >= 0) *reinterpret_cast<float2*>(b.dHh + (size_t)ia0 * kH + h0) = make_float2(z[j][0], z[j][1]);
                if (ia1 >= 0) *reinterpret_cast<float2*>(b.dHh + (size_t)ia1 * kH + h0) = make_float2(z[j][2], z[j][3]);
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t hh[4], hl[4];
                frag<PD>(z[2 * k], z[2 * k + 1], hh, hl);
                const size_t pbx = (size_t)(2 * jh + k) * 2 * 32 + lane;
                mma_w<PD>(xm[0], xmx[0], hh, hl, ldw<PD>(w2.WxT, pbx));
                mma_w<PD>(xm[1], xmx[1], hh, hl, ldw<PD>(w2.WxT, pbx + 32));
            }
        }
        e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
        e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
        if (t4 == 0) {
            if (ia0 >= 0) Eml[ia0] = w.scale * e0;
            if (ia1 >= 0) Eml[ia1] = w.scale * e1;
        }
        fin(xm, xmx);
        const float* bx = w2.bx + zt * kCmE;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 8 * j + 2 * t4;
            const float b0 = __ldg(bx + c), b1 = __ldg(bx + c + 1);
            if (ia0 >= 0) *reinterpret_cast<float2*>(b.dXm + (size_t)ia0 * kCmE + c) = make_float2(xm[j][0] + b0, xm[j][1] + b1);
            if (ia1 >= 0) *reinterpret_cast<float2*>(b.dXm + (size_t)ia1 * kCmE + c) = make_float2(xm[j][2] + b0, xm[j][3] + b1);
        }
    }
}

// ========================================================================= Kernel 2: cooperative 16-atom TC B2-E
// 1 block = NW2 warps = 1 tile of 16 same-species atoms (ZERO DRAM traffic for G2e / A2 / A2b / G2eb).
//   Step 1 (NW2 warps): TC G2e = Y^T(phi * Xm) -> sG2e[NLM][16][128]
//   Step 2 (NW2 warps): 16-atom TC dense A2 = G2e C2 -> P2 -> Head 2 fwd/bwd -> A2b -> G2eb = A2b C2^T -> sG2e
//   Step 3 (NW2 warps): TC L2 forces (D_n = Xm G2eb_n^T) + TC xmb scatter (M_n = Y G2eb_n)
template <int L>
struct B2eK2Smem {
    static constexpr int NLM = (L + 1) * (L + 1), D2F = kC2 + L * kK2e, WIN2 = kH + D2F;
    static constexpr int NW2 = (L <= 2) ? 8 : 4;
    static constexpr size_t G2E_B = (size_t)NLM * 16 * 128 * sizeof(float);  // L=1: 32KB, L=2: 72KB, L=3: 128KB
    static constexpr size_t W_STG_B = 7296;  // per-warp edge staging (sYH/sYL/sXmH/sXmL/sPhi/sJ; sD aliases sYH/sYL)
    static constexpr size_t STG_B = (size_t)NW2 * W_STG_B;  // >= 29184 B (> max dense staging 25728 B)
    static constexpr size_t TOTAL_B = ((G2E_B + STG_B + 15) / 16) * 16;
};

template <int L, int PD, int ASM>
__global__ void __launch_bounds__(B2eK2Smem<L>::NW2 * 32, 1) kt_b2e_k2(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2e w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, const float* __restrict__ sw,
    float* __restrict__ Eml, TcB2eBufs b, float* __restrict__ g, float* __restrict__ F) {
    constexpr int NLM = (L + 1) * (L + 1), D2F = kC2 + L * kK2e, WIN2 = kH + D2F;
    constexpr int NW2 = B2eK2Smem<L>::NW2, NTL = NLM <= 8 ? 1 : 2;
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    if (tile >= ntile) return;

    float* sG2e = reinterpret_cast<float*>(smem_raw);  // [NLM][16][128]
    unsigned char* sStgAll = smem_raw + B2eK2Smem<L>::G2E_B;
    unsigned char* sStg = sStgAll + (size_t)wid * B2eK2Smem<L>::W_STG_B;
    __half* sYH = reinterpret_cast<__half*>(sStg);           // [32 * 24] = 1536 B
    __half* sYL = sYH + 32 * 24;                             // [32 * 24] = 1536 B
    __half* sXmH = sYL + 32 * 24;                            // [32 * 24] = 1536 B
    __half* sXmL = sXmH + 32 * 24;                           // [32 * 24] = 1536 B
    float* sPhi = reinterpret_cast<float*>(sXmL + 32 * 24);  // [32 * 8]  = 1024 B
    int* sJ = reinterpret_cast<int*>(sPhi + 32 * 8);         // [32]      =  128 B
    float* sD = reinterpret_cast<float*>(sYH);               // [32 * 17] = 2176 B <= 3072 B

    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int k4 = lane & 3, e8 = lane >> 2;
    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const float irc = 1.0f / w.rc;

    // 1. Edge loop 1 (NW2 warps in parallel): each warp handles 16/NW2 atoms -> sG2e[lm][a][128]
    for (int a = wid; a < 16; a += NW2) {
        for (int lm = 0; lm < NLM; ++lm) {
            float* gd = sG2e + (lm * 16 + a) * 128;
#pragma unroll
            for (int q = 0; q < 4; ++q) gd[q * 32 + lane] = 0.0f;
        }
        const int i = ta[a];
        if (i < 0) continue;
        const int c0 = __ldg(row + i), c1 = __ldg(row + i + 1);
        for (int cc = c0; cc < c1; cc += 32) {
            const int ne = min(32, c1 - cc);
            const int nks = (ne + 15) >> 4;
            const int ne16 = nks << 4;
            if (lane < ne) {
                const float4 v = __ldg(vec4 + cc + lane);
                sJ[lane] = (int)(__float_as_uint(v.w) >> 3);
                float Y[16], phi[kMaxNB];
#pragma unroll
                for (int q = 0; q < 16; ++q) Y[q] = 0.0f;
#pragma unroll
                for (int q = 0; q < kMaxNB; ++q) phi[q] = 0.0f;
                edge_basis<L>(v.x, v.y, v.z, irc, w.warp, Y, phi);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    uint32_t h, l;
                    split<3>(Y[2 * q], Y[2 * q + 1], h, l);
                    *reinterpret_cast<uint32_t*>(sYH + lane * 24 + 2 * q) = h;
                    *reinterpret_cast<uint32_t*>(sYL + lane * 24 + 2 * q) = l;
                }
#pragma unroll
                for (int n = 0; n < kNB; ++n) sPhi[lane * kNB + n] = phi[n];
            } else if (lane < ne16) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    *reinterpret_cast<uint4*>(sYH + lane * 24 + 8 * q) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(sYL + lane * 24 + 8 * q) = make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (int n = 0; n < kNB; ++n) sPhi[lane * kNB + n] = 0.0f;
            }
            __syncwarp();
            float4 xv[4];
#pragma unroll
            for (int bq = 0; bq < 4; ++bq) {
                const int e = 8 * bq + e8;
                xv[bq] = (e < ne) ? __ldg(reinterpret_cast<const float4*>(b.dXm + (size_t)sJ[e] * kCmE) + k4)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int n = 0; n < kNB; ++n) {
                for (int bq = 0; bq < nks * 2; ++bq) {
                    const int e = 8 * bq + e8;
                    const float p = (e < ne) ? sPhi[e * kNB + n] : 0.0f;
                    uint32_t h0, l0, h1, l1;
                    split<3>(p * xv[bq].x, p * xv[bq].y, h0, l0);
                    split<3>(p * xv[bq].z, p * xv[bq].w, h1, l1);
                    *reinterpret_cast<uint2*>(sXmH + e * 24 + 4 * k4) = make_uint2(h0, h1);
                    *reinterpret_cast<uint2*>(sXmL + e * 24 + 4 * k4) = make_uint2(l0, l1);
                }
                __syncwarp();
                float G[2][4], Gx[2][4];
                zero(G);
                zero(Gx);
                for (int ks = 0; ks < nks; ++ks) {
                    uint32_t ah[4], al[4], bh[4], bl[4];
                    const int ea = 16 * ks + r8 + 8 * (mat >> 1), la = 8 * (mat & 1);
                    ldsm4t(ah, sYH + ea * 24 + la);
                    ldsm4t(al, sYL + ea * 24 + la);
                    const int eb = 16 * ks + r8 + 8 * (mat & 1), sb = 8 * (mat >> 1);
                    ldsm4t(bh, sXmH + eb * 24 + sb);
                    ldsm4t(bl, sXmL + eb * 24 + sb);
                    mma_p<3>(G[0], Gx[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    mma_p<3>(G[1], Gx[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                fin(G, Gx);
                if (g8 < NLM) {
                    float* dst = sG2e + (g8 * 16 + a) * 128 + n * kCmE;
                    dst[2 * t4] += G[0][0]; dst[2 * t4 + 1] += G[0][1];
                    dst[8 + 2 * t4] += G[1][0]; dst[8 + 2 * t4 + 1] += G[1][1];
                }
                if (g8 + 8 < NLM) {
                    float* dst = sG2e + ((g8 + 8) * 16 + a) * 128 + n * kCmE;
                    dst[2 * t4] += G[0][2]; dst[2 * t4 + 1] += G[0][3];
                    dst[8 + 2 * t4] += G[1][2]; dst[8 + 2 * t4 + 1] += G[1][3];
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();

    // 2. Cooperative 16-atom Tensor-Core Dense B2-E (uses sStgAll for sF2 / sP2 / sF2b / sFb2)
    {
        float* sF2 = reinterpret_cast<float*>(sStgAll);  // [16 * D2F]
        float* sP2 = sF2 + 16 * D2F;                     // [(NLM - 1) * 16 * 16]
        float* sF2b = sP2 + (NLM - 1) * 256;             // [16 * D2F]
        float* sFb2 = sF2b + 16 * D2F;                   // [16]
        for (int q = threadIdx.x; q < 16 * D2F; q += NW2 * 32) sF2[q] = 0.0f;
        if (threadIdx.x < 16) sFb2[threadIdx.x] = 0.0f;
        __syncthreads();

        const float F0 = ia0 >= 0 ? __ldg(b.dF0a + ia0) : 1.0f;
        const float F1 = ia1 >= 0 ? __ldg(b.dF0a + ia1) : 1.0f;

        // 2a. A2 = G2e @ C2_l, P2 = A2 @ U2_l^T, f2 = [A2_0 | sum_m P2 * Q2]
        for (int lm = wid; lm < NLM; lm += NW2) {
            const int l = l_of<float>(lm);
            float A2[4][4], A2x[4][4];
            zero(A2);
            zero(A2x);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const float* r0 = sG2e + (lm * 16 + g8) * 128 + 16 * ks;
                const float* r1 = sG2e + (lm * 16 + g8 + 8) * 128 + 16 * ks;
                float a0[4] = {r0[2 * t4], r0[2 * t4 + 1], r1[2 * t4], r1[2 * t4 + 1]};
                float a1[4] = {r0[8 + 2 * t4], r0[8 + 2 * t4 + 1], r1[8 + 2 * t4], r1[8 + 2 * t4 + 1]};
                uint32_t ah[4], al[4];
                frag<PD>(a0, a1, ah, al);
                const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_w<PD>(A2[j], A2x[j], ah, al, ldw<PD>(w2.C2[l], pb + j * 32));
            }
            fin(A2, A2x);
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 8 * j + 2 * t4;
                    sF2[g8 * D2F + c] = A2[j][0]; sF2[g8 * D2F + c + 1] = A2[j][1];
                    sF2[(g8 + 8) * D2F + c] = A2[j][2]; sF2[(g8 + 8) * D2F + c + 1] = A2[j][3];
                }
            } else {
                float P2[2][4], P2x[2][4];
                zero(P2);
                zero(P2x);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(A2[2 * ks], A2[2 * ks + 1], ah, al);
                    const size_t pb = (size_t)ks * 2 * 32 + lane;
                    mma_w<PD>(P2[0], P2x[0], ah, al, ldw<PD>(w2.U2T[l], pb));
                    mma_w<PD>(P2[1], P2x[1], ah, al, ldw<PD>(w2.U2T[l], pb + 32));
                }
                fin(P2, P2x);
                const int idx = lm - 1;
                float* p2d = sP2 + idx * 256;
                const int fo = kC2 + (l - 1) * kK2e;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = 8 * j + 2 * t4;
                    p2d[g8 * 16 + c] = P2[j][0]; p2d[g8 * 16 + c + 1] = P2[j][1];
                    p2d[(g8 + 8) * 16 + c] = P2[j][2]; p2d[(g8 + 8) * 16 + c + 1] = P2[j][3];
                    if (ia0 >= 0) {
                        const float2 q = __ldg(reinterpret_cast<const float2*>(b.dQ2 + ((size_t)ia0 * (NLM - 1) + idx) * kK2e + c));
                        atomicAdd(&sF2[g8 * D2F + fo + c], P2[j][0] * F0 * q.x);
                        atomicAdd(&sF2[g8 * D2F + fo + c + 1], P2[j][1] * F0 * q.y);
                    }
                    if (ia1 >= 0) {
                        const float2 q = __ldg(reinterpret_cast<const float2*>(b.dQ2 + ((size_t)ia1 * (NLM - 1) + idx) * kK2e + c));
                        atomicAdd(&sF2[(g8 + 8) * D2F + fo + c], P2[j][2] * F1 * q.x);
                        atomicAdd(&sF2[(g8 + 8) * D2F + fo + c + 1], P2[j][3] * F1 * q.y);
                    }
                }
            }
        }
        __syncthreads();

        // 2b. Head 2 forward + backward (warp 0, 16 atoms on Tensor Cores)
        if (wid == 0) {
            const float sw0 = ia0 >= 0 ? __ldg(sw + ia0) : 0.0f;
            const float sw1 = ia1 >= 0 ? __ldg(sw + ia1) : 0.0f;
            float z2[4][4], z2x[4][4];
            zero(z2);
            zero(z2x);
#pragma unroll
            for (int ks = 0; ks < kH / 16; ++ks) {
                float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
                if (ia0 >= 0) {
                    const float2 u0 = __ldg(reinterpret_cast<const float2*>(b.dHh + (size_t)ia0 * kH + 16 * ks + 2 * t4));
                    const float2 u1 = __ldg(reinterpret_cast<const float2*>(b.dHh + (size_t)ia0 * kH + 16 * ks + 8 + 2 * t4));
                    a0[0] = u0.x; a0[1] = u0.y; a1[0] = u1.x; a1[1] = u1.y;
                }
                if (ia1 >= 0) {
                    const float2 u0 = __ldg(reinterpret_cast<const float2*>(b.dHh + (size_t)ia1 * kH + 16 * ks + 2 * t4));
                    const float2 u1 = __ldg(reinterpret_cast<const float2*>(b.dHh + (size_t)ia1 * kH + 16 * ks + 8 + 2 * t4));
                    a0[2] = u0.x; a0[3] = u0.y; a1[2] = u1.x; a1[3] = u1.y;
                }
                uint32_t ah[4], al[4];
                frag<PD>(a0, a1, ah, al);
                const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_w<PD>(z2[j], z2x[j], ah, al, ldw<PD>(w2.W3fT, pb + j * 32));
            }
#pragma unroll
            for (int ks = 0; ks < D2F / 16; ++ks) {
                const float* r0 = sF2 + g8 * D2F + 16 * ks;
                const float* r1 = sF2 + (g8 + 8) * D2F + 16 * ks;
                float a0[4] = {r0[2 * t4], r0[2 * t4 + 1], r1[2 * t4], r1[2 * t4 + 1]};
                float a1[4] = {r0[8 + 2 * t4], r0[8 + 2 * t4 + 1], r1[8 + 2 * t4], r1[8 + 2 * t4 + 1]};
                uint32_t ah[4], al[4];
                frag<PD>(a0, a1, ah, al);
                const size_t pb = (size_t)(kH / 16 + ks) * 4 * 32 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_w<PD>(z2[j], z2x[j], ah, al, ldw<PD>(w2.W3fT, pb + j * 32));
            }
            fin(z2, z2x);
            const float* alp2 = w2.alpha2 + zt * kH2E;
            const float* uu2 = w2.u2 + zt * kH2E;
            float e0 = 0.0f, e1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int h = 8 * j + 2 * t4 + c;
                    const float al_ = __ldg(alp2 + h), u_ = __ldg(uu2 + h);
                    float sa, da, sz, dz;
                    silu_fast(z2[j][c] + al_, sa, da);
                    silu_fast(z2[j][2 + c] + al_, sz, dz);
                    e0 += u_ * sa;
                    e1 += u_ * sz;
                    z2[j][c] = da * w.scale * sw0 * u_;
                    z2[j][2 + c] = dz * w.scale * sw1 * u_;
                }
            e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
            e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
            if (t4 == 0) {
                if (ia0 >= 0) Eml[ia0] += w.scale * e0;
                if (ia1 >= 0) Eml[ia1] += w.scale * e1;
            }
            uint32_t z2bh[2][4], z2bl[2][4];
            frag<PD>(z2[0], z2[1], z2bh[0], z2bl[0]);
            frag<PD>(z2[2], z2[3], z2bh[1], z2bl[1]);

            const float* uu = w.u + zt * kH;
            constexpr int NTW = WIN2 / 8;
            for (int jb = 0; jb < NTW; jb += 4) {
                float out[4][4], outx[4][4];
                zero(out);
                zero(outx);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const size_t pb = ((size_t)ks * NTW + jb) * 32 + lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (jb + j < NTW) mma_w<PD>(out[j], outx[j], z2bh[ks], z2bl[ks], ldw<PD>(w2.W3f, pb + j * 32));
                }
                fin(out, outx);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = jb + j;
                    if (jj >= NTW) continue;
                    const int c = 8 * jj + 2 * t4;
                    if (jj < kH / 8) {
                        const float u0 = __ldg(uu + c), u1 = __ldg(uu + c + 1);
                        if (ia0 >= 0) *reinterpret_cast<float2*>(b.dHb + (size_t)ia0 * kH + c) =
                            make_float2(out[j][0] + w.scale * sw0 * u0, out[j][1] + w.scale * sw0 * u1);
                        if (ia1 >= 0) *reinterpret_cast<float2*>(b.dHb + (size_t)ia1 * kH + c) =
                            make_float2(out[j][2] + w.scale * sw1 * u0, out[j][3] + w.scale * sw1 * u1);
                    } else {
                        const int fc = c - kH;
                        sF2b[g8 * D2F + fc] = out[j][0]; sF2b[g8 * D2F + fc + 1] = out[j][1];
                        sF2b[(g8 + 8) * D2F + fc] = out[j][2]; sF2b[(g8 + 8) * D2F + fc + 1] = out[j][3];
                    }
                }
            }
        }
        __syncthreads();

        // 2c. Dense B2-E backward (NW2 warps in parallel): A2b -> G2eb = A2b @ C2_l^T -> sG2e[lm][a][128]
        for (int lm = wid; lm < NLM; lm += NW2) {
            const int l = l_of<float>(lm);
            float A2b[4][4];
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 8 * j + 2 * t4;
                    A2b[j][0] = sF2b[g8 * D2F + c]; A2b[j][1] = sF2b[g8 * D2F + c + 1];
                    A2b[j][2] = sF2b[(g8 + 8) * D2F + c]; A2b[j][3] = sF2b[(g8 + 8) * D2F + c + 1];
                }
            } else {
                const int idx = lm - 1;
                const float* p2s = sP2 + idx * 256;
                const int fo = kC2 + (l - 1) * kK2e;
                float p2b[2][4];
                float fb0 = 0.0f, fb1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = 8 * j + 2 * t4;
                    const float f0a = sF2b[g8 * D2F + fo + c], f0b = sF2b[g8 * D2F + fo + c + 1];
                    const float f1a = sF2b[(g8 + 8) * D2F + fo + c], f1b = sF2b[(g8 + 8) * D2F + fo + c + 1];
                    const float2 q0 = ia0 >= 0 ? __ldg(reinterpret_cast<const float2*>(b.dQ2 + ((size_t)ia0 * (NLM - 1) + idx) * kK2e + c))
                                               : make_float2(0.0f, 0.0f);
                    const float2 q1 = ia1 >= 0 ? __ldg(reinterpret_cast<const float2*>(b.dQ2 + ((size_t)ia1 * (NLM - 1) + idx) * kK2e + c))
                                               : make_float2(0.0f, 0.0f);
                    p2b[j][0] = f0a * F0 * q0.x; p2b[j][1] = f0b * F0 * q0.y;
                    p2b[j][2] = f1a * F1 * q1.x; p2b[j][3] = f1b * F1 * q1.y;
                    const float q2b0a = f0a * p2s[g8 * 16 + c], q2b0b = f0b * p2s[g8 * 16 + c + 1];
                    const float q2b1a = f1a * p2s[(g8 + 8) * 16 + c], q2b1b = f1b * p2s[(g8 + 8) * 16 + c + 1];
                    if (ia0 >= 0) *reinterpret_cast<float2*>(b.dQ2b + ((size_t)ia0 * (NLM - 1) + idx) * kK2e + c) = make_float2(q2b0a, q2b0b);
                    if (ia1 >= 0) *reinterpret_cast<float2*>(b.dQ2b + ((size_t)ia1 * (NLM - 1) + idx) * kK2e + c) = make_float2(q2b1a, q2b1b);
                    fb0 += q2b0a * q0.x + q2b0b * q0.y;
                    fb1 += q2b1a * q1.x + q2b1b * q1.y;
                }
                fb0 += __shfl_xor_sync(FULL, fb0, 1); fb0 += __shfl_xor_sync(FULL, fb0, 2);
                fb1 += __shfl_xor_sync(FULL, fb1, 1); fb1 += __shfl_xor_sync(FULL, fb1, 2);
                if (t4 == 0) {
                    atomicAdd(&sFb2[g8], fb0);
                    atomicAdd(&sFb2[g8 + 8], fb1);
                }
                uint32_t ph[4], pl[4];
                frag<PD>(p2b[0], p2b[1], ph, pl);
                float a2bx[4][4];
                zero(A2b);
                zero(a2bx);
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_w<PD>(A2b[j], a2bx[j], ph, pl, ldw<PD>(w2.U2[l], (size_t)j * 32 + lane));
                fin(A2b, a2bx);
            }
            uint32_t ah[2][4], al[2][4];
            frag<PD>(A2b[0], A2b[1], ah[0], al[0]);
            frag<PD>(A2b[2], A2b[3], ah[1], al[1]);
#pragma unroll
            for (int jb = 0; jb < 16; jb += 4) {
                float gb[4][4], gbx[4][4];
                zero(gb);
                zero(gbx);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const size_t pb = ((size_t)ks * 16 + jb) * 32 + lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma_w<PD>(gb[j], gbx[j], ah[ks], al[ks], ldw<PD>(w2.C2T[l], pb + j * 32));
                }
                fin(gb, gbx);
                float* r0 = sG2e + (lm * 16 + g8) * 128 + 8 * jb;
                float* r1 = sG2e + (lm * 16 + g8 + 8) * 128 + 8 * jb;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    r0[8 * j + 2 * t4] = gb[j][0]; r0[8 * j + 2 * t4 + 1] = gb[j][1];
                    r1[8 * j + 2 * t4] = gb[j][2]; r1[8 * j + 2 * t4 + 1] = gb[j][3];
                }
            }
        }
        __syncthreads();
        if (wid == 0 && lane < 16 && ta[lane] >= 0) b.dFb2[ta[lane]] = sFb2[lane];
        __syncthreads();
    }

    // 3. Edge loop 2 (NW2 warps in parallel): TC L2 forces + TC xmb scatter
    for (int a = wid; a < 16; a += NW2) {
        const int i = ta[a];
        if (i < 0) continue;
        const int c0 = __ldg(row + i), c1 = __ldg(row + i + 1);
        float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
        for (int cc = c0; cc < c1; cc += 32) {
            const int ne = min(32, c1 - cc);
            const int nks = (ne + 15) >> 4;
            const int ne16 = nks << 4;
            int myj = 0;
            GeoTc geo;
            float Y[16], phi[kMaxNB];
#pragma unroll
            for (int q = 0; q < 16; ++q) Y[q] = 0.0f;
#pragma unroll
            for (int q = 0; q < kMaxNB; ++q) phi[q] = 0.0f;
            if (lane < ne) {
                const float4 v = __ldg(vec4 + cc + lane);
                myj = (int)(__float_as_uint(v.w) >> 3);
                sJ[lane] = myj;
                edge_geo_tc<L>(v.x, v.y, v.z, irc, w.warp, geo, Y, phi);
#pragma unroll
                for (int n = 0; n < kNB; ++n) sPhi[lane * kNB + n] = phi[n];
            } else if (lane < ne16) {
#pragma unroll
                for (int n = 0; n < kNB; ++n) sPhi[lane * kNB + n] = 0.0f;
            }
            __syncwarp();

            // 3a. Stage Xm[j_e] into sXmH/sXmL and compute L2 forces
            for (int bq = 0; bq < nks * 2; ++bq) {
                const int e = 8 * bq + e8;
                if (e < ne) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(b.dXm + (size_t)sJ[e] * kCmE) + k4);
                    uint32_t h0, l0, h1, l1;
                    split<3>(xv.x, xv.y, h0, l0);
                    split<3>(xv.z, xv.w, h1, l1);
                    *reinterpret_cast<uint2*>(sXmH + e * 24 + 4 * k4) = make_uint2(h0, h1);
                    *reinterpret_cast<uint2*>(sXmL + e * 24 + 4 * k4) = make_uint2(l0, l1);
                } else {
                    *reinterpret_cast<uint2*>(sXmH + e * 24 + 4 * k4) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(sXmL + e * 24 + 4 * k4) = make_uint2(0u, 0u);
                }
            }
            __syncwarp();

            float t1[16];
#pragma unroll
            for (int lm = 0; lm < 16; ++lm) t1[lm] = 0.0f;
            float bs = 0.0f;
#pragma unroll
            for (int n = 0; n < kNB; ++n) {
                uint32_t bh0[NTL], bl0[NTL], bh1[NTL], bl1[NTL];
#pragma unroll
                for (int j = 0; j < NTL; ++j) {
                    const int lm = 8 * j + g8;
                    if (lm < NLM) {
                        const float* gr = sG2e + (lm * 16 + a) * 128 + n * kCmE;
                        split<3>(gr[2 * t4], gr[2 * t4 + 1], bh0[j], bl0[j]);
                        split<3>(gr[8 + 2 * t4], gr[8 + 2 * t4 + 1], bh1[j], bl1[j]);
                    } else {
                        bh0[j] = bl0[j] = bh1[j] = bl1[j] = 0u;
                    }
                }
                for (int ms = 0; ms < nks; ++ms) {
                    uint32_t ah[4], al[4];
                    ldsm4(ah, sXmH + (16 * ms + arow) * 24 + acol);
                    ldsm4(al, sXmL + (16 * ms + arow) * 24 + acol);
                    float D[NTL][4], Dx[NTL][4];
                    zero(D);
                    zero(Dx);
#pragma unroll
                    for (int j = 0; j < NTL; ++j) mma_p<3>(D[j], Dx[j], ah, al, bh0[j], bh1[j], bl0[j], bl1[j]);
                    fin(D, Dx);
                    const int q0 = 16 * ms + g8, q1 = q0 + 8;
#pragma unroll
                    for (int j = 0; j < NTL; ++j) {
                        sD[q0 * 17 + 8 * j + 2 * t4] = D[j][0];
                        sD[q0 * 17 + 8 * j + 2 * t4 + 1] = D[j][1];
                        sD[q1 * 17 + 8 * j + 2 * t4] = D[j][2];
                        sD[q1 * 17 + 8 * j + 2 * t4 + 1] = D[j][3];
                    }
                }
                __syncwarp();
                if (lane < ne) {
                    const float* dr = sD + lane * 17;
                    float t2 = 0.0f;
#pragma unroll
                    for (int lm = 0; lm < NLM; ++lm) {
                        const float d = dr[lm];
                        t1[lm] += d * phi[n];
                        t2 += d * Y[lm];
                    }
                    bs += t2 * geo.dphi[n];
                }
                __syncwarp();
            }
            if (lane < ne) {
                float gx, gy, gz;
                sh_contract<L>(geo.u, t1, gx, gy, gz);
                const float sl = geo.u[0] * gx + geo.u[1] * gy + geo.u[2] * gz;
                const float cu = bs - geo.ir * sl;
                const float fx = geo.ir * gx + cu * geo.u[0];
                const float fy = geo.ir * gy + cu * geo.u[1];
                const float fz = geo.ir * gz + cu * geo.u[2];
                if constexpr (ASM == 0) {
                    const int e = cc + lane;
                    g[3 * e + 0] = fx; g[3 * e + 1] = fy; g[3 * e + 2] = fz;
                } else {
                    float* fj = F + 3 * myj;
                    atomicAdd(fj, fx); atomicAdd(fj + 1, fy); atomicAdd(fj + 2, fz);
                    rfx += fx; rfy += fy; rfz += fz;
                }
            }
            __syncwarp();

            // 3b. Stage Y[e] into sYH/sYL and scatter xmb[j_e, k]
            if (lane < ne) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    uint32_t h, l;
                    split<3>(Y[2 * q], Y[2 * q + 1], h, l);
                    *reinterpret_cast<uint32_t*>(sYH + lane * 24 + 2 * q) = h;
                    *reinterpret_cast<uint32_t*>(sYL + lane * 24 + 2 * q) = l;
                }
            } else if (lane < ne16) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    *reinterpret_cast<uint4*>(sYH + lane * 24 + 8 * q) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(sYL + lane * 24 + 8 * q) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncwarp();

            for (int ms = 0; ms < nks; ++ms) {
                uint32_t ah[4], al[4];
                ldsm4(ah, sYH + (16 * ms + arow) * 24 + acol);
                ldsm4(al, sYL + (16 * ms + arow) * 24 + acol);
                float acc[2][4];
                zero(acc);
                const int q0 = 16 * ms + g8, q1 = q0 + 8;
#pragma unroll
                for (int n = 0; n < kNB; ++n) {
                    const float p0 = q0 < ne ? sPhi[q0 * kNB + n] : 0.0f;
                    const float p1 = q1 < ne ? sPhi[q1 * kNB + n] : 0.0f;
                    const int lm0 = 2 * t4, lm1 = 8 + 2 * t4;
                    float M[2][4], Mx[2][4];
                    zero(M);
                    zero(Mx);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int k = 8 * j + g8;
                        const float v0 = (lm0 < NLM) ? sG2e[(lm0 * 16 + a) * 128 + n * kCmE + k] : 0.0f;
                        const float v1 = (lm0 + 1 < NLM) ? sG2e[((lm0 + 1) * 16 + a) * 128 + n * kCmE + k] : 0.0f;
                        const float v2 = (lm1 < NLM) ? sG2e[(lm1 * 16 + a) * 128 + n * kCmE + k] : 0.0f;
                        const float v3 = (lm1 + 1 < NLM) ? sG2e[((lm1 + 1) * 16 + a) * 128 + n * kCmE + k] : 0.0f;
                        uint32_t bh0, bl0, bh1, bl1;
                        split<3>(v0, v1, bh0, bl0);
                        split<3>(v2, v3, bh1, bl1);
                        mma_p<3>(M[j], Mx[j], ah, al, bh0, bh1, bl0, bl1);
                    }
                    fin(M, Mx);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        acc[j][0] += p0 * M[j][0]; acc[j][1] += p0 * M[j][1];
                        acc[j][2] += p1 * M[j][2]; acc[j][3] += p1 * M[j][3];
                    }
                }
                if (q0 < ne) {
                    float* xd = b.dXmb + (size_t)sJ[q0] * kCmE;
                    atomicAdd(xd + 2 * t4, acc[0][0]); atomicAdd(xd + 2 * t4 + 1, acc[0][1]);
                    atomicAdd(xd + 8 + 2 * t4, acc[1][0]); atomicAdd(xd + 8 + 2 * t4 + 1, acc[1][1]);
                }
                if (q1 < ne) {
                    float* xd = b.dXmb + (size_t)sJ[q1] * kCmE;
                    atomicAdd(xd + 2 * t4, acc[0][2]); atomicAdd(xd + 2 * t4 + 1, acc[0][3]);
                    atomicAdd(xd + 8 + 2 * t4, acc[1][2]); atomicAdd(xd + 8 + 2 * t4 + 1, acc[1][3]);
                }
            }
            __syncwarp();
        }
        if constexpr (ASM == 1) {
            const bool h16 = (lane & 16) != 0, h8 = (lane & 8) != 0;
            const float p0 = __shfl_xor_sync(FULL, h16 ? rfx : rfz, 16);
            const float p1 = __shfl_xor_sync(FULL, h16 ? rfy : 0.0f, 16);
            const float q0 = (h16 ? rfz : rfx) + p0, q1 = (h16 ? 0.0f : rfy) + p1;
            float v = (h8 ? q1 : q0) + __shfl_xor_sync(FULL, h8 ? q0 : q1, 8);
            v += __shfl_xor_sync(FULL, v, 4);
            v += __shfl_xor_sync(FULL, v, 2);
            v += __shfl_xor_sync(FULL, v, 1);
            if ((lane & 7) == 0 && lane < 24) atomicAdd(F + 3 * i + (lane >> 3), -v);
        }
    }
}

// ========================================================================= Kernel 3: Hb += xmb Wx + L1 dense rev (+ V2/fb2) + L1 edges bwd
template <int L, int S, int NW, int PE, int PD, int ASM>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2e_k3(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2e w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, TcB2eBufs b,
    float* __restrict__ g, float* __restrict__ F) {
    using Sh = TcShape<L, S>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS, TS = Sh::TS;
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * Sh::PER_WARP_H;
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, S> st{sGl + Sh::G_H};
    __half* sZero = st.b + Sh::STG_H;
    float* sT = reinterpret_cast<float*>(st.b);
    float* slot = reinterpret_cast<float*>(st.b);
    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    if (lane < 8) reinterpret_cast<uint32_t*>(sZero)[lane] = 0u;

    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        const int i = ta[lane];
        myi = i;
        if (i >= 0) { my0 = __ldg(row + i); my1 = __ldg(row + i + 1); }
    }
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const float irc = 1.0f / w.rc;

    // 1. Z1b = dSilud * (dHb + xmb Wx) -> zbh, zbl
    uint32_t zbh[4][4], zbl[4][4];
    {
        float m0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ia0 >= 0) {
            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia0 * kCmE + 2 * t4));
            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia0 * kCmE + 8 + 2 * t4));
            m0[0] = a0.x; m0[1] = a0.y; m1[0] = a1.x; m1[1] = a1.y;
        }
        if (ia1 >= 0) {
            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia1 * kCmE + 2 * t4));
            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia1 * kCmE + 8 + 2 * t4));
            m0[2] = a0.x; m0[3] = a0.y; m1[2] = a1.x; m1[3] = a1.y;
        }
        uint32_t xh[4], xl[4];
        frag<PD>(m0, m1, xh, xl);
        const float* sdSrc = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
            float hb[4][4], hbx[4][4];
            zero(hb);
            zero(hbx);
            const size_t pb = (size_t)(4 * jh) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], xh, xl, ldw<PD>(w2.Wx, pb + j * 32));
            fin(hb, hbx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = 4 * jh + j;
                const int h0 = 8 * jj + 2 * t4;
                float2 h2_0 = ia0 >= 0 ? __ldg(reinterpret_cast<const float2*>(b.dHb + (size_t)ia0 * kH + h0)) : make_float2(0.0f, 0.0f);
                float2 h2_1 = ia1 >= 0 ? __ldg(reinterpret_cast<const float2*>(b.dHb + (size_t)ia1 * kH + h0)) : make_float2(0.0f, 0.0f);
                hb[j][0] = (hb[j][0] + h2_0.x) * sdSrc[(jj * 4 + 0) * 32];
                hb[j][1] = (hb[j][1] + h2_0.y) * sdSrc[(jj * 4 + 1) * 32];
                hb[j][2] = (hb[j][2] + h2_1.x) * sdSrc[(jj * 4 + 2) * 32];
                hb[j][3] = (hb[j][3] + h2_1.y) * sdSrc[(jj * 4 + 3) * 32];
            }
            frag<PD>(hb[0], hb[1], zbh[2 * jh], zbl[2 * jh]);
            frag<PD>(hb[2], hb[3], zbh[2 * jh + 1], zbl[2 * jh + 1]);
        }
    }

    // 2. Load swizzled G, dFeat, dF0 from global, then run L1 dense reverse -> dG
    {
        constexpr int N4 = Sh::G_H / 8;
        uint4* dstH = reinterpret_cast<uint4*>(sGh);
        const uint4* srcH = reinterpret_cast<const uint4*>(b.dGh + (size_t)tile * Sh::G_H);
        for (int q = lane; q < N4; q += 32) dstH[q] = srcH[q];
        if constexpr (PD >= 2) {
            uint4* dstL = reinterpret_cast<uint4*>(sGl);
            const uint4* srcL = reinterpret_cast<const uint4*>(b.dGl + (size_t)tile * Sh::G_H);
            for (int q = lane; q < N4; q += 32) dstL[q] = srcL[q];
        }
        const float* ft = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < DT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) slot[(j * 4 + e) * 32 + lane] = ft[(j * 4 + e) * 32];
    }
    const float* fsrc = b.dF0 + (size_t)tile * 4 * 32 + lane;
    const float F0 = fsrc[0], F1a = fsrc[32], F1 = fsrc[64], F1b = fsrc[96];
    __syncwarp();

    float qa, qbb;
    {
        float fb0 = 0.0f, fb1 = 0.0f;
#pragma unroll
        for (int jb = 0; jb < DT; jb += 4) {
            float xb[4][4], xbx[4][4];
            zero(xb);
            zero(xbx);
#pragma unroll
            for (int ks = 0; ks < kH / 16; ++ks) {
                const size_t pb = ((size_t)ks * DT + jb) * 32 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (jb + j < DT) mma_w<PD>(xb[j], xbx[j], zbh[ks], zbl[ks], ldw<PD>(w.W1, pb + j * 32));
            }
            fin(xb, xbx);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (jb + j < DT) {
                    const int jj = jb + j;
                    const float ka = jj < CT ? 1.0f : 2.0f * F0, kb = jj < CT ? 1.0f : 2.0f * F1;
                    const float* fs = slot + (jj * 4) * 32 + lane;
                    fb0 += ka * (fs[0] * xb[j][0] + fs[32] * xb[j][1]);
                    fb1 += kb * (fs[64] * xb[j][2] + fs[96] * xb[j][3]);
                    const float ma = jj < CT ? F0 : F0 * F0, mb = jj < CT ? F1 : F1 * F1;
                    slot[(jj * 4 + 0) * 32 + lane] = xb[j][0] * ma;
                    slot[(jj * 4 + 1) * 32 + lane] = xb[j][1] * ma;
                    slot[(jj * 4 + 2) * 32 + lane] = xb[j][2] * mb;
                    slot[(jj * 4 + 3) * 32 + lane] = xb[j][3] * mb;
                }
        }
        fb0 += __shfl_xor_sync(FULL, fb0, 1); fb0 += __shfl_xor_sync(FULL, fb0, 2);
        fb1 += __shfl_xor_sync(FULL, fb1, 1); fb1 += __shfl_xor_sync(FULL, fb1, 2);
        // Add B2-E's softnorm derivative contribution (sum_{l>=1, m} <Q2b_lm, Q2_raw_lm>)
        if (ia0 >= 0) fb0 += __ldg(b.dFb2 + ia0);
        if (ia1 >= 0) fb1 += __ldg(b.dFb2 + ia1);
        const float DA = (float)(NLM * kC);
        qa = w.softnorm ? 2.0f * F1a * fb0 / DA : 0.0f;
        qbb = w.softnorm ? 2.0f * F1b * fb1 / DA : 0.0f;
    }

    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);
    auto load_A = [&](int lm, float (&A)[CT][4]) {
        float Ax[CT][4];
        zero(A);
        zero(Ax);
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
        zero(P);
        zero(Px);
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
#pragma unroll
    for (int lm = 0; lm < NLM; ++lm) {
        const int l = l_of<float>(lm);
        float A[CT][4], Ab[CT][4];
        load_A(lm, A);
        if (l == 0) {
#pragma unroll
            for (int j = 0; j < CT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) Ab[j][e] = slot[(j * 4 + e) * 32 + lane];
        } else {
            float P[4][4], PB[4][4];
            load_PQ(l, A, P);
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float xd = slot[((CT + 2 * (l - 1) + j) * 4 + e) * 32 + lane];
                    PB[j][e] = xd * P[j + 2][e];
                    PB[j + 2][e] = xd * P[j][e];
                }
            float abx[CT][4];
            zero(Ab);
            zero(abx);
#pragma unroll
            for (int ks = 0; ks < kNP / 16; ++ks) {
                uint32_t ah[4], al[4];
                frag<PD>(PB[2 * ks], PB[2 * ks + 1], ah, al);
                const size_t pb = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], ah, al, ldw<PD>(w.Wp[l], pb + j * 32));
            }
            // Add B2-E's Ahb contribution: + F * (Q2b_lm @ V2_l)
            {
                const int idx = lm - 1;
                float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (ia0 >= 0) {
                    const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dQ2b + ((size_t)ia0 * (NLM - 1) + idx) * kK2e + 2 * t4));
                    const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dQ2b + ((size_t)ia0 * (NLM - 1) + idx) * kK2e + 8 + 2 * t4));
                    q0[0] = F0 * a0.x; q0[1] = F0 * a0.y; q1[0] = F0 * a1.x; q1[1] = F0 * a1.y;
                }
                if (ia1 >= 0) {
                    const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dQ2b + ((size_t)ia1 * (NLM - 1) + idx) * kK2e + 2 * t4));
                    const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dQ2b + ((size_t)ia1 * (NLM - 1) + idx) * kK2e + 8 + 2 * t4));
                    q0[2] = F1 * a0.x; q0[3] = F1 * a0.y; q1[2] = F1 * a1.x; q1[3] = F1 * a1.y;
                }
                uint32_t qh[4], ql[4];
                frag<PD>(q0, q1, qh, ql);
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], qh, ql, ldw<PD>(w2.V2[l], (size_t)j * 32 + lane));
            }
            fin(Ab, abx);
        }
#pragma unroll
        for (int j = 0; j < CT; ++j) {
            Ab[j][0] += qa * A[j][0]; Ab[j][1] += qa * A[j][1];
            Ab[j][2] += qbb * A[j][2]; Ab[j][3] += qbb * A[j][3];
        }
        float gb[NTS][4], gbx[NTS][4];
        zero(gb);
        zero(gbx);
#pragma unroll
        for (int ks = 0; ks < kC / 16; ++ks) {
            uint32_t ah[4], al[4];
            frag<PD>(Ab[2 * ks], Ab[2 * ks + 1], ah, al);
            const size_t pb = ((size_t)(zt * (kC / 16) + ks) * NTS) * 32 + lane;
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
    __syncwarp();

    // 3. Pure L1 edge backward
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
            r.s = (int)(meta & 7u);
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
            GeoTc geo;
            const int s = lane < ne ? cur.s : -1;
            {
                float Y[16], phi[kMaxNB];
#pragma unroll
                for (int q = 0; q < 16; ++q) Y[q] = 0.0f;
#pragma unroll
                for (int q = 0; q < kMaxNB; ++q) phi[q] = 0.0f;
                if (lane < ne) edge_geo_tc<L>(cur.x, cur.y, cur.z, irc, w.warp, geo, Y, phi);
                stage_edge<L, S, PE>(st, lane, Y, phi, s);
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
                fin(T1, T1x);
                fin(T2, T2x);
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
            if (lane < ne) {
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
                const int c2 = 16 + 8 * s;
#pragma unroll
                for (int q = 0; q < kNB / 4; ++q) {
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
            ca = na; cc = nc; ce = nce; cur = nxt;
        }
    }
}

}  // namespace tc
}  // namespace loupt
