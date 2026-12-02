#pragma once
// Loup-T: fused tensor-core two-layer pass for B2-V (direct 3D vector + dipole-tensor messages, zero Y_lm in Layer 2).
// Fixed shapes: nb 8, C 32, K2 16, K3 0, H 64, Cm 16, Cv in {4, 8}, H2 32, lmax 1..3, S 1..4.
//
// Four kernels per force pass:
//   kt_b2v_k1:  L1 edges -> G (saved swizzled) + L1 dense fwd -> E1, dSilud, dHhh/dHhl, xm, vs, vr
//   kt_b2v_k2:  pre-contracted scalar + dipole-tensor edge gather (register-only, 0 DRAM for G2/Gv) + 5 O(3) invariants
//               + Head 2 TC fwd/bwd -> E += E2, dHb, dMbS, dVb (mb_d, vd1b, vd2b), dVrb
//   kt_b2v_k2b: high-occupancy fused xmb + vsb gather + L2 scalar & dipole-tensor forces (4 edges/iter, 8 lanes/edge)
//   kt_b2v_k3:  Hb += xmb Wx + L1 dense rev (incl. vsb Wvs + vrb Wvr into Ahb[1] & softnorm) -> dG + pure L1 edges bwd

#include "loupt_tc_b2s.cuh"

namespace loupt {
namespace tc {

struct TcW2v {
    TcW l1;
    float rc2;            // Layer 2 cutoff (rc >= l1.rc = rc1)
    const void* WxT;      // [H][16]
    const void* Wx;       // [16][64]
    const void* WvT;      // [32][2*CV] = [Wvs^T | Wvr^T] (padded to 16 cols when CV=4 -> 2 n-tiles)
    const void* Wv;       // [2*CV][32] = [Wvs; Wvr]
    const void* W3T;      // [W][32]  where W = 64 + 16 + 6*CV (104 for CV=4 -> pad 112; 128 for CV=8)
    const void* W3;       // [32][W]
    const float* bx;      // [S * 16]
    const float* W2;      // [8 * 16]
    const float* Wvd;     // [8 * CV]
    const float* Wvt;     // [8 * CV]
    const float* Wvl;     // [8 * CV]
    const float* Wvg;     // [8 * CV]
    const float* alpha2;  // [S * 32]
    const float* u2;      // [S * 32]
    // Optional P-block (PR > 0, L == 2):
    const void* WpiT[3];  // [32][2*PR]
    const void* Wpi[3];   // [2*PR][32]
    const void* WpoT[3];  // [nout_l*PR][32], nout = {3, 2, 3}
    const void* Wpo[3];   // [32][nout_l*PR]
    const void* WlinPT[3];  // [32][32] = (I + Wlin_l)^T
    const void* WlinP[3];   // [32][32] = (I + Wlin_l)
};

template <int CV>
__host__ __device__ constexpr int b2v_send_stride() {
    return CV == 4 ? 32 : 40;
}
template <int CV>
__host__ __device__ constexpr int b2v_recv_stride() {
    return CV == 4 ? 48 : 72;
}
template <int L, int S, int NB, int PR>
__host__ __device__ constexpr int b2v_per_warp_h() {
    using Sh = TcShape<L, S, NB>;
    return Sh::PER_WARP_H;
}

struct TcB2vBufs {
    __half* dGh;     // [ntile * G_H]
    __half* dGl;     // [ntile * G_H]
    float* dFeat;    // [ntile * DT * 4 * 32]
    float* dF0;      // [ntile * 4 * 32]
    float* dSilud;   // [ntile * 8 * 4 * 32]
    uint32_t* dHhh;  // [ntile * 4 * 4 * 32]
    uint32_t* dHhl;  // [ntile * 4 * 4 * 32]
    float* dHb;      // [ntile * 8 * 4 * 32]
    __half* dSend;   // [N * SSTR] FP16: [0..15] xm, [16 + m*CV + k] vs[m][k] (64B/80B per atom!)
    __half* dRecvB;  // [N * RSTR] FP16: [0..15] mb_s, [16 + slot*CV + k] vb[slot][k] (96B/144B per atom!)
    float* dXmb;     // [N * 16]
    float* dVr;      // [N * 3 * CV]
    float* dVsb;     // [N * 3 * CV]
    float* dVrb;     // [N * 3 * CV]
    // Optional P-block (PR > 0, L == 2): high-occupancy per-tile staging (dPu reused in-place for pub)
    float* dPu;      // [ntile * 9 * 16 * 2 * PR]
    float* dPb;      // [ntile * 24 * 16 * PR]
    float* dAp;      // [ntile * 9 * 16 * 32]
};

// ========================================================================= Kernel 1: L1 forward (+ optional smem P1) + xm + vs + vr
template <int L, int S, int NW, int PE, int PD, int CV, int NB = 8, int PR = 0>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2v_k1(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, float* __restrict__ Eml, TcB2vBufs b) {
    using Sh = TcShape<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, DK = DT / 2, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr int PWH = b2v_per_warp_h<L, S, NB, PR>();
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * PWH;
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
            zero(G); zero(Gx);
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
                    if (lane < ne) edge_basis<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, Y, phi);
                    stage_edge<L, S, PE, NB>(st, lane, Y, phi, lane < ne ? cur.s : -1);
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

    // dense forward + vs/vr projection from l=1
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
    constexpr int NVT = (2 * CV) / 8;  // 1 for CV=4, 2 for CV=8
    constexpr int SSTR = b2v_send_stride<CV>();
    static_assert(3 * NVT * 4 * 32 * 4 <= Sh::STG_H * 2, "vraw staging fits in st.b");
    float* sVraw = reinterpret_cast<float*>(st.b);
    if constexpr (PR == 0) {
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
                if (l == 1) {
                    const int m = lm - 1;
                    float vr_t[NVT][4], vx[NVT][4];
                    zero(vr_t); zero(vx);
#pragma unroll
                    for (int ks = 0; ks < kC / 16; ++ks) {
                        uint32_t ah[4], al[4];
                        frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
                        const size_t pb = (size_t)ks * NVT * 32 + lane;
#pragma unroll
                        for (int j = 0; j < NVT; ++j) mma_w<PD>(vr_t[j], vx[j], ah, al, ldw<PD>(w2.WvT, pb + j * 32));
                    }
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
        const float DA = (float)(NLM * kC);
        if (w.softnorm) {
            float f2;
            sn_F<float>(q0 / DA, w.c0, w.K, F0, F1a, f2);
            sn_F<float>(q1 / DA, w.c0, w.K, F1, F1b, f2);
        }
        float* fdst = b.dF0 + (size_t)tile * 4 * 32 + lane;
        fdst[0] = F0; fdst[32] = F1a; fdst[64] = F1; fdst[96] = F1b;
        // Write softnormed vs (into dSend) and vr (into dVr)
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            if constexpr (CV == 8) {
                const float s00 = sVraw[((m * 2 + 0) * 4 + 0) * 32 + lane];
                const float s01 = sVraw[((m * 2 + 0) * 4 + 1) * 32 + lane];
                const float s02 = sVraw[((m * 2 + 0) * 4 + 2) * 32 + lane];
                const float s03 = sVraw[((m * 2 + 0) * 4 + 3) * 32 + lane];
                const float r00 = sVraw[((m * 2 + 1) * 4 + 0) * 32 + lane];
                const float r01 = sVraw[((m * 2 + 1) * 4 + 1) * 32 + lane];
                const float r02 = sVraw[((m * 2 + 1) * 4 + 2) * 32 + lane];
                const float r03 = sVraw[((m * 2 + 1) * 4 + 3) * 32 + lane];
                if (ia0 >= 0) {
                    *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * 8 + 2 * t4) = __float22half2_rn(make_float2(s00 * F0, s01 * F0));
                    *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 8 + 2 * t4) = make_float2(r00 * F0, r01 * F0);
                }
                if (ia1 >= 0) {
                    *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * 8 + 2 * t4) = __float22half2_rn(make_float2(s02 * F1, s03 * F1));
                    *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 8 + 2 * t4) = make_float2(r02 * F1, r03 * F1);
                }
            } else {  // CV == 4: cols 0..3 = vs (t4 < 2), cols 4..7 = vr (t4 >= 2)
                const float v00 = sVraw[(m * 4 + 0) * 32 + lane];
                const float v01 = sVraw[(m * 4 + 1) * 32 + lane];
                const float v02 = sVraw[(m * 4 + 2) * 32 + lane];
                const float v03 = sVraw[(m * 4 + 3) * 32 + lane];
                if (t4 < 2) {
                    if (ia0 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * 4 + 2 * t4) = __float22half2_rn(make_float2(v00 * F0, v01 * F0));
                    if (ia1 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * 4 + 2 * t4) = __float22half2_rn(make_float2(v02 * F1, v03 * F1));
                } else {
                    if (ia0 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)) = make_float2(v00 * F0, v01 * F0);
                    if (ia1 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)) = make_float2(v02 * F1, v03 * F1);
                }
            }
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
    } else {
        // Post-softnorm P-block fused path (PR = 16, L == 2): high-occupancy dPu/dPb/dAp staging
        static_assert(L == 2 && PR == 16, "B2-V P1 supports L==2, PR==16");
        constexpr int NPU_T = (2 * PR) / 8;  // 4
        float* pu = b.dPu + (size_t)tile * 9 * 16 * (2 * PR);
        float* pb = b.dPb + (size_t)tile * 24 * 16 * PR;
        float* ap = b.dAp + (size_t)tile * 9 * 16 * 32;
        float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float A[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                q0 += A[j][0] * A[j][0] + A[j][1] * A[j][1];
                q1 += A[j][2] * A[j][2] + A[j][3] * A[j][3];
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4)) = make_float2(A[j][0], A[j][1]);
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(A[j][2], A[j][3]);
            }
            float U[NPU_T][4], Ux[NPU_T][4];
            zero(U); zero(Ux);
#pragma unroll
            for (int ks = 0; ks < kC / 16; ++ks) {
                uint32_t ah[4], al[4];
                frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
                const size_t pbi = (size_t)ks * NPU_T * 32 + lane;
#pragma unroll
                for (int j = 0; j < NPU_T; ++j) mma_w<PD>(U[j], Ux[j], ah, al, ldw<PD>(w2.WpiT[l], pbi + j * 32));
            }
            fin(U, Ux);
#pragma unroll
            for (int j = 0; j < NPU_T; ++j) {
                const int c = 8 * j + 2 * t4;
                *reinterpret_cast<float2*>(pu + p1_pu_o<PR>(lm, g8, c)) = make_float2(U[j][0], U[j][1]);
                *reinterpret_cast<float2*>(pu + p1_pu_o<PR>(lm, g8 + 8, c)) = make_float2(U[j][2], U[j][3]);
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
        for (int lm = 0; lm < 9; ++lm) {
            for (int c = 2 * t4; c < 2 * PR; c += 8) {
                float2 v0 = *reinterpret_cast<float2*>(pu + p1_pu_o<PR>(lm, g8, c));
                float2 v1 = *reinterpret_cast<float2*>(pu + p1_pu_o<PR>(lm, g8 + 8, c));
                *reinterpret_cast<float2*>(pu + p1_pu_o<PR>(lm, g8, c)) = make_float2(v0.x * F0, v0.y * F0);
                *reinterpret_cast<float2*>(pu + p1_pu_o<PR>(lm, g8 + 8, c)) = make_float2(v1.x * F1, v1.y * F1);
            }
        }
        __syncwarp();
        for (int idx = lane; idx < 16 * PR; idx += 32) eval_p1_one<PR>(pu, pb, idx / PR, idx % PR);
        __syncwarp();
        float feat[DT][4];
        zero(feat);
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            const int nout = (l == 1) ? 2 : 3;
            const int nks = (nout * PR) / 16;
            float Ah[CT][4], Ap[CT][4], Apx[CT][4];
            zero(Ap); zero(Apx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 r0 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4));
                const float2 r1 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ah[j][0] = r0.x * F0; Ah[j][1] = r0.y * F0; Ah[j][2] = r1.x * F1; Ah[j][3] = r1.y * F1;
            }
#pragma unroll
            for (int ks = 0; ks < kC / 16; ++ks) {
                uint32_t ah[4], al[4];
                frag<PD>(Ah[2 * ks], Ah[2 * ks + 1], ah, al);
                const size_t pbl = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ap[j], Apx[j], ah, al, ldw<PD>(w2.WlinPT[l], pbl + j * 32));
            }
            for (int ks = 0; ks < nks; ++ks) {
                const int c0 = 16 * ks + 2 * t4;
                const float2 a0 = *reinterpret_cast<const float2*>(pb + p1_pb_o<PR>(lm, g8, c0));
                const float2 a1 = *reinterpret_cast<const float2*>(pb + p1_pb_o<PR>(lm, g8 + 8, c0));
                const float2 b0 = *reinterpret_cast<const float2*>(pb + p1_pb_o<PR>(lm, g8, c0 + 8));
                const float2 b1 = *reinterpret_cast<const float2*>(pb + p1_pb_o<PR>(lm, g8 + 8, c0 + 8));
                float p0[4] = {a0.x, a0.y, a1.x, a1.y}, p1[4] = {b0.x, b0.y, b1.x, b1.y};
                uint32_t ah[4], al[4];
                frag<PD>(p0, p1, ah, al);
                const size_t pbo = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ap[j], Apx[j], ah, al, ldw<PD>(w2.WpoT[l], pbo + j * 32));
            }
            fin(Ap, Apx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4)) = make_float2(Ap[j][0], Ap[j][1]);
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(Ap[j][2], Ap[j][3]);
            }
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < CT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) feat[j][e] = Ap[j][e];
            } else {
                float P[4][4];
                load_PQ(l, Ap, P);
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) feat[CT + 2 * (l - 1) + j][e] += P[j][e] * P[j + 2][e];
                if (l == 1) {
                    const int m = lm - 1;
                    float vr_t[NVT][4], vx[NVT][4];
                    zero(vr_t); zero(vx);
#pragma unroll
                    for (int ks = 0; ks < kC / 16; ++ks) {
                        uint32_t ah[4], al[4];
                        frag<PD>(Ap[2 * ks], Ap[2 * ks + 1], ah, al);
                        const size_t pbv = (size_t)ks * NVT * 32 + lane;
#pragma unroll
                        for (int j = 0; j < NVT; ++j) mma_w<PD>(vr_t[j], vx[j], ah, al, ldw<PD>(w2.WvT, pbv + j * 32));
                    }
                    fin(vr_t, vx);
                    if constexpr (CV == 8) {
                        if (ia0 >= 0) {
                            *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * 8 + 2 * t4) = __float22half2_rn(make_float2(vr_t[0][0], vr_t[0][1]));
                            *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 8 + 2 * t4) = make_float2(vr_t[1][0], vr_t[1][1]);
                        }
                        if (ia1 >= 0) {
                            *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * 8 + 2 * t4) = __float22half2_rn(make_float2(vr_t[0][2], vr_t[0][3]));
                            *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 8 + 2 * t4) = make_float2(vr_t[1][2], vr_t[1][3]);
                        }
                    } else {
                        if (t4 < 2) {
                            if (ia0 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * 4 + 2 * t4) = __float22half2_rn(make_float2(vr_t[0][0], vr_t[0][1]));
                            if (ia1 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * 4 + 2 * t4) = __float22half2_rn(make_float2(vr_t[0][2], vr_t[0][3]));
                        } else {
                            if (ia0 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)) = make_float2(vr_t[0][0], vr_t[0][1]);
                            if (ia1 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)) = make_float2(vr_t[0][2], vr_t[0][3]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) {
            frag<PD>(feat[2 * ks], feat[2 * ks + 1], xnh[ks], xnl[ks]);
        }
    }

    // MLP1 forward -> E1, dSilud, dHhh/dHhl, and xm
    {
        const float* alp = w.alpha + zt * kH;
        const float* uu = w.u + zt * kH;
        float* sd = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
        uint32_t* hhDst = b.dHhh + (size_t)tile * 4 * 4 * 32 + lane;
        uint32_t* hlDst = b.dHhl + (size_t)tile * 4 * 4 * 32 + lane;
        float e0 = 0.0f, e1 = 0.0f;
        float xm[2][4], xmx[2][4];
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
                const int ks_x = 2 * jh + k;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    hhDst[(ks_x * 4 + e) * 32] = hh[e];
                    if constexpr (PD >= 2) hlDst[(ks_x * 4 + e) * 32] = hl[e];
                }
                const size_t pbx = (size_t)ks_x * 2 * 32 + lane;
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
        const float* bx = w2.bx + zt * kCm;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 8 * j + 2 * t4;
            const float b0 = __ldg(bx + c), b1 = __ldg(bx + c + 1);
            if (ia0 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + c) = __float22half2_rn(make_float2(xm[j][0] + b0, xm[j][1] + b1));
            if (ia1 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + c) = __float22half2_rn(make_float2(xm[j][2] + b0, xm[j][3] + b1));
        }
    }
}

// ========================================================================= Kernel 2: B2-V 32-edge radial staging + Head 2 TC fwd/bwd
// 4 warps/block (128 threads), 1 warp per 16-atom tile.
template <int PD, int CV, int NB = 8>
__global__ void __launch_bounds__(128) kt_b2v_k2(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, const float* __restrict__ sw,
    float* __restrict__ Eml, TcB2vBufs b) {
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int SSTR = b2v_send_stride<CV>();
    constexpr int RSTR = b2v_recv_stride<CV>();
    constexpr int D2F = kCm + 6 * CV;             // 40 (CV=4) or 64 (CV=8)
    constexpr int D2P = (D2F + 15) / 16 * 16;     // 48 (CV=4) or 64 (CV=8)
    constexpr int K2S = D2P / 16;                 // 3 (CV=4) or 4 (CV=8)
    constexpr int W3T_N = 4 + K2S;                // 7 (CV=4 -> 112 cols) or 8 (CV=8 -> 128 cols)
    constexpr int W3_NT = W3T_N * 2;              // 14 or 16 n-tiles of 8 cols

    __shared__ float sW2[NB * kCm];
    __shared__ float sWvd[NB * CV], sWvt[NB * CV], sWvl[NB * CV], sWvg[NB * CV];
    __shared__ float sM[4][16][D2P];
    __shared__ float sD1[4][16][3][CV];
    __shared__ float sD2[4][16][3][CV];
    __shared__ int sJ[4][32];
    __shared__ float sUx[4][32], sUy[4][32], sUz[4][32];
    __shared__ float sPhi[4][NB][32];

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (tid < NB * kCm) sW2[tid] = w2.W2[tid];
    if (tid < NB * CV) {
        sWvd[tid] = w2.Wvd[tid]; sWvt[tid] = w2.Wvt[tid];
        sWvl[tid] = w2.Wvl[tid]; sWvg[tid] = w2.Wvg[tid];
    }
    __syncthreads();

    const int tile = blockIdx.x * 4 + wid;
    if (tile >= ntile) return;
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    const int g8 = lane >> 2, t4 = lane & 3;
    const float irc = 1.0f / w2.rc2, warp = w2.l1.warp;

    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        myi = ta[lane];
        if (myi >= 0) { my0 = __ldg(row + myi); my1 = __ldg(row + myi + 1); }
    }

    // 1. 32-edge parallel radial staging + pre-contracted scalar & dipole-tensor gather for each atom a = 0..15
    // Register-cache radial weights per lane (eliminates 24-48 smem reads per edge!)
    float rw0[NB], rw1[NB], rw2[NB], rw3[NB], rwd[NB], rwt[NB], rwl[NB], rwg[NB];
    if constexpr (CV == 8) {
        const int k8 = lane & 7;
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            rw0[n] = sW2[n * kCm + 2 * k8]; rw1[n] = sW2[n * kCm + 2 * k8 + 1];
            const int nk = n * 8 + k8;
            rwd[n] = sWvd[nk]; rwt[n] = sWvt[nk]; rwl[n] = sWvl[nk]; rwg[n] = sWvg[nk];
        }
    } else {
        const int k4 = lane & 3;
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            const int woff = n * kCm + 4 * k4;
            rw0[n] = sW2[woff + 0]; rw1[n] = sW2[woff + 1]; rw2[n] = sW2[woff + 2]; rw3[n] = sW2[woff + 3];
            const int nk = n * 4 + k4;
            rwd[n] = sWvd[nk]; rwt[n] = sWvt[nk]; rwl[n] = sWvl[nk]; rwg[n] = sWvg[nk];
        }
    }
    for (int a = 0; a < 16; ++a) {
        const int ia = __shfl_sync(FULL, myi, a);
        const int e0 = __shfl_sync(FULL, my0, a), e1 = __shfl_sync(FULL, my1, a);
        if constexpr (CV == 8) {
            const int g4 = lane >> 3, k8 = lane & 7;  // 4 edges/iter x 8 lanes/edge
            float ms0 = 0.0f, ms1 = 0.0f, md = 0.0f;
            float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f;
            float d2_0 = 0.0f, d2_1 = 0.0f, d2_2 = 0.0f;
            if (ia >= 0) {
                for (int c = e0; c < e1; c += 32) {
                    const int ne = min(32, e1 - c);
                    if (lane < ne) {
                        const float4 v = __ldg(vec4 + c + lane);
                        sJ[wid][lane] = (int)(__float_as_uint(v.w) >> 3);
                        const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
                        const float ir = fast_rsqrt(r2), r = r2 * ir;
                        sUx[wid][lane] = v.x * ir;
                        sUy[wid][lane] = v.y * ir;
                        sUz[wid][lane] = v.z * ir;
                        float phi[kMaxNB];
                        radial_val_tc<NB>(r, irc, warp, phi);
#pragma unroll
                        for (int n = 0; n < NB; ++n) sPhi[wid][n][lane] = phi[n];
                    }
                    __syncwarp();
                    for (int q = 0; q < ne; q += 4) {
                        const int qe = q + g4;
                        if (qe < ne) {
                            const int j = sJ[wid][qe];
                            const float u0 = sUx[wid][qe], u1 = sUy[wid][qe], u2 = sUz[wid][qe];
                            const __half* sj = b.dSend + (size_t)j * SSTR;
                            const float2 xm2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sj + 2 * k8)));
                            const float xjk = __half2float(__ldg(sj + k8));
                            const float v0 = __half2float(__ldg(sj + 16 + k8));
                            const float v1 = __half2float(__ldg(sj + 24 + k8));
                            const float v2 = __half2float(__ldg(sj + 32 + k8));
                            float gs0 = 0.0f, gs1 = 0.0f, gd = 0.0f, gt = 0.0f, gl = 0.0f, gg = 0.0f;
#pragma unroll
                            for (int n = 0; n < NB; ++n) {
                                const float pn = sPhi[wid][n][qe];
                                gs0 += rw0[n] * pn;
                                gs1 += rw1[n] * pn;
                                gd += rwd[n] * pn;
                                gt += rwt[n] * pn;
                                gl += rwl[n] * pn;
                                gg += rwg[n] * pn;
                            }
                            ms0 += gs0 * xm2.x;
                            ms1 += gs1 * xm2.y;
                            const float vu = v0 * u0 + v1 * u1 + v2 * u2;
                            const float gl_vu = gl * vu;
                            const float gg_x = gg * xjk;
                            md += gd * vu;
                            d1_0 += gt * v0 + gl_vu * u0;
                            d1_1 += gt * v1 + gl_vu * u1;
                            d1_2 += gt * v2 + gl_vu * u2;
                            d2_0 += gg_x * u0;
                            d2_1 += gg_x * u1;
                            d2_2 += gg_x * u2;
                        }
                    }
                    __syncwarp();
                }
            }
            auto red4 = [](float x) {
                x += __shfl_xor_sync(FULL, x, 16);
                x += __shfl_xor_sync(FULL, x, 8);
                return x;
            };
            ms0 = red4(ms0); ms1 = red4(ms1); md = red4(md);
            d1_0 = red4(d1_0); d1_1 = red4(d1_1); d1_2 = red4(d1_2);
            d2_0 = red4(d2_0); d2_1 = red4(d2_1); d2_2 = red4(d2_2);
            if (g4 == 0) {
                sM[wid][a][2 * k8] = ms0;
                sM[wid][a][2 * k8 + 1] = ms1;
                sD1[wid][a][0][k8] = d1_0; sD1[wid][a][1][k8] = d1_1; sD1[wid][a][2][k8] = d1_2;
                sD2[wid][a][0][k8] = d2_0; sD2[wid][a][1][k8] = d2_1; sD2[wid][a][2][k8] = d2_2;
                float vr0 = 0.0f, vr1 = 0.0f, vr2 = 0.0f;
                if (ia >= 0) {
                    vr0 = __ldg(b.dVr + ((size_t)ia * 3 + 0) * 8 + k8);
                    vr1 = __ldg(b.dVr + ((size_t)ia * 3 + 1) * 8 + k8);
                    vr2 = __ldg(b.dVr + ((size_t)ia * 3 + 2) * 8 + k8);
                }
                sM[wid][a][kCm + k8] = md;
                sM[wid][a][kCm + 8 + k8] = vr0 * d1_0 + vr1 * d1_1 + vr2 * d1_2;
                sM[wid][a][kCm + 16 + k8] = vr0 * d2_0 + vr1 * d2_1 + vr2 * d2_2;
                sM[wid][a][kCm + 24 + k8] = d1_0 * d1_0 + d1_1 * d1_1 + d1_2 * d1_2;
                sM[wid][a][kCm + 32 + k8] = d2_0 * d2_0 + d2_1 * d2_1 + d2_2 * d2_2;
                sM[wid][a][kCm + 40 + k8] = d1_0 * d2_0 + d1_1 * d2_1 + d1_2 * d2_2;
            }
        } else {  // CV == 4: 8 edges/iter x 4 lanes/edge (100% lane utilization)
            const int g8e = lane >> 2, k4 = lane & 3;
            float ms0 = 0.0f, ms1 = 0.0f, ms2 = 0.0f, ms3 = 0.0f, md = 0.0f;
            float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f;
            float d2_0 = 0.0f, d2_1 = 0.0f, d2_2 = 0.0f;
            if (ia >= 0) {
                for (int c = e0; c < e1; c += 32) {
                    const int ne = min(32, e1 - c);
                    if (lane < ne) {
                        const float4 v = __ldg(vec4 + c + lane);
                        sJ[wid][lane] = (int)(__float_as_uint(v.w) >> 3);
                        const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
                        const float ir = fast_rsqrt(r2), r = r2 * ir;
                        sUx[wid][lane] = v.x * ir;
                        sUy[wid][lane] = v.y * ir;
                        sUz[wid][lane] = v.z * ir;
                        float phi[kMaxNB];
                        radial_val_tc<NB>(r, irc, warp, phi);
#pragma unroll
                        for (int n = 0; n < NB; ++n) sPhi[wid][n][lane] = phi[n];
                    }
                    __syncwarp();
                    for (int q = 0; q < ne; q += 8) {
                        const int qe = q + g8e;
                        if (qe < ne) {
                            const int j = sJ[wid][qe];
                            const float u0 = sUx[wid][qe], u1 = sUy[wid][qe], u2 = sUz[wid][qe];
                            const __half* sj = b.dSend + (size_t)j * SSTR;
                            const uint2 xm_u = __ldg(reinterpret_cast<const uint2*>(sj + 4 * k4));
                            const float2 xm_a = __half22float2(*reinterpret_cast<const __half2*>(&xm_u.x));
                            const float2 xm_b = __half22float2(*reinterpret_cast<const __half2*>(&xm_u.y));
                            const float xjk = __half2float(__ldg(sj + k4));
                            const float v0 = __half2float(__ldg(sj + 16 + k4));
                            const float v1 = __half2float(__ldg(sj + 20 + k4));
                            const float v2 = __half2float(__ldg(sj + 24 + k4));
                            float gs0 = 0.0f, gs1 = 0.0f, gs2 = 0.0f, gs3 = 0.0f;
                            float gd = 0.0f, gt = 0.0f, gl = 0.0f, gg = 0.0f;
#pragma unroll
                            for (int n = 0; n < NB; ++n) {
                                const float pn = sPhi[wid][n][qe];
                                gs0 += rw0[n] * pn;
                                gs1 += rw1[n] * pn;
                                gs2 += rw2[n] * pn;
                                gs3 += rw3[n] * pn;
                                gd += rwd[n] * pn;
                                gt += rwt[n] * pn;
                                gl += rwl[n] * pn;
                                gg += rwg[n] * pn;
                            }
                            ms0 += gs0 * xm_a.x; ms1 += gs1 * xm_a.y;
                            ms2 += gs2 * xm_b.x; ms3 += gs3 * xm_b.y;
                            const float vu = v0 * u0 + v1 * u1 + v2 * u2;
                            const float gl_vu = gl * vu;
                            const float gg_x = gg * xjk;
                            md += gd * vu;
                            d1_0 += gt * v0 + gl_vu * u0;
                            d1_1 += gt * v1 + gl_vu * u1;
                            d1_2 += gt * v2 + gl_vu * u2;
                            d2_0 += gg_x * u0;
                            d2_1 += gg_x * u1;
                            d2_2 += gg_x * u2;
                        }
                    }
                    __syncwarp();
                }
            }
            auto red8 = [](float x) {
                x += __shfl_xor_sync(FULL, x, 16);
                x += __shfl_xor_sync(FULL, x, 8);
                x += __shfl_xor_sync(FULL, x, 4);
                return x;
            };
            ms0 = red8(ms0); ms1 = red8(ms1); ms2 = red8(ms2); ms3 = red8(ms3); md = red8(md);
            d1_0 = red8(d1_0); d1_1 = red8(d1_1); d1_2 = red8(d1_2);
            d2_0 = red8(d2_0); d2_1 = red8(d2_1); d2_2 = red8(d2_2);
            if (g8e == 0) {
                sM[wid][a][4 * k4 + 0] = ms0; sM[wid][a][4 * k4 + 1] = ms1;
                sM[wid][a][4 * k4 + 2] = ms2; sM[wid][a][4 * k4 + 3] = ms3;
                sD1[wid][a][0][k4] = d1_0; sD1[wid][a][1][k4] = d1_1; sD1[wid][a][2][k4] = d1_2;
                sD2[wid][a][0][k4] = d2_0; sD2[wid][a][1][k4] = d2_1; sD2[wid][a][2][k4] = d2_2;
                float vr0 = 0.0f, vr1 = 0.0f, vr2 = 0.0f;
                if (ia >= 0) {
                    vr0 = __ldg(b.dVr + ((size_t)ia * 3 + 0) * 4 + k4);
                    vr1 = __ldg(b.dVr + ((size_t)ia * 3 + 1) * 4 + k4);
                    vr2 = __ldg(b.dVr + ((size_t)ia * 3 + 2) * 4 + k4);
                }
                sM[wid][a][kCm + k4] = md;
                sM[wid][a][kCm + 4 + k4] = vr0 * d1_0 + vr1 * d1_1 + vr2 * d1_2;
                sM[wid][a][kCm + 8 + k4] = vr0 * d2_0 + vr1 * d2_1 + vr2 * d2_2;
                sM[wid][a][kCm + 12 + k4] = d1_0 * d1_0 + d1_1 * d1_1 + d1_2 * d1_2;
                sM[wid][a][kCm + 16 + k4] = d2_0 * d2_0 + d2_1 * d2_1 + d2_2 * d2_2;
                sM[wid][a][kCm + 20 + k4] = d1_0 * d2_0 + d1_1 * d2_1 + d1_2 * d2_2;
                sM[wid][a][D2F + k4] = 0.0f;
                sM[wid][a][D2F + 4 + k4] = 0.0f;
            }
        }
    }
    __syncwarp();

    // 2. Head 2 TC forward: Z2 = [Hh(64) | mvec(D2P)] @ W3T -> silu -> E2, Z2b -> Hb_l2, mb
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const uint32_t* hhSrc = b.dHhh + (size_t)tile * 4 * 4 * 32 + lane;
    const uint32_t* hlSrc = b.dHhl + (size_t)tile * 4 * 4 * 32 + lane;
    float z2[4][4], z2x[4][4];
    zero(z2); zero(z2x);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint32_t ah[4], al[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            ah[e] = hhSrc[(ks * 4 + e) * 32];
            if constexpr (PD >= 2) al[e] = hlSrc[(ks * 4 + e) * 32];
        }
        const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(z2[j], z2x[j], ah, al, ldw<PD>(w2.W3T, pb + j * 32));
    }
#pragma unroll
    for (int ks = 0; ks < K2S; ++ks) {
        const int c0 = 16 * ks + 2 * t4;
        float m0[4] = {sM[wid][g8][c0], sM[wid][g8][c0 + 1], sM[wid][g8 + 8][c0], sM[wid][g8 + 8][c0 + 1]};
        float m1[4] = {sM[wid][g8][c0 + 8], sM[wid][g8][c0 + 9], sM[wid][g8 + 8][c0 + 8], sM[wid][g8 + 8][c0 + 9]};
        uint32_t ah[4], al[4];
        frag<PD>(m0, m1, ah, al);
        const size_t pb = (size_t)(4 + ks) * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(z2[j], z2x[j], ah, al, ldw<PD>(w2.W3T, pb + j * 32));
    }
    fin(z2, z2x);

    const float* al2 = w2.alpha2 + zt * kH2;
    const float* u2 = w2.u2 + zt * kH2;
    const float sw0 = ia0 >= 0 ? __ldg(sw + ia0) : 0.0f;
    const float sw1 = ia1 >= 0 ? __ldg(sw + ia1) : 0.0f;
    const float sc = w2.l1.scale;
    float e0 = 0.0f, e1 = 0.0f;
    float z2b[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int h = 8 * j + 2 * t4 + c;
            const float a2 = __ldg(al2 + h), u2v = __ldg(u2 + h);
            float sa0, da0, sa1, da1;
            silu_fast(z2[j][c] + a2, sa0, da0);
            silu_fast(z2[j][2 + c] + a2, sa1, da1);
            e0 += u2v * sa0; e1 += u2v * sa1;
            z2b[j][c] = sc * sw0 * u2v * da0;
            z2b[j][2 + c] = sc * sw1 * u2v * da1;
        }
    }
    e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
    e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
    if (t4 == 0) {
        if (ia0 >= 0) Eml[ia0] += sc * e0;
        if (ia1 >= 0) Eml[ia1] += sc * e1;
    }

    uint32_t zh[2][4], zl[2][4];
    frag<PD>(z2b[0], z2b[1], zh[0], zl[0]);
    frag<PD>(z2b[2], z2b[3], zh[1], zl[1]);
    // Hb = scale * sw * u1 + Z2b @ W3[:, 0..63]
    const float* u1 = w2.l1.u + zt * kH;
    float* hbDst = b.dHb + (size_t)tile * 8 * 4 * 32 + lane;
#pragma unroll
    for (int jh = 0; jh < 2; ++jh) {
        float hb[4][4], hbx[4][4];
        zero(hb); zero(hbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = ((size_t)ks * W3_NT + 4 * jh) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], zh[ks], zl[ks], ldw<PD>(w2.W3, pb + j * 32));
        }
        fin(hb, hbx);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int jj = 4 * jh + j;
            const int h = 8 * jj + 2 * t4;
            const float u0_ = __ldg(u1 + h), u1_ = __ldg(u1 + h + 1);
            hbDst[(jj * 4 + 0) * 32] = hb[j][0] + sc * sw0 * u0_;
            hbDst[(jj * 4 + 1) * 32] = hb[j][1] + sc * sw0 * u1_;
            hbDst[(jj * 4 + 2) * 32] = hb[j][2] + sc * sw1 * u0_;
            hbDst[(jj * 4 + 3) * 32] = hb[j][3] + sc * sw1 * u1_;
        }
    }
    // mb = Z2b @ W3[:, 64..64+D2P-1] -> store into sM
#pragma unroll
    for (int jb = 0; jb < 2 * K2S; jb += 4) {
        float mb[4][4], mbx[4][4];
        zero(mb); zero(mbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = ((size_t)ks * W3_NT + 8 + jb) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (jb + j < 2 * K2S) mma_w<PD>(mb[j], mbx[j], zh[ks], zl[ks], ldw<PD>(w2.W3, pb + j * 32));
        }
        fin(mb, mbx);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (jb + j < 2 * K2S) {
                const int c = 8 * (jb + j) + 2 * t4;
                sM[wid][g8][c] = mb[j][0]; sM[wid][g8][c + 1] = mb[j][1];
                sM[wid][g8 + 8][c] = mb[j][2]; sM[wid][g8 + 8][c + 1] = mb[j][3];
            }
    }
    __syncwarp();

    // 3. Write mb_s to FP16 dRecvB[ia, 0..15], and run b2v_inv_bwd -> FP16 dRecvB[ia, 16 + slot*CV + k], dVrb[ia, 0..2, k]
    for (int a = 0; a < 16; ++a) {
        const int ia = __shfl_sync(FULL, myi, a);
        if (ia < 0) continue;
        __half* rdst = b.dRecvB + (size_t)ia * RSTR;
        if (lane < kCm) rdst[lane] = __float2half_rn(sM[wid][a][lane]);
        if (lane < CV) {
            const int k = lane;
            const float gd = sM[wid][a][kCm + k];
            const float g0 = sM[wid][a][kCm + CV + k];
            const float g1 = sM[wid][a][kCm + 2 * CV + k];
            const float g2 = sM[wid][a][kCm + 3 * CV + k];
            const float g3 = sM[wid][a][kCm + 4 * CV + k];
            const float g4_ = sM[wid][a][kCm + 5 * CV + k];
            rdst[16 + 0 * CV + k] = __float2half_rn(gd);
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float r_ = __ldg(b.dVr + ((size_t)ia * 3 + m) * CV + k);
                const float d1_ = sD1[wid][a][m][k], d2_ = sD2[wid][a][m][k];
                b.dVrb[((size_t)ia * 3 + m) * CV + k] = g0 * d1_ + g1 * d2_;
                rdst[16 + (1 + m) * CV + k] = __float2half_rn(g0 * r_ + 2.0f * g2 * d1_ + g4_ * d2_);
                rdst[16 + (4 + m) * CV + k] = __float2half_rn(g1 * r_ + 2.0f * g3 * d2_ + g4_ * d1_);
            }
        }
    }
}

// ========================================================================= Kernel 2b: fused xmb + vsb gather + L2 scalar & vector forces
// 1 warp per atom i (4 warps/block). 32-edge parallel radial staging in smem (0 redundant radial_tc).
// CV=8: 4 edges/iter x 8 lanes/edge. CV=4: 8 edges/iter x 4 lanes/edge (100% lane utilization).
template <int ASM, int CV, int NB = 8>
__global__ void __launch_bounds__(128) kt_b2v_k2b(
    int N, TcW2v w2, const int* __restrict__ row, const float4* __restrict__ vec4,
    TcB2vBufs b, float* __restrict__ g, float* __restrict__ F) {
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int SSTR = b2v_send_stride<CV>();
    constexpr int RSTR = b2v_recv_stride<CV>();
    __shared__ float sW2[NB * kCm];
    __shared__ float sWvd[NB * CV], sWvt[NB * CV], sWvl[NB * CV], sWvg[NB * CV];
    __shared__ int sJ[4][32];
    __shared__ float sUx[4][32], sUy[4][32], sUz[4][32], sIr[4][32];
    __shared__ float sPhi[4][NB][32], sDphi[4][NB][32];

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (tid < NB * kCm) sW2[tid] = w2.W2[tid];
    if (tid < NB * CV) {
        sWvd[tid] = w2.Wvd[tid]; sWvt[tid] = w2.Wvt[tid];
        sWvl[tid] = w2.Wvl[tid]; sWvg[tid] = w2.Wvg[tid];
    }
    __syncthreads();

    const int i = blockIdx.x * 4 + wid;
    if (i >= N) return;
    const float irc = 1.0f / w2.rc2, warp = w2.l1.warp;
    const int e0 = __ldg(row + i), e1 = __ldg(row + i + 1);
    const __half* si = b.dSend + (size_t)i * SSTR;
    const __half* ri = b.dRecvB + (size_t)i * RSTR;

    if constexpr (CV == 8) {
        const int g4 = lane >> 3, k8 = lane & 7;
        float rw0[NB], rw1[NB], rwd[NB], rwt[NB], rwl[NB], rwg[NB];
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            rw0[n] = sW2[n * kCm + 2 * k8]; rw1[n] = sW2[n * kCm + 2 * k8 + 1];
            const int nk = n * 8 + k8;
            rwd[n] = sWvd[nk]; rwt[n] = sWvt[nk]; rwl[n] = sWvl[nk]; rwg[n] = sWvg[nk];
        }
        const float2 mbi = __half22float2(__ldg(reinterpret_cast<const __half2*>(ri + 2 * k8)));
        const float mb_d_i = __half2float(__ldg(ri + 16 + k8));
        float vd1b_i[3], vd2b_i[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            vd1b_i[m] = __half2float(__ldg(ri + 16 + (1 + m) * 8 + k8));
            vd2b_i[m] = __half2float(__ldg(ri + 16 + (4 + m) * 8 + k8));
        }
        float2 xmi = make_float2(0.0f, 0.0f);
        float xik = 0.0f, vi0 = 0.0f, vi1 = 0.0f, vi2 = 0.0f;
        if constexpr (ASM == 1) {
            xmi = __half22float2(__ldg(reinterpret_cast<const __half2*>(si + 2 * k8)));
            xik = __half2float(__ldg(si + k8));
            vi0 = __half2float(__ldg(si + 16 + k8));
            vi1 = __half2float(__ldg(si + 24 + k8));
            vi2 = __half2float(__ldg(si + 32 + k8));
        }
        float xmb0 = 0.0f, xmb1 = 0.0f, xmb_v = 0.0f;
        float vsb0 = 0.0f, vsb1 = 0.0f, vsb2 = 0.0f;
        float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;

        for (int c = e0; c < e1; c += 32) {
            const int ne = min(32, e1 - c);
            if (lane < ne) {
                const float4 v = __ldg(vec4 + c + lane);
                sJ[wid][lane] = (int)(__float_as_uint(v.w) >> 3);
                const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
                const float ir = fast_rsqrt(r2), r = r2 * ir;
                sUx[wid][lane] = v.x * ir; sUy[wid][lane] = v.y * ir; sUz[wid][lane] = v.z * ir;
                sIr[wid][lane] = ir;
                float phi[kMaxNB], dphi[kMaxNB];
                radial_tc<NB>(r, irc, warp, phi, dphi);
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    sPhi[wid][n][lane] = phi[n];
                    sDphi[wid][n][lane] = dphi[n];
                }
            }
            __syncwarp();
            for (int q = 0; q < ne; q += 4) {
                const int qe = q + g4;
                float fx = 0.0f, fy = 0.0f, fz = 0.0f;
                int j = -1;
                if (qe < ne) {
                    j = sJ[wid][qe];
                    const float u0 = sUx[wid][qe], u1 = sUy[wid][qe], u2 = sUz[wid][qe], ir = sIr[wid][qe];
                    const __half* sj = b.dSend + (size_t)j * SSTR;
                    const __half* rj = b.dRecvB + (size_t)j * RSTR;
                    const float2 xmj = __half22float2(__ldg(reinterpret_cast<const __half2*>(sj + 2 * k8)));
                    const float2 mbj = __half22float2(__ldg(reinterpret_cast<const __half2*>(rj + 2 * k8)));
                    const float xjk = __half2float(__ldg(sj + k8));
                    float gs0 = 0.0f, gs1 = 0.0f, dgs0 = 0.0f, dgs1 = 0.0f;
                    float gd = 0.0f, gt = 0.0f, gl = 0.0f, gg = 0.0f;
                    float dgd = 0.0f, dgt = 0.0f, dgl = 0.0f, dgg = 0.0f;
#pragma unroll
                    for (int n = 0; n < NB; ++n) {
                        const float pn = sPhi[wid][n][qe], dpn = sDphi[wid][n][qe];
                        gs0 += rw0[n] * pn; gs1 += rw1[n] * pn;
                        dgs0 += rw0[n] * dpn; dgs1 += rw1[n] * dpn;
                        gd += rwd[n] * pn; gt += rwt[n] * pn; gl += rwl[n] * pn; gg += rwg[n] * pn;
                        dgd += rwd[n] * dpn; dgt += rwt[n] * dpn; dgl += rwl[n] * dpn; dgg += rwg[n] * dpn;
                    }
                    xmb0 += gs0 * mbj.x;
                    xmb1 += gs1 * mbj.y;

                    const float vj0 = __half2float(__ldg(sj + 16 + k8));
                    const float vj1 = __half2float(__ldg(sj + 24 + k8));
                    const float vj2 = __half2float(__ldg(sj + 32 + k8));
                    const float mb_d_j = __half2float(__ldg(rj + 16 + k8));
                    const float d1bj0 = __half2float(__ldg(rj + 16 + 8 + k8));
                    const float d1bj1 = __half2float(__ldg(rj + 16 + 16 + k8));
                    const float d1bj2 = __half2float(__ldg(rj + 16 + 24 + k8));
                    const float d2bj0 = __half2float(__ldg(rj + 16 + 32 + k8));
                    const float d2bj1 = __half2float(__ldg(rj + 16 + 40 + k8));
                    const float d2bj2 = __half2float(__ldg(rj + 16 + 48 + k8));

                    const float p = vj0 * u0 + vj1 * u1 + vj2 * u2;
                    const float q_ = vd1b_i[0] * u0 + vd1b_i[1] * u1 + vd1b_i[2] * u2;
                    const float qg = vd2b_i[0] * u0 + vd2b_i[1] * u1 + vd2b_i[2] * u2;
                    const float gt_v = vd1b_i[0] * vj0 + vd1b_i[1] * vj1 + vd1b_i[2] * vj2;
                    const float qj = d1bj0 * u0 + d1bj1 * u1 + d1bj2 * u2;
                    const float qgj = d2bj0 * u0 + d2bj1 * u1 + d2bj2 * u2;
                    const float c_u = gl * qj - gd * mb_d_j;
                    vsb0 += gt * d1bj0 + c_u * u0;
                    vsb1 += gt * d1bj1 + c_u * u1;
                    vsb2 += gt * d1bj2 + c_u * u2;
                    xmb_v -= gg * qgj;

                    if constexpr (ASM == 0) {
                        float s_rad = dgs0 * mbi.x * xmj.x + dgs1 * mbi.y * xmj.y
                                    + dgd * mb_d_i * p + dgt * gt_v + dgl * p * q_ + dgg * xjk * qg;
                        const float c_v = (gd * mb_d_i + gl * q_) * ir;
                        const float c_l = gl * p * ir;
                        const float c_g = gg * xjk * ir;
                        fx = s_rad * u0 + c_v * (vj0 - p * u0) + c_l * (vd1b_i[0] - q_ * u0) + c_g * (vd2b_i[0] - qg * u0);
                        fy = s_rad * u1 + c_v * (vj1 - p * u1) + c_l * (vd1b_i[1] - q_ * u1) + c_g * (vd2b_i[1] - qg * u1);
                        fz = s_rad * u2 + c_v * (vj2 - p * u2) + c_l * (vd1b_i[2] - q_ * u2) + c_g * (vd2b_i[2] - qg * u2);
                    } else {
                        // Zero-atomic symmetric force on atom i: -g_{i->j}(u) + g_{j->i}(-u)
                        const float pi = vi0 * u0 + vi1 * u1 + vi2 * u2;
                        const float gt_ji = d1bj0 * vi0 + d1bj1 * vi1 + d1bj2 * vi2;
                        const float s_rad = dgs0 * (mbi.x * xmj.x + mbj.x * xmi.x)
                                          + dgs1 * (mbi.y * xmj.y + mbj.y * xmi.y)
                                          + dgt * (gt_v + gt_ji)
                                          + dgl * (p * q_ + pi * qj)
                                          + dgd * (mb_d_i * p - mb_d_j * pi)
                                          + dgg * (xjk * qg - xik * qgj);
                        const float c_vj = (gd * mb_d_i + gl * q_) * ir;
                        const float c_vi = (gl * qj - gd * mb_d_j) * ir;
                        const float c_li = gl * p * ir;
                        const float c_lj = gl * pi * ir;
                        const float c_gi = gg * xjk * ir;
                        const float c_gj = -gg * xik * ir;
                        const float s_u = s_rad - c_vj * p - c_vi * pi - c_li * q_ - c_lj * qj - c_gi * qg - c_gj * qgj;
                        rfx += s_u * u0 + c_vj * vj0 + c_vi * vi0 + c_li * vd1b_i[0] + c_lj * d1bj0 + c_gi * vd2b_i[0] + c_gj * d2bj0;
                        rfy += s_u * u1 + c_vj * vj1 + c_vi * vi1 + c_li * vd1b_i[1] + c_lj * d1bj1 + c_gi * vd2b_i[1] + c_gj * d2bj1;
                        rfz += s_u * u2 + c_vj * vj2 + c_vi * vi2 + c_li * vd1b_i[2] + c_lj * d1bj2 + c_gi * vd2b_i[2] + c_gj * d2bj2;
                    }
                }
                if constexpr (ASM == 0) {
                    fx += __shfl_xor_sync(FULL, fx, 4); fx += __shfl_xor_sync(FULL, fx, 2); fx += __shfl_xor_sync(FULL, fx, 1);
                    fy += __shfl_xor_sync(FULL, fy, 4); fy += __shfl_xor_sync(FULL, fy, 2); fy += __shfl_xor_sync(FULL, fy, 1);
                    fz += __shfl_xor_sync(FULL, fz, 4); fz += __shfl_xor_sync(FULL, fz, 2); fz += __shfl_xor_sync(FULL, fz, 1);
                    if (k8 == 0 && qe < ne) {
                        const int e = c + qe;
                        g[3 * e + 0] += fx; g[3 * e + 1] += fy; g[3 * e + 2] += fz;
                    }
                }
            }
            __syncwarp();
        }
        auto red4 = [](float x) {
            x += __shfl_xor_sync(FULL, x, 16);
            x += __shfl_xor_sync(FULL, x, 8);
            return x;
        };
        xmb0 = red4(xmb0); xmb1 = red4(xmb1); xmb_v = red4(xmb_v);
        vsb0 = red4(vsb0); vsb1 = red4(vsb1); vsb2 = red4(vsb2);
        const float xv_lo = __shfl_sync(FULL, xmb_v, 2 * k8);
        const float xv_hi = __shfl_sync(FULL, xmb_v, 2 * k8 + 1);
        if (g4 == 0) {
            if (2 * k8 < 8) { xmb0 += xv_lo; xmb1 += xv_hi; }
            *reinterpret_cast<float2*>(b.dXmb + (size_t)i * kCm + 2 * k8) = make_float2(xmb0, xmb1);
            b.dVsb[((size_t)i * 3 + 0) * 8 + k8] = vsb0;
            b.dVsb[((size_t)i * 3 + 1) * 8 + k8] = vsb1;
            b.dVsb[((size_t)i * 3 + 2) * 8 + k8] = vsb2;
        }
        if constexpr (ASM == 1) {
            auto red32 = [](float x) {
                x += __shfl_xor_sync(FULL, x, 16); x += __shfl_xor_sync(FULL, x, 8);
                x += __shfl_xor_sync(FULL, x, 4); x += __shfl_xor_sync(FULL, x, 2);
                x += __shfl_xor_sync(FULL, x, 1);
                return x;
            };
            rfx = red32(rfx); rfy = red32(rfy); rfz = red32(rfz);
            if (lane == 0) {
                F[3 * i + 0] -= rfx;
                F[3 * i + 1] -= rfy;
                F[3 * i + 2] -= rfz;
            }
        }
    } else {  // CV == 4: 8 edges/iter x 4 lanes/edge (100% lane utilization)
        const int g8e = lane >> 2, k4 = lane & 3;
        float rw0[NB], rw1[NB], rw2[NB], rw3[NB], rwd[NB], rwt[NB], rwl[NB], rwg[NB];
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            const int woff = n * kCm + 4 * k4;
            rw0[n] = sW2[woff + 0]; rw1[n] = sW2[woff + 1]; rw2[n] = sW2[woff + 2]; rw3[n] = sW2[woff + 3];
            const int nk = n * 4 + k4;
            rwd[n] = sWvd[nk]; rwt[n] = sWvt[nk]; rwl[n] = sWvl[nk]; rwg[n] = sWvg[nk];
        }
        const uint2 mbi_u = __ldg(reinterpret_cast<const uint2*>(ri + 4 * k4));
        const float2 mbi_a = __half22float2(*reinterpret_cast<const __half2*>(&mbi_u.x));
        const float2 mbi_b = __half22float2(*reinterpret_cast<const __half2*>(&mbi_u.y));
        const float mb_d_i = __half2float(__ldg(ri + 16 + k4));
        float vd1b_i[3], vd2b_i[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            vd1b_i[m] = __half2float(__ldg(ri + 16 + (1 + m) * 4 + k4));
            vd2b_i[m] = __half2float(__ldg(ri + 16 + (4 + m) * 4 + k4));
        }
        float2 xmi_a = make_float2(0.0f, 0.0f), xmi_b = make_float2(0.0f, 0.0f);
        float xik = 0.0f, vi0 = 0.0f, vi1 = 0.0f, vi2 = 0.0f;
        if constexpr (ASM == 1) {
            const uint2 xmi_u = __ldg(reinterpret_cast<const uint2*>(si + 4 * k4));
            xmi_a = __half22float2(*reinterpret_cast<const __half2*>(&xmi_u.x));
            xmi_b = __half22float2(*reinterpret_cast<const __half2*>(&xmi_u.y));
            xik = __half2float(__ldg(si + k4));
            vi0 = __half2float(__ldg(si + 16 + k4));
            vi1 = __half2float(__ldg(si + 20 + k4));
            vi2 = __half2float(__ldg(si + 24 + k4));
        }
        float xmb0 = 0.0f, xmb1 = 0.0f, xmb2 = 0.0f, xmb3 = 0.0f, xmb_v = 0.0f;
        float vsb0 = 0.0f, vsb1 = 0.0f, vsb2 = 0.0f;
        float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;

        for (int c = e0; c < e1; c += 32) {
            const int ne = min(32, e1 - c);
            if (lane < ne) {
                const float4 v = __ldg(vec4 + c + lane);
                sJ[wid][lane] = (int)(__float_as_uint(v.w) >> 3);
                const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
                const float ir = fast_rsqrt(r2), r = r2 * ir;
                sUx[wid][lane] = v.x * ir; sUy[wid][lane] = v.y * ir; sUz[wid][lane] = v.z * ir;
                sIr[wid][lane] = ir;
                float phi[kMaxNB], dphi[kMaxNB];
                radial_tc<NB>(r, irc, warp, phi, dphi);
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    sPhi[wid][n][lane] = phi[n];
                    sDphi[wid][n][lane] = dphi[n];
                }
            }
            __syncwarp();
            for (int q = 0; q < ne; q += 8) {
                const int qe = q + g8e;
                float fx = 0.0f, fy = 0.0f, fz = 0.0f;
                int j = -1;
                if (qe < ne) {
                    j = sJ[wid][qe];
                    const float u0 = sUx[wid][qe], u1 = sUy[wid][qe], u2 = sUz[wid][qe], ir = sIr[wid][qe];
                    const __half* sj = b.dSend + (size_t)j * SSTR;
                    const __half* rj = b.dRecvB + (size_t)j * RSTR;
                    const uint2 xmj_u = __ldg(reinterpret_cast<const uint2*>(sj + 4 * k4));
                    const float2 xmj_a = __half22float2(*reinterpret_cast<const __half2*>(&xmj_u.x));
                    const float2 xmj_b = __half22float2(*reinterpret_cast<const __half2*>(&xmj_u.y));
                    const uint2 mbj_u = __ldg(reinterpret_cast<const uint2*>(rj + 4 * k4));
                    const float2 mbj_a = __half22float2(*reinterpret_cast<const __half2*>(&mbj_u.x));
                    const float2 mbj_b = __half22float2(*reinterpret_cast<const __half2*>(&mbj_u.y));
                    const float xjk = __half2float(__ldg(sj + k4));
                    float gs0 = 0.0f, gs1 = 0.0f, gs2 = 0.0f, gs3 = 0.0f;
                    float dgs0 = 0.0f, dgs1 = 0.0f, dgs2 = 0.0f, dgs3 = 0.0f;
                    float gd = 0.0f, gt = 0.0f, gl = 0.0f, gg = 0.0f;
                    float dgd = 0.0f, dgt = 0.0f, dgl = 0.0f, dgg = 0.0f;
#pragma unroll
                    for (int n = 0; n < NB; ++n) {
                        const float pn = sPhi[wid][n][qe], dpn = sDphi[wid][n][qe];
                        gs0 += rw0[n] * pn; gs1 += rw1[n] * pn; gs2 += rw2[n] * pn; gs3 += rw3[n] * pn;
                        dgs0 += rw0[n] * dpn; dgs1 += rw1[n] * dpn; dgs2 += rw2[n] * dpn; dgs3 += rw3[n] * dpn;
                        gd += rwd[n] * pn; gt += rwt[n] * pn; gl += rwl[n] * pn; gg += rwg[n] * pn;
                        dgd += rwd[n] * dpn; dgt += rwt[n] * dpn; dgl += rwl[n] * dpn; dgg += rwg[n] * dpn;
                    }
                    xmb0 += gs0 * mbj_a.x; xmb1 += gs1 * mbj_a.y;
                    xmb2 += gs2 * mbj_b.x; xmb3 += gs3 * mbj_b.y;

                    const float vj0 = __half2float(__ldg(sj + 16 + k4));
                    const float vj1 = __half2float(__ldg(sj + 20 + k4));
                    const float vj2 = __half2float(__ldg(sj + 24 + k4));
                    const float mb_d_j = __half2float(__ldg(rj + 16 + k4));
                    const float d1bj0 = __half2float(__ldg(rj + 16 + 4 + k4));
                    const float d1bj1 = __half2float(__ldg(rj + 16 + 8 + k4));
                    const float d1bj2 = __half2float(__ldg(rj + 16 + 12 + k4));
                    const float d2bj0 = __half2float(__ldg(rj + 16 + 16 + k4));
                    const float d2bj1 = __half2float(__ldg(rj + 16 + 20 + k4));
                    const float d2bj2 = __half2float(__ldg(rj + 16 + 24 + k4));

                    const float p = vj0 * u0 + vj1 * u1 + vj2 * u2;
                    const float q_ = vd1b_i[0] * u0 + vd1b_i[1] * u1 + vd1b_i[2] * u2;
                    const float qg = vd2b_i[0] * u0 + vd2b_i[1] * u1 + vd2b_i[2] * u2;
                    const float gt_v = vd1b_i[0] * vj0 + vd1b_i[1] * vj1 + vd1b_i[2] * vj2;
                    const float qj = d1bj0 * u0 + d1bj1 * u1 + d1bj2 * u2;
                    const float qgj = d2bj0 * u0 + d2bj1 * u1 + d2bj2 * u2;
                    const float c_u = gl * qj - gd * mb_d_j;
                    vsb0 += gt * d1bj0 + c_u * u0;
                    vsb1 += gt * d1bj1 + c_u * u1;
                    vsb2 += gt * d1bj2 + c_u * u2;
                    xmb_v -= gg * qgj;

                    if constexpr (ASM == 0) {
                        float s_rad = dgs0 * mbi_a.x * xmj_a.x + dgs1 * mbi_a.y * xmj_a.y
                                    + dgs2 * mbi_b.x * xmj_b.x + dgs3 * mbi_b.y * xmj_b.y
                                    + dgd * mb_d_i * p + dgt * gt_v + dgl * p * q_ + dgg * xjk * qg;
                        const float c_v = (gd * mb_d_i + gl * q_) * ir;
                        const float c_l = gl * p * ir;
                        const float c_g = gg * xjk * ir;
                        fx = s_rad * u0 + c_v * (vj0 - p * u0) + c_l * (vd1b_i[0] - q_ * u0) + c_g * (vd2b_i[0] - qg * u0);
                        fy = s_rad * u1 + c_v * (vj1 - p * u1) + c_l * (vd1b_i[1] - q_ * u1) + c_g * (vd2b_i[1] - qg * u1);
                        fz = s_rad * u2 + c_v * (vj2 - p * u2) + c_l * (vd1b_i[2] - q_ * u2) + c_g * (vd2b_i[2] - qg * u2);
                    } else {
                        const float pi = vi0 * u0 + vi1 * u1 + vi2 * u2;
                        const float gt_ji = d1bj0 * vi0 + d1bj1 * vi1 + d1bj2 * vi2;
                        const float s_rad = dgs0 * (mbi_a.x * xmj_a.x + mbj_a.x * xmi_a.x)
                                          + dgs1 * (mbi_a.y * xmj_a.y + mbj_a.y * xmi_a.y)
                                          + dgs2 * (mbi_b.x * xmj_b.x + mbj_b.x * xmi_b.x)
                                          + dgs3 * (mbi_b.y * xmj_b.y + mbj_b.y * xmi_b.y)
                                          + dgt * (gt_v + gt_ji)
                                          + dgl * (p * q_ + pi * qj)
                                          + dgd * (mb_d_i * p - mb_d_j * pi)
                                          + dgg * (xjk * qg - xik * qgj);
                        const float c_vj = (gd * mb_d_i + gl * q_) * ir;
                        const float c_vi = (gl * qj - gd * mb_d_j) * ir;
                        const float c_li = gl * p * ir;
                        const float c_lj = gl * pi * ir;
                        const float c_gi = gg * xjk * ir;
                        const float c_gj = -gg * xik * ir;
                        const float s_u = s_rad - c_vj * p - c_vi * pi - c_li * q_ - c_lj * qj - c_gi * qg - c_gj * qgj;
                        rfx += s_u * u0 + c_vj * vj0 + c_vi * vi0 + c_li * vd1b_i[0] + c_lj * d1bj0 + c_gi * vd2b_i[0] + c_gj * d2bj0;
                        rfy += s_u * u1 + c_vj * vj1 + c_vi * vi1 + c_li * vd1b_i[1] + c_lj * d1bj1 + c_gi * vd2b_i[1] + c_gj * d2bj1;
                        rfz += s_u * u2 + c_vj * vj2 + c_vi * vi2 + c_li * vd1b_i[2] + c_lj * d1bj2 + c_gi * vd2b_i[2] + c_gj * d2bj2;
                    }
                }
                if constexpr (ASM == 0) {
                    fx += __shfl_xor_sync(FULL, fx, 2); fx += __shfl_xor_sync(FULL, fx, 1);
                    fy += __shfl_xor_sync(FULL, fy, 2); fy += __shfl_xor_sync(FULL, fy, 1);
                    fz += __shfl_xor_sync(FULL, fz, 2); fz += __shfl_xor_sync(FULL, fz, 1);
                    if (k4 == 0 && qe < ne) {
                        const int e = c + qe;
                        g[3 * e + 0] += fx; g[3 * e + 1] += fy; g[3 * e + 2] += fz;
                    }
                }
            }
            __syncwarp();
        }
        auto red8 = [](float x) {
            x += __shfl_xor_sync(FULL, x, 16);
            x += __shfl_xor_sync(FULL, x, 8);
            x += __shfl_xor_sync(FULL, x, 4);
            return x;
        };
        xmb0 = red8(xmb0); xmb1 = red8(xmb1); xmb2 = red8(xmb2); xmb3 = red8(xmb3); xmb_v = red8(xmb_v);
        vsb0 = red8(vsb0); vsb1 = red8(vsb1); vsb2 = red8(vsb2);
        const float xv0 = __shfl_sync(FULL, xmb_v, 0);
        const float xv1 = __shfl_sync(FULL, xmb_v, 1);
        const float xv2 = __shfl_sync(FULL, xmb_v, 2);
        const float xv3 = __shfl_sync(FULL, xmb_v, 3);
        if (g8e == 0) {
            if (k4 == 0) { xmb0 += xv0; xmb1 += xv1; xmb2 += xv2; xmb3 += xv3; }
            *reinterpret_cast<float4*>(b.dXmb + (size_t)i * kCm + 4 * k4) = make_float4(xmb0, xmb1, xmb2, xmb3);
            b.dVsb[((size_t)i * 3 + 0) * 4 + k4] = vsb0;
            b.dVsb[((size_t)i * 3 + 1) * 4 + k4] = vsb1;
            b.dVsb[((size_t)i * 3 + 2) * 4 + k4] = vsb2;
        }
        if constexpr (ASM == 1) {
            auto red32 = [](float x) {
                x += __shfl_xor_sync(FULL, x, 16); x += __shfl_xor_sync(FULL, x, 8);
                x += __shfl_xor_sync(FULL, x, 4); x += __shfl_xor_sync(FULL, x, 2);
                x += __shfl_xor_sync(FULL, x, 1);
                return x;
            };
            rfx = red32(rfx); rfy = red32(rfy); rfz = red32(rfz);
            if (lane == 0) {
                F[3 * i + 0] -= rfx;
                F[3 * i + 1] -= rfy;
                F[3 * i + 2] -= rfz;
            }
        }
    }
}

// ========================================================================= Kernel 3: Hb += xmb Wx + L1 dense rev (+ optional smem P1 + vsb/vrb) + pure L1 edges bwd
template <int L, int S, int NW, int PE, int PD, int ASM, int CV, int NB = 8, int PR = 0>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2v_k3(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, TcB2vBufs b,
    float* __restrict__ g, float* __restrict__ F) {
    using Sh = TcShape<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS, TS = Sh::TS;
    constexpr int PWH = b2v_per_warp_h<L, S, NB, PR>();
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * PWH;
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, S, NB> st{sGl + Sh::G_H};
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
            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia0 * kCm + 2 * t4));
            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia0 * kCm + 8 + 2 * t4));
            m0[0] = a0.x; m0[1] = a0.y; m1[0] = a1.x; m1[1] = a1.y;
        }
        if (ia1 >= 0) {
            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia1 * kCm + 2 * t4));
            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia1 * kCm + 8 + 2 * t4));
            m0[2] = a0.x; m0[3] = a0.y; m1[2] = a1.x; m1[3] = a1.y;
        }
        uint32_t mh[4], ml[4];
        frag<PD>(m0, m1, mh, ml);
        const float* hbSrc = b.dHb + (size_t)tile * 8 * 4 * 32 + lane;
        const float* sdSrc = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
            float hb[4][4], hbx[4][4];
            zero(hb); zero(hbx);
            const size_t pb = (size_t)(4 * jh) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], mh, ml, ldw<PD>(w2.Wx, pb + j * 32));
            fin(hb, hbx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = 4 * jh + j;
#pragma unroll
                for (int e = 0; e < 4; ++e) hb[j][e] = (hb[j][e] + hbSrc[(jj * 4 + e) * 32]) * sdSrc[(jj * 4 + e) * 32];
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

    float qa = 0.0f, qbb = 0.0f;
    {
        float fb0 = 0.0f, fb1 = 0.0f;
#pragma unroll
        for (int jb = 0; jb < DT; jb += 4) {
            float xb[4][4], xbx[4][4];
            zero(xb); zero(xbx);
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
                    if constexpr (PR == 0) {
                        const float ka = jj < CT ? 1.0f : 2.0f * F0;
                        const float kb = jj < CT ? 1.0f : 2.0f * F1;
                        const float* fs = slot + (jj * 4) * 32 + lane;
                        fb0 += ka * (fs[0] * xb[j][0] + fs[32] * xb[j][1]);
                        fb1 += kb * (fs[64] * xb[j][2] + fs[96] * xb[j][3]);
                        const float ma = jj < CT ? F0 : F0 * F0;
                        const float mb = jj < CT ? F1 : F1 * F1;
                        slot[(jj * 4 + 0) * 32 + lane] = xb[j][0] * ma;
                        slot[(jj * 4 + 1) * 32 + lane] = xb[j][1] * ma;
                        slot[(jj * 4 + 2) * 32 + lane] = xb[j][2] * mb;
                        slot[(jj * 4 + 3) * 32 + lane] = xb[j][3] * mb;
                    } else {
                        slot[(jj * 4 + 0) * 32 + lane] = xb[j][0];
                        slot[(jj * 4 + 1) * 32 + lane] = xb[j][1];
                        slot[(jj * 4 + 2) * 32 + lane] = xb[j][2];
                        slot[(jj * 4 + 3) * 32 + lane] = xb[j][3];
                    }
                }
        }
        if constexpr (PR == 0) {
            // Add B2-V's exact share of softnorm fb: (1 / F0) * sum_{m,k} (vs * vsb + vr * vrb)
            if (w.softnorm) {
                constexpr int SSTR = b2v_send_stride<CV>();
                float fv0 = 0.0f, fv1 = 0.0f;
                if (2 * t4 < CV) {
#pragma unroll
                    for (int m = 0; m < 3; ++m) {
                        if (ia0 >= 0) {
                            const float2 vs0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * CV + 2 * t4)));
                            const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * CV + 2 * t4));
                            const float2 vr0 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)ia0 * 3 + m) * CV + 2 * t4));
                            const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * CV + 2 * t4));
                            fv0 += vs0.x * vsb0.x + vs0.y * vsb0.y + vr0.x * vrb0.x + vr0.y * vrb0.y;
                        }
                        if (ia1 >= 0) {
                            const float2 vs1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * CV + 2 * t4)));
                            const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * CV + 2 * t4));
                            const float2 vr1 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)ia1 * 3 + m) * CV + 2 * t4));
                            const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * CV + 2 * t4));
                            fv1 += vs1.x * vsb1.x + vs1.y * vsb1.y + vr1.x * vrb1.x + vr1.y * vrb1.y;
                        }
                    }
                }
                fb0 += fv0 / F0;
                fb1 += fv1 / F1;
            }
            fb0 += __shfl_xor_sync(FULL, fb0, 1); fb0 += __shfl_xor_sync(FULL, fb0, 2);
            fb1 += __shfl_xor_sync(FULL, fb1, 1); fb1 += __shfl_xor_sync(FULL, fb1, 2);
            const float DA = (float)(NLM * kC);
            qa = w.softnorm ? 2.0f * F1a * fb0 / DA : 0.0f;
            qbb = w.softnorm ? 2.0f * F1b * fb1 / DA : 0.0f;
        }
    }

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
    if constexpr (PR == 0) {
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
                zero(Ab); zero(abx);
#pragma unroll
                for (int ks = 0; ks < kNP / 16; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(PB[2 * ks], PB[2 * ks + 1], ah, al);
                    const size_t pb = (size_t)ks * CT * 32 + lane;
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], ah, al, ldw<PD>(w.Wp[l], pb + j * 32));
                }
                if (l == 1) {
                    const int m = lm - 1;
                    float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (CV == 8) {
                        if (ia0 >= 0) {
                            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                            v0[0] = a0.x * F0; v0[1] = a0.y * F0; v1[0] = a1.x * F0; v1[1] = a1.y * F0;
                        }
                        if (ia1 >= 0) {
                            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                            v0[2] = a0.x * F1; v0[3] = a0.y * F1; v1[2] = a1.x * F1; v1[3] = a1.y * F1;
                        }
                    } else {
                        if (t4 < 2) {
                            if (ia0 >= 0) {
                                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 4 + 2 * t4));
                                v0[0] = a0.x * F0; v0[1] = a0.y * F0;
                            }
                            if (ia1 >= 0) {
                                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 4 + 2 * t4));
                                v0[2] = a0.x * F1; v0[3] = a0.y * F1;
                            }
                        } else {
                            if (ia0 >= 0) {
                                const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)));
                                v0[0] = a1.x * F0; v0[1] = a1.y * F0;
                            }
                            if (ia1 >= 0) {
                                const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)));
                                v0[2] = a1.x * F1; v0[3] = a1.y * F1;
                            }
                        }
                    }
                    uint32_t ah[4], al[4];
                    frag<PD>(v0, v1, ah, al);
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], ah, al, ldw<PD>(w2.Wv, (size_t)j * 32 + lane));
                }
                fin(Ab, abx);
            }
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                Ab[j][0] += qa * A[j][0]; Ab[j][1] += qa * A[j][1];
                Ab[j][2] += qbb * A[j][2]; Ab[j][3] += qbb * A[j][3];
            }
            float gb[NTS][4], gbx[NTS][4];
            zero(gb); zero(gbx);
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
    } else {
        // Post-softnorm P-block reverse (PR == 16, L == 2): high-occupancy dPu/dPb/dAp (in-place dPu <- pub)
        float* pu = b.dPu + (size_t)tile * 9 * 16 * (2 * PR);
        float* pb = b.dPb + (size_t)tile * 24 * 16 * PR;
        float* ap = b.dAp + (size_t)tile * 9 * 16 * 32;
        // Pass 1: Ap -> Apb (overwrite dAp) and pbb = Apb @ Wpo[l] (overwrite dPb)
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float Ap[CT][4], Apb[CT][4];
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 a0 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4));
                const float2 a1 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ap[j][0] = a0.x; Ap[j][1] = a0.y; Ap[j][2] = a1.x; Ap[j][3] = a1.y;
            }
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < CT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) Apb[j][e] = slot[(j * 4 + e) * 32 + lane];
            } else {
                float P[4][4], PB[4][4];
                load_PQ(l, Ap, P);
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float xd = slot[((CT + 2 * (l - 1) + j) * 4 + e) * 32 + lane];
                        PB[j][e] = xd * P[j + 2][e];
                        PB[j + 2][e] = xd * P[j][e];
                    }
                float abx[CT][4];
                zero(Apb); zero(abx);
#pragma unroll
                for (int ks = 0; ks < kNP / 16; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(PB[2 * ks], PB[2 * ks + 1], ah, al);
                    const size_t pbp = (size_t)ks * CT * 32 + lane;
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Apb[j], abx[j], ah, al, ldw<PD>(w.Wp[l], pbp + j * 32));
                }
                if (l == 1) {
                    const int m = lm - 1;
                    float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (CV == 8) {
                        if (ia0 >= 0) {
                            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                            v0[0] = a0.x; v0[1] = a0.y; v1[0] = a1.x; v1[1] = a1.y;
                        }
                        if (ia1 >= 0) {
                            const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                            const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                            v0[2] = a0.x; v0[3] = a0.y; v1[2] = a1.x; v1[3] = a1.y;
                        }
                    } else {
                        if (t4 < 2) {
                            if (ia0 >= 0) {
                                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 4 + 2 * t4));
                                v0[0] = a0.x; v0[1] = a0.y;
                            }
                            if (ia1 >= 0) {
                                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 4 + 2 * t4));
                                v0[2] = a0.x; v0[3] = a0.y;
                            }
                        } else {
                            if (ia0 >= 0) {
                                const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)));
                                v0[0] = a1.x; v0[1] = a1.y;
                            }
                            if (ia1 >= 0) {
                                const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)));
                                v0[2] = a1.x; v0[3] = a1.y;
                            }
                        }
                    }
                    uint32_t ah[4], al[4];
                    frag<PD>(v0, v1, ah, al);
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Apb[j], abx[j], ah, al, ldw<PD>(w2.Wv, (size_t)j * 32 + lane));
                }
                fin(Apb, abx);
            }
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4)) = make_float2(Apb[j][0], Apb[j][1]);
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(Apb[j][2], Apb[j][3]);
            }
            const int nout = (l == 1) ? 2 : 3;
            const int nnt = (nout * PR) / 8;  // 4 or 6
            for (int jb = 0; jb < nnt; jb += 4) {
                float pbb[4][4], pbbx[4][4];
                zero(pbb); zero(pbbx);
#pragma unroll
                for (int ks = 0; ks < kC / 16; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(Apb[2 * ks], Apb[2 * ks + 1], ah, al);
                    const size_t pbo = ((size_t)ks * nnt + jb) * 32 + lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (jb + j < nnt) mma_w<PD>(pbb[j], pbbx[j], ah, al, ldw<PD>(w2.Wpo[l], pbo + j * 32));
                }
                fin(pbb, pbbx);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (jb + j < nnt) {
                        const int c = 8 * (jb + j) + 2 * t4;
                        *reinterpret_cast<float2*>(pb + p1_pb_o<PR>(lm, g8, c)) = make_float2(pbb[j][0], pbb[j][1]);
                        *reinterpret_cast<float2*>(pb + p1_pb_o<PR>(lm, g8 + 8, c)) = make_float2(pbb[j][2], pbb[j][3]);
                    }
            }
        }
        __syncwarp();
        // In-place bwd_p1_one: dPu <- pub
        for (int idx = lane; idx < 16 * PR; idx += 32) bwd_p1_one<PR>(pu, pb, pu, idx / PR, idx % PR);
        __syncwarp();
        // Pass 2: Ab_hat = Apb @ WlinP[l] + pub @ Wpi[l] (overwrite dAp) and accumulate softnorm fb = sum(Ab_hat . A_raw)
        constexpr int KPU = (2 * PR) / 16;  // 2
        float fb0 = 0.0f, fb1 = 0.0f;
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float A[CT][4], Apb[CT][4], Abh[CT][4], abhx[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 r0 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4));
                const float2 r1 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4));
                Apb[j][0] = r0.x; Apb[j][1] = r0.y; Apb[j][2] = r1.x; Apb[j][3] = r1.y;
            }
            zero(Abh); zero(abhx);
#pragma unroll
            for (int ks = 0; ks < kC / 16; ++ks) {
                uint32_t ah[4], al[4];
                frag<PD>(Apb[2 * ks], Apb[2 * ks + 1], ah, al);
                const size_t pbl = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Abh[j], abhx[j], ah, al, ldw<PD>(w2.WlinP[l], pbl + j * 32));
            }
#pragma unroll
            for (int ks = 0; ks < KPU; ++ks) {
                const int c0 = 16 * ks + 2 * t4;
                const float2 a0 = *reinterpret_cast<const float2*>(pu + p1_pu_o<PR>(lm, g8, c0));
                const float2 a1 = *reinterpret_cast<const float2*>(pu + p1_pu_o<PR>(lm, g8 + 8, c0));
                const float2 b0 = *reinterpret_cast<const float2*>(pu + p1_pu_o<PR>(lm, g8, c0 + 8));
                const float2 b1 = *reinterpret_cast<const float2*>(pu + p1_pu_o<PR>(lm, g8 + 8, c0 + 8));
                float u0[4] = {a0.x, a0.y, a1.x, a1.y}, u1[4] = {b0.x, b0.y, b1.x, b1.y};
                uint32_t ah[4], al[4];
                frag<PD>(u0, u1, ah, al);
                const size_t pbi = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Abh[j], abhx[j], ah, al, ldw<PD>(w2.Wpi[l], pbi + j * 32));
            }
            fin(Abh, abhx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                fb0 += Abh[j][0] * A[j][0] + Abh[j][1] * A[j][1];
                fb1 += Abh[j][2] * A[j][2] + Abh[j][3] * A[j][3];
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4)) = make_float2(Abh[j][0], Abh[j][1]);
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(Abh[j][2], Abh[j][3]);
            }
        }
        fb0 += __shfl_xor_sync(FULL, fb0, 1); fb0 += __shfl_xor_sync(FULL, fb0, 2);
        fb1 += __shfl_xor_sync(FULL, fb1, 1); fb1 += __shfl_xor_sync(FULL, fb1, 2);
        const float DA = (float)(NLM * kC);
        qa = w.softnorm ? 2.0f * F1a * fb0 / DA : 0.0f;
        qbb = w.softnorm ? 2.0f * F1b * fb1 / DA : 0.0f;
        // Pass 3: Ab = F * Ab_hat + qa * A_raw -> dG = Ab @ C1T[l] into sGh/sGl
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float A[CT][4], Ab[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 r0 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4));
                const float2 r1 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ab[j][0] = F0 * r0.x + qa * A[j][0]; Ab[j][1] = F0 * r0.y + qa * A[j][1];
                Ab[j][2] = F1 * r1.x + qbb * A[j][2]; Ab[j][3] = F1 * r1.y + qbb * A[j][3];
            }
            float gb[NTS][4], gbx[NTS][4];
            zero(gb); zero(gbx);
#pragma unroll
            for (int ks = 0; ks < kC / 16; ++ks) {
                uint32_t ah[4], al[4];
                frag<PD>(Ab[2 * ks], Ab[2 * ks + 1], ah, al);
                const size_t pbc = ((size_t)(zt * (kC / 16) + ks) * NTS) * 32 + lane;
#pragma unroll
                for (int j = 0; j < NTS; ++j) mma_w<PD>(gb[j], gbx[j], ah, al, ldw<PD>(w.C1T[l], pbc + j * 32));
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
                if (lane < ne) edge_geo_tc<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, geo, Y, phi);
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
            if (lane < ne) {
                const float* tr = sT + lane * TS;
                const int sw = Sh::tsw(lane);
                float gx, gy, gz, bs = 0.0f;
                float tv[(NLM + 3) / 4 * 4];
#pragma unroll
                for (int q = 0; q < (NLM + 3) / 4; ++q) {
                    const float4 v4 = *reinterpret_cast<const float4*>(tr + ((4 * q) ^ sw));
                    tv[4 * q] = v4.x; tv[4 * q + 1] = v4.y; tv[4 * q + 2] = v4.z; tv[4 * q + 3] = v4.w;
                }
                sh_contract<L>(geo.u, tv, gx, gy, gz);
                const float sl = geo.u[0] * gx + geo.u[1] * gy + geo.u[2] * gz;
                const int c2 = 16 + NB * s;
#pragma unroll
                for (int q = 0; q < NB / 4; ++q) {
                    const float4 v4 = *reinterpret_cast<const float4*>(tr + ((c2 + 4 * q) ^ sw));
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
