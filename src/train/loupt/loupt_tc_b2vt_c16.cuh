#pragma once
// Loup-T: Compact Layer 1 (C=16, K2=8, H=32) + 100%-On-Chip P1 (PR in {0, 8})
//         + 3-Kernel All-TC B2-VT v4 (TC Wv1/Wvc/Wvq + In-k2 TC Pass-2 scatter, ZERO k2b, ZERO dMvt)
//         + Split-List Dual-Cutoff (row1/vec4_1 for r < rc1 in k1/k3, row/vec4 for r < rc in k2).
//
// Fixed L1 shapes: C=16, K2=8 (np=16), K3=0, H=32, H2=32, L=2, S in {2, 3}, NB in {4, 8}, PR in {0, 8}.
// Layer 2 shapes: Cs=Cv in {4, 8}, NB2 in {2, 4}.

#include "loupt_tc_b2vt.cuh"

namespace loupt {
namespace tc {

#ifndef LOUPT_TC_SHAPE16_DEFINED
#define LOUPT_TC_SHAPE16_DEFINED
constexpr int kC16 = 16, kK2_16 = 8, kNP16 = 16, kH16 = 32;

template <int L, int S, int NB = 8>
struct TcShape16 {
    static constexpr int NLM = (L + 1) * (L + 1);
    static constexpr int Din = kC16 + L * kK2_16;  // 32 for L=2
    static constexpr int DT = Din / 8;             // 4
    static constexpr int DK = DT / 2;              // 2
    static constexpr int CT = kC16 / 8;            // 2
    static constexpr int SN = S * NB;
    static constexpr int SNP = ((SN + 15) / 16) * 16;
    static constexpr int KSN = SNP / 16;
    static constexpr int NTS = SNP / 8;
    static constexpr int TS = TcShape<L, S, NB>::TS;
    static constexpr int G_H = NLM * 16 * SNP;
    static constexpr int STG_H = TcShape<L, S, NB>::STG_H;
    static constexpr int PER_WARP_H = 2 * G_H + STG_H + 16;
    static __device__ __forceinline__ int gofs(int lm, int a, int sn) {
        return TcShape<L, S, NB>::gofs(lm, a, sn);
    }
    static __device__ __forceinline__ int tsw(int e) { return TcShape<L, S, NB>::tsw(e); }
    static __device__ __forceinline__ int tofs(int e, int c) { return TcShape<L, S, NB>::tofs(e, c); }
};
#endif

template <int L, int S, int NB, int PR>
__host__ __device__ constexpr int b2vt16_per_warp_h() {
    using Sh = TcShape16<L, S, NB>;
    if constexpr (PR == 0) return Sh::PER_WARP_H;
    else {
        // On-chip P1 (PR=8, L=2, C=16): sAp[9*16*16] + sPu[9*16*16] + sPb[24*16*8] = 7680 floats = 15360 halfs
        constexpr int p1_h = (9 * 16 * 16 + 9 * 16 * (2 * PR) + 24 * 16 * PR) * 2;
        constexpr int base_h = Sh::STG_H + 16;
        return 2 * Sh::G_H + (p1_h > base_h ? p1_h : base_h);
    }
}

__device__ __forceinline__ int p1_ap16_o(int lm, int a, int c) { return (lm * 16 + a) * 16 + c; }

struct TcW2vt16 {
    TcW l1;               // C1[l]: [S][SNP][16], Wp[l]: [16][16], W1: [32][32], l1.rc = rc1
    float rc2;            // Layer 2 cutoff (rc >= rc1)
    const void* WxT;      // [32][8]
    const void* Wx;       // [16][32]
    const void* WvT;      // [16][2*CV]
    const void* Wv;       // [16][16]
    const void* Wv1T;     // [NS][2*CV]
    const void* Wv1;      // [16][NS]
    const void* WvcT;     // [max(16,NC)][2*CV]
    const void* Wvc;      // [16][NC]
    const void* WvqT;     // [max(16,NC)][2*CV]
    const void* Wvq;      // [16][NC]
    const void* W3T;      // [32 + D2P][32]
    const void* W3;       // [32][32 + D2P]
    const float* bx;      // [S * CV]
    const float* alpha2;  // [S * 32]
    const float* u2;      // [S * 32]
    // Optional P1 (PR = 8, L = 2):
    const void* WpiT[3];   // [16][16]
    const void* Wpi[3];    // [16][16]
    const void* WpoT[3];   // [KP][16] (KP=32 for l=0,2; KP=16 for l=1)
    const void* Wpo[3];    // [16][nout*8] (24 for l=0,2; 16 for l=1)
    const void* WlinPT[3]; // [16][16]
    const void* WlinP[3];  // [16][16]
};

struct TcB2vt16Bufs {
    __half* dGh;     // [ntile * G_H]
    __half* dGl;     // [ntile * G_H]
    float* dFeat;    // [ntile * 4 * 4 * 32]
    float* dF0;      // [ntile * 4 * 32]
    float* dSilud;   // [ntile * 4 * 4 * 32]
    uint32_t* dHhh;  // [ntile * 2 * 4 * 32]
    uint32_t* dHhl;  // [ntile * 2 * 4 * 32]
    float* dHb;      // [ntile * 4 * 4 * 32]
    float* dSend;    // [N * 4 * CV]
    float* dMb;      // [N * 4 * CV]
    float* dVr;      // [N * 3 * CV]
    float* dVrb;     // [N * 3 * CV]
};

// ========================================================================= Kernel 1: Compact L1 (C=16, K2=8, H=32) + On-Chip P1 (PR=0|8)
template <int L, int S, int NW, int PE, int PD, int CV, int NB = 8, int PR = 0>
__global__ void __launch_bounds__(NW * 32) kt_b2vt16_k1(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2vt16 w2,
    const int* __restrict__ row1, const float4* __restrict__ vec4_1, float* __restrict__ Eml, TcB2vt16Bufs b) {
    using Sh = TcShape16<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, DK = Sh::DK, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr int PWH = b2vt16_per_warp_h<L, S, NB, PR>();
    constexpr int M2 = 4 * CV;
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
        if (i >= 0) { my0 = __ldg(row1 + i); my1 = __ldg(row1 + i + 1); }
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
            const float4 v = __ldg(vec4_1 + cc + lane);
            const unsigned meta = __float_as_uint(v.w);
            r.x = v.x; r.y = v.y; r.z = v.z;
            r.s = (int)(meta & 7u);
        }
    };

    // 1. L1 edges (split-list row1, r < rc1) -> G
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
    // Save swizzled G to global for K3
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

    // 2. Dense forward (C=16, K2=8, H=32) + optional 100%-on-chip P1 (PR=8)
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

    float F0 = 1.0f, F1a = 0.0f, F1 = 1.0f, F1b = 0.0f;
    uint32_t xnh[DK][4], xnl[DK][4];
    constexpr int NVT = (2 * CV) / 8;  // 1 (CV=4) or 2 (CV=8)

    if constexpr (PR == 0) {
        float* sVraw = reinterpret_cast<float*>(st.b);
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
                float P[2][4];
                load_PQ(l, A, P);
#pragma unroll
                for (int e = 0; e < 4; ++e) feat[CT + (l - 1)][e] += P[0][e] * P[1][e];
                if (l == 1) {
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
        // Write softnormed vs (into dSend[CV..]) and vr (into dVr)
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            if constexpr (CV == 8) {
                const float s00 = sVraw[((m * 2 + 0) * 4 + 0) * 32 + lane], s01 = sVraw[((m * 2 + 0) * 4 + 1) * 32 + lane];
                const float s02 = sVraw[((m * 2 + 0) * 4 + 2) * 32 + lane], s03 = sVraw[((m * 2 + 0) * 4 + 3) * 32 + lane];
                const float r00 = sVraw[((m * 2 + 1) * 4 + 0) * 32 + lane], r01 = sVraw[((m * 2 + 1) * 4 + 1) * 32 + lane];
                const float r02 = sVraw[((m * 2 + 1) * 4 + 2) * 32 + lane], r03 = sVraw[((m * 2 + 1) * 4 + 3) * 32 + lane];
                if (ia0 >= 0) {
                    *reinterpret_cast<float2*>(b.dSend + (size_t)ia0 * M2 + CV + m * 8 + 2 * t4) = make_float2(s00 * F0, s01 * F0);
                    *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 8 + 2 * t4) = make_float2(r00 * F0, r01 * F0);
                }
                if (ia1 >= 0) {
                    *reinterpret_cast<float2*>(b.dSend + (size_t)ia1 * M2 + CV + m * 8 + 2 * t4) = make_float2(s02 * F1, s03 * F1);
                    *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 8 + 2 * t4) = make_float2(r02 * F1, r03 * F1);
                }
            } else {
                const float v00 = sVraw[(m * 4 + 0) * 32 + lane], v01 = sVraw[(m * 4 + 1) * 32 + lane];
                const float v02 = sVraw[(m * 4 + 2) * 32 + lane], v03 = sVraw[(m * 4 + 3) * 32 + lane];
                if (t4 < 2) {
                    if (ia0 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia0 * M2 + CV + m * 4 + 2 * t4) = make_float2(v00 * F0, v01 * F0);
                    if (ia1 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia1 * M2 + CV + m * 4 + 2 * t4) = make_float2(v02 * F1, v03 * F1);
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
        // 100%-On-Chip P1 (PR=8, L=2, C=16): ZERO HBM spill!
        static_assert(L == 2 && PR == 8, "C16 on-chip P1 supports L==2, PR==8");
        float* sAp = reinterpret_cast<float*>(sGl + Sh::G_H);       // [9 * 16 * 16]
        float* sPu = sAp + 9 * 16 * 16;                              // [9 * 16 * 16]
        float* sPb = sPu + 9 * 16 * (2 * PR);                        // [24 * 16 * 8]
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
                *reinterpret_cast<float2*>(sAp + p1_ap16_o(lm, g8, 8 * j + 2 * t4)) = make_float2(A[j][0], A[j][1]);
                *reinterpret_cast<float2*>(sAp + p1_ap16_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(A[j][2], A[j][3]);
            }
            float U[2][4], Ux[2][4];
            zero(U); zero(Ux);
            uint32_t ah[4], al[4];
            frag<PD>(A[0], A[1], ah, al);
#pragma unroll
            for (int j = 0; j < 2; ++j) mma_w<PD>(U[j], Ux[j], ah, al, ldw<PD>(w2.WpiT[l], j * 32 + lane));
            fin(U, Ux);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = 8 * j + 2 * t4;
                *reinterpret_cast<float2*>(sPu + p1_pu_o<PR>(lm, g8, c)) = make_float2(U[j][0], U[j][1]);
                *reinterpret_cast<float2*>(sPu + p1_pu_o<PR>(lm, g8 + 8, c)) = make_float2(U[j][2], U[j][3]);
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
        for (int lm = 0; lm < 9; ++lm) {
            for (int c = 2 * t4; c < 16; c += 8) {
                float2 v0 = *reinterpret_cast<float2*>(sPu + p1_pu_o<PR>(lm, g8, c));
                float2 v1 = *reinterpret_cast<float2*>(sPu + p1_pu_o<PR>(lm, g8 + 8, c));
                *reinterpret_cast<float2*>(sPu + p1_pu_o<PR>(lm, g8, c)) = make_float2(v0.x * F0, v0.y * F0);
                *reinterpret_cast<float2*>(sPu + p1_pu_o<PR>(lm, g8 + 8, c)) = make_float2(v1.x * F1, v1.y * F1);
            }
        }
        __syncwarp();
        for (int idx = lane; idx < 16 * PR; idx += 32) eval_p1_one<PR>(sPu, sPb, idx / PR, idx % PR);
        __syncwarp();
        float feat[DT][4];
        zero(feat);
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            const int nout = (l == 1) ? 2 : 3;
            const int nks = (nout * PR + 15) / 16;  // 1 (l=1) or 2 (l=0,2)
            float Ah[CT][4], Ap[CT][4], Apx[CT][4];
            zero(Ap); zero(Apx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 r0 = *reinterpret_cast<const float2*>(sAp + p1_ap16_o(lm, g8, 8 * j + 2 * t4));
                const float2 r1 = *reinterpret_cast<const float2*>(sAp + p1_ap16_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ah[j][0] = r0.x * F0; Ah[j][1] = r0.y * F0; Ah[j][2] = r1.x * F1; Ah[j][3] = r1.y * F1;
            }
            {
                uint32_t ah[4], al[4];
                frag<PD>(Ah[0], Ah[1], ah, al);
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ap[j], Apx[j], ah, al, ldw<PD>(w2.WlinPT[l], j * 32 + lane));
            }
            for (int ks = 0; ks < nks; ++ks) {
                const int co = 16 * ks;
                const float2 a0 = *reinterpret_cast<const float2*>(sPb + p1_pb_o<PR>(lm, g8, co + 2 * t4));
                const float2 a1 = *reinterpret_cast<const float2*>(sPb + p1_pb_o<PR>(lm, g8 + 8, co + 2 * t4));
                float p0[4] = {a0.x, a0.y, a1.x, a1.y}, p1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (co + 8 < nout * PR) {
                    const float2 b0 = *reinterpret_cast<const float2*>(sPb + p1_pb_o<PR>(lm, g8, co + 8 + 2 * t4));
                    const float2 b1 = *reinterpret_cast<const float2*>(sPb + p1_pb_o<PR>(lm, g8 + 8, co + 8 + 2 * t4));
                    p1[0] = b0.x; p1[1] = b0.y; p1[2] = b1.x; p1[3] = b1.y;
                }
                uint32_t ah[4], al[4];
                frag<PD>(p0, p1, ah, al);
                const size_t pbo = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ap[j], Apx[j], ah, al, ldw<PD>(w2.WpoT[l], pbo + j * 32));
            }
            fin(Ap, Apx);
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < CT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) feat[j][e] = Ap[j][e];
            } else {
                float P[2][4];
                load_PQ(l, Ap, P);
#pragma unroll
                for (int e = 0; e < 4; ++e) feat[CT + (l - 1)][e] += P[0][e] * P[1][e];
                if (l == 1) {
                    const int m = lm - 1;
                    float vr_t[NVT][4], vx[NVT][4];
                    zero(vr_t); zero(vx);
                    uint32_t ah[4], al[4];
                    frag<PD>(Ap[0], Ap[1], ah, al);
#pragma unroll
                    for (int j = 0; j < NVT; ++j) mma_w<PD>(vr_t[j], vx[j], ah, al, ldw<PD>(w2.WvT, j * 32 + lane));
                    fin(vr_t, vx);
                    if constexpr (CV == 8) {
                        if (ia0 >= 0) {
                            *reinterpret_cast<float2*>(b.dSend + (size_t)ia0 * M2 + CV + m * 8 + 2 * t4) = make_float2(vr_t[0][0], vr_t[0][1]);
                            *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 8 + 2 * t4) = make_float2(vr_t[1][0], vr_t[1][1]);
                        }
                        if (ia1 >= 0) {
                            *reinterpret_cast<float2*>(b.dSend + (size_t)ia1 * M2 + CV + m * 8 + 2 * t4) = make_float2(vr_t[0][2], vr_t[0][3]);
                            *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 8 + 2 * t4) = make_float2(vr_t[1][2], vr_t[1][3]);
                        }
                    } else {
                        if (t4 < 2) {
                            if (ia0 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia0 * M2 + CV + m * 4 + 2 * t4) = make_float2(vr_t[0][0], vr_t[0][1]);
                            if (ia1 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia1 * M2 + CV + m * 4 + 2 * t4) = make_float2(vr_t[0][2], vr_t[0][3]);
                        } else {
                            if (ia0 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)) = make_float2(vr_t[0][0], vr_t[0][1]);
                            if (ia1 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)) = make_float2(vr_t[0][2], vr_t[0][3]);
                        }
                    }
                }
            }
        }
        // P1 output Ap is already post-softnorm, so feat is ready directly!
        float* ft = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) {
            const int j0 = 2 * ks, j1 = 2 * ks + 1;
            frag<PD>(feat[j0], feat[j1], xnh[ks], xnl[ks]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                ft[(j0 * 4 + e) * 32] = feat[j0][e];
                ft[(j1 * 4 + e) * 32] = feat[j1][e];
            }
        }
    }

    // 3. Head 1 (H = 32 -> 4 n-tiles, 2 k-steps!) -> E1, dSilud, dHhh/dHhl, xm = h1 @ WxT + bx
    const float* al1 = w.alpha + zt * kH16;
    const float* u1 = w.u + zt * kH16;
    float z1[4][4], z1x[4][4];
    zero(z1); zero(z1x);
#pragma unroll
    for (int ks = 0; ks < DK; ++ks) {
        const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(z1[j], z1x[j], xnh[ks], xnl[ks], ldw<PD>(w.W1T, pb + j * 32));
    }
    fin(z1, z1x);

    float e0 = 0.0f, e1 = 0.0f;
    float h1[4][4];
    float* sdDst = b.dSilud + (size_t)tile * 4 * 4 * 32 + lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int h = 8 * j + 2 * t4 + c;
            const float a1 = __ldg(al1 + h), u1v = __ldg(u1 + h);
            float sa0, da0, sa1, da1;
            silu_fast(z1[j][c] + a1, sa0, da0);
            silu_fast(z1[j][2 + c] + a1, sa1, da1);
            h1[j][c] = sa0; h1[j][2 + c] = sa1;
            e0 += u1v * sa0; e1 += u1v * sa1;
            sdDst[(j * 4 + c) * 32] = da0;
            sdDst[(j * 4 + 2 + c) * 32] = da1;
        }
    }
    e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
    e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
    if (t4 == 0) {
        if (ia0 >= 0) Eml[ia0] = w.scale * e0;
        if (ia1 >= 0) Eml[ia1] = w.scale * e1;
    }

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

    // xm = h1 @ WxT + bx -> dSend[0..CV-1]
    float xm[1][4], xmx[1][4];
    zero(xm); zero(xmx);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) mma_w<PD>(xm[0], xmx[0], hh[ks], hl[ks], ldw<PD>(w2.WxT, ks * 32 + lane));
    fin(xm, xmx);
    const float* bx = w2.bx + zt * CV;
    if (2 * t4 < CV) {
        const float b0 = __ldg(bx + 2 * t4), b1 = __ldg(bx + 2 * t4 + 1);
        if (ia0 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia0 * M2 + 2 * t4) = make_float2(xm[0][0] + b0, xm[0][1] + b1);
        if (ia1 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia1 * M2 + 2 * t4) = make_float2(xm[0][2] + b0, xm[0][3] + b1);
    }
}

// ========================================================================= Kernel 2: 3-Kernel All-TC B2-VT v4 (H=32, ZERO k2b, ZERO dMvt!)
template <int CV, int NB2>
struct B2vt16K2Smem {
    static constexpr int M2 = 4 * CV;
    static constexpr int NS = 2 * NB2 * CV;
    static constexpr int NC = NB2 * CV;
    static constexpr int D2F = NS + 5 * CV;
    static constexpr int D2P = ((D2F + 15) / 16) * 16;
    static constexpr int V1_STR = NS;
    static constexpr int VC_STR = (NC < 16) ? 16 : NC;
    union {
        struct {
            __half sBh[32][16];
            __half sBl[32][16];
            __half sMh[32][M2];
            __half sMl[32][M2];
            __half sDh[16][M2];   // Pass 2: sdM high half
            __half sDl[16][M2];   // Pass 2: sdM low half
            float sOut[32][M2];   // Pass 2: TC output staging (dm_e or S_e)
        } mma;
        struct {
            float sMa[16][M2];
        } dec;
        float sPQ[16][22 * CV];   // Live ONLY between Pass 1 end and Pass 2 edge loop!
    } u;
    float sM[16][D2P];
    float sV1[3][16][V1_STR];
    float sVc[3][16][VC_STR];
    float sVq[5][16][VC_STR];
};

template <int CV, int NB2, int NW>
__host__ __device__ constexpr size_t b2vt16_k2_smem() {
    return (size_t)NW * sizeof(B2vt16K2Smem<CV, NB2>);
}

template <int PE, int PD, int CV, int NB2, int NW, int ASM>
__global__ void __launch_bounds__(NW * 32) kt_b2vt16_k2(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2vt16 w2,
    const int* __restrict__ row, const float4* __restrict__ vec4,
    const float* __restrict__ sw, float* __restrict__ Eml, TcB2vt16Bufs b,
    float* __restrict__ g, float* __restrict__ F) {
    using Sm = B2vt16K2Smem<CV, NB2>;
    constexpr int M2 = Sm::M2, NS = Sm::NS, NC = Sm::NC, D2F = Sm::D2F, D2P = Sm::D2P;
    constexpr int NM = M2 / 8;        // 2 (CV=4) or 4 (CV=8)
    constexpr int K2S = D2P / 16;
    constexpr int W3_NT = (kH16 + D2P) / 8;  // (32 + D2P) / 8
    constexpr unsigned FULL = 0xffffffffu;
    constexpr float IS2 = 0.70710678118654752440f, IS6 = 0.40824829046386301637f;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    Sm& sm = reinterpret_cast<Sm*>(smem_raw)[wid];
    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;

    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        const int i = ta[lane];
        myi = i;
        if (i >= 0) { my0 = __ldg(row + i); my1 = __ldg(row + i + 1); }
    }
    const float irc2 = 1.0f / w2.rc2, warp = w2.l1.warp;
    auto rad2 = [&](float r, float (&phi)[NB2], float (&dphi)[NB2]) {
        float t = fminf(fmaxf(r * irc2, 0.0f), 1.0f);
        const float t2 = t * t, t4_ = t2 * t2, t5 = t4_ * t, t6 = t5 * t, t7 = t6 * t;
        const float env = (t < 1.0f) ? (1.0f - 21.0f * t5 + 35.0f * t6 - 15.0f * t7) : 0.0f;
        const float denv = (t < 1.0f) ? (-105.0f * t4_ + 210.0f * t5 - 105.0f * t6) : 0.0f;
        const float den = 1.0f + warp * t, iden = 1.0f / den;
        const float x = 2.0f * (1.0f + warp) * t * iden - 1.0f, dx = 2.0f * (1.0f + warp) * iden * iden;
        float tm2 = 1.0f, tm1 = x, dm2 = 0.0f, dm1 = 1.0f;
#pragma unroll
        for (int n = 0; n < NB2; ++n) {
            float tn, dn;
            if (n == 0) { tn = 1.0f; dn = 0.0f; }
            else if (n == 1) { tn = x; dn = 1.0f; }
            else {
                tn = 2.0f * x * tm1 - tm2;
                dn = 2.0f * tm1 + 2.0f * x * dm1 - dm2;
                tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
            }
            phi[n] = tn * env;
            dphi[n] = (dn * dx * env + tn * denv) * irc2;
        }
    };

    // ======================================================== PASS 1: TC gather M_a + O(3) decomp
    for (int a = 0; a < 16; ++a) {
        const int ia = __shfl_sync(FULL, myi, a);
        const int e0 = __shfl_sync(FULL, my0, a), e1 = __shfl_sync(FULL, my1, a);
        float M[NM][4], Mx[NM][4];
        zero(M); zero(Mx);
        if (ia >= 0) {
            for (int c = e0; c < e1; c += 32) {
                const int ne = min(32, e1 - c);
                float be[16];
#pragma unroll
                for (int p = 0; p < 16; ++p) be[p] = 0.0f;
                int j_snd = -1;
                if (lane < ne) {
                    const float4 v = __ldg(vec4 + c + lane);
                    j_snd = (int)(__float_as_uint(v.w) >> 3);
                    const float r = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
                    const float ir = 1.0f / r;
                    const float ux = v.x * ir, uy = v.y * ir, uz = v.z * ir;
                    float phi[NB2], dphi[NB2];
                    rad2(r, phi, dphi);
#pragma unroll
                    for (int n = 0; n < NB2; ++n) {
                        be[4 * n + 0] = phi[n];
                        be[4 * n + 1] = phi[n] * ux;
                        be[4 * n + 2] = phi[n] * uy;
                        be[4 * n + 3] = phi[n] * uz;
                    }
                }
#pragma unroll
                for (int p = 0; p < 16; p += 2) {
                    uint32_t h, l;
                    split<PE>(be[p], be[p + 1], h, l);
                    *reinterpret_cast<uint32_t*>(&sm.u.mma.sBh[lane][p]) = h;
                    if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(&sm.u.mma.sBl[lane][p]) = l;
                }
                const float* mj_ptr = (j_snd >= 0) ? (b.dSend + (size_t)j_snd * M2) : nullptr;
#pragma unroll
                for (int q = 0; q < M2; q += 2) {
                    float m0 = 0.0f, m1 = 0.0f;
                    if (mj_ptr) {
                        const float2 v2 = __ldg(reinterpret_cast<const float2*>(mj_ptr + q));
                        m0 = v2.x; m1 = v2.y;
                    }
                    uint32_t h, l;
                    split<PE>(m0, m1, h, l);
                    *reinterpret_cast<uint32_t*>(&sm.u.mma.sMh[lane][q]) = h;
                    if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(&sm.u.mma.sMl[lane][q]) = l;
                }
                __syncwarp();
                const int nks = (ne + 15) >> 4;
                for (int ks = 0; ks < nks; ++ks) {
                    uint32_t ah[4], al[4];
                    const int ea = 16 * ks + r8 + 8 * (mat >> 1), la = 8 * (mat & 1);
                    ldsm4t(ah, &sm.u.mma.sBh[ea][la]);
                    if constexpr (PE >= 2) ldsm4t(al, &sm.u.mma.sBl[ea][la]);
                    const int eb = 16 * ks + r8 + 8 * (mat & 1);
#pragma unroll
                    for (int jp = 0; jp < NM / 2; ++jp) {
                        uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                        const int sb = 16 * jp + 8 * (mat >> 1);
                        ldsm4t(bh, &sm.u.mma.sMh[eb][sb]);
                        if constexpr (PE >= 3) ldsm4t(bl, &sm.u.mma.sMl[eb][sb]);
                        mma_p<PE>(M[2 * jp], Mx[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                        mma_p<PE>(M[2 * jp + 1], Mx[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                    }
                }
                __syncwarp();
            }
        }
        fin(M, Mx);
#pragma unroll
        for (int j = 0; j < NM; ++j) {
            const int q = 8 * j + 2 * t4;
            sm.u.dec.sMa[g8][q] = M[j][0]; sm.u.dec.sMa[g8][q + 1] = M[j][1];
            sm.u.dec.sMa[g8 + 8][q] = M[j][2]; sm.u.dec.sMa[g8 + 8][q + 1] = M[j][3];
        }
        __syncwarp();
        for (int idx = lane; idx < NC; idx += 32) {
            const int n = idx / CV, k = idx % CV;
            sm.sM[a][idx] = sm.u.dec.sMa[4 * n + 0][k];
            sm.sV1[0][a][idx] = sm.u.dec.sMa[4 * n + 1][k];
            sm.sV1[1][a][idx] = sm.u.dec.sMa[4 * n + 2][k];
            sm.sV1[2][a][idx] = sm.u.dec.sMa[4 * n + 3][k];
            const int idx_s = NC + idx;
            sm.sV1[0][a][idx_s] = sm.u.dec.sMa[4 * n + 0][CV + 0 * CV + k];
            sm.sV1[1][a][idx_s] = sm.u.dec.sMa[4 * n + 0][CV + 1 * CV + k];
            sm.sV1[2][a][idx_s] = sm.u.dec.sMa[4 * n + 0][CV + 2 * CV + k];
            const float t00 = sm.u.dec.sMa[4 * n + 1][CV + 0 * CV + k];
            const float t01 = sm.u.dec.sMa[4 * n + 1][CV + 1 * CV + k];
            const float t02 = sm.u.dec.sMa[4 * n + 1][CV + 2 * CV + k];
            const float t10 = sm.u.dec.sMa[4 * n + 2][CV + 0 * CV + k];
            const float t11 = sm.u.dec.sMa[4 * n + 2][CV + 1 * CV + k];
            const float t12 = sm.u.dec.sMa[4 * n + 2][CV + 2 * CV + k];
            const float t20 = sm.u.dec.sMa[4 * n + 3][CV + 0 * CV + k];
            const float t21 = sm.u.dec.sMa[4 * n + 3][CV + 1 * CV + k];
            const float t22 = sm.u.dec.sMa[4 * n + 3][CV + 2 * CV + k];
            sm.sM[a][idx_s] = t00 + t11 + t22;
            sm.sVc[0][a][idx] = t12 - t21;
            sm.sVc[1][a][idx] = t20 - t02;
            sm.sVc[2][a][idx] = t01 - t10;
            sm.sVq[0][a][idx] = (t01 + t10) * IS2;
            sm.sVq[1][a][idx] = (t02 + t20) * IS2;
            sm.sVq[2][a][idx] = (t12 + t21) * IS2;
            sm.sVq[3][a][idx] = (t00 - t11) * IS2;
            sm.sVq[4][a][idx] = (2.0f * t22 - t00 - t11) * IS6;
        }
        __syncwarp();
    }

    // ======================================================== TC Wv1/Wvc/Wvq forward (16 atoms at once, unroll 1!)
    {
        constexpr int NVT = (2 * CV) / 8;
        constexpr int KS_S = NS / 16;
        constexpr int KS_C = (NC + 15) / 16;
#pragma unroll 1
        for (int m = 0; m < 3; ++m) {
            float pq[NVT][4], pqx[NVT][4];
            zero(pq); zero(pqx);
#pragma unroll
            for (int ks = 0; ks < KS_S; ++ks) {
                const int c0 = 16 * ks + 2 * t4;
                float v0[4] = {sm.sV1[m][g8][c0], sm.sV1[m][g8][c0 + 1], sm.sV1[m][g8 + 8][c0], sm.sV1[m][g8 + 8][c0 + 1]};
                float v1[4] = {sm.sV1[m][g8][c0 + 8], sm.sV1[m][g8][c0 + 9], sm.sV1[m][g8 + 8][c0 + 8], sm.sV1[m][g8 + 8][c0 + 9]};
                uint32_t ah[4], al[4];
                frag<PD>(v0, v1, ah, al);
                const size_t pb = (size_t)ks * NVT * 32 + lane;
#pragma unroll
                for (int j = 0; j < NVT; ++j) mma_w<PD>(pq[j], pqx[j], ah, al, ldw<PD>(w2.Wv1T, pb + j * 32));
            }
            fin(pq, pqx);
#pragma unroll
            for (int j = 0; j < NVT; ++j) {
                const int col = m * 2 * CV + 8 * j + 2 * t4;
                sm.u.sPQ[g8][col] = pq[j][0]; sm.u.sPQ[g8][col + 1] = pq[j][1];
                sm.u.sPQ[g8 + 8][col] = pq[j][2]; sm.u.sPQ[g8 + 8][col + 1] = pq[j][3];
            }
        }
#pragma unroll 1
        for (int m = 0; m < 3; ++m) {
            float pq[NVT][4], pqx[NVT][4];
            zero(pq); zero(pqx);
#pragma unroll
            for (int ks = 0; ks < KS_C; ++ks) {
                const int c0 = 16 * ks + 2 * t4;
                float v0[4] = {sm.sVc[m][g8][c0], sm.sVc[m][g8][c0 + 1], sm.sVc[m][g8 + 8][c0], sm.sVc[m][g8 + 8][c0 + 1]};
                float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (NC >= 16) {
                    v1[0] = sm.sVc[m][g8][c0 + 8]; v1[1] = sm.sVc[m][g8][c0 + 9];
                    v1[2] = sm.sVc[m][g8 + 8][c0 + 8]; v1[3] = sm.sVc[m][g8 + 8][c0 + 9];
                }
                uint32_t ah[4], al[4];
                frag<PD>(v0, v1, ah, al);
                const size_t pb = (size_t)ks * NVT * 32 + lane;
#pragma unroll
                for (int j = 0; j < NVT; ++j) mma_w<PD>(pq[j], pqx[j], ah, al, ldw<PD>(w2.WvcT, pb + j * 32));
            }
            fin(pq, pqx);
#pragma unroll
            for (int j = 0; j < NVT; ++j) {
                const int col = (3 + m) * 2 * CV + 8 * j + 2 * t4;
                sm.u.sPQ[g8][col] = pq[j][0]; sm.u.sPQ[g8][col + 1] = pq[j][1];
                sm.u.sPQ[g8 + 8][col] = pq[j][2]; sm.u.sPQ[g8 + 8][col + 1] = pq[j][3];
            }
        }
#pragma unroll 1
        for (int m = 0; m < 5; ++m) {
            float pq[NVT][4], pqx[NVT][4];
            zero(pq); zero(pqx);
#pragma unroll
            for (int ks = 0; ks < KS_C; ++ks) {
                const int c0 = 16 * ks + 2 * t4;
                float v0[4] = {sm.sVq[m][g8][c0], sm.sVq[m][g8][c0 + 1], sm.sVq[m][g8 + 8][c0], sm.sVq[m][g8 + 8][c0 + 1]};
                float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (NC >= 16) {
                    v1[0] = sm.sVq[m][g8][c0 + 8]; v1[1] = sm.sVq[m][g8][c0 + 9];
                    v1[2] = sm.sVq[m][g8 + 8][c0 + 8]; v1[3] = sm.sVq[m][g8 + 8][c0 + 9];
                }
                uint32_t ah[4], al[4];
                frag<PD>(v0, v1, ah, al);
                const size_t pb = (size_t)ks * NVT * 32 + lane;
#pragma unroll
                for (int j = 0; j < NVT; ++j) mma_w<PD>(pq[j], pqx[j], ah, al, ldw<PD>(w2.WvqT, pb + j * 32));
            }
            fin(pq, pqx);
#pragma unroll
            for (int j = 0; j < NVT; ++j) {
                const int col = (6 + m) * 2 * CV + 8 * j + 2 * t4;
                sm.u.sPQ[g8][col] = pq[j][0]; sm.u.sPQ[g8][col + 1] = pq[j][1];
                sm.u.sPQ[g8 + 8][col] = pq[j][2]; sm.u.sPQ[g8 + 8][col + 1] = pq[j][3];
            }
        }
        __syncwarp();
        for (int o = lane; o < 16 * CV; o += 32) {
            const int a = o / CV, k = o % CV;
            const int ia = ta[a];
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f;
            for (int m = 0; m < 3; ++m) {
                const float rv = (ia >= 0) ? __ldg(b.dVr + ((size_t)ia * 3 + m) * CV + k) : 0.0f;
                const float p1 = sm.u.sPQ[a][m * 2 * CV + k], q1 = sm.u.sPQ[a][m * 2 * CV + CV + k];
                const float pc = sm.u.sPQ[a][(3 + m) * 2 * CV + k], qc = sm.u.sPQ[a][(3 + m) * 2 * CV + CV + k];
                f0 += p1 * q1; f1 += rv * p1; f2 += rv * q1; f3 += pc * qc;
            }
            for (int m = 0; m < 5; ++m) {
                const float pq = sm.u.sPQ[a][(6 + m) * 2 * CV + k], qq = sm.u.sPQ[a][(6 + m) * 2 * CV + CV + k];
                f4 += pq * qq;
            }
            sm.sM[a][NS + 0 * CV + k] = f0; sm.sM[a][NS + 1 * CV + k] = f1;
            sm.sM[a][NS + 2 * CV + k] = f2; sm.sM[a][NS + 3 * CV + k] = f3;
            sm.sM[a][NS + 4 * CV + k] = f4;
        }
        for (int o = lane; o < 16 * (D2P - D2F); o += 32) {
            const int a = o / (D2P - D2F), c = D2F + o % (D2P - D2F);
            sm.sM[a][c] = 0.0f;
        }
        __syncwarp();
    }

    // ======================================================== HEAD 2: TC forward + backward (H=32 -> 2 k-steps!)
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const uint32_t* hhSrc = b.dHhh + (size_t)tile * 2 * 4 * 32 + lane;
    const uint32_t* hlSrc = b.dHhl + (size_t)tile * 2 * 4 * 32 + lane;
    float z2[4][4], z2x[4][4];
    zero(z2); zero(z2x);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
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
        float m0[4] = {sm.sM[g8][c0], sm.sM[g8][c0 + 1], sm.sM[g8 + 8][c0], sm.sM[g8 + 8][c0 + 1]};
        float m1[4] = {sm.sM[g8][c0 + 8], sm.sM[g8][c0 + 9], sm.sM[g8 + 8][c0 + 8], sm.sM[g8 + 8][c0 + 9]};
        uint32_t ah[4], al[4];
        frag<PD>(m0, m1, ah, al);
        const size_t pb = (size_t)(2 + ks) * 4 * 32 + lane;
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
    const float* u1 = w2.l1.u + zt * kH16;
    float* hbDst = b.dHb + (size_t)tile * 4 * 4 * 32 + lane;
    {
        float hb[4][4], hbx[4][4];
        zero(hb); zero(hbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = (size_t)ks * W3_NT * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], zh[ks], zl[ks], ldw<PD>(w2.W3, pb + j * 32));
        }
        fin(hb, hbx);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h = 8 * j + 2 * t4;
            const float u0_ = __ldg(u1 + h), u1_ = __ldg(u1 + h + 1);
            hbDst[(j * 4 + 0) * 32] = hb[j][0] + sc * sw0 * u0_;
            hbDst[(j * 4 + 1) * 32] = hb[j][1] + sc * sw0 * u1_;
            hbDst[(j * 4 + 2) * 32] = hb[j][2] + sc * sw1 * u0_;
            hbDst[(j * 4 + 3) * 32] = hb[j][3] + sc * sw1 * u1_;
        }
    }
    // mb = Z2b @ W3[:, 32..32+D2P-1] -> sm.sM
#pragma unroll
    for (int jb = 0; jb < 2 * K2S; jb += 4) {
        float mb[4][4], mbx[4][4];
        zero(mb); zero(mbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = ((size_t)ks * W3_NT + 4 + jb) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (jb + j < 2 * K2S) mma_w<PD>(mb[j], mbx[j], zh[ks], zl[ks], ldw<PD>(w2.W3, pb + j * 32));
        }
        fin(mb, mbx);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (jb + j < 2 * K2S) {
                const int c = 8 * (jb + j) + 2 * t4;
                sm.sM[g8][c] = mb[j][0]; sm.sM[g8][c + 1] = mb[j][1];
                sm.sM[g8 + 8][c] = mb[j][2]; sm.sM[g8 + 8][c + 1] = mb[j][3];
            }
    }
    __syncwarp();

    // ======================================================== PASS 2: inv_bwd + TC Wv_bwd + IN-KERNEL TC SCATTER (ZERO k2b!)
    for (int o = lane; o < 16 * CV; o += 32) {
        const int a = o / CV, k = o % CV;
        const int ia = ta[a];
        if (ia < 0) continue;
        const float g0 = sm.sM[a][NS + 0 * CV + k];
        const float g1 = sm.sM[a][NS + 1 * CV + k];
        const float g2 = sm.sM[a][NS + 2 * CV + k];
        const float g3 = sm.sM[a][NS + 3 * CV + k];
        const float g4 = sm.sM[a][NS + 4 * CV + k];
        for (int m = 0; m < 3; ++m) {
            const float rv = __ldg(b.dVr + ((size_t)ia * 3 + m) * CV + k);
            const float p1 = sm.u.sPQ[a][m * 2 * CV + k], q1 = sm.u.sPQ[a][m * 2 * CV + CV + k];
            const float pc = sm.u.sPQ[a][(3 + m) * 2 * CV + k], qc = sm.u.sPQ[a][(3 + m) * 2 * CV + CV + k];
            b.dVrb[((size_t)ia * 3 + m) * CV + k] = g1 * p1 + g2 * q1;
            sm.u.sPQ[a][m * 2 * CV + k] = g0 * q1 + g1 * rv;
            sm.u.sPQ[a][m * 2 * CV + CV + k] = g0 * p1 + g2 * rv;
            sm.u.sPQ[a][(3 + m) * 2 * CV + k] = g3 * qc;
            sm.u.sPQ[a][(3 + m) * 2 * CV + CV + k] = g3 * pc;
        }
        for (int m = 0; m < 5; ++m) {
            const float pq = sm.u.sPQ[a][(6 + m) * 2 * CV + k], qq = sm.u.sPQ[a][(6 + m) * 2 * CV + CV + k];
            sm.u.sPQ[a][(6 + m) * 2 * CV + k] = g4 * qq;
            sm.u.sPQ[a][(6 + m) * 2 * CV + CV + k] = g4 * pq;
        }
    }
    __syncwarp();
    {
        constexpr int NT_S = NS / 8;
        constexpr int NT_C = NC / 8;
        auto load_dpq = [&](int slot, uint32_t (&ah)[4], uint32_t (&al)[4]) {
            const int base = slot * 2 * CV + 2 * t4;
            float p0[4] = {sm.u.sPQ[g8][base], sm.u.sPQ[g8][base + 1], sm.u.sPQ[g8 + 8][base], sm.u.sPQ[g8 + 8][base + 1]};
            float p1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (CV == 8) {
                p1[0] = sm.u.sPQ[g8][base + 8]; p1[1] = sm.u.sPQ[g8][base + 9];
                p1[2] = sm.u.sPQ[g8 + 8][base + 8]; p1[3] = sm.u.sPQ[g8 + 8][base + 9];
            }
            frag<PD>(p0, p1, ah, al);
        };
#pragma unroll 1
        for (int m = 0; m < 3; ++m) {
            uint32_t ah[4], al[4];
            load_dpq(m, ah, al);
            float dv[NT_S][4], dvx[NT_S][4];
            zero(dv); zero(dvx);
#pragma unroll
            for (int j = 0; j < NT_S; ++j) mma_w<PD>(dv[j], dvx[j], ah, al, ldw<PD>(w2.Wv1, j * 32 + lane));
            fin(dv, dvx);
#pragma unroll
            for (int j = 0; j < NT_S; ++j) {
                const int col = 8 * j + 2 * t4;
                sm.sV1[m][g8][col] = dv[j][0]; sm.sV1[m][g8][col + 1] = dv[j][1];
                sm.sV1[m][g8 + 8][col] = dv[j][2]; sm.sV1[m][g8 + 8][col + 1] = dv[j][3];
            }
        }
#pragma unroll 1
        for (int m = 0; m < 3; ++m) {
            uint32_t ah[4], al[4];
            load_dpq(3 + m, ah, al);
            float dv[NT_C][4], dvx[NT_C][4];
            zero(dv); zero(dvx);
#pragma unroll
            for (int j = 0; j < NT_C; ++j) mma_w<PD>(dv[j], dvx[j], ah, al, ldw<PD>(w2.Wvc, j * 32 + lane));
            fin(dv, dvx);
#pragma unroll
            for (int j = 0; j < NT_C; ++j) {
                const int col = 8 * j + 2 * t4;
                sm.sVc[m][g8][col] = dv[j][0]; sm.sVc[m][g8][col + 1] = dv[j][1];
                sm.sVc[m][g8 + 8][col] = dv[j][2]; sm.sVc[m][g8 + 8][col + 1] = dv[j][3];
            }
        }
#pragma unroll 1
        for (int m = 0; m < 5; ++m) {
            uint32_t ah[4], al[4];
            load_dpq(6 + m, ah, al);
            float dv[NT_C][4], dvx[NT_C][4];
            zero(dv); zero(dvx);
#pragma unroll
            for (int j = 0; j < NT_C; ++j) mma_w<PD>(dv[j], dvx[j], ah, al, ldw<PD>(w2.Wvq, j * 32 + lane));
            fin(dv, dvx);
#pragma unroll
            for (int j = 0; j < NT_C; ++j) {
                const int col = 8 * j + 2 * t4;
                sm.sVq[m][g8][col] = dv[j][0]; sm.sVq[m][g8][col + 1] = dv[j][1];
                sm.sVq[m][g8 + 8][col] = dv[j][2]; sm.sVq[m][g8 + 8][col + 1] = dv[j][3];
            }
        }
    }
    __syncwarp();

    // Per-atom in-smem decomp_bwd -> sDh/sDl[16, M2] -> 32-edge TC MMA dm_e & S_e -> atomicAdd dMb + F2!
    for (int a = 0; a < 16; ++a) {
        const int ia = __shfl_sync(FULL, myi, a);
        const int e0 = __shfl_sync(FULL, my0, a), e1 = __shfl_sync(FULL, my1, a);
        if (ia < 0 || e0 >= e1) continue;
        // Zero sDh/sDl first if NB2 < 4
        if constexpr (NB2 < 4) {
            for (int o = lane; o < 16 * M2 / 2; o += 32) {
                reinterpret_cast<uint32_t*>(&sm.u.mma.sDh[0][0])[o] = 0u;
                if constexpr (PE >= 2) reinterpret_cast<uint32_t*>(&sm.u.mma.sDl[0][0])[o] = 0u;
            }
            __syncwarp();
        }
        // Build sdM[16, M2] directly into sDh/sDl (pairs of adjacent k -> 32-bit half2 store!)
        auto store_d = [&](int row_p, int col_q, float v0, float v1) {
            uint32_t h, l;
            split<PE>(v0, v1, h, l);
            *reinterpret_cast<uint32_t*>(&sm.u.mma.sDh[row_p][col_q]) = h;
            if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(&sm.u.mma.sDl[row_p][col_q]) = l;
        };
        for (int idx = lane; idx < NC / 2; idx += 32) {
            const int n = (2 * idx) / CV, k = (2 * idx) % CV;
            const int i0 = n * CV + k, i1 = i0 + 1;
            const int is0 = NC + i0, is1 = NC + i1;
            store_d(4 * n + 0, k, sm.sM[a][i0], sm.sM[a][i1]);
            store_d(4 * n + 1, k, sm.sV1[0][a][i0], sm.sV1[0][a][i1]);
            store_d(4 * n + 2, k, sm.sV1[1][a][i0], sm.sV1[1][a][i1]);
            store_d(4 * n + 3, k, sm.sV1[2][a][i0], sm.sV1[2][a][i1]);
            store_d(4 * n + 0, CV + 0 * CV + k, sm.sV1[0][a][is0], sm.sV1[0][a][is1]);
            store_d(4 * n + 0, CV + 1 * CV + k, sm.sV1[1][a][is0], sm.sV1[1][a][is1]);
            store_d(4 * n + 0, CV + 2 * CV + k, sm.sV1[2][a][is0], sm.sV1[2][a][is1]);
            auto tr_c = [&](int ii, float& t00, float& t01, float& t02, float& t10, float& t11, float& t12, float& t20, float& t21, float& t22) {
                const float gtr = sm.sM[a][NC + ii];
                const float cx = sm.sVc[0][a][ii], cy = sm.sVc[1][a][ii], cz = sm.sVc[2][a][ii];
                const float q0 = sm.sVq[0][a][ii] * IS2, q1 = sm.sVq[1][a][ii] * IS2, q2 = sm.sVq[2][a][ii] * IS2;
                const float q3 = sm.sVq[3][a][ii] * IS2, q4 = sm.sVq[4][a][ii] * IS6;
                t00 = gtr + q3 - q4; t11 = gtr - q3 - q4; t22 = gtr + 2.0f * q4;
                t01 = q0 + cz; t10 = q0 - cz;
                t02 = q1 - cy; t20 = q1 + cy;
                t12 = q2 + cx; t21 = q2 - cx;
            };
            float a00, a01, a02, a10, a11, a12, a20, a21, a22;
            float b00, b01, b02, b10, b11, b12, b20, b21, b22;
            tr_c(i0, a00, a01, a02, a10, a11, a12, a20, a21, a22);
            tr_c(i1, b00, b01, b02, b10, b11, b12, b20, b21, b22);
            store_d(4 * n + 1, CV + 0 * CV + k, a00, b00);
            store_d(4 * n + 1, CV + 1 * CV + k, a01, b01);
            store_d(4 * n + 1, CV + 2 * CV + k, a02, b02);
            store_d(4 * n + 2, CV + 0 * CV + k, a10, b10);
            store_d(4 * n + 2, CV + 1 * CV + k, a11, b11);
            store_d(4 * n + 2, CV + 2 * CV + k, a12, b12);
            store_d(4 * n + 3, CV + 0 * CV + k, a20, b20);
            store_d(4 * n + 3, CV + 1 * CV + k, a21, b21);
            store_d(4 * n + 3, CV + 2 * CV + k, a22, b22);
        }
        __syncwarp();

        float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
        for (int c = e0; c < e1; c += 32) {
            const int ne = min(32, e1 - c);
            int j_snd = -1;
            float ir = 0.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f;
            float phi[NB2], dphi[NB2];
            float be[16];
#pragma unroll
            for (int p = 0; p < 16; ++p) be[p] = 0.0f;
            if (lane < ne) {
                const float4 v = __ldg(vec4 + c + lane);
                j_snd = (int)(__float_as_uint(v.w) >> 3);
                const float r = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
                ir = 1.0f / r;
                ux = v.x * ir; uy = v.y * ir; uz = v.z * ir;
                rad2(r, phi, dphi);
#pragma unroll
                for (int n = 0; n < NB2; ++n) {
                    be[4 * n + 0] = phi[n];
                    be[4 * n + 1] = phi[n] * ux;
                    be[4 * n + 2] = phi[n] * uy;
                    be[4 * n + 3] = phi[n] * uz;
                }
            }
#pragma unroll
            for (int p = 0; p < 16; p += 2) {
                uint32_t h, l;
                split<PE>(be[p], be[p + 1], h, l);
                *reinterpret_cast<uint32_t*>(&sm.u.mma.sBh[lane][p]) = h;
                if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(&sm.u.mma.sBl[lane][p]) = l;
            }
            const float* mj_ptr = (j_snd >= 0) ? (b.dSend + (size_t)j_snd * M2) : nullptr;
#pragma unroll
            for (int q = 0; q < M2; q += 2) {
                float m0 = 0.0f, m1 = 0.0f;
                if (mj_ptr) {
                    const float2 v2 = __ldg(reinterpret_cast<const float2*>(mj_ptr + q));
                    m0 = v2.x; m1 = v2.y;
                }
                uint32_t h, l;
                split<PE>(m0, m1, h, l);
                *reinterpret_cast<uint32_t*>(&sm.u.mma.sMh[lane][q]) = h;
                if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(&sm.u.mma.sMl[lane][q]) = l;
            }
            __syncwarp();

            // TC MMA 1: dm_e[32, M2] = B_e[32, 16] @ sdM[16, M2] -> sOut[32][M2] -> atomicAdd(dMb[j])
            const int nks = (ne + 15) >> 4;
            for (int eb = 0; eb < nks; ++eb) {
                uint32_t ah[4], al[4];
                const int er = 16 * eb + r8 + 8 * (mat & 1), ec = 8 * (mat >> 1);
                ldsm4(ah, &sm.u.mma.sBh[er][ec]);
                if constexpr (PE >= 2) ldsm4(al, &sm.u.mma.sBl[er][ec]);
                float dm[NM][4], dmx[NM][4];
                zero(dm); zero(dmx);
#pragma unroll
                for (int jp = 0; jp < NM / 2; ++jp) {
                    uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                    const int dr = r8 + 8 * (mat & 1), dc = 16 * jp + 8 * (mat >> 1);
                    ldsm4t(bh, &sm.u.mma.sDh[dr][dc]);
                    if constexpr (PE >= 3) ldsm4t(bl, &sm.u.mma.sDl[dr][dc]);
                    mma_p<PE>(dm[2 * jp], dmx[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    mma_p<PE>(dm[2 * jp + 1], dmx[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                fin(dm, dmx);
#pragma unroll
                for (int j = 0; j < NM; ++j) {
                    const int q = 8 * j + 2 * t4;
                    sm.u.mma.sOut[16 * eb + g8][q] = dm[j][0]; sm.u.mma.sOut[16 * eb + g8][q + 1] = dm[j][1];
                    sm.u.mma.sOut[16 * eb + g8 + 8][q] = dm[j][2]; sm.u.mma.sOut[16 * eb + g8 + 8][q + 1] = dm[j][3];
                }
            }
            __syncwarp();
            // Coalesced atomicAdd(dMb[j], dm_e): M2 lanes per edge (2 edges/iter for CV=4, 1 edge/iter for CV=8)!
            if constexpr (M2 == 16) {
                const int q16 = lane & 15, h2 = lane >> 4;
                for (int e2 = 0; e2 < ne; e2 += 2) {
                    const int ee = e2 + h2;
                    const int jj = __shfl_sync(FULL, j_snd, ee);
                    if (ee < ne && jj >= 0) atomicAdd(b.dMb + (size_t)jj * 16 + q16, sm.u.mma.sOut[ee][q16]);
                }
            } else {
                for (int ee = 0; ee < ne; ++ee) {
                    const int jj = __shfl_sync(FULL, j_snd, ee);
                    if (jj >= 0) atomicAdd(b.dMb + (size_t)jj * 32 + lane, sm.u.mma.sOut[ee][lane]);
                }
            }
            __syncwarp();

            // TC MMA 2: S_e[32, 16] = M_j[32, M2] @ sdM^T[M2, 16] -> sOut[32][16] -> F2!
            for (int eb = 0; eb < nks; ++eb) {
                float se[2][4], sex[2][4];
                zero(se); zero(sex);
#pragma unroll
                for (int ks = 0; ks < M2 / 16; ++ks) {
                    uint32_t ah[4], al[4], bh[4], bl[4] = {0u, 0u, 0u, 0u};
                    const int er = 16 * eb + r8 + 8 * (mat & 1), ec = 16 * ks + 8 * (mat >> 1);
                    ldsm4(ah, &sm.u.mma.sMh[er][ec]);
                    if constexpr (PE >= 2) ldsm4(al, &sm.u.mma.sMl[er][ec]);
                    const int dr = r8 + 8 * (mat >> 1), dc = 16 * ks + 8 * (mat & 1);
                    ldsm4(bh, &sm.u.mma.sDh[dr][dc]);
                    if constexpr (PE >= 3) ldsm4(bl, &sm.u.mma.sDl[dr][dc]);
                    mma_p<PE>(se[0], sex[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    mma_p<PE>(se[1], sex[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                fin(se, sex);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int p = 8 * j + 2 * t4;
                    sm.u.mma.sOut[16 * eb + g8][p] = se[j][0]; sm.u.mma.sOut[16 * eb + g8][p + 1] = se[j][1];
                    sm.u.mma.sOut[16 * eb + g8 + 8][p] = se[j][2]; sm.u.mma.sOut[16 * eb + g8 + 8][p + 1] = se[j][3];
                }
            }
            __syncwarp();
            if (lane < ne) {
                float s_rad = 0.0f, gux = 0.0f, guy = 0.0f, guz = 0.0f;
#pragma unroll
                for (int n = 0; n < NB2; ++n) {
                    const float s0 = sm.u.mma.sOut[lane][4 * n + 0];
                    const float sv0 = sm.u.mma.sOut[lane][4 * n + 1];
                    const float sv1 = sm.u.mma.sOut[lane][4 * n + 2];
                    const float sv2 = sm.u.mma.sOut[lane][4 * n + 3];
                    s_rad += dphi[n] * (s0 + sv0 * ux + sv1 * uy + sv2 * uz);
                    gux += phi[n] * sv0; guy += phi[n] * sv1; guz += phi[n] * sv2;
                }
                const float gu_u = gux * ux + guy * uy + guz * uz;
                const float fx = s_rad * ux + ir * (gux - gu_u * ux);
                const float fy = s_rad * uy + ir * (guy - gu_u * uy);
                const float fz = s_rad * uz + ir * (guz - gu_u * uz);
                if constexpr (ASM == 0) {
                    const int e = c + lane;
                    g[3 * e + 0] += fx; g[3 * e + 1] += fy; g[3 * e + 2] += fz;
                } else {
                    float* fj = F + 3 * j_snd;
                    atomicAdd(fj, fx); atomicAdd(fj + 1, fy); atomicAdd(fj + 2, fz);
                    rfx += fx; rfy += fy; rfz += fz;
                }
            }
            __syncwarp();
        }
        if constexpr (ASM == 1) {
            rfx += __shfl_xor_sync(FULL, rfx, 16); rfx += __shfl_xor_sync(FULL, rfx, 8);
            rfx += __shfl_xor_sync(FULL, rfx, 4); rfx += __shfl_xor_sync(FULL, rfx, 2); rfx += __shfl_xor_sync(FULL, rfx, 1);
            rfy += __shfl_xor_sync(FULL, rfy, 16); rfy += __shfl_xor_sync(FULL, rfy, 8);
            rfy += __shfl_xor_sync(FULL, rfy, 4); rfy += __shfl_xor_sync(FULL, rfy, 2); rfy += __shfl_xor_sync(FULL, rfy, 1);
            rfz += __shfl_xor_sync(FULL, rfz, 16); rfz += __shfl_xor_sync(FULL, rfz, 8);
            rfz += __shfl_xor_sync(FULL, rfz, 4); rfz += __shfl_xor_sync(FULL, rfz, 2); rfz += __shfl_xor_sync(FULL, rfz, 1);
            if (lane == 0) {
                atomicAdd(F + 3 * ia + 0, -rfx);
                atomicAdd(F + 3 * ia + 1, -rfy);
                atomicAdd(F + 3 * ia + 2, -rfz);
            }
        }
    }
}

// ========================================================================= Kernel 3: Compact L1 rev + On-Chip P1 (PR=0|8) + Split-List edges bwd
template <int L, int S, int NW, int PE, int PD, int CV, int ASM, int NB = 8, int PR = 0>
__global__ void __launch_bounds__(NW * 32) kt_b2vt16_k3(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2vt16 w2,
    const int* __restrict__ row1, const float4* __restrict__ vec4_1,
    float* __restrict__ g, float* __restrict__ F, TcB2vt16Bufs b) {
    using Sh = TcShape16<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS, TS = Sh::TS;
    constexpr int PWH = b2vt16_per_warp_h<L, S, NB, PR>();
    constexpr int M2 = 4 * CV;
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

    // 1. Z1b = dSilud * (dHb + xmb @ Wx) (H = 32 -> 4 n-tiles, 2 k-steps!)
    uint32_t zbh[2][4], zbl[2][4];
    {
        float m0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (2 * t4 < CV) {
            if (ia0 >= 0) {
                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + 2 * t4));
                m0[0] = a0.x; m0[1] = a0.y;
            }
            if (ia1 >= 0) {
                const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + 2 * t4));
                m0[2] = a0.x; m0[3] = a0.y;
            }
        }
        uint32_t mh[4], ml[4];
        frag<PD>(m0, m1, mh, ml);
        const float* hbSrc = b.dHb + (size_t)tile * 4 * 4 * 32 + lane;
        const float* sdSrc = b.dSilud + (size_t)tile * 4 * 4 * 32 + lane;
        float hb[4][4], hbx[4][4];
        zero(hb); zero(hbx);
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], mh, ml, ldw<PD>(w2.Wx, j * 32 + lane));
        fin(hb, hbx);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) hb[j][e] = (hb[j][e] + hbSrc[(j * 4 + e) * 32]) * sdSrc[(j * 4 + e) * 32];
        frag<PD>(hb[0], hb[1], zbh[0], zbl[0]);
        frag<PD>(hb[2], hb[3], zbh[1], zbl[1]);
    }

    // 2. Xb = Z1b @ W1 (DT = 4 tiles)
    float xb[DT][4], xbx[DT][4];
    zero(xb); zero(xbx);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const size_t pb = (size_t)ks * DT * 32 + lane;
#pragma unroll
        for (int j = 0; j < DT; ++j) mma_w<PD>(xb[j], xbx[j], zbh[ks], zbl[ks], ldw<PD>(w.W1, pb + j * 32));
    }
    fin(xb, xbx);

    const float* fsrc = b.dF0 + (size_t)tile * 4 * 32 + lane;
    const float F0 = fsrc[0], F1a = fsrc[32], F1 = fsrc[64], F1b = fsrc[96];

    // Reload swizzled G from global
    {
        constexpr int N4 = Sh::G_H / 8;
        uint4* dstH = reinterpret_cast<uint4*>(sGh);
        const uint4* srcH = reinterpret_cast<const uint4*>(b.dGh + (size_t)tile * Sh::G_H);
        for (int k = lane; k < N4; k += 32) dstH[k] = srcH[k];
        if constexpr (PD >= 2) {
            uint4* dstL = reinterpret_cast<uint4*>(sGl);
            const uint4* srcL = reinterpret_cast<const uint4*>(b.dGl + (size_t)tile * Sh::G_H);
            for (int k = lane; k < N4; k += 32) dstL[k] = srcL[k];
        }
    }
    __syncwarp();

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

    if constexpr (PR == 0) {
        const float* fts = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
        float sdot0 = 0.0f, sdot1 = 0.0f;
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
        if (2 * t4 < CV) {
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                if (ia0 >= 0) {
                    const float2 vs0 = __ldg(reinterpret_cast<const float2*>(b.dSend + (size_t)ia0 * M2 + CV + m * CV + 2 * t4));
                    const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + CV + m * CV + 2 * t4));
                    const float2 vr0 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)ia0 * 3 + m) * CV + 2 * t4));
                    const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * CV + 2 * t4));
                    sdot0 += vs0.x * vsb0.x + vs0.y * vsb0.y + vr0.x * vrb0.x + vr0.y * vrb0.y;
                }
                if (ia1 >= 0) {
                    const float2 vs1 = __ldg(reinterpret_cast<const float2*>(b.dSend + (size_t)ia1 * M2 + CV + m * CV + 2 * t4));
                    const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + CV + m * CV + 2 * t4));
                    const float2 vr1 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)ia1 * 3 + m) * CV + 2 * t4));
                    const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * CV + 2 * t4));
                    sdot1 += vs1.x * vsb1.x + vs1.y * vsb1.y + vr1.x * vrb1.x + vr1.y * vrb1.y;
                }
            }
        }
        sdot0 += __shfl_xor_sync(FULL, sdot0, 1); sdot0 += __shfl_xor_sync(FULL, sdot0, 2);
        sdot1 += __shfl_xor_sync(FULL, sdot1, 1); sdot1 += __shfl_xor_sync(FULL, sdot1, 2);
        const float DA = (float)(NLM * kC16);
        const float c_sn0 = (w.softnorm && F0 > 0.0f) ? (2.0f * F1a * (sdot0 / F0) / DA) : 0.0f;
        const float c_sn1 = (w.softnorm && F1 > 0.0f) ? (2.0f * F1b * (sdot1 / F1) / DA) : 0.0f;

#pragma unroll
        for (int lm = 0; lm < NLM; ++lm) {
            const int l = l_of<float>(lm);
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
                if (l == 1) {
                    const int m = lm - 1;
                    float vb0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vb1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (CV == 8) {
                        if (ia0 >= 0) {
                            const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + CV + m * 8 + 2 * t4));
                            const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                            vb0[0] = vsb0.x * F0; vb0[1] = vsb0.y * F0; vb1[0] = vrb0.x * F0; vb1[1] = vrb0.y * F0;
                        }
                        if (ia1 >= 0) {
                            const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + CV + m * 8 + 2 * t4));
                            const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                            vb0[2] = vsb1.x * F1; vb0[3] = vsb1.y * F1; vb1[2] = vrb1.x * F1; vb1[3] = vrb1.y * F1;
                        }
                    } else {
                        if (t4 < 2) {
                            if (ia0 >= 0) {
                                const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + CV + m * 4 + 2 * t4));
                                vb0[0] = vsb0.x * F0; vb0[1] = vsb0.y * F0;
                            }
                            if (ia1 >= 0) {
                                const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + CV + m * 4 + 2 * t4));
                                vb0[2] = vsb1.x * F1; vb0[3] = vsb1.y * F1;
                            }
                        } else {
                            if (ia0 >= 0) {
                                const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)));
                                vb0[0] = vrb0.x * F0; vb0[1] = vrb0.y * F0;
                            }
                            if (ia1 >= 0) {
                                const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)));
                                vb0[2] = vrb1.x * F1; vb0[3] = vrb1.y * F1;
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
                split<PE>(gb[j][0], gb[j][1], h, lo);
                *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8, sn)) = h;
                if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8, sn)) = lo;
                split<PE>(gb[j][2], gb[j][3], h, lo);
                *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8 + 8, sn)) = h;
                if constexpr (PE >= 2) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8 + 8, sn)) = lo;
            }
        }
    } else {
        // 100%-On-Chip P1 (PR=8, L=2, C=16) reverse: recompute sPu/sPb from sGh/sGl, ZERO HBM spill!
        float* sAp = reinterpret_cast<float*>(sGl + Sh::G_H);       // [9 * 16 * 16]
        float* sPu = sAp + 9 * 16 * 16;                              // [9 * 16 * 16]
        float* sPb = sPu + 9 * 16 * (2 * PR);                        // [24 * 16 * 8]
        // Recompute sAp (raw A) and sPu (F * A @ WpiT) from sGh/sGl
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float A[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                *reinterpret_cast<float2*>(sAp + p1_ap16_o(lm, g8, 8 * j + 2 * t4)) = make_float2(A[j][0], A[j][1]);
                *reinterpret_cast<float2*>(sAp + p1_ap16_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(A[j][2], A[j][3]);
            }
            float U[2][4], Ux[2][4];
            zero(U); zero(Ux);
            uint32_t ah[4], al[4];
            frag<PD>(A[0], A[1], ah, al);
#pragma unroll
            for (int j = 0; j < 2; ++j) mma_w<PD>(U[j], Ux[j], ah, al, ldw<PD>(w2.WpiT[l], j * 32 + lane));
            fin(U, Ux);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = 8 * j + 2 * t4;
                *reinterpret_cast<float2*>(sPu + p1_pu_o<PR>(lm, g8, c)) = make_float2(U[j][0] * F0, U[j][1] * F0);
                *reinterpret_cast<float2*>(sPu + p1_pu_o<PR>(lm, g8 + 8, c)) = make_float2(U[j][2] * F1, U[j][3] * F1);
            }
        }
        __syncwarp();
        for (int idx = lane; idx < 16 * PR; idx += 32) eval_p1_one<PR>(sPu, sPb, idx / PR, idx % PR);
        __syncwarp();
        // Pass 1: Recompute Ap[lm], compute Apb[lm] (overwrite sAp) and pbb = Apb @ Wpo[l] (overwrite sPb)
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            const int nout = (l == 1) ? 2 : 3;
            const int nks = (nout * PR + 15) / 16;
            float Ah[CT][4], Ap[CT][4], Apx[CT][4];
            zero(Ap); zero(Apx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 r0 = *reinterpret_cast<const float2*>(sAp + p1_ap16_o(lm, g8, 8 * j + 2 * t4));
                const float2 r1 = *reinterpret_cast<const float2*>(sAp + p1_ap16_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ah[j][0] = r0.x * F0; Ah[j][1] = r0.y * F0; Ah[j][2] = r1.x * F1; Ah[j][3] = r1.y * F1;
            }
            {
                uint32_t ah[4], al[4];
                frag<PD>(Ah[0], Ah[1], ah, al);
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ap[j], Apx[j], ah, al, ldw<PD>(w2.WlinPT[l], j * 32 + lane));
            }
            for (int ks = 0; ks < nks; ++ks) {
                const int co = 16 * ks;
                const float2 a0 = *reinterpret_cast<const float2*>(sPb + p1_pb_o<PR>(lm, g8, co + 2 * t4));
                const float2 a1 = *reinterpret_cast<const float2*>(sPb + p1_pb_o<PR>(lm, g8 + 8, co + 2 * t4));
                float p0[4] = {a0.x, a0.y, a1.x, a1.y}, p1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (co + 8 < nout * PR) {
                    const float2 b0 = *reinterpret_cast<const float2*>(sPb + p1_pb_o<PR>(lm, g8, co + 8 + 2 * t4));
                    const float2 b1 = *reinterpret_cast<const float2*>(sPb + p1_pb_o<PR>(lm, g8 + 8, co + 8 + 2 * t4));
                    p1[0] = b0.x; p1[1] = b0.y; p1[2] = b1.x; p1[3] = b1.y;
                }
                uint32_t ah[4], al[4];
                frag<PD>(p0, p1, ah, al);
                const size_t pbo = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ap[j], Apx[j], ah, al, ldw<PD>(w2.WpoT[l], pbo + j * 32));
            }
            fin(Ap, Apx);
            float Apb[CT][4], abx[CT][4];
            zero(Apb); zero(abx);
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < CT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) Apb[j][e] = xb[j][e];
            } else {
                float P[2][4], PB[2][4];
                load_PQ(l, Ap, P);
                const int fj = CT + (l - 1);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    PB[0][e] = xb[fj][e] * P[1][e];
                    PB[1][e] = xb[fj][e] * P[0][e];
                }
                uint32_t ah[4], al[4];
                frag<PD>(PB[0], PB[1], ah, al);
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Apb[j], abx[j], ah, al, ldw<PD>(w.Wp[l], j * 32 + lane));
                if (l == 1) {
                    const int m = lm - 1;
                    float vb0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vb1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (CV == 8) {
                        if (ia0 >= 0) {
                            const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + CV + m * 8 + 2 * t4));
                            const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                            vb0[0] = vsb0.x; vb0[1] = vsb0.y; vb1[0] = vrb0.x; vb1[1] = vrb0.y;
                        }
                        if (ia1 >= 0) {
                            const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + CV + m * 8 + 2 * t4));
                            const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                            vb0[2] = vsb1.x; vb0[3] = vsb1.y; vb1[2] = vrb1.x; vb1[3] = vrb1.y;
                        }
                    } else {
                        if (t4 < 2) {
                            if (ia0 >= 0) {
                                const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + CV + m * 4 + 2 * t4));
                                vb0[0] = vsb0.x; vb0[1] = vsb0.y;
                            }
                            if (ia1 >= 0) {
                                const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + CV + m * 4 + 2 * t4));
                                vb0[2] = vsb1.x; vb0[3] = vsb1.y;
                            }
                        } else {
                            if (ia0 >= 0) {
                                const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)));
                                vb0[0] = vrb0.x; vb0[1] = vrb0.y;
                            }
                            if (ia1 >= 0) {
                                const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)));
                                vb0[2] = vrb1.x; vb0[3] = vrb1.y;
                            }
                        }
                    }
                    uint32_t vh[4], vl[4];
                    frag<PD>(vb0, vb1, vh, vl);
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Apb[j], abx[j], vh, vl, ldw<PD>(w2.Wv, j * 32 + lane));
                }
                fin(Apb, abx);
            }
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                *reinterpret_cast<float2*>(sAp + p1_ap16_o(lm, g8, 8 * j + 2 * t4)) = make_float2(Apb[j][0], Apb[j][1]);
                *reinterpret_cast<float2*>(sAp + p1_ap16_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(Apb[j][2], Apb[j][3]);
            }
            const int nnt = (nout * PR) / 8;  // 2 (l=1) or 3 (l=0,2)
            float pbb[3][4], pbbx[3][4];
            zero(pbb); zero(pbbx);
            uint32_t ah[4], al[4];
            frag<PD>(Apb[0], Apb[1], ah, al);
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (j < nnt) mma_w<PD>(pbb[j], pbbx[j], ah, al, ldw<PD>(w2.Wpo[l], j * 32 + lane));
            fin(pbb, pbbx);
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (j < nnt) {
                    const int c = 8 * j + 2 * t4;
                    *reinterpret_cast<float2*>(sPb + p1_pb_o<PR>(lm, g8, c)) = make_float2(pbb[j][0], pbb[j][1]);
                    *reinterpret_cast<float2*>(sPb + p1_pb_o<PR>(lm, g8 + 8, c)) = make_float2(pbb[j][2], pbb[j][3]);
                }
        }
        __syncwarp();
        // In-place bwd_p1_one: sPu <- pub
        for (int idx = lane; idx < 16 * PR; idx += 32) bwd_p1_one<PR>(sPu, sPb, sPu, idx / PR, idx % PR);
        __syncwarp();
        // Pass 2: Ab_hat = Apb @ WlinP + pub @ Wpi (overwrite sAp) & softnorm fb = sum(Ab_hat . A_raw)
        float fb0 = 0.0f, fb1 = 0.0f;
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float A[CT][4], Apb[CT][4], Abh[CT][4], abhx[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 r0 = *reinterpret_cast<const float2*>(sAp + p1_ap16_o(lm, g8, 8 * j + 2 * t4));
                const float2 r1 = *reinterpret_cast<const float2*>(sAp + p1_ap16_o(lm, g8 + 8, 8 * j + 2 * t4));
                Apb[j][0] = r0.x; Apb[j][1] = r0.y; Apb[j][2] = r1.x; Apb[j][3] = r1.y;
            }
            zero(Abh); zero(abhx);
            {
                uint32_t ah[4], al[4];
                frag<PD>(Apb[0], Apb[1], ah, al);
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Abh[j], abhx[j], ah, al, ldw<PD>(w2.WlinP[l], j * 32 + lane));
            }
            {
                const float2 a0 = *reinterpret_cast<const float2*>(sPu + p1_pu_o<PR>(lm, g8, 2 * t4));
                const float2 a1 = *reinterpret_cast<const float2*>(sPu + p1_pu_o<PR>(lm, g8 + 8, 2 * t4));
                const float2 b0 = *reinterpret_cast<const float2*>(sPu + p1_pu_o<PR>(lm, g8, 8 + 2 * t4));
                const float2 b1 = *reinterpret_cast<const float2*>(sPu + p1_pu_o<PR>(lm, g8 + 8, 8 + 2 * t4));
                float u0[4] = {a0.x, a0.y, a1.x, a1.y}, u1[4] = {b0.x, b0.y, b1.x, b1.y};
                uint32_t ah[4], al[4];
                frag<PD>(u0, u1, ah, al);
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Abh[j], abhx[j], ah, al, ldw<PD>(w2.Wpi[l], j * 32 + lane));
            }
            fin(Abh, abhx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                fb0 += Abh[j][0] * A[j][0] + Abh[j][1] * A[j][1];
                fb1 += Abh[j][2] * A[j][2] + Abh[j][3] * A[j][3];
                *reinterpret_cast<float2*>(sAp + p1_ap16_o(lm, g8, 8 * j + 2 * t4)) = make_float2(Abh[j][0], Abh[j][1]);
                *reinterpret_cast<float2*>(sAp + p1_ap16_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(Abh[j][2], Abh[j][3]);
            }
        }
        fb0 += __shfl_xor_sync(FULL, fb0, 1); fb0 += __shfl_xor_sync(FULL, fb0, 2);
        fb1 += __shfl_xor_sync(FULL, fb1, 1); fb1 += __shfl_xor_sync(FULL, fb1, 2);
        const float DA = (float)(NLM * kC16);
        const float qa = w.softnorm ? 2.0f * F1a * fb0 / DA : 0.0f;
        const float qbb = w.softnorm ? 2.0f * F1b * fb1 / DA : 0.0f;
        // Pass 3: Ab = F * Ab_hat + qa * A_raw -> Gb = Ab @ C1T -> overwrite sGh/sGl
#pragma unroll
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float A[CT][4], Ab[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 r0 = *reinterpret_cast<const float2*>(sAp + p1_ap16_o(lm, g8, 8 * j + 2 * t4));
                const float2 r1 = *reinterpret_cast<const float2*>(sAp + p1_ap16_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ab[j][0] = F0 * r0.x + qa * A[j][0]; Ab[j][1] = F0 * r0.y + qa * A[j][1];
                Ab[j][2] = F1 * r1.x + qbb * A[j][2]; Ab[j][3] = F1 * r1.y + qbb * A[j][3];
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

    // 3. L1 edges backward (split-list row1, r < rc1) -> g or F
    if (lane < 8) reinterpret_cast<uint32_t*>(sZero)[lane] = 0u;
    __syncwarp();
    {
        auto seek = [&](int& ca, int& cc, int& ce) {
            while (cc >= ce && ++ca < 16) { cc = __shfl_sync(FULL, my0, ca); ce = __shfl_sync(FULL, my1, ca); }
        };
        int ca = 0, cc = __shfl_sync(FULL, my0, 0), ce = __shfl_sync(FULL, my1, 0);
        seek(ca, cc, ce);
        auto load = [&](int ca_, int cc_, int ce_, EIn& r) {
            r.x = 1.0f; r.y = 0.0f; r.z = 0.0f; r.s = -1; r.j = 0;
            if (ca_ < 16 && lane < ce_ - cc_) {
                const float4 v = __ldg(vec4_1 + cc_ + lane);
                const unsigned meta = __float_as_uint(v.w);
                r.x = v.x; r.y = v.y; r.z = v.z;
                r.s = (int)(meta & 7u);
                r.j = (int)(meta >> 3);
            }
        };
        EIn cur;
        load(ca, cc, ce, cur);
        while (ca < 16) {
            const int a = ca, c0 = cc, ne = min(32, ce - cc);
            int na = ca, nc = cc + 32, nce = ce;
            seek(na, nc, nce);
            EIn nxt;
            load(na, nc, nce, nxt);
            {
                const int s = lane < ne ? cur.s : -1;
                GeoTc geo;
                float Y[16], phi[kMaxNB];
#pragma unroll
                for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                if (s >= 0) {
                    edge_geo_tc<L, NB>(cur.x, cur.y, cur.z, irc, w.warp, geo, Y, phi);
                }
                stage_edge<L, S, PE, NB>(st, lane, Y, phi, s);
                __syncwarp();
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
