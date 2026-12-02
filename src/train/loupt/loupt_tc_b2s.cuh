#pragma once
// Loup-T: fused tensor-core two-layer pass for B2-S (scalar messages on the shared edges).
// Fixed shapes: nb 8, C 32, K2 16, K3 0, H 64, Cm 16, H2 32, lmax 1..3, S 1..4.
//
// Four kernels per force pass:
//   kt_b2s_k1:  L1 edges -> G (saved swizzled to dGh/dGl) + L1 dense fwd -> E1, dSilud, dHhh/dHhl, xm = Hh Wx^T + bx
//   kt_b2s_k2:  B2-S message gather m_i[k] (shared sPhi, coalesced xm_j) + Head 2 fwd/bwd -> E += E2, dHb, dMb
//   kt_b2s_k2b: high-occupancy fused xmb gather + L2 radial forces (1 warp/atom, coalesced dMb[j] and dXm[j])
//   kt_b2s_k3:  Hb += xmb Wx + L1 dense rev -> dG + pure L1 edge backward (zero scattered dXm/dMb loads)
//
// W3f folds istd2 into the last 16 columns of W3 so In2 = [Hh | m] and In2b = [Hb_l2 | mb] without extra scaling.

#include "loupt_tc.cuh"

namespace loupt {
namespace tc {

constexpr int kCm = 16, kH2 = 32;

struct TcW2s {
    TcW l1;
    const void* WpT3[4];  // K3=8 extra rows of Wp_l^T: l=1 [32][16] (2 ks x 2 nt), l=2 [32][32] (2 ks x 4 nt)
    const void* Wp3[4];   // K3=8 extra rows of Wp_l:   l=1 [16][32] (1 ks x 4 nt), l=2 [32][32] (2 ks x 4 nt)
    const void* WxT;      // [64][16] -> 4 k-steps x 2 n-tiles
    const void* Wx;       // [16][64] -> 1 k-step  x 8 n-tiles
    const void* W3T;      // [80][32] -> 5 k-steps x 4 n-tiles (istd2 folded into cols 64..79)
    const void* W3;       // [32][80] -> 2 k-steps x 10 n-tiles (istd2 folded into cols 64..79)
    const float* bx;      // [S * 16]
    const float* W2;      // [8 * 16]
    const float* alpha2;  // [S * 32]
    const float* u2;      // [S * 32]
    const float* istd;    // K3>0: [Din] applied to feat/xb so W1 stays unfolded (no FP16 overflow on tiny-std nu3)
    // P-block (PR > 0, L == 2):
    const void* WpiT[3];    // [32][2*PR]
    const void* Wpi[3];     // [2*PR][32]
    const void* WpoT[3];    // [nout_l*PR][32], nout = {3, 2, 3}
    const void* Wpo[3];     // [32][nout_l*PR]
    const void* WlinPT[3];  // [32][32] = I + Wlin_l^T
    const void* WlinP[3];   // [32][32] = I + Wlin_l
};

struct TcB2sBufs {
    __half* dGh;     // [ntile * G_H]
    __half* dGl;     // [ntile * G_H]
    float* dFeat;    // [ntile * DT * 4 * 32]
    float* dF0;      // [ntile * 4 * 32]
    float* dSilud;   // [ntile * 8 * 4 * 32]
    uint32_t* dHhh;  // [ntile * 4 * 4 * 32]
    uint32_t* dHhl;  // [ntile * 4 * 4 * 32]
    float* dHb;      // [ntile * 8 * 4 * 32]
    float* dXmMb;    // [N * 32]: [0..15] xm, [16..31] mb (128B = 1 L1 cache line per atom)
    float* dXmb;     // [N * 16]
    float* dPq3;     // K3=8: [ntile * (3*16*16 + 5*16*32)] = [ntile * 3328]
    float* dPq3b;    // K3=8: [ntile * 3328]
    float* dPu;      // PR>0: [ntile * 9 * 16 * 2 * PR]
    float* dPb;      // PR>0: [ntile * 24 * 16 * PR]
    float* dAp;      // PR>0: [ntile * 9 * 16 * 32]
    float* dPub;     // PR>0: [ntile * 9 * 16 * 2 * PR]
};

// Per-tile offsets inside dPq3 / dPq3b (3328 floats/tile):
//   l=1 (m=0..2, 16 cols [P112|Q112]): ((m * 16 + a) * 16 + c)            -> 0..767
//   l=2 (m=0..4, 32 cols [R112|A|B|C]): 768 + ((m * 16 + a) * 32 + c)     -> 768..3327
__device__ __forceinline__ int pq3_o1(int m, int a, int c) { return (m * 16 + a) * 16 + c; }
__device__ __forceinline__ int pq3_o2(int m, int a, int c) { return 768 + (m * 16 + a) * 32 + c; }

static __device__ __noinline__ void eval_n3_one(const float* __restrict__ pq3, int a, int k, float& t112, float& t222) {
    float p[3], q[3], q2r[5], M[9];
#pragma unroll
    for (int m = 0; m < 3; ++m) { p[m] = pq3[pq3_o1(m, a, k)]; q[m] = pq3[pq3_o1(m, a, 8 + k)]; }
#pragma unroll
    for (int m = 0; m < 5; ++m) q2r[m] = pq3[pq3_o2(m, a, k)];
    l2mat<float>(q2r, 1, M);
    t112 = p[0] * (M[0] * q[0] + M[1] * q[1] + M[2] * q[2])
         + p[1] * (M[3] * q[0] + M[4] * q[1] + M[5] * q[2])
         + p[2] * (M[6] * q[0] + M[7] * q[1] + M[8] * q[2]);
    float qa[5], qb[5], qc[5], MA[9], MB[9], MC[9], AB[9];
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        qa[m] = pq3[pq3_o2(m, a, 8 + k)];
        qb[m] = pq3[pq3_o2(m, a, 16 + k)];
        qc[m] = pq3[pq3_o2(m, a, 24 + k)];
    }
    l2mat<float>(qa, 1, MA); l2mat<float>(qb, 1, MB); l2mat<float>(qc, 1, MC);
    mm3<float>(MA, MB, AB);
    t222 = tr3<float>(AB, MC);
}

static __device__ __noinline__ void bwd_n3_one(const float* __restrict__ pq3, float* __restrict__ pq3b, int a, int k, float xb112, float xb222) {
    float p[3], q[3], q2r[5], M[9];
#pragma unroll
    for (int m = 0; m < 3; ++m) { p[m] = pq3[pq3_o1(m, a, k)]; q[m] = pq3[pq3_o1(m, a, 8 + k)]; }
#pragma unroll
    for (int m = 0; m < 5; ++m) q2r[m] = pq3[pq3_o2(m, a, k)];
    l2mat<float>(q2r, 1, M);
    float Gm[9], rb[5];
#pragma unroll
    for (int aa = 0; aa < 3; ++aa) {
        pq3b[pq3_o1(aa, a, k)] = xb112 * (M[3 * aa] * q[0] + M[3 * aa + 1] * q[1] + M[3 * aa + 2] * q[2]);
        pq3b[pq3_o1(aa, a, 8 + k)] = xb112 * (M[aa] * p[0] + M[3 + aa] * p[1] + M[6 + aa] * p[2]);
#pragma unroll
        for (int bb = 0; bb < 3; ++bb) Gm[3 * aa + bb] = xb112 * p[aa] * q[bb];
    }
    l2adj<float>(Gm, rb);
#pragma unroll
    for (int m = 0; m < 5; ++m) pq3b[pq3_o2(m, a, k)] = rb[m];
    float qa[5], qb[5], qc[5], MA[9], MB[9], MC[9];
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        qa[m] = pq3[pq3_o2(m, a, 8 + k)];
        qb[m] = pq3[pq3_o2(m, a, 16 + k)];
        qc[m] = pq3[pq3_o2(m, a, 24 + k)];
    }
    l2mat<float>(qa, 1, MA); l2mat<float>(qb, 1, MB); l2mat<float>(qc, 1, MC);
    auto tbar = [&](const float* P1, const float* P2, int off) {
        float Y1[9], Yt[9], q5[5];
        mm3<float>(P1, P2, Y1);
#pragma unroll
        for (int aa = 0; aa < 3; ++aa)
#pragma unroll
            for (int bb = 0; bb < 3; ++bb) Yt[3 * aa + bb] = xb222 * Y1[3 * bb + aa];
        l2adj<float>(Yt, q5);
#pragma unroll
        for (int m = 0; m < 5; ++m) pq3b[pq3_o2(m, a, off + k)] = q5[m];
    };
    tbar(MB, MC, 8); tbar(MC, MA, 16); tbar(MA, MB, 24);
}

// Per-tile offsets for P1 (PR > 0, L == 2):
//   pu/pub: [9][16][2*PR]  -> (lm * 16 + a) * (2 * PR) + c
//   ap:     [9][16][32]    -> (lm * 16 + a) * 32 + c
//   pb:     l=0: a*(3*PR)+c;  l=1: 48*PR + (m*16+a)*(2*PR)+c;  l=2: 144*PR + (m*16+a)*(3*PR)+c
template <int PR>
__device__ __forceinline__ int p1_pu_o(int lm, int a, int c) { return (lm * 16 + a) * (2 * PR) + c; }
template <int PR>
__device__ __forceinline__ int p1_pb_o(int lm, int a, int c) {
    if (lm == 0) return a * (3 * PR) + c;
    if (lm < 4) return 48 * PR + ((lm - 1) * 16 + a) * (2 * PR) + c;
    return 144 * PR + ((lm - 4) * 16 + a) * (3 * PR) + c;
}
__device__ __forceinline__ int p1_ap_o(int lm, int a, int c) { return (lm * 16 + a) * 32 + c; }

template <int PR>
__device__ __noinline__ void eval_p1_one(const float* __restrict__ pu, float* __restrict__ pb, int a, int r) {
    const float u0 = pu[p1_pu_o<PR>(0, a, r)], v0 = pu[p1_pu_o<PR>(0, a, PR + r)];
    float u1[3], v1[3], u2[5], v2[5];
#pragma unroll
    for (int m = 0; m < 3; ++m) { u1[m] = pu[p1_pu_o<PR>(1 + m, a, r)]; v1[m] = pu[p1_pu_o<PR>(1 + m, a, PR + r)]; }
#pragma unroll
    for (int m = 0; m < 5; ++m) { u2[m] = pu[p1_pu_o<PR>(4 + m, a, r)]; v2[m] = pu[p1_pu_o<PR>(4 + m, a, PR + r)]; }
    float z00 = 0.0f, z110 = 0.0f, z220 = 0.0f;
    float z01[3] = {}, z121[3] = {}, z02[5] = {}, z112[5] = {}, z222[5] = {};
    pblock_bilin_eval<float>(u0, v0, u1, v1, u2, v2, z00, z110, z220, z01, z121, z02, z112, z222);
    pb[p1_pb_o<PR>(0, a, r)] = z00;
    pb[p1_pb_o<PR>(0, a, PR + r)] = z110;
    pb[p1_pb_o<PR>(0, a, 2 * PR + r)] = z220;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        pb[p1_pb_o<PR>(1 + m, a, r)] = z01[m];
        pb[p1_pb_o<PR>(1 + m, a, PR + r)] = z121[m];
    }
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        pb[p1_pb_o<PR>(4 + m, a, r)] = z02[m];
        pb[p1_pb_o<PR>(4 + m, a, PR + r)] = z112[m];
        pb[p1_pb_o<PR>(4 + m, a, 2 * PR + r)] = z222[m];
    }
}

template <int PR>
__device__ __noinline__ void bwd_p1_one(const float* __restrict__ pu, const float* __restrict__ pbb,
                                        float* __restrict__ pub, int a, int r) {
    const float u0 = pu[p1_pu_o<PR>(0, a, r)], v0 = pu[p1_pu_o<PR>(0, a, PR + r)];
    float u1[3], v1[3], u2[5], v2[5];
#pragma unroll
    for (int m = 0; m < 3; ++m) { u1[m] = pu[p1_pu_o<PR>(1 + m, a, r)]; v1[m] = pu[p1_pu_o<PR>(1 + m, a, PR + r)]; }
#pragma unroll
    for (int m = 0; m < 5; ++m) { u2[m] = pu[p1_pu_o<PR>(4 + m, a, r)]; v2[m] = pu[p1_pu_o<PR>(4 + m, a, PR + r)]; }
    const float z00 = pbb[p1_pb_o<PR>(0, a, r)];
    const float z110 = pbb[p1_pb_o<PR>(0, a, PR + r)];
    const float z220 = pbb[p1_pb_o<PR>(0, a, 2 * PR + r)];
    float z01[3], z121[3], z02[5], z112[5], z222[5];
#pragma unroll
    for (int m = 0; m < 3; ++m) { z01[m] = pbb[p1_pb_o<PR>(1 + m, a, r)]; z121[m] = pbb[p1_pb_o<PR>(1 + m, a, PR + r)]; }
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        z02[m] = pbb[p1_pb_o<PR>(4 + m, a, r)];
        z112[m] = pbb[p1_pb_o<PR>(4 + m, a, PR + r)];
        z222[m] = pbb[p1_pb_o<PR>(4 + m, a, 2 * PR + r)];
    }
    float u0b = 0.0f, v0b = 0.0f, u1b[3] = {}, v1b[3] = {}, u2b[5] = {}, v2b[5] = {};
    pblock_bilin_adj<float>(z00, z110, z220, z01, z121, z02, z112, z222, u0, v0, u1, v1, u2, v2,
                            u0b, v0b, u1b, v1b, u2b, v2b);
    pub[p1_pu_o<PR>(0, a, r)] = u0b;
    pub[p1_pu_o<PR>(0, a, PR + r)] = v0b;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        pub[p1_pu_o<PR>(1 + m, a, r)] = u1b[m];
        pub[p1_pu_o<PR>(1 + m, a, PR + r)] = v1b[m];
    }
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        pub[p1_pu_o<PR>(4 + m, a, r)] = u2b[m];
        pub[p1_pu_o<PR>(4 + m, a, PR + r)] = v2b[m];
    }
}

// ========================================================================= Kernel 1: L1 forward + xm
template <int L, int S, int NW, int PE, int PD, int K3 = 0, int PR = 0>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2s_k1(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2s w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, float* __restrict__ Eml, TcB2sBufs b) {
    using Sh = TcShape<L, S>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT + (K3 ? 2 : 0), DK = DT / 2, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr int DT2 = CT + 2 * L;
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * (2 * Sh::G_H + ((DT * 4 * 32 * 2 > Sh::STG_H) ? (DT * 4 * 32 * 2) : Sh::STG_H) + 16);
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

    // dense forward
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
                if constexpr (K3 > 0) {
                    float* pq3 = b.dPq3 + (size_t)tile * 3328;
                    if (l == 1) {
                        float Q3[2][4], Q3x[2][4];
                        zero(Q3); zero(Q3x);
#pragma unroll
                        for (int ks = 0; ks < kC / 16; ++ks) {
                            uint32_t ah[4], al[4];
                            frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
                            const size_t pb = (size_t)ks * 2 * 32 + lane;
                            mma_w<PD>(Q3[0], Q3x[0], ah, al, ldw<PD>(w2.WpT3[1], pb));
                            mma_w<PD>(Q3[1], Q3x[1], ah, al, ldw<PD>(w2.WpT3[1], pb + 32));
                        }
                        fin(Q3, Q3x);
                        const int m = lm - 1;
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const int c = 8 * j + 2 * t4;
                            pq3[pq3_o1(m, g8, c)] = Q3[j][0]; pq3[pq3_o1(m, g8, c + 1)] = Q3[j][1];
                            pq3[pq3_o1(m, g8 + 8, c)] = Q3[j][2]; pq3[pq3_o1(m, g8 + 8, c + 1)] = Q3[j][3];
                        }
                    } else if (l == 2) {
                        float Q3[4][4], Q3x[4][4];
                        zero(Q3); zero(Q3x);
#pragma unroll
                        for (int ks = 0; ks < kC / 16; ++ks) {
                            uint32_t ah[4], al[4];
                            frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
                            const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
                            for (int j = 0; j < 4; ++j) mma_w<PD>(Q3[j], Q3x[j], ah, al, ldw<PD>(w2.WpT3[2], pb + j * 32));
                        }
                        fin(Q3, Q3x);
                        const int m = lm - 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int c = 8 * j + 2 * t4;
                            pq3[pq3_o2(m, g8, c)] = Q3[j][0]; pq3[pq3_o2(m, g8, c + 1)] = Q3[j][1];
                            pq3[pq3_o2(m, g8 + 8, c)] = Q3[j][2]; pq3[pq3_o2(m, g8 + 8, c + 1)] = Q3[j][3];
                        }
                    }
                }
            }
        }
        if constexpr (K3 > 0) {
            __syncwarp();
            const float* pq3 = b.dPq3 + (size_t)tile * 3328;
            eval_n3_one(pq3, g8, 2 * t4, feat[DT2][0], feat[DT2 + 1][0]);
            eval_n3_one(pq3, g8, 2 * t4 + 1, feat[DT2][1], feat[DT2 + 1][1]);
            eval_n3_one(pq3, g8 + 8, 2 * t4, feat[DT2][2], feat[DT2 + 1][2]);
            eval_n3_one(pq3, g8 + 8, 2 * t4 + 1, feat[DT2][3], feat[DT2 + 1][3]);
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
        float* ft = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) {
            const int j0 = 2 * ks, j1 = 2 * ks + 1;
            const float fa0 = j0 < CT ? F0 : (j0 < DT2 ? F0 * F0 : F0 * F0 * F0);
            const float fb0_ = j0 < CT ? F1 : (j0 < DT2 ? F1 * F1 : F1 * F1 * F1);
            const float fa1 = j1 < CT ? F0 : (j1 < DT2 ? F0 * F0 : F0 * F0 * F0);
            const float fb1_ = j1 < CT ? F1 : (j1 < DT2 ? F1 * F1 : F1 * F1 * F1);
            const float s0a = K3 > 0 ? __ldg(w2.istd + 8 * j0 + 2 * t4) : 1.0f;
            const float s0b = K3 > 0 ? __ldg(w2.istd + 8 * j0 + 2 * t4 + 1) : 1.0f;
            const float s1a = K3 > 0 ? __ldg(w2.istd + 8 * j1 + 2 * t4) : 1.0f;
            const float s1b = K3 > 0 ? __ldg(w2.istd + 8 * j1 + 2 * t4 + 1) : 1.0f;
            float x0[4] = {feat[j0][0] * fa0 * s0a, feat[j0][1] * fa0 * s0b, feat[j0][2] * fb0_ * s0a, feat[j0][3] * fb0_ * s0b};
            float x1[4] = {feat[j1][0] * fa1 * s1a, feat[j1][1] * fa1 * s1b, feat[j1][2] * fb1_ * s1a, feat[j1][3] * fb1_ * s1b};
            frag<PD>(x0, x1, xnh[ks], xnl[ks]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                ft[(j0 * 4 + e) * 32] = feat[j0][e];
                ft[(j1 * 4 + e) * 32] = feat[j1][e];
            }
        }
    } else {
        // P-block fused path (PR = 16 or 32, L == 2, K3 == 0)
        constexpr int NPU_T = (2 * PR) / 8;  // 4 for PR=16, 8 for PR=32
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
            for (int cb = 0; cb < NPU_T; cb += 4) {
                float U[4][4], Ux[4][4];
                zero(U); zero(Ux);
#pragma unroll
                for (int ks = 0; ks < kC / 16; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
                    const size_t pbi = ((size_t)ks * NPU_T + cb) * 32 + lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma_w<PD>(U[j], Ux[j], ah, al, ldw<PD>(w2.WpiT[l], pbi + j * 32));
                }
                fin(U, Ux);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 8 * (cb + j) + 2 * t4;
                    *reinterpret_cast<float2*>(pu + p1_pu_o<PR>(lm, g8, c)) = make_float2(U[j][0], U[j][1]);
                    *reinterpret_cast<float2*>(pu + p1_pu_o<PR>(lm, g8 + 8, c)) = make_float2(U[j][2], U[j][3]);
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
        // Scale pu by F0 / F1 in-place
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
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float Ah[CT][4], Ap[CT][4], Apx[CT][4];
            zero(Ap); zero(Apx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 v0 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4));
                const float2 v1 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ah[j][0] = v0.x * F0; Ah[j][1] = v0.y * F0; Ah[j][2] = v1.x * F1; Ah[j][3] = v1.y * F1;
            }
#pragma unroll
            for (int ks = 0; ks < kC / 16; ++ks) {
                uint32_t ah[4], al[4];
                frag<PD>(Ah[2 * ks], Ah[2 * ks + 1], ah, al);
                const size_t pbl = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ap[j], Apx[j], ah, al, ldw<PD>(w2.WlinPT[l], pbl + j * 32));
            }
            const int kpb = (l == 1 ? 2 * PR : 3 * PR) / 16;
            for (int ks = 0; ks < kpb; ++ks) {
                const int co = 16 * ks;
                const float2 a0 = *reinterpret_cast<const float2*>(pb + p1_pb_o<PR>(lm, g8, co + 2 * t4));
                const float2 a1 = *reinterpret_cast<const float2*>(pb + p1_pb_o<PR>(lm, g8 + 8, co + 2 * t4));
                const float2 b0 = *reinterpret_cast<const float2*>(pb + p1_pb_o<PR>(lm, g8, co + 8 + 2 * t4));
                const float2 b1 = *reinterpret_cast<const float2*>(pb + p1_pb_o<PR>(lm, g8 + 8, co + 8 + 2 * t4));
                float q0_[4] = {a0.x, a0.y, a1.x, a1.y}, q1_[4] = {b0.x, b0.y, b1.x, b1.y};
                uint32_t ah[4], al[4];
                frag<PD>(q0_, q1_, ah, al);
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
            }
        }
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) frag<PD>(feat[2 * ks], feat[2 * ks + 1], xnh[ks], xnl[ks]);
    }

    // MLP1 forward -> E1, dSilud, dHhh/dHhl, and xm = Hh Wx^T + bx (accumulated inside jh loop to avoid spills)
    {
        const float* alp = w.alpha + zt * kH;
        const float* uu = w.u + zt * kH;
        float* sd = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
        uint32_t* hhDst = b.dHhh + (size_t)tile * 4 * 4 * 32 + lane;
        uint32_t* hlDst = b.dHhl + (size_t)tile * 4 * 4 * 32 + lane;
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
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int h = 8 * jj + 2 * t4 + c;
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
            if (ia0 >= 0) *reinterpret_cast<float2*>(b.dXmMb + (size_t)ia0 * 32 + c) = make_float2(xm[j][0] + b0, xm[j][1] + b1);
            if (ia1 >= 0) *reinterpret_cast<float2*>(b.dXmMb + (size_t)ia1 * 32 + c) = make_float2(xm[j][2] + b0, xm[j][3] + b1);
        }
    }
}

// ========================================================================= Kernel 2: B2-S TC gather + Head 2 fwd/bwd
// 4 warps/block, 32-edge radial eval, tensor-core G2 = Phi^T @ Xm (m16n8k16, PE 3 exact).
template <int PD>
__global__ void __launch_bounds__(128) kt_b2s_k2(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2s w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, const float* __restrict__ sw,
    float* __restrict__ Eml, TcB2sBufs b) {
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;
    __shared__ float sW2[kNB * kCm];
    __shared__ float sM[4][16 * kCm];
    __shared__ __half sPhiH[4][32][kNB];
    __shared__ __half sPhiL[4][32][kNB];
    __shared__ __half sXmH[4][32][24];
    __shared__ __half sXmL[4][32][24];
    __shared__ int sJ[4][32];
    if (threadIdx.x < kNB * kCm) sW2[threadIdx.x] = __ldg(w2.W2 + threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * 4 + wid;
    if (tile >= ntile) return;

    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int k4 = lane & 3, e8 = lane >> 2;
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    const float irc = 1.0f / w.rc;
    float* sm = sM[wid];

    int my0 = 0, my1 = 0;
    if (lane < 16) {
        const int i = ta[lane];
        if (i >= 0) { my0 = __ldg(row + i); my1 = __ldg(row + i + 1); }
    }

    for (int a = 0; a < 16; ++a) {
        const int c0 = __shfl_sync(FULL, my0, a), c1 = __shfl_sync(FULL, my1, a);
        float G2[2][4], G2x[2][4];
        zero(G2);
        zero(G2x);
        for (int cc = c0; cc < c1; cc += 32) {
            const int ne = min(32, c1 - cc);
            const int nks = (ne + 15) >> 4;
            const int ne16 = nks << 4;
            if (lane < ne) {
                const float4 v = __ldg(vec4 + cc + lane);
                sJ[wid][lane] = (int)(__float_as_uint(v.w) >> 3);
                const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
                const float ir = fast_rsqrt(r2);
                float phi[kMaxNB];
                radial_val_tc(r2 * ir, irc, w.warp, phi);
#pragma unroll
                for (int q = 0; q < kNB / 2; ++q) {
                    uint32_t h, l;
                    split<3>(phi[2 * q], phi[2 * q + 1], h, l);
                    *reinterpret_cast<uint32_t*>(&sPhiH[wid][lane][2 * q]) = h;
                    *reinterpret_cast<uint32_t*>(&sPhiL[wid][lane][2 * q]) = l;
                }
            } else if (lane < ne16) {
                *reinterpret_cast<uint4*>(&sPhiH[wid][lane][0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sPhiL[wid][lane][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncwarp();
            for (int eb = 0; eb < ne16; eb += 8) {
                const int e = eb + e8;
                if (e < ne) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(b.dXmMb + (size_t)sJ[wid][e] * 32) + k4);
                    uint32_t h0, l0, h1, l1;
                    split<3>(xv.x, xv.y, h0, l0);
                    split<3>(xv.z, xv.w, h1, l1);
                    *reinterpret_cast<uint2*>(&sXmH[wid][e][4 * k4]) = make_uint2(h0, h1);
                    *reinterpret_cast<uint2*>(&sXmL[wid][e][4 * k4]) = make_uint2(l0, l1);
                } else {
                    *reinterpret_cast<uint2*>(&sXmH[wid][e][4 * k4]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sXmL[wid][e][4 * k4]) = make_uint2(0u, 0u);
                }
            }
            __syncwarp();
            for (int ks = 0; ks < nks; ++ks) {
                uint32_t ah[4], al[4], bh[4], bl[4];
                const int ea = 16 * ks + r8 + 8 * (mat >> 1);
                ldsm4t(ah, &sPhiH[wid][ea][0]);
                ldsm4t(al, &sPhiL[wid][ea][0]);
                const int eb = 16 * ks + r8 + 8 * (mat & 1);
                const int sb = 8 * (mat >> 1);
                ldsm4t(bh, &sXmH[wid][eb][sb]);
                ldsm4t(bl, &sXmL[wid][eb][sb]);
                mma_p<3>(G2[0], G2x[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma_p<3>(G2[1], G2x[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
            __syncwarp();
        }
        fin(G2, G2x);
        float v0 = G2[0][0] * sW2[g8 * kCm + 2 * t4];
        float v1 = G2[0][1] * sW2[g8 * kCm + 2 * t4 + 1];
        float v2 = G2[1][0] * sW2[g8 * kCm + 8 + 2 * t4];
        float v3 = G2[1][1] * sW2[g8 * kCm + 8 + 2 * t4 + 1];
        v0 += __shfl_xor_sync(FULL, v0, 16); v0 += __shfl_xor_sync(FULL, v0, 8); v0 += __shfl_xor_sync(FULL, v0, 4);
        v1 += __shfl_xor_sync(FULL, v1, 16); v1 += __shfl_xor_sync(FULL, v1, 8); v1 += __shfl_xor_sync(FULL, v1, 4);
        v2 += __shfl_xor_sync(FULL, v2, 16); v2 += __shfl_xor_sync(FULL, v2, 8); v2 += __shfl_xor_sync(FULL, v2, 4);
        v3 += __shfl_xor_sync(FULL, v3, 16); v3 += __shfl_xor_sync(FULL, v3, 8); v3 += __shfl_xor_sync(FULL, v3, 4);
        if (g8 == 0) {
            sm[a * kCm + 2 * t4] = v0;
            sm[a * kCm + 2 * t4 + 1] = v1;
            sm[a * kCm + 8 + 2 * t4] = v2;
            sm[a * kCm + 8 + 2 * t4 + 1] = v3;
        }
    }
    __syncwarp();

    // Head 2 forward: Z2 = [Hh | m] W3f^T + alpha2, H2 = silu(Z2), Eml += scale <u2, H2>
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    uint32_t z2bh[2][4], z2bl[2][4];
    const float sw0 = ia0 >= 0 ? __ldg(sw + ia0) : 0.0f, sw1 = ia1 >= 0 ? __ldg(sw + ia1) : 0.0f;
    {
        float z2[4][4], z2x[4][4];
        zero(z2);
        zero(z2x);
        const uint32_t* hhSrc = b.dHhh + (size_t)tile * 4 * 4 * 32 + lane;
        const uint32_t* hlSrc = b.dHhl + (size_t)tile * 4 * 4 * 32 + lane;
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
        {
            float m0[4] = {sm[g8 * kCm + 2 * t4], sm[g8 * kCm + 2 * t4 + 1],
                           sm[(g8 + 8) * kCm + 2 * t4], sm[(g8 + 8) * kCm + 2 * t4 + 1]};
            float m1[4] = {sm[g8 * kCm + 8 + 2 * t4], sm[g8 * kCm + 8 + 2 * t4 + 1],
                           sm[(g8 + 8) * kCm + 8 + 2 * t4], sm[(g8 + 8) * kCm + 8 + 2 * t4 + 1]};
            uint32_t mh[4], ml[4];
            frag<PD>(m0, m1, mh, ml);
            const size_t pb = (size_t)4 * 4 * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(z2[j], z2x[j], mh, ml, ldw<PD>(w2.W3T, pb + j * 32));
        }
        fin(z2, z2x);
        const float* alp2 = w2.alpha2 + zt * kH2;
        const float* uu2 = w2.u2 + zt * kH2;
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
        frag<PD>(z2[0], z2[1], z2bh[0], z2bl[0]);
        frag<PD>(z2[2], z2[3], z2bh[1], z2bl[1]);
    }

    // Head 2 backward: In2b = Z2b W3f -> Hb (0..63, plus E1 head grad) and mb (64..79)
    {
        const float* uu = w.u + zt * kH;
        float* hbDst = b.dHb + (size_t)tile * 8 * 4 * 32 + lane;
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
            float hb[4][4], hbx[4][4];
            zero(hb);
            zero(hbx);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const size_t pb = ((size_t)ks * 10 + 4 * jh) * 32 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], z2bh[ks], z2bl[ks], ldw<PD>(w2.W3, pb + j * 32));
            }
            fin(hb, hbx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = 4 * jh + j;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int h = 8 * jj + 2 * t4 + c;
                    const float u_ = __ldg(uu + h);
                    hbDst[(jj * 4 + c) * 32] = hb[j][c] + w.scale * sw0 * u_;
                    hbDst[(jj * 4 + 2 + c) * 32] = hb[j][2 + c] + w.scale * sw1 * u_;
                }
            }
        }
        float mb[2][4], mbx[2][4];
        zero(mb);
        zero(mbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = ((size_t)ks * 10 + 8) * 32 + lane;
            mma_w<PD>(mb[0], mbx[0], z2bh[ks], z2bl[ks], ldw<PD>(w2.W3, pb));
            mma_w<PD>(mb[1], mbx[1], z2bh[ks], z2bl[ks], ldw<PD>(w2.W3, pb + 32));
        }
        fin(mb, mbx);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 8 * j + 2 * t4;
            if (ia0 >= 0) *reinterpret_cast<float2*>(b.dXmMb + (size_t)ia0 * 32 + kCm + c) = make_float2(mb[j][0], mb[j][1]);
            if (ia1 >= 0) *reinterpret_cast<float2*>(b.dXmMb + (size_t)ia1 * 32 + kCm + c) = make_float2(mb[j][2], mb[j][3]);
        }
    }
}

// ========================================================================= Kernel 2b: high-occupancy float2 4-edge SIMT xmb + L2 forces
// 1 warp per atom, 4 warps/block, 32-edge radial eval (all 32 lanes active), 4 edges/iter (8 threads/edge, float2 loads
// of interleaved dXmMb [N][32] from one 128B L1 cache line), 3 shuffles per 4 edges, ~10.7 KB/block smem.
template <int ASM>
__global__ void __launch_bounds__(128) kt_b2s_k2b(
    int N, TcW2s w2, const int* __restrict__ row, const float4* __restrict__ vec4, TcB2sBufs b,
    float* __restrict__ g, float* __restrict__ F) {
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;
    __shared__ float sW2[kNB * kCm];
    __shared__ float sPhi[4][32][kNB];
    __shared__ float sDphi[4][32][kNB];
    __shared__ float sU[4][32][3];
    __shared__ int sJ[4][32];
    if (threadIdx.x < kNB * kCm) sW2[threadIdx.x] = __ldg(w2.W2 + threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int i = blockIdx.x * 4 + wid;
    if (i >= N) return;
    const int g4 = lane >> 3, k8 = lane & 7;
    const float irc = 1.0f / w.rc;

    const float2 mbi = __ldg(reinterpret_cast<const float2*>(b.dXmMb + (size_t)i * 32 + kCm) + k8);
    float g2bx[kNB], g2by[kNB], g2x[kNB], g2y[kNB];
#pragma unroll
    for (int n = 0; n < kNB; ++n) {
        g2bx[n] = sW2[n * kCm + 2 * k8] * mbi.x;
        g2by[n] = sW2[n * kCm + 2 * k8 + 1] * mbi.y;
        g2x[n] = 0.0f;
        g2y[n] = 0.0f;
    }
    float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
    const int c0 = __ldg(row + i), c1 = __ldg(row + i + 1);
    for (int cc = c0; cc < c1; cc += 32) {
        const int ne = min(32, c1 - cc);
        if (lane < ne) {
            const float4 v = __ldg(vec4 + cc + lane);
            sJ[wid][lane] = (int)(__float_as_uint(v.w) >> 3);
            const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
            const float ir = fast_rsqrt(r2);
            sU[wid][lane][0] = v.x * ir; sU[wid][lane][1] = v.y * ir; sU[wid][lane][2] = v.z * ir;
            float phi[kMaxNB], dphi[kMaxNB];
            radial_tc(r2 * ir, irc, w.warp, phi, dphi);
#pragma unroll
            for (int n = 0; n < kNB; ++n) {
                sPhi[wid][lane][n] = phi[n];
                sDphi[wid][lane][n] = dphi[n];
            }
        }
        __syncwarp();
        for (int tb = 0; tb < ne; tb += 4) {
            const int t = tb + g4;
            float dot = 0.0f;
            int j = 0;
            if (t < ne) {
                j = sJ[wid][t];
                const float* base = b.dXmMb + (size_t)j * 32;
                const float2 xv = __ldg(reinterpret_cast<const float2*>(base) + k8);
                const float2 mv = __ldg(reinterpret_cast<const float2*>(base + kCm) + k8);
                float dx = 0.0f, dy = 0.0f;
#pragma unroll
                for (int n = 0; n < kNB; ++n) {
                    const float ph = sPhi[wid][t][n], dp = sDphi[wid][t][n];
                    g2x[n] += ph * mv.x;
                    g2y[n] += ph * mv.y;
                    dx += g2bx[n] * dp;
                    dy += g2by[n] * dp;
                }
                dot = dx * xv.x + dy * xv.y;
            }
            dot += __shfl_xor_sync(FULL, dot, 4);
            dot += __shfl_xor_sync(FULL, dot, 2);
            dot += __shfl_xor_sync(FULL, dot, 1);
            if (k8 == 0 && t < ne) {
                const float fx = dot * sU[wid][t][0], fy = dot * sU[wid][t][1], fz = dot * sU[wid][t][2];
                if constexpr (ASM == 0) {
                    const int e = cc + t;
                    g[3 * e + 0] = fx; g[3 * e + 1] = fy; g[3 * e + 2] = fz;
                } else {
                    float* fj = F + 3 * j;
                    atomicAdd(fj, fx); atomicAdd(fj + 1, fy); atomicAdd(fj + 2, fz);
                    rfx += fx; rfy += fy; rfz += fz;
                }
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int n = 0; n < kNB; ++n) {
        g2x[n] += __shfl_xor_sync(FULL, g2x[n], 16);
        g2x[n] += __shfl_xor_sync(FULL, g2x[n], 8);
        g2y[n] += __shfl_xor_sync(FULL, g2y[n], 16);
        g2y[n] += __shfl_xor_sync(FULL, g2y[n], 8);
    }
    if (g4 == 0) {
        float vx = 0.0f, vy = 0.0f;
#pragma unroll
        for (int n = 0; n < kNB; ++n) {
            vx += sW2[n * kCm + 2 * k8] * g2x[n];
            vy += sW2[n * kCm + 2 * k8 + 1] * g2y[n];
        }
        *reinterpret_cast<float2*>(b.dXmb + (size_t)i * kCm + 2 * k8) = make_float2(vx, vy);
    }
    if constexpr (ASM == 1) {
        rfx += __shfl_xor_sync(FULL, rfx, 16); rfx += __shfl_xor_sync(FULL, rfx, 8);
        rfy += __shfl_xor_sync(FULL, rfy, 16); rfy += __shfl_xor_sync(FULL, rfy, 8);
        rfz += __shfl_xor_sync(FULL, rfz, 16); rfz += __shfl_xor_sync(FULL, rfz, 8);
        if (lane == 0) {
            float* fi = F + 3 * i;
            atomicAdd(fi, -rfx); atomicAdd(fi + 1, -rfy); atomicAdd(fi + 2, -rfz);
        }
    }
}

// ========================================================================= Kernel 3: Hb += xmb Wx + L1 dense rev + pure L1 edges bwd
template <int L, int S, int NW, int PE, int PD, int ASM, int K3 = 0, int PR = 0>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2s_k3(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2s w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, TcB2sBufs b,
    float* __restrict__ g, float* __restrict__ F) {
    using Sh = TcShape<L, S>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT + (K3 ? 2 : 0), CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS, TS = Sh::TS;
    constexpr int DT2 = CT + 2 * L;
    constexpr int STG_K3_H = (DT * 4 * 32 * 2 > Sh::STG_H) ? (DT * 4 * 32 * 2) : Sh::STG_H;
    constexpr unsigned FULL = 0xffffffffu;
    const TcW& w = w2.l1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;

    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * (2 * Sh::G_H + STG_K3_H + 16);
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, S> st{sGl + Sh::G_H};
    __half* sZero = st.b + STG_K3_H;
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
        uint32_t xh[4], xl[4];
        frag<PD>(m0, m1, xh, xl);
        const float* hbSrc = b.dHb + (size_t)tile * 8 * 4 * 32 + lane;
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
        if constexpr (PR == 0) {
            const float* ft = b.dFeat + (size_t)tile * DT * 4 * 32 + lane;
#pragma unroll
            for (int j = 0; j < DT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) slot[(j * 4 + e) * 32 + lane] = ft[(j * 4 + e) * 32];
        }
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
                    if constexpr (PR == 0) {
                        const float sa_ = K3 > 0 ? __ldg(w2.istd + 8 * jj + 2 * t4) : 1.0f;
                        const float sb_ = K3 > 0 ? __ldg(w2.istd + 8 * jj + 2 * t4 + 1) : 1.0f;
                        const float x0 = xb[j][0] * sa_, x1 = xb[j][1] * sb_, x2 = xb[j][2] * sa_, x3 = xb[j][3] * sb_;
                        const float ka = jj < CT ? 1.0f : (jj < DT2 ? 2.0f * F0 : 3.0f * F0 * F0);
                        const float kb = jj < CT ? 1.0f : (jj < DT2 ? 2.0f * F1 : 3.0f * F1 * F1);
                        const float* fs = slot + (jj * 4) * 32 + lane;
                        fb0 += ka * (fs[0] * x0 + fs[32] * x1);
                        fb1 += kb * (fs[64] * x2 + fs[96] * x3);
                        const float ma = jj < CT ? F0 : (jj < DT2 ? F0 * F0 : F0 * F0 * F0);
                        const float mb = jj < CT ? F1 : (jj < DT2 ? F1 * F1 : F1 * F1 * F1);
                        slot[(jj * 4 + 0) * 32 + lane] = x0 * ma;
                        slot[(jj * 4 + 1) * 32 + lane] = x1 * ma;
                        slot[(jj * 4 + 2) * 32 + lane] = x2 * mb;
                        slot[(jj * 4 + 3) * 32 + lane] = x3 * mb;
                    } else {
                        slot[(jj * 4 + 0) * 32 + lane] = xb[j][0];
                        slot[(jj * 4 + 1) * 32 + lane] = xb[j][1];
                        slot[(jj * 4 + 2) * 32 + lane] = xb[j][2];
                        slot[(jj * 4 + 3) * 32 + lane] = xb[j][3];
                    }
                }
        }
        if constexpr (PR == 0) {
            fb0 += __shfl_xor_sync(FULL, fb0, 1); fb0 += __shfl_xor_sync(FULL, fb0, 2);
            fb1 += __shfl_xor_sync(FULL, fb1, 1); fb1 += __shfl_xor_sync(FULL, fb1, 2);
            const float DA = (float)(NLM * kC);
            qa = w.softnorm ? 2.0f * F1a * fb0 / DA : 0.0f;
            qbb = w.softnorm ? 2.0f * F1b * fb1 / DA : 0.0f;
        }
        if constexpr (K3 > 0) {
            const float* pq3 = b.dPq3 + (size_t)tile * 3328;
            float* pq3b = b.dPq3b + (size_t)tile * 3328;
            bwd_n3_one(pq3, pq3b, g8, 2 * t4, slot[(DT2 * 4 + 0) * 32 + lane], slot[((DT2 + 1) * 4 + 0) * 32 + lane]);
            bwd_n3_one(pq3, pq3b, g8, 2 * t4 + 1, slot[(DT2 * 4 + 1) * 32 + lane], slot[((DT2 + 1) * 4 + 1) * 32 + lane]);
            bwd_n3_one(pq3, pq3b, g8 + 8, 2 * t4, slot[(DT2 * 4 + 2) * 32 + lane], slot[((DT2 + 1) * 4 + 2) * 32 + lane]);
            bwd_n3_one(pq3, pq3b, g8 + 8, 2 * t4 + 1, slot[(DT2 * 4 + 3) * 32 + lane], slot[((DT2 + 1) * 4 + 3) * 32 + lane]);
            __syncwarp();
        }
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
                if constexpr (K3 > 0) {
                    const float* pq3b = b.dPq3b + (size_t)tile * 3328;
                    if (l == 1) {
                        const int m = lm - 1;
                        float q0[4] = {pq3b[pq3_o1(m, g8, 2 * t4)], pq3b[pq3_o1(m, g8, 2 * t4 + 1)],
                                       pq3b[pq3_o1(m, g8 + 8, 2 * t4)], pq3b[pq3_o1(m, g8 + 8, 2 * t4 + 1)]};
                        float q1[4] = {pq3b[pq3_o1(m, g8, 8 + 2 * t4)], pq3b[pq3_o1(m, g8, 8 + 2 * t4 + 1)],
                                       pq3b[pq3_o1(m, g8 + 8, 8 + 2 * t4)], pq3b[pq3_o1(m, g8 + 8, 8 + 2 * t4 + 1)]};
                        uint32_t ah[4], al[4];
                        frag<PD>(q0, q1, ah, al);
#pragma unroll
                        for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], ah, al, ldw<PD>(w2.Wp3[1], (size_t)j * 32 + lane));
                    } else if (l == 2) {
                        const int m = lm - 4;
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int co = 16 * ks;
                            float q0[4] = {pq3b[pq3_o2(m, g8, co + 2 * t4)], pq3b[pq3_o2(m, g8, co + 2 * t4 + 1)],
                                           pq3b[pq3_o2(m, g8 + 8, co + 2 * t4)], pq3b[pq3_o2(m, g8 + 8, co + 2 * t4 + 1)]};
                            float q1[4] = {pq3b[pq3_o2(m, g8, co + 8 + 2 * t4)], pq3b[pq3_o2(m, g8, co + 8 + 2 * t4 + 1)],
                                           pq3b[pq3_o2(m, g8 + 8, co + 8 + 2 * t4)], pq3b[pq3_o2(m, g8 + 8, co + 8 + 2 * t4 + 1)]};
                            uint32_t ah[4], al[4];
                            frag<PD>(q0, q1, ah, al);
                            const size_t pb = (size_t)ks * CT * 32 + lane;
#pragma unroll
                            for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], ah, al, ldw<PD>(w2.Wp3[2], pb + j * 32));
                        }
                    }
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
    } else {
        // P-block fused backward (PR = 16 or 32, L == 2, K3 == 0)
        const float* pu = b.dPu + (size_t)tile * 9 * 16 * (2 * PR);
        float* pb = b.dPb + (size_t)tile * 24 * 16 * PR;
        float* ap = b.dAp + (size_t)tile * 9 * 16 * 32;
        float* pub = b.dPub + (size_t)tile * 9 * 16 * (2 * PR);
        // Pass 1: Apb -> PBb = Apb @ Wpo[l], Ahb_lin = Apb @ WlinP[l] (overwrites ap)
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float Apb[CT][4];
            if (l == 0) {
#pragma unroll
                for (int j = 0; j < CT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) Apb[j][e] = slot[(j * 4 + e) * 32 + lane];
            } else {
                float Ap[CT][4];
#pragma unroll
                for (int j = 0; j < CT; ++j) {
                    const float2 v0 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4));
                    const float2 v1 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4));
                    Ap[j][0] = v0.x; Ap[j][1] = v0.y; Ap[j][2] = v1.x; Ap[j][3] = v1.y;
                }
                float P[4][4], PB_[4][4];
                load_PQ(l, Ap, P);
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float xd = slot[((CT + 2 * (l - 1) + j) * 4 + e) * 32 + lane];
                        PB_[j][e] = xd * P[j + 2][e];
                        PB_[j + 2][e] = xd * P[j][e];
                    }
                float apbx[CT][4];
                zero(Apb); zero(apbx);
#pragma unroll
                for (int ks = 0; ks < kNP / 16; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(PB_[2 * ks], PB_[2 * ks + 1], ah, al);
                    const size_t pwp = (size_t)ks * CT * 32 + lane;
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Apb[j], apbx[j], ah, al, ldw<PD>(w.Wp[l], pwp + j * 32));
                }
                fin(Apb, apbx);
            }
            // PBb[lm] = Apb @ Wpo[l] in chunks of 4 n-tiles (32 cols)
            const int npo_t = (l == 1 ? 2 * PR : 3 * PR) / 8;  // 4,6 (PR=16) or 8,12 (PR=32)
            for (int cb = 0; cb < npo_t; cb += 4) {
                float O[4][4], Ox[4][4];
                zero(O); zero(Ox);
#pragma unroll
                for (int ks = 0; ks < kC / 16; ++ks) {
                    uint32_t ah[4], al[4];
                    frag<PD>(Apb[2 * ks], Apb[2 * ks + 1], ah, al);
                    const size_t pbo = ((size_t)ks * npo_t + cb) * 32 + lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (cb + j < npo_t) mma_w<PD>(O[j], Ox[j], ah, al, ldw<PD>(w2.Wpo[l], pbo + j * 32));
                }
                fin(O, Ox);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (cb + j < npo_t) {
                        const int c = 8 * (cb + j) + 2 * t4;
                        *reinterpret_cast<float2*>(pb + p1_pb_o<PR>(lm, g8, c)) = make_float2(O[j][0], O[j][1]);
                        *reinterpret_cast<float2*>(pb + p1_pb_o<PR>(lm, g8 + 8, c)) = make_float2(O[j][2], O[j][3]);
                    }
            }
            // Ahb_lin = Apb @ WlinP[l] -> store to ap
            float Ahb[CT][4], Ahbx[CT][4];
            zero(Ahb); zero(Ahbx);
#pragma unroll
            for (int ks = 0; ks < kC / 16; ++ks) {
                uint32_t ah[4], al[4];
                frag<PD>(Apb[2 * ks], Apb[2 * ks + 1], ah, al);
                const size_t pbl = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ahb[j], Ahbx[j], ah, al, ldw<PD>(w2.WlinP[l], pbl + j * 32));
            }
            fin(Ahb, Ahbx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4)) = make_float2(Ahb[j][0], Ahb[j][1]);
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(Ahb[j][2], Ahb[j][3]);
            }
        }
        __syncwarp();
        for (int idx = lane; idx < 16 * PR; idx += 32) bwd_p1_one<PR>(pu, pb, pub, idx / PR, idx % PR);
        __syncwarp();
        // Pass 2: Ahb = Ahb_lin + PUb @ Wpi[l], accumulate fb0/fb1 = <A, Ahb>
        float fb0 = 0.0f, fb1 = 0.0f;
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float Ahb[CT][4], Ahbx[CT][4];
            zero(Ahbx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 v0 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4));
                const float2 v1 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ahb[j][0] = v0.x; Ahb[j][1] = v0.y; Ahb[j][2] = v1.x; Ahb[j][3] = v1.y;
            }
            constexpr int KPI = (2 * PR) / 16;
            for (int ks = 0; ks < KPI; ++ks) {
                const int co = 16 * ks;
                const float2 a0 = *reinterpret_cast<const float2*>(pub + p1_pu_o<PR>(lm, g8, co + 2 * t4));
                const float2 a1 = *reinterpret_cast<const float2*>(pub + p1_pu_o<PR>(lm, g8 + 8, co + 2 * t4));
                const float2 b0 = *reinterpret_cast<const float2*>(pub + p1_pu_o<PR>(lm, g8, co + 8 + 2 * t4));
                const float2 b1 = *reinterpret_cast<const float2*>(pub + p1_pu_o<PR>(lm, g8 + 8, co + 8 + 2 * t4));
                float q0_[4] = {a0.x, a0.y, a1.x, a1.y}, q1_[4] = {b0.x, b0.y, b1.x, b1.y};
                uint32_t ah[4], al[4];
                frag<PD>(q0_, q1_, ah, al);
                const size_t pbi = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ahb[j], Ahbx[j], ah, al, ldw<PD>(w2.Wpi[l], pbi + j * 32));
            }
            fin(Ahb, Ahbx);
            float A[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                fb0 += A[j][0] * Ahb[j][0] + A[j][1] * Ahb[j][1];
                fb1 += A[j][2] * Ahb[j][2] + A[j][3] * Ahb[j][3];
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4)) = make_float2(Ahb[j][0], Ahb[j][1]);
                *reinterpret_cast<float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4)) = make_float2(Ahb[j][2], Ahb[j][3]);
            }
        }
        fb0 += __shfl_xor_sync(FULL, fb0, 1); fb0 += __shfl_xor_sync(FULL, fb0, 2);
        fb1 += __shfl_xor_sync(FULL, fb1, 1); fb1 += __shfl_xor_sync(FULL, fb1, 2);
        const float DA = (float)(NLM * kC);
        qa = w.softnorm ? 2.0f * F1a * fb0 / DA : 0.0f;
        qbb = w.softnorm ? 2.0f * F1b * fb1 / DA : 0.0f;
        // Pass 3: Ab = F0 * Ahb + qa * A -> gb = Ab @ C1T[l] -> sGh/sGl
        for (int lm = 0; lm < 9; ++lm) {
            const int l = l_of<float>(lm);
            float A[CT][4], Ab[CT][4];
            load_A(lm, A);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float2 v0 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8, 8 * j + 2 * t4));
                const float2 v1 = *reinterpret_cast<const float2*>(ap + p1_ap_o(lm, g8 + 8, 8 * j + 2 * t4));
                Ab[j][0] = F0 * v0.x + qa * A[j][0]; Ab[j][1] = F0 * v0.y + qa * A[j][1];
                Ab[j][2] = F1 * v1.x + qbb * A[j][2]; Ab[j][3] = F1 * v1.y + qbb * A[j][3];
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

    // 3. Pure L1 edge backward (zero scattered dXm/dMb loads)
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
                const int c2 = 16 + 8 * s;
#pragma unroll
                for (int q = 0; q < kNB / 4; ++q) {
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
