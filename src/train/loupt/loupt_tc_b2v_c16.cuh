#pragma once
// Loup-T: Compact Layer 1 (C=16, K2=8, H=32) + Split-List Dual-Cutoff (rc1 <= rc)
//         + B2-V v3 (FP16 dSend/dRecvB, register-cached radial weights, zero-atomic symmetric forces in k2b).
// Fixed shapes: L=2, C=16, K2=8 (np=16), K3=0, H=32, Cm=16, Cv in {4, 8}, H2=32, NB in {4, 8}, S in {2, 3}.

#include "loupt_tc_b2v.cuh"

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

// ========================================================================= Kernel 1: Compact L1 (C=16, K2=8, H=32) + xm, vs, vr
template <int L, int S, int NW, int PE, int PD, int CV, int NB = 8>
__global__ void __launch_bounds__(NW * 32) kt_b2v16_k1(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v w2,
    const int* __restrict__ row1, const float4* __restrict__ vec4_1, float* __restrict__ Eml, TcB2vBufs b) {
    using Sh = TcShape16<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, DK = Sh::DK, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr int PWH = Sh::PER_WARP_H;
    constexpr int SSTR = b2v_send_stride<CV>();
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

    // 1. L1 edges -> swizzled sGh/sGl
    {
        int ca, cc, ce;
        first(ca, cc, ce);
        EIn cur;
        load(ca, cc, ce, cur);
        for (int a = 0; a < 16; ++a) {
            float G[NTS][4], Gx[NTS][4];
            zero(G); zero(Gx);
            while (ca == a) {
                int na = ca, nc = cc + 32, nce = ce;
                seek(na, nc, nce);
                EIn nxt;
                load(na, nc, nce, nxt);
                st.zero_b(lane);
                const int m = min(32, ce - cc);
                if (lane < m) {
                    float phi[NB], dphi[NB], Y[NLM];
                    const float r = sqrtf(cur.x * cur.x + cur.y * cur.y + cur.z * cur.z);
                    const float ir = 1.0f / r;
                    radial_tc<NB>(r, irc, w.warp, phi, dphi);
                    sh_val<L>(cur.x * ir, cur.y * ir, cur.z * ir, Y);
                    const int s0 = cur.s * NB;
#pragma unroll
                    for (int lm = 0; lm < NLM; ++lm) {
                        uint16_t hh, hl;
                        split1<PE>(Y[lm], hh, hl);
                        st.y[lm * 32 + lane] = hh;
                        if constexpr (PE >= 2) st.yl[lm * 32 + lane] = hl;
                    }
#pragma unroll
                    for (int n = 0; n < NB; ++n) {
                        uint16_t hh, hl;
                        split1<PE>(phi[n], hh, hl);
                        st.b[Sh::tofs(lane, s0 + n)] = hh;
                        if constexpr (PE >= 2) st.bl[Sh::tofs(lane, s0 + n)] = hl;
                    }
                }
                __syncwarp();
                const int yrow = r8 + 8 * (mat & 1), bcol = 8 * (mat & 1);
                for (int ks = 0; ks < 2; ++ks) {
                    const int e0 = 16 * ks;
                    if (e0 >= m) break;
                    uint32_t ah[4], al[4];
                    ldsm4(ah, st.y + yrow * 32 + e0 + 8 * (mat >> 1));
                    if constexpr (PE >= 2) ldsm4(al, st.yl + yrow * 32 + e0 + 8 * (mat >> 1));
#pragma unroll
                    for (int j = 0; j < NTS; ++j) {
                        uint32_t bh[2], bl[2];
                        ldsm2t(bh, st.b + Sh::tofs(e0 + r8 + 8 * (mat >> 1), 8 * j + bcol));
                        if constexpr (PE >= 2) ldsm2t(bl, st.bl + Sh::tofs(e0 + r8 + 8 * (mat >> 1), 8 * j + bcol));
                        mma_a<PE>(G[j], Gx[j], ah, al, bh, bl);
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

    // 2. Compact L1 dense forward (C=16, K2=8, H=32) + vs, vr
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

    constexpr int NVT = (2 * CV) / 8;  // 1 (CV=4) or 2 (CV=8)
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
                for (int j = 0; j < NVT; ++j) {
                    const int c = 8 * j + 2 * t4;
                    sVraw[(m * 16 + g8) * (2 * CV) + c] = vr_t[j][0];
                    sVraw[(m * 16 + g8) * (2 * CV) + c + 1] = vr_t[j][1];
                    sVraw[(m * 16 + g8 + 8) * (2 * CV) + c] = vr_t[j][2];
                    sVraw[(m * 16 + g8 + 8) * (2 * CV) + c + 1] = vr_t[j][3];
                }
            }
        }
    }
    q0 += __shfl_xor_sync(FULL, q0, 1); q0 += __shfl_xor_sync(FULL, q0, 2);
    q1 += __shfl_xor_sync(FULL, q1, 1); q1 += __shfl_xor_sync(FULL, q1, 2);
    const float DA = (float)(NLM * kC16);
    float F0 = 1.0f, F1 = 1.0f;
    if (w.softnorm) {
        float d0 = 0.0f, d1 = 0.0f;
        softnorm_f<float>(q0 / DA, w.sigma0, F0, d0);
        softnorm_f<float>(q1 / DA, w.sigma0, F1, d1);
    }
    if (t4 == 0) {
        b.dF0[((size_t)tile * 4 + 0) * 32 + lane] = F0;
        b.dF0[((size_t)tile * 4 + 1) * 32 + lane] = F1;
    }
    // Scale vs, vr by softnorm F and write FP16 vs to dSend, FP32 vr to dVr
    if constexpr (CV == 8) {
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const float* r0 = sVraw + (m * 16 + g8) * 16;
            const float* r1 = sVraw + (m * 16 + g8 + 8) * 16;
            if (ia0 >= 0) {
                *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * 8 + 2 * t4) =
                    __float22half2_rn(make_float2(F0 * r0[2 * t4], F0 * r0[2 * t4 + 1]));
                *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 8 + 2 * t4) =
                    make_float2(F0 * r0[8 + 2 * t4], F0 * r0[8 + 2 * t4 + 1]);
            }
            if (ia1 >= 0) {
                *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * 8 + 2 * t4) =
                    __float22half2_rn(make_float2(F1 * r1[2 * t4], F1 * r1[2 * t4 + 1]));
                *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 8 + 2 * t4) =
                    make_float2(F1 * r1[8 + 2 * t4], F1 * r1[8 + 2 * t4 + 1]);
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const float* r0 = sVraw + (m * 16 + g8) * 8;
            const float* r1 = sVraw + (m * 16 + g8 + 8) * 8;
            if (t4 < 2) {
                if (ia0 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia0 * SSTR + 16 + m * 4 + 2 * t4) =
                    __float22half2_rn(make_float2(F0 * r0[2 * t4], F0 * r0[2 * t4 + 1]));
                if (ia1 >= 0) *reinterpret_cast<__half2*>(b.dSend + (size_t)ia1 * SSTR + 16 + m * 4 + 2 * t4) =
                    __float22half2_rn(make_float2(F1 * r1[2 * t4], F1 * r1[2 * t4 + 1]));
            } else {
                const int k = 2 * (t4 - 2);
                if (ia0 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia0 * 3 + m) * 4 + k) =
                    make_float2(F0 * r0[4 + k], F0 * r0[4 + k + 1]);
                if (ia1 >= 0) *reinterpret_cast<float2*>(b.dVr + ((size_t)ia1 * 3 + m) * 4 + k) =
                    make_float2(F1 * r1[4 + k], F1 * r1[4 + k + 1]);
            }
        }
    }

    // Save feat & build xn
    float xn[DT][4];
#pragma unroll
    for (int j = 0; j < DT; ++j) {
        const float* fdst = b.dFeat + ((size_t)tile * DT + j) * 128;
        float* fdst_w = const_cast<float*>(fdst);
        fdst_w[0 * 32 + lane] = feat[j][0]; fdst_w[1 * 32 + lane] = feat[j][1];
        fdst_w[2 * 32 + lane] = feat[j][2]; fdst_w[3 * 32 + lane] = feat[j][3];
        const float s0 = (j < CT) ? F0 : F0 * F0;
        const float s1 = (j < CT) ? F1 : F1 * F1;
        const int c0 = 8 * j + 2 * t4;
        const float m0 = __ldg(w.mu + c0), m1 = __ldg(w.mu + c0 + 1);
        const float i0 = __ldg(w.istd + c0), i1 = __ldg(w.istd + c0 + 1);
        xn[j][0] = (s0 * feat[j][0] - m0) * i0; xn[j][1] = (s0 * feat[j][1] - m1) * i1;
        xn[j][2] = (s1 * feat[j][2] - m0) * i0; xn[j][3] = (s1 * feat[j][3] - m1) * i1;
    }
    uint32_t xnh[DK][4], xnl[DK][4];
#pragma unroll
    for (int k = 0; k < DK; ++k) frag<PD>(xn[2 * k], xn[2 * k + 1], xnh[k], xnl[k]);

    // 3. Head 1 (H=32 -> 4 n-tiles, 2 k-steps) -> E1, dSilud, dHhh/dHhl, xm -> FP16 dSend[ia, 0..15]
    {
        float e0 = 0.0f, e1 = 0.0f;
        float xm[2][4], xmx[2][4];
        zero(xm); zero(xmx);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            float d[2][4], dx[2][4];
            zero(d); zero(dx);
#pragma unroll
            for (int k = 0; k < DK; ++k) {
                const size_t pb = ((size_t)k * 4 + 2 * hb) * 32 + lane;
                mma_w<PD>(d[0], dx[0], xnh[k], xnl[k], ldw<PD>(w.W1, pb));
                mma_w<PD>(d[1], dx[1], xnh[k], xnl[k], ldw<PD>(w.W1, pb + 32));
            }
            fin(d, dx);
            float h[2][4], sd[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = 16 * hb + 8 * j + 2 * t4;
                const float b0 = __ldg(w.b1 + zt * kH16 + c), b1 = __ldg(w.b1 + zt * kH16 + c + 1);
                const float a0 = __ldg(w.alpha1 + zt * kH16 + c), a1 = __ldg(w.alpha1 + zt * kH16 + c + 1);
                const float u0 = __ldg(w.u1 + zt * kH16 + c), u1 = __ldg(w.u1 + zt * kH16 + c + 1);
                float sg0, sg1, sg2, sg3;
                silu_fd(d[j][0] + b0, h[j][0], sg0); silu_fd(d[j][1] + b1, h[j][1], sg1);
                silu_fd(d[j][2] + b0, h[j][2], sg2); silu_fd(d[j][3] + b1, h[j][3], sg3);
                h[j][0] *= a0; h[j][1] *= a1; h[j][2] *= a0; h[j][3] *= a1;
                sd[j][0] = a0 * sg0; sd[j][1] = a1 * sg1; sd[j][2] = a0 * sg2; sd[j][3] = a1 * sg3;
                e0 += u0 * h[j][0] + u1 * h[j][1];
                e1 += u0 * h[j][2] + u1 * h[j][3];
                float* sdst = b.dSilud + ((size_t)tile * 4 + 2 * hb + j) * 128;
                sdst[0 * 32 + lane] = sd[j][0]; sdst[1 * 32 + lane] = sd[j][1];
                sdst[2 * 32 + lane] = sd[j][2]; sdst[3 * 32 + lane] = sd[j][3];
            }
            uint32_t hh[4], hl[4];
            frag<PD>(h[0], h[1], hh, hl);
            uint32_t* hdsth = b.dHhh + ((size_t)tile * 2 + hb) * 128;
            uint32_t* hdstl = b.dHhl + ((size_t)tile * 2 + hb) * 128;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                hdsth[r * 32 + lane] = hh[r];
                if constexpr (PD >= 2) hdstl[r * 32 + lane] = hl[r];
            }
            const size_t pbx = (size_t)hb * 2 * 32 + lane;
            mma_w<PD>(xm[0], xmx[0], hh, hl, ldw<PD>(w2.WxT, pbx));
            mma_w<PD>(xm[1], xmx[1], hh, hl, ldw<PD>(w2.WxT, pbx + 32));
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

// ========================================================================= Kernel 2: B2-V16 32-edge radial staging + Head 2 (H=32) TC fwd/bwd
template <int PD, int CV, int NB = 8>
__global__ void __launch_bounds__(128) kt_b2v16_k2(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, const float* __restrict__ sw,
    float* __restrict__ Eml, TcB2vBufs b) {
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int SSTR = b2v_send_stride<CV>();
    constexpr int RSTR = b2v_recv_stride<CV>();
    constexpr int D2F = kCm + 6 * CV;             // 40 (CV=4) or 64 (CV=8)
    constexpr int D2P = (D2F + 15) / 16 * 16;     // 48 (CV=4) or 64 (CV=8)
    constexpr int K2S = D2P / 16;                 // 3 (CV=4) or 4 (CV=8)
    constexpr int W3T_N = 2 + K2S;                // 5 (CV=4 -> 80 cols) or 6 (CV=8 -> 96 cols)
    constexpr int W3_NT = W3T_N * 2;              // 10 or 12 n-tiles of 8 cols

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

    // 1. 32-edge parallel radial staging + register-cached radial weights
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
            rw0[n] = sW2[woff]; rw1[n] = sW2[woff + 1]; rw2[n] = sW2[woff + 2]; rw3[n] = sW2[woff + 3];
            const int nk = n * 4 + k4;
            rwd[n] = sWvd[nk]; rwt[n] = sWvt[nk]; rwl[n] = sWvl[nk]; rwg[n] = sWvg[nk];
        }
    }
    for (int a = 0; a < 16; ++a) {
        const int ia = __shfl_sync(FULL, myi, a);
        const int e0 = __shfl_sync(FULL, my0, a);
        const int e1 = __shfl_sync(FULL, my1, a);
        if (ia < 0) {
            for (int c = lane; c < D2P; c += 32) sM[wid][a][c] = 0.0f;
            continue;
        }
        if constexpr (CV == 8) {
            const int g4 = lane >> 3, k8 = lane & 7;
            float ms0 = 0.0f, ms1 = 0.0f, md = 0.0f;
            float d1x = 0.0f, d1y = 0.0f, d1z = 0.0f;
            float d2x = 0.0f, d2y = 0.0f, d2z = 0.0f;
            for (int base = e0; base < e1; base += 32) {
                const int cnt = min(32, e1 - base);
                if (lane < cnt) {
                    const float4 v = __ldg(vec4 + base + lane);
                    const unsigned meta = __float_as_uint(v.w);
                    sJ[wid][lane] = (int)(meta >> 3);
                    const float r = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
                    const float ir = 1.0f / r;
                    sUx[wid][lane] = v.x * ir; sUy[wid][lane] = v.y * ir; sUz[wid][lane] = v.z * ir;
                    float phi[NB], dphi[NB];
                    radial_tc<NB>(r, irc, warp, phi, dphi);
#pragma unroll
                    for (int n = 0; n < NB; ++n) sPhi[wid][n][lane] = phi[n];
                }
                __syncwarp();
                for (int ee = g4; ee < cnt; ee += 4) {
                    const int j = sJ[wid][ee];
                    const float ux = sUx[wid][ee], uy = sUy[wid][ee], uz = sUz[wid][ee];
                    const __half* sj = b.dSend + (size_t)j * SSTR;
                    const float2 xm2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sj + 2 * k8)));
                    const float vsx = __half2float(__ldg(sj + 16 + k8));
                    const float vsy = __half2float(__ldg(sj + 24 + k8));
                    const float vsz = __half2float(__ldg(sj + 32 + k8));
                    const float udot = ux * vsx + uy * vsy + uz * vsz;
                    float s0 = 0.0f, s1 = 0.0f, wd = 0.0f, wt = 0.0f, wl = 0.0f, wg = 0.0f;
#pragma unroll
                    for (int n = 0; n < NB; ++n) {
                        const float ph = sPhi[wid][n][ee];
                        s0 += ph * rw0[n]; s1 += ph * rw1[n];
                        wd += ph * rwd[n]; wt += ph * rwt[n]; wl += ph * rwl[n]; wg += ph * rwg[n];
                    }
                    ms0 += s0 * xm2.x; ms1 += s1 * xm2.y;
                    md += wd * udot;
                    const float ul1 = wl * udot;
                    d1x += wt * vsx + ul1 * ux; d1y += wt * vsy + ul1 * uy; d1z += wt * vsz + ul1 * uz;
                    const float ug2 = wg * udot;
                    d2x += ug2 * ux; d2y += ug2 * uy; d2z += ug2 * uz;
                }
                __syncwarp();
            }
            auto red4 = [&](float v) {
                v += __shfl_xor_sync(FULL, v, 8);
                v += __shfl_xor_sync(FULL, v, 16);
                return v;
            };
            ms0 = red4(ms0); ms1 = red4(ms1); md = red4(md);
            d1x = red4(d1x); d1y = red4(d1y); d1z = red4(d1z);
            d2x = red4(d2x); d2y = red4(d2y); d2z = red4(d2z);
            if (g4 == 0) {
                sM[wid][a][2 * k8] = ms0; sM[wid][a][2 * k8 + 1] = ms1;
                sM[wid][a][kCm + k8] = md;
                sD1[wid][a][0][k8] = d1x; sD1[wid][a][1][k8] = d1y; sD1[wid][a][2][k8] = d1z;
                sD2[wid][a][0][k8] = d2x; sD2[wid][a][1][k8] = d2y; sD2[wid][a][2][k8] = d2z;
                const float rx = __ldg(b.dVr + ((size_t)ia * 3 + 0) * 8 + k8);
                const float ry = __ldg(b.dVr + ((size_t)ia * 3 + 1) * 8 + k8);
                const float rz = __ldg(b.dVr + ((size_t)ia * 3 + 2) * 8 + k8);
                sM[wid][a][kCm + 8 + k8]  = rx * d1x + ry * d1y + rz * d1z;
                sM[wid][a][kCm + 16 + k8] = rx * d2x + ry * d2y + rz * d2z;
                sM[wid][a][kCm + 24 + k8] = d1x * d1x + d1y * d1y + d1z * d1z;
                sM[wid][a][kCm + 32 + k8] = d2x * d2x + d2y * d2y + d2z * d2z;
                sM[wid][a][kCm + 40 + k8] = d1x * d2x + d1y * d2y + d1z * d2z;
            }
        } else {
            const int g8e = lane >> 2, k4 = lane & 3;
            float ms0 = 0.0f, ms1 = 0.0f, ms2 = 0.0f, ms3 = 0.0f, md = 0.0f;
            float d1x = 0.0f, d1y = 0.0f, d1z = 0.0f;
            float d2x = 0.0f, d2y = 0.0f, d2z = 0.0f;
            for (int base = e0; base < e1; base += 32) {
                const int cnt = min(32, e1 - base);
                if (lane < cnt) {
                    const float4 v = __ldg(vec4 + base + lane);
                    const unsigned meta = __float_as_uint(v.w);
                    sJ[wid][lane] = (int)(meta >> 3);
                    const float r = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
                    const float ir = 1.0f / r;
                    sUx[wid][lane] = v.x * ir; sUy[wid][lane] = v.y * ir; sUz[wid][lane] = v.z * ir;
                    float phi[NB], dphi[NB];
                    radial_tc<NB>(r, irc, warp, phi, dphi);
#pragma unroll
                    for (int n = 0; n < NB; ++n) sPhi[wid][n][lane] = phi[n];
                }
                __syncwarp();
                for (int ee = g8e; ee < cnt; ee += 8) {
                    const int j = sJ[wid][ee];
                    const float ux = sUx[wid][ee], uy = sUy[wid][ee], uz = sUz[wid][ee];
                    const __half* sj = b.dSend + (size_t)j * SSTR;
                    const uint2 xm_h4 = __ldg(reinterpret_cast<const uint2*>(sj + 4 * k4));
                    const float2 xma = __half22float2(*reinterpret_cast<const __half2*>(&xm_h4.x));
                    const float2 xmb_ = __half22float2(*reinterpret_cast<const __half2*>(&xm_h4.y));
                    const float vsx = __half2float(__ldg(sj + 16 + k4));
                    const float vsy = __half2float(__ldg(sj + 20 + k4));
                    const float vsz = __half2float(__ldg(sj + 24 + k4));
                    const float udot = ux * vsx + uy * vsy + uz * vsz;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, wd = 0.0f, wt = 0.0f, wl = 0.0f, wg = 0.0f;
#pragma unroll
                    for (int n = 0; n < NB; ++n) {
                        const float ph = sPhi[wid][n][ee];
                        s0 += ph * rw0[n]; s1 += ph * rw1[n]; s2 += ph * rw2[n]; s3 += ph * rw3[n];
                        wd += ph * rwd[n]; wt += ph * rwt[n]; wl += ph * rwl[n]; wg += ph * rwg[n];
                    }
                    ms0 += s0 * xma.x; ms1 += s1 * xma.y; ms2 += s2 * xmb_.x; ms3 += s3 * xmb_.y;
                    md += wd * udot;
                    const float ul1 = wl * udot;
                    d1x += wt * vsx + ul1 * ux; d1y += wt * vsy + ul1 * uy; d1z += wt * vsz + ul1 * uz;
                    const float ug2 = wg * udot;
                    d2x += ug2 * ux; d2y += ug2 * uy; d2z += ug2 * uz;
                }
                __syncwarp();
            }
            auto red8 = [&](float v) {
                v += __shfl_xor_sync(FULL, v, 4);
                v += __shfl_xor_sync(FULL, v, 8);
                v += __shfl_xor_sync(FULL, v, 16);
                return v;
            };
            ms0 = red8(ms0); ms1 = red8(ms1); ms2 = red8(ms2); ms3 = red8(ms3); md = red8(md);
            d1x = red8(d1x); d1y = red8(d1y); d1z = red8(d1z);
            d2x = red8(d2x); d2y = red8(d2y); d2z = red8(d2z);
            if (g8e == 0) {
                sM[wid][a][4 * k4] = ms0; sM[wid][a][4 * k4 + 1] = ms1;
                sM[wid][a][4 * k4 + 2] = ms2; sM[wid][a][4 * k4 + 3] = ms3;
                sM[wid][a][kCm + k4] = md;
                sD1[wid][a][0][k4] = d1x; sD1[wid][a][1][k4] = d1y; sD1[wid][a][2][k4] = d1z;
                sD2[wid][a][0][k4] = d2x; sD2[wid][a][1][k4] = d2y; sD2[wid][a][2][k4] = d2z;
                const float rx = __ldg(b.dVr + ((size_t)ia * 3 + 0) * 4 + k4);
                const float ry = __ldg(b.dVr + ((size_t)ia * 3 + 1) * 4 + k4);
                const float rz = __ldg(b.dVr + ((size_t)ia * 3 + 2) * 4 + k4);
                sM[wid][a][kCm + 4 + k4]  = rx * d1x + ry * d1y + rz * d1z;
                sM[wid][a][kCm + 8 + k4]  = rx * d2x + ry * d2y + rz * d2z;
                sM[wid][a][kCm + 12 + k4] = d1x * d1x + d1y * d1y + d1z * d1z;
                sM[wid][a][kCm + 16 + k4] = d2x * d2x + d2y * d2y + d2z * d2z;
                sM[wid][a][kCm + 20 + k4] = d1x * d2x + d1y * d2y + d1z * d2z;
                sM[wid][a][40 + k4] = 0.0f; sM[wid][a][44 + k4] = 0.0f;
            }
        }
    }
    __syncwarp();

    // 2. Head 2 TC fwd + bwd: H=32 (2 k-steps!) + D2P (K2S k-steps) -> H2=32
    float d2[4][4], d2x[4][4];
    zero(d2); zero(d2x);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        uint32_t hh[4], hl[4];
        const uint32_t* hsrch = b.dHhh + ((size_t)tile * 2 + ks) * 128;
        const uint32_t* hsrcl = b.dHhl + ((size_t)tile * 2 + ks) * 128;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            hh[r] = hsrch[r * 32 + lane];
            if constexpr (PD >= 2) hl[r] = hsrcl[r * 32 + lane];
        }
        const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(d2[j], d2x[j], hh, hl, ldw<PD>(w2.W3T, pb + j * 32));
    }
#pragma unroll
    for (int ks = 0; ks < K2S; ++ks) {
        const int c0 = 16 * ks + 2 * t4;
        float m0[4] = {sM[wid][g8][c0], sM[wid][g8][c0 + 1], sM[wid][g8 + 8][c0], sM[wid][g8 + 8][c0 + 1]};
        float m1[4] = {sM[wid][g8][c0 + 8], sM[wid][g8][c0 + 9], sM[wid][g8 + 8][c0 + 8], sM[wid][g8 + 8][c0 + 9]};
        uint32_t mh[4], ml[4];
        frag<PD>(m0, m1, mh, ml);
        const size_t pb = (size_t)(2 + ks) * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(d2[j], d2x[j], mh, ml, ldw<PD>(w2.W3T, pb + j * 32));
    }
    fin(d2, d2x);

    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const float sc = w2.l1.scale;
    float e0 = 0.0f, e1 = 0.0f;
    float db2[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 8 * j + 2 * t4;
        const float a0 = __ldg(w2.alpha2 + zt * kH2 + c), a1 = __ldg(w2.alpha2 + zt * kH2 + c + 1);
        const float u0 = __ldg(w2.u2 + zt * kH2 + c), u1 = __ldg(w2.u2 + zt * kH2 + c + 1);
        float h0, h1, h2, h3, s0, s1, s2, s3;
        silu_fd(d2[j][0], h0, s0); silu_fd(d2[j][1], h1, s1);
        silu_fd(d2[j][2], h2, s2); silu_fd(d2[j][3], h3, s3);
        e0 += u0 * a0 * h0 + u1 * a1 * h1;
        e1 += u0 * a0 * h2 + u1 * a1 * h3;
        db2[j][0] = sc * u0 * a0 * s0; db2[j][1] = sc * u1 * a1 * s1;
        db2[j][2] = sc * u0 * a0 * s2; db2[j][3] = sc * u1 * a1 * s3;
    }
    e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
    e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
    if (t4 == 0) {
        if (ia0 >= 0) Eml[ia0] += sc * e0;
        if (ia1 >= 0) Eml[ia1] += sc * e1;
    }

    uint32_t bh[2][4], bl[2][4];
    frag<PD>(db2[0], db2[1], bh[0], bl[0]);
    frag<PD>(db2[2], db2[3], bh[1], bl[1]);
    // Write dHb (4 tiles for H=32)
    {
        float hb[4][4], hbx[4][4];
        zero(hb); zero(hbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = (size_t)ks * W3_NT * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], bh[ks], bl[ks], ldw<PD>(w2.W3, pb + j * 32));
        }
        fin(hb, hbx);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float* dst = b.dHb + ((size_t)tile * 4 + j) * 128;
            dst[0 * 32 + lane] = hb[j][0]; dst[1 * 32 + lane] = hb[j][1];
            dst[2 * 32 + lane] = hb[j][2]; dst[3 * 32 + lane] = hb[j][3];
        }
    }
    // Compute mb (2*K2S tiles) into sM[wid]
    for (int jb = 0; jb < 2 * K2S; jb += 4) {
        float mb[4][4], mbx[4][4];
        zero(mb); zero(mbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = ((size_t)ks * W3_NT + 4 + jb) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (jb + j < 2 * K2S) mma_w<PD>(mb[j], mbx[j], bh[ks], bl[ks], ldw<PD>(w2.W3, pb + j * 32));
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

    // 3. Write FP16 dRecvB + FP32 dVrb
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

// ========================================================================= Kernel 3: Compact L1 dense rev (C=16, K2=8, H=32) + L1 edge bwd
template <int L, int S, int NW, int PE, int PD, int ASM, int CV, int NB = 8>
__global__ void __launch_bounds__(NW * 32) kt_b2v16_k3(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v w2,
    const int* __restrict__ row1, const float4* __restrict__ vec4_1, TcB2vBufs b,
    float* __restrict__ g, float* __restrict__ F) {
    using Sh = TcShape16<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr int PWH = Sh::PER_WARP_H;
    constexpr int SSTR = b2v_send_stride<CV>();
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
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);

    // Load saved swizzled G from global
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

    float F0 = 1.0f, F1a = 0.0f, F1 = 1.0f, F1b = 0.0f;
    if (w.softnorm) {
        F0 = __shfl_sync(FULL, b.dF0[((size_t)tile * 4 + 0) * 32 + lane], g8 * 4);
        F1 = __shfl_sync(FULL, b.dF0[((size_t)tile * 4 + 1) * 32 + lane], g8 * 4);
        const float u0 = (1.0f / F0) - 1.0f, u1 = (1.0f / F1) - 1.0f;
        F1a = -0.5f * F0 * F0 * F0 * (1.0f + u0) / (w.sigma0 * w.sigma0);
        F1b = -0.5f * F1 * F1 * F1 * (1.0f + u1) / (w.sigma0 * w.sigma0);
    }

    // 1. hb = dHb + xmb @ Wx + scale*u1 -> db = hb * dSilud -> xnb = db @ W1T
    float xmb0[4] = {0, 0, 0, 0}, xmb1[4] = {0, 0, 0, 0};
    if (ia0 >= 0) {
        const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia0 * kCm + 2 * t4));
        const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia0 * kCm + 8 + 2 * t4));
        xmb0[0] = a0.x; xmb0[1] = a0.y; xmb1[0] = a1.x; xmb1[1] = a1.y;
    }
    if (ia1 >= 0) {
        const float2 a0 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia1 * kCm + 2 * t4));
        const float2 a1 = __ldg(reinterpret_cast<const float2*>(b.dXmb + (size_t)ia1 * kCm + 8 + 2 * t4));
        xmb0[2] = a0.x; xmb0[3] = a0.y; xmb1[2] = a1.x; xmb1[3] = a1.y;
    }
    uint32_t xbh[4], xbl[4];
    frag<PD>(xmb0, xmb1, xbh, xbl);

    float xnb[DT][4], xnbx[DT][4];
    zero(xnb); zero(xnbx);
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
        float hbg[2][4], hbgx[2][4];
        zero(hbg); zero(hbgx);
        const size_t pbx = (size_t)(2 * hb) * 32 + lane;
        mma_w<PD>(hbg[0], hbgx[0], xbh, xbl, ldw<PD>(w2.Wx, pbx));
        mma_w<PD>(hbg[1], hbgx[1], xbh, xbl, ldw<PD>(w2.Wx, pbx + 32));
        fin(hbg, hbgx);
        float db[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 16 * hb + 8 * j + 2 * t4;
            const float u0 = w.scale * __ldg(w.u1 + zt * kH16 + c), u1 = w.scale * __ldg(w.u1 + zt * kH16 + c + 1);
            const float* hsrc = b.dHb + ((size_t)tile * 4 + 2 * hb + j) * 128;
            const float* ssrc = b.dSilud + ((size_t)tile * 4 + 2 * hb + j) * 128;
            db[j][0] = (hsrc[0 * 32 + lane] + hbg[j][0] + u0) * ssrc[0 * 32 + lane];
            db[j][1] = (hsrc[1 * 32 + lane] + hbg[j][1] + u1) * ssrc[1 * 32 + lane];
            db[j][2] = (hsrc[2 * 32 + lane] + hbg[j][2] + u0) * ssrc[2 * 32 + lane];
            db[j][3] = (hsrc[3 * 32 + lane] + hbg[j][3] + u1) * ssrc[3 * 32 + lane];
        }
        uint32_t dh[4], dl[4];
        frag<PD>(db[0], db[1], dh, dl);
        const size_t pb = (size_t)hb * DT * 32 + lane;
#pragma unroll
        for (int j = 0; j < DT; ++j) mma_w<PD>(xnb[j], xnbx[j], dh, dl, ldw<PD>(w.W1T, pb + j * 32));
    }
    fin(xnb, xnbx);

    // 2. Softnorm fb (incl. vs*vsb + vr*vrb) + save xnb to st.b
    float fb0 = 0.0f, fb1 = 0.0f;
    float* sXb = reinterpret_cast<float*>(st.b);
#pragma unroll
    for (int j = 0; j < DT; ++j) {
        const int c = 8 * j + 2 * t4;
        const float i0 = __ldg(w.istd + c), i1 = __ldg(w.istd + c + 1);
        const float* fsrc = b.dFeat + ((size_t)tile * DT + j) * 128;
        const float f0 = fsrc[0 * 32 + lane], f1 = fsrc[1 * 32 + lane];
        const float f2 = fsrc[2 * 32 + lane], f3 = fsrc[3 * 32 + lane];
        const float xb0 = xnb[j][0] * i0, xb1 = xnb[j][1] * i1;
        const float xb2 = xnb[j][2] * i0, xb3 = xnb[j][3] * i1;
        if (j < CT) {
            fb0 += xb0 * f0 + xb1 * f1;
            fb1 += xb2 * f2 + xb3 * f3;
        } else {
            fb0 += 2.0f * F0 * (xb0 * f0 + xb1 * f1);
            fb1 += 2.0f * F1 * (xb2 * f2 + xb3 * f3);
        }
        float* slot = sXb + j * 128;
        slot[0 * 32 + lane] = xb0; slot[1 * 32 + lane] = xb1;
        slot[2 * 32 + lane] = xb2; slot[3 * 32 + lane] = xb3;
    }
    if (w.softnorm) {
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
    const float DA = (float)(NLM * kC16);
    const float qa = w.softnorm ? 2.0f * F1a * fb0 / DA : 0.0f;
    const float qbb = w.softnorm ? 2.0f * F1b * fb1 / DA : 0.0f;

    // 3. L1 reverse: Ab -> Gb = Ab @ C1T -> overwrite sGh/sGl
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

#pragma unroll
    for (int lm = 0; lm < NLM; ++lm) {
        const int l = l_of<float>(lm);
        float A[CT][4], Ab[CT][4];
        load_A(lm, A);
        if (l == 0) {
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                const float* slot = sXb + j * 128;
                Ab[j][0] = F0 * slot[0 * 32 + lane] + qa * A[j][0];
                Ab[j][1] = F0 * slot[1 * 32 + lane] + qa * A[j][1];
                Ab[j][2] = F1 * slot[2 * 32 + lane] + qbb * A[j][2];
                Ab[j][3] = F1 * slot[3 * 32 + lane] + qbb * A[j][3];
            }
        } else {
            float P[2][4];
            load_PQ(l, A, P);
            const float* slot = sXb + (CT + (l - 1)) * 128;
            const float d0 = F0 * F0 * slot[0 * 32 + lane], d1 = F0 * F0 * slot[1 * 32 + lane];
            const float d2 = F1 * F1 * slot[2 * 32 + lane], d3 = F1 * F1 * slot[3 * 32 + lane];
            float p0[4] = {d0 * P[1][0], d1 * P[1][1], d2 * P[1][2], d3 * P[1][3]};
            float p1[4] = {d0 * P[0][0], d1 * P[0][1], d2 * P[0][2], d3 * P[0][3]};
            float abx[CT][4];
            zero(Ab); zero(abx);
            uint32_t ph[4], pl[4];
            frag<PD>(p0, p1, ph, pl);
#pragma unroll
            for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], ph, pl, ldw<PD>(w.Wp[l], j * 32 + lane));
            if (l == 1) {
                const int m = lm - 1;
                float vb0[4] = {0, 0, 0, 0}, vb1[4] = {0, 0, 0, 0};
                if constexpr (CV == 8) {
                    if (ia0 >= 0) {
                        const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                        const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 8 + 2 * t4));
                        vb0[0] = F0 * vsb0.x; vb0[1] = F0 * vsb0.y; vb1[0] = F0 * vrb0.x; vb1[1] = F0 * vrb0.y;
                    }
                    if (ia1 >= 0) {
                        const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                        const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 8 + 2 * t4));
                        vb0[2] = F1 * vsb1.x; vb0[3] = F1 * vsb1.y; vb1[2] = F1 * vrb1.x; vb1[3] = F1 * vrb1.y;
                    }
                } else {
                    if (t4 < 2) {
                        if (ia0 >= 0) {
                            const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia0 * 3 + m) * 4 + 2 * t4));
                            vb0[0] = F0 * vsb0.x; vb0[1] = F0 * vsb0.y;
                        }
                        if (ia1 >= 0) {
                            const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dVsb + ((size_t)ia1 * 3 + m) * 4 + 2 * t4));
                            vb0[2] = F1 * vsb1.x; vb0[3] = F1 * vsb1.y;
                        }
                    } else {
                        if (ia0 >= 0) {
                            const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 4 + 2 * (t4 - 2)));
                            vb0[0] = F0 * vrb0.x; vb0[1] = F0 * vrb0.y;
                        }
                        if (ia1 >= 0) {
                            const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 4 + 2 * (t4 - 2)));
                            vb0[2] = F1 * vrb1.x; vb0[3] = F1 * vrb1.y;
                        }
                    }
                }
                uint32_t vh[4], vl[4];
                frag<PD>(vb0, vb1, vh, vl);
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], vh, vl, ldw<PD>(w2.Wv, j * 32 + lane));
            }
            fin(Ab, abx);
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                Ab[j][0] += qa * A[j][0]; Ab[j][1] += qa * A[j][1];
                Ab[j][2] += qbb * A[j][2]; Ab[j][3] += qbb * A[j][3];
            }
        }
        float Gb[NTS][4], Gbx[NTS][4];
        zero(Gb); zero(Gbx);
        uint32_t ah[4], al[4];
        frag<PD>(Ab[0], Ab[1], ah, al);
        const size_t pb = (size_t)zt * NTS * 32 + lane;
#pragma unroll
        for (int j = 0; j < NTS; ++j) mma_w<PD>(Gb[j], Gbx[j], ah, al, ldw<PD>(w.C1T[l], pb + j * 32));
        fin(Gb, Gbx);
#pragma unroll
        for (int j = 0; j < NTS; ++j) {
            const int sn = 8 * j + 2 * t4;
            uint32_t h, l_;
            split<PD>(Gb[j][0], Gb[j][1], h, l_);
            *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8, sn)) = h;
            if constexpr (PD >= 2) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8, sn)) = l_;
            split<PD>(Gb[j][2], Gb[j][3], h, l_);
            *reinterpret_cast<uint32_t*>(sGh + Sh::gofs(lm, g8 + 8, sn)) = h;
            if constexpr (PD >= 2) *reinterpret_cast<uint32_t*>(sGl + Sh::gofs(lm, g8 + 8, sn)) = l_;
        }
    }
    __syncwarp();

    // 4. Pure L1 edge backward (row1/vec4_1 with rc = rc1)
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
            r.j = (int)(meta >> 3);
        }
    };

    int ca, cc, ce;
    first(ca, cc, ce);
    EIn cur;
    load(ca, cc, ce, cur);
    for (int a = 0; a < 16; ++a) {
        const int ia = ta[a];
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        while (ca == a) {
            int na = ca, nc = cc + 32, nce = ce;
            seek(na, nc, nce);
            EIn nxt;
            load(na, nc, nce, nxt);
            const int m = min(32, ce - cc);
            float r = 1.0f, ir = 1.0f, phi[NB], dphi[NB];
            float Y[NLM], gxY[NLM], gyY[NLM], gzY[NLM];
            if (lane < m) {
                r = sqrtf(cur.x * cur.x + cur.y * cur.y + cur.z * cur.z);
                ir = 1.0f / r;
                radial_tc<NB>(r, irc, w.warp, phi, dphi);
                sh_val_grad<L>(cur.x * ir, cur.y * ir, cur.z * ir, ir, Y, gxY, gyY, gzY);
            }
            st.zero_b(lane);
            if (lane < m) {
                const int s0 = cur.s * NB;
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    uint16_t hh, hl;
                    split1<PE>(phi[n], hh, hl);
                    st.b[Sh::tofs(lane, s0 + n)] = hh;
                    if constexpr (PE >= 2) st.bl[Sh::tofs(lane, s0 + n)] = hl;
                }
            }
            __syncwarp();
            float c0[2][4], c0x[2][4];
            auto load_g = [&](int lm, uint32_t (&gh)[4], uint32_t (&gl)[4]) {
                const int gr = r8 + 8 * (mat & 1), gc = 8 * (mat >> 1);
                if (gr < NLM) {
                    uint32_t t[4];
                    ldsm4(t, sGh + Sh::gofs(gr, a, lm + gc));
                    gh[0] = t[0]; gh[1] = t[1]; gh[2] = t[2]; gh[3] = t[3];
                }
            };
            (void)load_g;
            // Compute per-edge dot products via scalar reads from sGh/sGl (NLM=9, NB<=8 -> super fast, zero bank conflicts!)
            if (lane < m) {
                const int s0 = cur.s * NB;
                float egx = 0.0f, egy = 0.0f, egz = 0.0f;
                const float ux = cur.x * ir, uy = cur.y * ir, uz = cur.z * ir;
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) {
                    float d_r = 0.0f, d_y = 0.0f;
#pragma unroll
                    for (int n = 0; n < NB; ++n) {
                        const int sn = s0 + n;
                        float gb = __half2float(sGh[Sh::gofs(lm, a, sn)]);
                        if constexpr (PD >= 2) gb += __half2float(sGl[Sh::gofs(lm, a, sn)]);
                        d_r += gb * dphi[n];
                        d_y += gb * phi[n];
                    }
                    const float drY = d_r * Y[lm];
                    egx += drY * ux + d_y * gxY[lm];
                    egy += drY * uy + d_y * gyY[lm];
                    egz += drY * uz + d_y * gzY[lm];
                }
                if constexpr (ASM) {
                    fx += egx; fy += egy; fz += egz;
                    atomicAdd(&F[3 * cur.j + 0], -egx);
                    atomicAdd(&F[3 * cur.j + 1], -egy);
                    atomicAdd(&F[3 * cur.j + 2], -egz);
                } else {
                    const int e = cc + lane;
                    g[3 * e + 0] = egx; g[3 * e + 1] = egy; g[3 * e + 2] = egz;
                }
            }
            ca = na; cc = nc; ce = nce; cur = nxt;
        }
        if constexpr (ASM) {
            fx += __shfl_xor_sync(FULL, fx, 1); fx += __shfl_xor_sync(FULL, fx, 2);
            fx += __shfl_xor_sync(FULL, fx, 4); fx += __shfl_xor_sync(FULL, fx, 8); fx += __shfl_xor_sync(FULL, fx, 16);
            fy += __shfl_xor_sync(FULL, fy, 1); fy += __shfl_xor_sync(FULL, fy, 2);
            fy += __shfl_xor_sync(FULL, fy, 4); fy += __shfl_xor_sync(FULL, fy, 8); fy += __shfl_xor_sync(FULL, fy, 16);
            fz += __shfl_xor_sync(FULL, fz, 1); fz += __shfl_xor_sync(FULL, fz, 2);
            fz += __shfl_xor_sync(FULL, fz, 4); fz += __shfl_xor_sync(FULL, fz, 8); fz += __shfl_xor_sync(FULL, fz, 16);
            if (lane == 0 && ia >= 0) {
                atomicAdd(&F[3 * ia + 0], fx);
                atomicAdd(&F[3 * ia + 1], fy);
                atomicAdd(&F[3 * ia + 2], fz);
            }
        }
    }
}

}  // namespace tc
}  // namespace loupt
