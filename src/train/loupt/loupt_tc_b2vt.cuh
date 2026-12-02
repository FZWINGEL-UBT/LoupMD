#pragma once
// Loup-T: fused 3-kernel All-Tensor-Core two-layer pass for B2-VT (Tensor-Core Vector-Jacobian 2-Hop).
// Fixed L1 shapes: C=32, K2=16, K3=0, H=64, H2=32, NB in {4, 8}, L in {1, 2}, S in {1..4}.
// Layer 2 shapes: Cs=Cv in {4, 8}, NB2 in {2, 4}; supports Dual-Cutoff (w2.l1.rc = rc1 <= w2.rc2 = rc).
//
// Three kernels per force pass (ZERO k2b kernel, ZERO dMvt global buffer!):
//   kt_b2vt_k1: L1 edges (r < rc1) -> G (saved swizzled) + L1 dense fwd -> E1, dSilud, dHhh/dHhl, dSend[M2], dVr
//   kt_b2vt_k2: ALL-TC Layer 2:
//               Pass 1: 32-edge TC MMA M_a[B2,M2] = B_e^T @ M_j -> in-smem O(3) decomp + Wv1/Wvc/Wvq + 5 invs
//               Head 2: 16-atom TC MMA W3T -> SiLU -> E2, Z2b -> W3 -> dHb, mb
//               Pass 2: in-smem inv_bwd (dVrb) + Wv1/Wvc/Wvq_bwd + decomp_bwd -> sdM[B2,M2] in smem
//                       -> 32-edge TC MMA dm_e = B_e @ sdM, S_e = M_j @ sdM^T -> F2 + atomicAdd(dMb[j], dm_e)
//   kt_b2vt_k3: Hb += xmb Wx + L1 dense rev (incl. vsb Wvs + vrb Wvr into Ahb[1]) -> dG + L1 edges bwd (r < rc1)

#include "loupt_tc_b2s.cuh"

namespace loupt {
namespace tc {

struct TcW2vt {
    TcW l1;               // l1.rc = rc1 (Layer 1 cutoff)
    float rc2;            // Layer 2 cutoff (rc >= rc1)
    const void* WxT;      // [64][8]  (1 n-tile of 8 cols: covers CV=4 padded or CV=8 exact)
    const void* Wx;       // [16][64] (padded to 16 rows for m16n8k16)
    const void* WvT;      // [32][2*CV] = [Wvs^T | Wvr^T]
    const void* Wv;       // [16][32]   = [Wvs; Wvr] (padded to 16 rows when CV=4)
    const void* Wv1T;     // [NS][2*CV]
    const void* Wv1;      // [16][NS]   (padded to 16 rows when CV=4)
    const void* WvcT;     // [max(16,NC)][2*CV]
    const void* Wvc;      // [16][NC]
    const void* WvqT;     // [max(16,NC)][2*CV]
    const void* Wvq;      // [16][NC]
    const void* W3T;      // [64 + D2P][32]
    const void* W3;       // [32][64 + D2P]
    const float* bx;      // [S * CV]
    const float* alpha2;  // [S * 32]
    const float* u2;      // [S * 32]
};

struct TcB2vtBufs {
    __half* dGh;     // [ntile * G_H]
    __half* dGl;     // [ntile * G_H]
    float* dFeat;    // [ntile * DT * 4 * 32]
    float* dF0;      // [ntile * 4 * 32]
    float* dSilud;   // [ntile * 8 * 4 * 32]
    uint32_t* dHhh;  // [ntile * 4 * 4 * 32]
    uint32_t* dHhl;  // [ntile * 4 * 4 * 32]
    float* dHb;      // [ntile * 8 * 4 * 32]
    float* dSend;    // [N * 4 * CV]: [0..CV-1] xm, [CV + m*CV + k] vs[m][k]
    float* dMb;      // [N * 4 * CV]: written zero-atomic by k2b, read by k3
    __half* dMvt;    // [N * 4 * NB2 * 4 * CV]: FP16 written by k2, read coalesced by k2b
    float* dVr;      // [N * 3 * CV]
    float* dVrb;     // [N * 3 * CV]
};

// ========================================================================= Kernel 1: L1 forward (r < rc1) + dSend[4*CV] + dVr
template <int L, int S, int NW, int PE, int PD, int CV, int NB = 8>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2vt_k1(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2vt w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, float* __restrict__ Eml, TcB2vtBufs b) {
    using Sh = TcShape<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, DK = DT / 2, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS;
    constexpr int M2 = 4 * CV;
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
    const float irc = 1.0f / w.rc;
    const float rc1_sq = w.rc * w.rc;
    auto load = [&](int ca, int cc, int ce, EIn& r) {
        r.x = 1.0f; r.y = 0.0f; r.z = 0.0f; r.s = -1; r.j = 0;
        if (ca < 16 && lane < ce - cc) {
            const float4 v = __ldg(vec4 + cc + lane);
            const unsigned meta = __float_as_uint(v.w);
            r.x = v.x; r.y = v.y; r.z = v.z;
            r.s = (v.x * v.x + v.y * v.y + v.z * v.z < rc1_sq) ? (int)(meta & 7u) : -1;
        }
    };

    // 1. L1 edges -> G (skips r >= rc1 automatically via r.s == -1)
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

    // 2. Dense forward + vs/vr projection from l=1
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
                    float V[NVT][4], Vx[NVT][4];
                    zero(V); zero(Vx);
#pragma unroll
                    for (int ks = 0; ks < kC / 16; ++ks) {
                        uint32_t ah[4], al[4];
                        frag<PD>(A[2 * ks], A[2 * ks + 1], ah, al);
                        const size_t pb = (size_t)ks * NVT * 32 + lane;
#pragma unroll
                        for (int j = 0; j < NVT; ++j) mma_w<PD>(V[j], Vx[j], ah, al, ldw<PD>(w2.WvT, pb + j * 32));
                    }
                    fin(V, Vx);
#pragma unroll
                    for (int j = 0; j < NVT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) sVraw[((m * NVT + j) * 4 + e) * 32 + lane] = V[j][e];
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
        // Store softnormed vs into dSend[ia, CV + m*CV + k] and vr into dVr[ia, m*CV + k]
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            float vr_t[NVT][4];
#pragma unroll
            for (int j = 0; j < NVT; ++j) {
                vr_t[j][0] = sVraw[((m * NVT + j) * 4 + 0) * 32 + lane] * F0;
                vr_t[j][1] = sVraw[((m * NVT + j) * 4 + 1) * 32 + lane] * F0;
                vr_t[j][2] = sVraw[((m * NVT + j) * 4 + 2) * 32 + lane] * F1;
                vr_t[j][3] = sVraw[((m * NVT + j) * 4 + 3) * 32 + lane] * F1;
            }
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
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) frag<PD>(feat[2 * ks], feat[2 * ks + 1], xnh[ks], xnl[ks]);
    }

    // 3. MLP1 forward -> E1, dSilud, dHhh/dHhl, and xm[CV] into dSend[ia, 0..CV-1]
    {
        const float* alp = w.alpha + zt * kH;
        const float* uu = w.u + zt * kH;
        float* sd = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
        uint32_t* hhDst = b.dHhh + (size_t)tile * 4 * 4 * 32 + lane;
        uint32_t* hlDst = b.dHhl + (size_t)tile * 4 * 4 * 32 + lane;
        float e0 = 0.0f, e1 = 0.0f;
        float xm[1][4], xmx[1][4];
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
                const size_t pbx = (size_t)ks_x * 32 + lane;  // 1 n-tile of 8 cols
                mma_w<PD>(xm[0], xmx[0], hh, hl, ldw<PD>(w2.WxT, pbx));
            }
        }
        e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
        e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
        if (t4 == 0) {
            if (ia0 >= 0) Eml[ia0] = w.scale * e0;
            if (ia1 >= 0) Eml[ia1] = w.scale * e1;
        }
        fin(xm, xmx);
        const float* bx = w2.bx + zt * CV;
        const int c = 2 * t4;
        if (c < CV) {
            const float b0 = __ldg(bx + c), b1 = __ldg(bx + c + 1);
            if (ia0 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia0 * M2 + c) = make_float2(xm[0][0] + b0, xm[0][1] + b1);
            if (ia1 >= 0) *reinterpret_cast<float2*>(b.dSend + (size_t)ia1 * M2 + c) = make_float2(xm[0][2] + b0, xm[0][3] + b1);
        }
    }
}

// ========================================================================= Kernel 2 v3: ALL-TC Pass 1 + TC Wv{1,c,q} + Head 2 + TC Wv_bwd -> FP16 dMvt
template <int CV, int NB2>
struct B2vtK2Smem {
    static constexpr int B2 = 4 * NB2;
    static constexpr int M2 = 4 * CV;
    static constexpr int NS = 2 * NB2 * CV;
    static constexpr int NC = NB2 * CV;
    static constexpr int D2F = NS + 5 * CV;
    static constexpr int D2P = (D2F + 15) / 16 * 16;
    static constexpr int BSTR = 24;
    static constexpr int MSTR = M2 + 8;

    float sM[16][D2P];
    float sPQ[16][11 * 2 * CV];
    float sV1[3][16][NS];
    float sVc[3][16][NC];
    float sVq[5][16][NC];
    union {
        struct {
            __half sBh[32][BSTR];
            __half sBl[32][BSTR];
            __half sMh[32][MSTR];
            __half sMl[32][MSTR];
        } mma;
        struct {
            float sMa[16][M2];
        } dec;
    } u;
};

template <int CV, int NB2, int NW2>
__host__ __device__ constexpr size_t b2vt_k2_smem() {
    return (size_t)NW2 * sizeof(B2vtK2Smem<CV, NB2>);
}

template <int PE, int PD, int CV, int NB2, int NW2>
__global__ void __launch_bounds__(NW2 * 32) kt_b2vt_k2(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2vt w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, const float* __restrict__ sw,
    float* __restrict__ Eml, TcB2vtBufs b) {
    using Sm = B2vtK2Smem<CV, NB2>;
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int B2 = Sm::B2, M2 = Sm::M2, NS = Sm::NS, NC = Sm::NC, D2F = Sm::D2F, D2P = Sm::D2P;
    constexpr int NM = M2 / 8;        // 2 (CV=4) or 4 (CV=8)
    constexpr int K2S = D2P / 16;     // 4 (4,4), 3 (4,2), 7 (8,4)
    constexpr int W3T_N = 4 + K2S;    // 8, 7, 11
    constexpr int W3_NT = W3T_N * 2;
    constexpr float IS2 = 0.7071067811865475244f;
    constexpr float IS6 = 0.40824829046386301637f;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int tile = blockIdx.x * NW2 + wid;
    if (tile >= ntile) return;

    Sm& sm = reinterpret_cast<Sm*>(smem_raw)[wid];
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);
    const float irc2 = 1.0f / w2.rc2, warp = w2.l1.warp;

    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        myi = ta[lane];
        if (myi >= 0) { my0 = __ldg(row + myi); my1 = __ldg(row + myi + 1); }
    }

    // Helper: compute radial phi[0..NB2-1] + dphi[0..NB2-1]
    auto rad2 = [&](float r, float (&phi)[NB2], float (&dphi)[NB2]) {
        float t = fminf(fmaxf(r * irc2, 0.0f), 1.0f);
        const float t2 = t * t, t4_ = t2 * t2, t5 = t4_ * t, t6 = t5 * t, t7 = t6 * t;
        const float env = (t < 1.0f) ? (1.0f - 21.0f * t5 + 35.0f * t6 - 15.0f * t7) : 0.0f;
        const float denv = (t < 1.0f) ? (-105.0f * t4_ + 210.0f * t5 - 105.0f * t6) : 0.0f;
        const float den = 1.0f + warp * t;
        const float iden = 1.0f / den;
        const float w_ = (1.0f + warp) * t * iden;
        const float dw = (1.0f + warp) * iden * iden;
        const float x = 2.0f * w_ - 1.0f, dx = 2.0f * dw;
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

    // ======================================================== PASS 1: TC gather M_a + decomp + Wv{1,c,q} + 5 invs
    for (int a = 0; a < 16; ++a) {
        const int ia = __shfl_sync(FULL, myi, a);
        const int e0 = __shfl_sync(FULL, my0, a), e1 = __shfl_sync(FULL, my1, a);
        float M[NM][4], Mx[NM][4];
        zero(M); zero(Mx);
        if (ia >= 0) {
            for (int c = e0; c < e1; c += 32) {
                const int ne = min(32, e1 - c);
                // Stage 32 edges into sBh/sBl and sMh/sMl
                float be[16];
#pragma unroll
                for (int p = 0; p < 16; ++p) be[p] = 0.0f;
                int j_snd = -1;
                if (lane < ne) {
                    const float4 v = __ldg(vec4 + c + lane);
                    const unsigned meta = __float_as_uint(v.w);
                    j_snd = (int)(meta >> 3);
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
        // Write M_a[16, M2] into sm.u.dec.sMa (union switch after __syncwarp)
#pragma unroll
        for (int j = 0; j < NM; ++j) {
            const int q = 8 * j + 2 * t4;
            sm.u.dec.sMa[g8][q] = M[j][0]; sm.u.dec.sMa[g8][q + 1] = M[j][1];
            sm.u.dec.sMa[g8 + 8][q] = M[j][2]; sm.u.dec.sMa[g8 + 8][q + 1] = M[j][3];
        }
        __syncwarp();
        // O(3) irrep decomposition -> sM[a][0..NS-1], sV1[0..2][a], sVc[0..2][a], sVq[0..4][a]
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

    // ======================================================== TC Wv1/Wvc/Wvq forward across all 16 atoms at once!
    {
        constexpr int NVT = (2 * CV) / 8;  // 1 (CV=4) or 2 (CV=8)
        constexpr int KS_S = NS / 16;      // 2 (4,4), 1 (4,2), 4 (8,4)
        constexpr int KS_C = (NC + 15) / 16;  // 1 (4,4 or 4,2), 2 (8,4)
        // V1[m] @ Wv1T -> sPQ[a][m*2*CV ..]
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
                sm.sPQ[g8][col] = pq[j][0]; sm.sPQ[g8][col + 1] = pq[j][1];
                sm.sPQ[g8 + 8][col] = pq[j][2]; sm.sPQ[g8 + 8][col + 1] = pq[j][3];
            }
        }
        // Vc[m] @ WvcT -> sPQ[a][(3+m)*2*CV ..]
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
                sm.sPQ[g8][col] = pq[j][0]; sm.sPQ[g8][col + 1] = pq[j][1];
                sm.sPQ[g8 + 8][col] = pq[j][2]; sm.sPQ[g8 + 8][col + 1] = pq[j][3];
            }
        }
        // Vq[m] @ WvqT -> sPQ[a][(6+m)*2*CV ..]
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
                sm.sPQ[g8][col] = pq[j][0]; sm.sPQ[g8][col + 1] = pq[j][1];
                sm.sPQ[g8 + 8][col] = pq[j][2]; sm.sPQ[g8 + 8][col + 1] = pq[j][3];
            }
        }
        __syncwarp();
        // 5 quadratic O(3) invariants for all 16 atoms -> sM[a][NS .. D2F-1]
        for (int o = lane; o < 16 * CV; o += 32) {
            const int a = o / CV, k = o % CV;
            const int ia = ta[a];
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f;
            for (int m = 0; m < 3; ++m) {
                const float rv = (ia >= 0) ? __ldg(b.dVr + ((size_t)ia * 3 + m) * CV + k) : 0.0f;
                const float p1 = sm.sPQ[a][m * 2 * CV + k], q1 = sm.sPQ[a][m * 2 * CV + CV + k];
                const float pc = sm.sPQ[a][(3 + m) * 2 * CV + k], qc = sm.sPQ[a][(3 + m) * 2 * CV + CV + k];
                f0 += p1 * q1; f1 += rv * p1; f2 += rv * q1; f3 += pc * qc;
            }
            for (int m = 0; m < 5; ++m) {
                const float pq = sm.sPQ[a][(6 + m) * 2 * CV + k], qq = sm.sPQ[a][(6 + m) * 2 * CV + CV + k];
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

    // ======================================================== HEAD 2: TC forward + backward (16 atoms)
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
        float m0[4] = {sm.sM[g8][c0], sm.sM[g8][c0 + 1], sm.sM[g8 + 8][c0], sm.sM[g8 + 8][c0 + 1]};
        float m1[4] = {sm.sM[g8][c0 + 8], sm.sM[g8][c0 + 9], sm.sM[g8 + 8][c0 + 8], sm.sM[g8 + 8][c0 + 9]};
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
    // mb = Z2b @ W3[:, 64..64+D2P-1] -> sm.sM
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
                sm.sM[g8][c] = mb[j][0]; sm.sM[g8][c + 1] = mb[j][1];
                sm.sM[g8 + 8][c] = mb[j][2]; sm.sM[g8 + 8][c + 1] = mb[j][3];
            }
    }
    __syncwarp();

    // ======================================================== PASS 2: inv_bwd + TC Wv_bwd + decomp_bwd -> FP16 dMvt
    // 2a. inv_bwd across all 16 atoms -> dVrb + overwrite sPQ with dPQ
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
            const float p1 = sm.sPQ[a][m * 2 * CV + k], q1 = sm.sPQ[a][m * 2 * CV + CV + k];
            const float pc = sm.sPQ[a][(3 + m) * 2 * CV + k], qc = sm.sPQ[a][(3 + m) * 2 * CV + CV + k];
            b.dVrb[((size_t)ia * 3 + m) * CV + k] = g1 * p1 + g2 * q1;
            sm.sPQ[a][m * 2 * CV + k] = g0 * q1 + g1 * rv;
            sm.sPQ[a][m * 2 * CV + CV + k] = g0 * p1 + g2 * rv;
            sm.sPQ[a][(3 + m) * 2 * CV + k] = g3 * qc;
            sm.sPQ[a][(3 + m) * 2 * CV + CV + k] = g3 * pc;
        }
        for (int m = 0; m < 5; ++m) {
            const float pq = sm.sPQ[a][(6 + m) * 2 * CV + k], qq = sm.sPQ[a][(6 + m) * 2 * CV + CV + k];
            sm.sPQ[a][(6 + m) * 2 * CV + k] = g4 * qq;
            sm.sPQ[a][(6 + m) * 2 * CV + CV + k] = g4 * pq;
        }
    }
    __syncwarp();
    // 2b. TC dV1 = dPQ1 @ Wv1, dVc = dPQc @ Wvc, dVq = dPQq @ Wvq across all 16 atoms at once!
    {
        constexpr int NT_S = NS / 8;  // 4 (4,4), 2 (4,2), 8 (8,4)
        constexpr int NT_C = NC / 8;  // 2 (4,4), 1 (4,2), 4 (8,4)
        auto load_dpq = [&](int slot, uint32_t (&ah)[4], uint32_t (&al)[4]) {
            const int base = slot * 2 * CV + 2 * t4;
            float p0[4] = {sm.sPQ[g8][base], sm.sPQ[g8][base + 1], sm.sPQ[g8 + 8][base], sm.sPQ[g8 + 8][base + 1]};
            float p1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (CV == 8) {
                p1[0] = sm.sPQ[g8][base + 8]; p1[1] = sm.sPQ[g8][base + 9];
                p1[2] = sm.sPQ[g8 + 8][base + 8]; p1[3] = sm.sPQ[g8 + 8][base + 9];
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
    // 2c. decomp_bwd -> write FP16 dMvt[ia, B2, M2] directly
    for (int a = 0; a < 16; ++a) {
        const int ia = __shfl_sync(FULL, myi, a);
        if (ia < 0) continue;
        __half* dst = b.dMvt + (size_t)ia * B2 * M2;
        for (int idx = lane; idx < NC; idx += 32) {
            const int n = idx / CV, k = idx % CV;
            dst[(4 * n + 0) * M2 + k] = __float2half_rn(sm.sM[a][idx]);
            dst[(4 * n + 1) * M2 + k] = __float2half_rn(sm.sV1[0][a][idx]);
            dst[(4 * n + 2) * M2 + k] = __float2half_rn(sm.sV1[1][a][idx]);
            dst[(4 * n + 3) * M2 + k] = __float2half_rn(sm.sV1[2][a][idx]);
            const int idx_s = NC + idx;
            dst[(4 * n + 0) * M2 + CV + 0 * CV + k] = __float2half_rn(sm.sV1[0][a][idx_s]);
            dst[(4 * n + 0) * M2 + CV + 1 * CV + k] = __float2half_rn(sm.sV1[1][a][idx_s]);
            dst[(4 * n + 0) * M2 + CV + 2 * CV + k] = __float2half_rn(sm.sV1[2][a][idx_s]);
            const float gtr = sm.sM[a][idx_s];
            const float cx = sm.sVc[0][a][idx], cy = sm.sVc[1][a][idx], cz = sm.sVc[2][a][idx];
            const float q0 = sm.sVq[0][a][idx] * IS2, q1 = sm.sVq[1][a][idx] * IS2, q2 = sm.sVq[2][a][idx] * IS2;
            const float q3 = sm.sVq[3][a][idx] * IS2, q4 = sm.sVq[4][a][idx] * IS6;
            dst[(4 * n + 1) * M2 + CV + 0 * CV + k] = __float2half_rn(gtr + q3 - q4);
            dst[(4 * n + 2) * M2 + CV + 1 * CV + k] = __float2half_rn(gtr - q3 - q4);
            dst[(4 * n + 3) * M2 + CV + 2 * CV + k] = __float2half_rn(gtr + 2.0f * q4);
            dst[(4 * n + 1) * M2 + CV + 1 * CV + k] = __float2half_rn(q0 + cz);
            dst[(4 * n + 2) * M2 + CV + 0 * CV + k] = __float2half_rn(q0 - cz);
            dst[(4 * n + 1) * M2 + CV + 2 * CV + k] = __float2half_rn(q1 - cy);
            dst[(4 * n + 3) * M2 + CV + 0 * CV + k] = __float2half_rn(q1 + cy);
            dst[(4 * n + 2) * M2 + CV + 2 * CV + k] = __float2half_rn(q2 + cx);
            dst[(4 * n + 3) * M2 + CV + 1 * CV + k] = __float2half_rn(q2 - cx);
        }
    }
}

// ========================================================================= Kernel 2b v2: ZERO-ATOMIC coalesced dMb gather + L2 forces
// M2 lanes per atom j (16 lanes for CV=4 -> 2 atoms/warp; 32 lanes for CV=8 -> 1 atom/warp).
// Each lane owns 1 column q of m_j, dM_j, dM_i, and dm_j -> 100% coalesced 64B/128B reads, ZERO atomics!
template <int CV, int NB2, int ASM = 1>
__global__ void __launch_bounds__(128) kt_b2vt_k2b(
    int N, TcW2vt w2, const int* __restrict__ row, const float4* __restrict__ vec4,
    float* __restrict__ g, float* __restrict__ F, TcB2vtBufs b) {
    constexpr int B2 = 4 * NB2, M2 = 4 * CV;
    constexpr unsigned FULL = 0xffffffffu;
    const int tid = blockIdx.x * 128 + threadIdx.x;
    const int j = tid / M2;
    const int q = tid & (M2 - 1);
    if (j >= N) return;

    const float irc2 = 1.0f / w2.rc2, warp = w2.l1.warp;
    const float mj = __ldg(b.dSend + (size_t)j * M2 + q);
    float dMj[B2];
    const __half* dMj_ptr = b.dMvt + (size_t)j * B2 * M2 + q;
#pragma unroll
    for (int p = 0; p < B2; ++p) dMj[p] = __half2float(__ldg(dMj_ptr + p * M2));

    float dm_acc = 0.0f, fx_acc = 0.0f, fy_acc = 0.0f, fz_acc = 0.0f;
    const int e0 = __ldg(row + j), e1 = __ldg(row + j + 1);
    for (int e = e0; e < e1; ++e) {
        const float4 v = __ldg(vec4 + e);
        const int i = (int)(__float_as_uint(v.w) >> 3);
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
        const float mi = __ldg(b.dSend + (size_t)i * M2 + q);
        const __half* dMi_ptr = b.dMvt + (size_t)i * B2 * M2 + q;
        float s_rad = 0.0f, gux = 0.0f, guy = 0.0f, guz = 0.0f;
#pragma unroll
        for (int n = 0; n < NB2; ++n) {
            const float c0 = __half2float(__ldg(dMi_ptr + (4 * n + 0) * M2));
            const float c1 = __half2float(__ldg(dMi_ptr + (4 * n + 1) * M2));
            const float c2 = __half2float(__ldg(dMi_ptr + (4 * n + 2) * M2));
            const float c3 = __half2float(__ldg(dMi_ptr + (4 * n + 3) * M2));
            const float ph = phi[n], dph = dphi[n];
            // Reverse edge (i -> j) has u_rev = -u
            dm_acc += ph * (c0 - c1 * ux - c2 * uy - c3 * uz);
            if constexpr (ASM == 0) {
                const float s0 = dMj[4 * n + 0] * mi;
                const float sv0 = dMj[4 * n + 1] * mi, sv1 = dMj[4 * n + 2] * mi, sv2 = dMj[4 * n + 3] * mi;
                s_rad += dph * (s0 + sv0 * ux + sv1 * uy + sv2 * uz);
                gux += ph * sv0; guy += ph * sv1; guz += ph * sv2;
            } else {
                // Combine outgoing (j->i) minus incoming (i->j) directly!
                const float s0_sum = dMj[4 * n + 0] * mi + c0 * mj;
                const float dv0 = dMj[4 * n + 1] * mi - c1 * mj;
                const float dv1 = dMj[4 * n + 2] * mi - c2 * mj;
                const float dv2 = dMj[4 * n + 3] * mi - c3 * mj;
                s_rad += dph * (s0_sum + dv0 * ux + dv1 * uy + dv2 * uz);
                gux += ph * dv0; guy += ph * dv1; guz += ph * dv2;
            }
        }
        if constexpr (ASM == 0) {
            if constexpr (M2 == 32) {
                s_rad += __shfl_xor_sync(FULL, s_rad, 16); gux += __shfl_xor_sync(FULL, gux, 16);
                guy += __shfl_xor_sync(FULL, guy, 16); guz += __shfl_xor_sync(FULL, guz, 16);
            }
            s_rad += __shfl_xor_sync(FULL, s_rad, 8); s_rad += __shfl_xor_sync(FULL, s_rad, 4);
            s_rad += __shfl_xor_sync(FULL, s_rad, 2); s_rad += __shfl_xor_sync(FULL, s_rad, 1);
            gux += __shfl_xor_sync(FULL, gux, 8); gux += __shfl_xor_sync(FULL, gux, 4);
            gux += __shfl_xor_sync(FULL, gux, 2); gux += __shfl_xor_sync(FULL, gux, 1);
            guy += __shfl_xor_sync(FULL, guy, 8); guy += __shfl_xor_sync(FULL, guy, 4);
            guy += __shfl_xor_sync(FULL, guy, 2); guy += __shfl_xor_sync(FULL, guy, 1);
            guz += __shfl_xor_sync(FULL, guz, 8); guz += __shfl_xor_sync(FULL, guz, 4);
            guz += __shfl_xor_sync(FULL, guz, 2); guz += __shfl_xor_sync(FULL, guz, 1);
            if (q == 0) {
                const float gu_u = gux * ux + guy * uy + guz * uz;
                g[3 * e + 0] += s_rad * ux + ir * (gux - gu_u * ux);
                g[3 * e + 1] += s_rad * uy + ir * (guy - gu_u * uy);
                g[3 * e + 2] += s_rad * uz + ir * (guz - gu_u * uz);
            }
        } else {
            const float gu_u = gux * ux + guy * uy + guz * uz;
            fx_acc -= s_rad * ux + ir * (gux - gu_u * ux);
            fy_acc -= s_rad * uy + ir * (guy - gu_u * uy);
            fz_acc -= s_rad * uz + ir * (guz - gu_u * uz);
        }
    }
    b.dMb[(size_t)j * M2 + q] = dm_acc;
    if constexpr (ASM == 1) {
        if constexpr (M2 == 32) {
            fx_acc += __shfl_xor_sync(FULL, fx_acc, 16);
            fy_acc += __shfl_xor_sync(FULL, fy_acc, 16);
            fz_acc += __shfl_xor_sync(FULL, fz_acc, 16);
        }
        fx_acc += __shfl_xor_sync(FULL, fx_acc, 8); fx_acc += __shfl_xor_sync(FULL, fx_acc, 4);
        fx_acc += __shfl_xor_sync(FULL, fx_acc, 2); fx_acc += __shfl_xor_sync(FULL, fx_acc, 1);
        fy_acc += __shfl_xor_sync(FULL, fy_acc, 8); fy_acc += __shfl_xor_sync(FULL, fy_acc, 4);
        fy_acc += __shfl_xor_sync(FULL, fy_acc, 2); fy_acc += __shfl_xor_sync(FULL, fy_acc, 1);
        fz_acc += __shfl_xor_sync(FULL, fz_acc, 8); fz_acc += __shfl_xor_sync(FULL, fz_acc, 4);
        fz_acc += __shfl_xor_sync(FULL, fz_acc, 2); fz_acc += __shfl_xor_sync(FULL, fz_acc, 1);
        if (q == 0) {
            F[3 * j + 0] += fx_acc;
            F[3 * j + 1] += fy_acc;
            F[3 * j + 2] += fz_acc;
        }
    }
}

// ========================================================================= Kernel 3: L1 dense reverse + L1 edges bwd (r < rc1)
template <int L, int S, int NW, int PE, int PD, int CV, int ASM = 1, int NB = 8>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_b2vt_k3(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2vt w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, float* __restrict__ g, float* __restrict__ F, TcB2vtBufs b) {
    using Sh = TcShape<L, S, NB>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, DK = DT / 2, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS, TS = Sh::TS;
    constexpr int M2 = 4 * CV;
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
    const float irc = 1.0f / w.rc;
    const float rc1_sq = w.rc * w.rc;

    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        myi = ta[lane];
        if (myi >= 0) { my0 = __ldg(row + myi); my1 = __ldg(row + myi + 1); }
    }

    // 1. Restore G into sGh/sGl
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

    // 2. Hb += xmb @ Wx -> Z1b = Hb * silu' -> Xb = Z1b @ W1
    float xb[DT][4], xbx[DT][4];
    zero(xb); zero(xbx);
    {
        // xmb[16, CV] padded to 16 cols -> 1 k-tile
        float x0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int c = 2 * t4;
        if (c < CV) {
            if (ia0 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + c)); x0[0] = v.x; x0[1] = v.y; }
            if (ia1 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + c)); x0[2] = v.x; x0[3] = v.y; }
        }
        uint32_t xbh[4], xbl[4];
        frag<PD>(x0, x1, xbh, xbl);
        const float* sd = b.dSilud + (size_t)tile * 8 * 4 * 32 + lane;
        const float* hbSrc = b.dHb + (size_t)tile * 8 * 4 * 32 + lane;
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
#pragma unroll
                for (int e = 0; e < 4; ++e) z1b[j][e] = (z1b[j][e] + hbSrc[(jj * 4 + e) * 32]) * sd[(jj * 4 + e) * 32];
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

    // Softnorm dot-product reduction + Ab -> Gxb -> sGh/sGl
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
    // Add vsb/vrb contribution to sdot via Ahb[1]
    // Load A, compute Ahb[lm], then Ab[lm] = F * Ahb[lm] + F1 * sdot * A[lm]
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

    // Add (vsb.vs + vrb.vr) to sdot0/sdot1 (since vs = F * A1 @ Wvs^T, vr = F * A1 @ Wvr^T!)
    {
        const int k = 2 * t4;
        if (k < CV) {
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                if (ia0 >= 0) {
                    const float2 vs0 = __ldg(reinterpret_cast<const float2*>(b.dSend + (size_t)ia0 * M2 + CV + m * CV + k));
                    const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + CV + m * CV + k));
                    const float2 vr0 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)ia0 * 3 + m) * CV + k));
                    const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * CV + k));
                    sdot0 += vs0.x * vsb0.x + vs0.y * vsb0.y + vr0.x * vrb0.x + vr0.y * vrb0.y;
                }
                if (ia1 >= 0) {
                    const float2 vs1 = __ldg(reinterpret_cast<const float2*>(b.dSend + (size_t)ia1 * M2 + CV + m * CV + k));
                    const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + CV + m * CV + k));
                    const float2 vr1 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)ia1 * 3 + m) * CV + k));
                    const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * CV + k));
                    sdot1 += vs1.x * vsb1.x + vs1.y * vsb1.y + vr1.x * vrb1.x + vr1.y * vrb1.y;
                }
            }
        }
    }
    sdot0 += __shfl_xor_sync(FULL, sdot0, 1); sdot0 += __shfl_xor_sync(FULL, sdot0, 2);
    sdot1 += __shfl_xor_sync(FULL, sdot1, 1); sdot1 += __shfl_xor_sync(FULL, sdot1, 2);
    const float DA = (float)(NLM * kC);
    const float c_sn0 = (w.softnorm && F0 > 0.0f) ? (2.0f * F1a * (sdot0 / F0) / DA) : 0.0f;
    const float c_sn1 = (w.softnorm && F1 > 0.0f) ? (2.0f * F1b * (sdot1 / F1) / DA) : 0.0f;

    // For each lm: compute Ab[lm] -> Gxb[lm] -> overwrite sGh/sGl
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
                    if constexpr (CV == 8) {
                        const int k = 2 * t4;
                        if (ia0 >= 0) {
                            const float2 vsb0 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + CV + m * 8 + k));
                            const float2 vrb0 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 8 + k));
                            vb0[0] = vsb0.x; vb0[1] = vsb0.y; vb1[0] = vrb0.x; vb1[1] = vrb0.y;
                        }
                        if (ia1 >= 0) {
                            const float2 vsb1 = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + CV + m * 8 + k));
                            const float2 vrb1 = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 8 + k));
                            vb0[2] = vsb1.x; vb0[3] = vsb1.y; vb1[2] = vrb1.x; vb1[3] = vrb1.y;
                        }
                    } else {
                        if (t4 < 2) {
                            const int k = 2 * t4;
                            if (ia0 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia0 * M2 + CV + m * 4 + k)); vb0[0] = v.x; vb0[1] = v.y; }
                            if (ia1 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dMb + (size_t)ia1 * M2 + CV + m * 4 + k)); vb0[2] = v.x; vb0[3] = v.y; }
                        } else {
                            const int k = 2 * (t4 - 2);
                            if (ia0 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia0 * 3 + m) * 4 + k)); vb0[0] = v.x; vb0[1] = v.y; }
                            if (ia1 >= 0) { const float2 v = __ldg(reinterpret_cast<const float2*>(b.dVrb + ((size_t)ia1 * 3 + m) * 4 + k)); vb0[2] = v.x; vb0[3] = v.y; }
                        }
                    }
                    uint32_t ah[4], al[4];
                    frag<PD>(vb0, vb1, ah, al);
                    const size_t pb = lane;
#pragma unroll
                    for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], Abx[j], ah, al, ldw<PD>(w2.Wv, pb + j * 32));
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
            }
            ca = na; cc = nc; ce = nce; cur = nxt;
        }
    }
}

}  // namespace tc
}  // namespace loupt
