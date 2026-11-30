// Loup-T: fused one-layer force pass on the tensor cores (kt_l1). Same function as kf_l1 / the unfused path.
//
// One warp owns a tile of 16 atoms of one species (tiles from species-sorted atoms, padded with -1). Every product
// is an FP16 mma.sync m16n8k16 with FP32 accumulation, its operands split into a high half and a low half scaled by
// 2^11 (LoupMD's split_h2): PREC 3 = HH + LH + HL, PREC 2 = HH + LH (weights at their FP16 values), PREC 1 = HH.
//
//   edges (per atom, lane = edge):   G_i[lm, sn] = Y_i^T Phi_i            (M = lm, N = species x radial, K = edges)
//   dense (rows = the tile's atoms):  A'_lm = G_lm C1_l[z],  PQ'_lm = A'_lm Wp_l^T,  d'_l = sum_m P' Q',  q = |A'|^2
//                                     X = [F A'_0 | F^2 d'],  Z = X W1^T,  E = scale <u, silu(Z + alpha)>
//   reverse:                          Xb = Zb W1, fb = dE/dF, then per lm A'b and Gb = A'b C1_l^T (A', PQ' recomputed)
//   edges again:                      T1 = Phi dG^T, T2 = Y dG,  g_e = sum_lm T1 grad Y_lm + u sum_n T2[s_e, n] phi'_n
//
// Fixed shapes of this first version: nb 8, C 32, K2 16 (np 32), H 64, no nu3, lmax 1..3, S 1..4.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>
#include <vector>

#include "loupt_kernels.cuh"

namespace loupt {
namespace tc {

constexpr int kC = 32, kK2 = 16, kNP = 32, kH = 64, kNB = 8;

struct TcW {
    const uint4* C1[4];   // per l: [S][SNP/16 ks][C/8 nt][32]   B = C1_l[z]      [K = sn][N = c]
    const uint4* C1T[4];  // per l: [S][C/16 ks][SNP/8 nt][32]   B = C1_l[z]^T    [K = c][N = sn]
    const uint4* WpT[4];  // per l: [C/16 ks][np/8 nt][32]       B = Wp_l^T       [K = c][N = k]
    const uint4* Wp[4];   // per l: [np/16 ks][C/8 nt][32]       B = Wp_l         [K = k][N = c]
    const uint4* W1T;     // [Din/16 ks][H/8 nt][32]             B = W1^T         [K = d][N = h]
    const uint4* W1;      // [H/16 ks][Din/8 nt][32]             B = W1           [K = h][N = d]
    const float* alpha;   // [S, H]
    const float* u;       // [S, H]
    const float* mu;      // [Din]
    const float* istd;    // [Din]
    float scale, c0, K, rc, warp;
    int softnorm;
};

// host: B fragments of a row-major B[K][N] (zero past Kr / Nr) for m16n8k16 .col, per (k step, n tile, lane):
// {b0 hi, b1 hi, b0 lo, b1 lo}, lo = (b - hi) 2^11
inline void pack_b(const float* B, int Kr, int Nr, int ldb, int KP, int NP_, std::vector<uint4>& out) {
    auto at = [&](int k, int n) -> float { return (k < Kr && n < Nr) ? B[(size_t)k * ldb + n] : 0.0f; };
    auto pair = [&](float v0, float v1, uint32_t& h, uint32_t& l) {
        const __half h0 = __float2half_rn(v0), h1 = __float2half_rn(v1);
        const __half l0 = __float2half_rn((v0 - __half2float(h0)) * 2048.0f), l1 = __float2half_rn((v1 - __half2float(h1)) * 2048.0f);
        const uint16_t a = *reinterpret_cast<const uint16_t*>(&h0), b = *reinterpret_cast<const uint16_t*>(&h1);
        const uint16_t c = *reinterpret_cast<const uint16_t*>(&l0), d = *reinterpret_cast<const uint16_t*>(&l1);
        h = (uint32_t)a | ((uint32_t)b << 16);
        l = (uint32_t)c | ((uint32_t)d << 16);
    };
    for (int ks = 0; ks < KP / 16; ++ks)
        for (int nt = 0; nt < NP_ / 8; ++nt)
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2, t = lane & 3, k0 = 16 * ks + 2 * t, n = 8 * nt + g;
                uint4 v;
                pair(at(k0, n), at(k0 + 1, n), v.x, v.z);
                pair(at(k0 + 8, n), at(k0 + 9, n), v.y, v.w);
                out.push_back(v);
            }
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ void split(float v0, float v1, uint32_t& h, uint32_t& l) {
    const __half2 hh = __floats2half2_rn(v0, v1);
    const float2 f = __half22float2(hh);
    h = h2u(hh);
    l = h2u(__floats2half2_rn((v0 - f.x) * 2048.0f, (v1 - f.y) * 2048.0f));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t saddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr(p)));
}
// weight B (uint4 {b0h, b1h, b0l, b1l}) times split A
template <int PREC>
__device__ __forceinline__ void mma_w(float (&d)[4], float (&dx)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], const uint4 b) {
    mma(d, ah, b.x, b.y);
    if (PREC >= 2) mma(dx, al, b.x, b.y);
    if (PREC >= 3) mma(dx, ah, b.z, b.w);
}
// both operands split, B from shared memory
template <int PREC>
__device__ __forceinline__ void mma_p(float (&d)[4], float (&dx)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                      uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    mma(d, ah, bh0, bh1);
    if (PREC >= 2) mma(dx, al, bh0, bh1);
    if (PREC >= 3) mma(dx, ah, bl0, bl1);
}
template <int NT>
__device__ __forceinline__ void zero(float (&a)[NT][4]) {
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) a[j][e] = 0.0f;
}
template <int NT>
__device__ __forceinline__ void fin(float (&a)[NT][4], const float (&x)[NT][4]) {
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) a[j][e] += x[j][e] * (1.0f / 2048.0f);
}
// accumulator n tiles 2s, 2s + 1 -> A fragment of k step s
__device__ __forceinline__ void frag(const float (&c0)[4], const float (&c1)[4], uint32_t (&ah)[4], uint32_t (&al)[4]) {
    split(c0[0], c0[1], ah[0], al[0]);
    split(c0[2], c0[3], ah[1], al[1]);
    split(c1[0], c1[1], ah[2], al[2]);
    split(c1[2], c1[3], ah[3], al[3]);
}

template <int L, int S>
struct TcShape {
    static constexpr int NLM = (L + 1) * (L + 1), SN = 8 * S, SNP = (SN + 15) / 16 * 16, SGS = SNP + 8, LMS = 16 * SGS + 8, YS = 24,
                         FS = SNP + 8, DIN = kC + L * kK2, DT = DIN / 8, DK = DIN / 16, CT = kC / 8, KSN = SNP / 16, NTS = SNP / 8,
                         TS = 16 + SNP + 1;
    static constexpr int G_H = NLM * LMS;                    // halves, one of hi / lo
    static constexpr int HALF_H = 16 * (2 * YS + 2 * FS);    // staging of 16 edges: Y hi, Y lo, Phi hi, Phi lo
    static constexpr int STG_H = 2 * HALF_H;                 // 32 edges; T rows (fp32) and the feature slots alias it
    static constexpr int PER_WARP_H = 2 * G_H + STG_H + 16;  // + a zero row
    static_assert(16 * TS * 4 <= HALF_H * 2, "T rows of one half fit before the second staging half");
    static_assert(DT * 4 * 32 * 4 <= STG_H * 2, "feature slots fit in the staging");
    static_assert(PER_WARP_H % 8 == 0, "16-byte alignment");
};

// staging rows of edge e (two halves of 16 edges)
template <int L, int S>
struct Stg {
    using Sh = TcShape<L, S>;
    __half* b;
    __device__ __forceinline__ __half* yh(int e) const { return b + (e >> 4) * Sh::HALF_H + (e & 15) * Sh::YS; }
    __device__ __forceinline__ __half* yl(int e) const { return yh(e) + 16 * Sh::YS; }
    __device__ __forceinline__ __half* fh(int e) const { return b + (e >> 4) * Sh::HALF_H + 32 * Sh::YS + (e & 15) * Sh::FS; }
    __device__ __forceinline__ __half* fl(int e) const { return fh(e) + 16 * Sh::FS; }
};

// stage one edge's bases (lane = edge): Y (lm 0..15, zero past NLM) and the species-masked Phi (sn 0..SNP-1)
template <int L, int S>
__device__ __forceinline__ void stage_edge(const Stg<L, S>& st, int e, const float (&Y)[16], const float* phi, int s) {
    using Sh = TcShape<L, S>;
    uint32_t h[8], l[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) split(Y[2 * k], Y[2 * k + 1], h[k], l[k]);
    uint4* yh = reinterpret_cast<uint4*>(st.yh(e));
    uint4* yl = reinterpret_cast<uint4*>(st.yl(e));
    yh[0] = make_uint4(h[0], h[1], h[2], h[3]); yh[1] = make_uint4(h[4], h[5], h[6], h[7]);
    yl[0] = make_uint4(l[0], l[1], l[2], l[3]); yl[1] = make_uint4(l[4], l[5], l[6], l[7]);
    uint32_t ph[4], pl[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) split(phi[2 * k], phi[2 * k + 1], ph[k], pl[k]);
    uint4* fh = reinterpret_cast<uint4*>(st.fh(e));
    uint4* fl = reinterpret_cast<uint4*>(st.fl(e));
#pragma unroll
    for (int sb = 0; sb < Sh::NTS; ++sb) {
        const bool on = (sb == s);
        fh[sb] = on ? make_uint4(ph[0], ph[1], ph[2], ph[3]) : make_uint4(0u, 0u, 0u, 0u);
        fl[sb] = on ? make_uint4(pl[0], pl[1], pl[2], pl[3]) : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Y and phi of edge e (no gradients)
template <int L>
__device__ __forceinline__ void edge_basis(const float* __restrict__ vec, int e, float rc, float warp, float (&Y)[16], float (&phi)[kMaxNB]) {
    const float vx = vec[3 * e], vy = vec[3 * e + 1], vz = vec[3 * e + 2];
    const float r = sqrtf(vx * vx + vy * vy + vz * vz), ir = 1.0f / r;
    sh_poly<float, float>(vx * ir, vy * ir, vz * ir, L, Y);
    float dphi[kMaxNB];
    radial<float>(r, rc, warp, kNB, phi, dphi);
}

template <int L, int S, int NW, int PREC>
__global__ void __launch_bounds__(NW * 32) kt_l1(int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW w,
                                                 const int* __restrict__ row, const int* __restrict__ snd, const int* __restrict__ zsp,
                                                 const float* __restrict__ vec, const float* __restrict__ sw, float* __restrict__ Eml,
                                                 float* __restrict__ g) {
    using Sh = TcShape<L, S>;
    constexpr int NLM = Sh::NLM, SGS = Sh::SGS, LMS = Sh::LMS, DT = Sh::DT, DK = Sh::DK, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS,
                  TS = Sh::TS;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;
    __half* sGh = reinterpret_cast<__half*>(smem_raw) + (size_t)wid * Sh::PER_WARP_H;
    __half* sGl = sGh + Sh::G_H;
    const Stg<L, S> st{sGl + Sh::G_H};
    __half* sZero = st.b + Sh::STG_H;
    float* sT = reinterpret_cast<float*>(st.b);     // T rows (edge backward)
    float* slot = reinterpret_cast<float*>(st.b);   // thread-private slots (dense phase): [j][e][lane]
    const int g8 = lane >> 2, t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    if (lane < 8) reinterpret_cast<uint32_t*>(sZero)[lane] = 0u;

    // ============================================================ edges -> G (one atom at a time)
    for (int a = 0; a < 16; ++a) {
        const int i = ta[a];
        float G[NTS][4], Gx[NTS][4];
        zero(G);
        zero(Gx);
        if (i >= 0) {
            const int e0 = row[i], e1 = row[i + 1];
            for (int c0 = e0; c0 < e1; c0 += 32) {
                const int ne = min(32, e1 - c0);
                {
                    float Y[16], phi[kMaxNB];
#pragma unroll
                    for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                    for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                    int s = -1;
                    if (lane < ne) {
                        edge_basis<L>(vec, c0 + lane, w.rc, w.warp, Y, phi);
                        s = zsp[snd[c0 + lane]];
                    }
                    stage_edge<L, S>(st, lane, Y, phi, s);
                }
                __syncwarp();
                const int nks = (ne + 15) >> 4;
                for (int ks = 0; ks < nks; ++ks) {
                    uint32_t ah[4], al[4];
                    const int ea = 16 * ks + r8 + 8 * (mat >> 1), la = 8 * (mat & 1);
                    ldsm4t(ah, st.yh(ea) + la);
                    if (PREC >= 2) ldsm4t(al, st.yl(ea) + la);
                    const int eb = 16 * ks + r8 + 8 * (mat & 1);
#pragma unroll
                    for (int jp = 0; jp < NTS / 2; ++jp) {
                        uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                        const int sb = 16 * jp + 8 * (mat >> 1);
                        ldsm4t(bh, st.fh(eb) + sb);
                        if (PREC >= 3) ldsm4t(bl, st.fl(eb) + sb);
                        mma_p<PREC>(G[2 * jp], Gx[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                        mma_p<PREC>(G[2 * jp + 1], Gx[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                    }
                }
                __syncwarp();
            }
        }
        fin(G, Gx);
#pragma unroll
        for (int j = 0; j < NTS; ++j) {
            const int sn = 8 * j + 2 * t4;
            uint32_t h, l;
            if (g8 < NLM) {
                split(G[j][0], G[j][1], h, l);
                *reinterpret_cast<uint32_t*>(sGh + g8 * LMS + a * SGS + sn) = h;
                *reinterpret_cast<uint32_t*>(sGl + g8 * LMS + a * SGS + sn) = l;
            }
            if (g8 + 8 < NLM) {
                split(G[j][2], G[j][3], h, l);
                *reinterpret_cast<uint32_t*>(sGh + (g8 + 8) * LMS + a * SGS + sn) = h;
                *reinterpret_cast<uint32_t*>(sGl + (g8 + 8) * LMS + a * SGS + sn) = l;
            }
        }
    }
    __syncwarp();

    // ============================================================ dense forward, rows = the tile's atoms (g8, g8 + 8)
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);  // ldmatrix x4 lane address of a 16 x 16 A tile
    auto load_A = [&](int lm, float (&A)[CT][4]) {             // A' = G_lm C1_l[zt]
        float Ax[CT][4];
        zero(A);
        zero(Ax);
        const int l = l_of<float>(lm);
#pragma unroll
        for (int ks = 0; ks < KSN; ++ks) {
            uint32_t ah[4], al[4];
            ldsm4(ah, sGh + lm * LMS + arow * SGS + 16 * ks + acol);
            if (PREC >= 2) ldsm4(al, sGl + lm * LMS + arow * SGS + 16 * ks + acol);
            const uint4* pb = w.C1[l] + ((size_t)(zt * KSN + ks) * CT) * 32 + lane;
#pragma unroll
            for (int j = 0; j < CT; ++j) mma_w<PREC>(A[j], Ax[j], ah, al, __ldg(pb + j * 32));
        }
        fin(A, Ax);
    };
    auto load_PQ = [&](int l, const float (&A)[CT][4], float (&P)[4][4]) {  // PQ' = A' Wp_l^T
        float Px[4][4];
        zero(P);
        zero(Px);
#pragma unroll
        for (int ks = 0; ks < kC / 16; ++ks) {
            uint32_t ah[4], al[4];
            frag(A[2 * ks], A[2 * ks + 1], ah, al);
            const uint4* pb = w.WpT[l] + (size_t)ks * 4 * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PREC>(P[j], Px[j], ah, al, __ldg(pb + j * 32));
        }
        fin(P, Px);
    };
    float F0 = 1.0f, F1a = 0.0f, F1 = 1.0f, F1b = 0.0f;
    float xn[DT][4];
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
            }
        }
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float DA = (float)(NLM * kC);
        if (w.softnorm) {
            float f2;
            sn_F<float>(q0 / DA, w.c0, w.K, F0, F1a, f2);
            sn_F<float>(q1 / DA, w.c0, w.K, F1, F1b, f2);
        }
#pragma unroll
        for (int j = 0; j < DT; ++j) {
            const int col = 8 * j + 2 * t4;
            const float m0 = __ldg(w.mu + col), m1 = __ldg(w.mu + col + 1), s0 = __ldg(w.istd + col), s1 = __ldg(w.istd + col + 1);
            const float fa = j < CT ? F0 : F0 * F0, fb = j < CT ? F1 : F1 * F1;
            xn[j][0] = (feat[j][0] * fa - m0) * s0;
            xn[j][1] = (feat[j][1] * fa - m1) * s1;
            xn[j][2] = (feat[j][2] * fb - m0) * s0;
            xn[j][3] = (feat[j][3] * fb - m1) * s1;
#pragma unroll
            for (int e = 0; e < 4; ++e) slot[(j * 4 + e) * 32 + lane] = feat[j][e];  // raw features, for dE/dF
        }
    }
    // MLP
    float zb[8][4];
    {
        float z[8][4], zx[8][4];
        zero(z);
        zero(zx);
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) {
            uint32_t ah[4], al[4];
            frag(xn[2 * ks], xn[2 * ks + 1], ah, al);
            const uint4* pb = w.W1T + (size_t)ks * 8 * 32 + lane;
#pragma unroll
            for (int j = 0; j < 8; ++j) mma_w<PREC>(z[j], zx[j], ah, al, __ldg(pb + j * 32));
        }
        fin(z, zx);
        const float* alp = w.alpha + zt * kH;
        const float* uu = w.u + zt * kH;
        const float sw0 = ia0 >= 0 ? sw[ia0] : 0.0f, sw1 = ia1 >= 0 ? sw[ia1] : 0.0f;
        float e0 = 0.0f, e1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int h = 8 * j + 2 * t4 + c;
                const float al_ = __ldg(alp + h), u_ = __ldg(uu + h);
                const float za = z[j][c] + al_, zz = z[j][2 + c] + al_;
                e0 += u_ * silu<float>(za);
                e1 += u_ * silu<float>(zz);
                float d1, d2;
                silu_d<float>(za, d1, d2);
                zb[j][c] = d1 * w.scale * sw0 * u_;
                silu_d<float>(zz, d1, d2);
                zb[j][2 + c] = d1 * w.scale * sw1 * u_;
            }
        e0 += __shfl_xor_sync(0xffffffffu, e0, 1); e0 += __shfl_xor_sync(0xffffffffu, e0, 2);
        e1 += __shfl_xor_sync(0xffffffffu, e1, 1); e1 += __shfl_xor_sync(0xffffffffu, e1, 2);
        if (t4 == 0) {
            if (ia0 >= 0) Eml[ia0] = w.scale * e0;
            if (ia1 >= 0) Eml[ia1] = w.scale * e1;
        }
    }
    // ============================================================ reverse: Xb = Zb W1, times istd; dE/dF; Xb scaled into the slots
    float qa, qbb;  // 2 qb / DA per row
    {
        float xb[DT][4], xbx[DT][4];
        zero(xb);
        zero(xbx);
#pragma unroll
        for (int ks = 0; ks < kH / 16; ++ks) {
            uint32_t ah[4], al[4];
            frag(zb[2 * ks], zb[2 * ks + 1], ah, al);
            const uint4* pb = w.W1 + (size_t)ks * DT * 32 + lane;
#pragma unroll
            for (int j = 0; j < DT; ++j) mma_w<PREC>(xb[j], xbx[j], ah, al, __ldg(pb + j * 32));
        }
        fin(xb, xbx);
        float fb0 = 0.0f, fb1 = 0.0f;
#pragma unroll
        for (int j = 0; j < DT; ++j) {
            const int col = 8 * j + 2 * t4;
            const float s0 = __ldg(w.istd + col), s1 = __ldg(w.istd + col + 1);
            xb[j][0] *= s0; xb[j][1] *= s1; xb[j][2] *= s0; xb[j][3] *= s1;
            const float ka = j < CT ? 1.0f : 2.0f * F0, kb = j < CT ? 1.0f : 2.0f * F1;
            const float* fs = slot + (j * 4) * 32 + lane;
            fb0 += ka * (fs[0] * xb[j][0] + fs[32] * xb[j][1]);
            fb1 += kb * (fs[64] * xb[j][2] + fs[96] * xb[j][3]);
            // dE/dA'_0 = F Xb_0, dE/dd' = F^2 Xb_d
            const float ma = j < CT ? F0 : F0 * F0, mb = j < CT ? F1 : F1 * F1;
            xb[j][0] *= ma; xb[j][1] *= ma; xb[j][2] *= mb; xb[j][3] *= mb;
        }
#pragma unroll
        for (int j = 0; j < DT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) slot[(j * 4 + e) * 32 + lane] = xb[j][e];
        fb0 += __shfl_xor_sync(0xffffffffu, fb0, 1); fb0 += __shfl_xor_sync(0xffffffffu, fb0, 2);
        fb1 += __shfl_xor_sync(0xffffffffu, fb1, 1); fb1 += __shfl_xor_sync(0xffffffffu, fb1, 2);
        const float DA = (float)(NLM * kC);
        qa = w.softnorm ? 2.0f * F1a * fb0 / DA : 0.0f;
        qbb = w.softnorm ? 2.0f * F1b * fb1 / DA : 0.0f;
    }
    // per lm: A'b = (l == 0 ? Xb_0 : [Pb | Qb] Wp_l) + 2 A' qb / DA, then Gb = A'b C1_l^T into sG[lm]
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
                frag(PB[2 * ks], PB[2 * ks + 1], ah, al);
                const uint4* pb = w.Wp[l] + (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PREC>(Ab[j], abx[j], ah, al, __ldg(pb + j * 32));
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
            frag(Ab[2 * ks], Ab[2 * ks + 1], ah, al);
            const uint4* pb = w.C1T[l] + ((size_t)(zt * (kC / 16) + ks) * NTS) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NTS; ++j) mma_w<PREC>(gb[j], gbx[j], ah, al, __ldg(pb + j * 32));
        }
        fin(gb, gbx);
        __syncwarp();  // every lane's ldmatrix of G_lm is done before dG_lm replaces it
#pragma unroll
        for (int j = 0; j < NTS; ++j) {
            const int sn = 8 * j + 2 * t4;
            uint32_t h, lo;
            split(gb[j][0], gb[j][1], h, lo);
            *reinterpret_cast<uint32_t*>(sGh + lm * LMS + g8 * SGS + sn) = h;
            *reinterpret_cast<uint32_t*>(sGl + lm * LMS + g8 * SGS + sn) = lo;
            split(gb[j][2], gb[j][3], h, lo);
            *reinterpret_cast<uint32_t*>(sGh + lm * LMS + (g8 + 8) * SGS + sn) = h;
            *reinterpret_cast<uint32_t*>(sGl + lm * LMS + (g8 + 8) * SGS + sn) = lo;
        }
    }
    __syncwarp();

    // ============================================================ edges again: g_e = dE / dvec_e
    constexpr int NTL = NLM <= 8 ? 1 : 2;
    for (int a = 0; a < 16; ++a) {
        const int i = ta[a];
        if (i < 0) continue;
        const int e0 = row[i], e1 = row[i + 1];
        for (int c0 = e0; c0 < e1; c0 += 32) {
            const int ne = min(32, e1 - c0);
            int s = -1;
            {
                float Y[16], phi[kMaxNB];
#pragma unroll
                for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                if (lane < ne) {
                    edge_basis<L>(vec, c0 + lane, w.rc, w.warp, Y, phi);
                    s = zsp[snd[c0 + lane]];
                }
                stage_edge<L, S>(st, lane, Y, phi, s);
            }
            __syncwarp();
            const int nms = (ne + 15) >> 4;
            for (int ms = 0; ms < nms; ++ms) {
                float T1[NTL][4], T1x[NTL][4], T2[NTS][4], T2x[NTS][4];
                zero(T1); zero(T1x); zero(T2); zero(T2x);
                const int ea = 16 * ms + arow;
                // T1 = Phi dG^T: K = sn
#pragma unroll
                for (int ks = 0; ks < KSN; ++ks) {
                    uint32_t ah[4], al[4], bh[4], bl[4] = {0u, 0u, 0u, 0u};
                    ldsm4(ah, st.fh(ea) + 16 * ks + acol);
                    if (PREC >= 2) ldsm4(al, st.fl(ea) + 16 * ks + acol);
                    const int lmb = r8 + 8 * (mat >> 1), snb = 16 * ks + 8 * (mat & 1);
                    ldsm4(bh, lmb < NLM ? sGh + lmb * LMS + a * SGS + snb : sZero);
                    if (PREC >= 3) ldsm4(bl, lmb < NLM ? sGl + lmb * LMS + a * SGS + snb : sZero);
                    mma_p<PREC>(T1[0], T1x[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    if (NTL == 2) mma_p<PREC>(T1[NTL - 1], T1x[NTL - 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                // T2 = Y dG: K = lm (one k step)
                {
                    uint32_t ah[4], al[4];
                    ldsm4(ah, st.yh(ea) + acol);
                    if (PREC >= 2) ldsm4(al, st.yl(ea) + acol);
                    const int lmb = r8 + 8 * (mat & 1);
#pragma unroll
                    for (int jp = 0; jp < NTS / 2; ++jp) {
                        uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
                        const int snb = 16 * jp + 8 * (mat >> 1);
                        ldsm4t(bh, lmb < NLM ? sGh + lmb * LMS + a * SGS + snb : sZero);
                        if (PREC >= 3) ldsm4t(bl, lmb < NLM ? sGl + lmb * LMS + a * SGS + snb : sZero);
                        mma_p<PREC>(T2[2 * jp], T2x[2 * jp], ah, al, bh[0], bh[1], bl[0], bl[1]);
                        mma_p<PREC>(T2[2 * jp + 1], T2x[2 * jp + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                    }
                }
                fin(T1, T1x);
                fin(T2, T2x);
                __syncwarp();  // this half's staging is read; its T rows go there
                float* r0 = sT + (16 * ms + g8) * TS;
                float* r1 = r0 + 8 * TS;
#pragma unroll
                for (int j = 0; j < NTL; ++j) {
                    r0[8 * j + 2 * t4] = T1[j][0]; r0[8 * j + 2 * t4 + 1] = T1[j][1];
                    r1[8 * j + 2 * t4] = T1[j][2]; r1[8 * j + 2 * t4 + 1] = T1[j][3];
                }
#pragma unroll
                for (int j = 0; j < NTS; ++j) {
                    r0[16 + 8 * j + 2 * t4] = T2[j][0]; r0[16 + 8 * j + 2 * t4 + 1] = T2[j][1];
                    r1[16 + 8 * j + 2 * t4] = T2[j][2]; r1[16 + 8 * j + 2 * t4 + 1] = T2[j][3];
                }
            }
            __syncwarp();
            if (lane < ne) {
                const int e = c0 + lane;
                EdgeGeo<float> geo;
                edge_geo<float>(vec + 3 * e, w.rc, w.warp, kNB, L, true, geo);
                const float* tr = sT + lane * TS;
                float gx = 0.0f, gy = 0.0f, gz = 0.0f, bs = 0.0f;
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) {
                    const float t = tr[lm];
                    gx += t * geo.gY[lm][0]; gy += t * geo.gY[lm][1]; gz += t * geo.gY[lm][2];
                }
                const float* t2 = tr + 16 + 8 * s;
#pragma unroll
                for (int n = 0; n < kNB; ++n) bs += t2[n] * geo.dphi[n];
                g[3 * e + 0] = gx + bs * geo.u[0];
                g[3 * e + 1] = gy + bs * geo.u[1];
                g[3 * e + 2] = gz + bs * geo.u[2];
            }
            __syncwarp();
        }
    }
}

}  // namespace tc
}  // namespace loupt
