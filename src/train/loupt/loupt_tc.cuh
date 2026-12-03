// Loup-T: fused one-layer force pass on the tensor cores (kt_l1). Same function as kf_l1 / the unfused path.
//
// One warp owns a tile of 16 atoms of one species (tiles from species-sorted atoms, padded with -1). Every product
// is an FP16 mma.sync m16n8k16 with FP32 accumulation, its operands split into a high half and a low half scaled by
// 2^11 (LoupMD's split_h2): precision 3 = HH + LH + HL, 2 = HH + LH, 1 = HH. PE is the edge products' precision
// (data x data), PD the dense products' (activations x weights): PD 2 is exact when every weight is an FP16 number
// (weights rounded at export), and then reads half the weight fragments.
//
//   edges (per atom, lane = edge):   G_i[lm, sn] = Y_i^T Phi_i            (M = lm, N = species x radial, K = edges)
//   dense (rows = the tile's atoms):  A'_lm = G_lm C1_l[z],  PQ'_lm = A'_lm Wp_l^T,  d'_l = sum_m P' Q',  q = |A'|^2
//                                     X = [F A'_0 | F^2 d'],  Z = X W1f^T,  E = scale <u, silu(Z + alphaf)>
//                                     (W1f = W1 diag(istd), alphaf = alpha - W1f mu: the normalisation folded in)
//   reverse:                          Xb = Zb W1f, fb = dE/dF, then per lm A'b and Gb = A'b C1_l^T (A', PQ' recomputed)
//   edges again:                      T1 = Phi dG^T, T2 = Y dG,  g_e = sum_lm T1 grad Y_lm + u sum_n T2[s_e, n] phi'_n
//                                     (one geometry evaluation per edge, kept in registers across the products)
// The edge loops prefetch the next chunk's vectors and sender species while the current chunk's products run.
// ASM 0 writes g_e (a later gather assembles the forces); ASM 1 assembles them here: F_snd += g_e by global atomics,
// F_rcv -= sum over the chunk's edges (all of one receiver) by a warp reduction and one atomic per component. F must
// hold the other force terms (ZBL pairs) or zero before the launch; the ZBL switch edges follow in k_zsw_atomic.
//
// Fixed shapes of this version: nb 8, C 32, K2 16 (np 32), H 64, no nu3, lmax 1..3, S 1..4.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "loupt_kernels.cuh"

namespace loupt {
namespace tc {

constexpr int kC = 32, kK2 = 16, kNP = 32, kH = 64, kNB = 8;

// weight B fragments per (k step, n tile, lane): uint4 {b0 hi, b1 hi, b0 lo, b1 lo} for PD 3, uint2 {b0 hi, b1 hi}
// for PD 1 and 2
struct TcW {
    const void* C1[4];    // per l: [S][SNP/16 ks][C/8 nt][32]   B = C1_l[z]      [K = sn][N = c]
    const void* C1T[4];   // per l: [S][C/16 ks][SNP/8 nt][32]   B = C1_l[z]^T    [K = c][N = sn]
    const void* WpT[4];   // per l: [C/16 ks][np/8 nt][32]       B = Wp_l^T       [K = c][N = k]
    const void* Wp[4];    // per l: [np/16 ks][C/8 nt][32]       B = Wp_l         [K = k][N = c]
    const void* W1T;      // [Din/16 ks][H/8 nt][32]             B = W1f^T        [K = d][N = h]
    const void* W1;       // [H/16 ks][Din/8 nt][32]             B = W1f          [K = h][N = d]
    const float* alpha;   // [S, H]  alphaf
    const float* u;       // [S, H]
    float scale, c0, K, rc, warp;
    int softnorm;
};

// host: B fragments of a row-major B[K][N] (zero past Kr / Nr) for m16n8k16 .col, per (k step, n tile, lane):
// {b0 hi, b1 hi, b0 lo, b1 lo}, lo = (b - hi) 2^11
inline void pack_b(const float* B, int Kr, int Nr, int ldb, int KP, int NP_, std::vector<uint4>& out) {
    // 3 Dec audit F11: KP / NP_ are the padded widths (a K not a multiple of 16 or an N not of 8 lost its last rows)
    if (KP % 16 != 0 || NP_ % 8 != 0 || KP < Kr || NP_ < Nr) {
        std::fprintf(stderr, "pack_b: padded K %d (rows %d) must be a multiple of 16 and N %d (columns %d) of 8\n", KP, Kr, NP_, Nr);
        std::abort();
    }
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
// the high halves only (PD 1, 2), same order
inline void pack_b_hi(const float* B, int Kr, int Nr, int ldb, int KP, int NP_, std::vector<uint2>& out) {
    std::vector<uint4> t;
    pack_b(B, Kr, Nr, ldb, KP, NP_, t);
    for (const uint4& v : t) out.push_back(make_uint2(v.x, v.y));
}
// -DLOUPT_TC_PROF: per-phase SM cycles summed over warps (lane 0 of each warp): edges -> G, dense forward, dense
// reverse, edges again. A diagnostic build only (the clock reads and atomics perturb the timing).
#ifdef LOUPT_TC_PROF
__device__ unsigned long long g_tc_prof[16];  // [0..3] the tc pass; V16: [4..9] kt_v16_k1, [10..15] kt_v16_k3
#define LOUPT_TCP(k)                                                                            \
    if (lane == 0) {                                                                            \
        const long long t_ = clock64();                                                         \
        atomicAdd(&g_tc_prof[k], (unsigned long long)(t_ - tp_));                               \
        tp_ = t_;                                                                               \
    }
#else
#define LOUPT_TCP(k)
#endif

// packed edge vector + (sender << 3 | sender_species) in one float4 (a list build would write it directly)
static __global__ void k_pack_edges(int E, const int* __restrict__ snd, const int* __restrict__ zsp, const float* __restrict__ vec,
                             float4* __restrict__ vec4) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) {
        const int j = snd[e];
        const unsigned meta = ((unsigned)j << 3) | (unsigned)(zsp[j] & 7);
        vec4[e] = make_float4(vec[3 * e], vec[3 * e + 1], vec[3 * e + 2], __uint_as_float(meta));
    }
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
// split v into hi (10-bit mantissa, FP16-exact for |v| >= 2^-14) + lo_scaled = (v - hi) * 2048 without __half22float2:
// masking the bottom 13 mantissa bits in INT32 breaks the F2FP -> F2F -> FSUB serial chain so hi and lo convert in parallel.
// At PREC == 1 (no lo term) we round directly to FP16 so there is no truncation bias.
template <int PREC = 3>
__device__ __forceinline__ void split(float v0, float v1, uint32_t& h, uint32_t& l) {
    if constexpr (PREC == 1) {
        h = h2u(__floats2half2_rn(v0, v1));
        l = 0u;
    } else {
        const float h0 = __uint_as_float(__float_as_uint(v0) & 0xffffe000u);
        const float h1 = __uint_as_float(__float_as_uint(v1) & 0xffffe000u);
        h = h2u(__floats2half2_rn(h0, h1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
        // sm_100: the two lo terms in one FFMA2 + one FMUL2 (both exact: v - h is v's bottom 13 mantissa bits)
        const float2 d = __fmul2_rn(__ffma2_rn(make_float2(h0, h1), make_float2(-1.0f, -1.0f), make_float2(v0, v1)),
                                    make_float2(2048.0f, 2048.0f));
        l = h2u(__floats2half2_rn(d.x, d.y));
#else
        l = h2u(__floats2half2_rn((v0 - h0) * 2048.0f, (v1 - h1) * 2048.0f));
#endif
    }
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
// weight fragment idx of a uint4 (PD 3) or uint2 (PD 1, 2) array
template <int PD>
__device__ __forceinline__ uint4 ldw(const void* base, size_t idx) {
    if constexpr (PD >= 3) {
        return __ldg(reinterpret_cast<const uint4*>(base) + idx);
    } else {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(base) + idx);
        return make_uint4(v.x, v.y, 0u, 0u);
    }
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
template <int PREC = 3>
__device__ __forceinline__ void frag(const float (&c0)[4], const float (&c1)[4], uint32_t (&ah)[4], uint32_t (&al)[4]) {
    split<PREC>(c0[0], c0[1], ah[0], al[0]);
    split<PREC>(c0[2], c0[3], ah[1], al[1]);
    split<PREC>(c1[0], c1[1], ah[2], al[2]);
    split<PREC>(c1[2], c1[3], ah[3], al[3]);
}

template <int L, int S, int NB = 8>
struct TcShape {
    static constexpr int NLM = (L + 1) * (L + 1), SN = NB * S, SNP = (SN + 15) / 16 * 16, NC = SNP / 8, LMG = 16 * SNP,
                         DIN = kC + L * kK2, DT = DIN / 8, DK = DIN / 16, CT = kC / 8, KSN = SNP / 16, NTS = SNP / 8,
                         TS = 16 + SNP;
    static_assert(NB == 4 || NB == 8, "NB must be 4 or 8");
    static_assert(TS == 32 || TS == 48, "T row swizzle covers 32 and 48 floats a row");
    static constexpr int G_H = NLM * LMG;                    // halves, one of hi / lo
    // G (and dG) without padding, swizzled: per lm 16 atoms x SNP halves; the 16-byte chunk (atom, c = sn / 8) sits in
    // the 128-byte line (atom / 8) NC + c, at slot (atom ^ lm) & 7. ldmatrix over 8 atoms (dense phase) and over 8 lm
    // (edge backward) then hit 8 different slots: no bank conflicts, and 9.2 KB instead of 14.1 KB at lmax 2, S 2.
    __device__ static __forceinline__ int gofs(int lm, int atom, int sn) {
        return lm * LMG + (((atom >> 3) * NC + (sn >> 3)) << 6) + (((atom ^ lm) & 7) << 3) + (sn & 7);
    }
    // staging of 16 edges, rows without padding: Y hi, Y lo (16 halves a row), Phi hi, Phi lo (SNP halves a row); the
    // 16-byte chunks of a row XOR-swizzled by the row so that ldmatrix over 8 rows hits 8 bank groups
    static constexpr int HALF_H = 16 * (2 * 16 + 2 * SNP);
    static constexpr int SLOT_H = DT * 4 * 32 * 2;           // the dense phase's feature slots (fp32) alias the staging
    static constexpr int STG_H = 2 * HALF_H > SLOT_H ? 2 * HALF_H : SLOT_H;  // 32 edges; T rows (fp32) alias it too
    static constexpr int PER_WARP_H = 2 * G_H + STG_H + 16;  // + a zero row
    static_assert(16 * TS * 4 <= HALF_H * 2, "T rows of one half fit before the second staging half");
    // T rows: TS floats per edge, column c of row r at c ^ tsw(r); tsw moves only whole groups of 4 columns, so a lane
    // reads its row as float4 (each quarter warp's 8 rows on 8 distinct 16-byte bank groups) and the fragments are
    // written as float2 (each half warp's 16 stores on 16 distinct 8-byte bank pairs):
    // TS 32: groups XOR (r1 r0 r2) (bits 4 3 2); TS 48 (rows alternate bank halves): groups XOR (r2 r1) (bits 3 2)
    __device__ static __forceinline__ int tsw(int r) {
        if constexpr (TS == 32) return (((r & 3) << 1) | ((r >> 2) & 1)) << 2;
        else return ((r >> 1) & 3) << 2;
    }
    __device__ static __forceinline__ int tofs(int r, int c) { return r * TS + (c ^ tsw(r)); }
    static_assert(PER_WARP_H % 8 == 0, "16-byte alignment");
};

// staging rows of edge e (two halves of 16 edges)
template <int L, int S, int NB = 8>
struct Stg {
    using Sh = TcShape<L, S, NB>;
    __half* b;
    // column c (a multiple of 8 for ldmatrix rows and vector stores) of edge e's row
    __device__ __forceinline__ __half* yh(int e, int c) const {
        return b + (e >> 4) * Sh::HALF_H + (e & 15) * 16 + ((((c >> 3) ^ (e >> 2)) & 1) << 3) + (c & 7);
    }
    __device__ __forceinline__ __half* yl(int e, int c) const { return yh(e, c) + 16 * 16; }
    __device__ __forceinline__ __half* fh(int e, int c) const {
        constexpr int RPL = 8 / Sh::NC;  // rows per 128-byte line
        return b + (e >> 4) * Sh::HALF_H + 2 * 16 * 16 + (e & 15) * Sh::SNP + ((((c >> 3) ^ (e / RPL)) & (Sh::NC - 1)) << 3) + (c & 7);
    }
    __device__ __forceinline__ __half* fl(int e, int c) const { return fh(e, c) + 16 * Sh::SNP; }
};

// stage one edge's bases (lane = edge): Y (lm 0..15, zero past NLM) and the species-masked Phi (sn 0..SNP-1)
template <int L, int S, int PE = 3, int NB = 8>
__device__ __forceinline__ void stage_edge(const Stg<L, S, NB>& st, int e, const float (&Y)[16], const float* phi, int s) {
    using Sh = TcShape<L, S, NB>;
    uint32_t h[8], l[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (2 * k < Sh::NLM) split<PE>(Y[2 * k], Y[2 * k + 1], h[k], l[k]);
        else h[k] = l[k] = 0u;  // past (L + 1)^2: zero, no split
    }
    *reinterpret_cast<uint4*>(st.yh(e, 0)) = make_uint4(h[0], h[1], h[2], h[3]);
    *reinterpret_cast<uint4*>(st.yh(e, 8)) = make_uint4(h[4], h[5], h[6], h[7]);
    if constexpr (PE >= 2) {
        *reinterpret_cast<uint4*>(st.yl(e, 0)) = make_uint4(l[0], l[1], l[2], l[3]);
        *reinterpret_cast<uint4*>(st.yl(e, 8)) = make_uint4(l[4], l[5], l[6], l[7]);
    }
    if constexpr (NB == 8) {
        uint32_t ph[4], pl[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) split<PE>(phi[2 * k], phi[2 * k + 1], ph[k], pl[k]);
#pragma unroll
        for (int sb = 0; sb < Sh::NTS; ++sb) {
            const bool on = (sb == s);
            *reinterpret_cast<uint4*>(st.fh(e, 8 * sb)) = on ? make_uint4(ph[0], ph[1], ph[2], ph[3]) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (PE >= 2)
                *reinterpret_cast<uint4*>(st.fl(e, 8 * sb)) = on ? make_uint4(pl[0], pl[1], pl[2], pl[3]) : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {  // NB == 4: two species per 8-half uint4 block
        uint32_t ph[2], pl[2];
        split<PE>(phi[0], phi[1], ph[0], pl[0]);
        split<PE>(phi[2], phi[3], ph[1], pl[1]);
#pragma unroll
        for (int sb = 0; sb < Sh::NTS; ++sb) {
            const bool on0 = (2 * sb == s);
            const bool on1 = (2 * sb + 1 == s);
            *reinterpret_cast<uint4*>(st.fh(e, 8 * sb)) = make_uint4(
                on0 ? ph[0] : 0u, on0 ? ph[1] : 0u, on1 ? ph[0] : 0u, on1 ? ph[1] : 0u);
            if constexpr (PE >= 2)
                *reinterpret_cast<uint4*>(st.fl(e, 8 * sb)) = make_uint4(
                    on0 ? pl[0] : 0u, on0 ? pl[1] : 0u, on1 ? pl[0] : 0u, on1 ? pl[1] : 0u);
        }
    }
}

// fast reciprocal and inverse square root (one Newton step -> full float32 accuracy, no IEEE div/sqrt)
__device__ __forceinline__ float fast_rcp(float a) {
    float r = __fdividef(1.0f, a);
    return r * (2.0f - a * r);
}
__device__ __forceinline__ float fast_rsqrt(float r2) {
    float ir = rsqrtf(r2);
    return ir * (1.5f - 0.5f * r2 * ir * ir);
}
// radial basis phi (forward: no derivatives) and phi + dphi/dr (backward)
template <int NB = kNB>
__device__ __forceinline__ void radial_val_tc(float r, float irc, float warp, float (&phi)[kMaxNB]) {
    float t = r * irc;
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
#ifdef LOUPT_ENV_EXPANDED
    const float t2 = t * t, t4 = t2 * t2, t5 = t4 * t;
    const float env = (t < 1.0f) ? (1.0f - t5 * (21.0f - t * (35.0f - 15.0f * t))) : 0.0f;
#else  // factored (1 - t)^3 (1 + 3t + 6t^2 + 10t^3 + 15t^4): exactly 0 at t = 1 without a select (census g1, 3 Dec 2026)
    const float omt = 1.0f - t;
    const float env = (omt * omt) * omt * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 15.0f, 10.0f), 6.0f), 3.0f), 1.0f);
#endif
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
__device__ __forceinline__ void radial_tc(float r, float irc, float warp, float (&phi)[kMaxNB], float (&dphi)[kMaxNB]) {
    float t = r * irc;
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
#ifdef LOUPT_ENV_EXPANDED
    const float t2 = t * t, t4 = t2 * t2, t5 = t4 * t, omt = 1.0f - t;
    const float env = (t < 1.0f) ? (1.0f - t5 * (21.0f - t * (35.0f - 15.0f * t))) : 0.0f;
    const float denv_irc = (t < 1.0f) ? (-105.0f * t4 * omt * omt * irc) : 0.0f;
#else  // factored envelope (see radial_val_tc); env' = -105 t^4 (1 - t)^2, also 0 at t = 1
    const float t2 = t * t, omt = 1.0f - t, omt2 = omt * omt;
    const float env = omt2 * omt * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 15.0f, 10.0f), 6.0f), 3.0f), 1.0f);
    const float denv_irc = ((-105.0f * irc) * (t2 * t2)) * omt2;
#endif
    const float iden = fast_rcp(1.0f + warp * t);
    const float w = ((1.0f + warp) * t) * iden;
    const float dw = ((1.0f + warp) * iden) * iden;
    const float x = 2.0f * w - 1.0f, dx_env_irc = 2.0f * dw * env * irc;
    float tm2 = 1.0f, tm1 = x, dm2 = 0.0f, dm1 = 1.0f;
    phi[0] = env;
    dphi[0] = denv_irc;
    phi[1] = x * env;
    dphi[1] = dx_env_irc + x * denv_irc;
#pragma unroll
    for (int n = 2; n < NB; ++n) {
        const float tn = 2.0f * x * tm1 - tm2;
        const float dn = 2.0f * tm1 + 2.0f * x * dm1 - dm2;
        tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
        phi[n] = tn * env;
        dphi[n] = dn * dx_env_irc + tn * denv_irc;
    }
}
// Y and phi of an edge vector (no gradients)
template <int L, int NB = kNB>
__device__ __forceinline__ void edge_basis(float vx, float vy, float vz, float irc, float warp, float (&Y)[16], float (&phi)[kMaxNB]) {
#ifdef LOUPT_PROBE_L1  // timing probe (wrong forces): the edge's basis as trivial values, staging and MMAs unchanged
    const int nlm = (L + 1) * (L + 1);
#pragma unroll
    for (int k = 0; k < 16; ++k) Y[k] = k < nlm ? vx : 0.0f;
#pragma unroll
    for (int n = 0; n < NB; ++n) phi[n] = vy;
    return;
#endif
    const float r2 = vx * vx + vy * vy + vz * vz;
    const float ir = fast_rsqrt(r2), r = r2 * ir;
    sh_poly<float, float>(vx * ir, vy * ir, vz * ir, L, Y);
    radial_val_tc<NB>(r, irc, warp, phi);
}

// geometry of an edge for the backward: u, 1 / r and phi' kept across the edge products; Y and phi are staged.
// Analytic sum_lm t_lm grad P_lm(u) (no dual numbers, no stored dP); by Euler's theorem for homogeneous polynomials of
// degree l, sum_lm l t_lm Y_lm = u . g, so Y is not needed either.
struct GeoTc {
    float ir, u[3];
    float dphi[kMaxNB];
};
template <int L, int NB = kNB>
__device__ __forceinline__ void edge_geo_tc(float vx, float vy, float vz, float irc, float warp, GeoTc& g, float (&Y)[16],
                                            float (&phi)[kMaxNB]) {
#ifdef LOUPT_PROBE_L1  // timing probe (wrong forces)
    g.ir = 1.0f; g.u[0] = vx; g.u[1] = vy; g.u[2] = vz;
    const int nlm = (L + 1) * (L + 1);
#pragma unroll
    for (int k = 0; k < 16; ++k) Y[k] = k < nlm ? vx : 0.0f;
#pragma unroll
    for (int n = 0; n < NB; ++n) { phi[n] = vy; g.dphi[n] = vz; }
    return;
#endif
    const float r2 = vx * vx + vy * vy + vz * vz;
    g.ir = fast_rsqrt(r2);
    const float r = r2 * g.ir;
    g.u[0] = vx * g.ir; g.u[1] = vy * g.ir; g.u[2] = vz * g.ir;
    sh_poly<float, float>(g.u[0], g.u[1], g.u[2], L, Y);
    radial_tc<NB>(r, irc, warp, phi, g.dphi);
}
template <int L>
__device__ __forceinline__ void sh_contract(const float (&u)[3], const float* t, float& gx, float& gy, float& gz) {
    constexpr float S3 = 1.7320508075688772f, S5 = 2.23606797749979f, S56 = 0.9128709291752769f,
                    S38 = 0.6123724356957945f, C1 = 1.7320508075688772f, C2 = 2.23606797749979f,
                    C3 = 2.6457513110645907f;
    const float x = u[0], y = u[1], z = u[2];
    gx = gy = gz = 0.0f;
    if constexpr (L >= 1) {
        gx = C1 * t[1];
        gy = C1 * t[2];
        gz = C1 * t[3];
    }
    if constexpr (L >= 2) {
        constexpr float K2 = C2 * S3;
        const float t4 = t[4], t5 = t[5], t6 = t[6], t7 = t[7], t8 = t[8];
        gx += K2 * (t4 * z + t5 * y - t8 * x) - C2 * t6 * x;
        gy += K2 * (t5 * x + t7 * z) + (2.0f * C2) * t6 * y;
        gz += K2 * (t4 * x + t7 * y + t8 * z) - C2 * t6 * z;
    }
    if constexpr (L >= 3) {
        constexpr float A3 = C3 * S56 * 0.5f * S3, B3 = C3 * S5 * S3, D3 = C3 * S38;
        const float x2 = x * x, y2 = y * y, z2 = z * z;
        const float z2mx2 = z2 - x2, xz = x * z, xy = x * y, yz = y * z;
        const float f4 = 4.0f * y2 - x2 - z2;
        const float t9 = t[9], t10 = t[10], t11 = t[11], t12 = t[12], t13 = t[13], t14 = t[14], t15 = t[15];
        gx += (3.0f * A3) * t9 * z2mx2 + B3 * t10 * yz + D3 * t11 * (f4 - 2.0f * x2)
            - (3.0f * C3) * t12 * xy - (2.0f * D3) * t13 * xz - B3 * t14 * xy - (6.0f * A3) * t15 * xz;
        gy += B3 * t10 * xz + (8.0f * D3) * t11 * xy + C3 * t12 * (3.0f * y2 - 1.5f * (x2 + z2))
            + (8.0f * D3) * t13 * yz + (0.5f * B3) * t14 * z2mx2;
        gz += (6.0f * A3) * t9 * xz + B3 * t10 * xy - (2.0f * D3) * t11 * xz
            - (3.0f * C3) * t12 * yz + D3 * t13 * (f4 - 2.0f * z2) + B3 * t14 * yz + (3.0f * A3) * t15 * z2mx2;
    }
}
// silu and its derivative from one fast exponential and reciprocal
__device__ __forceinline__ void silu_fast(float x, float& s, float& d) {
    const float sg = __fdividef(1.0f, 1.0f + __expf(-x));
    s = x * sg;
    d = sg * (1.0f + x * (1.0f - sg));
}

// an edge chunk's inputs, per lane: vector, sender species (s -1: no edge) and, for ASM 1, the sender
struct EIn {
    float x, y, z;
    int s, j;
};

// ZBL switch edges for ASM 1: g_e = Eml_i dsw_e, F_snd += g_e, F_rcv -= g_e
static __global__ void k_zsw_atomic(int Ez, const int* __restrict__ zedge, const int* __restrict__ rcv, const int* __restrict__ snd,
                             const float* __restrict__ dsw, const float* __restrict__ Eml, float* __restrict__ F) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= Ez) return;
    const int e = zedge[k], i = rcv[e], j = snd[e];
    const float em = Eml[i];
    for (int c = 0; c < 3; ++c) {
        const float v = em * dsw[3 * k + c];
        atomicAdd(F + 3 * j + c, v);
        atomicAdd(F + 3 * i + c, -v);
    }
}

// Blocks per SM the launch bounds ask for: 12 warps (3 per scheduler, so at most 168 registers) where shared memory lets
// that many in, else as many as it allows (no register cap that buys nothing). Without it the 4-warp form took 185
// registers (2 warps per scheduler) and v6's smaller shared memory gained nothing there.
template <int L, int S, int NW>
__host__ __device__ constexpr int kt_minb() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int smem = 233472;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    constexpr int smem = 167936;
#else
    constexpr int smem = 102400;
#endif
    constexpr int per = NW * TcShape<L, S>::PER_WARP_H * 2 + 1024;
    constexpr int bs = smem / per, bw = 12 / NW;
    return bs < 1 ? 1 : (bs < bw ? bs : bw);
}

template <int L, int S, int NW, int PE, int PD, int ASM>
__global__ void __launch_bounds__(NW * 32, (kt_minb<L, S, NW>())) kt_l1(int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW w,
                                                 const int* __restrict__ row, const float4* __restrict__ vec4,
                                                 const float* __restrict__ sw, float* __restrict__ Eml, float* __restrict__ g,
                                                 float* __restrict__ F) {
    using Sh = TcShape<L, S>;
    constexpr int NLM = Sh::NLM, DT = Sh::DT, DK = Sh::DK, CT = Sh::CT, KSN = Sh::KSN, NTS = Sh::NTS,
                  TS = Sh::TS;
    constexpr unsigned FULL = 0xffffffffu;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int tile = blockIdx.x * NW + wid;
    if (tile >= ntile) return;
#ifdef LOUPT_TC_PROF
    long long tp_ = clock64();
#endif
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

    // edge chunks of the tile, in order: lanes 0..15 hold atom lane's edge range; a cursor (atom ca, chunk start cc,
    // atom end ce) is warp-uniform; padded atoms (-1) have no edges
    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        const int i = ta[lane];
        myi = i;
        if (i >= 0) { my0 = __ldg(row + i); my1 = __ldg(row + i + 1); }
    }
    auto seek = [&](int& ca, int& cc, int& ce) {  // forward to the next non-empty chunk (ca 16: none left)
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
            if constexpr (ASM == 1) r.j = (int)(meta >> 3);
        }
    };

    // ============================================================ edges -> G (one atom at a time)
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
                load(na, nc, nce, nxt);  // in flight while this chunk's products run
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
    LOUPT_TCP(0)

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
            ldsm4(ah, sGh + Sh::gofs(lm, arow, 16 * ks + acol));
            if (PD >= 2) ldsm4(al, sGl + Sh::gofs(lm, arow, 16 * ks + acol));
            const size_t pb = ((size_t)(zt * KSN + ks) * CT) * 32 + lane;
#pragma unroll
            for (int j = 0; j < CT; ++j) mma_w<PD>(A[j], Ax[j], ah, al, ldw<PD>(w.C1[l], pb + j * 32));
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
        for (int ks = 0; ks < DK; ++ks) {
            const int j0 = 2 * ks, j1 = 2 * ks + 1;
            const float fa0 = j0 < CT ? F0 : F0 * F0, fb0_ = j0 < CT ? F1 : F1 * F1;
            const float fa1 = j1 < CT ? F0 : F0 * F0, fb1_ = j1 < CT ? F1 : F1 * F1;
            float x0[4] = {feat[j0][0] * fa0, feat[j0][1] * fa0, feat[j0][2] * fb0_, feat[j0][3] * fb0_};
            float x1[4] = {feat[j1][0] * fa1, feat[j1][1] * fa1, feat[j1][2] * fb1_, feat[j1][3] * fb1_};
            frag<PD>(x0, x1, xnh[ks], xnl[ks]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                slot[(j0 * 4 + e) * 32 + lane] = feat[j0][e];  // raw features, for dE/dF
                slot[(j1 * 4 + e) * 32 + lane] = feat[j1][e];
            }
        }
    }
    // MLP (computed in two halves of 32 hidden units so z and zx stay at 32 registers instead of 64)
    uint32_t zbh[4][4], zbl[4][4];
    {
        const float* alp = w.alpha + zt * kH;
        const float* uu = w.u + zt * kH;
        const float sw0 = ia0 >= 0 ? sw[ia0] : 0.0f, sw1 = ia1 >= 0 ? sw[ia1] : 0.0f;
        float e0 = 0.0f, e1 = 0.0f;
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
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int h = 8 * (4 * jh + j) + 2 * t4 + c;
                    const float al_ = __ldg(alp + h), u_ = __ldg(uu + h);
                    const float za = z[j][c] + al_, zz = z[j][2 + c] + al_;
                    float sa, da, sz, dz;
                    silu_fast(za, sa, da);
                    silu_fast(zz, sz, dz);
                    e0 += u_ * sa;
                    e1 += u_ * sz;
                    z[j][c] = da * w.scale * sw0 * u_;
                    z[j][2 + c] = dz * w.scale * sw1 * u_;
                }
            frag<PD>(z[0], z[1], zbh[2 * jh], zbl[2 * jh]);
            frag<PD>(z[2], z[3], zbh[2 * jh + 1], zbl[2 * jh + 1]);
        }
        e0 += __shfl_xor_sync(0xffffffffu, e0, 1); e0 += __shfl_xor_sync(0xffffffffu, e0, 2);
        e1 += __shfl_xor_sync(0xffffffffu, e1, 1); e1 += __shfl_xor_sync(0xffffffffu, e1, 2);
        if (t4 == 0) {
            if (ia0 >= 0) Eml[ia0] = w.scale * e0;
            if (ia1 >= 0) Eml[ia1] = w.scale * e1;
        }
    }
    LOUPT_TCP(1)
    // ============================================================ reverse: Xb = Zb W1, times istd; dE/dF; Xb scaled into the slots
    float qa, qbb;  // 2 qb / DA per row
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
            fin(xb, xbx);  // dE/dX (W1f carries istd)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (jb + j < DT) {
                    const int jj = jb + j;
                    const float ka = jj < CT ? 1.0f : 2.0f * F0, kb = jj < CT ? 1.0f : 2.0f * F1;
                    const float* fs = slot + (jj * 4) * 32 + lane;
                    fb0 += ka * (fs[0] * xb[j][0] + fs[32] * xb[j][1]);
                    fb1 += kb * (fs[64] * xb[j][2] + fs[96] * xb[j][3]);
                    // dE/dA'_0 = F Xb_0, dE/dd' = F^2 Xb_d
                    const float ma = jj < CT ? F0 : F0 * F0, mb = jj < CT ? F1 : F1 * F1;
                    slot[(jj * 4 + 0) * 32 + lane] = xb[j][0] * ma;
                    slot[(jj * 4 + 1) * 32 + lane] = xb[j][1] * ma;
                    slot[(jj * 4 + 2) * 32 + lane] = xb[j][2] * mb;
                    slot[(jj * 4 + 3) * 32 + lane] = xb[j][3] * mb;
                }
        }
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
                frag<PD>(PB[2 * ks], PB[2 * ks + 1], ah, al);
                const size_t pb = (size_t)ks * CT * 32 + lane;
#pragma unroll
                for (int j = 0; j < CT; ++j) mma_w<PD>(Ab[j], abx[j], ah, al, ldw<PD>(w.Wp[l], pb + j * 32));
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
        __syncwarp();  // every lane's ldmatrix of G_lm is done before dG_lm replaces it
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
    LOUPT_TCP(2)

    // ============================================================ edges again: g_e = dE / dvec_e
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
            load(na, nc, nce, nxt);  // in flight while this chunk's products run
            // one geometry evaluation per edge: Y and phi staged, u, 1 / r and phi' kept for the force
            GeoTc geo;
            const int s = lane < ne ? cur.s : -1;
            {
                float Y[16], phi[kMaxNB];
#pragma unroll
                for (int k = 0; k < 16; ++k) Y[k] = 0.0f;
#pragma unroll
                for (int k = 0; k < kMaxNB; ++k) phi[k] = 0.0f;
                if (lane < ne) edge_geo_tc<L>(cur.x, cur.y, cur.z, irc, w.warp, geo, Y, phi);
                stage_edge<L, S, PE>(st, lane, Y, phi, s);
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
                    ldsm4(ah, st.fh(ea, 16 * ks + acol));
                    if (PE >= 2) ldsm4(al, st.fl(ea, 16 * ks + acol));
                    const int lmb = r8 + 8 * (mat >> 1), snb = 16 * ks + 8 * (mat & 1);
                    ldsm4(bh, lmb < NLM ? sGh + Sh::gofs(lmb, a, snb) : sZero);
                    if (PE >= 3) ldsm4(bl, lmb < NLM ? sGl + Sh::gofs(lmb, a, snb) : sZero);
                    mma_p<PE>(T1[0], T1x[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    if (NTL == 2) mma_p<PE>(T1[NTL - 1], T1x[NTL - 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                // T2 = Y dG: K = lm (one k step)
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
                __syncwarp();  // this half's staging is read; its T rows go there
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
                static_assert(kNB % 4 == 0, "phi' read as float4");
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
                    g[3 * e + 0] = fx; g[3 * e + 1] = fy; g[3 * e + 2] = fz;
                } else {
                    float* fj = F + 3 * cur.j;
                    atomicAdd(fj, fx); atomicAdd(fj + 1, fy); atomicAdd(fj + 2, fz);
                }
            }
            if constexpr (ASM == 1) {
                // the receiver's sum of (fx, fy, fz, 0) over the warp as a reduce-scatter: two values swapped across
                // lane 16, one across lane 8, then three rounds; lanes 0, 8, 16 hold the x, y, z sums (6 shuffles, was 15)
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
    LOUPT_TCP(3)
}

}  // namespace tc
}  // namespace loupt
