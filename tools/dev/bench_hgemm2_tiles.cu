// Standalone two-half FP16 tensor-core GEMM tile & launch-layout benchmark + Gate A numerical audit.
// Covers ALL exact OMAT-0-M (34 calls/eval, multi-stream vs grouped) and MH-1 (hgemm2f + hgemm2_kernel
// W2T + gate_bwd_tile) shapes across sm_80 (A100), sm_89 (L4/Ada), sm_90 (H100), and sm_120 (Blackwell).
//
// Build (CUDA):
//   nvcc -O3 -std=c++17 -arch=sm_XX -Isrc tools/dev/bench_hgemm2_tiles.cu -o bench_hgemm2_tiles
// Run:
//   ./bench_hgemm2_tiles
//
// Preserves exact conservative two-half FP16 arithmetic:
//   RV=1 (H*H restarted every 16 of K, jam4 von Neumann rounding, cross-term X flushed every 32 of K)
//   for hgemm2f variants (bit-identical to production hgemm2f_kernel<1,...>), and exact gate_bwd_tile
//   arithmetic for hgemm2_kernel variants.

#if !defined(LOUP_HIP)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "gate_epilogue.cuh"
#include "generic.hpp"

namespace {

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));  \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

constexpr int kHC = 22;
constexpr unsigned kHCScale2 = 0x00040004u;  // 2^-22 in both halves
constexpr unsigned kHB11 = 0x10001000u;      // 2^-11 in both halves

__device__ __forceinline__ int swz(int r, int j) { return r * 64 + ((j ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void cp16(unsigned s, const void* g, bool full) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "r"(full ? 16 : 0));
}

__device__ __forceinline__ void ldsm4(unsigned addr, unsigned (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void sts128(unsigned addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16816h(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void jam4(float (&d)[4]) {
#pragma unroll
    for (int e = 0; e < 4; ++e) d[e] = __int_as_float(__float_as_int(d[e]) | 1);
}

__device__ __forceinline__ unsigned hmul2u(unsigned x, unsigned y) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&x), *reinterpret_cast<const __half2*>(&y));
    return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ void split2f(float2 x, float s, unsigned& h, unsigned& l) {
    const float a = x.x * s, b = x.y * s;
    const __half2 hh = __floats2half2_rn(a, b);
    const float2 hf = __half22float2(hh);
    const __half2 ll = __floats2half2_rn(a - hf.x, b - hf.y);
    h = *reinterpret_cast<const unsigned*>(&hh);
    l = *reinterpret_cast<const unsigned*>(&ll);
}

__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// =============================================================================
// Grouped projection descriptor (supports arbitrary M, N, K per matrix, max 12)
// =============================================================================
struct GroupProjDesc {
    struct Entry {
        const float* a;
        const __half* b;
        float* c;
        int rows, cols, inner;
        int tile_start;
        float sA, oscale;
    } m[12];
    int used{};
    int row_tiles{};
};

// =============================================================================
// Packing helpers (exact match to src/hgemm2.cu)
// =============================================================================
__global__ void split_half_pad_kernel(int Nr, int Kc, int Np, int Kp, const float* __restrict__ w, int trans,
                                      float scale, __half* __restrict__ out) {
    const int64_t n = (int64_t)Np * Kp, i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = (int)(i / Kp), k = (int)(i % Kp);
    float a = 0.0f;
    if (r < Nr && k < Kc) a = (trans ? w[(int64_t)k * Nr + r] : w[(int64_t)r * Kc + k]) * scale;
    const __half h = __float2half_rn(a);
    out[i] = h;
    out[n + i] = __float2half_rn((a - __half2float(h)) * (1.0f / (float)(1 << (kHC - 11))));
}

// A panels for hgemm2_kernel: H = rn(a * 2^12), L = rn((a * 2^12 - H) * 2^11) (unshifted, as loup_store_h2)
__global__ void split_half_a_kernel(int64_t n, const float* __restrict__ a_in, float scale, __half* __restrict__ out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = a_in[i] * scale;
    const __half h = __float2half_rn(a);
    out[i] = h;
    out[n + i] = __float2half_rn((a - __half2float(h)) * 2048.0f);
}

// =============================================================================
// T0 / T1: Exact production hgemm2f_kernel (128x64, WIDE=0 and WIDE=1) + SPLIT + GROUPED
// =============================================================================
template <bool TAIL, bool WIDE, bool SPLIT = false, bool GROUPED = false>
__global__ void __launch_bounds__(128, 2)
k_h2f_128x64(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B, float oscale,
             float* __restrict__ C, float beta, const __grid_constant__ GroupProjDesc gd) {
    constexpr int BM = 128, BN = 64, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 12288 halves = 24 KB
    constexpr int MI = WIDE ? 2 : 4, NJ = WIDE ? 8 : 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = WIDE ? warp : warp >> 1, wn = WIDE ? 0 : warp & 1;

    int row_tile = blockIdx.y;
    if constexpr (GROUPED) {
        int idx = gd.used - 1;
        while (idx > 0 && row_tile < gd.m[idx].tile_start) --idx;
        const auto& e = gd.m[idx];
        row_tile -= e.tile_start;
        M = e.rows; N = e.cols; K = e.inner;
        A = e.a; B = e.b; C = e.c; sA = e.sA; oscale = e.oscale;
    }
    const int m0 = row_tile * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + BN - 1) / BN * BN : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int fr = tid >> 3, fj = tid & 7;
    const int cr = tid >> 2, cj = tid & 3;
    const __half* bg = B + (int64_t)(n0 + cr) * Kp + cj * 8;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 32 < Np);
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = fr + 16 * i;
            const bool rok = m0 + r < M, kok = !TAIL || k0 + 4 * fj < K;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4), A + (int64_t)(rok ? m0 + r : m0) * K + (kok ? k0 + 4 * fj : 0),
                 rok && kok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_b(st, p) + swz(cr, cj), bg + p * planeB + k0, bok0);
            cp16(stage_b(st, p) + swz(cr + 32, cj), bg + p * planeB + (int64_t)32 * Kp + k0, bok1);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;
    int kt0 = 0, kt1 = nk;
    if constexpr (SPLIT) {
        const int nks = (nk + (int)gridDim.z - 1) / (int)gridDim.z;
        kt0 = (int)blockIdx.z * nks;
        kt1 = min(nk, kt0 + nks);
    }
    issue(kt0);
    for (int kt = kt0; kt < kt1; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < kt1) issue(kt + 1);
        if (TAIL && jn == 0) continue;
        const int st = kt & 1;
        const unsigned char* sa = hsm + st * kStage * 2 + (wm * (16 * MI) + g) * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1);
            const int o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            auto load_a = [&](int i, unsigned (&ah)[4], unsigned (&al)[4]) {
                const unsigned char* s = sa + 16 * i * 128;
                split2f(*reinterpret_cast<const float2*>(s + o0), sA, ah[0], al[0]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sA, ah[1], al[1]);
                split2f(*reinterpret_cast<const float2*>(s + o1), sA, ah[2], al[2]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sA, ah[3], al[3]);
            };
            auto load_b = [&](int jp, unsigned (&bh)[4], unsigned (&bl)[4], unsigned (&bc)[4]) {
                ldsm4(stage_b(st, 0) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh);
                ldsm4(stage_b(st, 1) + swz(b_row + 16 * jp, 2 * kk + b_kc), bl);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHB11);
            };
            auto update = [&](int i, int j, const unsigned (&ah)[4], const unsigned (&al)[4],
                              const unsigned (&bh)[4], const unsigned (&bl)[4], const unsigned (&bc)[4]) {
                const int jb = 2 * (j & 1);
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma16816(d, ah, bh[jb], bh[jb + 1]);
                jam4(d);
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                mma16816h(accX[i][j], ah, bl[jb], bl[jb + 1]);
                mma16816h(accX[i][j], al, bc[jb], bc[jb + 1]);
            };
            if constexpr (WIDE) {
                unsigned ah[MI][4], al[MI][4];
#pragma unroll
                for (int i = 0; i < MI; ++i) load_a(i, ah[i], al[i]);
#pragma unroll
                for (int jp = 0; jp < NJ / 2; ++jp) {
                    unsigned bh[4], bl[4], bc[4];
                    load_b(jp, bh, bl, bc);
#pragma unroll
                    for (int i = 0; i < MI; ++i)
#pragma unroll
                        for (int k = 0; k < 2; ++k) update(i, 2 * jp + k, ah[i], al[i], bh, bl, bc);
                }
            } else {
                unsigned bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) load_b(jp, bh[jp], bl[jp], bc[jp]);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    unsigned ah[4], al[4];
                    load_a(i, ah, al);
#pragma unroll
                    for (int j = 0; j < NJ; ++j) update(i, j, ah, al, bh[j >> 1], bl[j >> 1], bc[j >> 1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * (16 * MI) + g, ec = wn * 32 + 2 * t;
    if constexpr (SPLIT) {
        float* const W = C + (int64_t)blockIdx.z * M * N;
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + er + 16 * i + 8 * h;
                if (r >= M) continue;
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    if (j >= jn) continue;
                    *reinterpret_cast<float2*>(W + (int64_t)r * N + n0 + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                }
            }
        return;
    } else {
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
    }
}

__global__ void splitk_reduce_plain(int M, int N, int S, const float* __restrict__ ws, float oscale,
                                    float* __restrict__ C, float beta) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, mn = (int64_t)M * N;
    if (2 * i >= mn) return;
    float2 s = reinterpret_cast<const float2*>(ws)[i];
    for (int z = 1; z < S; ++z) {
        const float2 p = reinterpret_cast<const float2*>(ws + z * mn)[i];
        s.x += p.x;
        s.y += p.y;
    }
    float2* o = reinterpret_cast<float2*>(C + 2 * i);
    float2 v = make_float2(s.x * oscale, s.y * oscale);
    if (beta != 0.0f) {
        const float2 cv = *o;
        v.x = fmaf(beta, cv.x, v.x);
        v.y = fmaf(beta, cv.y, v.y);
    }
    *o = v;
}

// =============================================================================
// T2: 64x128, 256 threads (2x4 warps of 32x32), 2 blk/SM (16 warps/SM!), 48 KB SMEM, SMEM-split A
// =============================================================================
template <bool TAIL, bool GROUPED = false>
__global__ void __launch_bounds__(256, 2)
k_h2f_64x128_256t_smemA(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                        float oscale, float* __restrict__ C, float beta, const __grid_constant__ GroupProjDesc gd) {
    constexpr int BM = 64, BN = 128, BK = 32;
    constexpr int kTileA = BM * BK;  // 2048 halves (4 KB)
    constexpr int kTileB = BN * BK;  // 4096 halves (8 KB)
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 12288 halves (24 KB), 2 stages = 48 KB
    constexpr int MI = 2, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // 2 x 4 warps of 32 x 32

    int row_tile = blockIdx.y;
    if constexpr (GROUPED) {
        int idx = gd.used - 1;
        while (idx > 0 && row_tile < gd.m[idx].tile_start) --idx;
        const auto& e = gd.m[idx];
        row_tile -= e.tile_start;
        M = e.rows; N = e.cols; K = e.inner;
        A = e.a; B = e.b; C = e.c; sA = e.sA; oscale = e.oscale;
    }
    const int m0 = row_tile * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    // 256 threads: cr = tid >> 2 (0..63), cj = tid & 3 (0..3, 8 floats of A / 8 halves of B)
    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 64 < Np);
    const __half* bg0 = B + (int64_t)(bok0 ? n0 + cr : 0) * Kp + cj * 8;
    const __half* bg1 = B + (int64_t)(bok1 ? n0 + cr + 64 : 0) * Kp + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj);
    const unsigned swz1 = (unsigned)swz(cr + 64, cj);

    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int64_t po = p * planeB + k0;
            cp16(stage_b(st, p) + swz0, bg0 + po, bok0);
            cp16(stage_b(st, p) + swz1, bg1 + po, bok1);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto load_a_reg = [&](int kt, float4 (&ra)[2]) {
        const int k0 = kt * BK;
        const bool k_lo = !TAIL || (k0 + cj * 8 < K);
        const bool k_hi = !TAIL || (k0 + cj * 8 + 4 < K);
        ra[0] = (aok && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[1] = (aok && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto split_store_a = [&](int st, const float4 (&ra)[2]) {
        uint4 h0, l0;
        split2f(make_float2(ra[0].x, ra[0].y), sA, h0.x, l0.x);
        split2f(make_float2(ra[0].z, ra[0].w), sA, h0.y, l0.y);
        split2f(make_float2(ra[1].x, ra[1].y), sA, h0.z, l0.z);
        split2f(make_float2(ra[1].z, ra[1].w), sA, h0.w, l0.w);
        sts128(stage_a(st, 0) + swz0, h0);
        sts128(stage_a(st, 1) + swz0, l0);
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;

    float4 ra_next[2];
    issue_b(0);
    load_a_reg(0, ra_next);
    split_store_a(0, ra_next);

    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) {
            issue_b(kt + 1);
            load_a_reg(kt + 1, ra_next);
        }
        const int st = kt & 1;
        if (!TAIL || jn > 0) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned ah[MI][4], al[MI][4], bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                    ldsm4(stage_a(st, 0) + ao, ah[i]);
                    ldsm4(stage_a(st, 1) + ao, al[i]);
                }
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                    ldsm4(stage_b(st, 0) + bo, bh[jp]);
                    ldsm4(stage_b(st, 1) + bo, bl[jp]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) bc[jp][r] = hmul2u(bh[jp][r], kHB11);
                }
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int jp = j >> 1, jb = 2 * (j & 1);
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(d, ah[i], bh[jp][jb], bh[jp][jb + 1]);
                        jam4(d);
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah[i], bl[jp][jb], bl[jp][jb + 1]);
                        mma16816h(accX[i][j], al[i], bc[jp][jb], bc[jp][jb + 1]);
                    }
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                        acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                        acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                    }
                    accX[i][j][0] = accX[i][j][1] = 0u;
                }
        }
        if (kt + 1 < nk) split_store_a((kt + 1) & 1, ra_next);
    }

    const int g = lane >> 2, t = lane & 3;
    const int er = wm * 32 + g, ec = wn * 32 + 2 * t;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
}

// =============================================================================
// T3: 64x128, 128 threads (2x2 warps of 32x64, MI=2 NJ=8), 2 blk/SM, 48 KB SMEM, SMEM-split A
// =============================================================================
template <bool TAIL, bool GROUPED = false>
__global__ void __launch_bounds__(128, 2)
k_h2f_64x128_128t_smemA(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                        float oscale, float* __restrict__ C, float beta, const __grid_constant__ GroupProjDesc gd) {
    constexpr int BM = 64, BN = 128, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB, 2 stages = 48 KB
    constexpr int MI = 2, NJ = 8;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;  // 2 x 2 warps of 32 x 64

    int row_tile = blockIdx.y;
    if constexpr (GROUPED) {
        int idx = gd.used - 1;
        while (idx > 0 && row_tile < gd.m[idx].tile_start) --idx;
        const auto& e = gd.m[idx];
        row_tile -= e.tile_start;
        M = e.rows; N = e.cols; K = e.inner;
        A = e.a; B = e.b; C = e.c; sA = e.sA; oscale = e.oscale;
    }
    const int m0 = row_tile * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 64) / 8)) : NJ;

    const int cr = tid >> 2, cj = tid & 3;  // cr in 0..31, cj in 0..3
    const bool aok0 = m0 + cr < M, aok1 = m0 + cr + 32 < M;
    const float* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const float* ag1 = A + (int64_t)(aok1 ? m0 + cr + 32 : m0) * K + cj * 8;
    bool bok[4];
    const __half* bg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        bok[i] = !TAIL || (n0 + cr + 32 * i < Np);
        bg[i] = B + (int64_t)(bok[i] ? n0 + cr + 32 * i : 0) * Kp + cj * 8;
    }
    const unsigned swz_a0 = (unsigned)swz(cr, cj), swz_a1 = (unsigned)swz(cr + 32, cj);

    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int64_t po = p * planeB + k0;
#pragma unroll
            for (int i = 0; i < 4; ++i) cp16(stage_b(st, p) + swz(cr + 32 * i, cj), bg[i] + po, bok[i]);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto load_a_reg = [&](int kt, float4 (&ra)[4]) {
        const int k0 = kt * BK;
        const bool k_lo = !TAIL || (k0 + cj * 8 < K);
        const bool k_hi = !TAIL || (k0 + cj * 8 + 4 < K);
        ra[0] = (aok0 && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag0 + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[1] = (aok0 && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag0 + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[2] = (aok1 && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag1 + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[3] = (aok1 && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag1 + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto split_store_a = [&](int st, const float4 (&ra)[4]) {
        uint4 h0, l0, h1, l1;
        split2f(make_float2(ra[0].x, ra[0].y), sA, h0.x, l0.x);
        split2f(make_float2(ra[0].z, ra[0].w), sA, h0.y, l0.y);
        split2f(make_float2(ra[1].x, ra[1].y), sA, h0.z, l0.z);
        split2f(make_float2(ra[1].z, ra[1].w), sA, h0.w, l0.w);
        split2f(make_float2(ra[2].x, ra[2].y), sA, h1.x, l1.x);
        split2f(make_float2(ra[2].z, ra[2].w), sA, h1.y, l1.y);
        split2f(make_float2(ra[3].x, ra[3].y), sA, h1.z, l1.z);
        split2f(make_float2(ra[3].z, ra[3].w), sA, h1.w, l1.w);
        sts128(stage_a(st, 0) + swz_a0, h0);
        sts128(stage_a(st, 1) + swz_a0, l0);
        sts128(stage_a(st, 0) + swz_a1, h1);
        sts128(stage_a(st, 1) + swz_a1, l1);
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 64 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;

    float4 ra_next[4];
    issue_b(0);
    load_a_reg(0, ra_next);
    split_store_a(0, ra_next);

    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) {
            issue_b(kt + 1);
            load_a_reg(kt + 1, ra_next);
        }
        const int st = kt & 1;
        if (!TAIL || jn > 0) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned ah[MI][4], al[MI][4];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                    ldsm4(stage_a(st, 0) + ao, ah[i]);
                    ldsm4(stage_a(st, 1) + ao, al[i]);
                }
#pragma unroll
                for (int jp = 0; jp < NJ / 2; ++jp) {
                    unsigned bh[4], bl[4], bc[4];
                    const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                    ldsm4(stage_b(st, 0) + bo, bh);
                    ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                    for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHB11);
#pragma unroll
                    for (int i = 0; i < MI; ++i)
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int j = 2 * jp + k, jb = 2 * k;
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                            jam4(d);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                            mma16816h(accX[i][j], al[i], bc[jb], bc[jb + 1]);
                        }
                }
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                        acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                        acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                    }
                    accX[i][j][0] = accX[i][j][1] = 0u;
                }
        }
        if (kt + 1 < nk) split_store_a((kt + 1) & 1, ra_next);
    }

    const int g = lane >> 2, t = lane & 3;
    const int er = wm * 32 + g, ec = wn * 64 + 2 * t;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
}

// =============================================================================
// T4: 64x128, 128 threads (2x2 warps of 32x64), 2 blk/SM, 48 KB SMEM, cp.async FP32 A
// =============================================================================
template <bool TAIL, bool GROUPED = false>
__global__ void __launch_bounds__(128, 2)
k_h2f_64x128_128t_cpA(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                      float oscale, float* __restrict__ C, float beta, const __grid_constant__ GroupProjDesc gd) {
    constexpr int BM = 64, BN = 128, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB, 2 stages = 48 KB
    constexpr int MI = 2, NJ = 8;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;

    int row_tile = blockIdx.y;
    if constexpr (GROUPED) {
        int idx = gd.used - 1;
        while (idx > 0 && row_tile < gd.m[idx].tile_start) --idx;
        const auto& e = gd.m[idx];
        row_tile -= e.tile_start;
        M = e.rows; N = e.cols; K = e.inner;
        A = e.a; B = e.b; C = e.c; sA = e.sA; oscale = e.oscale;
    }
    const int m0 = row_tile * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 64) / 8)) : NJ;

    const int fr = tid >> 3, fj = tid & 7;  // fr in 0..15, fj in 0..7
    const int cr = tid >> 2, cj = tid & 3;  // cr in 0..31, cj in 0..3
    bool bok[4];
    const __half* bg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        bok[i] = !TAIL || (n0 + cr + 32 * i < Np);
        bg[i] = B + (int64_t)(bok[i] ? n0 + cr + 32 * i : 0) * Kp + cj * 8;
    }
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = fr + 16 * i;
            const bool rok = m0 + r < M, kok = !TAIL || k0 + 4 * fj < K;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4), A + (int64_t)(rok ? m0 + r : m0) * K + (kok ? k0 + 4 * fj : 0),
                 rok && kok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                cp16(stage_b(st, p) + swz(cr + 32 * i, cj), bg[i] + p * planeB + k0, bok[i]);
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 64 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if (TAIL && jn == 0) continue;
        const int st = kt & 1;
        const unsigned char* sa = hsm + st * kStage * 2 + (wm * 32 + g) * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1);
            const int o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            unsigned ah[MI][4], al[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned char* s = sa + 16 * i * 128;
                split2f(*reinterpret_cast<const float2*>(s + o0), sA, ah[i][0], al[i][0]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sA, ah[i][1], al[i][1]);
                split2f(*reinterpret_cast<const float2*>(s + o1), sA, ah[i][2], al[i][2]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sA, ah[i][3], al[i][3]);
            }
#pragma unroll
            for (int jp = 0; jp < NJ / 2; ++jp) {
                unsigned bh[4], bl[4], bc[4];
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh);
                ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHB11);
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                        jam4(d);
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                        mma16816h(accX[i][j], al[i], bc[jb], bc[jb + 1]);
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * 32 + g, ec = wn * 64 + 2 * t;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
}

// =============================================================================
// T5: 128x128, 256 threads (2x4 warps of 64x32), 1 blk/SM, 64 KB SMEM, SMEM-split A
// =============================================================================
template <bool TAIL, bool GROUPED = false>
__global__ void __launch_bounds__(256, 1)
k_h2f_128x128_256t_smemA(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                         float oscale, float* __restrict__ C, float beta, const __grid_constant__ GroupProjDesc gd) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 32 KB, 2 stages = 64 KB
    constexpr int MI = 4, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // 2 x 4 warps of 64 x 32

    int row_tile = blockIdx.y;
    if constexpr (GROUPED) {
        int idx = gd.used - 1;
        while (idx > 0 && row_tile < gd.m[idx].tile_start) --idx;
        const auto& e = gd.m[idx];
        row_tile -= e.tile_start;
        M = e.rows; N = e.cols; K = e.inner;
        A = e.a; B = e.b; C = e.c; sA = e.sA; oscale = e.oscale;
    }
    const int m0 = row_tile * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = m0 + cr < M, aok1 = m0 + cr + 64 < M;
    const float* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const float* ag1 = A + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K + cj * 8;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 64 < Np);
    const __half* bg0 = B + (int64_t)(bok0 ? n0 + cr : 0) * Kp + cj * 8;
    const __half* bg1 = B + (int64_t)(bok1 ? n0 + cr + 64 : 0) * Kp + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);

    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int64_t po = p * planeB + k0;
            cp16(stage_b(st, p) + swz0, bg0 + po, bok0);
            cp16(stage_b(st, p) + swz1, bg1 + po, bok1);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto load_a_reg = [&](int kt, float4 (&ra)[4]) {
        const int k0 = kt * BK;
        const bool k_lo = !TAIL || (k0 + cj * 8 < K);
        const bool k_hi = !TAIL || (k0 + cj * 8 + 4 < K);
        ra[0] = (aok0 && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag0 + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[1] = (aok0 && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag0 + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[2] = (aok1 && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag1 + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[3] = (aok1 && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag1 + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto split_store_a = [&](int st, const float4 (&ra)[4]) {
        uint4 h0, l0, h1, l1;
        split2f(make_float2(ra[0].x, ra[0].y), sA, h0.x, l0.x);
        split2f(make_float2(ra[0].z, ra[0].w), sA, h0.y, l0.y);
        split2f(make_float2(ra[1].x, ra[1].y), sA, h0.z, l0.z);
        split2f(make_float2(ra[1].z, ra[1].w), sA, h0.w, l0.w);
        split2f(make_float2(ra[2].x, ra[2].y), sA, h1.x, l1.x);
        split2f(make_float2(ra[2].z, ra[2].w), sA, h1.y, l1.y);
        split2f(make_float2(ra[3].x, ra[3].y), sA, h1.z, l1.z);
        split2f(make_float2(ra[3].z, ra[3].w), sA, h1.w, l1.w);
        sts128(stage_a(st, 0) + swz0, h0);
        sts128(stage_a(st, 1) + swz0, l0);
        sts128(stage_a(st, 0) + swz1, h1);
        sts128(stage_a(st, 1) + swz1, l1);
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 64 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;

    float4 ra_next[4];
    issue_b(0);
    load_a_reg(0, ra_next);
    split_store_a(0, ra_next);

    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) {
            issue_b(kt + 1);
            load_a_reg(kt + 1, ra_next);
        }
        const int st = kt & 1;
        if (!TAIL || jn > 0) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                    ldsm4(stage_b(st, 0) + bo, bh[jp]);
                    ldsm4(stage_b(st, 1) + bo, bl[jp]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) bc[jp][r] = hmul2u(bh[jp][r], kHB11);
                }
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    unsigned ah[4], al[4];
                    const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                    ldsm4(stage_a(st, 0) + ao, ah);
                    ldsm4(stage_a(st, 1) + ao, al);
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int jp = j >> 1, jb = 2 * (j & 1);
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(d, ah, bh[jp][jb], bh[jp][jb + 1]);
                        jam4(d);
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah, bl[jp][jb], bl[jp][jb + 1]);
                        mma16816h(accX[i][j], al, bc[jp][jb], bc[jp][jb + 1]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                        acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                        acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                    }
                    accX[i][j][0] = accX[i][j][1] = 0u;
                }
        }
        if (kt + 1 < nk) split_store_a((kt + 1) & 1, ra_next);
    }

    const int g = lane >> 2, t = lane & 3;
    const int er = wm * 64 + g, ec = wn * 32 + 2 * t;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
}

// =============================================================================
// T6: 128x128, 256 threads (4x2 warps of 32x64), 1 blk/SM, 64 KB SMEM, cp.async FP32 A
// =============================================================================
template <bool TAIL, bool GROUPED = false>
__global__ void __launch_bounds__(256, 1)
k_h2f_128x128_256t_cpA(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                       float oscale, float* __restrict__ C, float beta, const __grid_constant__ GroupProjDesc gd) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 32 KB, 2 stages = 64 KB
    constexpr int MI = 2, NJ = 8;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;  // 4 x 2 warps of 32 x 64

    int row_tile = blockIdx.y;
    if constexpr (GROUPED) {
        int idx = gd.used - 1;
        while (idx > 0 && row_tile < gd.m[idx].tile_start) --idx;
        const auto& e = gd.m[idx];
        row_tile -= e.tile_start;
        M = e.rows; N = e.cols; K = e.inner;
        A = e.a; B = e.b; C = e.c; sA = e.sA; oscale = e.oscale;
    }
    const int m0 = row_tile * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 64) / 8)) : NJ;

    const int fr = tid >> 3, fj = tid & 7;  // fr in 0..31, fj in 0..7
    const int cr = tid >> 2, cj = tid & 3;  // cr in 0..63, cj in 0..3
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 64 < Np);
    const __half* bg0 = B + (int64_t)(bok0 ? n0 + cr : 0) * Kp + cj * 8;
    const __half* bg1 = B + (int64_t)(bok1 ? n0 + cr + 64 : 0) * Kp + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = fr + 32 * i;
            const bool rok = m0 + r < M, kok = !TAIL || k0 + 4 * fj < K;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4), A + (int64_t)(rok ? m0 + r : m0) * K + (kok ? k0 + 4 * fj : 0),
                 rok && kok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int64_t po = p * planeB + k0;
            cp16(stage_b(st, p) + swz0, bg0 + po, bok0);
            cp16(stage_b(st, p) + swz1, bg1 + po, bok1);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 64 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if (TAIL && jn == 0) continue;
        const int st = kt & 1;
        const unsigned char* sa = hsm + st * kStage * 2 + (wm * 32 + g) * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1);
            const int o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            unsigned ah[MI][4], al[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned char* s = sa + 16 * i * 128;
                split2f(*reinterpret_cast<const float2*>(s + o0), sA, ah[i][0], al[i][0]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sA, ah[i][1], al[i][1]);
                split2f(*reinterpret_cast<const float2*>(s + o1), sA, ah[i][2], al[i][2]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sA, ah[i][3], al[i][3]);
            }
#pragma unroll
            for (int jp = 0; jp < NJ / 2; ++jp) {
                unsigned bh[4], bl[4], bc[4];
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh);
                ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHB11);
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                        jam4(d);
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                        mma16816h(accX[i][j], al[i], bc[jb], bc[jb + 1]);
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * 32 + g, ec = wn * 64 + 2 * t;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
}

// =============================================================================
// T7: 64x64, 128 threads (2x2 warps of 32x32), 3 blk/SM (12 warps/SM), 32 KB SMEM, cp.async FP32 A
// =============================================================================
template <bool TAIL, bool GROUPED = false>
__global__ void __launch_bounds__(128, 3)
k_h2f_64x64_128t_cpA(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                     float oscale, float* __restrict__ C, float beta, const __grid_constant__ GroupProjDesc gd) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 16 KB, 2 stages = 32 KB
    constexpr int MI = 2, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;

    int row_tile = blockIdx.y;
    if constexpr (GROUPED) {
        int idx = gd.used - 1;
        while (idx > 0 && row_tile < gd.m[idx].tile_start) --idx;
        const auto& e = gd.m[idx];
        row_tile -= e.tile_start;
        M = e.rows; N = e.cols; K = e.inner;
        A = e.a; B = e.b; C = e.c; sA = e.sA; oscale = e.oscale;
    }
    const int m0 = row_tile * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + BN - 1) / BN * BN : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int fr = tid >> 3, fj = tid & 7;
    const int cr = tid >> 2, cj = tid & 3;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 32 < Np);
    const __half* bg = B + (int64_t)(n0 + cr) * Kp + cj * 8;
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = fr + 16 * i;
            const bool rok = m0 + r < M, kok = !TAIL || k0 + 4 * fj < K;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4), A + (int64_t)(rok ? m0 + r : m0) * K + (kok ? k0 + 4 * fj : 0),
                 rok && kok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_b(st, p) + swz(cr, cj), bg + p * planeB + k0, bok0);
            cp16(stage_b(st, p) + swz(cr + 32, cj), bg + p * planeB + (int64_t)32 * Kp + k0, bok1);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if (TAIL && jn == 0) continue;
        const int st = kt & 1;
        const unsigned char* sa = hsm + st * kStage * 2 + (wm * 32 + g) * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1);
            const int o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            unsigned bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh[jp]);
                ldsm4(stage_b(st, 1) + bo, bl[jp]);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[jp][r] = hmul2u(bh[jp][r], kHB11);
            }
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4], al[4];
                const unsigned char* s = sa + 16 * i * 128;
                split2f(*reinterpret_cast<const float2*>(s + o0), sA, ah[0], al[0]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sA, ah[1], al[1]);
                split2f(*reinterpret_cast<const float2*>(s + o1), sA, ah[2], al[2]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sA, ah[3], al[3]);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816(d, ah, bh[jp][jb], bh[jp][jb + 1]);
                    jam4(d);
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                    mma16816h(accX[i][j], ah, bl[jp][jb], bl[jp][jb + 1]);
                    mma16816h(accX[i][j], al, bc[jp][jb], bc[jp][jb + 1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * 32 + g, ec = wn * 32 + 2 * t;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
}

// =============================================================================
// T8: 64x64, 128 threads (2x2 warps of 32x32), 3 blk/SM, 32 KB SMEM, SMEM-split A
// =============================================================================
template <bool TAIL, bool GROUPED = false>
__global__ void __launch_bounds__(128, 3)
k_h2f_64x64_128t_smemA(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                       float oscale, float* __restrict__ C, float beta, const __grid_constant__ GroupProjDesc gd) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 16 KB, 2 stages = 32 KB
    constexpr int MI = 2, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;

    int row_tile = blockIdx.y;
    if constexpr (GROUPED) {
        int idx = gd.used - 1;
        while (idx > 0 && row_tile < gd.m[idx].tile_start) --idx;
        const auto& e = gd.m[idx];
        row_tile -= e.tile_start;
        M = e.rows; N = e.cols; K = e.inner;
        A = e.a; B = e.b; C = e.c; sA = e.sA; oscale = e.oscale;
    }
    const int m0 = row_tile * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + BN - 1) / BN * BN : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = m0 + cr < M, aok1 = m0 + cr + 32 < M;
    const float* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const float* ag1 = A + (int64_t)(aok1 ? m0 + cr + 32 : m0) * K + cj * 8;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 32 < Np);
    const __half* bg = B + (int64_t)(n0 + cr) * Kp + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 32, cj);

    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_b(st, p) + swz0, bg + p * planeB + k0, bok0);
            cp16(stage_b(st, p) + swz1, bg + p * planeB + (int64_t)32 * Kp + k0, bok1);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto load_a_reg = [&](int kt, float4 (&ra)[4]) {
        const int k0 = kt * BK;
        const bool k_lo = !TAIL || (k0 + cj * 8 < K);
        const bool k_hi = !TAIL || (k0 + cj * 8 + 4 < K);
        ra[0] = (aok0 && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag0 + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[1] = (aok0 && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag0 + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[2] = (aok1 && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag1 + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[3] = (aok1 && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag1 + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto split_store_a = [&](int st, const float4 (&ra)[4]) {
        uint4 h0, l0, h1, l1;
        split2f(make_float2(ra[0].x, ra[0].y), sA, h0.x, l0.x);
        split2f(make_float2(ra[0].z, ra[0].w), sA, h0.y, l0.y);
        split2f(make_float2(ra[1].x, ra[1].y), sA, h0.z, l0.z);
        split2f(make_float2(ra[1].z, ra[1].w), sA, h0.w, l0.w);
        split2f(make_float2(ra[2].x, ra[2].y), sA, h1.x, l1.x);
        split2f(make_float2(ra[2].z, ra[2].w), sA, h1.y, l1.y);
        split2f(make_float2(ra[3].x, ra[3].y), sA, h1.z, l1.z);
        split2f(make_float2(ra[3].z, ra[3].w), sA, h1.w, l1.w);
        sts128(stage_a(st, 0) + swz0, h0);
        sts128(stage_a(st, 1) + swz0, l0);
        sts128(stage_a(st, 0) + swz1, h1);
        sts128(stage_a(st, 1) + swz1, l1);
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;

    float4 ra_next[4];
    issue_b(0);
    load_a_reg(0, ra_next);
    split_store_a(0, ra_next);

    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) {
            issue_b(kt + 1);
            load_a_reg(kt + 1, ra_next);
        }
        const int st = kt & 1;
        if (!TAIL || jn > 0) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned ah[MI][4], al[MI][4], bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                    ldsm4(stage_a(st, 0) + ao, ah[i]);
                    ldsm4(stage_a(st, 1) + ao, al[i]);
                }
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                    ldsm4(stage_b(st, 0) + bo, bh[jp]);
                    ldsm4(stage_b(st, 1) + bo, bl[jp]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) bc[jp][r] = hmul2u(bh[jp][r], kHB11);
                }
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int jp = j >> 1, jb = 2 * (j & 1);
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(d, ah[i], bh[jp][jb], bh[jp][jb + 1]);
                        jam4(d);
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah[i], bl[jp][jb], bl[jp][jb + 1]);
                        mma16816h(accX[i][j], al[i], bc[jp][jb], bc[jp][jb + 1]);
                    }
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                        acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                        acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                    }
                    accX[i][j][0] = accX[i][j][1] = 0u;
                }
        }
        if (kt + 1 < nk) split_store_a((kt + 1) & 1, ra_next);
    }

    const int g = lane >> 2, t = lane & 3;
    const int er = wm * 32 + g, ec = wn * 32 + 2 * t;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
}

// =============================================================================
// T9: 32x64, 64 threads (1x2 warps of 32x32), 4 blk/SM, 24 KB SMEM, cp.async FP32 A
// =============================================================================
template <bool TAIL>
__global__ void __launch_bounds__(64, 4)
k_h2f_32x64_64t_cpA(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                    float oscale, float* __restrict__ C, float beta) {
    constexpr int BM = 32, BN = 64, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 12 KB, 2 stages = 24 KB
    constexpr int MI = 2, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + BN - 1) / BN * BN : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int fr = tid >> 3, fj = tid & 7;  // fr in 0..7
    const int cr = tid >> 2, cj = tid & 3;  // cr in 0..15
    const __half* bg = B + (int64_t)(n0 + cr) * Kp + cj * 8;
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = fr + 8 * i;
            const bool rok = m0 + r < M, kok = !TAIL || k0 + 4 * fj < K;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4), A + (int64_t)(rok ? m0 + r : m0) * K + (kok ? k0 + 4 * fj : 0),
                 rok && kok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                cp16(stage_b(st, p) + swz(cr + 16 * i, cj), bg + p * planeB + (int64_t)16 * i * Kp + k0,
                     !TAIL || (n0 + cr + 16 * i < Np));
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if (TAIL && jn == 0) continue;
        const int st = kt & 1;
        const unsigned char* sa = hsm + st * kStage * 2 + g * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1);
            const int o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            unsigned bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh[jp]);
                ldsm4(stage_b(st, 1) + bo, bl[jp]);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[jp][r] = hmul2u(bh[jp][r], kHB11);
            }
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4], al[4];
                const unsigned char* s = sa + 16 * i * 128;
                split2f(*reinterpret_cast<const float2*>(s + o0), sA, ah[0], al[0]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sA, ah[1], al[1]);
                split2f(*reinterpret_cast<const float2*>(s + o1), sA, ah[2], al[2]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sA, ah[3], al[3]);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816(d, ah, bh[jp][jb], bh[jp][jb + 1]);
                    jam4(d);
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                    mma16816h(accX[i][j], ah, bl[jp][jb], bl[jp][jb + 1]);
                    mma16816h(accX[i][j], al, bc[jp][jb], bc[jp][jb + 1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = g, ec = wn * 32 + 2 * t;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= jn) continue;
                float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                if (TAIL && beta != 0.0f) {
                    const float2 cv = *o;
                    v.x = fmaf(beta, cv.x, v.x);
                    v.y = fmaf(beta, cv.y, v.y);
                }
                *o = v;
            }
        }
}

// =============================================================================
// 128-column Gate Backward Epilogue (exact match to gate_epilogue.cuh for BN=128)
// =============================================================================
template <int DEG, int SROW, int NGRP>
__device__ __forceinline__ void gate_bwd_tile_128(float* sC, const float* sS, const int* sQ, int a0, int na, int n0,
                                                  int tid, const loup::GateArgs& g) {
    const int N = g.C;
    const int cl = tid & 127, grp = tid >> 7, c = n0 + cl;
    constexpr int B = DEG == 1 ? 8 : (DEG == 3 ? 2 : 1);
    constexpr int l = DEG / 2;
    for (int ai0 = grp; ai0 < na; ai0 += NGRP * B) {
        float l0[B], r0[B], li[B][DEG], rl[B][DEG];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            const int ai = ai0 + NGRP * j;
            const bool ok = ai < na;
            const int aj = ok ? ai : 0;
            const int64_t ro = (int64_t)(a0 + aj) * 4 * N + l * N + c;
            l0[j] = ok ? g.lin0[ro] : 0.0f;
            r0[j] = ok && g.res0 ? g.res0[(int64_t)sQ[aj] * 4 * N + l * N + c] : 0.0f;
            if constexpr (DEG > 1) {
#pragma unroll
                for (int m = 0; m < DEG; ++m) {
                    const int64_t idx = ((int64_t)(a0 + aj) * DEG + m) * N + c;
                    li[j][m] = ok ? g.lin_l[idx] : 0.0f;
                    rl[j][m] = ok && !g.vform && g.res_l ? g.res_l[idx] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < B; ++j) {
            const int ai = ai0 + NGRP * j;
            if (ai >= na) break;
            const int a = a0 + ai;
            const float s = sS[ai];
            const int64_t ro = (int64_t)a * 4 * N + l * N + c;
            float* go = sC + ai * DEG * SROW + cl;
            float part = 0.0f, partq = 0.0f;
            if constexpr (DEG == 1) {
                const float p = l0[j] * s + r0[j];
                const float sg = 1.0f / (1.0f + expf(-p));
                const float d = go[0] * g.cs * (sg * (1.0f + p * (1.0f - sg)));
                if (g.dp0) g.dp0[ro] = d;
                g.dl0[ro] = d * s;
                part = fmaf(d, l0[j], part);
            } else {
                const float gp = l0[j] * s + r0[j];
                const float sg = 1.0f / (1.0f + expf(-gp));
                const float gt = g.cg * sg;
                float dgp;
                if (g.vform) {
#pragma unroll
                    for (int m = 0; m < DEG; ++m) {
                        const int64_t idx = ((int64_t)a * DEG + m) * N + c;
                        const float o = go[m * SROW];
                        partq = fmaf(o, li[j][m], partq);
                        g.dl_l[idx] = o * gt * s;
                    }
                    dgp = (1.0f - sg) * partq;
                } else {
                    float dg = 0.0f;
#pragma unroll
                    for (int m = 0; m < DEG; ++m) {
                        const int64_t idx = ((int64_t)a * DEG + m) * N + c;
                        const float p = li[j][m] * s + rl[j][m];
                        const float o = go[m * SROW];
                        dg = fmaf(o, p, dg);
                        const float d = o * gt;
                        if (g.dp_l) g.dp_l[idx] = d;
                        g.dl_l[idx] = d * s;
                        part = fmaf(d, li[j][m], part);
                    }
                    dgp = dg * g.cg * sg * (1.0f - sg);
                }
                if (g.dp0) g.dp0[ro] = dgp;
                g.dl0[ro] = dgp * s;
                part = fmaf(dgp, l0[j], part);
                go[SROW] = partq;
            }
            go[0] = part;
        }
    }
}

template <int DEG, int SROW>
__device__ __forceinline__ void gate_bwd_tile_dD_128(const float* sC, const float* sS, int a0, int na, int tid,
                                                     const loup::GateArgs& g) {
    if (tid >= na) return;
    const float* row = sC + tid * DEG * SROW;
    const bool vq = DEG > 1 && g.vform;
    float p = 0.0f, q = 0.0f;
#pragma unroll
    for (int k = 0; k < 128; k += 4) {
        const int kk = (k + 4 * (tid >> 2)) & 127;
        const float4 v = *reinterpret_cast<const float4*>(row + kk);
        p += (v.x + v.y) + (v.z + v.w);
        if (vq) {
            const float4 w = *reinterpret_cast<const float4*>(row + SROW + kk);
            q += (w.x + w.y) + (w.z + w.w);
        }
    }
    const float s = sS[tid];
    atomicAdd(g.dD + a0 + tid, -g.beta * s * s * p - g.beta * s * q);
}

// =============================================================================
// W0: Stock hgemm2_kernel (128x64, 128t, 2 blk/SM, 48 KB SMEM, RV=0)
// =============================================================================
template <int DEG>
__global__ void __launch_bounds__(128, 2)
k_w2t_stock_128x64(int M, int N, int K, const __half* __restrict__ A, const __half* __restrict__ B, float oscale,
                   float* __restrict__ C, loup::GateArgs g) {
    constexpr int BM = 128, BN = 64, BK = 32, SROW = 72;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;
    constexpr int MT = DEG ? BM / DEG * DEG : BM;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * MT, n0 = blockIdx.x * BN;
    const int64_t planeA = (int64_t)M * K, planeB = (int64_t)N * K;

    const int cr = tid >> 2, cj = tid & 3;
    const __half* ag[4];
    bool aok[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + cr + 32 * i;
        aok[i] = r < M;
        ag[i] = A + (int64_t)(aok[i] ? r : m0) * K + cj * 8;
    }
    const __half* bg = B + (int64_t)(n0 + cr) * K + cj * 8;
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int i = 0; i < 4; ++i) cp16(stage_a(st, p) + swz(cr + 32 * i, cj), ag[i] + p * planeA + k0, aok[i]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
                cp16(stage_b(st, p) + swz(cr + 32 * i, cj), bg + p * planeB + (int64_t)32 * i * K + k0, true);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[4][4][4], accP[4][4][4];
    unsigned accX[4][4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = accP[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 64 + (lane & 15), a_kc = lane >> 4;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if constexpr (DEG > 0) {
            if (kt == (nk > 4 ? nk - 4 : 0)) {
                constexpr int l = DEG / 2;
                const int a0 = m0 / DEG, na = min(MT / DEG, g.natoms - a0), rows = min(MT, M - m0);
                if (DEG > 1)
                    for (int li = tid; li < 2 * rows; li += 128) {
                        const int64_t off = (int64_t)(m0 + (li >> 1)) * N + n0 + 32 * (li & 1);
                        if (g.lin_l) prefetch_l2(g.lin_l + off);
                        if (g.res_l) prefetch_l2(g.res_l + off);
                    }
                for (int li = tid; li < 2 * na; li += 128) {
                    const int64_t off = (int64_t)(a0 + (li >> 1)) * 4 * N + l * N + n0 + 32 * (li & 1);
                    prefetch_l2(g.lin0 + off);
                    if (g.res0 && !g.res0_sp) prefetch_l2(g.res0 + off);
                }
            }
        }
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                ldsm4(stage_b(st, 0) + swz(b_row + 16 * j, 2 * kk + b_kc), bh[j]);
                ldsm4(stage_b(st, 1) + swz(b_row + 16 * j, 2 * kk + b_kc), bl[j]);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[j][r] = hmul2u(bh[j][r], kHCScale2);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned ah[4], al[4];
                ldsm4(stage_a(st, 0) + swz(a_row + 16 * i, 2 * kk + a_kc), ah);
                ldsm4(stage_a(st, 1) + swz(a_row + 16 * i, 2 * kk + a_kc), al);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    mma16816(accP[i][j], ah, bh[jp][jb], bh[jp][jb + 1]);
                    jam4(accP[i][j]);
                    mma16816h(accX[i][j], ah, bl[jp][jb], bl[jp][jb + 1]);
                    mma16816h(accX[i][j], al, bc[jp][jb], bc[jp][jb + 1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] += fmaf(x.x, (float)(1 << (kHC - 11)), accP[i][j][2 * h]);
                    acc[i][j][2 * h + 1] += fmaf(x.y, (float)(1 << (kHC - 11)), accP[i][j][2 * h + 1]);
                    accP[i][j][2 * h] = accP[i][j][2 * h + 1] = 0.0f;
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * 64 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    if constexpr (DEG == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + er + 16 * i + 8 * h;
                if (r >= M) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
            }
    } else {
        constexpr int APT = BM / DEG;
        float* sC = reinterpret_cast<float*>(hsm);
        float* sS = sC + BM * SROW;
        int* sQ = reinterpret_cast<int*>(sS + BM);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    *reinterpret_cast<float2*>(sC + (er + 16 * i + 8 * h) * SROW + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
        const int a0 = m0 / DEG, na = min(APT, g.natoms - a0);
        if (tid < na) {
            const int a = a0 + tid;
            sS[tid] = 1.0f / (g.D[a] * g.beta + g.alpha);
            sQ[tid] = g.res0_sp ? g.res0_sp[a] : a;
        }
        __syncthreads();
        loup::gate_bwd_tile<DEG, SROW, 2, false>(sC, sS, sQ, a0, na, n0, tid, g);
        __syncthreads();
        if (tid < na) {
            float p = 0.0f, q = 0.0f;
            loup::gate_bwd_tile_sum<DEG, SROW>(sC, tid, g, p, q);
            const float s = sS[tid];
            atomicAdd(g.dD + a0 + tid, -g.beta * s * s * p - g.beta * s * q);
        }
    }
}

// =============================================================================
// W1: 64x128, 256 threads (2x4 warps of 32x32), 2 blk/SM (16 warps/SM!), 48 KB SMEM, RV=1
// =============================================================================
template <int DEG>
__global__ void __launch_bounds__(256, 2)
k_w2t_64x128_256t(int M, int N, int K, const __half* __restrict__ A, const __half* __restrict__ B, float oscale,
                  float* __restrict__ C, loup::GateArgs g) {
    constexpr int BM = 64, BN = 128, BK = 32, SROW = 136;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB, 2 stages = 48 KB
    constexpr int MT = DEG ? BM / DEG * DEG : BM;
    constexpr int MI = 2, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * MT, n0 = blockIdx.x * BN;
    const int64_t planeA = (int64_t)M * K, planeB = (int64_t)N * K;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = (cr < MT) && (m0 + cr < M);
    const __half* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_a(st, p) + swz0, ag + p * planeA + k0, aok);
            cp16(stage_b(st, p) + swz0, bg0 + p * planeB + k0, true);
            cp16(stage_b(st, p) + swz1, bg1 + p * planeB + k0, true);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if constexpr (DEG > 0) {
            if (kt == (nk > 4 ? nk - 4 : 0)) {
                constexpr int l = DEG / 2;
                const int a0 = m0 / DEG, na = min(MT / DEG, g.natoms - a0), rows = min(MT, M - m0);
                if (DEG > 1)
                    for (int li = tid; li < 4 * rows; li += 256) {
                        const int64_t off = (int64_t)(m0 + (li >> 2)) * N + n0 + 32 * (li & 3);
                        if (g.lin_l) prefetch_l2(g.lin_l + off);
                        if (g.res_l) prefetch_l2(g.res_l + off);
                    }
                for (int li = tid; li < 4 * na; li += 256) {
                    const int64_t off = (int64_t)(a0 + (li >> 2)) * 4 * N + l * N + n0 + 32 * (li & 3);
                    prefetch_l2(g.lin0 + off);
                    if (g.res0 && !g.res0_sp) prefetch_l2(g.res0 + off);
                }
            }
        }
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned ah[MI][4], al[MI][4], bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                ldsm4(stage_a(st, 0) + ao, ah[i]);
                ldsm4(stage_a(st, 1) + ao, al[i]);
            }
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh[jp]);
                ldsm4(stage_b(st, 1) + bo, bl[jp]);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[jp][r] = hmul2u(bh[jp][r], kHCScale2);
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816(d, ah[i], bh[jp][jb], bh[jp][jb + 1]);
                    jam4(d);
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                    mma16816h(accX[i][j], ah[i], bl[jp][jb], bl[jp][jb + 1]);
                    mma16816h(accX[i][j], al[i], bc[jp][jb], bc[jp][jb + 1]);
                }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    if constexpr (DEG == 0) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + er + 16 * i + 8 * h;
                if (r >= M) continue;
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
            }
    } else {
        constexpr int APT = BM / DEG;
        float* sC = reinterpret_cast<float*>(hsm);
        float* sS = sC + BM * SROW;
        int* sQ = reinterpret_cast<int*>(sS + BM);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    *reinterpret_cast<float2*>(sC + (er + 16 * i + 8 * h) * SROW + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
        const int a0 = m0 / DEG, na = min(APT, g.natoms - a0);
        if (tid < na) {
            const int a = a0 + tid;
            sS[tid] = 1.0f / (g.D[a] * g.beta + g.alpha);
            sQ[tid] = g.res0_sp ? g.res0_sp[a] : a;
        }
        __syncthreads();
        gate_bwd_tile_128<DEG, SROW, 2>(sC, sS, sQ, a0, na, n0, tid, g);
        __syncthreads();
        gate_bwd_tile_dD_128<DEG, SROW>(sC, sS, a0, na, tid, g);
    }
}

// =============================================================================
// W2: 64x128, 128 threads (2x2 warps of 32x64), 2 blk/SM, 48 KB SMEM, RV=1
// =============================================================================
template <int DEG>
__global__ void __launch_bounds__(128, 2)
k_w2t_64x128_128t(int M, int N, int K, const __half* __restrict__ A, const __half* __restrict__ B, float oscale,
                  float* __restrict__ C, loup::GateArgs g) {
    constexpr int BM = 64, BN = 128, BK = 32, SROW = 136;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB, 2 stages = 48 KB
    constexpr int MT = DEG ? BM / DEG * DEG : BM;
    constexpr int MI = 2, NJ = 8;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * MT, n0 = blockIdx.x * BN;
    const int64_t planeA = (int64_t)M * K, planeB = (int64_t)N * K;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = (cr < MT) && (m0 + cr < M);
    const bool aok1 = (cr + 32 < MT) && (m0 + cr + 32 < M);
    const __half* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const __half* ag1 = A + (int64_t)(aok1 ? m0 + cr + 32 : m0) * K + cj * 8;
    const __half* bg = B + (int64_t)(n0 + cr) * K + cj * 8;
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_a(st, p) + swz(cr, cj), ag0 + p * planeA + k0, aok0);
            cp16(stage_a(st, p) + swz(cr + 32, cj), ag1 + p * planeA + k0, aok1);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                cp16(stage_b(st, p) + swz(cr + 32 * i, cj), bg + p * planeB + (int64_t)32 * i * K + k0, true);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 64 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if constexpr (DEG > 0) {
            if (kt == (nk > 4 ? nk - 4 : 0)) {
                constexpr int l = DEG / 2;
                const int a0 = m0 / DEG, na = min(MT / DEG, g.natoms - a0), rows = min(MT, M - m0);
                if (DEG > 1)
                    for (int li = tid; li < 4 * rows; li += 128) {
                        const int64_t off = (int64_t)(m0 + (li >> 2)) * N + n0 + 32 * (li & 3);
                        if (g.lin_l) prefetch_l2(g.lin_l + off);
                        if (g.res_l) prefetch_l2(g.res_l + off);
                    }
                for (int li = tid; li < 4 * na; li += 128) {
                    const int64_t off = (int64_t)(a0 + (li >> 2)) * 4 * N + l * N + n0 + 32 * (li & 3);
                    prefetch_l2(g.lin0 + off);
                    if (g.res0 && !g.res0_sp) prefetch_l2(g.res0 + off);
                }
            }
        }
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned ah[MI][4], al[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                ldsm4(stage_a(st, 0) + ao, ah[i]);
                ldsm4(stage_a(st, 1) + ao, al[i]);
            }
#pragma unroll
            for (int jp = 0; jp < NJ / 2; ++jp) {
                unsigned bh[4], bl[4], bc[4];
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh);
                ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHCScale2);
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                        jam4(d);
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                        mma16816h(accX[i][j], al[i], bc[jb], bc[jb + 1]);
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * 32 + (lane >> 2), ec = wn * 64 + 2 * (lane & 3);
    if constexpr (DEG == 0) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + er + 16 * i + 8 * h;
                if (r >= M) continue;
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
            }
    } else {
        constexpr int APT = BM / DEG;
        float* sC = reinterpret_cast<float*>(hsm);
        float* sS = sC + BM * SROW;
        int* sQ = reinterpret_cast<int*>(sS + BM);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    *reinterpret_cast<float2*>(sC + (er + 16 * i + 8 * h) * SROW + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
        const int a0 = m0 / DEG, na = min(APT, g.natoms - a0);
        if (tid < na) {
            const int a = a0 + tid;
            sS[tid] = 1.0f / (g.D[a] * g.beta + g.alpha);
            sQ[tid] = g.res0_sp ? g.res0_sp[a] : a;
        }
        __syncthreads();
        gate_bwd_tile_128<DEG, SROW, 1>(sC, sS, sQ, a0, na, n0, tid, g);
        __syncthreads();
        gate_bwd_tile_dD_128<DEG, SROW>(sC, sS, a0, na, tid, g);
    }
}

// =============================================================================
// W3: 128x128, 256 threads (2x4 warps of 64x32), 1 blk/SM, 70.7 KB SMEM, RV=1
// =============================================================================
template <int DEG>
__global__ void __launch_bounds__(256, 1)
k_w2t_128x128_256t(int M, int N, int K, const __half* __restrict__ A, const __half* __restrict__ B, float oscale,
                   float* __restrict__ C, loup::GateArgs g) {
    constexpr int BM = 128, BN = 128, BK = 32, SROW = 136;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 32 KB, 2 stages = 64 KB
    constexpr int MT = DEG ? BM / DEG * DEG : BM;
    constexpr int MI = 4, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * MT, n0 = blockIdx.x * BN;
    const int64_t planeA = (int64_t)M * K, planeB = (int64_t)N * K;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = (cr < MT) && (m0 + cr < M);
    const bool aok1 = (cr + 64 < MT) && (m0 + cr + 64 < M);
    const __half* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const __half* ag1 = A + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_a(st, p) + swz0, ag0 + p * planeA + k0, aok0);
            cp16(stage_a(st, p) + swz1, ag1 + p * planeA + k0, aok1);
            cp16(stage_b(st, p) + swz0, bg0 + p * planeB + k0, true);
            cp16(stage_b(st, p) + swz1, bg1 + p * planeB + k0, true);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 64 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if constexpr (DEG > 0) {
            if (kt == (nk > 4 ? nk - 4 : 0)) {
                constexpr int l = DEG / 2;
                const int a0 = m0 / DEG, na = min(MT / DEG, g.natoms - a0), rows = min(MT, M - m0);
                if (DEG > 1)
                    for (int li = tid; li < 4 * rows; li += 256) {
                        const int64_t off = (int64_t)(m0 + (li >> 2)) * N + n0 + 32 * (li & 3);
                        if (g.lin_l) prefetch_l2(g.lin_l + off);
                        if (g.res_l) prefetch_l2(g.res_l + off);
                    }
                for (int li = tid; li < 4 * na; li += 256) {
                    const int64_t off = (int64_t)(a0 + (li >> 2)) * 4 * N + l * N + n0 + 32 * (li & 3);
                    prefetch_l2(g.lin0 + off);
                    if (g.res0 && !g.res0_sp) prefetch_l2(g.res0 + off);
                }
            }
        }
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh[jp]);
                ldsm4(stage_b(st, 1) + bo, bl[jp]);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[jp][r] = hmul2u(bh[jp][r], kHCScale2);
            }
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4], al[4];
                const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                ldsm4(stage_a(st, 0) + ao, ah);
                ldsm4(stage_a(st, 1) + ao, al);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816(d, ah, bh[jp][jb], bh[jp][jb + 1]);
                    jam4(d);
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                    mma16816h(accX[i][j], ah, bl[jp][jb], bl[jp][jb + 1]);
                    mma16816h(accX[i][j], al, bc[jp][jb], bc[jp][jb + 1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * 64 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    if constexpr (DEG == 0) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + er + 16 * i + 8 * h;
                if (r >= M) continue;
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
            }
    } else {
        constexpr int APT = BM / DEG;
        float* sC = reinterpret_cast<float*>(hsm);
        float* sS = sC + BM * SROW;
        int* sQ = reinterpret_cast<int*>(sS + BM);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    *reinterpret_cast<float2*>(sC + (er + 16 * i + 8 * h) * SROW + ec + 8 * j) =
                        make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
        const int a0 = m0 / DEG, na = min(APT, g.natoms - a0);
        if (tid < na) {
            const int a = a0 + tid;
            sS[tid] = 1.0f / (g.D[a] * g.beta + g.alpha);
            sQ[tid] = g.res0_sp ? g.res0_sp[a] : a;
        }
        __syncthreads();
        gate_bwd_tile_128<DEG, SROW, 2>(sC, sS, sQ, a0, na, n0, tid, g);
        __syncthreads();
        gate_bwd_tile_dD_128<DEG, SROW>(sC, sS, a0, na, tid, g);
    }
}

// =============================================================================
// Host helpers: setup attributes, launch wrappers, accuracy check, CUDA-graph timing
// =============================================================================
enum H2fKind {
    K_STOCK = 0,
    K_WIDE = 1,
    K_64x128_256S = 2,
    K_64x128_128S = 3,
    K_64x128_128C = 4,
    K_128x128_256S = 5,
    K_128x128_256C = 6,
    K_64x64_128C = 7,
    K_64x64_128S = 8,
    K_32x64_64C = 9,
    K_NUM = 10
};

const char* kH2fName[K_NUM] = {
    "T0_128x64_stk",
    "T1_128x64_wid",
    "T2_64x128_256S",
    "T3_64x128_128S",
    "T4_64x128_128C",
    "T5_128x128_256S",
    "T6_128x128_256C",
    "T7_64x64_128C",
    "T8_64x64_128S",
    "T9_32x64_64C",
};

void init_kernel_attrs() {
    auto set48 = [](auto fn) {
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    auto setDyn = [](auto fn, int bytes) {
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    set48(k_h2f_128x64<false, false>);
    set48(k_h2f_128x64<true, false>);
    set48(k_h2f_128x64<false, true>);
    set48(k_h2f_128x64<true, true>);
    set48(k_h2f_128x64<false, false, true>);
    set48(k_h2f_128x64<false, false, false, true>);
    set48(k_h2f_128x64<false, true, false, true>);
    set48(k_h2f_64x128_256t_smemA<false>);
    set48(k_h2f_64x128_256t_smemA<true>);
    set48(k_h2f_64x128_256t_smemA<false, true>);
    set48(k_h2f_64x128_256t_smemA<true, true>);
    set48(k_h2f_64x128_128t_smemA<false>);
    set48(k_h2f_64x128_128t_smemA<true>);
    set48(k_h2f_64x128_128t_smemA<false, true>);
    set48(k_h2f_64x128_128t_smemA<true, true>);
    set48(k_h2f_64x128_128t_cpA<false>);
    set48(k_h2f_64x128_128t_cpA<true>);
    set48(k_h2f_64x128_128t_cpA<false, true>);
    set48(k_h2f_64x128_128t_cpA<true, true>);
    setDyn(k_h2f_128x128_256t_smemA<false>, 65536);
    setDyn(k_h2f_128x128_256t_smemA<true>, 65536);
    setDyn(k_h2f_128x128_256t_smemA<false, true>, 65536);
    setDyn(k_h2f_128x128_256t_smemA<true, true>, 65536);
    setDyn(k_h2f_128x128_256t_cpA<false>, 65536);
    setDyn(k_h2f_128x128_256t_cpA<true>, 65536);
    setDyn(k_h2f_128x128_256t_cpA<false, true>, 65536);
    setDyn(k_h2f_128x128_256t_cpA<true, true>, 65536);
    set48(k_h2f_64x64_128t_cpA<false>);
    set48(k_h2f_64x64_128t_cpA<true>);
    set48(k_h2f_64x64_128t_cpA<false, true>);
    set48(k_h2f_64x64_128t_smemA<false>);
    set48(k_h2f_64x64_128t_smemA<true>);
    set48(k_h2f_64x64_128t_smemA<false, true>);
    set48(k_h2f_32x64_64t_cpA<false>);
    set48(k_h2f_32x64_64t_cpA<true>);

    auto setW = [&](auto deg_tag) {
        constexpr int D = decltype(deg_tag)::value;
        set48(k_w2t_stock_128x64<D>);
        set48(k_w2t_64x128_256t<D>);
        set48(k_w2t_64x128_128t<D>);
        setDyn(k_w2t_128x128_256t<D>, D == 0 ? 65536 : 71680);
    };
    setW(std::integral_constant<int, 0>{});
    setW(std::integral_constant<int, 1>{});
    setW(std::integral_constant<int, 3>{});
    setW(std::integral_constant<int, 5>{});
    setW(std::integral_constant<int, 7>{});
}

void launch_h2f(H2fKind kind, int M, int N, int K, const float* A, float sA, const __half* B, float oscale, float* C,
                float beta, cudaStream_t st) {
    const GroupProjDesc gd{};
    const bool tail64 = (N % 64 != 0) || (K % 32 != 0) || (beta != 0.0f);
    const bool tail128 = (N % 128 != 0) || (K % 32 != 0) || (beta != 0.0f);
    switch (kind) {
        case K_STOCK: {
            dim3 g((N + 63) / 64, (M + 127) / 128);
            if (tail64) k_h2f_128x64<true, false><<<g, 128, 49152, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_128x64<false, false><<<g, 128, 49152, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_WIDE: {
            dim3 g((N + 63) / 64, (M + 127) / 128);
            if (tail64) k_h2f_128x64<true, true><<<g, 128, 49152, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_128x64<false, true><<<g, 128, 49152, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_64x128_256S: {
            dim3 g((N + 127) / 128, (M + 63) / 64);
            if (tail128) k_h2f_64x128_256t_smemA<true><<<g, 256, 49152, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_64x128_256t_smemA<false><<<g, 256, 49152, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_64x128_128S: {
            dim3 g((N + 127) / 128, (M + 63) / 64);
            if (tail128) k_h2f_64x128_128t_smemA<true><<<g, 128, 49152, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_64x128_128t_smemA<false><<<g, 128, 49152, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_64x128_128C: {
            dim3 g((N + 127) / 128, (M + 63) / 64);
            if (tail128) k_h2f_64x128_128t_cpA<true><<<g, 128, 49152, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_64x128_128t_cpA<false><<<g, 128, 49152, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_128x128_256S: {
            dim3 g((N + 127) / 128, (M + 127) / 128);
            if (tail128) k_h2f_128x128_256t_smemA<true><<<g, 256, 65536, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_128x128_256t_smemA<false><<<g, 256, 65536, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_128x128_256C: {
            dim3 g((N + 127) / 128, (M + 127) / 128);
            if (tail128) k_h2f_128x128_256t_cpA<true><<<g, 256, 65536, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_128x128_256t_cpA<false><<<g, 256, 65536, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_64x64_128C: {
            dim3 g((N + 63) / 64, (M + 63) / 64);
            if (tail64) k_h2f_64x64_128t_cpA<true><<<g, 128, 32768, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_64x64_128t_cpA<false><<<g, 128, 32768, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_64x64_128S: {
            dim3 g((N + 63) / 64, (M + 63) / 64);
            if (tail64) k_h2f_64x64_128t_smemA<true><<<g, 128, 32768, st>>>(M, N, K, A, sA, B, oscale, C, beta, gd);
            else k_h2f_64x64_128t_smemA<false><<<g, 128, 32768, st>>>(M, N, K, A, sA, B, oscale, C, 0.f, gd);
            break;
        }
        case K_32x64_64C: {
            dim3 g((N + 63) / 64, (M + 31) / 32);
            if (tail64) k_h2f_32x64_64t_cpA<true><<<g, 64, 24576, st>>>(M, N, K, A, sA, B, oscale, C, beta);
            else k_h2f_32x64_64t_cpA<false><<<g, 64, 24576, st>>>(M, N, K, A, sA, B, oscale, C, 0.f);
            break;
        }
        default: break;
    }
}

void launch_h2f_grouped(H2fKind kind, const GroupProjDesc& gd, int maxN, bool need_tail, cudaStream_t st) {
    switch (kind) {
        case K_STOCK: {
            dim3 g((maxN + 63) / 64, gd.row_tiles);
            k_h2f_128x64<false, false, false, true><<<g, 128, 49152, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        case K_WIDE: {
            dim3 g((maxN + 63) / 64, gd.row_tiles);
            k_h2f_128x64<false, true, false, true><<<g, 128, 49152, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        case K_64x128_256S: {
            dim3 g((maxN + 127) / 128, gd.row_tiles);
            if (need_tail) k_h2f_64x128_256t_smemA<true, true><<<g, 256, 49152, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            else k_h2f_64x128_256t_smemA<false, true><<<g, 256, 49152, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        case K_64x128_128S: {
            dim3 g((maxN + 127) / 128, gd.row_tiles);
            if (need_tail) k_h2f_64x128_128t_smemA<true, true><<<g, 128, 49152, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            else k_h2f_64x128_128t_smemA<false, true><<<g, 128, 49152, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        case K_64x128_128C: {
            dim3 g((maxN + 127) / 128, gd.row_tiles);
            if (need_tail) k_h2f_64x128_128t_cpA<true, true><<<g, 128, 49152, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            else k_h2f_64x128_128t_cpA<false, true><<<g, 128, 49152, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        case K_128x128_256S: {
            dim3 g((maxN + 127) / 128, gd.row_tiles);
            if (need_tail) k_h2f_128x128_256t_smemA<true, true><<<g, 256, 65536, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            else k_h2f_128x128_256t_smemA<false, true><<<g, 256, 65536, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        case K_128x128_256C: {
            dim3 g((maxN + 127) / 128, gd.row_tiles);
            if (need_tail) k_h2f_128x128_256t_cpA<true, true><<<g, 256, 65536, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            else k_h2f_128x128_256t_cpA<false, true><<<g, 256, 65536, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        case K_64x64_128C: {
            dim3 g((maxN + 63) / 64, gd.row_tiles);
            k_h2f_64x64_128t_cpA<false, true><<<g, 128, 32768, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        case K_64x64_128S: {
            dim3 g((maxN + 63) / 64, gd.row_tiles);
            k_h2f_64x64_128t_smemA<false, true><<<g, 128, 32768, st>>>(0, 0, 0, nullptr, 0, nullptr, 0, nullptr, 0, gd);
            break;
        }
        default: break;
    }
}

int bm_of(H2fKind k) {
    if (k == K_STOCK || k == K_WIDE || k == K_128x128_256S || k == K_128x128_256C) return 128;
    if (k == K_32x64_64C) return 32;
    return 64;
}

template <class Fn>
double bench_us(Fn&& launch_fn, int warmup, int iters, cudaStream_t st) {
    for (int i = 0; i < warmup; ++i) launch_fn();
    CK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) launch_fn();
    CK(cudaEventRecord(e1, st));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return (double)ms * 1000.0 / (double)iters;
}

template <class Fn>
double bench_graph_us(Fn&& capture_fn, int warmup, int iters, cudaStream_t st) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    capture_fn();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    double us = bench_us([&]() { CK(cudaGraphLaunch(exec, st)); }, warmup, iters, st);
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    return us;
}

// =============================================================================
// Gate A: Bit-identity & signed-error audit across clean, TAIL, beta!=0, grouped, and W2T+gate
// =============================================================================
void run_gate_a(cudaStream_t st) {
    printf("\n=== GATE A: NUMERICAL & BIT-IDENTITY AUDIT ===\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    struct TestCase {
        const char* label;
        int M, N, K;
        float beta;
    } cases[] = {
        {"clean_128", 1037, 128, 192, 0.0f},
        {"clean_512", 1037, 512, 512, 0.0f},
        {"tail_N192", 1037, 192, 128, 0.0f},
        {"tail_N384", 1037, 384, 128, 0.0f},
        {"tail_K195", 1037, 512, 195, 0.0f},
        {"tail_N195_K512", 1037, 195, 512, 0.0f},
        {"tail_beta1", 1037, 256, 195, 1.0f},
    };

    bool all_ok = true;
    for (const auto& tc : cases) {
        const int M = tc.M, N = tc.N, K = tc.K;
        const int Np = (N + 63) / 64 * 64, Kp = (K + 31) / 32 * 32;
        std::vector<float> hA((size_t)M * K), hB((size_t)N * K), hC0((size_t)M * N);
        for (auto& v : hA) v = dist(rng) * 3.0f;
        for (auto& v : hB) v = dist(rng) * 0.5f;
        for (auto& v : hC0) v = dist(rng) * 2.0f;

        float *dA, *dBf, *dC_ref, *dC;
        __half* dB;
        CK(cudaMalloc(&dA, (size_t)M * K * sizeof(float)));
        CK(cudaMalloc(&dBf, (size_t)N * K * sizeof(float)));
        CK(cudaMalloc(&dB, 2ull * Np * Kp * sizeof(__half)));
        CK(cudaMalloc(&dC_ref, (size_t)M * N * sizeof(float)));
        CK(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));
        CK(cudaMemcpy(dA, hA.data(), (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dBf, hB.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice));

        const float sA = 1024.0f, sB = 32768.0f, os = 1.0f / (sA * sB);
        split_half_pad_kernel<<<(unsigned)(((int64_t)Np * Kp + 255) / 256), 256, 0, st>>>(N, K, Np, Kp, dBf, 0, sB, dB);
        CK(cudaMemcpy(dC_ref, hC0.data(), (size_t)M * N * sizeof(float), cudaMemcpyHostToDevice));
        launch_h2f(K_STOCK, M, N, K, dA, sA, dB, os, dC_ref, tc.beta, st);
        CK(cudaStreamSynchronize(st));

        std::vector<float> ref((size_t)M * N), got((size_t)M * N);
        CK(cudaMemcpy(ref.data(), dC_ref, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

        // Also compute FP64 reference on first 128 rows for signed-error check
        std::vector<double> fp64((size_t)128 * N, 0.0);
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < N; ++c) {
                double s = tc.beta != 0.0f ? (double)tc.beta * (double)hC0[(size_t)r * N + c] : 0.0;
                for (int k = 0; k < K; ++k) s += (double)hA[(size_t)r * K + k] * (double)hB[(size_t)c * K + k];
                fp64[(size_t)r * N + c] = s;
            }
        }

        int max_bit_diff_all = 0;
        double worst_rel = 0.0, worst_bias = 0.0;
        for (int k = 1; k < K_NUM; ++k) {
            CK(cudaMemcpy(dC, hC0.data(), (size_t)M * N * sizeof(float), cudaMemcpyHostToDevice));
            launch_h2f((H2fKind)k, M, N, K, dA, sA, dB, os, dC, tc.beta, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(got.data(), dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

            int bit_diffs = 0;
            for (size_t idx = 0; idx < ref.size(); ++idx) {
                uint32_t u0, u1;
                memcpy(&u0, &ref[idx], 4);
                memcpy(&u1, &got[idx], 4);
                if (u0 != u1) ++bit_diffs;
            }
            max_bit_diff_all = std::max(max_bit_diff_all, bit_diffs);

            double num = 0.0, den = 0.0, bias = 0.0, rms = 0.0;
            for (int r = 0; r < 128; ++r) {
                for (int c = 0; c < N; ++c) {
                    const double rv = fp64[(size_t)r * N + c];
                    const double gv = (double)got[(size_t)r * N + c];
                    const double d = gv - rv;
                    num += d * d;
                    den += rv * rv;
                    bias += (rv >= 0.0 ? 1.0 : -1.0) * d;
                    rms += rv * rv;
                }
            }
            double rel = sqrt(num / (den + 1e-30));
            double nb = bias / (128.0 * N * sqrt(rms / (128.0 * N) + 1e-30));
            worst_rel = std::max(worst_rel, rel);
            worst_bias = std::max(worst_bias, fabs(nb));
            if (bit_diffs != 0) {
                printf("  [FAIL] %s %s: bit_diffs=%d rel_L2=%.3e bias=%.3e\n", tc.label, kH2fName[k], bit_diffs, rel, nb);
                all_ok = false;
            }
        }
        printf("  [%-14s] all 9 h2f tiles vs T0_stock: bit_diffs=%d  max_rel_L2=%.2e  max_|signed_bias|=%.2e  %s\n",
               tc.label, max_bit_diff_all, worst_rel, worst_bias, max_bit_diff_all == 0 ? "BIT-EXACT PASS" : "DIFF");

        CK(cudaFree(dA));
        CK(cudaFree(dBf));
        CK(cudaFree(dB));
        CK(cudaFree(dC_ref));
        CK(cudaFree(dC));
    }

    // W2T + gate_bwd_tile audit for DEG = 0, 1, 3, 5, 7 (natoms=257, N=512, K=512)
    {
        const int natoms = 257, N = 512, K = 512;
        auto check_w2t = [&](auto deg_tag) {
            constexpr int DEG = decltype(deg_tag)::value;
            const int M = DEG == 0 ? 517 : natoms * DEG;
            std::vector<float> hA((size_t)M * K), hB((size_t)N * K);
            for (auto& v : hA) v = dist(rng) * 0.25f;
            for (auto& v : hB) v = dist(rng) * 0.5f;

            float *dAf, *dBf, *dC0, *dC1;
            __half *dA, *dB;
            CK(cudaMalloc(&dAf, (size_t)M * K * sizeof(float)));
            CK(cudaMalloc(&dBf, (size_t)N * K * sizeof(float)));
            CK(cudaMalloc(&dA, 2ull * M * K * sizeof(__half)));
            CK(cudaMalloc(&dB, 2ull * N * K * sizeof(__half)));
            CK(cudaMalloc(&dC0, (size_t)M * N * sizeof(float)));
            CK(cudaMalloc(&dC1, (size_t)M * N * sizeof(float)));
            CK(cudaMemcpy(dAf, hA.data(), (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dBf, hB.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice));

            const float sA = 4096.0f, sB = 32768.0f, os = 1.0f / (sA * sB);
            split_half_a_kernel<<<(unsigned)(((int64_t)M * K + 255) / 256), 256, 0, st>>>((int64_t)M * K, dAf, sA, dA);
            split_half_pad_kernel<<<(unsigned)(((int64_t)N * K + 255) / 256), 256, 0, st>>>(N, K, N, K, dBf, 0, sB, dB);

            // Gate buffers
            float *dD_in, *dLin0, *dRes0, *dLinL, *dResL;
            float *dDl0_0, *dDp0_0, *dDlL_0, *dDpL_0, *dDD_0;
            float *dDl0_1, *dDp0_1, *dDlL_1, *dDpL_1, *dDD_1;
            const size_t sz0 = (size_t)natoms * 4 * N;
            const size_t szL = (size_t)M * N;
            CK(cudaMalloc(&dD_in, natoms * sizeof(float)));
            CK(cudaMalloc(&dLin0, sz0 * sizeof(float)));
            CK(cudaMalloc(&dRes0, sz0 * sizeof(float)));
            CK(cudaMalloc(&dLinL, szL * sizeof(float)));
            CK(cudaMalloc(&dResL, szL * sizeof(float)));
            CK(cudaMalloc(&dDl0_0, sz0 * sizeof(float)));
            CK(cudaMalloc(&dDp0_0, sz0 * sizeof(float)));
            CK(cudaMalloc(&dDlL_0, szL * sizeof(float)));
            CK(cudaMalloc(&dDpL_0, szL * sizeof(float)));
            CK(cudaMalloc(&dDD_0, natoms * sizeof(float)));
            CK(cudaMalloc(&dDl0_1, sz0 * sizeof(float)));
            CK(cudaMalloc(&dDp0_1, sz0 * sizeof(float)));
            CK(cudaMalloc(&dDlL_1, szL * sizeof(float)));
            CK(cudaMalloc(&dDpL_1, szL * sizeof(float)));
            CK(cudaMalloc(&dDD_1, natoms * sizeof(float)));

            std::vector<float> hD(natoms), hL0(sz0), hR0(sz0), hLL(szL), hRL(szL);
            for (auto& v : hD) v = 10.0f + fabs(dist(rng)) * 5.0f;
            for (auto& v : hL0) v = dist(rng);
            for (auto& v : hR0) v = dist(rng);
            for (auto& v : hLL) v = dist(rng);
            for (auto& v : hRL) v = dist(rng);
            CK(cudaMemcpy(dD_in, hD.data(), natoms * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dLin0, hL0.data(), sz0 * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dRes0, hR0.data(), sz0 * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dLinL, hLL.data(), szL * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dResL, hRL.data(), szL * sizeof(float), cudaMemcpyHostToDevice));

            loup::GateArgs g0{}, g1{};
            g0.natoms = g1.natoms = natoms;
            g0.C = g1.C = N;
            g0.D = g1.D = dD_in;
            g0.alpha = g1.alpha = 1.0f;
            g0.beta = g1.beta = 0.05f;
            g0.cs = g1.cs = 1.0f;
            g0.cg = g1.cg = 1.0f;
            g0.lin0 = g1.lin0 = dLin0;
            g0.res0 = g1.res0 = dRes0;
            g0.lin_l = g1.lin_l = dLinL;
            g0.res_l = g1.res_l = dResL;
            g0.dl0 = dDl0_0; g0.dp0 = dDp0_0; g0.dl_l = dDlL_0; g0.dp_l = dDpL_0; g0.dD = dDD_0;
            g1.dl0 = dDl0_1; g1.dp0 = dDp0_1; g1.dl_l = dDlL_1; g1.dp_l = dDpL_1; g1.dD = dDD_1;

            CK(cudaMemset(dDD_0, 0, natoms * sizeof(float)));
            const int mt0 = DEG ? 128 / DEG * DEG : 128;
            k_w2t_stock_128x64<DEG><<<dim3(N / 64, (M + mt0 - 1) / mt0), 128, 49152, st>>>(M, N, K, dA, dB, os, dC0, g0);
            CK(cudaStreamSynchronize(st));

            const char* wnames[3] = {"W1_64x128_256t", "W2_64x128_128t", "W3_128x128_256t"};
            for (int w = 0; w < 3; ++w) {
                CK(cudaMemset(dDD_1, 0, natoms * sizeof(float)));
                if (w == 0) {
                    const int mt = DEG ? 64 / DEG * DEG : 64;
                    k_w2t_64x128_256t<DEG><<<dim3(N / 128, (M + mt - 1) / mt), 256, 49152, st>>>(M, N, K, dA, dB, os, dC1, g1);
                } else if (w == 1) {
                    const int mt = DEG ? 64 / DEG * DEG : 64;
                    k_w2t_64x128_128t<DEG><<<dim3(N / 128, (M + mt - 1) / mt), 128, 49152, st>>>(M, N, K, dA, dB, os, dC1, g1);
                } else {
                    const int mt = DEG ? 128 / DEG * DEG : 128;
                    k_w2t_128x128_256t<DEG><<<dim3(N / 128, (M + mt - 1) / mt), 256, DEG == 0 ? 65536 : 71680, st>>>(
                        M, N, K, dA, dB, os, dC1, g1);
                }
                CK(cudaStreamSynchronize(st));

                auto rel_l2 = [](const float* d0, const float* d1, size_t n) {
                    std::vector<float> v0(n), v1(n);
                    CK(cudaMemcpy(v0.data(), d0, n * sizeof(float), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(v1.data(), d1, n * sizeof(float), cudaMemcpyDeviceToHost));
                    double num = 0.0, den = 0.0;
                    for (size_t i = 0; i < n; ++i) {
                        double d = (double)v1[i] - (double)v0[i];
                        num += d * d;
                        den += (double)v0[i] * (double)v0[i];
                    }
                    return sqrt(num / (den + 1e-30));
                };
                if constexpr (DEG == 0) {
                    double rC = rel_l2(dC0, dC1, szL);
                    printf("  [W2T DEG=%d %-15s] vs W0_stock: C_relL2=%.2e %s\n", DEG, wnames[w], rC,
                           rC < 1e-6 ? "PASS" : "FAIL");
                    if (rC >= 1e-6) all_ok = false;
                } else {
                    double rL0 = rel_l2(dDl0_0, dDl0_1, sz0);
                    double rLL = DEG > 1 ? rel_l2(dDlL_0, dDlL_1, szL) : 0.0;
                    double rDD = rel_l2(dDD_0, dDD_1, natoms);
                    bool ok = (rL0 < 1e-6) && (rLL < 1e-6) && (rDD < 1e-6);
                    printf("  [W2T DEG=%d %-15s] vs W0_stock: dl0=%.2e dl_l=%.2e dD=%.2e %s\n",
                           DEG, wnames[w], rL0, rLL, rDD, ok ? "PASS" : "FAIL");
                    if (!ok) all_ok = false;
                }
            }
            CK(cudaFree(dAf)); CK(cudaFree(dBf)); CK(cudaFree(dA)); CK(cudaFree(dB));
            CK(cudaFree(dC0)); CK(cudaFree(dC1)); CK(cudaFree(dD_in));
            CK(cudaFree(dLin0)); CK(cudaFree(dRes0)); CK(cudaFree(dLinL)); CK(cudaFree(dResL));
            CK(cudaFree(dDl0_0)); CK(cudaFree(dDp0_0)); CK(cudaFree(dDlL_0)); CK(cudaFree(dDpL_0)); CK(cudaFree(dDD_0));
            CK(cudaFree(dDl0_1)); CK(cudaFree(dDp0_1)); CK(cudaFree(dDlL_1)); CK(cudaFree(dDpL_1)); CK(cudaFree(dDD_1));
        };
        check_w2t(std::integral_constant<int, 0>{});
        check_w2t(std::integral_constant<int, 1>{});
        check_w2t(std::integral_constant<int, 3>{});
        check_w2t(std::integral_constant<int, 5>{});
        check_w2t(std::integral_constant<int, 7>{});
    }
    if (!all_ok) {
        fprintf(stderr, "GATE A FAILED!\n");
        std::exit(2);
    }
    printf("GATE A: ALL PASS\n");
}

// =============================================================================
// Suite A: Exact OMAT-0-M SrTiO3 5,000 Full 34-Call CUDA-Graph Replay (Multi-Stream vs Grouped)
// =============================================================================
void run_suite_omat0(cudaStream_t main_st) {
    printf("\n=== SUITE A: OMAT-0-M SrTiO3 5,000 (34 CALLS/EVAL, CUDA GRAPH WALL-CLOCK) ===\n");
    constexpr int kSide = 8;
    cudaStream_t side[kSide];
    cudaEvent_t ev_fork, ev_join[kSide];
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    for (int i = 0; i < kSide; ++i) {
        CK(cudaStreamCreateWithFlags(&side[i], cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_join[i], cudaEventDisableTiming));
    }

    auto fork_st = [&]() {
        CK(cudaEventRecord(ev_fork, main_st));
        for (int i = 0; i < kSide; ++i) CK(cudaStreamWaitEvent(side[i], ev_fork, 0));
    };
    auto join_st = [&]() {
        for (int i = 0; i < kSide; ++i) {
            CK(cudaEventRecord(ev_join[i], side[i]));
            CK(cudaStreamWaitEvent(main_st, ev_join[i], 0));
        }
    };

    // Allocate realistic separate buffers for L0 fwd (12), L0 bwd (12), L1 fwd (4), L1 bwd (4), fold (2)
    // SrTiO3 5000: O=3000, Sr=1000, Ti=1000
    const int sp_cnt[3] = {3000, 1000, 1000};
    const int degs[4] = {1, 3, 5, 7};

    // L0 buffers: S0[4] (80000 x 192 total), msgf[4] (80000 x 128 total), 12 weight panels each
    float *dS0[4], *dMsgf[4], *dDmsgf[4], *dDS0[4];
    __half *dB_l0f[12], *dB_l0b[12];
    for (int l = 0; l < 4; ++l) {
        int M = 5000 * degs[l];
        CK(cudaMalloc(&dS0[l], (size_t)M * 192 * sizeof(float)));
        CK(cudaMalloc(&dMsgf[l], (size_t)M * 128 * sizeof(float)));
        CK(cudaMalloc(&dDmsgf[l], (size_t)M * 128 * sizeof(float)));
        CK(cudaMalloc(&dDS0[l], (size_t)M * 192 * sizeof(float)));
        CK(cudaMemset(dS0[l], 0x3c, (size_t)M * 192 * sizeof(float)));
        CK(cudaMemset(dDmsgf[l], 0x3c, (size_t)M * 128 * sizeof(float)));
    }
    for (int i = 0; i < 12; ++i) {
        CK(cudaMalloc(&dB_l0f[i], 2ull * 128 * 192 * sizeof(__half)));
        CK(cudaMalloc(&dB_l0b[i], 2ull * 192 * 128 * sizeof(__half)));
        CK(cudaMemset(dB_l0f[i], 0x38, 2ull * 128 * 192 * sizeof(__half)));
        CK(cudaMemset(dB_l0b[i], 0x38, 2ull * 192 * 128 * sizeof(__half)));
    }

    // L1 buffers: mid[4] (K = 256, 384, 384, 256), lin[4] (N = 128), dlin[4], dmid[4]
    const int l1K[4] = {256, 384, 384, 256};
    float *dMid[4], *dLin[4], *dDlin[4], *dDmid[4];
    __half *dB_l1f[4], *dB_l1b[4];
    for (int l = 0; l < 4; ++l) {
        int M = 5000 * degs[l];
        CK(cudaMalloc(&dMid[l], (size_t)M * l1K[l] * sizeof(float)));
        CK(cudaMalloc(&dLin[l], (size_t)M * 128 * sizeof(float)));
        CK(cudaMalloc(&dDlin[l], (size_t)M * 128 * sizeof(float)));
        CK(cudaMalloc(&dDmid[l], (size_t)M * l1K[l] * sizeof(float)));
        CK(cudaMemset(dMid[l], 0x3c, (size_t)M * l1K[l] * sizeof(float)));
        CK(cudaMemset(dDlin[l], 0x3c, (size_t)M * 128 * sizeof(float)));
        CK(cudaMalloc(&dB_l1f[l], 2ull * 128 * l1K[l] * sizeof(__half)));
        CK(cudaMalloc(&dB_l1b[l], 2ull * l1K[l] * 128 * sizeof(__half)));
        CK(cudaMemset(dB_l1f[l], 0x38, 2ull * 128 * l1K[l] * sizeof(__half)));
        CK(cudaMemset(dB_l1b[l], 0x38, 2ull * l1K[l] * 128 * sizeof(__half)));
    }
    // Fold (2 calls: 15k x 128 x 128)
    float *dFoldA, *dFoldC;
    __half *dB_fold;
    CK(cudaMalloc(&dFoldA, 15000ull * 128 * sizeof(float)));
    CK(cudaMalloc(&dFoldC, 15000ull * 128 * sizeof(float)));
    CK(cudaMalloc(&dB_fold, 2ull * 128 * 128 * sizeof(__half)));
    CK(cudaMemset(dFoldA, 0x3c, 15000ull * 128 * sizeof(float)));
    CK(cudaMemset(dB_fold, 0x38, 2ull * 128 * 128 * sizeof(__half)));
    CK(cudaDeviceSynchronize());

    auto build_group_l0 = [&](bool bwd, int bm) {
        GroupProjDesc gd{};
        for (int l = 0; l < 4; ++l) {
            int row0 = 0;
            for (int s = 0; s < 3; ++s) {
                int M = sp_cnt[s] * degs[l];
                int idx = l * 3 + s;
                if (!bwd) {
                    gd.m[gd.used++] = {dS0[l] + (size_t)row0 * 192, dB_l0f[idx], dMsgf[l] + (size_t)row0 * 128,
                                       M, 128, 192, gd.row_tiles, 1024.0f, 1.0f / (1024.0f * 32768.0f)};
                } else {
                    gd.m[gd.used++] = {dDmsgf[l] + (size_t)row0 * 128, dB_l0b[idx], dDS0[l] + (size_t)row0 * 192,
                                       M, 192, 128, gd.row_tiles, 1024.0f, 1.0f / (1024.0f * 32768.0f)};
                }
                gd.row_tiles += (M + bm - 1) / bm;
                row0 += M;
            }
        }
        return gd;
    };

    auto build_group_l1 = [&](bool bwd, int bm) {
        GroupProjDesc gd{};
        for (int l = 0; l < 4; ++l) {
            int M = 5000 * degs[l];
            if (!bwd) {
                gd.m[gd.used++] = {dMid[l], dB_l1f[l], dLin[l], M, 128, l1K[l], gd.row_tiles,
                                   1024.0f, 1.0f / (1024.0f * 32768.0f)};
            } else {
                gd.m[gd.used++] = {dDlin[l], dB_l1b[l], dDmid[l], M, l1K[l], 128, gd.row_tiles,
                                   1024.0f, 1.0f / (1024.0f * 32768.0f)};
            }
            gd.row_tiles += (M + bm - 1) / bm;
        }
        return gd;
    };

    const int W = 25, IT = 120;
    printf("  %-18s | %8s | %8s | %8s | %8s | %7s | %9s | %7s\n",
           "Variant", "L0f(12)", "L0b(12)", "L1f(4)", "L1b(4)", "Fold(2)", "TOTAL_us", "vs_T0");
    printf("  -------------------+----------+----------+----------+----------+---------+-----------+--------\n");

    double base_tot = 0.0;
    // 1) Multi-stream (exact generic.cu fork/lane(4*l+s)/join) for all T0..T9
    for (int k = 0; k < K_NUM; ++k) {
        H2fKind kk = (H2fKind)k;
        double t_l0f = bench_graph_us([&]() {
            fork_st();
            for (int l = 0; l < 4; ++l) {
                int row0 = 0;
                for (int s = 0; s < 3; ++s) {
                    int M = sp_cnt[s] * degs[l];
                    cudaStream_t s_st = side[(4 * l + s) % kSide];
                    launch_h2f(kk, M, 128, 192, dS0[l] + (size_t)row0 * 192, 1024.f, dB_l0f[l * 3 + s],
                               1.f / (1024.f * 32768.f), dMsgf[l] + (size_t)row0 * 128, 0.f, s_st);
                    row0 += M;
                }
            }
            join_st();
        }, W, IT, main_st);

        double t_l0b = bench_graph_us([&]() {
            fork_st();
            for (int l = 0; l < 4; ++l) {
                int row0 = 0;
                for (int s = 0; s < 3; ++s) {
                    int M = sp_cnt[s] * degs[l];
                    cudaStream_t s_st = side[(4 * l + s) % kSide];
                    launch_h2f(kk, M, 192, 128, dDmsgf[l] + (size_t)row0 * 128, 1024.f, dB_l0b[l * 3 + s],
                               1.f / (1024.f * 32768.f), dDS0[l] + (size_t)row0 * 192, 0.f, s_st);
                    row0 += M;
                }
            }
            join_st();
        }, W, IT, main_st);

        double t_l1f = bench_graph_us([&]() {
            fork_st();
            for (int l = 0; l < 4; ++l) {
                int M = 5000 * degs[l];
                launch_h2f(kk, M, 128, l1K[l], dMid[l], 1024.f, dB_l1f[l], 1.f / (1024.f * 32768.f), dLin[l], 0.f, side[l]);
            }
            join_st();
        }, W, IT, main_st);

        double t_l1b = bench_graph_us([&]() {
            fork_st();
            for (int l = 0; l < 4; ++l) {
                int M = 5000 * degs[l];
                launch_h2f(kk, M, l1K[l], 128, dDlin[l], 1024.f, dB_l1b[l], 1.f / (1024.f * 32768.f), dDmid[l], 0.f, side[l]);
            }
            join_st();
        }, W, IT, main_st);

        double t_fold = bench_graph_us([&]() {
            launch_h2f(kk, 15000, 128, 128, dFoldA, 1024.f, dB_fold, 1.f / (1024.f * 32768.f), dFoldC, 0.f, main_st);
            launch_h2f(kk, 15000, 128, 128, dFoldA, 1024.f, dB_fold, 1.f / (1024.f * 32768.f), dFoldC, 0.f, main_st);
        }, W, IT, main_st);

        double tot = t_l0f + t_l0b + t_l1f + t_l1b + t_fold;
        if (k == 0) base_tot = tot;
        printf("  %-18s | %8.1f | %8.1f | %8.1f | %8.1f | %7.1f | %9.1f | %6.3fx\n",
               kH2fName[k], t_l0f, t_l0b, t_l1f, t_l1b, t_fold, tot, tot / base_tot);
    }

    printf("  --- 1-LAUNCH GROUPED (NO fork/join; L0f=1, L0b=1, L1f=1, L1b=2/1) ---\n");
    H2fKind grp_kinds[] = {K_STOCK, K_WIDE, K_64x128_256S, K_64x128_128S, K_64x128_128C,
                           K_128x128_256S, K_128x128_256C, K_64x64_128C, K_64x64_128S};
    for (H2fKind kk : grp_kinds) {
        const int bm = bm_of(kk);
        const bool is_bn128 = (kk == K_64x128_256S || kk == K_64x128_128S || kk == K_64x128_128C ||
                               kk == K_128x128_256S || kk == K_128x128_256C);
        auto gd_l0f = build_group_l0(false, bm);
        auto gd_l0b = build_group_l0(true, bm);
        auto gd_l1f = build_group_l1(false, bm);
        // For L1b, split into N=256 (l=0,3) and N=384 (l=1,2) so every tile has identical N!
        GroupProjDesc gd_l1b_256{}, gd_l1b_384{};
        for (int l : {0, 3}) {
            int M = 5000 * degs[l];
            gd_l1b_256.m[gd_l1b_256.used++] = {dDlin[l], dB_l1b[l], dDmid[l], M, 256, 128, gd_l1b_256.row_tiles,
                                               1024.f, 1.f / (1024.f * 32768.f)};
            gd_l1b_256.row_tiles += (M + bm - 1) / bm;
        }
        for (int l : {1, 2}) {
            int M = 5000 * degs[l];
            gd_l1b_384.m[gd_l1b_384.used++] = {dDlin[l], dB_l1b[l], dDmid[l], M, 384, 128, gd_l1b_384.row_tiles,
                                               1024.f, 1.f / (1024.f * 32768.f)};
            gd_l1b_384.row_tiles += (M + bm - 1) / bm;
        }

        double t_l0f = bench_graph_us([&]() { launch_h2f_grouped(kk, gd_l0f, 128, false, main_st); }, W, IT, main_st);
        double t_l0b = bench_graph_us([&]() { launch_h2f_grouped(kk, gd_l0b, 192, is_bn128, main_st); }, W, IT, main_st);
        double t_l1f = bench_graph_us([&]() { launch_h2f_grouped(kk, gd_l1f, 128, false, main_st); }, W, IT, main_st);
        double t_l1b = bench_graph_us([&]() {
            launch_h2f_grouped(kk, gd_l1b_256, 256, false, main_st);
            launch_h2f_grouped(kk, gd_l1b_384, 384, is_bn128, main_st);
        }, W, IT, main_st);
        double t_fold = bench_graph_us([&]() {
            launch_h2f(kk, 15000, 128, 128, dFoldA, 1024.f, dB_fold, 1.f / (1024.f * 32768.f), dFoldC, 0.f, main_st);
            launch_h2f(kk, 15000, 128, 128, dFoldA, 1024.f, dB_fold, 1.f / (1024.f * 32768.f), dFoldC, 0.f, main_st);
        }, W, IT, main_st);

        double tot = t_l0f + t_l0b + t_l1f + t_l1b + t_fold;
        std::string nm = std::string("GRP_") + (kH2fName[kk] + 3);
        printf("  %-18s | %8.1f | %8.1f | %8.1f | %8.1f | %7.1f | %9.1f | %6.3fx\n",
               nm.c_str(), t_l0f, t_l0b, t_l1f, t_l1b, t_fold, tot, tot / base_tot);
    }

    // Cleanup
    for (int l = 0; l < 4; ++l) {
        CK(cudaFree(dS0[l])); CK(cudaFree(dMsgf[l])); CK(cudaFree(dDmsgf[l])); CK(cudaFree(dDS0[l]));
        CK(cudaFree(dMid[l])); CK(cudaFree(dLin[l])); CK(cudaFree(dDlin[l])); CK(cudaFree(dDmid[l]));
        CK(cudaFree(dB_l1f[l])); CK(cudaFree(dB_l1b[l]));
    }
    for (int i = 0; i < 12; ++i) { CK(cudaFree(dB_l0f[i])); CK(cudaFree(dB_l0b[i])); }
    CK(cudaFree(dFoldA)); CK(cudaFree(dFoldC)); CK(cudaFree(dB_fold));
    for (int i = 0; i < kSide; ++i) { CK(cudaStreamDestroy(side[i])); CK(cudaEventDestroy(ev_join[i])); }
    CK(cudaEventDestroy(ev_fork));
}

// =============================================================================
// Suite B: Exact MH-1 SrTiO3 5,000 hgemm2f Shapes (Individual + Weighted MH-1 Sum)
// =============================================================================
void run_suite_mh1_h2f(cudaStream_t st) {
    printf("\n=== SUITE B: MH-1 SrTiO3 5,000 hgemm2f SHAPES (us) ===\n");
    struct Shape {
        const char* name;
        int M, N, K;
        int mult;  // occurrences per MH-1 eval
    } shapes[] = {
        {"W2_5k_512x512",    5000,  512,  512, 2},
        {"W2_15k_512x512",  15000,  512,  512, 2},
        {"W2_25k_512x512",  25000,  512,  512, 2},
        {"W2_35k_512x512",  35000,  512,  512, 2},
        {"L1f_5k_2048x256",  5000, 2048,  256, 1},
        {"L1f_15k_512x384", 15000,  512,  384, 1},
        {"L1f_25k_512x384", 25000,  512,  384, 1},
        {"L1f_35k_512x256", 35000,  512,  256, 1},
        {"L1b_5k_256x2048",  5000,  256, 2048, 1},
        {"L1b_15k_384x512", 15000,  384,  512, 1},
        {"L1b_25k_384x512", 25000,  384,  512, 1},
        {"L1b_35k_256x512", 35000,  256,  512, 1},
        {"L0f_5k_2048x195",  5000, 2048,  195, 1},
        {"L0f_35k_512x195", 35000,  512,  195, 1},
        {"L0b_5k_195x2048",  5000,  195, 2048, 1},
        {"L0b_35k_195x512", 35000,  195,  512, 1},
        {"Res_5k_2048x128",  5000, 2048,  128, 1},
        {"OMAT20k_140k_128", 140000, 128, 256, 0},  // extra: OMAT-0 20k atoms L1 l=3
    };
    const int NS = (int)(sizeof(shapes) / sizeof(shapes[0]));

    // Allocate shared max buffers
    float *dA, *dC;
    __half *dB;
    CK(cudaMalloc(&dA, 140000ull * 512 * sizeof(float)));
    CK(cudaMalloc(&dC, 140000ull * 512 * sizeof(float)));
    CK(cudaMalloc(&dB, 2ull * 2048 * 2048 * sizeof(__half)));
    CK(cudaMemset(dA, 0x3c, 140000ull * 512 * sizeof(float)));
    CK(cudaMemset(dB, 0x38, 2ull * 2048 * 2048 * sizeof(__half)));
    CK(cudaDeviceSynchronize());

    H2fKind test_k[] = {K_STOCK, K_WIDE, K_64x128_256S, K_64x128_128S, K_64x128_128C,
                        K_128x128_256S, K_128x128_256C, K_64x64_128C};
    const int NK = (int)(sizeof(test_k) / sizeof(test_k[0]));

    printf("  %-17s", "Shape");
    for (int i = 0; i < NK; ++i) printf(" | %10s", kH2fName[test_k[i]] + 3);
    printf(" | Best\n");
    printf("  -----------------");
    for (int i = 0; i < NK; ++i) printf("+-----------");
    printf("+---------------\n");

    double wsum[16] = {};
    double wbest = 0.0;
    for (int s = 0; s < NS; ++s) {
        const auto& sh = shapes[s];
        double best_t = 1e30;
        int best_i = 0;
        double ts[16];
        for (int i = 0; i < NK; ++i) {
            ts[i] = bench_us([&]() {
                launch_h2f(test_k[i], sh.M, sh.N, sh.K, dA, 1024.f, dB, 1.f / (1024.f * 32768.f), dC, 0.f, st);
            }, 15, 60, st);
            if (ts[i] < best_t) { best_t = ts[i]; best_i = i; }
            if (sh.mult > 0) wsum[i] += sh.mult * ts[i];
        }
        if (sh.mult > 0) wbest += sh.mult * best_t;
        printf("  %-17s", sh.name);
        for (int i = 0; i < NK; ++i) printf(" | %10.1f", ts[i]);
        printf(" | %-10s (%+.1f%%)\n", kH2fName[test_k[best_i]] + 3, 100.0 * (best_t / ts[1] - 1.0));
    }
    printf("  -----------------");
    for (int i = 0; i < NK; ++i) printf("+-----------");
    printf("+---------------\n");
    printf("  %-17s", "MH1_WT_SUM_us");
    for (int i = 0; i < NK; ++i) printf(" | %10.1f", wsum[i]);
    printf(" | oracle=%.1f\n", wbest);
    printf("  %-17s", "vs_T1_WIDE");
    for (int i = 0; i < NK; ++i) printf(" | %9.3fx", wsum[i] / wsum[1]);
    printf(" | %.3fx\n", wbest / wsum[1]);

    CK(cudaFree(dA)); CK(cudaFree(dC)); CK(cudaFree(dB));
}

// =============================================================================
// Suite C: Exact MH-1 SrTiO3 5,000 W2T + gate_bwd_tile (hgemm2_kernel, DEG=0,1,3,5,7)
// =============================================================================
void run_suite_mh1_w2t(cudaStream_t st) {
    printf("\n=== SUITE C: MH-1 SrTiO3 5,000 W2T + gate_bwd_tile (hgemm2_kernel, N=512 K=512, us) ===\n");
    const int natoms = 5000, N = 512, K = 512;
    const int maxM = natoms * 7;

    __half *dA, *dB;
    float *dC, *dD, *dLin0, *dRes0, *dLinL, *dResL, *dDl0, *dDp0, *dDlL, *dDpL, *dDD;
    CK(cudaMalloc(&dA, 2ull * maxM * K * sizeof(__half)));
    CK(cudaMalloc(&dB, 2ull * N * K * sizeof(__half)));
    CK(cudaMalloc(&dC, (size_t)maxM * N * sizeof(float)));
    CK(cudaMalloc(&dD, natoms * sizeof(float)));
    CK(cudaMalloc(&dLin0, (size_t)natoms * 4 * N * sizeof(float)));
    CK(cudaMalloc(&dRes0, (size_t)natoms * 4 * N * sizeof(float)));
    CK(cudaMalloc(&dLinL, (size_t)maxM * N * sizeof(float)));
    CK(cudaMalloc(&dResL, (size_t)maxM * N * sizeof(float)));
    CK(cudaMalloc(&dDl0, (size_t)natoms * 4 * N * sizeof(float)));
    CK(cudaMalloc(&dDp0, (size_t)natoms * 4 * N * sizeof(float)));
    CK(cudaMalloc(&dDlL, (size_t)maxM * N * sizeof(float)));
    CK(cudaMalloc(&dDpL, (size_t)maxM * N * sizeof(float)));
    CK(cudaMalloc(&dDD, natoms * sizeof(float)));
    CK(cudaMemset(dA, 0x38, 2ull * maxM * K * sizeof(__half)));
    CK(cudaMemset(dB, 0x38, 2ull * N * K * sizeof(__half)));
    CK(cudaMemset(dD, 0x41, natoms * sizeof(float)));
    CK(cudaMemset(dLin0, 0x3c, (size_t)natoms * 4 * N * sizeof(float)));
    CK(cudaMemset(dRes0, 0x3c, (size_t)natoms * 4 * N * sizeof(float)));
    CK(cudaMemset(dLinL, 0x3c, (size_t)maxM * N * sizeof(float)));
    CK(cudaMemset(dResL, 0x3c, (size_t)maxM * N * sizeof(float)));
    CK(cudaDeviceSynchronize());

    loup::GateArgs g{};
    g.natoms = natoms; g.C = N; g.D = dD; g.alpha = 1.0f; g.beta = 0.05f; g.cs = 1.0f; g.cg = 1.0f;
    g.lin0 = dLin0; g.res0 = dRes0; g.lin_l = dLinL; g.res_l = dResL;
    g.dl0 = dDl0; g.dp0 = dDp0; g.dl_l = dDlL; g.dp_l = dDpL; g.dD = dDD;

    printf("  %-18s | %12s | %12s | %12s | %12s | Best\n",
           "W2T_Case", "W0_128x64", "W1_64x128_256", "W2_64x128_128", "W3_128x128");
    printf("  -------------------+--------------+--------------+--------------+--------------+---------------\n");

    double sum_gate[4] = {};
    auto run_deg = [&](auto deg_tag, const char* lbl, int M, bool in_sum) {
        constexpr int D = decltype(deg_tag)::value;
        const float os = 1.0f / (4096.0f * 32768.0f);
        const int mt0 = D ? 128 / D * D : 128;
        const int mt64 = D ? 64 / D * D : 64;
        double t[4];
        t[0] = bench_us([&]() {
            k_w2t_stock_128x64<D><<<dim3(N / 64, (M + mt0 - 1) / mt0), 128, 49152, st>>>(M, N, K, dA, dB, os, dC, g);
        }, 15, 60, st);
        t[1] = bench_us([&]() {
            k_w2t_64x128_256t<D><<<dim3(N / 128, (M + mt64 - 1) / mt64), 256, 49152, st>>>(M, N, K, dA, dB, os, dC, g);
        }, 15, 60, st);
        t[2] = bench_us([&]() {
            k_w2t_64x128_128t<D><<<dim3(N / 128, (M + mt64 - 1) / mt64), 128, 49152, st>>>(M, N, K, dA, dB, os, dC, g);
        }, 15, 60, st);
        t[3] = bench_us([&]() {
            k_w2t_128x128_256t<D><<<dim3(N / 128, (M + mt0 - 1) / mt0), 256, D == 0 ? 65536 : 71680, st>>>(
                M, N, K, dA, dB, os, dC, g);
        }, 15, 60, st);
        const char* nm[4] = {"W0_128x64", "W1_64x128_256", "W2_64x128_128", "W3_128x128"};
        int bi = 0;
        for (int i = 1; i < 4; ++i) if (t[i] < t[bi]) bi = i;
        printf("  %-18s | %12.1f | %12.1f | %12.1f | %12.1f | %-13s (%+.1f%%)\n",
               lbl, t[0], t[1], t[2], t[3], nm[bi], 100.0 * (t[bi] / t[0] - 1.0));
        if (in_sum) for (int i = 0; i < 4; ++i) sum_gate[i] += 2.0 * t[i];  // 2 layers per MH-1 eval
    };

    run_deg(std::integral_constant<int, 0>{}, "Plain_35k_512x512", 35000, false);
    run_deg(std::integral_constant<int, 1>{}, "Gate_DEG1_5k",       5000, true);
    run_deg(std::integral_constant<int, 3>{}, "Gate_DEG3_15k",     15000, true);
    run_deg(std::integral_constant<int, 5>{}, "Gate_DEG5_25k",     25000, true);
    run_deg(std::integral_constant<int, 7>{}, "Gate_DEG7_35k",     35000, true);
    printf("  -------------------+--------------+--------------+--------------+--------------+---------------\n");
    printf("  %-18s | %12.1f | %12.1f | %12.1f | %12.1f | vs_W0: %.3fx / %.3fx / %.3fx\n",
           "MH1_8CALL_SUM_us", sum_gate[0], sum_gate[1], sum_gate[2], sum_gate[3],
           sum_gate[1] / sum_gate[0], sum_gate[2] / sum_gate[0], sum_gate[3] / sum_gate[0]);

    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC)); CK(cudaFree(dD));
    CK(cudaFree(dLin0)); CK(cudaFree(dRes0)); CK(cudaFree(dLinL)); CK(cudaFree(dResL));
    CK(cudaFree(dDl0)); CK(cudaFree(dDp0)); CK(cudaFree(dDlL)); CK(cudaFree(dDpL)); CK(cudaFree(dDD));
}

// =============================================================================
// Suite D: Small-M Single-Launch Split-K vs Small Tiles (for OMAT-0 tiny shapes)
// =============================================================================
void run_suite_splitk(cudaStream_t st) {
    printf("\n=== SUITE D: SMALL-M SPLIT-K (S=2,4) VS SMALL TILES (us) ===\n");
    struct SC { int M, N, K; } sc[] = {
        {1000, 128, 192},
        {3000, 128, 192},
        {5000, 128, 256},
        {7000, 128, 192},
        {5000, 192, 128},
    };
    float *dA, *dC, *dWS;
    __half *dB;
    CK(cudaMalloc(&dA, 8000ull * 384 * sizeof(float)));
    CK(cudaMalloc(&dC, 8000ull * 256 * sizeof(float)));
    CK(cudaMalloc(&dWS, 4ull * 8000 * 256 * sizeof(float)));
    CK(cudaMalloc(&dB, 2ull * 256 * 384 * sizeof(__half)));
    CK(cudaMemset(dA, 0x3c, 8000ull * 384 * sizeof(float)));
    CK(cudaMemset(dB, 0x38, 2ull * 256 * 384 * sizeof(__half)));
    CK(cudaDeviceSynchronize());

    const GroupProjDesc gd{};
    printf("  %-14s | %8s | %8s | %8s | %8s | %8s | %8s | %8s\n",
           "Shape", "128x64", "SplitK2", "SplitK4", "64x128S", "64x64C", "64x64S", "32x64C");
    for (auto c : sc) {
        const float sA = 1024.f, os = 1.f / (1024.f * 32768.f);
        double t0 = bench_us([&]() { launch_h2f(K_STOCK, c.M, c.N, c.K, dA, sA, dB, os, dC, 0.f, st); }, 20, 120, st);
        double ts2 = bench_us([&]() {
            dim3 g((c.N + 63) / 64, (c.M + 127) / 128, 2);
            k_h2f_128x64<false, false, true><<<g, 128, 49152, st>>>(c.M, c.N, c.K, dA, sA, dB, os, dWS, 0.f, gd);
            splitk_reduce_plain<<<(unsigned)(((int64_t)c.M * c.N / 2 + 255) / 256), 256, 0, st>>>(c.M, c.N, 2, dWS, os, dC, 0.f);
        }, 20, 120, st);
        double ts4 = bench_us([&]() {
            dim3 g((c.N + 63) / 64, (c.M + 127) / 128, 4);
            k_h2f_128x64<false, false, true><<<g, 128, 49152, st>>>(c.M, c.N, c.K, dA, sA, dB, os, dWS, 0.f, gd);
            splitk_reduce_plain<<<(unsigned)(((int64_t)c.M * c.N / 2 + 255) / 256), 256, 0, st>>>(c.M, c.N, 4, dWS, os, dC, 0.f);
        }, 20, 120, st);
        double t64_128 = bench_us([&]() { launch_h2f(K_64x128_256S, c.M, c.N, c.K, dA, sA, dB, os, dC, 0.f, st); }, 20, 120, st);
        double t64c = bench_us([&]() { launch_h2f(K_64x64_128C, c.M, c.N, c.K, dA, sA, dB, os, dC, 0.f, st); }, 20, 120, st);
        double t64s = bench_us([&]() { launch_h2f(K_64x64_128S, c.M, c.N, c.K, dA, sA, dB, os, dC, 0.f, st); }, 20, 120, st);
        double t32c = bench_us([&]() { launch_h2f(K_32x64_64C, c.M, c.N, c.K, dA, sA, dB, os, dC, 0.f, st); }, 20, 120, st);
        printf("  %4dx%3dx%-4d | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f\n",
               c.M, c.N, c.K, t0, ts2, ts4, t64_128, t64c, t64s, t32c);
    }
    CK(cudaFree(dA)); CK(cudaFree(dC)); CK(cudaFree(dWS)); CK(cudaFree(dB));
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (cc %d.%d, %d SMs, %.1f MB L2, maxSMEM/blockOptin=%zu KB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerBlockOptin / 1024);

    init_kernel_attrs();
    cudaStream_t st;
    CK(cudaStreamCreate(&st));

    run_gate_a(st);
    run_suite_omat0(st);
    run_suite_mh1_h2f(st);
    run_suite_mh1_w2t(st);
    run_suite_splitk(st);

    CK(cudaStreamDestroy(st));
    return 0;
}

#else
#include <cstdio>
int main() {
    printf("bench_hgemm2_tiles: CUDA-only benchmark.\n");
    return 0;
}
#endif
