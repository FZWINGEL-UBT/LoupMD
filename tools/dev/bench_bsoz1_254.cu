// Standalone 1-shot GPU falsifier & Pareto benchmark:
//   1) Strict 3x-gate: BS-Oz1-254 (in-SMEM block-scaled 3-slice base-254 6-product INT8 mma.m16n8k32.s8)
//      at 64x128 (Kb=32, 36 KB, 2 blk/SM), 128x128 (Kb=32, 48 KB, 2 blk/SM), and 64x64 (Kb=64, 48 KB, 2 blk/SM)
//      vs stock hgemm2f_128x64 and winning hgemm2f_64x128_256S / hgemm2f_64x64_128C.
//   2) Opt-in Low-Precision (LOUP_LOW_PRECISION=1):
//      - LP1_1xFP16: 1-MMA H(A)*H(B) (reusing existing B_H panel, 64x128 24 KB & 128x128 32 KB)
//      - LP2_1xFP16_jam: 1-MMA H(A)*H(B) + per-32 restart + jam4 (zero MMA truncation bias)
//      - LP3_2MMA_AHW: 2-MMA exact smooth A * H(W) (H*H + L(A)*H(B), exact conservative gradient!)
//      - LP4_1xBF16: 1-MMA BF16 mma.m16n8k16.bf16 (no sA scaling -> zero close-contact overflow!)
//      - LP5_1xTF32: 1-MMA TF32 mma.m16n8k8.tf32 (10-bit mantissa + full FP32 exponent range!)
//
// Build (CUDA):
//   nvcc -O3 -std=c++17 -arch=sm_XX -Isrc tools/dev/bench_bsoz1_254.cu -o bench_bsoz1_254
// Run:
//   ./bench_bsoz1_254

#if !defined(LOUP_HIP)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "gpu_compat.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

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
constexpr unsigned kHB11 = 0x10001000u;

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

__device__ __forceinline__ void mma16816_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma1688_tf32(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16832_s8(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned cvt_tf32(float x) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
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

__device__ __forceinline__ unsigned pack4_s8(int a0, int a1, int a2, int a3) {
    return (static_cast<unsigned>(a0 & 0xff)) |
           (static_cast<unsigned>(a1 & 0xff) << 8) |
           (static_cast<unsigned>(a2 & 0xff) << 16) |
           (static_cast<unsigned>(a3 & 0xff) << 24);
}

__device__ __forceinline__ void split4_254(float4 v, float inv_sc, unsigned& p0, unsigned& p1, unsigned& p2) {
    int q0[4], q1[4], q2[4];
    float x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y0 = x[i] * inv_sc;
        float r0 = rintf(y0);
        r0 = fminf(127.0f, fmaxf(-127.0f, r0));
        q0[i] = (int)r0;
        float y1 = (y0 - r0) * 254.0f;
        float r1 = rintf(y1);
        r1 = fminf(127.0f, fmaxf(-127.0f, r1));
        q1[i] = (int)r1;
        float y2 = (y1 - r1) * 254.0f;
        float r2 = rintf(y2);
        r2 = fminf(127.0f, fmaxf(-127.0f, r2));
        q2[i] = (int)r2;
    }
    p0 = pack4_s8(q0[0], q0[1], q0[2], q0[3]);
    p1 = pack4_s8(q1[0], q1[1], q1[2], q1[3]);
    p2 = pack4_s8(q2[0], q2[1], q2[2], q2[3]);
}

// =============================================================================
// Packing kernels: FP16 two-half, BF16, and BS-Oz1-254 (3-slice int8 + block scales)
// =============================================================================
__global__ void pack_h2_kernel(int N, int K, const float* __restrict__ W, float sB, __half* __restrict__ out) {
    const int64_t n = (int64_t)N * K, i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = W[i] * sB;
    const __half h = __float2half_rn(a);
    out[i] = h;
    out[n + i] = __float2half_rn((a - __half2float(h)) * (1.0f / (float)(1 << (kHC - 11))));
}

__global__ void pack_bf16_kernel(int64_t n, const float* __restrict__ W, __nv_bfloat16* __restrict__ out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16_rn(W[i]);
}

// Pack B [N][K] into 3 int8 planes [3][N][K] and per-(kb, row) scale sB [K/Kb][N]
template <int KB>
__global__ void pack_oz1_254_b_kernel(int N, int K, const float* __restrict__ W, int8_t* __restrict__ out_q,
                                      float* __restrict__ out_s) {
    const int r = blockIdx.x, kb = blockIdx.y;
    if (r >= N) return;
    const int tid = threadIdx.x;  // KB threads
    const int k = kb * KB + tid;
    float v = (k < K) ? W[(int64_t)r * K + k] : 0.0f;
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, loup_shfl_xor32(am, off));
    __shared__ float s_w[4];
    if constexpr (KB > 32) {
        if ((tid & 31) == 0) s_w[tid >> 5] = am;
        __syncthreads();
        if (tid < 32) {
            float m = (tid < KB / 32) ? s_w[tid] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, loup_shfl_xor32(m, off));
            s_w[0] = m;
        }
        __syncthreads();
        am = s_w[0];
    }
    const float inv_sc = (am > 1e-30f) ? (127.0f / am) : 0.0f;
    const float sc = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 0.0f;
    if (tid == 0) out_s[(int64_t)kb * N + r] = sc;
    float y0 = v * inv_sc;
    float r0 = fminf(127.0f, fmaxf(-127.0f, rintf(y0)));
    float y1 = (y0 - r0) * 254.0f;
    float r1 = fminf(127.0f, fmaxf(-127.0f, rintf(y1)));
    float y2 = (y1 - r1) * 254.0f;
    float r2 = fminf(127.0f, fmaxf(-127.0f, rintf(y2)));
    const int64_t plane = (int64_t)N * K;
    const int64_t idx = (int64_t)r * K + k;
    out_q[idx] = (int8_t)(int)r0;
    out_q[plane + idx] = (int8_t)(int)r1;
    out_q[2 * plane + idx] = (int8_t)(int)r2;
}

// =============================================================================
// Baselines: Production hgemm2f 128x64 (WIDE=0/1) & Winning 64x128_256S (zero-spill i-streamed!)
// =============================================================================
template <bool WIDE>
__global__ void __launch_bounds__(128, 2)
k_ref_h2f_128x64(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                 float oscale, float* __restrict__ C) {
    constexpr int BM = 128, BN = 64, BK = 32;
    constexpr int kTileA = BM * BK, kTileB = BN * BK, kStage = 2 * kTileA + 2 * kTileB;
    constexpr int MI = WIDE ? 2 : 4, NJ = WIDE ? 8 : 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = WIDE ? warp : warp >> 1, wn = WIDE ? 0 : warp & 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int64_t planeB = (int64_t)N * K;
    const int fr = tid >> 3, fj = tid & 7, cr = tid >> 2, cj = tid & 3;
    const __half* bg = B + (int64_t)(n0 + cr) * K + cj * 8;
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };
    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = fr + 16 * i;
            const bool rok = m0 + r < M;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4), A + (int64_t)(rok ? m0 + r : m0) * K + k0 + 4 * fj, rok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int i = 0; i < 2; ++i)
                cp16(stage_b(st, p) + swz(cr + 32 * i, cj), bg + p * planeB + (int64_t)32 * i * K + k0, true);
        asm volatile("cp.async.commit_group;");
    };
    float acc[MI][NJ][4] = {};
    unsigned accX[MI][NJ][2] = {};
    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        const int st = kt & 1;
        const unsigned char* sa = hsm + st * kStage * 2 + (wm * (16 * MI) + g) * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1), o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            if constexpr (WIDE) {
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
                for (int jp = 0; jp < 4; ++jp) {
                    unsigned bh[4], bl[4], bc[4];
                    ldsm4(stage_b(st, 0) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh);
                    ldsm4(stage_b(st, 1) + swz(b_row + 16 * jp, 2 * kk + b_kc), bl);
#pragma unroll
                    for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHB11);
#pragma unroll
                    for (int i = 0; i < MI; ++i)
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            int j = 2 * jp + k, jb = 2 * k;
                            float d[4] = {};
                            mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                            jam4(d);
                            for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                            mma16816h(accX[i][j], al[i], bc[jb], bc[jb + 1]);
                        }
                }
            } else {
                unsigned bh[2][4], bl[2][4], bc[2][4];
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    ldsm4(stage_b(st, 0) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh[jp]);
                    ldsm4(stage_b(st, 1) + swz(b_row + 16 * jp, 2 * kk + b_kc), bl[jp]);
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
                        int jp = j >> 1, jb = 2 * (j & 1);
                        float d[4] = {};
                        mma16816(d, ah, bh[jp][jb], bh[jp][jb + 1]);
                        jam4(d);
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah, bl[jp][jb], bl[jp][jb + 1]);
                        mma16816h(accX[i][j], al, bc[jp][jb], bc[jp][jb + 1]);
                    }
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
}

// Winning 3-MMA 64x128_256S (i-streamed for 0 spills across ALL 4 archs!)
__global__ void __launch_bounds__(256, 2)
k_ref_h2f_64x128_256S(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                      float oscale, float* __restrict__ C) {
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK, kStage = 2 * kTileA + 2 * kTileB;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int64_t planeB = (int64_t)N * K;
    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };
    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_b(st, p) + swz0, bg0 + p * planeB + k0, true);
            cp16(stage_b(st, p) + swz1, bg1 + p * planeB + k0, true);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto load_a = [&](int kt, float4 (&ra)[2]) {
        const int k0 = kt * BK;
        ra[0] = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[1] = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto split_a = [&](int st, const float4 (&ra)[2]) {
        uint4 h0, l0;
        split2f(make_float2(ra[0].x, ra[0].y), sA, h0.x, l0.x);
        split2f(make_float2(ra[0].z, ra[0].w), sA, h0.y, l0.y);
        split2f(make_float2(ra[1].x, ra[1].y), sA, h0.z, l0.z);
        split2f(make_float2(ra[1].z, ra[1].w), sA, h0.w, l0.w);
        sts128(stage_a(st, 0) + swz0, h0);
        sts128(stage_a(st, 1) + swz0, l0);
    };
    float acc[MI][NJ][4] = {};
    unsigned accX[MI][NJ][2] = {};
    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    float4 ra_next[2];
    issue_b(0);
    load_a(0, ra_next);
    split_a(0, ra_next);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) { issue_b(kt + 1); load_a(kt + 1, ra_next); }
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
            for (int jp = 0; jp < 2; ++jp) {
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
                        float d[4] = {};
                        mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                        jam4(d);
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
        if (kt + 1 < nk) split_a((kt + 1) & 1, ra_next);
    }
    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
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
}

// =============================================================================
// STRICT 3x-GATE CANDIDATE: BS-Oz1-254 (6-product INT8 mma.m16n8k32.s8, Kb=32)
//   Variant O1: 64x128, 256t (2x4 warps of 32x32), 2 blk/SM (16 warps/SM!), 38 KB SMEM
//   Variant O2: 128x128, 256t (2x4 warps of 64x32), 2 blk/SM (16 warps/SM!), 50 KB SMEM
// =============================================================================
template <int BM>
__global__ void __launch_bounds__(256, BM == 64 ? 2 : 1)
k_bsoz1_254_kb32(int M, int N, int K, const float* __restrict__ A, const int8_t* __restrict__ Bq,
                 const float* __restrict__ Bs, float* __restrict__ C) {
    constexpr int BN = 128, BK = 32;
    constexpr int MI = BM / 32;  // 2 for BM=64, 4 for BM=128
    constexpr int NJ = 4;
    constexpr int kTileA = BM * BK;       // bytes per slice: 2048 (BM=64) or 4096 (BM=128)
    constexpr int kTileB = BN * BK;       // bytes per slice: 4096
    constexpr int kStage = 3 * kTileA + 3 * kTileB + BM * 4 + BN * 4;  // 19200 B (BM=64) or 25600 B (BM=128)
    extern __shared__ __align__(128) unsigned char sm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int64_t planeB = (int64_t)N * K;

    // 256 threads: for B (128 rows x 32 B = 4096 B), cr_b = tid >> 1 (0..127), cj_b = tid & 1 (0..1 -> 16 B)
    const int cr_b = tid >> 1, cj_b = tid & 1;
    const int8_t* bg = Bq + (int64_t)(n0 + cr_b) * K + cj_b * 16;

    // For A:
    //   BM=64: 256 thr -> 4 thr/row (cr_a = tid >> 2 in 0..63, cj_a = tid & 3 in 0..3 -> 8 floats = 2 float4s)
    //   BM=128: 256 thr -> 2 thr/row (cr_a = tid >> 1 in 0..127, cj_a = tid & 1 in 0..1 -> 16 floats = 4 float4s)
    constexpr int TPR_A = 256 / BM;  // 4 for BM=64, 2 for BM=128
    constexpr int F4_A = (BK / TPR_A) / 4;  // 2 for BM=64, 4 for BM=128
    const int cr_a = tid / TPR_A, cj_a = tid & (TPR_A - 1);
    const bool aok = m0 + cr_a < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr_a : m0) * K + cj_a * (BK / TPR_A);

    auto stage_a = [&](int st, int p) { return sbase + (unsigned)(st * kStage + p * kTileA); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)(st * kStage + 3 * kTileA + p * kTileB); };
    auto stage_sa = [&](int st) { return reinterpret_cast<float*>(sm + st * kStage + 3 * kTileA + 3 * kTileB); };
    auto stage_sb = [&](int st) { return reinterpret_cast<float*>(sm + st * kStage + 3 * kTileA + 3 * kTileB + BM * 4); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned off = (unsigned)(cr_b * 32 + cj_b * 16);
#pragma unroll
        for (int p = 0; p < 3; ++p) cp16(stage_b(st, p) + off, bg + p * planeB + k0, true);
        if (tid < 128) stage_sb(st)[tid] = __ldg(Bs + (int64_t)kt * N + n0 + tid);
        asm volatile("cp.async.commit_group;");
    };

    auto split_store_a = [&](int st, int kt) {
        const int k0 = kt * BK;
        float4 ra[F4_A];
        float am = 0.0f;
#pragma unroll
        for (int c = 0; c < F4_A; ++c) {
            ra[c] = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + c * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
            am = fmaxf(am, fmaxf(fmaxf(fabsf(ra[c].x), fabsf(ra[c].y)), fmaxf(fabsf(ra[c].z), fabsf(ra[c].w))));
        }
        if constexpr (TPR_A == 4) {
            am = fmaxf(am, loup_shfl_xor32(am, 2));
            am = fmaxf(am, loup_shfl_xor32(am, 1));
        } else {
            am = fmaxf(am, loup_shfl_xor32(am, 1));
        }
        const float inv_sc = (am > 1e-30f) ? (127.0f / am) : 0.0f;
        const float sc = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 0.0f;
        if (cj_a == 0) stage_sa(st)[cr_a] = sc;
        if constexpr (TPR_A == 4) {
            uint2 q0, q1, q2;
            split4_254(ra[0], inv_sc, q0.x, q1.x, q2.x);
            split4_254(ra[1], inv_sc, q0.y, q1.y, q2.y);
            const int off = cr_a * 32 + cj_a * 8;
            *reinterpret_cast<uint2*>(sm + st * kStage + 0 * kTileA + off) = q0;
            *reinterpret_cast<uint2*>(sm + st * kStage + 1 * kTileA + off) = q1;
            *reinterpret_cast<uint2*>(sm + st * kStage + 2 * kTileA + off) = q2;
        } else {
            uint4 q0, q1, q2;
            split4_254(ra[0], inv_sc, q0.x, q1.x, q2.x);
            split4_254(ra[1], inv_sc, q0.y, q1.y, q2.y);
            split4_254(ra[2], inv_sc, q0.z, q1.z, q2.z);
            split4_254(ra[3], inv_sc, q0.w, q1.w, q2.w);
            const unsigned off = (unsigned)(cr_a * 32 + cj_a * 16);
            sts128(stage_a(st, 0) + off, q0);
            sts128(stage_a(st, 1) + off, q1);
            sts128(stage_a(st, 2) + off, q2);
        }
    };

    float acc[MI][NJ][4] = {};
    const int g = lane >> 2, t = lane & 3;
    const int a_row = wm * (16 * MI) + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int er = wm * (16 * MI) + g, ec = wn * 32 + 2 * t;
    const int nk = K / BK;

    issue_b(0);
    split_store_a(0, 0);

    constexpr float kInv254 = 1.0f / 254.0f;
    constexpr float kInv254_2 = 1.0f / (254.0f * 254.0f);

    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue_b(kt + 1);
        const int st = kt & 1;
        const float* sA_ptr = stage_sa(st);
        const float* sB_ptr = stage_sb(st);

#pragma unroll
        for (int jp = 0; jp < 2; ++jp) {
            unsigned b0[4], b1[4], b2[4];
            const unsigned bo = (unsigned)((b_row + 16 * jp) * 32 + b_kc * 16);
            ldsm4(stage_b(st, 0) + bo, b0);
            ldsm4(stage_b(st, 1) + bo, b1);
            ldsm4(stage_b(st, 2) + bo, b2);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned a0[4], a1[4], a2[4];
                const unsigned ao = (unsigned)((a_row + 16 * i) * 32 + a_kc * 16);
                ldsm4(stage_a(st, 0) + ao, a0);
                ldsm4(stage_a(st, 1) + ao, a1);
                ldsm4(stage_a(st, 2) + ao, a2);
                const float sa0 = sA_ptr[er + 16 * i];
                const float sa1 = sA_ptr[er + 16 * i + 8];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int j = 2 * jp + k, jb = 2 * k;
                    int p[4] = {0, 0, 0, 0};
                    mma16832_s8(p, a0, b0[jb], b0[jb + 1]);
                    float c0 = (float)p[0], c1 = (float)p[1], c2 = (float)p[2], c3 = (float)p[3];
                    p[0] = p[1] = p[2] = p[3] = 0;
                    mma16832_s8(p, a0, b1[jb], b1[jb + 1]);
                    mma16832_s8(p, a1, b0[jb], b0[jb + 1]);
                    c0 = fmaf((float)p[0], kInv254, c0);
                    c1 = fmaf((float)p[1], kInv254, c1);
                    c2 = fmaf((float)p[2], kInv254, c2);
                    c3 = fmaf((float)p[3], kInv254, c3);
                    p[0] = p[1] = p[2] = p[3] = 0;
                    mma16832_s8(p, a0, b2[jb], b2[jb + 1]);
                    mma16832_s8(p, a1, b1[jb], b1[jb + 1]);
                    mma16832_s8(p, a2, b0[jb], b0[jb + 1]);
                    c0 = fmaf((float)p[0], kInv254_2, c0);
                    c1 = fmaf((float)p[1], kInv254_2, c1);
                    c2 = fmaf((float)p[2], kInv254_2, c2);
                    c3 = fmaf((float)p[3], kInv254_2, c3);
                    const float2 sbv = *reinterpret_cast<const float2*>(sB_ptr + ec + 8 * j);
                    acc[i][j][0] = fmaf(c0 * sa0, sbv.x, acc[i][j][0]);
                    acc[i][j][1] = fmaf(c1 * sa0, sbv.y, acc[i][j][1]);
                    acc[i][j][2] = fmaf(c2 * sa1, sbv.x, acc[i][j][2]);
                    acc[i][j][3] = fmaf(c3 * sa1, sbv.y, acc[i][j][3]);
                }
            }
        }
        if (kt + 1 < nk) split_store_a((kt + 1) & 1, kt + 1);
    }

#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                    make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
        }
}

// BS-Oz1-254 Kb=64 (amortizes I2F + dequant 2x!): 64x64, 128t (2x2 warps of 32x32), 2 blk/SM, 49 KB SMEM
__global__ void __launch_bounds__(128, 2)
k_bsoz1_254_64x64_kb64(int M, int N, int K, const float* __restrict__ A, const int8_t* __restrict__ Bq,
                       const float* __restrict__ Bs, float* __restrict__ C) {
    constexpr int BM = 64, BN = 64, BK = 64, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;  // 4096 B each -> 12 KB A + 12 KB B = 24 KB + 512 B scales
    constexpr int kStage = 3 * kTileA + 3 * kTileB + 512;  // 25088 B, 2 stages = 50176 B (~49 KB)
    extern __shared__ __align__(128) unsigned char sm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int64_t planeB = (int64_t)N * K;

    // 128 threads -> cr = tid >> 2 (0..31), cj = tid & 3 (0..3 -> 16 B chunk)
    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = m0 + cr < M, aok1 = m0 + cr + 32 < M;
    const float* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 16;
    const float* ag1 = A + (int64_t)(aok1 ? m0 + cr + 32 : m0) * K + cj * 16;
    const int8_t* bg0 = Bq + (int64_t)(n0 + cr) * K + cj * 16;
    const int8_t* bg1 = Bq + (int64_t)(n0 + cr + 32) * K + cj * 16;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 32, cj);

    auto stage_a = [&](int st, int p) { return sbase + (unsigned)(st * kStage + p * kTileA); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)(st * kStage + 3 * kTileA + p * kTileB); };
    auto stage_sa = [&](int st) { return reinterpret_cast<float*>(sm + st * kStage + 3 * kTileA + 3 * kTileB); };
    auto stage_sb = [&](int st) { return reinterpret_cast<float*>(sm + st * kStage + 3 * kTileA + 3 * kTileB + 256); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            cp16(stage_b(st, p) + swz0, bg0 + p * planeB + k0, true);
            cp16(stage_b(st, p) + swz1, bg1 + p * planeB + k0, true);
        }
        if (tid < 64) stage_sb(st)[tid] = __ldg(Bs + (int64_t)kt * N + n0 + tid);
        asm volatile("cp.async.commit_group;");
    };

    auto split_store_a = [&](int st, int kt) {
        const int k0 = kt * BK;
        auto do_row = [&](int r_local, bool ok, const float* ag, unsigned swz_o) {
            float4 v[4];
            float am = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                v[c] = ok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + c * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
                am = fmaxf(am, fmaxf(fmaxf(fabsf(v[c].x), fabsf(v[c].y)), fmaxf(fabsf(v[c].z), fabsf(v[c].w))));
            }
            am = fmaxf(am, loup_shfl_xor32(am, 2));
            am = fmaxf(am, loup_shfl_xor32(am, 1));
            const float inv_sc = (am > 1e-30f) ? (127.0f / am) : 0.0f;
            if (cj == 0) stage_sa(st)[r_local] = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 0.0f;
            uint4 q0, q1, q2;
            split4_254(v[0], inv_sc, q0.x, q1.x, q2.x);
            split4_254(v[1], inv_sc, q0.y, q1.y, q2.y);
            split4_254(v[2], inv_sc, q0.z, q1.z, q2.z);
            split4_254(v[3], inv_sc, q0.w, q1.w, q2.w);
            sts128(stage_a(st, 0) + swz_o, q0);
            sts128(stage_a(st, 1) + swz_o, q1);
            sts128(stage_a(st, 2) + swz_o, q2);
        };
        do_row(cr, aok0, ag0, swz0);
        do_row(cr + 32, aok1, ag1, swz1);
    };

    float acc[MI][NJ][4] = {};
    const int g = lane >> 2, t = lane & 3;
    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int er = wm * 32 + g, ec = wn * 32 + 2 * t;
    const int nk = K / BK;

    issue_b(0);
    split_store_a(0, 0);
    constexpr float kInv254 = 1.0f / 254.0f, kInv254_2 = 1.0f / (254.0f * 254.0f);

    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue_b(kt + 1);
        const int st = kt & 1;
        const float* sA_ptr = stage_sa(st);
        const float* sB_ptr = stage_sb(st);
        float sb_reg[NJ][2];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const float2 sbv = *reinterpret_cast<const float2*>(sB_ptr + ec + 8 * j);
            sb_reg[j][0] = sbv.x;
            sb_reg[j][1] = sbv.y;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            int p0[NJ][4] = {}, p1[NJ][4] = {}, p2[NJ][4] = {};
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned a0[4], a1[4], a2[4];
                const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                ldsm4(stage_a(st, 0) + ao, a0);
                ldsm4(stage_a(st, 1) + ao, a1);
                ldsm4(stage_a(st, 2) + ao, a2);
                unsigned b0[2][4], b1[2][4], b2[2][4];
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                    ldsm4(stage_b(st, 0) + bo, b0[jp]);
                    ldsm4(stage_b(st, 1) + bo, b1[jp]);
                    ldsm4(stage_b(st, 2) + bo, b2[jp]);
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    mma16832_s8(p0[j], a0, b0[jp][jb], b0[jp][jb + 1]);
                    mma16832_s8(p1[j], a0, b1[jp][jb], b1[jp][jb + 1]);
                    mma16832_s8(p1[j], a1, b0[jp][jb], b0[jp][jb + 1]);
                    mma16832_s8(p2[j], a0, b2[jp][jb], b2[jp][jb + 1]);
                    mma16832_s8(p2[j], a1, b1[jp][jb], b1[jp][jb + 1]);
                    mma16832_s8(p2[j], a2, b0[jp][jb], b0[jp][jb + 1]);
                }
            }
            const float sa0 = sA_ptr[er + 16 * i], sa1 = sA_ptr[er + 16 * i + 8];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const float c0 = (float)p0[j][0] + fmaf((float)p1[j][0], kInv254, (float)p2[j][0] * kInv254_2);
                const float c1 = (float)p0[j][1] + fmaf((float)p1[j][1], kInv254, (float)p2[j][1] * kInv254_2);
                const float c2 = (float)p0[j][2] + fmaf((float)p1[j][2], kInv254, (float)p2[j][2] * kInv254_2);
                const float c3 = (float)p0[j][3] + fmaf((float)p1[j][3], kInv254, (float)p2[j][3] * kInv254_2);
                acc[i][j][0] = fmaf(c0 * sa0, sb_reg[j][0], acc[i][j][0]);
                acc[i][j][1] = fmaf(c1 * sa0, sb_reg[j][1], acc[i][j][1]);
                acc[i][j][2] = fmaf(c2 * sa1, sb_reg[j][0], acc[i][j][2]);
                acc[i][j][3] = fmaf(c3 * sa1, sb_reg[j][1], acc[i][j][3]);
            }
        }
        if (kt + 1 < nk) split_store_a((kt + 1) & 1, kt + 1);
    }

#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                    make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
        }
}

// =============================================================================
// OPT-IN LOW-PRECISION KERNELS (LOUP_LOW_PRECISION=1)
//   LP1: 1-MMA H(A)*H(B) continuous acc (reuses existing B_H panel!)
//   LP2: 1-MMA H(A)*H(B) + per-32 restart + jam4 (zero MMA truncation bias!)
//   LP3: 2-MMA exact conservative A * H(W) (H*H + L(A)*(H(B)*2^-11), drops L(B)!)
//   LP4: 1-MMA BF16 (no sA scaling -> zero overflow on close contacts!)
//   LP5: 1-MMA TF32 (10-bit mantissa + full FP32 exponent -> zero overflow!)
// =============================================================================
template <int BM, bool JAM>
__global__ void __launch_bounds__(256, BM == 64 ? 3 : 2)
k_lp_1xfp16(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
            float oscale, float* __restrict__ C) {
    constexpr int BN = 128, BK = 32, MI = BM / 32, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK, kStage = kTileA + kTileB;  // 12 KB (64x128) or 16 KB (128x128)
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = m0 + cr < M, aok1 = (BM == 128) && (m0 + cr + 64 < M);
    const float* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const float* ag1 = A + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st) { return sbase + (unsigned)(st * kStage * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + kTileA) * 2); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        cp16(stage_b(st) + swz0, bg0 + k0, true);
        cp16(stage_b(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };
    auto cvt_store_a = [&](int st, int kt) {
        const int k0 = kt * BK;
        auto one = [&](bool ok, const float* ag, unsigned swz_o) {
            float4 v0 = ok ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 v1 = ok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
            __half2 h0 = __floats2half2_rn(v0.x * sA, v0.y * sA);
            __half2 h1 = __floats2half2_rn(v0.z * sA, v0.w * sA);
            __half2 h2 = __floats2half2_rn(v1.x * sA, v1.y * sA);
            __half2 h3 = __floats2half2_rn(v1.z * sA, v1.w * sA);
            uint4 u = make_uint4(*reinterpret_cast<unsigned*>(&h0), *reinterpret_cast<unsigned*>(&h1),
                                 *reinterpret_cast<unsigned*>(&h2), *reinterpret_cast<unsigned*>(&h3));
            sts128(stage_a(st) + swz_o, u);
        };
        one(aok0, ag0, swz0);
        if constexpr (BM == 128) one(aok1, ag1, swz1);
    };

    float acc[MI][NJ][4] = {};
    const int a_row = wm * (16 * MI) + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    issue_b(0);
    cvt_store_a(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue_b(kt + 1);
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh[jp]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4];
                ldsm4(stage_a(st) + swz(a_row + 16 * i, 2 * kk + a_kc), ah);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    if constexpr (JAM) {
                        float d[4] = {};
                        mma16816(d, ah, bh[jp][jb], bh[jp][jb + 1]);
                        jam4(d);
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                    } else {
                        mma16816(acc[i][j], ah, bh[jp][jb], bh[jp][jb + 1]);
                    }
                }
            }
        }
        if (kt + 1 < nk) cvt_store_a((kt + 1) & 1, kt + 1);
    }
    const int er = wm * (16 * MI) + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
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
}

// LP3: 2-MMA Exact Smooth A * H(W) (drops L(B), halves B traffic & SMEM -> 32 KB for 64x128!)
__global__ void __launch_bounds__(256, 2)
k_lp_2mma_ahw(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
              float oscale, float* __restrict__ C) {
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + kTileB;  // 8 KB A + 8 KB B = 16 KB/stage -> 32 KB total!
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + 2 * kTileA) * 2); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        cp16(stage_b(st) + swz0, bg0 + k0, true);
        cp16(stage_b(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };
    auto load_a = [&](int kt, float4 (&ra)[2]) {
        const int k0 = kt * BK;
        ra[0] = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[1] = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto split_a = [&](int st, const float4 (&ra)[2]) {
        uint4 h0, l0;
        split2f(make_float2(ra[0].x, ra[0].y), sA, h0.x, l0.x);
        split2f(make_float2(ra[0].z, ra[0].w), sA, h0.y, l0.y);
        split2f(make_float2(ra[1].x, ra[1].y), sA, h0.z, l0.z);
        split2f(make_float2(ra[1].z, ra[1].w), sA, h0.w, l0.w);
        sts128(stage_a(st, 0) + swz0, h0);
        sts128(stage_a(st, 1) + swz0, l0);
    };
    float acc[MI][NJ][4] = {};
    unsigned accX[MI][NJ][2] = {};
    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    float4 ra_next[2];
    issue_b(0);
    load_a(0, ra_next);
    split_a(0, ra_next);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) { issue_b(kt + 1); load_a(kt + 1, ra_next); }
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4], bc[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh[jp]);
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
                    float d[4] = {};
                    mma16816(d, ah, bh[jp][jb], bh[jp][jb + 1]);
                    jam4(d);
                    for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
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
        if (kt + 1 < nk) split_a((kt + 1) & 1, ra_next);
    }
    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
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
}

// LP4: 1-MMA BF16 (64x128, 256t, 3 blk/SM, 24 KB SMEM — ZERO sA scaling, ZERO close-contact overflow!)
__global__ void __launch_bounds__(256, 3)
k_lp_1xbf16(int M, int N, int K, const float* __restrict__ A, const __nv_bfloat16* __restrict__ B,
            float* __restrict__ C) {
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK, kStage = kTileA + kTileB;  // 12 KB/stage -> 24 KB
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const __nv_bfloat16* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __nv_bfloat16* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st) { return sbase + (unsigned)(st * kStage * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + kTileA) * 2); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        cp16(stage_b(st) + swz0, bg0 + k0, true);
        cp16(stage_b(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };
    auto cvt_store_a = [&](int st, int kt) {
        const int k0 = kt * BK;
        float4 v0 = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v0.x, v0.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v0.z, v0.w);
        __nv_bfloat162 h2 = __floats2bfloat162_rn(v1.x, v1.y);
        __nv_bfloat162 h3 = __floats2bfloat162_rn(v1.z, v1.w);
        uint4 u = make_uint4(*reinterpret_cast<unsigned*>(&h0), *reinterpret_cast<unsigned*>(&h1),
                             *reinterpret_cast<unsigned*>(&h2), *reinterpret_cast<unsigned*>(&h3));
        sts128(stage_a(st) + swz0, u);
    };

    float acc[MI][NJ][4] = {};
    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    issue_b(0);
    cvt_store_a(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue_b(kt + 1);
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh[jp]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4];
                ldsm4(stage_a(st) + swz(a_row + 16 * i, 2 * kk + a_kc), ah);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    mma16816_bf16(acc[i][j], ah, bh[jp][jb], bh[jp][jb + 1]);
                }
            }
        }
        if (kt + 1 < nk) cvt_store_a((kt + 1) & 1, kt + 1);
    }
    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                    make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
        }
}

// LP5: 1-MMA TF32 (64x128, 256t, 2 blk/SM, 48 KB SMEM, BK=16 — 10-bit mantissa + full FP32 range!)
__global__ void __launch_bounds__(256, 2)
k_lp_1xtf32(int M, int N, int K, const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C) {
    constexpr int BM = 64, BN = 128, BK = 16, MI = 2, NJ = 4;
    // Stage: A [64][16] FP32 = 4 KB, B [128][16] FP32 = 8 KB -> 12 KB/stage -> 24 KB total!
    constexpr int kStageB = (BM * BK + BN * BK) * 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int cr = tid >> 2, cj = tid & 3;  // cr in 0..63, cj in 0..3 (4 floats = 16 B)
    const bool aok = m0 + cr < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 4;
    const float* bg0 = B + (int64_t)(n0 + cr) * K + cj * 4;
    const float* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 4;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st) { return sbase + (unsigned)(st * kStageB); };
    auto stage_b = [&](int st) { return sbase + (unsigned)(st * kStageB + BM * BK * 4); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        cp16(stage_a(st) + swz0, ag + k0, aok);
        cp16(stage_b(st) + swz0, bg0 + k0, true);
        cp16(stage_b(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4] = {};
    const int g = lane >> 2, t = lane & 3;
    const int nk = K / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        const int st = kt & 1;
        const unsigned char* sA_st = hsm + st * kStageB;
        const unsigned char* sB_st = hsm + st * kStageB + BM * BK * 4;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_base = kk * 8;
            unsigned b_tf[NJ][2];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int br = wn * 32 + 8 * j + g;
                const int j0 = (k_base + t) >> 2, j1 = (k_base + t + 4) >> 2;
                const float f0 = *reinterpret_cast<const float*>(sB_st + swz(br, j0) + ((k_base + t) & 3) * 4);
                const float f1 = *reinterpret_cast<const float*>(sB_st + swz(br, j1) + ((k_base + t + 4) & 3) * 4);
                b_tf[j][0] = cvt_tf32(f0);
                b_tf[j][1] = cvt_tf32(f1);
            }
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const int r0 = wm * 32 + 16 * i + g, r1 = r0 + 8;
                const int j0 = (k_base + t) >> 2, j1 = (k_base + t + 4) >> 2;
                unsigned a_tf[4];
                a_tf[0] = cvt_tf32(*reinterpret_cast<const float*>(sA_st + swz(r0, j0) + ((k_base + t) & 3) * 4));
                a_tf[1] = cvt_tf32(*reinterpret_cast<const float*>(sA_st + swz(r1, j0) + ((k_base + t) & 3) * 4));
                a_tf[2] = cvt_tf32(*reinterpret_cast<const float*>(sA_st + swz(r0, j1) + ((k_base + t + 4) & 3) * 4));
                a_tf[3] = cvt_tf32(*reinterpret_cast<const float*>(sA_st + swz(r1, j1) + ((k_base + t + 4) & 3) * 4));
#pragma unroll
                for (int j = 0; j < NJ; ++j) mma1688_tf32(acc[i][j], a_tf, b_tf[j][0], b_tf[j][1]);
            }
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
            for (int j = 0; j < NJ; ++j)
                *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                    make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
        }
}

template <class Fn>
double bench_us(Fn&& fn, int warmup, int iters, cudaStream_t st) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(e1, st));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return (double)ms * 1000.0 / (double)iters;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (cc %d.%d, %d SMs, %.1f MB L2, maxSMEM/optin=%zu KB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerBlockOptin / 1024);

    auto set48 = [](auto fn) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100)); };
    auto setDyn = [](auto fn, int b) {
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    set48(k_ref_h2f_128x64<false>);
    set48(k_ref_h2f_128x64<true>);
    set48(k_ref_h2f_64x128_256S);
    set48(k_bsoz1_254_kb32<64>);
    setDyn(k_bsoz1_254_kb32<128>, 51200);
    setDyn(k_bsoz1_254_64x64_kb64, 50176);
    set48(k_lp_1xfp16<64, false>);
    set48(k_lp_1xfp16<64, true>);
    set48(k_lp_1xfp16<128, false>);
    set48(k_lp_2mma_ahw);
    set48(k_lp_1xbf16);
    set48(k_lp_1xtf32);

    cudaStream_t st;
    CK(cudaStreamCreate(&st));

    // === GATE A: Accuracy & signed bias vs exact FP64 (M=512, N=512, K=512) ===
    {
        printf("\n=== GATE A: ACCURACY & SIGNED BIAS VS EXACT FP64 (M=512, N=512, K=512) ===\n");
        const int M = 512, N = 512, K = 512;
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> hA((size_t)M * K), hB((size_t)N * K);
        for (auto& v : hA) v = dist(rng) * 2.0f;
        for (auto& v : hB) v = dist(rng) * 0.5f;
        std::vector<double> ref64((size_t)M * N, 0.0);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double)hA[(size_t)r * K + k] * (double)hB[(size_t)c * K + k];
                ref64[(size_t)r * N + c] = s;
            }

        float *dA, *dBf, *dC, *dBs32, *dBs64;
        __half* dBh2;
        __nv_bfloat16* dBbf;
        int8_t *dBq32, *dBq64;
        CK(cudaMalloc(&dA, (size_t)M * K * sizeof(float)));
        CK(cudaMalloc(&dBf, (size_t)N * K * sizeof(float)));
        CK(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));
        CK(cudaMalloc(&dBh2, 2ull * N * K * sizeof(__half)));
        CK(cudaMalloc(&dBbf, (size_t)N * K * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dBq32, 3ull * N * K));
        CK(cudaMalloc(&dBq64, 3ull * N * K));
        CK(cudaMalloc(&dBs32, (size_t)(K / 32) * N * sizeof(float)));
        CK(cudaMalloc(&dBs64, (size_t)(K / 64) * N * sizeof(float)));
        CK(cudaMemcpy(dA, hA.data(), (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dBf, hB.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice));

        const float sA = 1024.0f, sB = 32768.0f, os = 1.0f / (sA * sB);
        pack_h2_kernel<<<(unsigned)(((int64_t)N * K + 255) / 256), 256, 0, st>>>(N, K, dBf, sB, dBh2);
        pack_bf16_kernel<<<(unsigned)(((int64_t)N * K + 255) / 256), 256, 0, st>>>((int64_t)N * K, dBf, dBbf);
        pack_oz1_254_b_kernel<32><<<dim3(N, K / 32), 32, 0, st>>>(N, K, dBf, dBq32, dBs32);
        pack_oz1_254_b_kernel<64><<<dim3(N, K / 64), 64, 0, st>>>(N, K, dBf, dBq64, dBs64);
        CK(cudaStreamSynchronize(st));

        auto score = [&](const char* name) {
            CK(cudaStreamSynchronize(st));
            std::vector<float> got((size_t)M * N);
            CK(cudaMemcpy(got.data(), dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
            double num = 0.0, den = 0.0, bias = 0.0, maxe = 0.0;
            for (size_t i = 0; i < ref64.size(); ++i) {
                double d = (double)got[i] - ref64[i];
                num += d * d;
                den += ref64[i] * ref64[i];
                bias += (ref64[i] >= 0.0 ? 1.0 : -1.0) * d;
                maxe = std::max(maxe, fabs(d));
            }
            double rms = sqrt(den / (double)ref64.size());
            double rel = sqrt(num / (den + 1e-30));
            double rbias = bias / ((double)ref64.size() * (rms + 1e-30));
            printf("  %-22s | rel_L2=%9.2e | max_err=%9.2e | rel_signed_bias=%+9.2e\n", name, rel, maxe, rbias);
        };

        k_ref_h2f_128x64<false><<<dim3(N / 64, M / 128), 128, 49152, st>>>(M, N, K, dA, sA, dBh2, os, dC);
        score("Ref_h2f_128x64_stk");
        k_ref_h2f_64x128_256S<<<dim3(N / 128, M / 64), 256, 49152, st>>>(M, N, K, dA, sA, dBh2, os, dC);
        score("Ref_h2f_64x128_256S");
        k_bsoz1_254_kb32<64><<<dim3(N / 128, M / 64), 256, 2 * 19200, st>>>(M, N, K, dA, dBq32, dBs32, dC);
        score("BS_Oz1_254_64x128_k32");
        k_bsoz1_254_kb32<128><<<dim3(N / 128, M / 128), 256, 2 * 25600, st>>>(M, N, K, dA, dBq32, dBs32, dC);
        score("BS_Oz1_254_128x128_k32");
        k_bsoz1_254_64x64_kb64<<<dim3(N / 64, M / 64), 128, 2 * 25088, st>>>(M, N, K, dA, dBq64, dBs64, dC);
        score("BS_Oz1_254_64x64_k64");
        k_lp_1xfp16<64, false><<<dim3(N / 128, M / 64), 256, 24576, st>>>(M, N, K, dA, sA, dBh2, os, dC);
        score("LP1_1xFP16_64x128");
        k_lp_1xfp16<128, false><<<dim3(N / 128, M / 128), 256, 32768, st>>>(M, N, K, dA, sA, dBh2, os, dC);
        score("LP1_1xFP16_128x128");
        k_lp_1xfp16<64, true><<<dim3(N / 128, M / 64), 256, 24576, st>>>(M, N, K, dA, sA, dBh2, os, dC);
        score("LP2_1xFP16_jam_64x128");
        k_lp_2mma_ahw<<<dim3(N / 128, M / 64), 256, 32768, st>>>(M, N, K, dA, sA, dBh2, os, dC);
        score("LP3_2MMA_AHW_64x128");
        k_lp_1xbf16<<<dim3(N / 128, M / 64), 256, 24576, st>>>(M, N, K, dA, dBbf, dC);
        score("LP4_1xBF16_64x128");
        k_lp_1xtf32<<<dim3(N / 128, M / 64), 256, 24576, st>>>(M, N, K, dA, dBf, dC);
        score("LP5_1xTF32_64x128");

        CK(cudaFree(dA)); CK(cudaFree(dBf)); CK(cudaFree(dC)); CK(cudaFree(dBh2));
        CK(cudaFree(dBbf)); CK(cudaFree(dBq32)); CK(cudaFree(dBq64)); CK(cudaFree(dBs32)); CK(cudaFree(dBs64));
    }

    // === TIMING SUITE: MH-1 W_2/W_lin + OMAT-0 L1 shapes ===
    {
        printf("\n=== TIMING BENCHMARK (us, sustained 80 iters) ===\n");
        struct Shape { const char* name; int M, N, K; } shapes[] = {
            {"MH1_W2_5k_512",    5000,  512,  512},
            {"MH1_W2_15k_512",  15000,  512,  512},
            {"MH1_W2_25k_512",  25000,  512,  512},
            {"MH1_W2_35k_512",  35000,  512,  512},
            {"MH1_L1f_5k_2048",  5000, 2048,  256},
            {"MH1_L1b_5k_256",   5000,  256, 2048},
            {"OMAT_L1f_25k_128",25000,  128,  384},
            {"OMAT_L1f_35k_128",35000,  128,  256},
            {"OMAT_L1b_35k_256",35000,  256,  128},
        };
        float *dA, *dBf, *dC, *dBs32, *dBs64;
        __half* dBh2;
        __nv_bfloat16* dBbf;
        int8_t *dBq32, *dBq64;
        CK(cudaMalloc(&dA, 35000ull * 512 * sizeof(float)));
        CK(cudaMalloc(&dBf, 2048ull * 2048 * sizeof(float)));
        CK(cudaMalloc(&dC, 35000ull * 512 * sizeof(float)));
        CK(cudaMalloc(&dBh2, 2ull * 2048 * 2048 * sizeof(__half)));
        CK(cudaMalloc(&dBbf, 2048ull * 2048 * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dBq32, 3ull * 2048 * 2048));
        CK(cudaMalloc(&dBq64, 3ull * 2048 * 2048));
        CK(cudaMalloc(&dBs32, 64ull * 2048 * sizeof(float)));
        CK(cudaMalloc(&dBs64, 32ull * 2048 * sizeof(float)));
        CK(cudaMemset(dA, 0x3c, 35000ull * 512 * sizeof(float)));
        CK(cudaMemset(dBf, 0x3c, 2048ull * 2048 * sizeof(float)));
        CK(cudaMemset(dBh2, 0x38, 2ull * 2048 * 2048 * sizeof(__half)));
        CK(cudaMemset(dBbf, 0x3f, 2048ull * 2048 * sizeof(__nv_bfloat16)));
        CK(cudaMemset(dBq32, 0x11, 3ull * 2048 * 2048));
        CK(cudaMemset(dBq64, 0x11, 3ull * 2048 * 2048));
        CK(cudaMemset(dBs32, 0x3c, 64ull * 2048 * sizeof(float)));
        CK(cudaMemset(dBs64, 0x3c, 32ull * 2048 * sizeof(float)));
        CK(cudaDeviceSynchronize());

        printf("  %-16s | %7s | %7s | %7s | %7s | %7s | %7s | %7s | %7s | %7s | %7s | %7s\n",
               "Shape", "H2_128", "H2_64S", "Oz64_32", "Oz128", "Oz64_64", "1xFP16", "1xF128", "1xF_jam", "2MMA", "1xBF16", "1xTF32");
        printf("  -----------------+---------+---------+---------+---------+---------+---------+---------+---------+---------+---------+--------\n");

        const float sA = 1024.f, os = 1.f / (1024.f * 32768.f);
        for (auto sh : shapes) {
            int M = sh.M, N = sh.N, K = sh.K;
            double t0 = bench_us([&]() { k_ref_h2f_128x64<true><<<dim3((N+63)/64, (M+127)/128), 128, 49152, st>>>(M, N, K, dA, sA, dBh2, os, dC); }, 15, 80, st);
            double t1 = bench_us([&]() { k_ref_h2f_64x128_256S<<<dim3((N+127)/128, (M+63)/64), 256, 49152, st>>>(M, N, K, dA, sA, dBh2, os, dC); }, 15, 80, st);
            double t2 = bench_us([&]() { k_bsoz1_254_kb32<64><<<dim3((N+127)/128, (M+63)/64), 256, 2 * 19200, st>>>(M, N, K, dA, dBq32, dBs32, dC); }, 15, 80, st);
            double t3 = bench_us([&]() { k_bsoz1_254_kb32<128><<<dim3((N+127)/128, (M+127)/128), 256, 2 * 25600, st>>>(M, N, K, dA, dBq32, dBs32, dC); }, 15, 80, st);
            double t4 = bench_us([&]() { k_bsoz1_254_64x64_kb64<<<dim3((N+63)/64, (M+63)/64), 128, 2 * 25088, st>>>(M, N, K, dA, dBq64, dBs64, dC); }, 15, 80, st);
            double t5 = bench_us([&]() { k_lp_1xfp16<64, false><<<dim3((N+127)/128, (M+63)/64), 256, 24576, st>>>(M, N, K, dA, sA, dBh2, os, dC); }, 15, 80, st);
            double t6 = bench_us([&]() { k_lp_1xfp16<128, false><<<dim3((N+127)/128, (M+127)/128), 256, 32768, st>>>(M, N, K, dA, sA, dBh2, os, dC); }, 15, 80, st);
            double t7 = bench_us([&]() { k_lp_1xfp16<64, true><<<dim3((N+127)/128, (M+63)/64), 256, 24576, st>>>(M, N, K, dA, sA, dBh2, os, dC); }, 15, 80, st);
            double t8 = bench_us([&]() { k_lp_2mma_ahw<<<dim3((N+127)/128, (M+63)/64), 256, 32768, st>>>(M, N, K, dA, sA, dBh2, os, dC); }, 15, 80, st);
            double t9 = bench_us([&]() { k_lp_1xbf16<<<dim3((N+127)/128, (M+63)/64), 256, 24576, st>>>(M, N, K, dA, dBbf, dC); }, 15, 80, st);
            double t10 = bench_us([&]() { k_lp_1xtf32<<<dim3((N+127)/128, (M+63)/64), 256, 24576, st>>>(M, N, K, dA, dBf, dC); }, 15, 80, st);
            printf("  %-16s | %7.1f | %7.1f | %7.1f | %7.1f | %7.1f | %7.1f | %7.1f | %7.1f | %7.1f | %7.1f | %7.1f\n",
                   sh.name, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10);
        }

        CK(cudaFree(dA)); CK(cudaFree(dBf)); CK(cudaFree(dC)); CK(cudaFree(dBh2));
        CK(cudaFree(dBbf)); CK(cudaFree(dBq32)); CK(cudaFree(dBq64)); CK(cudaFree(dBs32)); CK(cudaFree(dBs64));
    }

    CK(cudaStreamDestroy(st));
    return 0;
}

#else
#include <cstdio>
int main() {
    printf("bench_bsoz1_254: CUDA-only benchmark.\n");
    return 0;
}
#endif
