#include "l1_op_fuse.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace loup {

int l1_op_fuse_env_mode(int default_mode) {
    const char* e = std::getenv("LOUP_LP_L1_OP_FUSE");
    if (!e || !e[0]) return default_mode;
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) return 0;
    if (std::strcmp(e, "1") == 0 || std::strcmp(e, "b16") == 0 || std::strcmp(e, "fp16") == 0 ||
        std::strcmp(e, "on") == 0)
        return 1;
    if (std::strcmp(e, "2") == 0 || std::strcmp(e, "b8") == 0 || std::strcmp(e, "fp32") == 0 ||
        std::strcmp(e, "exact") == 0)
        return 2;
    return default_mode;
}

#if !defined(LOUP_HIP)

namespace {

constexpr int kSmemB16 = 81920 + 2304;  // 84,224 B (82.25 KB; leaves >15 KB headroom on 99 KB GPUs)
constexpr int kSmemB8  = 98304 + 1792;  // 100,096 B (97.75 KB; +1024 B sm_120 static = 101,120 <= 101,376 B)

// =============================================================================
// Low-Level 1x8-Warp Tensor-Core Primitives (verbatim from src/hgemm2_tiles.cuh)
// =============================================================================
__device__ __forceinline__ int swz(int r, int j) { return r * 64 + ((j ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void cp16(unsigned s, const void* g, bool full) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "r"(full ? 16 : 0));
}

__device__ __forceinline__ void sts128(unsigned addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void ldsm4(unsigned addr, unsigned (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// =============================================================================
// Verbatim ae0a447b65f4fcd4 Symmetric Contraction Body (src/generated_generic.cu)
// =============================================================================
__device__ __forceinline__ void ae0a_eval(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7,
    float x8, float x9, float x10, float x11, float x12, float x13, float x14, float x15,
    const float* __restrict__ wr, int C,
    float& y0_out, float& tu_out, float (&dx)[16]) {
    const float x0_2 = x0 * x0;
    const float sq1 = x1 * x1, sq2 = x2 * x2, sq3 = x3 * x3;
    const float sq4 = x4 * x4, sq5 = x5 * x5, sq6 = x6 * x6, sq7 = x7 * x7, sq8 = x8 * x8;
    const float sq9 = x9 * x9, sq10 = x10 * x10, sq11 = x11 * x11, sq12 = x12 * x12,
                sq13 = x13 * x13, sq14 = x14 * x14, sq15 = x15 * x15;
    const float N1 = 0x1.279a740000000p-1f * (sq1 + sq2 + sq3);
    const float N2 = 0x1.c9f25c0000000p-2f * (sq4 + sq5 + sq6 + sq7 + sq8);
    const float N3 = 0x1.83091e0000000p-2f * (sq9 + sq10 + sq11 + sq12 + sq13 + sq14 + sq15);
    const float w0 = __ldg(wr + 0 * C), w1 = __ldg(wr + 1 * C), w2 = __ldg(wr + 2 * C);
    const float w3 = __ldg(wr + 3 * C), w4 = __ldg(wr + 4 * C), w5 = __ldg(wr + 5 * C);
    const float w6 = __ldg(wr + 6 * C), w7 = __ldg(wr + 7 * C), w8 = __ldg(wr + 8 * C);
    const float P1 = w0 * x0;
    const float P2 = fmaf(w7, N3, fmaf(w5, N2, fmaf(w3, N1, w1 * x0_2)));
    float dx0 = fmaf(w8, N3, fmaf(w6, N2, fmaf(w4, N1, fmaf(3.0f * w2, x0_2, fmaf(2.0f * w1, x0, w0)))));
    const float s1 = 0x1.279a740000000p+0f * fmaf(w4, x0, w3);
    const float s2 = 0x1.c9f25c0000000p-1f * fmaf(w6, x0, w5);
    const float s3 = 0x1.83091e0000000p-1f * fmaf(w8, x0, w7);
    float dx1 = s1 * x1, dx2 = s1 * x2, dx3 = s1 * x3;
    float dx4 = s2 * x4, dx5 = s2 * x5, dx6 = s2 * x6, dx7 = s2 * x7, dx8 = s2 * x8;
    float dx9 = s3 * x9, dx10 = s3 * x10, dx11 = s3 * x11, dx12 = s3 * x12,
          dx13 = s3 * x13, dx14 = s3 * x14, dx15 = s3 * x15;
    {
        const float a9 = __ldg(wr + 9 * C) * 0x1.c9f25c0000000p-2f;
        const float k9_0 = a9 * 0x1.a20bd80000000p-2f, k9_1 = a9 * 0x1.6a09e60000000p-1f,
                    k9_2 = a9 * 0x1.a20bd80000000p-1f, k9_3 = a9 * 0x1.6a09e60000000p+0f,
                    k9_4 = a9 * 0x1.a20bd80000000p+0f;
        const float p9_2_6 = x2 * x6, kx9_2_6 = k9_2 * x6, kx9_3_1 = k9_3 * x1,
                    kx9_3_2 = k9_3 * x2, kx9_3_3 = k9_3 * x3;
        dx1 = fmaf(kx9_3_3, x4, fmaf(kx9_3_2, x5, fmaf(-kx9_3_1, x8, fmaf(-kx9_2_6, x1, dx1))));
        dx2 = fmaf(kx9_3_3, x7, fmaf(k9_4, p9_2_6, fmaf(kx9_3_1, x5, dx2)));
        dx3 = fmaf(kx9_3_3, x8, fmaf(-kx9_2_6, x3, fmaf(kx9_3_2, x7, fmaf(kx9_3_1, x4, dx3))));
        dx4 = fmaf(kx9_3_3, x1, dx4);
        dx5 = fmaf(kx9_3_1, x2, dx5);
        dx6 = fmaf(-k9_0, sq3, fmaf(k9_2, sq2, fmaf(-k9_0, sq1, dx6)));
        dx7 = fmaf(kx9_3_3, x2, dx7);
        dx8 = fmaf(k9_1, sq3, fmaf(-k9_1, sq1, dx8));
    }
    {
        const float a10 = __ldg(wr + 10 * C) * 0x1.c9f25c0000000p-2f;
        const float k10_0 = a10 * 0x1.9a83640000000p-1f, k10_1 = a10 * 0x1.6383d20000000p+0f,
                    k10_2 = a10 * 0x1.9a83640000000p+0f, k10_3 = a10 * 0x1.6383d20000000p+1f,
                    k10_4 = a10 * 0x1.9a83640000000p+1f;
        const float kx10_2_6 = k10_2 * x6, kx10_3_5 = k10_3 * x5,
                    kx10_3_7 = k10_3 * x7, kx10_4_6 = k10_4 * x6;
        dx4 = fmaf(kx10_3_7, x5, fmaf(-kx10_4_6, x4, dx4));
        dx5 = fmaf(-kx10_3_5, x8, fmaf(kx10_2_6, x5, fmaf(kx10_3_7, x4, dx5)));
        dx6 = fmaf(-k10_2, sq8, fmaf(k10_0, sq7, fmaf(k10_2, sq6, fmaf(k10_0, sq5, fmaf(-k10_2, sq4, dx6)))));
        dx7 = fmaf(kx10_3_7, x8, fmaf(kx10_2_6, x7, fmaf(kx10_3_5, x4, dx7)));
        dx8 = fmaf(k10_1, sq7, fmaf(-kx10_4_6, x8, fmaf(-k10_1, sq5, dx8)));
    }
    {
        const float a11 = __ldg(wr + 11 * C) * 0x1.c9f25c0000000p-2f;
        const float k11_0 = a11 * 0x1.3c03660000000p-3f, k11_1 = a11 * 0x1.83091e0000000p-2f,
                    k11_2 = a11 * 0x1.f3a92c0000000p-2f;
        const float k11_3 = a11 * 0x1.11acee0000000p-1f, k11_4 = a11 * 0x1.31fa800000000p-1f,
                    k11_5 = a11 * 0x1.3c03660000000p-1f, k11_6 = a11 * 0x1.4f2ec40000000p-1f;
        const float p11_1_5 = x1 * x5, p11_1_7 = x1 * x7, p11_1_11 = x1 * x11, p11_1_13 = x1 * x13;
        const float p11_2_12 = x2 * x12, p11_3_5 = x3 * x5, p11_3_7 = x3 * x7, p11_3_11 = x3 * x11;
        const float p11_3_13 = x3 * x13, p11_5_11 = x5 * x11, p11_7_13 = x7 * x13;
        const float kx11_0_4 = k11_0 * x4, kx11_0_8 = k11_0 * x8, kx11_1_12 = k11_1 * x12, kx11_2_2 = k11_2 * x2;
        const float kx11_2_10 = k11_2 * x10, kx11_2_14 = k11_2 * x14, kx11_3_6 = k11_3 * x6, kx11_4_4 = k11_4 * x4;
        const float kx11_4_8 = k11_4 * x8, kx11_4_9 = k11_4 * x9, kx11_4_15 = k11_4 * x15,
                    kx11_5_2 = k11_5 * x2, kx11_6_6 = k11_6 * x6;
        dx1 = fmaf(kx11_0_8, x11, fmaf(kx11_4_9, x8, fmaf(kx11_2_10, x7, fmaf(kx11_3_6, x11, fmaf(-kx11_2_14, x5, fmaf(-kx11_1_12, x5, fmaf(-kx11_4_4, x15, fmaf(-kx11_0_4, x13, dx1))))))));
        dx2 = fmaf(kx11_2_14, x8, fmaf(k11_5, p11_7_13, fmaf(kx11_6_6, x12, fmaf(k11_5, p11_5_11, fmaf(kx11_2_10, x4, dx2)))));
        dx3 = fmaf(kx11_4_8, x15, fmaf(-kx11_0_8, x13, fmaf(kx11_2_14, x7, fmaf(-kx11_1_12, x7, fmaf(kx11_3_6, x13, fmaf(kx11_2_10, x5, fmaf(-kx11_0_4, x11, fmaf(kx11_4_9, x4, dx3))))))));
        dx4 = fmaf(-k11_0, p11_3_11, fmaf(kx11_4_9, x3, fmaf(kx11_2_10, x2, fmaf(-kx11_4_15, x1, fmaf(-k11_0, p11_1_13, dx4)))));
        dx5 = fmaf(kx11_2_10, x3, fmaf(kx11_5_2, x11, fmaf(-kx11_2_14, x1, fmaf(-kx11_1_12, x1, dx5))));
        dx6 = fmaf(k11_3, p11_3_13, fmaf(k11_6, p11_2_12, fmaf(k11_3, p11_1_11, dx6)));
        dx7 = fmaf(kx11_2_14, x3, fmaf(-kx11_1_12, x3, fmaf(kx11_5_2, x13, fmaf(kx11_2_10, x1, dx7))));
        dx8 = fmaf(kx11_4_15, x3, fmaf(-k11_0, p11_3_13, fmaf(kx11_2_14, x2, fmaf(k11_0, p11_1_11, fmaf(kx11_4_9, x1, dx8)))));
        dx9 = fmaf(kx11_4_4, x3, fmaf(kx11_4_8, x1, dx9));
        dx10 = fmaf(k11_2, p11_3_5, fmaf(kx11_2_2, x4, fmaf(k11_2, p11_1_7, dx10)));
        dx11 = fmaf(-kx11_0_4, x3, fmaf(kx11_5_2, x5, fmaf(kx11_0_8, x1, fmaf(kx11_3_6, x1, dx11))));
        dx12 = fmaf(-k11_1, p11_3_7, fmaf(kx11_6_6, x2, fmaf(-k11_1, p11_1_5, dx12)));
        dx13 = fmaf(-kx11_0_8, x3, fmaf(kx11_3_6, x3, fmaf(kx11_5_2, x7, fmaf(-kx11_0_4, x1, dx13))));
        dx14 = fmaf(k11_2, p11_3_7, fmaf(kx11_2_2, x8, fmaf(-k11_2, p11_1_5, dx14)));
        dx15 = fmaf(kx11_4_8, x3, fmaf(-kx11_4_4, x1, dx15));
    }
    {
        const float a12 = __ldg(wr + 12 * C) * 0x1.c9f25c0000000p-2f;
        const float k12_0 = a12 * 0x1.3c03660000000p-2f, k12_1 = a12 * 0x1.4f2ec40000000p-2f,
                    k12_2 = a12 * 0x1.83091e0000000p-2f, k12_3 = a12 * 0x1.bee9060000000p-2f;
        const float k12_4 = a12 * 0x1.f3a92c0000000p-2f, k12_5 = a12 * 0x1.1751a40000000p-1f,
                    k12_6 = a12 * 0x1.31fa800000000p-1f, k12_7 = a12 * 0x1.4f2ec40000000p-1f;
        const float k12_8 = a12 * 0x1.83091e0000000p-1f, k12_9 = a12 * 0x1.8b043e0000000p-1f,
                    k12_10 = a12 * 0x1.bee9060000000p-1f, k12_11 = a12 * 0x1.f3a92c0000000p-1f,
                    k12_12 = a12 * 0x1.1751a40000000p+0f;
        const float p12_4_10 = x4 * x10, p12_4_11 = x4 * x11, p12_5_11 = x5 * x11,
                    p12_6_12 = x6 * x12, p12_7_13 = x7 * x13, p12_8_11 = x8 * x11, p12_8_14 = x8 * x14;
        const float kx12_0_12 = k12_0 * x12, kx12_4_9 = k12_4 * x9, kx12_4_13 = k12_4 * x13, kx12_4_15 = k12_4 * x15;
        const float kx12_6_5 = k12_6 * x5, kx12_6_7 = k12_6 * x7, kx12_6_10 = k12_6 * x10, kx12_6_14 = k12_6 * x14;
        const float kx12_7_6 = k12_7 * x6, kx12_8_13 = k12_8 * x13, kx12_9_5 = k12_9 * x5,
                    kx12_9_7 = k12_9 * x7, kx12_9_9 = k12_9 * x9, kx12_9_15 = k12_9 * x15;
        const float kx12_11_12 = k12_11 * x12, kx12_12_6 = k12_12 * x6;
        dx4 = fmaf(kx12_4_15, x11, fmaf(kx12_8_13, x11, fmaf(-kx12_11_12, x10, fmaf(-kx12_4_9, x13, dx4))));
        dx5 = fmaf(-kx12_6_14, x11, fmaf(kx12_0_12, x11, fmaf(-kx12_9_15, x10, fmaf(kx12_6_10, x13, fmaf(kx12_9_9, x14, dx5)))));
        dx6 = fmaf(-k12_5, sq15, fmaf(k12_1, sq13, fmaf(k12_3, sq12, fmaf(k12_1, sq11, fmaf(-k12_5, sq9, dx6)))));
        dx7 = fmaf(kx12_9_15, x14, fmaf(kx12_6_14, x13, fmaf(kx12_0_12, x13, fmaf(kx12_6_10, x11, fmaf(kx12_9_9, x10, dx7)))));
        dx8 = fmaf(-kx12_4_15, x13, fmaf(k12_2, sq13, fmaf(-kx12_11_12, x14, fmaf(-k12_2, sq11, fmaf(-kx12_4_9, x11, dx8)))));
        dx9 = fmaf(-k12_4, p12_8_11, fmaf(kx12_9_7, x10, fmaf(-kx12_12_6, x9, fmaf(kx12_9_5, x14, fmaf(-kx12_4_13, x4, dx9)))));
        dx10 = fmaf(kx12_6_7, x11, fmaf(kx12_9_9, x7, fmaf(-kx12_9_5, x15, fmaf(kx12_6_5, x13, fmaf(-kx12_11_12, x4, dx10)))));
        dx11 = fmaf(-k12_8, p12_8_11, fmaf(-kx12_4_9, x8, fmaf(kx12_6_7, x10, fmaf(kx12_7_6, x11, fmaf(-kx12_6_5, x14, fmaf(kx12_0_12, x5, fmaf(kx12_4_15, x4, fmaf(kx12_8_13, x4, dx11))))))));
        dx12 = fmaf(-k12_11, p12_8_14, fmaf(k12_0, p12_7_13, fmaf(k12_10, p12_6_12, fmaf(k12_0, p12_5_11, fmaf(-k12_11, p12_4_10, dx12)))));
        dx13 = fmaf(-kx12_4_15, x8, fmaf(kx12_8_13, x8, fmaf(kx12_6_7, x14, fmaf(kx12_0_12, x7, fmaf(kx12_7_6, x13, fmaf(kx12_6_5, x10, fmaf(k12_8, p12_4_11, fmaf(-kx12_4_9, x4, dx13))))))));
        dx14 = fmaf(-kx12_11_12, x8, fmaf(kx12_9_7, x15, fmaf(kx12_6_7, x13, fmaf(-kx12_6_5, x11, fmaf(kx12_9_9, x5, dx14)))));
        dx15 = fmaf(-kx12_4_13, x8, fmaf(kx12_9_7, x14, fmaf(-kx12_12_6, x15, fmaf(-kx12_9_5, x10, fmaf(k12_4, p12_4_11, dx15)))));
    }
    float t_u = dx0 * x0;
    t_u = fmaf(dx1, x1, t_u); t_u = fmaf(dx2, x2, t_u); t_u = fmaf(dx3, x3, t_u); t_u = fmaf(dx4, x4, t_u);
    t_u = fmaf(dx5, x5, t_u); t_u = fmaf(dx6, x6, t_u); t_u = fmaf(dx7, x7, t_u); t_u = fmaf(dx8, x8, t_u);
    t_u = fmaf(dx9, x9, t_u); t_u = fmaf(dx10, x10, t_u); t_u = fmaf(dx11, x11, t_u); t_u = fmaf(dx12, x12, t_u);
    t_u = fmaf(dx13, x13, t_u); t_u = fmaf(dx14, x14, t_u); t_u = fmaf(dx15, x15, t_u);
    y0_out = fmaf(2.0f, P1, t_u + P2) * 0x1.5555560000000p-2f;
    tu_out = t_u;
    dx[0] = dx0; dx[1] = dx1; dx[2] = dx2; dx[3] = dx3;
    dx[4] = dx4; dx[5] = dx5; dx[6] = dx6; dx[7] = dx7;
    dx[8] = dx8; dx[9] = dx9; dx[10] = dx10; dx[11] = dx11;
    dx[12] = dx12; dx[13] = dx13; dx[14] = dx14; dx[15] = dx15;
}

// In-register M^(2) and M^(3) CG-to-STF fold (verbatim from src/generic.cu dlin_cg_fold_kernel, R5 #6 LOUP_LP_Q_H16)
__device__ __forceinline__ void cg_fold_dlin23(float (&dx)[16]) {
    {
        const float g0 = dx[4], g1 = dx[5], g2 = dx[6], g3 = dx[7], g4 = dx[8];
        dx[4] = -0x1.0000000000000p-1f * g2 - 0x1.bb67ae0000000p-1f * g4;
        dx[5] =  0x1.bb67ae0000000p-1f * g1;
        dx[6] =  0x1.bb67ae0000000p-1f * g0;
        dx[7] =  g2;
        dx[8] =  0x1.bb67ae0000000p-1f * g3;
    }
    {
        const float g0 = dx[9], g1 = dx[10], g2 = dx[11], g3 = dx[12],
                    g4 = dx[13], g5 = dx[14], g6 = dx[15];
        dx[9]  = -0x1.94c5840000000p-1f * g0 - 0x1.3988e20000000p-1f * g2;
        dx[10] = -0x1.0000000000000p-1f * g3 - 0x1.4a7e9c0000000p-1f * g5;
        dx[11] = -0x1.a20bd80000000p-3f * g4 - 0x1.94c5840000000p-1f * g6;
        dx[12] =  0x1.a20bd80000000p-1f * g2;
        dx[13] =  0x1.4a7e9c0000000p-1f * g1;
        dx[14] =  g3;
        dx[15] =  0x1.a20bd80000000p-1f * g4;
    }
}

// =============================================================================
// 1x8-Warp Forward & Backward GEMM Helpers (C = 128)
// =============================================================================
template <int M_PAD, int M_ACT, int K_DIM>
__device__ __forceinline__ void fwd_1x8_gemm(
    int M_valid, int m0, const __half* __restrict__ A, const __half* __restrict__ B,
    unsigned stage_base, int tid, int warp, int lane, float (&acc)[M_PAD / 16][2][4]) {
    constexpr int MI = M_PAD / 16, BK = 32, NK = K_DIM / BK;
    constexpr int kTileA = M_PAD * BK, kTileB = 128 * BK, kStage = kTileA + kTileB;
    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = (cr < M_ACT) && (m0 + cr < M_valid);
    const bool aok1 = (M_ACT > 64) && (cr + 64 < M_ACT) && (m0 + cr + 64 < M_valid);
    const __half* ah0 = A + (int64_t)(aok0 ? m0 + cr : 0) * K_DIM + cj * 8;
    const __half* ah1 = A + (int64_t)(aok1 ? m0 + cr + 64 : 0) * K_DIM + cj * 8;
    const __half* bg0 = B + (int64_t)(cr) * K_DIM + cj * 8;
    const __half* bg1 = B + (int64_t)(cr + 64) * K_DIM + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto sa = [&](int st) { return stage_base + (unsigned)((st * kStage) * 2); };
    auto sb = [&](int st) { return stage_base + (unsigned)((st * kStage + kTileA) * 2); };
    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        if (cr < M_PAD) cp16(sa(st) + swz0, ah0 + k0, aok0);
        if constexpr (M_PAD > 64) {
            if (cr + 64 < M_PAD) cp16(sa(st) + swz1, ah1 + k0, aok1);
        }
        cp16(sb(st) + swz0, bg0 + k0, true);
        cp16(sb(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    const int a_row = lane & 15, a_kc = (lane >> 4) & 1;
    const int b_row = warp * 16 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    issue(0);
    for (int kt = 0; kt < NK; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < NK) issue(kt + 1);
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[4];
            ldsm4(sb(st) + swz(b_row, 2 * kk + b_kc), bh);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4];
                ldsm4(sa(st) + swz(16 * i + a_row, 2 * kk + a_kc), ah);
                mma16816(acc[i][0], ah, bh[0], bh[1]);
                mma16816(acc[i][1], ah, bh[2], bh[3]);
            }
        }
    }
}

template <int M_PAD, int M_ACT, int DEG, int N_OUT, bool Q_H16>
__device__ __forceinline__ void bwd_1x8_gemm_smemA(
    int M_valid, int m0, unsigned sA_base, const __half* __restrict__ B,
    unsigned sB_base, const float* __restrict__ s_inv_dm, float inv_sW,
    float* __restrict__ Dmid, int tid, int warp, int lane) {
    constexpr int MI = M_PAD / 16, N_TILES = N_OUT / 128, kTileB = 128 * 32, kPanelABytes = M_PAD * 64;
    const int cr = tid >> 2, cj = tid & 3;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    const int a_row = lane & 15, a_kc = (lane >> 4) & 1;
    const int b_row = warp * 16 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int er = lane >> 2, ec = warp * 16 + 2 * (lane & 3);
    auto sb = [&](int st) { return sB_base + (unsigned)((st * kTileB) * 2); };

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int n0 = nt * 128;
        const __half* bg0 = B + (int64_t)(n0 + cr) * 128 + cj * 8;
        const __half* bg1 = B + (int64_t)(n0 + cr + 64) * 128 + cj * 8;
        auto issue_b = [&](int kt) {
            const int st = kt & 1, k0 = kt * 32;
            cp16(sb(st) + swz0, bg0 + k0, true);
            cp16(sb(st) + swz1, bg1 + k0, true);
            asm volatile("cp.async.commit_group;");
        };
        float acc[MI][2][4];
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
        issue_b(0);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if (kt + 1 < 4) issue_b(kt + 1);
            const int st = kt & 1;
            const unsigned sa_kt = sA_base + (unsigned)(kt * kPanelABytes);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned bh[4];
                ldsm4(sb(st) + swz(b_row, 2 * kk + b_kc), bh);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    unsigned ah[4];
                    ldsm4(sa_kt + swz(16 * i + a_row, 2 * kk + a_kc), ah);
                    mma16816(acc[i][0], ah, bh[0], bh[1]);
                    mma16816(acc[i][1], ah, bh[2], bh[3]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rl = 16 * i + er + 8 * h;
                if (rl >= M_ACT) continue;
                const int r = m0 + rl;
                if (r >= M_valid) continue;
                const float sc = s_inv_dm ? (s_inv_dm[rl / DEG] * inv_sW) : inv_sW;
                if constexpr (Q_H16) {
                    __half* const Dh = reinterpret_cast<__half*>(Dmid);
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        *reinterpret_cast<__half2*>(Dh + (int64_t)r * N_OUT + n0 + ec + 8 * j) =
                            __floats2half2_rn(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
                } else {
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        *reinterpret_cast<float2*>(Dmid + (int64_t)r * N_OUT + n0 + ec + 8 * j) =
                            make_float2(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
                }
            }
        }
        if (nt + 1 < N_TILES) __syncthreads();
    }
}

// =============================================================================
// Mode 1: B_a = 16 FP16 SMEM + Per-Atom frexpf Scaling + vec2 Phase 2 (82.5 KB)
// =============================================================================
struct MetaB16V2 {
    double s_e[4];               // 32 B (8-byte aligned)
    int amax[16];                // 64 B
    float sc_fwd[16];            // 64 B
    float inv_fwd[4][16];        // 256 B
    float inv_dm[16];            // 64 B
    float s_hpart[2][4][2][16];  // 1024 B (4 atoms x 2 warps x 16 hidden, double-buffered)
    float s_dh[2][4][16];        // 512 B
    float s_dmax[2][4][2];       // 64 B
    float s_dot[2][4][2];        // 64 B
    float s_b1[16];              // 64 B
    float s_w2[16];              // 64 B
};
static_assert(sizeof(MetaB16V2) <= 2304, "MetaB16V2 exceeds kSmemB16 metadata pad");

template <int M_PAD, int DEG>
__device__ __forceinline__ void store_sM_frexp_v2(
    unsigned char* smem, MetaB16V2* meta, int l_idx, int sM_off, float os_fwd,
    int na, int tid, int warp, int lane, float (&acc)[M_PAD / 16][2][4]) {
    constexpr int MI = M_PAD / 16, kPanelBytes = M_PAD * 64;
    const int er = lane >> 2;
    if (tid < 16) meta->amax[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rl = 16 * i + er + 8 * h;
            const int ai = rl / DEG;
            float m = fmaxf(fmaxf(fabsf(acc[i][0][2 * h]), fabsf(acc[i][0][2 * h + 1])),
                            fmaxf(fabsf(acc[i][1][2 * h]), fabsf(acc[i][1][2 * h + 1])));
            m = fmaxf(m, loup_shfl_xor32(m, 1));
            m = fmaxf(m, loup_shfl_xor32(m, 2));
            if ((lane & 3) == 0 && ai < na) atomicMax(&meta->amax[ai], __float_as_int(m));
        }
    }
    __syncthreads();
    if (tid < 16) {
        const float am_raw = __int_as_float(meta->amax[tid]);
        if (am_raw > 0.0f && isfinite(am_raw)) {
            const float am = am_raw * os_fwd;
            if (am > 0.0f && isfinite(am)) {
                int e_am = 0, e_os = 0;
                frexpf(am, &e_am);
                frexpf(os_fwd, &e_os);
                int es = 14 - e_am;
                const int es_hi = 120 - (e_os > 0 ? e_os : 0);
                const int es_lo = -120 - (e_os < 0 ? e_os : 0);
                if (es > es_hi) es = es_hi;
                if (es < es_lo) es = es_lo;
                meta->sc_fwd[tid] = ldexpf(os_fwd, es);
                meta->inv_fwd[l_idx][tid] = ldexpf(1.0f, -es);
            } else if (!isfinite(am)) {
                meta->sc_fwd[tid] = 1.0f;
                meta->inv_fwd[l_idx][tid] = 1.0f;
            } else {
                meta->sc_fwd[tid] = 0.0f;
                meta->inv_fwd[l_idx][tid] = 0.0f;
            }
        } else if (!isfinite(am_raw)) {
            meta->sc_fwd[tid] = 1.0f;
            meta->inv_fwd[l_idx][tid] = 1.0f;
        } else {
            meta->sc_fwd[tid] = 0.0f;
            meta->inv_fwd[l_idx][tid] = 0.0f;
        }
    }
    __syncthreads();
    unsigned char* dst_base = smem + sM_off;
    const int kt = warp >> 1, sub = 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rl = 16 * i + er + 8 * h;
            const float sc = meta->sc_fwd[rl / DEG];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int j_chunk = (warp & 1) * 2 + j;
                const int boff = kt * kPanelBytes + rl * 64 + ((j_chunk ^ ((rl >> 1) & 3)) << 4) + (sub << 1);
                *reinterpret_cast<__half2*>(dst_base + boff) =
                    __floats2half2_rn(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
            }
        }
    }
}

template <bool Q_H16>
__global__ void __launch_bounds__(256, 1)
l1_op_fused_b16_kernel(
    int N,
    const __half* __restrict__ mid0, const __half* __restrict__ mid1,
    const __half* __restrict__ mid2, const __half* __restrict__ mid3,
    const __half* __restrict__ Wf0, const __half* __restrict__ Wf1,
    const __half* __restrict__ Wf2, const __half* __restrict__ Wf3,
    float osf0, float osf1, float osf2, float osf3,
    const __half* __restrict__ Wb0, const __half* __restrict__ Wb1,
    const __half* __restrict__ Wb2, const __half* __restrict__ Wb3,
    float iswb0, float iswb1, float iswb2, float iswb3,
    const float* __restrict__ D, const float* __restrict__ prod_w, int64_t w_stride,
    const int* __restrict__ sp, const float* __restrict__ sc_skip16,
    const float* __restrict__ ro_W1, const float* __restrict__ ro_b1,
    const float* __restrict__ ro_W2, float ro_act_c,
    float* __restrict__ d_hidden16, double* __restrict__ out_energy, float* __restrict__ dD,
    float* __restrict__ dmid0, float* __restrict__ dmid1,
    float* __restrict__ dmid2, float* __restrict__ dmid3) {

    extern __shared__ __align__(128) unsigned char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    constexpr int kOffM0 = 0, kOffM1 = 4096, kOffM2 = 16384, kOffM3 = 36864;
    constexpr int kOffPh1Stage = 36864, kOffPh3StageB = 65536, kOffMeta = 81920;
    MetaB16V2* meta = reinterpret_cast<MetaB16V2*>(smem + kOffMeta);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int a0 = blockIdx.x * 16;
    if (a0 >= N) return;
    const int na = min(16, N - a0);

    // Phase 1: W_lin_fwd[0..3] -> sM[0..3] with per-atom frexpf scaling
    {
        float acc0[1][2][4];
        fwd_1x8_gemm<16, 16, 256>(N * 1, a0 * 1, mid0, Wf0, sbase + kOffPh1Stage, tid, warp, lane, acc0);
        store_sM_frexp_v2<16, 1>(smem, meta, 0, kOffM0, osf0, na, tid, warp, lane, acc0);
        __syncthreads();
    }
    {
        float acc1[3][2][4];
        fwd_1x8_gemm<48, 48, 384>(N * 3, a0 * 3, mid1, Wf1, sbase + kOffPh1Stage, tid, warp, lane, acc1);
        store_sM_frexp_v2<48, 3>(smem, meta, 1, kOffM1, osf1, na, tid, warp, lane, acc1);
        __syncthreads();
    }
    {
        float acc2[5][2][4];
        fwd_1x8_gemm<80, 80, 384>(N * 5, a0 * 5, mid2, Wf2, sbase + kOffPh1Stage, tid, warp, lane, acc2);
        store_sM_frexp_v2<80, 5>(smem, meta, 2, kOffM2, osf2, na, tid, warp, lane, acc2);
        __syncthreads();
    }
    {
        float acc3[7][2][4];
        fwd_1x8_gemm<112, 112, 256>(N * 7, a0 * 7, mid3, Wf3, sbase + kOffPh1Stage, tid, warp, lane, acc3);
        store_sM_frexp_v2<112, 7>(smem, meta, 3, kOffM3, osf3, na, tid, warp, lane, acc3);
        __syncthreads();
    }

    // Phase 2: vec2 (4 atoms in parallel, 2 warps/atom, 2 channels/thread, 4 iterations)
    {
        const int ag = tid >> 6;         // 0..3
        const int t64 = tid & 63;        // 0..63 -> channels c0 = 2*t64, c0+1
        const int w2 = t64 >> 5;         // 0 or 1 within atom group
        const int c0 = t64 * 2;
        const int kt_c = c0 >> 5;        // 0..3
        const int j_c = (c0 >> 3) & 3;   // 0..3
        const int sub_c = c0 & 7;        // 0, 2, 4, 6

        if (tid < 16) {
            meta->s_b1[tid] = __ldg(ro_b1 + tid);
            meta->s_w2[tid] = __ldg(ro_W2 + tid) * ro_act_c;
        }
        const float4* rp0 = reinterpret_cast<const float4*>(ro_W1 + c0 * 16);
        const float4* rp1 = reinterpret_cast<const float4*>(ro_W1 + (c0 + 1) * 16);
        const float4 r00 = __ldg(rp0 + 0), r01 = __ldg(rp0 + 1), r02 = __ldg(rp0 + 2), r03 = __ldg(rp0 + 3);
        const float4 r10 = __ldg(rp1 + 0), r11 = __ldg(rp1 + 1), r12 = __ldg(rp1 + 2), r13 = __ldg(rp1 + 3);
        const float rw0[16] = {r00.x, r00.y, r00.z, r00.w, r01.x, r01.y, r01.z, r01.w,
                               r02.x, r02.y, r02.z, r02.w, r03.x, r03.y, r03.z, r03.w};
        const float rw1[16] = {r10.x, r10.y, r10.z, r10.w, r11.x, r11.y, r11.z, r11.w,
                               r12.x, r12.y, r12.z, r12.w, r13.x, r13.y, r13.z, r13.w};

        auto ld2_sM = [&](int base_off, int M_pad, int rl) -> float2 {
            const int boff = kt_c * (M_pad * 64) + rl * 64 + ((j_c ^ ((rl >> 1) & 3)) << 4) + (sub_c << 1);
            return __half22float2(*reinterpret_cast<const __half2*>(smem + base_off + boff));
        };
        auto st2_sM = [&](int base_off, int M_pad, int rl, float v0, float v1) {
            const int boff = kt_c * (M_pad * 64) + rl * 64 + ((j_c ^ ((rl >> 1) & 3)) << 4) + (sub_c << 1);
            *reinterpret_cast<__half2*>(smem + base_off + boff) = __floats2half2_rn(v0, v1);
        };

        double cta_energy = 0.0;
        __syncthreads();

        for (int it = 0; it < 4; ++it) {
            const int buf = it & 1;
            const int ai = 4 * it + ag;
            const int a = a0 + ai;
            const bool active = (ai < na);

            float y0[2] = {0.0f, 0.0f}, tu[2] = {0.0f, 0.0f}, dx[2][16];
            float s_a = 1.0f;
            if (active) {
                s_a = D ? (1.0f / (__ldg(D + a) + 1.0f)) : 1.0f;
                const float f0 = s_a * meta->inv_fwd[0][ai];
                const float f1 = s_a * meta->inv_fwd[1][ai];
                const float f2 = s_a * meta->inv_fwd[2][ai];
                const float f3 = s_a * meta->inv_fwd[3][ai];
                float x[2][16];
#define LOUP_LD2S(D_I, OFF, MP, RL, FAC)                                              \
    do {                                                                              \
        float2 v__ = ld2_sM(OFF, MP, RL);                                             \
        x[0][D_I] = v__.x * (FAC);                                                    \
        x[1][D_I] = v__.y * (FAC);                                                    \
    } while (0)
                LOUP_LD2S(0, kOffM0, 16, ai, f0);
                LOUP_LD2S(1, kOffM1, 48, ai * 3 + 0, f1);
                LOUP_LD2S(2, kOffM1, 48, ai * 3 + 1, f1);
                LOUP_LD2S(3, kOffM1, 48, ai * 3 + 2, f1);
                LOUP_LD2S(4, kOffM2, 80, ai * 5 + 0, f2);
                LOUP_LD2S(5, kOffM2, 80, ai * 5 + 1, f2);
                LOUP_LD2S(6, kOffM2, 80, ai * 5 + 2, f2);
                LOUP_LD2S(7, kOffM2, 80, ai * 5 + 3, f2);
                LOUP_LD2S(8, kOffM2, 80, ai * 5 + 4, f2);
                LOUP_LD2S(9, kOffM3, 112, ai * 7 + 0, f3);
                LOUP_LD2S(10, kOffM3, 112, ai * 7 + 1, f3);
                LOUP_LD2S(11, kOffM3, 112, ai * 7 + 2, f3);
                LOUP_LD2S(12, kOffM3, 112, ai * 7 + 3, f3);
                LOUP_LD2S(13, kOffM3, 112, ai * 7 + 4, f3);
                LOUP_LD2S(14, kOffM3, 112, ai * 7 + 5, f3);
                LOUP_LD2S(15, kOffM3, 112, ai * 7 + 6, f3);
#undef LOUP_LD2S
                const int64_t w_off = (w_stride != 0 && sp != nullptr) ? (int64_t)__ldg(sp + a) * w_stride : 0;
                const float* wr = prod_w + w_off + c0;
#pragma unroll
                for (int u = 0; u < 2; ++u)
                    ae0a_eval(x[u][0], x[u][1], x[u][2], x[u][3], x[u][4], x[u][5], x[u][6], x[u][7],
                              x[u][8], x[u][9], x[u][10], x[u][11], x[u][12], x[u][13], x[u][14], x[u][15],
                              wr + u, 128, y0[u], tu[u], dx[u]);
            } else {
#pragma unroll
                for (int u = 0; u < 2; ++u)
#pragma unroll
                    for (int m = 0; m < 16; ++m) dx[u][m] = 0.0f;
            }

#pragma unroll
            for (int k = 0; k < 16; ++k) {
                float v = active ? fmaf(y0[0], rw0[k], y0[1] * rw1[k]) : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += loup_shfl_xor32(v, off);
                if (lane == k) meta->s_hpart[buf][ag][w2][k] = v;
            }
            __syncthreads();

            if (t64 < 16 && active) {
                float hsum = (sc_skip16 ? __ldg(sc_skip16 + (int64_t)a * 16 + t64) : 0.0f) + meta->s_b1[t64];
                hsum += meta->s_hpart[buf][ag][0][t64] + meta->s_hpart[buf][ag][1][t64];
                const float sig = 1.0f / (1.0f + expf(-hsum));
                const float w2v = meta->s_w2[t64];
                cta_energy += (double)(hsum * sig) * (double)w2v;
                const float dh = sig * (1.0f + hsum * (1.0f - sig)) * w2v;
                meta->s_dh[buf][ag][t64] = dh;
                if (d_hidden16) d_hidden16[(int64_t)a * 16 + t64] = dh;
            }
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f;
            if (active) {
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float dh = meta->s_dh[buf][ag][k];
                    g0 = fmaf(dh, rw0[k], g0);
                    g1 = fmaf(dh, rw1[k], g1);
                }
            }
            const float gs0 = g0 * s_a, gs1 = g1 * s_a;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                dx[0][m] *= gs0;
                dx[1][m] *= gs1;
            }
            if constexpr (Q_H16) {
                cg_fold_dlin23(dx[0]);
                cg_fold_dlin23(dx[1]);
            }
            float dmax = 0.0f;
#pragma unroll
            for (int m = 0; m < 16; ++m)
                dmax = fmaxf(dmax, fmaxf(fabsf(dx[0][m]), fabsf(dx[1][m])));
            float dot = (active && dD) ? fmaf(g0, tu[0], g1 * tu[1]) : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dmax = fmaxf(dmax, loup_shfl_xor32(dmax, off));
                if (dD) dot += loup_shfl_xor32(dot, off);
            }
            if (lane == 0) {
                meta->s_dmax[buf][ag][w2] = dmax;
                if (dD) meta->s_dot[buf][ag][w2] = dot;
            }
            __syncthreads();

            if (active) {
                if (t64 == 0 && dD) dD[a] += -s_a * (meta->s_dot[buf][ag][0] + meta->s_dot[buf][ag][1]);
                const float am = fmaxf(meta->s_dmax[buf][ag][0], meta->s_dmax[buf][ag][1]);
                float sc_dm = 0.0f, inv_dm = 0.0f;
                if (am > 0.0f && isfinite(am)) {
                    int e = 0;
                    frexpf(am, &e);
                    int ed = 14 - e;
                    if (ed > 120) ed = 120;
                    if (ed < -120) ed = -120;
                    sc_dm = ldexpf(1.0f, ed);
                    inv_dm = ldexpf(1.0f, -ed);
                } else if (!isfinite(am)) {
                    sc_dm = 1.0f;
                    inv_dm = 1.0f;
                }
                if (t64 == 0) meta->inv_dm[ai] = inv_dm;
                st2_sM(kOffM0, 16, ai, dx[0][0] * sc_dm, dx[1][0] * sc_dm);
                st2_sM(kOffM1, 48, ai * 3 + 0, dx[0][1] * sc_dm, dx[1][1] * sc_dm);
                st2_sM(kOffM1, 48, ai * 3 + 1, dx[0][2] * sc_dm, dx[1][2] * sc_dm);
                st2_sM(kOffM1, 48, ai * 3 + 2, dx[0][3] * sc_dm, dx[1][3] * sc_dm);
                st2_sM(kOffM2, 80, ai * 5 + 0, dx[0][4] * sc_dm, dx[1][4] * sc_dm);
                st2_sM(kOffM2, 80, ai * 5 + 1, dx[0][5] * sc_dm, dx[1][5] * sc_dm);
                st2_sM(kOffM2, 80, ai * 5 + 2, dx[0][6] * sc_dm, dx[1][6] * sc_dm);
                st2_sM(kOffM2, 80, ai * 5 + 3, dx[0][7] * sc_dm, dx[1][7] * sc_dm);
                st2_sM(kOffM2, 80, ai * 5 + 4, dx[0][8] * sc_dm, dx[1][8] * sc_dm);
                st2_sM(kOffM3, 112, ai * 7 + 0, dx[0][9] * sc_dm, dx[1][9] * sc_dm);
                st2_sM(kOffM3, 112, ai * 7 + 1, dx[0][10] * sc_dm, dx[1][10] * sc_dm);
                st2_sM(kOffM3, 112, ai * 7 + 2, dx[0][11] * sc_dm, dx[1][11] * sc_dm);
                st2_sM(kOffM3, 112, ai * 7 + 3, dx[0][12] * sc_dm, dx[1][12] * sc_dm);
                st2_sM(kOffM3, 112, ai * 7 + 4, dx[0][13] * sc_dm, dx[1][13] * sc_dm);
                st2_sM(kOffM3, 112, ai * 7 + 5, dx[0][14] * sc_dm, dx[1][14] * sc_dm);
                st2_sM(kOffM3, 112, ai * 7 + 6, dx[0][15] * sc_dm, dx[1][15] * sc_dm);
            } else {
                if (t64 == 0) meta->inv_dm[ai] = 0.0f;
            }
        }
        if (t64 < 16) {
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) cta_energy += loup_shfl_xor16_low(cta_energy, off);
            if (t64 == 0) meta->s_e[ag] = cta_energy;
        }
        __syncthreads();
        if (tid == 0 && out_energy) {
            const double e_tot = (meta->s_e[0] + meta->s_e[1]) + (meta->s_e[2] + meta->s_e[3]);
            atomicAdd(out_energy, e_tot);
        }
    }

    // Phase 3: W_lin_bwd[3..0] directly from sM[3..0]
    const float* inv_dm_ptr = meta->inv_dm;
    bwd_1x8_gemm_smemA<112, 112, 7, 256, Q_H16>(N * 7, a0 * 7, sbase + kOffM3, Wb3, sbase + kOffPh3StageB,
                                                inv_dm_ptr, iswb3, dmid3, tid, warp, lane);
    __syncthreads();
    bwd_1x8_gemm_smemA<80, 80, 5, 384, Q_H16>(N * 5, a0 * 5, sbase + kOffM2, Wb2, sbase + kOffPh3StageB,
                                              inv_dm_ptr, iswb2, dmid2, tid, warp, lane);
    __syncthreads();
    bwd_1x8_gemm_smemA<48, 48, 3, 384, Q_H16>(N * 3, a0 * 3, sbase + kOffM1, Wb1, sbase + kOffPh3StageB,
                                              inv_dm_ptr, iswb1, dmid1, tid, warp, lane);
    __syncthreads();
    bwd_1x8_gemm_smemA<16, 16, 1, 256, Q_H16>(N * 1, a0 * 1, sbase + kOffM0, Wb0, sbase + kOffPh3StageB,
                                              inv_dm_ptr, iswb0, dmid0, tid, warp, lane);
}

// =============================================================================
// Mode 2: B_a = 8 FP32 SMEM 0-ULP Exact + vec2 Phase 2 (98 KB)
// =============================================================================
struct MetaB8V2 {
    double s_e[4];               // 32 B (8-byte aligned)
    float s_hpart[2][4][2][16];  // 1024 B
    float s_dh[2][4][16];        // 512 B
    float s_dot[2][4][2];        // 64 B
    float s_b1[16];              // 64 B
    float s_w2[16];              // 64 B
};
static_assert(sizeof(MetaB8V2) <= 1792, "MetaB8V2 exceeds kSmemB8 metadata pad");

template <int M_PAD, int M_ACT>
__device__ __forceinline__ void store_sF_b8(
    unsigned char* smem, int sF_off, float os_fwd, int warp, int lane, float (&acc)[M_PAD / 16][2][4]) {
    constexpr int MI = M_PAD / 16;
    const int er = lane >> 2, ec = warp * 16 + 2 * (lane & 3);
    float* dst = reinterpret_cast<float*>(smem + sF_off);
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rl = 16 * i + er + 8 * h;
            if (rl >= M_ACT) continue;
            const int xor_mask = (rl & 7) << 3;
#pragma unroll
            for (int j = 0; j < 2; ++j)
                *reinterpret_cast<float2*>(dst + rl * 128 + ((ec + 8 * j) ^ xor_mask)) =
                    make_float2(acc[i][j][2 * h] * os_fwd, acc[i][j][2 * h + 1] * os_fwd);
        }
}

template <int M_PAD, int M_ACT>
__device__ __forceinline__ void cvt_sF_to_sA_b8(
    unsigned char* smem, unsigned sbase, int sF_off, int sA_off, float sA_bwd, int tid) {
    const float* src = reinterpret_cast<const float*>(smem + sF_off);
    constexpr int kPanelBytes = M_PAD * 64;
    for (int idx = tid; idx < M_PAD * 16; idx += 256) {
        const int rl = idx >> 4, ch = idx & 15, kt = ch >> 2, j = ch & 3;
        uint4 u = make_uint4(0, 0, 0, 0);
        if (rl < M_ACT) {
            const int col0 = (ch * 8) ^ ((rl & 7) << 3);
            const float* rowp = src + rl * 128 + col0;
            const float4 v0 = *reinterpret_cast<const float4*>(rowp + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(rowp + 4);
            const __half2 h0 = __floats2half2_rn(v0.x * sA_bwd, v0.y * sA_bwd);
            const __half2 h1 = __floats2half2_rn(v0.z * sA_bwd, v0.w * sA_bwd);
            const __half2 h2 = __floats2half2_rn(v1.x * sA_bwd, v1.y * sA_bwd);
            const __half2 h3 = __floats2half2_rn(v1.z * sA_bwd, v1.w * sA_bwd);
            u = make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                           *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
        }
        sts128(sbase + (unsigned)sA_off + (unsigned)(kt * kPanelBytes + swz(rl, j)), u);
    }
    __syncthreads();
}

template <bool Q_H16>
__global__ void __launch_bounds__(256, 1)
l1_op_fused_b8_kernel(
    int N,
    const __half* __restrict__ mid0, const __half* __restrict__ mid1,
    const __half* __restrict__ mid2, const __half* __restrict__ mid3,
    const __half* __restrict__ Wf0, const __half* __restrict__ Wf1,
    const __half* __restrict__ Wf2, const __half* __restrict__ Wf3,
    float osf0, float osf1, float osf2, float osf3,
    const __half* __restrict__ Wb0, const __half* __restrict__ Wb1,
    const __half* __restrict__ Wb2, const __half* __restrict__ Wb3,
    float sAb0, float sAb1, float sAb2, float sAb3,
    float osb0, float osb1, float osb2, float osb3,
    const float* __restrict__ D, const float* __restrict__ prod_w, int64_t w_stride,
    const int* __restrict__ sp, const float* __restrict__ sc_skip16,
    const float* __restrict__ ro_W1, const float* __restrict__ ro_b1,
    const float* __restrict__ ro_W2, float ro_act_c,
    float* __restrict__ d_hidden16, double* __restrict__ out_energy, float* __restrict__ dD,
    float* __restrict__ dmid0, float* __restrict__ dmid1,
    float* __restrict__ dmid2, float* __restrict__ dmid3) {

    extern __shared__ __align__(128) unsigned char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    constexpr int kOffF0 = 0, kOffF1 = 4096, kOffF2 = 16384, kOffF3 = 36864;
    constexpr int kOffPh1Stage = 36864, kOffPh3StageB = 65536, kOffPh3A = 81920, kOffMeta = 98304;
    MetaB8V2* meta = reinterpret_cast<MetaB8V2*>(smem + kOffMeta);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int a0 = blockIdx.x * 8;
    if (a0 >= N) return;
    const int na = min(8, N - a0);

    // Phase 1: W_lin_fwd[0..3] -> FP32 sF[0..3]
    {
        float acc0[1][2][4];
        fwd_1x8_gemm<16, 8, 256>(N * 1, a0 * 1, mid0, Wf0, sbase + kOffPh1Stage, tid, warp, lane, acc0);
        store_sF_b8<16, 8>(smem, kOffF0, osf0, warp, lane, acc0);
        __syncthreads();
    }
    {
        float acc1[2][2][4];
        fwd_1x8_gemm<32, 24, 384>(N * 3, a0 * 3, mid1, Wf1, sbase + kOffPh1Stage, tid, warp, lane, acc1);
        store_sF_b8<32, 24>(smem, kOffF1, osf1, warp, lane, acc1);
        __syncthreads();
    }
    {
        float acc2[3][2][4];
        fwd_1x8_gemm<48, 40, 384>(N * 5, a0 * 5, mid2, Wf2, sbase + kOffPh1Stage, tid, warp, lane, acc2);
        store_sF_b8<48, 40>(smem, kOffF2, osf2, warp, lane, acc2);
        __syncthreads();
    }
    {
        float acc3[4][2][4];
        fwd_1x8_gemm<64, 56, 256>(N * 7, a0 * 7, mid3, Wf3, sbase + kOffPh1Stage, tid, warp, lane, acc3);
        __syncthreads();
        store_sF_b8<64, 56>(smem, kOffF3, osf3, warp, lane, acc3);
        __syncthreads();
    }

    // Phase 2: vec2 (4 atoms in parallel -> 2 iterations)
    {
        const int ag = tid >> 6, t64 = tid & 63, w2 = t64 >> 5, c0 = t64 * 2;
        if (tid < 16) {
            meta->s_b1[tid] = __ldg(ro_b1 + tid);
            meta->s_w2[tid] = __ldg(ro_W2 + tid) * ro_act_c;
        }
        const float4* rp0 = reinterpret_cast<const float4*>(ro_W1 + c0 * 16);
        const float4* rp1 = reinterpret_cast<const float4*>(ro_W1 + (c0 + 1) * 16);
        const float4 r00 = __ldg(rp0 + 0), r01 = __ldg(rp0 + 1), r02 = __ldg(rp0 + 2), r03 = __ldg(rp0 + 3);
        const float4 r10 = __ldg(rp1 + 0), r11 = __ldg(rp1 + 1), r12 = __ldg(rp1 + 2), r13 = __ldg(rp1 + 3);
        const float rw0[16] = {r00.x, r00.y, r00.z, r00.w, r01.x, r01.y, r01.z, r01.w,
                               r02.x, r02.y, r02.z, r02.w, r03.x, r03.y, r03.z, r03.w};
        const float rw1[16] = {r10.x, r10.y, r10.z, r10.w, r11.x, r11.y, r11.z, r11.w,
                               r12.x, r12.y, r12.z, r12.w, r13.x, r13.y, r13.z, r13.w};

        auto ld2_sF = [&](int off, int rl) -> float2 {
            const float* p = reinterpret_cast<const float*>(smem + off);
            return *reinterpret_cast<const float2*>(p + rl * 128 + (c0 ^ ((rl & 7) << 3)));
        };
        auto st2_sF = [&](int off, int rl, float v0, float v1) {
            float* p = reinterpret_cast<float*>(smem + off);
            *reinterpret_cast<float2*>(p + rl * 128 + (c0 ^ ((rl & 7) << 3))) = make_float2(v0, v1);
        };

        double cta_energy = 0.0;
        __syncthreads();

        for (int it = 0; it < 2; ++it) {
            const int buf = it & 1;
            const int ai = 4 * it + ag;
            const int a = a0 + ai;
            const bool active = (ai < na);

            float y0[2] = {0.0f, 0.0f}, tu[2] = {0.0f, 0.0f}, dx[2][16];
            float s_a = 1.0f;
            if (active) {
                s_a = D ? (1.0f / (__ldg(D + a) + 1.0f)) : 1.0f;
                float x[2][16];
#define LOUP_LD2F(D_I, OFF, RL)                                                       \
    do {                                                                              \
        float2 v__ = ld2_sF(OFF, RL);                                                 \
        x[0][D_I] = v__.x * s_a;                                                      \
        x[1][D_I] = v__.y * s_a;                                                      \
    } while (0)
                LOUP_LD2F(0, kOffF0, ai);
                LOUP_LD2F(1, kOffF1, ai * 3 + 0);
                LOUP_LD2F(2, kOffF1, ai * 3 + 1);
                LOUP_LD2F(3, kOffF1, ai * 3 + 2);
                LOUP_LD2F(4, kOffF2, ai * 5 + 0);
                LOUP_LD2F(5, kOffF2, ai * 5 + 1);
                LOUP_LD2F(6, kOffF2, ai * 5 + 2);
                LOUP_LD2F(7, kOffF2, ai * 5 + 3);
                LOUP_LD2F(8, kOffF2, ai * 5 + 4);
                LOUP_LD2F(9, kOffF3, ai * 7 + 0);
                LOUP_LD2F(10, kOffF3, ai * 7 + 1);
                LOUP_LD2F(11, kOffF3, ai * 7 + 2);
                LOUP_LD2F(12, kOffF3, ai * 7 + 3);
                LOUP_LD2F(13, kOffF3, ai * 7 + 4);
                LOUP_LD2F(14, kOffF3, ai * 7 + 5);
                LOUP_LD2F(15, kOffF3, ai * 7 + 6);
#undef LOUP_LD2F
                const int64_t w_off = (w_stride != 0 && sp != nullptr) ? (int64_t)__ldg(sp + a) * w_stride : 0;
                const float* wr = prod_w + w_off + c0;
#pragma unroll
                for (int u = 0; u < 2; ++u)
                    ae0a_eval(x[u][0], x[u][1], x[u][2], x[u][3], x[u][4], x[u][5], x[u][6], x[u][7],
                              x[u][8], x[u][9], x[u][10], x[u][11], x[u][12], x[u][13], x[u][14], x[u][15],
                              wr + u, 128, y0[u], tu[u], dx[u]);
            } else {
#pragma unroll
                for (int u = 0; u < 2; ++u)
#pragma unroll
                    for (int m = 0; m < 16; ++m) dx[u][m] = 0.0f;
            }

#pragma unroll
            for (int k = 0; k < 16; ++k) {
                float v = active ? fmaf(y0[0], rw0[k], y0[1] * rw1[k]) : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += loup_shfl_xor32(v, off);
                if (lane == k) meta->s_hpart[buf][ag][w2][k] = v;
            }
            __syncthreads();

            if (t64 < 16 && active) {
                float hsum = (sc_skip16 ? __ldg(sc_skip16 + (int64_t)a * 16 + t64) : 0.0f) + meta->s_b1[t64];
                hsum += meta->s_hpart[buf][ag][0][t64] + meta->s_hpart[buf][ag][1][t64];
                const float sig = 1.0f / (1.0f + expf(-hsum));
                const float w2v = meta->s_w2[t64];
                cta_energy += (double)(hsum * sig) * (double)w2v;
                const float dh = sig * (1.0f + hsum * (1.0f - sig)) * w2v;
                meta->s_dh[buf][ag][t64] = dh;
                if (d_hidden16) d_hidden16[(int64_t)a * 16 + t64] = dh;
            }
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f;
            if (active) {
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float dh = meta->s_dh[buf][ag][k];
                    g0 = fmaf(dh, rw0[k], g0);
                    g1 = fmaf(dh, rw1[k], g1);
                }
            }
            const float gs0 = g0 * s_a, gs1 = g1 * s_a;
            if (dD) {
                float dot = active ? fmaf(g0, tu[0], g1 * tu[1]) : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);
                if (lane == 0) meta->s_dot[buf][ag][w2] = dot;
                __syncthreads();
                if (active && t64 == 0) dD[a] += -s_a * (meta->s_dot[buf][ag][0] + meta->s_dot[buf][ag][1]);
            }

            if (active) {
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    dx[0][m] *= gs0;
                    dx[1][m] *= gs1;
                }
                if constexpr (Q_H16) {
                    cg_fold_dlin23(dx[0]);
                    cg_fold_dlin23(dx[1]);
                }
                st2_sF(kOffF0, ai, dx[0][0], dx[1][0]);
                st2_sF(kOffF1, ai * 3 + 0, dx[0][1], dx[1][1]);
                st2_sF(kOffF1, ai * 3 + 1, dx[0][2], dx[1][2]);
                st2_sF(kOffF1, ai * 3 + 2, dx[0][3], dx[1][3]);
                st2_sF(kOffF2, ai * 5 + 0, dx[0][4], dx[1][4]);
                st2_sF(kOffF2, ai * 5 + 1, dx[0][5], dx[1][5]);
                st2_sF(kOffF2, ai * 5 + 2, dx[0][6], dx[1][6]);
                st2_sF(kOffF2, ai * 5 + 3, dx[0][7], dx[1][7]);
                st2_sF(kOffF2, ai * 5 + 4, dx[0][8], dx[1][8]);
                st2_sF(kOffF3, ai * 7 + 0, dx[0][9], dx[1][9]);
                st2_sF(kOffF3, ai * 7 + 1, dx[0][10], dx[1][10]);
                st2_sF(kOffF3, ai * 7 + 2, dx[0][11], dx[1][11]);
                st2_sF(kOffF3, ai * 7 + 3, dx[0][12], dx[1][12]);
                st2_sF(kOffF3, ai * 7 + 4, dx[0][13], dx[1][13]);
                st2_sF(kOffF3, ai * 7 + 5, dx[0][14], dx[1][14]);
                st2_sF(kOffF3, ai * 7 + 6, dx[0][15], dx[1][15]);
            }
        }
        if (t64 < 16) {
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) cta_energy += loup_shfl_xor16_low(cta_energy, off);
            if (t64 == 0) meta->s_e[ag] = cta_energy;
        }
        __syncthreads();
        if (tid == 0 && out_energy) {
            const double e_tot = (meta->s_e[0] + meta->s_e[1]) + (meta->s_e[2] + meta->s_e[3]);
            atomicAdd(out_energy, e_tot);
        }
    }

    // Phase 3: convert FP32 sF[3..0] -> swizzled FP16 sA and run W_lin_bwd[3..0]
    cvt_sF_to_sA_b8<64, 56>(smem, sbase, kOffF3, kOffPh3A, sAb3, tid);
    bwd_1x8_gemm_smemA<64, 56, 7, 256, Q_H16>(N * 7, a0 * 7, sbase + kOffPh3A, Wb3, sbase + kOffPh3StageB,
                                              nullptr, osb3, dmid3, tid, warp, lane);
    __syncthreads();
    cvt_sF_to_sA_b8<48, 40>(smem, sbase, kOffF2, kOffPh3A, sAb2, tid);
    bwd_1x8_gemm_smemA<48, 40, 5, 384, Q_H16>(N * 5, a0 * 5, sbase + kOffPh3A, Wb2, sbase + kOffPh3StageB,
                                              nullptr, osb2, dmid2, tid, warp, lane);
    __syncthreads();
    cvt_sF_to_sA_b8<32, 24>(smem, sbase, kOffF1, kOffPh3A, sAb1, tid);
    bwd_1x8_gemm_smemA<32, 24, 3, 384, Q_H16>(N * 3, a0 * 3, sbase + kOffPh3A, Wb1, sbase + kOffPh3StageB,
                                              nullptr, osb1, dmid1, tid, warp, lane);
    __syncthreads();
    cvt_sF_to_sA_b8<16, 8>(smem, sbase, kOffF0, kOffPh3A, sAb0, tid);
    bwd_1x8_gemm_smemA<16, 8, 1, 256, Q_H16>(N * 1, a0 * 1, sbase + kOffPh3A, Wb0, sbase + kOffPh3StageB,
                                             nullptr, osb0, dmid0, tid, warp, lane);
}

// =============================================================================
// Per-Device Attribute Configuration (Multi-GPU & CUDA Graph Capture Safe)
// =============================================================================
constexpr int kMaxDevices = 64;

struct DevFuseState {
    std::atomic<int> state{0};  // 0 = uninit, 1 = mode 1 ready, 2 = modes 1 & 2 ready, -1 = unsupported
};

std::mutex g_fuse_init_mu;
DevFuseState g_dev_state[kMaxDevices];

int configure_device_locked(int dev) {
    int maj = 0, optin = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (maj < 8 || optin < kSmemB16) return -1;

    auto set_attrs = [](auto fn, int smem_bytes) -> bool {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        return true;
    };

    if (!set_attrs(l1_op_fused_b16_kernel<false>, kSmemB16) ||
        !set_attrs(l1_op_fused_b16_kernel<true>, kSmemB16)) {
        return -1;
    }
    int level = 1;
    if (optin >= kSmemB8 &&
        set_attrs(l1_op_fused_b8_kernel<false>, kSmemB8) &&
        set_attrs(l1_op_fused_b8_kernel<true>, kSmemB8)) {
        level = 2;
    }
    return level;
}

int get_or_init_device_level(cudaStream_t stream, bool allow_init) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        (void)cudaGetLastError();
        return -1;
    }
    int st = g_dev_state[dev].state.load(std::memory_order_acquire);
    if (st != 0) return st;
    if (!allow_init) return 0;

    // Never call cudaFuncSetAttribute inside active CUDA stream capture.
    if (stream != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            (void)cudaGetLastError();
            return 0;
        }
    }

    std::lock_guard<std::mutex> lk(g_fuse_init_mu);
    st = g_dev_state[dev].state.load(std::memory_order_relaxed);
    if (st != 0) return st;
    st = configure_device_locked(dev);
    g_dev_state[dev].state.store(st, std::memory_order_release);
    return st;
}

}  // namespace

bool l1_op_fuse_init() {
    return get_or_init_device_level(nullptr, true) >= 1;
}

bool l1_op_fuse_supported(int mode, int kind, int lmax_x, int C_x, int C_msg, int C_out,
                          const int n_l3[4], const int lin_cols[4],
                          const char* prod_sig, int prod_segw,
                          int ro_folded, int readout, int ro_H,
                          bool first_hidden, bool skip_folded, bool lin_compact, bool conv_prune,
                          cudaStream_t stream) {
    if (mode != 1 && mode != 2) return false;
    if (kind != 1 && kind != 3) return false;
    if (first_hidden || skip_folded || lin_compact || conv_prune) return false;
    if (lmax_x != 1 || C_x != 128 || C_msg != 128 || C_out != 128) return false;
    if (!n_l3 || n_l3[0] != 2 || n_l3[1] != 3 || n_l3[2] != 3 || n_l3[3] != 2) return false;
    if (!lin_cols || lin_cols[0] != 128 || lin_cols[1] != 128 || lin_cols[2] != 128 || lin_cols[3] != 128)
        return false;
    if (!prod_sig || std::strcmp(prod_sig, "ae0a447b65f4fcd4") != 0 || prod_segw != 13) return false;
    if (!ro_folded || readout != 1 || ro_H != 16) return false;

    const int level = get_or_init_device_level(stream, true);
    return level >= mode;
}

void l1_op_fuse_launch(const L1OpFuseArgs& args, cudaStream_t stream) {
    if (args.N <= 0) return;
    if (args.mode != 1 && args.mode != 2)
        throw std::runtime_error("l1_op_fuse_launch: unsupported mode " + std::to_string(args.mode));

    for (int l = 0; l < 4; ++l) {
        if (!args.mid_h16[l] || !args.Wf[l] || !args.Wb[l] || !args.dmid[l])
            throw std::runtime_error("l1_op_fuse_launch: null tensor pointer for degree " + std::to_string(l));
    }
    if (!args.prod_w || !args.ro_W1 || !args.ro_b1 || !args.ro_W2)
        throw std::runtime_error("l1_op_fuse_launch: null product/readout weight pointer");
    if (args.prod_w_stride != 0 && !args.species)
        throw std::runtime_error("l1_op_fuse_launch: species pointer required when prod_w_stride != 0");

    const int level = get_or_init_device_level(stream, true);
    if (level < args.mode)
        throw std::runtime_error("l1_op_fuse_launch: device not initialized or insufficient opt-in SMEM for mode " +
                                 std::to_string(args.mode));

    const bool q_h16 = (args.dmid_h16_scale > 0.0f);
    const float q_mult = q_h16 ? args.dmid_h16_scale : 1.0f;

    const __half* mid0 = static_cast<const __half*>(args.mid_h16[0]);
    const __half* mid1 = static_cast<const __half*>(args.mid_h16[1]);
    const __half* mid2 = static_cast<const __half*>(args.mid_h16[2]);
    const __half* mid3 = static_cast<const __half*>(args.mid_h16[3]);
    const __half* Wf0  = static_cast<const __half*>(args.Wf[0]);
    const __half* Wf1  = static_cast<const __half*>(args.Wf[1]);
    const __half* Wf2  = static_cast<const __half*>(args.Wf[2]);
    const __half* Wf3  = static_cast<const __half*>(args.Wf[3]);
    const __half* Wb0  = static_cast<const __half*>(args.Wb[0]);
    const __half* Wb1  = static_cast<const __half*>(args.Wb[1]);
    const __half* Wb2  = static_cast<const __half*>(args.Wb[2]);
    const __half* Wb3  = static_cast<const __half*>(args.Wb[3]);

    if (args.mode == 1) {
        const unsigned grid = (unsigned)((args.N + 15) / 16);
        const float iswb0 = (args.os_bwd[0] * args.sA_bwd[0]) * q_mult;
        const float iswb1 = (args.os_bwd[1] * args.sA_bwd[1]) * q_mult;
        const float iswb2 = (args.os_bwd[2] * args.sA_bwd[2]) * q_mult;
        const float iswb3 = (args.os_bwd[3] * args.sA_bwd[3]) * q_mult;
        auto fn = q_h16 ? l1_op_fused_b16_kernel<true> : l1_op_fused_b16_kernel<false>;
        fn<<<grid, 256, kSmemB16, stream>>>(
            args.N, mid0, mid1, mid2, mid3, Wf0, Wf1, Wf2, Wf3,
            args.os_fwd[0], args.os_fwd[1], args.os_fwd[2], args.os_fwd[3],
            Wb0, Wb1, Wb2, Wb3, iswb0, iswb1, iswb2, iswb3,
            args.D, args.prod_w, args.prod_w_stride, args.species, args.sc_skip16,
            args.ro_W1, args.ro_b1, args.ro_W2, args.ro_act_c,
            args.d_hidden16, args.out_energy, args.dD,
            args.dmid[0], args.dmid[1], args.dmid[2], args.dmid[3]);
    } else {
        const unsigned grid = (unsigned)((args.N + 7) / 8);
        const float osb0 = args.os_bwd[0] * q_mult;
        const float osb1 = args.os_bwd[1] * q_mult;
        const float osb2 = args.os_bwd[2] * q_mult;
        const float osb3 = args.os_bwd[3] * q_mult;
        auto fn = q_h16 ? l1_op_fused_b8_kernel<true> : l1_op_fused_b8_kernel<false>;
        fn<<<grid, 256, kSmemB8, stream>>>(
            args.N, mid0, mid1, mid2, mid3, Wf0, Wf1, Wf2, Wf3,
            args.os_fwd[0], args.os_fwd[1], args.os_fwd[2], args.os_fwd[3],
            Wb0, Wb1, Wb2, Wb3,
            args.sA_bwd[0], args.sA_bwd[1], args.sA_bwd[2], args.sA_bwd[3],
            osb0, osb1, osb2, osb3,
            args.D, args.prod_w, args.prod_w_stride, args.species, args.sc_skip16,
            args.ro_W1, args.ro_b1, args.ro_W2, args.ro_act_c,
            args.d_hidden16, args.out_energy, args.dD,
            args.dmid[0], args.dmid[1], args.dmid[2], args.dmid[3]);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("l1_op_fuse_launch CUDA error: ") + cudaGetErrorString(err));
}

#else  // defined(LOUP_HIP)

bool l1_op_fuse_init() { return false; }

bool l1_op_fuse_supported(int, int, int, int, int, int, const int[4], const int[4],
                          const char*, int, int, int, int, bool, bool, bool, bool, cudaStream_t) {
    return false;
}

void l1_op_fuse_launch(const L1OpFuseArgs&, cudaStream_t) {
    throw std::runtime_error("l1_op_fuse_launch unavailable in LOUP_HIP build");
}

#endif  // !defined(LOUP_HIP)

}  // namespace loup
