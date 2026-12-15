#pragma once
// ============================================================================
// cuda_helpers.cuh — Common PTX MMA, ldmatrix, XOR swizzle, FP16-cubic LUT,
// and warp-sync helpers for Loup-F v2 Gate 0.
//
// Idioms aligned with:
//   - LoupMD-tcunimp/src/tcunimp/tc_unimp_s1_kernels.cuh (md_eval_h2_lut, md_rcp_nr)
//   - LoupMD-tcunimp/src/tcunimp/tc_unimp_s2_kernels.cuh (md_mma16816, md_swz16_chunk)
//   - LoupMD-tcunimp/src/tcunimp/tc_unimp_s2v3.cuh       (v3_ldsm_x4, v3_ldsm_x4_t)
//   - Loup_Foundation_Pareto.md §2-§5 (14-wide packet, 32 B record, 2 MMAs/tile)
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace loup_f {

static constexpr uint32_t LF_FULL = 0xFFFFFFFFu;
static constexpr int LUT_NI = 64;

#define LF_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(err__));                            \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// Warp barrier with full compiler memory clobber (matches V2_WSYNC in tc_unimp_s2v2.cuh)
#define LF_WSYNC()                                                              \
    do {                                                                        \
        asm volatile("" ::: "memory");                                          \
        __syncwarp();                                                           \
        asm volatile("" ::: "memory");                                          \
    } while (0)

// Symmetric unordered species-pair index in [0, S*(S+1)/2)
__host__ __device__ __forceinline__ int sym_pair(int a, int b, int S) {
    int lo = (a < b) ? a : b;
    int hi = (a < b) ? b : a;
    return lo * S - ((lo * (lo - 1)) >> 1) + (hi - lo);
}

__host__ __device__ __forceinline__ int num_sym_pairs(int S) {
    return (S * (S + 1)) >> 1;
}

// Fast reciprocal with 1 Newton-Raphson step (matches md_rcp_nr in tc_unimp_s1_kernels.cuh)
__device__ __forceinline__ float md_rcp_nr(float x) {
    float q;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(x));
    return fmaf(q, fmaf(-x, q, 1.0f), q);
}

__device__ __forceinline__ uint32_t md_h2u(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float2 md_u2f2(uint32_t u) {
    __half2 h;
    *reinterpret_cast<uint32_t*>(&h) = u;
    return __half22float2(h);
}

__device__ __forceinline__ uint4 md_pack_h8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7)
{
    __half2 h0 = __floats2half2_rn(f0, f1);
    __half2 h1 = __floats2half2_rn(f2, f3);
    __half2 h2 = __floats2half2_rn(f4, f5);
    __half2 h3 = __floats2half2_rn(f6, f7);
    return make_uint4(md_h2u(h0), md_h2u(h1), md_h2u(h2), md_h2u(h3));
}

__device__ __forceinline__ void md_unpack_u4_scaled(uint4 u, float sc, float out[8]) {
    float2 f0 = md_u2f2(u.x);
    float2 f1 = md_u2f2(u.y);
    float2 f2 = md_u2f2(u.z);
    float2 f3 = md_u2f2(u.w);
    out[0] = f0.x * sc; out[1] = f0.y * sc;
    out[2] = f1.x * sc; out[3] = f1.y * sc;
    out[4] = f2.x * sc; out[5] = f2.y * sc;
    out[6] = f3.x * sc; out[7] = f3.y * sc;
}

// Paired FP16 cubic LUT evaluation (value + derivative w.r.t. bin coordinate xi)
__device__ __forceinline__ void md_eval_h2_lut(
    uint4 pack, float xi, float& v0, float& dv0, float& v1, float& dv1)
{
    float2 c0 = md_u2f2(pack.x);
    float2 c1 = md_u2f2(pack.y);
    float2 c2 = md_u2f2(pack.z);
    float2 c3 = md_u2f2(pack.w);
    float t2_0 = fmaf(c3.x, xi, c2.x);
    float t1_0 = fmaf(t2_0, xi, c1.x);
    v0  = fmaf(t1_0, xi, c0.x);
    dv0 = fmaf(fmaf(c3.x, xi, t2_0), xi, t1_0);
    float t2_1 = fmaf(c3.y, xi, c2.y);
    float t1_1 = fmaf(t2_1, xi, c1.y);
    v1  = fmaf(t1_1, xi, c0.y);
    dv1 = fmaf(fmaf(c3.y, xi, t2_1), xi, t1_1);
}

__device__ __forceinline__ void md_eval_h2_val(uint4 pack, float xi, float& v0, float& v1) {
    float2 c0 = md_u2f2(pack.x);
    float2 c1 = md_u2f2(pack.y);
    float2 c2 = md_u2f2(pack.z);
    float2 c3 = md_u2f2(pack.w);
    v0 = fmaf(fmaf(fmaf(c3.x, xi, c2.x), xi, c1.x), xi, c0.x);
    v1 = fmaf(fmaf(fmaf(c3.y, xi, c2.y), xi, c1.y), xi, c0.y);
}

// XOR swizzle for 16x16 half tiles (0 padding, bank-conflict-free for ldmatrix x4 & x4.trans)
__host__ __device__ __forceinline__ int md_swz16_chunk(int r, int c8) {
    return (c8 ^ ((r >> 2) & 1)) << 3;
}

// PTX Tensor Core MMA m16n8k16 (sm_80 / sm_86 / sm_89 / sm_120)
__device__ __forceinline__ void md_mma16816(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// ldmatrix with "memory" clobber (matches tc_unimp_s2v3.cuh)
__device__ __forceinline__ void v3_ldsm_x4(uint32_t (&r)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
#else
    (void)smem_ptr; r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

__device__ __forceinline__ void v3_ldsm_x4_t(uint32_t (&r)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
#else
    (void)smem_ptr; r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

// ldmatrix m8n8.x2.trans for 16x8 row-major FP16 B-operand of m16n8k16.row.col
__device__ __forceinline__ void lf_ldsm_x2_t(uint32_t (&r)[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr) : "memory");
#else
    (void)smem_ptr; r[0] = r[1] = 0;
#endif
}

inline float host_uint_as_float(uint32_t u) {
    float f = 0.0f;
    const char* s = reinterpret_cast<const char*>(&u);
    char* d = reinterpret_cast<char*>(&f);
    for (int k = 0; k < 4; ++k) d[k] = s[k];
    return f;
}

// Host-side FP16 packing helper (exact IEEE 754 round-to-nearest-even)
inline uint32_t host_pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    uint32_t u = 0;
    static_assert(sizeof(__half2) == sizeof(uint32_t), "half2 must be 4B");
    const char* src = reinterpret_cast<const char*>(&h);
    char* dst = reinterpret_cast<char*>(&u);
    for (int k = 0; k < 4; ++k) dst[k] = src[k];
    return u;
}

inline uint4 host_pack_h8(const float v[8]) {
    return make_uint4(
        host_pack_h2(v[0], v[1]),
        host_pack_h2(v[2], v[3]),
        host_pack_h2(v[4], v[5]),
        host_pack_h2(v[6], v[7]));
}

} // namespace loup_f
