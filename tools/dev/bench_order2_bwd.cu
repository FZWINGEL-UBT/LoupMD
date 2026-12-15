// Standalone GPU Gate A (Operator Equivalence + Index-Coded MMA + Signed Bias + Extreme Scales)
// and Sustained 5,000-Atom SrTiO3 Kernel Timing Harness for Order 2 Ladder + 2-Edge SIMT.
//
// Build on Colab GPU VM:
//   nvcc -O3 -std=c++17 -arch=sm_80 -Isrc -diag-suppress=177 tools/dev/bench_order2_bwd.cu -o /tmp/bench_order2_bwd
//   /tmp/bench_order2_bwd
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "generated_conv.cuh"

// Include our Order 2 Step 1, Step 2, Step 3 (MMA), and 2-Edge SIMT kernels directly
namespace loup_o2 {

__device__ __forceinline__ void load_planes_prologue(
    int rcv, int tid, int C,
    const float* __restrict__ dmid0, const float* __restrict__ dmid1,
    const float* __restrict__ dmid2, const float* __restrict__ dmid3,
    float* s_q) {
  for (int ch = tid; ch < C; ch += 256) {
    const float g_1_0 = __ldg(dmid0 + ((int64_t)rcv * 1 + 0) * 2 * C + 1 * C + ch);
    const float q0 = 0x1.0000000000000p+0f * g_1_0;
    const float g_4_0 = __ldg(dmid1 + ((int64_t)rcv * 3 + 0) * 3 * C + 2 * C + ch);
    const float g_4_1 = __ldg(dmid1 + ((int64_t)rcv * 3 + 1) * 3 * C + 2 * C + ch);
    const float g_4_2 = __ldg(dmid1 + ((int64_t)rcv * 3 + 2) * 3 * C + 2 * C + ch);
    const float q1 = 0x1.3988e20000000p+0f * g_4_0;
    const float q2 = 0x1.3988e20000000p+0f * g_4_1;
    const float q3 = 0x1.3988e20000000p+0f * g_4_2;
    const float g_7_0 = __ldg(dmid2 + ((int64_t)rcv * 5 + 0) * 3 * C + 2 * C + ch);
    const float g_7_1 = __ldg(dmid2 + ((int64_t)rcv * 5 + 1) * 3 * C + 2 * C + ch);
    const float g_7_2 = __ldg(dmid2 + ((int64_t)rcv * 5 + 2) * 3 * C + 2 * C + ch);
    const float g_7_3 = __ldg(dmid2 + ((int64_t)rcv * 5 + 3) * 3 * C + 2 * C + ch);
    const float g_7_4 = __ldg(dmid2 + ((int64_t)rcv * 5 + 4) * 3 * C + 2 * C + ch);
    const float q4 = -0x1.4a7e9c0000000p-1f * g_7_2 + -0x1.1e377a0000000p+0f * g_7_4;
    const float q5 = 0x1.1e377a0000000p+0f * g_7_1;
    const float q6 = 0x1.1e377a0000000p+0f * g_7_0;
    const float q7 = 0x1.4a7e9c0000000p+0f * g_7_2;
    const float q8 = 0x1.1e377a0000000p+0f * g_7_3;
    const float g_3_0 = __ldg(dmid1 + ((int64_t)rcv * 3 + 0) * 3 * C + 1 * C + ch);
    const float g_3_1 = __ldg(dmid1 + ((int64_t)rcv * 3 + 1) * 3 * C + 1 * C + ch);
    const float g_3_2 = __ldg(dmid1 + ((int64_t)rcv * 3 + 2) * 3 * C + 1 * C + ch);
    const float q9 = 0x1.279a740000000p-1f * g_3_0;
    const float q10 = 0x1.279a740000000p-1f * g_3_1;
    const float q11 = 0x1.279a740000000p-1f * g_3_2;
    const float g_6_0 = __ldg(dmid2 + ((int64_t)rcv * 5 + 0) * 3 * C + 1 * C + ch);
    const float g_6_1 = __ldg(dmid2 + ((int64_t)rcv * 5 + 1) * 3 * C + 1 * C + ch);
    const float g_6_2 = __ldg(dmid2 + ((int64_t)rcv * 5 + 2) * 3 * C + 1 * C + ch);
    const float g_6_3 = __ldg(dmid2 + ((int64_t)rcv * 5 + 3) * 3 * C + 1 * C + ch);
    const float g_6_4 = __ldg(dmid2 + ((int64_t)rcv * 5 + 4) * 3 * C + 1 * C + ch);
    const float q12 = -0x1.43d1360000000p-2f * g_6_2 + -0x1.186f180000000p-1f * g_6_4;
    const float q13 = 0x1.186f180000000p-1f * g_6_1;
    const float q14 = 0x1.186f180000000p-1f * g_6_0;
    const float q15 = 0x1.43d1360000000p-1f * g_6_2;
    const float q16 = 0x1.186f180000000p-1f * g_6_3;
    const float g_9_0 = __ldg(dmid3 + ((int64_t)rcv * 7 + 0) * 2 * C + 1 * C + ch);
    const float g_9_1 = __ldg(dmid3 + ((int64_t)rcv * 7 + 1) * 2 * C + 1 * C + ch);
    const float g_9_2 = __ldg(dmid3 + ((int64_t)rcv * 7 + 2) * 2 * C + 1 * C + ch);
    const float g_9_3 = __ldg(dmid3 + ((int64_t)rcv * 7 + 3) * 2 * C + 1 * C + ch);
    const float g_9_4 = __ldg(dmid3 + ((int64_t)rcv * 7 + 4) * 2 * C + 1 * C + ch);
    const float g_9_5 = __ldg(dmid3 + ((int64_t)rcv * 7 + 5) * 2 * C + 1 * C + ch);
    const float g_9_6 = __ldg(dmid3 + ((int64_t)rcv * 7 + 6) * 2 * C + 1 * C + ch);
    const float q17 = -0x1.08fc340000000p-1f * g_9_0 + -0x1.9a83660000000p-2f * g_9_2;
    const float q18 = -0x1.4f2ec40000000p-2f * g_9_3 + -0x1.b0b80e0000000p-2f * g_9_5;
    const float q19 = -0x1.11acee0000000p-3f * g_9_4 + -0x1.08fc340000000p-1f * g_9_6;
    const float q20 = 0x1.11acee0000000p-1f * g_9_2;
    const float q21 = 0x1.b0b80e0000000p-2f * g_9_1;
    const float q22 = 0x1.4f2ec40000000p-1f * g_9_3;
    const float q23 = 0x1.11acee0000000p-1f * g_9_4;
    const float g_0_0 = __ldg(dmid0 + ((int64_t)rcv * 1 + 0) * 2 * C + 0 * C + ch);
    const float q24 = 0x1.0000000000000p+0f * g_0_0;
    const float g_2_0 = __ldg(dmid1 + ((int64_t)rcv * 3 + 0) * 3 * C + 0 * C + ch);
    const float g_2_1 = __ldg(dmid1 + ((int64_t)rcv * 3 + 1) * 3 * C + 0 * C + ch);
    const float g_2_2 = __ldg(dmid1 + ((int64_t)rcv * 3 + 2) * 3 * C + 0 * C + ch);
    const float q25 = 0x1.0000000000000p+0f * g_2_0;
    const float q26 = 0x1.0000000000000p+0f * g_2_1;
    const float q27 = 0x1.0000000000000p+0f * g_2_2;
    const float g_5_0 = __ldg(dmid2 + ((int64_t)rcv * 5 + 0) * 3 * C + 0 * C + ch);
    const float g_5_1 = __ldg(dmid2 + ((int64_t)rcv * 5 + 1) * 3 * C + 0 * C + ch);
    const float g_5_2 = __ldg(dmid2 + ((int64_t)rcv * 5 + 2) * 3 * C + 0 * C + ch);
    const float g_5_3 = __ldg(dmid2 + ((int64_t)rcv * 5 + 3) * 3 * C + 0 * C + ch);
    const float g_5_4 = __ldg(dmid2 + ((int64_t)rcv * 5 + 4) * 3 * C + 0 * C + ch);
    const float q28 = -0x1.0000000000000p-1f * g_5_2 + -0x1.bb67ae0000000p-1f * g_5_4;
    const float q29 = 0x1.bb67ae0000000p-1f * g_5_1;
    const float q30 = 0x1.bb67ae0000000p-1f * g_5_0;
    const float q31 = 0x1.0000000000000p+0f * g_5_2;
    const float q32 = 0x1.bb67ae0000000p-1f * g_5_3;
    const float g_8_0 = __ldg(dmid3 + ((int64_t)rcv * 7 + 0) * 2 * C + 0 * C + ch);
    const float g_8_1 = __ldg(dmid3 + ((int64_t)rcv * 7 + 1) * 2 * C + 0 * C + ch);
    const float g_8_2 = __ldg(dmid3 + ((int64_t)rcv * 7 + 2) * 2 * C + 0 * C + ch);
    const float g_8_3 = __ldg(dmid3 + ((int64_t)rcv * 7 + 3) * 2 * C + 0 * C + ch);
    const float g_8_4 = __ldg(dmid3 + ((int64_t)rcv * 7 + 4) * 2 * C + 0 * C + ch);
    const float g_8_5 = __ldg(dmid3 + ((int64_t)rcv * 7 + 5) * 2 * C + 0 * C + ch);
    const float g_8_6 = __ldg(dmid3 + ((int64_t)rcv * 7 + 6) * 2 * C + 0 * C + ch);
    const float q33 = -0x1.94c5840000000p-1f * g_8_0 + -0x1.3988e20000000p-1f * g_8_2;
    const float q34 = -0x1.0000000000000p-1f * g_8_3 + -0x1.4a7e9c0000000p-1f * g_8_5;
    const float q35 = -0x1.a20bd80000000p-3f * g_8_4 + -0x1.94c5840000000p-1f * g_8_6;
    const float q36 = 0x1.a20bd80000000p-1f * g_8_2;
    const float q37 = 0x1.4a7e9c0000000p-1f * g_8_1;
    const float q38 = 0x1.0000000000000p+0f * g_8_3;
    const float q39 = 0x1.a20bd80000000p-1f * g_8_4;
    reinterpret_cast<float4*>(s_q)[0 * 128 + ch] = make_float4(q0, q1, q2, q3);
    reinterpret_cast<float4*>(s_q)[1 * 128 + ch] = make_float4(q4, q5, q6, q7);
    reinterpret_cast<float4*>(s_q)[2 * 128 + ch] = make_float4(q8, q9, q10, q11);
    reinterpret_cast<float4*>(s_q)[3 * 128 + ch] = make_float4(q12, q13, q14, q15);
    reinterpret_cast<float4*>(s_q)[4 * 128 + ch] = make_float4(q16, q17, q18, q19);
    reinterpret_cast<float4*>(s_q)[5 * 128 + ch] = make_float4(q20, q21, q22, q23);
    reinterpret_cast<float4*>(s_q)[6 * 128 + ch] = make_float4(q24, q25, q26, q27);
    reinterpret_cast<float4*>(s_q)[7 * 128 + ch] = make_float4(q28, q29, q30, q31);
    reinterpret_cast<float4*>(s_q)[8 * 128 + ch] = make_float4(q32, q33, q34, q35);
    reinterpret_cast<float4*>(s_q)[9 * 128 + ch] = make_float4(q36, q37, q38, q39);
  }
}

#if !defined(LOUP_HIP)
template <int SHIFT_S>
__device__ __forceinline__ void split_h2(float a, float b, unsigned& hi, unsigned& lo) {
  constexpr float kScale = (SHIFT_S == 10) ? 1024.0f : 2048.0f;
  const __half2 hh = __floats2half2_rn(a, b);
  const float2 hf = __half22float2(hh);
  const __half2 hl = __floats2half2_rn((a - hf.x) * kScale, (b - hf.y) * kScale);
  hi = *reinterpret_cast<const unsigned*>(&hh);
  lo = *reinterpret_cast<const unsigned*>(&hl);
}

__device__ __forceinline__ unsigned movmatrix_trans_b16(unsigned a) {
  unsigned d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}

__device__ __forceinline__ void mma_m16n8k8_f32(float (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma_m16n8k16_f32(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                 unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void jam4_nz(float (&d)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (d[i] != 0.0f) d[i] = __int_as_float(__float_as_int(d[i]) | 1);
  }
}

// Hardware index-coded unit test kernel for Z = H@Q and L = B@Q^T via movmatrix + m16n8k8 + m16n8k16
template <int SHIFT_S>
__global__ void test_mma_index_coded_kernel(const float* H, const float* Q, const float* B, float* Z_out, float* L_out) {
  const int lane = threadIdx.x & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  constexpr float kInv = (SHIFT_S == 10) ? 0x1.0p-10f : 0x1.0p-11f;
  unsigned h_h0, h_h1, h_l0, h_l1;
  split_h2<SHIFT_S>(H[grp * 8 + 2 * t4], H[grp * 8 + 2 * t4 + 1], h_h0, h_l0);
  split_h2<SHIFT_S>(H[(grp + 8) * 8 + 2 * t4], H[(grp + 8) * 8 + 2 * t4 + 1], h_h1, h_l1);
  unsigned qt_h, qt_l;
  split_h2<SHIFT_S>(Q[grp * 8 + 2 * t4], Q[grp * 8 + 2 * t4 + 1], qt_h, qt_l);
  unsigned q_h = movmatrix_trans_b16(qt_h);
  unsigned q_l = movmatrix_trans_b16(qt_l);
  float zh[4] = {0, 0, 0, 0}, zl[4] = {0, 0, 0, 0};
  mma_m16n8k8_f32(zh, h_h0, h_h1, q_h);
  jam4_nz(zh);
  mma_m16n8k16_f32(zl, h_l0, h_l1, h_h0, h_h1, q_h, q_l);
  Z_out[grp * 8 + 2 * t4] = fmaf(kInv, zl[0], zh[0]);
  Z_out[grp * 8 + 2 * t4 + 1] = fmaf(kInv, zl[1], zh[1]);
  Z_out[(grp + 8) * 8 + 2 * t4] = fmaf(kInv, zl[2], zh[2]);
  Z_out[(grp + 8) * 8 + 2 * t4 + 1] = fmaf(kInv, zl[3], zh[3]);

  unsigned b_h0, b_h1, b_l0, b_l1;
  split_h2<SHIFT_S>(B[grp * 8 + 2 * t4], B[grp * 8 + 2 * t4 + 1], b_h0, b_l0);
  split_h2<SHIFT_S>(B[(grp + 8) * 8 + 2 * t4], B[(grp + 8) * 8 + 2 * t4 + 1], b_h1, b_l1);
  float lh[4] = {0, 0, 0, 0}, ll[4] = {0, 0, 0, 0};
  mma_m16n8k8_f32(lh, b_h0, b_h1, qt_h);
  jam4_nz(lh);
  mma_m16n8k16_f32(ll, b_l0, b_l1, b_h0, b_h1, qt_h, qt_l);
  L_out[grp * 8 + 2 * t4] = fmaf(kInv, ll[0], lh[0]);
  L_out[grp * 8 + 2 * t4 + 1] = fmaf(kInv, ll[1], lh[1]);
  L_out[(grp + 8) * 8 + 2 * t4] = fmaf(kInv, ll[2], lh[2]);
  L_out[(grp + 8) * 8 + 2 * t4 + 1] = fmaf(kInv, ll[3], lh[3]);
}
#endif

__device__ __forceinline__ void col8_pow2_scale(float amax, float& scale, float& inv_scale) {
  float other;
  other = loup_shfl_xor32(amax, 4);  amax = other > amax ? other : amax;
  other = loup_shfl_xor32(amax, 8);  amax = other > amax ? other : amax;
  other = loup_shfl_xor32(amax, 16); amax = other > amax ? other : amax;
  if (amax > 0.0f && isfinite(amax)) {
    const int e = (int)((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    const int ec = e < -60 ? -60 : (e > 60 ? 60 : e);
    scale = __uint_as_float((unsigned)(127 - ec) << 23);
    inv_scale = __uint_as_float((unsigned)(127 + ec) << 23);
  } else {
    scale = 1.0f;
    inv_scale = 1.0f;
  }
}

__device__ __forceinline__ void row4_pow2_scale(float amax, float& scale, float& inv_scale) {
  float other;
  other = loup_shfl_xor_w(amax, 1, 4); amax = other > amax ? other : amax;
  other = loup_shfl_xor_w(amax, 2, 4); amax = other > amax ? other : amax;
  if (amax > 0.0f && isfinite(amax)) {
    const int e = (int)((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    const int ec = e < -120 ? -120 : (e > 120 ? 120 : e);
    scale = __uint_as_float((unsigned)(127 - ec) << 23);
    inv_scale = __uint_as_float((unsigned)(127 + ec) << 23);
  } else {
    scale = 1.0f;
    inv_scale = 1.0f;
  }
}

__device__ __forceinline__ float read_q8_elem(const float* s_q, int m, int ch) {
  if (m < 3) {
    const float4 p8 = reinterpret_cast<const float4*>(s_q)[8 * 128 + ch];
    return m == 0 ? p8.y : (m == 1 ? p8.z : p8.w);
  } else if (m < 7) {
    const float4 p9 = reinterpret_cast<const float4*>(s_q)[9 * 128 + ch];
    return m == 3 ? p9.x : (m == 4 ? p9.y : (m == 5 ? p9.z : p9.w));
  }
  return 0.0f;
}

template <bool EXPANDED>
__device__ __forceinline__ void eval_w_dw(
    int pk, int ch, int64_t slab, const uint2* __restrict__ packed_table,
    const float4* __restrict__ expanded, unsigned bias_shift,
    float s1, float s2, float s3, float ds2, float ds3, float nw_hb, float ndt_hb,
    float& w, float& dw) {
  if constexpr (EXPANDED) {
    const float4 v = __ldg(expanded + slab * 1280 + pk * 128 + ch);
    w = fmaf(s3, v.w, fmaf(s2, v.z, fmaf(s1, v.y, v.x)));
    dw = fmaf(ds3, v.w, fmaf(ds2, v.z, v.y));
  } else {
    const uint2 c = __ldg(packed_table + slab * 1280 + pk * 128 + ch);
    const unsigned eb0 = (c.y & 0x0F800000u) + bias_shift;
    const float eb_f = __uint_as_float(eb0);
    const float r0 = __uint_as_float((c.x & 0x7FFFF8u) | eb0);
    const float r1 = __uint_as_float((c.y & 0x7FFFF0u) | eb0);
    const float r2 = __uint_as_float((__funnelshift_l(c.x, c.x, 20) & 0x7FF800u) | eb0);
    const float r3 = __uint_as_float((__funnelshift_l(c.y, c.y, 19) & 0x7F8000u) | eb0);
    w = fmaf(s3, r3, fmaf(s2, r2, fmaf(s1, r1, fmaf(nw_hb, eb_f, r0))));
    dw = fmaf(ds3, r3, fmaf(ds2, r2, fmaf(ndt_hb, eb_f, r1)));
  }
}

__device__ __forceinline__ void fold4_and_store(
    int lane, int e, int64_t slab, float t, float sxi, float inv_d,
    float nx, float ny, float nz, int sh_perm, float dD1_r,
    const float4* __restrict__ density_table, const float* __restrict__ dD,
    float pull_Gx, float pull_Gy, float pull_Gz, float pull_R,
    float* __restrict__ edge_dvec, int dvec_assign) {
  const bool up16 = (lane & 16) != 0, up8 = (lane & 8) != 0;
  const float f0 = (up16 ? pull_Gz : pull_Gx) + loup_shfl_xor32(up16 ? pull_Gx : pull_Gz, 16);
  const float f1 = (up16 ? pull_R : pull_Gy) + loup_shfl_xor32(up16 ? pull_Gy : pull_R, 16);
  float f = (up8 ? f1 : f0) + loup_shfl_xor32(up8 ? f0 : f1, 8);
  f += loup_shfl_xor32(f, 4);
  f += loup_shfl_xor32(f, 2);
  f += loup_shfl_xor32(f, 1);
  pull_Gx = f;
  pull_Gy = loup_shfl32(f, 8);
  pull_Gz = loup_shfl32(f, 16);
  pull_R = loup_shfl32(f, 24);
  if (lane == 0) {
    float ddens = 0.0f;
    if (dD && dD1_r != 0.0f) {
      const float4 dc = __ldg(density_table + slab);
      ddens = fmaf(t, fmaf(3.0f * dc.w, t, 2.0f * dc.z), dc.y) * sxi;
    }
    const float fn = pull_Gx * nx + pull_Gy * ny + pull_Gz * nz;
    const float rad = fmaf(pull_R, sxi * loup::kConvSlopeScale, dD1_r * ddens);
    float fx = fmaf(nx, rad - fn * inv_d, pull_Gx * inv_d);
    float fy = fmaf(ny, rad - fn * inv_d, pull_Gy * inv_d);
    float fz = fmaf(nz, rad - fn * inv_d, pull_Gz * inv_d);
    if (sh_perm) { const float tx = fx, ty = fy, tz = fz; fx = tz; fy = tx; fz = ty; }
    if (dvec_assign) {
      edge_dvec[(int64_t)e * 3 + 0] = fx;
      edge_dvec[(int64_t)e * 3 + 1] = fy;
      edge_dvec[(int64_t)e * 3 + 2] = fz;
    } else {
      atomicAdd(edge_dvec + (int64_t)e * 3 + 0, fx);
      atomicAdd(edge_dvec + (int64_t)e * 3 + 1, fy);
      atomicAdd(edge_dvec + (int64_t)e * 3 + 2, fz);
    }
  }
}

// Step 1: Stock lane ownership + late scalar pullback on Path 8
template <bool EXPANDED>
#if defined(LOUP_HIP)
__global__ void __launch_bounds__(256) gconv_bwd_step1_p8(
#else
__global__ void __launch_bounds__(256, 4) gconv_bwd_step1_p8(
#endif
    int N, int sh_perm,
    const int* __restrict__ row_ptr, const int* __restrict__ senders, const float4* __restrict__ vec_len,
    const int* __restrict__ act_slab, const float2* __restrict__ act_t_sx,
    const uint2* __restrict__ packed_table, const float4* __restrict__ density_table,
    unsigned bias_shift, const float* __restrict__ x0_p, const float* __restrict__ x1_p,
    const float* __restrict__ dmid0, const float* __restrict__ dmid1,
    const float* __restrict__ dmid2, const float* __restrict__ dmid3,
    const float* __restrict__ dD, float* __restrict__ dx0_p, float* __restrict__ dx1_p,
    float* __restrict__ edge_dvec, int dvec_assign, const float4* __restrict__ expanded) {
  extern __shared__ float s_q[];
  __shared__ float s_h3[8][8];
  constexpr int C = 128;
  const int rcv = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  if (rcv >= N) return;
  const float dD1_r = dD ? __ldg(dD + rcv) : 0.0f;
  load_planes_prologue(rcv, tid, C, dmid0, dmid1, dmid2, dmid3, s_q);
  __syncthreads();
  const int eb = row_ptr[rcv], ee = row_ptr[rcv + 1];
  for (int e = eb + wid; e < ee; e += 8) {
    const float4 vl = __ldg(vec_len + e);
    const int snd = senders[e];
    const float ux = sh_perm ? vl.y : vl.x, uy = sh_perm ? vl.z : vl.y, uz = sh_perm ? vl.x : vl.z;
    const float dd = vl.w > loup::EPS_SH ? vl.w : loup::EPS_SH;
    const float inv_d = 1.0f / dd;
    const float nx = ux * inv_d, ny = uy * inv_d, nz = uz * inv_d;
    const int64_t slab = (int64_t)__ldg(act_slab + e);
    const float2 tsx = __ldg(act_t_sx + e);
    const float t = tsx.x, sxi = fabsf(tsx.y);
    const float s = t - 0.5f, s_sq = s * s;
    const float s1 = s * 0x1.0p-8f, s2 = s_sq * 0x1.0p-14f, s3 = s * s_sq * 0x1.0p-19f;
    const float ds2 = (2.0f * s) * 0x1.0p-6f, ds3 = (3.0f * s_sq) * 0x1.0p-11f;
    const float nw_hb = -1.5f * (1.0f + s1 + s2 + s3), ndt_hb = -1.5f * (1.0f + ds2 + ds3);
    if (lane == 0) {
      const float a = nx * nx - nz * nz, b = ny * ny - nz * nz;
      const float d = 2.0f * nx * nz, ev = 2.0f * ny * nz;
      s_h3[wid][0] = nx * a - nz * d;
      s_h3[wid][1] = 3.0f * ny * a;
      s_h3[wid][2] = nx * d + nz * a;
      s_h3[wid][3] = 3.0f * nx * b;
      s_h3[wid][4] = 3.0f * nx * ev;
      s_h3[wid][5] = ny * b - nz * ev;
      s_h3[wid][6] = ny * ev + nz * b;
    }
    loup_sync32();

    float pull_Gx = 0.0f, pull_Gy = 0.0f, pull_Gz = 0.0f, pull_R = 0.0f;
#pragma unroll 1
    for (int ch = lane; ch < C; ch += 32) {
      const float4* sq4 = reinterpret_cast<const float4*>(s_q + ch * 4);
      const float xx = __ldg(x1_p + ((int64_t)snd * 3 + 0) * C + ch);
      const float xy = __ldg(x1_p + ((int64_t)snd * 3 + 1) * C + ch);
      const float xz = __ldg(x1_p + ((int64_t)snd * 3 + 2) * C + ch);
      float dx1_0 = 0.0f, dx1_1 = 0.0f, dx1_2 = 0.0f;
      const float A = xx * nx + xy * ny + xz * nz;
      float w_xx = 0.0f, w, dw;
      const float4 Q0 = sq4[0];
      eval_w_dw<EXPANDED>(1, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      w_xx = fmaf(w, Q0.x, w_xx); pull_R = fmaf(dw, A * Q0.x, pull_R);
      eval_w_dw<EXPANDED>(4, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      {
        const float h = Q0.y * nx + Q0.z * ny + Q0.w * nz;
        const float B = xx * Q0.y + xy * Q0.z + xz * Q0.w;
        pull_R = fmaf(dw, fmaf(-0x1.5555560000000p-2f, B, A * h), pull_R);
        w_xx = fmaf(w, h, w_xx);
        const float wA = w * A, wk = w * 0x1.5555560000000p-2f;
        pull_Gx = fmaf(wA, Q0.y, pull_Gx); pull_Gy = fmaf(wA, Q0.z, pull_Gy); pull_Gz = fmaf(wA, Q0.w, pull_Gz);
        dx1_0 = fmaf(-wk, Q0.y, dx1_0); dx1_1 = fmaf(-wk, Q0.z, dx1_1); dx1_2 = fmaf(-wk, Q0.w, dx1_2);
      }
      const float4 Q1 = sq4[128], Q2 = sq4[256];
      eval_w_dw<EXPANDED>(7, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      {
        const float qzz = -Q1.x - Q1.w;
        const float vx = Q1.x * nx + Q1.y * ny + Q1.z * nz;
        const float vy = Q1.y * nx + Q1.w * ny + Q2.x * nz;
        const float vz = Q1.z * nx + Q2.x * ny + qzz * nz;
        const float h = nx * vx + ny * vy + nz * vz;
        const float B2 = xx * vx + xy * vy + xz * vz;
        pull_R = fmaf(dw, fmaf(-0x1.99999a0000000p-2f, B2, A * h), pull_R);
        w_xx = fmaf(w, h, w_xx);
        const float wA2 = 2.0f * w * A, wk2 = 0x1.99999a0000000p-2f * w;
        pull_Gx = fmaf(wA2, vx, fmaf(-wk2, Q1.x * xx + Q1.y * xy + Q1.z * xz, pull_Gx));
        pull_Gy = fmaf(wA2, vy, fmaf(-wk2, Q1.y * xx + Q1.w * xy + Q2.x * xz, pull_Gy));
        pull_Gz = fmaf(wA2, vz, fmaf(-wk2, Q1.z * xx + Q2.x * xy + qzz * xz, pull_Gz));
        dx1_0 = fmaf(-wk2, vx, dx1_0); dx1_1 = fmaf(-wk2, vy, dx1_1); dx1_2 = fmaf(-wk2, vz, dx1_2);
      }
      pull_Gx = fmaf(w_xx, xx, pull_Gx); pull_Gy = fmaf(w_xx, xy, pull_Gy); pull_Gz = fmaf(w_xx, xz, pull_Gz);
      dx1_0 = fmaf(w_xx, nx, dx1_0); dx1_1 = fmaf(w_xx, ny, dx1_1); dx1_2 = fmaf(w_xx, nz, dx1_2);
      eval_w_dw<EXPANDED>(3, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      pull_R = fmaf(dw, xx * Q2.y + xy * Q2.z + xz * Q2.w, pull_R);
      dx1_0 = fmaf(w, Q2.y, dx1_0); dx1_1 = fmaf(w, Q2.z, dx1_1); dx1_2 = fmaf(w, Q2.w, dx1_2);
      const float4 Q3 = sq4[384], Q4 = sq4[512];
      eval_w_dw<EXPANDED>(6, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      {
        const float qzz = -Q3.x - Q3.w;
        const float vx = Q3.x * nx + Q3.y * ny + Q3.z * nz;
        const float vy = Q3.y * nx + Q3.w * ny + Q4.x * nz;
        const float vz = Q3.z * nx + Q4.x * ny + qzz * nz;
        pull_R = fmaf(dw, xx * vx + xy * vy + xz * vz, pull_R);
        dx1_0 = fmaf(w, vx, dx1_0); dx1_1 = fmaf(w, vy, dx1_1); dx1_2 = fmaf(w, vz, dx1_2);
        pull_Gx = fmaf(w, Q3.x * xx + Q3.y * xy + Q3.z * xz, pull_Gx);
        pull_Gy = fmaf(w, Q3.y * xx + Q3.w * xy + Q4.x * xz, pull_Gy);
        pull_Gz = fmaf(w, Q3.z * xx + Q4.x * xy + qzz * xz, pull_Gz);
      }
      const float4 Q5 = sq4[640];
      eval_w_dw<EXPANDED>(9, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      {
        const float q7 = -Q4.y - Q5.x, q8 = -Q4.z - Q5.z;
        const float Qxx = Q4.y * nx + Q4.z * ny + Q4.w * nz;
        const float Qxy = Q4.z * nx + Q5.x * ny + Q5.y * nz;
        const float Qxz = Q4.w * nx + Q5.y * ny + q7 * nz;
        const float Qyy = Q5.x * nx + Q5.z * ny + Q5.w * nz;
        const float Qyz = Q5.y * nx + Q5.w * ny + q8 * nz;
        const float Qzz = -Qxx - Qyy;
        const float vx = Qxx * nx + Qxy * ny + Qxz * nz;
        const float vy = Qxy * nx + Qyy * ny + Qyz * nz;
        const float vz = Qxz * nx + Qyz * ny + Qzz * nz;
        pull_R = fmaf(dw, xx * vx + xy * vy + xz * vz, pull_R);
        const float w2 = 2.0f * w;
        dx1_0 = fmaf(w, vx, dx1_0); dx1_1 = fmaf(w, vy, dx1_1); dx1_2 = fmaf(w, vz, dx1_2);
        pull_Gx = fmaf(w2, Qxx * xx + Qxy * xy + Qxz * xz, pull_Gx);
        pull_Gy = fmaf(w2, Qxy * xx + Qyy * xy + Qyz * xz, pull_Gy);
        pull_Gz = fmaf(w2, Qxz * xx + Qyz * xy + Qzz * xz, pull_Gz);
      }
      atomicAdd(dx1_p + ((int64_t)snd * 3 + 0) * C + ch, dx1_0);
      atomicAdd(dx1_p + ((int64_t)snd * 3 + 1) * C + ch, dx1_1);
      atomicAdd(dx1_p + ((int64_t)snd * 3 + 2) * C + ch, dx1_2);
    }

    float L0 = 0.0f, L1 = 0.0f, L2 = 0.0f, L3 = 0.0f, L4 = 0.0f, L5 = 0.0f, L6 = 0.0f;
#pragma unroll 1
    for (int ch = lane; ch < C; ch += 32) {
      const float4* sq4 = reinterpret_cast<const float4*>(s_q + ch * 4);
      const float x0 = __ldg(x0_p + (int64_t)snd * C + ch);
      float dx0_acc = 0.0f, pull_R0 = 0.0f, w, dw;
      const float4 Q6 = sq4[768];
      eval_w_dw<EXPANDED>(0, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      dx0_acc = fmaf(w, Q6.x, dx0_acc); pull_R0 = fmaf(dw, Q6.x, pull_R0);
      eval_w_dw<EXPANDED>(2, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      {
        const float h = Q6.y * nx + Q6.z * ny + Q6.w * nz;
        const float wx = w * x0;
        pull_Gx = fmaf(wx, Q6.y, pull_Gx); pull_Gy = fmaf(wx, Q6.z, pull_Gy); pull_Gz = fmaf(wx, Q6.w, pull_Gz);
        dx0_acc = fmaf(w, h, dx0_acc); pull_R0 = fmaf(dw, h, pull_R0);
      }
      const float4 Q7 = sq4[896], Q8 = sq4[1024];
      eval_w_dw<EXPANDED>(5, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      {
        const float qzz = -Q7.x - Q7.w;
        const float vx = Q7.x * nx + Q7.y * ny + Q7.z * nz;
        const float vy = Q7.y * nx + Q7.w * ny + Q8.x * nz;
        const float vz = Q7.z * nx + Q8.x * ny + qzz * nz;
        const float h = nx * vx + ny * vy + nz * vz;
        const float wx = 2.0f * w * x0;
        pull_Gx = fmaf(wx, vx, pull_Gx); pull_Gy = fmaf(wx, vy, pull_Gy); pull_Gz = fmaf(wx, vz, pull_Gz);
        dx0_acc = fmaf(w, h, dx0_acc); pull_R0 = fmaf(dw, h, pull_R0);
      }
      const float4 Q9 = sq4[1152];
      eval_w_dw<EXPANDED>(8, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
      {
        const float h = fmaf(Q8.y, s_h3[wid][0], fmaf(Q8.z, s_h3[wid][1], fmaf(Q8.w, s_h3[wid][2],
                        fmaf(Q9.x, s_h3[wid][3], fmaf(Q9.y, s_h3[wid][4], fmaf(Q9.z, s_h3[wid][5], Q9.w * s_h3[wid][6]))))));
        const float b = w * x0;
        L0 = fmaf(b, Q8.y, L0); L1 = fmaf(b, Q8.z, L1); L2 = fmaf(b, Q8.w, L2);
        L3 = fmaf(b, Q9.x, L3); L4 = fmaf(b, Q9.y, L4); L5 = fmaf(b, Q9.z, L5); L6 = fmaf(b, Q9.w, L6);
        dx0_acc = fmaf(w, h, dx0_acc); pull_R0 = fmaf(dw, h, pull_R0);
      }
      pull_R = fmaf(x0, pull_R0, pull_R);
      atomicAdd(dx0_p + (int64_t)snd * C + ch, dx0_acc);
    }
    {
      const float xxzz = nx * nx - nz * nz, yyzz = ny * ny - nz * nz;
      const float x2y = 2.0f * nx * ny, x2z = 2.0f * nx * nz, y2z = 2.0f * ny * nz;
      const float l7 = -L0 - L3, l8 = -L1 - L5;
      const float vx = L0 * xxzz + L3 * yyzz + L1 * x2y + L2 * x2z + L4 * y2z;
      const float vy = L1 * xxzz + L5 * yyzz + L3 * x2y + L4 * x2z + L6 * y2z;
      const float vz = L2 * xxzz + L6 * yyzz + L4 * x2y + l7 * x2z + l8 * y2z;
      pull_Gx = fmaf(3.0f, vx, pull_Gx); pull_Gy = fmaf(3.0f, vy, pull_Gy); pull_Gz = fmaf(3.0f, vz, pull_Gz);
    }
    fold4_and_store(lane, e, slab, t, sxi, inv_d, nx, ny, nz, sh_perm, dD1_r,
                    density_table, dD, pull_Gx, pull_Gy, pull_Gz, pull_R, edge_dvec, dvec_assign);
  }
}

// Novel Multi-Edge SIMT: 2 consecutive edges per warp + slab-pair table reuse
template <bool EXPANDED, bool SLAB_PAIR = true, int MIN_BLKS = 3>
#if defined(LOUP_HIP)
__global__ void __launch_bounds__(256) gconv_bwd_2edge(
#else
__global__ void __launch_bounds__(256, MIN_BLKS) gconv_bwd_2edge(
#endif
    int N, int sh_perm,
    const int* __restrict__ row_ptr, const int* __restrict__ senders, const float4* __restrict__ vec_len,
    const int* __restrict__ act_slab, const float2* __restrict__ act_t_sx,
    const uint2* __restrict__ packed_table, const float4* __restrict__ density_table,
    unsigned bias_shift, const float* __restrict__ x0_p, const float* __restrict__ x1_p,
    const float* __restrict__ dmid0, const float* __restrict__ dmid1,
    const float* __restrict__ dmid2, const float* __restrict__ dmid3,
    const float* __restrict__ dD, float* __restrict__ dx0_p, float* __restrict__ dx1_p,
    float* __restrict__ edge_dvec, int dvec_assign, const float4* __restrict__ expanded) {
  extern __shared__ float s_q[];
  __shared__ float s_e[8][2][18];
  __shared__ int s_snd[8][2];
  __shared__ int64_t s_slab[8][2];
  constexpr int C = 128;
  const int rcv = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  if (rcv >= N) return;
  const float dD1_r = dD ? __ldg(dD + rcv) : 0.0f;
  load_planes_prologue(rcv, tid, C, dmid0, dmid1, dmid2, dmid3, s_q);
  __syncthreads();
  const int eb = row_ptr[rcv], ee = row_ptr[rcv + 1];

  for (int e0 = eb + 2 * wid; e0 < ee; e0 += 16) {
    const bool has1 = (e0 + 1) < ee;
    if (lane < 2) {
      const int ei = (lane == 0 || !has1) ? e0 : (e0 + 1);
      const float4 vl = __ldg(vec_len + ei);
      const float ux = sh_perm ? vl.y : vl.x, uy = sh_perm ? vl.z : vl.y, uz = sh_perm ? vl.x : vl.z;
      const float dd = vl.w > loup::EPS_SH ? vl.w : loup::EPS_SH;
      const float inv_d = 1.0f / dd;
      const float nx = ux * inv_d, ny = uy * inv_d, nz = uz * inv_d;
      const float2 tsx = __ldg(act_t_sx + ei);
      const float t = tsx.x, sxi = fabsf(tsx.y);
      const float s = t - 0.5f, s_sq = s * s;
      const float s1 = s * 0x1.0p-8f, s2 = s_sq * 0x1.0p-14f, s3 = s * s_sq * 0x1.0p-19f;
      const float ds2 = (2.0f * s) * 0x1.0p-6f, ds3 = (3.0f * s_sq) * 0x1.0p-11f;
      s_e[wid][lane][0] = nx;   s_e[wid][lane][1] = ny;   s_e[wid][lane][2] = nz;   s_e[wid][lane][3] = inv_d;
      s_e[wid][lane][4] = s1;   s_e[wid][lane][5] = s2;   s_e[wid][lane][6] = s3;
      s_e[wid][lane][7] = ds2;  s_e[wid][lane][8] = ds3;
      s_e[wid][lane][9] = -1.5f * (1.0f + s1 + s2 + s3);
      s_e[wid][lane][10] = -1.5f * (1.0f + ds2 + ds3);
      s_e[wid][lane][11] = t;   s_e[wid][lane][12] = sxi;
      s_e[wid][lane][13] = nx * nx - nz * nz;
      s_e[wid][lane][14] = ny * ny - nz * nz;
      s_e[wid][lane][15] = 2.0f * nx * ny;
      s_e[wid][lane][16] = 2.0f * nx * nz;
      s_e[wid][lane][17] = 2.0f * ny * nz;
      s_snd[wid][lane] = senders[ei];
      s_slab[wid][lane] = (int64_t)__ldg(act_slab + ei);
    }
    loup_sync32();
    const bool same_slab = SLAB_PAIR && has1 && (s_slab[wid][0] == s_slab[wid][1]);
    float gx0 = 0.0f, gy0 = 0.0f, gz0 = 0.0f, r0 = 0.0f;
    float gx1 = 0.0f, gy1 = 0.0f, gz1 = 0.0f, r1 = 0.0f;

    auto get_w2 = [&](int pk, int ch, float& w0, float& dw0, float& w1, float& dw1) {
      if constexpr (EXPANDED) {
        const float4 v0 = __ldg(expanded + s_slab[wid][0] * 1280 + pk * 128 + ch);
        w0 = fmaf(s_e[wid][0][6], v0.w, fmaf(s_e[wid][0][5], v0.z, fmaf(s_e[wid][0][4], v0.y, v0.x)));
        dw0 = fmaf(s_e[wid][0][8], v0.w, fmaf(s_e[wid][0][7], v0.z, v0.y));
        if (has1) {
          const float4 v1 = same_slab ? v0 : __ldg(expanded + s_slab[wid][1] * 1280 + pk * 128 + ch);
          w1 = fmaf(s_e[wid][1][6], v1.w, fmaf(s_e[wid][1][5], v1.z, fmaf(s_e[wid][1][4], v1.y, v1.x)));
          dw1 = fmaf(s_e[wid][1][8], v1.w, fmaf(s_e[wid][1][7], v1.z, v1.y));
        }
      } else {
        const uint2 c0 = __ldg(packed_table + s_slab[wid][0] * 1280 + pk * 128 + ch);
        const unsigned eb0 = (c0.y & 0x0F800000u) + bias_shift;
        const float eb_f0 = __uint_as_float(eb0);
        const float a0 = __uint_as_float((c0.x & 0x7FFFF8u) | eb0);
        const float a1 = __uint_as_float((c0.y & 0x7FFFF0u) | eb0);
        const float a2 = __uint_as_float((__funnelshift_l(c0.x, c0.x, 20) & 0x7FF800u) | eb0);
        const float a3 = __uint_as_float((__funnelshift_l(c0.y, c0.y, 19) & 0x7F8000u) | eb0);
        w0 = fmaf(s_e[wid][0][6], a3, fmaf(s_e[wid][0][5], a2, fmaf(s_e[wid][0][4], a1, fmaf(s_e[wid][0][9], eb_f0, a0))));
        dw0 = fmaf(s_e[wid][0][8], a3, fmaf(s_e[wid][0][7], a2, fmaf(s_e[wid][0][10], eb_f0, a1)));
        if (has1) {
          if (same_slab) {
            w1 = fmaf(s_e[wid][1][6], a3, fmaf(s_e[wid][1][5], a2, fmaf(s_e[wid][1][4], a1, fmaf(s_e[wid][1][9], eb_f0, a0))));
            dw1 = fmaf(s_e[wid][1][8], a3, fmaf(s_e[wid][1][7], a2, fmaf(s_e[wid][1][10], eb_f0, a1)));
          } else {
            const uint2 c1 = __ldg(packed_table + s_slab[wid][1] * 1280 + pk * 128 + ch);
            const unsigned eb1 = (c1.y & 0x0F800000u) + bias_shift;
            const float eb_f1 = __uint_as_float(eb1);
            const float b0 = __uint_as_float((c1.x & 0x7FFFF8u) | eb1);
            const float b1 = __uint_as_float((c1.y & 0x7FFFF0u) | eb1);
            const float b2 = __uint_as_float((__funnelshift_l(c1.x, c1.x, 20) & 0x7FF800u) | eb1);
            const float b3 = __uint_as_float((__funnelshift_l(c1.y, c1.y, 19) & 0x7F8000u) | eb1);
            w1 = fmaf(s_e[wid][1][6], b3, fmaf(s_e[wid][1][5], b2, fmaf(s_e[wid][1][4], b1, fmaf(s_e[wid][1][9], eb_f1, b0))));
            dw1 = fmaf(s_e[wid][1][8], b3, fmaf(s_e[wid][1][7], b2, fmaf(s_e[wid][1][10], eb_f1, b1)));
          }
        }
      }
    };

#pragma unroll 1
    for (int ch = lane; ch < C; ch += 32) {
      const float4* sq4 = reinterpret_cast<const float4*>(s_q + ch * 4);
      const int snd0 = s_snd[wid][0], snd1 = s_snd[wid][1];
      const float xx0 = __ldg(x1_p + ((int64_t)snd0 * 3 + 0) * C + ch);
      const float xy0 = __ldg(x1_p + ((int64_t)snd0 * 3 + 1) * C + ch);
      const float xz0 = __ldg(x1_p + ((int64_t)snd0 * 3 + 2) * C + ch);
      const float xx1 = has1 ? __ldg(x1_p + ((int64_t)snd1 * 3 + 0) * C + ch) : 0.0f;
      const float xy1 = has1 ? __ldg(x1_p + ((int64_t)snd1 * 3 + 1) * C + ch) : 0.0f;
      const float xz1 = has1 ? __ldg(x1_p + ((int64_t)snd1 * 3 + 2) * C + ch) : 0.0f;
      float dx0_0 = 0.0f, dx0_1 = 0.0f, dx0_2 = 0.0f;
      float dx1_0 = 0.0f, dx1_1 = 0.0f, dx1_2 = 0.0f;
      const float A0 = xx0 * s_e[wid][0][0] + xy0 * s_e[wid][0][1] + xz0 * s_e[wid][0][2];
      const float A1 = xx1 * s_e[wid][1][0] + xy1 * s_e[wid][1][1] + xz1 * s_e[wid][1][2];
      float w_xx0 = 0.0f, w_xx1 = 0.0f;
      const float4 Q0 = sq4[0];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(1, ch, w0, dw0, w1, dw1);
        w_xx0 = fmaf(w0, Q0.x, w_xx0); r0 = fmaf(dw0, A0 * Q0.x, r0);
        if (has1) { w_xx1 = fmaf(w1, Q0.x, w_xx1); r1 = fmaf(dw1, A1 * Q0.x, r1); }
      }
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(4, ch, w0, dw0, w1, dw1);
        {
          const float h = Q0.y * s_e[wid][0][0] + Q0.z * s_e[wid][0][1] + Q0.w * s_e[wid][0][2];
          const float B = xx0 * Q0.y + xy0 * Q0.z + xz0 * Q0.w;
          r0 = fmaf(dw0, fmaf(-0x1.5555560000000p-2f, B, A0 * h), r0);
          w_xx0 = fmaf(w0, h, w_xx0);
          const float wA = w0 * A0, wk = w0 * 0x1.5555560000000p-2f;
          gx0 = fmaf(wA, Q0.y, gx0); gy0 = fmaf(wA, Q0.z, gy0); gz0 = fmaf(wA, Q0.w, gz0);
          dx0_0 = fmaf(-wk, Q0.y, dx0_0); dx0_1 = fmaf(-wk, Q0.z, dx0_1); dx0_2 = fmaf(-wk, Q0.w, dx0_2);
        }
        if (has1) {
          const float h = Q0.y * s_e[wid][1][0] + Q0.z * s_e[wid][1][1] + Q0.w * s_e[wid][1][2];
          const float B = xx1 * Q0.y + xy1 * Q0.z + xz1 * Q0.w;
          r1 = fmaf(dw1, fmaf(-0x1.5555560000000p-2f, B, A1 * h), r1);
          w_xx1 = fmaf(w1, h, w_xx1);
          const float wA = w1 * A1, wk = w1 * 0x1.5555560000000p-2f;
          gx1 = fmaf(wA, Q0.y, gx1); gy1 = fmaf(wA, Q0.z, gy1); gz1 = fmaf(wA, Q0.w, gz1);
          dx1_0 = fmaf(-wk, Q0.y, dx1_0); dx1_1 = fmaf(-wk, Q0.z, dx1_1); dx1_2 = fmaf(-wk, Q0.w, dx1_2);
        }
      }
      const float4 Q1 = sq4[128], Q2 = sq4[256];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(7, ch, w0, dw0, w1, dw1);
        const float qzz = -Q1.x - Q1.w;
        {
          const float nx = s_e[wid][0][0], ny = s_e[wid][0][1], nz = s_e[wid][0][2];
          const float vx = Q1.x * nx + Q1.y * ny + Q1.z * nz;
          const float vy = Q1.y * nx + Q1.w * ny + Q2.x * nz;
          const float vz = Q1.z * nx + Q2.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float B2 = xx0 * vx + xy0 * vy + xz0 * vz;
          r0 = fmaf(dw0, fmaf(-0x1.99999a0000000p-2f, B2, A0 * h), r0);
          w_xx0 = fmaf(w0, h, w_xx0);
          const float wA2 = 2.0f * w0 * A0, wk2 = 0x1.99999a0000000p-2f * w0;
          gx0 = fmaf(wA2, vx, fmaf(-wk2, Q1.x * xx0 + Q1.y * xy0 + Q1.z * xz0, gx0));
          gy0 = fmaf(wA2, vy, fmaf(-wk2, Q1.y * xx0 + Q1.w * xy0 + Q2.x * xz0, gy0));
          gz0 = fmaf(wA2, vz, fmaf(-wk2, Q1.z * xx0 + Q2.x * xy0 + qzz * xz0, gz0));
          dx0_0 = fmaf(-wk2, vx, dx0_0); dx0_1 = fmaf(-wk2, vy, dx0_1); dx0_2 = fmaf(-wk2, vz, dx0_2);
        }
        if (has1) {
          const float nx = s_e[wid][1][0], ny = s_e[wid][1][1], nz = s_e[wid][1][2];
          const float vx = Q1.x * nx + Q1.y * ny + Q1.z * nz;
          const float vy = Q1.y * nx + Q1.w * ny + Q2.x * nz;
          const float vz = Q1.z * nx + Q2.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float B2 = xx1 * vx + xy1 * vy + xz1 * vz;
          r1 = fmaf(dw1, fmaf(-0x1.99999a0000000p-2f, B2, A1 * h), r1);
          w_xx1 = fmaf(w1, h, w_xx1);
          const float wA2 = 2.0f * w1 * A1, wk2 = 0x1.99999a0000000p-2f * w1;
          gx1 = fmaf(wA2, vx, fmaf(-wk2, Q1.x * xx1 + Q1.y * xy1 + Q1.z * xz1, gx1));
          gy1 = fmaf(wA2, vy, fmaf(-wk2, Q1.y * xx1 + Q1.w * xy1 + Q2.x * xz1, gy1));
          gz1 = fmaf(wA2, vz, fmaf(-wk2, Q1.z * xx1 + Q2.x * xy1 + qzz * xz1, gz1));
          dx1_0 = fmaf(-wk2, vx, dx1_0); dx1_1 = fmaf(-wk2, vy, dx1_1); dx1_2 = fmaf(-wk2, vz, dx1_2);
        }
      }
      gx0 = fmaf(w_xx0, xx0, gx0); gy0 = fmaf(w_xx0, xy0, gy0); gz0 = fmaf(w_xx0, xz0, gz0);
      dx0_0 = fmaf(w_xx0, s_e[wid][0][0], dx0_0); dx0_1 = fmaf(w_xx0, s_e[wid][0][1], dx0_1); dx0_2 = fmaf(w_xx0, s_e[wid][0][2], dx0_2);
      if (has1) {
        gx1 = fmaf(w_xx1, xx1, gx1); gy1 = fmaf(w_xx1, xy1, gy1); gz1 = fmaf(w_xx1, xz1, gz1);
        dx1_0 = fmaf(w_xx1, s_e[wid][1][0], dx1_0); dx1_1 = fmaf(w_xx1, s_e[wid][1][1], dx1_1); dx1_2 = fmaf(w_xx1, s_e[wid][1][2], dx1_2);
      }
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(3, ch, w0, dw0, w1, dw1);
        r0 = fmaf(dw0, xx0 * Q2.y + xy0 * Q2.z + xz0 * Q2.w, r0);
        dx0_0 = fmaf(w0, Q2.y, dx0_0); dx0_1 = fmaf(w0, Q2.z, dx0_1); dx0_2 = fmaf(w0, Q2.w, dx0_2);
        if (has1) {
          r1 = fmaf(dw1, xx1 * Q2.y + xy1 * Q2.z + xz1 * Q2.w, r1);
          dx1_0 = fmaf(w1, Q2.y, dx1_0); dx1_1 = fmaf(w1, Q2.z, dx1_1); dx1_2 = fmaf(w1, Q2.w, dx1_2);
        }
      }
      const float4 Q3 = sq4[384], Q4 = sq4[512];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(6, ch, w0, dw0, w1, dw1);
        const float qzz = -Q3.x - Q3.w;
        {
          const float nx = s_e[wid][0][0], ny = s_e[wid][0][1], nz = s_e[wid][0][2];
          const float vx = Q3.x * nx + Q3.y * ny + Q3.z * nz;
          const float vy = Q3.y * nx + Q3.w * ny + Q4.x * nz;
          const float vz = Q3.z * nx + Q4.x * ny + qzz * nz;
          r0 = fmaf(dw0, xx0 * vx + xy0 * vy + xz0 * vz, r0);
          dx0_0 = fmaf(w0, vx, dx0_0); dx0_1 = fmaf(w0, vy, dx0_1); dx0_2 = fmaf(w0, vz, dx0_2);
          gx0 = fmaf(w0, Q3.x * xx0 + Q3.y * xy0 + Q3.z * xz0, gx0);
          gy0 = fmaf(w0, Q3.y * xx0 + Q3.w * xy0 + Q4.x * xz0, gy0);
          gz0 = fmaf(w0, Q3.z * xx0 + Q4.x * xy0 + qzz * xz0, gz0);
        }
        if (has1) {
          const float nx = s_e[wid][1][0], ny = s_e[wid][1][1], nz = s_e[wid][1][2];
          const float vx = Q3.x * nx + Q3.y * ny + Q3.z * nz;
          const float vy = Q3.y * nx + Q3.w * ny + Q4.x * nz;
          const float vz = Q3.z * nx + Q4.x * ny + qzz * nz;
          r1 = fmaf(dw1, xx1 * vx + xy1 * vy + xz1 * vz, r1);
          dx1_0 = fmaf(w1, vx, dx1_0); dx1_1 = fmaf(w1, vy, dx1_1); dx1_2 = fmaf(w1, vz, dx1_2);
          gx1 = fmaf(w1, Q3.x * xx1 + Q3.y * xy1 + Q3.z * xz1, gx1);
          gy1 = fmaf(w1, Q3.y * xx1 + Q3.w * xy1 + Q4.x * xz1, gy1);
          gz1 = fmaf(w1, Q3.z * xx1 + Q4.x * xy1 + qzz * xz1, gz1);
        }
      }
      const float4 Q5 = sq4[640];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(9, ch, w0, dw0, w1, dw1);
        const float q7 = -Q4.y - Q5.x, q8 = -Q4.z - Q5.z;
        {
          const float nx = s_e[wid][0][0], ny = s_e[wid][0][1], nz = s_e[wid][0][2];
          const float Qxx = Q4.y * nx + Q4.z * ny + Q4.w * nz;
          const float Qxy = Q4.z * nx + Q5.x * ny + Q5.y * nz;
          const float Qxz = Q4.w * nx + Q5.y * ny + q7 * nz;
          const float Qyy = Q5.x * nx + Q5.z * ny + Q5.w * nz;
          const float Qyz = Q5.y * nx + Q5.w * ny + q8 * nz;
          const float Qzz = -Qxx - Qyy;
          const float vx = Qxx * nx + Qxy * ny + Qxz * nz;
          const float vy = Qxy * nx + Qyy * ny + Qyz * nz;
          const float vz = Qxz * nx + Qyz * ny + Qzz * nz;
          r0 = fmaf(dw0, xx0 * vx + xy0 * vy + xz0 * vz, r0);
          const float w2 = 2.0f * w0;
          dx0_0 = fmaf(w0, vx, dx0_0); dx0_1 = fmaf(w0, vy, dx0_1); dx0_2 = fmaf(w0, vz, dx0_2);
          gx0 = fmaf(w2, Qxx * xx0 + Qxy * xy0 + Qxz * xz0, gx0);
          gy0 = fmaf(w2, Qxy * xx0 + Qyy * xy0 + Qyz * xz0, gy0);
          gz0 = fmaf(w2, Qxz * xx0 + Qyz * xy0 + Qzz * xz0, gz0);
        }
        if (has1) {
          const float nx = s_e[wid][1][0], ny = s_e[wid][1][1], nz = s_e[wid][1][2];
          const float Qxx = Q4.y * nx + Q4.z * ny + Q4.w * nz;
          const float Qxy = Q4.z * nx + Q5.x * ny + Q5.y * nz;
          const float Qxz = Q4.w * nx + Q5.y * ny + q7 * nz;
          const float Qyy = Q5.x * nx + Q5.z * ny + Q5.w * nz;
          const float Qyz = Q5.y * nx + Q5.w * ny + q8 * nz;
          const float Qzz = -Qxx - Qyy;
          const float vx = Qxx * nx + Qxy * ny + Qxz * nz;
          const float vy = Qxy * nx + Qyy * ny + Qyz * nz;
          const float vz = Qxz * nx + Qyz * ny + Qzz * nz;
          r1 = fmaf(dw1, xx1 * vx + xy1 * vy + xz1 * vz, r1);
          const float w2 = 2.0f * w1;
          dx1_0 = fmaf(w1, vx, dx1_0); dx1_1 = fmaf(w1, vy, dx1_1); dx1_2 = fmaf(w1, vz, dx1_2);
          gx1 = fmaf(w2, Qxx * xx1 + Qxy * xy1 + Qxz * xz1, gx1);
          gy1 = fmaf(w2, Qxy * xx1 + Qyy * xy1 + Qyz * xz1, gy1);
          gz1 = fmaf(w2, Qxz * xx1 + Qyz * xy1 + Qzz * xz1, gz1);
        }
      }
      atomicAdd(dx1_p + ((int64_t)snd0 * 3 + 0) * C + ch, dx0_0);
      atomicAdd(dx1_p + ((int64_t)snd0 * 3 + 1) * C + ch, dx0_1);
      atomicAdd(dx1_p + ((int64_t)snd0 * 3 + 2) * C + ch, dx0_2);
      if (has1) {
        atomicAdd(dx1_p + ((int64_t)snd1 * 3 + 0) * C + ch, dx1_0);
        atomicAdd(dx1_p + ((int64_t)snd1 * 3 + 1) * C + ch, dx1_1);
        atomicAdd(dx1_p + ((int64_t)snd1 * 3 + 2) * C + ch, dx1_2);
      }
    }

#pragma unroll 1
    for (int ch = lane; ch < C; ch += 32) {
      const float4* sq4 = reinterpret_cast<const float4*>(s_q + ch * 4);
      const int snd0 = s_snd[wid][0], snd1 = s_snd[wid][1];
      const float x0_0 = __ldg(x0_p + (int64_t)snd0 * C + ch);
      const float x0_1 = has1 ? __ldg(x0_p + (int64_t)snd1 * C + ch) : 0.0f;
      float dx0_a0 = 0.0f, pR0_0 = 0.0f, dx0_a1 = 0.0f, pR0_1 = 0.0f;
      const float4 Q6 = sq4[768];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(0, ch, w0, dw0, w1, dw1);
        dx0_a0 = fmaf(w0, Q6.x, dx0_a0); pR0_0 = fmaf(dw0, Q6.x, pR0_0);
        if (has1) { dx0_a1 = fmaf(w1, Q6.x, dx0_a1); pR0_1 = fmaf(dw1, Q6.x, pR0_1); }
      }
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(2, ch, w0, dw0, w1, dw1);
        {
          const float h = Q6.y * s_e[wid][0][0] + Q6.z * s_e[wid][0][1] + Q6.w * s_e[wid][0][2];
          const float wx = w0 * x0_0;
          gx0 = fmaf(wx, Q6.y, gx0); gy0 = fmaf(wx, Q6.z, gy0); gz0 = fmaf(wx, Q6.w, gz0);
          dx0_a0 = fmaf(w0, h, dx0_a0); pR0_0 = fmaf(dw0, h, pR0_0);
        }
        if (has1) {
          const float h = Q6.y * s_e[wid][1][0] + Q6.z * s_e[wid][1][1] + Q6.w * s_e[wid][1][2];
          const float wx = w1 * x0_1;
          gx1 = fmaf(wx, Q6.y, gx1); gy1 = fmaf(wx, Q6.z, gy1); gz1 = fmaf(wx, Q6.w, gz1);
          dx0_a1 = fmaf(w1, h, dx0_a1); pR0_1 = fmaf(dw1, h, pR0_1);
        }
      }
      const float4 Q7 = sq4[896], Q8 = sq4[1024];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(5, ch, w0, dw0, w1, dw1);
        const float qzz = -Q7.x - Q7.w;
        {
          const float nx = s_e[wid][0][0], ny = s_e[wid][0][1], nz = s_e[wid][0][2];
          const float vx = Q7.x * nx + Q7.y * ny + Q7.z * nz;
          const float vy = Q7.y * nx + Q7.w * ny + Q8.x * nz;
          const float vz = Q7.z * nx + Q8.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float wx = 2.0f * w0 * x0_0;
          gx0 = fmaf(wx, vx, gx0); gy0 = fmaf(wx, vy, gy0); gz0 = fmaf(wx, vz, gz0);
          dx0_a0 = fmaf(w0, h, dx0_a0); pR0_0 = fmaf(dw0, h, pR0_0);
        }
        if (has1) {
          const float nx = s_e[wid][1][0], ny = s_e[wid][1][1], nz = s_e[wid][1][2];
          const float vx = Q7.x * nx + Q7.y * ny + Q7.z * nz;
          const float vy = Q7.y * nx + Q7.w * ny + Q8.x * nz;
          const float vz = Q7.z * nx + Q8.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float wx = 2.0f * w1 * x0_1;
          gx1 = fmaf(wx, vx, gx1); gy1 = fmaf(wx, vy, gy1); gz1 = fmaf(wx, vz, gz1);
          dx0_a1 = fmaf(w1, h, dx0_a1); pR0_1 = fmaf(dw1, h, pR0_1);
        }
      }
      const float4 Q9 = sq4[1152];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(8, ch, w0, dw0, w1, dw1);
        const float q7 = -Q8.y - Q9.x, q8 = -Q8.z - Q9.z;
        {
          const float vx = Q8.y * s_e[wid][0][13] + Q9.x * s_e[wid][0][14] + Q8.z * s_e[wid][0][15] + Q8.w * s_e[wid][0][16] + Q9.y * s_e[wid][0][17];
          const float vy = Q8.z * s_e[wid][0][13] + Q9.z * s_e[wid][0][14] + Q9.x * s_e[wid][0][15] + Q9.y * s_e[wid][0][16] + Q9.w * s_e[wid][0][17];
          const float vz = Q8.w * s_e[wid][0][13] + Q9.w * s_e[wid][0][14] + Q9.y * s_e[wid][0][15] + q7 * s_e[wid][0][16] + q8 * s_e[wid][0][17];
          const float h = s_e[wid][0][0] * vx + s_e[wid][0][1] * vy + s_e[wid][0][2] * vz;
          const float wx = 3.0f * w0 * x0_0;
          gx0 = fmaf(wx, vx, gx0); gy0 = fmaf(wx, vy, gy0); gz0 = fmaf(wx, vz, gz0);
          dx0_a0 = fmaf(w0, h, dx0_a0); pR0_0 = fmaf(dw0, h, pR0_0);
        }
        if (has1) {
          const float vx = Q8.y * s_e[wid][1][13] + Q9.x * s_e[wid][1][14] + Q8.z * s_e[wid][1][15] + Q8.w * s_e[wid][1][16] + Q9.y * s_e[wid][1][17];
          const float vy = Q8.z * s_e[wid][1][13] + Q9.z * s_e[wid][1][14] + Q9.x * s_e[wid][1][15] + Q9.y * s_e[wid][1][16] + Q9.w * s_e[wid][1][17];
          const float vz = Q8.w * s_e[wid][1][13] + Q9.w * s_e[wid][1][14] + Q9.y * s_e[wid][1][15] + q7 * s_e[wid][1][16] + q8 * s_e[wid][1][17];
          const float h = s_e[wid][1][0] * vx + s_e[wid][1][1] * vy + s_e[wid][1][2] * vz;
          const float wx = 3.0f * w1 * x0_1;
          gx1 = fmaf(wx, vx, gx1); gy1 = fmaf(wx, vy, gy1); gz1 = fmaf(wx, vz, gz1);
          dx0_a1 = fmaf(w1, h, dx0_a1); pR0_1 = fmaf(dw1, h, pR0_1);
        }
      }
      r0 = fmaf(x0_0, pR0_0, r0);
      atomicAdd(dx0_p + (int64_t)snd0 * C + ch, dx0_a0);
      if (has1) {
        r1 = fmaf(x0_1, pR0_1, r1);
        atomicAdd(dx0_p + (int64_t)snd1 * C + ch, dx0_a1);
      }
    }
    fold4_and_store(lane, e0, s_slab[wid][0], s_e[wid][0][11], s_e[wid][0][12], s_e[wid][0][3],
                    s_e[wid][0][0], s_e[wid][0][1], s_e[wid][0][2], sh_perm, dD1_r,
                    density_table, dD, gx0, gy0, gz0, r0, edge_dvec, dvec_assign);
    if (has1)
      fold4_and_store(lane, e0 + 1, s_slab[wid][1], s_e[wid][1][11], s_e[wid][1][12], s_e[wid][1][3],
                      s_e[wid][1][0], s_e[wid][1][1], s_e[wid][1][2], sh_perm, dD1_r,
                      density_table, dD, gx1, gy1, gz1, r1, edge_dvec, dvec_assign);
  }
}

// Novel 2-Edge SIMT + Plan 1B Mode-2 combined traceless K (3 -> 7 -> 6 -> 9)
template <bool EXPANDED, bool SLAB_PAIR = true, int MIN_BLKS = 3>
#if defined(LOUP_HIP)
__global__ void __launch_bounds__(256) gconv_bwd_2edge_1b(
#else
__global__ void __launch_bounds__(256, MIN_BLKS) gconv_bwd_2edge_1b(
#endif
    int N, int sh_perm,
    const int* __restrict__ row_ptr, const int* __restrict__ senders, const float4* __restrict__ vec_len,
    const int* __restrict__ act_slab, const float2* __restrict__ act_t_sx,
    const uint2* __restrict__ packed_table, const float4* __restrict__ density_table,
    unsigned bias_shift, const float* __restrict__ x0_p, const float* __restrict__ x1_p,
    const float* __restrict__ dmid0, const float* __restrict__ dmid1,
    const float* __restrict__ dmid2, const float* __restrict__ dmid3,
    const float* __restrict__ dD, float* __restrict__ dx0_p, float* __restrict__ dx1_p,
    float* __restrict__ edge_dvec, int dvec_assign, const float4* __restrict__ expanded) {
  extern __shared__ float s_q[];
  __shared__ float s_e[8][2][18];
  __shared__ int s_snd[8][2];
  __shared__ int64_t s_slab[8][2];
  constexpr int C = 128;
  const int rcv = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  if (rcv >= N) return;
  const float dD1_r = dD ? __ldg(dD + rcv) : 0.0f;
  load_planes_prologue(rcv, tid, C, dmid0, dmid1, dmid2, dmid3, s_q);
  __syncthreads();
  const int eb = row_ptr[rcv], ee = row_ptr[rcv + 1];

  for (int e0 = eb + 2 * wid; e0 < ee; e0 += 16) {
    const bool has1 = (e0 + 1) < ee;
    if (lane < 2) {
      const int ei = (lane == 0 || !has1) ? e0 : (e0 + 1);
      const float4 vl = __ldg(vec_len + ei);
      const float ux = sh_perm ? vl.y : vl.x, uy = sh_perm ? vl.z : vl.y, uz = sh_perm ? vl.x : vl.z;
      const float dd = vl.w > loup::EPS_SH ? vl.w : loup::EPS_SH;
      const float inv_d = 1.0f / dd;
      const float nx = ux * inv_d, ny = uy * inv_d, nz = uz * inv_d;
      const float2 tsx = __ldg(act_t_sx + ei);
      const float t = tsx.x, sxi = fabsf(tsx.y);
      const float s = t - 0.5f, s_sq = s * s;
      const float s1 = s * 0x1.0p-8f, s2 = s_sq * 0x1.0p-14f, s3 = s * s_sq * 0x1.0p-19f;
      const float ds2 = (2.0f * s) * 0x1.0p-6f, ds3 = (3.0f * s_sq) * 0x1.0p-11f;
      s_e[wid][lane][0] = nx;   s_e[wid][lane][1] = ny;   s_e[wid][lane][2] = nz;   s_e[wid][lane][3] = inv_d;
      s_e[wid][lane][4] = s1;   s_e[wid][lane][5] = s2;   s_e[wid][lane][6] = s3;
      s_e[wid][lane][7] = ds2;  s_e[wid][lane][8] = ds3;
      s_e[wid][lane][9] = -1.5f * (1.0f + s1 + s2 + s3);
      s_e[wid][lane][10] = -1.5f * (1.0f + ds2 + ds3);
      s_e[wid][lane][11] = t;   s_e[wid][lane][12] = sxi;
      s_e[wid][lane][13] = nx * nx - nz * nz;
      s_e[wid][lane][14] = ny * ny - nz * nz;
      s_e[wid][lane][15] = 2.0f * nx * ny;
      s_e[wid][lane][16] = 2.0f * nx * nz;
      s_e[wid][lane][17] = 2.0f * ny * nz;
      s_snd[wid][lane] = senders[ei];
      s_slab[wid][lane] = (int64_t)__ldg(act_slab + ei);
    }
    loup_sync32();
    const bool same_slab = SLAB_PAIR && has1 && (s_slab[wid][0] == s_slab[wid][1]);
    float gx0 = 0.0f, gy0 = 0.0f, gz0 = 0.0f, r0 = 0.0f;
    float gx1 = 0.0f, gy1 = 0.0f, gz1 = 0.0f, r1 = 0.0f;

    auto get_w2 = [&](int pk, int ch, float& w0, float& dw0, float& w1, float& dw1) {
      if constexpr (EXPANDED) {
        const float4 v0 = __ldg(expanded + s_slab[wid][0] * 1280 + pk * 128 + ch);
        w0 = fmaf(s_e[wid][0][6], v0.w, fmaf(s_e[wid][0][5], v0.z, fmaf(s_e[wid][0][4], v0.y, v0.x)));
        dw0 = fmaf(s_e[wid][0][8], v0.w, fmaf(s_e[wid][0][7], v0.z, v0.y));
        if (has1) {
          const float4 v1 = same_slab ? v0 : __ldg(expanded + s_slab[wid][1] * 1280 + pk * 128 + ch);
          w1 = fmaf(s_e[wid][1][6], v1.w, fmaf(s_e[wid][1][5], v1.z, fmaf(s_e[wid][1][4], v1.y, v1.x)));
          dw1 = fmaf(s_e[wid][1][8], v1.w, fmaf(s_e[wid][1][7], v1.z, v1.y));
        }
      } else {
        const uint2 c0 = __ldg(packed_table + s_slab[wid][0] * 1280 + pk * 128 + ch);
        const unsigned eb0 = (c0.y & 0x0F800000u) + bias_shift;
        const float eb_f0 = __uint_as_float(eb0);
        const float a0 = __uint_as_float((c0.x & 0x7FFFF8u) | eb0);
        const float a1 = __uint_as_float((c0.y & 0x7FFFF0u) | eb0);
        const float a2 = __uint_as_float((__funnelshift_l(c0.x, c0.x, 20) & 0x7FF800u) | eb0);
        const float a3 = __uint_as_float((__funnelshift_l(c0.y, c0.y, 19) & 0x7F8000u) | eb0);
        w0 = fmaf(s_e[wid][0][6], a3, fmaf(s_e[wid][0][5], a2, fmaf(s_e[wid][0][4], a1, fmaf(s_e[wid][0][9], eb_f0, a0))));
        dw0 = fmaf(s_e[wid][0][8], a3, fmaf(s_e[wid][0][7], a2, fmaf(s_e[wid][0][10], eb_f0, a1)));
        if (has1) {
          if (same_slab) {
            w1 = fmaf(s_e[wid][1][6], a3, fmaf(s_e[wid][1][5], a2, fmaf(s_e[wid][1][4], a1, fmaf(s_e[wid][1][9], eb_f0, a0))));
            dw1 = fmaf(s_e[wid][1][8], a3, fmaf(s_e[wid][1][7], a2, fmaf(s_e[wid][1][10], eb_f0, a1)));
          } else {
            const uint2 c1 = __ldg(packed_table + s_slab[wid][1] * 1280 + pk * 128 + ch);
            const unsigned eb1 = (c1.y & 0x0F800000u) + bias_shift;
            const float eb_f1 = __uint_as_float(eb1);
            const float b0 = __uint_as_float((c1.x & 0x7FFFF8u) | eb1);
            const float b1 = __uint_as_float((c1.y & 0x7FFFF0u) | eb1);
            const float b2 = __uint_as_float((__funnelshift_l(c1.x, c1.x, 20) & 0x7FF800u) | eb1);
            const float b3 = __uint_as_float((__funnelshift_l(c1.y, c1.y, 19) & 0x7F8000u) | eb1);
            w1 = fmaf(s_e[wid][1][6], b3, fmaf(s_e[wid][1][5], b2, fmaf(s_e[wid][1][4], b1, fmaf(s_e[wid][1][9], eb_f1, b0))));
            dw1 = fmaf(s_e[wid][1][8], b3, fmaf(s_e[wid][1][7], b2, fmaf(s_e[wid][1][10], eb_f1, b1)));
          }
        }
      }
    };

#pragma unroll 1
    for (int ch = lane; ch < C; ch += 32) {
      const float4* sq4 = reinterpret_cast<const float4*>(s_q + ch * 4);
      const int snd0 = s_snd[wid][0], snd1 = s_snd[wid][1];
      const float xx0 = __ldg(x1_p + ((int64_t)snd0 * 3 + 0) * C + ch);
      const float xy0 = __ldg(x1_p + ((int64_t)snd0 * 3 + 1) * C + ch);
      const float xz0 = __ldg(x1_p + ((int64_t)snd0 * 3 + 2) * C + ch);
      const float xx1 = has1 ? __ldg(x1_p + ((int64_t)snd1 * 3 + 0) * C + ch) : 0.0f;
      const float xy1 = has1 ? __ldg(x1_p + ((int64_t)snd1 * 3 + 1) * C + ch) : 0.0f;
      const float xz1 = has1 ? __ldg(x1_p + ((int64_t)snd1 * 3 + 2) * C + ch) : 0.0f;
      float dx0_0 = 0.0f, dx0_1 = 0.0f, dx0_2 = 0.0f;
      float dx1_0 = 0.0f, dx1_1 = 0.0f, dx1_2 = 0.0f;
      const float A0 = xx0 * s_e[wid][0][0] + xy0 * s_e[wid][0][1] + xz0 * s_e[wid][0][2];
      const float A1 = xx1 * s_e[wid][1][0] + xy1 * s_e[wid][1][1] + xz1 * s_e[wid][1][2];
      float w_xx0 = 0.0f, w_xx1 = 0.0f;
      const float4 Q0 = sq4[0];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(1, ch, w0, dw0, w1, dw1);
        w_xx0 = fmaf(w0, Q0.x, w_xx0); r0 = fmaf(dw0, A0 * Q0.x, r0);
        if (has1) { w_xx1 = fmaf(w1, Q0.x, w_xx1); r1 = fmaf(dw1, A1 * Q0.x, r1); }
      }
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(4, ch, w0, dw0, w1, dw1);
        {
          const float h = Q0.y * s_e[wid][0][0] + Q0.z * s_e[wid][0][1] + Q0.w * s_e[wid][0][2];
          const float B = xx0 * Q0.y + xy0 * Q0.z + xz0 * Q0.w;
          r0 = fmaf(dw0, fmaf(-0x1.5555560000000p-2f, B, A0 * h), r0);
          w_xx0 = fmaf(w0, h, w_xx0);
          const float wA = w0 * A0, wk = w0 * 0x1.5555560000000p-2f;
          gx0 = fmaf(wA, Q0.y, gx0); gy0 = fmaf(wA, Q0.z, gy0); gz0 = fmaf(wA, Q0.w, gz0);
          dx0_0 = fmaf(-wk, Q0.y, dx0_0); dx0_1 = fmaf(-wk, Q0.z, dx0_1); dx0_2 = fmaf(-wk, Q0.w, dx0_2);
        }
        if (has1) {
          const float h = Q0.y * s_e[wid][1][0] + Q0.z * s_e[wid][1][1] + Q0.w * s_e[wid][1][2];
          const float B = xx1 * Q0.y + xy1 * Q0.z + xz1 * Q0.w;
          r1 = fmaf(dw1, fmaf(-0x1.5555560000000p-2f, B, A1 * h), r1);
          w_xx1 = fmaf(w1, h, w_xx1);
          const float wA = w1 * A1, wk = w1 * 0x1.5555560000000p-2f;
          gx1 = fmaf(wA, Q0.y, gx1); gy1 = fmaf(wA, Q0.z, gy1); gz1 = fmaf(wA, Q0.w, gz1);
          dx1_0 = fmaf(-wk, Q0.y, dx1_0); dx1_1 = fmaf(-wk, Q0.z, dx1_1); dx1_2 = fmaf(-wk, Q0.w, dx1_2);
        }
      }
      // Mode 2 order: 3 -> 7 -> 6 -> 9 so Q2.yzw dies before combined K[0..4] goes live!
      const float4 Q2 = sq4[256];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(3, ch, w0, dw0, w1, dw1);
        r0 = fmaf(dw0, xx0 * Q2.y + xy0 * Q2.z + xz0 * Q2.w, r0);
        dx0_0 = fmaf(w0, Q2.y, dx0_0); dx0_1 = fmaf(w0, Q2.z, dx0_1); dx0_2 = fmaf(w0, Q2.w, dx0_2);
        if (has1) {
          r1 = fmaf(dw1, xx1 * Q2.y + xy1 * Q2.z + xz1 * Q2.w, r1);
          dx1_0 = fmaf(w1, Q2.y, dx1_0); dx1_1 = fmaf(w1, Q2.z, dx1_1); dx1_2 = fmaf(w1, Q2.w, dx1_2);
        }
      }
      const float4 Q1 = sq4[128];
      float k0_0, k1_0, k2_0, k3_0, k4_0;
      float k0_1 = 0.0f, k1_1 = 0.0f, k2_1 = 0.0f, k3_1 = 0.0f, k4_1 = 0.0f;
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(7, ch, w0, dw0, w1, dw1);
        const float qzz = -Q1.x - Q1.w;
        {
          const float nx = s_e[wid][0][0], ny = s_e[wid][0][1], nz = s_e[wid][0][2];
          const float vx = Q1.x * nx + Q1.y * ny + Q1.z * nz;
          const float vy = Q1.y * nx + Q1.w * ny + Q2.x * nz;
          const float vz = Q1.z * nx + Q2.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float B2 = xx0 * vx + xy0 * vy + xz0 * vz;
          r0 = fmaf(dw0, fmaf(-0x1.99999a0000000p-2f, B2, A0 * h), r0);
          w_xx0 = fmaf(w0, h, w_xx0);
          const float wA2 = 2.0f * w0 * A0, nwk2 = -0x1.99999a0000000p-2f * w0;
          gx0 = fmaf(wA2, vx, gx0); gy0 = fmaf(wA2, vy, gy0); gz0 = fmaf(wA2, vz, gz0);
          dx0_0 = fmaf(nwk2, vx, dx0_0); dx0_1 = fmaf(nwk2, vy, dx0_1); dx0_2 = fmaf(nwk2, vz, dx0_2);
          k0_0 = nwk2 * Q1.x; k1_0 = nwk2 * Q1.y; k2_0 = nwk2 * Q1.z; k3_0 = nwk2 * Q1.w; k4_0 = nwk2 * Q2.x;
        }
        if (has1) {
          const float nx = s_e[wid][1][0], ny = s_e[wid][1][1], nz = s_e[wid][1][2];
          const float vx = Q1.x * nx + Q1.y * ny + Q1.z * nz;
          const float vy = Q1.y * nx + Q1.w * ny + Q2.x * nz;
          const float vz = Q1.z * nx + Q2.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float B2 = xx1 * vx + xy1 * vy + xz1 * vz;
          r1 = fmaf(dw1, fmaf(-0x1.99999a0000000p-2f, B2, A1 * h), r1);
          w_xx1 = fmaf(w1, h, w_xx1);
          const float wA2 = 2.0f * w1 * A1, nwk2 = -0x1.99999a0000000p-2f * w1;
          gx1 = fmaf(wA2, vx, gx1); gy1 = fmaf(wA2, vy, gy1); gz1 = fmaf(wA2, vz, gz1);
          dx1_0 = fmaf(nwk2, vx, dx1_0); dx1_1 = fmaf(nwk2, vy, dx1_1); dx1_2 = fmaf(nwk2, vz, dx1_2);
          k0_1 = nwk2 * Q1.x; k1_1 = nwk2 * Q1.y; k2_1 = nwk2 * Q1.z; k3_1 = nwk2 * Q1.w; k4_1 = nwk2 * Q2.x;
        }
      }
      gx0 = fmaf(w_xx0, xx0, gx0); gy0 = fmaf(w_xx0, xy0, gy0); gz0 = fmaf(w_xx0, xz0, gz0);
      dx0_0 = fmaf(w_xx0, s_e[wid][0][0], dx0_0); dx0_1 = fmaf(w_xx0, s_e[wid][0][1], dx0_1); dx0_2 = fmaf(w_xx0, s_e[wid][0][2], dx0_2);
      if (has1) {
        gx1 = fmaf(w_xx1, xx1, gx1); gy1 = fmaf(w_xx1, xy1, gy1); gz1 = fmaf(w_xx1, xz1, gz1);
        dx1_0 = fmaf(w_xx1, s_e[wid][1][0], dx1_0); dx1_1 = fmaf(w_xx1, s_e[wid][1][1], dx1_1); dx1_2 = fmaf(w_xx1, s_e[wid][1][2], dx1_2);
      }
      const float4 Q3 = sq4[384], Q4 = sq4[512];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(6, ch, w0, dw0, w1, dw1);
        const float qzz = -Q3.x - Q3.w;
        {
          const float nx = s_e[wid][0][0], ny = s_e[wid][0][1], nz = s_e[wid][0][2];
          const float vx = Q3.x * nx + Q3.y * ny + Q3.z * nz;
          const float vy = Q3.y * nx + Q3.w * ny + Q4.x * nz;
          const float vz = Q3.z * nx + Q4.x * ny + qzz * nz;
          r0 = fmaf(dw0, xx0 * vx + xy0 * vy + xz0 * vz, r0);
          dx0_0 = fmaf(w0, vx, dx0_0); dx0_1 = fmaf(w0, vy, dx0_1); dx0_2 = fmaf(w0, vz, dx0_2);
          k0_0 = fmaf(w0, Q3.x, k0_0); k1_0 = fmaf(w0, Q3.y, k1_0); k2_0 = fmaf(w0, Q3.z, k2_0);
          k3_0 = fmaf(w0, Q3.w, k3_0); k4_0 = fmaf(w0, Q4.x, k4_0);
        }
        if (has1) {
          const float nx = s_e[wid][1][0], ny = s_e[wid][1][1], nz = s_e[wid][1][2];
          const float vx = Q3.x * nx + Q3.y * ny + Q3.z * nz;
          const float vy = Q3.y * nx + Q3.w * ny + Q4.x * nz;
          const float vz = Q3.z * nx + Q4.x * ny + qzz * nz;
          r1 = fmaf(dw1, xx1 * vx + xy1 * vy + xz1 * vz, r1);
          dx1_0 = fmaf(w1, vx, dx1_0); dx1_1 = fmaf(w1, vy, dx1_1); dx1_2 = fmaf(w1, vz, dx1_2);
          k0_1 = fmaf(w1, Q3.x, k0_1); k1_1 = fmaf(w1, Q3.y, k1_1); k2_1 = fmaf(w1, Q3.z, k2_1);
          k3_1 = fmaf(w1, Q3.w, k3_1); k4_1 = fmaf(w1, Q4.x, k4_1);
        }
      }
      const float4 Q5 = sq4[640];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(9, ch, w0, dw0, w1, dw1);
        const float q7 = -Q4.y - Q5.x, q8 = -Q4.z - Q5.z;
        {
          const float nx = s_e[wid][0][0], ny = s_e[wid][0][1], nz = s_e[wid][0][2];
          const float Qxx = Q4.y * nx + Q4.z * ny + Q4.w * nz;
          const float Qxy = Q4.z * nx + Q5.x * ny + Q5.y * nz;
          const float Qxz = Q4.w * nx + Q5.y * ny + q7 * nz;
          const float Qyy = Q5.x * nx + Q5.z * ny + Q5.w * nz;
          const float Qyz = Q5.y * nx + Q5.w * ny + q8 * nz;
          const float Qzz = -Qxx - Qyy;
          const float vx = Qxx * nx + Qxy * ny + Qxz * nz;
          const float vy = Qxy * nx + Qyy * ny + Qyz * nz;
          const float vz = Qxz * nx + Qyz * ny + Qzz * nz;
          r0 = fmaf(dw0, xx0 * vx + xy0 * vy + xz0 * vz, r0);
          const float w2 = 2.0f * w0;
          dx0_0 = fmaf(w0, vx, dx0_0); dx0_1 = fmaf(w0, vy, dx0_1); dx0_2 = fmaf(w0, vz, dx0_2);
          k0_0 = fmaf(w2, Qxx, k0_0); k1_0 = fmaf(w2, Qxy, k1_0); k2_0 = fmaf(w2, Qxz, k2_0);
          k3_0 = fmaf(w2, Qyy, k3_0); k4_0 = fmaf(w2, Qyz, k4_0);
        }
        if (has1) {
          const float nx = s_e[wid][1][0], ny = s_e[wid][1][1], nz = s_e[wid][1][2];
          const float Qxx = Q4.y * nx + Q4.z * ny + Q4.w * nz;
          const float Qxy = Q4.z * nx + Q5.x * ny + Q5.y * nz;
          const float Qxz = Q4.w * nx + Q5.y * ny + q7 * nz;
          const float Qyy = Q5.x * nx + Q5.z * ny + Q5.w * nz;
          const float Qyz = Q5.y * nx + Q5.w * ny + q8 * nz;
          const float Qzz = -Qxx - Qyy;
          const float vx = Qxx * nx + Qxy * ny + Qxz * nz;
          const float vy = Qxy * nx + Qyy * ny + Qyz * nz;
          const float vz = Qxz * nx + Qyz * ny + Qzz * nz;
          r1 = fmaf(dw1, xx1 * vx + xy1 * vy + xz1 * vz, r1);
          const float w2 = 2.0f * w1;
          dx1_0 = fmaf(w1, vx, dx1_0); dx1_1 = fmaf(w1, vy, dx1_1); dx1_2 = fmaf(w1, vz, dx1_2);
          k0_1 = fmaf(w2, Qxx, k0_1); k1_1 = fmaf(w2, Qxy, k1_1); k2_1 = fmaf(w2, Qxz, k2_1);
          k3_1 = fmaf(w2, Qyy, k3_1); k4_1 = fmaf(w2, Qyz, k4_1);
        }
      }
      {
        const float kzz0 = -k0_0 - k3_0;
        gx0 = fmaf(k0_0, xx0, fmaf(k1_0, xy0, fmaf(k2_0, xz0, gx0)));
        gy0 = fmaf(k1_0, xx0, fmaf(k3_0, xy0, fmaf(k4_0, xz0, gy0)));
        gz0 = fmaf(k2_0, xx0, fmaf(k4_0, xy0, fmaf(kzz0, xz0, gz0)));
      }
      atomicAdd(dx1_p + ((int64_t)snd0 * 3 + 0) * C + ch, dx0_0);
      atomicAdd(dx1_p + ((int64_t)snd0 * 3 + 1) * C + ch, dx0_1);
      atomicAdd(dx1_p + ((int64_t)snd0 * 3 + 2) * C + ch, dx0_2);
      if (has1) {
        const float kzz1 = -k0_1 - k3_1;
        gx1 = fmaf(k0_1, xx1, fmaf(k1_1, xy1, fmaf(k2_1, xz1, gx1)));
        gy1 = fmaf(k1_1, xx1, fmaf(k3_1, xy1, fmaf(k4_1, xz1, gy1)));
        gz1 = fmaf(k2_1, xx1, fmaf(k4_1, xy1, fmaf(kzz1, xz1, gz1)));
        atomicAdd(dx1_p + ((int64_t)snd1 * 3 + 0) * C + ch, dx1_0);
        atomicAdd(dx1_p + ((int64_t)snd1 * 3 + 1) * C + ch, dx1_1);
        atomicAdd(dx1_p + ((int64_t)snd1 * 3 + 2) * C + ch, dx1_2);
      }
    }

#pragma unroll 1
    for (int ch = lane; ch < C; ch += 32) {
      const float4* sq4 = reinterpret_cast<const float4*>(s_q + ch * 4);
      const int snd0 = s_snd[wid][0], snd1 = s_snd[wid][1];
      const float x0_0 = __ldg(x0_p + (int64_t)snd0 * C + ch);
      const float x0_1 = has1 ? __ldg(x0_p + (int64_t)snd1 * C + ch) : 0.0f;
      float dx0_a0 = 0.0f, pR0_0 = 0.0f, dx0_a1 = 0.0f, pR0_1 = 0.0f;
      const float4 Q6 = sq4[768];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(0, ch, w0, dw0, w1, dw1);
        dx0_a0 = fmaf(w0, Q6.x, dx0_a0); pR0_0 = fmaf(dw0, Q6.x, pR0_0);
        if (has1) { dx0_a1 = fmaf(w1, Q6.x, dx0_a1); pR0_1 = fmaf(dw1, Q6.x, pR0_1); }
      }
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(2, ch, w0, dw0, w1, dw1);
        {
          const float h = Q6.y * s_e[wid][0][0] + Q6.z * s_e[wid][0][1] + Q6.w * s_e[wid][0][2];
          const float wx = w0 * x0_0;
          gx0 = fmaf(wx, Q6.y, gx0); gy0 = fmaf(wx, Q6.z, gy0); gz0 = fmaf(wx, Q6.w, gz0);
          dx0_a0 = fmaf(w0, h, dx0_a0); pR0_0 = fmaf(dw0, h, pR0_0);
        }
        if (has1) {
          const float h = Q6.y * s_e[wid][1][0] + Q6.z * s_e[wid][1][1] + Q6.w * s_e[wid][1][2];
          const float wx = w1 * x0_1;
          gx1 = fmaf(wx, Q6.y, gx1); gy1 = fmaf(wx, Q6.z, gy1); gz1 = fmaf(wx, Q6.w, gz1);
          dx0_a1 = fmaf(w1, h, dx0_a1); pR0_1 = fmaf(dw1, h, pR0_1);
        }
      }
      const float4 Q7 = sq4[896], Q8 = sq4[1024];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(5, ch, w0, dw0, w1, dw1);
        const float qzz = -Q7.x - Q7.w;
        {
          const float nx = s_e[wid][0][0], ny = s_e[wid][0][1], nz = s_e[wid][0][2];
          const float vx = Q7.x * nx + Q7.y * ny + Q7.z * nz;
          const float vy = Q7.y * nx + Q7.w * ny + Q8.x * nz;
          const float vz = Q7.z * nx + Q8.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float wx = 2.0f * w0 * x0_0;
          gx0 = fmaf(wx, vx, gx0); gy0 = fmaf(wx, vy, gy0); gz0 = fmaf(wx, vz, gz0);
          dx0_a0 = fmaf(w0, h, dx0_a0); pR0_0 = fmaf(dw0, h, pR0_0);
        }
        if (has1) {
          const float nx = s_e[wid][1][0], ny = s_e[wid][1][1], nz = s_e[wid][1][2];
          const float vx = Q7.x * nx + Q7.y * ny + Q7.z * nz;
          const float vy = Q7.y * nx + Q7.w * ny + Q8.x * nz;
          const float vz = Q7.z * nx + Q8.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float wx = 2.0f * w1 * x0_1;
          gx1 = fmaf(wx, vx, gx1); gy1 = fmaf(wx, vy, gy1); gz1 = fmaf(wx, vz, gz1);
          dx0_a1 = fmaf(w1, h, dx0_a1); pR0_1 = fmaf(dw1, h, pR0_1);
        }
      }
      const float4 Q9 = sq4[1152];
      {
        float w0, dw0, w1 = 0.0f, dw1 = 0.0f;
        get_w2(8, ch, w0, dw0, w1, dw1);
        const float q7 = -Q8.y - Q9.x, q8 = -Q8.z - Q9.z;
        {
          const float vx = Q8.y * s_e[wid][0][13] + Q9.x * s_e[wid][0][14] + Q8.z * s_e[wid][0][15] + Q8.w * s_e[wid][0][16] + Q9.y * s_e[wid][0][17];
          const float vy = Q8.z * s_e[wid][0][13] + Q9.z * s_e[wid][0][14] + Q9.x * s_e[wid][0][15] + Q9.y * s_e[wid][0][16] + Q9.w * s_e[wid][0][17];
          const float vz = Q8.w * s_e[wid][0][13] + Q9.w * s_e[wid][0][14] + Q9.y * s_e[wid][0][15] + q7 * s_e[wid][0][16] + q8 * s_e[wid][0][17];
          const float h = s_e[wid][0][0] * vx + s_e[wid][0][1] * vy + s_e[wid][0][2] * vz;
          const float wx = 3.0f * w0 * x0_0;
          gx0 = fmaf(wx, vx, gx0); gy0 = fmaf(wx, vy, gy0); gz0 = fmaf(wx, vz, gz0);
          dx0_a0 = fmaf(w0, h, dx0_a0); pR0_0 = fmaf(dw0, h, pR0_0);
        }
        if (has1) {
          const float vx = Q8.y * s_e[wid][1][13] + Q9.x * s_e[wid][1][14] + Q8.z * s_e[wid][1][15] + Q8.w * s_e[wid][1][16] + Q9.y * s_e[wid][1][17];
          const float vy = Q8.z * s_e[wid][1][13] + Q9.z * s_e[wid][1][14] + Q9.x * s_e[wid][1][15] + Q9.y * s_e[wid][1][16] + Q9.w * s_e[wid][1][17];
          const float vz = Q8.w * s_e[wid][1][13] + Q9.w * s_e[wid][1][14] + Q9.y * s_e[wid][1][15] + q7 * s_e[wid][1][16] + q8 * s_e[wid][1][17];
          const float h = s_e[wid][1][0] * vx + s_e[wid][1][1] * vy + s_e[wid][1][2] * vz;
          const float wx = 3.0f * w1 * x0_1;
          gx1 = fmaf(wx, vx, gx1); gy1 = fmaf(wx, vy, gy1); gz1 = fmaf(wx, vz, gz1);
          dx0_a1 = fmaf(w1, h, dx0_a1); pR0_1 = fmaf(dw1, h, pR0_1);
        }
      }
      r0 = fmaf(x0_0, pR0_0, r0);
      atomicAdd(dx0_p + (int64_t)snd0 * C + ch, dx0_a0);
      if (has1) {
        r1 = fmaf(x0_1, pR0_1, r1);
        atomicAdd(dx0_p + (int64_t)snd1 * C + ch, dx0_a1);
      }
    }
    fold4_and_store(lane, e0, s_slab[wid][0], s_e[wid][0][11], s_e[wid][0][12], s_e[wid][0][3],
                    s_e[wid][0][0], s_e[wid][0][1], s_e[wid][0][2], sh_perm, dD1_r,
                    density_table, dD, gx0, gy0, gz0, r0, edge_dvec, dvec_assign);
    if (has1)
      fold4_and_store(lane, e0 + 1, s_slab[wid][1], s_e[wid][1][11], s_e[wid][1][12], s_e[wid][1][3],
                      s_e[wid][1][0], s_e[wid][1][1], s_e[wid][1][2], sh_perm, dD1_r,
                      density_table, dD, gx1, gy1, gz1, r1, edge_dvec, dvec_assign);
  }
}

struct EdgeTile16 {
  int snd[16];
  int64_t slab[16];
  float nx[16], ny[16], nz[16], inv_d[16];
  float t[16], sxi[16], s1[16], s2[16], s3[16], ds2[16], ds3[16], nw_hb[16], ndt_hb[16];
  float a[16], b[16], c[16], d[16], e[16];
  float H3[16][8];
};

// Step 2 (USE_MMA=false) & Step 3 (USE_MMA=true): 1 CTA/rcv, 16-edge tiles x (8 warps x 2 x 8 ch)
template <bool EXPANDED, bool USE_MMA, int SHIFT_S = 10, bool JAM = true, int MIN_BLKS = 3>
#if defined(LOUP_HIP)
__global__ void __launch_bounds__(256) gconv_bwd_cta16(
#else
__global__ void __launch_bounds__(256, MIN_BLKS) gconv_bwd_cta16(
#endif
    int N, int sh_perm,
    const int* __restrict__ row_ptr, const int* __restrict__ senders, const float4* __restrict__ vec_len,
    const int* __restrict__ act_slab, const float2* __restrict__ act_t_sx,
    const uint2* __restrict__ packed_table, const float4* __restrict__ density_table,
    unsigned bias_shift, const float* __restrict__ x0_p, const float* __restrict__ x1_p,
    const float* __restrict__ dmid0, const float* __restrict__ dmid1,
    const float* __restrict__ dmid2, const float* __restrict__ dmid3,
    const float* __restrict__ dD, float* __restrict__ dx0_p, float* __restrict__ dx1_p,
    float* __restrict__ edge_dvec, int dvec_assign, const float4* __restrict__ expanded) {
  extern __shared__ float s_q[];
  __shared__ EdgeTile16 s_tile;
  __shared__ float s_red[8][16][4];
  __shared__ unsigned s_q8_qt[8][2][32][2];
  __shared__ float s_q8_isq[8][2][8];

  constexpr int C = 128;
  const int rcv = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  if (rcv >= N) return;
  const float dD1_r = dD ? __ldg(dD + rcv) : 0.0f;
  load_planes_prologue(rcv, tid, C, dmid0, dmid1, dmid2, dmid3, s_q);
  __syncthreads();

  const int grp = lane >> 2, t4 = lane & 3;
#if !defined(LOUP_HIP)
  if constexpr (USE_MMA) {
#pragma unroll
    for (int g_ch = 0; g_ch < 2; ++g_ch) {
      const int c_base = wid * 16 + g_ch * 8;
      const float qa = read_q8_elem(s_q, grp, c_base + 2 * t4);
      const float qb = read_q8_elem(s_q, grp, c_base + 2 * t4 + 1);
      float sQ0, inv_sQ0, sQ1, inv_sQ1;
      col8_pow2_scale(fabsf(qa), sQ0, inv_sQ0);
      col8_pow2_scale(fabsf(qb), sQ1, inv_sQ1);
      unsigned qth, qtl;
      split_h2<SHIFT_S>(qa * sQ0, qb * sQ1, qth, qtl);
      s_q8_qt[wid][g_ch][lane][0] = qth;
      s_q8_qt[wid][g_ch][lane][1] = qtl;
      if (grp == 0) {
        s_q8_isq[wid][g_ch][2 * t4] = inv_sQ0;
        s_q8_isq[wid][g_ch][2 * t4 + 1] = inv_sQ1;
      }
    }
  }
#endif

  const int eb = row_ptr[rcv], ee = row_ptr[rcv + 1];
  for (int e0 = eb; e0 < ee; e0 += 16) {
    const int cnt = (ee - e0 < 16) ? (ee - e0) : 16;
    if (tid < 16) {
      if (tid < cnt) {
        const int e = e0 + tid;
        const float4 vl = __ldg(vec_len + e);
        const float ux = sh_perm ? vl.y : vl.x, uy = sh_perm ? vl.z : vl.y, uz = sh_perm ? vl.x : vl.z;
        const float dd = vl.w > loup::EPS_SH ? vl.w : loup::EPS_SH;
        const float inv_d = 1.0f / dd;
        const float nx = ux * inv_d, ny = uy * inv_d, nz = uz * inv_d;
        const float2 tsx = __ldg(act_t_sx + e);
        const float t = tsx.x, sxi = fabsf(tsx.y);
        const float s = t - 0.5f, s_sq = s * s;
        const float s1 = s * 0x1.0p-8f, s2 = s_sq * 0x1.0p-14f, s3 = s * s_sq * 0x1.0p-19f;
        const float ds2 = (2.0f * s) * 0x1.0p-6f, ds3 = (3.0f * s_sq) * 0x1.0p-11f;
        const float a = nx * nx - nz * nz, b = ny * ny - nz * nz;
        const float c = 2.0f * nx * ny, d = 2.0f * nx * nz, ev = 2.0f * ny * nz;
        s_tile.snd[tid] = senders[e];
        s_tile.slab[tid] = (int64_t)__ldg(act_slab + e);
        s_tile.nx[tid] = nx; s_tile.ny[tid] = ny; s_tile.nz[tid] = nz; s_tile.inv_d[tid] = inv_d;
        s_tile.t[tid] = t; s_tile.sxi[tid] = sxi;
        s_tile.s1[tid] = s1; s_tile.s2[tid] = s2; s_tile.s3[tid] = s3;
        s_tile.ds2[tid] = ds2; s_tile.ds3[tid] = ds3;
        s_tile.nw_hb[tid] = -1.5f * (1.0f + s1 + s2 + s3);
        s_tile.ndt_hb[tid] = -1.5f * (1.0f + ds2 + ds3);
        s_tile.a[tid] = a; s_tile.b[tid] = b; s_tile.c[tid] = c; s_tile.d[tid] = d; s_tile.e[tid] = ev;
        s_tile.H3[tid][0] = nx * a - nz * d;
        s_tile.H3[tid][1] = 3.0f * ny * a;
        s_tile.H3[tid][2] = nx * d + nz * a;
        s_tile.H3[tid][3] = 3.0f * nx * b;
        s_tile.H3[tid][4] = 3.0f * nx * ev;
        s_tile.H3[tid][5] = ny * b - nz * ev;
        s_tile.H3[tid][6] = ny * ev + nz * b;
        s_tile.H3[tid][7] = 0.0f;
      } else {
        s_tile.snd[tid] = 0;
        s_tile.slab[tid] = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) s_tile.H3[tid][m] = 0.0f;
      }
    }
    __syncthreads();

    const int r0 = grp, r1 = grp + 8;
    const bool ok0 = r0 < cnt, ok1 = r1 < cnt;
    float gx0 = 0.0f, gy0 = 0.0f, gz0 = 0.0f, rs0 = 0.0f;
    float gx1 = 0.0f, gy1 = 0.0f, gz1 = 0.0f, rs1 = 0.0f;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
      const bool ok = ri == 0 ? ok0 : ok1;
      if (!ok) continue;
      const int r = ri == 0 ? r0 : r1;
      const int snd = s_tile.snd[r];
      const int64_t slab = s_tile.slab[r];
      const float nx = s_tile.nx[r], ny = s_tile.ny[r], nz = s_tile.nz[r];
      const float s1 = s_tile.s1[r], s2 = s_tile.s2[r], s3 = s_tile.s3[r];
      const float ds2 = s_tile.ds2[r], ds3 = s_tile.ds3[r];
      const float nw_hb = s_tile.nw_hb[r], ndt_hb = s_tile.ndt_hb[r];
      float lgx = 0.0f, lgy = 0.0f, lgz = 0.0f, lr = 0.0f;
#pragma unroll 1
      for (int k4 = 0; k4 < 4; ++k4) {
        const int ch = wid * 16 + ((k4 >> 1) << 3) + 2 * t4 + (k4 & 1);
        const float4* sq4 = reinterpret_cast<const float4*>(s_q + ch * 4);
        const float xx = __ldg(x1_p + ((int64_t)snd * 3 + 0) * C + ch);
        const float xy = __ldg(x1_p + ((int64_t)snd * 3 + 1) * C + ch);
        const float xz = __ldg(x1_p + ((int64_t)snd * 3 + 2) * C + ch);
        float dx1_0 = 0.0f, dx1_1 = 0.0f, dx1_2 = 0.0f;
        const float A = xx * nx + xy * ny + xz * nz;
        float w_xx = 0.0f, w, dw;
        const float4 Q0 = sq4[0];
        eval_w_dw<EXPANDED>(1, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
        w_xx = fmaf(w, Q0.x, w_xx); lr = fmaf(dw, A * Q0.x, lr);
        eval_w_dw<EXPANDED>(4, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
        {
          const float h = Q0.y * nx + Q0.z * ny + Q0.w * nz;
          const float B = xx * Q0.y + xy * Q0.z + xz * Q0.w;
          lr = fmaf(dw, fmaf(-0x1.5555560000000p-2f, B, A * h), lr);
          w_xx = fmaf(w, h, w_xx);
          const float wA = w * A, wk = w * 0x1.5555560000000p-2f;
          lgx = fmaf(wA, Q0.y, lgx); lgy = fmaf(wA, Q0.z, lgy); lgz = fmaf(wA, Q0.w, lgz);
          dx1_0 = fmaf(-wk, Q0.y, dx1_0); dx1_1 = fmaf(-wk, Q0.z, dx1_1); dx1_2 = fmaf(-wk, Q0.w, dx1_2);
        }
        const float4 Q1 = sq4[128], Q2 = sq4[256];
        eval_w_dw<EXPANDED>(7, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
        {
          const float qzz = -Q1.x - Q1.w;
          const float vx = Q1.x * nx + Q1.y * ny + Q1.z * nz;
          const float vy = Q1.y * nx + Q1.w * ny + Q2.x * nz;
          const float vz = Q1.z * nx + Q2.x * ny + qzz * nz;
          const float h = nx * vx + ny * vy + nz * vz;
          const float B2 = xx * vx + xy * vy + xz * vz;
          lr = fmaf(dw, fmaf(-0x1.99999a0000000p-2f, B2, A * h), lr);
          w_xx = fmaf(w, h, w_xx);
          const float wA2 = 2.0f * w * A, wk2 = 0x1.99999a0000000p-2f * w;
          lgx = fmaf(wA2, vx, fmaf(-wk2, Q1.x * xx + Q1.y * xy + Q1.z * xz, lgx));
          lgy = fmaf(wA2, vy, fmaf(-wk2, Q1.y * xx + Q1.w * xy + Q2.x * xz, lgy));
          lgz = fmaf(wA2, vz, fmaf(-wk2, Q1.z * xx + Q2.x * xy + qzz * xz, lgz));
          dx1_0 = fmaf(-wk2, vx, dx1_0); dx1_1 = fmaf(-wk2, vy, dx1_1); dx1_2 = fmaf(-wk2, vz, dx1_2);
        }
        lgx = fmaf(w_xx, xx, lgx); lgy = fmaf(w_xx, xy, lgy); lgz = fmaf(w_xx, xz, lgz);
        dx1_0 = fmaf(w_xx, nx, dx1_0); dx1_1 = fmaf(w_xx, ny, dx1_1); dx1_2 = fmaf(w_xx, nz, dx1_2);
        eval_w_dw<EXPANDED>(3, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
        lr = fmaf(dw, xx * Q2.y + xy * Q2.z + xz * Q2.w, lr);
        dx1_0 = fmaf(w, Q2.y, dx1_0); dx1_1 = fmaf(w, Q2.z, dx1_1); dx1_2 = fmaf(w, Q2.w, dx1_2);
        const float4 Q3 = sq4[384], Q4 = sq4[512];
        eval_w_dw<EXPANDED>(6, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
        {
          const float qzz = -Q3.x - Q3.w;
          const float vx = Q3.x * nx + Q3.y * ny + Q3.z * nz;
          const float vy = Q3.y * nx + Q3.w * ny + Q4.x * nz;
          const float vz = Q3.z * nx + Q4.x * ny + qzz * nz;
          lr = fmaf(dw, xx * vx + xy * vy + xz * vz, lr);
          dx1_0 = fmaf(w, vx, dx1_0); dx1_1 = fmaf(w, vy, dx1_1); dx1_2 = fmaf(w, vz, dx1_2);
          lgx = fmaf(w, Q3.x * xx + Q3.y * xy + Q3.z * xz, lgx);
          lgy = fmaf(w, Q3.y * xx + Q3.w * xy + Q4.x * xz, lgy);
          lgz = fmaf(w, Q3.z * xx + Q4.x * xy + qzz * xz, lgz);
        }
        const float4 Q5 = sq4[640];
        eval_w_dw<EXPANDED>(9, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
        {
          const float q7 = -Q4.y - Q5.x, q8 = -Q4.z - Q5.z;
          const float Qxx = Q4.y * nx + Q4.z * ny + Q4.w * nz;
          const float Qxy = Q4.z * nx + Q5.x * ny + Q5.y * nz;
          const float Qxz = Q4.w * nx + Q5.y * ny + q7 * nz;
          const float Qyy = Q5.x * nx + Q5.z * ny + Q5.w * nz;
          const float Qyz = Q5.y * nx + Q5.w * ny + q8 * nz;
          const float Qzz = -Qxx - Qyy;
          const float vx = Qxx * nx + Qxy * ny + Qxz * nz;
          const float vy = Qxy * nx + Qyy * ny + Qyz * nz;
          const float vz = Qxz * nx + Qyz * ny + Qzz * nz;
          lr = fmaf(dw, xx * vx + xy * vy + xz * vz, lr);
          const float w2 = 2.0f * w;
          dx1_0 = fmaf(w, vx, dx1_0); dx1_1 = fmaf(w, vy, dx1_1); dx1_2 = fmaf(w, vz, dx1_2);
          lgx = fmaf(w2, Qxx * xx + Qxy * xy + Qxz * xz, lgx);
          lgy = fmaf(w2, Qxy * xx + Qyy * xy + Qyz * xz, lgy);
          lgz = fmaf(w2, Qxz * xx + Qyz * xy + Qzz * xz, lgz);
        }
        atomicAdd(dx1_p + ((int64_t)snd * 3 + 0) * C + ch, dx1_0);
        atomicAdd(dx1_p + ((int64_t)snd * 3 + 1) * C + ch, dx1_1);
        atomicAdd(dx1_p + ((int64_t)snd * 3 + 2) * C + ch, dx1_2);
      }
      if (ri == 0) { gx0 = lgx; gy0 = lgy; gz0 = lgz; rs0 = lr; }
      else         { gx1 = lgx; gy1 = lgy; gz1 = lgz; rs1 = lr; }
    }

    float L_acc0 = 0.0f, L_acc1 = 0.0f, L_acc2 = 0.0f, L_acc3 = 0.0f;
#pragma unroll 1
    for (int g_ch = 0; g_ch < 2; ++g_ch) {
      const int c_base = wid * 16 + g_ch * 8;
      const int ch0 = c_base + 2 * t4, ch1 = ch0 + 1;
      float x0_0 = 0.0f, x0_1 = 0.0f, x0_2 = 0.0f, x0_3 = 0.0f;
      float dx0_0 = 0.0f, dx0_1 = 0.0f, dx0_2 = 0.0f, dx0_3 = 0.0f;
      float pR0_0 = 0.0f, pR0_1 = 0.0f, pR0_2 = 0.0f, pR0_3 = 0.0f;
#pragma unroll 1
      for (int ri = 0; ri < 2; ++ri) {
        const bool ok = ri == 0 ? ok0 : ok1;
        if (!ok) continue;
        const int r = ri == 0 ? r0 : r1;
        const int snd = s_tile.snd[r];
        const int64_t slab = s_tile.slab[r];
        const float nx = s_tile.nx[r], ny = s_tile.ny[r], nz = s_tile.nz[r];
        const float s1 = s_tile.s1[r], s2 = s_tile.s2[r], s3 = s_tile.s3[r];
        const float ds2 = s_tile.ds2[r], ds3 = s_tile.ds3[r];
        const float nw_hb = s_tile.nw_hb[r], ndt_hb = s_tile.ndt_hb[r];
        float lgx = 0.0f, lgy = 0.0f, lgz = 0.0f;
#pragma unroll 1
        for (int ci = 0; ci < 2; ++ci) {
          const int ch = ci == 0 ? ch0 : ch1;
          const float4* sq4 = reinterpret_cast<const float4*>(s_q + ch * 4);
          const float x0 = __ldg(x0_p + (int64_t)snd * C + ch);
          float dx0_a = 0.0f, pR0 = 0.0f, w, dw;
          const float4 Q6 = sq4[768];
          eval_w_dw<EXPANDED>(0, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
          dx0_a = fmaf(w, Q6.x, dx0_a); pR0 = fmaf(dw, Q6.x, pR0);
          eval_w_dw<EXPANDED>(2, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
          {
            const float h = Q6.y * nx + Q6.z * ny + Q6.w * nz;
            const float wx = w * x0;
            lgx = fmaf(wx, Q6.y, lgx); lgy = fmaf(wx, Q6.z, lgy); lgz = fmaf(wx, Q6.w, lgz);
            dx0_a = fmaf(w, h, dx0_a); pR0 = fmaf(dw, h, pR0);
          }
          const float4 Q7 = sq4[896], Q8 = sq4[1024];
          eval_w_dw<EXPANDED>(5, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
          {
            const float qzz = -Q7.x - Q7.w;
            const float vx = Q7.x * nx + Q7.y * ny + Q7.z * nz;
            const float vy = Q7.y * nx + Q7.w * ny + Q8.x * nz;
            const float vz = Q7.z * nx + Q8.x * ny + qzz * nz;
            const float h = nx * vx + ny * vy + nz * vz;
            const float wx = 2.0f * w * x0;
            lgx = fmaf(wx, vx, lgx); lgy = fmaf(wx, vy, lgy); lgz = fmaf(wx, vz, lgz);
            dx0_a = fmaf(w, h, dx0_a); pR0 = fmaf(dw, h, pR0);
          }
          if constexpr (!USE_MMA) {
            const float4 Q9 = sq4[1152];
            eval_w_dw<EXPANDED>(8, ch, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
            const float a = s_tile.a[r], b = s_tile.b[r], c = s_tile.c[r], d = s_tile.d[r], ev = s_tile.e[r];
            const float q7 = -Q8.y - Q9.x, q8 = -Q8.z - Q9.z;
            const float vx = Q8.y * a + Q9.x * b + Q8.z * c + Q8.w * d + Q9.y * ev;
            const float vy = Q8.z * a + Q9.z * b + Q9.x * c + Q9.y * d + Q9.w * ev;
            const float vz = Q8.w * a + Q9.w * b + Q9.y * c + q7 * d + q8 * ev;
            const float h = nx * vx + ny * vy + nz * vz;
            const float wx = 3.0f * w * x0;
            lgx = fmaf(wx, vx, lgx); lgy = fmaf(wx, vy, lgy); lgz = fmaf(wx, vz, lgz);
            dx0_a = fmaf(w, h, dx0_a); pR0 = fmaf(dw, h, pR0);
          }
          if (ri == 0 && ci == 0)      { x0_0 = x0; dx0_0 = dx0_a; pR0_0 = pR0; }
          else if (ri == 0 && ci == 1) { x0_1 = x0; dx0_1 = dx0_a; pR0_1 = pR0; }
          else if (ri == 1 && ci == 0) { x0_2 = x0; dx0_2 = dx0_a; pR0_2 = pR0; }
          else                         { x0_3 = x0; dx0_3 = dx0_a; pR0_3 = pR0; }
        }
        if (ri == 0) { gx0 += lgx; gy0 += lgy; gz0 += lgz; }
        else         { gx1 += lgx; gy1 += lgy; gz1 += lgz; }
      }

#if !defined(LOUP_HIP)
      if constexpr (USE_MMA) {
        constexpr float kInvShift = (SHIFT_S == 10) ? 0x1.0p-10f : 0x1.0p-11f;
        unsigned H_h0, H_h1, H_l0, H_l1;
        split_h2<SHIFT_S>(s_tile.H3[r0][2 * t4], s_tile.H3[r0][2 * t4 + 1], H_h0, H_l0);
        split_h2<SHIFT_S>(s_tile.H3[r1][2 * t4], s_tile.H3[r1][2 * t4 + 1], H_h1, H_l1);
        const unsigned qth = s_q8_qt[wid][g_ch][lane][0];
        const unsigned qtl = s_q8_qt[wid][g_ch][lane][1];
        const unsigned qh = movmatrix_trans_b16(qth);
        const unsigned ql = movmatrix_trans_b16(qtl);
        const float isq0 = s_q8_isq[wid][g_ch][2 * t4];
        const float isq1 = s_q8_isq[wid][g_ch][2 * t4 + 1];

        float z_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f}, z_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k8_f32(z_hi, H_h0, H_h1, qh);
        if constexpr (JAM) jam4_nz(z_hi);
        mma_m16n8k16_f32(z_lo, H_l0, H_l1, H_h0, H_h1, qh, ql);

        float Be0 = 0.0f, Be1 = 0.0f, Be2 = 0.0f, Be3 = 0.0f;
        if (ok0) {
          const int64_t slab = s_tile.slab[r0];
          const float s1 = s_tile.s1[r0], s2 = s_tile.s2[r0], s3 = s_tile.s3[r0];
          const float ds2 = s_tile.ds2[r0], ds3 = s_tile.ds3[r0];
          const float nw_hb = s_tile.nw_hb[r0], ndt_hb = s_tile.ndt_hb[r0];
          float w, dw;
          eval_w_dw<EXPANDED>(8, ch0, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
          const float z0 = fmaf(kInvShift, z_lo[0], z_hi[0]) * isq0;
          dx0_0 = fmaf(w, z0, dx0_0); pR0_0 = fmaf(dw, z0, pR0_0); Be0 = (w * x0_0) * isq0;
          eval_w_dw<EXPANDED>(8, ch1, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
          const float z1 = fmaf(kInvShift, z_lo[1], z_hi[1]) * isq1;
          dx0_1 = fmaf(w, z1, dx0_1); pR0_1 = fmaf(dw, z1, pR0_1); Be1 = (w * x0_1) * isq1;
        }
        if (ok1) {
          const int64_t slab = s_tile.slab[r1];
          const float s1 = s_tile.s1[r1], s2 = s_tile.s2[r1], s3 = s_tile.s3[r1];
          const float ds2 = s_tile.ds2[r1], ds3 = s_tile.ds3[r1];
          const float nw_hb = s_tile.nw_hb[r1], ndt_hb = s_tile.ndt_hb[r1];
          float w, dw;
          eval_w_dw<EXPANDED>(8, ch0, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
          const float z2 = fmaf(kInvShift, z_lo[2], z_hi[2]) * isq0;
          dx0_2 = fmaf(w, z2, dx0_2); pR0_2 = fmaf(dw, z2, pR0_2); Be2 = (w * x0_2) * isq0;
          eval_w_dw<EXPANDED>(8, ch1, slab, packed_table, expanded, bias_shift, s1, s2, s3, ds2, ds3, nw_hb, ndt_hb, w, dw);
          const float z3 = fmaf(kInvShift, z_lo[3], z_hi[3]) * isq1;
          dx0_3 = fmaf(w, z3, dx0_3); pR0_3 = fmaf(dw, z3, pR0_3); Be3 = (w * x0_3) * isq1;
        }
        float sB0, inv_sB0, sB1, inv_sB1;
        row4_pow2_scale(fmaxf(fabsf(Be0), fabsf(Be1)), sB0, inv_sB0);
        row4_pow2_scale(fmaxf(fabsf(Be2), fabsf(Be3)), sB1, inv_sB1);
        unsigned B_h0, B_h1, B_l0, B_l1;
        split_h2<SHIFT_S>(Be0 * sB0, Be1 * sB0, B_h0, B_l0);
        split_h2<SHIFT_S>(Be2 * sB1, Be3 * sB1, B_h1, B_l1);
        float l_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f}, l_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k8_f32(l_hi, B_h0, B_h1, qth);
        if constexpr (JAM) jam4_nz(l_hi);
        mma_m16n8k16_f32(l_lo, B_l0, B_l1, B_h0, B_h1, qth, qtl);
        L_acc0 = fmaf(fmaf(kInvShift, l_lo[0], l_hi[0]), inv_sB0, L_acc0);
        L_acc1 = fmaf(fmaf(kInvShift, l_lo[1], l_hi[1]), inv_sB0, L_acc1);
        L_acc2 = fmaf(fmaf(kInvShift, l_lo[2], l_hi[2]), inv_sB1, L_acc2);
        L_acc3 = fmaf(fmaf(kInvShift, l_lo[3], l_hi[3]), inv_sB1, L_acc3);
      }
#endif

      if (ok0) {
        const int snd0 = s_tile.snd[r0];
        rs0 = fmaf(x0_0, pR0_0, fmaf(x0_1, pR0_1, rs0));
        atomicAdd(dx0_p + (int64_t)snd0 * C + ch0, dx0_0);
        atomicAdd(dx0_p + (int64_t)snd0 * C + ch1, dx0_1);
      }
      if (ok1) {
        const int snd1 = s_tile.snd[r1];
        rs1 = fmaf(x0_2, pR0_2, fmaf(x0_3, pR0_3, rs1));
        atomicAdd(dx0_p + (int64_t)snd1 * C + ch0, dx0_2);
        atomicAdd(dx0_p + (int64_t)snd1 * C + ch1, dx0_3);
      }
    }

#if !defined(LOUP_HIP)
    if constexpr (USE_MMA) {
      auto add_d3 = [&](int r, float l0, float l1, float& gx, float& gy, float& gz) {
        const float a = s_tile.a[r], b = s_tile.b[r], c = s_tile.c[r], d = s_tile.d[r], ev = s_tile.e[r];
        float dx_p = 0.0f, dy_p = 0.0f, dz_p = 0.0f;
        if (t4 == 0)      { dx_p = a * l0 + c * l1; dy_p = a * l1;          dz_p = -d * l0 - ev * l1; }
        else if (t4 == 1) { dx_p = d * l0 + b * l1; dy_p = c * l1;          dz_p = a * l0 - d * l1; }
        else if (t4 == 2) { dx_p = ev * l0;         dy_p = d * l0 + b * l1; dz_p = c * l0 - ev * l1; }
        else              {                         dy_p = ev * l0;         dz_p = b * l0; }
        gx = fmaf(3.0f, dx_p, gx); gy = fmaf(3.0f, dy_p, gy); gz = fmaf(3.0f, dz_p, gz);
      };
      if (ok0) add_d3(r0, L_acc0, L_acc1, gx0, gy0, gz0);
      if (ok1) add_d3(r1, L_acc2, L_acc3, gx1, gy1, gz1);
    }
#endif

    gx0 += loup_shfl_xor_w(gx0, 1, 4); gx0 += loup_shfl_xor_w(gx0, 2, 4);
    gy0 += loup_shfl_xor_w(gy0, 1, 4); gy0 += loup_shfl_xor_w(gy0, 2, 4);
    gz0 += loup_shfl_xor_w(gz0, 1, 4); gz0 += loup_shfl_xor_w(gz0, 2, 4);
    rs0 += loup_shfl_xor_w(rs0, 1, 4); rs0 += loup_shfl_xor_w(rs0, 2, 4);
    gx1 += loup_shfl_xor_w(gx1, 1, 4); gx1 += loup_shfl_xor_w(gx1, 2, 4);
    gy1 += loup_shfl_xor_w(gy1, 1, 4); gy1 += loup_shfl_xor_w(gy1, 2, 4);
    gz1 += loup_shfl_xor_w(gz1, 1, 4); gz1 += loup_shfl_xor_w(gz1, 2, 4);
    rs1 += loup_shfl_xor_w(rs1, 1, 4); rs1 += loup_shfl_xor_w(rs1, 2, 4);
    if (t4 == 0) {
      s_red[wid][r0][0] = gx0; s_red[wid][r0][1] = gy0; s_red[wid][r0][2] = gz0; s_red[wid][r0][3] = rs0;
      s_red[wid][r1][0] = gx1; s_red[wid][r1][1] = gy1; s_red[wid][r1][2] = gz1; s_red[wid][r1][3] = rs1;
    }
    __syncthreads();

    if (tid < cnt) {
      float pull_Gx = 0.0f, pull_Gy = 0.0f, pull_Gz = 0.0f, pull_R = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        pull_Gx += s_red[w][tid][0]; pull_Gy += s_red[w][tid][1];
        pull_Gz += s_red[w][tid][2]; pull_R += s_red[w][tid][3];
      }
      const int e = e0 + tid;
      const float nx = s_tile.nx[tid], ny = s_tile.ny[tid], nz = s_tile.nz[tid], inv_d = s_tile.inv_d[tid];
      const float t = s_tile.t[tid], sxi = s_tile.sxi[tid];
      float ddens = 0.0f;
      if (dD && dD1_r != 0.0f) {
        const float4 dc = __ldg(density_table + s_tile.slab[tid]);
        ddens = fmaf(t, fmaf(3.0f * dc.w, t, 2.0f * dc.z), dc.y) * sxi;
      }
      const float fn = pull_Gx * nx + pull_Gy * ny + pull_Gz * nz;
      const float rad = fmaf(pull_R, sxi * loup::kConvSlopeScale, dD1_r * ddens);
      float fx = fmaf(nx, rad - fn * inv_d, pull_Gx * inv_d);
      float fy = fmaf(ny, rad - fn * inv_d, pull_Gy * inv_d);
      float fz = fmaf(nz, rad - fn * inv_d, pull_Gz * inv_d);
      if (sh_perm) { const float tx = fx, ty = fy, tz = fz; fx = tz; fy = tx; fz = ty; }
      if (dvec_assign) {
        edge_dvec[(int64_t)e * 3 + 0] = fx;
        edge_dvec[(int64_t)e * 3 + 1] = fy;
        edge_dvec[(int64_t)e * 3 + 2] = fz;
      } else {
        atomicAdd(edge_dvec + (int64_t)e * 3 + 0, fx);
        atomicAdd(edge_dvec + (int64_t)e * 3 + 1, fy);
        atomicAdd(edge_dvec + (int64_t)e * 3 + 2, fz);
      }
    }
    __syncthreads();
  }
}

}  // namespace loup_o2

#if !defined(LOUP_HIP)
#define CHK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { fprintf(stderr, "CUDA err %s at %d\n", cudaGetErrorString(err), __LINE__); exit(1); } } while (0)

struct DiffStats {
  double rel_l2, max_abs, signed_bias;
};

static DiffStats compare_vec(const std::vector<float>& ref, const std::vector<float>& cand) {
  double num = 0.0, den = 0.0, mx = 0.0, sb = 0.0, am = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double r = ref[i], c = cand[i], d = c - r;
    num += d * d;
    den += r * r;
    mx = std::max(mx, std::abs(d));
    double sgn = (r > 0.0) ? 1.0 : ((r < 0.0) ? -1.0 : 0.0);
    sb += sgn * d;
    am += std::abs(r);
  }
  return {std::sqrt(num / std::max(den, 1e-30)), mx, am > 0 ? sb / am : 0.0};
}

static void run_index_coded_test() {
  std::vector<float> hH(128), hQ(64), hB(128), hZ(128), hL(128);
  for (int e = 0; e < 16; ++e)
    for (int m = 0; m < 8; ++m) {
      hH[e * 8 + m] = (m < 7) ? (0.3f + 0.05f * e - 0.09f * m) : 0.0f;
      hB[e * 8 + m] = -0.4f + 0.07f * e + 0.03f * m;
    }
  for (int m = 0; m < 8; ++m)
    for (int c = 0; c < 8; ++c)
      hQ[m * 8 + c] = (m < 7) ? (0.25f - 0.04f * m + 0.06f * c) : 0.0f;
  float *dH, *dQ, *dB, *dZ, *dL;
  CHK(cudaMalloc(&dH, 128 * 4)); CHK(cudaMalloc(&dQ, 64 * 4)); CHK(cudaMalloc(&dB, 128 * 4));
  CHK(cudaMalloc(&dZ, 128 * 4)); CHK(cudaMalloc(&dL, 128 * 4));
  CHK(cudaMemcpy(dH, hH.data(), 128 * 4, cudaMemcpyHostToDevice));
  CHK(cudaMemcpy(dQ, hQ.data(), 64 * 4, cudaMemcpyHostToDevice));
  CHK(cudaMemcpy(dB, hB.data(), 128 * 4, cudaMemcpyHostToDevice));
  loup_o2::test_mma_index_coded_kernel<10><<<1, 32>>>(dH, dQ, dB, dZ, dL);
  CHK(cudaDeviceSynchronize());
  CHK(cudaMemcpy(hZ.data(), dZ, 128 * 4, cudaMemcpyDeviceToHost));
  CHK(cudaMemcpy(hL.data(), dL, 128 * 4, cudaMemcpyDeviceToHost));
  double z_err = 0, z_refn = 0, l_err = 0, l_refn = 0;
  for (int e = 0; e < 16; ++e) {
    for (int c = 0; c < 8; ++c) {
      double zr = 0.0, lr = 0.0;
      for (int k = 0; k < 8; ++k) {
        zr += (double)hH[e * 8 + k] * (double)hQ[k * 8 + c];
        lr += (double)hB[e * 8 + k] * (double)hQ[c * 8 + k];
      }
      z_err += (hZ[e * 8 + c] - zr) * (hZ[e * 8 + c] - zr); z_refn += zr * zr;
      l_err += (hL[e * 8 + c] - lr) * (hL[e * 8 + c] - lr); l_refn += lr * lr;
    }
  }
  double zr_l2 = std::sqrt(z_err / z_refn), lr_l2 = std::sqrt(l_err / l_refn);
  printf("[Test 1: Index-Coded Hardware MMA+movmatrix] Z rel_L2=%.3e  L rel_L2=%.3e  %s\n",
         zr_l2, lr_l2, (zr_l2 < 1e-6 && lr_l2 < 1e-6) ? "PASS" : "FAIL");
  if (zr_l2 >= 1e-6 || lr_l2 >= 1e-6) exit(2);
  cudaFree(dH); cudaFree(dQ); cudaFree(dB); cudaFree(dZ); cudaFree(dL);
}

struct TestProblem {
  int N, E, S, I, n_slabs;
  unsigned bias_shift;
  std::vector<int> row_ptr, senders, act_slab, species;
  std::vector<float4> vec_len, expanded, density_table;
  std::vector<float2> act_t_sx;
  std::vector<uint2> packed_table;
  std::vector<float> x0, x1, dmid0, dmid1, dmid2, dmid3, dD;
};

static TestProblem build_problem(int N, const std::vector<int>& degs, int n_slabs, double scale_q, double scale_w,
                                 double same_slab_prob, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> ud(0.0f, 1.0f);
  TestProblem p;
  p.N = N; p.S = 3; p.I = n_slabs / 6; p.n_slabs = n_slabs;
  p.row_ptr.resize(N + 1, 0);
  for (int i = 0; i < N; ++i) p.row_ptr[i + 1] = p.row_ptr[i] + degs[i];
  p.E = p.row_ptr[N];
  p.species.resize(N);
  for (int i = 0; i < N; ++i) p.species[i] = i % 3;
  p.senders.resize(p.E);
  p.vec_len.resize(p.E);
  p.act_slab.resize(p.E);
  p.act_t_sx.resize(p.E);
  for (int i = 0; i < N; ++i) {
    int prev_slab = rng() % n_slabs;
    for (int e = p.row_ptr[i]; e < p.row_ptr[i + 1]; ++e) {
      p.senders[e] = (int)(rng() % N);
      float vx = nd(rng), vy = nd(rng), vz = nd(rng);
      float r = std::sqrt(vx * vx + vy * vy + vz * vz);
      if (r < 1e-3f) { vx = 1.0f; vy = 0.0f; vz = 0.0f; r = 1.0f; }
      float dist = 1.5f + 4.4f * ud(rng);
      p.vec_len[e] = make_float4(vx * dist / r, vy * dist / r, vz * dist / r, dist);
      int sl = (e > p.row_ptr[i] && ud(rng) < same_slab_prob) ? prev_slab : (int)(rng() % n_slabs);
      p.act_slab[e] = sl;
      prev_slab = sl;
      p.act_t_sx[e] = make_float2(ud(rng), 47.0f);
    }
  }
  constexpr int C = 128;
  // Build consistent CUBIC_PACKED8 + expanded_bwd tables (exact match!)
  int emin = -4;
  p.bias_shift = (unsigned)(128 + emin) << 23;
  size_t sp_n = (size_t)n_slabs * 1280;
  p.packed_table.resize(sp_n);
  p.expanded.resize(sp_n);
  auto qval = [](double v, int ei, int sh, int nb) -> uint32_t {
    int64_t lim = (int64_t(1) << (nb - 1)) - 1;
    double step = std::ldexp(1.0, ei - sh - nb + 1);
    int64_t q = std::llround(v / step);
    q = std::max(-lim, std::min(lim, q));
    return (uint32_t)(q + (int64_t(1) << (nb - 1)));
  };
  auto rotr = [](uint32_t v, int k) { return (v >> k) | (v << (32 - k)); };
  auto deq = [](uint32_t u, int ei, int sh, int nb) {
    return (double)((int64_t)u - (int64_t(1) << (nb - 1))) * std::ldexp(1.0, ei - sh - nb + 1);
  };
  int ei = 2 + (int)std::round(std::log2(std::max(scale_w, 1e-6)));
  emin = ei - 10;
  p.bias_shift = (unsigned)(128 + emin) << 23;
  uint32_t eb_code = (uint32_t)(ei - emin);
  for (size_t idx = 0; idx < sp_n; ++idx) {
    double a0 = nd(rng) * 0.2 * scale_w;
    double a1 = nd(rng) * 1e-3 * scale_w;
    double a2 = nd(rng) * 1e-5 * scale_w;
    double a3 = nd(rng) * 1e-7 * scale_w;
    uint32_t u0 = qval(a0, ei, 0, 20), u1 = qval(a1, ei, 8, 19);
    uint32_t u2 = qval(a2, ei, 14, 12), u3 = qval(a3, ei, 19, 8);
    p.packed_table[idx].x = (u0 << 3) | rotr(u2 << 11, 20);
    p.packed_table[idx].y = (u1 << 4) | rotr(u3 << 15, 19) | (eb_code << 23);
    p.expanded[idx] = make_float4((float)deq(u0, ei, 0, 20), (float)deq(u1, ei, 0, 19),
                                  (float)deq(u2, ei, 0, 12), (float)deq(u3, ei, 0, 8));
  }
  p.density_table.resize(n_slabs);
  for (int i = 0; i < n_slabs; ++i)
    p.density_table[i] = make_float4(nd(rng) * 0.1f, nd(rng) * 0.1f, nd(rng) * 0.01f, nd(rng) * 0.001f);
  p.x0.resize((size_t)N * C);
  p.x1.resize((size_t)N * 3 * C);
  p.dmid0.resize((size_t)N * 2 * C);
  p.dmid1.resize((size_t)N * 9 * C);
  p.dmid2.resize((size_t)N * 15 * C);
  p.dmid3.resize((size_t)N * 14 * C);
  p.dD.resize(N);
  for (auto& v : p.x0) v = nd(rng);
  for (auto& v : p.x1) v = nd(rng);
  for (auto& v : p.dmid0) v = nd(rng) * (float)scale_q;
  for (auto& v : p.dmid1) v = nd(rng) * (float)scale_q;
  for (auto& v : p.dmid2) v = nd(rng) * (float)scale_q;
  for (auto& v : p.dmid3) v = nd(rng) * (float)scale_q;
  for (auto& v : p.dD) v = nd(rng) * (float)scale_q;
  return p;
}

struct DevBufs {
  int *row_ptr, *senders, *act_slab, *species;
  float4 *vec_len, *expanded, *density_table;
  float2 *act_t_sx;
  uint2 *packed_table;
  float *x0, *x1, *dmid0, *dmid1, *dmid2, *dmid3, *dD;
  float *dx0, *dx1, *edge_dvec;
  int N, E;
  void alloc_upload(const TestProblem& p) {
    N = p.N; E = p.E;
    auto up = [](auto** dst, const auto& vec) {
      size_t bytes = vec.size() * sizeof(vec[0]);
      CHK(cudaMalloc(dst, std::max<size_t>(bytes, 16)));
      if (bytes) CHK(cudaMemcpy(*dst, vec.data(), bytes, cudaMemcpyHostToDevice));
    };
    up(&row_ptr, p.row_ptr); up(&senders, p.senders); up(&act_slab, p.act_slab); up(&species, p.species);
    up(&vec_len, p.vec_len); up(&expanded, p.expanded); up(&density_table, p.density_table);
    up(&act_t_sx, p.act_t_sx); up(&packed_table, p.packed_table);
    up(&x0, p.x0); up(&x1, p.x1);
    up(&dmid0, p.dmid0); up(&dmid1, p.dmid1); up(&dmid2, p.dmid2); up(&dmid3, p.dmid3); up(&dD, p.dD);
    CHK(cudaMalloc(&dx0, (size_t)N * 128 * 4));
    CHK(cudaMalloc(&dx1, (size_t)N * 3 * 128 * 4));
    CHK(cudaMalloc(&edge_dvec, std::max<size_t>((size_t)E * 3 * 4, 16)));
  }
  void zero_out() {
    CHK(cudaMemset(dx0, 0, (size_t)N * 128 * 4));
    CHK(cudaMemset(dx1, 0, (size_t)N * 3 * 128 * 4));
    CHK(cudaMemset(edge_dvec, 0, std::max<size_t>((size_t)E * 3 * 4, 16)));
  }
  void download(std::vector<float>& o_dx0, std::vector<float>& o_dx1, std::vector<float>& o_ev) {
    o_dx0.resize((size_t)N * 128); o_dx1.resize((size_t)N * 3 * 128); o_ev.resize((size_t)E * 3);
    CHK(cudaMemcpy(o_dx0.data(), dx0, o_dx0.size() * 4, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(o_dx1.data(), dx1, o_dx1.size() * 4, cudaMemcpyDeviceToHost));
    if (E) CHK(cudaMemcpy(o_ev.data(), edge_dvec, o_ev.size() * 4, cudaMemcpyDeviceToHost));
  }
  void free_all() {
    cudaFree(row_ptr); cudaFree(senders); cudaFree(act_slab); cudaFree(species);
    cudaFree(vec_len); cudaFree(expanded); cudaFree(density_table); cudaFree(act_t_sx); cudaFree(packed_table);
    cudaFree(x0); cudaFree(x1); cudaFree(dmid0); cudaFree(dmid1); cudaFree(dmid2); cudaFree(dmid3); cudaFree(dD);
    cudaFree(dx0); cudaFree(dx1); cudaFree(edge_dvec);
  }
};

template <typename LaunchFn>
static float time_kernel_us(DevBufs& db, LaunchFn fn, int warmup = 20, int iters = 150) {
  for (int i = 0; i < warmup; ++i) fn();
  CHK(cudaDeviceSynchronize());
  cudaEvent_t ev0, ev1;
  CHK(cudaEventCreate(&ev0)); CHK(cudaEventCreate(&ev1));
  CHK(cudaEventRecord(ev0));
  for (int i = 0; i < iters; ++i) fn();
  CHK(cudaEventRecord(ev1));
  CHK(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CHK(cudaEventElapsedTime(&ms, ev0, ev1));
  cudaEventDestroy(ev0); cudaEventDestroy(ev1);
  return (ms * 1000.0f) / (float)iters;
}

int main() {
  cudaDeviceProp prop;
  CHK(cudaGetDeviceProperties(&prop, 0));
  printf("=== GPU: %s (sm_%d%d, %d SMs, smem=%zu KB) ===\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.sharedMemPerMultiprocessor / 1024);

  run_index_coded_test();

  // Test 2: Gate A Operator Equivalence across degree suite & extreme magnitude regimes (incl. range_test 2^-32..2^+24)
  std::vector<int> deg_suite = {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 75, 110, 2, 14, 64};
  struct Regime { const char* name; double sq, sw; int perm, assign; int mode; };
  Regime regs[] = {
    {"normal perm=1 assign=1",       1.0,              1.0,  1, 1, 0},
    {"normal perm=0 assign=0",       1.0,              1.0,  0, 0, 0},
    {"range_test e=-32 (2^-32)",     std::ldexp(1.,-32), 1.0, 1, 1, 0},
    {"range_test e=+24 (2^+24)",     std::ldexp(1.,+24), 1.0, 1, 1, 0},
    {"mixed-ch Q [2^-28..2^+22]",    1.0,              1.0,  1, 1, 1},
    {"close-contact + tail in tile", 1e3,              1.0,  1, 1, 2},
    {"all-zero receiver",            0.0,              1.0,  1, 1, 3},
  };
  SplineGrid dummy_grid{};
  constexpr size_t kSmemPlanes = 128 * 40 * sizeof(float);

  printf("\n=== Test 2: Gate A Operator Equivalence & Signed Bias (vs Stock gconv_bwd_planes EXPANDED=1) ===\n");
  for (const auto& rg : regs) {
    TestProblem tp = build_problem((int)deg_suite.size(), deg_suite, 120, rg.sq, rg.sw, 0.35, 1001);
    if (rg.mode == 1) {
      // Scale each channel c by 2^(linspace(-28, +22, 128))
      auto scale_ch = [](std::vector<float>& v) {
        for (size_t i = 0; i < v.size(); ++i) {
          int ch = (int)(i & 127);
          double ex = -28.0 + (50.0 * ch) / 127.0;
          v[i] *= (float)std::ldexp(1.0, (int)std::llround(ex));
        }
      };
      scale_ch(tp.dmid0); scale_ch(tp.dmid1); scale_ch(tp.dmid2); scale_ch(tp.dmid3);
    } else if (rg.mode == 2) {
      // Edge 0 of each receiver has x0 scaled by 1e4 (simulating close-contact magnitude next to normal edges!)
      for (int i = 0; i < tp.N; ++i)
        if (tp.row_ptr[i + 1] > tp.row_ptr[i]) {
          int s0 = tp.senders[tp.row_ptr[i]];
          for (int c = 0; c < 128; ++c) tp.x0[(size_t)s0 * 128 + c] *= 1e4f;
        }
    }
    DevBufs db; db.alloc_upload(tp);
    db.zero_out();
    gconv_bwd_planes<true, 128, true, true><<<tp.N, 256, kSmemPlanes>>>(
        tp.N, 128, tp.S, tp.I, dummy_grid, rg.perm, 1, db.row_ptr, db.senders, db.vec_len,
        db.act_slab, db.act_t_sx, db.species, db.packed_table, db.density_table, tp.bias_shift,
        db.x0, db.x1, db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    CHK(cudaDeviceSynchronize());
    std::vector<float> ref_dx0, ref_dx1, ref_ev;
    db.download(ref_dx0, ref_dx1, ref_ev);

    printf("  Regime [%s]:\n", rg.name);
    auto check_cand = [&](const char* cname, auto launcher) {
      db.zero_out();
      launcher();
      CHK(cudaDeviceSynchronize());
      std::vector<float> c_dx0, c_dx1, c_ev;
      db.download(c_dx0, c_dx1, c_ev);
      bool finite_ok = true;
      for (float v : c_dx0) if (!std::isfinite(v)) finite_ok = false;
      for (float v : c_dx1) if (!std::isfinite(v)) finite_ok = false;
      for (float v : c_ev)  if (!std::isfinite(v)) finite_ok = false;
      auto s0 = compare_vec(ref_dx0, c_dx0), s1 = compare_vec(ref_dx1, c_dx1), se = compare_vec(ref_ev, c_ev);
      bool ok = finite_ok && s0.rel_l2 < 5e-6 && s1.rel_l2 < 5e-6 && se.rel_l2 < 5e-6;
      printf("    %-32s  dx0=%.2e  dx1=%.2e  edge=%.2e (signed=%+.2e)  %s\n",
             cname, s0.rel_l2, s1.rel_l2, se.rel_l2, se.signed_bias, ok ? "PASS" : "FAIL");
      if (!ok) { fprintf(stderr, "GATE A FAILED on %s\n", cname); exit(3); }
    };
    check_cand("Step1_p8 (exp=1)", [&] {
      loup_o2::gconv_bwd_step1_p8<true><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, rg.perm, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    });
    check_cand("2Edge_SIMT (exp=1,pair=1)", [&] {
      loup_o2::gconv_bwd_2edge<true, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, rg.perm, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    });
    check_cand("2Edge_1B (exp=1,pair=1)", [&] {
      loup_o2::gconv_bwd_2edge_1b<true, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, rg.perm, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    });
    check_cand("2Edge_1B (exp=0,pair=1)", [&] {
      loup_o2::gconv_bwd_2edge_1b<false, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, rg.perm, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    });
    check_cand("Step2_CTA16_FP32 (exp=1)", [&] {
      loup_o2::gconv_bwd_cta16<true, false, 10, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, rg.perm, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    });
    check_cand("Step3_CTA16_MMA s=10 jam=1", [&] {
      loup_o2::gconv_bwd_cta16<true, true, 10, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, rg.perm, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    });
    check_cand("Step3_CTA16_MMA s=10 jam=0", [&] {
      loup_o2::gconv_bwd_cta16<true, true, 10, false, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, rg.perm, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    });
    check_cand("Step3_CTA16_MMA s=11 jam=1", [&] {
      loup_o2::gconv_bwd_cta16<true, true, 11, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, rg.perm, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, rg.assign, db.expanded);
    });
    db.free_all();
  }

  // Test 3: Sustained Isolated Kernel Timing on SrTiO3-5000 workload (N=5000, ~74 edges/atom = 370k edges, 4416 slabs)
  // Run both 300K (35% same-slab adjacency) and 1800K (15% same-slab adjacency)!
  for (double ssp : {0.35, 0.15}) {
    std::vector<int> deg5k(5000);
    std::mt19937 rng5(42);
    for (int i = 0; i < 5000; ++i) deg5k[i] = 66 + (int)(rng5() % 17);  // mean 74 edges -> 370k edges
    // Realistic active table working set: 6 pairs x 166 outer/phys slabs = ~1000 active slabs (~10 MB packed / 20 MB exp)
    TestProblem tp = build_problem(5000, deg5k, 1024, 1.0, 1.0, ssp, 2026);
    DevBufs db; db.alloc_upload(tp);
    printf("\n=== Test 3: Sustained Isolated Timing (N=5000, E=%d, same_slab=%.0f%%, 150 iters) ===\n",
           tp.E, 100.0 * ssp);

    auto run_bench = [&](const char* label, auto launcher, float ref_us) -> float {
      float us = time_kernel_us(db, launcher, 30, 150);
      if (ref_us > 0)
        printf("  %-38s  %8.1f us  (ratio=%.4f, delta=%+7.1f us)\n", label, us, us / ref_us, us - ref_us);
      else
        printf("  %-38s  %8.1f us  (BASELINE)\n", label, us);
      return us;
    };

    float base_exp = run_bench("Stock planes (EXPANDED=1) [DENOM]", [&] {
      gconv_bwd_planes<true, 128, true, true><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 128, tp.S, tp.I, dummy_grid, 1, 1, db.row_ptr, db.senders, db.vec_len,
          db.act_slab, db.act_t_sx, db.species, db.packed_table, db.density_table, tp.bias_shift,
          db.x0, db.x1, db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, 0.0f);

    run_bench("Stock planes (EXPANDED=0, packed)", [&] {
      gconv_bwd_planes<true, 128, true, false><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 128, tp.S, tp.I, dummy_grid, 1, 1, db.row_ptr, db.senders, db.vec_len,
          db.act_slab, db.act_t_sx, db.species, db.packed_table, db.density_table, tp.bias_shift,
          db.x0, db.x1, db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Stock gconv_bwd_L1 (non-plane)", [&] {
      gconv_bwd_L1<true, 128, true, 1><<<tp.N, 256, 128 * 44 * sizeof(float)>>>(
          tp.N, 128, tp.S, tp.I, dummy_grid, 1, 1, db.row_ptr, db.senders, db.vec_len,
          db.act_slab, db.act_t_sx, db.species, db.packed_table, db.density_table, tp.bias_shift,
          db.x0, db.x1, db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1);
    }, base_exp);

    run_bench("Step1_p8 late pullback (EXPANDED=1)", [&] {
      loup_o2::gconv_bwd_step1_p8<true><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step1_p8 late pullback (EXPANDED=0)", [&] {
      loup_o2::gconv_bwd_step1_p8<false><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_SIMT (exp=1, pair=1, mb=3)", [&] {
      loup_o2::gconv_bwd_2edge<true, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_SIMT (exp=1, pair=0, mb=3)", [&] {
      loup_o2::gconv_bwd_2edge<true, false, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_SIMT (exp=0, pair=1, mb=3)", [&] {
      loup_o2::gconv_bwd_2edge<false, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_SIMT (exp=1, pair=1, mb=2)", [&] {
      loup_o2::gconv_bwd_2edge<true, true, 2><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_SIMT (exp=0, pair=1, mb=2)", [&] {
      loup_o2::gconv_bwd_2edge<false, true, 2><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_1B (exp=1, pair=1, mb=3)", [&] {
      loup_o2::gconv_bwd_2edge_1b<true, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_1B (exp=1, pair=1, mb=2)", [&] {
      loup_o2::gconv_bwd_2edge_1b<true, true, 2><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_1B (exp=0, pair=1, mb=3)", [&] {
      loup_o2::gconv_bwd_2edge_1b<false, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("2Edge_1B (exp=0, pair=1, mb=2)", [&] {
      loup_o2::gconv_bwd_2edge_1b<false, true, 2><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step2_CTA16_FP32 (exp=1, mb=3)", [&] {
      loup_o2::gconv_bwd_cta16<true, false, 10, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step2_CTA16_FP32 (exp=0, mb=3)", [&] {
      loup_o2::gconv_bwd_cta16<false, false, 10, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step2_CTA16_FP32 (exp=1, mb=2)", [&] {
      loup_o2::gconv_bwd_cta16<true, false, 10, true, 2><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step3_CTA16_MMA (exp=1, s=10, mb=3)", [&] {
      loup_o2::gconv_bwd_cta16<true, true, 10, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step3_CTA16_MMA (exp=1, s=11, mb=3)", [&] {
      loup_o2::gconv_bwd_cta16<true, true, 11, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step3_CTA16_MMA (exp=1, s=10, mb=2)", [&] {
      loup_o2::gconv_bwd_cta16<true, true, 10, true, 2><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step3_CTA16_MMA (exp=0, s=10, mb=3)", [&] {
      loup_o2::gconv_bwd_cta16<false, true, 10, true, 3><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    run_bench("Step3_CTA16_MMA (exp=0, s=10, mb=2)", [&] {
      loup_o2::gconv_bwd_cta16<false, true, 10, true, 2><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 1, db.row_ptr, db.senders, db.vec_len, db.act_slab, db.act_t_sx,
          db.packed_table, db.density_table, tp.bias_shift, db.x0, db.x1,
          db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    // Repeat stock at the end to detect clock/thermal drift!
    run_bench("Stock planes (EXPANDED=1) [REPEAT]", [&] {
      gconv_bwd_planes<true, 128, true, true><<<tp.N, 256, kSmemPlanes>>>(
          tp.N, 128, tp.S, tp.I, dummy_grid, 1, 1, db.row_ptr, db.senders, db.vec_len,
          db.act_slab, db.act_t_sx, db.species, db.packed_table, db.density_table, tp.bias_shift,
          db.x0, db.x1, db.dmid0, db.dmid1, db.dmid2, db.dmid3, db.dD, db.dx0, db.dx1, db.edge_dvec, 1, db.expanded);
    }, base_exp);

    db.free_all();
  }
  return 0;
}
#else
int main() { return 0; }
#endif
