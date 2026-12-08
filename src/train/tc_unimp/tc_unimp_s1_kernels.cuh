#pragma once
// ============================================================================
// tc_unimp_s1_kernels.cuh — Stage-1 Zero-Atomic Inference Kernels for
// TC-UniMP v2/v3 (0 B stack, 0 force atomics, folded mu/istd/scale,
// fused Pv1/Pq1/Po1 + ZBL switch check, exact L2/L3 + Sr=L1 Newton-3rd-law).
// ============================================================================

#include "tc_unimp_model.hpp"

namespace tcu_md {

static constexpr uint32_t TCU_FULL = 0xFFFFFFFFu;
static constexpr float TCU_ZBL_KE_F = 14.39964547842567f;

// Uniform-only Stage-1 constants in __constant__ memory
struct S1Const {
    int   n_sp;
    int   lmax;
    int   cg_eff;
    int   use_ez;
    int   sr_lmax1;
    int   lmax1_z;
    int   h1;
    int   h2;
    int   s1_in;
    int   s1_out;
    int   n_long;
    int   zbl_on;
    int   h1_skip;
    int   l2_skip;
    int   s2_in;
    int   s2_mlp_in;
    int   sp_z[MAX_SP];
    float rc1;
    float rc1_2;
    float c_a1;
    float c_u1;
    float inv_bmax2;
    float zbl_rmax2;
};

__constant__ S1Const d_S1;
__constant__ int   c_md_ng123;
__constant__ int   c_md_g123_idx[MAX_G123];
__constant__ float c_md_g123_val[MAX_G123];
__constant__ int   c_md_ng233;
__constant__ int   c_md_g233_idx[MAX_G233];
__constant__ float c_md_g233_val[MAX_G233];
__constant__ float c_md_zbl_c[4] = {0.18175f, 0.50986f, 0.28022f, 0.02817f};
__constant__ float c_md_zbl_d[4] = {3.19980f, 0.94229f, 0.40290f, 0.20162f};

// ---- Fast device helpers ----
__device__ __forceinline__ float md_rcp_nr(float x) {
    float q;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(x));
    return fmaf(q, fmaf(-x, q, 1.0f), q);
}

__device__ __forceinline__ float2 md_u2f2(uint32_t u) {
    __half2 h;
    *reinterpret_cast<uint32_t*>(&h) = u;
    return __half22float2(h);
}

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

__device__ __forceinline__ void md_zbl_pair(float r, float invr, float zz, float au, float rs, float& v, float& dv_dr) {
    float inv_rs = 1.0f / rs;
    float u = r * inv_rs;
    if (u >= 1.0f) { v = 0.0f; dv_dr = 0.0f; return; }
    float u2 = u * u, u5 = u2 * u2 * u, u6 = u5 * u;
    float tau  = 1.0f - 28.0f * u6 + 48.0f * u6 * u - 21.0f * u6 * u2;
    float dtau = (-168.0f * u5 + 336.0f * u6 - 168.0f * u6 * u) * inv_rs;
    float inv_au = 1.0f / au;
    float x = r * inv_au;
    float ph = 0.0f, dph = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float ex = c_md_zbl_c[k] * expf(-c_md_zbl_d[k] * x);
        ph  += ex;
        dph -= (c_md_zbl_d[k] * inv_au) * ex;
    }
    float c = (0.5f * TCU_ZBL_KE_F) * zz;
    v     = c * invr * ph * tau;
    dv_dr = c * (-ph * tau * invr * invr + (dph * tau + ph * dtau) * invr);
}

__device__ __forceinline__ int md_mask_l2(int sp) {
    return (d_S1.sr_lmax1 && d_S1.sp_z[sp] == d_S1.lmax1_z) ? 0 : 1;
}

// ---- Exact l=3 spherical harmonics & derivative (Dn3, 0 stack) ----
struct MdDn3 {
    float v, dx, dy, dz;
    __device__ __forceinline__ MdDn3() : v(0.f), dx(0.f), dy(0.f), dz(0.f) {}
    __device__ __forceinline__ MdDn3(float vv, float a, float b, float c) : v(vv), dx(a), dy(b), dz(c) {}
    __device__ __forceinline__ MdDn3 operator+(const MdDn3& o) const { return {v+o.v, dx+o.dx, dy+o.dy, dz+o.dz}; }
    __device__ __forceinline__ MdDn3 operator-(const MdDn3& o) const { return {v-o.v, dx-o.dx, dy-o.dy, dz-o.dz}; }
    __device__ __forceinline__ MdDn3 operator*(const MdDn3& o) const {
        return {v*o.v, v*o.dx + dx*o.v, v*o.dy + dy*o.v, v*o.dz + dz*o.v};
    }
    __device__ __forceinline__ MdDn3 operator*(float c) const { return {v*c, dx*c, dy*c, dz*c}; }
};

__device__ __forceinline__ void md_eval_sh3_val(float x, float y, float z, float out[7]) {
    constexpr float S3 = 1.7320508075688773f, S5 = 2.2360679774997897f;
    constexpr float S56 = 0.9128709291752769f, S38 = 0.6123724356957945f, C3 = 2.6457513110645906f;
    float y2 = y * y, x2z2 = x * x + z * z;
    float s20 = (x * z) * S3, s24 = (z * z - x * x) * (0.5f * S3);
    float t4 = 4.0f * y2 - x2z2;
    out[0] = (s20 * z + s24 * x) * (C3 * S56);
    out[1] = (s20 * y) * (C3 * S5);
    out[2] = (t4 * x) * (C3 * S38);
    out[3] = (y * (2.0f * y2 - 3.0f * x2z2)) * (C3 * 0.5f);
    out[4] = (z * t4) * (C3 * S38);
    out[5] = (s24 * y) * (C3 * S5);
    out[6] = (s24 * z - s20 * x) * (C3 * S56);
}

__device__ __forceinline__ void md_eval_sh3_dn3(float ux, float uy, float uz, MdDn3 out[7]) {
    constexpr float S3 = 1.7320508075688773f, S5 = 2.2360679774997897f;
    constexpr float S56 = 0.9128709291752769f, S38 = 0.6123724356957945f, C3 = 2.6457513110645906f;
    MdDn3 x(ux, 1.f, 0.f, 0.f), y(uy, 0.f, 1.f, 0.f), z(uz, 0.f, 0.f, 1.f);
    MdDn3 y2 = y * y, x2z2 = x * x + z * z;
    MdDn3 s20 = (x * z) * S3, s24 = (z * z - x * x) * (0.5f * S3);
    MdDn3 t4 = y2 * 4.0f - x2z2;
    out[0] = (s20 * z + s24 * x) * (C3 * S56);
    out[1] = (s20 * y) * (C3 * S5);
    out[2] = (t4 * x) * (C3 * S38);
    out[3] = (y * (y2 * 2.0f - x2z2 * 3.0f)) * (C3 * 0.5f);
    out[4] = (z * t4) * (C3 * S38);
    out[5] = (s24 * y) * (C3 * S5);
    out[6] = (s24 * z - s20 * x) * (C3 * S56);
}

// ---- Exact O(3) tensor primitives (identical to tc_unimp_core.cuh, 0 stack) ----
__device__ __forceinline__ void md_cart_q_to_sh2(const float q[5], float p2[5]) {
    constexpr float S2 = 1.4142135623730950f, S15 = 1.2247448713915890f, S05 = 0.7071067811865475f;
    p2[0] = q[3] * S2; p2[1] = q[2] * S2; p2[2] = q[1] * S15; p2[3] = q[4] * S2;
    p2[4] = (-2.0f * q[0] - q[1]) * S05;
}
__device__ __forceinline__ void md_cart_q_to_sh2_bwd(const float dp2[5], float dq[5]) {
    constexpr float S2 = 1.4142135623730950f, S15 = 1.2247448713915890f, S05 = 0.7071067811865475f;
    dq[0] += -S2 * dp2[4];
    dq[1] += S15 * dp2[2] - S05 * dp2[4];
    dq[2] += S2 * dp2[1];
    dq[3] += S2 * dp2[0];
    dq[4] += S2 * dp2[3];
}
__device__ __forceinline__ float md_sel5(const float p[5], int idx) {
    return (idx == 0) ? p[0] : ((idx == 1) ? p[1] : ((idx == 2) ? p[2] : ((idx == 3) ? p[3] : p[4])));
}
__device__ __forceinline__ void md_add5(float p[5], int idx, float v) {
    if (idx == 0) p[0] += v; else if (idx == 1) p[1] += v; else if (idx == 2) p[2] += v; else if (idx == 3) p[3] += v; else p[4] += v;
}
__device__ __forceinline__ float md_q_frob(const float a[5], const float b[5]) {
    float az = -a[0] - a[1], bz = -b[0] - b[1];
    return a[0]*b[0] + a[1]*b[1] + az*bz + 2.0f*(a[2]*b[2] + a[3]*b[3] + a[4]*b[4]);
}
__device__ __forceinline__ void md_q_frob_bwd(float g, const float a[5], const float b[5], float da[5], float db[5]) {
    float az = -a[0] - a[1], bz = -b[0] - b[1];
    da[0] += g*(b[0]-bz); da[1] += g*(b[1]-bz); da[2] += 2.f*g*b[2]; da[3] += 2.f*g*b[3]; da[4] += 2.f*g*b[4];
    db[0] += g*(a[0]-az); db[1] += g*(a[1]-az); db[2] += 2.f*g*a[2]; db[3] += 2.f*g*a[3]; db[4] += 2.f*g*a[4];
}
__device__ __forceinline__ float md_vQv(const float va[3], const float Q[5], const float vb[3]) {
    return Q[0]*(va[0]*vb[0] - va[2]*vb[2]) + Q[1]*(va[1]*vb[1] - va[2]*vb[2])
         + Q[2]*(va[0]*vb[1] + va[1]*vb[0]) + Q[3]*(va[0]*vb[2] + va[2]*vb[0]) + Q[4]*(va[1]*vb[2] + va[2]*vb[1]);
}
__device__ __forceinline__ void md_vQv_bwd(float g, const float va[3], const float Q[5], const float vb[3],
                                           float dva[3], float dQ[5], float dvb[3]) {
    float qz = -Q[0] - Q[1];
    dQ[0] += g*(va[0]*vb[0] - va[2]*vb[2]); dQ[1] += g*(va[1]*vb[1] - va[2]*vb[2]);
    dQ[2] += g*(va[0]*vb[1] + va[1]*vb[0]); dQ[3] += g*(va[0]*vb[2] + va[2]*vb[0]); dQ[4] += g*(va[1]*vb[2] + va[2]*vb[1]);
    dva[0] += g*(Q[0]*vb[0] + Q[2]*vb[1] + Q[3]*vb[2]);
    dva[1] += g*(Q[2]*vb[0] + Q[1]*vb[1] + Q[4]*vb[2]);
    dva[2] += g*(Q[3]*vb[0] + Q[4]*vb[1] + qz  *vb[2]);
    dvb[0] += g*(Q[0]*va[0] + Q[2]*va[1] + Q[3]*va[2]);
    dvb[1] += g*(Q[2]*va[0] + Q[1]*va[1] + Q[4]*va[2]);
    dvb[2] += g*(Q[3]*va[0] + Q[4]*va[1] + qz  *va[2]);
}
__device__ __forceinline__ float md_trQ3(const float Q[5]) {
    float q0 = Q[0], q1 = Q[1], q2 = Q[2], q3 = Q[3], q4 = Q[4], qz = -q0 - q1;
    return 3.0f*(q0*q1*qz + (q0+q1)*q2*q2 - q1*q3*q3 - q0*q4*q4) + 6.0f*q2*q3*q4;
}
__device__ __forceinline__ void md_trQ3_bwd(float g, const float Q[5], float dQ[5]) {
    float q0 = Q[0], q1 = Q[1], q2 = Q[2], q3 = Q[3], q4 = Q[4];
    dQ[0] += g * 3.0f * (-q1*q1 - 2.0f*q0*q1 + q2*q2 - q4*q4);
    dQ[1] += g * 3.0f * (-q0*q0 - 2.0f*q0*q1 + q2*q2 - q3*q3);
    dQ[2] += g * 6.0f * ((q0+q1)*q2 + q3*q4);
    dQ[3] += g * 6.0f * (-q1*q3 + q2*q4);
    dQ[4] += g * 6.0f * (-q0*q4 + q2*q3);
}
__device__ __forceinline__ void md_q_mul_v(const float Q[5], const float v[3], float out[3]) {
    float qz = -Q[0] - Q[1];
    out[0] = Q[0]*v[0] + Q[2]*v[1] + Q[3]*v[2];
    out[1] = Q[2]*v[0] + Q[1]*v[1] + Q[4]*v[2];
    out[2] = Q[3]*v[0] + Q[4]*v[1] + qz  *v[2];
}
__device__ __forceinline__ void md_q_mul_v_bwd(const float dout[3], const float Q[5], const float v[3], float dQ[5], float dv[3]) {
    float qz = -Q[0] - Q[1];
    dQ[0] += dout[0]*v[0] - dout[2]*v[2]; dQ[1] += dout[1]*v[1] - dout[2]*v[2];
    dQ[2] += dout[0]*v[1] + dout[1]*v[0]; dQ[3] += dout[0]*v[2] + dout[2]*v[0]; dQ[4] += dout[1]*v[2] + dout[2]*v[1];
    dv[0] += dout[0]*Q[0] + dout[1]*Q[2] + dout[2]*Q[3];
    dv[1] += dout[0]*Q[2] + dout[1]*Q[1] + dout[2]*Q[4];
    dv[2] += dout[0]*Q[3] + dout[1]*Q[4] + dout[2]*qz;
}
__device__ __forceinline__ void md_sym0_vv(const float va[3], const float vb[3], float out[5]) {
    float dot3 = (va[0]*vb[0] + va[1]*vb[1] + va[2]*vb[2]) * (1.0f / 3.0f);
    out[0] = va[0]*vb[0] - dot3; out[1] = va[1]*vb[1] - dot3;
    out[2] = 0.5f*(va[0]*vb[1] + va[1]*vb[0]);
    out[3] = 0.5f*(va[0]*vb[2] + va[2]*vb[0]);
    out[4] = 0.5f*(va[1]*vb[2] + va[2]*vb[1]);
}
__device__ __forceinline__ void md_sym0_vv_bwd(const float dout[5], const float va[3], const float vb[3], float dva[3], float dvb[3]) {
    float t = -(dout[0] + dout[1]) * (1.0f / 3.0f);
    float m00 = dout[0] + t, m11 = dout[1] + t, m22 = t;
    float m01 = 0.5f*dout[2], m02 = 0.5f*dout[3], m12 = 0.5f*dout[4];
    dva[0] += m00*vb[0] + m01*vb[1] + m02*vb[2]; dva[1] += m01*vb[0] + m11*vb[1] + m12*vb[2]; dva[2] += m02*vb[0] + m12*vb[1] + m22*vb[2];
    dvb[0] += m00*va[0] + m01*va[1] + m02*va[2]; dvb[1] += m01*va[0] + m11*va[1] + m12*va[2]; dvb[2] += m02*va[0] + m12*va[1] + m22*va[2];
}

// ============================================================================
// Compact Per-Atom Stage-1 Projected State (312 B for L3 / 200 B for L2)
// ============================================================================
// G1_0: [N, 12] (stride 12 = 4*3; uses 4*cg_eff)
// V1  : [N, 18] (3*6: V1[d*6 + k])
// Q1  : [N, 20] (5*4: Q1[c*4 + k])
// O1  : [N, 28] (7*4: O1[m*4 + k])
// dG1 : [N, CG_EFF, M1] (slice-major for contiguous 180 B L1/L2 gather in k_s1_edge_bwd!)

// ============================================================================
// 1. k_s1_edge_fwd: 64 thr (4 atoms/CTA, 16 lanes/atom), 12,288 B SMEM union,
//    0 SMEM atomics, fused Pv1/Pq1/Po1 projections + ZBL check!
// ============================================================================
template <int LMAX, int CG_EFF, bool USE_EZ>
__global__ void __launch_bounds__(64, 8) k_s1_edge_fwd(
    int N,
    const int* __restrict__ row1,
    const uint32_t* __restrict__ col1,         // (j << 5) | shift_code
    const float4* __restrict__ pos_s,          // .xyz = pos, .w = uint32_t(sp)
    const float4* __restrict__ shifts,
    const S1RadBin* __restrict__ rad1_lut,
    const FoldedAtomW* __restrict__ W,
    float* __restrict__ G1_0_out,              // [N, 4*CG_EFF]
    float* __restrict__ V1_out,                // [N, 18]
    float* __restrict__ Q1_out,                // [N, 20]
    float* __restrict__ O1_out,                // [N, 28] (null if LMAX==2)
    float* __restrict__ Ezbl_out,              // [N]
    float* __restrict__ sw_out,                // [N]
    float* __restrict__ dsw_fac_out,           // [N]
    int*   __restrict__ d_has_zbl)             // [1] device flag (set to 1 if any Ezbl>0)
{
    constexpr int M1     = (LMAX == 3) ? 45 : 31;
    constexpr int M1_STR = (LMAX == 3) ? 46 : 32; // slot [M1] holds spj_loc -> 11,776 B (L=3) / 8,192 B (L=2) = 8 blk/SM!
    constexpr int N_TOT  = M1 * CG_EFF;
    constexpr int N_ACC  = (N_TOT + 15) / 16;  // <= 9 registers/lane!

    // Per-atom SMEM union: 16 x M1_STR floats -> 4 atoms = 11,776 B (L3) / 8,192 B (L2) (<= 12,288 B = 8 blk/SM!)
    union AtomSmem {
        struct {
            float A[16][M1_STR];
        } tile;
        float G1[M1][CG_EFF];
    };
    __shared__ AtomSmem sm_a[4];

    const int a_slot = threadIdx.x >> 4;   // 0..3
    const int k      = threadIdx.x & 15;   // 0..15
    const int i      = (blockIdx.x << 2) + a_slot;
    const bool valid = (i < N);
    if (((blockIdx.x << 2) + (a_slot & ~1)) >= N) return;

    float4 ri = valid ? __ldg(&pos_s[i]) : make_float4(0.f, 0.f, 0.f, 0.f);
    int spi   = valid ? (int)__float_as_uint(ri.w) : 0;
    const bool live_i = valid && (spi < d_S1.n_sp);
    if (valid && !live_i && k == 0) { Ezbl_out[i] = 0.f; sw_out[i] = 1.f; dsw_fac_out[i] = 0.f; }
    const int mask_l2 = live_i ? md_mask_l2(spi) : 0;
    const int e_beg = live_i ? __ldg(&row1[i]) : 0;
    const int e_end = live_i ? __ldg(&row1[i + 1]) : 0;
    const int n_ed  = e_end - e_beg;
    const int n0    = __shfl_sync(TCU_FULL, n_ed, 0);
    const int n1    = __shfl_sync(TCU_FULL, n_ed, 16);
    const int max_ed = (n0 > n1) ? n0 : n1;

    float acc[N_ACC];
    int m_q[N_ACC], c_q[N_ACC];
    #pragma unroll
    for (int q = 0; q < N_ACC; ++q) {
        acc[q] = 0.0f;
        int idx = k + (q << 4);
        m_q[q] = (idx < N_TOT) ? (idx / CG_EFF) : 0;
        c_q[q] = (idx < N_TOT) ? (idx - m_q[q] * CG_EFF) : -1;
    }
    float ez_lane = 0.0f;

    const float rc1_2 = d_S1.rc1_2;
    const float c_a1 = d_S1.c_a1, c_u1 = d_S1.c_u1;
    const bool zbl_on = (d_S1.zbl_on != 0);
    const float zbl_rmax2 = d_S1.zbl_rmax2;

    for (int off = 0; off < max_ed; off += 16) {
        int cnt = n_ed - off;
        if (cnt < 0) cnt = 0;
        if (cnt > 16) cnt = 16;
        int eb = e_beg + off;
        int spj_loc = -1;
        if (live_i && k < cnt) {
            uint32_t eid = __ldg(&col1[eb + k]);
            int j  = (int)(eid >> 5);
            int sc = (int)(eid & 31u);
            float4 rj = __ldg(&pos_s[j]);
            float4 sh = __ldg(&shifts[sc]);
            float dx = (rj.x + sh.x) - ri.x;
            float dy = (rj.y + sh.y) - ri.y;
            float dz = (rj.z + sh.z) - ri.z;
            float r2 = dx*dx + dy*dy + dz*dz;
            if (r2 > 1e-12f && r2 < rc1_2) {
                int spj = (int)__float_as_uint(rj.w);
                spj_loc = spj;
                float invr = rsqrtf(r2);
                if (zbl_on && r2 < zbl_rmax2) {
                    float rs = W->zbl_rs[spi][spj];
                    if (r2 < rs * rs) {
                        float v, dv;
                        md_zbl_pair(r2 * invr, invr, W->zbl_zz[spi][spj], W->zbl_au[spi][spj], rs, v, dv);
                        ez_lane += v;
                    }
                }
                float ux = dx * invr, uy = dy * invr, uz = dz * invr;
                float q  = md_rcp_nr(fmaf(c_a1, r2, 1.0f));
                float xf = (c_u1 * r2) * q;
                int lk   = min(max((int)xf, 0), LUT_NI - 1);
                float xi = xf - (float)lk;

                const S1RadBin* bin = &rad1_lut[(size_t)sym_pair(spi, spj) * LUT_NI + lk];
                float* dst = sm_a[a_slot].tile.A[k];

                float p0, p1, p2, p3;
                md_eval_h2_val(__ldg(&bin->p[0]), xi, p0, p1);
                md_eval_h2_val(__ldg(&bin->p[1]), xi, p2, p3);
                dst[0] = p0; dst[1] = p1; dst[2] = p2; dst[3] = p3;

                float p4, p5, p6, p7;
                md_eval_h2_val(__ldg(&bin->p[2]), xi, p4, p5);
                md_eval_h2_val(__ldg(&bin->p[3]), xi, p6, p7);
                dst[4]  = p4*ux; dst[5]  = p4*uy; dst[6]  = p4*uz;
                dst[7]  = p5*ux; dst[8]  = p5*uy; dst[9]  = p5*uz;
                dst[10] = p6*ux; dst[11] = p6*uy; dst[12] = p6*uz;
                dst[13] = p7*ux; dst[14] = p7*uy; dst[15] = p7*uz;

                if (mask_l2) {
                    float qxx = ux*ux - (1.0f/3.0f), qyy = uy*uy - (1.0f/3.0f);
                    float qxy = ux*uy, qxz = ux*uz, qyz = uy*uz;
                    float p8, p9, p10, p11, p12, p13;
                    md_eval_h2_val(__ldg(&bin->p[4]), xi, p8, p9);
                    md_eval_h2_val(__ldg(&bin->p[5]), xi, p10, p11);
                    dst[16] = p8*qxx;  dst[17] = p8*qyy;  dst[18] = p8*qxy;  dst[19] = p8*qxz;  dst[20] = p8*qyz;
                    dst[21] = p9*qxx;  dst[22] = p9*qyy;  dst[23] = p9*qxy;  dst[24] = p9*qxz;  dst[25] = p9*qyz;
                    dst[26] = p10*qxx; dst[27] = p10*qyy; dst[28] = p10*qxy; dst[29] = p10*qxz; dst[30] = p10*qyz;
                    if constexpr (LMAX == 3) {
                        md_eval_h2_val(__ldg(&bin->p[6]), xi, p12, p13);
                        float y3[7];
                        md_eval_sh3_val(ux, uy, uz, y3);
                        #pragma unroll
                        for (int m = 0; m < 7; ++m) {
                            dst[31 + m] = p11 * y3[m];
                            dst[38 + m] = p12 * y3[m];
                        }
                    }
                }
            }
        }
        sm_a[a_slot].tile.A[k][M1] = __int_as_float(spj_loc);
        __syncwarp();

        if (live_i && cnt > 0) {
            for (int t = 0; t < cnt; ++t) {
                const float* av = sm_a[a_slot].tile.A[t];
                int spj = __float_as_int(av[M1]);
                if (spj < 0) continue;
                if constexpr (USE_EZ) {
                    float ez0 = W->ez[spj][0];
                    float ez1 = (CG_EFF > 1) ? W->ez[spj][1] : 0.f;
                    float ez2 = (CG_EFF > 2) ? W->ez[spj][2] : 0.f;
                    float ez3 = (CG_EFF > 3) ? W->ez[spj][3] : 0.f;
                    #pragma unroll
                    for (int q = 0; q < N_ACC; ++q) {
                        int c = c_q[q];
                        if (c >= 0 && (mask_l2 || m_q[q] < 16)) {
                            float ezc = (c == 0) ? ez0 : ((c == 1) ? ez1 : ((c == 2) ? ez2 : ez3));
                            acc[q] = fmaf(av[m_q[q]], ezc, acc[q]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < N_ACC; ++q) {
                        if (c_q[q] == spj && (mask_l2 || m_q[q] < 16)) acc[q] += av[m_q[q]];
                    }
                }
            }
        }
        __syncwarp();
    }

    // ZBL reduction across 16 lanes (all 32 warp lanes active!)
    ez_lane += __shfl_xor_sync(TCU_FULL, ez_lane, 8);
    ez_lane += __shfl_xor_sync(TCU_FULL, ez_lane, 4);
    ez_lane += __shfl_xor_sync(TCU_FULL, ez_lane, 2);
    ez_lane += __shfl_xor_sync(TCU_FULL, ez_lane, 1);
    if (live_i && k == 0) {
        Ezbl_out[i] = ez_lane;
        if (ez_lane > 0.0f) {
            float x = ez_lane * W->inv_z_c;
            float sw, dsw;
            if (x >= 1.0f) { sw = 0.0f; dsw = 0.0f; }
            else {
                float x2 = x * x, x3 = x2 * x;
                sw  = 1.0f - 10.0f*x3 + 15.0f*x3*x - 6.0f*x3*x2;
                dsw = (-30.0f*x2 + 60.0f*x3 - 30.0f*x3*x) * W->inv_z_c;
            }
            sw_out[i] = sw; dsw_fac_out[i] = dsw;
            *d_has_zbl = 1;
        } else {
            sw_out[i] = 1.0f; dsw_fac_out[i] = 0.0f;
        }
    }

    // Reuse SMEM union to store G1[m][c] and fuse Pv1 / Pq1 / Po1 projections!
    if (live_i) {
        #pragma unroll
        for (int q = 0; q < N_ACC; ++q) {
            int idx = k + (q << 4);
            if (idx < N_TOT) {
                int m = idx / CG_EFF, c = idx - m * CG_EFF;
                sm_a[a_slot].G1[m][c] = (mask_l2 || m < 16) ? acc[q] : 0.0f;
            }
        }
    }
    __syncwarp();

    if (!live_i) return;

    // 1. Store G1_0 [4*CG_EFF] (<= 16 -> single pass!)
    if (k < 4 * CG_EFF) {
        int r = k / CG_EFF, c = k - r * CG_EFF;
        G1_0_out[(size_t)i * (4 * CG_EFF) + k] = sm_a[a_slot].G1[r][c];
    }
    // 2. Project V1 [3][6] = 18 floats
    for (int idx = k; idx < 18; idx += 16) {
        int d = idx / KV1, kv = idx - d * KV1;
        float s = 0.0f;
        #pragma unroll
        for (int r = 0; r < R1_1; ++r) {
            #pragma unroll
            for (int c = 0; c < CG_EFF; ++c)
                s = fmaf(sm_a[a_slot].G1[4 + 3 * r + d][c], W->Pv1[spi][kv][r * CG_EFF + c], s);
        }
        V1_out[(size_t)i * 18 + idx] = s;
    }
    // 3. Project Q1 [5][4] = 20 floats
    for (int idx = k; idx < 20; idx += 16) {
        float s = 0.0f;
        if (mask_l2) {
            int dc = idx / KQ1, kq = idx - dc * KQ1;
            #pragma unroll
            for (int r = 0; r < R1_2; ++r) {
                #pragma unroll
                for (int c = 0; c < CG_EFF; ++c)
                    s = fmaf(sm_a[a_slot].G1[16 + 5 * r + dc][c], W->Pq1[spi][kq][r * CG_EFF + c], s);
            }
        }
        Q1_out[(size_t)i * 20 + idx] = s;
    }
    // 4. Project O1 [7][4] = 28 floats (LMAX == 3)
    if constexpr (LMAX == 3) {
        for (int idx = k; idx < 28; idx += 16) {
            float s = 0.0f;
            if (mask_l2) {
                int dm = idx / KO1, ko = idx - dm * KO1;
                #pragma unroll
                for (int r = 0; r < R1_3; ++r) {
                    #pragma unroll
                    for (int c = 0; c < CG_EFF; ++c)
                        s = fmaf(sm_a[a_slot].G1[31 + 7 * r + dm][c], W->Po1[spi][ko][r * CG_EFF + c], s);
                }
            }
            O1_out[(size_t)i * 28 + idx] = s;
        }
    }
}

// ============================================================================
// 2. k_s1_atom_fwd: 128 thr, 0 B SMEM, 0 B STACK, 100% float4 __ldg warp-broadcast!
//    Streams invariants directly into register-resident pre1[H1] (25x faster!)
// ============================================================================
__device__ __forceinline__ uint4 md_s1_pack_h8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7)
{
    __half2 h0 = __floats2half2_rn(f0, f1), h1 = __floats2half2_rn(f2, f3);
    __half2 h2 = __floats2half2_rn(f4, f5), h3 = __floats2half2_rn(f6, f7);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ void md_s1_unpack_u4(uint4 u, float sc, float out[8]) {
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    out[0] = f0.x * sc; out[1] = f0.y * sc; out[2] = f1.x * sc; out[3] = f1.y * sc;
    out[4] = f2.x * sc; out[5] = f2.y * sc; out[6] = f3.x * sc; out[7] = f3.y * sc;
}

template <int LMAX, int CG_EFF, int H1>
__global__ void __launch_bounds__(128, 3) k_s1_atom_fwd(
    int N, int N_stride,
    const float4* __restrict__ pos_s,
    const FoldedAtomW* __restrict__ W,
    const float* __restrict__ G1_0,
    const float* __restrict__ V1_in,
    const float* __restrict__ Q1_in,
    const float* __restrict__ O1_in,
    const float* __restrict__ Glong_in,  // [N, CG_EFF, 4] (float4 per c) or nullptr
    float* __restrict__ pre1_out,        // [H1, N_stride] SoA (100% coalesced!)
    float* __restrict__ E1_out,          // [N]
    float* __restrict__ B_f32_out,       // [16, N_stride] SoA (100% coalesced!)
    uint4* __restrict__ B_f16_out)       // [N * 2] (32 B/atom for Stage-2 TC!)
{
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= N) return;
    const int sp = (int)__float_as_uint(__ldg(&pos_s[i]).w);
    if (sp >= d_S1.n_sp) {
        E1_out[i] = 0.0f;
        B_f16_out[2 * i + 0] = make_uint4(0u, 0u, 0u, 0u);
        B_f16_out[2 * i + 1] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    float pre1[H1];
    {
        const float4* b4 = reinterpret_cast<const float4*>(W->b1_1[sp]);
        #pragma unroll
        for (int q = 0; q < H1 / 4; ++q) {
            float4 bv = __ldg(b4 + q);
            pre1[4*q + 0] = bv.x; pre1[4*q + 1] = bv.y; pre1[4*q + 2] = bv.z; pre1[4*q + 3] = bv.w;
        }
    }

    int p_idx = 0;
    const float* w1_sp = &W->W1_1[sp][0][0];
    auto emit = [&](float val) {
        const float4* wp = reinterpret_cast<const float4*>(w1_sp + (size_t)p_idx * S1_H_MAX);
        ++p_idx;
        #pragma unroll
        for (int q = 0; q < H1 / 4; ++q) {
            float4 w = __ldg(wp + q);
            pre1[4*q + 0] = fmaf(val, w.x, pre1[4*q + 0]);
            pre1[4*q + 1] = fmaf(val, w.y, pre1[4*q + 1]);
            pre1[4*q + 2] = fmaf(val, w.z, pre1[4*q + 2]);
            pre1[4*q + 3] = fmaf(val, w.w, pre1[4*q + 3]);
        }
    };

    const float* g0p = G1_0  + (size_t)i * (4 * CG_EFF);
    const float* v1p = V1_in + (size_t)i * 18;
    const float* q1p = Q1_in + (size_t)i * 20;
    const float* o1p = (LMAX == 3) ? (O1_in + (size_t)i * 28) : nullptr;

    auto load_v = [&](int a, float out[3]) {
        out[0] = __ldg(&v1p[0*6+a]); out[1] = __ldg(&v1p[1*6+a]); out[2] = __ldg(&v1p[2*6+a]);
    };
    auto load_q = [&](int a, float out[5]) {
        #pragma unroll
        for (int c = 0; c < 5; ++c) out[c] = __ldg(&q1p[c * 4 + a]);
    };

    const int mask_l2 = md_mask_l2(sp);
    // 1. l=0 scalars (4 * CG_EFF)
    #pragma unroll 1
    for (int k = 0; k < 4 * CG_EFF; ++k) emit(__ldg(&g0p[k]));
    // 2. v[a] . v[b] (21)
    #pragma unroll 1
    for (int a = 0; a < KV1; ++a) {
        float va[3]; load_v(a, va);
        #pragma unroll 1
        for (int b = a; b < KV1; ++b) {
            float vb[3]; load_v(b, vb);
            emit(fmaf(va[0], vb[0], fmaf(va[1], vb[1], va[2]*vb[2])));
        }
    }
    if (mask_l2) {
        // 3. q_frob(q[a], q[b]) (10)
        #pragma unroll 1
        for (int a = 0; a < KQ1; ++a) {
            float qa[5]; load_q(a, qa);
            #pragma unroll 1
            for (int b = a; b < KQ1; ++b) {
                float qb[5]; load_q(b, qb);
                emit(md_q_frob(qa, qb));
            }
        }
        // 4. vQv(v[k], q[k], v[k]) (4)
        #pragma unroll 1
        for (int k = 0; k < KQ1; ++k) { float vk[3], qk[5]; load_v(k, vk); load_q(k, qk); emit(md_vQv(vk, qk, vk)); }
        // 5. Cross vQv (4)
        #pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            float va[3], qb[5], vc[3]; load_v(k, va); load_q(k, qb); load_v((k & 1) ? 5 : 4, vc);
            emit(md_vQv(va, qb, vc));
        }
        // 6. trQ3(q[k]) (4)
        #pragma unroll 1
        for (int k = 0; k < KQ1; ++k) { float qk[5]; load_q(k, qk); emit(md_trQ3(qk)); }

        // 7. L=3 invariants (10 + 6 + 6 = 22) — HOISTED g123/g233 loops (6x fewer iterations!)
        if constexpr (LMAX == 3) {
            #pragma unroll 1
            for (int a = 0; a < KO1; ++a)
                #pragma unroll 1
                for (int b = a; b < KO1; ++b) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int m = 0; m < 7; ++m) acc = fmaf(__ldg(&o1p[m*4+a]), __ldg(&o1p[m*4+b]), acc);
                    emit(acc);
                }
            float p2_all[4][5];
            #pragma unroll
            for (int iq = 0; iq < 4; ++iq) {
                float qk[5]; load_q(iq, qk); md_cart_q_to_sh2(qk, p2_all[iq]);
            }
            float a123_0 = 0.f, a123_1 = 0.f, a123_2 = 0.f, a123_3 = 0.f, a123_4 = 0.f, a123_5 = 0.f;
            #pragma unroll 1
            for (int g = 0; g < c_md_ng123; ++g) {
                int idx = c_md_g123_idx[g];
                int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                float w = c_md_g123_val[g];
                const float* vr = v1p + m1 * 6;
                const float* orow = o1p + m3 * 4;
                float q0 = md_sel5(p2_all[0], m2), q1 = md_sel5(p2_all[1], m2);
                float q2 = md_sel5(p2_all[2], m2), q3 = md_sel5(p2_all[3], m2);
                float o0 = __ldg(&orow[0]), o1 = __ldg(&orow[1]), o2 = __ldg(&orow[2]), o3 = __ldg(&orow[3]);
                a123_0 = fmaf(w * __ldg(&vr[0]) * q0, o0, a123_0);
                a123_1 = fmaf(w * __ldg(&vr[1]) * q1, o1, a123_1);
                a123_2 = fmaf(w * __ldg(&vr[2]) * q2, o2, a123_2);
                a123_3 = fmaf(w * __ldg(&vr[3]) * q3, o3, a123_3);
                a123_4 = fmaf(w * __ldg(&vr[4]) * q0, o1, a123_4);
                a123_5 = fmaf(w * __ldg(&vr[5]) * q2, o3, a123_5);
            }
            emit(a123_0); emit(a123_1); emit(a123_2); emit(a123_3); emit(a123_4); emit(a123_5);

            float a233_0 = 0.f, a233_1 = 0.f, a233_2 = 0.f, a233_3 = 0.f, a233_4 = 0.f, a233_5 = 0.f;
            #pragma unroll 1
            for (int g = 0; g < c_md_ng233; ++g) {
                int idx = c_md_g233_idx[g];
                int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                float w = c_md_g233_val[g];
                const float* o_a = o1p + m2 * 4;
                const float* o_b = o1p + m3 * 4;
                float q0 = md_sel5(p2_all[0], m1), q1 = md_sel5(p2_all[1], m1);
                float q2 = md_sel5(p2_all[2], m1), q3 = md_sel5(p2_all[3], m1);
                float oa0 = __ldg(&o_a[0]), oa1 = __ldg(&o_a[1]), oa2 = __ldg(&o_a[2]), oa3 = __ldg(&o_a[3]);
                float ob0 = __ldg(&o_b[0]), ob1 = __ldg(&o_b[1]), ob2 = __ldg(&o_b[2]), ob3 = __ldg(&o_b[3]);
                a233_0 = fmaf(w * q0 * oa0, ob0, a233_0);
                a233_1 = fmaf(w * q1 * oa1, ob1, a233_1);
                a233_2 = fmaf(w * q2 * oa2, ob2, a233_2);
                a233_3 = fmaf(w * q3 * oa3, ob3, a233_3);
                a233_4 = fmaf(w * q0 * oa0, ob1, a233_4);
                a233_5 = fmaf(w * q1 * oa2, ob3, a233_5);
            }
            emit(a233_0); emit(a233_1); emit(a233_2); emit(a233_3); emit(a233_4); emit(a233_5);
        }
    } else {
        p_idx += (LMAX == 3) ? (22 + 22) : 22;
    }

    // 8. Optional Two-Scale Long scalars appended to tail of in1 ([N, CG_EFF, 4] -> r*CG_EFF + c)
    if (d_S1.n_long > 0 && Glong_in) {
        const float* glp = Glong_in + (size_t)i * (4 * CG_EFF);
        #pragma unroll 1
        for (int r = 0; r < 4; ++r)
            #pragma unroll 1
            for (int c = 0; c < CG_EFF; ++c) emit(__ldg(&glp[c * 4 + r]));
    }

    // Store pre1[H1] to SoA [H1, N_stride] -> 100% coalesced 128B writes & 0 B stack!
    #pragma unroll
    for (int q = 0; q < H1 / 4; ++q) {
        pre1_out[(size_t)(4*q + 0) * N_stride + i] = pre1[4*q + 0];
        pre1_out[(size_t)(4*q + 1) * N_stride + i] = pre1[4*q + 1];
        pre1_out[(size_t)(4*q + 2) * N_stride + i] = pre1[4*q + 2];
        pre1_out[(size_t)(4*q + 3) * N_stride + i] = pre1[4*q + 3];
    }

    // Read L1-hot SoA pre1_out so pre1[H1] never gets dynamically indexed!
    float z1[25];
    #pragma unroll
    for (int o = 0; o < 25; ++o) z1[o] = __ldg(&W->b1_2[sp][o]);
    #pragma unroll 1
    for (int h = 0; h < H1; ++h) {
        float pv = pre1_out[(size_t)h * N_stride + i];
        float hv = pv * md_rcp_nr(1.0f + expf(-pv));
        const float* wh = W->W1_2[sp][h];
        #pragma unroll
        for (int o = 0; o < 25; ++o) z1[o] = fmaf(__ldg(&wh[o]), hv, z1[o]);
    }
    E1_out[i] = z1[0];

    // Equivariant Multipole Packet B_raw[0..14] + soft-bound -> B_f32[16] & B_f16[16]
    float v0[3], v1[3], q0[5], ev6[3], eq4[5], eq5[5];
    load_v(0, v0); load_v(1, v1); load_q(0, q0);
    md_q_mul_v(q0, v0, ev6);
    md_sym0_vv(v0, v0, eq4);
    md_sym0_vv(v0, v1, eq5);

    float br[15];
    float r2 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float xv = ((c == sp) ? 1.0f : 0.0f) + z1[1 + c];
        br[c] = xv; r2 = fmaf(xv, xv, r2);
    }
    #pragma unroll
    for (int vc = 0; vc < 2; ++vc) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            float av = z1[5 + vc * 7 + 6] * ev6[d];
            #pragma unroll
            for (int k = 0; k < 6; ++k) av = fmaf(z1[5 + vc * 7 + k], __ldg(&v1p[d * 6 + k]), av);
            br[4 + 3 * vc + d] = av;
            r2 = fmaf(av, av, r2);
        }
    }
    float Q0[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        float av = z1[19 + 4] * eq4[c] + z1[19 + 5] * eq5[c];
        #pragma unroll
        for (int k = 0; k < 4; ++k) av = fmaf(z1[19 + k], __ldg(&q1p[c * 4 + k]), av);
        Q0[c] = av; br[10 + c] = av;
    }
    r2 += md_q_frob(Q0, Q0);

    float sb = rsqrtf(fmaf(r2, d_S1.inv_bmax2, 1.0f));
    float bf[16];
    #pragma unroll
    for (int n = 0; n < 15; ++n) bf[n] = sb * br[n];
    bf[15] = 1.0f;

    // Write B_f32 to SoA [16, N_stride] (100% coalesced 128B transactions!)
    #pragma unroll
    for (int n = 0; n < 16; ++n) B_f32_out[(size_t)n * N_stride + i] = bf[n];

    B_f16_out[2 * i + 0] = md_s1_pack_h8(bf[0], bf[1], bf[2], bf[3], bf[4], bf[5], bf[6], bf[7]);
    B_f16_out[2 * i + 1] = md_s1_pack_h8(bf[8], bf[9], bf[10], bf[11], bf[12], bf[13], bf[14], bf[15]);
}

// ============================================================================
// 3. k_s1_atom_bwd: 64 thr, ZERO global staging, SoA pre1/dH1_s2, W1_2_T float4,
//    AND warp-transposed 100% coalesced FP16 uint4 dG1_h16_out (15x less DRAM write!)
// ============================================================================
template <int LMAX, int CG_EFF, int H1>
__global__ void __launch_bounds__(64, 4) k_s1_atom_bwd(
    int N, int N_stride,
    const float4* __restrict__ pos_s,
    const FoldedAtomW* __restrict__ W,
    const float* __restrict__ V1_in,
    const float* __restrict__ Q1_in,
    const float* __restrict__ O1_in,
    const float* __restrict__ pre1_in,        // [H1, N_stride] SoA!
    const float* __restrict__ sw_in,
    const float* __restrict__ dB_tot_in,      // [N, 16] from Stage-2 bwd
    const float* __restrict__ dH1_s2_in,      // [H1, N_stride] SoA (or nullptr)
    const float* __restrict__ dGlong_s2_in,   // [N, CG_EFF, 4] from Stage-2 atom (or nullptr)
    uint4* __restrict__ dG1_h16_out,          // [CG_EFF, N, M1_U4] scaled FP16 uint4!
    float* __restrict__ dGlong_tot_out)       // [N, CG_EFF, 4] or nullptr
{
    constexpr int M1 = (LMAX == 3) ? 45 : 31;
    constexpr int M1_U4 = (LMAX == 3) ? 6 : 4;
    constexpr int GRAD_STR = (LMAX == 3) ? 67 : 39;
    __shared__ float sm_g[64][GRAD_STR];
    __shared__ uint4 sm_out[2][32 * M1_U4];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int i_warp0 = blockIdx.x * 64 + (wid << 5);
    const int i = i_warp0 + lane;
    const int sp = (i < N) ? (int)__float_as_uint(__ldg(&pos_s[i]).w) : 999;
    const bool live = (i < N) && (sp < d_S1.n_sp);

    float* dV1 = &sm_g[tid][0];   // [18]
    float* dQ1 = &sm_g[tid][18];  // [20]
    float* dO1 = (LMAX == 3) ? &sm_g[tid][38] : nullptr; // [28]
    float dG1_0[4][CG_EFF];
    const int mask_l2 = live ? md_mask_l2(sp) : 0;

    if (live) {
        #pragma unroll 4
        for (int k = 0; k < ((LMAX == 3) ? 66 : 38); ++k) sm_g[tid][k] = 0.0f;

        const float* v1p = V1_in + (size_t)i * 18;
        const float* q1p = Q1_in + (size_t)i * 20;
        const float* o1p = (LMAX == 3) ? (O1_in + (size_t)i * 28) : nullptr;
        const float* dbp = dB_tot_in + (size_t)i * 16;
        const float  sw  = __ldg(&sw_in[i]);

        auto load_v = [&](int a, float out[3]) {
            out[0] = __ldg(&v1p[0*6+a]); out[1] = __ldg(&v1p[1*6+a]); out[2] = __ldg(&v1p[2*6+a]);
        };
        auto load_q = [&](int a, float out[5]) {
            #pragma unroll
            for (int c = 0; c < 5; ++c) out[c] = __ldg(&q1p[c * 4 + a]);
        };

        // Scope 1: Recompute z1 -> soft-bound bwd -> packet bwd -> register-resident dpre1[H1] (0 B STACK!)
        float dpre1[H1];
        {
            float z1[25];
            #pragma unroll
            for (int o = 0; o < 25; ++o) z1[o] = __ldg(&W->b1_2[sp][o]);
            #pragma unroll 1
            for (int h = 0; h < H1; ++h) {
                float pv = __ldg(&pre1_in[(size_t)h * N_stride + i]);
                float hv = pv * md_rcp_nr(1.0f + expf(-pv));
                const float* wh = W->W1_2[sp][h];
                #pragma unroll
                for (int o = 1; o < 25; ++o) z1[o] = fmaf(__ldg(&wh[o]), hv, z1[o]);
            }

            float v0[3], v1[3], q0[5], ev6[3], eq4[5], eq5[5];
            load_v(0, v0); load_v(1, v1); load_q(0, q0);
            md_q_mul_v(q0, v0, ev6);
            md_sym0_vv(v0, v0, eq4);
            md_sym0_vv(v0, v1, eq5);

            float br[15], Q0[5];
            float r2 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) { float xv = ((c == sp) ? 1.0f : 0.0f) + z1[1 + c]; br[c] = xv; r2 = fmaf(xv, xv, r2); }
            #pragma unroll
            for (int vc = 0; vc < 2; ++vc)
                #pragma unroll
                for (int d = 0; d < 3; ++d) {
                    float av = z1[5 + vc * 7 + 6] * ev6[d];
                    #pragma unroll
                    for (int k = 0; k < 6; ++k) av = fmaf(z1[5 + vc * 7 + k], __ldg(&v1p[d * 6 + k]), av);
                    br[4 + 3 * vc + d] = av; r2 = fmaf(av, av, r2);
                }
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                float av = z1[19 + 4] * eq4[c] + z1[19 + 5] * eq5[c];
                #pragma unroll
                for (int k = 0; k < 4; ++k) av = fmaf(z1[19 + k], __ldg(&q1p[c * 4 + k]), av);
                Q0[c] = av; br[10 + c] = av;
            }
            r2 += md_q_frob(Q0, Q0);

            float sb = rsqrtf(fmaf(r2, d_S1.inv_bmax2, 1.0f));
            float db_dot = 0.0f;
            #pragma unroll
            for (int n = 0; n < 15; ++n) db_dot = fmaf(__ldg(&dbp[n]), br[n], db_dot);
            float dr2 = -0.5f * sb * sb * sb * d_S1.inv_bmax2 * db_dot;

            float dbr[15];
            #pragma unroll
            for (int n = 0; n < 10; ++n) dbr[n] = fmaf(2.0f * dr2, br[n], sb * __ldg(&dbp[n]));
            float dQ0[5];
            #pragma unroll
            for (int c = 0; c < 5; ++c) dQ0[c] = sb * __ldg(&dbp[10 + c]);
            md_q_frob_bwd(dr2, Q0, Q0, dQ0, dQ0);
            #pragma unroll
            for (int c = 0; c < 5; ++c) dbr[10 + c] = dQ0[c];

            float dz1[25];
            dz1[0] = sw;
            #pragma unroll
            for (int c = 0; c < 4; ++c) dz1[1 + c] = dbr[c];

            float dev6[3] = {};
            #pragma unroll
            for (int vc = 0; vc < 2; ++vc) {
                #pragma unroll
                for (int k = 0; k < 7; ++k) dz1[5 + vc * 7 + k] = 0.0f;
                #pragma unroll
                for (int d = 0; d < 3; ++d) {
                    float g = dbr[4 + 3 * vc + d];
                    #pragma unroll
                    for (int k = 0; k < 6; ++k) {
                        dz1[5 + vc * 7 + k] = fmaf(g, __ldg(&v1p[d * 6 + k]), dz1[5 + vc * 7 + k]);
                        dV1[d * 6 + k]      = fmaf(g, z1[5 + vc * 7 + k], dV1[d * 6 + k]);
                    }
                    dz1[5 + vc * 7 + 6] = fmaf(g, ev6[d], dz1[5 + vc * 7 + 6]);
                    dev6[d]             = fmaf(g, z1[5 + vc * 7 + 6], dev6[d]);
                }
            }
            float dv0_t[3] = {}, dq0_t[5] = {};
            md_q_mul_v_bwd(dev6, q0, v0, dq0_t, dv0_t);
            #pragma unroll
            for (int d = 0; d < 3; ++d) dV1[d * 6 + 0] += dv0_t[d];
            #pragma unroll
            for (int c = 0; c < 5; ++c) dQ1[c * 4 + 0] += dq0_t[c];

            float deq4[5] = {}, deq5[5] = {};
            #pragma unroll
            for (int k = 0; k < 6; ++k) dz1[19 + k] = 0.0f;
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                float g = dbr[10 + c];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dz1[19 + k]    = fmaf(g, __ldg(&q1p[c * 4 + k]), dz1[19 + k]);
                    dQ1[c * 4 + k] = fmaf(g, z1[19 + k], dQ1[c * 4 + k]);
                }
                dz1[19 + 4] = fmaf(g, eq4[c], dz1[19 + 4]);
                dz1[19 + 5] = fmaf(g, eq5[c], dz1[19 + 5]);
                deq4[c] = g * z1[19 + 4];
                deq5[c] = g * z1[19 + 5];
            }
            float dv0a[3] = {}, dv0b[3] = {}, dv1b[3] = {};
            md_sym0_vv_bwd(deq4, v0, v0, dv0a, dv0a);
            md_sym0_vv_bwd(deq5, v0, v1, dv0b, dv1b);
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                dV1[d * 6 + 0] += dv0a[d] + dv0b[d];
                dV1[d * 6 + 1] += dv1b[d];
            }

            // Init dpre1[H1] from coalesced SoA dH1_s2_in, accumulate W1_2_T * dz1 via float4 __ldg!
            const bool has_dh1 = (d_S1.h1_skip != 0) && (dH1_s2_in != nullptr);
            #pragma unroll
            for (int q = 0; q < H1 / 4; ++q) {
                if (has_dh1) {
                    dpre1[4*q + 0] = __ldg(&dH1_s2_in[(size_t)(4*q + 0) * N_stride + i]);
                    dpre1[4*q + 1] = __ldg(&dH1_s2_in[(size_t)(4*q + 1) * N_stride + i]);
                    dpre1[4*q + 2] = __ldg(&dH1_s2_in[(size_t)(4*q + 2) * N_stride + i]);
                    dpre1[4*q + 3] = __ldg(&dH1_s2_in[(size_t)(4*q + 3) * N_stride + i]);
                } else {
                    dpre1[4*q + 0] = 0.f; dpre1[4*q + 1] = 0.f; dpre1[4*q + 2] = 0.f; dpre1[4*q + 3] = 0.f;
                }
            }
            const float* w12t_sp = &W->W1_2_T[sp][0][0];
            auto acc_o = [&](int o, float dzo) {
                const float4* wp = reinterpret_cast<const float4*>(w12t_sp + (size_t)o * S1_H_MAX);
                #pragma unroll
                for (int q = 0; q < H1 / 4; ++q) {
                    float4 w = __ldg(wp + q);
                    dpre1[4*q + 0] = fmaf(w.x, dzo, dpre1[4*q + 0]);
                    dpre1[4*q + 1] = fmaf(w.y, dzo, dpre1[4*q + 1]);
                    dpre1[4*q + 2] = fmaf(w.z, dzo, dpre1[4*q + 2]);
                    dpre1[4*q + 3] = fmaf(w.w, dzo, dpre1[4*q + 3]);
                }
            };
            #pragma unroll
            for (int o = 0; o < 25; ++o) acc_o(o, dz1[o]);

            auto apply_dsilu = [&](int h, float& dp) {
                float pv = __ldg(&pre1_in[(size_t)h * N_stride + i]);
                float sig = md_rcp_nr(1.0f + expf(-pv));
                dp *= sig * fmaf(pv, 1.0f - sig, 1.0f);
            };
            #pragma unroll
            for (int q = 0; q < H1 / 4; ++q) {
                apply_dsilu(4*q + 0, dpre1[4*q + 0]); apply_dsilu(4*q + 1, dpre1[4*q + 1]);
                apply_dsilu(4*q + 2, dpre1[4*q + 2]); apply_dsilu(4*q + 3, dpre1[4*q + 3]);
            }
        }

        // Scope 2: Compute din1[p] ON THE FLY via coalesced float4 __ldg (ZERO s_din SMEM!)
        int p_idx = 0;
        const float* w1_sp = &W->W1_1[sp][0][0];
        auto next_din1 = [&]() -> float {
            const float4* wp = reinterpret_cast<const float4*>(w1_sp + (size_t)p_idx * S1_H_MAX);
            ++p_idx;
            float s = 0.0f;
            #pragma unroll
            for (int q = 0; q < H1 / 4; ++q) {
                float4 w = __ldg(wp + q);
                s = fmaf(w.x, dpre1[4*q + 0], fmaf(w.y, dpre1[4*q + 1], fmaf(w.z, dpre1[4*q + 2], fmaf(w.w, dpre1[4*q + 3], s))));
            }
            return s;
        };

        // 1. l=0 scalars (100% static indices -> registers, 0 B stack!)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < CG_EFF; ++c) dG1_0[r][c] = next_din1();

        // 2. v[a] . v[b] (21)
        #pragma unroll 1
        for (int a = 0; a < KV1; ++a) {
            float va[3]; load_v(a, va);
            #pragma unroll 1
            for (int b = a; b < KV1; ++b) {
                float g = next_din1();
                float vb[3]; load_v(b, vb);
                #pragma unroll
                for (int d = 0; d < 3; ++d) {
                    dV1[d * 6 + a] = fmaf(g, vb[d], dV1[d * 6 + a]);
                    dV1[d * 6 + b] = fmaf(g, va[d], dV1[d * 6 + b]);
                }
            }
        }

        if (mask_l2) {
            // 3. q_frob (10)
            #pragma unroll 1
            for (int a = 0; a < KQ1; ++a) {
                float qa[5]; load_q(a, qa);
                #pragma unroll 1
                for (int b = a; b < KQ1; ++b) {
                    float g = next_din1();
                    float qb[5]; load_q(b, qb);
                    float da[5] = {}, db[5] = {};
                    md_q_frob_bwd(g, qa, qb, da, db);
                    #pragma unroll
                    for (int c = 0; c < 5; ++c) { dQ1[c * 4 + a] += da[c]; dQ1[c * 4 + b] += db[c]; }
                }
            }
            // 4. vQv(v[k], q[k], v[k]) (4)
            #pragma unroll 1
            for (int k = 0; k < KQ1; ++k) {
                float g = next_din1();
                float vk[3], qk[5], dvk[3] = {}, dqk[5] = {};
                load_v(k, vk); load_q(k, qk);
                md_vQv_bwd(g, vk, qk, vk, dvk, dqk, dvk);
                #pragma unroll
                for (int d = 0; d < 3; ++d) dV1[d * 6 + k] += dvk[d];
                #pragma unroll
                for (int c = 0; c < 5; ++c) dQ1[c * 4 + k] += dqk[c];
            }
            // 5. Cross vQv (4)
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                float g = next_din1();
                int vc_i = (k & 1) ? 5 : 4;
                float va[3], qb[5], vc[3], dva[3] = {}, dqb[5] = {}, dvc[3] = {};
                load_v(k, va); load_q(k, qb); load_v(vc_i, vc);
                md_vQv_bwd(g, va, qb, vc, dva, dqb, dvc);
                #pragma unroll
                for (int d = 0; d < 3; ++d) { dV1[d * 6 + k] += dva[d]; dV1[d * 6 + vc_i] += dvc[d]; }
                #pragma unroll
                for (int c = 0; c < 5; ++c) dQ1[c * 4 + k] += dqb[c];
            }
            // 6. trQ3 (4)
            #pragma unroll 1
            for (int k = 0; k < KQ1; ++k) {
                float g = next_din1();
                float qk[5], dqk[5] = {}; load_q(k, qk);
                md_trQ3_bwd(g, qk, dqk);
                #pragma unroll
                for (int c = 0; c < 5; ++c) dQ1[c * 4 + k] += dqk[c];
            }

            // 7. L=3 invariants — HOISTED g123/g233 loops (6x fewer iterations, 1/3 sh2 conversions!)
            if constexpr (LMAX == 3) {
                #pragma unroll 1
                for (int a = 0; a < KO1; ++a)
                    #pragma unroll 1
                    for (int b = a; b < KO1; ++b) {
                        float g = next_din1();
                        #pragma unroll
                        for (int m = 0; m < 7; ++m) {
                            dO1[m * 4 + a] = fmaf(g, __ldg(&o1p[m * 4 + b]), dO1[m * 4 + a]);
                            dO1[m * 4 + b] = fmaf(g, __ldg(&o1p[m * 4 + a]), dO1[m * 4 + b]);
                        }
                    }
                float gs123_0 = next_din1(), gs123_1 = next_din1(), gs123_2 = next_din1();
                float gs123_3 = next_din1(), gs123_4 = next_din1(), gs123_5 = next_din1();
                float gs233_0 = next_din1(), gs233_1 = next_din1(), gs233_2 = next_din1();
                float gs233_3 = next_din1(), gs233_4 = next_din1(), gs233_5 = next_din1();

                float p2_all[4][5];
                float dp2_all[4][5] = {};
                #pragma unroll
                for (int iq = 0; iq < 4; ++iq) {
                    float qk[5]; load_q(iq, qk); md_cart_q_to_sh2(qk, p2_all[iq]);
                }
                #pragma unroll 1
                for (int g = 0; g < c_md_ng123; ++g) {
                    int idx = c_md_g123_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    float w = c_md_g123_val[g];
                    float gw0 = gs123_0 * w, gw1 = gs123_1 * w, gw2 = gs123_2 * w;
                    float gw3 = gs123_3 * w, gw4 = gs123_4 * w, gw5 = gs123_5 * w;
                    const float* vr = v1p + m1 * 6;
                    const float* orow = o1p + m3 * 4;
                    float v0 = __ldg(&vr[0]), v1 = __ldg(&vr[1]), v2 = __ldg(&vr[2]);
                    float v3 = __ldg(&vr[3]), v4 = __ldg(&vr[4]), v5 = __ldg(&vr[5]);
                    float q0 = md_sel5(p2_all[0], m2), q1 = md_sel5(p2_all[1], m2);
                    float q2 = md_sel5(p2_all[2], m2), q3 = md_sel5(p2_all[3], m2);
                    float o0 = __ldg(&orow[0]), o1 = __ldg(&orow[1]), o2 = __ldg(&orow[2]), o3 = __ldg(&orow[3]);
                    float* dvr = dV1 + m1 * 6;
                    float* dor = dO1 + m3 * 4;
                    dvr[0] = fmaf(gw0, q0 * o0, dvr[0]);
                    dvr[1] = fmaf(gw1, q1 * o1, dvr[1]);
                    dvr[2] = fmaf(gw2, q2 * o2, dvr[2]);
                    dvr[3] = fmaf(gw3, q3 * o3, dvr[3]);
                    dvr[4] = fmaf(gw4, q0 * o1, dvr[4]);
                    dvr[5] = fmaf(gw5, q2 * o3, dvr[5]);
                    md_add5(dp2_all[0], m2, fmaf(gw0, v0 * o0, gw4 * v4 * o1));
                    md_add5(dp2_all[1], m2, gw1 * v1 * o1);
                    md_add5(dp2_all[2], m2, fmaf(gw2, v2 * o2, gw5 * v5 * o3));
                    md_add5(dp2_all[3], m2, gw3 * v3 * o3);
                    dor[0] = fmaf(gw0, v0 * q0, dor[0]);
                    dor[1] = fmaf(gw1, v1 * q1, fmaf(gw4, v4 * q0, dor[1]));
                    dor[2] = fmaf(gw2, v2 * q2, dor[2]);
                    dor[3] = fmaf(gw3, v3 * q3, fmaf(gw5, v5 * q2, dor[3]));
                }
                #pragma unroll 1
                for (int g = 0; g < c_md_ng233; ++g) {
                    int idx = c_md_g233_idx[g];
                    int m1 = idx & 255, m2 = (idx >> 8) & 255, m3 = idx >> 16;
                    float w = c_md_g233_val[g];
                    float gw0 = gs233_0 * w, gw1 = gs233_1 * w, gw2 = gs233_2 * w;
                    float gw3 = gs233_3 * w, gw4 = gs233_4 * w, gw5 = gs233_5 * w;
                    const float* o_a = o1p + m2 * 4;
                    const float* o_b = o1p + m3 * 4;
                    float q0 = md_sel5(p2_all[0], m1), q1 = md_sel5(p2_all[1], m1);
                    float q2 = md_sel5(p2_all[2], m1), q3 = md_sel5(p2_all[3], m1);
                    float oa0 = __ldg(&o_a[0]), oa1 = __ldg(&o_a[1]), oa2 = __ldg(&o_a[2]), oa3 = __ldg(&o_a[3]);
                    float ob0 = __ldg(&o_b[0]), ob1 = __ldg(&o_b[1]), ob2 = __ldg(&o_b[2]), ob3 = __ldg(&o_b[3]);
                    md_add5(dp2_all[0], m1, fmaf(gw0, oa0 * ob0, gw4 * oa0 * ob1));
                    md_add5(dp2_all[1], m1, fmaf(gw1, oa1 * ob1, gw5 * oa2 * ob3));
                    md_add5(dp2_all[2], m1, gw2 * oa2 * ob2);
                    md_add5(dp2_all[3], m1, gw3 * oa3 * ob3);
                    float* doa = dO1 + m2 * 4;
                    float* dob = dO1 + m3 * 4;
                    doa[0] = fmaf(gw0, q0 * ob0, fmaf(gw4, q0 * ob1, doa[0]));
                    doa[1] = fmaf(gw1, q1 * ob1, doa[1]);
                    doa[2] = fmaf(gw2, q2 * ob2, fmaf(gw5, q1 * ob3, doa[2]));
                    doa[3] = fmaf(gw3, q3 * ob3, doa[3]);
                    dob[0] = fmaf(gw0, q0 * oa0, dob[0]);
                    dob[1] = fmaf(gw1, q1 * oa1, fmaf(gw4, q0 * oa0, dob[1]));
                    dob[2] = fmaf(gw2, q2 * oa2, dob[2]);
                    dob[3] = fmaf(gw3, q3 * oa3, fmaf(gw5, q1 * oa2, dob[3]));
                }
                #pragma unroll
                for (int iq = 0; iq < 4; ++iq) {
                    float dqk[5] = {};
                    md_cart_q_to_sh2_bwd(dp2_all[iq], dqk);
                    #pragma unroll
                    for (int c = 0; c < 5; ++c) dQ1[c * 4 + iq] += dqk[c];
                }
            }
        } else {
            p_idx += (LMAX == 3) ? (22 + 22) : 22;
        }

        // 8. Optional Two-Scale Long adjoint total ([N, CG_EFF, 4] float4-aligned!)
        if (d_S1.n_long > 0 && dGlong_tot_out) {
            const float* dg2 = dGlong_s2_in ? (dGlong_s2_in + (size_t)i * (4 * CG_EFF)) : nullptr;
            float* dgt = dGlong_tot_out + (size_t)i * (4 * CG_EFF);
            #pragma unroll 1
            for (int r = 0; r < 4; ++r)
                #pragma unroll 1
                for (int c = 0; c < CG_EFF; ++c)
                    dgt[c * 4 + r] = next_din1() + (dg2 ? __ldg(&dg2[c * 4 + r]) : 0.0f);
        }
    }

    // 9. Project (dV1, dQ1, dO1) -> melt-safe scaled FP16 uint4 -> 100% COALESCED warp-transposed write!
    //    #pragma unroll 1 on c prevents 3x live copies of sl[48] -> 0 B spill on L=3!
    const int n_valid = min(32, max(0, N - i_warp0));
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll 1
    for (int c = 0; c < CG_EFF; ++c) {
        if (live) {
            float sl[M1_U4 * 8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                sl[r] = (c == 0) ? dG1_0[r][0] : ((CG_EFF > 2 && c == 2) ? dG1_0[r][2] : dG1_0[r][1]);
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int d = 0; d < 3; ++d) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int kv = 0; kv < KV1; ++kv) s = fmaf(dV1[d * 6 + kv], __ldg(&W->Pv1[sp][kv][r * CG_EFF + c]), s);
                    sl[4 + 3 * r + d] = s;
                }
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int dc = 0; dc < 5; ++dc) {
                    float s = 0.0f;
                    if (mask_l2) {
                        #pragma unroll
                        for (int kq = 0; kq < KQ1; ++kq) s = fmaf(dQ1[dc * 4 + kq], __ldg(&W->Pq1[sp][kq][r * CG_EFF + c]), s);
                    }
                    sl[16 + 5 * r + dc] = s;
                }
            if constexpr (LMAX == 3) {
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                    #pragma unroll
                    for (int dm = 0; dm < 7; ++dm) {
                        float s = 0.0f;
                        if (mask_l2) {
                            #pragma unroll
                            for (int ko = 0; ko < KO1; ++ko) s = fmaf(dO1[dm * 4 + ko], __ldg(&W->Po1[sp][ko][r * CG_EFF + c]), s);
                        }
                        sl[31 + 7 * r + dm] = s;
                    }
                sl[45] = 0.0f; sl[46] = 0.0f;
            }
            float amax = 0.0f;
            #pragma unroll
            for (int m = 0; m < M1; ++m) amax = fmaxf(amax, fabsf(sl[m]));
            float sig = fminf(fmaxf(amax * (1.0f / 64.0f), 6.103515625e-5f), 65504.0f);
            float sig_q = __half2float(__float2half_rn(sig));
            float inv_s = 1.0f / sig_q;
            uint4* dst_s = &sm_out[wid][lane * M1_U4];
            dst_s[0] = md_s1_pack_h8(sl[0]*inv_s, sl[1]*inv_s, sl[2]*inv_s, sl[3]*inv_s, sl[4]*inv_s, sl[5]*inv_s, sl[6]*inv_s, sl[7]*inv_s);
            dst_s[1] = md_s1_pack_h8(sl[8]*inv_s, sl[9]*inv_s, sl[10]*inv_s, sl[11]*inv_s, sl[12]*inv_s, sl[13]*inv_s, sl[14]*inv_s, sl[15]*inv_s);
            dst_s[2] = md_s1_pack_h8(sl[16]*inv_s, sl[17]*inv_s, sl[18]*inv_s, sl[19]*inv_s, sl[20]*inv_s, sl[21]*inv_s, sl[22]*inv_s, sl[23]*inv_s);
            if constexpr (LMAX == 2) {
                dst_s[3] = md_s1_pack_h8(sl[24]*inv_s, sl[25]*inv_s, sl[26]*inv_s, sl[27]*inv_s, sl[28]*inv_s, sl[29]*inv_s, sl[30]*inv_s, sig_q);
            } else {
                dst_s[3] = md_s1_pack_h8(sl[24]*inv_s, sl[25]*inv_s, sl[26]*inv_s, sl[27]*inv_s, sl[28]*inv_s, sl[29]*inv_s, sl[30]*inv_s, sl[31]*inv_s);
                dst_s[4] = md_s1_pack_h8(sl[32]*inv_s, sl[33]*inv_s, sl[34]*inv_s, sl[35]*inv_s, sl[36]*inv_s, sl[37]*inv_s, sl[38]*inv_s, sl[39]*inv_s);
                dst_s[5] = md_s1_pack_h8(sl[40]*inv_s, sl[41]*inv_s, sl[42]*inv_s, sl[43]*inv_s, sl[44]*inv_s, 0.0f, 0.0f, sig_q);
            }
        } else {
            uint4* dst_s = &sm_out[wid][lane * M1_U4];
            #pragma unroll
            for (int u = 0; u < M1_U4; ++u) dst_s[u] = zero4;
        }
        __syncwarp();
        if (n_valid > 0) {
            uint4* dst_g = dG1_h16_out + ((size_t)c * N + i_warp0) * M1_U4;
            const uint4* src_s = &sm_out[wid][0];
            for (int u = lane; u < n_valid * M1_U4; u += 32) dst_g[u] = src_s[u];
        }
        __syncwarp();
    }
}

// ============================================================================
// 4. k_s1_edge_bwd: 64 thr (4 atoms/CTA, 16 lanes/atom), ZERO FORCE ATOMICS!
//    Reads 2x smaller scaled FP16 uint4 dG1_h16_in ([CG_EFF, N, M1_U4])!
// ============================================================================
template <int LMAX, int CG_EFF, bool USE_EZ, bool DO_VIRIAL = false>
__global__ void __launch_bounds__(64, 8) k_s1_edge_bwd(
    int N,
    const int* __restrict__ row1,
    const uint32_t* __restrict__ col1,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ shifts,
    const S1RadBin* __restrict__ rad1_lut,
    const FoldedAtomW* __restrict__ W,
    const uint4* __restrict__ dG1_h16_in,      // [CG_EFF, N, M1_U4] scaled FP16 uint4!
    const float* __restrict__ eml_dsw_in,      // [N] Eml[i] * dsw_fac[i] (read only if *d_has_zbl != 0!)
    const int*   __restrict__ d_has_zbl,
    float4* __restrict__ F_io,                 // ADDS Stage-1 + ZBL force into F_io[i]!
    double* __restrict__ W_out)                // optional 6-component virial
{
    constexpr int M1 = (LMAX == 3) ? 45 : 31;
    constexpr int M1_U4 = (LMAX == 3) ? 6 : 4;
    __shared__ float sm_dG[4][CG_EFF][M1];

    const int a_slot = threadIdx.x >> 4;
    const int k      = threadIdx.x & 15;
    const int i      = (blockIdx.x << 2) + a_slot;
    const bool valid = (i < N);
    if (((blockIdx.x << 2) + (a_slot & ~1)) >= N) return;

    float4 ri = valid ? __ldg(&pos_s[i]) : make_float4(0.f, 0.f, 0.f, 0.f);
    int spi   = valid ? (int)__float_as_uint(ri.w) : 0;
    const bool live_i = valid && (spi < d_S1.n_sp);

    // Unpack atom i's CG_EFF slices from scaled FP16 uint4 into SMEM once!
    if (live_i) {
        #pragma unroll
        for (int c = 0; c < CG_EFF; ++c) {
            const uint4* src = dG1_h16_in + ((size_t)c * N + i) * M1_U4;
            uint4 u_last = __ldg(&src[M1_U4 - 1]);
            float sig_i = __half2float(__high2half(*reinterpret_cast<const __half2*>(&u_last.w)));
            for (int p = k; p < M1_U4 * 4; p += 16) {
                int u_idx = p >> 2, sub = p & 3;
                uint4 uv = (u_idx == M1_U4 - 1) ? u_last : __ldg(&src[u_idx]);
                uint32_t w32 = (sub == 0) ? uv.x : (sub == 1 ? uv.y : (sub == 2 ? uv.z : uv.w));
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w32));
                int m0 = p * 2;
                if (m0 < M1)     sm_dG[a_slot][c][m0]     = f2.x * sig_i;
                if (m0 + 1 < M1) sm_dG[a_slot][c][m0 + 1] = f2.y * sig_i;
            }
        }
    }
    __syncwarp();

    if (!live_i) return;
    const uint32_t hmask = ((a_slot & 1) == 0) ? 0x0000FFFFu : 0xFFFF0000u;

    const int mask_i = md_mask_l2(spi);
    const int e_beg = __ldg(&row1[i]), e_end = __ldg(&row1[i + 1]);
    const float rc1_2 = d_S1.rc1_2, c_a1 = d_S1.c_a1, c_u1 = d_S1.c_u1;
    const bool has_zbl = (d_S1.zbl_on != 0) && (d_has_zbl != nullptr) && (__ldg(d_has_zbl) != 0);
    const float zbl_rmax2 = d_S1.zbl_rmax2;
    const float edsw_i = has_zbl ? __ldg(&eml_dsw_in[i]) : 0.0f;

    float ez_i[CG_EFF];
    if constexpr (USE_EZ) {
        #pragma unroll
        for (int c = 0; c < CG_EFF; ++c) ez_i[c] = W->ez[spi][c];
    }

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;

    for (int e = e_beg + k; e < e_end; e += 16) {
        uint32_t eid = __ldg(&col1[e]);
        int j  = (int)(eid >> 5);
        int sc = (int)(eid & 31u);
        float4 rj = __ldg(&pos_s[j]);
        float4 sh = __ldg(&shifts[sc]);
        float dx = (rj.x + sh.x) - ri.x;
        float dy = (rj.y + sh.y) - ri.y;
        float dz = (rj.z + sh.z) - ri.z;
        float r2 = dx*dx + dy*dy + dz*dz;
        if (r2 <= 1e-12f || r2 >= rc1_2) continue;

        int spj = (int)__float_as_uint(rj.w);
        float invr = rsqrtf(r2);
        float ux = dx * invr, uy = dy * invr, uz = dz * invr;
        float q  = md_rcp_nr(fmaf(c_a1, r2, 1.0f));
        float xf = (c_u1 * r2) * q;
        int lk   = min(max((int)xf, 0), LUT_NI - 1);
        float xi = xf - (float)lk;
        float dxf_dr = (2.0f * c_u1) * (r2 * invr) * (q * q);

        const S1RadBin* bin = &rad1_lut[(size_t)sym_pair(spi, spj) * LUT_NI + lk];

        float ez_j[CG_EFF];
        if constexpr (USE_EZ) {
            #pragma unroll
            for (int c = 0; c < CG_EFF; ++c) ez_j[c] = W->ez[spj][c];
        }
        auto get_dA_ij = [&](int m) -> float {
            if constexpr (!USE_EZ) {
                return sm_dG[a_slot][spj][m];
            } else {
                float s = 0.0f;
                #pragma unroll
                for (int c = 0; c < CG_EFF; ++c) s = fmaf(sm_dG[a_slot][c][m], ez_j[c], s);
                return s;
            }
        };

        // Pre-fetch tail uint4(s) of atom j for scale sig_j (6 uint4 total for L=3, 4 for L=2!)
        const uint4* dGj_u0 = dG1_h16_in + ((size_t)(USE_EZ ? 0 : spi) * N + j) * M1_U4;
        uint4 uj_last0 = __ldg(&dGj_u0[M1_U4 - 1]);
        float sig_j0 = __half2float(__high2half(*reinterpret_cast<const __half2*>(&uj_last0.w))) * (USE_EZ ? ez_i[0] : 1.0f);
        const uint4* dGj_u1 = (USE_EZ && CG_EFF > 1) ? (dG1_h16_in + ((size_t)1 * N + j) * M1_U4) : nullptr;
        uint4 uj_last1 = (USE_EZ && CG_EFF > 1) ? __ldg(&dGj_u1[M1_U4 - 1]) : make_uint4(0u,0u,0u,0u);
        float sig_j1 = (USE_EZ && CG_EFF > 1) ? (__half2float(__high2half(*reinterpret_cast<const __half2*>(&uj_last1.w))) * ez_i[1]) : 0.0f;

        auto load_dj8 = [&](int u_idx, float out[8]) {
            uint4 uv0 = (u_idx == M1_U4 - 1) ? uj_last0 : __ldg(&dGj_u0[u_idx]);
            md_s1_unpack_u4(uv0, sig_j0, out);
            if constexpr (USE_EZ && CG_EFF > 1) {
                float tmp[8];
                uint4 uv1 = (u_idx == M1_U4 - 1) ? uj_last1 : __ldg(&dGj_u1[u_idx]);
                md_s1_unpack_u4(uv1, sig_j1, tmp);
                #pragma unroll
                for (int t = 0; t < 8; ++t) out[t] += tmp[t];
            }
        };

        float c_rad = 0.0f, gux = 0.0f, guy = 0.0f, guz = 0.0f;

        // l = 0 (pi = +1) & l = 1 (pi = -1): only 2 uint4 loads (32 B)!
        {
            float g0[8], g1[8];
            load_dj8(0, g0);
            load_dj8(1, g1);

            float p0, dp0, p1, dp1, p2, dp2, p3, dp3;
            md_eval_h2_lut(__ldg(&bin->p[0]), xi, p0, dp0, p1, dp1);
            md_eval_h2_lut(__ldg(&bin->p[1]), xi, p2, dp2, p3, dp3);
            c_rad = fmaf(get_dA_ij(0) + g0[0], dp0, c_rad);
            c_rad = fmaf(get_dA_ij(1) + g0[1], dp1, c_rad);
            c_rad = fmaf(get_dA_ij(2) + g0[2], dp2, c_rad);
            c_rad = fmaf(get_dA_ij(3) + g0[3], dp3, c_rad);

            float p4, dp4, p5, dp5, p6, dp6, p7, dp7;
            md_eval_h2_lut(__ldg(&bin->p[2]), xi, p4, dp4, p5, dp5);
            md_eval_h2_lut(__ldg(&bin->p[3]), xi, p6, dp6, p7, dp7);
            auto do_l1 = [&](int b, float jx, float jy, float jz, float ph, float dph) {
                float ax = get_dA_ij(b+0) - jx, ay = get_dA_ij(b+1) - jy, az = get_dA_ij(b+2) - jz;
                c_rad = fmaf(ax*ux + ay*uy + az*uz, dph, c_rad);
                gux = fmaf(ax, ph, gux); guy = fmaf(ay, ph, guy); guz = fmaf(az, ph, guz);
            };
            do_l1(4,  g0[4], g0[5], g0[6], p4, dp4);
            do_l1(7,  g0[7], g1[0], g1[1], p5, dp5);
            do_l1(10, g1[2], g1[3], g1[4], p6, dp6);
            do_l1(13, g1[5], g1[6], g1[7], p7, dp7);
        }

        // l = 2, 3: MUST evaluate if mask_l2(spi) OR mask_l2(spj)
        if (mask_i || md_mask_l2(spj)) {
            float g2[8], g3[8];
            load_dj8(2, g2);
            load_dj8(3, g3);

            float qxx = ux*ux - (1.0f/3.0f), qyy = uy*uy - (1.0f/3.0f);
            float qxy = ux*uy, qxz = ux*uz, qyz = uy*uz;
            float p8, dp8, p9, dp9, p10, dp10, p11, dp11;
            md_eval_h2_lut(__ldg(&bin->p[4]), xi, p8, dp8, p9, dp9);
            md_eval_h2_lut(__ldg(&bin->p[5]), xi, p10, dp10, p11, dp11);
            auto do_l2 = [&](int b, float j0, float j1, float j2, float j3, float j4, float ph, float dph) {
                float d0 = get_dA_ij(b+0) + j0, d1 = get_dA_ij(b+1) + j1;
                float d2 = get_dA_ij(b+2) + j2, d3 = get_dA_ij(b+3) + j3, d4 = get_dA_ij(b+4) + j4;
                c_rad = fmaf(d0*qxx + d1*qyy + d2*qxy + d3*qxz + d4*qyz, dph, c_rad);
                gux = fmaf(ph, 2.0f*d0*ux + d2*uy + d3*uz, gux);
                guy = fmaf(ph, 2.0f*d1*uy + d2*ux + d4*uz, guy);
                guz = fmaf(ph, d3*ux + d4*uy, guz);
            };
            do_l2(16, g2[0], g2[1], g2[2], g2[3], g2[4], p8,  dp8);
            do_l2(21, g2[5], g2[6], g2[7], g3[0], g3[1], p9,  dp9);
            do_l2(26, g3[2], g3[3], g3[4], g3[5], g3[6], p10, dp10);

            if constexpr (LMAX == 3) {
                float g4[8], g5[8];
                load_dj8(4, g4);
                load_dj8(5, g5);

                float p12, dp12, p13, dp13;
                md_eval_h2_lut(__ldg(&bin->p[6]), xi, p12, dp12, p13, dp13);
                MdDn3 y3[7];
                md_eval_sh3_dn3(ux, uy, uz, y3);
                auto acc_l3m = [&](int b, int m, float jm, float ph, float dph) {
                    float am = get_dA_ij(b + m) - jm;
                    c_rad = fmaf(am * y3[m].v, dph, c_rad);
                    float ap = am * ph;
                    gux = fmaf(ap, y3[m].dx, gux);
                    guy = fmaf(ap, y3[m].dy, guy);
                    guz = fmaf(ap, y3[m].dz, guz);
                };
                acc_l3m(31, 0, g3[7], p11, dp11); acc_l3m(31, 1, g4[0], p11, dp11);
                acc_l3m(31, 2, g4[1], p11, dp11); acc_l3m(31, 3, g4[2], p11, dp11);
                acc_l3m(31, 4, g4[3], p11, dp11); acc_l3m(31, 5, g4[4], p11, dp11);
                acc_l3m(31, 6, g4[5], p11, dp11);
                acc_l3m(38, 0, g4[6], p12, dp12); acc_l3m(38, 1, g4[7], p12, dp12);
                acc_l3m(38, 2, g5[0], p12, dp12); acc_l3m(38, 3, g5[1], p12, dp12);
                acc_l3m(38, 4, g5[2], p12, dp12); acc_l3m(38, 5, g5[3], p12, dp12);
                acc_l3m(38, 6, g5[4], p12, dp12);
            }
        }

        // Convert c_rad from d/dxf to d/dr
        float c_rad_r = c_rad * dxf_dr;

        // Exact conservative ZBL + ZBL-switch force (0 overhead when has_zbl==0!)
        if (has_zbl && r2 < zbl_rmax2) {
            float rs = W->zbl_rs[spi][spj];
            if (r2 < rs * rs) {
                float vz, dvz;
                md_zbl_pair(r2 * invr, invr, W->zbl_zz[spi][spj], W->zbl_au[spi][spj], rs, vz, dvz);
                float edsw_j = __ldg(&eml_dsw_in[j]);
                c_rad_r = fmaf(2.0f + edsw_i + edsw_j, dvz, c_rad_r);
            }
        }

        float gdot = gux*ux + guy*uy + guz*uz;
        float gx = fmaf(c_rad_r, ux, invr * (gux - gdot * ux));
        float gy = fmaf(c_rad_r, uy, invr * (guy - gdot * uy));
        float gz = fmaf(c_rad_r, uz, invr * (guz - gdot * uz));
        fx += gx; fy += gy; fz += gz;
        if constexpr (DO_VIRIAL) {
            // Symmetric gather visits every undirected pair twice -> exact 0.5 factor!
            w0 = fmaf(0.5f * gx, dx, w0); w1 = fmaf(0.5f * gy, dy, w1); w2 = fmaf(0.5f * gz, dz, w2);
            w3 = fmaf(0.5f * gx, dy, w3); w4 = fmaf(0.5f * gx, dz, w4); w5 = fmaf(0.5f * gy, dz, w5);
        }
    }

    // 16-lane sub-warp reduction & zero-atomic accumulate into F_io[i]
    auto hw_red = [&](float v) -> float {
        v += __shfl_xor_sync(hmask, v, 8);
        v += __shfl_xor_sync(hmask, v, 4);
        v += __shfl_xor_sync(hmask, v, 2);
        v += __shfl_xor_sync(hmask, v, 1);
        return v;
    };
    fx = hw_red(fx); fy = hw_red(fy); fz = hw_red(fz);
    if (k == 0) {
        float4 prev = F_io[i];
        F_io[i] = make_float4(prev.x + fx, prev.y + fy, prev.z + fz, 0.0f);
    }
    if constexpr (DO_VIRIAL) {
        w0 = hw_red(w0); w1 = hw_red(w1); w2 = hw_red(w2);
        w3 = hw_red(w3); w4 = hw_red(w4); w5 = hw_red(w5);
        if (k == 0) {
            atomicAdd(&W_out[0], (double)w0); atomicAdd(&W_out[1], (double)w1); atomicAdd(&W_out[2], (double)w2);
            atomicAdd(&W_out[3], (double)w3); atomicAdd(&W_out[4], (double)w4); atomicAdd(&W_out[5], (double)w5);
        }
    }
}

} // namespace tcu_md
