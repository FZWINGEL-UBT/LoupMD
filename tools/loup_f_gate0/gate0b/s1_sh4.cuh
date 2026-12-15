#pragma once
// ============================================================================
// s1_sh4.cuh — Exact zero-stack real spherical harmonics Y_{lm}(u) and dual-
// number derivatives (Dn3) for l = 0, 1, 2, 3, 4 (25 angular components),
// plus compile-time single-component streamed evaluators (eval_sh*_m_dn3) so
// k_s1_dual_bwd never holds 28-36 live Dn3 floats simultaneously!
//
// Normalization invariants (exact O(3)):
//   l=0: sum Y_0^2 = 1
//   l=1: sum Y_1^2 = 1         (ux, uy, uz)
//   l=2: sum Y_2^2 = 2/3       (orthonormal traceless symmetric STF(u u^T))
//   l=3: sum Y_3^2 = 7         (matches tc_unimp_s1_kernels.cuh md_eval_sh3_*)
//   l=4: sum Y_4^2 = 9         (exact real spherical harmonics l=4)
// ============================================================================

#include "../common/cuda_helpers.cuh"

namespace loup_f {

template <typename Real>
struct Dn3 {
    Real v, dx, dy, dz;
    __host__ __device__ __forceinline__ Dn3() : v(0), dx(0), dy(0), dz(0) {}
    __host__ __device__ __forceinline__ Dn3(Real vv, Real a, Real b, Real c) : v(vv), dx(a), dy(b), dz(c) {}
    __host__ __device__ __forceinline__ Dn3 operator+(const Dn3& o) const { return {v+o.v, dx+o.dx, dy+o.dy, dz+o.dz}; }
    __host__ __device__ __forceinline__ Dn3 operator-(const Dn3& o) const { return {v-o.v, dx-o.dx, dy-o.dy, dz-o.dz}; }
    __host__ __device__ __forceinline__ Dn3 operator*(const Dn3& o) const {
        return {v*o.v, v*o.dx + dx*o.v, v*o.dy + dy*o.v, v*o.dz + dz*o.v};
    }
    __host__ __device__ __forceinline__ Dn3 operator*(Real c) const { return {v*c, dx*c, dy*c, dz*c}; }
};

// ---- l = 2: orthonormal 5-vector projection of STF(u u^T) (sum sq = 2/3) ----
template <typename Real>
__host__ __device__ __forceinline__ void eval_sh2_val(Real x, Real y, Real z, Real out[5]) {
    constexpr Real C2 = (Real)0.70710678118654752440;
    constexpr Real C6 = (Real)0.40824829046386301637;
    constexpr Real S2 = (Real)1.41421356237309504880;
    out[0] = C2 * (x * x - y * y);
    out[1] = C6 * ((Real)3 * z * z - (Real)1);
    out[2] = S2 * x * y;
    out[3] = S2 * x * z;
    out[4] = S2 * y * z;
}

template <int M, typename Real>
__host__ __device__ __forceinline__ Dn3<Real> eval_sh2_m_dn3(Real ux, Real uy, Real uz) {
    constexpr Real C2 = (Real)0.70710678118654752440;
    constexpr Real C6 = (Real)0.40824829046386301637;
    constexpr Real S2 = (Real)1.41421356237309504880;
    if constexpr (M == 0) return {C2 * (ux*ux - uy*uy), (Real)2*C2*ux, -(Real)2*C2*uy, (Real)0};
    else if constexpr (M == 1) return {C6 * ((Real)3*uz*uz - (Real)1), (Real)0, (Real)0, (Real)6*C6*uz};
    else if constexpr (M == 2) return {S2 * ux * uy, S2 * uy, S2 * ux, (Real)0};
    else if constexpr (M == 3) return {S2 * ux * uz, S2 * uz, (Real)0, S2 * ux};
    else return {S2 * uy * uz, (Real)0, S2 * uz, S2 * uy};
}

template <typename Real>
__host__ __device__ __forceinline__ void eval_sh2_dn3(Real ux, Real uy, Real uz, Dn3<Real> out[5]) {
    out[0] = eval_sh2_m_dn3<0>(ux, uy, uz);
    out[1] = eval_sh2_m_dn3<1>(ux, uy, uz);
    out[2] = eval_sh2_m_dn3<2>(ux, uy, uz);
    out[3] = eval_sh2_m_dn3<3>(ux, uy, uz);
    out[4] = eval_sh2_m_dn3<4>(ux, uy, uz);
}

// ---- l = 3: exact real spherical harmonics (sum sq = 7, matches tc_unimp_s1_kernels.cuh) ----
template <typename Real>
__host__ __device__ __forceinline__ void eval_sh3_val(Real x, Real y, Real z, Real out[7]) {
    constexpr Real S3  = (Real)1.73205080756887729353;
    constexpr Real S5  = (Real)2.23606797749978969641;
    constexpr Real S56 = (Real)0.91287092917527685576;
    constexpr Real S38 = (Real)0.61237243569579452455;
    constexpr Real C3  = (Real)2.64575131106459059050;
    Real y2 = y * y, x2z2 = x * x + z * z;
    Real s20 = (x * z) * S3, s24 = (z * z - x * x) * ((Real)0.5 * S3);
    Real t4 = (Real)4 * y2 - x2z2;
    out[0] = (s20 * z + s24 * x) * (C3 * S56);
    out[1] = (s20 * y) * (C3 * S5);
    out[2] = (t4 * x) * (C3 * S38);
    out[3] = (y * ((Real)2 * y2 - (Real)3 * x2z2)) * (C3 * (Real)0.5);
    out[4] = (z * t4) * (C3 * S38);
    out[5] = (s24 * y) * (C3 * S5);
    out[6] = (s24 * z - s20 * x) * (C3 * S56);
}

// Streamed analytical single-component SH3 derivative (4 regs instead of 28!)
template <int M, typename Real>
__host__ __device__ __forceinline__ Dn3<Real> eval_sh3_m_dn3(Real x, Real y, Real z) {
    constexpr Real S3  = (Real)1.73205080756887729353;
    constexpr Real S5  = (Real)2.23606797749978969641;
    constexpr Real S56 = (Real)0.91287092917527685576;
    constexpr Real S38 = (Real)0.61237243569579452455;
    constexpr Real C3  = (Real)2.64575131106459059050;
    const Real x2 = x * x, y2 = y * y, z2 = z * z;
    if constexpr (M == 0) {
        // c * x * (3 z^2 - x^2), c = 0.5 * S3 * C3 * S56
        constexpr Real K = (Real)0.5 * S3 * C3 * S56;
        return {K * x * ((Real)3*z2 - x2), K * ((Real)3*z2 - (Real)3*x2), (Real)0, K * (Real)6*x*z};
    } else if constexpr (M == 1) {
        constexpr Real K = S3 * C3 * S5;
        return {K * x * y * z, K * y * z, K * x * z, K * x * y};
    } else if constexpr (M == 2) {
        constexpr Real K = C3 * S38;
        Real t4 = (Real)4*y2 - x2 - z2;
        return {K * x * t4, K * (t4 - (Real)2*x2), K * (Real)8*x*y, K * (-(Real)2*x*z)};
    } else if constexpr (M == 3) {
        constexpr Real K = C3 * (Real)0.5;
        Real x2z2 = x2 + z2;
        return {K * y * ((Real)2*y2 - (Real)3*x2z2), K * (-(Real)6*x*y), K * ((Real)6*y2 - (Real)3*x2z2), K * (-(Real)6*y*z)};
    } else if constexpr (M == 4) {
        constexpr Real K = C3 * S38;
        Real t4 = (Real)4*y2 - x2 - z2;
        return {K * z * t4, K * (-(Real)2*x*z), K * (Real)8*y*z, K * (t4 - (Real)2*z2)};
    } else if constexpr (M == 5) {
        constexpr Real K = (Real)0.5 * S3 * C3 * S5;
        return {K * y * (z2 - x2), K * (-(Real)2*x*y), K * (z2 - x2), K * (Real)2*y*z};
    } else {
        // c * z * (z^2 - 3 x^2), c = 0.5 * S3 * C3 * S56
        constexpr Real K = (Real)0.5 * S3 * C3 * S56;
        return {K * z * (z2 - (Real)3*x2), K * (-(Real)6*x*z), (Real)0, K * ((Real)3*z2 - (Real)3*x2)};
    }
}

template <typename Real>
__host__ __device__ __forceinline__ void eval_sh3_dn3(Real ux, Real uy, Real uz, Dn3<Real> out[7]) {
    out[0] = eval_sh3_m_dn3<0>(ux, uy, uz);
    out[1] = eval_sh3_m_dn3<1>(ux, uy, uz);
    out[2] = eval_sh3_m_dn3<2>(ux, uy, uz);
    out[3] = eval_sh3_m_dn3<3>(ux, uy, uz);
    out[4] = eval_sh3_m_dn3<4>(ux, uy, uz);
    out[5] = eval_sh3_m_dn3<5>(ux, uy, uz);
    out[6] = eval_sh3_m_dn3<6>(ux, uy, uz);
}

// ---- l = 4: exact real spherical harmonics (sum sq = 9) ----
template <typename Real>
__host__ __device__ __forceinline__ void eval_sh4_val(Real x, Real y, Real z, Real out[9]) {
    constexpr Real C40 = (Real)0.375;
    constexpr Real C41 = (Real)2.37170824512628445759;
    constexpr Real C42a= (Real)1.67705098312484227231;
    constexpr Real C42b= (Real)3.35410196624968454461;
    constexpr Real C43 = (Real)6.27495019900556660378;
    constexpr Real C44a= (Real)2.21852991866235601389;
    constexpr Real C44b= (Real)8.87411967464942405556;
    Real x2 = x * x, y2 = y * y, z2 = z * z;
    Real t73 = (Real)7 * z2 - (Real)3;
    Real t71 = (Real)7 * z2 - (Real)1;
    Real x2my2 = x2 - y2;
    Real xy = x * y;
    out[0] = C40  * (((Real)35 * z2 - (Real)30) * z2 + (Real)3);
    out[1] = C41  * x * z * t73;
    out[2] = C41  * y * z * t73;
    out[3] = C42a * x2my2 * t71;
    out[4] = C42b * xy * t71;
    out[5] = C43  * x * z * (x2 - (Real)3 * y2);
    out[6] = C43  * y * z * ((Real)3 * x2 - y2);
    out[7] = C44a * (x2 * x2 - (Real)6 * x2 * y2 + y2 * y2);
    out[8] = C44b * xy * x2my2;
}

// Streamed analytical single-component SH4 derivative (4 regs instead of 36!)
template <int M, typename Real>
__host__ __device__ __forceinline__ Dn3<Real> eval_sh4_m_dn3(Real x, Real y, Real z) {
    constexpr Real C40 = (Real)0.375;
    constexpr Real C41 = (Real)2.37170824512628445759;
    constexpr Real C42a= (Real)1.67705098312484227231;
    constexpr Real C42b= (Real)3.35410196624968454461;
    constexpr Real C43 = (Real)6.27495019900556660378;
    constexpr Real C44a= (Real)2.21852991866235601389;
    constexpr Real C44b= (Real)8.87411967464942405556;
    const Real x2 = x * x, y2 = y * y, z2 = z * z;
    if constexpr (M == 0) {
        return {C40 * (((Real)35*z2 - (Real)30)*z2 + (Real)3),
                (Real)0, (Real)0, C40 * z * ((Real)140*z2 - (Real)60)};
    } else if constexpr (M == 1) {
        Real t73 = (Real)7*z2 - (Real)3;
        return {C41 * x * z * t73, C41 * z * t73, (Real)0, C41 * x * ((Real)21*z2 - (Real)3)};
    } else if constexpr (M == 2) {
        Real t73 = (Real)7*z2 - (Real)3;
        return {C41 * y * z * t73, (Real)0, C41 * z * t73, C41 * y * ((Real)21*z2 - (Real)3)};
    } else if constexpr (M == 3) {
        Real t71 = (Real)7*z2 - (Real)1;
        return {C42a * (x2 - y2) * t71,
                C42a * (Real)2*x * t71,
                C42a * (-(Real)2*y) * t71,
                C42a * (Real)14*z * (x2 - y2)};
    } else if constexpr (M == 4) {
        Real t71 = (Real)7*z2 - (Real)1;
        return {C42b * x * y * t71,
                C42b * y * t71,
                C42b * x * t71,
                C42b * (Real)14*x*y*z};
    } else if constexpr (M == 5) {
        Real g = x2 - (Real)3*y2;
        return {C43 * x * z * g,
                C43 * z * ((Real)3*x2 - (Real)3*y2),
                C43 * (-(Real)6*x*y*z),
                C43 * x * g};
    } else if constexpr (M == 6) {
        Real g = (Real)3*x2 - y2;
        return {C43 * y * z * g,
                C43 * (Real)6*x*y*z,
                C43 * z * ((Real)3*x2 - (Real)3*y2),
                C43 * y * g};
    } else if constexpr (M == 7) {
        return {C44a * (x2*x2 - (Real)6*x2*y2 + y2*y2),
                C44a * ((Real)4*x*x2 - (Real)12*x*y2),
                C44a * (-(Real)12*x2*y + (Real)4*y*y2),
                (Real)0};
    } else {
        return {C44b * x * y * (x2 - y2),
                C44b * y * ((Real)3*x2 - y2),
                C44b * x * (x2 - (Real)3*y2),
                (Real)0};
    }
}

template <typename Real>
__host__ __device__ __forceinline__ void eval_sh4_dn3(Real ux, Real uy, Real uz, Dn3<Real> out[9]) {
    out[0] = eval_sh4_m_dn3<0>(ux, uy, uz);
    out[1] = eval_sh4_m_dn3<1>(ux, uy, uz);
    out[2] = eval_sh4_m_dn3<2>(ux, uy, uz);
    out[3] = eval_sh4_m_dn3<3>(ux, uy, uz);
    out[4] = eval_sh4_m_dn3<4>(ux, uy, uz);
    out[5] = eval_sh4_m_dn3<5>(ux, uy, uz);
    out[6] = eval_sh4_m_dn3<6>(ux, uy, uz);
    out[7] = eval_sh4_m_dn3<7>(ux, uy, uz);
    out[8] = eval_sh4_m_dn3<8>(ux, uy, uz);
}

} // namespace loup_f
