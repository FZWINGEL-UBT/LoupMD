#pragma once
// ============================================================================
// s1_sh4.cuh — Exact zero-stack real spherical harmonics Y_{lm}(u) and dual-
// number derivatives (MdDn3) for l = 0, 1, 2, 3, 4 (25 angular components).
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
    constexpr Real C2 = (Real)0.70710678118654752440; // 1/sqrt(2)
    constexpr Real C6 = (Real)0.40824829046386301637; // 1/sqrt(6)
    constexpr Real S2 = (Real)1.41421356237309504880; // sqrt(2)
    out[0] = C2 * (x * x - y * y);
    out[1] = C6 * ((Real)3 * z * z - (Real)1);
    out[2] = S2 * x * y;
    out[3] = S2 * x * z;
    out[4] = S2 * y * z;
}

template <typename Real>
__host__ __device__ __forceinline__ void eval_sh2_dn3(Real ux, Real uy, Real uz, Dn3<Real> out[5]) {
    constexpr Real C2 = (Real)0.70710678118654752440;
    constexpr Real C6 = (Real)0.40824829046386301637;
    constexpr Real S2 = (Real)1.41421356237309504880;
    out[0] = {C2 * (ux*ux - uy*uy), (Real)2*C2*ux, -(Real)2*C2*uy, (Real)0};
    out[1] = {C6 * ((Real)3*uz*uz - (Real)1), (Real)0, (Real)0, (Real)6*C6*uz};
    out[2] = {S2 * ux * uy, S2 * uy, S2 * ux, (Real)0};
    out[3] = {S2 * ux * uz, S2 * uz, (Real)0, S2 * ux};
    out[4] = {S2 * uy * uz, (Real)0, S2 * uz, S2 * uy};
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

template <typename Real>
__host__ __device__ __forceinline__ void eval_sh3_dn3(Real ux, Real uy, Real uz, Dn3<Real> out[7]) {
    constexpr Real S3  = (Real)1.73205080756887729353;
    constexpr Real S5  = (Real)2.23606797749978969641;
    constexpr Real S56 = (Real)0.91287092917527685576;
    constexpr Real S38 = (Real)0.61237243569579452455;
    constexpr Real C3  = (Real)2.64575131106459059050;
    Dn3<Real> x(ux, 1, 0, 0), y(uy, 0, 1, 0), z(uz, 0, 0, 1);
    Dn3<Real> y2 = y * y, x2z2 = x * x + z * z;
    Dn3<Real> s20 = (x * z) * S3, s24 = (z * z - x * x) * ((Real)0.5 * S3);
    Dn3<Real> t4 = y2 * (Real)4 - x2z2;
    out[0] = (s20 * z + s24 * x) * (C3 * S56);
    out[1] = (s20 * y) * (C3 * S5);
    out[2] = (t4 * x) * (C3 * S38);
    out[3] = (y * (y2 * (Real)2 - x2z2 * (Real)3)) * (C3 * (Real)0.5);
    out[4] = (z * t4) * (C3 * S38);
    out[5] = (s24 * y) * (C3 * S5);
    out[6] = (s24 * z - s20 * x) * (C3 * S56);
}

// ---- l = 4: exact real spherical harmonics (sum sq = 9) ----
//   y0 = (3/8)      * (35 z^4 - 30 z^2 + 3)
//   y1 = (3*s10/4)  * x z (7 z^2 - 3)
//   y2 = (3*s10/4)  * y z (7 z^2 - 3)
//   y3 = (3*s5/4)   * (x^2 - y^2) (7 z^2 - 1)
//   y4 = (3*s5/2)   * x y (7 z^2 - 1)
//   y5 = (3*s70/4)  * x z (x^2 - 3 y^2)
//   y6 = (3*s70/4)  * y z (3 x^2 - y^2)
//   y7 = (3*s35/8)  * (x^4 - 6 x^2 y^2 + y^4)
//   y8 = (3*s35/2)  * x y (x^2 - y^2)
template <typename Real>
__host__ __device__ __forceinline__ void eval_sh4_val(Real x, Real y, Real z, Real out[9]) {
    constexpr Real C40 = (Real)0.375;                     // 3/8
    constexpr Real C41 = (Real)2.37170824512628445759;    // 3*sqrt(10)/4
    constexpr Real C42a= (Real)1.67705098312484227231;    // 3*sqrt(5)/4
    constexpr Real C42b= (Real)3.35410196624968454461;    // 3*sqrt(5)/2
    constexpr Real C43 = (Real)6.27495019900556660378;    // 3*sqrt(70)/4
    constexpr Real C44a= (Real)2.21852991866235601389;    // 3*sqrt(35)/8
    constexpr Real C44b= (Real)8.87411967464942405556;    // 3*sqrt(35)/2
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

template <typename Real>
__host__ __device__ __forceinline__ void eval_sh4_dn3(Real ux, Real uy, Real uz, Dn3<Real> out[9]) {
    constexpr Real C40 = (Real)0.375;
    constexpr Real C41 = (Real)2.37170824512628445759;
    constexpr Real C42a= (Real)1.67705098312484227231;
    constexpr Real C42b= (Real)3.35410196624968454461;
    constexpr Real C43 = (Real)6.27495019900556660378;
    constexpr Real C44a= (Real)2.21852991866235601389;
    constexpr Real C44b= (Real)8.87411967464942405556;
    Dn3<Real> x(ux, 1, 0, 0), y(uy, 0, 1, 0), z(uz, 0, 0, 1);
    Dn3<Real> x2 = x * x, y2 = y * y, z2 = z * z;
    Dn3<Real> t73 = z2 * (Real)7 - Dn3<Real>((Real)3, 0, 0, 0);
    Dn3<Real> t71 = z2 * (Real)7 - Dn3<Real>((Real)1, 0, 0, 0);
    Dn3<Real> x2my2 = x2 - y2;
    Dn3<Real> xy = x * y;
    out[0] = ((z2 * (Real)35 - Dn3<Real>((Real)30, 0, 0, 0)) * z2 + Dn3<Real>((Real)3, 0, 0, 0)) * C40;
    out[1] = (x * z * t73) * C41;
    out[2] = (y * z * t73) * C41;
    out[3] = (x2my2 * t71) * C42a;
    out[4] = (xy * t71) * C42b;
    out[5] = (x * z * (x2 - y2 * (Real)3)) * C43;
    out[6] = (y * z * (x2 * (Real)3 - y2)) * C43;
    out[7] = (x2 * x2 - (x2 * y2) * (Real)6 + y2 * y2) * C44a;
    out[8] = (xy * x2my2) * C44b;
}

} // namespace loup_f
