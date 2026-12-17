#pragma once
// ============================================================================
// loup_f_dual.cuh — Exact Dual<Real> Algebra for Single-Source Reverse-over-
// Forward Parameter Differentiation, C^2 Chebyshev Radial Basis (basis-r2 and
// rational-warp), and Exact Spherical-Quadrature Gaunt Tables for l = 1..4.
//
// References:
//   - Loup_Foundation_Pareto.md §2-§4
//   - LoupMD-fasttiers/src/train/tc_unimp/tc_unimp_core.cuh (Dual<Real> pattern)
//   - tools/loup_f_gate0/gate0b/s1_sh4.cuh (exact real SH2/SH3/SH4 conventions)
// ============================================================================

#include "../../loup_f_gate0/gate0b/s1_sh4.cuh"
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace loup_f_g1 {

// ============================================================================
// 1. Dual<Real> Arithmetic (supports both host and device, float and double)
// ============================================================================
template <typename Real>
struct Dual {
    Real v, d;
    __host__ __device__ __forceinline__ Dual() : v(0), d(0) {}
    __host__ __device__ __forceinline__ Dual(Real vv) : v(vv), d(0) {}
    __host__ __device__ __forceinline__ Dual(Real vv, Real dd) : v(vv), d(dd) {}
    __host__ __device__ __forceinline__ Dual operator+() const { return *this; }
    __host__ __device__ __forceinline__ Dual operator-() const { return {-v, -d}; }
    __host__ __device__ __forceinline__ Dual operator+(const Dual& o) const { return {v + o.v, d + o.d}; }
    __host__ __device__ __forceinline__ Dual operator-(const Dual& o) const { return {v - o.v, d - o.d}; }
    __host__ __device__ __forceinline__ Dual operator*(const Dual& o) const { return {v * o.v, v * o.d + d * o.v}; }
    __host__ __device__ __forceinline__ Dual operator/(const Dual& o) const {
        Real inv = Real(1) / o.v;
        return {v * inv, (d * o.v - v * o.d) * (inv * inv)};
    }
    __host__ __device__ __forceinline__ Dual& operator+=(const Dual& o) { v += o.v; d += o.d; return *this; }
    __host__ __device__ __forceinline__ Dual& operator-=(const Dual& o) { v -= o.v; d -= o.d; return *this; }
    __host__ __device__ __forceinline__ Dual& operator*=(const Dual& o) { *this = (*this) * o; return *this; }
};

template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> operator*(Real c, const Dual<Real>& a) { return {c * a.v, c * a.d}; }
template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> operator*(const Dual<Real>& a, Real c) { return {c * a.v, c * a.d}; }
template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> operator+(Real c, const Dual<Real>& a) { return {c + a.v, a.d}; }
template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> operator+(const Dual<Real>& a, Real c) { return {a.v + c, a.d}; }
template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> operator-(Real c, const Dual<Real>& a) { return {c - a.v, -a.d}; }
template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> operator-(const Dual<Real>& a, Real c) { return {a.v - c, a.d}; }

// Unified scalar/dual primitives
template <typename Num> struct ScalarOf { using type = Num; };
template <typename Real> struct ScalarOf<Dual<Real>> { using type = Real; };

template <typename Real>
__host__ __device__ __forceinline__ Real num_val(Real x) { return x; }
template <typename Real>
__host__ __device__ __forceinline__ Real num_val(const Dual<Real>& x) { return x.v; }

template <typename Real>
__host__ __device__ __forceinline__ Real num_sqrt(Real x) { return sqrt(x); }
template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> num_sqrt(const Dual<Real>& x) {
    Real s = sqrt(x.v);
    return {s, (s > Real(0)) ? (x.d / (Real(2) * s)) : Real(0)};
}

template <typename Real>
__host__ __device__ __forceinline__ Real num_rsqrt(Real x) { return Real(1) / sqrt(x); }
template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> num_rsqrt(const Dual<Real>& x) {
    Real q = Real(1) / sqrt(x.v);
    return {q, Real(-0.5) * q * q * q * x.d};
}

template <typename Real>
__host__ __device__ __forceinline__ Real num_exp(Real x) { return exp(x); }
template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> num_exp(const Dual<Real>& x) {
    Real e = exp(x.v);
    return {e, e * x.d};
}

// Numerically stable sigmoid. The naive 1/(1+exp(-x)) overflows for x << 0
// (exp(-x) = Inf in FP32 for x < -89; the Dual quotient then yields
// Inf * 0 = NaN tangents, and already at x < -52 the squared inverse
// underflows). Branch on the sign of the primal value and use
// t = exp(-|x|) in (0, 1] for BOTH the value and the derivative factor
// sigmoid'(x) = t/(1+t)^2 (max 1/4 at x=0, no huge intermediates). The Dual
// overload applies the derivative directly (dy.d = sigmoid'(x.v) * x.d)
// instead of going through Dual division / num_exp of a large argument.
template <typename Real>
__host__ __device__ __forceinline__ Real num_sigmoid(Real x) {
    if (x >= Real(0)) {
        Real t = exp(-x);
        return Real(1) / (Real(1) + t);
    }
    Real t = exp(x);
    return t / (Real(1) + t);
}

template <typename Real>
__host__ __device__ __forceinline__ Dual<Real> num_sigmoid(const Dual<Real>& x) {
    Real t = exp(-fabs(x.v));
    Real denom = Real(1) + t;
    Real s = (x.v >= Real(0)) ? (Real(1) / denom) : (t / denom);
    Real ds = x.d * (t / (denom * denom));
    return Dual<Real>(s, ds);
}

template <typename Num>
__host__ __device__ __forceinline__ Num num_tanh(Num x) {
    using Real = typename ScalarOf<Num>::type;
    Num s = num_sigmoid(Real(2) * x);
    return Real(2) * s - Num(Real(1));
}

template <typename Num>
__host__ __device__ __forceinline__ void num_silu_and_der(Num x, Num& y, Num& dy) {
    using Real = typename ScalarOf<Num>::type;
    Num s = num_sigmoid(x);
    y = x * s;
    dy = s * (Num(Real(1)) + x * (Num(Real(1)) - s));
}

// Atomic accumulation helpers (device)
__device__ __forceinline__ void atomic_add_real(float* p, float v) { atomicAdd(p, v); }
__device__ __forceinline__ void atomic_add_real(double* p, double v) { atomicAdd(p, v); }

template <typename Real>
__device__ __forceinline__ void atomic_add_num(Real* p, Real v) { atomic_add_real(p, v); }
template <typename Real>
__device__ __forceinline__ void atomic_add_num(Dual<Real>* p, const Dual<Real>& v) {
    atomic_add_real(&p->v, v.v);
    atomic_add_real(&p->d, v.d);
}

// Accumulate parameter gradient from adjoint Num (for Dual<Real>, dL/dtheta = hat_theta.d!)
template <typename Real>
__device__ __forceinline__ void atomic_add_pgrad(Real* gp, Real hat) {
    (void)gp; (void)hat; // primal pass does not accumulate parameter grads
}
template <typename Real>
__device__ __forceinline__ void atomic_add_pgrad(Real* gp, const Dual<Real>& hat) {
    atomic_add_real(gp, hat.d);
}

// ============================================================================
// 2. Smooth C^2 Quintic-Septic Chebyshev Radial Basis (NB = 8)
//    Supports both basis_r2=1 (t = r^2 / rc^2) and basis_r2=0 (t = r / rc,
//    optional rational warp w(t) = (1 + a)*t / (1 + a*t)).
//    Envelope: env(t) = 1 - 21 t^5 + 35 t^6 - 15 t^7 (C^2 zero at t = 1:
//    value and first/second derivatives vanish; third derivative jumps).
// ============================================================================
static constexpr int G1_NB = 8;
static constexpr int G1_SPLINE = 16;

// Uniform cardinal B-splines, de Boor, A Practical Guide to Splines (2001).
// Unlike tabulation of a frozen network (DPA4C, arXiv:2608.19041), these
// are the training coordinates themselves. The C2 envelope is not warped.
template<int Live,typename Num>
__host__ __device__ __forceinline__ int eval_spline_basis(
    Num rho, typename ScalarOf<Num>::type inv_rc2, typename ScalarOf<Num>::type warp,
    Num* phi, Num* dphi)
{
    using R=typename ScalarOf<Num>::type;
    static_assert(Live==4 || Live==6);
    constexpr int spans=G1_SPLINE-Live+1;
    Num t=rho*inv_rc2;
    if (num_val(t)>=R(1)) {
        for (int k=0;k<Live;++k) phi[k]=dphi[k]=Num(R(0));
        return 0;
    }
    Num u=R(1)-t, u2=u*u, t2=t*t;
    Num e=u*u2*(R(1)+t*(R(3)+t*(R(6)+t*(R(10)+R(15)*t))));
    Num de=R(-105)*t2*t2*u2*inv_rc2;
    Num inv=Num(R(1))/(R(1)+warp*t);
    Num x=R(spans)*(R(1)+warp)*t*inv;
    Num dx=R(spans)*(R(1)+warp)*inv_rc2*inv*inv;
    // Rounding can put the last in-support sample exactly at spans.
    int first=num_val(x)<R(spans) ? int(num_val(x)) : spans-1;
    Num a=x-R(first), b=R(1)-a;
    if constexpr (Live==4) {
        Num aa=a*a, bb=b*b;
        Num w[]={bb*b, R(4)+aa*(R(3)*a-R(6)), R(4)+bb*(R(3)*b-R(6)), aa*a};
        Num dw[]={-bb, a*(R(3)*a-R(4)), b*(R(4)-R(3)*b), aa};
        for (int k=0;k<4;++k) {
            Num q=R(1./6.)*w[k];
            phi[k]=e*q;
            dphi[k]=de*q+R(.5)*e*dx*dw[k];
        }
    } else {
        // Expand only the first three pieces. Reflection avoids subtracting
        // nearly equal fifth powers at the far end of the support.
        #pragma unroll
        for (int side=0;side<2;++side) {
            Num z=side ? a : b, zz=z*z;
            Num w[]={zz*zz*z,
                     R(1)+z*(R(5)+z*(R(10)+z*(R(10)+z*(R(5)-R(5)*z)))),
                     R(26)+z*(R(50)+z*(R(20)+z*(R(-20)+z*(R(-20)+R(10)*z))))};
            Num dw[]={zz*zz,
                      R(1)+z*(R(4)+z*(R(6)+z*(R(4)-R(5)*z))),
                      R(10)+z*(R(8)+z*(R(-12)+z*(R(-16)+R(10)*z)))};
            #pragma unroll
            for (int j=0;j<3;++j) {
                int k=side ? 5-j : j;
                Num q=R(1./120.)*w[j];
                phi[k]=e*q;
                dphi[k]=de*q+R(side ? 1./24. : -1./24.)*e*dx*dw[j];
            }
        }
    }
    return first;
}

template <typename Num>
__host__ __device__ __forceinline__ void eval_cheb_basis(
    Num r2, typename ScalarOf<Num>::type inv_rc, typename ScalarOf<Num>::type inv_rc2,
    int basis_r2, typename ScalarOf<Num>::type warp,
    Num phi[G1_NB], Num dphi_dr2[G1_NB], int cutoff_order,
    typename ScalarOf<Num>::type shell_gain=0)
{
    using Real = typename ScalarOf<Num>::type;
    Num t, dt_dr2;
    if (basis_r2) {
        t = r2 * inv_rc2;
        dt_dr2 = Num(inv_rc2);
    } else {
        Num invr = num_rsqrt(r2);
        Num r = r2 * invr;
        t = r * inv_rc;
        dt_dr2 = Real(0.5) * invr * inv_rc;
    }

    if (num_val(t) >= Real(1)) {
        for (int k = 0; k < G1_NB; ++k) { phi[k] = Num(Real(0)); dphi_dr2[k] = Num(Real(0)); }
        return;
    }

    // Keep the multiple root explicit: expanded FP32 terms leave a jump
    // in the last representable shell. C4 experiment motivated by Fu et al.,
    // ICML 2025 (arXiv:2502.12147); the beta polynomial here is our choice.
    Num u = Real(1) - t, u2 = u * u, t2 = t * t;
    Num env, denv;
    if (cutoff_order == 4) {
        // Survival function of Beta(8,5); integral 8/13 vs 5/8 for C2.
        Num high = Real(70) + t * (Real(126) + t * (Real(210) + Real(330) * t));
        Num shape = Real(1) + t * (Real(5) + t * (Real(15) + t * (Real(35) + t * high)));
        Num u4 = u2 * u2;
        env = (u * u4) * shape;
        denv = Real(-3960) * (t2 * t2) * (t2 * t) * u4 * dt_dr2;
    } else {
        Num shape = Real(1) + t * (Real(3) + t * (Real(6) + t * (Real(10) + Real(15) * t)));
        env = (u * u2) * shape;
        denv = Real(-105) * (t2 * t2) * u2 * dt_dr2;
    }

    Num s, ds_dr2;
    if (shell_gain > Real(0)) {
        // Shell phase: s/(1-s) = K t^2/(1-t). The original C2
        // envelope is still a function of t, not s.
        Num a = shell_gain * t2;
        Num invd = Num(Real(1)) / (u + a);
        s = a * invd;
        ds_dr2 = shell_gain * t * (Real(2)-t) * (invd*invd) * dt_dr2;
    } else if (warp > Real(0)) {
        Num denom = Num(Real(1)) + warp * t;
        Num invd = Num(Real(1)) / denom;
        s = (Real(1) + warp) * t * invd;
        ds_dr2 = (Real(1) + warp) * (invd * invd) * dt_dr2;
    } else {
        s = t;
        ds_dr2 = dt_dr2;
    }

    Num x = Real(2) * s - Num(Real(1));
    Num dx_dr2 = Real(2) * ds_dr2;

    Num T0(Real(1)), T1 = x;
    Num dT0(Real(0)), dT1 = dx_dr2;
    phi[0] = env * T0; dphi_dr2[0] = denv * T0 + env * dT0;
    phi[1] = env * T1; dphi_dr2[1] = denv * T1 + env * dT1;
    for (int k = 2; k < G1_NB; ++k) {
        Num Tk  = Real(2) * x * T1 - T0;
        Num dTk = Real(2) * (dx_dr2 * T1 + x * dT1) - dT0;
        phi[k] = env * Tk;
        dphi_dr2[k] = denv * Tk + env * dTk;
        T0 = T1; T1 = Tk; dT0 = dT1; dT1 = dTk;
    }
}

// ============================================================================
// 3. Exact Spherical Harmonics l = 1..4 in templated Num (Real or Dual<Real>)
//    Exact same algebraic formulas as tools/loup_f_gate0/gate0b/s1_sh4.cuh!
// ============================================================================
template <typename Num>
__host__ __device__ __forceinline__ void eval_sh2_num(Num x, Num y, Num z, Num out[5]) {
    using Real = typename ScalarOf<Num>::type;
    constexpr Real C2 = Real(0.70710678118654752440);
    constexpr Real C6 = Real(0.40824829046386301637);
    constexpr Real S2 = Real(1.41421356237309504880);
    out[0] = C2 * (x * x - y * y);
    out[1] = C6 * (Real(3) * z * z - Num(Real(1)));
    out[2] = S2 * x * y;
    out[3] = S2 * x * z;
    out[4] = S2 * y * z;
}

template <typename Num>
__host__ __device__ __forceinline__ void eval_sh2_bwd_num(
    Num x, Num y, Num z, const Num g[5], Num& gx, Num& gy, Num& gz)
{
    using Real = typename ScalarOf<Num>::type;
    constexpr Real C2 = Real(0.70710678118654752440);
    constexpr Real C6 = Real(0.40824829046386301637);
    constexpr Real S2 = Real(1.41421356237309504880);
    gx += (Real(2)*C2*x)*g[0] + (S2*y)*g[2] + (S2*z)*g[3];
    gy += (Real(-2)*C2*y)*g[0] + (S2*x)*g[2] + (S2*z)*g[4];
    gz += (Real(6)*C6*z)*g[1] + (S2*x)*g[3] + (S2*y)*g[4];
}

template <typename Num>
__host__ __device__ __forceinline__ void eval_sh3_num(Num x, Num y, Num z, Num out[7]) {
    using Real = typename ScalarOf<Num>::type;
    constexpr Real S3  = Real(1.73205080756887729353);
    constexpr Real S5  = Real(2.23606797749978969641);
    constexpr Real S56 = Real(0.91287092917527685576);
    constexpr Real S38 = Real(0.61237243569579452455);
    constexpr Real C3  = Real(2.64575131106459059050);
    Num x2 = x*x, y2 = y*y, z2 = z*z, x2z2 = x2 + z2;
    Num t4 = Real(4)*y2 - x2z2;
    out[0] = (Real(0.5)*S3*C3*S56) * x * (Real(3)*z2 - x2);
    out[1] = (S3*C3*S5) * x * y * z;
    out[2] = (C3*S38) * x * t4;
    out[3] = (Real(0.5)*C3) * y * (Real(2)*y2 - Real(3)*x2z2);
    out[4] = (C3*S38) * z * t4;
    out[5] = (Real(0.5)*S3*C3*S5) * y * (z2 - x2);
    out[6] = (Real(0.5)*S3*C3*S56) * z * (z2 - Real(3)*x2);
}

template <typename Num>
__host__ __device__ __forceinline__ void eval_sh3_bwd_num(
    Num x, Num y, Num z, const Num g[7], Num& gx, Num& gy, Num& gz)
{
    using Real = typename ScalarOf<Num>::type;
    constexpr Real S3  = Real(1.73205080756887729353);
    constexpr Real S5  = Real(2.23606797749978969641);
    constexpr Real S56 = Real(0.91287092917527685576);
    constexpr Real S38 = Real(0.61237243569579452455);
    constexpr Real C3  = Real(2.64575131106459059050);
    constexpr Real K0 = Real(0.5)*S3*C3*S56, K1 = S3*C3*S5, K2 = C3*S38, K3 = Real(0.5)*C3, K5 = Real(0.5)*S3*C3*S5;
    Num x2 = x*x, y2 = y*y, z2 = z*z, x2z2 = x2 + z2, t4 = Real(4)*y2 - x2z2;
    gx += g[0]*K0*(Real(3)*z2 - Real(3)*x2) + g[1]*K1*(y*z) + g[2]*K2*(t4 - Real(2)*x2)
        + g[3]*K3*(Real(-6)*x*y) + g[4]*K2*(Real(-2)*x*z) + g[5]*K5*(Real(-2)*x*y) + g[6]*K0*(Real(-6)*x*z);
    gy += g[1]*K1*(x*z) + g[2]*K2*(Real(8)*x*y) + g[3]*K3*(Real(6)*y2 - Real(3)*x2z2)
        + g[4]*K2*(Real(8)*y*z) + g[5]*K5*(z2 - x2);
    gz += g[0]*K0*(Real(6)*x*z) + g[1]*K1*(x*y) + g[2]*K2*(Real(-2)*x*z)
        + g[3]*K3*(Real(-6)*y*z) + g[4]*K2*(t4 - Real(2)*z2) + g[5]*K5*(Real(2)*y*z) + g[6]*K0*(Real(3)*z2 - Real(3)*x2);
}

template <typename Num>
__host__ __device__ __forceinline__ void eval_sh4_num(Num x, Num y, Num z, Num out[9]) {
    using Real = typename ScalarOf<Num>::type;
    constexpr Real C40 = Real(0.375);
    constexpr Real C41 = Real(2.37170824512628445759);
    constexpr Real C42a= Real(1.67705098312484227231);
    constexpr Real C42b= Real(3.35410196624968454461);
    constexpr Real C43 = Real(6.27495019900556660378);
    constexpr Real C44a= Real(2.21852991866235601389);
    constexpr Real C44b= Real(8.87411967464942405556);
    Num x2 = x*x, y2 = y*y, z2 = z*z;
    Num t73 = Real(7)*z2 - Num(Real(3)), t71 = Real(7)*z2 - Num(Real(1));
    Num x2my2 = x2 - y2, xy = x * y;
    out[0] = C40  * ((Real(35)*z2 - Num(Real(30)))*z2 + Num(Real(3)));
    out[1] = C41  * x * z * t73;
    out[2] = C41  * y * z * t73;
    out[3] = C42a * x2my2 * t71;
    out[4] = C42b * xy * t71;
    out[5] = C43  * x * z * (x2 - Real(3)*y2);
    out[6] = C43  * y * z * (Real(3)*x2 - y2);
    out[7] = C44a * (x2*x2 - Real(6)*x2*y2 + y2*y2);
    out[8] = C44b * xy * x2my2;
}

template <typename Num>
__host__ __device__ __forceinline__ void eval_sh4_bwd_num(
    Num x, Num y, Num z, const Num g[9], Num& gx, Num& gy, Num& gz)
{
    using Real = typename ScalarOf<Num>::type;
    constexpr Real C40 = Real(0.375);
    constexpr Real C41 = Real(2.37170824512628445759);
    constexpr Real C42a= Real(1.67705098312484227231);
    constexpr Real C42b= Real(3.35410196624968454461);
    constexpr Real C43 = Real(6.27495019900556660378);
    constexpr Real C44a= Real(2.21852991866235601389);
    constexpr Real C44b= Real(8.87411967464942405556);
    Num x2 = x*x, y2 = y*y, z2 = z*z;
    Num t73 = Real(7)*z2 - Num(Real(3)), t71 = Real(7)*z2 - Num(Real(1));
    Num t21 = Real(21)*z2 - Num(Real(3));
    gx += g[1]*C41*(z*t73) + g[3]*C42a*(Real(2)*x*t71) + g[4]*C42b*(y*t71)
        + g[5]*C43*(z*(Real(3)*x2 - Real(3)*y2)) + g[6]*C43*(Real(6)*x*y*z)
        + g[7]*C44a*(Real(4)*x*x2 - Real(12)*x*y2) + g[8]*C44b*(y*(Real(3)*x2 - y2));
    gy += g[2]*C41*(z*t73) + g[3]*C42a*(Real(-2)*y*t71) + g[4]*C42b*(x*t71)
        + g[5]*C43*(Real(-6)*x*y*z) + g[6]*C43*(z*(Real(3)*x2 - Real(3)*y2))
        + g[7]*C44a*(Real(-12)*x2*y + Real(4)*y*y2) + g[8]*C44b*(x*(x2 - Real(3)*y2));
    gz += g[0]*C40*(z*(Real(140)*z2 - Num(Real(60))))
        + g[1]*C41*(x*t21) + g[2]*C41*(y*t21)
        + g[3]*C42a*(Real(14)*z*(x2 - y2)) + g[4]*C42b*(Real(14)*x*y*z)
        + g[5]*C43*(x*(x2 - Real(3)*y2)) + g[6]*C43*(y*(Real(3)*x2 - y2));
}

// ============================================================================
// 4. Exact Spherical-Quadrature Gaunt Tables for all 7 v3 Triples:
//    (1,1,2), (2,2,2), (1,2,3), (2,3,3), (1,3,4), (2,2,4), (3,3,4)
//    Uses 16-pt Gauss-Legendre in cos(theta) x 32-pt uniform in phi (exact for deg <= 31!)
// ============================================================================
struct GauntEntry {
    int m1, m2, m3;
    double val;
};

struct AllGauntTables {
    std::vector<GauntEntry> g112, g222, g123, g233, g134, g224, g334;
};

inline AllGauntTables build_exact_gaunt_tables() {
    // 16-point Gauss-Legendre nodes & weights on [-1, 1] (symmetric pairs)
    static const double gl_x[8] = {
        0.095012509837637440185, 0.281603550779258913230,
        0.458016777657227386342, 0.617876244402643748447,
        0.755404408355003033895, 0.865631202387831743880,
        0.944575023073232576078, 0.989400934991649932596
    };
    static const double gl_w[8] = {
        0.189450610455068496285, 0.182603415044923588867,
        0.169156519395002538189, 0.149595988816576732081,
        0.124628971255533872052, 0.095158511682492784810,
        0.062253523938647892863, 0.027152459411754094852
    };
    const int nphi = 32;
    const double dphi = 6.283185307179586476925 / double(nphi);

    auto integrate_triple = [&](int l1, int l2, int l3, std::vector<GauntEntry>& out) {
        int d1 = 2*l1 + 1, d2 = 2*l2 + 1, d3 = 2*l3 + 1;
        std::vector<double> acc((size_t)d1 * d2 * d3, 0.0);
        for (int iq = 0; iq < 16; ++iq) {
            double z = (iq < 8) ? -gl_x[7 - iq] : gl_x[iq - 8];
            double wq = (iq < 8) ? gl_w[7 - iq] : gl_w[iq - 8];
            double r_xy = std::sqrt(std::max(0.0, 1.0 - z * z));
            double wt = (wq * dphi) / (4.0 * 3.14159265358979323846);
            for (int ip = 0; ip < nphi; ++ip) {
                double phi = (ip + 0.5) * dphi;
                double x = r_xy * std::cos(phi);
                double y = r_xy * std::sin(phi);
                double y1[3] = {x, y, z}, y2[5], y3[7], y4[9];
                loup_f::eval_sh2_val(x, y, z, y2);
                loup_f::eval_sh3_val(x, y, z, y3);
                loup_f::eval_sh4_val(x, y, z, y4);
                auto get_y = [&](int l) -> const double* {
                    return (l==1)?y1 : (l==2)?y2 : (l==3)?y3 : y4;
                };
                const double *a1 = get_y(l1), *a2 = get_y(l2), *a3 = get_y(l3);
                for (int m1 = 0; m1 < d1; ++m1)
                    for (int m2 = 0; m2 < d2; ++m2) {
                        double a12 = wt * a1[m1] * a2[m2];
                        for (int m3 = 0; m3 < d3; ++m3)
                            acc[((size_t)m1 * d2 + m2) * d3 + m3] += a12 * a3[m3];
                    }
            }
        }
        out.clear();
        for (int m1 = 0; m1 < d1; ++m1)
            for (int m2 = 0; m2 < d2; ++m2)
                for (int m3 = 0; m3 < d3; ++m3) {
                    double v = acc[((size_t)m1 * d2 + m2) * d3 + m3];
                    if (std::fabs(v) > 1e-11) out.push_back({m1, m2, m3, v});
                }
    };

    AllGauntTables T;
    integrate_triple(1, 1, 2, T.g112);
    integrate_triple(2, 2, 2, T.g222);
    integrate_triple(1, 2, 3, T.g123);
    integrate_triple(2, 3, 3, T.g233);
    integrate_triple(1, 3, 4, T.g134);
    integrate_triple(2, 2, 4, T.g224);
    integrate_triple(3, 3, 4, T.g334);
    return T;
}

} // namespace loup_f_g1
