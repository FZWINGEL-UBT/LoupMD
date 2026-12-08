// Loup-T native trainer: device kernels. Spec: plans/loup-t-spec.md.
// Conventions: per-atom matrices are row-major [rows, cols]; a "dual" array holds the primal rows followed by the
// tangent rows (rows R .. 2R-1). Edge e = (i <- j): rcv[e] = i, snd[e] = j, vec_e = x_i - x_j + shift.
#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace loupt {

constexpr int kMaxS = 4;
#ifndef LOUPT_MAXL  // the trainer's largest lmax: 3, or 4 (-DLOUPT_MAXL=4: l 4's power spectrum, K3 paths unchanged)
#define LOUPT_MAXL 3
#endif
static_assert(LOUPT_MAXL == 3 || LOUPT_MAXL == 4, "LOUPT_MAXL is 3 or 4");
constexpr int kMaxL = LOUPT_MAXL;
constexpr int kNL = LOUPT_MAXL + 1;  // per-l arrays, l = 0 .. kMaxL
constexpr int kMaxLM = kNL * kNL;
constexpr int kMaxNB = 12;

template <typename T>
__device__ __forceinline__ T tsqrt(T x) { return sqrt(x); }
template <>
__device__ __forceinline__ float tsqrt<float>(float x) { return sqrtf(x); }
template <typename T>
__device__ __forceinline__ T texp(T x) { return exp(x); }
template <>
__device__ __forceinline__ float texp<float>(float x) { return expf(x); }
template <typename T>
__device__ __forceinline__ T ttanh(T x) { return tanh(x); }
template <>
__device__ __forceinline__ float ttanh<float>(float x) { return tanhf(x); }

// ------------------------------------------------------------------------------ value + gradient numbers
template <typename T>
struct Dn {
    T v, d[3];
};
template <typename T>
__device__ __forceinline__ Dn<T> operator+(const Dn<T>& a, const Dn<T>& b) {
    return {a.v + b.v, {a.d[0] + b.d[0], a.d[1] + b.d[1], a.d[2] + b.d[2]}};
}
template <typename T>
__device__ __forceinline__ Dn<T> operator-(const Dn<T>& a, const Dn<T>& b) {
    return {a.v - b.v, {a.d[0] - b.d[0], a.d[1] - b.d[1], a.d[2] - b.d[2]}};
}
template <typename T>
__device__ __forceinline__ Dn<T> operator*(const Dn<T>& a, const Dn<T>& b) {
    return {a.v * b.v, {a.d[0] * b.v + a.v * b.d[0], a.d[1] * b.v + a.v * b.d[1], a.d[2] * b.v + a.v * b.d[2]}};
}
template <typename T>
__device__ __forceinline__ Dn<T> operator*(T s, const Dn<T>& a) {
    return {s * a.v, {s * a.d[0], s * a.d[1], s * a.d[2]}};
}
template <typename T>
__device__ __forceinline__ T val(const Dn<T>& a) { return a.v; }
template <typename T>
__device__ __forceinline__ T val(T a) { return a; }

// Spherical harmonics of fast_lrsk.analytical_sh_list (component-normalised), homogeneous polynomials in (x, y, z)
template <typename T, typename N>
__device__ __forceinline__ void sh_poly(const N& x, const N& y, const N& z, int L, N* out) {
    const T S3 = (T)1.7320508075688772, S5 = (T)2.23606797749979, S56 = (T)0.9128709291752769,
            S38 = (T)0.6123724356957945, C1 = (T)1.7320508075688772, C2 = (T)2.23606797749979,
            C3 = (T)2.6457513110645907;
    out[0] = (T)0 * x;
    // constant 1 (keeps N's type)
    if constexpr (sizeof(N) == sizeof(T)) {
        out[0] = (N)1;
    } else {
        out[0].v = (T)1; out[0].d[0] = out[0].d[1] = out[0].d[2] = (T)0;
    }
    if (L >= 1) { out[1] = C1 * x; out[2] = C1 * y; out[3] = C1 * z; }
    if (L >= 2) {
        const N y2 = y * y, x2z2 = x * x + z * z;
        const N s20 = S3 * (x * z), s21 = S3 * (x * y), s22 = y2 - (T)0.5 * x2z2, s23 = S3 * (y * z),
                s24 = ((T)0.5 * S3) * (z * z - x * x);
        out[4] = C2 * s20; out[5] = C2 * s21; out[6] = C2 * s22; out[7] = C2 * s23; out[8] = C2 * s24;
        if (L >= 3) {
            const N t4 = (T)4 * y2 - x2z2;
            out[9] = C3 * (S56 * (s20 * z + s24 * x));
            out[10] = C3 * (S5 * (s20 * y));
            out[11] = C3 * (S38 * (t4 * x));
            out[12] = C3 * ((T)0.5 * (y * ((T)2 * y2 - (T)3 * x2z2)));
            out[13] = C3 * (S38 * (z * t4));
            out[14] = C3 * (S5 * (s24 * y));
            out[15] = C3 * (S56 * (s24 * z - s20 * x));
        }
#if LOUPT_MAXL >= 4
        if (L >= 4) {  // real Y_4m x sqrt(4 pi), homogeneous of degree 4 (edge_geo's gradient uses Euler's theorem)
            const N x2 = x * x, z2 = z * z, r2 = x2 + y2 + z2, xy = x * y, yz = y * z, xz = x * z;
            const N a7 = (T)7 * z2 - r2, b7 = (T)7 * z2 - (T)3 * r2, x3y = (T)3 * x2 - y2, xy3 = x2 - (T)3 * y2;
            out[16] = (T)8.874119674649424 * (xy * (x2 - y2));
            out[17] = (T)6.274950199005567 * (yz * x3y);
            out[18] = (T)3.354101966249685 * (xy * a7);
            out[19] = (T)2.3717082451262845 * (yz * b7);
            out[20] = (T)0.375 * ((T)35 * (z2 * z2) - (T)30 * (z2 * r2) + (T)3 * (r2 * r2));
            out[21] = (T)2.3717082451262845 * (xz * b7);
            out[22] = (T)1.6770509831248424 * ((x2 - y2) * a7);
            out[23] = (T)6.274950199005567 * (xz * xy3);
            out[24] = (T)2.218529918662356 * (x2 * xy3 - y2 * x3y);
        }
#endif
    }
}

template <typename T>
__device__ __forceinline__ int l_of(int lm) { return lm == 0 ? 0 : (lm < 4 ? 1 : (lm < 9 ? 2 : (lm < 16 ? 3 : 4))); }

// --ron / --ron2 (flat-top switch): c_sw = {rc1, ron1, rc2, ron2}, the cutoffs as each hop's kernels receive them
// (cast through T on the host). A hop whose r_on is 0 keeps the polynomial envelope 1 - 21t^5 + 35t^6 - 15t^7;
// otherwise env = 1 below r_on and 1 - 10u^3 + 15u^4 - 6u^5 (C2), u = (r - r_on) / (rc - r_on), up to rc.
__constant__ double c_sw[4];
// --rc-pair: rc / rc_ab by species index pair, c_pair_on 0: off (k_force_assemble, k_zsw_force)
__constant__ double c_pair_sc[kMaxS * kMaxS];
__constant__ int c_pair_on;
// --rc-pair: the batch's per-edge rc / rc_ab (k_edge_pair_scale); the force loss's edge tangents are s (v_j - v_i) + eps vec'
__device__ double* d_pair_esc;
template <typename T>
__device__ __forceinline__ T pair_s(int e) {
    return c_pair_on ? (T)d_pair_esc[e] : (T)1;
}
static __global__ void k_edge_pair_scale(int E, const int* __restrict__ rcv, const int* __restrict__ snd, const int* __restrict__ z,
                                  double* __restrict__ esc) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) esc[e] = c_pair_sc[z[rcv[e]] * kMaxS + z[snd[e]]];
}
__constant__ int c_sw_on;
// --rc-ang: {rc1 (the key, cast through T), r_on, r_c}: layer 1's l >= 1 harmonics times s(r), s = 1 below r_on,
// 1 - 10u^3 + 15u^4 - 6u^5 up to r_c, 0 beyond (edge_geo, where rc is layer 1's cutoff)
__constant__ double c_ang[3];
__constant__ int c_ang_on;
__constant__ int c_ang_lm0;  // --rc-ang-lmin L: first switched lm = L^2 (1: l >= 1)
__constant__ int c_basis_r2; // --basis-r2 1: E1 solid harmonics Y_lm(vec/rc) + s=(r/rc)^2 radial (0 rsqrtf!)

// radial basis phi_n(r) and dphi_n/dr (FastLR-SK _chebyshev)
template <typename T>
__device__ __forceinline__ void radial(T r, T rc, T warp, int nb, T* phi, T* dphi) {
    T t = r / rc;
    t = t < (T)0 ? (T)0 : (t > (T)1 ? (T)1 : t);
    const T t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
    T env = (t < (T)1) ? ((T)1 - (T)21 * t5 + (T)35 * t6 - (T)15 * t7) : (T)0;
    T denv = (t < (T)1) ? (-(T)105 * t4 + (T)210 * t5 - (T)105 * t6) : (T)0;  // d env / dt
    if (c_sw_on) {
        const double rd = (double)rc;
        const T ron = (T)(rd == c_sw[2] ? c_sw[3] : (rd == c_sw[0] ? c_sw[1] : 0.0));
        if (ron > (T)0) {
            const T w = rc - ron;
            T u = (r - ron) / w;
            u = u < (T)0 ? (T)0 : (u > (T)1 ? (T)1 : u);
            const T u2 = u * u, u3 = u2 * u;
            env = (u < (T)1) ? ((T)1 - (T)10 * u3 + (T)15 * u3 * u - (T)6 * u3 * u2) : (T)0;
            denv = (u > (T)0 && u < (T)1) ? ((-(T)30 * u2 + (T)60 * u3 - (T)30 * u3 * u) * rc / w) : (T)0;
        }
    }
    const T den = (T)1 + warp * t;
    const T w = ((T)1 + warp) * t / den;
    const T dw = ((T)1 + warp) / (den * den);
    const T x = (T)2 * w - (T)1, dx = (T)2 * dw;
    T tm2 = (T)1, tm1 = x, dm2 = (T)0, dm1 = (T)1;
    const T irc = (T)1 / rc;
#pragma unroll
    for (int n = 0; n < kMaxNB; ++n) {  // to the compile-time bound, so that phi / dphi stay in registers
        if (n < nb) {
            T tn, dn;
            if (n == 0) { tn = (T)1; dn = (T)0; }
            else if (n == 1) { tn = x; dn = (T)1; }
            else {
                tn = (T)2 * x * tm1 - tm2;
                dn = (T)2 * tm1 + (T)2 * x * dm1 - dm2;
                tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
            }
            phi[n] = tn * env;
            dphi[n] = (dn * dx * env + tn * denv) * irc;
        }
    }
}

// E1 (--basis-r2 1): radial basis phi_n(s) in s = r^2 / rc^2, returning dphi[n] = (2/rc) * d(phi_n)/ds
// so that d(phi_n)/dvec = dphi[n] * (vec / rc) — identical structural form to dphi/dr * u, with ZERO rsqrtf!
template <typename T>
__device__ __forceinline__ void radial_r2(T r2, T rc, T warp, int nb, T* phi, T* dphi) {
    const T irc = (T)1 / rc, irc2 = irc * irc;
    T s = r2 * irc2;
    s = s < (T)0 ? (T)0 : (s > (T)1 ? (T)1 : s);
    const T s2 = s * s, s3 = s2 * s;
    T env = (s < (T)1) ? ((T)1 - (T)10 * s3 + (T)15 * s3 * s - (T)6 * s3 * s2) : (T)0;
    T denv = (s < (T)1) ? (-(T)30 * s2 + (T)60 * s3 - (T)30 * s3 * s) : (T)0;  // d env / ds
    if (c_sw_on) {
        const double rd = (double)rc;
        const T ron = (T)(rd == c_sw[2] ? c_sw[3] : (rd == c_sw[0] ? c_sw[1] : 0.0));
        if (ron > (T)0) {
            const T ron_rc = ron * irc, s_on = ron_rc * ron_rc, sw = (T)1 - s_on;
            T u = (s - s_on) / sw;
            u = u < (T)0 ? (T)0 : (u > (T)1 ? (T)1 : u);
            const T u2 = u * u, u3 = u2 * u;
            env = (u < (T)1) ? ((T)1 - (T)10 * u3 + (T)15 * u3 * u - (T)6 * u3 * u2) : (T)0;
            denv = (u > (T)0 && u < (T)1) ? ((-(T)30 * u2 + (T)60 * u3 - (T)30 * u3 * u) / sw) : (T)0;
        }
    }
    const T den = (T)1 + warp * s;
    const T w = ((T)1 + warp) * s / den;
    const T dw = ((T)1 + warp) / (den * den);
    const T x = (T)2 * w - (T)1, dx = (T)2 * dw;
    T tm2 = (T)1, tm1 = x, dm2 = (T)0, dm1 = (T)1;
    const T two_irc = (T)2 * irc;
#pragma unroll
    for (int n = 0; n < kMaxNB; ++n) {
        if (n < nb) {
            T tn, dn;
            if (n == 0) { tn = (T)1; dn = (T)0; }
            else if (n == 1) { tn = x; dn = (T)1; }
            else {
                tn = (T)2 * x * tm1 - tm2;
                dn = (T)2 * tm1 + (T)2 * x * dm1 - dm2;
                tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
            }
            phi[n] = tn * env;
            dphi[n] = (dn * dx * env + tn * denv) * two_irc;
        }
    }
}

// geometry of one edge: Y_lm, grad_vec Y_lm, phi, dphi, r, u
template <typename T>
struct EdgeGeo {
    T r, u[3];
    T Y[kMaxLM], gY[kMaxLM][3];
    T phi[kMaxNB], dphi[kMaxNB];
};
template <typename T>
__device__ __forceinline__ void edge_geo(const T* vec, T rc, T warp, int nb, int L, bool grad, EdgeGeo<T>& g) {
    const T vx = vec[0], vy = vec[1], vz = vec[2];
    const T r2 = vx * vx + vy * vy + vz * vz;
    const int nlm = (L + 1) * (L + 1);
    if (c_basis_r2) {
        const T irc = (T)1 / rc;
        g.r = rc;
        g.u[0] = vx * irc; g.u[1] = vy * irc; g.u[2] = vz * irc;
        if (grad) {
            Dn<T> X{g.u[0], {(T)1, (T)0, (T)0}}, Yv{g.u[1], {(T)0, (T)1, (T)0}}, Z{g.u[2], {(T)0, (T)0, (T)1}};
            Dn<T> o[kMaxLM];
            sh_poly<T, Dn<T>>(X, Yv, Z, L, o);
#pragma unroll
            for (int lm = 0; lm < kMaxLM; ++lm) {
                if (lm < nlm) {
                    g.Y[lm] = o[lm].v;
#pragma unroll
                    for (int k = 0; k < 3; ++k) g.gY[lm][k] = o[lm].d[k] * irc;
                }
            }
        } else {
            sh_poly<T, T>(g.u[0], g.u[1], g.u[2], L, g.Y);
        }
        if (c_ang_on && (double)rc == c_ang[0]) {
            const T ron = (T)c_ang[1], rca = (T)c_ang[2];
            const T s_var = r2 * irc * irc, s_on = (ron * irc) * (ron * irc), s_ca = (rca * irc) * (rca * irc);
            T sv = (T)1, dsv = (T)0;
            if (s_var >= s_ca) sv = (T)0;
            else if (s_var > s_on) {
                const T sw = s_ca - s_on, q = (s_var - s_on) / sw, q2 = q * q, q3 = q2 * q;
                sv = (T)1 - (T)10 * q3 + (T)15 * q3 * q - (T)6 * q3 * q2;
                dsv = ((-(T)30 * q2 + (T)60 * q3 - (T)30 * q3 * q) / sw) * ((T)2 * irc);
            }
#pragma unroll
            for (int lm = 1; lm < kMaxLM; ++lm) {
                if (lm < nlm && lm >= c_ang_lm0) {
                    if (grad) {
#pragma unroll
                        for (int k = 0; k < 3; ++k) g.gY[lm][k] = g.gY[lm][k] * sv + g.Y[lm] * dsv * g.u[k];
                    }
                    g.Y[lm] *= sv;
                }
            }
        }
        radial_r2<T>(r2, rc, warp, nb, g.phi, g.dphi);
        return;
    }
    g.r = tsqrt(r2);
    const T ir = (T)1 / g.r;
    g.u[0] = vx * ir; g.u[1] = vy * ir; g.u[2] = vz * ir;
    if (grad) {
        Dn<T> X{g.u[0], {(T)1, (T)0, (T)0}}, Yv{g.u[1], {(T)0, (T)1, (T)0}}, Z{g.u[2], {(T)0, (T)0, (T)1}};
        Dn<T> o[kMaxLM];
        sh_poly<T, Dn<T>>(X, Yv, Z, L, o);
#pragma unroll
        for (int lm = 0; lm < kMaxLM; ++lm) {
            if (lm < nlm) {
                const T l = (T)l_of<T>(lm);
                g.Y[lm] = o[lm].v;
#pragma unroll
                for (int k = 0; k < 3; ++k) g.gY[lm][k] = (o[lm].d[k] - l * o[lm].v * g.u[k]) * ir;
            }
        }
    } else {
        sh_poly<T, T>(g.u[0], g.u[1], g.u[2], L, g.Y);
    }
    if (c_ang_on && (double)rc == c_ang[0]) {  // --rc-ang: Y_lm s(r) for l >= 1; grad += Y_lm s'(r) u
        const T ron = (T)c_ang[1], rca = (T)c_ang[2];
        T s = (T)1, ds = (T)0;
        if (g.r >= rca) s = (T)0;
        else if (g.r > ron) {
            const T w = rca - ron, q = (g.r - ron) / w, q2 = q * q, q3 = q2 * q;
            s = (T)1 - (T)10 * q3 + (T)15 * q3 * q - (T)6 * q3 * q2;
            ds = (-(T)30 * q2 + (T)60 * q3 - (T)30 * q3 * q) / w;
        }
#pragma unroll
        for (int lm = 1; lm < kMaxLM; ++lm) {
            if (lm < nlm && lm >= c_ang_lm0) {
                if (grad) {
#pragma unroll
                    for (int k = 0; k < 3; ++k) g.gY[lm][k] = g.gY[lm][k] * s + g.Y[lm] * ds * g.u[k];
                }
                g.Y[lm] *= s;
            }
        }
    }
    radial<T>(g.r, rc, warp, nb, g.phi, g.dphi);
}

struct Dims {
    int S, L, nlm, nb, C, K2, K3, n3, H, Din, l1_gram;
    int var;       // 0 none, 1 B2-S, 2 B2-E, 3 B2-V, 4 B2-VT
    int Cm, Cv, Cq, nb2, H2, C2, K2e, D2f, qk_dim, b2v_bilin, b2r_sp, b2r_x, b2r_dq, b2r_vr, b2r_efg, b2r_t3, l2_rv, l2_rq, l2_skip;
    double b2r_rband, b2r_band_w;
    int b2r_far_cm, b2r_far_cv, b2r_far_ct, b2r_far_qmask;
    int b2r_iter, b2r_cm_rel, b2r_cv_rel;
    int F, Fq, nb0, l0dip, l0r2;  // layer 1's sender columns F = S one-hot + Fq layer-0 features (--l0 nb0; l0r2: + short-range r0_short)
    int Fd;  // --l0-dir 1: + Fd = S nb0 directional edge columns tau_e = p_j . u_e (F = S + Fq + Fd; A1, 3 Dec 2026)
    int Fqd; // --l0-quad 1: + Fqd = S nb0 quadrupole edge columns q_e = Q_j : s_2(u_e) (A1, 4 Dec 2026)
    int Fpv; // pdir vector count = (l0dir || l0vec) ? S nb0 : 0
    int l0vec; // --l0-vec Cv0: A1 Form (b) vector sender columns T[lm, c, a, n] -> CG recoupled into A[0..min(L,2)]
    int l0mlp, l0mlpc, l0only_mlp;  // --l0-mlp H0 --l0-mlp-c C0nl: nonlinear per-atom L0 MLP; l0only_mlp (--l0-c -1): no linear Fq in G
    int l0sweepb, nbb;  // --l0-sweepb 1 --r0b r0b: A10 Sweep B code-weighted Cartesian moments p_i = sum R_p(r) c_j u_ij
    int Fc, c0;  // columns C1 sees: F, or Sp + c0 when --l0-c compresses Fw columns with Wl0 (c0 x Fw)
    int Sp, Fw;  // --l0-c: the first Sp columns pass through (S, or 0 with --l0-cs), Wl0 mixes the other Fw = F - Sp
};

// Binary search for the first edge in [e0, e1) with |vec|^2 >= (rc + 1e-4)^2 (rows sorted by ascending |vec|^2).
// The +1e-4 margin keeps boundary edges exact under FP rounding and finite-difference --gradcheck perturbations.
template <typename T>
__device__ __forceinline__ int row_end_rc(int e0, int e1, const T* __restrict__ vec, T rc) {
    const T rp = rc + (T)1e-4;
    const T rc2 = rp * rp;
    int lo = e0, hi = e1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const T* v = vec + 3 * mid;
        if (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] < rc2) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
template <typename T>
__device__ __forceinline__ bool edge_outside_rc(const T* __restrict__ ve, T rc) {
    const T rp = rc + (T)1e-4;
    return ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2] >= rp * rp;
}

// ============================================================================== edge passes, layer 1
// G_i[lm, s, n] = sum_e b_e[lm, n] (mode 0); Gdot_i = sum_e (db_e/dvec_e) . w_e (mode 1), w_e = (v_j - v_i) + eps_g vec_e
// One warp per receiver. Each lane evaluates one edge's geometry (32 edges per chunk) and stages its factors in shared
// memory: mode 0 b = Y[lm] phi[n]; mode 1 db = Yd[lm] phi[n] + Yu[lm] dphi[n] (Yd = gY . w, Yu = Y (u . w)). Then every
// lane owns the (lm, n) slots lane, lane + 32, ... of the [S][nlm][nb] accumulator and adds the chunk's edges to them:
// no shared atomics (the old form issued nlm x nb atomics per lane and edge, all lanes on the same addresses).
// Shared memory per warp: edgeG_warp_smem(); launch through run_edge_G().
template <typename T, int MODE>
__host__ __device__ inline size_t edgeG_warp_smem(const Dims& D) {
    const size_t stage = (size_t)32 * (D.nlm + D.nb) * (MODE == 1 ? 2 : 1);
    return ((size_t)D.S * D.nlm * D.nb + stage) * sizeof(T) + 32 * sizeof(int);
}
template <typename T, int MODE>
__global__ void k_edge_G(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                         const int* __restrict__ zsp, const T* __restrict__ vec, int mode, const T* __restrict__ v,
                         const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ G) {
    extern __shared__ unsigned char smem_raw[];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int i = blockIdx.x * warps + wid;
    const int nlm = D.nlm, nb = D.nb, blk1 = nlm * nb, blk = D.S * blk1;
    unsigned char* base = smem_raw + (size_t)wid * edgeG_warp_smem<T, MODE>(D);
    T* acc = reinterpret_cast<T*>(base);
    T* sA = acc + blk;            // [32][nlm]   Y (mode 0) or Yd (mode 1)
    T* sB = sA + 32 * nlm;        // [32][nb]    phi
    T* sA2 = sB + 32 * nb;        // [32][nlm]   Yu (mode 1)
    T* sB2 = sA2 + 32 * nlm;      // [32][nb]    dphi (mode 1)
    int* ssp = reinterpret_cast<int*>(MODE == 1 ? sB2 + 32 * nb : sA2);
    for (int k = lane; k < blk; k += 32) acc[k] = (T)0;
    if (i >= N) return;  // whole warp leaves together (i is warp-uniform)
    constexpr int kSlots = (kMaxLM * kMaxNB + 31) / 32;
    int slm[kSlots], sn[kSlots];
#pragma unroll
    for (int t = 0; t < kSlots; ++t) {
        const int k = lane + 32 * t;
        slm[t] = k < blk1 ? k / nb : -1;
        sn[t] = k < blk1 ? k % nb : 0;
    }
    const int e0 = row[i];
    const int e1 = __shfl_sync(0xffffffffu, lane == 0 ? row_end_rc<T>(e0, row[i + 1], vec, rc) : 0, 0);
    T vi[3] = {(T)0, (T)0, (T)0};
    const T* ep = nullptr;
    if constexpr (MODE == 1) {
        vi[0] = v[3 * i]; vi[1] = v[3 * i + 1]; vi[2] = v[3 * i + 2];
        ep = eps + 9 * afr[i];
    }
    for (int c = e0; c < e1; c += 32) {
        const int ne = min(32, e1 - c);
        __syncwarp();
        if (lane < ne) {
            const int e = c + lane;
            EdgeGeo<T> g;
            edge_geo<T>(vec + 3 * e, rc, warp, nb, D.L, MODE == 1, g);
            const int j = snd[e];
            ssp[lane] = zsp[j];
            if constexpr (MODE == 0) {
#pragma unroll
                for (int lm = 0; lm < kMaxLM; ++lm)
                    if (lm < nlm) sA[lane * nlm + lm] = g.Y[lm];
#pragma unroll
                for (int n = 0; n < kMaxNB; ++n)
                    if (n < nb) sB[lane * nb + n] = g.phi[n];
            } else {
                const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
                T w[3];
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    w[k] = pair_s<T>(e) * (v[3 * j + k] - vi[k]) + ep[3 * k] * x0 + ep[3 * k + 1] * x1 + ep[3 * k + 2] * x2;
                const T uw = g.u[0] * w[0] + g.u[1] * w[1] + g.u[2] * w[2];
#pragma unroll
                for (int lm = 0; lm < kMaxLM; ++lm)
                    if (lm < nlm) {
                        sA[lane * nlm + lm] = g.gY[lm][0] * w[0] + g.gY[lm][1] * w[1] + g.gY[lm][2] * w[2];
                        sA2[lane * nlm + lm] = g.Y[lm] * uw;
                    }
#pragma unroll
                for (int n = 0; n < kMaxNB; ++n)
                    if (n < nb) { sB[lane * nb + n] = g.phi[n]; sB2[lane * nb + n] = g.dphi[n]; }
            }
        }
        __syncwarp();
        for (int q = 0; q < ne; ++q) {
            T* a = acc + ssp[q] * blk1;
            const T* A = sA + q * nlm;
            const T* Bq = sB + q * nb;
#pragma unroll
            for (int t = 0; t < kSlots; ++t) {
                if (slm[t] >= 0) {
                    T val = A[slm[t]] * Bq[sn[t]];
                    if constexpr (MODE == 1) val += sA2[q * nlm + slm[t]] * sB2[q * nb + sn[t]];
                    a[lane + 32 * t] += val;
                }
            }
        }
    }
    __syncwarp();
    for (int k = lane; k < blk; k += 32) {
        // shared layout [s][lm][n] -> global [lm][s][n]
        const int s = k / blk1, rem = k % blk1, lm = rem / nb, n = rem % nb;
        G[(size_t)i * blk + (lm * D.S + s) * nb + n] = acc[k];
    }
}
template <typename T, int MODE>
inline void run_edge_G(int N, const Dims& D, T rc, T warp, const int* row, const int* snd, const int* zsp, const T* vec,
                       const T* v, const T* eps, const int* afr, T* G, cudaStream_t st) {
    const size_t per = edgeG_warp_smem<T, MODE>(D);
    int warps = (int)(48 * 1024 / per);
    warps = warps < 1 ? 1 : (warps > 4 ? 4 : warps);
    const int nb = (N + warps - 1) / warps;
    if (nb > 0)
        k_edge_G<T, MODE><<<nb, warps * 32, per * warps, st>>>(N, D, rc, warp, row, snd, zsp, vec, MODE, v, eps, afr, G);
}

// g_e += sum_{lm,n} dG_i[lm, s_j, n] db_e[lm,n]/dvec_e   (one thread per edge)
template <typename T>
__global__ void k_edge_force1(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                              const int* __restrict__ zsp, const T* __restrict__ vec, const T* __restrict__ dG,
                              T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, D.nb, D.L, true, geo);
    const int i = rcv[e], s = zsp[snd[e]];
    const T* d = dG + (size_t)i * D.nlm * D.S * D.nb + s * D.nb;
    T gx = (T)0, gy = (T)0, gz = (T)0, bs = (T)0;
#pragma unroll
    for (int lm = 0; lm < kMaxLM; ++lm) {
        if (lm < D.nlm) {
            const T* dl = d + lm * D.S * D.nb;
            T a = (T)0, b = (T)0;
#pragma unroll
            for (int n = 0; n < kMaxNB; ++n)
                if (n < D.nb) { a += dl[n] * geo.phi[n]; b += dl[n] * geo.dphi[n]; }
            gx += a * geo.gY[lm][0]; gy += a * geo.gY[lm][1]; gz += a * geo.gY[lm][2];
            bs += b * geo.Y[lm];
        }
    }
    g[3 * e + 0] += gx + bs * geo.u[0];
    g[3 * e + 1] += gy + bs * geo.u[1];
    g[3 * e + 2] += gz + bs * geo.u[2];
}

// ============================================================================== MicroHop-L layer 0 (--l0 nb0 --r0 r0)
// Linear sender features from j's own edges inside r0 (k_l0_feat):
//   w_j = [kL0Q q_j[s][n0] | kL0D d_s . d_s' for s <= s' (with --l0-dip)],
//   q_j[s][n0] = sum_{k of species s, r_jk < r0} phi0_n0(r_jk),  d_s = sum_{k of species s} phi0_0(r_jk) u_jk,
// phi0 = radial(r, r0, warp, nb0). Layer 1 then sums Y_lm phi_n w_j[f] into G's columns S + f (k_edge_Gf), next to
// the one-hot block, so G stays geometry-only (precomputed per dataset, tangent and force reverse extended,
// reverse_params unchanged). Layout feat[j][Fq]; G[i][lm][F][nb], F = S + Fq.
constexpr int kMaxNB0 = 6;
constexpr int kMaxFq = 2 * kMaxS * kMaxNB0 + 2 * kMaxS * (kMaxS + 1) / 2;
constexpr double kL0Q = 0.5, kL0D = 0.25, kL0P = 0.5, kL0Q2 = 0.5;
constexpr int kMaxFd = kMaxS * kMaxNB0;   // --l0-dir 1: p_j[s n0] (3 values each), tau_e = p_j . u_e
constexpr int kMaxFqd = kMaxS * kMaxNB0;  // --l0-quad 1: Q_j[s n0] (5 values each), q_e = Q_j : s_2(u_e)

// Normalized l=2 polynomials s2[0..4] satisfying sum_m s2[m](u1)*s2[m](u2) = P_2(u1 . u2) on unit vectors,
// plus exact gradient gs2[m][c] = d(s2[m])/d(vec_c) for both unit u=vec/r (basis_r2=false) and solid u=vec/rc (basis_r2=true).
template <typename T>
__device__ __forceinline__ void eval_s2(const T* u, T r, bool basis_r2, bool grad, T* s2, T gs2[5][3]) {
    const T S3 = (T)1.7320508075688772, H3 = (T)0.8660254037844386;
    const T x = u[0], y = u[1], z = u[2];
    s2[0] = S3 * (x * z);
    s2[1] = S3 * (x * y);
    s2[2] = y * y - (T)0.5 * (x * x + z * z);
    s2[3] = S3 * (y * z);
    s2[4] = H3 * (z * z - x * x);
    if (!grad) return;
    const T d[5][3] = {
        { S3 * z,  (T)0,      S3 * x },
        { S3 * y,  S3 * x,    (T)0   },
        { -x,      (T)2 * y,  -z     },
        { (T)0,    S3 * z,    S3 * y },
        { -S3 * x, (T)0,      S3 * z }
    };
    const T ir = (T)1 / r;
    const T hom = basis_r2 ? (T)0 : (T)2;
#pragma unroll
    for (int m = 0; m < 5; ++m)
#pragma unroll
        for (int c = 0; c < 3; ++c)
            gs2[m][c] = (d[m][c] - hom * s2[m] * u[c]) * ir;
}
__host__ __device__ inline int l0_pair(int s, int s2, int S) { return s * S - s * (s - 1) / 2 + (s2 - s); }  // s <= s2

// mode 0: feat; mode 1: feat and featd = d feat / dt along w_jk = (v_k - v_j) + eps_g vec_jk (one thread per atom)
template <typename T>
__global__ void k_l0_feat(int N, Dims D, T r0, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                          const int* __restrict__ zsp, const T* __restrict__ vec, int mode, const T* __restrict__ v,
                          const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ feat, T* __restrict__ featd,
                          T* __restrict__ pdir = nullptr, T* __restrict__ pdird = nullptr, T r0s = (T)0,
                          T* __restrict__ qdir = nullptr, T* __restrict__ qdird = nullptr) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    const int S = D.S, nb0 = D.nb0, nrad = (D.l0r2 ? 2 : 1) * S * nb0;
    T q[2 * kMaxS * kMaxNB0], qd[2 * kMaxS * kMaxNB0], dd[kMaxS][3], ddd[kMaxS][3];
    T qq0[kMaxS][5], qq0d[kMaxS][5];  // --l0-dip 2: Q_s = sum phi_0 s2(u) -> Q_s : Q_s' invariants
    T pp[kMaxFd][3], ppd[kMaxFd][3];  // --l0-dir: p_j[s n0] and its tangent
    for (int f = 0; f < kMaxFd; ++f)
        for (int c = 0; c < 3; ++c) { pp[f][c] = (T)0; ppd[f][c] = (T)0; }
    for (int k = 0; k < 2 * kMaxS * kMaxNB0; ++k) { q[k] = (T)0; qd[k] = (T)0; }
    for (int s = 0; s < kMaxS; ++s) {
        for (int c = 0; c < 3; ++c) { dd[s][c] = (T)0; ddd[s][c] = (T)0; }
        for (int m = 0; m < 5; ++m) { qq0[s][m] = (T)0; qq0d[s][m] = (T)0; }
    }
    T* qj = D.Fqd ? qdir + (size_t)j * D.Fqd * 5 : nullptr;
    T* qjd = (D.Fqd && mode) ? qdird + (size_t)j * D.Fqd * 5 : nullptr;
    if (D.Fqd) {
        for (int k = 0; k < D.Fqd * 5; ++k) { qj[k] = (T)0; if (mode) qjd[k] = (T)0; }
    }
    T vj[3] = {(T)0, (T)0, (T)0};
    const T* ep = nullptr;
    if (mode) { vj[0] = v[3 * j]; vj[1] = v[3 * j + 1]; vj[2] = v[3 * j + 2]; ep = eps + 9 * afr[j]; }
    const int e0_l0 = row[j], e1_l0 = row_end_rc<T>(e0_l0, row[j + 1], vec, r0);
    for (int e = e0_l0; e < e1_l0; ++e) {
        const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
        const T r = tsqrt(x0 * x0 + x1 * x1 + x2 * x2);
        if (r >= r0) continue;
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, r0, warp, nb0, phi, dphi);
        const int k = snd[e], s = zsp[k];
        const T ir = (T)1 / r, u[3] = {x0 * ir, x1 * ir, x2 * ir};
        for (int n = 0; n < nb0; ++n) q[s * nb0 + n] += phi[n];
        T phis[kMaxNB], dphis[kMaxNB];
        const bool in_s = D.l0r2 && r < r0s;
        if (in_s) {
            radial<T>(r, r0s, warp, nb0, phis, dphis);
            for (int n = 0; n < nb0; ++n) q[(S + s) * nb0 + n] += phis[n];
        }
        if (D.l0dip)
            for (int c = 0; c < 3; ++c) dd[s][c] += phi[0] * u[c];
        if (D.Fpv && !D.l0sweepb)
            for (int n = 0; n < nb0; ++n)
                for (int c = 0; c < 3; ++c) pp[s * nb0 + n][c] += phi[n] * u[c];
        T s2[5], gs2[5][3];
        const bool need_s2 = (D.Fqd > 0) || (D.l0dip >= 2);
        if (need_s2) eval_s2<T>(u, r, false, mode != 0, s2, gs2);
        if (D.l0dip >= 2)
            for (int m = 0; m < 5; ++m) qq0[s][m] += phi[0] * s2[m];
        if (D.Fqd) {
            for (int n = 0; n < nb0; ++n)
                for (int m = 0; m < 5; ++m)
                    qj[(s * nb0 + n) * 5 + m] += (T)kL0Q2 * phi[n] * s2[m];
        }
        if (mode) {
            T w[3];
            for (int c = 0; c < 3; ++c) w[c] = pair_s<T>(e) * (v[3 * k + c] - vj[c]) + ep[3 * c] * x0 + ep[3 * c + 1] * x1 + ep[3 * c + 2] * x2;
            const T uw = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int n = 0; n < nb0; ++n) qd[s * nb0 + n] += dphi[n] * uw;
            if (in_s)
                for (int n = 0; n < nb0; ++n) qd[(S + s) * nb0 + n] += dphis[n] * uw;
            if (D.l0dip)
                for (int c = 0; c < 3; ++c) ddd[s][c] += dphi[0] * uw * u[c] + phi[0] * (w[c] - uw * u[c]) * ir;
            if (D.Fpv && !D.l0sweepb)
                for (int n = 0; n < nb0; ++n)
                    for (int c = 0; c < 3; ++c) ppd[s * nb0 + n][c] += dphi[n] * uw * u[c] + phi[n] * (w[c] - uw * u[c]) * ir;
            if (need_s2) {
                T s2d[5];
                for (int m = 0; m < 5; ++m) s2d[m] = gs2[m][0] * w[0] + gs2[m][1] * w[1] + gs2[m][2] * w[2];
                if (D.l0dip >= 2)
                    for (int m = 0; m < 5; ++m) qq0d[s][m] += dphi[0] * uw * s2[m] + phi[0] * s2d[m];
                if (D.Fqd)
                    for (int n = 0; n < nb0; ++n)
                        for (int m = 0; m < 5; ++m)
                            qjd[(s * nb0 + n) * 5 + m] += (T)kL0Q2 * (dphi[n] * uw * s2[m] + phi[n] * s2d[m]);
            }
        }
    }
    if (D.Fpv && !D.l0sweepb)
        for (int f = 0; f < D.Fpv; ++f)
            for (int c = 0; c < 3; ++c) {
                pdir[((size_t)j * D.Fpv + f) * 3 + c] = (T)kL0P * pp[f][c];
                if (mode) pdird[((size_t)j * D.Fpv + f) * 3 + c] = (T)kL0P * ppd[f][c];
            }
    T* f = feat + (size_t)j * D.Fq;
    T* fd = mode ? featd + (size_t)j * D.Fq : nullptr;
    for (int k = 0; k < nrad; ++k) {
        f[k] = (T)kL0Q * q[k];
        if (mode) fd[k] = (T)kL0Q * qd[k];
    }
    if (D.l0dip) {
        const int npair = S * (S + 1) / 2;
        for (int s = 0; s < S; ++s)
            for (int s2 = s; s2 < S; ++s2) {
                const int p = l0_pair(s, s2, S);
                const int x = nrad + p;
                f[x] = (T)kL0D * (dd[s][0] * dd[s2][0] + dd[s][1] * dd[s2][1] + dd[s][2] * dd[s2][2]);
                if (mode)
                    fd[x] = (T)kL0D * (ddd[s][0] * dd[s2][0] + ddd[s][1] * dd[s2][1] + ddd[s][2] * dd[s2][2] +
                                       dd[s][0] * ddd[s2][0] + dd[s][1] * ddd[s2][1] + dd[s][2] * ddd[s2][2]);
                if (D.l0dip >= 2) {
                    T qv = (T)0, qdv = (T)0;
                    for (int m = 0; m < 5; ++m) {
                        qv += qq0[s][m] * qq0[s2][m];
                        if (mode) qdv += qq0d[s][m] * qq0[s2][m] + qq0[s][m] * qq0d[s2][m];
                    }
                    f[nrad + npair + p] = (T)kL0D * qv;
                    if (mode) fd[nrad + npair + p] = (T)kL0D * qdv;
                }
            }
    }
}

// layer 1's G with the feature columns (k_edge_G's scheme; F blocks of [nlm][nb] in the accumulator):
// mode 0: G[lm, z_j, n] += Y phi, G[lm, S + f, n] += Y phi w_j[f];
// mode 1: Gd[lm, z_j, n] += (Y phi)', Gd[lm, S + f, n] += (Y phi)' w_j[f] + Y phi w'_j[f]
template <typename T, int MODE>
__host__ __device__ inline size_t edgeGf_warp_smem(const Dims& D) {
    const size_t stage = (size_t)32 * (D.nlm + D.nb) * (MODE == 1 ? 2 : 1) + (MODE == 1 ? (size_t)32 * D.nlm : 0) +
                         (size_t)32 * (D.Fq + D.Fd + D.Fqd) * (MODE == 1 ? 2 : 1);
    return ((size_t)D.F * D.nlm * D.nb + stage) * sizeof(T) + 32 * sizeof(int);
}
template <typename T, int MODE>
__global__ void k_edge_Gf(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                          const int* __restrict__ zsp, const T* __restrict__ vec, const T* __restrict__ v,
                          const T* __restrict__ eps, const int* __restrict__ afr, const T* __restrict__ feat,
                          const T* __restrict__ featd, T* __restrict__ G, const T* __restrict__ pdir = nullptr,
                          const T* __restrict__ pdird = nullptr, const T* __restrict__ qdir = nullptr,
                          const T* __restrict__ qdird = nullptr) {
    extern __shared__ unsigned char smem_raw[];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int i = blockIdx.x * warps + wid;
    // Fq0: scalar sender cols; Fd: dipole tau_e = p_j . u_e; Fqd: quadrupole q_e = Q_j : s_2(u_e)
    const int nlm = D.nlm, nb = D.nb, blk1 = nlm * nb, S = D.S;
    const int Fq0 = D.Fq, Fd = D.Fd, Fqd = D.Fqd, Fq = Fq0 + Fd + Fqd, blk = D.F * blk1;
    unsigned char* base = smem_raw + (size_t)wid * edgeGf_warp_smem<T, MODE>(D);
    T* acc = reinterpret_cast<T*>(base);
    T* sA = acc + blk;            // [32][nlm]   Y (mode 0) or Yd (mode 1)
    T* sB = sA + 32 * nlm;        // [32][nb]    phi
    T* sA2 = sB + 32 * nb;        // [32][nlm]   Yu (mode 1)
    T* sB2 = sA2 + 32 * nlm;      // [32][nb]    dphi (mode 1)
    T* sY = MODE == 1 ? sB2 + 32 * nb : sA2;   // [32][nlm] Y (mode 1)
    T* sW = MODE == 1 ? sY + 32 * nlm : sY;    // [32][Fq]  w_j
    T* sWd = sW + 32 * Fq;                     // [32][Fq]  w'_j (mode 1)
    int* ssp = reinterpret_cast<int*>(MODE == 1 ? sWd + 32 * Fq : sWd);
    for (int k = lane; k < blk; k += 32) acc[k] = (T)0;
    if (i >= N) return;
    constexpr int kSlots = (kMaxLM * kMaxNB + 31) / 32;
    int slm[kSlots], sn[kSlots];
#pragma unroll
    for (int t = 0; t < kSlots; ++t) {
        const int k = lane + 32 * t;
        slm[t] = k < blk1 ? k / nb : -1;
        sn[t] = k < blk1 ? k % nb : 0;
    }
    const int e0 = row[i];
    const int e1 = __shfl_sync(0xffffffffu, lane == 0 ? row_end_rc<T>(e0, row[i + 1], vec, rc) : 0, 0);
    T vi[3] = {(T)0, (T)0, (T)0};
    const T* ep = nullptr;
    if constexpr (MODE == 1) {
        vi[0] = v[3 * i]; vi[1] = v[3 * i + 1]; vi[2] = v[3 * i + 2];
        ep = eps + 9 * afr[i];
    }
    for (int c = e0; c < e1; c += 32) {
        const int ne = min(32, e1 - c);
        __syncwarp();
        if (lane < ne) {
            const int e = c + lane;
            EdgeGeo<T> g;
            edge_geo<T>(vec + 3 * e, rc, warp, nb, D.L, MODE == 1, g);
            const int j = snd[e];
            ssp[lane] = zsp[j];
            for (int f = 0; f < Fq0; ++f) sW[lane * Fq + f] = feat[(size_t)j * Fq0 + f];
            for (int f = 0; f < Fd; ++f) {
                const T* pj = pdir + ((size_t)j * Fd + f) * 3;
                sW[lane * Fq + Fq0 + f] = pj[0] * g.u[0] + pj[1] * g.u[1] + pj[2] * g.u[2];
            }
            T s2[5], gs2[5][3];
            if (Fqd) {
                eval_s2<T>(g.u, g.r, c_basis_r2 != 0, MODE == 1, s2, gs2);
                for (int f = 0; f < Fqd; ++f) {
                    const T* qj = qdir + ((size_t)j * Fqd + f) * 5;
                    T dot = (T)0;
                    for (int m = 0; m < 5; ++m) dot += qj[m] * s2[m];
                    sW[lane * Fq + Fq0 + Fd + f] = dot;
                }
            }
            if constexpr (MODE == 0) {
#pragma unroll
                for (int lm = 0; lm < kMaxLM; ++lm)
                    if (lm < nlm) sA[lane * nlm + lm] = g.Y[lm];
#pragma unroll
                for (int n = 0; n < kMaxNB; ++n)
                    if (n < nb) sB[lane * nb + n] = g.phi[n];
            } else {
                for (int f = 0; f < Fq0; ++f) sWd[lane * Fq + f] = featd[(size_t)j * Fq0 + f];
                const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
                T w[3];
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    w[k] = pair_s<T>(e) * (v[3 * j + k] - vi[k]) + ep[3 * k] * x0 + ep[3 * k + 1] * x1 + ep[3 * k + 2] * x2;
                const T uw = g.u[0] * w[0] + g.u[1] * w[1] + g.u[2] * w[2];
                if (Fd) {  // tau' = p'_j . u + p_j . u'
                    const T ir = (T)1 / g.r;
                    const T pu_s = c_basis_r2 ? (T)0 : uw;
                    const T ud[3] = {(w[0] - pu_s * g.u[0]) * ir, (w[1] - pu_s * g.u[1]) * ir, (w[2] - pu_s * g.u[2]) * ir};
                    for (int f = 0; f < Fd; ++f) {
                        const T* pj = pdir + ((size_t)j * Fd + f) * 3;
                        const T* pjd = pdird + ((size_t)j * Fd + f) * 3;
                        sWd[lane * Fq + Fq0 + f] = pjd[0] * g.u[0] + pjd[1] * g.u[1] + pjd[2] * g.u[2] +
                                                   pj[0] * ud[0] + pj[1] * ud[1] + pj[2] * ud[2];
                    }
                }
                if (Fqd) {  // q' = Q'_j : s2 + Q_j : s2'
                    T s2d[5];
                    for (int m = 0; m < 5; ++m) s2d[m] = gs2[m][0] * w[0] + gs2[m][1] * w[1] + gs2[m][2] * w[2];
                    for (int f = 0; f < Fqd; ++f) {
                        const T* qj = qdir + ((size_t)j * Fqd + f) * 5;
                        const T* qjd = qdird + ((size_t)j * Fqd + f) * 5;
                        T dot = (T)0;
                        for (int m = 0; m < 5; ++m) dot += qjd[m] * s2[m] + qj[m] * s2d[m];
                        sWd[lane * Fq + Fq0 + Fd + f] = dot;
                    }
                }
#pragma unroll
                for (int lm = 0; lm < kMaxLM; ++lm)
                    if (lm < nlm) {
                        sA[lane * nlm + lm] = g.gY[lm][0] * w[0] + g.gY[lm][1] * w[1] + g.gY[lm][2] * w[2];
                        sA2[lane * nlm + lm] = g.Y[lm] * uw;
                        sY[lane * nlm + lm] = g.Y[lm];
                    }
#pragma unroll
                for (int n = 0; n < kMaxNB; ++n)
                    if (n < nb) { sB[lane * nb + n] = g.phi[n]; sB2[lane * nb + n] = g.dphi[n]; }
            }
        }
        __syncwarp();
        for (int q = 0; q < ne; ++q) {
            T* a = acc + ssp[q] * blk1;
            const T* A = sA + q * nlm;
            const T* Bq = sB + q * nb;
            const T* Wq = sW + q * Fq;
#pragma unroll
            for (int t = 0; t < kSlots; ++t) {
                if (slm[t] >= 0) {
                    const int k = lane + 32 * t;
                    T val = A[slm[t]] * Bq[sn[t]];
                    if constexpr (MODE == 1) {
                        val += sA2[q * nlm + slm[t]] * sB2[q * nb + sn[t]];
                        const T y = sY[q * nlm + slm[t]] * Bq[sn[t]];
                        const T* Wd = sWd + q * Fq;
                        for (int f = 0; f < Fq; ++f) acc[(S + f) * blk1 + k] += val * Wq[f] + y * Wd[f];
                    } else {
                        for (int f = 0; f < Fq; ++f) acc[(S + f) * blk1 + k] += val * Wq[f];
                    }
                    a[k] += val;
                }
            }
        }
    }
    __syncwarp();
    for (int k = lane; k < blk; k += 32) {
        // shared layout [f][lm][n] -> global [lm][f][n]
        const int f = k / blk1, rem = k % blk1, lm = rem / nb, n = rem % nb;
        G[(size_t)i * blk + (lm * D.F + f) * nb + n] = acc[k];
    }
}
template <typename T, int MODE>
inline void run_edge_Gf(int N, const Dims& D, T rc, T warp, const int* row, const int* snd, const int* zsp, const T* vec,
                        const T* v, const T* eps, const int* afr, const T* feat, const T* featd, T* G, cudaStream_t st,
                        const T* pdir = nullptr, const T* pdird = nullptr, const T* qdir = nullptr, const T* qdird = nullptr) {
    const size_t per = edgeGf_warp_smem<T, MODE>(D);
    int warps = (int)(48 * 1024 / per);
    warps = warps < 1 ? 1 : (warps > 4 ? 4 : warps);
    if (per * warps > 48 * 1024)
        cudaFuncSetAttribute(k_edge_Gf<T, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(per * warps));
    const int nb = (N + warps - 1) / warps;
    if (nb > 0)
        k_edge_Gf<T, MODE><<<nb, warps * 32, per * warps, st>>>(N, D, rc, warp, row, snd, zsp, vec, v, eps, afr, feat, featd, G,
                                                                 pdir, pdird, qdir, qdird);
}

// g_e += sum_{lm,n} (dG_i[lm, z_j, n] + sum_f w_j[f] dG_i[lm, S + f, n]) d(Y phi)_e/dvec_e;
// fbar_j[f] += sum_{lm,n} dG_i[lm, S + f, n] Y phi   (one thread per edge; fbar zeroed by the caller)
template <typename T>
__global__ void k_edge_force1f(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                               const int* __restrict__ zsp, const T* __restrict__ vec, const T* __restrict__ dG,
                               const T* __restrict__ feat, T* __restrict__ g, T* __restrict__ fbar,
                               const T* __restrict__ pdir = nullptr, T* __restrict__ pbar = nullptr,
                               const T* __restrict__ qdir = nullptr, T* __restrict__ qbar = nullptr) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, D.nb, D.L, true, geo);
    // columns S .. S+Fq0-1: scalar; S+Fq0 .. +Fd-1: tau_e = p_j.u_e; S+Fq0+Fd .. +Fqd-1: q_e = Q_j:s_2(u_e)
    const int i = rcv[e], j = snd[e], s = zsp[j], S = D.S, Fq0 = D.Fq, Fd = D.Fd, Fqd = D.Fqd, Fq = Fq0 + Fd + Fqd, Fnb = D.F * D.nb;
    const T* d = dG + (size_t)i * D.nlm * Fnb;
    T wj[kMaxFq + kMaxFd + kMaxFqd];
    for (int f = 0; f < Fq0; ++f) wj[f] = feat[(size_t)j * Fq0 + f];
    for (int f = 0; f < Fd; ++f) {
        const T* pj = pdir + ((size_t)j * Fd + f) * 3;
        wj[Fq0 + f] = pj[0] * geo.u[0] + pj[1] * geo.u[1] + pj[2] * geo.u[2];
    }
    T s2[5], gs2[5][3];
    if (Fqd) {
        eval_s2<T>(geo.u, geo.r, c_basis_r2 != 0, true, s2, gs2);
        for (int f = 0; f < Fqd; ++f) {
            const T* qj = qdir + ((size_t)j * Fqd + f) * 5;
            T dot = (T)0;
            for (int m = 0; m < 5; ++m) dot += qj[m] * s2[m];
            wj[Fq0 + Fd + f] = dot;
        }
    }
    T fb[kMaxFq + kMaxFd + kMaxFqd];
    for (int f = 0; f < Fq; ++f) fb[f] = (T)0;
    T gx = (T)0, gy = (T)0, gz = (T)0, bs = (T)0;
    for (int lm = 0; lm < D.nlm; ++lm) {
        const T* dl = d + lm * Fnb;
        T a = (T)0, b = (T)0;
        for (int n = 0; n < D.nb; ++n) {
            T dn = dl[s * D.nb + n];
            const T yp = geo.Y[lm] * geo.phi[n];
            for (int f = 0; f < Fq; ++f) {
                const T x = dl[(S + f) * D.nb + n];
                dn += wj[f] * x;
                fb[f] += x * yp;
            }
            a += dn * geo.phi[n]; b += dn * geo.dphi[n];
        }
        gx += a * geo.gY[lm][0]; gy += a * geo.gY[lm][1]; gz += a * geo.gY[lm][2];
        bs += b * geo.Y[lm];
    }
    T dx = (T)0, dy = (T)0, dz = (T)0;
    if (Fd) {  // dtau / dvec_e = (p_j - (p_j . u) u) / r  (or p_j / rc when c_basis_r2);  pbar_j[f] += (dE / dtau[f]) u
        const T ir = (T)1 / geo.r;
        for (int f = 0; f < Fd; ++f) {
            const T* pj = pdir + ((size_t)j * Fd + f) * 3;
            const T t = fb[Fq0 + f], pu = c_basis_r2 ? (T)0 : wj[Fq0 + f];
            dx += t * (pj[0] - pu * geo.u[0]) * ir;
            dy += t * (pj[1] - pu * geo.u[1]) * ir;
            dz += t * (pj[2] - pu * geo.u[2]) * ir;
            for (int c = 0; c < 3; ++c) atomicAdd(pbar + ((size_t)j * Fd + f) * 3 + c, t * geo.u[c]);
        }
    }
    if (Fqd) {  // dq / dvec_e = Q_j : gs2; qbar_j[f, m] += (dE / dq[f]) s2[m]
        for (int f = 0; f < Fqd; ++f) {
            const T* qj = qdir + ((size_t)j * Fqd + f) * 5;
            const T t = fb[Fq0 + Fd + f];
            for (int m = 0; m < 5; ++m) {
                dx += t * qj[m] * gs2[m][0];
                dy += t * qj[m] * gs2[m][1];
                dz += t * qj[m] * gs2[m][2];
                atomicAdd(qbar + ((size_t)j * Fqd + f) * 5 + m, t * s2[m]);
            }
        }
    }
    g[3 * e + 0] += gx + bs * geo.u[0] + dx;
    g[3 * e + 1] += gy + bs * geo.u[1] + dy;
    g[3 * e + 2] += gz + bs * geo.u[2] + dz;
    for (int f = 0; f < Fq0; ++f) atomicAdd(fbar + (size_t)j * Fq0 + f, fb[f]);
}

// g_e += sum_f fbar_j[f] d w_j[f] / dvec_e over j's edges inside r0 (one thread per atom j; each edge has one receiver)
template <typename T>
__global__ void k_l0_force(int N, Dims D, T r0, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                           const int* __restrict__ zsp, const T* __restrict__ vec, const T* __restrict__ fbar, T* __restrict__ g,
                           const T* __restrict__ pbar = nullptr, T r0s = (T)0, const T* __restrict__ qbar = nullptr) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    const int S = D.S, nb0 = D.nb0, nrad = (D.l0r2 ? 2 : 1) * S * nb0;
    const T* fb = fbar + (size_t)j * D.Fq;
    const T* pb = (D.Fpv && !D.l0sweepb) ? pbar + (size_t)j * D.Fpv * 3 : nullptr;
    const T* qb0 = D.Fqd ? qbar + (size_t)j * D.Fqd * 5 : nullptr;
    T a[kMaxS][3], aq[kMaxS][5];
    for (int s = 0; s < kMaxS; ++s) {
        for (int c = 0; c < 3; ++c) a[s][c] = (T)0;
        for (int m = 0; m < 5; ++m) aq[s][m] = (T)0;
    }
    const int e0_f0 = row[j], e1_f0 = row_end_rc<T>(e0_f0, row[j + 1], vec, r0);
    if (D.l0dip) {
        const int npair = S * (S + 1) / 2;
        T dd[kMaxS][3], qq0[kMaxS][5];
        for (int s = 0; s < kMaxS; ++s) {
            for (int c = 0; c < 3; ++c) dd[s][c] = (T)0;
            for (int m = 0; m < 5; ++m) qq0[s][m] = (T)0;
        }
        for (int e = e0_f0; e < e1_f0; ++e) {
            const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
            const T r = tsqrt(x0 * x0 + x1 * x1 + x2 * x2);
            if (r >= r0) continue;
            T phi[kMaxNB], dphi[kMaxNB];
            radial<T>(r, r0, warp, nb0, phi, dphi);
            const int s = zsp[snd[e]];
            const T ir = (T)1 / r, u[3] = {x0 * ir, x1 * ir, x2 * ir};
            dd[s][0] += phi[0] * u[0]; dd[s][1] += phi[0] * u[1]; dd[s][2] += phi[0] * u[2];
            if (D.l0dip >= 2) {
                T s2[5], gs2[5][3];
                eval_s2<T>(u, r, false, false, s2, gs2);
                for (int m = 0; m < 5; ++m) qq0[s][m] += phi[0] * s2[m];
            }
        }
        // a_s = d L / d d_s; aq_s = d L / d Q_s
        for (int s = 0; s < S; ++s)
            for (int s2 = 0; s2 < S; ++s2) {
                const int p = s <= s2 ? l0_pair(s, s2, S) : l0_pair(s2, s, S);
                const T mul = (s == s2 ? (T)2 : (T)1);
                const T c = (T)kL0D * fb[nrad + p] * mul;
                for (int k = 0; k < 3; ++k) a[s][k] += c * dd[s2][k];
                if (D.l0dip >= 2) {
                    const T cq = (T)kL0D * fb[nrad + npair + p] * mul;
                    for (int m = 0; m < 5; ++m) aq[s][m] += cq * qq0[s2][m];
                }
            }
    }
    for (int e = e0_f0; e < e1_f0; ++e) {
        const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
        const T r = tsqrt(x0 * x0 + x1 * x1 + x2 * x2);
        if (r >= r0) continue;
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, r0, warp, nb0, phi, dphi);
        const int s = zsp[snd[e]];
        const T ir = (T)1 / r, u[3] = {x0 * ir, x1 * ir, x2 * ir};
        T coef = (T)0;
        for (int n = 0; n < nb0; ++n) coef += fb[s * nb0 + n] * (T)kL0Q * dphi[n];
        if (D.l0r2 && r < r0s) {
            T phis[kMaxNB], dphis[kMaxNB];
            radial<T>(r, r0s, warp, nb0, phis, dphis);
            for (int n = 0; n < nb0; ++n) coef += fb[(S + s) * nb0 + n] * (T)kL0Q * dphis[n];
        }
        T gv[3] = {coef * u[0], coef * u[1], coef * u[2]};
        if (D.l0dip) {
            const T ua = u[0] * a[s][0] + u[1] * a[s][1] + u[2] * a[s][2];
            for (int c = 0; c < 3; ++c) gv[c] += dphi[0] * ua * u[c] + phi[0] * ir * (a[s][c] - ua * u[c]);
        }
        if (D.Fpv && !D.l0sweepb)  // p_j[s n] = kL0P sum phi_n u: dp / dvec = kL0P (dphi_n u u^T + phi_n (I - u u^T) / r)
            for (int n = 0; n < nb0; ++n) {
                const T* b = pb + (size_t)(s * nb0 + n) * 3;
                const T bu = b[0] * u[0] + b[1] * u[1] + b[2] * u[2];
                for (int c = 0; c < 3; ++c)
                    gv[c] += (T)kL0P * (dphi[n] * bu * u[c] + phi[n] * ir * (b[c] - bu * u[c]));
            }
        if (D.Fqd || D.l0dip >= 2) {
            T s2[5], gs2[5][3];
            eval_s2<T>(u, r, false, true, s2, gs2);
            if (D.l0dip >= 2) {
                T qs = (T)0;
                for (int m = 0; m < 5; ++m) qs += aq[s][m] * s2[m];
                for (int c = 0; c < 3; ++c) {
                    T qg = (T)0;
                    for (int m = 0; m < 5; ++m) qg += aq[s][m] * gs2[m][c];
                    gv[c] += dphi[0] * qs * u[c] + phi[0] * qg;
                }
            }
            if (D.Fqd) {  // Q_j[s n m] = kL0Q2 sum phi_n s2[m](u): dQ / dvec = kL0Q2 (dphi_n s2 u^T + phi_n gs2)
                for (int n = 0; n < nb0; ++n) {
                    const T* qb = qb0 + (size_t)(s * nb0 + n) * 5;
                    T qs = (T)0;
                    for (int m = 0; m < 5; ++m) qs += qb[m] * s2[m];
                    for (int c = 0; c < 3; ++c) {
                        T qg = (T)0;
                        for (int m = 0; m < 5; ++m) qg += qb[m] * gs2[m][c];
                        gv[c] += (T)kL0Q2 * (dphi[n] * qs * u[c] + phi[n] * qg);
                    }
                }
            }
        }
        g[3 * e + 0] += gv[0]; g[3 * e + 1] += gv[1]; g[3 * e + 2] += gv[2];
    }
}

// switch term: g_e += Eml_i dsw_e for the ZBL-switch edges
template <typename T>
__global__ void k_zsw_force(int Ez, const int* __restrict__ zedge, const int* __restrict__ rcv, const T* __restrict__ dsw,
                            const T* __restrict__ Eml, T* __restrict__ g, const int* __restrict__ z = nullptr,
                            const int* __restrict__ snd = nullptr) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= Ez) return;
    const int e = zedge[k];
    T em = Eml[rcv[e]];
    if (c_pair_on && z != nullptr) em /= (T)c_pair_sc[z[rcv[e]] * kMaxS + z[snd[e]]];  // --rc-pair: see k_force_assemble
    for (int c = 0; c < 3; ++c) g[3 * e + c] += em * dsw[3 * k + c];
}

// swdot_i = sum_{zsw e of i} dsw_e . w_e
template <typename T>
__global__ void k_zsw_tangent(int Ez, const int* __restrict__ zedge, const int* __restrict__ rcv, const int* __restrict__ snd,
                              const T* __restrict__ vec, const T* __restrict__ dsw, const T* __restrict__ v,
                              const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ swdot) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= Ez) return;
    const int e = zedge[k], i = rcv[e], j = snd[e];
    const T* ep = eps + 9 * afr[i];
    T s = (T)0;
    for (int c = 0; c < 3; ++c) {
        const T w = v[3 * j + c] - v[3 * i + c] + (ep[3 * c] * vec[3 * e] + ep[3 * c + 1] * vec[3 * e + 1] + ep[3 * c + 2] * vec[3 * e + 2]) / pair_s<T>(e);  // ZBL: real vector
        s += dsw[3 * k + c] * w;
    }
    atomicAdd(swdot + i, s);
}

// --rc-pair: rc / rc_ab by species index pair (kMaxS x kMaxS), c_pair_on 0: off. The model's vec is vec * s and g_e its
// gradient; ZBL adds dsw / s (k_zsw_force), so F uses s g_e and the virial vec' (x) g_e stays exact

// F_i = Fzbl_i + sum_{e in row(i)} (g[rev e] - g[e]);  per-atom virial sum_{e in row(i)} sym(vec_e (x) g_e)
// (--rc-pair: g scaled by the edge's s in F; z (species index) and snd needed then)
template <typename T>
__global__ void k_force_assemble(int N, const int* __restrict__ row, const int* __restrict__ rev, const T* __restrict__ vec,
                                 const T* __restrict__ g, const T* __restrict__ Fz, T* __restrict__ F, T* __restrict__ vir_a,
                                 const int* __restrict__ z = nullptr, const int* __restrict__ snd = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    T f[3] = {Fz[3 * i], Fz[3 * i + 1], Fz[3 * i + 2]};
    T w[9] = {};
    const bool pr = c_pair_on && z != nullptr;
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const int r = rev[e];
        const T* ge = g + 3 * e;
        const T* ve = vec + 3 * e;
        const T s = pr ? (T)c_pair_sc[z[i] * kMaxS + z[snd[e]]] : (T)1;
        for (int c = 0; c < 3; ++c) f[c] += s * (g[3 * r + c] - ge[c]);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) w[3 * a + b] += (T)0.5 * (ve[a] * ge[b] + ve[b] * ge[a]);
    }
    for (int c = 0; c < 3; ++c) F[3 * i + c] = f[c];
    for (int c = 0; c < 9; ++c) vir_a[9 * i + c] = w[c];
}

// per-frame sums: E_g = sum_i (sw Eml + ez + e0[z]) and Vir_g = sum_i vir_a + Vzbl_g (one block per frame)
template <typename T>
__global__ void k_frame_reduce(int B, const int* __restrict__ aoff, const int* __restrict__ zsp, const T* __restrict__ sw,
                               const T* __restrict__ Eml, const T* __restrict__ ez, const T* __restrict__ e0,
                               const T* __restrict__ vir_a, const T* __restrict__ Vz, T* __restrict__ Eg,
                               T* __restrict__ Vg, T* __restrict__ enode, const T* __restrict__ et = nullptr) {
    const int f = blockIdx.x;
    if (f >= B) return;
    __shared__ double red[10][256];
    double acc[10] = {};
    for (int i = aoff[f] + threadIdx.x; i < aoff[f + 1]; i += blockDim.x) {
        const T en = sw[i] * Eml[i] + ez[i] + (et ? et[i] : (T)0);  // et: --tail-rc's pair energy
        enode[i] = en;
        acc[0] += (double)(en + e0[zsp[i]]);
        for (int c = 0; c < 9; ++c) acc[1 + c] += (double)vir_a[9 * i + c];
    }
    for (int c = 0; c < 10; ++c) red[c][threadIdx.x] = acc[c];
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            for (int c = 0; c < 10; ++c) red[c][threadIdx.x] += red[c][threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        Eg[f] = (T)red[0][0];
        for (int c = 0; c < 9; ++c) Vg[9 * f + c] = (T)red[1 + c][0] + Vz[9 * f + c];
    }
}

// ============================================================================== per-atom maps, layer 1
// Gx_l[(i, m), zi*F*nb + s*nb + n] = G[i, lm0 + m, s, n] (zero outside the receiver-species block; s < F sender columns)
template <typename T>
__global__ void k_build_gx(int N, Dims D, int l, const int* __restrict__ zsp, const T* __restrict__ G, T* __restrict__ Gx) {
    const int m2 = 2 * l + 1, cols = D.S * D.Fc * D.nb, blk = D.Fc * D.nb;
    const long tot = (long)N * m2 * cols;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int c = (int)(t % cols);
    const long rr = t / cols;
    const int i = (int)(rr / m2), m = (int)(rr % m2);
    const int zb = c / blk, sn = c % blk;
    Gx[t] = (zb == zsp[i]) ? G[((size_t)i * D.nlm + l * l + m) * blk + sn] : (T)0;
}
template <typename T>
__global__ void k_extract_dG(int N, Dims D, int l, const int* __restrict__ zsp, const T* __restrict__ Gxb, T* __restrict__ dG) {
    const int m2 = 2 * l + 1, cols = D.S * D.Fc * D.nb, blk = D.Fc * D.nb;
    const long tot = (long)N * m2 * blk;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int sn = (int)(t % blk);
    const long rr = t / blk;
    const int i = (int)(rr / m2), m = (int)(rr % m2);
    dG[((size_t)i * D.nlm + l * l + m) * blk + sn] = Gxb[rr * cols + zsp[i] * blk + sn];
}

// HubNet (--hub): zero the rows of atoms whose species is not a hub (bit s of hubm); row r of Y (K columns)
// belongs to atom (r / per) % N, so both halves of a dual buffer are covered
template <typename T>
__global__ void k_hub_mask(long rows, int N, int per, int K, const int* __restrict__ zsp, int hubm, T* __restrict__ Y) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * K) return;
    const int i = (int)((t / K / per) % N);
    if (!((hubm >> zsp[i]) & 1)) Y[t] = (T)0;
}

// --g16: x <- the binary16 number nearest x (layer 1's G as the engine's kt_v16_k3 reads it, bit 15: high halves)
template <typename T>
__global__ void k_round_half(long n, T* __restrict__ x) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (T)__half2float(__float2half_rn((float)x[i]));
}

// --q16: x[r][c] <- the binary16 number nearest x s / s (s = sc[c - c0] for c >= c0 when sc is given, else 1); diff:
// x <- that minus x (the fold's correction D = r16(F) - F)
template <typename T>
__global__ void k_q16(long n, int cols, T* __restrict__ x, const T* __restrict__ sc, int c0, int diff) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % cols);
    const T s = (sc && c >= c0) ? sc[c - c0] : (T)1;
    const T v = x[i];
    const float vs = (float)(v * s);
    const T q = (fabsf(vs) > 32768.0f)
        ? (T)__half2float(__float2half_rn(fminf(fmaxf((float)v, -65504.0f), 65504.0f)))
        : (T)__half2float(__float2half_rn(vs)) / s;
    x[i] = diff ? q - v : q;
}

// --tail-rc in the V16 bench (3 Dec 2026): E_t = 1/2 sum_i sum_{j in N_RT(i)} sum_k Wt[p(z_i, z_j), k] b_k(r_ij), the
// full list as 4 B index entries (sender << 5 | image code, positions and <= 32 shifts as V16's), eight lanes an atom,
// receiver-owned (no atomics): et[i] = 1/2 sum_j V_ij, F_i -= sum_j V'_ij vec / r. Wt in shared memory (P K <= 512)
template <typename T>
__global__ void __launch_bounds__(256) k_v16_tail(int N, const int* __restrict__ row, const unsigned* __restrict__ il,
                                                  const float4* __restrict__ pos, const float4* __restrict__ sh,
                                                  const T* __restrict__ Wt, int S, int K, float rt, float amp,
                                                  T* __restrict__ et, T* __restrict__ F) {
    __shared__ float sW[512];
    const int PK = S * (S + 1) / 2 * K;
    for (int k = threadIdx.x; k < PK && k < 512; k += blockDim.x) sW[k] = (float)Wt[k];
    __syncthreads();
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 3, sub = threadIdx.x & 7;
    const bool act = g < N;  // no early return: the group's shuffles below use the full mask
    const float4 pi = act ? pos[g] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int zi = (int)__float_as_uint(pi.w);
    const float irt = 1.0f / rt, rt2 = rt * rt;
    float e = 0.0f, fx = 0.0f, fy = 0.0f, fz = 0.0f;
    const int q0 = act ? row[g] : 0, q1 = act ? row[g + 1] : 0;
    for (int q = q0 + sub; q < q1; q += 8) {
        const unsigned u = il[q];
        const float4 pk = pos[u >> 5], s = sh[u & 31u];
        const float vx = pi.x - pk.x + s.x, vy = pi.y - pk.y + s.y, vz = pi.z - pk.z + s.z;
        const float r2 = vx * vx + vy * vy + vz * vz;
        if (r2 >= rt2) continue;
        const float rinv = rsqrtf(r2), r = r2 * rinv;
        const int zj = (int)__float_as_uint(pk.w);
        const int a = min(zi, zj), b = max(zi, zj);
        const float* w = sW + (a * S - a * (a - 1) / 2 + (b - a)) * K;
        const float x = r * irt, uu = 1.0f - x * x, fc = uu * uu * uu, dfc = -6.0f * x * uu * uu * irt;
        const float t = 2.0f * x - 1.0f, dtdr = 2.0f * irt;
        // sum_k w_k T_k(t) and its t-derivative by the recurrence (T_0 = 1, T_1 = t)
        float Tm = 1.0f, Tk = t, dTm = 0.0f, dTk = 1.0f, sv = w[0], sd = 0.0f;
        for (int k = 1; k < K; ++k) {
            sv = fmaf(w[k], Tk, sv);
            sd = fmaf(w[k], dTk, sd);
            const float Tn = 2.0f * t * Tk - Tm, dTn = 2.0f * Tk + 2.0f * t * dTk - dTm;
            Tm = Tk; dTm = dTk; Tk = Tn; dTk = dTn;
        }
        const float V = amp * fc * sv, dV = amp * (dfc * sv + fc * sd * dtdr);
        e += 0.5f * V;
        const float c = dV * rinv;
        fx -= c * vx; fy -= c * vy; fz -= c * vz;
    }
    for (int o = 4; o; o >>= 1) {
        e += __shfl_xor_sync(0xffffffffu, e, o);
        fx += __shfl_xor_sync(0xffffffffu, fx, o);
        fy += __shfl_xor_sync(0xffffffffu, fy, o);
        fz += __shfl_xor_sync(0xffffffffu, fz, o);
    }
    if (act && sub == 0) {
        et[g] = (T)e;
        F[3 * (size_t)g] += (T)fx; F[3 * (size_t)g + 1] += (T)fy; F[3 * (size_t)g + 2] += (T)fz;
    }
}

// The tail as a table (B200 round n: k_v16_tail's Chebyshev form cost 0.43 ns/atom-step at 56 pairs an atom, latency-bound):
// per species pair p a cubic in u = r^2 on NI uniform intervals of [0, RT^2], tab[p NI + i] = (a, b, c, d), V = a + f (b +
// f (c + f d)), f = u / du - i. F_i -= 2 dV/du vec (no square root); E_i = 1/2 sum_j V. Same list and lanes as above
template <typename T, int LPA = 8>  // LPA lanes an atom (8 / 16 / 32)
__global__ void __launch_bounds__(256) k_v16_tail_tab(int N, const int* __restrict__ row, const unsigned* __restrict__ il,
                                                      const float4* __restrict__ pos, const float4* __restrict__ sh,
                                                      const float4* __restrict__ tab, int S, int NI, float rt2, float idu,
                                                      T* __restrict__ et, T* __restrict__ F) {
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) / LPA, sub = threadIdx.x & (LPA - 1);
    const bool act = g < N;
    const float4 pi = act ? pos[g] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int zi = (int)__float_as_uint(pi.w);
    float e = 0.0f, fx = 0.0f, fy = 0.0f, fz = 0.0f;
    const int q0 = act ? row[g] : 0, q1 = act ? row[g + 1] : 0;
    for (int q = q0 + sub; q < q1; q += LPA) {
        const unsigned u_ = il[q];
        const float4 pk = pos[u_ >> 5], s = sh[u_ & 31u];
        const float vx = pi.x - pk.x + s.x, vy = pi.y - pk.y + s.y, vz = pi.z - pk.z + s.z;
        const float u = vx * vx + vy * vy + vz * vz;
        if (u >= rt2) continue;
        const int zj = (int)__float_as_uint(pk.w);
        const int a = min(zi, zj), b = max(zi, zj);
        const float t = u * idu;
        const int i = min((int)t, NI - 1);
        const float f = t - (float)i;
        const float4 c = __ldg(tab + (a * S - a * (a - 1) / 2 + (b - a)) * NI + i);
        const float V = fmaf(f, fmaf(f, fmaf(f, c.w, c.z), c.y), c.x);
        const float dVdu = fmaf(f, fmaf(f, 3.0f * c.w, 2.0f * c.z), c.y) * idu;
        e += 0.5f * V;
        const float k = 2.0f * dVdu;
        fx = fmaf(-k, vx, fx); fy = fmaf(-k, vy, fy); fz = fmaf(-k, vz, fz);
    }
    for (int o = LPA / 2; o; o >>= 1) {
        e += __shfl_xor_sync(0xffffffffu, e, o);
        fx += __shfl_xor_sync(0xffffffffu, fx, o);
        fy += __shfl_xor_sync(0xffffffffu, fy, o);
        fz += __shfl_xor_sync(0xffffffffu, fz, o);
    }
    if (act && sub == 0) {
        et[g] = (T)e;
        F[3 * (size_t)g] += (T)fx; F[3 * (size_t)g + 1] += (T)fy; F[3 * (size_t)g + 2] += (T)fz;
    }
}

// compressed layer 0 (--l0-c): Gc[row][f'][n] = G[row][f'][n] for the Sp pass-through columns (the S species columns,
// none with --l0-cs), sum_f Wl0[c][f] G[row][Sp + f][n] for the c0 compressed ones (row = atom nlm + lm; G has D.F
// columns a row, Gc D.Fc)
template <typename T>
__global__ void k_l0_compress(long rows, Dims D, const T* __restrict__ W, const T* __restrict__ G, T* __restrict__ Gc) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = D.nb, bc = D.Fc * nb;
    if (t >= rows * bc) return;
    const long row = t / bc;
    const int fc = (int)(t % bc) / nb, n = (int)(t % nb);
    const T* g = G + (size_t)row * D.F * nb;
    T v;
    if (fc < D.Sp) {
        v = g[fc * nb + n];
    } else {
        const T* w = W + (size_t)(fc - D.Sp) * D.Fw;
        v = (T)0;
        for (int f = 0; f < D.Fw; ++f) v += w[f] * g[(D.Sp + f) * nb + n];
    }
    Gc[t] = v;
}
// its transpose on an adjoint: dG[row][Sp + f][n] = sum_c Wl0[c][f] dGc[row][Sp + c][n]; pass-through columns copied
template <typename T>
__global__ void k_l0_expand(long rows, Dims D, const T* __restrict__ W, const T* __restrict__ dGc, T* __restrict__ dG) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = D.nb, bf = D.F * nb;
    if (t >= rows * bf) return;
    const long row = t / bf;
    const int f = (int)(t % bf) / nb, n = (int)(t % nb);
    const T* gc = dGc + (size_t)row * D.Fc * nb;
    T v;
    if (f < D.Sp) {
        v = gc[f * nb + n];
    } else {
        const int q = f - D.Sp;
        v = (T)0;
        for (int c = 0; c < D.c0; ++c) v += W[(size_t)c * D.Fw + q] * gc[(D.Sp + c) * nb + n];
    }
    dG[t] = v;
}
// gradient of Wl0 (one block per entry c, f; 256 threads): sum over both halves' rows and n of
// dGc2[half][row][Sp + c][n] G_half[row][Sp + f][n], G_0 the primal G, G_1 the tangent Gd
template <typename T>
__global__ void k_l0_wgrad(long rows, Dims D, const T* __restrict__ dGc2, const T* __restrict__ Gp, const T* __restrict__ Gt,
                           T* __restrict__ gW) {
    __shared__ T red[256];
    const int c = blockIdx.x / D.Fw, f = blockIdx.x % D.Fw, nb = D.nb;
    const long tot = 2 * rows * nb;
    T acc = (T)0;
    for (long t = threadIdx.x; t < tot; t += blockDim.x) {
        const long hr = t / nb;
        const int n = (int)(t % nb);
        const bool tan = hr >= rows;
        const long row = tan ? hr - rows : hr;
        const T* G = tan ? Gt : Gp;
        acc += dGc2[(size_t)hr * D.Fc * nb + (D.Sp + c) * nb + n] * G[(size_t)row * D.F * nb + (D.Sp + f) * nb + n];
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h) red[threadIdx.x] += red[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) gW[blockIdx.x] += red[0];
}

// --rad-rank R: a learned rank-R radial for layer 1. G is linear in the radial functions, so R learned combinations
// of the nb functions per (receiver species zi, sender column s) give Gp[i, lm, s, k] = sum_n Wr[zi, s, k, n]
// G[i, lm, s, n]; C1 then sees R columns per block instead of nb. Wr is [S][Fc][R][nb], shared over l.
// G rows: (i, lm), row width Fc nb; Gp rows: Fc R. Rows of the tangent half follow at rows..2 rows (atom = row / nlm % N).
template <typename T>
__global__ void k_rad_proj(long rows, int N, Dims D, int R, const int* __restrict__ zsp, const T* __restrict__ Wr,
                           const T* __restrict__ G, T* __restrict__ Gp) {
    const long tot = rows * D.Fc * R;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int k = (int)(t % R);
    const long q = t / R;
    const int s = (int)(q % D.Fc);
    const long row = q / D.Fc;
    const int zi = zsp[(int)((row / D.nlm) % N)];
    const T* w = Wr + (((size_t)zi * D.Fc + s) * R + k) * D.nb;
    const T* g = G + ((size_t)row * D.Fc + s) * D.nb;
    T acc = (T)0;
    for (int n = 0; n < D.nb; ++n) acc += w[n] * g[n];
    Gp[t] = acc;
}
// adjoint: dG[i, lm, s, n] = sum_k Wr[zi, s, k, n] dGp[i, lm, s, k]
template <typename T>
__global__ void k_rad_back(long rows, int N, Dims D, int R, const int* __restrict__ zsp, const T* __restrict__ Wr,
                           const T* __restrict__ dGp, T* __restrict__ dG) {
    const long tot = rows * D.Fc * D.nb;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int n = (int)(t % D.nb);
    const long q = t / D.nb;
    const int s = (int)(q % D.Fc);
    const long row = q / D.Fc;
    const int zi = zsp[(int)((row / D.nlm) % N)];
    const T* w = Wr + ((size_t)zi * D.Fc + s) * R * D.nb + n;
    const T* d = dGp + ((size_t)row * D.Fc + s) * R;
    T acc = (T)0;
    for (int k = 0; k < R; ++k) acc += w[(size_t)k * D.nb] * d[k];
    dG[t] = acc;
}
// gWr[zi, s, k, n] += sum over atoms of species zi, lm, both halves: dGp2[h, s, k] G_h[s, n] (G_h: Gpri / Gtan rows)
// one block per Wr entry; dGp2 holds 2 rows rows (primal, then tangent)
template <typename T>
__global__ void k_rad_wgrad(long rows, int N, Dims D, int R, const int* __restrict__ zsp, const T* __restrict__ dGp2,
                            const T* __restrict__ Gpri, const T* __restrict__ Gtan, T* __restrict__ gWr) {
    __shared__ T red[256];
    const int n = blockIdx.x % D.nb;
    const int k = (blockIdx.x / D.nb) % R;
    const int s = (blockIdx.x / (D.nb * R)) % D.Fc;
    const int zi = blockIdx.x / (D.nb * R * D.Fc);
    T acc = (T)0;
    for (long hr = threadIdx.x; hr < 2 * rows; hr += blockDim.x) {
        const bool tan = hr >= rows;
        const long row = tan ? hr - rows : hr;
        if (zsp[(int)(row / D.nlm)] != zi) continue;
        const T* G = tan ? Gtan : Gpri;
        acc += dGp2[((size_t)hr * D.Fc + s) * R + k] * G[((size_t)row * D.Fc + s) * D.nb + n];
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h) red[threadIdx.x] += red[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) gWr[blockIdx.x] += red[0];
}

struct LPtr {
    void* p[kNL];
};

// soft norm: q = sum A^2 / DA, f = c0 (1 + q/K)^(-1/2), Ah = f A; dual: qd, fd, Ahd. One warp per atom.
template <typename T>
__device__ __forceinline__ void sn_F(T q, T c0, T K, T& F, T& F1, T& F2) {
    const T b = (T)1 + q / K;
    const T rb = (T)1 / tsqrt(b);
    F = c0 * rb;
    F1 = -c0 * rb / b / ((T)2 * K);
    F2 = (T)3 * c0 * rb / (b * b) / ((T)4 * K * K);
}
template <typename T>
__global__ void k_softnorm_fwd(int N, Dims D, int on, T c0, T K, LPtr A, LPtr Ah, T* __restrict__ qf, int dual) {
    // qf: [4][N]: q, f, qd, fd
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const T DA = (T)(D.nlm * D.C);
    T sq = (T)0, sd = (T)0;
    for (int l = 0; l <= D.L; ++l) {
        const int n = (2 * l + 1) * D.C;
        const T* a = (const T*)A.p[l] + (size_t)i * n;
        const T* ad = (const T*)A.p[l] + (size_t)N * n + (size_t)i * n;
        for (int k = lane; k < n; k += 32) {
            sq += a[k] * a[k];
            if (dual) sd += a[k] * ad[k];
        }
    }
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); sd += __shfl_xor_sync(0xffffffffu, sd, o); }
    const T q = sq / DA, qd = (T)2 * sd / DA;
    T F = (T)1, F1 = (T)0, F2 = (T)0;
    if (on) sn_F<T>(q, c0, K, F, F1, F2);
    const T fd = F1 * qd;
    if (lane == 0) { qf[i] = q; qf[N + i] = F; qf[2 * N + i] = qd; qf[3 * N + i] = fd; }
    for (int l = 0; l <= D.L; ++l) {
        const int n = (2 * l + 1) * D.C;
        const T* a = (const T*)A.p[l] + (size_t)i * n;
        const T* ad = (const T*)A.p[l] + (size_t)N * n + (size_t)i * n;
        T* h = (T*)Ah.p[l] + (size_t)i * n;
        T* hd = (T*)Ah.p[l] + (size_t)N * n + (size_t)i * n;
        for (int k = lane; k < n; k += 32) {
            h[k] = F * a[k];
            if (dual) hd[k] = fd * a[k] + F * ad[k];
        }
    }
}
// reverse (dual = 0: primal only, Ahb -> Ab)
template <typename T>
__global__ void k_softnorm_bwd(int N, Dims D, int on, T c0, T K, LPtr A, LPtr Ahb, LPtr Ab, const T* __restrict__ qf, int dual) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const T DA = (T)(D.nlm * D.C);
    const T q = qf[i], f = qf[N + i], qd = qf[2 * N + i], fd = qf[3 * N + i];
    T S1 = (T)0, S2 = (T)0, S3 = (T)0;
    for (int l = 0; l <= D.L; ++l) {
        const int n = (2 * l + 1) * D.C;
        const size_t o = (size_t)i * n, od = (size_t)N * n + o;
        const T* a = (const T*)A.p[l];
        const T* hb = (const T*)Ahb.p[l];
        for (int k = lane; k < n; k += 32) {
            S1 += a[o + k] * hb[o + k];
            if (dual) { S2 += a[o + k] * hb[od + k]; S3 += a[od + k] * hb[od + k]; }
        }
    }
    for (int s = 16; s > 0; s >>= 1) {
        S1 += __shfl_xor_sync(0xffffffffu, S1, s);
        S2 += __shfl_xor_sync(0xffffffffu, S2, s);
        S3 += __shfl_xor_sync(0xffffffffu, S3, s);
    }
    T F = (T)1, F1 = (T)0, F2 = (T)0;
    if (on) sn_F<T>(q, c0, K, F, F1, F2);
    const T fb = S1 + S3, fdb = S2;
    const T qb = on ? (F1 * fb + F2 * qd * fdb) : (T)0;
    const T qdb = on ? (F1 * fdb) : (T)0;
    for (int l = 0; l <= D.L; ++l) {
        const int n = (2 * l + 1) * D.C;
        const size_t o = (size_t)i * n, od = (size_t)N * n + o;
        const T* a = (const T*)A.p[l];
        const T* hb = (const T*)Ahb.p[l];
        T* ab = (T*)Ab.p[l];
        for (int k = lane; k < n; k += 32) {
            if (dual) {
                ab[o + k] = f * hb[o + k] + fd * hb[od + k] + (T)2 * a[o + k] * qb / DA + (T)2 * a[od + k] * qdb / DA;
                ab[od + k] = f * hb[od + k] + (T)2 * a[o + k] * qdb / DA;
            } else {
                ab[o + k] = f * hb[o + k] + (T)2 * a[o + k] * qb / DA;
            }
        }
    }
}

// symmetric traceless matrix of 5 l=2 components (fast_lrsk._l2_matvec, orthonormal map)
template <typename T>
__device__ __forceinline__ void l2mat(const T* q, int st, T* M) {
    const T is2 = (T)0.70710678118654752440, is6 = (T)0.40824829046386301637;
    const T q0 = q[0], q1 = q[st], q2 = q[2 * st], q3 = q[3 * st], q4 = q[4 * st];
    M[0] = -is6 * q2 - is2 * q4; M[4] = (T)2 * is6 * q2; M[8] = -is6 * q2 + is2 * q4;
    M[1] = M[3] = is2 * q1; M[2] = M[6] = is2 * q0; M[5] = M[7] = is2 * q3;
}
// adjoint: qbar_m = <E_m, Gm>  (Gm any 3x3)
template <typename T>
__device__ __forceinline__ void l2adj(const T* Gm, T* qb) {
    const T is2 = (T)0.70710678118654752440, is6 = (T)0.40824829046386301637;
    qb[0] = is2 * (Gm[2] + Gm[6]);
    qb[1] = is2 * (Gm[1] + Gm[3]);
    qb[2] = is6 * (-Gm[0] + (T)2 * Gm[4] - Gm[8]);
    qb[3] = is2 * (Gm[5] + Gm[7]);
    qb[4] = is2 * (Gm[8] - Gm[0]);
}
template <typename T>
__device__ __forceinline__ void mm3(const T* A, const T* B, T* C) {
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) C[3 * a + b] = A[3 * a] * B[b] + A[3 * a + 1] * B[3 + b] + A[3 * a + 2] * B[6 + b];
}
template <typename T>
__device__ __forceinline__ T tr3(const T* A, const T* B) {  // tr(A B)
    T s = (T)0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) s += A[3 * a + b] * B[3 * b + a];
    return s;
}

// --k3g: generic triple products t_k = sum_e G_e P_a Q_b R_c, G the Gaunt table of the harmonics themselves
// (c_gval / c_gidx entries [e0, e0 + ne): a | b << 8 | c << 16, the m indices within l[0], l[1], l[2]); P, Q, R are
// K columns of PQ_l[0], PQ_l[1], PQ_l[2] from off[0..2] (each slot its own columns); X columns [x0, x0 + K)
constexpr int kMaxGP = 8, kMaxGE = 3072;
struct GPath { int l[3], off[3], K, x0, e0, ne, alias; };  // alias: bit s = slot s on P / Q columns (atomics)
__constant__ double c_gval[kMaxGE];
__constant__ int c_gidx[kMaxGE];

// column offsets in the projection arrays PQ_l
struct ProjLayout {
    int np[kNL];       // columns of PQ_l
    int xoff_d[kNL];   // X column of d_l (l >= 1)
    int xoff_t112, xoff_t222;
    int ng, gx0;       // --k3g paths and their first X column (Din without them)
    int galias;        // some --k3g path has aliased slots (k_feat_bwd_gal)
    GPath gp[kMaxGP];
};

// --k3g's Gaunt table: the harmonics (sh_poly at lmax kMaxL, double) at n unit vectors
static __global__ void k_sh_points(int n, const double* __restrict__ u, double* __restrict__ Y) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    double o[kMaxLM];
    sh_poly<double, double>(u[3 * t], u[3 * t + 1], u[3 * t + 2], kMaxL, o);
    for (int j = 0; j < kMaxLM; ++j) Y[(size_t)t * kMaxLM + j] = o[j];
}

// features X = [Ah0[:, 0, :] | d_1..L | t112 | t222]; one thread per (atom, feature column)
__host__ __device__ __forceinline__ int l1_nu2_cnt(int K2, int l1_gram) {
    return l1_gram ? (K2 * (K2 + 1) / 2) : K2;
}
__host__ __device__ __forceinline__ int l1_nu2_cols(int K2, int l1_gram) {
    return l1_gram ? K2 : (2 * K2);
}

template <typename T>
__global__ void k_feat_fwd(int N, Dims D, ProjLayout P, LPtr Ah, LPtr PQ, T* __restrict__ X, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = dual ? 2 : 1;
    if (t >= (long)N * D.Din * half) return;
    const int hf = (int)(t / ((long)N * D.Din));
    const long tt = t % ((long)N * D.Din);
    const int i = (int)(tt / D.Din), c = (int)(tt % D.Din);
    const int nu2_n = l1_nu2_cnt(D.K2, D.l1_gram);
    T out = (T)0;
    if (c < D.C) {
        const T* a0 = (const T*)Ah.p[0];
        out = a0[(size_t)hf * N * D.C + (size_t)i * D.C + c];
    } else if (c < D.C + D.L * nu2_n) {
        const int l = 1 + (c - D.C) / nu2_n, g = (c - D.C) % nu2_n, m2 = 2 * l + 1, np = P.np[l];
        const T* pq = (const T*)PQ.p[l];
        const size_t base = (size_t)i * m2 * np, dbase = (size_t)N * m2 * np + base;
        int ka = g, kb = D.K2 + g;
        if (D.l1_gram) {
            int a = 0, rem = g;
            while (rem >= D.K2 - a) { rem -= D.K2 - a; ++a; }
            ka = a; kb = a + rem;
        }
        for (int m = 0; m < m2; ++m) {
            const T u = pq[base + m * np + ka], vv = pq[base + m * np + kb];
            if (hf == 0) out += u * vv;
            else out += pq[dbase + m * np + ka] * vv + u * pq[dbase + m * np + kb];
        }
    } else if (c >= P.gx0) {
        // --k3g: t = sum_e G_e P_a Q_b R_c; tangent rows: its directional derivative
        int p = 0;
        while (p + 1 < P.ng && c >= P.gp[p + 1].x0) ++p;
        const GPath& g = P.gp[p];
        const int k = c - g.x0;
        constexpr int M9 = 2 * kMaxL + 1;
        T v[3][M9], vd[3][M9];
        for (int s = 0; s < 3; ++s) {
            const int l = g.l[s], m2 = 2 * l + 1, np = P.np[l];
            const T* pq = (const T*)PQ.p[l];
            const size_t base = (size_t)i * m2 * np + g.off[s] + k, dbase = (size_t)N * m2 * np + base;
            for (int m = 0; m < m2; ++m) {
                v[s][m] = pq[base + m * np];
                vd[s][m] = hf ? pq[dbase + m * np] : (T)0;
            }
        }
        for (int e = g.e0; e < g.e0 + g.ne; ++e) {
            const int ix = c_gidx[e], a = ix & 255, b = (ix >> 8) & 255, cc = ix >> 16;
            const T gv = (T)c_gval[e];
            if (hf == 0) out += gv * v[0][a] * v[1][b] * v[2][cc];
            else out += gv * (vd[0][a] * v[1][b] * v[2][cc] + v[0][a] * vd[1][b] * v[2][cc] + v[0][a] * v[1][b] * vd[2][cc]);
        }
    } else {
        const int c3 = c - D.C - D.L * nu2_n;
        const int path = c3 / D.K3, k = c3 % D.K3;
        const T* pq1 = (const T*)PQ.p[1];
        const T* pq2 = (const T*)PQ.p[2];
        const int np1 = P.np[1], np2 = P.np[2];
        const size_t b1 = (size_t)i * 3 * np1, b2 = (size_t)i * 5 * np2;
        const size_t d1 = (size_t)N * 3 * np1 + b1, d2 = (size_t)N * 5 * np2 + b2;
        const int o1 = l1_nu2_cols(D.K2, D.l1_gram);   // P112, Q112 in PQ1; R112, A222, B222, C222 in PQ2
        if (path == 0) {
            T p[3], q[3], M[9], pd[3], qd[3], Md[9];
            for (int m = 0; m < 3; ++m) { p[m] = pq1[b1 + m * np1 + o1 + k]; q[m] = pq1[b1 + m * np1 + o1 + D.K3 + k]; }
            l2mat<T>(pq2 + b2 + o1 + k, np2, M);
            T Mq[3];
            for (int a = 0; a < 3; ++a) Mq[a] = M[3 * a] * q[0] + M[3 * a + 1] * q[1] + M[3 * a + 2] * q[2];
            if (hf == 0) {
                out = p[0] * Mq[0] + p[1] * Mq[1] + p[2] * Mq[2];
            } else {
                for (int m = 0; m < 3; ++m) { pd[m] = pq1[d1 + m * np1 + o1 + k]; qd[m] = pq1[d1 + m * np1 + o1 + D.K3 + k]; }
                l2mat<T>(pq2 + d2 + o1 + k, np2, Md);
                T Mqd[3], Mdq[3];
                for (int a = 0; a < 3; ++a) {
                    Mqd[a] = M[3 * a] * qd[0] + M[3 * a + 1] * qd[1] + M[3 * a + 2] * qd[2];
                    Mdq[a] = Md[3 * a] * q[0] + Md[3 * a + 1] * q[1] + Md[3 * a + 2] * q[2];
                }
                for (int a = 0; a < 3; ++a) out += pd[a] * Mq[a] + p[a] * Mqd[a] + p[a] * Mdq[a];
            }
        } else if (path == 2) {
            // --k3-paths 4: T = |M(a) p|^2 = p^T M(a)^2 p (p = P112, a = A222)
            T p[3], M[9], v[3];
            for (int m = 0; m < 3; ++m) p[m] = pq1[b1 + m * np1 + o1 + k];
            l2mat<T>(pq2 + b2 + o1 + D.K3 + k, np2, M);
            for (int a = 0; a < 3; ++a) v[a] = M[3 * a] * p[0] + M[3 * a + 1] * p[1] + M[3 * a + 2] * p[2];
            if (hf == 0) {
                out = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            } else {
                T pd[3], Md[9];
                for (int m = 0; m < 3; ++m) pd[m] = pq1[d1 + m * np1 + o1 + k];
                l2mat<T>(pq2 + d2 + o1 + D.K3 + k, np2, Md);
                for (int a = 0; a < 3; ++a) {
                    const T vd = Md[3 * a] * p[0] + Md[3 * a + 1] * p[1] + Md[3 * a + 2] * p[2]
                                 + M[3 * a] * pd[0] + M[3 * a + 1] * pd[1] + M[3 * a + 2] * pd[2];
                    out += (T)2 * v[a] * vd;
                }
            }
        } else {
            const int oa = o1 + D.K3, ob = D.n3 >= 3 ? oa : oa + D.K3, oc = D.n3 >= 3 ? oa : ob + D.K3;
            T MA[9], MB[9], MC[9], AB[9];
            l2mat<T>(pq2 + b2 + oa + k, np2, MA);
            l2mat<T>(pq2 + b2 + ob + k, np2, MB);
            l2mat<T>(pq2 + b2 + oc + k, np2, MC);
            if (hf == 0) {
                mm3<T>(MA, MB, AB);
                out = tr3<T>(AB, MC);
            } else {
                T dA[9], dB[9], dC[9], X1[9];
                l2mat<T>(pq2 + d2 + oa + k, np2, dA);
                l2mat<T>(pq2 + d2 + ob + k, np2, dB);
                l2mat<T>(pq2 + d2 + oc + k, np2, dC);
                mm3<T>(dA, MB, X1); out += tr3<T>(X1, MC);
                mm3<T>(MA, dB, X1); out += tr3<T>(X1, MC);
                mm3<T>(MA, MB, X1); out += tr3<T>(X1, dC);
            }
        }
    }
    X[t] = out;
}

// --k3g reverse of path g's column k on atom i: the bars of its three slots (and on dual passes of their tangents);
// slots aliased onto the power spectrum's P / Q columns (g.alias) add with atomics, after k_feat_bwd wrote those
template <typename T>
__device__ void k3g_col_bwd(int N, const ProjLayout& P, const GPath& g, int i, int k, T xb, T xdb, int dual, LPtr PQ, LPtr PQb) {
    constexpr int M9 = 2 * kMaxL + 1;
    T v[3][M9], vd[3][M9], vb[3][M9], vdb[3][M9];
    for (int s = 0; s < 3; ++s) {
        const int l = g.l[s], m2 = 2 * l + 1, np = P.np[l];
        const T* pq = (const T*)PQ.p[l];
        const size_t base = (size_t)i * m2 * np + g.off[s] + k, dbase = (size_t)N * m2 * np + base;
        for (int m = 0; m < m2; ++m) {
            v[s][m] = pq[base + m * np];
            vd[s][m] = dual ? pq[dbase + m * np] : (T)0;
            vb[s][m] = vdb[s][m] = (T)0;
        }
    }
    for (int e = g.e0; e < g.e0 + g.ne; ++e) {
        const int ix = c_gidx[e], a = ix & 255, b = (ix >> 8) & 255, cc = ix >> 16;
        const T gv = (T)c_gval[e];
        const T A = v[0][a], B = v[1][b], Cr = v[2][cc];
        const T BC = gv * B * Cr, AC = gv * A * Cr, AB = gv * A * B;
        vb[0][a] += xb * BC; vb[1][b] += xb * AC; vb[2][cc] += xb * AB;
        if (dual) {  // Tdot = G (Ad B C + A Bd C + A B Cd)
            const T Ad = vd[0][a], Bd = vd[1][b], Cd = vd[2][cc];
            vb[0][a] += xdb * gv * (Bd * Cr + B * Cd);
            vb[1][b] += xdb * gv * (Ad * Cr + A * Cd);
            vb[2][cc] += xdb * gv * (Ad * B + A * Bd);
            vdb[0][a] += xdb * BC; vdb[1][b] += xdb * AC; vdb[2][cc] += xdb * AB;
        }
    }
    for (int s = 0; s < 3; ++s) {
        const int l = g.l[s], m2 = 2 * l + 1, np = P.np[l];
        T* pb = (T*)PQb.p[l];
        const size_t base = (size_t)i * m2 * np + g.off[s] + k, dbase = (size_t)N * m2 * np + base;
        for (int m = 0; m < m2; ++m) {
            if ((g.alias >> s) & 1) {
                atomicAdd(pb + base + m * np, vb[s][m]);
                if (dual) atomicAdd(pb + dbase + m * np, vdb[s][m]);
            } else {
                pb[base + m * np] = vb[s][m];
                if (dual) pb[dbase + m * np] = vdb[s][m];
            }
        }
    }
}

// reverse of k_feat_fwd: writes PQb (every column it reads) and Ahb_0; one thread per (atom, feature column)
template <typename T>
__global__ void k_feat_bwd(int N, Dims D, ProjLayout P, LPtr PQ, const T* __restrict__ Xb, LPtr PQb, LPtr Ahb, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * D.Din) return;
    const int i = (int)(t / D.Din), c = (int)(t % D.Din);
    const T xb = Xb[t];
    const T xdb = dual ? Xb[(size_t)N * D.Din + t] : (T)0;
    const int nu2_n = l1_nu2_cnt(D.K2, D.l1_gram);
    if (c < D.C) {
        T* a0 = (T*)Ahb.p[0];
        a0[(size_t)i * D.C + c] = xb;
        if (dual) a0[(size_t)N * D.C + (size_t)i * D.C + c] = xdb;
    } else if (c < D.C + D.L * nu2_n) {
        const int l = 1 + (c - D.C) / nu2_n, g = (c - D.C) % nu2_n, m2 = 2 * l + 1, np = P.np[l];
        const T* pq = (const T*)PQ.p[l];
        T* pb = (T*)PQb.p[l];
        const size_t base = (size_t)i * m2 * np, dbase = (size_t)N * m2 * np + base;
        if (D.l1_gram) {
            int a = 0, rem = g;
            while (rem >= D.K2 - a) { rem -= D.K2 - a; ++a; }
            const int ka = a, kb = a + rem;
            for (int m = 0; m < m2; ++m) {
                const T u = pq[base + m * np + ka], vv = pq[base + m * np + kb];
                if (dual) {
                    const T ud = pq[dbase + m * np + ka], vd = pq[dbase + m * np + kb];
                    atomicAdd(&pb[base + m * np + ka], xb * vv + xdb * vd);
                    atomicAdd(&pb[base + m * np + kb], xb * u  + xdb * ud);
                    atomicAdd(&pb[dbase + m * np + ka], xdb * vv);
                    atomicAdd(&pb[dbase + m * np + kb], xdb * u);
                } else {
                    atomicAdd(&pb[base + m * np + ka], xb * vv);
                    atomicAdd(&pb[base + m * np + kb], xb * u);
                }
            }
        } else {
            for (int m = 0; m < m2; ++m) {
                const T u = pq[base + m * np + g], vv = pq[base + m * np + D.K2 + g];
                if (dual) {
                    const T ud = pq[dbase + m * np + g], vd = pq[dbase + m * np + D.K2 + g];
                    pb[base + m * np + g] = xb * vv + xdb * vd;
                    pb[base + m * np + D.K2 + g] = xb * u + xdb * ud;
                    pb[dbase + m * np + g] = xdb * vv;
                    pb[dbase + m * np + D.K2 + g] = xdb * u;
                } else {
                    pb[base + m * np + g] = xb * vv;
                    pb[base + m * np + D.K2 + g] = xb * u;
                }
            }
        }
    } else if (c >= P.gx0) {
        // --k3g: the bars of P, Q, R (and on dual passes of their tangents); this thread owns its columns of all three
        // (a path with aliased slots: k_feat_bwd_gal, launched after this kernel)
        int p = 0;
        while (p + 1 < P.ng && c >= P.gp[p + 1].x0) ++p;
        if (P.gp[p].alias) return;
        k3g_col_bwd<T>(N, P, P.gp[p], i, c - P.gp[p].x0, xb, xdb, dual, PQ, PQb);
    } else {
        const int c3 = c - D.C - D.L * nu2_n;
        const int path = c3 / D.K3, k = c3 % D.K3;
        const T* pq1 = (const T*)PQ.p[1];
        const T* pq2 = (const T*)PQ.p[2];
        T* pb1 = (T*)PQb.p[1];
        T* pb2 = (T*)PQb.p[2];
        const int np1 = P.np[1], np2 = P.np[2];
        const size_t b1 = (size_t)i * 3 * np1, b2 = (size_t)i * 5 * np2;
        const size_t d1 = (size_t)N * 3 * np1 + b1, d2 = (size_t)N * 5 * np2 + b2;
        const int o1 = l1_nu2_cols(D.K2, D.l1_gram);
        if (path == 0) {
            // T = p^T M q
            T p[3], q[3], M[9];
            for (int m = 0; m < 3; ++m) { p[m] = pq1[b1 + m * np1 + o1 + k]; q[m] = pq1[b1 + m * np1 + o1 + D.K3 + k]; }
            l2mat<T>(pq2 + b2 + o1 + k, np2, M);
            T pbv[3], qbv[3], Gm[9], rb[5];
            for (int a = 0; a < 3; ++a) {
                pbv[a] = xb * (M[3 * a] * q[0] + M[3 * a + 1] * q[1] + M[3 * a + 2] * q[2]);
                qbv[a] = xb * (M[a] * p[0] + M[3 + a] * p[1] + M[6 + a] * p[2]);
            }
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Gm[3 * a + b] = xb * p[a] * q[b];
            // --k3-paths 4: this thread also takes |M(a) p|^2's p adjoint (column c + 2 K3): g_p = 2 M(a)^2 p
            T Ma[9], Mp[3], gp[3], xb2 = (T)0, xdb2 = (T)0;
            if (D.n3 == 4) {
                xb2 = Xb[t + 2 * D.K3];
                if (dual) xdb2 = Xb[(size_t)N * D.Din + t + 2 * D.K3];
                l2mat<T>(pq2 + b2 + o1 + D.K3 + k, np2, Ma);
                for (int a = 0; a < 3; ++a) Mp[a] = Ma[3 * a] * p[0] + Ma[3 * a + 1] * p[1] + Ma[3 * a + 2] * p[2];
                for (int a = 0; a < 3; ++a) gp[a] = (T)2 * (Ma[3 * a] * Mp[0] + Ma[3 * a + 1] * Mp[1] + Ma[3 * a + 2] * Mp[2]);
                for (int a = 0; a < 3; ++a) pbv[a] += xb2 * gp[a];
            }
            if (dual) {
                T pd[3], qd[3], Md[9];
                for (int m = 0; m < 3; ++m) { pd[m] = pq1[d1 + m * np1 + o1 + k]; qd[m] = pq1[d1 + m * np1 + o1 + D.K3 + k]; }
                l2mat<T>(pq2 + d2 + o1 + k, np2, Md);
                // primal bars get xdb * (partials with one factor replaced by its tangent)
                for (int a = 0; a < 3; ++a) {
                    pbv[a] += xdb * (M[3 * a] * qd[0] + M[3 * a + 1] * qd[1] + M[3 * a + 2] * qd[2]
                                     + Md[3 * a] * q[0] + Md[3 * a + 1] * q[1] + Md[3 * a + 2] * q[2]);
                    qbv[a] += xdb * (M[a] * pd[0] + M[3 + a] * pd[1] + M[6 + a] * pd[2]
                                     + Md[a] * p[0] + Md[3 + a] * p[1] + Md[6 + a] * p[2]);
                }
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) Gm[3 * a + b] += xdb * (pd[a] * q[b] + p[a] * qd[b]);
                if (D.n3 == 4) {  // d g_p = 2 (Md M p + M (Md p + M pd))
                    T Mad[9], vd[3];
                    l2mat<T>(pq2 + d2 + o1 + D.K3 + k, np2, Mad);
                    for (int a = 0; a < 3; ++a)
                        vd[a] = Mad[3 * a] * p[0] + Mad[3 * a + 1] * p[1] + Mad[3 * a + 2] * p[2]
                                + Ma[3 * a] * pd[0] + Ma[3 * a + 1] * pd[1] + Ma[3 * a + 2] * pd[2];
                    for (int a = 0; a < 3; ++a)
                        pbv[a] += xdb2 * (T)2 * (Mad[3 * a] * Mp[0] + Mad[3 * a + 1] * Mp[1] + Mad[3 * a + 2] * Mp[2]
                                                 + Ma[3 * a] * vd[0] + Ma[3 * a + 1] * vd[1] + Ma[3 * a + 2] * vd[2]);
                }
                // tangent bars: xdb * partials at the primal point
                T pdb[3], qdb[3], Gd[9], rdb[5];
                for (int a = 0; a < 3; ++a) {
                    pdb[a] = xdb * (M[3 * a] * q[0] + M[3 * a + 1] * q[1] + M[3 * a + 2] * q[2]);
                    qdb[a] = xdb * (M[a] * p[0] + M[3 + a] * p[1] + M[6 + a] * p[2]);
                }
                for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Gd[3 * a + b] = xdb * p[a] * q[b];
                l2adj<T>(Gd, rdb);
                if (D.n3 == 4)
                    for (int a = 0; a < 3; ++a) pdb[a] += xdb2 * gp[a];
                for (int m = 0; m < 3; ++m) { pb1[d1 + m * np1 + o1 + k] = pdb[m]; pb1[d1 + m * np1 + o1 + D.K3 + k] = qdb[m]; }
                for (int m = 0; m < 5; ++m) pb2[d2 + m * np2 + o1 + k] = rdb[m];
            }
            l2adj<T>(Gm, rb);
            for (int m = 0; m < 3; ++m) { pb1[b1 + m * np1 + o1 + k] = pbv[m]; pb1[b1 + m * np1 + o1 + D.K3 + k] = qbv[m]; }
            for (int m = 0; m < 5; ++m) pb2[b2 + m * np2 + o1 + k] = rb[m];
        } else if (path == 2) {
            // --k3-paths 4: |M(a) p|^2's adjoints are written by the p M q and tr(A^3) threads of this atom and k
        } else {
            // T = tr(A B C): dT/dA = (B C)^T, dT/dB = (C A)^T, dT/dC = (A B)^T
            // --k3-paths 3: tr(A^3), the three slots on one column
            const int oa = o1 + D.K3, ob = D.n3 >= 3 ? oa : oa + D.K3, oc = D.n3 >= 3 ? oa : ob + D.K3;
            T MA[9], MB[9], MC[9], X1[9], Gt[9], ab[5], bb[5], cb[5];
            l2mat<T>(pq2 + b2 + oa + k, np2, MA);
            l2mat<T>(pq2 + b2 + ob + k, np2, MB);
            l2mat<T>(pq2 + b2 + oc + k, np2, MC);
            auto tbar = [&](const T* P1, const T* P2, T s, T* acc) {  // acc += s * adj((P1 P2)^T)
                T Y1[9], Yt[9], q5[5];
                mm3<T>(P1, P2, Y1);
                for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Yt[3 * a + b] = s * Y1[3 * b + a];
                l2adj<T>(Yt, q5);
                for (int m = 0; m < 5; ++m) acc[m] += q5[m];
            };
            for (int m = 0; m < 5; ++m) { ab[m] = bb[m] = cb[m] = (T)0; }
            tbar(MB, MC, xb, ab); tbar(MC, MA, xb, bb); tbar(MA, MB, xb, cb);
            // --k3-paths 4: this thread also takes |M(a) p|^2's a adjoint (column c + K3): l2adj(2 x v p^T), v = M(a) p
            T p2[3], v2[3], xb2 = (T)0, xdb2 = (T)0;
            if (D.n3 == 4) {
                xb2 = Xb[t + D.K3];
                if (dual) xdb2 = Xb[(size_t)N * D.Din + t + D.K3];
                for (int m = 0; m < 3; ++m) p2[m] = pq1[b1 + m * np1 + o1 + k];
                for (int a = 0; a < 3; ++a) v2[a] = MA[3 * a] * p2[0] + MA[3 * a + 1] * p2[1] + MA[3 * a + 2] * p2[2];
                T G2[9], q2[5];
                for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) G2[3 * a + b] = (T)2 * xb2 * v2[a] * p2[b];
                l2adj<T>(G2, q2);
                for (int m = 0; m < 5; ++m) ab[m] += q2[m];
            }
            if (dual) {
                T dA[9], dB[9], dC[9];
                l2mat<T>(pq2 + d2 + oa + k, np2, dA);
                l2mat<T>(pq2 + d2 + ob + k, np2, dB);
                l2mat<T>(pq2 + d2 + oc + k, np2, dC);
                // Tdot = tr(dA B C) + tr(A dB C) + tr(A B dC); its partials w.r.t. A, B, C
                tbar(dB, MC, xdb, ab); tbar(MB, dC, xdb, ab);
                tbar(dC, MA, xdb, bb); tbar(MC, dA, xdb, bb);
                tbar(dA, MB, xdb, cb); tbar(MA, dB, xdb, cb);
                T adb[5] = {}, bdb[5] = {}, cdb[5] = {};
                tbar(MB, MC, xdb, adb); tbar(MC, MA, xdb, bdb); tbar(MA, MB, xdb, cdb);
                if (D.n3 == 4) {  // d(2 v p^T) = 2 ((dA p + A pd) p^T + v pd^T); tangent bars 2 xdb v p^T
                    T pd2[3], vd2[3], G2[9], q2[5];
                    for (int m = 0; m < 3; ++m) pd2[m] = pq1[d1 + m * np1 + o1 + k];
                    for (int a = 0; a < 3; ++a)
                        vd2[a] = dA[3 * a] * p2[0] + dA[3 * a + 1] * p2[1] + dA[3 * a + 2] * p2[2]
                                 + MA[3 * a] * pd2[0] + MA[3 * a + 1] * pd2[1] + MA[3 * a + 2] * pd2[2];
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) G2[3 * a + b] = (T)2 * xdb2 * (vd2[a] * p2[b] + v2[a] * pd2[b]);
                    l2adj<T>(G2, q2);
                    for (int m = 0; m < 5; ++m) ab[m] += q2[m];
                    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) G2[3 * a + b] = (T)2 * xdb2 * v2[a] * p2[b];
                    l2adj<T>(G2, q2);
                    for (int m = 0; m < 5; ++m) adb[m] += q2[m];
                }
                for (int m = 0; m < 5; ++m) {
                    if (oa == ob) {
                        pb2[d2 + m * np2 + oa + k] = adb[m] + bdb[m] + cdb[m];
                    } else {
                        pb2[d2 + m * np2 + oa + k] = adb[m];
                        pb2[d2 + m * np2 + ob + k] = bdb[m];
                        pb2[d2 + m * np2 + oc + k] = cdb[m];
                    }
                }
            }
            (void)X1; (void)Gt;
            for (int m = 0; m < 5; ++m) {
                if (oa == ob) {
                    pb2[b2 + m * np2 + oa + k] = ab[m] + bb[m] + cb[m];
                } else {
                    pb2[b2 + m * np2 + oa + k] = ab[m];
                    pb2[b2 + m * np2 + ob + k] = bb[m];
                    pb2[b2 + m * np2 + oc + k] = cb[m];
                }
            }
        }
    }
}

// Y = (X - mu) * istd on rows [0, N) and Xd * istd on the tangent rows; or the reverse (bwd = 1): Xb = Ynb * istd
// --k3g paths with aliased slots (after k_feat_bwd): one thread per (atom, --k3g column), atomics into the shared columns
template <typename T>
__global__ void k_feat_bwd_gal(int N, Dims D, ProjLayout P, LPtr PQ, const T* __restrict__ Xb, LPtr PQb, int dual) {
    const int nx = D.Din - P.gx0;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * nx) return;
    const int i = (int)(t / nx), c = P.gx0 + (int)(t % nx);
    int p = 0;
    while (p + 1 < P.ng && c >= P.gp[p + 1].x0) ++p;
    if (!P.gp[p].alias) return;
    const size_t ix = (size_t)i * D.Din + c;
    const T xb = Xb[ix], xdb = dual ? Xb[(size_t)N * D.Din + ix] : (T)0;
    k3g_col_bwd<T>(N, P, P.gp[p], i, c - P.gp[p].x0, xb, xdb, dual, PQ, PQb);
}

template <typename T>
__global__ void k_norm(long rows_primal, long rows_total, int D, const T* __restrict__ X, const T* __restrict__ mu,
                       const T* __restrict__ istd, T* __restrict__ Y, int bwd) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows_total * D) return;
    const int c = (int)(t % D);
    const long r = t / D;
    if (bwd || r >= rows_primal) Y[t] = X[t] * istd[c];
    else Y[t] = (X[t] - mu[c]) * istd[c];
}

template <typename T>
__device__ __forceinline__ T silu(T x) { return x / ((T)1 + texp(-x)); }
template <typename T>
__device__ __forceinline__ void silu_d(T x, T& s1, T& s2) {
    const T sg = (T)1 / ((T)1 + texp(-x));
    s1 = sg * ((T)1 + x * ((T)1 - sg));
    s2 = sg * ((T)1 - sg) * ((T)2 + x * ((T)1 - (T)2 * sg));
}

// mode 0 (primal rows): z += bias[z_i], h = silu(z) (Z overwritten with z + bias);
// mode 1 (tangent rows only, z already biased): hd = s'(z) zd
template <typename T>
__global__ void k_bias_silu(int N, int K, const int* __restrict__ zsp, const T* __restrict__ bias, T* __restrict__ Z,
                            T* __restrict__ Hh, int mode) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * K) return;
    const int i = (int)(t / K), k = (int)(t % K);
    if (mode == 0) {
        const T z = Z[t] + bias[zsp[i] * K + k];
        Z[t] = z;
        Hh[t] = silu<T>(z);
    } else {
        T s1, s2;
        silu_d<T>(Z[t], s1, s2);
        Hh[(size_t)N * K + t] = s1 * Z[(size_t)N * K + t];
    }
}
// reverse: zb = s' hb + s'' zd hdb, zdb = s' hdb (dual) or zb = s' hb
template <typename T>
__global__ void k_silu_bwd(int N, int K, const T* __restrict__ Z, const T* __restrict__ Hb, T* __restrict__ Zb, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * K) return;
    T s1, s2;
    silu_d<T>(Z[t], s1, s2);
    if (dual) {
        const size_t o = (size_t)N * K + t;
        const T hdb = Hb[o];
        Zb[t] = s1 * Hb[t] + s2 * Z[o] * hdb;
        Zb[o] = s1 * hdb;
    } else {
        Zb[t] = s1 * Hb[t];
    }
}

// E[i] = scale <u[z_i], h_i> on the primal rows (tangent = 0) or Ed[i] = scale <u[z_i], hd_i> (tangent = 1, E + N)
template <typename T>
__global__ void k_head_fwd(int N, int K, T scale, const int* __restrict__ zsp, const T* __restrict__ u, const T* __restrict__ Hh,
                           T* __restrict__ E, int tangent, int accumulate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const T* uz = u + zsp[i] * K;
    const T* h = Hh + (tangent ? (size_t)N * K : 0) + (size_t)i * K;
    T s = (T)0;
    for (int k = 0; k < K; ++k) s += uz[k] * h[k];
    T* o = E + (tangent ? N : 0) + i;
    if (accumulate) *o += scale * s;
    else *o = scale * s;
}
// hb = scale a_i u[z_i] (+ tangent hdb = scale b_i u); assign or accumulate
template <typename T>
__global__ void k_head_bwd(int N, int K, T scale, const int* __restrict__ zsp, const T* __restrict__ u, const T* __restrict__ a,
                           const T* __restrict__ b, T* __restrict__ Hb, int dual, int accumulate) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * K) return;
    const int i = (int)(t / K), k = (int)(t % K);
    const T uu = scale * u[zsp[i] * K + k];
    if (accumulate) {
        Hb[t] += a[i] * uu;
        if (dual) Hb[(size_t)N * K + t] += b[i] * uu;
    } else {
        Hb[t] = a[i] * uu;
        if (dual) Hb[(size_t)N * K + t] = b[i] * uu;
    }
}

// per-species column sums: out[z, k] += sum_{i: z_i = z} (ca ? ca[i] : 1) * M[i, k] + (cb ? cb[i] * M2[i, k] : 0)
// block-local shared accumulation over a chunk of rows, then atomics
template <typename T>
__global__ void k_species_colsum(int N, int K, int S, const int* __restrict__ zsp, const T* __restrict__ M, const T* __restrict__ ca,
                                 const T* __restrict__ M2, const T* __restrict__ cb, T scale, T* __restrict__ out, int rows_per_block) {
    extern __shared__ unsigned char smem_raw[];
    T* acc = reinterpret_cast<T*>(smem_raw);
    for (int k = threadIdx.x; k < S * K; k += blockDim.x) acc[k] = (T)0;
    __syncthreads();
    const int r0 = blockIdx.x * rows_per_block, r1 = min(N, r0 + rows_per_block);
    for (long t = threadIdx.x; t < (long)(r1 - r0) * K; t += blockDim.x) {
        const int i = r0 + (int)(t / K), k = (int)(t % K);
        T v = (ca ? ca[i] : (T)1) * M[(size_t)i * K + k];
        if (M2) v += (cb ? cb[i] : (T)1) * M2[(size_t)i * K + k];
        atomicAdd(acc + zsp[i] * K + k, v);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < S * K; k += blockDim.x) atomicAdd(out + k, scale * acc[k]);
}

// rows += bias[z_i] (primal rows only)
template <typename T>
__global__ void k_add_bias(int N, int K, const int* __restrict__ zsp, const T* __restrict__ bias, T* __restrict__ Y) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * K) return;
    Y[t] += bias[zsp[(int)(t / K)] * K + (int)(t % K)];
}

// ============================================================================== B2-S: scalar messages
// G2_i[n, k] = sum_e phi_n(r_e) xm_j[k]  (mode 0);   G2dot_i = sum_e dphi_n (u.w) xm_j + phi_n xmd_j  (mode 1)
// one warp per receiver, lane owns entries lane + 32 t of [nb, Cm]
template <typename T>
__global__ void k_g2_fwd(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                         const T* __restrict__ vec, const T* __restrict__ xm, int mode, const T* __restrict__ v,
                         const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ G2) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const int ne = D.nb * D.Cm;
    T acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = (T)0;
    const int e0_b2 = row[i];
    const int e1_b2 = __shfl_sync(0xffffffffu, lane == 0 ? row_end_rc<T>(e0_b2, row[i + 1], vec, rc) : 0, 0);
    for (int e = e0_b2; e < e1_b2; ++e) {
        const T* ve = vec + 3 * e;
        const T r2 = ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2];
        const T sc = c_basis_r2 ? ((T)1 / rc) : ((T)1 / tsqrt(r2));
        T phi[kMaxNB], dphi[kMaxNB];
        if (c_basis_r2) radial_r2<T>(r2, rc, warp, D.nb, phi, dphi);
        else radial<T>(tsqrt(r2), rc, warp, D.nb, phi, dphi);
        const int j = snd[e];
        T uw = (T)0;
        if (mode == 1) {
            const T* ep = eps + 9 * afr[i];
            for (int c = 0; c < 3; ++c) {
                const T w = pair_s<T>(e) * (v[3 * j + c] - v[3 * i + c]) + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
                uw += (ve[c] * sc) * w;
            }
        }
        for (int t = 0; t < 8; ++t) {
            const int idx = lane + 32 * t;
            if (idx >= ne) break;
            const int n = idx / D.Cm, k = idx % D.Cm;
            if (mode == 0) acc[t] += phi[n] * xm[(size_t)j * D.Cm + k];
            else acc[t] += dphi[n] * uw * xm[(size_t)j * D.Cm + k] + phi[n] * xm[(size_t)N * D.Cm + (size_t)j * D.Cm + k];
        }
    }
    for (int t = 0; t < 8; ++t) {
        const int idx = lane + 32 * t;
        if (idx >= ne) break;
        G2[(size_t)i * ne + idx] = acc[t];
    }
}
// m_i[k] = sum_n W2[n, k] G2_i[n, k] (rows 0..rows-1, rows = N or 2N; output row stride ldm >= Cm)
template <typename T>
__global__ void k_m_fwd(long rows, Dims D, const T* __restrict__ W2, const T* __restrict__ G2, T* __restrict__ m, int ldm = 0) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * D.Cm) return;
    const long i = t / D.Cm;
    const int k = (int)(t % D.Cm);
    const int st = ldm > 0 ? ldm : D.Cm;
    T s = (T)0;
    for (int n = 0; n < D.nb; ++n) s += W2[n * D.Cm + k] * G2[i * D.nb * D.Cm + n * D.Cm + k];
    m[i * st + k] = s;
}
// G2b[i, n, k] = W2[n, k] mb[i, k] (rows; input row stride ldm >= Cm)
template <typename T>
__global__ void k_m_bwd(long rows, Dims D, const T* __restrict__ W2, const T* __restrict__ mb, T* __restrict__ G2b, int ldm = 0) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * D.nb * D.Cm) return;
    const long i = t / (D.nb * D.Cm);
    const int nk = (int)(t % (D.nb * D.Cm)), k = nk % D.Cm;
    const int st = ldm > 0 ? ldm : D.Cm;
    G2b[t] = W2[nk] * mb[i * st + k];
}
// W2b[n, k] += sum_rows mb[i, k] G2[i, n, k]
template <typename T>
__global__ void k_w2_grad(long rows, Dims D, const T* __restrict__ mb, const T* __restrict__ G2, T* __restrict__ W2b, int rows_per_block, int ldm = 0) {
    const int nk = threadIdx.x;  // blockDim.x >= nb * Cm
    if (nk >= D.nb * D.Cm) return;
    const int k = nk % D.Cm;
    const int st = ldm > 0 ? ldm : D.Cm;
    const long r0 = (long)blockIdx.x * rows_per_block, r1 = min(rows, r0 + rows_per_block);
    T s = (T)0;
    for (long i = r0; i < r1; ++i) s += mb[i * st + k] * G2[i * D.nb * D.Cm + nk];
    atomicAdd(W2b + nk, s);
}
// force pass of layer 2: g_e += (sum_{n,k} G2b_i[n,k] xm_j[k] dphi_n) u_e   (one thread per edge)
template <typename T>
__global__ void k_edge_force2(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                              const T* __restrict__ vec, const T* __restrict__ G2b, const T* __restrict__ xm, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    const T* ve = vec + 3 * e;
    const T r2 = ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2];
    const T r_or_rc = c_basis_r2 ? rc : tsqrt(r2);
    T phi[kMaxNB], dphi[kMaxNB];
    if (c_basis_r2) radial_r2<T>(r2, rc, warp, D.nb, phi, dphi);
    else radial<T>(r_or_rc, rc, warp, D.nb, phi, dphi);
    const int i = rcv[e], j = snd[e];
    const T* gb = G2b + (size_t)i * D.nb * D.Cm;
    const T* x = xm + (size_t)j * D.Cm;
    T s = (T)0;
    for (int n = 0; n < D.nb; ++n) {
        T t = (T)0;
        for (int k = 0; k < D.Cm; ++k) t += gb[n * D.Cm + k] * x[k];
        s += t * dphi[n];
    }
    s /= r_or_rc;
    for (int c = 0; c < 3; ++c) g[3 * e + c] += s * ve[c];
}
// sender gather (reverse of G2 and G2dot w.r.t. xm, xmd), using the list's symmetry (edge (i <- j) <-> (j <- i)):
//   xmb_i[k] = sum_{e=(i<-j)} sum_n phi_n G2b_j[n,k] + dphi_n (u.w) G2db_j[n,k]   (the second term if dual)
//   xmdb_i[k] = sum_e sum_n phi_n G2db_j[n,k]
// one warp per atom, lane = k (Cm <= 32); assigns
template <typename T>
__global__ void k_xm_gather(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                            const T* __restrict__ vec, const T* __restrict__ G2b, int dual, const T* __restrict__ v,
                            const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ xmb) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const int ne = D.nb * D.Cm;
    T a = (T)0, ad = (T)0;
    const int e0_xm = row[i];
    const int e1_xm = __shfl_sync(0xffffffffu, lane == 0 ? row_end_rc<T>(e0_xm, row[i + 1], vec, rc) : 0, 0);
    for (int e = e0_xm; e < e1_xm; ++e) {
        const T* ve = vec + 3 * e;
        const T r2 = ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2];
        const T sc = c_basis_r2 ? ((T)1 / rc) : ((T)1 / tsqrt(r2));
        T phi[kMaxNB], dphi[kMaxNB];
        if (c_basis_r2) radial_r2<T>(r2, rc, warp, D.nb, phi, dphi);
        else radial<T>(tsqrt(r2), rc, warp, D.nb, phi, dphi);
        const int j = snd[e];
        if (lane < D.Cm) {
            const T* gb = G2b + (size_t)j * ne;
            for (int n = 0; n < D.nb; ++n) a += phi[n] * gb[n * D.Cm + lane];
            if (dual) {
                // u.w of e: equal for e and its reverse (vec and w both flip)
                const T* ep = eps + 9 * afr[i];
                T uw = (T)0;
                for (int c = 0; c < 3; ++c) {
                    const T w = pair_s<T>(e) * (v[3 * j + c] - v[3 * i + c]) + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
                    uw += (ve[c] * sc) * w;
                }
                const T* gdb = G2b + (size_t)N * ne + (size_t)j * ne;
                for (int n = 0; n < D.nb; ++n) {
                    a += dphi[n] * uw * gdb[n * D.Cm + lane];
                    ad += phi[n] * gdb[n * D.Cm + lane];
                }
            }
        }
    }
    if (lane < D.Cm) {
        xmb[(size_t)i * D.Cm + lane] = a;
        if (dual) xmb[(size_t)N * D.Cm + (size_t)i * D.Cm + lane] = ad;
    }
}

// In2 = [h | f2 * istd2] (rows = N or 2N)
template <typename T>
__global__ void k_concat2(long rows, int H, int D2, const T* __restrict__ h, const T* __restrict__ f2, const T* __restrict__ istd2,
                          T* __restrict__ In2) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int W = H + D2;
    if (t >= rows * W) return;
    const long i = t / W;
    const int c = (int)(t % W);
    In2[t] = (c < H) ? h[i * H + c] : f2[i * D2 + (c - H)] * istd2[c - H];
}
// split In2b: hb += In2b[:, :H]; f2b = In2b[:, H:] * istd2
template <typename T>
__global__ void k_split2(long rows, int H, int D2, const T* __restrict__ In2b, const T* __restrict__ istd2, T* __restrict__ hb,
                         T* __restrict__ f2b) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int W = H + D2;
    if (t >= rows * W) return;
    const long i = t / W;
    const int c = (int)(t % W);
    if (c < H) hb[i * H + c] += In2b[t];
    else f2b[i * D2 + (c - H)] = In2b[t] * istd2[c - H];
}

// ============================================================================== B2-E: equivariant aggregation of scalar senders
// Edge basis of edge e (receiver's view): Bb[e][lm nb + n] = Y_lm(u_e) phi_n(r_e) (mode 0), its tangent along w_e
// Bd = Ydot phi + Y dphi (u.w) (mode 1). The reverse edge's basis is (-1)^l times either.
// One warp per 32 edges: each lane evaluates one edge's geometry and stages its factors in shared memory (mode 0: Y, phi;
// mode 1: Ydot, phi, Y, dphi (u.w)); the warp then writes the 32 edges' rows, which are contiguous, element by element
// (coalesced; the old form wrote one row per thread, 288 bytes apart).
template <typename T>
constexpr int kEbW = sizeof(T) == 4 ? 4 : 2;  // warps per block (shared memory: 30.7 KB either way)
template <typename T>
__global__ void __launch_bounds__(32 * kEbW<T>) k_edge_basis(int E, Dims D, T rc, T warp, const int* __restrict__ rcv,
                                                             const int* __restrict__ snd, const T* __restrict__ vec, int mode,
                                                             const T* __restrict__ v, const T* __restrict__ eps,
                                                             const int* __restrict__ afr, T* __restrict__ Bout) {
    constexpr int W = kEbW<T>, LA = kMaxLM + 1, LP = kMaxNB + 1;
    __shared__ T sA[W][32 * LA], sA2[W][32 * LA], sP[W][32 * LP], sP2[W][32 * LP];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const long eb = ((long)blockIdx.x * W + wid) * 32;
    if (eb >= E) return;
    const int ne = (E - eb) < 32 ? (int)(E - eb) : 32, nlm = D.nlm, nb = D.nb;
    T* a = sA[wid] + lane * LA;
    T* a2 = sA2[wid] + lane * LA;
    T* p = sP[wid] + lane * LP;
    T* p2 = sP2[wid] + lane * LP;
    if (lane < ne) {
        const int e = (int)eb + lane;
        EdgeGeo<T> g;
        edge_geo<T>(vec + 3 * e, rc, warp, nb, D.L, mode == 1, g);
        if (mode == 0) {
#pragma unroll
            for (int lm = 0; lm < kMaxLM; ++lm)
                if (lm < nlm) { a[lm] = g.Y[lm]; a2[lm] = (T)0; }
#pragma unroll
            for (int n = 0; n < kMaxNB; ++n)
                if (n < nb) { p[n] = g.phi[n]; p2[n] = (T)0; }
        } else {
            const int i = rcv[e], j = snd[e];
            const T* ep = eps + 9 * afr[i];
            const T* ve = vec + 3 * e;
            T w[3];
#pragma unroll
            for (int c = 0; c < 3; ++c)
                w[c] = pair_s<T>(e) * (v[3 * j + c] - v[3 * i + c]) + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            const T uw = g.u[0] * w[0] + g.u[1] * w[1] + g.u[2] * w[2];
#pragma unroll
            for (int lm = 0; lm < kMaxLM; ++lm)
                if (lm < nlm) {
                    a[lm] = g.gY[lm][0] * w[0] + g.gY[lm][1] * w[1] + g.gY[lm][2] * w[2];
                    a2[lm] = g.Y[lm];
                }
#pragma unroll
            for (int n = 0; n < kMaxNB; ++n)
                if (n < nb) { p[n] = g.phi[n]; p2[n] = g.dphi[n] * uw; }
        }
    }
    __syncwarp();
    const int nbs = nlm * nb, tot = ne * nbs;
    T* out = Bout + (size_t)eb * nbs;
    const T *A = sA[wid], *A2 = sA2[wid], *P = sP[wid], *P2 = sP2[wid];
    for (int f = lane; f < tot; f += 32) {
        const int el = f / nbs, idx = f - el * nbs, lm = idx / nb, n = idx - lm * nb;
        out[f] = A[el * LA + lm] * P[el * LP + n] + A2[el * LA + lm] * P2[el * LP + n];
    }
}

// G2e_l[(i, m), n Cm + k] = sum_{e=(i<-j)} Bb[e][lm, n] xm_j[k]  (mode 0);  tangent rows (mode 1):
// sum_e Bd[e] xm_j + Bb[e] xmd_j. One block of 256 per receiver, edges staged in shared memory in chunks.
constexpr int kG2eChunk = 8;
constexpr int kG2eAcc = 24;  // nlm nb Cm <= 256 * 24
template <typename T>
__global__ void __launch_bounds__(256) k_g2e_fwd(int N, Dims D, const int* __restrict__ row, const int* __restrict__ snd,
                                                 const T* __restrict__ Bb, const T* __restrict__ Bd, const T* __restrict__ xm,
                                                 int mode, LPtr G2e) {
    extern __shared__ unsigned char smem_raw[];
    const int nbs = D.nlm * D.nb, Cm = D.Cm;
    T* sb = reinterpret_cast<T*>(smem_raw);
    T* sbd = sb + kG2eChunk * nbs;
    T* sx = sbd + kG2eChunk * nbs;
    T* sxd = sx + kG2eChunk * Cm;
    const int i = blockIdx.x;
    const int tot = nbs * Cm;
    T acc[kG2eAcc];
#pragma unroll
    for (int t = 0; t < kG2eAcc; ++t) acc[t] = (T)0;
    const int e0 = row[i], e1 = row[i + 1];
    for (int c0 = e0; c0 < e1; c0 += kG2eChunk) {
        const int ne = min(kG2eChunk, e1 - c0);
        __syncthreads();
        for (int t = threadIdx.x; t < ne * nbs; t += blockDim.x) {
            sb[t] = Bb[(size_t)c0 * nbs + t];
            if (mode == 1) sbd[t] = Bd[(size_t)c0 * nbs + t];
        }
        for (int t = threadIdx.x; t < ne * Cm; t += blockDim.x) {
            const int el = t / Cm, k = t % Cm, j = snd[c0 + el];
            sx[t] = xm[(size_t)j * Cm + k];
            if (mode == 1) sxd[t] = xm[(size_t)N * Cm + (size_t)j * Cm + k];
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < kG2eAcc; ++t) {
            const int idx = threadIdx.x + blockDim.x * t;
            if (idx < tot) {
                const int lmn = idx / Cm, k = idx % Cm;
                T s = (T)0;
                if (mode == 0)
                    for (int el = 0; el < ne; ++el) s += sb[el * nbs + lmn] * sx[el * Cm + k];
                else
                    for (int el = 0; el < ne; ++el) s += sbd[el * nbs + lmn] * sx[el * Cm + k] + sb[el * nbs + lmn] * sxd[el * Cm + k];
                acc[t] += s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kG2eAcc; ++t) {
        const int idx = threadIdx.x + blockDim.x * t;
        if (idx < tot) {
            const int lmn = idx / Cm, k = idx % Cm, lm = lmn / D.nb, n = lmn % D.nb;
            const int l = l_of<T>(lm), m = lm - l * l, m2 = 2 * l + 1;
            T* out = (T*)G2e.p[l] + (mode ? (size_t)N * m2 * D.nb * Cm : 0);
            out[((size_t)i * m2 + m) * D.nb * Cm + n * Cm + k] = acc[t];
        }
    }
}

// force pass: g_e += sum_{lm, n} (sum_k G2eb_i[lm][n, k] xm_j[k]) d(Y_lm phi_n)/dvec_e   (one thread per edge)
template <typename T>
__global__ void k_g2e_force(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                            const T* __restrict__ vec, LPtr G2eb, const T* __restrict__ xm, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, D.nb, D.L, true, geo);
    const int i = rcv[e], j = snd[e], Cm = D.Cm;
    // the sender's xm in registers (Cm <= 32; the old loop reloaded it for every (lm, n))
    T xr[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) xr[k] = k < Cm ? xm[(size_t)j * Cm + k] : (T)0;
    T gx = (T)0, gy = (T)0, gz = (T)0, bs = (T)0;
    for (int lm = 0; lm < D.nlm; ++lm) {
        const int l = l_of<T>(lm), m = lm - l * l, m2 = 2 * l + 1;
        const T* gb = (const T*)G2eb.p[l] + ((size_t)i * m2 + m) * D.nb * Cm;
        T a = (T)0, b = (T)0;
#pragma unroll
        for (int n = 0; n < kMaxNB; ++n) {
            if (n < D.nb) {
                T dd0 = (T)0, dd1 = (T)0;
#pragma unroll
                for (int k = 0; k < 32; k += 2) {
                    if (k < Cm) dd0 += gb[n * Cm + k] * xr[k];
                    if (k + 1 < Cm) dd1 += gb[n * Cm + k + 1] * xr[k + 1];
                }
                const T dd = dd0 + dd1;
                a += dd * geo.phi[n];
                b += dd * geo.dphi[n];
            }
        }
        gx += a * geo.gY[lm][0]; gy += a * geo.gY[lm][1]; gz += a * geo.gY[lm][2];
        bs += b * geo.Y[lm];
    }
    g[3 * e + 0] += gx + bs * geo.u[0];
    g[3 * e + 1] += gy + bs * geo.u[1];
    g[3 * e + 2] += gz + bs * geo.u[2];
}

// sender gather through the reverse edges: xmb_i[k] = sum_{e in row(i)} sum_{lm,n} (-1)^l (Bb[e] G2eb_j + Bd[e] G2edb_j),
// xmdb_i[k] = sum_e (-1)^l Bb[e] G2edb_j (dual). One block of kXmW warps per atom (Cm <= 32); in a warp lane = h Cm + k
// with H = 32 / Cm groups, group (warp, h) takes every (kXmW H)-th edge, and the groups' sums are added in a fixed order
// (deterministic). The old form ran one warp per atom with lanes past Cm idle: ~8 warps per SM, latency-bound. Assigns.
constexpr int kXmW = 4;
template <typename T>
__global__ void __launch_bounds__(kXmW * 32) k_g2e_xm_gather(int N, Dims D, const int* __restrict__ row, const int* __restrict__ snd,
                                                             const T* __restrict__ Bb, const T* __restrict__ Bd, LPtr G2eb, int dual,
                                                             T* __restrict__ xmb) {
    __shared__ T red[2][kXmW * 32];
    const int i = blockIdx.x, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int nb = D.nb, nbs = D.nlm * nb, Cm = D.Cm, H = 32 / Cm;
    const int h = lane / Cm, k = lane - h * Cm, G = kXmW * H;
    T a = (T)0, ad = (T)0;
    if (h < H) {
        const int e1 = row[i + 1];
        for (int e = row[i] + wid * H + h; e < e1; e += G) {
            const int j = snd[e];
            const T* b = Bb + (size_t)e * nbs;
            const T* bd = dual ? Bd + (size_t)e * nbs : nullptr;
            for (int lm = 0; lm < D.nlm; ++lm) {
                const int l = l_of<T>(lm), m = lm - l * l, m2 = 2 * l + 1;
                const T sg = (l & 1) ? (T)-1 : (T)1;
                const size_t rb = ((size_t)j * m2 + m) * nb * Cm + k;
                const T* gb = (const T*)G2eb.p[l] + rb;
                const T* gdb = (const T*)G2eb.p[l] + (size_t)N * m2 * nb * Cm + rb;
                T s = (T)0, sd = (T)0;
#pragma unroll 4
                for (int n = 0; n < nb; ++n) {
                    const T bv = b[lm * nb + n];
                    s += bv * gb[n * Cm];
                    if (dual) {
                        const T gd = gdb[n * Cm];
                        s += bd[lm * nb + n] * gd;
                        sd += bv * gd;
                    }
                }
                a += sg * s;
                ad += sg * sd;
            }
        }
    }
    red[0][threadIdx.x] = a;
    red[1][threadIdx.x] = ad;
    __syncthreads();
    if (threadIdx.x < Cm) {
        T s = (T)0, sd = (T)0;
        for (int w = 0; w < kXmW; ++w)
            for (int hh = 0; hh < H; ++hh) {
                const int t = w * 32 + hh * Cm + threadIdx.x;
                s += red[0][t];
                sd += red[1][t];
            }
        xmb[(size_t)i * Cm + threadIdx.x] = s;
        if (dual) xmb[(size_t)N * Cm + (size_t)i * Cm + threadIdx.x] = sd;
    }
}

// f2 = [A2_0[:, 0, :] | d2_1..L],  d2_l[k] = sum_m PQ2_l[i, m, k] PQ2_l[i, m, K2e + k]  (both halves if dual)
template <typename T>
__global__ void k_f2_fwd(int N, Dims D, LPtr A2, LPtr PQ2, T* __restrict__ f2, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = dual ? 2 : 1;
    if (t >= (long)N * D.D2f * half) return;
    const int hf = (int)(t / ((long)N * D.D2f));
    const long tt = t % ((long)N * D.D2f);
    const int i = (int)(tt / D.D2f), c = (int)(tt % D.D2f);
    T out = (T)0;
    if (c < D.C2) {
        out = ((const T*)A2.p[0])[(size_t)hf * N * D.C2 + (size_t)i * D.C2 + c];
    } else {
        const int l = 1 + (c - D.C2) / D.K2e, k = (c - D.C2) % D.K2e, m2 = 2 * l + 1, np = 2 * D.K2e;
        const T* pq = (const T*)PQ2.p[l];
        const size_t base = (size_t)i * m2 * np, dbase = (size_t)N * m2 * np + base;
        for (int m = 0; m < m2; ++m) {
            const T u = pq[base + m * np + k], vv = pq[base + m * np + D.K2e + k];
            if (hf == 0) out += u * vv;
            else out += pq[dbase + m * np + k] * vv + u * pq[dbase + m * np + D.K2e + k];
        }
    }
    f2[t] = out;
}
template <typename T>
__global__ void k_f2_bwd(int N, Dims D, LPtr PQ2, const T* __restrict__ f2b, LPtr PQ2b, LPtr A2b, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * D.D2f) return;
    const int i = (int)(t / D.D2f), c = (int)(t % D.D2f);
    const T xb = f2b[t];
    const T xdb = dual ? f2b[(size_t)N * D.D2f + t] : (T)0;
    if (c < D.C2) {
        T* a0 = (T*)A2b.p[0];
        a0[(size_t)i * D.C2 + c] = xb;
        if (dual) a0[(size_t)N * D.C2 + (size_t)i * D.C2 + c] = xdb;
        return;
    }
    const int l = 1 + (c - D.C2) / D.K2e, k = (c - D.C2) % D.K2e, m2 = 2 * l + 1, np = 2 * D.K2e;
    const T* pq = (const T*)PQ2.p[l];
    T* pb = (T*)PQ2b.p[l];
    const size_t base = (size_t)i * m2 * np, dbase = (size_t)N * m2 * np + base;
    for (int m = 0; m < m2; ++m) {
        const T u = pq[base + m * np + k], vv = pq[base + m * np + D.K2e + k];
        if (dual) {
            const T ud = pq[dbase + m * np + k], vd = pq[dbase + m * np + D.K2e + k];
            pb[base + m * np + k] = xb * vv + xdb * vd;
            pb[base + m * np + D.K2e + k] = xb * u + xdb * ud;
            pb[dbase + m * np + k] = xdb * vv;
            pb[dbase + m * np + D.K2e + k] = xdb * u;
        } else {
            pb[base + m * np + k] = xb * vv;
            pb[base + m * np + D.K2e + k] = xb * u;
        }
    }
}

// ============================================================================== losses (FastLR-SK k_loss_ef_s & co.)
template <typename T>
__global__ void k_loss_ef_s(int N, int G, int GS, int has_stress, double we, double wf, double ws, const int* __restrict__ afr,
                            const T* __restrict__ gw, const T* __restrict__ na_f, const T* __restrict__ vol,
                            const T* __restrict__ E_pred, const T* __restrict__ E_ref, const T* __restrict__ F_pred,
                            const T* __restrict__ F_ref, const T* __restrict__ V_pred, const T* __restrict__ S_ref,
                            const int* __restrict__ has_S, T* __restrict__ bar_enode, T* __restrict__ dF,
                            T* __restrict__ dV, double* __restrict__ loss_acc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const int g = afr[i];
        const T w_g = gw[g];
        const T inv_na = (T)1 / na_f[g];
        const T de = (E_pred[g] - E_ref[g]) * inv_na;
        bar_enode[i] = (T)(2.0 * we / (double)G) * w_g * de * inv_na;
        const T f_coef = (T)(wf / (double)(3 * N)) * w_g;
        double lf = 0.0;
        for (int a = 0; a < 3; ++a) {
            const T df = F_pred[3 * i + a] - F_ref[3 * i + a];
            dF[3 * i + a] = (T)2 * f_coef * df;
            lf += (double)(f_coef * df * df);
        }
        atomicAdd(loss_acc, lf);
    }
    if (i < G) {
        const T w_g = gw[i];
        const T de = (E_pred[i] - E_ref[i]) / na_f[i];
        atomicAdd(loss_acc, (we / (double)G) * (double)(w_g * de * de));
        for (int t = 0; t < 9; ++t) dV[9 * i + t] = (T)0;
        if (has_stress && has_S[i]) {
            const T inv_vol = (T)1 / vol[i];
            const T s_coef = (T)(ws / (double)(9 * GS)) * w_g;  // GS: the batch's frames with stress
            double ls = 0.0;
            for (int t = 0; t < 9; ++t) {
                const T ds = V_pred[9 * i + t] * inv_vol - S_ref[9 * i + t];
                dV[9 * i + t] = (T)2 * s_coef * inv_vol * ds;
                ls += (double)(s_coef * ds * ds);
            }
            atomicAdd(loss_acc, ls);
        }
    }
}
template <typename T>
__global__ void k_loss_ei_stats(int N, int S, const int* __restrict__ afr, const int* __restrict__ zsp, const T* __restrict__ e_node,
                                T* __restrict__ gs_sum, T* __restrict__ gs_cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int gs = afr[i] * S + zsp[i];
    atomicAdd(gs_sum + gs, e_node[i]);
    atomicAdd(gs_cnt + gs, (T)1);
}
template <typename T>
__global__ void k_loss_ei_grad1(int N, int Nlab, const int* __restrict__ has_ei, int S, double wei, const int* __restrict__ afr, const int* __restrict__ zsp,
                                const T* __restrict__ gw, const T* __restrict__ e_node, const T* __restrict__ ei_ref,
                                const T* __restrict__ gs_sum, const T* __restrict__ gs_cnt, T* __restrict__ gs_grad,
                                T* __restrict__ bar_enode, double* __restrict__ loss_acc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int g = afr[i], gs = g * S + zsp[i];
    if (has_ei && !has_ei[g]) return;  // a frame without REF_ei (Nlab: the batch's atoms with it)
    const T cnt = gs_cnt[gs] > (T)1 ? gs_cnt[gs] : (T)1;
    const T diff = (e_node[i] - gs_sum[gs] / cnt) - ei_ref[i];
    const T coef = (T)(wei / (double)Nlab) * gw[g];
    const T gr = (T)2 * coef * diff;
    bar_enode[i] += gr;
    atomicAdd(gs_grad + gs, gr / cnt);
    atomicAdd(loss_acc, (double)(coef * diff * diff));
}
template <typename T>
__global__ void k_loss_ei_grad2(int N, int S, const int* __restrict__ afr, const int* __restrict__ zsp, const T* __restrict__ gs_grad,
                                T* __restrict__ bar_enode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    bar_enode[i] -= gs_grad[afr[i] * S + zsp[i]];
}
template <typename T>
__global__ void k_loss_mol_accum(int N, const int* __restrict__ mol, const T* __restrict__ arms, const T* __restrict__ F_pred,
                                 const T* __restrict__ F_ref, T* __restrict__ dnet, T* __restrict__ dtrq) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int m = mol[i];
    if (m < 0) return;
    const T dx = F_pred[3 * i] - F_ref[3 * i], dy = F_pred[3 * i + 1] - F_ref[3 * i + 1], dz = F_pred[3 * i + 2] - F_ref[3 * i + 2];
    const T ax = arms[3 * i], ay = arms[3 * i + 1], az = arms[3 * i + 2];
    atomicAdd(dnet + 3 * m, dx); atomicAdd(dnet + 3 * m + 1, dy); atomicAdd(dnet + 3 * m + 2, dz);
    atomicAdd(dtrq + 3 * m, ay * dz - az * dy);
    atomicAdd(dtrq + 3 * m + 1, az * dx - ax * dz);
    atomicAdd(dtrq + 3 * m + 2, ax * dy - ay * dx);
}
template <typename T>
__global__ void k_loss_mol_loss(int M, int n_mol_g, double w_mol, double net_s, double trq_s, const int* __restrict__ mol_g,
                                const int* __restrict__ n_mol_per_g, const T* __restrict__ gw, const T* __restrict__ dnet,
                                const T* __restrict__ dtrq, double* __restrict__ loss_acc) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const int g = mol_g[m];
    const double sc = (w_mol / (double)n_mol_g) / (double)(3 * n_mol_per_g[g]) * (double)gw[g];
    double n2 = 0.0, t2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        n2 += (double)dnet[3 * m + a] * (double)dnet[3 * m + a];
        t2 += (double)dtrq[3 * m + a] * (double)dtrq[3 * m + a];
    }
    atomicAdd(loss_acc, sc * (net_s * n2 + trq_s * t2));
}
template <typename T>
__global__ void k_loss_mol_grad(int N, int n_mol_g, double w_mol, double net_s, double trq_s, const int* __restrict__ afr,
                                const int* __restrict__ mol, const int* __restrict__ n_mol_per_g, const T* __restrict__ gw,
                                const T* __restrict__ arms, const T* __restrict__ dnet, const T* __restrict__ dtrq,
                                T* __restrict__ dF) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int m = mol[i];
    if (m < 0) return;
    const int g = afr[i];
    const T sc = (T)(2.0 * (w_mol / (double)n_mol_g) / (double)(3 * n_mol_per_g[g])) * gw[g];
    const T ns = sc * (T)net_s, ts = sc * (T)trq_s;
    const T nx = dnet[3 * m], ny = dnet[3 * m + 1], nz = dnet[3 * m + 2];
    const T tx = dtrq[3 * m], ty = dtrq[3 * m + 1], tz = dtrq[3 * m + 2];
    const T ax = arms[3 * i], ay = arms[3 * i + 1], az = arms[3 * i + 2];
    dF[3 * i] += ns * nx + ts * (ty * az - tz * ay);
    dF[3 * i + 1] += ns * ny + ts * (tz * ax - tx * az);
    dF[3 * i + 2] += ns * nz + ts * (tx * ay - ty * ax);
}

// alpha_i = bar_enode_i sw_i + swdot_i, beta_i = sw_i
template <typename T>
__global__ void k_alpha_beta(int N, const T* __restrict__ bar_enode, const T* __restrict__ sw, const T* __restrict__ swdot,
                             T* __restrict__ al, T* __restrict__ be) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    al[i] = bar_enode[i] * sw[i] + swdot[i];
    be[i] = sw[i];
}
// eps_g = sym(dV_g)
template <typename T>
__global__ void k_sym_eps(int B, const T* __restrict__ dV, T* __restrict__ eps) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 9 * B) return;
    const int g = t / 9, a = (t % 9) / 3, b = t % 3;
    eps[t] = (T)0.5 * (dV[9 * g + 3 * a + b] + dV[9 * g + 3 * b + a]);
}

template <typename T>
__global__ void k_fill(long n, T v, T* __restrict__ p) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) p[t] = v;
}

// ============================================================================== atom-centered equivariant P-block (L >= 2)
// Bilinear O(3)-equivariant couplings on projected moments PU[l] ([N*(2l+1), 2*PR], left u = 0..PR-1, right v = PR..2*PR-1)
// producing PB[0] ([N, 3*PR]: 0x0->0, 1x1->0, 2x2->0), PB[1] ([3N, 2*PR]: 0x1->1, 1x2->1),
//           PB[2] ([5N, 3*PR]: 0x2->2, 1x1->2, 2x2->2).
template <typename T>
__device__ __forceinline__ void pblock_bilin_eval(T u0, T v0, const T* u1, const T* v1, const T* u2, const T* v2,
                                                  T& z00, T& z110, T& z220, T* z01, T* z121, T* z02, T* z112, T* z222) {
    z00 += u0 * v0;
    for (int m = 0; m < 3; ++m) z110 += u1[m] * v1[m];
    for (int m = 0; m < 5; ++m) z220 += u2[m] * v2[m];
    for (int m = 0; m < 3; ++m) z01[m] += u0 * v1[m];
    T Mu[9], Mv[9], G[9], q[5];
    l2mat<T>(u2, 1, Mu);
    l2mat<T>(v2, 1, Mv);
    for (int a = 0; a < 3; ++a)
        z121[a] += Mv[3 * a] * u1[0] + Mv[3 * a + 1] * u1[1] + Mv[3 * a + 2] * u1[2];
    for (int m = 0; m < 5; ++m) z02[m] += u0 * v2[m];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) G[3 * a + b] = u1[a] * v1[b];
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) z112[m] += q[m];
    mm3<T>(Mu, Mv, G);
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) z222[m] += q[m];
}

template <typename T>
__device__ __forceinline__ void pblock_bilin_adj(T z00, T z110, T z220, const T* z01, const T* z121, const T* z02, const T* z112,
                                                 const T* z222, T u0, T v0, const T* u1, const T* v1, const T* u2, const T* v2,
                                                 T& u0b, T& v0b, T* u1b, T* v1b, T* u2b, T* v2b) {
    // 0x0 -> 0
    u0b += z00 * v0;
    v0b += z00 * u0;
    // 1x1 -> 0
    for (int m = 0; m < 3; ++m) { u1b[m] += z110 * v1[m]; v1b[m] += z110 * u1[m]; }
    // 2x2 -> 0
    for (int m = 0; m < 5; ++m) { u2b[m] += z220 * v2[m]; v2b[m] += z220 * u2[m]; }
    // 0x1 -> 1
    for (int m = 0; m < 3; ++m) { u0b += z01[m] * v1[m]; v1b[m] += u0 * z01[m]; }
    // 0x2 -> 2
    for (int m = 0; m < 5; ++m) { u0b += z02[m] * v2[m]; v2b[m] += u0 * z02[m]; }
    // 1x2 -> 1: z121 = Mv u1
    T Mu[9], Mv[9], Mz[9], G[9], q[5];
    l2mat<T>(u2, 1, Mu);
    l2mat<T>(v2, 1, Mv);
    for (int a = 0; a < 3; ++a)
        u1b[a] += Mv[3 * a] * z121[0] + Mv[3 * a + 1] * z121[1] + Mv[3 * a + 2] * z121[2];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) G[3 * a + b] = z121[a] * u1[b];
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) v2b[m] += q[m];
    // 1x1 -> 2: z112 = l2adj(u1 v1^T)
    l2mat<T>(z112, 1, Mz);
    for (int a = 0; a < 3; ++a) {
        u1b[a] += Mz[3 * a] * v1[0] + Mz[3 * a + 1] * v1[1] + Mz[3 * a + 2] * v1[2];
        v1b[a] += Mz[3 * a] * u1[0] + Mz[3 * a + 1] * u1[1] + Mz[3 * a + 2] * u1[2];
    }
    // 2x2 -> 2: z222 = l2adj(Mu Mv)
    l2mat<T>(z222, 1, Mz);
    mm3<T>(Mz, Mv, G);
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) u2b[m] += q[m];
    mm3<T>(Mu, Mz, G);
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) v2b[m] += q[m];
}

template <typename T>
__global__ void k_pblock_bilin_fwd(int N, int PR, LPtr PU, LPtr PB, int tangent) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * PR) return;
    const int i = (int)(t / PR), r = (int)(t % PR), st = 2 * PR;
    const T* U0 = (const T*)PU.p[0];
    const T* U1 = (const T*)PU.p[1];
    const T* U2 = (const T*)PU.p[2];
    T u0 = U0[(size_t)i * st + r], v0 = U0[(size_t)i * st + PR + r];
    T u1[3], v1[3], u2[5], v2[5];
    for (int m = 0; m < 3; ++m) {
        u1[m] = U1[((size_t)i * 3 + m) * st + r];
        v1[m] = U1[((size_t)i * 3 + m) * st + PR + r];
    }
    for (int m = 0; m < 5; ++m) {
        u2[m] = U2[((size_t)i * 5 + m) * st + r];
        v2[m] = U2[((size_t)i * 5 + m) * st + PR + r];
    }
    T z00 = (T)0, z110 = (T)0, z220 = (T)0;
    T z01[3] = {}, z121[3] = {}, z02[5] = {}, z112[5] = {}, z222[5] = {};
    if (!tangent) {
        pblock_bilin_eval<T>(u0, v0, u1, v1, u2, v2, z00, z110, z220, z01, z121, z02, z112, z222);
    } else {
        const size_t d0 = (size_t)N * st, d1 = (size_t)N * 3 * st, d2 = (size_t)N * 5 * st;
        T du0 = U0[d0 + (size_t)i * st + r], dv0 = U0[d0 + (size_t)i * st + PR + r];
        T du1[3], dv1[3], du2[5], dv2[5];
        for (int m = 0; m < 3; ++m) {
            du1[m] = U1[d1 + ((size_t)i * 3 + m) * st + r];
            dv1[m] = U1[d1 + ((size_t)i * 3 + m) * st + PR + r];
        }
        for (int m = 0; m < 5; ++m) {
            du2[m] = U2[d2 + ((size_t)i * 5 + m) * st + r];
            dv2[m] = U2[d2 + ((size_t)i * 5 + m) * st + PR + r];
        }
        pblock_bilin_eval<T>(du0, v0, du1, v1, du2, v2, z00, z110, z220, z01, z121, z02, z112, z222);
        pblock_bilin_eval<T>(u0, dv0, u1, dv1, u2, dv2, z00, z110, z220, z01, z121, z02, z112, z222);
    }
    T* B0 = (T*)PB.p[0];
    T* B1 = (T*)PB.p[1];
    T* B2 = (T*)PB.p[2];
    const size_t io = (size_t)(tangent ? N : 0) + (size_t)i;
    B0[io * (3 * PR) + r] = z00;
    B0[io * (3 * PR) + PR + r] = z110;
    B0[io * (3 * PR) + 2 * PR + r] = z220;
    for (int m = 0; m < 3; ++m) {
        B1[(io * 3 + m) * (2 * PR) + r] = z01[m];
        B1[(io * 3 + m) * (2 * PR) + PR + r] = z121[m];
    }
    for (int m = 0; m < 5; ++m) {
        B2[(io * 5 + m) * (3 * PR) + r] = z02[m];
        B2[(io * 5 + m) * (3 * PR) + PR + r] = z112[m];
        B2[(io * 5 + m) * (3 * PR) + 2 * PR + r] = z222[m];
    }
}

template <typename T>
__global__ void k_pblock_bilin_bwd(int N, int PR, LPtr PU, LPtr PBb, LPtr PUb, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * PR) return;
    const int i = (int)(t / PR), r = (int)(t % PR), st = 2 * PR;
    const T* U0 = (const T*)PU.p[0];
    const T* U1 = (const T*)PU.p[1];
    const T* U2 = (const T*)PU.p[2];
    const T* Bb0 = (const T*)PBb.p[0];
    const T* Bb1 = (const T*)PBb.p[1];
    const T* Bb2 = (const T*)PBb.p[2];
    T u0 = U0[(size_t)i * st + r], v0 = U0[(size_t)i * st + PR + r];
    T u1[3], v1[3], u2[5], v2[5];
    for (int m = 0; m < 3; ++m) {
        u1[m] = U1[((size_t)i * 3 + m) * st + r];
        v1[m] = U1[((size_t)i * 3 + m) * st + PR + r];
    }
    for (int m = 0; m < 5; ++m) {
        u2[m] = U2[((size_t)i * 5 + m) * st + r];
        v2[m] = U2[((size_t)i * 5 + m) * st + PR + r];
    }
    T z00 = Bb0[(size_t)i * (3 * PR) + r];
    T z110 = Bb0[(size_t)i * (3 * PR) + PR + r];
    T z220 = Bb0[(size_t)i * (3 * PR) + 2 * PR + r];
    T z01[3], z121[3], z02[5], z112[5], z222[5];
    for (int m = 0; m < 3; ++m) {
        z01[m] = Bb1[((size_t)i * 3 + m) * (2 * PR) + r];
        z121[m] = Bb1[((size_t)i * 3 + m) * (2 * PR) + PR + r];
    }
    for (int m = 0; m < 5; ++m) {
        z02[m] = Bb2[((size_t)i * 5 + m) * (3 * PR) + r];
        z112[m] = Bb2[((size_t)i * 5 + m) * (3 * PR) + PR + r];
        z222[m] = Bb2[((size_t)i * 5 + m) * (3 * PR) + 2 * PR + r];
    }
    T u0b = (T)0, v0b = (T)0, u1b[3] = {}, v1b[3] = {}, u2b[5] = {}, v2b[5] = {};
    pblock_bilin_adj<T>(z00, z110, z220, z01, z121, z02, z112, z222, u0, v0, u1, v1, u2, v2, u0b, v0b, u1b, v1b, u2b, v2b);
    T* Ub0 = (T*)PUb.p[0];
    T* Ub1 = (T*)PUb.p[1];
    T* Ub2 = (T*)PUb.p[2];
    if (dual) {
        const size_t d0 = (size_t)N * st, d1 = (size_t)N * 3 * st, d2 = (size_t)N * 5 * st;
        const size_t io = (size_t)N + (size_t)i;
        T du0 = U0[d0 + (size_t)i * st + r], dv0 = U0[d0 + (size_t)i * st + PR + r];
        T du1[3], dv1[3], du2[5], dv2[5];
        for (int m = 0; m < 3; ++m) {
            du1[m] = U1[d1 + ((size_t)i * 3 + m) * st + r];
            dv1[m] = U1[d1 + ((size_t)i * 3 + m) * st + PR + r];
        }
        for (int m = 0; m < 5; ++m) {
            du2[m] = U2[d2 + ((size_t)i * 5 + m) * st + r];
            dv2[m] = U2[d2 + ((size_t)i * 5 + m) * st + PR + r];
        }
        T dz00 = Bb0[io * (3 * PR) + r];
        T dz110 = Bb0[io * (3 * PR) + PR + r];
        T dz220 = Bb0[io * (3 * PR) + 2 * PR + r];
        T dz01[3], dz121[3], dz02[5], dz112[5], dz222[5];
        for (int m = 0; m < 3; ++m) {
            dz01[m] = Bb1[(io * 3 + m) * (2 * PR) + r];
            dz121[m] = Bb1[(io * 3 + m) * (2 * PR) + PR + r];
        }
        for (int m = 0; m < 5; ++m) {
            dz02[m] = Bb2[(io * 5 + m) * (3 * PR) + r];
            dz112[m] = Bb2[(io * 5 + m) * (3 * PR) + PR + r];
            dz222[m] = Bb2[(io * 5 + m) * (3 * PR) + 2 * PR + r];
        }
        pblock_bilin_adj<T>(dz00, dz110, dz220, dz01, dz121, dz02, dz112, dz222, du0, dv0, du1, dv1, du2, dv2,
                            u0b, v0b, u1b, v1b, u2b, v2b);
        T du0b = (T)0, dv0b = (T)0, du1b[3] = {}, dv1b[3] = {}, du2b[5] = {}, dv2b[5] = {};
        pblock_bilin_adj<T>(dz00, dz110, dz220, dz01, dz121, dz02, dz112, dz222, u0, v0, u1, v1, u2, v2,
                            du0b, dv0b, du1b, dv1b, du2b, dv2b);
        Ub0[d0 + (size_t)i * st + r] = du0b;
        Ub0[d0 + (size_t)i * st + PR + r] = dv0b;
        for (int m = 0; m < 3; ++m) {
            Ub1[d1 + ((size_t)i * 3 + m) * st + r] = du1b[m];
            Ub1[d1 + ((size_t)i * 3 + m) * st + PR + r] = dv1b[m];
        }
        for (int m = 0; m < 5; ++m) {
            Ub2[d2 + ((size_t)i * 5 + m) * st + r] = du2b[m];
            Ub2[d2 + ((size_t)i * 5 + m) * st + PR + r] = dv2b[m];
        }
    }
    Ub0[(size_t)i * st + r] = u0b;
    Ub0[(size_t)i * st + PR + r] = v0b;
    for (int m = 0; m < 3; ++m) {
        Ub1[((size_t)i * 3 + m) * st + r] = u1b[m];
        Ub1[((size_t)i * 3 + m) * st + PR + r] = v1b[m];
    }
    for (int m = 0; m < 5; ++m) {
        Ub2[((size_t)i * 5 + m) * st + r] = u2b[m];
        Ub2[((size_t)i * 5 + m) * st + PR + r] = v2b[m];
    }
}

// ============================================================================== B2-V: direct vector + dipole-tensor messages
// 1 thread per (atom i, radial n, channel k): accumulates Gvd[i,n,k], Gvt[i,3,n,k], Gvl[i,3,n,k], Gvg[i,3,n,k]
// (mode 0 = primal, mode 1 = tangent written at row offset N)
template <typename T>
__global__ void k_gv_fwd(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                         const T* __restrict__ vec, const T* __restrict__ xm, const T* __restrict__ vs, int mode,
                         const T* __restrict__ v, const T* __restrict__ eps, const int* __restrict__ afr,
                         T* __restrict__ Gvd, T* __restrict__ Gvt, T* __restrict__ Gvl, T* __restrict__ Gvg) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * nb * Cv) return;
    const int i = (int)(t / (nb * Cv)), rem = (int)(t % (nb * Cv)), n = rem / Cv, k = rem % Cv;
    T ad = (T)0, at[3] = {}, al[3] = {}, ag[3] = {};
    const T* ep = mode ? (eps + 9 * afr[i]) : nullptr;
    const int e0_vv = row[i], e1_vv = row_end_rc<T>(e0_vv, row[i + 1], vec, rc);
    for (int e = e0_vv; e < e1_vv; ++e) {
        const T* ve = vec + 3 * e;
        const T r2 = ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2];
        const T r = c_basis_r2 ? rc : tsqrt(r2);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        if (c_basis_r2) radial_r2<T>(r2, rc, warp, nb, phi, dphi);
        else radial<T>(r, rc, warp, nb, phi, dphi);
        const T ph = phi[n], dph = dphi[n];
        const int j = snd[e];
        const T xj = xm[(size_t)j * Cm + k];
        T vj[3];
        for (int m = 0; m < 3; ++m) vj[m] = vs[((size_t)j * 3 + m) * Cv + k];
        const T vu = vj[0] * u[0] + vj[1] * u[1] + vj[2] * u[2];
        if (!mode) {
            ad += ph * vu;
            for (int m = 0; m < 3; ++m) {
                at[m] += ph * vj[m];
                al[m] += ph * vu * u[m];
                ag[m] += ph * xj * u[m];
            }
        } else {
            T w[3];
            for (int c = 0; c < 3; ++c)
                w[c] = pair_s<T>(e) * (v[3 * j + c] - v[3 * i + c]) + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            const T dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            const T proj = c_basis_r2 ? (T)0 : dr;
            const T du[3] = {(w[0] - proj * u[0]) * ir, (w[1] - proj * u[1]) * ir, (w[2] - proj * u[2]) * ir};
            const T dph_dr = dph * dr;
            const T dxj = xm[((size_t)N + j) * Cm + k];
            T dvj[3];
            for (int m = 0; m < 3; ++m) dvj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + k];
            const T dvu = (dvj[0] * u[0] + dvj[1] * u[1] + dvj[2] * u[2]) + (vj[0] * du[0] + vj[1] * du[1] + vj[2] * du[2]);
            ad += dph_dr * vu + ph * dvu;
            for (int m = 0; m < 3; ++m) {
                at[m] += dph_dr * vj[m] + ph * dvj[m];
                al[m] += dph_dr * vu * u[m] + ph * (dvu * u[m] + vu * du[m]);
                ag[m] += dph_dr * xj * u[m] + ph * (dxj * u[m] + xj * du[m]);
            }
        }
    }
    const size_t io = (size_t)(mode ? N : 0) + (size_t)i;
    Gvd[(io * nb + n) * Cv + k] = ad;
    for (int m = 0; m < 3; ++m) {
        const size_t o = ((io * 3 + m) * nb + n) * Cv + k;
        Gvt[o] = at[m];
        Gvl[o] = al[m];
        Gvg[o] = ag[m];
    }
}

// Radial contraction: mvec[i, Cm+k] = sum_n Wvd[n,k] Gvd[i,n,k]; vd1[i,m,k] = sum_n (Wvt Gvt + Wvl Gvl); vd2[i,m,k] = sum_n Wvg Gvg
template <typename T>
__global__ void k_gv_contract_fwd(long rows, Dims D, const T* __restrict__ Wvd, const T* __restrict__ Wvt,
                                  const T* __restrict__ Wvl, const T* __restrict__ Wvg, const T* __restrict__ Gvd,
                                  const T* __restrict__ Gvt, const T* __restrict__ Gvl, const T* __restrict__ Gvg,
                                  T* __restrict__ mvec, T* __restrict__ vd1, T* __restrict__ vd2) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm, D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * Cv) return;
    const long i = t / Cv;
    const int k = (int)(t % Cv);
    T sd = (T)0, d1[3] = {}, d2[3] = {};
    for (int n = 0; n < nb; ++n) {
        const int nk = n * Cv + k;
        sd += Wvd[nk] * Gvd[(i * nb + n) * Cv + k];
        const T wt = Wvt[nk], wl = Wvl[nk], wg = Wvg[nk];
        for (int m = 0; m < 3; ++m) {
            const size_t o = ((i * 3 + m) * nb + n) * Cv + k;
            d1[m] += wt * Gvt[o] + wl * Gvl[o];
            d2[m] += wg * Gvg[o];
        }
    }
    mvec[i * D2f + Cm + k] = sd;
    for (int m = 0; m < 3; ++m) {
        vd1[(i * 3 + m) * Cv + k] = d1[m];
        vd2[(i * 3 + m) * Cv + k] = d2[m];
    }
}

// 5 O(3)-invariant contractions at receiver i: vr.d1, vr.d2, d1.d1, d2.d2, d1.d2 -> mvec[i, Cm+Cv .. Cm+6*Cv-1]
template <typename T>
__global__ void k_b2v_inv_fwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ vd1, const T* __restrict__ vd2,
                              T* __restrict__ mvec, int tangent) {
    const int Cv = D.Cv, Crv = (D.l2_rv > 0 ? D.l2_rv : Cv), Cm = D.Cm, D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int i = (int)(t / Cv), k = (int)(t % Cv);
    T r[3], a[3], b[3];
    for (int m = 0; m < 3; ++m) {
        const size_t or_ = ((size_t)i * 3 + m) * Crv + k;
        const size_t o = ((size_t)i * 3 + m) * Cv + k;
        r[m] = vr[or_]; a[m] = vd1[o]; b[m] = vd2[o];
    }
    T f0 = (T)0, f1 = (T)0, f2 = (T)0, f3 = (T)0, f4 = (T)0;
    if (!tangent) {
        for (int m = 0; m < 3; ++m) {
            f0 += r[m] * a[m]; f1 += r[m] * b[m]; f2 += a[m] * a[m]; f3 += b[m] * b[m]; f4 += a[m] * b[m];
        }
    } else {
        T dr[3], da[3], db[3];
        for (int m = 0; m < 3; ++m) {
            const size_t or_ = (((size_t)N + i) * 3 + m) * Crv + k;
            const size_t o = (((size_t)N + i) * 3 + m) * Cv + k;
            dr[m] = vr[or_]; da[m] = vd1[o]; db[m] = vd2[o];
        }
        for (int m = 0; m < 3; ++m) {
            f0 += dr[m] * a[m] + r[m] * da[m];
            f1 += dr[m] * b[m] + r[m] * db[m];
            f2 += (T)2 * a[m] * da[m];
            f3 += (T)2 * b[m] * db[m];
            f4 += da[m] * b[m] + a[m] * db[m];
        }
    }
    const size_t io = (size_t)(tangent ? N : 0) + (size_t)i;
    T* out = mvec + io * D2f + Cm + Cv + k;
    out[0 * Cv] = f0; out[1 * Cv] = f1; out[2 * Cv] = f2; out[3 * Cv] = f3; out[4 * Cv] = f4;
}

template <typename T>
__global__ void k_b2v_inv_bwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ vd1, const T* __restrict__ vd2,
                              const T* __restrict__ mb, T* __restrict__ vrb, T* __restrict__ vd1b, T* __restrict__ vd2b, int dual) {
    const int Cv = D.Cv, Crv = (D.l2_rv > 0 ? D.l2_rv : Cv), Cm = D.Cm, D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int i = (int)(t / Cv), k = (int)(t % Cv);
    T r[3], a[3], b[3];
    for (int m = 0; m < 3; ++m) {
        const size_t or_ = ((size_t)i * 3 + m) * Crv + k;
        const size_t o = ((size_t)i * 3 + m) * Cv + k;
        r[m] = vr[or_]; a[m] = vd1[o]; b[m] = vd2[o];
    }
    const T* g = mb + (size_t)i * D2f + Cm + Cv + k;
    const T g0 = g[0 * Cv], g1 = g[1 * Cv], g2 = g[2 * Cv], g3 = g[3 * Cv], g4 = g[4 * Cv];
    T rb[3], ab[3], bb[3];
    for (int m = 0; m < 3; ++m) {
        rb[m] = g0 * a[m] + g1 * b[m];
        ab[m] = g0 * r[m] + (T)2 * g2 * a[m] + g4 * b[m];
        bb[m] = g1 * r[m] + (T)2 * g3 * b[m] + g4 * a[m];
    }
    if (dual) {
        T dr[3], da[3], db[3];
        for (int m = 0; m < 3; ++m) {
            const size_t or_ = (((size_t)N + i) * 3 + m) * Crv + k;
            const size_t o = (((size_t)N + i) * 3 + m) * Cv + k;
            dr[m] = vr[or_]; da[m] = vd1[o]; db[m] = vd2[o];
        }
        const T* dg = mb + ((size_t)N + i) * D2f + Cm + Cv + k;
        const T dg0 = dg[0 * Cv], dg1 = dg[1 * Cv], dg2 = dg[2 * Cv], dg3 = dg[3 * Cv], dg4 = dg[4 * Cv];
        for (int m = 0; m < 3; ++m) {
            rb[m] += dg0 * da[m] + dg1 * db[m];
            ab[m] += dg0 * dr[m] + (T)2 * dg2 * da[m] + dg4 * db[m];
            bb[m] += dg1 * dr[m] + (T)2 * dg3 * db[m] + dg4 * da[m];
            const size_t ord = (((size_t)N + i) * 3 + m) * Crv + k;
            const size_t od = (((size_t)N + i) * 3 + m) * Cv + k;
            vrb[ord] = dg0 * a[m] + dg1 * b[m];
            vd1b[od] = dg0 * r[m] + (T)2 * dg2 * a[m] + dg4 * b[m];
            vd2b[od] = dg1 * r[m] + (T)2 * dg3 * b[m] + dg4 * a[m];
        }
    }
    for (int m = 0; m < 3; ++m) {
        const size_t or_ = ((size_t)i * 3 + m) * Crv + k;
        const size_t o = ((size_t)i * 3 + m) * Cv + k;
        vrb[or_] = rb[m]; vd1b[o] = ab[m]; vd2b[o] = bb[m];
    }
}

// B2-V --l2-rv Crv (>= Cv): multi-probe asymmetric local-frame receiver dipoles (0 extra edges!)
template <typename T>
__global__ void k_b2v_rv_fwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ vd1, const T* __restrict__ vd2,
                             T* __restrict__ mvec, int tangent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cv = D.Cv, Crv = D.l2_rv, Cm = D.Cm, D2f = D.D2f;
    T* out = mvec + ((size_t)(tangent ? N : 0) + i) * D2f + Cm + 6 * Cv;
    int idx = 0;
    for (int a = 0; a < Crv; ++a)
        for (int b = 0; b < Cv; ++b) {
            if (a == b) continue;
            T s1 = (T)0, s2 = (T)0;
            for (int m = 0; m < 3; ++m) {
                const size_t oa = ((size_t)i * 3 + m) * Crv + a;
                const size_t ob = ((size_t)i * 3 + m) * Cv + b;
                const T r = vr[oa], d1 = vd1[ob], d2 = vd2[ob];
                if (!tangent) {
                    s1 += r * d1; s2 += r * d2;
                } else {
                    const size_t oad = (((size_t)N + i) * 3 + m) * Crv + a;
                    const size_t obd = (((size_t)N + i) * 3 + m) * Cv + b;
                    s1 += vr[oad] * d1 + r * vd1[obd];
                    s2 += vr[oad] * d2 + r * vd2[obd];
                }
            }
            out[idx++] = s1;
            out[idx++] = s2;
        }
}

template <typename T>
__global__ void k_b2v_rv_bwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ vd1, const T* __restrict__ vd2,
                             const T* __restrict__ mb, T* __restrict__ vrb, T* __restrict__ vd1b, T* __restrict__ vd2b, int dual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cv = D.Cv, Crv = D.l2_rv, Cm = D.Cm, D2f = D.D2f;
    for (int m = 0; m < 3; ++m)
        for (int a = Cv; a < Crv; ++a) {
            vrb[((size_t)i * 3 + m) * Crv + a] = (T)0;
            if (dual) vrb[(((size_t)N + i) * 3 + m) * Crv + a] = (T)0;
        }
    const T* g0 = mb + (size_t)i * D2f + Cm + 6 * Cv;
    const T* g1 = dual ? (mb + ((size_t)N + i) * D2f + Cm + 6 * Cv) : nullptr;
    int idx = 0;
    for (int a = 0; a < Crv; ++a)
        for (int b = 0; b < Cv; ++b) {
            if (a == b) continue;
            const T w10 = g0[idx], w20 = g0[idx + 1];
            const T w11 = dual ? g1[idx] : (T)0, w21 = dual ? g1[idx + 1] : (T)0;
            idx += 2;
            for (int m = 0; m < 3; ++m) {
                const size_t oa = ((size_t)i * 3 + m) * Crv + a;
                const size_t ob = ((size_t)i * 3 + m) * Cv + b;
                const T r = vr[oa], d1 = vd1[ob], d2 = vd2[ob];
                vrb[oa] += w10 * d1 + w20 * d2;
                vd1b[ob] += w10 * r;
                vd2b[ob] += w20 * r;
                if (dual) {
                    const size_t oad = (((size_t)N + i) * 3 + m) * Crv + a;
                    const size_t obd = (((size_t)N + i) * 3 + m) * Cv + b;
                    const T dr = vr[oad], dd1 = vd1[obd], dd2 = vd2[obd];
                    vrb[oa] += w11 * dd1 + w21 * dd2;
                    vrb[oad] += w11 * d1 + w21 * d2;
                    vd1b[ob] += w11 * dr;
                    vd1b[obd] += w11 * r;
                    vd2b[ob] += w21 * dr;
                    vd2b[obd] += w21 * r;
                }
            }
        }
}

// B2-V --b2v-bilin 1: zero-extra-edge receiver-side bilinear & 3-body quadratic scalar/cross-vector invariants:
//   [xm[c]*ms[c] (Cm), ms[a]*ms[b] (a<=b, Cm*(Cm+1)/2),
//    cross-channel (Cv>1): vr[a].d1[b] (a!=b), vr[a].d2[b] (a!=b), d1[a].d1[b] (a<b), d2[a].d2[b] (a<b), d1[a].d2[b] (a!=b)]
__host__ __device__ inline int b2v_d2f(int Cm, int Cv, int bilin, int l2_rv = 0) {
    int d = Cm + 6 * Cv;
    if (l2_rv > 0) d += 2 * (l2_rv * Cv - Cv);
    if (bilin) d += Cm + Cm * (Cm + 1) / 2 + 4 * Cv * (Cv - 1);
    return d;
}

template <typename T>
__global__ void k_b2v_bilin_fwd(int N, Dims D, const T* __restrict__ xm, const T* __restrict__ vr,
                                const T* __restrict__ vd1, const T* __restrict__ vd2,
                                T* __restrict__ mvec, int tangent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, D2f = D.D2f, base = Cm + 6 * Cv;
    const T* xm0 = xm + (size_t)i * Cm;
    const T* ms0 = mvec + (size_t)i * D2f;
    const T* xm1 = tangent ? (xm + ((size_t)N + i) * Cm) : nullptr;
    const T* ms1 = tangent ? (mvec + ((size_t)N + i) * D2f) : nullptr;
    T* out = mvec + ((size_t)(tangent ? N : 0) + i) * D2f + base;
    int p = 0;
    for (int c = 0; c < Cm; ++c)
        out[p++] = tangent ? (xm1[c] * ms0[c] + xm0[c] * ms1[c]) : (xm0[c] * ms0[c]);
    for (int a = 0; a < Cm; ++a)
        for (int b = a; b < Cm; ++b)
            out[p++] = tangent ? (ms1[a] * ms0[b] + ms0[a] * ms1[b]) : (ms0[a] * ms0[b]);
    if (Cv > 1) {
        auto dot_ab = [&](const T* A, int a, const T* B, int b) -> T {
            T s = (T)0;
            for (int m = 0; m < 3; ++m) {
                const size_t oa = ((size_t)i * 3 + m) * Cv + a;
                const size_t ob = ((size_t)i * 3 + m) * Cv + b;
                if (!tangent) {
                    s += A[oa] * B[ob];
                } else {
                    const size_t oad = (((size_t)N + i) * 3 + m) * Cv + a;
                    const size_t obd = (((size_t)N + i) * 3 + m) * Cv + b;
                    s += A[oad] * B[ob] + A[oa] * B[obd];
                }
            }
            return s;
        };
        for (int a = 0; a < Cv; ++a) for (int b = 0; b < Cv; ++b) if (a != b) out[p++] = dot_ab(vr, a, vd1, b);
        for (int a = 0; a < Cv; ++a) for (int b = 0; b < Cv; ++b) if (a != b) out[p++] = dot_ab(vr, a, vd2, b);
        for (int a = 0; a < Cv; ++a) for (int b = a + 1; b < Cv; ++b) out[p++] = dot_ab(vd1, a, vd1, b);
        for (int a = 0; a < Cv; ++a) for (int b = a + 1; b < Cv; ++b) out[p++] = dot_ab(vd2, a, vd2, b);
        for (int a = 0; a < Cv; ++a) for (int b = 0; b < Cv; ++b) if (a != b) out[p++] = dot_ab(vd1, a, vd2, b);
    }
}

template <typename T>
__global__ void k_b2v_bilin_bwd(int N, Dims D, const T* __restrict__ xm, const T* __restrict__ vr,
                                const T* __restrict__ vd1, const T* __restrict__ vd2,
                                const T* __restrict__ mvec, T* __restrict__ mb,
                                T* __restrict__ vrb, T* __restrict__ vd1b, T* __restrict__ vd2b, int dual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, D2f = D.D2f, base = Cm + 6 * Cv;
    const T* xm0 = xm + (size_t)i * Cm;
    const T* ms0 = mvec + (size_t)i * D2f;
    const T* xm1 = dual ? (xm + ((size_t)N + i) * Cm) : nullptr;
    const T* ms1 = dual ? (mvec + ((size_t)N + i) * D2f) : nullptr;
    T* mb0 = mb + (size_t)i * D2f;
    T* mb1 = dual ? (mb + ((size_t)N + i) * D2f) : nullptr;
    const T* g0 = mb0 + base;
    const T* g1 = dual ? (mb1 + base) : nullptr;
    int p = 0;
    for (int c = 0; c < Cm; ++c) {
        const T w0 = g0[p], w1 = dual ? g1[p] : (T)0; ++p;
        mb0[c] += w0 * xm0[c] + (dual ? w1 * xm1[c] : (T)0);
        if (dual) mb1[c] += w1 * xm0[c];
    }
    for (int a = 0; a < Cm; ++a) {
        for (int b = a; b < Cm; ++b) {
            const T w0 = g0[p], w1 = dual ? g1[p] : (T)0; ++p;
            mb0[a] += w0 * ms0[b] + (dual ? w1 * ms1[b] : (T)0);
            mb0[b] += w0 * ms0[a] + (dual ? w1 * ms1[a] : (T)0);
            if (dual) {
                mb1[a] += w1 * ms0[b];
                mb1[b] += w1 * ms0[a];
            }
        }
    }
    if (Cv > 1) {
        auto add_dot = [&](const T* A, T* Ab, int a, const T* B, T* Bb, int b) {
            const T w0 = g0[p], w1 = dual ? g1[p] : (T)0; ++p;
            for (int m = 0; m < 3; ++m) {
                const size_t oa = ((size_t)i * 3 + m) * Cv + a;
                const size_t ob = ((size_t)i * 3 + m) * Cv + b;
                if (!dual) {
                    Ab[oa] += w0 * B[ob];
                    Bb[ob] += w0 * A[oa];
                } else {
                    const size_t oad = (((size_t)N + i) * 3 + m) * Cv + a;
                    const size_t obd = (((size_t)N + i) * 3 + m) * Cv + b;
                    Ab[oa]  += w0 * B[ob] + w1 * B[obd];
                    Bb[ob]  += w0 * A[oa] + w1 * A[oad];
                    Ab[oad] += w1 * B[ob];
                    Bb[obd] += w1 * A[oa];
                }
            }
        };
        for (int a = 0; a < Cv; ++a) for (int b = 0; b < Cv; ++b) if (a != b) add_dot(vr, vrb, a, vd1, vd1b, b);
        for (int a = 0; a < Cv; ++a) for (int b = 0; b < Cv; ++b) if (a != b) add_dot(vr, vrb, a, vd2, vd2b, b);
        for (int a = 0; a < Cv; ++a) for (int b = a + 1; b < Cv; ++b) add_dot(vd1, vd1b, a, vd1, vd1b, b);
        for (int a = 0; a < Cv; ++a) for (int b = a + 1; b < Cv; ++b) add_dot(vd2, vd2b, a, vd2, vd2b, b);
        for (int a = 0; a < Cv; ++a) for (int b = 0; b < Cv; ++b) if (a != b) add_dot(vd1, vd1b, a, vd2, vd2b, b);
    }
}

template <typename T>
__global__ void k_b2v_bilin_xmb_add(int N, Dims D, const T* __restrict__ mvec, const T* __restrict__ mb,
                                    T* __restrict__ xmb, int dual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, D2f = D.D2f, base = Cm + 6 * D.Cv;
    const T* ms0 = mvec + (size_t)i * D2f;
    const T* ms1 = dual ? (mvec + ((size_t)N + i) * D2f) : nullptr;
    const T* g0  = mb + (size_t)i * D2f + base;
    const T* g1  = dual ? (mb + ((size_t)N + i) * D2f + base) : nullptr;
    for (int c = 0; c < Cm; ++c) {
        const T w0 = g0[c], w1 = dual ? g1[c] : (T)0;
        xmb[(size_t)i * Cm + c] += w0 * ms0[c] + (dual ? w1 * ms1[c] : (T)0);
        if (dual) xmb[((size_t)N + i) * Cm + c] += w1 * ms0[c];
    }
}

template <typename T>
__global__ void k_gv_contract_bwd(long rows, Dims D, const T* __restrict__ Wvd, const T* __restrict__ Wvt,
                                  const T* __restrict__ Wvl, const T* __restrict__ Wvg, const T* __restrict__ mb,
                                  const T* __restrict__ vd1b, const T* __restrict__ vd2b, T* __restrict__ Gvdb,
                                  T* __restrict__ Gvtb, T* __restrict__ Gvlb, T* __restrict__ Gvgb) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm, D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * nb * Cv) return;
    const long i = t / (nb * Cv);
    const int nk = (int)(t % (nb * Cv)), k = nk % Cv;
    Gvdb[t] = Wvd[nk] * mb[i * D2f + Cm + k];
    const T wt = Wvt[nk], wl = Wvl[nk], wg = Wvg[nk];
    for (int m = 0; m < 3; ++m) {
        const size_t o = ((i * 3 + m) * nb + (nk / Cv)) * Cv + k;
        const T a = vd1b[(i * 3 + m) * Cv + k], b = vd2b[(i * 3 + m) * Cv + k];
        Gvtb[o] = wt * a;
        Gvlb[o] = wl * a;
        Gvgb[o] = wg * b;
    }
}

template <typename T>
__global__ void k_wv_grad(long rows, Dims D, const T* __restrict__ mb, const T* __restrict__ vd1b, const T* __restrict__ vd2b,
                          const T* __restrict__ Gvd, const T* __restrict__ Gvt, const T* __restrict__ Gvl, const T* __restrict__ Gvg,
                          T* __restrict__ Wvdb, T* __restrict__ Wvtb, T* __restrict__ Wvlb, T* __restrict__ Wvgb, int rows_per_block) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm, D2f = D.D2f;
    const int nk = threadIdx.x;
    if (nk >= nb * Cv) return;
    const int n = nk / Cv, k = nk % Cv;
    const long r0 = (long)blockIdx.x * rows_per_block, r1 = min(rows, r0 + rows_per_block);
    T sd = (T)0, st = (T)0, sl = (T)0, sg = (T)0;
    for (long i = r0; i < r1; ++i) {
        sd += mb[i * D2f + Cm + k] * Gvd[(i * nb + n) * Cv + k];
        for (int m = 0; m < 3; ++m) {
            const size_t o = ((i * 3 + m) * nb + n) * Cv + k;
            const T a = vd1b[(i * 3 + m) * Cv + k], b = vd2b[(i * 3 + m) * Cv + k];
            st += a * Gvt[o];
            sl += a * Gvl[o];
            sg += b * Gvg[o];
        }
    }
    atomicAdd(Wvdb + nk, sd);
    atomicAdd(Wvtb + nk, st);
    atomicAdd(Wvlb + nk, sl);
    atomicAdd(Wvgb + nk, sg);
}

// B2-V edge force contribution (one thread per edge, adds to g_e)
template <typename T>
__global__ void k_edge_force_v(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                               const T* __restrict__ vec, const T* __restrict__ Gvdb, const T* __restrict__ Gvtb,
                               const T* __restrict__ Gvlb, const T* __restrict__ Gvgb, const T* __restrict__ xm,
                               const T* __restrict__ vs, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm;
    const T* ve = vec + 3 * e;
    const T r2 = ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2];
    const T r = c_basis_r2 ? rc : tsqrt(r2);
    const T ir = (T)1 / r;
    const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
    T phi[kMaxNB], dphi[kMaxNB];
    if (c_basis_r2) radial_r2<T>(r2, rc, warp, nb, phi, dphi);
    else radial<T>(r, rc, warp, nb, phi, dphi);
    const int i = rcv[e], j = snd[e];
    T f[3] = {};
    for (int k = 0; k < Cv; ++k) {
        const T xj = xm[(size_t)j * Cm + k];
        T vj[3];
        for (int m = 0; m < 3; ++m) vj[m] = vs[((size_t)j * 3 + m) * Cv + k];
        const T p = vj[0] * u[0] + vj[1] * u[1] + vj[2] * u[2];
        for (int n = 0; n < nb; ++n) {
            const T ph = phi[n], dph = dphi[n], ph_r = ph * ir;
            const T gd = Gvdb[((size_t)i * nb + n) * Cv + k];
            T gt[3], gl[3], gg[3];
            for (int m = 0; m < 3; ++m) {
                const size_t o = (((size_t)i * 3 + m) * nb + n) * Cv + k;
                gt[m] = Gvtb[o]; gl[m] = Gvlb[o]; gg[m] = Gvgb[o];
            }
            const T q = gl[0] * u[0] + gl[1] * u[1] + gl[2] * u[2];
            const T qg = gg[0] * u[0] + gg[1] * u[1] + gg[2] * u[2];
            const T gt_v = gt[0] * vj[0] + gt[1] * vj[1] + gt[2] * vj[2];
            // radial part along u
            const T s_rad = dph * (gd * p + gt_v + p * q + xj * qg);
            if (c_basis_r2) {
                for (int m = 0; m < 3; ++m)
                    f[m] += s_rad * u[m] + ph_r * ((gd + q) * vj[m] + p * gl[m] + xj * gg[m]);
            } else {
                for (int m = 0; m < 3; ++m)
                    f[m] += s_rad * u[m]
                          + ph_r * ((gd + q) * (vj[m] - p * u[m]) + p * (gl[m] - q * u[m]) + xj * (gg[m] - qg * u[m]));
            }
        }
    }
    for (int m = 0; m < 3; ++m) g[3 * e + m] += f[m];
}

// B2-V sender gather: assigns vsb[j, 3, Cv] and ADDS Gvgb's share to xmb[j, 0..Cv-1] (primal + dual)
template <typename T>
__global__ void k_v_gather(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                           const T* __restrict__ vec, const T* __restrict__ Gvdb, const T* __restrict__ Gvtb,
                           const T* __restrict__ Gvlb, const T* __restrict__ Gvgb, int dual, const T* __restrict__ v,
                           const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ vsb, T* __restrict__ xmb) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int j = (int)(t / Cv), k = (int)(t % Cv);
    T vb[3] = {}, dvb[3] = {}, xb = (T)0, dxb = (T)0;
    const T* ep = dual ? (eps + 9 * afr[j]) : nullptr;
    const int e0_vb = row[j], e1_vb = row_end_rc<T>(e0_vb, row[j + 1], vec, rc);
    for (int e = e0_vb; e < e1_vb; ++e) {
        // e = (j <- i) has vec_e = x_j - x_i; reverse edge e_orig = (i <- j) has u = -u_e, du = -du_e, dr = +dr_e
        const T* ve = vec + 3 * e;
        const T r2 = ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2];
        const T r = c_basis_r2 ? rc : tsqrt(r2);
        const T ir = (T)1 / r;
        const T u[3] = {-ve[0] * ir, -ve[1] * ir, -ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        if (c_basis_r2) radial_r2<T>(r2, rc, warp, nb, phi, dphi);
        else radial<T>(r, rc, warp, nb, phi, dphi);
        const int i = snd[e];
        T dr = (T)0, du[3] = {};
        if (dual) {
            T w[3];
            for (int c = 0; c < 3; ++c)
                w[c] = pair_s<T>(e) * (v[3 * i + c] - v[3 * j + c]) + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            // u_e = -u, w_orig = -w -> dr = u_e . w = (-u) . w
            dr = -(u[0] * w[0] + u[1] * w[1] + u[2] * w[2]);
            // du_orig = -du_e = -(w + dr * u) / r  (or -w / rc when c_basis_r2)
            const T proj = c_basis_r2 ? (T)0 : dr;
            for (int m = 0; m < 3; ++m) du[m] = -(w[m] + proj * u[m]) * ir;
        }
        for (int n = 0; n < nb; ++n) {
            const T ph = phi[n], dph_dr = dphi[n] * dr;
            const T gd = Gvdb[((size_t)i * nb + n) * Cv + k];
            T gt[3], gl[3], gg[3];
            for (int m = 0; m < 3; ++m) {
                const size_t o = (((size_t)i * 3 + m) * nb + n) * Cv + k;
                gt[m] = Gvtb[o]; gl[m] = Gvlb[o]; gg[m] = Gvgb[o];
            }
            const T q = gl[0] * u[0] + gl[1] * u[1] + gl[2] * u[2];
            const T qg = gg[0] * u[0] + gg[1] * u[1] + gg[2] * u[2];
            for (int m = 0; m < 3; ++m) vb[m] += ph * (gd * u[m] + gt[m] + q * u[m]);
            xb += ph * qg;
            if (dual) {
                const size_t id = (size_t)N + (size_t)i;
                const T dgd = Gvdb[(id * nb + n) * Cv + k];
                T dgt[3], dgl[3], dgg[3];
                for (int m = 0; m < 3; ++m) {
                    const size_t o = ((id * 3 + m) * nb + n) * Cv + k;
                    dgt[m] = Gvtb[o]; dgl[m] = Gvlb[o]; dgg[m] = Gvgb[o];
                }
                const T dq = dgl[0] * u[0] + dgl[1] * u[1] + dgl[2] * u[2];
                const T dq_du = dgl[0] * du[0] + dgl[1] * du[1] + dgl[2] * du[2];
                const T dqg = dgg[0] * u[0] + dgg[1] * u[1] + dgg[2] * u[2];
                const T dqg_du = dgg[0] * du[0] + dgg[1] * du[1] + dgg[2] * du[2];
                for (int m = 0; m < 3; ++m) {
                    vb[m] += dph_dr * (dgd * u[m] + dgt[m] + dq * u[m]) + ph * (dgd * du[m] + dq_du * u[m] + dq * du[m]);
                    dvb[m] += ph * (dgd * u[m] + dgt[m] + dq * u[m]);
                }
                xb += dph_dr * dqg + ph * dqg_du;
                dxb += ph * dqg;
            }
        }
    }
    for (int m = 0; m < 3; ++m) vsb[((size_t)j * 3 + m) * Cv + k] = vb[m];
    xmb[(size_t)j * Cm + k] += xb;
    if (dual) {
        for (int m = 0; m < 3; ++m) vsb[(((size_t)N + j) * 3 + m) * Cv + k] = dvb[m];
        xmb[((size_t)N + j) * Cm + k] += dxb;
    }
}

// ============================================================================== B2-VT: Tensor-Core Vector-Jacobian 2-Hop
// Compact sender message m_j = [xm_j(Cs), vs_j(3, Cv)] (M2 = Cs + 3*Cv).
// Shared edge basis b_e = phi_{0..nb2-1}(r) (x) [1, u_x, u_y, u_z] (B2 = 4*nb2), zero per-edge filter weights.
// Per-atom tensor M_i[B2, M2] = sum_e b_e m_j^T decomposes into exact O(3) irreps:
//   l=0: S_0[nb2, Cs] + Div[nb2, Cv] (trace of u (x) v_j)
//   l=1 polar: V_grad[nb2, Cs] + V_par[nb2, Cv] -> Wv1 -> P1, Q1 -> (P1.Q1, vr.P1, vr.Q1)
//   l=1 axial (curl): Vc[nb2, Cv] (antisym of u (x) v_j) -> Wvc -> Pc, Qc -> (Pc.Qc)
//   l=2 quadrupole: Vq[nb2, Cv] (sym traceless of u (x) v_j, 5 comps) -> Wvq -> Pq, Qq -> (Pq:Qq)

template <typename T>
__global__ void k_b2vt_pack_m(int rows, int Cs, int Cv, const T* __restrict__ xm, const T* __restrict__ vs, T* __restrict__ msend) {
    const int M2 = Cs + 3 * Cv;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)rows * M2) return;
    const int r = (int)(t / M2), q = (int)(t % M2);
    if (q < Cs) {
        msend[t] = xm[(size_t)r * Cs + q];
    } else {
        const int a = (q - Cs) / Cv, k = (q - Cs) % Cv;
        msend[t] = vs[((size_t)r * 3 + a) * Cv + k];
    }
}

template <typename T>
__global__ void k_b2vt_unpack_mb(int rows, int Cs, int Cv, const T* __restrict__ msendb, T* __restrict__ xmb, T* __restrict__ vsb) {
    const int M2 = Cs + 3 * Cv;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)rows * M2) return;
    const int r = (int)(t / M2), q = (int)(t % M2);
    if (q < Cs) {
        xmb[(size_t)r * Cs + q] = msendb[t];
    } else {
        const int a = (q - Cs) / Cv, k = (q - Cs) % Cv;
        vsb[((size_t)r * 3 + a) * Cv + k] = msendb[t];
    }
}

// Receiver gather: M_i[B2, M2] = sum_{e in row(i)} b_e[B2] * m_j[M2] (primal or tangent)
template <typename T>
__global__ void k_b2vt_gather(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                              const T* __restrict__ vec, const T* __restrict__ msend, int tangent, const T* __restrict__ v,
                              const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ M) {
    const int nb2 = D.nb2, B2 = 4 * nb2, M2 = D.Cm + 3 * D.Cv;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * M2) return;
    const int i = (int)(t / M2), q = (int)(t % M2);
    T acc[4 * kMaxNB];
    for (int p = 0; p < B2; ++p) acc[p] = (T)0;
    const T* ep = tangent ? (eps + 9 * afr[i]) : nullptr;
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const int j = snd[e];
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        if (!tangent) {
            radial<T>(r, rc, warp, nb2, phi, dphi);
            const T mj = msend[(size_t)j * M2 + q];
            for (int n = 0; n < nb2; ++n) {
                const T ph = phi[n] * mj;
                acc[4 * n + 0] += ph;
                acc[4 * n + 1] += ph * u[0];
                acc[4 * n + 2] += ph * u[1];
                acc[4 * n + 3] += ph * u[2];
            }
        } else {
            radial<T>(r, rc, warp, nb2, phi, dphi);
            T w[3];
            for (int c = 0; c < 3; ++c)
                w[c] = pair_s<T>(e) * (v[3 * j + c] - v[3 * i + c]) + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            const T dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            const T du[3] = {(w[0] - dr * u[0]) * ir, (w[1] - dr * u[1]) * ir, (w[2] - dr * u[2]) * ir};
            const T mj = msend[(size_t)j * M2 + q];
            const T dmj = msend[((size_t)N + j) * M2 + q];
            for (int n = 0; n < nb2; ++n) {
                const T ph = phi[n], dph_dr = dphi[n] * dr;
                acc[4 * n + 0] += dph_dr * mj + ph * dmj;
                for (int a = 0; a < 3; ++a)
                    acc[4 * n + 1 + a] += (dph_dr * u[a] + ph * du[a]) * mj + ph * u[a] * dmj;
            }
        }
    }
    const size_t io = (size_t)(tangent ? N : 0) + (size_t)i;
    T* out = M + io * (size_t)B2 * M2 + q;
    for (int p = 0; p < B2; ++p) out[(size_t)p * M2] = acc[p];
}

// Linear O(3) irrep decomposition of M[rows, B2, M2] -> mvec[rows, 0..Ns-1], V1[rows, 3, Ns], Vc[rows, 3, Nc], Vq[rows, 5, Nc]
template <typename T>
__global__ void k_b2vt_decomp_fwd(int rows, Dims D, const T* __restrict__ M, T* __restrict__ mvec,
                                  T* __restrict__ V1, T* __restrict__ Vc, T* __restrict__ Vq) {
    const int nb2 = D.nb2, Cs = D.Cm, Cv = D.Cv, B2 = 4 * nb2, M2 = Cs + 3 * Cv;
    const int Ns = nb2 * (Cs + Cv), Nc = nb2 * Cv, D2f = D.D2f;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const T* Mi = M + (size_t)r * B2 * M2;
    auto at = [&](int p, int q) -> T { return Mi[(size_t)p * M2 + q]; };
    T* mv = mvec + (size_t)r * D2f;
    const T IS2 = (T)0.7071067811865475244;   // 1/sqrt(2)
    const T IS6 = (T)0.40824829046386301637;  // 1/sqrt(6)
    for (int n = 0; n < nb2; ++n) {
        for (int c = 0; c < Cs; ++c) {
            const int idx = n * Cs + c;
            mv[idx] = at(4 * n + 0, c);
            for (int a = 0; a < 3; ++a) V1[((size_t)r * 3 + a) * Ns + idx] = at(4 * n + 1 + a, c);
        }
        for (int k = 0; k < Cv; ++k) {
            const int idx_s = nb2 * Cs + n * Cv + k;
            const int idx_c = n * Cv + k;
            T Tmat[3][3];
            for (int a = 0; a < 3; ++a) {
                V1[((size_t)r * 3 + a) * Ns + idx_s] = at(4 * n + 0, Cs + a * Cv + k);
                for (int b_ = 0; b_ < 3; ++b_) Tmat[a][b_] = at(4 * n + 1 + a, Cs + b_ * Cv + k);
            }
            mv[idx_s] = Tmat[0][0] + Tmat[1][1] + Tmat[2][2];
            Vc[((size_t)r * 3 + 0) * Nc + idx_c] = Tmat[1][2] - Tmat[2][1];
            Vc[((size_t)r * 3 + 1) * Nc + idx_c] = Tmat[2][0] - Tmat[0][2];
            Vc[((size_t)r * 3 + 2) * Nc + idx_c] = Tmat[0][1] - Tmat[1][0];
            Vq[((size_t)r * 5 + 0) * Nc + idx_c] = (Tmat[0][1] + Tmat[1][0]) * IS2;
            Vq[((size_t)r * 5 + 1) * Nc + idx_c] = (Tmat[0][2] + Tmat[2][0]) * IS2;
            Vq[((size_t)r * 5 + 2) * Nc + idx_c] = (Tmat[1][2] + Tmat[2][1]) * IS2;
            Vq[((size_t)r * 5 + 3) * Nc + idx_c] = (Tmat[0][0] - Tmat[1][1]) * IS2;
            Vq[((size_t)r * 5 + 4) * Nc + idx_c] = ((T)2 * Tmat[2][2] - Tmat[0][0] - Tmat[1][1]) * IS6;
        }
    }
}

// Exact linear transpose of k_b2vt_decomp_fwd: (mb[0..Ns-1], V1b, Vcb, Vqb) -> dM[rows, B2, M2]
template <typename T>
__global__ void k_b2vt_decomp_bwd(int rows, Dims D, const T* __restrict__ mb, const T* __restrict__ V1b,
                                  const T* __restrict__ Vcb, const T* __restrict__ Vqb, T* __restrict__ dM) {
    const int nb2 = D.nb2, Cs = D.Cm, Cv = D.Cv, B2 = 4 * nb2, M2 = Cs + 3 * Cv;
    const int Ns = nb2 * (Cs + Cv), Nc = nb2 * Cv, D2f = D.D2f;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    T* dMi = dM + (size_t)r * B2 * M2;
    auto at = [&](int p, int q) -> T& { return dMi[(size_t)p * M2 + q]; };
    const T* mbi = mb + (size_t)r * D2f;
    const T IS2 = (T)0.7071067811865475244;
    const T IS6 = (T)0.40824829046386301637;
    for (int n = 0; n < nb2; ++n) {
        for (int c = 0; c < Cs; ++c) {
            const int idx = n * Cs + c;
            at(4 * n + 0, c) = mbi[idx];
            for (int a = 0; a < 3; ++a) at(4 * n + 1 + a, c) = V1b[((size_t)r * 3 + a) * Ns + idx];
        }
        for (int k = 0; k < Cv; ++k) {
            const int idx_s = nb2 * Cs + n * Cv + k;
            const int idx_c = n * Cv + k;
            for (int a = 0; a < 3; ++a) at(4 * n + 0, Cs + a * Cv + k) = V1b[((size_t)r * 3 + a) * Ns + idx_s];
            const T gtr = mbi[idx_s];
            const T cx = Vcb[((size_t)r * 3 + 0) * Nc + idx_c];
            const T cy = Vcb[((size_t)r * 3 + 1) * Nc + idx_c];
            const T cz = Vcb[((size_t)r * 3 + 2) * Nc + idx_c];
            const T q0 = Vqb[((size_t)r * 5 + 0) * Nc + idx_c] * IS2;
            const T q1 = Vqb[((size_t)r * 5 + 1) * Nc + idx_c] * IS2;
            const T q2 = Vqb[((size_t)r * 5 + 2) * Nc + idx_c] * IS2;
            const T q3 = Vqb[((size_t)r * 5 + 3) * Nc + idx_c] * IS2;
            const T q4 = Vqb[((size_t)r * 5 + 4) * Nc + idx_c] * IS6;
            at(4 * n + 1 + 0, Cs + 0 * Cv + k) = gtr + q3 - q4;
            at(4 * n + 1 + 1, Cs + 1 * Cv + k) = gtr - q3 - q4;
            at(4 * n + 1 + 2, Cs + 2 * Cv + k) = gtr + (T)2 * q4;
            at(4 * n + 1 + 0, Cs + 1 * Cv + k) = q0 + cz;
            at(4 * n + 1 + 1, Cs + 0 * Cv + k) = q0 - cz;
            at(4 * n + 1 + 0, Cs + 2 * Cv + k) = q1 - cy;
            at(4 * n + 1 + 2, Cs + 0 * Cv + k) = q1 + cy;
            at(4 * n + 1 + 1, Cs + 2 * Cv + k) = q2 + cx;
            at(4 * n + 1 + 2, Cs + 1 * Cv + k) = q2 - cx;
        }
    }
}

// 5 O(3) quadratic invariants for B2-VT: P1.Q1, vr.P1, vr.Q1, Pc.Qc, Pq:Qq -> mvec[Ns .. Ns + 5*Cv - 1]
template <typename T>
__global__ void k_b2vt_inv_fwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ pq1,
                               const T* __restrict__ pqc, const T* __restrict__ pqq, T* __restrict__ mvec, int tangent) {
    const int Cv = D.Cv, Ns = D.nb2 * (D.Cm + Cv), D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int i = (int)(t / Cv), k = (int)(t % Cv);
    T f0 = (T)0, f1 = (T)0, f2 = (T)0, f3 = (T)0, f4 = (T)0;
    if (!tangent) {
        for (int m = 0; m < 3; ++m) {
            const T r = vr[((size_t)i * 3 + m) * Cv + k];
            const T p1 = pq1[((size_t)i * 3 + m) * (2 * Cv) + k], q1 = pq1[((size_t)i * 3 + m) * (2 * Cv) + Cv + k];
            const T pc = pqc[((size_t)i * 3 + m) * (2 * Cv) + k], qc = pqc[((size_t)i * 3 + m) * (2 * Cv) + Cv + k];
            f0 += p1 * q1; f1 += r * p1; f2 += r * q1; f3 += pc * qc;
        }
        for (int m = 0; m < 5; ++m) {
            const T pq = pqq[((size_t)i * 5 + m) * (2 * Cv) + k], qq = pqq[((size_t)i * 5 + m) * (2 * Cv) + Cv + k];
            f4 += pq * qq;
        }
    } else {
        for (int m = 0; m < 3; ++m) {
            const T r = vr[((size_t)i * 3 + m) * Cv + k], dr = vr[(((size_t)N + i) * 3 + m) * Cv + k];
            const T p1 = pq1[((size_t)i * 3 + m) * (2 * Cv) + k], q1 = pq1[((size_t)i * 3 + m) * (2 * Cv) + Cv + k];
            const T dp1 = pq1[(((size_t)N + i) * 3 + m) * (2 * Cv) + k], dq1 = pq1[(((size_t)N + i) * 3 + m) * (2 * Cv) + Cv + k];
            const T pc = pqc[((size_t)i * 3 + m) * (2 * Cv) + k], qc = pqc[((size_t)i * 3 + m) * (2 * Cv) + Cv + k];
            const T dpc = pqc[(((size_t)N + i) * 3 + m) * (2 * Cv) + k], dqc = pqc[(((size_t)N + i) * 3 + m) * (2 * Cv) + Cv + k];
            f0 += dp1 * q1 + p1 * dq1;
            f1 += dr * p1 + r * dp1;
            f2 += dr * q1 + r * dq1;
            f3 += dpc * qc + pc * dqc;
        }
        for (int m = 0; m < 5; ++m) {
            const T pq = pqq[((size_t)i * 5 + m) * (2 * Cv) + k], qq = pqq[((size_t)i * 5 + m) * (2 * Cv) + Cv + k];
            const T dpq = pqq[(((size_t)N + i) * 5 + m) * (2 * Cv) + k], dqq = pqq[(((size_t)N + i) * 5 + m) * (2 * Cv) + Cv + k];
            f4 += dpq * qq + pq * dqq;
        }
    }
    const size_t io = (size_t)(tangent ? N : 0) + (size_t)i;
    T* out = mvec + io * D2f + Ns + k;
    out[0 * Cv] = f0; out[1 * Cv] = f1; out[2 * Cv] = f2; out[3 * Cv] = f3; out[4 * Cv] = f4;
}

template <typename T>
__global__ void k_b2vt_inv_bwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ pq1,
                               const T* __restrict__ pqc, const T* __restrict__ pqq, const T* __restrict__ mb,
                               T* __restrict__ vrb, T* __restrict__ pq1b, T* __restrict__ pqcb, T* __restrict__ pqqb, int dual) {
    const int Cv = D.Cv, Ns = D.nb2 * (D.Cm + Cv), D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int i = (int)(t / Cv), k = (int)(t % Cv);
    const T* g = mb + (size_t)i * D2f + Ns + k;
    const T g0 = g[0 * Cv], g1 = g[1 * Cv], g2 = g[2 * Cv], g3 = g[3 * Cv], g4 = g[4 * Cv];
    const T* dg = dual ? (mb + ((size_t)N + i) * D2f + Ns + k) : nullptr;
    const T dg0 = dual ? dg[0 * Cv] : (T)0, dg1 = dual ? dg[1 * Cv] : (T)0, dg2 = dual ? dg[2 * Cv] : (T)0,
            dg3 = dual ? dg[3 * Cv] : (T)0, dg4 = dual ? dg[4 * Cv] : (T)0;
    for (int m = 0; m < 3; ++m) {
        const size_t or_ = ((size_t)i * 3 + m) * Cv + k;
        const size_t op = ((size_t)i * 3 + m) * (2 * Cv) + k;
        const T r = vr[or_], p1 = pq1[op], q1 = pq1[op + Cv], pc = pqc[op], qc = pqc[op + Cv];
        T rb = g1 * p1 + g2 * q1;
        T p1b = g0 * q1 + g1 * r, q1b = g0 * p1 + g2 * r;
        T pcb = g3 * qc, qcb = g3 * pc;
        if (dual) {
            const size_t ord = (((size_t)N + i) * 3 + m) * Cv + k;
            const size_t opd = (((size_t)N + i) * 3 + m) * (2 * Cv) + k;
            const T dr = vr[ord], dp1 = pq1[opd], dq1 = pq1[opd + Cv], dpc = pqc[opd], dqc = pqc[opd + Cv];
            rb += dg1 * dp1 + dg2 * dq1;
            p1b += dg0 * dq1 + dg1 * dr; q1b += dg0 * dp1 + dg2 * dr;
            pcb += dg3 * dqc; qcb += dg3 * dpc;
            vrb[ord] = dg1 * p1 + dg2 * q1;
            pq1b[opd] = dg0 * q1 + dg1 * r; pq1b[opd + Cv] = dg0 * p1 + dg2 * r;
            pqcb[opd] = dg3 * qc; pqcb[opd + Cv] = dg3 * pc;
        }
        vrb[or_] = rb;
        pq1b[op] = p1b; pq1b[op + Cv] = q1b;
        pqcb[op] = pcb; pqcb[op + Cv] = qcb;
    }
    for (int m = 0; m < 5; ++m) {
        const size_t op = ((size_t)i * 5 + m) * (2 * Cv) + k;
        const T pq = pqq[op], qq = pqq[op + Cv];
        T pqb = g4 * qq, qqb = g4 * pq;
        if (dual) {
            const size_t opd = (((size_t)N + i) * 5 + m) * (2 * Cv) + k;
            const T dpq = pqq[opd], dqq = pqq[opd + Cv];
            pqb += dg4 * dqq; qqb += dg4 * dpq;
            pqqb[opd] = dg4 * qq; pqqb[opd + Cv] = dg4 * pq;
        }
        pqqb[op] = pqb; pqqb[op + Cv] = qqb;
    }
}

// B2-VT edge force contribution (one thread per edge, adds to g_e)
template <typename T>
__global__ void k_edge_force_vt(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                                const T* __restrict__ vec, const T* __restrict__ dM, const T* __restrict__ msend, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const int nb2 = D.nb2, B2 = 4 * nb2, M2 = D.Cm + 3 * D.Cv;
    const T* ve = vec + 3 * e;
    const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
    const T ir = (T)1 / r;
    const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
    T phi[kMaxNB], dphi[kMaxNB];
    radial<T>(r, rc, warp, nb2, phi, dphi);
    const int i = rcv[e], j = snd[e];
    const T* dMi = dM + (size_t)i * B2 * M2;
    const T* mj = msend + (size_t)j * M2;
    T s_rad = (T)0, gu[3] = {};
    for (int n = 0; n < nb2; ++n) {
        T s0 = (T)0, sv[3] = {};
        for (int q = 0; q < M2; ++q) {
            const T mq = mj[q];
            s0 += dMi[(size_t)(4 * n + 0) * M2 + q] * mq;
            sv[0] += dMi[(size_t)(4 * n + 1) * M2 + q] * mq;
            sv[1] += dMi[(size_t)(4 * n + 2) * M2 + q] * mq;
            sv[2] += dMi[(size_t)(4 * n + 3) * M2 + q] * mq;
        }
        const T su = sv[0] * u[0] + sv[1] * u[1] + sv[2] * u[2];
        s_rad += dphi[n] * (s0 + su);
        gu[0] += phi[n] * sv[0]; gu[1] += phi[n] * sv[1]; gu[2] += phi[n] * sv[2];
    }
    const T gu_u = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
    for (int m = 0; m < 3; ++m) g[3 * e + m] += s_rad * u[m] + ir * (gu[m] - gu_u * u[m]);
}

// B2-VT sender gather: msendb[j, q] = sum_{i in N(j)} sum_p b_{i<-j}[p] * dM_i[p, q] (primal + dual)
template <typename T>
__global__ void k_b2vt_send_gather(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                                   const T* __restrict__ vec, const T* __restrict__ dM, int dual, const T* __restrict__ v,
                                   const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ msendb) {
    const int nb2 = D.nb2, B2 = 4 * nb2, M2 = D.Cm + 3 * D.Cv;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * M2) return;
    const int j = (int)(t / M2), q = (int)(t % M2);
    T mb = (T)0, dmb = (T)0;
    const T* ep = dual ? (eps + 9 * afr[j]) : nullptr;
    for (int e = row[j]; e < row[j + 1]; ++e) {
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {-ve[0] * ir, -ve[1] * ir, -ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb2, phi, dphi);
        const int i = snd[e];
        T dr = (T)0, du[3] = {};
        if (dual) {
            T w[3];
            for (int c = 0; c < 3; ++c)
                w[c] = pair_s<T>(e) * (v[3 * i + c] - v[3 * j + c]) + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            dr = -(u[0] * w[0] + u[1] * w[1] + u[2] * w[2]);
            for (int m = 0; m < 3; ++m) du[m] = -(w[m] + dr * u[m]) * ir;
        }
        const T* dMi = dM + (size_t)i * B2 * M2 + q;
        const T* dMid = dual ? (dM + ((size_t)N + i) * B2 * M2 + q) : nullptr;
        for (int n = 0; n < nb2; ++n) {
            const T ph = phi[n];
            const T c0 = dMi[(size_t)(4 * n + 0) * M2];
            const T c1 = dMi[(size_t)(4 * n + 1) * M2], c2 = dMi[(size_t)(4 * n + 2) * M2], c3 = dMi[(size_t)(4 * n + 3) * M2];
            mb += ph * (c0 + c1 * u[0] + c2 * u[1] + c3 * u[2]);
            if (dual) {
                const T dph_dr = dphi[n] * dr;
                const T d0 = dMid[(size_t)(4 * n + 0) * M2];
                const T d1 = dMid[(size_t)(4 * n + 1) * M2], d2 = dMid[(size_t)(4 * n + 2) * M2], d3 = dMid[(size_t)(4 * n + 3) * M2];
                const T du_dot = d1 * u[0] + d2 * u[1] + d3 * u[2];
                const T ddu_dot = d1 * du[0] + d2 * du[1] + d3 * du[2];
                mb += dph_dr * (d0 + du_dot) + ph * ddu_dot;
                dmb += ph * (d0 + du_dot);
            }
        }
    }
    msendb[(size_t)j * M2 + q] = mb;
    if (dual) msendb[((size_t)N + j) * M2 + q] = dmb;
}

// ============================================================================== B2-P: Single-Pass Bilinear Multipole 2-Hop
// Symmetric pair energy E2_e(r_e, q_i, q_j, p_i, p_j) with zero Head-2 MLP and zero k2b pass.
template <typename T>
__global__ void k_b2p_fwd(int N, Dims D, T rc, T warp, T scale, const int* __restrict__ row, const int* __restrict__ snd,
                          const T* __restrict__ vec, const T* __restrict__ xm, const T* __restrict__ vs,
                          const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                          int tangent, const T* __restrict__ v, const T* __restrict__ eps, const int* __restrict__ afr,
                          T* __restrict__ Eml) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2;
    const T* ep = tangent ? (eps + 9 * afr[i]) : nullptr;
    T e_acc = (T)0;
    const int e0_p2 = row[i], e1_p2 = row_end_rc<T>(e0_p2, row[i + 1], vec, rc);
    for (int e = e0_p2; e < e1_p2; ++e) {
        const int j = snd[e];
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb2, phi, dphi);
        T dr = (T)0, du[3] = {};
        if (tangent) {
            T w[3];
            for (int m = 0; m < 3; ++m)
                w[m] = pair_s<T>(e) * (v[3 * j + m] - v[3 * i + m]) + ep[3 * m] * ve[0] + ep[3 * m + 1] * ve[1] + ep[3 * m + 2] * ve[2];
            dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int m = 0; m < 3; ++m) du[m] = (w[m] - dr * u[m]) * ir;
        }
        for (int c = 0; c < Cm; ++c) {
            T fss = (T)0, dfss = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const T w = Wss[n * Cm + c];
                fss += w * phi[n];
                if (tangent) dfss += w * dphi[n] * dr;
            }
            const T qi = xm[(size_t)i * Cm + c], qj = xm[(size_t)j * Cm + c];
            if (!tangent) {
                e_acc += fss * qi * qj;
            } else {
                const T dqi = xm[((size_t)N + i) * Cm + c], dqj = xm[((size_t)N + j) * Cm + c];
                e_acc += dfss * qi * qj + fss * (dqi * qj + qi * dqj);
            }
        }
        for (int k = 0; k < Cv; ++k) {
            T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const int nk = n * Cv + k;
                const T ph = phi[n];
                fsd += Wsd[nk] * ph;
                fdd1 += Wdd1[nk] * ph;
                fdd2 += Wdd2[nk] * ph;
                if (tangent) {
                    const T dph = dphi[n] * dr;
                    dfsd += Wsd[nk] * dph;
                    dfdd1 += Wdd1[nk] * dph;
                    dfdd2 += Wdd2[nk] * dph;
                }
            }
            const T qi = xm[(size_t)i * Cm + k], qj = xm[(size_t)j * Cm + k];
            T pi[3], pj[3];
            for (int m = 0; m < 3; ++m) {
                pi[m] = vs[((size_t)i * 3 + m) * Cv + k];
                pj[m] = vs[((size_t)j * 3 + m) * Cv + k];
            }
            const T a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
            const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
            const T d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            if (!tangent) {
                e_acc += fsd * (qi * b - qj * a) + fdd1 * d + fdd2 * a * b;
            } else {
                const T dqi = xm[((size_t)N + i) * Cm + k], dqj = xm[((size_t)N + j) * Cm + k];
                T dpi[3], dpj[3];
                for (int m = 0; m < 3; ++m) {
                    dpi[m] = vs[(((size_t)N + i) * 3 + m) * Cv + k];
                    dpj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + k];
                }
                const T da = dpi[0] * u[0] + dpi[1] * u[1] + dpi[2] * u[2] + pi[0] * du[0] + pi[1] * du[1] + pi[2] * du[2];
                const T db = dpj[0] * u[0] + dpj[1] * u[1] + dpj[2] * u[2] + pj[0] * du[0] + pj[1] * du[1] + pj[2] * du[2];
                const T dd = dpi[0] * pj[0] + dpi[1] * pj[1] + dpi[2] * pj[2] + pi[0] * dpj[0] + pi[1] * dpj[1] + pi[2] * dpj[2];
                e_acc += dfsd * (qi * b - qj * a) + fsd * (dqi * b + qi * db - dqj * a - qj * da)
                       + dfdd1 * d + fdd1 * dd + dfdd2 * a * b + fdd2 * (da * b + a * db);
            }
        }
    }
    Eml[(size_t)(tangent ? N : 0) + i] += (T)0.5 * scale * e_acc;
}

template <typename T>
__global__ void k_edge_force_b2p(int E, Dims D, T rc, T warp, T scale, const int* __restrict__ rcv, const int* __restrict__ snd,
                                 const T* __restrict__ vec, const T* __restrict__ bsw, const T* __restrict__ xm, const T* __restrict__ vs,
                                 const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                                 T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2;
    const int i = rcv[e], j = snd[e];
    const T* ve = vec + 3 * e;
    const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
    const T ir = (T)1 / r;
    const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
    T phi[kMaxNB], dphi[kMaxNB];
    radial<T>(r, rc, warp, nb2, phi, dphi);
    T s_rad = (T)0, gu[3] = {};
    for (int c = 0; c < Cm; ++c) {
        T dfss = (T)0;
        for (int n = 0; n < nb2; ++n) dfss += Wss[n * Cm + c] * dphi[n];
        s_rad += dfss * xm[(size_t)i * Cm + c] * xm[(size_t)j * Cm + c];
    }
    for (int k = 0; k < Cv; ++k) {
        T fsd = (T)0, dfsd = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
        for (int n = 0; n < nb2; ++n) {
            const int nk = n * Cv + k;
            fsd += Wsd[nk] * phi[n];
            dfsd += Wsd[nk] * dphi[n];
            dfdd1 += Wdd1[nk] * dphi[n];
            fdd2 += Wdd2[nk] * phi[n];
            dfdd2 += Wdd2[nk] * dphi[n];
        }
        const T qi = xm[(size_t)i * Cm + k], qj = xm[(size_t)j * Cm + k];
        T pi[3], pj[3];
        for (int m = 0; m < 3; ++m) {
            pi[m] = vs[((size_t)i * 3 + m) * Cv + k];
            pj[m] = vs[((size_t)j * 3 + m) * Cv + k];
        }
        const T a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
        const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
        const T d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
        s_rad += dfsd * (qi * b - qj * a) + dfdd1 * d + dfdd2 * a * b;
        for (int m = 0; m < 3; ++m)
            gu[m] += fsd * (qi * pj[m] - qj * pi[m]) + fdd2 * (b * pi[m] + a * pj[m]);
    }
    const T gu_u = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
    const T wt = (T)0.5 * scale * bsw[i];
    for (int m = 0; m < 3; ++m) g[3 * e + m] += wt * (s_rad * u[m] + ir * (gu[m] - gu_u * u[m]));
}

template <typename T>
__global__ void k_b2p_bwd(int N, Dims D, T rc, T warp, T scale, const int* __restrict__ row, const int* __restrict__ snd,
                          const T* __restrict__ vec, const T* __restrict__ xm, const T* __restrict__ vs,
                          const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                          const T* __restrict__ al, const T* __restrict__ be, int dual, const T* __restrict__ v,
                          const T* __restrict__ eps, const int* __restrict__ afr,
                          T* __restrict__ xmb, T* __restrict__ vsb,
                          T* __restrict__ gWss, T* __restrict__ gWsd, T* __restrict__ gWdd1, T* __restrict__ gWdd2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2;
    const int nss = nb2 * Cm, nvv = nb2 * Cv;
    const int nst_s = (nss <= (kMaxNB * 32) / 8) ? 8 : ((nss <= (kMaxNB * 32) / 4) ? 4 : ((nss <= (kMaxNB * 32) / 2) ? 2 : 1));
    const int nst_v = (nvv <= (kMaxNB * 16) / 8) ? 8 : ((nvv <= (kMaxNB * 16) / 4) ? 4 : ((nvv <= (kMaxNB * 16) / 2) ? 2 : 1));
    __shared__ T sgWss[kMaxNB * 32], sgWsd[kMaxNB * 16], sgWdd1[kMaxNB * 16], sgWdd2[kMaxNB * 16];
    if (dual) {
        for (int idx = threadIdx.x; idx < nst_s * nss; idx += blockDim.x) sgWss[idx] = (T)0;
        for (int idx = threadIdx.x; idx < nst_v * nvv; idx += blockDim.x) { sgWsd[idx] = (T)0; sgWdd1[idx] = (T)0; sgWdd2[idx] = (T)0; }
        __syncthreads();
    }
    const int off_s = (threadIdx.x & (nst_s - 1)) * nss;
    const int off_v = (threadIdx.x & (nst_v - 1)) * nvv;
    if (i < N) {
    const T* ep = dual ? (eps + 9 * afr[i]) : nullptr;
    T qb[32] = {}, dqb[32] = {};
    T pb[3][16] = {}, dpb[3][16] = {};
    const T ali = al[i], bei = dual ? be[i] : (T)0;
    const T wi_e = (T)0.5 * scale * ali, dwi_e = (T)0.5 * scale * bei;
    const int e0_pb = row[i], e1_pb = row_end_rc<T>(e0_pb, row[i + 1], vec, rc);
    for (int e = e0_pb; e < e1_pb; ++e) {
        const int j = snd[e];
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb2, phi, dphi);
        T dr = (T)0, du[3] = {};
        if (dual) {
            T w[3];
            for (int m = 0; m < 3; ++m)
                w[m] = pair_s<T>(e) * (v[3 * j + m] - v[3 * i + m]) + ep[3 * m] * ve[0] + ep[3 * m + 1] * ve[1] + ep[3 * m + 2] * ve[2];
            dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int m = 0; m < 3; ++m) du[m] = (w[m] - dr * u[m]) * ir;
        }
        const T we = (T)0.5 * scale * (ali + al[j]);
        const T dwe = dual ? (T)0.5 * scale * (bei + be[j]) : (T)0;
        for (int c = 0; c < Cm; ++c) {
            T fss = (T)0, dfss = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const T w = Wss[n * Cm + c];
                fss += w * phi[n];
                if (dual) dfss += w * dphi[n] * dr;
            }
            const T qi = xm[(size_t)i * Cm + c], qj = xm[(size_t)j * Cm + c];
            const T dE_dqi = fss * qj;
            qb[c] += we * dE_dqi;
            if (dual) {
                const T dqi = xm[((size_t)N + i) * Cm + c], dqj = xm[((size_t)N + j) * Cm + c];
                qb[c] += dwe * (dfss * qj + fss * dqj);
                dqb[c] += dwe * dE_dqi;
                const T qiqj = qi * qj, dqiqj = dqi * qj + qi * dqj;
                for (int n = 0; n < nb2; ++n) {
                    const T gw = wi_e * phi[n] * qiqj + dwi_e * (dphi[n] * dr * qiqj + phi[n] * dqiqj);
                    atomicAdd(sgWss + off_s + n * Cm + c, gw);
                }
            }
        }
        for (int k = 0; k < Cv; ++k) {
            T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const int nk = n * Cv + k;
                const T ph = phi[n];
                fsd += Wsd[nk] * ph;
                fdd1 += Wdd1[nk] * ph;
                fdd2 += Wdd2[nk] * ph;
                if (dual) {
                    const T dph = dphi[n] * dr;
                    dfsd += Wsd[nk] * dph;
                    dfdd1 += Wdd1[nk] * dph;
                    dfdd2 += Wdd2[nk] * dph;
                }
            }
            const T qi = xm[(size_t)i * Cm + k], qj = xm[(size_t)j * Cm + k];
            T pi[3], pj[3];
            for (int m = 0; m < 3; ++m) {
                pi[m] = vs[((size_t)i * 3 + m) * Cv + k];
                pj[m] = vs[((size_t)j * 3 + m) * Cv + k];
            }
            const T a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
            const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
            const T d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            const T dq_sd = fsd * b;
            qb[k] += we * dq_sd;
            const T c_u = -fsd * qj + fdd2 * b;
            for (int m = 0; m < 3; ++m) {
                const T dp_m = c_u * u[m] + fdd1 * pj[m];
                pb[m][k] += we * dp_m;
            }
            if (dual) {
                const T dqi = xm[((size_t)N + i) * Cm + k], dqj = xm[((size_t)N + j) * Cm + k];
                T dpi[3], dpj[3];
                for (int m = 0; m < 3; ++m) {
                    dpi[m] = vs[(((size_t)N + i) * 3 + m) * Cv + k];
                    dpj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + k];
                }
                const T da = dpi[0] * u[0] + dpi[1] * u[1] + dpi[2] * u[2] + pi[0] * du[0] + pi[1] * du[1] + pi[2] * du[2];
                const T db = dpj[0] * u[0] + dpj[1] * u[1] + dpj[2] * u[2] + pj[0] * du[0] + pj[1] * du[1] + pj[2] * du[2];
                const T dd = dpi[0] * pj[0] + dpi[1] * pj[1] + dpi[2] * pj[2] + pi[0] * dpj[0] + pi[1] * dpj[1] + pi[2] * dpj[2];
                qb[k] += dwe * (dfsd * b + fsd * db);
                dqb[k] += dwe * dq_sd;
                const T dc_u = -(dfsd * qj + fsd * dqj) + (dfdd2 * b + fdd2 * db);
                for (int m = 0; m < 3; ++m) {
                    const T dp_m = c_u * u[m] + fdd1 * pj[m];
                    const T ddp_m = dc_u * u[m] + c_u * du[m] + dfdd1 * pj[m] + fdd1 * dpj[m];
                    pb[m][k] += dwe * ddp_m;
                    dpb[m][k] += dwe * dp_m;
                }
                const T t_sd = qi * b - qj * a, dt_sd = dqi * b + qi * db - dqj * a - qj * da;
                const T t_dd2 = a * b, dt_dd2 = da * b + a * db;
                for (int n = 0; n < nb2; ++n) {
                    const int nk = n * Cv + k;
                    const T ph = phi[n], dph = dphi[n] * dr;
                    atomicAdd(sgWsd + off_v + nk, wi_e * ph * t_sd + dwi_e * (dph * t_sd + ph * dt_sd));
                    atomicAdd(sgWdd1 + off_v + nk, wi_e * ph * d + dwi_e * (dph * d + ph * dd));
                    atomicAdd(sgWdd2 + off_v + nk, wi_e * ph * t_dd2 + dwi_e * (dph * t_dd2 + ph * dt_dd2));
                }
            }
        }
    }
    for (int c = 0; c < Cm; ++c) {
        xmb[(size_t)i * Cm + c] = qb[c];
        if (dual) xmb[((size_t)N + i) * Cm + c] = dqb[c];
    }
    for (int m = 0; m < 3; ++m)
        for (int k = 0; k < Cv; ++k) {
            vsb[((size_t)i * 3 + m) * Cv + k] = pb[m][k];
            if (dual) vsb[(((size_t)N + i) * 3 + m) * Cv + k] = dpb[m][k];
        }
    }
    if (dual) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < nss; idx += blockDim.x) {
            T s = (T)0;
            for (int b = 0; b < nst_s; ++b) s += sgWss[b * nss + idx];
            atomicAdd(gWss + idx, s);
        }
        for (int idx = threadIdx.x; idx < nvv; idx += blockDim.x) {
            T s1 = (T)0, s2 = (T)0, s3 = (T)0;
            for (int b = 0; b < nst_v; ++b) { s1 += sgWsd[b * nvv + idx]; s2 += sgWdd1[b * nvv + idx]; s3 += sgWdd2[b * nvv + idx]; }
            atomicAdd(gWsd + idx, s1);
            atomicAdd(gWdd1 + idx, s2);
            atomicAdd(gWdd2 + idx, s3);
        }
    }
}

// ============================================================================== B2-Q: Single-Pass Nonlinear Species-Pair Multipole 2-Hop
__device__ __host__ __forceinline__ int b2q_spair(int a, int b, int S) {
    if (a > b) { int t = a; a = b; b = t; }
    return a * S - (a * (a - 1)) / 2 + (b - a);
}

template <typename T>
__device__ __forceinline__ void b2q_silu(T z, T& s, T& ds, T& d2s) {
    const T sig = (T)1 / ((T)1 + texp(-z));
    const T os = (T)1 - sig;
    s = z * sig;
    ds = sig * ((T)1 + z * os);
    d2s = sig * os * ((T)2 + z * ((T)1 - (T)2 * sig));
}

template <typename T>
__global__ void k_b2q_fwd(int N, Dims D, T rc, T warp, T scale, const int* __restrict__ zsp, const int* __restrict__ row,
                          const int* __restrict__ snd, const T* __restrict__ vec, const T* __restrict__ xm, const T* __restrict__ vs,
                          const T* __restrict__ W0, const T* __restrict__ Wsa, const T* __restrict__ Wss,
                          const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                          const T* __restrict__ Up, const T* __restrict__ Vp, int tangent, const T* __restrict__ v,
                          const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ Eml) {
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2, S = D.S;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cm) return;
    const int i = (int)(t / Cm), c = (int)(t % Cm);
    const int zi = zsp[i];
    const T* ep = tangent ? (eps + 9 * afr[i]) : nullptr;
    const T qi = xm[(size_t)i * Cm + c], dqi = tangent ? xm[((size_t)N + i) * Cm + c] : (T)0;
    T pi[3] = {}, dpi[3] = {};
    if (c < Cv) {
        for (int m = 0; m < 3; ++m) {
            pi[m] = vs[((size_t)i * 3 + m) * Cv + c];
            if (tangent) dpi[m] = vs[(((size_t)N + i) * 3 + m) * Cv + c];
        }
    }
    T e_acc = (T)0;
    const int e0_q2 = row[i], e1_q2 = row_end_rc<T>(e0_q2, row[i + 1], vec, rc);
    for (int e = e0_q2; e < e1_q2; ++e) {
        const int j = snd[e];
        const int sp = b2q_spair(zi, zsp[j], S);
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb2, phi, dphi);
        T dr = (T)0, du[3] = {};
        if (tangent) {
            T w[3];
            for (int m = 0; m < 3; ++m)
                w[m] = pair_s<T>(e) * (v[3 * j + m] - v[3 * i + m]) + ep[3 * m] * ve[0] + ep[3 * m + 1] * ve[1] + ep[3 * m + 2] * ve[2];
            dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int m = 0; m < 3; ++m) du[m] = (w[m] - dr * u[m]) * ir;
        }
        T f0 = (T)0, df0 = (T)0, fsa = (T)0, dfsa = (T)0, fss = (T)0, dfss = (T)0;
        const int bo_m = sp * nb2 * Cm + c;
        for (int n = 0; n < nb2; ++n) {
            const int o = bo_m + n * Cm;
            const T ph = phi[n], dph = tangent ? (dphi[n] * dr) : (T)0;
            f0 += W0[o] * ph; fsa += Wsa[o] * ph; fss += Wss[o] * ph;
            if (tangent) { df0 += W0[o] * dph; dfsa += Wsa[o] * dph; dfss += Wss[o] * dph; }
        }
        const T qj = xm[(size_t)j * Cm + c];
        T z = f0 + fsa * (qi + qj) + fss * qi * qj;
        T dz = (T)0;
        if (tangent) {
            const T dqj = xm[((size_t)N + j) * Cm + c];
            dz = df0 + dfsa * (qi + qj) + fsa * (dqi + dqj) + dfss * qi * qj + fss * (dqi * qj + qi * dqj);
        }
        if (c < Cv) {
            T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
            const int bo_v = sp * nb2 * Cv + c;
            for (int n = 0; n < nb2; ++n) {
                const int o = bo_v + n * Cv;
                const T ph = phi[n], dph = tangent ? (dphi[n] * dr) : (T)0;
                fsd += Wsd[o] * ph; fdd1 += Wdd1[o] * ph; fdd2 += Wdd2[o] * ph;
                if (tangent) { dfsd += Wsd[o] * dph; dfdd1 += Wdd1[o] * dph; dfdd2 += Wdd2[o] * dph; }
            }
            T pj[3];
            for (int m = 0; m < 3; ++m) pj[m] = vs[((size_t)j * 3 + m) * Cv + c];
            const T a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
            const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
            const T d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            z += fsd * (qi * b - qj * a) + fdd1 * d + fdd2 * a * b;
            if (tangent) {
                const T dqj = xm[((size_t)N + j) * Cm + c];
                T dpj[3];
                for (int m = 0; m < 3; ++m) dpj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + c];
                const T da = dpi[0] * u[0] + dpi[1] * u[1] + dpi[2] * u[2] + pi[0] * du[0] + pi[1] * du[1] + pi[2] * du[2];
                const T db = dpj[0] * u[0] + dpj[1] * u[1] + dpj[2] * u[2] + pj[0] * du[0] + pj[1] * du[1] + pj[2] * du[2];
                const T dd = dpi[0] * pj[0] + dpi[1] * pj[1] + dpi[2] * pj[2] + pi[0] * dpj[0] + pi[1] * dpj[1] + pi[2] * dpj[2];
                dz += dfsd * (qi * b - qj * a) + fsd * (dqi * b + qi * db - dqj * a - qj * da)
                    + dfdd1 * d + fdd1 * dd + dfdd2 * a * b + fdd2 * (da * b + a * db);
            }
        }
        T sz, dsz, d2sz;
        b2q_silu<T>(z, sz, dsz, d2sz);
        const T up = Up[sp * Cm + c], vp = Vp[sp * Cm + c];
        if (!tangent) e_acc += up * sz + vp * z;
        else e_acc += (up * dsz + vp) * dz;
    }
    atomicAdd(Eml + (size_t)(tangent ? N : 0) + i, (T)0.5 * scale * e_acc);
}

template <typename T>
__global__ void k_edge_force_b2q(int E, Dims D, T rc, T warp, T scale, const int* __restrict__ zsp, const int* __restrict__ rcv,
                                 const int* __restrict__ snd, const T* __restrict__ vec, const T* __restrict__ bsw,
                                 const T* __restrict__ xm, const T* __restrict__ vs,
                                 const T* __restrict__ W0, const T* __restrict__ Wsa, const T* __restrict__ Wss,
                                 const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                                 const T* __restrict__ Up, const T* __restrict__ Vp, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2, S = D.S;
    const int i = rcv[e], j = snd[e];
    const int sp = b2q_spair(zsp[i], zsp[j], S);
    const T* ve = vec + 3 * e;
    const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
    const T ir = (T)1 / r;
    const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
    T phi[kMaxNB], dphi[kMaxNB];
    radial<T>(r, rc, warp, nb2, phi, dphi);
    T s_rad = (T)0, gu[3] = {};
    for (int c = 0; c < Cm; ++c) {
        T f0 = (T)0, df0 = (T)0, fsa = (T)0, dfsa = (T)0, fss = (T)0, dfss = (T)0;
        const int bo_m = sp * nb2 * Cm + c;
        for (int n = 0; n < nb2; ++n) {
            const int o = bo_m + n * Cm;
            const T ph = phi[n], dph = dphi[n];
            f0 += W0[o] * ph; df0 += W0[o] * dph;
            fsa += Wsa[o] * ph; dfsa += Wsa[o] * dph;
            fss += Wss[o] * ph; dfss += Wss[o] * dph;
        }
        const T qi = xm[(size_t)i * Cm + c], qj = xm[(size_t)j * Cm + c];
        T z = f0 + fsa * (qi + qj) + fss * qi * qj;
        T dz_dr = df0 + dfsa * (qi + qj) + dfss * qi * qj;
        T dz_du[3] = {};
        if (c < Cv) {
            T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
            const int bo_v = sp * nb2 * Cv + c;
            for (int n = 0; n < nb2; ++n) {
                const int o = bo_v + n * Cv;
                const T ph = phi[n], dph = dphi[n];
                fsd += Wsd[o] * ph; dfsd += Wsd[o] * dph;
                fdd1 += Wdd1[o] * ph; dfdd1 += Wdd1[o] * dph;
                fdd2 += Wdd2[o] * ph; dfdd2 += Wdd2[o] * dph;
            }
            T pi[3], pj[3];
            for (int m = 0; m < 3; ++m) {
                pi[m] = vs[((size_t)i * 3 + m) * Cv + c];
                pj[m] = vs[((size_t)j * 3 + m) * Cv + c];
            }
            const T a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
            const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
            const T d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            z += fsd * (qi * b - qj * a) + fdd1 * d + fdd2 * a * b;
            dz_dr += dfsd * (qi * b - qj * a) + dfdd1 * d + dfdd2 * a * b;
            for (int m = 0; m < 3; ++m) dz_du[m] = fsd * (qi * pj[m] - qj * pi[m]) + fdd2 * (b * pi[m] + a * pj[m]);
        }
        T sz, dsz, d2sz;
        b2q_silu<T>(z, sz, dsz, d2sz);
        const T psi = Up[sp * Cm + c] * dsz + Vp[sp * Cm + c];
        s_rad += psi * dz_dr;
        if (c < Cv) for (int m = 0; m < 3; ++m) gu[m] += psi * dz_du[m];
    }
    const T gu_u = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
    const T wt = (T)0.5 * scale * bsw[i];
    for (int m = 0; m < 3; ++m) g[3 * e + m] += wt * (s_rad * u[m] + ir * (gu[m] - gu_u * u[m]));
}

template <typename T>
__global__ void k_b2q_bwd(int N, Dims D, T rc, T warp, T scale, const int* __restrict__ zsp, const int* __restrict__ row,
                          const int* __restrict__ snd, const T* __restrict__ vec, const T* __restrict__ xm, const T* __restrict__ vs,
                          const T* __restrict__ W0, const T* __restrict__ Wsa, const T* __restrict__ Wss,
                          const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                          const T* __restrict__ Up, const T* __restrict__ Vp, const T* __restrict__ al, const T* __restrict__ be,
                          int dual, const T* __restrict__ v, const T* __restrict__ eps, const int* __restrict__ afr,
                          T* __restrict__ xmb, T* __restrict__ vsb,
                          T* __restrict__ gW0, T* __restrict__ gWsa, T* __restrict__ gWss,
                          T* __restrict__ gWsd, T* __restrict__ gWdd1, T* __restrict__ gWdd2,
                          T* __restrict__ gUp, T* __restrict__ gVp) {
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2, S = D.S;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cm) return;
    const int i = (int)(t / Cm), c = (int)(t % Cm);
    const int zi = zsp[i];
    const T* ep = dual ? (eps + 9 * afr[i]) : nullptr;
    const T ali = al[i], bei = dual ? be[i] : (T)0;
    const T wi_e = (T)0.5 * scale * ali, dwi_e = (T)0.5 * scale * bei;
    const T qi = xm[(size_t)i * Cm + c], dqi = dual ? xm[((size_t)N + i) * Cm + c] : (T)0;
    T pi[3] = {}, dpi[3] = {};
    if (c < Cv) {
        for (int m = 0; m < 3; ++m) {
            pi[m] = vs[((size_t)i * 3 + m) * Cv + c];
            if (dual) dpi[m] = vs[(((size_t)N + i) * 3 + m) * Cv + c];
        }
    }
    T qb = (T)0, dqb = (T)0, pb[3] = {}, dpb[3] = {};
    const int e0_qb = row[i], e1_qb = row_end_rc<T>(e0_qb, row[i + 1], vec, rc);
    for (int e = e0_qb; e < e1_qb; ++e) {
        const int j = snd[e];
        const int sp = b2q_spair(zi, zsp[j], S);
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb2, phi, dphi);
        T dr = (T)0, du[3] = {};
        if (dual) {
            T w[3];
            for (int m = 0; m < 3; ++m)
                w[m] = pair_s<T>(e) * (v[3 * j + m] - v[3 * i + m]) + ep[3 * m] * ve[0] + ep[3 * m + 1] * ve[1] + ep[3 * m + 2] * ve[2];
            dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int m = 0; m < 3; ++m) du[m] = (w[m] - dr * u[m]) * ir;
        }
        const T we = (T)0.5 * scale * (ali + al[j]);
        const T dwe = dual ? (T)0.5 * scale * (bei + be[j]) : (T)0;
        T f0 = (T)0, df0 = (T)0, fsa = (T)0, dfsa = (T)0, fss = (T)0, dfss = (T)0;
        const int bo_m = sp * nb2 * Cm + c;
        for (int n = 0; n < nb2; ++n) {
            const int o = bo_m + n * Cm;
            const T ph = phi[n], dph = dual ? (dphi[n] * dr) : (T)0;
            f0 += W0[o] * ph; fsa += Wsa[o] * ph; fss += Wss[o] * ph;
            if (dual) { df0 += W0[o] * dph; dfsa += Wsa[o] * dph; dfss += Wss[o] * dph; }
        }
        const T qj = xm[(size_t)j * Cm + c], dqj = dual ? xm[((size_t)N + j) * Cm + c] : (T)0;
        T z = f0 + fsa * (qi + qj) + fss * qi * qj;
        T dz = dual ? (df0 + dfsa * (qi + qj) + fsa * (dqi + dqj) + dfss * qi * qj + fss * (dqi * qj + qi * dqj)) : (T)0;
        T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
        T pj[3] = {}, dpj[3] = {}, a = (T)0, b = (T)0, d = (T)0, da = (T)0, db = (T)0, dd = (T)0;
        if (c < Cv) {
            const int bo_v = sp * nb2 * Cv + c;
            for (int n = 0; n < nb2; ++n) {
                const int o = bo_v + n * Cv;
                const T ph = phi[n], dph = dual ? (dphi[n] * dr) : (T)0;
                fsd += Wsd[o] * ph; fdd1 += Wdd1[o] * ph; fdd2 += Wdd2[o] * ph;
                if (dual) { dfsd += Wsd[o] * dph; dfdd1 += Wdd1[o] * dph; dfdd2 += Wdd2[o] * dph; }
            }
            for (int m = 0; m < 3; ++m) {
                pj[m] = vs[((size_t)j * 3 + m) * Cv + c];
                if (dual) dpj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + c];
            }
            a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
            b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
            d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            z += fsd * (qi * b - qj * a) + fdd1 * d + fdd2 * a * b;
            if (dual) {
                da = dpi[0] * u[0] + dpi[1] * u[1] + dpi[2] * u[2] + pi[0] * du[0] + pi[1] * du[1] + pi[2] * du[2];
                db = dpj[0] * u[0] + dpj[1] * u[1] + dpj[2] * u[2] + pj[0] * du[0] + pj[1] * du[1] + pj[2] * du[2];
                dd = dpi[0] * pj[0] + dpi[1] * pj[1] + dpi[2] * pj[2] + pi[0] * dpj[0] + pi[1] * dpj[1] + pi[2] * dpj[2];
                dz += dfsd * (qi * b - qj * a) + fsd * (dqi * b + qi * db - dqj * a - qj * da)
                    + dfdd1 * d + fdd1 * dd + dfdd2 * a * b + fdd2 * (da * b + a * db);
            }
        }
        T sz, dsz, d2sz;
        b2q_silu<T>(z, sz, dsz, d2sz);
        const T up = Up[sp * Cm + c], vp = Vp[sp * Cm + c];
        const T psi = up * dsz + vp;
        const T dpsi = dual ? (up * d2sz * dz) : (T)0;
        const T alp = we * psi + dwe * dpsi;
        const T bet = dwe * psi;
        const T dz_dqi = fsa + fss * qj + (c < Cv ? fsd * b : (T)0);
        qb += alp * dz_dqi;
        if (dual) {
            const T d_dz_dqi = dfsa + dfss * qj + fss * dqj + (c < Cv ? (dfsd * b + fsd * db) : (T)0);
            qb += bet * d_dz_dqi;
            dqb += bet * dz_dqi;
        }
        if (c < Cv) {
            const T c_u = -fsd * qj + fdd2 * b;
            const T dc_u = dual ? (-(dfsd * qj + fsd * dqj) + (dfdd2 * b + fdd2 * db)) : (T)0;
            for (int m = 0; m < 3; ++m) {
                const T dz_dpi = c_u * u[m] + fdd1 * pj[m];
                pb[m] += alp * dz_dpi;
                if (dual) {
                    const T d_dz_dpi = dc_u * u[m] + c_u * du[m] + dfdd1 * pj[m] + fdd1 * dpj[m];
                    pb[m] += bet * d_dz_dpi;
                    dpb[m] += bet * dz_dpi;
                }
            }
        }
        if (dual) {
            const T gam = wi_e * psi + dwi_e * dpsi;
            const T del = dwi_e * psi;
            atomicAdd(gUp + sp * Cm + c, wi_e * sz + dwi_e * dsz * dz);
            atomicAdd(gVp + sp * Cm + c, wi_e * z + dwi_e * dz);
            const T t_sa = qi + qj, dt_sa = dqi + dqj;
            const T t_ss = qi * qj, dt_ss = dqi * qj + qi * dqj;
            for (int n = 0; n < nb2; ++n) {
                const int o = bo_m + n * Cm;
                const T ph = phi[n], dph = dphi[n] * dr;
                atomicAdd(gW0 + o, gam * ph + del * dph);
                atomicAdd(gWsa + o, gam * ph * t_sa + del * (dph * t_sa + ph * dt_sa));
                atomicAdd(gWss + o, gam * ph * t_ss + del * (dph * t_ss + ph * dt_ss));
            }
            if (c < Cv) {
                const int bo_v = sp * nb2 * Cv + c;
                const T t_sd = qi * b - qj * a, dt_sd = dqi * b + qi * db - dqj * a - qj * da;
                const T t_dd2 = a * b, dt_dd2 = da * b + a * db;
                for (int n = 0; n < nb2; ++n) {
                    const int o = bo_v + n * Cv;
                    const T ph = phi[n], dph = dphi[n] * dr;
                    atomicAdd(gWsd + o, gam * ph * t_sd + del * (dph * t_sd + ph * dt_sd));
                    atomicAdd(gWdd1 + o, gam * ph * d + del * (dph * d + ph * dd));
                    atomicAdd(gWdd2 + o, gam * ph * t_dd2 + del * (dph * t_dd2 + ph * dt_dd2));
                }
            }
        }
    }
    xmb[(size_t)i * Cm + c] = qb;
    if (dual) xmb[((size_t)N + i) * Cm + c] = dqb;
    if (c < Cv) {
        for (int m = 0; m < 3; ++m) {
            vsb[((size_t)i * 3 + m) * Cv + c] = pb[m];
            if (dual) vsb[(((size_t)N + i) * 3 + m) * Cv + c] = dpb[m];
        }
    }
}

// ============================================================================== B2-R: Schur-Polar / QMP-2H Induced-Field 2-Hop
// Symmetric multipole fields accumulated at atom i over j in N_rc2(i) (optional pair-species radials --b2r-sp 1):
//   phi_i[c] = sum_j (f_ss(r) q_j[c] + [c<Cv] f_sd(r) (p_j[c] . u_ij) + [c<Cq] f_sq(r) (Q_j[c] : s2(u_ij)))
//   E_i[k]   = sum_j (-f_sd(r) q_j[k] u_ij + f_dd1(r) p_j[k] + f_dd2(r) (p_j[k] . u_ij) u_ij)
//   T_i[k]   = sum_j ((f_sq(r) q_j[k] + f_qq2(r) (Q_j[k] : s2(u_ij))) s2(u_ij) + f_qq1(r) Q_j[k])
// Readout:
//   H2 == 0 (Pure Zero-MLP Schur-Polar): E2_i = scale * [0.5*(q_i.phi_i + p_i.E_i + Q_i:T_i)
//             + sum_{a<=b} c_ab B^s_ab phi_a phi_b + sum_{a<=b} c_ab B^v_ab (E_a.E_b) + sum_{a,b} B^pv_ab (p_a.E_b)
//             + [b2r_x] sum_c 0.1*B^lin_c phi_c + [Cq] (sum_{a<=b} c_ab B^q_ab (T_a:T_b) + sum_{a,b} 0.1*B^qt_ab (Q_a:T_b))]
//   H2 >  0 (QMP-2H Field-MLP): mvec_i = [phi_c, q_c*phi_c, p_a.E_b, E_a.E_b,
//             [b2r_x: phi_a*phi_b (a<=b), q_a*phi_b (a!=b)], [Cq: Q_a:T_b, T_a:T_b (a<=b)]] -> concat with Hh -> W3/SiLU/u2.
__host__ __device__ __forceinline__ int b2r_sp_cnt(int b2r_sp, int S) {
    return (b2r_sp == 2) ? (S * S) : ((b2r_sp == 1) ? (S * (S + 1) / 2) : 1);
}
__device__ __forceinline__ int b2r_pair(int b2r_sp, int zi, int zj, int S) {
    if (b2r_sp == 2) return zi * S + zj;
    if (b2r_sp == 1) return l0_pair(zi < zj ? zi : zj, zi < zj ? zj : zi, S);
    return 0;
}
__host__ __device__ __forceinline__ int b2r_ct(int Cm, int Cv, int Cq, int b2r_efg = 0) {
    return (Cq > 0) ? Cq : (b2r_efg == 2 ? Cm : (b2r_efg == 1 ? Cv : 0));
}
__host__ __device__ __forceinline__ int b2r_t3_cnt(int Cm, int Cv, int Cq, int b2r_dq, int l2_rv, int l2_rq, int b2r_efg, int b2r_t3) {
    if (b2r_t3 <= 0) return 0;
    const int rq = (l2_rq > 0) ? l2_rq : Cq;
    const int Ct = b2r_ct(Cm, Cv, Cq, b2r_efg);
    const bool ext_rx = !(l2_rv == 0 && l2_rq == 0 && !b2r_efg);
    const int ee_t = (ext_rx && Cq > 0 && b2r_dq > 0 && Cv > 0 && b2r_efg == 0) ? (Cv * Ct) : 0;
    const int cub = (Ct > 0) ? (Ct + (Ct >= 2 ? 2 : 0) + 2 * rq * Ct) : 0;
    return ee_t + cub;
}
__host__ __device__ __forceinline__ int b2r_npol(int Cm, int Cv, int Cq = 0, int b2r_x = 0, int b2r_dq = 0, int l2_rv = 0, int l2_rq = 0, int b2r_efg = 0, int b2r_t3 = 0) {
    const int rv = (l2_rv > 0) ? l2_rv : Cv;
    const int rq = (l2_rq > 0) ? l2_rq : Cq;
    const int Ct = b2r_ct(Cm, Cv, Cq, b2r_efg);
    int tri = 0;
    if (l2_rv == 0 && l2_rq == 0 && !b2r_efg) {
        tri = (b2r_dq && Cv > 0 && Cq > 0) ? (4 * Cv * Cq) : 0;
    } else if (Cv > 0 && ((b2r_dq && Cq > 0) || (Cq == 0 && (rq > 0 || Ct > 0)))) {
        const bool has_T = (b2r_dq && Cq > 0) || (Cq == 0 && Ct > 0);
        tri = Cv * rq + (has_T ? (rv * Ct + rv * Cv * Ct) : 0) + rv * Cv * rq + (b2r_efg > 0 ? (Cv * Ct) : 0);
    }
    tri += b2r_t3_cnt(Cm, Cv, Cq, b2r_dq, l2_rv, l2_rq, b2r_efg, b2r_t3);
    return Cm * (Cm + 1) / 2 + Cv * (Cv + 1) / 2 + rv * Cv + (b2r_x ? Cm : 0) + Ct * (Ct + 1) / 2 + rq * Ct + tri;
}
__host__ __device__ __forceinline__ int b2r_d2f(int Cm, int Cv, int Cq = 0, int b2r_x = 0, int b2r_dq = 0, int l2_rv = 0, int l2_rq = 0, int b2r_efg = 0, int b2r_t3 = 0) {
    const int rv = (l2_rv > 0) ? l2_rv : Cv;
    const int rq = (l2_rq > 0) ? l2_rq : Cq;
    const int Ct = b2r_ct(Cm, Cv, Cq, b2r_efg);
    int tri = 0;
    if (l2_rv == 0 && l2_rq == 0 && !b2r_efg) {
        tri = (b2r_dq && Cv > 0 && Cq > 0) ? (4 * Cv * Cq) : 0;
    } else if (Cv > 0 && ((b2r_dq && Cq > 0) || (Cq == 0 && (rq > 0 || Ct > 0)))) {
        const bool has_T = (b2r_dq && Cq > 0) || (Cq == 0 && Ct > 0);
        tri = Cv * rq + (has_T ? (rv * Ct + rv * Cv * Ct) : 0) + rv * Cv * rq + (b2r_efg > 0 ? (Cv * Ct) : 0);
    }
    tri += b2r_t3_cnt(Cm, Cv, Cq, b2r_dq, l2_rv, l2_rq, b2r_efg, b2r_t3);
    return 2 * Cm + rv * Cv + Cv * (Cv + 1) / 2 + (b2r_x ? (Cm * (Cm + 1) / 2 + Cm * (Cm - 1)) : 0) + rq * Ct + Ct * (Ct + 1) / 2 + tri;
}
template <typename T>
__host__ __device__ __forceinline__ size_t b2r_bwd_smem_cfg(const Dims& D, int& nst_s, int& nst_v, int& nst_q, int& nst_dq) {
    const int Sp = b2r_sp_cnt(D.b2r_sp, D.S);
    const int Ct = b2r_ct(D.Cm, D.Cv, D.Cq, D.b2r_efg);
    const int Cdq = (D.b2r_dq && D.Cv > 0 && D.Cq > 0) ? (D.Cv < D.Cq ? D.Cv : D.Cq) : ((D.Cq == 0 && D.b2r_efg > 0 && D.Cv > 0) ? D.Cv : 0);
    const int nss = Sp * D.nb2 * D.Cm, nvv = Sp * D.nb2 * D.Cv, nsq = Sp * D.nb2 * Ct, nqq = Sp * D.nb2 * D.Cq, ndq = Sp * D.nb2 * Cdq;
    const int tot1 = nss + 3 * nvv + nsq + 2 * nqq + 2 * ndq;
    const int cap = (int)(24576 / sizeof(T));
    int nst = 0;
    if (tot1 > 0 && tot1 <= cap) {
        nst = 1;
        while (nst < 8 && (nst * 2) * tot1 <= cap) nst *= 2;
    }
    nst_s = nss > 0 ? nst : 0;
    nst_v = nvv > 0 ? nst : 0;
    nst_q = nsq > 0 ? nst : 0;
    nst_dq = ndq > 0 ? nst : 0;
    return (size_t)nst * (size_t)tot1 * sizeof(T);
}

// Polarized traceless symmetric l=2 bilinear form in exact eval_s2 Racah normalization:
//   eval_s2_ab(u, u) == eval_s2(u), and a . eval_half_M(Q, b) == Q : eval_s2_ab(a, b).
template <typename T>
__device__ __forceinline__ void eval_s2_ab(const T a[3], const T b[3], T out[5]) {
    const T H3 = (T)0.8660254037844386467637;  // sqrt(3)/2
    out[0] = H3 * (a[0] * b[2] + a[2] * b[0]);
    out[1] = H3 * (a[0] * b[1] + a[1] * b[0]);
    out[2] = a[1] * b[1] - (T)0.5 * (a[0] * b[0] + a[2] * b[2]);
    out[3] = H3 * (a[1] * b[2] + a[2] * b[1]);
    out[4] = H3 * (a[2] * b[2] - a[0] * b[0]);
}
template <typename T>
__device__ __forceinline__ void eval_half_M(const T Q[5], const T a[3], T out[3]) {
    const T H3 = (T)0.8660254037844386467637;  // sqrt(3)/2
    out[0] = H3 * (Q[0] * a[2] + Q[1] * a[1] - Q[4] * a[0]) - (T)0.5 * Q[2] * a[0];
    out[1] = H3 * (Q[1] * a[0] + Q[3] * a[2]) + Q[2] * a[1];
    out[2] = H3 * (Q[0] * a[0] + Q[3] * a[1] + Q[4] * a[2]) - (T)0.5 * Q[2] * a[2];
}
template <typename T>
__device__ __forceinline__ T eval_t3_val(const T A[5], const T B[5], const T C[5]) {
    T MA[9], MB[9], MC[9], AB[9];
    l2mat<T>(A, 1, MA); l2mat<T>(B, 1, MB); l2mat<T>(C, 1, MC);
    mm3<T>(MA, MB, AB);
    return tr3<T>(AB, MC);
}
template <typename T>
__device__ __forceinline__ T eval_t3_tan(const T A[5], const T dA[5], const T B[5], const T dB[5], const T C[5], const T dC[5]) {
    T MA[9], MB[9], MC[9], dMA[9], dMB[9], dMC[9], X[9];
    l2mat<T>(A, 1, MA); l2mat<T>(B, 1, MB); l2mat<T>(C, 1, MC);
    l2mat<T>(dA, 1, dMA); l2mat<T>(dB, 1, dMB); l2mat<T>(dC, 1, dMC);
    T s = (T)0;
    mm3<T>(dMA, MB, X); s += tr3<T>(X, MC);
    mm3<T>(MA, dMB, X); s += tr3<T>(X, MC);
    mm3<T>(MA, MB, X);  s += tr3<T>(X, dMC);
    return s;
}
template <typename T>
__device__ __forceinline__ void eval_t3_adj(const T X[5], const T Y[5], T out[5]) {
    T MX[9], MY[9], XY[9];
    l2mat<T>(X, 1, MX); l2mat<T>(Y, 1, MY);
    mm3<T>(MX, MY, XY);
    l2adj<T>(XY, out);
}

template <typename T>
__device__ __forceinline__ void b2r_qk_gate(T s, T& g, T& gp, T& gpp) {
    if (s >= (T)0) {
        const T e = texp(-s);
        g = (T)2 / ((T)1 + e);
    } else {
        const T e = texp(s);
        g = (T)2 * e / ((T)1 + e);
    }
    gp = g * ((T)1 - (T)0.5 * g);
    gpp = gp * ((T)1 - g);
}

template <typename T>
__device__ __forceinline__ void b2r_band_taper(T r, T rband, T bw, T& wb, T& dwb) {
    const T r0 = rband - bw;
    if (r <= r0) { wb = (T)1; dwb = (T)0; return; }
    if (r >= rband) { wb = (T)0; dwb = (T)0; return; }
    const T t = (r - r0) / bw;
    const T u = (T)1 - t;
    const T t2 = t * t;
    wb = (T)1 - t2 * t * ((T)10 - (T)15 * t + (T)6 * t2);
    dwb = -(T)30 * t2 * u * u / bw;
}

template <typename T>
__global__ void k_b2r_field_fwd(int N, Dims D, T rc2, T warp, const int* __restrict__ zsp, const int* __restrict__ row,
                                const int* __restrict__ snd, const T* __restrict__ vec, const T* __restrict__ xm,
                                const T* __restrict__ vs, const T* __restrict__ qs,
                                const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1,
                                const T* __restrict__ Wdd2, const T* __restrict__ Wsq, const T* __restrict__ Wqq1,
                                const T* __restrict__ Wqq2, const T* __restrict__ Wdq1, const T* __restrict__ Wdq2,
                                const T* __restrict__ rQ, const T* __restrict__ rK,
                                int tangent, const T* __restrict__ v,
                                const T* __restrict__ eps, const int* __restrict__ afr,
                                T* __restrict__ rphi, T* __restrict__ rE, T* __restrict__ rT) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, Cq = D.Cq, nb2 = D.nb2, Dk = D.qk_dim, QK = Cm * Dk;
    const int Ct = b2r_ct(Cm, Cv, Cq, D.b2r_efg);
    const int Cdq = (D.b2r_dq && Cv > 0 && Cq > 0) ? (Cv < Cq ? Cv : Cq) : ((Cq == 0 && D.b2r_efg > 0 && Cv > 0) ? Cv : 0);
    const int zi = D.b2r_sp ? zsp[i] : 0;
    const T inv_sd = Dk > 0 ? ((T)1 / tsqrt((T)Dk)) : (T)0;
    const T* ep = tangent ? (eps + 9 * afr[i]) : nullptr;
    T ph_acc[32] = {};
    T E_acc[3][16] = {};
    T T_acc[5][8] = {};
    const int e0_r2 = row[i], e1_r2 = row_end_rc<T>(e0_r2, row[i + 1], vec, rc2);
    for (int e = e0_r2; e < e1_r2; ++e) {
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        if (r >= rc2) continue;
        const int j = snd[e];
        const int p_idx = b2r_pair(D.b2r_sp, zi, zsp[j], D.S);
        const int p_off = p_idx * nb2;
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc2, warp, nb2, phi, dphi);
        const bool band_on = (D.b2r_rband > 0.0);
        T phi_b[kMaxNB], dphi_b[kMaxNB];
        if (band_on) {
            T wb, dwb;
            b2r_band_taper<T>(r, (T)D.b2r_rband, (T)D.b2r_band_w, wb, dwb);
            for (int n = 0; n < nb2; ++n) {
                phi_b[n] = wb * phi[n];
                dphi_b[n] = wb * dphi[n] + dwb * phi[n];
            }
        }
        const int z_snd = zsp[j];
        const bool qf = band_on && (((D.b2r_far_qmask >> z_snd) & 1) != 0);
        T dr = (T)0, du[3] = {}, w[3] = {};
        if (tangent) {
            for (int m = 0; m < 3; ++m)
                w[m] = pair_s<T>(e) * (v[3 * j + m] - v[3 * i + m]) + ep[3 * m] * ve[0] + ep[3 * m + 1] * ve[1] + ep[3 * m + 2] * ve[2];
            dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int m = 0; m < 3; ++m) du[m] = (w[m] - dr * u[m]) * ir;
        }
        T s2[5], gs2[5][3], ds2[5] = {};
        if (Ct > 0) {
            eval_s2<T>(u, r, false, tangent != 0, s2, gs2);
            if (tangent) {
                for (int m = 0; m < 5; ++m) ds2[m] = gs2[m][0] * w[0] + gs2[m][1] * w[1] + gs2[m][2] * w[2];
            }
        }
        for (int c = 0; c < Cm; ++c) {
            T g = (T)1, dg = (T)0;
            if (Dk > 0) {
                const T* qi0 = rQ + (size_t)i * QK + c * Dk;
                const T* kj0 = rK + (size_t)j * QK + c * Dk;
                T s = (T)0;
                for (int d = 0; d < Dk; ++d) s += qi0[d] * kj0[d];
                T gp, gpp;
                b2r_qk_gate<T>(s * inv_sd, g, gp, gpp);
                if (tangent) {
                    const T* qi1 = rQ + ((size_t)N + i) * QK + c * Dk;
                    const T* kj1 = rK + ((size_t)N + j) * QK + c * Dk;
                    T ds = (T)0;
                    for (int d = 0; d < Dk; ++d) ds += qi1[d] * kj0[d] + qi0[d] * kj1[d];
                    dg = gp * (ds * inv_sd);
                }
            }
            const bool tap_s = qf || (band_on && D.b2r_far_cm >= 0 && c >= D.b2r_far_cm);
            const T* __restrict__ ph_s = tap_s ? phi_b : phi;
            const T* __restrict__ dph_s = tap_s ? dphi_b : dphi;
            T fss = (T)0, dfss = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const T wv = Wss[(p_off + n) * Cm + c];
                fss += wv * ph_s[n];
                if (tangent) dfss += wv * dph_s[n] * dr;
            }
            const T fss_g = g * fss;
            const T qj = xm[(size_t)j * Cm + c];
            const T dqj = tangent ? xm[((size_t)N + j) * Cm + c] : (T)0;
            if (!tangent) ph_acc[c] += fss_g * qj;
            else ph_acc[c] += (dg * fss + g * dfss) * qj + fss_g * dqj;
            T pj_sv[3] = {}, dpj_sv[3] = {}, b_sv = (T)0, db_sv = (T)0;
            const bool tap_v = qf || (band_on && D.b2r_far_cv >= 0 && c >= D.b2r_far_cv);
            if (c < Cv) {
                const T* __restrict__ ph_v = tap_v ? phi_b : phi;
                const T* __restrict__ dph_v = tap_v ? dphi_b : dphi;
                T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
                for (int n = 0; n < nb2; ++n) {
                    const int nk = (p_off + n) * Cv + c;
                    const T ph = ph_v[n];
                    fsd += Wsd[nk] * ph;
                    fdd1 += Wdd1[nk] * ph;
                    fdd2 += Wdd2[nk] * ph;
                    if (tangent) {
                        const T dph = dph_v[n] * dr;
                        dfsd += Wsd[nk] * dph;
                        dfdd1 += Wdd1[nk] * dph;
                        dfdd2 += Wdd2[nk] * dph;
                    }
                }
                const T fsd_g = g * fsd, fdd1_g = g * fdd1, fdd2_g = g * fdd2;
                for (int m = 0; m < 3; ++m) pj_sv[m] = vs[((size_t)j * 3 + m) * Cv + c];
                b_sv = pj_sv[0] * u[0] + pj_sv[1] * u[1] + pj_sv[2] * u[2];
                if (!tangent) {
                    ph_acc[c] += fsd_g * b_sv;
                    const T cu = -fsd_g * qj + fdd2_g * b_sv;
                    for (int m = 0; m < 3; ++m) E_acc[m][c] += cu * u[m] + fdd1_g * pj_sv[m];
                } else {
                    const T dfsd_g = dg * fsd + g * dfsd;
                    const T dfdd1_g = dg * fdd1 + g * dfdd1;
                    const T dfdd2_g = dg * fdd2 + g * dfdd2;
                    for (int m = 0; m < 3; ++m) dpj_sv[m] = vs[(((size_t)N + j) * 3 + m) * Cv + c];
                    db_sv = dpj_sv[0] * u[0] + dpj_sv[1] * u[1] + dpj_sv[2] * u[2] + pj_sv[0] * du[0] + pj_sv[1] * du[1] + pj_sv[2] * du[2];
                    ph_acc[c] += dfsd_g * b_sv + fsd_g * db_sv;
                    const T cu = -fsd_g * qj + fdd2_g * b_sv;
                    const T dcu = -(dfsd_g * qj + fsd_g * dqj) + (dfdd2_g * b_sv + fdd2_g * db_sv);
                    for (int m = 0; m < 3; ++m)
                        E_acc[m][c] += dcu * u[m] + cu * du[m] + dfdd1_g * pj_sv[m] + fdd1_g * dpj_sv[m];
                }
            }
            T Qj_sv[5] = {}, dQj_sv[5] = {}, bq_sv = (T)0, dbq_sv = (T)0;
            const bool tap_q = qf || (band_on && D.b2r_far_ct >= 0 && c >= D.b2r_far_ct);
            if (c < Ct) {
                const T* __restrict__ ph_q = tap_q ? phi_b : phi;
                const T* __restrict__ dph_q = tap_q ? dphi_b : dphi;
                T fsq = (T)0, dfsq = (T)0, fqq1 = (T)0, dfqq1 = (T)0, fqq2 = (T)0, dfqq2 = (T)0;
                for (int n = 0; n < nb2; ++n) {
                    const int nk = (p_off + n) * Ct + c;
                    const T ph = ph_q[n];
                    fsq += Wsq[nk] * ph;
                    if (Cq > 0) { fqq1 += Wqq1[nk] * ph; fqq2 += Wqq2[nk] * ph; }
                    if (tangent) {
                        const T dph = dph_q[n] * dr;
                        dfsq += Wsq[nk] * dph;
                        if (Cq > 0) { dfqq1 += Wqq1[nk] * dph; dfqq2 += Wqq2[nk] * dph; }
                    }
                }
                const T fsq_g = g * fsq, fqq1_g = g * fqq1, fqq2_g = g * fqq2;
                if (Cq > 0) {
                    for (int m = 0; m < 5; ++m) {
                        Qj_sv[m] = qs[((size_t)j * 5 + m) * Cq + c];
                        bq_sv += Qj_sv[m] * s2[m];
                    }
                }
                if (!tangent) {
                    if (Cq > 0) ph_acc[c] += fsq_g * bq_sv;
                    const T cuq = fsq_g * qj + fqq2_g * bq_sv;
                    for (int m = 0; m < 5; ++m) T_acc[m][c] += cuq * s2[m] + fqq1_g * Qj_sv[m];
                } else {
                    const T dfsq_g = dg * fsq + g * dfsq;
                    const T dfqq1_g = dg * fqq1 + g * dfqq1;
                    const T dfqq2_g = dg * fqq2 + g * dfqq2;
                    if (Cq > 0) {
                        for (int m = 0; m < 5; ++m) {
                            dQj_sv[m] = qs[(((size_t)N + j) * 5 + m) * Cq + c];
                            dbq_sv += dQj_sv[m] * s2[m] + Qj_sv[m] * ds2[m];
                        }
                        ph_acc[c] += dfsq_g * bq_sv + fsq_g * dbq_sv;
                    }
                    const T cuq = fsq_g * qj + fqq2_g * bq_sv;
                    const T dcuq = (dfsq_g * qj + fsq_g * dqj) + (dfqq2_g * bq_sv + fqq2_g * dbq_sv);
                    for (int m = 0; m < 5; ++m)
                        T_acc[m][c] += dcuq * s2[m] + cuq * ds2[m] + dfqq1_g * Qj_sv[m] + fqq1_g * dQj_sv[m];
                }
            }
            if (c < Cdq) {
                const bool tap_dq = tap_v || tap_q;
                const T* __restrict__ ph_dq = tap_dq ? phi_b : phi;
                const T* __restrict__ dph_dq = tap_dq ? dphi_b : dphi;
                T fdq1 = (T)0, dfdq1 = (T)0, fdq2 = (T)0, dfdq2 = (T)0;
                for (int n = 0; n < nb2; ++n) {
                    const int nk = (p_off + n) * Cdq + c;
                    const T ph = ph_dq[n];
                    fdq1 += Wdq1[nk] * ph;
                    fdq2 += Wdq2[nk] * ph;
                    if (tangent) {
                        const T dph = dph_dq[n] * dr;
                        dfdq1 += Wdq1[nk] * dph;
                        dfdq2 += Wdq2[nk] * dph;
                    }
                }
                const T fdq1_g = g * fdq1, fdq2_g = g * fdq2;
                T hq[3] = {}, sp[5];
                if (Cq > 0) eval_half_M<T>(Qj_sv, u, hq);
                eval_s2_ab<T>(pj_sv, u, sp);
                if (!tangent) {
                    if (Cq > 0)
                        for (int m = 0; m < 3; ++m) E_acc[m][c] -= fdq1_g * hq[m] + fdq2_g * bq_sv * u[m];
                    for (int m = 0; m < 5; ++m) T_acc[m][c] += fdq1_g * sp[m] + fdq2_g * b_sv * s2[m];
                } else {
                    const T dfdq1_g = dg * fdq1 + g * dfdq1;
                    const T dfdq2_g = dg * fdq2 + g * dfdq2;
                    T hq_dq[3] = {}, hq_du[3] = {}, sp_dp[5], sp_du[5];
                    if (Cq > 0) {
                        eval_half_M<T>(dQj_sv, u, hq_dq);
                        eval_half_M<T>(Qj_sv, du, hq_du);
                    }
                    eval_s2_ab<T>(dpj_sv, u, sp_dp);
                    eval_s2_ab<T>(pj_sv, du, sp_du);
                    const T d_f2bq = dfdq2_g * bq_sv + fdq2_g * dbq_sv;
                    const T d_f2b  = dfdq2_g * b_sv  + fdq2_g * db_sv;
                    if (Cq > 0)
                        for (int m = 0; m < 3; ++m)
                            E_acc[m][c] -= dfdq1_g * hq[m] + fdq1_g * (hq_dq[m] + hq_du[m]) + d_f2bq * u[m] + fdq2_g * bq_sv * du[m];
                    for (int m = 0; m < 5; ++m)
                        T_acc[m][c] += dfdq1_g * sp[m] + fdq1_g * (sp_dp[m] + sp_du[m]) + d_f2b * s2[m] + fdq2_g * b_sv * ds2[m];
                }
            }
        }
    }
    const size_t ofs = tangent ? (size_t)N : 0;
    for (int c = 0; c < Cm; ++c) rphi[(ofs + i) * Cm + c] = ph_acc[c];
    for (int m = 0; m < 3; ++m)
        for (int k = 0; k < Cv; ++k) rE[((ofs + i) * 3 + m) * Cv + k] = E_acc[m][k];
    for (int m = 0; m < 5; ++m)
        for (int k = 0; k < Ct; ++k) rT[((ofs + i) * 5 + m) * Ct + k] = T_acc[m][k];
}

// H2 > 0: mvec[i] = [phi_c, q_c*phi_c, p_a.E_b, E_a.E_b (a<=b),
//                    [b2r_x: phi_a*phi_b (a<=b), q_a*phi_b (a!=b)],
//                    [Cq: Q_a:T_b, T_a:T_b (a<=b)]]
template <typename T>
__global__ void k_b2r_inv_fwd(int N, Dims D, const T* __restrict__ xm, const T* __restrict__ vs, const T* __restrict__ qs,
                              const T* __restrict__ rphi, const T* __restrict__ rE, const T* __restrict__ rT,
                              T* __restrict__ mvec, int tangent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, Cq = D.Cq, D2f = D.D2f;
    const int rv = (D.l2_rv > 0) ? D.l2_rv : Cv;
    const int rq = (D.l2_rq > 0) ? D.l2_rq : Cq;
    const int Ct = b2r_ct(Cm, Cv, Cq, D.b2r_efg);
    const size_t o = tangent ? (size_t)N : 0;
    T* out = mvec + (o + i) * D2f;
    int idx = 0;
    for (int c = 0; c < Cm; ++c) out[idx++] = rphi[(o + i) * Cm + c];
    for (int c = 0; c < Cm; ++c) {
        const T q = xm[(size_t)i * Cm + c], ph = rphi[(size_t)i * Cm + c];
        if (!tangent) out[idx++] = q * ph;
        else out[idx++] = xm[((size_t)N + i) * Cm + c] * ph + q * rphi[((size_t)N + i) * Cm + c];
    }
    for (int a = 0; a < rv; ++a)
        for (int b = 0; b < Cv; ++b) {
            T s = (T)0;
            for (int m = 0; m < 3; ++m) {
                const T p = vs[((size_t)i * 3 + m) * rv + a], E = rE[((size_t)i * 3 + m) * Cv + b];
                if (!tangent) s += p * E;
                else s += vs[(((size_t)N + i) * 3 + m) * rv + a] * E + p * rE[(((size_t)N + i) * 3 + m) * Cv + b];
            }
            out[idx++] = s;
        }
    for (int a = 0; a < Cv; ++a)
        for (int b = a; b < Cv; ++b) {
            T s = (T)0;
            for (int m = 0; m < 3; ++m) {
                const T Ea = rE[((size_t)i * 3 + m) * Cv + a], Eb = rE[((size_t)i * 3 + m) * Cv + b];
                if (!tangent) s += Ea * Eb;
                else s += rE[(((size_t)N + i) * 3 + m) * Cv + a] * Eb + Ea * rE[(((size_t)N + i) * 3 + m) * Cv + b];
            }
            out[idx++] = s;
        }
    if (D.b2r_x) {
        for (int a = 0; a < Cm; ++a)
            for (int b = a; b < Cm; ++b) {
                const T pa = rphi[(size_t)i * Cm + a], pb = rphi[(size_t)i * Cm + b];
                if (!tangent) out[idx++] = pa * pb;
                else out[idx++] = rphi[((size_t)N + i) * Cm + a] * pb + pa * rphi[((size_t)N + i) * Cm + b];
            }
        for (int a = 0; a < Cm; ++a)
            for (int b = 0; b < Cm; ++b) {
                if (a == b) continue;
                const T q = xm[(size_t)i * Cm + a], ph = rphi[(size_t)i * Cm + b];
                if (!tangent) out[idx++] = q * ph;
                else out[idx++] = xm[((size_t)N + i) * Cm + a] * ph + q * rphi[((size_t)N + i) * Cm + b];
            }
    }
    for (int a = 0; a < rq; ++a)
        for (int b = 0; b < Ct; ++b) {
            T s = (T)0;
            for (int m = 0; m < 5; ++m) {
                const T Q = qs[((size_t)i * 5 + m) * rq + a], Tv = rT[((size_t)i * 5 + m) * Ct + b];
                if (!tangent) s += Q * Tv;
                else s += qs[(((size_t)N + i) * 5 + m) * rq + a] * Tv + Q * rT[(((size_t)N + i) * 5 + m) * Ct + b];
            }
            out[idx++] = s;
        }
    for (int a = 0; a < Ct; ++a)
        for (int b = a; b < Ct; ++b) {
            T s = (T)0;
            for (int m = 0; m < 5; ++m) {
                const T Ta = rT[((size_t)i * 5 + m) * Ct + a], Tb = rT[((size_t)i * 5 + m) * Ct + b];
                if (!tangent) s += Ta * Tb;
                else s += rT[(((size_t)N + i) * 5 + m) * Ct + a] * Tb + Ta * rT[(((size_t)N + i) * 5 + m) * Ct + b];
            }
            out[idx++] = s;
        }
    auto emit_tri = [&](const T A[3], const T dA[3], const T B[3], const T dB[3], const T C[5], const T dC[5]) {
        T sab[5]; eval_s2_ab<T>(A, B, sab);
        if (!tangent) {
            T s = (T)0; for (int m = 0; m < 5; ++m) s += sab[m] * C[m];
            out[idx++] = s;
        } else {
            T sda[5], sdb[5]; eval_s2_ab<T>(dA, B, sda); eval_s2_ab<T>(A, dB, sdb);
            T s = (T)0; for (int m = 0; m < 5; ++m) s += (sda[m] + sdb[m]) * C[m] + sab[m] * dC[m];
            out[idx++] = s;
        }
    };
    if (D.l2_rv == 0 && D.l2_rq == 0 && !D.b2r_efg) {
        if (D.b2r_dq && Cv > 0 && Cq > 0) {
            for (int a = 0; a < Cv; ++a) {
                T pa[3], dpa[3] = {}, Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) {
                    pa[m] = vs[((size_t)i * 3 + m) * Cv + a];
                    Ea[m] = rE[((size_t)i * 3 + m) * Cv + a];
                    if (tangent) {
                        dpa[m] = vs[(((size_t)N + i) * 3 + m) * Cv + a];
                        dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a];
                    }
                }
                for (int b = 0; b < Cq; ++b) {
                    T Qb[5], dQb[5] = {}, Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) {
                        Qb[m] = qs[((size_t)i * 5 + m) * Cq + b];
                        Tb[m] = rT[((size_t)i * 5 + m) * Cq + b];
                        if (tangent) {
                            dQb[m] = qs[(((size_t)N + i) * 5 + m) * Cq + b];
                            dTb[m] = rT[(((size_t)N + i) * 5 + m) * Cq + b];
                        }
                    }
                    emit_tri(Ea, dEa, Ea, dEa, Qb, dQb);
                    emit_tri(pa, dpa, pa, dpa, Tb, dTb);
                    emit_tri(pa, dpa, Ea, dEa, Tb, dTb);
                    emit_tri(pa, dpa, Ea, dEa, Qb, dQb);
                }
            }
        }
    } else if (Cv > 0 && ((D.b2r_dq && Cq > 0) || (Cq == 0 && (rq > 0 || Ct > 0)))) {
        const bool has_T = (D.b2r_dq && Cq > 0) || (Cq == 0 && Ct > 0);
        // 1) Q_r[b] : s2(E_a, E_a)
        for (int a = 0; a < Cv; ++a) {
            T Ea[3], dEa[3] = {};
            for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (tangent) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
            for (int b = 0; b < rq; ++b) {
                T Qb[5], dQb[5] = {};
                for (int m = 0; m < 5; ++m) { Qb[m] = qs[((size_t)i * 5 + m) * rq + b]; if (tangent) dQb[m] = qs[(((size_t)N + i) * 5 + m) * rq + b]; }
                emit_tri(Ea, dEa, Ea, dEa, Qb, dQb);
            }
        }
        if (has_T) {
            // 2) T_b : s2(p_r[a], p_r[a])
            for (int a = 0; a < rv; ++a) {
                T pa[3], dpa[3] = {};
                for (int m = 0; m < 3; ++m) { pa[m] = vs[((size_t)i * 3 + m) * rv + a]; if (tangent) dpa[m] = vs[(((size_t)N + i) * 3 + m) * rv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (tangent) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    emit_tri(pa, dpa, pa, dpa, Tb, dTb);
                }
            }
            // 3) T_b : s2(p_r[a], E_c)
            for (int a = 0; a < rv; ++a) {
                T pa[3], dpa[3] = {};
                for (int m = 0; m < 3; ++m) { pa[m] = vs[((size_t)i * 3 + m) * rv + a]; if (tangent) dpa[m] = vs[(((size_t)N + i) * 3 + m) * rv + a]; }
                for (int c = 0; c < Cv; ++c) {
                    T Ec[3], dEc[3] = {};
                    for (int m = 0; m < 3; ++m) { Ec[m] = rE[((size_t)i * 3 + m) * Cv + c]; if (tangent) dEc[m] = rE[(((size_t)N + i) * 3 + m) * Cv + c]; }
                    for (int b = 0; b < Ct; ++b) {
                        T Tb[5], dTb[5] = {};
                        for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (tangent) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                        emit_tri(pa, dpa, Ec, dEc, Tb, dTb);
                    }
                }
            }
        }
        // 4) Q_r[b] : s2(p_r[a], E_c)
        for (int a = 0; a < rv; ++a) {
            T pa[3], dpa[3] = {};
            for (int m = 0; m < 3; ++m) { pa[m] = vs[((size_t)i * 3 + m) * rv + a]; if (tangent) dpa[m] = vs[(((size_t)N + i) * 3 + m) * rv + a]; }
            for (int c = 0; c < Cv; ++c) {
                T Ec[3], dEc[3] = {};
                for (int m = 0; m < 3; ++m) { Ec[m] = rE[((size_t)i * 3 + m) * Cv + c]; if (tangent) dEc[m] = rE[(((size_t)N + i) * 3 + m) * Cv + c]; }
                for (int b = 0; b < rq; ++b) {
                    T Qb[5], dQb[5] = {};
                    for (int m = 0; m < 5; ++m) { Qb[m] = qs[((size_t)i * 5 + m) * rq + b]; if (tangent) dQb[m] = qs[(((size_t)N + i) * 5 + m) * rq + b]; }
                    emit_tri(pa, dpa, Ec, dEc, Qb, dQb);
                }
            }
        }
        if (D.b2r_efg > 0) {
            // 5) T_b : s2(E_a, E_a)  (electric-field x EFG hyperpolarizability / Stark splitting)
            for (int a = 0; a < Cv; ++a) {
                T Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (tangent) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (tangent) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    emit_tri(Ea, dEa, Ea, dEa, Tb, dTb);
                }
            }
        }
    }
    if (D.b2r_t3 > 0) {
        if (!(D.l2_rv == 0 && D.l2_rq == 0 && !D.b2r_efg) && Cq > 0 && D.b2r_dq > 0 && Cv > 0 && D.b2r_efg == 0) {
            for (int a = 0; a < Cv; ++a) {
                T Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (tangent) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (tangent) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    emit_tri(Ea, dEa, Ea, dEa, Tb, dTb);
                }
            }
        }
        if (Ct > 0) {
            auto emit_t3 = [&](const T A[5], const T dA[5], const T B[5], const T dB[5], const T C[5], const T dC[5]) {
                out[idx++] = (T)0.1 * (tangent ? eval_t3_tan<T>(A, dA, B, dB, C, dC) : eval_t3_val<T>(A, B, C));
            };
            T Ta[8][5], dTa[8][5] = {};
            for (int a = 0; a < Ct; ++a)
                for (int m = 0; m < 5; ++m) {
                    Ta[a][m] = rT[((size_t)i * 5 + m) * Ct + a];
                    if (tangent) dTa[a][m] = rT[(((size_t)N + i) * 5 + m) * Ct + a];
                }
            for (int a = 0; a < Ct; ++a) emit_t3(Ta[a], dTa[a], Ta[a], dTa[a], Ta[a], dTa[a]);
            if (Ct >= 2) {
                emit_t3(Ta[0], dTa[0], Ta[0], dTa[0], Ta[1], dTa[1]);
                emit_t3(Ta[0], dTa[0], Ta[1], dTa[1], Ta[1], dTa[1]);
            }
            for (int b = 0; b < rq; ++b) {
                T Qb[5], dQb[5] = {};
                for (int m = 0; m < 5; ++m) { Qb[m] = qs[((size_t)i * 5 + m) * rq + b]; if (tangent) dQb[m] = qs[(((size_t)N + i) * 5 + m) * rq + b]; }
                for (int a = 0; a < Ct; ++a) {
                    emit_t3(Qb, dQb, Ta[a], dTa[a], Ta[a], dTa[a]);
                    emit_t3(Qb, dQb, Qb, dQb, Ta[a], dTa[a]);
                }
            }
        }
    }
}

template <typename T>
__global__ void k_b2r_inv_bwd(int N, Dims D, const T* __restrict__ xm, const T* __restrict__ vs, const T* __restrict__ qs,
                              const T* __restrict__ rphi, const T* __restrict__ rE, const T* __restrict__ rT,
                              const T* __restrict__ mb, T* __restrict__ rphib, T* __restrict__ rEb, T* __restrict__ rTb,
                              T* __restrict__ xmb, T* __restrict__ vsb, T* __restrict__ qsb, int dual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, Cq = D.Cq, D2f = D.D2f;
    const int rv = (D.l2_rv > 0) ? D.l2_rv : Cv;
    const int rq = (D.l2_rq > 0) ? D.l2_rq : Cq;
    const int Ct = b2r_ct(Cm, Cv, Cq, D.b2r_efg);
    const T* m0 = mb + (size_t)i * D2f;
    const T* m1 = dual ? (mb + ((size_t)N + i) * D2f) : nullptr;
    T phb0[32] = {}, phb1[32] = {}, qb0[32] = {}, qb1[32] = {};
    T Eb0[3][16] = {}, Eb1[3][16] = {}, pb0[3][16] = {}, pb1[3][16] = {};
    T Tb0[5][8] = {}, Tb1[5][8] = {}, Qb0[5][8] = {}, Qb1[5][8] = {};
    int idx = 0;
    for (int c = 0; c < Cm; ++c) {
        phb0[c] += m0[idx];
        if (dual) phb1[c] += m1[idx];
        ++idx;
    }
    for (int c = 0; c < Cm; ++c) {
        const T w0 = m0[idx], w1 = dual ? m1[idx] : (T)0;
        const T q = xm[(size_t)i * Cm + c], ph = rphi[(size_t)i * Cm + c];
        qb0[c] += w0 * ph;
        phb0[c] += w0 * q;
        if (dual) {
            const T dq = xm[((size_t)N + i) * Cm + c], dph = rphi[((size_t)N + i) * Cm + c];
            qb0[c] += w1 * dph;
            qb1[c] += w1 * ph;
            phb0[c] += w1 * dq;
            phb1[c] += w1 * q;
        }
        ++idx;
    }
    for (int a = 0; a < rv; ++a)
        for (int b = 0; b < Cv; ++b) {
            const T w0 = m0[idx], w1 = dual ? m1[idx] : (T)0;
            for (int m = 0; m < 3; ++m) {
                const T p = vs[((size_t)i * 3 + m) * rv + a], E = rE[((size_t)i * 3 + m) * Cv + b];
                pb0[m][a] += w0 * E;
                Eb0[m][b] += w0 * p;
                if (dual) {
                    const T dp = vs[(((size_t)N + i) * 3 + m) * rv + a], dE = rE[(((size_t)N + i) * 3 + m) * Cv + b];
                    pb0[m][a] += w1 * dE;
                    pb1[m][a] += w1 * E;
                    Eb0[m][b] += w1 * dp;
                    Eb1[m][b] += w1 * p;
                }
            }
            ++idx;
        }
    for (int a = 0; a < Cv; ++a)
        for (int b = a; b < Cv; ++b) {
            const T w0 = m0[idx], w1 = dual ? m1[idx] : (T)0;
            for (int m = 0; m < 3; ++m) {
                const T Ea = rE[((size_t)i * 3 + m) * Cv + a], Eb = rE[((size_t)i * 3 + m) * Cv + b];
                Eb0[m][a] += w0 * Eb;
                Eb0[m][b] += w0 * Ea;
                if (dual) {
                    const T dEa = rE[(((size_t)N + i) * 3 + m) * Cv + a], dEb = rE[(((size_t)N + i) * 3 + m) * Cv + b];
                    Eb0[m][a] += w1 * dEb;
                    Eb1[m][a] += w1 * Eb;
                    Eb0[m][b] += w1 * dEa;
                    Eb1[m][b] += w1 * Ea;
                }
            }
            ++idx;
        }
    if (D.b2r_x) {
        for (int a = 0; a < Cm; ++a)
            for (int b = a; b < Cm; ++b) {
                const T w0 = m0[idx], w1 = dual ? m1[idx] : (T)0;
                const T pa = rphi[(size_t)i * Cm + a], pb = rphi[(size_t)i * Cm + b];
                phb0[a] += w0 * pb;
                phb0[b] += w0 * pa;
                if (dual) {
                    const T dpa = rphi[((size_t)N + i) * Cm + a], dpb = rphi[((size_t)N + i) * Cm + b];
                    phb0[a] += w1 * dpb;
                    phb1[a] += w1 * pb;
                    phb0[b] += w1 * dpa;
                    phb1[b] += w1 * pa;
                }
                ++idx;
            }
        for (int a = 0; a < Cm; ++a)
            for (int b = 0; b < Cm; ++b) {
                if (a == b) continue;
                const T w0 = m0[idx], w1 = dual ? m1[idx] : (T)0;
                const T q = xm[(size_t)i * Cm + a], ph = rphi[(size_t)i * Cm + b];
                qb0[a] += w0 * ph;
                phb0[b] += w0 * q;
                if (dual) {
                    const T dq = xm[((size_t)N + i) * Cm + a], dph = rphi[((size_t)N + i) * Cm + b];
                    qb0[a] += w1 * dph;
                    qb1[a] += w1 * ph;
                    phb0[b] += w1 * dq;
                    phb1[b] += w1 * q;
                }
                ++idx;
            }
    }
    for (int a = 0; a < rq; ++a)
        for (int b = 0; b < Ct; ++b) {
            const T w0 = m0[idx], w1 = dual ? m1[idx] : (T)0;
            for (int m = 0; m < 5; ++m) {
                const T Q = qs[((size_t)i * 5 + m) * rq + a], Tv = rT[((size_t)i * 5 + m) * Ct + b];
                Qb0[m][a] += w0 * Tv;
                Tb0[m][b] += w0 * Q;
                if (dual) {
                    const T dQ = qs[(((size_t)N + i) * 5 + m) * rq + a], dTv = rT[(((size_t)N + i) * 5 + m) * Ct + b];
                    Qb0[m][a] += w1 * dTv;
                    Qb1[m][a] += w1 * Tv;
                    Tb0[m][b] += w1 * dQ;
                    Tb1[m][b] += w1 * Q;
                }
            }
            ++idx;
        }
    for (int a = 0; a < Ct; ++a)
        for (int b = a; b < Ct; ++b) {
            const T w0 = m0[idx], w1 = dual ? m1[idx] : (T)0;
            for (int m = 0; m < 5; ++m) {
                const T Ta = rT[((size_t)i * 5 + m) * Ct + a], Tb = rT[((size_t)i * 5 + m) * Ct + b];
                Tb0[m][a] += w0 * Tb;
                Tb0[m][b] += w0 * Ta;
                if (dual) {
                    const T dTa = rT[(((size_t)N + i) * 5 + m) * Ct + a], dTb = rT[(((size_t)N + i) * 5 + m) * Ct + b];
                    Tb0[m][a] += w1 * dTb;
                    Tb1[m][a] += w1 * Tb;
                    Tb0[m][b] += w1 * dTa;
                    Tb1[m][b] += w1 * Ta;
                }
            }
            ++idx;
        }
    auto acc_tri = [&](const T A[3], const T dA[3], const T B[3], const T dB[3], const T C[5], const T dC[5],
                       int ka, bool a_is_E, int kb, bool b_is_E, int kc, bool c_is_T) {
        const T w0 = m0[idx], w1 = dual ? m1[idx] : (T)0;
        T sab[5], hcb[3], hca[3];
        eval_s2_ab<T>(A, B, sab);
        eval_half_M<T>(C, B, hcb);
        eval_half_M<T>(C, A, hca);
        T (*Cb0)[8] = c_is_T ? Tb0 : Qb0, (*Cb1)[8] = c_is_T ? Tb1 : Qb1;
        T (*Ab0)[16] = a_is_E ? Eb0 : pb0, (*Ab1)[16] = a_is_E ? Eb1 : pb1;
        T (*Bb0)[16] = b_is_E ? Eb0 : pb0, (*Bb1)[16] = b_is_E ? Eb1 : pb1;
        for (int m = 0; m < 5; ++m) Cb0[m][kc] += w0 * sab[m];
        for (int m = 0; m < 3; ++m) { Ab0[m][ka] += w0 * hcb[m]; Bb0[m][kb] += w0 * hca[m]; }
        if (dual) {
            T sda[5], sdb[5], hdcb[3], hcdb[3], hdca[3], hcda[3];
            eval_s2_ab<T>(dA, B, sda); eval_s2_ab<T>(A, dB, sdb);
            eval_half_M<T>(dC, B, hdcb); eval_half_M<T>(C, dB, hcdb);
            eval_half_M<T>(dC, A, hdca); eval_half_M<T>(C, dA, hcda);
            for (int m = 0; m < 5; ++m) { Cb0[m][kc] += w1 * (sda[m] + sdb[m]); Cb1[m][kc] += w1 * sab[m]; }
            for (int m = 0; m < 3; ++m) {
                Ab0[m][ka] += w1 * (hdcb[m] + hcdb[m]); Ab1[m][ka] += w1 * hcb[m];
                Bb0[m][kb] += w1 * (hdca[m] + hcda[m]); Bb1[m][kb] += w1 * hca[m];
            }
        }
        ++idx;
    };
    if (D.l2_rv == 0 && D.l2_rq == 0 && !D.b2r_efg) {
        if (D.b2r_dq && Cv > 0 && Cq > 0) {
            for (int a = 0; a < Cv; ++a) {
                T pa[3], dpa[3] = {}, Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) {
                    pa[m] = vs[((size_t)i * 3 + m) * Cv + a];
                    Ea[m] = rE[((size_t)i * 3 + m) * Cv + a];
                    if (dual) {
                        dpa[m] = vs[(((size_t)N + i) * 3 + m) * Cv + a];
                        dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a];
                    }
                }
                for (int b = 0; b < Cq; ++b) {
                    T Qb[5], dQb[5] = {}, Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) {
                        Qb[m] = qs[((size_t)i * 5 + m) * Cq + b];
                        Tb[m] = rT[((size_t)i * 5 + m) * Cq + b];
                        if (dual) {
                            dQb[m] = qs[(((size_t)N + i) * 5 + m) * Cq + b];
                            dTb[m] = rT[(((size_t)N + i) * 5 + m) * Cq + b];
                        }
                    }
                    acc_tri(Ea, dEa, Ea, dEa, Qb, dQb, a, true,  a, true,  b, false);
                    acc_tri(pa, dpa, pa, dpa, Tb, dTb, a, false, a, false, b, true);
                    acc_tri(pa, dpa, Ea, dEa, Tb, dTb, a, false, a, true,  b, true);
                    acc_tri(pa, dpa, Ea, dEa, Qb, dQb, a, false, a, true,  b, false);
                }
            }
        }
    } else if (Cv > 0 && ((D.b2r_dq && Cq > 0) || (Cq == 0 && (rq > 0 || Ct > 0)))) {
        const bool has_T = (D.b2r_dq && Cq > 0) || (Cq == 0 && Ct > 0);
        for (int a = 0; a < Cv; ++a) {
            T Ea[3], dEa[3] = {};
            for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (dual) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
            for (int b = 0; b < rq; ++b) {
                T Qb[5], dQb[5] = {};
                for (int m = 0; m < 5; ++m) { Qb[m] = qs[((size_t)i * 5 + m) * rq + b]; if (dual) dQb[m] = qs[(((size_t)N + i) * 5 + m) * rq + b]; }
                acc_tri(Ea, dEa, Ea, dEa, Qb, dQb, a, true, a, true, b, false);
            }
        }
        if (has_T) {
            for (int a = 0; a < rv; ++a) {
                T pa[3], dpa[3] = {};
                for (int m = 0; m < 3; ++m) { pa[m] = vs[((size_t)i * 3 + m) * rv + a]; if (dual) dpa[m] = vs[(((size_t)N + i) * 3 + m) * rv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (dual) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    acc_tri(pa, dpa, pa, dpa, Tb, dTb, a, false, a, false, b, true);
                }
            }
            for (int a = 0; a < rv; ++a) {
                T pa[3], dpa[3] = {};
                for (int m = 0; m < 3; ++m) { pa[m] = vs[((size_t)i * 3 + m) * rv + a]; if (dual) dpa[m] = vs[(((size_t)N + i) * 3 + m) * rv + a]; }
                for (int c = 0; c < Cv; ++c) {
                    T Ec[3], dEc[3] = {};
                    for (int m = 0; m < 3; ++m) { Ec[m] = rE[((size_t)i * 3 + m) * Cv + c]; if (dual) dEc[m] = rE[(((size_t)N + i) * 3 + m) * Cv + c]; }
                    for (int b = 0; b < Ct; ++b) {
                        T Tb[5], dTb[5] = {};
                        for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (dual) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                        acc_tri(pa, dpa, Ec, dEc, Tb, dTb, a, false, c, true, b, true);
                    }
                }
            }
        }
        for (int a = 0; a < rv; ++a) {
            T pa[3], dpa[3] = {};
            for (int m = 0; m < 3; ++m) { pa[m] = vs[((size_t)i * 3 + m) * rv + a]; if (dual) dpa[m] = vs[(((size_t)N + i) * 3 + m) * rv + a]; }
            for (int c = 0; c < Cv; ++c) {
                T Ec[3], dEc[3] = {};
                for (int m = 0; m < 3; ++m) { Ec[m] = rE[((size_t)i * 3 + m) * Cv + c]; if (dual) dEc[m] = rE[(((size_t)N + i) * 3 + m) * Cv + c]; }
                for (int b = 0; b < rq; ++b) {
                    T Qb[5], dQb[5] = {};
                    for (int m = 0; m < 5; ++m) { Qb[m] = qs[((size_t)i * 5 + m) * rq + b]; if (dual) dQb[m] = qs[(((size_t)N + i) * 5 + m) * rq + b]; }
                    acc_tri(pa, dpa, Ec, dEc, Qb, dQb, a, false, c, true, b, false);
                }
            }
        }
        if (D.b2r_efg > 0) {
            for (int a = 0; a < Cv; ++a) {
                T Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (dual) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (dual) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    acc_tri(Ea, dEa, Ea, dEa, Tb, dTb, a, true, a, true, b, true);
                }
            }
        }
    }
    if (D.b2r_t3 > 0) {
        if (!(D.l2_rv == 0 && D.l2_rq == 0 && !D.b2r_efg) && Cq > 0 && D.b2r_dq > 0 && Cv > 0 && D.b2r_efg == 0) {
            for (int a = 0; a < Cv; ++a) {
                T Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (dual) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (dual) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    acc_tri(Ea, dEa, Ea, dEa, Tb, dTb, a, true, a, true, b, true);
                }
            }
        }
        if (Ct > 0) {
            auto acc_t3 = [&](const T A[5], const T dA[5], const T B[5], const T dB[5], const T C[5], const T dC[5],
                              int ka, bool a_is_T, int kb, bool b_is_T, int kc, bool c_is_T) {
                const T w0 = (T)0.1 * m0[idx], w1 = dual ? ((T)0.1 * m1[idx]) : (T)0;
                T gA[5], gB[5], gC[5];
                eval_t3_adj<T>(B, C, gA);
                eval_t3_adj<T>(C, A, gB);
                eval_t3_adj<T>(A, B, gC);
                T (*Ab0)[8] = a_is_T ? Tb0 : Qb0, (*Ab1)[8] = a_is_T ? Tb1 : Qb1;
                T (*Bb0)[8] = b_is_T ? Tb0 : Qb0, (*Bb1)[8] = b_is_T ? Tb1 : Qb1;
                T (*Cb0)[8] = c_is_T ? Tb0 : Qb0, (*Cb1)[8] = c_is_T ? Tb1 : Qb1;
                for (int m = 0; m < 5; ++m) {
                    Ab0[m][ka] += w0 * gA[m];
                    Bb0[m][kb] += w0 * gB[m];
                    Cb0[m][kc] += w0 * gC[m];
                }
                if (dual) {
                    T d1[5], d2[5];
                    eval_t3_adj<T>(dB, C, d1); eval_t3_adj<T>(B, dC, d2);
                    for (int m = 0; m < 5; ++m) { Ab0[m][ka] += w1 * (d1[m] + d2[m]); Ab1[m][ka] += w1 * gA[m]; }
                    eval_t3_adj<T>(dC, A, d1); eval_t3_adj<T>(C, dA, d2);
                    for (int m = 0; m < 5; ++m) { Bb0[m][kb] += w1 * (d1[m] + d2[m]); Bb1[m][kb] += w1 * gB[m]; }
                    eval_t3_adj<T>(dA, B, d1); eval_t3_adj<T>(A, dB, d2);
                    for (int m = 0; m < 5; ++m) { Cb0[m][kc] += w1 * (d1[m] + d2[m]); Cb1[m][kc] += w1 * gC[m]; }
                }
                ++idx;
            };
            T Ta[8][5], dTa[8][5] = {};
            for (int a = 0; a < Ct; ++a)
                for (int m = 0; m < 5; ++m) {
                    Ta[a][m] = rT[((size_t)i * 5 + m) * Ct + a];
                    if (dual) dTa[a][m] = rT[(((size_t)N + i) * 5 + m) * Ct + a];
                }
            for (int a = 0; a < Ct; ++a) acc_t3(Ta[a], dTa[a], Ta[a], dTa[a], Ta[a], dTa[a], a, true, a, true, a, true);
            if (Ct >= 2) {
                acc_t3(Ta[0], dTa[0], Ta[0], dTa[0], Ta[1], dTa[1], 0, true, 0, true, 1, true);
                acc_t3(Ta[0], dTa[0], Ta[1], dTa[1], Ta[1], dTa[1], 0, true, 1, true, 1, true);
            }
            for (int b = 0; b < rq; ++b) {
                T Qb[5], dQb[5] = {};
                for (int m = 0; m < 5; ++m) { Qb[m] = qs[((size_t)i * 5 + m) * rq + b]; if (dual) dQb[m] = qs[(((size_t)N + i) * 5 + m) * rq + b]; }
                for (int a = 0; a < Ct; ++a) {
                    acc_t3(Qb, dQb, Ta[a], dTa[a], Ta[a], dTa[a], b, false, a, true, a, true);
                    acc_t3(Qb, dQb, Qb, dQb, Ta[a], dTa[a], b, false, b, false, a, true);
                }
            }
        }
    }
    for (int c = 0; c < Cm; ++c) {
        rphib[(size_t)i * Cm + c] = phb0[c];
        xmb[(size_t)i * Cm + c] = qb0[c];
        if (dual) {
            rphib[((size_t)N + i) * Cm + c] = phb1[c];
            xmb[((size_t)N + i) * Cm + c] = qb1[c];
        }
    }
    for (int m = 0; m < 3; ++m) {
        for (int k = 0; k < Cv; ++k) {
            rEb[((size_t)i * 3 + m) * Cv + k] = Eb0[m][k];
            if (dual) rEb[(((size_t)N + i) * 3 + m) * Cv + k] = Eb1[m][k];
        }
        for (int k = 0; k < rv; ++k) {
            vsb[((size_t)i * 3 + m) * rv + k] = pb0[m][k];
            if (dual) vsb[(((size_t)N + i) * 3 + m) * rv + k] = pb1[m][k];
        }
    }
    for (int m = 0; m < 5; ++m) {
        for (int k = 0; k < Ct; ++k) {
            rTb[((size_t)i * 5 + m) * Ct + k] = Tb0[m][k];
            if (dual) rTb[(((size_t)N + i) * 5 + m) * Ct + k] = Tb1[m][k];
        }
        for (int k = 0; k < rq; ++k) {
            qsb[((size_t)i * 5 + m) * rq + k] = Qb0[m][k];
            if (dual) qsb[(((size_t)N + i) * 5 + m) * rq + k] = Qb1[m][k];
        }
    }
}

// H2 == 0: Pure Zero-MLP Schur-Polar quadratic field readout
template <typename T>
__global__ void k_b2r_quad_fwd(int N, Dims D, T scale, const T* __restrict__ xm, const T* __restrict__ vs,
                               const T* __restrict__ qs, const T* __restrict__ vr, const T* __restrict__ qr,
                               const T* __restrict__ rphi, const T* __restrict__ rE,
                               const T* __restrict__ rT, const T* __restrict__ pol, T* __restrict__ Eml, int tangent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, Cq = D.Cq;
    const int rv = (D.l2_rv > 0) ? D.l2_rv : Cv;
    const int rq = (D.l2_rq > 0) ? D.l2_rq : Cq;
    const int Ct = b2r_ct(Cm, Cv, Cq, D.b2r_efg);
    const int Npol = b2r_npol(Cm, Cv, Cq, D.b2r_x, D.b2r_dq, D.l2_rv, D.l2_rq, D.b2r_efg, D.b2r_t3);
    const T* p0 = pol + (size_t)i * Npol;
    const T* p1 = tangent ? (pol + ((size_t)N + i) * Npol) : nullptr;
    const T* pr_ptr = ((D.b2r_vr || D.l2_rv > 0) && vr) ? vr : vs;
    const T* Qr_ptr = ((D.b2r_vr || D.l2_rq > 0) && qr) ? qr : qs;
    T e = (T)0;
    for (int c = 0; c < Cm; ++c) {
        const T q = xm[(size_t)i * Cm + c], ph = rphi[(size_t)i * Cm + c];
        if (!tangent) e += (T)0.5 * q * ph;
        else e += (T)0.5 * (xm[((size_t)N + i) * Cm + c] * ph + q * rphi[((size_t)N + i) * Cm + c]);
    }
    for (int k = 0; k < Cv; ++k)
        for (int m = 0; m < 3; ++m) {
            const T p = vs[((size_t)i * 3 + m) * Cv + k], E = rE[((size_t)i * 3 + m) * Cv + k];
            if (!tangent) e += (T)0.5 * p * E;
            else e += (T)0.5 * (vs[(((size_t)N + i) * 3 + m) * Cv + k] * E + p * rE[(((size_t)N + i) * 3 + m) * Cv + k]);
        }
    for (int k = 0; k < Cq; ++k)
        for (int m = 0; m < 5; ++m) {
            const T Q = qs[((size_t)i * 5 + m) * Cq + k], Tv = rT[((size_t)i * 5 + m) * Cq + k];
            if (!tangent) e += (T)0.5 * Q * Tv;
            else e += (T)0.5 * (qs[(((size_t)N + i) * 5 + m) * Cq + k] * Tv + Q * rT[(((size_t)N + i) * 5 + m) * Cq + k]);
        }
    int idx = 0;
    for (int a = 0; a < Cm; ++a)
        for (int b = a; b < Cm; ++b) {
            const T cf = (a == b ? (T)0.005 : (T)0.01);
            const T w = p0[idx], pa = rphi[(size_t)i * Cm + a], pb = rphi[(size_t)i * Cm + b];
            if (!tangent) e += cf * w * pa * pb;
            else {
                const T dw = p1[idx], dpa = rphi[((size_t)N + i) * Cm + a], dpb = rphi[((size_t)N + i) * Cm + b];
                e += cf * (dw * pa * pb + w * (dpa * pb + pa * dpb));
            }
            ++idx;
        }
    for (int a = 0; a < Cv; ++a)
        for (int b = a; b < Cv; ++b) {
            const T cf = (a == b ? (T)0.005 : (T)0.01);
            const T w = p0[idx], dw = tangent ? p1[idx] : (T)0;
            T s = (T)0, ds = (T)0;
            for (int m = 0; m < 3; ++m) {
                const T Ea = rE[((size_t)i * 3 + m) * Cv + a], Eb = rE[((size_t)i * 3 + m) * Cv + b];
                s += Ea * Eb;
                if (tangent) ds += rE[(((size_t)N + i) * 3 + m) * Cv + a] * Eb + Ea * rE[(((size_t)N + i) * 3 + m) * Cv + b];
            }
            if (!tangent) e += cf * w * s;
            else e += cf * (dw * s + w * ds);
            ++idx;
        }
    for (int a = 0; a < rv; ++a)
        for (int b = 0; b < Cv; ++b) {
            const T cf = (T)0.1;
            const T w = p0[idx], dw = tangent ? p1[idx] : (T)0;
            T s = (T)0, ds = (T)0;
            for (int m = 0; m < 3; ++m) {
                const T p = pr_ptr[((size_t)i * 3 + m) * rv + a], E = rE[((size_t)i * 3 + m) * Cv + b];
                s += p * E;
                if (tangent) ds += pr_ptr[(((size_t)N + i) * 3 + m) * rv + a] * E + p * rE[(((size_t)N + i) * 3 + m) * Cv + b];
            }
            if (!tangent) e += cf * w * s;
            else e += cf * (dw * s + w * ds);
            ++idx;
        }
    if (D.b2r_x) {
        for (int c = 0; c < Cm; ++c) {
            const T cf = (T)0.1;
            const T w = p0[idx], ph = rphi[(size_t)i * Cm + c];
            if (!tangent) e += cf * w * ph;
            else e += cf * (p1[idx] * ph + w * rphi[((size_t)N + i) * Cm + c]);
            ++idx;
        }
    }
    for (int a = 0; a < Ct; ++a)
        for (int b = a; b < Ct; ++b) {
            const T cf = (a == b ? (T)0.005 : (T)0.01);
            const T w = p0[idx], dw = tangent ? p1[idx] : (T)0;
            T s = (T)0, ds = (T)0;
            for (int m = 0; m < 5; ++m) {
                const T Ta = rT[((size_t)i * 5 + m) * Ct + a], Tb = rT[((size_t)i * 5 + m) * Ct + b];
                s += Ta * Tb;
                if (tangent) ds += rT[(((size_t)N + i) * 5 + m) * Ct + a] * Tb + Ta * rT[(((size_t)N + i) * 5 + m) * Ct + b];
            }
            if (!tangent) e += cf * w * s;
            else e += cf * (dw * s + w * ds);
            ++idx;
        }
    for (int a = 0; a < rq; ++a)
        for (int b = 0; b < Ct; ++b) {
            const T cf = (T)0.1;
            const T w = p0[idx], dw = tangent ? p1[idx] : (T)0;
            T s = (T)0, ds = (T)0;
            for (int m = 0; m < 5; ++m) {
                const T Q = Qr_ptr[((size_t)i * 5 + m) * rq + a], Tv = rT[((size_t)i * 5 + m) * Ct + b];
                s += Q * Tv;
                if (tangent) ds += Qr_ptr[(((size_t)N + i) * 5 + m) * rq + a] * Tv + Q * rT[(((size_t)N + i) * 5 + m) * Ct + b];
            }
            if (!tangent) e += cf * w * s;
            else e += cf * (dw * s + w * ds);
            ++idx;
        }
    auto add_tri = [&](const T A[3], const T dA[3], const T B[3], const T dB[3], const T C[5], const T dC[5]) {
        const T cf = (T)0.01;
        const T w = p0[idx], dw = tangent ? p1[idx] : (T)0;
        T sab[5]; eval_s2_ab<T>(A, B, sab);
        T s = (T)0, ds = (T)0;
        for (int m = 0; m < 5; ++m) s += sab[m] * C[m];
        if (!tangent) e += cf * w * s;
        else {
            T sda[5], sdb[5]; eval_s2_ab<T>(dA, B, sda); eval_s2_ab<T>(A, dB, sdb);
            for (int m = 0; m < 5; ++m) ds += (sda[m] + sdb[m]) * C[m] + sab[m] * dC[m];
            e += cf * (dw * s + w * ds);
        }
        ++idx;
    };
    if (D.l2_rv == 0 && D.l2_rq == 0 && !D.b2r_efg) {
        if (D.b2r_dq && Cv > 0 && Cq > 0) {
            for (int a = 0; a < Cv; ++a) {
                T pa[3], dpa[3] = {}, Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) {
                    pa[m] = pr_ptr[((size_t)i * 3 + m) * Cv + a];
                    Ea[m] = rE[((size_t)i * 3 + m) * Cv + a];
                    if (tangent) {
                        dpa[m] = pr_ptr[(((size_t)N + i) * 3 + m) * Cv + a];
                        dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a];
                    }
                }
                for (int b = 0; b < Cq; ++b) {
                    T Qb[5], dQb[5] = {}, Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) {
                        Qb[m] = Qr_ptr[((size_t)i * 5 + m) * Cq + b];
                        Tb[m] = rT[((size_t)i * 5 + m) * Cq + b];
                        if (tangent) {
                            dQb[m] = Qr_ptr[(((size_t)N + i) * 5 + m) * Cq + b];
                            dTb[m] = rT[(((size_t)N + i) * 5 + m) * Cq + b];
                        }
                    }
                    add_tri(Ea, dEa, Ea, dEa, Qb, dQb);
                    add_tri(pa, dpa, pa, dpa, Tb, dTb);
                    add_tri(pa, dpa, Ea, dEa, Tb, dTb);
                    add_tri(pa, dpa, Ea, dEa, Qb, dQb);
                }
            }
        }
    } else if (Cv > 0 && ((D.b2r_dq && Cq > 0) || (Cq == 0 && (rq > 0 || Ct > 0)))) {
        const bool has_T = (D.b2r_dq && Cq > 0) || (Cq == 0 && Ct > 0);
        for (int a = 0; a < Cv; ++a) {
            T Ea[3], dEa[3] = {};
            for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (tangent) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
            for (int b = 0; b < rq; ++b) {
                T Qb[5], dQb[5] = {};
                for (int m = 0; m < 5; ++m) { Qb[m] = Qr_ptr[((size_t)i * 5 + m) * rq + b]; if (tangent) dQb[m] = Qr_ptr[(((size_t)N + i) * 5 + m) * rq + b]; }
                add_tri(Ea, dEa, Ea, dEa, Qb, dQb);
            }
        }
        if (has_T) {
            for (int a = 0; a < rv; ++a) {
                T pa[3], dpa[3] = {};
                for (int m = 0; m < 3; ++m) { pa[m] = pr_ptr[((size_t)i * 3 + m) * rv + a]; if (tangent) dpa[m] = pr_ptr[(((size_t)N + i) * 3 + m) * rv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (tangent) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    add_tri(pa, dpa, pa, dpa, Tb, dTb);
                }
            }
            for (int a = 0; a < rv; ++a) {
                T pa[3], dpa[3] = {};
                for (int m = 0; m < 3; ++m) { pa[m] = pr_ptr[((size_t)i * 3 + m) * rv + a]; if (tangent) dpa[m] = pr_ptr[(((size_t)N + i) * 3 + m) * rv + a]; }
                for (int c = 0; c < Cv; ++c) {
                    T Ec[3], dEc[3] = {};
                    for (int m = 0; m < 3; ++m) { Ec[m] = rE[((size_t)i * 3 + m) * Cv + c]; if (tangent) dEc[m] = rE[(((size_t)N + i) * 3 + m) * Cv + c]; }
                    for (int b = 0; b < Ct; ++b) {
                        T Tb[5], dTb[5] = {};
                        for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (tangent) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                        add_tri(pa, dpa, Ec, dEc, Tb, dTb);
                    }
                }
            }
        }
        for (int a = 0; a < rv; ++a) {
            T pa[3], dpa[3] = {};
            for (int m = 0; m < 3; ++m) { pa[m] = pr_ptr[((size_t)i * 3 + m) * rv + a]; if (tangent) dpa[m] = pr_ptr[(((size_t)N + i) * 3 + m) * rv + a]; }
            for (int c = 0; c < Cv; ++c) {
                T Ec[3], dEc[3] = {};
                for (int m = 0; m < 3; ++m) { Ec[m] = rE[((size_t)i * 3 + m) * Cv + c]; if (tangent) dEc[m] = rE[(((size_t)N + i) * 3 + m) * Cv + c]; }
                for (int b = 0; b < rq; ++b) {
                    T Qb[5], dQb[5] = {};
                    for (int m = 0; m < 5; ++m) { Qb[m] = Qr_ptr[((size_t)i * 5 + m) * rq + b]; if (tangent) dQb[m] = Qr_ptr[(((size_t)N + i) * 5 + m) * rq + b]; }
                    add_tri(pa, dpa, Ec, dEc, Qb, dQb);
                }
            }
        }
        if (D.b2r_efg > 0) {
            for (int a = 0; a < Cv; ++a) {
                T Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (tangent) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (tangent) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    add_tri(Ea, dEa, Ea, dEa, Tb, dTb);
                }
            }
        }
    }
    if (D.b2r_t3 > 0) {
        if (!(D.l2_rv == 0 && D.l2_rq == 0 && !D.b2r_efg) && Cq > 0 && D.b2r_dq > 0 && Cv > 0 && D.b2r_efg == 0) {
            for (int a = 0; a < Cv; ++a) {
                T Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (tangent) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (tangent) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    add_tri(Ea, dEa, Ea, dEa, Tb, dTb);
                }
            }
        }
        if (Ct > 0) {
            auto add_t3 = [&](const T A[5], const T dA[5], const T B[5], const T dB[5], const T C[5], const T dC[5]) {
                const T cf = (T)0.01;
                const T w = p0[idx], dw = tangent ? p1[idx] : (T)0;
                const T s = eval_t3_val<T>(A, B, C);
                if (!tangent) e += cf * w * s;
                else e += cf * (dw * s + w * eval_t3_tan<T>(A, dA, B, dB, C, dC));
                ++idx;
            };
            T Ta[8][5], dTa[8][5] = {};
            for (int a = 0; a < Ct; ++a)
                for (int m = 0; m < 5; ++m) {
                    Ta[a][m] = rT[((size_t)i * 5 + m) * Ct + a];
                    if (tangent) dTa[a][m] = rT[(((size_t)N + i) * 5 + m) * Ct + a];
                }
            for (int a = 0; a < Ct; ++a) add_t3(Ta[a], dTa[a], Ta[a], dTa[a], Ta[a], dTa[a]);
            if (Ct >= 2) {
                add_t3(Ta[0], dTa[0], Ta[0], dTa[0], Ta[1], dTa[1]);
                add_t3(Ta[0], dTa[0], Ta[1], dTa[1], Ta[1], dTa[1]);
            }
            for (int b = 0; b < rq; ++b) {
                T Qb[5], dQb[5] = {};
                for (int m = 0; m < 5; ++m) { Qb[m] = Qr_ptr[((size_t)i * 5 + m) * rq + b]; if (tangent) dQb[m] = Qr_ptr[(((size_t)N + i) * 5 + m) * rq + b]; }
                for (int a = 0; a < Ct; ++a) {
                    add_t3(Qb, dQb, Ta[a], dTa[a], Ta[a], dTa[a]);
                    add_t3(Qb, dQb, Qb, dQb, Ta[a], dTa[a]);
                }
            }
        }
    }
    Eml[(size_t)(tangent ? N : 0) + i] += scale * e;
}

template <typename T>
__global__ void k_b2r_quad_bwd(int N, Dims D, T scale, const T* __restrict__ xm, const T* __restrict__ vs,
                               const T* __restrict__ qs, const T* __restrict__ vr, const T* __restrict__ qr,
                               const T* __restrict__ rphi, const T* __restrict__ rE,
                               const T* __restrict__ rT, const T* __restrict__ pol,
                               const T* __restrict__ al, const T* __restrict__ be, int dual,
                               T* __restrict__ rphib, T* __restrict__ rEb, T* __restrict__ rTb, T* __restrict__ xmb,
                               T* __restrict__ vsb, T* __restrict__ qsb, T* __restrict__ vrb, T* __restrict__ qrb,
                               T* __restrict__ polb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, Cq = D.Cq;
    const int rv = (D.l2_rv > 0) ? D.l2_rv : Cv;
    const int rq = (D.l2_rq > 0) ? D.l2_rq : Cq;
    const int Ct = b2r_ct(Cm, Cv, Cq, D.b2r_efg);
    const int Npol = b2r_npol(Cm, Cv, Cq, D.b2r_x, D.b2r_dq, D.l2_rv, D.l2_rq, D.b2r_efg, D.b2r_t3);
    const T ai = scale * al[i], bi = dual ? (scale * be[i]) : (T)0;
    const T* p0 = pol + (size_t)i * Npol;
    const T* p1 = dual ? (pol + ((size_t)N + i) * Npol) : nullptr;
    const bool use_vr = ((D.b2r_vr || D.l2_rv > 0) && vr && vrb);
    const bool use_qr = ((D.b2r_vr || D.l2_rq > 0) && qr && qrb);
    const T* pr_ptr = use_vr ? vr : vs;
    const T* Qr_ptr = use_qr ? qr : qs;
    T* pb_out0 = polb + (size_t)i * Npol;
    T* pb_out1 = dual ? (polb + ((size_t)N + i) * Npol) : nullptr;
    T phb0[32] = {}, phb1[32] = {}, qb0[32] = {}, qb1[32] = {};
    T Eb0[3][16] = {}, Eb1[3][16] = {}, pb0[3][16] = {}, pb1[3][16] = {};
    T prb0[3][16] = {}, prb1[3][16] = {};
    T Tb0[5][8] = {}, Tb1[5][8] = {}, Qb0[5][8] = {}, Qb1[5][8] = {};
    T Qrb0[5][8] = {}, Qrb1[5][8] = {};
    for (int c = 0; c < Cm; ++c) {
        const T q = xm[(size_t)i * Cm + c], ph = rphi[(size_t)i * Cm + c];
        qb0[c] += (T)0.5 * ai * ph;
        phb0[c] += (T)0.5 * ai * q;
        if (dual) {
            const T dq = xm[((size_t)N + i) * Cm + c], dph = rphi[((size_t)N + i) * Cm + c];
            qb0[c] += (T)0.5 * bi * dph;
            qb1[c] += (T)0.5 * bi * ph;
            phb0[c] += (T)0.5 * bi * dq;
            phb1[c] += (T)0.5 * bi * q;
        }
    }
    for (int k = 0; k < Cv; ++k)
        for (int m = 0; m < 3; ++m) {
            const T p = vs[((size_t)i * 3 + m) * Cv + k], E = rE[((size_t)i * 3 + m) * Cv + k];
            pb0[m][k] += (T)0.5 * ai * E;
            Eb0[m][k] += (T)0.5 * ai * p;
            if (dual) {
                const T dp = vs[(((size_t)N + i) * 3 + m) * Cv + k], dE = rE[(((size_t)N + i) * 3 + m) * Cv + k];
                pb0[m][k] += (T)0.5 * bi * dE;
                pb1[m][k] += (T)0.5 * bi * E;
                Eb0[m][k] += (T)0.5 * bi * dp;
                Eb1[m][k] += (T)0.5 * bi * p;
            }
        }
    for (int k = 0; k < Cq; ++k)
        for (int m = 0; m < 5; ++m) {
            const T Q = qs[((size_t)i * 5 + m) * Cq + k], Tv = rT[((size_t)i * 5 + m) * Cq + k];
            Qb0[m][k] += (T)0.5 * ai * Tv;
            Tb0[m][k] += (T)0.5 * ai * Q;
            if (dual) {
                const T dQ = qs[(((size_t)N + i) * 5 + m) * Cq + k], dTv = rT[(((size_t)N + i) * 5 + m) * Cq + k];
                Qb0[m][k] += (T)0.5 * bi * dTv;
                Qb1[m][k] += (T)0.5 * bi * Tv;
                Tb0[m][k] += (T)0.5 * bi * dQ;
                Tb1[m][k] += (T)0.5 * bi * Q;
            }
        }
    int idx = 0;
    for (int a = 0; a < Cm; ++a)
        for (int b = a; b < Cm; ++b) {
            const T cf = (a == b ? (T)0.005 : (T)0.01);
            const T w = p0[idx], dw = dual ? p1[idx] : (T)0;
            const T pa = rphi[(size_t)i * Cm + a], pb = rphi[(size_t)i * Cm + b];
            const T dpa = dual ? rphi[((size_t)N + i) * Cm + a] : (T)0;
            const T dpb = dual ? rphi[((size_t)N + i) * Cm + b] : (T)0;
            pb_out0[idx] = cf * (ai * pa * pb + bi * (dpa * pb + pa * dpb));
            if (dual) pb_out1[idx] = cf * bi * pa * pb;
            const T aw = cf * (ai * w + bi * dw), bw = cf * bi * w;
            phb0[a] += aw * pb + bw * dpb;
            phb0[b] += aw * pa + bw * dpa;
            if (dual) {
                phb1[a] += bw * pb;
                phb1[b] += bw * pa;
            }
            ++idx;
        }
    for (int a = 0; a < Cv; ++a)
        for (int b = a; b < Cv; ++b) {
            const T cf = (a == b ? (T)0.005 : (T)0.01);
            const T w = p0[idx], dw = dual ? p1[idx] : (T)0;
            const T aw = cf * (ai * w + bi * dw), bw = cf * bi * w;
            T s = (T)0, ds = (T)0;
            for (int m = 0; m < 3; ++m) {
                const T Ea = rE[((size_t)i * 3 + m) * Cv + a], Eb = rE[((size_t)i * 3 + m) * Cv + b];
                const T dEa = dual ? rE[(((size_t)N + i) * 3 + m) * Cv + a] : (T)0;
                const T dEb = dual ? rE[(((size_t)N + i) * 3 + m) * Cv + b] : (T)0;
                s += Ea * Eb;
                if (dual) ds += dEa * Eb + Ea * dEb;
                Eb0[m][a] += aw * Eb + bw * dEb;
                Eb0[m][b] += aw * Ea + bw * dEa;
                if (dual) {
                    Eb1[m][a] += bw * Eb;
                    Eb1[m][b] += bw * Ea;
                }
            }
            pb_out0[idx] = cf * (ai * s + bi * ds);
            if (dual) pb_out1[idx] = cf * bi * s;
            ++idx;
        }
    for (int a = 0; a < rv; ++a)
        for (int b = 0; b < Cv; ++b) {
            const T cf = (T)0.1;
            const T w = p0[idx], dw = dual ? p1[idx] : (T)0;
            const T aw = cf * (ai * w + bi * dw), bw = cf * bi * w;
            T s = (T)0, ds = (T)0;
            for (int m = 0; m < 3; ++m) {
                const T p = pr_ptr[((size_t)i * 3 + m) * rv + a], E = rE[((size_t)i * 3 + m) * Cv + b];
                const T dp = dual ? pr_ptr[(((size_t)N + i) * 3 + m) * rv + a] : (T)0;
                const T dE = dual ? rE[(((size_t)N + i) * 3 + m) * Cv + b] : (T)0;
                s += p * E;
                if (dual) ds += dp * E + p * dE;
                prb0[m][a] += aw * E + bw * dE;
                Eb0[m][b] += aw * p + bw * dp;
                if (dual) {
                    prb1[m][a] += bw * E;
                    Eb1[m][b] += bw * p;
                }
            }
            pb_out0[idx] = cf * (ai * s + bi * ds);
            if (dual) pb_out1[idx] = cf * bi * s;
            ++idx;
        }
    if (D.b2r_x) {
        for (int c = 0; c < Cm; ++c) {
            const T cf = (T)0.1;
            const T w = p0[idx], dw = dual ? p1[idx] : (T)0;
            const T ph = rphi[(size_t)i * Cm + c];
            const T dph = dual ? rphi[((size_t)N + i) * Cm + c] : (T)0;
            pb_out0[idx] = cf * (ai * ph + bi * dph);
            if (dual) pb_out1[idx] = cf * bi * ph;
            phb0[c] += cf * (ai * w + bi * dw);
            if (dual) phb1[c] += cf * bi * w;
            ++idx;
        }
    }
    for (int a = 0; a < Ct; ++a)
        for (int b = a; b < Ct; ++b) {
            const T cf = (a == b ? (T)0.005 : (T)0.01);
            const T w = p0[idx], dw = dual ? p1[idx] : (T)0;
            const T aw = cf * (ai * w + bi * dw), bw = cf * bi * w;
            T s = (T)0, ds = (T)0;
            for (int m = 0; m < 5; ++m) {
                const T Ta = rT[((size_t)i * 5 + m) * Ct + a], Tb = rT[((size_t)i * 5 + m) * Ct + b];
                const T dTa = dual ? rT[(((size_t)N + i) * 5 + m) * Ct + a] : (T)0;
                const T dTb = dual ? rT[(((size_t)N + i) * 5 + m) * Ct + b] : (T)0;
                s += Ta * Tb;
                if (dual) ds += dTa * Tb + Ta * dTb;
                Tb0[m][a] += aw * Tb + bw * dTb;
                Tb0[m][b] += aw * Ta + bw * dTa;
                if (dual) {
                    Tb1[m][a] += bw * Tb;
                    Tb1[m][b] += bw * Ta;
                }
            }
            pb_out0[idx] = cf * (ai * s + bi * ds);
            if (dual) pb_out1[idx] = cf * bi * s;
            ++idx;
        }
    for (int a = 0; a < rq; ++a)
        for (int b = 0; b < Ct; ++b) {
            const T cf = (T)0.1;
            const T w = p0[idx], dw = dual ? p1[idx] : (T)0;
            const T aw = cf * (ai * w + bi * dw), bw = cf * bi * w;
            T s = (T)0, ds = (T)0;
            for (int m = 0; m < 5; ++m) {
                const T Q = Qr_ptr[((size_t)i * 5 + m) * rq + a], Tv = rT[((size_t)i * 5 + m) * Ct + b];
                const T dQ = dual ? Qr_ptr[(((size_t)N + i) * 5 + m) * rq + a] : (T)0;
                const T dTv = dual ? rT[(((size_t)N + i) * 5 + m) * Ct + b] : (T)0;
                s += Q * Tv;
                if (dual) ds += dQ * Tv + Q * dTv;
                Qrb0[m][a] += aw * Tv + bw * dTv;
                Tb0[m][b] += aw * Q + bw * dQ;
                if (dual) {
                    Qrb1[m][a] += bw * Tv;
                    Tb1[m][b] += bw * Q;
                }
            }
            pb_out0[idx] = cf * (ai * s + bi * ds);
            if (dual) pb_out1[idx] = cf * bi * s;
            ++idx;
        }
    auto acc_tri = [&](const T A[3], const T dA[3], const T B[3], const T dB[3], const T C[5], const T dC[5],
                       int ka, bool a_is_E, int kb, bool b_is_E, int kc, bool c_is_T) {
        const T cf = (T)0.01;
        const T w = p0[idx], dw = dual ? p1[idx] : (T)0;
        const T aw = cf * (ai * w + bi * dw), bw = cf * bi * w;
        T sab[5], hcb[3], hca[3];
        eval_s2_ab<T>(A, B, sab);
        eval_half_M<T>(C, B, hcb);
        eval_half_M<T>(C, A, hca);
        T s = (T)0, ds = (T)0;
        for (int m = 0; m < 5; ++m) s += sab[m] * C[m];
        T (*Cb0)[8] = c_is_T ? Tb0 : Qrb0, (*Cb1)[8] = c_is_T ? Tb1 : Qrb1;
        T (*Ab0)[16] = a_is_E ? Eb0 : prb0, (*Ab1)[16] = a_is_E ? Eb1 : prb1;
        T (*Bb0)[16] = b_is_E ? Eb0 : prb0, (*Bb1)[16] = b_is_E ? Eb1 : prb1;
        for (int m = 0; m < 5; ++m) Cb0[m][kc] += aw * sab[m];
        for (int m = 0; m < 3; ++m) { Ab0[m][ka] += aw * hcb[m]; Bb0[m][kb] += aw * hca[m]; }
        if (dual) {
            T sda[5], sdb[5], hdcb[3], hcdb[3], hdca[3], hcda[3];
            eval_s2_ab<T>(dA, B, sda); eval_s2_ab<T>(A, dB, sdb);
            eval_half_M<T>(dC, B, hdcb); eval_half_M<T>(C, dB, hcdb);
            eval_half_M<T>(dC, A, hdca); eval_half_M<T>(C, dA, hcda);
            for (int m = 0; m < 5; ++m) {
                ds += (sda[m] + sdb[m]) * C[m] + sab[m] * dC[m];
                Cb0[m][kc] += bw * (sda[m] + sdb[m]); Cb1[m][kc] += bw * sab[m];
            }
            for (int m = 0; m < 3; ++m) {
                Ab0[m][ka] += bw * (hdcb[m] + hcdb[m]); Ab1[m][ka] += bw * hcb[m];
                Bb0[m][kb] += bw * (hdca[m] + hcda[m]); Bb1[m][kb] += bw * hca[m];
            }
        }
        pb_out0[idx] = cf * (ai * s + bi * ds);
        if (dual) pb_out1[idx] = cf * bi * s;
        ++idx;
    };
    if (D.l2_rv == 0 && D.l2_rq == 0 && !D.b2r_efg) {
        if (D.b2r_dq && Cv > 0 && Cq > 0) {
            for (int a = 0; a < Cv; ++a) {
                T pa[3], dpa[3] = {}, Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) {
                    pa[m] = pr_ptr[((size_t)i * 3 + m) * Cv + a];
                    Ea[m] = rE[((size_t)i * 3 + m) * Cv + a];
                    if (dual) {
                        dpa[m] = pr_ptr[(((size_t)N + i) * 3 + m) * Cv + a];
                        dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a];
                    }
                }
                for (int b = 0; b < Cq; ++b) {
                    T Qb[5], dQb[5] = {}, Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) {
                        Qb[m] = Qr_ptr[((size_t)i * 5 + m) * Cq + b];
                        Tb[m] = rT[((size_t)i * 5 + m) * Cq + b];
                        if (dual) {
                            dQb[m] = Qr_ptr[(((size_t)N + i) * 5 + m) * Cq + b];
                            dTb[m] = rT[(((size_t)N + i) * 5 + m) * Cq + b];
                        }
                    }
                    acc_tri(Ea, dEa, Ea, dEa, Qb, dQb, a, true,  a, true,  b, false);
                    acc_tri(pa, dpa, pa, dpa, Tb, dTb, a, false, a, false, b, true);
                    acc_tri(pa, dpa, Ea, dEa, Tb, dTb, a, false, a, true,  b, true);
                    acc_tri(pa, dpa, Ea, dEa, Qb, dQb, a, false, a, true,  b, false);
                }
            }
        }
    } else if (Cv > 0 && ((D.b2r_dq && Cq > 0) || (Cq == 0 && (rq > 0 || Ct > 0)))) {
        const bool has_T = (D.b2r_dq && Cq > 0) || (Cq == 0 && Ct > 0);
        for (int a = 0; a < Cv; ++a) {
            T Ea[3], dEa[3] = {};
            for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (dual) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
            for (int b = 0; b < rq; ++b) {
                T Qb[5], dQb[5] = {};
                for (int m = 0; m < 5; ++m) { Qb[m] = Qr_ptr[((size_t)i * 5 + m) * rq + b]; if (dual) dQb[m] = Qr_ptr[(((size_t)N + i) * 5 + m) * rq + b]; }
                acc_tri(Ea, dEa, Ea, dEa, Qb, dQb, a, true, a, true, b, false);
            }
        }
        if (has_T) {
            for (int a = 0; a < rv; ++a) {
                T pa[3], dpa[3] = {};
                for (int m = 0; m < 3; ++m) { pa[m] = pr_ptr[((size_t)i * 3 + m) * rv + a]; if (dual) dpa[m] = pr_ptr[(((size_t)N + i) * 3 + m) * rv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (dual) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    acc_tri(pa, dpa, pa, dpa, Tb, dTb, a, false, a, false, b, true);
                }
            }
            for (int a = 0; a < rv; ++a) {
                T pa[3], dpa[3] = {};
                for (int m = 0; m < 3; ++m) { pa[m] = pr_ptr[((size_t)i * 3 + m) * rv + a]; if (dual) dpa[m] = pr_ptr[(((size_t)N + i) * 3 + m) * rv + a]; }
                for (int c = 0; c < Cv; ++c) {
                    T Ec[3], dEc[3] = {};
                    for (int m = 0; m < 3; ++m) { Ec[m] = rE[((size_t)i * 3 + m) * Cv + c]; if (dual) dEc[m] = rE[(((size_t)N + i) * 3 + m) * Cv + c]; }
                    for (int b = 0; b < Ct; ++b) {
                        T Tb[5], dTb[5] = {};
                        for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (dual) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                        acc_tri(pa, dpa, Ec, dEc, Tb, dTb, a, false, c, true, b, true);
                    }
                }
            }
        }
        for (int a = 0; a < rv; ++a) {
            T pa[3], dpa[3] = {};
            for (int m = 0; m < 3; ++m) { pa[m] = pr_ptr[((size_t)i * 3 + m) * rv + a]; if (dual) dpa[m] = pr_ptr[(((size_t)N + i) * 3 + m) * rv + a]; }
            for (int c = 0; c < Cv; ++c) {
                T Ec[3], dEc[3] = {};
                for (int m = 0; m < 3; ++m) { Ec[m] = rE[((size_t)i * 3 + m) * Cv + c]; if (dual) dEc[m] = rE[(((size_t)N + i) * 3 + m) * Cv + c]; }
                for (int b = 0; b < rq; ++b) {
                    T Qb[5], dQb[5] = {};
                    for (int m = 0; m < 5; ++m) { Qb[m] = Qr_ptr[((size_t)i * 5 + m) * rq + b]; if (dual) dQb[m] = Qr_ptr[(((size_t)N + i) * 5 + m) * rq + b]; }
                    acc_tri(pa, dpa, Ec, dEc, Qb, dQb, a, false, c, true, b, false);
                }
            }
        }
        if (D.b2r_efg > 0) {
            for (int a = 0; a < Cv; ++a) {
                T Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (dual) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (dual) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    acc_tri(Ea, dEa, Ea, dEa, Tb, dTb, a, true, a, true, b, true);
                }
            }
        }
    }
    if (D.b2r_t3 > 0) {
        if (!(D.l2_rv == 0 && D.l2_rq == 0 && !D.b2r_efg) && Cq > 0 && D.b2r_dq > 0 && Cv > 0 && D.b2r_efg == 0) {
            for (int a = 0; a < Cv; ++a) {
                T Ea[3], dEa[3] = {};
                for (int m = 0; m < 3; ++m) { Ea[m] = rE[((size_t)i * 3 + m) * Cv + a]; if (dual) dEa[m] = rE[(((size_t)N + i) * 3 + m) * Cv + a]; }
                for (int b = 0; b < Ct; ++b) {
                    T Tb[5], dTb[5] = {};
                    for (int m = 0; m < 5; ++m) { Tb[m] = rT[((size_t)i * 5 + m) * Ct + b]; if (dual) dTb[m] = rT[(((size_t)N + i) * 5 + m) * Ct + b]; }
                    acc_tri(Ea, dEa, Ea, dEa, Tb, dTb, a, true, a, true, b, true);
                }
            }
        }
        if (Ct > 0) {
            auto acc_t3 = [&](const T A[5], const T dA[5], const T B[5], const T dB[5], const T C[5], const T dC[5],
                              int ka, bool a_is_T, int kb, bool b_is_T, int kc, bool c_is_T) {
                const T cf = (T)0.01;
                const T w = p0[idx], dw = dual ? p1[idx] : (T)0;
                const T aw = cf * (ai * w + bi * dw), bw = cf * bi * w;
                const T s = eval_t3_val<T>(A, B, C);
                const T ds = dual ? eval_t3_tan<T>(A, dA, B, dB, C, dC) : (T)0;
                T gA[5], gB[5], gC[5];
                eval_t3_adj<T>(B, C, gA);
                eval_t3_adj<T>(C, A, gB);
                eval_t3_adj<T>(A, B, gC);
                T (*Ab0)[8] = a_is_T ? Tb0 : Qrb0, (*Ab1)[8] = a_is_T ? Tb1 : Qrb1;
                T (*Bb0)[8] = b_is_T ? Tb0 : Qrb0, (*Bb1)[8] = b_is_T ? Tb1 : Qrb1;
                T (*Cb0)[8] = c_is_T ? Tb0 : Qrb0, (*Cb1)[8] = c_is_T ? Tb1 : Qrb1;
                for (int m = 0; m < 5; ++m) {
                    Ab0[m][ka] += aw * gA[m];
                    Bb0[m][kb] += aw * gB[m];
                    Cb0[m][kc] += aw * gC[m];
                }
                if (dual) {
                    T d1[5], d2[5];
                    eval_t3_adj<T>(dB, C, d1); eval_t3_adj<T>(B, dC, d2);
                    for (int m = 0; m < 5; ++m) { Ab0[m][ka] += bw * (d1[m] + d2[m]); Ab1[m][ka] += bw * gA[m]; }
                    eval_t3_adj<T>(dC, A, d1); eval_t3_adj<T>(C, dA, d2);
                    for (int m = 0; m < 5; ++m) { Bb0[m][kb] += bw * (d1[m] + d2[m]); Bb1[m][kb] += bw * gB[m]; }
                    eval_t3_adj<T>(dA, B, d1); eval_t3_adj<T>(A, dB, d2);
                    for (int m = 0; m < 5; ++m) { Cb0[m][kc] += bw * (d1[m] + d2[m]); Cb1[m][kc] += bw * gC[m]; }
                }
                pb_out0[idx] = cf * (ai * s + bi * ds);
                if (dual) pb_out1[idx] = cf * bi * s;
                ++idx;
            };
            T Ta[8][5], dTa[8][5] = {};
            for (int a = 0; a < Ct; ++a)
                for (int m = 0; m < 5; ++m) {
                    Ta[a][m] = rT[((size_t)i * 5 + m) * Ct + a];
                    if (dual) dTa[a][m] = rT[(((size_t)N + i) * 5 + m) * Ct + a];
                }
            for (int a = 0; a < Ct; ++a) acc_t3(Ta[a], dTa[a], Ta[a], dTa[a], Ta[a], dTa[a], a, true, a, true, a, true);
            if (Ct >= 2) {
                acc_t3(Ta[0], dTa[0], Ta[0], dTa[0], Ta[1], dTa[1], 0, true, 0, true, 1, true);
                acc_t3(Ta[0], dTa[0], Ta[1], dTa[1], Ta[1], dTa[1], 0, true, 1, true, 1, true);
            }
            for (int b = 0; b < rq; ++b) {
                T Qb[5], dQb[5] = {};
                for (int m = 0; m < 5; ++m) { Qb[m] = Qr_ptr[((size_t)i * 5 + m) * rq + b]; if (dual) dQb[m] = Qr_ptr[(((size_t)N + i) * 5 + m) * rq + b]; }
                for (int a = 0; a < Ct; ++a) {
                    acc_t3(Qb, dQb, Ta[a], dTa[a], Ta[a], dTa[a], b, false, a, true, a, true);
                    acc_t3(Qb, dQb, Qb, dQb, Ta[a], dTa[a], b, false, b, false, a, true);
                }
            }
        }
    }
    for (int c = 0; c < Cm; ++c) {
        rphib[(size_t)i * Cm + c] = phb0[c];
        xmb[(size_t)i * Cm + c] = qb0[c];
        if (dual) {
            rphib[((size_t)N + i) * Cm + c] = phb1[c];
            xmb[((size_t)N + i) * Cm + c] = qb1[c];
        }
    }
    for (int m = 0; m < 3; ++m) {
        for (int k = 0; k < Cv; ++k) {
            rEb[((size_t)i * 3 + m) * Cv + k] = Eb0[m][k];
            vsb[((size_t)i * 3 + m) * Cv + k] = use_vr ? pb0[m][k] : (pb0[m][k] + prb0[m][k]);
            if (dual) {
                rEb[(((size_t)N + i) * 3 + m) * Cv + k] = Eb1[m][k];
                vsb[(((size_t)N + i) * 3 + m) * Cv + k] = use_vr ? pb1[m][k] : (pb1[m][k] + prb1[m][k]);
            }
        }
        if (use_vr) {
            for (int k = 0; k < rv; ++k) {
                vrb[((size_t)i * 3 + m) * rv + k] = prb0[m][k];
                if (dual) vrb[(((size_t)N + i) * 3 + m) * rv + k] = prb1[m][k];
            }
        }
    }
    for (int m = 0; m < 5; ++m) {
        for (int k = 0; k < Ct; ++k) {
            rTb[((size_t)i * 5 + m) * Ct + k] = Tb0[m][k];
            if (dual) rTb[(((size_t)N + i) * 5 + m) * Ct + k] = Tb1[m][k];
        }
        for (int k = 0; k < Cq; ++k) {
            qsb[((size_t)i * 5 + m) * Cq + k] = use_qr ? Qb0[m][k] : (Qb0[m][k] + Qrb0[m][k]);
            if (dual) qsb[(((size_t)N + i) * 5 + m) * Cq + k] = use_qr ? Qb1[m][k] : (Qb1[m][k] + Qrb1[m][k]);
        }
        if (use_qr) {
            for (int k = 0; k < rq; ++k) {
                qrb[((size_t)i * 5 + m) * rq + k] = Qrb0[m][k];
                if (dual) qrb[(((size_t)N + i) * 5 + m) * rq + k] = Qrb1[m][k];
            }
        }
    }
}

template <typename T>
__global__ void k_b2r_edge_force(int E, Dims D, T rc2, T warp, const int* __restrict__ zsp, const int* __restrict__ rcv,
                                 const int* __restrict__ snd, const T* __restrict__ vec, const T* __restrict__ xm,
                                 const T* __restrict__ vs, const T* __restrict__ qs,
                                 const T* __restrict__ rphib, const T* __restrict__ rEb, const T* __restrict__ rTb,
                                 const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1,
                                 const T* __restrict__ Wdd2, const T* __restrict__ Wsq, const T* __restrict__ Wqq1,
                                 const T* __restrict__ Wqq2, const T* __restrict__ Wdq1, const T* __restrict__ Wdq2,
                                 const T* __restrict__ rQ, const T* __restrict__ rK,
                                 T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const T* ve = vec + 3 * e;
    const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
    if (r >= rc2) return;
    const int Cm = D.Cm, Cv = D.Cv, Cq = D.Cq, nb2 = D.nb2, Dk = D.qk_dim, QK = Cm * Dk;
    const int Ct = b2r_ct(Cm, Cv, Cq, D.b2r_efg);
    const int Cdq = (D.b2r_dq && Cv > 0 && Cq > 0) ? (Cv < Cq ? Cv : Cq) : ((Cq == 0 && D.b2r_efg > 0 && Cv > 0) ? Cv : 0);
    const T inv_sd = Dk > 0 ? ((T)1 / tsqrt((T)Dk)) : (T)0;
    const int i = rcv[e], j = snd[e];
    const int p_idx = b2r_pair(D.b2r_sp, zsp[i], zsp[j], D.S);
    const int p_off = p_idx * nb2;
    const T ir = (T)1 / r;
    const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
    T phi[kMaxNB], dphi[kMaxNB];
    radial<T>(r, rc2, warp, nb2, phi, dphi);
    const bool band_on = (D.b2r_rband > 0.0);
    T phi_b[kMaxNB], dphi_b[kMaxNB];
    if (band_on) {
        T wb, dwb;
        b2r_band_taper<T>(r, (T)D.b2r_rband, (T)D.b2r_band_w, wb, dwb);
        for (int n = 0; n < nb2; ++n) {
            phi_b[n] = wb * phi[n];
            dphi_b[n] = wb * dphi[n] + dwb * phi[n];
        }
    }
    const int z_snd = zsp[j];
    const bool qf = band_on && (((D.b2r_far_qmask >> z_snd) & 1) != 0);
    T s2[5], gs2[5][3];
    if (Ct > 0) eval_s2<T>(u, r, false, true, s2, gs2);
    T s_rad = (T)0, gu[3] = {}, g_s2[3] = {};
    for (int c = 0; c < Cm; ++c) {
        T gw = (T)1;
        if (Dk > 0) {
            const T* qi0 = rQ + (size_t)i * QK + c * Dk;
            const T* kj0 = rK + (size_t)j * QK + c * Dk;
            T s = (T)0;
            for (int d = 0; d < Dk; ++d) s += qi0[d] * kj0[d];
            T gp, gpp;
            b2r_qk_gate<T>(s * inv_sd, gw, gp, gpp);
        }
        const bool tap_s = qf || (band_on && D.b2r_far_cm >= 0 && c >= D.b2r_far_cm);
        const T* __restrict__ ph_s = tap_s ? phi_b : phi;
        const T* __restrict__ dph_s = tap_s ? dphi_b : dphi;
        T dfss = (T)0;
        for (int n = 0; n < nb2; ++n) dfss += Wss[(p_off + n) * Cm + c] * dph_s[n];
        const T phbi = rphib[(size_t)i * Cm + c], qj = xm[(size_t)j * Cm + c];
        s_rad += (gw * dfss) * phbi * qj;
        T Ebi_sv[3] = {}, pj_sv[3] = {}, a_sv = (T)0, b_sv = (T)0;
        const bool tap_v = qf || (band_on && D.b2r_far_cv >= 0 && c >= D.b2r_far_cv);
        if (c < Cv) {
            const T* __restrict__ ph_v = tap_v ? phi_b : phi;
            const T* __restrict__ dph_v = tap_v ? dphi_b : dphi;
            T fsd = (T)0, dfsd = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const int nk = (p_off + n) * Cv + c;
                fsd += Wsd[nk] * ph_v[n];
                dfsd += Wsd[nk] * dph_v[n];
                dfdd1 += Wdd1[nk] * dph_v[n];
                fdd2 += Wdd2[nk] * ph_v[n];
                dfdd2 += Wdd2[nk] * dph_v[n];
            }
            for (int m = 0; m < 3; ++m) {
                Ebi_sv[m] = rEb[((size_t)i * 3 + m) * Cv + c];
                pj_sv[m] = vs[((size_t)j * 3 + m) * Cv + c];
            }
            a_sv = Ebi_sv[0] * u[0] + Ebi_sv[1] * u[1] + Ebi_sv[2] * u[2];
            b_sv = pj_sv[0] * u[0] + pj_sv[1] * u[1] + pj_sv[2] * u[2];
            const T d = Ebi_sv[0] * pj_sv[0] + Ebi_sv[1] * pj_sv[1] + Ebi_sv[2] * pj_sv[2];
            s_rad += gw * (dfsd * (phbi * b_sv - qj * a_sv) + dfdd1 * d + dfdd2 * a_sv * b_sv);
            for (int m = 0; m < 3; ++m)
                gu[m] += gw * (fsd * (phbi * pj_sv[m] - qj * Ebi_sv[m]) + fdd2 * (b_sv * Ebi_sv[m] + a_sv * pj_sv[m]));
        }
        T Tbi_sv[5] = {}, Qj_sv[5] = {}, aq_sv = (T)0, bq_sv = (T)0;
        const bool tap_q = qf || (band_on && D.b2r_far_ct >= 0 && c >= D.b2r_far_ct);
        if (c < Ct) {
            const T* __restrict__ ph_q = tap_q ? phi_b : phi;
            const T* __restrict__ dph_q = tap_q ? dphi_b : dphi;
            T fsq = (T)0, dfsq = (T)0, dfqq1 = (T)0, fqq2 = (T)0, dfqq2 = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const int nk = (p_off + n) * Ct + c;
                fsq += Wsq[nk] * ph_q[n];
                dfsq += Wsq[nk] * dph_q[n];
                if (Cq > 0) {
                    dfqq1 += Wqq1[nk] * dph_q[n];
                    fqq2 += Wqq2[nk] * ph_q[n];
                    dfqq2 += Wqq2[nk] * dph_q[n];
                }
            }
            T dq = (T)0;
            for (int m = 0; m < 5; ++m) {
                Tbi_sv[m] = rTb[((size_t)i * 5 + m) * Ct + c];
                aq_sv += Tbi_sv[m] * s2[m];
                if (Cq > 0) {
                    Qj_sv[m] = qs[((size_t)j * 5 + m) * Cq + c];
                    bq_sv += Qj_sv[m] * s2[m];
                    dq += Tbi_sv[m] * Qj_sv[m];
                }
            }
            s_rad += gw * (dfsq * (phbi * bq_sv + qj * aq_sv) + dfqq1 * dq + dfqq2 * aq_sv * bq_sv);
            for (int m = 0; m < 5; ++m) {
                const T ds2m = gw * (fsq * (phbi * Qj_sv[m] + qj * Tbi_sv[m]) + fqq2 * (aq_sv * Qj_sv[m] + bq_sv * Tbi_sv[m]));
                for (int a = 0; a < 3; ++a) g_s2[a] += ds2m * gs2[m][a];
            }
        }
        if (c < Cdq) {
            const bool tap_dq = tap_v || tap_q;
            const T* __restrict__ ph_dq = tap_dq ? phi_b : phi;
            const T* __restrict__ dph_dq = tap_dq ? dphi_b : dphi;
            T fdq1 = (T)0, dfdq1 = (T)0, fdq2 = (T)0, dfdq2 = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const int nk = (p_off + n) * Cdq + c;
                fdq1 += Wdq1[nk] * ph_dq[n];
                dfdq1 += Wdq1[nk] * dph_dq[n];
                fdq2 += Wdq2[nk] * ph_dq[n];
                dfdq2 += Wdq2[nk] * dph_dq[n];
            }
            T hq[3] = {}, sp[5], htp[3], hqe[3] = {};
            if (Cq > 0) {
                eval_half_M<T>(Qj_sv, u, hq);
                eval_half_M<T>(Qj_sv, Ebi_sv, hqe);
            }
            eval_s2_ab<T>(pj_sv, u, sp);
            eval_half_M<T>(Tbi_sv, pj_sv, htp);
            T t_sp = (T)0; for (int m = 0; m < 5; ++m) t_sp += Tbi_sv[m] * sp[m];
            const T e_hq = (Cq > 0) ? (Ebi_sv[0] * hq[0] + Ebi_sv[1] * hq[1] + Ebi_sv[2] * hq[2]) : (T)0;
            s_rad += gw * (dfdq1 * (t_sp - e_hq) + dfdq2 * (aq_sv * b_sv - a_sv * bq_sv));
            for (int m = 0; m < 3; ++m)
                gu[m] += gw * (fdq1 * (htp[m] - hqe[m]) + fdq2 * (aq_sv * pj_sv[m] - bq_sv * Ebi_sv[m]));
            for (int m = 0; m < 5; ++m) {
                const T ds2m = gw * fdq2 * (b_sv * Tbi_sv[m] - a_sv * Qj_sv[m]);
                for (int a = 0; a < 3; ++a) g_s2[a] += ds2m * gs2[m][a];
            }
        }
    }
    const T gu_u = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
    for (int m = 0; m < 3; ++m) g[3 * e + m] += s_rad * u[m] + ir * (gu[m] - gu_u * u[m]) + g_s2[m];
}

// Adds sender-gather adjoints into xmb/vsb/qsb (which already hold local terms from quad_bwd/inv_bwd), writes rQb/rKb if qk_dim>0, and accumulates gW* when dual==1
template <typename T>
__global__ void k_b2r_field_bwd(int N, Dims D, T rc2, T warp, const int* __restrict__ zsp, const int* __restrict__ row,
                                const int* __restrict__ snd, const T* __restrict__ vec, const T* __restrict__ xm,
                                const T* __restrict__ vs, const T* __restrict__ qs,
                                const T* __restrict__ rphib, const T* __restrict__ rEb, const T* __restrict__ rTb,
                                const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1,
                                const T* __restrict__ Wdd2, const T* __restrict__ Wsq, const T* __restrict__ Wqq1,
                                const T* __restrict__ Wqq2, const T* __restrict__ Wdq1, const T* __restrict__ Wdq2,
                                const T* __restrict__ rQ, const T* __restrict__ rK,
                                int dual, const T* __restrict__ v,
                                const T* __restrict__ eps, const int* __restrict__ afr,
                                T* __restrict__ xmb, T* __restrict__ vsb, T* __restrict__ qsb,
                                T* __restrict__ rQb, T* __restrict__ rKb,
                                T* __restrict__ gWss, T* __restrict__ gWsd, T* __restrict__ gWdd1, T* __restrict__ gWdd2,
                                T* __restrict__ gWsq, T* __restrict__ gWqq1, T* __restrict__ gWqq2,
                                T* __restrict__ gWdq1, T* __restrict__ gWdq2) {
    extern __shared__ unsigned char smem_raw[];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int Cm = D.Cm, Cv = D.Cv, Cq = D.Cq, nb2 = D.nb2, Dk = D.qk_dim, QK = Cm * Dk;
    const int Ct = b2r_ct(Cm, Cv, Cq, D.b2r_efg);
    const int Cdq = (D.b2r_dq && Cv > 0 && Cq > 0) ? (Cv < Cq ? Cv : Cq) : ((Cq == 0 && D.b2r_efg > 0 && Cv > 0) ? Cv : 0);
    const int Sp = b2r_sp_cnt(D.b2r_sp, D.S);
    const int nss = Sp * nb2 * Cm, nvv = Sp * nb2 * Cv, nsq = Sp * nb2 * Ct, nqq = Sp * nb2 * Cq, ndq = Sp * nb2 * Cdq;
    int nst_s = 0, nst_v = 0, nst_q = 0, nst_dq = 0;
    if (dual) b2r_bwd_smem_cfg<T>(D, nst_s, nst_v, nst_q, nst_dq);
    T* sgWss  = reinterpret_cast<T*>(smem_raw);
    T* sgWsd  = sgWss  + (size_t)nst_s * nss;
    T* sgWdd1 = sgWsd  + (size_t)nst_v * nvv;
    T* sgWdd2 = sgWdd1 + (size_t)nst_v * nvv;
    T* sgWsq  = sgWdd2 + (size_t)nst_v * nvv;
    T* sgWqq1 = sgWsq  + (size_t)nst_q * nsq;
    T* sgWqq2 = sgWqq1 + (size_t)nst_q * nqq;
    T* sgWdq1 = sgWqq2 + (size_t)nst_q * nqq;
    T* sgWdq2 = sgWdq1 + (size_t)nst_dq * ndq;
    if (dual && (nst_s > 0 || nst_v > 0 || nst_q > 0 || nst_dq > 0)) {
        for (int idx = threadIdx.x; idx < nst_s * nss; idx += blockDim.x) sgWss[idx] = (T)0;
        for (int idx = threadIdx.x; idx < nst_v * nvv; idx += blockDim.x) { sgWsd[idx] = (T)0; sgWdd1[idx] = (T)0; sgWdd2[idx] = (T)0; }
        for (int idx = threadIdx.x; idx < nst_q * nsq; idx += blockDim.x) sgWsq[idx] = (T)0;
        for (int idx = threadIdx.x; idx < nst_q * nqq; idx += blockDim.x) { sgWqq1[idx] = (T)0; sgWqq2[idx] = (T)0; }
        for (int idx = threadIdx.x; idx < nst_dq * ndq; idx += blockDim.x) { sgWdq1[idx] = (T)0; sgWdq2[idx] = (T)0; }
        __syncthreads();
    }
    const int off_s = nst_s > 0 ? ((threadIdx.x & (nst_s - 1)) * nss) : 0;
    const int off_v = nst_v > 0 ? ((threadIdx.x & (nst_v - 1)) * nvv) : 0;
    const int off_sq = nst_q > 0 ? ((threadIdx.x & (nst_q - 1)) * nsq) : 0;
    const int off_q = nst_q > 0 ? ((threadIdx.x & (nst_q - 1)) * nqq) : 0;
    const int off_dq = nst_dq > 0 ? ((threadIdx.x & (nst_dq - 1)) * ndq) : 0;
    if (i < N) {
    const int zi = D.b2r_sp ? zsp[i] : 0;
    const T inv_sd = Dk > 0 ? ((T)1 / tsqrt((T)Dk)) : (T)0;
    if (Dk > 0) {
        for (int t = 0; t < QK; ++t) {
            rQb[(size_t)i * QK + t] = (T)0;
            rKb[(size_t)i * QK + t] = (T)0;
            if (dual) {
                rQb[((size_t)N + i) * QK + t] = (T)0;
                rKb[((size_t)N + i) * QK + t] = (T)0;
            }
        }
    }
    const T* ep = dual ? (eps + 9 * afr[i]) : nullptr;
    T qb0[32] = {}, qb1[32] = {};
    T pb0[3][16] = {}, pb1[3][16] = {};
    T Qb0[5][8] = {}, Qb1[5][8] = {};
    const int e0_r2 = row[i], e1_r2 = row_end_rc<T>(e0_r2, row[i + 1], vec, rc2);
    for (int e = e0_r2; e < e1_r2; ++e) {
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        if (r >= rc2) continue;
        const int j = snd[e];
        const int p_idx = b2r_pair(D.b2r_sp, zi, zsp[j], D.S);
        const int p_off = p_idx * nb2;
        const int p_off_ji = b2r_pair(D.b2r_sp, zsp[j], zi, D.S) * nb2;
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc2, warp, nb2, phi, dphi);
        const bool band_on = (D.b2r_rband > 0.0);
        T phi_b[kMaxNB], dphi_b[kMaxNB];
        if (band_on) {
            T wb, dwb;
            b2r_band_taper<T>(r, (T)D.b2r_rband, (T)D.b2r_band_w, wb, dwb);
            for (int n = 0; n < nb2; ++n) {
                phi_b[n] = wb * phi[n];
                dphi_b[n] = wb * dphi[n] + dwb * phi[n];
            }
        }
        const int z_snd_ji = zsp[i], z_snd_ij = zsp[j];
        const bool qf_ji = band_on && (((D.b2r_far_qmask >> z_snd_ji) & 1) != 0);
        const bool qf_ij = band_on && (((D.b2r_far_qmask >> z_snd_ij) & 1) != 0);
        T dr = (T)0, du[3] = {}, w[3] = {};
        if (dual) {
            for (int m = 0; m < 3; ++m)
                w[m] = pair_s<T>(e) * (v[3 * j + m] - v[3 * i + m]) + ep[3 * m] * ve[0] + ep[3 * m + 1] * ve[1] + ep[3 * m + 2] * ve[2];
            dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int m = 0; m < 3; ++m) du[m] = (w[m] - dr * u[m]) * ir;
        }
        T s2[5], gs2[5][3], ds2[5] = {};
        if (Ct > 0) {
            eval_s2<T>(u, r, false, dual != 0, s2, gs2);
            if (dual) {
                for (int m = 0; m < 5; ++m) ds2[m] = gs2[m][0] * w[0] + gs2[m][1] * w[1] + gs2[m][2] * w[2];
            }
        }
        for (int c = 0; c < Cm; ++c) {
            T g_ji = (T)1, gp_ji = (T)0, gpp_ji = (T)0, ds_ji = (T)0, dg_ji = (T)0;
            T g_ij = (T)1, gp_ij = (T)0, gpp_ij = (T)0, ds_ij = (T)0, dg_ij = (T)0;
            if (Dk > 0) {
                const T* qj0 = rQ + (size_t)j * QK + c * Dk;
                const T* ki0 = rK + (size_t)i * QK + c * Dk;
                const T* qi0 = rQ + (size_t)i * QK + c * Dk;
                const T* kj0 = rK + (size_t)j * QK + c * Dk;
                T s_ji = (T)0, s_ij = (T)0;
                for (int d = 0; d < Dk; ++d) {
                    s_ji += qj0[d] * ki0[d];
                    s_ij += qi0[d] * kj0[d];
                }
                b2r_qk_gate<T>(s_ji * inv_sd, g_ji, gp_ji, gpp_ji);
                b2r_qk_gate<T>(s_ij * inv_sd, g_ij, gp_ij, gpp_ij);
                if (dual) {
                    const T* qj1 = rQ + ((size_t)N + j) * QK + c * Dk;
                    const T* ki1 = rK + ((size_t)N + i) * QK + c * Dk;
                    const T* qi1 = rQ + ((size_t)N + i) * QK + c * Dk;
                    const T* kj1 = rK + ((size_t)N + j) * QK + c * Dk;
                    for (int d = 0; d < Dk; ++d) {
                        ds_ji += qj1[d] * ki0[d] + qj0[d] * ki1[d];
                        ds_ij += qi1[d] * kj0[d] + qi0[d] * kj1[d];
                    }
                    ds_ji *= inv_sd;
                    ds_ij *= inv_sd;
                    dg_ji = gp_ji * ds_ji;
                    dg_ij = gp_ij * ds_ij;
                }
            }
            T g0_ji = (T)0, g1_ji = (T)0, g0_ij = (T)0, g1_ij = (T)0;
            const bool tap_s_ji = qf_ji || (band_on && D.b2r_far_cm >= 0 && c >= D.b2r_far_cm);
            const bool tap_s_ij = qf_ij || (band_on && D.b2r_far_cm >= 0 && c >= D.b2r_far_cm);
            const T* __restrict__ ph_s_ji = tap_s_ji ? phi_b : phi;
            const T* __restrict__ dph_s_ji = tap_s_ji ? dphi_b : dphi;
            const T* __restrict__ ph_s_ij = tap_s_ij ? phi_b : phi;
            const T* __restrict__ dph_s_ij = tap_s_ij ? dphi_b : dphi;
            T fss = (T)0, dfss = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const T wv = Wss[(p_off_ji + n) * Cm + c];
                fss += wv * ph_s_ji[n];
                if (dual) dfss += wv * dph_s_ji[n] * dr;
            }
            const T fss_ji = g_ji * fss;
            const T ph0j = rphib[(size_t)j * Cm + c];
            const T ph1j = dual ? rphib[((size_t)N + j) * Cm + c] : (T)0;
            qb0[c] += fss_ji * ph0j;
            if (dual) {
                const T dfss_ji = dg_ji * fss + g_ji * dfss;
                qb0[c] += dfss_ji * ph1j;
                qb1[c] += fss_ji * ph1j;
            }
            const T ph0i = (dual || Dk > 0) ? rphib[(size_t)i * Cm + c] : (T)0;
            const T ph1i = dual ? rphib[((size_t)N + i) * Cm + c] : (T)0;
            const T qj = (dual || Dk > 0) ? xm[(size_t)j * Cm + c] : (T)0;
            const T dqj = dual ? xm[((size_t)N + j) * Cm + c] : (T)0;
            const T qi = (Dk > 0) ? xm[(size_t)i * Cm + c] : (T)0;
            const T dqi = (dual && Dk > 0) ? xm[((size_t)N + i) * Cm + c] : (T)0;
            if (Dk > 0) {
                const T m_ji = fss * qi;
                const T m_ij = fss * qj;
                g0_ji += ph0j * m_ji;
                g0_ij += ph0i * m_ij;
                if (dual) {
                    g0_ji += ph1j * (dfss * qi + fss * dqi);
                    g1_ji += ph1j * m_ji;
                    g0_ij += ph1i * (dfss * qj + fss * dqj);
                    g1_ij += ph1i * m_ij;
                }
            }
            if (dual) {
                for (int n = 0; n < nb2; ++n) {
                    const int ns = (p_off + n) * Cm + c;
                    const T ph = g_ij * ph_s_ij[n];
                    const T dph = dg_ij * ph_s_ij[n] + g_ij * (dph_s_ij[n] * dr);
                    const T gv = ph0i * ph * qj + ph1i * (dph * qj + ph * dqj);
                    if (nst_s > 0) atomicAdd(sgWss + off_s + ns, gv);
                    else atomicAdd(gWss + ns, gv);
                }
            }
            const bool tap_v_ji = qf_ji || (band_on && D.b2r_far_cv >= 0 && c >= D.b2r_far_cv);
            const bool tap_v_ij = qf_ij || (band_on && D.b2r_far_cv >= 0 && c >= D.b2r_far_cv);
            if (c < Cv) {
                const T* __restrict__ ph_v_ji = tap_v_ji ? phi_b : phi;
                const T* __restrict__ dph_v_ji = tap_v_ji ? dphi_b : dphi;
                const T* __restrict__ ph_v_ij = tap_v_ij ? phi_b : phi;
                const T* __restrict__ dph_v_ij = tap_v_ij ? dphi_b : dphi;
                T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
                for (int n = 0; n < nb2; ++n) {
                    const int nk = (p_off_ji + n) * Cv + c;
                    const T ph = ph_v_ji[n];
                    fsd += Wsd[nk] * ph;
                    fdd1 += Wdd1[nk] * ph;
                    fdd2 += Wdd2[nk] * ph;
                    if (dual) {
                        const T dph = dph_v_ji[n] * dr;
                        dfsd += Wsd[nk] * dph;
                        dfdd1 += Wdd1[nk] * dph;
                        dfdd2 += Wdd2[nk] * dph;
                    }
                }
                const T fsd_ji = g_ji * fsd, fdd1_ji = g_ji * fdd1, fdd2_ji = g_ji * fdd2;
                T E0j[3];
                for (int m = 0; m < 3; ++m) E0j[m] = rEb[((size_t)j * 3 + m) * Cv + c];
                const T E0j_u = E0j[0] * u[0] + E0j[1] * u[1] + E0j[2] * u[2];
                qb0[c] += fsd_ji * E0j_u;
                const T cu0 = -fsd_ji * ph0j + fdd2_ji * E0j_u;
                for (int m = 0; m < 3; ++m) pb0[m][c] += cu0 * u[m] + fdd1_ji * E0j[m];
                T E1j[3] = {};
                T E1j_u = (T)0, E1j_du = (T)0;
                if (dual) {
                    const T dfsd_ji = dg_ji * fsd + g_ji * dfsd;
                    const T dfdd1_ji = dg_ji * fdd1 + g_ji * dfdd1;
                    const T dfdd2_ji = dg_ji * fdd2 + g_ji * dfdd2;
                    for (int m = 0; m < 3; ++m) E1j[m] = rEb[(((size_t)N + j) * 3 + m) * Cv + c];
                    E1j_u = E1j[0] * u[0] + E1j[1] * u[1] + E1j[2] * u[2];
                    E1j_du = E1j[0] * du[0] + E1j[1] * du[1] + E1j[2] * du[2];
                    qb0[c] += dfsd_ji * E1j_u + fsd_ji * E1j_du;
                    qb1[c] += fsd_ji * E1j_u;
                    const T cu1 = -fsd_ji * ph1j + fdd2_ji * E1j_u;
                    const T dcu1 = -dfsd_ji * ph1j + dfdd2_ji * E1j_u + fdd2_ji * E1j_du;
                    for (int m = 0; m < 3; ++m) {
                        pb0[m][c] += dcu1 * u[m] + cu1 * du[m] + dfdd1_ji * E1j[m];
                        pb1[m][c] += cu1 * u[m] + fdd1_ji * E1j[m];
                    }
                }
                if (Dk > 0) {
                    T pi[3];
                    for (int m = 0; m < 3; ++m) pi[m] = vs[((size_t)i * 3 + m) * Cv + c];
                    const T bi = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
                    const T mphi_r = -fsd * bi;
                    const T cu_r = fsd * qi + fdd2 * bi;
                    const T E0j_pi = E0j[0] * pi[0] + E0j[1] * pi[1] + E0j[2] * pi[2];
                    g0_ji += ph0j * mphi_r + cu_r * E0j_u + fdd1 * E0j_pi;
                    if (dual) {
                        T dpi[3];
                        for (int m = 0; m < 3; ++m) dpi[m] = vs[(((size_t)N + i) * 3 + m) * Cv + c];
                        const T dbi = dpi[0] * u[0] + dpi[1] * u[1] + dpi[2] * u[2] + pi[0] * du[0] + pi[1] * du[1] + pi[2] * du[2];
                        const T dmphi_r = -(dfsd * bi + fsd * dbi);
                        const T dcu_r = dfsd * qi + fsd * dqi + dfdd2 * bi + fdd2 * dbi;
                        const T E1j_pi = E1j[0] * pi[0] + E1j[1] * pi[1] + E1j[2] * pi[2];
                        const T E1j_dpi = E1j[0] * dpi[0] + E1j[1] * dpi[1] + E1j[2] * dpi[2];
                        g0_ji += ph1j * dmphi_r + dcu_r * E1j_u + cu_r * E1j_du + dfdd1 * E1j_pi + fdd1 * E1j_dpi;
                        g1_ji += ph1j * mphi_r + cu_r * E1j_u + fdd1 * E1j_pi;
                    }
                }
                if (dual || Dk > 0) {
                    T E0i[3], pj[3];
                    for (int m = 0; m < 3; ++m) {
                        E0i[m] = rEb[((size_t)i * 3 + m) * Cv + c];
                        pj[m] = vs[((size_t)j * 3 + m) * Cv + c];
                    }
                    const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
                    const T E0i_u = E0i[0] * u[0] + E0i[1] * u[1] + E0i[2] * u[2];
                    const T E0i_pj = E0i[0] * pj[0] + E0i[1] * pj[1] + E0i[2] * pj[2];
                    if (Dk > 0) {
                        const T mphi_f = fsd * b;
                        const T cu_f = -fsd * qj + fdd2 * b;
                        g0_ij += ph0i * mphi_f + cu_f * E0i_u + fdd1 * E0i_pj;
                    }
                    if (dual) {
                        T E1i[3], dpj[3];
                        for (int m = 0; m < 3; ++m) {
                            E1i[m] = rEb[(((size_t)N + i) * 3 + m) * Cv + c];
                            dpj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + c];
                        }
                        const T db = dpj[0] * u[0] + dpj[1] * u[1] + dpj[2] * u[2] + pj[0] * du[0] + pj[1] * du[1] + pj[2] * du[2];
                        const T E1i_u = E1i[0] * u[0] + E1i[1] * u[1] + E1i[2] * u[2];
                        const T E1i_du = E1i[0] * du[0] + E1i[1] * du[1] + E1i[2] * du[2];
                        const T E1i_pj = E1i[0] * pj[0] + E1i[1] * pj[1] + E1i[2] * pj[2];
                        const T E1i_dpj = E1i[0] * dpj[0] + E1i[1] * dpj[1] + E1i[2] * dpj[2];
                        if (Dk > 0) {
                            const T mphi_f = fsd * b;
                            const T dmphi_f = dfsd * b + fsd * db;
                            const T cu_f = -fsd * qj + fdd2 * b;
                            const T dcu_f = -(dfsd * qj + fsd * dqj) + dfdd2 * b + fdd2 * db;
                            g0_ij += ph1i * dmphi_f + dcu_f * E1i_u + cu_f * E1i_du + dfdd1 * E1i_pj + fdd1 * E1i_dpj;
                            g1_ij += ph1i * mphi_f + cu_f * E1i_u + fdd1 * E1i_pj;
                        }
                        for (int n = 0; n < nb2; ++n) {
                            const int nk = (p_off + n) * Cv + c;
                            const T ph = g_ij * ph_v_ij[n];
                            const T dph = dg_ij * ph_v_ij[n] + g_ij * (dph_v_ij[n] * dr);
                            const T gsd = ph0i * ph * b + ph1i * (dph * b + ph * db)
                                        - ph * qj * E0i_u - ((dph * qj + ph * dqj) * E1i_u + ph * qj * E1i_du);
                            const T gdd1 = ph * E0i_pj + dph * E1i_pj + ph * E1i_dpj;
                            const T gdd2 = ph * b * E0i_u + (dph * b + ph * db) * E1i_u + ph * b * E1i_du;
                            if (nst_v > 0) {
                                atomicAdd(sgWsd + off_v + nk, gsd);
                                atomicAdd(sgWdd1 + off_v + nk, gdd1);
                                atomicAdd(sgWdd2 + off_v + nk, gdd2);
                            } else {
                                atomicAdd(gWsd + nk, gsd);
                                atomicAdd(gWdd1 + nk, gdd1);
                                atomicAdd(gWdd2 + nk, gdd2);
                            }
                        }
                    }
                }
            }
            const bool tap_q_ji = qf_ji || (band_on && D.b2r_far_ct >= 0 && c >= D.b2r_far_ct);
            const bool tap_q_ij = qf_ij || (band_on && D.b2r_far_ct >= 0 && c >= D.b2r_far_ct);
            if (c < Ct) {
                const T* __restrict__ ph_q_ji = tap_q_ji ? phi_b : phi;
                const T* __restrict__ dph_q_ji = tap_q_ji ? dphi_b : dphi;
                const T* __restrict__ ph_q_ij = tap_q_ij ? phi_b : phi;
                const T* __restrict__ dph_q_ij = tap_q_ij ? dphi_b : dphi;
                T fsq = (T)0, dfsq = (T)0, fqq1 = (T)0, dfqq1 = (T)0, fqq2 = (T)0, dfqq2 = (T)0;
                for (int n = 0; n < nb2; ++n) {
                    const int nk = (p_off_ji + n) * Ct + c;
                    const T ph = ph_q_ji[n];
                    fsq += Wsq[nk] * ph;
                    if (Cq > 0) { fqq1 += Wqq1[nk] * ph; fqq2 += Wqq2[nk] * ph; }
                    if (dual) {
                        const T dph = dph_q_ji[n] * dr;
                        dfsq += Wsq[nk] * dph;
                        if (Cq > 0) { dfqq1 += Wqq1[nk] * dph; dfqq2 += Wqq2[nk] * dph; }
                    }
                }
                const T fsq_ji = g_ji * fsq, fqq1_ji = g_ji * fqq1, fqq2_ji = g_ji * fqq2;
                T T0j[5];
                T T0j_s2 = (T)0;
                for (int m = 0; m < 5; ++m) {
                    T0j[m] = rTb[((size_t)j * 5 + m) * Ct + c];
                    T0j_s2 += T0j[m] * s2[m];
                }
                qb0[c] += fsq_ji * T0j_s2;
                if (Cq > 0) {
                    const T cuq0 = fsq_ji * ph0j + fqq2_ji * T0j_s2;
                    for (int m = 0; m < 5; ++m) Qb0[m][c] += cuq0 * s2[m] + fqq1_ji * T0j[m];
                }
                T T1j[5] = {};
                T T1j_s2 = (T)0, T1j_ds2 = (T)0;
                if (dual) {
                    const T dfsq_ji = dg_ji * fsq + g_ji * dfsq;
                    const T dfqq1_ji = dg_ji * fqq1 + g_ji * dfqq1;
                    const T dfqq2_ji = dg_ji * fqq2 + g_ji * dfqq2;
                    for (int m = 0; m < 5; ++m) {
                        T1j[m] = rTb[(((size_t)N + j) * 5 + m) * Ct + c];
                        T1j_s2 += T1j[m] * s2[m];
                        T1j_ds2 += T1j[m] * ds2[m];
                    }
                    qb0[c] += dfsq_ji * T1j_s2 + fsq_ji * T1j_ds2;
                    qb1[c] += fsq_ji * T1j_s2;
                    if (Cq > 0) {
                        const T cuq1 = fsq_ji * ph1j + fqq2_ji * T1j_s2;
                        const T dcuq1 = dfsq_ji * ph1j + dfqq2_ji * T1j_s2 + fqq2_ji * T1j_ds2;
                        for (int m = 0; m < 5; ++m) {
                            Qb0[m][c] += dcuq1 * s2[m] + cuq1 * ds2[m] + dfqq1_ji * T1j[m];
                            Qb1[m][c] += cuq1 * s2[m] + fqq1_ji * T1j[m];
                        }
                    }
                }
                if (Dk > 0 && Cq > 0) {
                    T Qi[5];
                    T biq = (T)0, T0j_Qi = (T)0;
                    for (int m = 0; m < 5; ++m) {
                        Qi[m] = qs[((size_t)i * 5 + m) * Cq + c];
                        biq += Qi[m] * s2[m];
                        T0j_Qi += T0j[m] * Qi[m];
                    }
                    const T mphi_rq = fsq * biq;
                    const T cu_rq = fsq * qi + fqq2 * biq;
                    g0_ji += ph0j * mphi_rq + cu_rq * T0j_s2 + fqq1 * T0j_Qi;
                    if (dual) {
                        T dQi[5];
                        T dbiq = (T)0, T1j_Qi = (T)0, T1j_dQi = (T)0;
                        for (int m = 0; m < 5; ++m) {
                            dQi[m] = qs[(((size_t)N + i) * 5 + m) * Cq + c];
                            dbiq += dQi[m] * s2[m] + Qi[m] * ds2[m];
                            T1j_Qi += T1j[m] * Qi[m];
                            T1j_dQi += T1j[m] * dQi[m];
                        }
                        const T dmphi_rq = dfsq * biq + fsq * dbiq;
                        const T dcu_rq = dfsq * qi + fsq * dqi + dfqq2 * biq + fqq2 * dbiq;
                        g0_ji += ph1j * dmphi_rq + dcu_rq * T1j_s2 + cu_rq * T1j_ds2 + dfqq1 * T1j_Qi + fqq1 * T1j_dQi;
                        g1_ji += ph1j * mphi_rq + cu_rq * T1j_s2 + fqq1 * T1j_Qi;
                    }
                }
                if (dual || (Dk > 0 && Cq > 0)) {
                    T T0i[5], Qj[5] = {};
                    T bq = (T)0, T0i_s2 = (T)0, T0i_Qj = (T)0;
                    for (int m = 0; m < 5; ++m) {
                        T0i[m] = rTb[((size_t)i * 5 + m) * Ct + c];
                        T0i_s2 += T0i[m] * s2[m];
                        if (Cq > 0) {
                            Qj[m] = qs[((size_t)j * 5 + m) * Cq + c];
                            bq += Qj[m] * s2[m];
                            T0i_Qj += T0i[m] * Qj[m];
                        }
                    }
                    if (Dk > 0 && Cq > 0) {
                        const T mphi_fq = fsq * bq;
                        const T cu_fq = fsq * qj + fqq2 * bq;
                        g0_ij += ph0i * mphi_fq + cu_fq * T0i_s2 + fqq1 * T0i_Qj;
                    }
                    if (dual) {
                        T T1i[5], dQj[5] = {};
                        T dbq = (T)0, T1i_s2 = (T)0, T1i_ds2 = (T)0, T1i_Qj = (T)0, T1i_dQj = (T)0;
                        for (int m = 0; m < 5; ++m) {
                            T1i[m] = rTb[(((size_t)N + i) * 5 + m) * Ct + c];
                            T1i_s2 += T1i[m] * s2[m];
                            T1i_ds2 += T1i[m] * ds2[m];
                            if (Cq > 0) {
                                dQj[m] = qs[(((size_t)N + j) * 5 + m) * Cq + c];
                                dbq += dQj[m] * s2[m] + Qj[m] * ds2[m];
                                T1i_Qj += T1i[m] * Qj[m];
                                T1i_dQj += T1i[m] * dQj[m];
                            }
                        }
                        if (Dk > 0 && Cq > 0) {
                            const T mphi_fq = fsq * bq;
                            const T dmphi_fq = dfsq * bq + fsq * dbq;
                            const T cu_fq = fsq * qj + fqq2 * bq;
                            const T dcu_fq = dfsq * qj + fsq * dqj + dfqq2 * bq + fqq2 * dbq;
                            g0_ij += ph1i * dmphi_fq + dcu_fq * T1i_s2 + cu_fq * T1i_ds2 + dfqq1 * T1i_Qj + fqq1 * T1i_dQj;
                            g1_ij += ph1i * mphi_fq + cu_fq * T1i_s2 + fqq1 * T1i_Qj;
                        }
                        for (int n = 0; n < nb2; ++n) {
                            const int nk = (p_off + n) * Ct + c;
                            const T ph = g_ij * ph_q_ij[n];
                            const T dph = dg_ij * ph_q_ij[n] + g_ij * (dph_q_ij[n] * dr);
                            const T gsq = ph0i * ph * bq + ph1i * (dph * bq + ph * dbq)
                                        + ph * qj * T0i_s2 + (dph * qj + ph * dqj) * T1i_s2 + ph * qj * T1i_ds2;
                            if (nst_q > 0) atomicAdd(sgWsq + off_sq + nk, gsq);
                            else atomicAdd(gWsq + nk, gsq);
                            if (Cq > 0) {
                                const T gqq1 = ph * T0i_Qj + dph * T1i_Qj + ph * T1i_dQj;
                                const T gqq2 = ph * bq * T0i_s2 + (dph * bq + ph * dbq) * T1i_s2 + ph * bq * T1i_ds2;
                                if (nst_q > 0) {
                                    atomicAdd(sgWqq1 + off_q + nk, gqq1);
                                    atomicAdd(sgWqq2 + off_q + nk, gqq2);
                                } else {
                                    atomicAdd(gWqq1 + nk, gqq1);
                                    atomicAdd(gWqq2 + nk, gqq2);
                                }
                            }
                        }
                    }
                }
            }
            if (c < Cdq) {
                const bool tap_dq_ji = tap_v_ji || tap_q_ji;
                const bool tap_dq_ij = tap_v_ij || tap_q_ij;
                const T* __restrict__ ph_dq_ji = tap_dq_ji ? phi_b : phi;
                const T* __restrict__ dph_dq_ji = tap_dq_ji ? dphi_b : dphi;
                const T* __restrict__ ph_dq_ij = tap_dq_ij ? phi_b : phi;
                const T* __restrict__ dph_dq_ij = tap_dq_ij ? dphi_b : dphi;
                T fdq1 = (T)0, dfdq1 = (T)0, fdq2 = (T)0, dfdq2 = (T)0;
                for (int n = 0; n < nb2; ++n) {
                    const int nk = (p_off_ji + n) * Cdq + c;
                    const T ph = ph_dq_ji[n];
                    fdq1 += Wdq1[nk] * ph;
                    fdq2 += Wdq2[nk] * ph;
                    if (dual) {
                        const T dph = dph_dq_ji[n] * dr;
                        dfdq1 += Wdq1[nk] * dph;
                        dfdq2 += Wdq2[nk] * dph;
                    }
                }
                const T fdq1_ji = g_ji * fdq1, fdq2_ji = g_ji * fdq2;
                T E0j[3] = {}, T0j[5];
                if (Cq > 0) for (int m = 0; m < 3; ++m) E0j[m] = rEb[((size_t)j * 3 + m) * Cv + c];
                T T0j_s2 = (T)0;
                for (int m = 0; m < 5; ++m) { T0j[m] = rTb[((size_t)j * 5 + m) * Ct + c]; T0j_s2 += T0j[m] * s2[m]; }
                const T E0j_u = E0j[0] * u[0] + E0j[1] * u[1] + E0j[2] * u[2];
                T ht0j[3], se0j[5] = {};
                eval_half_M<T>(T0j, u, ht0j);
                if (Cq > 0) eval_s2_ab<T>(E0j, u, se0j);
                for (int m = 0; m < 3; ++m) pb0[m][c] -= fdq1_ji * ht0j[m] + fdq2_ji * T0j_s2 * u[m];
                if (Cq > 0) for (int m = 0; m < 5; ++m) Qb0[m][c] += fdq1_ji * se0j[m] + fdq2_ji * E0j_u * s2[m];
                if (dual) {
                    const T dfdq1_ji = dg_ji * fdq1 + g_ji * dfdq1;
                    const T dfdq2_ji = dg_ji * fdq2 + g_ji * dfdq2;
                    T E1j[3] = {}, T1j[5];
                    if (Cq > 0) for (int m = 0; m < 3; ++m) E1j[m] = rEb[(((size_t)N + j) * 3 + m) * Cv + c];
                    T T1j_s2 = (T)0, T1j_ds2 = (T)0;
                    for (int m = 0; m < 5; ++m) {
                        T1j[m] = rTb[(((size_t)N + j) * 5 + m) * Ct + c];
                        T1j_s2 += T1j[m] * s2[m];
                        T1j_ds2 += T1j[m] * ds2[m];
                    }
                    const T E1j_u = E1j[0] * u[0] + E1j[1] * u[1] + E1j[2] * u[2];
                    const T E1j_du = E1j[0] * du[0] + E1j[1] * du[1] + E1j[2] * du[2];
                    T ht1j[3], ht1j_du[3], se1j[5] = {}, se1j_du[5] = {};
                    eval_half_M<T>(T1j, u, ht1j); eval_half_M<T>(T1j, du, ht1j_du);
                    if (Cq > 0) { eval_s2_ab<T>(E1j, u, se1j); eval_s2_ab<T>(E1j, du, se1j_du); }
                    const T d_f2ts = dfdq2_ji * T1j_s2 + fdq2_ji * T1j_ds2;
                    const T d_f2eu = dfdq2_ji * E1j_u  + fdq2_ji * E1j_du;
                    for (int m = 0; m < 3; ++m) {
                        pb0[m][c] -= dfdq1_ji * ht1j[m] + fdq1_ji * ht1j_du[m] + d_f2ts * u[m] + fdq2_ji * T1j_s2 * du[m];
                        pb1[m][c] -= fdq1_ji * ht1j[m] + fdq2_ji * T1j_s2 * u[m];
                    }
                    if (Cq > 0) {
                        for (int m = 0; m < 5; ++m) {
                            Qb0[m][c] += dfdq1_ji * se1j[m] + fdq1_ji * se1j_du[m] + d_f2eu * s2[m] + fdq2_ji * E1j_u * ds2[m];
                            Qb1[m][c] += fdq1_ji * se1j[m] + fdq2_ji * E1j_u * s2[m];
                        }
                    }
                    T E0i[3] = {}, E1i[3] = {}, pj[3], dpj[3], T0i[5], T1i[5], Qj[5] = {}, dQj[5] = {};
                    for (int m = 0; m < 3; ++m) {
                        if (Cq > 0) {
                            E0i[m] = rEb[((size_t)i * 3 + m) * Cv + c];
                            E1i[m] = rEb[(((size_t)N + i) * 3 + m) * Cv + c];
                        }
                        pj[m]  = vs[((size_t)j * 3 + m) * Cv + c];
                        dpj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + c];
                    }
                    T bq = (T)0, dbq = (T)0, T0i_s2 = (T)0, T1i_s2 = (T)0, T1i_ds2 = (T)0;
                    for (int m = 0; m < 5; ++m) {
                        T0i[m] = rTb[((size_t)i * 5 + m) * Ct + c];
                        T1i[m] = rTb[(((size_t)N + i) * 5 + m) * Ct + c];
                        if (Cq > 0) {
                            Qj[m]  = qs[((size_t)j * 5 + m) * Cq + c];
                            dQj[m] = qs[(((size_t)N + j) * 5 + m) * Cq + c];
                            bq += Qj[m] * s2[m];
                            dbq += dQj[m] * s2[m] + Qj[m] * ds2[m];
                        }
                        T0i_s2 += T0i[m] * s2[m];
                        T1i_s2 += T1i[m] * s2[m];
                        T1i_ds2 += T1i[m] * ds2[m];
                    }
                    const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
                    const T db = dpj[0] * u[0] + dpj[1] * u[1] + dpj[2] * u[2] + pj[0] * du[0] + pj[1] * du[1] + pj[2] * du[2];
                    const T E0i_u = E0i[0] * u[0] + E0i[1] * u[1] + E0i[2] * u[2];
                    const T E1i_u = E1i[0] * u[0] + E1i[1] * u[1] + E1i[2] * u[2];
                    const T E1i_du = E1i[0] * du[0] + E1i[1] * du[1] + E1i[2] * du[2];
                    T hq[3] = {}, hq_dq[3] = {}, hq_du[3] = {}, sp[5], sp_dp[5], sp_du[5];
                    if (Cq > 0) { eval_half_M<T>(Qj, u, hq); eval_half_M<T>(dQj, u, hq_dq); eval_half_M<T>(Qj, du, hq_du); }
                    eval_s2_ab<T>(pj, u, sp);  eval_s2_ab<T>(dpj, u, sp_dp);  eval_s2_ab<T>(pj, du, sp_du);
                    T S1_0 = (T)0, S1_1 = (T)0, dS1_1 = (T)0;
                    for (int m = 0; m < 5; ++m) {
                        S1_0  += T0i[m] * sp[m];
                        S1_1  += T1i[m] * sp[m];
                        dS1_1 += T1i[m] * (sp_dp[m] + sp_du[m]);
                    }
                    if (Cq > 0) {
                        for (int m = 0; m < 3; ++m) {
                            S1_0  -= E0i[m] * hq[m];
                            S1_1  -= E1i[m] * hq[m];
                            dS1_1 -= E1i[m] * (hq_dq[m] + hq_du[m]);
                        }
                    }
                    const T S2_0  = T0i_s2 * b - E0i_u * bq;
                    const T S2_1  = T1i_s2 * b - E1i_u * bq;
                    const T dS2_1 = (T1i_ds2 * b + T1i_s2 * db) - (E1i_du * bq + E1i_u * dbq);
                    for (int n = 0; n < nb2; ++n) {
                        const int nk = (p_off + n) * Cdq + c;
                        const T ph = g_ij * ph_dq_ij[n];
                        const T dph = dg_ij * ph_dq_ij[n] + g_ij * (dph_dq_ij[n] * dr);
                        const T gdq1 = ph * S1_0 + dph * S1_1 + ph * dS1_1;
                        const T gdq2 = ph * S2_0 + dph * S2_1 + ph * dS2_1;
                        if (nst_dq > 0) {
                            atomicAdd(sgWdq1 + off_dq + nk, gdq1);
                            atomicAdd(sgWdq2 + off_dq + nk, gdq2);
                        } else {
                            atomicAdd(gWdq1 + nk, gdq1);
                            atomicAdd(gWdq2 + nk, gdq2);
                        }
                    }
                }
            }
            if (Dk > 0) {
                const T s0_ji = (g0_ji * gp_ji + (dual ? g1_ji * gpp_ji * ds_ji : (T)0)) * inv_sd;
                const T s1_ji = dual ? (g1_ji * gp_ji * inv_sd) : (T)0;
                const T s0_ij = (g0_ij * gp_ij + (dual ? g1_ij * gpp_ij * ds_ij : (T)0)) * inv_sd;
                const T s1_ij = dual ? (g1_ij * gp_ij * inv_sd) : (T)0;
                const T* qj0 = rQ + (size_t)j * QK + c * Dk;
                const T* kj0 = rK + (size_t)j * QK + c * Dk;
                T* kb0 = rKb + (size_t)i * QK + c * Dk;
                T* qb0_p = rQb + (size_t)i * QK + c * Dk;
                if (!dual) {
                    for (int d = 0; d < Dk; ++d) {
                        kb0[d] += s0_ji * qj0[d];
                        qb0_p[d] += s0_ij * kj0[d];
                    }
                } else {
                    const T* qj1 = rQ + ((size_t)N + j) * QK + c * Dk;
                    const T* kj1 = rK + ((size_t)N + j) * QK + c * Dk;
                    T* kb1 = rKb + ((size_t)N + i) * QK + c * Dk;
                    T* qb1_p = rQb + ((size_t)N + i) * QK + c * Dk;
                    for (int d = 0; d < Dk; ++d) {
                        kb0[d] += s0_ji * qj0[d] + s1_ji * qj1[d];
                        kb1[d] += s1_ji * qj0[d];
                        qb0_p[d] += s0_ij * kj0[d] + s1_ij * kj1[d];
                        qb1_p[d] += s1_ij * kj0[d];
                    }
                }
            }
        }
    }
    for (int c = 0; c < Cm; ++c) {
        xmb[(size_t)i * Cm + c] += qb0[c];
        if (dual) xmb[((size_t)N + i) * Cm + c] += qb1[c];
    }
    for (int m = 0; m < 3; ++m)
        for (int k = 0; k < Cv; ++k) {
            vsb[((size_t)i * 3 + m) * Cv + k] += pb0[m][k];
            if (dual) vsb[(((size_t)N + i) * 3 + m) * Cv + k] += pb1[m][k];
        }
    for (int m = 0; m < 5; ++m)
        for (int k = 0; k < Cq; ++k) {
            qsb[((size_t)i * 5 + m) * Cq + k] += Qb0[m][k];
            if (dual) qsb[(((size_t)N + i) * 5 + m) * Cq + k] += Qb1[m][k];
        }
    }
    if (dual && (nst_s > 0 || nst_v > 0 || nst_q > 0 || nst_dq > 0)) {
        __syncthreads();
        if (nst_s > 0) {
            for (int idx = threadIdx.x; idx < nss; idx += blockDim.x) {
                T s = (T)0;
                for (int b = 0; b < nst_s; ++b) s += sgWss[b * nss + idx];
                atomicAdd(gWss + idx, s);
            }
        }
        if (nst_v > 0) {
            for (int idx = threadIdx.x; idx < nvv; idx += blockDim.x) {
                T s1 = (T)0, s2 = (T)0, s3 = (T)0;
                for (int b = 0; b < nst_v; ++b) { s1 += sgWsd[b * nvv + idx]; s2 += sgWdd1[b * nvv + idx]; s3 += sgWdd2[b * nvv + idx]; }
                atomicAdd(gWsd + idx, s1);
                atomicAdd(gWdd1 + idx, s2);
                atomicAdd(gWdd2 + idx, s3);
            }
        }
        if (nst_q > 0) {
            for (int idx = threadIdx.x; idx < nsq; idx += blockDim.x) {
                T s1 = (T)0;
                for (int b = 0; b < nst_q; ++b) s1 += sgWsq[b * nsq + idx];
                atomicAdd(gWsq + idx, s1);
            }
            for (int idx = threadIdx.x; idx < nqq; idx += blockDim.x) {
                T s2 = (T)0, s3 = (T)0;
                for (int b = 0; b < nst_q; ++b) { s2 += sgWqq1[b * nqq + idx]; s3 += sgWqq2[b * nqq + idx]; }
                atomicAdd(gWqq1 + idx, s2);
                atomicAdd(gWqq2 + idx, s3);
            }
        }
        if (nst_dq > 0) {
            for (int idx = threadIdx.x; idx < ndq; idx += blockDim.x) {
                T s1 = (T)0, s2 = (T)0;
                for (int b = 0; b < nst_dq; ++b) { s1 += sgWdq1[b * ndq + idx]; s2 += sgWdq2[b * ndq + idx]; }
                atomicAdd(gWdq1 + idx, s1);
                atomicAdd(gWdq2 + idx, s2);
            }
        }
    }
}

// ============================================================================== FMR-3 Part B: Equivariant Multipole Relay
// Contracts Pass-1 fields (rphi0, rE0) via smooth O(3)-equivariant maps (tanh scalars + u / sqrt(1+|u|^2) vectors)
// into Pass-2 sender slots (xm1, vs1), then combines Pass-1 + Pass-2 fields on kept relay channels.
template <typename T>
__global__ void k_b2r_relay_fwd(int N, Dims D, const int* __restrict__ zsp,
                                const T* __restrict__ rphi0, const T* __restrict__ rE0,
                                const T* __restrict__ Wrels, const T* __restrict__ Wrelv,
                                T* __restrict__ xm1, T* __restrict__ vs1, int tangent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, Cmr = D.b2r_cm_rel, Cvr = D.b2r_cv_rel;
    const int z = zsp[i];
    const size_t ofs = tangent ? (size_t)N : 0;
    const bool qf = (D.b2r_rband > 0.0) && (((D.b2r_far_qmask >> z) & 1) != 0);
    if (qf) {
        for (int c = 0; c < Cm; ++c) xm1[(ofs + i) * Cm + c] = (T)0;
        if (Cvr > 0)
            for (int m = 0; m < 3; ++m)
                for (int c = 0; c < Cv; ++c) vs1[((ofs + i) * 3 + m) * Cv + c] = (T)0;
        return;
    }
    const T* Wr_s = Wrels + (size_t)z * Cmr * Cm;
    for (int c = 0; c < Cmr; ++c) {
        T acc = (T)0;
        for (int k = 0; k < Cm; ++k) {
            const T x = rphi0[(size_t)i * Cm + k];
            const T u = ttanh<T>(x);
            if (!tangent) acc += Wr_s[c * Cm + k] * u;
            else {
                const T up = (T)1 - u * u;
                const T xd = rphi0[((size_t)N + i) * Cm + k];
                acc += Wr_s[c * Cm + k] * (up * xd);
            }
        }
        xm1[(ofs + i) * Cm + c] = acc;
    }
    for (int c = Cmr; c < Cm; ++c) xm1[(ofs + i) * Cm + c] = (T)0;
    if (Cvr > 0) {
        const T* Wr_v = Wrelv + (size_t)z * Cvr * Cv;
        T acc[3][16] = {};
        for (int k = 0; k < Cv; ++k) {
            const T e0 = rE0[((size_t)i * 3 + 0) * Cv + k];
            const T e1 = rE0[((size_t)i * 3 + 1) * Cv + k];
            const T e2 = rE0[((size_t)i * 3 + 2) * Cv + k];
            const T s = (T)1 / tsqrt((T)1 + e0 * e0 + e1 * e1 + e2 * e2);
            T val[3];
            if (!tangent) {
                val[0] = s * e0; val[1] = s * e1; val[2] = s * e2;
            } else {
                const T ed0 = rE0[(((size_t)N + i) * 3 + 0) * Cv + k];
                const T ed1 = rE0[(((size_t)N + i) * 3 + 1) * Cv + k];
                const T ed2 = rE0[(((size_t)N + i) * 3 + 2) * Cv + k];
                const T p = e0 * ed0 + e1 * ed1 + e2 * ed2;
                const T s3p = s * s * s * p;
                val[0] = s * ed0 - s3p * e0;
                val[1] = s * ed1 - s3p * e1;
                val[2] = s * ed2 - s3p * e2;
            }
            for (int c = 0; c < Cvr; ++c) {
                const T w = Wr_v[c * Cv + k];
                acc[0][c] += w * val[0]; acc[1][c] += w * val[1]; acc[2][c] += w * val[2];
            }
        }
        for (int m = 0; m < 3; ++m) {
            for (int c = 0; c < Cvr; ++c) vs1[((ofs + i) * 3 + m) * Cv + c] = acc[m][c];
            for (int c = Cvr; c < Cv; ++c) vs1[((ofs + i) * 3 + m) * Cv + c] = (T)0;
        }
    }
}

template <typename T>
__global__ void k_b2r_relay_bwd(int N, Dims D, const int* __restrict__ zsp,
                                const T* __restrict__ rphi0, const T* __restrict__ rE0,
                                const T* __restrict__ Wrels, const T* __restrict__ Wrelv,
                                const T* __restrict__ xm1b, const T* __restrict__ vs1b,
                                T* __restrict__ rphib, T* __restrict__ rEb,
                                T* __restrict__ gWrels, T* __restrict__ gWrelv, int dual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, Cmr = D.b2r_cm_rel, Cvr = D.b2r_cv_rel;
    const int z = zsp[i];
    if ((D.b2r_rband > 0.0) && (((D.b2r_far_qmask >> z) & 1) != 0)) return;
    const T* Wr_s = Wrels + (size_t)z * Cmr * Cm;
    T* gWr_s = (dual && gWrels) ? (gWrels + (size_t)z * Cmr * Cm) : nullptr;
    for (int k = 0; k < Cm; ++k) {
        const T x = rphi0[(size_t)i * Cm + k];
        const T u = ttanh<T>(x);
        const T up = (T)1 - u * u;
        const T upp = (T)-2 * u * up;
        const T xd = dual ? rphi0[((size_t)N + i) * Cm + k] : (T)0;
        T a0 = (T)0, a1 = (T)0;
        for (int c = 0; c < Cmr; ++c) {
            const T w = Wr_s[c * Cm + k];
            const T g0 = xm1b[(size_t)i * Cm + c];
            a0 += w * g0;
            if (dual) {
                const T g1 = xm1b[((size_t)N + i) * Cm + c];
                a1 += w * g1;
                if (gWr_s) atomicAdd(gWr_s + c * Cm + k, g0 * u + g1 * (up * xd));
            }
        }
        rphib[(size_t)i * Cm + k] += a0 * up + (dual ? a1 * upp * xd : (T)0);
        if (dual) rphib[((size_t)N + i) * Cm + k] += a1 * up;
    }
    if (Cvr > 0) {
        const T* Wr_v = Wrelv + (size_t)z * Cvr * Cv;
        T* gWr_v = (dual && gWrelv) ? (gWrelv + (size_t)z * Cvr * Cv) : nullptr;
        for (int k = 0; k < Cv; ++k) {
            const T e0 = rE0[((size_t)i * 3 + 0) * Cv + k];
            const T e1 = rE0[((size_t)i * 3 + 1) * Cv + k];
            const T e2 = rE0[((size_t)i * 3 + 2) * Cv + k];
            const T s = (T)1 / tsqrt((T)1 + e0 * e0 + e1 * e1 + e2 * e2);
            const T s2 = s * s, s3 = s * s2, s5 = s3 * s2;
            const T ed0 = dual ? rE0[(((size_t)N + i) * 3 + 0) * Cv + k] : (T)0;
            const T ed1 = dual ? rE0[(((size_t)N + i) * 3 + 1) * Cv + k] : (T)0;
            const T ed2 = dual ? rE0[(((size_t)N + i) * 3 + 2) * Cv + k] : (T)0;
            const T p = e0 * ed0 + e1 * ed1 + e2 * ed2;
            const T et0 = s * e0, et1 = s * e1, et2 = s * e2;
            const T etd0 = s * ed0 - s3 * p * e0, etd1 = s * ed1 - s3 * p * e1, etd2 = s * ed2 - s3 * p * e2;
            T a00 = (T)0, a01 = (T)0, a02 = (T)0, a10 = (T)0, a11 = (T)0, a12 = (T)0;
            for (int c = 0; c < Cvr; ++c) {
                const T w = Wr_v[c * Cv + k];
                const T g00 = vs1b[((size_t)i * 3 + 0) * Cv + c];
                const T g01 = vs1b[((size_t)i * 3 + 1) * Cv + c];
                const T g02 = vs1b[((size_t)i * 3 + 2) * Cv + c];
                a00 += w * g00; a01 += w * g01; a02 += w * g02;
                if (dual) {
                    const T g10 = vs1b[(((size_t)N + i) * 3 + 0) * Cv + c];
                    const T g11 = vs1b[(((size_t)N + i) * 3 + 1) * Cv + c];
                    const T g12 = vs1b[(((size_t)N + i) * 3 + 2) * Cv + c];
                    a10 += w * g10; a11 += w * g11; a12 += w * g12;
                    if (gWr_v) atomicAdd(gWr_v + c * Cv + k, g00 * et0 + g01 * et1 + g02 * et2 + g10 * etd0 + g11 * etd1 + g12 * etd2);
                }
            }
            const T ea0 = e0 * a00 + e1 * a01 + e2 * a02;
            T dr0 = s * a00 - s3 * ea0 * e0;
            T dr1 = s * a01 - s3 * ea0 * e1;
            T dr2 = s * a02 - s3 * ea0 * e2;
            if (dual) {
                const T q = e0 * a10 + e1 * a11 + e2 * a12;
                const T rdot = ed0 * a10 + ed1 * a11 + ed2 * a12;
                const T c5 = (T)3 * s5 * p * q;
                dr0 += -s3 * (p * a10 + q * ed0 + rdot * e0) + c5 * e0;
                dr1 += -s3 * (p * a11 + q * ed1 + rdot * e1) + c5 * e1;
                dr2 += -s3 * (p * a12 + q * ed2 + rdot * e2) + c5 * e2;
                rEb[(((size_t)N + i) * 3 + 0) * Cv + k] += s * a10 - s3 * q * e0;
                rEb[(((size_t)N + i) * 3 + 1) * Cv + k] += s * a11 - s3 * q * e1;
                rEb[(((size_t)N + i) * 3 + 2) * Cv + k] += s * a12 - s3 * q * e2;
            }
            rEb[((size_t)i * 3 + 0) * Cv + k] += dr0;
            rEb[((size_t)i * 3 + 1) * Cv + k] += dr1;
            rEb[((size_t)i * 3 + 2) * Cv + k] += dr2;
        }
    }
}

template <typename T>
__global__ void k_b2r_add_masked(int N, int Cm, int Cmr, int Cv, int Cvr, int ofs,
                                 const T* __restrict__ rphi0, T* __restrict__ rphi,
                                 const T* __restrict__ rE0, T* __restrict__ rE) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const size_t row = (size_t)ofs + i;
    for (int c = 0; c < Cm; ++c)
        rphi[row * Cm + c] = rphi0[row * Cm + c] + (c < Cmr ? rphi[row * Cm + c] : (T)0);
    if (Cv > 0 && rE0 && rE) {
        for (int m = 0; m < 3; ++m)
            for (int c = 0; c < Cv; ++c)
                rE[(row * 3 + m) * Cv + c] = rE0[(row * 3 + m) * Cv + c] + (c < Cvr ? rE[(row * 3 + m) * Cv + c] : (T)0);
    }
}

template <typename T>
__global__ void k_b2r_mask_copy(int rows, int Cm, int Cmr, int Cv, int Cvr,
                                const T* __restrict__ rphib, T* __restrict__ rphib_rel,
                                const T* __restrict__ rEb, T* __restrict__ rEb_rel) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    for (int c = 0; c < Cm; ++c)
        rphib_rel[(size_t)i * Cm + c] = (c < Cmr) ? rphib[(size_t)i * Cm + c] : (T)0;
    if (Cvr > 0 && rEb && rEb_rel) {
        for (int m = 0; m < 3; ++m)
            for (int c = 0; c < Cv; ++c)
                rEb_rel[((size_t)i * 3 + m) * Cv + c] = (c < Cvr) ? rEb[((size_t)i * 3 + m) * Cv + c] : (T)0;
    }
}

// ============================================================================== A1 Form (b): Vector Sender Columns (--l0-vec Cv0)
// Gv[i, lm, f, a, n] = sum_{e=(i<-j)} Y_{lm}(u_e) phi_n(r_e) pdir_j[f, a]   (lm < nlm_v = (L>=2 ? 9 : 4), f < Fpv, a in 0..2)
// Compressed by Wl0v[Cv0][Fpv] -> Gvc[i, lm, c, a, n], then exact natural-parity Clebsch-Gordan recoupled on atom i into:
//   l = 0: (1x1->0) div   = (1/sqrt(3)) (T[1,x] + T[2,y] + T[3,z])          [Cv0 blocks]
//   l = 1: (0x1->1) trans = sqrt(3) T[0, m]                                 [Cv0 blocks]
//          (2x1->1) qvec  = sum_b M(T[2,.,b])_{m,b}   (when L >= 2)         [Cv0 blocks]
//   l = 2: (1x1->2) symtl = l2adj(T[1+a, b])          (when L >= 2)         [Cv0 blocks]
// Added linearly into A[l] via C1v[l]: A[l] += Gvx[l] @ C1v[l].
__host__ __device__ inline int l0v_nlm(int L) { return L >= 2 ? 9 : 4; }
__host__ __device__ inline int l0v_fv(int L, int Cv0, int l) {
    if (Cv0 <= 0) return 0;
    if (l == 0) return Cv0;
    if (l == 1) return (L >= 2 ? 2 : 1) * Cv0;
    if (l == 2 && L >= 2) return Cv0;
    return 0;
}

// One CTA (128 threads) per receiver atom i: evaluates 32-edge chunks into small static smem, accumulates Gv_i[nlm_v][3*Fpv][nb]
template <typename T, int MODE>
__global__ void k_edge_Gv(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                          const T* __restrict__ vec, const T* __restrict__ v, const T* __restrict__ eps,
                          const int* __restrict__ afr, const T* __restrict__ pdir, const T* __restrict__ pdird,
                          T* __restrict__ Gv) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;
    const int Lv = D.L >= 2 ? 2 : 1;
    const int nlm_v = l0v_nlm(D.L), nb = D.nb, F3 = 3 * D.Fpv;
    const int total = nlm_v * F3 * nb;
    T* Gvi = Gv + (size_t)i * total;
    for (int idx = tid; idx < total; idx += blockDim.x) Gvi[idx] = (T)0;
    __shared__ T sA[32 * 9], sB[32 * kMaxNB];
    __shared__ T sA2[32 * 9], sB2[32 * kMaxNB], sY[32 * 9];
    __shared__ int sj[32];
    T vi[3] = {(T)0, (T)0, (T)0};
    const T* ep = nullptr;
    if constexpr (MODE == 1) {
        vi[0] = v[3 * i]; vi[1] = v[3 * i + 1]; vi[2] = v[3 * i + 2];
        ep = eps + 9 * afr[i];
    }
    __shared__ int se1;
    const int e0 = row[i];
    if (tid == 0) se1 = row_end_rc<T>(e0, row[i + 1], vec, rc);
    __syncthreads();
    const int e1 = se1;
    for (int c = e0; c < e1; c += 32) {
        const int ne = min(32, e1 - c);
        if (tid < ne) {
            const int e = c + tid;
            EdgeGeo<T> g;
            edge_geo<T>(vec + 3 * e, rc, warp, nb, Lv, MODE == 1, g);
            const int j = snd[e];
            sj[tid] = j;
            if constexpr (MODE == 0) {
                for (int lm = 0; lm < nlm_v; ++lm) sA[tid * 9 + lm] = g.Y[lm];
                for (int n = 0; n < nb; ++n) sB[tid * kMaxNB + n] = g.phi[n];
            } else {
                const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
                T w[3];
                for (int k = 0; k < 3; ++k)
                    w[k] = pair_s<T>(e) * (v[3 * j + k] - vi[k]) + ep[3 * k] * x0 + ep[3 * k + 1] * x1 + ep[3 * k + 2] * x2;
                const T uw = g.u[0] * w[0] + g.u[1] * w[1] + g.u[2] * w[2];
                for (int lm = 0; lm < nlm_v; ++lm) {
                    sA[tid * 9 + lm] = g.gY[lm][0] * w[0] + g.gY[lm][1] * w[1] + g.gY[lm][2] * w[2];
                    sA2[tid * 9 + lm] = g.Y[lm] * uw;
                    sY[tid * 9 + lm] = g.Y[lm];
                }
                for (int n = 0; n < nb; ++n) { sB[tid * kMaxNB + n] = g.phi[n]; sB2[tid * kMaxNB + n] = g.dphi[n]; }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < total; idx += blockDim.x) {
            const int n = idx % nb;
            const int q1 = idx / nb;
            const int fa = q1 % F3;
            const int lm = q1 / F3;
            T acc = (T)0;
            for (int q = 0; q < ne; ++q) {
                const int j = sj[q];
                const T pv = pdir[(size_t)j * F3 + fa];
                if constexpr (MODE == 0) {
                    acc += (sA[q * 9 + lm] * sB[q * kMaxNB + n]) * pv;
                } else {
                    const T db = sA[q * 9 + lm] * sB[q * kMaxNB + n] + sA2[q * 9 + lm] * sB2[q * kMaxNB + n];
                    const T y = sY[q * 9 + lm] * sB[q * kMaxNB + n];
                    acc += db * pv + y * pdird[(size_t)j * F3 + fa];
                }
            }
            Gvi[idx] += acc;
        }
        __syncthreads();
    }
}

// Compress Gv[rows, Fpv, 3, nb] -> Gvc[rows, Cv0, 3, nb] via Wl0v[Cv0, Fpv]
template <typename T>
__global__ void k_l0v_compress(long rows, int Fpv, int Cv0, int nb, const T* __restrict__ W,
                               const T* __restrict__ Gv, T* __restrict__ Gvc) {
    const long tot = rows * Cv0 * 3 * nb;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int n = (int)(t % nb);
    const long q1 = t / nb;
    const int a = (int)(q1 % 3);
    const long q2 = q1 / 3;
    const int c = (int)(q2 % Cv0);
    const long row = q2 / Cv0;
    const T* w = W + (size_t)c * Fpv;
    const T* g = Gv + (size_t)row * Fpv * 3 * nb;
    T acc = (T)0;
    for (int f = 0; f < Fpv; ++f) acc += w[f] * g[(f * 3 + a) * nb + n];
    Gvc[t] = acc;
}
template <typename T>
__global__ void k_l0v_expand(long rows, int Fpv, int Cv0, int nb, const T* __restrict__ W,
                             const T* __restrict__ dGvc, T* __restrict__ dGv) {
    const long tot = rows * Fpv * 3 * nb;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int n = (int)(t % nb);
    const long q1 = t / nb;
    const int a = (int)(q1 % 3);
    const long q2 = q1 / 3;
    const int f = (int)(q2 % Fpv);
    const long row = q2 / Fpv;
    const T* gc = dGvc + (size_t)row * Cv0 * 3 * nb;
    T acc = (T)0;
    for (int c = 0; c < Cv0; ++c) acc += W[(size_t)c * Fpv + f] * gc[(c * 3 + a) * nb + n];
    dGv[t] = acc;
}
template <typename T>
__global__ void k_l0v_wgrad(long rows, int Fpv, int Cv0, int nb, const T* __restrict__ dGvc2,
                            const T* __restrict__ Gvp, const T* __restrict__ Gvt, T* __restrict__ gW) {
    __shared__ T red[256];
    const int c = blockIdx.x / Fpv, f = blockIdx.x % Fpv;
    const long tot = 2 * rows * 3 * nb;
    T acc = (T)0;
    for (long t = threadIdx.x; t < tot; t += blockDim.x) {
        const int n = (int)(t % nb);
        const long q1 = t / nb;
        const int a = (int)(q1 % 3);
        const long hr = q1 / 3;
        const bool tan = hr >= rows;
        const long row = tan ? hr - rows : hr;
        const T* G = tan ? Gvt : Gvp;
        acc += dGvc2[((size_t)hr * Cv0 + c) * 3 * nb + a * nb + n] * G[((size_t)row * Fpv + f) * 3 * nb + a * nb + n];
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h) red[threadIdx.x] += red[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) gW[blockIdx.x] += red[0];
}

// Clebsch-Gordan recoupling + species-block placement: Gvc[N, nlm_v, Cv0, 3, nb] -> Gvx0, Gvx1, Gvx2 (caller zeroes Gvx*)
template <typename T>
__global__ void k_l0v_cg_fwd(int N, Dims D, const int* __restrict__ zsp, const T* __restrict__ Gvc,
                             T* __restrict__ Gvx0, T* __restrict__ Gvx1, T* __restrict__ Gvx2) {
    const int Cv0 = D.l0vec, nb = D.nb, S = D.S, nlm_v = l0v_nlm(D.L);
    const long tot = (long)N * Cv0 * nb;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int n = (int)(t % nb);
    const long q1 = t / nb;
    const int c = (int)(q1 % Cv0);
    const int i = (int)(q1 / Cv0);
    const int zi = zsp[i];
    auto gv = [&](int lm, int a) -> T {
        return Gvc[((((size_t)i * nlm_v + lm) * Cv0 + c) * 3 + a) * nb + n];
    };
    const T S3 = (T)1.7320508075688772, invS3 = (T)0.57735026918962576451;
    const T is2 = (T)0.70710678118654752440, is6 = (T)0.40824829046386301637;
    // l = 0: (1x1->0)
    const int Fv0 = l0v_fv(D.L, Cv0, 0), ssn0 = S * Fv0 * nb;
    Gvx0[(size_t)i * ssn0 + (zi * Fv0 + c) * nb + n] = invS3 * (gv(1, 0) + gv(2, 1) + gv(3, 2));
    // l = 1: (0x1->1) + (2x1->1 if L>=2)
    const int Fv1 = l0v_fv(D.L, Cv0, 1), ssn1 = S * Fv1 * nb;
    for (int m = 0; m < 3; ++m)
        Gvx1[(size_t)(3 * i + m) * ssn1 + (zi * Fv1 + c) * nb + n] = S3 * gv(0, m);
    if (D.L >= 2) {
        const T w0 = (-is6 * gv(6, 0) - is2 * gv(8, 0)) + is2 * gv(5, 1) + is2 * gv(4, 2);
        const T w1 = is2 * gv(5, 0) + ((T)2 * is6 * gv(6, 1)) + is2 * gv(7, 2);
        const T w2 = is2 * gv(4, 0) + is2 * gv(7, 1) + (-is6 * gv(6, 2) + is2 * gv(8, 2));
        Gvx1[(size_t)(3 * i + 0) * ssn1 + (zi * Fv1 + Cv0 + c) * nb + n] = w0;
        Gvx1[(size_t)(3 * i + 1) * ssn1 + (zi * Fv1 + Cv0 + c) * nb + n] = w1;
        Gvx1[(size_t)(3 * i + 2) * ssn1 + (zi * Fv1 + Cv0 + c) * nb + n] = w2;
        // l = 2: (1x1->2)
        const int Fv2 = l0v_fv(D.L, Cv0, 2), ssn2 = S * Fv2 * nb;
        T M[9], q5[5];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) M[3 * a + b] = gv(1 + a, b);
        l2adj<T>(M, q5);
        for (int m = 0; m < 5; ++m)
            Gvx2[(size_t)(5 * i + m) * ssn2 + (zi * Fv2 + c) * nb + n] = q5[m];
    }
}

// Exact transpose of k_l0v_cg_fwd: Gvxb0, Gvxb1, Gvxb2 -> Gvcb[N, nlm_v, Cv0, 3, nb]
template <typename T>
__global__ void k_l0v_cg_bwd(int N, Dims D, const int* __restrict__ zsp, const T* __restrict__ Gvxb0,
                             const T* __restrict__ Gvxb1, const T* __restrict__ Gvxb2, T* __restrict__ Gvcb) {
    const int Cv0 = D.l0vec, nb = D.nb, S = D.S, nlm_v = l0v_nlm(D.L);
    const long tot = (long)N * Cv0 * nb;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int n = (int)(t % nb);
    const long q1 = t / nb;
    const int c = (int)(q1 % Cv0);
    const int i = (int)(q1 / Cv0);
    const int zi = zsp[i];
    const T S3 = (T)1.7320508075688772, invS3 = (T)0.57735026918962576451;
    const T is2 = (T)0.70710678118654752440, is6 = (T)0.40824829046386301637;
    T tb[9][3];
    for (int lm = 0; lm < 9; ++lm) for (int a = 0; a < 3; ++a) tb[lm][a] = (T)0;
    const int Fv0 = l0v_fv(D.L, Cv0, 0), ssn0 = S * Fv0 * nb;
    const T g0 = Gvxb0[(size_t)i * ssn0 + (zi * Fv0 + c) * nb + n];
    tb[1][0] += invS3 * g0; tb[2][1] += invS3 * g0; tb[3][2] += invS3 * g0;
    const int Fv1 = l0v_fv(D.L, Cv0, 1), ssn1 = S * Fv1 * nb;
    for (int m = 0; m < 3; ++m)
        tb[0][m] += S3 * Gvxb1[(size_t)(3 * i + m) * ssn1 + (zi * Fv1 + c) * nb + n];
    if (D.L >= 2) {
        const T wb0 = Gvxb1[(size_t)(3 * i + 0) * ssn1 + (zi * Fv1 + Cv0 + c) * nb + n];
        const T wb1 = Gvxb1[(size_t)(3 * i + 1) * ssn1 + (zi * Fv1 + Cv0 + c) * nb + n];
        const T wb2 = Gvxb1[(size_t)(3 * i + 2) * ssn1 + (zi * Fv1 + Cv0 + c) * nb + n];
        tb[4][0] += is2 * wb2; tb[4][2] += is2 * wb0;
        tb[5][0] += is2 * wb1; tb[5][1] += is2 * wb0;
        tb[6][0] += -is6 * wb0; tb[6][1] += (T)2 * is6 * wb1; tb[6][2] += -is6 * wb2;
        tb[7][1] += is2 * wb2; tb[7][2] += is2 * wb1;
        tb[8][0] += -is2 * wb0; tb[8][2] += is2 * wb2;
        const int Fv2 = l0v_fv(D.L, Cv0, 2), ssn2 = S * Fv2 * nb;
        T ob[5], Mb[9];
        for (int m = 0; m < 5; ++m) ob[m] = Gvxb2[(size_t)(5 * i + m) * ssn2 + (zi * Fv2 + c) * nb + n];
        l2mat<T>(ob, 1, Mb);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) tb[1 + a][b] += Mb[3 * a + b];
    }
    for (int lm = 0; lm < nlm_v; ++lm)
        for (int a = 0; a < 3; ++a)
            Gvcb[((((size_t)i * nlm_v + lm) * Cv0 + c) * 3 + a) * nb + n] = tb[lm][a];
}

// Reverse of k_edge_Gv: differentiates dGv[i, lm, fa, n] into g_e and pbar[j, fa] (one thread per edge)
template <typename T>
__global__ void k_edge_force1v(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                               const T* __restrict__ vec, const T* __restrict__ dGv, const T* __restrict__ pdir,
                               T* __restrict__ g, T* __restrict__ pbar) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    const int Lv = D.L >= 2 ? 2 : 1, nlm_v = l0v_nlm(D.L), F3 = 3 * D.Fpv, nb = D.nb;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, nb, Lv, true, geo);
    const int i = rcv[e], j = snd[e];
    const T* d = dGv + (size_t)i * nlm_v * F3 * nb;
    T pj[3 * kMaxFd], pb[3 * kMaxFd];
    for (int fa = 0; fa < F3; ++fa) { pj[fa] = pdir[(size_t)j * F3 + fa]; pb[fa] = (T)0; }
    T gx = (T)0, gy = (T)0, gz = (T)0, bs = (T)0;
    for (int lm = 0; lm < nlm_v; ++lm) {
        const T* dl = d + (size_t)lm * F3 * nb;
        T a = (T)0, b = (T)0;
        for (int n = 0; n < nb; ++n) {
            T dn = (T)0;
            const T yp = geo.Y[lm] * geo.phi[n];
            for (int fa = 0; fa < F3; ++fa) {
                const T x = dl[(size_t)fa * nb + n];
                dn += pj[fa] * x;
                pb[fa] += x * yp;
            }
            a += dn * geo.phi[n]; b += dn * geo.dphi[n];
        }
        gx += a * geo.gY[lm][0]; gy += a * geo.gY[lm][1]; gz += a * geo.gY[lm][2];
        bs += b * geo.Y[lm];
    }
    g[3 * e + 0] += gx + bs * geo.u[0];
    g[3 * e + 1] += gy + bs * geo.u[1];
    g[3 * e + 2] += gz + bs * geo.u[2];
    for (int fa = 0; fa < F3; ++fa) atomicAdd(pbar + (size_t)j * F3 + fa, pb[fa]);
}

// ============================================================================== Nonlinear Equivariant Layer 0 (--l0-mlp H0 --l0-mlp-c C0nl)
// Per-atom species-conditioned 1-hidden-layer SiLU MLP: feat_j[Fq] -> Z0[H0] -> H0h[H0] -> cnl_j[C0nl],
// accumulated over Layer-1 edges into Gnl[i, lm, c, n] = sum_e Y_{lm}(u_e) phi_n(r_e) cnl_j[c],
// and added linearly into A[l] via C1nl[l]: A[l] += Gnlx[l] @ C1nl[l].
template <typename T>
__global__ void k_l0mlp_fwd(int N, int Fq, int H0, int C0nl, const int* __restrict__ zsp,
                            const T* __restrict__ feat, const T* __restrict__ featd,
                            const T* __restrict__ W01, const T* __restrict__ b01, const T* __restrict__ W02,
                            T* __restrict__ Z0, T* __restrict__ H0h, T* __restrict__ cnl, int dual) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    const int z = zsp[j];
    T c0[4] = {}, c1[4] = {};
    for (int h = 0; h < H0; ++h) {
        const T* w1 = W01 + ((size_t)z * H0 + h) * Fq;
        T z0 = b01[(size_t)z * H0 + h], z1 = (T)0;
        for (int f = 0; f < Fq; ++f) {
            z0 += w1[f] * feat[(size_t)j * Fq + f];
            if (dual) z1 += w1[f] * featd[(size_t)j * Fq + f];
        }
        const T sig = (T)1 / ((T)1 + texp(-z0));
        const T hh0 = z0 * sig;
        Z0[(size_t)j * H0 + h] = z0;
        H0h[(size_t)j * H0 + h] = hh0;
        T hh1 = (T)0;
        if (dual) {
            const T dsilu = sig + hh0 * ((T)1 - sig);
            hh1 = dsilu * z1;
            Z0[((size_t)N + j) * H0 + h] = z1;
            H0h[((size_t)N + j) * H0 + h] = hh1;
        }
        for (int c = 0; c < C0nl; ++c) {
            const T w2 = W02[((size_t)z * C0nl + c) * H0 + h];
            c0[c] += w2 * hh0;
            if (dual) c1[c] += w2 * hh1;
        }
    }
    for (int c = 0; c < C0nl; ++c) {
        cnl[(size_t)j * C0nl + c] = c0[c];
        if (dual) cnl[((size_t)N + j) * C0nl + c] = c1[c];
    }
}

template <typename T>
__global__ void k_l0mlp_bwd(int N, int Fq, int H0, int C0nl, const int* __restrict__ zsp,
                            const T* __restrict__ feat, const T* __restrict__ featd,
                            const T* __restrict__ Z0, const T* __restrict__ H0h,
                            const T* __restrict__ W01, const T* __restrict__ W02,
                            const T* __restrict__ cnlb, T* __restrict__ fbar,
                            T* __restrict__ gW01, T* __restrict__ gb01, T* __restrict__ gW02, int dual) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    const int z = zsp[j];
    T cb0[4] = {}, cb1[4] = {};
    for (int c = 0; c < C0nl; ++c) {
        cb0[c] = cnlb[(size_t)j * C0nl + c];
        if (dual) cb1[c] = cnlb[((size_t)N + j) * C0nl + c];
    }
    for (int h = 0; h < H0; ++h) {
        T hb0 = (T)0, hb1 = (T)0;
        for (int c = 0; c < C0nl; ++c) {
            const T w2 = W02[((size_t)z * C0nl + c) * H0 + h];
            hb0 += w2 * cb0[c];
            if (dual) hb1 += w2 * cb1[c];
        }
        const T z0 = Z0[(size_t)j * H0 + h];
        const T hh0 = H0h[(size_t)j * H0 + h];
        const T sig = (T)1 / ((T)1 + texp(-z0));
        const T d1 = sig + hh0 * ((T)1 - sig);
        if (!dual) {
            const T zb0 = d1 * hb0;
            const T* w1 = W01 + ((size_t)z * H0 + h) * Fq;
            for (int f = 0; f < Fq; ++f) fbar[(size_t)j * Fq + f] += w1[f] * zb0;
        } else {
            const T z1 = Z0[((size_t)N + j) * H0 + h];
            const T hh1 = H0h[((size_t)N + j) * H0 + h];
            const T d2 = sig * ((T)1 - sig) * ((T)2 + z0 * ((T)1 - (T)2 * sig));
            const T zb0 = d1 * hb0 + d2 * z1 * hb1;
            const T zb1 = d1 * hb1;
            for (int c = 0; c < C0nl; ++c)
                atomicAdd(gW02 + ((size_t)z * C0nl + c) * H0 + h, cb0[c] * hh0 + cb1[c] * hh1);
            atomicAdd(gb01 + (size_t)z * H0 + h, zb0);
            T* gw1 = gW01 + ((size_t)z * H0 + h) * Fq;
            for (int f = 0; f < Fq; ++f)
                atomicAdd(gw1 + f, zb0 * feat[(size_t)j * Fq + f] + zb1 * featd[(size_t)j * Fq + f]);
        }
    }
}

// One CTA (128 threads) per atom i: accumulates Gnl[i, lm, c, n] = sum_e Y_lm phi_n cnl_j[c] (MODE 0 primal, MODE 1 tangent)
template <typename T, int MODE>
__global__ void k_edge_Gnl(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                           const T* __restrict__ vec, const T* __restrict__ v, const T* __restrict__ eps,
                           const int* __restrict__ afr, const T* __restrict__ cnl, T* __restrict__ Gnl) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;
    const int nlm = D.nlm, nb = D.nb, C0nl = D.l0mlpc;
    const int total = nlm * C0nl * nb;
    T* Gi = Gnl + (size_t)i * total;
    for (int idx = tid; idx < total; idx += blockDim.x) Gi[idx] = (T)0;
    __shared__ T sA[32 * kMaxLM], sB[32 * kMaxNB];
    __shared__ T sA2[32 * kMaxLM], sB2[32 * kMaxNB], sY[32 * kMaxLM];
    __shared__ int sj[32];
    T vi[3] = {(T)0, (T)0, (T)0};
    const T* ep = nullptr;
    if constexpr (MODE == 1) {
        vi[0] = v[3 * i]; vi[1] = v[3 * i + 1]; vi[2] = v[3 * i + 2];
        ep = eps + 9 * afr[i];
    }
    __shared__ int se1;
    const int e0 = row[i];
    if (tid == 0) se1 = row_end_rc<T>(e0, row[i + 1], vec, rc);
    __syncthreads();
    const int e1 = se1;
    for (int blk = e0; blk < e1; blk += 32) {
        const int ne = min(32, e1 - blk);
        if (tid < ne) {
            const int e = blk + tid;
            EdgeGeo<T> g;
            edge_geo<T>(vec + 3 * e, rc, warp, nb, D.L, MODE == 1, g);
            const int j = snd[e];
            sj[tid] = j;
            if constexpr (MODE == 0) {
                for (int lm = 0; lm < nlm; ++lm) sA[tid * kMaxLM + lm] = g.Y[lm];
                for (int n = 0; n < nb; ++n) sB[tid * kMaxNB + n] = g.phi[n];
            } else {
                const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
                T w[3];
                for (int k = 0; k < 3; ++k)
                    w[k] = pair_s<T>(e) * (v[3 * j + k] - vi[k]) + ep[3 * k] * x0 + ep[3 * k + 1] * x1 + ep[3 * k + 2] * x2;
                const T uw = g.u[0] * w[0] + g.u[1] * w[1] + g.u[2] * w[2];
                for (int lm = 0; lm < nlm; ++lm) {
                    sA[tid * kMaxLM + lm] = g.gY[lm][0] * w[0] + g.gY[lm][1] * w[1] + g.gY[lm][2] * w[2];
                    sA2[tid * kMaxLM + lm] = g.Y[lm] * uw;
                    sY[tid * kMaxLM + lm] = g.Y[lm];
                }
                for (int n = 0; n < nb; ++n) { sB[tid * kMaxNB + n] = g.phi[n]; sB2[tid * kMaxNB + n] = g.dphi[n]; }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < total; idx += blockDim.x) {
            const int n = idx % nb;
            const int q1 = idx / nb;
            const int c = q1 % C0nl;
            const int lm = q1 / C0nl;
            T acc = (T)0;
            for (int q = 0; q < ne; ++q) {
                const int j = sj[q];
                const T cj = cnl[(size_t)j * C0nl + c];
                if constexpr (MODE == 0) {
                    acc += (sA[q * kMaxLM + lm] * sB[q * kMaxNB + n]) * cj;
                } else {
                    const T db = sA[q * kMaxLM + lm] * sB[q * kMaxNB + n] + sA2[q * kMaxLM + lm] * sB2[q * kMaxNB + n];
                    const T y = sY[q * kMaxLM + lm] * sB[q * kMaxNB + n];
                    acc += db * cj + y * cnl[((size_t)N + j) * C0nl + c];
                }
            }
            Gi[idx] += acc;
        }
        __syncthreads();
    }
}

// Force reverse of k_edge_Gnl: differentiates dGnl[i, lm, c, n] into g_e and cnlb[j, c] (one thread per edge)
template <typename T>
__global__ void k_edge_force1nl(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                                const T* __restrict__ vec, const T* __restrict__ dGnl, const T* __restrict__ cnl,
                                T* __restrict__ g, T* __restrict__ cnlb) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    const int nlm = D.nlm, C0nl = D.l0mlpc, nb = D.nb;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, nb, D.L, true, geo);
    const int i = rcv[e], j = snd[e];
    const T* d = dGnl + (size_t)i * nlm * C0nl * nb;
    T cj[4], cb[4];
    for (int c = 0; c < C0nl; ++c) { cj[c] = cnl[(size_t)j * C0nl + c]; cb[c] = (T)0; }
    T gx = (T)0, gy = (T)0, gz = (T)0, bs = (T)0;
    for (int lm = 0; lm < nlm; ++lm) {
        const T* dl = d + (size_t)lm * C0nl * nb;
        T a = (T)0, b = (T)0;
        for (int n = 0; n < nb; ++n) {
            T dn = (T)0;
            const T yp = geo.Y[lm] * geo.phi[n];
            for (int c = 0; c < C0nl; ++c) {
                const T x = dl[c * nb + n];
                dn += cj[c] * x;
                cb[c] += x * yp;
            }
            a += dn * geo.phi[n]; b += dn * geo.dphi[n];
        }
        gx += a * geo.gY[lm][0]; gy += a * geo.gY[lm][1]; gz += a * geo.gY[lm][2];
        bs += b * geo.Y[lm];
    }
    g[3 * e + 0] += gx + bs * geo.u[0];
    g[3 * e + 1] += gy + bs * geo.u[1];
    g[3 * e + 2] += gz + bs * geo.u[2];
    for (int c = 0; c < C0nl; ++c) atomicAdd(cnlb + (size_t)j * C0nl + c, cb[c]);
}

// Dual parameter reverse of k_edge_Gnl: maps dGnl2 (primal + tangent) -> cnlb (primal + tangent) (one thread per edge)
template <typename T>
__global__ void k_edge_cnlb_dual(int N, int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                                 const T* __restrict__ vec, const T* __restrict__ v, const T* __restrict__ eps,
                                 const int* __restrict__ afr, const T* __restrict__ dGnl2, T* __restrict__ cnlb) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    const int nlm = D.nlm, C0nl = D.l0mlpc, nb = D.nb;
    const size_t blk = (size_t)nlm * C0nl * nb;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, nb, D.L, true, geo);
    const int i = rcv[e], j = snd[e];
    const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
    const T* ep = eps + 9 * afr[i];
    T w[3];
    for (int k = 0; k < 3; ++k)
        w[k] = pair_s<T>(e) * (v[3 * j + k] - v[3 * i + k]) + ep[3 * k] * x0 + ep[3 * k + 1] * x1 + ep[3 * k + 2] * x2;
    const T uw = geo.u[0] * w[0] + geo.u[1] * w[1] + geo.u[2] * w[2];
    const T* d0 = dGnl2 + (size_t)i * blk;
    const T* d1 = dGnl2 + ((size_t)N + i) * blk;
    T cb0[4] = {}, cb1[4] = {};
    for (int lm = 0; lm < nlm; ++lm) {
        const T yd = geo.gY[lm][0] * w[0] + geo.gY[lm][1] * w[1] + geo.gY[lm][2] * w[2];
        const T yu = geo.Y[lm] * uw;
        const T* dl0 = d0 + (size_t)lm * C0nl * nb;
        const T* dl1 = d1 + (size_t)lm * C0nl * nb;
        for (int n = 0; n < nb; ++n) {
            const T be = geo.Y[lm] * geo.phi[n];
            const T bed = yd * geo.phi[n] + yu * geo.dphi[n];
            for (int c = 0; c < C0nl; ++c) {
                cb0[c] += dl0[c * nb + n] * be + dl1[c * nb + n] * bed;
                cb1[c] += dl1[c * nb + n] * be;
            }
        }
    }
    for (int c = 0; c < C0nl; ++c) {
        atomicAdd(cnlb + (size_t)j * C0nl + c, cb0[c]);
        atomicAdd(cnlb + ((size_t)N + j) * C0nl + c, cb1[c]);
    }
}

// ============================================================================== A10 Layer 0+ Sweep B (--l0-sweepb 1 --r0b r0b)
// Code-weighted Cartesian vector moments from Sweep A nonlinear codes cnl_j[C0nl]:
//   p_i[c, a] = sum_{e=(i<-j), r_e < r0b} (sum_{k, n} Wsb[z_i, z_j, c, k, n] phi_{b,n}(r_e) cnl_j[k]) u_{e, a}
// Uses r^2 basis + solid u = vec/r0b when c_basis_r2 != 0 (zero rsqrt), else r basis + unit u = vec/r.
// Feeds directly into k_edge_Gv -> k_l0v_cg_fwd -> C1v[0..2] -> A[0..L] (D.Fpv = D.l0vec, no Wl0v).
template <typename T>
__global__ void k_l0sb_fwd(int N, Dims D, T r0b, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                           const int* __restrict__ zsp, const T* __restrict__ vec, const T* __restrict__ cnl,
                           const T* __restrict__ Wsb, int mode, const T* __restrict__ v, const T* __restrict__ eps,
                           const int* __restrict__ afr, T* __restrict__ pdir, T* __restrict__ pdird) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int S = D.S, Cv0 = D.l0vec, C0nl = D.l0mlpc, nbb = D.nbb;
    const int zi = zsp[i];
    T p0[4][3] = {}, p1[4][3] = {};
    T vi[3] = {(T)0, (T)0, (T)0};
    const T* ep = nullptr;
    if (mode) { vi[0] = v[3 * i]; vi[1] = v[3 * i + 1]; vi[2] = v[3 * i + 2]; ep = eps + 9 * afr[i]; }
    const int e0 = row[i], e1 = row_end_rc<T>(e0, row[i + 1], vec, r0b);
    const T r0b2 = r0b * r0b, irc = (T)1 / r0b;
    for (int e = e0; e < e1; ++e) {
        const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
        const T r2 = x0 * x0 + x1 * x1 + x2 * x2;
        if (r2 >= r0b2) continue;
        T u[3], phi[kMaxNB], dphi[kMaxNB], ir = irc;
        if (c_basis_r2) {
            u[0] = x0 * irc; u[1] = x1 * irc; u[2] = x2 * irc;
            radial_r2<T>(r2, r0b, warp, nbb, phi, dphi);
        } else {
            const T r = tsqrt(r2);
            if (r >= r0b) continue;
            ir = (T)1 / r;
            u[0] = x0 * ir; u[1] = x1 * ir; u[2] = x2 * ir;
            radial<T>(r, r0b, warp, nbb, phi, dphi);
        }
        const int j = snd[e], zj = zsp[j];
        T cj0[4], cj1[4];
        for (int k = 0; k < C0nl; ++k) {
            cj0[k] = cnl[(size_t)j * C0nl + k];
            if (mode) cj1[k] = cnl[((size_t)N + j) * C0nl + k];
        }
        T uw = (T)0, du[3] = {(T)0, (T)0, (T)0};
        if (mode) {
            T w[3];
            for (int a = 0; a < 3; ++a)
                w[a] = pair_s<T>(e) * (v[3 * j + a] - vi[a]) + ep[3 * a] * x0 + ep[3 * a + 1] * x1 + ep[3 * a + 2] * x2;
            uw = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            if (c_basis_r2) {
                du[0] = w[0] * irc; du[1] = w[1] * irc; du[2] = w[2] * irc;
            } else {
                for (int a = 0; a < 3; ++a) du[a] = (w[a] - uw * u[a]) * ir;
            }
        }
        const size_t zbase = ((size_t)zi * S + zj) * Cv0 * C0nl * nbb;
        for (int c = 0; c < Cv0; ++c) {
            T val0 = (T)0, val1 = (T)0;
            for (int k = 0; k < C0nl; ++k) {
                const T* wp = Wsb + zbase + ((size_t)c * C0nl + k) * nbb;
                T rp = (T)0, drp = (T)0;
                for (int n = 0; n < nbb; ++n) {
                    rp += wp[n] * phi[n];
                    if (mode) drp += wp[n] * dphi[n];
                }
                val0 += rp * cj0[k];
                if (mode) val1 += (drp * uw) * cj0[k] + rp * cj1[k];
            }
            for (int a = 0; a < 3; ++a) {
                p0[c][a] += val0 * u[a];
                if (mode) p1[c][a] += val1 * u[a] + val0 * du[a];
            }
        }
    }
    for (int c = 0; c < Cv0; ++c)
        for (int a = 0; a < 3; ++a) {
            pdir[((size_t)i * Cv0 + c) * 3 + a] = p0[c][a];
            if (mode) pdird[((size_t)i * Cv0 + c) * 3 + a] = p1[c][a];
        }
}

// Force reverse of k_l0sb_fwd: differentiates primal pbar[i, c, a] into g_e and cnlb[j, k] (one thread per edge)
template <typename T>
__global__ void k_l0sb_force(int E, Dims D, T r0b, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                             const int* __restrict__ zsp, const T* __restrict__ vec, const T* __restrict__ cnl,
                             const T* __restrict__ Wsb, const T* __restrict__ pbar,
                             T* __restrict__ g, T* __restrict__ cnlb) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, r0b)) return;
    const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
    const T r2 = x0 * x0 + x1 * x1 + x2 * x2;
    if (r2 >= r0b * r0b) return;
    const int S = D.S, Cv0 = D.l0vec, C0nl = D.l0mlpc, nbb = D.nbb;
    T u[3], phi[kMaxNB], dphi[kMaxNB], ir = (T)1 / r0b;
    if (c_basis_r2) {
        u[0] = x0 * ir; u[1] = x1 * ir; u[2] = x2 * ir;
        radial_r2<T>(r2, r0b, warp, nbb, phi, dphi);
    } else {
        const T r = tsqrt(r2);
        if (r >= r0b) return;
        ir = (T)1 / r;
        u[0] = x0 * ir; u[1] = x1 * ir; u[2] = x2 * ir;
        radial<T>(r, r0b, warp, nbb, phi, dphi);
    }
    const int i = rcv[e], j = snd[e], zi = zsp[i], zj = zsp[j];
    T cj[4], cb[4] = {};
    for (int k = 0; k < C0nl; ++k) cj[k] = cnl[(size_t)j * C0nl + k];
    const size_t zbase = ((size_t)zi * S + zj) * Cv0 * C0nl * nbb;
    T gx = (T)0, gy = (T)0, gz = (T)0;
    for (int c = 0; c < Cv0; ++c) {
        const T* pb = pbar + ((size_t)i * Cv0 + c) * 3;
        const T pbu = pb[0] * u[0] + pb[1] * u[1] + pb[2] * u[2];
        T val_r = (T)0, dval_r = (T)0;
        for (int k = 0; k < C0nl; ++k) {
            const T* wp = Wsb + zbase + ((size_t)c * C0nl + k) * nbb;
            T rp = (T)0, drp = (T)0;
            for (int n = 0; n < nbb; ++n) { rp += wp[n] * phi[n]; drp += wp[n] * dphi[n]; }
            val_r += rp * cj[k];
            dval_r += drp * cj[k];
            cb[k] += rp * pbu;
        }
        const T cu = pbu * (c_basis_r2 ? dval_r : (dval_r - val_r * ir));
        const T cp = val_r * ir;
        gx += cu * u[0] + cp * pb[0];
        gy += cu * u[1] + cp * pb[1];
        gz += cu * u[2] + cp * pb[2];
    }
    g[3 * e + 0] += gx;
    g[3 * e + 1] += gy;
    g[3 * e + 2] += gz;
    for (int k = 0; k < C0nl; ++k) atomicAdd(cnlb + (size_t)j * C0nl + k, cb[k]);
}

// Dual parameter reverse of k_edge_Gv (when D.l0sweepb): maps Gvcb2 (primal + tangent) -> pbar (primal + tangent)
template <typename T>
__global__ void k_edge_pbar_dual(int N, int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                                 const T* __restrict__ vec, const T* __restrict__ v, const T* __restrict__ eps,
                                 const int* __restrict__ afr, const T* __restrict__ dGv2, T* __restrict__ pbar) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (edge_outside_rc<T>(vec + 3 * e, rc)) return;
    const int Lv = D.L >= 2 ? 2 : 1, nlm_v = l0v_nlm(D.L), F3 = 3 * D.l0vec, nb = D.nb;
    const size_t blk = (size_t)nlm_v * F3 * nb;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, nb, Lv, true, geo);
    const int i = rcv[e], j = snd[e];
    const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
    const T* ep = eps + 9 * afr[i];
    T w[3];
    for (int k = 0; k < 3; ++k)
        w[k] = pair_s<T>(e) * (v[3 * j + k] - v[3 * i + k]) + ep[3 * k] * x0 + ep[3 * k + 1] * x1 + ep[3 * k + 2] * x2;
    const T uw = geo.u[0] * w[0] + geo.u[1] * w[1] + geo.u[2] * w[2];
    const T* d0 = dGv2 + (size_t)i * blk;
    const T* d1 = dGv2 + ((size_t)N + i) * blk;
    T pb0[12] = {}, pb1[12] = {};
    for (int lm = 0; lm < nlm_v; ++lm) {
        const T yd = geo.gY[lm][0] * w[0] + geo.gY[lm][1] * w[1] + geo.gY[lm][2] * w[2];
        const T yu = geo.Y[lm] * uw;
        const T* dl0 = d0 + (size_t)lm * F3 * nb;
        const T* dl1 = d1 + (size_t)lm * F3 * nb;
        for (int n = 0; n < nb; ++n) {
            const T be = geo.Y[lm] * geo.phi[n];
            const T bed = yd * geo.phi[n] + yu * geo.dphi[n];
            for (int fa = 0; fa < F3; ++fa) {
                pb0[fa] += dl0[(size_t)fa * nb + n] * be + dl1[(size_t)fa * nb + n] * bed;
                pb1[fa] += dl1[(size_t)fa * nb + n] * be;
            }
        }
    }
    for (int fa = 0; fa < F3; ++fa) {
        atomicAdd(pbar + (size_t)j * F3 + fa, pb0[fa]);
        atomicAdd(pbar + ((size_t)N + j) * F3 + fa, pb1[fa]);
    }
}

// Dual parameter reverse of k_l0sb_fwd: maps pbar[2N, Cv0, 3] -> gWsb (via striped block-shared reduction) + cnlb[2N, C0nl]
template <typename T>
__global__ void k_l0sb_bwd(int N, int E, Dims D, T r0b, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                           const int* __restrict__ zsp, const T* __restrict__ vec, const T* __restrict__ v,
                           const T* __restrict__ eps, const int* __restrict__ afr, const T* __restrict__ cnl,
                           const T* __restrict__ Wsb, const T* __restrict__ pbar,
                           T* __restrict__ gWsb, T* __restrict__ cnlb, int nst) {
    extern __shared__ unsigned char smem_raw[];
    T* sgWsb = reinterpret_cast<T*>(smem_raw);
    const int S = D.S, Cv0 = D.l0vec, C0nl = D.l0mlpc, nbb = D.nbb;
    const int nw = S * S * Cv0 * C0nl * nbb;
    for (int idx = threadIdx.x; idx < nst * nw; idx += blockDim.x) sgWsb[idx] = (T)0;
    __syncthreads();
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E && !edge_outside_rc<T>(vec + 3 * e, r0b)) {
        const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
        const T r2 = x0 * x0 + x1 * x1 + x2 * x2;
        if (r2 < r0b * r0b) {
            T u[3], phi[kMaxNB], dphi[kMaxNB], ir = (T)1 / r0b;
            bool ok = true;
            if (c_basis_r2) {
                u[0] = x0 * ir; u[1] = x1 * ir; u[2] = x2 * ir;
                radial_r2<T>(r2, r0b, warp, nbb, phi, dphi);
            } else {
                const T r = tsqrt(r2);
                if (r >= r0b) ok = false;
                else {
                    ir = (T)1 / r;
                    u[0] = x0 * ir; u[1] = x1 * ir; u[2] = x2 * ir;
                    radial<T>(r, r0b, warp, nbb, phi, dphi);
                }
            }
            if (ok) {
                const int i = rcv[e], j = snd[e], zi = zsp[i], zj = zsp[j];
                const T* ep = eps + 9 * afr[i];
                T w[3];
                for (int a = 0; a < 3; ++a)
                    w[a] = pair_s<T>(e) * (v[3 * j + a] - v[3 * i + a]) + ep[3 * a] * x0 + ep[3 * a + 1] * x1 + ep[3 * a + 2] * x2;
                const T uw = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
                T du[3];
                if (c_basis_r2) { du[0] = w[0] * ir; du[1] = w[1] * ir; du[2] = w[2] * ir; }
                else { for (int a = 0; a < 3; ++a) du[a] = (w[a] - uw * u[a]) * ir; }
                T cj0[4], cj1[4], cb0[4] = {}, cb1[4] = {};
                for (int k = 0; k < C0nl; ++k) {
                    cj0[k] = cnl[(size_t)j * C0nl + k];
                    cj1[k] = cnl[((size_t)N + j) * C0nl + k];
                }
                const int zbase = ((zi * S + zj) * Cv0) * C0nl * nbb;
                const int stripe = (threadIdx.x % nst) * nw;
                for (int c = 0; c < Cv0; ++c) {
                    const T* pb0 = pbar + ((size_t)i * Cv0 + c) * 3;
                    const T* pb1 = pbar + (((size_t)N + i) * Cv0 + c) * 3;
                    const T p0u = pb0[0] * u[0] + pb0[1] * u[1] + pb0[2] * u[2];
                    const T p1u = pb1[0] * u[0] + pb1[1] * u[1] + pb1[2] * u[2];
                    const T p1du = pb1[0] * du[0] + pb1[1] * du[1] + pb1[2] * du[2];
                    const T p01 = p0u + p1du;
                    for (int k = 0; k < C0nl; ++k) {
                        const int base_ck = zbase + (c * C0nl + k) * nbb;
                        const T* wp = Wsb + base_ck;
                        T rp = (T)0, drp = (T)0;
                        for (int n = 0; n < nbb; ++n) {
                            rp += wp[n] * phi[n];
                            drp += wp[n] * dphi[n];
                            const T gw = (phi[n] * p01 + (dphi[n] * uw) * p1u) * cj0[k] + (phi[n] * p1u) * cj1[k];
                            atomicAdd(sgWsb + stripe + base_ck + n, gw);
                        }
                        cb0[k] += rp * p01 + (drp * uw) * p1u;
                        cb1[k] += rp * p1u;
                    }
                }
                for (int k = 0; k < C0nl; ++k) {
                    atomicAdd(cnlb + (size_t)j * C0nl + k, cb0[k]);
                    atomicAdd(cnlb + ((size_t)N + j) * C0nl + k, cb1[k]);
                }
            }
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < nw; idx += blockDim.x) {
        T s = (T)0;
        for (int b = 0; b < nst; ++b) s += sgWsb[b * nw + idx];
        atomicAdd(gWsb + idx, s);
    }
}

// Wave 11 (--l1-eqgate 1): Nonlinear many-body scalar-gated & CG-coupled equivariant messages (vs, vr, qs, qr).
//   ev[N, 3, 4] = Aeff[1] . Wev^T; eq[N, 5, 2] = Aeff[2] . Weq^T (when L>=2); eqg[N, Ng] = Hh . Weqg^T + beqg[z].
//   For each l=1 output (vs, vr): += sum_{a=0..3} g_a ev_a + (L>=2 ? g_4 half_M(eq_0, ev_0) : 0).
//   For each l=2 output (qs, qr): += (L>=2 ? g_0 eq_0 + g_1 eq_1 : 0) + g_s01 s2_ab(ev_0, ev_1) + g_s00 s2_ab(ev_0, ev_0).
//   Notice L==1 can generate l=2 quadrupoles purely from l=1 x l=1 -> l=2!
template <typename T>
__global__ void k_eqgate_fwd(int N, int L, int Cv, int Crv, int Cq, int Crq, int Ng,
                             const T* __restrict__ ev, const T* __restrict__ eq, const T* __restrict__ eqg,
                             T* __restrict__ vs, T* __restrict__ vr, T* __restrict__ qs, T* __restrict__ qr,
                             int tangent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int gv = 4 + (L >= 2 ? 1 : 0);
    const int Mq = (L >= 2) ? 2 : 0;
    const int gq = Mq + 2;
    const int Nv_out = Cv + Crv;
    const int Nq_out = Cq + Crq;

    T ev0[4][3], dev0[4][3] = {};
    for (int m = 0; m < 3; ++m) {
        for (int a = 0; a < 4; ++a) {
            ev0[a][m] = ev[((size_t)i * 3 + m) * 4 + a];
            if (tangent) dev0[a][m] = ev[(((size_t)N + i) * 3 + m) * 4 + a];
        }
    }
    T eq0[2][5] = {}, deq0[2][5] = {};
    T mv[3] = {}, dmv[3] = {};
    if (L >= 2 && eq) {
        for (int m = 0; m < 5; ++m) {
            for (int a = 0; a < 2; ++a) {
                eq0[a][m] = eq[((size_t)i * 5 + m) * 2 + a];
                if (tangent) deq0[a][m] = eq[(((size_t)N + i) * 5 + m) * 2 + a];
            }
        }
        eval_half_M<T>(eq0[0], ev0[0], mv);
        if (tangent) {
            T t1[3], t2[3];
            eval_half_M<T>(deq0[0], ev0[0], t1);
            eval_half_M<T>(eq0[0], dev0[0], t2);
            for (int m = 0; m < 3; ++m) dmv[m] = t1[m] + t2[m];
        }
    }
    T s01[5] = {}, ds01[5] = {}, s00[5] = {}, ds00[5] = {};
    if (Nq_out > 0) {
        eval_s2_ab<T>(ev0[0], ev0[1], s01);
        eval_s2_ab<T>(ev0[0], ev0[0], s00);
        if (tangent) {
            T t1[5], t2[5], t3[5];
            eval_s2_ab<T>(dev0[0], ev0[1], t1);
            eval_s2_ab<T>(ev0[0], dev0[1], t2);
            eval_s2_ab<T>(ev0[0], dev0[0], t3);
            for (int m = 0; m < 5; ++m) {
                ds01[m] = t1[m] + t2[m];
                ds00[m] = (T)2 * t3[m];
            }
        }
    }
    const T* g0 = eqg + (size_t)i * Ng;
    const T* g1 = tangent ? (eqg + ((size_t)N + i) * Ng) : nullptr;
    auto apply_v = [&](T* out, int K, int ch_off) {
        if (!out || K <= 0) return;
        for (int k = 0; k < K; ++k) {
            const int gb = (ch_off + k) * gv;
            for (int m = 0; m < 3; ++m) {
                T acc = (T)0;
                if (!tangent) {
                    for (int a = 0; a < 4; ++a) acc += g0[gb + a] * ev0[a][m];
                    if (L >= 2) acc += g0[gb + 4] * mv[m];
                    out[((size_t)i * 3 + m) * K + k] += acc;
                } else {
                    for (int a = 0; a < 4; ++a) acc += g1[gb + a] * ev0[a][m] + g0[gb + a] * dev0[a][m];
                    if (L >= 2) acc += g1[gb + 4] * mv[m] + g0[gb + 4] * dmv[m];
                    out[(((size_t)N + i) * 3 + m) * K + k] += acc;
                }
            }
        }
    };
    apply_v(vs, Cv, 0);
    apply_v(vr, Crv, Cv);
    auto apply_q = [&](T* out, int K, int q_off) {
        if (!out || K <= 0) return;
        for (int k = 0; k < K; ++k) {
            const int gb = Nv_out * gv + (q_off + k) * gq;
            for (int m = 0; m < 5; ++m) {
                T acc = (T)0;
                if (!tangent) {
                    if (L >= 2) acc += g0[gb + 0] * eq0[0][m] + g0[gb + 1] * eq0[1][m];
                    acc += g0[gb + Mq + 0] * s01[m] + g0[gb + Mq + 1] * s00[m];
                    out[((size_t)i * 5 + m) * K + k] += acc;
                } else {
                    if (L >= 2) {
                        acc += g1[gb + 0] * eq0[0][m] + g0[gb + 0] * deq0[0][m];
                        acc += g1[gb + 1] * eq0[1][m] + g0[gb + 1] * deq0[1][m];
                    }
                    acc += g1[gb + Mq + 0] * s01[m] + g0[gb + Mq + 0] * ds01[m];
                    acc += g1[gb + Mq + 1] * s00[m] + g0[gb + Mq + 1] * ds00[m];
                    out[(((size_t)N + i) * 5 + m) * K + k] += acc;
                }
            }
        }
    };
    apply_q(qs, Cq, 0);
    apply_q(qr, Crq, Cq);
}

template <typename T>
__global__ void k_eqgate_bwd(int N, int L, int Cv, int Crv, int Cq, int Crq, int Ng,
                             const T* __restrict__ ev, const T* __restrict__ eq, const T* __restrict__ eqg,
                             const T* __restrict__ vsb, const T* __restrict__ vrb,
                             const T* __restrict__ qsb, const T* __restrict__ qrb,
                             T* __restrict__ evb, T* __restrict__ eqb, T* __restrict__ eqgb,
                             int dual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int gv = 4 + (L >= 2 ? 1 : 0);
    const int Mq = (L >= 2) ? 2 : 0;
    const int gq = Mq + 2;
    const int Nv_out = Cv + Crv;
    const int Nq_out = Cq + Crq;

    T ev0[4][3], dev0[4][3] = {};
    for (int m = 0; m < 3; ++m) {
        for (int a = 0; a < 4; ++a) {
            ev0[a][m] = ev[((size_t)i * 3 + m) * 4 + a];
            if (dual) dev0[a][m] = ev[(((size_t)N + i) * 3 + m) * 4 + a];
        }
    }
    T eq0[2][5] = {}, deq0[2][5] = {};
    T mv[3] = {}, dmv[3] = {};
    if (L >= 2 && eq) {
        for (int m = 0; m < 5; ++m) {
            for (int a = 0; a < 2; ++a) {
                eq0[a][m] = eq[((size_t)i * 5 + m) * 2 + a];
                if (dual) deq0[a][m] = eq[(((size_t)N + i) * 5 + m) * 2 + a];
            }
        }
        eval_half_M<T>(eq0[0], ev0[0], mv);
        if (dual) {
            T t1[3], t2[3];
            eval_half_M<T>(deq0[0], ev0[0], t1);
            eval_half_M<T>(eq0[0], dev0[0], t2);
            for (int m = 0; m < 3; ++m) dmv[m] = t1[m] + t2[m];
        }
    }
    T s01[5] = {}, ds01[5] = {}, s00[5] = {}, ds00[5] = {};
    if (Nq_out > 0) {
        eval_s2_ab<T>(ev0[0], ev0[1], s01);
        eval_s2_ab<T>(ev0[0], ev0[0], s00);
        if (dual) {
            T t1[5], t2[5], t3[5];
            eval_s2_ab<T>(dev0[0], ev0[1], t1);
            eval_s2_ab<T>(ev0[0], dev0[1], t2);
            eval_s2_ab<T>(ev0[0], dev0[0], t3);
            for (int m = 0; m < 5; ++m) {
                ds01[m] = t1[m] + t2[m];
                ds00[m] = (T)2 * t3[m];
            }
        }
    }
    const T* g0 = eqg + (size_t)i * Ng;
    const T* g1 = dual ? (eqg + ((size_t)N + i) * Ng) : nullptr;
    T* gb0 = eqgb + (size_t)i * Ng;
    T* gb1 = dual ? (eqgb + ((size_t)N + i) * Ng) : nullptr;

    T evb0[4][3] = {}, evb1[4][3] = {};
    T eqb0[2][5] = {}, eqb1[2][5] = {};
    T mvb0[3] = {}, mvb1[3] = {};
    T s01b0[5] = {}, s01b1[5] = {}, s00b0[5] = {}, s00b1[5] = {};

    auto back_v = [&](const T* outb, int K, int ch_off) {
        if (!outb || K <= 0) return;
        for (int k = 0; k < K; ++k) {
            const int gb = (ch_off + k) * gv;
            T u0[3], u1[3] = {};
            for (int m = 0; m < 3; ++m) {
                u0[m] = outb[((size_t)i * 3 + m) * K + k];
                if (dual) u1[m] = outb[(((size_t)N + i) * 3 + m) * K + k];
            }
            for (int a = 0; a < 4; ++a) {
                T s0 = (T)0, s1 = (T)0;
                const T gv0 = g0[gb + a], gv1 = dual ? g1[gb + a] : (T)0;
                for (int m = 0; m < 3; ++m) {
                    s0 += u0[m] * ev0[a][m] + (dual ? u1[m] * dev0[a][m] : (T)0);
                    if (dual) s1 += u1[m] * ev0[a][m];
                    evb0[a][m] += gv0 * u0[m] + (dual ? gv1 * u1[m] : (T)0);
                    if (dual) evb1[a][m] += gv0 * u1[m];
                }
                gb0[gb + a] = s0;
                if (dual) gb1[gb + a] = s1;
            }
            if (L >= 2) {
                T s0 = (T)0, s1 = (T)0;
                const T gv0 = g0[gb + 4], gv1 = dual ? g1[gb + 4] : (T)0;
                for (int m = 0; m < 3; ++m) {
                    s0 += u0[m] * mv[m] + (dual ? u1[m] * dmv[m] : (T)0);
                    if (dual) s1 += u1[m] * mv[m];
                    mvb0[m] += gv0 * u0[m] + (dual ? gv1 * u1[m] : (T)0);
                    if (dual) mvb1[m] += gv0 * u1[m];
                }
                gb0[gb + 4] = s0;
                if (dual) gb1[gb + 4] = s1;
            }
        }
    };
    back_v(vsb, Cv, 0);
    back_v(vrb, Crv, Cv);

    auto back_q = [&](const T* outb, int K, int q_off) {
        if (!outb || K <= 0) return;
        for (int k = 0; k < K; ++k) {
            const int gb = Nv_out * gv + (q_off + k) * gq;
            T u0[5], u1[5] = {};
            for (int m = 0; m < 5; ++m) {
                u0[m] = outb[((size_t)i * 5 + m) * K + k];
                if (dual) u1[m] = outb[(((size_t)N + i) * 5 + m) * K + k];
            }
            if (L >= 2) {
                for (int a = 0; a < 2; ++a) {
                    T s0 = (T)0, s1 = (T)0;
                    const T gv0 = g0[gb + a], gv1 = dual ? g1[gb + a] : (T)0;
                    for (int m = 0; m < 5; ++m) {
                        s0 += u0[m] * eq0[a][m] + (dual ? u1[m] * deq0[a][m] : (T)0);
                        if (dual) s1 += u1[m] * eq0[a][m];
                        eqb0[a][m] += gv0 * u0[m] + (dual ? gv1 * u1[m] : (T)0);
                        if (dual) eqb1[a][m] += gv0 * u1[m];
                    }
                    gb0[gb + a] = s0;
                    if (dual) gb1[gb + a] = s1;
                }
            }
            {
                T s0 = (T)0, s1 = (T)0;
                const T gv0 = g0[gb + Mq + 0], gv1 = dual ? g1[gb + Mq + 0] : (T)0;
                for (int m = 0; m < 5; ++m) {
                    s0 += u0[m] * s01[m] + (dual ? u1[m] * ds01[m] : (T)0);
                    if (dual) s1 += u1[m] * s01[m];
                    s01b0[m] += gv0 * u0[m] + (dual ? gv1 * u1[m] : (T)0);
                    if (dual) s01b1[m] += gv0 * u1[m];
                }
                gb0[gb + Mq + 0] = s0;
                if (dual) gb1[gb + Mq + 0] = s1;
            }
            {
                T s0 = (T)0, s1 = (T)0;
                const T gv0 = g0[gb + Mq + 1], gv1 = dual ? g1[gb + Mq + 1] : (T)0;
                for (int m = 0; m < 5; ++m) {
                    s0 += u0[m] * s00[m] + (dual ? u1[m] * ds00[m] : (T)0);
                    if (dual) s1 += u1[m] * s00[m];
                    s00b0[m] += gv0 * u0[m] + (dual ? gv1 * u1[m] : (T)0);
                    if (dual) s00b1[m] += gv0 * u1[m];
                }
                gb0[gb + Mq + 1] = s0;
                if (dual) gb1[gb + Mq + 1] = s1;
            }
        }
    };
    back_q(qsb, Cq, 0);
    back_q(qrb, Crq, Cq);

    // Backprop CG bilinear products using exact duality: a . eval_half_M(Q, b) == Q : eval_s2_ab(a, b)
    if (L >= 2 && eq) {
        T t0[3], t1[3], q0[5], q1[5];
        eval_half_M<T>(eq0[0], mvb0, t0);
        eval_s2_ab<T>(mvb0, ev0[0], q0);
        for (int m = 0; m < 3; ++m) evb0[0][m] += t0[m];
        for (int m = 0; m < 5; ++m) eqb0[0][m] += q0[m];
        if (dual) {
            eval_half_M<T>(deq0[0], mvb1, t0);
            eval_half_M<T>(eq0[0], mvb1, t1);
            eval_s2_ab<T>(mvb1, dev0[0], q0);
            eval_s2_ab<T>(mvb1, ev0[0], q1);
            for (int m = 0; m < 3; ++m) { evb0[0][m] += t0[m]; evb1[0][m] += t1[m]; }
            for (int m = 0; m < 5; ++m) { eqb0[0][m] += q0[m]; eqb1[0][m] += q1[m]; }
        }
    }
    if (Nq_out > 0) {
        T a0[3], b0[3], c0[3];
        eval_half_M<T>(s01b0, ev0[1], a0);
        eval_half_M<T>(s01b0, ev0[0], b0);
        eval_half_M<T>(s00b0, ev0[0], c0);
        for (int m = 0; m < 3; ++m) {
            evb0[0][m] += a0[m] + (T)2 * c0[m];
            evb0[1][m] += b0[m];
        }
        if (dual) {
            T a1[3], b1[3], c1[3], a2[3], b2[3], c2[3];
            eval_half_M<T>(s01b1, dev0[1], a1);
            eval_half_M<T>(s01b1, ev0[1],  a2);
            eval_half_M<T>(s01b1, dev0[0], b1);
            eval_half_M<T>(s01b1, ev0[0],  b2);
            eval_half_M<T>(s00b1, dev0[0], c1);
            eval_half_M<T>(s00b1, ev0[0],  c2);
            for (int m = 0; m < 3; ++m) {
                evb0[0][m] += a1[m] + (T)2 * c1[m];
                evb1[0][m] += a2[m] + (T)2 * c2[m];
                evb0[1][m] += b1[m];
                evb1[1][m] += b2[m];
            }
        }
    }
    for (int m = 0; m < 3; ++m) {
        for (int a = 0; a < 4; ++a) {
            evb[((size_t)i * 3 + m) * 4 + a] = evb0[a][m];
            if (dual) evb[(((size_t)N + i) * 3 + m) * 4 + a] = evb1[a][m];
        }
    }
    if (L >= 2 && eqb) {
        for (int m = 0; m < 5; ++m) {
            for (int a = 0; a < 2; ++a) {
                eqb[((size_t)i * 5 + m) * 2 + a] = eqb0[a][m];
                if (dual) eqb[(((size_t)N + i) * 5 + m) * 2 + a] = eqb1[a][m];
            }
        }
    }
}

}  // namespace loupt
