#pragma once
// ============================================================================
// spline_lut.hpp — Smooth C^3-at-cutoff radial test functions and exact
// FP64 + FP16-packed cubic Hermite LUT builders for Loup-F v2 Gate 0.
//
// References:
//   - Loup_Foundation_Pareto.md §2 (smooth compact radial splines, C^2 joins)
//   - LoupMD-tcunimp/src/tcunimp/tc_unimp_s1_kernels.cuh (LUT_NI=64, uint4 h2)
// ============================================================================

#include "cuda_helpers.cuh"
#include <cmath>
#include <cstdint>
#include <vector>

namespace loup_f {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double uniform(double lo, double hi) {
        return lo + (hi - lo) * uniform01();
    }
    double normal() {
        double u1 = uniform01();
        if (u1 < 1e-15) u1 = 1e-15;
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
    }
};

// FP64 cubic polynomial coefficients on bin [k, k+1]: c0 + c1*xi + c2*xi^2 + c3*xi^3
struct CubicBinF64 {
    double c0, c1, c2, c3;
};

__host__ __device__ __forceinline__ void eval_cubic_f64(
    const CubicBinF64& b, double xi, double& v, double& dv)
{
    double t2 = b.c3 * xi + b.c2;
    double t1 = t2 * xi + b.c1;
    v  = t1 * xi + b.c0;
    dv = (b.c3 * xi + t2) * xi + t1;
}

// Smooth C^3-at-cutoff analytical channel on u in [0, 1]:
//   f(u) = (1 - u)^4 * (a0 + a1*cos(w1*u + p1) + a2*sin(w2*u + p2))
// Value, 1st, 2nd, and 3rd derivatives vanish identically at u = 1.
struct SmoothRadSpec {
    double a0, a1, a2, w1, w2, p1, p2;
};

inline void eval_smooth_spec(const SmoothRadSpec& s, double u, double& f, double& df_du) {
    if (u >= 1.0) { f = 0.0; df_du = 0.0; return; }
    if (u < 0.0) u = 0.0;
    double om = 1.0 - u;
    double om3 = om * om * om;
    double om4 = om3 * om;
    double th1 = s.w1 * u + s.p1;
    double th2 = s.w2 * u + s.p2;
    double g  = s.a0 + s.a1 * std::cos(th1) + s.a2 * std::sin(th2);
    double dg = -s.a1 * s.w1 * std::sin(th1) + s.a2 * s.w2 * std::cos(th2);
    f     = om4 * g;
    df_du = -4.0 * om3 * g + om4 * dg;
}

// Deterministic radial spec generator for (pair_id, chan_id)
inline SmoothRadSpec make_rad_spec(int pair_id, int chan_id, uint64_t salt, double amp = 0.35) {
    uint64_t seed = salt ^ (uint64_t(pair_id + 1) * 0x9e3779b97f4a7c15ULL)
                         ^ (uint64_t(chan_id + 17) * 0xbf58476d1ce4e5b9ULL);
    SplitMix64 rng(seed);
    SmoothRadSpec s;
    s.a0 = rng.uniform(-amp, amp);
    s.a1 = rng.uniform(-amp, amp);
    s.a2 = rng.uniform(-amp, amp);
    s.w1 = 2.0 + 1.1 * (chan_id % 6) + rng.uniform(0.0, 0.5);
    s.w2 = 3.0 + 0.9 * ((chan_id + 2) % 5) + rng.uniform(0.0, 0.5);
    s.p1 = rng.uniform(0.0, 6.2831853);
    s.p2 = rng.uniform(0.0, 6.2831853);
    return s;
}

// Build exact cubic Hermite spline over x in [0, LUT_NI] (u = x / LUT_NI)
inline void build_hermite_bins_f64(
    const SmoothRadSpec& spec, CubicBinF64* out_bins, int ni = LUT_NI)
{
    const double inv_ni = 1.0 / double(ni);
    for (int k = 0; k < ni; ++k) {
        double u0 = double(k) * inv_ni;
        double u1 = double(k + 1) * inv_ni;
        double y0, dy0_du, y1, dy1_du;
        eval_smooth_spec(spec, u0, y0, dy0_du);
        eval_smooth_spec(spec, u1, y1, dy1_du);
        double d0 = dy0_du * inv_ni;
        double d1 = dy1_du * inv_ni;
        out_bins[k].c0 = y0;
        out_bins[k].c1 = d0;
        out_bins[k].c2 = 3.0 * (y1 - y0) - 2.0 * d0 - d1;
        out_bins[k].c3 = 2.0 * (y0 - y1) + d0 + d1;
    }
}

// Pack two FP64 cubic bins (chan 2u and 2u+1) into one uint4 (4 x __half2)
inline uint4 pack_cubic_pair_h2(const CubicBinF64& b0, const CubicBinF64& b1) {
    return make_uint4(
        host_pack_h2((float)b0.c0, (float)b1.c0),
        host_pack_h2((float)b0.c1, (float)b1.c1),
        host_pack_h2((float)b0.c2, (float)b1.c2),
        host_pack_h2((float)b0.c3, (float)b1.c3));
}

// Build LUT for arbitrary (n_pairs, n_chans) where n_chans is even:
//   lut_f64 layout: [(pair * LUT_NI + lk) * n_chans + ch]
//   lut_h16 layout: [(pair * LUT_NI + lk) * (n_chans / 2) + ch/2]
inline void build_pair_lut_tables(
    int n_pairs, int n_chans, uint64_t salt, double amp,
    std::vector<CubicBinF64>& lut_f64, std::vector<uint4>& lut_h16)
{
    const int nu4 = n_chans / 2;
    lut_f64.resize((size_t)n_pairs * LUT_NI * n_chans);
    lut_h16.resize((size_t)n_pairs * LUT_NI * nu4);
    std::vector<CubicBinF64> tmp0(LUT_NI), tmp1(LUT_NI);
    for (int p = 0; p < n_pairs; ++p) {
        for (int u = 0; u < nu4; ++u) {
            SmoothRadSpec s0 = make_rad_spec(p, 2 * u + 0, salt, amp);
            SmoothRadSpec s1 = make_rad_spec(p, 2 * u + 1, salt, amp);
            build_hermite_bins_f64(s0, tmp0.data(), LUT_NI);
            build_hermite_bins_f64(s1, tmp1.data(), LUT_NI);
            for (int lk = 0; lk < LUT_NI; ++lk) {
                size_t base = (size_t)p * LUT_NI + lk;
                lut_f64[base * n_chans + 2 * u + 0] = tmp0[lk];
                lut_f64[base * n_chans + 2 * u + 1] = tmp1[lk];
                lut_h16[base * nu4 + u] = pack_cubic_pair_h2(tmp0[lk], tmp1[lk]);
            }
        }
    }
}

// Build shared N_BASIS radial LUT (Regime B) and compute exact equivalent per-pair LUT
// so Regime A and Regime B can be checked for bit-close parity on identical functions!
inline void build_factorized_basis_lut(
    int n_basis, uint64_t salt, double amp,
    std::vector<CubicBinF64>& basis_f64, std::vector<uint4>& basis_h16)
{
    const int nu4 = n_basis / 2;
    basis_f64.resize((size_t)LUT_NI * n_basis);
    basis_h16.resize((size_t)LUT_NI * nu4);
    std::vector<CubicBinF64> tmp0(LUT_NI), tmp1(LUT_NI);
    for (int u = 0; u < nu4; ++u) {
        SmoothRadSpec s0 = make_rad_spec(0, 2 * u + 0, salt, amp);
        SmoothRadSpec s1 = make_rad_spec(0, 2 * u + 1, salt, amp);
        build_hermite_bins_f64(s0, tmp0.data(), LUT_NI);
        build_hermite_bins_f64(s1, tmp1.data(), LUT_NI);
        for (int lk = 0; lk < LUT_NI; ++lk) {
            basis_f64[(size_t)lk * n_basis + 2 * u + 0] = tmp0[lk];
            basis_f64[(size_t)lk * n_basis + 2 * u + 1] = tmp1[lk];
            basis_h16[(size_t)lk * nu4 + u] = pack_cubic_pair_h2(tmp0[lk], tmp1[lk]);
        }
    }
}

} // namespace loup_f
