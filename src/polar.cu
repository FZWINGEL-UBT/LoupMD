#include "polar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "bundle.hpp"
#include "model.hpp"
#include "polar_h2_policy.hpp"
#include "polar_mesh.hpp"
#include "warp_fold.cuh"

namespace loup {

namespace {

constexpr int KI = 32;   // floats of per-k data: n (3), k (3), kappa (FC / k^2), wproj, Bd re (4), Bd im (4),
                         // Bf re (8), Bf im (8)
constexpr double TWO_PI = 6.283185307179586476925;

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sig_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float dsilu_f(float x) {
    const float s = sig_f(x);
    return s * (1.0f + x * (1.0f - s));
}

// Fractional coordinates as 32-bit fixed point (s * 2^32 mod 2^32): k . r / 2 pi = n . s mod 1 then comes out of
// wrapping integer arithmetic exactly (to 2^-32), whatever the size of n and of the cell.
__global__ void frac_kernel(int N, const double* __restrict__ pos, const double* __restrict__ minv,
                            unsigned* __restrict__ frac) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= N) return;
    const double x = pos[3 * a], y = pos[3 * a + 1], z = pos[3 * a + 2];
    // minv rows: s_d = sum_c minv[d][c] r_c (minv = inv(cell)^T)
    for (int d = 0; d < 3; ++d) {
        double s = minv[3 * d] * x + minv[3 * d + 1] * y + minv[3 * d + 2] * z;
        s -= floor(s);
        frac[3 * a + d] = (unsigned)(long long)(s * 4294967296.0);
    }
}

// sin / cos of 2 pi (n . s) from the fixed-point coordinates
__device__ __forceinline__ void kphase(const float* nk, unsigned s1, unsigned s2, unsigned s3, float& sn, float& cs) {
    const unsigned ph = (unsigned)(int)nk[0] * s1 + (unsigned)(int)nk[1] * s2 + (unsigned)(int)nk[2] * s3;
    // ph / 2^32 in [0, 1): use [-0.5, 0.5) for the best float resolution near 0
    const float f = (float)(int)ph * 2.3283064365386963e-10f;
    sincospif(2.0f * f, &sn, &cs);
}

// Structure factors per k over atoms: SC[k][j] = sum_a X[a][j] cos(theta_ak), SS likewise with sin (NC = 4, 8, 16).
// Accumulates in float32 over 1024-atom chunks (<= 8 terms per thread) and folds into double at each chunk boundary,
// avoiding 1/64-rate FP64 adds in the inner loop while matching feat_pass_kernel / grad_pass_kernel precision.
// NL < NC (S118, `mono`): only the NL columns 4 j are nonzero in X; the others are written as 0 without a pass.
template <int NC, int TK, int NL = NC>
__global__ void __launch_bounds__(TK * 32) sf_kernel_tiled(
    int N, int K, const float* __restrict__ kinfo, const unsigned* __restrict__ frac,
    const float* __restrict__ X, double* __restrict__ SC, double* __restrict__ SS) {
    constexpr int TILE = 128;
    constexpr int N4 = NC / 4;
    constexpr int LS = NL == NC ? 1 : 4;  // column stride of the live channels
    static_assert(NL == NC || NL * 4 <= NC, "live channels: all, or the columns 4 j");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int k = blockIdx.x * TK + warp;
    const bool valid_k = k < K;
    int n0 = 0, n1 = 0, n2 = 0;
    if (valid_k) {
        const float* nk = kinfo + k * KI;
        n0 = (int)nk[0]; n1 = (int)nk[1]; n2 = (int)nk[2];
    }
    __shared__ unsigned s_frac[3][TILE + 1];
    __shared__ float s_X[NL][TILE + 1];
    __shared__ double s_tot[TK][2 * NL];
    if (lane < 2 * NL) s_tot[warp][lane] = 0.0;

    for (int chunk = 0; chunk < N; chunk += 1024) {
        const int chunk_end = min(N, chunk + 1024);
        float fcs[2 * NL];  // the cos partials, then the sin partials
        float* const fc = fcs;
        float* const fs = fcs + NL;
        #pragma unroll
        for (int j = 0; j < 2 * NL; ++j) fcs[j] = 0.0f;

        for (int base = chunk; base < chunk_end; base += TILE) {
            const int cnt = min(TILE, chunk_end - base);
            __syncthreads();
            for (int i = tid; i < cnt * 3; i += TK * 32)
                s_frac[i % 3][i / 3] = __ldg(frac + (size_t)base * 3 + i);
            if constexpr (NL == NC) {
                const float4* X4 = reinterpret_cast<const float4*>(X);
                for (int i = tid; i < cnt * N4; i += TK * 32) {
                    const int al = i / N4, q = (i % N4) * 4;
                    const float4 v = __ldg(X4 + (int64_t)base * N4 + i);
                    s_X[q + 0][al] = v.x;
                    s_X[q + 1][al] = v.y;
                    s_X[q + 2][al] = v.z;
                    s_X[q + 3][al] = v.w;
                }
            } else {
                for (int i = tid; i < cnt * NL; i += TK * 32) {
                    const int al = i / NL, j = i % NL;
                    s_X[j][al] = __ldg(X + (int64_t)(base + al) * NC + j * LS);
                }
            }
            __syncthreads();
            if (valid_k) {
                for (int off = 0; off < cnt; off += 32) {
                    const int al = off + lane;
                    if (al < cnt) {
                        const unsigned ph = (unsigned)n0 * s_frac[0][al] + (unsigned)n1 * s_frac[1][al] +
                                            (unsigned)n2 * s_frac[2][al];
                        float s, c;
                        sincospif(2.0f * ((float)(int)ph * 2.3283064365386963e-10f), &s, &c);
                        #pragma unroll
                        for (int j = 0; j < NL; ++j) {
                            const float v = s_X[j][al];
                            fc[j] = fmaf(v, c, fc[j]);
                            fs[j] = fmaf(v, s, fs[j]);
                        }
                    }
                }
            }
        }
        if (valid_k) {
            // The split warp fold (src/warp_fold.cuh): the plain xor fold's sums, bit for bit, on far fewer FP64 adds.
            // Lane L ends with the sum of partial L >> SH; the first lane of each group adds it to the total.
            constexpr int SH = kWarpFoldShift<2 * NL>;
            const double tot = warp_fold_split<2 * NL>(fcs, lane);
            if ((lane & ((1 << SH) - 1)) == 0) s_tot[warp][lane >> SH] += tot;
        }
    }
    loup_sync32();
    if (valid_k && lane < NC) {
        const bool live = lane % LS == 0 && lane / LS < NL;
        SC[(int64_t)k * NC + lane] = live ? s_tot[warp][lane / LS] : 0.0;
        SS[(int64_t)k * NC + lane] = live ? s_tot[warp][NL + lane / LS] : 0.0;
    }
}

template <int NC, int NL = NC>
__global__ void __launch_bounds__(128) sf_kernel_1(int N, int K, const float* __restrict__ kinfo,
                                                   const unsigned* __restrict__ frac, const float* __restrict__ X,
                                                   double* __restrict__ SC, double* __restrict__ SS) {
    static_assert(NC % 4 == 0, "NC must be a multiple of 4 for float4 loads");
    static_assert(NL == NC || NL * 4 <= NC, "live channels: all, or the columns 4 j");
    constexpr int BLK = 128;
    constexpr int N4 = NC / 4;
    constexpr int LS = NL == NC ? 1 : 4;  // column stride of the live channels
    const int k = blockIdx.x;
    if (k >= K) return;
    const float* nk = kinfo + k * KI;
    const float n0 = nk[0], n1 = nk[1], n2 = nk[2];
    __shared__ unsigned s_frac[BLK * 3];
    __shared__ double red[4][2 * NL];
    __shared__ double tot[2 * NL];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 2 * NL) tot[tid] = 0.0;
    for (int chunk = 0; chunk < N; chunk += BLK * 8) {
        const int chunk_end = min(N, chunk + BLK * 8);
        float fcs[2 * NL];  // the cos partials, then the sin partials
        float* const fc = fcs;
        float* const fs = fcs + NL;
        #pragma unroll
        for (int j = 0; j < 2 * NL; ++j) fcs[j] = 0.0f;
        for (int base = chunk; base < chunk_end; base += BLK) {
            const int cnt = min(BLK, chunk_end - base);
            __syncthreads();
            for (int i = tid; i < cnt * 3; i += BLK) s_frac[i] = frac[(size_t)base * 3 + i];
            __syncthreads();
            if (tid < cnt) {
                const unsigned ph = (unsigned)(int)n0 * s_frac[3 * tid] + (unsigned)(int)n1 * s_frac[3 * tid + 1] +
                                    (unsigned)(int)n2 * s_frac[3 * tid + 2];
                float s, c;
                sincospif(2.0f * ((float)(int)ph * 2.3283064365386963e-10f), &s, &c);
                const int a = base + tid;
                if constexpr (NL == NC) {
                    const float4* X4 = reinterpret_cast<const float4*>(X);
                    #pragma unroll
                    for (int q = 0; q < N4; ++q) {
                        const float4 v = __ldg(X4 + (int64_t)a * N4 + q);
                        fc[4 * q + 0] = fmaf(v.x, c, fc[4 * q + 0]);
                        fs[4 * q + 0] = fmaf(v.x, s, fs[4 * q + 0]);
                        fc[4 * q + 1] = fmaf(v.y, c, fc[4 * q + 1]);
                        fs[4 * q + 1] = fmaf(v.y, s, fs[4 * q + 1]);
                        fc[4 * q + 2] = fmaf(v.z, c, fc[4 * q + 2]);
                        fs[4 * q + 2] = fmaf(v.z, s, fs[4 * q + 2]);
                        fc[4 * q + 3] = fmaf(v.w, c, fc[4 * q + 3]);
                        fs[4 * q + 3] = fmaf(v.w, s, fs[4 * q + 3]);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < NL; ++j) {
                        const float v = __ldg(X + (int64_t)a * NC + j * LS);
                        fc[j] = fmaf(v, c, fc[j]);
                        fs[j] = fmaf(v, s, fs[j]);
                    }
                }
            }
        }
        {  // the split warp fold, as in sf_kernel_tiled
            constexpr int SH = kWarpFoldShift<2 * NL>;
            const double part = warp_fold_split<2 * NL>(fcs, lane);
            if ((lane & ((1 << SH) - 1)) == 0) red[warp][lane >> SH] = part;
        }
        __syncthreads();
        if (tid < 2 * NL) {
            double v = 0.0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) v += red[w][tid];
            tot[tid] += v;
        }
    }
    __syncthreads();
    if (tid < 2 * NC) {
        const int j = tid % NC;
        const bool live = j % LS == 0 && j / LS < NL;
        (tid < NC ? SC : SS)[(int64_t)k * NC + j] = live ? tot[(tid < NC ? 0 : NL) + j / LS] : 0.0;
    }
}

template <int NC, int NL = NC>
static void launch_sf(cudaStream_t st, int N, int K, const float* kinfo, const unsigned* frac, const float* X,
                      double* SC, double* SS) {
    if (K >= 288) sf_kernel_tiled<NC, 8, NL><<<(K + 7) / 8, 256, 0, st>>>(N, K, kinfo, frac, X, SC, SS);
    else if (K >= 144) sf_kernel_tiled<NC, 4, NL><<<(K + 3) / 4, 128, 0, st>>>(N, K, kinfo, frac, X, SC, SS);
    else sf_kernel_1<NC, NL><<<K, 128, 0, st>>>(N, K, kinfo, frac, X, SC, SS);
}

// Forward feature coefficients per k and spin channel: rho from the structure factors, V = kappa rho,
// AB[k][ch][0..7] = beta w (Vr Pr + Vi Pi), AB[k][ch][8..15] = beta w (Vr Pi - Vi Pr).
__global__ void feat_coef_kernel(int K, const float* __restrict__ kinfo, float alpha, float beta,
                                 const double* __restrict__ SC, const double* __restrict__ SS, float* __restrict__ AB) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const float* ki = kinfo + k * KI;
    const float kap = ki[6], w = ki[7];
    for (int ch = 0; ch < 2; ++ch) {
        double rr = 0.0, ri = 0.0;
        for (int m = 0; m < 4; ++m) {
            const double c = SC[k * 8 + ch * 4 + m], s = SS[k * 8 + ch * 4 + m];
            const double br = ki[8 + m], bi = ki[12 + m];
            rr += br * c + bi * s;
            ri += bi * c - br * s;
        }
        const float vr = (float)(kap * alpha * rr), vi = (float)(kap * alpha * ri);
        for (int j = 0; j < 8; ++j) {
            const float pr = ki[16 + j], pi = ki[24 + j];
            AB[(k * 2 + ch) * 16 + j] = beta * w * (vr * pr + vi * pi);
            AB[(k * 2 + ch) * 16 + 8 + j] = beta * w * (vr * pi - vi * pr);
        }
    }
}

// f[a][ch][j] = sum_k AB_A cos + AB_B sin (2 channels x 8). One thread per atom, k-data tiled in shared memory.
// blockIdx.y takes the k range [y kc, (y + 1) kc): with one thread per atom a few thousand atoms fill under one
// warp per scheduler, so the k sum is split over blocks. With gridDim.y > 1 each chunk writes its double sums to
// part[y][a][16] and k_reduce_kernel adds the chunks in order (deterministic).
// MONO (S118, `mono`): only the raw features j = 0, 4 (the two widths' potentials) reach a nonzero weight; they are
// summed as before and the other 12 are written as 0.
template <bool MONO>
__global__ void __launch_bounds__(128) feat_pass_kernel(int N, int K, int kc, const float* __restrict__ kinfo,
                                                        const unsigned* __restrict__ frac, const float* __restrict__ AB,
                                                        float* __restrict__ f, double* __restrict__ part) {
    constexpr int TK = 64;
    constexpr int FPC = MONO ? 2 : 8;  // summed features per channel: raw j = i JS
    constexpr int JS = MONO ? 4 : 1;
    constexpr int NF = 2 * FPC;
    __shared__ float sk[TK][3];
    __shared__ float sab[TK][2 * NF];  // per k: [ch][A | B][FPC]
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned s1 = 0, s2 = 0, s3 = 0;
    if (a < N) {
        s1 = frac[3 * a];
        s2 = frac[3 * a + 1];
        s3 = frac[3 * a + 2];
    }
    double accd[NF];
    #pragma unroll
    for (int j = 0; j < NF; ++j) accd[j] = 0.0;
    const int kb = blockIdx.y * kc, ke = min(K, kb + kc);
    for (int k0 = kb; k0 < ke; k0 += TK) {
        const int nk = min(TK, ke - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < nk * 3; i += blockDim.x) sk[i / 3][i % 3] = kinfo[(k0 + i / 3) * KI + i % 3];
        for (int i = threadIdx.x; i < nk * 2 * NF; i += blockDim.x) {
            const int r = i % (2 * NF), ch = r / (2 * FPC), ab = (r / FPC) % 2, fi = r % FPC;
            sab[i / (2 * NF)][r] = AB[(int64_t)(k0 + i / (2 * NF)) * 32 + ch * 16 + ab * 8 + fi * JS];
        }
        __syncthreads();
        float acc[NF];  // per-tile partial sums, folded into double accumulators
        #pragma unroll
        for (int j = 0; j < NF; ++j) acc[j] = 0.0f;
        for (int kk = 0; kk < nk; ++kk) {
            float s, c;
            kphase(sk[kk], s1, s2, s3, s, c);
            #pragma unroll
            for (int ch = 0; ch < 2; ++ch)
                #pragma unroll
                for (int j = 0; j < FPC; ++j)
                    acc[ch * FPC + j] = fmaf(sab[kk][ch * 2 * FPC + j], c,
                                             fmaf(sab[kk][ch * 2 * FPC + FPC + j], s, acc[ch * FPC + j]));
        }
        #pragma unroll
        for (int j = 0; j < NF; ++j) accd[j] += (double)acc[j];
    }
    if (a < N) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int ch = j / 8, jr = j % 8;
            const double v = jr % JS == 0 && jr / JS < FPC ? accd[ch * FPC + jr / JS] : 0.0;
            if (gridDim.y == 1) f[(int64_t)a * 16 + j] = (float)v;
            else part[((int64_t)blockIdx.y * N + a) * 16 + j] = v;
        }
    }
}

// Backward coefficients per k. Features mode (energy_mode 0, 2 channels): from GA/GB (structure factors of the
// feature gradient g, nc = 16 as [ch][j]) -> dV -> drho; energy mode (1 channel): drho = 2 V/(2pi)^6 kappa rho with
// rho from the charge structure factors. Output per k and channel: Dq[4], Eq[4] in dk[k][ch][8].
__global__ void bwd_coef_kernel(int K, int nch, int energy_mode, const float* __restrict__ kinfo, float alpha,
                                float beta, float e_scale, const double* __restrict__ GA, const double* __restrict__ GB,
                                const double* __restrict__ SC, const double* __restrict__ SS, float* __restrict__ dk) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const float* ki = kinfo + k * KI;
    const float kap = ki[6], w = ki[7];
    for (int ch = 0; ch < nch; ++ch) {
        float dvr = 0.0f, dvi = 0.0f;
        if (energy_mode) {
            double rr = 0.0, ri = 0.0;
            for (int m = 0; m < 4; ++m) {
                const double c = SC[k * 4 + m], s = SS[k * 4 + m];
                rr += ki[8 + m] * c + ki[12 + m] * s;
                ri += ki[12 + m] * c - ki[8 + m] * s;
            }
            // E = e_scale sum_k kappa |rho|^2, rho = alpha (rr, ri): dE/drho = 2 e_scale kappa rho; expressed as dV
            // with drho = kappa dV below, so dV = 2 e_scale rho
            dvr = (float)(2.0 * e_scale * alpha * rr);
            dvi = (float)(2.0 * e_scale * alpha * ri);
        } else {
            for (int j = 0; j < 8; ++j) {
                const float ga = (float)GA[(int64_t)k * 16 + ch * 8 + j], gb = (float)GB[(int64_t)k * 16 + ch * 8 + j];
                const float pr = ki[16 + j], pi = ki[24 + j];
                dvr += ga * pr + gb * pi;
                dvi += ga * pi - gb * pr;
            }
            dvr *= beta * w;
            dvi *= beta * w;
        }
        const float drr = kap * dvr, dri = kap * dvi;
        for (int m = 0; m < 4; ++m) {
            const float br = ki[8 + m], bi = ki[12 + m];
            dk[(k * nch + ch) * 8 + m] = alpha * (drr * br + dri * bi);
            dk[(k * nch + ch) * 8 + 4 + m] = alpha * (drr * bi - dri * br);
        }
    }
}

// The k-space terms' strain derivative (MACE PR 1718 / FastMACE: the features and the energy see the strained cell):
// theta = k . r is strain invariant, k -> (I - eps) k and V -> V (1 + tr eps), so
// dE/deps_ab = -sum_k (dE/dk_a) k_b + delta_ab V dE/dV, with dE/dk through the GTO bases and kappa = FC / k^2 and
// dE/dV through alpha = (2 pi)^3 / V and e_scale = V / (2 pi)^6. Features mode (2 channels): SCq/SSq the charge
// structure factors of the step, GA/GB those of the feature gradient; energy mode (1 channel): SCq/SSq of the total
// charge. Accumulated into virial (xx, xy, xz, yy, yz, zz).
struct BasisConsts {
    float a0, a1, sd2;          // density: Br_0 = a0 e, Bi_{1+m} = -a1 e kp_m, e = exp(-sd2 k^2 / 2)
    float b0[2], b1[2], sf2[2]; // features, per sigma
};

__device__ __forceinline__ void basis_grad(float a0, float a1, float s2, float kx, float ky, float kz, float k2,
                                           float gr0, const float* gim, float& gx, float& gy, float& gz) {
    // gr0 = dE/dBr_0, gim[m] = dE/dBi_{1+m}; kp = (ky, kz, kx)
    const float e = expf(-0.5f * s2 * k2);
    const float br0 = a0 * e;
    gx += gr0 * (-s2 * kx * br0);
    gy += gr0 * (-s2 * ky * br0);
    gz += gr0 * (-s2 * kz * br0);
    const float kp[3] = {ky, kz, kx};
    float sdot = 0.0f;
    for (int m = 0; m < 3; ++m) sdot += gim[m] * kp[m];
    // d(-a1 e kp_m)/dk_a = -a1 e (delta(a, perm m) - s2 kp_m k_a)
    gy += -a1 * e * gim[0];
    gz += -a1 * e * gim[1];
    gx += -a1 * e * gim[2];
    gx += a1 * e * s2 * sdot * kx;
    gy += a1 * e * s2 * sdot * ky;
    gz += a1 * e * s2 * sdot * kz;
}

__global__ LOUP_HIP_BOUNDS(256) void lr_virial_kernel(int K, int energy_mode, const float* __restrict__ kinfo, BasisConsts bc, float alpha,
                                 float beta, float e_scale, const double* __restrict__ SCq, const double* __restrict__ SSq,
                                 const double* __restrict__ GA, const double* __restrict__ GB, double* __restrict__ virial) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double v[6] = {0, 0, 0, 0, 0, 0};
    if (k > 0 && k < K) {  // k = 0 does not move under strain and has kappa = 0
        const float* ki = kinfo + k * KI;
        const float kx = ki[3], ky = ki[4], kz = ki[5];
        const float k2 = kx * kx + ky * ky + kz * kz;
        const float kap = ki[6], w = ki[7];
        float dkap = 0.0f;
        double vol_term = 0.0;  // V dE/dV
        float gBr0 = 0.0f, gBi[3] = {0, 0, 0};
        float gPr[2] = {0, 0}, gPi[2][3] = {{0, 0, 0}, {0, 0, 0}};
        const int nch = energy_mode ? 1 : 2;
        for (int ch = 0; ch < nch; ++ch) {
            const int ld = energy_mode ? 4 : 8;
            float SC[4], SS[4];
            double rrd = 0.0, rid = 0.0;
            for (int m = 0; m < 4; ++m) {
                const double c = SCq[k * ld + ch * 4 + m], s = SSq[k * ld + ch * 4 + m];
                SC[m] = (float)c;
                SS[m] = (float)s;
                rrd += ki[8 + m] * c + ki[12 + m] * s;
                rid += ki[12 + m] * c - ki[8 + m] * s;
            }
            const float rr = (float)rrd, ri = (float)rid;
            const float pr_ = alpha * rr, pi_ = alpha * ri;
            float drr, dri;
            if (energy_mode) {
                // E_k = e_scale kappa alpha^2 |rr|^2 scales as 1 / V: V dE_k/dV = -E_k (no -2E + E cancellation)
                const double rho2 = (double)alpha * alpha * (rrd * rrd + rid * rid);
                dkap += (float)(e_scale * rho2);
                vol_term -= (double)e_scale * kap * rho2;
                drr = 2.0f * e_scale * kap * pr_;
                dri = 2.0f * e_scale * kap * pi_;
            } else {
                const float Vr = kap * pr_, Vi = kap * pi_;
                float dVr = 0.0f, dVi = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float ga = GA[(int64_t)k * 16 + ch * 8 + j], gb = GB[(int64_t)k * 16 + ch * 8 + j];
                    const float pr = ki[16 + j], pi = ki[24 + j];
                    dVr += ga * pr + gb * pi;
                    dVi += ga * pi - gb * pr;
                    // dE/dPr_j, dE/dPi_j (Pr only at m = 0, Pi only at m = 1..3)
                    const int s = j / 4, m = j % 4;
                    if (m == 0) gPr[s] += beta * w * (ga * Vr - gb * Vi);
                    else gPi[s][m - 1] += beta * w * (ga * Vi + gb * Vr);
                }
                dVr *= beta * w;
                dVi *= beta * w;
                dkap += dVr * pr_ + dVi * pi_;
                drr = kap * dVr;
                dri = kap * dVi;
                // the features scale as alpha (1 / V): V dE/dV = -alpha dE/dalpha
                vol_term -= (double)drr * rrd * alpha + (double)dri * rid * alpha;
            }
            gBr0 += alpha * (drr * SC[0] - dri * SS[0]);
            for (int m = 1; m < 4; ++m) gBi[m - 1] += alpha * (drr * SS[m] + dri * SC[m]);
        }
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        // kappa = FC / k^2
        const float dk = -2.0f * kap / k2 * dkap;
        gx += dk * kx;
        gy += dk * ky;
        gz += dk * kz;
        basis_grad(bc.a0, bc.a1, bc.sd2, kx, ky, kz, k2, gBr0, gBi, gx, gy, gz);
        if (!energy_mode)
            for (int s = 0; s < 2; ++s) basis_grad(bc.b0[s], bc.b1[s], bc.sf2[s], kx, ky, kz, k2, gPr[s], gPi[s], gx, gy, gz);
        v[0] = -(double)gx * kx + vol_term;
        v[1] = -0.5 * ((double)gx * ky + (double)gy * kx);
        v[2] = -0.5 * ((double)gx * kz + (double)gz * kx);
        v[3] = -(double)gy * ky + vol_term;
        v[4] = -0.5 * ((double)gy * kz + (double)gz * ky);
        v[5] = -(double)gz * kz + vol_term;
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        double x = v[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) x += loup_shfl_xor32(x, off);
        if ((threadIdx.x & 31) == 0 && x != 0.0) atomicAdd(virial + c, x);
    }
}

// Per-atom backward over k: dq[a][ch][m] += sum_k Dq c + Eq s; dtheta = sum_m q (-Dq s + Eq c)
// + sum_j g (-A s + B c) (receiver side, features mode); forces[a] -= sum_k dtheta k.
// k range over blockIdx.y as in feat_pass_kernel; with gridDim.y > 1 the chunk's dq sums (NCH * 4) and force terms
// (3) go to part[y][a][11] and k_reduce_kernel applies them in chunk order.
// MONO (S118, `mono`): q is nonzero on the monopoles only, g on the raw features j = 0, 4 only, and the dipoles' dq
// reaches only zero weights: the sums run over those columns (the dropped terms were fma(0, x, dth) = dth), dq is
// updated on the monopoles only.
template <int NCH, bool RECV, bool MONO = false>
__global__ void __launch_bounds__(128) grad_pass_kernel(int N, int K, int kc, const float* __restrict__ kinfo,
                                                        const unsigned* __restrict__ frac, const float* __restrict__ q,
                                                        int q_stride, const float* __restrict__ dk,
                                                        const float* __restrict__ g, const float* __restrict__ AB,
                                                        float* __restrict__ dq, int dq_stride, double* __restrict__ forces,
                                                        double* __restrict__ part) {
    constexpr int TK = 32;
    constexpr int NM = MONO ? 1 : 4;  // charge components per channel
    constexpr int GF = MONO ? 2 : 8;  // feature-gradient columns per channel: raw j = f GS
    constexpr int GS = MONO ? 4 : 1;
    __shared__ float sk[TK][6];
    __shared__ float sd[TK][NCH * 2 * NM];        // per k: [ch][D | E][NM]
    __shared__ float sab[TK][RECV ? 4 * GF : 1];  // per k: [ch][A | B][GF]
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned s1 = 0, s2 = 0, s3 = 0;
    float qa[NCH * NM], ga[RECV ? 2 * GF : 1];
    #pragma unroll
    for (int j = 0; j < NCH * NM; ++j) qa[j] = 0.0f;
    if (a < N) {
        s1 = frac[3 * a];
        s2 = frac[3 * a + 1];
        s3 = frac[3 * a + 2];
        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch)
            #pragma unroll
            for (int m = 0; m < NM; ++m) qa[ch * NM + m] = q[(int64_t)a * q_stride + ch * 4 + m];
        if (RECV)
            #pragma unroll
            for (int j = 0; j < 2 * GF; ++j) ga[j] = g[(int64_t)a * 16 + (j / GF) * 8 + (j % GF) * GS];
    }
    double dqd[NCH * NM], fxd = 0.0, fyd = 0.0, fzd = 0.0;
    #pragma unroll
    for (int j = 0; j < NCH * NM; ++j) dqd[j] = 0.0;
    const int kb = blockIdx.y * kc, ke = min(K, kb + kc);
    for (int k0 = kb; k0 < ke; k0 += TK) {
        float dqa[NCH * NM];  // per-tile partial sums, folded into double accumulators
        #pragma unroll
        for (int j = 0; j < NCH * NM; ++j) dqa[j] = 0.0f;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        const int nk = min(TK, ke - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < nk * 6; i += blockDim.x) sk[i / 6][i % 6] = kinfo[(k0 + i / 6) * KI + i % 6];
        for (int i = threadIdx.x; i < nk * NCH * 2 * NM; i += blockDim.x) {
            const int r = i % (NCH * 2 * NM), ch = r / (2 * NM), de = (r / NM) % 2, m = r % NM;
            sd[i / (NCH * 2 * NM)][r] = dk[(int64_t)(k0 + i / (NCH * 2 * NM)) * NCH * 8 + ch * 8 + de * 4 + m];
        }
        if (RECV)
            for (int i = threadIdx.x; i < nk * 4 * GF; i += blockDim.x) {
                const int r = i % (4 * GF), ch = r / (2 * GF), ab = (r / GF) % 2, f = r % GF;
                sab[i / (4 * GF)][r] = AB[(int64_t)(k0 + i / (4 * GF)) * 32 + ch * 16 + ab * 8 + f * GS];
            }
        __syncthreads();
        for (int kk = 0; kk < nk; ++kk) {
            float s, c;
            kphase(sk[kk], s1, s2, s3, s, c);
            float dth = 0.0f;
            #pragma unroll
            for (int ch = 0; ch < NCH; ++ch)
                #pragma unroll
                for (int m = 0; m < NM; ++m) {
                    const float D = sd[kk][ch * 2 * NM + m], Ee = sd[kk][ch * 2 * NM + NM + m];
                    dqa[ch * NM + m] = fmaf(D, c, fmaf(Ee, s, dqa[ch * NM + m]));
                    dth = fmaf(qa[ch * NM + m], Ee * c - D * s, dth);
                }
            if (RECV) {
                #pragma unroll
                for (int ch = 0; ch < 2; ++ch)
                    #pragma unroll
                    for (int j = 0; j < GF; ++j)
                        dth = fmaf(ga[ch * GF + j], sab[kk][ch * 2 * GF + GF + j] * c - sab[kk][ch * 2 * GF + j] * s,
                                   dth);
            }
            fx = fmaf(dth, sk[kk][3], fx);
            fy = fmaf(dth, sk[kk][4], fy);
            fz = fmaf(dth, sk[kk][5], fz);
        }
        #pragma unroll
        for (int j = 0; j < NCH * NM; ++j) dqd[j] += (double)dqa[j];
        fxd += fx;
        fyd += fy;
        fzd += fz;
    }
    if (a < N) {
        if (gridDim.y == 1) {
            #pragma unroll
            for (int ch = 0; ch < NCH; ++ch)
                #pragma unroll
                for (int m = 0; m < NM; ++m) dq[(int64_t)a * dq_stride + ch * 4 + m] += (float)dqd[ch * NM + m];
            atomicAdd(forces + 3 * a, -fxd);
            atomicAdd(forces + 3 * a + 1, -fyd);
            atomicAdd(forces + 3 * a + 2, -fzd);
        } else {
            double* p = part + ((int64_t)blockIdx.y * N + a) * 11;
            #pragma unroll
            for (int j = 0; j < NCH * 4; ++j) p[j] = j % 4 < NM ? dqd[(j / 4) * NM + j % 4] : 0.0;
            p[8] = fxd;
            p[9] = fyd;
            p[10] = fzd;
        }
    }
}

// The k chunks' partial sums in chunk order. width 16: f[a][j] = sum_y part (feat_pass). width 11: dq[a][j] +=
// sum_y part[..][j] (j < ndq), forces[a] -= sum_y part[..][8..10] (grad_pass).
__global__ void k_reduce_kernel(int N, int ks, int width, int ndq, const double* __restrict__ part,
                                float* __restrict__ out, int out_stride, double* __restrict__ forces) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * width) return;
    const int a = i / width, j = i - a * width;
    if (width == 11 && j >= ndq && j < 8) return;  // slots grad_pass<1> does not write
    double s = 0.0;
    for (int y = 0; y < ks; ++y) s += part[((int64_t)y * N + a) * width + j];
    if (width == 16) out[(int64_t)a * 16 + j] = (float)s;
    else if (j < 8) { if (j < ndq) out[(int64_t)a * out_stride + j] += (float)s; }
    else atomicAdd(forces + 3 * a + (j - 8), -s);
}

// SF of the feature gradient needs g [N][16]; the energy needs SF of qt = q_a + q_b [N][4].
// When an external electrostatic field is active (ext_phi != nullptr), also accumulates
// E_ext = sum_a (q_a^tot * phi_{a,0} + p_a^tot . grad_phi_{a,0}) into `energy` in FP64
// (Batatia et al. 2026, arXiv:2602.19411).
__global__ LOUP_HIP_BOUNDS(256) void qtot_kernel(int N, const float* __restrict__ q, float* __restrict__ qt,
                            const double* __restrict__ ext_phi = nullptr,
                            const double* __restrict__ ext_grad = nullptr, double* __restrict__ energy = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0.0;
    if (i < N * 4) {
        const int a = i / 4, m = i % 4;
        const float v = q[a * 8 + m] + q[a * 8 + 4 + m];
        qt[i] = v;
        if (ext_phi) {
            const double w = m == 0 ? ext_phi[(size_t)a * 2]
                           : m == 1 ? ext_grad[(size_t)a * 6 + 1]
                           : m == 2 ? ext_grad[(size_t)a * 6 + 2]
                                    : ext_grad[(size_t)a * 6 + 0];
            e = (double)v * w;
        }
    }
    if (ext_phi) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += loup_shfl_xor32(e, off);
        if ((threadIdx.x & 31) == 0 && e != 0.0) atomicAdd(energy, e);
    }
}

__global__ LOUP_HIP_BOUNDS(256) void energy_kernel(int K, const float* __restrict__ kinfo, float alpha, float e_scale,
                              const double* __restrict__ SC, const double* __restrict__ SS, double* __restrict__ energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0.0;
    if (k < K) {
        const float* ki = kinfo + k * KI;
        double rr = 0.0, ri = 0.0;
        for (int m = 0; m < 4; ++m) {
            rr += ki[8 + m] * SC[k * 4 + m] + ki[12 + m] * SS[k * 4 + m];
            ri += ki[12 + m] * SC[k * 4 + m] - ki[8 + m] * SS[k * 4 + m];
        }
        rr *= alpha;
        ri *= alpha;
        e = (double)e_scale * (double)ki[6] * (rr * rr + ri * ri);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) e += loup_shfl_xor32(e, off);
    if ((threadIdx.x & 31) == 0 && e != 0.0) atomicAdd(energy, e);
}

// pot[a][ch*8+j] = (f[a][ch][perm j] - si_j q[a][ch][idx j]) / norms_j
struct FeatConsts {
    float norms[8], si[8];
    int idx[8], perm[8];
};

__global__ LOUP_HIP_BOUNDS(256) void pot_fwd_kernel(int N, FeatConsts fc, const float* __restrict__ f, const float* __restrict__ q,
                               float* __restrict__ pot, const float* __restrict__ f_ext = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * 16) return;
    const int a = i / 16, ch = (i % 16) / 8, j = i % 8;
    const int r = fc.perm[j];
    float raw = f[a * 16 + ch * 8 + r];
    if (f_ext) raw += 0.5f * f_ext[a * 8 + r];
    pot[i] = (raw - fc.si[j] * q[a * 8 + ch * 4 + fc.idx[j]]) / fc.norms[j];
}

// Assemble exact total energy derivatives w.r.t. external field inputs (phi_ext [N, 2], grad_phi_ext [N, 2, 3])
// and add exact conservative nuclear forces F_a^ext = -sum_s (dphi_{a,s} * grad_phi_{a,s} + dgrad_{a,s} . hess_phi_{a,s})
// (Batatia et al. 2026, arXiv:2602.19411).
__global__ LOUP_HIP_BOUNDS(256) void ext_adjoint_force_kernel(int N, double c0_0, double c0_1, double c1_0, double c1_1, int has_hess,
                                         const float* __restrict__ qt, const double* __restrict__ ext_g,
                                         const double* __restrict__ ext_grad, const double* __restrict__ ext_hess,
                                         double* __restrict__ out_dphi, double* __restrict__ out_dgrad,
                                         double* __restrict__ forces) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= N) return;
    const double q  = (double)qt[(size_t)a * 4 + 0];
    const double py = (double)qt[(size_t)a * 4 + 1];
    const double pz = (double)qt[(size_t)a * 4 + 2];
    const double px = (double)qt[(size_t)a * 4 + 3];
    const double* g = ext_g + (size_t)a * 8;

    const double dphi0 = q  + c0_0 * g[0];
    const double dgx0  = px + c1_0 * g[3];  // raw m=3 -> x
    const double dgy0  = py + c1_0 * g[1];  // raw m=1 -> y
    const double dgz0  = pz + c1_0 * g[2];  // raw m=2 -> z

    const double dphi1 = c0_1 * g[4];
    const double dgx1  = c1_1 * g[7];       // raw m=3 -> x
    const double dgy1  = c1_1 * g[5];       // raw m=1 -> y
    const double dgz1  = c1_1 * g[6];       // raw m=2 -> z

    out_dphi[(size_t)a * 2 + 0] = dphi0;
    out_dphi[(size_t)a * 2 + 1] = dphi1;
    out_dgrad[(size_t)a * 6 + 0] = dgx0;
    out_dgrad[(size_t)a * 6 + 1] = dgy0;
    out_dgrad[(size_t)a * 6 + 2] = dgz0;
    out_dgrad[(size_t)a * 6 + 3] = dgx1;
    out_dgrad[(size_t)a * 6 + 4] = dgy1;
    out_dgrad[(size_t)a * 6 + 5] = dgz1;

    if (forces) {
        const double* gr = ext_grad + (size_t)a * 6;
        double fx = dphi0 * gr[0] + dphi1 * gr[3];
        double fy = dphi0 * gr[1] + dphi1 * gr[4];
        double fz = dphi0 * gr[2] + dphi1 * gr[5];
        if (has_hess && ext_hess) {
            const double* h0 = ext_hess + (size_t)a * 12;
            const double* h1 = h0 + 6;
            fx += dgx0 * h0[0] + dgy0 * h0[1] + dgz0 * h0[2] + dgx1 * h1[0] + dgy1 * h1[1] + dgz1 * h1[2];
            fy += dgx0 * h0[1] + dgy0 * h0[3] + dgz0 * h0[4] + dgx1 * h1[1] + dgy1 * h1[3] + dgz1 * h1[4];
            fz += dgx0 * h0[2] + dgy0 * h0[4] + dgz0 * h0[5] + dgx1 * h1[2] + dgy1 * h1[4] + dgz1 * h1[5];
        }
        forces[(size_t)a * 3 + 0] -= fx;
        forces[(size_t)a * 3 + 1] -= fy;
        forces[(size_t)a * 3 + 2] -= fz;
    }
}

// g[a][ch][perm j] = dpot / norms (the gradient of the raw features); dq[a][ch][idx j] -= si_j dpot / norms.
// When ext_g != nullptr, also accumulates 0.5 * (g[a, 0, r] + g[a, 1, r]) across SCF recursion steps
// (adjacent lanes 2a and 2a+1 hold the two spins of atom a).
__global__ LOUP_HIP_BOUNDS(256) void pot_bwd_kernel(int N, FeatConsts fc, const float* __restrict__ dpot, float* __restrict__ g,
                               float* __restrict__ dq, double* __restrict__ ext_g = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * 2) return;
    const int a = i / 2, ch = i % 2;
    const unsigned mask = ext_g ? loup_activemask32() : 0u;
    for (int j = 0; j < 8; ++j) {
        const float d = dpot[a * 16 + ch * 8 + j] / fc.norms[j];
        const int r = fc.perm[j];
        g[a * 16 + ch * 8 + r] = d;
        dq[a * 8 + ch * 4 + fc.idx[j]] -= fc.si[j] * d;
        if (ext_g) {
            const float d_other = loup_shfl_xor_mask(mask, d, 1);
            if (ch == 0) ext_g[(size_t)a * 8 + r] += 0.5 * ((double)d + (double)d_other);
        }
    }
}

__global__ void add_bias_kernel(int64_t rows, int cols, const float* __restrict__ b, float* __restrict__ x, int ld) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    x[(i / cols) * ld + i % cols] += b[i % cols];
}

// Bias + LayerNorm (eps 1e-5, biased variance) + SiLU per row, one warp per row (H <= 256). z += b in place (the
// backward reads the biased pre-activation; each lane rereads only the elements it wrote), then out = silu(LN(z)).
__global__ LOUP_HIP_BOUNDS(128) void bias_ln_silu_fwd_kernel(int N, int H, const float* __restrict__ b, float* __restrict__ z,
                                        const float* __restrict__ g, const float* __restrict__ be,
                                        float* __restrict__ out, float* __restrict__ stat) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= N) return;
    float* zr = z + (int64_t)r * H;
    float s = 0.0f;
    for (int j = lane; j < H; j += 32) {
        const float v = zr[j] + b[j];
        zr[j] = v;
        s += v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
    const float mean = s / H;
    float s2 = 0.0f;  // two-pass variance (no E[x^2] - mean^2 cancellation)
    for (int j = lane; j < H; j += 32) s2 += (zr[j] - mean) * (zr[j] - mean);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
    const float var = s2 / H;
    const float rstd = 1.0f / sqrtf(var + 1e-5f);
    for (int j = lane; j < H; j += 32) {
        const float y = g[j] * (zr[j] - mean) * rstd + be[j];
        out[(int64_t)r * H + j] = silu_f(y);
    }
    if (lane == 0) {
        stat[2 * r] = mean;
        stat[2 * r + 1] = rstd;
    }
}

// Species-indexed bias + LayerNorm (eps 1e-5, biased variance) + SiLU per row (Component 1: src_emb -> mlp_b0[sp]).
__global__ LOUP_HIP_BOUNDS(128) void bias_sp_ln_silu_fwd_kernel(int N, int H, const float* __restrict__ b_sp,
                                                                const int* __restrict__ sp, float* __restrict__ z,
                                                                const float* __restrict__ g,
                                                                const float* __restrict__ be, float* __restrict__ out,
                                                                float* __restrict__ stat) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= N) return;
    const float* b = b_sp + (int64_t)sp[r] * H;
    float* zr = z + (int64_t)r * H;
    float s = 0.0f;
    for (int j = lane; j < H; j += 32) {
        const float v = zr[j] + b[j];
        zr[j] = v;
        s += v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
    const float mean = s / H;
    float s2 = 0.0f;
    for (int j = lane; j < H; j += 32) s2 += (zr[j] - mean) * (zr[j] - mean);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
    const float var = s2 / H;
    const float rstd = 1.0f / sqrtf(var + 1e-5f);
    for (int j = lane; j < H; j += 32) {
        const float y = g[j] * (zr[j] - mean) * rstd + be[j];
        out[(int64_t)r * H + j] = silu_f(y);
    }
    if (lane == 0) {
        stat[2 * r] = mean;
        stat[2 * r + 1] = rstd;
    }
}

// dz from dout (gradient of the SiLU output)
// May run in place (dz == dout): each element is read before the same thread overwrites it.
__global__ LOUP_HIP_BOUNDS(128) void ln_silu_bwd_kernel(int N, int H, const float* __restrict__ z, const float* __restrict__ g,
                                   const float* __restrict__ be, const float* __restrict__ stat, const float* dout,
                                   float* dz) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= N) return;
    const float mean = stat[2 * r], rstd = stat[2 * r + 1];
    float m1 = 0.0f, m2 = 0.0f;
    for (int j = lane; j < H; j += 32) {
        const float xh = (z[(int64_t)r * H + j] - mean) * rstd;
        const float y = g[j] * xh + be[j];
        const float dxh = dout[(int64_t)r * H + j] * dsilu_f(y) * g[j];
        m1 += dxh;
        m2 += dxh * xh;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m1 += loup_shfl_xor32(m1, off);
        m2 += loup_shfl_xor32(m2, off);
    }
    m1 /= H;
    m2 /= H;
    for (int j = lane; j < H; j += 32) {
        const float xh = (z[(int64_t)r * H + j] - mean) * rstd;
        const float y = g[j] * xh + be[j];
        const float dxh = dout[(int64_t)r * H + j] * dsilu_f(y) * g[j];
        dz[(int64_t)r * H + j] = rstd * (dxh - m1 - xh * m2);
    }
}

// 2D float4 zero-division inv / bcast_mul / bcast_mul_bwd / inv_bwd kernels (C % 4 == 0 always in MACE-POLAR)
__global__ void inv_kernel(int N, int C, int lmax, const float* __restrict__ f0, const float* __restrict__ f1,
                           const float* __restrict__ f2, const float* __restrict__ z0, const float* __restrict__ z1,
                           const float* __restrict__ z2, const float* __restrict__ emb, const int* __restrict__ sp,
                           float* __restrict__ x0, int x0_ld = 0) {
    const int C4 = C >> 2;
    const int ld4 = x0_ld > 0 ? (x0_ld >> 2) : (2 * C4);
    const int a = blockIdx.x;
    if (a >= N) return;
    const int sp_a = emb ? sp[a] : 0;
    for (int u = threadIdx.x; u < C4; u += blockDim.x) {
        const float4 a0 = reinterpret_cast<const float4*>(f0)[(int64_t)a * C4 + u];
        const float4 b0 = reinterpret_cast<const float4*>(z0)[(int64_t)a * C4 + u];
        float sx = a0.x * b0.x, sy = a0.y * b0.y, sz = a0.z * b0.z, sw = a0.w * b0.w;
        if (lmax >= 1) {
            const float4* f14 = reinterpret_cast<const float4*>(f1) + (int64_t)a * 3 * C4 + u;
            const float4* z14 = reinterpret_cast<const float4*>(z1) + (int64_t)a * 3 * C4 + u;
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float4 fv = f14[(int64_t)m * C4], zv = z14[(int64_t)m * C4];
                sx = fmaf(fv.x, zv.x, sx); sy = fmaf(fv.y, zv.y, sy);
                sz = fmaf(fv.z, zv.z, sz); sw = fmaf(fv.w, zv.w, sw);
            }
        }
        if (lmax >= 2) {
            const float4* f24 = reinterpret_cast<const float4*>(f2) + (int64_t)a * 5 * C4 + u;
            const float4* z24 = reinterpret_cast<const float4*>(z2) + (int64_t)a * 5 * C4 + u;
            #pragma unroll
            for (int m = 0; m < 5; ++m) {
                const float4 fv = f24[(int64_t)m * C4], zv = z24[(int64_t)m * C4];
                sx = fmaf(fv.x, zv.x, sx); sy = fmaf(fv.y, zv.y, sy);
                sz = fmaf(fv.z, zv.z, sz); sw = fmaf(fv.w, zv.w, sw);
            }
        }
        reinterpret_cast<float4*>(x0)[(int64_t)a * ld4 + u] = make_float4(sx, sy, sz, sw);
        if (emb) reinterpret_cast<float4*>(x0)[(int64_t)a * ld4 + C4 + u] =
                     reinterpret_cast<const float4*>(emb)[(int64_t)sp_a * C4 + u];
    }
}

__global__ void bcast_mul_kernel(int N, int C, int d, const float* __restrict__ x, const float* __restrict__ P,
                                 const float* __restrict__ pb, float* __restrict__ out) {
    const int C4 = C >> 2;
    const int a = blockIdx.x;
    if (a >= N) return;
    for (int u = threadIdx.x; u < C4; u += blockDim.x) {
        float4 p = reinterpret_cast<const float4*>(P)[(int64_t)a * C4 + u];
        if (pb) {
            const float4 b = reinterpret_cast<const float4*>(pb)[u];
            p.x += b.x; p.y += b.y; p.z += b.z; p.w += b.w;
        }
        const float4* x4 = reinterpret_cast<const float4*>(x) + (int64_t)a * d * C4 + u;
        float4* o4 = reinterpret_cast<float4*>(out) + (int64_t)a * d * C4 + u;
        for (int m = 0; m < d; ++m) {
            const float4 xv = x4[(int64_t)m * C4];
            o4[(int64_t)m * C4] = make_float4(xv.x * p.x, xv.y * p.y, xv.z * p.z, xv.w * p.w);
        }
    }
}

__global__ void bcast_mul_bwd_kernel(int N, int C, int d, const float* __restrict__ x, const float* __restrict__ P,
                                     const float* __restrict__ pb, const float* __restrict__ dout,
                                     float* __restrict__ dx, float* __restrict__ dP, int dP_ld) {
    const int C4 = C >> 2, ld4 = dP_ld >> 2;
    const int a = blockIdx.x;
    if (a >= N) return;
    for (int u = threadIdx.x; u < C4; u += blockDim.x) {
        float4 p = reinterpret_cast<const float4*>(P)[(int64_t)a * ld4 + u];
        if (pb) {
            const float4 b = reinterpret_cast<const float4*>(pb)[u];
            p.x += b.x; p.y += b.y; p.z += b.z; p.w += b.w;
        }
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(x) + (int64_t)a * d * C4 + u;
        const float4* do4 = reinterpret_cast<const float4*>(dout) + (int64_t)a * d * C4 + u;
        float4* dx4 = dx ? reinterpret_cast<float4*>(dx) + (int64_t)a * d * C4 + u : nullptr;
        for (int m = 0; m < d; ++m) {
            const float4 dv = do4[(int64_t)m * C4];
            const float4 xv = x4[(int64_t)m * C4];
            if (dx4) {
                float4 cur = dx4[(int64_t)m * C4];
                cur.x = fmaf(dv.x, p.x, cur.x); cur.y = fmaf(dv.y, p.y, cur.y);
                cur.z = fmaf(dv.z, p.z, cur.z); cur.w = fmaf(dv.w, p.w, cur.w);
                dx4[(int64_t)m * C4] = cur;
            }
            ax = fmaf(dv.x, xv.x, ax); ay = fmaf(dv.y, xv.y, ay);
            az = fmaf(dv.z, xv.z, az); aw = fmaf(dv.w, xv.w, aw);
        }
        if (dP) reinterpret_cast<float4*>(dP)[(int64_t)a * ld4 + u] = make_float4(ax, ay, az, aw);
    }
}

__global__ void inv_bwd_kernel(int N, int C, int d, const float* __restrict__ dinv, int dinv_ld,
                               const float* __restrict__ fm, const float* __restrict__ Z, float* __restrict__ dfm,
                               float* __restrict__ dZ) {
    const int C4 = C >> 2, ld4 = dinv_ld >> 2;
    const int a = blockIdx.x;
    if (a >= N) return;
    for (int u = threadIdx.x; u < C4; u += blockDim.x) {
        const float4 g = reinterpret_cast<const float4*>(dinv)[(int64_t)a * ld4 + u];
        const float4* fm4 = reinterpret_cast<const float4*>(fm) + (int64_t)a * d * C4 + u;
        const float4* z4  = reinterpret_cast<const float4*>(Z)  + (int64_t)a * d * C4 + u;
        float4* dfm4      = reinterpret_cast<float4*>(dfm)      + (int64_t)a * d * C4 + u;
        float4* dz4       = reinterpret_cast<float4*>(dZ)       + (int64_t)a * d * C4 + u;
        for (int m = 0; m < d; ++m) {
            const float4 fv = fm4[(int64_t)m * C4];
            const float4 zv = z4[(int64_t)m * C4];
            float4 df = dfm4[(int64_t)m * C4];
            df.x = fmaf(g.x, zv.x, df.x); df.y = fmaf(g.y, zv.y, df.y);
            df.z = fmaf(g.z, zv.z, df.z); df.w = fmaf(g.w, zv.w, df.w);
            dfm4[(int64_t)m * C4] = df;
            dz4[(int64_t)m * C4] = make_float4(g.x * fv.x, g.y * fv.y, g.z * fv.z, g.w * fv.w);
        }
    }
}

// Merged q + v local-electron-energy inv_bwd (non-Schur fallback): eliminates 1x dh[L-1][l] RMW (16 KB/at).
__global__ void le_inv_bwd_merged_kernel(int N, int C, int d, const float* __restrict__ dx0,
                                         const float* __restrict__ hL, const float* __restrict__ Zq,
                                         const float* __restrict__ Zv, float* __restrict__ dhL,
                                         float* __restrict__ dZq, float* __restrict__ dZv) {
    const int C4 = C >> 2, ld4 = (2 * C) >> 2;
    const int a = blockIdx.x;
    if (a >= N) return;
    for (int u = threadIdx.x; u < C4; u += blockDim.x) {
        const float4 gq = reinterpret_cast<const float4*>(dx0)[(int64_t)a * ld4 + u];
        const float4 gv = reinterpret_cast<const float4*>(dx0)[(int64_t)a * ld4 + C4 + u];
        const float4* h4  = reinterpret_cast<const float4*>(hL)  + (int64_t)a * d * C4 + u;
        const float4* zq4 = reinterpret_cast<const float4*>(Zq)  + (int64_t)a * d * C4 + u;
        const float4* zv4 = reinterpret_cast<const float4*>(Zv)  + (int64_t)a * d * C4 + u;
        float4* dh4       = reinterpret_cast<float4*>(dhL)       + (int64_t)a * d * C4 + u;
        float4* dzq4      = reinterpret_cast<float4*>(dZq)       + (int64_t)a * d * C4 + u;
        float4* dzv4      = reinterpret_cast<float4*>(dZv)       + (int64_t)a * d * C4 + u;
        for (int m = 0; m < d; ++m) {
            const float4 hv = h4[(int64_t)m * C4];
            const float4 qv = zq4[(int64_t)m * C4];
            const float4 vv = zv4[(int64_t)m * C4];
            float4 dh = dh4[(int64_t)m * C4];
            dh.x = fmaf(gq.x, qv.x, fmaf(gv.x, vv.x, dh.x));
            dh.y = fmaf(gq.y, qv.y, fmaf(gv.y, vv.y, dh.y));
            dh.z = fmaf(gq.z, qv.z, fmaf(gv.z, vv.z, dh.z));
            dh.w = fmaf(gq.w, qv.w, fmaf(gv.w, vv.w, dh.w));
            dh4[(int64_t)m * C4] = dh;
            dzq4[(int64_t)m * C4] = make_float4(gq.x * hv.x, gq.y * hv.y, gq.z * hv.z, gq.w * hv.w);
            dzv4[(int64_t)m * C4] = make_float4(gv.x * hv.x, gv.y * hv.y, gv.z * hv.z, gv.w * hv.w);
        }
    }
}

// Per-row hgemm2 exponent helper matching h2r_exp_ceil in hgemm2.cu with mandatory e > -115 underflow guard.
__device__ __forceinline__ int8_t polar_h2r_exp(float am) {
    if (!(am > 0.0f) || !isfinite(am)) return (int8_t)-127;
    const uint32_t u = __float_as_uint(am);
    int e = (int)((u >> 23) & 0xffu) - 127 + 1;
    if (e <= -115) return (int8_t)-127;
    if (e < -108) e = -108;
    if (e > 108) e = 108;
    return (int8_t)e;
}

// Exact SO(3) Schur-Lemma row map for [16, R] pot and [8, R] q weights (MACE-POLAR-1 A1+S4 quad-collapse):
// pot_m0[0..3] / q_m0[0..1] are the l=0 monopole rows; pot_d1[g][m] / q_d1[g][m] map l=1 component m in {0,1,2}
// to its unique coupled input row within dipole group g (certified at PolarLR::load).
struct SchurMap {
    int pot_m0[4];
    int q_m0[2];
    int pot_d1[4][3];
    int q_d1[2][3];
};

struct Ptrs8 {
    const float* p[8];
};

// BM=16 multi-atom tiled Schur forward for SCF inv(fm, Z_nf + Z_schur). Each thread holds 1 channel across 16 atoms,
// loading the 12 (or 6 for lmax=0) Schur weight floats once into registers (L1-resident, 0 stack spill).
template <int LMAX_W>
__global__ LOUP_HIP_BOUNDS(256) void scf_schur_inv_fwd_kernel(
    int n, int C, int znf_row_stride, int znf_col_off, SchurMap sm, const float* __restrict__ sw,
    const float* __restrict__ pot, const float* __restrict__ qin, const float* __restrict__ f0,
    const float* __restrict__ f1, const float* __restrict__ f2, const float* __restrict__ z0,
    const float* __restrict__ z1, const float* __restrict__ z2, const float* __restrict__ emb,
    const int* __restrict__ sp, float* __restrict__ x0, int x0_ld) {
    constexpr int BM = 16;
    __shared__ float s_pot[BM][16];
    __shared__ float s_q[BM][8];
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, n - a0);
    if (cnt <= 0) return;
    for (int idx = threadIdx.x; idx < cnt * 16; idx += blockDim.x)
        s_pot[idx >> 4][idx & 15] = pot[(int64_t)(a0 + (idx >> 4)) * 16 + (idx & 15)];
    for (int idx = threadIdx.x; idx < cnt * 8; idx += blockDim.x)
        s_q[idx >> 3][idx & 7] = qin[(int64_t)(a0 + (idx >> 3)) * 8 + (idx & 7)];
    __syncthreads();
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float wp0_0 = sw[(size_t)0 * C + c], wp0_1 = sw[(size_t)1 * C + c];
    const float wp0_2 = sw[(size_t)2 * C + c], wp0_3 = sw[(size_t)3 * C + c];
    const float wq0_0 = sw[(size_t)4 * C + c], wq0_1 = sw[(size_t)5 * C + c];
    float wp1_0 = 0.0f, wp1_1 = 0.0f, wp1_2 = 0.0f, wp1_3 = 0.0f, wq1_0 = 0.0f, wq1_1 = 0.0f;
    if constexpr (LMAX_W >= 1) {
        wp1_0 = sw[(size_t)6 * C + c]; wp1_1 = sw[(size_t)7 * C + c];
        wp1_2 = sw[(size_t)8 * C + c]; wp1_3 = sw[(size_t)9 * C + c];
        wq1_0 = sw[(size_t)10 * C + c]; wq1_1 = sw[(size_t)11 * C + c];
    }
    for (int i = 0; i < cnt; ++i) {
        const int a = a0 + i;
        const float* pp = s_pot[i];
        const float* qq = s_q[i];
        const float s0 = fmaf(pp[sm.pot_m0[0]], wp0_0,
                         fmaf(pp[sm.pot_m0[1]], wp0_1,
                         fmaf(pp[sm.pot_m0[2]], wp0_2,
                         fmaf(pp[sm.pot_m0[3]], wp0_3,
                         fmaf(qq[sm.q_m0[0]], wq0_0, qq[sm.q_m0[1]] * wq0_1)))));
        const float fv0 = f0[(int64_t)a * C + c];
        const float zv0 = z0[(int64_t)a * znf_row_stride + znf_col_off + c];
        float acc = fv0 * (zv0 + s0);
        if constexpr (LMAX_W >= 1) {
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float s1 = fmaf(pp[sm.pot_d1[0][m]], wp1_0,
                                 fmaf(pp[sm.pot_d1[1][m]], wp1_1,
                                 fmaf(pp[sm.pot_d1[2][m]], wp1_2,
                                 fmaf(pp[sm.pot_d1[3][m]], wp1_3,
                                 fmaf(qq[sm.q_d1[0][m]], wq1_0, qq[sm.q_d1[1][m]] * wq1_1)))));
                const int64_t row = (int64_t)a * 3 + m;
                acc = fmaf(f1[row * C + c], z1[row * znf_row_stride + znf_col_off + c] + s1, acc);
            }
        }
        if constexpr (LMAX_W >= 2) {
            #pragma unroll
            for (int m = 0; m < 5; ++m) {
                const int64_t row = (int64_t)a * 5 + m;
                acc = fmaf(f2[row * C + c], z2[row * znf_row_stride + znf_col_off + c], acc);
            }
        }
        x0[(int64_t)a * x0_ld + c] = acc;
        if (emb) x0[(int64_t)a * x0_ld + C + c] = emb[(int64_t)sp[a] * C + c];
    }
}

// BM=16 multi-atom tiled Schur backward for SCF inv + Wpot/Wq adjoints. Deterministic warp-tree reduction in SMEM
// (zero atomics, zero stack spill).
template <int LMAX_W, bool DEFER_WNF>
__global__ LOUP_HIP_BOUNDS(256) void scf_schur_inv_bwd_kernel(
    int n, int C, int znf_row_stride, int znf_col_off, SchurMap sm, const float* __restrict__ sw,
    const float* __restrict__ pot, const float* __restrict__ qin, const float* __restrict__ dx0, int dx0_ld,
    const float* __restrict__ f0, const float* __restrict__ f1, const float* __restrict__ f2,
    const float* __restrict__ z0, const float* __restrict__ z1, const float* __restrict__ z2,
    float* __restrict__ df0, float* __restrict__ df1, float* __restrict__ df2, float* __restrict__ dz0,
    float* __restrict__ dz1, float* __restrict__ dz2, float* __restrict__ dpot, float* __restrict__ dq2,
    int8_t* __restrict__ eA_z0 = nullptr, int8_t* __restrict__ eA_z1 = nullptr,
    int8_t* __restrict__ eA_z2 = nullptr) {
    constexpr int BM = 16;
    constexpr int N_OUT = LMAX_W >= 1 ? 24 : 6;
    constexpr int N_AM = (!DEFER_WNF) ? (LMAX_W >= 2 ? 9 : (LMAX_W == 1 ? 4 : 1)) : 1;
    __shared__ float s_pot[BM][16];
    __shared__ float s_q[BM][8];
    __shared__ float s_red[BM][8][N_OUT];
    __shared__ float s_am[BM][N_AM][8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, n - a0);
    if (cnt <= 0) return;
    for (int idx = tid; idx < cnt * 16; idx += 256)
        s_pot[idx >> 4][idx & 15] = pot[(int64_t)(a0 + (idx >> 4)) * 16 + (idx & 15)];
    for (int idx = tid; idx < cnt * 8; idx += 256)
        s_q[idx >> 3][idx & 7] = qin[(int64_t)(a0 + (idx >> 3)) * 8 + (idx & 7)];
    for (int idx = tid; idx < cnt * 8 * N_OUT; idx += 256)
        (&s_red[0][0][0])[idx] = 0.0f;
    if constexpr (!DEFER_WNF) {
        if (eA_z0) {
            for (int idx = tid; idx < cnt * N_AM * 8; idx += 256)
                (&s_am[0][0][0])[idx] = 0.0f;
        }
    }
    __syncthreads();
    for (int c0 = 0; c0 < C; c0 += 256) {
        const int c = c0 + tid;
        const bool vc = c < C;
        const float wp0_0 = vc ? sw[(size_t)0 * C + c] : 0.0f, wp0_1 = vc ? sw[(size_t)1 * C + c] : 0.0f;
        const float wp0_2 = vc ? sw[(size_t)2 * C + c] : 0.0f, wp0_3 = vc ? sw[(size_t)3 * C + c] : 0.0f;
        const float wq0_0 = vc ? sw[(size_t)4 * C + c] : 0.0f, wq0_1 = vc ? sw[(size_t)5 * C + c] : 0.0f;
        float wp1_0 = 0.0f, wp1_1 = 0.0f, wp1_2 = 0.0f, wp1_3 = 0.0f, wq1_0 = 0.0f, wq1_1 = 0.0f;
        if constexpr (LMAX_W >= 1) {
            if (vc) {
                wp1_0 = sw[(size_t)6 * C + c]; wp1_1 = sw[(size_t)7 * C + c];
                wp1_2 = sw[(size_t)8 * C + c]; wp1_3 = sw[(size_t)9 * C + c];
                wq1_0 = sw[(size_t)10 * C + c]; wq1_1 = sw[(size_t)11 * C + c];
            }
        }
        for (int i = 0; i < cnt; ++i) {
            const int a = a0 + i;
            const float* pp = s_pot[i];
            const float* qq = s_q[i];
            const float g = vc ? dx0[(int64_t)a * dx0_ld + c] : 0.0f;
            {
                const float f0v = vc ? f0[(int64_t)a * C + c] : 0.0f;
                const float s0 = fmaf(pp[sm.pot_m0[0]], wp0_0,
                                 fmaf(pp[sm.pot_m0[1]], wp0_1,
                                 fmaf(pp[sm.pot_m0[2]], wp0_2,
                                 fmaf(pp[sm.pot_m0[3]], wp0_3,
                                 fmaf(qq[sm.q_m0[0]], wq0_0, qq[sm.q_m0[1]] * wq0_1)))));
                if (vc) {
                    if constexpr (DEFER_WNF) {
                        df0[(int64_t)a * C + c] = fmaf(g, s0, df0[(int64_t)a * C + c]);
                    } else {
                        const float z0v = z0[(int64_t)a * znf_row_stride + znf_col_off + c];
                        df0[(int64_t)a * C + c] = fmaf(g, z0v + s0, df0[(int64_t)a * C + c]);
                        dz0[(int64_t)a * C + c] = g * f0v;
                    }
                }
                const float gf = g * f0v;
                float r0 = gf * wp0_0, r1 = gf * wp0_1, r2 = gf * wp0_2, r3 = gf * wp0_3;
                float r4 = gf * wq0_0, r5 = gf * wq0_1;
                float am0 = (!DEFER_WNF && eA_z0 && vc) ? fabsf(gf) : 0.0f;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    r0 += loup_shfl_xor32(r0, off); r1 += loup_shfl_xor32(r1, off);
                    r2 += loup_shfl_xor32(r2, off); r3 += loup_shfl_xor32(r3, off);
                    r4 += loup_shfl_xor32(r4, off); r5 += loup_shfl_xor32(r5, off);
                    if constexpr (!DEFER_WNF) { if (eA_z0) am0 = fmaxf(am0, loup_shfl_xor32(am0, off)); }
                }
                if (lane == 0) {
                    s_red[i][warp][0] += r0; s_red[i][warp][1] += r1;
                    s_red[i][warp][2] += r2; s_red[i][warp][3] += r3;
                    s_red[i][warp][4] += r4; s_red[i][warp][5] += r5;
                    if constexpr (!DEFER_WNF) { if (eA_z0) s_am[i][0][warp] = fmaxf(s_am[i][0][warp], am0); }
                }
            }
            if constexpr (LMAX_W >= 1) {
                #pragma unroll
                for (int m = 0; m < 3; ++m) {
                    const int64_t row = (int64_t)a * 3 + m;
                    const float f1v = vc ? f1[row * C + c] : 0.0f;
                    const float s1 = fmaf(pp[sm.pot_d1[0][m]], wp1_0,
                                     fmaf(pp[sm.pot_d1[1][m]], wp1_1,
                                     fmaf(pp[sm.pot_d1[2][m]], wp1_2,
                                     fmaf(pp[sm.pot_d1[3][m]], wp1_3,
                                     fmaf(qq[sm.q_d1[0][m]], wq1_0, qq[sm.q_d1[1][m]] * wq1_1)))));
                    if (vc) {
                        if constexpr (DEFER_WNF) {
                            df1[row * C + c] = fmaf(g, s1, df1[row * C + c]);
                        } else {
                            const float z1v = z1[row * znf_row_stride + znf_col_off + c];
                            df1[row * C + c] = fmaf(g, z1v + s1, df1[row * C + c]);
                            dz1[row * C + c] = g * f1v;
                        }
                    }
                    const float gf = g * f1v;
                    float r0 = gf * wp1_0, r1 = gf * wp1_1, r2 = gf * wp1_2, r3 = gf * wp1_3;
                    float r4 = gf * wq1_0, r5 = gf * wq1_1;
                    float am1 = (!DEFER_WNF && eA_z1 && vc) ? fabsf(gf) : 0.0f;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        r0 += loup_shfl_xor32(r0, off); r1 += loup_shfl_xor32(r1, off);
                        r2 += loup_shfl_xor32(r2, off); r3 += loup_shfl_xor32(r3, off);
                        r4 += loup_shfl_xor32(r4, off); r5 += loup_shfl_xor32(r5, off);
                        if constexpr (!DEFER_WNF) { if (eA_z1) am1 = fmaxf(am1, loup_shfl_xor32(am1, off)); }
                    }
                    if (lane == 0) {
                        const int base = 6 + m * 6;
                        s_red[i][warp][base + 0] += r0; s_red[i][warp][base + 1] += r1;
                        s_red[i][warp][base + 2] += r2; s_red[i][warp][base + 3] += r3;
                        s_red[i][warp][base + 4] += r4; s_red[i][warp][base + 5] += r5;
                        if constexpr (!DEFER_WNF) { if (eA_z1) s_am[i][1 + m][warp] = fmaxf(s_am[i][1 + m][warp], am1); }
                    }
                }
            }
            if constexpr (LMAX_W >= 2 && !DEFER_WNF) {
                #pragma unroll
                for (int m = 0; m < 5; ++m) {
                    const int64_t row = (int64_t)a * 5 + m;
                    float dz2v = 0.0f;
                    if (vc) {
                        df2[row * C + c] = fmaf(g, z2[row * znf_row_stride + znf_col_off + c], df2[row * C + c]);
                        dz2v = g * f2[row * C + c];
                        dz2[row * C + c] = dz2v;
                    }
                    if (eA_z2) {
                        float am2 = fabsf(dz2v);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) am2 = fmaxf(am2, loup_shfl_xor32(am2, off));
                        if (lane == 0) s_am[i][4 + m][warp] = fmaxf(s_am[i][4 + m][warp], am2);
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < cnt * N_OUT; idx += 256) {
        const int i = idx / N_OUT, k = idx - i * N_OUT, a = a0 + i;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[i][w][k];
        if (k < 4) {
            dpot[(int64_t)a * 16 + sm.pot_m0[k]] += tot;
        } else if (k < 6) {
            dq2[(int64_t)a * 8 + sm.q_m0[k - 4]] += tot;
        } else {
            const int m = (k - 6) / 6, q = (k - 6) % 6;
            if (q < 4) dpot[(int64_t)a * 16 + sm.pot_d1[q][m]] += tot;
            else dq2[(int64_t)a * 8 + sm.q_d1[q - 4][m]] += tot;
        }
    }
    if constexpr (!DEFER_WNF) {
        if (eA_z0) {
            for (int idx = tid; idx < cnt * N_AM; idx += 256) {
                const int i = idx / N_AM, slot = idx - i * N_AM, a = a0 + i;
                float mx = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_am[i][slot][w]);
                const int8_t ev = polar_h2r_exp(mx);
                if (slot == 0) eA_z0[a] = ev;
                else if (slot < 4 && eA_z1) eA_z1[(int64_t)a * 3 + (slot - 1)] = ev;
                else if (slot >= 4 && eA_z2) eA_z2[(int64_t)a * 5 + (slot - 4)] = ev;
            }
        }
    }
}

// BM=16 multi-atom tiled Schur forward for Local Electron Energy: computes lex0 [n, 2C] directly from hL, qle, pot.
template <int LMAX_LE>
__global__ LOUP_HIP_BOUNDS(256) void le_schur_fwd_kernel(
    int n, int C, SchurMap sm, const float* __restrict__ sw, const float* __restrict__ pot,
    const float* __restrict__ qle, const float* __restrict__ h0, const float* __restrict__ h1,
    float* __restrict__ lex0) {
    constexpr int BM = 16;
    __shared__ float s_pot[BM][16];
    __shared__ float s_q[BM][8];
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, n - a0);
    if (cnt <= 0) return;
    for (int idx = threadIdx.x; idx < cnt * 16; idx += blockDim.x)
        s_pot[idx >> 4][idx & 15] = pot[(int64_t)(a0 + (idx >> 4)) * 16 + (idx & 15)];
    for (int idx = threadIdx.x; idx < cnt * 8; idx += blockDim.x)
        s_q[idx >> 3][idx & 7] = qle[(int64_t)(a0 + (idx >> 3)) * 8 + (idx & 7)];
    __syncthreads();
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float wv0_0 = sw[(size_t)0 * C + c], wv0_1 = sw[(size_t)1 * C + c];
    const float wv0_2 = sw[(size_t)2 * C + c], wv0_3 = sw[(size_t)3 * C + c];
    const float wq0_0 = sw[(size_t)4 * C + c], wq0_1 = sw[(size_t)5 * C + c];
    float wv1_0 = 0.0f, wv1_1 = 0.0f, wv1_2 = 0.0f, wv1_3 = 0.0f, wq1_0 = 0.0f, wq1_1 = 0.0f;
    if constexpr (LMAX_LE >= 1) {
        wv1_0 = sw[(size_t)6 * C + c]; wv1_1 = sw[(size_t)7 * C + c];
        wv1_2 = sw[(size_t)8 * C + c]; wv1_3 = sw[(size_t)9 * C + c];
        wq1_0 = sw[(size_t)10 * C + c]; wq1_1 = sw[(size_t)11 * C + c];
    }
    const float bv = sw[(size_t)12 * C + c], bq = sw[(size_t)13 * C + c];
    for (int i = 0; i < cnt; ++i) {
        const int a = a0 + i;
        const float* pp = s_pot[i];
        const float* qq = s_q[i];
        const float h0v = h0[(int64_t)a * C + c];
        const float s0q = fmaf(qq[sm.q_m0[0]], wq0_0, fmaf(qq[sm.q_m0[1]], wq0_1, bq));
        const float s0v = fmaf(pp[sm.pot_m0[0]], wv0_0,
                          fmaf(pp[sm.pot_m0[1]], wv0_1,
                          fmaf(pp[sm.pot_m0[2]], wv0_2,
                          fmaf(pp[sm.pot_m0[3]], wv0_3, bv))));
        float acc_q = h0v * s0q;
        float acc_v = h0v * s0v;
        if constexpr (LMAX_LE >= 1) {
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float h1v = h1[((int64_t)a * 3 + m) * C + c];
                const float s1q = fmaf(qq[sm.q_d1[0][m]], wq1_0, qq[sm.q_d1[1][m]] * wq1_1);
                const float s1v = fmaf(pp[sm.pot_d1[0][m]], wv1_0,
                                  fmaf(pp[sm.pot_d1[1][m]], wv1_1,
                                  fmaf(pp[sm.pot_d1[2][m]], wv1_2, pp[sm.pot_d1[3][m]] * wv1_3)));
                acc_q = fmaf(h1v, s1q, acc_q);
                acc_v = fmaf(h1v, s1v, acc_v);
            }
        }
        lex0[(int64_t)a * 2 * C + c] = acc_q;
        lex0[(int64_t)a * 2 * C + C + c] = acc_v;
    }
}

// BM=16 multi-atom tiled Schur backward for Local Electron Energy: accumulates dhL, dq0, dpot directly from dx0.
template <int LMAX_LE>
__global__ LOUP_HIP_BOUNDS(256) void le_schur_bwd_kernel(
    int n, int C, SchurMap sm, const float* __restrict__ sw, const float* __restrict__ pot,
    const float* __restrict__ qle, const float* __restrict__ dx0, const float* __restrict__ h0,
    const float* __restrict__ h1, float* __restrict__ dh0, float* __restrict__ dh1,
    float* __restrict__ dpot, float* __restrict__ dq0) {
    constexpr int BM = 16;
    constexpr int N_OUT = LMAX_LE >= 1 ? 24 : 6;
    __shared__ float s_pot[BM][16];
    __shared__ float s_q[BM][8];
    __shared__ float s_red[BM][8][N_OUT];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, n - a0);
    if (cnt <= 0) return;
    for (int idx = tid; idx < cnt * 16; idx += 256)
        s_pot[idx >> 4][idx & 15] = pot[(int64_t)(a0 + (idx >> 4)) * 16 + (idx & 15)];
    for (int idx = tid; idx < cnt * 8; idx += 256)
        s_q[idx >> 3][idx & 7] = qle[(int64_t)(a0 + (idx >> 3)) * 8 + (idx & 7)];
    for (int idx = tid; idx < cnt * 8 * N_OUT; idx += 256)
        (&s_red[0][0][0])[idx] = 0.0f;
    __syncthreads();
    for (int c0 = 0; c0 < C; c0 += 256) {
        const int c = c0 + tid;
        const bool vc = c < C;
        const float wv0_0 = vc ? sw[(size_t)0 * C + c] : 0.0f, wv0_1 = vc ? sw[(size_t)1 * C + c] : 0.0f;
        const float wv0_2 = vc ? sw[(size_t)2 * C + c] : 0.0f, wv0_3 = vc ? sw[(size_t)3 * C + c] : 0.0f;
        const float wq0_0 = vc ? sw[(size_t)4 * C + c] : 0.0f, wq0_1 = vc ? sw[(size_t)5 * C + c] : 0.0f;
        float wv1_0 = 0.0f, wv1_1 = 0.0f, wv1_2 = 0.0f, wv1_3 = 0.0f, wq1_0 = 0.0f, wq1_1 = 0.0f;
        if constexpr (LMAX_LE >= 1) {
            if (vc) {
                wv1_0 = sw[(size_t)6 * C + c]; wv1_1 = sw[(size_t)7 * C + c];
                wv1_2 = sw[(size_t)8 * C + c]; wv1_3 = sw[(size_t)9 * C + c];
                wq1_0 = sw[(size_t)10 * C + c]; wq1_1 = sw[(size_t)11 * C + c];
            }
        }
        const float bv = vc ? sw[(size_t)12 * C + c] : 0.0f;
        const float bq = vc ? sw[(size_t)13 * C + c] : 0.0f;
        for (int i = 0; i < cnt; ++i) {
            const int a = a0 + i;
            const float* pp = s_pot[i];
            const float* qq = s_q[i];
            const float gq = vc ? dx0[(int64_t)a * 2 * C + c] : 0.0f;
            const float gv = vc ? dx0[(int64_t)a * 2 * C + C + c] : 0.0f;
            {
                const float h0v = vc ? h0[(int64_t)a * C + c] : 0.0f;
                const float s0q = fmaf(qq[sm.q_m0[0]], wq0_0, fmaf(qq[sm.q_m0[1]], wq0_1, bq));
                const float s0v = fmaf(pp[sm.pot_m0[0]], wv0_0,
                                  fmaf(pp[sm.pot_m0[1]], wv0_1,
                                  fmaf(pp[sm.pot_m0[2]], wv0_2,
                                  fmaf(pp[sm.pot_m0[3]], wv0_3, bv))));
                if (vc) dh0[(int64_t)a * C + c] = fmaf(gq, s0q, fmaf(gv, s0v, dh0[(int64_t)a * C + c]));
                const float gvh = gv * h0v, gqh = gq * h0v;
                float r0 = gvh * wv0_0, r1 = gvh * wv0_1, r2 = gvh * wv0_2, r3 = gvh * wv0_3;
                float r4 = gqh * wq0_0, r5 = gqh * wq0_1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    r0 += loup_shfl_xor32(r0, off); r1 += loup_shfl_xor32(r1, off);
                    r2 += loup_shfl_xor32(r2, off); r3 += loup_shfl_xor32(r3, off);
                    r4 += loup_shfl_xor32(r4, off); r5 += loup_shfl_xor32(r5, off);
                }
                if (lane == 0) {
                    s_red[i][warp][0] += r0; s_red[i][warp][1] += r1;
                    s_red[i][warp][2] += r2; s_red[i][warp][3] += r3;
                    s_red[i][warp][4] += r4; s_red[i][warp][5] += r5;
                }
            }
            if constexpr (LMAX_LE >= 1) {
                #pragma unroll
                for (int m = 0; m < 3; ++m) {
                    const int64_t row = (int64_t)a * 3 + m;
                    const float h1v = vc ? h1[row * C + c] : 0.0f;
                    const float s1q = fmaf(qq[sm.q_d1[0][m]], wq1_0, qq[sm.q_d1[1][m]] * wq1_1);
                    const float s1v = fmaf(pp[sm.pot_d1[0][m]], wv1_0,
                                      fmaf(pp[sm.pot_d1[1][m]], wv1_1,
                                      fmaf(pp[sm.pot_d1[2][m]], wv1_2, pp[sm.pot_d1[3][m]] * wv1_3)));
                    if (vc) dh1[row * C + c] = fmaf(gq, s1q, fmaf(gv, s1v, dh1[row * C + c]));
                    const float gvh = gv * h1v, gqh = gq * h1v;
                    float r0 = gvh * wv1_0, r1 = gvh * wv1_1, r2 = gvh * wv1_2, r3 = gvh * wv1_3;
                    float r4 = gqh * wq1_0, r5 = gqh * wq1_1;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        r0 += loup_shfl_xor32(r0, off); r1 += loup_shfl_xor32(r1, off);
                        r2 += loup_shfl_xor32(r2, off); r3 += loup_shfl_xor32(r3, off);
                        r4 += loup_shfl_xor32(r4, off); r5 += loup_shfl_xor32(r5, off);
                    }
                    if (lane == 0) {
                        const int base = 6 + m * 6;
                        s_red[i][warp][base + 0] += r0; s_red[i][warp][base + 1] += r1;
                        s_red[i][warp][base + 2] += r2; s_red[i][warp][base + 3] += r3;
                        s_red[i][warp][base + 4] += r4; s_red[i][warp][base + 5] += r5;
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < cnt * N_OUT; idx += 256) {
        const int i = idx / N_OUT, k = idx - i * N_OUT, a = a0 + i;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[i][w][k];
        if (k < 4) {
            dpot[(int64_t)a * 16 + sm.pot_m0[k]] += tot;
        } else if (k < 6) {
            dq0[(int64_t)a * 8 + sm.q_m0[k - 4]] += tot;
        } else {
            const int m = (k - 6) / 6, q = (k - 6) % 6;
            if (q < 4) dpot[(int64_t)a * 16 + sm.pot_d1[q][m]] += tot;
            else dq0[(int64_t)a * 8 + sm.q_d1[q - 4][m]] += tot;
        }
    }
}

// Component 3 (n_rec == 2 fast path, STACK:0): in-place post-SCF sink collapse.
__global__ LOUP_HIP_BOUNDS(256) void pack_dz_cat_and_dfm_2_kernel(
    int N, int C, int d, int dx0_ld, bool add_existing_dfm, const float* __restrict__ fm,
    const float* __restrict__ dx0_0, const float* __restrict__ dx0_1, float* __restrict__ znf_cat,
    float* __restrict__ dfm) {
    const int C4 = C >> 2, ld4 = dx0_ld >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t)N * d * C4;
    if (idx >= tot) return;
    const int64_t row = idx / C4;
    const int u = (int)(idx - row * C4);
    const int64_t a = d == 1 ? row : row / d;
    const float4 f = reinterpret_cast<const float4*>(fm)[idx];
    float4 df = add_existing_dfm ? reinterpret_cast<const float4*>(dfm)[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* zrow = reinterpret_cast<float4*>(znf_cat) + row * 2 * (int64_t)C4 + u;
    const float4 g0 = reinterpret_cast<const float4*>(dx0_0)[a * ld4 + u];
    const float4 z0 = zrow[0];
    df.x = fmaf(g0.x, z0.x, df.x); df.y = fmaf(g0.y, z0.y, df.y);
    df.z = fmaf(g0.z, z0.z, df.z); df.w = fmaf(g0.w, z0.w, df.w);
    zrow[0] = make_float4(g0.x * f.x, g0.y * f.y, g0.z * f.z, g0.w * f.w);
    const float4 g1 = reinterpret_cast<const float4*>(dx0_1)[a * ld4 + u];
    const float4 z1 = zrow[C4];
    df.x = fmaf(g1.x, z1.x, df.x); df.y = fmaf(g1.y, z1.y, df.y);
    df.z = fmaf(g1.z, z1.z, df.z); df.w = fmaf(g1.w, z1.w, df.w);
    zrow[C4] = make_float4(g1.x * f.x, g1.y * f.y, g1.z * f.z, g1.w * f.w);
    reinterpret_cast<float4*>(dfm)[idx] = df;
}

// Component 3 (general n_rec fallback): in-place post-SCF sink collapse.
__global__ LOUP_HIP_BOUNDS(256) void pack_dz_cat_and_dfm_kernel(
    int N, int C, int d, int n_rec, int dx0_ld, bool add_existing_dfm, const float* __restrict__ fm, Ptrs8 dx0s,
    float* __restrict__ znf_cat, float* __restrict__ dfm) {
    const int C4 = C >> 2, ld4 = dx0_ld >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t)N * d * C4;
    if (idx >= tot) return;
    const int64_t row = idx / C4;
    const int u = (int)(idx - row * C4);
    const int64_t a = d == 1 ? row : row / d;
    const float4 f = reinterpret_cast<const float4*>(fm)[idx];
    float4 df = add_existing_dfm ? reinterpret_cast<const float4*>(dfm)[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* zrow = reinterpret_cast<float4*>(znf_cat) + row * (int64_t)n_rec * C4 + u;
    for (int i = 0; i < n_rec; ++i) {
        const float4 g = reinterpret_cast<const float4*>(dx0s.p[i])[a * ld4 + u];
        const float4 z = zrow[(int64_t)i * C4];
        df.x = fmaf(g.x, z.x, df.x);
        df.y = fmaf(g.y, z.y, df.y);
        df.z = fmaf(g.z, z.z, df.z);
        df.w = fmaf(g.w, z.w, df.w);
        zrow[(int64_t)i * C4] = make_float4(g.x * f.x, g.y * f.y, g.z * f.z, g.w * f.w);
    }
    reinterpret_cast<float4*>(dfm)[idx] = df;
}

// R1: Atom-tiled (128 threads/atom for C == 512) dZ-free / single-load g0,g1 pack_dz_cat_and_dfm_2 + optional fused
// hgemm2_row exponent emission (with mandatory e > -115 guard). Eliminates 3x/5x redundant dx0 loads on l=1/2 and
// deletes h2r_row_exp_kernel DRAM scans on Znf_cat[l].
__global__ LOUP_HIP_BOUNDS(128) void pack_dz_cat_and_dfm_2_tiled_512_kernel(
    int N, int d, int dx0_ld, bool add_existing_dfm, const float* __restrict__ fm,
    const float* __restrict__ dx0_0, const float* __restrict__ dx0_1, float* __restrict__ znf_cat,
    float* __restrict__ dfm, int8_t* __restrict__ eA_out) {
    constexpr int C4 = 128;
    const int a = blockIdx.x;
    if (a >= N) return;
    const int u = threadIdx.x;
    const int ld4 = dx0_ld >> 2;
    const float4 g0 = reinterpret_cast<const float4*>(dx0_0)[(int64_t)a * ld4 + u];
    const float4 g1 = reinterpret_cast<const float4*>(dx0_1)[(int64_t)a * ld4 + u];
    __shared__ float s_wmax[4];
    for (int m = 0; m < d; ++m) {
        const int64_t row = (int64_t)a * d + m;
        const int64_t idx = row * C4 + u;
        const float4 f = reinterpret_cast<const float4*>(fm)[idx];
        float4 df = add_existing_dfm ? reinterpret_cast<const float4*>(dfm)[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4* zrow = reinterpret_cast<float4*>(znf_cat) + row * (2 * C4) + u;
        const float4 z0 = zrow[0];
        const float4 z1 = zrow[C4];
        df.x = fmaf(g0.x, z0.x, fmaf(g1.x, z1.x, df.x));
        df.y = fmaf(g0.y, z0.y, fmaf(g1.y, z1.y, df.y));
        df.z = fmaf(g0.z, z0.z, fmaf(g1.z, z1.z, df.z));
        df.w = fmaf(g0.w, z0.w, fmaf(g1.w, z1.w, df.w));
        reinterpret_cast<float4*>(dfm)[idx] = df;
        const float4 dz0 = make_float4(g0.x * f.x, g0.y * f.y, g0.z * f.z, g0.w * f.w);
        const float4 dz1 = make_float4(g1.x * f.x, g1.y * f.y, g1.z * f.z, g1.w * f.w);
        zrow[0] = dz0;
        zrow[C4] = dz1;
        if (eA_out) {
            float am = fmaxf(fmaxf(fabsf(dz0.x), fabsf(dz0.y)), fmaxf(fabsf(dz0.z), fabsf(dz0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(dz1.x), fabsf(dz1.y)), fmaxf(fabsf(dz1.z), fabsf(dz1.w))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, loup_shfl_xor32(am, off));
            if ((u & 31) == 0) s_wmax[u >> 5] = am;
            __syncthreads();
            if (u == 0) {
                const float mx = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
                eA_out[row] = polar_h2r_exp(mx);
            }
            if (m + 1 < d) __syncthreads();
        }
    }
}

// GA-S1 (Full-Depth hL[1] Elimination): float4 LDG.128/STG.128 pack_p (+ optional fused hgemm2 eA_ga_p) for C == 512.
// 128 threads (4 warps) per atom: reads y1 ONCE (3 LDG.128), writes 6 float4 contractions, emits eA_out w/ e > -115 guard.
__global__ LOUP_HIP_BOUNDS(128) void ga_s1_pack_p_512_kernel(
    int n, SchurMap sm, const float* __restrict__ qle, const float* __restrict__ pot,
    const float* __restrict__ y1, float* __restrict__ p_out, int8_t* __restrict__ eA_out) {
    constexpr int C4 = 128;
    const int a = blockIdx.x;
    if (a >= n) return;
    const int u = threadIdx.x;
    __shared__ float s_q[8];
    __shared__ float s_pot[16];
    __shared__ float s_wmax[4];
    if (u < 8) s_q[u] = qle[(int64_t)a * 8 + u];
    if (u < 16) s_pot[u] = pot[(int64_t)a * 16 + u];
    __syncthreads();
    const float4* y4 = reinterpret_cast<const float4*>(y1 + (int64_t)a * 3 * 512);
    const float4 y0 = y4[0 * C4 + u];
    const float4 y1v = y4[1 * C4 + u];
    const float4 y2 = y4[2 * C4 + u];
    float4* dst = reinterpret_cast<float4*>(p_out + (int64_t)a * 6 * 512);
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const float c0 = (j < 2) ? s_q[sm.q_d1[j][0]] : s_pot[sm.pot_d1[j - 2][0]];
        const float c1 = (j < 2) ? s_q[sm.q_d1[j][1]] : s_pot[sm.pot_d1[j - 2][1]];
        const float c2 = (j < 2) ? s_q[sm.q_d1[j][2]] : s_pot[sm.pot_d1[j - 2][2]];
        const float4 pv = make_float4(
            fmaf(c0, y0.x, fmaf(c1, y1v.x, c2 * y2.x)),
            fmaf(c0, y0.y, fmaf(c1, y1v.y, c2 * y2.y)),
            fmaf(c0, y0.z, fmaf(c1, y1v.z, c2 * y2.z)),
            fmaf(c0, y0.w, fmaf(c1, y1v.w, c2 * y2.w)));
        dst[j * C4 + u] = pv;
        if (eA_out) {
            am = fmaxf(am, fmaxf(fmaxf(fabsf(pv.x), fabsf(pv.y)), fmaxf(fabsf(pv.z), fabsf(pv.w))));
        }
    }
    if (eA_out) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, loup_shfl_xor32(am, off));
        if ((u & 31) == 0) s_wmax[u >> 5] = am;
        __syncthreads();
        if (u == 0) {
            const float mx = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
            eA_out[a] = polar_h2r_exp(mx);
        }
    }
}

// GA-S1 backward: float4 LDG.128/STG.128 scatter_dp for C == 512 (128 threads/atom, 384 B SMEM, 0 atomics, STACK:0).
__global__ LOUP_HIP_BOUNDS(128) void ga_s1_scatter_dp_512_kernel(
    int n, SchurMap sm, const float* __restrict__ qle, const float* __restrict__ pot,
    const float* __restrict__ y1, const float* __restrict__ dp_in, float* __restrict__ dy1,
    float* __restrict__ dq0, float* __restrict__ dpot) {
    constexpr int C4 = 128;
    const int a = blockIdx.x;
    if (a >= n) return;
    const int u = threadIdx.x, lane = u & 31, warp = u >> 5;
    __shared__ float s_q[8];
    __shared__ float s_pot[16];
    __shared__ float s_red[4][18];
    if (u < 8) s_q[u] = qle[(int64_t)a * 8 + u];
    if (u < 16) s_pot[u] = pot[(int64_t)a * 16 + u];
    __syncthreads();
    const float4* dp4 = reinterpret_cast<const float4*>(dp_in + (int64_t)a * 6 * 512);
    const float4 d0 = dp4[0 * C4 + u], d1 = dp4[1 * C4 + u];
    const float4 d2 = dp4[2 * C4 + u], d3 = dp4[3 * C4 + u];
    const float4 d4 = dp4[4 * C4 + u], d5 = dp4[5 * C4 + u];
    const float4* y4 = reinterpret_cast<const float4*>(y1 + (int64_t)a * 3 * 512);
    float4* dy4 = reinterpret_cast<float4*>(dy1 + (int64_t)a * 3 * 512);
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        const float q0 = s_q[sm.q_d1[0][m]], q1 = s_q[sm.q_d1[1][m]];
        const float p0 = s_pot[sm.pot_d1[0][m]], p1 = s_pot[sm.pot_d1[1][m]];
        const float p2 = s_pot[sm.pot_d1[2][m]], p3 = s_pot[sm.pot_d1[3][m]];
        float4 cur = dy4[m * C4 + u];
        cur.x = fmaf(d0.x, q0, fmaf(d1.x, q1, fmaf(d2.x, p0, fmaf(d3.x, p1, fmaf(d4.x, p2, fmaf(d5.x, p3, cur.x))))));
        cur.y = fmaf(d0.y, q0, fmaf(d1.y, q1, fmaf(d2.y, p0, fmaf(d3.y, p1, fmaf(d4.y, p2, fmaf(d5.y, p3, cur.y))))));
        cur.z = fmaf(d0.z, q0, fmaf(d1.z, q1, fmaf(d2.z, p0, fmaf(d3.z, p1, fmaf(d4.z, p2, fmaf(d5.z, p3, cur.z))))));
        cur.w = fmaf(d0.w, q0, fmaf(d1.w, q1, fmaf(d2.w, p0, fmaf(d3.w, p1, fmaf(d4.w, p2, fmaf(d5.w, p3, cur.w))))));
        dy4[m * C4 + u] = cur;
        const float4 yv = y4[m * C4 + u];
        float r0 = fmaf(d0.x, yv.x, fmaf(d0.y, yv.y, fmaf(d0.z, yv.z, d0.w * yv.w)));
        float r1 = fmaf(d1.x, yv.x, fmaf(d1.y, yv.y, fmaf(d1.z, yv.z, d1.w * yv.w)));
        float r2 = fmaf(d2.x, yv.x, fmaf(d2.y, yv.y, fmaf(d2.z, yv.z, d2.w * yv.w)));
        float r3 = fmaf(d3.x, yv.x, fmaf(d3.y, yv.y, fmaf(d3.z, yv.z, d3.w * yv.w)));
        float r4 = fmaf(d4.x, yv.x, fmaf(d4.y, yv.y, fmaf(d4.z, yv.z, d4.w * yv.w)));
        float r5 = fmaf(d5.x, yv.x, fmaf(d5.y, yv.y, fmaf(d5.z, yv.z, d5.w * yv.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            r0 += loup_shfl_xor32(r0, off); r1 += loup_shfl_xor32(r1, off);
            r2 += loup_shfl_xor32(r2, off); r3 += loup_shfl_xor32(r3, off);
            r4 += loup_shfl_xor32(r4, off); r5 += loup_shfl_xor32(r5, off);
        }
        if (lane == 0) {
            const int b = m * 6;
            s_red[warp][b + 0] = r0; s_red[warp][b + 1] = r1;
            s_red[warp][b + 2] = r2; s_red[warp][b + 3] = r3;
            s_red[warp][b + 4] = r4; s_red[warp][b + 5] = r5;
        }
    }
    __syncthreads();
    if (u < 18) {
        const float tot = s_red[0][u] + s_red[1][u] + s_red[2][u] + s_red[3][u];
        const int m = u / 6, q = u - m * 6;
        if (q < 2) dq0[(int64_t)a * 8 + sm.q_d1[q][m]] += tot;
        else dpot[(int64_t)a * 16 + sm.pot_d1[q - 2][m]] += tot;
    }
}

// General-C fallback GA-S1 pack_p / scatter_dp (when C != 512)
__global__ LOUP_HIP_BOUNDS(256) void ga_s1_pack_p_kernel(
    int n, int C, SchurMap sm, const float* __restrict__ qle, const float* __restrict__ pot,
    const float* __restrict__ y1, float* __restrict__ p_out) {
    constexpr int BM = 16;
    __shared__ float s_q[BM][8];
    __shared__ float s_pot[BM][16];
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, n - a0);
    if (cnt <= 0) return;
    for (int idx = threadIdx.x; idx < cnt * 8; idx += blockDim.x)
        s_q[idx >> 3][idx & 7] = qle[(int64_t)(a0 + (idx >> 3)) * 8 + (idx & 7)];
    for (int idx = threadIdx.x; idx < cnt * 16; idx += blockDim.x)
        s_pot[idx >> 4][idx & 15] = pot[(int64_t)(a0 + (idx >> 4)) * 16 + (idx & 15)];
    __syncthreads();
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int i = 0; i < cnt; ++i) {
        const int a = a0 + i;
        const float* qq = s_q[i];
        const float* pp = s_pot[i];
        const float y0 = y1[((int64_t)a * 3 + 0) * C + c];
        const float y1v = y1[((int64_t)a * 3 + 1) * C + c];
        const float y2 = y1[((int64_t)a * 3 + 2) * C + c];
        float* dst = p_out + (int64_t)a * 6 * C + c;
        dst[0 * C] = fmaf(qq[sm.q_d1[0][0]], y0, fmaf(qq[sm.q_d1[0][1]], y1v, qq[sm.q_d1[0][2]] * y2));
        dst[1 * C] = fmaf(qq[sm.q_d1[1][0]], y0, fmaf(qq[sm.q_d1[1][1]], y1v, qq[sm.q_d1[1][2]] * y2));
        dst[2 * C] = fmaf(pp[sm.pot_d1[0][0]], y0, fmaf(pp[sm.pot_d1[0][1]], y1v, pp[sm.pot_d1[0][2]] * y2));
        dst[3 * C] = fmaf(pp[sm.pot_d1[1][0]], y0, fmaf(pp[sm.pot_d1[1][1]], y1v, pp[sm.pot_d1[1][2]] * y2));
        dst[4 * C] = fmaf(pp[sm.pot_d1[2][0]], y0, fmaf(pp[sm.pot_d1[2][1]], y1v, pp[sm.pot_d1[2][2]] * y2));
        dst[5 * C] = fmaf(pp[sm.pot_d1[3][0]], y0, fmaf(pp[sm.pot_d1[3][1]], y1v, pp[sm.pot_d1[3][2]] * y2));
    }
}

__global__ LOUP_HIP_BOUNDS(256) void ga_s1_scatter_dp_kernel(
    int n, int C, SchurMap sm, const float* __restrict__ qle, const float* __restrict__ pot,
    const float* __restrict__ y1, const float* __restrict__ dp_in, float* __restrict__ dy1,
    float* __restrict__ dq0, float* __restrict__ dpot) {
    constexpr int BM = 16;
    __shared__ float s_q[BM][8];
    __shared__ float s_pot[BM][16];
    __shared__ float s_red[BM][8][18];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, n - a0);
    if (cnt <= 0) return;
    for (int idx = tid; idx < cnt * 8; idx += 256)
        s_q[idx >> 3][idx & 7] = qle[(int64_t)(a0 + (idx >> 3)) * 8 + (idx & 7)];
    for (int idx = tid; idx < cnt * 16; idx += 256)
        s_pot[idx >> 4][idx & 15] = pot[(int64_t)(a0 + (idx >> 4)) * 16 + (idx & 15)];
    for (int idx = tid; idx < cnt * 8 * 18; idx += 256)
        (&s_red[0][0][0])[idx] = 0.0f;
    __syncthreads();
    for (int c0 = 0; c0 < C; c0 += 256) {
        const int c = c0 + tid;
        const bool vc = c < C;
        for (int i = 0; i < cnt; ++i) {
            const int a = a0 + i;
            const float* qq = s_q[i];
            const float* pp = s_pot[i];
            const float* dp = dp_in + (int64_t)a * 6 * C + c;
            const float d0 = vc ? dp[0 * C] : 0.0f, d1 = vc ? dp[1 * C] : 0.0f;
            const float d2 = vc ? dp[2 * C] : 0.0f, d3 = vc ? dp[3 * C] : 0.0f;
            const float d4 = vc ? dp[4 * C] : 0.0f, d5 = vc ? dp[5 * C] : 0.0f;
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                const int64_t row = (int64_t)a * 3 + m;
                const float yv = vc ? y1[row * C + c] : 0.0f;
                if (vc) {
                    const float g = fmaf(d0, qq[sm.q_d1[0][m]],
                                    fmaf(d1, qq[sm.q_d1[1][m]],
                                    fmaf(d2, pp[sm.pot_d1[0][m]],
                                    fmaf(d3, pp[sm.pot_d1[1][m]],
                                    fmaf(d4, pp[sm.pot_d1[2][m]], d5 * pp[sm.pot_d1[3][m]])))));
                    dy1[row * C + c] += g;
                }
                float r0 = d0 * yv, r1 = d1 * yv, r2 = d2 * yv, r3 = d3 * yv, r4 = d4 * yv, r5 = d5 * yv;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    r0 += loup_shfl_xor32(r0, off); r1 += loup_shfl_xor32(r1, off);
                    r2 += loup_shfl_xor32(r2, off); r3 += loup_shfl_xor32(r3, off);
                    r4 += loup_shfl_xor32(r4, off); r5 += loup_shfl_xor32(r5, off);
                }
                if (lane == 0) {
                    const int b = m * 6;
                    s_red[i][warp][b + 0] += r0; s_red[i][warp][b + 1] += r1;
                    s_red[i][warp][b + 2] += r2; s_red[i][warp][b + 3] += r3;
                    s_red[i][warp][b + 4] += r4; s_red[i][warp][b + 5] += r5;
                }
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < cnt * 18; idx += 256) {
        const int i = idx / 18, k = idx - i * 18, a = a0 + i;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[i][w][k];
        const int m = k / 6, q = k - m * 6;
        if (q < 2) dq0[(int64_t)a * 8 + sm.q_d1[q][m]] += tot;
        else dpot[(int64_t)a * 16 + sm.pot_d1[q - 2][m]] += tot;
    }
}

// DA-S3 Part A (V3): 4-blk/SM float2 LDS.64 fused U.mlp middle forward (H = 64: ln0 -> W1 -> ln1 -> W2 -> ln2).
// Single shared 16 KB s_w2[64][32] buffer (total SMEM = 20 KB -> 4 blk/SM!), 0 bank conflicts, STACK:0.
__global__ LOUP_HIP_BOUNDS(128) void u_mlp_mid_fwd_64_kernel(
    int n, const float* __restrict__ b0_sp, const int* __restrict__ sp, const float* __restrict__ b0_flat,
    const float* __restrict__ g0, const float* __restrict__ be0,
    const float* __restrict__ W1, const float* __restrict__ b1,
    const float* __restrict__ g1, const float* __restrict__ be1,
    const float* __restrict__ W2, const float* __restrict__ b2,
    const float* __restrict__ g2, const float* __restrict__ be2,
    float* __restrict__ z0, float* __restrict__ act2) {
    constexpr int BM_W = 4;
    constexpr int BM = 4 * BM_W;  // 16 atoms per CTA
    __shared__ float2 s_w2[64][32];  // 16 KB: reused for W1 then W2!
    __shared__ float s_a[BM][64];    // 4 KB
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int a0 = blockIdx.x * BM;
    if (a0 >= n) return;
    const int a_base = a0 + warp * BM_W;

    const float2 lg0 = reinterpret_cast<const float2*>(g0)[lane];
    const float2 lbe0 = reinterpret_cast<const float2*>(be0)[lane];
    const float2 lb0 = b0_flat ? reinterpret_cast<const float2*>(b0_flat)[lane] : make_float2(0.0f, 0.0f);
    // Stage 0: bias + LN0 + SiLU0 -> s_a
    #pragma unroll
    for (int r = 0; r < BM_W; ++r) {
        const int a = a_base + r;
        float2* sa2 = reinterpret_cast<float2*>(s_a[warp * BM_W + r]);
        if (a < n) {
            float2* zr2 = reinterpret_cast<float2*>(z0 + (int64_t)a * 64);
            const float2 zv = zr2[lane];
            const float2 bv = b0_sp ? reinterpret_cast<const float2*>(b0_sp + (int64_t)sp[a] * 64)[lane] : lb0;
            const float vx = zv.x + bv.x, vy = zv.y + bv.y;
            zr2[lane] = make_float2(vx, vy);
            float s = vx + vy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
            const float mean = s * (1.0f / 64.0f);
            const float dx = vx - mean, dy = vy - mean;
            float s2 = dx * dx + dy * dy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
            const float rstd = rsqrtf(s2 * (1.0f / 64.0f) + 1e-5f);
            sa2[lane] = make_float2(silu_f(lg0.x * dx * rstd + lbe0.x), silu_f(lg0.y * dy * rstd + lbe0.y));
        } else {
            sa2[lane] = make_float2(0.0f, 0.0f);
        }
    }
    // Load W1 [64, 64] = 1024 float4s -> 8 float4s per thread into s_w2
    {
        const float4* W4 = reinterpret_cast<const float4*>(W1);
        float4* dst4 = reinterpret_cast<float4*>(&s_w2[0][0]);
        #pragma unroll
        for (int t = 0; t < 8; ++t) dst4[tid + t * 128] = W4[tid + t * 128];
    }
    __syncthreads();

    // Stage 1: z1 = a0 @ W1 + b1 -> LN1 + SiLU1 -> s_a
    float2 acc[BM_W];
    {
        const float2 lb1 = reinterpret_cast<const float2*>(b1)[lane];
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) acc[r] = lb1;
        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            const float2 w = s_w2[k][lane];
            #pragma unroll
            for (int r = 0; r < BM_W; ++r) {
                const float av = s_a[warp * BM_W + r][k];
                acc[r].x = fmaf(av, w.x, acc[r].x);
                acc[r].y = fmaf(av, w.y, acc[r].y);
            }
        }
        const float2 lg1 = reinterpret_cast<const float2*>(g1)[lane];
        const float2 lbe1 = reinterpret_cast<const float2*>(be1)[lane];
        loup_sync32();
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {
            float s = acc[r].x + acc[r].y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
            const float mean = s * (1.0f / 64.0f);
            const float dx = acc[r].x - mean, dy = acc[r].y - mean;
            float s2 = dx * dx + dy * dy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
            const float rstd = rsqrtf(s2 * (1.0f / 64.0f) + 1e-5f);
            reinterpret_cast<float2*>(s_a[warp * BM_W + r])[lane] =
                make_float2(silu_f(lg1.x * dx * rstd + lbe1.x), silu_f(lg1.y * dy * rstd + lbe1.y));
        }
    }
    __syncthreads();
    // Load W2 [64, 64] into s_w2
    {
        const float4* W4 = reinterpret_cast<const float4*>(W2);
        float4* dst4 = reinterpret_cast<float4*>(&s_w2[0][0]);
        #pragma unroll
        for (int t = 0; t < 8; ++t) dst4[tid + t * 128] = W4[tid + t * 128];
    }
    __syncthreads();

    // Stage 2: z2 = a1 @ W2 + b2 -> LN2 + SiLU2 -> act2
    const float2 lb2 = reinterpret_cast<const float2*>(b2)[lane];
    #pragma unroll
    for (int r = 0; r < BM_W; ++r) acc[r] = lb2;
    #pragma unroll 8
    for (int k = 0; k < 64; ++k) {
        const float2 w = s_w2[k][lane];
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {
            const float av = s_a[warp * BM_W + r][k];
            acc[r].x = fmaf(av, w.x, acc[r].x);
            acc[r].y = fmaf(av, w.y, acc[r].y);
        }
    }
    const float2 lg2 = reinterpret_cast<const float2*>(g2)[lane];
    const float2 lbe2 = reinterpret_cast<const float2*>(be2)[lane];
    #pragma unroll
    for (int r = 0; r < BM_W; ++r) {
        const int a = a_base + r;
        if (a < n) {
            float s = acc[r].x + acc[r].y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
            const float mean = s * (1.0f / 64.0f);
            const float dx = acc[r].x - mean, dy = acc[r].y - mean;
            float s2 = dx * dx + dy * dy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
            const float rstd = rsqrtf(s2 * (1.0f / 64.0f) + 1e-5f);
            reinterpret_cast<float2*>(act2 + (int64_t)a * 64)[lane] =
                make_float2(silu_f(lg2.x * dx * rstd + lbe2.x), silu_f(lg2.y * dy * rstd + lbe2.y));
        }
    }
}

// DA-S3 Part A (V3): 4-blk/SM float2 LDS.64 fused U.mlp middle backward (H = 64, 24 KB SMEM, pre-transposed W1T/W2T).
__global__ LOUP_HIP_BOUNDS(128) void u_mlp_mid_bwd_64_kernel(
    int n, const float* __restrict__ z0,
    const float* __restrict__ g0, const float* __restrict__ be0,
    const float* __restrict__ W1, const float* __restrict__ W1T, const float* __restrict__ b1,
    const float* __restrict__ g1, const float* __restrict__ be1,
    const float* __restrict__ W2, const float* __restrict__ W2T, const float* __restrict__ b2,
    const float* __restrict__ g2, const float* __restrict__ be2,
    const float* __restrict__ da2, float* __restrict__ dz0) {
    constexpr int BM_W = 4;
    constexpr int BM = 4 * BM_W;  // 16 atoms per CTA
    __shared__ float2 s_w2[64][32];  // 16 KB: W1 -> W2 -> W2T -> W1T
    __shared__ float s_a[BM][64];    // 4 KB
    __shared__ float2 s_z1[BM][32];  // 4 KB
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int a0 = blockIdx.x * BM;
    if (a0 >= n) return;
    const int a_base = a0 + warp * BM_W;

    auto load_w = [&](const float* __restrict__ W) {
        const float4* W4 = reinterpret_cast<const float4*>(W);
        float4* dst4 = reinterpret_cast<float4*>(&s_w2[0][0]);
        #pragma unroll
        for (int t = 0; t < 8; ++t) dst4[tid + t * 128] = W4[tid + t * 128];
    };

    float m0[BM_W], r0[BM_W], m1[BM_W], r1[BM_W];
    const float2 lg0 = reinterpret_cast<const float2*>(g0)[lane];
    const float2 lbe0 = reinterpret_cast<const float2*>(be0)[lane];
    #pragma unroll
    for (int r = 0; r < BM_W; ++r) {
        const int a = a_base + r;
        float2* sa2 = reinterpret_cast<float2*>(s_a[warp * BM_W + r]);
        if (a < n) {
            const float2 zv = reinterpret_cast<const float2*>(z0 + (int64_t)a * 64)[lane];
            float s = zv.x + zv.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
            const float mean = s * (1.0f / 64.0f);
            const float dx = zv.x - mean, dy = zv.y - mean;
            float s2 = dx * dx + dy * dy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
            const float rstd = rsqrtf(s2 * (1.0f / 64.0f) + 1e-5f);
            m0[r] = mean; r0[r] = rstd;
            sa2[lane] = make_float2(silu_f(lg0.x * dx * rstd + lbe0.x), silu_f(lg0.y * dy * rstd + lbe0.y));
        } else {
            m0[r] = 0.0f; r0[r] = 1.0f;
            sa2[lane] = make_float2(0.0f, 0.0f);
        }
    }
    load_w(W1);
    __syncthreads();

    float2 acc[BM_W];
    auto mm_64 = [&](const float2 init) {
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) acc[r] = init;
        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            const float2 w = s_w2[k][lane];
            #pragma unroll
            for (int r = 0; r < BM_W; ++r) {
                const float av = s_a[warp * BM_W + r][k];
                acc[r].x = fmaf(av, w.x, acc[r].x);
                acc[r].y = fmaf(av, w.y, acc[r].y);
            }
        }
    };

    // Recompute z1 -> s_z1, a1 -> s_a
    mm_64(reinterpret_cast<const float2*>(b1)[lane]);
    {
        const float2 lg1 = reinterpret_cast<const float2*>(g1)[lane];
        const float2 lbe1 = reinterpret_cast<const float2*>(be1)[lane];
        loup_sync32();
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {
            s_z1[warp * BM_W + r][lane] = acc[r];
            float s = acc[r].x + acc[r].y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
            const float mean = s * (1.0f / 64.0f);
            const float dx = acc[r].x - mean, dy = acc[r].y - mean;
            float s2 = dx * dx + dy * dy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
            const float rstd = rsqrtf(s2 * (1.0f / 64.0f) + 1e-5f);
            m1[r] = mean; r1[r] = rstd;
            reinterpret_cast<float2*>(s_a[warp * BM_W + r])[lane] =
                make_float2(silu_f(lg1.x * dx * rstd + lbe1.x), silu_f(lg1.y * dy * rstd + lbe1.y));
        }
    }
    __syncthreads();
    load_w(W2);
    __syncthreads();

    // Recompute z2 -> immediate LN2+SiLU2 bwd -> dz2 in s_a
    mm_64(reinterpret_cast<const float2*>(b2)[lane]);
    {
        const float2 lg2 = reinterpret_cast<const float2*>(g2)[lane];
        const float2 lbe2 = reinterpret_cast<const float2*>(be2)[lane];
        loup_sync32();
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {
            const int a = a_base + r;
            float2* sa2 = reinterpret_cast<float2*>(s_a[warp * BM_W + r]);
            if (a < n) {
                float s = acc[r].x + acc[r].y;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
                const float mean = s * (1.0f / 64.0f);
                const float dx = acc[r].x - mean, dy = acc[r].y - mean;
                float s2 = dx * dx + dy * dy;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
                const float rstd = rsqrtf(s2 * (1.0f / 64.0f) + 1e-5f);
                const float xhx = dx * rstd, xhy = dy * rstd;
                const float2 gr = reinterpret_cast<const float2*>(da2 + (int64_t)a * 64)[lane];
                const float dxhx = gr.x * dsilu_f(lg2.x * xhx + lbe2.x) * lg2.x;
                const float dxhy = gr.y * dsilu_f(lg2.y * xhy + lbe2.y) * lg2.y;
                float mm1 = dxhx + dxhy, mm2 = dxhx * xhx + dxhy * xhy;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mm1 += loup_shfl_xor32(mm1, off);
                    mm2 += loup_shfl_xor32(mm2, off);
                }
                mm1 *= (1.0f / 64.0f); mm2 *= (1.0f / 64.0f);
                sa2[lane] = make_float2(rstd * (dxhx - mm1 - xhx * mm2), rstd * (dxhy - mm1 - xhy * mm2));
            } else {
                sa2[lane] = make_float2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();
    load_w(W2T);
    __syncthreads();

    // da1 = dz2 @ W2^T -> LN1+SiLU1 bwd -> dz1 in s_a
    mm_64(make_float2(0.0f, 0.0f));
    {
        const float2 lg1 = reinterpret_cast<const float2*>(g1)[lane];
        const float2 lbe1 = reinterpret_cast<const float2*>(be1)[lane];
        loup_sync32();
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {
            const float2 z1v = s_z1[warp * BM_W + r][lane];
            const float xhx = (z1v.x - m1[r]) * r1[r], xhy = (z1v.y - m1[r]) * r1[r];
            const float dxhx = acc[r].x * dsilu_f(lg1.x * xhx + lbe1.x) * lg1.x;
            const float dxhy = acc[r].y * dsilu_f(lg1.y * xhy + lbe1.y) * lg1.y;
            float mm1 = dxhx + dxhy, mm2 = dxhx * xhx + dxhy * xhy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mm1 += loup_shfl_xor32(mm1, off);
                mm2 += loup_shfl_xor32(mm2, off);
            }
            mm1 *= (1.0f / 64.0f); mm2 *= (1.0f / 64.0f);
            reinterpret_cast<float2*>(s_a[warp * BM_W + r])[lane] =
                make_float2(r1[r] * (dxhx - mm1 - xhx * mm2), r1[r] * (dxhy - mm1 - xhy * mm2));
        }
    }
    __syncthreads();
    load_w(W1T);
    __syncthreads();

    // da0 = dz1 @ W1^T -> LN0+SiLU0 bwd -> write dz0
    mm_64(make_float2(0.0f, 0.0f));
    #pragma unroll
    for (int r = 0; r < BM_W; ++r) {
        const int a = a_base + r;
        if (a < n) {
            const float2 zv = reinterpret_cast<const float2*>(z0 + (int64_t)a * 64)[lane];
            const float xhx = (zv.x - m0[r]) * r0[r], xhy = (zv.y - m0[r]) * r0[r];
            const float dxhx = acc[r].x * dsilu_f(lg0.x * xhx + lbe0.x) * lg0.x;
            const float dxhy = acc[r].y * dsilu_f(lg0.y * xhy + lbe0.y) * lg0.y;
            float mm1 = dxhx + dxhy, mm2 = dxhx * xhx + dxhy * xhy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mm1 += loup_shfl_xor32(mm1, off);
                mm2 += loup_shfl_xor32(mm2, off);
            }
            mm1 *= (1.0f / 64.0f); mm2 *= (1.0f / 64.0f);
            reinterpret_cast<float2*>(dz0 + (int64_t)a * 64)[lane] =
                make_float2(r0[r] * (dxhx - mm1 - xhx * mm2), r0[r] * (dxhy - mm1 - xhy * mm2));
        }
    }
}

// DA-S3 Part B: L2-streaming fused terminal le_mlp forward+backward AD (H = 128, 4 layers: W1, W2, W3).
// Takes raw z0 (without b0) -> adds b0 -> LN0+SiLU -> W1 -> LN1+SiLU -> W2 -> LN2+SiLU -> W3+b3 -> atomicAdd(energy)
// -> immediately reverses W3^T -> bwd2 -> W2^T -> bwd1 -> W1^T -> bwd0 -> dz0. SMEM ~33 KB (<48 KB, 3 blk/SM).
__global__ LOUP_HIP_BOUNDS(128) void le_mlp_fused_ad_128_kernel(
    int n, const float* __restrict__ z0_in,
    const float* __restrict__ b0, const float* __restrict__ g0, const float* __restrict__ be0,
    const float* __restrict__ W1, const float* __restrict__ W1T, const float* __restrict__ b1,
    const float* __restrict__ g1, const float* __restrict__ be1,
    const float* __restrict__ W2, const float* __restrict__ W2T, const float* __restrict__ b2,
    const float* __restrict__ g2, const float* __restrict__ be2,
    const float* __restrict__ W3, const float* __restrict__ b3,
    double* __restrict__ energy, float* __restrict__ dz0_out) {
    constexpr int BM_W = 4;
    constexpr int BM = 4 * BM_W;  // 16 atoms per CTA, lane owns 4 consecutive cols via float4 LDS.128!
    __shared__ float4 s_z1[BM][32];
    __shared__ float s_a[BM][128];
    __shared__ float4 s_wt4[16][32];  // 8 KB: 1 LDS.128 per kk (4x fewer LDS insts, 0 runtime transpose!)
    __shared__ double s_e[4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int a0 = blockIdx.x * BM;
    if (a0 >= n) return;
    const int a_base = a0 + warp * BM_W;

    float m0[BM_W], r0[BM_W], m1[BM_W], r1[BM_W];
    const float4 lb0 = reinterpret_cast<const float4*>(b0)[lane];
    const float4 lg0 = reinterpret_cast<const float4*>(g0)[lane];
    const float4 lbe0 = reinterpret_cast<const float4*>(be0)[lane];
    // Stage 0: z0_in + b0 -> LN0 + SiLU0 -> s_a (1 LDG.128 per atom!)
    #pragma unroll
    for (int r = 0; r < BM_W; ++r) {
        const int a = a_base + r;
        float4* sa4 = reinterpret_cast<float4*>(s_a[warp * BM_W + r]);
        if (a < n) {
            const float4 zv = reinterpret_cast<const float4*>(z0_in + (int64_t)a * 128)[lane];
            const float vx = zv.x + lb0.x, vy = zv.y + lb0.y, vz = zv.z + lb0.z, vw = zv.w + lb0.w;
            float s = vx + vy + vz + vw;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
            const float mean = s * (1.0f / 128.0f);
            const float dx = vx - mean, dy = vy - mean, dz = vz - mean, dw = vw - mean;
            float s2 = dx * dx + dy * dy + dz * dz + dw * dw;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
            const float rstd = rsqrtf(s2 * (1.0f / 128.0f) + 1e-5f);
            m0[r] = mean; r0[r] = rstd;
            sa4[lane] = make_float4(silu_f(lg0.x * dx * rstd + lbe0.x), silu_f(lg0.y * dy * rstd + lbe0.y),
                                    silu_f(lg0.z * dz * rstd + lbe0.z), silu_f(lg0.w * dw * rstd + lbe0.w));
        } else {
            m0[r] = 0.0f; r0[r] = 1.0f;
            sa4[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    auto matmul_128 = [&](const float* __restrict__ W, const float* __restrict__ b, float4 acc[BM_W]) {
        const float4 bv = b ? reinterpret_cast<const float4*>(b)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) acc[r] = bv;
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const float4* W4 = reinterpret_cast<const float4*>(W + (int64_t)k0 * 128);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int idx4 = tid + t * 128;
                s_wt4[idx4 >> 5][idx4 & 31] = W4[idx4];
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const float4 w = s_wt4[kk][lane];
                #pragma unroll
                for (int r = 0; r < BM_W; ++r) {
                    const float av = s_a[warp * BM_W + r][k0 + kk];
                    acc[r].x = fmaf(av, w.x, acc[r].x); acc[r].y = fmaf(av, w.y, acc[r].y);
                    acc[r].z = fmaf(av, w.z, acc[r].z); acc[r].w = fmaf(av, w.w, acc[r].w);
                }
            }
            __syncthreads();
        }
    };

    float4 acc[BM_W];
    // Stage 1: z1 = a0 @ W1 + b1 -> save s_z1, LN1 + SiLU1 -> s_a
    matmul_128(W1, b1, acc);
    {
        const float4 lg1 = reinterpret_cast<const float4*>(g1)[lane];
        const float4 lbe1 = reinterpret_cast<const float4*>(be1)[lane];
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {
            s_z1[warp * BM_W + r][lane] = acc[r];
            float s = acc[r].x + acc[r].y + acc[r].z + acc[r].w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
            const float mean = s * (1.0f / 128.0f);
            const float dx = acc[r].x - mean, dy = acc[r].y - mean, dz = acc[r].z - mean, dw = acc[r].w - mean;
            float s2 = dx * dx + dy * dy + dz * dz + dw * dw;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
            const float rstd = rsqrtf(s2 * (1.0f / 128.0f) + 1e-5f);
            m1[r] = mean; r1[r] = rstd;
            reinterpret_cast<float4*>(s_a[warp * BM_W + r])[lane] = make_float4(
                silu_f(lg1.x * dx * rstd + lbe1.x), silu_f(lg1.y * dy * rstd + lbe1.y),
                silu_f(lg1.z * dz * rstd + lbe1.z), silu_f(lg1.w * dw * rstd + lbe1.w));
        }
    }
    __syncthreads();

    // Stage 2: z2 = a1 @ W2 + b2 -> LN2 + SiLU2 -> W3 dot -> energy + immediate bwd2 -> dz2 in s_a!
    matmul_128(W2, b2, acc);
    {
        const float4 lg2 = reinterpret_cast<const float4*>(g2)[lane];
        const float4 lbe2 = reinterpret_cast<const float4*>(be2)[lane];
        const float4 lw3 = reinterpret_cast<const float4*>(W3)[lane];
        const float b3v = b3[0];
        double e_warp = 0.0;
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {
            const int a = a_base + r;
            float4* sa4 = reinterpret_cast<float4*>(s_a[warp * BM_W + r]);
            if (a < n) {
                float s = acc[r].x + acc[r].y + acc[r].z + acc[r].w;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
                const float mean = s * (1.0f / 128.0f);
                const float dx = acc[r].x - mean, dy = acc[r].y - mean, dz = acc[r].z - mean, dw = acc[r].w - mean;
                float s2 = dx * dx + dy * dy + dz * dz + dw * dw;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s2 += loup_shfl_xor32(s2, off);
                const float rstd = rsqrtf(s2 * (1.0f / 128.0f) + 1e-5f);
                const float xhx = dx * rstd, xhy = dy * rstd, xhz = dz * rstd, xhw = dw * rstd;
                const float yx = lg2.x * xhx + lbe2.x, yy = lg2.y * xhy + lbe2.y;
                const float yz = lg2.z * xhz + lbe2.z, yw = lg2.w * xhw + lbe2.w;
                const float sgx = sig_f(yx), sgy = sig_f(yy), sgz = sig_f(yz), sgw = sig_f(yw);
                float es = fmaf(yx * sgx, lw3.x, fmaf(yy * sgy, lw3.y, fmaf(yz * sgz, lw3.z, (yw * sgw) * lw3.w)));
                const float dxx = lw3.x * (sgx * (1.0f + yx * (1.0f - sgx))) * lg2.x;
                const float dxy = lw3.y * (sgy * (1.0f + yy * (1.0f - sgy))) * lg2.y;
                const float dxz = lw3.z * (sgz * (1.0f + yz * (1.0f - sgz))) * lg2.z;
                const float dxw = lw3.w * (sgw * (1.0f + yw * (1.0f - sgw))) * lg2.w;
                float mm1 = dxx + dxy + dxz + dxw;
                float mm2 = dxx * xhx + dxy * xhy + dxz * xhz + dxw * xhw;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    es += loup_shfl_xor32(es, off);
                    mm1 += loup_shfl_xor32(mm1, off);
                    mm2 += loup_shfl_xor32(mm2, off);
                }
                if (lane == 0) e_warp += (double)(es + b3v);
                mm1 *= (1.0f / 128.0f); mm2 *= (1.0f / 128.0f);
                sa4[lane] = make_float4(rstd * (dxx - mm1 - xhx * mm2), rstd * (dxy - mm1 - xhy * mm2),
                                        rstd * (dxz - mm1 - xhz * mm2), rstd * (dxw - mm1 - xhw * mm2));
            } else {
                sa4[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (lane == 0) s_e[warp] = e_warp;
    }
    __syncthreads();
    if (tid == 0) atomicAdd(energy, s_e[0] + s_e[1] + s_e[2] + s_e[3]);

    // Backward Stage 1: da1 = dz2 @ W2^T (using pre-transposed W2T!) -> bwd1 -> dz1 in s_a
    matmul_128(W2T, nullptr, acc);
    {
        const float4 lg1 = reinterpret_cast<const float4*>(g1)[lane];
        const float4 lbe1 = reinterpret_cast<const float4*>(be1)[lane];
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {
            const float4 z1v = s_z1[warp * BM_W + r][lane];
            const float xhx = (z1v.x - m1[r]) * r1[r], xhy = (z1v.y - m1[r]) * r1[r];
            const float xhz = (z1v.z - m1[r]) * r1[r], xhw = (z1v.w - m1[r]) * r1[r];
            const float dxx = acc[r].x * dsilu_f(lg1.x * xhx + lbe1.x) * lg1.x;
            const float dxy = acc[r].y * dsilu_f(lg1.y * xhy + lbe1.y) * lg1.y;
            const float dxz = acc[r].z * dsilu_f(lg1.z * xhz + lbe1.z) * lg1.z;
            const float dxw = acc[r].w * dsilu_f(lg1.w * xhw + lbe1.w) * lg1.w;
            float mm1 = dxx + dxy + dxz + dxw;
            float mm2 = dxx * xhx + dxy * xhy + dxz * xhz + dxw * xhw;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mm1 += loup_shfl_xor32(mm1, off);
                mm2 += loup_shfl_xor32(mm2, off);
            }
            mm1 *= (1.0f / 128.0f); mm2 *= (1.0f / 128.0f);
            reinterpret_cast<float4*>(s_a[warp * BM_W + r])[lane] = make_float4(
                r1[r] * (dxx - mm1 - xhx * mm2), r1[r] * (dxy - mm1 - xhy * mm2),
                r1[r] * (dxz - mm1 - xhz * mm2), r1[r] * (dxw - mm1 - xhw * mm2));
        }
    }
    __syncthreads();

    // Backward Stage 0: da0 = dz1 @ W1^T (using pre-transposed W1T!) -> bwd0 -> write dz0_out
    matmul_128(W1T, nullptr, acc);
    #pragma unroll
    for (int r = 0; r < BM_W; ++r) {
        const int a = a_base + r;
        if (a < n) {
            const float4 zv = reinterpret_cast<const float4*>(z0_in + (int64_t)a * 128)[lane];
            const float xhx = (zv.x + lb0.x - m0[r]) * r0[r], xhy = (zv.y + lb0.y - m0[r]) * r0[r];
            const float xhz = (zv.z + lb0.z - m0[r]) * r0[r], xhw = (zv.w + lb0.w - m0[r]) * r0[r];
            const float dxx = acc[r].x * dsilu_f(lg0.x * xhx + lbe0.x) * lg0.x;
            const float dxy = acc[r].y * dsilu_f(lg0.y * xhy + lbe0.y) * lg0.y;
            const float dxz = acc[r].z * dsilu_f(lg0.z * xhz + lbe0.z) * lg0.z;
            const float dxw = acc[r].w * dsilu_f(lg0.w * xhw + lbe0.w) * lg0.w;
            float mm1 = dxx + dxy + dxz + dxw;
            float mm2 = dxx * xhx + dxy * xhy + dxz * xhz + dxw * xhw;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mm1 += loup_shfl_xor32(mm1, off);
                mm2 += loup_shfl_xor32(mm2, off);
            }
            mm1 *= (1.0f / 128.0f); mm2 *= (1.0f / 128.0f);
            reinterpret_cast<float4*>(dz0_out + (int64_t)a * 128)[lane] = make_float4(
                r0[r] * (dxx - mm1 - xhx * mm2), r0[r] * (dxy - mm1 - xhy * mm2),
                r0[r] * (dxz - mm1 - xhz * mm2), r0[r] * (dxw - mm1 - xhw * mm2));
        }
    }
}

// T1: Exact SO(3) Schur-compacted LR.src_t forward & backward (l=0: cols 0,4 only; l=1: m-tied cols 1..3, 5..7).
struct SrcSchurArgs {
    int nL;
    const float* h0[4];
    const float* w0[4];  // [2, C]: row 0 = col 0, row 1 = col 4
    const float* h1[4];
    const float* w1[4];  // [2, C]: row 0 = m-tied col 1..3, row 1 = m-tied col 5..7
};

__global__ LOUP_HIP_BOUNDS(256) void src_schur_fwd_kernel(
    int N, int C, SrcSchurArgs args, const float* __restrict__ qsrc_bias,
    const int* __restrict__ sp, float* __restrict__ qsrc) {
    constexpr int BM = 16;
    __shared__ float s_red[BM][8][8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, N - a0);
    if (cnt <= 0) return;
    for (int idx = tid; idx < cnt * 64; idx += 256) (&s_red[0][0][0])[idx] = 0.0f;
    __syncthreads();
    for (int c0 = 0; c0 < C; c0 += 256) {
        const int c = c0 + tid;
        const bool vc = c < C;
        for (int t = 0; t < args.nL; ++t) {
            if (args.w0[t]) {
                const float wa = vc ? args.w0[t][c] : 0.0f;
                const float wb = vc ? args.w0[t][C + c] : 0.0f;
                const float* ht = args.h0[t];
                for (int i = 0; i < cnt; ++i) {
                    const float hv = vc ? ht[(int64_t)(a0 + i) * C + c] : 0.0f;
                    float r0 = hv * wa, r4 = hv * wb;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        r0 += loup_shfl_xor32(r0, off);
                        r4 += loup_shfl_xor32(r4, off);
                    }
                    if (lane == 0) {
                        s_red[i][warp][0] += r0;
                        s_red[i][warp][4] += r4;
                    }
                }
            }
            if (args.w1[t]) {
                const float wa = vc ? args.w1[t][c] : 0.0f;
                const float wb = vc ? args.w1[t][C + c] : 0.0f;
                const float* ht = args.h1[t];
                for (int i = 0; i < cnt; ++i) {
                    const int64_t base = (int64_t)(a0 + i) * 3 * C + c;
                    #pragma unroll
                    for (int m = 0; m < 3; ++m) {
                        const float hv = vc ? ht[base + (int64_t)m * C] : 0.0f;
                        float ra = hv * wa, rb = hv * wb;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            ra += loup_shfl_xor32(ra, off);
                            rb += loup_shfl_xor32(rb, off);
                        }
                        if (lane == 0) {
                            s_red[i][warp][1 + m] += ra;
                            s_red[i][warp][5 + m] += rb;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < cnt * 8; idx += 256) {
        const int i = idx >> 3, k = idx & 7, a = a0 + i;
        float tot = qsrc_bias ? qsrc_bias[(int64_t)sp[a] * 8 + k] : 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[i][w][k];
        qsrc[(int64_t)a * 8 + k] = tot;
    }
}

__global__ LOUP_HIP_BOUNDS(256) void src_schur_bwd_l0_kernel(
    int N, int C, const float* __restrict__ dq2, const float* __restrict__ w0, float* __restrict__ dh0) {
    constexpr int BM = 16;
    __shared__ float s_dq[BM][2];
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, N - a0);
    if (cnt <= 0) return;
    if (threadIdx.x < cnt) {
        const int a = a0 + threadIdx.x;
        s_dq[threadIdx.x][0] = dq2[(int64_t)a * 8 + 0];
        s_dq[threadIdx.x][1] = dq2[(int64_t)a * 8 + 4];
    }
    __syncthreads();
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float wa = w0[c], wb = w0[C + c];
    for (int i = 0; i < cnt; ++i)
        dh0[(int64_t)(a0 + i) * C + c] = fmaf(s_dq[i][0], wa, fmaf(s_dq[i][1], wb, dh0[(int64_t)(a0 + i) * C + c]));
}

// Merged src_schur_bwd(L-1, l=0) + fk_W1^T: single RMW on dh[L-1][0]!
__global__ LOUP_HIP_BOUNDS(256) void src_fk_bwd_l0_kernel(
    int N, int C, const float* __restrict__ dq2, const float* __restrict__ w0,
    const float* __restrict__ dfx, const float* __restrict__ fk_W1T, float* __restrict__ dh0) {
    constexpr int BM = 16;
    __shared__ float s_dq[BM][2];
    __shared__ float s_dfx[BM][16];
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, N - a0);
    if (cnt <= 0) return;
    if (w0 && threadIdx.x < cnt) {
        const int a = a0 + threadIdx.x;
        s_dq[threadIdx.x][0] = dq2[(int64_t)a * 8 + 0];
        s_dq[threadIdx.x][1] = dq2[(int64_t)a * 8 + 4];
    }
    for (int idx = threadIdx.x; idx < cnt * 16; idx += 256)
        s_dfx[idx >> 4][idx & 15] = dfx[(int64_t)(a0 + (idx >> 4)) * 16 + (idx & 15)];
    __syncthreads();
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float wa = w0 ? w0[c] : 0.0f, wb = w0 ? w0[C + c] : 0.0f;
    float wf[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) wf[k] = fk_W1T[(size_t)k * C + c];
    for (int i = 0; i < cnt; ++i) {
        float acc = dh0[(int64_t)(a0 + i) * C + c];
        if (w0) acc = fmaf(s_dq[i][0], wa, fmaf(s_dq[i][1], wb, acc));
        const float* fx = s_dfx[i];
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc = fmaf(fx[k], wf[k], acc);
        dh0[(int64_t)(a0 + i) * C + c] = acc;
    }
}

__global__ LOUP_HIP_BOUNDS(256) void src_schur_bwd_l1_kernel(
    int N, int C, const float* __restrict__ dq2, const float* __restrict__ w1, float* __restrict__ dh1) {
    constexpr int BM = 16;
    __shared__ float s_dq[BM][6];
    const int a0 = blockIdx.x * BM;
    const int cnt = min(BM, N - a0);
    if (cnt <= 0) return;
    if (threadIdx.x < cnt) {
        const float* r = dq2 + (int64_t)(a0 + threadIdx.x) * 8;
        s_dq[threadIdx.x][0] = r[1]; s_dq[threadIdx.x][1] = r[2]; s_dq[threadIdx.x][2] = r[3];
        s_dq[threadIdx.x][3] = r[5]; s_dq[threadIdx.x][4] = r[6]; s_dq[threadIdx.x][5] = r[7];
    }
    __syncthreads();
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float wa = w1[c], wb = w1[C + c];
    for (int i = 0; i < cnt; ++i) {
        float* dst = dh1 + (int64_t)(a0 + i) * 3 * C + c;
        dst[0 * C] = fmaf(s_dq[i][0], wa, fmaf(s_dq[i][3], wb, dst[0 * C]));
        dst[1 * C] = fmaf(s_dq[i][1], wa, fmaf(s_dq[i][4], wb, dst[1 * C]));
        dst[2 * C] = fmaf(s_dq[i][2], wa, fmaf(s_dq[i][5], wb, dst[2 * C]));
    }
}

// Component 4: BM=32 tiled FP32 SIMT fused bcast_mul -> ro_W1 forward for l = 0 (NOUT = 32 or 64; W & s0 stride 64).
template <int NOUT>
__global__ LOUP_HIP_BOUNDS(256) void bcast_mul_ro_fwd_l0_kernel(
    int n, int C, const float* __restrict__ fm0, const float* __restrict__ P0, const float* __restrict__ pb,
    const float* __restrict__ W0, float* __restrict__ s0) {
    constexpr int BM = 32, BK = 32;
    __shared__ float sA[BK][BM + 1];
    __shared__ float sB[BK][NOUT + 1];
    const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
    const int a0 = blockIdx.x * BM;
    const int C4 = C >> 2;
    const float4* fm4 = reinterpret_cast<const float4*>(fm0);
    const float4* P4 = reinterpret_cast<const float4*>(P0);
    const float4* pb4 = pb ? reinterpret_cast<const float4*>(pb) : nullptr;
    const float4* W4 = reinterpret_cast<const float4*>(W0);
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int al = tid >> 3, k4 = tid & 7;
    constexpr int NW4 = NOUT >> 2;
    for (int k0 = 0; k0 < C; k0 += BK) {
        const int k04 = k0 >> 2;
        const int a = a0 + al;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (a < n) {
            const float4 f = fm4[(int64_t)a * C4 + k04 + k4];
            float4 p = P4[(int64_t)a * C4 + k04 + k4];
            if (pb4) {
                const float4 b = __ldg(pb4 + k04 + k4);
                p.x += b.x; p.y += b.y; p.z += b.z; p.w += b.w;
            }
            v = make_float4(f.x * p.x, f.y * p.y, f.z * p.z, f.w * p.w);
        }
        sA[(k4 << 2) + 0][al] = v.x; sA[(k4 << 2) + 1][al] = v.y;
        sA[(k4 << 2) + 2][al] = v.z; sA[(k4 << 2) + 3][al] = v.w;
        for (int q = tid; q < BK * NW4; q += 256) {
            const int k = q / NW4, j4 = q - k * NW4;
            const float4 w = __ldg(W4 + (int64_t)(k0 + k) * 16 + j4);
            sB[k][(j4 << 2) + 0] = w.x; sB[k][(j4 << 2) + 1] = w.y;
            sB[k][(j4 << 2) + 2] = w.z; sB[k][(j4 << 2) + 3] = w.w;
        }
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            const float a0v = sA[k][ty * 4 + 0], a1v = sA[k][ty * 4 + 1];
            const float a2v = sA[k][ty * 4 + 2], a3v = sA[k][ty * 4 + 3];
            const float w0 = sB[k][tx];
            acc0[0] = fmaf(a0v, w0, acc0[0]); acc0[1] = fmaf(a1v, w0, acc0[1]);
            acc0[2] = fmaf(a2v, w0, acc0[2]); acc0[3] = fmaf(a3v, w0, acc0[3]);
            if constexpr (NOUT == 64) {
                const float w1 = sB[k][tx + 32];
                acc1[0] = fmaf(a0v, w1, acc1[0]); acc1[1] = fmaf(a1v, w1, acc1[1]);
                acc1[2] = fmaf(a2v, w1, acc1[2]); acc1[3] = fmaf(a3v, w1, acc1[3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int a = a0 + ty * 4 + u;
        if (a < n) {
            s0[(int64_t)a * 64 + tx] = acc0[u];
            if constexpr (NOUT == 64) s0[(int64_t)a * 64 + 32 + tx] = acc1[u];
        }
    }
}

// Component 4: Tiled FP32 SIMT fused bcast_mul -> ro_W1 forward for l = 1 (BN = 32, d = 3).
__global__ LOUP_HIP_BOUNDS(256) void bcast_mul_ro_fwd_l1_kernel(
    int n, int C, const float* __restrict__ fm1, const float* __restrict__ P1, const float* __restrict__ pb,
    const float* __restrict__ W1, float* __restrict__ v1) {
    constexpr int BM = 32, BK = 32;
    __shared__ float sA[3][BK][BM + 1];
    __shared__ float sB[BK][33];
    const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
    const int a0 = blockIdx.x * BM;
    const int C4 = C >> 2;
    const float4* fm4 = reinterpret_cast<const float4*>(fm1);
    const float4* P4 = reinterpret_cast<const float4*>(P1);
    const float4* pb4 = pb ? reinterpret_cast<const float4*>(pb) : nullptr;
    const float4* W4 = reinterpret_cast<const float4*>(W1);
    float acc[3][4];
    #pragma unroll
    for (int m = 0; m < 3; ++m)
        #pragma unroll
        for (int u = 0; u < 4; ++u) acc[m][u] = 0.0f;
    const int al = tid >> 3, k4 = tid & 7;
    for (int k0 = 0; k0 < C; k0 += BK) {
        const int k04 = k0 >> 2;
        const int a = a0 + al;
        if (a < n) {
            float4 p = P4[(int64_t)a * C4 + k04 + k4];
            if (pb4) {
                const float4 b = __ldg(pb4 + k04 + k4);
                p.x += b.x; p.y += b.y; p.z += b.z; p.w += b.w;
            }
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float4 f = fm4[((int64_t)a * 3 + m) * C4 + k04 + k4];
                sA[m][(k4 << 2) + 0][al] = f.x * p.x;
                sA[m][(k4 << 2) + 1][al] = f.y * p.y;
                sA[m][(k4 << 2) + 2][al] = f.z * p.z;
                sA[m][(k4 << 2) + 3][al] = f.w * p.w;
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                sA[m][(k4 << 2) + 0][al] = 0.0f; sA[m][(k4 << 2) + 1][al] = 0.0f;
                sA[m][(k4 << 2) + 2][al] = 0.0f; sA[m][(k4 << 2) + 3][al] = 0.0f;
            }
        }
        {
            const float4 w = __ldg(W4 + (int64_t)(k0 + al) * 8 + k4);
            sB[al][(k4 << 2) + 0] = w.x; sB[al][(k4 << 2) + 1] = w.y;
            sB[al][(k4 << 2) + 2] = w.z; sB[al][(k4 << 2) + 3] = w.w;
        }
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            const float w = sB[k][tx];
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                acc[m][0] = fmaf(sA[m][k][ty * 4 + 0], w, acc[m][0]);
                acc[m][1] = fmaf(sA[m][k][ty * 4 + 1], w, acc[m][1]);
                acc[m][2] = fmaf(sA[m][k][ty * 4 + 2], w, acc[m][2]);
                acc[m][3] = fmaf(sA[m][k][ty * 4 + 3], w, acc[m][3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int a = a0 + ty * 4 + u;
        if (a < n) {
            #pragma unroll
            for (int m = 0; m < 3; ++m) v1[((int64_t)a * 3 + m) * 32 + tx] = acc[m][u];
        }
    }
}

// Component 4: Tiled FP32 SIMT fused ro_W1^T -> bcast_mul_bwd for l = 0 (NOUT = 32 or 64; W and ds0 have stride 64).
template <int NOUT>
__global__ LOUP_HIP_BOUNDS(256) void ro_bcast_mul_bwd_l0_kernel(
    int n, int C, const float* __restrict__ ds0, const float* __restrict__ W0, const float* __restrict__ fm0,
    const float* __restrict__ P0, const float* __restrict__ pb, float* __restrict__ dfm0, float* __restrict__ dP) {
    constexpr int BM = 32, BC = 32;
    __shared__ float s_ds[BM][NOUT + 1];
    __shared__ float s_W[NOUT][BC + 1];
    const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
    const int a0 = blockIdx.x * BM, c0 = blockIdx.y * BC, c = c0 + tx;
    const float4* ds4 = reinterpret_cast<const float4*>(ds0);
    const float4* W4 = reinterpret_cast<const float4*>(W0);
    constexpr int NW4 = NOUT >> 2;
    for (int q = tid; q < BM * NW4; q += 256) {
        const int m = q / NW4, j4 = q - m * NW4;
        const int a = a0 + m;
        float4 v = (a < n) ? ds4[(int64_t)a * 16 + j4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_ds[m][(j4 << 2) + 0] = v.x; s_ds[m][(j4 << 2) + 1] = v.y;
        s_ds[m][(j4 << 2) + 2] = v.z; s_ds[m][(j4 << 2) + 3] = v.w;
    }
    for (int q = tid; q < BC * NW4; q += 256) {
        const int cl = q / NW4, j4 = q - cl * NW4;
        const float4 w = __ldg(W4 + (int64_t)(c0 + cl) * 16 + j4);
        s_W[(j4 << 2) + 0][cl] = w.x; s_W[(j4 << 2) + 1][cl] = w.y;
        s_W[(j4 << 2) + 2][cl] = w.z; s_W[(j4 << 2) + 3][cl] = w.w;
    }
    __syncthreads();
    const int m0 = ty * 4;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 8
    for (int j = 0; j < NOUT; ++j) {
        const float w = s_W[j][tx];
        d0 = fmaf(s_ds[m0 + 0][j], w, d0);
        d1 = fmaf(s_ds[m0 + 1][j], w, d1);
        d2 = fmaf(s_ds[m0 + 2][j], w, d2);
        d3 = fmaf(s_ds[m0 + 3][j], w, d3);
    }
    const float bval = pb ? __ldg(pb + c) : 0.0f;
    const float dn[4] = {d0, d1, d2, d3};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int a = a0 + m0 + u;
        if (a < n) {
            const int64_t idx = (int64_t)a * C + c;
            const float p = P0[idx] + bval;
            const float f = fm0[idx];
            dfm0[idx] = fmaf(dn[u], p, dfm0[idx]);
            dP[idx] = dn[u] * f;
        }
    }
}

// Component 4: Tiled FP32 SIMT fused ro_W1^T -> bcast_mul_bwd for l = 1 (NOUT = 32, d = 3).
__global__ LOUP_HIP_BOUNDS(256) void ro_bcast_mul_bwd_l1_kernel(
    int n, int C, const float* __restrict__ dv1, const float* __restrict__ W1, const float* __restrict__ fm1,
    const float* __restrict__ P1, const float* __restrict__ pb, float* __restrict__ dfm1, float* __restrict__ dP) {
    constexpr int BM = 32, BC = 32;
    __shared__ float s_dv[BM][3][33];
    __shared__ float s_W[32][BC + 1];
    const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
    const int a0 = blockIdx.x * BM, c0 = blockIdx.y * BC, c = c0 + tx;
    const float4* dv4 = reinterpret_cast<const float4*>(dv1);
    const float4* W4 = reinterpret_cast<const float4*>(W1);
    for (int q = tid; q < BM * 3 * 8; q += 256) {
        const int row = q >> 3, j4 = q & 7;
        const int al = row / 3, m = row - al * 3;
        const int a = a0 + al;
        const float4 v = (a < n) ? dv4[((int64_t)a * 3 + m) * 8 + j4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_dv[al][m][(j4 << 2) + 0] = v.x; s_dv[al][m][(j4 << 2) + 1] = v.y;
        s_dv[al][m][(j4 << 2) + 2] = v.z; s_dv[al][m][(j4 << 2) + 3] = v.w;
    }
    {
        const int cl = tid >> 3, j4 = tid & 7;
        const float4 w = __ldg(W4 + (int64_t)(c0 + cl) * 8 + j4);
        s_W[(j4 << 2) + 0][cl] = w.x; s_W[(j4 << 2) + 1][cl] = w.y;
        s_W[(j4 << 2) + 2][cl] = w.z; s_W[(j4 << 2) + 3][cl] = w.w;
    }
    __syncthreads();
    const float bval = pb ? __ldg(pb + c) : 0.0f;
    const int m0 = ty * 4;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int al = m0 + u, a = a0 + al;
        if (a >= n) break;
        float dn0 = 0.0f, dn1 = 0.0f, dn2 = 0.0f;
        #pragma unroll 8
        for (int j = 0; j < 32; ++j) {
            const float w = s_W[j][tx];
            dn0 = fmaf(s_dv[al][0][j], w, dn0);
            dn1 = fmaf(s_dv[al][1][j], w, dn1);
            dn2 = fmaf(s_dv[al][2][j], w, dn2);
        }
        const int64_t idxP = (int64_t)a * C + c;
        const float p = P1[idxP] + bval;
        const int64_t idx0 = ((int64_t)a * 3 + 0) * C + c;
        const int64_t idx1 = ((int64_t)a * 3 + 1) * C + c;
        const int64_t idx2 = ((int64_t)a * 3 + 2) * C + c;
        const float f0 = fm1[idx0], f1 = fm1[idx1], f2 = fm1[idx2];
        dfm1[idx0] = fmaf(dn0, p, dfm1[idx0]);
        dfm1[idx1] = fmaf(dn1, p, dfm1[idx1]);
        dfm1[idx2] = fmaf(dn2, p, dfm1[idx2]);
        dP[idxP] = fmaf(dn0, f0, fmaf(dn1, f1, dn2 * f2));
    }
}

// Gated readout of the SCF update (H = 32 scalars, 32 gates, 32 vectors), one warp per atom. S124: without vectors
// (lmax 0, !has_v) both gates multiply zeros, so the scalar path runs alone: s0's gate half is neither computed (the
// GEMM writes the scalar half only) nor read, smid's gate half and vmid are neither written nor read, and ds0's gate
// half is not written (the backward GEMM reads the scalar half only). The sums are the same, minus exact zero terms.
struct RoConsts {
    float cs, cg;
};

__global__ LOUP_HIP_BOUNDS(128) void ro_fwd_kernel(int N, RoConsts rc, int has_v, const float* __restrict__ s0,
                              const float* __restrict__ v1, const float* __restrict__ Wm0, const float* __restrict__ bm,
                              const float* __restrict__ Wm1, const float* __restrict__ W2, const float* __restrict__ b2,
                              float* __restrict__ smid, float* __restrict__ vmid, float* __restrict__ out) {
    const int a = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), h = threadIdx.x & 31;
    if (a >= N) return;
    __shared__ float sh[4][4][32];  // per warp: a0 / a1 (3)
    float (*S)[32] = sh[threadIdx.x >> 5];
    const float x = s0[(int64_t)a * 64 + h];
    S[0][h] = rc.cs * silu_f(x);
    if (!has_v) {
        loup_sync32();
        float sm0 = bm[h];
        for (int k = 0; k < 32; ++k) sm0 = fmaf(S[0][k], Wm0[k * 64 + h], sm0);
        smid[(int64_t)a * 64 + h] = sm0;
        loup_sync32();
        S[0][h] = rc.cs * silu_f(sm0);
        loup_sync32();
        if (h < 10) {
            float o = b2[h];
            for (int k = 0; k < 32; ++k) o = fmaf(S[0][k], W2[k * 10 + h], o);
            out[(int64_t)a * 10 + h] = o;
        }
        return;
    }
    const float g = rc.cg * sig_f(s0[(int64_t)a * 64 + 32 + h]);
    for (int m = 0; m < 3; ++m) S[1 + m][h] = g * v1[((int64_t)a * 3 + m) * 32 + h];
    loup_sync32();
    float sm0 = bm[h], sm1 = bm[32 + h], vm[3] = {0.0f, 0.0f, 0.0f};
    for (int k = 0; k < 32; ++k) {
        sm0 = fmaf(S[0][k], Wm0[k * 64 + h], sm0);
        sm1 = fmaf(S[0][k], Wm0[k * 64 + 32 + h], sm1);
        for (int m = 0; m < 3; ++m) vm[m] = fmaf(S[1 + m][k], Wm1[k * 32 + h], vm[m]);
    }
    smid[(int64_t)a * 64 + h] = sm0;
    smid[(int64_t)a * 64 + 32 + h] = sm1;
    for (int m = 0; m < 3; ++m) vmid[((int64_t)a * 3 + m) * 32 + h] = vm[m];
    loup_sync32();
    const float b0 = rc.cs * silu_f(sm0), g2 = rc.cg * sig_f(sm1);
    S[0][h] = b0;
    for (int m = 0; m < 3; ++m) S[1 + m][h] = g2 * vm[m];
    loup_sync32();
    if (h < 10) {
        float o = b2[h];
        for (int k = 0; k < 32; ++k) {
            o = fmaf(S[0][k], W2[k * 10 + h], o);
            for (int m = 0; m < 3; ++m) o = fmaf(S[1 + m][k], W2[(32 + k * 3 + m) * 10 + h], o);
        }
        out[(int64_t)a * 10 + h] = o;
    }
}

// The weights come transposed (list 29 item 3, Update::ro_Wm0T / ro_Wm1T / ro_W2T): lane h reads consecutive floats
// instead of one cache line per lane (rows of 64 / 32 / 10 floats); the sums keep their order.
__global__ LOUP_HIP_BOUNDS(128) void ro_bwd_kernel(int N, RoConsts rc, int has_v, const float* __restrict__ s0,
                              const float* __restrict__ v1, const float* __restrict__ Wm0T,
                              const float* __restrict__ Wm1T, const float* __restrict__ W2T,
                              const float* __restrict__ smid, const float* __restrict__ vmid,
                              const float* __restrict__ dout, float* __restrict__ ds0, float* __restrict__ dv1) {
    const int a = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), h = threadIdx.x & 31;
    if (a >= N) return;
    __shared__ float sh[4][4][32];
    __shared__ float sdo[4][10];
    float (*S)[32] = sh[threadIdx.x >> 5];
    if (h < 10) sdo[threadIdx.x >> 5][h] = dout[(int64_t)a * 10 + h];
    loup_sync32();
    const float* d = sdo[threadIdx.x >> 5];
    if (!has_v) {  // S124: the scalar path alone (see ro_fwd_kernel)
        float db0 = 0.0f;
        for (int k = 0; k < 10; ++k) db0 = fmaf(d[k], W2T[k * 128 + h], db0);
        S[0][h] = db0 * rc.cs * dsilu_f(smid[(int64_t)a * 64 + h]);
        loup_sync32();
        float da0 = 0.0f;
        for (int o = 0; o < 32; ++o) da0 = fmaf(S[0][o], Wm0T[o * 32 + h], da0);
        ds0[(int64_t)a * 64 + h] = da0 * rc.cs * dsilu_f(s0[(int64_t)a * 64 + h]);
        return;
    }
    // gradient of the second gate outputs b0[h], b1[m][h]
    float db0 = 0.0f, db1[3] = {0.0f, 0.0f, 0.0f};
    for (int k = 0; k < 10; ++k) {
        db0 = fmaf(d[k], W2T[k * 128 + h], db0);
        for (int m = 0; m < 3; ++m) db1[m] = fmaf(d[k], W2T[k * 128 + 32 + m * 32 + h], db1[m]);
    }
    const float sm0 = smid[(int64_t)a * 64 + h], sm1 = smid[(int64_t)a * 64 + 32 + h];
    const float sg2 = sig_f(sm1), g2 = rc.cg * sg2;
    float vm[3], dgate2 = 0.0f;
    for (int m = 0; m < 3; ++m) {
        vm[m] = vmid[((int64_t)a * 3 + m) * 32 + h];
        dgate2 = fmaf(db1[m], vm[m], dgate2);
    }
    const float dsm0 = db0 * rc.cs * dsilu_f(sm0);
    const float dsm1 = dgate2 * rc.cg * sg2 * (1.0f - sg2);
    // through the mid linear: da0[k] = sum_o dsm[o] Wm0[k][o], da1[m][k] = sum_o dvm[m][o] Wm1[k][o]
    S[0][h] = dsm0;
    S[1][h] = dsm1;
    loup_sync32();
    float da0 = 0.0f;
    for (int o = 0; o < 32; ++o) da0 = fmaf(S[0][o], Wm0T[o * 32 + h], fmaf(S[1][o], Wm0T[(32 + o) * 32 + h], da0));
    loup_sync32();
    float dvm[3];
    for (int m = 0; m < 3; ++m) dvm[m] = db1[m] * g2;
    float da1[3];
    for (int m = 0; m < 3; ++m) {
        loup_sync32();
        S[0][h] = dvm[m];
        loup_sync32();
        float acc = 0.0f;
        for (int o = 0; o < 32; ++o) acc = fmaf(S[0][o], Wm1T[o * 32 + h], acc);
        da1[m] = acc;
    }
    // first gate
    const float x = s0[(int64_t)a * 64 + h], gt = s0[(int64_t)a * 64 + 32 + h];
    const float sg1 = sig_f(gt), g1 = rc.cg * sg1;
    float dg1 = 0.0f;
    for (int m = 0; m < 3; ++m) {
        dg1 = fmaf(da1[m], v1[((int64_t)a * 3 + m) * 32 + h], dg1);
        dv1[((int64_t)a * 3 + m) * 32 + h] = da1[m] * g1;
    }
    ds0[(int64_t)a * 64 + h] = da0 * rc.cs * dsilu_f(x);
    ds0[(int64_t)a * 64 + 32 + h] = dg1 * rc.cg * sg1 * (1.0f - sg1);
}

// T2: SO(3) Schur-compacted ro_W2 (1280 -> 192 floats, layout [6][32] lane-contiguous: rows 0..3 = scalar cols 0,4,8,9;
// rows 4..5 = m-tied dipole cols 1..3 and 5..7). All 32 lanes stay active via warp-shuffle reduction (zero 2nd SMEM sync).
__global__ LOUP_HIP_BOUNDS(128) void ro_fwd_schur_kernel(
    int N, RoConsts rc, int has_v, const float* __restrict__ s0, const float* __restrict__ v1,
    const float* __restrict__ Wm0, const float* __restrict__ bm, const float* __restrict__ Wm1,
    const float* __restrict__ W2s, const float* __restrict__ b2,
    float* __restrict__ smid, float* __restrict__ vmid, float* __restrict__ out) {
    const int a = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), h = threadIdx.x & 31;
    if (a >= N) return;
    __shared__ float sh[4][4][32];
    float (*S)[32] = sh[threadIdx.x >> 5];
    const float x = s0[(int64_t)a * 64 + h];
    S[0][h] = rc.cs * silu_f(x);
    if (!has_v) {
        loup_sync32();
        float sm0 = bm[h];
        for (int k = 0; k < 32; ++k) sm0 = fmaf(S[0][k], Wm0[k * 64 + h], sm0);
        smid[(int64_t)a * 64 + h] = sm0;
        const float b0 = rc.cs * silu_f(sm0);
        float o0 = b0 * W2s[0 * 32 + h], o4 = b0 * W2s[1 * 32 + h];
        float o8 = b0 * W2s[2 * 32 + h], o9 = b0 * W2s[3 * 32 + h];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            o0 += loup_shfl_xor32(o0, off); o4 += loup_shfl_xor32(o4, off);
            o8 += loup_shfl_xor32(o8, off); o9 += loup_shfl_xor32(o9, off);
        }
        if (h < 10) {
            float v = b2[h];
            if (h == 0) v += o0;
            else if (h == 4) v += o4;
            else if (h == 8) v += o8;
            else if (h == 9) v += o9;
            out[(int64_t)a * 10 + h] = v;
        }
        return;
    }
    const float g = rc.cg * sig_f(s0[(int64_t)a * 64 + 32 + h]);
    for (int m = 0; m < 3; ++m) S[1 + m][h] = g * v1[((int64_t)a * 3 + m) * 32 + h];
    loup_sync32();
    float sm0 = bm[h], sm1 = bm[32 + h], vm0 = 0.0f, vm1 = 0.0f, vm2 = 0.0f;
    for (int k = 0; k < 32; ++k) {
        const float s0k = S[0][k];
        sm0 = fmaf(s0k, Wm0[k * 64 + h], sm0);
        sm1 = fmaf(s0k, Wm0[k * 64 + 32 + h], sm1);
        const float w1 = Wm1[k * 32 + h];
        vm0 = fmaf(S[1][k], w1, vm0);
        vm1 = fmaf(S[2][k], w1, vm1);
        vm2 = fmaf(S[3][k], w1, vm2);
    }
    smid[(int64_t)a * 64 + h] = sm0;
    smid[(int64_t)a * 64 + 32 + h] = sm1;
    vmid[((int64_t)a * 3 + 0) * 32 + h] = vm0;
    vmid[((int64_t)a * 3 + 1) * 32 + h] = vm1;
    vmid[((int64_t)a * 3 + 2) * 32 + h] = vm2;
    const float b0 = rc.cs * silu_f(sm0), g2 = rc.cg * sig_f(sm1);
    const float b1_0 = g2 * vm0, b1_1 = g2 * vm1, b1_2 = g2 * vm2;
    const float w4 = W2s[4 * 32 + h], w5 = W2s[5 * 32 + h];
    float o0 = b0 * W2s[0 * 32 + h], o4 = b0 * W2s[1 * 32 + h];
    float o8 = b0 * W2s[2 * 32 + h], o9 = b0 * W2s[3 * 32 + h];
    float o1 = b1_0 * w4, o2 = b1_1 * w4, o3 = b1_2 * w4;
    float o5 = b1_0 * w5, o6 = b1_1 * w5, o7 = b1_2 * w5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        o0 += loup_shfl_xor32(o0, off); o1 += loup_shfl_xor32(o1, off);
        o2 += loup_shfl_xor32(o2, off); o3 += loup_shfl_xor32(o3, off);
        o4 += loup_shfl_xor32(o4, off); o5 += loup_shfl_xor32(o5, off);
        o6 += loup_shfl_xor32(o6, off); o7 += loup_shfl_xor32(o7, off);
        o8 += loup_shfl_xor32(o8, off); o9 += loup_shfl_xor32(o9, off);
    }
    if (h < 10) {
        float v = b2[h];
        switch (h) {
            case 0: v += o0; break; case 1: v += o1; break; case 2: v += o2; break; case 3: v += o3; break;
            case 4: v += o4; break; case 5: v += o5; break; case 6: v += o6; break; case 7: v += o7; break;
            case 8: v += o8; break; default: v += o9; break;
        }
        out[(int64_t)a * 10 + h] = v;
    }
}

__global__ LOUP_HIP_BOUNDS(128) void ro_bwd_schur_kernel(
    int N, RoConsts rc, int has_v, const float* __restrict__ s0, const float* __restrict__ v1,
    const float* __restrict__ Wm0T, const float* __restrict__ Wm1T, const float* __restrict__ W2s,
    const float* __restrict__ smid, const float* __restrict__ vmid, const float* __restrict__ dout,
    float* __restrict__ ds0, float* __restrict__ dv1) {
    const int a = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), h = threadIdx.x & 31;
    if (a >= N) return;
    __shared__ float sh[4][4][32];
    __shared__ float sdo[4][10];
    float (*S)[32] = sh[threadIdx.x >> 5];
    if (h < 10) sdo[threadIdx.x >> 5][h] = dout[(int64_t)a * 10 + h];
    loup_sync32();
    const float* d = sdo[threadIdx.x >> 5];
    const float db0 = fmaf(d[0], W2s[0 * 32 + h],
                      fmaf(d[4], W2s[1 * 32 + h],
                      fmaf(d[8], W2s[2 * 32 + h], d[9] * W2s[3 * 32 + h])));
    if (!has_v) {
        S[0][h] = db0 * rc.cs * dsilu_f(smid[(int64_t)a * 64 + h]);
        loup_sync32();
        float da0 = 0.0f;
        for (int o = 0; o < 32; ++o) da0 = fmaf(S[0][o], Wm0T[o * 32 + h], da0);
        ds0[(int64_t)a * 64 + h] = da0 * rc.cs * dsilu_f(s0[(int64_t)a * 64 + h]);
        return;
    }
    const float w4 = W2s[4 * 32 + h], w5 = W2s[5 * 32 + h];
    const float db1_0 = fmaf(d[1], w4, d[5] * w5);
    const float db1_1 = fmaf(d[2], w4, d[6] * w5);
    const float db1_2 = fmaf(d[3], w4, d[7] * w5);
    const float sm0 = smid[(int64_t)a * 64 + h], sm1 = smid[(int64_t)a * 64 + 32 + h];
    const float sg2 = sig_f(sm1), g2 = rc.cg * sg2;
    const float vm0 = vmid[((int64_t)a * 3 + 0) * 32 + h];
    const float vm1 = vmid[((int64_t)a * 3 + 1) * 32 + h];
    const float vm2 = vmid[((int64_t)a * 3 + 2) * 32 + h];
    const float dgate2 = fmaf(db1_0, vm0, fmaf(db1_1, vm1, db1_2 * vm2));
    S[0][h] = db0 * rc.cs * dsilu_f(sm0);
    S[1][h] = dgate2 * rc.cg * sg2 * (1.0f - sg2);
    loup_sync32();
    float da0 = 0.0f;
    for (int o = 0; o < 32; ++o) da0 = fmaf(S[0][o], Wm0T[o * 32 + h], fmaf(S[1][o], Wm0T[(32 + o) * 32 + h], da0));
    loup_sync32();
    const float dvm[3] = {db1_0 * g2, db1_1 * g2, db1_2 * g2};
    float da1[3];
    for (int m = 0; m < 3; ++m) {
        loup_sync32();
        S[0][h] = dvm[m];
        loup_sync32();
        float acc = 0.0f;
        for (int o = 0; o < 32; ++o) acc = fmaf(S[0][o], Wm1T[o * 32 + h], acc);
        da1[m] = acc;
    }
    const float x = s0[(int64_t)a * 64 + h], gt = s0[(int64_t)a * 64 + 32 + h];
    const float sg1 = sig_f(gt), g1 = rc.cg * sg1;
    float dg1 = 0.0f;
    for (int m = 0; m < 3; ++m) {
        dg1 = fmaf(da1[m], v1[((int64_t)a * 3 + m) * 32 + h], dg1);
        dv1[((int64_t)a * 3 + m) * 32 + h] = da1[m] * g1;
    }
    ds0[(int64_t)a * 64 + h] = da0 * rc.cs * dsilu_f(x);
    ds0[(int64_t)a * 64 + 32 + h] = dg1 * rc.cg * sg1 * (1.0f - sg1);
}

// Fukui readout tail (H = 16): fk = W2 . c silu(Wm . c silu(x) + bm) + b2; one warp per atom (lanes 0..15).
__global__ LOUP_HIP_BOUNDS(128) void fk_fwd_kernel(int N, float c, const float* __restrict__ x, const float* __restrict__ Wm,
                              const float* __restrict__ bm, const float* __restrict__ W2, const float* __restrict__ b2,
                              float* __restrict__ z2, float* __restrict__ fk) {
    const int a = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), h = threadIdx.x & 31;
    if (a >= N) return;
    __shared__ float sh[4][16];
    float* S = sh[threadIdx.x >> 5];
    if (h < 16) S[h] = c * silu_f(x[(int64_t)a * 16 + h]);
    loup_sync32();
    float z = 0.0f;
    if (h < 16) {
        z = bm[h];
        for (int k = 0; k < 16; ++k) z = fmaf(S[k], Wm[k * 16 + h], z);
        z2[(int64_t)a * 16 + h] = z;
    }
    loup_sync32();
    if (h < 16) S[h] = c * silu_f(z);
    loup_sync32();
    if (h < 2) {
        float o = b2[h];
        for (int k = 0; k < 16; ++k) o = fmaf(S[k], W2[k * 2 + h], o);
        fk[(int64_t)a * 2 + h] = o;
    }
}

__global__ LOUP_HIP_BOUNDS(128) void fk_bwd_kernel(int N, float c, const float* __restrict__ x, const float* __restrict__ Wm,
                              const float* __restrict__ W2, const float* __restrict__ z2,
                              const float* __restrict__ dfk, float* __restrict__ dx) {
    const int a = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), h = threadIdx.x & 31;
    if (a >= N) return;
    __shared__ float sh[4][16];
    float* S = sh[threadIdx.x >> 5];
    float dz = 0.0f;
    if (h < 16) {
        const float da2 = dfk[(int64_t)a * 2] * W2[h * 2] + dfk[(int64_t)a * 2 + 1] * W2[h * 2 + 1];
        dz = da2 * c * dsilu_f(z2[(int64_t)a * 16 + h]);
        S[h] = dz;
    }
    loup_sync32();
    if (h < 16) {
        float da1 = 0.0f;
        for (int o = 0; o < 16; ++o) da1 = fmaf(S[o], Wm[h * 16 + o], da1);
        dx[(int64_t)a * 16 + h] = da1 * c * dsilu_f(x[(int64_t)a * 16 + h]);
    }
}

// red[0..1] = sum_a q[a][0], q[a][4]; red[2..3] = sum_a fk[a][0..1] (fk_stride 2 or 10, offset given)
__global__ LOUP_HIP_BOUNDS(256) void fukui_sums_kernel(int N, const float* __restrict__ q, const float* __restrict__ fk, int fk_ld,
                                  double* __restrict__ red) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    double v[4] = {0, 0, 0, 0};
    if (a < N) {
        v[0] = q[a * 8];
        v[1] = q[a * 8 + 4];
        v[2] = fk[(int64_t)a * fk_ld];
        v[3] = fk[(int64_t)a * fk_ld + 1];
    }
    for (int k = 0; k < 4; ++k) {
        double x = v[k];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) x += loup_shfl_xor32(x, off);
        if ((threadIdx.x & 31) == 0) atomicAdd(red + k, x);
    }
}

// q_out = q_in with q[0] += fk_n0 (T0 - Sq0), q[4] += fk_n1 (T1 - Sq1); fk_n = fk / Sf (Sf = 1 if 0). The targets
// T0 = (Q + M - 1) / 2 and T1 = (Q - M + 1) / 2 (total charge Q, spin multiplicity M) are in red[ch] already: the
// forward presets red[ch] = -T before fukui_sums_kernel adds Sq, so 0 - red[ch] is T - Sq.
__global__ void fukui_apply_kernel(int N, const float* __restrict__ q, const float* __restrict__ fk, int fk_ld,
                                   const double* __restrict__ red, float* __restrict__ qo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * 8) return;
    const int a = i / 8, m = i % 8;
    float v = q[i];
    if (m == 0 || m == 4) {
        const int ch = m / 4;
        const double sf = red[2 + ch] == 0.0 ? 1.0 : red[2 + ch];
        v += (float)((double)fk[(int64_t)a * fk_ld + ch] / sf * (0.0 - red[ch]));
    }
    qo[i] = v;
}

// G = dq_out: red[4+ch] = sum_a G[a][4ch] fk[a][ch] (for the backward)
__global__ LOUP_HIP_BOUNDS(256) void fukui_bwd_sums_kernel(int N, const float* __restrict__ G, const float* __restrict__ fk, int fk_ld,
                                      double* __restrict__ red) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    double v[2] = {0, 0};
    if (a < N) {
        v[0] = (double)G[a * 8] * fk[(int64_t)a * fk_ld];
        v[1] = (double)G[a * 8 + 4] * fk[(int64_t)a * fk_ld + 1];
    }
    for (int k = 0; k < 2; ++k) {
        double x = v[k];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) x += loup_shfl_xor32(x, off);
        if ((threadIdx.x & 31) == 0) atomicAdd(red + 4 + k, x);
    }
}

// dq_in = G - (sum_b G_b fk_n,b) on the monopoles; dfk (into dfk[a][ch], stride fk_ld) from fk_n = fk / Sf
__global__ void fukui_bwd_kernel(int N, const float* __restrict__ G, const float* __restrict__ fk, int fk_ld,
                                 const double* __restrict__ red, float* __restrict__ dq, float* __restrict__ dfk) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * 8) return;
    const int a = i / 8, m = i % 8;
    float v = G[i];
    if (m == 0 || m == 4) {
        const int ch = m / 4;
        const bool zero = red[2 + ch] == 0.0;
        const double sf = zero ? 1.0 : red[2 + ch];
        const double T = red[4 + ch] / sf;  // sum_b G_b fk_n,b
        v = (float)(v - T);
        const double cq = 0.0 - red[ch];  // T - Sq (red[ch] = Sq - T)
        // dfk_n[a] = G[a] cq ; dfk[a] = dfk_n[a] / sf - (sum_b dfk_n[b] fk[b]) / sf^2 (no second term when sf == 0)
        double d = (double)G[i] * cq / sf;
        if (!zero) d -= cq * red[4 + ch] / (sf * sf);
        dfk[(int64_t)a * fk_ld + ch] = (float)d;
    }
    dq[i] = v;
}

__global__ void axpy_kernel(int64_t n, float a, const float* __restrict__ x, float* __restrict__ y) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

__global__ LOUP_HIP_BOUNDS(256) void sum_rows_kernel(int N, const float* __restrict__ e, double* __restrict__ energy) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    double v = a < N ? (double)e[a] : 0.0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += loup_shfl_xor32(v, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(energy, v);
}

__global__ void fill_kernel(int64_t n, float v, float* __restrict__ x) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}

// y[a][0..7] += x[a][0..7] (row strides ldx, ldy)
__global__ void add8_kernel(int N, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int assign) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * 8) return;
    const int64_t dst = (int64_t)(i / 8) * ldy + i % 8;
    const float v = x[(int64_t)(i / 8) * ldx + i % 8];
    if (assign) y[dst] = v;
    else y[dst] += v;
}

// y[a][0..7] = b[a][0..7] + x[a][0..7] (x row stride ldx; b, y [N, 8]): a copy of b and an add8_kernel in one launch,
// with the same float sum.
__global__ void add8_to_kernel(int N, const float* __restrict__ x, int ldx, const float* __restrict__ b,
                               float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * 8) return;
    y[i] = b[i] + x[(int64_t)(i / 8) * ldx + i % 8];
}

// dq[a][ch*4 + m] += g[a][m] for both spin channels (g has row stride 8, its first 4 columns used)
// ERSTREAM_IDEAS.md item 3: dq2[:, 0:4] += seed (the Born passes)
__global__ void charge_seed_kernel(int N, const float* __restrict__ seed, float* __restrict__ dq2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * 4) return;
    dq2[(i / 4) * 8 + i % 4] += seed[i];
}

__global__ void spin_grad_kernel(int N, const float* __restrict__ g, float* __restrict__ dq) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * 4) return;
    const int a = i / 4, m = i % 4;
    const float v = g[a * 8 + m];
    dq[a * 8 + m] += v;
    dq[a * 8 + 4 + m] += v;
}

inline unsigned blocks_for(int64_t n, int b = 256) { return (unsigned)((n + b - 1) / b); }

// k chunks for the per-atom k passes: enough blocks for ~4 per SM (at most k_splits_max(N) chunks), chunks a
// multiple of 64 (both tiles). LOUP_POLAR_KSPLIT=b (list 29 item 1, tests) aims at b blocks per SM instead.
inline int k_splits_max(int N) {
    static int sms = [] { int d = 0, s = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d); return s > 0 ? s : 1; }();
    static int per_sm = [] { const char* e = std::getenv("LOUP_POLAR_KSPLIT"); const int v = e ? std::atoi(e) : 4; return v > 0 ? v : 4; }();
    const int atom_blocks = (int)blocks_for(N, 128);
    return (per_sm * sms + atom_blocks - 1) / atom_blocks;
}
inline int k_chunk(int N, int K) {
    int ks = k_splits_max(N);
    const int max_ks = (K + 63) / 64;
    if (ks > max_ks) ks = max_ks;
    if (ks < 1) ks = 1;
    return ((K + ks - 1) / ks + 63) / 64 * 64;
}

// out[j][col0 + s C + n] = sum_c W[j][col0 + s C + c] D[n][c] in double, for every C-wide segment s of the column range
// [col0, col0 + ncols): a linear map W followed by the C x C map D^T, composed once at load (PolarLR::load).
__global__ void polar_gather_rows_kernel(int N, int C, const int* __restrict__ sp, const float* __restrict__ table,
                                         float* __restrict__ out) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)N * C) return;
    const int a = (int)(idx / C), c = (int)(idx % C);
    out[idx] = table[(int64_t)sp[a] * C + c];
}

__global__ void fold_dotT_kernel(int rows, int ld, int col0, int ncols, int C, const float* __restrict__ W,
                                 const float* __restrict__ D, float* __restrict__ out) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)rows * ncols) return;
    const int j = (int)(idx / ncols), q = (int)(idx % ncols), s = q / C, n = q % C;
    const float* w = W + (size_t)j * ld + col0 + (size_t)s * C;
    const float* d = D + (size_t)n * C;
    double acc = 0.0;
    for (int c = 0; c < C; ++c) acc = fma((double)w[c], (double)d[c], acc);
    out[(size_t)j * ld + col0 + q] = (float)acc;
}

struct DevTmp {  // load-time scratch, freed on scope exit (also when a check throws)
    void* p = nullptr;
    ~DevTmp() { if (p) cudaFree(p); }
};

}  // namespace

// ------------------------------------------------------------------------------------------------------------ impl
struct PolarLR::Impl {
    struct Mlp {
        int n = 0;
        std::vector<int> in, out;
        std::vector<float*> W, b, g, be;
    };
    // The SCF's Z = (pot Wpot + q Wq + fm Wnf) dot^T and the electron energy's Zq = (q Wq + bq) dotq^T (Zv alike) are
    // linear in their inputs. With `fold` (sm_120 and compute capability 8.0, the GPUs it was measured on;
    // LOUP_POLAR_FOLD=0 disables it, =1 forces it elsewhere) the weights are stored composed with dot^T (`_dot`,
    // fold_dotT_kernel): one C x C product per SCF step and l in each direction instead of two, and none for the
    // electron energy. Likewise the update MLP's last layer (affine, no activation) feeds only P_l = nl tpo_l^T: with
    // `fold` it is composed with tpo_l (`tpo_W`, `tpo_b`, S115), so P_l comes from the last hidden layer (H columns)
    // and nl is never formed. Otherwise the unfolded weights and products.
    bool fold = false;
    // S118: lmax 0, and the weights' structural zeros certified at load (PolarLR::load): only the monopoles
    // q[ch * 4] are nonzero, and only the raw features ch * 8 + {0, 4} (the two widths' potentials) reach a nonzero
    // weight. The k-space passes then run on 2 + 2 + 1 + 4 + 4 channels instead of 8 + 8 + 4 + 16 + 16 (POLAR-1-S).
    bool mono = false;
    struct Update {
        float *Wpot = nullptr, *Wq = nullptr, *Wnf[3] = {}, *dot[3] = {};              // unfolded
        float *Wpot_dot = nullptr, *Wq_dot = nullptr, *Wnf_dot[3] = {};                // folded
        bool zpot[3] = {}, zq[3] = {};  // S123: block l of Wpot / Wq exactly zero (certified at load)
        // P_l for l <= 1 (the readout reads nw_0 and nw_1 only): tpo_l unfolded; folded, tpo_W_l = W tpo_l^T [H, C]
        // and tpo_b_l = b tpo_l^T [C] from the MLP's last layer (W, b)
        bool tpo_fold = false;
        bool emb_fold = false;
        bool schur_ok = false;
        float *tpo[2] = {}, *tpo_W[2] = {}, *tpo_b[2] = {}, *emb = nullptr;
        float *mlp_b0_sp = nullptr;  // [S, H0] species-folded bias: mlp_b0 + src_emb[sp] @ mlp_W0[C:2C, :]
        float *schur_w = nullptr;    // [(lmax>=1 ? 12 : 6), C] packed Schur Wpot/Wq vectors
        SchurMap schur_map{};
        Mlp mlp;
        float *ro_W1[2] = {}, *ro_Wm0 = nullptr, *ro_bm = nullptr, *ro_Wm1 = nullptr, *ro_W2 = nullptr,
              *ro_b2 = nullptr;
        // ro_bwd_kernel's lane-contiguous copies (list 29 item 3): Wm0T [64][32], Wm1T [32][32], W2T [10][128]
        float *ro_Wm0T = nullptr, *ro_Wm1T = nullptr, *ro_W2T = nullptr;
        float *ro_W2_schur = nullptr;  // T2: [6][32] packed Schur ro_W2 (192 floats vs 1280)
        bool ro_schur_ok = false;
        float *u_W1T = nullptr, *u_W2T = nullptr;
        bool u_mlp_fused_ok = false;   // DA-S3 Part A: H=64, n=4, tpo_fold
        RoConsts rc{1.0f, 1.0f};
    };
    struct Step {  // saved forward state of one SCF step
        double* SFq = nullptr;  // the step's charge structure factors (cos [K_cap][8], sin [K_cap][8])
        float *qin = nullptr, *pot = nullptr, *AB = nullptr, *mixed[3] = {}, *Z[3] = {}, *x0 = nullptr, *P[2] = {},
              *nw[2] = {}, *s0 = nullptr, *v1 = nullptr, *smid = nullptr, *vmid = nullptr, *out = nullptr,
              *qnew = nullptr, *gmixed_stat = nullptr;
        std::vector<float*> z, act;  // MLP pre-activations and activations
        float* stat = nullptr;
    };

    std::vector<void*> w_, s_;
    int S = 0, L = 0, C = 0, lmax = 0, rows = 0, n_rec = 0, add_le = 0;
    int off[3] = {0, 0, 0};
    std::vector<float*> src;
    // S123 extension: src_zero[t][l], layer t's degree-l source block exactly zero (certified at load and on a hidden
    // fold; not with LOUP_POLAR_ZBLK=0): its source GEMMs are skipped (POLAR-1-L's l = 2 blocks)
    std::vector<std::vector<char>> src_zero;
    const float* fm0_bias = nullptr;   // [S, C] species bias on fm[0] from l = 0 hidden fold (caller-owned)
    const float* qsrc_bias = nullptr;  // [S, 8] species bias on qsrc from l = 0 hidden fold (caller-owned)
    bool zblk = true;
    struct H2RowW {
        void* B = nullptr;    float* pB = nullptr;
        void* BT = nullptr;   float* pBT = nullptr;
        int rows = 0, cols = 0;
    };
    bool h2_row = false;
    int h2_min_m = 128;
    std::unordered_map<const float*, H2RowW> h2_map;
    int8_t* h2_eA_buf = nullptr;
    size_t h2_eA_cap = 0;
    void add_h2(const float* W, int rows_w, int cols_w) {
        if (!h2_row || !W || rows_w < 32 || cols_w < 32 || rows_w % 16 != 0 || cols_w % 16 != 0) return;
        if (h2_map.count(W)) return;
        H2RowW hw; hw.rows = rows_w; hw.cols = cols_w;
        CUDA_CHECK_THROW(cudaMalloc(&hw.B, 2 * hgemm2_pad_elems(cols_w, rows_w) * 2));
        CUDA_CHECK_THROW(cudaMalloc(&hw.pB, (size_t)cols_w * sizeof(float)));
        hgemm2_pack_b_col(cols_w, rows_w, W, true, hw.B, hw.pB, nullptr);
        w_.push_back(hw.B); w_.push_back(hw.pB);
        CUDA_CHECK_THROW(cudaMalloc(&hw.BT, 2 * hgemm2_pad_elems(rows_w, cols_w) * 2));
        CUDA_CHECK_THROW(cudaMalloc(&hw.pBT, (size_t)rows_w * sizeof(float)));
        hgemm2_pack_b_col(rows_w, cols_w, W, false, hw.BT, hw.pBT, nullptr);
        w_.push_back(hw.BT); w_.push_back(hw.pBT);
        h2_map[W] = hw;
    }
    // List 29 item 4 (LOUP_POLAR_WBLK=0 turns it off, tests / A/B): the [rows, R] pot / q weights (Wpot, Wq, le_Wq,
    // le_Wv, folded or not) also as block-major copies, degree l's [rows, (2l + 1) C] block contiguous at rows off[l],
    // so the degree-l GEMMs have the natural strides and go through the GEMM autotune instead of cuBLAS's legacy path.
    bool wblk = true;
    std::vector<std::pair<const float*, float*>> wblk_of;
    void add_blocks(const float* W, int rw) {
        if (!wblk || !W) return;
        float* out = nullptr;
        CUDA_CHECK_THROW(cudaMalloc(&out, (size_t)rw * rows * sizeof(float)));
        w_.push_back(out);
        for (int l = 0; l <= lmax; ++l) {
            const size_t w = (size_t)(2 * l + 1) * C * sizeof(float);
            CUDA_CHECK_THROW(cudaMemcpy2D(out + (size_t)rw * off[l], w, W + off[l], (size_t)rows * sizeof(float), w, rw,
                                          cudaMemcpyDeviceToDevice));
        }
        wblk_of.emplace_back(W, out);
    }
    struct WRef {
        const float* p;
        int ld;
    };
    // degree l's block of a [rw, R] weight: the contiguous copy, else the strided block
    WRef wref(const float* W, int rw, int l) const {
        for (const auto& e : wblk_of)
            if (e.first == W) return {e.second + (size_t)rw * off[l], (2 * l + 1) * C};
        return {W + off[l], rows};
    }
    std::vector<std::vector<const float*>> mix;  // a hidden fold's composed mixer belongs to the generic layer
    float *fk_W1 = nullptr, *fk_Wm = nullptr, *fk_bm = nullptr, *fk_W2 = nullptr, *fk_b2 = nullptr;
    float fk_act = 1.0f;
    std::vector<Update> upd;
    float *le_Wq = nullptr, *le_bq = nullptr, *le_Wv = nullptr, *le_bv = nullptr, *le_dotq[3] = {}, *le_dotv[3] = {};
    float *le_Wq_dot = nullptr, *le_bq_dot = nullptr, *le_Wv_dot = nullptr, *le_bv_dot = nullptr;
    // S123: the highest l whose le_Wq / le_Wv block is nonzero (certified at load); the blocks above give Zq_l = 0
    // (Zv_l = 0): their GEMMs, inv terms and reverse are skipped
    int le_lq = 0, le_lv = 0;
    // A1+S4 quad-collapse controls & packed buffers
    bool quad_emb_fold = true, quad_schur = true, quad_wnf_fwd = true, quad_wnf_bwd = false, quad_ro_fuse = true;
    bool all_schur_scf = false, le_schur_ok = false, wnf_fwd_ready = false, wnf_bwd_ready = false;
    // Wave 2 exact controls & buffers (T1, T2, GA-S1, DA-S3, R1)
    bool opt_ro_schur = true, opt_src_schur_fwd = true, opt_src_schur_bwd = true;
    int opt_gas1 = 1;             // 0: off, 1: chunked float4 GA-S1 + fused eA_ga_p
    bool opt_gas1_h2 = true, opt_u_mlp_fused = true, opt_le_mlp_fused = true, opt_r1 = true;
    int opt_gas1_nc = 2048;
    bool ga_s1_ready = false, ga_s1_active = false, le_mlp_fused_ok = false;
    std::vector<float*> ga_M;     // [L] each [6, C, H_le] FP64-composed GA-S1 matrices
    float* ga_p = nullptr;        // [Nc_le, 6*C] L2-resident chunk buffer
    int8_t* ga_eA = nullptr;      // [Nc_le] fused hgemm2 row exponents for ga_p
    float *le_W1T = nullptr, *le_W2T = nullptr;  // pre-transposed [128, 128] for LDS.128 le_mlp_fused_ad
    float* fk_W1T = nullptr;      // [16, C] transposed fk_W1 for coalesced src+fk merged bwd
    std::vector<std::vector<float*>> src_schur;    // [L][2] each [2, C] packed Schur src_t (l=0, l=1)
    std::vector<std::vector<char>> src_schur_ok;   // [L][2]
    bool all_src_schur_ok = false;
    float *le_schur_w = nullptr;  // [14, C] packed LE Schur vectors + le_bv_dot + le_bq_dot
    SchurMap le_schur_map{};
    float *Wnf_cat[3] = {};       // [C, n_rec * C] concatenated [u0.Wnf_dot[l] | ... | u_{n_rec-1}.Wnf_dot[l]]
    float *Znf_cat[3] = {};       // [N * (2l+1), n_rec * C] batched Z_nf (and in-place dZ_cat when wnf_bwd)
    Mlp le_mlp;
    FeatConsts fc{};
    double sigma_d = 0, sigma_f[2] = {}, kcut = 0, FC = 0, cl_d[2] = {}, cl_f[2][2] = {}, p0d = 0, p1d = 0,
           p0f[2] = {}, p1f[2] = {};
    BasisConsts bc{};
    // cell
    double cell[9] = {}, vol = 0;
    bool have_cell = false;
    int K = 0, K_cap = 0;
    float* kinfo = nullptr;
    // After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 5-6: the k-space on an FP64 SPME mesh
    // (ERSTREAM_IDEAS.md item 1). Built for LOUP_POLAR_KSPACE=mesh and auto (the default), read at load; the direct k
    // sum stays the reference. LOUP_POLAR_MESH_SPACING (A, default 0.7), LOUP_POLAR_PME_ORDER (4/6/8/10, default 8),
    // LOUP_POLAR_MESH_FP32 (1: a float grid and R2C / C2R transforms; default on 12.0 / 8.9 / 8.6).
    std::unique_ptr<PolarMesh> mesh;
    // After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 5-6: the mesh path this choice can take; the
    // choice itself is LoupMD's (ERSTREAM_IDEAS.md item 1, owner's request, 30 November 2026). LOUP_POLAR_KSPACE=auto
    // (the default) times the k-space features on both paths at the system's size in its first uncaptured pass (and
    // again when the atom or k-vector count changes) and keeps the faster; direct and mesh force one. ks_mode 0 auto,
    // 1 direct, 2 mesh; use_mesh the path in use; tuned_N / tuned_K the sizes it was timed at
    int ks_mode = 0;
    bool use_mesh = false;
    int tuned_N = -1, tuned_K = -1;
    double* minv = nullptr;
    unsigned* fracu = nullptr;
    // system
    int N = 0;
    float *qsrc = nullptr, *fm[3] = {}, *dfm[3] = {}, *fx1 = nullptr, *fz2 = nullptr,
          *fk = nullptr, *q0 = nullptr, *f16 = nullptr, *g16 = nullptr, *dq = nullptr, *dq2 = nullptr,
          *dq0 = nullptr, *dpot = nullptr, *dfk = nullptr, *dfx = nullptr, *qt = nullptr, *qfin = nullptr;
    // the mesh's kept field derivatives, PolarMesh::kDerivPerAtom doubles per atom and SCF step (features ->
    // features_bwd of the same step)
    double* mderiv = nullptr;
    const float* charge_seed = nullptr;  // ERSTREAM_IDEAS.md item 3: the Born passes' adjoint of qt (set_charge_seed)
    // Inhomogeneous external electrostatic field (Batatia et al. 2026, arXiv:2602.19411; graph_longrange 0.4.4)
    double ext_c0[2] = {}, ext_c1[2] = {};
    bool ext_active = false, ext_has_hess = false;
    int ext_cap = 0;
    float *d_ext_f_raw = nullptr, *d_ext_seed = nullptr;
    double *d_ext_phi = nullptr, *d_ext_grad = nullptr, *d_ext_hess = nullptr;
    double *d_ext_g = nullptr, *d_ext_dphi = nullptr, *d_ext_dgrad = nullptr;
    std::vector<float> h_ext_f_raw, h_ext_seed;
    void free_ext() {
        auto freep = [](auto*& q) { if (q) { cudaFree(q); q = nullptr; } };
        freep(d_ext_f_raw); freep(d_ext_seed);
        freep(d_ext_phi); freep(d_ext_grad); freep(d_ext_hess);
        freep(d_ext_g); freep(d_ext_dphi); freep(d_ext_dgrad);
        ext_cap = 0;
        ext_active = false;
        ext_has_hess = false;
    }
    double *SC = nullptr, *SS = nullptr;  // per k structure factors
    float* dk = nullptr;                  // per k backward coefficients
    double* red = nullptr;                              // fukui reductions, 8 per use
    double* red0 = nullptr;                             // their start values (-target in slots 0, 1), if not neutral
    double q_target[2] = {0.0, 0.0};                    // per spin channel: (Q + M - 1) / 2, (Q - M + 1) / 2
    double* kpart = nullptr;  // k-split partial sums: [k_splits_max(N)][N][16] (feat_pass) or [..][N][11]
    std::vector<Step> steps;
    // local electron energy state
    float *qin_le = nullptr, *qu[3] = {}, *vu[3] = {}, *Zq[3] = {}, *Zv[3] = {}, *lex0 = nullptr, *le_e = nullptr;
    std::vector<float*> le_z, le_act;
    float* le_stat = nullptr;
    // backward scratch
    float *gA = nullptr, *gB = nullptr, *dmix[3] = {}, *dZ[3] = {}, *dP = nullptr, *dnl = nullptr, *dx0 = nullptr,
          *dnw[3] = {}, *ds0 = nullptr, *dv1 = nullptr, *dout = nullptr, *mlp_d1 = nullptr, *mlp_d2 = nullptr;
    int max_mlp_w = 0;
    void* bwd_zero_slab = nullptr;
    size_t bwd_zero_bytes = 0;

    float* up(const std::vector<float>& v) {
        float* d = nullptr;
        CUDA_CHECK_THROW(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(float)));
        if (!v.empty()) CUDA_CHECK_THROW(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        w_.push_back(d);
        return d;
    }
    size_t sys_bytes = 0;  // the per-system buffers of sys() (PolarLR::system_bytes)
    // tiled-modes list 2 item 1: the per-row buffers of one chunk of rows (rsys), rows_c rows (N: one chunk);
    // chunk_req: the rows set_chunk asked for (0: the whole system at once)
    size_t rows_bytes = 0;
    int rows_c = 0, chunk_req = 0;
    float* rsys(size_t n) {
        float* d = sys(n);
        sys_bytes -= std::max<size_t>(n, 1) * sizeof(float);
        rows_bytes += std::max<size_t>(n, 1) * sizeof(float);
        return d;
    }
    float* sys(size_t n) {
        float* d = nullptr;
        CUDA_CHECK_THROW(device_malloc(&d, std::max<size_t>(n, 1) * sizeof(float)));
        sys_bytes += std::max<size_t>(n, 1) * sizeof(float);
        s_.push_back(d);
        return d;
    }
    // the degree-l block of a source [R, 8] (blk: its first row, off[l]) exactly zero; never without zblk
    bool src_block_zero(const float* blk, int l) const {
        if (!zblk) return false;
        const size_t n = (size_t)(2 * l + 1) * C * 8;
        for (size_t i = 0; i < n; ++i)
            if (blk[i] != 0.0f) return false;
        return true;
    }
    // T1: certify exact SO(3) Schur sparsity & m-tying on a degree-l src_t block (l=0: cols 0,4; l=1: m-tied cols 1..3,5..7).
    bool certify_src_schur_block(int t, int l, const float* block) {
        if (l > 1) return false;
        if (src_zero[t][l]) {
            src_schur_ok[t][l] = 1;
            src_schur[t][l] = nullptr;
            return true;
        }
        std::vector<float> packed((size_t)2 * C, 0.0f);
        if (l == 0) {
            for (int c = 0; c < C; ++c) {
                for (int k = 0; k < 8; ++k) {
                    const float v = block[(size_t)c * 8 + k];
                    if (k == 0) packed[c] = v;
                    else if (k == 4) packed[C + c] = v;
                    else if (v != 0.0f) { src_schur_ok[t][l] = 0; return false; }
                }
            }
        } else {
            float max_abs = 0.0f;
            for (size_t i = 0; i < (size_t)3 * C * 8; ++i) max_abs = std::max(max_abs, std::fabs(block[i]));
            const float tol = 1e-6f * max_abs;
            for (int m = 0; m < 3; ++m) {
                for (int c = 0; c < C; ++c) {
                    for (int k = 0; k < 8; ++k) {
                        const float v = block[((size_t)m * C + c) * 8 + k];
                        if (k == 1 + m) {
                            if (m == 0) packed[c] = v;
                            else if (std::fabs(v - packed[c]) > tol) { src_schur_ok[t][l] = 0; return false; }
                        } else if (k == 5 + m) {
                            if (m == 0) packed[C + c] = v;
                            else if (std::fabs(v - packed[C + c]) > tol) { src_schur_ok[t][l] = 0; return false; }
                        } else if (v != 0.0f) {
                            src_schur_ok[t][l] = 0;
                            return false;
                        }
                    }
                }
            }
        }
        if (!src_schur[t][l]) {
            src_schur[t][l] = up(packed);
        } else {
            CUDA_CHECK_THROW(cudaMemcpy(src_schur[t][l], packed.data(), packed.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));
        }
        src_schur_ok[t][l] = 1;
        return true;
    }
    void refresh_all_src_schur() {
        bool ok = (L <= 4);
        for (int t = 0; t < L && ok; ++t)
            for (int l = 0; l <= std::min(lmax, 1); ++l)
                if (!src_schur_ok[t][l]) ok = false;
        // Also require l=2 src blocks to be zero (if lmax==2) for single-kernel fwd
        for (int t = 0; t < L && ok; ++t)
            for (int l = 2; l <= lmax; ++l)
                if (!src_zero[t][l]) ok = false;
        all_src_schur_ok = ok;
    }
    // T2: certify exact SO(3) Schur sparsity & m-tying on ro_W2 [128, 10] -> [6][32].
    static bool certify_ro_w2_schur(const std::vector<float>& w2, std::vector<float>& packed) {
        if (w2.size() != 1280) return false;
        packed.assign(6 * 32, 0.0f);
        float max_abs = 0.0f;
        for (float v : w2) max_abs = std::max(max_abs, std::fabs(v));
        const float tol = 1e-6f * max_abs;
        const int scols[4] = {0, 4, 8, 9};
        for (int k = 0; k < 32; ++k) {
            for (int j = 0; j < 10; ++j) {
                const float v = w2[(size_t)k * 10 + j];
                int si = -1;
                for (int q = 0; q < 4; ++q) if (scols[q] == j) si = q;
                if (si >= 0) packed[(size_t)si * 32 + k] = v;
                else if (v != 0.0f) return false;
            }
            for (int m = 0; m < 3; ++m) {
                for (int j = 0; j < 10; ++j) {
                    const float v = w2[(size_t)(32 + k * 3 + m) * 10 + j];
                    if (j == 1 + m) {
                        if (m == 0) packed[4 * 32 + k] = v;
                        else if (std::fabs(v - packed[4 * 32 + k]) > tol) return false;
                    } else if (j == 5 + m) {
                        if (m == 0) packed[5 * 32 + k] = v;
                        else if (std::fabs(v - packed[5 * 32 + k]) > tol) return false;
                    } else if (v != 0.0f) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
    // W [rows, ld] uploaded with each block's columns [col0, col0 + ncols) composed with its D^T (fold_dotT_kernel).
    struct FoldBlock {
        int col0, ncols;
        const std::vector<float>* D;
    };
    float* up_fold(const std::vector<float>& W, int rows, int ld, const std::vector<FoldBlock>& blocks) {
        float* out = up(W);  // every column is overwritten: the blocks cover [0, ld)
        DevTmp dW, dD;
        CUDA_CHECK_THROW(cudaMalloc(&dW.p, W.size() * sizeof(float)));
        CUDA_CHECK_THROW(cudaMemcpy(dW.p, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK_THROW(cudaMalloc(&dD.p, (size_t)C * C * sizeof(float)));
        int covered = 0;
        for (const FoldBlock& fb : blocks) {
            if (fb.D->size() != (size_t)C * C) throw std::runtime_error("polar bundle: dot shape");
            CUDA_CHECK_THROW(cudaMemcpy(dD.p, fb.D->data(), (size_t)C * C * sizeof(float), cudaMemcpyHostToDevice));
            const int64_t n = (int64_t)rows * fb.ncols;
            fold_dotT_kernel<<<(unsigned)((n + 255) / 256), 256>>>(rows, ld, fb.col0, fb.ncols, C,
                                                                   static_cast<const float*>(dW.p),
                                                                   static_cast<const float*>(dD.p), out);
            CUDA_CHECK_THROW(cudaGetLastError());
            CUDA_CHECK_THROW(cudaDeviceSynchronize());  // dD is reused by the next block
            covered += fb.ncols;
        }
        if (covered != ld) throw std::runtime_error("polar: fold blocks do not cover the weight");
        return out;
    }
    void load_mlp(const Bundle& b, const std::string& p, int n, Mlp& m) {
        m.n = n;
        for (int k = 0; k < n; ++k) {
            const BundleEntry& e = b.entry(p + "W" + std::to_string(k));
            if (e.dims.size() != 2) throw std::runtime_error("polar bundle: bad MLP weight");
            const int in = (int)e.dims[0], out = (int)e.dims[1];
            m.in.push_back(in);
            m.out.push_back(out);
            m.W.push_back(up(b.f32(p + "W" + std::to_string(k), {in, out})));
            add_h2(m.W.back(), in, out);
            m.b.push_back(up(b.f32(p + "b" + std::to_string(k), {out})));
            if (k < n - 1) {
                m.g.push_back(up(b.f32(p + "g" + std::to_string(k), {out})));
                m.be.push_back(up(b.f32(p + "beta" + std::to_string(k), {out})));
                if (out > 256) throw std::runtime_error("polar bundle: LayerNorm width above 256");
            }
            max_mlp_w = std::max(max_mlp_w, std::max(in, out));
        }
    }
    // Certify exact SO(3) Schur-Lemma sparsity & m-tied l=1 block structure on folded [16, R] Wpot_dot and [8, R] Wq_dot.
    bool extract_schur_pair(const std::vector<float>& Wp, const std::vector<float>& Wq,
                            SchurMap& map, std::vector<float>& packed) const {
        const int R = rows;
        int pot_m0[4] = {}, nm_p = 0;
        for (int ch = 0; ch < 2; ++ch)
            for (int j = 0; j < 8; ++j)
                if (fc.perm[j] % 4 == 0) {
                    if (nm_p >= 4) return false;
                    pot_m0[nm_p++] = ch * 8 + j;
                }
        if (nm_p != 4) return false;
        const int q_m0[2] = {0, 4};
        for (int k = 0; k < 4; ++k) map.pot_m0[k] = pot_m0[k];
        for (int k = 0; k < 2; ++k) map.q_m0[k] = q_m0[k];

        auto is_in = [](int r, const int* arr, int len) {
            for (int i = 0; i < len; ++i)
                if (arr[i] == r) return true;
            return false;
        };
        auto check_l0 = [&](const std::vector<float>& W, int nrows, const int* mrows, int nm, int dst_row0) -> bool {
            for (int r = 0; r < nrows; ++r) {
                if (is_in(r, mrows, nm)) continue;
                for (int c = 0; c < C; ++c)
                    if (W[(size_t)r * R + c] != 0.0f) return false;
            }
            for (int k = 0; k < nm; ++k) {
                const float* src_r = W.data() + (size_t)mrows[k] * R;
                float* dst_r = packed.data() + (size_t)(dst_row0 + k) * C;
                std::memcpy(dst_r, src_r, (size_t)C * sizeof(float));
            }
            return true;
        };

        const int n_rows_out = lmax >= 1 ? 12 : 6;
        packed.assign((size_t)n_rows_out * C, 0.0f);
        if (!check_l0(Wp, 16, pot_m0, 4, 0)) return false;
        if (!check_l0(Wq, 8, q_m0, 2, 4)) return false;

        if (lmax >= 1) {
            auto check_l1 = [&](const std::vector<float>& W, int nrows, const int* mrows, int nm,
                                const int groups[][3], int ng, int out_d1[][3], int dst_row0) -> bool {
                for (int k = 0; k < nm; ++k) {
                    const float* rptr = W.data() + (size_t)mrows[k] * R + C;
                    for (int q = 0; q < 3 * C; ++q)
                        if (rptr[q] != 0.0f) return false;
                }
                for (int g = 0; g < ng; ++g) {
                    float blk_max = 0.0f;
                    double nrm[3][3] = {};
                    for (int k = 0; k < 3; ++k) {
                        const float* rptr = W.data() + (size_t)groups[g][k] * R + C;
                        for (int m = 0; m < 3; ++m) {
                            double s2 = 0.0;
                            for (int c = 0; c < C; ++c) {
                                const float v = rptr[(size_t)m * C + c];
                                blk_max = std::max(blk_max, std::fabs(v));
                                s2 += (double)v * (double)v;
                            }
                            nrm[k][m] = s2;
                        }
                    }
                    if (blk_max == 0.0f) {
                        for (int m = 0; m < 3; ++m) out_d1[g][m] = groups[g][m];
                        continue;
                    }
                    int perm_m[3] = {-1, -1, -1};
                    bool used_m[3] = {false, false, false};
                    for (int k = 0; k < 3; ++k) {
                        int best_m = 0;
                        if (nrm[k][1] > nrm[k][best_m]) best_m = 1;
                        if (nrm[k][2] > nrm[k][best_m]) best_m = 2;
                        if (nrm[k][best_m] == 0.0 || used_m[best_m]) return false;
                        used_m[best_m] = true;
                        perm_m[k] = best_m;
                        out_d1[g][best_m] = groups[g][k];
                    }
                    const float* ref = W.data() + (size_t)groups[g][0] * R + C + (size_t)perm_m[0] * C;
                    const float tol = 1e-6f * blk_max;
                    for (int k = 0; k < 3; ++k) {
                        const float* rptr = W.data() + (size_t)groups[g][k] * R + C;
                        for (int m = 0; m < 3; ++m) {
                            for (int c = 0; c < C; ++c) {
                                const float v = rptr[(size_t)m * C + c];
                                if (m == perm_m[k]) {
                                    if (std::fabs(v - ref[c]) > tol) return false;
                                } else {
                                    if (v != 0.0f) return false;
                                }
                            }
                        }
                    }
                    std::memcpy(packed.data() + (size_t)(dst_row0 + g) * C, ref, (size_t)C * sizeof(float));
                }
                return true;
            };
            int pot_grps[4][3] = {};
            int gidx = 0;
            for (int ch = 0; ch < 2; ++ch) {
                for (int w = 0; w < 2; ++w) {
                    int cnt = 0;
                    for (int j = 0; j < 8; ++j)
                        if (fc.perm[j] / 4 == w && fc.perm[j] % 4 != 0) {
                            if (cnt >= 3) return false;
                            pot_grps[gidx][cnt++] = ch * 8 + j;
                        }
                    if (cnt != 3) return false;
                    ++gidx;
                }
            }
            const int q_grps[2][3] = {{1, 2, 3}, {5, 6, 7}};
            if (!check_l1(Wp, 16, pot_m0, 4, pot_grps, 4, map.pot_d1, 6)) return false;
            if (!check_l1(Wq, 8, q_m0, 2, q_grps, 2, map.q_d1, 10)) return false;
        }
        if (lmax >= 2) {
            for (int r = 0; r < 16; ++r)
                for (int c = 4 * C; c < R; ++c)
                    if (Wp[(size_t)r * R + c] != 0.0f) return false;
            for (int r = 0; r < 8; ++r)
                for (int c = 4 * C; c < R; ++c)
                    if (Wq[(size_t)r * R + c] != 0.0f) return false;
        }
        return true;
    }
};

PolarLR::PolarLR() : p_(new Impl()) {}
PolarLR::~PolarLR() {
    free_system();
    for (void* q : p_->w_) cudaFree(q);
    if (p_->kinfo) cudaFree(p_->kinfo);
    if (p_->minv) cudaFree(p_->minv);
    delete p_;
}

void PolarLR::load(const Bundle& b, int S, int n_layers, int max_lmax_x) {
    Impl& P = *p_;
    P.S = S;
    P.L = n_layers;
    if (max_lmax_x < 0) {
        max_lmax_x = 0;
        for (int t = 0; t < n_layers; ++t) {
            const std::string key = "L" + std::to_string(t) + ".lmax_x";
            if (b.has_meta(key)) max_lmax_x = std::max(max_lmax_x, b.meta_int(key));
        }
    }
    P.C = b.meta_int("LR.C");
    P.lmax = b.meta_int("LR.lmax");
    P.n_rec = b.meta_int("LR.n_rec");
    P.add_le = b.meta_int("LR.add_le");
    {
        // Total charge and spin multiplicity of the cell (bundles without the keys: neutral singlet).
        const int Q = b.has_meta("LR.charge") ? b.meta_int("LR.charge") : 0;
        const int M = b.has_meta("LR.spin_multiplicity") ? b.meta_int("LR.spin_multiplicity") : 1;
        if (M < 1) throw std::runtime_error("polar bundle: spin multiplicity must be at least 1");
        P.q_target[0] = 0.5 * (Q + (M - 1));
        P.q_target[1] = 0.5 * (Q - (M - 1));
    }
    if (P.lmax < 0 || P.lmax > 2 || P.C < 32 || P.C % 32 || P.n_rec < 1 || P.n_rec > 8)
        throw std::runtime_error("polar bundle: unsupported long-range shape");
    P.rows = 0;
    for (int l = 0; l <= P.lmax; ++l) {
        P.off[l] = P.rows;
        P.rows += (2 * l + 1) * P.C;
    }
    const int C = P.C, R = P.rows;
    {
#if defined(LOUP_HIP)
        P.fold = true;
#else
        int dev = 0, major = 0, minor = 0;
        CUDA_CHECK_THROW(cudaGetDevice(&dev));
        CUDA_CHECK_THROW(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        CUDA_CHECK_THROW(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
        // 9.0 and 10.0 since the screen of 9 December 2026 (H100 0.82, B200 0.80 of the MACE-POLAR-1-M step)
        P.fold = (major == 12 && minor == 0) || (major == 8 && (minor == 0 || minor == 6 || minor == 9)) ||
                 (major == 9 && minor == 0) || (major == 10 && minor == 0);
#endif
        if (const char* e = std::getenv("LOUP_POLAR_FOLD"); e && (e[0] == '0' || e[0] == '1'))
            P.fold = e[0] == '1';  // tests: the unfolded path here, the fold elsewhere
    }
    {
        const char* zb_env = std::getenv("LOUP_POLAR_ZBLK");
        P.zblk = !(zb_env && zb_env[0] == '0');
        // the head's part of LOUP_POLAR_H2 (the backbone's is GenericModel::setup_polar_h2): LOUP_POLAR_H2_LR
        // forces this part alone, else LOUP_POLAR_H2 forces both
        int maj = 0, min = 0;
#if defined(LOUP_HIP)
        const bool is_hip = true;
#else
        const bool is_hip = false;
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        }
#endif
        P.h2_row = polar_h2_lr_enabled(std::getenv("LOUP_POLAR_H2_LR"), std::getenv("LOUP_POLAR_H2"),
                                       is_hip, maj, min, max_lmax_x);
        const char* mm_env = std::getenv("LOUP_POLAR_H2_LR_MINM");
        if (!(mm_env && *mm_env)) mm_env = std::getenv("LOUP_POLAR_H2_MINM");
        if (mm_env && *mm_env) P.h2_min_m = std::atoi(mm_env);
        const char* wb_env = std::getenv("LOUP_POLAR_WBLK");
        P.wblk = !(wb_env && wb_env[0] == '0');
        auto env_bool = [](const char* name, bool def) {
            const char* e = std::getenv(name);
            if (e && (e[0] == '0' || e[0] == '1')) return e[0] == '1';
            return def;
        };
        const bool quad_on = env_bool("LOUP_POLAR_QUAD", true);
        P.quad_emb_fold = env_bool("LOUP_POLAR_EMB_FOLD", quad_on);
        P.quad_schur = env_bool("LOUP_POLAR_SCHUR", quad_on);
        const bool wnf_def = env_bool("LOUP_POLAR_WNF_BATCH", quad_on);
        P.quad_wnf_fwd = env_bool("LOUP_POLAR_WNF_FWD", wnf_def);
        // Deferred backward Wnf_cat^T wins on FP32 SIMT (!h2_row, e.g. POLAR-1-L); in-register dZ wins on h2_row
        P.quad_wnf_bwd = env_bool("LOUP_POLAR_WNF_BWD", wnf_def && !P.h2_row);
        P.quad_ro_fuse = env_bool("LOUP_POLAR_RO_FUSE", quad_on);
        P.opt_ro_schur = env_bool("LOUP_POLAR_RO_SCHUR", quad_on);
        {
            int src_m = quad_on ? 3 : 0;
            if (const char* e = std::getenv("LOUP_POLAR_SRC_SCHUR"); e && *e) src_m = std::atoi(e);
            P.opt_src_schur_fwd = (src_m & 1) != 0;
            P.opt_src_schur_bwd = (src_m & 2) != 0;
        }
        {
            int gm = quad_on ? 1 : 0;
            if (const char* e = std::getenv("LOUP_POLAR_GAS1"); e && *e) gm = std::atoi(e);
            P.opt_gas1 = gm;
        }
        P.opt_gas1_h2 = env_bool("LOUP_POLAR_GAS1_H2", true);
        if (const char* e = std::getenv("LOUP_POLAR_GAS1_NC"); e && *e) {
            const int v = std::atoi(e);
            if (v >= 32) P.opt_gas1_nc = v;
        }
        {
            int fm = quad_on ? 3 : 0;
            if (const char* e = std::getenv("LOUP_POLAR_FUSED_MLP"); e && *e) fm = std::atoi(e);
            P.opt_u_mlp_fused = (fm & 1) != 0;
            P.opt_le_mlp_fused = (fm & 2) != 0;
        }
        P.opt_r1 = env_bool("LOUP_POLAR_R1", quad_on);
    }
    P.src_schur.assign(n_layers, std::vector<float*>(2, nullptr));
    P.src_schur_ok.assign(n_layers, std::vector<char>(2, 0));
    for (int t = 0; t < n_layers; ++t) {
        const std::vector<float> src = b.f32("LR.src_" + std::to_string(t), {R, 8});
        P.src.push_back(P.up(src));
        P.src_zero.emplace_back();
        P.mix.emplace_back();
        for (int l = 0; l <= P.lmax; ++l) {
            P.src_zero.back().push_back(P.src_block_zero(src.data() + (size_t)P.off[l] * 8, l));
            P.mix.back().push_back(P.up(b.f32("LR.mix_" + std::to_string(t) + "_" + std::to_string(l), {C, C})));
            if (l <= 1) P.certify_src_schur_block(t, l, src.data() + (size_t)P.off[l] * 8);
        }
    }
    P.refresh_all_src_schur();
    {
        const std::vector<float> fkw1 = b.f32("LR.fk_W1", {C, 16});
        P.fk_W1 = P.up(fkw1);
        std::vector<float> fkw1T((size_t)16 * C);
        for (int c = 0; c < C; ++c)
            for (int k = 0; k < 16; ++k) fkw1T[(size_t)k * C + c] = fkw1[(size_t)c * 16 + k];
        P.fk_W1T = P.up(fkw1T);
    }
    P.fk_act = (float)b.f64("LR.fk_act", {1})[0];
    P.fk_Wm = P.up(b.f32("LR.fk_Wm", {16, 16}));
    P.fk_bm = P.up(b.f32("LR.fk_bm", {16}));
    P.fk_W2 = P.up(b.f32("LR.fk_W2", {16, 2}));
    P.fk_b2 = P.up(b.f32("LR.fk_b2", {2}));
    P.sigma_d = b.f64("LR.sigma_d", {1})[0];
    {
        const auto sf = b.f64("LR.sigma_f", {2});
        P.sigma_f[0] = sf[0];
        P.sigma_f[1] = sf[1];
        // DisplacedGTOExternalFieldBlock (graph_longrange 0.4.4, Batatia et al. 2026 arXiv:2602.19411):
        //   c_{0,s} = sqrt(4 pi),  c_{1,s} = sqrt(3 pi^2 / 2) * sigma_{f,s}
        for (int s = 0; s < 2; ++s) {
            P.ext_c0[s] = std::sqrt(4.0 * M_PI);
            P.ext_c1[s] = std::sqrt(1.5 * M_PI * M_PI) * P.sigma_f[s];
        }
    }
    P.kcut = b.f64("LR.kcut", {1})[0];
    P.FC = b.f64("LR.field_const", {1})[0];
    {
        const auto norms = b.f64("LR.feat_norms", {8});
        const auto si = b.f64("LR.feat_si", {8});
        const auto idx = b.i32("LR.feat_si_idx", {8});
        const auto perm = b.i32("LR.feat_perm", {8});
        for (int j = 0; j < 8; ++j) {
            P.fc.norms[j] = (float)norms[j];
            P.fc.si[j] = (float)si[j];
            P.fc.idx[j] = idx[j];
            P.fc.perm[j] = perm[j];
            if (idx[j] < 0 || idx[j] > 3 || perm[j] < 0 || perm[j] > 7) throw std::runtime_error("polar bundle: index");
        }
        const auto cld = b.f64("LR.cl_d", {1, 2});
        P.cl_d[0] = cld[0];
        P.cl_d[1] = cld[1];
        const auto clf = b.f64("LR.cl_f", {2, 2});
        for (int i = 0; i < 4; ++i) P.cl_f[i / 2][i % 2] = clf[i];
        P.p0d = b.f64("LR.pref0_d", {1})[0];
        P.p1d = b.f64("LR.pref1_d", {1})[0];
        const auto p0f = b.f64("LR.pref0_f", {2}), p1f = b.f64("LR.pref1_f", {2});
        for (int i = 0; i < 2; ++i) {
            P.p0f[i] = p0f[i];
            P.p1f[i] = p1f[i];
        }
        const double y0 = 1.0 / std::sqrt(4.0 * M_PI), y1c = std::sqrt(3.0 / (4.0 * M_PI));
        P.bc.a0 = (float)(P.p0d * P.cl_d[0] * y0);
        P.bc.a1 = (float)(P.p1d * P.cl_d[1] * y1c);
        P.bc.sd2 = (float)(P.sigma_d * P.sigma_d);
        for (int s = 0; s < 2; ++s) {
            P.bc.b0[s] = (float)(P.p0f[s] * P.cl_f[s][0] * y0);
            P.bc.b1[s] = (float)(P.p1f[s] * P.cl_f[s][1] * y1c);
            P.bc.sf2[s] = (float)(P.sigma_f[s] * P.sigma_f[s]);
        }
        P.mesh.reset();
        const char* ks = std::getenv("LOUP_POLAR_KSPACE");
        const std::string kss = ks ? ks : "";
        P.ks_mode = kss == "mesh" ? 2 : kss == "direct" ? 1 : 0;
        if (!kss.empty() && kss != "auto" && P.ks_mode == 0)
            throw std::invalid_argument("LOUP_POLAR_KSPACE must be auto, direct or mesh");
        {
            PolarMeshConsts mc{};
            mc.d0 = P.p0d * P.cl_d[0] * y0;
            mc.d1 = P.p1d * P.cl_d[1] * y1c;
            for (int s = 0; s < 2; ++s) {
                mc.c0[s] = P.p0f[s] * P.cl_f[s][0] * y0;
                mc.c1[s] = P.p1f[s] * P.cl_f[s][1] * y1c;
                mc.sf2[s] = P.sigma_f[s] * P.sigma_f[s];
            }
            mc.sd2 = P.sigma_d * P.sigma_d;
            mc.FC = P.FC;
            mc.kcut = P.kcut;
            const char* sp = std::getenv("LOUP_POLAR_MESH_SPACING");
            const char* po = std::getenv("LOUP_POLAR_PME_ORDER");
            // FP32 mesh by default where FP64 runs at 1/64 rate (12.0, 8.9, 8.6). 11 Dec 2026, RTX 4000 Ada: 3x gate
            // passes as the FP64 mesh does (POLAR-1-S 6/6, M 18/18), and POLAR-1-M MD steps at NaCl 4,096 / 13,824 take
            // 53.8 / 180.7 ms against 56.1 / 191.7 (direct 52.6 / 209.3). 12.0 and 8.6 not timed; 8.0 / 9.0 / 10.0 keep
            // the FP64 mesh until measured.
            const char* m32 = std::getenv("LOUP_POLAR_MESH_FP32");
            bool fp32 = false;
            if (m32 && (m32[0] == '0' || m32[0] == '1')) {
                fp32 = m32[0] == '1';
            } else {
#if !defined(LOUP_HIP)
                int dev = 0, maj = 0, min = 0;
                if (cudaGetDevice(&dev) == cudaSuccess) {
                    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
                    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
                }
                fp32 = (maj == 12 && min == 0) || (maj == 8 && (min == 6 || min == 9));
#else
                fp32 = false;
#endif
            }
            const bool fp32_asked = m32 && m32[0] == '1';
            auto make_mesh = [&]() {
                const int order = po ? std::atoi(po) : 8;
                const double spacing = sp ? std::atof(sp) : 0.7;
                // a default FP32 mesh falls back to FP64 on a cuFFT / hipFFT without R2C / C2R; an explicit 1 is refused there
                if (fp32 && !fp32_asked) {
                    try {
                        return std::make_unique<PolarMesh>(mc, order, spacing, true);
                    } catch (const std::invalid_argument&) {
                    }
                    return std::make_unique<PolarMesh>(mc, order, spacing, false);
                }
                return std::make_unique<PolarMesh>(mc, order, spacing, fp32);
            };
            if (P.ks_mode == 2) {
                P.mesh = make_mesh();
            } else if (P.ks_mode == 0) {
                // auto: without cuFFT (or with bad mesh settings) the direct sum alone, with one note on stderr
                try {
                    P.mesh = make_mesh();
                } catch (const std::exception& e) {
                    static bool noted = false;
                    if (!noted) std::fprintf(stderr, "loupmd: MACE-POLAR-1 k-space on the direct sum: %s\n", e.what());
                    noted = true;
                    P.mesh.reset();
                }
            }
            P.use_mesh = P.ks_mode == 2;
        }
    }
    // dot_l^T applied to each l's column block of a [rows, R] weight (block l: columns off[l] .. off[l] + (2l + 1) C)
    auto blocks_of = [&](const std::vector<std::vector<float>>& dots) {
        std::vector<Impl::FoldBlock> blk;
        for (int l = 0; l <= P.lmax; ++l) blk.push_back({P.off[l], (2 * l + 1) * C, &dots[l]});
        return blk;
    };
    // S123: block l of a [rows, R] weight exactly zero, so its products are exact zeros and their GEMMs are skipped
    // (POLAR-1-L: the l = 2 blocks of every update's Wpot and Wq and of le_Wq and le_Wv). Folding keeps the zero
    // blocks (W_l dot_l^T = 0). LOUP_POLAR_ZBLK=0 disables the skips (tests, A/B).
    const bool zblk = P.zblk;
    auto zero_block = [&](const std::vector<float>& W, int rows, int l) {
        if (!zblk) return false;
        for (int r = 0; r < rows; ++r)
            for (int c = P.off[l]; c < P.off[l] + (2 * l + 1) * C; ++c)
                if (W[(size_t)r * R + c] != 0.0f) return false;
        return true;
    };
    P.all_schur_scf = P.fold && P.quad_schur;
    for (int i = 0; i < P.n_rec; ++i) {
        Impl::Update U;
        const std::string p = "LR.u" + std::to_string(i) + ".";
        std::vector<std::vector<float>> dot(P.lmax + 1);
        for (int l = 0; l <= P.lmax; ++l) dot[l] = b.f32(p + "dot_" + std::to_string(l), {C, C});
        const std::vector<float> Wpot = b.f32(p + "Wpot", {16, R}), Wq = b.f32(p + "Wq", {8, R});
        for (int l = 0; l <= P.lmax; ++l) {
            U.zpot[l] = zero_block(Wpot, 16, l);
            U.zq[l] = zero_block(Wq, 8, l);
        }
        if (P.fold) {
            U.Wpot_dot = P.up_fold(Wpot, 16, R, blocks_of(dot));
            U.Wq_dot = P.up_fold(Wq, 8, R, blocks_of(dot));
            if (P.quad_schur) {
                std::vector<float> h_Wp((size_t)16 * R), h_Wq((size_t)8 * R), packed;
                CUDA_CHECK_THROW(cudaMemcpy(h_Wp.data(), U.Wpot_dot, h_Wp.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK_THROW(cudaMemcpy(h_Wq.data(), U.Wq_dot, h_Wq.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (P.extract_schur_pair(h_Wp, h_Wq, U.schur_map, packed)) {
                    U.schur_w = P.up(packed);
                    U.schur_ok = true;
                }
            }
        } else {
            U.Wpot = P.up(Wpot);
            U.Wq = P.up(Wq);
        }
        if (!U.schur_ok) {
            P.all_schur_scf = false;
            P.add_blocks(P.fold ? U.Wpot_dot : U.Wpot, 16);
            P.add_blocks(P.fold ? U.Wq_dot : U.Wq, 8);
        }
        for (int l = 0; l <= P.lmax; ++l) {
            if (P.fold) {
                U.Wnf_dot[l] = P.up_fold(b.f32(p + "Wnf_" + std::to_string(l), {C, C}), C, C, {{0, C, &dot[l]}});
            } else {
                U.Wnf[l] = P.up(b.f32(p + "Wnf_" + std::to_string(l), {C, C}));
                U.dot[l] = P.up(dot[l]);
            }
        }
        const std::vector<float> h_emb = b.f32(p + "src_emb", {S, C});
        U.emb = P.up(h_emb);
        const int mlp_n = b.meta_int(p + "mlp_n");
        const BundleEntry& e0 = b.entry(p + "mlp_W0");
        if (e0.dims.size() != 2 || (int)e0.dims[0] != 2 * C)
            throw std::runtime_error("polar bundle: update MLP shape");
        if (P.quad_emb_fold && mlp_n >= 2) {
            const int H0 = (int)e0.dims[1];
            const std::vector<float> W0_full = b.f32(p + "mlp_W0", {2 * C, H0});
            const std::vector<float> b0_full = b.f32(p + "mlp_b0", {H0});
            std::vector<float> W0_inv(W0_full.begin(), W0_full.begin() + (size_t)C * H0);
            std::vector<float> b0_sp((size_t)S * H0);
            for (int s_i = 0; s_i < S; ++s_i) {
                for (int h_i = 0; h_i < H0; ++h_i) {
                    double acc = (double)b0_full[h_i];
                    for (int c_i = 0; c_i < C; ++c_i)
                        acc = std::fma((double)h_emb[(size_t)s_i * C + c_i],
                                       (double)W0_full[(size_t)(C + c_i) * H0 + h_i], acc);
                    b0_sp[(size_t)s_i * H0 + h_i] = (float)acc;
                }
            }
            U.emb_fold = true;
            U.mlp_b0_sp = P.up(b0_sp);
            U.mlp.n = mlp_n;
            U.mlp.in.push_back(C);
            U.mlp.out.push_back(H0);
            U.mlp.W.push_back(P.up(W0_inv));
            P.add_h2(U.mlp.W.back(), C, H0);
            U.mlp.b.push_back(P.up(b0_full));
            U.mlp.g.push_back(P.up(b.f32(p + "mlp_g0", {H0})));
            U.mlp.be.push_back(P.up(b.f32(p + "mlp_beta0", {H0})));
            if (H0 > 256) throw std::runtime_error("polar bundle: LayerNorm width above 256");
            P.max_mlp_w = std::max(P.max_mlp_w, std::max(C, H0));
            for (int k = 1; k < mlp_n; ++k) {
                const BundleEntry& ek = b.entry(p + "mlp_W" + std::to_string(k));
                if (ek.dims.size() != 2) throw std::runtime_error("polar bundle: bad MLP weight");
                const int in_k = (int)ek.dims[0], out_k = (int)ek.dims[1];
                U.mlp.in.push_back(in_k);
                U.mlp.out.push_back(out_k);
                U.mlp.W.push_back(P.up(b.f32(p + "mlp_W" + std::to_string(k), {in_k, out_k})));
                P.add_h2(U.mlp.W.back(), in_k, out_k);
                U.mlp.b.push_back(P.up(b.f32(p + "mlp_b" + std::to_string(k), {out_k})));
                if (k < mlp_n - 1) {
                    U.mlp.g.push_back(P.up(b.f32(p + "mlp_g" + std::to_string(k), {out_k})));
                    U.mlp.be.push_back(P.up(b.f32(p + "mlp_beta" + std::to_string(k), {out_k})));
                    if (out_k > 256) throw std::runtime_error("polar bundle: LayerNorm width above 256");
                }
                P.max_mlp_w = std::max(P.max_mlp_w, std::max(in_k, out_k));
            }
            if (U.mlp.out.back() != C) throw std::runtime_error("polar bundle: update MLP shape");
        } else {
            P.load_mlp(b, p + "mlp_", mlp_n, U.mlp);
            if (U.mlp.in[0] != 2 * C || U.mlp.out.back() != C)
                throw std::runtime_error("polar bundle: update MLP shape");
        }
        U.tpo_fold = P.fold && U.mlp.n >= 2;
        for (int l = 0; l <= std::min(P.lmax, 1); ++l) {
            const std::vector<float> tpo = b.f32(p + "tpo_" + std::to_string(l), {C, C});
            if (U.tpo_fold) {
                const int k = U.mlp.n - 1, H = U.mlp.in[k];
                U.tpo_W[l] = P.up_fold(b.f32(p + "mlp_W" + std::to_string(k), {H, C}), H, C, {{0, C, &tpo}});
                U.tpo_b[l] = P.up_fold(b.f32(p + "mlp_b" + std::to_string(k), {C}), 1, C, {{0, C, &tpo}});
            } else {
                U.tpo[l] = P.up(tpo);
            }
        }
        if (b.meta_int(p + "ro_H") != 32) throw std::runtime_error("polar bundle: readout width must be 32");
        U.ro_W1[0] = P.up(b.f32(p + "ro_W1_0", {C, 64}));
        if (P.lmax >= 1) U.ro_W1[1] = P.up(b.f32(p + "ro_W1_1", {C, 32}));
        const auto gt = b.f64(p + "ro_gate", {2});
        U.rc.cs = (float)gt[0];
        U.rc.cg = (float)gt[1];
        const std::vector<float> wm0 = b.f32(p + "ro_Wm_0", {32, 64}), wm1 = b.f32(p + "ro_Wm_1", {32, 32}),
                                 w2 = b.f32(p + "ro_W2", {128, 10});
        U.ro_Wm0 = P.up(wm0);
        U.ro_bm = P.up(b.f32(p + "ro_bm", {64}));
        U.ro_Wm1 = P.up(wm1);
        U.ro_W2 = P.up(w2);
        {  // ro_bwd_kernel reads these with lane h on consecutive floats
            std::vector<float> t0(64 * 32), t1(32 * 32), t2(10 * 128);
            for (int h = 0; h < 32; ++h) {
                for (int o = 0; o < 64; ++o) t0[o * 32 + h] = wm0[h * 64 + o];
                for (int o = 0; o < 32; ++o) t1[o * 32 + h] = wm1[h * 32 + o];
                for (int k = 0; k < 10; ++k) {
                    t2[k * 128 + h] = w2[h * 10 + k];
                    for (int m = 0; m < 3; ++m) t2[k * 128 + 32 + m * 32 + h] = w2[(32 + h * 3 + m) * 10 + k];
                }
            }
            U.ro_Wm0T = P.up(t0);
            U.ro_Wm1T = P.up(t1);
            U.ro_W2T = P.up(t2);
        }
        if (P.opt_ro_schur) {
            std::vector<float> w2s;
            if (Impl::certify_ro_w2_schur(w2, w2s)) {
                U.ro_W2_schur = P.up(w2s);
                U.ro_schur_ok = true;
            }
        }
        U.u_mlp_fused_ok = P.opt_u_mlp_fused && U.tpo_fold && U.mlp.n == 4 &&
                           U.mlp.out[0] == 64 && U.mlp.out[1] == 64 && U.mlp.out[2] == 64;
        if (U.u_mlp_fused_ok) {
            auto up_T64 = [&](const std::string& key) {
                const std::vector<float> W = b.f32(key, {64, 64});
                std::vector<float> WT(64 * 64);
                for (int r = 0; r < 64; ++r)
                    for (int c = 0; c < 64; ++c) WT[(size_t)c * 64 + r] = W[(size_t)r * 64 + c];
                return P.up(WT);
            };
            U.u_W1T = up_T64(p + "mlp_W1");
            U.u_W2T = up_T64(p + "mlp_W2");
        }
        U.ro_b2 = P.up(b.f32(p + "ro_b2", {10}));
        P.upd.push_back(U);
    }
    {
        std::vector<std::vector<float>> dotq(P.lmax + 1), dotv(P.lmax + 1);
        for (int l = 0; l <= P.lmax; ++l) {
            dotq[l] = b.f32("LR.le_dotq_" + std::to_string(l), {C, C});
            dotv[l] = b.f32("LR.le_dotv_" + std::to_string(l), {C, C});
        }
        const std::vector<float> le_Wq = b.f32("LR.le_Wq", {8, R}), le_Wv = b.f32("LR.le_Wv", {16, R});
        P.le_lq = P.le_lv = 0;
        for (int l = 1; l <= P.lmax; ++l) {
            if (!zero_block(le_Wq, 8, l)) P.le_lq = l;
            if (!zero_block(le_Wv, 16, l)) P.le_lv = l;
        }
        if (P.fold) {
            P.le_Wq_dot = P.up_fold(le_Wq, 8, R, blocks_of(dotq));
            P.le_bq_dot = P.up_fold(b.f32("LR.le_bq", {C}), 1, C, {{0, C, &dotq[0]}});
            P.le_Wv_dot = P.up_fold(le_Wv, 16, R, blocks_of(dotv));
            P.le_bv_dot = P.up_fold(b.f32("LR.le_bv", {C}), 1, C, {{0, C, &dotv[0]}});
            if (P.quad_schur && P.add_le) {
                std::vector<float> h_Wv((size_t)16 * R), h_Wq((size_t)8 * R), packed;
                CUDA_CHECK_THROW(cudaMemcpy(h_Wv.data(), P.le_Wv_dot, h_Wv.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK_THROW(cudaMemcpy(h_Wq.data(), P.le_Wq_dot, h_Wq.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (P.extract_schur_pair(h_Wv, h_Wq, P.le_schur_map, packed)) {
                    std::vector<float> full_le((size_t)14 * C, 0.0f);
                    std::memcpy(full_le.data(), packed.data(), packed.size() * sizeof(float));
                    CUDA_CHECK_THROW(cudaMemcpy(full_le.data() + (size_t)12 * C, P.le_bv_dot, (size_t)C * sizeof(float),
                                                cudaMemcpyDeviceToHost));
                    CUDA_CHECK_THROW(cudaMemcpy(full_le.data() + (size_t)13 * C, P.le_bq_dot, (size_t)C * sizeof(float),
                                                cudaMemcpyDeviceToHost));
                    P.le_schur_w = P.up(full_le);
                    P.le_schur_ok = true;
                }
            }
        } else {
            P.le_Wq = P.up(le_Wq);
            P.le_bq = P.up(b.f32("LR.le_bq", {C}));
            P.le_Wv = P.up(le_Wv);
            P.le_bv = P.up(b.f32("LR.le_bv", {C}));
            for (int l = 0; l <= P.lmax; ++l) {
                P.le_dotq[l] = P.up(dotq[l]);
                P.le_dotv[l] = P.up(dotv[l]);
            }
        }
        if (!P.le_schur_ok) {
            P.add_blocks(P.fold ? P.le_Wq_dot : P.le_Wq, 8);
            P.add_blocks(P.fold ? P.le_Wv_dot : P.le_Wv, 16);
        }
    }
    P.load_mlp(b, "LR.le_mlp_", b.meta_int("LR.le_mlp_n"), P.le_mlp);
    if (P.le_mlp.in[0] != 2 * C || P.le_mlp.out.back() != 1) throw std::runtime_error("polar bundle: electron MLP shape");
    P.le_mlp_fused_ok = P.opt_le_mlp_fused && P.add_le && P.le_mlp.n == 4 &&
                        P.le_mlp.out[0] == 128 && P.le_mlp.out[1] == 128 && P.le_mlp.out[2] == 128 &&
                        P.le_mlp.out[3] == 1;
    if (P.le_mlp_fused_ok) {
        auto up_T128 = [&](const std::string& key) {
            const std::vector<float> W = b.f32(key, {128, 128});
            std::vector<float> WT(128 * 128);
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < 128; ++c) WT[(size_t)c * 128 + r] = W[(size_t)r * 128 + c];
            return P.up(WT);
        };
        P.le_W1T = up_T128("LR.le_mlp_W1");
        P.le_W2T = up_T128("LR.le_mlp_W2");
    }
    // GA-S1: Exact FP64 composition of M_le[v] [6*C, H_le] for full-depth hL[1] elimination (POLAR-1-M/L).
    // Activated only when GenericModel::setup_lr_fold folds l=1 all the way to layer L-1 (set_hidden_fold(L-1, 1)).
    if (P.opt_gas1 && P.add_le && P.fold && P.le_schur_ok && P.lmax >= 1 &&
        std::max(P.le_lq, P.le_lv) == 1 && n_layers >= 2 && !b.has("L0.W_sc_1")) {
        bool ok = true;
        for (int u = 0; u < n_layers; ++u) {
            const std::string kp = "L" + std::to_string(u) + ".W_p_1";
            if (!b.has(kp)) { ok = false; break; }
            const auto& ep = b.entry(kp);
            if (ep.dims.size() != 2 || ep.dims[0] != C || ep.dims[1] != C) { ok = false; break; }
            if (u > 0) {
                const std::string ks = "L" + std::to_string(u) + ".W_sc_1";
                if (b.has(ks)) {
                    const auto& es = b.entry(ks);
                    if (es.dims.size() != 3 || es.dims[0] != 1 || es.dims[1] != C || es.dims[2] != C) {
                        ok = false; break;
                    }
                }
            }
        }
        if (ok) {
            const int H_le = P.le_mlp.out[0];
            auto mm64 = [](const std::vector<double>& A, int M, int K, const std::vector<double>& B, int N) {
                std::vector<double> out((size_t)M * N, 0.0);
                for (int i = 0; i < M; ++i) {
                    const double* ai = A.data() + (size_t)i * K;
                    double* oi = out.data() + (size_t)i * N;
                    for (int k = 0; k < K; ++k) {
                        const double a = ai[k];
                        const double* bk = B.data() + (size_t)k * N;
                        for (int j = 0; j < N; ++j) oi[j] += a * bk[j];
                    }
                }
                return out;
            };
            auto to_d = [](const std::vector<float>& f) {
                std::vector<double> d(f.size());
                for (size_t i = 0; i < f.size(); ++i) d[i] = (double)f[i];
                return d;
            };
            // Compute exact FP64 l=1 Schur vectors u_s (s=0..1) and v_r (r=0..3) directly from bundle weights
            const std::vector<double> le_Wq_d = to_d(b.f32("LR.le_Wq", {8, R}));
            const std::vector<double> le_Wv_d = to_d(b.f32("LR.le_Wv", {16, R}));
            const std::vector<double> dotq1_d = to_d(b.f32("LR.le_dotq_1", {C, C}));
            const std::vector<double> dotv1_d = to_d(b.f32("LR.le_dotv_1", {C, C}));
            const std::vector<double> W0_d = to_d(b.f32("LR.le_mlp_W0", {2 * C, H_le}));
            std::vector<double> w_vec[6];
            for (int s = 0; s < 2; ++s) {
                w_vec[s].assign(C, 0.0);
                const int row = P.le_schur_map.q_d1[s][0];
                const double* src_r = le_Wq_d.data() + (size_t)row * R + C;  // m=0 block
                for (int c = 0; c < C; ++c) {
                    double acc = 0.0;
                    const double* dc = dotq1_d.data() + (size_t)c * C;
                    for (int k = 0; k < C; ++k) acc += src_r[k] * dc[k];
                    w_vec[s][c] = acc;
                }
            }
            for (int r = 0; r < 4; ++r) {
                w_vec[2 + r].assign(C, 0.0);
                const int row = P.le_schur_map.pot_d1[r][0];
                const double* src_r = le_Wv_d.data() + (size_t)row * R + C;  // m=0 block
                for (int c = 0; c < C; ++c) {
                    double acc = 0.0;
                    const double* dc = dotv1_d.data() + (size_t)c * C;
                    for (int k = 0; k < C; ++k) acc += src_r[k] * dc[k];
                    w_vec[2 + r][c] = acc;
                }
            }
            // Build diag(w_vec[j]) @ W0_{q|v} [C, H_le] once for j=0..5
            std::vector<double> dW[6];
            for (int j = 0; j < 6; ++j) {
                dW[j].resize((size_t)C * H_le);
                const double* W0_half = W0_d.data() + (j < 2 ? 0 : (size_t)C * H_le);
                for (int c = 0; c < C; ++c) {
                    const double w = w_vec[j][c];
                    for (int h = 0; h < H_le; ++h) dW[j][(size_t)c * H_le + h] = w * W0_half[(size_t)c * H_le + h];
                }
            }
            // Chain G[v] from right to left: G[L-1] = W_p_{L-1}, G[v] = W_p_v @ W_sc_{v+1} @ ... @ W_sc_{L-1}
            P.ga_M.assign(n_layers, nullptr);
            std::vector<double> S_chain;  // empty means identity
            bool chain_alive = true;
            for (int v = n_layers - 1; v >= 0; --v) {
                if (v < n_layers - 1) {
                    const std::string ks = "L" + std::to_string(v + 1) + ".W_sc_1";
                    if (!b.has(ks)) {
                        chain_alive = false;
                    } else {
                        const std::vector<double> Wsc = to_d(b.f32(ks, {1, C, C}));
                        S_chain = S_chain.empty() ? Wsc : mm64(Wsc, C, C, S_chain, C);
                    }
                }
                if (!chain_alive) continue;
                const std::vector<double> Wp = to_d(b.f32("L" + std::to_string(v) + ".W_p_1", {C, C}));
                const std::vector<double> Gv = S_chain.empty() ? Wp : mm64(Wp, C, C, S_chain, C);
                std::vector<float> M_f32((size_t)6 * C * H_le);
                for (int j = 0; j < 6; ++j) {
                    const std::vector<double> Mj = mm64(Gv, C, C, dW[j], H_le);
                    float* dst = M_f32.data() + (size_t)j * C * H_le;
                    for (size_t idx = 0; idx < Mj.size(); ++idx) dst[idx] = (float)Mj[idx];
                }
                P.ga_M[v] = P.up(M_f32);
            }
            P.ga_s1_ready = true;
        }
    }
    // S118 (`mono`): the sources' and the readouts' dipole columns q[ch * 4 + m], m = 1..3, are exactly zero (lmax 0:
    // the readout reads its scalar rows only; the Fukui constraint and the SCF add write the monopoles only), so the
    // charges stay monopoles; and every pot row that reads a raw feature other than ch * 8 + {0, 4} is exactly zero
    // in each update's Wpot and in le_Wv (the folded weights inherit the zero rows), so those features, and their
    // gradients, never reach a nonzero weight. LOUP_POLAR_MONO=0 disables it (tests, A/B).
    P.mono = P.lmax == 0;
    {
        auto dip = [](int m) { return m % 4 != 0; };
        for (int t = 0; t < n_layers && P.mono; ++t) {
            const std::vector<float> src = b.f32("LR.src_" + std::to_string(t), {R, 8});
            for (size_t i = 0; i < src.size(); ++i)
                if (dip((int)(i % 8)) && src[i] != 0.0f) P.mono = false;
        }
        auto dead_rows_zero = [&](const std::vector<float>& W) {  // W [16, R]: row ch * 8 + j reads raw perm[j]
            for (int r = 0; r < 16; ++r)
                if (P.fc.perm[r % 8] % 4 != 0)
                    for (int c = 0; c < R; ++c)
                        if (W[(size_t)r * R + c] != 0.0f) return false;
            return true;
        };
        for (int i = 0; i < P.n_rec && P.mono; ++i) {
            const std::string p = "LR.u" + std::to_string(i) + ".";
            const std::vector<float> W2 = b.f32(p + "ro_W2", {128, 10}), b2 = b.f32(p + "ro_b2", {10});
            for (int m = 0; m < 8; ++m) {
                if (!dip(m)) continue;
                if (b2[m] != 0.0f) P.mono = false;
                for (int k = 0; k < 32; ++k)
                    if (W2[(size_t)k * 10 + m] != 0.0f) P.mono = false;
            }
            if (!dead_rows_zero(b.f32(p + "Wpot", {16, R}))) P.mono = false;
        }
        if (P.mono && P.add_le && !dead_rows_zero(b.f32("LR.le_Wv", {16, R}))) P.mono = false;
        if (const char* e = std::getenv("LOUP_POLAR_MONO"); e && e[0] == '0') P.mono = false;
    }
    // Component 3: build concatenated [C, n_rec * C] Wnf_cat[l] once at load.
    P.wnf_fwd_ready = P.fold && P.all_schur_scf && P.quad_wnf_fwd && P.n_rec >= 2;
    P.wnf_bwd_ready = P.wnf_fwd_ready && P.quad_wnf_bwd;
    if (P.wnf_fwd_ready) {
        for (int l = 0; l <= P.lmax; ++l) {
            std::vector<float> cat((size_t)C * P.n_rec * C);
            std::vector<float> tmp((size_t)C * C);
            for (int i = 0; i < P.n_rec; ++i) {
                CUDA_CHECK_THROW(cudaMemcpy(tmp.data(), P.upd[i].Wnf_dot[l], (size_t)C * C * sizeof(float),
                                            cudaMemcpyDeviceToHost));
                for (int r = 0; r < C; ++r)
                    std::memcpy(cat.data() + ((size_t)r * P.n_rec + i) * C, tmp.data() + (size_t)r * C,
                                (size_t)C * sizeof(float));
            }
            P.Wnf_cat[l] = P.up(cat);
        }
    }
    if (P.h2_row) {
        for (int t = 0; t < n_layers; ++t)
            for (int l = 0; l <= P.lmax; ++l) P.add_h2(P.mix[t][l], C, C);
        for (const auto& U : P.upd) {
            for (int l = 0; l <= P.lmax; ++l) {
                P.add_h2(U.Wnf_dot[l], C, C);
                P.add_h2(U.Wnf[l], C, C);
                P.add_h2(U.dot[l], C, C);
            }
            for (int l = 0; l <= std::min(P.lmax, 1); ++l) {
                if (U.tpo_fold) P.add_h2(U.tpo_W[l], U.mlp.in[U.mlp.n - 1], C);
                else P.add_h2(U.tpo[l], C, C);
            }
            if (!P.quad_ro_fuse) {
                P.add_h2(U.ro_W1[0], C, 64);
                if (P.lmax >= 1) P.add_h2(U.ro_W1[1], C, 32);
            }
        }
        if (P.wnf_fwd_ready) {
            for (int l = 0; l <= P.lmax; ++l) P.add_h2(P.Wnf_cat[l], C, P.n_rec * C);
        }
        for (int l = 0; l <= P.lmax; ++l) {
            P.add_h2(P.le_dotq[l], C, C);
            P.add_h2(P.le_dotv[l], C, C);
        }
        if (P.ga_s1_ready && P.opt_gas1_h2) {
            for (int v = 0; v < n_layers; ++v)
                if (P.ga_M[v]) P.add_h2(P.ga_M[v], 6 * C, P.le_mlp.out[0]);
        }
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        hgemm2_row_init();
    }
    if (const char* dq = std::getenv("LOUP_DEBUG_POLAR_QUAD"); dq && dq[0] == '1') {
        const bool any_emb = std::any_of(P.upd.begin(), P.upd.end(), [](const Impl::Update& U) { return U.emb_fold; });
        const bool any_ro_s = std::any_of(P.upd.begin(), P.upd.end(), [](const Impl::Update& U) { return U.ro_schur_ok; });
        const bool any_umlp = std::any_of(P.upd.begin(), P.upd.end(), [](const Impl::Update& U) { return U.u_mlp_fused_ok; });
        std::fprintf(stderr,
                     "loupmd: POLAR quad+w2: emb_fold=%d schur_scf=%d schur_le=%d wnf_fwd=%d wnf_bwd=%d "
                     "ro_fuse=%d ro_schur=%d src_schur=%d/%d gas1_rdy=%d u_mlp=%d le_mlp=%d r1=%d "
                     "(C=%d lmax=%d n_rec=%d fold=%d h2_row=%d)\n",
                     (int)any_emb, (int)P.all_schur_scf, (int)P.le_schur_ok, (int)P.wnf_fwd_ready,
                     (int)P.wnf_bwd_ready, (int)P.quad_ro_fuse, (int)any_ro_s,
                     (int)(P.opt_src_schur_fwd && P.all_src_schur_ok), (int)(P.opt_src_schur_bwd && P.all_src_schur_ok),
                     (int)P.ga_s1_ready, (int)any_umlp, (int)P.le_mlp_fused_ok, (int)P.opt_r1,
                     C, P.lmax, P.n_rec, (int)P.fold, (int)P.h2_row);
    }
}

void PolarLR::set_hidden_fold(int t, int l, const float* mix, const float* src_block) {
    Impl& P = *p_;
    if (t < 0 || t >= P.L || l < 0 || l > P.lmax) throw std::runtime_error("polar: hidden fold index");
    const size_t n = (size_t)(2 * l + 1) * P.C * 8;
    float* dst = P.src[t] + (size_t)P.off[l] * 8;
    CUDA_CHECK_THROW(cudaMemcpy(dst, src_block, n * sizeof(float), cudaMemcpyDeviceToDevice));
    std::vector<float> host(n);
    CUDA_CHECK_THROW(cudaMemcpy(host.data(), dst, n * sizeof(float), cudaMemcpyDeviceToHost));
    P.src_zero[t][l] = P.src_block_zero(host.data(), l);
    if (l <= 1) {
        P.certify_src_schur_block(t, l, host.data());
        P.refresh_all_src_schur();
    }
    if (l == 1 && t == P.L - 1 && P.ga_s1_ready) {
        P.ga_s1_active = true;
        if (const char* dq = std::getenv("LOUP_DEBUG_POLAR_QUAD"); dq && dq[0] == '1')
            std::fprintf(stderr, "loupmd: POLAR GA-S1 ACTIVE (hL[1] eliminated, Nc_le=%d, h2=%d)\n",
                         P.opt_gas1_nc, (int)P.opt_gas1_h2);
    }
    // the replaced mixer is never read again
    for (auto it = P.w_.begin(); it != P.w_.end(); ++it)
        if (*it == P.mix[t][l]) {
            cudaFree(*it);
            P.w_.erase(it);
            break;
        }
    P.mix[t][l] = mix;
    if (P.h2_row) {
        P.add_h2(mix, P.C, P.C);
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
    }
}

void PolarLR::set_hidden_fold_bias(const float* fm0_bias, const float* qsrc_bias) {
    p_->fm0_bias = fm0_bias;
    p_->qsrc_bias = qsrc_bias;
}

bool PolarLR::mesh_on() const { return p_->use_mesh; }
double PolarLR::row_bytes() const {
    const Impl& P = *p_;
    return P.N > 0 ? (double)(P.sys_bytes + P.rows_bytes + P.bwd_zero_bytes) / P.N : 0.0;
}
double PolarLR::chunk_row_bytes() const {
    const Impl& P = *p_;
    return P.rows_c > 0 ? (double)P.rows_bytes / P.rows_c : 0.0;
}
void PolarLR::set_chunk(int rows) { p_->chunk_req = std::max(rows, 0); }
int PolarLR::chunk() const { return p_->rows_c < p_->N ? p_->rows_c : 0; }
size_t PolarLR::kspace_bytes() const {
    return system_bytes() - (p_->sys_bytes + p_->rows_bytes + p_->bwd_zero_bytes);
}
int PolarLR::widest_row_floats() const {
    const Impl& P = *p_;
    int w = std::max({(2 * P.lmax + 1) * P.C, std::max(2, P.n_rec) * P.C, P.max_mlp_w});
    if (P.ga_s1_active) w = std::max(w, 6 * P.C);
    return w;
}
int PolarLR::rows() const { return p_->N; }

int PolarLR::le_lmax() const {
    if (!p_->add_le) return -1;
    if (p_->ga_s1_ready) return 0;
    return std::max(p_->le_lq, p_->le_lv);
}
void PolarLR::disable_h2_row() { p_->h2_row = false; }
// After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 7 (ERSTREAM_IDEAS.md item 3): the Born passes' seed
void PolarLR::set_charge_seed(const float* seed) { p_->charge_seed = seed; }
const float* PolarLR::qt() const { return p_->qt; }

bool PolarLR::set_external_field(cudaStream_t st, int N, const double* phi, const double* grad, const double* hess) {
    Impl& P = *p_;
    if (N <= 0 || !phi || !grad) throw std::invalid_argument("polar: invalid external field arguments");
    bool graph_changed = !P.ext_active || (P.ext_has_hess != (hess != nullptr));
    if (P.ext_cap < N) {
        P.free_ext();
        const size_t n = (size_t)N;
        CUDA_CHECK_THROW(device_malloc(&P.d_ext_f_raw, n * 8 * sizeof(float)));
        CUDA_CHECK_THROW(device_malloc(&P.d_ext_seed, n * 4 * sizeof(float)));
        CUDA_CHECK_THROW(device_malloc(&P.d_ext_phi, n * 2 * sizeof(double)));
        CUDA_CHECK_THROW(device_malloc(&P.d_ext_grad, n * 6 * sizeof(double)));
        CUDA_CHECK_THROW(device_malloc(&P.d_ext_g, n * 8 * sizeof(double)));
        CUDA_CHECK_THROW(device_malloc(&P.d_ext_dphi, n * 2 * sizeof(double)));
        CUDA_CHECK_THROW(device_malloc(&P.d_ext_dgrad, n * 6 * sizeof(double)));
        P.ext_cap = N;
        graph_changed = true;
    }
    if (hess && !P.d_ext_hess) {
        CUDA_CHECK_THROW(device_malloc(&P.d_ext_hess, (size_t)P.ext_cap * 12 * sizeof(double)));
        graph_changed = true;
    }
    const double c0_0 = P.ext_c0[0], c0_1 = P.ext_c0[1];
    const double c1_0 = P.ext_c1[0], c1_1 = P.ext_c1[1];
    P.h_ext_f_raw.resize((size_t)N * 8);
    P.h_ext_seed.resize((size_t)N * 4);
    for (int a = 0; a < N; ++a) {
        const double p0 = phi[(size_t)a * 2 + 0], p1 = phi[(size_t)a * 2 + 1];
        const double gx0 = grad[(size_t)a * 6 + 0], gy0 = grad[(size_t)a * 6 + 1], gz0 = grad[(size_t)a * 6 + 2];
        const double gx1 = grad[(size_t)a * 6 + 3], gy1 = grad[(size_t)a * 6 + 4], gz1 = grad[(size_t)a * 6 + 5];
        float* fr = P.h_ext_f_raw.data() + (size_t)a * 8;
        fr[0] = (float)(c0_0 * p0);
        fr[1] = (float)(c1_0 * gy0);
        fr[2] = (float)(c1_0 * gz0);
        fr[3] = (float)(c1_0 * gx0);
        fr[4] = (float)(c0_1 * p1);
        fr[5] = (float)(c1_1 * gy1);
        fr[6] = (float)(c1_1 * gz1);
        fr[7] = (float)(c1_1 * gx1);
        float* sd = P.h_ext_seed.data() + (size_t)a * 4;
        sd[0] = (float)p0;
        sd[1] = (float)gy0;
        sd[2] = (float)gz0;
        sd[3] = (float)gx0;
    }
    CUDA_CHECK_THROW(cudaMemcpyAsync(P.d_ext_f_raw, P.h_ext_f_raw.data(), (size_t)N * 8 * sizeof(float),
                                     cudaMemcpyHostToDevice, st));
    CUDA_CHECK_THROW(cudaMemcpyAsync(P.d_ext_seed, P.h_ext_seed.data(), (size_t)N * 4 * sizeof(float),
                                     cudaMemcpyHostToDevice, st));
    CUDA_CHECK_THROW(cudaMemcpyAsync(P.d_ext_phi, phi, (size_t)N * 2 * sizeof(double), cudaMemcpyHostToDevice, st));
    CUDA_CHECK_THROW(cudaMemcpyAsync(P.d_ext_grad, grad, (size_t)N * 6 * sizeof(double), cudaMemcpyHostToDevice, st));
    if (hess) {
        CUDA_CHECK_THROW(cudaMemcpyAsync(P.d_ext_hess, hess, (size_t)N * 12 * sizeof(double),
                                         cudaMemcpyHostToDevice, st));
    }
    P.ext_active = true;
    P.ext_has_hess = (hess != nullptr);
    return graph_changed;
}

bool PolarLR::clear_external_field() {
    Impl& P = *p_;
    const bool changed = P.ext_active;
    P.ext_active = false;
    P.ext_has_hess = false;
    return changed;
}

const double* PolarLR::ext_dphi() const { return p_->d_ext_dphi; }
const double* PolarLR::ext_dgrad() const { return p_->d_ext_dgrad; }

// k-vectors as graph_longrange.compute_k_vectors_flat (rcell = 2 pi inv(cell^T)), with the GTO basis per k
bool PolarLR::set_cell(const double* c) {
    Impl& P = *p_;
    if (P.have_cell && memcmp(P.cell, c, sizeof(P.cell)) == 0) return false;
    memcpy(P.cell, c, sizeof(P.cell));
    P.have_cell = true;
    // inverse of the cell (rows = lattice vectors a_i)
    const double* a = c;
    const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                       a[2] * (a[3] * a[7] - a[4] * a[6]);
    double inv[9];  // inv(cell)
    inv[0] = (a[4] * a[8] - a[5] * a[7]) / det;
    inv[1] = (a[2] * a[7] - a[1] * a[8]) / det;
    inv[2] = (a[1] * a[5] - a[2] * a[4]) / det;
    inv[3] = (a[5] * a[6] - a[3] * a[8]) / det;
    inv[4] = (a[0] * a[8] - a[2] * a[6]) / det;
    inv[5] = (a[2] * a[3] - a[0] * a[5]) / det;
    inv[6] = (a[3] * a[7] - a[4] * a[6]) / det;
    inv[7] = (a[1] * a[6] - a[0] * a[7]) / det;
    inv[8] = (a[0] * a[4] - a[1] * a[3]) / det;
    P.vol = std::fabs(det);
    // reciprocal rows b_i = 2 pi inv(cell^T) rows = 2 pi inv(cell) columns: b_i[j] = 2 pi inv[j][i]
    double rc[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) rc[3 * i + j] = TWO_PI * inv[3 * j + i];
    int nmax[3];
    for (int i = 0; i < 3; ++i) {
        const double norm = std::sqrt(a[3 * i] * a[3 * i] + a[3 * i + 1] * a[3 * i + 1] + a[3 * i + 2] * a[3 * i + 2]);
        const double dot = (rc[3 * i] * a[3 * i] + rc[3 * i + 1] * a[3 * i + 1] + rc[3 * i + 2] * a[3 * i + 2]) / norm;
        nmax[i] = (int)std::ceil(P.kcut / dot);
    }
    std::vector<int> nl;
    auto push = [&](int x, int y, int z) {
        nl.push_back(x);
        nl.push_back(y);
        nl.push_back(z);
    };
    push(0, 0, 0);
    for (int k = 1; k < nmax[2]; ++k) push(0, 0, k);
    for (int j = 1; j < nmax[1]; ++j)
        for (int k = -nmax[2]; k < nmax[2]; ++k) push(0, j, k);
    for (int i = 1; i < nmax[0]; ++i)
        for (int j = -nmax[1]; j < nmax[1]; ++j)
            for (int k = -nmax[2]; k < nmax[2]; ++k) push(i, j, k);
    std::vector<float> info;
    const double y0 = 1.0 / std::sqrt(4.0 * M_PI), y1c = std::sqrt(3.0 / (4.0 * M_PI));
    int K = 0;
    for (size_t e = 0; e < nl.size(); e += 3) {
        double kv[3];
        for (int j = 0; j < 3; ++j) kv[j] = nl[e] * rc[j] + nl[e + 1] * rc[3 + j] + nl[e + 2] * rc[6 + j];
        const double k2 = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2];
        const bool k0 = e == 0;
        if (!k0 && k2 > P.kcut * P.kcut) continue;
        const double km = k0 ? 0.0 : std::sqrt(k2);
        // permuted (y, z, x) unit vector for e3nn's l = 1 harmonics
        const double kp[3] = {kv[1], kv[2], kv[0]};
        const double inv_n = km > 0 ? 1.0 / km : 0.0;
        float rec[KI] = {};
        rec[0] = (float)nl[e];
        rec[1] = (float)nl[e + 1];
        rec[2] = (float)nl[e + 2];
        rec[3] = (float)kv[0];
        rec[4] = (float)kv[1];
        rec[5] = (float)kv[2];
        rec[6] = k0 ? 0.0f : (float)(P.FC / k2);
        rec[7] = k0 ? 0.5f : 1.0f;
        {  // density basis (1 sigma): l = 0 real, l = 1 imaginary with phase -1
            const double ex = std::exp(-0.5 * km * km * P.sigma_d * P.sigma_d);
            const double f0 = P.p0d * ex * P.cl_d[0], f1 = P.p1d * km * ex * P.cl_d[1];
            rec[8] = (float)(f0 * y0);
            for (int m = 0; m < 3; ++m) rec[13 + m] = (float)(-f1 * y1c * kp[m] * inv_n);
        }
        for (int s = 0; s < 2; ++s) {  // feature basis, (sigma, m) order
            const double ex = std::exp(-0.5 * km * km * P.sigma_f[s] * P.sigma_f[s]);
            const double f0 = P.p0f[s] * ex * P.cl_f[s][0], f1 = P.p1f[s] * km * ex * P.cl_f[s][1];
            rec[16 + s * 4] = (float)(f0 * y0);
            for (int m = 0; m < 3; ++m) rec[24 + s * 4 + 1 + m] = (float)(-f1 * y1c * kp[m] * inv_n);
        }
        info.insert(info.end(), rec, rec + KI);
        ++K;
    }
    if (P.mesh) {
        if (!P.minv) CUDA_CHECK_THROW(cudaMalloc(&P.minv, 9 * sizeof(double)));
        P.K = K;
        double minv_m[9];
        for (int d = 0; d < 3; ++d)
            for (int j = 0; j < 3; ++j) minv_m[3 * d + j] = inv[3 * j + d];
        CUDA_CHECK_THROW(cudaMemcpy(P.minv, minv_m, sizeof(minv_m), cudaMemcpyHostToDevice));
        P.mesh->set_cell(c, inv, P.vol, nmax);
        if (P.ks_mode == 2) return true;  // auto: the direct sum's k-vectors too, for the timing and its pick
    }
    if (K > P.K_cap) {
        if (P.kinfo) cudaFree(P.kinfo);
        P.K_cap = K + K / 4 + 64;
        CUDA_CHECK_THROW(device_malloc(&P.kinfo, (size_t)P.K_cap * KI * sizeof(float)));
        if (P.SC) cudaFree(P.SC);
        if (P.SS) cudaFree(P.SS);
        if (P.dk) cudaFree(P.dk);
        P.SC = P.SS = nullptr;
        P.dk = nullptr;
        for (Impl::Step& s : P.steps) {
            if (s.AB) cudaFree(s.AB);
            if (s.SFq) cudaFree(s.SFq);
            s.AB = nullptr;
            s.SFq = nullptr;
        }
        CUDA_CHECK_THROW(device_malloc(&P.SC, (size_t)P.K_cap * 16 * sizeof(double)));
        CUDA_CHECK_THROW(device_malloc(&P.SS, (size_t)P.K_cap * 16 * sizeof(double)));
        CUDA_CHECK_THROW(device_malloc(&P.dk, (size_t)P.K_cap * 16 * sizeof(float)));
        for (Impl::Step& s : P.steps) {
            CUDA_CHECK_THROW(device_malloc(&s.AB, (size_t)P.K_cap * 32 * sizeof(float)));
            CUDA_CHECK_THROW(device_malloc(&s.SFq, (size_t)P.K_cap * 16 * sizeof(double)));
        }
    }
    if (!P.minv) CUDA_CHECK_THROW(cudaMalloc(&P.minv, 9 * sizeof(double)));
    P.K = K;
    CUDA_CHECK_THROW(cudaMemcpy(P.kinfo, info.data(), info.size() * sizeof(float), cudaMemcpyHostToDevice));
    double minv[9];
    for (int d = 0; d < 3; ++d)
        for (int j = 0; j < 3; ++j) minv[3 * d + j] = inv[3 * j + d];  // s = inv(cell)^T r
    CUDA_CHECK_THROW(cudaMemcpy(P.minv, minv, sizeof(minv), cudaMemcpyHostToDevice));
    // The cell changed, so every captured graph is stale: besides the buffers and the launch sizes (K), record()
    // passes the volume factors alpha = (2 pi)^3 / V and e_scale = V / (2 pi)^6 to its kernels by value. Reporting
    // only a changed K left the first cell's volume in the graph for small cell changes (NaCl 2x2x2, strain 3e-4:
    // 1e-6 eV/atom, 9e-5 eV/A, and an energy that no longer matched the stress).
    return true;
}

// Device bytes of the system's long-range buffers, for the memory plans: the per-atom ones (charges, potentials,
// features and their gradients, one set per SCF step), the zero slab, and the k-space ones, whose length follows the
// cell (a larger cell of the same density has as many k-vectors more as atoms).
size_t PolarLR::system_bytes() const {
    const Impl& P = *p_;
    const size_t per_k = (size_t)KI * sizeof(float) + 2 * 16 * sizeof(double) + 16 * sizeof(float) +
                         P.steps.size() * (32 * sizeof(float) + 16 * sizeof(double));
    return P.sys_bytes + P.rows_bytes + P.bwd_zero_bytes + (size_t)P.K_cap * per_k + (P.mesh ? P.mesh->bytes() : 0);
}

void PolarLR::free_system() {
    Impl& P = *p_;
    for (void* q : P.s_) cudaFree(q);
    P.s_.clear();
    P.sys_bytes = 0;
    P.rows_bytes = 0;
    P.rows_c = 0;
    if (P.bwd_zero_slab) cudaFree(P.bwd_zero_slab);
    P.bwd_zero_slab = nullptr;
    P.bwd_zero_bytes = 0;
    for (Impl::Step& s : P.steps) {
        if (s.AB) cudaFree(s.AB);
        if (s.SFq) cudaFree(s.SFq);
    }
    P.steps.clear();
    for (int l = 0; l < 3; ++l) P.Znf_cat[l] = nullptr;
    P.ga_p = nullptr;
    P.ga_eA = nullptr;
    P.h2_eA_buf = nullptr;
    P.h2_eA_cap = 0;
    P.free_ext();
    P.N = 0;
}

void PolarLR::alloc_system(int N) {
    free_system();
    Impl& P = *p_;
    const size_t n = (size_t)N, C = (size_t)P.C;
    // tiled-modes list 2 item 1: the per-row work of the SCF steps, the electron energy and their reverse in chunks
    // of rows_c rows (set_chunk); the whole system's buffers below are the charges, potentials, readout outputs and
    // the degree-l blocks fm / dfm
    P.rows_c = P.chunk_req > 0 && P.chunk_req < N ? P.chunk_req : N;
    const size_t nc = (size_t)P.rows_c;
    const bool chunked = P.rows_c < N;
    auto align256 = [](size_t b) { return (b + 255) & ~size_t(255); };
    size_t zbytes = align256(n * 8 * sizeof(float)) * 3 + align256(n * 16 * sizeof(float));
    for (int l = 0; l <= P.lmax; ++l) zbytes += align256(n * (2 * l + 1) * C * sizeof(float));
    CUDA_CHECK_THROW(device_malloc(&P.bwd_zero_slab, zbytes));
    P.bwd_zero_bytes = zbytes;
    char* zbase = static_cast<char*>(P.bwd_zero_slab);
    size_t zoff = 0;
    auto zalloc = [&](size_t floats) -> float* {
        float* q = reinterpret_cast<float*>(zbase + zoff);
        zoff += align256(floats * sizeof(float));
        return q;
    };
    // tiled-modes item 8: the per-atom bytes by kind (LOUP_DEBUG_PLAN=1)
    const char* dbg_e = std::getenv("LOUP_DEBUG_PLAN");
    const bool dbg = dbg_e && dbg_e[0] == '1';
    auto tot = [&] { return P.sys_bytes + P.rows_bytes; };
    size_t b_mark = tot(), b_l = 0, b_mlp = 0;
    P.fracu = reinterpret_cast<unsigned*>(P.sys(n * 3));
    P.qsrc = P.sys(n * 8);
    P.q0 = P.sys(n * 8);
    P.qfin = P.sys(n * 8);
    P.qt = P.sys(n * 4);
    P.f16 = P.sys(n * 16);
    const size_t b_kpart0 = tot();
    P.kpart = reinterpret_cast<double*>(P.sys(2 * (size_t)k_splits_max(N) * n * 16));
    const size_t b_kpart = tot() - b_kpart0;
    P.g16 = P.sys(n * 16);
    P.mderiv = P.mesh ? reinterpret_cast<double*>(P.sys(2 * n * PolarMesh::kDerivPerAtom * (size_t)P.n_rec))
                      : nullptr;
    P.dq = zalloc(n * 8);
    P.dq2 = zalloc(n * 8);
    P.dq0 = zalloc(n * 8);
    P.dpot = zalloc(n * 16);
    P.fx1 = P.sys(n * 16);
    P.fz2 = P.sys(n * 16);
    P.fk = P.sys(n * 2);
    P.dfk = P.sys(n * 10);
    P.dfx = P.sys(n * 16);
    const bool use_wnf_fwd = P.wnf_fwd_ready && !chunked;
    const bool use_wnf_bwd = P.wnf_bwd_ready && !chunked;
    const bool need_dZ = !use_wnf_bwd || (P.add_le && !P.le_schur_ok);
    const bool need_le_Z = P.add_le && !P.le_schur_ok;
    const bool need_nw = !P.quad_ro_fuse;
    b_mark = tot();
    for (int l = 0; l <= P.lmax; ++l) {
        P.fm[l] = P.sys(n * (2 * l + 1) * C);
        P.dfm[l] = zalloc(n * (2 * l + 1) * C);
        P.dZ[l] = need_dZ ? P.rsys(nc * (2 * l + 1) * C) : nullptr;
        P.dnw[l] = (need_nw && l <= 1) ? P.rsys(nc * (2 * l + 1) * C) : nullptr;
        P.Zq[l] = need_le_Z ? P.rsys(nc * (2 * l + 1) * C) : nullptr;
        P.Zv[l] = need_le_Z ? P.rsys(nc * (2 * l + 1) * C) : nullptr;
        P.Znf_cat[l] = use_wnf_fwd ? P.rsys(nc * (2 * l + 1) * (size_t)P.n_rec * C) : nullptr;
        if (!P.fold) {
            P.dmix[l] = P.rsys(nc * (2 * l + 1) * C);
            P.qu[l] = P.rsys(nc * (2 * l + 1) * C);
            P.vu[l] = P.rsys(nc * (2 * l + 1) * C);
        }
    }
    b_l = tot() - b_mark;
    P.dP = P.rsys(nc * C);
    P.dnl = std::any_of(P.upd.begin(), P.upd.end(), [](const Impl::Update& U) { return !U.tpo_fold; })
                ? P.rsys(nc * C)
                : nullptr;
    const bool any_unfolded_x0 =
        P.add_le || std::any_of(P.upd.begin(), P.upd.end(), [](const Impl::Update& U) { return !U.emb_fold; });
    P.dx0 = P.rsys(nc * (any_unfolded_x0 ? 2 * C : C));
    P.ds0 = P.rsys(nc * 64);
    P.dv1 = P.rsys(nc * 96);
    P.dout = P.sys(n * 10);
    b_mark = tot();
    P.mlp_d1 = P.rsys(nc * std::max<size_t>(P.max_mlp_w, 2 * C));
    P.mlp_d2 = P.rsys(nc * std::max<size_t>(P.max_mlp_w, 2 * C));
    const size_t nc_le = P.ga_s1_active ? std::min<size_t>(nc, (size_t)P.opt_gas1_nc) : nc;
    P.ga_p = P.ga_s1_active ? P.rsys(nc_le * 6 * C) : nullptr;
    P.ga_eA = (P.ga_s1_active && P.h2_row) ? reinterpret_cast<int8_t*>(P.rsys((nc_le + 255u) / 4u)) : nullptr;
    P.qin_le = P.sys(n * 8);
    P.lex0 = P.rsys(nc_le * 2 * C);
    P.le_e = P.le_mlp_fused_ok ? nullptr : P.sys(n);
    P.le_z.clear();
    P.le_act.clear();
    for (int k = 0; k < P.le_mlp.n; ++k) {
        const bool skip_le = P.le_mlp_fused_ok && k > 0;
        P.le_z.push_back(skip_le ? nullptr : P.rsys(nc_le * P.le_mlp.out[k]));
        P.le_act.push_back((!P.le_mlp_fused_ok && k < P.le_mlp.n - 1) ? P.rsys(nc_le * P.le_mlp.out[k]) : nullptr);
    }
    P.le_stat = P.le_mlp_fused_ok ? nullptr : P.rsys(nc_le * 2 * P.le_mlp.n);
    b_mlp = tot() - b_mark;
    if (P.h2_row && P.C != 128 && !chunked) {  // chunked: no row-exponent cache
        size_t need = 0;
        for (int l = 0; l <= P.lmax; ++l)
            need += (size_t)(P.L + 3) * align256(n * (size_t)(2 * l + 1));
        P.h2_eA_buf = reinterpret_cast<int8_t*>(P.sys((need + 3u) / 4u));
        P.h2_eA_cap = need;
    }
    {
        double* r = nullptr;
        CUDA_CHECK_THROW(cudaMalloc(&r, 8 * (2 * P.n_rec + 4) * sizeof(double)));
        P.s_.push_back(r);
        P.red = r;
        P.red0 = nullptr;
        if (P.q_target[0] != 0.0 || P.q_target[1] != 0.0) {
            const int nred0 = 8 * (2 * P.n_rec + 4);
            std::vector<double> h(nred0, 0.0);
            for (int u = 0; u <= P.n_rec; ++u) {  // the first constraint and one per SCF step
                h[8 * u] = -P.q_target[0];
                h[8 * u + 1] = -P.q_target[1];
            }
            double* r0 = nullptr;
            CUDA_CHECK_THROW(cudaMalloc(&r0, nred0 * sizeof(double)));
            P.s_.push_back(r0);
            CUDA_CHECK_THROW(cudaMemcpy(r0, h.data(), nred0 * sizeof(double), cudaMemcpyHostToDevice));
            P.red0 = r0;
        }
    }
    P.steps.resize(P.n_rec);
    const size_t b_shared = tot();
    for (int i = 0; i < P.n_rec; ++i) {
        Impl::Step& s = P.steps[i];
        const Impl::Update& U = P.upd[i];
        s.qin = P.sys(n * 8);
        s.qnew = P.sys(n * 8);
        s.pot = P.sys(n * 16);
        if (P.K_cap) {
            CUDA_CHECK_THROW(device_malloc(&s.AB, (size_t)P.K_cap * 32 * sizeof(float)));
            CUDA_CHECK_THROW(device_malloc(&s.SFq, (size_t)P.K_cap * 16 * sizeof(double)));
        }
        for (int l = 0; l <= P.lmax; ++l) {
            s.Z[l] = use_wnf_fwd ? nullptr : P.rsys(nc * (2 * l + 1) * C);
            if (!P.fold) s.mixed[l] = P.rsys(nc * (2 * l + 1) * C);
            if (l <= 1) {  // the readout reads nw_0 and nw_1 only
                s.P[l] = P.rsys(nc * C);
                s.nw[l] = need_nw ? P.rsys(nc * (2 * l + 1) * C) : nullptr;
            }
        }
        s.x0 = P.rsys(nc * (U.emb_fold ? C : 2 * C));
        s.z.clear();
        s.act.clear();
        for (int k = 0; k < U.mlp.n; ++k) {
            // folded (tpo_fold): the last layer's output nl is never formed; u_mlp_fused only needs z[0] and act[2]
            const bool need_z = U.u_mlp_fused_ok ? (k == 0) : (k < U.mlp.n - 1 || !U.tpo_fold);
            const bool need_a = U.u_mlp_fused_ok ? (k == U.mlp.n - 2) : (k < U.mlp.n - 1);
            s.z.push_back(need_z ? P.rsys(nc * U.mlp.out[k]) : nullptr);
            s.act.push_back(need_a ? P.rsys(nc * U.mlp.out[k]) : nullptr);
        }
        s.stat = U.u_mlp_fused_ok ? nullptr : P.rsys(nc * 2 * U.mlp.n);
        s.s0 = P.rsys(nc * 64);
        s.v1 = P.rsys(nc * 96);
        s.smid = P.rsys(nc * 64);
        s.vmid = P.rsys(nc * 96);
        s.out = P.sys(n * 10);
    }
    P.N = N;
    if (dbg && N > 0) {
        const double a = (double)N, step = P.n_rec ? (double)(tot() - b_shared) / P.n_rec / a : 0.0;
        if (chunked)
            std::fprintf(stderr, "polar long range in chunks of %d rows: %.0f B per atom whole, %.0f B per chunk row "
                         "(%.1f MB)\n", P.rows_c, (double)(P.sys_bytes + P.bwd_zero_bytes) / a,
                         (double)P.rows_bytes / P.rows_c, (double)P.rows_bytes / 1e6);
        else
            std::fprintf(stderr, "polar long range per atom: %.0f B rows (%.0f B the degree-l blocks "
                         "fm/dZ/dnw/Zq/Zv%s, %.0f B k-space partial sums, %.0f B MLP rows, %.0f B the rest), %.0f B "
                         "backward zero slab (dfm, dq, dpot), %d SCF steps x %.0f B; fixed %.1f MB (k-space and "
                         "mesh)\n",
                         (double)tot() / a, (double)b_l / a, P.fold ? "" : "/dmix/qu/vu", (double)b_kpart / a,
                         (double)b_mlp / a, (double)(b_shared - b_l - b_kpart - b_mlp) / a,
                         (double)P.bwd_zero_bytes / a, P.n_rec, step, (double)kspace_bytes() / 1e6);
    }
}

void PolarLR::record(cudaStream_t st, int N, const GemmFn& gemm_f32,
                     const std::function<void()>& fork_fn, const std::function<void(int)>& lane_fn,
                     const std::function<void()>& join_fn, const int* species, const double* pos64,
                     const std::vector<std::vector<float*>>& h, const std::vector<std::vector<float*>>& dh,
                     double* energy, double* forces, int compute_stress, double* virial,
                     const GemmH2RowFn& gemm_h2_row) {
    Impl& P = *p_;
    struct EAKey {
        const float* p;
        int K;
        bool operator==(const EAKey& o) const { return p == o.p && K == o.K; }
    };
    struct EAHash {
        size_t operator()(const EAKey& k) const {
            return std::hash<const void*>{}(k.p) ^ (size_t(k.K) * 2654435761u);
        }
    };
    std::unordered_map<EAKey, const int8_t*, EAHash> h_eA;
    int8_t* fm_eA[3] = {nullptr, nullptr, nullptr};
    int8_t* dfm_eA[3] = {nullptr, nullptr, nullptr};
    int8_t* dz_eA[3] = {nullptr, nullptr, nullptr};
    if (P.h2_row && gemm_h2_row && P.C != 128 && P.h2_eA_buf) {
        size_t off = 0;
        for (size_t t = 0; t < h.size(); ++t) {
            for (int l = 0; l < (int)h[t].size() && l <= P.lmax; ++l) {
                const float* hp = h[t][l];
                if (!hp || h_eA.count({hp, P.C})) continue;
                const int M = N * (2 * l + 1);
                if (M < P.h2_min_m) continue;
                const size_t sz = ((size_t)M + 255u) & ~255u;
                if (off + sz > P.h2_eA_cap) continue;
                int8_t* dst = P.h2_eA_buf + off;
                hgemm2_row_exp(M, P.C, hp, dst, st);
                h_eA[{hp, P.C}] = dst;
                off += sz;
            }
        }
        for (int l = 0; l <= P.lmax; ++l) {
            const size_t sz = ((size_t)(N * (2 * l + 1)) + 255u) & ~255u;
            if (off + 3 * sz <= P.h2_eA_cap) {
                fm_eA[l] = P.h2_eA_buf + off; off += sz;
                dfm_eA[l] = P.h2_eA_buf + off; off += sz;
                dz_eA[l] = P.h2_eA_buf + off; off += sz;
            }
        }
    }
    auto gemm = [&](bool transB, int M, int Nc, int Kc, float alpha, const float* A, int lda,
                    const float* B, int ldb, float beta, float* C_out, int ldc) {
        if (P.h2_row && gemm_h2_row && alpha == 1.0f && lda == Kc && ldc == Nc &&
            (transB ? ldb == Kc : ldb == Nc) && M >= P.h2_min_m && Nc >= 64 && Kc >= 64) {
            auto it = P.h2_map.find(B);
            if (it != P.h2_map.end()) {
                const auto& hw = it->second;
                void* panel = transB ? hw.BT : hw.B;
                float* pb = transB ? hw.pBT : hw.pB;
                if (panel && (transB ? (hw.rows == Nc && hw.cols == Kc) : (hw.rows == Kc && hw.cols == Nc))) {
                    const int8_t* cached = nullptr;
                    auto eit = h_eA.find({A, Kc});
                    if (eit != h_eA.end()) cached = eit->second;
                    gemm_h2_row(M, Nc, Kc, A, panel, pb, C_out, beta, cached);
                    return;
                }
            }
        }
        gemm_f32(transB, M, Nc, Kc, alpha, A, lda, B, ldb, beta, C_out, ldc);
    };
    if (!P.have_cell) throw std::runtime_error("polar: no cell set");
    const int C = P.C, lm = P.lmax, K = P.K;
    const float alpha = (float)(std::pow(TWO_PI, 3) / P.vol);
    const float beta = (float)(2.0 / std::pow(TWO_PI, 3));
    const float e_scale = (float)(P.vol / std::pow(TWO_PI, 6));
    const int nred = 8 * (2 * P.n_rec + 4);
    auto dimL = [](int l) { return 2 * l + 1; };
    auto fork = [&] { if (fork_fn) fork_fn(); };
    auto lane = [&](int k) { if (lane_fn) lane_fn(k); };
    auto join = [&] { if (join_fn) join_fn(); };
    if (P.red0) {
        CUDA_CHECK_THROW(cudaMemcpyAsync(P.red, P.red0, nred * sizeof(double), cudaMemcpyDeviceToDevice, st));
    } else {
        CUDA_CHECK_THROW(cudaMemsetAsync(P.red, 0, nred * sizeof(double), st));
    }
    double* red_f0 = P.red;                       // first fukui
    auto red_step = [&](int i) { return P.red + 8 * (1 + i); };
    frac_kernel<<<blocks_for(N), 256, 0, st>>>(N, pos64, P.minv, P.fracu);
    const int kc = k_chunk(N, K);
    const dim3 kgrid(blocks_for(N, 128), (unsigned)((K + kc - 1) / kc));

    const std::vector<float*>& hL = h[P.L - 1];
    // tiled-modes list 2 item 1: the per-row work in chunks of Nc rows (one chunk unless set_chunk); chunked, the
    // reverse of an SCF step recomputes its chunk's forward first (the SCF's global sums stay whole-system)
    const int Nc = P.rows_c > 0 && P.rows_c < P.N ? std::min(P.rows_c, N) : N;
    const bool chunked = Nc < N;
    auto rowp = [&](float* b, int r0, int l) { return b ? b + (size_t)r0 * dimL(l) * C : nullptr; };
    // ---------------- sources, mixer, and Fukui projection (independent across lanes); the first source GEMM that
    // runs initialises qsrc (the zero blocks' are skipped)
    bool src_none = true;
    for (int t = 0; t < P.L; ++t)
        for (int l = 0; l <= lm; ++l) src_none = src_none && P.src_zero[t][l];
    const bool use_src_fwd = P.opt_src_schur_fwd && P.all_src_schur_ok && !src_none;
    if (!use_src_fwd) {
        if (P.qsrc_bias)
            polar_gather_rows_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>(N, 8, species, P.qsrc_bias, P.qsrc);
        else if (src_none)
            CUDA_CHECK_THROW(cudaMemsetAsync(P.qsrc, 0, (size_t)N * 8 * sizeof(float), st));
    }
    if (P.fm0_bias)
        polar_gather_rows_kernel<<<blocks_for((int64_t)N * C), 256, 0, st>>>(N, C, species, P.fm0_bias, P.fm[0]);
    fork();
    bool src_first = (P.qsrc_bias == nullptr);
    for (int t = 0; t < P.L; ++t)
        for (int l = 0; l <= lm; ++l) {
            if (!use_src_fwd && !P.src_zero[t][l]) {
                lane(0);
                gemm(false, N, 8, dimL(l) * C, 1.0f, h[t][l], dimL(l) * C, P.src[t] + (size_t)P.off[l] * 8, 8,
                     src_first ? 0.0f : 1.0f, P.qsrc, 8);
                src_first = false;
            }
            lane(1 + l);
            const float fm_beta = (t == 0 && !(l == 0 && P.fm0_bias)) ? 0.0f : 1.0f;
            gemm(false, N * dimL(l), C, C, 1.0f, h[t][l], C, P.mix[t][l], C, fm_beta, P.fm[l], C);
        }
    if (use_src_fwd) {
        // Runs on main stream `st` concurrently with side-lane mix[t][l] and fk_W1 GEMMs (disjoint output P.qsrc).
        SrcSchurArgs sa{};
        sa.nL = P.L;
        for (int t = 0; t < P.L; ++t) {
            sa.h0[t] = h[t][0];
            sa.w0[t] = P.src_schur[t][0];
            if (lm >= 1) {
                sa.h1[t] = h[t][1];
                sa.w1[t] = P.src_schur[t][1];
            }
        }
        src_schur_fwd_kernel<<<(unsigned)((N + 15) / 16), 256, 0, st>>>(N, C, sa, P.qsrc_bias, species, P.qsrc);
    }
    lane(4);
    gemm(false, N, 16, C, 1.0f, hL[0], C, P.fk_W1, 16, 0.0f, P.fx1, 16);
    join();
    fk_fwd_kernel<<<blocks_for(N, 4), 128, 0, st>>>(N, P.fk_act, P.fx1, P.fk_Wm, P.fk_bm, P.fk_W2, P.fk_b2, P.fz2, P.fk);
    fukui_sums_kernel<<<blocks_for(N), 256, 0, st>>>(N, P.qsrc, P.fk, 2, red_f0);
    fukui_apply_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>(N, P.qsrc, P.fk, 2, red_f0, P.q0);
    // S118 (`mono`): the passes on the live channels only (the others written as 0), same sums
    const auto sf8 = P.mono ? &launch_sf<8, 2> : &launch_sf<8>;
    const auto sf4 = P.mono ? &launch_sf<4, 1> : &launch_sf<4>;
    const auto sf16 = P.mono ? &launch_sf<16, 4> : &launch_sf<16>;
    const auto feat_pass = P.mono ? &feat_pass_kernel<true> : &feat_pass_kernel<false>;
    const auto grad_pass_e = P.mono ? &grad_pass_kernel<1, false, true> : &grad_pass_kernel<1, false>;
    const auto grad_pass_f = P.mono ? &grad_pass_kernel<2, true, true> : &grad_pass_kernel<2, true>;
    auto features = [&](const float* q, double* SFq, float* AB, float* pot, int slot) {
        const float* f_ext = P.ext_active ? P.d_ext_f_raw : nullptr;
        if (P.use_mesh) {  // ERSTREAM_IDEAS.md item 1: the same raw features from the mesh
            P.mesh->features(st, N, P.fracu, q, P.f16, P.mderiv + (size_t)slot * PolarMesh::kDerivPerAtom * N);
            pot_fwd_kernel<<<blocks_for((int64_t)N * 16), 256, 0, st>>>(N, P.fc, P.f16, q, pot, f_ext);
            return;
        }
        double* SCq = SFq;
        double* SSq = SFq + (size_t)P.K_cap * 8;
        sf8(st, N, K, P.kinfo, P.fracu, q, SCq, SSq);
        feat_coef_kernel<<<blocks_for(K), 256, 0, st>>>(K, P.kinfo, alpha, beta, SCq, SSq, AB);
        feat_pass<<<kgrid, 128, 0, st>>>(N, K, kc, P.kinfo, P.fracu, AB, P.f16, P.kpart);
        if (kgrid.y > 1)
            k_reduce_kernel<<<blocks_for((int64_t)N * 16), 256, 0, st>>>(N, (int)kgrid.y, 16, 0, P.kpart, P.f16, 16,
                                                                          nullptr);
        pot_fwd_kernel<<<blocks_for((int64_t)N * 16), 256, 0, st>>>(N, P.fc, P.f16, q, pot, f_ext);
    };
    // the first n_run layers (n_run = m.n - 1: the hidden layers only, the last one folded into the next product)
    auto mlp_fwd = [&](const Impl::Mlp& m, int n_run, int n, const float* x, std::vector<float*>& z,
                       std::vector<float*>& act, float* stat, const float* b0_sp = nullptr,
                       const int* sp_r = nullptr) {
        const float* in = x;
        for (int k = 0; k < n_run; ++k) {
            gemm(false, n, m.out[k], m.in[k], 1.0f, in, m.in[k], m.W[k], m.out[k], 0.0f, z[k], m.out[k]);
            if (k < m.n - 1) {
                if (k == 0 && b0_sp) {
                    bias_sp_ln_silu_fwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(
                        n, m.out[k], b0_sp, sp_r, z[k], m.g[k], m.be[k], act[k], stat + (size_t)2 * n * k);
                } else {
                    bias_ln_silu_fwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(
                        n, m.out[k], m.b[k], z[k], m.g[k], m.be[k], act[k], stat + (size_t)2 * n * k);
                }
                in = act[k];
            } else {
                add_bias_kernel<<<blocks_for((int64_t)n * m.out[k]), 256, 0, st>>>(n, m.out[k], m.b[k], z[k],
                                                                                   m.out[k]);
            }
        }
    };
    // dz_top: gradient of z[k_top] (the last layer's output for k_top = m.n - 1; the last hidden layer's
    // pre-activation for k_top = m.n - 2, the last layer folded away); returns the gradient of the MLP input in dxout
    auto mlp_bwd = [&](const Impl::Mlp& m, int k_top, int n, const std::vector<float*>& z, const float* stat,
                       const float* dz_top, float* dxout) {
        // dz: gradient of layer k's output (pre-activation for k < n - 1). Each GEMM writes the scratch buffer that
        // does not hold its input; the LayerNorm-SiLU reverse then runs in place on it.
        const float* dz = dz_top;
        for (int k = k_top; k >= 0; --k) {
            float* dst = k > 0 ? (dz == P.mlp_d1 ? P.mlp_d2 : P.mlp_d1) : dxout;
            gemm(true, n, m.in[k], m.out[k], 1.0f, dz, m.out[k], m.W[k], m.out[k], 0.0f, dst, m.in[k]);
            if (k > 0) {
                ln_silu_bwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(n, m.out[k - 1], z[k - 1], m.g[k - 1],
                                                                     m.be[k - 1], stat + (size_t)2 * n * (k - 1), dst,
                                                                     dst);
                dz = dst;
            }
        }
    };

    const bool use_wnf_fwd = P.wnf_fwd_ready && !chunked;
    const bool use_wnf_bwd = P.wnf_bwd_ready && !chunked;
    if (P.h2_row && gemm_h2_row && P.C != 128 && !chunked && !use_wnf_fwd) {
        for (int l = 0; l <= lm; ++l) {
            const int M = N * dimL(l);
            if (M >= P.h2_min_m && fm_eA[l]) {
                hgemm2_row_exp(M, C, P.fm[l], fm_eA[l], st);
                h_eA[{P.fm[l], C}] = fm_eA[l];
            }
        }
    }
    if (use_wnf_fwd) {
        if (lm > 0) fork();
        for (int l = 0; l <= lm; ++l) {
            if (lm > 0) lane(l);
            gemm(false, N * dimL(l), P.n_rec * C, C, 1.0f, P.fm[l], C, P.Wnf_cat[l], P.n_rec * C, 0.0f,
                 P.Znf_cat[l], P.n_rec * C);
        }
        if (lm > 0) join();
    }
    auto launch_scf_schur_fwd = [&](int n, int znf_rs, int znf_off, const Impl::Update& U, const float* potr,
                                    const float* qinr, int r0, const float* z0, const float* z1, const float* z2,
                                    float* x0) {
        const int bdx = std::min(256, C);
        const dim3 gr((unsigned)((n + 15) / 16), (unsigned)((C + bdx - 1) / bdx));
        const float* emb_p = U.emb_fold ? nullptr : U.emb;
        const int x0_ld = U.emb_fold ? C : 2 * C;
        if (lm == 0)
            scf_schur_inv_fwd_kernel<0><<<gr, bdx, 0, st>>>(
                n, C, znf_rs, znf_off, U.schur_map, U.schur_w, potr, qinr, rowp(P.fm[0], r0, 0), nullptr, nullptr, z0,
                nullptr, nullptr, emb_p, species + r0, x0, x0_ld);
        else if (lm == 1)
            scf_schur_inv_fwd_kernel<1><<<gr, bdx, 0, st>>>(
                n, C, znf_rs, znf_off, U.schur_map, U.schur_w, potr, qinr, rowp(P.fm[0], r0, 0), rowp(P.fm[1], r0, 1),
                nullptr, z0, z1, nullptr, emb_p, species + r0, x0, x0_ld);
        else
            scf_schur_inv_fwd_kernel<2><<<gr, bdx, 0, st>>>(
                n, C, znf_rs, znf_off, U.schur_map, U.schur_w, potr, qinr, rowp(P.fm[0], r0, 0), rowp(P.fm[1], r0, 1),
                rowp(P.fm[2], r0, 2), z0, z1, z2, emb_p, species + r0, x0, x0_ld);
    };
    auto step_fwd = [&](int i, int r0, int n) {
        Impl::Step& s = P.steps[i];
        const Impl::Update& U = P.upd[i];
        const float* potr = s.pot + (size_t)r0 * 16;
        const float* qinr = s.qin + (size_t)r0 * 8;
        if (U.schur_ok) {
            if (use_wnf_fwd) {
                launch_scf_schur_fwd(n, P.n_rec * C, i * C, U, potr, qinr, r0, P.Znf_cat[0], P.Znf_cat[1],
                                     P.Znf_cat[2], s.x0);
            } else {
                if (lm > 0) fork();
                for (int l = 0; l <= lm; ++l) {
                    if (lm > 0) lane(l);
                    gemm(false, n * dimL(l), C, C, 1.0f, rowp(P.fm[l], r0, l), C, U.Wnf_dot[l], C, 0.0f, s.Z[l], C);
                }
                if (lm > 0) join();
                launch_scf_schur_fwd(n, C, 0, U, potr, qinr, r0, s.Z[0], s.Z[1], s.Z[2], s.x0);
            }
        } else {
            if (lm > 0) fork();
            for (int l = 0; l <= lm; ++l) {
                if (lm > 0) lane(l);
                float* sum = P.fold ? s.Z[l] : s.mixed[l];
                float b0 = 0.0f;
                if (!U.zpot[l]) {
                    const auto w = P.wref(P.fold ? U.Wpot_dot : U.Wpot, 16, l);
                    gemm(false, n, dimL(l) * C, 16, 1.0f, potr, 16, w.p, w.ld, 0.0f, sum, dimL(l) * C);
                    b0 = 1.0f;
                }
                if (!U.zq[l]) {
                    const auto w = P.wref(P.fold ? U.Wq_dot : U.Wq, 8, l);
                    gemm(false, n, dimL(l) * C, 8, 1.0f, qinr, 8, w.p, w.ld, b0, sum, dimL(l) * C);
                    b0 = 1.0f;
                }
                gemm(false, n * dimL(l), C, C, 1.0f, rowp(P.fm[l], r0, l), C, P.fold ? U.Wnf_dot[l] : U.Wnf[l], C, b0,
                     sum, C);
                if (!P.fold) gemm(true, n * dimL(l), C, C, 1.0f, s.mixed[l], C, U.dot[l], C, 0.0f, s.Z[l], C);
            }
            if (lm > 0) join();
            inv_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                n, C, lm, rowp(P.fm[0], r0, 0), rowp(P.fm[1], r0, 1), rowp(P.fm[2], r0, 2), s.Z[0], s.Z[1], s.Z[2],
                U.emb_fold ? nullptr : U.emb, species + r0, s.x0, U.emb_fold ? C : 2 * C);
        }
        const int lp = std::min(lm, 1);
        const float* b0_sp = U.emb_fold ? U.mlp_b0_sp : nullptr;
        if (U.tpo_fold) {
            if (U.u_mlp_fused_ok) {
                gemm(false, n, 64, U.mlp.in[0], 1.0f, s.x0, U.mlp.in[0], U.mlp.W[0], 64, 0.0f, s.z[0], 64);
                const int gr_u = (n + 15) / 16;
                u_mlp_mid_fwd_64_kernel<<<gr_u, 128, 0, st>>>(
                    n, b0_sp, species + r0, U.mlp.b[0], U.mlp.g[0], U.mlp.be[0], U.mlp.W[1], U.mlp.b[1], U.mlp.g[1],
                    U.mlp.be[1], U.mlp.W[2], U.mlp.b[2], U.mlp.g[2], U.mlp.be[2], s.z[0], s.act[2]);
            } else {
                mlp_fwd(U.mlp, U.mlp.n - 1, n, s.x0, s.z, s.act, s.stat, b0_sp, species + r0);
            }
            const int k = U.mlp.n - 2, H = U.mlp.out[k];
            if (lp > 0) fork();
            for (int l = 0; l <= lp; ++l) {
                if (lp > 0) lane(l);
                gemm(false, n, C, H, 1.0f, s.act[k], H, U.tpo_W[l], C, 0.0f, s.P[l], C);
            }
            if (lp > 0) join();
        } else {
            mlp_fwd(U.mlp, U.mlp.n, n, s.x0, s.z, s.act, s.stat, b0_sp, species + r0);
            const float* nl = s.z.back();
            if (lp > 0) fork();
            for (int l = 0; l <= lp; ++l) {
                if (lp > 0) lane(l);
                gemm(true, n, C, C, 1.0f, nl, C, U.tpo[l], C, 0.0f, s.P[l], C);
            }
            if (lp > 0) join();
        }
        if (P.quad_ro_fuse) {
            if (lm >= 1) {
                bcast_mul_ro_fwd_l0_kernel<64><<<(unsigned)((n + 31) / 32), 256, 0, st>>>(
                    n, C, rowp(P.fm[0], r0, 0), s.P[0], U.tpo_fold ? U.tpo_b[0] : nullptr, U.ro_W1[0], s.s0);
                bcast_mul_ro_fwd_l1_kernel<<<(unsigned)((n + 31) / 32), 256, 0, st>>>(
                    n, C, rowp(P.fm[1], r0, 1), s.P[1], U.tpo_fold ? U.tpo_b[1] : nullptr, U.ro_W1[1], s.v1);
            } else {
                bcast_mul_ro_fwd_l0_kernel<32><<<(unsigned)((n + 31) / 32), 256, 0, st>>>(
                    n, C, rowp(P.fm[0], r0, 0), s.P[0], U.tpo_fold ? U.tpo_b[0] : nullptr, U.ro_W1[0], s.s0);
            }
        } else {
            for (int l = 0; l <= lp; ++l)
                bcast_mul_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                    n, C, dimL(l), rowp(P.fm[l], r0, l), s.P[l], U.tpo_fold ? U.tpo_b[l] : nullptr, s.nw[l]);
            if (lm >= 1) fork();
            if (lm >= 1) lane(0);
            gemm(false, n, lm >= 1 ? 64 : 32, C, 1.0f, s.nw[0], C, U.ro_W1[0], 64, 0.0f, s.s0, 64);
            if (lm >= 1) {
                lane(1);
                gemm(false, n * 3, 32, C, 1.0f, s.nw[1], C, U.ro_W1[1], 32, 0.0f, s.v1, 32);
                join();
            }
        }
        if (U.ro_schur_ok)
            ro_fwd_schur_kernel<<<blocks_for(n, 4), 128, 0, st>>>(
                n, U.rc, lm >= 1, s.s0, s.v1, U.ro_Wm0, U.ro_bm, U.ro_Wm1, U.ro_W2_schur, U.ro_b2, s.smid, s.vmid,
                s.out + (size_t)r0 * 10);
        else
            ro_fwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(n, U.rc, lm >= 1, s.s0, s.v1, U.ro_Wm0, U.ro_bm, U.ro_Wm1,
                                                            U.ro_W2, U.ro_b2, s.smid, s.vmid, s.out + (size_t)r0 * 10);
    };
    // ---------------- SCF
    const float* qcur = P.q0;
    float* pot_last = nullptr;
    // After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 5-6: the mesh against the direct sum.
    // ERSTREAM_IDEAS.md item 1, LOUP_POLAR_KSPACE=auto: at a new size, outside stream capture, time one features pass
    // per path (a warm-up, then the best of three; the outputs are scratch the pass below overwrites) and keep the
    // faster path. LOUP_DEBUG_POLAR_KSPACE=1 prints the timings.
    if (P.ks_mode == 0 && P.mesh && (P.tuned_N != N || P.tuned_K != K)) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        CUDA_CHECK_THROW(cudaStreamIsCapturing(st, &cs));
        if (cs == cudaStreamCaptureStatusNone && !P.steps.empty() && P.steps[0].AB) {
            Impl::Step& s0 = P.steps[0];
            cudaEvent_t e0, e1;
            CUDA_CHECK_THROW(cudaEventCreate(&e0));
            CUDA_CHECK_THROW(cudaEventCreate(&e1));
            float best[2] = {1e30f, 1e30f};
            for (int side = 0; side < 2; ++side) {
                P.use_mesh = side == 1;
                features(P.q0, s0.SFq, s0.AB, s0.pot, 0);
                for (int r = 0; r < 3; ++r) {
                    CUDA_CHECK_THROW(cudaEventRecord(e0, st));
                    features(P.q0, s0.SFq, s0.AB, s0.pot, 0);
                    CUDA_CHECK_THROW(cudaEventRecord(e1, st));
                    CUDA_CHECK_THROW(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    CUDA_CHECK_THROW(cudaEventElapsedTime(&ms, e0, e1));
                    best[side] = std::min(best[side], ms);
                }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            P.use_mesh = best[1] < best[0];
            P.tuned_N = N;
            P.tuned_K = K;
            if (const char* d = std::getenv("LOUP_DEBUG_POLAR_KSPACE"); d && d[0] == '1')
                std::fprintf(stderr, "loupmd: POLAR k-space auto at %d atoms, %d k-vectors: direct %.3f ms, mesh %.3f ms "
                             "per features pass: %s\n", N, K, best[0], best[1], P.use_mesh ? "mesh" : "direct");
        }
    }
    for (int i = 0; i < P.n_rec; ++i) {
        Impl::Step& s = P.steps[i];
        if (qcur != s.qin)
            CUDA_CHECK_THROW(cudaMemcpyAsync(s.qin, qcur, (size_t)N * 8 * sizeof(float), cudaMemcpyDeviceToDevice, st));
        features(s.qin, s.SFq, s.AB, s.pot, i);
        for (int r0 = 0; r0 < N; r0 += Nc) step_fwd(i, r0, std::min(Nc, N - r0));
        // q_new = q_in + out[:8]; then the Fukui constraint with out[8:10]
        add8_to_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>(N, s.out, 10, s.qin, s.qnew);
        fukui_sums_kernel<<<blocks_for(N), 256, 0, st>>>(N, s.qnew, s.out + 8, 10, red_step(i));
        float* qnext = i + 1 < P.n_rec ? P.steps[i + 1].qin : P.qfin;
        fukui_apply_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>(N, s.qnew, s.out + 8, 10, red_step(i), qnext);
        qcur = qnext;
        pot_last = s.pot;
    }
    // ---------------- local electron energy (forward and reverse per chunk below, after the backward's zeroing)
    if (P.add_le)
        add8_to_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>(N, P.q0, 8, P.qfin, P.qin_le);
    // ---------------- Coulomb energy
    qtot_kernel<<<blocks_for((int64_t)N * 4), 256, 0, st>>>(N, P.qfin, P.qt, P.ext_active ? P.d_ext_phi : nullptr,
                                                            P.ext_active ? P.d_ext_grad : nullptr,
                                                            P.ext_active ? energy : nullptr);
    if (!P.use_mesh) {  // the mesh adds the energy in its reverse pass below
        sf4(st, N, K, P.kinfo, P.fracu, P.qt, P.SC, P.SS);
        energy_kernel<<<blocks_for(K), 256, 0, st>>>(K, P.kinfo, alpha, e_scale, P.SC, P.SS, energy);
    }

    // ================= backward
    // Coulomb: dqt -> dq (both spins), direct position gradient
    CUDA_CHECK_THROW(cudaMemsetAsync(P.bwd_zero_slab, 0, P.bwd_zero_bytes, st));
    if (P.use_mesh) {
        P.mesh->energy(st, N, P.fracu, P.qt, energy, P.dq2, forces, compute_stress ? virial : nullptr);
    } else {
        bwd_coef_kernel<<<blocks_for(K), 256, 0, st>>>(K, 1, 1, P.kinfo, alpha, beta, e_scale, nullptr, nullptr, P.SC, P.SS,
                                                       P.dk);
        if (compute_stress)
            lr_virial_kernel<<<blocks_for(K), 256, 0, st>>>(K, 1, P.kinfo, P.bc, alpha, beta, e_scale, P.SC, P.SS, nullptr,
                                                            nullptr, virial);
        grad_pass_e<<<kgrid, 128, 0, st>>>(N, K, kc, P.kinfo, P.fracu, P.qt, 4, P.dk, nullptr, nullptr, P.dq2, 8, forces,
                                           P.kpart);
        if (kgrid.y > 1)
            k_reduce_kernel<<<blocks_for((int64_t)N * 11), 256, 0, st>>>(N, (int)kgrid.y, 11, 4, P.kpart, P.dq2, 8, forces);
    }
    // After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 7 (ERSTREAM_IDEAS.md item 3): a Born pass adds
    // d mu_a / d qt (the positions' component a on the monopole, e_a on the dipole) to dE/dqt; the backward is linear in
    // its seeds, so its forces less a plain pass's are -d mu_a / dr through the charges and dipoles
    if (P.charge_seed)
        charge_seed_kernel<<<blocks_for((int64_t)N * 4), 256, 0, st>>>(N, P.charge_seed, P.dq2);
    if (P.ext_active)
        charge_seed_kernel<<<blocks_for((int64_t)N * 4), 256, 0, st>>>(N, P.d_ext_seed, P.dq2);
    // dq2[:, 0:4] holds dE/dqt: both spins get it
    spin_grad_kernel<<<blocks_for((int64_t)N * 4), 256, 0, st>>>(N, P.dq2, P.dq);
    // local electron energy, forward and reverse per chunk (dE/de = 1: its reverse needs its own forward only)
    if (P.add_le) {
        const int Nc_le = P.ga_s1_active ? std::min(Nc, P.opt_gas1_nc) : Nc;
        for (int r0 = 0; r0 < N; r0 += Nc_le) {
            const int n = std::min(Nc_le, N - r0);
            const float* qler = P.qin_le + (size_t)r0 * 8;
            const float* potl = pot_last + (size_t)r0 * 16;
            float* dq0r = P.dq0 + (size_t)r0 * 8;
            float* dpotr = P.dpot + (size_t)r0 * 16;
            if (P.ga_s1_active) {
                const int H_le = P.le_mlp.out[0];
                const int bdx = std::min(256, C);
                const dim3 gr((unsigned)((n + 15) / 16), (unsigned)((C + bdx - 1) / bdx));
                // l = 0 only into lex0 -> W0 -> le_z[0]
                le_schur_fwd_kernel<0><<<gr, bdx, 0, st>>>(
                    n, C, P.le_schur_map, P.le_schur_w, potl, qler, rowp(hL[0], r0, 0), nullptr, P.lex0);
                gemm(false, n, H_le, 2 * C, 1.0f, P.lex0, 2 * C, P.le_mlp.W[0], H_le, 0.0f, P.le_z[0], H_le);
                const bool emit_ga_eA = P.ga_eA != nullptr && P.opt_gas1_h2 && P.h2_row && gemm_h2_row && C == 512;
                if (emit_ga_eA) h_eA[{P.ga_p, 6 * C}] = P.ga_eA;
                for (int v = 0; v < P.L; ++v) {
                    if (!P.ga_M[v]) continue;
                    if (C == 512)
                        ga_s1_pack_p_512_kernel<<<(unsigned)n, 128, 0, st>>>(
                            n, P.le_schur_map, qler, potl, rowp(h[v][1], r0, 1), P.ga_p,
                            emit_ga_eA ? P.ga_eA : nullptr);
                    else
                        ga_s1_pack_p_kernel<<<gr, bdx, 0, st>>>(
                            n, C, P.le_schur_map, qler, potl, rowp(h[v][1], r0, 1), P.ga_p);
                    gemm(false, n, H_le, 6 * C, 1.0f, P.ga_p, 6 * C, P.ga_M[v], H_le, 1.0f, P.le_z[0], H_le);
                }
                float* dz0 = P.mlp_d1;
                if (P.le_mlp_fused_ok) {
                    le_mlp_fused_ad_128_kernel<<<(unsigned)((n + 15) / 16), 128, 0, st>>>(
                        n, P.le_z[0], P.le_mlp.b[0], P.le_mlp.g[0], P.le_mlp.be[0], P.le_mlp.W[1], P.le_W1T,
                        P.le_mlp.b[1], P.le_mlp.g[1], P.le_mlp.be[1], P.le_mlp.W[2], P.le_W2T, P.le_mlp.b[2],
                        P.le_mlp.g[2], P.le_mlp.be[2], P.le_mlp.W[3], P.le_mlp.b[3], energy, dz0);
                } else {
                    bias_ln_silu_fwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(
                        n, H_le, P.le_mlp.b[0], P.le_z[0], P.le_mlp.g[0], P.le_mlp.be[0], P.le_act[0], P.le_stat);
                    const float* in_k = P.le_act[0];
                    for (int k = 1; k < P.le_mlp.n; ++k) {
                        gemm(false, n, P.le_mlp.out[k], P.le_mlp.in[k], 1.0f, in_k, P.le_mlp.in[k], P.le_mlp.W[k],
                             P.le_mlp.out[k], 0.0f, P.le_z[k], P.le_mlp.out[k]);
                        if (k < P.le_mlp.n - 1) {
                            bias_ln_silu_fwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(
                                n, P.le_mlp.out[k], P.le_mlp.b[k], P.le_z[k], P.le_mlp.g[k], P.le_mlp.be[k],
                                P.le_act[k], P.le_stat + (size_t)2 * n * k);
                            in_k = P.le_act[k];
                        } else {
                            add_bias_kernel<<<blocks_for((int64_t)n * P.le_mlp.out[k]), 256, 0, st>>>(
                                n, P.le_mlp.out[k], P.le_mlp.b[k], P.le_z[k], P.le_mlp.out[k]);
                        }
                    }
                    sum_rows_kernel<<<blocks_for(n), 256, 0, st>>>(n, P.le_z.back(), energy);
                    fill_kernel<<<blocks_for(n), 256, 0, st>>>(n, 1.0f, P.dout);
                    const float* dz_cur = P.dout;
                    for (int k = P.le_mlp.n - 1; k >= 1; --k) {
                        float* dst = (dz_cur == P.mlp_d1) ? P.mlp_d2 : P.mlp_d1;
                        gemm(true, n, P.le_mlp.in[k], P.le_mlp.out[k], 1.0f, dz_cur, P.le_mlp.out[k], P.le_mlp.W[k],
                             P.le_mlp.out[k], 0.0f, dst, P.le_mlp.in[k]);
                        ln_silu_bwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(
                            n, P.le_mlp.out[k - 1], P.le_z[k - 1], P.le_mlp.g[k - 1], P.le_mlp.be[k - 1],
                            P.le_stat + (size_t)2 * n * (k - 1), dst, dst);
                        dz_cur = dst;
                    }
                    dz0 = const_cast<float*>(dz_cur);
                }
                // l = 0 backward: dz0 @ W0^T -> P.dx0 -> le_schur_bwd<0>
                gemm(true, n, 2 * C, H_le, 1.0f, dz0, H_le, P.le_mlp.W[0], H_le, 0.0f, P.dx0, 2 * C);
                const unsigned gr_b = (unsigned)((n + 15) / 16);
                le_schur_bwd_kernel<0><<<gr_b, 256, 0, st>>>(
                    n, C, P.le_schur_map, P.le_schur_w, potl, qler, P.dx0, rowp(hL[0], r0, 0), nullptr,
                    rowp(dh[P.L - 1][0], r0, 0), nullptr, dpotr, dq0r);
                // l = 1 backward: dz0 @ M_le[v]^T -> ga_p -> float4 scatter into dy_v[1], dq0, dpot
                for (int v = 0; v < P.L; ++v) {
                    if (!P.ga_M[v]) continue;
                    gemm(true, n, 6 * C, H_le, 1.0f, dz0, H_le, P.ga_M[v], H_le, 0.0f, P.ga_p, 6 * C);
                    if (C == 512)
                        ga_s1_scatter_dp_512_kernel<<<(unsigned)n, 128, 0, st>>>(
                            n, P.le_schur_map, qler, potl, rowp(h[v][1], r0, 1), P.ga_p,
                            rowp(dh[v][1], r0, 1), dq0r, dpotr);
                    else
                        ga_s1_scatter_dp_kernel<<<gr_b, 256, 0, st>>>(
                            n, C, P.le_schur_map, qler, potl, rowp(h[v][1], r0, 1), P.ga_p,
                            rowp(dh[v][1], r0, 1), dq0r, dpotr);
                }
            } else if (P.le_schur_ok) {
                const int lmax_le = std::max(P.le_lq, P.le_lv);
                const int bdx = std::min(256, C);
                const dim3 gr((unsigned)((n + 15) / 16), (unsigned)((C + bdx - 1) / bdx));
                if (lmax_le == 0)
                    le_schur_fwd_kernel<0><<<gr, bdx, 0, st>>>(
                        n, C, P.le_schur_map, P.le_schur_w, potl, qler, rowp(hL[0], r0, 0), nullptr, P.lex0);
                else
                    le_schur_fwd_kernel<1><<<gr, bdx, 0, st>>>(
                        n, C, P.le_schur_map, P.le_schur_w, potl, qler, rowp(hL[0], r0, 0), rowp(hL[1], r0, 1), P.lex0);
                if (P.le_mlp_fused_ok) {
                    gemm(false, n, 128, 2 * C, 1.0f, P.lex0, 2 * C, P.le_mlp.W[0], 128, 0.0f, P.le_z[0], 128);
                    le_mlp_fused_ad_128_kernel<<<(unsigned)((n + 15) / 16), 128, 0, st>>>(
                        n, P.le_z[0], P.le_mlp.b[0], P.le_mlp.g[0], P.le_mlp.be[0], P.le_mlp.W[1], P.le_W1T,
                        P.le_mlp.b[1], P.le_mlp.g[1], P.le_mlp.be[1], P.le_mlp.W[2], P.le_W2T, P.le_mlp.b[2],
                        P.le_mlp.g[2], P.le_mlp.be[2], P.le_mlp.W[3], P.le_mlp.b[3], energy, P.mlp_d1);
                    gemm(true, n, 2 * C, 128, 1.0f, P.mlp_d1, 128, P.le_mlp.W[0], 128, 0.0f, P.dx0, 2 * C);
                } else {
                    mlp_fwd(P.le_mlp, P.le_mlp.n, n, P.lex0, P.le_z, P.le_act, P.le_stat);
                    sum_rows_kernel<<<blocks_for(n), 256, 0, st>>>(n, P.le_z.back(), energy);
                    fill_kernel<<<blocks_for(n), 256, 0, st>>>(n, 1.0f, P.dout);
                    mlp_bwd(P.le_mlp, P.le_mlp.n - 1, n, P.le_z, P.le_stat, P.dout, P.dx0);
                }
                const unsigned gr_b = (unsigned)((n + 15) / 16);
                if (lmax_le == 0)
                    le_schur_bwd_kernel<0><<<gr_b, 256, 0, st>>>(
                        n, C, P.le_schur_map, P.le_schur_w, potl, qler, P.dx0, rowp(hL[0], r0, 0), nullptr,
                        rowp(dh[P.L - 1][0], r0, 0), nullptr, dpotr, dq0r);
                else
                    le_schur_bwd_kernel<1><<<gr_b, 256, 0, st>>>(
                        n, C, P.le_schur_map, P.le_schur_w, potl, qler, P.dx0, rowp(hL[0], r0, 0), rowp(hL[1], r0, 1),
                        rowp(dh[P.L - 1][0], r0, 0), rowp(dh[P.L - 1][1], r0, 1), dpotr, dq0r);
            } else {
                if (P.fold) {
                    fork();
                    for (int l = 0; l <= lm; ++l) {
                        lane(2 * l);
                        if (l <= P.le_lq) {
                            const auto w = P.wref(P.le_Wq_dot, 8, l);
                            gemm(false, n, dimL(l) * C, 8, 1.0f, qler, 8, w.p, w.ld, 0.0f, P.Zq[l], dimL(l) * C);
                        }
                        lane(2 * l + 1);
                        if (l <= P.le_lv) {
                            const auto w = P.wref(P.le_Wv_dot, 16, l);
                            gemm(false, n, dimL(l) * C, 16, 1.0f, potl, 16, w.p, w.ld, 0.0f, P.Zv[l], dimL(l) * C);
                        }
                    }
                    join();
                    add_bias_kernel<<<blocks_for((int64_t)n * C), 256, 0, st>>>(n, C, P.le_bq_dot, P.Zq[0], C);
                    add_bias_kernel<<<blocks_for((int64_t)n * C), 256, 0, st>>>(n, C, P.le_bv_dot, P.Zv[0], C);
                } else {
                    fork();
                    for (int l = 0; l <= lm; ++l) {
                        lane(2 * l);
                        if (l <= P.le_lq) {
                            const auto w = P.wref(P.le_Wq, 8, l);
                            gemm(false, n, dimL(l) * C, 8, 1.0f, qler, 8, w.p, w.ld, 0.0f, P.qu[l], dimL(l) * C);
                        }
                        lane(2 * l + 1);
                        if (l <= P.le_lv) {
                            const auto w = P.wref(P.le_Wv, 16, l);
                            gemm(false, n, dimL(l) * C, 16, 1.0f, potl, 16, w.p, w.ld, 0.0f, P.vu[l], dimL(l) * C);
                        }
                    }
                    join();
                    add_bias_kernel<<<blocks_for((int64_t)n * C), 256, 0, st>>>(n, C, P.le_bq, P.qu[0], C);
                    add_bias_kernel<<<blocks_for((int64_t)n * C), 256, 0, st>>>(n, C, P.le_bv, P.vu[0], C);
                    fork();
                    for (int l = 0; l <= lm; ++l) {
                        lane(2 * l);
                        if (l <= P.le_lq)
                            gemm(true, n * dimL(l), C, C, 1.0f, P.qu[l], C, P.le_dotq[l], C, 0.0f, P.Zq[l], C);
                        lane(2 * l + 1);
                        if (l <= P.le_lv)
                            gemm(true, n * dimL(l), C, C, 1.0f, P.vu[l], C, P.le_dotv[l], C, 0.0f, P.Zv[l], C);
                    }
                    join();
                }
                inv_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                    n, C, P.le_lq, rowp(hL[0], r0, 0), P.le_lq >= 1 ? rowp(hL[1], r0, 1) : nullptr,
                    P.le_lq >= 2 ? rowp(hL[2], r0, 2) : nullptr, P.Zq[0], P.Zq[1],
                    P.Zq[2], nullptr, species + r0, P.lex0);
                inv_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                    n, C, P.le_lv, rowp(hL[0], r0, 0), P.le_lv >= 1 ? rowp(hL[1], r0, 1) : nullptr,
                    P.le_lv >= 2 ? rowp(hL[2], r0, 2) : nullptr, P.Zv[0], P.Zv[1],
                    P.Zv[2], nullptr, species + r0, P.lex0 + C);
                if (P.le_mlp_fused_ok) {
                    gemm(false, n, 128, 2 * C, 1.0f, P.lex0, 2 * C, P.le_mlp.W[0], 128, 0.0f, P.le_z[0], 128);
                    le_mlp_fused_ad_128_kernel<<<(unsigned)((n + 15) / 16), 128, 0, st>>>(
                        n, P.le_z[0], P.le_mlp.b[0], P.le_mlp.g[0], P.le_mlp.be[0], P.le_mlp.W[1], P.le_W1T,
                        P.le_mlp.b[1], P.le_mlp.g[1], P.le_mlp.be[1], P.le_mlp.W[2], P.le_W2T, P.le_mlp.b[2],
                        P.le_mlp.g[2], P.le_mlp.be[2], P.le_mlp.W[3], P.le_mlp.b[3], energy, P.mlp_d1);
                    gemm(true, n, 2 * C, 128, 1.0f, P.mlp_d1, 128, P.le_mlp.W[0], 128, 0.0f, P.dx0, 2 * C);
                } else {
                    mlp_fwd(P.le_mlp, P.le_mlp.n, n, P.lex0, P.le_z, P.le_act, P.le_stat);
                    sum_rows_kernel<<<blocks_for(n), 256, 0, st>>>(n, P.le_z.back(), energy);
                    fill_kernel<<<blocks_for(n), 256, 0, st>>>(n, 1.0f, P.dout);
                    mlp_bwd(P.le_mlp, P.le_mlp.n - 1, n, P.le_z, P.le_stat, P.dout, P.dx0);
                }
                for (int l = 0; l <= lm; ++l) {
                    if (l <= P.le_lq && l <= P.le_lv && !P.fold) {
                        // Both Zq and Zv active in unfolded mode: merge dhL[l] RMW into one pass using qu[l]/vu[l] as dZq/dZv!
                        le_inv_bwd_merged_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                            n, C, dimL(l), P.dx0, rowp(hL[l], r0, l), P.Zq[l], P.Zv[l], rowp(dh[P.L - 1][l], r0, l),
                            P.qu[l], P.vu[l]);
                        gemm(false, n * dimL(l), C, C, 1.0f, P.qu[l], C, P.le_dotq[l], C, 0.0f, P.dmix[l], C);
                        const auto wq = P.wref(P.le_Wq, 8, l);
                        gemm(true, n, 8, dimL(l) * C, 1.0f, P.dmix[l], dimL(l) * C, wq.p, wq.ld, 1.0f, dq0r, 8);
                        gemm(false, n * dimL(l), C, C, 1.0f, P.vu[l], C, P.le_dotv[l], C, 0.0f, P.dmix[l], C);
                        const auto wv = P.wref(P.le_Wv, 16, l);
                        gemm(true, n, 16, dimL(l) * C, 1.0f, P.dmix[l], dimL(l) * C, wv.p, wv.ld, 1.0f, dpotr, 16);
                        continue;
                    }
                    if (l <= P.le_lq) {
                        inv_bwd_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                            n, C, dimL(l), P.dx0, 2 * C, rowp(hL[l], r0, l), P.Zq[l], rowp(dh[P.L - 1][l], r0, l), P.dZ[l]);
                        if (P.fold) {
                            const auto w = P.wref(P.le_Wq_dot, 8, l);
                            gemm(true, n, 8, dimL(l) * C, 1.0f, P.dZ[l], dimL(l) * C, w.p, w.ld, 1.0f, dq0r, 8);
                        } else {
                            gemm(false, n * dimL(l), C, C, 1.0f, P.dZ[l], C, P.le_dotq[l], C, 0.0f, P.dmix[l], C);
                            const auto w = P.wref(P.le_Wq, 8, l);
                            gemm(true, n, 8, dimL(l) * C, 1.0f, P.dmix[l], dimL(l) * C, w.p, w.ld, 1.0f, dq0r, 8);
                        }
                    }
                    if (l <= P.le_lv) {
                        inv_bwd_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                            n, C, dimL(l), P.dx0 + C, 2 * C, rowp(hL[l], r0, l), P.Zv[l], rowp(dh[P.L - 1][l], r0, l),
                            P.dZ[l]);
                        if (P.fold) {
                            const auto w = P.wref(P.le_Wv_dot, 16, l);
                            gemm(true, n, 16, dimL(l) * C, 1.0f, P.dZ[l], dimL(l) * C, w.p, w.ld, 1.0f, dpotr, 16);
                        } else {
                            gemm(false, n * dimL(l), C, C, 1.0f, P.dZ[l], C, P.le_dotv[l], C, 0.0f, P.dmix[l], C);
                            const auto w = P.wref(P.le_Wv, 16, l);
                            gemm(true, n, 16, dimL(l) * C, 1.0f, P.dmix[l], dimL(l) * C, w.p, w.ld, 1.0f, dpotr, 16);
                        }
                    }
                }
            }
        }
        // q_in(le) = qfin + q0
        axpy_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>((int64_t)N * 8, 1.0f, P.dq0, P.dq);
    }
    // SCF reverse: P.dq = dE/d q_{i+1}; P.dpot = dE/d pot_i (only from the electron energy for the last step)
    if (P.ext_active)
        CUDA_CHECK_THROW(cudaMemsetAsync(P.d_ext_g, 0, (size_t)N * 8 * sizeof(double), st));
    for (int i = P.n_rec - 1; i >= 0; --i) {
        Impl::Step& s = P.steps[i];
        const Impl::Update& U = P.upd[i];
        double* rs = red_step(i);
        // Fukui constraint reverse: dqnew, dout[8:10]
        fukui_bwd_sums_kernel<<<blocks_for(N), 256, 0, st>>>(N, P.dq, s.out + 8, 10, rs);
        fukui_bwd_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>(N, P.dq, s.out + 8, 10, rs, P.dq2, P.dout + 8);
        // q_new = q_in + out[:8]: dout[:8] = dqnew (assigned directly; fukui_bwd already set dout[8..9])
        add8_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>(N, P.dq2, 8, P.dout, 10, 1);
        for (int r0 = 0; r0 < N; r0 += Nc) {
            const int n = std::min(Nc, N - r0);
            if (chunked) step_fwd(i, r0, n);  // the chunk's forward state again
            float* dq2r = P.dq2 + (size_t)r0 * 8;
            float* dpotr = P.dpot + (size_t)r0 * 16;
            const float* doutr = P.dout + (size_t)r0 * 10;
            // readout reverse -> dnew
            if (U.ro_schur_ok)
                ro_bwd_schur_kernel<<<blocks_for(n, 4), 128, 0, st>>>(
                    n, U.rc, lm >= 1, s.s0, s.v1, U.ro_Wm0T, U.ro_Wm1T, U.ro_W2_schur, s.smid, s.vmid, doutr, P.ds0,
                    P.dv1);
            else
                ro_bwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(n, U.rc, lm >= 1, s.s0, s.v1, U.ro_Wm0T, U.ro_Wm1T,
                                                                U.ro_W2T, s.smid, s.vmid, doutr, P.ds0, P.dv1);
            float* dhid = P.mlp_d1;
            const int kh = U.mlp.n - 2, Hh = U.tpo_fold ? U.mlp.out[kh] : 0;
            if (P.quad_ro_fuse) {
                const dim3 gr_ro((unsigned)((n + 31) / 32), (unsigned)(C / 32));
                for (int l = 0; l <= std::min(lm, 1); ++l) {
                    if (l == 0) {
                        if (lm >= 1)
                            ro_bcast_mul_bwd_l0_kernel<64><<<gr_ro, 256, 0, st>>>(
                                n, C, P.ds0, U.ro_W1[0], rowp(P.fm[0], r0, 0), s.P[0],
                                U.tpo_fold ? U.tpo_b[0] : nullptr, rowp(P.dfm[0], r0, 0), P.dP);
                        else
                            ro_bcast_mul_bwd_l0_kernel<32><<<gr_ro, 256, 0, st>>>(
                                n, C, P.ds0, U.ro_W1[0], rowp(P.fm[0], r0, 0), s.P[0],
                                U.tpo_fold ? U.tpo_b[0] : nullptr, rowp(P.dfm[0], r0, 0), P.dP);
                    } else {
                        ro_bcast_mul_bwd_l1_kernel<<<gr_ro, 256, 0, st>>>(
                            n, C, P.dv1, U.ro_W1[1], rowp(P.fm[1], r0, 1), s.P[1],
                            U.tpo_fold ? U.tpo_b[1] : nullptr, rowp(P.dfm[1], r0, 1), P.dP);
                    }
                    if (U.tpo_fold)
                        gemm(true, n, Hh, C, 1.0f, P.dP, C, U.tpo_W[l], C, l == 0 ? 0.0f : 1.0f, dhid, Hh);
                    else
                        gemm(false, n, C, C, 1.0f, P.dP, C, U.tpo[l], C, l == 0 ? 0.0f : 1.0f, P.dnl, C);
                }
            } else {
                if (lm >= 1) fork();
                if (lm >= 1) lane(0);
                gemm(true, n, C, lm >= 1 ? 64 : 32, 1.0f, P.ds0, 64, U.ro_W1[0], 64, 0.0f, P.dnw[0], C);
                if (lm >= 1) {
                    lane(1);
                    gemm(true, n * 3, C, 32, 1.0f, P.dv1, 32, U.ro_W1[1], 32, 0.0f, P.dnw[1], C);
                    join();
                }
                for (int l = 0; l <= std::min(lm, 1); ++l) {
                    bcast_mul_bwd_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                        n, C, dimL(l), rowp(P.fm[l], r0, l), s.P[l], U.tpo_fold ? U.tpo_b[l] : nullptr, P.dnw[l],
                        rowp(P.dfm[l], r0, l), P.dP, C);
                    if (U.tpo_fold)
                        gemm(true, n, Hh, C, 1.0f, P.dP, C, U.tpo_W[l], C, l == 0 ? 0.0f : 1.0f, dhid, Hh);
                    else
                        gemm(false, n, C, C, 1.0f, P.dP, C, U.tpo[l], C, l == 0 ? 0.0f : 1.0f, P.dnl, C);
                }
            }
            float* dx0_dst = use_wnf_bwd ? s.x0 : P.dx0;
            const int dx0_ld = U.emb_fold ? C : 2 * C;
            if (U.tpo_fold) {
                if (U.u_mlp_fused_ok) {
                    const int gr_u = (n + 15) / 16;
                    u_mlp_mid_bwd_64_kernel<<<gr_u, 128, 0, st>>>(
                        n, s.z[0], U.mlp.g[0], U.mlp.be[0], U.mlp.W[1], U.u_W1T, U.mlp.b[1], U.mlp.g[1], U.mlp.be[1],
                        U.mlp.W[2], U.u_W2T, U.mlp.b[2], U.mlp.g[2], U.mlp.be[2], dhid, P.mlp_d2);
                    gemm(true, n, U.mlp.in[0], 64, 1.0f, P.mlp_d2, 64, U.mlp.W[0], 64, 0.0f, dx0_dst, U.mlp.in[0]);
                } else {
                    ln_silu_bwd_kernel<<<blocks_for(n, 4), 128, 0, st>>>(n, Hh, s.z[kh], U.mlp.g[kh], U.mlp.be[kh],
                                                                         s.stat + (size_t)2 * n * kh, dhid, dhid);
                    mlp_bwd(U.mlp, kh, n, s.z, s.stat, dhid, dx0_dst);
                }
            } else {
                mlp_bwd(U.mlp, U.mlp.n - 1, n, s.z, s.stat, P.dnl, dx0_dst);
            }
            if (U.schur_ok) {
                const float* potr = s.pot + (size_t)r0 * 16;
                const float* qinr = s.qin + (size_t)r0 * 8;
                const unsigned gr_b = (unsigned)((n + 15) / 16);
                if (use_wnf_bwd) {
                    if (lm == 0)
                        scf_schur_inv_bwd_kernel<0, true><<<gr_b, 256, 0, st>>>(
                            n, C, 0, 0, U.schur_map, U.schur_w, potr, qinr, dx0_dst, dx0_ld, rowp(P.fm[0], r0, 0),
                            nullptr, nullptr, nullptr, nullptr, nullptr, rowp(P.dfm[0], r0, 0), nullptr, nullptr,
                            nullptr, nullptr, nullptr, dpotr, dq2r);
                    else
                        scf_schur_inv_bwd_kernel<1, true><<<gr_b, 256, 0, st>>>(
                            n, C, 0, 0, U.schur_map, U.schur_w, potr, qinr, dx0_dst, dx0_ld, rowp(P.fm[0], r0, 0),
                            rowp(P.fm[1], r0, 1), nullptr, nullptr, nullptr, nullptr, rowp(P.dfm[0], r0, 0),
                            rowp(P.dfm[1], r0, 1), nullptr, nullptr, nullptr, nullptr, dpotr, dq2r);
                } else {
                    const int z_rs = use_wnf_fwd ? (P.n_rec * C) : C;
                    const int z_off = use_wnf_fwd ? (i * C) : 0;
                    const float* z0p = use_wnf_fwd ? P.Znf_cat[0] : s.Z[0];
                    const float* z1p = use_wnf_fwd ? P.Znf_cat[1] : s.Z[1];
                    const float* z2p = use_wnf_fwd ? P.Znf_cat[2] : s.Z[2];
                    const bool emit_dz_eA = P.opt_r1 && P.h2_row && gemm_h2_row && !chunked && dz_eA[0] != nullptr;
                    int8_t* ez0 = emit_dz_eA ? dz_eA[0] : nullptr;
                    int8_t* ez1 = (emit_dz_eA && lm >= 1) ? dz_eA[1] : nullptr;
                    int8_t* ez2 = (emit_dz_eA && lm >= 2) ? dz_eA[2] : nullptr;
                    if (lm == 0)
                        scf_schur_inv_bwd_kernel<0, false><<<gr_b, 256, 0, st>>>(
                            n, C, z_rs, z_off, U.schur_map, U.schur_w, potr, qinr, dx0_dst, dx0_ld,
                            rowp(P.fm[0], r0, 0), nullptr, nullptr, z0p, nullptr, nullptr, rowp(P.dfm[0], r0, 0),
                            nullptr, nullptr, P.dZ[0], nullptr, nullptr, dpotr, dq2r, ez0, nullptr, nullptr);
                    else if (lm == 1)
                        scf_schur_inv_bwd_kernel<1, false><<<gr_b, 256, 0, st>>>(
                            n, C, z_rs, z_off, U.schur_map, U.schur_w, potr, qinr, dx0_dst, dx0_ld,
                            rowp(P.fm[0], r0, 0), rowp(P.fm[1], r0, 1), nullptr, z0p, z1p, nullptr,
                            rowp(P.dfm[0], r0, 0), rowp(P.dfm[1], r0, 1), nullptr, P.dZ[0], P.dZ[1], nullptr, dpotr,
                            dq2r, ez0, ez1, nullptr);
                    else
                        scf_schur_inv_bwd_kernel<2, false><<<gr_b, 256, 0, st>>>(
                            n, C, z_rs, z_off, U.schur_map, U.schur_w, potr, qinr, dx0_dst, dx0_ld,
                            rowp(P.fm[0], r0, 0), rowp(P.fm[1], r0, 1), rowp(P.fm[2], r0, 2), z0p, z1p, z2p,
                            rowp(P.dfm[0], r0, 0), rowp(P.dfm[1], r0, 1), rowp(P.dfm[2], r0, 2), P.dZ[0], P.dZ[1],
                            P.dZ[2], dpotr, dq2r, ez0, ez1, ez2);
                    if (emit_dz_eA) {
                        for (int l = 0; l <= lm; ++l) h_eA[{P.dZ[l], C}] = dz_eA[l];
                    }
                    if (lm > 0) fork();
                    for (int l = 0; l <= lm; ++l) {
                        if (lm > 0) lane(l);
                        gemm(true, n * dimL(l), C, C, 1.0f, P.dZ[l], C, U.Wnf_dot[l], C, 1.0f, rowp(P.dfm[l], r0, l), C);
                    }
                    if (lm > 0) join();
                }
            } else {
                for (int l = 0; l <= lm; ++l)
                    inv_bwd_kernel<<<n, std::min(256, std::max(32, C / 4)), 0, st>>>(
                        n, C, dimL(l), dx0_dst, dx0_ld, rowp(P.fm[l], r0, l), s.Z[l], rowp(P.dfm[l], r0, l), P.dZ[l]);
                if (P.fold) {
                    fork();
                    for (int l = 0; l <= lm; ++l) {
                        lane(l);
                        gemm(true, n * dimL(l), C, C, 1.0f, P.dZ[l], C, U.Wnf_dot[l], C, 1.0f, rowp(P.dfm[l], r0, l), C);
                    }
                    lane(lm + 1);
                    for (int l = 0; l <= lm; ++l)
                        if (!U.zpot[l]) {
                            const auto w = P.wref(U.Wpot_dot, 16, l);
                            gemm(true, n, 16, dimL(l) * C, 1.0f, P.dZ[l], dimL(l) * C, w.p, w.ld, 1.0f, dpotr, 16);
                        }
                    lane(lm + 2);
                    for (int l = 0; l <= lm; ++l)
                        if (!U.zq[l]) {
                            const auto w = P.wref(U.Wq_dot, 8, l);
                            gemm(true, n, 8, dimL(l) * C, 1.0f, P.dZ[l], dimL(l) * C, w.p, w.ld, 1.0f, dq2r, 8);
                        }
                    join();
                } else {
                    if (lm > 0) fork();
                    for (int l = 0; l <= lm; ++l) {
                        if (lm > 0) lane(l);
                        gemm(false, n * dimL(l), C, C, 1.0f, P.dZ[l], C, U.dot[l], C, 0.0f, P.dmix[l], C);
                        gemm(true, n * dimL(l), C, C, 1.0f, P.dmix[l], C, U.Wnf[l], C, 1.0f, rowp(P.dfm[l], r0, l), C);
                    }
                    if (lm > 0) join();
                    fork();
                    for (int l = 0; l <= lm; ++l) {
                        lane(0);
                        if (!U.zpot[l]) {
                            const auto w = P.wref(U.Wpot, 16, l);
                            gemm(true, n, 16, dimL(l) * C, 1.0f, P.dmix[l], dimL(l) * C, w.p, w.ld, 1.0f, dpotr, 16);
                        }
                        lane(1);
                        if (!U.zq[l]) {
                            const auto w = P.wref(U.Wq, 8, l);
                            gemm(true, n, 8, dimL(l) * C, 1.0f, P.dmix[l], dimL(l) * C, w.p, w.ld, 1.0f, dq2r, 8);
                        }
                    }
                    join();
                }
            }
        }
        // pot = (features(q_in) - si(q_in)) / norms
        pot_bwd_kernel<<<blocks_for((int64_t)N * 2), 256, 0, st>>>(N, P.fc, P.dpot, P.g16, P.dq2,
                                                                   P.ext_active ? P.d_ext_g : nullptr);
        if (P.use_mesh) {
            P.mesh->features_bwd(st, N, P.fracu, s.qin, P.g16, P.mderiv + (size_t)i * PolarMesh::kDerivPerAtom * N,
                                 P.dq2, forces, compute_stress ? virial : nullptr);
        } else {
            sf16(st, N, K, P.kinfo, P.fracu, P.g16, P.SC, P.SS);
            // features_from_q again for rho is not needed: the backward coefficients take GA/GB only
            bwd_coef_kernel<<<blocks_for(K), 256, 0, st>>>(K, 2, 0, P.kinfo, alpha, beta, e_scale, P.SC, P.SS, nullptr,
                                                           nullptr, P.dk);
            if (compute_stress)
                lr_virial_kernel<<<blocks_for(K), 256, 0, st>>>(K, 0, P.kinfo, P.bc, alpha, beta, e_scale, s.SFq,
                                                                s.SFq + (size_t)P.K_cap * 8, P.SC, P.SS, virial);
            grad_pass_f<<<kgrid, 128, 0, st>>>(N, K, kc, P.kinfo, P.fracu, s.qin, 8, P.dk, P.g16, s.AB, P.dq2, 8, forces,
                                               P.kpart);
            if (kgrid.y > 1)
                k_reduce_kernel<<<blocks_for((int64_t)N * 11), 256, 0, st>>>(N, (int)kgrid.y, 11, 8, P.kpart, P.dq2, 8,
                                                                              forces);
        }
        // dq_in -> becomes dE/d q_{i} for the step before
        CUDA_CHECK_THROW(cudaMemcpyAsync(P.dq, P.dq2, (size_t)N * 8 * sizeof(float), cudaMemcpyDeviceToDevice, st));
        if (i > 0) CUDA_CHECK_THROW(cudaMemsetAsync(P.dpot, 0, (size_t)N * 16 * sizeof(float), st));
    }
    // Component 3: deferred backward Wnf_dot^T sink collapse across all n_rec steps into one batched GEMM per l.
    // Runs pack_dz_cat_and_dfm on `st` BEFORE fork() so side-stream GEMM lanes wait on its completion.
    if (use_wnf_bwd) {
        const int dx0_ld = P.upd[0].emb_fold ? C : 2 * C;
        const bool emit_znf_eA = P.opt_r1 && P.h2_row && gemm_h2_row && !chunked && dz_eA[0] != nullptr;
        for (int l = 0; l <= lm; ++l) {
            const int d = dimL(l);
            const int64_t n4 = (int64_t)N * d * (C >> 2);
            if (P.n_rec == 2 && P.opt_r1 && C == 512) {
                int8_t* ezl = emit_znf_eA ? dz_eA[l] : nullptr;
                pack_dz_cat_and_dfm_2_tiled_512_kernel<<<(unsigned)N, 128, 0, st>>>(
                    N, d, dx0_ld, l <= 1, P.fm[l], P.steps[0].x0, P.steps[1].x0, P.Znf_cat[l], P.dfm[l], ezl);
                if (ezl) h_eA[{P.Znf_cat[l], P.n_rec * C}] = ezl;
            } else if (P.n_rec == 2) {
                pack_dz_cat_and_dfm_2_kernel<<<blocks_for(n4), 256, 0, st>>>(
                    N, C, d, dx0_ld, l <= 1, P.fm[l], P.steps[0].x0, P.steps[1].x0, P.Znf_cat[l], P.dfm[l]);
            } else {
                Ptrs8 dx0s{};
                for (int i = 0; i < P.n_rec; ++i) dx0s.p[i] = P.steps[i].x0;
                pack_dz_cat_and_dfm_kernel<<<blocks_for(n4), 256, 0, st>>>(
                    N, C, d, P.n_rec, dx0_ld, l <= 1, P.fm[l], dx0s, P.Znf_cat[l], P.dfm[l]);
            }
        }
        if (lm > 0) fork();
        for (int l = 0; l <= lm; ++l) {
            if (lm > 0) lane(l);
            const int d = dimL(l);
            gemm(true, N * d, C, P.n_rec * C, 1.0f, P.Znf_cat[l], P.n_rec * C, P.Wnf_cat[l], P.n_rec * C, 1.0f,
                 P.dfm[l], C);
        }
        if (lm > 0) join();
    }
    if (P.ext_active)
        ext_adjoint_force_kernel<<<blocks_for(N), 256, 0, st>>>(
            N, P.ext_c0[0], P.ext_c0[1], P.ext_c1[0], P.ext_c1[1], P.ext_has_hess ? 1 : 0,
            P.qt, P.d_ext_g, P.d_ext_grad, P.d_ext_hess, P.d_ext_dphi, P.d_ext_dgrad, forces);
    // q_0 (after the first Fukui constraint) also feeds the electron energy
    axpy_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>((int64_t)N * 8, 1.0f, P.dq0, P.dq);
    // first Fukui constraint reverse
    CUDA_CHECK_THROW(cudaMemsetAsync(red_f0 + 4, 0, 2 * sizeof(double), st));
    fukui_bwd_sums_kernel<<<blocks_for(N), 256, 0, st>>>(N, P.dq, P.fk, 2, red_f0);
    fukui_bwd_kernel<<<blocks_for((int64_t)N * 8), 256, 0, st>>>(N, P.dq, P.fk, 2, red_f0, P.dq2, P.dfk);
    fk_bwd_kernel<<<blocks_for(N, 4), 128, 0, st>>>(N, P.fk_act, P.fx1, P.fk_Wm, P.fk_W2, P.fz2, P.dfk, P.dfx);
    if (P.h2_row && gemm_h2_row && P.C != 128 && P.L > 1) {
        for (int l = 0; l <= lm; ++l) {
            const int M = N * dimL(l);
            if (M >= P.h2_min_m && dfm_eA[l]) {
                hgemm2_row_exp(M, C, P.dfm[l], dfm_eA[l], st);
                h_eA[{P.dfm[l], C}] = dfm_eA[l];
            }
        }
    }
    // sources and mixer backward (+ fk_W1^T merged with src_schur_bwd on (L - 1, 0) when T1 bwd enabled).
    // Note: direct CUDA kernels run on `st`, so launch them BEFORE fork() (fork() syncs lanes to `st` -> zero race!).
    const bool use_src_bwd = P.opt_src_schur_bwd && P.all_src_schur_ok;
    if (use_src_bwd) {
        const int bdx_sb = std::min(256, C);
        const dim3 gr_sb((unsigned)((N + 15) / 16), (unsigned)((C + bdx_sb - 1) / bdx_sb));
        for (int t = 0; t < P.L; ++t)
            for (int l = 0; l <= lm; ++l) {
                if (l == 0 && t == P.L - 1) {
                    src_fk_bwd_l0_kernel<<<gr_sb, bdx_sb, 0, st>>>(
                        N, C, P.dq2, P.src_schur[t][0], P.dfx, P.fk_W1T, dh[t][0]);
                } else if (!P.src_zero[t][l]) {
                    if (l == 0)
                        src_schur_bwd_l0_kernel<<<gr_sb, bdx_sb, 0, st>>>(N, C, P.dq2, P.src_schur[t][0], dh[t][0]);
                    else if (l == 1)
                        src_schur_bwd_l1_kernel<<<gr_sb, bdx_sb, 0, st>>>(N, C, P.dq2, P.src_schur[t][1], dh[t][1]);
                }
            }
    }
    fork();
    for (int t = 0; t < P.L; ++t)
        for (int l = 0; l <= lm; ++l) {
            lane(t * (lm + 1) + l);
            if (!use_src_bwd && !P.src_zero[t][l])
                gemm(true, N, dimL(l) * C, 8, 1.0f, P.dq2, 8, P.src[t] + (size_t)P.off[l] * 8, 8, 1.0f, dh[t][l],
                     dimL(l) * C);
            gemm(true, N * dimL(l), C, C, 1.0f, P.dfm[l], C, P.mix[t][l], C, 1.0f, dh[t][l], C);
        }
    if (!use_src_bwd) {
        lane((P.L - 1) * (lm + 1));
        gemm(true, N, C, 16, 1.0f, P.dfx, 16, P.fk_W1, 16, 1.0f, dh[P.L - 1][0], C);
    }
    join();
}

}  // namespace loup
