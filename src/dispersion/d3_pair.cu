// Real-space two-body D3 (plan task S6-D04; design docs/design/dispersion.md; the S6-D02 bake-off's variant 1).
//
// Method (Grimme, Antony, Ehrlich, Krieg 2010; Grimme, Ehrlich, Goerigk 2011; Smith et al. 2016 for the modified
// dampings): coordination numbers CN_i = sum_j 1 / (1 + exp(-k1 (rco_ij / r_ij - 1))) within cn_cut; per atom the
// normalised Gaussian weights of its reference CNs, w_ia = exp(-k3 (CN_i - CNref_a)^2) / sum; C6_ij = sum_ab w_ia
// w_jb C6ref_ab; C8 = 3 C6 Q_i Q_j. E = -sum_{i<j} (s6 C6 g6(r) + s8 C8 g8(r)) S(r), with
//   BJ, BJM:   g_n = 1 / (r^n + f^n),  f = a1 sqrt(3 Q_i Q_j) + a2
//   zero:      g_n = d_n / r^n,  d_n = 1 / (1 + 6 (rs_n R0_ij / r)^alpha_n)
//   zerom:     g_n = d_n / r^n,  d_n = 1 / (1 + 6 (r / (rs_n R0_ij) + beta R0_ij)^-alpha_n)
// alpha_6 = alpha, alpha_8 = alpha + 2, and S(r) = 1, or with smoothing a quintic switch from 1 at cut - w to 0 at
// cut. Forces: the direct r-derivative, then the CN chain rule dE/dCN_i dCN_i/dr in a third pass.
//
// Layout: atoms sorted by bin of a grid in fractional coordinates; one warp per receiver walks the rows of bins
// within reach, a bin offset o along an axis being bin (b + o) mod nb at image floor((b + o) / nb), so every (atom,
// image) pair within the cutoff is visited once even when the cutoff exceeds the cell. The grid's bin counts are
// fixed by prepare(); the cell, its inverse and the reach are computed on the device at every evaluation, so a
// captured evaluation stays exact when the cell changes. Pair arithmetic in float32 on relative vectors, sums in
// float64. Units inside: bohr and hartree.
#include "dispersion/term.hpp"
#include "loupmd.h"

#if !defined(LOUP_HIP)
#include <cub/cub.cuh>
#endif
#include <dlfcn.h>

#include "pme_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace loup::dispersion {
namespace {

constexpr int MAXREF = kMaxRef;
constexpr int WSTRIDE = 8;       // per-atom weight row: a float4 and one more
constexpr int WPB = 4;           // warps per block in the walking kernels
constexpr int MAXBINS = 64;      // per axis
#ifndef D3_FLUSH
#define D3_FLUSH 32              // pairs per lane summed in float32 before they go to the float64 totals
#endif
constexpr double BOHR = 0.529177210903;          // A
constexpr double HARTREE = 27.211386245988;      // eV
constexpr float K1 = 16.0f, K3 = 4.0f;

struct Grid {
    int nb[3];
    int reach[3];       // bins along each axis that cover rmax
    float hb[3];        // the bins' heights (bohr): a pass with a shorter cutoff walks fewer
    float cell[9];      // rows, bohr
    double inv[9];      // inverse of the cell in bohr
    double vol;         // bohr^3
};

struct PairParams {
    float s6, s8, a1, a2, rs6, rs8, alpha6, alpha8, beta;
    float cut2, cn_cut2, cn_force_cut2;
    float sw_on, sw_on2, sw_width, inv_sw_width;      // switch on [sw_on, sw_on + sw_width]; width 0: none
    float ew_b2;                // the split sum's beta^2 (1/bohr^2): the pair kernel subtracts the smooth part; 0: none
    float ew_b6_6, ew_b8_24, ew_b10_120, ew_b12_720, ew_b10, ew_b14;
    float inv_rc_cn2;           // 1 / rc_cn^2 for spectral-CN core polynomial subtraction
    float lam6[4];              // top-4 C6ref eigenvalues for consistent SR subtraction
    float lam12[2];             // top-2 M12 eigenvalues for consistent SR BJ-r^-12 subtraction
    int has_r12;                // 1 when BJ-r^-12 split is active (r12 > 0), else 0
};

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("D3: ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + \
                             std::to_string(__LINE__)); } while (0)

__device__ __forceinline__ double warp_sum(double v) {
    for (int o = 16; o; o >>= 1) v += loup_shfl_xor32(v, o);
    return v;
}

// One thread: the cell in bohr, its inverse, and how many bins along each axis cover rmax.
__global__ void grid_kernel(const double* __restrict__ cell_A, int nb0, int nb1, int nb2, double rmax,
                            Grid* __restrict__ g) {
    double c[9];
    for (int k = 0; k < 9; ++k) c[k] = cell_A[k] / BOHR;
    const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                       c[2] * (c[3] * c[7] - c[4] * c[6]);
    double inv[9];
    inv[0] = (c[4] * c[8] - c[5] * c[7]) / det; inv[1] = (c[2] * c[7] - c[1] * c[8]) / det;
    inv[2] = (c[1] * c[5] - c[2] * c[4]) / det; inv[3] = (c[5] * c[6] - c[3] * c[8]) / det;
    inv[4] = (c[0] * c[8] - c[2] * c[6]) / det; inv[5] = (c[2] * c[3] - c[0] * c[5]) / det;
    inv[6] = (c[3] * c[7] - c[4] * c[6]) / det; inv[7] = (c[1] * c[6] - c[0] * c[7]) / det;
    inv[8] = (c[0] * c[4] - c[1] * c[3]) / det;
    const int nb[3] = {nb0, nb1, nb2};
    for (int ax = 0; ax < 3; ++ax) {
        const double* u = c + 3 * ((ax + 1) % 3);
        const double* w = c + 3 * ((ax + 2) % 3);
        const double cx = u[1] * w[2] - u[2] * w[1], cy = u[2] * w[0] - u[0] * w[2], cz = u[0] * w[1] - u[1] * w[0];
        const double h = fabs(det) / sqrt(cx * cx + cy * cy + cz * cz);       // the cell's height along ax
        g->nb[ax] = nb[ax];
        g->reach[ax] = (int)ceil(rmax / (h / nb[ax]) * (1.0 + 1e-6));        // float32 pair vectors: a margin
        g->hb[ax] = (float)(h / nb[ax]);
    }
    for (int k = 0; k < 9; ++k) { g->cell[k] = (float)c[k]; g->inv[k] = inv[k]; }
    g->vol = fabs(det);
}

// Per atom: wrap into the cell, its bin, its wrapped position (bohr).
__global__ void wrap_kernel(int n, const double* __restrict__ pos_A, const Grid* __restrict__ gp,
                            float3* __restrict__ pw, int* __restrict__ bin_of) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Grid& g = *gp;
    const double x = pos_A[3 * i] / BOHR, y = pos_A[3 * i + 1] / BOHR, z = pos_A[3 * i + 2] / BOHR;
    double f[3] = {x * g.inv[0] + y * g.inv[3] + z * g.inv[6], x * g.inv[1] + y * g.inv[4] + z * g.inv[7],
                   x * g.inv[2] + y * g.inv[5] + z * g.inv[8]};
    int b[3];
    for (int a = 0; a < 3; ++a) {
        f[a] -= floor(f[a]);
        if (f[a] >= 1.0) f[a] = 0.0;
        b[a] = min((int)(f[a] * g.nb[a]), g.nb[a] - 1);
    }
    bin_of[i] = (b[0] * g.nb[1] + b[1]) * g.nb[2] + b[2];
    // the wrapped Cartesian position from the float64 fractional one
    double cx = 0, cy = 0, cz = 0;
    for (int a = 0; a < 3; ++a) {
        cx += f[a] * (double)g.cell[3 * a];
        cy += f[a] * (double)g.cell[3 * a + 1];
        cz += f[a] * (double)g.cell[3 * a + 2];
    }
    pw[i] = make_float3((float)cx, (float)cy, (float)cz);
}

// starts[b] = first sorted index of bin b; starts[nbins] = n
__global__ void bin_start_kernel(int n, int nbins, const int* __restrict__ keys, int* __restrict__ starts) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k > n) return;
    const int prev = k == 0 ? -1 : keys[k - 1];
    const int cur = k == n ? nbins : keys[k];
    for (int b = prev + 1; b <= cur; ++b) starts[b] = k;
}

__global__ void gather_kernel(int n, const float3* __restrict__ pw, const int* __restrict__ sp,
                              const int* __restrict__ order, float4* __restrict__ ps) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const int a = order[k];
    const float3 p = pw[a];
    ps[k] = make_float4(p.x, p.y, p.z, __int_as_float(sp[a]));
}

// Walk the rows of bins around sorted atom k (in bin `home`); fn(j, species_j, dx, dy, dz, r2) for each (atom,
// image) within cut2 other than k itself.
template <typename F>
__device__ __forceinline__ void walk_rows(int k, int home, const float4* __restrict__ ps,
                                          const int* __restrict__ bin_start, const Grid& g, float cut2, int lane,
                                          F&& fn) {
    const float4 pi = ps[k];
    const int nb0 = g.nb[0], nb1 = g.nb[1], nb2 = g.nb[2];
    const int bz = home % nb2, by = (home / nb2) % nb1, bx = home / (nb1 * nb2);
    int rc_[3];
    const float rcut = sqrtf(cut2);
    for (int a = 0; a < 3; ++a)
        rc_[a] = min(g.reach[a], (int)ceilf(rcut / g.hb[a] * (1.0f + 1e-5f)));
    // The column of bins (tx, ty, *) is the line C + u e2 thickened by its cross-section (radius rx); a bin tz holds
    // u in [tz, tz + 1]. Columns whose line is farther than rcut + rx are skipped, and each column's z range is cut to
    // the chord |u - u0| <= sqrt((rcut + rx)^2 - d_perp^2) / |e2|, one bin of margin each side (status 6.33).
    const float e0x = g.cell[0] / nb0, e0y = g.cell[1] / nb0, e0z = g.cell[2] / nb0;
    const float e1x = g.cell[3] / nb1, e1y = g.cell[4] / nb1, e1z = g.cell[5] / nb1;
    const float e2x = g.cell[6] / nb2, e2y = g.cell[7] / nb2, e2z = g.cell[8] / nb2;
    const float e2n2 = e2x * e2x + e2y * e2y + e2z * e2z, ie2n = rsqrtf(e2n2);
    const float pxp = e0x + e1x, pyp = e0y + e1y, pzp = e0z + e1z, pxm = e0x - e1x, pym = e0y - e1y, pzm = e0z - e1z;
    const float rx = 0.5f * sqrtf(fmaxf(pxp * pxp + pyp * pyp + pzp * pzp, pxm * pxm + pym * pym + pzm * pzm));
    const float R = (rcut + rx) * (1.0f + 1e-4f) + 1e-3f, R2 = R * R;
    for (int ox = -rc_[0]; ox <= rc_[0]; ++ox) {
        const int tx = bx + ox, ix = (tx % nb0 + nb0) % nb0, sx = (tx - ix) / nb0;
        for (int oy = -rc_[1]; oy <= rc_[1]; ++oy) {
            const int ty = by + oy, iy = (ty % nb1 + nb1) % nb1, sy = (ty - iy) / nb1;
            const float cx = (tx + 0.5f) * e0x + (ty + 0.5f) * e1x - pi.x;
            const float cy = (tx + 0.5f) * e0y + (ty + 0.5f) * e1y - pi.y;
            const float cz = (tx + 0.5f) * e0z + (ty + 0.5f) * e1z - pi.z;
            const float u0 = -(cx * e2x + cy * e2y + cz * e2z) / e2n2;       // the atom's parameter on the line
            const float px = cx + u0 * e2x, py = cy + u0 * e2y, pz = cz + u0 * e2z;
            const float dp2 = px * px + py * py + pz * pz;
            if (dp2 > R2) continue;
            const float half = sqrtf(R2 - dp2) * ie2n;
            const int zlo = max(bz - rc_[2], (int)floorf(u0 - half) - 1);
            const int zhi = min(bz + rc_[2], (int)floorf(u0 + half) + 1);
            int tz = zlo;
            while (tz <= zhi) {
                const int iz = (tz % nb2 + nb2) % nb2, sz = (tz - iz) / nb2;
                const int len = min(zhi - tz, nb2 - 1 - iz) + 1;
                const float shx = sx * g.cell[0] + sy * g.cell[3] + sz * g.cell[6];
                const float shy = sx * g.cell[1] + sy * g.cell[4] + sz * g.cell[7];
                const float shz = sx * g.cell[2] + sy * g.cell[5] + sz * g.cell[8];
                const float ox_ = shx - pi.x, oy_ = shy - pi.y, oz_ = shz - pi.z;
                const int b0 = (ix * nb1 + iy) * nb2 + iz;
                const int lo = bin_start[b0], hi = bin_start[b0 + len];
                const bool home_img = sx == 0 && sy == 0 && sz == 0;
                for (int j = lo + lane; j < hi; j += 32) {
                    if (home_img && j == k) continue;
                    const float4 pj = ps[j];
                    const float dx = pj.x + ox_, dy = pj.y + oy_, dz = pj.z + oz_;
                    const float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < cut2) fn(j, __float_as_int(pj.w), dx, dy, dz, r2);
                }
                tz += len;
            }
        }
    }
}

// Pass 1: coordination numbers (sorted order). When FORCES is true, also accumulates the exact full-cutoff
// per-atom CN self-gradient sum_j g_kj (3) and virial tensor sum_j g_kj r_kj^T (6), reusing (ir, rco, ex, inv_den).
// Because g_kj r_kj^T is symmetric in (k, j), V^CN = sum_k (dE/dCN_k) * cn_vir_self[k] is exact over full cn_cut.
// When SPLIT_CN is true (Opt-A12), walks only rc_cn and subtracts the exact projected C^3 core polynomial.
template <bool FORCES, bool SPLIT_CN>
__global__ void __launch_bounds__(WPB * 32) cn_kernel(int n, const float4* __restrict__ ps,
                                                      const int* __restrict__ keys, const int* __restrict__ bin_start,
                                                      const Grid* __restrict__ gp, float cn_cut2, int S,
                                                      const float* __restrict__ rcov,
                                                      const float4* __restrict__ cn_poly, float inv_rc_cn2,
                                                      double* __restrict__ cn,
                                                      double* __restrict__ cn_grad_self,
                                                      double* __restrict__ cn_vir_self) {
    extern __shared__ float smem_cn[];
    float* s_rcov = smem_cn;
    const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = blockIdx.x * WPB + wib;
    for (int t = threadIdx.x; t < S; t += blockDim.x) s_rcov[t] = rcov[t];
    // Per-warp projected C^3 core polynomial s_poly[sj] for atom k's species si (aligned to 16B)
    float4* s_poly = nullptr;
    if constexpr (SPLIT_CN) {
        const int off_f = ((S + 3) & ~3);
        s_poly = reinterpret_cast<float4*>(smem_cn + off_f) + wib * S;
        if (k < n) {
            const int si = __float_as_int(ps[k].w);
            const float4* row = cn_poly + (size_t)si * S;
            for (int s = lane; s < S; s += 32) s_poly[s] = row[s];
        }
    }
    __syncthreads();
    if (k >= n) return;
    const Grid g = *gp;
    const float ri = s_rcov[__float_as_int(ps[k].w)];
    const float two_inv_rc_cn2 = 2.0f * inv_rc_cn2;
    float acc = 0.0f;   // per lane: flushed to float64 every 64 terms (identical in FORCES=true/false)
    double tot = 0.0;
    float pgx = 0.0f, pgy = 0.0f, pgz = 0.0f;
    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f, pv4 = 0.0f, pv5 = 0.0f;
    int cnt = 0;
    walk_rows(k, keys[k], ps, bin_start, g, cn_cut2, lane, [&](int, int sj, float dx, float dy, float dz, float r2) {
        const float ir = rsqrtf(r2);
        const float rco = ri + s_rcov[sj];
        const float ex = __expf(-K1 * (rco * ir - 1.0f));
        const float inv_den = __fdividef(1.0f, 1.0f + ex);
        float f_val = inv_den;
        float c_ij = FORCES ? ((-K1 * rco) * (ir * ir * ir) * (ex * inv_den * inv_den)) : 0.0f;
        if constexpr (SPLIT_CN) {
            const float u = r2 * inv_rc_cn2;
            const float4 pc = s_poly[sj];
            f_val -= fmaf(u, fmaf(u, fmaf(u, pc.w, pc.z), pc.y), pc.x);
            if constexpr (FORCES) {
                c_ij -= two_inv_rc_cn2 * fmaf(u, fmaf(3.0f * u, pc.w, 2.0f * pc.z), pc.y);
            }
        }
        acc += f_val;
        if (FORCES) {
            const float cdx = c_ij * dx, cdy = c_ij * dy, cdz = c_ij * dz;
            pgx += cdx; pgy += cdy; pgz += cdz;
            pv0 += cdx * dx; pv1 += cdx * dy; pv2 += cdx * dz;
            pv3 += cdy * dy; pv4 += cdy * dz; pv5 += cdz * dz;
        }
        if (++cnt == 64) { tot += acc; acc = 0.0f; cnt = 0; }
    });
    tot = warp_sum(tot + acc);
    if (FORCES) {
        const double gx = warp_sum((double)pgx), gy = warp_sum((double)pgy), gz = warp_sum((double)pgz);
        const double v0 = warp_sum((double)pv0), v1 = warp_sum((double)pv1), v2 = warp_sum((double)pv2);
        const double v3 = warp_sum((double)pv3), v4 = warp_sum((double)pv4), v5 = warp_sum((double)pv5);
        if (lane == 0) {
            cn[k] = tot;
            cn_grad_self[3 * k + 0] = gx;
            cn_grad_self[3 * k + 1] = gy;
            cn_grad_self[3 * k + 2] = gz;
            cn_vir_self[6 * k + 0] = v0;
            cn_vir_self[6 * k + 1] = v1;
            cn_vir_self[6 * k + 2] = v2;
            cn_vir_self[6 * k + 3] = v3;
            cn_vir_self[6 * k + 4] = v4;
            cn_vir_self[6 * k + 5] = v5;
        }
    } else if (lane == 0) {
        cn[k] = tot;
    }
}

// Per atom: the normalised Gaussian weights of its reference CNs and their CN derivatives.
__global__ void weight_kernel(int n, const float4* __restrict__ ps, const int* __restrict__ nref,
                              const float* __restrict__ cnref, const double* __restrict__ cn,
                              float* __restrict__ w, float* __restrict__ dw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int s = __float_as_int(ps[i].w), m = nref[s];
    double e[MAXREF], de[MAXREF], norm = 0.0, dnorm = 0.0, best = 1e300;
    int arg = 0;
    for (int a = 0; a < m; ++a) {
        const double d = cn[i] - cnref[s * MAXREF + a];
        e[a] = exp(-(double)K3 * d * d);
        de[a] = -2.0 * K3 * d * e[a];
        norm += e[a];
        dnorm += de[a];
        if (fabs(d) < best) { best = fabs(d); arg = a; }
    }
    for (int a = 0; a < WSTRIDE; ++a) {
        float wa = 0.0f, dwa = 0.0f;
        if (a < m) {
            if (norm > 1e-300) {
                wa = (float)(e[a] / norm);
                dwa = (float)((de[a] - e[a] / norm * dnorm) / norm);   // norm^2 underflows far from every reference
            } else {
                wa = a == arg ? 1.0f : 0.0f;    // every weight underflowed: the nearest reference
            }
        }
        w[i * WSTRIDE + a] = wa;
        if (a < MAXREF) dw[i * MAXREF + a] = dwa;
    }
}

enum DampKind { kBJ = 0, kZero = 1, kZeroM = 2 };

// G = s6 g6 + s8 qq g8 and dG/dr / r for one pair.
template <int DAMP>
__device__ __forceinline__ void damping(const PairParams& p, float r2, float qq, float r0, float& G, float& dG_r) {
    if (DAMP == kBJ) {
        const float f = p.a1 * sqrtf(qq) + p.a2;
        const float f2 = f * f, f6 = f2 * f2 * f2, f8 = f6 * f2;
        const float r4 = r2 * r2, r6 = r4 * r2, r8 = r6 * r2;
        const float t6 = 1.0f / (r6 + f6), t8 = 1.0f / (r8 + f8);
        G = p.s6 * t6 + p.s8 * qq * t8;
        dG_r = -(p.s6 * 6.0f * r4 * t6 * t6 + p.s8 * qq * 8.0f * r6 * t8 * t8);
    } else {
        const float r = sqrtf(r2), ir = 1.0f / r, ir2 = ir * ir, ir6 = ir2 * ir2 * ir2, ir8 = ir6 * ir2;
        float d6, dd6, d8, dd8;
        if (DAMP == kZero) {
            const float t6 = 6.0f * __powf(p.rs6 * r0 * ir, p.alpha6);
            const float t8 = 6.0f * __powf(p.rs8 * r0 * ir, p.alpha8);
            d6 = 1.0f / (1.0f + t6);
            d8 = 1.0f / (1.0f + t8);
            dd6 = p.alpha6 * t6 * d6 * d6 * ir;          // dd/dr
            dd8 = p.alpha8 * t8 * d8 * d8 * ir;
        } else {
            const float x6 = r / (p.rs6 * r0) + p.beta * r0, x8 = r / (p.rs8 * r0) + p.beta * r0;
            const float t6 = 6.0f * __powf(x6, -p.alpha6), t8 = 6.0f * __powf(x8, -p.alpha8);
            d6 = 1.0f / (1.0f + t6);
            d8 = 1.0f / (1.0f + t8);
            dd6 = p.alpha6 * t6 * d6 * d6 / (x6 * p.rs6 * r0);
            dd8 = p.alpha8 * t8 * d8 * d8 / (x8 * p.rs8 * r0);
        }
        const float g6 = d6 * ir6, g8 = d8 * ir8;
        const float dg6 = dd6 * ir6 - 6.0f * g6 * ir, dg8 = dd8 * ir8 - 8.0f * g8 * ir;
        G = p.s6 * g6 + p.s8 * qq * g8;
        dG_r = (p.s6 * dg6 + p.s8 * qq * dg8) * ir;
    }
}

// The split sum's smooth long-range parts h_l6, h_l8, h_l12 (d3_split.cuh) and their exact cancellation-free
// r-derivatives over r: (1/r) dh_{l,2p}/dr = -2p h_{l,2p+2}(r), evaluated via strictly positive downward recurrence
// h_{l,2p} = r^2 h_{l,2p+2} + e^{-x} beta^{2p} / p! from a single small-x series (0 cancellation down to r = 0).
__device__ __forceinline__ void split_long_r12(const PairParams& p, float r2,
                                               float& h6, float& h8, float& h12,
                                               float& dh6_r, float& dh8_r, float& dh12_r) {
    const float x = p.ew_b2 * r2;
    const float e = __expf(-x);
    if (p.has_r12) {
        float h14;
        if (x < 3.5f) {
            float s = 1.0f / 2432902008176640000.0f;      // 1 / 20!
            s = fmaf(s, x, 1.0f / 121645100408832000.0f); // 1 / 19!
            s = fmaf(s, x, 1.0f / 6402373705728000.0f);   // 1 / 18!
            s = fmaf(s, x, 1.0f / 355687428096000.0f);    // 1 / 17!
            s = fmaf(s, x, 1.0f / 20922789888000.0f);     // 1 / 16!
            s = fmaf(s, x, 1.0f / 1307674368000.0f);      // 1 / 15!
            s = fmaf(s, x, 1.0f / 87178291200.0f);        // 1 / 14!
            s = fmaf(s, x, 1.0f / 6227020800.0f);         // 1 / 13!
            s = fmaf(s, x, 1.0f / 479001600.0f);          // 1 / 12!
            s = fmaf(s, x, 1.0f / 39916800.0f);           // 1 / 11!
            s = fmaf(s, x, 1.0f / 3628800.0f);            // 1 / 10!
            s = fmaf(s, x, 1.0f / 362880.0f);             // 1 / 9!
            s = fmaf(s, x, 1.0f / 40320.0f);              // 1 / 8!
            s = fmaf(s, x, 1.0f / 5040.0f);               // 1 / 7!
            h14 = (p.ew_b14 * e) * s;
        } else {
            const float s6 = 1.0f + x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f + x *
                             (1.0f / 120.0f + x * (1.0f / 720.0f))))));
            const float ir2 = __fdividef(1.0f, r2);
            const float ir6 = ir2 * ir2 * ir2;
            const float ir14 = ir6 * ir6 * ir2;
            h14 = (1.0f - e * s6) * ir14;
        }
        h12 = fmaf(r2, h14, e * p.ew_b12_720);
        const float h10 = fmaf(r2, h12, e * p.ew_b10_120);
        h8 = fmaf(r2, h10, e * p.ew_b8_24);
        h6 = fmaf(r2, h8, e * p.ew_b6_6);
        dh6_r = -6.0f * h8;
        dh8_r = -8.0f * h10;
        dh12_r = -12.0f * h14;
    } else {
        float h10;
        if (x < 3.5f) {
            float s = 1.0f / 121645100408832000.0f;      // 1 / 19!
            s = fmaf(s, x, 1.0f / 6402373705728000.0f);  // 1 / 18!
            s = fmaf(s, x, 1.0f / 355687428096000.0f);   // 1 / 17!
            s = fmaf(s, x, 1.0f / 20922789888000.0f);    // 1 / 16!
            s = fmaf(s, x, 1.0f / 1307674368000.0f);     // 1 / 15!
            s = fmaf(s, x, 1.0f / 87178291200.0f);       // 1 / 14!
            s = fmaf(s, x, 1.0f / 6227020800.0f);        // 1 / 13!
            s = fmaf(s, x, 1.0f / 479001600.0f);         // 1 / 12!
            s = fmaf(s, x, 1.0f / 39916800.0f);          // 1 / 11!
            s = fmaf(s, x, 1.0f / 3628800.0f);           // 1 / 10!
            s = fmaf(s, x, 1.0f / 362880.0f);            // 1 / 9!
            s = fmaf(s, x, 1.0f / 40320.0f);             // 1 / 8!
            s = fmaf(s, x, 1.0f / 5040.0f);              // 1 / 7!
            s = fmaf(s, x, 1.0f / 720.0f);               // 1 / 6!
            s = fmaf(s, x, 1.0f / 120.0f);               // 1 / 5!
            h10 = (p.ew_b10 * e) * s;
        } else {
            const float s4 = 1.0f + x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f))));
            const float ir2 = __fdividef(1.0f, r2);
            const float ir4 = ir2 * ir2;
            h10 = (1.0f - e * s4) * (ir4 * ir4 * ir2);
        }
        h8 = fmaf(r2, h10, e * p.ew_b8_24);
        h6 = fmaf(r2, h8, e * p.ew_b6_6);
        h12 = 0.0f;
        dh6_r = -6.0f * h8;
        dh8_r = -8.0f * h10;
        dh12_r = 0.0f;
    }
}

// Pass 2: pair energies (halved: each pair is seen from both ends), the direct forces and virial, dE/dCN_i.
// Shared: s_q[S], then per warp: projections u_i(s, b), du_i(s, b), and for kBJ precomputed (f6, f8, qq, s8*qq).
// Templated on MAXR (3 when every species in the system has nref <= 3, else 5) for bit-exact zero-skip of w[3..4].
template <int DAMP, bool FORCES, int MAXR, bool SPLIT>
__global__ void __launch_bounds__(WPB * 32, SPLIT ? 4 : 1) pair_kernel(
        int n, const float4* __restrict__ ps, const int* __restrict__ keys, const int* __restrict__ bin_start,
        const Grid* __restrict__ gp, PairParams p, int S, const float* __restrict__ c6ref,
        const float* __restrict__ q, const float* __restrict__ r0ab, const float* __restrict__ w,
        const float* __restrict__ dw, const float4* __restrict__ qc6_4, const float4* __restrict__ dqc6_4,
        const float2* __restrict__ qc12_2, const float2* __restrict__ dqc12_2,
        double* __restrict__ acc, double* __restrict__ eatom,
        double* __restrict__ force_s, double* __restrict__ dedcn) {
    extern __shared__ float smem[];
    float* s_q = smem;
    const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wstride_sm = 2 * S * MAXR + 4 * S;
    float* s_u = smem + S + wib * wstride_sm;
    float* s_du = s_u + S * MAXR;
    float* s_f6 = s_du + S * MAXR;
    float* s_f8 = s_f6 + S;
    float* s_qq = s_f8 + S;
    float* s_s8qq = s_qq + S;
    const int k = blockIdx.x * WPB + wib;
    for (int t = threadIdx.x; t < S; t += blockDim.x) s_q[t] = q[t];
    __syncthreads();
    if (k < n) {
        const int si = __float_as_int(ps[k].w);
        for (int t = lane; t < S * MAXR; t += 32) {
            const int s = t / MAXR, b = t % MAXR;
            const float* tab = c6ref + ((size_t)si * S + s) * MAXREF * MAXREF;
            float u = 0.0f, du = 0.0f;
            #pragma unroll
            for (int a = 0; a < MAXR; ++a) {
                const float tv = tab[a * MAXREF + b];
                u += w[k * WSTRIDE + a] * tv;
                if (FORCES) du += dw[k * MAXREF + a] * tv;
            }
            s_u[t] = u;
            s_du[t] = du;
        }
        if (DAMP == kBJ) {
            const float qi = s_q[si];
            for (int s = lane; s < S; s += 32) {
                const float qq = 3.0f * qi * s_q[s];
                const float f = p.a1 * sqrtf(qq) + p.a2;
                const float f2 = f * f, f6 = f2 * f2 * f2, f8 = f6 * f2;
                s_f6[s] = f6;
                s_f8[s] = f8;
                s_qq[s] = qq;
                s_s8qq[s] = p.s8 * qq;
            }
        }
    }
    __syncthreads();
    if (k >= n) return;
    const Grid g = *gp;
    const int si = __float_as_int(ps[k].w);
    const float qi = s_q[si];
    const float s6_6 = 6.0f * p.s6;
    const bool bj_combined_rcp = (DAMP == kBJ) && (p.cut2 <= 2.5e5f);   // r^14 < 1e38: safe in FP32
    __shared__ float s_lq_all[WPB][12];
    float* s_lq = s_lq_all[wib];
    if constexpr (SPLIT) {
        if (lane == 0) {
            const float4 q6k = qc6_4[k];
            s_lq[0] = p.lam6[0] * q6k.x; s_lq[1] = p.lam6[1] * q6k.y;
            s_lq[2] = p.lam6[2] * q6k.z; s_lq[3] = p.lam6[3] * q6k.w;
            if constexpr (FORCES) {
                const float4 dq6k = dqc6_4[k];
                s_lq[4] = p.lam6[0] * dq6k.x; s_lq[5] = p.lam6[1] * dq6k.y;
                s_lq[6] = p.lam6[2] * dq6k.z; s_lq[7] = p.lam6[3] * dq6k.w;
            }
            if (p.has_r12) {
                const float2 q12k = qc12_2[k];
                s_lq[8] = p.lam12[0] * q12k.x; s_lq[9] = p.lam12[1] * q12k.y;
                if constexpr (FORCES) {
                    const float2 dq12k = dqc12_2[k];
                    s_lq[10] = p.lam12[0] * dq12k.x; s_lq[11] = p.lam12[1] * dq12k.y;
                }
            }
        }
        loup_sync32();
    }
    // Per lane: float32 partial sums of energy, forces, virial and dE/dCN, flushed to float64 every D3_FLUSH pairs
    // in both FORCES=true and FORCES=false paths so energy-only and force paths stay bit-identical.
    double e = 0.0, fx = 0.0, fy = 0.0, fz = 0.0, dcn = 0.0;
    double v[6] = {0, 0, 0, 0, 0, 0};
    float pe = 0.0f, pfx = 0.0f, pfy = 0.0f, pfz = 0.0f, pdcn = 0.0f;
    float pv[6] = {0, 0, 0, 0, 0, 0};
    int cnt = 0;
    auto flush = [&]() {
        e += pe; pe = 0.0f;
        if (FORCES) {
            fx += pfx; fy += pfy; fz += pfz; dcn += pdcn;
            pfx = pfy = pfz = pdcn = 0.0f;
            for (int c = 0; c < 6; ++c) { v[c] += pv[c]; pv[c] = 0.0f; }
        }
        cnt = 0;
    };
    walk_rows(k, keys[k], ps, bin_start, g, p.cut2, lane, [&](int j, int sj, float dx, float dy, float dz, float r2) {
        const float4 w0 = *reinterpret_cast<const float4*>(w + WSTRIDE * (size_t)j);
        const float w4 = (MAXR > 4) ? w[WSTRIDE * (size_t)j + 4] : 0.0f;
        const float* u = s_u + sj * MAXR;
        float c6 = u[0] * w0.x + u[1] * w0.y + u[2] * w0.z;
        if (MAXR > 3) c6 += u[3] * w0.w;
        if (MAXR > 4) c6 += u[4] * w4;
        float G, dG_r;
        float qq;
        if (DAMP == kBJ) {
            const float f6 = s_f6[sj], f8 = s_f8[sj], s8qq = s_s8qq[sj];
            qq = s_qq[sj];
            const float r4 = r2 * r2, r6 = r4 * r2, r8 = r6 * r2;
            const float d6 = r6 + f6, d8 = r8 + f8;
            float t6, t8;
            if (bj_combined_rcp) {
                const float inv = __fdividef(1.0f, d6 * d8);
                t6 = d8 * inv;
                t8 = d6 * inv;
            } else {
                t6 = __fdividef(1.0f, d6);
                t8 = __fdividef(1.0f, d8);
            }
            G = p.s6 * t6 + s8qq * t8;
            dG_r = -(s6_6 * r4 * (t6 * t6) + (8.0f * s8qq) * r6 * (t8 * t8));
        } else {
            qq = 3.0f * qi * s_q[sj];
            damping<DAMP>(p, r2, qq, r0ab[si * S + sj], G, dG_r);
        }
        float sw = 1.0f, dsw_r = 0.0f;
        if (p.sw_width > 0.0f && r2 > p.sw_on2) {
            const float ir = rsqrtf(r2);
            const float r = r2 * ir;
            const float x = (r - p.sw_on) * p.inv_sw_width;
            const float omx = 1.0f - x;
            const float x2 = x * x;
            sw = 1.0f - x2 * x * (10.0f + x * (-15.0f + 6.0f * x));
            dsw_r = (-30.0f * p.inv_sw_width) * x2 * (omx * omx) * ir;
        }
        if constexpr (!SPLIT) {
            pe += -0.5f * c6 * G * sw;
            if constexpr (FORCES) {
                const float* du = s_du + sj * MAXR;
                float dc6i = du[0] * w0.x + du[1] * w0.y + du[2] * w0.z;
                if (MAXR > 3) dc6i += du[3] * w0.w;
                if (MAXR > 4) dc6i += du[4] * w4;
                const float de_r = -c6 * (dG_r * sw + G * dsw_r);       // dE_ij/dr / r
                pfx += de_r * dx;
                pfy += de_r * dy;
                pfz += de_r * dz;
                const float h = 0.5f * de_r;
                pv[0] += h * dx * dx;
                pv[1] += h * dx * dy;
                pv[2] += h * dx * dz;
                pv[3] += h * dy * dy;
                pv[4] += h * dy * dz;
                pv[5] += h * dz * dz;
                pdcn += -dc6i * G * sw;      // dE_ij/dCN_i: the whole pair energy, i's share of both directions
            }
        } else {
            float h6, h8, h12, dh6, dh8, dh12;
            split_long_r12(p, r2, h6, h8, h12, dh6, dh8, dh12);
            const float4 q6j = qc6_4[j];
            const float t3 = fmaf(s_lq[0], q6j.x, fmaf(s_lq[1], q6j.y, s_lq[2] * q6j.z));
            const float c6_lr = fmaf(s_lq[3], q6j.w, t3);
            const float c8_lr = qq * t3;
            float m12_lr = 0.0f;
            float2 q12j = make_float2(0.0f, 0.0f);
            if (p.has_r12) {
                q12j = qc12_2[j];
                m12_lr = fmaf(s_lq[8], q12j.x, s_lq[9] * q12j.y);
            }
            const float e_lr = p.s6 * c6_lr * h6 + p.s8 * c8_lr * h8 - p.s6 * m12_lr * h12;
            const float e_pair = -c6 * G + e_lr;       // full pair energy (halved in pe)
            pe += 0.5f * e_pair * sw;
            if constexpr (FORCES) {
                const float* du = s_du + sj * MAXR;
                float dc6i = du[0] * w0.x + du[1] * w0.y + du[2] * w0.z;
                if (MAXR > 3) dc6i += du[3] * w0.w;
                if (MAXR > 4) dc6i += du[4] * w4;
                const float dt3 = fmaf(s_lq[4], q6j.x, fmaf(s_lq[5], q6j.y, s_lq[6] * q6j.z));
                const float dc6i_lr = fmaf(s_lq[7], q6j.w, dt3);
                const float dc8i_lr = qq * dt3;
                float dm12i_lr = 0.0f;
                if (p.has_r12) dm12i_lr = fmaf(s_lq[10], q12j.x, s_lq[11] * q12j.y);
                const float de_lr_r = p.s6 * c6_lr * dh6 + p.s8 * c8_lr * dh8 - p.s6 * m12_lr * dh12;
                const float de_pair_r = -c6 * dG_r + de_lr_r;
                const float de_r = de_pair_r * sw + e_pair * dsw_r;
                pfx += de_r * dx;
                pfy += de_r * dy;
                pfz += de_r * dz;
                const float h = 0.5f * de_r;
                pv[0] += h * dx * dx;
                pv[1] += h * dx * dy;
                pv[2] += h * dx * dz;
                pv[3] += h * dy * dy;
                pv[4] += h * dy * dz;
                pv[5] += h * dz * dz;
                const float dcn_lr = p.s6 * dc6i_lr * h6 + p.s8 * dc8i_lr * h8 - p.s6 * dm12i_lr * h12;
                pdcn += (-dc6i * G + dcn_lr) * sw;
            }
        }
        if (++cnt == D3_FLUSH) flush();
    });
    flush();
    e = warp_sum(e);
    if (FORCES) {
        fx = warp_sum(fx); fy = warp_sum(fy); fz = warp_sum(fz); dcn = warp_sum(dcn);
        for (int c = 0; c < 6; ++c) v[c] = warp_sum(v[c]);
    }
    if (lane == 0) {
        atomicAdd(&acc[0], e);
        if (eatom) eatom[k] = e;
        if (FORCES) {
            force_s[3 * k + 0] = fx;
            force_s[3 * k + 1] = fy;
            force_s[3 * k + 2] = fz;
            for (int c = 0; c < 6; ++c) atomicAdd(&acc[1 + c], v[c]);
            dedcn[k] = dcn;
        }
    }
}

// Pass 3: the CN chain rule:
//   F_k^CN = (d_k + d_mean) * sum_{r<cn_cut} g_kj + sum_{r<cn_force_cut} (d_j - d_mean) * g_kj.
// The self+mean term uses cn_grad_self from Pass 1 (full cn_cut), the full-cn_cut CN virial was already added
// exactly in to_float_kernel, and if max_j |d_j| < 1e-12 (e.g. high-CN oxides) the walk is skipped completely.
template <bool SPLIT_CN>
__global__ void __launch_bounds__(WPB * 32) cn_force_kernel(
        int n, const float4* __restrict__ ps, const int* __restrict__ keys, const int* __restrict__ bin_start,
        const Grid* __restrict__ gp, float cn_force_cut2, int S, const float* __restrict__ rcov,
        const float4* __restrict__ cn_poly, float inv_rc_cn2,
        const double* __restrict__ dedcn_d, const float* __restrict__ dedcn_f,
        const double* __restrict__ cn_grad_self, const double* __restrict__ cn_lr_grad,
        const unsigned int* __restrict__ cn_max_bits,
        const double* __restrict__ acc, const int* __restrict__ order, const double* __restrict__ force_s,
        double* __restrict__ forces) {
    extern __shared__ float smem_cnf[];
    float* s_rcov = smem_cnf;
    const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = blockIdx.x * WPB + wib;
    for (int t = threadIdx.x; t < S; t += blockDim.x) s_rcov[t] = rcov[t];
    float4* s_poly = nullptr;
    if constexpr (SPLIT_CN) {
        const int off_f = ((S + 3) & ~3);
        s_poly = reinterpret_cast<float4*>(smem_cnf + off_f) + wib * S;
        if (k < n) {
            const int si = __float_as_int(ps[k].w);
            const float4* row = cn_poly + (size_t)si * S;
            for (int s = lane; s < S; s += 32) s_poly[s] = row[s];
        }
    }
    __syncthreads();
    if (k >= n) return;
    const float max_abs = __uint_as_float(*cn_max_bits);
    const double d_mean_d = acc[7] / (double)n;
    double fx = 0.0, fy = 0.0, fz = 0.0;
    if (max_abs >= 1e-12f) {
        const Grid g = *gp;
        const float ri = s_rcov[__float_as_int(ps[k].w)];
        const float d_mean = (float)d_mean_d;
        const float two_inv_rc_cn2 = 2.0f * inv_rc_cn2;
        float pfx = 0.0f, pfy = 0.0f, pfz = 0.0f;
        walk_rows(k, keys[k], ps, bin_start, g, cn_force_cut2, lane,
                  [&](int j, int sj, float dx, float dy, float dz, float r2) {
            const float dj = dedcn_f[j] - d_mean;
            if (dj == 0.0f) return;
            const float ir = rsqrtf(r2);
            const float rco = ri + s_rcov[sj];
            const float ex = __expf(-K1 * (rco * ir - 1.0f));
            const float inv_den = __fdividef(1.0f, 1.0f + ex);
            float c_ij = (-K1 * rco) * (ir * ir * ir) * (ex * inv_den * inv_den);
            if constexpr (SPLIT_CN) {
                const float u = r2 * inv_rc_cn2;
                const float4 pc = s_poly[sj];
                c_ij -= two_inv_rc_cn2 * fmaf(u, fmaf(3.0f * u, pc.w, 2.0f * pc.z), pc.y);
            }
            const float s = dj * c_ij;
            pfx += s * dx;
            pfy += s * dy;
            pfz += s * dz;
        });
        fx = warp_sum((double)pfx);
        fy = warp_sum((double)pfy);
        fz = warp_sum((double)pfz);
    }
    if (lane == 0) {
        const double dk = dedcn_d[k];
        const double dself = dk + d_mean_d;
        fx += dself * cn_grad_self[3 * k + 0];
        fy += dself * cn_grad_self[3 * k + 1];
        fz += dself * cn_grad_self[3 * k + 2];
        if constexpr (SPLIT_CN) {
            fx += dk * cn_lr_grad[3 * k + 0];
            fy += dk * cn_lr_grad[3 * k + 1];
            fz += dk * cn_lr_grad[3 * k + 2];
        }
        const int a = order[k];
        constexpr double F = HARTREE / BOHR;
        forces[3 * a + 0] += (force_s[3 * k + 0] + fx) * F;
        forces[3 * a + 1] += (force_s[3 * k + 1] + fy) * F;
        forces[3 * a + 2] += (force_s[3 * k + 2] + fz) * F;
    }
}

// ---------------------------------------------------------------------------------------- three-body term (S6-D08)
// Axilrod-Teller-Muto with simple-dftd3's convention for every damping: for each triangle of (atom, image) points
// whose three sides lie within the three-body cutoff,
//   E_ijk = s9 sqrt(C6_ij C6_ik C6_jk) (3 cos a cos b cos c + 1) / (r_ij r_ik r_jk)^3 f(R) S,
//   f = 1 / (1 + 6 (R0 / R)^((alpha + 2) / 3)),  R = r_ij r_ik r_jk,  R0 = prod (4/3 R0ab) over the sides,
// S the product of the switch of each side (the pair term's width, if any, at the three-body cutoff). One block per
// atom i: its neighbours within the cutoff are listed in warp order into shared memory in chunks of ATM_CHUNK, and
// the block runs over the pairs (j, k) of the list. Each triangle is seen from each of its corners; corner i keeps
// E/3 and its share of the virial, and the force and dE/dCN_i in full, both of which only involve its own two sides.
constexpr int ATM_THREADS = 128;
constexpr int ATM_CHUNK = 128;

struct AtmParams {
    float cut2, sw_on, sw_on2, sw_width, inv_sw_width, beta, s9;
    int std_beta;                       // 1 when beta == 16/3 (alpha == 14): enables 0-MUFU 3-NR rc^{-8/3}
};

// MUFU-free, division-free FP32 x^{-1/3}: IEEE-754 bit-hack + 3 Newton FMAs for f(u) = u^{-3} - x = 0.
// u^8 = x^{-8/3} achieves max rel err 1.49e-6 across x in [0.25, 2500] with 0 SFU ops.
__device__ __forceinline__ float rcp_cbrt_3nr(float x) {
    const unsigned int bits = __float_as_uint(x);
    float u = __uint_as_float(0x54a21d2au - bits / 3u);
    const float c43 = 4.0f / 3.0f;
    const float x3 = (1.0f / 3.0f) * x;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const float u3 = (u * u) * u;
        u = u * fmaf(-x3, u3, c43);
    }
    return u;
}

// Warp-ordered list of (atom, image) neighbours of sorted atom k with j >= k within cut2:
// fn(slot, j, sj, dx, dy, dz) for running index in [first, first + count); returns total count.
// Because bins store atoms in sorted index order, rows with hi <= k are skipped completely.
template <typename F>
__device__ __forceinline__ int walk_list_ge(int k, int home, const float4* __restrict__ ps,
                                            const int* __restrict__ bin_start, const Grid& g, float cut2, int lane,
                                            int first, int count, F&& fn) {
    const float4 pi = ps[k];
    const int nb0 = g.nb[0], nb1 = g.nb[1], nb2 = g.nb[2];
    const int bz = home % nb2, by = (home / nb2) % nb1, bx = home / (nb1 * nb2);
    int base = 0;
    int rc_[3];
    const float rcut = sqrtf(cut2);
    for (int a = 0; a < 3; ++a)
        rc_[a] = min(g.reach[a], (int)ceilf(rcut / g.hb[a] * (1.0f + 1e-5f)));
    const float e0x = g.cell[0] / nb0, e0y = g.cell[1] / nb0, e0z = g.cell[2] / nb0;
    const float e1x = g.cell[3] / nb1, e1y = g.cell[4] / nb1, e1z = g.cell[5] / nb1;
    const float e2x = g.cell[6] / nb2, e2y = g.cell[7] / nb2, e2z = g.cell[8] / nb2;
    const float e2n2 = e2x * e2x + e2y * e2y + e2z * e2z, ie2n = rsqrtf(e2n2);
    const float pxp = e0x + e1x, pyp = e0y + e1y, pzp = e0z + e1z, pxm = e0x - e1x, pym = e0y - e1y, pzm = e0z - e1z;
    const float rx = 0.5f * sqrtf(fmaxf(pxp * pxp + pyp * pyp + pzp * pzp, pxm * pxm + pym * pym + pzm * pzm));
    const float R = (rcut + rx) * (1.0f + 1e-4f) + 1e-3f, R2 = R * R;
    for (int ox = -rc_[0]; ox <= rc_[0]; ++ox) {
        const int tx = bx + ox, ix = (tx % nb0 + nb0) % nb0, sx = (tx - ix) / nb0;
        for (int oy = -rc_[1]; oy <= rc_[1]; ++oy) {
            const int ty = by + oy, iy = (ty % nb1 + nb1) % nb1, sy = (ty - iy) / nb1;
            const float cx = (tx + 0.5f) * e0x + (ty + 0.5f) * e1x - pi.x;
            const float cy = (tx + 0.5f) * e0y + (ty + 0.5f) * e1y - pi.y;
            const float cz = (tx + 0.5f) * e0z + (ty + 0.5f) * e1z - pi.z;
            const float u0 = -(cx * e2x + cy * e2y + cz * e2z) / e2n2;
            const float px = cx + u0 * e2x, py = cy + u0 * e2y, pz = cz + u0 * e2z;
            const float dp2 = px * px + py * py + pz * pz;
            if (dp2 > R2) continue;
            const float half = sqrtf(R2 - dp2) * ie2n;
            const int zlo = max(bz - rc_[2], (int)floorf(u0 - half) - 1);
            const int zhi = min(bz + rc_[2], (int)floorf(u0 + half) + 1);
            int tz = zlo;
            while (tz <= zhi) {
                const int iz = (tz % nb2 + nb2) % nb2, sz = (tz - iz) / nb2;
                const int len = min(zhi - tz, nb2 - 1 - iz) + 1;
                const int b0 = (ix * nb1 + iy) * nb2 + iz;
                const int lo = bin_start[b0], hi = bin_start[b0 + len];
                if (hi <= k) { tz += len; continue; }
                const float shx = sx * g.cell[0] + sy * g.cell[3] + sz * g.cell[6];
                const float shy = sx * g.cell[1] + sy * g.cell[4] + sz * g.cell[7];
                const float shz = sx * g.cell[2] + sy * g.cell[5] + sz * g.cell[8];
                const float ox_ = shx - pi.x, oy_ = shy - pi.y, oz_ = shz - pi.z;
                const bool home_img = sx == 0 && sy == 0 && sz == 0;
                const int j_start = lo < k ? k : lo;
                for (int j0 = j_start; j0 < hi; j0 += 32) {
                    const int j = j0 + lane;
                    bool ok = false;
                    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
                    int sj = 0;
                    if (j < hi && !(home_img && j == k)) {
                        const float4 pj = ps[j];
                        dx = pj.x + ox_; dy = pj.y + oy_; dz = pj.z + oz_;
                        ok = dx * dx + dy * dy + dz * dz < cut2;
                        sj = __float_as_int(pj.w);
                    }
                    const unsigned m = loup_ballot32(ok);
                    const int idx = base + __popc(m & ((1u << lane) - 1u));
                    if (ok && idx >= first && idx < first + count) fn(idx - first, j, sj, dx, dy, dz);
                    base += __popc(m);
                }
                tz += len;
            }
        }
    }
    return base;
}

__device__ __forceinline__ void atm_switch_fast(const AtmParams& p, float r2, float iR, float& s, float& ds_a) {
    s = 1.0f;
    ds_a = 0.0f;
    if (r2 > p.sw_on2) {
        const float r = r2 * iR;
        const float x = (r - p.sw_on) * p.inv_sw_width;
        const float omx = 1.0f - x;
        const float x2 = x * x;
        s = 1.0f - x2 * x * (10.0f + x * (-15.0f + 6.0f * x));
        ds_a = (-15.0f * p.inv_sw_width) * x2 * (omx * omx) * iR;
    }
}

// A4 Canonical Min-ID Periodic Cyclic-Delta 3-MUFU ATM Kernel:
// - Filters neighbors to j >= k with exact periodic self-image orbit multiplicity w_orb = 1 / (1 + (ja==k) + (jb==k))
//   (exact even for L < r_cut small PBC boxes!).
// - Evaluates each canonical triangle ONCE (3.0x work cut) with only 3 inner-loop MUFUs (rsqrtf(c6jk), rsqrtf(rc),
//   rcp(1+t)) via factored damping a_ij * a_ik * r0_pow[sj,sk] * rc^{-beta/2} and 0-MUFU 3-NR bit-hack rc^{-8/3}.
// - Parallelized chunk fill (warp 0 collects geometry, all ATM_THREADS compute weights/damping/switch in parallel).
// - Single-buffer SoA SMEM + cyclic-delta bijection (0 SMEM atomics, 0 bank conflicts, 1 global atomic flush/neighbor).
// - Templated on MAXR (3 when every species has nref <= 3, else 5) for exact 40% SMEM/FMA reduction on oxides/water.
template <bool FORCES, bool STD_BETA, bool PROJ, int MAXR>
__global__ void __launch_bounds__(ATM_THREADS) atm_kernel(
        int n, const float4* __restrict__ ps, const int* __restrict__ keys, const int* __restrict__ bin_start,
        const Grid* __restrict__ gp, AtmParams p, int S, const float* __restrict__ c6ref,
        const float* __restrict__ r0_pow, const float* __restrict__ w, const float* __restrict__ dw,
        double* __restrict__ acc, double* __restrict__ eatom, double* __restrict__ force_s,
        double* __restrict__ dedcn) {
    extern __shared__ float sm[];
    __shared__ int s_count;
    __shared__ double s_red[11];
    constexpr int C = ATM_CHUNK;
    constexpr int OFF_W = 5;
    constexpr int OFF_SC6 = OFF_W + MAXR;
    constexpr int OFF_ADAMP = OFF_SC6 + 1;
    constexpr int OFF_IR = OFF_ADAMP + 1;
    constexpr int OFF_SW = OFF_IR + 1;
    constexpr int OFF_DW = OFF_SW + 1;
    constexpr int OFF_DLNI = OFF_DW + MAXR;
    constexpr int OFF_DLNJ = OFF_DLNI + 1;
    constexpr int OFF_DSW = OFF_DLNJ + 1;
    constexpr int FIELDS = FORCES ? (OFF_DSW + 1) : OFF_DW;
    constexpr int Q_FIELDS = FORCES ? 5 : 1;
    const int k = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const Grid g = *gp;
    const int si = __float_as_int(ps[k].w);

    float* buf = sm;
    float* smem_q = buf + FIELDS * C;
    float* s_uk = smem_q + Q_FIELDS * C;
    float* s_duk = FORCES ? (s_uk + S * MAXR) : s_uk;
    float* s_proj = s_uk + (FORCES ? 2 : 1) * S * MAXR;

    if (tid < 11) s_red[tid] = 0.0;
    for (int t = tid; t < S * MAXR; t += ATM_THREADS) {
        const int s = t / MAXR, b = t % MAXR;
        const float* tab = c6ref + ((size_t)si * S + s) * MAXREF * MAXREF;
        float u = 0.0f, du = 0.0f;
        #pragma unroll
        for (int a = 0; a < MAXR; ++a) {
            const float tv = tab[a * MAXREF + b];
            u += w[k * WSTRIDE + a] * tv;
            if (FORCES) du += dw[k * MAXREF + a] * tv;
        }
        s_uk[t] = u;
        if (FORCES) s_duk[t] = du;
    }
    __syncthreads();

    auto fill_geom = [&](int c) -> int {
        return walk_list_ge(k, keys[k], ps, bin_start, g, p.cut2, lane, c * C, C,
                            [&](int slot, int j, int sj, float dx, float dy, float dz) {
            buf[0 * C + slot] = dx;
            buf[1 * C + slot] = dy;
            buf[2 * C + slot] = dz;
            buf[3 * C + slot] = __int_as_float(sj);
            buf[4 * C + slot] = __int_as_float(j);
        });
    };
    auto fill_props = [&](int nSlot) {
        if (tid < nSlot) {
            const float dx = buf[0 * C + tid], dy = buf[1 * C + tid], dz = buf[2 * C + tid];
            const int sj = __float_as_int(buf[3 * C + tid]);
            const int j = __float_as_int(buf[4 * C + tid]);
            const float r2 = dx * dx + dy * dy + dz * dz;
            const float* uk = s_uk + sj * MAXR;
            const float* duk = s_duk + sj * MAXR;
            float c6 = 0.0f, dc6_i = 0.0f, dc6_j = 0.0f;
            #pragma unroll
            for (int b = 0; b < MAXR; ++b) {
                const float wjb = w[j * WSTRIDE + b];
                buf[(OFF_W + b) * C + tid] = wjb;
                c6 += uk[b] * wjb;
                if (FORCES) {
                    const float dwjb = dw[j * MAXREF + b];
                    buf[(OFF_DW + b) * C + tid] = dwjb;
                    dc6_i += duk[b] * wjb;
                    dc6_j += uk[b] * dwjb;
                }
            }
            const float iRa = rsqrtf(r2);
            float sc6 = 0.0f, dln_i = 0.0f, dln_j = 0.0f;
            if (c6 > 0.0f) {
                const float isq = rsqrtf(c6);
                sc6 = c6 * isq;
                if (FORCES) {
                    const float inv_c6 = isq * isq;
                    dln_i = dc6_i * inv_c6;
                    dln_j = dc6_j * inv_c6;
                }
            }
            buf[OFF_SC6 * C + tid] = sc6;
            float ra_mb;
            if (STD_BETA) {
                const float u = rcp_cbrt_3nr(r2);
                const float u2 = u * u, u4 = u2 * u2;
                ra_mb = u4 * u4;
            } else {
                ra_mb = powf(iRa, p.beta);
            }
            buf[OFF_ADAMP * C + tid] = r0_pow[si * S + sj] * ra_mb;
            buf[OFF_IR * C + tid] = iRa;
            float swa, dswa;
            atm_switch_fast(p, r2, iRa, swa, dswa);
            buf[OFF_SW * C + tid] = swa;
            if (FORCES) {
                buf[OFF_DLNI * C + tid] = dln_i;
                buf[OFF_DLNJ * C + tid] = dln_j;
                buf[OFF_DSW * C + tid] = dswa;
            }
        }
    };

    if (warp == 0) {
        const int total = fill_geom(0);
        if (lane == 0) s_count = total;
    }
    __syncthreads();
    const int N = s_count;
    if (N < 2) return;
    fill_props(min(C, N));
    __syncthreads();
    const int chunks = (N + C - 1) / C;

    double e_tot = 0.0, fx_tot = 0.0, fy_tot = 0.0, fz_tot = 0.0, dcn_tot = 0.0;
    double v_tot[6] = {0, 0, 0, 0, 0, 0};

    float* q_fx = smem_q;
    float* q_fy = FORCES ? (smem_q + C) : smem_q;
    float* q_fz = FORCES ? (smem_q + 2 * C) : smem_q;
    float* q_dcn = FORCES ? (smem_q + 3 * C) : smem_q;
    float* q_e = FORCES ? (smem_q + 4 * C) : smem_q;

    float* uj = s_proj + tid;
    float* duj = s_proj + S * MAXR * C + tid;

    for (int A = 0; A < chunks; ++A) {
        const int nA = min(C, N - A * C);
        if (A > 0) {
            __syncthreads();
            if (warp == 0) fill_geom(A);
            __syncthreads();
            fill_props(nA);
            __syncthreads();
        }
        int ja = -1, sj = 0;
        float px = 0.0f, py = 0.0f, pz = 0.0f, ra = 0.0f, iRa = 0.0f, inv2ra = 0.0f;
        float sc6_a = 0.0f, a_damp_a = 0.0f, swa = 1.0f, dswa = 0.0f, dln_ia = 0.0f, dln_ja = 0.0f;
        float wj_reg[PROJ ? 1 : MAXR];
        float dwj_reg[(PROJ || !FORCES) ? 1 : MAXR];
        if (tid < nA) {
            px = buf[0 * C + tid]; py = buf[1 * C + tid]; pz = buf[2 * C + tid];
            sj = __float_as_int(buf[3 * C + tid]);
            ja = __float_as_int(buf[4 * C + tid]);
            ra = px * px + py * py + pz * pz;
            sc6_a = buf[OFF_SC6 * C + tid];
            a_damp_a = buf[OFF_ADAMP * C + tid];
            iRa = buf[OFF_IR * C + tid];
            inv2ra = 0.5f * iRa * iRa;
            swa = buf[OFF_SW * C + tid];
            if (FORCES) {
                dln_ia = buf[OFF_DLNI * C + tid];
                dln_ja = buf[OFF_DLNJ * C + tid];
                dswa = buf[OFF_DSW * C + tid];
            }
            if (PROJ) {
                float wloc[MAXR], dwloc[MAXR];
                #pragma unroll
                for (int x = 0; x < MAXR; ++x) {
                    wloc[x] = buf[(OFF_W + x) * C + tid];
                    if (FORCES) dwloc[x] = buf[(OFF_DW + x) * C + tid];
                }
                for (int s2 = 0; s2 < S; ++s2) {
                    const float* tab = c6ref + ((size_t)sj * S + s2) * MAXREF * MAXREF;
                    #pragma unroll
                    for (int y = 0; y < MAXR; ++y) {
                        float u = 0.0f, du = 0.0f;
                        #pragma unroll
                        for (int x = 0; x < MAXR; ++x) {
                            const float tv = tab[x * MAXREF + y];
                            u += wloc[x] * tv;
                            if (FORCES) du += dwloc[x] * tv;
                        }
                        uj[(s2 * MAXR + y) * C] = u;
                        if (FORCES) duj[(s2 * MAXR + y) * C] = du;
                    }
                }
            } else {
                #pragma unroll
                for (int x = 0; x < MAXR; ++x) {
                    wj_reg[x] = buf[(OFF_W + x) * C + tid];
                    if (FORCES) dwj_reg[x] = buf[(OFF_DW + x) * C + tid];
                }
            }
        }

        float pe = 0.0f, pfx = 0.0f, pfy = 0.0f, pfz = 0.0f, pdcn = 0.0f;
        float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f, pv4 = 0.0f, pv5 = 0.0f;
        float reg_fx = 0.0f, reg_fy = 0.0f, reg_fz = 0.0f, reg_dcn = 0.0f, reg_e = 0.0f;

        auto eval_tri = [&](int b) {
            const float bx = buf[0 * C + b], by = buf[1 * C + b], bz = buf[2 * C + b];
            const float jx = bx - px, jy = by - py, jz = bz - pz;
            const float rc = jx * jx + jy * jy + jz * jz;
            if (rc >= p.cut2 || rc <= 1e-12f) return;
            const int sk = __float_as_int(buf[3 * C + b]);
            const int jb = __float_as_int(buf[4 * C + b]);
            float c6jk = 0.0f, dc6_jk_j = 0.0f, dc6_jk_k = 0.0f;
            if (PROJ) {
                #pragma unroll
                for (int y = 0; y < MAXR; ++y) {
                    const float uval = uj[(sk * MAXR + y) * C];
                    const float wkb = buf[(OFF_W + y) * C + b];
                    c6jk += uval * wkb;
                    if (FORCES) {
                        dc6_jk_j += duj[(sk * MAXR + y) * C] * wkb;
                        dc6_jk_k += uval * buf[(OFF_DW + y) * C + b];
                    }
                }
            } else {
                const float* tab = c6ref + ((size_t)sj * S + sk) * MAXREF * MAXREF;
                #pragma unroll
                for (int x = 0; x < MAXR; ++x) {
                    float tw = 0.0f, tdw = 0.0f;
                    #pragma unroll
                    for (int y = 0; y < MAXR; ++y) {
                        const float tv = tab[x * MAXREF + y];
                        tw += tv * buf[(OFF_W + y) * C + b];
                        if (FORCES) tdw += tv * buf[(OFF_DW + y) * C + b];
                    }
                    c6jk += wj_reg[x] * tw;
                    if (FORCES) {
                        dc6_jk_j += dwj_reg[x] * tw;
                        dc6_jk_k += wj_reg[x] * tdw;
                    }
                }
            }
            if (!(c6jk > 0.0f)) return;
            const float isqrt_c6jk = rsqrtf(c6jk);                              // MUFU #1
            const float c9 = p.s9 * sc6_a * buf[OFF_SC6 * C + b] * (c6jk * isqrt_c6jk);
            if (!(c9 > 0.0f)) return;
            const int cnt_min = 1 + (ja == k ? 1 : 0) + (jb == k ? 1 : 0);
            const float w_orb = (cnt_min == 1) ? 1.0f : ((cnt_min == 2) ? 0.5f : (1.0f / 3.0f));
            const float iRc = rsqrtf(rc);                                       // MUFU #2
            const float iRb = buf[OFF_IR * C + b];
            const float rb = bx * bx + by * by + bz * bz;
            const float iR = iRa * iRb * iRc;
            const float iR2 = iR * iR, iR3 = iR2 * iR, iR5 = iR3 * iR2;
            const float X1 = ra + rc - rb, Y1 = ra - rc + rb, Z1 = -ra + rc + rb;
            const float P = X1 * Y1 * Z1;
            const float t_ang = 0.375f * P * iR5;
            const float ang = t_ang + iR3;
            float rc_mb;
            if (STD_BETA) {
                const float u = rcp_cbrt_3nr(rc);                               // 0 MUFUs
                const float u2 = u * u, u4 = u2 * u2;
                rc_mb = u4 * u4;
            } else {
                rc_mb = __powf(iRc, p.beta);
            }
            const float t_damp = 6.0f * a_damp_a * buf[OFF_ADAMP * C + b] * (r0_pow[sj * S + sk] * rc_mb);
            const float f = __fdividef(1.0f, 1.0f + t_damp);                    // MUFU #3
            float swc, dswc;
            atm_switch_fast(p, rc, iRc, swc, dswc);
            const float swb = buf[OFF_SW * C + b];
            const float sw = swa * swb * swc;
            const float c9_w = w_orb * c9;
            const float Et = c9_w * ang * f * sw;
            pe += Et;
            if (eatom) {
                const float e3 = (1.0f / 3.0f) * Et;
                reg_e += e3;
                q_e[b] += e3;
            }
            if (FORCES) {
                const float hR = 5.0f * t_ang + 3.0f * iR3;
                const float dfR = f * f * t_damp * p.beta;
                const float rad_common = (ang * dfR - hR * f) * sw;
                const float ang_f = ang * f;
                const float c375 = 0.375f * iR5 * f * sw;
                const float dPa = Y1 * Z1 + X1 * Z1 - X1 * Y1;
                const float dPb = -Y1 * Z1 + X1 * Z1 + X1 * Y1;
                const float dPc = Y1 * Z1 - X1 * Z1 + X1 * Y1;
                const float dswb = buf[OFF_DSW * C + b];
                const float ga = c9_w * (c375 * dPa + rad_common * inv2ra + ang_f * dswa * swb * swc);
                const float gb = c9_w * (c375 * dPb + rad_common * (0.5f * iRb * iRb) + ang_f * swa * dswb * swc);
                const float gc = c9_w * (c375 * dPc + rad_common * (0.5f * iRc * iRc) + ang_f * swa * swb * dswc);
                const float fax = 2.0f * ga * px, fay = 2.0f * ga * py, faz = 2.0f * ga * pz;
                const float fbx = 2.0f * gb * bx, fby = 2.0f * gb * by, fbz = 2.0f * gb * bz;
                const float fcx = 2.0f * gc * jx, fcy = 2.0f * gc * jy, fcz = 2.0f * gc * jz;
                pfx += fax + fbx; pfy += fay + fby; pfz += faz + fbz;
                reg_fx += -fax + fcx; reg_fy += -fay + fcy; reg_fz += -faz + fcz;
                q_fx[b] += -fbx - fcx; q_fy[b] += -fby - fcy; q_fz[b] += -fbz - fcz;
                const float inv_c6jk = isqrt_c6jk * isqrt_c6jk;
                const float half_E = 0.5f * Et;
                pdcn += half_E * (dln_ia + buf[OFF_DLNI * C + b]);
                reg_dcn += half_E * (dln_ja + dc6_jk_j * inv_c6jk);
                q_dcn[b] += half_E * (buf[OFF_DLNJ * C + b] + dc6_jk_k * inv_c6jk);
                pv0 += ga * px * px + gb * bx * bx + gc * jx * jx;
                pv1 += ga * px * py + gb * bx * by + gc * jx * jy;
                pv2 += ga * px * pz + gb * bx * bz + gc * jx * jz;
                pv3 += ga * py * py + gb * by * by + gc * jy * jy;
                pv4 += ga * py * pz + gb * by * bz + gc * jy * jz;
                pv5 += ga * pz * pz + gb * bz * bz + gc * jz * jz;
            }
        };

        // Diagonal chunk (B == A): cyclic-delta bijection over 0..nA-1 (zero SMEM atomics!)
        if (FORCES) { q_fx[tid] = 0.0f; q_fy[tid] = 0.0f; q_fz[tid] = 0.0f; q_dcn[tid] = 0.0f; }
        if (eatom) q_e[tid] = 0.0f;
        __syncthreads();
        const int halfA = nA >> 1;
        const bool evenA = (nA & 1) == 0;
        for (int delta = 1; delta <= halfA; ++delta) {
            const int a_end = (evenA && delta == halfA) ? halfA : nA;
            if (tid < a_end) {
                int b = tid + delta;
                if (b >= nA) b -= nA;
                eval_tri(b);
            }
            __syncthreads();
        }
        if (tid < nA) {
            if (FORCES) {
                reg_fx += q_fx[tid]; reg_fy += q_fy[tid]; reg_fz += q_fz[tid]; reg_dcn += q_dcn[tid];
            }
            if (eatom) reg_e += q_e[tid];
        }

        // Off-diagonal chunks (B > A): reuse single `buf` in-place while A-side stays in registers + s_proj!
        for (int B = A + 1; B < chunks; ++B) {
            const int nB = min(C, N - B * C);
            __syncthreads();
            if (warp == 0) fill_geom(B);
            if (FORCES) { q_fx[tid] = 0.0f; q_fy[tid] = 0.0f; q_fz[tid] = 0.0f; q_dcn[tid] = 0.0f; }
            if (eatom) q_e[tid] = 0.0f;
            __syncthreads();
            fill_props(nB);
            __syncthreads();
            for (int delta = 0; delta < C; ++delta) {
                const int b = (tid + delta) & (C - 1);
                if (b < nB) eval_tri(b);
                __syncthreads();
            }
            if (tid < nB) {
                const int jb = __float_as_int(buf[4 * C + tid]);
                if (FORCES) {
                    if (q_fx[tid] != 0.0f) atomicAdd(&force_s[3 * jb + 0], (double)q_fx[tid]);
                    if (q_fy[tid] != 0.0f) atomicAdd(&force_s[3 * jb + 1], (double)q_fy[tid]);
                    if (q_fz[tid] != 0.0f) atomicAdd(&force_s[3 * jb + 2], (double)q_fz[tid]);
                    if (q_dcn[tid] != 0.0f) atomicAdd(&dedcn[jb], (double)q_dcn[tid]);
                }
                if (eatom && q_e[tid] != 0.0f) atomicAdd(&eatom[jb], (double)q_e[tid]);
            }
        }

        if (tid < nA) {
            if (FORCES) {
                if (reg_fx != 0.0f) atomicAdd(&force_s[3 * ja + 0], (double)reg_fx);
                if (reg_fy != 0.0f) atomicAdd(&force_s[3 * ja + 1], (double)reg_fy);
                if (reg_fz != 0.0f) atomicAdd(&force_s[3 * ja + 2], (double)reg_fz);
                if (reg_dcn != 0.0f) atomicAdd(&dedcn[ja], (double)reg_dcn);
            }
            if (eatom && reg_e != 0.0f) atomicAdd(&eatom[ja], (double)reg_e);
        }
        e_tot += (double)pe;
        if (FORCES) {
            fx_tot += (double)pfx; fy_tot += (double)pfy; fz_tot += (double)pfz; dcn_tot += (double)pdcn;
            v_tot[0] += 2.0 * (double)pv0; v_tot[1] += 2.0 * (double)pv1; v_tot[2] += 2.0 * (double)pv2;
            v_tot[3] += 2.0 * (double)pv3; v_tot[4] += 2.0 * (double)pv4; v_tot[5] += 2.0 * (double)pv5;
        }
    }

    e_tot = warp_sum(e_tot);
    if (FORCES) {
        fx_tot = warp_sum(fx_tot); fy_tot = warp_sum(fy_tot); fz_tot = warp_sum(fz_tot); dcn_tot = warp_sum(dcn_tot);
        for (int c = 0; c < 6; ++c) v_tot[c] = warp_sum(v_tot[c]);
    }
    if (lane == 0) {
        atomicAdd(&s_red[0], e_tot);
        if (FORCES) {
            atomicAdd(&s_red[1], fx_tot); atomicAdd(&s_red[2], fy_tot); atomicAdd(&s_red[3], fz_tot);
            atomicAdd(&s_red[4], dcn_tot);
            for (int c = 0; c < 6; ++c) atomicAdd(&s_red[5 + c], v_tot[c]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        atomicAdd(&acc[0], s_red[0]);
        if (eatom) atomicAdd(&eatom[k], s_red[0] * (1.0 / 3.0));
        if (FORCES) {
            atomicAdd(&force_s[3 * k + 0], s_red[1]);
            atomicAdd(&force_s[3 * k + 1], s_red[2]);
            atomicAdd(&force_s[3 * k + 2], s_red[3]);
            atomicAdd(&dedcn[k], s_red[4]);
            for (int c = 0; c < 6; ++c) atomicAdd(&acc[1 + c], s_red[5 + c]);
        }
    }
}

// Convert dE/dCN to float32, accumulate exact full-cn_cut CN virial sum_k dedcn[k] * cn_vir_self[k] into acc[1..6],
// accumulate sum(dedcn) into acc[7] for d_mean, and track max |dedcn| bits for the zero-work CN force skip.
__global__ void to_float_kernel(int n, const double* __restrict__ dedcn, const double* __restrict__ cn_vir_self,
                                float* __restrict__ y, double* __restrict__ acc,
                                unsigned int* __restrict__ cn_max_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    double d = 0.0;
    unsigned int bits = 0u;
    double v[6] = {0, 0, 0, 0, 0, 0};
    if (i < n) {
        d = dedcn[i];
        const float df = (float)d;
        y[i] = df;
        bits = __float_as_uint(fabsf(df));
        for (int c = 0; c < 6; ++c) v[c] = d * cn_vir_self[6 * i + c];
    }
    d = warp_sum(d);
    for (int c = 0; c < 6; ++c) v[c] = warp_sum(v[c]);
    for (int o = 16; o; o >>= 1) {
        const unsigned int other = (unsigned int)loup_shfl_xor32((int)bits, o);
        if (other > bits) bits = other;
    }
    if (lane == 0) {
        if (d != 0.0) atomicAdd(&acc[7], d);
        for (int c = 0; c < 6; ++c) if (v[c] != 0.0) atomicAdd(&acc[1 + c], v[c]);
        if (bits != 0u) atomicMax(cn_max_bits, bits);
    }
}

__global__ void finish_kernel(const double* __restrict__ acc, double* __restrict__ energy,
                              double* __restrict__ virial) {
    const int t = threadIdx.x;
    if (t == 0 && energy) energy[0] += acc[0] * HARTREE;
    if (t < 6 && virial) virial[t] += acc[1 + t] * HARTREE;
}

__global__ void atom_energy_kernel(int n, const int* __restrict__ order, const double* __restrict__ eatom_s,
                                   double* __restrict__ atom_energy) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) atom_energy[order[k]] += eatom_s[k] * HARTREE;
}

__global__ void iota_kernel(int n, int* __restrict__ out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) out[k] = k;
}

#include "dispersion/d3_split.cuh"
#include "dispersion/d3_mesh.cuh"

int bins_for(const double cell_A[9], double rmax_bohr, int nb[3]) {
    double c[9];
    for (int k = 0; k < 9; ++k) c[k] = cell_A[k] / BOHR;
    const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                       c[2] * (c[3] * c[7] - c[4] * c[6]);
    if (!(std::fabs(det) > 1e-12)) throw std::invalid_argument("D3: the cell has no volume (a periodic cell is needed)");
    for (int ax = 0; ax < 3; ++ax) {
        const double* u = c + 3 * ((ax + 1) % 3);
        const double* w = c + 3 * ((ax + 2) % 3);
        const double cx = u[1] * w[2] - u[2] * w[1], cy = u[2] * w[0] - u[0] * w[2], cz = u[0] * w[1] - u[1] * w[0];
        const double h = std::fabs(det) / std::sqrt(cx * cx + cy * cy + cz * cz);
        nb[ax] = std::max(1, std::min(MAXBINS, (int)(h / (rmax_bohr / 4.0))));   // bins of at least a quarter cutoff
    }
    return nb[0] * nb[1] * nb[2];
}

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t count = 0;
    void alloc(size_t n, size_t& bytes) {
        free();
        if (n == 0) n = 1;
        CK(cudaMalloc(&p, n * sizeof(T)));
        count = n;
        bytes += n * sizeof(T);
    }
    void upload(const std::vector<T>& h, cudaStream_t s) {
        CK(cudaMemcpyAsync(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, s));
    }
    void free() {
        if (p) cudaFree(p);
        p = nullptr;
        count = 0;
    }
    ~DevBuf() { free(); }
};

class D3Pair final : public Term {
public:
    D3Pair(const Settings& s, const Tables& t) : s_(s) {
        nref_.assign(t.nref, t.nref + kElements);
        cnref_.assign(t.cnref, t.cnref + kElements * MAXREF);
        rcov_.assign(t.rcov, t.rcov + kElements);
        r2r4_.assign(t.r2r4, t.r2r4 + kElements);
        c6ref_.assign(t.c6ref, t.c6ref + (size_t)kElements * kElements * MAXREF * MAXREF);
        r0ab_.assign(t.r0ab, t.r0ab + kElements * kElements);
        damp_ = s.damping == Damping::Zero ? kZero : s.damping == Damping::ZeroM ? kZeroM : kBJ;
        p_.s6 = (float)s.s6; p_.s8 = (float)s.s8; p_.a1 = (float)s.a1; p_.a2 = (float)s.a2;
        p_.rs6 = (float)s.rs6; p_.rs8 = (float)s.rs8; p_.alpha6 = (float)s.alpha; p_.alpha8 = (float)(s.alpha + 2.0);
        p_.beta = (float)s.beta;
        p_.cut2 = (float)(s.pair_cutoff_bohr * s.pair_cutoff_bohr);
        p_.cn_cut2 = (float)(s.cn_cutoff_bohr * s.cn_cutoff_bohr);
        p_.sw_width = (float)s.smoothing_bohr;
        p_.sw_on = (float)(s.pair_cutoff_bohr - s.smoothing_bohr);
        p_.sw_on2 = s.smoothing_bohr > 0.0 ? p_.sw_on * p_.sw_on : 1e30f;
        p_.inv_sw_width = s.smoothing_bohr > 0.0 ? (float)(1.0 / s.smoothing_bohr) : 0.0f;
        p_.cn_force_cut2 = p_.cn_cut2;
        rmax_ = std::max(s.pair_cutoff_bohr, s.cn_cutoff_bohr);
        three_ = s.three_body;
        a3_.cut2 = (float)(s.three_body_cutoff_bohr * s.three_body_cutoff_bohr);
        a3_.sw_width = (float)s.smoothing_bohr;
        a3_.sw_on = (float)(s.three_body_cutoff_bohr - s.smoothing_bohr);
        a3_.sw_on2 = s.smoothing_bohr > 0.0 ? a3_.sw_on * a3_.sw_on : 1e30f;
        a3_.inv_sw_width = s.smoothing_bohr > 0.0 ? (float)(1.0 / s.smoothing_bohr) : 0.0f;
        a3_.beta = (float)((s.alpha + 2.0) / 3.0);
        a3_.s9 = 1.0f;
        a3_.std_beta = std::fabs((s.alpha + 2.0) / 3.0 - 16.0 / 3.0) < 1e-6 ? 1 : 0;
        split_ = s.long_range == LongRange::Split;
        ew_beta_ = split_ ? SPLIT_BETA_RC / s.pair_cutoff_bohr : 0.0;
        const double b2 = ew_beta_ * ew_beta_, b6 = b2 * b2 * b2, b8 = b6 * b2, b10 = b8 * b2, b12 = b6 * b6;
        p_.ew_b2 = (float)b2;
        p_.ew_b6_6 = (float)(b6 / 6.0);
        p_.ew_b8_24 = (float)(b8 / 24.0);
        p_.ew_b10_120 = (float)(b10 / 120.0);
        p_.ew_b12_720 = (float)(b12 / 720.0);
        p_.ew_b10 = (float)b10;
        p_.ew_b14 = (float)(b12 * b2);
        p_.inv_rc_cn2 = 0.0f;
        p_.has_r12 = 0;
        for (int c = 0; c < 4; ++c) p_.lam6[c] = 0.0f;
        for (int c = 0; c < 2; ++c) p_.lam12[c] = 0.0f;
        const char* ksum = std::getenv("LOUP_D3_KSUM");         // testing: "direct" sums reciprocal space directly
        mesh_ = split_ && !(ksum && std::string(ksum) == "direct");
        const char* order = std::getenv("LOUP_D3_PME_ORDER");   // testing: the B-spline order (4, 5, 6 or 8)
        order_p_ = order ? std::atoi(order) : 6;                // Opt-A12 default: order 6, h = 0.80 A
        if (order_p_ != 4 && order_p_ != 5 && order_p_ != 6 && order_p_ != 8) order_p_ = 6;
        spacing_A_ = s.mesh_spacing_A > 0.0 ? s.mesh_spacing_A : 0.80;
    }

    ~D3Pair() override { destroy_plans(); }

    bool prepare(int n, const int32_t* numbers, const double cell[9], cudaStream_t stream) override {
        if (n < 1) throw std::invalid_argument("D3: no atoms");
        std::map<int, int> index;
        for (int i = 0; i < n; ++i) {
            const int z = numbers[i];
            if (z < 1 || z >= kElements || nref_[z] < 1)
                throw std::invalid_argument("D3: no reference C6 for atomic number " + std::to_string(z));
            index.emplace(z, 0);
        }
        std::vector<int> zs;
        for (auto& kv : index) { kv.second = (int)zs.size(); zs.push_back(kv.first); }
        const int S = (int)zs.size();
        std::vector<int> sp(n);
        for (int i = 0; i < n; ++i) sp[i] = index[numbers[i]];
        std::vector<int> nref(S);
        std::vector<float> cnref(S * MAXREF, 0.0f), rcov(S), q(S), r0((size_t)S * S),
            r0_pow((size_t)S * S, 0.0f), c6((size_t)S * S * MAXREF * MAXREF, 0.0f);
        float max_rcov = 0.0f;
        int max_nref = 0;
        const double beta3 = (s_.alpha + 2.0) / 3.0;
        for (int a = 0; a < S; ++a) {
            const int za = zs[a];
            nref[a] = nref_[za];
            if (nref[a] > max_nref) max_nref = nref[a];
            for (int r = 0; r < MAXREF; ++r) cnref[a * MAXREF + r] = (float)cnref_[za * MAXREF + r];
            rcov[a] = (float)rcov_[za];
            if (rcov[a] > max_rcov) max_rcov = rcov[a];
            q[a] = (float)r2r4_[za];
            for (int b = 0; b < S; ++b) {
                const int zb = zs[b];
                const double r0v = r0ab_[za * kElements + zb];
                r0[a * S + b] = (float)r0v;
                r0_pow[a * S + b] = r0v > 0.0 ? (float)std::pow((4.0 / 3.0) * r0v, beta3) : 0.0f;
                for (int x = 0; x < MAXREF * MAXREF; ++x) {
                    const double v = c6ref_[((size_t)za * kElements + zb) * MAXREF * MAXREF + x];
                    c6[((size_t)a * S + b) * MAXREF * MAXREF + x] = v > 0.0 ? (float)v : 0.0f;
                }
            }
        }
        max_r_ = (max_nref <= 3) ? 3 : MAXREF;
        // Opt-A12 + Critic adaptive rc_cn = max(14.0, 3.4 * max_rcov) for LongRange::Split
        rc_cn_ = std::max(14.0, 3.4 * (double)max_rcov);
        use_split_cn_ = split_ && (s_.cn_cutoff_bohr > rc_cn_ + 4.0);
        if (use_split_cn_) {
            p_.cn_cut2 = (float)(rc_cn_ * rc_cn_);
            p_.cn_force_cut2 = p_.cn_cut2;
            p_.inv_rc_cn2 = (float)(1.0 / (rc_cn_ * rc_cn_));
            rmax_ = std::max(s_.pair_cutoff_bohr, rc_cn_);
            if (three_) rmax_ = std::max(rmax_, s_.three_body_cutoff_bohr);
        } else {
            p_.cn_cut2 = (float)(s_.cn_cutoff_bohr * s_.cn_cutoff_bohr);
            p_.inv_rc_cn2 = 0.0f;
            const float cn_cut = (float)s_.cn_cutoff_bohr;
            const char* full_env = std::getenv("LOUP_D3_CN_FORCE_FULL");
            const bool full_cn = full_env && std::string(full_env) == "1";
            const float cf_cut = full_cn ? cn_cut : std::min(cn_cut, std::max(16.0f, 5.5f * max_rcov));
            p_.cn_force_cut2 = cf_cut * cf_cut;
            rmax_ = std::max(s_.pair_cutoff_bohr, s_.cn_cutoff_bohr);
            if (three_) rmax_ = std::max(rmax_, s_.three_body_cutoff_bohr);
        }
        int nb[3];
        // Keep bin width ~10 bohr (~12-16 atoms/bin) for optimal warp occupancy across cn, pair, and atm walks
        const int nbins = bins_for(cell, std::max(rmax_, s_.cn_cutoff_bohr), nb);
        bytes_ = 0;
        n_ = n;
        S_ = S;
        nbins_ = nbins;
        for (int a = 0; a < 3; ++a) nb_[a] = nb[a];
        grid_.alloc(1, bytes_);
        pw_.alloc(n, bytes_);
        bin_of_.alloc(n, bytes_);
        keys_.alloc(n, bytes_);
        iota_.alloc(n, bytes_);
        order_.alloc(n, bytes_);
        bin_start_.alloc(nbins + 1, bytes_);
        species_.alloc(n, bytes_);
        ps_.alloc(n, bytes_);
        cn_.alloc(n, bytes_);
        cn_grad_self_.alloc(3 * (size_t)n, bytes_);
        cn_vir_self_.alloc(6 * (size_t)n, bytes_);
        w_.alloc((size_t)n * WSTRIDE, bytes_);
        dw_.alloc((size_t)n * MAXREF, bytes_);
        dedcn_.alloc(n, bytes_);
        dedcn_f_.alloc(n, bytes_);
        force_s_.alloc(3 * (size_t)n, bytes_);
        eatom_.alloc(n, bytes_);
        acc_.alloc(8 + 2 * SPLIT_MAX_PAIR_CH, bytes_);  // [0]: E, [1..6]: vir, [7]: sum(dedcn), [8..16]: k=0 sum(v), [17..25]: k=0 phi0
        cn_max_bits_.alloc(1, bytes_);
        nref_d_.alloc(S, bytes_);
        cnref_d_.alloc(cnref.size(), bytes_);
        rcov_d_.alloc(S, bytes_);
        q_d_.alloc(S, bytes_);
        r0_d_.alloc(r0.size(), bytes_);
        r0_pow_d_.alloc(r0_pow.size(), bytes_);
        c6_d_.alloc(c6.size(), bytes_);
        species_.upload(sp, stream);
        nref_d_.upload(nref, stream);
        cnref_d_.upload(cnref, stream);
        rcov_d_.upload(rcov, stream);
        q_d_.upload(q, stream);
        r0_d_.upload(r0, stream);
        r0_pow_d_.upload(r0_pow, stream);
        c6_d_.upload(c6, stream);
        iota_kernel<<<(n + 255) / 256, 256, 0, stream>>>(n, iota_.p);
        end_bit_ = 1;
        while ((1 << end_bit_) < nbins) ++end_bit_;
        sort_bytes_ = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes_, bin_of_.p, keys_.p, iota_.p, order_.p, n, 0,
                                           end_bit_, stream));
        sort_tmp_.alloc(sort_bytes_, bytes_);
        smem_ = (size_t)(S + WPB * (2 * S * max_r_ + 4 * S)) * sizeof(float);
        {   // Single-buffer canonical ATM SMEM sizing (separate for FORCES=true/false and MAXR=3/5)
            int dev = 0, optin = 0;
            CK(cudaGetDevice(&dev));
            CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
            const char* env = std::getenv("LOUP_D3_ATM_PROJ");
            const bool allow_proj = !(env && std::string(env) == "0");
            const int mr = max_r_;
            const int fields_f = 12 + 2 * mr;
            const int fields_e = 9 + mr;
            const size_t base_f = ((size_t)(fields_f + 5) * ATM_CHUNK + (size_t)2 * S * mr) * sizeof(float);
            const size_t with_f = base_f + (size_t)2 * S * mr * ATM_THREADS * sizeof(float);
            atm_proj_f_ = allow_proj && with_f <= (size_t)optin ? 1 : 0;
            smem3_f_ = atm_proj_f_ ? with_f : base_f;
            const size_t base_e = ((size_t)(fields_e + 1) * ATM_CHUNK + (size_t)S * mr) * sizeof(float);
            const size_t with_e = base_e + (size_t)S * mr * ATM_THREADS * sizeof(float);
            atm_proj_e_ = allow_proj && with_e <= (size_t)optin ? 1 : 0;
            smem3_e_ = atm_proj_e_ ? with_e : base_e;
            auto set_smem = [](auto fn, size_t sz) {
                if (sz > 48u * 1024u)
                    CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sz));
            };
            if (mr == 3) {
                set_smem(atm_kernel<true, true, true, 3>, smem3_f_);
                set_smem(atm_kernel<true, false, true, 3>, smem3_f_);
                set_smem(atm_kernel<true, true, false, 3>, smem3_f_);
                set_smem(atm_kernel<true, false, false, 3>, smem3_f_);
                set_smem(atm_kernel<false, true, true, 3>, smem3_e_);
                set_smem(atm_kernel<false, false, true, 3>, smem3_e_);
                set_smem(atm_kernel<false, true, false, 3>, smem3_e_);
                set_smem(atm_kernel<false, false, false, 3>, smem3_e_);
            } else {
                set_smem(atm_kernel<true, true, true, 5>, smem3_f_);
                set_smem(atm_kernel<true, false, true, 5>, smem3_f_);
                set_smem(atm_kernel<true, true, false, 5>, smem3_f_);
                set_smem(atm_kernel<true, false, false, 5>, smem3_f_);
                set_smem(atm_kernel<false, true, true, 5>, smem3_e_);
                set_smem(atm_kernel<false, false, true, 5>, smem3_e_);
                set_smem(atm_kernel<false, true, false, 5>, smem3_e_);
                set_smem(atm_kernel<false, false, false, 5>, smem3_e_);
            }
        }
        if (split_) {
            PairSplitData psplit = build_pair_split(S, nref, c6, q, s_.s6, s_.s8, s_.a1, s_.a2, damp_ == kBJ);
            r6_ = psplit.r6;
            r8_ = psplit.r8;
            r12_ = psplit.r12;
            ntot_pair_ = r6_ + r8_ + r12_;
            for (int c = 0; c < 4; ++c) p_.lam6[c] = (float)psplit.lam6[c];
            for (int c = 0; c < 2; ++c) p_.lam12[c] = (float)psplit.lam12[c];
            p_.has_r12 = r12_ > 0 ? 1 : 0;

            chan6_d_.alloc(psplit.chan6.size(), bytes_);
            chan12_d_.alloc(psplit.chan12.size(), bytes_);
            lam6_d_.alloc(psplit.lam6.size(), bytes_);
            lam12_d_.alloc(psplit.lam12.size(), bytes_);
            lam_all_d_.alloc(psplit.lam_all.size(), bytes_);
            chan6_d_.upload(psplit.chan6, stream);
            chan12_d_.upload(psplit.chan12, stream);
            lam6_d_.upload(psplit.lam6, stream);
            lam12_d_.upload(psplit.lam12, stream);
            if (!psplit.lam_all.empty()) lam_all_d_.upload(psplit.lam_all, stream);

            {
                const std::vector<SplineCoef> tsp = build_t_splines();
                t12_sp_d_.alloc(tsp.size(), bytes_);
                t12_sp_d_.upload(tsp, stream);
            }

            frac_d_.alloc(n, bytes_);
            qc6_d_.alloc(n, bytes_);
            dqc6_d_.alloc(n, bytes_);
            if (r12_ > 0) {
                qc12_d_.alloc(n, bytes_);
                dqc12_d_.alloc(n, bytes_);
            }

            if (use_split_cn_) {
                CnSplitData cns = build_cn_split(S, rcov, rc_cn_, s_.cn_cutoff_bohr);
                r_cn_ = cns.r_cn;
                cn_u_d_.alloc(cns.u_sp.size(), bytes_);
                cn_self_d_.alloc(cns.cn_self_sp.size(), bytes_);
                cn_poly_d_.alloc(cns.poly_sp.size(), bytes_);
                cn_khat_sp_d_.alloc(cns.khat_sp.size(), bytes_);
                cn_lr_grad_.alloc(3 * (size_t)n, bytes_);
                cn_u_d_.upload(cns.u_sp, stream);
                cn_self_d_.upload(cns.cn_self_sp, stream);
                cn_poly_d_.upload(cns.poly_sp, stream);
                cn_khat_sp_d_.upload(cns.khat_sp, stream);
            } else {
                r_cn_ = 0;
            }

            if (mesh_) {
                nk_ = 0;
                nk_cn_ = 0;
                prepare_mesh(cell);
            } else {
                const std::vector<int3> ks = split_kset(cell, ew_beta_);
                nk_ = (int)ks.size();
                if ((double)n * nk_ * std::max(1, ntot_pair_) > 4e10)
                    throw std::invalid_argument("D3 split sum: " + std::to_string(n) + " atoms with " +
                                                std::to_string(nk_) + " k-vectors is too large for the direct k sum; "
                                                "unset LOUP_D3_KSUM to use the mesh");
                kidx_d_.alloc(ks.size(), bytes_);
                kvec_d_.alloc(ks.size(), bytes_);
                rho_d_.alloc((size_t)nk_ * std::max(1, ntot_pair_), bytes_);
                kidx_d_.upload(ks, stream);
                if (use_split_cn_ && r_cn_ > 0) {
                    const std::vector<int3> ks_cn = split_kset_kmax(cell, 1.8);
                    nk_cn_ = (int)ks_cn.size();
                    kidx_cn_d_.alloc(ks_cn.size(), bytes_);
                    rho_cn_d_.alloc((size_t)nk_cn_ * r_cn_, bytes_);
                    rho_eta_d_.alloc((size_t)nk_cn_ * r_cn_, bytes_);
                    kidx_cn_d_.upload(ks_cn, stream);
                } else {
                    nk_cn_ = 0;
                }
            }
            CK(cudaStreamSynchronize(stream));
        }
        CK(cudaStreamSynchronize(stream));      // the host vectors above go out of scope
        return true;
    }

    void record(const Inputs& in, const Outputs& out) override {
        if (n_ < 1) throw std::logic_error("D3: record() before prepare()");
        const int n = n_;
        cudaStream_t st = in.stream;
        const bool forces = in.forces && out.forces;
        grid_kernel<<<1, 1, 0, st>>>(in.cell, nb_[0], nb_[1], nb_[2], rmax_, grid_.p);
        wrap_kernel<<<(n + 255) / 256, 256, 0, st>>>(n, in.positions, grid_.p, pw_.p, bin_of_.p);
        CK(cub::DeviceRadixSort::SortPairs(sort_tmp_.p, sort_bytes_, bin_of_.p, keys_.p, iota_.p, order_.p, n, 0,
                                           end_bit_, st));
        bin_start_kernel<<<(n + 256) / 256, 256, 0, st>>>(n, nbins_, keys_.p, bin_start_.p);
        gather_kernel<<<(n + 255) / 256, 256, 0, st>>>(n, pw_.p, species_.p, order_.p, ps_.p);
        CK(cudaMemsetAsync(acc_.p, 0, (8 + 2 * SPLIT_MAX_PAIR_CH) * sizeof(double), st));
        if (forces) CK(cudaMemsetAsync(cn_max_bits_.p, 0, sizeof(unsigned int), st));
        const int blocks = (n + WPB - 1) / WPB, threads = WPB * 32;
        const size_t smem_rcov = (size_t)S_ * sizeof(float);
        const size_t smem_cn_split = (((size_t)S_ + 3) & ~size_t(3)) * sizeof(float) +
                                     (size_t)WPB * S_ * sizeof(float4);
        if (split_) split_frac_kernel<<<(n + 127) / 128, 128, 0, st>>>(n, ps_.p, grid_.p, frac_d_.p);
        if (use_split_cn_) {
            if (forces)
                cn_kernel<true, true><<<blocks, threads, smem_cn_split, st>>>(
                    n, ps_.p, keys_.p, bin_start_.p, grid_.p, p_.cn_cut2, S_, rcov_d_.p, cn_poly_d_.p, p_.inv_rc_cn2,
                    cn_.p, cn_grad_self_.p, cn_vir_self_.p);
            else
                cn_kernel<false, true><<<blocks, threads, smem_cn_split, st>>>(
                    n, ps_.p, keys_.p, bin_start_.p, grid_.p, p_.cn_cut2, S_, rcov_d_.p, cn_poly_d_.p, p_.inv_rc_cn2,
                    cn_.p, nullptr, nullptr);
            record_cn_fwd(st, forces);
        } else {
            if (forces)
                cn_kernel<true, false><<<blocks, threads, smem_rcov, st>>>(
                    n, ps_.p, keys_.p, bin_start_.p, grid_.p, p_.cn_cut2, S_, rcov_d_.p, nullptr, 0.0f,
                    cn_.p, cn_grad_self_.p, cn_vir_self_.p);
            else
                cn_kernel<false, false><<<blocks, threads, smem_rcov, st>>>(
                    n, ps_.p, keys_.p, bin_start_.p, grid_.p, p_.cn_cut2, S_, rcov_d_.p, nullptr, 0.0f,
                    cn_.p, nullptr, nullptr);
        }
        weight_kernel<<<(n + 127) / 128, 128, 0, st>>>(n, ps_.p, nref_d_.p, cnref_d_.p, cn_.p, w_.p, dw_.p);
        if (split_) {
            const int k6 = std::max(r6_, r8_);
            split_atom_kernel<<<(n + 127) / 128, 128, 0, st>>>(
                n, k6, r12_, ps_.p, chan6_d_.p, chan12_d_.p, w_.p, dw_.p,
                qc6_d_.p, dqc6_d_.p, r12_ > 0 ? qc12_d_.p : nullptr, r12_ > 0 ? dqc12_d_.p : nullptr);
        }
        double* eatom = out.atom_energy ? eatom_.p : nullptr;
#define LOUP_D3_PAIR(D, F, MR, SP) pair_kernel<D, F, MR, SP><<<blocks, threads, smem_, st>>>(n, ps_.p, keys_.p, \
            bin_start_.p, grid_.p, p_, S_, c6_d_.p, q_d_.p, r0_d_.p, w_.p, dw_.p, \
            SP ? qc6_d_.p : nullptr, SP ? dqc6_d_.p : nullptr, \
            (SP && r12_ > 0) ? qc12_d_.p : nullptr, (SP && r12_ > 0) ? dqc12_d_.p : nullptr, \
            acc_.p, eatom, force_s_.p, dedcn_.p)
#define LOUP_D3_PAIR_D(F, MR, SP) do { \
            if (damp_ == kBJ) LOUP_D3_PAIR(kBJ, F, MR, SP); \
            else if (damp_ == kZero) LOUP_D3_PAIR(kZero, F, MR, SP); \
            else LOUP_D3_PAIR(kZeroM, F, MR, SP); \
        } while (0)
        if (split_) {
            if (forces) {
                if (max_r_ == 3) LOUP_D3_PAIR_D(true, 3, true);
                else LOUP_D3_PAIR_D(true, 5, true);
            } else {
                if (max_r_ == 3) LOUP_D3_PAIR_D(false, 3, true);
                else LOUP_D3_PAIR_D(false, 5, true);
            }
        } else {
            if (forces) {
                if (max_r_ == 3) LOUP_D3_PAIR_D(true, 3, false);
                else LOUP_D3_PAIR_D(true, 5, false);
            } else {
                if (max_r_ == 3) LOUP_D3_PAIR_D(false, 3, false);
                else LOUP_D3_PAIR_D(false, 5, false);
            }
        }
#undef LOUP_D3_PAIR_D
#undef LOUP_D3_PAIR
        if (three_) {
            // after the pair kernel (it adds to the forces, dE/dCN and per-atom energies), before the CN chain rule
#define LOUP_D3_ATM(F, SB, PR, MR, SM) atm_kernel<F, SB, PR, MR><<<n, ATM_THREADS, SM, st>>>(n, ps_.p, keys_.p, \
                bin_start_.p, grid_.p, a3_, S_, c6_d_.p, r0_pow_d_.p, w_.p, dw_.p, acc_.p, eatom, force_s_.p, dedcn_.p)
#define LOUP_D3_ATM_R(F, SB, PR, SM) do { \
                if (max_r_ == 3) LOUP_D3_ATM(F, SB, PR, 3, SM); \
                else LOUP_D3_ATM(F, SB, PR, 5, SM); \
            } while (0)
            if (forces) {
                if (a3_.std_beta) {
                    if (atm_proj_f_) LOUP_D3_ATM_R(true, true, true, smem3_f_);
                    else LOUP_D3_ATM_R(true, true, false, smem3_f_);
                } else {
                    if (atm_proj_f_) LOUP_D3_ATM_R(true, false, true, smem3_f_);
                    else LOUP_D3_ATM_R(true, false, false, smem3_f_);
                }
            } else {
                if (a3_.std_beta) {
                    if (atm_proj_e_) LOUP_D3_ATM_R(false, true, true, smem3_e_);
                    else LOUP_D3_ATM_R(false, true, false, smem3_e_);
                } else {
                    if (atm_proj_e_) LOUP_D3_ATM_R(false, false, true, smem3_e_);
                    else LOUP_D3_ATM_R(false, false, false, smem3_e_);
                }
            }
#undef LOUP_D3_ATM_R
#undef LOUP_D3_ATM
        }
        if (split_ && ntot_pair_ > 0) {
            // Exact Ewald self-energy + FP64 k=0 channel sums acc[8..8+ntot-1] (before mesh k-space reads acc[8..])
            if (forces)
                split_self_kernel<true><<<(n + 127) / 128, 128, 0, st>>>(
                    n, r6_, r8_, r12_, ps_.p, q_d_.p, qc6_d_.p, dqc6_d_.p,
                    r12_ > 0 ? qc12_d_.p : nullptr, r12_ > 0 ? dqc12_d_.p : nullptr,
                    lam6_d_.p, lam12_d_.p, ew_beta_, s_.s6, s_.s8, acc_.p, eatom, dedcn_.p);
            else
                split_self_kernel<false><<<(n + 127) / 128, 128, 0, st>>>(
                    n, r6_, r8_, r12_, ps_.p, q_d_.p, qc6_d_.p, dqc6_d_.p,
                    r12_ > 0 ? qc12_d_.p : nullptr, r12_ > 0 ? dqc12_d_.p : nullptr,
                    lam6_d_.p, lam12_d_.p, ew_beta_, s_.s6, s_.s8, acc_.p, eatom, dedcn_.p);
            // Pair k-sum (batched FP32 SPME or direct k-sum reference)
            if (mesh_) {
                record_mesh(st, forces, eatom);
            } else {
                split_kvec_kernel<<<(nk_ + 127) / 128, 128, 0, st>>>(
                    nk_, kidx_d_.p, grid_.p, ew_beta_, s_.s6, s_.s8, r12_ > 0 ? t12_sp_d_.p : nullptr, kvec_d_.p);
                const int nkc = nk_ * ntot_pair_;
                split_rho_kernel<<<(nkc + 127) / 128, 128, 0, st>>>(
                    n, nk_, r6_, r8_, r12_, kidx_d_.p, frac_d_.p, ps_.p, q_d_.p,
                    qc6_d_.p, r12_ > 0 ? qc12_d_.p : nullptr, rho_d_.p);
                split_energy_kernel<<<(nkc + 127) / 128, 128, 0, st>>>(
                    nk_, r6_, r8_, r12_, kvec_d_.p, lam_all_d_.p, rho_d_.p, acc_.p);
                if (forces)
                    split_direct_force_kernel<true><<<(n + 127) / 128, 128, 0, st>>>(
                        n, nk_, r6_, r8_, r12_, kidx_d_.p, kvec_d_.p, lam_all_d_.p, rho_d_.p, frac_d_.p, ps_.p, q_d_.p,
                        qc6_d_.p, dqc6_d_.p, r12_ > 0 ? qc12_d_.p : nullptr, r12_ > 0 ? dqc12_d_.p : nullptr,
                        eatom, force_s_.p, dedcn_.p);
                else if (eatom)
                    split_direct_force_kernel<false><<<(n + 127) / 128, 128, 0, st>>>(
                        n, nk_, r6_, r8_, r12_, kidx_d_.p, kvec_d_.p, lam_all_d_.p, rho_d_.p, frac_d_.p, ps_.p, q_d_.p,
                        qc6_d_.p, dqc6_d_.p, r12_ > 0 ? qc12_d_.p : nullptr, r12_ > 0 ? dqc12_d_.p : nullptr,
                        eatom, force_s_.p, dedcn_.p);
            }
        }
        if (forces) {
            to_float_kernel<<<(n + 255) / 256, 256, 0, st>>>(n, dedcn_.p, cn_vir_self_.p, dedcn_f_.p, acc_.p,
                                                             cn_max_bits_.p);
            if (use_split_cn_) {
                record_cn_adj(st);
                cn_force_kernel<true><<<blocks, threads, smem_cn_split, st>>>(
                    n, ps_.p, keys_.p, bin_start_.p, grid_.p, p_.cn_force_cut2, S_, rcov_d_.p,
                    cn_poly_d_.p, p_.inv_rc_cn2, dedcn_.p, dedcn_f_.p, cn_grad_self_.p, cn_lr_grad_.p,
                    cn_max_bits_.p, acc_.p, order_.p, force_s_.p, out.forces);
            } else {
                cn_force_kernel<false><<<blocks, threads, smem_rcov, st>>>(
                    n, ps_.p, keys_.p, bin_start_.p, grid_.p, p_.cn_force_cut2, S_, rcov_d_.p,
                    nullptr, 0.0f, dedcn_.p, dedcn_f_.p, cn_grad_self_.p, nullptr,
                    cn_max_bits_.p, acc_.p, order_.p, force_s_.p, out.forces);
            }
        }
        finish_kernel<<<1, 32, 0, st>>>(acc_.p, out.energy, forces && in.virial ? out.virial : nullptr);
        if (out.atom_energy)
            atom_energy_kernel<<<(n + 255) / 256, 256, 0, st>>>(n, order_.p, eatom_.p, out.atom_energy);
        CK(cudaGetLastError());
    }

    size_t device_bytes() const override { return bytes_; }

private:
    void destroy_plans() {
        const CufftApi& api = cufft_api();
        if (plans_) {
            api.destroy(plan_f_);
            api.destroy(plan_b_);
            plan_f_ = loup::kNullFftHandle;
            plan_b_ = loup::kNullFftHandle;
            plans_ = false;
        }
        if (cn_plans_) {
            api.destroy(plan_cn_f_);
            api.destroy(plan_cn_b_);
            plan_cn_f_ = loup::kNullFftHandle;
            plan_cn_b_ = loup::kNullFftHandle;
            cn_plans_ = false;
        }
    }

    // Batched FP32 cuFFT plans for Pair SPME (batch = ntot_pair_ <= 9) and CN SPME (batch = r_cn_ <= 2).
    void prepare_mesh(const double cell[9]) {
        const CufftApi& api = cufft_api();
        if (!api.error.empty()) throw std::invalid_argument("D3 split sum: " + api.error + ", or use long_range='none'");
        if (!api.plan_many || !api.r2c || !api.c2r)
            throw std::invalid_argument("D3 split sum: cuFFT lacks batched FP32 R2C/C2R (cufftPlanMany/ExecR2C/C2R)");
        destroy_plans();
        if (ntot_pair_ > 0) {
            for (int a = 0; a < 3; ++a) {
                const double len = std::sqrt(cell[3 * a] * cell[3 * a] + cell[3 * a + 1] * cell[3 * a + 1] +
                                             cell[3 * a + 2] * cell[3 * a + 2]);
                md_.k[a] = pme_good_size(std::max(2 * order_p_, (int)std::ceil(len / spacing_A_)));
            }
            const size_t pts = (size_t)md_.k[0] * md_.k[1] * md_.k[2];
            const size_t half = (size_t)md_.k[0] * md_.k[1] * (md_.k[2] / 2 + 1);
            mesh_grid_.alloc((size_t)ntot_pair_ * pts, bytes_);
            mesh_spec_.alloc((size_t)ntot_pair_ * half, bytes_);
            for (int a = 0; a < 3; ++a) {
                const std::vector<double> b = pme_moduli(md_.k[a], order_p_);
                bmod_[a].alloc(b.size(), bytes_);
                CK(cudaMemcpy(bmod_[a].p, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice));
            }
            int n3[3] = {md_.k[0], md_.k[1], md_.k[2]};
            int r_embed[3] = {md_.k[0], md_.k[1], md_.k[2]};
            int c_embed[3] = {md_.k[0], md_.k[1], md_.k[2] / 2 + 1};
            CF(api.plan_many(&plan_f_, 3, n3, r_embed, 1, (int)pts, c_embed, 1, (int)half, CUFFT_R2C, ntot_pair_));
            if (api.plan_many(&plan_b_, 3, n3, c_embed, 1, (int)half, r_embed, 1, (int)pts, CUFFT_C2R, ntot_pair_) !=
                CUFFT_SUCCESS) {
                api.destroy(plan_f_);
                plan_f_ = loup::kNullFftHandle;
                throw std::runtime_error("D3 mesh: cuFFT could not plan the batched inverse pair transform");
            }
            plans_ = true;
            bytes_ += 2 * (size_t)ntot_pair_ * pts * sizeof(float);
        }
        if (use_split_cn_ && r_cn_ > 0) {
            for (int a = 0; a < 3; ++a) {
                const double len = std::sqrt(cell[3 * a] * cell[3 * a] + cell[3 * a + 1] * cell[3 * a + 1] +
                                             cell[3 * a + 2] * cell[3 * a + 2]);
                md_cn_.k[a] = pme_good_size(std::max(2 * CN_PME_ORDER, (int)std::ceil(len / CN_SPACING_A)));
            }
            const size_t pts = (size_t)md_cn_.k[0] * md_cn_.k[1] * md_cn_.k[2];
            const size_t half = (size_t)md_cn_.k[0] * md_cn_.k[1] * (md_cn_.k[2] / 2 + 1);
            cn_mesh_grid_.alloc((size_t)r_cn_ * pts, bytes_);
            cn_mesh_spec_.alloc((size_t)r_cn_ * half, bytes_);
            cn_mesh_work_.alloc((size_t)r_cn_ * half, bytes_);
            for (int a = 0; a < 3; ++a) {
                const std::vector<double> b = pme_moduli(md_cn_.k[a], CN_PME_ORDER);
                bmod_cn_[a].alloc(b.size(), bytes_);
                CK(cudaMemcpy(bmod_cn_[a].p, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice));
            }
            int n3[3] = {md_cn_.k[0], md_cn_.k[1], md_cn_.k[2]};
            int r_embed[3] = {md_cn_.k[0], md_cn_.k[1], md_cn_.k[2]};
            int c_embed[3] = {md_cn_.k[0], md_cn_.k[1], md_cn_.k[2] / 2 + 1};
            CF(api.plan_many(&plan_cn_f_, 3, n3, r_embed, 1, (int)pts, c_embed, 1, (int)half, CUFFT_R2C, r_cn_));
            if (api.plan_many(&plan_cn_b_, 3, n3, c_embed, 1, (int)half, r_embed, 1, (int)pts, CUFFT_C2R, r_cn_) !=
                CUFFT_SUCCESS) {
                api.destroy(plan_cn_f_);
                plan_cn_f_ = loup::kNullFftHandle;
                throw std::runtime_error("D3 mesh: cuFFT could not plan the batched inverse CN transform");
            }
            cn_plans_ = true;
            bytes_ += 2 * (size_t)r_cn_ * pts * sizeof(float);
        }
    }

    void record_cn_fwd(cudaStream_t st, bool forces) {
        if (r_cn_ <= 0) return;
        const int n = n_;
        if (mesh_) {
            const CufftApi& api = cufft_api();
            CF(api.set_stream(plan_cn_f_, st));
            CF(api.set_stream(plan_cn_b_, st));
            const size_t pts = (size_t)md_cn_.k[0] * md_cn_.k[1] * md_cn_.k[2];
            const long long half = (long long)md_cn_.k[0] * md_cn_.k[1] * (md_cn_.k[2] / 2 + 1);
            const int wblocks = (n + 3) / 4;
            CK(cudaMemsetAsync(cn_mesh_grid_.p, 0, (size_t)r_cn_ * pts * sizeof(float), st));
            pme_spread_cn_kernel<<<wblocks, 128, 0, st>>>(n, r_cn_, md_cn_, frac_d_.p, ps_.p, cn_u_d_.p, nullptr,
                                                          cn_mesh_grid_.p);
            CF(api.r2c(plan_cn_f_, cn_mesh_grid_.p, cn_mesh_spec_.p));
            pme_kspace_cn_fwd_kernel<<<(unsigned)((half + 127) / 128), 128, 0, st>>>(
                md_cn_, grid_.p, r_cn_, cn_khat_sp_d_.p, bmod_cn_[0].p, bmod_cn_[1].p, bmod_cn_[2].p,
                cn_mesh_spec_.p, cn_mesh_work_.p);
            CF(api.c2r(plan_cn_b_, cn_mesh_work_.p, cn_mesh_grid_.p));
            if (forces)
                pme_gather_cn_fwd_kernel<true><<<wblocks, 128, 0, st>>>(
                    n, r_cn_, md_cn_, grid_.p, frac_d_.p, ps_.p, cn_u_d_.p, cn_self_d_.p,
                    cn_mesh_grid_.p, cn_.p, cn_lr_grad_.p);
            else
                pme_gather_cn_fwd_kernel<false><<<wblocks, 128, 0, st>>>(
                    n, r_cn_, md_cn_, grid_.p, frac_d_.p, ps_.p, cn_u_d_.p, cn_self_d_.p,
                    cn_mesh_grid_.p, cn_.p, nullptr);
        } else {
            const int nkr = nk_cn_ * r_cn_;
            cn_direct_rho_kernel<<<(nkr + 127) / 128, 128, 0, st>>>(
                n, nk_cn_, r_cn_, kidx_cn_d_.p, frac_d_.p, ps_.p, cn_u_d_.p, nullptr, rho_cn_d_.p);
            if (forces)
                cn_direct_fwd_kernel<true><<<(n + 127) / 128, 128, 0, st>>>(
                    n, nk_cn_, r_cn_, kidx_cn_d_.p, grid_.p, cn_khat_sp_d_.p, rho_cn_d_.p, frac_d_.p, ps_.p,
                    cn_u_d_.p, cn_self_d_.p, cn_.p, cn_lr_grad_.p);
            else
                cn_direct_fwd_kernel<false><<<(n + 127) / 128, 128, 0, st>>>(
                    n, nk_cn_, r_cn_, kidx_cn_d_.p, grid_.p, cn_khat_sp_d_.p, rho_cn_d_.p, frac_d_.p, ps_.p,
                    cn_u_d_.p, cn_self_d_.p, cn_.p, nullptr);
        }
    }

    void record_cn_adj(cudaStream_t st) {
        if (r_cn_ <= 0) return;
        const int n = n_;
        if (mesh_) {
            const CufftApi& api = cufft_api();
            CF(api.set_stream(plan_cn_f_, st));
            CF(api.set_stream(plan_cn_b_, st));
            const size_t pts = (size_t)md_cn_.k[0] * md_cn_.k[1] * md_cn_.k[2];
            const long long half = (long long)md_cn_.k[0] * md_cn_.k[1] * (md_cn_.k[2] / 2 + 1);
            const int wblocks = (n + 3) / 4;
            CK(cudaMemsetAsync(cn_mesh_grid_.p, 0, (size_t)r_cn_ * pts * sizeof(float), st));
            pme_spread_cn_kernel<<<wblocks, 128, 0, st>>>(n, r_cn_, md_cn_, frac_d_.p, ps_.p, cn_u_d_.p, dedcn_f_.p,
                                                          cn_mesh_grid_.p);
            CF(api.r2c(plan_cn_f_, cn_mesh_grid_.p, cn_mesh_work_.p));
            pme_kspace_cn_adj_kernel<<<(unsigned)((half + 127) / 128), 128, 0, st>>>(
                md_cn_, grid_.p, r_cn_, cn_khat_sp_d_.p, bmod_cn_[0].p, bmod_cn_[1].p, bmod_cn_[2].p,
                cn_mesh_spec_.p, cn_mesh_work_.p, acc_.p);
            CF(api.c2r(plan_cn_b_, cn_mesh_work_.p, cn_mesh_grid_.p));
            pme_gather_cn_adj_kernel<<<wblocks, 128, 0, st>>>(
                n, r_cn_, md_cn_, grid_.p, frac_d_.p, ps_.p, cn_u_d_.p, cn_mesh_grid_.p, force_s_.p);
        } else {
            const int nkr = nk_cn_ * r_cn_;
            cn_direct_rho_kernel<<<(nkr + 127) / 128, 128, 0, st>>>(
                n, nk_cn_, r_cn_, kidx_cn_d_.p, frac_d_.p, ps_.p, cn_u_d_.p, dedcn_f_.p, rho_eta_d_.p);
            cn_direct_adj_vir_kernel<<<(nk_cn_ + 127) / 128, 128, 0, st>>>(
                nk_cn_, r_cn_, kidx_cn_d_.p, grid_.p, cn_khat_sp_d_.p, rho_cn_d_.p, rho_eta_d_.p, acc_.p);
            cn_direct_adj_force_kernel<<<(n + 127) / 128, 128, 0, st>>>(
                n, nk_cn_, r_cn_, kidx_cn_d_.p, grid_.p, cn_khat_sp_d_.p, rho_eta_d_.p, frac_d_.p, ps_.p,
                cn_u_d_.p, force_s_.p);
        }
    }

    template <int P>
    void record_mesh_p(cudaStream_t st, bool forces, double* eatom) {
        const CufftApi& api = cufft_api();
        CF(api.set_stream(plan_f_, st));
        CF(api.set_stream(plan_b_, st));
        const size_t pts = (size_t)md_.k[0] * md_.k[1] * md_.k[2];
        const long long half = (long long)md_.k[0] * md_.k[1] * (md_.k[2] / 2 + 1);
        const int n = n_;
        const int wblocks = (n + 3) / 4;
        CK(cudaMemsetAsync(mesh_grid_.p, 0, (size_t)ntot_pair_ * pts * sizeof(float), st));
        pme_spread_pair_kernel<P><<<wblocks, 128, 0, st>>>(
            n, r6_, r8_, r12_, md_, frac_d_.p, ps_.p, q_d_.p,
            qc6_d_.p, r12_ > 0 ? qc12_d_.p : nullptr, mesh_grid_.p);
        CF(api.r2c(plan_f_, mesh_grid_.p, mesh_spec_.p));
        pme_kspace_pair_kernel<<<(unsigned)((half + 127) / 128), 128, 0, st>>>(
            md_, grid_.p, ew_beta_, s_.s6, s_.s8, r6_, r8_, r12_, lam_all_d_.p,
            t12_sp_d_.p, bmod_[0].p, bmod_[1].p, bmod_[2].p, mesh_spec_.p, acc_.p);
        if (forces || eatom) {
            CF(api.c2r(plan_b_, mesh_spec_.p, mesh_grid_.p));
            if (forces)
                pme_gather_pair_kernel<P, true><<<wblocks, 128, 0, st>>>(
                    n, r6_, r8_, r12_, md_, grid_.p, frac_d_.p, ps_.p, q_d_.p,
                    qc6_d_.p, dqc6_d_.p, r12_ > 0 ? qc12_d_.p : nullptr, r12_ > 0 ? dqc12_d_.p : nullptr,
                    mesh_grid_.p, acc_.p, eatom, force_s_.p, dedcn_.p);
            else
                pme_gather_pair_kernel<P, false><<<wblocks, 128, 0, st>>>(
                    n, r6_, r8_, r12_, md_, grid_.p, frac_d_.p, ps_.p, q_d_.p,
                    qc6_d_.p, dqc6_d_.p, r12_ > 0 ? qc12_d_.p : nullptr, r12_ > 0 ? dqc12_d_.p : nullptr,
                    mesh_grid_.p, acc_.p, eatom, force_s_.p, dedcn_.p);
        }
    }

    void record_mesh(cudaStream_t st, bool forces, double* eatom) {
        switch (order_p_) {
            case 4: record_mesh_p<4>(st, forces, eatom); break;
            case 5: record_mesh_p<5>(st, forces, eatom); break;
            case 6: record_mesh_p<6>(st, forces, eatom); break;
            default: record_mesh_p<8>(st, forces, eatom); break;
        }
    }

    Settings s_;
    std::vector<int> nref_;
    std::vector<double> cnref_, rcov_, r2r4_, c6ref_, r0ab_;
    int damp_ = kBJ;
    PairParams p_{};
    AtmParams a3_{};
    bool three_ = false, split_ = false, use_split_cn_ = false;
    double rmax_ = 0.0, ew_beta_ = 0.0, rc_cn_ = 14.0;
    int r6_ = 0, r8_ = 0, r12_ = 0, ntot_pair_ = 0, r_cn_ = 0;
    int nk_ = 0, nk_cn_ = 0;
    bool mesh_ = false;
    int order_p_ = 6;
    double spacing_A_ = 0.80;
    MeshDims md_{}, md_cn_{};
    DevBuf<float> mesh_grid_, cn_mesh_grid_;
    DevBuf<cufftComplex> mesh_spec_, cn_mesh_spec_, cn_mesh_work_;
    DevBuf<double> bmod_[3], bmod_cn_[3];
    loup::GpuFftHandle plan_f_ = loup::kNullFftHandle, plan_b_ = loup::kNullFftHandle;
    loup::GpuFftHandle plan_cn_f_ = loup::kNullFftHandle, plan_cn_b_ = loup::kNullFftHandle;
    bool plans_ = false, cn_plans_ = false;
    DevBuf<float> chan6_d_, chan12_d_;
    DevBuf<float4> qc6_d_, dqc6_d_;
    DevBuf<float2> qc12_d_, dqc12_d_;
    DevBuf<double> lam6_d_, lam12_d_, lam_all_d_;
    DevBuf<SplineCoef> t12_sp_d_, cn_khat_sp_d_;
    DevBuf<float> cn_u_d_, cn_self_d_;
    DevBuf<float4> cn_poly_d_;
    DevBuf<double> cn_lr_grad_;
    DevBuf<int3> kidx_d_, kidx_cn_d_;
    DevBuf<KVec> kvec_d_;
    DevBuf<double2> rho_d_, rho_cn_d_, rho_eta_d_;
    DevBuf<float3> frac_d_;
    int atm_proj_f_ = 0, atm_proj_e_ = 0, max_r_ = MAXREF;
    int n_ = 0, S_ = 0, nbins_ = 0, nb_[3] = {1, 1, 1}, end_bit_ = 1;
    size_t bytes_ = 0, sort_bytes_ = 0, smem_ = 0, smem3_f_ = 0, smem3_e_ = 0;
    DevBuf<Grid> grid_;
    DevBuf<float3> pw_;
    DevBuf<int> bin_of_, keys_, iota_, order_, bin_start_, species_, nref_d_;
    DevBuf<unsigned int> cn_max_bits_;
    DevBuf<float4> ps_;
    DevBuf<double> cn_, cn_grad_self_, cn_vir_self_, dedcn_, force_s_, eatom_, acc_;
    DevBuf<float> w_, dw_, cnref_d_, rcov_d_, q_d_, r0_d_, r0_pow_d_, c6_d_, dedcn_f_;
    DevBuf<unsigned char> sort_tmp_;
};

thread_local std::string tl_d3_error;

}  // namespace

Term* make_term(const Settings& settings, const Tables& tables, const char** why_not) {
    static thread_local std::string reason;
    auto refuse = [&](const char* text) -> Term* {
        reason = text;
        if (why_not) *why_not = reason.c_str();
        return nullptr;
    };
    if (settings.three_body && !(settings.three_body_cutoff_bohr > 0.0 &&
                                 settings.three_body_cutoff_bohr <= settings.pair_cutoff_bohr))
        return refuse("the three-body cutoff must be positive and no longer than the pair cutoff");
    if (settings.three_body && settings.smoothing_bohr >= settings.three_body_cutoff_bohr)
        return refuse("the switch width must be shorter than the three-body cutoff");
    if (settings.long_range != LongRange::None && settings.long_range != LongRange::Split)
        return refuse("the tail and mesh methods are not built in this version (PLAN.md S6-D05, S6-D06)");
    if (!(settings.pair_cutoff_bohr > 0.0) || !(settings.cn_cutoff_bohr > 0.0))
        return refuse("the cutoffs must be positive");
    if (settings.smoothing_bohr < 0.0 || settings.smoothing_bohr >= settings.pair_cutoff_bohr)
        return refuse("the switch width must lie between 0 and the pair cutoff");
    const bool zero = settings.damping == Damping::Zero || settings.damping == Damping::ZeroM;
    if (zero && !(settings.rs6 > 0.0 && settings.rs8 > 0.0))
        return refuse("the zero dampings need rs6 > 0 and rs8 > 0");
    return new D3Pair(settings, tables);
}

}  // namespace loup::dispersion

extern "C" {

const char* loup_d3_last_error(void) { return loup::dispersion::tl_d3_error.c_str(); }

int loup_d3_evaluate(const LoupD3Settings* settings, const LoupD3Tables* tables, int n_atoms,
                     const int* atomic_numbers, const double* positions, const double* cell, int repeat,
                     double* out_energy_ev, double* out_forces, double* out_virial, double* out_atom_energies,
                     double* out_ms) {
    using namespace loup::dispersion;
    tl_d3_error.clear();
    cudaStream_t st = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    double *d_pos = nullptr, *d_cell = nullptr, *d_e = nullptr, *d_f = nullptr, *d_v = nullptr, *d_ae = nullptr;
    int rc = 0;
    try {
        if (!settings || !tables || !atomic_numbers || !positions || !cell || !out_energy_ev)
            throw std::invalid_argument("a required pointer is NULL");
        Settings s;
        s.damping = static_cast<Damping>(settings->damping);
        if (settings->damping < 0 || settings->damping > 3) throw std::invalid_argument("damping must be 0..3");
        s.s6 = settings->s6; s.s8 = settings->s8; s.a1 = settings->a1; s.a2 = settings->a2;
        s.rs6 = settings->rs6; s.rs8 = settings->rs8; s.alpha = settings->alpha; s.beta = settings->beta;
        s.pair_cutoff_bohr = settings->pair_cutoff_bohr;
        s.cn_cutoff_bohr = settings->cn_cutoff_bohr;
        s.smoothing_bohr = settings->smoothing_bohr;
        s.three_body = settings->three_body != 0;
        s.three_body_cutoff_bohr = settings->three_body_cutoff_bohr;
        s.long_range = static_cast<LongRange>(settings->long_range);
        s.mesh_spacing_A = settings->mesh_spacing_A;
        Tables t{tables->nref, tables->cnref, tables->rcov, tables->r2r4, tables->c6ref, tables->r0ab};
        const char* why = nullptr;
        std::unique_ptr<Term> term(make_term(s, t, &why));
        if (!term) throw std::invalid_argument(why);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        std::vector<int32_t> z(atomic_numbers, atomic_numbers + n_atoms);
        term->prepare(n_atoms, z.data(), cell, st);
        const size_t n = (size_t)n_atoms;
        CK(cudaMalloc(&d_pos, 3 * n * sizeof(double)));
        CK(cudaMalloc(&d_cell, 9 * sizeof(double)));
        CK(cudaMalloc(&d_e, sizeof(double)));
        CK(cudaMalloc(&d_f, 3 * n * sizeof(double)));
        CK(cudaMalloc(&d_v, 6 * sizeof(double)));
        CK(cudaMalloc(&d_ae, n * sizeof(double)));
        CK(cudaMemcpyAsync(d_pos, positions, 3 * n * sizeof(double), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_cell, cell, 9 * sizeof(double), cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(d_e, 0, sizeof(double), st));
        CK(cudaMemsetAsync(d_f, 0, 3 * n * sizeof(double), st));
        CK(cudaMemsetAsync(d_v, 0, 6 * sizeof(double), st));
        CK(cudaMemsetAsync(d_ae, 0, n * sizeof(double), st));
        const bool forces = out_forces || out_virial;
        Inputs in{st, d_pos, d_cell, forces, out_virial != nullptr};
        Outputs out{d_e, out_atom_energies ? d_ae : nullptr, forces ? d_f : nullptr, out_virial ? d_v : nullptr};
        // the evaluation is captured and replayed: the term must be capturable
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        try {
            term->record(in, out);
        } catch (...) {
            cudaStreamEndCapture(st, &graph);
            throw;
        }
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(out_energy_ev, d_e, sizeof(double), cudaMemcpyDeviceToHost));
        if (out_forces) CK(cudaMemcpy(out_forces, d_f, 3 * n * sizeof(double), cudaMemcpyDeviceToHost));
        if (out_virial) CK(cudaMemcpy(out_virial, d_v, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        if (out_atom_energies) CK(cudaMemcpy(out_atom_energies, d_ae, n * sizeof(double), cudaMemcpyDeviceToHost));
        if (repeat > 0 && out_ms) {
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            CK(cudaGraphLaunch(exec, st));                     // warm
            CK(cudaEventRecord(a, st));
            for (int r = 0; r < repeat; ++r) CK(cudaGraphLaunch(exec, st));
            CK(cudaEventRecord(b, st));
            CK(cudaEventSynchronize(b));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, a, b));
            *out_ms = ms / repeat;
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        }
    } catch (const std::exception& e) {
        tl_d3_error = std::string("loup_d3_evaluate: ") + e.what();
        rc = -1;
    }
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    for (double* p : {d_pos, d_cell, d_e, d_f, d_v, d_ae}) if (p) cudaFree(p);
    if (st) cudaStreamDestroy(st);
    return rc;
}

// A term kept across calls (the tiled execution, S6-D09): prepared once for the atoms and the cell's bin counts,
// recorded on its own stream at each call (not captured: one call per host step).
struct LoupD3 {
    std::unique_ptr<loup::dispersion::Term> term;
    cudaStream_t stream = nullptr;
    int n = 0;
    double *pos = nullptr, *cell = nullptr, *e = nullptr, *f = nullptr, *v = nullptr, *ae = nullptr;
};

LoupD3* loup_d3_create(const LoupD3Settings* settings, const LoupD3Tables* tables, int n_atoms,
                       const int* atomic_numbers, const double* cell) {
    using namespace loup::dispersion;
    tl_d3_error.clear();
    LoupD3* ctx = new LoupD3();
    try {
        if (!settings || !tables || !atomic_numbers || !cell || n_atoms < 1)
            throw std::invalid_argument("a required pointer is NULL, or no atoms");
        if (settings->damping < 0 || settings->damping > 3) throw std::invalid_argument("damping must be 0..3");
        Settings s;
        s.damping = static_cast<Damping>(settings->damping);
        s.s6 = settings->s6; s.s8 = settings->s8; s.a1 = settings->a1; s.a2 = settings->a2;
        s.rs6 = settings->rs6; s.rs8 = settings->rs8; s.alpha = settings->alpha; s.beta = settings->beta;
        s.pair_cutoff_bohr = settings->pair_cutoff_bohr;
        s.cn_cutoff_bohr = settings->cn_cutoff_bohr;
        s.smoothing_bohr = settings->smoothing_bohr;
        s.three_body = settings->three_body != 0;
        s.three_body_cutoff_bohr = settings->three_body_cutoff_bohr;
        s.long_range = static_cast<LongRange>(settings->long_range);
        s.mesh_spacing_A = settings->mesh_spacing_A;
        Tables t{tables->nref, tables->cnref, tables->rcov, tables->r2r4, tables->c6ref, tables->r0ab};
        const char* why = nullptr;
        ctx->term.reset(make_term(s, t, &why));
        if (!ctx->term) throw std::invalid_argument(why);
        CK(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
        std::vector<int32_t> z(atomic_numbers, atomic_numbers + n_atoms);
        ctx->term->prepare(n_atoms, z.data(), cell, ctx->stream);
        const size_t n = (size_t)n_atoms;
        ctx->n = n_atoms;
        CK(cudaMalloc(&ctx->pos, 3 * n * sizeof(double)));
        CK(cudaMalloc(&ctx->cell, 9 * sizeof(double)));
        CK(cudaMalloc(&ctx->e, sizeof(double)));
        CK(cudaMalloc(&ctx->f, 3 * n * sizeof(double)));
        CK(cudaMalloc(&ctx->v, 6 * sizeof(double)));
        CK(cudaMalloc(&ctx->ae, n * sizeof(double)));
        return ctx;
    } catch (const std::exception& e) {
        tl_d3_error = std::string("loup_d3_create: ") + e.what();
        loup_d3_destroy(ctx);
        return nullptr;
    }
}

int loup_d3_compute(LoupD3* ctx, const double* positions, const double* cell, double* out_energy_ev,
                    double* out_forces, double* out_virial, double* out_atom_energies) {
    using namespace loup::dispersion;
    tl_d3_error.clear();
    try {
        if (!ctx || !ctx->term || !positions || !cell || !out_energy_ev)
            throw std::invalid_argument("a required pointer is NULL");
        cudaStream_t st = ctx->stream;
        const size_t n = (size_t)ctx->n;
        CK(cudaMemcpyAsync(ctx->pos, positions, 3 * n * sizeof(double), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(ctx->cell, cell, 9 * sizeof(double), cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(ctx->e, 0, sizeof(double), st));
        CK(cudaMemsetAsync(ctx->f, 0, 3 * n * sizeof(double), st));
        CK(cudaMemsetAsync(ctx->v, 0, 6 * sizeof(double), st));
        CK(cudaMemsetAsync(ctx->ae, 0, n * sizeof(double), st));
        const bool forces = out_forces || out_virial;
        Inputs in{st, ctx->pos, ctx->cell, forces, out_virial != nullptr};
        Outputs out{ctx->e, out_atom_energies ? ctx->ae : nullptr, forces ? ctx->f : nullptr,
                    out_virial ? ctx->v : nullptr};
        ctx->term->record(in, out);
        CK(cudaMemcpyAsync(out_energy_ev, ctx->e, sizeof(double), cudaMemcpyDeviceToHost, st));
        if (out_forces) CK(cudaMemcpyAsync(out_forces, ctx->f, 3 * n * sizeof(double), cudaMemcpyDeviceToHost, st));
        if (out_virial) CK(cudaMemcpyAsync(out_virial, ctx->v, 6 * sizeof(double), cudaMemcpyDeviceToHost, st));
        if (out_atom_energies)
            CK(cudaMemcpyAsync(out_atom_energies, ctx->ae, n * sizeof(double), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return 0;
    } catch (const std::exception& e) {
        tl_d3_error = std::string("loup_d3_compute: ") + e.what();
        return -1;
    }
}

size_t loup_d3_device_bytes(const LoupD3* ctx) {
    if (!ctx || !ctx->term) return 0;
    return ctx->term->device_bytes() + (size_t)ctx->n * 8 * sizeof(double) + 16 * sizeof(double);
}

void loup_d3_destroy(LoupD3* ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    ctx->term.reset();
    for (double* p : {ctx->pos, ctx->cell, ctx->e, ctx->f, ctx->v, ctx->ae}) if (p) cudaFree(p);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

}  // extern "C"
