// The batched FP32 smooth PME mesh of the D3 split sum (Opt-A12: Casimir-Polder rank-reduced + 1st-order BJ-r^-12
// pair SPME + compact-support C^3 spectral-CN SPME), included by d3_pair.cu inside its anonymous namespace after
// d3_split.cuh (needs src/pme_common.cuh included before).
//
// - Pair SPME: <= 9 batched FP32 channels (r6<=4, r8<=3, r12<=2) transformed in a single cufftPlanMany R2C/C2R pair,
//   order P=6 (default), h=0.80 A, FP64 k-space energy/virial accumulation with tabulated T6/T8/T12 splines (0 FP64
//   exp/erfc + b >= T_BMAX sphere skip), 1 warp/atom spread & gather with SMEM broadcast, fast wrap (no % div), and
//   pure FP32 inner gather accumulation (matching FP32 dedq grid).
// - CN SPME: <= 2 batched FP32 channels on an ultra-coarse h=2.0 A, P=4 grid (20^3 = 64 KB at 5k atoms), with exact
//   adjoint VJP (forces + reciprocal CN virial in FP64) in Pass 3.

using loup::pme::CufftApi;
using loup::pme::cufft_api;
using loup::pme::bspline;
using loup::pme::MeshDims;
using loup::pme::pme_moduli;
using loup::pme::pme_good_size;

#define CF(x) do { cufftResult r_ = (x); if (r_ != CUFFT_SUCCESS) \
    throw std::runtime_error(std::string("D3 mesh: cuFFT error ") + std::to_string((int)r_) + " at " + __FILE__ + \
                             ":" + std::to_string(__LINE__)); } while (0)

__device__ __forceinline__ int fast_wrap(int idx, int K) {
    return idx >= K ? (idx - K) : idx;
}

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int o = 16; o; o >>= 1) v += loup_shfl_xor32(v, o);
    return v;
}

template <int P>
__device__ __forceinline__ void mesh_weights_smem(const float3 f, const MeshDims& d, float (&m)[3][P],
                                                  float (&dm)[3][P], int (&base)[3]) {
    const float fr[3] = {f.x - floorf(f.x), f.y - floorf(f.y), f.z - floorf(f.z)};
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        const float u = fr[a] * d.k[a];
        const int iu = min((int)u, d.k[a] - 1);
        base[a] = iu;
        float lm[P], ldm[P];
        bspline<P>(u - iu, lm, ldm);
        #pragma unroll
        for (int j = 0; j < P; ++j) {
            m[a][j] = lm[j];
            dm[a][j] = ldm[j];
        }
    }
}

// ------------------------------------------------------------------ Pair SPME (batched FP32 grid, FP64 k-space)

// 1 warp (32 lanes) per atom, 4 warps/block (128 threads): lane 0 computes mesh_weights<P> and channel values into
// static SMEM, then all 32 lanes scatter all C_tot <= 9 channels in coalesced Z-order with branchless fast_wrap.
template <int P>
__global__ LOUP_HIP_BOUNDS(128) void pme_spread_pair_kernel(
        int n, int r6, int r8, int r12, MeshDims d, const float3* __restrict__ frac,
        const float4* __restrict__ ps, const float* __restrict__ r2r4,
        const float4* __restrict__ qc6_4, const float2* __restrict__ qc12_2,
        float* __restrict__ grid) {
    __shared__ float s_m[4][3][P];
    __shared__ float s_dm_tmp[4][3][P];
    __shared__ int s_base[4][3];
    __shared__ float s_v[4][SPLIT_MAX_PAIR_CH];
    const int wib = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + wib;
    const int ntot = r6 + r8 + r12;
    if (i < n && lane == 0) {
        const float4 q6v = qc6_4[i];
        const float q6a[4] = {q6v.x, q6v.y, q6v.z, q6v.w};
        const float q8s = (r8 > 0) ? (1.7320508f * r2r4[__float_as_int(ps[i].w)]) : 0.0f;
        const float2 q12v = (r12 > 0) ? qc12_2[i] : make_float2(0.0f, 0.0f);
        const float q12a[2] = {q12v.x, q12v.y};
        for (int c = 0; c < r6; ++c) s_v[wib][c] = q6a[c];
        for (int c = 0; c < r8; ++c) s_v[wib][r6 + c] = q8s * q6a[c];
        for (int c = 0; c < r12; ++c) s_v[wib][r6 + r8 + c] = q12a[c];
        mesh_weights_smem<P>(frac[i], d, s_m[wib], s_dm_tmp[wib], s_base[wib]);
    }
    loup_sync32();
    if (i >= n) return;
    const int b0 = s_base[wib][0], b1 = s_base[wib][1], b2 = s_base[wib][2];
    const int K0 = d.k[0], K1 = d.k[1], K2 = d.k[2];
    const size_t pts = (size_t)K0 * K1 * K2;
    const int P2 = P * P, P3 = P * P * P;
    for (int idx = lane; idx < P3; idx += 32) {
        const int x = idx / P2;
        const int rem = idx - x * P2;
        const int y = rem / P;
        const int z = rem - y * P;
        const int gx = fast_wrap(b0 + x, K0);
        const int gy = fast_wrap(b1 + y, K1);
        const int gz = fast_wrap(b2 + z, K2);
        const float w = s_m[wib][0][x] * s_m[wib][1][y] * s_m[wib][2][z];
        const size_t gidx = ((size_t)gx * K1 + gy) * K2 + gz;
        for (int c = 0; c < ntot; ++c)
            atomicAdd(&grid[(size_t)c * pts + gidx], s_v[wib][c] * w);
    }
}

// Fused multi-channel k-space kernel: skips k >= 2*beta*T_BMAX (>60% of cube!), uses tabulated C^1 cubic Hermite
// splines for T6, T8, T12 (zero FP64 exp/erfc!), accumulates exact FP64 energy & virial, scales spectrum in-place.
__global__ LOUP_HIP_BOUNDS(128) void pme_kspace_pair_kernel(
        MeshDims d, const Grid* __restrict__ gp, double beta, double s6, double s8,
        int r6, int r8, int r12, const double* __restrict__ lam_all,
        const SplineCoef* __restrict__ t_sp,
        const double* __restrict__ bmod0, const double* __restrict__ bmod1, const double* __restrict__ bmod2,
        cufftComplex* __restrict__ spec, double* __restrict__ acc) {
    const int h2 = d.k[2] / 2 + 1;
    const long long half = (long long)d.k[0] * d.k[1] * h2;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double e_tot = 0.0, v[6] = {0, 0, 0, 0, 0, 0};
    bool active = false;
    if (t < half) {
        const int m2 = (int)(t % h2), m1 = (int)((t / h2) % d.k[1]), m0 = (int)(t / ((long long)h2 * d.k[1]));
        const int n0 = m0 <= d.k[0] / 2 ? m0 : m0 - d.k[0];
        const int n1 = m1 <= d.k[1] / 2 ? m1 : m1 - d.k[1];
        const Grid& g = *gp;
        const float kmax_f = (float)(2.0 * beta * T_BMAX * 1.005);
        const float TWO_PI_F = 6.2831853f;
        const float kxf = TWO_PI_F * ((float)g.inv[0] * n0 + (float)g.inv[1] * n1 + (float)g.inv[2] * m2);
        const float kyf = TWO_PI_F * ((float)g.inv[3] * n0 + (float)g.inv[4] * n1 + (float)g.inv[5] * m2);
        const float kzf = TWO_PI_F * ((float)g.inv[6] * n0 + (float)g.inv[7] * n1 + (float)g.inv[8] * m2);
        const int ntot = r6 + r8 + r12;
        if (kxf * kxf + kyf * kyf + kzf * kzf > kmax_f * kmax_f) {
            for (int c = 0; c < ntot; ++c) spec[(size_t)c * half + t] = make_cuComplex(0.0f, 0.0f);
        } else {
            const double TWO_PI = 6.283185307179586;
            const double kx = TWO_PI * (g.inv[0] * n0 + g.inv[1] * n1 + g.inv[2] * m2);
            const double ky = TWO_PI * (g.inv[3] * n0 + g.inv[4] * n1 + g.inv[5] * m2);
            const double kz = TWO_PI * (g.inv[6] * n0 + g.inv[7] * n1 + g.inv[8] * m2);
            const double k2 = kx * kx + ky * ky + kz * kz;
            const double kmax = 2.0 * beta * T_BMAX;
            if (k2 >= kmax * kmax) {
                for (int c = 0; c < ntot; ++c) spec[(size_t)c * half + t] = make_cuComplex(0.0f, 0.0f);
            } else {
                active = true;
                const double k = sqrt(k2);
                const double inv_2b = 0.5 / beta;
                const double b = k * inv_2b;
                const double inv_hb = (double)T_KNOTS / T_BMAX;
                const double PI15 = 5.568327996831708;
                const double b2 = beta * beta, b3 = b2 * beta, b5 = b3 * b2;
                double hh6 = 0.0, dh6 = 0.0, hh8 = 0.0, dh8 = 0.0, hh12 = 0.0, dh12 = 0.0;
                if (r6 > 0) {
                    double t6, dt6;
                    eval_cubic_spline(b, inv_hb, T_KNOTS, t_sp, t6, dt6);
                    const double pre6 = PI15 * b3 * 0.5;
                    hh6 = pre6 * t6;
                    dh6 = pre6 * dt6 * inv_2b;
                }
                if (r8 > 0) {
                    double t8, dt8;
                    eval_cubic_spline(b, inv_hb, T_KNOTS, t_sp + T_KNOTS, t8, dt8);
                    const double pre8 = PI15 * b5 * (1.0 / 6.0);
                    hh8 = pre8 * t8;
                    dh8 = pre8 * dt8 * inv_2b;
                }
                if (r12 > 0) {
                    double t12, dt12;
                    eval_cubic_spline(b, inv_hb, T_KNOTS, t_sp + 2 * T_KNOTS, t12, dt12);
                    const double pre12 = PI15 * (b5 * b2 * b2) * (1.0 / 120.0);
                    hh12 = pre12 * t12;
                    dh12 = pre12 * dt12 * inv_2b;
                }
                const double B = bmod0[m0] * bmod1[m1] * bmod2[m2];
                const double w = (m2 == 0 || (d.k[2] % 2 == 0 && m2 == d.k[2] / 2)) ? 1.0 : 2.0;
                const double base_vol = B / (2.0 * g.vol);
                const double f6_base = -s6 * base_vol;
                const double f8_base = -s8 * base_vol;
                const double f12_base = +s6 * base_vol;
                double s6_a2 = 0.0, s8_a2 = 0.0, s12_a2 = 0.0;
                const double c6_mul = 2.0 * f6_base * hh6;
                const double c8_mul = 2.0 * f8_base * hh8;
                const double c12_mul = 2.0 * f12_base * hh12;
                for (int c = 0; c < ntot; ++c) {
                    const double l = lam_all[c];
                    double a2;
                    if (t == 0) {
                        const double zx = acc[8 + c];
                        a2 = zx * zx;
                        const double scale2 = (c < r6) ? (c6_mul * l) : (c < r6 + r8) ? (c8_mul * l) : (c12_mul * l);
                        // Keep exact FP64 k=0 potential phi0_c = 2*ck*sum(v) out of FP32 C2R (0 DC in FFT!)
                        acc[8 + SPLIT_MAX_PAIR_CH + c] = scale2 * zx;
                        spec[(size_t)c * half + 0] = make_cuComplex(0.0f, 0.0f);
                    } else {
                        const cufftComplex z = spec[(size_t)c * half + t];
                        a2 = (double)(z.x * z.x + z.y * z.y);
                        const float sc2 = (float)((c < r6) ? (c6_mul * l) : (c < r6 + r8) ? (c8_mul * l) : (c12_mul * l));
                        spec[(size_t)c * half + t] = make_cuComplex(sc2 * z.x, sc2 * z.y);
                    }
                    if (c < r6) s6_a2 += l * a2;
                    else if (c < r6 + r8) s8_a2 += l * a2;
                    else s12_a2 += l * a2;
                }
                e_tot = w * (f6_base * hh6 * s6_a2 + f8_base * hh8 * s8_a2 + f12_base * hh12 * s12_a2);
                const double dk_tot = w * (f6_base * dh6 * s6_a2 + f8_base * dh8 * s8_a2 + f12_base * dh12 * s12_a2);
                if (k > 0.0) {
                    const double dk = dk_tot / k;
                    v[0] = -dk * kx * kx; v[1] = -dk * kx * ky; v[2] = -dk * kx * kz;
                    v[3] = -dk * ky * ky; v[4] = -dk * ky * kz; v[5] = -dk * kz * kz;
                }
                v[0] -= e_tot; v[3] -= e_tot; v[5] -= e_tot;
            }
        }
    }
    if (loup_ballot32(active) == 0u) return;
    e_tot = warp_sum(e_tot);
    for (int q = 0; q < 6; ++q) v[q] = warp_sum(v[q]);
    if ((threadIdx.x & 31) == 0 && (e_tot != 0.0 || v[0] != 0.0)) {
        atomicAdd(&acc[0], e_tot);
        for (int q = 0; q < 6; ++q) atomicAdd(&acc[1 + q], v[q]);
    }
}

// 1 warp (32 lanes) per atom: lane 0 populates static SMEM, all 32 lanes contract all channels in pure FP32
// (matching FP32 dedq grid, avoiding 1:64 FP64 throttle!) and warp-reduce 5 doubles into eatom, force_s, dedcn.
template <int P, bool FORCES>
__global__ LOUP_HIP_BOUNDS(128) void pme_gather_pair_kernel(
        int n, int r6, int r8, int r12, MeshDims d, const Grid* __restrict__ gp,
        const float3* __restrict__ frac, const float4* __restrict__ ps, const float* __restrict__ r2r4,
        const float4* __restrict__ qc6_4, const float4* __restrict__ dqc6_4,
        const float2* __restrict__ qc12_2, const float2* __restrict__ dqc12_2,
        const float* __restrict__ dedq, const double* __restrict__ acc, double* __restrict__ eatom,
        double* __restrict__ force_s, double* __restrict__ dedcn) {
    __shared__ float s_m[4][3][P];
    __shared__ float s_dm[4][3][P];
    __shared__ int s_base[4][3];
    __shared__ float s_v[4][SPLIT_MAX_PAIR_CH];
    __shared__ float s_dv[4][SPLIT_MAX_PAIR_CH];
    const int wib = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + wib;
    const int ntot = r6 + r8 + r12;
    if (i < n && lane == 0) {
        const float4 q6v = qc6_4[i];
        const float q6a[4] = {q6v.x, q6v.y, q6v.z, q6v.w};
        const float q8s = (r8 > 0) ? (1.7320508f * r2r4[__float_as_int(ps[i].w)]) : 0.0f;
        const float2 q12v = (r12 > 0) ? qc12_2[i] : make_float2(0.0f, 0.0f);
        const float q12a[2] = {q12v.x, q12v.y};
        for (int c = 0; c < r6; ++c) s_v[wib][c] = q6a[c];
        for (int c = 0; c < r8; ++c) s_v[wib][r6 + c] = q8s * q6a[c];
        for (int c = 0; c < r12; ++c) s_v[wib][r6 + r8 + c] = q12a[c];
        if constexpr (FORCES) {
            const float4 dq6v = dqc6_4[i];
            const float dq6a[4] = {dq6v.x, dq6v.y, dq6v.z, dq6v.w};
            const float2 dq12v = (r12 > 0) ? dqc12_2[i] : make_float2(0.0f, 0.0f);
            const float dq12a[2] = {dq12v.x, dq12v.y};
            for (int c = 0; c < r6; ++c) s_dv[wib][c] = dq6a[c];
            for (int c = 0; c < r8; ++c) s_dv[wib][r6 + c] = q8s * dq6a[c];
            for (int c = 0; c < r12; ++c) s_dv[wib][r6 + r8 + c] = dq12a[c];
        }
        mesh_weights_smem<P>(frac[i], d, s_m[wib], s_dm[wib], s_base[wib]);
    }
    loup_sync32();
    if (i >= n) return;
    const int b0 = s_base[wib][0], b1 = s_base[wib][1], b2 = s_base[wib][2];
    const int K0 = d.k[0], K1 = d.k[1], K2 = d.k[2];
    const size_t pts = (size_t)K0 * K1 * K2;
    const int P2 = P * P, P3 = P * P * P;
    float e_acc = 0.0f, dcn_acc = 0.0f, g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    for (int idx = lane; idx < P3; idx += 32) {
        const int x = idx / P2;
        const int rem = idx - x * P2;
        const int y = rem / P;
        const int z = rem - y * P;
        const int gx = fast_wrap(b0 + x, K0);
        const int gy = fast_wrap(b1 + y, K1);
        const int gz = fast_wrap(b2 + z, K2);
        const size_t gidx = ((size_t)gx * K1 + gy) * K2 + gz;
        float q_tot = 0.0f, dq_tot = 0.0f;
        for (int c = 0; c < ntot; ++c) {
            const float val = dedq[(size_t)c * pts + gidx];
            q_tot = fmaf(s_v[wib][c], val, q_tot);
            if constexpr (FORCES) dq_tot = fmaf(s_dv[wib][c], val, dq_tot);
        }
        const float mx = s_m[wib][0][x], my = s_m[wib][1][y], mz = s_m[wib][2][z];
        const float myz = my * mz;
        const float w = mx * myz;
        if (eatom) e_acc = fmaf(q_tot, w, e_acc);
        if constexpr (FORCES) {
            dcn_acc = fmaf(dq_tot, w, dcn_acc);
            g0 = fmaf(q_tot, s_dm[wib][0][x] * myz, g0);
            g1 = fmaf(q_tot, mx * s_dm[wib][1][y] * mz, g1);
            g2 = fmaf(q_tot, (mx * my) * s_dm[wib][2][z], g2);
        }
    }
    double e_d = eatom ? (double)warp_sum_f(e_acc) : 0.0;
    double dcn_d = 0.0, g0_d = 0.0, g1_d = 0.0, g2_d = 0.0;
    if constexpr (FORCES) {
        dcn_d = (double)warp_sum_f(dcn_acc);
        g0_d = (double)warp_sum_f(g0);
        g1_d = (double)warp_sum_f(g1);
        g2_d = (double)warp_sum_f(g2);
    }
    if (lane == 0) {
        // Add exact FP64 k=0 DC potential (kept out of FP32 C2R for zero DC rounding error)
        for (int c = 0; c < ntot; ++c) {
            const double phi0 = acc[8 + SPLIT_MAX_PAIR_CH + c];
            if (eatom) e_d += (double)s_v[wib][c] * phi0;
            if constexpr (FORCES) dcn_d += (double)s_dv[wib][c] * phi0;
        }
        if (eatom) eatom[i] += 0.5 * e_d;
        if constexpr (FORCES) {
            const Grid& g = *gp;
            const double ga[3] = {g0_d * K0, g1_d * K1, g2_d * K2};
            for (int b = 0; b < 3; ++b)
                force_s[3 * i + b] -= ga[0] * g.inv[3 * b] + ga[1] * g.inv[3 * b + 1] + ga[2] * g.inv[3 * b + 2];
            dedcn[i] += dcn_d;
        }
    }
}

// ------------------------------------------------------------------ CN SPME (P=4, h=2.0 A, r_cn<=2, FP32 grid, FP64 k-space)

// Spread static species density u_sp[sp, p] (when dedcn_f == nullptr) or adjoint density dedcn_f[i] * u_sp[sp, p].
// 1 warp per atom => only 2 iterations per thread for 4^3 = 64 stencil points (STACK:0 via SMEM broadcast).
__global__ LOUP_HIP_BOUNDS(128) void pme_spread_cn_kernel(
        int n, int r_cn, MeshDims d, const float3* __restrict__ frac,
        const float4* __restrict__ ps, const float* __restrict__ u_sp,
        const float* __restrict__ dedcn_f, float* __restrict__ grid) {
    __shared__ float s_m[4][3][CN_PME_ORDER];
    __shared__ float s_dm_tmp[4][3][CN_PME_ORDER];
    __shared__ int s_base[4][3];
    const int wib = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + wib;
    if (i < n && lane == 0) mesh_weights_smem<CN_PME_ORDER>(frac[i], d, s_m[wib], s_dm_tmp[wib], s_base[wib]);
    loup_sync32();
    if (i >= n) return;
    const int sp = __float_as_int(ps[i].w);
    const float sc = dedcn_f ? dedcn_f[i] : 1.0f;
    const float u0 = sc * u_sp[sp * SPLIT_MAX_CN_CH + 0];
    const float u1 = (r_cn > 1) ? (sc * u_sp[sp * SPLIT_MAX_CN_CH + 1]) : 0.0f;
    const int b0 = s_base[wib][0], b1 = s_base[wib][1], b2 = s_base[wib][2];
    const int K0 = d.k[0], K1 = d.k[1], K2 = d.k[2];
    const size_t pts = (size_t)K0 * K1 * K2;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = lane + it * 32;
        const int x = idx >> 4;
        const int y = (idx >> 2) & 3;
        const int z = idx & 3;
        const int gx = fast_wrap(b0 + x, K0);
        const int gy = fast_wrap(b1 + y, K1);
        const int gz = fast_wrap(b2 + z, K2);
        const float w = s_m[wib][0][x] * s_m[wib][1][y] * s_m[wib][2][z];
        const size_t gidx = ((size_t)gx * K1 + gy) * K2 + gz;
        atomicAdd(&grid[gidx], u0 * w);
        if (r_cn > 1) atomicAdd(&grid[pts + gidx], u1 * w);
    }
}

// Forward CN k-space: Phi_cn_k[p, t] = (B_cn / vol) * sum_q Khat_cn[p, q](k) * F_cn[q, t] (keeps F_cn intact for Pass 3).
__global__ LOUP_HIP_BOUNDS(128) void pme_kspace_cn_fwd_kernel(
        MeshDims d, const Grid* __restrict__ gp, int r_cn, const SplineCoef* __restrict__ cn_sp,
        const double* __restrict__ bmod0, const double* __restrict__ bmod1, const double* __restrict__ bmod2,
        const cufftComplex* __restrict__ F_cn, cufftComplex* __restrict__ Phi_k) {
    const int h2 = d.k[2] / 2 + 1;
    const long long half = (long long)d.k[0] * d.k[1] * h2;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= half) return;
    const int m2 = (int)(t % h2), m1 = (int)((t / h2) % d.k[1]), m0 = (int)(t / ((long long)h2 * d.k[1]));
    const int n0 = m0 <= d.k[0] / 2 ? m0 : m0 - d.k[0];
    const int n1 = m1 <= d.k[1] / 2 ? m1 : m1 - d.k[1];
    const Grid& g = *gp;
    const double TWO_PI = 6.283185307179586;
    const double kx = TWO_PI * (g.inv[0] * n0 + g.inv[1] * n1 + g.inv[2] * m2);
    const double ky = TWO_PI * (g.inv[3] * n0 + g.inv[4] * n1 + g.inv[5] * m2);
    const double kz = TWO_PI * (g.inv[6] * n0 + g.inv[7] * n1 + g.inv[8] * m2);
    const double k = sqrt(kx * kx + ky * ky + kz * kz);
    const double inv_h = (double)CN_KNOTS / CN_KMAX;
    const double B_vol = (bmod0[m0] * bmod1[m1] * bmod2[m2]) / g.vol;
    double k00, k01 = 0.0, k11 = 0.0, dk_tmp;
    eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp, k00, dk_tmp);
    k00 *= B_vol;
    const cufftComplex f0 = F_cn[t];
    if (r_cn == 1) {
        Phi_k[t] = make_cuComplex((float)(k00 * f0.x), (float)(k00 * f0.y));
    } else {
        eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + CN_KNOTS, k01, dk_tmp);
        eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + 2 * CN_KNOTS, k11, dk_tmp);
        k01 *= B_vol;
        k11 *= B_vol;
        const cufftComplex f1 = F_cn[half + t];
        Phi_k[t] = make_cuComplex((float)(k00 * f0.x + k01 * f1.x), (float)(k00 * f0.y + k01 * f1.y));
        Phi_k[half + t] = make_cuComplex((float)(k01 * f0.x + k11 * f1.x), (float)(k01 * f0.y + k11 * f1.y));
    }
}

// Forward CN gather (1 warp/atom, STACK:0, pure FP32 inner loop): adds sum_p u_{i,p} phi_p(r_i) - cn_self[sp] to cn[i],
// and stores cn_lr_grad[3*i + b] = -sum_p u_{i,p} grad_phi_p(r_i)[b] when FORCES is true.
template <bool FORCES>
__global__ LOUP_HIP_BOUNDS(128) void pme_gather_cn_fwd_kernel(
        int n, int r_cn, MeshDims d, const Grid* __restrict__ gp,
        const float3* __restrict__ frac, const float4* __restrict__ ps,
        const float* __restrict__ u_sp, const float* __restrict__ cn_self_sp,
        const float* __restrict__ phi_grid, double* __restrict__ cn, double* __restrict__ cn_lr_grad) {
    __shared__ float s_m[4][3][CN_PME_ORDER];
    __shared__ float s_dm[4][3][CN_PME_ORDER];
    __shared__ int s_base[4][3];
    const int wib = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + wib;
    if (i < n && lane == 0) mesh_weights_smem<CN_PME_ORDER>(frac[i], d, s_m[wib], s_dm[wib], s_base[wib]);
    loup_sync32();
    if (i >= n) return;
    const int sp = __float_as_int(ps[i].w);
    const float u0 = u_sp[sp * SPLIT_MAX_CN_CH + 0];
    const float u1 = (r_cn > 1) ? u_sp[sp * SPLIT_MAX_CN_CH + 1] : 0.0f;
    const int b0 = s_base[wib][0], b1 = s_base[wib][1], b2 = s_base[wib][2];
    const int K0 = d.k[0], K1 = d.k[1], K2 = d.k[2];
    const size_t pts = (size_t)K0 * K1 * K2;
    float val = 0.0f, g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = lane + it * 32;
        const int x = idx >> 4;
        const int y = (idx >> 2) & 3;
        const int z = idx & 3;
        const int gx = fast_wrap(b0 + x, K0);
        const int gy = fast_wrap(b1 + y, K1);
        const int gz = fast_wrap(b2 + z, K2);
        const size_t gidx = ((size_t)gx * K1 + gy) * K2 + gz;
        float q = u0 * phi_grid[gidx];
        if (r_cn > 1) q = fmaf(u1, phi_grid[pts + gidx], q);
        const float mx = s_m[wib][0][x], my = s_m[wib][1][y], mz = s_m[wib][2][z];
        const float myz = my * mz;
        val = fmaf(q, mx * myz, val);
        if constexpr (FORCES) {
            g0 = fmaf(q, s_dm[wib][0][x] * myz, g0);
            g1 = fmaf(q, mx * s_dm[wib][1][y] * mz, g1);
            g2 = fmaf(q, (mx * my) * s_dm[wib][2][z], g2);
        }
    }
    const double val_d = (double)warp_sum_f(val);
    double g0_d = 0.0, g1_d = 0.0, g2_d = 0.0;
    if constexpr (FORCES) {
        g0_d = (double)warp_sum_f(g0);
        g1_d = (double)warp_sum_f(g1);
        g2_d = (double)warp_sum_f(g2);
    }
    if (lane == 0) {
        cn[i] += val_d - (double)cn_self_sp[sp];
        if constexpr (FORCES) {
            const Grid& g = *gp;
            const double ga[3] = {g0_d * K0, g1_d * K1, g2_d * K2};
            for (int b = 0; b < 3; ++b)
                cn_lr_grad[3 * i + b] = -(ga[0] * g.inv[3 * b] + ga[1] * g.inv[3 * b + 1] + ga[2] * g.inv[3 * b + 2]);
        }
    }
}

// Adjoint CN k-space: Psi_adj_k = (B_cn / vol) * Khat_cn * F_eta (in-place on F_eta) AND accumulates exact FP64
// reciprocal CN virial into acc[1..6] (never acc[0]).
__global__ LOUP_HIP_BOUNDS(128) void pme_kspace_cn_adj_kernel(
        MeshDims d, const Grid* __restrict__ gp, int r_cn, const SplineCoef* __restrict__ cn_sp,
        const double* __restrict__ bmod0, const double* __restrict__ bmod1, const double* __restrict__ bmod2,
        const cufftComplex* __restrict__ F_cn, cufftComplex* __restrict__ F_eta, double* __restrict__ acc) {
    const int h2 = d.k[2] / 2 + 1;
    const long long half = (long long)d.k[0] * d.k[1] * h2;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double v[6] = {0, 0, 0, 0, 0, 0};
    if (t < half) {
        const int m2 = (int)(t % h2), m1 = (int)((t / h2) % d.k[1]), m0 = (int)(t / ((long long)h2 * d.k[1]));
        const int n0 = m0 <= d.k[0] / 2 ? m0 : m0 - d.k[0];
        const int n1 = m1 <= d.k[1] / 2 ? m1 : m1 - d.k[1];
        const Grid& g = *gp;
        const double TWO_PI = 6.283185307179586;
        const double kx = TWO_PI * (g.inv[0] * n0 + g.inv[1] * n1 + g.inv[2] * m2);
        const double ky = TWO_PI * (g.inv[3] * n0 + g.inv[4] * n1 + g.inv[5] * m2);
        const double kz = TWO_PI * (g.inv[6] * n0 + g.inv[7] * n1 + g.inv[8] * m2);
        const double k = sqrt(kx * kx + ky * ky + kz * kz);
        const double inv_h = (double)CN_KNOTS / CN_KMAX;
        const double B_vol = (bmod0[m0] * bmod1[m1] * bmod2[m2]) / g.vol;
        const double w = (m2 == 0 || (d.k[2] % 2 == 0 && m2 == d.k[2] / 2)) ? 1.0 : 2.0;
        double k00, dk00, k01 = 0.0, dk01 = 0.0, k11 = 0.0, dk11 = 0.0;
        eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp, k00, dk00);
        const cufftComplex c0 = F_cn[t];
        const cufftComplex e0 = F_eta[t];
        const double cr00 = (double)e0.x * c0.x + (double)e0.y * c0.y;
        double e_sum = k00 * cr00;
        double dk_sum = dk00 * cr00;
        if (r_cn == 1) {
            const double K00 = B_vol * k00;
            F_eta[t] = make_cuComplex((float)(K00 * e0.x), (float)(K00 * e0.y));
        } else {
            eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + CN_KNOTS, k01, dk01);
            eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + 2 * CN_KNOTS, k11, dk11);
            const cufftComplex c1 = F_cn[half + t];
            const cufftComplex e1 = F_eta[half + t];
            const double cr01 = ((double)e0.x * c1.x + (double)e0.y * c1.y) + ((double)e1.x * c0.x + (double)e1.y * c0.y);
            const double cr11 = (double)e1.x * c1.x + (double)e1.y * c1.y;
            e_sum += k01 * cr01 + k11 * cr11;
            dk_sum += dk01 * cr01 + dk11 * cr11;
            const double K00 = B_vol * k00, K01 = B_vol * k01, K11 = B_vol * k11;
            F_eta[t] = make_cuComplex((float)(K00 * e0.x + K01 * e1.x), (float)(K00 * e0.y + K01 * e1.y));
            F_eta[half + t] = make_cuComplex((float)(K01 * e0.x + K11 * e1.x), (float)(K01 * e0.y + K11 * e1.y));
        }
        const double ek = w * B_vol * e_sum;
        if (k > 0.0) {
            const double dk = w * B_vol * dk_sum / k;
            v[0] = -dk * kx * kx; v[1] = -dk * kx * ky; v[2] = -dk * kx * kz;
            v[3] = -dk * ky * ky; v[4] = -dk * ky * kz; v[5] = -dk * kz * kz;
        }
        v[0] -= ek; v[3] -= ek; v[5] -= ek;
    }
    for (int q = 0; q < 6; ++q) v[q] = warp_sum(v[q]);
    if ((threadIdx.x & 31) == 0) {
        for (int q = 0; q < 6; ++q)
            if (v[q] != 0.0) atomicAdd(&acc[1 + q], v[q]);
    }
}

// Adjoint CN gather (1 warp/atom, STACK:0, pure FP32 inner loop): adds -sum_p u_{i,p} grad_psi_adj_p(r_i) to force_s.
__global__ LOUP_HIP_BOUNDS(128) void pme_gather_cn_adj_kernel(
        int n, int r_cn, MeshDims d, const Grid* __restrict__ gp,
        const float3* __restrict__ frac, const float4* __restrict__ ps,
        const float* __restrict__ u_sp, const float* __restrict__ psi_grid,
        double* __restrict__ force_s) {
    __shared__ float s_m[4][3][CN_PME_ORDER];
    __shared__ float s_dm[4][3][CN_PME_ORDER];
    __shared__ int s_base[4][3];
    const int wib = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + wib;
    if (i < n && lane == 0) mesh_weights_smem<CN_PME_ORDER>(frac[i], d, s_m[wib], s_dm[wib], s_base[wib]);
    loup_sync32();
    if (i >= n) return;
    const int sp = __float_as_int(ps[i].w);
    const float u0 = u_sp[sp * SPLIT_MAX_CN_CH + 0];
    const float u1 = (r_cn > 1) ? u_sp[sp * SPLIT_MAX_CN_CH + 1] : 0.0f;
    const int b0 = s_base[wib][0], b1 = s_base[wib][1], b2 = s_base[wib][2];
    const int K0 = d.k[0], K1 = d.k[1], K2 = d.k[2];
    const size_t pts = (size_t)K0 * K1 * K2;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = lane + it * 32;
        const int x = idx >> 4;
        const int y = (idx >> 2) & 3;
        const int z = idx & 3;
        const int gx = fast_wrap(b0 + x, K0);
        const int gy = fast_wrap(b1 + y, K1);
        const int gz = fast_wrap(b2 + z, K2);
        const size_t gidx = ((size_t)gx * K1 + gy) * K2 + gz;
        float q = u0 * psi_grid[gidx];
        if (r_cn > 1) q = fmaf(u1, psi_grid[pts + gidx], q);
        const float mx = s_m[wib][0][x], my = s_m[wib][1][y], mz = s_m[wib][2][z];
        g0 = fmaf(q, s_dm[wib][0][x] * (my * mz), g0);
        g1 = fmaf(q, mx * s_dm[wib][1][y] * mz, g1);
        g2 = fmaf(q, (mx * my) * s_dm[wib][2][z], g2);
    }
    const double g0_d = (double)warp_sum_f(g0);
    const double g1_d = (double)warp_sum_f(g1);
    const double g2_d = (double)warp_sum_f(g2);
    if (lane == 0) {
        const Grid& g = *gp;
        const double ga[3] = {g0_d * K0, g1_d * K1, g2_d * K2};
        for (int b = 0; b < 3; ++b)
            force_s[3 * i + b] -= ga[0] * g.inv[3 * b] + ga[1] * g.inv[3 * b + 1] + ga[2] * g.inv[3 * b + 2];
    }
}
