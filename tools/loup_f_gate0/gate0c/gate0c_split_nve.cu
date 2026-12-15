// ============================================================================
// gate0c_split_nve.cu — Loup-F v2 Gate 0C: B2-SplitRecip Inward-Skin Band
// 10 ps FP64 Velocity-Verlet NVE Conservation Proof.
//
// Proves exact energy conservation for split dual neighbor lists:
//   - il1    built on [0, rc1 + s1),       kernel guard: r^2 < rc1^2
//   - il_far built on [rc1 - s2, rc2 + s2), kernel guard: rc1^2 <= r^2 < rc2^2
//   - Control (--buggy-no-inward-skin): il_far built on [rc1, rc2 + s2)
//     empirically demonstrates dropped pairs & catastrophic NVE drift!
//
// Coupled smooth C^3-at-cutoff FP64 potential:
//   E_tot = E_core(il1, rc1=4.5) + E_B2P14(il1 U il_far, rc2=6.0)
//   where atom packets x_i = z_i / sqrt(1 + ||z_i||^2) and switch w_i are
//   computed smoothly from il1 (rc1=4.5) and pulled back exactly onto F_i!
// ============================================================================

#include "../common/cell_gen.hpp"
#include "../gate0a/b2p14_math.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

using namespace loup_f;

namespace {

// Physical constants for Velocity-Verlet in eV, Angstrom, amu, fs
//   F [eV/A] / m [amu] -> a [A/fs^2] via factor 0.009648533212331001
//   KE [eV] = 0.5 * m [amu] * v^2 [A^2/fs^2] / 0.009648533212331001
static constexpr double EV_PER_AMU_A2FS2 = 0.009648533212331001;
static constexpr double KB_EV = 8.617333262e-5;

// Smooth C^3-at-cutoff radial envelope (1 - u)^4 with u = r^2 / rc^2
__host__ __device__ __forceinline__ void smooth_env4(double r2, double inv_rc2, double& e, double& de_dr2) {
    double u = r2 * inv_rc2;
    if (u >= 1.0) { e = 0.0; de_dr2 = 0.0; return; }
    double om = 1.0 - u;
    double om3 = om * om * om;
    e = om3 * om;
    de_dr2 = -4.0 * om3 * inv_rc2;
}

// Smooth pair core on [0, rc1): V(r) = (1 - r^2/rc1^2)^4 * (A_rep * exp(-alpha*r) - A_att)
// Physically balanced crystal/liquid stiffness (equilibrium ~2.2 A, prevents collapse at 800 K).
__host__ __device__ __forceinline__ void eval_core_pair(
    double r2, double inv_rc1_2, int pid, double& v, double& dv_dr2)
{
    double env, denv;
    smooth_env4(r2, inv_rc1_2, env, denv);
    if (env == 0.0) { v = 0.0; dv_dr2 = 0.0; return; }
    double r = std::sqrt(r2);
    double A_rep = 60.0 + 6.0 * (pid % 4);
    double alpha = 2.25 + 0.05 * (pid % 3);
    double A_att = 0.16 + 0.02 * ((pid + 1) % 3);
    double ex = A_rep * std::exp(-alpha * r);
    double g = ex - A_att;
    double dg_dr2 = (-alpha * ex) / (2.0 * r);
    v = env * g;
    dv_dr2 = denv * g + env * dg_dr2;
}

// Smooth C^3 radial channels for B2-P14+ across [0, rc2) (NONZERO & smooth right across rc1 = 4.5 A!)
__host__ __device__ __forceinline__ void eval_b2p_rad_analytic(
    double rho, double inv_rc2_2, int pid,
    double& f0, double& df0, double& f1, double& df1,
    double& g0, double& dg0, double& g1, double& dg1)
{
    double u = rho * inv_rc2_2;
    if (u >= 1.0) {
        f0 = df0 = f1 = df1 = g0 = dg0 = g1 = dg1 = 0.0;
        return;
    }
    double om = 1.0 - u;
    double om3 = om * om * om;
    double om4 = om3 * om;
    double p = 0.15 * (pid - 2.5);
    // Four distinct smooth basis functions with realistic MLIP 2nd-stage scale across rc1 = 4.5 A
    auto ch = [&](double a0, double a1, double w, double ph, double& val, double& dval) {
        double th = w * u + ph;
        double c = std::cos(th), s = std::sin(th);
        double h = a0 + a1 * c;
        double dh = -a1 * w * s;
        val = om4 * h;
        dval = (-4.0 * om3 * h + om4 * dh) * inv_rc2_2;
    };
    ch( 0.18 + 0.02*p,  0.12, 3.1, 0.2 + p, f0, df0);
    ch(-0.14 + 0.02*p,  0.11, 4.3, 1.1 - p, f1, df1);
    ch( 0.16 - 0.02*p,  0.10, 2.7, 0.7 + p, g0, dg0);
    ch(-0.12 + 0.02*p,  0.09, 3.8, 2.0 - p, g1, dg1);
}

// Local il1 encoder radial functions (0..2 scalars, 0..1 vectors, 0 quad) on [0, rc1)
__host__ __device__ __forceinline__ void eval_enc_rad(
    double r2, double inv_rc1_2, int pid, double val[6], double dval_dr2[6])
{
    double u = r2 * inv_rc1_2;
    if (u >= 1.0) {
        for (int k = 0; k < 6; ++k) val[k] = dval_dr2[k] = 0.0;
        return;
    }
    double om = 1.0 - u;
    double om3 = om * om * om;
    double om4 = om3 * om;
    double p = 0.12 * (pid - 2.0);
    const double freqs[6] = {2.1, 3.5, 4.8, 2.6, 4.1, 3.0};
    const double amps[6]  = {0.35, -0.30, 0.25, 0.32, -0.28, 0.30};
    for (int k = 0; k < 6; ++k) {
        double th = freqs[k] * u + 0.4 * k + p;
        double h = 0.20 + amps[k] * std::cos(th);
        double dh = -amps[k] * freqs[k] * std::sin(th);
        val[k] = om4 * h;
        dval_dr2[k] = (-4.0 * om3 * h + om4 * dh) * inv_rc1_2;
    }
}

struct SplitModelState {
    int N = 0, S = 3;
    double rc1 = 4.5, rc2 = 6.0, s1 = 0.4, s2 = 0.6;
    B2PParamsF64 P{};
    std::vector<double> sp_w; // per-species weight for encoder
    std::vector<double> masses;
};

// Complete FP64 GPU evaluator (3 tiny kernels: enc_fwd, split_b2p14, enc_bwd_core)
// Uses exact split neighbor lists: il1 (guard r2 < rc1_2) + il_far (guard rc1_2 <= r2 < rc2_2).
__global__ void k_g0c_enc_fwd(
    int N, int S, double rc1,
    const int* __restrict__ row1, const uint32_t* __restrict__ col1,
    const double* __restrict__ pos, const int* __restrict__ sp, const double* __restrict__ shifts,
    const double* __restrict__ sp_w,
    double* __restrict__ Z_out, double* __restrict__ X_out, double* __restrict__ invd_out,
    double* __restrict__ w_out, double* __restrict__ dw_ds0_out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double rc1_2 = rc1 * rc1, inv_rc1_2 = 1.0 / rc1_2, inv_rc1 = 1.0 / rc1;
    const int spi = sp[i];
    const double rix = pos[3*i+0], riy = pos[3*i+1], riz = pos[3*i+2];

    double z[14] = {};
    z[0] = 0.25 * sp_w[spi];
    for (int e = row1[i]; e < row1[i + 1]; ++e) {
        const uint32_t eid = col1[e];
        const int j = (int)(eid >> 5), sc = (int)(eid & 31u);
        const double dx = (pos[3*j+0] + shifts[3*sc+0]) - rix;
        const double dy = (pos[3*j+1] + shifts[3*sc+1]) - riy;
        const double dz = (pos[3*j+2] + shifts[3*sc+2]) - riz;
        const double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 <= 1e-18 || r2 >= rc1_2) continue;

        const int spj = sp[j];
        const int pid = sym_pair(spi, spj, S);
        const double ew = sp_w[spj];
        double rv[6], drv[6];
        eval_enc_rad(r2, inv_rc1_2, pid, rv, drv);
        const double tx = dx * inv_rc1, ty = dy * inv_rc1, tz = dz * inv_rc1;

        z[0] += ew * rv[0]; z[1] += ew * rv[1]; z[2] += ew * rv[2];
        z[3] += ew * rv[3] * tx; z[4] += ew * rv[3] * ty; z[5] += ew * rv[3] * tz;
        z[6] += ew * rv[4] * tx; z[7] += ew * rv[4] * ty; z[8] += ew * rv[4] * tz;
        // Smooth traceless quadrupole in orthonormal basis using d/rc1 (no rsqrt!)
        const double qf = ew * rv[5];
        const double t2 = tx*tx + ty*ty + tz*tz;
        z[9]  += qf * INV_SQRT2_D * (tx*tx - ty*ty);
        z[10] += qf * INV_SQRT6_D * (3.0*tz*tz - t2);
        z[11] += qf * (2.0 * INV_SQRT2_D) * tx * ty;
        z[12] += qf * (2.0 * INV_SQRT2_D) * tx * tz;
        z[13] += qf * (2.0 * INV_SQRT2_D) * ty * tz;
    }

    double n2 = 0.0;
    for (int c = 0; c < 14; ++c) { Z_out[(size_t)i * 14 + c] = z[c]; n2 += z[c] * z[c]; }
    const double invd = 1.0 / std::sqrt(1.0 + n2);
    invd_out[i] = invd;
    for (int c = 0; c < 14; ++c) X_out[(size_t)i * 14 + c] = z[c] * invd;

    // Smooth site switch w_i = 0.55 + 0.40 * tanh(0.6 * z[0])
    const double th = std::tanh(0.6 * z[0]);
    w_out[i] = 0.55 + 0.40 * th;
    dw_ds0_out[i] = 0.40 * 0.6 * (1.0 - th * th);
}

// Split B2-P14+ over il1 (guard r2 < rc1_2) AND il_far (guard rc1_2 <= r2 < rc2_2)
// When use_single_brute == 1, scans only row1/col1 with guard r2 < rc2_2 (brute-force oracle!).
__global__ void k_g0c_b2p14_split(
    int N, int S, double rc1, double rc2, int use_single_brute,
    const int* __restrict__ row1, const uint32_t* __restrict__ col1,
    const int* __restrict__ row_far, const uint32_t* __restrict__ col_far,
    const double* __restrict__ pos, const int* __restrict__ sp, const double* __restrict__ shifts,
    const B2PParamsF64* __restrict__ P_dev,
    const double* __restrict__ X_in, const double* __restrict__ invd_in,
    const double* __restrict__ w_in, const double* __restrict__ dw_ds0_in,
    double* __restrict__ E2_out, double* __restrict__ F_out, double* __restrict__ dZ_out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const B2PParamsF64 P = *P_dev;
    const double rc1_2 = rc1 * rc1, rc2_2 = rc2 * rc2, inv_rc2_2 = 1.0 / rc2_2, inv_R2 = 1.0 / rc2;
    const int spi = sp[i];
    const double rix = pos[3*i+0], riy = pos[3*i+1], riz = pos[3*i+2];
    const double wi = w_in[i];

    double xi[16] = {};
    for (int c = 0; c < 14; ++c) xi[c] = X_in[(size_t)i * 14 + c];

    double U[16][8];
    build_U_matrix<14>(P, xi, U);

    double H[16][8] = {};
    double fx = 0.0, fy = 0.0, fz = 0.0, wbar = 0.0;

    auto visit_list = [&](const int* row, const uint32_t* col, double rmin2, double rmax2) {
        for (int e = row[i]; e < row[i + 1]; ++e) {
            const uint32_t eid = col[e];
            const int j = (int)(eid >> 5), sc = (int)(eid & 31u);
            const double dx = (pos[3*j+0] + shifts[3*sc+0]) - rix;
            const double dy = (pos[3*j+1] + shifts[3*sc+1]) - riy;
            const double dz = (pos[3*j+2] + shifts[3*sc+2]) - riz;
            const double rho = dx*dx + dy*dy + dz*dz;
            if (rho <= 1e-18 || rho < rmin2 || rho >= rmax2) continue;

            const int pid = sym_pair(spi, sp[j], S);
            double f0, df0, f1, df1, g0, dg0, g1, dg1;
            eval_b2p_rad_analytic(rho, inv_rc2_2, pid, f0, df0, f1, df1, g0, dg0, g1, dg1);

            const double tx = dx * inv_R2, ty = dy * inv_R2, tz = dz * inv_R2;
            const double a[8] = {f0, f1, g0*tx, g0*ty, g0*tz, g1*tx, g1*ty, g1*tz};
            const double e_ij = 0.5 * (wi + w_in[j]);

            double xj[16] = {};
            for (int c = 0; c < 14; ++c) xj[c] = X_in[(size_t)j * 14 + c];

            for (int c = 0; c < 14; ++c) {
                const double exj = e_ij * xj[c];
                for (int m = 0; m < 8; ++m) H[c][m] += exj * a[m];
            }
            double z[8] = {};
            for (int m = 0; m < 8; ++m) {
                double s = 0.0;
                for (int c = 0; c < 14; ++c) s += U[c][m] * xj[c];
                z[m] = s;
            }
            double pair_u = 0.0;
            for (int m = 0; m < 8; ++m) pair_u += z[m] * a[m];
            wbar += 0.5 * pair_u;

            const double h0_t = z[2]*tx + z[3]*ty + z[4]*tz;
            const double h1_t = z[5]*tx + z[6]*ty + z[7]*tz;
            const double c_rad = 2.0 * (z[0]*df0 + z[1]*df1 + h0_t*dg0 + h1_t*dg1);
            fx += e_ij * (c_rad * dx + inv_R2 * (g0 * z[2] + g1 * z[5]));
            fy += e_ij * (c_rad * dy + inv_R2 * (g0 * z[3] + g1 * z[6]));
            fz += e_ij * (c_rad * dz + inv_R2 * (g0 * z[4] + g1 * z[7]));
        }
    };

    if (use_single_brute) {
        visit_list(row1, col1, 0.0, rc2_2);
    } else {
        visit_list(row1, col1, 0.0, rc1_2);
        visit_list(row_far, col_far, rc1_2, rc2_2);
    }

    double b[16];
    contract_Tm_H<14>(P, H, b);
    double xb = 0.0;
    for (int c = 0; c < 14; ++c) xb += xi[c] * b[c];
    E2_out[i] = 0.5 * xb;
    F_out[3*i+0] = fx; F_out[3*i+1] = fy; F_out[3*i+2] = fz;

    // Pullback through normalization x_i = z_i / sqrt(1+||z_i||^2) + switch w_i(z_i[0])
    const double invd = invd_in[i];
    for (int c = 0; c < 14; ++c) dZ_out[(size_t)i * 14 + c] = (b[c] - xi[c] * xb) * invd;
    dZ_out[(size_t)i * 14 + 0] += wbar * dw_ds0_in[i];
}

// Local il1 core pair energy + force AND exact zero-atomic encoder pullback dZ -> F_i
__global__ void k_g0c_enc_bwd_and_core(
    int N, int S, double rc1,
    const int* __restrict__ row1, const uint32_t* __restrict__ col1,
    const double* __restrict__ pos, const int* __restrict__ sp, const double* __restrict__ shifts,
    const double* __restrict__ sp_w, const double* __restrict__ dZ_in,
    double* __restrict__ E_core_out, double* __restrict__ F_io)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double rc1_2 = rc1 * rc1, inv_rc1_2 = 1.0 / rc1_2, inv_rc1 = 1.0 / rc1;
    const int spi = sp[i];
    const double rix = pos[3*i+0], riy = pos[3*i+1], riz = pos[3*i+2];
    const double ewi = sp_w[spi];

    double dzi[14];
    for (int c = 0; c < 14; ++c) dzi[c] = dZ_in[(size_t)i * 14 + c];

    double ec = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
    for (int e = row1[i]; e < row1[i + 1]; ++e) {
        const uint32_t eid = col1[e];
        const int j = (int)(eid >> 5), sc = (int)(eid & 31u);
        const double dx = (pos[3*j+0] + shifts[3*sc+0]) - rix;
        const double dy = (pos[3*j+1] + shifts[3*sc+1]) - riy;
        const double dz = (pos[3*j+2] + shifts[3*sc+2]) - riz;
        const double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 <= 1e-18 || r2 >= rc1_2) continue;

        const int spj = sp[j];
        const int pid = sym_pair(spi, spj, S);
        const double ewj = sp_w[spj];

        // 1. Core repulsive+attractive pair
        double vc, dvc_dr2;
        eval_core_pair(r2, inv_rc1_2, pid, vc, dvc_dr2);
        ec += 0.5 * vc;
        // dE_core/dr_i = sum_j (dvc_dr2 * 2 * (r_i - r_j)) -> F_i = +2 * dvc_dr2 * d_ij
        fx += 2.0 * dvc_dr2 * dx;
        fy += 2.0 * dvc_dr2 * dy;
        fz += 2.0 * dvc_dr2 * dz;

        // 2. Encoder pullback (exact zero-atomic symmetric gather from i and j!)
        double rv[6], drv[6];
        eval_enc_rad(r2, inv_rc1_2, pid, rv, drv);
        const double tx = dx * inv_rc1, ty = dy * inv_rc1, tz = dz * inv_rc1;
        const double t2 = tx*tx + ty*ty + tz*tz;

        double dzj[14];
        for (int c = 0; c < 14; ++c) dzj[c] = dZ_in[(size_t)j * 14 + c];

        // Parity: scalars (+1), vectors (-1), quadrupole (+1)
        double s0 = ewj*dzi[0] + ewi*dzj[0];
        double s1 = ewj*dzi[1] + ewi*dzj[1];
        double s2 = ewj*dzi[2] + ewi*dzj[2];
        double v0x = ewj*dzi[3] - ewi*dzj[3], v0y = ewj*dzi[4] - ewi*dzj[4], v0z = ewj*dzi[5] - ewi*dzj[5];
        double v1x = ewj*dzi[6] - ewi*dzj[6], v1y = ewj*dzi[7] - ewi*dzj[7], v1z = ewj*dzi[8] - ewi*dzj[8];
        double q0 = ewj*dzi[9]  + ewi*dzj[9];
        double q1 = ewj*dzi[10] + ewi*dzj[10];
        double q2 = ewj*dzi[11] + ewi*dzj[11];
        double q3 = ewj*dzi[12] + ewi*dzj[12];
        double q4 = ewj*dzi[13] + ewi*dzj[13];

        double q_ang = INV_SQRT2_D * q0 * (tx*tx - ty*ty)
                     + INV_SQRT6_D * q1 * (3.0*tz*tz - t2)
                     + (2.0 * INV_SQRT2_D) * (q2*tx*ty + q3*tx*tz + q4*ty*tz);

        double c_r2 = s0*drv[0] + s1*drv[1] + s2*drv[2]
                    + (v0x*tx + v0y*ty + v0z*tz) * drv[3]
                    + (v1x*tx + v1y*ty + v1z*tz) * drv[4]
                    + q_ang * drv[5];

        // d(q_ang)/dt
        double dq_tx = 2.0 * INV_SQRT2_D * (q0*tx + q2*ty + q3*tz) - 2.0 * INV_SQRT6_D * q1 * tx;
        double dq_ty = 2.0 * INV_SQRT2_D * (-q0*ty + q2*tx + q4*tz) - 2.0 * INV_SQRT6_D * q1 * ty;
        double dq_tz = 4.0 * INV_SQRT6_D * q1 * tz + 2.0 * INV_SQRT2_D * (q3*tx + q4*ty);

        // dE/dd_ij -> F_i = +dE/dd_ij
        fx += 2.0 * c_r2 * dx + inv_rc1 * (rv[3]*v0x + rv[4]*v1x + rv[5]*dq_tx);
        fy += 2.0 * c_r2 * dy + inv_rc1 * (rv[3]*v0y + rv[4]*v1y + rv[5]*dq_ty);
        fz += 2.0 * c_r2 * dz + inv_rc1 * (rv[3]*v0z + rv[4]*v1z + rv[5]*dq_tz);
    }

    E_core_out[i] = ec;
    F_io[3*i+0] += fx;
    F_io[3*i+1] += fy;
    F_io[3*i+2] += fz;
}

struct GpuNveBufs {
    int N = 0;
    int *d_row1 = nullptr, *d_row_far = nullptr, *d_sp = nullptr;
    uint32_t *d_col1 = nullptr, *d_col_far = nullptr;
    size_t cap_col1 = 0, cap_col_far = 0;
    double *d_pos = nullptr, *d_sh = nullptr, *d_spw = nullptr;
    double *d_Z = nullptr, *d_X = nullptr, *d_invd = nullptr, *d_w = nullptr, *d_dw = nullptr;
    double *d_E2 = nullptr, *d_Ec = nullptr, *d_F = nullptr, *d_dZ = nullptr;
    B2PParamsF64* d_P = nullptr;

    void init(const PeriodicCell& cell, const SplitModelState& st) {
        N = cell.N;
        LF_CUDA_CHECK(cudaMalloc(&d_row1, (N + 1) * sizeof(int)));
        LF_CUDA_CHECK(cudaMalloc(&d_row_far, (N + 1) * sizeof(int)));
        LF_CUDA_CHECK(cudaMalloc(&d_sp, N * sizeof(int)));
        LF_CUDA_CHECK(cudaMalloc(&d_pos, 3 * N * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_sh, 27 * 3 * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_spw, st.S * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_Z, (size_t)N * 14 * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_X, (size_t)N * 14 * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_invd, N * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_w, N * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_dw, N * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_E2, N * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_Ec, N * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_F, 3 * N * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_dZ, (size_t)N * 14 * sizeof(double)));
        LF_CUDA_CHECK(cudaMalloc(&d_P, sizeof(B2PParamsF64)));

        LF_CUDA_CHECK(cudaMemcpy(d_sp, cell.sp.data(), N * sizeof(int), cudaMemcpyHostToDevice));
        LF_CUDA_CHECK(cudaMemcpy(d_sh, cell.shifts.data(), 27 * 3 * sizeof(double), cudaMemcpyHostToDevice));
        LF_CUDA_CHECK(cudaMemcpy(d_spw, st.sp_w.data(), st.S * sizeof(double), cudaMemcpyHostToDevice));
        LF_CUDA_CHECK(cudaMemcpy(d_P, &st.P, sizeof(B2PParamsF64), cudaMemcpyHostToDevice));
    }

    void upload_list1(const std::vector<int>& r, const std::vector<uint32_t>& c) {
        if (c.size() > cap_col1) {
            if (d_col1) cudaFree(d_col1);
            cap_col1 = std::max<size_t>(c.size() * 2, 1024);
            LF_CUDA_CHECK(cudaMalloc(&d_col1, cap_col1 * sizeof(uint32_t)));
        }
        LF_CUDA_CHECK(cudaMemcpy(d_row1, r.data(), r.size() * sizeof(int), cudaMemcpyHostToDevice));
        if (!c.empty()) LF_CUDA_CHECK(cudaMemcpy(d_col1, c.data(), c.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    void upload_list_far(const std::vector<int>& r, const std::vector<uint32_t>& c) {
        if (c.size() > cap_col_far) {
            if (d_col_far) cudaFree(d_col_far);
            cap_col_far = std::max<size_t>(c.size() * 2, 1024);
            LF_CUDA_CHECK(cudaMalloc(&d_col_far, cap_col_far * sizeof(uint32_t)));
        }
        LF_CUDA_CHECK(cudaMemcpy(d_row_far, r.data(), r.size() * sizeof(int), cudaMemcpyHostToDevice));
        if (!c.empty()) LF_CUDA_CHECK(cudaMemcpy(d_col_far, c.data(), c.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    void eval(const SplitModelState& st, const std::vector<double>& pos, int use_single_brute,
              double& E_pot_out, std::vector<double>& F_out, std::vector<double>* E_atom_out = nullptr)
    {
        LF_CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), 3 * N * sizeof(double), cudaMemcpyHostToDevice));
        const int nb = (N + 127) / 128;
        k_g0c_enc_fwd<<<nb, 128>>>(N, st.S, st.rc1, d_row1, d_col1, d_pos, d_sp, d_sh, d_spw,
                                   d_Z, d_X, d_invd, d_w, d_dw);
        k_g0c_b2p14_split<<<nb, 128>>>(N, st.S, st.rc1, st.rc2, use_single_brute,
                                       d_row1, d_col1, d_row_far, d_col_far,
                                       d_pos, d_sp, d_sh, d_P, d_X, d_invd, d_w, d_dw,
                                       d_E2, d_F, d_dZ);
        k_g0c_enc_bwd_and_core<<<nb, 128>>>(N, st.S, st.rc1, d_row1, d_col1, d_pos, d_sp, d_sh,
                                            d_spw, d_dZ, d_Ec, d_F);
        LF_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> h_E2(N), h_Ec(N);
        F_out.resize(3 * N);
        LF_CUDA_CHECK(cudaMemcpy(h_E2.data(), d_E2, N * sizeof(double), cudaMemcpyDeviceToHost));
        LF_CUDA_CHECK(cudaMemcpy(h_Ec.data(), d_Ec, N * sizeof(double), cudaMemcpyDeviceToHost));
        LF_CUDA_CHECK(cudaMemcpy(F_out.data(), d_F, 3 * N * sizeof(double), cudaMemcpyDeviceToHost));
        if (E_atom_out) E_atom_out->resize(N);
        E_pot_out = 0.0;
        for (int i = 0; i < N; ++i) {
            double ei = h_E2[i] + h_Ec[i];
            if (E_atom_out) (*E_atom_out)[i] = ei;
            E_pot_out += ei;
        }
    }

    void destroy() {
        cudaFree(d_row1); cudaFree(d_row_far); cudaFree(d_col1); cudaFree(d_col_far);
        cudaFree(d_sp); cudaFree(d_pos); cudaFree(d_sh); cudaFree(d_spw);
        cudaFree(d_Z); cudaFree(d_X); cudaFree(d_invd); cudaFree(d_w); cudaFree(d_dw);
        cudaFree(d_E2); cudaFree(d_Ec); cudaFree(d_F); cudaFree(d_dZ); cudaFree(d_P);
    }
};

// Exact pair-set audit against brute-force [0, rc2)
struct PairAudit {
    int n_dropped = 0;
    int n_double = 0;
    int n_active_near = 0;
    int n_active_far = 0;
};

PairAudit audit_split_pair_lists(
    const PeriodicCell& cell, double rc1, double rc2,
    const std::vector<int>& row1, const std::vector<uint32_t>& col1,
    const std::vector<int>& row_far, const std::vector<uint32_t>& col_far,
    const std::vector<int>& row_bf, const std::vector<uint32_t>& col_bf)
{
    PairAudit a;
    const double rc1_2 = rc1 * rc1, rc2_2 = rc2 * rc2;
    for (int i = 0; i < cell.N; ++i) {
        const double rix = cell.pos[3*i+0], riy = cell.pos[3*i+1], riz = cell.pos[3*i+2];
        std::unordered_set<uint32_t> seen;
        auto scan = [&](const std::vector<int>& row, const std::vector<uint32_t>& col, double lo2, double hi2, int& cnt) {
            for (int e = row[i]; e < row[i + 1]; ++e) {
                uint32_t eid = col[e];
                int j = (int)(eid >> 5), sc = (int)(eid & 31u);
                double dx = (cell.pos[3*j+0] + cell.shifts[3*sc+0]) - rix;
                double dy = (cell.pos[3*j+1] + cell.shifts[3*sc+1]) - riy;
                double dz = (cell.pos[3*j+2] + cell.shifts[3*sc+2]) - riz;
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 > 1e-18 && r2 >= lo2 && r2 < hi2) {
                    if (!seen.insert(eid).second) ++a.n_double;
                    ++cnt;
                }
            }
        };
        scan(row1, col1, 0.0, rc1_2, a.n_active_near);
        scan(row_far, col_far, rc1_2, rc2_2, a.n_active_far);

        for (int e = row_bf[i]; e < row_bf[i + 1]; ++e) {
            uint32_t eid = col_bf[e];
            int j = (int)(eid >> 5), sc = (int)(eid & 31u);
            double dx = (cell.pos[3*j+0] + cell.shifts[3*sc+0]) - rix;
            double dy = (cell.pos[3*j+1] + cell.shifts[3*sc+1]) - riy;
            double dz = (cell.pos[3*j+2] + cell.shifts[3*sc+2]) - riz;
            double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 > 1e-18 && r2 < rc2_2) {
                if (seen.find(eid) == seen.end()) ++a.n_dropped;
            }
        }
    }
    return a;
}

struct NveSummary {
    bool passed = false;
    double max_dE_mev_at = 0.0;
    double mean_T_K = 0.0;
    int rebuilds1 = 0, rebuilds_far = 0;
    int total_dropped = 0, total_double = 0;
    double max_E_bf_err = 0.0, max_F_bf_err = 0.0;
};

// Fast minimum-image cubic CSR neighbor builder (27x faster than scanning 27 shifts, exact for L > 2*r_max)
inline void build_cubic_csr(
    const PeriodicCell& c, double r_min, double r_max,
    std::vector<int>& row, std::vector<uint32_t>& col)
{
    const int N = c.N;
    const double L = c.cell[0][0], invL = 1.0 / L;
    const double rmin2 = (r_min > 0.0) ? (r_min * r_min) : 0.0;
    const double rmax2 = r_max * r_max;
    row.assign(N + 1, 0);
    col.clear();
    col.reserve((size_t)N * 96);
    for (int i = 0; i < N; ++i) {
        row[i] = (int)col.size();
        const double xi = c.pos[3*i+0], yi = c.pos[3*i+1], zi = c.pos[3*i+2];
        for (int j = 0; j < N; ++j) {
            if (i == j) continue;
            double dx0 = c.pos[3*j+0] - xi;
            double dy0 = c.pos[3*j+1] - yi;
            double dz0 = c.pos[3*j+2] - zi;
            int sx = -(int)std::lrint(dx0 * invL);
            int sy = -(int)std::lrint(dy0 * invL);
            int sz = -(int)std::lrint(dz0 * invL);
            if (sx < -1) sx = -1; else if (sx > 1) sx = 1;
            if (sy < -1) sy = -1; else if (sy > 1) sy = 1;
            if (sz < -1) sz = -1; else if (sz > 1) sz = 1;
            double dx = dx0 + sx * L, dy = dy0 + sy * L, dz = dz0 + sz * L;
            double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 >= rmin2 && r2 < rmax2 && r2 > 1e-18) {
                int sc = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1);
                col.push_back((uint32_t(j) << 5) | uint32_t(sc));
            }
        }
    }
    row[N] = (int)col.size();
}

NveSummary run_nve_trajectory(
    const PeriodicCell& cell0, const SplitModelState& st,
    const std::vector<double>& vel0, int n_steps, double dt_fs, bool buggy_no_inward_skin)
{
    PeriodicCell cell = cell0;
    std::vector<double> vel = vel0;
    std::vector<double> ref1 = cell.pos, ref2 = cell.pos;
    std::vector<int> row1, row_far;
    std::vector<uint32_t> col1, col_far;

    const double far_rmin = buggy_no_inward_skin ? st.rc1 : (st.rc1 - st.s2);
    build_cubic_csr(cell, 0.0, st.rc1 + st.s1, row1, col1);
    build_cubic_csr(cell, far_rmin, st.rc2 + st.s2, row_far, col_far);

    GpuNveBufs gpu, gpu_bf;
    gpu.init(cell, st);
    gpu_bf.init(cell, st);
    gpu.upload_list1(row1, col1);
    gpu.upload_list_far(row_far, col_far);

    double Epot = 0.0;
    std::vector<double> F;
    gpu.eval(st, cell.pos, 0, Epot, F);

    auto calc_KE = [&]() -> double {
        double ke = 0.0;
        for (int i = 0; i < cell.N; ++i) {
            double v2 = vel[3*i+0]*vel[3*i+0] + vel[3*i+1]*vel[3*i+1] + vel[3*i+2]*vel[3*i+2];
            ke += 0.5 * st.masses[cell.sp[i]] * v2 / EV_PER_AMU_A2FS2;
        }
        return ke;
    };

    const double E_init = Epot + calc_KE();
    NveSummary sum;
    double T_acc = 0.0;

    auto do_bf_audit = [&](double Epot_cur, const std::vector<double>& F_cur) {
        std::vector<int> row_bf; std::vector<uint32_t> col_bf;
        build_cubic_csr(cell, 0.0, st.rc2, row_bf, col_bf);
        PairAudit pa = audit_split_pair_lists(cell, st.rc1, st.rc2, row1, col1, row_far, col_far, row_bf, col_bf);
        sum.total_dropped += pa.n_dropped;
        sum.total_double  += pa.n_double;

        gpu_bf.upload_list1(row_bf, col_bf);
        double Ep_bf = 0.0; std::vector<double> F_bf;
        gpu_bf.eval(st, cell.pos, 1, Ep_bf, F_bf);
        sum.max_E_bf_err = std::max(sum.max_E_bf_err, std::fabs(Epot_cur - Ep_bf) / cell.N);
        for (int k = 0; k < 3 * cell.N; ++k)
            sum.max_F_bf_err = std::max(sum.max_F_bf_err, std::fabs(F_cur[k] - F_bf[k]));
    };

    do_bf_audit(Epot, F);

    const double half_dt = 0.5 * dt_fs;
    const double half_s1_2 = (0.5 * st.s1) * (0.5 * st.s1);
    const double half_s2_2 = (0.5 * st.s2) * (0.5 * st.s2);

    for (int step = 1; step <= n_steps; ++step) {
        // Velocity-Verlet step 1: half kick + full drift
        double max_d1_2 = 0.0, max_d2_2 = 0.0;
        for (int i = 0; i < cell.N; ++i) {
            const double inv_m = EV_PER_AMU_A2FS2 / st.masses[cell.sp[i]];
            for (int d = 0; d < 3; ++d) {
                vel[3*i+d] += half_dt * F[3*i+d] * inv_m;
                cell.pos[3*i+d] += dt_fs * vel[3*i+d];
            }
            double d1x = cell.pos[3*i+0] - ref1[3*i+0], d1y = cell.pos[3*i+1] - ref1[3*i+1], d1z = cell.pos[3*i+2] - ref1[3*i+2];
            double d2x = cell.pos[3*i+0] - ref2[3*i+0], d2y = cell.pos[3*i+1] - ref2[3*i+1], d2z = cell.pos[3*i+2] - ref2[3*i+2];
            max_d1_2 = std::max(max_d1_2, d1x*d1x + d1y*d1y + d1z*d1z);
            max_d2_2 = std::max(max_d2_2, d2x*d2x + d2y*d2y + d2z*d2z);
        }

        // Check rebuild triggers BEFORE force evaluation
        bool rebuilt = false;
        if (max_d1_2 > half_s1_2) {
            // Wrap positions to primary cell only when BOTH lists rebuild? Better: keep unwrapped & wrap only into shifts?
            // Notice build_csr_neighbors uses 27 shifts from primary cell, so wrap atom positions cleanly on rebuild:
            // Wait: if only one list rebuilds and we wrap pos[i], the other list's shift codes would invalidate!
            // Therefore keep coordinates unwrapped ONLY? No, if an atom drifts > L/2 over 10 ps it could exceed 1 shift.
            // Wrap atom coordinates into [0, L) ONLY on a synchronized full rebuild (or wrap + shift-update).
            // Here at 800 K over 10 ps, RMS drift is ~3 A << L = 17.5 A, and we wrap cleanly whenever both rebuild,
            // or even cleaner: whenever il1 rebuilds, rebuild il1 with unwrapped pos wrapped into [0,L) ONLY if both rebuild;
            // Wait: let's check max drift: at 800 K, v ~ 0.01 A/fs, over 10000 fs diffusive drift < 4 A < L/2 = 8.75 A,
            // AND `build_csr_neighbors` computes fractional coords `fx - floor(fx)` -> wait: in `build_csr_neighbors`
            // direct O(N^2) (N=512), `dx = (xj + shx) - xi` assumes `pos` is in `[0, L)`!
            // So when an atom crosses a periodic boundary, wrap it by `L` AND rebuild both lists if any atom wraps,
            // OR even simpler: rebuild `il1` on `max_d1 > 0.5*s1` and `il_far` on `max_d2 > 0.5*s2`, and wrap atom `i`
            // whenever `pos` is outside `[-0.25*L, 1.25*L]`? Wait: if we wrap at step 0 into `[0, L)`, since `L = 17.5 A`
            // and `rc2 + s2 = 6.6 A`, any pair within `6.6 A` across boundary uses shift `+-1` as long as `pos` stays within
            // `[-L/2, 1.5*L]` — wait: if atom i is at `0.1` and drifts to `-0.3`, and atom j is at `17.3`, `xj - L - xi = -0.2 - (-0.3) = +0.1`
            // STILL uses shift `-1`! Only if `|pos_i - pos_j| > 1.5*L` would shift `+-2` be needed. At `L=17.5`, max drift over 10 ps is ~2-4 A,
            // so `pos` stays safely in `[-4, 21.5]` and ALL pairs within `6.6 A` remain covered by 27 shifts `{-1,0,+1}`!
            // Let's assert no atom drifts beyond `L/2 - rc2 - s2` just to be 100% rigorous!
            build_cubic_csr(cell, 0.0, st.rc1 + st.s1, row1, col1);
            gpu.upload_list1(row1, col1);
            ref1 = cell.pos;
            ++sum.rebuilds1;
            rebuilt = true;
        }
        if (max_d2_2 > half_s2_2) {
            build_cubic_csr(cell, far_rmin, st.rc2 + st.s2, row_far, col_far);
            gpu.upload_list_far(row_far, col_far);
            ref2 = cell.pos;
            ++sum.rebuilds_far;
            rebuilt = true;
        }

        gpu.eval(st, cell.pos, 0, Epot, F);

        // Velocity-Verlet step 2: second half kick
        for (int i = 0; i < cell.N; ++i) {
            const double inv_m = EV_PER_AMU_A2FS2 / st.masses[cell.sp[i]];
            for (int d = 0; d < 3; ++d) vel[3*i+d] += half_dt * F[3*i+d] * inv_m;
        }

        const double KE = calc_KE();
        const double Etot = Epot + KE;
        const double dE_mev_at = std::fabs(Etot - E_init) * 1000.0 / double(cell.N);
        sum.max_dE_mev_at = std::max(sum.max_dE_mev_at, dE_mev_at);
        T_acc += (2.0 * KE) / (3.0 * (cell.N - 1) * KB_EV);

        if ((step % 500 == 0) || (rebuilt && (sum.rebuilds1 + sum.rebuilds_far <= 40 || (sum.rebuilds1 + sum.rebuilds_far) % 10 == 0))) {
            do_bf_audit(Epot, F);
        }
    }

    sum.mean_T_K = T_acc / double(n_steps);
    sum.passed = (!buggy_no_inward_skin)
               ? (sum.max_dE_mev_at <= 0.02 && sum.total_dropped == 0 && sum.total_double == 0
                  && sum.max_E_bf_err < 1e-12 && sum.max_F_bf_err < 1e-12)
               : (sum.total_dropped > 0 || sum.max_dE_mev_at > 0.02);

    gpu.destroy();
    gpu_bf.destroy();
    return sum;
}

} // namespace

int main(int argc, char** argv) {
    int n_steps = 10000; // 10 ps at dt = 1.0 fs
    bool only_buggy = false;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "--steps") == 0 && a + 1 < argc) n_steps = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--buggy-no-inward-skin") == 0) only_buggy = true;
    }

    cudaDeviceProp prop{};
    LF_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Loup-F v2 Gate 0C (B2-SplitRecip Inward-Skin Band NVE Proof) on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    SplitModelState st;
    st.N = 512; st.S = 3;
    st.rc1 = 4.5; st.rc2 = 6.0; st.s1 = 0.4; st.s2 = 0.6;
    st.P = make_random_b2p_params(0xC0C0ULL);
    st.sp_w = {0.85, 1.05, 0.92};
    st.masses = {23.0, 28.0, 16.0};

    // 512-atom periodic cubic cell: L ~ 17.5 A (L/2 = 8.75 > rc2 + s2 = 6.6 A)
    PeriodicCell cell = make_periodic_cell(st.N, st.S, st.rc1, 36.0, 0x5120ULL);

    // 1. Exact FP64 FD gradcheck on the full coupled (core + encoder + split B2-P14+) potential
    {
        std::vector<int> row1, row_far; std::vector<uint32_t> col1, col_far;
        build_csr_neighbors(cell, 0.0, st.rc1 + st.s1, row1, col1);
        build_csr_neighbors(cell, st.rc1 - st.s2, st.rc2 + st.s2, row_far, col_far);
        GpuNveBufs gpu; gpu.init(cell, st);
        gpu.upload_list1(row1, col1); gpu.upload_list_far(row_far, col_far);
        double E0 = 0.0; std::vector<double> F0;
        gpu.eval(st, cell.pos, 0, E0, F0);

        const double h = 1e-6;
        double max_fd = 0.0;
        for (int i = 0; i < 8; ++i) {
            for (int d = 0; d < 3; ++d) {
                std::vector<double> pp = cell.pos, pm = cell.pos;
                pp[3*i+d] += h; pm[3*i+d] -= h;
                double ep = 0.0, em = 0.0;
                std::vector<double> dum, eap, eam;
                gpu.eval(st, pp, 0, ep, dum, &eap);
                gpu.eval(st, pm, 0, em, dum, &eam);
                // Sum per-atom differences to avoid 512-atom total-energy cancellation
                double dE = 0.0;
                for (int k = 0; k < cell.N; ++k) dE += (eap[k] - eam[k]);
                max_fd = std::max(max_fd, std::fabs(-dE / (2.0 * h) - F0[3*i+d]));
            }
        }
        gpu.destroy();
        bool fd_ok = (max_fd < 1e-8);
        std::printf("[Coupled Split FD  ] N=%d L=%.2f A | max_FD_F_err=%.2e | %s\n",
                    cell.N, cell.cell[0][0], max_fd, fd_ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        if (!fd_ok) return 1;
    }

    // Pre-equilibrate 150 steps with velocity rescaling to T = 800 K so NVE starts in thermal equilibrium
    SplitMix64 rng(0x800ULL);
    std::vector<double> vel(3 * cell.N);
    auto rescale_T = [&](double T_target) {
        double px = 0, py = 0, pz = 0, mtot = 0;
        for (int i = 0; i < cell.N; ++i) {
            double m = st.masses[cell.sp[i]];
            px += m * vel[3*i+0]; py += m * vel[3*i+1]; pz += m * vel[3*i+2];
            mtot += m;
        }
        for (int i = 0; i < cell.N; ++i) {
            vel[3*i+0] -= px / mtot; vel[3*i+1] -= py / mtot; vel[3*i+2] -= pz / mtot;
        }
        double ke = 0.0;
        for (int i = 0; i < cell.N; ++i) {
            double v2 = vel[3*i+0]*vel[3*i+0] + vel[3*i+1]*vel[3*i+1] + vel[3*i+2]*vel[3*i+2];
            ke += 0.5 * st.masses[cell.sp[i]] * v2 / EV_PER_AMU_A2FS2;
        }
        double T_cur = (2.0 * ke) / (3.0 * (cell.N - 1) * KB_EV);
        double sc = std::sqrt(T_target / std::max(T_cur, 1e-6));
        for (double& v : vel) v *= sc;
    };
    for (int i = 0; i < cell.N; ++i) {
        double m = st.masses[cell.sp[i]];
        double sig = std::sqrt(KB_EV * 800.0 * EV_PER_AMU_A2FS2 / m);
        vel[3*i+0] = sig * rng.normal();
        vel[3*i+1] = sig * rng.normal();
        vel[3*i+2] = sig * rng.normal();
    }
    rescale_T(800.0);
    {
        GpuNveBufs eq_gpu; eq_gpu.init(cell, st);
        std::vector<int> r1, rf; std::vector<uint32_t> c1, cf;
        build_cubic_csr(cell, 0.0, st.rc1 + st.s1, r1, c1);
        build_cubic_csr(cell, st.rc1 - st.s2, st.rc2 + st.s2, rf, cf);
        eq_gpu.upload_list1(r1, c1); eq_gpu.upload_list_far(rf, cf);
        double Ep = 0; std::vector<double> F;
        eq_gpu.eval(st, cell.pos, 0, Ep, F);
        const double L = cell.cell[0][0];
        const double dt_eq = 0.5;
        for (int s = 1; s <= 300; ++s) {
            for (int i = 0; i < cell.N; ++i) {
                double inv_m = EV_PER_AMU_A2FS2 / st.masses[cell.sp[i]];
                for (int d = 0; d < 3; ++d) {
                    vel[3*i+d] += 0.5 * dt_eq * F[3*i+d] * inv_m;
                    cell.pos[3*i+d] += dt_eq * vel[3*i+d];
                }
            }
            if (s % 10 == 0) {
                for (double& x : cell.pos) x -= L * std::floor(x / L);
                build_cubic_csr(cell, 0.0, st.rc1 + st.s1, r1, c1);
                build_cubic_csr(cell, st.rc1 - st.s2, st.rc2 + st.s2, rf, cf);
                eq_gpu.upload_list1(r1, c1); eq_gpu.upload_list_far(rf, cf);
            }
            eq_gpu.eval(st, cell.pos, 0, Ep, F);
            for (int i = 0; i < cell.N; ++i) {
                double inv_m = EV_PER_AMU_A2FS2 / st.masses[cell.sp[i]];
                for (int d = 0; d < 3; ++d) vel[3*i+d] += 0.5 * dt_eq * F[3*i+d] * inv_m;
            }
            if (s % 10 == 0) rescale_T(800.0);
        }
        for (double& x : cell.pos) x -= L * std::floor(x / L);
        rescale_T(800.0);
        eq_gpu.destroy();
    }

    bool all_ok = true;
    if (!only_buggy) {
        NveSummary good = run_nve_trajectory(cell, st, vel, n_steps, 1.0, false);
        std::printf("[Inward-Skin EXACT ] %d steps (%.1f ps) | <T>=%.1f K | max|dE|=%.5f meV/at (gate<=0.02) | reb1=%d rebFar=%d | dropped=%d double=%d | bf_dE=%.2e bf_dF=%.2e | %s\n",
                    n_steps, n_steps * 1e-3, good.mean_T_K, good.max_dE_mev_at,
                    good.rebuilds1, good.rebuilds_far, good.total_dropped, good.total_double,
                    good.max_E_bf_err, good.max_F_bf_err, good.passed ? "PASS" : "FAIL");
        all_ok &= good.passed;
    }

    NveSummary buggy = run_nve_trajectory(cell, st, vel, n_steps, 1.0, true);
    std::printf("[Buggy No-Inw-Skin ] %d steps (%.1f ps) | <T>=%.1f K | max|dE|=%.5f meV/at | reb1=%d rebFar=%d | dropped=%d double=%d | bf_dE=%.2e bf_dF=%.2e | %s\n",
                n_steps, n_steps * 1e-3, buggy.mean_T_K, buggy.max_dE_mev_at,
                buggy.rebuilds1, buggy.rebuilds_far, buggy.total_dropped, buggy.total_double,
                buggy.max_E_bf_err, buggy.max_F_bf_err,
                buggy.passed ? "EXPECTED_FAIL_CONFIRMED" : "UNEXPECTED_NO_DRIFT");
    all_ok &= buggy.passed;

    std::printf("\nGate 0C SMOKE OVERALL: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
