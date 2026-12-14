// SPDX-License-Identifier: GPL-2.0-only
// Provenance: the integrators of this file follow LAMMPS (GPL-2.0-only, (c) the LAMMPS developers,
// https://www.lammps.org): fix_nve.cpp, fix_langevin.cpp, EXTRA-FIX/fix_temp_csvr.cpp, fix_nh.cpp,
// fix_temp_berendsen.cpp, fix_press_berendsen.cpp, fix_press_langevin.cpp and fix baoab, in their equations,
// coefficients, and order of operations, using GPU Philox (cuRAND) for stochastic draws; see NOTICE.md.
#include "gpu_api.hpp"
#if !defined(LOUP_HIP)
#include <curand_kernel.h>
#endif
#include <cmath>
#include <cstdint>

#include "cell.hpp"

#if defined(LOUP_HIP)
// Portable Philox-4x32-10 PRNG + Box-Muller for AMD ROCm/HIP when hipRAND is not installed.
// Algorithm & constants: J. K. Salmon, M. A. Moraes, R. O. Dror, D. E. Shaw,
// "Parallel Random Numbers: As Easy as 1, 2, 3", SC11 (2011), Table 1.
namespace {

struct curandStatePhilox4_32_10_t {
    uint4 ctr;
    uint4 output;
    uint2 key;
    unsigned int idx;
};

__device__ __forceinline__ uint4 loup_philox4x32_10_block(uint4 c, uint2 k) {
    constexpr unsigned int M0 = 0xD2511F53u;
    constexpr unsigned int M1 = 0xCD9E8D57u;
    constexpr unsigned int W0 = 0x9E3779B9u;
    constexpr unsigned int W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const unsigned long long p0 = static_cast<unsigned long long>(M0) * c.x;
        const unsigned long long p1 = static_cast<unsigned long long>(M1) * c.z;
        const unsigned int lo0 = static_cast<unsigned int>(p0);
        const unsigned int hi0 = static_cast<unsigned int>(p0 >> 32);
        const unsigned int lo1 = static_cast<unsigned int>(p1);
        const unsigned int hi1 = static_cast<unsigned int>(p1 >> 32);
        c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += W0;
        k.y += W1;
    }
    return c;
}

__device__ __forceinline__ void loup_philox_bump_ctr(uint4& c) {
    if (++c.x == 0u) {
        if (++c.y == 0u) {
            if (++c.z == 0u) {
                ++c.w;
            }
        }
    }
}

__device__ __forceinline__ void curand_init(unsigned long long seed, unsigned long long subsequence,
                                            unsigned long long offset, curandStatePhilox4_32_10_t* st) {
    st->key = make_uint2(static_cast<unsigned int>(seed), static_cast<unsigned int>(seed >> 32));
    const unsigned long long blocks = offset >> 2;
    st->ctr = make_uint4(static_cast<unsigned int>(blocks), static_cast<unsigned int>(blocks >> 32),
                         static_cast<unsigned int>(subsequence), static_cast<unsigned int>(subsequence >> 32));
    st->output = loup_philox4x32_10_block(st->ctr, st->key);
    st->idx = static_cast<unsigned int>(offset & 3ULL);
}

__device__ __forceinline__ unsigned int loup_philox_u32(curandStatePhilox4_32_10_t* st) {
    if (st->idx >= 4u) {
        loup_philox_bump_ctr(st->ctr);
        st->output = loup_philox4x32_10_block(st->ctr, st->key);
        st->idx = 0u;
    }
    const unsigned int i = st->idx++;
    return i == 0u ? st->output.x : i == 1u ? st->output.y : i == 2u ? st->output.z : st->output.w;
}

// Uniform double in (0.0, 1.0] (never 0.0, matching cuRAND's curand_uniform_double domain for log/pow).
__device__ __forceinline__ double curand_uniform_double(curandStatePhilox4_32_10_t* st) {
    const unsigned int x = loup_philox_u32(st);
    const unsigned int y = loup_philox_u32(st);
    const unsigned long long z = (static_cast<unsigned long long>(x) << 21) ^ static_cast<unsigned long long>(y >> 11);
    return (static_cast<double>(z) + 0.5) * 1.1102230246251565404236316680908203125e-16;  // 2^-53
}

__device__ __forceinline__ double2 curand_normal2_double(curandStatePhilox4_32_10_t* st) {
    const double u1 = curand_uniform_double(st);
    const double u2 = curand_uniform_double(st) * 2.0;
    const double r = sqrt(-2.0 * log(u1));
    double s = 0.0, c = 0.0;
    sincospi(u2, &s, &c);
    return make_double2(r * s, r * c);
}

}  // namespace
#endif

namespace loup {

constexpr double LMP_NKTV2P = 1.6021766208e6;  // bar / (eV/A^3)

// Maximum over atoms and steps of the squared per-step displacement, as float bits (ordered like the floats
// themselves for non-negative values), for loup_get_step_displacement (the skin choice of loupmd.simulation) and
// the saved state; the MD loop itself checks every step's list exactly and does not read it. It decays in windows:
// max_step_disp2[0] is the maximum of the current window, [1] that of the previous one, and readers take the larger,
// so one fast step is forgotten two windows later (review item S2) while the value never falls below what the
// current window has seen. rotate_step_disp_kernel ends a window (run_md_loop decides when).
// p24: the per-atom NVE / Langevin step kernels with every load first: cc 8.0 / 9.0, and cc 10.0 (B200: 1.86x NVE,
// 1.53x Langevin); not measured elsewhere, so off there (-DLOUP_INTEG_HOIST=1 forces it, for test builds)
#ifndef LOUP_INTEG_HOIST
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000)
#define LOUP_INTEG_HOIST 1
#else
#define LOUP_INTEG_HOIST 0
#endif
#endif

__device__ __forceinline__ void record_step_disp2(double d2, unsigned int* max_step_disp2) {
    const unsigned int bits = __float_as_uint((float)d2);
    const unsigned int m = loup_reduce_max32(bits);
    if ((threadIdx.x & 31) == 0 && m != 0u) atomicMax(max_step_disp2, m);
}

__global__ void rotate_step_disp_kernel(unsigned int* __restrict__ max_step_disp2) {
    max_step_disp2[1] = max_step_disp2[0];
    max_step_disp2[0] = 0u;
}

// ============================================================================
// 0. NVE (Velocity Verlet — LAMMPS fix nve)
// ============================================================================

__global__ void nve_first_half_kernel(
    int N, double dt_ase,
    const double* __restrict__ forces,
    const double* __restrict__ inv_masses,
    double* __restrict__ pos64,
    double* __restrict__ vel64,
    unsigned int* __restrict__ max_step_disp2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d2 = 0.0;
    if (i < N) {
        double im = inv_masses[i];
        double half_dt_im = 0.5 * dt_ase * im;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int idx = i * 3 + c;
            double v = vel64[idx] + half_dt_im * forces[idx];
            vel64[idx] = v;
            const double dx = dt_ase * v;
            pos64[idx] += dx;
            d2 += dx * dx;
        }
    }
    record_step_disp2(d2, max_step_disp2);
}

__global__ void nve_first_half_skin_zero_kernel(
    int N, double dt_ase, double half_skin,
    double* __restrict__ forces,
    double* __restrict__ energy,
    double* __restrict__ virial,
    const double* __restrict__ inv_masses,
    const double* __restrict__ ref_pos64,
    double* __restrict__ pos64,
    double* __restrict__ vel64,
    float4* __restrict__ delta_f32,
    unsigned int* __restrict__ max_step_disp2,
    int* __restrict__ need_rebuild,
    const int* __restrict__ skip_if_nz
) {
#if LOUP_INTEG_HOIST
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double im = 0.0, f[3] = {0.0, 0.0, 0.0}, v0[3] = {0.0, 0.0, 0.0}, p0[3] = {0.0, 0.0, 0.0}, q0[3] = {0.0, 0.0, 0.0};
    if (i < N) {
        im = inv_masses[i];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            f[c] = forces[idx];
            v0[c] = vel64[idx];
            p0[c] = pos64[idx];
            q0[c] = ref_pos64[idx];
        }
    }
    if (skip_if_nz && *skip_if_nz) {
        if (i == 0) *need_rebuild = 1;
        return;
    }
    if (i == 0) {
        *energy = 0.0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) virial[k] = 0.0;
    }
    double d2 = 0.0;
    double r2 = 0.0;
    if (i < N) {
        const double half_dt_im = 0.5 * dt_ase * im;
        double dr[3], vv[3], pp[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const double v = v0[c] + half_dt_im * f[c];
            vv[c] = v;
            const double dx = dt_ase * v;
            const double p = p0[c] + dx;
            pp[c] = p;
            d2 += dx * dx;
            dr[c] = p - q0[c];
            r2 += dr[c] * dr[c];
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            forces[idx] = 0.0;
            vel64[idx] = vv[c];
            pos64[idx] = pp[c];
        }
        if (delta_f32) delta_f32[i] = make_float4((float)dr[0], (float)dr[1], (float)dr[2], 0.0f);
        if (half_skin <= 0.0 || r2 > half_skin * half_skin) *need_rebuild = 1;
    }
    record_step_disp2(d2, max_step_disp2);
    const unsigned int rbits = __float_as_uint((float)r2);
    const unsigned int rm = loup_reduce_max32(rbits);
    if ((threadIdx.x & 31) == 0 && rm != 0u) atomicMax(max_step_disp2 + 2, rm);
#else
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (skip_if_nz && *skip_if_nz) {
        if (i == 0) *need_rebuild = 1;
        return;
    }
    if (i == 0) {
        *energy = 0.0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) virial[k] = 0.0;
    }
    double d2 = 0.0;
    double r2 = 0.0;
    if (i < N) {
        const double im = inv_masses[i];
        const double half_dt_im = 0.5 * dt_ase * im;
        double dr[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            const double f = forces[idx];
            forces[idx] = 0.0;
            const double v = vel64[idx] + half_dt_im * f;
            vel64[idx] = v;
            const double dx = dt_ase * v;
            const double p = pos64[idx] + dx;
            pos64[idx] = p;
            d2 += dx * dx;
            dr[c] = p - ref_pos64[idx];
            r2 += dr[c] * dr[c];
        }
        if (delta_f32) delta_f32[i] = make_float4((float)dr[0], (float)dr[1], (float)dr[2], 0.0f);
        if (half_skin <= 0.0 || r2 > half_skin * half_skin) *need_rebuild = 1;
    }
    record_step_disp2(d2, max_step_disp2);
    const unsigned int rbits = __float_as_uint((float)r2);
    const unsigned int rm = loup_reduce_max32(rbits);
    if ((threadIdx.x & 31) == 0 && rm != 0u) atomicMax(max_step_disp2 + 2, rm);
#endif
}

__global__ void nve_mid_step_skin_zero_kernel(
    int N, double dt_ase, double half_skin,
    double* __restrict__ forces,
    float* __restrict__ forces_f32_flush,
    double* __restrict__ energy,
    double* __restrict__ virial,
    const double* __restrict__ inv_masses,
    const double* __restrict__ ref_pos64,
    double* __restrict__ pos64,
    double* __restrict__ vel64,
    float4* __restrict__ delta_f32,
    unsigned int* __restrict__ max_step_disp2,
    const int* __restrict__ skip_if_nz,
    int* __restrict__ need_rebuild,
    unsigned int* __restrict__ done_steps
) {
#if LOUP_INTEG_HOIST
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double im = 0.0, f[3] = {0.0, 0.0, 0.0}, v0[3] = {0.0, 0.0, 0.0}, p0[3] = {0.0, 0.0, 0.0}, q0[3] = {0.0, 0.0, 0.0};
    float fl[3] = {0.0f, 0.0f, 0.0f};
    if (i < N) {
        im = inv_masses[i];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            f[c] = forces[idx];
            if (forces_f32_flush) fl[c] = forces_f32_flush[idx];
            v0[c] = vel64[idx];
            p0[c] = pos64[idx];
            q0[c] = ref_pos64[idx];
        }
    }
    if (skip_if_nz && *skip_if_nz) {
        if (i == 0) *need_rebuild = 1;
        if (forces_f32_flush && i < N) {
            forces_f32_flush[i * 3 + 0] = 0.0f;
            forces_f32_flush[i * 3 + 1] = 0.0f;
            forces_f32_flush[i * 3 + 2] = 0.0f;
        }
        return;
    }
    if (i == 0) {
        if (done_steps) (*done_steps) += 1u;
        *energy = 0.0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) virial[k] = 0.0;
    }
    double d2 = 0.0;
    double r2 = 0.0;
    if (i < N) {
        const double half_dt_im = 0.5 * dt_ase * im;
        double dr[3], vv[3], pp[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double fc = f[c];
            if (forces_f32_flush) fc += (double)fl[c];
            double v = v0[c] + half_dt_im * fc;
            v = v + half_dt_im * fc;
            vv[c] = v;
            const double dx = dt_ase * v;
            const double p = p0[c] + dx;
            pp[c] = p;
            d2 += dx * dx;
            dr[c] = p - q0[c];
            r2 += dr[c] * dr[c];
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            if (forces_f32_flush) forces_f32_flush[idx] = 0.0f;
            forces[idx] = 0.0;
            vel64[idx] = vv[c];
            pos64[idx] = pp[c];
        }
        if (delta_f32) delta_f32[i] = make_float4((float)dr[0], (float)dr[1], (float)dr[2], 0.0f);
        if (half_skin <= 0.0 || r2 > half_skin * half_skin) *need_rebuild = 1;
    }
    record_step_disp2(d2, max_step_disp2);
    const unsigned int rbits = __float_as_uint((float)r2);
    const unsigned int rm = loup_reduce_max32(rbits);
    if ((threadIdx.x & 31) == 0 && rm != 0u) atomicMax(max_step_disp2 + 2, rm);
#else
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (skip_if_nz && *skip_if_nz) {
        if (i == 0) *need_rebuild = 1;
        if (forces_f32_flush && i < N) {
            forces_f32_flush[i * 3 + 0] = 0.0f;
            forces_f32_flush[i * 3 + 1] = 0.0f;
            forces_f32_flush[i * 3 + 2] = 0.0f;
        }
        return;
    }
    if (i == 0) {
        if (done_steps) (*done_steps) += 1u;
        *energy = 0.0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) virial[k] = 0.0;
    }
    double d2 = 0.0;
    double r2 = 0.0;
    if (i < N) {
        const double im = inv_masses[i];
        const double half_dt_im = 0.5 * dt_ase * im;
        double dr[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            double f = forces[idx];
            if (forces_f32_flush) {
                f += (double)forces_f32_flush[idx];
                forces_f32_flush[idx] = 0.0f;
            }
            forces[idx] = 0.0;
            double v = vel64[idx] + half_dt_im * f;
            v = v + half_dt_im * f;
            vel64[idx] = v;
            const double dx = dt_ase * v;
            const double p = pos64[idx] + dx;
            pos64[idx] = p;
            d2 += dx * dx;
            dr[c] = p - ref_pos64[idx];
            r2 += dr[c] * dr[c];
        }
        if (delta_f32) delta_f32[i] = make_float4((float)dr[0], (float)dr[1], (float)dr[2], 0.0f);
        if (half_skin <= 0.0 || r2 > half_skin * half_skin) *need_rebuild = 1;
    }
    record_step_disp2(d2, max_step_disp2);
    const unsigned int rbits = __float_as_uint((float)r2);
    const unsigned int rm = loup_reduce_max32(rbits);
    if ((threadIdx.x & 31) == 0 && rm != 0u) atomicMax(max_step_disp2 + 2, rm);
#endif
}

__global__ void nve_second_half_kernel(
    int N, double dt_ase,
    double* __restrict__ forces,
    const double* __restrict__ inv_masses,
    double* __restrict__ vel64,
    const int* __restrict__ skip_if_nz,
    float* __restrict__ forces_f32_flush,
    unsigned int* __restrict__ done_steps
) {
#if LOUP_INTEG_HOIST
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double im = 0.0, f[3] = {0.0, 0.0, 0.0}, v0[3] = {0.0, 0.0, 0.0};
    float fl[3] = {0.0f, 0.0f, 0.0f};
    if (i < N) {
        im = inv_masses[i];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            f[c] = forces[idx];
            if (forces_f32_flush) fl[c] = forces_f32_flush[idx];
            v0[c] = vel64[idx];
        }
    }
    if (skip_if_nz && *skip_if_nz) {
        if (forces_f32_flush && i < N) {
            forces_f32_flush[i * 3 + 0] = 0.0f;
            forces_f32_flush[i * 3 + 1] = 0.0f;
            forces_f32_flush[i * 3 + 2] = 0.0f;
        }
        return;
    }
    if (i == 0 && done_steps) (*done_steps) += 1u;
    if (i >= N) return;
    const double half_dt_im = 0.5 * dt_ase * im;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int idx = i * 3 + c;
        double fc = f[c];
        if (forces_f32_flush) {
            fc += (double)fl[c];
            forces_f32_flush[idx] = 0.0f;
            forces[idx] = fc;
        }
        vel64[idx] = v0[c] + half_dt_im * fc;
    }
#else
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (skip_if_nz && *skip_if_nz) {
        if (forces_f32_flush && i < N) {
            forces_f32_flush[i * 3 + 0] = 0.0f;
            forces_f32_flush[i * 3 + 1] = 0.0f;
            forces_f32_flush[i * 3 + 2] = 0.0f;
        }
        return;
    }
    if (i == 0 && done_steps) (*done_steps) += 1u;
    if (i >= N) return;
    double half_dt_im = 0.5 * dt_ase * inv_masses[i];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = i * 3 + c;
        double f = forces[idx];
        if (forces_f32_flush) {
            f += (double)forces_f32_flush[idx];
            forces_f32_flush[idx] = 0.0f;
            forces[idx] = f;
        }
        vel64[idx] += half_dt_im * f;
    }
#endif
}

// ============================================================================
// 1. Langevin (LAMMPS fix nve + fix langevin: Schneider-Stoll)
// ============================================================================
// In LAMMPS:
//   setup(): post_force() adds f_drag + f_ran to the initial forces.
//   initial_integrate (fix nve): v += 0.5 * dt * (f_cons + f_lang) / m; x += dt * v
//   [conservative force evaluation -> f_cons]
//   post_force (fix langevin):
//     f_drag = -m * gamma * v
//     f_ran  = sqrt(24 * m * gamma * kB * T / dt) * (U - 0.5),  U ~ Uniform(0, 1)
//     (with fix_com / zero yes: f_ran -= mean(f_ran) over moving atoms)
//     f_lang = f_drag + f_ran  (stored in f_lang / d_rnd_vel; d_forces_f64 stays pure f_cons)
//   final_integrate (fix nve): v += 0.5 * dt * (f_cons + f_lang) / m
//
// noise_pref = sqrt(24 * gamma * kB / dt_ase).
//
// The noise index: *step_counter counts the steps taken (a restart blob carries it). The post_force of the step that
// takes the counter from c to c + 1 draws with index c + 1; setup() draws with index c and does not advance the
// counter, so a setup after a restart at step c draws what the post_force of step c drew.
// resume_forces (a restart, else nullptr): the post_force of step c took the drag from the velocity before that
// step's final_integrate, v_h, and the blob holds v = v_h + half_dt / m * (f_cons + f_drag(v_h) + f_ran). The setup
// solves that for v_h (f_drag = -m * gamma * v_h), so the resumed run's first initial_integrate is the uninterrupted
// run's.

__global__ void langevin_setup_kernel(
    int N, double gamma, double noise_pref, double temp_k,
    unsigned long long seed, unsigned long long* __restrict__ step_counter,
    const double* __restrict__ masses, const double* __restrict__ inv_masses,
    const double* __restrict__ vel64, double* __restrict__ f_lang,
    double half_dt, const double* __restrict__ resume_forces
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long step = *step_counter;
    if (i < N) {
        const double im = inv_masses[i];
        if (im == 0.0) {
            f_lang[i * 3 + 0] = 0.0;
            f_lang[i * 3 + 1] = 0.0;
            f_lang[i * 3 + 2] = 0.0;
        } else {
            const double m = masses[i];
            const double g1 = -m * gamma;
            const double g2 = sqrt(m) * noise_pref * sqrt(fmax(temp_k, 0.0));
            curandStatePhilox4_32_10_t rng;
            curand_init(seed, (unsigned long long)i, step * 16ULL, &rng);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int idx = i * 3 + c;
                const double u = curand_uniform_double(&rng) - 0.5;
                double v = vel64[idx];
                if (resume_forces) v = (v - half_dt * im * (resume_forces[idx] + g2 * u)) / (1.0 - half_dt * gamma);
                f_lang[idx] = g1 * v + g2 * u;
            }
        }
    }
}

__global__ void langevin_setup_fixcom_noise_kernel(
    int N, double noise_pref, double temp_k,
    unsigned long long seed, unsigned long long* __restrict__ step_counter,
    const double* __restrict__ masses, const double* __restrict__ inv_masses,
    double* __restrict__ rnd_pos, double* __restrict__ com
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long step = *step_counter;
    double fran[3] = {0.0, 0.0, 0.0};
    if (i < N) {
        const double im = inv_masses[i];
        if (im != 0.0) {
            const double g2 = sqrt(masses[i]) * noise_pref * sqrt(fmax(temp_k, 0.0));
            curandStatePhilox4_32_10_t rng;
            curand_init(seed, (unsigned long long)i, step * 16ULL, &rng);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                fran[c] = g2 * (curand_uniform_double(&rng) - 0.5);
                rnd_pos[i * 3 + c] = fran[c];
            }
        } else {
            rnd_pos[i * 3 + 0] = rnd_pos[i * 3 + 1] = rnd_pos[i * 3 + 2] = 0.0;
        }
    }
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        double s = fran[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
        if ((threadIdx.x & 31) == 0 && s != 0.0) atomicAdd(com + c, s);
    }
}

__global__ void langevin_setup_fixcom_apply_kernel(
    int N, double gamma, double inv_n_moving,
    const double* __restrict__ com, const double* __restrict__ masses,
    const double* __restrict__ inv_masses, const double* __restrict__ vel64,
    const double* __restrict__ rnd_pos, double* __restrict__ f_lang,
    double half_dt, const double* __restrict__ resume_forces
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double im = inv_masses[i];
    if (im == 0.0) {
        f_lang[i * 3 + 0] = f_lang[i * 3 + 1] = f_lang[i * 3 + 2] = 0.0;
        return;
    }
    const double g1 = -masses[i] * gamma;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int idx = i * 3 + c;
        const double fr = rnd_pos[idx] - com[c] * inv_n_moving;
        double v = vel64[idx];
        if (resume_forces) v = (v - half_dt * im * (resume_forces[idx] + fr)) / (1.0 - half_dt * gamma);
        f_lang[idx] = g1 * v + fr;
    }
}

__global__ void langevin_first_half_kernel(
    int N, double dt_ase,
    const double* __restrict__ forces,
    const double* __restrict__ f_lang,
    const double* __restrict__ inv_masses,
    double* __restrict__ pos64,
    double* __restrict__ vel64,
    unsigned int* __restrict__ max_step_disp2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d2 = 0.0;
    if (i < N) {
        const double half_dt_im = 0.5 * dt_ase * inv_masses[i];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            const double v = vel64[idx] + half_dt_im * (forces[idx] + f_lang[idx]);
            vel64[idx] = v;
            const double dx = dt_ase * v;
            pos64[idx] += dx;
            d2 += dx * dx;
        }
    }
    record_step_disp2(d2, max_step_disp2);
}

__global__ void langevin_first_half_skin_zero_kernel(
    int N, double dt_ase, double half_skin,
    double* __restrict__ forces,
    const double* __restrict__ f_lang,
    double* __restrict__ energy,
    double* __restrict__ virial,
    const double* __restrict__ inv_masses,
    const double* __restrict__ ref_pos64,
    double* __restrict__ pos64,
    double* __restrict__ vel64,
    float4* __restrict__ delta_f32,
    unsigned int* __restrict__ max_step_disp2,
    int* __restrict__ need_rebuild,
    const int* __restrict__ skip_if_nz
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (skip_if_nz && *skip_if_nz) {
        if (i == 0) *need_rebuild = 1;
        return;
    }
    if (i == 0) {
        *energy = 0.0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) virial[k] = 0.0;
    }
    double d2 = 0.0;
    double r2 = 0.0;
    if (i < N) {
        const double half_dt_im = 0.5 * dt_ase * inv_masses[i];
        double dr[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            const double ftot = forces[idx] + f_lang[idx];
            forces[idx] = 0.0;
            const double v = vel64[idx] + half_dt_im * ftot;
            vel64[idx] = v;
            const double dx = dt_ase * v;
            const double p = pos64[idx] + dx;
            pos64[idx] = p;
            d2 += dx * dx;
            dr[c] = p - ref_pos64[idx];
            r2 += dr[c] * dr[c];
        }
        if (delta_f32) delta_f32[i] = make_float4((float)dr[0], (float)dr[1], (float)dr[2], 0.0f);
        if (half_skin <= 0.0 || r2 > half_skin * half_skin) *need_rebuild = 1;
    }
    record_step_disp2(d2, max_step_disp2);
    const unsigned int rbits = __float_as_uint((float)r2);
    const unsigned int rm = loup_reduce_max32(rbits);
    if ((threadIdx.x & 31) == 0 && rm != 0u) atomicMax(max_step_disp2 + 2, rm);
}

// Fused Langevin inter-step transition inside flat burst graph: completes step s-1 (post_force + final_integrate +
// done_steps++) and performs step s initial_integrate + output zero + skin check in ONE kernel launch.
// Reads *step_counter + step_off and target[0] + step_off * target[1] without mutating them (race-free across blocks);
// burst_publish_kernel advances *step_counter and target ONCE by `done` steps at the end of the burst.
__global__ void langevin_mid_step_skin_zero_kernel(
    int N, double dt_ase, double gamma, double noise_pref, double half_skin,
    const double* __restrict__ target,
    unsigned long long seed, const unsigned long long* __restrict__ step_counter, unsigned long long step_off,
    double* __restrict__ forces, float* __restrict__ forces_f32_flush,
    double* __restrict__ energy, double* __restrict__ virial,
    const double* __restrict__ masses, const double* __restrict__ inv_masses,
    const double* __restrict__ ref_pos64, double* __restrict__ pos64, double* __restrict__ vel64,
    double* __restrict__ f_lang, float4* __restrict__ delta_f32,
    unsigned int* __restrict__ max_step_disp2,
    const int* __restrict__ skip_if_nz, int* __restrict__ need_rebuild,
    unsigned int* __restrict__ done_steps
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (skip_if_nz && *skip_if_nz) {
        if (i == 0) *need_rebuild = 1;
        if (forces_f32_flush && i < N) {
            forces_f32_flush[i * 3 + 0] = 0.0f;
            forces_f32_flush[i * 3 + 1] = 0.0f;
            forces_f32_flush[i * 3 + 2] = 0.0f;
        }
        return;
    }
    if (i == 0) {
        if (done_steps) (*done_steps) += 1u;
        *energy = 0.0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) virial[k] = 0.0;
    }
    double d2 = 0.0;
    double r2 = 0.0;
    if (i < N) {
        const double im = inv_masses[i];
        const double half_dt_im = 0.5 * dt_ase * im;
        double t_cur = target[0];
        const double dt_ramp = target[1];
        if (dt_ramp != 0.0) {
            for (unsigned long long k = 0; k < step_off; ++k) t_cur += dt_ramp;
        }
        const double m = masses[i];
        const double g1 = -m * gamma;
        const double g2 = (im != 0.0) ? (sqrt(m) * noise_pref * sqrt(fmax(t_cur, 0.0))) : 0.0;
        curandStatePhilox4_32_10_t rng;
        if (im != 0.0) curand_init(seed, (unsigned long long)i, (*step_counter + step_off + 1ULL) * 16ULL, &rng);
        double dr[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            double fc = forces[idx];
            if (forces_f32_flush) {
                fc += (double)forces_f32_flush[idx];
                forces_f32_flush[idx] = 0.0f;
            }
            forces[idx] = 0.0;
            const double v_prev = vel64[idx];
            const double fl = (im != 0.0) ? (g1 * v_prev + g2 * (curand_uniform_double(&rng) - 0.5)) : 0.0;
            f_lang[idx] = fl;
            const double ftot = fc + fl;
            double v = v_prev + half_dt_im * ftot;  // step s-1 final_integrate
            v = v + half_dt_im * ftot;              // step s initial_integrate (bit-exact order)
            vel64[idx] = v;
            const double dx = dt_ase * v;
            const double p = pos64[idx] + dx;
            pos64[idx] = p;
            d2 += dx * dx;
            dr[c] = p - ref_pos64[idx];
            r2 += dr[c] * dr[c];
        }
        if (delta_f32) delta_f32[i] = make_float4((float)dr[0], (float)dr[1], (float)dr[2], 0.0f);
        if (half_skin <= 0.0 || r2 > half_skin * half_skin) *need_rebuild = 1;
    }
    record_step_disp2(d2, max_step_disp2);
    const unsigned int rbits = __float_as_uint((float)r2);
    const unsigned int rm = loup_reduce_max32(rbits);
    if ((threadIdx.x & 31) == 0 && rm != 0u) atomicMax(max_step_disp2 + 2, rm);
}

__global__ void langevin_second_half_kernel(
    int N, double dt_ase, double gamma, double noise_pref,
    unsigned long long seed, unsigned long long* __restrict__ step_counter,
    int burst_last, int advance, double* __restrict__ target,
    double* __restrict__ forces,
    const double* __restrict__ masses, const double* __restrict__ inv_masses,
    double* __restrict__ f_lang, double* __restrict__ vel64,
    const int* __restrict__ skip_if_nz,
    float* __restrict__ forces_f32_flush,
    unsigned int* __restrict__ done_steps
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (skip_if_nz && *skip_if_nz) {
        if (forces_f32_flush && i < N) {
            forces_f32_flush[i * 3 + 0] = 0.0f;
            forces_f32_flush[i * 3 + 1] = 0.0f;
            forces_f32_flush[i * 3 + 2] = 0.0f;
        }
        return;
    }
    const unsigned long long cur_step = *step_counter;
    const unsigned long long rng_step = burst_last ? cur_step : (cur_step + 1ULL);
    const double t_cur = burst_last ? (target[0] - target[1]) : target[0];
    if (i < N) {
        const double im = inv_masses[i];
        const double half_dt_im = 0.5 * dt_ase * im;
        const double m = masses[i];
        const double g1 = -m * gamma;
        const double g2 = (im != 0.0) ? (sqrt(m) * noise_pref * sqrt(fmax(t_cur, 0.0))) : 0.0;
        curandStatePhilox4_32_10_t rng;
        if (im != 0.0) curand_init(seed, (unsigned long long)i, rng_step * 16ULL, &rng);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            double fc = forces[idx];
            if (forces_f32_flush) {
                fc += (double)forces_f32_flush[idx];
                forces_f32_flush[idx] = 0.0f;
                forces[idx] = fc;
            }
            const double v = vel64[idx];
            const double fl = (im != 0.0) ? (g1 * v + g2 * (curand_uniform_double(&rng) - 0.5)) : 0.0;
            f_lang[idx] = fl;
            vel64[idx] = v + half_dt_im * (fc + fl);
        }
    }
    if (i == 0) {
        if (done_steps) (*done_steps) += 1u;
        if (advance) {
            *step_counter = cur_step + 1ULL;
            target[0] += target[1];
        }
    }
}

// fix_com (LAMMPS fix langevin ... zero yes): subtract mean random force so total random force is zero.
__global__ void langevin_second_half_fixcom_noise_kernel(
    int N, double noise_pref, const double* __restrict__ target,
    unsigned long long seed, const unsigned long long* __restrict__ step_counter,
    const double* __restrict__ masses, const double* __restrict__ inv_masses,
    double* __restrict__ rnd_pos, double* __restrict__ com,
    const int* __restrict__ skip_if_nz
) {
    if (skip_if_nz && *skip_if_nz) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long step = *step_counter + 1ULL;  // the index of the step that ends here
    const double t_cur = target[0];
    double fran[3] = {0.0, 0.0, 0.0};
    if (i < N) {
        const double im = inv_masses[i];
        if (im != 0.0) {
            const double g2 = sqrt(masses[i]) * noise_pref * sqrt(fmax(t_cur, 0.0));
            curandStatePhilox4_32_10_t rng;
            curand_init(seed, (unsigned long long)i, step * 16ULL, &rng);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                fran[c] = g2 * (curand_uniform_double(&rng) - 0.5);
                rnd_pos[i * 3 + c] = fran[c];
            }
        } else {
            rnd_pos[i * 3 + 0] = rnd_pos[i * 3 + 1] = rnd_pos[i * 3 + 2] = 0.0;
        }
    }
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        double s = fran[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
        if ((threadIdx.x & 31) == 0 && s != 0.0) atomicAdd(com + c, s);
    }
}

__global__ void langevin_second_half_fixcom_apply_kernel(
    int N, double dt_ase, double gamma, double inv_n_moving, int advance,
    const double* __restrict__ com, double* __restrict__ forces,
    const double* __restrict__ masses, const double* __restrict__ inv_masses,
    const double* __restrict__ rnd_pos, double* __restrict__ f_lang, double* __restrict__ vel64,
    unsigned long long* __restrict__ step_counter, double* __restrict__ target,
    const int* __restrict__ skip_if_nz, float* __restrict__ forces_f32_flush
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (skip_if_nz && *skip_if_nz) {
        if (forces_f32_flush && i < N) {
            forces_f32_flush[i * 3 + 0] = 0.0f;
            forces_f32_flush[i * 3 + 1] = 0.0f;
            forces_f32_flush[i * 3 + 2] = 0.0f;
        }
        return;
    }
    if (i < N) {
        const double im = inv_masses[i];
        const double half_dt_im = 0.5 * dt_ase * im;
        const double g1 = -masses[i] * gamma;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            double fc = forces[idx];
            if (forces_f32_flush) {
                fc += (double)forces_f32_flush[idx];
                forces_f32_flush[idx] = 0.0f;
                forces[idx] = fc;
            }
            const double v = vel64[idx];
            const double fl = (im != 0.0) ? (g1 * v + (rnd_pos[idx] - com[c] * inv_n_moving)) : 0.0;
            f_lang[idx] = fl;
            vel64[idx] = v + half_dt_im * (fc + fl);
        }
    }
    if (i == 0 && advance) {
        (*step_counter) += 1ULL;
        target[0] += target[1];
    }
}

// The total momentum, summed into com[0..2] (zeroed by the caller), and its removal: v -= P / M.
__global__ void momentum_sum_kernel(int N, const double* __restrict__ masses, const double* __restrict__ vel64,
                                    double* __restrict__ com) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        double s = i < N ? masses[i] * vel64[i * 3 + c] : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
        if ((threadIdx.x & 31) == 0 && s != 0.0) atomicAdd(com + c, s);
    }
}

__global__ void momentum_remove_kernel(int N, double inv_total_mass, const double* __restrict__ com,
                                       double* __restrict__ vel64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    #pragma unroll
    for (int c = 0; c < 3; ++c) vel64[i * 3 + c] -= com[c] * inv_total_mass;
}

// ============================================================================
// 2. CSVR (Bussi-Donadio-Parrinello — LAMMPS fix nve + fix temp/csvr)
// ============================================================================
// Velocity Verlet step, then velocity rescaling at end_of_step.
constexpr unsigned long long kCsvrSequence = 1ULL << 40;

__device__ __forceinline__ void csvr_draw(unsigned long long seed, unsigned long long step, int ndof,
                                          double* normal, double* chi2) {
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, kCsvrSequence, step * 256ULL, &rng);
    const double2 first = curand_normal2_double(&rng);
    *normal = first.x;
    *chi2 = 0.0;
    if (ndof <= 1) return;
    double shape = 0.5 * (double)(ndof - 1);
    double boost = 1.0;
    if (shape < 1.0) {
        boost = pow(curand_uniform_double(&rng), 1.0 / shape);
        shape += 1.0;
    }
    const double d = shape - 1.0 / 3.0;
    const double c = 1.0 / sqrt(9.0 * d);
    double x = first.y;
    double gamma = d;
    for (int round = 0; round < 32; ++round) {
        if (round > 0) x = curand_normal2_double(&rng).x;
        const double u = curand_uniform_double(&rng);
        double v = 1.0 + c * x;
        if (v <= 0.0) continue;
        v = v * v * v;
        const double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2 || log(u) < 0.5 * x2 + d * (1.0 - v + log(v))) {
            gamma = d * v;
            break;
        }
    }
    *chi2 = 2.0 * gamma * boost;
}

__global__ void csvr_noise_debug_kernel(unsigned long long seed, unsigned long long first_step, int n, int ndof,
                                        double* __restrict__ normal, double* __restrict__ chi2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    csvr_draw(seed, first_step + (unsigned long long)i, ndof, normal + i, chi2 + i);
}

__global__ void csvr_alpha_kernel(int ndof, double exp_term, double kb, unsigned long long seed,
                                  unsigned long long* __restrict__ step_counter, double* __restrict__ target,
                                  double* __restrict__ work, double* __restrict__ state,
                                  const int* __restrict__ skip_if_nz) {
    if (skip_if_nz && *skip_if_nz) return;
    const unsigned long long step = *step_counter;
    *step_counter = step + 1ULL;
    const double temp = fmax(target[0], 0.0);
    target[0] += target[1];
    const double kinetic = work[0];
    work[0] = 0.0;
    double alpha = 1.0;
    if (kinetic > 1e-100 && ndof >= 1) {
        double normal, chi2;
        csvr_draw(seed, step, ndof, &normal, &chi2);
        const double target_kinetic = 0.5 * (temp * kb) * (double)ndof;
        const double c2 = (1.0 - exp_term) * target_kinetic / kinetic / (double)ndof;
        const double s2 = exp_term + c2 * (normal * normal + chi2) + 2.0 * normal * sqrt(exp_term * c2);
        alpha = sqrt(fmax(s2, 0.0));
        state[0] += (alpha * alpha - 1.0) * kinetic;
    }
    work[1] = alpha;
}

// Velocity Verlet's first half with the velocities scaled by work[1] first (used by NHC first half).
__global__ void csvr_first_half_kernel(
    int N, double dt_ase, const double* __restrict__ work,
    const double* __restrict__ forces,
    const double* __restrict__ inv_masses,
    double* __restrict__ pos64,
    double* __restrict__ vel64,
    unsigned int* __restrict__ max_step_disp2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d2 = 0.0;
    if (i < N) {
        const double alpha = work[1];
        double half_dt_im = 0.5 * dt_ase * inv_masses[i];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int idx = i * 3 + c;
            double v = alpha * vel64[idx] + half_dt_im * forces[idx];
            vel64[idx] = v;
            const double dx = dt_ase * v;
            pos64[idx] += dx;
            d2 += dx * dx;
        }
    }
    record_step_disp2(d2, max_step_disp2);
}

// ============================================================================
// 3. Nose-Hoover Chain NVT (LAMMPS fix nvt — fix_nh.cpp)
// ============================================================================
// Second-order Trotter factorization (nc_tchain equal sub-steps, no Suzuki-Yoshida weights).
// State slots:
//   state[0]: minus the thermostat chain energy (conserved = E_pot + E_kin - state[0])
//   state[1 .. tchain]: eta[0 .. tchain-1]
//   state[1 + tchain .. 2*tchain]: eta_dot[0 .. tchain-1]
constexpr int kNhcMaxChain = 16;

__device__ double lammps_nhc_chain(int n, int loops, double dt_ase, double kT, double dof_target,
                                   const double* Q, double* eta, double* eta_dot, double k2) {
    const double dthalf = 0.5 * dt_ase;
    const double dt4 = 0.25 * dt_ase;
    const double dt8 = 0.125 * dt_ase;
    const double ncfac = 1.0 / (double)loops;
    const double ke_target = dof_target * kT;

    double eta_dotdot[kNhcMaxChain];
    eta_dotdot[0] = (Q[0] > 0.0) ? (k2 - ke_target) / Q[0] : 0.0;
    for (int ich = 1; ich < n; ++ich) {
        eta_dotdot[ich] = (Q[ich] > 0.0) ? (Q[ich - 1] * eta_dot[ich - 1] * eta_dot[ich - 1] - kT) / Q[ich] : 0.0;
    }

    double scale = 1.0;
    for (int iloop = 0; iloop < loops; ++iloop) {
        for (int ich = n - 1; ich > 0; --ich) {
            const double expfac = (ich < n - 1) ? exp(-ncfac * dt8 * eta_dot[ich + 1]) : 1.0;
            eta_dot[ich] *= expfac;
            eta_dot[ich] += eta_dotdot[ich] * ncfac * dt4;
            eta_dot[ich] *= expfac;
        }
        const double expfac0 = (n > 1) ? exp(-ncfac * dt8 * eta_dot[1]) : 1.0;
        eta_dot[0] *= expfac0;
        eta_dot[0] += eta_dotdot[0] * ncfac * dt4;
        eta_dot[0] *= expfac0;

        const double factor_eta = exp(-ncfac * dthalf * eta_dot[0]);
        scale *= factor_eta;
        k2 *= factor_eta * factor_eta;
        eta_dotdot[0] = (Q[0] > 0.0) ? (k2 - ke_target) / Q[0] : 0.0;

        for (int ich = 0; ich < n; ++ich) {
            eta[ich] += ncfac * dthalf * eta_dot[ich];
        }

        eta_dot[0] *= expfac0;
        eta_dot[0] += eta_dotdot[0] * ncfac * dt4;
        eta_dot[0] *= expfac0;

        for (int ich = 1; ich < n; ++ich) {
            const double expfac = (ich < n - 1) ? exp(-ncfac * dt8 * eta_dot[ich + 1]) : 1.0;
            eta_dot[ich] *= expfac;
            eta_dotdot[ich] = (Q[ich] > 0.0) ? (Q[ich - 1] * eta_dot[ich - 1] * eta_dot[ich - 1] - kT) / Q[ich] : 0.0;
            eta_dot[ich] += eta_dotdot[ich] * ncfac * dt4;
            eta_dot[ich] *= expfac;
        }
    }
    return scale;
}

__global__ void nhc_half_kernel(int ndof, int tchain, int tloop, double dt_ase, double tdamp, double kb, int advance,
                                double* __restrict__ target, double* __restrict__ work, double* __restrict__ state) {
    const double kT = kb * fmax(target[0], 0.0);
    if (advance) target[0] += target[1];
    double eta[kNhcMaxChain], eta_dot[kNhcMaxChain], Q[kNhcMaxChain];
    const double q = kT * tdamp * tdamp;
    for (int j = 0; j < tchain; ++j) {
        eta[j] = state[1 + j];
        eta_dot[j] = state[1 + tchain + j];
        Q[j] = (j == 0) ? (double)ndof * q : q;
    }
    const double k2 = 2.0 * work[0];
    work[0] = 0.0;
    const double scale = lammps_nhc_chain(tchain, tloop, dt_ase, kT, (double)ndof, Q, eta, eta_dot, k2);
    double energy = (double)ndof * kT * eta[0] + 0.5 * Q[0] * eta_dot[0] * eta_dot[0];
    for (int j = 1; j < tchain; ++j) {
        energy += kT * eta[j] + 0.5 * Q[j] * eta_dot[j] * eta_dot[j];
    }
    for (int j = 0; j < tchain; ++j) {
        state[1 + j] = eta[j];
        state[1 + tchain + j] = eta_dot[j];
    }
    state[0] = -energy;
    work[1] = scale;
}

// ============================================================================
// 4. Berendsen Thermostat (LAMMPS fix nve + fix temp/berendsen)
// ============================================================================
// Applied at end_of_step after Velocity Verlet. No [0.9, 1.1] clamp.
__global__ void berendsen_scale_kernel(int ndof, double dt_over_tau, double kb, double* __restrict__ target,
                                       double* __restrict__ work, double* __restrict__ state,
                                       const int* __restrict__ skip_if_nz) {
    if (skip_if_nz && *skip_if_nz) return;
    const double t0 = fmax(target[0], 0.0);
    target[0] += target[1];
    const double kinetic = work[0];
    work[0] = 0.0;
    work[5] = kinetic;  // for berendsen_npt_kernel's ideal-gas pressure
    double scale = 1.0;
    if (kinetic > 1e-100 && ndof > 0) {
        const double temp = 2.0 * kinetic / ((double)ndof * kb);
        const double arg = 1.0 + (t0 / temp - 1.0) * dt_over_tau;
        scale = arg > 0.0 ? sqrt(arg) : 0.0;
        if (state) state[0] += (scale * scale - 1.0) * kinetic;
    }
    work[1] = scale;
}

__global__ void scale_velocities_kernel(int N, const double* __restrict__ work, double* __restrict__ vel64,
                                        const int* __restrict__ skip_if_nz) {
    if (skip_if_nz && *skip_if_nz) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double s = work[1];
    #pragma unroll
    for (int c = 0; c < 3; ++c) vel64[i * 3 + c] *= s;
}

__global__ void kinetic_energy_kernel(
    int N,
    const double* __restrict__ masses,
    const double* __restrict__ vel64,
    double* __restrict__ out_ke,
    const int* __restrict__ skip_if_nz
) {
    if (skip_if_nz && *skip_if_nz) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double ke = 0.0;
    if (i < N) {
        double vx = vel64[i * 3 + 0];
        double vy = vel64[i * 3 + 1];
        double vz = vel64[i * 3 + 2];
        ke = 0.5 * masses[i] * (vx * vx + vy * vy + vz * vz);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ke += loup_shfl_xor32(ke, off);
    __shared__ double s_ke[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_ke[warp] = ke;
    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0.0;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) sum += s_ke[w];
        atomicAdd(out_ke, sum);
    }
}

__global__ void kinetic_tensor_kernel(int N, const double* __restrict__ masses, const double* __restrict__ vel64,
                                      double* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double k[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (i < N) {
        const double m = masses[i];
        const double vx = vel64[i * 3 + 0], vy = vel64[i * 3 + 1], vz = vel64[i * 3 + 2];
        k[0] = m * vx * vx; k[1] = m * vx * vy; k[2] = m * vx * vz;
        k[3] = m * vy * vy; k[4] = m * vy * vz; k[5] = m * vz * vz;
    }
    __shared__ double s_k[6][8];
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int a = 0; a < 6; ++a) {
        double v = k[a];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += loup_shfl_xor32(v, off);
        if ((threadIdx.x & 31) == 0) s_k[a][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < 6) {
        double sum = 0.0;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) sum += s_k[threadIdx.x][w];
        atomicAdd(out + threadIdx.x, sum);
    }
}

__device__ void mat3_mul_d(const double* a, const double* b, double* out) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] + a[r * 3 + 1] * b[1 * 3 + c] + a[r * 3 + 2] * b[2 * 3 + c];
}

__device__ void mat3_inv_d(const double* h, double* inv) {
    const double c00 = h[4] * h[8] - h[5] * h[7];
    const double c01 = h[5] * h[6] - h[3] * h[8];
    const double c02 = h[3] * h[7] - h[4] * h[6];
    const double inv_det = 1.0 / (h[0] * c00 + h[1] * c01 + h[2] * c02);
    inv[0] = c00 * inv_det;
    inv[1] = (h[2] * h[7] - h[1] * h[8]) * inv_det;
    inv[2] = (h[1] * h[5] - h[2] * h[4]) * inv_det;
    inv[3] = c01 * inv_det;
    inv[4] = (h[0] * h[8] - h[2] * h[6]) * inv_det;
    inv[5] = (h[2] * h[3] - h[0] * h[5]) * inv_det;
    inv[6] = c02 * inv_det;
    inv[7] = (h[1] * h[6] - h[0] * h[7]) * inv_det;
    inv[8] = (h[0] * h[4] - h[1] * h[3]) * inv_det;
}

// ============================================================================
// 6. Langevin NPT (LAMMPS fix nve + fix langevin + fix press/langevin — GJF 2014)
// ============================================================================
// Exact LAMMPS units-metal equations from fix_press_langevin.cpp:
//   dt_ps = dt_fs * 1e-3, p_period_ps = tau_p_fs * 1e-3, p_fric = p_period_ps,
//   p_mass = (N + 1) * kB * T_mass * p_period_ps^2,
//   gjfa = (1 - p_fric * dt_ps / 2) / (1 + p_fric * dt_ps / 2),
//   gjfb = 1 / (1 + p_fric * dt_ps / 2).
// State slots:
//   state[1..6]:   p_deriv[0..5]   (xx, yy, zz, yz, xz, xy)
//   state[7..12]:  f_piston[0..5]
//   state[13..18]: fran[0..5]
constexpr int kPlangDeriv = 1, kPlangForce = 7, kPlangFran = 13;

__global__ void press_langevin_first_kernel(
    int full, double dt_ps, double p_fric, double p_mass, double gjfb, double kb,
    unsigned long long seed, const unsigned long long* __restrict__ step_counter, unsigned long long step_off,
    const double* __restrict__ target, double* __restrict__ state, CellDev* __restrict__ cell
) {
    const double temp = fmax(target[0], 0.0);
    const double gamma_p = sqrt(2.0 * p_fric * kb * dt_ps * temp);
    double* p_deriv = state + kPlangDeriv;
    const double* f_piston = state + kPlangForce;
    double* fran = state + kPlangFran;

    for (int i = 0; i < 6; ++i) fran[i] = 0.0;
    if (gamma_p > 0.0) {
        curandStatePhilox4_32_10_t rng;
        curand_init(seed, 1ULL << 41, (step_counter[0] + step_off) * 16ULL, &rng);
        if (!full) {
            const double r = gamma_p * curand_normal2_double(&rng).x;
            fran[0] = fran[1] = fran[2] = r;
        } else {
            const double2 n0 = curand_normal2_double(&rng);
            const double2 n1 = curand_normal2_double(&rng);
            const double2 n2 = curand_normal2_double(&rng);
            fran[0] = gamma_p * n0.x;
            fran[1] = gamma_p * n0.y;
            fran[2] = gamma_p * n1.x;
            fran[3] = gamma_p * n1.y;
            fran[4] = gamma_p * n2.x;
            fran[5] = gamma_p * n2.y;
        }
    }

    double disp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int nc = full ? 6 : 3;
    for (int i = 0; i < nc; ++i) {
        disp[i] = dt_ps * p_deriv[i] * gjfb
                + 0.5 * dt_ps * dt_ps * f_piston[i] * gjfb / p_mass
                + 0.5 * dt_ps * fran[i] * gjfb / p_mass;
    }

    const double* h = cell->h;
    double h_new[9];
    for (int i = 0; i < 9; ++i) h_new[i] = h[i];
    if (!full) {
        for (int a = 0; a < 3; ++a) {
            const double L = sqrt(h[a * 3 + 0] * h[a * 3 + 0] + h[a * 3 + 1] * h[a * 3 + 1] + h[a * 3 + 2] * h[a * 3 + 2]);
            const double dil = (L + disp[a]) / L;
            for (int c = 0; c < 3; ++c) h_new[a * 3 + c] = h[a * 3 + c] * dil;
        }
    } else {
        const double dil0 = (h[0] + disp[0]) / h[0];
        const double dil1 = (h[4] + disp[1]) / h[4];
        const double dil2 = (h[8] + disp[2]) / h[8];
        h_new[0] = h[0] * dil0;
        h_new[4] = h[4] * dil1;
        h_new[8] = h[8] * dil2;
        // Off-diagonal tilts: yz = h[7], xz = h[6], xy = h[3]
        h_new[7] = h[7] + disp[3];
        h_new[6] = h[6] + disp[4];
        h_new[3] = h[3] + disp[5];
    }

    double h_inv[9];
    mat3_inv_d(h, h_inv);
    mat3_mul_d(h_inv, h_new, cell->move);
    cell->has_move = 1;
}

__global__ void press_langevin_second_kernel(
    int full, int N, double dt_ps, double p_mass, double gjfa, double gjfb, double kb, double p_target_bar,
    const double* __restrict__ virial, const CellDev* __restrict__ cell,
    double* __restrict__ target, double* __restrict__ state, unsigned long long* __restrict__ step_counter
) {
    const double temp = fmax(target[0], 0.0);
    const double volume = cell->volume;
    const double pk = (double)N * kb * temp / volume * LMP_NKTV2P;
    double p_cur[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (!full) {
        const double p_vir = -(virial[0] + virial[3] + virial[5]) / (3.0 * volume) * LMP_NKTV2P;
        p_cur[0] = p_cur[1] = p_cur[2] = p_vir + pk;
    } else {
        p_cur[0] = -virial[0] / volume * LMP_NKTV2P + pk;
        p_cur[1] = -virial[3] / volume * LMP_NKTV2P + pk;
        p_cur[2] = -virial[5] / volume * LMP_NKTV2P + pk;
        p_cur[3] = -virial[4] / volume * LMP_NKTV2P;  // yz
        p_cur[4] = -virial[2] / volume * LMP_NKTV2P;  // xz
        p_cur[5] = -virial[1] / volume * LMP_NKTV2P;  // xy
    }
    double* p_deriv = state + kPlangDeriv;
    double* f_piston = state + kPlangForce;
    const double* fran = state + kPlangFran;
    const int nc = full ? 6 : 3;
    for (int i = 0; i < nc; ++i) {
        const double f_old = f_piston[i];
        const double f_new = p_cur[i] - (i < 3 ? p_target_bar : 0.0);
        f_piston[i] = f_new;
        p_deriv[i] = gjfa * p_deriv[i]
                   + 0.5 * dt_ps * (gjfa * f_old + f_new) / p_mass
                   + fran[i] * gjfb / p_mass;
    }
    state[0] = 0.0;
    step_counter[0] += 1ULL;
    target[0] += target[1];
}

// ============================================================================
// 7. MTK NPT (LAMMPS fix npt — fix_nh.cpp: Shinoda-Shiga-Mikami / Tuckerman)
// ============================================================================
// Step order (identical to LAMMPS FixNH):
//   initial_integrate:
//     nhc_press_integrate -> nhc_temp_integrate -> nh_omega_dot -> nh_v_press ->
//     nve_v -> remap(dt/2) -> nve_x(dt) -> remap(dt/2)
//   [force + virial pass]
//   final_integrate:
//     nve_v -> nh_v_press -> nh_omega_dot -> nhc_temp_integrate -> nhc_press_integrate
//
// State slots:
//   state[0]: -conserved_extra (conserved = E_pot + E_kin - state[0])
//   state[1..6]: omega_dot[0..5] (xx, yy, zz, yz, xz, xy)
//   state[10 .. 10+tchain-1]: eta
//   state[10+tchain .. 10+2*tchain-1]: eta_dot
//   state[10+2*tchain .. 10+2*tchain+pchain-1]: etap
//   state[10+2*tchain+pchain .. 10+2*tchain+2*pchain-1]: etap_dot
// Work slots:
//   work[1]:  second-half velocity scale (for scale_velocities_kernel)
//   work[6]:  first-half velocity scale st
//   work[8..10]:  nh_v_press diagonal factors exp(-dt4*(omega_dot[0..2]+mtk_term2))
//   work[11..13]: omega_dot[3..5] (yz, xz, xy) for nh_v_press
//   work[17..25]: M_half^T (row-major 3x3 matrix for remap(dt/2))
//   work[44..49]: kinetic tensor sum m v_a v_b (xx, xy, xz, yy, yz, zz)
constexpr int kMtkMaxChain = 8;
constexpr int kMtkOmega = 1, kMtkChains = 10;
constexpr int kMtkScale = 6, kMtkVfac = 8, kMtkWoff = 11, kMtkMhalf = 17, kMtkK = 44;

struct MtkChains {
    double Q[kMtkMaxChain], R[kMtkMaxChain];
    double *eta, *eta_dot, *etap, *etap_dot;
};

__device__ void mtk_chains_setup(int tchain, int pchain, int ndof, double kT_cur, double tdamp, double r_p,
                                 double* state, MtkChains* c) {
    const double q_t = kT_cur * tdamp * tdamp;
    for (int j = 0; j < tchain; ++j) c->Q[j] = (j == 0) ? (double)ndof * q_t : q_t;
    for (int j = 0; j < pchain; ++j) c->R[j] = r_p;  // LAMMPS: etap_mass[ich] = kB * T_mass * pdamp^2 for all ich
    c->eta = state + kMtkChains;
    c->eta_dot = c->eta + tchain;
    c->etap = c->eta_dot + tchain;
    c->etap_dot = c->etap + pchain;
}

__device__ double mtk_cell_k2(int full, const double* omega_dot, double omega_mass) {
    if (!full) return 3.0 * omega_mass * omega_dot[0] * omega_dot[0];
    double sum = 0.0;
    for (int i = 0; i < 6; ++i) sum += omega_mass * omega_dot[i] * omega_dot[i];
    return sum;
}

__device__ void lammps_nh_omega_dot(int full, double dt_ase, int n_atoms, double pressure, double volume,
                                    const double* k, const double* virial, double omega_mass,
                                    double* omega_dot, double* out_mtk_term2) {
    const double dthalf = 0.5 * dt_ase;
    const double ke2 = k[0] + k[3] + k[5];
    const double mtk_term1 = ke2 / (3.0 * (double)n_atoms);
    if (!full) {
        const double p_cur = (ke2 - (virial[0] + virial[3] + virial[5])) / (3.0 * volume);
        const double f_omega = ((p_cur - pressure) * volume + mtk_term1) / omega_mass;
        omega_dot[0] += f_omega * dthalf;
        omega_dot[1] = omega_dot[2] = omega_dot[0];
        omega_dot[3] = omega_dot[4] = omega_dot[5] = 0.0;
        *out_mtk_term2 = omega_dot[0] / (double)n_atoms;
    } else {
        const int diag[3] = {0, 3, 5};
        for (int a = 0; a < 3; ++a) {
            const double p_cur = (k[diag[a]] - virial[diag[a]]) / volume;
            const double f_omega = ((p_cur - pressure) * volume + mtk_term1) / omega_mass;
            omega_dot[a] += f_omega * dthalf;
        }
        *out_mtk_term2 = (omega_dot[0] + omega_dot[1] + omega_dot[2]) / (3.0 * (double)n_atoms);
        // Off-diagonal: omega_dot[3]=yz (idx 4), omega_dot[4]=xz (idx 2), omega_dot[5]=xy (idx 1)
        const int off[3] = {4, 2, 1};
        for (int a = 0; a < 3; ++a) {
            const double p_cur = (k[off[a]] - virial[off[a]]) / volume;
            const double f_omega = (p_cur * volume) / omega_mass;
            omega_dot[3 + a] += f_omega * dthalf;
        }
    }
}

// Computes M^T (row-major 3x3) for LAMMPS FixNH::remap(dto), where H_new = M * H_old and x_row_new = x_row_old * M^T.
__device__ void lammps_remap_matrix_T(int full, double dto, const double* w, double* mT) {
    if (!full) {
        const double e = exp(dto * w[0]);
        for (int i = 0; i < 9; ++i) mT[i] = (i % 4 == 0) ? e : 0.0;
        return;
    }
    const double dto2 = 0.5 * dto, dto4 = 0.25 * dto, dto8 = 0.125 * dto;
    double h0 = 1.0, h1 = 1.0, h2 = 1.0, h3 = 0.0, h4 = 0.0, h5 = 0.0;
    // Off-diagonal first half (exact LAMMPS fix_nh.cpp order: h4, h3, h5, h4)
    double e;
    e = exp(dto8 * w[0]); h4 = (h4 * e + dto4 * (w[5] * h3 + w[4] * h2)) * e;
    e = exp(dto4 * w[1]); h3 = (h3 * e + dto2 * (w[3] * h2)) * e;
    e = exp(dto4 * w[0]); h5 = (h5 * e + dto2 * (w[5] * h1)) * e;
    e = exp(dto8 * w[0]); h4 = (h4 * e + dto4 * (w[5] * h3 + w[4] * h2)) * e;
    // Diagonal
    h0 *= exp(dto * w[0]);
    h1 *= exp(dto * w[1]);
    h2 *= exp(dto * w[2]);
    // Off-diagonal second half
    e = exp(dto8 * w[0]); h4 = (h4 * e + dto4 * (w[5] * h3 + w[4] * h2)) * e;
    e = exp(dto4 * w[1]); h3 = (h3 * e + dto2 * (w[3] * h2)) * e;
    e = exp(dto4 * w[0]); h5 = (h5 * e + dto2 * (w[5] * h1)) * e;
    e = exp(dto8 * w[0]); h4 = (h4 * e + dto4 * (w[5] * h3 + w[4] * h2)) * e;
    // M is upper-triangular [[h0, h5, h4], [0, h1, h3], [0, 0, h2]], so M^T is lower-triangular:
    mT[0] = h0;  mT[1] = 0.0; mT[2] = 0.0;
    mT[3] = h5;  mT[4] = h1;  mT[5] = 0.0;
    mT[6] = h4;  mT[7] = h3;  mT[8] = h2;
}

__global__ void mtk_first_kernel(
    int full, int n_atoms, double dt_ase, int tchain, int tloop, int pchain, int ploop, int ndof,
    double tdamp, double r_p, double omega_mass, double kb, double pressure,
    const double* __restrict__ target, double* __restrict__ state,
    double* __restrict__ work, const double* __restrict__ virial, CellDev* __restrict__ cell
) {
    const double kT = kb * fmax(target[0], 0.0);
    double* w = state + kMtkOmega;
    const int nw = full ? 6 : 3;
    MtkChains c;
    mtk_chains_setup(tchain, pchain, ndof, kT, tdamp, r_p, state, &c);

    // 1. nhc_press_integrate
    const double sb = lammps_nhc_chain(pchain, ploop, dt_ase, kT, full ? 6.0 : 1.0,
                                       c.R, c.etap, c.etap_dot, mtk_cell_k2(full, w, omega_mass));
    for (int i = 0; i < nw; ++i) w[i] *= sb;
    if (!full) w[1] = w[2] = w[0];

    // 2. nhc_temp_integrate
    double* tensor = work + kMtkK;
    const double st = lammps_nhc_chain(tchain, tloop, dt_ase, kT, (double)ndof,
                                       c.Q, c.eta, c.eta_dot, tensor[0] + tensor[3] + tensor[5]);
    double k[6];
    for (int i = 0; i < 6; ++i) {
        k[i] = st * st * tensor[i];
        tensor[i] = 0.0;
    }

    // 3. nh_omega_dot
    double mtk_term2 = 0.0;
    lammps_nh_omega_dot(full, dt_ase, n_atoms, pressure, cell->volume, k, virial, omega_mass, w, &mtk_term2);

    // 4. Precompute nh_v_press factors and remap(dt/2) matrix
    work[kMtkScale] = st;
    const double dt4 = 0.25 * dt_ase;
    for (int a = 0; a < 3; ++a) work[kMtkVfac + a] = exp(-dt4 * (w[a] + mtk_term2));
    for (int a = 0; a < 3; ++a) work[kMtkWoff + a] = full ? w[3 + a] : 0.0;

    lammps_remap_matrix_T(full, 0.5 * dt_ase, w, work + kMtkMhalf);
    mat3_mul_d(work + kMtkMhalf, work + kMtkMhalf, cell->move);
    cell->has_move = 1;
}

__global__ void mtk_first_atoms_kernel(
    int full, int N, double dt_ase, const double* __restrict__ work, const double* __restrict__ forces,
    const double* __restrict__ inv_masses, double* __restrict__ pos64, double* __restrict__ vel64,
    unsigned int* __restrict__ max_step_disp2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d2 = 0.0;
    if (i < N) {
        const double st = work[kMtkScale];
        const double f0 = work[kMtkVfac + 0], f1 = work[kMtkVfac + 1], f2 = work[kMtkVfac + 2];
        const double w3 = work[kMtkWoff + 0], w4 = work[kMtkWoff + 1], w5 = work[kMtkWoff + 2];
        const double* mh = work + kMtkMhalf;
        const double dthalf = 0.5 * dt_ase;
        const double half_dt_im = dthalf * inv_masses[i];

        double x[3], v[3], t[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            x[c] = pos64[i * 3 + c];
            v[c] = st * vel64[i * 3 + c];
        }
        const double x0[3] = {x[0], x[1], x[2]};

        // nh_v_press
        v[0] *= f0; v[1] *= f1; v[2] *= f2;
        if (full) {
            v[0] += -dthalf * (v[1] * w5 + v[2] * w4);
            v[1] += -dthalf * (v[2] * w3);
        }
        v[0] *= f0; v[1] *= f1; v[2] *= f2;

        // nve_v
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            v[c] += half_dt_im * forces[i * 3 + c];
            vel64[i * 3 + c] = v[c];
        }

        // remap(dt/2) -> nve_x(dt) -> remap(dt/2)
        #pragma unroll
        for (int c = 0; c < 3; ++c) t[c] = x[0] * mh[c] + x[1] * mh[3 + c] + x[2] * mh[6 + c];
        #pragma unroll
        for (int c = 0; c < 3; ++c) t[c] += dt_ase * v[c];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const double xn = t[0] * mh[c] + t[1] * mh[3 + c] + t[2] * mh[6 + c];
            pos64[i * 3 + c] = xn;
            d2 += (xn - x0[c]) * (xn - x0[c]);
        }
    }
    record_step_disp2(d2, max_step_disp2);
}

__global__ void mtk_kick_kernel(int full, int N, double dt_ase, const double* __restrict__ work,
                                const double* __restrict__ forces, const double* __restrict__ inv_masses,
                                double* __restrict__ vel64) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double f0 = work[kMtkVfac + 0], f1 = work[kMtkVfac + 1], f2 = work[kMtkVfac + 2];
    const double w3 = work[kMtkWoff + 0], w4 = work[kMtkWoff + 1], w5 = work[kMtkWoff + 2];
    const double dthalf = 0.5 * dt_ase;
    const double half_dt_im = dthalf * inv_masses[i];

    // nve_v
    double v[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) v[c] = vel64[i * 3 + c] + half_dt_im * forces[i * 3 + c];

    // nh_v_press
    v[0] *= f0; v[1] *= f1; v[2] *= f2;
    if (full) {
        v[0] += -dthalf * (v[1] * w5 + v[2] * w4);
        v[1] += -dthalf * (v[2] * w3);
    }
    v[0] *= f0; v[1] *= f1; v[2] *= f2;

    #pragma unroll
    for (int c = 0; c < 3; ++c) vel64[i * 3 + c] = v[c];
}

__global__ void mtk_second_kernel(
    int full, int n_atoms, double dt_ase, int tchain, int tloop, int pchain, int ploop, int ndof,
    double tdamp, double r_p, double omega_mass, double kb, double pressure,
    double* __restrict__ target, double* __restrict__ state, double* __restrict__ work,
    const double* __restrict__ virial, const CellDev* __restrict__ cell
) {
    const double kT = kb * fmax(target[0], 0.0);
    target[0] += target[1];
    double* w = state + kMtkOmega;
    const int nw = full ? 6 : 3;
    MtkChains c;
    mtk_chains_setup(tchain, pchain, ndof, kT, tdamp, r_p, state, &c);

    // 1. nh_omega_dot
    double* tensor = work + kMtkK;
    double mtk_term2 = 0.0;
    lammps_nh_omega_dot(full, dt_ase, n_atoms, pressure, cell->volume, tensor, virial, omega_mass, w, &mtk_term2);

    // 2. nhc_temp_integrate
    work[1] = lammps_nhc_chain(tchain, tloop, dt_ase, kT, (double)ndof,
                               c.Q, c.eta, c.eta_dot, tensor[0] + tensor[3] + tensor[5]);
    for (int i = 0; i < 6; ++i) tensor[i] = 0.0;

    // 3. nhc_press_integrate
    const double sb = lammps_nhc_chain(pchain, ploop, dt_ase, kT, full ? 6.0 : 1.0,
                                       c.R, c.etap, c.etap_dot, mtk_cell_k2(full, w, omega_mass));
    for (int i = 0; i < nw; ++i) w[i] *= sb;
    if (!full) w[1] = w[2] = w[0];

    // Conserved quantity extra terms (thermostat chain + barostat chain + barostat KE + P V)
    double energy = (double)ndof * kT * c.eta[0] + 0.5 * c.Q[0] * c.eta_dot[0] * c.eta_dot[0];
    for (int j = 1; j < tchain; ++j) {
        energy += kT * c.eta[j] + 0.5 * c.Q[j] * c.eta_dot[j] * c.eta_dot[j];
    }
    energy += (full ? 6.0 : 1.0) * kT * c.etap[0] + 0.5 * c.R[0] * c.etap_dot[0] * c.etap_dot[0];
    for (int j = 1; j < pchain; ++j) {
        energy += kT * c.etap[j] + 0.5 * c.R[j] * c.etap_dot[j] * c.etap_dot[j];
    }
    energy += 0.5 * mtk_cell_k2(full, w, omega_mass) + pressure * cell->volume;
    state[0] = -energy;
}

// ============================================================================
// 8. BAOAB Langevin NVT (LAMMPS EXTRA-FIX/fix_baoab.cpp)
// ============================================================================
// initial_integrate: B (half kick) -> A (half drift) -> O (exact OU, Gaussian) -> A (half drift),
// with optional zero-momentum correction (fix_com / zero yes) and reservoir energy tally.
// final_integrate:   B (nve_second_half_kernel).
__global__ void baoab_nvt_first_half_kernel(
    int N, double dt_ase, double c1, double one_minus_c1sq, double kb, int fix_com, int advance,
    unsigned long long seed, unsigned long long* __restrict__ step_counter,
    double* __restrict__ target, double* __restrict__ state,
    const double* __restrict__ forces, const double* __restrict__ masses,
    const double* __restrict__ inv_masses,
    double* __restrict__ pos64, double* __restrict__ vel64,
    double* __restrict__ com, unsigned int* __restrict__ max_step_disp2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long step = *step_counter;
    const double kT = kb * fmax(target[0], 0.0);
    double d2 = 0.0;
    double de = 0.0;
    double fran[3] = {0.0, 0.0, 0.0};
    if (i < N) {
        const double im = inv_masses[i];
        const double m = masses[i];
        const double dthalf = 0.5 * dt_ase;
        const double dtfm = dthalf * im;
        double x[3], v[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = i * 3 + c;
            x[c] = pos64[idx];
            v[c] = vel64[idx] + dtfm * forces[idx];  // B
            x[c] += dthalf * v[c];                   // A
        }
        const double x0[3] = {pos64[i * 3 + 0], pos64[i * 3 + 1], pos64[i * 3 + 2]};
        if (im != 0.0) {
            const double ke_before = 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            const double c2 = sqrt(kT * im * one_minus_c1sq);
            double r[3] = {0.0, 0.0, 0.0};
            if (c2 > 0.0) {
                curandStatePhilox4_32_10_t rng;
                curand_init(seed, (unsigned long long)i, step * 16ULL, &rng);
                const double2 n0 = curand_normal2_double(&rng);
                const double2 n1 = curand_normal2_double(&rng);
                r[0] = n0.x;
                r[1] = n0.y;
                r[2] = n1.x;
            }
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const double kick = c2 * r[c];
                v[c] = c1 * v[c] + kick;             // O
                if (fix_com) fran[c] = m * kick;
            }
            const double ke_after = 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            de = ke_after - ke_before;
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            x[c] += dthalf * v[c];                   // A
            pos64[i * 3 + c] = x[c];
            vel64[i * 3 + c] = v[c];
            d2 += (x[c] - x0[c]) * (x[c] - x0[c]);
        }
    }
    if (!fix_com) record_step_disp2(d2, max_step_disp2);
    // Reduce reservoir energy change into state[0] (conserved = E_pot + E_kin - state[0])
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) de += loup_shfl_xor32(de, off);
    if ((threadIdx.x & 31) == 0 && de != 0.0) atomicAdd(state, de);
    if (fix_com) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double s = fran[c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += loup_shfl_xor32(s, off);
            if ((threadIdx.x & 31) == 0 && s != 0.0) atomicAdd(com + c, s);
        }
    }
    if (i == 0 && advance) {
        *step_counter = step + 1ULL;
        target[0] += target[1];
    }
}

__global__ void baoab_nvt_fixcom_apply_kernel(
    int N, double dt_ase, double inv_total_mass, const double* __restrict__ com,
    double* __restrict__ pos64, double* __restrict__ vel64,
    unsigned int* __restrict__ max_step_disp2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d2 = 0.0;
    if (i < N) {
        const double dthalf = 0.5 * dt_ase;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const double vcorr = com[c] * inv_total_mass;
            vel64[i * 3 + c] -= vcorr;
            pos64[i * 3 + c] -= dthalf * vcorr;
            const double dx = dt_ase * vel64[i * 3 + c];
            d2 += dx * dx;
        }
    }
    record_step_disp2(d2, max_step_disp2);
}

}  // namespace loup
