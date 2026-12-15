#pragma once
// ============================================================================
// bench_abba.cuh — Sustained >=3.0s mirrored A-B-B-A CUDA timing harness
// and force/signed-error audit utilities for Loup-F v2 Gate 0.
// ============================================================================

#include "cuda_helpers.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace loup_f {

struct BenchStats {
    double ns_per_atom = 0.0;
    double ms_per_step = 0.0;
    double total_sec = 0.0;
    int iters = 0;
};

template <typename LaunchFn>
inline BenchStats measure_sustained_block(LaunchFn&& fn, int N_atoms, double min_sec = 3.0) {
    // Warmup >= 200 ms
    cudaEvent_t ev0, ev1;
    LF_CUDA_CHECK(cudaEventCreate(&ev0));
    LF_CUDA_CHECK(cudaEventCreate(&ev1));

    fn();
    LF_CUDA_CHECK(cudaDeviceSynchronize());

    int cal_iters = 4;
    float cal_ms = 0.0f;
    while (cal_ms < 200.0f) {
        LF_CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < cal_iters; ++it) fn();
        LF_CUDA_CHECK(cudaEventRecord(ev1));
        LF_CUDA_CHECK(cudaEventSynchronize(ev1));
        LF_CUDA_CHECK(cudaEventElapsedTime(&cal_ms, ev0, ev1));
        if (cal_ms < 200.0f) cal_iters = std::min(cal_iters * 2, 1 << 20);
    }

    double ms_est = double(cal_ms) / double(cal_iters);
    int run_iters = std::max(10, (int)std::ceil((min_sec * 1000.0) / std::max(ms_est, 1e-4)));

    LF_CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < run_iters; ++it) fn();
    LF_CUDA_CHECK(cudaEventRecord(ev1));
    LF_CUDA_CHECK(cudaEventSynchronize(ev1));
    float tot_ms = 0.0f;
    LF_CUDA_CHECK(cudaEventElapsedTime(&tot_ms, ev0, ev1));

    LF_CUDA_CHECK(cudaEventDestroy(ev0));
    LF_CUDA_CHECK(cudaEventDestroy(ev1));

    BenchStats st;
    st.iters = run_iters;
    st.total_sec = double(tot_ms) * 1e-3;
    st.ms_per_step = double(tot_ms) / double(run_iters);
    st.ns_per_atom = (st.ms_per_step * 1e6) / double(N_atoms);
    return st;
}

template <typename FnA, typename FnB>
inline void run_abba_pair(
    const char* label, const char* nameA, FnA&& fnA, const char* nameB, FnB&& fnB,
    int N_atoms, double min_block_sec = 3.0)
{
    BenchStats a1 = measure_sustained_block(fnA, N_atoms, min_block_sec);
    BenchStats b1 = measure_sustained_block(fnB, N_atoms, min_block_sec);
    BenchStats b2 = measure_sustained_block(fnB, N_atoms, min_block_sec);
    BenchStats a2 = measure_sustained_block(fnA, N_atoms, min_block_sec);

    double medA = 0.5 * (a1.ns_per_atom + a2.ns_per_atom);
    double medB = 0.5 * (b1.ns_per_atom + b2.ns_per_atom);
    double driftA = std::fabs(a1.ns_per_atom - a2.ns_per_atom) / std::max(medA, 1e-9) * 100.0;
    double driftB = std::fabs(b1.ns_per_atom - b2.ns_per_atom) / std::max(medB, 1e-9) * 100.0;
    std::printf("ABBA %-22s | %-14s %7.3f ns/at (%.2fs, drift %.2f%%) | %-14s %7.3f ns/at (%.2fs, drift %.2f%%) | ratio B/A = %.4fx\n",
                label,
                nameA, medA, a1.total_sec + a2.total_sec, driftA,
                nameB, medB, b1.total_sec + b2.total_sec, driftB,
                medB / std::max(medA, 1e-9));
}

struct ForceAudit {
    double rmse = 0.0;
    double max_abs = 0.0;
    double mean_signed = 0.0;      // mean((F - F_ref) * sign(F_ref))
    double net_force_norm = 0.0;   // ||sum_i F_i||
    double net_force_per_atom = 0.0;
};

inline ForceAudit audit_forces(
    const std::vector<double>& F_test, const std::vector<double>& F_ref, int N)
{
    ForceAudit a;
    double sse = 0.0, sgn_sum = 0.0;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    int n_sgn = 0;
    for (int i = 0; i < N; ++i) {
        sx += F_test[3*i+0]; sy += F_test[3*i+1]; sz += F_test[3*i+2];
        for (int d = 0; d < 3; ++d) {
            double ref = F_ref[3*i+d];
            double err = F_test[3*i+d] - ref;
            sse += err * err;
            if (std::fabs(err) > a.max_abs) a.max_abs = std::fabs(err);
            if (std::fabs(ref) > 1e-12) {
                sgn_sum += err * ((ref > 0.0) ? 1.0 : -1.0);
                ++n_sgn;
            }
        }
    }
    a.rmse = std::sqrt(sse / double(3 * N));
    a.mean_signed = (n_sgn > 0) ? (sgn_sum / double(n_sgn)) : 0.0;
    a.net_force_norm = std::sqrt(sx*sx + sy*sy + sz*sz);
    a.net_force_per_atom = a.net_force_norm / double(N);
    return a;
}

} // namespace loup_f
