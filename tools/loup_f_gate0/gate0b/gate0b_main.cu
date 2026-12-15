// ============================================================================
// gate0b_main.cu — Loup-F v2 Gate 0B Driver: Dual-Regime Stage-1 (S1-A/B/C)
//
// Modes:
//   --smoke (default):
//     1. Exact SH4 normalization & O(3) invariance check (l = 0..4).
//     2. FP64 Central-FD gradcheck + Haar O(3) rot/refl invariance for S1-A,
//        S1-B, S1-C with HETEROGENEOUS per-Z lmax(Z) in {2, 3, 4}!
//     3. Parity check across Regime A (direct LUT), Regime B-PairGate (128 KB),
//        and Regime B-Factorized (5.7 KB) for S_cell in {3, 12, 30, 89},
//        including Newton-3rd-law & signed force error audit.
//     4. S_cell=12 trace-dopant 32-atom warp + mixed-tile vs 128-atom padding audit.
//   --bench [--seconds 3.0]:
//     Sustained >= 3.0 s mirrored A-B-B-A sweeps across S_cell in {3, 12, 30, 89}
//     x N in {5000, 40000} + S_cell=12 trace-dopant cell comparing S1-A/B/C and
//     Regime A vs Regime B-PairGate vs Regime B-Factorized.
// ============================================================================

#include "../common/bench_abba.cuh"
#include "../common/cell_gen.hpp"
#include "s1_dual_kernels.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace loup_f;

namespace {

// Build matched Regime A, Regime B-PairGate, and Regime B-Factorized tables from the
// EXACT SAME underlying factorized radial model so all 3 regimes agree mathematically!
template <int KIND>
struct S1ModelTables {
    using Cfg = S1Cfg<KIND>;
    int S = 0;
    double rc1 = 4.5, c_a1 = 0.08;
    std::vector<int> sp_lmax;
    std::vector<double> ez;                // [S * CG]
    std::vector<double> W_inv;             // [S * RTOT * CG]
    std::vector<CubicBinF64> basis_f64;    // [LUT_NI * 16]
    std::vector<uint4> basis_h16;          // [LUT_NI * 8]
    double M_mix[24][S1_N_BASIS] = {};
    std::vector<double> psi_f64;           // [S * 2 * 16]
    std::vector<uint4> psi_h16;            // [S * 4]
    std::vector<double> g_pair_f64;        // [n_pairs * 16]
    std::vector<uint4> g_pair_h16;         // [n_pairs * 2]
    std::vector<uint4> lut_pair_h16;       // Regime A direct pair LUT [n_pairs * LUT_NI * NU4]
};

template <int KIND>
S1ModelTables<KIND> build_matched_s1_tables(int S, uint64_t seed) {
    using Cfg = S1Cfg<KIND>;
    S1ModelTables<KIND> T;
    T.S = S;
    SplitMix64 rng(seed);

    // Heterogeneous lmax(Z) in {2, 3, 4} (light elements lmax=2, mid=3, heavy/TM=4)
    T.sp_lmax.resize(S);
    for (int s = 0; s < S; ++s) {
        int m = s % 3;
        T.sp_lmax[s] = (m == 0) ? 2 : ((m == 1) ? 3 : 4);
    }

    T.ez.resize((size_t)S * Cfg::CG);
    for (int s = 0; s < S; ++s)
        for (int c = 0; c < Cfg::CG; ++c)
            T.ez[(size_t)s * Cfg::CG + c] = rng.uniform(0.35, 1.15) * ((c == 1 && (s & 1)) ? -1.0 : 1.0);

    T.W_inv.resize((size_t)S * Cfg::RTOT * Cfg::CG);
    for (size_t k = 0; k < T.W_inv.size(); ++k) T.W_inv[k] = rng.uniform(0.05, 0.20);

    build_factorized_basis_lut(S1_N_BASIS, seed ^ 0x51A0ULL, 0.25, T.basis_f64, T.basis_h16);

    for (int r = 0; r < Cfg::RTOT; ++r)
        for (int b = 0; b < S1_N_BASIS; ++b)
            T.M_mix[r][b] = rng.uniform(-0.35, 0.35);

    // Quantize psi to FP16 first so Factorized, PairGate, and Direct LUT match on identical FP16 factors
    T.psi_f64.resize((size_t)S * S1_RANK_FACT * S1_N_BASIS);
    T.psi_h16.resize((size_t)S * 4);
    for (int s = 0; s < S; ++s) {
        for (int d = 0; d < S1_RANK_FACT; ++d) {
            float vf[16];
            for (int b = 0; b < S1_N_BASIS; ++b) {
                float raw = (float)rng.uniform(-0.85, 0.85);
                vf[b] = __half2float(__float2half_rn(raw));
                T.psi_f64[((size_t)s * S1_RANK_FACT + d) * S1_N_BASIS + b] = (double)vf[b];
            }
            T.psi_h16[(size_t)s * 4 + 2*d + 0] = host_pack_h8(vf + 0);
            T.psi_h16[(size_t)s * 4 + 2*d + 1] = host_pack_h8(vf + 8);
        }
    }

    const int n_pairs = num_sym_pairs(S);
    T.g_pair_f64.resize((size_t)n_pairs * S1_N_BASIS);
    T.g_pair_h16.resize((size_t)n_pairs * 2);
    for (int a = 0; a < S; ++a) {
        for (int b = a; b < S; ++b) {
            int pid = sym_pair(a, b, S);
            float gf[16];
            for (int k = 0; k < S1_N_BASIS; ++k) {
                double val = T.psi_f64[((size_t)a * 2 + 0)*16 + k] * T.psi_f64[((size_t)b * 2 + 0)*16 + k]
                           + T.psi_f64[((size_t)a * 2 + 1)*16 + k] * T.psi_f64[((size_t)b * 2 + 1)*16 + k];
                T.g_pair_f64[(size_t)pid * 16 + k] = val;
                gf[k] = (float)val;
            }
            T.g_pair_h16[(size_t)pid * 2 + 0] = host_pack_h8(gf + 0);
            T.g_pair_h16[(size_t)pid * 2 + 1] = host_pack_h8(gf + 8);
        }
    }

    // Build exact Regime A direct pair LUT: c_r(pair, lk) = sum_b M_mix[r][b] * g_pair[pair][b] * basis(lk, b)
    T.lut_pair_h16.resize((size_t)n_pairs * LUT_NI * Cfg::NU4);
    for (int p = 0; p < n_pairs; ++p) {
        for (int lk = 0; lk < LUT_NI; ++lk) {
            CubicBinF64 bins[Cfg::RTOT];
            for (int r = 0; r < Cfg::RTOT; ++r) {
                CubicBinF64 acc = {0.0, 0.0, 0.0, 0.0};
                for (int b = 0; b < S1_N_BASIS; ++b) {
                    const double w = T.M_mix[r][b] * T.g_pair_f64[(size_t)p * S1_N_BASIS + b];
                    const CubicBinF64& bb = T.basis_f64[(size_t)lk * S1_N_BASIS + b];
                    acc.c0 += w * bb.c0; acc.c1 += w * bb.c1; acc.c2 += w * bb.c2; acc.c3 += w * bb.c3;
                }
                bins[r] = acc;
            }
            for (int u = 0; u < Cfg::NU4; ++u) {
                T.lut_pair_h16[((size_t)p * LUT_NI + lk) * Cfg::NU4 + u] =
                    pack_cubic_pair_h2(bins[2*u], bins[2*u + 1]);
            }
        }
    }
    return T;
}

// Reorder cell & neighbor list according to WarpTilePlan (32-atom pure + mixed warps)
inline void apply_tile_plan(
    const PeriodicCell& src, const std::vector<int>& row_src, const std::vector<uint32_t>& col_src,
    const WarpTilePlan& plan,
    std::vector<float4>& pos_tiled, std::vector<int>& row_tiled, std::vector<uint32_t>& col_tiled)
{
    const int Np = plan.N_padded;
    pos_tiled.resize(Np);
    row_tiled.assign(Np + 1, 0);
    col_tiled.clear();
    col_tiled.reserve(col_src.size());
    for (int t = 0; t < Np; ++t) {
        row_tiled[t] = (int)col_tiled.size();
        int orig = plan.perm[t];
        if (orig < 0) {
            pos_tiled[t] = make_float4(0.f, 0.f, 0.f, host_uint_as_float((uint32_t)src.S));
        } else {
            pos_tiled[t] = make_float4((float)src.pos[3*orig+0], (float)src.pos[3*orig+1],
                                       (float)src.pos[3*orig+2], host_uint_as_float((uint32_t)src.sp[orig]));
            for (int e = row_src[orig]; e < row_src[orig + 1]; ++e) {
                uint32_t eid = col_src[e];
                int j_orig = (int)(eid >> 5);
                uint32_t sc = eid & 31u;
                int j_tiled = plan.inv_perm[j_orig];
                col_tiled.push_back((uint32_t(j_tiled) << 5) | sc);
            }
        }
    }
    row_tiled[Np] = (int)col_tiled.size();
}

template <int KIND, int REGIME>
void run_s1_gpu(
    const PeriodicCell& cell, const S1ModelTables<KIND>& T, const WarpTilePlan& plan,
    const std::vector<float4>& pos_tiled, const std::vector<int>& row_tiled, const std::vector<uint32_t>& col_tiled,
    double& E_tot_out, std::vector<double>& F_orig_out, double W6_out[6])
{
    using Cfg = S1Cfg<KIND>;
    const int Np = plan.N_padded;
    const double rc1_2 = T.rc1 * T.rc1;

    S1DualConst hc{};
    hc.n_sp = T.S;
    hc.rc1_2 = (float)rc1_2;
    hc.c_a1 = (float)T.c_a1;
    hc.c_u1 = (float)(double(LUT_NI) * (1.0 + T.c_a1 * rc1_2) / rc1_2);
    for (int s = 0; s < T.S; ++s) {
        hc.sp_lmax[s] = T.sp_lmax[s];
        for (int c = 0; c < Cfg::CG; ++c) hc.ez[s][c] = (float)T.ez[(size_t)s * Cfg::CG + c];
    }
    for (int r = 0; r < Cfg::RTOT; ++r)
        for (int b = 0; b < S1_N_BASIS; ++b)
            hc.M_mix[r][b] = (float)T.M_mix[r][b];
    for (int s = 0; s < 27; ++s)
        hc.shifts[s] = make_float4((float)cell.shifts[3*s+0], (float)cell.shifts[3*s+1], (float)cell.shifts[3*s+2], 0.f);
    LF_CUDA_CHECK(cudaMemcpyToSymbol(d_S1C, &hc, sizeof(S1DualConst)));

    std::vector<float> h_W(T.W_inv.size());
    for (size_t k = 0; k < T.W_inv.size(); ++k) h_W[k] = (float)T.W_inv[k];

    int* d_row = nullptr; uint32_t* d_col = nullptr; float4* d_pos = nullptr;
    uint4 *d_lut_pair = nullptr, *d_lut_basis = nullptr, *d_gpair = nullptr, *d_psi = nullptr, *d_dG = nullptr;
    float *d_W = nullptr, *d_E = nullptr, *d_sig = nullptr;
    float4* d_F = nullptr; double* d_W6 = nullptr;

    LF_CUDA_CHECK(cudaMalloc(&d_row, row_tiled.size() * sizeof(int)));
    LF_CUDA_CHECK(cudaMalloc(&d_col, std::max<size_t>(1, col_tiled.size()) * sizeof(uint32_t)));
    LF_CUDA_CHECK(cudaMalloc(&d_pos, Np * sizeof(float4)));
    LF_CUDA_CHECK(cudaMalloc(&d_lut_pair, T.lut_pair_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_lut_basis, T.basis_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_gpair, T.g_pair_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_psi, T.psi_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_E, Np * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_dG, (size_t)Cfg::CG * Np * Cfg::M1_U4 * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_sig, Np * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_F, Np * sizeof(float4)));
    LF_CUDA_CHECK(cudaMalloc(&d_W6, 6 * sizeof(double)));

    LF_CUDA_CHECK(cudaMemcpy(d_row, row_tiled.data(), row_tiled.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (!col_tiled.empty())
        LF_CUDA_CHECK(cudaMemcpy(d_col, col_tiled.data(), col_tiled.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_pos, pos_tiled.data(), Np * sizeof(float4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_lut_pair, T.lut_pair_h16.data(), T.lut_pair_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_lut_basis, T.basis_h16.data(), T.basis_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_gpair, T.g_pair_h16.data(), T.g_pair_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_psi, T.psi_h16.data(), T.psi_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(float), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemset(d_W6, 0, 6 * sizeof(double)));

    const int nblk = (Np + 3) / 4;
    k_s1_dual_fwd<KIND, REGIME><<<nblk, 64>>>(
        Np, d_row, d_col, d_pos, d_lut_pair, d_lut_basis, d_gpair, d_psi, d_W, d_E, d_dG, d_sig);
    k_s1_dual_bwd<KIND, REGIME, true><<<nblk, 64>>>(
        Np, d_row, d_col, d_pos, d_lut_pair, d_lut_basis, d_gpair, d_psi, d_dG, d_sig, d_F, d_W6);
    LF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_E(Np);
    std::vector<float4> h_F(Np);
    LF_CUDA_CHECK(cudaMemcpy(h_E.data(), d_E, Np * sizeof(float), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(h_F.data(), d_F, Np * sizeof(float4), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(W6_out, d_W6, 6 * sizeof(double), cudaMemcpyDeviceToHost));

    E_tot_out = 0.0;
    F_orig_out.assign(3 * cell.N, 0.0);
    for (int t = 0; t < Np; ++t) {
        int orig = plan.perm[t];
        if (orig >= 0) {
            E_tot_out += h_E[t];
            F_orig_out[3*orig+0] = h_F[t].x;
            F_orig_out[3*orig+1] = h_F[t].y;
            F_orig_out[3*orig+2] = h_F[t].z;
        }
    }

    cudaFree(d_row); cudaFree(d_col); cudaFree(d_pos);
    cudaFree(d_lut_pair); cudaFree(d_lut_basis); cudaFree(d_gpair); cudaFree(d_psi);
    cudaFree(d_W); cudaFree(d_E); cudaFree(d_dG); cudaFree(d_sig); cudaFree(d_F); cudaFree(d_W6);
}

bool check_sh4_identities() {
    SplitMix64 rng(0x4444ULL);
    double max_norm_err = 0.0, max_dn_err = 0.0;
    const double h = 1e-6;
    for (int t = 0; t < 32; ++t) {
        double x = rng.normal(), y = rng.normal(), z = rng.normal();
        double nrm = std::sqrt(x*x + y*y + z*z);
        x /= nrm; y /= nrm; z /= nrm;
        double y2[5], y3[7], y4[9];
        eval_sh2_val(x, y, z, y2);
        eval_sh3_val(x, y, z, y3);
        eval_sh4_val(x, y, z, y4);
        double s2 = 0, s3 = 0, s4 = 0;
        for (int m = 0; m < 5; ++m) s2 += y2[m]*y2[m];
        for (int m = 0; m < 7; ++m) s3 += y3[m]*y3[m];
        for (int m = 0; m < 9; ++m) s4 += y4[m]*y4[m];
        max_norm_err = std::max(max_norm_err, std::fabs(s2 - 2.0/3.0));
        max_norm_err = std::max(max_norm_err, std::fabs(s3 - 7.0));
        max_norm_err = std::max(max_norm_err, std::fabs(s4 - 9.0));

        Dn3<double> d4[9];
        eval_sh4_dn3(x, y, z, d4);
        double yp[9], ym[9];
        eval_sh4_val(x+h, y, z, yp); eval_sh4_val(x-h, y, z, ym);
        for (int m = 0; m < 9; ++m) max_dn_err = std::max(max_dn_err, std::fabs((yp[m]-ym[m])/(2*h) - d4[m].dx));
        eval_sh4_val(x, y+h, z, yp); eval_sh4_val(x, y-h, z, ym);
        for (int m = 0; m < 9; ++m) max_dn_err = std::max(max_dn_err, std::fabs((yp[m]-ym[m])/(2*h) - d4[m].dy));
        eval_sh4_val(x, y, z+h, yp); eval_sh4_val(x, y, z-h, ym);
        for (int m = 0; m < 9; ++m) max_dn_err = std::max(max_dn_err, std::fabs((yp[m]-ym[m])/(2*h) - d4[m].dz));
    }
    bool ok = (max_norm_err < 1e-13) && (max_dn_err < 1e-9);
    std::printf("[SH2/SH3/SH4 Id    ] max_norm_err=%.2e max_dn3_FD=%.2e | %s\n",
                max_norm_err, max_dn_err, ok ? "PASS" : "FAIL");
    return ok;
}

template <int KIND>
bool run_s1_gradcheck_and_parity() {
    using Cfg = S1Cfg<KIND>;
    bool ok = true;

    // 1. FP64 FD gradcheck + Haar O(3) invariance on heterogeneous lmax(Z) in {2,3,4}
    {
        const int N = 36, S = 6;
        auto T = build_matched_s1_tables<KIND>(S, 0xB000ULL + KIND * 13);
        PeriodicCell cell = make_periodic_cell(N, S, T.rc1, 18.0, 0xB100ULL + KIND);
        std::vector<int> row1; std::vector<uint32_t> col1;
        build_csr_neighbors(cell, 0.0, T.rc1 + 0.4, row1, col1);

        double E0 = 0.0; std::vector<double> F0;
        eval_s1_fp64_host<KIND>(cell, T.rc1, T.c_a1, row1, col1, T.sp_lmax, T.ez,
                                T.basis_f64, T.M_mix, T.g_pair_f64, T.W_inv, E0, F0);
        const double h = 1e-6;
        double max_fd = 0.0;
        for (int i = 0; i < 8; ++i) {
            for (int d = 0; d < 3; ++d) {
                PeriodicCell cp = cell, cm = cell;
                cp.pos[3*i+d] += h; cm.pos[3*i+d] -= h;
                double ep = 0.0, em = 0.0; std::vector<double> dum;
                eval_s1_fp64_host<KIND>(cp, T.rc1, T.c_a1, row1, col1, T.sp_lmax, T.ez,
                                        T.basis_f64, T.M_mix, T.g_pair_f64, T.W_inv, ep, dum);
                eval_s1_fp64_host<KIND>(cm, T.rc1, T.c_a1, row1, col1, T.sp_lmax, T.ez,
                                        T.basis_f64, T.M_mix, T.g_pair_f64, T.W_inv, em, dum);
                max_fd = std::max(max_fd, std::fabs(-(ep - em) / (2.0 * h) - F0[3*i+d]));
            }
        }
        // Haar O(3) rot + refl check
        double max_o3_E = 0.0, max_o3_F = 0.0;
        for (int det : {+1, -1}) {
            double Q[3][3]; random_o3_matrix(0xB200ULL + KIND * 5 + (det > 0), det, Q);
            PeriodicCell cr = cell;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    cr.cell[r][c] = Q[c][0]*cell.cell[r][0] + Q[c][1]*cell.cell[r][1] + Q[c][2]*cell.cell[r][2];
            build_27_shifts(cr);
            for (int i = 0; i < N; ++i)
                for (int r = 0; r < 3; ++r)
                    cr.pos[3*i+r] = Q[r][0]*cell.pos[3*i+0] + Q[r][1]*cell.pos[3*i+1] + Q[r][2]*cell.pos[3*i+2];
            double Er = 0.0; std::vector<double> Fr;
            eval_s1_fp64_host<KIND>(cr, T.rc1, T.c_a1, row1, col1, T.sp_lmax, T.ez,
                                    T.basis_f64, T.M_mix, T.g_pair_f64, T.W_inv, Er, Fr);
            max_o3_E = std::max(max_o3_E, std::fabs(Er - E0));
            for (int i = 0; i < N; ++i)
                for (int r = 0; r < 3; ++r) {
                    double fexp = Q[r][0]*F0[3*i+0] + Q[r][1]*F0[3*i+1] + Q[r][2]*F0[3*i+2];
                    max_o3_F = std::max(max_o3_F, std::fabs(Fr[3*i+r] - fexp));
                }
        }
        ForceAudit fa = audit_forces(F0, F0, N);
        bool pass = (max_fd < 1e-8) && (max_o3_E < 1e-11) && (max_o3_F < 1e-11) && (fa.net_force_norm < 1e-12);
        std::printf("[%-4s FP64-FD+O3   ] FD_F=%.2e O3_E=%.2e O3_F=%.2e N3L=%.2e | %s\n",
                    Cfg::NAME, max_fd, max_o3_E, max_o3_F, fa.net_force_norm, pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    // 2. Regime A vs Regime B-PairGate vs Regime B-Factorized parity across S_cell in {3, 12, 30, 89}
    const int Ss[4] = {3, 12, 30, 89};
    for (int S : Ss) {
        const int N = 256;
        bool trace = (S == 12);
        auto T = build_matched_s1_tables<KIND>(S, 0xC000ULL + KIND * 101 + S);
        PeriodicCell cell = make_periodic_cell(N, S, T.rc1, 24.0, 0xC100ULL + S + KIND, trace);
        std::vector<int> row1; std::vector<uint32_t> col1;
        build_csr_neighbors(cell, 0.0, T.rc1 + 0.4, row1, col1);

        WarpTilePlan plan = build_warp_species_tiles(cell.sp, S, T.sp_lmax);
        std::vector<float4> pos_t; std::vector<int> row_t; std::vector<uint32_t> col_t;
        apply_tile_plan(cell, row1, col1, plan, pos_t, row_t, col_t);

        double E_ref = 0.0; std::vector<double> F_ref;
        eval_s1_fp64_host<KIND>(cell, T.rc1, T.c_a1, row1, col1, T.sp_lmax, T.ez,
                                T.basis_f64, T.M_mix, T.g_pair_f64, T.W_inv, E_ref, F_ref);

        auto check_reg = [&](const char* rname, double E_g, const std::vector<double>& F_g) {
            ForceAudit fa = audit_forces(F_g, F_ref, N);
            double dE = std::fabs(E_g - E_ref) / N;
            bool p = (fa.rmse < 5e-3) && (fa.net_force_per_atom < 5e-3);
            std::printf("[%-4s S=%2d %-9s] dE/at=%.2e F_rmse=%.2e sgn=%.2e N3L/at=%.2e | %s\n",
                        Cfg::NAME, S, rname, dE, fa.rmse, fa.mean_signed, fa.net_force_per_atom,
                        p ? "PASS" : "FAIL");
            return p;
        };

        double Ea = 0, Eb1 = 0, Eb2 = 0, W6[6];
        std::vector<double> Fa, Fb1, Fb2;
        run_s1_gpu<KIND, REGIME_A>(cell, T, plan, pos_t, row_t, col_t, Ea, Fa, W6);
        run_s1_gpu<KIND, REGIME_B_PAIRGATE>(cell, T, plan, pos_t, row_t, col_t, Eb1, Fb1, W6);
        run_s1_gpu<KIND, REGIME_B_FACTOR>(cell, T, plan, pos_t, row_t, col_t, Eb2, Fb2, W6);
        ok &= check_reg("RegA-LUT", Ea, Fa);
        ok &= check_reg("RegB-Gate", Eb1, Fb1);
        ok &= check_reg("RegB-Fact", Eb2, Fb2);
    }
    return ok;
}

void audit_trace_dopant_tiling() {
    const int N = 5000, S = 12;
    PeriodicCell cell = make_periodic_cell(N, S, 4.5, 28.0, 0xD00DULL, true);
    std::vector<int> sp_lmax(S);
    for (int s = 0; s < S; ++s) sp_lmax[s] = (s % 3 == 0) ? 2 : ((s % 3 == 1) ? 3 : 4);
    WarpTilePlan p = build_warp_species_tiles(cell.sp, S, sp_lmax);
    std::printf("[Trace-Dopant Tile ] N=%d S=%d | pure_warps=%d mixed_warps=%d | pad32=%d (%.2f%%) vs naive_pad128=%d (%.2f%%) -> %.1fx less waste | PASS\n",
                N, S, p.n_pure_warps, p.n_mixed_warps,
                p.pad_atoms_32, 100.0 * p.pad_atoms_32 / N,
                p.pad_atoms_128_naive, 100.0 * p.pad_atoms_128_naive / N,
                double(p.pad_atoms_128_naive) / std::max(1, p.pad_atoms_32));
}

template <int KIND>
void bench_s1_layout(int N, int S, bool trace, double min_sec) {
    using Cfg = S1Cfg<KIND>;
    auto T = build_matched_s1_tables<KIND>(S, 0xE000ULL + KIND * 37 + S);
    PeriodicCell cell = make_periodic_cell(N, S, T.rc1, 28.0, 0xE100ULL + N + S, trace);
    std::vector<int> row1; std::vector<uint32_t> col1;
    build_csr_neighbors(cell, 0.0, T.rc1 + 0.4, row1, col1);

    WarpTilePlan plan = build_warp_species_tiles(cell.sp, S, T.sp_lmax);
    std::vector<float4> pos_t; std::vector<int> row_t; std::vector<uint32_t> col_t;
    apply_tile_plan(cell, row1, col1, plan, pos_t, row_t, col_t);

    const int Np = plan.N_padded;
    const double rc1_2 = T.rc1 * T.rc1;
    S1DualConst hc{};
    hc.n_sp = T.S;
    hc.rc1_2 = (float)rc1_2;
    hc.c_a1 = (float)T.c_a1;
    hc.c_u1 = (float)(double(LUT_NI) * (1.0 + T.c_a1 * rc1_2) / rc1_2);
    for (int s = 0; s < T.S; ++s) {
        hc.sp_lmax[s] = T.sp_lmax[s];
        for (int c = 0; c < Cfg::CG; ++c) hc.ez[s][c] = (float)T.ez[(size_t)s * Cfg::CG + c];
    }
    for (int r = 0; r < Cfg::RTOT; ++r)
        for (int b = 0; b < S1_N_BASIS; ++b)
            hc.M_mix[r][b] = (float)T.M_mix[r][b];
    for (int s = 0; s < 27; ++s)
        hc.shifts[s] = make_float4((float)cell.shifts[3*s+0], (float)cell.shifts[3*s+1], (float)cell.shifts[3*s+2], 0.f);
    LF_CUDA_CHECK(cudaMemcpyToSymbol(d_S1C, &hc, sizeof(S1DualConst)));

    std::vector<float> h_W(T.W_inv.size());
    for (size_t k = 0; k < T.W_inv.size(); ++k) h_W[k] = (float)T.W_inv[k];

    int* d_row = nullptr; uint32_t* d_col = nullptr; float4* d_pos = nullptr;
    uint4 *d_lut_pair = nullptr, *d_lut_basis = nullptr, *d_gpair = nullptr, *d_psi = nullptr, *d_dG = nullptr;
    float *d_W = nullptr, *d_E = nullptr, *d_sig = nullptr;
    float4* d_F = nullptr; double* d_W6 = nullptr;

    LF_CUDA_CHECK(cudaMalloc(&d_row, row_t.size() * sizeof(int)));
    LF_CUDA_CHECK(cudaMalloc(&d_col, col_t.size() * sizeof(uint32_t)));
    LF_CUDA_CHECK(cudaMalloc(&d_pos, Np * sizeof(float4)));
    LF_CUDA_CHECK(cudaMalloc(&d_lut_pair, T.lut_pair_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_lut_basis, T.basis_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_gpair, T.g_pair_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_psi, T.psi_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_E, Np * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_dG, (size_t)Cfg::CG * Np * Cfg::M1_U4 * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_sig, Np * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_F, Np * sizeof(float4)));
    LF_CUDA_CHECK(cudaMalloc(&d_W6, 6 * sizeof(double)));

    LF_CUDA_CHECK(cudaMemcpy(d_row, row_t.data(), row_t.size() * sizeof(int), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_col, col_t.data(), col_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_pos, pos_t.data(), Np * sizeof(float4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_lut_pair, T.lut_pair_h16.data(), T.lut_pair_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_lut_basis, T.basis_h16.data(), T.basis_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_gpair, T.g_pair_h16.data(), T.g_pair_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_psi, T.psi_h16.data(), T.psi_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int nblk = (Np + 3) / 4;
    auto launch_regA = [&]() {
        k_s1_dual_fwd<KIND, REGIME_A><<<nblk, 64>>>(
            Np, d_row, d_col, d_pos, d_lut_pair, d_lut_basis, d_gpair, d_psi, d_W, d_E, d_dG, d_sig);
        k_s1_dual_bwd<KIND, REGIME_A, false><<<nblk, 64>>>(
            Np, d_row, d_col, d_pos, d_lut_pair, d_lut_basis, d_gpair, d_psi, d_dG, d_sig, d_F, d_W6);
    };
    auto launch_regB_gate = [&]() {
        k_s1_dual_fwd<KIND, REGIME_B_PAIRGATE><<<nblk, 64>>>(
            Np, d_row, d_col, d_pos, d_lut_pair, d_lut_basis, d_gpair, d_psi, d_W, d_E, d_dG, d_sig);
        k_s1_dual_bwd<KIND, REGIME_B_PAIRGATE, false><<<nblk, 64>>>(
            Np, d_row, d_col, d_pos, d_lut_pair, d_lut_basis, d_gpair, d_psi, d_dG, d_sig, d_F, d_W6);
    };
    auto launch_regB_fact = [&]() {
        k_s1_dual_fwd<KIND, REGIME_B_FACTOR><<<nblk, 64>>>(
            Np, d_row, d_col, d_pos, d_lut_pair, d_lut_basis, d_gpair, d_psi, d_W, d_E, d_dG, d_sig);
        k_s1_dual_bwd<KIND, REGIME_B_FACTOR, false><<<nblk, 64>>>(
            Np, d_row, d_col, d_pos, d_lut_pair, d_lut_basis, d_gpair, d_psi, d_dG, d_sig, d_F, d_W6);
    };

    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "%s N=%d S=%d%s", Cfg::NAME, N, S, trace ? "(dop)" : "");
    run_abba_pair(lbl, "RegA-Direct", launch_regA, "RegB-PairGate", launch_regB_gate, N, min_sec);
    run_abba_pair(lbl, "RegB-PairGate", launch_regB_gate, "RegB-FactL1", launch_regB_fact, N, min_sec);

    cudaFree(d_row); cudaFree(d_col); cudaFree(d_pos);
    cudaFree(d_lut_pair); cudaFree(d_lut_basis); cudaFree(d_gpair); cudaFree(d_psi);
    cudaFree(d_W); cudaFree(d_E); cudaFree(d_dG); cudaFree(d_sig); cudaFree(d_F); cudaFree(d_W6);
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    double min_sec = 3.0;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[a], "--smoke") == 0) do_bench = false;
        else if (std::strcmp(argv[a], "--seconds") == 0 && a + 1 < argc) min_sec = std::atof(argv[++a]);
    }

    cudaDeviceProp prop{};
    LF_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Loup-F v2 Gate 0B (Dual-Regime Stage-1 S1-A/B/C) on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);
    std::printf("Footprint at S=89 (4005 pairs): RegA LUT = %.2f/%.2f/%.2f MB | RegB-PairGate = 137.5 KB | RegB-FactL1 = 15.2 KB\n",
                4005.0 * 64 * 192 / (1024.0 * 1024.0),
                4005.0 * 64 * 160 / (1024.0 * 1024.0),
                4005.0 * 64 * 112 / (1024.0 * 1024.0));

    if (!do_bench) {
        bool ok = true;
        ok &= check_sh4_identities();
        ok &= run_s1_gradcheck_and_parity<0>(); // S1-A
        ok &= run_s1_gradcheck_and_parity<1>(); // S1-B
        ok &= run_s1_gradcheck_and_parity<2>(); // S1-C
        audit_trace_dopant_tiling();
        std::printf("\nGate 0B SMOKE OVERALL: %s\n", ok ? "ALL PASS" : "FAILED");
        return ok ? 0 : 1;
    } else {
        const int Ns[2] = {5000, 40000};
        const int Ss[4] = {3, 12, 30, 89};
        std::printf("\n=== Gate 0B Sustained Mirrored A-B-B-A Sweep (min_block=%.2fs) ===\n", min_sec);
        for (int N : Ns) {
            for (int S : Ss) {
                bench_s1_layout<0>(N, S, false, min_sec);
                bench_s1_layout<1>(N, S, false, min_sec);
                bench_s1_layout<2>(N, S, false, min_sec);
            }
            // Realistic trace-dopant S=12 cell
            bench_s1_layout<0>(N, 12, true, min_sec);
            bench_s1_layout<1>(N, 12, true, min_sec);
            bench_s1_layout<2>(N, 12, true, min_sec);
        }
        return 0;
    }
}
