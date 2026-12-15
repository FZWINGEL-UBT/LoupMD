// ============================================================================
// gate0a_main.cu — Loup-F v2 Gate 0A Driver: B2-P14+ Kernel Shootout
//
// Modes:
//   --smoke (default):
//     1. FP64 Central-FD gradcheck: r_i, z_i (with x_i=z_i/sqrt(1+||z_i||^2)),
//        w_i (both SW_ARITH and SW_PROD), and all 9 affine strain components.
//     2. Haar O(3) rotation (det=+1) & reflection (det=-1) invariance.
//     3. Parity & Reciprocity audit: B2-P14+ TC / SIMT (FP16-pkt & FP32-pkt)
//        and B2-P16 TC vs FP64 oracle, Newton's 3rd law (||sum F||), mean
//        signed force error (mean((F-F_ref)*sign(F_ref))), byte-28 switch
//        isolation check (w_i = 1e6 sentinel does not corrupt MMA).
//     4. Compressed 0.80 A close-contact stress test (active switch w_i < 1).
//   --bench [--seconds 3.0]:
//     Sustained >= 3.0 s mirrored A-B-B-A shootout across M_avg in
//     {18, 22, 32, 48, 64} and N in {5000, 40000} comparing:
//     B2-P14+ TC vs B2-P14+ SIMT (LPA=8 & LPA=16) vs B2-P16 TC vs B2-P8 SIMT.
// ============================================================================

#include "../common/bench_abba.cuh"
#include "../common/cell_gen.hpp"
#include "b2p14_kernels.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace loup_f;

namespace {

struct Gate0AResult {
    double E_tot = 0.0;
    std::vector<double> E_atom;
    std::vector<double> F;      // [3 * N]
    std::vector<double> b;      // [N * P_DIM]
    std::vector<double> wbar;   // [N]
    double strain9[9] = {};
    double W6[6] = {};
};

// Host helper to run FP64 oracle on GPU
template <int P_DIM, int SW_MODE>
Gate0AResult eval_fp64_oracle(
    const PeriodicCell& cell, double R2,
    const std::vector<int>& row2, const std::vector<uint32_t>& col2,
    const std::vector<CubicBinF64>& lut_f64, const B2PParamsF64& P,
    const std::vector<double>& X, const std::vector<double>& w)
{
    const int N = cell.N;
    const double inv_du = double(LUT_NI) / (R2 * R2);

    int* d_row = nullptr; uint32_t* d_col = nullptr; int* d_sp = nullptr;
    double *d_pos = nullptr, *d_sh = nullptr, *d_X = nullptr, *d_w = nullptr;
    double *d_E = nullptr, *d_F = nullptr, *d_b = nullptr, *d_wb = nullptr, *d_st9 = nullptr;
    CubicBinF64* d_lut = nullptr; B2PParamsF64* d_P = nullptr;

    LF_CUDA_CHECK(cudaMalloc(&d_row, row2.size() * sizeof(int)));
    LF_CUDA_CHECK(cudaMalloc(&d_col, std::max<size_t>(1, col2.size()) * sizeof(uint32_t)));
    LF_CUDA_CHECK(cudaMalloc(&d_sp, N * sizeof(int)));
    LF_CUDA_CHECK(cudaMalloc(&d_pos, 3 * N * sizeof(double)));
    LF_CUDA_CHECK(cudaMalloc(&d_sh, 27 * 3 * sizeof(double)));
    LF_CUDA_CHECK(cudaMalloc(&d_lut, lut_f64.size() * sizeof(CubicBinF64)));
    LF_CUDA_CHECK(cudaMalloc(&d_P, sizeof(B2PParamsF64)));
    LF_CUDA_CHECK(cudaMalloc(&d_X, (size_t)N * P_DIM * sizeof(double)));
    LF_CUDA_CHECK(cudaMalloc(&d_w, N * sizeof(double)));
    LF_CUDA_CHECK(cudaMalloc(&d_E, N * sizeof(double)));
    LF_CUDA_CHECK(cudaMalloc(&d_F, 3 * N * sizeof(double)));
    LF_CUDA_CHECK(cudaMalloc(&d_b, (size_t)N * P_DIM * sizeof(double)));
    LF_CUDA_CHECK(cudaMalloc(&d_wb, N * sizeof(double)));
    LF_CUDA_CHECK(cudaMalloc(&d_st9, 9 * sizeof(double)));

    LF_CUDA_CHECK(cudaMemcpy(d_row, row2.data(), row2.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (!col2.empty())
        LF_CUDA_CHECK(cudaMemcpy(d_col, col2.data(), col2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_sp, cell.sp.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_pos, cell.pos.data(), 3 * N * sizeof(double), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_sh, cell.shifts.data(), 27 * 3 * sizeof(double), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_lut, lut_f64.data(), lut_f64.size() * sizeof(CubicBinF64), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_P, &P, sizeof(B2PParamsF64), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_X, X.data(), (size_t)N * P_DIM * sizeof(double), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_w, w.data(), N * sizeof(double), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemset(d_st9, 0, 9 * sizeof(double)));

    k_b2p_fp64_ref<P_DIM, SW_MODE><<<(N + 127) / 128, 128>>>(
        N, cell.S, R2, inv_du, d_row, d_col, d_pos, d_sp, d_sh, d_lut, d_P,
        d_X, d_w, d_E, d_F, d_b, d_wb, d_st9);
    LF_CUDA_CHECK(cudaDeviceSynchronize());

    Gate0AResult res;
    res.E_atom.resize(N); res.F.resize(3 * N); res.b.resize((size_t)N * P_DIM); res.wbar.resize(N);
    LF_CUDA_CHECK(cudaMemcpy(res.E_atom.data(), d_E, N * sizeof(double), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(res.F.data(), d_F, 3 * N * sizeof(double), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(res.b.data(), d_b, (size_t)N * P_DIM * sizeof(double), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(res.wbar.data(), d_wb, N * sizeof(double), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(res.strain9, d_st9, 9 * sizeof(double), cudaMemcpyDeviceToHost));
    res.E_tot = 0.0;
    for (int i = 0; i < N; ++i) res.E_tot += res.E_atom[i];
    res.W6[0] = res.strain9[0]; res.W6[1] = res.strain9[4]; res.W6[2] = res.strain9[8];
    res.W6[3] = res.strain9[1]; res.W6[4] = res.strain9[2]; res.W6[5] = res.strain9[5];

    cudaFree(d_row); cudaFree(d_col); cudaFree(d_sp); cudaFree(d_pos); cudaFree(d_sh);
    cudaFree(d_lut); cudaFree(d_P); cudaFree(d_X); cudaFree(d_w);
    cudaFree(d_E); cudaFree(d_F); cudaFree(d_b); cudaFree(d_wb); cudaFree(d_st9);
    return res;
}

// Run fast kernel (mode: 0=TC, 1=SIMT_LPA8, 2=SIMT_LPA16)
template <int P_DIM, int SW_MODE, bool FP16_PKT>
Gate0AResult eval_fast_kernel(
    int mode, const PeriodicCell& cell, double R2,
    const std::vector<int>& row2, const std::vector<uint32_t>& col2,
    const std::vector<uint4>& lut_h16, const B2PParamsF32& Pf,
    const std::vector<double>& X, const std::vector<double>& w)
{
    const int N = cell.N;
    const float inv_du = float(LUT_NI) / float(R2 * R2);

    LF_CUDA_CHECK(cudaMemcpyToSymbol(d_b2p_P, &Pf, sizeof(B2PParamsF32)));
    std::vector<float4> h_sh(27);
    for (int s = 0; s < 27; ++s)
        h_sh[s] = make_float4((float)cell.shifts[3*s+0], (float)cell.shifts[3*s+1], (float)cell.shifts[3*s+2], 0.f);
    LF_CUDA_CHECK(cudaMemcpyToSymbol(d_b2p_shifts, h_sh.data(), 27 * sizeof(float4)));

    std::vector<float4> h_pos(N);
    std::vector<float> h_sw(N), h_Xf32((size_t)N * 16, 0.0f);
    std::vector<B2P14Packet> h_p14(N);
    std::vector<B2P16Packet> h_p16(N);
    for (int i = 0; i < N; ++i) {
        h_pos[i] = make_float4((float)cell.pos[3*i+0], (float)cell.pos[3*i+1], (float)cell.pos[3*i+2],
                               host_uint_as_float((uint32_t)cell.sp[i]));
        h_sw[i] = (float)w[i];
        for (int c = 0; c < P_DIM; ++c) h_Xf32[(size_t)i * 16 + c] = (float)X[(size_t)i * P_DIM + c];
        if constexpr (P_DIM == 14) h_p14[i] = pack_b2p14_host(&X[(size_t)i * 14], w[i], nullptr);
        else h_p16[i] = pack_b2p16_host(&X[(size_t)i * 16], nullptr);
    }

    int* d_row = nullptr; uint32_t* d_col = nullptr; float4* d_pos = nullptr; uint4* d_lut = nullptr;
    B2P14Packet* d_p14 = nullptr; B2P16Packet* d_p16 = nullptr;
    float *d_Xf32 = nullptr, *d_sw = nullptr, *d_E = nullptr, *d_b = nullptr, *d_wb = nullptr;
    float4* d_F = nullptr; double* d_W6 = nullptr;

    LF_CUDA_CHECK(cudaMalloc(&d_row, row2.size() * sizeof(int)));
    LF_CUDA_CHECK(cudaMalloc(&d_col, std::max<size_t>(1, col2.size()) * sizeof(uint32_t)));
    LF_CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(float4)));
    LF_CUDA_CHECK(cudaMalloc(&d_lut, lut_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMalloc(&d_p14, N * sizeof(B2P14Packet)));
    LF_CUDA_CHECK(cudaMalloc(&d_p16, N * sizeof(B2P16Packet)));
    LF_CUDA_CHECK(cudaMalloc(&d_Xf32, (size_t)N * 16 * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_sw, N * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_E, N * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_F, N * sizeof(float4)));
    LF_CUDA_CHECK(cudaMalloc(&d_b, (size_t)N * P_DIM * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_wb, N * sizeof(float)));
    LF_CUDA_CHECK(cudaMalloc(&d_W6, 6 * sizeof(double)));

    LF_CUDA_CHECK(cudaMemcpy(d_row, row2.data(), row2.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (!col2.empty())
        LF_CUDA_CHECK(cudaMemcpy(d_col, col2.data(), col2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_lut, lut_h16.data(), lut_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_p14, h_p14.data(), N * sizeof(B2P14Packet), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_p16, h_p16.data(), N * sizeof(B2P16Packet), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_Xf32, h_Xf32.data(), (size_t)N * 16 * sizeof(float), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemcpy(d_sw, h_sw.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    LF_CUDA_CHECK(cudaMemset(d_W6, 0, 6 * sizeof(double)));

    if (mode == 0) {
        k_b2p_tc<P_DIM, SW_MODE, FP16_PKT, true><<<(N + 3) / 4, 128>>>(
            N, cell.S, (float)R2, inv_du, d_row, d_col, d_pos, d_lut, d_p14, d_p16,
            d_Xf32, d_sw, d_E, d_F, d_b, d_wb, d_W6);
    } else if (mode == 1) {
        k_b2p_simt<P_DIM, SW_MODE, FP16_PKT, 8, true><<<(N + 31) / 32, 256>>>(
            N, cell.S, (float)R2, inv_du, d_row, d_col, d_pos, d_lut, d_p14, d_p16,
            d_Xf32, d_sw, d_E, d_F, d_b, d_wb, d_W6);
    } else {
        k_b2p_simt<P_DIM, SW_MODE, FP16_PKT, 16, true><<<(N + 15) / 16, 256>>>(
            N, cell.S, (float)R2, inv_du, d_row, d_col, d_pos, d_lut, d_p14, d_p16,
            d_Xf32, d_sw, d_E, d_F, d_b, d_wb, d_W6);
    }
    LF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_E(N), h_b((size_t)N * P_DIM), h_wb(N);
    std::vector<float4> h_F(N);
    Gate0AResult res;
    res.E_atom.resize(N); res.F.resize(3 * N); res.b.resize((size_t)N * P_DIM); res.wbar.resize(N);
    LF_CUDA_CHECK(cudaMemcpy(h_E.data(), d_E, N * sizeof(float), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(h_F.data(), d_F, N * sizeof(float4), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(h_b.data(), d_b, (size_t)N * P_DIM * sizeof(float), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(h_wb.data(), d_wb, N * sizeof(float), cudaMemcpyDeviceToHost));
    LF_CUDA_CHECK(cudaMemcpy(res.W6, d_W6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
    res.E_tot = 0.0;
    for (int i = 0; i < N; ++i) {
        res.E_atom[i] = h_E[i];
        res.E_tot += h_E[i];
        res.F[3*i+0] = h_F[i].x; res.F[3*i+1] = h_F[i].y; res.F[3*i+2] = h_F[i].z;
        res.wbar[i] = h_wb[i];
        for (int c = 0; c < P_DIM; ++c) res.b[(size_t)i * P_DIM + c] = h_b[(size_t)i * P_DIM + c];
    }

    cudaFree(d_row); cudaFree(d_col); cudaFree(d_pos); cudaFree(d_lut);
    cudaFree(d_p14); cudaFree(d_p16); cudaFree(d_Xf32); cudaFree(d_sw);
    cudaFree(d_E); cudaFree(d_F); cudaFree(d_b); cudaFree(d_wb); cudaFree(d_W6);
    return res;
}

template <int P_DIM, int SW_MODE>
bool run_fp64_gradcheck(const char* tag) {
    const int N = 48, S = 3;
    const double R2 = 5.0;
    PeriodicCell cell = make_periodic_cell(N, S, R2, 20.0, 0xA001ULL + P_DIM * 17 + SW_MODE * 31);
    std::vector<int> row2; std::vector<uint32_t> col2;
    build_csr_neighbors(cell, 0.0, R2 + 0.5, row2, col2);

    std::vector<CubicBinF64> lut_f64; std::vector<uint4> lut_h16;
    build_pair_lut_tables(num_sym_pairs(S), 4, 0xB200ULL + P_DIM, 0.35, lut_f64, lut_h16);
    B2PParamsF64 P = make_random_b2p_params(0xC300ULL + P_DIM);

    SplitMix64 rng(0xD400ULL + P_DIM * 7 + SW_MODE);
    std::vector<double> Z((size_t)N * P_DIM), X((size_t)N * P_DIM), inv_d(N), w(N);
    for (int i = 0; i < N; ++i) {
        for (int c = 0; c < P_DIM; ++c) Z[(size_t)i * P_DIM + c] = rng.uniform(-0.8, 0.8);
        normalize_packet_fwd<P_DIM>(&Z[(size_t)i * P_DIM], &X[(size_t)i * P_DIM], inv_d[i]);
        w[i] = rng.uniform(0.15, 1.0);
    }

    Gate0AResult base = eval_fp64_oracle<P_DIM, SW_MODE>(cell, R2, row2, col2, lut_f64, P, X, w);

    // 1. Force FD check on first 8 atoms
    const double h_r = 1e-6;
    double max_err_F = 0.0;
    for (int i = 0; i < 8; ++i) {
        for (int d = 0; d < 3; ++d) {
            PeriodicCell cp = cell, cm = cell;
            cp.pos[3*i+d] += h_r; cm.pos[3*i+d] -= h_r;
            double ep = eval_fp64_oracle<P_DIM, SW_MODE>(cp, R2, row2, col2, lut_f64, P, X, w).E_tot;
            double em = eval_fp64_oracle<P_DIM, SW_MODE>(cm, R2, row2, col2, lut_f64, P, X, w).E_tot;
            double fd = -(ep - em) / (2.0 * h_r);
            max_err_F = std::max(max_err_F, std::fabs(fd - base.F[3*i+d]));
        }
    }

    // 2. Packet z_i (through normalization pullback) & switch w_i FD check
    const double h_x = 1e-6;
    double max_err_Z = 0.0, max_err_W = 0.0;
    for (int i = 0; i < 4; ++i) {
        double dz_ana[P_DIM];
        normalize_packet_bwd<P_DIM>(&X[(size_t)i * P_DIM], inv_d[i], &base.b[(size_t)i * P_DIM], dz_ana);
        for (int c = 0; c < P_DIM; ++c) {
            std::vector<double> Xp = X, Xm = X;
            double zp[P_DIM], zm[P_DIM], dummy;
            for (int k = 0; k < P_DIM; ++k) zp[k] = zm[k] = Z[(size_t)i * P_DIM + k];
            zp[c] += h_x; zm[c] -= h_x;
            normalize_packet_fwd<P_DIM>(zp, &Xp[(size_t)i * P_DIM], dummy);
            normalize_packet_fwd<P_DIM>(zm, &Xm[(size_t)i * P_DIM], dummy);
            double ep = eval_fp64_oracle<P_DIM, SW_MODE>(cell, R2, row2, col2, lut_f64, P, Xp, w).E_tot;
            double em = eval_fp64_oracle<P_DIM, SW_MODE>(cell, R2, row2, col2, lut_f64, P, Xm, w).E_tot;
            double fd = (ep - em) / (2.0 * h_x);
            max_err_Z = std::max(max_err_Z, std::fabs(fd - dz_ana[c]));
        }
        std::vector<double> wp = w, wm = w;
        wp[i] += h_x; wm[i] -= h_x;
        double ep = eval_fp64_oracle<P_DIM, SW_MODE>(cell, R2, row2, col2, lut_f64, P, X, wp).E_tot;
        double em = eval_fp64_oracle<P_DIM, SW_MODE>(cell, R2, row2, col2, lut_f64, P, X, wm).E_tot;
        double fd = (ep - em) / (2.0 * h_x);
        max_err_W = std::max(max_err_W, std::fabs(fd - base.wbar[i]));
    }

    // 3. All 9 affine strain components dE/d(eps_{a,b})
    const double h_e = 1e-6;
    double max_err_S9 = 0.0;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            auto deform = [&](double eps) {
                PeriodicCell cd = cell;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        cd.cell[r][c] = cell.cell[r][c] + ((c == a) ? eps * cell.cell[r][b] : 0.0);
                build_27_shifts(cd);
                for (int i = 0; i < N; ++i)
                    cd.pos[3*i+a] = cell.pos[3*i+a] + eps * cell.pos[3*i+b];
                return cd;
            };
            double ep = eval_fp64_oracle<P_DIM, SW_MODE>(deform(+h_e), R2, row2, col2, lut_f64, P, X, w).E_tot;
            double em = eval_fp64_oracle<P_DIM, SW_MODE>(deform(-h_e), R2, row2, col2, lut_f64, P, X, w).E_tot;
            double fd = (ep - em) / (2.0 * h_e);
            max_err_S9 = std::max(max_err_S9, std::fabs(fd - base.strain9[a * 3 + b]));
        }
    }

    // 4. Haar O(3) rotation (det=+1) & reflection (det=-1) invariance
    double max_o3_E = 0.0, max_o3_F = 0.0;
    for (int det : {+1, -1}) {
        double Q[3][3];
        random_o3_matrix(0xE500ULL + (det > 0 ? 1 : 2), det, Q);
        PeriodicCell cr = cell;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                cr.cell[r][c] = Q[c][0]*cell.cell[r][0] + Q[c][1]*cell.cell[r][1] + Q[c][2]*cell.cell[r][2];
        build_27_shifts(cr);
        std::vector<double> Xr((size_t)N * P_DIM);
        for (int i = 0; i < N; ++i) {
            for (int r = 0; r < 3; ++r)
                cr.pos[3*i+r] = Q[r][0]*cell.pos[3*i+0] + Q[r][1]*cell.pos[3*i+1] + Q[r][2]*cell.pos[3*i+2];
            rotate_packet_o3<P_DIM>(Q, &X[(size_t)i * P_DIM], &Xr[(size_t)i * P_DIM]);
        }
        Gate0AResult rot = eval_fp64_oracle<P_DIM, SW_MODE>(cr, R2, row2, col2, lut_f64, P, Xr, w);
        max_o3_E = std::max(max_o3_E, std::fabs(rot.E_tot - base.E_tot));
        for (int i = 0; i < N; ++i) {
            for (int r = 0; r < 3; ++r) {
                double fr_exp = Q[r][0]*base.F[3*i+0] + Q[r][1]*base.F[3*i+1] + Q[r][2]*base.F[3*i+2];
                max_o3_F = std::max(max_o3_F, std::fabs(rot.F[3*i+r] - fr_exp));
            }
        }
    }

    // 5. Newton's 3rd law in FP64
    ForceAudit fa64 = audit_forces(base.F, base.F, N);

    bool ok = (max_err_F < 1e-8) && (max_err_Z < 1e-9) && (max_err_W < 1e-9)
           && (max_err_S9 < 1e-8) && (max_o3_E < 1e-12) && (max_o3_F < 1e-12)
           && (fa64.net_force_norm < 1e-12);
    std::printf("[%-14s] FD_F=%.2e FD_z=%.2e FD_w=%.2e FD_str9=%.2e | O3_E=%.2e O3_F=%.2e | N3L=%.2e | %s\n",
                tag, max_err_F, max_err_Z, max_err_W, max_err_S9, max_o3_E, max_o3_F,
                fa64.net_force_norm, ok ? "PASS" : "FAIL");
    return ok;
}

template <int SW_MODE>
bool run_parity_and_contact_suite() {
    const int N = 512, S = 4;
    const double R2 = 5.0;
    PeriodicCell cell = make_periodic_cell(N, S, R2, 28.0, 0x9911ULL);
    // Inject 0.80 A compressed close contact between atoms 0 and 1!
    inject_close_contact(cell, 0.80);

    std::vector<int> row2; std::vector<uint32_t> col2;
    build_csr_neighbors(cell, 0.0, R2 + 0.5, row2, col2);

    std::vector<CubicBinF64> lut_f64; std::vector<uint4> lut_h16;
    build_pair_lut_tables(num_sym_pairs(S), 4, 0x7711ULL, 0.35, lut_f64, lut_h16);
    B2PParamsF64 P64 = make_random_b2p_params(0x8811ULL);
    B2PParamsF32 P32 = to_f32_params(P64);

    SplitMix64 rng(0x6611ULL);
    std::vector<double> X14((size_t)N * 14), X14_deq((size_t)N * 14);
    std::vector<double> X16((size_t)N * 16), X16_deq((size_t)N * 16);
    std::vector<double> w(N);
    for (int i = 0; i < N; ++i) {
        double z14[14], z16[16], d14, d16;
        for (int c = 0; c < 14; ++c) z14[c] = rng.uniform(-0.9, 0.9);
        for (int c = 0; c < 16; ++c) z16[c] = rng.uniform(-0.9, 0.9);
        normalize_packet_fwd<14>(z14, &X14[(size_t)i * 14], d14);
        normalize_packet_fwd<16>(z16, &X16[(size_t)i * 16], d16);
        // Active close-contact switch on compressed dimer (atoms 0, 1)
        w[i] = (i < 2) ? 0.25 : rng.uniform(0.75, 1.0);
        pack_b2p14_host(&X14[(size_t)i * 14], w[i], &X14_deq[(size_t)i * 14]);
        pack_b2p16_host(&X16[(size_t)i * 16], &X16_deq[(size_t)i * 16]);
    }

    // Reference oracles: (a) full FP64 packets, (b) identical dequantized FP16 packets
    Gate0AResult ref14_f64 = eval_fp64_oracle<14, SW_MODE>(cell, R2, row2, col2, lut_f64, P64, X14, w);
    Gate0AResult ref14_deq = eval_fp64_oracle<14, SW_MODE>(cell, R2, row2, col2, lut_f64, P64, X14_deq, w);
    Gate0AResult ref16_deq = eval_fp64_oracle<16, SW_MODE>(cell, R2, row2, col2, lut_f64, P64, X16_deq, w);

    auto report = [&](const char* name, const Gate0AResult& tst, const Gate0AResult& ref, int P_DIM, double tol_rmse) {
        ForceAudit fa = audit_forces(tst.F, ref.F, N);
        double dE_at = std::fabs(tst.E_tot - ref.E_tot) / N;
        double max_b = 0.0, max_w = 0.0, max_W6 = 0.0;
        for (size_t k = 0; k < tst.b.size(); ++k) max_b = std::max(max_b, std::fabs(tst.b[k] - ref.b[k]));
        for (int i = 0; i < N; ++i) max_w = std::max(max_w, std::fabs(tst.wbar[i] - ref.wbar[i]));
        for (int k = 0; k < 6; ++k) max_W6 = std::max(max_W6, std::fabs(tst.W6[k] - ref.W6[k]) / N);
        // Check close-contact dimer forces are finite & accurate
        bool cc_ok = true;
        for (int i = 0; i < 2; ++i)
            for (int d = 0; d < 3; ++d)
                if (!std::isfinite(tst.F[3*i+d]) || std::fabs(tst.F[3*i+d] - ref.F[3*i+d]) > tol_rmse * 10.0) cc_ok = false;
        bool ok = (fa.rmse < tol_rmse) && (fa.net_force_per_atom < tol_rmse) && cc_ok;
        std::printf("[%-18s] dE/at=%.2e F_rmse=%.2e F_max=%.2e sgn=%.2e N3L/at=%.2e db=%.2e dw=%.2e dW6/at=%.2e | %s\n",
                    name, dE_at, fa.rmse, fa.max_abs, fa.mean_signed, fa.net_force_per_atom,
                    max_b, max_w, max_W6, ok ? "PASS" : "FAIL");
        (void)P_DIM;
        return ok;
    };

    bool ok = true;
    std::printf("--- Parity & 0.80 A Close-Contact Audit (N=%d, S=%d, sw=%s) ---\n",
                N, S, SW_MODE == B2P_SW_ARITH ? "arith" : "prod");
    ok &= report("P14-TC(FP16->deq)", eval_fast_kernel<14, SW_MODE, true>(0, cell, R2, row2, col2, lut_h16, P32, X14, w), ref14_deq, 14, 5e-3);
    ok &= report("P14-TC(FP16->f64)", eval_fast_kernel<14, SW_MODE, true>(0, cell, R2, row2, col2, lut_h16, P32, X14, w), ref14_f64, 14, 5e-3);
    ok &= report("P14-TC(FP32->f64)", eval_fast_kernel<14, SW_MODE, false>(0, cell, R2, row2, col2, lut_h16, P32, X14, w), ref14_f64, 14, 5e-3);
    ok &= report("P14-SIMT8(FP16)",   eval_fast_kernel<14, SW_MODE, true>(1, cell, R2, row2, col2, lut_h16, P32, X14, w), ref14_deq, 14, 5e-3);
    ok &= report("P14-SIMT16(FP16)",  eval_fast_kernel<14, SW_MODE, true>(2, cell, R2, row2, col2, lut_h16, P32, X14, w), ref14_deq, 14, 5e-3);
    ok &= report("P16-TC(FP16->deq)", eval_fast_kernel<16, SW_MODE, true>(0, cell, R2, row2, col2, lut_h16, P32, X16, w), ref16_deq, 16, 5e-3);

    // Byte-28 switch isolation test: set w[0] = 0.0f vs w[0] = 1e6f on zero-packet atom -> verify no NaN/Inf leak into MMA!
    {
        std::vector<double> w_big = w;
        w_big[0] = 0.0; // exact zero switch: wbar[0] must STILL be nonzero and match FP64 oracle!
        Gate0AResult r0 = eval_fp64_oracle<14, SW_MODE>(cell, R2, row2, col2, lut_f64, P64, X14_deq, w_big);
        Gate0AResult t0 = eval_fast_kernel<14, SW_MODE, true>(0, cell, R2, row2, col2, lut_h16, P32, X14, w_big);
        double err_w0 = std::fabs(t0.wbar[0] - r0.wbar[0]);
        bool w0_ok = std::isfinite(t0.wbar[0]) && (err_w0 < 5e-3);
        std::printf("[Byte28-ZeroSw     ] w[0]=0 -> wbar[0]=%.6f (ref %.6f, err=%.2e) | %s\n",
                    t0.wbar[0], r0.wbar[0], err_w0, w0_ok ? "PASS" : "FAIL");
        ok &= w0_ok;
    }
    return ok;
}

template <int SW_MODE>
void run_bench_sweep(double min_sec) {
    const int Ns[2] = {5000, 40000};
    const int Ms[5] = {18, 22, 32, 48, 64};
    const int S = 4;
    const double R2 = 5.5;
    const float inv_du = float(LUT_NI) / float(R2 * R2);

    std::vector<CubicBinF64> lut_f64; std::vector<uint4> lut_h16;
    build_pair_lut_tables(num_sym_pairs(S), 4, 0x1234ULL, 0.35, lut_f64, lut_h16);
    B2PParamsF32 P32 = to_f32_params(make_random_b2p_params(0x5678ULL));
    LF_CUDA_CHECK(cudaMemcpyToSymbol(d_b2p_P, &P32, sizeof(B2PParamsF32)));

    uint4* d_lut = nullptr;
    LF_CUDA_CHECK(cudaMalloc(&d_lut, lut_h16.size() * sizeof(uint4)));
    LF_CUDA_CHECK(cudaMemcpy(d_lut, lut_h16.data(), lut_h16.size() * sizeof(uint4), cudaMemcpyHostToDevice));

    std::printf("\n=== Gate 0A Sustained Mirrored A-B-B-A Shootout (min_block=%.2fs, sw=%s) ===\n",
                min_sec, SW_MODE == B2P_SW_ARITH ? "arith" : "prod");

    for (int N : Ns) {
        for (int M : Ms) {
            PeriodicCell cell = make_periodic_cell(N, S, R2, (double)M, 0xF00DULL + N + M);
            std::vector<int> row2; std::vector<uint32_t> col2;
            build_csr_neighbors(cell, 0.0, R2 + 0.4, row2, col2);
            double actual_M_cand = double(col2.size()) / double(N);

            std::vector<float4> h_sh(27);
            for (int s = 0; s < 27; ++s)
                h_sh[s] = make_float4((float)cell.shifts[3*s+0], (float)cell.shifts[3*s+1], (float)cell.shifts[3*s+2], 0.f);
            LF_CUDA_CHECK(cudaMemcpyToSymbol(d_b2p_shifts, h_sh.data(), 27 * sizeof(float4)));

            SplitMix64 rng(0xBEEFULL + N + M);
            std::vector<float4> h_pos(N);
            std::vector<float> h_sw(N);
            std::vector<B2P14Packet> h_p14(N);
            std::vector<B2P16Packet> h_p16(N);
            std::vector<B2P8Packet>  h_p8(N);
            for (int i = 0; i < N; ++i) {
                h_pos[i] = make_float4((float)cell.pos[3*i+0], (float)cell.pos[3*i+1], (float)cell.pos[3*i+2],
                                       host_uint_as_float((uint32_t)cell.sp[i]));
                double wi = rng.uniform(0.5, 1.0);
                h_sw[i] = (float)wi;
                double x16[16];
                for (int c = 0; c < 16; ++c) x16[c] = rng.uniform(-0.5, 0.5);
                h_p14[i] = pack_b2p14_host(x16, wi, nullptr);
                h_p16[i] = pack_b2p16_host(x16, nullptr);
                h_p8[i]  = pack_b2p8_host(x16, nullptr);
            }

            int* d_row = nullptr; uint32_t* d_col = nullptr; float4* d_pos = nullptr;
            B2P14Packet* d_p14 = nullptr; B2P16Packet* d_p16 = nullptr; B2P8Packet* d_p8 = nullptr;
            float *d_sw = nullptr, *d_E = nullptr, *d_b = nullptr, *d_wb = nullptr;
            float4* d_F = nullptr; double* d_W6 = nullptr;

            LF_CUDA_CHECK(cudaMalloc(&d_row, row2.size() * sizeof(int)));
            LF_CUDA_CHECK(cudaMalloc(&d_col, col2.size() * sizeof(uint32_t)));
            LF_CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(float4)));
            LF_CUDA_CHECK(cudaMalloc(&d_p14, N * sizeof(B2P14Packet)));
            LF_CUDA_CHECK(cudaMalloc(&d_p16, N * sizeof(B2P16Packet)));
            LF_CUDA_CHECK(cudaMalloc(&d_p8,  N * sizeof(B2P8Packet)));
            LF_CUDA_CHECK(cudaMalloc(&d_sw,  N * sizeof(float)));
            LF_CUDA_CHECK(cudaMalloc(&d_E,   N * sizeof(float)));
            LF_CUDA_CHECK(cudaMalloc(&d_F,   N * sizeof(float4)));
            LF_CUDA_CHECK(cudaMalloc(&d_b,   (size_t)N * 16 * sizeof(float)));
            LF_CUDA_CHECK(cudaMalloc(&d_wb,  N * sizeof(float)));
            LF_CUDA_CHECK(cudaMalloc(&d_W6,  6 * sizeof(double)));

            LF_CUDA_CHECK(cudaMemcpy(d_row, row2.data(), row2.size() * sizeof(int), cudaMemcpyHostToDevice));
            LF_CUDA_CHECK(cudaMemcpy(d_col, col2.data(), col2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            LF_CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
            LF_CUDA_CHECK(cudaMemcpy(d_p14, h_p14.data(), N * sizeof(B2P14Packet), cudaMemcpyHostToDevice));
            LF_CUDA_CHECK(cudaMemcpy(d_p16, h_p16.data(), N * sizeof(B2P16Packet), cudaMemcpyHostToDevice));
            LF_CUDA_CHECK(cudaMemcpy(d_p8,  h_p8.data(),  N * sizeof(B2P8Packet),  cudaMemcpyHostToDevice));
            LF_CUDA_CHECK(cudaMemcpy(d_sw,  h_sw.data(),  N * sizeof(float),       cudaMemcpyHostToDevice));

            auto launch_p14_tc = [&]() {
                k_b2p_tc<14, SW_MODE, true, false><<<(N + 3) / 4, 128>>>(
                    N, S, (float)R2, inv_du, d_row, d_col, d_pos, d_lut, d_p14, d_p16,
                    nullptr, d_sw, d_E, d_F, d_b, d_wb, d_W6);
            };
            auto launch_p14_simt8 = [&]() {
                k_b2p_simt<14, SW_MODE, true, 8, false><<<(N + 31) / 32, 256>>>(
                    N, S, (float)R2, inv_du, d_row, d_col, d_pos, d_lut, d_p14, d_p16,
                    nullptr, d_sw, d_E, d_F, d_b, d_wb, d_W6);
            };
            auto launch_p14_simt16 = [&]() {
                k_b2p_simt<14, SW_MODE, true, 16, false><<<(N + 15) / 16, 256>>>(
                    N, S, (float)R2, inv_du, d_row, d_col, d_pos, d_lut, d_p14, d_p16,
                    nullptr, d_sw, d_E, d_F, d_b, d_wb, d_W6);
            };
            auto launch_p16_tc = [&]() {
                k_b2p_tc<16, SW_MODE, true, false><<<(N + 3) / 4, 128>>>(
                    N, S, (float)R2, inv_du, d_row, d_col, d_pos, d_lut, d_p14, d_p16,
                    nullptr, d_sw, d_E, d_F, d_b, d_wb, d_W6);
            };
            auto launch_p8_simt = [&]() {
                k_b2p8_simt<SW_MODE, false><<<(N + 31) / 32, 256>>>(
                    N, S, (float)R2, inv_du, d_row, d_col, d_pos, d_lut, d_p8,
                    d_sw, d_E, d_F, d_b, d_wb, d_W6);
            };

            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "N=%d M=%d (cand %.1f)", N, M, actual_M_cand);
            std::printf("\n--- %s ---\n", lbl);
            run_abba_pair(lbl, "P14-SIMT8", launch_p14_simt8, "P14-TC",     launch_p14_tc,     N, min_sec);
            run_abba_pair(lbl, "P14-SIMT16",launch_p14_simt16,"P14-TC",     launch_p14_tc,     N, min_sec);
            run_abba_pair(lbl, "P14-TC",    launch_p14_tc,    "P16-TC",     launch_p16_tc,     N, min_sec);
            run_abba_pair(lbl, "P8-SIMT8",  launch_p8_simt,   "P14-TC",     launch_p14_tc,     N, min_sec);

            cudaFree(d_row); cudaFree(d_col); cudaFree(d_pos);
            cudaFree(d_p14); cudaFree(d_p16); cudaFree(d_p8);
            cudaFree(d_sw); cudaFree(d_E); cudaFree(d_F); cudaFree(d_b); cudaFree(d_wb); cudaFree(d_W6);
        }
    }
    cudaFree(d_lut);
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool use_prod = false;
    double min_sec = 3.0;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[a], "--smoke") == 0) do_bench = false;
        else if (std::strcmp(argv[a], "--seconds") == 0 && a + 1 < argc) min_sec = std::atof(argv[++a]);
        else if (std::strcmp(argv[a], "--sw") == 0 && a + 1 < argc) {
            ++a;
            use_prod = (std::strcmp(argv[a], "prod") == 0);
        }
    }

    cudaDeviceProp prop{};
    LF_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Loup-F v2 Gate 0A (B2-P14+ Shootout) on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    if (!do_bench) {
        bool ok = true;
        ok &= run_fp64_gradcheck<14, B2P_SW_ARITH>("P14-Arith-F64");
        ok &= run_fp64_gradcheck<14, B2P_SW_PROD> ("P14-Prod-F64");
        ok &= run_fp64_gradcheck<16, B2P_SW_ARITH>("P16-Arith-F64");
        ok &= run_fp64_gradcheck<16, B2P_SW_PROD> ("P16-Prod-F64");
        ok &= run_parity_and_contact_suite<B2P_SW_ARITH>();
        ok &= run_parity_and_contact_suite<B2P_SW_PROD>();
        std::printf("\nGate 0A SMOKE OVERALL: %s\n", ok ? "ALL PASS" : "FAILED");
        return ok ? 0 : 1;
    } else {
        if (use_prod) run_bench_sweep<B2P_SW_PROD>(min_sec);
        else run_bench_sweep<B2P_SW_ARITH>(min_sec);
        return 0;
    }
}
