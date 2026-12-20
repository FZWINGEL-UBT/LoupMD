// ============================================================================
// loup_f_train.cu — Loup-F v2 Native Pure-CUDA Blocked-SOAP End-to-End Trainer,
// FP64 Exhaustive Gradcheck Suite, and Gate 0A FP16-LUT Export Parity Verifier.
//
// Compile:
//   FP32 trainer:   nvcc -O3 -std=c++17 -arch=sm_XX loup_f_train.cu -o bin/loup_f_train
//   FP64 gradcheck: nvcc -O3 -std=c++17 -arch=sm_XX -DLOUPF_F64 loup_f_train.cu -o bin/loup_f_train_f64
//
// Modes (exact CLI in README.md; --help prints the same summary):
//   --gradcheck            FP64 FD gradcheck + O(3) + Newton-III suite (FP64 binary only)
//   --selftest             Targeted regressions: CLI strictness, head-order transfer,
//                          freeze-S1 identity, exactly-once head/frame weighting,
//                          extxyz malformed/unwrapped handling, NaN metric rejection
//   --smoke                Synthetic end-to-end smoke (ONLY mode that uses synthetic data)
//   --train-head N=PATH    Training ExtXYZ sets (repeatable; same head may repeat per file)
//   --valid-head N=PATH    Validation ExtXYZ sets (repeatable; defines real valid metrics)
//   --test-head N=PATH     Test ExtXYZ sets (repeatable; evaluated at best-valid EMA)
//   --load-ckpt PATH       Strict checkpoint evaluation (vocab+geometry from ckpt, read
//                          BEFORE datasets). Eval-only unless --epochs N>0 is explicit
//                          (resume training; checkpoint config still governs geometry)
//   --init-trunk PATH      Transfer trunk by Z / head NAME into the dataset-defined
//                          target vocab; clone a NEW head only via --init-head dst=src
// ============================================================================

#include "loup_f_model.cuh"
#include "common/parent_draw.hpp"
#include "overlap.cuh"
#include "pair_basis.cuh"
#include "../loup_f_gate0/gate0a/b2p14_kernels.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace loup_f_g1;

#ifdef LOUPF_F64
using TrainReal = double;
#else
using TrainReal = float;
#endif

// ============================================================================
// 1. Evaluation Metrics & Gate 0A Export Parity Helper
// ============================================================================
struct EvalMetrics {
    double e_rmse_mev_at = 0.0;
    double f_rmse_mev_a  = 0.0;
    double s_rmse_mev_a3 = 0.0;
    int n_e = 0, n_f = 0, n_s = 0;
    double peak_frame_sse = 0;
    size_t peak_frame = 0;
};

struct PerHeadEval {
    EvalMetrics overall;
    std::vector<EvalMetrics> by_head;
    bool finite_ok = true; // false if any prediction/reference/metric is NaN or Inf
};

template <typename Real>
PerHeadEval evaluate_frames_chunked(
    LoupFModel<Real>& model, const std::vector<Frame>& frames, const Real* P_ptr,
    DevBatch<Real>& batch, int chunk_sz = 32, bool influence = false)
{
    PerHeadEval out;
    const int H = std::max(1, model.vocab.n_heads);
    out.by_head.resize(H);
    double se = 0.0, sf = 0.0, ss = 0.0;
    std::vector<double> h_se(H, 0.0), h_sf(H, 0.0), h_ss(H, 0.0);
    if (frames.empty()) return out;

    std::vector<Real> hE, hF, hW;
    std::vector<const Frame*> ptrs;
    ptrs.reserve(chunk_sz);
    for (size_t b0 = 0; b0 < frames.size(); b0 += (size_t)chunk_sz) {
        size_t b1 = std::min(frames.size(), b0 + (size_t)chunk_sz);
        ptrs.clear();
        for (size_t b = b0; b < b1; ++b) ptrs.push_back(&frames[b]);
        batch.upload(ptrs, model.vocab);
        model.eval_primal(batch, P_ptr, true, false);

        // These are the very same Real residual labels uploaded above, with
        // per-head E0 and the configured ZBL contribution already subtracted.
        const auto& hEref = batch.h_Eref;
        const auto& hFref = batch.h_Fref;
        const auto& hSref = batch.h_Sref;
        hE.resize(batch.B); hF.resize(3 * batch.N); hW.resize(6 * batch.B);
        LFG1_CUDA_CHECK(cudaMemcpy(hE.data(), model.d_E, batch.B * sizeof(Real), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(hF.data(), model.d_F, 3 * batch.N * sizeof(Real), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(hW.data(), model.d_W6, 6 * batch.B * sizeof(Real), cudaMemcpyDeviceToHost));

        int a_off = 0;
        for (int b = 0; b < batch.B; ++b) {
            const Frame& fr = *ptrs[b];
            int hd = std::max(0, std::min(H - 1, fr.head_id));
            if (fr.has_E) {
                double de = ((double)hE[b] - (double)hEref[b]) / fr.n;
                if (!std::isfinite(de) || !std::isfinite((double)hE[b]) || !std::isfinite((double)hEref[b]))
                    out.finite_ok = false;
                se += de * de; ++out.overall.n_e;
                h_se[hd] += de * de; ++out.by_head[hd].n_e;
            }
            if (fr.has_F) {
                const double before=h_sf[hd];
                for (int i = 0; i < 3 * fr.n; ++i) {
                    double df = (double)hF[3*a_off + i] - (double)hFref[3*a_off + i];
                    if (!std::isfinite(df)) out.finite_ok = false;
                    sf += df * df; ++out.overall.n_f;
                    h_sf[hd] += df * df; ++out.by_head[hd].n_f;
                }
                if (influence && h_sf[hd]-before>out.by_head[hd].peak_frame_sse) {
                    out.by_head[hd].peak_frame_sse=h_sf[hd]-before;
                    out.by_head[hd].peak_frame=b0+b;
                }
            }
            if (fr.has_S && fr.vol > 1e-9) {
                for (int k = 0; k < 6; ++k) {
                    double ds = ((double)hW[6*b + k] - (double)hSref[6*b + k]) / fr.vol;
                    if (!std::isfinite(ds)) out.finite_ok = false;
                    ss += ds * ds; ++out.overall.n_s;
                    h_ss[hd] += ds * ds; ++out.by_head[hd].n_s;
                }
            }
            a_off += fr.n;
        }
    }
    auto finish = [](EvalMetrics& m, double e, double f, double s) {
        if (m.n_e > 0) m.e_rmse_mev_at = 1000.0 * std::sqrt(e / m.n_e);
        if (m.n_f > 0) m.f_rmse_mev_a  = 1000.0 * std::sqrt(f / m.n_f);
        if (m.n_s > 0) m.s_rmse_mev_a3 = 1000.0 * std::sqrt(s / m.n_s);
    };
    finish(out.overall, se, sf, ss);
    for (int h = 0; h < H; ++h) finish(out.by_head[h], h_se[h], h_sf[h], h_ss[h]);
    if (!std::isfinite(se) || !std::isfinite(sf) || !std::isfinite(ss) ||
        !std::isfinite(out.overall.e_rmse_mev_at) || !std::isfinite(out.overall.f_rmse_mev_a) ||
        !std::isfinite(out.overall.s_rmse_mev_a3))
        out.finite_ok = false;
    return out;
}

static void print_per_head(const char* split, const PerHeadEval& ev, const Vocab& vocab, bool timed_fit=false) {
    if (vocab.n_heads <= 1 && !timed_fit) return;
    for (int h = 0; h < vocab.n_heads; ++h) {
        const auto& m = ev.by_head[h];
        if (m.n_e == 0 && m.n_f == 0) continue;
        std::printf("  %s Head[%s]: E=%.2f meV/at  F=%.2f meV/A  S=%.3f meV/A^3 (nE=%d)\n",
                    split, vocab.head_names[h].c_str(), m.e_rmse_mev_at, m.f_rmse_mev_a, m.s_rmse_mev_a3, m.n_e);
    }
}

// Host helpers for Gate0A parity (also exercised by --selftest):
// Exact 27-shift encoding: given the RAW displacement r_j - r_i and the CSR edge
// displacement (raw + true lattice shift), returns the shift-table code only if
// raw + shift reproduces the CSR displacement within tol; NEVER a nearest shift.
static int gate0a_shift_code(double raw_dx, double raw_dy, double raw_dz,
                             double csr_dx, double csr_dy, double csr_dz,
                             const std::vector<float4>& shifts27, double tol, double* err_out) {
    int best_sc = -1;
    double best_err = 1e300;
    for (int sc = 0; sc < 27 && sc < (int)shifts27.size(); ++sc) {
        double ex = std::fabs((raw_dx + (double)shifts27[sc].x) - csr_dx);
        double ey = std::fabs((raw_dy + (double)shifts27[sc].y) - csr_dy);
        double ez = std::fabs((raw_dz + (double)shifts27[sc].z) - csr_dz);
        double err = ex + ey + ez;
        if (err < best_err) { best_err = err; best_sc = sc; }
    }
    if (err_out) *err_out = best_err;
    return (best_sc >= 0 && best_err <= tol) ? best_sc : -1;
}

// True iff every FP16 half packed in the LUT is finite (rejects inf/nan cubic bins).
static bool gate0a_lut_all_finite_h16(const std::vector<uint4>& lut) {
    for (const uint4& u : lut) {
        uint32_t words[4] = {u.x, u.y, u.z, u.w};
        for (int w = 0; w < 4; ++w) {
            for (int h = 0; h < 2; ++h) {
                uint16_t u16 = (uint16_t)((words[w] >> (16 * h)) & 0xffffu);
                // FP16 inf/nan iff biased exponent is all ones (0x7c00)
                if ((u16 & 0x7c00u) == 0x7c00u) return false;
                __half hv = *reinterpret_cast<__half*>(&u16);
                if (!std::isfinite((double)__half2float(hv))) return false;
            }
        }
    }
    return true;
}

// Verify exact inference parity between LoupFModel Stage 2 and Gate 0A k_b2p_simt<14, LPA=8> (FP16 packet + FP16-cubic LUT).
// FAILS (returns false) on: unsupported config (p_dim != 14 or sw_mode none), a frame
// with no Stage-2 edges, non-finite packet/X/w, an LUT of wrong size or with non-finite
// FP16 bins, any CSR edge whose shift is not representable in the 27-shift table, any
// non-finite reference/Gate0A output, or W6/V mismatch beyond tolerance. No silent skip.
template <typename Real>
bool verify_gate0a_parity(LoupFModel<Real>& model, const Frame& fr, const Real* P_ptr) {
    if (!model.cfg.pair_energy() || model.cfg.p_dim != 14 || model.cfg.sw_mode == SW_NONE) {
        std::printf("[Gate0A Parity] FAIL unsupported config p_dim=%d sw_mode=%d (requires pair model p_dim=14, sw_mode in {1=prod,2=arith})\n",
                    model.cfg.p_dim, model.cfg.sw_mode);
        return false;
    }
    if (fr.n <= 0) {
        std::printf("[Gate0A Parity] FAIL empty frame\n");
        return false;
    }
    std::vector<const Frame*> one = {&fr};
    DevBatch<Real> batch;
    batch.upload(one, model.vocab);
    if (batch.E2 <= 0) {
        std::printf("[Gate0A Parity] FAIL frame has no Stage-2 edges (E2=0); parity undefined, refusing zero-block launch\n");
        batch.free_all();
        return false;
    }
    model.eval_stage1(batch, P_ptr, false, false);
    Real* packet=transport_packet<false,Real,Real>(model.cfg,batch,P_ptr,nullptr,nullptr,
        model.d_X,model.d_hG1,nullptr,nullptr,nullptr,nullptr);

    // Probe the actual input of the reciprocal kernel, including any tensor update.
    std::vector<Real> hX((size_t)fr.n * 16), hw(fr.n);
    LFG1_CUDA_CHECK(cudaMemcpy(hX.data(), packet, hX.size() * sizeof(Real), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(hw.data(), model.d_w, hw.size() * sizeof(Real), cudaMemcpyDeviceToHost));
    for (size_t k = 0; k < hX.size(); ++k)
        if (!std::isfinite((double)hX[k])) { std::printf("[Gate0A Parity] FAIL non-finite Stage-1 packet\n"); batch.free_all(); return false; }
    for (int i = 0; i < fr.n; ++i)
        if (!std::isfinite((double)hw[i])) { std::printf("[Gate0A Parity] FAIL non-finite switch w\n"); batch.free_all(); return false; }

    // Reference Stage-2 ONLY (E2, direct F2, b_i, wbar_i, W6) via model's exact Stage-2 kernel
    Real *d_E2_ref = nullptr, *d_F2_ref = nullptr, *d_hX_ref = nullptr, *d_hw_ref = nullptr, *d_W6_ref = nullptr, *d_one = nullptr;
    LFG1_CUDA_CHECK(cudaMalloc(&d_E2_ref, sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_F2_ref, 3 * fr.n * sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_hX_ref, 16 * fr.n * sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_hw_ref, fr.n * sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_W6_ref, 6 * sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_one, sizeof(Real)));
    auto free_refs = [&]() {
        cudaFree(d_E2_ref); cudaFree(d_F2_ref); cudaFree(d_hX_ref);
        cudaFree(d_hw_ref); cudaFree(d_W6_ref); cudaFree(d_one);
    };
    Real one_val = Real(1);
    LFG1_CUDA_CHECK(cudaMemcpy(d_one, &one_val, sizeof(Real), cudaMemcpyHostToDevice));
    LFG1_CUDA_CHECK(cudaMemset(d_E2_ref, 0, sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMemset(d_F2_ref, 0, 3 * fr.n * sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMemset(d_hX_ref, 0, 16 * fr.n * sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMemset(d_hw_ref, 0, fr.n * sizeof(Real)));
    LFG1_CUDA_CHECK(cudaMemset(d_W6_ref, 0, 6 * sizeof(Real)));

    const int e2_blks = (batch.E2 + 127) / 128; // >= 1 because E2 > 0 checked above
    k_g1_s2_b2p_fwd_bwd<Real><<<e2_blks, 128>>>(
        model.cfg, batch.E2, false, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
        batch.atom_sp, P_ptr, nullptr, nullptr, packet, model.d_w,
        nullptr, d_E2_ref, nullptr, nullptr, nullptr, nullptr, nullptr);
    k_g1_s2_b2p_fwd_bwd<Real><<<e2_blks, 128>>>(
        model.cfg, batch.E2, true, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
        batch.atom_sp, P_ptr, nullptr, nullptr, packet, model.d_w,
        d_one, nullptr, d_hX_ref, d_hw_ref, d_F2_ref, d_W6_ref, nullptr);
    LFG1_CUDA_CHECK(cudaDeviceSynchronize());

    Real ref_E2 = 0;
    std::vector<Real> ref_F2(3 * fr.n), ref_hX(16 * fr.n), ref_hw(fr.n), ref_W6(6);
    LFG1_CUDA_CHECK(cudaMemcpy(&ref_E2, d_E2_ref, sizeof(Real), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(ref_F2.data(), d_F2_ref, 3 * fr.n * sizeof(Real), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(ref_hX.data(), d_hX_ref, 16 * fr.n * sizeof(Real), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(ref_hw.data(), d_hw_ref, fr.n * sizeof(Real), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(ref_W6.data(), d_W6_ref, 6 * sizeof(Real), cudaMemcpyDeviceToHost));
    bool ref_finite = std::isfinite((double)ref_E2);
    for (Real v : ref_F2) ref_finite = ref_finite && std::isfinite((double)v);
    for (Real v : ref_hX) ref_finite = ref_finite && std::isfinite((double)v);
    for (Real v : ref_hw) ref_finite = ref_finite && std::isfinite((double)v);
    for (Real v : ref_W6) ref_finite = ref_finite && std::isfinite((double)v);
    if (!ref_finite) {
        std::printf("[Gate0A Parity] FAIL non-finite Stage-2 reference output\n");
        free_refs(); batch.free_all();
        return false;
    }

    // Export Stage-2 parameters + FP16-cubic LUTs to Gate 0A; validate the LUT before use
    loup_f::B2PParamsF32 g0_P{};
    std::vector<uint4> g0_lut;
    float2 axial;
    float joint[loup_f::B2P_SCALAR_PARAMS];
    model.export_stage2_to_gate0a(P_ptr, g0_P, g0_lut, axial, joint);
    const size_t lut_expected = (size_t)model.cfg.n_pairs * (size_t)loup_f::LUT_NI * 2;
    if (g0_lut.size() != lut_expected || !gate0a_lut_all_finite_h16(g0_lut)) {
        std::printf("[Gate0A Parity] FAIL invalid LUT (size=%zu expected=%zu, all_finite=%d)\n",
                    g0_lut.size(), lut_expected, (int)gate0a_lut_all_finite_h16(g0_lut));
        free_refs(); batch.free_all();
        return false;
    }
    LFG1_CUDA_CHECK(cudaMemcpyToSymbol(loup_f::d_b2p_P, &g0_P, sizeof(g0_P)));
    if (model.cfg.joint_size())
        LFG1_CUDA_CHECK(cudaMemcpyToSymbol(loup_f::d_b2p_joint,joint,model.cfg.joint_size()*sizeof(float)));

    // Pack B2P14Packet (32 B FP16 + byte-28 FP32 switch); FP16-rounded values must stay finite
    std::vector<loup_f::B2P14Packet> h_pkt(fr.n);
    std::vector<float4> h_pos(fr.n);
    for (int i = 0; i < fr.n; ++i) {
        double x14[14];
        for (int c = 0; c < 14; ++c) x14[c] = (double)hX[(size_t)i * 16 + c];
        double x_deq[14] = {};
        h_pkt[i] = loup_f::pack_b2p14_host(x14, (double)hw[i], x_deq);
        for (int c = 0; c < 14; ++c) {
            if (!std::isfinite(x_deq[c])) {
                std::printf("[Gate0A Parity] FAIL non-finite FP16 packet component (atom %d)\n", i);
                free_refs(); batch.free_all();
                return false;
            }
        }
        h_pos[i] = make_float4((float)fr.pos[3*i+0], (float)fr.pos[3*i+1], (float)fr.pos[3*i+2],
                               loup_f::host_uint_as_float((uint32_t)fr.sp[i]));
    }

    // Build 27-shift table for Gate 0A CSR encoding. Edges whose true lattice
    // shift is outside {-1,0,1}^3 (e.g. unwrapped coords >1 cell out) are NOT
    // representable: reject instead of silently using the nearest shift.
    std::vector<float4> h_shifts(27, make_float4(0, 0, 0, 0));
    if (fr.pbc[0] || fr.pbc[1] || fr.pbc[2]) {
        for (int sx = -1; sx <= 1; ++sx)
            for (int sy = -1; sy <= 1; ++sy)
                for (int sz = -1; sz <= 1; ++sz) {
                    int sc = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1);
                    h_shifts[sc] = make_float4(
                        (float)((fr.pbc[0] ? sx : 0)*fr.cell[0] + (fr.pbc[1] ? sy : 0)*fr.cell[3] + (fr.pbc[2] ? sz : 0)*fr.cell[6]),
                        (float)((fr.pbc[0] ? sx : 0)*fr.cell[1] + (fr.pbc[1] ? sy : 0)*fr.cell[4] + (fr.pbc[2] ? sz : 0)*fr.cell[7]),
                        (float)((fr.pbc[0] ? sx : 0)*fr.cell[2] + (fr.pbc[1] ? sy : 0)*fr.cell[5] + (fr.pbc[2] ? sz : 0)*fr.cell[8]), 0.0f);
                }
    }
    std::vector<uint32_t> h_col2(fr.csr2.col.size());
    for (int i = 0; i < fr.n; ++i) {
        for (int e = fr.csr2.row[i]; e < fr.csr2.row[i + 1]; ++e) {
            int j = fr.csr2.col[e];
            double err = 0.0;
            int sc = gate0a_shift_code(fr.pos[3*j+0] - fr.pos[3*i+0], fr.pos[3*j+1] - fr.pos[3*i+1],
                                       fr.pos[3*j+2] - fr.pos[3*i+2],
                                       fr.csr2.dx[e], fr.csr2.dy[e], fr.csr2.dz[e], h_shifts, 1e-3, &err);
            if (sc < 0) {
                std::printf("[Gate0A Parity] FAIL edge %d->%d shift not representable in 27-shift table (best_err=%.3e); wrap coordinates into the home cell\n",
                            i, j, err);
                free_refs(); batch.free_all();
                return false;
            }
            h_col2[e] = ((uint32_t)j << 5) | (uint32_t)sc;
        }
    }

    LFG1_CUDA_CHECK(cudaMemcpyToSymbol(loup_f::d_b2p_shifts, h_shifts.data(), 27 * sizeof(float4)));

    int *d_row2 = nullptr; uint32_t *d_col2 = nullptr;
    float4 *d_pos = nullptr, *d_g0_F4 = nullptr;
    uint4 *d_lut = nullptr;
    loup_f::B2P14Packet *d_pkt = nullptr;
    double *d_g0_W = nullptr;
    float *d_g0_Ea = nullptr, *d_g0_b = nullptr, *d_g0_wb = nullptr;

    LFG1_CUDA_CHECK(cudaMalloc(&d_row2, (fr.n + 1) * sizeof(int)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_col2, std::max<size_t>(1, h_col2.size()) * sizeof(uint32_t)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_pos, fr.n * sizeof(float4)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_lut, g0_lut.size() * sizeof(uint4)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_pkt, fr.n * sizeof(loup_f::B2P14Packet)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_g0_Ea, fr.n * sizeof(float)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_g0_W, 6 * sizeof(double)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_g0_F4, fr.n * sizeof(float4)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_g0_b, 14 * fr.n * sizeof(float)));
    LFG1_CUDA_CHECK(cudaMalloc(&d_g0_wb, fr.n * sizeof(float)));

    LFG1_CUDA_CHECK(cudaMemcpy(d_row2, fr.csr2.row.data(), (fr.n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    if (!h_col2.empty()) LFG1_CUDA_CHECK(cudaMemcpy(d_col2, h_col2.data(), h_col2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    LFG1_CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), fr.n * sizeof(float4), cudaMemcpyHostToDevice));
    LFG1_CUDA_CHECK(cudaMemcpy(d_lut, g0_lut.data(), g0_lut.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    LFG1_CUDA_CHECK(cudaMemcpy(d_pkt, h_pkt.data(), fr.n * sizeof(loup_f::B2P14Packet), cudaMemcpyHostToDevice));
    LFG1_CUDA_CHECK(cudaMemset(d_g0_W, 0, 6 * sizeof(double)));

    const float rc2 = (float)model.cfg.rc2;
    const float inv_du = (float)loup_f::LUT_NI / (rc2 * rc2);
    const int nblk = (fr.n + 31) / 32; // >= 1 because n >= 1 checked above
    auto stage2 = [&](auto mode) {
        loup_f::dispatch_pair_context(model.cfg.pair_kernel(),[&](auto context) {
            loup_f::k_b2p_simt<14,decltype(mode)::value,true,8,true,loup_f::PackedB2P,decltype(context)::value>
                <<<nblk,256>>>(fr.n, model.cfg.S, rc2, inv_du, d_row2, d_col2, d_pos, d_lut, d_pkt,
                               nullptr, nullptr, nullptr, d_g0_Ea, d_g0_F4, d_g0_b, d_g0_wb, d_g0_W,
                               loup_f::PackedB2P{}, axial);
        });
    };
    if (model.cfg.sw_mode == SW_ARITH) stage2(std::integral_constant<int,loup_f::B2P_SW_ARITH>{});
    else stage2(std::integral_constant<int,loup_f::B2P_SW_PROD>{});
    LFG1_CUDA_CHECK(cudaDeviceSynchronize());

    double g0_E = 0.0, g0_W[6] = {};
    std::vector<float> g0_Ea(fr.n), g0_b(14 * fr.n), g0_wb(fr.n);
    std::vector<float4> g0_F4(fr.n);
    LFG1_CUDA_CHECK(cudaMemcpy(g0_Ea.data(), d_g0_Ea, fr.n * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < fr.n; ++i) g0_E += (double)g0_Ea[i];
    LFG1_CUDA_CHECK(cudaMemcpy(g0_W, d_g0_W, 6 * sizeof(double), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(g0_F4.data(), d_g0_F4, fr.n * sizeof(float4), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(g0_b.data(), d_g0_b, 14 * fr.n * sizeof(float), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(g0_wb.data(), d_g0_wb, fr.n * sizeof(float), cudaMemcpyDeviceToHost));

    free_refs();
    cudaFree(d_row2); cudaFree(d_col2); cudaFree(d_pos); cudaFree(d_lut);
    cudaFree(d_pkt); cudaFree(d_g0_Ea); cudaFree(d_g0_W); cudaFree(d_g0_F4); cudaFree(d_g0_b); cudaFree(d_g0_wb);
    batch.free_all();

    bool g0_finite = std::isfinite(g0_E);
    for (float v : g0_Ea) g0_finite = g0_finite && std::isfinite((double)v);
    for (float v : g0_b) g0_finite = g0_finite && std::isfinite((double)v);
    for (float v : g0_wb) g0_finite = g0_finite && std::isfinite((double)v);
    for (int i = 0; i < fr.n; ++i)
        g0_finite = g0_finite && std::isfinite((double)g0_F4[i].x) && std::isfinite((double)g0_F4[i].y) && std::isfinite((double)g0_F4[i].z);
    for (int k = 0; k < 6; ++k) g0_finite = g0_finite && std::isfinite(g0_W[k]);
    if (!g0_finite) {
        std::printf("[Gate0A Export Parity] FAIL non-finite Gate0A output\n");
        return false;
    }

    double dE_at = std::fabs(g0_E - (double)ref_E2) / fr.n;
    double sf = 0.0, sb = 0.0, sw = 0.0;
    for (int i = 0; i < fr.n; ++i) {
        double dfx = g0_F4[i].x - (double)ref_F2[3*i+0];
        double dfy = g0_F4[i].y - (double)ref_F2[3*i+1];
        double dfz = g0_F4[i].z - (double)ref_F2[3*i+2];
        sf += dfx*dfx + dfy*dfy + dfz*dfz;
        for (int c = 0; c < 14; ++c) { double d = g0_b[14*i + c] - (double)ref_hX[16*i + c]; sb += d * d; }
        double dw = g0_wb[i] - (double)ref_hw[i]; sw += dw * dw;
    }
    double f_rmse = std::sqrt(sf / (3 * fr.n));
    double b_rmse = std::sqrt(sb / (14 * fr.n));
    double w_rmse = std::sqrt(sw / fr.n);
    double w6_max = 0.0;
    for (int k = 0; k < 6; ++k) w6_max = std::max(w6_max, std::fabs(g0_W[k] - (double)ref_W6[k]) / std::max(1.0, fr.vol));

    // W6/V is part of the pass criterion (was previously only printed).
    bool ok = (std::isfinite(dE_at) && std::isfinite(f_rmse) && std::isfinite(b_rmse) &&
               std::isfinite(w_rmse) && std::isfinite(w6_max) &&
               dE_at < 5e-4 && f_rmse < 2e-3 && b_rmse < 2e-3 && w_rmse < 2e-3 && w6_max < 1e-2);
    std::printf("[Gate0A Export Parity -> k_b2p_simt<14,LPA=8,FP16-LUT>] dE/at=%.2e  F_rmse=%.2e  b_rmse=%.2e  wbar_rmse=%.2e  W6/V_max=%.2e  [%s]\n",
                dE_at, f_rmse, b_rmse, w_rmse, w6_max, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 2. Exhaustive FP64 Gradcheck + O(3) + Newton-III Verification Suite
// ============================================================================
#ifdef LOUPF_F64
struct GradCheckCase {
    const char* name;
    int s1_kind, s1_regime, p_dim, sw_mode, coll_on, tail_k, basis_r2, zbl_on;
    int private_width = 0;
    int overlap_bank = 0;
    int extra_gaunt = 0;
    int expert_width = 16;
    int pair_context = 0;
    int message_pass = 0;
    int refine = 0;
    int ordered = 0;
    bool site_loss = false;
    bool robust_pressure = false;
    int chemical_mix = 0;
    int cutoff_order = 2;
    bool paired = false;
    double center_weight = 0;
    double invariant_compression = 0;
    double tensor_norm = 0;
    int relay = 0;
    int tensor_rank = 0;
    int shell_phase = 0;
    int site_rank = 0;
    int rotate_channels = 0;
    int spline_knots = 0;
    int packet_gates = 0;
    int spline_degree = 3;
    int matrix_depth = 0;
    int bond_joint = 0;
    int scalar_joint = 0;
    int site_joint = 0;
    int angular_transport = 0;
    int ace_backbone = 0;
    int ace_high = 0;
};

// Compare production-width FP32 gradients against independent generic FP64
// dispatch. Both models use the same seed, standardization and E/F/stress loss.
static bool check_fp32_edge_gradients(LoupFConfig cfg, const Vocab& vocab,
                                      const std::vector<Frame>& frames, int k2, bool site_loss = false,
                                      bool robust_pressure = false) {
    cfg.k2 = k2; cfg.H1 = 64;
    if (cfg.H_exp < 16) cfg.H_exp = 16;
    // At pair-specific support the periodic cell can have a masked lane
    // in *every* warp. Two compact molecules supply 60 active edges up
    // front; keep the periodic cell for skipped lanes and strain gradients.
    const int first = cfg.shell_phase==4 ? 2 : 1;
    std::vector<const Frame*> probe(first,&frames[1]);
    probe.insert(cfg.shell_phase==4 ? probe.end() : probe.begin(),&frames[0]);
    // The molecule adds 30 edges per stage. Keep a tail in BOTH lists.
    for (int copies = first; copies <= first+1; ++copies) {
        if ((frames[0].csr1.col.size() + copies * frames[1].csr1.col.size()) % 32 &&
            (frames[0].csr2.col.size() + copies * frames[1].csr2.col.size()) % 32) break;
        probe.push_back(&frames[1]);
    }
    DevBatch<double> b64;
    DevBatch<float> b32;
    b64.upload(probe, vocab);
    b32.upload(probe, vocab);
    LoupFModel<double> ref;
    LoupFModel<float> fast;
    ref.init(cfg, vocab, 12469);
    fast.init(cfg, vocab, 12469);
    if (cfg.ace_backbone) {
        // An identically zero lift cannot test the inner FP32 gradients.
        auto activate=[&](int offset,int channels) {
            std::vector<float> rows(channels*ace::outputs);
            for(int i=0;i<int(rows.size());++i)rows[i]=float(0.03*std::sin(double(i+1)));
            std::vector<double> oracle(rows.begin(),rows.end());
            LFG1_CUDA_CHECK(cudaMemcpy(ref.d_P+offset,oracle.data(),oracle.size()*sizeof(double),cudaMemcpyHostToDevice));
            LFG1_CUDA_CHECK(cudaMemcpy(fast.d_P+offset,rows.data(),rows.size()*sizeof(float),cudaMemcpyHostToDevice));
        };
        activate(ref.cfg.ace_offset(ref.cfg.S),ace::channels);
        if(cfg.ace_high)activate(ref.cfg.high_offset(ref.cfg.S),ace::high_channels);
    }
    if (cfg.free_pairs()) {
        // Probe nonzero, distinct directed rows (a cold start hides a
        // missing primal term and its contribution to the order gradient).
        const int n=cfg.pair_weights(), offset=cfg.pair_offset(0,0);
        std::vector<float> rows(n);
        for (int i=0;i<n;++i) rows[i]=float(0.1*std::sin(double(i+1)));
        std::vector<double> oracle(rows.begin(),rows.end());
        LFG1_CUDA_CHECK(cudaMemcpy(ref.d_P+offset,oracle.data(),n*sizeof(double),cudaMemcpyHostToDevice));
        LFG1_CUDA_CHECK(cudaMemcpy(fast.d_P+offset,rows.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    }
    if (cfg.packet_gates) {
        // Tied logits at initialization would mask a wrong radial index.
        for (int off : {ref.cfg.off.W_gv,ref.cfg.off.W_gq}) {
            const int n=ref.cfg.S*64*(off==ref.cfg.off.W_gv ? 12 : 6);
            std::vector<float> rows(n);
            for (int i=0;i<n;++i) rows[i]=float(0.03*std::sin(double(i+1)));
            std::vector<double> oracle(rows.begin(),rows.end());
            LFG1_CUDA_CHECK(cudaMemcpy(ref.d_P+off,oracle.data(),n*sizeof(double),cudaMemcpyHostToDevice));
            LFG1_CUDA_CHECK(cudaMemcpy(fast.d_P+off,rows.data(),n*sizeof(float),cudaMemcpyHostToDevice));
        }
    }
    if (site_loss) {
        fast.force_sites = ref.force_sites = 12;
        fast.force_huber = ref.force_huber = 0.5;
    }
    if (robust_pressure) fast.pressure_huber = ref.pressure_huber = 0.05;
    ref.fit_standardization(b64);
    fast.cfg = ref.cfg;
    ref.forward_backward_loss(b64, 1., 1., 1.);
    unsigned paths = 0;
    LFG1_CUDA_CHECK(cudaMemcpyToSymbol(d_gradcheck_edge_paths, &paths, sizeof(paths)));
    fast.forward_backward_loss(b32, 1.f, 1.f, 1.f);
    LFG1_CUDA_CHECK(cudaMemcpyFromSymbol(&paths, d_gradcheck_edge_paths, sizeof(paths)));

    const auto& c = ref.cfg;
    const auto& o = c.off;
    std::vector<double> g64(o.total);
    std::vector<float> g32(o.total);
    LFG1_CUDA_CHECK(cudaMemcpy(g64.data(), ref.d_gP, o.total * sizeof(double), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(g32.data(), fast.d_gP, o.total * sizeof(float), cudaMemcpyDeviceToHost));
    const bool expect_warp = (cfg.s1_kind == 1 && k2 >= 4) || cfg.wide();
    bool ok = fast.use_site_warp() == expect_warp && b32.E1 % 32 && b32.E2 % 32;
    // Require both full and partial warps of the active second stage.
    // 0x70 belongs to B2P (scalar rows and fast pair dispatch) only.
    // Compiled S1 accumulates per-pair adjoints, not shared 8/16-wide rows.
    if (cfg.chemical_mix==2) ok &= paths==0xe70u; // no shared 8-wide B2 row
    else if (cfg.field_energy()) ok &= paths==0x60cu; // compiled S1 plus both 8-wide radial paths
    else if (cfg.chemical_mix) ok &= paths == (!cfg.p_dim ? 0x600u : cfg.radial_bank() ? 0x78cu : 0x67cu);
    else if (cfg.s1_kind == 1) ok &= paths == (!cfg.p_dim ? 0xfu : cfg.radial_bank() ? 0x18fu : 0x7fu);
    if (expect_warp) ok &= c.D_in1 == (c.s1_kind==4 ? 71 : c.wide() ? 80 : c.extra_gaunt ? 64 : k2 == 4 ? 50 : 55);
    std::printf("[FP32 Reg1 P%d] kind=%d k2=%d K1=%d warp=%d E1=%d E2=%d paths=0x%x relL2",
                cfg.p_dim,cfg.s1_kind, k2, c.K1, int(fast.use_site_warp()), b32.E1, b32.E2, paths);
    auto compare = [&](const char* name, int off, int n) {
        double norm = 0., err = 0.;
        for (int i = off; i < off + n; ++i) {
            const double delta = g32[i] - g64[i];
            norm += g64[i] * g64[i];
            err += delta * delta;
        }
        norm = std::sqrt(norm);
        err = std::sqrt(err);
        ok &= std::isfinite(norm) && norm > 0. && err <= 5e-4 * norm + 1e-7;
        std::printf(" %s=%.2e", name, err / norm);
    };
    compare("all", 0, o.total);
    compare("mix", o.M_mix1, c.RTOT * G1_N_BASIS1);
    compare("Pv1", o.Pv1, c.S * c.R1 * c.CG * c.K1);
    if (c.wide()) {
        compare("Pq1",o.Pq1,c.S*c.R2*c.K2);
        compare("Po1",o.Po1,c.S*c.R3*c.K3);
        if (c.p_dim) compare("W_xq",o.W_xq,c.S*c.K2);
    }
    if (c.p_dim) compare("W_xv", o.W_xv, c.S * 2 * c.K1);
    if (c.packet_gates) {
        compare("copy_v",o.W_gv,c.S*c.H1*12);
        compare("copy_q",o.W_gq,c.S*c.H1*6);
    }
    if (c.refine) compare("refine", c.refine_offset(0), c.S*8);
    if (c.relay) compare("relay", c.relay_offset(0), c.S*c.relay_stride());
    if (c.site_joint) {
        const int base=c.site_joint_offset();
        compare("site_feedback",base,4);
        compare("site_receiver",base+4,320);
        compare("site_sender",base+324,320);
        compare("site_output",base+644,320);
    }
    if (c.ace_backbone) {
        compare("ace_roles",c.ace_offset(),c.S*ace::K*ace::width);
        compare("ace_mixer",c.ace_offset(c.S),ace::channels*ace::outputs);
        if(c.ace_high) {
            compare("high_roles",c.high_offset(),c.S*ace_high::K*ace_high::width);
            compare("high_mixer",c.high_offset(c.S),ace::high_channels*ace::outputs);
        }
    }
    if (c.tensor_rank) compare("pooled", c.pooled_offset(0), c.S*c.pooled_stride());
    if (c.angular_transport) {
        compare("angular_roles_and_gains",c.angular_offset(0),40*c.S);
        for(int r=0;r<2;++r)compare("angular_radial",c.angular_offset(c.S)+8*r,8);
    }
    if (c.rotate_channels) compare("rotor",c.rotor_offset(0),c.S*c.rotor_size);
    if (c.matrix_depth) compare("compact",c.matrix_offset(0),c.S*c.matrix_depth*c.matrix_layer);
    if (c.site_rank) {
        compare("site_A",c.site_A(0),c.S*c.D_in1*c.site_rank);
        if (!c.direct_site()) compare("site_B",c.site_B(0),c.S*c.H1*c.site_rank);
    }
    if (c.ordered) compare("ordered", c.order_offset(0), c.order_size());
    if (c.chemical_mix) {
        for (int l=0;l<c.mix_terms();++l)
            compare("chemical_mix",c.mix_offset(0,l),2*c.S*c.mix_size());
        const int n=c.n_pairs*G1_N_BASIS1;
        compare("G_pair1",o.G_pair1,n);
        // Accumulating rather than resetting must preserve the previous
        // batch even though each pair has a unique CTA in the fast reverse.
        fast.forward_backward_loss(b32,1.f,1.f,1.f,false);
        LFG1_CUDA_CHECK(cudaMemcpy(g32.data()+o.G_pair1,fast.d_gP+o.G_pair1,
                                  n*sizeof(float),cudaMemcpyDeviceToHost));
        for (int i=o.G_pair1;i<o.G_pair1+n;++i) g32[i]*=0.5f;
        compare("accumulated_pair",o.G_pair1,n);
        if (c.free_pairs()) {
            int offset=c.pair_offset(0,0), count=c.pair_weights();
            LFG1_CUDA_CHECK(cudaMemcpy(g32.data()+offset,fast.d_gP+offset,count*sizeof(float),cudaMemcpyDeviceToHost));
            for (int i=offset;i<offset+count;++i) g32[i]*=0.5f;
            compare("accumulated_filters",offset,count);
        }
        if (c.chemical_mix==2) {
            const int count=c.n_pairs*4;
            compare("second_shapes",c.second_offset(0),c.S*4*G1_NB);
            compare("second_gates",o.G_pair2,count);
            LFG1_CUDA_CHECK(cudaMemcpy(g32.data()+o.G_pair2,fast.d_gP+o.G_pair2,
                                      count*sizeof(float),cudaMemcpyDeviceToHost));
            for (int i=o.G_pair2;i<o.G_pair2+count;++i) g32[i]*=0.5f;
            compare("accumulated_second_gates",o.G_pair2,count);
        }
    }
    compare("W1", o.W1, c.D_in1 * c.w1_width());
    const int shared = c.H1-c.private_width;
    compare("last-W1", o.W1+(c.D_in1-1)*shared, shared);
    if (c.extra_gaunt) compare("cross",o.W1+45*shared,9*shared);
    if (c.H_exp > 16) {
        compare("wide",o.W_exp,c.S*c.H1*c.H_exp);
        compare("readout",o.u_exp,c.S*c.H_exp);
        compare("bias",o.b_exp,c.S*c.H_exp);
    }
    if (c.overlap_bank) {
        const int n=c.D_in1*64;
        compare("copy0",o.W1,n);
        compare("copy1",o.W1+n,n);
        if (expect_warp) {
            // Calibration must recover the same gradient when its per-species
            // contributions are reassembled under the checkpoint masks.
            float* split=nullptr;
            std::vector<float> by_z(n*c.S);
            LFG1_CUDA_CHECK(cudaMalloc(&split,by_z.size()*sizeof(float)));
            LFG1_CUDA_CHECK(cudaMemset(split,0,by_z.size()*sizeof(float)));
            fast.with_site_tape<Dual<float>>([&](auto* t) {
                k_g1_bank_dW1<true><<<dim3((c.D_in1+1)/2,(b32.N+15)/16),128>>>(
                    c,b32.N,b32.atom_sp,t,split);
            });
            LFG1_CUDA_CHECK(cudaMemcpy(by_z.data(),split,by_z.size()*sizeof(float),cudaMemcpyDeviceToHost));
            LFG1_CUDA_CHECK(cudaFree(split));
            std::fill_n(g32.begin()+o.W1,2*n,0.f);
            for (int s=0; s<c.S; ++s) for (int j=0; j<n; ++j)
                g32[o.W1+c.w1_index(s,j/64,j%64)]+=by_z[s*n+j];
            compare("calibration",o.W1,2*n);
        }
    }
    if (c.private_width) {
        for (int s=0;s<c.S;++s)
            compare("private", o.W1+c.w1_index(s,0,shared), c.D_in1*c.private_width);
    }
    compare("basis1", o.W_basis1, G1_N_BASIS1 * c.radial_width());
    if (c.p_dim) {
        compare("W_xq", o.W_xq, c.S * c.K2);
        compare("theta", o.theta_tm, c.n_tm);
        if (c.joint_size()) compare("joint",c.joint_offset(),c.joint_size());
        if (c.pair_context & loup_f::B2P_AXIAL)
            compare("axial", o.theta_tm+loup_f::B2P_BASE_PARAMS, 2);
        compare("basis2", o.W_basis2, c.filters2() * G1_NB);
        if (c.split_transport()) {
            compare("transport_basis",o.W_basis2+c.transport_shift(),4*G1_NB);
            compare("transport_gates",o.G_pair2+c.transport_shift(),4*c.n_pairs);
            compare("energy_gates",o.G_pair2,4*c.n_pairs);
        }
    }
    if (c.radial_bank() || c.field_energy()) {
        for (int k=0;k<c.filters2();++k) compare("filter",o.W_basis2+k*G1_NB,G1_NB);
        compare("pair-gates",o.G_pair2,c.n_pairs*c.filters2());
        if (c.message_pass==8) compare("attention",o.theta_tm+64,32);
    }
    if (c.message_size()) compare("message",c.message_offset(),c.message_size());
    std::printf(" %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_single_gradcheck(const GradCheckCase& tc) {
    // Build a compact 2-frame multi-head batch:
    //   Frame 0: head 0, periodic 8-atom triclinic-like box with 3 species having heterogeneous lmax = {2, 3, 4}!
    //   Frame 1: head 1, non-periodic 6-atom molecule (pbc=0 0 0) with close contact!
    Vocab vocab;
    int s0 = vocab.get_or_add_z(8,  2); // O:  lmax=2
    int s1 = vocab.get_or_add_z(14, 3); // Si: lmax=3
    int s2 = vocab.get_or_add_z(22, 4); // Ti: lmax=4
    int h0 = vocab.get_or_add_head("crystal");
    int h1 = vocab.get_or_add_head("molecule");
    vocab.e0.assign(vocab.n_heads * vocab.S, 0.0);

    Rng64 rng(20261215ULL ^ (uint64_t)(tc.s1_kind * 31 + tc.s1_regime * 7 + tc.p_dim * 13 + tc.sw_mode * 3));
    std::vector<Frame> frames(2);

    // Frame 0: periodic 8 atoms in 6.2 A box
    {
        Frame& f = frames[0];
        f.n = 8; f.head_id = h0; f.weight = 1.0;
        f.pbc[0] = f.pbc[1] = f.pbc[2] = 1;
        f.cell[0]=6.2; f.cell[1]=0.15; f.cell[2]=0.0;
        f.cell[3]=0.10; f.cell[4]=6.1; f.cell[5]=0.12;
        f.cell[6]=0.0; f.cell[7]=0.08; f.cell[8]=6.3;
        f.vol = std::fabs(det3x3(f.cell));
        f.Z.resize(f.n); f.sp.resize(f.n); f.pos.resize(3 * f.n);
        f.F.resize(3 * f.n); f.has_E = f.has_F = f.has_S = true;
        int zseq[8] = {8, 14, 22, 8, 14, 22, 8, 22};
        for (int i = 0; i < f.n; ++i) {
            f.Z[i] = zseq[i]; f.sp[i] = vocab.z_to_sp[zseq[i]];
            int ix = i & 1, iy = (i >> 1) & 1, iz = (i >> 2) & 1;
            f.pos[3*i+0] = 0.7 + 2.8*ix + rng.unif(-0.3, 0.3);
            f.pos[3*i+1] = 0.8 + 2.7*iy + rng.unif(-0.3, 0.3);
            f.pos[3*i+2] = 0.6 + 2.9*iz + rng.unif(-0.3, 0.3);
            for (int d = 0; d < 3; ++d) f.F[3*i+d] = rng.unif(-0.5, 0.5);
        }
        f.E = rng.unif(-5.0, 5.0);
        for (int k = 0; k < 9; ++k) f.S[k] = rng.unif(-0.02, 0.02);
        f.S[3]=f.S[1]; f.S[6]=f.S[2]; f.S[7]=f.S[5];
    }
    // Frame 1: non-periodic 6-atom molecule (includes close contact 1.15 A for ZBL check!)
    {
        Frame& f = frames[1];
        f.n = 6; f.head_id = h1; f.weight = 0.7;
        f.pbc[0] = f.pbc[1] = f.pbc[2] = 0;
        f.vol = 0.0;
        f.Z.resize(f.n); f.sp.resize(f.n); f.pos.resize(3 * f.n);
        f.F.resize(3 * f.n); f.has_E = f.has_F = true; f.has_S = false;
        int zseq[6] = {8, 22, 14, 8, 22, 14};
        double base[6][3] = {{0.0,0.0,0.0}, {1.15,0.05,-0.02}, {0.3,1.75,0.4},
                             {-1.5,0.6,1.1}, {1.4,-1.3,1.2}, {-0.6,-1.6,-1.1}};
        for (int i = 0; i < f.n; ++i) {
            f.Z[i] = zseq[i]; f.sp[i] = vocab.z_to_sp[zseq[i]];
            for (int d = 0; d < 3; ++d) {
                f.pos[3*i+d] = base[i][d] + rng.unif(-0.08, 0.08);
                f.F[3*i+d] = rng.unif(-0.5, 0.5);
            }
        }
        f.E = rng.unif(-3.0, 3.0);
    }

    if (tc.paired) {
        frames[1] = frames[0];
        frames[1].pos[2] += 0.02;
        for (auto& f : frames[1].F) f += rng.unif(-0.2,0.2);
    }
    LoupFConfig cfg{};
    cfg.s1_kind = tc.s1_kind; cfg.s1_regime = tc.s1_regime; cfg.p_dim = tc.p_dim;
    cfg.sw_mode = tc.sw_mode; cfg.coll_on = tc.coll_on; cfg.tail_k = tc.tail_k;
    cfg.basis_r2 = tc.basis_r2; cfg.zbl_on = tc.zbl_on;
    cfg.cutoff_order = tc.cutoff_order;
    cfg.invariant_compression = tc.invariant_compression;
    cfg.tensor_norm = tc.tensor_norm;
    cfg.relay = tc.relay;
    cfg.tensor_rank = tc.tensor_rank;
    cfg.shell_phase = tc.shell_phase;
    cfg.site_rank = tc.site_rank;
    cfg.rotate_channels = tc.rotate_channels;
    cfg.spline_knots = tc.spline_knots;
    cfg.packet_gates = tc.packet_gates;
    cfg.spline_degree = tc.spline_degree;
    cfg.matrix_depth = tc.matrix_depth;
    cfg.bond_joint = tc.bond_joint;
    cfg.scalar_joint = tc.scalar_joint;
    cfg.site_joint = tc.site_joint;
    cfg.angular_transport = tc.angular_transport;
    cfg.ace_backbone = tc.ace_backbone;
    cfg.ace_high = tc.ace_high;
    cfg.pair_context = tc.pair_context;
    cfg.message_pass = tc.message_pass;
    const ZblTable core(cfg.zbl_on,vocab);
    cfg.rc1 = tc.shell_phase==4 ? 5.2 : 3.8; cfg.rc2 = 4.6; cfg.rc_tail = 4.8;
    cfg.warp1 = tc.shell_phase==4 ? 0.5 : tc.shell_phase==3 ? 1.5 : tc.shell_phase ? 7.0 : tc.basis_r2 ? 0.0 : 0.35;
    cfg.warp2 = tc.basis_r2 ? 0.0 : 0.25;
    cfg.k2 = 3; cfg.H1 = 16; cfg.H_exp = 6; // fast exact gradcheck dims
    if (tc.extra_gaunt) { cfg.extra_gaunt=1; cfg.k2=5; }
    if (tc.refine) { cfg.refine=1; cfg.k2=5; }
    if (tc.ordered) { cfg.ordered=tc.ordered; cfg.k2=5; }
    if (tc.chemical_mix) { cfg.chemical_mix=tc.chemical_mix; cfg.k2=5; }
    if (cfg.wide()) { cfg.k2=cfg.max_k2(); cfg.H1=64; cfg.H_exp=16; }
    if (tc.site_rank && tc.s1_kind==1) { cfg.H1=64; cfg.H_exp=16; }
    if (tc.expert_width > 16) cfg.H_exp = tc.expert_width;
    if (tc.private_width) { cfg.H1=64; cfg.private_width=tc.private_width; }
    if (tc.overlap_bank) {
        cfg.H1=64; cfg.overlap_bank=1;
        cfg.route[0]=0x55; cfg.route[1]=0xaa; cfg.route[2]=0x0f;
    }

    for (auto& f : frames) {
        build_frame_neighbors(f, cfg.rc1, cfg.rc2, cfg.tail_k > 0 ? cfg.rc_tail : 0.0);
        precompute_frame_zbl(f, core);
        // Include ZBL in reference targets so residual loss is O(1) without 1e4 cancellation noise in FD
        f.E += f.E_zbl;
        for (int k = 0; k < 3 * f.n; ++k) f.F[k] += f.F_zbl[k];
    }

    LoupFModel<double> model;
    model.init(cfg, vocab, 12345ULL + tc.s1_kind * 100 + tc.s1_regime * 10 + tc.p_dim);
    if(cfg.ace_backbone) {
        // The paired lift deliberately has zero inner gradients. Probe
        // through a nonzero mixer here so the role and gate VJPs are live.
        auto activate=[&](int offset,int channels) {
            std::vector<double> matrix(channels*ace::outputs);
            for(double& v : matrix)v=0.025*rng.normal();
            LFG1_CUDA_CHECK(cudaMemcpy(model.d_P+offset,matrix.data(),matrix.size()*sizeof(double),cudaMemcpyHostToDevice));
        };
        activate(model.cfg.ace_offset(model.cfg.S),ace::channels);
        if(cfg.ace_high)activate(model.cfg.high_offset(model.cfg.S),ace::high_channels);
    }
    if (tc.site_loss) { model.force_sites = 12; model.force_huber = 0.5; }
    if (tc.robust_pressure) model.pressure_huber = 0.05;
    if (tc.paired) model.delta_head = h0;
    model.center_weight = tc.center_weight;

    std::vector<const Frame*> ptrs = {&frames[0], &frames[1]};
    DevBatch<double> batch;
    batch.upload(ptrs, vocab);
    model.fit_standardization(batch);

    // 1. Primal E, F, W6 + Newton's 3rd law check (including asymmetric lmax = {2,3,4}!)
    model.eval_primal(batch, model.d_P, true, false);
    LFG1_CUDA_CHECK(cudaDeviceSynchronize());
    double hE[2] = {}, hW6[12] = {};
    std::vector<double> hF(3 * batch.N);
    LFG1_CUDA_CHECK(cudaMemcpy(hE, model.d_E, 2 * sizeof(double), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(hW6, model.d_W6, 12 * sizeof(double), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(hF.data(), model.d_F, 3 * batch.N * sizeof(double), cudaMemcpyDeviceToHost));

    double n3l_max = 0.0;
    for (int fr_id = 0; fr_id < 2; ++fr_id) {
        int off = (fr_id == 0) ? 0 : frames[0].n;
        int nf = frames[fr_id].n;
        double sx = 0, sy = 0, sz = 0;
        for (int i = 0; i < nf; ++i) {
            sx += hF[3*(off+i)+0]; sy += hF[3*(off+i)+1]; sz += hF[3*(off+i)+2];
        }
        n3l_max = std::max(n3l_max, std::sqrt(sx*sx + sy*sy + sz*sz));
    }

    // 2. Central FD force check on Frame 0 (periodic) & Frame 1 (molecule) + ZBL force FD check
    const double h_pos = 1e-6;
    double fd_F_max = 0.0, fd_zbl_max = 0.0;
    for (int fr_id = 0; fr_id < 2; ++fr_id) {
        int off = (fr_id == 0) ? 0 : frames[0].n;
        for (int i = 0; i < 2; ++i) {
            for (int d = 0; d < 3; ++d) {
                Frame fp = frames[fr_id], fm = frames[fr_id];
                fp.pos[3*i+d] += h_pos; fm.pos[3*i+d] -= h_pos;
                build_frame_neighbors(fp, cfg.rc1, cfg.rc2, cfg.tail_k > 0 ? cfg.rc_tail : 0.0);
                build_frame_neighbors(fm, cfg.rc1, cfg.rc2, cfg.tail_k > 0 ? cfg.rc_tail : 0.0);
                precompute_frame_zbl(fp, core);
                precompute_frame_zbl(fm, core);
                double f_zbl_fd = -(fp.E_zbl - fm.E_zbl) / (2.0 * h_pos);
                fd_zbl_max = std::max(fd_zbl_max, std::fabs(f_zbl_fd - frames[fr_id].F_zbl[3*i+d]) / std::max(1.0, std::fabs(f_zbl_fd)));

                std::vector<const Frame*> p_pair = {&fp, &fm};
                DevBatch<double> bp;
                bp.upload(p_pair, vocab);
                model.eval_primal(bp, model.d_P, false, false);
                LFG1_CUDA_CHECK(cudaDeviceSynchronize());
                double ep[2];
                LFG1_CUDA_CHECK(cudaMemcpy(ep, model.d_E, 2 * sizeof(double), cudaMemcpyDeviceToHost));
                bp.free_all();
                double f_fd = -(ep[0] - ep[1]) / (2.0 * h_pos);
                double f_an = hF[3*(off+i)+d];
                fd_F_max = std::max(fd_F_max, std::fabs(f_fd - f_an) / std::max(1e-6, std::fabs(f_fd)));
            }
        }
    }

    // 3. Central FD Virial check (all 6 symmetric strain components on periodic Frame 0)
    const double h_eps = 1e-6;
    double fd_W_max = 0.0;
    const int v_a[6] = {0, 1, 2, 0, 0, 1};
    const int v_b[6] = {0, 1, 2, 1, 2, 2};
    for (int k = 0; k < 6; ++k) {
        auto make_strained = [&](double eps) {
            Frame fs = frames[0];
            double M[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
            if (v_a[k] == v_b[k]) M[v_a[k]][v_b[k]] += eps;
            else { M[v_a[k]][v_b[k]] += 0.5 * eps; M[v_b[k]][v_a[k]] += 0.5 * eps; }
            for (int r = 0; r < 3; ++r) {
                double c0 = frames[0].cell[3*r+0], c1 = frames[0].cell[3*r+1], c2 = frames[0].cell[3*r+2];
                fs.cell[3*r+0] = M[0][0]*c0 + M[0][1]*c1 + M[0][2]*c2;
                fs.cell[3*r+1] = M[1][0]*c0 + M[1][1]*c1 + M[1][2]*c2;
                fs.cell[3*r+2] = M[2][0]*c0 + M[2][1]*c1 + M[2][2]*c2;
            }
            for (int i = 0; i < fs.n; ++i) {
                double x = frames[0].pos[3*i+0], y = frames[0].pos[3*i+1], z = frames[0].pos[3*i+2];
                fs.pos[3*i+0] = M[0][0]*x + M[0][1]*y + M[0][2]*z;
                fs.pos[3*i+1] = M[1][0]*x + M[1][1]*y + M[1][2]*z;
                fs.pos[3*i+2] = M[2][0]*x + M[2][1]*y + M[2][2]*z;
            }
            build_frame_neighbors(fs, cfg.rc1, cfg.rc2, cfg.tail_k > 0 ? cfg.rc_tail : 0.0);
            return fs;
        };
        Frame fp = make_strained(+h_eps), fm = make_strained(-h_eps);
        std::vector<const Frame*> p_pair = {&fp, &fm};
        DevBatch<double> bp; bp.upload(p_pair, vocab);
        model.eval_primal(bp, model.d_P, false, false);
        LFG1_CUDA_CHECK(cudaDeviceSynchronize());
        double ep[2]; LFG1_CUDA_CHECK(cudaMemcpy(ep, model.d_E, 2 * sizeof(double), cudaMemcpyDeviceToHost));
        bp.free_all();
        double w_fd = (ep[0] - ep[1]) / (2.0 * h_eps);
        double w_an = hW6[k];
        // Note: dE/deps_ab = -sum gx*dx = -W_ab? Wait: let's check sign!
        // Since d_ij = (I + eps) d_ij^0, d(r2)/deps_ab = d_a d_b + d_b d_a.
        // In our kernel: gx = +dE/d(d_x) so dE/deps_xx = +sum gx * dx = +W_xx!
        fd_W_max = std::max(fd_W_max, std::fabs(w_fd - w_an) / std::max(1e-6, std::fabs(w_fd)));
    }

    // 4. O(3) Proper Rotation + Improper Reflection Invariance Check (det Q = -1!)
    double o3_E_max = 0.0, o3_F_max = 0.0;
    {
        double Q[3][3];
        // Build random Householder reflection * rotation (det = -1)
        double u[3] = {0.37, -0.81, 0.455};
        double un = std::sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
        u[0]/=un; u[1]/=un; u[2]/=un;
        double H1[3][3], H2[3][3], H3[3][3];
        for (int a=0;a<3;++a) for (int b=0;b<3;++b) H1[a][b] = (a==b?1.0:0.0) - 2.0*u[a]*u[b];
        double v[3] = {-0.62, 0.24, 0.747};
        double vn = std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); v[0]/=vn; v[1]/=vn; v[2]/=vn;
        for (int a=0;a<3;++a) for (int b=0;b<3;++b) H2[a][b] = (a==b?1.0:0.0) - 2.0*v[a]*v[b];
        double w[3] = {0.51, 0.59, -0.626};
        double wn = std::sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]); w[0]/=wn; w[1]/=wn; w[2]/=wn;
        for (int a=0;a<3;++a) for (int b=0;b<3;++b) H3[a][b] = (a==b?1.0:0.0) - 2.0*w[a]*w[b];
        // Product of 3 reflections has det = -1 (full O(3) improper rotation!)
        double T[3][3] = {};
        for (int a=0;a<3;++a) for (int b=0;b<3;++b) for (int c=0;c<3;++c) T[a][b] += H1[a][c]*H2[c][b];
        for (int a=0;a<3;++a) for (int b=0;b<3;++b) { Q[a][b]=0; for (int c=0;c<3;++c) Q[a][b] += T[a][c]*H3[c][b]; }

        std::vector<Frame> rfr = frames;
        for (auto& f : rfr) {
            if (f.pbc[0]||f.pbc[1]||f.pbc[2]) {
                double oc[9]; std::memcpy(oc, f.cell, sizeof(oc));
                for (int r = 0; r < 3; ++r)
                    for (int a = 0; a < 3; ++a)
                        f.cell[3*r+a] = Q[a][0]*oc[3*r+0] + Q[a][1]*oc[3*r+1] + Q[a][2]*oc[3*r+2];
            }
            for (int i = 0; i < f.n; ++i) {
                double x=f.pos[3*i+0], y=f.pos[3*i+1], z=f.pos[3*i+2];
                f.pos[3*i+0] = Q[0][0]*x + Q[0][1]*y + Q[0][2]*z;
                f.pos[3*i+1] = Q[1][0]*x + Q[1][1]*y + Q[1][2]*z;
                f.pos[3*i+2] = Q[2][0]*x + Q[2][1]*y + Q[2][2]*z;
            }
            build_frame_neighbors(f, cfg.rc1, cfg.rc2, cfg.tail_k > 0 ? cfg.rc_tail : 0.0);
        }
        std::vector<const Frame*> rptrs = {&rfr[0], &rfr[1]};
        DevBatch<double> br; br.upload(rptrs, vocab);
        model.eval_primal(br, model.d_P, true, false);
        LFG1_CUDA_CHECK(cudaDeviceSynchronize());
        double rE[2]; std::vector<double> rF(3 * br.N);
        LFG1_CUDA_CHECK(cudaMemcpy(rE, model.d_E, 2 * sizeof(double), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(rF.data(), model.d_F, 3 * br.N * sizeof(double), cudaMemcpyDeviceToHost));
        br.free_all();
        for (int b = 0; b < 2; ++b) o3_E_max = std::max(o3_E_max, std::fabs(rE[b] - hE[b]));
        for (int i = 0; i < batch.N; ++i) {
            double qf[3];
            for (int a = 0; a < 3; ++a)
                qf[a] = Q[a][0]*hF[3*i+0] + Q[a][1]*hF[3*i+1] + Q[a][2]*hF[3*i+2];
            for (int a = 0; a < 3; ++a) o3_F_max = std::max(o3_F_max, std::fabs(rF[3*i+a] - qf[a]));
        }
    }

    // 5. Exhaustive Parameter Gradient FD Check across EVERY parameter group on combined E + F + S loss!
    const double wE = tc.paired ? 0.0 : 1.0, wF = 1.0, wS = wE;
    double loss0 = model.forward_backward_loss(batch, wE, wF, wS, true);
    if (tc.paired) {
        // Independent double reference, including subtraction of both ZBL cores.
        const int n = frames[0].n;
        double expected = 0;
        for (int i=0; i<n; ++i) {
            double sq = 0;
            for (int j=3*i; j<3*i+3; ++j) {
                double d = (hF[j]-hF[3*n+j] - (frames[0].F[j]-frames[1].F[j])
                            + (frames[0].F_zbl[j]-frames[1].F_zbl[j])) * 0.5;
                sq += d*d;
                double center = hF[j] - frames[0].F[j] + frames[0].F_zbl[j] - d;
                expected += tc.center_weight*center*center;
            }
            double h = model.force_huber;
            expected += h ? 6*h*(std::sqrt(h*h + sq/3)-h) : sq;
        }
        expected *= 2.0/(3*(model.force_sites ? model.force_sites : n));
        if (!(expected>0 && std::abs(loss0-expected)<1e-11)) {
            std::fprintf(stderr,"FAIL paired force projection %.12g vs %.12g\n",loss0,expected);
            return false;
        }
    }
    std::vector<double> hP(model.cfg.off.total), hG(model.cfg.off.total);
    LFG1_CUDA_CHECK(cudaMemcpy(hP.data(), model.d_P, hP.size() * sizeof(double), cudaMemcpyDeviceToHost));
    LFG1_CUDA_CHECK(cudaMemcpy(hG.data(), model.d_gP, hG.size() * sizeof(double), cudaMemcpyDeviceToHost));

    // Helper: evaluate scalar loss L(P) purely via primal eval
    auto eval_loss_only = [&]() -> double {
        model.eval_primal(batch, model.d_P, true, false);
        LFG1_CUDA_CHECK(cudaMemset(model.d_loss, 0, sizeof(double)));
        int nt = std::max(batch.B, batch.N);
        k_g1_loss_and_seeds<double><<<(nt + 127) / 128, 128>>>(
            batch.B, batch.N, wE, wF, wS,
            batch.fr_n, batch.fr_hasE, batch.fr_hasF, batch.fr_hasS,
            batch.fr_w, batch.fr_vol, model.d_E, batch.fr_Eref, model.d_W6, batch.fr_Sref,
            batch.atom_fr, model.d_F, batch.at_Fref, model.d_loss, model.d_hatEd, model.d_u_at, model.d_U_fr,
            model.force_sites, model.force_huber, model.pressure_huber, batch.fr_hd, model.delta_head, model.center_weight,
            model.objective, batch.labels());
        double L = 0.0;
        LFG1_CUDA_CHECK(cudaMemcpy(&L, model.d_loss, sizeof(double), cudaMemcpyDeviceToHost));
        return L;
    };

    // Sample 2 indices from EVERY active parameter group!
    struct PGroup { const char* name; int off; int cnt; };
    const auto& C = model.cfg;
    const auto& O = C.off;
    std::vector<PGroup> groups;
    if (C.s1_regime == 0) groups.push_back({"W_rad1", O.W_rad1, C.n_pairs * C.RTOT * G1_NB});
    else {
        groups.push_back({"W_basis1", O.W_basis1, G1_N_BASIS1 * C.radial_width()});
        groups.push_back({"M_mix1", O.M_mix1, C.RTOT * G1_N_BASIS1});
        if (C.s1_regime == 1) groups.push_back({"G_pair1", O.G_pair1, C.n_pairs * G1_N_BASIS1});
        else                  groups.push_back({"psi1", O.psi1, C.S * G1_RANK_FACT * G1_N_BASIS1});
    }
    groups.push_back({"ez", O.ez, C.S * C.CG});
    if (C.refine) groups.push_back({"refine", C.refine_offset(0), C.S*8});
    if (C.relay) groups.push_back({"relay", C.relay_offset(0), C.S*C.relay_stride()});
    if (C.site_joint) {
        const int base=C.site_joint_offset();
        for(int k=0;k<4;++k)groups.push_back({"site_feedback",base+k,1});
        for(int k=0;k<12;++k)groups.push_back({"site_projection",base+4+80*k,80});
    }
    if (C.ace_backbone) {
        for(int r=0;r<ace::K;++r) {
            int off=C.ace_offset()+r*ace::width;
            for(int j=0;j<4;++j)groups.push_back({"ace_angular",off+6*j,6});
            groups.push_back({"ace_gate",off+24,10});
            groups.push_back({"ace_mixer",C.ace_offset(C.S)+r*ace::features*ace::outputs,ace::features*ace::outputs});
        }
    }
    if(C.ace_high) {
        for(int r=0;r<ace_high::K;++r) {
            // Only the lmax=4 central species can exercise all six roles.
            const int start=r*ace_high::width;
            int k=0;
            for(int n : {6,6,6,4,2,10}) {
                for(int sp : {s0,s1,s2}) {
                    int off=C.high_offset(sp)+start+k;
                    bool active=false;
                    for(int j=0;j<n;++j)active|=hG[off+j]!=0;
                    if(active!=(sp!=s0 && (sp!=s1 || k!=22))) {
                        std::fprintf(stderr,"[FAIL] ACE high role %d rank %d unexpected activity for lmax=%d\n",
                                     k,r,C.sp_lmax[sp]);
                        return false;
                    }
                    if(active)groups.push_back({"high_role",off,n});
                }
                k+=n;
            }
            groups.push_back({"high_mixer",C.high_offset(C.S)+r*ace_high::features*ace::outputs,ace_high::features*ace::outputs});
        }
    }
    if (C.tensor_rank) groups.push_back({"pooled", C.pooled_offset(0), C.S*C.pooled_stride()});
    if (C.angular_transport) {
        for(int r=0;r<2;++r) {
            for(int j=0;j<5;++j)groups.push_back({"angular_role_gain",C.angular_offset(0)+20*r+4*j,4});
            for(int k=0;k<8;++k)groups.push_back({"angular_radial",C.angular_offset(C.S)+8*r+k,1});
        }
    }
    if (C.rotate_channels) groups.push_back({"rotor",C.rotor_offset(0),C.S*C.rotor_size});
    for (int l=0;l<C.matrix_depth;++l)
        groups.push_back({"compact",C.matrix_offset(0)+l*C.matrix_layer,C.matrix_layer});
    if (C.site_rank) {
        groups.push_back({"site_A",C.site_A(0),C.S*C.D_in1*C.site_rank});
        if (!C.direct_site()) groups.push_back({"site_B",C.site_B(0),C.S*C.H1*C.site_rank});
    }
    if (C.ordered) groups.push_back({"ordered", C.order_offset(0), C.order_size()});
    if (C.chemical_mix) for (int l=0;l<C.mix_terms();++l)
        groups.push_back({"chemical_mix",C.mix_offset(0,l),2*C.S*C.mix_size()});
    if (C.free_pairs()) groups.push_back({"directed_filters",C.pair_offset(0,0),C.pair_weights()});
    if (C.chemical_mix==2) groups.push_back({"second_shapes",C.second_offset(0),C.S*4*G1_NB});
    groups.push_back({"Pv1", O.Pv1, C.S * (C.R1 * C.CG) * C.K1});
    groups.push_back({"Pq1", O.Pq1, C.S * (C.R2 * C.CG) * C.K2});
    groups.push_back({"Po1", O.Po1, C.S * (C.R3 * C.CG) * C.K3});
    groups.push_back({"Ph1", O.Ph1, C.S * (C.R4 * C.CG) * C.K4});
    groups.push_back({"W1", O.W1, C.D_in1 * (C.H1-C.private_width)});
    if (C.overlap_bank)
        groups.push_back({"W1_twin",O.W1+C.D_in1*64,C.D_in1*64});
    if (C.private_width)
        groups.push_back({"W1_private", O.W1+C.D_in1*(C.H1-C.private_width), C.D_in1*C.S*C.private_width});
    groups.push_back({"b1", O.b1, C.S * C.H1});
    groups.push_back({"W_exp", O.W_exp, C.S * C.H1 * C.H_exp});
    groups.push_back({"b_exp", O.b_exp, C.S * C.H_exp});
    groups.push_back({"u_exp", O.u_exp, C.S * C.H_exp});
    groups.push_back({"u_head", O.u_head, C.n_heads * C.S * C.H1});
    if (C.p_dim > 0) {
        groups.push_back({"W_xs", O.W_xs, C.S * (C.H1 + C.R0 * C.CG) * C.n0});
        groups.push_back({"b_xs", O.b_xs, C.S * C.n0});
        groups.push_back({"W_xv", O.W_xv, C.S * 2 * C.K1});
        groups.push_back({"W_gv", O.W_gv, C.S * C.H1 * 2 * C.gate_copies()});
        if (C.has_q) {
            groups.push_back({"W_xq", O.W_xq, C.S * C.K2});
            groups.push_back({"W_gq", O.W_gq, C.S * C.H1 * C.gate_copies()});
        }
        if (C.sw_mode > 0) {
            groups.push_back({"W_sw", O.W_sw, C.S * C.H1});
            groups.push_back({"b_sw", O.b_sw, C.S});
        }
        groups.push_back({"theta_tm", O.theta_tm, C.message_pass==8 ? 64 : C.n_tm});
        for (int j=0;j<C.joint_size();++j)
            groups.push_back({"joint",C.joint_offset()+j,1});
        if (C.message_pass==8) groups.push_back({"attention", O.theta_tm+64,32});
        if (C.message_size()) groups.push_back({"message",C.message_offset(),C.message_size()});
        if (C.pair_context & loup_f::B2P_AXIAL)
            groups.push_back({"axial", O.theta_tm+loup_f::B2P_BASE_PARAMS, 2});
        if (C.s1_regime == 0) groups.push_back({"W_rad2", O.W_rad2, C.n_pairs * 4 * G1_NB});
        else {
            groups.push_back({"W_basis2", O.W_basis2, C.filters2() * G1_NB});
            if (C.split_transport()) {
                groups.push_back({"transport_basis",O.W_basis2+C.transport_shift(),4*G1_NB});
                groups.push_back({"transport_gates",O.G_pair2+C.transport_shift(),4*C.n_pairs});
            }
            if (C.s1_regime == 1) groups.push_back({"G_pair2", O.G_pair2, C.n_pairs * C.filters2()});
            else                  groups.push_back({"psi2", O.psi2, C.S * G1_RANK_FACT * 4});
        }
        if (C.coll_on) {
            groups.push_back({"chi", O.chi, C.S});
            groups.push_back({"W_coll", O.W_coll, (C.s1_regime == 0 ? C.n_pairs : 1) * G1_NB});
            if (C.s1_regime > 0) groups.push_back({"G_coll", O.G_coll, (C.s1_regime == 1) ? C.n_pairs : (C.S * G1_RANK_FACT)});
        }
    }
    if (C.tail_k > 0) groups.push_back({"W_tail", O.W_tail, C.n_pairs * C.tail_k});

    double fd_P_max = 0.0, fd_P_abs = 0.0;
    std::string worst_grp = "none";
    for (const auto& g : groups) {
        if (g.cnt <= 0) continue;
        // Pick up to 2 indices with largest |g_an| in this group (so we test truly active params, not near-zero k=7 tails!)
        int best0 = g.off, best1 = g.off;
        for (int k = 0; k < g.cnt; ++k) {
            if (std::fabs(hG[g.off + k]) > std::fabs(hG[best0])) { best1 = best0; best0 = g.off + k; }
            else if (std::fabs(hG[g.off + k]) > std::fabs(hG[best1]) && (g.off + k) != best0) best1 = g.off + k;
        }
        int idxs[2] = {best0, best1};
        int n_samp = (best1 != best0) ? 2 : 1;
        for (int s = 0; s < n_samp; ++s) {
            int idx = idxs[s];
            // Tiny normalized feedback slopes otherwise change the summed
            // synthetic loss by ~1e-10. Keep the same error denominator and
            // tolerance, but resolve those central differences above roundoff.
            const double h_p = (C.site_joint || C.angular_transport) && idx >= C.site_joint_offset() ? 3e-5 : 3e-6;
            double orig = hP[idx];
            double vp = orig + h_p, vm = orig - h_p;
            LFG1_CUDA_CHECK(cudaMemcpy(model.d_P + idx, &vp, sizeof(double), cudaMemcpyHostToDevice));
            double Lp = eval_loss_only();
            LFG1_CUDA_CHECK(cudaMemcpy(model.d_P + idx, &vm, sizeof(double), cudaMemcpyHostToDevice));
            double Lm = eval_loss_only();
            LFG1_CUDA_CHECK(cudaMemcpy(model.d_P + idx, &orig, sizeof(double), cudaMemcpyHostToDevice));
            double g_fd = (Lp - Lm) / (2.0 * h_p);
            double g_an = hG[idx];
            double aerr = std::fabs(g_fd - g_an);
            double rerr = aerr / std::max(1e-4, std::fabs(g_fd));
            if (rerr > fd_P_max) { fd_P_max = rerr; fd_P_abs = aerr; worst_grp = g.name; }
        }
    }

    bool ok = (fd_F_max < 1e-6 && fd_W_max < 1e-6 && fd_P_max < 1e-6 && fd_zbl_max < 1e-6 &&
               n3l_max < 1e-13 && o3_E_max < 1e-12 && o3_F_max < 1e-12);
    std::printf("[%s] %-26s FD_F=%.2e FD_W=%.2e FD_P=%.2e(abs=%.1e,%s) ZBL=%.2e N3L=%.2e O3_E=%.2e O3_F=%.2e\n",
                ok ? "PASS" : "FAIL", tc.name, fd_F_max, fd_W_max, fd_P_max, fd_P_abs, worst_grp.c_str(),
                fd_zbl_max, n3l_max, o3_E_max, o3_F_max);
    if (tc.paired) return ok;
    if (tc.site_loss || tc.robust_pressure) {
        ok &= check_fp32_edge_gradients(cfg, vocab, frames, 5, tc.site_loss, tc.robust_pressure);
    } else if (cfg.wide()) {
        ok &= check_fp32_edge_gradients(cfg,vocab,frames,cfg.k2);
    } else if (tc.refine || tc.ordered || tc.chemical_mix || !tc.p_dim) {
        if (tc.s1_kind == 1 && tc.s1_regime == 1)
            for (int k2 : {4,5}) ok &= check_fp32_edge_gradients(cfg,vocab,frames,k2);
    } else if (tc.s1_kind == 1 && tc.s1_regime == 1 && tc.p_dim == 14) {
        for (int k2 = tc.extra_gaunt || tc.expert_width == 160 ? 5 : 3; k2 <= 6; ++k2)
            ok &= check_fp32_edge_gradients(cfg, vocab, frames, k2);
        if (!tc.extra_gaunt) {
            for (int kind : {0, 2}) {
                cfg.s1_kind = kind;
                ok &= check_fp32_edge_gradients(cfg, vocab, frames, 5);
            }
        } else {
            cfg.H_exp = 32;
            ok &= check_fp32_edge_gradients(cfg, vocab, frames, 5);
        }
    }
    batch.free_all();
    return ok;
}

static int run_all_gradchecks() {
    std::printf("=== Loup-F v2 Gate 1 Exhaustive FP64 Gradcheck + O(3) + Newton-III Suite ===\n");
    std::vector<GradCheckCase> cases = {
        {"S1-A RegA P14 prod+coll",   0, 0, 14, SW_PROD,  1, 6, 1, 1},
        {"S1-B RegB-Gate P8 arith",   1, 1,  8, SW_ARITH, 0, 4, 1, 1},
        {"S1-B RegB-Gate P14 ZBL2",   1, 1, 14, SW_ARITH, 0, 0, 1, 2},
        {"S1-B vector site loss",     1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 0, true},
        {"S1-B robust pressure",      1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, true},
        {"S1-B local",                1, 1,  0, SW_NONE,  0, 0, 1, 2},
        {"S1-B refined local",        1, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 1},
        {"S1-B refined P14",          1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 1},
        {"S1-B ordered local",        1, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1},
        {"S1-B ordered P14",          1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1},
        {"S1-B chemical local",       1, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 0, false, false, true},
        {"S1-B chemical P14",         1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, true},
        {"S1-B chemical C4 local",    1, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, true, 4},
        {"S1-B chemical C4 P14",      1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, true, 4},
        {"S1-B chemical both P14",    1, 1, 14, SW_PROD,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 2},
        {"S1-B rank eight local",     1, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 3},
        {"S1-B rank eight P14",       1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 3},
        {"S1-E compact local",        4, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 0, false, false, 4},
        {"S1-E compact P14",          4, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4},
        {"S1-D wide local",           3, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 0, false, false, 4},
        {"S1-D wide P14",             3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4},
        {"S1-D static transport",     3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 5, 0, 1, false, false, 4},
        {"S1-D cross Gram",           3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 1, false, false, 4},
        {"S1-D cross Gram product",   3, 1, 14, SW_PROD,  0, 0, 0, 2, 0, 0, 0, 16, 0, 9, 0, 2, false, false, 4},
        {"S1-D scalar Relay",         3, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 1},
        {"S1-D polar Relay",          3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 4, 2, false, 0, 0, 0, 2},
        {"S1-D pooled local",         3, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 0, false, false, 4, 2, false, 0, 0, 0, 0, 4},
        {"S1-D pooled P14",           3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 8},
        {"S1-D shell phase",          3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 1},
        {"S1-D chemical phase",       3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 2},
        {"S1-D bounded pair warp",    3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 3, 8},
        {"S1-D pair support",         3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4},
        {"S1-D pair transport",       3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16},
        {"S1-D split transport",      3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0,11, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16},
        {"S1-D split product",        3, 1, 14, SW_PROD,  0, 0, 0, 2, 0, 0, 0, 16, 0,11, 0, 2, false, false, 4},
        {"S1-D rotor local",          3, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0,  0, 1},
        {"S1-D rotor adaptive",       3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 1},
        {"S1-D spline P14",           3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16},
        {"S1-D bond joint P14",       3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 3, 0, 1},
        {"S1-D scalar joint P14",     3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 3, 0, 0, 1},
        {"S1-D site joint P14",       3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 3, 0, 0, 0, 1},
        {"S1-D angular transport",    3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 3, 0, 0, 0, 0, 1},
        {"S1-D ACE backbone",         3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 3, 0, 0, 0, 1, 0, 1},
        {"S1-D ACE high",             3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 3, 0, 0, 0, 1, 0, 1, 1},
        {"S1-D spline adaptive",      3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16},
        {"S1-D copy gates P14",       3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 1},
        {"S1-D copy gates adaptive",  3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 1},
        {"S1-D quintic P14",          3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 5},
        {"S1-D quintic adaptive",     3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 1, 5},
        {"S1-D matrix P14",           3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 3, 2},
        {"S1-D matrix adaptive",      3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 5, 2},
        {"S1-D matrix local",         3, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 3, 1},
        {"S1-F cubic P14",            5, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16},
        {"S1-F quintic adaptive",     5, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16, 0, 5},
        {"S1-F cubic local",          5, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 4, 16, 0, 16},
        {"S1-D elemental site",       3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 8},
        {"S1-D shell site",           3, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 2, 8},
        {"S1-D site rank16",          3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 2, 16},
        {"S1-D site rank32",          3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 32},
        {"S1-D site direct",          3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 64},
        {"S1-D site + transport",    3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 5, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 8},
        {"S1-D site + cross Gram",   3, 1, 14, SW_PROD,  0, 0, 1, 2, 0, 0, 0, 16, 0, 9, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 16},
        {"S1-D field energy",         3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0,10, 0, 1, false, false, 4},
        {"S1-D field direct",         3, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0,10, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 64},
        {"S1-B elemental site",       1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 8},
        {"S1-B site rank16",          1, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 16},
        {"S1-B site rank32",          1, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 32},
        {"S1-B site direct",          1, 1,  0, SW_NONE,  0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 0, 0, 0, 0, 64},
        {"S1-B asymmetric local",     1, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 0, false, false, 4},
        {"S1-B asymmetric P14",       1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 4},
        {"S1-B asymmetric transport", 1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 7, 0, 1, false, false, 4},
        {"S1-B asymmetric attention", 1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 8, 0, 2, false, false, 4},
        {"S1-B chemical roles local", 1, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 0, false, false, 5},
        {"S1-B chemical roles P14",   1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 5},
        {"S1-B free filters local",   1, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 0, false, false, 6},
        {"S1-B free filters P14",     1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 6},
        {"S1-B tensor norm local",    1, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 4, 2, false, 0, 0, 16},
        {"S1-B tensor norm P14",      1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2, false, false, 4, 2, false, 0, 0, 1},
        {"S1-B compressed local",     1, 1,  0, SW_NONE,  0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 1, 4, false, 0, 1},
        {"S1-B compressed P14",       1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 3, 2, false, 0, .25},
        {"S1-B displacement delta",   1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 1, 2, true},
        {"S1-B delta site Huber",     1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, true, false, 1, 2, true},
        {"S1-B centered contrast",    1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 1, 2, true, .001},
        {"S1-B paired full weight",   1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 1, false, false, 1, 2, true, 1.0},
        {"S1-B DFT sender P14",       1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 0, 0, 2},
        {"S1-B RegB P14 48+16",       1, 1, 14, SW_ARITH, 0, 0, 1, 2, 16},
        {"S1-B RegB P14 64/128",      1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 1},
        {"S1-B RegB cross-radial",    1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 1},
        {"S1-B RegB wide dense",      1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 32},
        {"S1-B RegB 160 per Z",       1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 160},
        {"S1-B RegB chemical",        1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 1},
        {"S1-B RegB axial",           1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 2},
        {"S1-B RegB chemical+axial",  1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 3},
        {"S1-B message unit",         1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 1},
        {"S1-B message raw",          1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 2},
        {"S1-B message even",         1, 1, 14, SW_PROD,  0, 0, 1, 2, 0, 0, 0, 16, 0, 3},
        {"S1-B message bounded",      1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 4},
        {"S1-B tensor transport",     1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 5},
        {"S1-B radial bank",          1, 1, 14, SW_ARITH, 0, 0, 0, 2, 0, 0, 0, 16, 0, 6},
        {"S1-B radial chemistry",     1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 7},
        {"S1-B ordered radial",       1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 7, 0, 1},
        {"S1-B axial attention",      1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 8},
        {"S1-B DFT attention",        1, 1, 14, SW_ARITH, 0, 0, 1, 2, 0, 0, 0, 16, 0, 8, 0, 2},
        {"S1-C RegB-Fact P16 prod+c", 2, 2, 16, SW_PROD,  1, 6, 0, 1},
        {"S1-A RegB-Fact P14 arith",  0, 2, 14, SW_ARITH, 1, 0, 0, 1},
        {"S1-B RegA S1-only+tail",    1, 0,  0, SW_NONE,  0, 6, 1, 1},
    };
    bool all_ok = true;
    for (const auto& tc : cases) all_ok &= run_single_gradcheck(tc);
    std::printf("Gate 1 FP64 Gradcheck OVERALL: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
#endif

// ============================================================================
// 3. Main Trainer Driver
// ============================================================================
struct TrainOpts {
    bool gradcheck = false;
    bool smoke = false;
    bool selftest = false;
    bool timing = false;   // opt-in wall-time prints (OFF by default: local timings are meaningless)
    bool help = false;
    bool check_gate0a = false;
    std::vector<std::pair<std::string, std::string>> train_heads; // (head_name, path), repeatable incl. same head
    std::vector<std::pair<std::string, std::string>> valid_heads;
    std::vector<std::pair<std::string, std::string>> test_heads;
    std::map<std::string, double> head_weights;                    // head_name -> weight (exactly once, x frame weight)
    std::string mask_train_head;                                  // omit gradients, preserve batches and normalization
    std::map<std::string, std::string> init_head_map;              // --init-head dst=src (explicit new-head clone)
    std::map<int, int> lmax_overrides;
    std::set<std::string> explicit_flags;                          // canonical flag names seen on the CLI

    LoupFConfig cfg{};
    double scale_override = -1.0; // <= 0 -> auto = train force RMS
    double pair_noise = 1.0;
    int pair_basis = 0;
    double unary_weight = 1.0;
    int epochs = 30;
    int epoch_samples = 0; // 0 uses all available training frames
    std::string low_head, tail_head;
    int replay = 0, protect = 0;
    std::string parent_draw;
    int parent_anchor = 0, parent_period = 0;
    int batch_size = 4;
    int eval_every = 0; // 0 -> auto (~5 prints)
    int data_threads = 1;
    bool skip_train_eval = false;
    double lr = 1e-2;
    double lr_final = 1e-4;
    double beta1 = 0.995;
    double beta2 = 0.995;
    double ema_decay = 0.98;
    double soap_lr_mult = 1.5;
    int soap_refresh = 10;
    double wd = 0.0;
    double wE = 1.0, wF = 20.0, wS = 5.0;
    Objective objective;
    bool init_only = false;
    int save_epoch = 0;
    int force_sites = 0;
    double force_huber = 0;
    std::string paired_head;
    bool paired_delta = false;
    bool paired_control = false;
    bool keep_replay_e0 = false;
    double center_weight = 0;
    double pressure_huber = 0;
    uint64_t seed = 42;
    uint64_t draw_seed = 0;
    bool active_caution = false;
    bool active_soap = false;
    bool soap_guard = false;
    bool soap_center = false;
    bool soap_audit = false;
    std::string save_ckpt;
    std::string save_epochs;
    std::string save_best;
    std::string load_ckpt;
    std::string init_trunk;
};

// (split_kv removed: named CLI arguments are parsed strictly by parse_cli below.)

// ============================================================================
// 3a. Strict CLI parsing / validation (unknown flags, missing values, bad
//     numbers and invalid combinations are hard errors — never silent defaults)
// ============================================================================
static void print_usage(FILE* out) {
    std::fprintf(out,
        "Loup-F Gate 1 trainer (native CUDA, blocked SOAP). Modes are mutually exclusive where noted.\n"
        "  --gradcheck                       FP64 gradcheck suite (FP64 binary only; no other flags)\n"
        "  --selftest                        Targeted regressions (no other flags)\n"
        "  --smoke                           Synthetic smoke data (only mode using synthetic data;\n"
        "                                    no dataset/load/init flags allowed)\n"
        "  --train-head  NAME=PATH           Training ExtXYZ (repeatable; same NAME may repeat per file)\n"
        "  --valid-head  NAME=PATH           Validation ExtXYZ (repeatable)\n"
        "  --test-head   NAME=PATH           Test ExtXYZ (repeatable)\n"
        "  --head-weight NAME=W              Per-head loss weight, finite >0 (x header frame weight, exactly once)\n"
        "  --mask-train-head NAME            Full-shuffle control: zero one TRAIN loss after fitting input statistics\n"
        "  --init-head   DST=SRC             With --init-trunk: clone SRC head weights into new head DST\n"
        "  --load-ckpt   PATH                Load checkpoint BEFORE reading datasets (its vocab+geometry govern).\n"
        "                                    Eval-only unless --epochs N>0 explicit (then resume training)\n"
        "  --ace-backbone 1                 Grow V42 epoch-zero on training load only; use the matching --seed.\n"
        "  --ace-high 1                     With --ace-backbone 1, add the V45 degree-3/4 product bank.\n"
        "  --mirap-s 1                      Standalone V46; fresh MIRAP-S from V42 epoch-zero vocabulary/E0 only.\n"
        "  --mirap-m 1                      Standalone V47; fresh MIRAP-M from V42 epoch-zero vocabulary/E0 only.\n"
        "  --facto-s 1                      Standalone V48; FACTO-S reconstruction from V42 epoch-zero vocabulary/E0 only.\n"
        "  --f4 A..H                        Standalone V49 Cavity (G full), centered SOAP. Fresh TRAIN or V42 epoch-zero metadata/E0.\n"
        "                                    Omit --f4 to evaluate or continue an existing V49 checkpoint.\n"
        "  --init-trunk  PATH                Transfer by Z/head-name into dataset-defined target vocab\n"
        "  --save-ckpt   PATH                Save final (live+EMA) checkpoint at end of training\n"
        "  --save-epochs PREFIX              With --eval-every 1, save PREFIX<epoch>.loupf incl. 0\n"
        "  --save-epoch N                    Limit --save-epochs to 0 and evaluation epoch N\n"
        "  --init-only                       Fresh TRAIN-only V42 anchor in --save-ckpt, zero updates\n"
        "  --save-best   PATH                Save best-valid-EMA checkpoint whenever valid F improves (needs --valid-head)\n"
        "  --check-gate0a-parity             Gate0A FP16-LUT parity check (p_dim=14, sw prod/arith only; failure is fatal)\n"
        "  --timing                          Opt-in wall-time prints (off by default)\n"
        "  --data-threads N                  CPU threads for parsing and neighbor/ZBL setup (default 1)\n"
        "Architecture/geometry (rejected with --load-ckpt; --scale also rejected with --init-trunk):\n"
        "  --s1-kind 0|1|2|3|4|5  --s1-regime 0|1|2  --p-dim 0|8|14|16  --sw-mode 0|1|2  --coll 0|1\n"
        "    5: S1-F (10,8,8,4,2), --k2 8 --shell-phase 4 --spline-knots 16 and the S1-D readout.\n"
        "    3: S1-D (10,6,6,4,2), 4: S1-E (7,6,5,4,2); Reg1, --k2 6 --chemical-mix 4 --H1 64 --H-exp 16.\n"
        "  --tail-k 0..8  --tail-rc R  --basis-r2 0|1  --warp1 X  --warp2 X\n"
        "  --zbl 0|1|2  Off, legacy (default), shifted C2 (V4; permits 1->2 --init-trunk refit)\n"
        "  --rc1 R  --rc2 R  --k2 1..6|8  --H1 1..64  --H-exp N  --freeze-s1 0|1  --lmax-z Z=L (L in {2,3,4})\n"
        "  --private-width 0|16              Element-private W1 columns (16 requires H1=64; default 0).\n"
        "  --overlap-bank 0|1               Learn eight paired W1 block routes (64/128; FP32 S1-B P14 warp).\n"
        "  --extra-gaunt 0|1                Add nine cross-radial invariants (S1-B, k2>=5, shared W1).\n"
        "  --refine 0|1                     Refine four local vector/tensor channels before scalar compression.\n"
        "  --chemical-mix 0..6              1: rank-two S1. 2: also P14 element shapes. 3: rank-eight S1. 4: asymmetric. 5: directed main effects. 6: free directed filters (2-6 require C2).\n"
        "                                  With mixing 4, S1-B supports ordered messages 7|8; S1-D supports 5|9.\n"
        "  --cutoff-order 2|4               Smoothness of learned radial envelopes (4 requires --chemical-mix 1).\n"
        "  --invariant-compression C        0 (off) to 1: smooth square-root tails after standardization (requires chemical mixing).\n"
        "  --tensor-norm C                  0 (off) to 16: smooth channel RMS before Gram and packet (--chemical-mix 4, no message pass).\n"
        "  --relay 0..2                     S1-D only: scalar (1) or polar (2) transport before site contraction.\n"
        "  --tensor-rank 0|4|8              S1-D only: rank of local cross-radial tensor products instead of Relay.\n"
        "  --shell-phase 0..4               S1-D r2: original, fixed/chemical quartic odds, bounded pair warp or pair cutoff.\n"
        "  --site-rank 0|8|16|32|64         S1-B k2=4/5 or S1-D/F: elemental first layer (64: full additive matrix).\n"
        "  --rotate-channels 0|1            S1-D: scalar-conditioned radial rotations before contraction.\n"
        "  --matrix-depth 0|1|2             S1-D spline: alternating compact products before contraction.\n"
        "  --bond-joint 0|1                 V35 P14: gated rank-2 joint in the reciprocal pass.\n"
        "  --scalar-joint 0|1               V35 P14: nonlinear scalar products instead of --bond-joint.\n"
        "  --site-joint 0|1                 V35: refine 80 site inputs before P14, exclusive with both P14 joints.\n"
        "  --angular-transport 0|1          V35: exchange polar and STF moments before contractions, instead of joints.\n"
        "  --spline-knots 0|16              S1-D/F pair support: cardinal spline in place of S1 Chebyshev coefficients.\n"
        "  --spline-degree 3|5              With --spline-knots 16: cubic (default) or quintic; same C2 envelope.\n"
        "  --packet-gates 0|1               With --spline-knots 16 gate each angular copy before P14 compression.\n"
        "  --ordered 0|1|2                  Ordered radial factors: 1 shared sender, 2 DFT-head-specific sender.\n"
        "  --pair-context 0|1|2|3           P14: 0 baseline, 1 chemical gates, 2 axial transfer, 3 both.\n"
        "  --message-pass 0..11             P14: off, unit, d/rc2, even only, bounded unit, tensor transport,\n"
        "                                   radial bank, +coordination, +attention (6-8 replace B2; sw-mode 2),\n"
        "                                   9 cross-Gram transport, 10 field energy (replaces B2, sw-mode 2).\n"
        "                                   11 cross-Gram transport with separate message and energy filters.\n"
        "                                   S1-D: 0, 5, 9, 10 or 11; messages exclude Relay and pooled rank.\n"
        "  --epoch-samples N                TRAIN draws per epoch (default all, no replay unless requested).\n"
        "  --balance-low NAME=N             Include all NAME, replay N distinct frames with >=half |F| <0.5 eV/A.\n"
        "  --protect-tail NAME=N            With --balance-low, include the last N frames of another TRAIN head.\n"
        "  --parent-draw base|rotate         Cycle distinct OMat TRAIN parents, with G-only or all anchored rows.\n"
        "  --parent-anchor N                 First N ordinary OMat rows authorize the parent set.\n"
        "  --parent-period N                 Repeat parent/replay/mix slots every N epochs, not config cursors.\n"
        "Training:\n"
        "  --epochs N  --batch N  --eval-every N  --lr X  --lr-final X  --beta1 X  --beta2 X  --ema X\n"
        "  --skip-train-eval                Report loss and validation per head without rescoring TRAIN (needs --valid-head)\n"
        "  --soap-lr-mult X  --soap-refresh N  --wd X  --wE X  --wF X  --wS X  --seed N  --scale X\n"
        "  --draw-seed N                     Shuffle seed only; defaults to --seed\n"
        "  --active-caution                  Normalize cautious Adam by nonzero gradient count\n"
        "  --active-soap                     Suppress momentum-only steps on zero-gradient SOAP matrices\n"
        "  --soap-guard                      Bound normalized SOAP coordinates by one (equal betas only)\n"
        "  --soap-center                     Track centered variance in each SOAP direction (equal betas only)\n"
        "  --soap-audit                      Report pre-guard excesses at validation boundaries (equal betas only)\n"
        "  --unary-weight X  Multiply TRAIN loss for single-element structures after fitting E0 (default 1)\n"
        "  --loss-shape squared|absolute     E and Voigt components; forces: norm^2/3 or norm\n"
        "  --stress-unit stress|virial-atom  Divide the six virial errors by volume or atom count\n"
        "  --force-reduction frame|atoms     atoms: B times labelled means (E,W frames; F atoms)\n"
        "  --force-sites N                   In frame mode divide force sum by N (0: actual sites)\n"
        "  --paired-forces NAME=delta|absolute|control   Group displacement pairs on one TRAIN head; even batch\n"
        "  --keep-replay-e0  With --init-trunk, keep energy offsets on unchanged heads, not clones\n"
        "  --pair-center-weight C   Retain 0..1 of the pair-mean squared error in delta mode (default 0)\n"
        "  --force-huber X   Site vector pseudo-Huber scale in eV/A RMS (0: squared error)\n"
        "  --pressure-huber X   Hydrostatic pseudo-Huber scale in eV/A^3 (0: squared error)\n"
        "  --pair-noise X    Fresh --s1-regime 1 only: pair gate noise fraction [0,1] (default 1)\n"
        "  --pair-basis N    Train Reg1 S1 and S2 pair gates: 0 independent, 1 periodic families, 2 shuffled families\n"
        "Hybrid protocol (exact commands + caveats in README.md):\n"
        "  Stage A: --train-head teacher=<file> ... --valid-head teacher=<file> ... --save-ckpt stageA.loupf\n"
        "  Stage B: --train-head dft=<file> --valid-head dft=<file> --init-trunk stageA.loupf --init-head dft=teacher\n"
        "           (optionally + --train-head teacher=<file> --head-weight teacher=0.15; no teacher val needed)\n");
}

static bool parse_cli(int argc, char** argv, TrainOpts& opt, std::string& err) {
    int i = 1;
    std::string cur;
    auto fail = [&](const std::string& m) -> bool { err = m; return false; };
    auto mark = [&](const char* name) -> bool {
        if (opt.explicit_flags.count(name)) { err = std::string("duplicate flag --") + name; return false; }
        opt.explicit_flags.insert(name);
        return true;
    };
    auto take_value = [&]() -> const char* {
        if (i + 1 >= argc) { err = "missing value for " + cur; return nullptr; }
        const char* v = argv[i + 1];
        if (std::strncmp(v, "--", 2) == 0) {
            err = "missing value for " + cur + " (next token '" + v + "' looks like a flag)";
            return nullptr;
        }
        ++i;
        return v;
    };
    auto take_int = [&](int& out) -> bool {
        const char* v = take_value();
        if (!v) return false;
        if (!parse_strict_int(v, out)) { err = "invalid integer '" + std::string(v) + "' for " + cur; return false; }
        return true;
    };
    auto take_double = [&](double& out) -> bool {
        const char* v = take_value();
        if (!v) return false;
        if (!parse_strict_double(v, out)) { err = "invalid/non-finite number '" + std::string(v) + "' for " + cur; return false; }
        return true;
    };
    auto take_named = [&](std::string& name, std::string& value) -> bool {
        const char* v = take_value();
        if (!v) return false;
        std::string s = v;
        size_t eq = s.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= s.size()) {
            err = "expected NAME=VALUE for " + cur + ", got '" + s + "'";
            return false;
        }
        name = s.substr(0, eq);
        value = s.substr(eq + 1);
        return true;
    };

    for (; i < argc; ++i) {
        std::string a = argv[i];
        cur = a;
        if (a == "--help" || a == "-h") { if (!mark("help")) return false; opt.help = true; }
        else if (a == "--gradcheck") { if (!mark("gradcheck")) return false; opt.gradcheck = true; }
        else if (a == "--smoke") { if (!mark("smoke")) return false; opt.smoke = true; }
        else if (a == "--selftest") { if (!mark("selftest")) return false; opt.selftest = true; }
        else if (a == "--timing") { if (!mark("timing")) return false; opt.timing = true; }
        else if (a == "--active-caution") { if (!mark("active-caution")) return false; opt.active_caution=true; }
        else if (a == "--active-soap") { if (!mark("active-soap")) return false; opt.active_soap=true; }
        else if (a == "--soap-guard") { if (!mark("soap-guard")) return false; opt.soap_guard=true; }
        else if (a == "--soap-center") { if (!mark("soap-center")) return false; opt.soap_center=true; }
        else if (a == "--soap-audit") { if (!mark("soap-audit")) return false; opt.soap_audit=true; }
        else if (a == "--data-threads") { if (!mark("data-threads") || !take_int(opt.data_threads)) return false; }
        else if (a == "--check-gate0a-parity") { if (!mark("check-gate0a-parity")) return false; opt.check_gate0a = true; }
        else if (a == "--train-head" || a == "--valid-head" || a == "--test-head") {
            opt.explicit_flags.insert(a.substr(2));
            std::string n, p;
            if (!take_named(n, p)) return false;
            if (a == "--train-head") opt.train_heads.emplace_back(n, p);
            else if (a == "--valid-head") opt.valid_heads.emplace_back(n, p);
            else opt.test_heads.emplace_back(n, p);
        }
        else if (a == "--head-weight") {
            opt.explicit_flags.insert("head-weight");
            std::string n, vs;
            if (!take_named(n, vs)) return false;
            double w = 0.0;
            if (!parse_strict_double(vs, w) || !(w > 0.0)) return fail("--head-weight value for '" + n + "' must be finite and > 0, got '" + vs + "'");
            if (opt.head_weights.count(n)) return fail("--head-weight given twice for head '" + n + "'");
            opt.head_weights[n] = w;
        }
        else if (a == "--mask-train-head") {
            if (!mark("mask-train-head")) return false;
            const char* v = take_value();
            if (!v || !*v) return fail("--mask-train-head requires a head name");
            opt.mask_train_head = v;
        }
        else if (a == "--init-head") {
            opt.explicit_flags.insert("init-head");
            std::string dst, src;
            if (!take_named(dst, src)) return false;
            if (opt.init_head_map.count(dst)) return fail("--init-head given twice for dst head '" + dst + "'");
            opt.init_head_map[dst] = src;
        }
        else if (a == "--lmax-z") {
            opt.explicit_flags.insert("lmax-z");
            std::string zs, vs;
            if (!take_named(zs, vs)) return false;
            int z = 0, l = 0;
            if (!parse_strict_int(zs, z) || z < 1 || z > MAX_Z) return fail("--lmax-z atomic number out of range [1," + std::to_string(MAX_Z) + "]: '" + zs + "'");
            if (!parse_strict_int(vs, l) || (l != 2 && l != 3 && l != 4)) return fail("--lmax-z value for Z=" + zs + " must be in {2,3,4}, got '" + vs + "'");
            if (opt.lmax_overrides.count(z)) return fail("--lmax-z given twice for Z=" + zs);
            opt.lmax_overrides[z] = l;
        }
        else if (a == "--load-ckpt") { if (!mark("load-ckpt")) return false; const char* v = take_value(); if (!v) return false; opt.load_ckpt = v; }
        else if (a == "--init-trunk") { if (!mark("init-trunk")) return false; const char* v = take_value(); if (!v) return false; opt.init_trunk = v; }
        else if (a == "--save-ckpt") { if (!mark("save-ckpt")) return false; const char* v = take_value(); if (!v) return false; opt.save_ckpt = v; }
        else if (a == "--save-epochs") { if (!mark("save-epochs")) return false; const char* v=take_value(); if (!v || !*v) return false; opt.save_epochs=v; }
        else if (a == "--save-epoch") { if (!mark("save-epoch") || !take_int(opt.save_epoch)) return false; }
        else if (a == "--init-only") { if (!mark("init-only")) return false; opt.init_only=true; }
        else if (a == "--save-best") { if (!mark("save-best")) return false; const char* v = take_value(); if (!v) return false; opt.save_best = v; }
        else if (a == "--s1-kind") { if (!mark("s1-kind")) return false; if (!take_int(opt.cfg.s1_kind)) return false; }
        else if (a == "--s1-regime") { if (!mark("s1-regime")) return false; if (!take_int(opt.cfg.s1_regime)) return false; }
        else if (a == "--p-dim") { if (!mark("p-dim")) return false; if (!take_int(opt.cfg.p_dim)) return false; }
        else if (a == "--sw-mode") { if (!mark("sw-mode")) return false; if (!take_int(opt.cfg.sw_mode)) return false; }
        else if (a == "--coll") { if (!mark("coll")) return false; if (!take_int(opt.cfg.coll_on)) return false; }
        else if (a == "--tail-k") { if (!mark("tail-k")) return false; if (!take_int(opt.cfg.tail_k)) return false; }
        else if (a == "--tail-rc") { if (!mark("tail-rc")) return false; if (!take_double(opt.cfg.rc_tail)) return false; }
        else if (a == "--basis-r2") { if (!mark("basis-r2")) return false; if (!take_int(opt.cfg.basis_r2)) return false; }
        else if (a == "--warp1") { if (!mark("warp1")) return false; if (!take_double(opt.cfg.warp1)) return false; }
        else if (a == "--warp2") { if (!mark("warp2")) return false; if (!take_double(opt.cfg.warp2)) return false; }
        else if (a == "--scale") { if (!mark("scale")) return false; if (!take_double(opt.scale_override)) return false; }
        else if (a == "--pair-noise") { if (!mark("pair-noise")) return false; if (!take_double(opt.pair_noise)) return false; }
        else if (a == "--pair-basis") { if (!mark("pair-basis") || !take_int(opt.pair_basis)) return false; }
        else if (a == "--zbl") { if (!mark("zbl")) return false; if (!take_int(opt.cfg.zbl_on)) return false; }
        else if (a == "--rc1") { if (!mark("rc1")) return false; if (!take_double(opt.cfg.rc1)) return false; }
        else if (a == "--rc2") { if (!mark("rc2")) return false; if (!take_double(opt.cfg.rc2)) return false; }
        else if (a == "--k2") { if (!mark("k2")) return false; if (!take_int(opt.cfg.k2)) return false; }
        else if (a == "--H1") { if (!mark("H1")) return false; if (!take_int(opt.cfg.H1)) return false; }
        else if (a == "--H-exp") { if (!mark("H-exp")) return false; if (!take_int(opt.cfg.H_exp)) return false; }
        else if (a == "--private-width") { if (!mark("private-width")) return false; if (!take_int(opt.cfg.private_width)) return false; }
        else if (a == "--overlap-bank") { if (!mark("overlap-bank")) return false; if (!take_int(opt.cfg.overlap_bank)) return false; }
        else if (a == "--extra-gaunt") { if (!mark("extra-gaunt")) return false; if (!take_int(opt.cfg.extra_gaunt)) return false; }
        else if (a == "--refine") { if (!mark("refine")) return false; if (!take_int(opt.cfg.refine)) return false; }
        else if (a == "--chemical-mix") { if (!mark("chemical-mix") || !take_int(opt.cfg.chemical_mix)) return false; }
        else if (a == "--cutoff-order") { if (!mark("cutoff-order") || !take_int(opt.cfg.cutoff_order)) return false; }
        else if (a == "--invariant-compression") { if (!mark("invariant-compression") || !take_double(opt.cfg.invariant_compression)) return false; }
        else if (a == "--tensor-norm") { if (!mark("tensor-norm") || !take_double(opt.cfg.tensor_norm)) return false; }
        else if (a == "--relay") { if (!mark("relay") || !take_int(opt.cfg.relay)) return false; }
        else if (a == "--tensor-rank") { if (!mark("tensor-rank") || !take_int(opt.cfg.tensor_rank)) return false; }
        else if (a == "--shell-phase") { if (!mark("shell-phase") || !take_int(opt.cfg.shell_phase)) return false; }
        else if (a == "--site-rank") { if (!mark("site-rank") || !take_int(opt.cfg.site_rank)) return false; }
        else if (a == "--rotate-channels") { if (!mark("rotate-channels") || !take_int(opt.cfg.rotate_channels)) return false; }
        else if (a == "--matrix-depth") { if (!mark("matrix-depth") || !take_int(opt.cfg.matrix_depth)) return false; }
        else if (a == "--bond-joint") { if (!mark("bond-joint") || !take_int(opt.cfg.bond_joint)) return false; }
        else if (a == "--scalar-joint") { if (!mark("scalar-joint") || !take_int(opt.cfg.scalar_joint)) return false; }
        else if (a == "--site-joint") { if (!mark("site-joint") || !take_int(opt.cfg.site_joint)) return false; }
        else if (a == "--angular-transport") { if (!mark("angular-transport") || !take_int(opt.cfg.angular_transport)) return false; }
        else if (a == "--ace-backbone") { if (!mark("ace-backbone") || !take_int(opt.cfg.ace_backbone)) return false; }
        else if (a == "--ace-high") { if (!mark("ace-high") || !take_int(opt.cfg.ace_high)) return false; }
        else if (a == "--mirap-s") { if (!mark("mirap-s") || !take_int(opt.cfg.mirap_s)) return false; }
        else if (a == "--mirap-m") { if (!mark("mirap-m") || !take_int(opt.cfg.mirap_m)) return false; }
        else if (a == "--facto-s") { if (!mark("facto-s") || !take_int(opt.cfg.facto_s)) return false; }
        else if (a == "--f4") {
            if (!mark("f4")) return false;
            const char* v=take_value();
            if (!v || v[0]<'A' || v[0]>'H' || v[1]) return fail("--f4 requires one uppercase letter A..H");
            opt.cfg.f4=v[0]-'A'+1;
            opt.soap_center=true;
        }
        else if (a == "--spline-knots") { if (!mark("spline-knots") || !take_int(opt.cfg.spline_knots)) return false; }
        else if (a == "--spline-degree") { if (!mark("spline-degree") || !take_int(opt.cfg.spline_degree)) return false; }
        else if (a == "--packet-gates") { if (!mark("packet-gates") || !take_int(opt.cfg.packet_gates)) return false; }
        else if (a == "--ordered") { if (!mark("ordered")) return false; if (!take_int(opt.cfg.ordered)) return false; }
        else if (a == "--pair-context") { if (!mark("pair-context")) return false; if (!take_int(opt.cfg.pair_context)) return false; }
        else if (a == "--message-pass") { if (!mark("message-pass")) return false; if (!take_int(opt.cfg.message_pass)) return false; }
        else if (a == "--epoch-samples") { if (!mark("epoch-samples")) return false; if (!take_int(opt.epoch_samples)) return false; }
        else if (a == "--parent-draw") {
            if (!mark("parent-draw")) return false;
            const char* v = take_value(); if (!v) return false;
            opt.parent_draw = v;
        }
        else if (a == "--parent-anchor" || a == "--parent-period") {
            if (!mark(a.c_str()+2)) return false;
            const char* v = take_value(); if (!v) return false;
            int& n = a == "--parent-anchor" ? opt.parent_anchor : opt.parent_period;
            if (!parse_strict_int(v,n) || n<=0 || std::to_string(n)!=v) return fail(a+" requires a positive decimal integer");
        }
        else if (a == "--balance-low" || a == "--protect-tail") {
            if (!mark(a.c_str()+2)) return false;
            const bool low = a == "--balance-low";
            std::string value;
            int& n = low ? opt.replay : opt.protect;
            if (!take_named(low ? opt.low_head : opt.tail_head, value)) return false;
            if (!parse_strict_int(value,n) || n<=0) return fail(a + " requires NAME=positive_count");
        }
        else if (a == "--freeze-s1") { if (!mark("freeze-s1")) return false; if (!take_int(opt.cfg.freeze_s1)) return false; }
        else if (a == "--epochs") { if (!mark("epochs")) return false; if (!take_int(opt.epochs)) return false; }
        else if (a == "--batch") { if (!mark("batch")) return false; if (!take_int(opt.batch_size)) return false; }
        else if (a == "--eval-every") { if (!mark("eval-every")) return false; if (!take_int(opt.eval_every)) return false; }
        else if (a == "--skip-train-eval") { if (!mark("skip-train-eval")) return false; opt.skip_train_eval = true; }
        else if (a == "--lr") { if (!mark("lr")) return false; if (!take_double(opt.lr)) return false; }
        else if (a == "--lr-final") { if (!mark("lr-final")) return false; if (!take_double(opt.lr_final)) return false; }
        else if (a == "--beta1") { if (!mark("beta1")) return false; if (!take_double(opt.beta1)) return false; }
        else if (a == "--beta2") { if (!mark("beta2")) return false; if (!take_double(opt.beta2)) return false; }
        else if (a == "--ema") { if (!mark("ema")) return false; if (!take_double(opt.ema_decay)) return false; }
        else if (a == "--soap-lr-mult") { if (!mark("soap-lr-mult")) return false; if (!take_double(opt.soap_lr_mult)) return false; }
        else if (a == "--soap-refresh") { if (!mark("soap-refresh")) return false; if (!take_int(opt.soap_refresh)) return false; }
        else if (a == "--wd") { if (!mark("wd")) return false; if (!take_double(opt.wd)) return false; }
        else if (a == "--wE") { if (!mark("wE")) return false; if (!take_double(opt.wE)) return false; }
        else if (a == "--wF") { if (!mark("wF")) return false; if (!take_double(opt.wF)) return false; }
        else if (a == "--unary-weight") { if (!mark("unary-weight") || !take_double(opt.unary_weight)) return false; }
        else if (a == "--loss-shape" || a == "--stress-unit" || a == "--force-reduction") {
            if (!mark(a.c_str()+2)) return false;
            const char* v=take_value();
            if (!v) return false;
            auto choice = [&](bool& setting, const char* off, const char* on) {
                if (std::strcmp(v,off) && std::strcmp(v,on))
                    return fail(a+" requires "+off+" or "+on);
                setting = !std::strcmp(v,on);
                return true;
            };
            if (a == "--loss-shape") {
                if (!choice(opt.objective.absolute,"squared","absolute")) return false;
            } else if (a == "--stress-unit") {
                if (!choice(opt.objective.virial_atom,"stress","virial-atom")) return false;
            } else if (!choice(opt.objective.atoms,"frame","atoms")) return false;
        }
        else if (a == "--force-sites") { if (!mark("force-sites") || !take_int(opt.force_sites)) return false; }
        else if (a == "--paired-forces") {
            std::string mode;
            if (!mark("paired-forces") || !take_named(opt.paired_head, mode)) return false;
            if (mode!="delta" && mode!="absolute" && mode!="control")
                return fail("--paired-forces requires NAME=delta, NAME=absolute or NAME=control");
            opt.paired_delta = mode=="delta";
            opt.paired_control = mode=="control";
        }
        else if (a == "--keep-replay-e0") {
            if (!mark("keep-replay-e0")) return false;
            opt.keep_replay_e0 = true;
        }
        else if (a == "--pair-center-weight") {
            if (!mark("pair-center-weight") || !take_double(opt.center_weight)) return false;
        }
        else if (a == "--force-huber") { if (!mark("force-huber") || !take_double(opt.force_huber)) return false; }
        else if (a == "--pressure-huber") { if (!mark("pressure-huber") || !take_double(opt.pressure_huber)) return false; }
        else if (a == "--wS") { if (!mark("wS")) return false; if (!take_double(opt.wS)) return false; }
        else if (a == "--seed" || a == "--draw-seed") {
            if (!mark(a=="--seed" ? "seed" : "draw-seed")) return false;
            const char* v = take_value();
            if (!v) return false;
            std::string s = v;
            bool digits = !s.empty();
            for (char c : s) digits = digits && (c >= '0' && c <= '9');
            if (!digits) return fail(a+" must be an unsigned integer, got '" + s + "'");
            errno=0;
            auto value=std::strtoull(s.c_str(),nullptr,10);
            if (errno==ERANGE) return fail(a+" must fit in uint64");
            (a=="--seed" ? opt.seed : opt.draw_seed)=value;
        }
        else return fail("unknown argument '" + a + "' (typos are rejected; see --help)");
    }
    return true;
}

static bool validate_cli(const TrainOpts& opt, std::string& err) {
    auto fail = [&](const std::string& m) -> bool { err = m; return false; };
    auto has = [&](const char* n) { return opt.explicit_flags.count(n) > 0; };
    const LoupFConfig& c = opt.cfg;

    if (opt.gradcheck) {
        for (const auto& f : opt.explicit_flags)
            if (f != "gradcheck" && f != "help") return fail("--gradcheck cannot be combined with --" + f);
    }
    if (opt.selftest) {
        for (const auto& f : opt.explicit_flags)
            if (f != "selftest" && f != "help") return fail("--selftest cannot be combined with --" + f);
    }
    if (opt.smoke && has("load-ckpt")) return fail("--smoke cannot be combined with --load-ckpt");
    if (opt.smoke && has("init-trunk")) return fail("--smoke cannot be combined with --init-trunk");
    if (opt.smoke && (!opt.train_heads.empty() || !opt.valid_heads.empty() || !opt.test_heads.empty()))
        return fail("--smoke uses synthetic data only; --train-head/--valid-head/--test-head are not allowed with --smoke");
    if (has("load-ckpt") && has("init-trunk")) return fail("--load-ckpt and --init-trunk are mutually exclusive");
    if (opt.keep_replay_e0 && opt.init_trunk.empty())
        return fail("--keep-replay-e0 requires --init-trunk");
    if (opt.paired_control && opt.init_trunk.empty())
        return fail("--paired-forces control requires --init-trunk to keep normalization fixed");
    if (!opt.mask_train_head.empty() &&
        (opt.train_heads.empty() || opt.epoch_samples || !opt.paired_head.empty() || opt.cfg.overlap_bank))
        return fail("--mask-train-head requires full ordinary training epochs without paired draws or bank calibration");
    if (!opt.init_head_map.empty() && opt.init_trunk.empty())
        return fail("--init-head requires --init-trunk (explicit dst=src head cloning only applies to a trunk transfer)");
    auto path_clash = [&](const std::string& x, const std::string& y) -> bool {
        return !x.empty() && x == y;
    };
    if (path_clash(opt.save_ckpt, opt.load_ckpt)) return fail("--save-ckpt must differ from --load-ckpt (would overwrite the loaded checkpoint)");
    if (path_clash(opt.save_best, opt.load_ckpt)) return fail("--save-best must differ from --load-ckpt");
    if (path_clash(opt.save_ckpt, opt.save_best)) return fail("--save-ckpt and --save-best must be different files");
    if (path_clash(opt.save_ckpt, opt.init_trunk)) return fail("--save-ckpt must differ from --init-trunk (would overwrite the transfer source)");
    if (path_clash(opt.save_best, opt.init_trunk)) return fail("--save-best must differ from --init-trunk");
    if (has("save-epoch")) {
        if (opt.save_epochs.empty() || !has("epochs") || opt.save_epoch<1 || opt.save_epoch>opt.epochs ||
            opt.eval_every<1 || (opt.save_epoch%opt.eval_every && opt.save_epoch!=1 && opt.save_epoch!=opt.epochs))
            return fail("--save-epoch requires --save-epochs and an evaluation epoch in 1..--epochs");
    } else if (!opt.save_epochs.empty() && opt.eval_every!=1)
        return fail("--save-epochs requires --eval-every 1 or a selected --save-epoch");

    if (opt.init_only) {
        if (!c.valid_site_joint() || c.freeze_s1 || opt.pair_noise!=0.1 ||
            opt.train_heads.empty() || opt.save_ckpt.empty())
            return fail("--init-only needs fresh V42 --pair-noise 0.1, --train-head and --save-ckpt");
        // No transfer, external references, held-out rows or optimizer settings
        // in a TRAIN-only initializer. Share the regular model initialization.
        static const std::set<std::string> init_flags = {
            "init-only","train-head","save-ckpt","seed","batch","timing","data-threads",
            "s1-kind","s1-regime","p-dim","sw-mode","coll","tail-k","tail-rc","basis-r2",
            "warp1","warp2","zbl","rc1","rc2","shell-phase","H1","H-exp","k2","message-pass",
            "spline-knots","spline-degree","site-rank","refine","pair-noise","ordered",
            "chemical-mix","tensor-rank","site-joint","angular-transport"
        };
        for (const auto& f : opt.explicit_flags)
            if (!init_flags.count(f)) return fail("--init-only cannot be combined with --"+f);
    }

    if (c.s1_kind < 0 || c.s1_kind > 5) return fail("--s1-kind must be in 0..5");
    if (c.s1_kind==5 && !c.valid_spline())
        return fail("S1-F needs --k2 8 --spline-knots 16 --shell-phase 4, S1-D Reg1 widths and no copy gates or rotations");
    if (c.wide() && !c.valid_wide())
        return fail("S1-D/E requires Reg1, --k2 6 --chemical-mix 4 --H1 64 --H-exp 16 and shared local or switched P14; --message-pass 5/9/10/11 requires S1-D P14 without Relay or tensor rank, 10 requires --sw-mode 2");
    if (c.s1_regime < 0 || c.s1_regime > 2) return fail("--s1-regime must be in {0,1,2}");
    if (c.p_dim != 0 && c.p_dim != 8 && c.p_dim != 14 && c.p_dim != 16) return fail("--p-dim must be in {0,8,14,16}");
    if (c.sw_mode < 0 || c.sw_mode > 2) return fail("--sw-mode must be in {0=none,1=prod,2=arith}");
    if (c.coll_on != 0 && c.coll_on != 1) return fail("--coll must be in {0,1}");
    if (c.zbl_on < 0 || c.zbl_on > 2) return fail("--zbl must be in {0,1,2}");
    if (c.basis_r2 != 0 && c.basis_r2 != 1) return fail("--basis-r2 must be in {0,1}");
    if (c.freeze_s1 != 0 && c.freeze_s1 != 1) return fail("--freeze-s1 must be in {0,1}");
    if (c.sw_mode > 0 && c.p_dim == 0) return fail("--sw-mode > 0 requires --p-dim > 0");
    if (c.coll_on && c.p_dim == 0) return fail("--coll 1 requires --p-dim > 0");
    if (c.tail_k < 0 || c.tail_k > G1_NB) return fail("--tail-k must be in [0," + std::to_string(G1_NB) + "]");
    if (c.tail_k > 0 && !(std::isfinite(c.rc_tail) && c.rc_tail > 0.0)) return fail("--tail-rc must be finite and > 0 when --tail-k > 0");
    if (!(std::isfinite(c.rc1) && c.rc1 > 0.0)) return fail("--rc1 must be finite and > 0");
    if (!(std::isfinite(c.rc2) && c.rc2 > 0.0)) return fail("--rc2 must be finite and > 0");
    if (!std::isfinite(c.warp1) || !std::isfinite(c.warp2)) return fail("--warp1/--warp2 must be finite");
    // Kernel-array bounds: s1 atom kernels use local Num h1[64] / dh1_pre[64] / hat_h1[64];
    // Only S1-F uses eight projections and the corresponding block Gram table.
    if (c.H1 < 1 || c.H1 > 64) return fail("--H1 must be in [1,64] (kernel local arrays h1[64]/dh1_pre[64]/hat_h1[64])");
    if (c.k2 < 1 || c.k2 > c.max_k2()) return fail("--k2 must be in [1,6], or 8 with S1-F");
    if (c.H_exp < 1) return fail("--H-exp must be >= 1");
    if (c.private_width && (c.private_width != 16 || c.H1 != 64))
        return fail("--private-width must be 0 or 16 (16 requires --H1 64)");
    if (c.overlap_bank && (c.overlap_bank != 1 || c.H1 != 64 || c.private_width))
        return fail("--overlap-bank must be 0 or 1 (1 requires --H1 64 and --private-width 0)");
    if (c.extra_gaunt && !c.valid_extra_gaunt())
        return fail("--extra-gaunt must be 0 or 1 (1 requires S1-B, --k2 >= 5 and shared W1)");
    if (c.pair_context && !c.valid_pair_context())
        return fail("--pair-context must be 0..3 (nonzero requires P14, shared W1 and no extra Gaunt features)");
    if (c.message_pass && !c.valid_message_pass())
        return fail("--message-pass requires shared Reg1 P14: S1-B modes 1..8, S1-D/F 5/9/11 or S1-D 10 without Relay or tensor rank (switch 2 for 6-8 and 10)");
    if (c.cutoff_order != 2 && !(c.cutoff_order == 4 && c.chemical_mix == 1))
        return fail("--cutoff-order must be 2, or 4 with --chemical-mix 1");
    if (c.chemical_mix && !c.valid_mix())
        return fail("--chemical-mix must be 0..6 (shared Reg1 k2>=4; 2 requires C2 switched P14; 3-6 require C2; with 4: S1-B ordered messages 7/8 or S1-D 5/9)");
    if (c.invariant_compression && !c.valid_compression())
        return fail("--invariant-compression must be in [0,1] and requires --chemical-mix for nonzero values");
    if (c.shell_phase && !c.valid_shell_phase())
        return fail("--shell-phase needs 0, or 1..4 with S1-D --basis-r2 1, no Relay or tensor rank; 3 needs --warp1 >= 0; only 4 allows transport 5/9/11");
    if (has("spline-degree") && (c.spline_knots!=G1_SPLINE || (c.spline_degree!=3 && c.spline_degree!=5)))
        return fail("--spline-degree needs 3 or 5 with --spline-knots 16");
    if (c.packet_gates && !c.valid_packet_gates())
        return fail("--packet-gates needs 0, or 1 with --spline-knots 16 and P14");
    if (c.spline_knots && !c.valid_spline())
        return fail("--spline-knots needs 0, or 16 with S1-D --shell-phase 4 and no channel rotations");
    if (c.angular_transport && !c.valid_angular())
        return fail("--angular-transport must be 0, or 1 on V35 ordered cubic S1-D rank 16 P14, without other joints");
    if (c.site_joint && !c.valid_site_joint())
        return fail("--site-joint must be 0, or 1 on V35 ordered cubic S1-D rank 16 P14, without other joints");
    if ((c.bond_joint || c.scalar_joint) && !c.valid_joint())
        return fail("--bond-joint and --scalar-joint take 0 or 1 and are mutually exclusive; 1 needs V35 cubic S1-D, --site-rank 16 --ordered 1 --p-dim 14 --sw-mode 2 without messages");
    if (c.matrix_depth && !c.valid_matrix())
        return fail("--matrix-depth needs 0, or 1 or 2 with S1-D splines and no packet gates");
    if (c.rotate_channels && !c.valid_rotation())
        return fail("--rotate-channels needs 0, or 1 with S1-D and no Relay or pooled tensor rank");
    if (c.site_rank && !c.valid_site_rank())
        return fail("--site-rank needs 0, or 8/16/32/64 with S1-B k2=4/5 or S1-D, mix 4, H1 64, H-exp 16 and no Relay or pooled tensor rank; P14 transport 5/9/11 allows shell phase 0/4, field mode 10 needs phase 0");
    if (c.tensor_rank && !c.valid_tensor_rank())
        return fail("--tensor-rank must be 0, or 4 or 8 with S1-D and no Relay");
    if (c.relay && !c.valid_relay())
        return fail("--relay must be 0, or 1 or 2 with S1-D");
    if (c.tensor_norm && !c.valid_tensor_norm())
        return fail("--tensor-norm must be in [0,16] and requires --chemical-mix 4 without message passing");
    if (c.ordered && !c.valid_ordered())
        return fail("--ordered requires 0, 1 or 2 (shared Reg1 k2>=4, local or switched P14; optional S1-B messages 7/8 or S1-D 5/9/10/11)");
    if (c.refine && !c.valid_refine())
        return fail("--refine must be 0 or 1 (1 requires shared S1-B Reg1 k2>=4, local or switched P14, no other branches)");
    if (!c.pair_energy() && opt.check_gate0a)
        return fail("--check-gate0a-parity requires a reciprocal pair energy");
    if (opt.protect && (!opt.replay || opt.low_head == opt.tail_head))
        return fail("--protect-tail needs --balance-low on a different TRAIN head");
    if (opt.replay && !has("epoch-samples"))
        return fail("--balance-low needs an explicit --epoch-samples budget");
    if (has("epoch-samples") && opt.epoch_samples <= 0)
        return fail("--epoch-samples must be positive");
    if (has("parent-draw") || has("parent-anchor") || has("parent-period")) {
        if ((opt.parent_draw!="base" && opt.parent_draw!="rotate") || opt.parent_anchor<=0 ||
            !opt.replay || opt.low_head!="matpes" || !opt.protect || opt.tail_head!="omat24" ||
            opt.smoke || opt.train_heads.empty() || !opt.paired_head.empty() || opt.epochs<=0 ||
            (!opt.load_ckpt.empty() && !has("epochs")))
            return fail("--parent-draw base|rotate needs --parent-anchor N, MatPES low replay, OMat protected tail and real TRAIN epochs");
        for (const auto& spec : opt.train_heads)
            if (spec.first!="matpes" && spec.first!="omat24") return fail("parent draw supports only matpes and omat24 TRAIN");
    }
    if (has("ace-backbone") && (c.ace_backbone!=1 || opt.load_ckpt.empty() ||
                                 !has("epochs") || opt.epochs<=0 || c.freeze_s1))
        return fail("--ace-backbone 1 requires a V42 epoch-zero training load with --epochs N>0 and unfrozen S1");
    if (has("ace-high") && (c.ace_high!=1 || c.ace_backbone!=1))
        return fail("--ace-high 1 requires --ace-backbone 1 on the same V42 epoch-zero growth");
    if (has("f4") && (has("mirap-s") || has("mirap-m") || has("facto-s") ||
        has("ace-backbone") || has("ace-high") || opt.smoke || opt.init_only ||
        opt.train_heads.empty() || !has("epochs") || opt.epochs<=0 || has("freeze-s1") ||
        has("pair-basis") || has("pair-noise") || has("check-gate0a-parity") ||
        !opt.init_trunk.empty() || !opt.mask_train_head.empty() || !opt.paired_head.empty()))
        return fail("--f4 A..H requires standalone --train-head and --epochs N>0 (optionally --load-ckpt V42 epoch zero)");
    if ((has("mirap-s") || has("mirap-m") || has("facto-s")) &&
        (int(has("mirap-s"))+int(has("mirap-m"))+int(has("facto-s"))!=1 ||
         (has("facto-s")?c.facto_s:has("mirap-m")?c.mirap_m:c.mirap_s)!=1 ||
         c.ace_backbone || c.ace_high || opt.load_ckpt.empty() ||
         !has("epochs") || opt.epochs<=0 || has("freeze-s1") || opt.pair_basis || opt.check_gate0a ||
         !opt.init_trunk.empty() || !opt.mask_train_head.empty() || !opt.paired_head.empty()))
        return fail("choose one of --mirap-s 1, --mirap-m 1 or --facto-s 1 for fresh V42 epoch-zero metadata with --epochs N>0");
    if (has("scale") && !(std::isfinite(opt.scale_override) && opt.scale_override > 0.0))
        return fail("--scale must be finite and > 0");
    if (opt.pair_basis<0 || opt.pair_basis>2)
        return fail("--pair-basis must be 0, 1 or 2");
    if (has("pair-noise")) {
        if (!opt.init_trunk.empty() || !opt.load_ckpt.empty() || c.s1_regime != 1)
            return fail("--pair-noise requires fresh training with --s1-regime 1");
        if (!(opt.pair_noise >= 0.0 && opt.pair_noise <= 1.0))
            return fail("--pair-noise must be in [0,1]");
    }
    if (opt.epochs < 0) return fail("--epochs must be >= 0");
    if (opt.epochs == 0 && opt.load_ckpt.empty())
        return fail("--epochs 0 is only valid for --load-ckpt evaluation (fresh training needs --epochs >= 1; --smoke defaults epochs)");
    if (opt.batch_size < 1) return fail("--batch must be >= 1");
    if (opt.data_threads < 1 || opt.data_threads > 64) return fail("--data-threads must be in [1,64]");
    if (opt.eval_every < 0) return fail("--eval-every must be >= 0");
    if (opt.skip_train_eval && opt.valid_heads.empty()) return fail("--skip-train-eval requires --valid-head");
    if (!(std::isfinite(opt.lr) && opt.lr > 0.0)) return fail("--lr must be finite and > 0");
    if (!(std::isfinite(opt.lr_final) && opt.lr_final >= 0.0)) return fail("--lr-final must be finite and >= 0");
    if (!(opt.beta1 >= 0.0 && opt.beta1 < 1.0)) return fail("--beta1 must be in [0,1)");
    if (!(opt.beta2 >= 0.0 && opt.beta2 < 1.0)) return fail("--beta2 must be in [0,1)");
    if ((opt.soap_guard || opt.soap_center || opt.soap_audit) && opt.beta1!=opt.beta2)
        return fail("--soap-guard, --soap-center and --soap-audit require equal --beta1 and --beta2");
    if (opt.soap_center && (opt.soap_guard || opt.active_soap))
        return fail("--soap-center cannot be combined with --soap-guard or --active-soap");
    if (!(opt.ema_decay >= 0.0 && opt.ema_decay < 1.0)) return fail("--ema must be in [0,1)");
    if (!(std::isfinite(opt.soap_lr_mult) && opt.soap_lr_mult > 0.0)) return fail("--soap-lr-mult must be finite and > 0");
    if (opt.soap_refresh < 1) return fail("--soap-refresh must be >= 1");
    if (!(std::isfinite(opt.wd) && opt.wd >= 0.0)) return fail("--wd must be finite and >= 0");
    if (!(std::isfinite(opt.wE) && opt.wE >= 0.0)) return fail("--wE must be finite and >= 0");
    if (!(std::isfinite(opt.wF) && opt.wF >= 0.0)) return fail("--wF must be finite and >= 0");
    if (!(opt.unary_weight>0 && std::isfinite(opt.unary_weight)))
        return fail("--unary-weight must be finite and positive");
    if (opt.force_sites < 0) return fail("--force-sites must be >= 0");
    if (opt.objective.atoms && opt.force_sites)
        return fail("--force-reduction atoms requires --force-sites 0");
    if (opt.objective.virial_atom && !opt.wS)
        return fail("--stress-unit virial-atom requires nonzero --wS");
    if ((opt.objective.absolute || opt.objective.virial_atom || opt.objective.atoms) &&
        (opt.force_huber || opt.pressure_huber || !opt.paired_head.empty()))
        return fail("alternate loss recipes cannot be combined with Huber or paired-force modes");
    if (has("pair-center-weight") &&
        (!opt.paired_delta || !(opt.center_weight>=0 && opt.center_weight<=1)))
        return fail("--pair-center-weight requires --paired-forces NAME=delta and a weight in [0,1]");
    if (!opt.paired_head.empty()) {
        if (opt.wF == 0 || opt.batch_size % 2 || opt.epoch_samples || opt.cfg.overlap_bank)
            return fail("--paired-forces requires positive --wF, even --batch, full epochs and no bank calibration");
        if (std::none_of(opt.train_heads.begin(),opt.train_heads.end(),
                         [&](const auto& kv){return kv.first==opt.paired_head;}))
            return fail("--paired-forces requires a matching --train-head");
    }
    if (opt.force_huber != 0 && !(opt.force_huber >= 1e-18 && opt.force_huber <= 1e18))
        return fail("--force-huber must be zero or a positive scale with a representable FP32 square");
    if (opt.wF == 0 && (opt.force_sites || opt.force_huber))
        return fail("--force-sites and --force-huber require nonzero --wF");
    if (opt.pressure_huber != 0 && !(opt.pressure_huber >= 1e-18 && opt.pressure_huber <= 1e18))
        return fail("--pressure-huber must be zero or a positive scale with a representable FP32 square");
    if (opt.wS == 0 && opt.pressure_huber)
        return fail("--pressure-huber requires nonzero --wS");
    if (!(std::isfinite(opt.wS) && opt.wS >= 0.0)) return fail("--wS must be finite and >= 0");
    if (opt.wE == 0.0 && opt.wF == 0.0 && opt.wS == 0.0) return fail("at least one of --wE/--wF/--wS must be > 0");
    for (const auto& kv : opt.lmax_overrides)
        if (kv.second != 2 && kv.second != 3 && kv.second != 4) return fail("--lmax-z value must be in {2,3,4}");
    {
        std::set<std::string> names;
        for (const auto& kv : opt.train_heads) names.insert(kv.first);
        for (const auto& kv : opt.valid_heads) names.insert(kv.first);
        for (const auto& kv : opt.test_heads) names.insert(kv.first);
        for (const auto& kv : opt.head_weights)
            if (!names.count(kv.first))
                return fail("--head-weight refers to unknown head '" + kv.first + "' (no dataset flag with that name; possible typo)");
    }

    const bool load_eval = !opt.load_ckpt.empty() && (!has("epochs") || opt.epochs == 0);
    if (!opt.load_ckpt.empty() || c.f4) {
        // Checkpoint or standalone family governs: reject ignored architecture overrides.
        static const char* kArch[] = {"s1-kind","s1-regime","p-dim","sw-mode","coll","tail-k","tail-rc",
                                      "basis-r2","warp1","warp2","zbl","rc1","rc2","k2","H1","H-exp","private-width","overlap-bank","extra-gaunt","pair-context","message-pass","refine","ordered","chemical-mix","cutoff-order","invariant-compression","tensor-norm","relay","tensor-rank","shell-phase","site-rank","rotate-channels","spline-knots","spline-degree","packet-gates","matrix-depth","bond-joint","scalar-joint","site-joint","angular-transport","scale"};
        for (const char* f : kArch)
            if (has(f)) return fail(std::string("--") + f + (c.f4 ? " is rejected with --f4: fixed Cavity architecture" :
                                                                       " is rejected with --load-ckpt: the checkpoint config governs"));
        if (has("lmax-z")) return fail(c.f4 ? "--f4 uses all four degrees" :
                                             "--lmax-z is rejected with --load-ckpt: checkpoint lmax(Z) governs");
        if (!opt.load_ckpt.empty() && has("head-weight")) return fail("--head-weight is rejected with --load-ckpt: checkpoint head weights govern");
    }
    if (load_eval) {
        if (!opt.train_heads.empty())
            return fail("--load-ckpt evaluation mode does not accept --train-head (pass an explicit --epochs N>0 to resume training from the checkpoint)");
        if (has("save-ckpt") || has("save-best") || has("save-epochs"))
            return fail("checkpoint outputs are not allowed in --load-ckpt evaluation mode (evaluation never writes checkpoints)");
        static const char* kTrain[] = {"freeze-s1","batch","epoch-samples","balance-low","protect-tail","eval-every","skip-train-eval","lr","lr-final","beta1","beta2","ema",
                                       "soap-lr-mult","soap-refresh","wd","wE","wF","wS","unary-weight","pair-basis","force-sites","force-huber","pressure-huber","draw-seed","active-caution","active-soap","soap-guard","soap-center","soap-audit",
                                       "loss-shape","stress-unit","force-reduction","save-epoch"};
        for (const char* f : kTrain)
            if (has(f)) return fail(std::string("--") + f + " is a training flag and is not allowed in --load-ckpt evaluation mode");
    }
    if (!opt.init_trunk.empty() && has("scale"))
        return fail("--scale is rejected with --init-trunk: the source checkpoint scale is preserved so the transferred weights keep their function");
    return true;
}

// Dataset label contract: every frame needs >= 1 label; splits that feed a metric or a
// loss term need that label present somewhere. Null/unlabelled data is rejected here.
static bool validate_frames_labeled(const std::vector<Frame>& frs, const char* split,
                                    bool need_E, bool need_F, bool need_S, std::string& err) {
    auto fail = [&](const std::string& m) -> bool { err = m; return false; };
    if (frs.empty()) return fail(std::string(split) + " set is empty");
    bool anyE = false, anyF = false, anyS = false;
    for (size_t fi = 0; fi < frs.size(); ++fi) {
        const Frame& f = frs[fi];
        if (!f.has_E && !f.has_F && !f.has_S)
            return fail(std::string(split) + " frame " + std::to_string(fi) + " has no labels (needs at least one of energy/forces/stress)");
        if (!std::isfinite(f.E) && f.has_E) return fail(std::string(split) + " frame " + std::to_string(fi) + " has non-finite energy");
        for (double v : f.pos) if (!std::isfinite(v)) return fail(std::string(split) + " frame " + std::to_string(fi) + " has non-finite position");
        if (f.has_F) for (double v : f.F) if (!std::isfinite(v)) return fail(std::string(split) + " frame " + std::to_string(fi) + " has non-finite force");
        if (f.has_S) for (int k = 0; k < 9; ++k) if (!std::isfinite(f.S[k])) return fail(std::string(split) + " frame " + std::to_string(fi) + " has non-finite stress");
        anyE = anyE || f.has_E; anyF = anyF || f.has_F; anyS = anyS || f.has_S;
    }
    if (need_F && !anyF) return fail(std::string(split) + " set has no force labels; force RMSE/loss would be undefined");
    if (need_E && !anyE) return fail(std::string(split) + " set has no energy labels but wE > 0");
    if (need_S && !anyS) return fail(std::string(split) + " set has no stress labels but wS > 0 (use --wS 0 for energy/force-only training)");
    return true;
}

static void check_eval_finite(const PerHeadEval& ev, const char* split) {
    if (!ev.finite_ok) {
        std::fprintf(stderr, "error: non-finite %s metric (NaN/Inf prediction or reference); aborting\n", split);
        std::exit(1);
    }
}

static bool path_exists(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (f) { std::fclose(f); return true; }
    return false;
}

// ============================================================================
// Shuffle only indices; fitting E0, scales, evaluation and checkpoint
// vocabulary always use the original (unduplicated) TRAIN population.
// Shuffle the paired head as indivisible doublets. Group ordinary replay
// frames after shuffling so unrelated frames neither split a pair nor keep a
// fixed neighbor across epochs. A spare single, if any, always comes last.
struct PairedDraw {
    int head = -1;
    double distance = 0;
    std::vector<int> pairs, singles;

    bool add(const std::vector<Frame>& frames, int offset, bool paired) {
        if (!paired) {
            for (int i=0;i<int(frames.size());++i) singles.push_back(offset+i);
            return true;
        }
        if (frames.empty() || frames.size()%2) return false;
        head = frames[0].head_id;
        for (int i=0;i<int(frames.size());i+=2) {
            const Frame& a=frames[i]; const Frame& b=frames[i+1];
            if (!a.has_F || !b.has_F || a.head_id!=head || b.head_id!=head || a.weight!=b.weight ||
                a.Z!=b.Z || !std::equal(a.cell,a.cell+9,b.cell) || !std::equal(a.pbc,a.pbc+3,b.pbc)) return false;
            double length=0;
            for (int j=0;j<a.n;++j) {
                double d=0;
                for (int k=3*j;k<3*j+3;++k) {
                    double dx=a.pos[k]-b.pos[k];
                    d+=dx*dx;
                }
                if (d>1e-20) {
                    if (length>0) return false;
                    length=std::sqrt(d);
                }
            }
            if (!length || (distance && std::abs(length-distance)>1e-8)) return false;
            distance=length;
            pairs.push_back(offset+i);
        }
        return true;
    }

    void draw(std::vector<int>& order, Rng64& rng) {
        shuffle_indices(singles,rng);
        order.clear();
        for (int i:pairs) { order.push_back(i); order.push_back(i+1); }
        order.insert(order.end(),singles.begin(),singles.end());
        for (int i=int(order.size()/2)-1; i>0; --i) {
            int j=int(rng.next()%uint64_t(i+1));
            std::swap(order[2*i],order[2*j]);
            std::swap(order[2*i+1],order[2*j+1]);
        }
    }
};

// Apply once, after E0, scale and input statistics. Equally weighted
// displacement partners have identical species and keep identical weights.
template<class Real>
static bool weight_unary(std::vector<Frame>& frames, double factor, size_t& count) {
    count=0;
    for (auto& f:frames) {
        if (!std::all_of(f.Z.begin()+1,f.Z.end(),[&](int z){return z==f.Z.front();})) continue;
        f.weight*=factor;
        if (!(Real(f.weight)>0 && std::isfinite(Real(f.weight)))) return false;
        ++count;
    }
    return true;
}

// Isolate the gradient effect of one source. Use resolved frame heads, not file
// defaults: an ExtXYZ header can override the command-line head. Evaluation
// remains unweighted and checkpoint head weights are never modified.
static bool mask_train_head(std::vector<Frame>& frames, const TrainOpts& opt, size_t& count) {
    count = 0;
    bool energy = false, force = false, stress = false;
    for (auto& f : frames) {
        if (f.head_name == opt.mask_train_head) {
            f.weight = 0;
            ++count;
        } else {
            energy |= f.has_E;
            force |= f.has_F;
            stress |= f.has_S;
        }
    }
    return count && (opt.wE == 0 || energy) && (opt.wF == 0 || force) && (opt.wS == 0 || stress);
}

struct BalancedDraw {
    std::vector<int> fixed, low, pool;
    int replay = 0, other = 0;

    bool prepare(const std::vector<Frame>& frames, const TrainOpts& opt, std::string& err) {
        auto fail = [&](const char* text) { err=text; return false; };
        // Walk backwards so the protected suffix is relative to that head,
        // even with multiple files or unrelated heads later in the input.
        int remaining=opt.protect;
        for (int i=int(frames.size())-1; i>=0; --i) {
            const Frame& f=frames[i];
            if (f.head_name==opt.low_head) {
                if (!f.has_F) return fail("--balance-low requires reference forces on every frame of that head");
                fixed.push_back(i);
                int quiet=0;
                for (int a=0;a<f.n;++a) {
                    const double* v=&f.F[3*a];
                    quiet += v[0]*v[0]+v[1]*v[1]+v[2]*v[2] < 0.25;
                }
                if (2*quiet>=f.n) low.push_back(i);
            } else if (remaining && f.head_name==opt.tail_head) {
                fixed.push_back(i);
                --remaining;
            } else pool.push_back(i);
        }
        if (remaining) return fail("--protect-tail exceeds frames for that TRAIN head");
        if (size_t(opt.replay)>low.size()) return fail("--balance-low exceeds eligible low-force TRAIN frames");
        if (fixed.size()+opt.replay>size_t(opt.epoch_samples))
            return fail("--epoch-samples cannot cover the full balanced head, replay and protected tail");
        replay=opt.replay;
        other=opt.epoch_samples-int(fixed.size())-replay;
        // Preserve the input order of required frames before permutation.
        std::reverse(fixed.begin(),fixed.end());
        std::printf("[Balance] low_head=%s base=%zu eligible=%zu replay=%d tail_head=%s protected=%d other=%d\n",
                    opt.low_head.c_str(),fixed.size()-opt.protect,low.size(),replay,
                    opt.protect ? opt.tail_head.c_str() : "-",opt.protect,other);
        return true;
    }

    void draw(std::vector<int>& order, Rng64& rng) {
        shuffle_indices(low,rng);
        shuffle_indices(pool,rng);
        order.clear();
        // Take ordinary draws from the right: appending K protected frames
        // displaces exactly K slots, without moving any other observation.
        order.insert(order.end(),low.begin(),low.begin()+replay);
        order.insert(order.end(),fixed.begin(),fixed.end());
        order.insert(order.end(),pool.end()-other,pool.end());
        shuffle_indices(order,rng);
    }
};

// ============================================================================
// 3b. Targeted regressions (--selftest): CLI strictness, extxyz malformed /
//     unwrapped handling, exactly-once head x frame weighting, nontrivial
//     head-order + species-order checkpoint transfer, freeze-S1 identity with
//     live new-head/S2 updates, unfrozen S1/S2 updates, NaN metric rejection,
//     and Gate0A shift/LUT helper guards overlapping verify_gate0a_parity.
// ============================================================================
template <typename Real>
static bool run_gate1_selftests_impl() {
    bool all_ok = true;
    int n_pass = 0, n_fail = 0;
    auto report = [&](const char* name, bool ok) {
        std::printf("[Selftest] %-58s %s\n", name, ok ? "PASS" : "FAIL");
        if (ok) ++n_pass; else ++n_fail;
        all_ok = all_ok && ok;
    };

    {
        // A trailing odd replay sample must never become the partner of
        // a displaced crystal, even across a minibatch boundary.
        std::vector<Frame> pair(2);
        for (auto& f:pair) {
            f.n=2; f.Z={1,8}; f.has_F=true; f.pos={0,0,0,1.1,0,0};
        }
        pair[1].pos[2]=.02;
        PairedDraw groups;
        bool ok=groups.add(pair,0,true) && groups.add(std::vector<Frame>(3),2,false) && groups.add(pair,5,true);
        Rng64 rng(77);
        std::vector<int> order;
        for (int epoch=0;epoch<12;++epoch) {
            groups.draw(order,rng);
            for (int i:{0,5}) {
                auto k=std::find(order.begin(),order.end(),i);
                ok &= k!=order.end() && (k-order.begin())%2==0 && k+1!=order.end() && k[1]==i+1;
            }
            std::sort(order.begin(),order.end());
            ok &= order==std::vector<int>({0,1,2,3,4,5,6});
        }
        report("paired replay: preserve doublets and every singleton",ok);
        pair[1].weight=2;
        ok=!groups.add(pair,7,true);
        pair[1].weight=1; pair[1].pos[5]=.02;
        ok &= !groups.add(pair,7,true);
        pair[1].pos[5]=0; pair[1].pos[2]=.04;
        ok &= !groups.add(pair,7,true);
        pair[1].pos[2]=.02; std::swap(pair[1].Z[0],pair[1].Z[1]);
        ok &= !groups.add(pair,7,true);
        report("paired replay: reject unequal weights, sites, step or order",ok);
    }
    {
        // Check the leading value and its first two derivatives immediately
        // inside the boundary, not just the zero branch at and above it.
        bool smooth=true;
        for (int order : {2,4}) for (Real warp : {Real(0),Real(2)}) {
            Dual<Real> p[G1_NB],dp[G1_NB];
            Real t=std::nextafter(Real(1),Real(0)),u=Real(1)-t;
            eval_cheb_basis(Dual<Real>(t,1),Real(1),Real(1),1,warp,p,dp,order);
            Real value=order==2 ? Real(35)*u*u*u : Real(792)*u*u*u*u*u;
            Real slope=-Real(order+1)*value/u, curvature=-Real(order)*slope/u;
            for (int k=0;k<G1_NB;++k) {
                smooth &= std::abs(p[k].v/value-1)<2e-5 && std::abs(dp[k].v/slope-1)<2e-5;
                smooth &= std::abs(p[k].d/slope-1)<2e-5 && std::abs(dp[k].d/curvature-1)<2e-5;
            }
            for (Real x : {Real(1),std::nextafter(Real(1),Real(2))}) {
                eval_cheb_basis(Dual<Real>(x,1),Real(1),Real(1),1,warp,p,dp,order);
                for (int k=0;k<G1_NB;++k)
                    smooth &= p[k].v==0 && p[k].d==0 && dp[k].v==0 && dp[k].d==0;
            }
        }
        report("C2 and C4 radial energy, force and curvature at cutoff",smooth);
        // At every internal knot both adjacent stencils must address the
        // same global controls with matching value, force and curvature.
        auto spline_joins=[](auto size) {
          constexpr int live=decltype(size)::value, spans=G1_SPLINE-live+1;
          bool joins=true;
          for (int j=1;j<=spans;++j) {
            Real knot=Real(j)/spans;
            Dual<Real> values[2][G1_SPLINE]{}, slopes[2][G1_SPLINE]{};
            for (int side : {0,1}) {
                Real t=std::nextafter(knot,side ? Real(2) : Real(0));
                Dual<Real> w[live],dw[live];
                int start=eval_spline_basis<live>(Dual<Real>(t,1),Real(1),Real(0),w,dw);
                for (int k=0;k<live;++k) {
                    values[side][start+k]=w[k]; slopes[side][start+k]=dw[k];
                }
            }
            for (int k=0;k<G1_SPLINE;++k) {
                Real eps=std::numeric_limits<Real>::epsilon();
                joins &= std::abs(values[0][k].v-values[1][k].v)<64*eps &&
                         std::abs(slopes[0][k].v-slopes[1][k].v)<1024*eps &&
                         std::abs(slopes[0][k].d-slopes[1][k].d)<32768*eps;
            }
          }
          return joins;
        };
        report("spline: C2 control joins and cutoff",spline_joins(std::integral_constant<int,4>{}));
        report("quintic: control joins and cutoff",spline_joins(std::integral_constant<int,6>{}));
        // Cardinal controls proportional to the Greville abscissae must
        // reproduce the warped coordinate and its slope on every span.
        bool linear=true;
        for (int j=0;j<65;++j) {
            Real t=Real(j)/65, warp=Real(1.5), u=1-t, inv=1/(1+warp*t);
            Real w[6],dw[6],p=0,q=0;
            int first=eval_spline_basis<6>(t,Real(1),warp,w,dw);
            for (int k=0;k<6;++k) {
                Real c=Real(first+k-2)/11;
                p+=c*w[k]; q+=c*dw[k];
            }
            Real e=u*u*u*(1+t*(3+t*(6+t*(10+15*t)))), de=-105*t*t*t*t*u*u;
            Real s=(1+warp)*t*inv, ds=(1+warp)*inv*inv;
            Real eps=std::numeric_limits<Real>::epsilon();
            linear &= std::abs(p-e*s)<16*eps && std::abs(q-(de*s+e*ds))<128*eps;
        }
        report("quintic: warped linear profile and force",linear);
    }

    {
        // Noncontiguous heads, vector-norm threshold, odd-sized frames and
        // an exact-fit budget. Only frame 1 may be sampled twice.
        std::vector<Frame> frames(6);
        for (int i=0;i<6;++i) {
            Frame& f=frames[i];
            f.head_name=i==1 || i==3 ? "quiet" : i==5 ? "extra" : "tail";
            f.n=3; f.has_F=true; f.F={0.3,0.3,0.3, 0.5,0,0, 0,0,0};
        }
        frames[1].F[3]=0.49;
        TrainOpts o;
        o.low_head="quiet"; o.tail_head="tail"; o.replay=1; o.protect=2; o.epoch_samples=5;
        std::string e;
        BalancedDraw plan;
        bool ok=plan.prepare(frames,o,e);
        if (ok) {
            Rng64 rng(41);
            std::vector<int> order;
            plan.draw(order,rng);
            std::sort(order.begin(),order.end());
            ok=order==std::vector<int>({1,1,2,3,4});
        }
        report("sampling: protected suffix and distinct low-frame replay",ok);
        o.epoch_samples=6;
        BalancedDraw old, extended;
        bool matched=old.prepare(frames,o,e);
        auto fuller=frames;
        fuller.push_back(frames[4]);
        ++o.protect;
        matched=matched && extended.prepare(fuller,o,e);
        if (matched) {
            Rng64 a(42),b(42);
            std::vector<int> before,after;
            for (int ep=0;ep<3;++ep) {
                old.draw(before,a);
                extended.draw(after,b);
                int changes=0;
                for (int i=0;i<6;++i) {
                    if (before[i]==after[i]) continue;
                    ++changes;
                    matched=matched && after[i]==6 && (before[i]==0 || before[i]==5);
                }
                matched=matched && changes==1;
            }
        }
        report("sampling: appending one donor displaces one ordinary draw",matched);
        --o.protect;
        o.epoch_samples=4;
        report("sampling: reject impossible coverage", !BalancedDraw{}.prepare(frames,o,e));
        o.epoch_samples=6; o.replay=2;
        report("sampling: reject insufficient eligible frames", !BalancedDraw{}.prepare(frames,o,e));
        o.replay=1; frames[3].has_F=false;
        report("sampling: reject missing force labels", !BalancedDraw{}.prepare(frames,o,e));
    }
    {
        std::vector<Frame> frames(3);
        frames[0].Z={14}; frames[1].Z={8,8,8}; frames[2].Z={8,8,14};
        frames[0].weight=0.25; frames[1].weight=0.75; frames[2].weight=0.5;
        size_t count;
        report("loss: elemental multiplier preserves compounds and existing frame weights",
               weight_unary<Real>(frames,4,count) && count==2 && frames[0].weight==1 &&
               frames[1].weight==3 && frames[2].weight==0.5);
        TrainOpts o;
        o.mask_train_head = "aux";
        frames[0].head_name = frames[2].head_name = "aux";
        frames[1].head_name = "main";
        frames[0].has_S = frames[1].has_F = frames[1].has_E = true;
        frames[1].has_S = false;
        report("loss: masking the only stress labels is invalid", !mask_train_head(frames,o,count));
        o.wS = 0;
        report("loss: mask repeated source, preserve active elemental weight",
               mask_train_head(frames,o,count) && count==2 && frames[0].weight==0 &&
               frames[1].weight==3 && frames[2].weight==0);
        o.mask_train_head = "absent";
        report("loss: reject absent training loss mask", !mask_train_head(frames,o,count));
    }
    {
        // Nine alkali-halide pairs span two iterations of the warp reduction.
        // A Na-F signal must reach K-Cl but neither Na-Na nor F-Cl.
        Vocab v;
        for (int z:{11,9,19,17,37,35}) v.get_or_add_z(z);
        v.get_or_add_head("test",1.);
        LoupFConfig cfg;
        cfg.s1_regime=1;
        LoupFModel<Real> m;
        m.init(cfg,v,37);
        const auto& c=m.cfg;
        PairBasis<Real> basis;
        bool ok=basis.prepare(c,false);
        int n=c.off.total;
        auto get=[&](Real* src) {
            std::vector<Real> dst(n);
            LFG1_CUDA_CHECK(cudaMemcpy(dst.data(),src,n*sizeof(Real),cudaMemcpyDeviceToHost));
            return dst;
        };
        auto put=[&](Real* dst,const std::vector<Real>& src) {
            LFG1_CUDA_CHECK(cudaMemcpy(dst,src.data(),n*sizeof(Real),cudaMemcpyHostToDevice));
        };
        auto initial=get(m.d_P);
        std::vector<Real> zero(n),pulse(n);
        int i=c.off.G_pair1+G1_N_BASIS1*g1_sym_pair(0,1,6)+15;
        int j=c.off.G_pair2+4*g1_sym_pair(2,3,6)+3;
        pulse[i]=pulse[j]=9;
        put(m.d_ema,zero);
        put(m.d_gP,pulse);
        if (ok) {
            basis.template apply<PairOp::Encode>(m);
            basis.template apply<PairOp::Pullback>(m);
            put(m.d_ema,pulse);
            basis.template apply<PairOp::Decode>(m);
            auto live=get(m.d_P),ema=get(m.d_ema),grad=get(m.d_gP);
            for (int k=0;k<n;++k)
                ok &= std::abs(live[k]-initial[k])<Real(1e-6);
            for (int a=0;a<6;++a) for (int b=a;b<6;++b) {
                int p=g1_sym_pair(a,b,6);
                for (int k:{c.off.G_pair1+G1_N_BASIS1*p+15,c.off.G_pair2+4*p+3}) {
                    Real expected=(a%2==b%2) ? Real(0) : (k==i || k==j) ? Real(5) : Real(.5);
                    ok &= ema[k]==expected && grad[k]==expected;
                }
            }
        }
        report("pair basis: preserve live function and share two gate adjoints by chemistry",ok);
    }
    {
        // Append absent species to the same three observations. Span
        // single-warp, multi-warp, strided and cross-CTA reductions. The
        // second step reverses one sign against its momentum.
        const int lengths[]={3,193,777,1871,lrsk_opt::kAdamStride+3};
        int total=0;
        for (int n:lengths) total+=n;
        std::vector<TrainReal> host(total,0);
        TrainReal *p,*g;
        size_t bytes=total*sizeof(TrainReal);
        LFG1_CUDA_CHECK(cudaMalloc(&p,bytes));
        LFG1_CUDA_CHECK(cudaMalloc(&g,bytes));
        LFG1_CUDA_CHECK(cudaMemset(p,0,bytes));
        LoupFSoapOptimizer<TrainReal> so;
        so.cfg.active_caution=true;
        int off=0;
        for (int n:lengths) {
            so.add_param(p+off,g+off,nullptr,n,false);
            host[off]=host[off+n/2]=host[off+n-1]=TrainReal(.1);
            off+=n;
        }
        LFG1_CUDA_CHECK(cudaMemcpy(g,host.data(),bytes,cudaMemcpyHostToDevice));
        so.step(.01,1);
        off=0;
        for (int n:lengths) { host[off+n/2]=TrainReal(-.01); off+=n; }
        LFG1_CUDA_CHECK(cudaMemcpy(g,host.data(),bytes,cudaMemcpyHostToDevice));
        so.step(.01,2);
        LFG1_CUDA_CHECK(cudaMemcpy(host.data(),p,bytes,cudaMemcpyDeviceToHost));
        bool ok=true;
        off=0;
        for (int n:lengths) {
            for (int k=0;k<n;++k) {
                double expected=k==0 || k==n-1 ? -.0175 : k==n/2 ? -.0075 : 0;
                ok &= std::abs(host[off+k]-expected)<1e-8;
            }
            off+=n;
        }
        report("active caution: sparse updates independent of absent species and tile count",ok);
        cudaFree(p); cudaFree(g);
    }
    {
        // One impulse, two silent batches (ordinary + refresh), then
        // another impulse. An absent element must not drift for hundreds
        // of updates. A different block in the same field stays active.
        using R=TrainReal;
        const int shape[][2]={{2,2},{16,64},{70,3},{20,20},{18,65},{3,133}};
        int n=0;
        for (auto& ab:shape) n+=ab[0]*ab[1];
        const size_t bytes=2*n*sizeof(R);
        std::vector<R> grad(2*n),first(2*n),now(2*n),ema(2*n);
        R *p,*g,*avg;
        LFG1_CUDA_CHECK(cudaMalloc(&p,bytes));
        LFG1_CUDA_CHECK(cudaMalloc(&g,bytes));
        LFG1_CUDA_CHECK(cudaMalloc(&avg,bytes));
        LFG1_CUDA_CHECK(cudaMemset(p,0,bytes));
        LFG1_CUDA_CHECK(cudaMemset(avg,0,bytes));
        LoupFSoapOptimizer<R> so;
        so.cfg.active_soap=true;
        so.cfg.soap_refresh=3;
        so.cfg.ema_decay=.5;
        int pid=so.add_param(p,g,avg,2*n,true);
        int off=0;
        for (int copy=0;copy<2;++copy) for (auto& ab:shape) {
            so.add_soap_block(pid,off,ab[0],ab[1]);
            off+=ab[0]*ab[1];
            grad[off-1]=R(.1);
        }
        LFG1_CUDA_CHECK(cudaMemcpy(g,grad.data(),bytes,cudaMemcpyHostToDevice));
        so.step(.01,1);
        LFG1_CUDA_CHECK(cudaMemcpy(first.data(),p,bytes,cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemset(g,0,n*sizeof(R)));
        so.step(.01,2);
        so.step(.01,3);
        LFG1_CUDA_CHECK(cudaMemcpy(now.data(),p,bytes,cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(ema.data(),avg,bytes,cudaMemcpyDeviceToHost));
        bool ok=true;
        for (int i=0;i<n;++i)
            // EMA warmup caps the three decays at 2/11, 3/12, 4/13.
            ok &= now[i]==first[i] && std::abs(ema[i]-(1.-2./143)*first[i])<1e-8;
        LFG1_CUDA_CHECK(cudaMemcpy(g,grad.data(),bytes,cudaMemcpyHostToDevice));
        so.step(.01,4);
        LFG1_CUDA_CHECK(cudaMemcpy(ema.data(),p,bytes,cudaMemcpyDeviceToHost));
        off=0;
        for (auto& ab:shape) {
            off+=ab[0]*ab[1];
            const int j=off-1;
            ok &= first[j]<-.01 && now[j+n]<first[j+n] && ema[j]<first[j];
        }
        report("active SOAP: silent blocks hold, EMA advances and gradients reactivate",ok);
        cudaFree(p); cudaFree(g); cudaFree(avg);
    }
    for (bool center : {false,true}) {
        // An orthogonal basis permutation exposes a stale diagonal entry.
        // Compare positive and negative impulses with a fixed-basis block,
        // including transposition, a wide block and a split last chunk.
        using R=TrainReal;
        const int shape[][2]={{2,2},{16,64},{70,3},{20,20},{18,65},{3,133}};
        int n=0;
        for (auto& ab:shape) n+=ab[0]*ab[1];
        const size_t bytes=2*n*sizeof(R);
        std::vector<R> grad(2*n),now(2*n);
        R *p,*g;
        LFG1_CUDA_CHECK(cudaMalloc(&p,bytes));
        LFG1_CUDA_CHECK(cudaMalloc(&g,bytes));
        LFG1_CUDA_CHECK(cudaMemset(p,0,bytes));
        LoupFSoapOptimizer<R> so;
        so.cfg.soap_guard=!center;
        so.cfg.soap_center=center;
        so.cfg.soap_audit=true;
        so.cfg.soap_b1=so.cfg.soap_b2=.5;
        so.cfg.soap_lr_mult=1;
        int pid=so.add_param(p,g,nullptr,2*n,true);
        int off=0;
        for (int copy=0;copy<2;++copy) for (auto& ab:shape) {
            so.add_soap_block(pid,off,ab[0],ab[1]);
            off+=ab[0]*ab[1];
            grad[off-1]=R(ab[0]%2 ? -.1 : .1);
        }
        LFG1_CUDA_CHECK(cudaMemcpy(g,grad.data(),bytes,cudaMemcpyHostToDevice));
        so.step(.01,1);
        const size_t blocks=sizeof(shape)/sizeof(shape[0]);
        for (size_t k=0;k<blocks;k++) {
            const auto& a=so.h_mats[k];
            std::vector<R> q(a.m*a.m);
            for (int i=0;i<a.m;++i) q[i*a.m+a.m-1-i]=R(1);
            LFG1_CUDA_CHECK(cudaMemcpy(so.d_ws+a.Qm,q.data(),q.size()*sizeof(R),cudaMemcpyHostToDevice));
        }
        LFG1_CUDA_CHECK(cudaMemset(g,0,bytes));
        so.step(.01,2);
        so.collect_peaks();
        LFG1_CUDA_CHECK(cudaMemcpy(now.data(),p,bytes,cudaMemcpyDeviceToHost));
        bool ok=true;
        off=0;
        for (size_t k=0;k<blocks;k++) {
            off+=shape[k][0]*shape[k][1];
            const double sign=grad[off-1]>0 ? -1 : 1;
            const double fixed=sign*.01*(1.+1./std::sqrt(3.));
            ok &= (center ? so.peaks[k]==0 : so.peaks[k]>1e6) && so.peaks[blocks+k]==0 &&
                  std::abs(now[off-1]-(center ? fixed : sign*.02))<1e-7 &&
                  std::abs(now[off-1+n]-fixed)<1e-7;
        }
        so.collect_peaks();
        for (float v:so.peaks) ok &= v==0;
        if (center) {
            // g, zero, -g at beta=1/2: mean=-3g/7, second=5g^2/7.
            for (R& v:grad) v=-v;
            LFG1_CUDA_CHECK(cudaMemcpy(g,grad.data(),bytes,cudaMemcpyHostToDevice));
            so.step(.01,3);
            LFG1_CUDA_CHECK(cudaMemcpy(now.data(),p,bytes,cudaMemcpyDeviceToHost));
            for (int i=0;i<2*n;++i) {
                const double sign=(grad[i]>0)-(grad[i]<0);
                ok &= std::abs(now[i]-sign*.01*(1.+1./std::sqrt(3.)-3./std::sqrt(35.)))<1e-7;
            }
        }
        report(center ? "SOAP center: projected impulse, idle, reversal match raw moments" :
                        "SOAP guard: rotated stale history bounded, fixed basis unchanged",ok);
        cudaFree(p); cudaFree(g);
    }
    // ---- 1. CLI parser/validator ----
    {
        auto try_parse = [](std::vector<std::string> args, TrainOpts& o, std::string& e) -> bool {
            std::vector<char*> av;
            av.push_back((char*)"loup_f_train");
            for (auto& s : args) av.push_back(s.data());
            return parse_cli((int)av.size(), av.data(), o, e);
        };
        auto try_full = [&](std::vector<std::string> args, std::string& e) -> bool {
            TrainOpts o;
            return try_parse(args, o, e) && validate_cli(o, e);
        };
        std::string e;
        report("cli: unknown flag rejected", !try_full({"--bogus"}, e));
        report("cli: missing value at end rejected", !try_full({"--epochs"}, e));
        report("cli: missing value before next flag rejected", !try_full({"--epochs", "--lr", "0.1"}, e));
        report("cli: --train-head without NAME= rejected", !try_full({"--train-head", "file.xyz"}, e));
        report("cli: duplicate singleton --seed rejected", !try_full({"--seed", "1", "--seed", "2"}, e));
        report("cli: shuffle seed overflow rejected", !try_full({"--smoke","--draw-seed","18446744073709551616"},e));
        report("cli: --H1 65 rejected (kernel h1[64] bound)", !try_full({"--H1", "65", "--epochs", "1", "--train-head", "t=a.xyz"}, e));
        report("cli: --k2 7 rejected outside S1-F", !try_full({"--k2", "7", "--epochs", "1", "--train-head", "t=a.xyz"}, e));
        report("cli: --init-head without --init-trunk rejected", !try_full({"--init-head", "dft=teacher"}, e));
        report("cli: --load-ckpt + --init-trunk rejected", !try_full({"--load-ckpt", "a.loupf", "--init-trunk", "b.loupf"}, e));
        report("cli: --head-weight for unknown head rejected", !try_full({"--head-weight", "ghost=0.5", "--train-head", "teacher=a.xyz"}, e));
        report("cli: unary weighting cannot change evaluation",
               !try_full({"--load-ckpt","a.loupf","--valid-head","t=v.xyz","--unary-weight","4"},e));
        report("cli: source mask rejects evaluation and partial draws",
               !try_full({"--load-ckpt","a.loupf","--valid-head","t=v.xyz","--mask-train-head","t"},e) &&
               !try_full({"--train-head","t=x.xyz","--train-head","u=y.xyz","--epoch-samples","4","--mask-train-head","u"},e));
        report("cli: cfg flag with --load-ckpt rejected", !try_full({"--load-ckpt", "a.loupf", "--valid-head", "teacher=v.xyz", "--rc1", "5.0"}, e));
        report("cli: no core override on resume", !try_full({"--load-ckpt", "a.loupf", "--train-head", "teacher=t.xyz", "--epochs", "1", "--zbl", "2"}, e));
        report("cli: Cavity direct TRAIN and V42 metadata, no geometry or mixed-family overrides",
               try_full({"--f4","G","--train-head","m=t.xyz","--epochs","1"},e) &&
               try_full({"--f4","H","--load-ckpt","a.loupf","--train-head","m=t.xyz","--epochs","1"},e) &&
               !try_full({"--f4","B","--rc1","4","--train-head","m=t.xyz","--epochs","1"},e) &&
               !try_full({"--f4","I","--train-head","m=t.xyz","--epochs","1"},e) &&
               !try_full({"--f4","G","--facto-s","1","--load-ckpt","a.loupf","--train-head","m=t.xyz","--epochs","1"},e));
        report("cli: shifted core allowed for target refit", try_full({"--init-trunk", "a.loupf", "--train-head", "teacher=t.xyz", "--zbl", "2"}, e));
        report("cli: pair noise cannot reinitialize transferred gates",
               !try_full({"--init-trunk", "a.loupf", "--train-head", "teacher=t.xyz", "--s1-regime", "1", "--pair-noise", "0.1"}, e));
        report("cli: pair noise cannot override checkpoint weights",
               !try_full({"--load-ckpt", "a.loupf", "--valid-head", "teacher=v.xyz", "--pair-noise", "0.1"}, e));
        report("cli: --train-head in load-eval rejected", !try_full({"--load-ckpt", "a.loupf", "--train-head", "teacher=t.xyz", "--valid-head", "teacher=v.xyz"}, e));
        TrainOpts o;
        bool ok = try_parse({"--train-head", "teacher=a.xyz", "--train-head", "teacher=b.xyz",
                             "--valid-head", "teacher=c.xyz", "--epochs", "2"}, o, e)
               && validate_cli(o, e);
        report("cli: repeated same-head files accepted", ok && o.train_heads.size() == 2 && o.valid_heads.size() == 1);
        TrainOpts o2;
        ok = try_parse({"--load-ckpt", "a.loupf", "--valid-head", "teacher=v.xyz"}, o2, e) && validate_cli(o2, e);
        report("cli: bare --load-ckpt + valid accepted (eval mode)", ok);
    }

    // ---- 2. ExtXYZ: malformed inputs, exactly-once weighting, unwrapped periodic ----
    {
        auto write_tmp = [](const std::string& path, const std::string& content) -> bool {
            std::ofstream f(path);
            f << content;
            return f.good();
        };
        const std::string good_hdr =
            "Lattice=\"5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 5.0\" pbc=\"T T T\" energy=-2.0 "
            "stress=\"0.01 0.01 0.01 0.0 0.0 0.0\" weight=0.4 head=teacher "
            "Properties=species:S:1:pos:R:3:forces:R:3\n";
        const std::string p_unwrapped = "gate1_selftest_unwrapped.xyz";
        const std::string p_wrapped   = "gate1_selftest_wrapped.xyz";
        const std::string p_bad       = "gate1_selftest_bad.xyz";
        std::string err;
        std::vector<Frame> frs;

        bool ok = write_tmp(p_unwrapped, "2\n" + good_hdr +
            "Si 0.4 0.0 0.0 0.1 0.0 0.0\nO 5.9 0.2 0.1 -0.1 0.0 0.0\n");
        ok = ok && load_extxyz_checked(p_unwrapped, frs, "teacher", "teacher", 2.5, &err);
        report("extxyz: valid unwrapped file loads; weight = 2.5*0.4 once",
               ok && frs.size() == 1 && std::fabs(frs[0].weight - 1.0) < 1e-12);
        if (ok) {
            // DevBatch frame weight must be exactly head_w * frame_w (no second head-weight multiply)
            Vocab v2;
            std::vector<Frame> frs2;
            bool ok2 = read_extxyz_checked(p_unwrapped, v2, "teacher", 2.5, true, frs2, &err);
            double dev_w = -1.0;
            if (ok2) {
                DevBatch<Real> batch;
                std::vector<const Frame*> ptrs = {&frs2[0]};
                batch.upload(ptrs, v2);
                Real hw_host = Real(0);
                LFG1_CUDA_CHECK(cudaMemcpy(&hw_host, batch.fr_w, sizeof(Real), cudaMemcpyDeviceToHost));
                dev_w = (double)hw_host;
                batch.free_all();
            }
            report("extxyz+DevBatch: fr_w == head_w*frame_w == 1.0 exactly once",
                   ok2 && std::fabs((double)v2.head_weights[0] - 2.5) < 1e-12 && std::fabs(dev_w - 1.0) < 1e-6);
            // Unwrapped neighbor: raw dx=5.5 must find the -1-cell image at dx=0.5
            EdgeList el;
            build_frame_csr(frs[0], 2.0, el);
            bool edge_ok = false;
            for (int e = el.row[0]; e < el.row[1]; ++e)
                if (el.col[e] == 1 && std::fabs(el.dx[e] - 0.5) < 1e-12 &&
                    std::fabs(el.dy[e] - 0.2) < 1e-12 && std::fabs(el.dz[e] - 0.1) < 1e-12)
                    edge_ok = true;
            report("extxyz: unwrapped coords find correct periodic image", edge_ok);
            // Same edge on wrapped coords must give identical displacement
            write_tmp(p_wrapped, "2\n" + good_hdr +
                "Si 0.4 0.0 0.0 0.1 0.0 0.0\nO 0.9 0.2 0.1 -0.1 0.0 0.0\n");
            std::vector<Frame> frw;
            EdgeList elw;
            bool okw = load_extxyz_checked(p_wrapped, frw, "teacher", "teacher", 1.0, &err);
            if (okw) build_frame_csr(frw[0], 2.0, elw);
            bool wrap_ok = false;
            if (okw) for (int e = elw.row[0]; e < elw.row[1]; ++e)
                if (elw.col[e] == 1 && std::fabs(elw.dx[e] - 0.5) < 1e-12) wrap_ok = true;
            report("extxyz: wrapped coords give same image displacement", ok && wrap_ok);
            // Gate0A shift representability: -1 cell OK, -2 cells (10.9 unwrapped) rejected
            std::vector<float4> shifts(27, make_float4(0, 0, 0, 0));
            for (int sx = -1; sx <= 1; ++sx)
                for (int sy = -1; sy <= 1; ++sy)
                    for (int sz = -1; sz <= 1; ++sz)
                        shifts[(sx+1)*9+(sy+1)*3+(sz+1)] = make_float4(5.0f*sx, 5.0f*sy, 5.0f*sz, 0.0f);
            int sc1 = gate0a_shift_code(5.5, 0.2, 0.1, 0.5, 0.2, 0.1, shifts, 1e-3, nullptr);
            int sc2 = gate0a_shift_code(10.5, 0.2, 0.1, 0.5, 0.2, 0.1, shifts, 1e-3, nullptr);
            report("gate0a: +-1 cell shift accepted, +-2 cells rejected (no nearest shift)",
                   sc1 >= 0 && sc2 < 0);
            // Truly unwrapped CSR (+10.9) still builds the edge the parity check must reject
            write_tmp(p_bad, "2\n" + good_hdr +
                "Si 0.4 0.0 0.0 0.1 0.0 0.0\nO 10.9 0.2 0.1 -0.1 0.0 0.0\n");
            std::vector<Frame> frb;
            EdgeList elb;
            bool okb = load_extxyz_checked(p_bad, frb, "teacher", "teacher", 1.0, &err);
            if (okb) build_frame_csr(frb[0], 2.0, elb);
            int sc3 = -2;
            if (okb) for (int e = elb.row[0]; e < elb.row[1]; ++e)
                if (elb.col[e] == 1)
                    sc3 = gate0a_shift_code(10.5, 0.2, 0.1, elb.dx[e], elb.dy[e], elb.dz[e], shifts, 1e-3, nullptr);
            report("gate0a: CSR edge needing >27-table shift is rejected", okb && sc3 < 0);
        }
        struct BadCase { const char* name; const char* content; };
        const BadCase bad_cases[] = {
            {"extxyz: truncated frame rejected",
             "3\nLattice=\"5 0 0 0 5 0 0 0 5\" pbc=\"T T T\" energy=-1.0 Properties=species:S:1:pos:R:3:forces:R:3\nSi 0 0 0 0 0 0\nO 1 0 0 0 0 0\n"},
            {"extxyz: unknown species rejected",
             "1\nenergy=-1.0 Properties=species:S:1:pos:R:3\nXx 0 0 0\n"},
            {"extxyz: NaN position rejected",
             "1\nenergy=-1.0 Properties=species:S:1:pos:R:3\nSi nan 0 0\n"},
            {"extxyz: malformed pbc rejected",
             "1\nLattice=\"5 0 0 0 5 0 0 0 5\" pbc=\"T F\" energy=-1.0 Properties=species:S:1:pos:R:3\nSi 0 0 0\n"},
            {"extxyz: singular periodic cell rejected",
             "1\nLattice=\"0 0 0 0 0 0 0 0 0\" pbc=\"T T T\" energy=-1.0 Properties=species:S:1:pos:R:3\nSi 0 0 0\n"},
            {"extxyz: bad atom count rejected", "two\nfoo\nSi 0 0 0\n"},
        };
        for (const auto& bc : bad_cases) {
            std::vector<Frame> fb;
            std::string be;
            bool wok = write_tmp(p_bad, bc.content);
            bool lok = wok && load_extxyz_checked(p_bad, fb, "teacher", "teacher", 1.0, &be);
            report(bc.name, wok && !lok);
        }
        {
            // Loader accepts unlabelled frames; the trainer dataset contract must reject them
            std::vector<Frame> fu;
            std::string ue;
            bool wok = write_tmp(p_bad, "1\nProperties=species:S:1:pos:R:3\nSi 0 0 0\n");
            bool lok = wok && load_extxyz_checked(p_bad, fu, "teacher", "teacher", 1.0, &ue);
            std::string ve;
            bool vok = lok && validate_frames_labeled(fu, "Train", false, true, false, ve);
            report("dataset contract: unlabelled frame rejected", lok && !vok);
        }
        {
            std::vector<uint4> lut_ok = {make_uint4(0, 0, 0, 0)};
            std::vector<uint4> lut_bad = {make_uint4(0x7e000000u, 0, 0, 0)}; // +inf FP16 half
            report("gate0a: LUT finite check (inf FP16 bin rejected)",
                   gate0a_lut_all_finite_h16(lut_ok) && !gate0a_lut_all_finite_h16(lut_bad));
        }
        std::remove(p_unwrapped.c_str());
        std::remove(p_wrapped.c_str());
        std::remove(p_bad.c_str());
    }

    // Check the standalone physical core, independent of any learned residual.
    {
        bool repulsive = true, fd = true, smooth = true;
        for (auto z : {std::pair<int,int>{1,1}, {8,8}, {8,22}, {55,87}}) {
            const auto p = make_zbl_pair(z.first,z.second,2);
            const double R = p.rs;
            auto at = [&](double r) {
                double v, dv;
                eval_shifted_zbl(p,r,v,dv);
                return std::pair<double,double>{v,dv};
            };
            for (double t : {0.8,0.3,0.01,1e-4,1e-6}) {
                const double r = R*(1-t), h = 1e-4*R*std::min(t,0.01);
                const auto [v,dv] = at(r);
                const double d = (at(r+h).first-at(r-h).first)/(2*h);
                repulsive &= v > 0 && dv < 0;
                fd &= std::abs(d-dv) < 5e-6*std::abs(dv);
            }
            // Cubic value and quadratic slope imply zero limiting curvature.
            const auto [v1,d1] = at(R*(1-1e-6));
            const auto [v2,d2] = at(R*(1-2e-6));
            const auto [v0,d0] = at(R);
            const auto [vo,doo] = at(R*(1+1e-6));
            smooth &= v0 == 0 && d0 == 0 && vo == 0 && doo == 0 &&
                      std::abs(v2/v1-8) < 1e-3 && std::abs(d2/d1-4) < 1e-3;
        }
        report("ZBL 2: positive energy, repulsive slope", repulsive);
        report("ZBL 2: radial FD down to 1e-6 inside join", fd);
        report("ZBL 2: C2 closure at pair-specific cutoff", smooth);

        Vocab v;
        const int oxygen = v.get_or_add_z(8), hydrogen = v.get_or_add_z(1);
        v.get_or_add_z(87); // inactive large species must not enlarge the frame cutoff
        const ZblTable core(2,v);
        auto evaluate = [&](Frame& f) {
            build_frame_neighbors(f,1.3,0.7,0.0);
            precompute_frame_zbl(f,core);
            return f.E_zbl;
        };
        Frame f;
        f.n=2; f.Z={1,1}; f.sp={hydrogen,hydrogen};
        f.pbc[0]=f.pbc[1]=f.pbc[2]=0;
        f.pos={0,0,0,0.7414,0,0};
        bool bonds = evaluate(f)==0 && f.F_zbl[0]==0;
        f.Z={8,8}; f.sp={oxygen,oxygen}; f.pos[3]=1.208;
        report("ZBL 2: no core on equilibrium H2 or O2", bonds && evaluate(f)==0 && f.F_zbl[0]==0);

        // Independent full-pair Taylor subtraction, not the directed kernel.
        auto pair_energy = [](double r) {
            const double R=1.8*kCovRad[8], dr=r-R;
            const double au=0.8854*0.529177210903/(2*std::pow(8.0,0.23));
            double e=0;
            for (int k=0;k<4;++k) {
                double b=ZBL_D[k]/au, a=b+1/R;
                e += ZBL_KE*64*ZBL_C[k]*(std::exp(-b*r)/r -
                    std::exp(-b*R)/R*(1-a*dr+0.5*(a*a+1/(R*R))*dr*dr));
            }
            return e;
        };
        f.pos[3]=0.9;
        const double full = evaluate(f), h=1e-6;
        const double d = (pair_energy(0.9+h)-pair_energy(0.9-h))/(2*h);
        report("ZBL 2: isolated pair E/F signs, counting and virial",
               std::abs(full-pair_energy(0.9))<1e-10 && f.F_zbl[0]<0 &&
               std::abs(f.F_zbl[0]-d)<1e-6 && f.F_zbl[0]==-f.F_zbl[3] &&
               std::abs(f.W_zbl[0]-0.9*d)<1e-6);
        precompute_frame_zbl(f,ZblTable(1,v));
        report("ZBL 1: old O-O cutoff preserved", f.E_zbl==0 && f.F_zbl[0]==0);

        // Exactly two inequivalent O-O bonds along a tilted periodic axis.
        f.pbc[0]=1; f.cell[0]=1.68; f.cell[1]=0.22; f.cell[2]=0.11;
        f.pos={0,0,0,0.79,0.19,-0.12};
        double expected = pair_energy(std::hypot(0.79,0.19,-0.12)) +
                          pair_energy(std::hypot(-0.89,-0.03,-0.23));
        bool images = std::abs(evaluate(f)-expected)<1e-9;
        constexpr int a[6]={0,1,2,0,0,1}, b[6]={0,1,2,1,2,2};
        for (int k=0;k<6;++k) {
            auto strained = [&](double eps) {
                Frame q=f;
                q.pos[3+a[k]] += eps*f.pos[3+b[k]];
                for (int i=0;i<3;++i) q.cell[3*i+a[k]] += eps*f.cell[3*i+b[k]];
                return evaluate(q);
            };
            double w=(strained(h)-strained(-h))/(2*h);
            images &= std::abs(w-f.W_zbl[k]) < 1e-6;
        }
        report("ZBL 2: mixed PBC multi-image energy and all six strain FD", images);
    }

    // ---- 3. Nontrivial head-order + species-order transfer, freeze identity, live updates, NaN metrics ----
    {
        auto make_cfg = [](int freeze) {
            LoupFConfig c{};
            c.s1_kind = 0; c.s1_regime = 0; c.p_dim = 14; c.sw_mode = SW_ARITH;
            c.coll_on = 1; c.tail_k = 3; c.basis_r2 = 1; c.zbl_on = 1;
            c.rc1 = 3.8; c.rc2 = 4.6; c.rc_tail = 4.9; c.warp1 = 0.0; c.warp2 = 0.0;
            c.k2 = 2; c.H1 = 8; c.H_exp = 4; c.freeze_s1 = freeze; c.scale = 1.7;
            return c;
        };
        auto make_src_vocab = []() {
            Vocab v;
            v.get_or_add_z(14, 3); // Si first in source
            v.get_or_add_z(8, 2);  // O second
            v.get_or_add_head("teacher", 1.0);
            v.e0.assign((size_t)v.n_heads * v.S, 0.0);
            return v;
        };
        auto make_dst_vocab = []() {
            Vocab v;
            v.get_or_add_z(8, 2);  // O first in target (species order swapped)
            v.get_or_add_z(14, 3); // Si second
            v.get_or_add_head("dft", 1.0);     // new head FIRST in target
            v.get_or_add_head("teacher", 1.0); // exact-match head second
            v.e0.assign((size_t)v.n_heads * v.S, 0.0);
            return v;
        };
        const std::string ckpt_path = "gate1_selftest_src.loupf";
        Vocab srcv = make_src_vocab();
        Vocab dstv = make_dst_vocab();
        srcv.e0[0]=-5.1;
        srcv.e0[1]=-7.7;
        {
            auto c = make_cfg(0);
            c.s1_regime = 1;
            LoupFModel<Real> m;
            auto initialized = [&](double noise) {
                m.init(c, srcv, 7ULL, noise);
                std::vector<Real> p(m.cfg.off.total);
                LFG1_CUDA_CHECK(cudaMemcpy(p.data(), m.d_P, p.size()*sizeof(Real), cudaMemcpyDeviceToHost));
                return p;
            };
            const auto random = initialized(1.0);
            const auto common = initialized(0.0);
            const auto& o = m.cfg.off;
            auto in_gate = [&](int i, int off, int width) {
                return i >= off && i < off + m.cfg.n_pairs * width;
            };
            bool aligned = true;
            for (int i = 0; i < o.total; ++i) {
                bool gate = in_gate(i, o.G_pair1, G1_N_BASIS1) || in_gate(i, o.G_pair2, 4);
                aligned &= common[i] == (gate ? Real(0.5) : random[i]);
            }
            report("zero pair noise aligns only radial gates, preserving seed stream", aligned);
        }
        const int H1 = 8;
        std::vector<Real> src_W1, src_uhead_teacher, src_chi, src_tail;
        bool xfer_ok = false;
        {
            LoupFModel<Real> src;
            src.init(make_cfg(0), srcv, 7ULL);
            const auto& C = src.cfg;
            std::vector<Real> hP(C.off.total);
            LFG1_CUDA_CHECK(cudaMemcpy(hP.data(), src.d_P, (size_t)C.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
            for (int s = 0; s < C.S; ++s) {
                for (int h = 0; h < H1; ++h)
                    hP[C.off.u_head + (0 * C.S + s) * H1 + h] = Real((s + 1) * 10.0 + 0.01 * h); // distinctive per source species
                hP[C.off.chi + s] = Real(100.0 + s);
            }
            for (int p = 0; p < C.n_pairs * C.tail_k; ++p) hP[C.off.W_tail + p] = Real(10.0 * p + 0.001 * p);
            src_W1.assign(hP.begin() + C.off.W1, hP.begin() + C.off.W1 + C.D_in1 * C.H1);
            src_uhead_teacher.assign(hP.begin() + C.off.u_head, hP.begin() + C.off.u_head + C.S * H1);
            src_chi = {hP[C.off.chi + 0], hP[C.off.chi + 1]};
            src_tail.assign(hP.begin() + C.off.W_tail, hP.begin() + C.off.W_tail + C.n_pairs * C.tail_k);
            LFG1_CUDA_CHECK(cudaMemcpy(src.d_P, hP.data(), (size_t)C.off.total * sizeof(Real), cudaMemcpyHostToDevice));
            LFG1_CUDA_CHECK(cudaMemcpy(src.d_ema, hP.data(), (size_t)C.off.total * sizeof(Real), cudaMemcpyHostToDevice));
            xfer_ok = src.save_ckpt(ckpt_path);
        }
        report("transfer: source checkpoint written", xfer_ok);
        if (xfer_ok) {
            LoupFModel<Real> shifted, reloaded, legacy;
            auto updated = make_cfg(0);
            updated.zbl_on = 2;
            shifted.init(updated,srcv,7ULL);
            std::string err;
            const std::string path = "gate1_selftest_shifted.loupf";
            bool upgraded = shifted.init_trunk_from_ckpt(ckpt_path,{},true,&err) &&
                            shifted.save_ckpt(path) && reloaded.load_ckpt(path,&err) &&
                            reloaded.cfg.zbl_on == 2 && shifted.init_trunk_from_ckpt(path,{},true,&err);
            report("transfer: V3 -> shifted refit, V4 reload and transfer", upgraded);
            legacy.init(make_cfg(0),srcv,7ULL);
            report("transfer: V4 -> legacy downgrade rejected",
                   upgraded && !legacy.init_trunk_from_ckpt(path,{},true,&err));
            if (upgraded) {
                // Relabel the intact V4 body as V3: legacy readers must never
                // silently interpret the shifted core as a boolean switch.
                std::fstream file(path,std::ios::binary|std::ios::in|std::ios::out);
                uint32_t version=3;
                file.write("LOUPFV3",8);
                file.write(reinterpret_cast<const char*>(&version),sizeof(version));
                file.close();
                typename LoupFModel<Real>::CkptData bad;
                report("checkpoint: reject V3 containing mode 2",
                       file.good() && !LoupFModel<Real>::read_ckpt_file(path,bad,&err) &&
                       err.find("ZBL")!=std::string::npos);
            }
            std::remove(path.c_str());
        }

        auto make_frames = [&](const Vocab& v) {
            std::vector<Frame> frs(2);
            int dft_id = -1;
            for (int h = 0; h < v.n_heads; ++h) if (v.head_names[h] == "dft") dft_id = h;
            {
                Frame& f = frs[0];
                f.n = 4; f.head_id = dft_id; f.head_name = "dft"; f.weight = 1.0;
                f.pbc[0] = f.pbc[1] = f.pbc[2] = 1;
                f.cell[0]=6.0; f.cell[1]=0.1; f.cell[2]=0.0; f.cell[3]=0.0; f.cell[4]=6.1; f.cell[5]=0.1; f.cell[6]=0.0; f.cell[7]=0.0; f.cell[8]=6.2;
                f.vol = std::fabs(det3x3(f.cell));
                int zs[4] = {8, 14, 8, 14};
                f.Z = {zs[0], zs[1], zs[2], zs[3]};
                f.sp.resize(f.n); f.pos.resize(3 * f.n); f.F.resize(3 * f.n);
                double pp[4][3] = {{0.8,0.9,0.7},{3.4,1.0,0.9},{1.0,3.6,3.2},{3.6,3.4,3.8}};
                for (int i = 0; i < f.n; ++i) {
                    f.sp[i] = v.z_to_sp[f.Z[i]];
                    for (int d = 0; d < 3; ++d) { f.pos[3*i+d] = pp[i][d]; f.F[3*i+d] = 0.1 * std::sin(1.7 * (i + 1) + d); }
                }
                f.E = -4.0; f.has_E = f.has_F = f.has_S = true;
                f.S[0]=0.01; f.S[4]=0.012; f.S[8]=0.009;
            }
            {
                Frame& f = frs[1];
                f.n = 3; f.head_id = dft_id; f.head_name = "dft"; f.weight = 1.0;
                f.pbc[0] = f.pbc[1] = f.pbc[2] = 0; f.vol = 0.0;
                f.Z = {14, 8, 14};
                f.sp.resize(f.n); f.pos.resize(3 * f.n); f.F.resize(3 * f.n);
                double pp[3][3] = {{0.0,0.0,0.0},{1.6,0.3,0.2},{0.4,1.7,-0.3}};
                for (int i = 0; i < f.n; ++i) {
                    f.sp[i] = v.z_to_sp[f.Z[i]];
                    for (int d = 0; d < 3; ++d) { f.pos[3*i+d] = pp[i][d]; f.F[3*i+d] = 0.07 * (i - d); }
                }
                f.E = -2.0; f.has_E = f.has_F = true; f.has_S = false;
            }
            const ZblTable core(1,v);
            for (auto& f : frs) {
                build_frame_neighbors(f, 3.8, 4.6, 4.9);
                precompute_frame_zbl(f, core);
            }
            return frs;
        };

        auto blk_maxdiff = [](const std::vector<Real>& a, const std::vector<Real>& b, int off, int cnt) {
            double m = 0.0;
            for (int k = 0; k < cnt; ++k) m = std::max(m, std::fabs((double)a[off + k] - (double)b[off + k]));
            return m;
        };

        if (xfer_ok) {
            LoupFModel<Real> dst;
            dst.init(make_cfg(1), dstv, 99ULL);
            const auto& C = dst.cfg;
            std::map<std::string, std::string> cmap = {{"dft", "teacher"}};
            std::string terr;
            bool tok = dst.init_trunk_from_ckpt(ckpt_path, cmap, true, &terr);
            std::vector<Real> hE_dst(C.off.total);
            if (tok) LFG1_CUDA_CHECK(cudaMemcpy(hE_dst.data(), dst.d_ema, (size_t)C.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
            bool uhead_ok = tok, chi_ok = tok, w1_ok = tok, tail_ok = tok;
            double chi_d = -1.0, w1d = -1.0, tail_d = -1.0;
            if (tok) {
                chi_d = 0.0; w1d = 0.0; tail_d = 0.0;
                for (int sd = 0; sd < dstv.S; ++sd) {
                    int ss = srcv.z_to_sp[dstv.sp_z[sd]]; // source species index for same Z
                    chi_d = std::max(chi_d, std::fabs((double)hE_dst[C.off.chi + sd] - (double)src_chi[ss]));
                    for (int hd = 0; hd < dstv.n_heads; ++hd) { // both dft (cloned) and teacher (exact)
                        for (int h = 0; h < H1; ++h) {
                            double expect = (double)src_uhead_teacher[(0 * srcv.S + ss) * H1 + h];
                            double got = (double)hE_dst[C.off.u_head + (hd * C.S + sd) * H1 + h];
                            if (std::fabs(got - expect) > 1e-4) uhead_ok = false;
                        }
                    }
                }
                chi_ok = (chi_d <= 1e-5);
                for (int k = 0; k < C.D_in1 * C.H1; ++k) w1d = std::max(w1d, std::fabs((double)hE_dst[C.off.W1 + k] - (double)src_W1[k]));
                w1_ok = (w1d <= 1e-5);
                // Pair blocks map by Z-pair (species order swapped => pair indices differ)
                for (int a = 0; a < dstv.S; ++a) {
                    int sa = srcv.z_to_sp[dstv.sp_z[a]];
                    for (int b = a; b < dstv.S; ++b) {
                        int sb = srcv.z_to_sp[dstv.sp_z[b]];
                        int pd = g1_sym_pair(a, b, dstv.S), ps = g1_sym_pair(sa, sb, srcv.S);
                        for (int k = 0; k < C.tail_k; ++k) {
                            double expect = (double)src_tail[ps * C.tail_k + k];
                            double got = (double)hE_dst[C.off.W_tail + pd * C.tail_k + k];
                            tail_d = std::max(tail_d, std::fabs(got - expect));
                        }
                    }
                }
                tail_ok = (tail_d <= 1e-4);
            }
            std::printf("[SelftestDetail] transfer maxdiff: chi=%.3e W1=%.3e W_tail=%.3e\n", chi_d, w1d, tail_d);
            report("transfer: u_head by NAME+Z under swapped head/species order (dft=teacher clone)", uhead_ok);
            report("transfer: chi by Z copied", chi_ok);
            report("transfer: W1 trunk copied", w1_ok);
            report("transfer: W_tail copied", tail_ok);
            report("transfer: default reference fit retained", tok && dst.vocab.e0==dstv.e0);
            LoupFModel<Real> replay;
            replay.init(make_cfg(1),dstv,99ULL);
            report("transfer: only same-name replay keeps reference by Z",
                   replay.init_trunk_from_ckpt(ckpt_path,cmap,true,&terr,nullptr,true) &&
                   replay.vocab.e0==std::vector<double>({0,0,-7.7,-5.1}));

            // Freeze-S1 identity + new-head/S2/expert live updates on dft frames only
            std::vector<Frame> frs = make_frames(dstv);
            std::vector<Real> P0(C.off.total), E0(C.off.total);
            LFG1_CUDA_CHECK(cudaMemcpy(P0.data(), dst.d_P, (size_t)C.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
            LFG1_CUDA_CHECK(cudaMemcpy(E0.data(), dst.d_ema, (size_t)C.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
            LoupFSoapOptimizer<Real> so;
            dst.register_optimizer(so);
            DevBatch<Real> batch;
            std::vector<const Frame*> ptrs = {&frs[0], &frs[1]};
            int dft_id = -1, teacher_id = -1;
            for (int h = 0; h < dstv.n_heads; ++h) {
                if (dstv.head_names[h] == "dft") dft_id = h;
                if (dstv.head_names[h] == "teacher") teacher_id = h;
            }
            for (int step = 1; step <= 6; ++step) {
                batch.upload(ptrs, dstv);
                dst.forward_backward_loss_async(batch, Real(1.0), Real(20.0), Real(5.0), true, nullptr);
                so.step(5e-3, step);
            }
            LFG1_CUDA_CHECK(cudaDeviceSynchronize());
            batch.free_all();
            std::vector<Real> P1(C.off.total), E1(C.off.total);
            LFG1_CUDA_CHECK(cudaMemcpy(P1.data(), dst.d_P, (size_t)C.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
            LFG1_CUDA_CHECK(cudaMemcpy(E1.data(), dst.d_ema, (size_t)C.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
            struct Blk { int off, cnt; };
            std::vector<Blk> frozen = {
                {C.off.W_rad1, C.n_pairs * C.RTOT * G1_NB}, {C.off.ez, C.S * C.CG},
                {C.off.Pv1, C.S * (C.R1 * C.CG) * C.K1}, {C.off.Pq1, C.S * (C.R2 * C.CG) * C.K2},
                {C.off.Po1, C.S * (C.R3 * C.CG) * C.K3}, {C.off.Ph1, C.S * (C.R4 * C.CG) * C.K4},
                {C.off.W1, C.D_in1 * C.H1}, {C.off.b1, C.S * C.H1}};
            bool frozen_ok = true;
            for (const auto& b : frozen)
                frozen_ok = frozen_ok && blk_maxdiff(P1, P0, b.off, b.cnt) == 0.0 && blk_maxdiff(E1, E0, b.off, b.cnt) == 0.0;
            report("freeze-s1: trunk blocks bit-identical in d_P and EMA", frozen_ok);
            double dft_d = blk_maxdiff(P1, P0, C.off.u_head + dft_id * C.S * H1, C.S * H1);
            double tea_d = blk_maxdiff(P1, P0, C.off.u_head + teacher_id * C.S * H1, C.S * H1);
            double tm_d = blk_maxdiff(P1, P0, C.off.theta_tm, C.n_tm);
            double exp_d = blk_maxdiff(P1, P0, C.off.W_exp, C.S * C.H1 * C.H_exp);
            report("freeze-s1: new dft head, theta_tm, expert still update", dft_d > 0.0 && tm_d > 0.0 && exp_d > 0.0);
            report("freeze-s1: untouched teacher head does not move", tea_d == 0.0);
        }

        // Unfrozen: S1 and S2 really update (no hidden skips)
        {
            Vocab v3 = make_dst_vocab();
            LoupFModel<Real> m;
            m.init(make_cfg(0), v3, 123ULL);
            const auto& C = m.cfg;
            std::vector<Frame> frs = make_frames(v3);
            std::vector<Real> P0(C.off.total);
            LFG1_CUDA_CHECK(cudaMemcpy(P0.data(), m.d_P, (size_t)C.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
            LoupFSoapOptimizer<Real> so;
            m.register_optimizer(so);
            DevBatch<Real> batch;
            std::vector<const Frame*> ptrs = {&frs[0], &frs[1]};
            for (int step = 1; step <= 6; ++step) {
                batch.upload(ptrs, v3);
                m.forward_backward_loss_async(batch, Real(1.0), Real(20.0), Real(5.0), true, nullptr);
                so.step(5e-3, step);
            }
            LFG1_CUDA_CHECK(cudaDeviceSynchronize());
            batch.free_all();
            std::vector<Real> P1(C.off.total);
            LFG1_CUDA_CHECK(cudaMemcpy(P1.data(), m.d_P, (size_t)C.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
            bool s1_ok = blk_maxdiff(P1, P0, C.off.W_rad1, C.n_pairs * C.RTOT * G1_NB) > 0.0 &&
                         blk_maxdiff(P1, P0, C.off.W1, C.D_in1 * C.H1) > 0.0;
            bool s2_ok = blk_maxdiff(P1, P0, C.off.theta_tm, C.n_tm) > 0.0;
            report("unfrozen: Stage-1 blocks really update", s1_ok);
            report("unfrozen: Stage-2 theta_tm really updates", s2_ok);
            // NaN weights must poison the metric flag (trainer aborts on it in main)
            std::vector<Real> hP = P1;
            hP[C.off.W1] = Real(std::nan(""));
            LFG1_CUDA_CHECK(cudaMemcpy(m.d_P, hP.data(), (size_t)C.off.total * sizeof(Real), cudaMemcpyHostToDevice));
            DevBatch<Real> eb;
            PerHeadEval ev = evaluate_frames_chunked(m, frs, m.d_P, eb, 32);
            eb.free_all();
            report("metrics: NaN prediction flagged non-finite", !ev.finite_ok);
        }
        std::remove(ckpt_path.c_str());
    }

    // ---- 4. Stable sigmoid/tanh/SiLU at saturated extremes (value AND Dual tangent) ----
    {
        auto sig_d = [](double x) {
            double t = std::exp(-std::fabs(x));
            return (x >= 0.0) ? 1.0 / (1.0 + t) : t / (1.0 + t);
        };
        auto dsig_d = [](double x) {
            double t = std::exp(-std::fabs(x));
            double dn = 1.0 + t;
            return t / (dn * dn);
        };
        const double tol = (sizeof(Real) == 8) ? 1e-12 : 2e-5;
        auto close = [&](double got, double expect) {
            return std::isfinite(got) && std::fabs(got - expect) <= tol * (1.0 + std::fabs(expect));
        };
        const double xs[] = {-1000.0, -100.0, -55.0, -1.0, 0.0, 1.0, 55.0, 100.0, 1000.0};
        bool scalar_ok = true, dual_ok = true;
        for (double xv : xs) {
            Real x = Real(xv);
            double s_e = sig_d(xv), ds_e = dsig_d(xv);
            double th_e = std::tanh(xv);
            double t2 = std::exp(-2.0 * std::fabs(xv));
            double dn2 = 1.0 + t2;
            double dth_e = 4.0 * t2 / (dn2 * dn2); // sech^2, stable form
            double silu_e = xv * s_e;
            double dsilu_e = s_e + xv * ds_e;
            scalar_ok = scalar_ok && close((double)num_sigmoid(x), s_e);
            scalar_ok = scalar_ok && close((double)num_tanh(x), th_e);
            Real sy, sdy;
            num_silu_and_der(x, sy, sdy);
            scalar_ok = scalar_ok && close((double)sy, silu_e) && close((double)sdy, dsilu_e);
            const double dx = 2.5;
            Dual<Real> xd(x, Real(dx));
            Dual<Real> sd = num_sigmoid(xd);
            Dual<Real> td = num_tanh(xd);
            Dual<Real> yy, dyy;
            num_silu_and_der(xd, yy, dyy);
            dual_ok = dual_ok && close((double)sd.v, s_e) && close((double)sd.d, ds_e * dx);
            dual_ok = dual_ok && close((double)td.v, th_e) && close((double)td.d, dth_e * dx);
            dual_ok = dual_ok && close((double)yy.v, silu_e) && close((double)yy.d, dsilu_e * dx);
            dual_ok = dual_ok && close((double)dyy.v, dsilu_e) && std::isfinite((double)dyy.d);
        }
        report("activations: sigmoid/tanh/SiLU values stable at +-1000/+-100/-55/0", scalar_ok);
        report("activations: Dual tangents (incl. SiLU 2nd tangent) stable & analytic", dual_ok);
    }

    {
        LoupFConfig c{};
        c.S=4; c.D_in1=1; c.overlap_bank=1;
        // Two independent splits, unequal support and one rare fallback.
        std::vector<float> grad(4*64,1.f);
        for (int h=0; h<64; ++h) {
            grad[64+h]=(h/8)%2 ? 1.f : -1.f;
            grad[128+h]=(h/8)%2 ? -1.f : 1.f;
            grad[192+h]=-1.f;
        }
        report("bank: opposing gradients split by block, low-support species shares the majority",
               cluster_bank(c,grad,{512,100,100,3}) && c.route[0]==0 && c.route[1]==0x55 &&
               c.route[2]==0xaa && c.route[3]==0);
        std::fill(grad.begin(),grad.end(),0.f);
        report("bank: flat gradients use the shared path",
               cluster_bank(c,grad,{512,100,100,3}) &&
               std::all_of(c.route,c.route+c.S,[](uint8_t r){return r==0;}));
    }
    std::printf("[Selftest] %d PASS, %d FAIL -> %s\n", n_pass, n_fail, all_ok ? "ALL PASS" : "FAILED");
    return all_ok;
}

// Check the state that inference and resume actually consume. Compare logical
// fields, not host struct padding; float -> checkpoint double -> float is exact.
static bool smoke_same_state(const LoupFModel<TrainReal>& a, const LoupFModel<TrainReal>& b) {
    auto fields = [](const LoupFConfig& c) {
        const auto& o = c.off;
        return std::tie(c.S, c.n_heads, c.s1_kind, c.s1_regime, c.p_dim, c.sw_mode, c.coll_on,
            c.tail_k, c.basis_r2, c.zbl_on, c.rc1, c.rc2, c.rc_tail, c.warp1, c.warp2, c.scale,
            c.k2, c.H1, c.H_exp, c.freeze_s1, c.CG, c.R0, c.R1, c.R2, c.R3, c.R4, c.RTOT, c.M1,
            c.OFF1, c.OFF2, c.OFF3, c.OFF4, c.K1, c.K2, c.K3, c.K4, c.D_in1, c.n0, c.has_q,
            c.n_tm, c.n_pairs, o.W_rad1, o.W_basis1, o.M_mix1, o.G_pair1, o.psi1, o.ez, o.Pv1,
            o.Pq1, o.Po1, o.Ph1, o.W1, o.b1, o.W_exp, o.b_exp, o.u_exp, o.u_head, o.W_xs, o.b_xs,
            o.W_xv, o.W_gv, o.W_xq, o.W_gq, o.W_sw, o.b_sw, o.theta_tm, o.W_rad2, o.W_basis2,
            o.G_pair2, o.psi2, o.chi, o.W_coll, o.G_coll, o.W_tail, o.total);
    };
    const auto& u = a.vocab;
    const auto& v = b.vocab;
    if (fields(a.cfg) != fields(b.cfg) ||
        a.cfg.overlap_bank != b.cfg.overlap_bank || a.cfg.private_width != b.cfg.private_width ||
        a.cfg.extra_gaunt != b.cfg.extra_gaunt || a.cfg.pair_context != b.cfg.pair_context ||
        a.cfg.chemical_mix != b.cfg.chemical_mix || a.cfg.cutoff_order != b.cfg.cutoff_order ||
        a.cfg.invariant_compression != b.cfg.invariant_compression ||
        a.cfg.tensor_norm != b.cfg.tensor_norm || a.cfg.relay != b.cfg.relay ||
        a.cfg.tensor_rank != b.cfg.tensor_rank || a.cfg.shell_phase != b.cfg.shell_phase ||
        a.cfg.site_rank != b.cfg.site_rank || a.cfg.rotate_channels != b.cfg.rotate_channels ||
        a.cfg.spline_knots != b.cfg.spline_knots || a.cfg.packet_gates != b.cfg.packet_gates ||
        a.cfg.spline_degree != b.cfg.spline_degree ||
        a.cfg.matrix_depth != b.cfg.matrix_depth ||
        a.cfg.bond_joint != b.cfg.bond_joint ||
        a.cfg.scalar_joint != b.cfg.scalar_joint ||
        a.cfg.site_joint != b.cfg.site_joint ||
        a.cfg.angular_transport != b.cfg.angular_transport ||
        a.cfg.ace_backbone != b.cfg.ace_backbone ||
        a.cfg.ace_high != b.cfg.ace_high ||
        a.cfg.mirap_s != b.cfg.mirap_s || a.cfg.mirap_m != b.cfg.mirap_m || u.mirap_stats != v.mirap_stats ||
        a.cfg.facto_s != b.cfg.facto_s || a.cfg.f4 != b.cfg.f4 || a.cfg.f4tag != b.cfg.f4tag ||
        a.cfg.message_pass != b.cfg.message_pass || a.cfg.refine != b.cfg.refine || a.cfg.ordered != b.cfg.ordered ||
        !std::equal(a.cfg.route, a.cfg.route + a.cfg.S, b.cfg.route) ||
        !std::equal(a.cfg.sp_z, a.cfg.sp_z + a.cfg.S, b.cfg.sp_z) ||
        !std::equal(a.cfg.sp_lmax, a.cfg.sp_lmax + a.cfg.S, b.cfg.sp_lmax) ||
        !std::equal(a.cfg.mu1, a.cfg.mu1 + G1_MAX_IN1, b.cfg.mu1) ||
        !std::equal(a.cfg.istd1, a.cfg.istd1 + G1_MAX_IN1, b.cfg.istd1) ||
        u.S != v.S || u.sp_z != v.sp_z || u.sp_lmax != v.sp_lmax ||
        !std::equal(u.z_to_sp, u.z_to_sp + MAX_Z + 1, v.z_to_sp) ||
        u.n_heads != v.n_heads || u.head_names != v.head_names ||
        u.head_weights != v.head_weights || u.e0 != v.e0) return false;
    std::vector<TrainReal> x(a.cfg.off.total), y(a.cfg.off.total);
    auto identical = [&](const TrainReal* p, const TrainReal* q) {
        const size_t bytes = x.size() * sizeof(TrainReal);
        LFG1_CUDA_CHECK(cudaMemcpy(x.data(), p, bytes, cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(y.data(), q, bytes, cudaMemcpyDeviceToHost));
        return std::memcmp(x.data(), y.data(), bytes) == 0;
    };
    return identical(a.d_P, b.d_P) && identical(a.d_ema, b.d_ema);
}

// Even identical FP32 states have non-bitwise force/energy reductions (atomic
// ordering). Evaluate both actual EMA states in FP64 for the tight metric gate.
static EvalMetrics smoke_ema64(const LoupFModel<TrainReal>& src, const std::vector<Frame>& frames) {
    LoupFModel<double> ref;
    ref.init(src.cfg, src.vocab, 1);
    ref.cfg = src.cfg; // preserve trained standardization after layout initialization
    std::vector<TrainReal> ema(src.cfg.off.total);
    LFG1_CUDA_CHECK(cudaMemcpy(ema.data(), src.d_ema, ema.size() * sizeof(TrainReal), cudaMemcpyDeviceToHost));
    std::vector<double> p(ema.begin(), ema.end());
    LFG1_CUDA_CHECK(cudaMemcpy(ref.d_ema, p.data(), p.size() * sizeof(double), cudaMemcpyHostToDevice));
    DevBatch<double> batch;
    auto ev = evaluate_frames_chunked(ref, frames, ref.d_ema, batch);
    check_eval_finite(ev, "valid(smoke FP64)");
    return ev.overall;
}

int main(int argc, char** argv) {
    TrainOpts opt;
    std::string err;
    if (!parse_cli(argc, argv, opt, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        print_usage(stderr);
        return 1;
    }
    if (opt.help) { print_usage(stdout); return 0; }
    if (!validate_cli(opt, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        print_usage(stderr);
        return 1;
    }

    if (opt.gradcheck) {
#ifdef LOUPF_F64
        return run_all_gradchecks();
#else
        std::fprintf(stderr, "Build with -DLOUPF_F64 (bin/loup_f_train_f64) for --gradcheck!\n");
        return 1;
#endif
    }
    if (opt.selftest) {
        return run_gate1_selftests_impl<TrainReal>() ? 0 : 1;
    }

    auto has_flag = [&](const char* n) { return opt.explicit_flags.count(n) > 0; };
    const bool load_eval = !opt.load_ckpt.empty() && (!has_flag("epochs") || opt.epochs == 0);
    const bool load_resume = !opt.load_ckpt.empty() && !load_eval;

    if (opt.smoke) {
        if (!has_flag("epochs")) opt.epochs = 25;
        if (!has_flag("batch")) opt.batch_size = 4;
        if (!has_flag("check-gate0a-parity"))
            opt.check_gate0a = opt.cfg.p_dim==14 && opt.cfg.sw_mode!=SW_NONE && opt.cfg.pair_energy();
        if (!has_flag("save-ckpt")) {
            opt.save_ckpt = "smoke_test.loupf";
            if (path_exists(opt.save_ckpt)) {
                std::fprintf(stderr, "error: --smoke default checkpoint '%s' already exists; refusing to overwrite it. Pass an explicit --save-ckpt <new path>.\n", opt.save_ckpt.c_str());
                return 1;
            }
        } else if (path_exists(opt.save_ckpt)) {
            std::printf("[Smoke] WARNING: overwriting explicit --save-ckpt '%s'\n", opt.save_ckpt.c_str());
        }
        if (!has_flag("save-best")) {
            opt.save_best = "smoke_best.loupf";
            if (path_exists(opt.save_best)) {
                std::fprintf(stderr, "error: --smoke default checkpoint '%s' already exists; refusing to overwrite it. Pass an explicit --save-best <new path>.\n", opt.save_best.c_str());
                return 1;
            }
        } else if (path_exists(opt.save_best)) {
            std::printf("[Smoke] WARNING: overwriting explicit --save-best '%s'\n", opt.save_best.c_str());
        }
        if (!opt.save_ckpt.empty() && opt.save_ckpt == opt.save_best) {
            std::fprintf(stderr, "error: --smoke --save-ckpt and --save-best paths collide\n");
            return 1;
        }
    }
    if (load_resume && opt.train_heads.empty()) {
        std::fprintf(stderr, "error: resume training from --load-ckpt requires --train-head (explicit --epochs %d given)\n", opt.epochs);
        return 1;
    }
    if (load_eval && opt.valid_heads.empty() && opt.test_heads.empty()) {
        std::fprintf(stderr, "error: --load-ckpt evaluation requires at least one --valid-head or --test-head\n");
        return 1;
    }
    if (!opt.smoke && opt.load_ckpt.empty() && opt.train_heads.empty()) {
        std::fprintf(stderr, "error: no --train-head given (synthetic data is used only with explicit --smoke)\n");
        return 1;
    }

    cudaDeviceProp prop{};
    LFG1_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Loup-F v2 Gate 1 Trainer (%s) on %s (sm_%d%d)\n",
                sizeof(TrainReal) == 8 ? "FP64" : "FP32", prop.name, prop.major, prop.minor);
    if (load_eval) std::printf("[Mode] --load-ckpt EVAL-ONLY (checkpoint vocab+geometry govern; no training, no checkpoint writes)\n");
    else if (load_resume) std::printf("[Mode] resume training from --load-ckpt (explicit --epochs %d)\n", opt.epochs);
    else if (opt.init_only) std::puts("[Mode] TRAIN-only V42 initialization");
    else if (!opt.init_trunk.empty()) std::printf("[Mode] fresh target vocab + --init-trunk transfer\n");
    else if (opt.smoke) std::printf("[Mode] --smoke synthetic\n");
    else std::printf("[Mode] fresh training\n");

    // ---- Model / vocab / geometry BEFORE reading datasets ----
    // --load-ckpt: checkpoint vocab (species by Z, heads by name, e0, lmax) and
    // geometry (rc1/rc2/tail/zbl/scale/mu/istd) govern; datasets are then resolved
    // strictly against it (unseen species/head = error). --init-trunk/fresh: the
    // training datasets define the target vocab.
    LoupFModel<TrainReal> model;
    model.objective = opt.objective;
    model.force_sites = opt.force_sites;
    model.force_huber = TrainReal(opt.force_huber);
    model.pressure_huber = TrainReal(opt.pressure_huber);
    if (model.pressure_huber)
        std::printf("[Loss] pressure_huber_eV_A3=%.9g\n", double(model.pressure_huber));
    if (model.force_sites || model.force_huber)
        std::printf("[Loss] force_sites=%d force_huber_RMS_eV_A=%.9g\n", model.force_sites, double(model.force_huber));
    Vocab vocab;
    LoupFConfig geom = opt.cfg; // fresh/smoke geometry; overwritten by checkpoint in load modes
    if (!opt.load_ckpt.empty()) {
        if (!model.load_ckpt(opt.load_ckpt,&err,(opt.cfg.ace_backbone || opt.cfg.mirap() || opt.cfg.facto_s || opt.cfg.f4) ? &opt.seed : nullptr,
                             opt.cfg.ace_high,opt.cfg.mirap(),opt.cfg.mirap_m,opt.cfg.facto_s,opt.cfg.f4)) {
            std::fprintf(stderr, "error: failed to load checkpoint '%s': %s\n", opt.load_ckpt.c_str(), err.c_str());
            return 1;
        }
        vocab = model.vocab;
        geom = model.cfg;
        if (geom.f4 && !load_eval) {
            if (opt.beta1!=opt.beta2 || opt.soap_guard || opt.active_soap || !opt.paired_head.empty() || !opt.mask_train_head.empty()) {
                std::fprintf(stderr,"error: Cavity training requires centered SOAP, equal betas and ordinary head labels\n");
                return 1;
            }
            opt.soap_center=true;
        }
        if ((geom.mirap() || geom.facto_s || geom.f4) && (has_flag("freeze-s1") || opt.check_gate0a || opt.pair_basis)) {
            std::fprintf(stderr,"error: standalone model has no Loup S1 or pair-packet path\n");
            return 1;
        }
        if (load_resume && has_flag("freeze-s1")) model.cfg.freeze_s1 = opt.cfg.freeze_s1;
        std::printf("Loaded checkpoint %s (%d params, S=%d heads=%d scale=%.4f freeze_s1=%d)\n",
                    opt.load_ckpt.c_str(), model.cfg.off.total, model.cfg.S, model.cfg.n_heads,
                    model.cfg.scale, model.cfg.freeze_s1);
    }

    // ---- Datasets ----
    using DataClock = std::chrono::steady_clock;
    const auto read_start = opt.timing ? DataClock::now() : DataClock::time_point{};
    std::vector<Frame> train_frames, valid_frames, test_frames;
    PairedDraw paired;
    std::vector<ParentKey> train_parents;
    auto read_list = [&](const std::vector<std::pair<std::string, std::string>>& specs, const char* split,
                         bool add_to_vocab, std::vector<Frame>& out) -> bool {
        for (const auto& kv : specs) {
            double hw = opt.head_weights.count(kv.first) ? opt.head_weights[kv.first] : 1.0;
            std::vector<Frame> frs;
            std::string rerr;
            if (!read_extxyz_checked(kv.second, vocab, kv.first, hw, add_to_vocab, frs, &rerr, opt.data_threads,
                                     !opt.parent_draw.empty() && &out==&train_frames ? &train_parents : nullptr)) {
                std::fprintf(stderr, "error: %s dataset '%s' (head '%s'): %s\n", split, kv.second.c_str(), kv.first.c_str(), rerr.c_str());
                return false;
            }
            if (!opt.paired_head.empty() && &out==&train_frames &&
                (std::any_of(frs.begin(),frs.end(),[&](const Frame& f){return f.head_name!=kv.first;}) ||
                 !paired.add(frs,int(out.size()),kv.first==opt.paired_head))) {
                std::fprintf(stderr,"error: --paired-forces needs adjacent, equally weighted, same-head, same-cell and atom-order force pairs with one fixed-length site displacement in %s\n",kv.second.c_str());
                return false;
            }
            append_frames(out, std::move(frs));
        }
        return true;
    };
    if (opt.smoke) {
        std::printf("[Mode] Synthetic Multi-Head Smoke Dataset (periodic crystals + non-periodic molecules + ZBL close contacts)\n");
        train_frames = make_synthetic_dataset(vocab, 16, 4, 20261215ULL);
        valid_frames = make_synthetic_dataset(vocab, 4, 2, 20269999ULL);
        test_frames  = make_synthetic_dataset(vocab, 4, 2, 20267777ULL);
    } else {
        const bool train_add = opt.load_ckpt.empty(); // fresh/init-trunk: train defines vocab; load: strict ckpt vocab
        if (!read_list(opt.train_heads, "Train", train_add, train_frames)) return 1;
        if (!read_list(opt.valid_heads, "Valid", false, valid_frames)) return 1;
        if (!read_list(opt.test_heads, "Test", false, test_frames)) return 1;
    }

    if (!opt.load_ckpt.empty()) {
        // vocab/geom already govern; nothing to override
    } else {
        for (const auto& kv : opt.lmax_overrides) {
            bool present = false;
            for (int z : vocab.sp_z) present = present || (z == kv.first);
            if (!present) {
                std::fprintf(stderr, "error: --lmax-z %d=%d refers to Z=%d not present in training data (possible typo)\n",
                             kv.first, kv.second, kv.first);
                return 1;
            }
        }
        apply_lmax_overrides(vocab, opt.lmax_overrides);
        if (opt.cfg.f4) geom=LoupFConfig::f4_config(vocab,opt.cfg.f4);
    }

    BalancedDraw balanced;
    if (size_t(opt.epoch_samples) > train_frames.size()) {
        std::fprintf(stderr,"error: --epoch-samples exceeds available TRAIN frames (%zu)\n",train_frames.size());
        return 1;
    }
    if (opt.replay && !balanced.prepare(train_frames,opt,err)) {
        std::fprintf(stderr,"error: %s\n",err.c_str()); return 1;
    }
    ParentDraw parent_plan;
    std::vector<uint32_t> parent_ids;
    if (!opt.parent_draw.empty()) {
        const uint64_t parent_seed=has_flag("draw-seed") ? opt.draw_seed : opt.seed;
        if (train_parents.size()!=train_frames.size() ||
            !parent_plan.prepare(train_parents,balanced.pool,opt.parent_anchor,balanced.other,
                                 parent_seed,opt.parent_draw,err,opt.parent_period)) {
            std::fprintf(stderr,"error: parent draw: %s\n",err.c_str()); return 1;
        }
        std::printf("[Parent] mode=%s anchor=%d parents=%d eligible=%d excluded=%zu period=%d\n",
                    opt.parent_draw.c_str(),opt.parent_anchor,parent_plan.parents(),parent_plan.eligible(),
                    balanced.pool.size()-parent_plan.eligible(),opt.parent_period);
        parent_ids.reserve(train_parents.size());
        for (const auto& k : train_parents) parent_ids.push_back(k.agm);
        std::vector<ParentKey>().swap(train_parents);
        std::vector<int>().swap(balanced.pool);
    }

    const auto prep_start = opt.timing ? DataClock::now() : DataClock::time_point{};
    const ZblTable core(geom.zbl_on,vocab);
    auto prep_list = [&](std::vector<Frame>& fl) {
        frame_ranges(fl.size(), opt.data_threads, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i)
                prepare_frame(fl[i],geom.rc1,geom.rc2,geom.tail_k ? geom.rc_tail : 0.,geom.p_dim>0,core);
            return std::string{};
        });
    };
    prep_list(train_frames);
    prep_list(valid_frames);
    prep_list(test_frames);
    if (opt.timing)
        std::printf("[Data] threads=%d read_s=%.6f prepare_s=%.6f\n", opt.data_threads,
                    std::chrono::duration<double>(prep_start-read_start).count(),
                    std::chrono::duration<double>(DataClock::now()-prep_start).count());

    // Label contract (null/unlabelled data rejected; valid/test always need forces)
    if (!train_frames.empty() &&
        !validate_frames_labeled(train_frames, "Train", opt.wE > 0, opt.wF > 0, opt.wS > 0, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str()); return 1;
    }
    if (!valid_frames.empty() && !validate_frames_labeled(valid_frames, "Valid", false, true, false, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str()); return 1;
    }
    if (!test_frames.empty() && !validate_frames_labeled(test_frames, "Test", false, true, false, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str()); return 1;
    }
    if (!opt.save_best.empty() && valid_frames.empty()) {
        std::fprintf(stderr, "error: --save-best requires a real --valid-head set (training data is never used as validation for best-checkpoint selection)\n");
        return 1;
    }

    // Per-head e0: fitted on TRAIN frames for fresh/init-trunk target heads
    // (incl. a new DFT head). In load modes the checkpoint e0 is preserved.
    if (opt.load_ckpt.empty()) fit_per_head_e0(train_frames, vocab);

    // ---- Model init / transfer / standardization ----
    bool inherited_bank = !opt.load_ckpt.empty() && model.cfg.overlap_bank;
    if (opt.load_ckpt.empty()) {
        LoupFConfig model_cfg = geom;
        if (opt.init_trunk.empty() && !model_cfg.f4) {
            model_cfg.scale = has_flag("scale") ? opt.scale_override : compute_train_force_rms(train_frames);
        }
        model.init(model_cfg, vocab, opt.seed, opt.pair_noise);
        if (has_flag("pair-noise"))
            std::printf("[Init] radial pair noise fraction %.9g\n", opt.pair_noise);
        if (!opt.init_trunk.empty()) {
            for (const auto& kv : opt.init_head_map) {
                bool dst_present = false;
                for (const auto& hn : model.vocab.head_names) dst_present = dst_present || (hn == kv.first);
                if (!dst_present) {
                    std::fprintf(stderr, "error: --init-head dst '%s' is not a target head (target heads come from --train-head names)\n", kv.first.c_str());
                    return 1;
                }
            }
            if (!model.init_trunk_from_ckpt(opt.init_trunk, opt.init_head_map, true, &err, &inherited_bank,
                                            opt.keep_replay_e0)) {
                std::fprintf(stderr, "error: --init-trunk transfer failed: %s\n", err.c_str());
                return 1;
            }
            // init_trunk_from_ckpt has copied source mu1/istd1/scale + shared-species
            // weights (by Z) + named heads (by name / explicit --init-head clone).
            if (opt.keep_replay_e0) std::puts("[Init-Trunk] retaining non-cloned same-name head references");
        } else if (!model_cfg.f4) {
            const auto stats_start=DataClock::now();
            model.fit_standardization_frames(train_frames, std::clamp(opt.batch_size,32,256));
            if (opt.timing) std::printf("[Data] standardization_s=%.6f\n",
                std::chrono::duration<double>(DataClock::now()-stats_start).count());
        }
    }

    if (opt.cfg.mirap()) {
        // S12 on the eligible TRAIN corpus, not the sampled schedule. In
        // particular the replay pool is a subset of fixed, never a new row.
        const auto start=DataClock::now();
        std::vector<unsigned char> eligible;
        if (!opt.parent_draw.empty()) {
            eligible.resize(train_frames.size());
            for (int i:balanced.fixed) eligible[i]=1;
            for (int i:parent_plan.members()) eligible[i]=1;
        }
        const int dim=model.cfg.D_in1;
        std::vector<double> stats(3*dim);
        std::fill_n(stats.data()+dim,dim,HUGE_VAL);
        std::fill_n(stats.data()+2*dim,dim,-HUGE_VAL);
        double* device=nullptr;
        const size_t bytes=stats.size()*sizeof(double);
        LFG1_CUDA_CHECK(cudaMalloc(&device,bytes));
        LFG1_CUDA_CHECK(cudaMemcpy(device,stats.data(),bytes,cudaMemcpyHostToDevice));
        std::vector<const Frame*> chunk;
        chunk.reserve(256);
        DevBatch<TrainReal> b;
        size_t rows=0,atoms=0;
        uint64_t hash=14695981039346656037ULL;
        auto consume=[&] {
            b.upload<true>(chunk,model.vocab);
            model.ensure_scratch(b.B,b.N);
            if (!rows) model.compile_mirap(model.d_P);
            model.eval_mirap<TrainReal>(b,model.d_P,false,true);
            mirap::ranges<<<(dim+127)/128,128>>>(b.N,reinterpret_cast<TrainReal*>(model.d_mirap_q),device,dim);
            rows+=b.B; atoms+=b.N;
            chunk.clear();
        };
        for (size_t i=0;i<train_frames.size();++i) if (eligible.empty() || eligible[i]) {
            hash=(hash^uint64_t(i))*1099511628211ULL;
            chunk.push_back(&train_frames[i]);
            if (chunk.size()==256) consume();
        }
        if (!chunk.empty()) consume();
        LFG1_CUDA_CHECK(cudaMemcpy(stats.data(),device,bytes,cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaFree(device));
        double max_range=1e-30;
        for (int k=0;k<dim;++k) max_range=std::max(max_range,stats[2*dim+k]-stats[dim+k]);
        for (int k=0;k<dim;++k) {
            double span=stats[2*dim+k]-stats[dim+k];
            if (!atoms || !std::isfinite(stats[k]) || !std::isfinite(span)) {
                std::fprintf(stderr,"error: invalid MIRAP S12 statistics at descriptor %d\n",k);
                return 1;
            }
            model.vocab.mirap_stats[k]=stats[k]/atoms;
            model.vocab.mirap_stats[dim+k]=span>1e-8*max_range ? 1/span : 1;
        }
        model.upload_mirap_stats();
        std::printf("[MIRAP] normalization_s=%.6f frames=%zu atoms=%zu hash=%016llx\n",
            std::chrono::duration<double>(DataClock::now()-start).count(),rows,atoms,(unsigned long long)hash);
    }

    vocab = model.vocab;
    std::printf("Config: S=%d heads=%d s1_kind=%d reg=%d p_dim=%d sw=%d coll=%d tail_k=%d basis_r2=%d warp=(%.2f,%.2f) zbl=%d k2=%d H1=%d H_exp=%d rc=(%.2f,%.2f,%.2f) scale=%.4f freeze_s1=%d | params=%d | train=%zu valid=%zu test=%zu\n",
                model.cfg.S, model.cfg.n_heads, model.cfg.s1_kind, model.cfg.s1_regime,
                model.cfg.p_dim, model.cfg.sw_mode, model.cfg.coll_on, model.cfg.tail_k,
                model.cfg.basis_r2, model.cfg.warp1, model.cfg.warp2, model.cfg.zbl_on,
                model.cfg.k2, model.cfg.H1, model.cfg.H_exp, model.cfg.rc1, model.cfg.rc2, model.cfg.rc_tail,
                model.cfg.scale, model.cfg.freeze_s1, model.cfg.off.total,
                train_frames.size(), valid_frames.size(), test_frames.size());
    if (model.use_site_warp())
        std::printf("[S1] FP32 warp dense %dx64x%d (primal + dual, shared by training and EMA evaluation)\n",
                    model.cfg.D_in1,model.cfg.H_exp);
    if (model.cfg.private_width)
        std::printf("[S1] W1: 48 shared + 16 private columns per element (%d total, 64 active)\n", model.cfg.w1_width());
    if (model.cfg.refine)
        std::printf("[S1] local refinement: 4 normalized (Qv, vv) channels, %d gains\n",8*model.cfg.S);
    if (model.cfg.chemical_mix)
        std::printf("[S1] chemical mixing: %d weights, compiled=%d cutoff=C%d\n",model.cfg.mix_weights(),int(std::is_same_v<TrainReal,float>),model.cfg.cutoff_order);
    if (model.cfg.tensor_rank)
        std::printf("[S1] Pooled tensor rank=%d before compression\n",model.cfg.tensor_rank);
    if (model.cfg.site_rank)
        std::printf("[S1] Elemental site rank=%d before SiLU\n",model.cfg.site_rank);
    if (model.cfg.rotate_channels)
        std::printf("[S1] Scalar-conditioned rotations: %d planes, %d weights\n",model.cfg.planes,model.cfg.S*model.cfg.rotor_size);
    std::printf("[S1] Site joint=%d\n",model.cfg.site_joint);
    std::printf("[S1] Angular transport=%d\n",model.cfg.angular_transport);
    std::printf("[S1] ACE backbone=%d\n",model.cfg.ace_backbone);
    std::printf("[S1] ACE high=%d\n",model.cfg.ace_high);
    if (model.cfg.mirap_s) std::puts("[S1] MIRAP-S=1");
    if (model.cfg.mirap_m) std::puts("[S1] MIRAP-M=1");
    if (model.cfg.facto_s) std::puts("[S1] FACTO-S=1 reconstruction");
    if (model.cfg.f4) std::printf("[S1] F4=Cavity-v3 variant=%c\n",'A'+model.cfg.f4-1);
    std::printf("[S2] Bond joint=%d\n",model.cfg.bond_joint);
    std::printf("[S2] Scalar joint=%d\n",model.cfg.scalar_joint);
    if (model.cfg.matrix_depth)
        std::printf("[S1] Compact matrix products: depth=%d rank=%d weights=%d\n",model.cfg.matrix_depth,
                    model.cfg.matrix_rank,model.cfg.S*model.cfg.matrix_depth*model.cfg.matrix_layer);
    if (model.cfg.packet_gates)
        std::printf("[S1] P14 gates: six independent copies per angular output\n");
    if (model.cfg.spline_knots)
        std::printf("[S1] %s spline: %d controls, %d live per edge\n",
                    model.cfg.spline_degree==5 ? "Quintic" : "Cubic",model.cfg.spline_knots,model.cfg.spline_degree+1);
    if (model.cfg.shell_phase==4)
        std::printf("[S1] Shell phase=4 pair cutoff [%.9g,%.9g] A; work counts are list edges\n",.8*model.cfg.rc1,model.cfg.rc1);
    else if (model.cfg.shell_phase==3)
        std::printf("[S1] Shell phase=3 rational pair warp cap=%.9g\n",model.cfg.warp1);
    else if (model.cfg.shell_phase)
        std::printf("[S1] Shell phase=%d gain=%.9g before chemical scaling\n",model.cfg.shell_phase,1.+model.cfg.warp1);
    if (model.cfg.relay)
        std::printf("[S1] Relay: mode=%d filters=%d before compression\n",model.cfg.relay,model.cfg.relay_stride()/3);
    if (model.cfg.tensor_norm)
        std::printf("[S1] tensor norm=%.9g before contractions and emission\n",model.cfg.tensor_norm);
    if (model.cfg.invariant_compression)
        std::printf("[S1] invariant compression=%.9g\n",model.cfg.invariant_compression);
    if (model.cfg.asymmetric_mix())
        std::printf("[S1] asymmetric mixing: %s + 2 skew terms, %d ordered rows\n",
                    model.cfg.chemical_mix==5 ? "1 symmetric + directed main effects" : "2 symmetric",model.cfg.mix_rows());
    if (model.cfg.free_pairs())
        std::printf("[S1] directed filters: %d independent coefficients, scale=%.6g\n",
                    model.cfg.pair_weights(),model.cfg.pair_scale);
    if (model.cfg.chemical_mix==2)
        std::printf("[S2] chemical shapes: %d weights, compiled=%d\n",model.cfg.S*4*G1_NB,int(std::is_same_v<TrainReal,float>));
    if (model.cfg.ordered)
        std::printf("[S1] ordered chemical factors: %d channels, %d weights, %d sender sets\n",model.cfg.RTOT,model.cfg.order_size(),model.cfg.senders());
    if (!opt.init_head_map.empty()) {
        std::printf("[Init-Head] explicit clones:");
        for (const auto& kv : opt.init_head_map) std::printf(" %s=%s", kv.first.c_str(), kv.second.c_str());
        std::printf("\n");
    }

    if (opt.init_only) {
        if (path_exists(opt.save_ckpt) || !model.save_ckpt(opt.save_ckpt)) {
            std::fprintf(stderr,"error: --init-only needs a new, writable --save-ckpt path\n");
            return 1;
        }
        std::printf("[InitOnly] epoch=0 updates=0 path=%s\n",opt.save_ckpt.c_str());
        return 0;
    }

    PairBasis<TrainReal> basis;
    if (opt.pair_basis) {
        const auto& c=model.cfg;
        if (c.s1_regime!=1 || !c.p_dim || c.filters2()!=4 || c.freeze_s1) {
            std::fprintf(stderr,"error: --pair-basis requires trainable Reg1 S1 and four S2 radial gates\n");
            return 1;
        }
        if (!basis.prepare(c,opt.pair_basis==2)) {
            std::fprintf(stderr,"error: --pair-basis has no shared families in this vocabulary\n");
            return 1;
        }
        basis.apply<PairOp::Encode>(model);
        std::printf("[PairBasis] mode=%d groups=%d pairs=%d\n",opt.pair_basis,basis.groups,c.n_pairs);
    }
    LoupFSoapOptimizer<TrainReal> soap;
    if (!load_eval) {
        soap.cfg.soap_b1      = opt.beta1;
        soap.cfg.soap_b2      = opt.beta2;
        soap.cfg.ema_decay    = opt.ema_decay;
        soap.cfg.soap_lr_mult = opt.soap_lr_mult;
        soap.cfg.soap_refresh = opt.soap_refresh;
        soap.cfg.soap_wd      = opt.wd;
        soap.cfg.active_caution=opt.active_caution;
        soap.cfg.active_soap=opt.active_soap;
        soap.cfg.soap_guard=opt.soap_guard;
        soap.cfg.soap_center=opt.soap_center;
        soap.cfg.soap_audit=opt.soap_audit;
        model.register_optimizer(soap);
    }

    if (opt.unary_weight!=1) {
        size_t count;
        if (!weight_unary<TrainReal>(train_frames,opt.unary_weight,count)) {
            std::fprintf(stderr,"error: combined unary loss weight is not representable\n");
            return 1;
        }
        if (!count) {
            std::fprintf(stderr,"error: --unary-weight found no single-element TRAIN frames\n");
            return 1;
        }
        std::printf("[Unary] frames=%zu multiplier=%.9g\n",count,opt.unary_weight);
    }
    if (!opt.mask_train_head.empty()) {
        size_t count;
        if (model.cfg.overlap_bank) {
            std::fprintf(stderr,"error: --mask-train-head is incompatible with bank calibration\n");
            return 1;
        }
        if (!mask_train_head(train_frames,opt,count)) {
            std::fprintf(stderr,"error: --mask-train-head needs a matching TRAIN source and remaining labels for every active loss\n");
            return 1;
        }
        std::printf("[Mask] head=%s frames=%zu active=%zu\n",
                    opt.mask_train_head.c_str(),count,train_frames.size()-count);
    }
    DevBatch<TrainReal> tr_batch, ev_batch;
    if (model.cfg.overlap_bank) {
        if (!inherited_bank) {
            if (!model.use_site_warp()) {
                std::fprintf(stderr,"error: learning --overlap-bank routes requires FP32 S1-B P14, k2>=4, H-exp=16\n");
                return 1;
            }
#ifndef LOUPF_F64
            const auto start=std::chrono::steady_clock::now();
            if (!calibrate_bank(model,train_frames,tr_batch,opt.batch_size,opt.wE,opt.wF,opt.wS)) {
                std::fprintf(stderr,"error: nonfinite W1 gradient during overlap calibration\n");
                return 1;
            }
            if (opt.timing)
                std::printf("[Timing] bank calibration %.3f s\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
#endif
        }
        std::printf("[S1] W1: 64 active of 128, %s routes Z:mask",inherited_bank ? "inherited" : "TRAIN");
        for (int s=0; s<model.cfg.S; ++s)
            std::printf(" %d:%02x",model.cfg.sp_z[s],unsigned(model.cfg.route[s]));
        std::puts("");
    }
    if (!opt.paired_head.empty()) {
        if (opt.paired_control) {
            // Preserve batch boundaries and SOAP updates, including the last
            // partial batch. Do not mask evaluation, change E0 or refit scales.
            if (paired.singles.empty()) {
                std::fprintf(stderr,"error: --paired-forces control requires ordinary replay frames\n");
                return 1;
            }
            for (int start : paired.pairs) for (int i=start; i<=start+1; ++i) {
                Frame& f=train_frames[i];
                if (f.has_E || f.has_S) {
                    std::fprintf(stderr,"error: --paired-forces control requires force-only paired data\n");
                    return 1;
                }
                f.weight=0;
            }
        }
        if (opt.paired_delta) model.delta_head=paired.head;
        model.center_weight=TrainReal(opt.center_weight);
        const char* mode=opt.paired_control?"control":(opt.paired_delta?"delta":"absolute");
        std::printf("[Pairs] head=%s mode=%s pairs=%zu separation_A=%.9g ordinary=%zu center_weight=%.9g\n",
                    opt.paired_head.c_str(),mode,paired.pairs.size(),paired.distance,paired.singles.size(),
                    opt.paired_control ? 0. : (opt.paired_delta ? opt.center_weight : 1.));
    }
    const bool have_valid = !valid_frames.empty();
    PerHeadEval ev0;
    bool have_ev0 = false;
    if (have_valid) {
        ev0 = evaluate_frames_chunked(model, valid_frames, load_eval ? model.d_ema : model.d_P, ev_batch, 32);
        check_eval_finite(ev0, "valid");
        have_ev0 = true;
        std::printf("[Epoch   0] Valid E=%.2f meV/at  F=%.2f meV/A  S=%.3f meV/A^3\n",
                    ev0.overall.e_rmse_mev_at, ev0.overall.f_rmse_mev_a, ev0.overall.s_rmse_mev_a3);
        print_per_head("Valid", ev0, vocab, opt.timing && !load_eval);
    } else if (!train_frames.empty()) {
        ev0 = evaluate_frames_chunked(model, train_frames, model.d_P, ev_batch, 32);
        check_eval_finite(ev0, "train");
        have_ev0 = true;
        std::printf("[Epoch   0] Train E=%.2f meV/at  F=%.2f meV/A  S=%.3f meV/A^3 (no valid set; train metrics are not validation)\n",
                    ev0.overall.e_rmse_mev_at, ev0.overall.f_rmse_mev_a, ev0.overall.s_rmse_mev_a3);
        print_per_head("Train", ev0, vocab, opt.timing);
    }

    bool smoke_ok = true;
    std::vector<TrainReal> best_ema_P;
    EvalMetrics final_metrics;
    double best_metric = 1e30;
    int best_ep = 0;

    if (!load_eval) {
        std::vector<int> order;
        if (opt.replay) order.reserve(opt.epoch_samples);
        else if (paired.head>=0) order.reserve(train_frames.size());
        else {
            order.resize(train_frames.size());
            for (size_t i=0; i<order.size(); ++i) order[i]=int(i);
        }
        const uint64_t draw=has_flag("draw-seed") ? opt.draw_seed : opt.seed;
        Rng64 shuf_rng(draw + 777);
        if (opt.active_soap) std::puts("[SOAP] hold zero-gradient matrices");
        if (opt.soap_guard) std::puts("[SOAP] unit bound on projected steps");
        if (opt.soap_center) std::puts("[SOAP] centered projected variance");
        std::printf("[Recipe] shape=%s stress_unit=%s force_reduction=%s force_sites=%d wE=%.9g wF=%.9g wS=%.9g clip=%.9g soap_refresh=%d soap_lr_mult=%.9g\n",
                    opt.objective.absolute ? "absolute":"squared",opt.objective.virial_atom ? "virial-atom":"stress",
                    opt.objective.atoms ? "atoms":"frame",opt.force_sites,opt.wE,opt.wF,opt.wS,
                    soap.cfg.grad_clip,soap.cfg.soap_refresh,soap.cfg.soap_lr_mult);
        if (opt.active_caution || has_flag("draw-seed"))
            std::printf("[Schedule] seed=%llu draw_seed=%llu active_caution=%d\n",
                        (unsigned long long)opt.seed,(unsigned long long)draw,int(opt.active_caution));
        double* d_ep_loss = nullptr;
        LFG1_CUDA_CHECK(cudaMalloc(&d_ep_loss, sizeof(double)));
        const int samples = opt.epoch_samples ? opt.epoch_samples : int(train_frames.size());
        const int n_steps_ep = 1 + (samples - 1) / opt.batch_size;
        const int total_steps = std::max(1, opt.epochs * n_steps_ep);
        std::printf("[Budget] pair_context=%d message_pass=%d epoch_samples=%d updates=%d\n",
                    model.cfg.pair_context,model.cfg.message_pass,samples,total_steps);
        const int eval_every = (opt.eval_every > 0) ? opt.eval_every : std::max(1, opt.epochs / 5);
        int global_step = 0;
        std::vector<const Frame*> ptrs;
        ptrs.reserve(opt.batch_size);

        std::vector<TrainReal> smoke_P_pre;
        if (opt.smoke) {
            smoke_P_pre.resize(model.cfg.off.total);
            LFG1_CUDA_CHECK(cudaMemcpy(smoke_P_pre.data(), model.d_P, smoke_P_pre.size() * sizeof(TrainReal), cudaMemcpyDeviceToHost));
        }

        auto snapshot = [&](int ep) {
            if (opt.save_epochs.empty() || (opt.save_epoch && ep && ep!=opt.save_epoch)) return true;
            const auto path=opt.save_epochs+std::to_string(ep)+".loupf";
            if (path_exists(path) || path==opt.save_best || path==opt.save_ckpt || !model.save_ckpt(path)) {
                std::fprintf(stderr,"error: --save-epochs needs a new, writable path: %s\n",path.c_str());
                return false;
            }
            std::printf("[Snapshot] epoch=%d updates=%d path=%s\n",ep,global_step,path.c_str());
            return true;
        };
        if (!snapshot(0)) { cudaFree(d_ep_loss); return 1; }
        auto t0 = std::chrono::steady_clock::now();
        auto train_start = t0;
        double train_only_sec = 0.0;
        unsigned long long atoms=0, edges1=0, edges2=0, edges_tail=0;
        for (int ep = 1; ep <= opt.epochs; ++ep) {
            if (!opt.parent_draw.empty()) {
                parent_plan.draw(order,balanced.low,balanced.fixed,balanced.replay);
                uint64_t hash=14695981039346656037ULL;
                for (int i: order) hash=(hash^uint64_t(parent_ids[i]))*1099511628211ULL;
                std::printf("[ParentDraw] epoch=%d parent=%016llx\n",ep,(unsigned long long)hash);
            } else if (opt.replay) balanced.draw(order,shuf_rng);
            else if (paired.head>=0) paired.draw(order,shuf_rng);
            else shuffle_indices(order,shuf_rng);
            if (opt.replay || paired.head>=0 || opt.timing) {
                uint64_t hash=14695981039346656037ULL;
                for (int k=0;k<samples;++k) hash=(hash^uint64_t(order[k]))*1099511628211ULL;
                std::printf("[Draw] epoch=%d hash=%016llx\n",ep,(unsigned long long)hash);
            }
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_ep_loss, 0, sizeof(double)));
            for (int b0 = 0; b0 < samples; b0 += opt.batch_size) {
                int b1 = std::min(samples, b0 + opt.batch_size);
                ptrs.clear();
                for (int k = b0; k < b1; ++k) ptrs.push_back(&train_frames[order[k]]);
                tr_batch.upload(ptrs, vocab);
                if (opt.timing) {
                    atoms+=tr_batch.N; edges1+=tr_batch.E1; edges2+=tr_batch.E2; edges_tail+=tr_batch.Et;
                }
                model.forward_backward_loss_async(tr_batch, (TrainReal)opt.wE, (TrainReal)opt.wF, (TrainReal)opt.wS, true, d_ep_loss);
                ++global_step;
                double frac = (double)global_step / (double)total_steps;
                double warm = std::min(1.0, (double)global_step / std::max(1.0, 0.05 * total_steps));
                double lr_cos = opt.lr_final + (opt.lr - opt.lr_final) * 0.5 * (1.0 + std::cos(3.141592653589793 * frac));
                if (model.cfg.overlap_bank && !model.cfg.freeze_s1) {
                    const int n=model.cfg.D_in1*64, off=model.cfg.off.W1;
                    k_bank_tie<<<(n+127)/128,128>>>(n,tr_batch.B,model.d_P+off,model.d_gP+off);
                }
                if (opt.pair_basis) basis.apply<PairOp::Pullback>(model);
                soap.step(lr_cos * warm, global_step);
                if (opt.pair_basis) basis.apply<PairOp::Decode>(model);
            }
            bool do_eval = (ep == 1 || ep == opt.epochs || (ep % eval_every == 0));
            if (do_eval) {
                double h_ep_loss = 0.0;
                LFG1_CUDA_CHECK(cudaMemcpy(&h_ep_loss, d_ep_loss, sizeof(double), cudaMemcpyDeviceToHost));
                // The required loss copy also waits for the last optimizer
                // update. Time whole training intervals, not host enqueue time.
                if (opt.timing)
                    train_only_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - train_start).count();
                if (!std::isfinite(h_ep_loss)) {
                    std::fprintf(stderr, "error: nonfinite training loss at epoch %d\n", ep);
                    cudaFree(d_ep_loss);
                    return 1;
                }
                if (opt.soap_audit) {
                    soap.collect_peaks();
                    int arg=-1,excess=0;
                    float peak=0;
                    for (size_t j=0;j<soap.peaks.size();++j) {
                        const float x=soap.peaks[j];
                        excess+=x>1.00001f;
                        if (x>peak) { peak=x; arg=int(j); }
                    }
                    std::printf("[SOAP-Audit] epoch=%d guarded=%d excess_blocks=%d total_blocks=%zu max_violation_step=%.9g block=%d\n",
                                ep,int(opt.soap_guard),excess,soap.peaks.size(),double(peak),arg);
                }
                PerHeadEval evt, evv;
                if (!opt.skip_train_eval) {
                    evt = evaluate_frames_chunked(model, train_frames, model.d_ema, ev_batch, 32);
                    check_eval_finite(evt, "train");
                }
                if (have_valid) {
                    evv = evaluate_frames_chunked(model, valid_frames, model.d_ema, ev_batch, 32,opt.timing);
                    check_eval_finite(evv, "valid");
                    if (opt.timing) for (int h=0;h<vocab.n_heads;++h) {
                        const auto& m=evv.by_head[h];
                        if (!m.peak_frame_sse) continue;
                        const int n=valid_frames[m.peak_frame].n;
                        const double rms=m.f_rmse_mev_a*1e-3;
                        std::printf("[Influence] epoch=%d head=%s valid_index=%zu atoms=%d frame_F_meV_A=%.17g head_SSE_share=%.17g\n",
                                    ep,vocab.head_names[h].c_str(),m.peak_frame,n,1000*std::sqrt(m.peak_frame_sse/(3*n)),
                                    m.peak_frame_sse/(m.n_f*rms*rms));
                    }
                }
                const auto& last = have_valid ? evv : evt;
                const double metric = last.overall.f_rmse_mev_a;
                bool is_best = (metric < best_metric);
                if (is_best) {
                    best_metric = metric;
                    best_ep = ep;
                    // Only a later test at an earlier best epoch needs a snapshot.
                    if (!test_frames.empty() && ep < opt.epochs) {
                        best_ema_P.resize(model.cfg.off.total);
                        LFG1_CUDA_CHECK(cudaMemcpy(best_ema_P.data(), model.d_ema, best_ema_P.size() * sizeof(TrainReal), cudaMemcpyDeviceToHost));
                    }
                    if (have_valid && !opt.save_best.empty() && !model.save_ckpt(opt.save_best)) {
                        std::fprintf(stderr, "error: failed to write --save-best checkpoint '%s'\n", opt.save_best.c_str());
                        cudaFree(d_ep_loss);
                        return 1;
                    }
                }
                char va_seg[96];
                if (have_valid)
                    std::snprintf(va_seg, sizeof(va_seg), "Va(E=%.2f F=%.2f S=%.3f)", evv.overall.e_rmse_mev_at, evv.overall.f_rmse_mev_a, evv.overall.s_rmse_mev_a3);
                else
                    std::snprintf(va_seg, sizeof(va_seg), "Va(E=- F=- S=-)");
                const char* best_tag = !is_best ? "" : (have_valid ? " *BEST*" : " *TRAIN-BEST*");
                char tr_seg[80];
                if (opt.skip_train_eval) std::snprintf(tr_seg, sizeof(tr_seg), "Tr(E=- F=-)");
                else std::snprintf(tr_seg, sizeof(tr_seg), "Tr(E=%.2f F=%.2f)",
                                   evt.overall.e_rmse_mev_at, evt.overall.f_rmse_mev_a);
                char elapsed[48] = {};
                if (opt.timing) {
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::snprintf(elapsed, sizeof(elapsed), " [%.1fs]", dt);
                }
                std::printf("[Epoch %3d] loss=%.4f | %s %s%s%s\n",
                            ep, h_ep_loss / samples, tr_seg, va_seg, best_tag, elapsed);
                if (opt.timing)
                    std::printf("[Work] epoch=%d updates=%d structures=%lld atoms=%llu s1_edges=%llu s2_edges=%llu tail_edges=%llu train_s=%.6f\n",
                                ep,global_step,1LL*ep*samples,atoms,edges1,edges2,edges_tail,train_only_sec);
                if (ep == opt.epochs) final_metrics = last.overall;
                if (opt.timing && have_valid && !opt.skip_train_eval)
                    print_per_head("Train", evt, vocab, true);
                if (ep == opt.epochs || opt.skip_train_eval || opt.timing)
                    print_per_head(have_valid ? "Valid" : "Train", last, vocab, opt.timing);
                if (!snapshot(ep)) { cudaFree(d_ep_loss); return 1; }
                if (opt.timing) train_start = std::chrono::steady_clock::now();
            }
        }
        cudaFree(d_ep_loss);
        if (opt.timing) {
            std::printf("[Timing] %.2f ms/epoch (train-only %.2fs / %d ep, through completed optimizer steps)\n",
                        1000.0 * train_only_sec / std::max(1, opt.epochs), train_only_sec, opt.epochs);
        }
        if (opt.smoke && !smoke_P_pre.empty()) {
            std::vector<TrainReal> post(model.cfg.off.total);
            LFG1_CUDA_CHECK(cudaMemcpy(post.data(), model.d_P, post.size() * sizeof(TrainReal), cudaMemcpyDeviceToHost));
            auto blk_diff = [&](int off, int cnt) {
                double m = 0.0;
                for (int k = 0; k < cnt; ++k) m = std::max(m, std::fabs((double)post[off + k] - (double)smoke_P_pre[off + k]));
                return m;
            };
            bool upd_ok = blk_diff(model.cfg.off.W1, model.cfg.D_in1 * model.cfg.w1_width()) > 0.0;
            if (model.cfg.p_dim > 0) upd_ok = upd_ok && blk_diff(model.cfg.off.theta_tm, model.cfg.n_tm) > 0.0;
            if (model.cfg.message_size())
                upd_ok = upd_ok && blk_diff(model.cfg.message_offset(),model.cfg.message_size())>0.0;
            if (model.cfg.refine)
                upd_ok = upd_ok && blk_diff(model.cfg.refine_offset(0),8*model.cfg.S)>0.0;
            if (model.cfg.tensor_rank)
                upd_ok = upd_ok && blk_diff(model.cfg.pooled_offset(0),model.cfg.pooled_stride()*model.cfg.S)>0.0;
            if (model.cfg.rotate_channels)
                upd_ok &= blk_diff(model.cfg.rotor_offset(0),model.cfg.S*model.cfg.rotor_size)>0;
            if (model.cfg.matrix_depth)
                upd_ok &= blk_diff(model.cfg.matrix_offset(0),model.cfg.S*model.cfg.matrix_depth*model.cfg.matrix_layer)>0;
            if (model.cfg.site_rank)
                upd_ok &= blk_diff(model.cfg.site_A(0),model.cfg.S*model.cfg.D_in1*model.cfg.site_rank)>0 &&
                          (model.cfg.direct_site() || blk_diff(model.cfg.site_B(0),model.cfg.S*model.cfg.H1*model.cfg.site_rank)>0);
            if (model.cfg.relay)
                upd_ok = upd_ok && blk_diff(model.cfg.relay_offset(0),model.cfg.relay_stride()*model.cfg.S)>0.0;
            if (model.cfg.ordered)
                upd_ok = upd_ok && blk_diff(model.cfg.order_offset(0),model.cfg.order_size())>0.0;
            if (model.cfg.chemical_mix)
                for (int l=0;l<model.cfg.mix_terms();++l)
                    upd_ok &= blk_diff(model.cfg.mix_offset(0,l),2*model.cfg.S*model.cfg.mix_size())>0;
            if (model.cfg.free_pairs())
                upd_ok &= blk_diff(model.cfg.pair_offset(0,0),model.cfg.pair_weights())>0;
            if (model.cfg.chemical_mix==2)
                upd_ok &= blk_diff(model.cfg.second_offset(0),model.cfg.S*4*G1_NB)>0;
            if (model.cfg.message_pass==8) upd_ok &= blk_diff(model.cfg.off.theta_tm+64,32)>0;
            if (model.cfg.joint_size()) upd_ok &= blk_diff(model.cfg.joint_offset(),model.cfg.joint_size())>0;
            if (model.cfg.angular_transport) {
                upd_ok &= blk_diff(model.cfg.angular_offset(0),40*model.cfg.S)>0;
                for(int r=0;r<2;++r)upd_ok &= blk_diff(model.cfg.angular_offset(model.cfg.S)+8*r,8)>0;
            }
            if (model.cfg.site_joint) {
                int base=model.cfg.site_joint_offset();
                upd_ok &= blk_diff(base,4)>0;
                for(int k=0;k<3;++k)upd_ok &= blk_diff(base+4+320*k,320)>0;
            }
            if (model.cfg.split_transport()) {
                const int shift=model.cfg.transport_shift();
                for (int off : {0,shift}) {
                    upd_ok &= blk_diff(model.cfg.off.W_basis2+off,4*G1_NB)>0;
                    upd_ok &= blk_diff(model.cfg.off.G_pair2+off,4*model.cfg.n_pairs)>0;
                }
            }
            if (model.cfg.radial_bank() || model.cfg.field_energy()) {
                for (int k=0;k<model.cfg.filters2();++k)
                    upd_ok = upd_ok && blk_diff(model.cfg.off.W_basis2+k*G1_NB,G1_NB)>0.0;
            }
            std::printf("[Smoke S1/S2 Update] active blocks moved [%s]\n", upd_ok ? "PASS" : "FAIL");
            smoke_ok = smoke_ok && upd_ok;
        }
    }

    // The last epoch always evaluated EMA. Evaluation-only used EMA at epoch 0.
    if (load_eval && have_valid) {
        std::printf("[Eval-Only] Valid @ loaded EMA: E=%.2f meV/at  F=%.2f meV/A  S=%.3f meV/A^3\n",
                    ev0.overall.e_rmse_mev_at, ev0.overall.f_rmse_mev_a, ev0.overall.s_rmse_mev_a3);
        print_per_head("Valid", ev0, vocab);
    }
    if (opt.smoke && have_ev0) {
        smoke_ok = smoke_ok && (final_metrics.f_rmse_mev_a < ev0.overall.f_rmse_mev_a);
        std::printf("[Smoke Training Convergence] F_rmse: %.2f -> %.2f meV/A (best=%.2f @ ep %d) [%s]\n",
                    ev0.overall.f_rmse_mev_a, final_metrics.f_rmse_mev_a, best_metric, best_ep,
                    smoke_ok ? "PASS" : "FAIL");
    }

    if (!opt.save_ckpt.empty()) {
        bool saved = model.save_ckpt(opt.save_ckpt);
        std::printf("[Checkpoint] Saved %s [%s]\n", opt.save_ckpt.c_str(), saved ? "OK" : "FAIL");
        smoke_ok = smoke_ok && saved;
        if (!saved) return 1;
        if (opt.smoke) {
            const auto before = smoke_ema64(model, valid_frames);
            LoupFModel<TrainReal> reloaded;
            std::string rerr;
            if (!reloaded.load_ckpt(opt.save_ckpt, &rerr)) {
                std::fprintf(stderr, "error: smoke checkpoint reload failed: %s\n", rerr.c_str());
                return 1;
            }
            if (!smoke_same_state(model, reloaded)) {
                std::fprintf(stderr, "[Checkpoint Reload Parity] state mismatch [FAIL]\n");
                return 1;
            }
            auto evr = evaluate_frames_chunked(reloaded, valid_frames, reloaded.d_ema, ev_batch);
            check_eval_finite(evr, "valid(reload)");
            auto distance = [](const EvalMetrics& x, const EvalMetrics& y) {
                return std::fabs(x.f_rmse_mev_a - y.f_rmse_mev_a) + std::fabs(x.e_rmse_mev_at - y.e_rmse_mev_at);
            };
            const double diff = distance(before, smoke_ema64(reloaded, valid_frames));
            const bool io_ok = diff < 1e-5;
            std::printf("[Checkpoint Reload Parity] diff=%.2e [%s] FP64; exact_state=1 native_FP%zu_diff=%.2e\n",
                        diff, io_ok ? "PASS" : "FAIL", 8 * sizeof(TrainReal), distance(final_metrics, evr.overall));
            smoke_ok = smoke_ok && io_ok;
        }
    }

    // Test set: best-valid EMA when training tracked one; loaded EMA in eval mode.
    if (!test_frames.empty()) {
        PerHeadEval ev_test;
        if (best_ep > 0) {
            if (best_ep != opt.epochs)
                LFG1_CUDA_CHECK(cudaMemcpy(model.d_ema, best_ema_P.data(), best_ema_P.size() * sizeof(TrainReal), cudaMemcpyHostToDevice));
            ev_test = evaluate_frames_chunked(model, test_frames, model.d_ema, ev_batch, 32);
            check_eval_finite(ev_test, "test");
            std::printf("[Test @ Best EMA ep=%d] E=%.2f meV/at  F=%.2f meV/A  S=%.3f meV/A^3\n",
                        best_ep, ev_test.overall.e_rmse_mev_at, ev_test.overall.f_rmse_mev_a, ev_test.overall.s_rmse_mev_a3);
        } else {
            ev_test = evaluate_frames_chunked(model, test_frames, model.d_ema, ev_batch, 32);
            check_eval_finite(ev_test, "test");
            std::printf("[Test @ Loaded EMA] E=%.2f meV/at  F=%.2f meV/A  S=%.3f meV/A^3\n",
                        ev_test.overall.e_rmse_mev_at, ev_test.overall.f_rmse_mev_a, ev_test.overall.s_rmse_mev_a3);
        }
        print_per_head("Test", ev_test, vocab);
    }

    if (opt.check_gate0a) {
        const Frame* pf = nullptr;
        const char* psplit = "";
        auto pick = [&](const std::vector<Frame>& v, const char* nm) {
            if (pf) return;
            for (const auto& f : v) if (!f.csr2.col.empty()) { pf = &f; psplit = nm; break; }
        };
        pick(valid_frames, "valid");
        pick(test_frames, "test");
        pick(train_frames, "train");
        if (!pf) {
            std::fprintf(stderr, "error: --check-gate0a-parity requested but no frame with Stage-2 edges exists in valid/test/train sets\n");
            return 1;
        }
        std::printf("[Gate0A Parity] frame from %s set (n=%d, E2=%zu)\n", psplit, pf->n, pf->csr2.col.size());
        bool pok = verify_gate0a_parity(model, *pf, model.d_ema);
        smoke_ok = smoke_ok && pok;
        if (!pok) {
            std::fprintf(stderr, "error: Gate0A parity check FAILED\n");
            return 1;
        }
    }

    // Smoke Stage-B: --init-trunk + --freeze-s1 with EXPLICIT new-head clone (dft_r2scan = omat_cryst),
    // exact transferred-head check, and frozen-trunk identity after training the new head.
    if (opt.smoke && !opt.save_ckpt.empty()) {
        Vocab v3 = vocab;
        int h_dft = v3.get_or_add_head("dft_r2scan", 1.0);
        int h_src = -1;
        for (int h = 0; h < v3.n_heads; ++h) if (v3.head_names[h] == "omat_cryst") h_src = h;
        std::vector<Frame> tr3 = train_frames;
        for (size_t k = 0; k < tr3.size(); k += 3) { tr3[k].head_id = h_dft; tr3[k].head_name = "dft_r2scan"; }
        fit_per_head_e0(tr3, v3);

        LoupFConfig c3 = model.cfg;
        c3.freeze_s1 = 1;
        LoupFModel<TrainReal> m3;
        m3.init(c3, v3, opt.seed + 101);
        std::map<std::string, std::string> smap = {{"dft_r2scan", "omat_cryst"}};
        std::string serr;
        bool tr_ok = m3.init_trunk_from_ckpt(opt.save_ckpt, smap, true, &serr);
        if (!tr_ok) std::fprintf(stderr, "error: smoke Stage-B transfer failed: %s\n", serr.c_str());

        // Exact clone check: dft_r2scan u_head must equal source omat_cryst u_head (same species order)
        LoupFModel<TrainReal>::CkptData ck;
        bool exact_ok = false;
        if (tr_ok && h_src >= 0 && LoupFModel<TrainReal>::read_ckpt_file(opt.save_ckpt, ck, &serr)) {
            std::vector<TrainReal> hE3(m3.cfg.off.total);
            LFG1_CUDA_CHECK(cudaMemcpy(hE3.data(), m3.d_ema, (size_t)m3.cfg.off.total * sizeof(TrainReal), cudaMemcpyDeviceToHost));
            exact_ok = true;
            if (m3.cfg.s1_regime)
                for (int i=0;i<G1_N_BASIS1*m3.cfg.radial_width();++i)
                    exact_ok &= hE3[m3.cfg.off.W_basis1+i] == TrainReal(ck.dE[ck.cfg.off.W_basis1+i]);
            if (m3.cfg.matrix_depth)
                for (int i=0;i<m3.cfg.S*m3.cfg.matrix_depth*m3.cfg.matrix_layer;++i)
                    exact_ok &= hE3[m3.cfg.matrix_offset(0)+i] == TrainReal(ck.dE[ck.cfg.matrix_offset(0)+i]);
            if (m3.cfg.rotate_channels)
                for (int i=0;i<m3.cfg.S*m3.cfg.rotor_size;++i)
                    exact_ok &= hE3[m3.cfg.rotor_offset(0)+i] == TrainReal(ck.dE[ck.cfg.rotor_offset(0)+i]);
            if (m3.cfg.site_rank)
                for (int i=0;i<m3.cfg.site_weights();++i)
                    exact_ok &= hE3[m3.cfg.site_A(0)+i] == TrainReal(ck.dE[ck.cfg.site_A(0)+i]);
            if (m3.cfg.angular_transport)
                for(int i=0;i<m3.cfg.angular_size();++i)
                    exact_ok &= hE3[m3.cfg.angular_offset(0)+i]==TrainReal(ck.dE[ck.cfg.angular_offset(0)+i]);
            if (m3.cfg.tensor_rank)
                for (int i=0;i<m3.cfg.pooled_stride()*m3.cfg.S;++i)
                    exact_ok &= hE3[m3.cfg.pooled_offset(0)+i] == TrainReal(ck.dE[ck.cfg.pooled_offset(0)+i]);
            if (m3.cfg.relay)
                for (int i=0;i<m3.cfg.relay_stride()*m3.cfg.S;++i)
                    exact_ok &= hE3[m3.cfg.relay_offset(0)+i] == TrainReal(ck.dE[ck.cfg.relay_offset(0)+i]);
            if (m3.cfg.refine)
                for (int i=0;i<8*m3.cfg.S;++i)
                    exact_ok &= hE3[m3.cfg.refine_offset(0)+i] == TrainReal(ck.dE[ck.cfg.refine_offset(0)+i]);
            for (int i=0;i<m3.cfg.message_size();++i)
                exact_ok &= hE3[m3.cfg.message_offset()+i] == TrainReal(ck.dE[ck.cfg.message_offset()+i]);
            if (m3.cfg.chemical_mix)
                for (int i=0;i<m3.cfg.mix_weights();++i)
                    exact_ok &= hE3[m3.cfg.mix_offset(0)+i] == TrainReal(ck.dE[ck.cfg.mix_offset(0)+i]);
            if (m3.cfg.free_pairs())
                for (int i=0;i<m3.cfg.pair_weights();++i)
                    exact_ok &= hE3[m3.cfg.pair_offset(0,0)+i]==TrainReal(ck.dE[ck.cfg.pair_offset(0,0)+i]);
            if (m3.cfg.chemical_mix==2)
                for (int i=0;i<m3.cfg.S*4*G1_NB;++i)
                    exact_ok &= hE3[m3.cfg.second_offset(0)+i] == TrainReal(ck.dE[ck.cfg.second_offset(0)+i]);
            if (m3.cfg.ordered) {
                for (int s=0;s<m3.cfg.S;++s) for (int r=0;r<m3.cfg.RTOT;++r) {
                    exact_ok &= hE3[m3.cfg.order_offset(s)+r] == TrainReal(ck.dE[ck.cfg.order_offset(s)+r]);
                    for (int h=0;h<m3.cfg.senders();++h)
                        exact_ok &= hE3[m3.cfg.sender_offset(s,h)+r] ==
                                    TrainReal(ck.dE[ck.cfg.sender_offset(s,h==h_dft ? h_src : h)+r]);
                }
            }
            for (int s = 0; s < m3.cfg.S; ++s)
                for (int h = 0; h < m3.cfg.H1; ++h) {
                    double expect = ck.dE[ck.cfg.off.u_head + (h_src * ck.cfg.S + s) * ck.cfg.H1 + h];
                    double got = (double)hE3[m3.cfg.off.u_head + (h_dft * m3.cfg.S + s) * m3.cfg.H1 + h];
                    if (std::fabs(got - expect) > 1e-6) exact_ok = false;
                }
        }

        auto frozen_blocks = [&](const LoupFConfig& C) {
            std::vector<std::pair<int, int>> blks;
            if (C.s1_regime == 0) blks.emplace_back(C.off.W_rad1, C.n_pairs * C.RTOT * G1_NB);
            else {
                blks.emplace_back(C.off.W_basis1, G1_N_BASIS1 * C.radial_width());
                blks.emplace_back(C.off.M_mix1, C.RTOT * G1_N_BASIS1);
                if (C.s1_regime == 1) blks.emplace_back(C.off.G_pair1, C.n_pairs * G1_N_BASIS1);
                else blks.emplace_back(C.off.psi1, C.S * G1_RANK_FACT * G1_N_BASIS1);
            }
            blks.emplace_back(C.off.ez, C.S * C.CG);
            if (C.refine) blks.emplace_back(C.refine_offset(0),8*C.S);
            if (C.relay) blks.emplace_back(C.relay_offset(0),C.relay_stride()*C.S);
            if (C.tensor_rank) blks.emplace_back(C.pooled_offset(0),C.pooled_stride()*C.S);
            if (C.angular_transport) blks.emplace_back(C.angular_offset(0),C.angular_size());
            if (C.site_rank) blks.emplace_back(C.site_A(0),C.site_weights());
            if (C.rotate_channels) blks.emplace_back(C.rotor_offset(0),C.S*C.rotor_size);
            if (C.matrix_depth) blks.emplace_back(C.matrix_offset(0),C.S*C.matrix_depth*C.matrix_layer);
            if (C.ordered) blks.emplace_back(C.order_offset(0),C.order_size());
            if (C.free_pairs()) blks.emplace_back(C.pair_offset(0,0),C.pair_weights());
            if (C.chemical_mix) blks.emplace_back(C.mix_offset(0),C.mix_weights());
            blks.emplace_back(C.off.Pv1, C.S * (C.R1 * C.CG) * C.K1);
            blks.emplace_back(C.off.Pq1, C.S * (C.R2 * C.CG) * C.K2);
            blks.emplace_back(C.off.Po1, C.S * (C.R3 * C.CG) * C.K3);
            blks.emplace_back(C.off.Ph1, C.S * (C.R4 * C.CG) * C.K4);
            blks.emplace_back(C.off.W1, C.D_in1 * C.w1_width());
            blks.emplace_back(C.off.b1, C.S * C.H1);
            return blks;
        };
        std::vector<TrainReal> P_pre(m3.cfg.off.total), E_pre(m3.cfg.off.total);
        LFG1_CUDA_CHECK(cudaMemcpy(P_pre.data(), m3.d_P, (size_t)m3.cfg.off.total * sizeof(TrainReal), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(E_pre.data(), m3.d_ema, (size_t)m3.cfg.off.total * sizeof(TrainReal), cudaMemcpyDeviceToHost));

        // Keep the selected update rules during the transfer smoke.
        LoupFSoapOptimizer<TrainReal> s3;
        s3.cfg.active_caution=opt.active_caution;
        s3.cfg.active_soap=opt.active_soap;
        s3.cfg.soap_guard=opt.soap_guard;
        s3.cfg.soap_center=opt.soap_center;
        m3.register_optimizer(s3);
        PerHeadEval e3_0 = evaluate_frames_chunked(m3, tr3, m3.d_ema, ev_batch, 32);
        check_eval_finite(e3_0, "smoke stage-B train");
        int gstep = 0;
        for (int ep = 1; ep <= 5; ++ep) {
            for (size_t b0 = 0; b0 < tr3.size(); b0 += 4) {
                size_t b1 = std::min(tr3.size(), b0 + 4);
                std::vector<const Frame*> p3;
                for (size_t k = b0; k < b1; ++k) p3.push_back(&tr3[k]);
                tr_batch.upload(p3, v3);
                m3.forward_backward_loss_async(tr_batch, (TrainReal)1.0, (TrainReal)20.0, (TrainReal)5.0, true, nullptr);
                // Continue at the terminal rate. A fresh SOAP state with
                // the old fixed 5e-3 restarted this fitted head at 50x
                // the default terminal rate, overshooting on small batches.
                s3.step(opt.lr_final, ++gstep);
            }
        }
        PerHeadEval e3_1 = evaluate_frames_chunked(m3, tr3, m3.d_ema, ev_batch, 32);
        check_eval_finite(e3_1, "smoke stage-B train");
        std::vector<TrainReal> P_post(m3.cfg.off.total), E_post(m3.cfg.off.total);
        LFG1_CUDA_CHECK(cudaMemcpy(P_post.data(), m3.d_P, (size_t)m3.cfg.off.total * sizeof(TrainReal), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(E_post.data(), m3.d_ema, (size_t)m3.cfg.off.total * sizeof(TrainReal), cudaMemcpyDeviceToHost));
        bool frozen_ok = true, dft_moved = false;
        for (const auto& b : frozen_blocks(m3.cfg)) {
            for (int k = 0; k < b.second; ++k) {
                if (P_post[b.first + k] != P_pre[b.first + k] || E_post[b.first + k] != E_pre[b.first + k]) frozen_ok = false;
            }
        }
        for (int k = 0; k < m3.cfg.S * m3.cfg.H1; ++k)
            if (std::fabs((double)P_post[m3.cfg.off.u_head + h_dft * m3.cfg.S * m3.cfg.H1 + k] -
                          (double)P_pre[m3.cfg.off.u_head + h_dft * m3.cfg.S * m3.cfg.H1 + k]) > 0.0) dft_moved = true;
        bool xfer_ok = tr_ok && exact_ok && frozen_ok && dft_moved &&
                       std::isfinite(e3_1.overall.f_rmse_mev_a) && (e3_1.overall.f_rmse_mev_a < e3_0.overall.f_rmse_mev_a + 10.0);
        std::printf("[Stage-B Init-Trunk + Freeze-S1 (explicit dft_r2scan=omat_cryst clone)] Tr F: %.2f -> %.2f meV/A exact=%d frozen_id=%d dft_moved=%d [%s]\n",
                    e3_0.overall.f_rmse_mev_a, e3_1.overall.f_rmse_mev_a, (int)exact_ok, (int)frozen_ok, (int)dft_moved,
                    xfer_ok ? "PASS" : "FAIL");
        smoke_ok = smoke_ok && xfer_ok;
    }

    if (opt.smoke) std::printf("Gate 1 Trainer SMOKE OVERALL: %s\n", smoke_ok ? "ALL PASS" : "FAILED");
    else if (load_eval) std::printf("Gate 1 Trainer EVAL OVERALL: PASS\n");
    return smoke_ok ? 0 : 1;
}
