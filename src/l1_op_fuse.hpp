#pragma once
// Single-pass zero-msgf / zero-dlin L1 operator fusion for OMAT-0-M-class generic MACE layers
// (W1B-SPECTRAL-1A): fuses W_lin_fwd[0..3] + gprod_ro1_fused_ae0a447b65f4fcd4 + W_lin_bwd[0..3]
// (and optional in-register M^(2)/M^(3) CG-fold + FP16 Q_H16 dmid store) into one 1x8-warp CTA
// kernel with zero intermediate lin / msgf / dlin DRAM traffic.
//
// Supported layer contract:
//   - kind == 1 (agnostic_res: D == nullptr, dD == nullptr) or
//     kind == 3 (density_res: D != nullptr, dD != nullptr); neither has a gate or W_res.
//   - lmax_x == 1, C_x == 128 -> K_l = {256, 384, 384, 256} (n_l3 = {2, 3, 3, 2}).
//   - C_msg == C_out == lin_cols[0..3] == 128.
//   - Product signature "ae0a447b65f4fcd4" (prod_segw == 13, prod_species == 0 or 1).
//   - ro_folded == 1, readout == 1, ro_H == 16 (sc_skip16 nullable).
//   - mid_h16[0..3]: FP16 pre-scaled by hl_flin[l].sA, stored in a race-free buffer disjoint
//     from FP32 dmid[0..3] (when dmid_h16_scale == 0), or disjoint half / same-element-size FP16
//     when dmid_h16_scale > 0.
//   - hl_flin[0..3].B and hl_blin[0..3].B: plane-0 FP16 panels from hgemm2_split_pad.
//   - CUDA sm_80+ with sufficient opt-in dynamic shared memory (82.5 KB mode 1, 98 KB mode 2).
//
// Modes (LOUP_LP_L1_OP_FUSE):
//   0 = disabled
//   1 = B_a=16 FP16 SMEM + per-atom frexpf scaling (82.5 KB dyn SMEM, CloseOO overflow-proof)
//   2 = B_a=8  FP32 SMEM 0-ULP exact vs unfused LP=1 (98 KB dyn SMEM)
//
// Under LOUP_HIP, all entry points compile cleanly as no-op / false fallbacks.

#include <cstdint>

#include "gpu_api.hpp"

namespace loup {

struct L1OpFuseArgs {
    int N = 0;                          // number of atoms (arbitrary N >= 0; tail atoms masked safely)
    int mode = 1;                       // 1 = B_a=16 FP16 SMEM + frexpf, 2 = B_a=8 FP32 SMEM 0-ULP

    // Inputs: FP16 mid[0..3] pre-scaled by hl_flin[l].sA, shapes [N*(2l+1), K_l].
    // MUST NOT alias FP32 dmid[0..3] (must live in a separate race-free buffer when dmid_h16_scale == 0).
    const void* mid_h16[4] = {nullptr, nullptr, nullptr, nullptr};

    // Forward linear weights: hl_flin[l].B (plane 0 = H [128, K_l] __half) and hl_flin[l].os = 2^-(ea_f + ew_f).
    const void* Wf[4] = {nullptr, nullptr, nullptr, nullptr};
    float os_fwd[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Backward linear weights: hl_blin[l].B (plane 0 = H [K_l, 128] __half),
    // sA_bwd[l] = hl_blin[l].sA = 2^ea_b, os_bwd[l] = hl_blin[l].os = 2^-(ea_b + ew_b).
    // Mode 1 uses exact 2^-ew_b = os_bwd[l] * sA_bwd[l]; Mode 2 uses sA_bwd[l] and os_bwd[l] directly.
    const void* Wb[4] = {nullptr, nullptr, nullptr, nullptr};
    float sA_bwd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float os_bwd[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Density & product / readout parameters
    const float* D = nullptr;           // [N] for kind==3, nullptr for kind==1 (s = 1.0f)
    const float* prod_w = nullptr;      // [S, 13, 128] (prod_species==1) or [13, 128] (prod_species==0)
    int64_t prod_w_stride = 0;          // 13 * 128 when prod_species==1, 0 when prod_species==0
    const int* species = nullptr;       // [N] (nullable when prod_w_stride == 0)
    const float* sc_skip16 = nullptr;   // [N, 16] skip hidden contribution (L->hid), or nullptr
    const float* ro_W1 = nullptr;       // [128, 16]
    const float* ro_b1 = nullptr;       // [16]
    const float* ro_W2 = nullptr;       // [16]
    float ro_act_c = 1.0f;

    // Optional Q_H16 output mode (L->q_h16_folded && conv_lp_mode >= 2):
    //   0.0f : standard FP32 dmid[0..3], no M^(2)/M^(3) CG-fold
    //   >0.f : in-register M^(2)/M^(3) CG-fold + FP16 dmid[0..3] scaled by dmid_h16_scale
    float dmid_h16_scale = 0.0f;

    // Outputs
    float* d_hidden16 = nullptr;        // [N, 16] readout hidden gradient (nullable)
    double* out_energy = nullptr;       // [1] FP64 energy accumulator (atomicAdd; nullable)
    float* dD = nullptr;                // [N] density gradient for kind==3 (+=), nullptr for kind==1
    float* dmid[4] = {nullptr, nullptr, nullptr, nullptr};  // FP32 [N*(2l+1), K_l] or __half* when dmid_h16_scale > 0
};

// Parse LOUP_LP_L1_OP_FUSE dynamically (same-process ABBA/BAAB safe):
//   "0" | "off" | "false"          -> 0
//   "1" | "b16" | "fp16" | "on"    -> 1
//   "2" | "b8"  | "fp32" | "exact" -> 2
//   unset / empty                  -> default_mode
int l1_op_fuse_env_mode(int default_mode = 0);

// Configure opt-in dynamic shared memory and 100% SMEM carveout once per CUDA device.
// MUST be called outside CUDA stream capture (e.g. from GenericModel::setup_lin_half()).
// Thread-safe and idempotent; returns true if the current device supports at least mode 1.
bool l1_op_fuse_init();

// Exact eligibility guard for a GenericLayer + launch mode + current CUDA device.
// Never calls cudaFuncSetAttribute inside CUDA stream capture: if the current device was not
// pre-initialized via l1_op_fuse_init() and `stream` is actively capturing, returns false.
bool l1_op_fuse_supported(int mode, int kind, int lmax_x, int C_x, int C_msg, int C_out,
                          const int n_l3[4], const int lin_cols[4],
                          const char* prod_sig, int prod_segw,
                          int ro_folded, int readout, int ro_H,
                          bool first_hidden, bool skip_folded, bool lin_compact, bool conv_prune,
                          cudaStream_t stream = nullptr);

// Launch the fused L1 operator on `stream`. Throws std::runtime_error on invalid arguments
// or kernel launch error.
void l1_op_fuse_launch(const L1OpFuseArgs& args, cudaStream_t stream);

}  // namespace loup
