#pragma once
// Default and environment-override policy for MACE-POLAR-1 per-row two-half FP16 GEMMs:
//   - long-range head: LOUP_POLAR_H2_LR / LOUP_POLAR_H2 (src/polar.cu)
//   - backbone:        LOUP_POLAR_H2_BB / LOUP_POLAR_H2 (src/generic.cu)
// Host-only header so both translation units share the exact lmax_x <= 2 default guard
// and CPU tests can compile and test the decision logic directly.

namespace loup {

// Thread-local hint recording whether the most recent polar_h2_*_enabled() query should
// pack B2 h2r_FP32X_jam panels (MACE-POLAR-1-L max_lmax_x >= 2, or pro GPUs sm_80/90/100
// where FP32-acc TC matches FP16-acc TC 1:1), without altering the polar.cu / generic.cu ABI.
inline bool& polar_h2_last_pack_fp32x() {
    static thread_local bool pack_fp32x = false;
    return pack_fp32x;
}

inline bool polar_h2_env_override(const char* specific_env, const char* shared_env, bool* out) {
    const char* e = specific_env;
    if (!(e && (e[0] == '0' || e[0] == '1'))) e = shared_env;
    if (e && (e[0] == '0' || e[0] == '1')) {
        *out = (e[0] == '1');
        return true;
    }
    return false;
}

inline bool polar_h2_lr_enabled(const char* lr_env, const char* shared_env, bool is_hip, int cc_major, int cc_minor,
                                int max_lmax_x) {
    const bool is_pro = (!is_hip) && ((cc_major == 8 && cc_minor == 0) || (cc_major == 9 && cc_minor == 0) ||
                                      (cc_major == 10 && cc_minor == 0));
    polar_h2_last_pack_fp32x() = (max_lmax_x >= 2) || is_pro;
    bool forced = false;
    if (polar_h2_env_override(lr_env, shared_env, &forced)) return forced;
    if (is_hip) return false;
    // B2 (h2r_FP32X_jam) unlocks MACE-POLAR-1-L (lmax_x == 2) on all supported NVIDIA CCs;
    // lmax_x >= 3 stays opt-in until gated.
    if (max_lmax_x > 2) return false;
    return (cc_major == 12 && cc_minor == 0) || (cc_major == 8 && (cc_minor == 0 || cc_minor == 6 || cc_minor == 9));
}

inline bool polar_h2_bb_enabled(const char* bb_env, const char* shared_env, bool is_hip, int cc_major, int cc_minor,
                                int max_lmax_x) {
    const bool is_pro = (!is_hip) && ((cc_major == 8 && cc_minor == 0) || (cc_major == 9 && cc_minor == 0) ||
                                      (cc_major == 10 && cc_minor == 0));
    polar_h2_last_pack_fp32x() = (max_lmax_x >= 2) || is_pro;
    bool forced = false;
    if (polar_h2_env_override(bb_env, shared_env, &forced)) return forced;
    if (is_hip) return false;
    // B2 (h2r_FP32X_jam) unlocks MACE-POLAR-1-L (lmax_x == 2) and sm_80 A100 backbone two-half row GEMMs.
    if (max_lmax_x > 2) return false;
    return (cc_major == 12 && cc_minor == 0) || (cc_major == 8 && (cc_minor == 0 || cc_minor == 6 || cc_minor == 9));
}

}  // namespace loup
