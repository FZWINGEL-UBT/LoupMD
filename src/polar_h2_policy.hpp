#pragma once
// Default and environment-override policy for MACE-POLAR-1 per-row two-half FP16 GEMMs:
//   - long-range head: LOUP_POLAR_H2_LR / LOUP_POLAR_H2 (src/polar.cu)
//   - backbone:        LOUP_POLAR_H2_BB / LOUP_POLAR_H2 (src/generic.cu)
// Host-only header so both translation units share the exact lmax_x <= 1 default guard
// and CPU tests can compile and test the decision logic directly.

namespace loup {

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
    bool forced = false;
    if (polar_h2_env_override(lr_env, shared_env, &forced)) return forced;
    if (is_hip) return false;
    // Match GenericModel::setup_polar_h2(): models with lmax_x >= 2 (e.g. MACE-POLAR-1-L) keep head two-half row
    // GEMMs opt-in: on POLAR-1-L crystals NaNbO3_c0, LR=1 degrades dF/dS from 2.39x/2.15x (PASS) to 3.20x/3.06x
    // (FAIL). Explicit LOUP_POLAR_H2_LR=1 or LOUP_POLAR_H2=1 remains available.
    if (max_lmax_x >= 2) return false;
    return (cc_major == 12 && cc_minor == 0) || (cc_major == 8 && (cc_minor == 0 || cc_minor == 6 || cc_minor == 9));
}

inline bool polar_h2_bb_enabled(const char* bb_env, const char* shared_env, bool is_hip, int cc_major, int cc_minor,
                                int max_lmax_x) {
    bool forced = false;
    if (polar_h2_env_override(bb_env, shared_env, &forced)) return forced;
    if (is_hip) return false;
    // Models with lmax_x >= 2 (e.g. MACE-POLAR-1-L) keep backbone two-half row GEMMs opt-in: on POLAR-1-L
    // crystals NaNbO3_c0, BB=1 degrades dF/dS from 3.20x/3.06x (matching 0.0.9's 3.36x/3.26x; 2.39x/2.15x PASS
    // with LR=0 BB=0) to 3.54x/3.82x. Explicit LOUP_POLAR_H2_BB=1 or LOUP_POLAR_H2=1 remains available.
    if (max_lmax_x >= 2) return false;
    return (cc_major == 12 && cc_minor == 0) || (cc_major == 8 && (cc_minor == 6 || cc_minor == 9));
}

}  // namespace loup
