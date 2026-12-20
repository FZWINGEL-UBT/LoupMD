#pragma once

#include <algorithm>
#include "common/extxyz_dataset.hpp"

namespace loup_f::facto {

// R31: our fixed input for the five-block FACTO-S reconstruction. Liu et al.
// (https://arxiv.org/pdf/2611.03276v2, §2.1, Table A1, Appendix Note 1)
// specify 31 scaled elemental properties and chemical-group indicators, not
// their identities, scales or values. This is NOT an upstream feature table.
// Takes an atomic number (not a compact species id). The caller supplies 31
// doubles before the learned affine map + SiLU. Invalid Z leaves out untouched.
[[nodiscard]] inline bool reconstructed_element(int z, double* out) {
    static_assert(loup_f_g1::MAX_Z == 89, "R31 covers H through Ac");
    if (z < 1 || z > 89) return false;

    // https://iupac.org/what-we-do/periodic-table-of-elements/ (4 May 2022).
    // In the 18-column layout, left-align groups 1 and 2, right-align the
    // remainder. We use the group-3 slot and f category for the whole detached
    // series (La..Lu, Ac), not a claim about group 3 or orbital occupations.
    constexpr int ends[] = {0, 2, 10, 18, 36, 54, 86, 118};
    int period = 1;
    while (z > ends[period]) ++period;
    const int column = z - ends[period - 1];
    const bool f = (z >= 57 && z <= 71) || z == 89;
    const int group = f ? 3 : z == 2 ? 18 : column <= 2 ? column : 18 + z - ends[period];
    const int block = f ? 3 : (group <= 2 || z == 2) ? 0 : group >= 13 ? 1 : 2;

    std::fill_n(out, 29, 0.0);
    out[group - 1] = 1.0;           // 0..17: groups 1..18
    out[18 + period - 1] = 1.0;     // 18..24: periods 1..7
    out[25 + block] = 1.0;          // 25..28: s, p, d, f (He is s)
    out[29] = z / 89.0;
    // Cordero et al. (doi:10.1039/B801115J), covalent radii in Å, max Fr.
    // H..Ac match https://gitlab.com/ase/ase/-/blob/3.26.0/ase/data/__init__.py
    out[30] = loup_f_g1::kCovRad[z] / 2.60;
    return true;
}

} // namespace loup_f::facto
