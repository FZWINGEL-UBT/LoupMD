// CPU, no model files. Liu et al., arXiv:2611.03276v2 §2.1, Eq. 13,
// Table A1 and Appendix Note 1. Checks *our* R31 and repulsion choices,
// not unreleased FACTO weights or features. See docs/loup_f3r/FACTO_CONTRACT.md.
#define __host__
#define __device__
#define __forceinline__ inline
#include "../loup_f_gate1/facto_elements.hpp"
#include "../loup_f_gate1/facto_core.h"
#include <array>
#include <limits>

namespace {
[[noreturn]] void fail(const char* what, int z, int j = 0, double r = 0) {
    std::fprintf(stderr, "%s: Z=%d index/Z'=%d r=%.17g\n", what, z, j, r);
    std::exit(1);
}

void elements() {
    using loup_f::facto::reconstructed_element;
    std::array<double,31> row;
    row.fill(-1);
    for (int z : {-1, 0, 90}) {
        if (reconstructed_element(z, row.data())) fail("accepted invalid Z", z);
        for (double v : row) if (v != -1) fail("modified invalid row", z);
    }

    // Walk the periodic table by blocks rather than infer a slot from Z.
    // The rank proof in FACTO_CONTRACT.md uses these indicator identities.
    int z = 0;
    std::uint64_t digest = 14695981039346656037ULL;
    auto check = [&](int period, int group, int block) {
        ++z;
        row.fill(-1);
        if (!reconstructed_element(z, row.data())) fail("rejected valid Z", z);
        for (int c = 0; c < 29; ++c) {
            bool hot = c == group-1 || c == period+17 || c == block+25;
            if (row[c] != double(hot)) fail("indicator", z, c);
        }
        if (!(std::abs(89*row[29]-z) < 1e-12)) fail("Z scale or duplicate row", z);
        const double pm = row[30]*260;
        if (!(pm > 0 && pm <= 260 && std::abs(pm-std::round(pm)) < 1e-12))
            fail("covalent radius scale", z);
        // FNV-1a-style fold of integer pm (not bytes), independently computed
        // from the H..Ac Cordero series in ASE 3.26.0, ase/data/__init__.py.
        digest = (digest ^ std::uint64_t(std::round(pm))) * 1099511628211ULL;
    };
    check(1,1,0);
    check(1,18,0); // He
    for (int p = 2; p <= 7; ++p) {
        for (int g = 1; g <= 2; ++g) check(p,g,0);
        if (p == 7) { check(p,3,3); break; } // Ac
        if (p == 6) for (int i = 0; i < 15; ++i) check(p,3,3); // La..Lu
        if (p >= 4) for (int g = p == 6 ? 4 : 3; g <= 12; ++g) check(p,g,2);
        for (int g = 13; g <= 18; ++g) check(p,g,1);
    }
    if (digest != 0xc22d2a7a09615940ULL) fail("H..Ac radius sequence", z);
    std::printf("R31: %d distinct rows, radius digest %016llx\n", z, (unsigned long long)digest);
}

template<class R> void pairs() {
    // MatGL 12de876b2a4a557142bc07ffc9e9e95fe24d105b NuclearRepulsion,
    // polynomial_cutoff(p=3). Independently compare dimensionless screening
    // and logarithmic slope using long-double Laplace moments. No force oracle.
    constexpr long double b[] = {.20162L,.40290L,.94229L,3.19980L};
    constexpr long double w[] = {2817,28022,50986,18175};
    constexpr long double tol = sizeof(R) == 4 ? 1e-5L : 1e-13L;
    long double worst_s = 0, worst_d = 0;
    int samples = 0;
    for (int i = 1; i <= 89; ++i) for (int j = 1; j <= 89; ++j) {
        const long double a = .8854L*.5291772105638411L / (std::pow(i,.23L)+std::pow(j,.23L));
        for (R radius : {R(.0625), R(.75), R(1), R(2), R(3), R(5.75),
                         std::nextafter(R(6),R(0)), R(6), R(6.125)}) {
            R dr = std::numeric_limits<R>::quiet_NaN();
            const R energy = loup_f::facto::repulsion(i,j,radius,dr);
            ++samples;
            if (radius >= 6) {
                if (energy != 0 || dr != 0) fail("nonzero outside core", i,j,radius);
                continue;
            }
            if (!(energy > 0 && dr < 0)) fail("core sign", i,j,radius);
            const long double r = radius, y = r/a, t = r/6, u = (6-r)/6;
            long double m0 = 0, m1 = 0;
            for (int k = 0; k < 4; ++k) {
                const long double term = w[k]*std::exp(-b[k]*y);
                m0 += term;
                m1 += term*b[k];
            }
            // Bernstein form of 1 - 10t^3 + 15t^4 - 6t^5.
            const long double cutoff = u*u*u*(u*u+5*t*u+10*t*t);
            const long double screening = energy*r/(14.399645351950548L*i*j*cutoff);
            const long double slope = 1 + y*m1/m0 + 30*t*t*t*u*u/cutoff;
            const long double ds = std::abs(screening*100000/m0-1);
            const long double dd = std::abs(-r*dr/(energy*slope)-1);
            if (!(ds <= tol && dd <= tol)) fail("screening or logarithmic slope", i,j,radius);
            worst_s = std::max(worst_s,ds);
            worst_d = std::max(worst_d,dd);
        }
    }
    std::printf("FP%zu: %d pair samples, max relative screening %.6Le slope %.6Le\n",
                8*sizeof(R), samples, worst_s, worst_d);
}
} // namespace

int main() {
    elements();
    pairs<double>();
    pairs<float>();
}
