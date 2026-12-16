// Count distinct high-force endpoint sites by their actual compressed pair.
// Cordero et al. (doi:10.1039/B801115J), covalent radii supplied by ASE.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" int contacts(int n, const unsigned char *z, const double *cell,
                        const double *pos, const double *force, const double *radii,
                        const uint8_t *rare, int *pairs, int *counts) {
    // As in million_data/geometry.cpp: a displacement within the cutoff
    // projects to at most cutoff * |reciprocal vector| along each axis.
    if (n < 2 || n > 120) return -1;
    double inv[3][3], norm[3], frac[120][3];
    bool high[120];
    for (int k = 0; k < 3; ++k) {
        auto a = cell + 3*((k+1)%3), b = cell + 3*((k+2)%3);
        double det = 0;
        for (int j = 0; j < 3; ++j) {
            inv[k][j] = a[(j+1)%3]*b[(j+2)%3] - a[(j+2)%3]*b[(j+1)%3];
            det += inv[k][j]*cell[3*k+j];
        }
        if (!std::isfinite(det) || std::abs(det) < 2*n) return -1;
        norm[k] = 0;
        for (double &x : inv[k]) {
            x /= det;
            norm[k] += x*x;
        }
        norm[k] = std::sqrt(norm[k]);
        if (!(norm[k] < 20)) return -1;
    }
    for (int i = 0; i < n; ++i) {
        const auto p = pos + 3*i, f = force + 3*i;
        high[i] = f[0]*f[0]+f[1]*f[1]+f[2]*f[2] >= 25;
        for (int k = 0; k < 3; ++k) {
            const auto v = inv[k];
            double x = p[0]*v[0]+p[1]*v[1]+p[2]*v[2];
            if (!std::isfinite(x)) return -1;
            frac[i][k] = x - std::floor(x);
        }
    }
    bool endpoints[120] = {};
    int hits = 0, short_pairs = 0, nn = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) {
        if (z[i] == 1 || z[j] == 1) continue;
        const int pair = 100*std::min(z[i],z[j]) + std::max(z[i],z[j]);
        const bool active = rare[pair] && (high[i] || high[j]);
        const double rel = active ? 0.8*(radii[z[i]]+radii[z[j]]) : 0;
        const double cutoff = std::max(pair == 707 ? 1.2 : 1.0, rel);
        double delta[3];
        int lo[3], hi[3];
        bool possible = true;
        for (int k = 0; k < 3; ++k) {
            delta[k] = frac[i][k] - frac[j][k];
            const double bound = norm[k]*cutoff + 1e-12;
            lo[k] = std::ceil(delta[k] - bound);
            hi[k] = std::floor(delta[k] + bound);
            if (lo[k] > hi[k]) { possible = false; break; }
        }
        if (!possible) continue;
        double best = INFINITY;
        for (int a = lo[0]; a <= hi[0]; ++a)
            for (int b = lo[1]; b <= hi[1]; ++b)
                for (int c = lo[2]; c <= hi[2]; ++c) {
                    double d2 = 0;
                    for (int k = 0; k < 3; ++k) {
                        double x = (delta[0]-a)*cell[k] + (delta[1]-b)*cell[k+3]
                                 + (delta[2]-c)*cell[k+6];
                        d2 += x*x;
                    }
                    best = std::min(best,d2);
                }
        short_pairs += best < 1;
        nn += pair == 707 && best < 1.2*1.2;
        if (active && (best < 1 || best <= rel*rel)) {
            pairs[hits++] = pair;
            endpoints[i] = high[i];
            endpoints[j] = high[j];
        }
    }
    counts[0] = short_pairs;
    counts[1] = nn;
    counts[2] = std::count(endpoints, endpoints+n, true);
    return hits;
}
