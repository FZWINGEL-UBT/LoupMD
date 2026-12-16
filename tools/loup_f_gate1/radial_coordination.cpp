// Cordero et al. (doi:10.1039/B801115J), covalent radii supplied by ASE.
// Local coverage proxy only, not a model feature. Unlike a minimum-image
// contact, coordination includes multiple neighbors from the same basis site.
#include <algorithm>
#include <cmath>

extern "C" int environments(int n, const unsigned char *z, const double *cell,
                             const double *pos, const double *radii, int *out) {
    if (n < 2 || n > 120) return -1;
    double inv[3][3], norm[3], frac[120][3];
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
    double nearest[120];
    int cn[120] = {}, neighbor[120] = {};
    for (int i = 0; i < n; ++i) {
        nearest[i] = INFINITY;
        for (int k = 0; k < 3; ++k) {
            const double *v = inv[k], *p = pos + 3*i;
            double x = p[0]*v[0]+p[1]*v[1]+p[2]*v[2];
            if (!std::isfinite(x)) return -1;
            frac[i][k] = x - std::floor(x);
        }
    }
    auto add = [&](int i, int j, double d2) {
        ++cn[i];
        if (d2 < nearest[i] || (d2 == nearest[i] && z[j] < neighbor[i])) {
            nearest[i] = d2;
            neighbor[i] = z[j];
        }
    };
    for (int i = 0; i < n; ++i) for (int j = 0; j <= i; ++j) {
        const double cutoff = 1.2*(radii[z[i]]+radii[z[j]]);
        double delta[3];
        int lo[3], hi[3];
        // Bound each lattice coefficient by the reciprocal projection,
        // as in million_data/geometry.cpp. Works also in skewed cells.
        for (int k = 0; k < 3; ++k) {
            delta[k] = frac[i][k] - frac[j][k];
            const double bound = norm[k]*cutoff + 1e-12;
            lo[k] = std::ceil(delta[k] - bound);
            hi[k] = std::floor(delta[k] + bound);
        }
        for (int a = lo[0]; a <= hi[0]; ++a)
            for (int b = lo[1]; b <= hi[1]; ++b)
                for (int c = lo[2]; c <= hi[2]; ++c) {
                    if (i == j && !a && !b && !c) continue;
                    double d2 = 0;
                    for (int k = 0; k < 3; ++k) {
                        double x = (delta[0]-a)*cell[k] + (delta[1]-b)*cell[k+3]
                                 + (delta[2]-c)*cell[k+6];
                        d2 += x*x;
                    }
                    if (d2 <= cutoff*cutoff) {
                        add(i, j, d2);
                        if (i != j) add(j, i, d2);
                    }
                }
    }
    for (int i = 0; i < n; ++i)
        out[i] = (100*z[i]+neighbor[i])*17 + std::min(cn[i], 16);
    return n;
}
