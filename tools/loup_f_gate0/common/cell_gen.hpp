#pragma once
// ============================================================================
// cell_gen.hpp — Deterministic periodic cell generator, cell-list CSR neighbor
// builder, 32-atom warp-aligned + mixed-species tiler, and Haar O(3) helpers.
//
// Shift packing matches LoupMD convention: col[e] = (j << 5) | shift_code
// with 27 periodic shifts in shifts[0..26].
// ============================================================================

#include "spline_lut.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace loup_f {

struct PeriodicCell {
    int N = 0;
    int S = 0;
    double cell[3][3] = {};    // row-major lattice vectors: a0 = cell[0], a1 = cell[1], a2 = cell[2]
    double inv_cell[3][3] = {};
    std::vector<double> pos;   // [3 * N]
    std::vector<int> sp;       // [N] in [0, S)
    std::vector<double> shifts;// [27 * 3]
};

inline void invert_3x3(const double A[3][3], double inv[3][3]) {
    double c00 = A[1][1]*A[2][2] - A[1][2]*A[2][1];
    double c01 = -(A[1][0]*A[2][2] - A[1][2]*A[2][0]);
    double c02 = A[1][0]*A[2][1] - A[1][1]*A[2][0];
    double det = A[0][0]*c00 + A[0][1]*c01 + A[0][2]*c02;
    double id = 1.0 / det;
    inv[0][0] = c00 * id;
    inv[1][0] = c01 * id;
    inv[2][0] = c02 * id;
    inv[0][1] = -(A[0][1]*A[2][2] - A[0][2]*A[2][1]) * id;
    inv[1][1] =  (A[0][0]*A[2][2] - A[0][2]*A[2][0]) * id;
    inv[2][1] = -(A[0][0]*A[2][1] - A[0][1]*A[2][0]) * id;
    inv[0][2] =  (A[0][1]*A[1][2] - A[0][2]*A[1][1]) * id;
    inv[1][2] = -(A[0][0]*A[1][2] - A[0][2]*A[1][0]) * id;
    inv[2][2] =  (A[0][0]*A[1][1] - A[0][1]*A[1][0]) * id;
}

inline void build_27_shifts(PeriodicCell& c) {
    c.shifts.resize(27 * 3);
    int idx = 0;
    for (int ix = -1; ix <= 1; ++ix)
        for (int iy = -1; iy <= 1; ++iy)
            for (int iz = -1; iz <= 1; ++iz) {
                for (int d = 0; d < 3; ++d)
                    c.shifts[3 * idx + d] = ix * c.cell[0][d] + iy * c.cell[1][d] + iz * c.cell[2][d];
                ++idx;
            }
}

// Generate periodic disordered cubic cell with target mean neighbor count M_avg inside rc
inline PeriodicCell make_periodic_cell(
    int N, int S, double rc, double target_M_avg, uint64_t seed,
    bool trace_dopant_mode = false)
{
    PeriodicCell c;
    c.N = N;
    c.S = S;
    const double vol_sphere = (4.0 / 3.0) * 3.14159265358979323846 * rc * rc * rc;
    const double rho = target_M_avg / vol_sphere;
    const double L = std::cbrt(double(N) / rho);

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            c.cell[i][j] = (i == j) ? L : 0.0;
    invert_3x3(c.cell, c.inv_cell);
    build_27_shifts(c);

    // Place on jittered simple-cubic grid so atoms stay well separated
    int nx = (int)std::ceil(std::cbrt((double)N));
    while (nx * nx * nx < N) ++nx;
    double step = L / double(nx);
    double jitter = 0.28 * step;
    SplitMix64 rng(seed);

    c.pos.resize(3 * N);
    c.sp.resize(N);
    int idx = 0;
    for (int ix = 0; ix < nx && idx < N; ++ix) {
        for (int iy = 0; iy < nx && idx < N; ++iy) {
            for (int iz = 0; iz < nx && idx < N; ++iz) {
                double x = (ix + 0.5) * step + rng.uniform(-jitter, jitter);
                double y = (iy + 0.5) * step + rng.uniform(-jitter, jitter);
                double z = (iz + 0.5) * step + rng.uniform(-jitter, jitter);
                // Wrap to [0, L)
                x -= L * std::floor(x / L);
                y -= L * std::floor(y / L);
                z -= L * std::floor(z / L);
                c.pos[3 * idx + 0] = x;
                c.pos[3 * idx + 1] = y;
                c.pos[3 * idx + 2] = z;
                ++idx;
            }
        }
    }

    if (trace_dopant_mode && S >= 4 && N >= 64) {
        // Realistic host + trace dopants: 3 host species (~99%), remaining S-3 species have 1..5 atoms each!
        int dopant_total = 0;
        std::vector<int> dopant_sp;
        for (int s = 3; s < S; ++s) {
            int cnt = 1 + (s - 3) % 5; // 1, 2, 3, 4, 5 atoms
            for (int k = 0; k < cnt && dopant_total < N / 4; ++k) {
                dopant_sp.push_back(s);
                ++dopant_total;
            }
        }
        for (int i = 0; i < N; ++i) c.sp[i] = (int)(rng.next_u64() % 3);
        for (size_t k = 0; k < dopant_sp.size(); ++k) {
            int pos_i = (int)((k * 97 + 13) % (size_t)N);
            c.sp[pos_i] = dopant_sp[k];
        }
    } else {
        for (int i = 0; i < N; ++i) c.sp[i] = i % S;
        // Deterministic Fisher-Yates shuffle of species assignments
        for (int i = N - 1; i > 0; --i) {
            int j = (int)(rng.next_u64() % (uint64_t)(i + 1));
            std::swap(c.sp[i], c.sp[j]);
        }
    }
    return c;
}

// Place atom 1 at exact distance d_close from atom 0 (compressed close-contact test)
inline void inject_close_contact(PeriodicCell& c, double d_close = 0.80) {
    if (c.N < 2) return;
    double dir[3] = {0.5773502691896258, 0.7071067811865475 * 0.8, 0.4082482904638630};
    double nrm = std::sqrt(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
    for (int d = 0; d < 3; ++d) c.pos[3 * 1 + d] = c.pos[3 * 0 + d] + d_close * (dir[d] / nrm);
}

// Fast O(N) periodic cell-list CSR neighbor builder for r in [r_min, r_max)
// Uses 27 periodic shifts; works for any orthorhombic or triclinic cell where L_min > 2*r_max.
inline void build_csr_neighbors(
    const PeriodicCell& c, double r_min, double r_max,
    std::vector<int>& row, std::vector<uint32_t>& col)
{
    const int N = c.N;
    const double rmin2 = (r_min > 0.0) ? (r_min * r_min) : 0.0;
    const double rmax2 = r_max * r_max;

    // Fractional coordinates wrapped to [0, 1)
    std::vector<double> frac(3 * N);
    double ax = std::sqrt(c.cell[0][0]*c.cell[0][0] + c.cell[0][1]*c.cell[0][1] + c.cell[0][2]*c.cell[0][2]);
    double ay = std::sqrt(c.cell[1][0]*c.cell[1][0] + c.cell[1][1]*c.cell[1][1] + c.cell[1][2]*c.cell[1][2]);
    double az = std::sqrt(c.cell[2][0]*c.cell[2][0] + c.cell[2][1]*c.cell[2][1] + c.cell[2][2]*c.cell[2][2]);

    int nbx = std::max(1, (int)std::floor(ax / std::max(r_max, 1e-3)));
    int nby = std::max(1, (int)std::floor(ay / std::max(r_max, 1e-3)));
    int nbz = std::max(1, (int)std::floor(az / std::max(r_max, 1e-3)));

    // Use direct O(N^2) for small cells (N <= 512 or nbx < 3) for 100% generality on skewed/small cells
    row.assign(N + 1, 0);
    col.clear();

    if (N <= 512 || nbx < 3 || nby < 3 || nbz < 3) {
        std::vector<std::vector<uint32_t>> adj(N);
        for (int i = 0; i < N; ++i) {
            const double xi = c.pos[3*i+0], yi = c.pos[3*i+1], zi = c.pos[3*i+2];
            for (int j = 0; j < N; ++j) {
                const double xj = c.pos[3*j+0], yj = c.pos[3*j+1], zj = c.pos[3*j+2];
                for (int sc = 0; sc < 27; ++sc) {
                    if (i == j && sc == 13) continue; // self zero-shift
                    double dx = (xj + c.shifts[3*sc+0]) - xi;
                    double dy = (yj + c.shifts[3*sc+1]) - yi;
                    double dz = (zj + c.shifts[3*sc+2]) - zi;
                    double r2 = dx*dx + dy*dy + dz*dz;
                    if (r2 >= rmin2 && r2 < rmax2 && r2 > 1e-18) {
                        adj[i].push_back((uint32_t(j) << 5) | uint32_t(sc));
                    }
                }
            }
        }
        for (int i = 0; i < N; ++i) {
            row[i] = (int)col.size();
            col.insert(col.end(), adj[i].begin(), adj[i].end());
        }
        row[N] = (int)col.size();
        return;
    }

    // Linked cell list for large cells (nbx, nby, nbz >= 3)
    const int nbins = nbx * nby * nbz;
    std::vector<int> head(nbins, -1), next_atom(N, -1);
    std::vector<int> abx(N), aby(N), abz(N);
    for (int i = 0; i < N; ++i) {
        double fx = c.pos[3*i+0]*c.inv_cell[0][0] + c.pos[3*i+1]*c.inv_cell[1][0] + c.pos[3*i+2]*c.inv_cell[2][0];
        double fy = c.pos[3*i+0]*c.inv_cell[0][1] + c.pos[3*i+1]*c.inv_cell[1][1] + c.pos[3*i+2]*c.inv_cell[2][1];
        double fz = c.pos[3*i+0]*c.inv_cell[0][2] + c.pos[3*i+1]*c.inv_cell[1][2] + c.pos[3*i+2]*c.inv_cell[2][2];
        fx -= std::floor(fx); fy -= std::floor(fy); fz -= std::floor(fz);
        int bx = std::min(nbx - 1, std::max(0, (int)(fx * nbx)));
        int by = std::min(nby - 1, std::max(0, (int)(fy * nby)));
        int bz = std::min(nbz - 1, std::max(0, (int)(fz * nbz)));
        abx[i] = bx; aby[i] = by; abz[i] = bz;
        int b = (bx * nby + by) * nbz + bz;
        next_atom[i] = head[b];
        head[b] = i;
    }

    col.reserve((size_t)N * 64);
    for (int i = 0; i < N; ++i) {
        row[i] = (int)col.size();
        const double xi = c.pos[3*i+0], yi = c.pos[3*i+1], zi = c.pos[3*i+2];
        const int bx0 = abx[i], by0 = aby[i], bz0 = abz[i];
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int bx = bx0 + dx_b, sx = 0;
            if (bx < 0) { bx += nbx; sx = -1; } else if (bx >= nbx) { bx -= nbx; sx = 1; }
            for (int dy_b = -1; dy_b <= 1; ++dy_b) {
                int by = by0 + dy_b, sy = 0;
                if (by < 0) { by += nby; sy = -1; } else if (by >= nby) { by -= nby; sy = 1; }
                for (int dz_b = -1; dz_b <= 1; ++dz_b) {
                    int bz = bz0 + dz_b, sz = 0;
                    if (bz < 0) { bz += nbz; sz = -1; } else if (bz >= nbz) { bz -= nbz; sz = 1; }
                    int sc = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1);
                    const double shx = c.shifts[3*sc+0], shy = c.shifts[3*sc+1], shz = c.shifts[3*sc+2];
                    int b = (bx * nby + by) * nbz + bz;
                    for (int j = head[b]; j >= 0; j = next_atom[j]) {
                        if (i == j && sc == 13) continue;
                        double dx = (c.pos[3*j+0] + shx) - xi;
                        double dy = (c.pos[3*j+1] + shy) - yi;
                        double dz = (c.pos[3*j+2] + shz) - zi;
                        double r2 = dx*dx + dy*dy + dz*dz;
                        if (r2 >= rmin2 && r2 < rmax2 && r2 > 1e-18) {
                            col.push_back((uint32_t(j) << 5) | uint32_t(sc));
                        }
                    }
                }
            }
        }
    }
    row[N] = (int)col.size();
}

// Warp-aligned 32-atom species tiling + mixed-species remainder tiling (zero 128-atom padding waste)
struct WarpTilePlan {
    int N_real = 0;
    int N_padded = 0;
    int n_pure_warps = 0;
    int n_mixed_warps = 0;
    int pad_atoms_32 = 0;
    int pad_atoms_128_naive = 0;
    std::vector<int> perm;     // tiled_idx -> orig_idx (-1 if pad)
    std::vector<int> inv_perm; // orig_idx -> tiled_idx
};

inline WarpTilePlan build_warp_species_tiles(
    const std::vector<int>& sp, int S, const std::vector<int>& sp_lmax)
{
    WarpTilePlan p;
    const int N = (int)sp.size();
    p.N_real = N;
    p.inv_perm.assign(N, -1);

    std::vector<std::vector<int>> buckets(S);
    for (int i = 0; i < N; ++i) buckets[sp[i]].push_back(i);

    p.pad_atoms_128_naive = 0;
    std::vector<int> remainders;
    for (int s = 0; s < S; ++s) {
        int cnt = (int)buckets[s].size();
        if (cnt > 0) {
            int pad128 = ((cnt + 127) / 128) * 128 - cnt;
            p.pad_atoms_128_naive += pad128;
        }
        int full = (cnt / 32) * 32;
        for (int k = 0; k < full; ++k) p.perm.push_back(buckets[s][k]);
        p.n_pure_warps += full / 32;
        for (int k = full; k < cnt; ++k) remainders.push_back(buckets[s][k]);
    }

    // Sort remainders by (lmax(sp), sp) so mixed warps still group matching lmax!
    std::sort(remainders.begin(), remainders.end(), [&](int a, int b) {
        int la = sp_lmax[sp[a]], lb = sp_lmax[sp[b]];
        if (la != lb) return la < lb;
        return sp[a] < sp[b];
    });
    for (int idx : remainders) p.perm.push_back(idx);
    p.n_mixed_warps = ((int)remainders.size() + 31) / 32;

    // Pad only the final global warp to a multiple of 32 (<= 31 padded slots total!)
    while ((p.perm.size() & 31u) != 0u) p.perm.push_back(-1);
    p.N_padded = (int)p.perm.size();
    p.pad_atoms_32 = p.N_padded - N;

    for (int t = 0; t < p.N_padded; ++t) {
        if (p.perm[t] >= 0) p.inv_perm[p.perm[t]] = t;
    }
    return p;
}

// Build a random O(3) orthogonal matrix Q (det = +1 rotation or -1 improper reflection)
inline void random_o3_matrix(uint64_t seed, int det_sign, double Q[3][3]) {
    SplitMix64 rng(seed);
    double A[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            A[i][j] = rng.normal();
    // Modified Gram-Schmidt on columns
    for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < j; ++k) {
            double dot = A[0][j]*Q[0][k] + A[1][j]*Q[1][k] + A[2][j]*Q[2][k];
            for (int i = 0; i < 3; ++i) A[i][j] -= dot * Q[i][k];
        }
        double nrm = std::sqrt(A[0][j]*A[0][j] + A[1][j]*A[1][j] + A[2][j]*A[2][j]);
        for (int i = 0; i < 3; ++i) Q[i][j] = A[i][j] / nrm;
    }
    double det = Q[0][0]*(Q[1][1]*Q[2][2] - Q[1][2]*Q[2][1])
               - Q[0][1]*(Q[1][0]*Q[2][2] - Q[1][2]*Q[2][0])
               + Q[0][2]*(Q[1][0]*Q[2][1] - Q[1][1]*Q[2][0]);
    if ((det < 0.0 && det_sign > 0) || (det > 0.0 && det_sign < 0)) {
        for (int i = 0; i < 3; ++i) Q[i][2] = -Q[i][2];
    }
}

} // namespace loup_f
