// Tile planner of the tiled capacity mode (PLAN.md S5-T01; tiled.hpp says what a plan is).
//
// Host code only: no CUDA call, no device memory, so tests/cpu/test_tile_plan.py compiles this file with g++ alone.
// The rules are FastMACE's (fastmace/model/tiled.py: _grid_shape, fit_grid, plan_tiles, _split_block), without its
// boundary skin; the ghost candidates are LoupMD's own, because here a tile is an open domain that is handed its
// ghosts (PLAN.md S1-T09) where FastMACE's tiles build periodic lists.
//
// Memory beside the plan itself: 4 bytes per atom for the block index and 4 for the bin order. Fractional
// coordinates are recomputed where they are needed (a 3x3 product) and never stored for the whole system.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include "loupmd.h"
#include "tiled.hpp"

namespace {
int plan_threads(int64_t n) {
    if (n < 200000) return 1;
    if (const char* e = std::getenv("LOUP_PLAN_THREADS")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 128) return v;
    }
    int hw = (int)std::thread::hardware_concurrency();
    if (hw < 1) hw = 1;
    return std::min(hw, 32);
}

[[noreturn]] void throw_bad_pos(int64_t a, double x) {
    throw std::runtime_error("plan_tiles: the position of atom " + std::to_string(a) +
                             (std::isfinite(x) ? " is more than 1e9 cells away" : " is not finite"));
}
}  // namespace

namespace loup {
namespace {

struct Geometry {
    double c[9];         // the cell matrix (rows are lattice vectors, Angstrom)
    double inv[9];       // the inverse of the cell: frac_i = sum_j pos_j inv[3 j + i]
    double spacing[3];   // the plane spacing of each axis, Angstrom
    double volume;
    bool ortho;          // true when inv is diagonal (orthorhombic cell)
};

Geometry geometry_of(const double* c) {
    Geometry g;
    std::memcpy(g.c, c, sizeof(g.c));
    const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                       c[2] * (c[3] * c[7] - c[4] * c[6]);
    if (!(std::fabs(det) > 1e-12) || !std::isfinite(det)) throw std::runtime_error("plan_tiles: the cell has no volume");
    g.volume = std::fabs(det);
    g.inv[0] = (c[4] * c[8] - c[5] * c[7]) / det;
    g.inv[1] = (c[2] * c[7] - c[1] * c[8]) / det;
    g.inv[2] = (c[1] * c[5] - c[2] * c[4]) / det;
    g.inv[3] = (c[5] * c[6] - c[3] * c[8]) / det;
    g.inv[4] = (c[0] * c[8] - c[2] * c[6]) / det;
    g.inv[5] = (c[2] * c[3] - c[0] * c[5]) / det;
    g.inv[6] = (c[3] * c[7] - c[4] * c[6]) / det;
    g.inv[7] = (c[1] * c[6] - c[0] * c[7]) / det;
    g.inv[8] = (c[0] * c[4] - c[1] * c[3]) / det;
    g.ortho = (g.inv[1] == 0.0 && g.inv[2] == 0.0 && g.inv[3] == 0.0 &&
               g.inv[5] == 0.0 && g.inv[6] == 0.0 && g.inv[7] == 0.0);
    for (int i = 0; i < 3; i++)  // column i of the inverse is the reciprocal vector of axis i
        g.spacing[i] = 1.0 / std::sqrt(g.inv[i] * g.inv[i] + g.inv[3 + i] * g.inv[3 + i] + g.inv[6 + i] * g.inv[6 + i]);
    return g;
}

// The fractional coordinates of atom `a` wrapped into [0, 1), and the whole cells taken off.
inline void wrapped(const Geometry& g, const double* positions, int64_t a, double f[3], int32_t whole[3]) {
    const double* p = positions + 3 * a;
    if (g.ortho) {
        const double x0 = p[0] * g.inv[0], x1 = p[1] * g.inv[4], x2 = p[2] * g.inv[8];
        if (!(std::fabs(x0) < 1e9)) throw_bad_pos(a, x0);
        if (!(std::fabs(x1) < 1e9)) throw_bad_pos(a, x1);
        if (!(std::fabs(x2) < 1e9)) throw_bad_pos(a, x2);
        const double xs[3] = {x0, x1, x2};
        for (int i = 0; i < 3; i++) {
            double cells = std::floor(xs[i]);
            double rest = xs[i] - cells;
            if (rest >= 1.0) {
                rest = 0.0;
                cells += 1.0;
            }
            f[i] = rest;
            whole[i] = static_cast<int32_t>(cells);
        }
        return;
    }
    for (int i = 0; i < 3; i++) {
        const double x = p[0] * g.inv[i] + p[1] * g.inv[3 + i] + p[2] * g.inv[6 + i];
        if (!(std::fabs(x) < 1e9)) throw_bad_pos(a, x);  // also NaN and infinity
        double cells = std::floor(x);
        double rest = x - cells;
        if (rest >= 1.0) {  // x a hair below a whole number
            rest = 0.0;
            cells += 1.0;
        }
        f[i] = rest;
        whole[i] = static_cast<int32_t>(cells);
    }
}

inline int64_t cell_index(const double f[3], const int k[3]) {
    int64_t b[3];
    for (int i = 0; i < 3; i++) b[i] = std::min<int64_t>(static_cast<int64_t>(f[i] * k[i]), k[i] - 1);
    return (b[0] * k[1] + b[1]) * k[2] + b[2];
}

int64_t count_of(const int k[3], const char* what) {
    for (int i = 0; i < 3; i++)
        if (k[i] < 1) throw std::runtime_error(std::string("plan_tiles: ") + what + " must have at least one block per axis");
    const double total = static_cast<double>(k[0]) * k[1] * k[2];
    if (total >= 2147483647.0) throw std::runtime_error(std::string("plan_tiles: ") + what + " has more than 2^31 blocks");
    return static_cast<int64_t>(k[0]) * k[1] * k[2];
}

inline int64_t cell_index_ax(const double f[3], const int k[3], const int ax[3]) {
    const int a0 = ax[0], a1 = ax[1], a2 = ax[2];
    const int64_t b0 = std::min<int64_t>(static_cast<int64_t>(f[a0] * k[a0]), k[a0] - 1);
    const int64_t b1 = std::min<int64_t>(static_cast<int64_t>(f[a1] * k[a1]), k[a1] - 1);
    const int64_t b2 = std::min<int64_t>(static_cast<int64_t>(f[a2] * k[a2]), k[a2] - 1);
    return (b0 * k[a1] + b1) * k[a2] + b2;
}

// Periodic occupied span normal to each lattice plane family (exact generalization of Eq. (occ_span) to arbitrary
// triclinic cells via interplanar spacing g.spacing[a] = 1 / ||b_a||). Selects the axis with largest occupied span
// as outer sweep axis (with 5% tie-break favoring axis 0 so cubic/near-cubic cells stay bit-for-bit unchanged).
int best_sweep_axis(const Geometry& g, const double* positions, int64_t n, double occ_span[3]) {
    constexpr int B = 1024;
    const int n_thr = plan_threads(n);
    std::vector<uint8_t> occ(3 * B, 0);
    if (n_thr <= 1) {
        for (int64_t a = 0; a < n; ++a) {
            double f[3];
            int32_t whole[3];
            wrapped(g, positions, a, f, whole);
            for (int i = 0; i < 3; ++i) {
                const int bin = std::min(B - 1, static_cast<int>(f[i] * B));
                occ[static_cast<size_t>(i * B + bin)] = 1;
            }
        }
    } else {
        std::vector<std::vector<uint8_t>> t_occ((size_t)n_thr, std::vector<uint8_t>(3 * B, 0));
        std::vector<std::thread> th;
        th.reserve((size_t)n_thr);
        for (int tid = 0; tid < n_thr; ++tid) {
            const int64_t a0 = n * tid / n_thr;
            const int64_t a1 = n * (tid + 1) / n_thr;
            th.emplace_back([&, tid, a0, a1]() {
                auto& lo = t_occ[(size_t)tid];
                for (int64_t a = a0; a < a1; ++a) {
                    double f[3];
                    int32_t whole[3];
                    wrapped(g, positions, a, f, whole);
                    for (int i = 0; i < 3; ++i) {
                        const int bin = std::min(B - 1, static_cast<int>(f[i] * B));
                        lo[static_cast<size_t>(i * B + bin)] = 1;
                    }
                }
            });
        }
        for (auto& t : th) t.join();
        for (int tid = 0; tid < n_thr; ++tid)
            for (int j = 0; j < 3 * B; ++j) occ[(size_t)j] |= t_occ[(size_t)tid][(size_t)j];
    }
    for (int i = 0; i < 3; ++i) {
        int max_gap = 0, cur = 0, first_run = 0;
        bool seen_one = false;
        for (int b = 0; b < B; ++b) {
            if (occ[static_cast<size_t>(i * B + b)]) {
                seen_one = true;
                if (cur > max_gap) max_gap = cur;
                cur = 0;
            } else {
                ++cur;
                if (!seen_one) ++first_run;
            }
        }
        if (!seen_one) {
            occ_span[i] = g.spacing[i];
        } else {
            const int wrap_gap = cur + first_run;
            if (wrap_gap > max_gap) max_gap = wrap_gap;
            const double occ_frac = (max_gap <= 1) ? 1.0 : std::max(1.0 / B, 1.0 - static_cast<double>(max_gap - 1) / B);
            occ_span[i] = g.spacing[i] * occ_frac;
        }
    }
    int best = 0;
    for (int i = 1; i < 3; ++i)
        if (occ_span[i] > 1.05 * occ_span[best]) best = i;
    return best;
}

// FastMACE's _grid_shape: blocks per axis so that an occupied block holds about `receivers` atoms and has balanced
// interplanar widths (uses occupied spacing product so skewed triclinic cells and vacuum slabs hit target atoms/block).
// tiled-modes item 7 (FastMACE idea 4): thin > 1 makes blocks thinner along sweep_ax (side / thin) and
// sqrt(thin) times wider across the transverse axes.
void rule_grid(const Geometry& g, int64_t n, int receivers, double scale, int k[3], double thin = 1.0,
               int sweep_ax = 0, const double* occ_span = nullptr) {
    const double s0 = occ_span ? occ_span[0] : g.spacing[0];
    const double s1 = occ_span ? occ_span[1] : g.spacing[1];
    const double s2 = occ_span ? occ_span[2] : g.spacing[2];
    const double sp_vol = s0 * s1 * s2;
    const double side = std::cbrt(sp_vol * static_cast<double>(std::min<int64_t>(receivers, n)) / static_cast<double>(n));
    for (int i = 0; i < 3; i++) {
        const double d = i == sweep_ax ? side / thin : side * std::sqrt(thin);
        k[i] = std::max(1, static_cast<int>(std::nearbyint(scale * g.spacing[i] / (thin == 1.0 ? side : d))));
    }
}

// FastMACE's fit_grid: of the rule's grid and finer ones, the grid with the fewest pieces of at most `receivers`
// atoms; the coarser one on a tie.
void fit_grid(const Geometry& g, const double* positions, int64_t n, int receivers, double reach, int k[3],
              double thin = 1.0, int sweep_ax = 0, const double* occ_span = nullptr) {
    static const double scales[] = {1.0, 1.04, 1.08, 1.12, 1.17, 1.22, 1.28};
    int seen[7][3];
    int64_t n_blocks[7];
    int n_seen = 0;
    for (double scale : scales) {
        int trial[3];
        rule_grid(g, n, receivers, scale, trial, thin, sweep_ax, occ_span);
        bool again = false;
        for (int s = 0; s < n_seen; s++) again = again || (seen[s][0] == trial[0] && seen[s][1] == trial[1] && seen[s][2] == trial[2]);
        if (again) continue;
        std::memcpy(seen[n_seen], trial, sizeof(trial));
        n_blocks[n_seen] = count_of(trial, "the grid");
        n_seen++;
    }
    const int n_thr = plan_threads(n);
    std::vector<std::vector<int64_t>> counts((size_t)n_seen);
    for (int s = 0; s < n_seen; s++) counts[(size_t)s].assign((size_t)n_blocks[s], 0);
    if (n_thr <= 1) {
        for (int64_t a = 0; a < n; a++) {
            double f[3];
            int32_t whole[3];
            wrapped(g, positions, a, f, whole);
            for (int s = 0; s < n_seen; s++) counts[(size_t)s][(size_t)cell_index(f, seen[s])]++;
        }
    } else {
        std::vector<std::vector<std::vector<int64_t>>> t_counts((size_t)n_thr);
        for (int tid = 0; tid < n_thr; ++tid) {
            t_counts[(size_t)tid].resize((size_t)n_seen);
            for (int s = 0; s < n_seen; s++) t_counts[(size_t)tid][(size_t)s].assign((size_t)n_blocks[s], 0);
        }
        std::vector<std::thread> th;
        th.reserve((size_t)n_thr);
        for (int tid = 0; tid < n_thr; ++tid) {
            const int64_t a0 = n * tid / n_thr;
            const int64_t a1 = n * (tid + 1) / n_thr;
            th.emplace_back([&, tid, a0, a1]() {
                auto& tc = t_counts[(size_t)tid];
                for (int64_t a = a0; a < a1; ++a) {
                    double f[3];
                    int32_t whole[3];
                    wrapped(g, positions, a, f, whole);
                    for (int s = 0; s < n_seen; s++) tc[(size_t)s][(size_t)cell_index(f, seen[s])]++;
                }
            });
        }
        for (auto& t : th) t.join();
        for (int s = 0; s < n_seen; s++) {
            auto& dst = counts[(size_t)s];
            const size_t nb = (size_t)n_blocks[s];
            for (int tid = 0; tid < n_thr; ++tid) {
                const auto& src = t_counts[(size_t)tid][(size_t)s];
                for (size_t b = 0; b < nb; ++b) dst[b] += src[b];
            }
        }
    }
    double best = -1.0;
    for (int s = 0; s < n_seen; s++) {
        const int* trial = seen[s];
        double halo = 0.0;  // ghosts of a block: the mean density over the shell `reach` thick around it
        if (reach > 0.0) {
            double inner = 1.0, outer = 1.0;
            for (int i = 0; i < 3; i++) {
                const double side = g.spacing[i] / trial[i];
                inner *= side;
                outer *= side + 2.0 * reach;
            }
            const double blk_vol = g.volume / static_cast<double>(n_blocks[s]);
            halo = static_cast<double>(n) / g.volume * blk_vol * (outer / inner - 1.0);
        }
        double score = 0.0;
        for (int64_t c : counts[(size_t)s]) {
            const int64_t pieces = (c + receivers - 1) / receivers;
            score += reach > 0.0 ? static_cast<double>(pieces) * (static_cast<double>(c) + halo)
                                 : static_cast<double>(pieces);
        }
        if (best < 0.0 || score < best) {
            best = score;
            std::memcpy(k, trial, sizeof(seen[s]));
        }
    }
}

inline int64_t floor_div(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

}  // namespace

TilePlan plan_tiles(const double* positions, int64_t n, const double* cell, int receivers, int64_t edges,
                    const int32_t* degree, double reach, const int* shape, double boundary_skin,
                    double wave_thin) {
    if (!positions || !cell) throw std::runtime_error("plan_tiles: positions and cell are needed");
    if (n < 1 || n > std::numeric_limits<int32_t>::max()) throw std::runtime_error("plan_tiles: the atom count must be from 1 to 2^31 - 1");
    if (receivers < 1) throw std::runtime_error("plan_tiles: receivers must be positive");
    if (!(reach >= 0.0) || !std::isfinite(reach)) throw std::runtime_error("plan_tiles: reach must be finite and not negative");
    if (edges < 0) throw std::runtime_error("plan_tiles: the edge cap must not be negative");
    if (edges > 0 && !degree) throw std::runtime_error("plan_tiles: the edge cap needs the atoms' edge counts");
    const Geometry g = geometry_of(cell);

    TilePlan plan;
    int sweep_ax = 0;
    if (shape) {
        std::memcpy(plan.grid, shape, sizeof(plan.grid));
    } else {
        // tiled-modes item 7: thin layers along the sweep axis (automatically chosen by largest periodic
        // occupied span across all 3 lattice plane families for general triclinic and anisotropic cells).
        double thin = 1.0;
        double occ_span[3] = {g.spacing[0], g.spacing[1], g.spacing[2]};
        if (boundary_skin > 0.0) {
            sweep_ax = best_sweep_axis(g, positions, n, occ_span);
            thin = 2.0;
            if (wave_thin >= 1.0 && wave_thin <= 12.0) {
                thin = wave_thin;
            } else if (const char* e = std::getenv("LOUP_TILE_WAVE_THIN")) {
                const double v = std::atof(e);
                if (v >= 1.0 && v <= 12.0) thin = v;
            }
        }
        fit_grid(g, positions, n, receivers, reach, plan.grid, thin, sweep_ax, boundary_skin > 0.0 ? occ_span : nullptr);
    }
    const int ax[3] = {sweep_ax, (sweep_ax + 1) % 3, (sweep_ax + 2) % 3};
    const int* k = plan.grid;
    if (!(boundary_skin >= 0.0) || !std::isfinite(boundary_skin))
        throw std::runtime_error("plan_tiles: boundary_skin must be finite and not negative");
    // With the boundary skins: two more layers of blocks along sweep_ax, the first and the last, for the atoms within
    // boundary_skin of the faces (only when the grid has two layers or more and a skin is thinner than a layer).
    const int k_sw = k[ax[0]];
    const double skin_f = boundary_skin / g.spacing[ax[0]];
    const bool split = boundary_skin > 0.0 && k_sw >= 2 && skin_f < 1.0 / k_sw;
    const int64_t layer = static_cast<int64_t>(k[ax[1]]) * k[ax[2]];
    const int64_t blocks = count_of(k, "the grid") + (split ? 2 * layer : 0);

    // ---- the atoms of each block, in atom order (parallel counting sort) ----
    std::unique_ptr<int32_t[]> block(new int32_t[static_cast<size_t>(n)]);
    std::vector<int64_t> start(static_cast<size_t>(blocks) + 1, 0);
    std::vector<char> plane_occ(static_cast<size_t>(k_sw), 0);
    bool all_in_cell = true;
    const int n_thr = plan_threads(n);
    if (n_thr <= 1) {
        for (int64_t a = 0; a < n; a++) {
            double f[3];
            int32_t whole[3];
            wrapped(g, positions, a, f, whole);
            if ((whole[0] | whole[1] | whole[2]) != 0) all_in_cell = false;
            int64_t b = cell_index_ax(f, k, ax);
            const int64_t l0 = b / layer;
            plane_occ[static_cast<size_t>(l0)] = 1;
            if (split) {
                const int64_t across = b % layer;
                if (l0 == 0 && f[ax[0]] < skin_f) b = across;
                else if (l0 == k_sw - 1 && f[ax[0]] >= 1.0 - skin_f) b = (static_cast<int64_t>(k_sw) + 1) * layer + across;
                else b = (l0 + 1) * layer + across;
            }
            block[static_cast<size_t>(a)] = static_cast<int32_t>(b);
            start[static_cast<size_t>(b) + 1]++;
        }
        plan.occupied_planes = 0;
        for (char occ : plane_occ) plan.occupied_planes += occ != 0;
        for (int64_t b = 0; b < blocks; b++) start[static_cast<size_t>(b) + 1] += start[static_cast<size_t>(b)];
        plan.local.resize(static_cast<size_t>(n));
        std::vector<int64_t> fill(start.begin(), start.end() - 1);
        for (int64_t a = 0; a < n; a++)
            plan.local[static_cast<size_t>(fill[static_cast<size_t>(block[static_cast<size_t>(a)])]++)] = static_cast<int32_t>(a);
    } else {
        std::vector<std::vector<int64_t>> t_cnt((size_t)n_thr, std::vector<int64_t>((size_t)blocks, 0));
        std::vector<std::vector<char>> t_occ((size_t)n_thr, std::vector<char>((size_t)k_sw, 0));
        std::vector<char> t_in_cell((size_t)n_thr, 1);
        std::vector<std::thread> th;
        th.reserve((size_t)n_thr);
        for (int tid = 0; tid < n_thr; ++tid) {
            const int64_t a0 = n * tid / n_thr;
            const int64_t a1 = n * (tid + 1) / n_thr;
            th.emplace_back([&, tid, a0, a1]() {
                auto& cnt = t_cnt[(size_t)tid];
                auto& occ = t_occ[(size_t)tid];
                char in_c = 1;
                for (int64_t a = a0; a < a1; ++a) {
                    double f[3];
                    int32_t whole[3];
                    wrapped(g, positions, a, f, whole);
                    if ((whole[0] | whole[1] | whole[2]) != 0) in_c = 0;
                    int64_t b = cell_index_ax(f, k, ax);
                    const int64_t l0 = b / layer;
                    occ[(size_t)l0] = 1;
                    if (split) {
                        const int64_t across = b % layer;
                        if (l0 == 0 && f[ax[0]] < skin_f) b = across;
                        else if (l0 == k_sw - 1 && f[ax[0]] >= 1.0 - skin_f) b = (static_cast<int64_t>(k_sw) + 1) * layer + across;
                        else b = (l0 + 1) * layer + across;
                    }
                    block[(size_t)a] = static_cast<int32_t>(b);
                    cnt[(size_t)b]++;
                }
                t_in_cell[(size_t)tid] = in_c;
            });
        }
        for (auto& t : th) t.join();
        for (int tid = 0; tid < n_thr; ++tid) {
            if (!t_in_cell[(size_t)tid]) all_in_cell = false;
            for (int p = 0; p < k_sw; ++p) plane_occ[(size_t)p] |= t_occ[(size_t)tid][(size_t)p];
        }
        plan.occupied_planes = 0;
        for (char occ : plane_occ) plan.occupied_planes += occ != 0;
        int64_t run = 0;
        for (int64_t b = 0; b < blocks; ++b) {
            start[(size_t)b] = run;
            for (int tid = 0; tid < n_thr; ++tid) {
                const int64_t c = t_cnt[(size_t)tid][(size_t)b];
                t_cnt[(size_t)tid][(size_t)b] = run;
                run += c;
            }
        }
        start[(size_t)blocks] = run;
        plan.local.resize(static_cast<size_t>(n));
        th.clear();
        for (int tid = 0; tid < n_thr; ++tid) {
            const int64_t a0 = n * tid / n_thr;
            const int64_t a1 = n * (tid + 1) / n_thr;
            th.emplace_back([&, tid, a0, a1]() {
                auto& off = t_cnt[(size_t)tid];
                for (int64_t a = a0; a < a1; ++a)
                    plan.local[(size_t)(off[(size_t)block[(size_t)a]]++)] = static_cast<int32_t>(a);
            });
        }
        for (auto& t : th) t.join();
    }
    block.reset();

    // ---- pieces: FastMACE's _split_block. A piece ends before the atom that would take it past a cap ----
    plan.local_ptr.push_back(0);
    for (int64_t b = 0; b < blocks; b++) {
        const int64_t stop = start[static_cast<size_t>(b) + 1];
        int64_t piece = start[static_cast<size_t>(b)];
        while (piece < stop) {
            int64_t cut = std::min<int64_t>(piece + receivers, stop);
            if (edges > 0) {
                int64_t sum = 0;
                int64_t j = piece;
                while (j < cut) {
                    const int64_t d = degree[plan.local[static_cast<size_t>(j)]];
                    if (j > piece && sum + d > edges) break;
                    sum += d;
                    j++;
                }
                cut = j;
            }
            plan.local_ptr.push_back(cut);
            piece = cut;
        }
    }
    const int64_t tiles = plan.tiles();

    // ---- each local's shift into the cell, its tile, and each tile's fractional (and triclinic Cartesian) bbox ----
    plan.local_shift.resize(3 * static_cast<size_t>(n));
    std::unique_ptr<int32_t[]> tile_of;
    std::vector<double> tile_lo, tile_hi, tile_clo, tile_chi;
    const bool triclinic_aabb = (!g.ortho && reach > 0.0);
    if (reach > 0.0) {
        tile_of.reset(new int32_t[static_cast<size_t>(n)]);
        tile_lo.resize(3 * static_cast<size_t>(tiles));
        tile_hi.resize(3 * static_cast<size_t>(tiles));
        if (triclinic_aabb) {
            tile_clo.resize(3 * static_cast<size_t>(tiles));
            tile_chi.resize(3 * static_cast<size_t>(tiles));
        }
    }
    auto shift_range = [&](int64_t t0, int64_t t1) {
        const bool fast_ortho = all_in_cell && g.ortho;
        const double inv0 = g.inv[0], inv1 = g.inv[4], inv2 = g.inv[8];
        for (int64_t t = t0; t < t1; t++) {
            double lo0 = 2.0, lo1 = 2.0, lo2 = 2.0, hi0 = -1.0, hi1 = -1.0, hi2 = -1.0;
            double clo0 = 1e300, clo1 = 1e300, clo2 = 1e300, chi0 = -1e300, chi1 = -1e300, chi2 = -1e300;
            if (fast_ortho) {
                for (int64_t p = plan.local_ptr[static_cast<size_t>(t)]; p < plan.local_ptr[static_cast<size_t>(t) + 1]; p++) {
                    const int32_t a = plan.local[static_cast<size_t>(p)];
                    if (reach > 0.0) {
                        tile_of[static_cast<size_t>(a)] = static_cast<int32_t>(t);
                        const double* pos = positions + 3 * static_cast<int64_t>(a);
                        const double f0 = pos[0] * inv0, f1 = pos[1] * inv1, f2 = pos[2] * inv2;
                        if (f0 < lo0) lo0 = f0;
                        if (f0 > hi0) hi0 = f0;
                        if (f1 < lo1) lo1 = f1;
                        if (f1 > hi1) hi1 = f1;
                        if (f2 < lo2) lo2 = f2;
                        if (f2 > hi2) hi2 = f2;
                    }
                }
            } else {
                for (int64_t p = plan.local_ptr[static_cast<size_t>(t)]; p < plan.local_ptr[static_cast<size_t>(t) + 1]; p++) {
                    const int32_t a = plan.local[static_cast<size_t>(p)];
                    double f[3];
                    int32_t whole[3];
                    wrapped(g, positions, a, f, whole);
                    const int32_t s0 = -whole[0], s1 = -whole[1], s2 = -whole[2];
                    plan.local_shift[3 * static_cast<size_t>(p) + 0] = s0;
                    plan.local_shift[3 * static_cast<size_t>(p) + 1] = s1;
                    plan.local_shift[3 * static_cast<size_t>(p) + 2] = s2;
                    if (reach > 0.0) {
                        tile_of[static_cast<size_t>(a)] = static_cast<int32_t>(t);
                        if (f[0] < lo0) lo0 = f[0];
                        if (f[0] > hi0) hi0 = f[0];
                        if (f[1] < lo1) lo1 = f[1];
                        if (f[1] > hi1) hi1 = f[1];
                        if (f[2] < lo2) lo2 = f[2];
                        if (f[2] > hi2) hi2 = f[2];
                        if (triclinic_aabb) {
                            const double* pos = positions + 3 * static_cast<int64_t>(a);
                            const double ds0 = static_cast<double>(s0), ds1 = static_cast<double>(s1), ds2 = static_cast<double>(s2);
                            const double cx = pos[0] + ds0 * g.c[0] + ds1 * g.c[3] + ds2 * g.c[6];
                            const double cy = pos[1] + ds0 * g.c[1] + ds1 * g.c[4] + ds2 * g.c[7];
                            const double cz = pos[2] + ds0 * g.c[2] + ds1 * g.c[5] + ds2 * g.c[8];
                            if (cx < clo0) clo0 = cx;
                            if (cx > chi0) chi0 = cx;
                            if (cy < clo1) clo1 = cy;
                            if (cy > chi1) chi1 = cy;
                            if (cz < clo2) clo2 = cz;
                            if (cz > chi2) chi2 = cz;
                        }
                    }
                }
            }
            if (reach > 0.0) {
                tile_lo[3 * static_cast<size_t>(t) + 0] = lo0;
                tile_lo[3 * static_cast<size_t>(t) + 1] = lo1;
                tile_lo[3 * static_cast<size_t>(t) + 2] = lo2;
                tile_hi[3 * static_cast<size_t>(t) + 0] = hi0;
                tile_hi[3 * static_cast<size_t>(t) + 1] = hi1;
                tile_hi[3 * static_cast<size_t>(t) + 2] = hi2;
                if (triclinic_aabb) {
                    tile_clo[3 * static_cast<size_t>(t) + 0] = clo0;
                    tile_clo[3 * static_cast<size_t>(t) + 1] = clo1;
                    tile_clo[3 * static_cast<size_t>(t) + 2] = clo2;
                    tile_chi[3 * static_cast<size_t>(t) + 0] = chi0;
                    tile_chi[3 * static_cast<size_t>(t) + 1] = chi1;
                    tile_chi[3 * static_cast<size_t>(t) + 2] = chi2;
                }
            }
        }
    };
    if (n_thr <= 1 || tiles < 16) {
        shift_range(0, tiles);
    } else {
        std::vector<std::thread> th;
        th.reserve((size_t)n_thr);
        for (int tid = 0; tid < n_thr; ++tid) {
            const int64_t t0 = tiles * tid / n_thr;
            const int64_t t1 = tiles * (tid + 1) / n_thr;
            th.emplace_back([&, t0, t1]() { shift_range(t0, t1); });
        }
        for (auto& t : th) t.join();
    }
    plan.ghost_ptr.assign(static_cast<size_t>(tiles) + 1, 0);
    if (reach == 0.0) return plan;

    // ---- ghost candidates ----
    // Bins of fractional coordinates about `reach` wide (and of at least about eight atoms), with their atoms.
    const double width = std::max(reach, std::cbrt(8.0 * g.volume / static_cast<double>(n)));
    int m[3];
    for (int i = 0; i < 3; i++) m[i] = std::max(1, static_cast<int>(std::min(1048576.0, std::floor(g.spacing[i] / width))));
    const int64_t bins = count_of(m, "the bin grid");
    std::vector<int64_t> bin_start(static_cast<size_t>(bins) + 1, 0);
    std::unique_ptr<int32_t[]> bin_atom(new int32_t[static_cast<size_t>(n)]);
    {
        std::unique_ptr<int32_t[]> bin(new int32_t[static_cast<size_t>(n)]);
        // Cap per-thread bin histogram memory to <= 256 MiB (int32_t counts suffice since n <= INT32_MAX).
        const int max_bin_thr = static_cast<int>(std::max<int64_t>(1, (256LL * 1024 * 1024 / 4) / std::max<int64_t>(1, bins)));
        const int bin_thr = std::min(n_thr, max_bin_thr);
        if (bin_thr <= 1) {
            for (int64_t a = 0; a < n; a++) {
                double f[3];
                int32_t whole[3];
                wrapped(g, positions, a, f, whole);
                const int64_t b = cell_index(f, m);
                bin[static_cast<size_t>(a)] = static_cast<int32_t>(b);
                bin_start[static_cast<size_t>(b) + 1]++;
            }
            for (int64_t b = 0; b < bins; b++) bin_start[static_cast<size_t>(b) + 1] += bin_start[static_cast<size_t>(b)];
            std::vector<int64_t> fill(bin_start.begin(), bin_start.end() - 1);
            for (int64_t a = 0; a < n; a++) bin_atom[static_cast<size_t>(fill[static_cast<size_t>(bin[static_cast<size_t>(a)])]++)] = static_cast<int32_t>(a);
        } else {
            std::vector<std::vector<int32_t>> t_bcnt((size_t)bin_thr, std::vector<int32_t>((size_t)bins, 0));
            std::vector<std::thread> th;
            th.reserve((size_t)bin_thr);
            for (int tid = 0; tid < bin_thr; ++tid) {
                const int64_t a0 = n * tid / bin_thr;
                const int64_t a1 = n * (tid + 1) / bin_thr;
                th.emplace_back([&, tid, a0, a1]() {
                    auto& cnt = t_bcnt[(size_t)tid];
                    for (int64_t a = a0; a < a1; ++a) {
                        double f[3];
                        int32_t whole[3];
                        wrapped(g, positions, a, f, whole);
                        const int64_t b = cell_index(f, m);
                        bin[(size_t)a] = static_cast<int32_t>(b);
                        cnt[(size_t)b]++;
                    }
                });
            }
            for (auto& t : th) t.join();
            int64_t run = 0;
            for (int64_t b = 0; b < bins; ++b) {
                bin_start[(size_t)b] = run;
                for (int tid = 0; tid < bin_thr; ++tid) {
                    const int32_t c = t_bcnt[(size_t)tid][(size_t)b];
                    t_bcnt[(size_t)tid][(size_t)b] = static_cast<int32_t>(run);
                    run += c;
                }
            }
            bin_start[(size_t)bins] = run;
            th.clear();
            for (int tid = 0; tid < bin_thr; ++tid) {
                const int64_t a0 = n * tid / bin_thr;
                const int64_t a1 = n * (tid + 1) / bin_thr;
                th.emplace_back([&, tid, a0, a1]() {
                    auto& off = t_bcnt[(size_t)tid];
                    for (int64_t a = a0; a < a1; ++a)
                        bin_atom[(size_t)(off[(size_t)bin[(size_t)a]]++)] = static_cast<int32_t>(a);
                });
            }
            for (auto& t : th) t.join();
        }
    }
    // A plane's distance bounds every distance across it: an atom within `reach` of a local differs from it by at
    // most reach / spacing in each fractional coordinate. A hair more, so that rounding never loses a neighbour.
    double r[3];
    for (int i = 0; i < 3; i++) r[i] = reach / g.spacing[i] * (1.0 + 1e-12) + 1e-12;
    auto collect_ghosts = [&](int64_t t0, int64_t t1, std::vector<int32_t>& out_g, std::vector<int32_t>& out_gs,
                              std::vector<int64_t>& counts_out) {
        const size_t est = static_cast<size_t>(plan.local_ptr[static_cast<size_t>(t1)] - plan.local_ptr[static_cast<size_t>(t0)]) * 2;
        out_g.reserve(est);
        out_gs.reserve(3 * est);
        const bool fast_ortho = all_in_cell && g.ortho;
        const double inv0 = g.inv[0], inv1 = g.inv[4], inv2 = g.inv[8];
        const double reach_eps = reach * (1.0 + 1e-9) + 1e-9;
        const double reach_eps2 = reach_eps * reach_eps;
        for (int64_t t = t0; t < t1; t++) {
            const size_t g_start = out_g.size();
            double lo[3] = {tile_lo[3 * static_cast<size_t>(t) + 0], tile_lo[3 * static_cast<size_t>(t) + 1],
                            tile_lo[3 * static_cast<size_t>(t) + 2]};
            double hi[3] = {tile_hi[3 * static_cast<size_t>(t) + 0], tile_hi[3 * static_cast<size_t>(t) + 1],
                            tile_hi[3 * static_cast<size_t>(t) + 2]};
            double clo[3] = {0.0, 0.0, 0.0}, chi[3] = {0.0, 0.0, 0.0};
            if (triclinic_aabb) {
                for (int i = 0; i < 3; i++) {
                    clo[i] = tile_clo[3 * static_cast<size_t>(t) + i];
                    chi[i] = tile_chi[3 * static_cast<size_t>(t) + i];
                }
            }
            int64_t first[3], last[3], lo_in[3], hi_in[3];
            for (int i = 0; i < 3; i++) {  // one bin more on each side: the test below is the exact one
                lo[i] -= r[i];
                hi[i] += r[i];
                first[i] = static_cast<int64_t>(std::floor(lo[i] * m[i])) - 1;
                last[i] = static_cast<int64_t>(std::floor(hi[i] * m[i])) + 1;
                lo_in[i] = static_cast<int64_t>(std::ceil(lo[i] * m[i]));
                hi_in[i] = static_cast<int64_t>(std::floor(hi[i] * m[i])) - 1;
            }
            for (int64_t b0 = first[0]; b0 <= last[0]; b0++) {
                const int64_t image0 = floor_div(b0, m[0]);
                const bool in0 = (b0 >= lo_in[0] && b0 <= hi_in[0]);
                const double lo0_adj = lo[0] - static_cast<double>(image0), hi0_adj = hi[0] - static_cast<double>(image0);
                for (int64_t b1 = first[1]; b1 <= last[1]; b1++) {
                    const int64_t image1 = floor_div(b1, m[1]);
                    const bool in01 = in0 && (b1 >= lo_in[1] && b1 <= hi_in[1]);
                    const double lo1_adj = lo[1] - static_cast<double>(image1), hi1_adj = hi[1] - static_cast<double>(image1);
                    for (int64_t b2 = first[2]; b2 <= last[2]; b2++) {
                        const int64_t image2 = floor_div(b2, m[2]);
                        const int64_t bin = ((b0 - image0 * m[0]) * m[1] + (b1 - image1 * m[1])) * m[2] + (b2 - image2 * m[2]);
                        const int64_t q0 = bin_start[static_cast<size_t>(bin)];
                        const int64_t q1 = bin_start[static_cast<size_t>(bin) + 1];
                        if (q0 == q1) continue;
                        const bool home = image0 == 0 && image1 == 0 && image2 == 0;
                        if (fast_ortho && in01 && b2 >= lo_in[2] && b2 <= hi_in[2]) {
                            const int32_t s0 = static_cast<int32_t>(image0);
                            const int32_t s1 = static_cast<int32_t>(image1);
                            const int32_t s2 = static_cast<int32_t>(image2);
                            if (home) {
                                for (int64_t q = q0; q < q1; q++) {
                                    const int32_t a = bin_atom[static_cast<size_t>(q)];
                                    if (tile_of[static_cast<size_t>(a)] == t) continue;
                                    out_g.push_back(a);
                                    out_gs.push_back(s0);
                                    out_gs.push_back(s1);
                                    out_gs.push_back(s2);
                                }
                            } else {
                                const size_t cur = out_g.size();
                                const size_t cnt = static_cast<size_t>(q1 - q0);
                                out_g.resize(cur + cnt);
                                std::memcpy(out_g.data() + cur, bin_atom.get() + q0, cnt * sizeof(int32_t));
                                out_gs.resize(3 * (cur + cnt));
                                int32_t* dst = out_gs.data() + 3 * cur;
                                for (size_t k = 0; k < cnt; ++k) {
                                    dst[3 * k + 0] = s0;
                                    dst[3 * k + 1] = s1;
                                    dst[3 * k + 2] = s2;
                                }
                            }
                            continue;
                        }
                        if (fast_ortho) {
                            const double lo2_adj = lo[2] - static_cast<double>(image2), hi2_adj = hi[2] - static_cast<double>(image2);
                            const int32_t s0 = static_cast<int32_t>(image0);
                            const int32_t s1 = static_cast<int32_t>(image1);
                            const int32_t s2 = static_cast<int32_t>(image2);
                            for (int64_t q = q0; q < q1; q++) {
                                const int32_t a = bin_atom[static_cast<size_t>(q)];
                                if (home && tile_of[static_cast<size_t>(a)] == t) continue;
                                const double* pos = positions + 3 * static_cast<int64_t>(a);
                                const double f0 = pos[0] * inv0;
                                if (f0 < lo0_adj || f0 > hi0_adj) continue;
                                const double f1 = pos[1] * inv1;
                                if (f1 < lo1_adj || f1 > hi1_adj) continue;
                                const double f2 = pos[2] * inv2;
                                if (f2 < lo2_adj || f2 > hi2_adj) continue;
                                out_g.push_back(a);
                                out_gs.push_back(s0);
                                out_gs.push_back(s1);
                                out_gs.push_back(s2);
                            }
                            continue;
                        }
                        for (int64_t q = q0; q < q1; q++) {
                            const int32_t a = bin_atom[static_cast<size_t>(q)];
                            if (home && tile_of[static_cast<size_t>(a)] == t) continue;  // a local of this tile
                            double f[3];
                            int32_t whole[3];
                            wrapped(g, positions, a, f, whole);
                            const double x0 = f[0] + static_cast<double>(image0), x1 = f[1] + static_cast<double>(image1),
                                         x2 = f[2] + static_cast<double>(image2);
                            if (x0 < lo[0] || x0 > hi[0] || x1 < lo[1] || x1 > hi[1] || x2 < lo[2] || x2 > hi[2]) continue;
                            const int32_t s0 = static_cast<int32_t>(image0) - whole[0];
                            const int32_t s1 = static_cast<int32_t>(image1) - whole[1];
                            const int32_t s2 = static_cast<int32_t>(image2) - whole[2];
                            if (triclinic_aabb) {
                                // Conservative Euclidean point-to-AABB filter eliminates acute-corner ghost bloat on skewed triclinic cells.
                                const double* pos = positions + 3 * static_cast<int64_t>(a);
                                const double ds0 = static_cast<double>(s0), ds1 = static_cast<double>(s1), ds2 = static_cast<double>(s2);
                                const double cx = pos[0] + ds0 * g.c[0] + ds1 * g.c[3] + ds2 * g.c[6];
                                const double cy = pos[1] + ds0 * g.c[1] + ds1 * g.c[4] + ds2 * g.c[7];
                                const double cz = pos[2] + ds0 * g.c[2] + ds1 * g.c[5] + ds2 * g.c[8];
                                const double dx = cx < clo[0] ? (clo[0] - cx) : (cx > chi[0] ? (cx - chi[0]) : 0.0);
                                const double dy = cy < clo[1] ? (clo[1] - cy) : (cy > chi[1] ? (cy - chi[1]) : 0.0);
                                const double dz = cz < clo[2] ? (clo[2] - cz) : (cz > chi[2] ? (cz - chi[2]) : 0.0);
                                if (dx * dx + dy * dy + dz * dz > reach_eps2) continue;
                            }
                            out_g.push_back(a);
                            out_gs.push_back(s0);
                            out_gs.push_back(s1);
                            out_gs.push_back(s2);
                        }
                    }
                }
            }
            counts_out[static_cast<size_t>(t)] = static_cast<int64_t>(out_g.size() - g_start);
        }
    };
    if (n_thr <= 1 || tiles < 16) {
        std::vector<int64_t> gcnt(static_cast<size_t>(tiles), 0);
        collect_ghosts(0, tiles, plan.ghost, plan.ghost_shift, gcnt);
        int64_t run = 0;
        for (int64_t t = 0; t < tiles; t++) {
            run += gcnt[static_cast<size_t>(t)];
            plan.ghost_ptr[static_cast<size_t>(t) + 1] = run;
        }
    } else {
        std::vector<int64_t> gcnt(static_cast<size_t>(tiles), 0);
        std::vector<std::vector<int32_t>> tg((size_t)n_thr), tgs((size_t)n_thr);
        std::vector<std::thread> th;
        th.reserve((size_t)n_thr);
        for (int tid = 0; tid < n_thr; ++tid) {
            const int64_t t0 = tiles * tid / n_thr;
            const int64_t t1 = tiles * (tid + 1) / n_thr;
            th.emplace_back([&, tid, t0, t1]() { collect_ghosts(t0, t1, tg[(size_t)tid], tgs[(size_t)tid], gcnt); });
        }
        for (auto& t : th) t.join();
        std::vector<int64_t> thr_off((size_t)n_thr + 1, 0);
        int64_t run = 0;
        for (int tid = 0; tid < n_thr; ++tid) {
            thr_off[(size_t)tid] = run;
            run += static_cast<int64_t>(tg[(size_t)tid].size());
        }
        thr_off[(size_t)n_thr] = run;
        int64_t trun = 0;
        for (int64_t t = 0; t < tiles; t++) {
            trun += gcnt[static_cast<size_t>(t)];
            plan.ghost_ptr[static_cast<size_t>(t) + 1] = trun;
        }
        plan.ghost.resize(static_cast<size_t>(run));
        plan.ghost_shift.resize(3 * static_cast<size_t>(run));
        th.clear();
        for (int tid = 0; tid < n_thr; ++tid) {
            th.emplace_back([&, tid]() {
                const size_t off = static_cast<size_t>(thr_off[(size_t)tid]);
                if (!tg[(size_t)tid].empty()) {
                    std::memcpy(plan.ghost.data() + off, tg[(size_t)tid].data(), tg[(size_t)tid].size() * sizeof(int32_t));
                    std::memcpy(plan.ghost_shift.data() + 3 * off, tgs[(size_t)tid].data(), tgs[(size_t)tid].size() * sizeof(int32_t));
                }
                tg[(size_t)tid].clear();
                tg[(size_t)tid].shrink_to_fit();
                tgs[(size_t)tid].clear();
                tgs[(size_t)tid].shrink_to_fit();
            });
        }
        for (auto& t : th) t.join();
    }
    return plan;
}

void tile_dependencies(const TilePlan& plan, std::vector<int64_t>& needs_ptr, std::vector<int64_t>& needs,
                       std::vector<int64_t>& ready) {
    const int64_t tiles = plan.tiles();
    int32_t most = -1;
    for (int32_t a : plan.local) most = std::max(most, a);
    std::vector<int64_t> tile_of(static_cast<size_t>(most) + 1, -1);
    for (int64_t t = 0; t < tiles; t++)
        for (int64_t p = plan.local_ptr[static_cast<size_t>(t)]; p < plan.local_ptr[static_cast<size_t>(t) + 1]; p++)
            tile_of[static_cast<size_t>(plan.local[static_cast<size_t>(p)])] = t;
    needs_ptr.assign(static_cast<size_t>(tiles) + 1, 0);
    needs.clear();
    ready.resize(static_cast<size_t>(tiles));
    for (int64_t t = 0; t < tiles; t++) ready[static_cast<size_t>(t)] = t;
    std::vector<int64_t> mark(static_cast<size_t>(tiles), -1), mine;
    for (int64_t t = 0; t < tiles; t++) {
        mine.clear();
        auto take = [&](int32_t a) {
            const int64_t u = tile_of[static_cast<size_t>(a)];
            if (mark[static_cast<size_t>(u)] == t) return;
            mark[static_cast<size_t>(u)] = t;
            mine.push_back(u);
            ready[static_cast<size_t>(u)] = std::max(ready[static_cast<size_t>(u)], t);
        };
        for (int64_t p = plan.local_ptr[static_cast<size_t>(t)]; p < plan.local_ptr[static_cast<size_t>(t) + 1]; p++)
            take(plan.local[static_cast<size_t>(p)]);
        for (int64_t p = plan.ghost_ptr[static_cast<size_t>(t)]; p < plan.ghost_ptr[static_cast<size_t>(t) + 1]; p++)
            take(plan.ghost[static_cast<size_t>(p)]);
        std::sort(mine.begin(), mine.end());
        needs.insert(needs.end(), mine.begin(), mine.end());
        needs_ptr[static_cast<size_t>(t) + 1] = static_cast<int64_t>(needs.size());
    }
}

std::vector<SweepStep> wavefront_schedule(int64_t tiles, const int64_t* needs_ptr, const int64_t* needs,
                                          const int64_t* ready, const int64_t* counts, int group, int64_t* peak) {
    if (tiles < 1 || !needs_ptr || !needs || !ready || !counts)
        throw std::runtime_error("wavefront_schedule: tiles must be positive and needs, ready and counts given");
    for (int64_t t = 0; t < tiles; t++) {
        bool self = false;
        for (int64_t i = needs_ptr[t]; i < needs_ptr[t + 1]; i++) {
            if (needs[i] < 0 || needs[i] >= tiles)
                throw std::runtime_error("wavefront_schedule: tile " + std::to_string(t) + " needs a tile out of range");
            self = self || needs[i] == t;
        }
        if (!self) throw std::runtime_error("wavefront_schedule: tile " + std::to_string(t) + " does not need itself");
        if (ready[t] < t || ready[t] >= tiles)
            throw std::runtime_error("wavefront_schedule: tile " + std::to_string(t) + " is ready before its own sweep 2");
    }
    const int64_t step = std::max(1, group);
    std::vector<int64_t> order(static_cast<size_t>(tiles));
    for (int64_t t = 0; t < tiles; t++) order[static_cast<size_t>(t)] = t;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return ready[a] < ready[b]; });
    std::vector<char> done(static_cast<size_t>(tiles), 0);
    std::vector<SweepStep> steps;
    steps.reserve(3 * static_cast<size_t>(tiles));
    int64_t live = 0, most = 0, next3 = 0;
    for (int64_t start = 0; start < tiles; start += step) {
        const int64_t stop = std::min(tiles, start + step);
        for (int64_t t = start; t < stop; t++)
            for (int64_t i = needs_ptr[t]; i < needs_ptr[t + 1]; i++) {
                const int64_t u = needs[i];
                if (done[static_cast<size_t>(u)]) continue;
                done[static_cast<size_t>(u)] = 1;
                steps.push_back({1, u});
                live += counts[u];
                most = std::max(most, live);
            }
        for (int64_t t = start; t < stop; t++) steps.push_back({2, t});
        while (next3 < tiles && ready[order[static_cast<size_t>(next3)]] < stop) {
            const int64_t u = order[static_cast<size_t>(next3++)];
            steps.push_back({3, u});
            live -= counts[u];
        }
    }
    if (peak) *peak = most;
    return steps;
}

}  // namespace loup

// ------------------------------------------------------------------------------------------------- C interface
namespace {
thread_local loup::TilePlan t_plan;
thread_local std::string t_error;
}  // namespace

extern "C" {

int loup_tile_plan(const double* positions, long long n_atoms, const double* cell, int receivers, long long edges,
                   const int* degree, double reach, const int* shape, long long* n_tiles, long long* n_ghosts,
                   int* grid) {
    try {
        t_plan = loup::plan_tiles(positions, n_atoms, cell, receivers, edges, degree, reach, shape);
    } catch (const std::exception& e) {
        t_plan = loup::TilePlan();
        t_error = e.what();
        return -1;
    }
    t_error.clear();
    if (n_tiles) *n_tiles = t_plan.tiles();
    if (n_ghosts) *n_ghosts = static_cast<long long>(t_plan.ghost.size());
    if (grid) std::memcpy(grid, t_plan.grid, sizeof(t_plan.grid));
    return 0;
}

int loup_tile_plan_copy(long long* local_ptr, int* local, int* local_shift, long long* ghost_ptr, int* ghost,
                        int* ghost_shift) {
    if (t_plan.local_ptr.empty()) {
        t_error = "loup_tile_plan_copy: there is no plan; call loup_tile_plan first";
        return -1;
    }
    const size_t tiles = t_plan.local_ptr.size();
    if (local_ptr)
        for (size_t i = 0; i < tiles; i++) local_ptr[i] = t_plan.local_ptr[i];
    if (ghost_ptr)
        for (size_t i = 0; i < tiles; i++) ghost_ptr[i] = t_plan.ghost_ptr[i];
    if (local) std::memcpy(local, t_plan.local.data(), t_plan.local.size() * sizeof(int32_t));
    if (local_shift) std::memcpy(local_shift, t_plan.local_shift.data(), t_plan.local_shift.size() * sizeof(int32_t));
    if (ghost && !t_plan.ghost.empty()) std::memcpy(ghost, t_plan.ghost.data(), t_plan.ghost.size() * sizeof(int32_t));
    if (ghost_shift && !t_plan.ghost_shift.empty())
        std::memcpy(ghost_shift, t_plan.ghost_shift.data(), t_plan.ghost_shift.size() * sizeof(int32_t));
    return 0;
}

const char* loup_tile_plan_error(void) { return t_error.c_str(); }

int loup_tile_plan_occupied_planes(void) { return t_plan.occupied_planes; }

int loup_tile_plan_wavefront(const double* positions, long long n_atoms, const double* cell, int receivers,
                             double reach, double boundary_skin, const int* shape, long long* n_tiles,
                             long long* n_ghosts, int* grid) {
    try {
        t_plan = loup::plan_tiles(positions, n_atoms, cell, receivers, 0, nullptr, reach, shape, boundary_skin);
    } catch (const std::exception& e) {
        t_plan = loup::TilePlan();
        t_error = e.what();
        return -1;
    }
    t_error.clear();
    if (n_tiles) *n_tiles = t_plan.tiles();
    if (n_ghosts) *n_ghosts = static_cast<long long>(t_plan.ghost.size());
    if (grid) std::memcpy(grid, t_plan.grid, sizeof(t_plan.grid));
    return 0;
}

int loup_tile_dependencies(long long* needs_ptr, long long* needs, long long* ready, long long* n_needs) {
    if (t_plan.local_ptr.empty()) {
        t_error = "loup_tile_dependencies: there is no plan; call loup_tile_plan first";
        return -1;
    }
    std::vector<int64_t> p, nd, r;
    loup::tile_dependencies(t_plan, p, nd, r);
    if (n_needs) *n_needs = static_cast<long long>(nd.size());
    if (needs_ptr) for (size_t i = 0; i < p.size(); i++) needs_ptr[i] = p[i];
    if (needs) for (size_t i = 0; i < nd.size(); i++) needs[i] = nd[i];
    if (ready) for (size_t i = 0; i < r.size(); i++) ready[i] = r[i];
    return 0;
}

int loup_wavefront_schedule(long long tiles, const long long* needs_ptr, const long long* needs,
                            const long long* ready, const long long* counts, int group, int* out_sweep,
                            long long* out_tile, long long* out_peak) {
    static_assert(sizeof(long long) == sizeof(int64_t), "long long is 64 bits");
    try {
        int64_t peak = 0;
        const auto steps = loup::wavefront_schedule(tiles, reinterpret_cast<const int64_t*>(needs_ptr),
                                                    reinterpret_cast<const int64_t*>(needs),
                                                    reinterpret_cast<const int64_t*>(ready),
                                                    reinterpret_cast<const int64_t*>(counts), group, &peak);
        for (size_t i = 0; i < steps.size(); i++) {
            if (out_sweep) out_sweep[i] = steps[i].sweep;
            if (out_tile) out_tile[i] = steps[i].tile;
        }
        if (out_peak) *out_peak = peak;
    } catch (const std::exception& e) {
        t_error = e.what();
        return -1;
    }
    t_error.clear();
    return 0;
}

}  // extern "C"
