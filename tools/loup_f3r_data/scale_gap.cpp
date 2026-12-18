// SPDX-License-Identifier: GPL-2.0-only
// Replay the published scale draw, keeping per-probe visits rather than group totals.
#include "common/extxyz_dataset.hpp"
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

using namespace loup_f_g1;
namespace {
constexpr int mat = 315276, tail = 229325, ordinary = 1474560;
constexpr int replay = 65536, sample = 438439, draws = replay + mat + tail + sample;
static_assert(draws == 1048576);

void audit(const char* arm, int size, int seed, std::vector<int> low, const std::vector<int>& probes) {
    // These permutations persist across epochs. Reset only between fits.
    std::reverse(low.begin(), low.end());
    std::vector<int> pool(size), order(draws);
    std::vector<unsigned char> visits(size);
    std::iota(pool.rbegin(), pool.rend(), mat);
    Rng64 rng(seed + 777);
    std::cout << arm << '-' << seed;
    for (int ep = 1; ep <= 24; ++ep) {
        shuffle_indices(low, rng);
        shuffle_indices(pool, rng);
        auto it = std::copy_n(low.begin(), replay, order.begin());
        std::iota(it, it + mat, 0);
        it += mat;
        std::iota(it, it + tail, mat + size);
        it += tail;
        std::copy(pool.end() - sample, pool.end(), it);
        for (; it != order.end(); ++it) ++visits[*it - mat];
        shuffle_indices(order, rng);
        uint64_t hash = 14695981039346656037ULL;
        for (int i : order) hash = (hash ^ uint64_t(i)) * 1099511628211ULL;
        std::cout << ' ' << std::hex << std::setfill('0') << std::setw(16) << hash << std::dec;
    }
    auto old_end = visits.begin() + ordinary;
    std::cout << ' ' << std::count(visits.begin(), old_end, 0)
              << ' ' << std::count(old_end, visits.end(), 0)
              << ' ' << std::accumulate(visits.begin(), old_end, 0);
    for (int i : probes) std::cout << ' ' << int(visits.at(i));
    std::cout << '\n';
}
} // namespace

int main() {
    std::vector<int> low(132598), probes(2046);
    for (int& i : low) if (!(std::cin >> i) || i < 0 || i >= mat) return 2;
    for (int& i : probes) if (!(std::cin >> i) || i < 0 || i >= 720896) return 2;
    for (int s : {42, 43, 44}) {
        audit("G", ordinary, s, low, probes);
        audit("M3", ordinary + 980839, s, low, probes);
        audit("M5", ordinary + 2980839, s, low, probes);
        // X3 has the identical M3 integer process. Check both sets of native hashes.
    }
    return std::cout.good() ? 0 : 1;
}
