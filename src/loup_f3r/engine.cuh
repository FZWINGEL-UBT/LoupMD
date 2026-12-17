#pragma once
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace f3r {
struct Config {
    int variant = 6; // R1 local, R2 scalar, R3/R5 static, R4/R6 dynamic, R5/R6 joint
    std::array<int,5> width{256,96,64,32,24};
    int chemical = 128;
    int rank = 24; // independent projections per irrep for tensor products
    double cutoff = 6.;
    std::vector<int> species; // atomic numbers, in model order
    std::vector<std::string> heads;
    std::vector<double> e0; // [head][species], fixed eV offsets
    void narrow() { width = {8,4,4,3,2}; chemical = 8; rank = 2; }
    int head(const std::string& name) const;
    int element(int atomic_number) const;
};
struct Block { std::string name; int offset, rows, cols; }; // contiguous row-major
struct Layout {
    explicit Layout(const Config&);
    std::vector<Block> blocks;
    int size = 0;
    std::vector<double> initialize(uint64_t seed) const;
private:
    std::vector<int> species_;
};
struct Weights {
    Config config;
    std::vector<double> theta;
    void save(const std::string& path) const;
    static Weights load(const std::string& path);
};

// One full directed CSR per call. All pointers below are DEVICE pointers.
// col includes every periodic image separately. image is Cartesian in Angstrom,
// d_ij = xyz[j] - xyz[i] + image[e]; null image for isolated systems.
struct Graph {
    int n, edges, head;
    const int *species, *row, *col; // zero-based MODEL indices; row[n] <= edges (capacity)
    const double *xyz, *image;     // [n,3], [edges,3]
    // Optional disjoint CSR packing for training only. No cross-frame edges.
    int frames = 1;
    const int *frame = nullptr, *heads = nullptr; // [n], [frames] replacing head
};
struct Output {
    double *energy, *force, *strain; // overwritten [frames], [n,3], [frames,6] xx yy zz xy xz yz
};
// strain = +dE/deformation, upper triangle (no factor two), eV. Stress = strain/V.
// Seeds are dLoss/dOutput, including the sign for the force residual as-is.
struct Seeds { const double *energy, *force, *strain; }; // same shapes, null means zero

// Link src/loup_f3r/engine.cu (nvcc C++17 -I<md>/src -I<md>/include -ldl).
// Capacity fixed at construction, no allocation/synchronization during calls.
// Outputs, parameters and graph belong to caller. One stream at a time per Engine.
template<class Real> class Engine {
    struct Impl;
    Impl* p;
public:
    Engine(const Config&, int max_atoms, int max_edges, bool enable_mixed = false);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    void evaluate(Graph, const Real* theta, Output, cudaStream_t stream = nullptr);
    // Dual-over-reverse; ADDS the parameter VJP to grad[Layout::size].
    void mixed(Graph, const Real* theta, Seeds, Real* grad, cudaStream_t stream = nullptr);
};
extern template class Engine<float>;
extern template class Engine<double>;
} // namespace f3r
