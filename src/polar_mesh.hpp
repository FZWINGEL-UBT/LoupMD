#pragma once
// After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 5-6 and Fig. 1b: the long-range term of learned
// charges as smooth PME on an FP64 (or, with LOUP_POLAR_MESH_FP32=1, FP32) cuFFT / hipFFT mesh, one global stage per force call, the reciprocal grid held as R2C
// half-spectra in one workspace. Here for MACE-POLAR-1's k-space (ERSTREAM_IDEAS.md item 1): Gaussian-smeared
// monopoles and dipoles in two spin channels, read back through the l = 0 and l = 1 projections of two Gaussian
// widths, masked at kcut so the k-set is the direct sum's (src/polar.cu); SPME itself after Essmann et al. 1995, the
// mesh machinery shared with the D3 split sum (src/pme_common.cuh).
//
// Per-atom arrays in and out only (positions as the 32-bit fixed-point fractions of polar.cu's frac_kernel, charges,
// feature gradients; features, dq, forces, virial), so a tiled caller can use it as it is.
#include <cstddef>

#include "gpu_api.hpp"

namespace loup {

struct PolarMeshConsts {
    double d0, d1;          // density basis: monopole and dipole stencil weights (pref, cl_scale, Y_l)
    double c0[2], c1[2];    // feature bases per width: l = 0 and l = 1
    double sd2, sf2[2];     // sigma_d^2, sigma_f^2
    double FC, kcut;        // field constant, k cutoff (1/A)
};

class PolarMesh {
public:
    // fp32: a float grid, float spreads and R2C / C2R transforms (LOUP_POLAR_MESH_FP32=1); the k-space energy and
    // virial sums and the gathers' sums stay double. Refused when this cuFFT / hipFFT has no R2C / C2R.
    PolarMesh(const PolarMeshConsts& c, int order, double spacing_A, bool fp32 = false);
    ~PolarMesh();
    PolarMesh(const PolarMesh&) = delete;
    PolarMesh& operator=(const PolarMesh&) = delete;

    // The mesh of a cell (rows = lattice vectors; inv = inv(cell); nmax[a] the direct sum's index bound along a).
    // Plans and buffers are made here: call outside stream capture.
    void set_cell(const double* cell, const double* inv, double vol, const int nmax[3]);
    size_t bytes() const { return bytes_; }
    const int* dims() const { return k_; }

    // f16[a][ch * 8 + s * 4 + m] = the raw features of q (q[a][ch * 4 + m], m = monopole, dipole y, z, x).
    // deriv (kDerivPerAtom doubles per atom, or null): the two fields' gradients and Hessians at each atom, kept for
    // features_bwd of the same q and positions (no field rebuilt there)
    static constexpr int kDerivPerAtom = 2 * 2 * 9;  // [ch][s][9][N]
    void features(cudaStream_t st, int N, const unsigned* fracu, const float* q, float* f16,
                  double* deriv = nullptr) const;
    // E += the Coulomb energy of qt [N][4]; dq[a][m] (row stride 8) += dE/dqt; forces -= dE/dr; virial += dE/deps
    // (xx, xy, xz, yy, yz, zz) when virial is not null
    void energy(cudaStream_t st, int N, const unsigned* fracu, const float* qt, double* energy, float* dq,
                double* forces, double* virial) const;
    // The reverse of features at the charges q [N][8] with the feature gradient g16 [N][16]: dq [N][8] += dE/dq,
    // forces -= dE/dr, virial += dE/deps; deriv as features kept it for this q
    void features_bwd(cudaStream_t st, int N, const unsigned* fracu, const float* q, const float* g16,
                      const double* deriv, float* dq, double* forces, double* virial) const;

private:
    void destroy();
    PolarMeshConsts c_;
    int order_;
    double spacing_;
    bool fp32_;
    int k_[3] = {0, 0, 0};
    double J_[9] = {}, kb_[9] = {}, vol_ = 0.0;
    double* bmod_[3] = {nullptr, nullptr, nullptr};
    void* grid_ = nullptr;                               // double, or float with fp32_ (up to 4 contiguous grids when batch_on_)
    void *F_ = nullptr, *G0_ = nullptr, *G1_ = nullptr;  // half-spectra (up to 2/4/2 contiguous spectra when batch_on_)
    GpuFftHandle plan_f_ = kNullFftHandle, plan_b_ = kNullFftHandle;
    GpuFftHandle plan_f2_ = kNullFftHandle, plan_b2_ = kNullFftHandle;
    GpuFftHandle plan_f4_ = kNullFftHandle;
    bool batch_on_ = false;
    bool plans_ = false;
    size_t bytes_ = 0;
};

}  // namespace loup
