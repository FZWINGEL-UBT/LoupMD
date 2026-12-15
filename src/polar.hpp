#pragma once
// MACE-POLAR-1's long-range part (python/export_polar.py): per-layer spin-charge sources, the layer feature mixer, the
// Fukui charge constraint, the self-consistent field update (k-space GTO electrostatic features of the charges, the
// one-body charge update), the local electron energy and the k-space Coulomb energy, forward and reverse. Fully
// periodic cells, neutral singlet systems in zero external field (the engine's inputs). As in PolarMACE, the k-space
// terms see the strained cell (MACE PR 1718, as FastMACE): theta = k . r is strain invariant, so they add the
// cell dependence of the GTO bases, of 1/k^2 and of the volume to the virial.
#include <vector>

#include "gpu_api.hpp"

#include "generic.hpp"

namespace loup {

class Bundle;

class PolarLR {
public:
    PolarLR();
    ~PolarLR();
    PolarLR(const PolarLR&) = delete;
    PolarLR& operator=(const PolarLR&) = delete;

    void load(const Bundle& b, int S, int n_layers, int max_lmax_x = -1);
    // k-vectors of `cell` (row-major lattice vectors); true if the cell changed (captured graphs are then stale).
    // Call outside stream capture.
    bool set_cell(const double* cell);
    void alloc_system(int N);
    void free_system();
    size_t system_bytes() const;  // device bytes of the system's buffers
    // h[t][l] / dh[t][l]: layer t's node features [N, 2l+1, C] and their gradient accumulators
    void record(cudaStream_t st, int N, const GemmFn& gemm,
                const std::function<void()>& fork, const std::function<void(int)>& lane,
                const std::function<void()>& join, const int* species, const double* pos64,
                const std::vector<std::vector<float*>>& h, const std::vector<std::vector<float*>>& dh, double* energy,
                double* forces, int compute_stress, double* virial,
                const GemmH2RowFn& gemm_h2_row = nullptr);
    // Hidden fold (GenericModel::setup_lr_fold): layer t's degree-l mixer weight and source block replaced by weights
    // the caller composed with the hidden chain (float32 device arrays [C, C] and [(2l + 1) C, 8]; the mixer array
    // stays the caller's). Source blocks certified exactly zero are skipped (with LOUP_POLAR_ZBLK). Call after load.
    void set_hidden_fold(int t, int l, const float* mix, const float* src_block);
    // Species-table constant biases from folding layer 0's l = 0 skip (T0 = emb W_sc_0) into fm[0] and qsrc
    // (float32 device arrays [S, C] and [S, 8], owned by caller; either may be null). Call after load.
    void set_hidden_fold_bias(const float* fm0_bias, const float* qsrc_bias);
    // the k-space path in use: the mesh (LOUP_POLAR_KSPACE=mesh, or auto's pick) or the direct sum
    bool mesh_on() const;
    int rows() const;  // the rows of the allocated system (0: none)
    // After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Sec. II.A: the whole-system head of the tiled call.
    // The memory plan's parts of system_bytes (ERSTREAM_IDEAS.md item 2): the per-row buffers per row, the k-space's
    // (the cell's: the direct sum's k-vectors or the mesh), and the widest per-row buffer in floats (the GEMM
    // timing's scratch in a first call)
    double row_bytes() const;
    size_t kspace_bytes() const;
    int widest_row_floats() const;
    // tiled-modes list 2 item 1: the SCF steps' and the electron energy's per-row work in chunks of `rows` rows (0:
    // the whole system at once; the next alloc_system); chunk(): the allocated system's chunk (0: none);
    // chunk_row_bytes(): the bytes of the per-chunk buffers per chunk row (the rest of row_bytes is per atom)
    void set_chunk(int rows);
    int chunk() const;
    double chunk_row_bytes() const;
    // the highest degree of the last layer's features that the electron energy reads (-1 without it)
    int le_lmax() const;
    // disable per-row two-half GEMMs on non-finite fallback (GenericModel::drop_w2t_half)
    void disable_h2_row();
    // After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 7 (ERSTREAM_IDEAS.md item 3): Born effective
    // charges. `seed` (device [N, 4], the record's rows, or nullptr): an extra adjoint of the final charges summed over
    // both spins (monopole, then the l = 1 components in e3nn's (y, z, x) order), added to the Coulomb energy's in the
    // next record calls, so that the backward pass differentiates E + seed . qt. qt(): those charges [N, 4] after a
    // record.
    void set_charge_seed(const float* seed);
    const float* qt() const;

    // Inhomogeneous external electrostatic potential & field coupling (Batatia et al. 2026, arXiv:2602.19411).
    // Engine atom order: phi [N, 2] (V), grad [N, 2, 3] (V/A), optional hess [N, 2, 6] (V/A^2, symmetric xx..zz).
    // Returns true if the graph topology changed (active/hessian toggled or device buffers allocated).
    bool set_external_field(cudaStream_t st, int N, const double* phi, const double* grad, const double* hess);
    bool clear_external_field();
    const double* ext_dphi() const;
    const double* ext_dgrad() const;

private:
    struct Impl;
    Impl* p_;
};

// Forwarding helpers on GenericModel's PolarLR (implemented in generic.cu, leaving generic.hpp unchanged).
bool lr_set_external_field(GenericModel* m, cudaStream_t st, int N, const double* phi, const double* grad,
                           const double* hess);
bool lr_clear_external_field(GenericModel* m);
const double* lr_ext_dphi(const GenericModel* m);
const double* lr_ext_dgrad(const GenericModel* m);

}  // namespace loup
