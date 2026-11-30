# Ideas from ERStream in LoupMD

Design note for three features taken from ERStream: Yu, Chen and Zhong, "Scaling charge-aware machine learning
molecular dynamics through memory-bounded GPU streaming", arXiv:2611.37665v1 (27 November 2026). Each item gets a
short design here, approved by the owner before it is built; the results go to `OPTIMISATION_LEDGER.md` and
`STATUS_AND_PROFILE.md`.

| item | paper | state |
| --- | --- | --- |
| 1. Smooth-PME reciprocal space for MACE-POLAR-1 | Methods, "Electrostatic barrier partition", Eq. 5-6 (p. 13); Fig. 1b | approved 30 Nov (1a 2a 3a), building |
| 2. Electrostatic barrier with tile rematerialisation | Sec. II.A, Algorithm 1, Eq. 1-3, Fig. 1 (pp. 2-4); conditions p. 12 | not designed yet (after item 1) |
| 3. Pair-response tensor / Born effective charges | Methods, Eq. 7 and 10, "Local Jacobian contractions" (pp. 13-14) | not designed yet (after item 2) |

## Prior art: ERStream

What LoupMD takes from the paper, item by item, and what is not the paper's. This section is kept exact: every source
comment of the form `After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), <section>: <what>` points to a row here.

**Item 1 (SPME for learned charges).**
- Taken: the decision to evaluate the long-range energy of *learned* charges with smooth particle-mesh Ewald on a
  cuFFT mesh held in FP64, as one global stage per force call (Methods, Eq. 5-6 and the text after them, p. 13;
  Fig. 1b, "FP64 electrostatics, cuFFT (periodic)"); storing the reciprocal grid as the R2C half-spectrum in one shared
  FFT workspace (Methods, "Linear memory floor", p. 14).
- Not from the paper: SPME itself (Essmann et al., J. Chem. Phys. 103, 8577 (1995)); LoupMD's mesh machinery
  (`src/dispersion/d3_mesh.cuh`, S6-D06, 16 November 2026), which predates the paper and is reused here; the grid
  settings symmetrix 0.3.0 validated for MACE-POLAR-1 (grid spacing <= 0.7 A, B-spline order 8, `wcwitt/symmetrix`
  `53933df`), which are the starting point of the grid search.
- Differs: ERStream's charges are point charges with a Gaussian-screened Coulomb kernel and an Ewald split parameter
  alpha, neutralised by the projection Pi_Q (Eq. 5). MACE-POLAR-1's k-space term is the whole long-range term (no
  real-space part), over Gaussian-smeared monopoles *and dipoles* in two spin channels, with a hard cutoff at
  `kcut` = 1.85/A, and its potential is read back at the atoms through eight Gaussian-type projections (two widths,
  l = 0 and l = 1) that feed a two-step SCF. Charge neutrality is the model's own Fukui equilibration, not Pi_Q. So
  the mesh carries dipole stencils, four feature fields per SCF step, and a mask at `kcut` that keeps exactly the
  direct sum's k-vectors (the mesh then only approximates the structure factors, never changes the model).

## Item 1: smooth-PME reciprocal space for MACE-POLAR-1 (design for approval)

### What the direct sum does today (`src/polar.cu`)

Per force call (n_rec = 2 SCF steps), over the K k-vectors of the half space with |k| <= `kcut` (`set_cell`):

- **features(q)**, once per SCF step: structure factors of the 8 charge components (2 spins x (monopole, 3 dipole
  components)), `sf_kernel`; per k the density rho_ch = alpha sum_m Bd_m(k) S_m(k), V = kappa rho with
  kappa = FC / k^2 (`feat_coef_kernel`); per atom the 16 features f[a][ch][j] = sum_k Re(...) (`feat_pass_kernel`),
  j = (sigma in {sigma_f0, sigma_f1}) x (l = 0, the three l = 1 components).
- **energy**: E = e_scale sum_k w kappa |rho_total|^2 (`energy_kernel`).
- **backward**: the same three steps in reverse per SCF step (`bwd_coef_kernel`, `grad_pass_kernel`), plus the virial
  per k (`lr_virial_kernel`).

Cost N x K, and K grows with the volume (about 1.2 N on NaCl's density), so O(N^2). Where it stands now: POLAR-1-M
NbCl5 spends about 1 ms of its 25 ms step in the k-space kernels (status, `sf_kernel_tiled` and `LOUP_POLAR_KSPLIT`
rows); the share passes half the step near 2-5 x 10^4 atoms (estimate from N x K, to be measured).

### The mesh path

Every k-space quantity above is a Gaussian-filtered potential of the smeared multipoles. In real space that is:

1. **Spread** per spin channel one mesh: the monopole with the B-spline weights W, the dipole with their gradient
   (the density basis's l = 1 part is -i k_m times the l = 0 radial Gaussian, so it is the dipole stencil
   p . grad W). One R2C FFT per channel.
2. **k-space multiply** on the half-spectrum, in FP64: rho = alpha e_d(k) R(k) / B(m) and V = kappa rho, then for each
   feature width sigma_s the field Phi_s = beta w e_s(k) V(k), with the Euler-spline moduli B(m) as in the D3 mesh.
   Mesh points with |k| > `kcut` are set to zero, and the k = 0 point and the self-conjugate planes get the direct
   sum's weights, so the k-set is the direct sum's.
3. **Gather** one C2R transform per (spin, sigma) = 4 fields; per atom the l = 0 feature is the field at the atom
   through W and the three l = 1 features its gradient through grad W (constants c0_s, c1_s from the bases).

Energy: the total charge's mesh, E from the same half-spectrum sum (no extra pass). Backward: the transposes, i.e.
the 16 feature gradients spread with (W, grad W) per (spin, sigma) into 4 meshes, the adjoint multiply back to one
adjoint field per spin, gathered into dq (W for monopoles, grad W for dipoles); forces from the position derivatives
of every spread and gather (grad W, and the Hessian of W where a dipole stencil moves). The forward fields the
backward needs are recomputed from the step's charges (one spread and FFT) rather than stored, so the persistent
mesh memory stays at a few meshes whatever n_rec is. FFTs per force call: about 38 (forward 12, energy 2, backward
24), on meshes reused from one shared workspace.

Stress: the radial part (kappa, the Gaussians, the volume factors) per mesh point as `lr_virial_kernel` does per k, plus
the real-space correction for the vector parts (the explicit k in the dipole and l = 1 bases), which moves to
sum_a p_a (x) E_a-type terms gathered at the atoms. Checked against the strain-autograd reference of the gate.

Reused from the D3 mesh, moved into a shared header (`src/pme_common.cuh`) that both include: the cuFFT loader
(`dlopen`, D79: no cuFFT, no mesh, everything else runs), `bspline<P>`, the moduli, `pme_good_size`, the spread /
gather skeleton. New: dipole stencils, the Hessian for the dipole forces, the POLAR k-space kernels. Graph capture as
the D3 mesh (cuFFT execs are captured).

### Switches (A/B and reference)

- `LOUP_POLAR_KSPACE=direct|mesh` (read at load and at `set_cell`): `direct` is today's path, kept as the reference.
- `LOUP_POLAR_MESH_SPACING=<A>` and `LOUP_POLAR_PME_ORDER=4|6|8|10`; mesh dimensions
  K_a = good_size(max(ceil(|a_a| / h), 2 n_max,a + 2, 2 order)).
- The memory plan (`system_bytes`) counts the meshes.

### Accuracy and the grid

The mesh error is the B-spline aliasing of the k-vectors inside `kcut`. With order 8 at symmetrix's 0.7 A, the largest
|k| sits at 0.21 of the mesh's sampling frequency, and the first alias's relative amplitude is about
(0.21 / 0.79)^8 = 2e-5: possibly above the float32 yardstick of the 3x gate. At 0.5 A it is about 1e-6, at 0.4 A
2e-7 (estimates; the D3 mesh needed 0.8 A at order 8 for 1e-5 eV/A). Plan: measure mesh against direct (energy,
forces, stress) at 0.7 / 0.5 / 0.4 A, order 8, and take the coarsest grid that passes the 3x gate on POLAR-1-S/M/L
crystals (L with `--ref-device cpu`) with `LOUP_POLAR_FOLD` both ways. Spline weights in float from the fixed-point
fractional coordinates, sums and FFTs in FP64 (the D3 mesh's split); full FP64 weights only if the gate needs them.

### Measurements

Gate: `tools/dev/test_gate.py` POLAR-1-S/M/L `--set crystals`, mesh, `LOUP_POLAR_FOLD=0` and `1`; mesh against direct
on energies, forces and stress (strain-autograd reference). Timing: NaCl216, NbCl5 and a large cell (NaCl, about
1.4 x 10^4 atoms, or the largest POLAR-1-M whole system that fits on the 16 GB card), A B B A in both orders, fresh
plan directories; "5060 Ti only" unless the workstations run it. Expected: slower or a tie on NaCl216 and NbCl5
(the mesh's fixed cost of ~38 FFTs against about 1 ms of direct sum), faster from some 10^4 atoms on.

**Mesh against direct sum (30 November, 5060 Ti; `.tmp_o/cmp_mesh.py`, one engine per side, order 8; queue jobs pid
58246, 63003, 65471).** The gate's six crystals, largest differences per model at 0.7 A:

| Model | dE (meV/atom) | dF (eV/A) | dS (eV/A^3) | outlier |
| --- | --- | --- | --- | --- |
| POLAR-1-S | 2.9e-5 (2.3e-3 on NaNbO3_c1) | 6.6e-6 (1.3e-3 on NaNbO3_c1) | 1.2e-8 | NaNbO3_c0: 1.55 meV/atom, 5.2 eV/A |
| POLAR-1-M | 4.6e-4 | 1.5e-4 | 3.6e-7 | none |
| POLAR-1-L | 3.5e-5 | 9.1e-5 | 1.3e-8 | NaNbO3_c0: 2.3e-3 meV/atom, 2.2e-3 eV/A |

On NaCl and NbCl5 the two paths agree to the float32 rounding of the direct sum's phases (forces 4e-7 to 7e-6 eV/A).
At 0.5 A the differences are the same or larger (POLAR-1-L NaNbO3_c0: 3.0e-3 eV/A), so they are not the mesh's
interpolation error, which the FP64 numpy reference puts at 1e-8 relative at 0.7 A: they are the models' own
amplification of rounding on NaNbO3. POLAR-1-S's NaNbO3_c0 is the configuration the gate leaves out (`UNSTABLE`: MACE's
float32 against float64 diverges there too). 0.4 A was not needed.

### Owner's decisions (30 November 2026)

"1 a 2a 3 a": the grid is the coarsest of 0.7 / 0.5 / 0.4 A at order 8 that passes the 3x gate; `direct` stays the
default, `mesh` opt-in, an `auto` crossover only after timing and a second approval; float spline weights with FP64
sums and FFTs. On scope (choice 4) the owner asked: "the whole point of this is to enable tiled mode for polar no?"
Answer: the mesh is what makes a tiled POLAR worth having (the direct sum's N x K cost and its K-long buffers would
dominate exactly the cells the tiled mode is for), but the mesh alone does not tile anything: the engine refuses
long-range bundles in tiled calls (`src/engine.cu`, `can_tile` and `sweeps_possible`). Tiling POLAR is the barrier
of item 2, and POLAR fits it in a wider form than the paper's (see item 2's preliminary note below). Item 1 is built
for whole systems first, with the mesh's interface written for the tiled caller: positions, charges and per-atom
feature gradients in, per-atom features, dq and forces out, nothing that needs a tile's activations.

### Trade-offs and choices for the owner (as asked)

1. **Grid default.** (a) Gate-driven: the coarsest of 0.7 / 0.5 / 0.4 A at order 8 that passes the 3x gate
   (recommended; may cost 3-8x the mesh points of 0.7 A). (b) symmetrix's 0.7 A at order 8 as the default, accepting a
   gate miss on forces if it happens and recording it.
2. **Default path.** (a) `direct` stays the default; `mesh` is opt-in until the crossover is measured, then `auto`
   (mesh above a measured atom count, direct below) after a second approval (recommended). (b) `auto` from the start
   with an estimated crossover.
3. **Precision.** (a) float spline weights, FP64 mesh sums and FFTs, as the D3 mesh (recommended; the 5060 Ti runs
   FP64 at 1/64 rate). (b) everything FP64, as the paper.
4. **Scope.** Whole systems only. MACE-POLAR-1 has no tiled mode today, and item 2 is where tiles meet the mesh.

## Item 2, preliminary: where MACE-POLAR-1 meets the barrier (not yet a design)

The paper's conditions (p. 12) exclude models that equilibrate charges self-consistently or feed long-range features
back into the layers. MACE-POLAR-1 does both, but only *after* its message-passing backbone: everything in
`PolarLR::record` (sources, mixer, Fukui equilibration, the two SCF steps' MLPs and readouts, the electron energy,
the k-space) acts per atom or through global sums and the k-space, with no neighbour term. The backbone's layer
outputs h_t (t = 0 .. L - 1) are its only input. So the barrier can sit between the tiled backbone and a
whole-system head:

- forward sweeps (the existing tiled sweeps) write h_t of the owned atoms and drop the edge activations;
- the head runs once over all atoms (per-atom arrays, the mesh of item 1, Fukui sums): energy and dE/dh_t;
- backward sweeps rebuild each tile and run its VJP with the cotangent dE/dh_t.

What crosses is not the paper's 8 bytes per atom but h_t and dE/dh_t, (lmax + 1)^2 C floats per layer and atom, plus
the head's own per-atom state; on the order of 10-50 kB per atom for POLAR-1-S/M/L (to be counted exactly in the
design). That is still O(N) and free of the edge activations that limit whole systems. This replaces the brief's
"do not force it" with a concrete shape, to be designed and approved as item 2's first target, before the
single-charge Loup-S / ILMLIP student head.
