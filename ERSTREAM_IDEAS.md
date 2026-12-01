# Ideas from ERStream in LoupMD

Design note for three features taken from ERStream: Yu, Chen and Zhong, "Scaling charge-aware machine learning
molecular dynamics through memory-bounded GPU streaming", arXiv:2611.37665v1 (27 November 2026). Each item gets a
short design here, approved by the owner before it is built; the results go to `OPTIMISATION_LEDGER.md` and
`STATUS_AND_PROFILE.md`.

| item | paper | state |
| --- | --- | --- |
| 1. Smooth-PME reciprocal space for MACE-POLAR-1 | Methods, "Electrostatic barrier partition", Eq. 5-6 (p. 13); Fig. 1b | built (`5a1b8ff`), gated S / M / L; `auto` default since 30 Nov (owner's request) |
| 2. Electrostatic barrier with tile rematerialisation | Sec. II.A, Algorithm 1, Eq. 1-3, Fig. 1 (pp. 2-4); conditions p. 12 | built 30 Nov - 1 Dec (design A; hidden fold in the tiles instead of choice 2a, see below) |
| 3. Pair-response tensor / Born effective charges | Methods, Eq. 7 and 10, "Local Jacobian contractions" (pp. 13-14) | designed 1 Dec, waiting for approval |

## Prior art: ERStream

What LoupMD takes from the paper, item by item, and what is not the paper's. This section is kept exact: every source
comment of the form `After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), <section>: <what>` points to a row here.

**Item 2 (tiled POLAR at an electrostatic barrier).**
- Taken: splitting the force call at a barrier between local, tiled work and one global long-range stage, with the
  local work's activations rematerialised in a reverse sweep that takes the global stage's adjoint as its cotangent
  (Sec. II.A, Algorithm 1, Eq. 1-3, Fig. 1, pp. 2-4).
- Not from the paper: the tiled engine itself (tile plans, kept lists, sweeps per layer, the memory plan; LoupMD's
  S5 stage, November 2026), which predates the paper; the whole-system head is LoupMD's `PolarLR::record` unchanged.
- Differs: what crosses the barrier is every layer's output h_t and its gradient (MACE-POLAR-1's SCF, Fukui
  equilibration and electron energy read them), not the paper's raw charge and its adjoint (16 bytes per atom); the
  paper's conditions (p. 12) exclude such models, and the barrier sits after the whole backbone instead.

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

**MD timing, mesh against direct (30 November, 5060 Ti only; A B B A, fresh plan directories; queue pids 73407,
74054, 74987, 75906).** POLAR-1-M, b/a = mesh / direct per step: NaCl216 1.600, NbCl5 1.243, NaCl 4,096 atoms 1.115,
NaCl 13,824 atoms 0.933.

**A100 (Colab, A100-SXM4-40GB, 30 November; same script, both orders; results kept in WSL
`~/loup_dc/erstream_a100/results/out/ers/results.txt`).** b/a = mesh / direct, A-B order / B-A order:

| Model | Cell | Atoms | b/a |
| --- | --- | --- | --- |
| POLAR-1-M | NaCl | 216 | 1.313 / 1.315 |
| POLAR-1-M | NbCl5 | 1,944 | 1.135 / 1.139 |
| POLAR-1-M | NaCl | 4,096 | 1.032 / 1.040 |
| POLAR-1-M | NaCl | 13,824 | 0.800 / 0.803 |
| POLAR-1-M | NaCl | 32,768 | 0.613 / 0.614 (direct 300.9 ms, mesh 184.5 ms per step) |
| POLAR-1-S | NaCl | 216 | 2.229 / 2.257 |
| POLAR-1-S | NaCl | 4,096 | 1.962 / 1.961 |
| POLAR-1-S | NaCl | 32,768 | 0.747 / 0.747 |

The mesh does not always win on the A100 either: the crossover lies between 4,096 and 13,824 atoms for POLAR-1-M and
between 4,096 and 32,768 for POLAR-1-S, and it moves with the model, the cell's density and the GPU.

**Auto (owner's request, 30 November: "maybe just add an automatic tune in the beginning that tests at the atom count
whether mesh is faster and turns it on if it is?").** `LOUP_POLAR_KSPACE=auto` is the default. A load builds the mesh
beside the direct sum (without cuFFT, the direct sum alone, with one note on stderr). The first uncaptured pass at a
new atom or k-vector count times one k-space features pass per path (a warm-up, then the best of three, with CUDA
events) and keeps the faster one; whole and tiled calls tune alike. `LOUP_DEBUG_POLAR_KSPACE=1` prints both times and
the pick. `direct` and `mesh` force a path, as before. The tune times the features pass only. Picks and MD timing (5060 Ti, POLAR-1-M,
A B B A both orders; queue pids 3305, 4335): NaCl216 picks direct, auto / direct 1.004 and 1.005; NaCl 13,824 picks
mesh (direct 4.83 ms, mesh 3.09 ms per features pass), auto / mesh 1.002 and 1.000. The tune costs nothing measurable.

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

## Item 2: tiled MACE-POLAR-1 at an electrostatic barrier (design for approval)

### What the paper does and where MACE-POLAR-1 departs

ERStream (Sec. II.A, Algorithm 1, Eq. 1-3, Fig. 1) splits a step at the electrostatic barrier. A forward sweep over
tiles writes each owned atom's site energy and raw charge and drops every activation. One global solve (Pi_Q, SPME,
P^T) returns the charge adjoint w = dE_LR/dq_raw. A reverse sweep rebuilds each tile and runs one VJP with the
cotangent (1, w). Only q_raw and w cross the barrier, 16 bytes per atom, so memory per atom is
m = m_graph + 8 kappa + 168 B (Eq. 2). The paper's conditions (p. 12) exclude models that equilibrate charges
self-consistently or feed long-range features back into the layers.

MACE-POLAR-1 does both, but only after its message-passing backbone. Everything in `PolarLR::record` (`src/polar.cu`)
works per atom or through global sums and the k-space, with no neighbour term: the sources, the mixer, the Fukui
equilibration, the two SCF steps' MLPs and readouts, the electron energy and the Coulomb energy. Its only inputs are the
backbone's layer outputs h_t[l] (t = 0 .. L - 1, l <= lmax), the species, the positions and the cell. Its outputs are
the energy, the k-space forces and virial, and dE/dh_t[l], which it adds into the layers' `dhout`. So the barrier
sits between the tiled backbone and a whole-system head. The SCF and Fukui stay inside the head, where they are
global anyway.

Per force call there is **one barrier crossing**, but what crosses is wider than the paper's:

| | POLAR-1-S | POLAR-1-M | POLAR-1-L |
| --- | --- | --- | --- |
| layers, channels, lmax of h_t | 1, 512, 0 | 2, 512, 1 | 3, 512, 2 |
| h_t[l] crossing forward (floats / atom) | 512 | 4,096 | 13,824 |
| h_t and dE/dh_t (kB / atom) | 4 | 33 | 111 |
| the paper's q_raw and w (B / atom) | 16 | 16 | 16 |

The head also keeps its own per-atom buffers (the SCF steps' features, mixer outputs, MLP activations: `PolarLR::
system_bytes`). I will count them exactly at the build; I estimate tens of kB per atom for M and L. Neither of these
depends on the neighbour count. The whole system's edge activations are what limit POLAR today, and those never
cross: they live in one tile at a time.

### Design A (recommended): store every layer's output, the head unchanged

1. **Sweeps.** For a long-range bundle the plain order becomes F_0 .. F_{L-1}, then the head, then B_{L-1} .. B_0. The
   last layer gets a forward sweep that scatters its output into a new whole-system x[L-1] (today `st->x` stops at
   L - 2), and a backward sweep that replays its forward, as the other layers' backward sweeps already do. That is the
   paper's rematerialisation: one more forward of the last layer per tile. A one-layer model (POLAR-1-S, refused by
   `can_tile` today) runs F_0, the head, B_0.
2. **Head.** `PolarLR::record` runs once on the whole system with h = x[t] and dh = dx[t] (zeroed first), the whole
   positions, the species and the cell. It adds the energy, the k-space forces and the virial into the tiled call's
   arrays.
3. **Seeds.** Each backward sweep B_t takes the locals' rows of dx[t] as its adjoint (`adjoint_in`). The head's dE/dh_t
   is in there, plus the gradient from layer t + 1. The readout seed is re-added by the replay, as today. The last
   layer's adjoint needs the same entry, which today's `SweepLast` does not have.
4. **k-space.** Tiled calls use item 1's mesh by default. The direct sum's N x K cost and its K-long buffers grow with
   the volume, which is exactly the regime of tiled cells. `LOUP_POLAR_KSPACE=direct` stays possible, for tests.
5. **Hidden fold.** The fold composes the mixer and source weights into later layers and drops `hout` (generic.cu
   `setup_lr_fold`). Tiles need each layer's own h_t. Choice 2 below.
6. **Not in this item:** the wavefront and host-state variants (`LOUP_TILE_WAVEFRONT`, `LOUP_TILE_HOST_STATE`), open
   domains (LAMMPS domain decomposition), and barostats. All stay refused for long-range bundles, with a message.
   The tiled MD loop (`loup_tiled_run`) and LAMMPS's `capacity tiled` come with the tiled call.
7. **Memory plan.** `plan_execution_impl` counts x/dx for all L layers when long range is present, plus the head's
   `system_bytes` and the mesh. A test holds the plan to the measured peak (`tests/gpu/test_memory_plan.py`, 6%).

**Expected reach on the 16 GB card:** POLAR-1-M at about 33 kB plus the head per atom, on the order of 2-3 x 10^5
atoms; POLAR-1-L at about 111 kB plus the head, on the order of 10^5. These are estimates, to be measured. A
whole POLAR-1-M system of 13,824 atoms ran on this card for item 1; the whole-system limit is measured at the build.

**Checks:**
- tiled against whole on cells that fit both ways (POLAR-1-S/M/L, forced small caps, so many tiles), on energy,
  forces and stress. The paper checks FP64 tiled against whole to 1e-14 eV/A; our backbone is FP32, so expect about
  1e-6 eV/A, and the bound comes from the measurement;
- the same with `LOUP_POLAR_FOLD` both ways;
- memory per atom against the plan and against the paper's floor (Eq. 2);
- timing of the largest tiled cell (5060 Ti only).

### Design B (not recommended): split the head at the barrier

Accumulate the mixer outputs and sources inside the forward sweeps, so that only fm[l] and h_{L-1} cross instead of
every h_t. Run the head's per-atom stages in chunks around the global Fukui and mesh stages. Contract the adjoints
inside the backward sweeps. This saves about one third for POLAR-1-L (fm plus h_{L-1}, against three layers) and
nothing for M (two layers, the same width). It rewrites the head into three pieces. It would be the way to go further
(the paper's 16 bytes per atom are out of reach while the electron energy reads h_{L-1}), not the first step.

### As built (30 November - 1 December 2026)

Design A, with one deviation on choice 2:

- **Sweeps.** For a long-range bundle the tiled call runs F_0 .. F_{L-1}, one whole-system head
  (`SweepHead`: `PolarLR::record` on all `n_atoms` rows with h = x[t], dh = dx[t]), then B_{L-1} .. B_0. Every layer
  hands its output to a whole-system array (`hand_`), including the last. POLAR-1-S (one layer) tiles too.
- **Hidden fold (deviation from 2a).** Instead of keeping unfolded weights beside the folded ones, the tiles run the
  folded math as the whole system does. A folded layer reads earlier layers' outputs (`x_extra` / `sc_extra`);
  `GenericModel::sweep_extras(t)` names them (POLAR-1-L: layer 2 reads layer 0's degree 2), the engine gathers their
  tile rows before F_t and B_t and scatters their gradients after B_t. No extra weights, and tiled and whole calls take
  the same path, so `LOUP_POLAR_HFOLD` keeps one meaning. Tests compare both with the fold on and off.
- **k-space.** The head tunes like a whole call (`LOUP_POLAR_KSPACE=auto`, item 1); `direct` and `mesh` force a path.
- **Refused for long-range bundles, with a message:** the wavefront, the host state (`LOUP_TILE_HOST_STATE`), open
  domains (LAMMPS domain decomposition).
- **Memory plan.** `plan_execution_impl` adds the head's whole-system buffers (PolarLR's per-atom rows and scratch,
  its k-space and mesh) to the global state, counts every layer's x / dx, and takes the probe's long-range bytes out of
  the tile workspace.
- **FP16 fall-back.** At large N the two-half FP16 GEMMs overflow (POLAR-1-S/M from about 13,824 NaCl atoms on the
  5060 Ti; the whole call drops them there too). The tiled call now does as the whole call: a
  non-finite result drops them and the call runs again, from a fresh workspace and tiled state. A first version that
  kept the tiled state gave finite, wrong results (POLAR-1-S 13,824 atoms: 0.97 eV/atom off; queue pid 9627); with the
  fresh state the retry matches the whole call (S: dE 1.2e-6 eV/atom, dF 3.7e-3 on |F| up to 140 eV/A; M: dE 6e-9,
  dF 1.1e-4 on |F| up to 1.7; queue pids 74344, 95927).

**Checks (5060 Ti only).** `tests/gpu/test_polar_tiled.py`, NaCl 4x4x4 sheared, 8 tiles of 100 receivers, against
the whole call on the same path: POLAR-1-S/M/L, direct and mesh, fold on and off: dE <= 1.5e-7 eV/atom, dF <= 4.7e-6
eV/A, dS <= 2.9e-8 eV/A^3 (queue pid 97932); a kept workspace with moved atoms; the refusals; the plan within 6% of the
kept call's peak (POLAR-1-M 8,000 atoms, 8 tiles: plan/peak 1.039).

POLAR-1-S's forces grow with the cell on randomly displaced NaCl (median |F| 0.15 eV/A at 512 atoms, 1.1 at 1,728,
19 at 13,824), on the whole and the tiled call and on both k-space paths alike. MACE itself (float64, CPU) gives the
same (1,728 atoms: |F|max 3.005 both, dF 3.3e-4), so it is the model's behaviour, not the engine's.

**Reach (5060 Ti, `.tmp_o/tiled_scale.py`, NaCl displaced 0.04 A, the plan's cap).** POLAR-1-M 32,768 atoms in 27
tiles of 4,096 (10.6 GB budget; another program held about 5 GB): kept call 0.515 s, plan / peak 1.040, 225 kB per
atom, the whole system 22.3 GB. With 13.8 GB free: POLAR-1-M 46,656 atoms in 27 tiles, kept call 0.709 s, plan / peak
1.036 (whole 31.7 GB); POLAR-1-S 110,592 atoms in 27 tiles of 12,288, 0.679 s, 1.055, 93 kB per atom (whole 33.8 GB).
POLAR-1-M at 110,592 atoms does not fit. On these cells POLAR-1-S's largest force reaches 4e4 eV/A and both
models' energy per atom drifts with the size, following the trend MACE itself shows on smaller cells (above); there is
no reference at these sizes. The head's whole-system buffers (about 140 kB per atom for POLAR-1-M), not the
layer state (33 kB), limit the tiled cell. Design B, or chunking the head's per-atom stages around its global
stages, is the way further.

### The student single-charge head (the brief's "clean target")

This is a charge-aware Loup-S / ILMLIP student with one learned charge per atom: training in `loupgym distill` /
`src/train` and inference, with Pi_Q, item 1's mesh, and the paper's barrier in its exact form (q_raw and w only).
It is a model change (a new head and its training, distillation against POLAR teachers, a new bundle field), not an
engine change, and is about as large as Design A. Choice 3 below.

### Choices for the owner

1. **Design A or B?** Recommended: A.
2. **The hidden fold under tiles.**
   - (a) Recommended: the handle keeps the unfolded weights beside the folded ones (a few MB to tens of MB of weights
     per POLAR handle); whole calls fold, tiled calls do not.
   - (b) Tiled calls need `LOUP_POLAR_HFOLD=0` at load and are refused otherwise.
   - (c) Long-range bundles never fold when the capacity is `auto` or `tiled`.
3. **The student charge head.**
   - (a) Recommended: in this PR after Design A, as item 2's second part, as the brief had it.
   - (b) A separate follow-up.
   - (c) Drop it.
   Item 3's clean target (Z* with local charges) is that student, so 3(b) or 3(c) also moves item 3 to POLAR alone,
   where Z* needs its own definition: POLAR's charges depend on the whole cell through the SCF, and it has atomic
   dipoles. I will put that to you with item 3's design.
4. **The k-space default in tiled calls.** Recommended: the mesh, with `direct` behind the switch.

## Item 3: Born effective charges for MACE-POLAR-1 (design for approval)

### What the paper does

ERStream (Methods, Eq. 7 and 10, "Local Jacobian contractions") writes the Born charge of atom i as the neutralised
charge plus a pair term of the *raw* charges' position derivatives, scaled by one calibration factor s:
Z*_i = s q_i I + (s / 2) sum_{j != i} (r_ij (x) dq_i^raw / dr_ij - r_ji (x) dq_j^raw / dr_ji). Because the raw
charges come from a local network, the pair term is local, needs no position operator, and its sum over atoms is
zero, so sum_i Z*_pair,i = Q I (the acoustic sum rule; the paper reports 1e-14 e in FP64). The row term is a strain
derivative of each raw charge (six forward-mode strain JVPs per tile, Eq. 10). s is fitted to DFPT Born charges on a
calibration set; the paper's charges are point charges with no atomic dipoles.

### Where MACE-POLAR-1 departs

MACE-POLAR-1's charges are not local: the Fukui equilibration and the two SCF steps couple every atom through the
k-space, and every atom also carries a dipole (the l = 1 charge components, both spins). The paper's pair term on the
backbone's raw sources alone would leave out the SCF's response, which is the physics the model was built for.

### Proposal

Z*_{i,ab} = d mu_a / d r_{i,b}, with mu = sum_j (q_j r_j + p_j) the cell's dipole from the model's final charges q_j
(both spins summed) and atomic dipoles p_j, everything differentiated (backbone, sources, Fukui, SCF). With the total
charge Q fixed by the Fukui step, sum_j dq_j / dr_i = 0, so this equals q_i I + sum_j (r_j - r_i) (x) dq_j / dr_i +
sum_j dp_j / dr_i, the same split as the paper's Eq. 7 (direct term plus response), and sum_i Z*_i = Q I follows
from translation invariance. In a periodic cell the r_j are the atoms' positions as given (no wrapping inside a call);
the result is independent of the choice where the charge response decays within the cell (ionic crystals), which the
tests check by comparing two wrappings.

Computation: three extra reverse passes per call, one per Cartesian component a, seeded with d mu_a / d(q_j, p_j) =
(r_j,a, e_a) at the head instead of dE = 1, through the head's backward and the layers' backward to the positions. No
new kernels beyond the seed and a pass that skips the energy's own seed; about 3x a force call's backward. No
calibration factor (MACE-POLAR-1's charges are trained as physical charges; a fitted s can come later).

Interface: off by default. `loup_born_charges(handle, positions, cell, out[N x 9], out_dipole[3])`, Python
`LoupEngine.born_charges(positions, cell)` -> (N, 3, 3) and the cell dipole. Not inside the MD loop.

Tests: (1) finite differences of mu (central, h = 1e-3 A, FP64 on the host from the engine's charges and dipoles)
against Z* on NaCl, NbCl5 and a NaNbO3 cell, POLAR-1-S/M/L; (2) the sum rule sum_i Z*_i = Q I; (3) two wrappings of
the same cell give the same Z*; (4) MACE's own torch autograd of the same mu on a small cell (float64, CPU) as the
reference.

### Choices for the owner

1. **Definition.** (a) Recommended: d mu / d r with the SCF's charges and dipoles, as above. (b) The paper's local
   pair form on the backbone's raw sources only: cheaper and strictly local, but it leaves out the SCF and the dipoles.
2. **Scope.** (a) Recommended: whole systems first, tiled calls (three more backward sweeps after the head) after.
   (b) Both at once.
3. **Calibration.** (a) Recommended: none now. (b) A fitted factor s against DFPT, as the paper does, which needs
   reference Born charges we do not have yet.
