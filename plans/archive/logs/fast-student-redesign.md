# A student under 1 ns per atom-step: redesign plan (Loup-T)

Written 30 November 2026 in the `fast-tiers` worktree, after the measurements of `plans/fast-tiers.md`. Nothing here
is built. Figures marked **measured** come from `plans/fast-tiers.md` (Colab A100-SXM4-40GB, 30 Nov) or the ledger;
everything else is an estimate and says so. The owner's request: "plan a redesign to make the student as fast as
possible (whilst trying to be as accurate as possible), ideally under 1 ns/atom-step".

Working name **Loup-T** (tensor-core student), to keep it apart from Loup-S (`LOUP_S_DESIGN.md`, a MACE-algebra
per-system student owned by another session) and from FastLR-SK (`arch=ilmlip`, the deployed fast50 students).

## 1. Where we start (measured)

| | water_zG (W0) | sto_final (S0d) | W1c (one layer, smallest) |
| --- | ---: | ---: | ---: |
| step, A100, ~320K atoms, dt 1e-4 (ns/atom-step) | 25.78 | 22.47 | 9.22 |
| step, H200, same setting | 12.3-13.8 | 12.3-13.8 | not measured (~4.6-5 est.) |
| valid force RMSE (meV/A) | 22.9 | 9.9 | 45.4 |

What the A100 census (`fast-tiers.md`, "Where a step's time goes") says:

1. **The model is 77-93% of the step**; the rest is the per-step edge compaction (6-15%), list rebuilds at the MD
   time step (4-14%), integrator and guards (1-2%). No launch gaps at 320K atoms.
2. **Edge kernels are 52-60% of the step and cost edges x (lmax + 1)^2 x n_base, not channels.** The sum-swap and
   precontract kernels accumulate each edge into a basis tensor `G[lm][species][k]` and contract with the channel
   weights once per atom. W1c (8,8,8 channels, r 4.0) pays 0.88x of W0's L1 edge time (16,16,16, r 4.2): the ratio of
   edges. The precontract is bound by shared-memory and L1 wavefronts, not FMAs (`ilmlip-a100-h100-kernels.md` s16).
3. **The long-range block is the most expensive part**: water's polarisation edge kernels 9.1 of 26 ns, heads and
   field MLP 3.3 more. Dropping the field costs +19% force error on water but 2.2x on SrTiO3 (WP, SP); one shared
   cutoff of 4.6 A costs +19% on water and keeps close-test at the baseline (WS: 27.3 valid, 79.5 close).
4. **One layer is not enough for oxides**: one-layer SrTiO3 students lose 3-9x in force error; on water 55-100%.
5. **Channels are cheap and dense maps already run on tensor cores** (two-half FP16 readout/node GEMMs, `mma.sync`
   polarisation MLP: ~15% of the model). What is not on tensor cores is the edge work.
6. **A100 to H200 scales with SM count x clock** (1.9-2.1x measured on fast50; SM x clock 1.72x, bandwidth 3.1x):
   these kernels are issue- and latency-bound. The A100 drew 85-96 W of 400 W in the speed runs.
7. Impulse MTS does not pay; the time step does (water_zG holds energy at 1.0 fs, sto_final at 2-3 fs).

## 2. What "under 1 ns" means, and the budget

- **Convention**: ns per atom-step of sustained NVE at dt 1e-4 fs (no list rebuilds) at ~320K atoms on an H200, the
  setting of the fast50 figures. The MD time step's figure (rebuilds included) is reported beside it.
- **Venue**: development and every gate on the Colab A100; H200 = A100 / 1.9 (measured ratio, an estimate for a new
  kernel mix). 1 ns on the H200 is about **1.9 ns on the A100**. The H200 confirmation needs the owner's go (Modal).
- **Budget** (estimates; today's figures measured on the A100):

| Part | today W0 (A100) | today W1c (A100) | target A100 | target H200 |
| --- | ---: | ---: | ---: | ---: |
| layer-1 edges, forward + backward | 5.90 | 5.28 | 0.6 | 0.32 |
| layer-1 per-atom maps (contraction, invariants, MLP, readout) | 4.44 | 2.47 | 0.35 | 0.18 |
| layer-2 edges (today: LR-SK edges, heads, field MLP) | 12.39 | - | 0.45 | 0.24 |
| layer-2 per-atom maps | (in the row above) | - | 0.15 | 0.08 |
| edge selection (today: per-step compaction) | 3.04 | 1.37 | 0.15 | 0.08 |
| integrator, guards, ZBL | 0.23 | 0.22 | 0.2 | 0.1 |
| **step at dt 1e-4** | **25.96** | **9.34** | **1.9** | **1.0** |
| list rebuild per step, water at 0.5 fs (every ~12 steps) | 3.52 | 1.50 | 0.3 | 0.16 |

The targets ask for about 9x less edge time than W1c at a similar edge count and 4x less non-model time. Section 9's
first count puts a two-interaction layer 1 at ~1.8 ns on the A100, about twice its rows here. Section 6
says where each factor is meant to come from, and phase 0 checks the arithmetic before anything is built.

## 3. Design principles

1. **One cutoff, one edge set, geometry once per pass.** Both interactions use the same neighbours (FACTO's "shared
   geometry", WS's measured cost). No per-edge tensor is stored; each kernel recomputes r, Y_lm and the radial basis
   in registers (cheaper than the memory traffic, section 6.1).
2. **Edge work is basis accumulation on tensor cores.** Per atom, `G = Y^T Phi` (spherical harmonics of the edges
   times their radial basis in the sender-species block) is a small matrix product with K = the atom's edges. It maps
   to `mma.sync` with the edges on K; the backward's two edge products (`u_e = dG Phi_e`, `w_e = Y_e^T dG`) map to
   MMAs with the edges on M. Nothing on an edge is per channel.
3. **Capacity in per-atom dense maps on tensor cores**, cheaper than on edges but not free (today's width-64 readout
   GEMMs are 1.7 ns on the A100, so the MLP stays near 64-32-1): wide channel contraction (C = 32-64),
   invariants by projected per-channel dot products (MACE's nu2 / FACTO's tensor-to-scalar feedback), MLP readout.
4. **A cheap second interaction on the same edges, with scalar senders**, receiver-owned (each atom gathers; no
   atomics), its form chosen by accuracy (section 4.2).
5. **FP32-level forces.** Tensor-core arithmetic only in split forms that pass the 3x float32-vs-float64 gate
   (`AGENTS.md` section 3): FP16 two-half (as `hgemm2`), BF16x3 (FACTO, Appendix Note 2) or 3xTF32; BF16x9 only
   where a Blackwell card makes it cheap. Single-pass FP16 failed the gate on FP32-trained students (1-4 meV/A largest
   error, `LOUP_S_DESIGN.md` 732), so it is not planned.
6. **Lean infrastructure**: no separate compaction pass, a cheaper list rebuild, few launches per step. These help
   today's fast50 students as well (6.6 of water_zG's 30 ns at 0.5 fs).

## 4. Architecture

### 4.1 Layer 1 (density, as today's L1 but on tensor cores and wider after the edges)

```
G_i[lm, (s, n)] = sum over j in N(i), z_j = s of  phi_n(r_ij) Y_lm(r_ij)        lmax 2 (9) or 3 (16); n_base 8; MMA, K = edges
A_i[l][m, c]    = sum over (s, n) of  G_i[lm, (s, n)] C1_l[z_i][(s, n), c]         C = 32-64; per-atom MMA
d_i[l][c]       = sum over m of  (A_i[l] U_l)[m, c] (A_i[l] V_l)[m, c]             nu2, projected (FACTO eq. 6)
t_i             = nu3 paths of A_i (today's canonical table), optional, screened
h_i             = MLP_z([A_i[0], d_i, t_i])                                        width 64; per-atom MMA
```

### 4.2 Layer 2 (the second interaction; three forms screened)

- **B2-S, scalar messages**: `x_j = U h_j` (C_msg 8-16), `m_i[k] = sum_j xi_k(r_ij) x_j[k]` with
  `xi = Phi(r) W_xi` (FACTO's precomputed radial filter); `E2_i = MLP([h_i, m_i])`. Per edge: C_msg FMAs and a
  radial filter, gather of C_msg BF16 values.
- **B2-E, equivariant aggregation of scalar senders** (Loup-S's layer 1, `LOUP_S_DESIGN.md` 5.1, which held sto at
  9.2-9.7 meV/A at 5 A): `M_i[(n, lm), k] = sum_j phi_n(r_ij) Y_lm(r_ij) x_j[k]` as one MMA with K = edges
  (M = 72 at n_base 8 and lmax 2, N = C_msg), then a per-atom contraction and nu2 invariants into the MLP.
- **B2-Q, today's LR-SK physics on the shared edges**: charges and dipoles from layer 1, the learned pair energy
  e_ij(q, p, r), the polarisation field for oxides. Kept as the accuracy fallback (SrTiO3 needs the field: SP).

### 4.3 Energy, forces, stress

`E = sum_i sw_i (e0[z_i] + E1_i + E2_i) + E_ZBL` as today; forces and the virial by the exact reverse pass in the
engine (as today). The layer-2 sender gradient `dx_j = sum over i in N(j) of xi(r_ji) dm_i` is gathered by j (the list
is full and the cutoff symmetric), so the backward needs no atomics either.

## 5. Training

- **There is no trainer for a new architecture.** The CUDA trainer (`src/train/lrsk/`, ~7,000 lines) hand-codes
  FastLR-SK's forward, force backward and the loss's second-order backward; no pure-PyTorch trainer runs in the repo
  (`tools/dev/lrsk_experiments/p2_lrsk_v5_cuda.py` imports files that are not in it).
- **Owner, 30 Nov: no PyTorch; the trainer is native CUDA C++ from the start** ("the 16 channel mace models trained
  within 2 minutes", `src/train/strain/`). So phase 1 builds `src/train/loupt/`: the model of section 4 in hand-written
  kernels, every variant of section 7.1 behind run-time switches, float64 and float32 builds of the same source.
- **Gradient of a force loss without autograd** (reverse over forward). With per-frame loss
  `l = l_E(E) + l_F(F) + l_S(S)` and `F = -dE/dx`, the parameter gradient is
  `dl/dtheta = l_E' dE/dtheta - d/dtheta [ sum_a v_a . dE/dx_a ]` with `v = dl_F/dF` (+ the strain tangent for the
  stress term). The bracket is a directional derivative `J(theta) = <dE/dx, v>`, i.e. a forward-mode (tangent) pass
  of the force pass along `v`. One iteration: forward + force reverse (as the engine), `v` from the loss, the tangent
  forward along `v` (each dense op as stacked `[x; xdot]` GEMMs, each activation `xdot' = s'(x) xdot`), then one
  reverse over the forward-and-tangent graph for `d(l_E E - J)/dtheta`. Activation reverse:
  `xbar = s'(x) ybar + s''(x) xdot ydotbar`, `xdotbar = s'(x) ydotbar`; weights `Wbar = ybar x^T + ydotbar xdot^T`.
  Layer 1's `G` depends only on the geometry and is cached per frame (it has no parameters), as are `Y` and `phi`.
- **Checks before any training**: finite differences of `E`, `F`, `S` and of `dl/dtheta` in the float64 build
  (relative error <= 1e-7), float32 against float64 on the same weights, and an engine bundle evaluated by the
  trainer's forward (exporter check, as `check_split.py`).
- **Recipe** of the deployed students (water_zG: stress weight 30, molecular COM / torque terms, contact regime weight
  0.03, E0 per species, cosine schedule, Adam with weight decay; sto_final: stress 40, 300 epochs). Target speed:
  a 1,200-epoch water run in a few minutes on the A100 (540 frames of 192-648 atoms; estimate 30-60 s of GPU work if
  each frame's iteration stays near 4x the engine's force pass), so the full screen fits in hours, not days.
- The same trainer later trains production tiers (no separate phase 5 trainer).
- **Data**: the frames of `fast-tiers.md` (water `train_aug` 540 / valid 30 / test 60 / close 48, MACE-OFF24-medium;
  sto 366 / 30 / 60, MH-1 `omat_pbe`). A smaller model may gain more from more teacher frames than from width: one
  screen arm doubles the water training set with teacher-labelled frames of student MD (the active-learning loop of
  `LOUP_ACTIVE_LEARNING_PLAN.md` can supply them).

## 6. Engine work

### 6.1 Kernels (one new model class beside `IlmlipModel`)

- **Fused layer-1 forward** (one kernel): a warp per atom (edges on lanes), r / Y / phi in registers, split to
  FP16 / BF16 hi + lo, `G` by MMA in accumulators, `A = G C1` by MMA, invariants and the MLP by MMA, writes `h_i`
  (or `x_i`, C_msg BF16) and `E1_i`. Nothing per edge goes to memory; per atom it writes ~100 B.
- **Layer-2 kernel**: gathers `x_j` of its edges (C_msg x 2 B each, L2-resident when atoms are spatially sorted),
  `m_i` (B2-S) or `M_i` (B2-E) by MMA, readout, and the output gradient `dm_i`.
- **Backward**: layer 2's edges (`dx_j` gathered by j, radial-filter derivative per edge), then a fused layer-1
  backward that recomputes `G` and `A` from the edges (recompute, as flash attention does, rather than store), runs
  the MLP / invariant backward per atom by MMA, `dG = dA C1^T`, and the edge products `u_e`, `w_e` by MMA, then the
  per-edge force and virial in registers.
- **Edge selection without a compaction pass**: the edge kernels read the Verlet list (`ref_vec_snd`, `delta_f32`,
  `neighbors.cu` 860) and test r < r_c themselves; no kernel reads it so today. A list built at r_c + skin has
  (1 + skin / r_c)^3 entries per edge kept: 1.43x at skin 0.5 and r_c 4.0. The test is a few instructions per entry.
- **Launches per step**: about 5 (two forward, two backward, integrator), against 12-18 today.

### 6.2 Neighbour list

- Today one rebuild costs ~1.8 model steps for water_zG (42 ns per atom on the A100 at a 6.7 A list) and ~18 ns
  per atom for W1c's 4.9 A list (`fast-tiers.md`; about 0.35 ns per list entry on the A100).
- Target: <= 4 ns per atom per rebuild on the A100 (estimate: a single fill pass with a fixed capacity instead of
  count + fill, cells of r_list / 2 so the scanned volume is 3.7x the sphere instead of 6.4x, and the sorted
  gather kept). Checked on fast50 first, where it pays at once.
- Skin: chosen by measurement for the shorter list (0.5-0.9 A); the trade is fewer rebuilds against more entries
  scanned per step.

### 6.3 Precision

Every tensor-core product in a split form, gated with the 3x rule on float64 references, and with the mean signed
error check of `tc-accumulation-bias` (tensor-core FP32 accumulation truncates). Bounded operands (Y_lm, phi_n in
[-1, 1]) are the easy case; the activations of the MLP and the channel contraction are where single-pass forms
failed before. BF16 needs no range scaling (FP32's exponent), FP16 two-half has 22 bits against BF16x3's ~16: both
are tried on the same kernels, and the cheaper one that passes is kept.

## 7. Phases and gates

| Phase | What | Venue, time (estimate) | Gate to go on |
| --- | --- | --- | --- |
| 0 | FLOP, byte and instruction census per candidate shape; compile the fused layer-1 forward / backward prototypes offline for `sm_80` / `sm_90` (registers, spills, instructions per edge; rule `offline-kernel-census-first`) | no GPU, 2-3 days | layer-1 edges, forward + backward, <= ~90 SM-cycles per atom on the A100 by count (0.6 ns; the A100 gives 152 SM-cycles per atom-ns), else re-budget before phase 2 |
| 1 | native CUDA Loup-T trainer (section 5); accuracy screen of every variant (section 7.1) | local correctness (`local_gpu.py`), Colab A100 for the screen | a water form within +50% of W0 (valid F <= 34) and a sto form within +50% of S0 (<= 15), both stable in the MD blocks (owner, 30 Nov) |
| 2 | standalone CUDA bench of the chosen shape's kernels on a dumped 320K-atom list and weights; FP16 two-half against BF16x3 | Colab A100, ~1 week | model part <= 1.5 ns per atom-step on the A100 (<= 0.8 H200 est.) |
| 3 | engine model class, exporter, 3x gates, MD parity, list-read edge selection, cheaper rebuild | Colab A100 + local correctness (`local_gpu.py`), ~2 weeks | full step <= 1.9 ns on the A100 at dt 1e-4; MD-dt figure reported |
| 4 | H200 confirmation | Modal H200, owner's go | <= 1 ns per atom-step |
| 5 | production trainer, recipes for the other systems (salt, n3tbu) | later | |

### 7.1 Phase 1 screen

- Water: r_c 3.6 / 4.0 / 4.5 A; layer 2 none / B2-S / B2-E / B2-Q (no field); C 32 / 64; nu3 on / off. SrTiO3:
  r_c 4.0 / 4.6 A, lmax 2 / 3, B2-E / B2-Q (field on). About 24 short runs (400 epochs water, 150 sto) to rank, then
  the Pareto front's 3-4 points with the full recipe and a second seed (W0 / W0b's seed noise: 0.1 meV/A on valid,
  7 meV/A on close-test).
- Each point gets a cost from the phase-0 counts (edges, MMAs and SIMT instructions per atom), so the screen's
  output is an accuracy-against-estimated-cost front, from which the owner picks the tier.

## 8. What would stop it (falsifiers)

1. **No two-interaction form within the gate at r_c <= 4.5 A** (phase 1): then the fast tier is a one-layer water
   student (W1-class, ~45% more force error), and SrTiO3 keeps fast50 or a lighter fast50.
2. **The tensor-core edge kernels do not beat today's SIMT kernels by 4x or more** (phase 2): the per-edge SIMT work
   (r, Y, phi, hi / lo splits, fragment layout) dominates instead of the MMAs. Then the realistic floor is about
   2-3 ns per atom-step on the H200 (estimate from section 2's rows without the edge factor).
3. **Split precision fails the gate** on the contraction or the MLP: those maps move back to FP32 SIMT, costing an
   estimated 0.2-0.4 ns on the H200.
4. **The infrastructure stays above ~0.3 ns on the H200**: sub-1 ns holds at dt 1e-4 only, and the MD-dt figure is
   reported as the honest one.

## 9. Estimated outcome

A first count for water at r_c 4.0, in SM-cycles per atom on the A100 (152 SM-cycles per atom-ns; one m16n8k16 MMA
per 2 SM-cycles; four warp schedulers per SM). Assumptions: 27 edges per atom on the lanes of one warp, so each
per-edge instruction is one warp instruction; lmax 2, two species, n_base 8, C 32; every MMA split three ways; the
per-atom maps batched over 16 atoms per MMA tile; an MLP of input 64 and one hidden layer of 32.

| Step of layer 1 | SIMT | MMA | sum |
| --- | ---: | ---: | ---: |
| forward edges: r, Y, phi, hi / lo split (~110 warp instructions), `G = Y^T Phi` (4 MMAs x 3) | 28 | 24 | 52 |
| backward edges: `u_e`, `w_e` (8 MMAs x 3), per-edge force and virial (~150 warp instructions) | 38 | 48 | 86 |
| recompute of the forward in the backward kernel (two interactions only) | 28 | 24 | 52 |
| contraction `A = G C1` and its backward (8 MMAs x 3), invariants, MLP 64-32-1 forward and backward | ~15 | ~70 | ~85 |

That is ~275 SM-cycles (1.8 ns on the A100, ~0.95 on the H200) for a two-interaction layer 1, and ~225 (1.5 / 0.8)
for a one-layer student that does forward and backward in one kernel without the recompute, against section 2's
layer-1 target of 0.95 ns on the A100. The per-atom maps are not free either: today's width-64 readout GEMMs alone
are 1.7 ns on the A100 (`fast-tiers.md`), so the MLP has to stay near 64-32-1. Phase 0 replaces this count with
compiled instruction numbers. The levers the count points to, each to be measured: two products instead of three
for the bounded `Y^T Phi` product (-1/3 of its MMAs, if the gate allows), a shorter cutoff (r_c 3.6 A has 0.73 of
4.0 A's edges), and keeping the backward's `G` in shared memory between two kernels of one CTA instead of the
recompute. Hence:

- Two-interaction Loup-T, r_c ~4.0-4.5 A, lean layer 2: **1.0-1.8 ns per atom-step on the H200** (1.9-3.4 on the
  A100) at dt 1e-4, most likely ~1.4 by this count; under 1 ns needs the levers above to work together. Accuracy is
  what phase 1 has to find (aim: within +20-25% of fast50).
- One-layer Loup-T (water only): **0.8-1.2 ns on the H200** at W1-class accuracy: the form most likely to go under
  1 ns.
- Against fast50's 12.3-13.8 ns that is 7-15x per step; with water at 1.0 fs instead of 0.5 another ~1.8x per
  simulated ps (rebuilds included; `ft3` measures whether the lighter students hold 1.0 fs).
- A GB300 adds an estimated 1.2-1.4x on the SIMT part and more on the tensor-core part; it is not needed for the
  target and not planned.

## 9b. Engine kernels, measured (Colab A100-SXM4-40GB, 30 November 2026)

All figures in ns per atom-step at ~330K atoms (water `valid.xyz` replicated 8 x 8 x 8, SrTiO3 10 x 10 x 10), one
force pass (energy, forces; no list work), the screen's trainers paused (SIGSTOP) while timing. Same weights in
every row of a shape; float32. `--bench` of `src/train/loupt/loupt.cu`.

**Unfused trainer path** (cuBLAS GEMMs and element-wise kernels, memory-bound; not an engine estimate), one layer,
C 32, H 64: water r_c 3.6 / 4.0 / 4.5: 70.4 / 85.1 / 107.1 (G alone 22.8 / 31.5 / 47); SrTiO3 r_c 4.6 lmax 2 / 3:
99.0 / 230.3.

**Fused SIMT kernel `kf_l1`** (one warp per atom, every stage in shared memory and registers; float64 check against
the unfused path 6e-15 to 3e-14, float32 4e-6 to 1.5e-5 on forces up to 30 eV/A):

| shape | fz1 (stack frames) | fz2 (loops unrolled) |
| --- | ---: | ---: |
| water r_c 3.6, C 32 | 58.9 | 41.4 |
| water r_c 4.0, C 32 | 49.9 | 43.8 |
| water r_c 4.5, C 32 | | 51.2 |
| water r_c 4.0, C 32, nu3 8 | 63.5 | 54.9 |
| water r_c 4.0, C 64 | 82.3 | 72.9 |
| SrTiO3 r_c 4.6, lmax 2, C 32 | 72.0 | 83.6 |
| SrTiO3 r_c 4.6, lmax 3, C 32 | 141.3 | 125.5 |

ncu (fz2, water r_c 4.0 C 32): 168 registers, theoretical occupancy 18.75%, issue slots 54% busy, IPC 2.15, local
spills left (5.1M requests); SrTiO3 lmax 3: issue 29% busy, stalls on instruction fetch (the unrolled code misses the
instruction cache). Even at full issue the SIMT form stays near 17 ns: the SIMT route is closed, as section 9's
count said.

**Tensor-core kernel `kt_l1` v1** (`src/train/loupt/loupt_tc.cuh`, commit 01a730a; fz3): a warp per tile of 16
same-species atoms, FP16 m16n8k16 products split hi + lo. Against the unfused float32 pass on the same weights:
precision 3 (HH + LH + HL) forces rms diff / rms F 5e-7 to 1.2e-6 on every shape (water lmax 1-3, soft norm off,
ZBL switch edges, SrTiO3 lmax 2-3); precision 2 and 1 5e-4 to 2.8e-3 (energy 1e-4 to 1e-3 eV/atom), so only
precision 3 passes a 3x gate. Kernel time, precision 3 / 1:

| shape | unfused pass | `kf_l1` | `kt_l1` p3 | `kt_l1` p1 |
| --- | ---: | ---: | ---: | ---: |
| water r_c 3.6, lmax 2 | 63.4 | 34.7 | 8.77 | 7.61 |
| water r_c 4.0, lmax 2 | 75.4 | 34.9 | 9.65 | 8.14 |
| water r_c 4.5, lmax 2 | 93.0 | 39.8 | 14.35 | 12.55 |
| water r_c 4.0, lmax 1 | 51.9 | 21.1 | 7.00 | 5.39 |
| water r_c 4.0, lmax 3 | 157.7 | 63.3 | 22.81 | 16.07 |
| SrTiO3 r_c 4.0, lmax 2 | 69.8 | 42.6 | 17.88 | 14.39 |
| SrTiO3 r_c 4.6, lmax 2 | 87.3 | 74.0 | 19.82 | 16.26 |
| SrTiO3 r_c 4.6, lmax 3 | 210.4 | 115.7 | 41.72 | 34.30 |

(The bench's force assembly and frame reduction add 8-10 ns, almost all of it the frame reduction in one 256-thread
block over 330K atoms: a bench artefact, timed apart from round 4 on.)

ncu (water r_c 4.0, precision 3): 1,740 warp instructions per atom, IPC 1.24, 255 registers with spills,
theoretical occupancy 12.5% (2 blocks of 4 warps by registers and by shared memory), no eligible warp in 69% of
cycles; FP32 instructions 45% of all (the hi / lo splits and the per-edge geometry). By count the MMAs alone take
~104 per atom at precision 3, about 210 SM-cycles (1.4 ns on the A100): the remaining 8 ns is SIMT work and latency.
Precision 1 saves only 15%: the products are not the bottleneck yet.

Regression found on the way: unrolling `k_edge_G`'s loops (both modes in one kernel) slowed the trainer's G pass
2.5x (31.5 -> 80.5 ns, water r_c 4.0); the mode is now a template parameter (fz3 measures it, and the trainer's
epoch time old against new).

**`kt_l1` v2** (round fz4, 30 November 18:01 local; same A100, screen held): W1 folded with the feature scale
(`W1f = W1 istd`, `alphaf = alpha - W1f mu`), the per-edge geometry evaluated once in the backward pass, the next
edge's vector prefetched, and a precision split in two: `PE` for the edge products (G, T1, T2) and `PD` for the dense
products (C1, Wp, W1). `PD 2` (HH + LH) is exact when the weights are FP16 numbers: the bench rounds them at export
(W1 as `W1 istd`) and checks against the float32 pass on the rounded weights. 192-220 registers, no spills at lmax 2.
Kernel time; then the bench's separate force assembly (reverse-edge gather, `k_force_assemble`):

| shape | v1 p3 | v2 PE 3 PD 3 | v2 PE 3 PD 2 | v2 PE 1 PD 1 | assembly |
| --- | ---: | ---: | ---: | ---: | ---: |
| water r_c 3.6, lmax 2 | 8.77 | 6.20 | 5.81 | 5.03 | 2.21 |
| water r_c 4.0, lmax 2 | 9.62 | 6.61 | 6.25 | 5.32 | 4.18 |
| water r_c 4.5, lmax 2 | 14.35 | 9.51 | 8.84 | 7.96 | 6.88 |
| water r_c 4.0, lmax 1 | 7.00 | 4.83 | 3.88 | 3.28 | 4.20 |
| water r_c 4.0, lmax 3 | 22.81 | 17.86 | 16.69 | 11.30 | 4.19 |
| SrTiO3 r_c 4.6, lmax 2 | 19.82 | 15.18 | 14.21 | 11.46 | 5.18 |
| SrTiO3 r_c 4.6, lmax 3 | 41.72 | 33.72 | 32.10 | 25.51 | 5.17 |

A repeat of the water r_c 4.0 rows (ABAB) read the same to 0.01 ns. Accuracy against float32 (on the rounded weights
for PD 2): PE 3 forces rms diff / rms F 5e-7 to 1.2e-6, mean signed diff -6e-7 to -2e-6 (no accumulation bias), energy
< 6e-7 eV/atom; PE 1 1e-3 to 3e-3, mean signed up to -3e-3, so PE 1 stays out. The frame reduction (4.5 ns) is the
bench's one-block kernel and not an engine cost.

ncu v2 (water r_c 4.0, PE 3 PD 2): 1,592 warp instructions per atom (v1 1,740), IPC 1.70 (v1 1.24), issue slots 42%
busy, 192 registers, theoretical occupancy 12.5% (2 blocks of 4 warps, by registers and by shared memory), top stall
"wait" 34%. By source line: the lo half of the hi / lo split 10.6% of instructions (6.6% of stalls), its partner
`fin` (lo products scaled back) 5.6%, FP16 conversions about 11%, gY through dual numbers 4.3%, the edge cursor's
shuffles 1.8% (3.2% of stalls), and the prefetched species load 4.1% of stalls.

What this says: the kernel is down to 5.8-6.3 ns at water lmax 2, but the force assembly now costs 2.2-6.9 ns beside
it, a gather of 27-38 reverse edges per atom that is latency-bound (the bytes alone are ~0.4 ns). Next, in this
order: (1) forces assembled inside the kernel (sender force by `red.global.add`, receiver force summed in the warp,
virial and energy reduced in the warp), (2) fewer split instructions (split once per staged value, fuse `fin` into
the epilogue), (3) occupancy (swizzled shared memory without padding, 2 warps per block, <= 192 registers), (4)
analytic gY instead of dual numbers.

**Trainer phase times** (`--phase-times`, water r_c 4.0 C 32 H 64, 10 epochs of 135 steps, A100, ms per step):

| layer 2 | forward | reverse forces | tangent | reverse params | optimiser | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0.11 | 0.17 | 0.50 | 0.31 | 0.14 | 1.33 (0.18 s/epoch) |
| B2-S | 0.24 | 0.32 | 0.64 | 0.56 | 0.44 | 2.30 (0.31 s/epoch) |
| B2-E | 0.59 | 0.97 | 1.03 | 1.61 | 1.00 | 5.30 (0.72 s/epoch) |

ncu census of 600 trainer launches: `k_edge_G` in tangent mode costs 472 us per launch against 231 us in the sm1
build (the unrolled accumulation over `kMaxLM x kMaxNB` shared atomics), 28% of the step; `k_species_colsum` 77 us per
launch is next. Both are trainer work for the next round.

**Forces assembled in the kernel** (round fz5, commit 86bc0fe): `ASM 1` adds g_e to the sender's force by global
atomics and subtracts the chunk's sum (all edges of one receiver) from the receiver's by a warp sum and one atomic per
component; the force array starts from the ZBL pair forces (a copy, counted in the kernel time) and the ZBL switch
edges follow in a small atomic kernel. Same A100, screen held, ns/atom-step, PE 3 PD 2 on FP16 weights:

| shape | kernel, g_e written | + gather | total | kernel, forces in it | saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| water r_c 3.6, lmax 2 | 5.80 | 2.19 | 7.99 | 6.44 | 19% |
| water r_c 4.0, lmax 2 | 6.26 | 4.19 | 10.45 | 7.01 | 33% |
| water r_c 4.5, lmax 2 | 8.83 | 6.92 | 15.75 | 9.93 | 37% |
| water r_c 4.0, lmax 1 | 3.87 | 4.20 | 8.07 | 4.39 | 46% |
| water r_c 4.0, lmax 3 | 16.88 | 4.20 | 21.08 | 17.69 | 16% |
| SrTiO3 r_c 4.6, lmax 2 | 14.16 | 5.17 | 19.33 | 15.55 | 20% |
| SrTiO3 r_c 4.6, lmax 3 | 32.03 | 5.20 | 37.23 | 34.72 | 7% |

Exact as before (rms diff / rms F 9e-7 to 1.4e-6; the atomics change the summation order). The atomics and the
receiver sums cost 0.5-1.2 ns inside the kernel. ncu (water r_c 4.0): the receiver sums' shuffles take 4.6% of the
stall samples, the prefetched species load 6.3%; the hi / lo split is still 21% of the instructions.

**Trainer, rewritten `k_edge_G`** (staged edges, each lane owning its (lm, n) slots, no shared atomics; float64
gradient checks pass): tangent phase 0.50 -> 0.19 ms per step (one layer), 1.03 -> 0.72 (B2-E); steps 1.33 -> 1.03
(one layer), 2.30 -> 2.00 (B2-S), 5.30 -> 4.97 ms (B2-E). The screen's remaining 70 native runs moved to this
trainer (`scr2`), one at a time: two trainers time-sliced on one GPU ran 2-5x slower each (B2-E at r_c 3.6 took
3.9 s per epoch beside three other jobs against 0.7 s alone).

**`kt_l1` v4** (round fz6, commit 2817e62): G and dG without padding, the 16-byte chunks XOR-swizzled (15.4 KB of
shared memory per warp at lmax 2, S 2, was 20.3; 41 KB at lmax 3, S 3, was 50); blocks of 4 or 2 warps; PE 3 PD 1
added. Kernel with the forces inside, PE 3 PD 2 on FP16 weights, ns/atom-step (v3 = fz5's binary, same round):

| shape | v3, 4 warps | v4, 4 warps | v4, 2 warps | v4 PD 1, best |
| --- | ---: | ---: | ---: | ---: |
| water r_c 3.6, lmax 2 | 6.44 (fz5) | 6.53 | 6.63 | 5.90 |
| water r_c 4.0, lmax 2 | 7.02 | 7.13 | 7.98 | 6.32 |
| water r_c 4.5, lmax 2 | 9.93 (fz5) | 10.10 | 10.82 | 9.13 |
| water r_c 3.6, lmax 1 | | 4.03 | 4.29 | 3.71 |
| water r_c 4.0, lmax 1 | 4.39 (fz5) | 4.38 | 4.66 | 4.01 |
| water r_c 4.0, lmax 3 | 17.69 (fz5) | 15.13 | 17.55 | 11.72 |
| SrTiO3 r_c 4.0, lmax 2 | | 14.16 | 11.28 | 9.43 |
| SrTiO3 r_c 4.6, lmax 2 | 15.55 (fz5) | 15.70 | 12.93 | 10.72 |
| SrTiO3 r_c 4.6, lmax 3 | 34.72 (fz5) | 22.17 | 21.82 | 17.10 |

PD 1 (FP16 activations on FP16 weights): forces rel 4e-4 to 7e-4 against float32, mean signed -8e-5 to 6e-5 (no
coherent shrink), energy 5e-6 to 4e-5 eV/atom; 8-25% faster. Not exact, so it stays an option for the gate (its error
is ~50x below the students' force error) and for NVE drift tests, not the default.

Why two-warp blocks did not help water: at 192 registers a warp needs 6,144 of a sub-partition's 16,384 registers,
so each of the four schedulers holds 2 warps, 8 per SM, whatever the block size (ncu: "Block Limit Registers 4" of 2
warps). SrTiO3's larger per-warp shared memory (S 3) limited 4-warp blocks to one or two per SM, so there the 2-warp
form gained 18-20%. v5 (146 registers) allows 3 warps per scheduler.

**`kt_l1` v5** (round fz7, commit 0f04402): the force through grad P (homogeneous polynomials: grad Y = (dP - l Y u) / r,
so the backward keeps dP and Y instead of the projected gradients), a fast SiLU (`__expf`, `__fdividef`); 146
registers at PE 3 PD 2 (v4 192). A B A B against v4 on water r_c 4.0 lmax 2 (same round, screen held), forces in the
kernel, PE 3 PD 2: 4 warps 7.13 -> 6.64, 2 warps 7.94 -> 7.34; PD 1 4 warps 6.33 -> 5.88, 2 warps 6.50 -> 5.74; g_e
written 6.35 -> 5.90. Every shape, v5, ns/atom-step:

| shape | PE 3 PD 2, 4 warps | PE 3 PD 2, 2 warps | PE 3 PD 1, best |
| --- | ---: | ---: | ---: |
| water r_c 3.6, lmax 2 | 6.13 | 6.57 | 5.28 |
| water r_c 4.0, lmax 2 | 6.64 | 7.34 | 5.74 |
| water r_c 4.5, lmax 2 | 9.63 | 9.74 | 8.25 |
| water r_c 3.6, lmax 1 | 3.85 | 4.03 | 3.36 |
| water r_c 4.0, lmax 1 | 4.16 | 4.32 | 3.63 |
| water r_c 4.0, lmax 3 | 14.43 | 15.88 | 10.19 |
| SrTiO3 r_c 4.0, lmax 2 | 13.04 | 10.41 | 8.76 |
| SrTiO3 r_c 4.6, lmax 2 | 14.36 | 11.78 | 9.74 |
| SrTiO3 r_c 4.6, lmax 3 | 20.34 | 20.29 | 15.33 |

ncu (water r_c 4.0, 2 warps): 146 registers, theoretical occupancy 15.6% (registers would allow 12 warps per SM,
shared memory 10), IPC 1.47, no eligible warp in 63% of the cycles. Trainer with the species sums on all SMs (ms per
step): one layer 0.95 (was 1.03), B2-S 1.85 (2.00), B2-E 4.83 (4.97). ncu census of B2-E: `k_g2e_xm_gather` 22.7%
(one warp per atom, lanes past Cm = 16 idle: ~8 warps per SM), `k_soap_eig` 18.1% (the 128-dim Jacobi, every 8th
step), `k_g2e_fwd` 8.6%, `k_g2e_force` 8.2%, `k_edge_basis` 6.5% (each thread writes a 288-byte row).

**`kt_l1` v6 / v7** (rounds fz8 / fz9, commits 9ce2936, a7f3dde): staging rows and T rows without padding
(XOR-swizzled; 13.3 KB of shared memory per warp at lmax 2, S 2) and the receiver force sums as a reduce-scatter (6
shuffles, one atomic instruction). Both near neutral on their own (water r_c 4.0 lmax 2, forces in the kernel, PE 3 PD
2, 4 warps: v5 6.65, v6 6.50, v7 6.49): the 4-warp kernel compiled to 185 registers, 2 warps per scheduler, so the
smaller shared memory bought no occupancy. (The VM `ft-a100-1` was lost to Colab's idle timeout at ~20:20 with fz9's
timing half done and fz10 not started; round fz11 on `ft-a100-2` repeats both.)

**`kt_l1` v8** (round fz11, 30 November 21:00 local, A100, nothing else on the GPU): v8a = launch bounds asking for 12
warps per SM where shared memory lets them in (`kt_minb`: at most 168 registers at lmax 2, S 2; 84 bytes of spills at
PE 3 PD 2); v8 = v8a + the backward's T rows read as `float4` and written as `float2` (the swizzle moves whole groups
of 4 columns). A B C A B C on water r_c 4.0 lmax 2 (repeats within 0.01 ns), ns/atom-step:

| variant | v7 | v8a | v8 |
| --- | ---: | ---: | ---: |
| PE 3 PD 2, forces in the kernel, 4 warps | 6.49 | 6.18 | 5.92 |
| PE 3 PD 2, forces in the kernel, 2 warps | 7.44 | 7.08 | 6.76 |
| PE 3 PD 1, forces in the kernel, 4 warps | 5.81 | 5.01 | 4.73 |
| PE 3 PD 2, g_e written | 6.13 | 5.97 | 5.69 |
| PE 1 PD 1, g_e written | 4.50 | 4.45 | 4.19 |

Every shape, v8, forces in the kernel (best block size; v5 for comparison):

| shape | v5 PE 3 PD 2 | v8 PE 3 PD 2 | v8 PE 3 PD 1 |
| --- | ---: | ---: | ---: |
| water r_c 3.6, lmax 2 | 6.13 | 5.03 | 4.26 |
| water r_c 4.0, lmax 2 | 6.64 | 5.92 | 4.73 |
| water r_c 4.5, lmax 2 | 9.63 | 7.83 | 7.04 |
| water r_c 3.6, lmax 1 | 3.85 | 3.49 | 3.30 |
| water r_c 4.0, lmax 1 | 4.16 | 3.78 | 3.55 |
| water r_c 4.0, lmax 3 | 14.43 | 14.04 (v7 14.44) | 10.16 |
| SrTiO3 r_c 4.0, lmax 2 | 10.41 (2 warps) | 10.59 (2 warps) | 8.61 |
| SrTiO3 r_c 4.6, lmax 2 | 11.78 (2 warps) | 12.01 (2 warps) | 9.57 |
| SrTiO3 r_c 4.6, lmax 3 | 20.29 | 17.57 (v7 17.98) | 14.46 |

Exact on every shape (PE 3 forces rms diff / rms F 4.5e-7 to 1.2e-6, mean signed diff -6e-7 to -2e-6; ZBL switch
edges included); SrTiO3 lmax 2 lost ~2% (its 2-warp form). ncu (water r_c 4.0, 4 warps): 168 registers, theoretical
occupancy 18.75% (3 blocks, by registers and shared memory alike), IPC 1.88 (v5 1.47), issue slots 46% busy, no
eligible warp 53% of cycles, 870K local spill requests. By source line: the split's lo half 9.8% of instructions
(7.2% of stalls), `fin` 5.5%, FP16 conversions ~10%, the backward's species read (the prefetched `esp`) 5.2% of stalls,
the edge cursor's shuffles 3.3%, dual-number arithmetic in the backward geometry 2.8% of instructions. Per-phase cycle
shares (`-DLOUPT_TC_PROF`, water lmax 2, PE 3 PD 2, forces in the kernel): edges -> G 28%, dense forward 12%, dense
reverse 17%, edges again 43%.

**Trainer, B2-E kernels** (sender gather on 4 warps per atom, coalesced edge-basis rows, sender vector in registers in
the force kernel, SOAP eigen-update with Q^T in shared memory; float64 gradient checks pass for B2-E at Cm 8 / 16 / 32,
the close-contact set, one layer and B2-S, worst relative 6e-7). A B A B against HEAD's trainer, water r_c 4.0, ms per
step: one layer 0.96 / 0.97 (unchanged), B2-S 1.86 -> 1.82 (optimiser 0.44 -> 0.39), **B2-E 4.87 -> 3.60** (forward
0.59 -> 0.46, reverse forces 0.97 -> 0.60, reverse params 1.49 -> 1.09, optimiser 1.01 -> 0.75). ncu census of B2-E
now: `k_g2e_xm_gather` 16.8%, `k_soap_eig` 16.5%, `k_g2e_fwd` 11.8%, `k_soap_a` 5.0%, the cuBLAS GEMMs ~20% together.

**`kt_l1` v9** (round fz13, 30 November 22:00 local, A100, screen held): four changes together: (1) `float4`-packed
edges `{vx, vy, vz, (j << 3) | s}` (one 128-bit `__ldg` instead of five 32-bit loads across three arrays), (2) fast
`rsqrtf` and `__fdividef` with one Newton step for the radial basis, precomputed `1 / r_c`, and a value-only radial
helper in the forward pass, (3) analytic `sh_contract<L>` ($L = 1, 2, 3$) using Euler's theorem for homogeneous
polynomials ($\sum_m l t_{lm} Y_{lm} = \mathbf{u} \cdot \mathbf{g}$), dropping `Dn<float>` and shrinking `GeoTc` from
84 to 12 floats, and (4) two-half MLP forward and backward with pre-split `xnh/xnl` and `zbh/zbl`. A B A B against v8
on water r_c 4.0 lmax 2 (repeats within 0.006 ns), ns/atom-step: PE 3 PD 2 forces in kernel 4 warps **5.92 -> 4.97**
(-16%), PE 3 PD 1 **4.73 -> 3.97** (-16%), PE 3 PD 2 g_e written **5.69 -> 4.80**, PE 3 PD 3 forces in kernel
**6.41 -> 5.46**. Every shape, v9, forces in the kernel (best block size; v8 for comparison):

| shape | v8 PE 3 PD 2 | v9 PE 3 PD 2 | v9 PE 3 PD 1 |
| --- | ---: | ---: | ---: |
| water r_c 3.6, lmax 2 | 5.03 | 4.44 | 3.63 |
| water r_c 4.0, lmax 2 | 5.92 | 4.97 | 3.97 |
| water r_c 4.5, lmax 2 | 7.83 | 6.52 | 5.80 |
| water r_c 3.6, lmax 1 | 3.49 | 3.08 | 2.88 |
| water r_c 4.0, lmax 1 | 3.78 | 3.33 | 3.11 |
| water r_c 4.0, lmax 3 | 14.04 | 11.95 | 8.21 |
| SrTiO3 r_c 4.0, lmax 2 | 10.59 (2 warps) | 9.21 (2 warps) | 7.43 |
| SrTiO3 r_c 4.6, lmax 2 | 12.01 (2 warps) | 10.46 (2 warps) | 8.32 |
| SrTiO3 r_c 4.6, lmax 3 | 17.57 | 14.88 | 11.41 |

Exact on every shape (PE 3 forces rms diff / rms F 1.8e-6 to 6.0e-6, mean signed diff -1.9e-6 to 4.5e-7, energy
< 7e-7 eV/atom; ZBL switch edges included). ncu (water r_c 4.0, 4 warps): 168 registers, theoretical occupancy 18.75%
(3 blocks), IPC **2.02** (v8 1.88), issue slots **49.7%** busy, no eligible warp 49.3%, executed instructions 496M
(v8 549M), `cur.s` stall down from 5.2% to 1.1%; still 870K local spill requests (84 B in the dense reverse loop). Top
remaining items by instruction share: `split` (~23%), `fin` (6.2%), edge-cursor `seek` shuffles (3.9% of stalls).

**`kt_l1` v10** (round fz14, 30 November 22:15 local, A100, screen held): bit-mask `split` (`h = float(u & 0xffffe000u)`
for `PREC >= 2`, removing `__half22float2` / `F2F.F32.F16` so `hi` and `lo` convert in parallel; `PREC == 1` rounds
directly with `__floats2half2_rn` so PD 1 stays unbiased), plus Horner-form radial envelope/derivative. A B A B against
v9 on water r_c 4.0 lmax 2 (ns/atom-step): PE 3 PD 2 forces in kernel 4 warps **4.97 -> 4.83** (-2.8%), PE 3 PD 3
**5.47 -> 5.28** (-3.4%), PE 3 PD 2 g_e written **4.80 -> 4.64**. Every shape, v10, forces in the kernel (best block
size, PE 3 PD 2): water r_c 3.6 / 4.0 / 4.5 lmax 2 **4.32 / 4.83 / 6.33**, lmax 1 **3.06 / 3.30**, lmax 3 **11.40**
(2 warps); SrTiO3 r_c 4.0 / 4.6 lmax 2 **8.90 / 9.94** (2 warps), lmax 3 **14.53**. Exact on every shape (PE 3 forces
rms diff / rms F 2.2e-6 to 1.9e-5, energy < 2e-6 eV/atom). ncu (water r_c 4.0, 4 warps): duration **2.05 ms** (v9
2.13), IPC **2.06**, issue slots **50.6%** busy, executed instructions 486M, local spill requests down to 581K (56 B).

## 9c. Phase 1 accuracy screen (measured, Colab A100, 30 November 2026)

All 94 runs of section 7.1 completed (84 native CUDA runs across `scr1`/`scr2`/`scr3`, 400 epochs water / 150 epochs
SrTiO3; 10 B2-Q runs with the LR-SK trainer at $r_{\max 2} = r_{\max}$). Valid force RMSE in meV/Å; bold passes the
owner's +50% bar (water <= 34 vs `W0` 22.9, SrTiO3 <= 15 vs `S0d` 9.9).

**Water** ($l_{\max}=2$, $H=64$, $C_{\text{msg}}=16$; close-test F in parentheses where recorded by `scr3`):

| $r_c$ (Å) | L2 | C 32, $\nu_3$ 0 | C 32, $\nu_3$ 8 | C 64, $\nu_3$ 0 | C 64, $\nu_3$ 8 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3.6 | none | 50.98 | 49.79 | 50.70 | 49.64 |
| 3.6 | S | 44.11 | 42.86 | 44.06 | 42.75 |
| 3.6 | E | 40.51 | 39.52 | 40.42 | 39.47 |
| 3.6 | Q (no field) | 43.33 (C 16) | — | 42.91 (C 32) | — |
| 4.0 | none | 43.99 | 42.95 | 43.64 (83.0) | 42.80 (83.8) |
| 4.0 | S | 36.69 (79.7) | 35.39 (75.6) | 36.23 (76.2) | 35.19 (75.6) |
| 4.0 | E | **33.25** (71.5) | **32.60** (76.2) | **32.99** (71.2) | **32.33** (75.5) |
| 4.0 | Q (no field) | 36.65 (C 16) | — | 35.66 (C 32) | — |
| 4.5 | none | 39.51 (82.0) | 38.12 (79.0) | 38.87 (80.6) | 38.05 (78.6) |
| 4.5 | S | **32.60** (77.6) | **31.45** (72.4) | **32.10** (78.5) | **31.13** (79.3) |
| 4.5 | E | **29.50** (72.0) | **28.72** (77.0) | **29.37** (70.7) | **28.55** (74.9) |
| 4.5 | Q (no field) | **32.38** (C 16) | — | **31.43** (C 32) | — |

**SrTiO3** ($H=64$, $C_{\text{msg}}=16$; B2-Q has the polarisation field on, native B2-S/B2-E have no field):

| $r_c$ (Å) | $l_{\max}$ | L2 | C 32, $\nu_3$ 0 | C 32, $\nu_3$ 8 | C 64, $\nu_3$ 0 | C 64, $\nu_3$ 8 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 4.0 | 2 | none | 85.66 | 83.57 | 85.76 | 84.00 |
| 4.0 | 2 | S | 17.40 | 15.64 | 17.09 | 15.73 |
| 4.0 | 2 | E | **13.57** | **12.42** | **13.39** | **12.68** |
| 4.0 | 2 | Q | **14.11** (C 16) | — | — | — |
| 4.0 | 3 | none | 83.88 | 81.86 | 83.58 | 82.79 |
| 4.0 | 3 | S | 15.24 | **14.25** | 15.38 | **14.59** |
| 4.0 | 3 | E | **12.23** | **11.63** | **12.65** | **11.92** |
| 4.0 | 3 | Q | **14.01** (C 16) | — | — | — |
| 4.6 | 2 | none | 53.38 | 52.19 | 53.26 | 52.01 |
| 4.6 | 2 | S | **12.66** | **10.66** | **12.25** | **10.44** |
| 4.6 | 2 | E | **9.53** | **8.26** | **9.38** | **8.23** |
| 4.6 | 2 | Q | **9.95** (C 16) | — | — | — |
| 4.6 | 3 | none | 51.82 | 51.17 | 51.72 | 51.01 |
| 4.6 | 3 | S | **10.74** | **9.37** | **10.65** | **9.65** |
| 4.6 | 3 | E | **8.33** | **7.45** | **8.44** | **7.79** |
| 4.6 | 3 | Q | **10.09** (C 16) | — | — | — |

**Key findings from Phase 1:**
1. **Both systems clear the Phase 1 gate without B2-Q (no polarisation field needed even on SrTiO3).** On SrTiO3 at
   $r_c=4.6$ Å, $l_{\max}=2$, scalar messages **B2-S** reach **10.66 meV/Å** ($\nu_3=8$) / **12.66** ($\nu_3=0$), and
   **B2-E** reaches **9.53** ($\nu_3=0$) / **8.26** ($\nu_3=8$), beating `sto_final` (`S0d`, 9.9 meV/Å) and `B2-Q`
   (9.95 meV/Å). At $l_{\max}=3$, `s_r4.6_L3_E_C32_n8` reaches **7.45 meV/Å**.
2. **Water Pareto front**:
   - Cheapest L2 passing the bar: **`w_r4.5_S_C32_n0`** (**32.60 meV/Å**) / **`n8`** (**31.45**, close 72.4 — matches
     `B2-Q` 31.43).
   - Shortest cutoff passing the bar: **`w_r4.0_E_C32_n0`** (**33.25**, close 71.5) / **`n8`** (**32.60**).
   - Best accuracy: **`w_r4.5_E_C32_n0`** (**29.50**, close 72.0) / **`n8`** (**28.72**).
3. **$C = 32$ is the clear sweet spot**: $C = 64$ adds <= 0.5 meV/Å on water and is neutral-to-worse on SrTiO3.
   $\nu_3 = 8$ consistently saves 0.8–2.0 meV/Å on both systems.
4. **Next (Phase 2)**: build fused tensor-core engine kernels for **B2-S** (scalar messages on the shared edges) and
   **B2-E** (equivariant scalar senders), plus `--round16` evaluation of the Pareto front's trained checkpoints to
   verify FP16-rounded dense weights (`PD 2`) cost negligible accuracy.

## 9d. Phase 2: `--round16` & fused tensor-core B2-S (measured, Colab A100, 1 December 2026)

**`--round16` evaluation of Pareto checkpoints** (round fz15, dense weights rounded to FP16 matching `PD 2`):
- Water `w_r4.5_S_C32_n0`: valid F 32.60 -> **32.68** (+0.08), close 77.65 -> **77.67**.
- Water `w_r4.5_S_C32_n8`: valid F 31.45 -> **31.58** (+0.13), close 72.44 -> **72.41**.
- Water `w_r4.0_E_C32_n0`: valid F 33.25 -> **33.30** (+0.05), close 71.49 -> **71.48**.
- Water `w_r4.5_E_C32_n8`: valid F 28.72 -> **28.79** (+0.07), close 76.97 -> **77.07**.
- SrTiO3 `s_r4.6_L2_S_C32_n0`: valid F 12.66 -> **12.69** (+0.03), test 9.31 -> **9.36**.
- SrTiO3 `s_r4.6_L2_E_C32_n0`: valid F 9.53 -> **9.56** (+0.03), test 7.00 -> **7.03**.
- SrTiO3 `s_r4.6_L2_S_C32_n8` / `E_C32_n8`: `nan` under naive FP16 rounding of folded `W1 * istd` because tiny-std
  $\nu_3$ features overflow FP16 max (65504); fixed in fz18 with an overflow guard (leaving the ~300 overflow entries
  unfolded in FP16): `s_r4.6_L2_S_C32_n8` 10.659 -> **10.660** (+0.001), `s_r4.6_L2_E_C32_n8` 8.265 -> **8.269** (+0.004).
  All 8/8 Pareto checkpoints lose <= 0.13 meV/Å under FP16 dense weights (`PD 2`).

**Fused tensor-core B2-S v2** (`loupt_tc_b2s.cuh`, round fz15, 4 kernels `k1 / k2 / k2b / k3`, `PE 3 PD 2 ASM 1`,
~330K atoms, A100; forces exact to 2.7e-6–2.0e-5 rel, energy < 1.7e-6 eV/atom, ZBL switch edges included):

| Config | Unfused | B2-S v2 (`PE 3 PD 2`) | Breakdown (`k1 + k2 + k2b + k3`) | `PD 1` | Speedup |
| --- | ---: | ---: | --- | ---: | ---: |
| Water $r_c$ 3.6, $l_{\max}$ 2 | 89.09 | **9.74** (nw4) | 1.99 + 1.83 + 3.18 + 2.75 | 8.76 | 9.1x |
| Water $r_c$ 4.0, $l_{\max}$ 2 | 111.29 | **11.44** (nw4) | 2.07 + 2.22 + 4.21 + 2.94 | 10.40 | 9.7x |
| Water $r_c$ 4.5, $l_{\max}$ 2 | 143.36 | **15.57** (nw4) | 2.74 + 2.93 + 5.79 + 4.11 | 14.46 | 9.2x |
| Water $r_c$ 4.0, $l_{\max}$ 1 | 93.95 | **10.55** (nw4) | 1.67 + 2.22 + 4.22 + 2.44 | 9.84 | 8.9x |
| SrTiO3 $r_c$ 4.0, $l_{\max}$ 2 | 100.46 | **15.39** (nw2) | 3.45 + 1.97 + 3.41 + 6.56 | 13.02 | 6.5x |
| SrTiO3 $r_c$ 4.6, $l_{\max}$ 2 | 132.76 | **18.32** (nw2) | 3.78 + 2.45 + 4.98 + 7.09 | 15.90 | 7.2x |
| SrTiO3 $r_c$ 4.6, $l_{\max}$ 3 | 164.00 | **24.95** (nw2) | 6.13 + 2.45 + 5.01 + 11.36 | 19.28 | 6.6x |

`ncu` (water $r_c$ 4.5, `PE 3 PD 2 ASM 1 nw4`):
- `k1`: 1.10 ms, IPC 2.32, 297M insts, 168 regs, **705K spill requests** (72 B, `hhh/hhl` overlapping `xnh/xnl`).
- `k2`: 1.17 ms, IPC 2.24, 304M insts, 72 regs, 0 spills, 40.6% occ.
- `k2b`: **2.41 ms**, IPC **2.59**, **734M insts** (66.6% issue slots!), 55 regs, 0 spills, 52.3% occ.
- `k3`: 1.70 ms, IPC 2.30, 458M insts, 166 regs, 0 spills, 18.0% occ.

`k2 + k2b` execute **1.04 billion** SIMT instructions (56% of total time on water $r_c$ 4.5) and are purely
instruction-count bound. Moving `k2` (`Phi^T Xm`) and `k2b` (`Phi^T Mb` and `Xm B_i^T`) to 32-edge tensor-core
`mma.sync` tiles + eliminating `k1` spills is v3.

**B2-S v3 & v4** (rounds fz16–fz17, 1 December 2026, A100):
- v3 (fz16): 32-edge tensor-core `k2` (`G2 = Phi^T Xm` via `m16n8k16`, `PE 3`) cut `k2` 9–14% on every shape
  (244M vs 304M insts; water $r_c$ 4.5 `2.93 -> 2.58 ns`), while tensor-core `k2b` dropped occupancy (`52% -> 35%`,
  80 regs) and stalled on serial staging + 32-lane atomic bursts (`5.79 -> 6.77 ns`).
- v4 (fz17): keeps tensor-core `k2` and replaces `k2b` with a high-occupancy 32-edge `float2` 4-edges/iter SIMT
  kernel (8 threads/edge, 3 shuffles/4 edges, 71 regs, 40.8% occ, 484M vs 734M insts) reading interleaved
  `dXmMb[N][32]` (128 B = one L1 cache line per atom). A B A B vs v2 on water $r_c$ 4.5 (`PE 3 PD 2 ASM 1 nw4`):
  **15.57 -> 14.76 ns** (-5.2%, `k2` 2.93 -> 2.63, `k2b` 5.79 -> 5.27). Full v4 table (`PE 3 PD 2 ASM 1`, best `nw`):
  water $r_c$ 3.6 / 4.0 / 4.5 $l_{\max}$ 2 **9.32 / 10.78 / 14.75 ns** (9.6–10.3x faster than unfused), $r_c$ 4.0
  $l_{\max}$ 1 **9.87 ns**; SrTiO3 $r_c$ 4.0 / 4.6 $l_{\max}$ 2 **14.90 / 17.57 ns** (`nw2`), $r_c$ 4.6 $l_{\max}$ 3
  **24.18 ns** (`nw2`). Exact on every shape (`2.7e-6`–`2.0e-5` rel).

**Fused tensor-core B2-E v1** (`loupt_tc_b2e.cuh`, round fz18, 3 kernels `k1 / k2 / k3`, `PE 3 PD 2 ASM 1`, ~330K
atoms, A100; forces exact to `2.4e-6`–`1.86e-5` rel, energy `< 2.2e-6` eV/atom, ZBL switch edges included):
- Water $r_c$ 4.0 / 4.5 $l_{\max}$ 2: unfused 233.4 / 295.3 -> **70.06 / 84.69 ns** (`k1` 2.65/3.23, `k2` 64.06/77.10,
  `k3` 3.36/4.37).
- SrTiO3 $r_c$ 4.0 / 4.6 $l_{\max}$ 2 (`nw2`): unfused 206.5 / 267.1 -> **75.25 / 89.28 ns** (`k1` 4.10/4.44, `k2`
  63.88/77.07, `k3` 7.27/7.76); $r_c$ 4.6 $l_{\max}$ 3: unfused 428.7 -> **143.20 ns** (`k2` 117.40).
- `ncu` (`kt_b2e_k2`, water $r_c$ 4.0): 26.93 ms, 0 spills, 128 regs, 18.5% occ, **4.58B instructions** (IPC 1.44).
  `k2` is identical at water $r_c$ 4.0 (26.8 e/a) and SrTiO3 $r_c$ 4.0 (19.6 e/a): ~51 ns of `k2` is the per-atom SIMT
  dense phase (`C2 / C2T / U2 / W3` reading 138 KB of weights per atom -> L2 thrash), while the TC edge loops are only
  ~13 ns. Moving `kt_b2e_k2` to a cooperative 16-atom tensor-core block (v2) cuts weight traffic 32x.

**B2-E v2** (round fz19, 1 December 2026, A100): cooperative 16-atom tensor-core `kt_b2e_k2` (8 warps/block for
$l_{\max} \le 2$, 4 for $l_{\max}=3$; all dense B2-E matrices `C2/C2T/U2/U2T/W3f/W3fT` on `m16n8k16` `PD 2`, zero DRAM
for `G2e/G2eb`). Exact on all 6 shapes (`2.5e-6`–`1.86e-5` rel), 0 spills on `PD 2`:
- Water $r_c$ 4.0 / 4.5 $l_{\max}$ 2: `70.06 ->` **45.45 ns** (`k2` 64.06 -> 39.45; 5.1x vs unfused) / `84.69 ->`
  **60.63 ns** (`k2` 77.10 -> 53.03; 4.9x vs unfused).
- SrTiO3 $r_c$ 4.0 / 4.6 $l_{\max}$ 2 (`nw2`): `75.25 ->` **48.58 ns** / `89.28 ->` **54.44 ns** (`k2` 77.07 -> 42.24;
  4.9x vs unfused); $r_c$ 4.6 $l_{\max}$ 3: `143.20 ->` **98.03 ns** (`k2` 117.40 -> 72.25; 4.4x vs unfused).
- `ncu` (`kt_b2e_k2` v2, water $r_c$ 4.0): 16.69 ms (down from 26.93), 0 spills, 218 regs, 12.2% occ, 2.26B insts
  (down from 4.58B), IPC 1.16, 70.5% No Eligible (`PD 2` == `PD 1` on `k2`, confirming dense phase is now ~2 ns and
  the remaining ~37 ns is the low-occupancy edge loops + `xmb` atomics).

**Fused B2-S $\nu_3=8$** (round fz21, 1 December 2026, A100): unfolded `istd` on `feat`/`xb` (eliminating SrTiO3
FP16 overflow) + `__noinline__` `n3` helpers (0 B spills in `kt_b2s_k3` on `PD 2`). Exact on all 4 shapes (`3.5e-6`–
`8.6e-6` rel, `PE 3 PD 2 ASM 1 nw2`):
- Water $r_c$ 4.0 / 4.5 $l_{\max}$ 2: **14.36 ns** / **18.24 ns** (+3.5–3.6 ns vs $\nu_3=0$).
- SrTiO3 $r_c$ 4.6 $l_{\max}$ 2 / 3: **20.26 ns** (+2.69 ns vs $\nu_3=0$) / **33.84 ns**.

**Atom-centered equivariant `P-block` screen (`scr_p1`, 1 December 2026, A100)**:
Residual linear + all 8 $O(3)$-equivariant parity-preserving bilinear couplings (`0x0->0`, `1x1->0`, `2x2->0`,
`0x1->1`, `1x2->1`, `0x2->2`, `1x1->2`, `2x2->2`) on softnormed Layer-1 moments `Ah[0..2]` (`--pblock 1 --pR R`).
Float64 `--gradcheck` passed for `1-layer + P1` (`2.27e-6`), `B2-S + P1` (`2.75e-6`), and `B2-E + P1` (`1.13e-6`).
8-run screen (same `scr3` recipe, `C=32, L=2, H=64`, valid F RMSE in meV/Å; `r16` = FP16-rounded dense weights):

| System / cutoff | `B2-S n0` | `B2-S n8` | `B2-S + P1 (R16)` | `B2-S + P1 (R32)` | `B2-E n0` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Water $r_c$ 4.0 | 36.69 | 35.39 | **35.07** (`r16` 35.09) | — | 33.25 |
| Water $r_c$ 4.5 | 32.60 | 31.45 | **31.04** (`r16` 31.18) | **30.63** (`r16` 30.64) | 29.50 |
| SrTiO3 $r_c$ 4.6 | 12.66 | 10.66 | **10.26** (`r16` 10.27) | **9.91** (`r16` 9.91) | 9.53 |

`1-layer + P1 (R16)`: water $r_c$ 4.0 **42.53** (vs 43.99 `n0` / 42.95 `n8`), SrTiO3 $r_c$ 4.6 **52.14** (vs 53.38 /
52.19). `B2-S + P1 (R16) + n8` on SrTiO3: **10.11** (subsumed by `P1 R32` at **9.91**). `B2-S + P1 (R32)` cuts
SrTiO3 force RMSE by **-21.7%** over `B2-S n0` (matching `S0d` 9.9 and beating `B2-Q` 9.95, within 0.38 meV/Å of
`B2-E n0` at ~3x faster speed) and closes **64%** of the Water $r_c$ 4.5 gap to `B2-E n0` (`32.60 -> 30.63` vs 29.50)
with zero FP16-rounding degradation (`<= 0.014` meV/Å).

**`B2-V` — Direct 3D Vector + Dipole-Tensor 2-Hop Message Passing (`scr_b2v`, 1 December 2026, A100)**:
Zero spherical harmonics in Layer 2 (`--layer2 V --Cm 16 --Cv 8`): alongside scalar messages `G2`, sends `Cv = 8`
Layer-1 $l=1$ vectors $\mathbf{v}_j$ via 4 depthwise radial filters (parallel transport $g_t(r)\mathbf{v}_j$,
longitudinal dipole-dipole $g_l(r)(\mathbf{v}_j\cdot\hat{u})\hat{u}$, dipole-divergence $g_d(r)(\mathbf{v}_j\cdot\hat{u})$,
scalar-gradient $g_g(r)x_j\hat{u}$) and contracts with receiver $\mathbf{v}_{r,i}$ into 5 $O(3)$ invariants
($\mathbf{v}_r\cdot\mathbf{d}_1, \mathbf{v}_r\cdot\mathbf{d}_2, \|\mathbf{d}_1\|^2, \|\mathbf{d}_2\|^2, \mathbf{d}_1\cdot\mathbf{d}_2$).
Float64 `--gradcheck` passed for `B2-V` (`3.89e-7`) and `B2-V + P1` (`1.09e-6`).
6-run screen (`C=32, L=2, H=64, Cm=16, Cv=8, H2=32`, valid F RMSE in meV/Å):

| System / cutoff | `B2-S n0` | `B2-E n0` | `B2-E n8` | **`B2-V` (`Cv=8`)** | **`B2-V + P1 (R32)`** | `fast50` ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Water $r_c$ 4.0 | 36.69 | 33.25 | 32.60 | **29.15** (close 70.0) | **26.47** (`r16` 26.49, close 71.7) | — |
| Water $r_c$ 4.5 | 32.60 | 29.50 | 28.72 | **24.80** (close 74.9) | **22.04** (`r16` **22.09**, close **66.2**) | 22.9 (`W0`) |
| SrTiO3 $r_c$ 4.6 | 12.66 | 9.53 | 8.26 | **9.03** (`r16` 9.05, test 6.51) | **7.32** (`r16` **7.33**, test **5.30**) | 9.9 (`S0d`) |

**Breakthrough**: `B2-V + P1 (R32)` at $l_{\max}=2$ **beats `fast50` `W0` on water** (`22.04` vs `22.9`, close `66.2`)
and **beats $l_{\max}=3$ `B2-E n8` on SrTiO3** (`7.32` vs `7.45`, test `5.30` vs `S0d` `9.9`), with zero spherical
harmonics in Layer 2, 16x smaller Layer-2 state than `B2-E`, and `<= 0.05` meV/Å FP16-weight loss (`--round16`).
Next: fuse `B2-V` (+ `P1`) directly into `kt_b2s_k2`/`k2b` (pre-contracting $g(r) = \sum_n W_{nk}\phi_n(r)$ on the edge).

**Fused tensor-core `B2-S + P1` v1** (round fz22, 1 December 2026, A100, ~330K atoms, `PE 3 PD 2 ASM 1 nw2`, FP32-exact
`2.7e-6`–`6.0e-5` rel, ZBL switch edges verified):
- Water $r_c$ 4.5 $l_{\max}$ 2: `R=16` **27.70 ns** (`k1 9.57 + k2 2.60 + k2b 5.13 + k3 10.40`, unfused 165.5 ns, 6.0x);
  `R=32` **41.06 ns** (`k1 17.19 + k2 2.60 + k2b 5.12 + k3 16.16`, unfused 174.9 ns, 4.3x).
- SrTiO3 $r_c$ 4.6 $l_{\max}$ 2: `R=16` **29.81 ns** (`k1 10.09 + k2 2.33 + k2b 4.72 + k3 12.67`, unfused 161.5 ns, 5.4x);
  `R=32` **41.56 ns** (`k1 18.17 + k2 2.33 + k2b 4.71 + k3 16.36`, unfused 170.6 ns, 4.1x).
- Bottleneck in `P1` v1: per-tile FP32 DRAM staging of `dPu/dPb/dAp/dPub` adds +13 ns (`R=16`) / +26 ns (`R=32`) to
  `k1 + k3`. Reusing `sGh/sGl` shared memory (or running `B2-V` without `P1` first) avoids this DRAM traffic.

**Fused tensor-core `B2-V` v1** (round fz23, 1 December 2026, A100, ~330K atoms, `PE 3 PD 2 ASM 1`, best `nw`, FP32-exact
`2.4e-6`–`3.3e-5` rel, ZBL switch edges verified, 0 `k3` spills):

| System / shape | Unfused (ns) | Fused v1 (ns) | Breakdown (`k1 + k2 + k2b + k3`) | Speedup | Valid F (meV/Å) |
| --- | ---: | ---: | --- | ---: | ---: |
| Water $r_c$ 3.6 $l_{\max}$ 2 `Cv4` | 130.4 | **16.35** | `2.12 + 4.64 + 6.07 + 3.52` | 8.0x | 37.33 |
| Water $r_c$ 4.0 $l_{\max}$ 1 `Cv4` | 124.2 | **18.89** | `1.77 + 5.94 + 8.26 + 2.92` | 6.6x | **34.66** (`r16` 34.75) |
| Water $r_c$ 4.0 $l_{\max}$ 1 `Cv8` | 162.8 | **21.56** | `1.78 + 8.83 + 8.13 + 2.82` | 7.6x | **32.79** (`r16` 33.01) |
| Water $r_c$ 4.0 $l_{\max}$ 2 `Cv4` | 158.1 | **20.22** | `2.22 + 5.94 + 8.26 + 3.80` | 7.8x | **30.37** |
| Water $r_c$ 4.0 $l_{\max}$ 2 `Cv8` | 199.1 | **22.56** | `2.27 + 8.82 + 8.12 + 3.35` | 8.8x | **29.15** |
| Water $r_c$ 4.5 $l_{\max}$ 2 `Cv4` | 206.3 | **26.64** | `2.82 + 7.78 + 11.38 + 4.66` | 7.7x | **25.84** |
| Water $r_c$ 4.5 $l_{\max}$ 2 `Cv8` | 262.1 | **29.97** | `2.90 + 11.60 + 11.16 + 4.31` | 8.7x | **24.80** |
| SrTiO3 $r_c$ 4.0 $l_{\max}$ 2 `Cv8` (`nw2`) | 186.7 | **24.62** | `3.62 + 7.25 + 6.61 + 7.15` | 7.6x | **12.80** |
| SrTiO3 $r_c$ 4.6 $l_{\max}$ 2 `Cv4` (`nw2`) | 205.9 | **29.65** | `4.08 + 6.99 + 10.37 + 8.21` | 6.9x | **9.85** |
| SrTiO3 $r_c$ 4.6 $l_{\max}$ 2 `Cv8` (`nw2`) | 264.7 | **32.72** | `4.17 + 10.38 + 10.20 + 7.96` | 8.1x | **9.03** |

Bottleneck in `B2-V` v1: `k2 + k2b` is **70–75%** of total time due to 8x redundant `radial_val_tc`/`radial_tc` per edge,
3 scattered neighbor buffers (`dXmMb`, `dVs`, `dVb`), and 50% idle lanes on `Cv4` (4 edges/iter x 8 lanes/edge instead of
8 edges/iter x 4 lanes/edge). Next (`fz24`): 32-edge parallel radial staging in smem + coalesced `dSend`/`dRecvB` +
8-edges/iter `Cv4` + 0-spill `k1`.

**`lmax=1 + B2-V` (`scr_b2v_l1`, 1 December 2026, A100)**:
Water $r_c=4.0$ `Cv4` **34.66** (`r16` 34.75), `Cv8` **32.79** (`r16` 33.01, beats `B2-E L=2` 33.25!); Water $r_c=4.5$
`Cv8` **28.39** (`r16` 28.59, beats `B2-E L=2 n8` 28.72!); SrTiO3 $r_c=4.6$ `Cv8` **11.35** (`r16` 11.34, test **8.14**,
beats `B2-S L=2` 12.66!). At $r_c=4.0$, `L=2` adds only ~1.0–1.3 ns over `L=1` while gaining 3.6 meV/Å (`32.79 -> 29.15`).

**Fused tensor-core `B2-V` v2** (round fz24, 1 December 2026, A100, ~330K atoms, `PE 3 PD 2 ASM 1`, best `nw`, FP32-exact
`2.4e-6`–`3.3e-5` rel, 32-edge parallel radial staging in `k2`/`k2b`, coalesced `dSend`/`dRecvB`, 8-edges/iter `Cv4`,
`sVraw` staging in `k1`):

| System / shape | `B2-V` v1 (ns) | **`B2-V` v2 (ns)** | Delta | Breakdown (`k1 + k2 + k2b + k3`) | Speedup | Valid F (meV/Å) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Water $r_c$ 3.6 `L2 Cv4` | 16.35 | **12.67** | -22.5% | `2.15 + 3.20 + 3.82 + 3.51` | 10.3x | 37.33 |
| Water $r_c$ 4.0 `L1 Cv4` | 18.89 | **13.59** | -28.0% | `1.81 + 3.89 + 4.95 + 2.95` | 10.9x | 34.66 |
| Water $r_c$ 4.0 `L1 Cv8` | 21.56 | **16.32** | -24.3% | `1.78 + 5.10 + 6.60 + 2.83` | 11.9x | 32.79 |
| Water $r_c$ 4.0 `L2 Cv4` | 20.22 | **14.84** | -26.6% | `2.23 + 3.88 + 4.94 + 3.79` | 11.1x | **30.37** |
| Water $r_c$ 4.0 `L2 Cv8` | 22.56 | **17.28** | -23.4% | `2.24 + 5.10 + 6.59 + 3.35` | 12.3x | **29.15** |
| Water $r_c$ 4.5 `L2 Cv4` | 26.64 | **19.28** | -27.6% | `2.84 + 5.07 + 6.72 + 4.65` | 11.2x | **25.84** |
| Water $r_c$ 4.5 `L2 Cv8` | 29.97 | **23.04** | -23.1% | `2.89 + 6.68 + 9.16 + 4.32` | 12.1x | **24.80** |
| SrTiO3 $r_c$ 4.0 `L2 Cv8` (`nw2`) | 24.62 | **20.64** | -16.2% | `3.56 + 4.45 + 5.47 + 7.16` | 9.0x | **12.80** |
| SrTiO3 $r_c$ 4.6 `L2 Cv4` (`nw2`) | 29.65 | **22.94** | -22.6% | `4.07 + 4.57 + 6.11 + 8.20` | 9.0x | **9.85** |
| SrTiO3 $r_c$ 4.6 `L2 Cv8` (`nw2`) | 32.72 | **26.31** | -19.6% | `4.10 + 5.99 + 8.25 + 7.96` | 10.1x | **9.03** |

**`NB=4` + compact `P1 (R=16)` + `C=16` screen (`scr_b2v_exp`) & fused benchmarks (`fz25`, `fz27`, 1 December 2026, A100,
~330K atoms, `PE 3 PD 2 ASM 1`, FP32-exact)**:
- **SrTiO3 $r_c=4.6$ `B2-V nb=4`** (`SNP` 32 -> 16): `Cv4` **16.90 ns** (`2.96+3.91+5.03+5.00`, -26.3% vs `nb=8`);
  `Cv8` **19.93 ns** (`2.95+5.54+6.59+4.85`, -24.3% vs `nb=8`), valid F **9.51 meV/Å** (`r16` 9.52, test **6.88**) —
  **faster AND more accurate than `fast50` `S0d` (22.47 ns / 9.9 meV/Å)**!
- **Water $r_c=4.5$ `B2-V Cv8 nb=4`**: **20.50 ns**, valid F 28.65 (Water needs `nb=8` in Layer 1 for sharp O–H bond).
- **`C=16` Layer 1 (`B2-V Cv8`)**: Water $r_c=4.0$ **29.46** (+0.31 vs `C=32`); SrTiO3 $r_c=4.6$ **9.19** (+0.16 vs `C=32`).
- **Fused `B2-V + P1 (R=16)` (`fz27`, FP32-exact `2.6e-6`–`1.2e-4` rel, ZBL verified)**:
  - Water $r_c=4.0$ `Cv4 + P1 R16`: **34.21 ns**
  - Water $r_c=4.5$ `Cv4 + P1 R16`: **38.14 ns**, valid F **23.33** (`r16` 23.40, close 70.7)
  - Water $r_c=4.5$ `Cv8 + P1 R16`: **40.30 ns** (7.5x over unfused, 1.5x faster & 7.0 meV/Å better than `B2-E`), valid F **22.51** (`r16` **22.52**, **beats `W0` 22.9**!)
  - SrTiO3 $r_c=4.6$ `Cv8 + P1 R16`: **47.29 ns**, valid F **7.50** (`r16` **7.49**, test **5.38**, crushes `S0d` 9.9!)
  - SrTiO3 $r_c=4.6$ `Cv4 + P1 R16`: valid F **8.05** (test 5.86, stress 0.049)
  - SrTiO3 $r_c=4.6$ `Cv8 nb=4 + P1 R16`: **39.84 ns**

**`B2-V` v3 (`fz32`, 1 December 2026, A100, ~330K atoms; FP16 `dSend`/`dRecvB`, zero-atomic `k2b`, register-cached
radial weights): invalid run, a bug.** The first launch of fz32 never ran (its script had every shell variable
blanked; build failed in 0.02 s); rerun with fz27's settings. That build's results are void: v3's `k2` / `k2b` take
`1 / w2.rc2` (a field added at 19:07 for the B2-V16 work, after leto's exact check of 19:02), and `run_bench` never set
it for B2-V (only the B2-VT setups did), so `irc = inf`: every layer-2 `phi` was 0 and `dphi` NaN (`0 * inf`), the
layer-2 energy was missing (4e-3 to 1.5e-2 eV/atom) and the forces NaN (`rms diff / rms F nan`). Fixed (`tw.rc2`).
Its timings (same instruction work; NaN costs nothing extra), best `PD 2` against v2: water $r_c$ 4.0 `Cv4`
**15.74** (v2 14.84), `Cv8` 16.97 (17.28); $r_c$ 4.5 `Cv4` 19.94 (19.28), `Cv8` 22.30 (23.04); SrTiO3 $r_c$ 4.6
`nb4 Cv4` 17.23 (16.90), `nb4 Cv8` 20.23 (19.93), `nb8 Cv8` 25.77 (26.31). `k2` gains 5-9% (register-cached radial
weights: water 4.0 `Cv4` 3.88 -> 3.68, `Cv8` 5.10 -> 4.66); `k2b` loses up to 23% on `Cv4` (4.94 -> 6.07): its
zero-atomic form computes both directions' force terms on every edge, and FP16 halves bytes but not load
instructions (each element is still one scalar `__ldg`, now plus a conversion), while `k2b` is issue-bound. The
spills in the build log are all in the `P1 (R=16)` instances of `k1` / `k3` (not timed in fz32, not changed by v3).
To re-time after the fix, with v2 in the same job.

**Short second hop (`--rc2`, 1 December 2026, Modal A100 trainer screen, 150 epochs, profile `third`, $0.80).**
`B2-V` with layer 2 on the edges inside `rc2 < rc` only (layer 1 keeps the full cutoff; float64 gradcheck on leto:
worst relative error 1.1e-6 at rc 4.0 / rc2 3.3). SrTiO3 rc 4.6, nb 4, C 16 K2 8 H 32, `Cv4`, valid F after
`--round16` (train / test): lmax 2 rc2 4.6 **11.75** (14.63 / 8.63), 4.0 **12.91** (15.76 / 9.47), 3.5 **14.65**
(17.47 / 11.13); lmax 1 rc2 4.6 14.94, 4.0 17.08, 3.5 19.93. Water rc 4.0 same widths, valid F (close): rc2 4.0 31.41
(73.97), 3.6 33.54 (75.37), 3.3 35.58 (78.20), 3.0 37.31 (75.53); rc 4.5 / rc2 3.3 32.74 (75.96). Train F > valid F
throughout (capacity-limited, as the full-hop runs). Reading: SrTiO3 lmax 2 rc2 3.5 passes the 15 bar with little
margin (600 epochs should give ~13.7); lmax 1 with a short hop fails; water fails at 3.3 and is borderline at 3.6.
Estimated engine time for SrTiO3 lmax 2 rc2 3.5, C 16: ~10.7 ns (k2 + k2b on ~15 instead of ~33 edges); the fused
engine has no inner-edge prefix yet, so this is not measured.

**`B2-V` v2 (HEAD 31f5668) vs v3 with `tw.rc2` fixed, same job (1 December 2026, Modal profile `fifth`, $0.36;
asked `A100-40GB`, placed on an A100-SXM4-80GB; v2 v3 v3 v2, passes within 0.4%).** Best `PD 2` (`k2` / `k2b`),
v2 -> v3: SrTiO3 nb4 `Cv4` 17.00 -> 16.98 (3.88 / 5.28 -> 3.92 / 5.24), nb4 `Cv8` 20.25 -> 20.02 (`k2` 5.48 -> 5.20),
nb8 `Cv8` 26.01 -> 25.54 (`k2` 5.96 -> 5.38); water rc 4.0 `Cv4` 14.56 -> 15.40 (`k2b` 4.93 -> 6.01), `Cv8` 16.93 ->
16.69; rc 4.5 `Cv4` 19.09 -> 19.70, `Cv8` 22.73 -> 22.13. Exact: no NaN after the fix; v3's FP16 messages raise water
`frel` 3.5e-6 -> 2-4e-5 (SrTiO3 ~1e-4 both), energy <= 1.2e-6 eV/atom. Verdict: v3 wins 1-2% on `Cv8`, ties SrTiO3
`Cv4`, loses 3-6% on water `Cv4` (zero-atomic `k2b`); a mix (v3 `k2`, v2 `k2b` for `Cv4`) would take the best of each.

### 9e. Route to SrTiO3 <= 15 meV/Å at < 10 ns on the A100 (decided 1 December 2026, after antigravity's proposals)

**Checked facts.**
- Envelope (`radial()`): `1 - 21t^5 + 35t^6 - 15t^7`, t = r / rc. Weight of a shell at r: rc 4.6 gives the 3.38 Å
  Sr-Ti shell 0.27, the 3.90 Å shell 0.076, and the 4.36 Å Ti-O shell ~0.001. Ti's ~24 edges in that last shell cost
  full time in `k1` / `k3` and contribute almost nothing. rc2 3.5 gives the 3.38 Å shell ~0.0005, so the short hop
  measured above is effectively Ti-O + Sr-O / O-O only.
- Edges per atom, SrTiO3 `train.xyz` (366 frames x 320 atoms, ase neighbour list; mean, O / Ti / Sr max):
  rc2 3.5 14.8; 3.7 15.7; 3.8 16.4; rc 4.0 19.8; 4.2 22.1 (Ti max 36); 4.25 23.1 (Ti max 39); 4.3 24.2 (Ti max 42);
  4.6 32.5 (31% of atoms > 32). The thermal shells overlap: there is no edge-free gap, and antigravity's
  "0% > 32 at 4.25-4.30" holds for one valid frame, not the train set.
- B2-V's `Wvg` filter already *is* B2-EF's field: `vd2 = sum_j Wvg phi(r) x_j u_ij`, with invariants `vr . vd2`
  (B2-EF's `p . E`) and `vd2 . vd2` (the diagonal of B2-EF's Gram). B2-EF = B2-V with the vector-sender filters
  (`Wvd`, `Wvt`, `Wvl`) removed, plus cross-channel Gram terms. B2-V-Trim = B2-V with `Wvd` and `Wvg` removed.
  Both can be screened as masks on B2-V without writing a new layer.
- No `C = 16` layer 1 has ever been timed on an A100. The fused B2-V engine requires C 32, K2 16, H 64 and
  rc2 = rc (`tc_ok`). Antigravity's `loupt_tc_b2v_c16.cuh` (C 16 + split lists, built on v3) has never been
  compiled. Every C 16 time in the proposals is a factor taken from elsewhere.
- Measured `k1 + k3` gap from vector senders (water rc 4.0, C 32): B2-S 2.07 + 2.94 against B2-V 2.23 + 3.79, so
  about 1.0 ns. Measured `k2 + k2b`: B2-S 2.22 + 4.21 against B2-V 3.88 + 4.94.

**Verdict on the three proposals.**
- B2-S-Gate is dropped. Scalar senders lose ~2.8 meV/Å to B2-V at the full hop (12.66 vs 9.85, C 32). C 16 and the
  short hop cost B2-V another ~1 and ~2.9, so B2-S would land near 16-17. The FiLM gate's gain is a guess.
- B2-EF and B2-V-Trim are screened as B2-V ablations first (masks); a new layer only if the ablation is close.
- The shifted ("flat-top") switch is the strongest idea, and it applies to *both* hops, not only layer 1. A flat-top
  rc2 ~3.7 brings the Sr-Ti shell into layer 2 for +6% edges. A flat-top rc ~4.2 keeps the 3.90 shell at a useful
  weight with ~32% fewer layer-1 edges.
- Antigravity's totals (5.8-9.4 ns) stack unmeasured factors: C 16 from elsewhere, single-k-step TC batches, and k2b
  scaled by FMA counts. k2b is issue-bound with a large per-atom intercept. Estimate from the measured per-edge slopes
  (water rc 4.0 -> 4.5) applied to the measured SrTiO3 nb 4 Cv4 breakdown, B2-V v2, rc 4.2 / rc2 3.7: k1 ~2.2,
  k2 ~2.35, k2b ~2.9, k3 ~3.9, total ~11.4 ns at C 32. At C 16, k1 + k3 x 0.6-0.8 gives ~9.0-10.2 ns. B2-EF
  (no vector senders) saves roughly another 1-1.5 ns. These are estimates; Stage 2 measures the largest unknown.
- The `--round16` energy offset is real hygiene: refit `e0[z]` after rounding at export. It moves no forces.

**Stage 1: trainer screen (no engines; SrTiO3, 600 epochs, Modal A100, ~$0.6).**
Code: `--ron` / `--ron2` (flat-top C2 switch `1 - 10u^3 + 15u^4 - 6u^5`, u = (r - r_on) / (rc - r_on), for each hop's
`radial()` calls); `--b2v-terms` (a subset of `d,t,l,g`; masked filters' weights zero and frozen); e0 refit after
`--round16`, printed beside the rounded energy. Float64 `--gradcheck` on leto for each switch.
Runs, all B2-V C 16 K2 8 H 32 nb 4 Cv4 unless noted:
1. rc 4.6 / rc2 3.5, standard envelope: the 600-epoch anchor of 14.65.
2. rc 4.6 / rc2 3.7 with r_on2 3.0: the Sr-Ti shell back in layer 2.
3. rc 4.2 with r_on 3.3 / rc2 3.5 standard: the short layer 1 alone.
4. rc 4.2 with r_on 3.3 / rc2 3.7 with r_on2 3.0: **main candidate**.
5. Run 4 at C 32 K2 16 H 64: accuracy headroom.
6. Run 4 with terms `g`: the B2-EF core, Cv4.
7. Run 4 with terms `g`, Cv8.
8. Run 4 with terms `t,l`: B2-V-Trim.

Decision: take the cheapest configuration with valid F <= 13.5 after `--round16`. That leaves 1.5 meV/Å for seed
noise and the engine's FP16 rounding. Prefer `g` (no vector senders) if it is within 0.5 of run 4. Add the
cross-channel Gram only if `g` needs that last margin.

**Stage 1 result (1 December 2026, Modal profile `fourth`, $0.59, `.tmp_o/modal_ron/results/20261201-200512/`;
landed on A100 80GB PCIe, which does not matter for a trainer screen; one seed each).** Valid F after `--round16`
(raw valid / test), meV/Å:

| run | layer 1 | layer 2 | terms, width | valid r16 | raw / test |
| --- | --- | --- | --- | ---: | --- |
| 1 | rc 4.6 | rc2 3.5 | dtlg, C 16 | 13.73 | 13.69 / 10.40 |
| 2 | rc 4.6 | rc2 3.7, r_on2 3.0 | dtlg, C 16 | **12.39** | 12.34 / 9.22 |
| 3 | rc 4.2, r_on 3.3 | rc2 3.5 | dtlg, C 16 | 15.90 | 15.81 / 12.28 |
| 4 | rc 4.2, r_on 3.3 | rc2 3.7, r_on2 3.0 | dtlg, C 16 | 14.60 | 14.34 / 11.00 |
| 5 | as 4 | as 4 | dtlg, C 32 | 13.47 | 13.43 / 10.33 |
| 6 | as 4 | as 4 | g, Cv4 | 16.41 | 16.26 / 12.45 |
| 7 | as 4 | as 4 | g, Cv8 | 16.86 | 16.23 / 12.74 |
| 8 | as 4 | as 4 | tl, Cv4 | 16.35 | 16.29 / 12.18 |

Run 1 reproduces the 150-epoch prediction (~13.7). Readings:
- The flat-top **second** hop helps: rc2 3.7 with r_on2 3.0 gains 1.3 over rc2 3.5 (run 2 vs 1).
- The flat-top **first** hop hurts: rc 4.2 with r_on 3.3 loses 2.1-2.3 against rc 4.6 with the standard envelope
  (run 3 vs 1, 4 vs 2), although it gives the 3.38 and 3.90 Å shells more weight. Layer 1 keeps the standard
  envelope at rc 4.6.
- Both masks lose ~1.8-2.0 against all four filters (runs 6 and 8 vs 4), and Cv8 does not rescue `g`. B2-EF and
  B2-V-Trim are dropped; PolField-Analytic, bounded by run 6, too.
- C 32 gains 1.1 at the main configuration (run 5 vs 4).
- The e0 refit after `--round16` works: the rounded energies of 1.0-2.2 meV/atom fall to 0.03-0.2.

**Decision: run 2** (rc 4.6 standard envelope, rc2 3.7 with r_on2 3.0, all four B2-V filters, C 16 K2 8 H 32, nb 4,
Cv4). It is the only C 16 configuration under 13.5, with 1.1 to spare. Run 5 passes by 0.03 only and costs a C 32
layer 1. Its engine cost: layer 1 as the rc 4.6 anchor (C 32 `k1` 2.96 + `k3` 5.00) times Stage 2's C 16 factor,
plus `k2` + `k2b` on ~15.7 inner edges (~2.35 + ~2.9, estimated): ~10.0-11.6 ns for a factor of 0.6-0.8.
Stage 3 for it: the inner-edge prefix for rc2 and the flat-top switch on layer 2's radial only. Water needs its own
check of the flat-top second hop (rc 4.0, rc2 3.6 with r_on2 ~3.0) before the switch goes into a shared default.

**Stage 2 result (1 December 2026, Modal profile `fifth`, $0.14, A100-SXM4-40GB,
`.tmp_o/modal_c16/results/20261201-201107/out/c16.log`; order vt vt16 vt16 vt, passes within 0.2%).** A proxy
instead of the never-compiled `loupt_tc_b2v_c16.cuh`: B2-VT's layer 1 at C 32 (`loupt_vt`) against B2-VT16's at
C 16 (`loupt_vt16`), on the same inputs. Best variant of each (forces in kernel), `k1` + `k3` in ns/atom-step:

| config | C 32 | C 16 | ratio | `k1` alone |
| --- | --- | --- | ---: | ---: |
| SrTiO3 rc 4.6, nb 4 | 3.17 + 5.07 = 8.24 | 2.13 + 3.37 = 5.50 | 0.67 | 0.67 |
| SrTiO3 rc 4.6, nb 8 | 4.60 + 8.34 = 12.94 | 3.48 + 7.37 = 10.85 | 0.84 | 0.76 |
| water rc 4.0, nb 8 | 2.46 + 3.65 = 6.12 | 1.89 + 3.19 = 5.08 | 0.83 | 0.77 |

VT16's `k3` is a design of its own (three kernels, no `k2b`), so only `k1`'s ratio is clean. At the winner's nb 4,
C 16 costs 0.67 of C 32. Estimate for run 2: layer 1 as B2-V v2 at C 32 (`k1` 2.96 + `k3` 5.00) x 0.67 = ~5.3 ns,
plus `k2` + `k2b` on ~15.7 inner edges (~2.35 + ~2.9, not measured) = **~10.6 ns**; with `k2b` folded into `k3`
(~-0.5) ~10.1. That is just over the target. Stage 3 measures it; the inner-edge `k2` / `k2b` times are the
largest remaining unknown.

**MicroHop-L kill screen, round 1 (1 December 2026, Modal profile `fourth`, $0.39,
`.tmp_o/modal_l0/results/20261201-202303/`).** Trainer: `--l0 nb0 --r0 r0 [--l0-dip 0]` (linear layer-0 sender
features in layer 1's G: per-species radial sums of j's own edges inside r0, optionally the per-species dipole Gram;
float64 gradcheck on leto passed, worst parameter error 2.2e-6, also on top of B2-V with the flat-top rc2). One-layer
models (`--layer2 none`), SrTiO3 rc 4.6, nb 4, 600 epochs, valid F after `--round16` (test):

| run | width | layer 0 | valid r16 (test) |
| --- | --- | --- | --- |
| m1 | C 16 | none | 56.48 (45.76) |
| m6 | C 32 | none | 55.95 (45.10) |
| m2 | C 16 | nb0 2, r0 3.1, dipoles | 25.23 (20.24) |
| m3 | C 16 | nb0 2, r0 3.7, dipoles | 19.89 (15.15) |
| m5 | C 16 | nb0 2, r0 3.7, no dipoles | 18.19 (13.81) |
| m4 | C 16 | nb0 3, r0 4.3, dipoles | **17.37** (13.10) |
| m7 | C 32 | nb0 2, r0 3.7, dipoles | 18.14 (13.67) |

**Round 2** (same day, profile `fourth`, $0.99 at the H100-priced fallback, `.tmp_o/modal_l0/results/20261201-203957/`;
`nd` = no dipole Gram):

| run | model | layer 0 | valid r16 (test r16) |
| --- | --- | --- | --- |
| n5 | one layer C 16 + K3 8 | none | 55.04 (44.52) |
| n1 | one layer C 16 | nb0 3, r0 4.3, nd | 17.85 (13.60) |
| n2 | one layer C 16 | nb0 4, r0 4.6, nd | 17.45 (13.10) |
| n3 | one layer C 32 | nb0 3, r0 4.3, nd | 15.99 (12.09) |
| n4 | one layer C 16 + K3 8 | nb0 3, r0 4.3, nd | 15.92 (11.94) |
| n6 | **run 2** (B2-V, rc2 3.7 / r_on2 3.0) | nb0 3, r0 4.3, nd | **9.04** (6.55) |
| n7 | run 2 | nb0 3, r0 4.3, dipoles | 9.09 (6.53) |

**Layer 0 on top of the two-hop winner takes run 2 from 12.39 / 12.58 (two seeds) to 9.04**, under the 9.9 stretch
bar. One-layer models with layer 0 stall at ~16-18 (C 32 or K3 each gain ~1.9). The dipole Gram is neutral at
r0 4.3. Caveat for the engine: this is the upper bound of the linear form. Each of the Fq = 9 feature blocks gets
its own C1 rows, so layer 1's G has F nb = 48 columns per lm instead of S nb = 12, about 3-4x the G and C1 work
in `k1` / `k3`. The engine form compresses the features to c0 sender scalars per atom, s_j = W0 w_j, so G has
(S + c0) nb columns: c0 = 1 at nb 4 is 16 columns, the K = 16 the MMAs already pad to. Next screen: run 2 + layer 0
with c0 = 1 / 2 (trainer: a learned W0 between the precomputed feature G and C1; its gradient is a GEMM of the G
adjoint against the feature G, primal and tangent rows).

Readings of round 1: the one-layer model without K3 is body-order-limited (C 32 gains nothing), and the layer-0
features cut its error by ~3x; larger r0 helps (25.2 / 19.9 / 17.4 at 3.1 / 3.7 / 4.3); the dipole Gram hurts (m5 vs m3);
C 32 gains ~1.7. Best 17.4: short of 15, far from the 12.4 of the Stage-1 winner. m8 (layer 0 on the winner) was
refused by the trainer's guard because r0 3.7 equals rc2 with r_on2 (the switch is keyed by the cutoff).

**Width screen on run 2 (1 December 2026, Modal profile `fifth`, $0.45, `.tmp_o/modal_width/results/20261201-203957/`;
GPU fallback A100 / A100-80GB / H100 after the A100 queue stalled).** Run 2's settings, 600 epochs, valid F after
`--round16` (test):

| run | layer 1 | layer 2 | valid r16 (test) |
| --- | --- | --- | --- |
| run 2 | C 16 K2 8 H 32 | Cm 16 H2 32 | 12.39 (9.22) |
| w4 (seed 2) | C 16 K2 8 H 32 | Cm 16 H2 32 | 12.58 (9.38) |
| w2 | C 16 K2 8 H 32 | **Cm 8** H2 32 | **12.86** (9.50) |
| w1 | **C 8** K2 4 H 16 | Cm 16 H2 32 | 14.15 (10.56) |
| w3 | C 8 K2 4 H 16 | Cm 8 H2 16 | 14.77 (10.99) |

Seed spread ~0.2. Layer 2 narrows to Cm 8 for ~0.4 (still 0.6 under 13.5); layer 1 at C 8 costs ~1.7 and fails
the 13.5 bar. Candidate for Stage 3: run 2 with Cm 8, if the engine's `k2` / `k2b` time falls with Cm (the fused
B2-V engine accepts Cm 16 only today; Cv 4 -> 8 raised `k2` + `k2b` 8.94 -> 12.13, so the message width matters).

**Stage 2: measure C 16 on the A100 (in parallel with Stage 1).** Every candidate rests on a C 16 layer 1, and its
speed is the largest unknown. Get `loupt_tc_b2v_c16.cuh` compiling with v2's `k2b` (v3's loses 3-6% on Cv4). Check
it exact (frel, eerr) against the trainer's FP32 forward. Time it at rc2 = rc against committed v2 C 32 in one job on
an **A100-SXM4-40GB**. The job script must check the GPU name and stop on any other card, since Modal placed
`A100-40GB` on an 80GB card on 1 Dec.

**Stage 3: the winner's engine.** Add an inner-edge prefix for rc2: each row's edges sorted by r, with a per-row
inner count. Add the flat-top switch to the engine's radial. If `g` wins, drop the vector senders (no `Wvs`, `vs`,
`vsb`; `dSend` scalars only). Optionally fold `k2b` into `k3`. Gate: < 10 ns on A100-40GB in an A B B A job against
committed v2; frel <= 1e-4 and energy < 1e-6 eV/atom against the trainer; float64 gradcheck already passed.

**Antigravity's second set (MicroHop-E2, PolField-Analytic, BondGraph-2H, Bipartite-MO), reviewed 1 Dec.**
- **MicroHop-E2** (a scalar 3.1 Å layer 0, then the l <= 2 layer last, fused forward + backward in one `kt_l1`-style
  kernel, with sender scalars s_j filling G's 16 columns): the speed case rests on a measured shape. Water `kt_l1`
  (SNP 16) is 4.32 / 4.83 / 6.33 ns at 19.6 / 26.8 / 38.2 edges per atom. SrTiO3's one-layer 10.46 is SNP 32
  (nb 8, S 3), and MicroHop's (c, n) columns are SNP 16. Accuracy has no evidence: hop 1 carries only radial and
  dipole-norm scalars of a 3.1 Å shell, where B2-S's messages carry l <= 2 three-body information from 4.6 Å. It
  needs a new trainer layer. Next candidate if the B2-V route stalls near 10 ns, and the most promising route to
  ~2 ns.
- **PolField-Analytic**: the premise is not in the data. In Phase 1 the old B2-Q (field on) reached 9.95, while B2-E
  without a field reached 9.53 and B2-S n8 10.66 ("no polarisation field needed even on SrTiO3"). Its layer 2
  (K = 2-4 scalar charges, fixed analytic radial kernels, `p . E`, `|E|^2`) is a restriction of B2-V terms `g`, so
  Stage 1 runs 6 / 7 bound its accuracy from above.
- **BondGraph-2H** (rc = rc2 = 3.2-3.6): shorter layer-1 cutoffs cost a lot in every measured family (SrTiO3
  rc 4.0 vs 4.6: B2-E 13.57 vs 9.53, B2-S 17.40 vs 12.66). The train set at 3.2 Å has mean 12.1 edges and Sr max 18,
  not "max 14". Low prior; at most one flat-top run (rc = rc2 3.7, r_on 3.0) after Stage 1.
- **Bipartite-MO** (layer 2 on metal-O pairs only, ~7 edges per atom): rc2 3.5 already has the Sr-Ti shell at weight
  ~0 and gave 14.65. Removing O-O (8 of O's 14 inner edges) is likely to cost more. It is a cost lever to try only
  if Stage 1 leaves accuracy margin.

**Antigravity's third set (VLF-MLIP, SK-Net, PM-NO), reviewed 1 Dec.** Its premise misreads Stage 1: the masks were
run on run 4 (14.60), not the 12.39 winner, and only two subsets were tested (`g` alone, `t,l`); no scalar channel
was dropped. "Every channel is needed" is not established, only that neither subset suffices.
- **VLF-MLIP** (quadratic charge + dipole latent field, z* = (A + J)^-1 b, Hellmann-Feynman forces): expanded, its
  coupling is a quadratic form in neighbour fields with analytic kernels J and an environment-dependent metric
  A_i^-1, i.e. a restriction of B2-V's `g` / `d` invariants with fixed radial shapes and a quadratic instead of an
  MLP readout. Run 6 (`g`, learned filters, MLP) bounds that near 16.4; Phase 1 found no gain from a field (B2-Q
  9.95 vs B2-E 9.53). Speed: without a warm start the solve needs ~8-10 sparse products (~0.5-1 ns each), so exact
  forces cost more than B2-V's `k2 + k2b`; the 4-5 ns figure needs XL-BOMD / Drude dynamics inside the engine's own
  MD loop, which `loup_evaluate`, the LAMMPS pair style and the minimiser cannot use, and which changes the
  dynamics. Training needs an adjoint solve per force tangent and a positive-definite A + J everywhere. A new
  trainer with a weak accuracy prior: not now; a candidate for water's induction later.
- **SK-Net** (s + p 4x4 Slater-Koster hoppings): the Cartesian blocks u and uu^T *are* the l = 1, 2 harmonics, so
  hop 1 is Loup-T's layer 1 with C = 4 copies and ~4 radial functions each (against C 16 x S nb), and hop 2 carries
  B2-V's four couplings plus l = 2 sender transport. That last part is measured: B2-VT (vector + tensor senders)
  4,4 nb 4 reached 9.87 against B2-V Cv4 nb 4's ~10.6 at 150 epochs, ~0.7 better. Evaluating Y_lm is not where
  the time goes. The 5-6 ns total stacks per-hop estimates below every measured kernel of comparable work. What
  it does raise is worth a cheap screen: how lean can hop 1 be? Run 2 at C 8 (and layer 2 at Cm 8) in the
  trainer costs ~$0.1 a run.
- **PM-NO** (grid / FFT second layer): grid and PME second layers were already rejected above, and the field
  evidence is negative for bulk SrTiO3. A long-range / slab idea, not a route to 10 ns.
Verdict: the route stays Stage 3 on run 2. The open question is speed, and run 2 has 1.1 meV/Å of accuracy margin
to spend on narrower widths.

**Antigravity's fourth set (HubNet, Delta-Coulomb, Shell-1L), reviewed 1 Dec.**
- **HubNet** (only Ti / Sr, or water's O, carry energies and layer-2 nodes; O / H are neighbours only): a change of
  the cost structure, not of the physics. The edge counts check out (rc 4.6: Ti ~43, Sr ~27 -> 13.9 layer-1 edges
  per system atom, against 32.5; hub-hub graph ~14 per hub -> 5.6 per system atom), and the 0.43 / ~0.25 scalings of
  measured `k1 + k3` and `k2 + k2b` are fair first estimates: ~4.9 ns at C 16 Cv4. The O-centred three-body terms
  (Ti-O-Ti at O) stay representable from Ti's centre (O at 1.95 Å and Ti' at 3.90 Å in the same descriptor). The
  question is accuracy per hub, so it earns a kill test. Trainer work: freeze O's rows of the energy heads (`u`,
  `alpha`, `u2`, `alpha2`) at 0, mask O's sender features (`xm`, `vs`) and their gradients in forward, tangent and
  reverse, float64 gradcheck. `--w-ei 0` on both arms (the recipe fits the teacher's per-atom energies, which a hub
  partition cannot match). The hub-hub graph needs rc2 >= ~4.2 (Ti-Ti and Sr-Sr at 3.90 Å).
- **Shell-1L** (one layer, l <= 2 inside 3.8 Å plus l <= 1 out to 7 Å): its kill test needs no code (one-layer
  C 32 at rc 6.5 / 7.5, nb 8, ~$0.2). Prior: the one-layer gap is neighbour state, not range. rc 4.0 -> 4.6 took
  the one-layer model 85.7 -> 53.4 by adding the 3.38 / 3.90 Å cation shells, and MicroHop-L's radial sums of the
  neighbours' own shells took it 56 -> 17.4 at the same cutoff. Expect > 30. Worth the $0.2 because it separates
  "missing range" from "missing neighbour state" and so also decides Delta-Coulomb's path A.
- **Delta-Coulomb** (fixed-charge DSF / Wolf to 7.5 Å + pair splines + short-range residual): the labels are MH-1
  `omat_pbe`, a short-range MACE, so the forces hold no Coulomb tail as such, only what the teacher learned within
  its receptive field. In Phase 1 a learned long-range field (B2-Q, LR-SK charges) never beat the field-free B2-E,
  at rc 4.0 (14.11 vs 13.57) or 4.6 (9.95 vs 9.53), and two fixed species charges are less flexible than learned
  ones. Path B (short 2-layer residual) has that evidence against it; path A waits on Shell-1L. Last in line.
Order after MicroHop round 2 (run 2 + layer 0 = 9.04): the compressed layer-0 screen first, since it turns that
3.4 meV/Å into speed on the route already chosen; HubNet's kill test next; Shell-1L only as a $0.2 side check
(round 2 already shows the one-layer gap is neighbour state: 56 -> 16-18 at the same cutoff); Delta-Coulomb last.

**Workstation screen, round a (1 Dec, evening; leto / murphy / trillian, float32 `LOUPT_NO_TC` sm_86 + sm_89 build,
one shared queue `/mnt/homes/zwingel/loupt_screen`, scripts `.tmp_o/ws_hub/`).** A 600-epoch SrTiO3 run takes
87-133 s there (leto 0.14 s/epoch, A100 0.17): screens no longer need Modal. Trainer: `--hub Z,Z` (HubNet: non-hub
rows of `u` / `u2` frozen at 0 after every optimiser step, non-hub rows of `xm` / `vs` and of their adjoints zeroed
in forward, tangent and both reverses; B2-V only), float64 gradcheck worst 2.2e-8 (`.tmp_o/ws_hub/gc_hub.out`).
All runs: run 2 (C16V4, rc 4.6, nb 4, 600 epochs), valid F / valid E (meV/Å, meV/atom):

| Run | rc2 / r_on2 | `--w-ei` | Layer 0 | Valid F | Valid E |
|---|---|---|---|---|---|
| h0 control | 3.7 / 3.0 | 0 | - | 12.60 | 48.8 |
| h1 HubNet (Ti, Sr) | 3.7 / 3.0 | 0 | - | 74.68 | 733 |
| h2 control | 4.4 / 4.0 | 0 | - | 10.90 | 45.8 |
| h3 HubNet | 4.4 / 4.0 | 0 | - | 66.47 | 705 |
| h4 control | 3.7 / 3.0 | 0 | nb0 3, r0 4.3 | 9.16 | 46.9 |
| h5 HubNet | 4.4 / 4.0 | 0 | nb0 3, r0 4.3 | 18.25 | 92 |
| e1 (layer 1 rc 4.3) | 3.7 / 3.0 | 1 | nb0 3, r0 4.3 | 9.68 | 31.8 |
| e2 (layer 1 rc 4.0) | 3.7 / 3.0 | 1 | nb0 3, r0 4.0 | 10.15 | 56.2 |
| e3 (Cm 8) | 3.7 / 3.0 | 1 | nb0 3, r0 4.3 | 9.28 | 67.4 |
| e4 (rc 4.3, Cm 8) | 3.7 / 3.0 | 1 | nb0 3, r0 4.3 | 9.53 | 38.6 |

HubNet as proposed is killed: a 15x energy error says the hub-centred l <= 2 terms cannot carry O's own energy
(O-O at 2.76 Å); layer 0, which hands the hubs each O's neighbourhood, recovers most of it (66 -> 18) but not all.
Two by-products: rc2 4.4 beats 3.7 by 1.7 (12.60 -> 10.90) in the all-atom model, and the layer-1 cutoff costs
0.6 at 4.3 and 1.1 at 4.0 with layer 0 on (against n6's 9.04 on Modal; round b reruns n6 on the workstations),
while Cm 8 costs nothing measurable (9.28; at rc 4.3 9.53, within the ~0.3 seed spread of e1).
Next (round b): `--l0-c` (compressed layer 0) at c0 1 / 2 on rc 4.6 / 4.3 / 4.0 and Cm 8, and `--hub-mode` 1 (every
atom keeps its layer-1 energy, layer 2 hub-hub) / 2 (every atom sends, only hubs receive layer 2), the cheap halves
of HubNet that keep O's energy.

**Round b (1 Dec, 21:09-21:20; workstations + seed-2 replicas on the local 5060 Ti, accuracy only).** Trainer:
`--l0-c c0` (a learned `Wl0`, c0 x Fq, mixes layer 0's Fq feature columns of G into c0 before C1; the dataset keeps
the full G, the batch and the tangent compress it with the current `Wl0`; force path through `Wl0^T`; `Wl0`'s
gradient from both halves of the adjoint of G' against [G; Gd]) and `--hub-mode`; float64 gradchecks pass (worst
7.7e-7 water, `Wl0` <= 7e-8; `.tmp_o/ws_hub/gc_l0c.out`). Layer 0 nb0 3, r0 4.3 (4.0 at rc 4.0), no dipoles
(Fq 9); rc2 3.7 / r_on2 3.0; valid F:

| Layer-1 rc | Uncompressed (Fq 9) | c0 1 | c0 2 | c0 2, Cm 8 | c0 1, Cm 8 |
|---|---|---|---|---|---|
| 4.6 | 9.02 (seed 2: 9.05; Modal 9.04) | 8.72 | **8.44** | (uncompr. Cm 8: 9.28, seed 2 9.22) | |
| 4.3 | 9.68 (seed 2: 9.45) | 9.00 | **8.88 / 8.81** (2 seeds) | **8.87** | 9.50 |
| 4.0 | 10.15 | | 9.55 | 9.39 | |

Compression is not a cost: two learned columns fit better than nine fixed ones (8.44 against 9.02 at rc 4.6, with
7,938 parameters against 11,952), and C1 sees 20 columns a species block (16 at c0 1). **c0 2 at rc 4.3, Cm 8 gives
8.87**, 1.0 under the 9.9 stretch and 0.15 from Cm 16; the earlier budget puts rc 4.3 near 9.2-9.7 ns on the A100
before the narrower C1 and Cm 8 are counted. Seed spread is 0.0-0.2 (seed 2 on the 5060 Ti: uncompressed rc 4.3
Cm 8 9.53 against 9.53, all-atom control rc2 4.4 10.99 against 10.90).

HubNet's cheap halves, `--w-ei 0`, against all-atom controls at the same settings:

| Run | rc2 / r_on2 | Layer 0 | HubNet | Control |
|---|---|---|---|---|
| mode 1 (layer 2 hub-hub) | 4.4 / 4.0 | - | 17.15 | 10.90 |
| mode 1 | 4.4 / 4.0 | nb0 3 | 11.74 | 9.16 |
| mode 2 (only hubs receive) | 3.7 / 3.0 | - | 16.68 | 12.60 |
| mode 2 | 4.4 / 4.0 | - | 12.67 | 10.90 |
| mode 2 | 4.4 / 4.0 | nb0 3 | 10.58 | 9.16 |

Every form loses 1.4-6 meV/Å; mode 2 at rc2 4.4 (about run 2's layer-2 edge count) does no better than the
all-atom model at rc2 3.7 (10.58 against 9.16 with layer 0). HubNet is dropped. With layer 0 on, rc2 4.4 no longer
helps the all-atom model (9.16 = 9.16), so rc2 stays 3.7.
**Decision: the candidate is run 2 + layer 0 (nb0 3, r0 4.3, no dipoles) + `--l0-c 2` at layer-1 rc 4.3, Cm 8.**
Next: its engine kernels (layer 0's linear features and `Wl0` folded into layer 1's edge pass) and an A100 timing,
and the water check of the switch / layer-0 settings (the owner's water rule).

**Stage 3 result: the V16 engine (1 December 2026, uncommitted; `src/train/loupt/loupt_tc_v16.cuh`, the generated
`loupt_tc_v16_l2.cuh` and `loupt_tc_v16_l2h.cuh` (`.tmp_o/v16/gen_v16_l2*.py`), harness branch `--layer2 V --C 16`
with `--bench`).** Six kernels: `k0` (layer 0's sender scalars s_j = W0s phi0(r_jk), 8 lanes an atom), `k1` (VT16's
layer-1 pass, G's c0 feature blocks staged as phi s_j; xm and vs messages in FP16), `k2` / `k2b` (B2-V v3's layer 2
at H 32, flat-top rc2 switch, inner list), `k3` (VT16's reverse + Z1b + dE/ds_j by atomics), `k0b` (layer-0 forces,
gather, no atomics). `k2h` / `k2bh` run layer 2 with two atoms a warp (one per half-warp: the inner list's ~16 edges
left half of each warp idle); `k2h` with `P3` also prefetches dVr once a tile and writes dRecvB / dVrb with all
lanes. Cm 16, Cv 4 only; c0 0 / 1 / 2. Variants: `LOUPT_V16_VARIANTS=nw:bits` (bit 0 `k2h`, 1 `k2bh`, 4 `P3`;
bits 2 / 3, launch bounds 5 / 6, spill and lose).

Exactness against the trainer on FP16-rounded weights (8,640 and 320K atoms, the same): frel 1.2e-4 (c0 2),
2.0e-4 (c0 1), 3.9-4.1e-4 (no layer 0); energy 1.6e-6 eV/atom without layer 0, 1.7-2.3e-5 with it; noise-like
(mean signed error 1-3e-5 against an rms of ~1e-3). Committed B2-V v3 C 32 reads 1.1e-4 / 4.1e-6 on the same check,
so the energy bar of < 1e-6 lies below the FP16-message floor of both engines. Layer 0's tenfold energy excess is
neither FP16 underflow (s_j 0.5-2.3) nor a rounding mismatch (the reference rounds C1's layer-0 rows too); 2e-5 eV/atom
is 0.02 meV/atom. All variants agree to the last digit printed.

**A100 (1 December 2026, Modal profile `fifth`, $0.10, A100-SXM4-40GB, `.tmp_o/modal_v16/results/20261201-221402/out/
v16.log`; order v2 V16 V16 v2, passes within 0.1%; 320K atoms, best variant nw 2 + `k2h` + `k2bh`, without `P3`),
ns/atom-step:**

| configuration | k0 | k1 | k2 | k2b | k3 | k0b | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| committed B2-V v2, C 32, rc 4.6 | | 2.97 | 3.91 | 5.28 | 4.99 | | 17.14 |
| V16 c0 1, rc 4.3, r0 4.3 | 0.38 | 2.03 | 2.30 | 2.73 | 3.60 | 0.45 | **11.50** |
| V16 c0 2, rc 4.3, r0 4.3 | 0.43 | 3.72 | 2.30 | 2.74 | 8.05 | 0.49 | 17.73 |
| V16 c0 1, rc 4.0, r0 4.0 | 0.33 | 2.02 | 2.30 | 2.73 | 3.55 | 0.39 | 11.33 |
| V16 run 2 (rc 4.6, no layer 0) | 0.05 | 2.13 | 2.30 | 2.73 | 3.49 | 0.01 | 10.72 |

One atom a warp (`k2`, `k2b`): 2.45 and 3.50, so two atoms a warp save 0.92 ns on the A100. Readings:
- c0 1 runs at 1.49x committed v2 and misses the 10 ns gate by 1.5 ns. c0 2 doubles `k1` + `k3` (SNP 32: 20
  columns a species block) for 6.2 ns more and 0.1-0.6 meV/Å less error: **the engine takes c0 1** (9.00 at Cm 16).
- `k1` and `k3` barely move with layer-1 edges (33.1 / 24.7 / 20.2 edges: `k3` 3.49 / 3.60 / 3.55): their per-tile
  dense work dominates, so a shorter rc1 buys nothing on the A100. Layer 2 (`k2` + `k2b` 5.0) is the largest share.
- leto / A100 per kernel: `k1` 2.98, `k3` 2.23, `k2` 1.93, `k2b` 1.41, `k0` / `k0b` 3.1-3.5 (memory-bound).
  `P3`, written after the job, takes leto's `k2` 4.45 -> 4.01 at 320K (-10%, exact): ~11.3 ns expected on the A100.

Levers left for < 10 ns, none measured yet: `k3`'s and `k1`'s fixed per-tile work (dense reverse, Z1b, sdot; 5.6 ns
together, flat in edges); Cm 8 (the candidate's width, 9.50 at c0 1: smaller messages in `k2` / `k2b` / `k3`, the
head-2 MMAs K 48 -> 32); `k2b` (2.73); `k0` / `k0b` (0.83, bandwidth: `k0` could ride the per-step edge packing).
A sender embedding (c0 4 learned channels in place of the 3 species blocks + c0, SNP 16) would give c0 2's accuracy
room at c0 1's cost, if a trainer screen agrees.

**Stage 3, round 2: kernel tuning on leto (1 December 2026, uncommitted; RTX 4000 Ada, sm_89, C1 at 320K atoms,
`.tmp_o/v16/v16_p4.sh` .. `v16_p10.sh`, each variant list run forward and reversed in one process).** New
`g_v16_l2h` bits (`LOUPT_V16_VARIANTS=2:<bits>`): 32 `k3` loads G by cp.async; 64 `k1` / `k3` load the raw edge
records two passes ahead; 128 two warps a tile (TW 2); 256 `k2h`'s pipelined gather; 512 `k2bp` (4 atoms a block,
2-edge batches; 1024: 4-edge batches); 2048 `k3`'s edge prologue before its dense reverse; 4096 persistent `k1`
warps (TW 1); 8192 `k0` / `k0b` in 4-edge batches; 16384 `k3` recomputes silu' from the head MMA instead of reading
`dSilud` (exact: 256 B an atom less); 32768 G crosses from `k1` to `k3` as one binary16 rounded to nearest instead
of the high / low pair (576 B an atom less). Leto is DRAM-bound (360 GB/s): byte cuts gain there, latency hiding
(cp.async alone, the early prologue +0.8%, persistent `k1` +2.8%) does not, and 4-edge `k2bp` batches spill (+15%).
TW 2 first ran 2x slower: a barrier id in a register makes ptxas reserve 16 named barriers (one block an SM on
sm_89); immediate ids (`v16_tile_bar`) fixed it. ns/atom-step, mean of both orders (frel against the trainer on
FP16 weights; mean signed error ~-2.5e-5 unless noted):

| hv | what | total | k1 | k3 | frel |
| --- | --- | ---: | ---: | ---: | ---: |
| 19 | round 1's base (`k2h` P3, `k2bh`) | 24.6 | | | 1.96e-4 |
| 9203 | + prefetch, TW 2, `k2h` PL, `k2bp`, `k0` U 4 | 22.69 | 5.28 | 7.14 | 1.96e-4 |
| 25587 | + silu' recomputed | 21.97 | 4.88 | 6.80 | 1.96e-4 |
| 58355 | + G as one binary16, truncated (the pair's high half) | 20.51 | 4.15 | 6.06 | 4.89e-4, mean signed -1.04e-3 |
| 58355 | + G as one binary16, rounded to nearest | 20.55-20.63 | 4.20 | 6.06 | 2.73e-4 |
| 60403 | + `k3`'s early prologue | 20.54 | 4.21 | 6.01 | 2.73e-4 |

With silu' recomputed the early prologue gains a little in both orders (-0.4%, `k3` -1.2%; -0.7% on 25587), where
it lost before. Rejected again on the new base: 4-edge `k2bp` batches (59379, +3.3%) and persistent `k1` (13139 against
9043, +0.7%). The truncated high half shrank every force by 0.1% (the tensor-core truncation bias again); rounding G
to nearest in `k1`'s copy-out removes the bias (mean signed -2.8e-5) at the same speed. Against the trainer on FP32 weights
the rounded G moves frel 3.163e-3 -> 3.181e-3 (+0.6%): FP16 weights dominate. 24.6 -> 20.55 on leto is -16%;
scaled per kernel by round 1's leto / A100 ratios this is ~9.6 ns on the A100, an upper bound on the gain, since
the A100 has 4.3x leto's bandwidth and byte cuts weigh less there.

**A100, round 2 (1 December 2026, Modal profile `fifth`, $0.08, A100-SXM4-40GB, `.tmp_o/modal_v16b/results/
20261201-233127/out/v16b.log`; every variant in one process, forward and reversed, the two passes within 0.1%; h3
reads 11.485 against job 1's 11.498), C1 at 320K atoms, ns/atom-step:**

| hv | k0 | k1 | k2 | k2b | k3 | k0b | total | frel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 (job 1's best) | 0.38 | 2.03 | 2.30 | 2.73 | 3.60 | 0.44 | 11.49 | 1.96e-4 |
| 19 (+ P3) | 0.38 | 2.03 | 1.88 | 2.73 | 3.60 | 0.44 | 11.06 | 1.96e-4 |
| **9203** (prefetch, TW 2, PL, `k2bp`, U 4) | 0.36 | 1.62 | 1.86 | 2.68 | 2.93 | 0.40 | **9.86** | 1.96e-4 |
| 25587 (+ silu' recomputed) | 0.36 | 1.58 | 1.86 | 2.68 | 3.11 | 0.40 | 10.00 | 1.96e-4 |
| 58355 (+ rounded G) | 0.36 | 1.55 | 1.86 | 2.68 | 3.03 | 0.40 | 9.89 | 2.73e-4 |
| **60403** (+ early prologue) | 0.36 | 1.55 | 1.86 | 2.68 | 2.96 | 0.40 | **9.81** | 2.73e-4 |
| 59379 (58355 + 4-edge `k2bp`) | 0.36 | 1.55 | 1.86 | 3.28 | 3.03 | 0.40 | 10.49 | 2.73e-4 |
| 9043 / 25427 / 58195 (TW 1) | 0.36 | 1.65-1.72 | 1.86 | 2.68 | 3.01-3.34 | 0.40 | 9.97-10.37 | |
| 13139 (TW 1, persistent `k1`) | 0.36 | 1.94 | 1.86 | 2.68 | 3.34 | 0.40 | 10.59 | 1.96e-4 |

At r0 = rc 4.0: h3 11.32, h58355 9.74, h60403 9.67. **The 10 ns goal is met with exact forces: h9203, 9.86
ns/atom-step (C1, valid F 9.00 meV/Å), 1.17x faster than job 1.** Two leto results reverse on the A100, where `k3`
is bound by its dense work rather than DRAM: recomputing silu' saves leto 3% and costs the A100 1.4% (`k3` +0.17),
and the early prologue, a loss on leto, gains 0.07 on the A100. TW 2 with the record prefetch takes 20% off both
`k1` and `k3`; 4-edge `k2bp` batches and persistent `k1` lose on both GPUs. Not instantiated yet: rounded G without
the silu' recompute (TW 2 OPT 35, and 39 with the early prologue), the likely best at ~9.7.

**Stage 3, round 3: cheaper `k1` / `k3` arithmetic (1-2 December 2026, the owner's go "Go try 1 and 2"; no
multiple time stepping).** New `g_v16_l2h` bits for TW 2 at OPT 3 / 7: 65536 PD 1 (the dense activations enter the
MMAs as one binary16 rounded to nearest, not a high / low pair), 131072 PE 2 (the edge products drop the B operand's
low halves; B operands rounded to nearest, since a high half alone is truncated), 262144 PE 1 PD 1. `stage_edge_v16`
splits Phi with its own PF (`k1` uses Phi as the B operand, `k3` as the A operand). Leto (`.tmp_o/v16/v16_p11.sh`,
both orders): 9203 22.70, 74739 (PD 1) 20.54 (-9.5%), 140275 (PE 2) 22.49, 205811 (PE 2 PD 1) 20.35, 271347 (PE 1
PD 1) 20.18, 41971 / 44019 (rounded G, no silu' recompute) 21.08 / 21.13. A100 (Modal `fifth`, $0.10,
`.tmp_o/modal_v16c/results/20261201-235732/out/v16c.log`, both orders within 0.1%), C1 at 320K atoms, ns/atom-step;
frel against the trainer on FP16 weights / on FP32 weights, mean signed error on FP16 weights:

| hv | what | k1 | k3 | total | frel FP16 w | frel FP32 w | mean signed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9203 | round 2's exact best | 1.62 | 2.94 | 9.87 | 1.96e-4 | 3.16e-3 | -2.5e-5 |
| 60403 | + rounded G, silu' recomputed, early prologue | 1.55 | 2.96 | 9.82 | 2.73e-4 | 3.18e-3 | -2.8e-5 |
| **41971** | rounded G, no silu' recompute | 1.57 | 2.86 | **9.75** | 2.73e-4 | 3.18e-3 | -2.8e-5 |
| 44019 | 41971 + early prologue | 1.57 | 2.87 | 9.76 | 2.73e-4 | 3.18e-3 | -2.8e-5 |
| **74739** | 9203 + PD 1 | 1.40 | 2.64 | **9.36** | 1.30e-3 | 3.32e-3 | -2.6e-4 |
| 140275 | PE 2 | 1.54 | 2.81 | 9.66 | 2.05e-3 | 3.96e-3 | +9.3e-4 |
| 205811 | PE 2 PD 1 | 1.30 | 2.56 | 9.17 | 2.43e-3 | 4.05e-3 | +7.6e-4 |
| 271347 | PE 1 PD 1 | 1.29 | 2.49 | 9.09 | 3.38e-3 | 4.94e-3 | +1.6e-3 |

At r0 = rc 4.0: 9203 9.72, 44019 9.61, 74739 9.20 (mean signed +2.0e-4: the sign follows the weights, so PD 1 adds
noise, not the truncation bias). On the A100 PD 1 buys 5% (`k1` -13%, `k3` -10%) for 5% more deviation from the
FP32-weight trainer, and the FP16 weights stay the larger term (3.16e-3 of 3.32e-3; the trainer's `r16` column puts
FP16 weights at +0.04 meV/Å valid F). PE 2 halves the edge MMAs for little time and a 1e-3 mean signed error; PE 1
PD 1 costs 56% more deviation for 3% over PD 1. **Exact best: 41971, 9.75. Fastest with a small, unbiased cost:
74739, 9.36.** The bench replicates one frame of random-init weights, so mean signed errors average 320
environments only.

**Trainer screens, rounds o-q (1-2 December 2026, workstation queue `.tmp_o/ws_hub/gen_jobs.py`, 600 epochs, sto, valid
F meV/Å).** One layer + learned layer 0 (the owner's "Go try 1"), `--layer2 none`, C 16 K2 8 H 32, layer 0 `--l0 3
--l0-dip 0`:

| run | c0 | K3 | rc | r0 | valid F |
| --- | ---: | ---: | ---: | ---: | ---: |
| o0 (uncompressed) | | | 4.6 | 4.3 | 18.06 |
| o1 / o2 / o3 | 1 / 2 / 4 | | 4.6 | 4.3 | 17.82 / 16.67 / 15.02 |
| o4 / o5 | 1 / 2 | 8 | 4.6 | 4.3 | 15.53 / 14.40 |
| o7 | 1 | | 5.0 | 4.3 | 15.97 |
| o9 / p8 (seed 2) | 2 | 8 | 5.0 | 4.3 | 12.43 / 12.21 |
| p1 / p2 | 1 | 8 | 5.0 / 5.5 | 4.3 | 13.31 / 11.89 |
| p7 | 1 | 8 | 5.0 | 5.0 | 12.14 |
| p4 | 4 | 8 | 5.0 | 4.3 | 11.10 |
| p5 | 2 | 8 | 5.5 | 4.3 | 11.31 |
| q7 | 4 | 8 | 5.5 | 5.0 | 10.35 |

Train F (13.8 on p4, with the 600 K frames) stays above valid F: one-layer students underfit, so more teacher frames or
Hessian rows (literature scan, 2 Dec: Amin et al. 2501.09009) would not help them; capacity or training would.
c0 >= 2 costs 32 G columns (S + c0 = 5 species-feature blocks), which doubles `k1` / `k3`'s edge and G work.

`--l0-cs 1` (new, 2 Dec, float64 gradchecks pass on sto one / two layers, K3, dipoles, water, worst relative 3.3e-6
on the layer-2 V case): the species one-hot goes into layer 0's mixing instead of its own G block, so G has c0 nb
columns whatever the element count (c0 4: the 16 columns of C1's c0 1 with 3 species; `D.Sp` = 0, `D.Fw` = F mixed
columns). Results: two layers (C1 base) cs4 8.88 against control 9.08, cs2 10.96; one layer cs4 + K3 + rc 5.0 12.52
(p4, c4 with one-hot blocks, 11.10), at rc 5.5 / r0 5.0 11.84 (q7 10.35), cs8 (32 columns) 10.18. cs4 matches C1 on
two layers at C1's cost and is element-count independent; on one layer it costs 1.5 against the one-hot blocks.

Antigravity's ideas on C1 (round q): `--softnorm 0` 8.86 / 9.20 over two seeds against the control's 9.08 / 9.30, no
loss, so Wp (np = 2 K2 = C) can be folded into C1 in the engine (see the fold below); Cm 8 Cv 2 10.15 (+1.1, rejected
unless layer 2 needs to shrink). Training length: C1 softnorm 0 at 1,500 epochs 8.48 (600: 8.86); one layer cs4 at
1,500 11.06 (600: 11.84).

**Stage 3, round 4: the Wp / Wv fold and the `--l0-cs` engine (2 December 2026, leto, `.tmp_o/v16/v16_p12.sh` /
`v16_p13.sh`, both orders, C1 at 320K atoms, random-init weights, softnorm 0).** New `g_v16_l2h` bit 524288 (TW 2,
bits 5 and 6, softnorm 0 only; OPT 67, or 99 with rounded G): with no softnorm and np = 2 K2 = C = 16, `Wp_l` and `Wv`
fold into C1 (`C1F_l[z] = C1_l[z] Wp_l^T`, `C1V[z] = C1_1[z] [Wvs^T | Wvr^T]`, packed in double from the unrounded
weights, so binary16 rounding happens once): `k1` forms P / Q and vr straight from G, `k3` forms dG as
`(xb Q, xb P) C1F^T (+ vb C1V^T)` without A. Leto, ns/atom-step:

| hv | what | k1 | k3 | total | frel FP32 w | mean signed (FP32 w) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 9203 | round 2's exact best | 5.28 | 7.10 | 22.62 / 22.85 | 2.94e-3 | +2.8e-3 |
| 566259 | 41971 + fold | 4.40 | 4.68 | 19.34 / 19.54 | 7.6e-4 | +2.6e-6 |
| 599027 | 74739 (PD 1) + fold | 4.21 | 4.61 | 19.08 / 19.20 | 1.1e-3 | -2.4e-4 |

-15% on leto (`k3` -34%), and four times closer to the FP32-weight trainer: the unfolded path's error was the
binary16 rounding of C1 and Wp separately. Against the trainer on FP16-rounded weights the fold reads 2.8e-3 with a
mean signed -2.8e-3, which is that reference's own bias (the new `fmean_fp32w` column shows it). Expected on the A100
from round 3's ratios: about 9.1 (566259) and 8.7 (599027), not measured yet.

`--l0-cs` engine (S 0, C0 4: `kt_v16_k0` adds the sender's species row `W0b[c][z_j]`; the instance `LOUPT_V16(0, 4,
4, 4, 3)`): exact (frel against FP32 weights 6.2e-4 to 8.5e-4), but 23.65 at 9203 (+4.6% against C1) and 21.2-21.5 with
the fold (+11%, `k3` 6.4 against 4.7). With cs4 at C1's accuracy on SrTiO3 (8.64 at 1,500 epochs, below), it is the
element-count-independent option, not a SrTiO3 gain.

Round r (600 epochs unless noted): C1 softnorm 0 at 3,000 epochs 8.43 (1,500: 8.48, so training saturates near
1,500), seed 2 at 1,500 8.73; **C1 softnorm 0 + K3 8 (both three-body paths, Din 48) 7.51** against 8.86 / 9.20
without; cs4 at 1,500 8.64. K3 is the largest accuracy lever since layer 2. The full K3 (`p M q` and `tr(A B C)`)
needs about 80 floats a thread in `k3`'s backward (the 5 l = 2 components of A, B, C and their adjoints for 4 (atom,
k) pairs), so the engine takes `--k3-paths 1` first (new trainer option: the `p112^T M(r112) q112` path alone, PQ1 +
2 K3, PQ2 + K3, Din + K3), which fits in registers: `k1` keeps p, q of the l = 1 rows and then `s_m = p^T E_m q`, `k3`
recomputes the three-body columns per warp (KSN 1: a few products) and forms their adjoints before the rows. Water
(round w, C 16 nb 4, rc 4.0): control 34.85, flat-top switch from 3.7 35.33; C1 layer 0 (rc 4.3, rc2 3.7) 32.30,
softnorm 0 32.44, cs4 32.17, rc 4.5 31.66, **rc 4.5 / rc2 4.0 / ron2 3.3 30.60** (-12% against the control).

Round s (`bin/loupt_f32_k3p`, 600 epochs): `--k3-paths 1` K3 8 8.15 / 8.03 (seed 2), K3 16 7.99, 1,500 epochs 7.75
(both paths there: 7.24); without layer 0 (plain species blocks, rc 4.3) 13.45, + K3 path 0 12.88: K3 does not replace
layer 0. Path 0 carries ~0.95 of the ~1.45 meV/Å that both paths take off C1 softnorm 0; K3 4 with both paths (7.72,
r9) beats K3 8 path 0 at the same parameter count (7,993).

**K3 path-0 engine (OPT 195 / 227, S 3 C0 1, fold only; `g_v16_k3p`).** `k1`: C1F[1] has 4 n tiles (P | Q | P112 |
Q112), C1F[2] 3 (P | Q | R112); features Din 40 (DTK 5, the head's third k step on a zero tile 5, W1T rows 40-47
zero). `k3`: C1FT[l] two k steps (K 32: R112 padded 24 -> 32); a pre-pass recomputes p112, q112 (and on the l = 2 warp
s_m(p, q), r112) from G and forms `r112b_m = x s_m`, `p112b = x M(r) q`, `q112b = x M(r) p`; the l = 1 rows take
(p112b, q112b) and the l = 2 rows (r112b, 0) as the second k step's A fragment. The first build read the other warp's
G rows in the pre-pass while that warp overwrote its rows with their adjoints (`store_gb`): forces varied between
identical runs (frel 2.0e-3 / 2.9e-3, max |diff| 15-18 at 566259; 2e-2, max 137 at 599027). A tile barrier (`tbar`)
after the pre-pass fixed it (`.tmp_o/v16/v16_p14c.sh`, three runs, both orders): 566259 + K3 frel against FP32
weights 4.7e-4 (C1 fold 7.6e-4), max |diff| against the FP16-weight trainer 0.036, identical in every run; 599027 + K3
5.3e-4 (C1 fold 1.1e-3). Leto ns/atom-step: 566259 19.63-19.81 against 19.33-19.40 without K3 (+1.8%: `k1` 4.50 /
4.40, `k3` 4.91-4.98 / 4.67-4.70), 599027 19.21-19.31 against 19.07-19.11 (+1%). Expected on the A100 from round 3's
ratios: ~9.2 (566259 + K3) and ~8.8 (599027 + K3), for valid F ~8.1 against ~9.0 (600 epochs).

Round t (600 epochs): water w6 + K3 path 0 29.81, + both paths 29.41 (w6 30.60: K3 takes 3-4% off water against
11-16% off SrTiO3); SrTiO3 layer 2 at rc2 3.2 / ron2 2.9 (no Ti-Sr shell, 12.0 against 15.7 layer-2 edges an atom):
K3 path 0 8.33 (+0.24), without K3 9.70 (+0.67). Layer 1 at rc 3.6 needs rc2 < rc (rc2 = rc takes ron2 = ron): rerun
as u5 / u6.

**`--k3-paths 3`: p M q and tr(M(a)^3) (2 December 2026).** tr(A B C) with one projection a in all three slots: PQ2
carries R112 and A222 (np2 + 2 K3), and the trainer's tr(A B C) code runs with the three offsets aliased (the reverse
sums the three slot adjoints into the one column; float64 gradcheck worst 3.7e-7, `.tmp_o/ws_hub/gc_k3a.sh`). In the
engine (OPT bit 256: 451 / 483) tr(M(a)^3) = sum_m a_m g_m with g_m = <M(a)^2, E_m> and a's adjoint 3 x g_m, per
thread from a's 5 components: `k1` gets C1F[2]'s fourth n tile and a sixth feature tile (Din 48: the head's third k
step is no longer half zero), `k3`'s l = 2 warp recomputes a in its pre-pass and puts a222b into the zero half of the
l = 2 rows' second k step. Round u: **7.48 / 7.54 (seed 2), 1,500 epochs 7.14** (params 8,377; tr(A B C) 7.51 / 7.71
and 7.24 at 8,633; path 0 alone 8.09 and 7.75); FP16 weights (`r16`) 7.58 / 7.58. Leto (`.tmp_o/v16/v16_p15.sh`, both
orders, ns/atom-step):

| config | 566259 | 599027 | frel FP32 w (566259 / 599027) |
| --- | ---: | ---: | ---: |
| K3 path 0, rc2 3.7 | 19.70 / 19.95 | 19.26 / 19.46 | 4.7e-4 / 5.3e-4 |
| K3 paths 3, rc2 3.7 | 19.74 / 20.04 | 19.32 / 19.60 | 9.6e-4 / 1.05e-3 |
| K3 path 0, rc2 3.2 | 19.02 / 19.15 | 18.60 / 18.68 | 4.6e-4 / 5.1e-4 |
| K3 paths 3, rc2 3.2 | 19.17 / 19.22 | 18.73 / 18.76 | 9.6e-4 / 1.05e-3 |

tr(A^3) costs 0.3-0.5% (`k1` +0.1); its deviation from the FP32-weight trainer doubles (max |diff| 0.10 against
0.036; the cubic feature carries FP16 rounding of a three times) but stays below round 3's accepted 3.2e-3. Layer 2
at rc2 3.2 saves 3.5% (`k2` -0.25, `k2b` -0.45) for +0.24 meV/Å with K3 path 0.

Rounds u-x (600 epochs): paths 3 at rc2 3.2 7.80 (+0.29 for -3.5%: about neutral); K3 16 7.50 / 7.53, K3 4 8.02 (K3 8
is the sweet spot); `--k3-paths 4` (+ the five-body |M(a) p|^2 = p^T M(a)^2 p on the same projections; gradcheck
worst 1e-7) 7.49 / 7.94: no gain; layer 1 at rc 3.6 (rc2 3.55, r0 3.5) 9.93 with K3 path 0, 11.31 without: the 3.90
shell matters. Water: paths 3 29.58 (r16 31.28; seed 2 in round x).

**The engine on trained checkpoints (`--bench` with `--load`, new; `.tmp_o/v16/v16_p16.sh`, leto, correctness only).**
rms diff / rms F against the FP32-weight trainer on the first train frame (10,10,10):

| checkpoint | 566259 | 599027 (PD 1) |
| --- | ---: | ---: |
| r1 (C1 softnorm 0, 3,000 epochs) | 3.4e-3 | 9.8e-3 |
| s1 (K3 path 0) | 2.4e-3 | 5.8e-3 |
| u1 / u2 (K3 paths 3) | 2.2e-3 / 3.2e-3 | 5.9e-3 / 7.5e-3 |

tr(A^3) is as exact in the engine as C1. **PD 1 is not a small cost on trained weights**: 6-10e-3 of rms F (0.75 eV/Å)
is 4-7 meV/Å RMS, as large as the model's own error, where random-init weights read 1.1e-3. Round 3's "fastest with a
small, unbiased cost" (74739, and 599027 here) is withdrawn; 566259's 2-3e-3 (1.6-2.5 meV/Å; 1.5-2.7e-3 against the
trainer on FP16-rounded unfolded weights, which is not the fold's rounding) adds ~0.2-0.4 meV/Å to valid F in
quadrature. Precision changes are judged on trained checkpoints from now on.

Rounds x / y (2 December): **K3 paths 3 saturates at 1,500 epochs**: 7.14 / 7.13 (seed 2), 3,000 epochs 7.17 (r16
7.19-7.23); learning rate 0.006 / 0.015 7.54 / 7.59 and weight decay 1e-4 / 4e-4 7.51 / 7.43 against 7.48 / 7.54
(noise). `--k3-paths 4` at 1,500 epochs 7.16 (no gain, confirmed). Water (600 epochs, w6 30.60): paths 3 seed 2 29.56
(r16 29.97), path 0 seed 2 29.68 (r16 31.49), paths 4 29.10 (r16 31.40): K3 takes 3-5% off water.

**The engine on water (S 2, c0 1; new instance `LOUPT_V16(2, 1, 4, 4, 3)`, fold kernels on S 2 as on S 3;
`.tmp_o/v16/v16_p17.sh`, 8,8,8 = 331,776 atoms, 37.9 layer-1 edges an atom).** rms diff / rms F against the FP32-weight
trainer at 566259: w6 8.2e-3, t1 (K3 path 0) 3.6e-3, u4 / x4 (paths 3) 8.1e-3 / 3.3e-3. Leto beside the own screen
jobs (not a clean timing): 53.8 ns/atom-step for w6, 54.2-54.3 with K3 (`k1` 12.0-12.3, `k2` 4.1, `k2b` 12.6, `k3`
13.8-14.0, `k0b` 9.2): water's cost is its edge count, and K3 adds 1%. Folding W1's FP16 rounding into alpha (the MMAs
read r16(W1 istd), so alpha = al - r16(W1 istd) mu) changed no deviation in the fourth digit
(`.tmp_o/v16/v16_p18.sh`): the deviation is the weights' rounding itself.

**PD 3 on the fold (hv 1048576 = bit 20, with bit 15; `.tmp_o/v16/patch_pd3.py`).** `kt_v16_k1` / `k3` read the
unrounded weights' uint4 packs (high and low halves, a third MMA per weight product), alpha exact; `kt_v16_k2` / `k2h`
keep W3's high halves. Instances: OPT 99 / 227 / 483 at PD 3, two warps a block, S 2 / 3 with c0 1. Leto free,
`.tmp_o/v16/v16_p19.sh` (rms diff / rms F against the FP32-weight trainer; ns/atom-step):

| checkpoint | 566259 | 1614835 (PD 3) | time |
| --- | ---: | ---: | ---: |
| water w6 (C1) | 8.2e-3 | **1.2e-3** | 25.06 -> 25.35 (+1.2%) |
| water u4 / x4 (K3 paths 3) | 8.1e-3 / 3.3e-3 | **1.3e-3 / 1.3e-3** | 25.65 -> 26.00 (+1.4%) |
| SrTiO3 r1 (C1, 3,000 epochs) | 3.4e-3 | 2.9e-3 | 19.40 -> 19.61 (+1.1%) |
| SrTiO3 u1 / u2 (K3 paths 3) | 2.2e-3 / 3.2e-3 | 1.4e-3 / 2.3e-3 | 19.87 -> 20.20 (+1.7%) |

Energy error per atom falls to 0-5e-5 eV. Water's deviation was the weights' rounding (8e-3 of water's rms F would
add ~3 meV/Å to 29.6 in quadrature); SrTiO3's rest is G's high halves between `k1` and `k3` (bit 15): 533491 (G high
and low, PD 2) reads r1 1.9e-3 / u1 1.6e-3 but costs +8.7% (`k1` +0.9, `k3` +0.75; `.tmp_o/v16/v16_p20.sh`), too much
for ~0.2 meV/Å. **PD 3 (1614835) is the fold's precision from now on**; water timings of `v16_p17` (53.8 ns) were
taken beside the own screen jobs and are void: leto free reads 25.1 (w6) and 25.7 (u4) ns/atom-step for water at rc 4.5
(37.9 layer-1 edges an atom), 1.3x SrTiO3 for 1.5x its edges.

**Round z: can K3 buy layer 2 down? (600 epochs, K3 paths 3 = 7.48 / 7.54.)** Layer 2 is 38% of the leto step
(`k2` 3.8 + `k2b` 3.8 of 19.7), and most of it does not scale with its edges (rc2 3.7 -> 3.2, 24% fewer edges, saves
7%: per-edge slopes `k2` 0.07 / `k2b` 0.12 ns, intercepts ~2.7 / ~1.9 ns). Filter subsets: `dtl` 7.70, `tlg` 7.64,
`tl` 8.13, `g` 8.42 (before K3 the two-filter masks lost ~1.8; now 0.6-0.9, but they save only a few of `k2`'s
per-edge FMAs and one gather); Cm 8 7.92, Cm 8 Cv 2 8.08, H2 16 7.68 (the cheapest at +0.17, but kH2 32 / kCm 16 are
the layer-2 kernels' lane layout). No layer 2: rc 4.3 18.13, rc 4.6 15.75 (round o's c0 1 + K3 15.53; layer 2
carries ~8 meV/Å that K3 does not replace, and longer layer-1 cutoffs cost more `k1` / `k3` edges than layer 2 costs).
**The shape stands**; the remaining layer-2 lever is its per-atom intercept in the kernels, not the architecture.
Census of leto's sm_89 build (`cuobjdump --dump-resource-usage`): the production `kt_v16_k2h<2, 4, 4, 1, 1, 1>` (P3,
PL) holds 137 registers and 27,136 B of shared memory a 128-thread block: 3 blocks, 12 warps an SM (25%); `kt_v16_k2bp
<4, 1, 4, 4>` 204 registers: 2 blocks, 8 warps an SM. Its dense head is ~8 MMAs an atom; an instruction count of the
gather passes (~4,200 warp instructions a 16-atom tile) puts the measured 3.8 ns at ~18% issue efficiency, so both
kernels wait on their sender gathers at that occupancy. Launch bounds 5 / 6 (hv bits 2 / 3) spill. Probe (hv bit 21:
`k2h` bound 4 = 125 registers, no spill; `k2bp` bound 3 = 168, 8 B stack; bit 22: 5 / 4, 96-184 B stack;
`.tmp_o/v16/v16_p21.sh`, leto free, u1, both orders): `k2bp` at 3 blocks an SM reads 3.87-3.91 ns as at 2, bit 22
costs `k2` +0.8; forces identical. **Occupancy is not `k2bp`'s limit on leto** (shared-memory / LSU traffic or the
sender atomics are the next suspects); `k2h` stays at 3 blocks on the 4000 Ada (27 KB shared each against 100 KB),
so bit 21 is left for the A100 (164 KB) in v16d.

Water at 1,500 epochs (round z): K3 paths 3 **29.01 / 29.12** (two seeds; r16 29.78 / 29.29), C1 without K3 30.14 (600
epochs: 29.58 / 29.56 and 30.60): water saturates earlier than SrTiO3 (-0.5 against -0.35 / -0.4). Round e (`--ema`,
the weights' EMA decay cap, new; default 0.96 at bs 4): 0.99 / 0.995 / 0.998 / 0.999 read 7.47 / 7.52 / 7.41 / 7.47
(seed 2 at 0.99: 7.61 against 7.54): noise, the schedule's lr-final 5e-5 already averages; the default stays.
At 1,500 epochs (e5, 0.998) 7.18 / r16 7.45 against 7.14 / 7.13 without: EMA is closed.

Water round wz (600 epochs, K3 paths 3 base u4 = 29.58 / 29.56 on two seeds): **c0 2 + rc2 4.4 / ron2 3.7 27.57**
(r16 27.75; -2.0), c0 2 alone 28.52 (r16 28.68), rc2 4.4 / ron2 3.7 alone 28.58 (r16 29.60), rc 4.8 29.08 but r16
36.15 (layer 0's longer reach rounds badly), EMA 0.99 29.53 (noise). The two gains add. Layer 0 at c0 2 fills the
16 G columns that S 2 at c0 1 pads to 12 (S + C0 = 4, the shape of SrTiO3's S 3 C1), so `k1` / `k3` cost nothing
extra once the engine has an `S 2 C0 2` instance with the fold / K3 / PD 3 paths; rc2 4.4 adds layer-2 edges
(`k2` / `k2b` scale with them: (4.4 / 4.0)^3 = 1.33x the edges in a uniform liquid; to be timed).
Engine: `LOUPT_V16(2, 2, 4, 4, 3)` with with_cfg's fold / K3 / PD 3 branch and the host's `fold_shape` opened to S 2 C0 2
(`.tmp_o/v16/v16_p22.sh`, leto free, trained checkpoints, 8,8,8 replicas, both orders; ns an atom-step at 1614835, PD 3
force deviation from the trainer in brackets):

| water, K3 paths 3 | rc2 edges / atom | ns (fwd / rev) | `k0 + k0b` | `k1` | `k2` | `k2b` | `k3` | dev. | valid F (600 ep) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c0 1, rc2 4.0 (u4) | 26.3 | 26.29 / 26.54 | 3.97 | 5.44 | 4.13 | 5.56 | 7.18 | 1.3e-3 | 29.58 / 29.56 |
| c0 1, rc2 4.4 (wz1) | 35.4 | 28.98 / 29.10 | 3.98 | 5.49 | 5.05 | 7.20 | 7.25 | 1.7e-3 | 28.58 |
| c0 2, rc2 4.0 (wz2) | 26.3 | 27.24 | 4.02 | 5.57 | 4.17 | 5.64 | 7.82 | 1.5e-3 | 28.52 |
| c0 2, rc2 4.4 (wz3) | 35.4 | 29.89 / 29.90 | 4.02 | 5.61 | 5.09 | 7.32 | 7.85 | 1.7e-3 | 27.57 / 27.80 |

c0 2 is not free: `k3` +0.64 ns (its per-edge `dDs` atomics double with C0) and `k1` +0.12 (dS0 gathers); rc2 4.4 costs
`k2` +0.92 and `k2b` +1.65 (+34% edges). c0 2 + rc2 4.4 = +13.6% for -6.4% force error (two seeds); at 1,500 epochs
**26.85** (r16 27.83; c0 1 rc2 4.0: 29.01 / 29.12, -7.6%). Round wy (600 epochs): ron2 3.3 27.90 (no gain), r0 4.5 27.66
(none), c0 3 27.11 / 27.37 (S 2 + c0 3 = 5 G groups, not free), rc2 4.2 / ron2 3.5 28.25, **Cv 8 26.82** (r16 26.87,
-0.9; the V16 engine's layer 2 is Cv 4 only), layer-0 basis nb0 4 27.08 (r16 28.08, -0.6; k0 / k0b only); rc2 4.5 / 4.8
are refused (rc2 <= rc, and at rc2 = rc the switch is the layer-1 one).

**Round d: both systems are capacity-bound, not data-bound** (random nested subsets, `subset_xyz.py` seed 1, at the
full set's optimizer steps). SrTiO3 K3 paths 3: 366 frames 7.14 / 7.13, 183 7.54 (1,500 epochs on 183: 7.70), 92
8.03: about -5.5% per doubling, so twice the frames would give ~6.8. The 7.14 model's **training** error is 8.81
(r16 8.87) against 7.14 on valid: it underfits (the active-learning frames are the hard ones). Water (wz3 shape): 135
frames at 6,000 epochs 27.75, 270 at 3,000 27.46, 540 at 1,500 26.85 (+2.3% at half, +3.4% at a quarter). More labels buy little; width or new
features do. Round h screens which width buys the most per ns.

Round h (widths, 600 epochs; SrTiO3 base u1 7.48, water base wz3 / wy1 27.69): SrTiO3 H 64 7.22, H2 64 7.27, K2 16
7.37, K3 16 7.41, C 32 7.56, H 64 + H2 64 8.97 (worse); water H 64 27.21, H2 64 27.11 (r16 31.02: the wide head
rounds badly), K2 16 27.23, C 32 27.73. **No width pays**: at most -0.26 / -0.5, C 32 nothing on either. SrTiO3
underfits (train 8.81) yet no width helps, so its floor is in the features (body order, angular / radial
resolution) or in the labels' own noise, not in the widths. Water's gains so far are all information (second-hop
range and vectors, layer-0 features).

Cv 8 on the engine (new `LOUPT_V16(2, 2, 8, 4, 3)`; layer 2's Cv 4 bits refused for Cv != 4, so Cv 8 runs the
generic `kt_v16_k2` / `kt_v16_k2b` with any of `k1` / `k3`'s bits; `.tmp_o/v16/v16_p23.sh`, leto free, both orders):
wy7 (Cv 8, 26.82) 39.88 / 40.26 ns at hv 1614048 (PD 3 deviation 1.4e-3; `k2` 11.2, `k2b` 11.2) against wz3 (Cv 4,
27.57) 31.36 / 31.45 on the same generic kernels and 29.87 / 29.88 on the tuned ones (`k2` 5.1, `k2b` 7.3): **+33% for
-3.1%, rejected**; a Cv 8 port of `k2h` / `k2bp` would have to halve layer 2 to pay.

**Round n (information, 600 epochs): resolution is the limit, not width.** Water (base 27.69): **nb 8 24.38** (r16
24.69; -3.3, -12%), nb 6 26.01, Cv 8 + nb0 4 26.47, Cv 8 + nb0 4 + H 64 + K2 16 25.37. SrTiO3 (base 7.48): **lmax 3
6.71** (r16 6.74; -0.77, -10%), Cv 8 7.01, nb 8 7.20, nb 6 7.31, nb0 4 7.62. Water wants radial resolution (its O-H /
H-H / O-O shells crowd inside 3 Å), SrTiO3 angular resolution (octahedral tilts and the l = 3 components of the
perovskite cage). Both cost `k1` / `k3`: nb 8 doubles G's columns (S + C0 groups x nb), lmax 3 takes G's rows 9 ->
16. Round m tries nb 8 at 16 columns (2 groups x 8: water without layer 0, or `--l0-cs` c0 2) and confirms both seeds.

Literature, 2 Dec: FACTO (ByteDance Seed, arXiv 2611.03276) is the published design closest to this one: edges carry
only radial weights and gathers, dense mixing on atoms (factorised scalar attention `psi(q_i) . sum_j rho_ij . s_j`;
tensor-to-scalar feedback `sum_m (T U)_m (T V)_m`; geometric injection `sum_j (p_j . xi_ij) Y(r_ij)`; tensor transport
`sum_j chi_ij (W x_j) . (A_j . Y(r_ij)) M_j`), receiver-owned forward sums without atomics, BF16x3 FP32 emulation
(our PD 3 with binary16). Its smallest model runs 53.7 calls/s on 8,000 Si atoms (about 2.3 us an atom-step): a
foundation-model scale, not a new speed regime. Our B2-V layer 2 already has its terms at l = 1 (`Gvg` injection,
`Gvt` transport, `Gvl` alignment, `Gvd` feedback); FACTO's one extra is the cross-channel alignment gate
`(A_j . u) M_j` (A, M two projections of the sender's vectors), which would add Cv^2 products an edge to the kernels
that already make half the A100 step. Geodite (arXiv 2601.15492, no tensor products, 53 us an atom-step) brings
nothing at this scale.

Round m (600 epochs; water base 27.69, SrTiO3 base 7.48): water nb 8 seed 2 24.88 (confirms 24.38), nb 8 without
layer 0 (S 2 C0 0: 2 groups x 8 = G's 16 columns, the engine's present `k1` / `k3` width) 25.54 (r16 26.59), nb 8
`--l0-cs` c0 2 25.86 (r16 26.06), cs c0 4 25.02, nb 8 at rc2 4.0 25.70, **nb 12 23.86**; SrTiO3 lmax 3 seed 2 6.64
(confirms 6.71), lmax 3 + nb 8 6.47, lmax 3 + Cv 8 6.42, nb 8 cs c0 2 8.11 (SrTiO3 needs its species blocks).

nb 8 water on the engine (new `LOUPT_V16(2, 0, 4, 8, 1)` and the fold branch for S 2 C0 0 NB 8; census `v16_b24.sh`:
no spills, `k1` / `k3` 168 / 166 registers as S 2 C0 2 NB 4, `k2h` 167 with 31.7 KB shared, `k2bp<8,1,4,4>` 240;
timing `.tmp_o/v16/v16_p25.sh`, leto free, both orders): m2 (25.54) 27.46 / 28.06 ns at hv 1614835 against wz3 (27.57)
29.24 / 29.43. Dropping layer 0 saves its 4.0 ns (`k0` + `k0b`), `k3` drops 0.6 (no C0 atomics), but layer 2 at nb 8
costs +2.8 in `k2b` (9.9 against 7.1: its radial filters are per-edge SIMT work, nb x Cv per term) and +0.4 in `k2`.
Net **-1.6 ns (-5.5%) for -7.4% error**: a Pareto step over wz3. But m2's PD 3 deviation is 7.7e-3 (wz3 1.65e-3,
about 6.6 against 1.4 meV/A), and its r16 26.59 says the same: this model is rounding-sensitive. Next: layer 2 back at
nb 4 with layer 1 at nb 8 (B2-V's own radial count) to take back `k2b`'s 2.8, and a look at which rounding m2 is
sensitive to before the engine counts it.

`--nbv N` (trainer, 2 Dec): B2-V layer 2's own radial count; layer 1 keeps `--nb`. The model holds a second `Dims`
(`D2`, D with nb = nbv) that every layer-2 kernel of var 3 takes (`k_g2_fwd`, `k_m_fwd` / `bwd`, `k_w2_grad`,
`k_gv_fwd`, `k_gv_contract_fwd` / `bwd`, `k_wv_grad`, `k_edge_force2`, `k_edge_force_v`, `k_xm_gather`, `k_v_gather`);
W2 / Wvd / Wvt / Wvl / Wvg are [nbv][Cm / Cv]; checkpoints write `nbv` when it differs from nb. Float64 gradchecks
on leto pass (worst relative parameter gradient 3.3e-6 / 7.8e-7 / 2.0e-7 / 1.0e-7: water V without nbv, water nb 8 /
nbv 4, the same with K3 paths 3 at rc 4.5 / rc2 4.4, SrTiO3 nbv 6 with layer 0 c0 1). Engine: `tc_v16_go` takes
`NB2` (default NB) for `k2` / `k2h` / `k2b` / `k2bh` / `k2bp`, which read W2 / Wv* in the trainer's layout already;
instance `LOUPT_V16N(2, 0, 4, 8, 1, 4)` (water without layer 0, layer 1 at nb 8, layer 2 at nb 4); the B2-V C 32
engine refuses `--nbv`. Round nv screens it; `v16_p26.sh` times it. Job k3 (nb 8 without layer 0 at rc2 4.0 / ron2
3.3) reads 27.19 against m2's 25.54 at rc2 4.4: without layer 0 water needs the longer second hop.

Round k (600 epochs unless noted): water nb 8 without layer 0 seed 2 25.69 (r16 26.37), 1,500 epochs 25.43 (r16
**28.30**: longer training makes it more rounding-sensitive, and buys little), kappa 24 25.61, nb 12 without layer 0
25.06, rc2 4.0 27.19; SrTiO3 lmax 3 at 1,500 epochs **6.39** (best K3P3 7.14 / 7.13), lmax 3 without K3 7.61 (K3 stays),
**lmax 3 + Cv 8 + nb 8 6.05** at 600 epochs (-19% on 7.48). Round nv (600 epochs): water nb 8 / nbv 4 **26.10 / 25.96**
(r16 26.48 / 26.38; m2 nb 8 in both layers 25.54 / 25.69), nbv 6 25.80 (r16 27.34), nb 12 / nbv 4 25.39 (r16 25.72).

nbv 4 on the engine (`.tmp_o/v16/v16_p26.sh`, leto free, both orders, ns an atom-step at hv 1614835): nv1 **24.87 /
25.15** (`k2b` 7.2, as wz3's), m2 28.29 / 28.41, wz3 29.88 / 29.93. **Water's new point: 26.0 meV/A at 25.0 ns
against wz3's 27.7 at 29.9 (-6% error, -16% time).** PD 3 deviation 4.9e-3 (m2 7.7e-3, wz3 1.65e-3): about 8 meV/A
of rms difference, which would add ~1.3 meV/A in quadrature; `v16_p27.sh` looks for its source. The fold's K3 / PD 3
path takes G's 16 columns only (S + C0 groups x NB), so nb 12 (24 columns) and c0 2 at nb 8 (32) need a wider fold;
`TcShape` takes NB 4 or 8.

Where the deviation comes from (`.tmp_o/v16/v16_p27.sh`, bench frame, rms diff / rms F): G's low halves at PD 2
(533491) move nv1 only 1.63e-2 -> 1.57e-2 (m2 1.57 -> 1.36, wz3 4.3 -> 3.9e-3), the generic layer-2 kernels (1614048)
match the tuned ones exactly, PD 3 cuts it 3x (nv1 4.9e-3, nv2 9.7e-3, m2 7.7e-3, wz3 1.65e-3). On validation frames
(`v16_p28.sh`, every 3rd of 30, 648 atoms, new `v16 dev` line in meV/A, rms over components as the trainer's RMSE):

| model | valid F | PD 3 (1614835) | PD 2 (566259) | engine F at PD 3 (quadrature) |
| --- | ---: | ---: | ---: | ---: |
| wz3 (c0 2 nb 4) | 27.57 | 1.28-1.47 | 3.4-3.9 | 27.6 |
| m2 (nb 8) | 25.54 | 5.9-6.6 | 12.1-13.3 | 26.3 |
| nv1 (nb 8 / nbv 4) | 26.10 | 3.7-4.6 | 13.2-15.8 | 26.4 |
| nv2 (seed 2) | 25.96 | 7.5-8.6 | 20.8-23.8 | 27.2 |

On the engine nb 8 / nbv 4 is ~26.8 against wz3's 27.6 (-3% error at -16% time): still a Pareto step, but the
rounding takes half the gain, and differs 2x between seeds. PD 2's large deviations are the fold's rounding (C1 Wp^T
products), which `--round16` (unfolded weights) does not see. The PD 3 rest is most likely G's binary16 (bit 15:
`k3` reads G's high halves): `--g16` (trainer) rounds layer 1's G to binary16 in the forward, straight-through, so
an evaluation measures its cost on the whole validation set and training makes the model robust to it (round g).

Rounds ls / rq / g (600 epochs unless noted). SrTiO3 (base 7.48): lmax 3 + Cv 8 + nb 8 at 1,500 epochs **5.85**
(best K3P3 7.14), seed 2 6.13 (ks3 6.05), with nbv 4 6.08 (layer 2's nb 8 is free to drop), lmax 3 + nb 8 / nbv 4
6.43, lmax 3 + Cv 8 (nbv 8) 6.42, lmax 3 + nbv 8 6.63, without layer 0 11.91 (lmax 3) / 10.35 (+ Cv 8 + nb 8): SrTiO3
needs its layer 0. Weight rounding by slot (`--r16-only`, nv1): only C1 moves it (26.10 -> 26.47, all slots 26.48);
Wp, W1, Wx / W2, Wvs / Wvr, Wv*, W3 alone change nothing. `--g16` evaluations: wz3 27.57 -> 29.16, nv1 26.10 -> 27.05,
nv2 25.96 -> 27.47, m2 25.54 -> 27.20, SrTiO3 u1 7.48 -> 8.00; trained with it: water nb 8 / nbv 4 26.38 / 26.32,
SrTiO3 K3P3 7.70. These are far larger than the engine's own deviation (wz3 1.4 meV/A at PD 3), so `--g16` rounds more
than the engine does; `v16_p30.sh` benches the engine against the `--g16` trainer to settle it.

`v16_p30.sh` (leto, PD 3, validation frames): the engine's force deviation from the trainer is wz3 1.33-1.47 meV/A
against the FP32 trainer and 8.8-9.4 against the `--g16` trainer, nv1 3.7-4.6 against 7.0-7.7, SrTiO3 u1 0.59-0.78
against 2.4-3.0. `--g16` is not the engine's rounding (the engine keeps G as high and low halves in k1's forward; only
k3's recomputed A reads the high halves), so training with it only adds error: dropped. What is left of nv1's
deviation adds in quadrature to a 26 meV/A error (26.10 -> 26.4, ~1%): not worth chasing now.

Round p (600 epochs unless noted), water: nb 8 / nbv 4 at 1,500 epochs 25.52 / 25.63 (seed 2), but with FP16 weights
27.71 / 27.90 (+2.2; at 600 epochs +0.4): the long run's C1 grows more rounding-sensitive (the engine at PD 3 reads the
weights' low halves, so its deviation, not r16, is the measure; to check). + Cv 8 **25.03** (-1.07 against nv1 26.10),
+ lmax 3 25.36 (-0.74), wz3 + lmax 3 26.76 (-0.81 against 27.57). Water gains from Cv 8 and lmax 3 a few % each, SrTiO3
10% from lmax 3. Round wq queues both together (two seeds, 1,500 epochs) and weight decay 3e-4 at length.

**lmax 3 on the engine** (`.tmp_o/v16/patch_l3eng.py`, `v16_p31.sh`; 2 Dec). The trainer's features are [A0 | d_1 ..
d_L | t112 | t222] and the K3 paths read only the l 1 / 2 rows, so lmax 3 adds d_3, the l 3 rows' power spectrum through
a plain C1F[3] (P | Q, 2 n tiles), and moves the K3 columns to tiles CT + L / CT + L + 1 in kt_v16_k1 / k3. The edge
MMA already staged 16 Y columns, so the l 3 rows of G cost no edge work; kt_v16_k3's two-warp split gives lm 9-12 to
warp 0 (l 0 / 1) and 13-15 to warp 1 (l 2). Registers k1 168 / 168, k3 166 -> 176, no spills. SrTiO3 ks1 (K3P3 +
lmax 3, 1,500 epochs, 6.39) against u1 (lmax 2): deviation from the FP32 trainer 0.77-0.91 against 0.59-0.78 meV/A
(PD 3), timing on leto (free, both orders) **23.97 / 23.99 against 20.35 / 20.44 ns** (+17.6%; k1 4.64 -> 6.18, k3 5.30
-> 7.41, the rest unchanged): -10.5% force error for +17.6% time, a new point on the accurate side (A100 ~11 ns by
the k1 / k3 share; against 7.14 at ~9.4 ns). The same instance is the base for SrTiO3's Cv 8 (lmax 3 + Cv 8 600 epochs
6.42 against 6.71 / 6.64); nb 8 (5.83 with Cv 8 at 1,500 epochs) needs 32 G columns.

Third system (round sa, queued): molten LiCl-NaCl-KCl at 1,200 K from `~/loup-s-stage0/molten-salt` (216 atoms,
4 species, 152 training frames labelled by the MACE teacher; valid production2 30 frames, test production3 60; on NFS as
`data/ms`); rms F 0.50 eV/A, 12.4 edges an atom at 5.0 A (the melt is half as dense as water). Literature for scale:
short-range molten NaCl models reach ~8.5 meV/A against DFT, long-range channels ~30% less (arXiv 2606.01598); our
teacher is short-range itself, so a local student matches its physics. With 4 species the engine's 16 G columns allow
no layer 0 (4 x nb 4) or `--l0-cs` (c0 4 x nb 4, c0 2 x nb 8); round sa screens those against SrTiO3's best structure
(c0 1: 20 columns), cutoffs 5.0-6.0, one layer, lmax 3, K3 off.

Round sa (1,500 epochs, ~80 s each: 0.054 s an epoch): the melt is range-bound. Valid F at rc 5.0 / rc2 4.4 **50.1**
(seed 2 51.4; train 40.5, so it underfits), rc 5.5 / 4.8 27.1, rc 6.0 / 5.0 **16.2**; at rc 5.0 nothing else moves it
much: no layer 0 56.5, `--l0-cs` c0 4 49.2, c0 2 + nb 8 / nbv 4 46.2, lmax 3 50.8, K3 off 50.6, r0 5.0 48.7 (E 1.1-1.6
meV/atom, S ~0.3 meV/A^3 throughout). Round sb scans rc 6.5-8.0, rc2 5.0-6.0, layer 0's r0 6.0, the engine's 16-column
layouts at rc 7 and one layer at rc 8.

Round sb (1,500 epochs): layer 1 saturates at rc 6 (6.0 / rc2 5.0 16.2, 6.5 16.8, 7.0 17.6, 7.5 / 5.5 17.4), layer 2's
range helps (rc 7 / rc2 6.0 **14.6**), radial resolution helps at range (rc 7 nb 8 / nbv 4 **14.0**), layer 0 matters
(rc 7 without it 20.2, `--l0-cs` c0 4 17.9, r0 6.0 16.9 against 17.6); rc 8 / rc2 6 18.4 (nb 4 spread thin). rc2 = rc
needs --ron2 = --ron (0) and the one-layer runs need rc2 >= rc: sb4 / sb11 / sb12 died at the start (rerun as sc12-14).
Round sc combines rc 7 / rc2 6 with nb 8 and tries the engine's 16-column layouts at that range (`--l0-cs` c0 2 x nb 8,
c0 4 x nb 4, no layer 0).

Engine on the salt (`v16_p32.sh`, instance S 4 c0 0 nb 4, leto, both orders): rc 5.0 / rc2 4.4 13.20 / 13.23 ns, rc 6.0
/ 5.0 15.89, rc 7.0 / 5.0 19.00 / 19.12, rc 7.0 / 6.0 21.77 (deviation 0.33 meV/A at rc 5 on sa4; at larger rc sa4's
rc-5 weights give nonsense forces, frel stays ~1e-3, so these are timings only). The melt at rc 7 costs what SrTiO3
costs at rc 4.3.

Water on the engine (`v16_p32.sh`): lmax 3 (p3, 25.36) 29.70 / 29.84 against nv1 24.80 / 24.95 ns (+20%; k1 5.47 ->
7.33, k3 7.06 -> 10.15) for -2.8% error: **not worth it for water**. The production layer-2 bits (k2h / k2bp) are Cv 4
only, so Cv 8 runs on hv 1614048 (generic layer 2): `v16_p33.sh`. Engine deviation grows with training: p1 (1,500
epochs) 6.3-7.2 meV/A against nv1's 3.7-4.6 (lmax 3 p3 3.3-3.8), as the FP16-weight error did (+2.2 against +0.4).
Round wq (water): lmax 3 + Cv 8 24.47 / 24.52 (seed 2), at 1,500 epochs 24.22 (FP16 weights 27.60); Cv 8 at 1,500
epochs 24.86 (26.15); weight decay 3e-4 at 1,500 epochs 25.49 (27.02, gap +1.5 against +2.2): the long runs gain ~1
meV/A in the trainer and lose it again in rounding. Suspect: k3's P / Q recomputed from G rounded to one binary16
(OPT 32), the operation `--g16` showed C1 to be sensitive to; `patch_pd3g.py` adds PD 3 with G's low halves kept (hv
1582067), `v16_p33.sh` measures deviation and cost.

**`v16_p33.sh`: G's low halves kept for k3 make the engine exact.** Deviation from the FP32 trainer at hv 1582067
(PD 3, bit 15 off) against 1614835: water nv1 0.08 against 3.66-4.60 meV/A, p1 (1,500 epochs) 0.17-0.19 against
6.29-7.20, Cv 8 p5 / wq5 / wq3 (lmax 3) 0.08-0.09 against 4.1-6.2 (generic layer 2, 1581280 / 1614048), SrTiO3 u1 /
ks1 0.05-0.06 against 0.68-0.87; frel 1e-4 against 5e-3. The whole PD 3 residual was k3's P / Q from G rounded to one
binary16, and C1's sensitivity to it grows with training. Cost (leto, both orders): water 25.42 / 25.63 against 24.71
/ 24.94 ns (+2.8%; k1 +0.5, k3 +0.15), SrTiO3 21.86 / 21.89 against 20.27 / 20.38 (+7.6%; k1 +0.9, k3 +0.7). Water
takes it (the effective error of every water model drops by ~0.3-0.9 meV/A, and length pays again: p1 25.52 reaches the
engine instead of ~26.4); SrTiO3 does not (0.7 meV/A on 7.1 is 0.5% in quadrature). Round wl trains water to 3,000
epochs. Water at Cv 8 on the generic layer-2 kernels: 34.96 / 35.07 against nv1 on the same kernels 26.38 / 26.53
(+32%; k2 5.7 -> 11.1, k2b 8.2 -> 11.1) for -4%: not worth it without Cv 8 versions of k2h / k2bp, and even then a
poor trade.

Round sc (molten salt, 1,500 epochs, rc 7 / rc2 6 / ron2 5.2 unless named; valid F in meV/A, FP16 weights in
brackets): nb 8 / nbv 4 with c0 1 (40 G columns) 9.95 (rc 6.5 10.56); the engine's 16-column layouts: `--l0-cs` c0 2
x nb 8 / nbv 4 **9.75** (10.18; seed 2 9.97), c0 4 x nb 4 15.74, no layer 0 x nb 4 15.71 (nb 8 is what the melt needs,
not layer 0's columns); on the c0 2 x nb 8 layout nbv 8 9.54 (9.69), Cv 8 **9.39** (9.62), rc 6 / rc2 5.95 10.11,
rc2 6.5 10.40; r0 6.0 died at the start (r0 must differ from rc2 with the flat-top switch). One layer: rc 8 31.7, rc 6
29.0; nb 4 / c0 1 at rc 6 / rc2 5.95 11.82. E ~0.24 meV/atom, S 0.03-0.04 meV/A^3 throughout (summ.py prints both x
1,000).

`--rc-ang` (`.tmp_o/v16/patch_rcang.py`; binary `loupt_f32_rca`, a superset of `loupt_f32_nbv`): `edge_geo` multiplies
layer 1's l >= 1 harmonics by a C2 switch from `--ron-ang` (default rc_ang - 0.6) to `--rc-ang`, with the gradient's
Y s' u term; keyed by layer 1's cutoff like the flat-top switch, so it needs rc2 < rc; the --bench engines refuse it.
float64 gradchecks on leto (`gc_rcang.sh`): water with K3 paths 3, the salt's `--l0-cs` layout, SrTiO3 at lmax 3 all
pass (worst relative 4.2e-7). Round ra screens it.

Round ra (salt, the c0 2 x nb 8 layout at rc 7 / rc2 6, 1,500 epochs; without the switch 9.75, seed 2 9.97): rc-ang
6.0 9.87 (angular edges 62% of 34.7), 5.5 **10.45** (seed 2 10.35; 48%), 5.0 11.07 (36%; ron-ang 4.0 11.45, nbv 8
10.85, rc 8 11.40), 4.5 12.59. The far shell's angular part carries information: rc-ang 5.5 costs 6% of the error
while rc 6 / rc2 5.95 without the switch (sc6) costs 4% and needs no new engine path, and rc-ang 6.0's saving (38% of
layer 1's edges onto a radial-only path, at best ~3 ns of 25.3) roughly matches what rc 6 saves outright. **Rejected
before any engine work.** Train / valid on sc3: 8.45 / 9.75 meV/A (gap 15%): the salt student is capacity- and
range-bound more than data-bound.

Round sd (salt, the c0 2 x nb 8 layout, 1,500 epochs unless named; seed spread on rc 7 / 6 is 9.75-9.97): 3,000
epochs 9.86 (length buys nothing on the melt); nbv 8 at 3,000 epochs 9.58, seed 2 at 1,500 10.04 (with sc9's 9.54:
within the seed spread); lmax 3 **9.35**; K3 off 10.22; rc 6.0 / rc2 5.5 11.81 (layer 2 needs its 6 A); **rc 6.5 /
rc2 6.0 9.83** (layer 1 saturates by 6.5 once rc2 is 6: 27.8 edges an atom against 34.7); r0 5.0 9.73. Water with
`--rc-ang` (round ra, nb 8 / nbv 4, 1,500 epochs, against p1 25.52): 4.0 26.43, 3.5 27.13, rejected there too.
`v16_p35.sh` (leto free, both orders, PD 3 with G's high halves, deviation 0.31-0.67 meV/A): rc 7 / 6 24.99 / 25.49 ns
(9.75), **rc 6.5 / 6 22.23 / 22.49** (9.83: -11% time, same error; k1 5.0 -> 4.1, k3 9.3 -> 7.6), **rc 6 / 5.95 20.71 /
20.82** (10.11: -17% for +4%), K3 off at rc 7 / 6 24.54 / 24.54 (10.22: dominated; K3 costs 0.4 ns for 5%). On the A100
(leto's tensor-core kernels run 2.4-2.9x slower) rc 6.5 / 6 should land near 8-9 ns. Round se seeds the cheap ranges;
round sf trains them on 3.6x the data.

Round se (152 frames, c0 2 x nb 8): rc 6.5 / 6 over three seeds 9.83 / 10.04 / 9.82 (mean 9.90 against rc 7 / 6's
9.86), rc 6 / 5.95 10.11 / 10.19, rc 6.25 / 6 9.82, rc 6.5 / rc2 6.25 9.82, ron2 4.8 9.71, 5.5 10.00, **lmax 3 at rc 6.5
9.09**. Round sf: the salt folder holds 400 more teacher frames of the training replicas (transport0 / 1, split=train,
1,200 K, mh1-omat; replicas 2 / 3 are valid / test), so `data/ms/train_big.xyz` = 552 frames, valid / test unchanged.
600 epochs (2.2x the frame visits of 1,500 on 152): rc 6.5 / 6 **8.87** (seed 2 9.05; 1,200 epochs 8.79), rc 7 / 6
8.84, **lmax 3 8.38**, nbv 8 8.65, K3 off 9.40, rc 6 / 5.95 9.25. Data is the salt's largest single lever (-10% at no
inference cost); lmax 3 holds its -6 to -8% on the larger set (SrTiO3 -10.5%, water -2.8%), nbv 8 now -3.5%.
`patch_inst3.py` adds the engine instances (3, 0, 2, 4, 8, 3, 4) and (2, 0, 2, 4, 8, 3, 8) to price both; round sg
tries the radial warp, the recipe on 552 frames and lmax 3 seeds.

`v16_p36.sh` (leto free, both orders, rc 6.5 / 6, the 552-frame checkpoints; deviation at G's high halves 0.38-0.53, low
halves 0.05 meV/A): lmax 2 22.10 / 22.45 ns, **lmax 3 25.15 / 25.41** (+13.5%; k1 4.0 -> 5.5, k3 7.5 -> 9.2; smem 17,440
-> 26,656 B), nbv 8 24.46 / 24.54 (+10%; k2b 5.4 -> 7.3). Round sg (552 frames, 600 epochs, against 8.87 / 9.05): lmax
3 seed 2 **8.26** (8.38 seed 1), lmax 3 + nbv 8 8.05, lmax 3 at rc 6 / 5.95 8.51, warp 1 9.29, warp 2 9.41 (the salt's
warp 0 stays), rc 6.25 9.09, ron2 4.8 8.96, lr-peak 0.005 9.00, bs 8 9.01, w-stress 10 9.01. **Salt frontier on leto
(552 frames): rc 6 / 5.95 20.8 ns 9.25; rc 6.5 / 6 22.3 ns 8.96; rc 6 / 5.95 lmax 3 ~23.7 ns (est.) 8.51; rc 6.5 / 6
lmax 3 25.3 ns 8.32**; nbv 8 is dominated by lmax 3 (+10% for -3.5% against +13.5% for -7%). lmax 3's shared memory
leaves sm_89 3 blocks a SM (100 KB) where its registers allow 6; the A100 (164 KB) is register-bound at both lmax, so
leto may overstate lmax 3's cost: `v16_p37.sh` pads lmax 2's shared memory to lmax 3's (`LOUPT_V16_SMEM_PAD`,
`patch_smempad.py`) to measure that share.

`v16_p37b.sh` (leto free, both orders, salt rc 6.5 / 6, 552-frame checkpoints; the pad also enters k1 / k3's
`cudaFuncAttributeMaxDynamicSharedMemorySize`, which the first try missed): lmax 2 unpadded 21.85 / 22.22 ns (5 blocks a
SM), +4,608 B 22.38 / 22.57 (4 blocks, +2.0%), +9,216 B = lmax 3's 26,656 B 23.40 / 23.47 (3 blocks, +6.4%), lmax 3 25.02
/ 25.10 (+13.8%; `v16_p37.sh`). **Half of lmax 3's cost on leto (1.4 of 3.0 ns) is occupancy lost to shared memory**,
the extra work is +7.3%. On the A100 (164 KB a SM) shared memory does not bind at either lmax, so lmax 3 should cost
there ~+7% plus whatever its registers take (k3 176 against 166 registers on SrTiO3: at 64 threads a block 5 against
6 blocks a SM if sm_80 matches). Seeds (round sh): SrTiO3 lmax 3 at 1,500 epochs
6.39 / 6.44 / 6.41 (lmax 2 7.14 / 7.13: -10%); salt (552 frames) rc 6 / 5.95 lmax 2 9.25 / 9.30, lmax 3 8.51 / 8.37;
rc 6.5 / 6 lmax 2 8.87 / 9.05 / 8.97, lmax 3 8.38 / 8.26 / 8.20.

sm_80 census (leto CPU, `loupt_sp.cu` -c -arch=sm_80, 15 min; `cuobjdump --dump-resource-usage`), the production
instances (NW 2, PE 3, PD 3, TW 2; OPT 483 = PD 3 with G's high halves and K3 paths 3, 451 = G's low halves kept), no
spills anywhere:

| instance | OPT 483 k1 / k3 | OPT 451 k1 / k3 | A100 blocks a SM (64 threads), 483 |
| --- | ---: | ---: | --- |
| SrTiO3 (S 3 C0 1 NB 4) lmax 2 | 168 / 166 | 149 / 168 | 6 / 6 |
| SrTiO3 lmax 3 | 168 / **172** | **188** / 168 | 6 / **5** |
| salt (S 0 C0 2 NB 8) lmax 2 | 168 / 165 | 149 / 168 | 6 / 6 |
| salt lmax 3 | 168 / **172** | **188** / 168 | 6 / **5** |

On the A100 (and H200: 64K registers, 64 threads a block, cap 170 for 6 blocks) lmax 3's k3 loses a block to its
registers, where shared memory still allows 6 ((26,656 + 1,024 reserved) x 6 = 166,080 B of 167,936).
`LOUPT_K3_MINB` (`.tmp_o/v16/patch_k3minb.py`, compile-time, default 1: no change) gives k3's NW 2 instances
`__launch_bounds__(64, LOUPT_K3_MINB)`; with 6 every k3 instance compiles to 168 registers, STACK 0 (leto sm_80 census,
14.5 min). The A100 bundle `.tmp_o/modal_v16e` builds both and times SrTiO3 lmax 2 / 3 and the salt's lmax 3 on each
(launch held for the owner's OK). k1 at lmax 3 with G's low halves (188: 5 blocks) matters only for water, which stays
at lmax 2.

Round wl (water, nb 8 / nbv 4, G's low halves now exact in the engine): 3,000 epochs 25.42 (seed 2 25.14) against
1,500 epochs 25.52 (p1); nbv 2 at 1,500 epochs 26.26, at 3,000 25.98; lr-final 3e-5 at 3,000 25.60. Length buys ~1%
on water at no inference cost.

Engine on the salt's layouts (`.tmp_o/v16/v16_p34.sh`, `patch_cs_fold.py`: the fold / K3 / PD 3 path for `--l0-cs`,
template S 0 with c0 x nb = 16, instance (2, 0, 2, 4, 8, 3, 4); leto free, both orders, rc 7 / rc2 6): c0 2 x nb 8
(sc3) **25.34 / 25.68 ns** with G's high halves (deviation from the FP32 trainer 0.57-0.67 meV/A) or 26.13 / 26.39
with the low halves (0.05-0.07); c0 4 x nb 4 27.84 / 28.03 (0.13-0.14); no layer 0 21.62 / 21.61 (0.21-0.25). The
salt's frontier on leto: 9.75 meV/A (rms F 0.50 eV/A, so 2%) at ~25.5 ns, 15.7 at 21.6 ns; the melt at rc 7 costs
what water costs. Round sd runs the c0 2 x nb 8 layout to 3,000 epochs (also with nbv 8), lmax 3, K3 off, rc 6.0 /
5.5 and 6.5 / 6.0, layer 0's r0 5.0.

nbv 2 on the engine (`.tmp_o/v16/v16_p29.sh`, leto free, both orders, PD 3): SrTiO3 nvs2 19.88 against u1 20.20 ns
(`k2b` 3.84 -> 3.52; error 7.54 against 7.48, deviation 1.13 against 0.74 meV/A on the bench frame); water nv6 (nbv 2,
26.54) 23.99 / 24.07 against nv1 (nbv 4) 25.13 (`k2b` 7.3 -> 6.5, `k2` 5.1 -> 4.8): -4.4% time for +2% error, another
point on the frontier, not a clear win.

Literature, 2 Dec (second pass): triplet envelope functions (arXiv 2602.02228) multiply each edge by a MEAM-style
screening product over common neighbours and drop screened edges (2x inference on 6 A water); here they would prune
the second-hop edges layer 2 needs for water (rc2 4.4 beats 4.0 by 1.7 meV/A), so not adopted. Edge Cluster Expansion
with radial rotary attention (arXiv 2607.10664) is a foundation-scale design (ps/day on an A800), nothing at this scale.
Third pass (2 Dec, evening): FlashCart (arXiv 2610.06409) writes the tensor products in Cartesian STF components and
fuses them receiver-sorted in Triton, with no atomics and no edge-message tensor; that is the engine's layout already, and
at rank 3 its op count ties sparse Clebsch-Gordan (609 against 615); its smallest models run at ~8 us/atom on a
Blackwell card, three orders of magnitude off this scale. TrimSO(2) (arXiv 2610.20029) fuses SO(2) convolutions'
rotations into gather / reduce for training at C 128; nothing for inference at C 16. Molten-salt MLIP papers (FLiNaK MTP
at 5.5 A, NeuralIL) find local models adequate for dense melts, which matches round sb / sc: range in layer 2 and radial
resolution, not long-range terms. Idea taken from the salt's edge counts instead: `--rc-ang` (round ra) keeps layer 1's
l >= 1 harmonics inside a shorter radius, so the far shell would need only a radial-only engine path.
Fourth pass (2 Dec, night): FACTO (arXiv 2611.03276, ByteDance) keeps learned state and channel mixing on atoms, with
factorised scalar attention (psi(q_i) * sum_j rho_ij * s_j, s_j = psi(k_j) v_j formed once an atom), tensor-to-scalar
dot-product feedback, geometric tensor injection and scalar-weighted tensor transport, receiver-owned register
accumulation without atomics and BF16x3 GEMMs; that is this engine's layout (K2 / K3, receiver tiles, PD 3), and its
smallest model (FACTO-OAM-S) runs ~150 calls/s on 1,000 Si atoms (~6.7 us an atom). Geodite (arXiv 2601.15492, inner
products of steerable features instead of CG products, 192 channels, 4 layers) runs 53 us an atom on an A100. Nothing
new at this scale; distillation papers (SevenNet-Nano 2604.10887, Hessian distillation 2501.09009) stay at us an atom.

**Fourth system: a dense metal (2 Dec).** NbMoTaW, the bcc refractory high-entropy alloy (a classic MLIP benchmark:
SNAP, MTP), labelled by the salt's teacher (MH-1 omat_pbe) with `.tmp_o/hea/gen_hea.py`: teacher lattice constant 3.2348 A
(scan of replica 0's occupation, zero pressure; PBE's, above experiment's ~3.21); replicas = random near-equiatomic
occupations of a 5 x 5 x 5 bcc cell (250 atoms, seeds 1000 + r), each at a0 x 0.985 / 1 / 1.015 (+-13 GPa) and 300 / 1200
/ 2400 K, ASE Langevin 2 fs, friction 0.02 / fs, 400 steps burn-in, 10 frames 50 steps apart, labels in float64 (energy,
forces, stress as the salt's REF_* keys; on the salt's m00 frame this calculator reproduces REF_stress / REF_energy to
5e-6 eV, so the conventions agree). Replicas 0-3 train (360 frames), 4 valid (90), 5 test (90); rms F 1.23 eV/A; NFS
`data/hea` (+ valid split by temperature). Local 5060 Ti under `local_gpu.py`, 15 reservations of ~3 min (cuEquivariance
on the float32 MD calculator: 61 s a trajectory against 128 s).

Round hm (600 epochs, the salt's layout `--l0-cs 1 --l0-c 2 --nb 8 --nbv 4`, lmax 2 unless named, valid F meV/A; bcc
shells 2.80 (8), 3.235 (6), 4.57 (12), 5.36 (24), 5.60 (8): 26 edges an atom to 5.2 A, 47 at 5.5, 58 at 6.0): rc 5.0 /
rc2 4.6 **74.9** (train 66.7), 5.2 76.9, 5.5 77.6, 6.0 80.7: range does not help a metal. At rc 5.5: **lmax 3 62.9 (-19%,
train 55.1)**, no layer 0 97.3 (+25%), K3 off 82.7 (+7%), 1,500 epochs 75.9 (-2%); layer 2 over the first two shells
(rc 5.0 / rc2 3.6) 77.3 (+3%). The metal is the hardest of the four relative to its forces (6% of rms F against the
salt's 1.7%) and capacity-bound in angle and body order (lmax 3, layer 0 and K3 each matter more than anywhere else), as
bcc transition metals' directional d bonding suggests; training length is saturated.

Round hn (lmax 3, rc 5.0 / rc2 4.6 / ron2 3.9 unless named; valid F, train F): **61.4 / 61.1 (seed 2), train 53.9**; rc
4.6 62.4, rc 4.4 63.3; layer 2 over two shells (rc2 3.6) 62.2 (+1.3%, a cheaper layer 2); nbv 8 60.9 (-0.9%), Cv 8 60.1
(-2.2%, train 51.7); warp 1 62.3; layer 0 to r0 4.8 61.5; c0 4 x nb 4 68.9 (+12%); lmax 2 + nbv 8 73.4. **Half the data
(180 frames) 67.8 (+10%; train 52.7)**: data is the larger lever left, as on the salt. By temperature (hn1): 300 K 27.5,
1200 K 49.7, 2400 K 90.0 meV/A. The engine-compatible capacity levers give 1-2% each; lmax 4 (trainer `kMaxLM` 16,
`sh_poly` and the invariant paths stop at l 3; an engine L 4 tile would need ~41 KB of shared memory) waits for the
data's answer.

The engine on leto (`v16_p38.sh`, the salt's instances, ns/atom-step at 5,5,5 / 8,8,8 replicas, both orders): hm1 (lmax 2)
20.97 / 21.36 and 23.50 / 23.56; hn1 (lmax 3) 24.45 / 24.71 and 27.42 / 27.49; **hn3 (lmax 3, two-shell layer 2, 14
layer-2 edges an atom against 25) 21.59 / 21.68 and 24.62 / 24.69**; hn9 (lmax 2, nbv 8) 23.76 / 23.86; the salt's sf1
22.69 at 5,5,5 for reference; deviation from the FP32 trainer 1.0-2.1 meV/A with G's high halves, 0.11-0.27 with the low.
hn3 is the metal's frontier point: -17% error against lmax 2 for +2-5% time.

Round ho (lmax 3, rc 5.0 / rc2 4.6): **Cv 8 + nbv 8 58.9** (best), rc2 3.6 + Cv 8 60.9, 1,500 epochs 61.4, batch 2 61.1.
Round hp on that layout: seed 2 **58.2** (so ~58.5), layer 0 at nb0 4 59.4 (the base with nb0 4 61.2), r0 3.6 58.6:
layer 0's basis and range are saturated. Cv 8 runs layer 2 on the generic `kt_v16_k2` / `k2b` kernels: its variants
drop the Cv 4-only bits (787: 1614835 -> 1614048, 1582067 -> 1581280); the S 0 C0 2 lmax 3 instances at Cv 8 / nbv 8 /
both are in `loupt.cu` (dev on leto: ho1 0.76 / 0.08 meV/A). Leto timing of these (`v16_p39.sh`, with hn1 on the generic
kernels for the path's own price), the fourth A100 job (`.tmp_o/modal_v16e`, the owner's yes of 2 Dec: every system's
frontier points with the metal's hm1 / hn1 / hn3 / ho1), round hq (trainer-only oracles: H 64, K2 16, C 32, Cm 32, H2
64, K3 16, k3 paths 4 / 1 on the best layout: which width the metal lacks beyond the engine's v16 layout) and the
720-frame data round are running.

Fifth literature pass (2 Dec): an April 2026 NEP-against-GRACE comparison on multicomponent alloys (arXiv 2604.01642)
finds GRACE slightly more accurate and NEP ~60x faster; tabGAP's embedded-atom density term (arXiv 2203.08458 and its
sequel) was 4x faster than its 2+3-body form and more accurate, most for liquids. Layer 0 is our counterpart (the
metal's largest single lever) and round hp found it saturated at nb0 3.

**Leto, the metal's capacity levers (`v16_p39.sh`, loupt_v16f, ns/atom-step at 5,5,5 / 8,8,8, means of both orders;
valid F at 360 frames):** hn3 (rc2 3.6) 21.5 / 24.5 (62.2); hn1 (base) 24.4 / 27.4 (61.4); hn1 on the generic layer-2
kernels 26.0 / 29.3; hn4 (nbv 8) 26.9 / 29.5 (60.9); ho2 (rc2 3.6 + Cv 8) 27.5 / 31.1 (60.9); hn5 (Cv 8) 32.1 / 35.4
(60.1); ho1 (Cv 8 + nbv 8) 34.0 / 37.2 (58.5). Cv 8 doubles layer 2 (k2 + k2b 9.6 -> 18.6 ns), 1.6 of it the generic
path. Deviation from the FP32 trainer 0.76-2.05 meV/A (G high halves), 0.08-0.26 (low).

**Fourth A100 job (Modal `fifth`, A100-SXM4-80GB, $0.54, `.tmp_o/modal_v16e/results/20261202-101035/out/v16e.log`;
both orders within 0.1%; ns/atom-step, the default build / the `LOUPT_K3_MINB=6` build):**

| system | point | default | k3 capped |
| --- | --- | ---: | ---: |
| SrTiO3 | u3 (lmax 2) | 10.45 | **10.00** |
| SrTiO3 | ks1 (lmax 3, 6.39) | 10.95 | 10.59 |
| SrTiO3 | u3 + lmax 3's shared memory | 10.49 | |
| water | wl1 (G low / high halves) | 15.23 / 15.15 | |
| salt | sf8 (rc 6 / 5.95) | 12.22 | |
| salt | sg5 (rc 6, lmax 3) | 12.81 | 12.46 |
| salt | sf1 (rc 6.5 / 6) | 12.82 | |
| salt | sf4 (rc 6.5 / 6, lmax 3) | 13.52 | 13.08 |
| metal | hm1 (lmax 2: 74.9, 720 frames 71.4) | 12.47 | |
| metal | hn1 (lmax 3: 61.4, 720 frames 58.6) | 13.05 | 12.67 |
| metal | hn3 (rc2 3.6: 62.2, 720 frames 59.3) | 11.28 | **10.89** |
| metal | ho1 (Cv 8 + nbv 8: 58.5, 720 frames 55.3) | 18.52 | 18.14 |
| metal | hn1 on the generic layer-2 kernels | 14.38 | |

Deviations as on leto (G high halves 0.31-2.12 meV/A, low 0.05-0.26; water 7.0-7.3 / 0.15), identical on the capped
build. **The k3 cap (`__launch_bounds__(64, 6)` on the NW 2 instances, k3 at 168 registers) is 2.0-4.3% faster on
every point, lmax 2 included, and changes no deviation: adopt it for sm_80** (leto's sm_89 still to be timed). The
metal on the A100: hn3 at 10.9 ns is the frontier point; Cv 8 costs +66% here (+40% on leto) for -6%, so it stays off
the engine path; the generic layer-2 kernels cost +10% on the A100. Every system now runs at 10-15 ns/atom-step on an
A100 with one engine.

**Round hq (trainer-only width oracles on Cv 8 + nbv 8, ~58.5):** H 64 60.8, K2 16 58.2, C 32 58.0, Cm 32 59.1, H2 64
59.4, K3 16 58.6, k3 paths 4 59.4, k3 paths 1 59.3: **no width helps** (the metal is not width-bound). **Round hr (720
frames, 600 epochs):** Cv 8 + nbv 8 55.5 / 55.2 (seed 2), lmax 3 base 58.6, rc2 3.6 59.3, rc2 3.6 + Cv 8 56.5, lmax 2
71.4: twice the data -4.6 to -7.2% (half the data had cost +10%), so data saturates too; by temperature (hr1) 24.8 /
45.1 / 81.2 meV/A at 300 / 1200 / 2400 K. Relative to the teacher's rms force per temperature (0.60 / 1.21 / 1.66 eV/A)
the error is flat, 4.1-5.4%: no hot-frame failure, an expressivity floor. The one lever that moved the metal was angular
order (lmax 2 -> 3: -18%); cubic environments have no l 1-3 bond-order invariants and l 4 is the first (Steinhardt's
Q4), so the next oracle is **lmax 4** (`patch_maxl4.py`: `-DLOUPT_MAXL=4` trainer builds with l 4's power spectrum, the
K3 paths unchanged; the harmonics checked by `check_y4.py`; float64 gradchecks `gc_l4.sh`).

**lmax 4 (2 Dec).** `patch_maxl4.py`: `LOUPT_MAXL` (3 default, 4 for trainer builds with `-DLOUPT_NO_TC`; an `#error`
guards the engine sections), `kNL` / `kMaxLM` from it, the trainer's per-l arrays sized `[kNL]`, `l_of` to l 4, sh_poly's
l 4 rows (real Y_4m x sqrt(4 pi), homogeneous of degree 4 as edge_geo's Euler-theorem gradient needs; `check_y4.py`:
sum_m Y^2 = 9, orthonormal, power spectrum rotation-invariant to 1e-16). Leto (`gc_l4.sh`): float64 gradchecks PASS at
lmax 4 on the metal (worst relative 2.2e-6), water (2.7e-6), SrTiO3 (6.4e-9) and at lmax 3 on the same build (3.3e-8);
the default build of the patched source and the lmax 4 build at lmax 3 train as bin/loupt_f32_rca within its run-to-run
spread (atomics: the same binary 144.0 / 146.2 valid F on a 30-epoch check), and hs5 (hr2 on the lmax 4 binary) 58.56
against 58.61. Round hs (bin/loupt_f32_l4, valid F meV/A, against lmax 3): **metal** 720 frames base 55.6 (58.6, -5.1%),
two-shell layer 2 **55.8 (59.3, -5.8%)**, Cv 8 + nbv 8 **53.0** (55.3; by temperature 23.8 / 43.5 / 77.2), 360 frames
59.0 (61.4); **SrTiO3** 6.91 (6.71 / 6.64: worse); **salt** 8.30 (8.38); **water** 25.20 (25.25). lmax 4 is a metal lever
only: the two-shell layer 2 at lmax 4 matches Cv 8 + nbv 8 at lmax 3 (18.1 ns on the A100). The engine holds 16 Y columns
(`stage_edge_v16`, one m tile of G, `v16_owns_lm`); 25 need a second tile and ~38 KB a tile (4 blocks an SM on the A100
against 6): estimated +20-25% on the A100 for the metal's -6%. Held.

**k3 cap default.** Leto sm_89 (`v16_p40.sh`, both orders): `LOUPT_K3_MINB=6` costs lmax 3's k3 +3-6% there (u3 -0.6%,
ks1 +1.3%, sf4 +1.8%, hn1 +1.6%, hn3 +1.9% in total), since sm_89 holds lmax 3 at 3 blocks by shared memory. The default
is now 6 on `__CUDA_ARCH__ == 800` only, 1 elsewhere (`loupt_tc_v16.cuh`); the sm_80 census of the default build
(`c80def.sh`): every k3 NW 2 instance at 168 registers, no stack.

**Why the metal trails the teacher (2 Dec).** At 720 frames the lmax 3 base fits its own training set only to 54.7 meV/A
(valid 58.6; 540K force labels for 10.8K parameters): it underfits, and no width helps (round hq), so the limit is the
functional form. Learning curve 67.8 / 61.4 / 58.6 at 180 / 360 / 720 frames: a three-point fit a + b N^-alpha levels at
~56 (alpha 1.2). What moved the metal is angular order and body order only (lmax 2 -> 3 -18%, 3 -> 4 -5%, layer 0 off +25%,
K3 off +7%); the student's invariants are power spectra (pairs of neighbours) plus K3's l <= 2 triples, the teacher
(MH-1: 512 node channels, two equivariant layers with higher-order products) much more. Round ht checks the recipe (never
tuned on the metal: weight decay 0 / 5e-5, lr peak 0.005 / 0.02, nb 12, weight decay 0 at 1,500 epochs); the
architectural candidate is higher-body-order invariants on layer 1's densities (ACE B-basis / MTP-style contractions with
l 1-3), per-atom work beside the engine's edge pass.

**Round ht: the recipe is not the floor (2 Dec).** On the hr2 base (lmax 3, 720 frames, valid 58.6): weight decay 0 59.0,
5e-5 58.2; lr peak 0.005 59.1, 0.02 58.0; nb 12 57.7 (+2K parameters, trainer-only). Every point within -1.5% / +0.9%, about
the seed spread (hr1 / hr6 55.5 / 55.2). ht6 (weight decay 0, 1,500 epochs) 57.6 (-1.8%): length is not the floor either.

**`--k3g`: generic Gaunt triple products (2 Dec, trainer only, `patch_k3g.py`).** `--k3g 123:8,233:8,...` adds per path K
new columns to `PQ_l1`, `PQ_l2`, `PQ_l3` (each slot its own projection) and K invariants `t_k = sum G(l1 a, l2 b, l3 c)
P_a Q_b R_c`. G is the Gaunt table of the trainer's own harmonics: `sh_poly` evaluated on the device at a 16 x 32
Gauss-Legendre / equal-phi grid (exact to degree 15), averaged over the sphere, entries above 1e-12 in constant memory
(`c_gval`, `c_gidx`); the setup checks the grid's orthonormality of the harmonics. Forward and reverse (with the dual
half) in `k_feat_fwd` / `k_feat_bwd`, one thread per (atom, column) owning its P, Q, R columns. `--gradcheck` now also
compares frame 0's energy with that of the frame under a fixed rotation (positions and cell). `--bench` refuses `--k3g`.
At lmax 3 the new couplings are (1 2 3) and (2 3 3) (K3 has (1 1 2) and (2 2 2) only); at lmax 4 (1 3 4), (2 2 4),
(3 3 4), (2 4 4), (4 4 4). Round hu screens them (`bin/loupt_f32_k3g`, LOUPT_MAXL 4, no TC).

**Optimizers (2 Dec, owner: Muon might rank differently on the metal; SOAP-Muon, PSGD-Kron, SOAP -> L-BFGS suggested).**
Every SOAP matrix of the metal layouts has its smaller side <= 32 (12 matrices), so `soap_max_dim` 128 never leaves a
side unpreconditioned. Three trainer options (no change to the default path):
- `--opt muon` (`patch_muon.py`): the SOAP matrices get Nesterov momentum (`--muon-b`, 0.95) of the clipped gradient,
  normalised, five quintic Newton-Schulz steps (3.4445, -4.7750, 2.0315), Moonlight's scale 0.2 sqrt(max(rows, cols)) so
  that the learning rates carry over, decoupled weight decay, the weights' EMA; one CTA per matrix (`k_muon`). The rest
  stays cautious Adam. 30-epoch smoke on the metal (40 frames): loss 1.04 against SOAP's 1.08 at lr 0.01, 0.94 at 0.02.
- `--opt soapmuon` (`patch_soapmuon.py`): SOAP's update (Adam in the Kronecker eigenbasis, rotated back) is stored in
  `dir` (`SoapMat.to_dir`, `lrsk_full_soap.cuh`; zero in the lrsk trainer) and orthogonalised by `k_muon(from_dir)` before
  it is applied. arXiv 2607.02499 (NequIP / Allegro on water and CDP): SOAP and SOAP-Muon best, Muon alone partial.
- `--polish N` (`patch_polish.py`): after the run, N full-batch L-BFGS iterations (memory `--polish-m` 20, Armijo
  backtracking, first step at most 1e-3 per parameter) on the tail's loss (we 4000) from the EMA weights, masked slots
  held; one pass over the 720 metal frames is ~0.4 s. Smoke: tail loss 1.107 -> 1.084 in 60 iterations (SOAP), Muon lr
  0.02 + polish 0.901 -> 0.845 (train F 91.8, valid 142.1 against the SOAP base's 103.6 / 146.3 at 40 frames).
- `--opt kron` (`patch_kron.py`): PSGD-Kron in the whitening form of kron.py, one CTA per matrix (oriented m <= n,
  n <= 256): upper-triangular Ql, Qr from (mean G^4)^(-1/16) I; debiased momentum (b1 0.9); with probability 1 for 500
  steps, then max(0.03, exp(-0.001 (t - 500))): A = Ql G Qr^T, conjB = Ql^-T V Qr^-1 (V hashed Box-Muller normals),
  Q -= plr triu(T1 - T2) Q / lb(T1 + T2) (`--kron-plr` 0.1; lb kron.py's spectral-norm lower bound); update Ql^T Ql G
  Qr^T Qr with its RMS clipped at 1.1, decoupled weight decay, EMA.
Smokes (metal, 40 frames, 30 epochs; train F / valid F): SOAP 103.1-103.7 / 143-146; Muon lr 0.02 + polish 60 91.8 /
142.1; SOAP-Muon lr 0.02 101.3 / 144.4 (0.005: 135.6 / 178.4); PSGD-Kron lr 0.01 86.6 / 134.7, 0.003 94.8 / 142.1, 0.001
161.8 / 220.2. Kron's 30 epochs took 0.8 s against SOAP's 1.5 s (SOAP's eigendecompositions dominate at these sizes).
Round hv (`bin/loupt_f32_hv`) screens Muon and the polish on the hr2 base, SrTiO3 and water; round hw
(`bin/loupt_f32_kr`) SOAP-Muon at lr 0.01 / 0.02 / 0.04 and Kron at 0.003 / 0.01 / 0.02.

**Round hu (`--k3g`, metal at 720 frames, valid F against hr2's 58.6).** (1 2 3) K 8 57.0 (-2.7%); (2 3 3) K 8 57.8
(-1.4%); both 56.1 (-4.2%); both at K 16 55.4 (-5.5%): the metal keeps gaining with triple-product capacity, the first
lever since lmax that is not saturated. At lmax 4 the five triples at K 8 (`HL4G`: (1 2 3), (2 3 3), (1 3 4), (2 2 4),
(3 3 4)) give **51.9** (hs1 lmax 4 55.6: -6.5%) and with Cv 8 + nbv 8 **49.5** (test 48.9; hs4 53.0: -6.5%; hr2 -15.5%),
the best metal student so far. The lever is general (lmax 3, (1 2 3) + (2 3 3) at K 8, 600 epochs): **SrTiO3** 6.32
(n5 6.71: -5.8%; better than the 1,500-epoch seeds sh1 / sh2 6.44 / 6.41), **water** 24.37 (hs9 25.25: -3.5%; round16
25.46 against 26.19), **salt** 7.89 (lmax 3 8.38: -5.8%). Float64 gradchecks of (4 4 4) alone and of all seven lmax 4
paths together (Cv 8 / nbv 8, `gc_444.sh`): PASS (worst relative 1.2e-7 / 4.7e-7, rotation |dE| 2e-13 / 6e-13). Round hx
(`bin/loupt_f32_kr`, queued behind hv / hw) scales them: K 16 on the lmax 4 set, all seven lmax 4 paths at K 8, lmax 3 at
K 32 and on Cv 8 / nbv 8 at K 16, a seed of hu4, SrTiO3 / water / salt at K 16 and on their best layouts.

**Cost of the triples in the V16 engine (estimate, not ported).** Per atom the contraction is small (K x Gaunt entries x
3 multiplies: lmax 3 at K 8 ~1.5K multiply-adds forward, the adjoint ~3x), and nothing is added per edge: the triples
read layer 1's projections, and their adjoints join the projections' adjoints before the edge pass. What costs is the
projections' width and the registers: `kt_v16_k1` forms P / Q one n tile (8 columns) and one m at a time in mma
fragments, so (1 2 3) at K 8 adds one n tile to C1F[1], C1F[2] and C1F[3] and (2 3 3) one to C1F[2] and two to C1F[3]
(lmax 3: +5 n tiles on 16 rows a warp). The contraction can run in the K3P style without holding every m: after l 1 and
l 2, S_c = sum G(a b c) P_a Q_b (7 fragments for (1 2 3)), and at l 3's row c t += S_c R_c; (2 3 3) needs Q's 5 fragments
during l 3 plus one l 3 projection held whole (7) and a 7-fragment accumulator, ~19 fragments (76 registers) on top of
k1's 168: likely through shared memory (16 rows x 8 columns x 7 m x 4 B = 3.5 KB a warp a tile).

**Aliased slots (2 Dec, `patch_k3galias.py`): the engine-friendly form.** `--k3g 123:8/ppp` puts a path's slots on the
power spectrum's own P (`p`, offset 0) or Q (`q`, offset K2) columns of each l (`n`: new columns, the default); K <= K2.
Their bars are added with atomics in `k_feat_bwd_gal`, launched after `k_feat_bwd` has written those columns
(`k3g_col_bwd` shared by both). In the V16 engine such a path needs no new projection tiles: `kt_v16_k1` already forms
P and Q at every lm row, so the forward is the contraction alone (hold P1's 3 fragments, S_c = sum G P1_a P2_b over l 2's
rows, t += S_c P3_c over l 3's), and `kt_v16_k3` adds the triples' adjoints into the P / Q adjoints it already multiplies
by C1FT (after one pre-pass recomputing the slot tiles; each TW 2 warp keeps only its own rows' adjoints, ~30 registers).
Leto float64 gradchecks (`ka_smoke.sh`): metal lmax 3 (ppp + ppq), a mix of aliased and new slots, lmax 4 (134 / 224 /
334 aliased), water, SrTiO3: all PASS (worst relative 1.2e-6, rotation |dE| <= 2.4e-13). 30-epoch metal smoke: new
columns valid F 131.7, aliased 130.8. Round hy (local 5060 Ti, owner: use the local GPU too; one seed, 600 epochs; A2 =
123:8/ppp + 233:8/ppq, A4 = A2 + 123:8/qqq + 233:8/qqp): **metal** (1 2 3) ppp 57.7 (new columns 57.0), A2 57.1 (56.1),
A4 56.9; **SrTiO3** A2 **6.14** / A4 6.20 (new columns 6.32, base 6.71); **water** A2 24.68 / A4 24.57 (24.37, base
25.25). Aliasing keeps the whole gain on SrTiO3, ~75% on water, ~2/3 on the metal: the zero-new-tile engine form is a
frontier candidate by itself, new columns a further step for the metal.

**Rounds hv / hw / hx / hz (2 Dec; valid F, meV/A).** Optimizers on the metal's hr2 base (SOAP lr 0.01, 58.6): Muon
59.97 / 60.44 (lr 0.02) / 60.31 (beta 0.9), worse; **SOAP-Muon** 57.37 (lr 0.01) / 57.45 (0.02) / 72.0 (0.04), -2.1%;
PSGD-Kron 59.42 (0.003) / 59.07 (0.01) / NaN (0.02); the full-batch L-BFGS polish of the EMA weights 58.38 (200
iterations, -0.4%) / 58.80 (600), SOAP-Muon + polish **57.17** (-2.4%); the polish does nothing on SrTiO3 (7.37 -> 7.41)
or water (25.25 -> 25.34). SOAP-Muon is the one optimizer change that helps; it is not yet checked on other systems or
with the triples. Triple capacity (hx, new columns): metal lmax 4 Cv 8 / nbv 8 with all seven lmax 4 paths at K 8
**48.84** (HL4G 49.5: -1.3%; the best metal student), the five at K 16 49.74 (no gain); lmax 3 K 32 55.66 (K 16 55.4,
seed 2 55.68: saturated at K 16); (1 2 3) alone K 16 56.41 / K 32 56.55 (K 8 57.0); lmax 3 Cv 8 / nbv 8 + K 16 **53.03**
(55.35: -4.2%). SrTiO3: K 16 5.97 (K 8 6.32), Cv 8 / nb 8 + K 8 **5.50** (6.05: -9%), (1 2 3) K 16 6.45. Water: K 16
24.17 (K 8 24.37), Cv 8 + K 8 **23.56** (Cv 8 24.47: -3.7%). Salt: K 16 **7.69** (K 8 7.89, base 8.38). Aliased (hz,
local): SrTiO3 A2 seed 2 6.20 (seed 1 6.14), at 1,500 epochs 5.99; metal lmax 3 Cv 8 / nbv 8 + A2 54.53 (new columns K
16 53.03, base 55.35); water Cv 8 + A2 23.95 (new 23.56); salt A2 7.96 (new 7.89). The triples hold on every system and
every layout; the aliased form keeps half to all of the gain at no new projection tiles.

**Later.** Run one water screen of the winner's switch settings: the flat-top switch touches radial resolution, so
the owner's water rule applies. P1 and grid / PME second layers stay rejected, as antigravity argued (P1 alone
costs 13.6 ns in `k1 + k3`).

**Blackwell B200 (`sm_100a`) translation notes (for Phase 4)**:
- Prefer **`tcgen05.mma` + TMEM (256 KB/SM)** over Hopper's `wgmma` (deprecated on `sm_100a`): single-thread async MMA
  issuance into TMEM decouples accumulators from the register file, unlocking warp-specialized overlap (1 warp issuing
  dense/`P1` MMAs in TMEM while other warps execute SIMT radial/SH edge passes) and keeping `P1` staging on-chip.
- **`tcgen05.mma.kind::tf32`** (~1.1 PFLOPS, full FP32 exponent) avoids FP16 overflow and reduces Ozaki split count.
- **TMA multicast (`cta_group::2`)** halves weight traffic across paired SMs; **Cluster Launch Control (`try_cancel`)**
  eliminates neighbor-count tail imbalance in persistent kernels.


**Round ib (2 Dec, local, aliased A2).** SrTiO3 Cv 8 / nb 8 + A2 **5.60** (new columns 5.50): on the best SrTiO3 layout
the zero-new-tile form keeps ~95% of the gain. SOAP-Muon (lr 0.01) hurts outside the metal: SrTiO3 A2 6.90 (SOAP 6.14),
Cv 8 / nb 8 + A2 5.97 (5.60), water Cv 8 + A2 24.27 (23.95). SOAP-Muon stays a metal-only option until round ia says more.


**Round ic, local half (2 Dec).** SrTiO3 lmax 3 + A2: rc2 3.2 (drops the Sr-Ti shell from layer 2) **6.55** (ks1 6.39),
one layer 16.19 (lmax 2 one layer 18.28); water rc2 3.6 28.35 (A2 at rc2 4.4 24.68): water needs the second hop, SrTiO3
does not need its third shell. ic1 / ic5 / ic7 died on cutoff checks (r0 > rc; ron2 with rc2 = rc), rerun in round id.

Sixth literature pass (2 Dec): PEACE (arXiv 2611.11544, LLNL), a local ACE / GRACE-FS-style model (body order 4, lmax 4,
rc 6, learned per-polynomial radial transforms and density exponents E = sum sign(rho)|rho|^a) matches GRACE 1L at a
tenth of the parameters and runs 0.107 us/atom-step on an H100, 0.36 on an A100: 10-35x slower than this engine. Taken:
its argument that one layer with high body order closes most of the gap, which round id tests on SrTiO3 (one layer + K3
+ triples at rc 4.6-5.5).

**Rounds id / ie / if and leto's p41 / p42 (2 Dec; valid F, meV/A; times leto sm_89 ns per atom-step at 40,000
SrTiO3 atoms).** One layer on SrTiO3 (A2, lmax 3): rc 4.6 13.79, 5.0 11.28 (+ cs4 10.56, K16 10.56), 5.5 9.14 (+ cs4
9.22); timed one-layer passes (total - k2 - k2b) ~13.8 / 16.2 / 21.6 / 22.6 ns at rc 4.3 / 4.6 / 5.0 / 5.5 against ks1's
two-hop 20.8: dominated. Two-hop: rc 4.0 + A2 6.62, rc2 3.2 + nbv 2 6.73, lmax 2 rc2 3.2 (u3r) 7.86 at 16.7 ns (rc 4.0:
16.4); the A2 engine path (OPT 963) 22.4 ns, frel 1.77e-3. Water rc 4.0: 28.77 (A2) / 29.96 (lmax 2) against 24.68 at
4.6. Round ie: SrTiO3 Cv 8 nb 8 K16 seed 2 5.47 (seed 1 5.40), 1,500 epochs **5.07**; water Cv 8 K16 1,500 epochs
**23.01**; salt nbv 8 K16 seed 2 7.54 (7.51), nbv 8 Cv 8 K16 **7.23**, rc 6.0 / rc2 5.95 + A2 7.98 (rc 5.5 lost 2.3x
in ic); metal rc2 3.6 + A2 57.97, at rc 4.6 59.50, lmax 4 all-7 at 1,500 epochs 48.81 (48.84 at 600: no gain); the
one-layer metal died again after layer 0's line (ie3; not rerun, one layer is dominated). The 40,000-atom bench reads
fast: at 163,840 atoms ks1 24.0, u3r 19.9 ns (k0 / k0b 3x), so the A100 figures measured at 40,000 are optimistic by
up to ~15%. NVML peaks include the bench's trainer (26-40 KB per atom), not the engine's footprint.
Build (`301b4d8`): `src/train/loupt/build.sh` train 23 s, bench 50 s (V16 in 8 parallel units, lean variant set).

**Rounds ig / ih (2 Dec; 600 epochs unless noted).** SrTiO3 rc 4.0 rc2 3.2: lmax 3 + A2 7.10, lmax 2 8.51 (local ig);
lmax 3 + A2, Cv 8 nb 8 K16 at rc 4.3 rc2 3.2 **5.72** (rc2 3.7: 5.40), so dropping the third shell costs ~6% on the
best layout. Salt best layout (nbv 8 Cv 8 K16 + A2): rc 6.0 / rc2 5.95 **7.16** (rc 6.5: 7.23), rc 5.75 9.74, rc 6.0
with rc2 5.0 11.15: salt keeps rc 6.0 and a full-width second hop. Water nbv 2 Cv 8 K16 + A2 23.83 (nbv 4 23.95).
Metal rc2 3.6 Cv 8 nbv 8 + A2 55.42 (Cv 4 57.97). ih's four lmax-2 jobs died on the lmax-3 triple flags; rerun
without them as round ii.

**Leto p43 (2 Dec; ns per atom-step, sm_89, mean of both orders, 40,000 / 163,840 SrTiO3 atoms).** ks1 21.3 / 24.1,
A1 22.9 / 25.5, A2 24.3 / 26.6 (k3 +2.2 of A2's +3.0), A2 at rc2 3.2 23.5 / 25.7, A2 at rc 4.0 23.7 / 25.8, u3r
17.1 / 19.9. A2 buys ~0.3-0.8 meV/A on SrTiO3 for +3 ns; inside the 15 meV/A bar u3r (7.86) stays the trade, ~8.2 ns on
the A100 at the 2.1 ratio. Engine-only memory (bench printout, `d7613cf`): ks1 2.7, A2 3.5, u3r 2.2 KB per atom.
kt_v16_k2bp's half form (l2h bit 23: each pair's force once, atomics to j; 155 registers on sm_80, no spill) matches
the full form's forces to every printed digit on ks1 / A2 / u3r. **Rejected by p44** (leto, both orders, 5,5,5 and
8,8,8): k2b 3.90 -> 4.07 (2 edges a batch) / 4.97 (4) on ks1 at 8,8,8, u3r 3.44 -> 3.48 / 4.17; slower on every row.
k2b is bound by its gathers and latency, not by the force arithmetic the half form halves; the two half-warps' atoms
have different forward counts, so batches diverge, and the atomics to j add traffic. Kept behind bit 23, off.
Why the per-atom cost grows from 40K to 164K atoms: the memory-bound kernels lose L2 residency (k0 / k0b x3: the full
list, ~400 B per atom, is 16 MB at 40K and 65 MB at 164K; k1 / k2 +15%; k3, tensor-core bound, flat; clocks equal).
p45 (leto, RTX 4000 Ada 20 GB) confirms the plateau: ks1 24.0 / 24.0 ns at 164K / 320K atoms (553K: the bench's
trainer runs out of memory), u3r 19.9 / 20.0 / 19.9 at 164K / 320K / 553K; k0 / k0b stay at 1.34. Large-system
figures are the 164K ones. Next: k0 / k0b on an index list (4 B an edge, vectors from L2-resident positions; bit 24).
**Leto p46 (index list in k0 / k0b, A B B A):** 164K atoms ks1 23.90 -> 22.35 (-6.5%), u3r 19.79 -> 18.19 (-8.1%);
320K ks1 -6.0%, u3r -7.4% (k0 1.34 -> 0.40-0.50, k0b 1.37 -> 0.57-0.66); 40K (list L2-resident) ks1 +1.3%, u3r
+2.5%. Adopt for large systems (an engine would pick it from ~100K atoms, or from the list's size against L2); next
the same list for k1 / k3 (list 1) and k2 / k2b (list 2), which grow 0.8 / 0.6 ns from 40K to 164K.
**Leto p47 (2 Dec; bits 24 / +25 / +26 cumulative, both orders, 5,5,5 / 8,8,8 / 10,10,10 = 40K / 164K / 320K atoms
(the frame has 320 atoms), `d21c33f`):** bit 24 alone ks1 24.3 -> 22.8, u3r 20.1 -> 18.7 at 320K; adding bit 25
(k1 / k3) costs +2.1 ns on ks1 (k1 6.37 -> 7.59, k3 7.49 -> 8.48) and +1.3 on u3r, at 40K as well; bit 26 (k2h / k2bp) +0.0-0.3 (k2bp +0.15).
k1 / k3 lose because their edge loads are already coalesced 16 B rows at a tile's receivers, and the index form adds
a shuffle for the receiver, a dependent gather of the sender's position and a shift lookup on the critical path of
tensor-core kernels; k0 / k0b, pure gathers, gain from the 4x smaller list. Frel unchanged everywhere (3.17e-3 ks1,
8.70-8.78e-4 u3r). **Adopt bit 24 alone (variant 2:18392051)**; bits 25 / 26 stay, off.

## 10. Owner's decisions (30 November 2026)

1. **Accuracy bar**: "even +50% would be fine" of fast50's force RMSE (water valid F <= ~34 meV/A, sto <= ~15),
   stable blocks. Phase 1's gate is widened to that; close-test is reported beside it.
2. **Test every proposed variant**, not only the front the estimates favour: the whole grid of section 7.1 is trained
   and measured.
3. **Faster still**: the owner believes well under today's estimates is possible. Every lever of section 9 is
   tried, not only the first that meets the budget.
4. **No PyTorch**: the trainer is native CUDA C++ (section 5).
5. **Engine speed work approved**: edge selection without compaction, the cheaper rebuild and fewer launches, also for
   today's fast50 students.
6. Not yet asked: H200 confirmation at phase 4 (Modal spend) stays the owner's go.

## 11. Workflow from here (2 Dec 2026, owner: "think deeply about the current workflow")

Figures: `plans/figs/pareto_2dec.png` (per-system fronts, engine-measured A100 points against trainer-only points at an
estimated cost) and `plans/figs/metal_levers_2dec.png`; script `plans/figs/pareto_2dec.py`.

**What the fronts say.**
1. The accuracy bar is far behind us and the speed target is not. SrTiO3 is at 5.5-7.1 meV/A against a bar of 15,
   water 23.6-25.4 against 34, while every engine point sits at 10-18 ns/atom-step on the A100 against section 2's
   1.9 ns. Rounds hm-ia spent almost everything on the accuracy axis at roughly fixed cost.
2. The cheap end is unexplored. No point lies left of 10 ns; the triples, Cv 8 and data were only ever added to
   mid-cost layouts. The same levers on cheaper layouts (shorter rc / rc2, two-shell or no layer 2, lmax 2 + K3, one
   layer for water) may buy more Pareto area than further steps at the expensive end.
3. The trainer has run ahead of the engine. The best points of every system (metal 48.8, SrTiO3 5.5, water 23.6, salt
   7.7) have no measured cost; the dashed fronts rest on estimates (+3-30% per feature) the engine has not checked.
4. Decisions are made inside the noise. Seed spread is ~1% (metal 55.5 / 55.2, SrTiO3 6.14 / 6.20, water 25.42 /
   25.14); SrTiO3 / water / salt are ranked on 30 validation frames, and the same validation set has chosen among ~400
   runs (winner's curse). Energies and stresses are not checked when a run is picked (valid E moves 2.5x between
   optimizer runs of equal force error: hw4 1042 against hw1 425).
5. MD is not in the loop. The owner's bar asks for stable blocks; no Loup-T student has run MD yet.

**The loop, per system.**
- **A. Cost on every point.** A cost model fitted to the 25 A100 / ~40 leto timings (per kernel: edges at rc and rc2,
  lm tiles, n tiles, Cv, nbv, layer-0 width, triple columns), checked on held-out timings; offline sm_80 census for
  registers / spills of new instances. Every screen result is reported as (valid F, estimated ns). Leto is kept free of
  screens in timing windows, which time the front's new points (leto / A100 kernel ratios are known).
- **B. Successive halving instead of single runs.** Rung 1: 200 epochs, one seed, many configs; the best third to
  rung 2 (600 epochs); the front's candidates to rung 3 (1,500 epochs, two seeds). A difference under 2% is a tie unless
  two seeds agree. Validation sets grow to >= 120 frames for SrTiO3, water and salt (new teacher frames, same
  generators); teacher-test stays untouched until the final report. Guard rails: valid E and S within +10% of the base.
- **C. Data as a lever with a learning curve.** The metal and the salt gain 5-10% per doubling, SrTiO3 and water were
  capacity-bound at the older layouts (round d); with the triples' extra capacity the curves are re-measured (1x / 2x
  / 4x frames, two seeds) on the best engine-feasible layout. Teacher frames cost ~1 GPU-min per 10 frames locally
  (MH-1), so 4x the metal is ~5 h on the local 5060 Ti. Later: frames from student MD (failure regions).
- **D. Port only what the front wants, through the generated feature stage.** Order by front value per ns: aliased
  (1 2 3) / (2 3 3) (zero new tiles), then new columns, then lmax 4's second m tile (metal only). The generator (spec
  -> k1 rows, k3 pre-pass and adjoints in a scratch buffer, host packing) is the enabler; its first gate is today's
  OPT 451 reproduced exactly.
- **E. Cost axis work.** Section 2's budget is still 5-8x away: k1 / k3 run at 168 registers and ~18% occupancy,
  layer 2 (k2 + k2b) is a third of a step. Each engine speed-up moves every point left at once; it gets equal time
  with B-C.
- **F. Finalists.** Per system 2-3 points of the front: 1,500-3,000 epochs, SOAP-Muon (+ polish where it helps), three
  seeds, pick on valid, report on test; engine time on leto and in one bundled A100 job (owner's OK); MD gate: Langevin
  blocks at each system's training temperatures (stable, energy drift in NVE, one observable against the teacher: RDF
  for water / salt, lattice constant for SrTiO3 / metal).
- **G. Generality.** The four systems span an oxide, a molecular liquid, an ionic melt and a metal; a fifth, held out
  from the design (e.g. a surface or interface cell), tests the recipe once the fronts settle.

**Order of work.** (1) cost model and the fronts with estimates on every point (CPU, now); (2) cheap-end screen with
triples on all four systems (workstations, after round ia); (3) metal and SrTiO3 data curves (local GPU, frames in
3-min reservations) and bigger validation sets; (4) the generated feature stage, then the aliased triples on the
engine; (5) the MD gate on the measured front points; (6) finalists.


## 12. Tiled design for Loup-T: large cells at the model's speed (2 Dec 2026, owner: "is it possible to make host-list and host state modes faster? To still have our speed limited by the model?")

Estimates, nothing measured; Loup-T is not yet a LoupMD model class. Anchors from LoupMD's `STATUS_AND_PROFILE.md`
(§6.22 and O31 / O32): compact host lists 8 B per edge (13.7M atoms 11.2 GiB), host lists within half of
`MemAvailable`, the pinned host state within 60%, the wavefront's row pool 11-26% of the atoms, OMAT-0 medium's
whole-cell layer state ~7.8 KB per atom (2.0-3.3M atoms on the 16 GB card with host lists; 13.7-20.5M with the
wavefront on this PC, 38 GiB `MemAvailable`).

**Bytes per atom (estimated).** Edges with a 0.5 A skin: SrTiO3 C1 (rc 4.3) ~39, one-layer rc 5.0 ~58, water rc 4.5
~52, salt rc 6.5 ~46, metal rc 5.0 ~35, i.e. 280-470 B of 8-B host lists. Two-hop state between tiles (layer-1
outputs dSend 64-80 B + dVr 48 B, adjoints dXmb 64 B + dVsb / dVrb 96-192 B) ~350-550 B; one layer none. Base x / v / f /
type ~100 B. Per-tile working memory (G, features, layer-2 buffers) 2-3 KB per atom, for the tiles in flight only.

| Mode | Device / atom | Host / atom | 5060 Ti 16 GB, 38 GiB host | A100 80 GB, 512 GB host |
| --- | --- | --- | --- | --- |
| in core | 2.5-3.5 KB | - | ~5M | ~25-30M |
| two-hop, plain tiled, all on the device | ~0.9 KB | - | ~15M | ~80M |
| two-hop, plain, host lists + host state | slots | 0.8-1.0 KB | ~25M | ~300M |
| two-hop, wavefront, host lists | band ~0.05-0.1 KB | 0.4-0.5 KB | ~40M | ~400M+ |
| one layer, plain, host lists | slots | 0.55-0.6 KB | ~45M | ~450M |
| one layer, lists rebuilt on the device | slots | 0.1-0.15 KB | ~150-200M | ~2-3B |

**The problem is the bus, not capacity.** At ~25 GB/s (PCIe 4 x16, the 5060 Ti's PCIe 5 x8) LoupMD's host modes move
~1-1.5 KB per atom-step for Loup-T (lists 300-470 B, two-hop state 0.7-1 KB over forward and backward): 40-60 ns per
atom-step against 5-10 ns of model on the A100, so 3-5x slower than in core. MACE (~2 us per atom-step) does not notice
the same bytes. Overlap alone cannot hide it. Budget for a model-bound run: bytes per atom-step <= 25 GB/s x model
time, ~250 B on the A100 (10 ns), ~600-750 B on the 5060 Ti (~25-30 ns, from the leto ratios).

**Design (cut the bytes, then overlap):**

1. **No lists over the bus.** Rebuild each tile's list on the device from a cell list (28-52 edges per atom, ~1-2 ns
   per atom). Where lists must persist across the skin's lifetime: atoms in space-filling-curve order and neighbours as
   16-bit offsets from the tile base, 2 B instead of 8 B per edge (~80 B per atom; ~200M atoms on a 16 GB card), so
   host lists are not needed.
2. **Only the halo's layer state.** A two-hop model needs layer-1 outputs and adjoints only where another tile reads
   them: an rc2 (~3.7 A) shell at the tile faces, ~10% of the atoms in 1M-atom tiles, ~0.5 KB -> ~50 B per atom. With
   the wavefront the band stays on the device (~0.1 KB per atom) and never goes to the host.
3. **Narrow types.** Layer outputs and adjoints in FP16 / BF16; positions as float32 offsets from the tile origin;
   forces float32 back.
4. **Stream only what changes.** The integrator runs on the device per tile; a tile's x and v (types once) go in and
   out, ~50-60 B per atom-step (~2.5 ns at 25 GB/s), double-buffered behind the previous tile's compute.

Result: ~60-120 B per atom-step instead of 1-1.5 KB, inside both budgets, with host RAM the capacity limit: ~0.15-0.2
KB per atom on the host, ~150-200M atoms on this PC, ~2B with 512 GB. Tiles stay large (working memory ~3 GB per 1M
atoms) so the halo stays ~10%.

**Where it breaks.** Small tiles (the two-hop halo grows; ~60% extra layer-1 work at 65K atoms). Multi-step
communication-avoiding tiles (k steps with a k x (rc + rc2) halo) cost more recomputation than they save for two-hop
models; one layer with very large tiles only. On NVLink-C2C hosts (GH200, ~450 GB/s) even today's host modes would be
model-bound.

**Steps.** (a) Bandwidth test first: pinned-host <-> device copy rate on the 5060 Ti and leto, and a one-layer tile
pipeline (device cell-list rebuild + double-buffered x / v / f streams) overlapping a fake compute kernel of 5 / 10 /
25 ns per atom: does 60-120 B per atom-step stay hidden? Timing on leto (no timing on the local GPU). (b) Loup-T as a
LoupMD model class (one layer first: tiles independent, no wavefront). (c) Device list rebuild and 16-bit lists in
LoupMD's tiled engine. (d) Two-hop: the halo-only state and the FP16 band, on the existing wavefront and row pool.
(e) Measured capacities against the table above. This is LoupMD tiled-engine work in the release repo's design; it
starts after the students' front settles, unless the owner moves it up.


## 13. Route to 5 ns per atom-step on the A100 (2 Dec 2026)

Owner: "can you think of a way to get to 5 ns/atom-step on A100 whilst keeping our accuracy gate?"; on multiple time
stepping: "never worked so far; you can try it but keep focusing on conservative models". The gate is the owner's bar
(SrTiO3 <= 15, water <= 34 meV/A valid F). C1 on the A100 is 9.75 ns: layer 0 0.76, layer 1 4.43 (k1 1.57, k3 2.86),
layer 2 4.54 (k2 1.86, k2b 2.68).

**Measured on leto (v16_p41, sm_89, ns per atom-step at 40,000 SrTiO3 atoms; A100 ~ leto / 2.1 for this engine):**
ks1 20.8, rc2 3.2 20.1, lmax 2 + rc2 3.2 (u3r) 16.7; one layer (total - k2 - k2b) rc 4.3 ~13.8, rc 4.6 ~16.2, rc 5.0
~21.6, rc 5.5 ~22.6. Round id (local, valid F): one layer + A2 rc 4.6 13.79, rc 5.0 11.28 (+ cs4 10.56, K16 10.56), rc 5.5
9.14; two-hop rc 4.0 + A2 6.62, rc2 3.2 + nbv 2 6.73, lmax 2 rc2 3.2 7.86. One-layer students at long rc are dominated:
k3 grows with the edges faster than the error falls. The cheap end is the two-hop lmax 2 student.

**Conservative route (the focus):**
1. Model: lmax 2, rc 4.0, rc2 3.2 (rounds ig local, p42 leto): ~6.5-7 ns at an estimated 8-9 meV/A on SrTiO3.
2. Engine, ~1-1.5 ns together (estimates): half lists in layer 1 (an edge's radial basis and Y_lm serve both directions,
   Y(-r) = (-1)^l Y(r): about a third of k1 / k3's per-edge work); k0 folded into k1 (-0.3 ns); PD 1 (measured -4%).
   Correction (same day): layer 2's send / receive buffers are FP16 already (`dSend`, `dRecvB`), so that item is gone.
   rc2 3.7 -> 3.2 saved only 0.7 of k2 + k2b's 7.0 ns on leto (about half the layer-2 edges): layer 2's cost is mostly
   per atom (a warp per atom over 8-15 edges, staging, reductions), not per edge. The next layer-2 item is packing more
   atoms per warp or a different split of k2 / k2b, after an instruction census of the two kernels.
3. Expected: 6-6.5 ns conservative inside the bar on SrTiO3 with 1 and 2; 5.0 needs a layer-2 redesign on top. Water is
   harder (bar margin 1.45x, needs the second hop).

**Layer 2's next item (design, not built).** Production layer 2 is already packed (kt_v16_k2h with next-pass records,
kt_v16_k2bp four rounds a warp, FP16 send / receive rows). kt_v16_k2bp's zero-atomic form computes each pair's force
twice, once from each end (g_ij and g_ji at atom i, again at atom j), and reads j's send and receive rows (~144 B) per
directed edge. A half list in k2b (each pair once, +F to i in registers, -F to j by atomics) halves that arithmetic and
the gathers; the per-direction sums xmb / vsb stay directed. Estimate -0.8 to -1.2 ns on the A100 if the atomics on F
stay cheap (3 floats per pair). Check by an instruction census of kt_v16_k2bp first.

**Seventh literature pass (2 Dec).** SevenNet-Nano (arXiv 2604.10887): a distilled small SevenNet, the same trade our
students make; node-space equivariant message passing (Chem. Sci. 2026, d5sc07248d): tensor products moved from edges to
nodes, which our layer 1 already does (G per atom, dense products per tile); custom Allegro kernels (Digital Discovery
2026, arXiv 2504.16068): up to 18x over PyTorch, still well above this engine's cost per atom-step. Nothing here moves
the cheap end; the half list above and the generated feature stage stay first.

**Multiple time stepping (owner: try, low priority).** A direct-force head on layer 2's vectors (forward only, ~3.5-4.5 ns)
for the inner steps and the conservative student every k steps (Bigi, Langer, Ceriotti, arXiv 2412.11569): ~4.5-5.5 ns
effective at k = 8. It has never worked for the owner so far; it gets a prototype only after the conservative items,
and needs an energy-drift gate besides the force gate.

**Realignment (2 Dec evening, owner: "realign again and think of ways to get to 5 ns/atom-step within our accuracy
gate").** Where we are, u3r (lmax 2, rc 4.3, rc2 3.2, k0 index list; SrTiO3 7.86 meV/A at 600 epochs) on leto at
320K atoms (10,10,10, p47; the A100 ratios are from 320K too): k0 0.51, k1 4.72, k2 3.57, k2b 3.43, k3 5.78, k0b 0.66 = 18.7 ns. Scaled per kernel with the
A100 ratios of 1 Dec (k1 2.98, k3 2.23, k2 1.93, k2b 1.41, k0 / k0b 3.3), not one 2.1: k0 + k0b 0.35, k1 1.58,
k3 2.59, k2 1.85, k2b 2.43 = **~8.8 ns on the A100**; layer 2 is half of it (4.3), layer 1 4.2, layer 0 0.35.
Gap to 5 ns: 3.8 ns. Readings:
1. The bar is spent unevenly: SrTiO3 sits at half its bar (7.86 / 15), water is the binding system (cheap layouts
   24-25 / 34, 1.4x). Every diet has to be screened on water first.
2. leto ranks the kernels differently from the A100: tensor-core k1 / k3 run 2.2-3x faster there, layer 2's SIMT
   gathers only 1.4-1.9x. On the A100 layer 2 is the largest share, and layer 1 barely moves with its edge count
   (1 Dec: k3 3.49 / 3.60 / 3.55 at 33 / 25 / 20 edges), so leto's "one layer at long rc is dominated" (k3 growing
   with edges) does not carry over: one layer at rc 5.0 + A2 (11.28 on SrTiO3) may sit near 5-6 ns on the A100. It
   fails water (one layer loses 55-100% there), so it is a per-system option, not the architecture.
3. Layer 2's cost is per atom (staging, reductions, gathers of ~16 edges), and Cm 16 / Cv 4 / H2 32 are hard-coded
   in the engine, as are H 32 and K2 8 in layer 1.
Levers, with estimates on the A100:
- (a) Diets, screen first (round il, local, no code): H 32 -> 16, H2 32 -> 16, Cm / Cv 16 / 4 -> 8 / 2, on SrTiO3
  and water. Earlier: Cm 8 Cv 2 +1.1 on SrTiO3's C1. If water holds: layer 2 -1 to -1.5, layer 1 -0.5 to -1.
- (b) Layer 2 on tensor cores: each message sum is linear in the senders' rows, M_i = sum_e Phi(e)^T F_j(e) with
  Phi the edge's radial-times-angular columns (R_n, u R_n, u u R_n) and F_j j's FP16 row, so a receiver's
  aggregation is one m16n8k16 product per 16 edges, like layer 1's G; the backward is two more (dF = Phi dG^T,
  dPhi = F dG^T). Removes the per-lane staging and shuffles that dominate k2h / k2bp. Estimate 4.3 -> ~2.
  Needs an instruction census of k2h / k2bp first, then a bench prototype beside them.
- (c) Small engine items: k0 folded into k1, k0b into k3, PD 1: -0.3 to -0.5.
- (d) Per system: SrTiO3 one layer rc 5.0 + A2, needs an A100 reading (bench supports --layer2 none?).
- (e) Multiple time stepping: owner's low priority, last.
(a) + (c) reach ~6-6.5; 5 needs (b) as well, or (a) deeper than water allows. Order: il screens now; census of
k2h / k2bp; (b) prototype on leto; diet engine instances for what il keeps; one bundled Colab A100 job at the end.
Owner, same evening: **each system may get its own model, but every one should aim at 5 ns/atom-step.** So (d) is in:
leto p50 times the one-layer SrTiO3 proxy (V16 at lmax 3 + A2, rc 4.6 / 5.0 / 5.5; one layer = k0 + k1 + k3 + k0b).
**A100 reading (Modal A100-SXM4-40GB, `.tmp_o/modal_v16/results/20261202-155615`, $0.21, 239 s on the GPU; both
orders within 0.3%), ns/atom-step at 320K atoms (40K in brackets):**

| model | k0 | k1 | k2 | k2b | k3 | k0b | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ks1 (lmax 3, rc2 3.7) | 0.36 | 2.15 | 1.95 | 2.76 | 3.50 | 0.44 | 11.14 (13.2) |
| u3r (lmax 2, rc2 3.2) | 0.35 | 2.01 | 1.72 | 2.41 | 2.97 | 0.44 | **9.90** (11.9) |
| u3r Cv 8 (old k2 / k2b) | 0.36 | 2.00 | 3.12 | 3.70 | 3.00 | 0.44 | 12.61 |
| u3r Morton order | 0.35 | 2.01 | 1.73 | 2.41 | 2.98 | 0.44 | 9.92 |
| lmax 3 + A2, rc 4.6 / 5.0 / 5.5 (layers 0 + 1 only) | 0.42 / 0.47 / 0.51 | 2.61 / 3.20 / 3.24 | | | 6.01 / 6.83 / 6.93 | 0.60 / 0.66 / 0.70 | 9.6 / 11.2 / 11.4 |

Readings: (1) the per-kernel estimate (8.8) was 11% low; leto / A100 is 1.89 on u3r (k1 2.35, k3 1.94, k2 2.08, k2b
1.42). (2) 40K reads 20% slower than 320K on the A100 (2,500 tiles: tail waves), the opposite of leto. (3) Morton
order: no gain at all (the replicated row-major order is local enough); dropped. (4) Cv 8 on the old layer-2 kernels
+2.7 ns for 0.56 meV/A on SrTiO3: dropped (SrTiO3 has margin). (5) **The one-layer route does not reach 5 ns**: A2
doubles k3 (6.0-6.9), so one layer + A2 costs as much as u3r's two layers; without A2 (13.31 at rc 5.0, inside the
bar) layers 0 + 1 alone are ~7 ns by these rows. Layer 1 by itself (k1 + k3 = 5.0 ns on u3r) is the whole 5 ns
budget: **5 ns needs layer 1 roughly halved as well as layer 2** (4.1 ns). k3 is the largest kernel; its per-tile
dense reverse (not its edges) is what to attack, with the diets of round il and the k0 / k0b folds.

**A100 phase profile (2 Dec, `-DLOUPT_TC_PROF` one-unit build, Modal `.tmp_o/modal_v16/results/20261202-164234`,
u3r at 320K; shares of each kernel's warp cycles).** k1 (2.04 ns): edge basis + stage 50.7%, edge MMA + G 29.9%, G out
4.7%, dense forward 9.3%, head 5.3%. k3 (2.97 ns): Z1b + Xb 11.8%, G in 2.3%, dense reverse 18.8%, edge geometry + stage
33.2%, edge MMA + T 20.4%, contract + atomics 13.5%. ks1 and 40K the same within a few points. So of layer 1's 5.0 ns,
the per-edge SIMT work (basis, Y, staging the Phi rows; recomputed in k3) is ~2.0 ns, the edge MMAs ~1.2, the force
contraction ~0.4, and everything C and H touch (dense forward / reverse, head, Z1b) only ~1.2. Narrowing C 16 -> 8
(io: +0.5 meV/A on SrTiO3, +0.6 on water) buys at most ~0.6 ns; the per-edge SIMT work in both layers (~2.0 in layer
1, ~4.1 in layer 2: ~6 of 9.9 ns) is the target. Order: (1) layer 2 on tensor cores; (2) the edge stage: Y and phi once
(k1 keeps them for k3, or a cheaper basis evaluated in packed FP16), the Phi rows' hi / lo split only where the force
error needs it; (3) the narrow widths (C 8 / H 16) last.

Static census (sm_80 SASS, part 1, `.tmp_o/v16/census_l2.py`): kt_v16_k2h has its head on tensor cores (80 HMMA) but
its edge sums in FP32 FMAs (533-783 static FFMA, 108-153 LDG); kt_v16_k2bp has no MMA at all (555-1036 FFMA, 80-109
LDG, 134-200 registers, some instances spill). Layer 2's edge work is SIMT end to end: (b) targets exactly that.

**Eighth literature pass (2 Dec, after p45-p47).** Thaler and Keller (arXiv 2602.19873): GPU-native compressed
neighbour lists for MLIPs, atoms sorted along a space-filling curve, the list held as clusters of atoms with 8-bit
masks of interacting partners, about 4 B per particle. p46 / p47 say where such a list pays here: in the pure-gather
kernels (k0 / k0b, -6 to -8% at 164K atoms from a 4x smaller list), not in the tensor-core kernels k1 / k3, whose edge
loads are coalesced rows and whose index form lost 2 ns. A cluster list would shrink layer 0's list again and keep its
sender gathers cluster-local; worth a prototype only once layer 0 is again a visible share (now 1.1 of ~19 ns on u3r).
The larger idea it backs is the space-filling-curve order itself: atoms sorted along a curve keep a tile's senders
within a few L2 lines, which is what the large-cell growth (p43-p45) loses.

**Diet screens, rounds io (leto) and in (local), 2 Dec, valid F (meV/A).** Water: C 8 25.77, C 4 27.89, C 4 lmax 3
26.83 (base 25.0-25.2, bar 34). SrTiO3: C 8 8.48, C 4 9.70, C 4 lmax 3 8.66; all diets (H 16, H2 16, Cm 8 Cv 2) + K3 4
9.50, + nb 3 10.47; at 1,500 epochs all 8.78, all + K3 4 8.92, all + K3 4 + nb 3 10.00 (u3r 7.86-8.01, bar 15). Every
diet stays inside both bars; water's C 4 (the narrowest layer 1) keeps 6 meV/A of margin. Width is not what limits the
route (see the profile: at most ~0.6 ns from C / H), so the diets wait for the engine items below.
**leto phase profile (p51, sm_89, 320K):** u3r k1 edge basis + stage 44.5%, edge MMA + G 38.6%; k3 edge geometry +
stage 32.1%, edge MMA + T 22.2%, dense reverse 16.7%; ks1 the same within 2-6 points. leto agrees with the A100 profile.

**Ninth literature pass (2 Dec, tensor-core-native kernels).** FACTO (arXiv 2611.03276, ByteDance) is the closest to
this engine: no radial MLP, so the edge filter xi = W phi(r) is linear and runs as a GEMM (edges x n_basis) x (n_basis x
channels); channel mixing moved onto atoms; receiver-owned register accumulation, no atomics; BF16x3 for the dense
products (BF16x3 keeps NVE drift at FP32's level, one-pass TF32 raises fluctuation 7x and drift 15x; NVIDIA's PET-MAD
note says the same for TF32x3 against TF32). FlashCart (2610.06409): Cartesian and spherical forms cost the same at rank
<= 3; receiver-sorted VJPs. OpenEquivariance, FlashTP, LunaTP, NequIP / Allegro kernels: SIMT, none puts the tensor
product on tensor cores with edges as K. Published equivariant speeds are 2-20 us/atom; only NEP-type descriptor
engines (GPUMD, ~7-9 ns/atom-step on an RTX 5090) are in our range. No paper on monomial bases in FP16.
**What it changes here.** Layer 2's per-edge SIMT work in kt_v16_k2h is two parts per lane and edge: the 8 depthwise
radial filters of its channel (8 NB = 32 FMAs at NB 4, the larger part) and the products with j's row (~22 FMAs). The
filters are FACTO's linear filter: (edges x NB) x (NB x 32 columns) is one m16n8k16 product (hi / lo split, 3 MMAs an n
tile) per 16 edge slots. With columns ordered (channel = column >> 1, filter = 2 n_tile + (column & 1)), lane (g8, t4) of
the accumulator receives exactly the 8 filters of channel t4 for edge rows g8 and g8 + 8, which is k2h's lane-to-channel
map: rows 0-7 are 8 edge slots of atom 2p, rows 8-15 of atom 2p + 1, and the products stay as they are.
**kt_v16_k2t (variant bit 27, `loupt_tc_v16_l2t.cuh`, 2 Dec):** k2h's PL + P3 path with that filter product; the same
function (checked against the trainer's forces in the bench), no retraining. The same move applies to kt_v16_k2bp (phi
and dphi filters, twice the FMAs) and, through the edge stage, to k1 / k3. B2-VT's full per-atom tensor M_i = sum_e
b_e m_j^T is the MMA-native layer 2 in form, but its backward needs j's whole dM (448 values, ~900 B an edge) where
B2-V's depthwise radial weights reduce j's seed to 44 halves (88 B): B2-V with tensor-core filters is the route, not
B2-VT (whose old engine never got under 28 ns).
**Measured: rejected (Modal A100-SXM4-40GB, `.tmp_o/modal_v16/results/20261202-165840`, $0.12, both orders within
0.1%).** Forces identical to production; ns/atom-step at 320K:

| model | production | + k2t (bit 27) | + k2bt (bit 28) | both |
| --- | ---: | ---: | ---: | ---: |
| u3r | 9.94 (k2 1.73, k2b 2.42) | 9.99 (k2 1.78) | 11.33 (k2b 3.81) | 11.38 |
| ks1 | 11.19 (k2 1.96, k2b 2.77) | 11.23 (k2 2.00) | 12.50 (k2b 4.07) | 12.54 |

k2t is 3% slower than k2h: removing 32 of ~60 FMAs a lane and edge saved nothing, so k2h is not issue-bound on its
filters. Its time is the gathers of j's rows and the per-atom chain (records -> rows -> sums -> head). k2bt is 58% slower:
one atom a warp round, with lanes staging one edge each, leaves half the warp idle on ~16-edge rows, and it doubles the
rounds; k2bp's two atoms a warp were worth more than its filter FMAs. **Layer 2's cost is latency and gathers, not
arithmetic: tensor cores do not help it.** What could: fewer bytes gathered per edge (j's receive row is 88 B of FP16:
an 8-bit or shared-exponent form), or more independent gathers in flight per warp (k2h's PL already prefetches records).
The engine's next item moves to layer 1's edge stage (~2.0 ns of the 5.0 in k1 + k3).
**Bound probes (Modal A100, `.tmp_o/modal_v16/results/20261202-170732`, $0.11, timing only, wrong forces).** Bit 29:
k2h / k2bp read the receiver's own rows instead of j's (same instructions, no scattered gathers): u3r layer 2 4.14 ->
3.70 ns (k2 1.73 -> 1.63, k2b 2.41 -> 2.08), ks1 4.71 -> 4.08. Bit 30 (k2bp without j's receive rows): -0.09 / -0.13.
`-DLOUPT_PROBE_L1` (layer 1's basis as trivial values, staging and MMAs kept): k3 -0.13 (u3r) / -0.29 (ks1), k1 not
lower (NaN inputs; unreliable). So the sender gathers are 10-13% of layer 2 and the basis arithmetic a few % of layer 1:
tile-halo staging of the senders' rows (owner's question, 2 Dec) could win at most ~0.2-0.4 ns and is not built. Neither
layer is bound by its arithmetic or its gathers; the time is the per-atom dependent chain, staging (splits, shared
stores, syncs) and occupancy (k2bp 134-200 registers). 5 ns needs less work per step: fewer edges (round ir, rc 4.0 /
4.1 on SrTiO3), the narrow widths (round iq) with engine instances, and shorter per-atom chains in layer 2.

**One layer without A2 on the A100 (Modal, `.tmp_o/modal_v16/results/20261202-171229`, $0.16, both orders within
0.3%).** Layers 0 + 1 = total - k2 - k2b (the bench runs the two-layer build; a one-layer head is not in these), ns/atom-step
at 320K: lmax 2 rc 4.6 / 5.0 / 5.5 6.76 / 8.59 / 8.88; lmax 3 7.54 / 9.24 / 9.48. Accuracy (600-epoch local screens, valid
F): rounds is / it, lmax 3 rc 5.0 11.98, lmax 2 rc 5.0 13.43, lmax 2 rc 4.6 15.71 (just over the bar). So **one layer
moves the SrTiO3 front**: 8.6 ns at 13.4 and 9.2 ns at 12.0 meV/A, against u3r 9.94 at 7.86; rc 4.6 (6.8-7.5 ns) needs
~1 meV/A more. Rounds ir (rc 4.0 8.54, rc 4.1 8.26 on u3r, k2 unchanged) and iq (1,500 epochs: SrTiO3 C 8 + diets 9.37,
C 4 lmax 3 8.06, C 4 + diets 11.21; water C 8 25.35, C 8 + diets 27.71) are inside both bars, timings pending. Pareto
plot: `plans/figs/pareto_2dec_c.png`.

**Learned rank-R radial (`--rad-rank R`, Loup-M16 part B, 2 Dec).** G is linear in the radial functions, so R learned
combinations per (receiver species, sender column) give Gp[i, lm, s, k] = sum_n Wr[zi, s, k, n] G[i, lm, s, n], shared
over l; C1 then reads R columns a block instead of nb (`k_rad_proj` / `k_rad_back` / `k_rad_wgrad`). It is a low-rank
factorisation of C1, but in the engine it halves Phi (16 -> 8 columns at R 2 from nb 4) and so k1 / k3's edge MMAs and
staging. Float64 gradchecks on leto (`.tmp_o/v16/gc_rr.sh`, sm_89): SrTiO3 B2-V R 2, water B2-V nb 8 R 2, metal with
layer-0 columns (`--l0-cs 1 --l0-c 2`) R 3, one-layer SrTiO3 lmax 3 R 2: all pass, worst relative 1.0e-6 (Wr 7e-10).
Round iu (600 epochs): u3r R 2 from nb 4 9.80 (base id7 7.86): +1.9 meV/A, still 5 under the bar; nb 8 R 2 8.91,
nb 8 R 4 7.83 (= base: R 4 from nb 8 buys no accuracy over nb 4). **Verdict for SrTiO3: no engine work.** Its Phi row is
S 4 x nb 4 = 16 columns, exactly the MMA's K 16 (`TcShape` pads SN up to 16), so R 2's 8 columns pad back to 16 and
k1 / k3 gain nothing; R only pays where SN > 16 (water nb 8 x 2 species = 16: none either; the salt c0 2 x nb 8 and
metal 4 species x nb 4-8 = 32: R 2-4 would halve Phi there). Kept as a trainer option for those systems.

**Round it complete (one layer, no A2, 600 epochs, valid F):** lmax 2 rc 4.6 / 4.8 / 5.5: 15.71 / 14.71 / 12.11;
lmax 3 rc 4.6 / 4.8: 14.12 / 13.15 (rc 5.5 running). On the A100's layers 0 + 1 times, **lmax 3 rc 4.6 is 7.54 ns at
14.12** and lmax 2 rc 5.5 8.88 at 12.11. Layer 1's head runs inside k1, so a one-layer model is k0 + k1 + k3 + k0b:
these times include the head (k1 still writes the unused layer-2 sender rows, a slight overestimate). Round iv: 1,500-epoch
confirmations, R 2, cs4 and K3 16 on that point.

**Layer-2 occupancy caps on the A100: adopted (Modal `.tmp_o/modal_v16/results/20261202-172844` and `-173355`,
$0.11 + $0.12, both orders within 0.3%, forces identical to every printed digit).** sm_80 census: k2h bound 1 / 4 / 5 =
130 / 124 / 96 + 88 B stack registers (3 / 4 / 5 blocks an SM); k2bp's production form (EB 2) bound 1 / 3 / 4 = 148 /
146 / 128 + 16 B stack. ns/atom-step:

| model, cell | production 2:18392051 | k2h bound 4 (bit 21) 2:20489203 | + k2bp bound 4 (bits 21 + 22) 2:24683507 |
| --- | ---: | ---: | ---: |
| u3r 320K | 9.89 (k2 1.72, k2b 2.40) | 9.64 (k2 1.47) | **9.44** (k2b 2.19) |
| ks1 320K | 11.16 (k2 1.95, k2b 2.75) | 10.85 (k2 1.66) | **10.64** (k2b 2.53) |
| u3r 135K | 10.50 | 10.18 | **9.98** |
| u3r 40K | 11.78 | 11.85 | **11.65** |

(k2h bound 5 alone: k2 +36%, its spill.) On leto (sm_89, p21) neither cap moved k2bp and k2h stays at 3 blocks
(shared memory), so occupancy matters on the A100 only: **2:24683507 is the A100 base from here** (bits 21 + 22 now mean
k2h bound 4 + k2bp bound 4). This backs the V17 proposal's register argument for layer 2 (the 4-block k2bp still spills
16 B: a scalar / vector split could reach 4-5 blocks without it).

**Tenth literature pass (2 Dec).** Wisevolve Potential Engine (arXiv 2610.17366): NEP at a median 109M atom-steps/s on
an RTX 5090 (9.2 ns/atom-step; 142M on 15M-atom Si), 3.5x over GPUMD 5.9; the paper names only model-shape
specialisation, persistent bound contexts and FP32 potentials, no ablations, no equivariant features. So the scalar-
descriptor state of the art sits at ~7-10 ns: the V16 engine at 7.5-10 ns with l <= 3 features is already in that
class. ILMlip (2611.33538): 1.16e7 atom-steps/s on a B200 (86 ns). Low-rank compression of MTP radial tensors
(2509.04440) and CP-decomposed tensor products (TDN, 2507.01131) report parameter / complexity cuts, no kernel timings;
nothing on learned low-rank radials in message passing with measured speed.

**Water cutoffs (round iw, 1,500 epochs, leto / murphy / trillian; A100 timings Modal
`.tmp_o/modal_v16/results/20261202-174355`, $0.15, random weights, 331,776 atoms, both orders within 0.01 ns).** wl1's
shape (lmax 2, nb 8, nbv 4, Cv 4); timed on the capped base with G's low halves, **2:24650739** (= 24683507 - bit 15;
the caps take 15.11 -> 14.27 ns at wl1's cutoffs).

| rc / rc2 | valid F (bar 34) | A100 ns/atom-step | k1 / k2 / k2b / k3 |
| --- | ---: | ---: | --- |
| 4.5 / 4.4 (wl1) | 25.58 | 14.27 | 2.66 / 2.82 / 4.75 / 3.99 |
| 4.0 / 3.9 | 30.00 | 10.52 | 2.00 / 2.15 / 3.46 / 2.86 |
| 4.0 / 3.6 | 32.14 | **9.74** | 2.00 / 1.93 / 2.90 / 2.86 |
| 4.0 / 3.2 | 34.83 (fails) | 8.53 | 2.00 / 1.47 / 2.13 / 2.87 |
| 3.6 / 3.2 | 40.56 | 8.26 | 1.92 / 1.47 / 2.13 / 2.68 |
| 3.3 / 3.2 | (running) | 7.98 | 1.84 / 1.47 / 2.13 / 2.48 |

Water loses accuracy fast below rc2 3.6 (hydrogen bonds sit at 1.8-2.0 / 2.8 A O-O, their second shell at 3.2-3.6),
and wl1's 3,000 epochs bought only 0.16 over 1,500. Layer 2 saturates at rc2 3.2 (k2 + k2b 3.6 ns, SrTiO3's u3r
values): below it only k1 / k3 move. Water's front: 9.74 ns at 32.1. rc 3.6 = rc2 is refused by the trainer (the
switch is keyed by the cutoff, --ron2 must equal --ron). Part 2 queued: lmax 3 at 4.0 / 3.6, 4.2 / 3.6, 4.0 / 3.4,
3.8 / 3.6.

**Eleventh literature pass (2 Dec, kernels).** FlashTP (ICML 2025) and the O(3) sparse kernel generator (arXiv
2501.13986) fuse the CG tensor product with the neighbour sum so no edge intermediate reaches DRAM, which V16 does by
construction; the generator's gradient identity for force backward is the same reverse-over-edges k3 uses. Neither
reports atom-steps per second. Nothing there beyond LoupMD's own ledger.

**Kernels from LoupMD's foundation-model path (2 Dec, user: "look once more into the loupmd kernels ... headroom without
any new architecture").** A read of LoupMD's generic engine and ledger against V16 ranked: (1) lane-owned 16-byte rows
for layer 2's gathers (LoupMD `I_pack4`, `ilm-ss16-banks`): k2bp read 13 scalar / 8-byte loads an edge a lane from j's
send and receive rows, k2h 5; (2) vectorised phi / dphi staging; (3) hoisting round r + 1's own-row loads; (4)
re-screening k2bp's half form (bit 23) on the A100; (5) double-buffered edge staging in k1, then k3; (6) FP16-accumulated
cross terms for registers; (7) constant-stride weight addressing in the dense phases; (8) k0 / k0b at 16 lanes an atom.
Geometry recompute in k3 stays (LoupMD recomputes too; basis math 0.13 ns of k3); k3's atomics are an upper bound of
~0.4 ns (no A100 timing of `V16_ABL_NOATOM` yet). **(1) built as `LOUPT_V16_PACK=1`** (TcB2v16Bufs::pk; production
PL + P3 k2h and plain k2bp only, other forms keep the old rows): dSend slot k = xm[4k..4k+3], xm[k], vs[0..2][k];
dRecvB slot k = mb[4k..4k+3], md[k], d1b[0..2][k], then d2b[0..2][k] at 32 + 4k. k2bp: 3 loads an edge a lane (two
16-byte, one 8-byte), k2h 1. sm_80 census: k2bp bound 1 / 3 148 / 146 -> 144 / 141, bound 4 still 128 + 16 B stack;
k2h bound 5's stack 88 -> 48 B.

**Packed rows on the A100: adopted, default for lmax 2 (Modal rounds 1-4, `results/20261202-175739`, `-180441`, ...,
`-182136`; $0.17 + 3 x $0.13, A B B A, forces identical to every printed digit).** Final design: k1 writes xm and vs
into the packed slots only (template `PK`, so the unpacked k1 instances keep their exact SASS: 102 / 114 registers);
k2h takes xm[k] by a shuffle from its edge group's first lane and writes the copy xm[k] at 8k + 4 for its own atoms;
k2bp reads the copies. Packing is on only for lmax 2 (`L == 2`, `CV == 4`, production k2h / k2bp bits); lmax 3 keeps
the old rows. Rounds that lost: runtime `pk` branches in k1 spilled lmax 2's k1 16 B (k1 2.00 -> 2.53 ns) and took lmax
3's k1 from 114 to 106 registers (2.15 -> 2.69 ns, also with index selects); copies written in k1 spilled its PK
instance; the shuffle inside k2bp instead of the copies cost k2b ~0.15 ns (2.14 against 2.00). Round 4 (final):

| case | old rows | packed | k2 / k2b old -> packed |
| --- | ---: | ---: | --- |
| SrTiO3 u3r 320K (7.86) | 9.46 | **9.17** | 1.48 / 2.20 -> 1.37 / 2.00 |
| SrTiO3 ks1 320K (6.39, lmax 3) | 10.66 | 10.66 | packing off |
| water 4.0 / 3.6 (32.1) | 9.76 | **9.50** | |
| water 4.0 / 3.9 (30.0) | 10.55 | **10.19** | |

Layer 2 loses 7-9% (k2) and 9% (k2b): the gathers were bound by load instructions, not bytes. k2bp's half form
(bit 23) re-screened on the capped base: k2b 2.20 -> 2.41, rejected on the A100 too. `LOUPT_V16_PACK=0` keeps the old
rows. Open: a packed lmax 3 k1 that keeps 114 registers. Water at rc < 4.0 fails whatever the width (rc 3.6 / 3.2:
lmax 3 40.1, Cv 8 40.1; 3.3 / 3.2 47.7).

**Water cutoffs, round iw part 2 (1,500 epochs, valid F meV/A):** lmax 3 at 4.0 / 3.6 31.36 (lmax 2 32.14), 4.2 / 3.6
30.52, 4.0 / 3.4 **33.40** (inside the bar by 0.6), 3.8 / 3.6 34.17 (fails). Layer 1's cutoff buys more than layer 2's:
round ix pairs rc 4.2-4.6 with rc2 3.0-3.4. Training length barely moves water (wl1 25.58 at 1,500, 25.42 at 3,000).
SrTiO3 without layer 0 at u3r's caps (round iy, lmax 2, nb 4, rc 4.3 / 3.2): 15.93, just outside 15.

**A100 upper bounds and water shapes (Modal `results/20261202-183534`, $0.16; packed rows).** k3 without its
atomics (`V16_ABL_NOATOM`): u3r 2.976 -> 2.902, water 4.0 / 3.6 2.867 -> 2.846: the atomics are 2.5% / 0.7% of k3,
not a target. A trivial edge basis (`LOUPT_PROBE_L1`): k3 -0.13 (u3r) / -0.36 ns (water, nb 8), k1 +0.06 / +0.09
(layout noise): the basis math is small. Water k3 grows with the 16-edge MMA blocks, not the 32-lane passes (rc 4.0
-> 4.4: ~26.8 -> 35.7 edges an atom, passes +64%, blocks +35%, k3 2.87 -> 3.82 = +33%), so packing edges of several
atoms into one pass (a quarter of the lanes idle at SrTiO3's 24 edges) buys little: the MMA blocks cannot mix atoms.
Dropped. Water shapes (ns): 4.0 / 3.4 8.88, 4.2 / 3.2 **8.76**, 4.2 / 3.4 9.36, 4.2 / 3.6 10.00, 4.4 / 3.0 9.45, 4.4 /
3.2 9.78, 4.4 / 3.4 10.38, 4.6 / 3.2 10.17. Round ix (1,500 epochs): 4.2 / 3.2 **32.76** (inside 34), 4.4 / 3.2
31.45, 4.2 / 3.4 31.79. Water's front: 32.76 @ 8.76, 31.79 @ 9.36, 31.45 @ 9.78, 30.52 @ 10.00, 30.00 @ 10.19.

**Twelfth literature pass (2 Dec evening).** FACTO (ByteDance Seed, arXiv 2611.03276): an atom-centred equivariant
foundation model that keeps every learned projection on atoms, so an edge carries only elementwise products of
atom-projected features with shared geometry (rho, xi, chi, Y computed once per pass and reused by every block);
receiver-owned forward sums without atomics; BF16x3 tensor-core FP32 emulation of the atom projections. Speeds: FACTO-XL
~380 ms at 21,952 Si atoms (~17 us an atom-step); custom aggregation alone <= 1.0x at large N, BF16x3 the gain (1.44x
combined). V16 already has both (receiver rows, hi / lo FP16 splits; layer 2 is FACTO's form). Its shared-geometry
store does not pay here: per-edge rows from k1 for k3 would be ~1.5 KB an atom of traffic (~1 ns at A100 bandwidth),
more than recomputing.

**Stall-profile fixes: adopted (ncu on the Modal A100, `results/20261202-184510`; A B B A against dfb619b,
`results/20261202-191240` and `-191849`, $0.13 each, forces and energies identical to every printed digit).** ncu
(`--clock-control none`, SASS-level stall samples): issued IPC k3 1.85, k1 1.93, k2bp 2.31, k2h 1.97, occupancy 15-24%;
the stalls are HMMA dependency chains (k1, k3) and global loads (k2bp long_sb ~28%). In k2bp the packed rows' halves
were split one a register and packed back by PRMTs that waited on the loads (one PRMT 9.7% of k2bp's samples) and
spilled six halves; k2h / k2bp now keep the loaded words whole and read halves at use (sm_80 SASS of the packed k2bp:
PRMT 301 -> 35, STL / LDL 49 / 49 -> 7 / 7; k2h PRMT 203 -> 119, 125 -> 121 registers). k1 loads the tile's species
before the record chain (3.9% of k1's samples waited on it), lmax 2 only: at lmax 3 the early load took k1 2.15 -> 2.63.
ns/atom-step at 320K: u3r 9.19 -> **9.12** (k2 1.370 -> 1.350, k2b 2.003 -> 1.972), water 4.2 / 3.2 8.78 -> **8.73**,
ks1 10.67 -> 10.68 (tie). Remaining kernel items (estimates): s0 in the position row's w (one gather fewer in k1 / k3,
~0.1), dXmb tile-major (~0.06), hiding k1 / k3's start-up chains (~0.2-0.3 if it works), k3's HMMA chains (~0.2-0.4):
kernels alone end near 8.2-8.7 ns on u3r; 5 ns needs less work per step.

**SrTiO3 cutoffs, round iz (600 epochs, valid F, r0 = rc):** rc 4.0 / 3.2 8.49, 4.0 / 3.0 9.62, 4.1 / 3.0 9.44, 4.0 /
3.0 nbv 2 9.97, 3.8 / 3.0 10.12, u3r with rc2 3.0 8.60 (u3r 7.86, bar 15). Water (1,500): 4.2 / 3.0 34.00 (fails), 4.3 /
3.2 32.22, 4.2 / 3.2 nbv 2 32.96. SrTiO3 has margin down to rc 3.8: round jb goes to 3.4 / 2.8.

**Thirteenth literature pass: DeepTensorMoment (arXiv 2611.40243, IAPCM, 30 Nov).** Its smallest model (K16-M3, 180K
parameters; the paper's "XXS" is not defined, this is the best match) is one layer of atom-centred moments P_l = sum_e
H_e Y_l, l <= 2, 16 channels at rc 6 A, a power-spectrum readout (per-channel norms, no cross-channel products) and a
4 x 64 MLP: NEP-like. The edge weights come from a 3 x 256 radial MLP on 16 Gaussians and pair features of a fixed
18-number orbital fingerprint per element (c_ij = [chi_i, chi_j, chi_i chi_j, |chi_i - chi_j|, chi_i + chi_j]), which
tabulates per pair at inference. Speed: up to 105.5M atom-steps/s on an RTX 5090 (~9.5 ns; model not named), with the
5090 ~2x the A100 in its own table (~19 ns on the A100); accuracy 155 meV/A force RMSE on its alloy set. Not ported: our
one-layer screens are this class and lose 3-9x on SrTiO3. Tested instead (round es, workstations): its geometric loss
weights (`--e-sched 1`: energy 1 -> 4000 up to the tail, forces 100; `2`: energy 0.1 -> 4000 and forces 100 -> 30; the
step schedule stays the default) and a richer learned radial (nb 12 with `--rad-rank`, the linear form of its per-pair
radial MLP for 2-3 species). Its fingerprint chemistry equals a learned species table for per-system students (a
learned map on independent fingerprints spans any table); it matters only for one model over many elements.
Round es (600 epochs SrTiO3, 1,500 water; valid F): SrTiO3 base 7.83, `--e-sched 1` 8.28, `2` 8.73, nb 12 + rad-rank 4
7.90; water (rc 4.2 / 3.2 / 2.6) base 32.84, `1` 32.91, `2` 33.50, nb 12 + rad-rank 8 32.49. No gain worth its cost:
the defaults stay.

**SrTiO3 cutoffs, round jb (600 epochs, valid F, r0 = rc):** rc / rc2 3.8 / 3.2 **8.96**, 3.6 / 3.2 9.76, 4.0 / 2.8
11.11, 3.6 / 3.0 11.30, 3.6 / 2.8 13.49, 3.4 / 2.8 15.73 (over the bar). Layer 2's cutoff matters more than layer 1's:
3.2 holds SrTiO3 near 9-10 down to rc 3.6.

**B200 (Modal, sm_100, 148 SMs at 1,965 MHz: SMs x clock 1.91x the A100; `.tmp_o/modal_v16/results/20261202-192839`
with ncu, `-195115`; $1.02 in all).** The A100 builds' kernels run 2.0x the A100, as latency-bound code should: the
engine's issue rate scales with SMs and clock, not with the tensor cores. Two sm_100 changes (now the defaults,
`__CUDA_ARCH__` 1000-1199): k3 at 7 blocks an SM (151 -> 128 registers + 16 B stack: k3 -10.6%) and k1 at 9 (110 -> 96
registers: k1 -4% after k3's cap; `LOUPT_K1_LB`: an explicit second launch-bounds argument of 1 moved k1 to 192
registers, +45%, so elsewhere the macro gives none). Bit 24 (k3's two warps a tile) off on the B200. ns/atom-step at
320K: **u3r 4.23** (k0 0.14, k1 0.93, k2 0.69, k2b 1.00, k3 1.30, k0b 0.18), **water 4.2 / 3.2 4.23**; u3r at 878K
4.05. sm_80 SASS of u3r's and water's k1 / k3 unchanged by the macros (md5 against 7b746fb's build). Owner, same night:
try for **under 1 ns on the B200 with a one-layer model, as a demonstration** (it need not meet the bar). Today's
one-layer cost there is k0 + k1 + k3 + k0b ~2.5 ns; the route is a short cutoff, lmax 2, no layer 0 and section 9's
fused one-layer kernel (forward, head and reverse in one pass: no G store / reload, no second tile start, no layer-2
sends); round kb screens one-layer SrTiO3 at rc 3.8-4.2 for the shape.

**One-layer engine path and chunked edges (2 Dec 2026 night).** `LOUPT_V16_ONE=1` (bench) runs the one-layer student:
k1 without the vector sends, dSend, dVr, dHh or xm; k3 with dE/dh1 = scale u1 (no Wx, dHb, dXmb or dVsb); no k2 / k2b.
The bench checks it against the trainer with u2 zeroed (2.67 meV/A at PD 3). `LOUPT_V16_CH=1` (OPT 2048, on the fold
OPT 483 / 451 at PD 3 and PD 2) runs k1's and k3's edges in chunks of at most 16 (one MMA k step), two chunks a pass,
so consecutive atoms share a pass. Two-layer forces are identical to the per-atom loop's. The gain is small: k1 -2%,
k3 -6% at rc 3.6 (leto), k3 -11% at rc 3.6 on the A100 (2.63 -> 2.35), +5% at rc 4.3. CH stays opt-in. The production
instances' sm_80 SASS is unchanged apart from branch offsets: the same 11,336 k1 instructions, and k3's md5 matches.

Round kb-kd (SrTiO3, one layer, valid F at 600 epochs): layer 0 is required. Without it: rc 4.2 71.9, 3.6 120.5. With
it, lmax 2: rc 4.2 20.2, 4.0 23.8, 3.8 25.8, 3.6 29.1, 3.4 32.6. lmax 3 at rc 3.6: 28.0. Two layers at short cutoffs:
rc / rc2 3.4 / 3.2 **11.77**, 3.3 / 3.2 14.05, and 3.6 / 3.2 at 1,500 epochs 9.43.

Measured one-layer cost (A100-SXM4, 320K atoms, PD 2 = 2:23634931, `.tmp_o/modal_v16/results/20261202-203146`,
`-203600`): rc 3.6 **3.97 ns** (k0 0.29, k1 1.16, k3 2.11, k0b 0.39), rc 3.3 3.60, rc 4.0 5.03, rc 4.6 5.85; PD 3 4.78.
PD 2 deviates 7.46 meV/A from the FP32 trainer (FP16 weights; fine under `--round16`). At the B200's measured 2.0x
that is ~2.0 ns, so the demonstration needs half. ncu at rc 3.6 PD 2, in warp instructions an atom: k0 82, k0b 111,
k1 393, k3 588, 1,174 in all. At full issue that is 1.93 ns on the A100 and 1.04 ns on the B200. Issue is the limit:
k3 runs 166 registers at 12 warps an SM (issue slots 47% busy), k1 118 registers (57%). So the route needs both more
issue (fewer registers or more independent work a warp) and ~25% fewer instructions: the fused one-layer kernel,
cheaper staging, and k0 / k0b folded into the tile kernels.

**k3 at 7 blocks an SM on sm_80, and k3's lane-per-edge backward (2 Dec 2026 night).** `LOUPT_K3_MINB` on sm_80 is
now 7 (8 gives the same times): k3 -10% again; u3r HI 9.04 -> 8.72 ns, one-layer rc 3.6 3.99 -> 3.76 (A100 80GB PCIe,
`results/20261202-205051`), deviations unchanged. `LOUPT_V16_SB=1` (OPT 4096; NB 4 shapes with G's high halves and the
fold; PD 2 and PD 3, with or without CH) replaces k3's edge backward MMA with per-lane FP32: store_gb writes dG's rows
in FP32 into their own G slots (read before), and each lane takes one edge: dE/dY_lm = sum_n phi_n (dG[lm][s,n] +
q dG[lm][C0,n]), dE/dphi from the same rows (18 float4 shared loads, ~150 FMAs an edge). Edges are packed flat, 32 a
pass across the warp's 16 atoms (prefix sum, a binary search for each lane's atom, a segmented shuffle sum for the
receivers' forces). Forces are identical to the MMA path at every variant (local sm_120 and A100). A100-SXM4 40GB,
320K atoms (`results/20261202-211138`, two passes): one-layer rc 3.6 3.81 -> **3.43** (k3 1.91 -> 1.53), rc 3.3
**3.18**; two-layer CH PD 2 rc 3.6 7.15, rc 3.3 6.94; **u3r HI (PD 3) 8.79 -> 8.42** (k3 2.66 -> 2.29, 4.83 meV/A
unchanged); u3r PD 2 7.90 (12.3 meV/A). The chunked packing (16-edge chunks) gave k3 1.61 at rc 3.6; flat 1.53. ncu of
the flat k3 (one layer, rc 3.3): 115M instructions (MMA path 188M at rc 3.6), 128 registers, 25% theoretical
occupancy. With k1 at PE 2 (2:23766003) SB is 3.40 but deviates 18.7-20.7 meV/A: rejected. SB stays opt-in until the
B200 and water (NB 8, no SB yet) are measured.

Round ke-kf (SrTiO3 valid F, 1,500 epochs unless noted): two-layer rc / rc2 3.4 / 3.2 11.33, 3.3 / 3.2 **13.34** (inside
the bar), 3.4 / 3.0 13.10 (600), 3.5 / 3.2 10.55 (600); one-layer lmax 2 rc 3.6 28.80, rc 4.2 19.72. So one layer stays
outside the 15 bar up to rc 4.2; the B200 one-layer demo reports its accuracy, not the bar.

**Fused one-layer kernel rejected; register caps; B200 measurement (2 Dec 2026 night).** `kt_v16_k13` (k1's body then
k3's on the same tile, G kept in shared memory; patch in `.tmp_o/v16/fused_k13.patch`, not committed): forces
identical, but k1 + k3 2.69 ns against 2.55 separately (A100-SXM4, rc 3.3, `results/20261202-213457`). ncu: DRAM 23%
busy, so the intermediates' round trip (~1.3 KB an atom) never cost much; the fused kernel runs k1's half at k3's 128
registers (25% occupancy) and spills 200-380 B. Turning the kernels into device functions also changed the SASS of
1,170 of 1,278 k1 / k3 instances (one-layer +1%), so the refactor was reverted with it. Register caps on the A100
(`results/20261202-220336`, one layer rc 3.3, SB): k3 MINB 10 / 12 +0.21 / +0.31 ns, k1 MINB 8 / 10 / 12 +0.02 / +0.04 /
+0.10; the defaults stay. Bit 24 off (PD 2 = 2:6857715) gains on the A100 too: k0b 0.36 -> 0.28, one layer rc 3.3 **3.10**.

B200 (`results/20261202-221240`, $0.47): one layer rc 3.3 SB **1.49 ns** (k0 0.105, k1 0.595, k3 0.634, k0b 0.141;
MMA backward 1.69), rc 3.6 1.61; two-layer u3r **4.21 -> 3.88** with SB (k3 1.29 -> 0.97), two-layer rc 3.3 / 3.2 SB
3.27. B200 / A100 2.08 for the one-layer pass, k3 (FP32) 2.29. k3 MINB 8 on sm_100: the same. The <1 ns demonstration
needs a third less: k1's edge loop is next (k1 and k3 now equal).

Round kf-kg (SrTiO3 valid F, 1,500 epochs): **one layer at rc 5.0 12.02 (inside the bar)**, rc 4.6 15.30, rc 3.3 34.88
(the B200 demonstration's shape), lmax 3 rc 4.2 18.22; two layers rc / rc2 3.4 / 3.0 13.14, 3.3 / 3.0 15.28, 3.2 / 3.0
19.41, 3.3 / 2.8 17.48. Round kg maps the one-layer frontier at rc 4.4-5.5, lmax 3, r0 3.6-4.2 and 3,000 epochs.

**Literature pass (2 Dec 2026 night).** No published MLIP below ~2 ns/atom-step was found (fastest equivariant:
ILMlip S on a B200, arXiv 2611.33538, ~45 ns through LAMMPS at 1M atoms; NEP / Wisevolve, not equivariant, ~7-9 ns on an
RTX 5090, arXiv 2610.17366). Candidates for the edge loops: (1) one pair object per unordered bond for both directions
(ILMlip: Y_lm(-r) = (-1)^l Y_lm(r)), halving edge_basis in k1 and k3; (2) per-element cut-offs (ILMlip: a pair uses the
larger of its elements' cut-offs), fewer edges everywhere, needs the trainer; (3) a cubic Hermite table over (species
pair, r) for the radial part and its derivative (JET-MLIPs, arXiv 2611.31865), replacing basis + envelope arithmetic;
(4) keep the edge step a rank-1 product and all mixing on per-atom tensor-core GEMMs (already the V16 layout).
BF16x9 / TF32x3 GEMMs (NVIDIA blog, Oct 2026) concern GEMM-bound models, not this one.

**B200 below 1 ns/atom-step (2 Dec 2026 late; the owner's feasibility demonstration, accuracy not required).** The
one-layer pass needed a chunked instance for shapes without K3 (c9b8dbc: OPT 99 | 2048 / | 4096 at lmax 1; before, ONE
fell to OPT 99, ran k1's two-layer form and skipped k2 / k2b, 3.5-6 eV/A off) and an instance without layer 0
(3695b6a: S 3 C0 0, no k0b). B200, PD2N, SB, three passes each (results 20261202-221240 / -223019 / -223951):

| one-layer shape (SrTiO3) | B200 ns/atom-step | k1 / k3 | engine vs trainer | valid F (1,500 epochs) |
|---|---|---|---|---|
| lmax 1, no K3, no layer 0, rc 3.3 | **0.75** (MMA backward 1.00) | 0.39 / 0.30 | 2.36 meV/A | 132.0 (kh8) |
| same, rc 3.6 | 0.81 | 0.42 / 0.33 | 2.41 | 126.1 (kh9) |
| lmax 1, no K3, layer 0 c 1, rc 3.3 | 1.09 | 0.41 / 0.41 | 2.55 | 51.5 (kg11) |
| lmax 2, K3 8, rc 3.3 | 1.50 | 0.60 / 0.64 | 6.56 | 34.9 |
| lmax 2, rc 5.0 (in the bar) | 2.98 | 1.15 / 1.37 | 13.6 | 12.0 |
| lmax 3, rc 5.0 (in the bar) | 3.78 | 1.34 / 1.97 | 4.60 | 10.4 (3,000 ep: 10.1) |

Without the compressed layer 0 the one-layer student loses most of its accuracy (51 -> 132 meV/A); the sub-ns shape is
a speed demonstration only. Round kh also put the one-layer lmax 3 student inside the bar at rc 4.8 (11.87) and rc 4.6
(13.48); rc 4.4 15.08. Two-layer 3.2 / 3.2 (kf8 again, no --ron2): 17.85.

**A100 round 8 (2 Dec 2026 late; results 20261202-224749): one layer beats two inside the SrTiO3 bar.** PD2N, SB, two
passes (identical to 0.01 ns). The one-layer pass has no k2 / k2b, so a wider cut-off on one layer costs less than the
second layer did:

| SrTiO3 student | A100 ns/atom-step (k0 / k1 / k3 / k0b) | valid F meV/A |
|---|---|---|
| one layer, lmax 2, rc 4.6 | **5.01** (0.47 / 1.64 / 2.35 / 0.53) | 15.30 (1,500 ep), 15.06 (3,000) |
| one layer, lmax 2, rc 5.0 | 6.52 | 12.0 |
| one layer, lmax 3, rc 4.4 | 6.08 | 15.08 (1,500) |
| one layer, lmax 3, rc 4.6 | 6.59 | 13.48 (1,500) |
| one layer, lmax 3, rc 4.8 | 7.64 | 11.87 (1,500) |
| one layer, lmax 3, rc 5.0 | 8.50 | 10.14 (3,000) |
| two layers u3r HI SB (lmax 2, rc 4.3) | 8.39 (round 7) | in the bar |
| one layer, lmax 1, no K3, rc 3.3 (layer 0 / none) | 2.26 / 1.59 | 51.5 / 132 |

The 5 ns point is one layer at lmax 2, rc 4.6, 0.06 meV/A above the bar; round ki trains it longer and at rc 4.7 / 4.8.
k3 is the largest kernel in every one-layer shape (45-55%).

**Literature pass 2 (2 Dec 2026 late; abstracts unless noted).** Still nothing published below ~10 ns/atom-step on one
GPU. Closest design: DPA4C (arXiv 2608.19041, Aug 2026; partly read): one equivariant layer, 6 A, a quintic Hermite
radial table shared across species with per-type-pair coefficients, one fused kernel (CSR edges by receiver, a warp an
atom, messages in registers, backward recomputes messages, forces without atomics); Nano ~61 ns/atom-step on an H20 at
OMat24 force MAE 140 meV/A. Its companion (2610.23643) names the single 6 A field as the medium-range accuracy limit,
as our one-layer cut-off scan shows. For the student's accuracy at no inference cost: Hessian-vector-product
distillation (2501.09009, ICLR 2025; truncated sparse Hessians 2609.20510), the teacher's per-atom energies as targets
(2502.05379), teacher-labelled synthetic structures (2506.10956, SevenNet-Nano 2604.10887). For edges: smooth dynamic
cut-offs to a target neighbour count (2601.21147, up to 2x on MACE / NequIP), FACTO (2611.03276: atom-side mixing,
fused edge reductions, register accumulation with FP32 emulation). Tensor-product-free equivariance (Geodite
2601.15492, NEMP 2508.16086) and learned TP skipping (BranchIP 2610.02013) target wider models than ours. GRACE / ACE
Pareto truncation review: 2611.22444. Next to try: per-atom teacher energies and dynamic cut-offs in the trainer.

**One layer: the ablation and the MD margin (2 Dec 2026 late).** Why the V16 one-layer SrTiO3 student beats the old
one-layer S1 students (lmax 3, rc 5.0, 1,500 epochs, valid F meV/A): full 10.39; without K3 11.82; without layer 0
38.38; without both 39.47 (old S1a, r 5.5: 30.6). Layer 0 (the two-body scalar pass whose per-atom output layer 1
reads from its neighbours) is the gain; K3 adds ~12%.

MD margin (hgmn-metanet section 7's ramp: Langevin 900 -> 5,000 K over 4 ps, friction 0.01/fs, dt 1 fs, frame 0 of
valid, 2 blocks x 3 seeds; `--md-init` brought over from hgmn-metanet 474a779; local 5060 Ti). Mean onset (a
surviving block counts at 5,000 K); within-checkpoint sd ~300 K as in the zoo:

| student | epochs | valid F | onset K |
|---|---|---|---|
| two layers u3r rc2 3.0 (iz1) | 600 | 8.60 | 4,675 (3 of 6 blocks survive) |
| one layer lmax 2 rc 4.7 (ki8) | 3,000 | 14.28 | 3,650 |
| two layers u3r (es0) | 600 | 7.83 | 3,565 |
| one layer lmax 3 rc 4.4 (kh2) | 1,500 | 15.08 | 3,548 |
| one layer lmax 3 rc 5.0 (kh7) | 3,000 | 10.14 | 3,514 |
| one layer lmax 2 rc 4.6 (ki7) | 6,000 | 14.95 | 3,087 |
| one layer lmax 3 rc 5.0 (kg3) | 1,500 | 10.39 | 3,070 |
| one layer lmax 2 rc 5.0 (kg4 / kf6) | 3,000 / 1,500 | 12.01 / 12.02 | 3,001 / 2,796 |
| one layer lmax 2 rc 4.6 (kf4 / kg6) | 1,500 / 3,000 | 15.30 / 15.06 | 2,933 / 2,660 |
| one layer lmax 2 rc 4.8 (ki9) | 3,000 | 13.46 | 2,352 |
| one layer lmax 3 rc 4.4 (ki3) | 3,000 | 14.76 | 2,250 |
| two layers rc 3.3 / 3.0 (kf1) | 1,500 | 15.28 | 2,156 (4 blocks) |

Every block blew far above SrTiO3's 600 K training data (first onset 1,925 K). Training length has no consistent sign
here (rc 4.4 lmax 3: 3,548 -> 2,250 at 1,500 -> 3,000 epochs; rc 5.0 lmax 3: 3,070 -> 3,514; rc 4.6 lmax 2: 2,933 /
2,660 / 3,087 at 1,500 / 3,000 / 6,000), and neighbouring cut-offs differ by ~1,300 K (ki8 3,650 against ki9 2,352):
the margin varies per run (seed-like), so a finalist needs its own label and more than one training seed. The
two-layer u3r students were trained 600 epochs (screen length), so the one- against two-layer comparison is not at
equal training. Parity of the MD build (-DLOUPT_NO_TC -DLOUPT_MAXL=4, as the screen's loupt_f32_es) with the logged
valid F was not printed by the probe; the onsets sit in the zoo's range (median 3,730 K).

**More data and hot data do not buy MD margin (rounds kk / kl, 3 Dec 2026; `.tmp_o/md_ramp/summ4.out`).** One layer,
lmax 2, rc 4.7, 3,000 epochs, three training seeds each; teacher frames from MH-1 (omat_pbe head, per-atom energies
added). The second training set is 2x the frames at the same temperatures. The hot set adds frames at 900 / 1,500 K.

| training set | valid F (meV/A) | mean onset (K), per seed |
|---|---|---|
| 1x (ki8, kk4, kk5) | 14.28 / 14.24 / 14.33 | 3,650 / 2,984 / 3,309 (mean 3,314) |
| 2x (kk1-3) | 13.94 / 13.68 / 13.86 | 2,267 / 3,668 / 2,472 (mean 2,802) |
| hot (kl1-3) | 14.58 / 14.57 / 14.64 | 2,403 / 2,250 / 2,540 (mean 2,398) |

lmax 3, rc 4.6: 1x 3,292 / 3,052, 2x 4,744 / 2,625, hot 2,762 / 3,992. 2x data buys ~0.4 meV/A; hot frames cost
~0.3 meV/A at the target temperatures and no margin. The scatter across seeds (~600 K) is larger than any data effect.

**Fourteenth literature pass: MD stability (3 Dec 2026).** Regularity priors for linear ACE (arXiv 2601.15072; Tikhonov
weights growing with the radial and angular degrees, exp(sigma_n^2 n^2 + sigma_l^2 l^2), a SOAP-like Gaussian broadening
of sigma ~1 A): Si compression ramp unstable without the prior and stable with it, relaxation failures 11% -> <1%, aspirin
MD ~10x longer, no fit or inference cost. BSCT / Force Smoothness Deviation (arXiv 2602.04861, ICML 2026): rigid bond
scans from 0.5x to 2x the covalent-radius sum, FSD = max over the scan of |d/dalpha log(|dF_model|^2 / |dF_ref|^2)|; it ranks
MD stability at 2,000 K for 1/60 of the MD cost (molecular only, weaker at 3,000-5,000 K). DICE (2611.30229) and
foundation-model distillation (2611.14948, 2506.10956): distilled students run stable MD where direct fine-tunes did
not; Hessian distillation (2501.09009). Physics-informed pretraining on simple pair potentials (2602.19592).
What applies here, none built yet (the session's shell broke):
1. **Radial regularity prior** in the trainer: weight decay on the radial weights (C1's n columns, W2, layer 0's radial
   table) scaled by exp(sigma^2 n^2) of the Chebyshev degree n, and by l for the angular rows. A Chebyshev basis with
   high-n weights left free is the likely source of spurious short-range minima. No inference cost.
2. **A periodic FSD screen** instead of the 4 ps ramp for ranking: rigid scans of one atom (or a pair) towards a
   neighbour, from the equilibrium cell down to 0.5x the bond, with the teacher (MH-1) as the reference. The score is FSD
   above plus the sign of the force at the shortest distances (repulsive or not). Minutes on the CPU against ~1 h of
   ramps; check its rank correlation with summ4's 30 labelled students before relying on it.
3. **Teacher-labelled close-contact frames** (2506.10956's synthetic structures): rattle 0.1-0.3 A and compressed cells
   (0.85-0.95 a), a few percent of the set. The hot frames sampled the teacher's own thermal states, not the student's
   failure region.
4. Hessian-vector-product distillation (2501.09009) for the curvature the forces miss; it costs a second-order pass in
   the native trainer, so after 1-3.
Order: 2 (the screen, then re-rank the 30 labelled students), 1 and 3 as round km on the lmax 2 rc 4.7 shape with three
seeds, then the ramp on the screen's best.

**Fifteenth literature pass: cut-offs per atom and per element (3 Dec 2026).** Flexible cut-off learning (arXiv
2603.10205) trains with randomly sampled per-atom cut-offs, so the cut-off is chosen after training. On molecular
crystals, optimised per-atom / per-element cut-offs cut the cost by over 60% for under 1% more force error (a MACE variant
on MAD). Smooth dynamic cut-offs (2601.21147, ICML 2026) shrink each atom's cut-off to a target neighbour count: up to
2.0x inference for MACE / NequIP / Orb / TensorNet at +2-3 meV/A. Large-radius elements (Cs, Rb) lose the most. For us,
k1 / k3 scale with the edge count. The one-layer students are bound by the cut-off: rc 4.6 -> 5.0 is 5.0 -> 6.5 ns on
the A100, 15.3 -> 12.0 meV/A. So a per-species-pair cut-off rc_ab is the closest lever "for any structure": a long rc
only for the pairs that need it (SrTiO3 Sr-O / O-O; water's O-O hydrogen-bond shell), short for the rest. It needs the
trainer's edge list and switch keyed by (z_i, z_j) and the engine's lists built with the largest rc_ab and filtered per
pair. Next to screen after `--rad-prior`: train with sampled per-pair cut-offs (2603.10205's recipe), then pick rc_ab
per system on valid F against the edge count.
Sources: [2603.10205](https://arxiv.org/abs/2603.10205), [2601.21147](https://arxiv.org/abs/2601.21147), Allegro kernels
[2504.16068](https://arxiv.org/abs/2504.16068), CG kernel generator [2501.13986](https://arxiv.org/abs/2501.13986).

**B200 kernels, round f (3 Dec 2026; Modal B200, `results/20261203-010617`, $0.95, three builds x three passes,
order rotated, forces identical to every printed digit).** sm_100 changes against HEAD ca29c02:
- (A) `v16_add3`: one of a force row's three atomics as a float2 `atomicAdd`, on sm_90+.
- (B) A two-stage record fetch in k3's lane-per-edge loop.
- (C) The SB contraction in packed FP32 (`__ffma2_rn` / `__fmul2_rn`; nvcc emits no FFMA2 by itself).

ns/atom-step at 320K, PD2N, SB:

| shape | HEAD | + A + B (`-DLOUPT_NO_F32X2`) | + C | k3 HEAD -> + C |
|---|---|---|---|---|
| one layer lmax 2 rc 4.7 | 2.570 | 2.529 | **2.517** (-2.1%) | 1.138 -> 1.083 |
| one layer lmax 3 rc 4.6 | 2.967 | 2.894 | **2.805** (-5.5%) | 1.504 -> 1.344 |
| one layer lmax 2 rc 5.0 | 3.002 | 2.942 | **2.917** (-2.8%) | 1.373 -> 1.289 |
| demo lmax 1, no layer 0, rc 3.3 | **0.754** | 0.787 | 0.782 (+3.7%) | 0.304 -> 0.331 |

On leto (sm_89) A + B: lmax 3 -1.2% (k3 6.10 -> 5.94), lmax 2 a tie. The demo's loss is A or B: the tree now runs B
only from lmax `LOUPT_K3_TWO_MINL` (default 2) and `-DLOUPT_NO_V2ATOM` switches A off; round g (`b200g.py`, staged, not
run) separates them. It also times the packed FP16 split (split<PREC>'s lo terms as one FFMA2 + one FMUL2, exact) and
k1 at 8 / 7 blocks: k1 on sm_100 sits at 96 registers with 24-56 B of stack in every one-layer instance. Its ncu pass
asks what bounds k1 / k3 on Blackwell. Neither tree change has run on a GPU yet. Census
(`.tmp_o/v16/census4.out` / `census5.out`): no new stack, the lmax 2 k3 instance 128 -> 126 registers.

**Blackwell features: what the kernels use and the plan (3 Dec 2026; owner: "implement all of the features and then
think how to make use of it better").** Today the V16 kernels on sm_100 use only Ampere-era tensor-core forms: warp
`mma.sync` m16n8k16 FP16 with split operands, `ldmatrix`, `cp.async`, plus the two sm_90+ / sm_100 additions above
(float2 atomics, FFMA2). Not used: tcgen05 MMA with TMEM accumulators, TMA bulk copies, clusters / distributed shared
memory, mbarrier pipelines.
- **tcgen05 (the main one).** k1 / k3 are issue-bound (instruction census: k1 393, k3 588 per atom). tcgen05 removes
  the per-warp `mma.sync`, the `ldmatrix` of A and the per-lane `ldw` of B in the dense phases: one thread issues an
  M = 128 product reading both operands from shared memory by descriptor. The dense phase of 128 atoms (8 of today's
  tiles) becomes NLM x 2 tcgen05 instructions (OPT & 32: A = G's high halves, B high and low). The edge phase (G_i =
  Y_i^T Phi_i, M = NLM <= 16 a receiver) stays on `mma.sync`: an M = 64 / 128 product would pad each atom's rows 4-8x.
- **Species concatenation.** With all S species' weights side by side along N (N 32 -> 96 at S 3), every row of the
  M = 128 product takes its own species' columns: the 3x tensor work is idle-pipe time, and it costs no extra
  instructions. So tiles need no longer be single-species (`loupt.cu`: species-sorted tiles of 16 atoms).
- **That is what makes clusters useful.** With species-sorted tiles a receiver's neighbours (mostly other species) sit
  in far tiles, so neither shared-memory nor cluster-local force sums can catch them. Spatial, mixed-species groups of
  128 atoms in clusters of 2-4 CTAs would keep most sender forces (and dDs) inside the cluster (`red.shared::cluster`
  into the owning CTA's rows, one global atomic a row at the end), and make sender gathers (positions, s_j) cache-local.
  Round h times all force atomics out (`-DV16_ABL_NOATOM`): the upper bound of what this could save.
- **TMA.** Per tile G is 4.6 KB (lmax 2, high halves): `cp.async.bulk` + mbarrier saves ~9 issue slots a lane, too
  little alone; it belongs to the tcgen05 port, where operand tiles land in the canonical layout without thread
  stores. TMA's `gather4` loads 4 rows of a 2-D tensor per instruction; the per-lane LDG of a warp already gathers 32
  edges per instruction, so it would not reduce issue for the edge records.
- **Step 1, in round h (`tc05_bench.cu`, `src/train/loupt/bench/`, compiled for sm_100a):** the primitives (TMEM alloc,
  smem descriptors, `tcgen05.mma.kind::f16`, commit -> mbarrier, `tcgen05.ld`) checked on the B200 against FP64 under
  four readings of the no-swizzle descriptor's byte offsets, and the dense-phase GEMM timed as tcgen05 (N 32, N 96
  species-concatenated) against the `mma.sync` form on the same operands. Then: port k3's dense reverse (the largest
  kernel), then k1's dense forward, then the spatial tiles and the cluster sums.

**B200 round h (3 Dec 2026; `results/20261203-092919`, $0.62).** (1) `tc05_bench`: the tcgen05 primitives work. With the
no-swizzle K-major layout, the descriptor's LBO is the K-direction core-matrix stride and SBO the 8-row-group stride
(both placements of the cores pass); D = Ah Bh and the cross term X match FP64 to 1e-6 at N 32 and at the
species-concatenated N 96. The swapped reading is wrong, and its N 96 case faulted (Xid 13), which stopped the run
before the rate part: rerun with the valid readings only. (2) All force atomics of `v16_add3` timed out
(`-DV16_ABL_NOATOM`, wrong forces), ns/atom-step, three passes identical to 0.003:

| shape | current tree | no force atomics | k3 |
|---|---|---|---|
| one layer lmax 2 rc 4.7 | 2.478 | 2.405 (-2.9%) | 1.071 -> 0.998 |
| one layer lmax 3 rc 4.6 | 2.736 | 2.665 (-2.6%) | 1.307 -> 1.244 |
| demo lmax 1, no layer 0 | 0.764 | 0.740 (-3.1%) | 0.329 -> 0.303 |

So the force atomics cost at most ~3% on the B200; spatial 4-CTA clusters would keep ~66% of the sender edges local
(SrTiO3 at rc 4.7, `.tmp_o/v16/halo_frac.py`: 49% in a Morton group of 128 atoms, 66% in 512, against 29% in today's
species-sorted 512): at most ~2%, after the tcgen05 port. The current tree (two-stage fetch from lmax 2, packed FFMA2
split) is 2.478 / 2.736 against round f's 2.517 / 2.805.

### Round km (3 Dec): radial regularity prior, SrTiO3 lmax 2 rc 4.7, 3,000 epochs

| run | prior | valid F (meV/A) | ramp blown | mean onset |
|---|---|---|---|---|
| km0 | none | 14.23 | 6/6 | 2,745 K |
| km1 | 1e-4 | 15.58 | 6/6 | 2,608 K |
| km2 | 3e-4 | 16.16 | 6/6 | 2,677 K |
| km3 | 1e-3 | 17.22 | 6/6 | 2,950 K |
| km4 | 3e-4, sn 1 | 18.83 | 6/6 | 3,326 K |

No run survives the ramp, and the onsets stay inside the seed spread of identical configs (ki8 3,650 K vs km0 2,745 K).
The prior costs accuracy and buys no stability. Dropped; `--rad-prior` stays in the trainer, default off.

### B200 round i (3 Dec 2026, Modal, $0.88): k1 producer/consumer barrier, pass-loop unrolls, tcgen05 rate

ns/atom-step, median of three passes (orders a b c d / d c b a / b d a c); forces identical across builds.

| build | L2_47 (k1 / k3) | L3_46 (k1 / k3) | demo |
|---|---|---|---|
| a: tree (per-lmax k1 MINB, lmax 2 scalar atomics, ballot segmented sum) | 2.439 (0.973 / 1.037) | 2.686 (0.966-0.973 / 1.299) | 0.764 |
| b: a + LOUPT_K1_ARRIVE | 2.471 (1.005 / 1.037) | 2.690 | 0.774 |
| c: a + LOUPT_K1_UNR=2 LOUPT_K3_UNR=2 | 2.623 (1.062 / 1.128) | 3.047 (1.076 / 1.537) | 0.806 |
| d: b + c | 2.653 | 3.10 | 0.814 |

- Producer/consumer barrier: rejected. The per-element global stores of G (STG.32 per fragment pair) cost k1 3% more
  than the barrier wait they remove: the 25% barrier stall samples were off the critical path.
- Unroll 2 of the pass loops: rejected (k3 +9-18%); the rotation MOVs are cheaper than the larger body.
- tcgen05 against mma.sync on the dense phase's GEMM (tc05_bench): 1.00-1.03 at NLM 9 (N 32 / 96), 0.97 at NLM 16. No
  rate gain at these sizes; with HMMA at 2-4% of k1 / k3's instructions the port is off the list.
- Cross-round spread: build a's demo reads 0.764 here and in round h, 0.748 in round g (same code paths): compare only
  within a round.

Precision (local, correctness only, bench shapes vs the FP32 trainer, rms diff / rms F): production split binary16
1.3e-3 (L2) / 2.7e-3 (L3); PE 2 3.1e-3 / 3.5e-3; every MMA operand one binary16 (PE 1 PD 1) 3.8e-3 / 4.2e-3. At rms F
0.6-1.0 eV/A that is ~3-4 meV/A against the student's ~14 meV/A from the teacher (+0.5 meV/A in quadrature). bf16x3 would
keep fewer bits than the current split for the same three MMAs; single bf16 ~8x the binary16 error.

### Round kn (3 Dec): melt data and per-pair cut-offs (lmax 2 rc 4.7, km0 recipe; ramp 300 -> 5,000 K, 6 runs each)

| run | data / cut-offs | edges/atom | valid_F meV/A | blown | mean onset |
|---|---|---|---|---|---|
| km0 | train, rc 4.7 | 36.3 | 14.23 | 6/6 | 2745 K |
| kg4 | train, rc 5.0 | 48.0 | 12.01 | 6/6 | 3001 K |
| kn0/1/2 | train_melt (to 5,000 K), seeds 1-3 | 36.3 | 18.85 / 18.96 / 18.99 | 0/6 each | none |
| kp1 | O-O, Sr-O 5.1 | 49.1 | 13.27 | 6/6 | 3548 K |
| kp2 | O-* 5.1, cation pairs 4.3 | 49.3 | 12.04 | 6/6 | 2950 K |
| kp3 | O-O, Sr-O 5.1, cations 4.2 | - | 14.22 | 6/6 | 2745 K |
| kp4 | O-* 5.0, cations 4.0 | - | 13.14 | 6/6 | 3155 K |

The owner's guess holds: with melt frames in the data no run blows up to 5,000 K (18/18). The near-room-temperature
valid_F rises from 14.2 to 18.9 meV/A: the same 5k-parameter model now spends capacity on the liquid. Per-pair
cut-offs buy nothing over a plain rc 5.0 (kp2 = kg4 in error at the same edge count); not taken into the engine.
Next: the round ko winners (wider channels, short rc, see below) retrained on train_melt to win back the 4.7 meV/A.

### Cell-tiled dense pair blocks (3 Dec): rejected on counts, no prototype

Idea (owner, after the no-neighbour-list transformer question): skip the edge list, run receiver tiles x candidate
senders from neighbouring cells as dense masked blocks on the tensor cores. `.tmp_o/v16/celltile/pairfrac.py` on a
320-atom SrTiO3 frame: real pairs are 10-13% of candidates for 8-receiver tiles (rc 3.6-4.7), 4-9% at 16-32, 3-11% on
cell grids of rc/2 or rc/3 (shared senders spread the tile's box by 2 rc). Executed SASS per opcode (ncu on the 5060 Ti,
no timing; rc 4.7 minus rc 3.8 over the extra edges): k1 12.1, k3 15.4 warp instructions an edge; of those, elementwise
FP32 (FMUL / FFMA / FADD: r, envelope, radial basis, harmonics and their derivatives) is 3.8 + 9.2 = 13.0, HMMA 0.5,
moves / integer / control the rest. The per-pair geometry is elementwise and cannot go to the tensor cores; only the
sum over senders with h_j does, and it is already the smallest part. Dense tiles multiply the 13 FP instructions by
8-25x. Putting geometry into a GEMM needs a polynomial expansion (monomials of x_i and x_j about a cell centre, the 0/1
cut-off mask as the A operand): a degree-8 smooth envelope x Y x radial basis gives 165 monomials x C 16 = 2,640
columns, ~0.8 MFLOP an atom forward, ~2.4 with the backward, and terms of (5 A)^8 cancelling to 1e-3 lose everything
in binary16 (FP32 emulation triples it). Verdict: tensor cores pay through channel width (round ko), not pair count.
What cell tiling could still remove is index work (~5-10 warp instructions an edge), at the price of a per-candidate
distance test (~150 candidates an atom); that belongs to the edge-overhead work, not a new engine.

### B200 round j (3 Dec, $1.27, results/20261203-105345): k3 minimum blocks, plain binary16

ns/atom-step, three rotated passes (min = mean within 0.1%):

| shape | a | e (k3 MINB 9) | f (10) | g (12) | a16 (PE 1 PD 1) | ae2 (PE 2) |
|---|---|---|---|---|---|---|
| L2 rc 4.7 | 2.441 (k1 0.970 k3 1.038) | 2.414 (k3 1.006) | 2.413 | 2.423 | 2.494 (k1 0.694 k3 1.365) | 2.366 (k1 0.893) |
| L3 rc 4.6 | 2.686 (k3 1.295) | 2.812 (k3 1.422) | 2.823 | 3.028 | 2.333 (k1 0.733 k3 1.173) | 2.633 |
| demo L1 | 0.767 | 0.767 | 0.767 | 0.767 | 0.980 (k3 0.539) | 0.979 |

Force error vs FP32 trainer: a 1.26e-3 / 2.69e-3, a16 3.83e-3 / 4.18e-3, ae2 3.05e-3 / 3.54e-3 (L2 / L3).
k3 MINB 9 helps lmax 2 only (-1.1%) and costs lmax 3 +4.7%: per-lmax minimum blocks. Plain binary16 makes k1 -28% (L2)
/ -24% (L3); its k3 loss at L2 and on the demo was the dispatcher: prec 4 fell back to OPT 2531 (no lane-per-edge
backward). Fixed (prec 3 / 4 now take OPT 6627 at NB 4); expected L2 ~2.10, L3 below 2.33, pending the next B200 round.

### Round ko (3 Dec): capacity into channels or layers, short cut-offs (km0 recipe, train.xyz, seed 1)

| run | layers | rc (rc2) | width | edges/atom | params | valid_F meV/A |
|---|---|---|---|---|---|---|
| km0 | 1 | 4.7 | C 16, l0c 1 | 36.3 | 5.1k | 14.23 |
| ko6 | 1 | 4.7 | C 16, l0c 8 | 36.3 | 9.2k | 11.68 |
| ko5 | 1 | 4.7 | C 32 K2 16 H 64, l0c 8 | 36.3 | 21k | 10.42 |
| ko3 / ko4 | 1 | 4.2 | C 32 / 64, l0c 8 | 22.1 | 21k / 39k | 15.35 / 15.18 |
| ko1 / ko2 | 1 | 3.8 | C 32 / 64, l0c 8 | 16.4 | 21k / 39k | 20.74 / 20.69 |
| ko0 | 1 | 3.8 | C 16 | 16.4 | 5.1k | 25.39 |
| ko7 | 2 | 3.6 (3.6) | C 32, Cm 32 Cv 8 H2 64 | 15.3 | 34k | 7.21 |
| ko8 | 2 | 4.0 (4.0) | same | 19.8 | 34k | 6.12 |
| ko9 | 2 | 4.0 (3.2) | same | 19.8 | 34k | 6.66 |
| koa | 2 | 4.0 (4.0) | C 16, Cm 16 Cv 4 H2 32 (engine shape) | 19.8 | 8.4k | 7.53 |

One layer cannot shorten its cut-off: rc 3.8 costs 6-11 meV/A at any width, and C 64 buys nothing over C 32. Learned
sender columns are the cheap one-layer win (l0c 1 -> 8: -18%). A second layer at a short cut-off is the winner: rc 3.6
two layers reach 7.2 meV/A at 15 edges/atom, half km0's error with 42% of its edges. Queued: engine-shape two layers at
rc 3.6 / 3.8 (kob, kod), wide layer 2 only (koc), l0c 8 (koe); melt-data versions of ko4 / ko5 / ko8. B200 round k
times the engine's two-layer shapes against the one-layer rc 4.7.

### B200 round k (3 Dec, $1.05, results/20261203-111557): two layers at short cut-offs, binary16 with SB

ns/atom-step, two passes (min = mean within 0.1%); a = per-lmax k3 MINB (9 at lmax 2), b = MINB 7 everywhere:

| shape | edges/atom | a | b | a16 (PE 1 PD 1) | ae2 | a16 breakdown |
|---|---|---|---|---|---|---|
| 1L L2 rc 4.7 | 36.3 | 2.415 | 2.444 | **2.081** | 2.338 | k1 0.70 k3 0.95 |
| 1L L3 rc 4.6 | ~34 | 2.688 | 2.689 | 2.382 | 2.630 | k1 0.74 k3 1.22 |
| demo L1 rc 3.3 | - | 0.760 | 0.760 | 0.977 | 0.980 | (no SB instance at C0 0) |
| 2L rc 3.6 / 3.6 | 15.4 / 15.4 | 3.516 | 3.539 | **3.270** | 3.489 | k1 0.51 k2 0.77 k2b 1.11 k3 0.60 |
| 2L rc 4.0 / 4.0 | 20.2 / 20.2 | 4.211 | 4.233 | 3.927 | 4.167 | |
| 2L rc 4.3 / 3.2 | 24.7 / 12.0 | 3.689 | 3.720 | 3.407 | 3.637 | k2 0.69 k2b 1.00 |

Force error vs FP32 trainer (a / a16): 1L L2 1.26e-3 / 3.82e-3; 2L36 1.47e-3 / 5.77e-3; 2L40 0.85e-3 / 3.23e-3.
Adopted: per-lmax k3 MINB (-1.2% 1L L2, -0.6..-0.9% 2L). The prec 3 / 4 SB dispatch fix: 1L L2 a16 2.494 -> 2.081
(-14% vs production). At lmax 3 the old non-SB a16 path was faster (2.333 vs 2.382): SB's k3 1.22 vs 1.17 there.
Two layers at rc 3.6 cost 3.27 ns (a16) against 2.08 for one layer at 4.7, for ~half the error (ko7 7.2 wide; engine
shape kob pending). Layer 2 (k2 0.77 + k2b 1.11) is now 57% of the two-layer step on 15 edges/atom, more than layer 1
on 36: k2 / k2b never got layer 1's chunked edges / lane-per-edge backward / binary16 work. That is the next kernel
target: at layer 1's cost per edge, 2L36 would land near 2.3 ns.

### B200 round l (3 Dec, $0.99, results/20261203-113227): existing layer-2 variants, a16, two passes

| hv change | 2L36 total (k2 / k2b) | 2L43 total |
|---|---|---|
| production | **3.296** (0.771 / 1.117) | **3.432** |
| + bit 26 (list-2 index list) | 3.484 (0.899 / 1.175) | 3.612 |
| + bits 25 26 | 3.619 | 3.837 |
| + bit 27 (k2t, radial filters on TC) | 3.696 (1.053 / 1.251) | 3.751 |
| + bit 28 (k2bt) | 4.434 (k2b 2.192) | 4.523 |
| + bit 23 (each pair once) | 4.040 (k2b 1.789) | 4.069 |
| - bit 21 / - bit 22 / - both | 3.397 / 3.404 / 3.952 | 3.504 / 3.542 / 4.041 |

Every A100-era layer-2 alternative is slower on the B200 too; production stays. Layer 2 needs new kernels (layer 1's
chunked edges / lane-per-edge backward), not a switch. lmax 3 at a16: without SB 2.340, with 2.392.

### Trained-weights precision (3 Dec): plain binary16 is not free

kob (two layers rc 3.6, engine shape, valid_F 8.91) in the engine on six validation frames (rms F 0.51-0.79 eV/A):
split binary16 (6857715) 2.85-3.75 meV/A rms against the FP32 trainer; plain binary16 (7119859) 7.33-7.99 meV/A
(rel 0.9-1.5e-2, 2-3x the random-weight bench). In quadrature with 8.9 that is +2.9 meV/A: rejected for two layers.
Even the split form is ~3 meV/A here (rel 2.5-3e-3, vs 1.5e-3 on the bench). One-layer students: slot-mapped loading
(`--load` of a one-layer checkpoint into the bench's V model) to measure the same.

Layer-2 census (3 Dec, ncu opcodes on the 5060 Ti, counts only; rc 4.3, rc2 3.2 -> 3.8 = 12.0 -> 16.4 edges/atom,
production hv): k2h 12.3 warp instructions a layer-2 edge + 236 an atom (FFMA 5.4, FMUL 1.3, HADD2 0.9, LDS 0.9);
k2bp 33.7 an edge + 336 an atom (FFMA 14.5, FMUL 5.4, LEA 2.4, HADD2 2.0, LDS 1.4, FADD 1.1). Layer 2 is 46 an edge
(layer 1: 27.5) and 572 an atom (layer 1: 345); at 2L36 that is ~1,280 of ~2,050 warp instructions an atom (62%; time
57%). Unlike layer 1, k2bp's edge cost is mostly real FP32 work (~20 of 34): the per-edge radial filters and their
adjoints (NB x Cm, the Cv vector terms). Next: factor W2 out of the edge sum (sum_j phi_n s_j[c] per receiver, W2 on
the atom: 64 FMA an edge in place of filter + product + sum), FFMA2 on the remaining pairs, and the per-atom 572.
One-layer students, same check (slot-mapped `--load` into the bench's V model, layer 2's head zeroed by the one-layer
pass): km0 split 2.74-3.42 meV/A, plain binary16 8.35-9.73; kn0 (melt) split 1.05-1.39, plain 6.77-7.38. Plain
binary16 adds +2.6 (km0) / +1.3 (kn0) meV/A in quadrature: rejected for one layer too. The bench's default stays split
binary16 for every Cv 4 model (it was plain for one layer for an hour). Two open points: the random-weight bench
underestimates trained-weight precision error 2-8x (use trained checkpoints for precision decisions), and the split
form's own error differs 3x between km0 and kn0 (weight scale?): a per-kernel error split would show where it arises.

## 3 Dec: rounds kq / ko tail, FFMA2 census, pair tail (round kt)

Round kq (valid_F meV/A, km0 recipe): 1L rc 4.7 l0c 3 11.74 (km0 l0c 1 14.23, ko6 l0c 8 11.68: three learned
layer-0 columns take nearly all of eight's gain), l0cs 4 12.84; 2L rc 3.6 narrow l0cs 4 8.78 (kob 8.91). Round ko
rest: kod 2L rc 3.8 narrow 8.11, koe 2L rc 3.6 narrow l0c 8 8.70, ko8_melt 7.29.

sm_100 FFMA2 (v16_filt8 in layer 2's eight-filter loops, static SASS, CUDA 13.3): production k2bp 13,272 -> 12,824
instructions (FFMA 2,268 -> 1,372 + 448 FFMA2, MOV 868 -> 896), k2h -3..5%. The loops sit in the edge loop, so the
executed saving per edge is larger; goes into the next B200 round (forces checked there against the FP32 path).

PENNe (D. E. Shaw, arXiv 2612.04288) read for ideas: 3.3 us per atom-step on an H200 (16.7 ns/day, 1,566 atoms, 1 fs),
~1000x our students; its Coulomb / Drude / MBD terms need charges, topology and a k-space sum our r2SCAN / local-teacher
labels do not call for. The transferable point: explicit long-range terms let the network be small. Our form of it:
--tail-rc, a learned two-body radial term (per species pair, K Chebyshev x (1 - (r/RT)^2)^3) out to RT beside the
many-body model. Linear in its weights, so the trainer forms each frame's geometry once (energy, force and virial
columns) and adds three GEMVs; gradcheck (float64) passes 1L and 2L (Wt rel 3e-7), the tail's own forces / virial agree
with central differences to 1e-9 / 6e-8. Trainer only; the engine would need a SIMT pair kernel over the RT list
(~8-12 warp instructions per pair, ~3.5x the pairs of the rc 3.6 sphere at RT 5.5). Round kt (8 jobs, leto / trillian /
murphy): 1L rc 3.8 / 4.2 / 4.7 with and without tails 5.5-6.5, 2L narrow rc 3.6 / 4.0 with tails 5.5 / 6.0.

Build time (owner 3 Dec): build.sh caches the eight V16 part objects (~/.cache/loupt_obj, keyed by nvcc, flags and every
header), so a trainer-only edit rebuilds only the main unit; SHAPE=L,S,C0,CV,NB,NB0,NB2 builds one layout shape.

**Precision 2x2 on trained checkpoints (deep-research follow-up; `.tmp_o/v16/trained/prec2x2.sh`, six validation
frames, meV/A rms engine - FP32 trainer, local 5060 Ti, correctness only):**

| hv | saved G | dense weights | kob (2L rc 3.6) | km0 (1L rc 4.7) |
| --- | --- | --- | ---: | ---: |
| 6857715 (production) | single half (bit 15) | high halves (PD 2) | 2.85-3.75 | 2.74-3.42 |
| 7906291 | single half | + low halves (PD 3, bit 20) | 1.16-1.31 | 0.72-0.90 |
| 6824947 | high + low | high halves | 2.60-3.53 | (path bug, below) |
| 7873523 | high + low | PD 3 | **0.08-0.10** | **0.01-0.02** |

The weights' rounding to binary16 is most of split binary16's error; the G checkpoint is the rest once PD 3 is on; layer
2's single-binary16 interfaces (dSend / dRecvB) are at most 0.1 meV/A. The rounding also costs against the teacher:
--round16 valid_F kob 8.91 -> 9.32, koa 7.53 -> 7.76, km0 14.23 -> 14.27. PD 3 was the fold's precision in late
November (+1.1-1.7% on leto, rows 1356-1371) and fell out of the production hv when the lane-per-edge k3 came in;
7906291 runs PD 3 with that k3 (OPT 483 | 2048 | 4096). B200 round m times it (and layer 2's FFMA2). Path bug found:
LOUPT_V16_ONE on an instance without OPT & 2048 (no bit 15) ran the two-layer pass on the unloaded layer 2 (512-783
meV/A on km0); it now exits with a message.

**B200 round m (Modal, 3 Dec, `.tmp_o/modal_v16/results/20261203-121126`; kernel ns/atom-step, two passes agree to
0.1-2.5%):**

| shape | a: FFMA2, 6857715 | a: 7906291 (PD 3) | b: no FFMA2, 6857715 |
| --- | ---: | ---: | ---: |
| L2_47 (one layer) | 2.41 | 2.49 (+3.2%) | - |
| 2L36 | 3.45 | 3.58 (+3.6%) | 3.55 (k2 0.755 / k2b 1.114 against 0.730 / 1.088) |
| 2L40 | 4.15 | 4.27 (+3.0%) | 4.25 |
| 2L43 | 3.63 | 3.76 (+3.4%) | 3.73 |

FFMA2 in layer 2 is worth 2.3-2.7% of the step (kept, default on sm_100). PD 3 costs 3.0-3.6% on the B200 (k1 and k3),
more than on leto. Rather than pay it: **--q16, FP16-weight training** (straight-through). The trainer's passes run on the
weights the engine reads at PD 2: C1_0, W1 istd, Wx and W3 (istd2 scaled) rounded to binary16, and the folded
C1_l Wp_l^T / C1_1 Wv^T rounded once, as a constant correction Gx D beside A Wp^T (forward, reverse_forces, and the
reverse-over-forward Gx adjoints of reverse_params); gradients go to the unrounded master weights, the EMA follows the
master, and the final weights carry the rounded direct matrices so the engine's own rounding changes nothing. Float64
gradcheck with the corrections on (held fixed): 1L / 2L parameter gradients 1e-8 / 3e-8, forces 1.8e-7 and virial 1.2e-6
against central differences. Round kv retrains kob / koa / kq2 / kq3 / km0 with --q16 0.5 (kob also --q16 0).

**Two ideas from the outside review, measured before building (3 Dec):**
- *Solid harmonics r^l Y_lm with radial splines in u = r^2* (static SASS census, sm_100a, standalone copy of edge_basis and
  k3's SB path, `.tmp_o/sh_census`): today's whole per-edge geometry is 167 SASS (5.2 warp instructions) of 312 forward +
  backward, not ~13. Solid harmonics + 12 per-(l, n) splines: 217; solid harmonics + Chebyshev with R_ln = phi_n r^-l:
  236 (and either breaks k1's rank-1 Y_lm Phi_c structure, tripling its B rows); unit-vector Y (one rsqrt) + 4 radial
  splines in u: 144 (-23 SASS, ~7% of the edge work; spline error 1.4e-6 at 128 intervals). Rejected as proposed; the
  4-spline radial is a possible small item, after pairing the Chebyshev recurrence into FFMA2.
- *One-pass bilinear layer 2 (FastLR-SK's receiver-owned pair energy)*: already in the trainer as --layer2 P / Q (var 5 /
  6; B2-P engine loupt_tc_b2p.cuh), measured 21.56 / 21.32 meV/A against B2-V 9.0-9.9 (SrTiO3 rc 4.6, C 32, 150 epochs).
  A pair sum cannot form products of two neighbours' messages, which B2-V's head after aggregation does. Estimated
  0.37-0.43x today's layer-2 instructions, so worth it only near B2-V accuracy; kill test kp0 / kp2 (B2-P / B2-Q on koa's
  layer 1) in round kv. LR-SK's 9.95 had the polarisation field on (two passes); without it LR-SK matched B2-S only.

**Round kt results (pair tail, km0 recipe, 3,000 epochs, seed 1; valid_F meV/A):**

| model | no tail | tail |
| --- | ---: | ---: |
| 1L rc 3.8 l0c 3 | 21.86 (kt0) | 21.71 (5.5), 21.71 (6.5) |
| 1L rc 4.2 l0c 3 | 16.26 (kt3) | 16.03 (6.0) |
| 1L rc 4.7 l0c 3 | 11.74 (kq2) | 11.84 (6.5) |
| 2L rc 3.6 narrow | 8.91 (kob) | **8.23** (5.5, kt6) |
| 2L rc 4.0 narrow | 7.53 (koa) | 7.41 (6.0, kt7) |

kt8 (kob with --nbv 2): 9.09, against 8.91 (the deep-research NB2 = 2 check: no). The tail helps where the many-body
cut-off is short and the second layer carries the environment; one layer gains nothing. In the engine the tail is a pair
potential over ~53 pairs an atom at 5.5 A (k_v16_tail): engine - FP32 trainer 2.3-2.5 meV/A on trained kt6 (production
precision; kob 2.9-3.3). B200 round n times it beside 2L36 / 2L40.

**Round kv results (--q16, 3 Dec; valid_F meV/A; "r16" = the FP32-trained model with its weights rounded as the engine
reads them, the deployed proxy):**

| model | FP32 | r16 | --q16 0.5 | --q16 0 |
| --- | ---: | ---: | ---: | ---: |
| kob (2L rc 3.6) | 8.91 | 9.32 | 9.28 (kv0) | **9.07** (kv1) |
| koa (2L rc 4.0) | 7.53 | 7.76 | 7.61 (kv2) | |
| kq3 | 8.78 | | 9.03 (kv3) | |
| kq2 (1L rc 4.7) | 11.74 | | 11.87 (kv4) | |
| km0 | | 14.27 | 14.32 (kv5) | |
| kt6 (kob + tail 5.5) | 8.23 | | 8.36 (kv6) | |

FP16-weight training from epoch 0 wins back about half of the rounding loss on two-layer models at zero engine cost;
one-layer models lose almost nothing to rounding. One-pass layer 2 kill test: kp0 (B2-P) 11.01, kp2 (B2-Q) 10.70 on
koa's layer 1, against koa 7.53: 1.4x worse, B2-P / B2-Q stay off.

**Pair tail on the B200 (rounds n, o; ns/atom-step, 2,2,2-replicated SrTiO3 at ~320K atoms):** the Chebyshev form
(k_v16_tail) adds 0.43 ns to 2L36 at 5.5 A (56.5 pairs an atom) and 0.56 ns to 2L40 at 6.0 A (76 pairs). The table
k_v16_tail_tab (512 Hermite cubics in u = r^2 per species pair, float4 coefficients, no sqrt, built on the host from the
trained Wt; values and dV/du exact at the nodes) costs 0.256 / 0.320 ns, against 0.378 for the Chebyshev form in the
same run. The tail list is built by replicating one cell's list (g_tail_pre); building it by brute force on 320K atoms
timed out round n's first attempt. kt6 at ~3.70 ns and 8.23 meV/A sits slightly below the kob -> koa line (8.38 at 3.70
ns): a small Pareto win. Round p times LOUPT_V16_TAIL_LPA = 8 / 16 / 32 lanes an atom.

**Round kw results (pair tail, 3 Dec; valid_F meV/A, r16 in brackets):**

| model | no tail | tail |
| --- | ---: | ---: |
| kq3 | 8.78 | **8.13** [8.22] (5.5, kw0) |
| 2L rc 3.4 | 10.85 [11.17] (kw3) | 9.41 [9.69] (5.5, kw1) |
| 2L rc 3.2 | | 13.84 [14.19] (5.5, kw2) |
| kob (rc 3.6), seed 1 | 8.91 | 8.23 (5.5, kt6), 8.20 [8.41] (6.5, kw4) |
| kob, seed 2 | 8.88 [9.05] (kw5) | 8.30 [8.52] (5.5, kw6) |

The tail's gain on kob reproduces across seeds (-0.6 meV/A); a 6.5 A tail is no better than 5.5. It helps more the
shorter the many-body cut-off (rc 3.4: -1.4), but rc 3.4 + tail (9.41) still loses to rc 3.6 + tail, and rc 3.2
falls apart: the cut-off stays at 3.6 or above. kq3 + tail (8.13) joins kt6 on the front.

**B200 round p (3 Dec, `.tmp_o/modal_v16/results/20261203-131106`, $0.52; tail table, lanes per atom, two passes):**
LOUPT_V16_TAIL_LPA 8 / 16 / 32: 2L36 + 5.5 A tail 0.250 / 0.301-0.303 / 0.448 ns/atom-step, 2L40 + 6.0 A 0.308-0.310 /
0.352 / 0.468-0.470. Eight lanes an atom stays the default (fewer pairs per lane only add shuffles). With it, 2L36 +
tail (kt6's shape) is 3.46 + 0.25 = 3.71 ns/atom-step on the B200.

**FP16 per-edge geometry, offline census (3 Dec, `.tmp_o/sh_census/census_h2.cu`, compile only; SASS per edge, two
edges a thread, kernel I/O subtracted; L 2, NB 4).** Forms: ref = production FP32; g1 = the same in FP32 with the
envelope factored as (1 - t)^3 (1 + 3t + 6t^2 + 10t^3 + 15t^4); f2 = both edges in one float2 (FFMA2, sm_100); h2 =
both edges in one half2 (vec, r^2, rsqrt stay FP32; outputs are the MMA's half2 (edge a, edge b) pairs).

| | fwd sm_80 | fwd sm_100a | bwd sm_80 | bwd sm_100a |
| --- | ---: | ---: | ---: | ---: |
| ref | 73 | 73.5 | 286.5 | 228.5 |
| g1 (factored envelope) | 64.5 | 65.5 | 276.5 | 218 |
| f2 | - | 52.5 | - | 231.5 (f2 + paired tail 252) |
| h2 | **42** | **42** | **267** | **207** |

(bwd = geometry + the production contraction + sh_contract + assembly.) h2 saves ~31 SASS per edge in the forward and
~20 in the backward, ~1.6 warp instructions per edge of layer 1's 27.5 (~6%; ~4% of a one-layer rc 4.7 step). The
backward gains little because the contraction needs the basis back in FP32 (38 HADD2 conversions per two edges). f2
loses in the backward: register-pair MOVs (69-159) eat the packing. The factored envelope alone saves ~0.6 warp
instructions per edge at no precision cost. The backward's bulk is the dG contraction (~160 FFMA per edge on sm_80).
Precision (`h2_acc.py`, float16 emulation vs float64, 200K edges, rc 4.7): Y / phi / dphi computed in FP16 err 5.7e-4 /
5.2e-4 / 6.6e-4 RMS, 2.9 / 5.9 / 7.1x a single rounding (what plain-FP16 operands already cost the forward). The
production (expanded) envelope in FP16 is noise near rc (+-6e-3 where the value is 1e-5: energy steps at the cut-off);
the factored form stays exact to 1e-6 there. Verdict: h2 geometry is a small item (~4-6%), behind the factored
envelope (free) and the contraction itself.

**FP16 backward contraction, offline census (3 Dec, `census_h2.cu` bwc_*, `c16_acc.py`).** Two edges a lane that share
receiver and sender species (edges sorted by species within a receiver, segments padded to even length: ~4% padding at
~12 edges per segment), so both read the same dG rows, stored as binary16 in shared memory; HFMA2 with the row element
broadcast by the operand selector (.H0_H0 / .H1_H1). SASS per edge, k3 SB chain (geometry + contraction + tail), I/O
subtracted:

| | sm_80 | sm_100a |
| --- | ---: | ---: |
| production (FP32; FFMA2 contraction on sm_100) | 286.5 | 228.5 |
| geometry FP16 (bw2_h2) | 267 | 207 |
| geometry + contraction FP16, tail FP32 (bwc_h2c) | **192.5** (-33%) | 191 (-16%) |
| everything FP16 to the force (bwc_h2full) | **151** (-47%) | 151 (-34%) |

Per edge that is 2.9-4.2 warp instructions of k3's 15.4 on the A100, 1.2-2.4 on the B200 (FFMA2 already pairs the
contraction there). Precision, float16 emulation vs float64, random unit-scale dG, per-edge force relative RMS error:
FP32 1.9e-7; geometry FP16 1.18e-3; **contraction FP16 only (geometry FP32, its outputs rounded once) 5.7e-4**;
geometry + contraction 1.30e-3; all FP16 1.49e-3. For scale: plain-FP16 operands (a16) took the trained kob from
1.5e-3 to 5.8e-3 of rms F at the atom (round k). Estimate: FP16 contraction alone adds about what a16 added (2-4
meV/A in quadrature), FP16 geometry roughly twice that; to be measured in the engine on trained weights with an NVE
drift run. The cheapest-risk form is FP32 geometry + FP16 contraction.

**More tensor-core work in layer 1 (3 Dec, design notes; estimates).** Today HMMA is 0.5 of 27.5 warp instructions per
edge. Two restructurings put per-edge FP work on the tensor cores:

1. *Monomial backward for k3.* E_e = sum_{lm,col} dG[lm,col] Y_lm(u) Phi_col(r) = Mono(u)^T Cm Phi(r), with Mono = (1,
   x, y, z, xx, yy, zz, xy, xz, yz) and Cm = Q^T dG (10 x 16 per receiver: one small atom-level product from dG and the
   fixed Y -> monomial map Q). Per edge only v = Cm Phi and w = Cm dPhi/dr are needed: two products over the receiver's
   edges with the edges on M and the 16 G columns on K, 4 HMMA per 16 edges (FP16 operands, FP32 accumulation: Phi and
   Cm rounded once). Then dE/dvec = (dMono/du contracted with v) projected by (I - u u^T)/r + (Mono . w) u. Y never
   appears in the backward; dE/dY and dE/dphi (the ~150 SIMT FMAs an edge) are gone. Phi / dPhi rows can be built in
   registers in the A-fragment layout (a lane holds two columns of two edges: Chebyshev T2, T3 directly as polynomials
   at NB 4), so no shared-memory staging. Estimate: k3 15.4 -> ~8 warp instructions per edge (geometry ~3.8 with 4x
   lane redundancy for r, tail ~1.9, shuffles ~0.75, HMMA 0.25, loads/atomics ~1.3), layer 1 27.5 -> ~20, a one-layer
   step -15 to -20%. The existing MMA backward (edge MMA for T, smem staging, Y kept) lost to SB at lmax 2 and tied at
   lmax 3 under a16 (round k: 2.333 vs 2.382); this form removes its staging and the dE/dY half.
2. *Sender features on the MMA's N side.* Phi_col = phi_n(r) z_j[c] with z_j = (species one-hot, C0 learned sender
   columns). Today k1 stages (S + C0) x nb Phi columns an edge, so learned sender columns cost per edge (c0 2 doubled
   k1 + k3). Instead G_i = (Y (x) phi)^T Z: A = Y (x) phi (36 values an edge at lmax 2 / nb 4, independent of C0),
   B = the gathered sender rows z_j (FP16, loaded, not computed). C0 then grows N, which the tensor cores absorb. Break-
   even near C0 4-6 at nb 4, clearly ahead at nb 8 or C0 8. This is the engine form of the one-layer accuracy lever
   (l0c 1 -> 3 -> 8: 14.23 -> 11.74 -> 11.68; ko5 C 32 l0c 8 10.42) and of DRA follow-up 2. The backward mirrors it
   (dE/d(Y (x) phi) = dG Z^T, K = S + C0 padded to 16) and combines with item 1.

Layer 2 is left out: its filters on tensor cores (k2t / k2bt) lost because layer 2 is bound by gathers and the per-atom
chain, and under the 20 / 40 meV/A bars (owner, 3 Dec) the one-layer student is the main line again.
Next: an offline census of item 1 (k3 monomial backward, sm_80 / sm_100a), then a B200 round with a16 to set it against
SB.

**Monomial tensor-core backward, offline census (3 Dec, `census_mono.cu`): rejected at lmax 2 / NB 4 / C0 1.**
Warp instructions per edge (I/O subtracted; per-atom Cm build not counted, so the MMA forms are flattered):

| form | sm_80 | sm_100a |
| --- | ---: | ---: |
| production SB chain (lane per edge, FP32) | 9.0 | 7.1 |
| monomial MMA, fragments built in registers (edges on M) | 13.1 | 15.6 |
| monomial MMA, one edge a lane, rows staged through shared memory + ldmatrix | 9.0 | 10.0 |
| FP16 SIMT contraction, FP32 geometry (bwc_h2c) | **6.0** | **6.0** |
| all FP16 (bwc_h2full) | 4.7 | 4.7 |

With edges on the MMA's M the four lanes of a quad repeat each edge's geometry and tail (4x); staged, the
redistribution (6 STS, 6 LDSM, 40 SHFL per 32 edges, 16 of them to broadcast u) costs what the 144-FMA contraction
saved. At this size the contraction is too small for tensor cores to pay; FP16 SIMT (HFMA2 with broadcast operands) is
the better tool. Tensor cores pay once G widens: the SB contraction costs lm x (nb + nb C0) x 2 FMAs an edge (144 at
lmax 2, NB 4, C0 1; ~650 at C0 8; ~1,150 at lmax 3, NB 8, C0 4), while a staged MMA form costs ~staging + tail,
nearly flat in C0. So the tensor-core layout belongs with the accuracy levers (more learned sender columns, nb 8,
lmax 3: item 2 of the notes above), not with today's narrow shape.

## Round kx (3 Dec, leto / trillian / murphy): one-layer students under the 20 / 40 meV/A bars

One layer, `--q16 0` (a16 is acceptable under the new bars), SrTiO3 from km0's recipe (3,000 epochs), water one layer
(`--layer2 none --nb 8`, 1,500 epochs). cs4 = `--l0-c 4 --l0-cs 1` (layer 0's four learned channels replace the
species one-hot columns: engine shape S 0, C0 4); t = `--tail-rc 5.5`. Valid F RMSE in meV/A (r16 = FP16-rounded
weights, within 0.3 of FP32 everywhere).

| job | shape | valid F | test F |
| --- | --- | ---: | ---: |
| kx0 | SrTiO3 lmax 1 rc 3.3 (C0 1) | 51.96 | 41.03 |
| kx1 | + l0c 3 | 47.87 | 37.63 |
| kx2 | cs4 | 48.78 | 38.21 |
| kx3 | cs4 + t | 41.46 | 33.17 |
| kx4 | cs4 + t + nb 8 | **39.51** | 31.86 |
| kx5 | rc 3.6 cs4 + t | **35.84** | 29.10 |
| kx11 | rc 3.3 cs4 + t, melt data | 47.14 | 38.27 |
| kx6 | lmax 2 (K3) rc 3.3 cs4 + t | **31.46** | 25.02 |
| kx7 | lmax 2 rc 3.6 cs4 + t | 25.70 | 20.88 |
| kx8 | lmax 2 rc 4.0 cs4 + t | 20.26 | 16.01 |
| kx9 | lmax 2 rc 4.2 cs4 + t | **17.14** | 13.11 |
| kx10 | lmax 2 rc 4.7 cs4, melt data | 16.82 | 13.20 |
| kx12 | water rc 4.5 | 32.76 | 33.08 |
| kx13 | water rc 4.0 | 36.49 | 37.10 |
| kx14 | water rc 4.0 + t | 35.11 | 35.50 |
| kx15 | water rc 3.6 + t | 39.18 | 39.94 |
| kx16 | water rc 4.5 + t | 32.34 | 32.67 |

Under the 40 bar: SrTiO3 lmax 1 needs cs4 + tail + (nb 8 or rc 3.6); lmax 2 rc 3.3 cs4 + t has margin (31.5). Under
20: lmax 2 rc 4.2 cs4 + t (17.1). The tail is worth 7 meV/A at lmax 1 rc 3.3 (48.8 -> 41.5); melt data does not
help the valid set. Water one layer passes 40 down to rc 3.6 + tail (39.2, marginal); rc 4.0 + t 35.1.

cs4 is an engine shape the FP32 lane-per-edge k3 (SB) did not handle (it assumed a species block + one channel);
SB and the new paired k3 now take C0 channel blocks for S 0. For S 0 the pairing needs no species sort, only each
receiver's list padded to even length (every edge of a receiver reads the same dG rows).
