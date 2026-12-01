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

**Blackwell B200 (`sm_100a`) translation notes (for Phase 4)**:
- Prefer **`tcgen05.mma` + TMEM (256 KB/SM)** over Hopper's `wgmma` (deprecated on `sm_100a`): single-thread async MMA
  issuance into TMEM decouples accumulators from the register file, unlocking warp-specialized overlap (1 warp issuing
  dense/`P1` MMAs in TMEM while other warps execute SIMT radial/SH edge passes) and keeping `P1` staging on-chip.
- **`tcgen05.mma.kind::tf32`** (~1.1 PFLOPS, full FP32 exponent) avoids FP16 overflow and reduces Ozaki split count.
- **TMA multicast (`cta_group::2`)** halves weight traffic across paired SMs; **Cluster Launch Control (`try_cancel`)**
  eliminates neighbor-count tail imbalance in persistent kernels.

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
