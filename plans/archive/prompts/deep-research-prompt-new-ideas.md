# Think for yourself: invent new architectures for very fast, conservative, per-system MLIP students on A100/B200

This is not a literature review. The literature on interatomic potentials below ~2 ns per atom-step is nearly empty
(our own survey found no published MLIP below ~2 ns/atom-step), and the obvious ideas are already in our repository
with their measurements. I want new ideas you derive yourself from first principles: from the physics of the systems,
the mathematics of the model, and the hardware. Use papers only to check a fact (a hardware number, whether an idea
already exists), never as the source of a proposal. Keep searching to a minimum and spend your effort on reading our
records, thinking, deriving and estimating.

Below is a long briefing: where we started, the model as it stands, the engine and its costs, everything we tried with
its numbers, what that taught us, and where we are now. Read it all before you start inventing. Numbers are measured
unless marked "(est.)".

---

## 1. The task

We distil large MACE teachers into small **per-system** student potentials (one model per chemical system) for
molecular dynamics. Students are trained in our own CUDA C++ trainer and run in our own CUDA engine.

**Hard constraints.**
- Conservative forces (F = -dE/dx), exact virial, an energy that is smooth at every cut-off (no steps), invariance to
  rotation, translation and permutation of like atoms.
- MD must be stable: no blow-ups in 300 K and 900 K Langevin/NVE blocks; our current stress test is a 900 -> 5,000 K
  ramp.
- Out of scope: direct-force heads, multiple time stepping (the owner reports it "never worked"; a direct-force MTS
  variant is planned last), FP8/FP4 or Ozaki splitting.

**Targets.**
- <= 5 ns per atom-step on an A100 for every system inside its accuracy bar.
- < 1 ns per atom-step on a B200 (sm_100: tcgen05/TMEM, 2-CTA MMA, TMA, 148 SMs at 1,965 MHz), ideally inside the bar.

**Systems, teachers, data and bars** (force RMSE on a 30-frame validation set, meV/A):

| system | teacher | train / valid / test frames | atoms per frame | bar | deployed fast50 student |
| --- | --- | --- | --- | ---: | ---: |
| SrTiO3 (perovskite, ~600 K MD) | MACE-MH-1, `omat_pbe` head | 366 / 30 / 60 | 320 | **15** (internal 13.5) | 9.9 |
| water (liquid) | MACE-OFF24-medium | 540 / 30 / 60 (+48 close-contact) | 192-648 | **34** | 22.9 |
| molten LiCl-NaCl-KCl, 1,200 K | MACE-MH-1 | 152, later 552 / 30 / 60 | 216 | none stated (rms F 0.50 eV/A) | - |
| NbMoTaW bcc high-entropy alloy, 300-2,400 K | MACE-MH-1 | 360, later 720 / 90 / 90 | 250 | none stated (rms F 1.23 eV/A) | - |

The teachers are short-range MACE models (no explicit long-range electrostatics in the labels).

**Speed convention.** Sustained force pass on ~320K atoms (replicated cells), model kernels only. Neighbour-list
rebuilds, integration and stress are excluded and have never been measured on the B200; on the deployed students they
were 6-29% of the step. A100 = A100-SXM4-40GB; "leto" = an RTX 4000 Ada (sm_89) workstation. **B200 / A100 = 2.0-2.1x**
for this code: it scales with SMs x clock (1.91x), not with tensor-core peak.

---

## 2. Read our code and records (public GitHub, branch `fast-tiers`)

Repository: https://github.com/FZWINGEL-UBT/LoupMD/tree/fast-tiers
Raw files: `https://raw.githubusercontent.com/FZWINGEL-UBT/LoupMD/fast-tiers/<path>`

Read in this order:
1. `plans/loup-t-history-digest.md`: a 600-line digest of the whole project with every number and its source. This
   briefing condenses it; go there for detail.
2. `plans/loup-t-spec.md`: the student's equations (geometry, layer 1, layer-2 variants, energy/forces/stress, the
   reverse-over-forward loss gradient).
3. `plans/fast-student-redesign.md`: the full log (~3,000 lines): the plan, every round, every kernel census, every
   rejection. The end (rounds kt, kv, kw, m, n, o, p) is the newest.
4. `plans/deep-research-assessment-2026-12-03.md`: why the last outside proposals did not hold up, claim by claim.
5. `plans/fast-tiers.md`, `plans/ilmlip-a100-h100-kernels.md`: profiles of the deployed students.
6. Code: `src/train/loupt/loupt.cu` (trainer + bench), `loupt_kernels.cuh`, `loupt_tc_v16.cuh` (k0/k0b/k1/k3),
   `loupt_tc_v16_l2*.cuh` (k2/k2b), `loupt_v16_go.cuh` (launch sequence).

Cite file and section whenever you rely on something there.

---

## 3. Where we started: the deployed "fast50" students (FastLR-SK architecture)

| | water_zG | sto_final (SrTiO3) | W1c (one layer, smallest water) |
| --- | ---: | ---: | ---: |
| A100 ns/atom-step | 25.78 | 22.47 | 9.22 |
| valid F (meV/A) | 22.9 | 9.9 | 45.4 |

What their profiles taught us:
- The model was 77-93% of the step. **Edge kernels were 52-60% and scaled with edges x (lmax+1)^2 x n_radial, not with
  channel width**: an 8-channel model paid 0.88x of a 16-channel model's edge time, exactly its edge ratio.
- The long-range polarisation block was the most expensive part (water: 9.1 of 26 ns), yet the field turned out
  unnecessary for these short-range teachers once layer 2 existed.
- Within that architecture, tuning cut-offs/channels/lmax gave at most 1.3-1.5x. Hence a redesign.

---

## 4. The model as it stands ("Loup-T", engine "V16")

### 4.1 Equations (full form in `plans/loup-t-spec.md`)

Full ordered edge list (both directions), vec_e = x_i - x_j + shift, r, u = vec/r.

- **Radial basis**: t = r/rc, envelope env(t) = 1 - 21t^5 + 35t^6 - 15t^7, optional warp w(t) = (1+a)t/(1+at),
  phi_n = T_n(2w - 1) env(t), n < nb (Chebyshev). Optional flat-top C2 switch per hop.
- **Angular**: real component-normalised Y_lm, computed as homogeneous polynomials of u (one rsqrt + one rcp per edge).
- **Layer 0** (sender environment, essential): per-sender radial sums over j's own neighbours inside r0, per species,
  compressed by a learned matrix to c0 scalars s_j ("learned sender columns", `--l0-c`). These scalars become extra
  "species" columns of layer 1's G. `--l0-cs`: species folded into layer 0 so G's width is independent of the element
  count.
- **Layer 1**:
  ```
  G_i[lm, s, n] = sum_{e=(i<-j), z_j=s} Y_lm(u_e) phi_n(r_e)        (+ c0 columns phi_n s_j)
  A_i^l[m, c]   = sum_{s,n} G_i[lm, s, n] C1_l[z_i, s, n, c]          (C channels, mixing AFTER the edge sum)
  P^l = A^l U_l^T, Q^l = A^l V_l^T;  d^l[k] = sum_m P^l[m,k] Q^l[m,k]   (nu = 2 invariants, K2 of them)
  K3 (nu = 3): p^T M(r) q and tr(M(a)^3) with M = symmetric traceless 3x3 of the l = 2 part ("paths 3", K3 = 8)
  optional Gaunt triples (1 2 3), (2 3 3), ... ("A2" reuses P/Q columns; "new columns" adds projections)
  x_i = ([A^0, d, t] - mu)/std;  h_i = SiLU(W1 x_i + alpha[z_i]);  E1_i = <u[z_i], h_i>
  ```
  With no soft-norm, the projections fold into C1 (C1F = C1 Wp^T), so the kernel forms P/Q directly from G.
- **Layer 2 (adopted form "B2-V")**: senders send Cm scalar messages xm_j = Wx h_j and Cv l = 1 vectors v_j. Each edge
  applies radial filters: scalar transport, plus four depthwise vector filters: transport g_t(r) v_j, longitudinal
  g_l(r)(v_j.u)u, divergence g_d(r)(v_j.u), scalar gradient g_g(r) x_j u. The receiver contracts the summed vectors with
  its own v_i into 5 O(3) invariants (v_i.d1, v_i.d2, |d1|^2, |d2|^2, d1.d2), then a head MLP (H2 hidden). There are no
  spherical harmonics in layer 2. It has its own radial count nbv and its own, usually shorter, cut-off rc2 with a
  flat-top switch.
- **Pair tail** (`--tail-rc RT`): a learned two-body term per species pair, K Chebyshev x (1 - (r/RT)^2)^3 out to 5.5 A.
  In the engine it is a table of 512 Hermite cubics in u = r^2 per species pair.
- **Energy**: E_i = switch * E_ml + E_ZBL + e0[z_i]; g_e = dE/dvec_e, F_j += g_e, F_i -= g_e, virial sum sym(vec (x) g).

### 4.2 The engine shape and current models

Engine ("narrow") widths: layer 1 C 16, K2 8, H 32; layer 2 Cm 16, Cv 4, H2 32; nb 4 (water nb 8, nbv 4). Several of
these are hard-coded lane layouts. G has 16 columns per lm (species + layer-0 columns x nb = the MMA's K of 16).

| name | layers / lmax / rc (rc2) | extras | SrTiO3 valid F | B200 ns | A100 ns |
| --- | --- | --- | ---: | ---: | ---: |
| km0 ("L2_47") | 1 / 2 / 4.7 | layer 0 c0 1, K3 | 14.23 | 2.41-2.44 | ~5.0 (rc 4.6: 5.01 at 15.30) |
| kq2 | 1 / 2 / 4.7 | l0c 3 | 11.74 | not timed | not timed |
| kob ("2L36") | 2 / 2 / 3.6 (3.6) | | 8.91 (FP16 weights 9.32; --q16 9.07) | 3.45 | - |
| kt6 | as kob | pair tail 5.5 A | 8.23 | **3.71** | - |
| kw0 | as kob, l0cs 4 | pair tail 5.5 A | 8.13 | ~3.7 (est.) | - |
| koa ("2L40") | 2 / 2 / 4.0 (4.0) | | 7.53 | 4.15 | - |
| u3r ("2L43") | 2 / 2 / 4.3 (3.2) | K3 | 7.86 | 3.63 | 8.39 |
| ks1 | 2 / 3 / 4.3 (3.7) | K3 | 6.39 | - | 10.64 |
| trainer-only best | 2 / 3, Cv 8, nb 8, Gaunt K16 | | **5.07** | not built | not built |

Edges per atom (SrTiO3): rc 3.6 ~15.4, 4.0 ~20, 4.3 ~24, 4.6 ~32.5, 4.7 ~36. The pair tail at 5.5 A has ~56 pairs/atom.

### 4.3 Training

- Native CUDA C++ trainer, no PyTorch (owner's rule). Loss gradients by reverse-over-forward: a tangent pass of the
  force computation along dL/dF, then a reverse pass. Every option is gradchecked in float64.
- Speed: a 600-epoch SrTiO3 run takes 87-133 s on one workstation GPU, so trainer experiments are cheap (minutes).
- Recipe: SOAP optimizer, lr 0.01, cosine schedule, EMA, energy + force + stress loss. Training saturates near 1,500
  epochs.
- `--q16`: FP16-weight training (straight-through rounding of the matrices the engine reads in FP16).
- Seed spread ~1%. The validation sets are small (30 frames), so differences under ~2% are noise.

### 4.4 The engine (V16) and what it costs

Kernels:
- **k0 / k0b**: layer-0 sender scalars and their force backward (gathers, no atomics).
- **k1**: layer-1 forward. Warp tiles of 16 same-species receivers. The per-edge stage computes r, Y, phi and FP16
  hi/lo splits and stages rows in shared memory; G = Y^T Phi comes from an edge MMA (mma.sync m16n8k16, edges on K);
  then the dense C1F products, nu2/K3 and the head MLP run on tensor cores. Writes h, layer-2 messages (packed FP16
  sender rows) and G.
- **k3**: layer-1 reverse. Dense reverse, then the per-edge geometry is recomputed and the force contraction runs as a
  lane-per-edge FP32 SIMT loop ("SB"); the sender force goes by `red.global.add`, the receiver force by warp sum.
- **k2 / k2b**: layer-2 forward (gathers j's packed rows, radial filters in FP32 SIMT, head on tensor cores) and
  backward (zero-atomic: each pair's force computed from both ends; no MMA at all).
- **tail**: pair table, 8 lanes an atom.

Precision: split FP16 (hi + lo) operands with FP32 accumulation; weights rounded to FP16 (PD 2), trained for with
`--q16`. Engine vs FP32 trainer ~3 meV/A RMS, mostly weight rounding. The exact mode (PD 3 + G hi/lo) gets 0.01-0.10
meV/A for +3-4% B200 time. Plain single FP16 adds 2.6-2.9 meV/A in quadrature on trained weights: rejected. Benches on
random weights understate precision errors 2-8x.

Per-kernel times, B200, 2L36 (ns/atom-step): k0 0.12, k1 0.68, k2 0.74, k2b 1.09, k3 0.68, k0b 0.16 = 3.45; tail +0.25.
**Layer 2 is 57% of the two-layer step at 15 edges/atom.**
One layer L2_47 on B200: k1 0.97, k3 1.04, layer 0 ~0.4 = 2.44.

Instruction censuses (ncu, warp instructions):
- **Layer 1: 27.5 per edge (k1 12.1 + k3 15.4) + ~345 per atom.** Of the per-edge part, ~13 is FP32 elementwise
  (geometry proper, i.e. unit vector, Y, phi and their derivatives, ~5.2), HMMA is only 0.5, and ~14 is moves, integer
  ops and control.
- **Layer 2: 46 per edge (k2 12.3 + k2b 33.7) + 572 per atom.** k2b's per-edge cost is mostly real FP32: radial filters
  NB x Cm, the Cv terms and their adjoints.
- 2L36 total ~2,050 warp instructions per atom, ~1,280 of them layer 2. One layer at rc 4.7: ~1,343 per atom, which at
  4 issues/cycle x 148 SMs x 1.9 GHz is a 1.19 ns B200 floor; measured 2.01 ns for k1 + k3 = 56-60% issue efficiency.
- **Budget for < 1 ns on the B200: about 840 warp instructions per atom for forward + backward, at real-world issue
  efficiency (est.).**
- Probes: neither layer is bound by arithmetic or by gathers alone. Sender gathers are 10-13% of layer 2; all force
  atomics off saves only 2.6-3.1%; a trivial edge basis saves 0.13-0.36 ns of k3. The time goes to per-atom dependent
  chains, staging (splits, shared-memory stores, syncs) and occupancy (k1/k3 ~150-170 registers).

Blackwell features tried:
- tcgen05 matches mma.sync (0.97-1.03x) at our sizes: HMMA is 2-4% of instructions, and the edge MMA's M <= 16 per
  receiver cannot fill M = 64/128 without 4-8x padding.
- Clusters, TMA, register caps and a producer/consumer barrier: nothing or worse.
- FFMA2 (packed FP32): 2-5.5%, adopted. SIMT FP16 is no faster than FFMA2 on the B200.

The sub-1 ns B200 point that exists is a speed demo: one layer, lmax 1, no layer 0, rc 3.3, 0.75 ns at **132 meV/A**.
Adding layer 0 gives 1.09 ns at 51.5; lmax 2 + K3 gives 1.50 at 34.9. **Nothing inside the SrTiO3 bar is under ~2.4 ns
on the B200 or under 5.0 ns on the A100.**

---

## 5. Everything we tried (condensed; full tables with sources in `plans/loup-t-history-digest.md` section 4)

### 5.1 Layer-2 forms

| idea | result | verdict |
| --- | --- | --- |
| no layer 2 | SrTiO3 rc 4.6 53.4 (later with layer 0 + K3: 15.75 vs 7.48 two-layer) | layer 2 carries ~8 meV/A |
| B2-S: scalar messages | 12.66 (SrTiO3) | ~2.8 worse than B2-V |
| B2-E: equivariant aggregation of scalar senders | 9.53, but engine 45-98 ns | too costly |
| B2-Q: polarisation field (FastLR-SK block) | 9.95 | field gives nothing for short-range teachers |
| P1 block: 8 O(3) bilinear couplings | 7.32 with B2-V, but +13.6 ns | too costly |
| **B2-V: vector senders, 4 filters, 5 invariants** | 9.03 Cv 8 (SrTiO3), 24.80 (water rc 4.5) | **adopted** |
| B2-VT: vector + tensor senders | 9.87 vs ~10.6; backward ~900 B/edge | rejected |
| filter masks (only some of the 4 filters) | all lose 0.2-2 | all four needed |
| HubNet: only cations carry energy / layer 2 | 74.7 vs 12.6 | rejected |
| one-pass bilinear pair-sum layer 2 (B2-P / B2-Q) | 11.01 / 10.70 vs 7.53 | rejected: a pair sum cannot multiply two neighbours' messages |
| short second hop rc2 < rc | SrTiO3 rc2 3.2-3.7 fine, below 3.2 breaks; water needs rc2 >= 3.6 | adopted |
| wide layer 2 (Cm 32, Cv 8, H2 64) | 7.98 vs 8.91 | ~1 meV/A available, not ported |
| layer 2 on tensor cores (FACTO-style linear filters) | A100 +3% / +58%, B200 2L36 3.70 vs 3.30 | rejected: latency/gather-bound |
| half neighbour list in layer-2 backward | slower everywhere | rejected |

### 5.2 Layer 1: capacity, resolution, body order

- **Width does not pay.** C 64 vs 32 <= 0.5 meV/A. C 32 -> 16 +0.2-0.3. Width oracles (H, H2, K2, K3, C doubled) are
  all within noise. C/H touch only ~1.2 of layer 1's ~5 ns on the A100.
- **Information pays.**
  - Radial resolution for water and salt: nb 8 -12% on water; salt 15.7 -> 9.75.
  - Angular order: lmax 3 -10% on SrTiO3 and -18% on the metal; lmax 4 helps the metal only (-5%).
  - Body order: K3 (nu = 3) 8.86 -> 7.51 on SrTiO3, "the largest lever since layer 2"; Gaunt triples a further -4 to
    -6.5% on all systems (trainer only; aliased version in the engine costs +3 ns for 0.3-0.8 meV/A).
  - Learned layer-0 sender columns: one layer l0c 1 -> 3 -> 8 gives 14.23 -> 11.74 -> 11.68.
- Higher body order beyond K3 paths 3: no gain. Low-rank learned radial: pays only beyond 16 radial columns.
- Per-species-pair cut-offs: nothing over a plain rc. Shorter radius for l >= 1 only: loses. Flat-top first hop: loses
  2 meV/A.

### 5.3 Layer 0

Essential. Without it: one-layer SrTiO3 10.4 -> 38.4; metal +25%. Two compressed columns cost 2x in k1 + k3 with the
current layout (17.7 vs 11.5 ns A100). An index list in k0/k0b helps at large N.

### 5.4 Cut-offs

- SrTiO3 two layers (rc/rc2 -> valid F): 4.0/3.2 8.49, 3.6/3.2 9.76, 3.4/3.2 ~11.5, 3.3/3.2 ~13.7, 3.2/3.0 19.4.
- SrTiO3 one layer: rc 4.2 ~20, 4.6 15.3, 4.7 14.2, 5.0 12.0 (lmax 3, 5.0: 10.1). One layer at rc 3.3-3.8: 26-35 at any
  width.
- Water needs rc >= 4.0 and rc2 >= 3.6 (hydrogen-bond second shell at 3.2-3.6 A).
- Salt is range-bound: layer 2 needs ~6 A.
- Metal: range does not help; angular order and body order do.

### 5.5 Data, recipe, optimizers

- SrTiO3 and water are **capacity-bound, not data-bound**: training error exceeds validation error, and halving the
  data costs only 2-5%. Salt and metal gain 5-10% per doubling.
- Optimizers: Muon and PSGD-Kron lose; SOAP-Muon helps the metal only (-2%). Learning rate, weight decay, EMA and loss
  weights are all noise.
- **MD stability**: every SrTiO3 student without melt data blows up in the 900 -> 5,000 K ramp (onsets 1,900-4,700 K).
  Adding melt frames (to 5,000 K) gives 18/18 survivors at +4.7 meV/A. A radial prior and hot frames do not help.
- Pair tail: -0.6 meV/A on short-cut-off two-layer models (reproduced over seeds), -1.4 at rc 3.4; nothing for one
  layer; 6.5 A no better than 5.5 A.

### 5.6 Kernel-level ideas

| idea | verdict |
| --- | --- |
| SIMT-only fused one-layer kernel | 41-126 ns: tensor cores needed for the edge sums |
| fusing k1 + k3 into one kernel | slower (registers, spills) |
| lane-per-edge FP32 backward in k3 | adopted (-10-13%) |
| packed 16-byte sender rows | adopted (-3%) |
| two atoms a warp in layer 2 | adopted |
| Morton / space-filling atom order | no gain |
| cell-tiled dense pair blocks without a neighbour list | rejected on counts: only 3-13% of candidate pairs are real |
| solid harmonics r^l Y_lm + splines in r^2 | adds instructions; best variant saves ~7% of edge work |
| reusing per-edge basis values across MD steps | history-dependent or hits a 5.4 ns HBM floor |
| pair-tail table instead of Chebyshev | adopted (0.25 vs 0.43 ns) |

### 5.7 Outside proposals already assessed

- Antigravity's sets: B2-S-Gate, filter masks, MicroHop-E2, PolField-Analytic, BondGraph-2H, Bipartite-MO, VLF-MLIP,
  SK-Net, PM-NO (grid/FFT), HubNet, Shell-1L, Delta-Coulomb. All were rejected or bounded by existing runs, because
  their totals stacked unmeasured factors.
- FACTO: already our layout; its tensor-core filters were measured and lost.
- Deep-research designs A, B and C (compact moments with a neural head, a wide atom state with narrow second-hop
  messages, compact moments with a polynomial head) turned out to be instruction budgets rather than designs. B is our
  layer 2. See `plans/deep-research-assessment-2026-12-03.md`.
- An earlier critique proposed widening C with k3 off SIMT, solid harmonics, and FP16 QAT weights: the third is
  adopted; the second was measured and rejected.

---

## 6. What this teaches (constraints any new design must respect)

1. Cost scales with **edges x per-edge work**, and the per-edge work is mostly overhead around a tiny tensor-core
   core. Channel width is nearly free and buys nothing.
2. Accuracy comes from **information** (radial resolution, angular order, body order, the sender's environment), not
   from width.
3. **One layer is not enough for oxides at short range**: one layer needs rc >= 4.6 (~33 edges) to approach the bar,
   while two layers at rc 3.6 (~15 edges) beat it by 2x. But our second layer costs 46 instructions per edge + 572 per
   atom against layer 1's 27.5 + 345, and it is bound by latency and per-atom chains, not arithmetic.
4. **Nothing is arithmetic-bound.** Tensor cores are under 5% of the instructions. A design wins by **removing
   instructions and dependent chains per atom**, not by adding FLOP throughput.
5. **Pair terms are almost free** when tabulated (0.25 ns at 56 pairs/atom) and buy accuracy.
6. Melt-region robustness costs accuracy with the current architecture (+4.7 meV/A).
7. The accuracy axis has slack on SrTiO3 (5-8 meV/A reachable against a bar of 15); the speed axis is 2-5x off.
   Water is the tightest system (bar margin 1.4x).

---

## 7. Where we are now (3 Dec 2026)

- Best usable B200 points: one layer km0 2.41 ns at 14.23 (just inside the bar); two layers kt6 3.71 ns at 8.23.
- A100: nothing inside the SrTiO3 bar under 5.0 ns (best 5.01 at 15.30); water's cheapest in-bar point is 8.73 ns.
  Salt and metal are at 10.9-13 ns.
- Open engineering items: rebuild layer 2 with layer 1's chunked edges and lane-per-edge backward (2L36 -> ~2.3 ns
  B200, est.); learned sender columns C0 up to 8 in the engine; fuse layer 0 into k1/k3; cut the ~14 non-FP
  instructions per edge; time the whole step on the B200.
- These are incremental (est. 1.3-1.6x). **We need a structurally different idea to reach < 1 ns at usable accuracy.**

---

## 8. How I want you to think

Question the structure, not just the kernels. Some directions to provoke you (do not limit yourself to them):
- **What does a per-system model need to represent?** MD at 300-1,000 K visits a thin region of configuration space
  near known structures. Can a model exploit that (reference structures, local displacement coordinates, low-rank
  structure of the teacher's response) while staying exact, smooth and conservative everywhere, including in melts?
- **Edge work vs atom work.** Can the expensive part move from edges (15-36 per atom) to atoms (1), or to pairs of
  species, or to a table, without losing the information that section 6 says matters?
- **A cheaper second hop.** Two layers beat one because of products of neighbours' information. Is there a formulation
  that gets the second-hop information at a pair-term or table price? Section 5.1 shows what fails, and why.
- **A structurally cheaper backward.** Energies whose gradient is a table lookup, or that shares nearly all work with
  the forward pass.
- **Tables everywhere.** Pair tables cost 0.25 ns. What about triplet tables, tabulated radial-angular kernels, or
  learned low-dimensional embeddings that are looked up rather than computed?
- **Design from the budget.** What would a model designed backwards from ~840 warp instructions per atom look like, with
  accuracy added only where the budget allows?
- **Ideas from outside the field** are welcome: graphics (texture sampling, hashing, neural fields), signal processing,
  numerical PDEs, fast multipole methods, coding theory, compressed sensing, the physics of lattice dynamics.

---

## 9. What I want back

1. **At least eight distinct ideas, from safe to radical.** For each: the core idea in two or three sentences, why it
   might beat the current front (km0 2.41 ns at 14.2, kt6 3.71 ns at 8.2 on the B200), and the first reason it could
   fail. Check each against section 5 and say why it is not one of the things we already tried.
2. **Develop the three best fully.** For each:
   - the energy expression and its gradient, showing that it is conservative, smooth at every cut-off and invariant,
     with an exact virial;
   - how it is trained in our trainer: what changes in `loupt.cu`'s forward and reverse passes;
   - the kernel decomposition: what runs on tensor cores (tile shapes for mma.sync on sm_80 and tcgen05 on sm_100), what
     stays SIMT, what is a table;
   - an instruction count per atom for forward + backward at 15-36 edges per atom, with the arithmetic shown, against
     our census (layer 1 27.5/edge + 345/atom, layer 2 46/edge + 572/atom);
   - expected accuracy on SrTiO3 and water relative to km0 and kob, argued from our measurements, not asserted;
   - the smallest experiment in our trainer (minutes of GPU time) that would kill it, and what result would justify
     building the engine.
3. **Critique your own three.** What is the weakest assumption in each, and how confident are you (low / medium /
   high)?

## Rules

- Label every number as measured by us (cite the file), derived (show the derivation) or estimate (say what it rests
  on). Do not present guesses as facts.
- Do not re-propose anything section 5 or our plan files record as tried, unless you explain exactly why the earlier
  measurement does not apply to your version.
- Out of scope: direct-force heads, multiple time stepping, FP8/FP4 or Ozaki splitting, geometry compression as the main
  gain, reusing basis values across steps without an exact correction, long-range fields (the teachers are
  short-range).
- If your answer gets long, keep the three developed proposals complete and shorten the idea list.
