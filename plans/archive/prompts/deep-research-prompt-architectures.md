# Deep research: new architectures for very fast, conservative, per-system MLIP students on A100/B200

## Who we are and what we have
We distil MACE teachers (MACE-MH-1 `omat_pbe` for SrTiO3, salt and metal; MACE-OFF24-medium for water) into small per-system student potentials (one model per chemical
system; benchmark system SrTiO3, also water) for molecular dynamics. Students are trained in our own CUDA C++ trainer
(hand-written reverse-over-forward for the force-loss gradients) and run in our own CUDA engine. Forces must be
conservative (F = -dE/dr, exact virial). Direct-force heads and multiple time stepping are out of scope.

Targets: <= 5 ns per atom-step on an A100 for every system within its accuracy bar; a feasibility demo below 1 ns per
atom-step on a B200 (sm_100, tcgen05/TMEM, 2-CTA MMA, TMA allowed).

## Read our code and records first (public GitHub, branch `fast-tiers`)
Repository: https://github.com/FZWINGEL-UBT/LoupMD/tree/fast-tiers

Read these before proposing anything; they hold the exact equations, the kernels and every measurement:
- `plans/loup-t-history-digest.md`: a 600-line digest of the whole project (every idea tried, with numbers and sources). Start here.
- `plans/loup-t-spec.md`: the student's equations (geometry, layer 1, layer 2 variants, energy/forces/stress, the
  reverse-over-forward loss gradient).
- `plans/fast-student-redesign.md`: the redesign plan and the log of every round (accuracy tables, B200/A100 timings,
  kernel censuses, rejected ideas with their numbers). The latest rounds (kt, kv, m, n, o) are at the end.
- `plans/deep-research-assessment-2026-12-03.md`: our check of a previous deep-research report, claim by claim. Do not
  repeat what it rejects.
- `plans/fast-tiers.md`, `plans/ilmlip-a100-h100-kernels.md`: earlier A100/H100 profiles of the deployed students.
- Trainer: `src/train/loupt/loupt.cu` (model, forward, reverse passes, training loop, the V16 bench),
  `src/train/loupt/loupt_kernels.cuh` (elementwise and pair-tail kernels).
- Engine (V16): `src/train/loupt/loupt_tc_v16.cuh` (layer 0/1 forward and backward kernels: k0/k0b, k1 = edge
  messages on mma.sync with split FP16, k3 = dense reverse + lane-per-edge FP32 SIMT backward),
  `src/train/loupt/loupt_tc_v16_l2*.cuh` (layer 2, k2/k2b), `src/train/loupt/loupt_v16_go.cuh` (launch sequence).
Raw files: replace `github.com/FZWINGEL-UBT/LoupMD/tree/fast-tiers/` with
`raw.githubusercontent.com/FZWINGEL-UBT/LoupMD/fast-tiers/`. Cite file and section when you rely on something there.

## What we measured (treat as ground truth; do not re-derive)
- Current best engine: message-passing student, 1-2 interaction layers, C = 36-40 channels, cutoff ~3.6-4.7 A.
  Two-layer model 2L36: 3.45 ns/atom-step on B200, force error 8.2-9.1 meV/A against the teacher on SrTiO3. One-layer
  models: 11.7-21.9 meV/A.
- Time split: backward (dE/dr) kernels are about half the step. The dense reverse plus the lane-per-edge FP32 SIMT
  backward contraction (k3) is the single largest item.
- Edge geometry (unit vector, radial basis, angular terms) costs only 5.2 warp-instructions per edge. Schemes that
  "compress geometry" (solid harmonics R_lm = r^l Y_lm, radial splines) save at most ~7%. Do not propose geometry
  compression as a main gain.
- Precision: split FP16 activations (hi + lo) with FP16 weights trained via straight-through rounding (QAT, `--q16`)
  are production. FP8/FP4 and Ozaki-style splitting lose. Plain single-FP16 activations were reverted.
- A pure pair term tabulated as Hermite cubics in u = r^2 costs 0.26 ns/atom-step at ~56 pairs/atom on B200 and improved
  two-layer accuracy 8.9 -> 8.2 meV/A. Tabulated pair/triplet terms are cheap for us.
- A one-pass, receiver-owned bilinear layer 2 (pair sums of messages) was 1.4x worse than our layer 2 (B2-V).
- The issue-slot budget: under 1 ns/atom-step on B200 means roughly < 840 warp-instructions per atom for the whole
  step (forward + backward).
- We are latency/issue-bound, not bandwidth-bound, at these sizes.

## What I want
1. A survey (2023-2026) of interatomic-potential architectures and GPU implementations that reach high accuracy per
   FLOP or per instruction, with emphasis on:
   - models where the per-edge work is a fixed small tensor contraction that maps onto tensor cores in BOTH forward and
     backward;
   - atom-centred descriptors with linear or low-rank readouts (ACE/PACE, MTP, POD, SNAP, UF3, tabGAP, Allegro-style
     edge models, Cartesian/irreducible-Cartesian tensor models, SO(2)/eSCN-style convolutions, low-rank or
     tensor-decomposed many-body terms);
   - tabulated / spline many-body terms (pair, triplet, embedding-type) and their accuracy when distilled from a
     foundation model;
   - ways to make the backward pass cheaper than ~1x the forward (analytic adjoints, sharing intermediates,
     recomputation vs storage, receiver-owned scatter-free formulations);
   - one-layer models that reach two-layer accuracy (wider receptive field without message passing, larger cutoff with
     cheap terms, learned long-range or pair corrections).
2. For each candidate: an estimate of warp-instructions per atom (forward + backward) at ~50-80 neighbours, what runs
   on tensor cores vs SIMT, expected accuracy relative to our two-layer student, and whether it stays conservative
   with an exact virial.
3. Three to five concrete architecture proposals for our setting, ranked by expected (accuracy, ns/atom-step) Pareto
   gain over our 2L36 baseline. Each one needs: equations in the notation of `plans/loup-t-spec.md`, which of our
   kernels it replaces or changes, the kernel decomposition (which contractions become MMA tiles; tile shapes for
   mma.sync on sm_80 and tcgen05 on sm_100), an instruction budget, the main risk, and the smallest experiment in our
   trainer that would kill it.

## Rules for the answer
- Cite every paper with title, authors, year and arXiv ID or DOI. Mark any number you did not read in the source as
  "estimate". Do not invent papers; if you are unsure a paper exists, say so.
- Keep claims from papers, facts from our repository, and your own reasoning separate.
- Do not recommend: direct-force heads, multiple time stepping, FP8/FP4 or Ozaki splitting, geometry compression as the
  main gain, grid/FFT-based local terms, reusing basis values across Verlet steps, or anything our plan file already
  records as rejected (unless you show why the earlier measurement does not apply).
- If your answer gets long, finish the proposals section first and shorten the survey.
