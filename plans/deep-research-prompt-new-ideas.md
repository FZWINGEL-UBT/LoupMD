# Think for yourself: invent new architectures for very fast, conservative, per-system MLIP students on A100/B200

This is not a literature review. The literature on interatomic potentials below ~1 ns per atom-step is thin, and the
obvious ideas are already in our repository with their measurements. I want new ideas you derive yourself from first
principles: from the physics, the mathematics of the model, and the hardware. Use papers only to check a fact (a
hardware number, whether an idea already exists), never as the source of a proposal. Keep searching to a minimum and
spend your effort on thinking, deriving and estimating.

## The setting
We distil a MACE teacher (MACE-MH-1, `omat_pbe` head) into small per-system student potentials (one model per chemical
system; benchmark system SrTiO3, also water) for molecular dynamics. Students are trained in our own CUDA C++ trainer
(hand-written reverse-over-forward for the force-loss gradients) and run in our own CUDA engine. Hard constraints:
forces are conservative (F = -dE/dr, exact virial), the energy is smooth (no steps at any cut-off), the model is
invariant to rotation, translation and permutation of like atoms. Direct-force heads and multiple time stepping are out.

Targets: <= 5 ns per atom-step on an A100 for every system within its accuracy bar; below 1 ns per atom-step on a B200
(sm_100: tcgen05/TMEM, 2-CTA MMA, TMA) as a feasibility demo, ideally at two-layer accuracy (~8-9 meV/A on SrTiO3).

## Read our code and records first (public GitHub, branch `fast-tiers`)
Repository: https://github.com/FZWINGEL-UBT/LoupMD/tree/fast-tiers
(raw files: `raw.githubusercontent.com/FZWINGEL-UBT/LoupMD/fast-tiers/<path>`)

- `plans/loup-t-spec.md`: the student's equations.
- `plans/fast-student-redesign.md`: every round so far: accuracy tables, B200/A100 timings, instruction censuses, and
  the ideas we tried and rejected, with numbers. Read the end (rounds kt, kv, kw, m, n, o) closely.
- `plans/deep-research-assessment-2026-12-03.md`: why the last outside proposals did not hold up.
- `src/train/loupt/loupt.cu` (trainer), `src/train/loupt/loupt_kernels.cuh`, `src/train/loupt/loupt_tc_v16.cuh`
  (layer 0/1 kernels k0/k0b/k1/k3), `src/train/loupt/loupt_tc_v16_l2*.cuh` (layer 2, k2/k2b),
  `src/train/loupt/loupt_v16_go.cuh` (launch sequence).

## What we know (measured; treat as ground truth)
- Best two-layer student 2L36: 3.45 ns/atom-step on B200, 8.2-9.1 meV/A on SrTiO3. One-layer students: 11.7-21.9 meV/A,
  1.5-2x faster. The many-body cut-off cannot go below ~3.6 A without large losses.
- The backward (dE/dr) kernels are about half the step; k3 (dense reverse plus a lane-per-edge FP32 SIMT contraction)
  is the largest single item.
- Edge geometry is only 5.2 warp-instructions per edge: the cost is in the per-edge channel contractions and their
  adjoints, not in computing harmonics.
- A tabulated pair term (Hermite cubics in r^2) costs 0.26 ns/atom-step at ~56 pairs/atom and buys 0.6-1.4 meV/A. Table
  lookups are cheap; per-edge matrix work is expensive.
- Split FP16 activations with FP16 weights (straight-through QAT) are production; lower precisions lost.
- A one-pass pair-sum layer 2 was 1.4x worse than our layer 2: products of two neighbours' messages after aggregation
  matter.
- Under 1 ns on B200 means roughly < 840 warp-instructions per atom for forward + backward. We are issue/latency-bound,
  not bandwidth-bound.

## How I want you to think
Question the structure, not just the kernels. Some directions to provoke you (do not limit yourself to them):
- What does a per-system model actually need to represent? The configurations MD visits at 300-1000 K are a thin
  manifold near known structures. Can the model exploit that (reference structures, local displacement coordinates,
  low-rank structure of the teacher's response) while staying exact, smooth and conservative everywhere?
- Can the expensive part move from edges to atoms, or from every step to rarely (things that change slowly along a
  trajectory), without breaking energy conservation?
- Can the backward pass be made structurally cheaper than the forward: energies whose gradient is a table lookup, or
  shares nearly all work with the forward?
- Can tensor cores carry the neighbour sum itself (dense small blocks of atoms, sorted cells, batched geometry) instead
  of per-edge SIMT work?
- What would a model designed backwards from 840 warp-instructions per atom look like, with accuracy added only where
  the budget allows?
- Ideas from outside the field are welcome: graphics (texture sampling, hashing, neural fields), signal processing,
  numerical PDEs, fast multipole methods, coding theory, compressed sensing, physics of lattice dynamics.

## What I want back
1. At least eight distinct ideas, from safe to radical. For each: the core idea in two or three sentences, why it might
   beat our 2L36 on the accuracy-versus-speed Pareto front, and the first reason it could fail.
2. Pick the three best and develop each fully:
   - the energy expression and its gradient (show it is conservative, smooth at every cut-off, invariant, with an exact
     virial);
   - how it is trained in our trainer (what changes in `loupt.cu`'s forward and reverse passes);
   - the kernel decomposition (what runs on tensor cores, tile shapes for mma.sync on sm_80 and tcgen05 on sm_100, what
     stays SIMT), and an instruction count per atom for forward + backward at ~50-80 neighbours, with the arithmetic
     shown;
   - expected accuracy relative to 2L36, argued, not asserted;
   - the smallest experiment in our trainer that would kill it, and what result would justify building the engine.
3. Critique your own three: what is the weakest assumption in each, and how confident are you (low / medium / high)?

## Rules
- Label everything as one of: measured by us (cite the file), derived (show the derivation), or estimate (say what it
  rests on). Do not present guesses as facts.
- Do not re-propose what our plan file records as rejected unless you explain exactly why the earlier measurement does
  not apply.
- Out of scope: direct-force heads, multiple time stepping, FP8/FP4 or Ozaki splitting, geometry compression as the main
  gain, reusing basis values across steps without an exact correction.
- If your answer gets long, keep the three developed proposals complete and shorten the idea list.
