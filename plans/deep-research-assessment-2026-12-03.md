# Assessment of the deep-research architecture report (3 Dec 2026)

The report proposes three designs for the B200:

- **A:** compact moments with a neural head, budgeted at 1.0-1.6 ns per atom-step.
- **B:** a wide atom state with narrow second-hop messages, 1.5-2.4 ns.
- **C:** compact moments with a polynomial head, 0.75-1.2 ns.

It also lists hardware and literature findings.

I checked every claim that touches our code or our measurements against the code and today's runs (rounds ko, k
and l, the ncu opcode census, and the trained-weights precision check). Short version:

- The report's **cost model is right and useful**.
- Its **first and biggest recommendation rests on a misreading of our model**.
- Its speed figures are **instruction budgets, not designs**. They assume about a 30-50% cut in instructions per
  atom without saying where the cut comes from.
- The parts that hold up point at the **same work our own data already ranks first**.

## 1. What holds up

1. **The issue-bound cost model.** It takes our per-edge census (12.1 + 15.4 warp instructions per edge, about 345
   per atom) to 1,343 warp instructions per atom at 36.3 edges per atom. At 4 issue slots × 148 SMs × 1.9 GHz that
   gives a 1.19 ns floor, and our measured k1 + k3 of 2.01 ns means 59% issue efficiency. That matches the 56-60%
   issue-slot use ncu reports on the B200. Two caveats: the census was taken on the 5060 Ti (sm_120 SASS), and the
   B200 code differs in places (FFMA2 in k3, a different minimum-blocks setting). The calibration is still good
   enough to use. **Executed warp instructions per atom are the right metric**, and every proposal should come with
   that number.
2. **"Cheaper geometry or a shorter cut-off alone cannot reach 1 ns; the per-atom work has to shrink too."** Correct.
   At our counts the per-atom fixed part is about 26% of the instructions at rc 4.7, and its share grows as the
   cut-off shrinks.
3. **"Widening C from 16 to 64 adds no neighbour information."** Round ko confirms it:
   - rc 3.8: C 32 gives 20.74 meV/A, C 64 gives 20.69;
   - rc 4.2: C 32 gives 15.35, C 64 gives 15.18.
4. **Wide atom state, narrow messages (B).** This is our layer-2 V design: 16 scalar and 4 vector messages. Its
   "keep messages narrow until accuracy demands more" is now answered by round ko: widening layer 2 (Cm 32, Cv 8,
   H2 64) brings rc 3.6 from 8.91 to 7.98 meV/A (koc against kob). So accuracy does ask for more, by about
   1 meV/A.
5. **Rejected directions.** It confirms our rejection of dense masked tiles. It also rejects reusing per-edge basis
   values across MD steps (a history-dependent energy), and caching the full basis and Jacobian at large N (a
   5.4 ns HBM floor).
6. **Whole-step accounting.** Our ns per atom-step covers the force kernels only. Neighbour-list rebuilds,
   integration and stress reductions are not in it. The report is right that a sub-1 ns claim needs them, and we
   have not measured them on the B200.
7. **Hardware numbers.** The HGX B200 figures (75 TFLOP/s FP32, 2.25 PFLOP/s dense FP16, 7.7 TB/s) are the right
   column of the datasheet. The 80 TFLOP/s and 8 TB/s figures belong to GB200.

## 2. What is wrong or already done

1. **"Exact rank reduction of species-only sender channels: 576 to 108 density floats."** This does not apply.
   - Our density G is already the species-factored one. Its columns are (species + learned layer-0 columns) ×
     radial = (3 + 1) × 4 = 16, so G is 9 × 16 = 144 floats at lmax 2.
   - The C 16 the report read as the edge width is the atom-side mixing width (the C1_l maps, applied after G).
   - The senders are not species-only. One column is a learned environment feature from layer 0 (k0), so there is
     nothing exact to remove.
   - Our data points the other way. More learned sender columns are the cheapest accuracy we have found: l0c 1 to
     8 at rc 4.7 gives 14.2 to 11.7 meV/A (ko6), and 10.4 with C 32 (ko5).
   - This also settles the report's experiment number 1 ("identify the dependency of every k0 column") without a run.
2. **"The unpartitioned 0.43 ns outside k1 + k3."** It is layer 0: k0 0.18 plus k0b 0.24 ns on the one-layer
   lmax 2 shape. It is the learned sender column, so it is partitioned, and it is a real target: 20% of the 2.08 ns
   fp16 step.
3. **"Squared-distance radials and solid harmonics remove the square root."** Our radial basis is a Chebyshev
   recurrence in a warped t with a polynomial envelope. It costs one rsqrt and one rcp per edge (MUFU), plus a
   short FMA chain. At most this saves 2-4 thread instructions per edge out of about 880, under 1%. It would also
   change the basis and need retraining. Not worth a step.
4. **"Packed FP32 (FFMA2) is particularly relevant."** Agreed, and it is partly done: k3's sm_100 path already uses
   FFMA2/FMUL2 for the radial-pair contraction (17 to 10 instructions per lm). The rest (k1's radial recurrence and
   harmonics) was already on our list.
5. **"Cap registers at 64 for 32 warps per SM."** Round j tested exactly this as k3 minimum blocks 9, 10 and 12:
   - lmax 2: 2.414, 2.413 and 2.423 ns, against 2.441 at 7;
   - lmax 3: 2.812, 2.823 and 3.028 ns, against 2.686.

   More resident warps from register caps buy about 1% or cost up to 13%. Occupancy only helps if the live state
   itself shrinks, which means a rewrite, not a launch bound.
6. **The analytic backward (2 × 64 FMAs per edge).** Our k3 already spends about 9 FP warp instructions per edge
   (about 290 thread operations). That covers two columns (species and the learned one) plus the sender-feature
   gradient for layer 0, so it is close to the analytic minimum for our model. The report's per-edge budget of
   14-20 warp instructions, against our 27.5, would have to come from the roughly 14 non-FP instructions per edge
   (moves, integer and predicate work, packing, shared-memory traffic). It does not say how. That is our own
   planned "edge overhead" work, not a new design.
7. **The speed tables.** The A, B and C figures follow from assumed instruction counts (655-950, 950-1,450 and
   420-640 per atom). These are targets, not estimates of a specific kernel.
   - A is roughly our current one-layer model with richer invariants and a bigger head, and the report itself
     says the counts must be replaced by a SASS census.
   - B's 1.5-2.4 ns is a reasonable target for our two-layer model: we measure 3.30 ns (a16), of which layer 2 is
     1.89 ns. That puts the gap in layer 2, which our round k/l data already show.

## 3. Precision: "they still use FP32"

The report assumes FP32 SIMT and split-FP16 tensor-core operands. It allows only 0.5-1 meV/A of engine-vs-FP32
error. Two findings from today change how to read that:

- **SIMT in FP32 is the right call on the B200, for a reason the report does not spell out.** FFMA2 issues two FP32
  FMAs per instruction, the same rate as HFMA2 on half2. Dropping SIMT geometry or contractions to FP16 therefore
  gains nothing on this chip, only precision loss. Lower precision only pays on tensor-core operands: one MMA
  instead of three.
- **On trained weights even the split form exceeds the report's allowance.** The kob two-layer model, on six
  validation frames, gives 2.9-3.8 meV/A RMS engine-vs-FP32 with split FP16 and 7.3-8.0 meV/A with plain FP16. The
  random-weight bench understated both by 2-3x. Plain FP16 is therefore rejected for two-layer models (+2.9 meV/A
  in quadrature on 8.9). The one-layer check is running.

  It also raises a question the report anticipates: where the 3 meV/A of the split form comes from, since the split
  should be near FP32 for the MMAs. A per-kernel error split is worth doing before any lower precision.
- **FP8/FP4:** agreed, out of scope, given what binary16 already costs.

## 4. Architecture C (polynomial head)

The head and atom part is about 345 of 1,343 warp instructions per atom at rc 4.7. A polynomial head attacks a 26%
share at the cost of the hardest accuracy risk: extrapolation in melts, where our neural students already needed
melt data to stop blowing up. It would also need a new trainer path in CUDA C++. Low priority. Revisit only if a
short-cut-off two-layer model makes the per-atom part dominant.

## 5. What to do, ranked by our measurements

1. **Layer-2 kernels (k2 + k2b: 1.89 of 3.30 ns at two layers, rc 3.6).** Port layer 1's chunked edges,
   lane-per-edge backward and segmented sums. At layer 1's cost per edge, the rc 3.6 two-layer model (8.9 meV/A
   narrow, 8.0 wide layer 2) would land near 2.3 ns. That is the report's B target, reached from our design.
2. **More learned sender columns in the engine (C0 up to 8).** This is the measured accuracy lever (-18% at the
   same edges) and it is where tensor cores pay. G's columns grow from 16 to 44 (pad 48), and the new work is two
   GEMM-shaped products per receiver: G = A × S and dS = A^T × dG. The per-edge SIMT geometry stays the same. This
   is the "capacity into channels" idea done on the axis our data supports, the opposite of the report's rank
   reduction.
3. **Layer 0 (0.42 of 2.08 ns one-layer).** Fuse k0b into k3's tail, or k0 into a prologue, or give the learned
   columns a cheaper radial set.
4. **Edge overhead (about 14 non-FP warp instructions per edge):**
   - a precomputed edge-to-atom map per pass;
   - edge records in consumption order;
   - FFMA2 in k1;
   - a single-segment fast path for the receiver sum.
5. **Whole-step timing on the B200, including list rebuilds and integration.** We need this before quoting any
   sub-1 ns figure.
6. **A per-kernel precision error budget** (section 3), before any further precision change.

Not adopted:

- rank reduction (does not apply);
- solid harmonics and q-radials (gain under 1%, needs retraining);
- register caps (measured);
- polynomial head (accuracy risk, small share);
- FP8 and FP4.
