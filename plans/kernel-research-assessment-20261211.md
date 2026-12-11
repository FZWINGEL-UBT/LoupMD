# Assessment: "LoupMD foundation kernels | Where another factor of two could come from" (11 Dec 2026)

Read-only check of each idea against `OPTIMISATION_LEDGER.md` (via `loup_search.py`) and the current code on
`docs-0.0.9` @ `f5bf9c3`. Nothing was run for this note. The review's CPU kit (ZIP) was not attached, only the text.

Overall: the review is careful and its own ceilings are honest. I agree with its decision that no supported 2x exists
for all-mobile OMAT. Two ideas are exact, verified against the code, and buildable now; the rest are either B200-only
(no CU), approximations close to earlier rejections, or a feature.

## Ranking

| # | Idea (review section) | Exact? | Prior record | Verdict |
|---|---|---|---|---|
| 1 | POLAR: keep field gradients + Hessians from the forward gather, 38 -> 26 FFTs per call (7) | Yes (same FP64 numbers, other order) | none; mesh is `5a1b8ff` | **Do next, after FP32 mesh** |
| 2 | Degree-2 reverse: paths 15/16 off the general basis, drop dY[16] / sh16_grad (5) | Yes (coefficient rounding) | S119/S121 `gen-conv-l2-cartesian` did 5 of 7 paths | **Do; modest** |
| 3 | Fixed substrates: masked recompute with cached gradient of the unchanged region (8) | Yes | list5 idea 6 (frozen bulk) not built: "no fixed-atom path" then; there is one now | Feature; owner's call |
| 4 | First interaction: low-rank outer table + full residual below 2.4 A (3) | No (approx.) | list9 #1 functional SVD rejected; list16: shared rank 44-52 at r >= 1.6 A | CPU falsifier only |
| 5 | Channel-map rank bound across U diag(w) V (2) | No unless null space | list5 #2 flat spectra, list18 #2/#3 PCA / low rank rejected | CPU falsifier only; expect fail |
| 6 | B200 paired paths as FFMA2 in the backward conv (4) | Yes | list27: FFMA2 exists on sm_100a only | Blocked (0 CU); ceiling 1.05x by its own maths |
| 7 | MH-1 tcgen05 tensor-memory accumulation windows + bias compensation (6) | No (new rounding) | list14/list26: restart changes tie or lose; tcgen05 0.97-1.03x on students | Blocked (0 CU); low |

## Notes per idea

1. **Saved field derivatives (POLAR mesh).** Confirmed in `src/polar_mesh.cu`: `features` does per spin 1 D2Z + 2 Z2D
   and discards the two fields; `features_bwd` (lines 460-491) re-spreads q, re-transforms it, and spends two Z2D +
   two `gather<2>` only to rebuild those fields for the receiver's Hessian term. With grad (3) + Hessian (6) per atom,
   field and spin kept from the forward gather, the reverse needs the two adjoint spreads, 2 D2Z, 1 Z2D, 1 gather.
   Stress still needs the source spectrum F per (pass, spin) for the radial virial: keep it only when stress is on.
   Composes with the FP32 mesh (step 2 of `plans/exact-kernels-a-c.md`), which lowers each FFT's cost, so the two
   gains multiply rather than add. Only matters where the mesh is selected over the direct sum (large cells): retune
   the crossover on a forward + backward pair, as the review says. The coarser degree-9 window (section 7, second
   half) is an approximation with its own gate; park it until the exact parts are in.
2. **Degree-2 reverse.** Confirmed: `codegen/gen_generic.py` still builds `dY[16]` and calls `sh16_grad` (lines
   1236-1271) for the two paths left on the general basis. Exact algebra; the review's own estimate is ~115 us on the
   573-581 us S121 kernel (OFF23-L water216), a few % of the step; also reaches OMOL-0 XL and POLAR-1-L. Correctness
   on the 5060 Ti, timing on leto. Count H:Q contractions in SASS before building (offline census).
3. **Fixed substrates.** The old rejection's reason (no fixed-atom path) is gone, so per the re-screen rule this is
   open again. It is a feature for slab / embedded runs, not a kernel speedup, with heavy bookkeeping (C1..C4 sets,
   cache invalidation on rebuild, all incoming edges in reverse). Worth it only if the owner runs such systems.
4. **Short-bond correction.** New twist on list9 #1, but list16's table already shows layer 0 needing shared rank
   44-52 even from 1.6 A; the review itself says k = 48 saves ~369 us (~5% OMAT) before the correction's cost. Run its
   `sparse_first.py` on the real OMAT-0 medium bundle (CPU, leto) as a falsifier; build only if k <= 32 holds at
   2.4 A with slopes.
5. **Channel-map rank.** The review calls it lowest confidence; prior spectra are flat. A cheap CPU falsifier
   (`transfer_probe.py` on real bundles); stop if the bound is large at 32/48, as it says.
6. / 7. **B200 items.** Cannot run at 0 CU. Item 6's best case is 1.048x on the old mix; item 7 repeats a schedule
   family that tied before and adds a new numerical hypothesis. Note: two-half schedules overflow on POLAR-1-S at
   large cells (11 Dec, `pol-w2-half-overflow`), so any new half scheme must be gated per model family.

## Suggested order

1. FP32 PolarMesh (owner-approved if gated 3x) - in progress.
2. Saved field derivatives in `features` / `features_bwd` (exact), then crossover retune at NaCl 13,824 / 32,768.
3. Degree-2 reverse paths 15/16 (exact), offline SASS census first.
4. CPU falsifiers for 4 and 5 on leto if the review's ZIP is available.
5. Fixed substrates only on the owner's go; B200 items when there is CU again.
