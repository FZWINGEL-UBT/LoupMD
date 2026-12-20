# Paired TRAIN-only size and recipe diagnostics

This preregistration uses the [nested TRAIN release](CEILING_DATA.md)
(OMat24) and one fixed 2,048-frame
internal holdout. The holdout is not the long120 development panel or a final
test. It never contributes to fitting, descriptor statistics or energy zeros.
No external model, teacher, extra labels or post-fit shifts. Report all fits;
no choice of best epoch, recipe, architecture or seed.

## Fixed cells and endpoints

* B = V44; S = V46 MIRAP-S. Use seeds 42/43/44, with the same ordered
  training examples within a tier and seed. Both receive C (control) and P
  (full loss change, control optimizer) at 256, 2,048 and 16,384 frames.
  At 16,384 only, also score W (weights), R (shape), N (reduction/target),
  O (SOAP refresh 8), X (P with O), and A (control with SOAP LR multiplier
  1.0, refresh 32). Total: 72 fits. These are local adaptations of
  [Wu et al., Eq. S29](https://arxiv.org/abs/2612.16718), not reproduction
  of their training run. Use the signed native runner for exact definitions.
* Fixed exposure per configuration: end of pass 32, hence 64/512/4,096
  batches of 128 frames for the three sizes. Fixed optimization budget:
  update 4,096, hence pass 2,048/256/32 for those sizes. The two endpoints
  coincide at 16,384; count that prediction only once.
* Report unweighted Cartesian component RMSE and MAE (meV/Å) on the entire
  fit tier, its exact common 256-frame prefix and the internal holdout.
  Reconcile all-site forces to native per-split EMA logs. Pool the native
  energy and tensile-stress RMSEs in quadrature over fits (meV/atom and
  meV/Å³). Those logs are rounded aggregates, not frame-level predictions;
  do not infer energy/stress formula intervals or separate core metrics.

## Contrasts and uncertainty

At each common endpoint compare S−B by recipe, and P−C within B and S and
as **(S−B)P − (S−B)C**. Use the same comparisons against C for the remaining
16,384 recipes and additionally X−P to isolate refresh under P. Report
2,048−256 and 16,384−2,048 changes for C and P on the same core and held-out
rows; do not pair changing full-tier FIT populations. The primary recipe
comparison is the full 16,384 tier at update 4,096.

Pool squared and absolute component errors over fits, never predictions.
For each population use 2,000 paired reduced-formula bootstrap resamples
(seed 20261217, lexicographic formula order). Carry every frame of a given
formula together and all fits, arms and endpoints through the same draws.
Recompute RMSE/MAE before taking contrasts. Intervals are central 95%
percentiles conditional on the three fits, not uncertainty over new training
seeds. A **resolved** change excludes zero and has at least two of three
seed changes in the same direction. Report the unadjusted intervals as
diagnostics, not a simultaneous significance test. Changes with size mix
more examples and a different optimization trajectory. Neither a residual
floor nor a plateau follows from these finite fits.

## Conditional T24 transfer diagnostic

Only P is eligible. Require successful technical QA and complete finite fits,
plus **both** architectures' 16,384 terminal holdout force RMSE strictly
below 1.25 × their C value. Also require at least one of:

1. A resolved P−C gain in holdout force RMSE or MAE in either architecture.
2. A resolved change in the holdout S−B gap in RMSE or MAE, either direction.
3. At least 5% lower pooled holdout energy RMSE for P in one architecture
   with at least two of three paired seeds improving.

No substitute if this fails. Passing does not authorize a run: require
explicit approval for three fresh B and S fits each under P, on the original
T data for 24 epochs. Only their terminal development scores would be
contrasted with signed historical controls. No changed-recipe H72, promotion
or production claim follows.

## Score replay

After the [runner](../../tools/loup_f3r_screen/ceiling.py) signs all 72
fits, supply the independently communicated SHA256 of `results/ceiling.json`
as `TRAINING`. Run the [scorer](../../tools/loup_f3r_data/ceiling_score.py)
on the shared **CPU only**, using the same interpreter for replay:

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
S=tools/loup_f3r_data/ceiling_score.py
"$PY" -B "$S" score  "$TRAINING" "$OUT/ceiling_score.json"
"$PY" -B "$S" verify "$TRAINING" "$OUT/ceiling_score.json"
```

`ARCH-RECIPE-SIZE-PASS` identifies an endpoint. `results.eval` is the
fixed holdout, `core` the fixed FIT prefix, and `256`, `2048`, `16384`
the respective full FIT populations. `gap-P-C` is the signed change in
S−B. Check the signed ledger and XYZ prefixes, each fit and endpoint
digest, native core, every frame/atom/Z and reference force before scoring.
Require all 192 CSV-derived full-panel RMSEs to agree with the rounded
native logs within 0.01 meV/Å. `transfer.numeric_condition` is the
predeclared triage outcome, not permission to launch. Optional energy
sidecars have no effect on the scores or the gate.

## Result: better held-out forces under P, no resolved shift in the gap

[Full paired scores](ceiling_score.json) · [Signed fit inventory](ceiling.json)

**P passed the numerical gate for the transfer diagnostic.** All three seeds
improved held-out force RMSE and energy RMSE for each architecture. P
reduced pooled energy RMSE by 41.8% (B) and 45.7% (S), but **raised**
stress RMSE by 0.46 and 0.58 meV/Å³ respectively. The gate is not an
overall ranking: neither model improved on every metric.

### 16,384 FIT frames, 4,096 updates, 32 visits

| Architecture, recipe | FIT F RMSE / MAE | Holdout F RMSE / MAE | Holdout energy RMSE | Holdout stress RMSE |
|---|---:|---:|---:|---:|
| B, C | 161.49 / 119.27 | 371.42 / 222.71 | 107.36 | 36.17 |
| B, P | 168.85 / 111.12 | 356.06 / 211.81 | 62.50 | 36.62 |
| S, C | 208.52 / 144.98 | 323.31 / 191.89 | 87.50 | 35.98 |
| S, P | 220.18 / 142.66 | 309.33 / 182.32 | 47.55 | 36.55 |

| Held-out force contrast (meV/Å) | ΔRMSE [95%] | ΔMAE [95%] |
|---|---:|---:|
| P−C, B | −15.36 [−20.27, −10.10] | −10.90 [−12.40, −9.40] |
| P−C, S | −13.98 [−18.05, −10.02] | −9.57 [−10.72, −8.44] |
| S−B, C | −48.11 [−55.96, −39.94] | −30.83 [−33.04, −28.59] |
| S−B, P | −46.74 [−53.71, −39.55] | −29.49 [−31.51, −27.48] |
| (S−B)P − (S−B)C | +1.37 [−6.04, 8.50] | +1.33 [−0.39, 3.18] |

S had **higher FIT RMSE but lower holdout RMSE** than B with either
recipe. P also raised FIT RMSE (+7.36 B, +11.66 S) while reducing FIT
MAE. This distinguishes fitting the training configurations from scoring
new ones within this sample. The direction of S−B on this small OMat24
holdout differs from the [full T study](DATA.md#horizon-result-both-improve-no-resolved-narrowing).
Those studies differ in data, support, head mix, exposure and schedule;
the difference cannot be attributed to scale alone.

### Size and exposure

Entries are force RMSE (meV/Å) on the **same 256 core / same 2,048
holdout**. At 32 visits the update counts grow with the tier. At 4,096
updates the smaller tiers repeat examples more often.

| FIT size | Updates | B C | S C | B P | S P |
|---|---:|---:|---:|---:|---:|
| 256 | 64 | 970.04 / 1840.44 | 2262.26 / 2375.84 | 1225.68 / 1802.45 | 2345.54 / 2436.33 |
| 256 | 4096 | 0.25 / 1592.05 | 0.60 / 1359.75 | 1.75 / 1485.27 | 1.70 / 1339.85 |
| 2048 | 512 | 152.67 / 938.69 | 281.57 / 660.36 | 150.15 / 841.39 | 310.83 / 640.19 |
| 2048 | 4096 | 4.77 / 912.40 | 41.02 / 711.52 | 8.68 / 834.36 | 67.36 / 637.94 |
| 16384 | 4096 | 158.93 / 371.42 | 202.26 / 323.31 | 162.95 / 356.06 | 211.19 / 309.33 |

Both models nearly interpolated 256 frames without approaching their
larger-tier holdout errors. At fixed updates, both increases in FIT size
reduced holdout RMSE for all four columns (all eight paired intervals
below zero). More visits at fixed size did not always help: S C at 2,048
went from 660.36 to 711.52 on the holdout while improving on the core.
This is not evidence for a hard limit on either architecture.

### Other preregistered contrasts

Held-out ΔRMSE in meV/Å, 16,384 tier, relative to C unless specified.
Each row changes the stated recipe component, not a separately tuned
learning-rate schedule.

| Change | B [95%] | S [95%] |
|---|---:|---:|
| W: weights | +1.72 [−1.85, 5.45] | −1.15 [−4.68, 2.25] |
| R: robust shape | −19.65 [−23.92, −14.69] | −12.83 [−16.75, −8.36] |
| N: reduction and target | +115.70 [99.80, 134.40] | +198.30 [166.10, 233.68] |
| O: refresh 8 | −1.07 [−4.28, 2.18] | +0.60 [−3.60, 4.64] |
| A: LR multiplier 1.0 | +10.78 [6.99, 15.14] | +6.83 [3.02, 11.59] |
| X: P plus refresh 8 | −12.65 [−17.74, −7.40] | −11.61 [−16.33, −6.61] |
| X−P: refresh 8 under P | +2.70 [−1.07, 6.96] | +2.37 [−1.49, 6.55] |

R alone improved force RMSE in both models. N alone hurt both, especially
S. W lowered energy RMSE to 70.00 / 53.62 meV/atom without a resolved
force RMSE gain. Neither refresh comparison resolved a force RMSE benefit.
These component effects do not add linearly to P.

**Verification.** Scorer `cbc21e3fdf`, TRAIN `88a4bb1b03d1…`, signed fits
`28bf079bf885…`, score `ebc945999401…`. The seed-42 large-tier continuation
`77bb6f676895…` preserved all seven signed fits and covered exactly the
nine untouched cells on the same GPU, anchor and per-architecture starts.
All 72 fits and 192 exports passed; maximum discrepancy from native force
RMSE was 0.00494 meV/Å. CPU replay reproduced the receipt. Independent
recomputation with the original `rotate_effects.force` estimator matched
the two primary P−C contrasts and interaction (both metrics, limits and
seed deltas) to within 10⁻¹⁰ meV/Å.

## Separate MIRAP-M size diagnostic: fixed comparisons

Test whether the larger V47 model (M) reduces S's fit error, and whether
any improvement carries over to the fixed holdout. Add **12** fits:
M under C and P, 2,048 and 16,384 FIT frames, seeds 42–44. No additional
optimizer, data tier, epoch, head, model selection or external label.
Reuse signed B/S predictions from the original study; do not refit them.

* Require identical data hashes, tier-specific TRAIN anchors, permutation
  hashes and exposure counts through every reported pass. S and M share
  the analytic core and neighbor cutoffs but not their learned features
  or parameter count. Hold seed and per-tier order fixed, not random
  tensors across widths or training seconds.
* At 16,384 / 4,096 updates, primary contrasts are **M−S under C and
  under P** on full FIT and the internal holdout. Also report M−B, P−C
  within each architecture and the changes in those architecture gaps.
  Report the smaller tier both at pass 32 and at 4,096 updates, and the
  common 256-frame prefix for both sizes. Pass 32 is already terminal
  at 16,384. Keep the same component errors, formula draws and seed
  pairing as above; give native E/S RMSE on full FIT and holdout.
* A lower FIT error alone is not evidence of better transfer. These
  comparisons condition on historical controls with different binaries
  and possibly different devices. They cannot establish an asymptotic
  capacity limit or authorize mixed T training.

The [M evaluator](../../tools/loup_f3r_data/medium_score.py) reads only
the two selected tiers of each recipe and regenerates the archived B/S
intervals on each pass. `controls` is CPU-only, requires no V47 fits, and
reproduced all three historical endpoint sets before M scoring.
Use the same CPU environment above and the signed `results/medium.json`
SHA256 as `MEDIUM`. Use original scorer `cbc21e3fdf` for historical
`ceiling_score.json`; do not overwrite either study.

```sh
D=tools/loup_f3r_data/medium_score.py
"$PY" -B "$D" controls
"$PY" -B "$D" score  "$MEDIUM" "$OUT/medium_score.json"
"$PY" -B "$D" verify "$MEDIUM" "$OUT/medium_score.json"
```

`SIZE-PASS` indexes each endpoint. `eval.eval` contains holdout forces,
`fit.SIZE` and `fit.core` full FIT and common-prefix forces; `eval.heads`
and `fit.heads` give full-panel energy and stress. `M-S-change` means
(M−S)P − (M−S)C; seed order is 42, 43, 44 throughout.

## MIRAP-M result: lower fit and holdout force errors than S

[Paired M scores, all endpoints](medium_score.json) · [Signed M fits](medium.json)

At **16,384 FIT frames and 4,096 updates**, M reduced FIT force RMSE
relative to S by about 47 meV/Å. Roughly half that absolute difference
appeared on the internal holdout. Every seed favored M over S on both
sets under both recipes. On FIT, M drew close to B under C and remained
slightly worse under P. On the holdout, M improved on both.

| Recipe | M FIT RMSE / MAE | M−S FIT RMSE [95%] | M holdout RMSE / MAE | M−S holdout RMSE [95%] | M−S holdout MAE [95%] |
|---|---:|---:|---:|---:|---:|
| C | 160.60 / 114.90 | −47.92 [−48.78, −46.99] | 299.56 / 179.15 | −23.75 [−29.57, −18.40] | −12.74 [−14.05, −11.39] |
| P | 173.37 / 112.58 | −46.81 [−48.11, −45.56] | 286.98 / 168.74 | −22.35 [−26.59, −18.00] | −13.57 [−14.76, −12.42] |

Force units are meV/Å. Versus B, the corresponding FIT RMSE differences
were −0.89 [−2.19, 1.03] and +4.53 [3.55, 5.56]; the holdout differences
were −71.86 [−78.41, −65.22] and −69.09 [−75.65, −62.67]. Under P, M
lowered its own holdout RMSE by 12.58 [9.20, 15.83] and MAE by 10.40
[9.42, 11.42] despite an increase in FIT RMSE. The changes in the
holdout RMSE gaps were unresolved: +1.40 [−3.50, 6.65] for M−S and
+2.77 [−2.56, 7.75] for M−B.

### Smaller tier and endpoint checks

At 2,048 frames M already had lower holdout RMSE than S after 32 visits.
By 256 visits M had reduced FIT error much further, **without** a lower
holdout point estimate. The M−S difference depended on the recipe and
endpoint: the change in holdout RMSE gap was −15.65 [−26.56, −5.48]
at visit 32 but +28.09 [15.89, 40.39] at visit 256. Comparing either
of those directly with the 16,384 terminal gap confounds dataset size
with number of updates or number of visits.

| M size / pass | Recipe | FIT / core / holdout force RMSE | M−S holdout RMSE [95%] | Holdout energy / stress RMSE |
|---|---|---:|---:|---:|
| 2048 / 32 | C | 201.59 / 195.67 / 603.90 | −56.46 [−69.10, −41.60] | 200.78 / 40.45 |
| 2048 / 32 | P | 209.92 / 202.75 / 568.08 | −72.11 [−84.03, −58.49] | 115.60 / 37.80 |
| 2048 / 256 | C | 8.45 / 8.92 / 617.07 | −94.45 [−107.39, −82.12] | 172.96 / 38.60 |
| 2048 / 256 | P | 28.65 / 20.11 / 571.59 | −66.35 [−76.98, −56.17] | 112.33 / 37.07 |
| 16384 / 32 | C | 160.60 / 152.59 / 299.56 | −23.75 [−29.57, −18.40] | 80.19 / 35.17 |
| 16384 / 32 | P | 173.37 / 164.11 / 286.98 | −22.35 [−26.59, −18.00] | 48.43 / 36.45 |

At 16,384, M's holdout energy RMSE (meV/atom) was lower than S under
C (80.19 vs 87.50) but not P (48.43 vs 47.55). Stress RMSE (meV/Å³)
was 35.17 vs 35.98 under C and 36.45 vs 36.55 under P. Thus the
force improvement does not imply uniform gains. The comparison supports
a benefit from this larger variant in the nested OMat24 regime only.
It does not establish a pure parameter-count effect, a mixed T ranking,
a compute-matched win or a scaling law.

**Verification.** Evaluator `1a51d959fd`, M training `eaafa5618866…`,
score `309dd5a8b1f6…`. The 12 new fits and 24 matched B/S controls
shared seed-specific tier anchors and ordered draws. M and S matched
cumulative work, device class and driver; eight pairs also matched UUID
(the exceptions were both recipes at 16,384 seed 42 and 2,048 seed 43).
Maximum CSV versus native force discrepancy: 0.004993 meV/Å. CPU replay
reproduced the score exactly. Independent resampling via a formula-count
matrix recovered both 16,384 holdout M−S contrasts and their interaction,
RMSE and MAE including interval bounds, to within 10⁻¹⁰ meV/Å.

## FACTO-S reconstruction: fixed nested comparisons

This diagnostic adds exactly 12 F fits from the native
[FACTO-S reconstruction](https://arxiv.org/abs/2611.03276v2), not an
official model. Use **the same C and P tiers as the M study**: 2,048
and 16,384 FIT frames, seeds 42–44, pass 32 and update 4,096 (one shared
endpoint at 16,384). Require signed TRAIN-only input hashes, anchors,
unit weights, order, atom counts and the same 6 Å list as M/S. No 256
fit, extra optimizer or altered loss. The 256 prefix is for scoring only.

* Primary: **F−M** under C and under P at 16,384 on full FIT and the
  fixed 2,048 internal holdout. Secondary: F−B, F−S, P−C and the
  change in each gap under P. Report the same contrasts on the fixed
  core and at both smaller-tier endpoints. Preserve all original
  controls; no selecting a tier, pass, seed or recipe by outcome.
* Use the original pooled component RMSE/MAE, per-seed contrasts and
  2,000 paired reduced-formula intervals. Report full FIT and holdout
  energy and tensile-stress RMSE, not energy or stress on the prefix.
  Validate the distinct F core and original force labels, finite
  predictions and signed fit/holdout logs within the same 0.01 meV/Å
  force tolerance. Reproduce the M control receipts before adding F.
* Report measured costs separately. This is not a matched-time test.
  The internal holdout is not evidence on mixed T pretraining or a
  final test set. No GPU launch or scaling follows from these estimates.

**CPU control replay.** The [nested evaluator](../../tools/loup_f3r_data/facto_score.py)
checked the F control ledger `6311721a9174…` against both signed copies
of the original order (`79446748f68f…`). It reconstructed the complete
B/S/M C/P result `medium_score.json` byte for byte (`309dd5a8b1f6…`).
From the archived source tree, with the original workstation environment:

```sh
D=tools/loup_f3r_data/facto_score.py
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" controls
```

**Pre-score runtime amendment (`a166bb657d3a…`).** The first 16,384
seed-43 pair on leto is excluded in full. P used system libraries instead
of the signed V48 QA toolchain; C was blocked. The archived outputs
must not be scored. The approved replacement is a fresh C/P pair from
the same pristine anchor with unchanged commands, order and budget.
Neither the comparison nor its interpretation depends on scores from
the excluded attempt.

`score TRAINING_SHA RUNTIME_SHA OUTPUT` and `verify TRAINING_SHA
RUNTIME_SHA OUTPUT` require signed `results/facto.json` and
`results/runtime.json`, the approved amendment, ordered C/P fit and
guard hashes for all six groups and a matching prepared F order. Check
the toolchain in the common [runtime verifier](../../tools/loup_f3r_screen/facto_loader.py)
before the guard and again inside at dispatch. Peak RSS is host memory,
not VRAM. Historical control replay is not a result for F.

## FACTO-S reconstruction result: lower force errors, substantially more training time

[Full paired scores, seed effects and clocks](facto_score.json)

At **16,384 FIT frames and 4,096 updates**, F reduced force RMSE and
MAE relative to M on both FIT and the internal holdout under both
recipes. All three seeds agreed. The F–M advantage was not measurably
different under P than under C at this tier. This is a fixed-update
result, **not** a fixed-time advantage.

| Panel | Recipe | F RMSE / MAE | M RMSE / MAE | F−M RMSE [95%] | F−M MAE [95%] |
|---|---|---:|---:|---:|---:|
| FIT | C | 121.27 / 88.73 | 160.60 / 114.90 | −39.32 [−40.33, −38.35] | −26.18 [−26.58, −25.75] |
| FIT | P | 135.45 / 86.47 | 173.37 / 112.58 | −37.92 [−39.35, −36.48] | −26.11 [−26.58, −25.65] |
| Holdout | C | 262.16 / 155.14 | 299.56 / 179.15 | −37.40 [−44.75, −28.51] | −24.01 [−25.88, −22.12] |
| Holdout | P | 247.95 / 145.21 | 286.98 / 168.74 | −39.02 [−46.79, −31.47] | −23.53 [−25.44, −21.60] |

Forces in meV/Å. Holdout RMSE changes by seed (42/43/44) were −37.88 /
−29.20 / −44.97 under C and −41.17 / −37.55 / −38.33 under P. Leaving
out any one formula kept both differences negative. Holdout F−B was
−109.26 / −108.11 and F−S −61.15 / −61.37 (C / P).

Within F, P reduced holdout RMSE by 14.21 [11.07, 18.18] and MAE
by 9.92 [9.05, 10.79], even though FIT RMSE rose by 14.18. The
**change in the F−M gap** was −1.62 [−6.40, 2.88] for holdout RMSE
and +0.48 [−0.69, 1.61] for MAE. These are different questions.
Holdout energy RMSE (meV/atom) was 60.66 / 31.91 for F versus
80.19 / 48.43 for M. Stress RMSE (meV/Å³) was 35.43 / 36.40 versus
35.17 / 36.45: the force gains did not imply a comparable stress gain.

**Smaller tier.** At 2,048 FIT frames, P initially had a *higher*
holdout RMSE than C for F. The sign reversed by the fixed terminal
budget. The small final FIT errors do not imply small holdout errors.

| Pass | Updates | F FIT RMSE C / P | F holdout RMSE C / P | Holdout F−M C / P |
|---|---:|---:|---:|---:|
| 32 | 512 | 189.93 / 270.48 | 489.95 / 512.19 | −113.95 / −55.89 |
| 256 | 4,096 | 3.42 / 11.26 | 456.24 / 434.15 | −160.83 / −137.44 |

**Cost and scope.** All 12 historical M pairs matched F's physical GPU
and driver. At 4,096 updates the native F clock was 5.12–5.18× M on the
A4000 and 7.34–7.50× on the two Ada workstations. Across F fits:
242.22–287.56 s native training, 253.27–325.30 s process wall,
0.65–0.94 GiB peak host RSS. These are separate historical runs, not
interleaved timings. No claim follows about equal-time accuracy, mixed
T24 transfer, production throughput or the official model.

**Verification.** Evaluator `cfbbdf654d`, signed fits `45e8188bdba4…`,
runtime `1b2d92d4b0cc…`, score `c3d5cabb4933…`. The six guard groups
and all C/P fit hashes matched the amended roster; excluded outputs
were not scored. Maximum CSV versus native force discrepancy was below
0.004993 meV/Å. CPU replay matched exactly. An independent calculation
from the CSV components and a 2,000-row matrix of formula multiplicities
recovered both primary holdout contrasts and their interaction, including
RMSE and MAE interval bounds, to within 10⁻¹⁰ meV/Å.
