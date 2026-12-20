# Paired TRAIN-only size and recipe diagnostics

This preregistration uses nested OMat24 TRAIN subsets and one fixed 2,048-frame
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
