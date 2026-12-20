# Can a fixed element reference remove part of V44's energy error?

This is a separate **post-fit diagnostic**. It does not change the [fitting
comparison](CEILING_RUN.md), [official metrics or transfer rule](CEILING_SCORE.md),
training, checkpoint bytes or model selection. No external, DEV or test data.
The 2,048-frame internal monitor comes entirely from OMat24 TRAIN; it supplies
neither a fit statistic nor a choice of correction.

## Fixed comparison

Use **all six** terminal V44 EMAs: recipes C and P, seeds 42/43/44, the
16,384-frame fit only, epoch 32 (4,096 updates). Keep the original errors.
Report both alternatives below for both recipes, on the full fit and the same
untouched internal monitor, even if a correction hurts. Never choose a recipe,
seed, iteration or checkpoint by these results. The smaller nested fits and
other architectures are not inputs.

The existing force export for each of those two splits adds
`--energy-residuals NEW.csv` to `loup_f_forces CHECKPOINT omat24 PANEL.xyz`.
The new file has zero-based `frame,atoms,residual_eV_atom`. The signed value is
**model minus reference**, divided once by atom count, in eV/atom. The native
analytic core and E0 are subtracted once on the reference side, exactly as
in the trainer. The same forward pass supplies the scalar and forces. Without
the option no energy output or extra device transfer is requested.

Require the signed release, run, model and sidecar provenance, exact frame and
atom order, finite values, and all 12 uncorrected sidecar RMSEs within **0.01
meV/atom** of the corresponding native terminal fit/monitor values (two decimal
places plus FP32 repeat tolerance). A mismatch invalidates the diagnostic;
never widen tolerance or discard a seed. Keep all raw rows private.

## Estimators and interpretation

For each frame let `X[s,z] = count(s,z) / atoms(s)` and `r[s]` be the native
residual above. Use the signed reduced formulas and site counts, with one
unweighted observation per fit frame, not per atom. Fit each model separately,
with **no intercept**, no cross-head sharing and no global routing. Require
full column rank on the fit composition matrix. Fit all six before scoring
any monitor errors.

* **LS:** minimize `sum((r - X δ)^2)` on FIT in double precision.
* **IRLS:** start at LS and take exactly 30 weighted least-squares steps for
  the absolute-error objective. The fixed weight is
  `1 / max(abs(r - X δ), 1e-8 eV/atom)`. The floor is our numerical convention.

The additive atomic energy shift would be **−δ**, so the diagnostic per-atom
residual is `r - X δ`. Convert to meV/atom only for reporting. Reconcile this
with the corresponding total-energy shift before scoring. Report per-seed and
pooled MAE and RMSE (pool errors, not predictions). For paired monitor changes,
resample the sorted reduced formulas jointly across seeds and both recipes
2,000 times with seed 20261217, recomputing each metric; show central 95%
intervals conditional on the fitted models and shifts. A fit reduction alone
is not evidence of transfer.

This is the terminal-residual part of [Wu et al., Supplement S1H and Eq. 3](https://arxiv.org/pdf/2612.16718),
not their initialization or per-epoch updates. They report a 1.1–1.5 meV/atom
OMat24 validation MAE reduction on their own monitored subset. That is not an
estimate for Loup-F. The fixed sum of per-atom constants has zero coordinate
and strain derivatives: forces, stress, and differences at fixed composition
cannot change. Absolute energies across stoichiometries can change; a balanced
reaction cancels the shift if the same references are applied throughout.

## Result: a small MAE gain for C only
The robust reference shift lowered C's internal monitor MAE by **1.11
meV/atom** in aggregate, with all three seeds improving. It did not resolve
a monitor RMSE change. For P, LS **increased** monitor MAE in every seed;
IRLS showed no clear improvement on either metric. These results do not
support adding a general reference correction to P. The much larger raw
C–P energy gap persists after both shifts.

All values are meV/atom. Changes are shifted minus unshifted, with paired
95% intervals on the monitor. The raw rows here use unrounded sidecars.

| Recipe | Shift | FIT MAE / RMSE | Monitor MAE / RMSE | Monitor Δ MAE | Monitor Δ RMSE |
|---|---|---:|---:|---:|---:|
| C | None | 67.719 / 116.148 | 71.844 / 107.364 | — | — |
| C | LS | 67.779 / 116.120 | 71.833 / 107.349 | −0.010 [−0.077, 0.054] | −0.015 [−0.102, 0.070] |
| C | IRLS | 66.646 / 117.581 | 70.733 / 107.232 | −1.110 [−1.700, −0.503] | −0.132 [−1.361, 1.026] |
| P | None | 12.834 / 46.335 | 35.990 / 62.505 | — | — |
| P | LS | 14.349 / 45.627 | 36.476 / 62.496 | +0.486 [0.219, 0.757] | −0.008 [−0.647, 0.700] |
| P | IRLS | 12.809 / 46.322 | 36.001 / 62.497 | +0.011 [−0.006, 0.026] | −0.008 [−0.023, 0.008] |

[Aggregate receipt and per-seed errors](ceiling_e0.json), SHA-256
`4560184faa95893d2daba8893f44c1feba06fe9ce0fa7acca460174afdd82982`.
The FIT design had rank 77/77 and condition number 5.76. All 12 baseline
RMSEs reconciled to native logs within 0.00434 meV/atom. Recounting elements
from the signed XYZ files reproduced both additive-shift digests and every
monitor metric by seed. An independent normal-equation solve at each of
the 180 frozen IRLS steps agreed to within 1.3e−13 eV for identical weights.
Letting the alternate solver recompute its own weights over all 30 steps
changed individual monitor metrics by up to 0.00086 meV/atom; the estimates
are finite-step approximations, not exact L1 minima.

Predeclaration `5dfcd7144b`, analyzer `5c0518d8dc`, native exporter
`1c10e9fae6`, signed 72-fit release SHA-256
`28bf079bf885ae65c3406c08559cec3a13e81136e31ba04b6d9648cac718b760`.

## What might transfer beyond reference energies?

A different, conservative candidate is to retain V44's local low-degree
Gram/Gaunt channels and projected higher products and add a zero-initialized
**center-element linear skip** from its 80-component local site input to the
atomic energy, alongside the existing nonlinear path. It would reuse the
existing neighbor pass, with no global composition gate. Wu et al. [§III A–B,
Fig. 2a](https://arxiv.org/pdf/2612.16718) found channel Gram matrices useful,
but little test-error change from their linear term alone. V44 [already mixes
projected products into those site inputs](../../tools/loup_f_gate1/README.md#learned-angular-density-products-before-site-communication-experimental-loupfv44);
do not count them as a new feature. Unlike a constant reference, a linear
**feature** path changes derivatives and needs a separate matched fit, exact
force/stress adjoints, and MD checks. The present diagnostic cannot validate it.

## Private CPU replay

Use the signed workstation home `/mnt/homes/zwingel`, no GPU, a fresh private
directory directly inside it, and the approved NumPy environment. From
`tools/loup_f3r_data` in the matching checkout, with `PY` an absolute path
to that Python and `RELEASE` the independently received SHA-256 of
`loup-f3r-ceiling-run-v1/results/ceiling.json`:

```sh
umask 077
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tools=$PWD
work=$(mktemp -d /mnt/homes/zwingel/ceiling-e0.XXXXXXXX) || exit 1
cd "$work" || exit 1
export TMPDIR=$PWD
"$PY" -B "$tools/ceiling_e0.test.py" &&
"$PY" -B "$tools/ceiling_e0.py" "$RELEASE"
```

The [analyzer](../../tools/loup_f3r_data/ceiling_e0.py) pins
`loup-f3r-ceiling-v1/manifest.json` to
`88a4bb1b03d12efa28d1326b0972849a87eb377adc9890ad3b1d6fcc405f9b84`.
It reads the data ledgers and signed terminal runs in place. Its exclusive
output `ceiling_e0.json` contains aggregate scores, per-seed RMSE reconciliation
and provenance, not model parameters, fitted offsets or per-frame residuals.
The coefficient digest uses little-endian FP64 additive shifts in alphabetical
element order, then C/P and seed order. Preserve the same numerical environment
for bit-level reproduction. No partial campaign is scored.
