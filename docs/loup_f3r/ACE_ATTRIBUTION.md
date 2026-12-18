# V44 terminal ACE attribution: frozen secondary diagnostic

Predeclared before terminal training or DEV outcomes. This cannot select a model, change the [rotation decisions](ROTATE.md), or qualify a trajectory. A mute measures dependence of the fitted function on a path, **not** what retraining without the path would have achieved. Paths interact; their effects need not add.

## Population and interventions

* Every terminal **BF and BT** EMA, seeds 42, 43 and 44, from the signed E24 study. Repeat separately for all six H72 terminals **only** if V44 is the selected diagnostic backbone and that study and DEV evaluation are signed. No intermediate epochs, best seeds, clock substitutions, V42-as-muted proxy or alternative splits.
* Use only Training's pinned MatPES and OMat24 long120 DEV panels and signed intact predictions. Score the frozen full general, rare and low masks (including all low, not validation-low alone). Do not open locked panels. Use the same native `loup_f_forces` executable family and identical head, geometry and reference order. No new MD implementation, optimizer or E0 refit.
* Check intact replay against the signed baseline before accepting interventions. Record file equality, RMS and peak component difference on each **complete** head. Require finite values and RMS ≤ 1e-6 eV/Å and maximum ≤ 2e-5 eV/Å. A mismatch fails the comparison, not a reason to replace the baseline. Retain the intact noise measurement on each reported mask.
* Intervene only on the last 128 × 80 doubles of the EMA. **all** sets the entire shared mixer to zero. **quartic** jointly zeros rows 8r+6 and 8r+7 for every r in 0…15. No other bytes may change: retain the live weights, EMA chemistry, V42 exchange, normalization and metadata. In both cases run ordinary native V44 inference, without renormalizing features. Record the signed model digest, edited digest, changed entry count and muted weight norm. Reject nonfinite or already empty target families.

## Estimands

For each horizon, BF/BT, intervention and mask, report each seed and a pooled estimate in meV/Å. The primary activity measure is RMS of the componentwise change in predicted force. Resolve it above replay noise only if it exceeds both ten times the intact replay RMS and 1e-5 meV/Å. Otherwise mark unresolved, not dead. Loss changes are **muted minus signed intact** force RMSE and MAE; positive means the fitted path helped on this panel. Pool squared or absolute errors over seeds and components before reducing, never average forces. Report MSE change in (meV/Å)² as well.

Use the existing paired estimator: 2,000 paired reduced-formula bootstrap draws, 2.5/97.5 percentiles for RMSE and MAE changes, preserving seed pairs and site weights, with leave-one-formula-out RMSE range. Intervals describe sensitivity to the sampled DEV formulas conditional on these fits, not uncertainty over retraining. Keep F and T, E24 and H72 separate. No significance filter or cherry-picking.

## E24 terminal result

[Per-seed and pooled receipt](ace_attribution_e24.json) · [Native inference driver](../../tools/loup_f3r_data/ace_attribution.py) · Predeclaration `867c1af889`, driver `948ae90f60`. SHA-256 after independent CPU replay of the scoring:
`120f0fa3c4d289c2806f1a0cb5535af8836b6682a5f64879a31e8378845885cf`.

**The trained models use the quartics.** Removing just those two families changed forces and increased RMSE for all six models on all three masks. The largest pooled quartic loss increases were on low: +26.68 for BF and +37.78 for BT. Muting the full mixer hurt substantially more. All 36 seed × mask × intervention perturbations cleared the activity floor; all 36 RMSE changes were positive. These are dependencies within each trained model, not an estimate of the advantage over training V42.

All 12 full-head intact replays passed the roundoff check on Training's trillian A4000; **none** were byte-identical. Maximum RMS `4.860e-7`, peak `1.526e-5` eV/Å. All changes below use the original signed predictions, not the replays. Force units are meV/Å, MSE units (meV/Å)². Brackets give paired formula intervals, not a seed confidence interval. The receipt includes leave-one-formula-out ranges, mask-specific noise and unrounded `per_seed` rows in order 42, 43, 44, each `[ΔRMSE, ΔMAE, RMS force change]`.

| Arm | Full mask | Mute | RMS force change | ΔRMSE [95%] | ΔMAE [95%] | ΔMSE |
|---|---|---|---:|---:|---:|---:|
| BF | general | all | 213.687 | 92.040 [85.024, 99.403] | 56.221 [54.058, 58.466] | 45898.341 |
| BF | general | quartic | 38.898 | 3.657 [2.800, 4.627] | 1.634 [1.348, 1.954] | 1500.411 |
| BF | rare | all | 327.651 | 120.754 [103.371, 137.257] | 86.352 [78.540, 93.899] | 96125.458 |
| BF | rare | quartic | 66.665 | 6.289 [3.525, 9.676] | 3.306 [2.124, 4.694] | 4286.212 |
| BF | low | all | 278.460 | 169.165 [139.704, 199.500] | 77.544 [66.679, 89.190] | 76751.742 |
| BF | low | quartic | 89.263 | 26.675 [18.204, 36.010] | 10.201 [7.270, 13.400] | 8301.830 |
| BT | general | all | 208.959 | 89.526 [82.757, 96.604] | 55.340 [53.200, 57.530] | 44273.179 |
| BT | general | quartic | 36.835 | 3.298 [2.530, 4.152] | 1.542 [1.260, 1.846] | 1346.554 |
| BT | rare | all | 311.020 | 113.437 [97.443, 129.487] | 82.011 [74.776, 89.096] | 88927.638 |
| BT | rare | quartic | 60.510 | 4.370 [2.290, 6.566] | 2.654 [1.639, 3.790] | 2949.298 |
| BT | low | all | 286.249 | 178.523 [145.009, 217.085] | 78.396 [66.943, 90.336] | 81430.944 |
| BT | low | quartic | 105.518 | 37.782 [25.232, 51.070] | 12.605 [9.545, 15.922] | 11916.265 |

## H72 terminal result

[Per-seed and pooled receipt](ace_attribution_e72.json) · CPU-verified SHA-256 `1ca570f83a173823d2c56741967c4b30dc35f9a9c1754bb2e6e063911fbf2349`. These are six independently trained 72-epoch terminal EMAs, not continuations of the E24 fits.

All 36 seed × mask × intervention changes cleared the activity floor and increased force RMSE. The paired intervals for all pooled RMSE and MAE changes are above zero. Quartic removal again hurt most on low: +34.55 BF and +42.74 BT meV/Å. Quartic-only force perturbations were larger than at E24 on each matched arm and mask. That describes the fitted models, not the effect of allocating more training time in isolation.

All 12 full-head intact replays passed on the signed trillian GPU, none byte-identically. Worst RMS `6.305e-7`, worst peak `1.0074e-5` eV/Å. Same units, masks, pooling and signed prediction baseline as E24.

| Arm | Full mask | Mute | RMS force change | ΔRMSE [95%] | ΔMAE [95%] | ΔMSE | Resolved seeds |
|---|---|---|---:|---:|---:|---:|---:|
| BF | general | all | 229.346 | 104.418 [95.501, 114.194] | 61.723 [59.209, 64.339] | 52408.898 | 3/3 |
| BF | general | quartic | 51.291 | 6.649 [4.770, 9.076] | 2.521 [2.112, 3.005] | 2687.147 | 3/3 |
| BF | rare | all | 356.723 | 139.756 [121.944, 157.335] | 99.623 [91.354, 107.694] | 113247.450 | 3/3 |
| BF | rare | quartic | 87.052 | 9.384 [5.416, 14.044] | 5.001 [3.359, 6.821] | 6380.352 | 3/3 |
| BF | low | all | 311.013 | 200.564 [160.210, 253.276] | 89.102 [76.208, 103.871] | 94452.288 | 3/3 |
| BF | low | quartic | 103.817 | 34.546 [24.433, 45.578] | 15.009 [11.564, 19.015] | 10533.569 | 3/3 |
| BT | general | all | 224.986 | 102.606 [94.916, 111.200] | 62.286 [59.866, 64.743] | 51226.429 | 3/3 |
| BT | general | quartic | 49.803 | 6.312 [4.626, 8.166] | 2.434 [2.015, 2.874] | 2543.439 | 3/3 |
| BT | rare | all | 351.387 | 143.139 [124.285, 163.338] | 100.454 [91.933, 109.150] | 114675.692 | 3/3 |
| BT | rare | quartic | 82.821 | 6.800 [3.379, 10.588] | 3.956 [2.483, 5.634] | 4520.929 | 3/3 |
| BT | low | all | 315.518 | 202.797 [167.142, 244.946] | 93.437 [79.911, 108.411] | 97649.298 | 3/3 |
| BT | low | quartic | 120.477 | 42.742 [29.943, 57.206] | 16.430 [12.525, 20.862] | 13739.789 | 3/3 |

For H72 replay use the commands below with directory `e72`, guard scratch `e72-gate`, `--epochs 72`, `--training d8ccabe99587733bafa4ed5e77a774c88839d50b279fb3845209499d2b90753b`, `--development 58d7e33ec53bff34340388563e600bebafa57e27f56810eea60c167030df7f24`.

### Replay

Private E24 directory: `/mnt/homes/zwingel/loup-f3r-check/ace-attribution-867c1af/e24`. The receipt pins the TRAIN and DEV reports, models, native release and executable, panels, original predictions, adjusted checkpoint digests, CSVs and driver. Training's `loup-f3r-mature/rotate-eval.sha256` manifest digest is `74af7b60eb7c53901d0f7231d298068582ef7830dd3a7e9d0a45ba928f511f6b`. Each replay uses a fresh private directory and scratch under the workstation home. Run `predict` only after a direct device handoff and explicit clearance on the signed device. `score` and `verify` are CPU-only. The latter rebuilds the two interventions per model and repeats the paired analysis from saved force CSVs; it does not launch CUDA.

```bash
C=/mnt/homes/zwingel
T=$C/loup-f3r-mature/rotate-eval
PY=$C/loup-f2-refs/.venv/bin/python
export PYTHONPATH=$T/tools/loup_f3r_data:$T/tools/loup_f3r_screen
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
(cd "$T" && sha256sum --quiet -c ../rotate-eval.sha256) || exit 1
set -- "$C" "$PWD/e24" --epochs 24 \
    --training 02a1b04972cdffcd209fea6d06418ed5a5f9a63f4d1bd5acccc3150d404900b5 \
    --development 6166d369a4e7256813ad55fedab4982688f4d82dd81e3adc709b09f52d455460
source "$C/loup-f-experts/exp1/guard_idle.sh"
loupf_scale_setup "$PWD/e24-gate"
guard_idle_once || exit 75
python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" "$PY" -B ace_attribution.py predict "$@" || exit 1
CUDA_VISIBLE_DEVICES='' "$PY" -B ace_attribution.py score "$@" || exit 1
CUDA_VISIBLE_DEVICES='' "$PY" -B ace_attribution.py verify "$@"
```
