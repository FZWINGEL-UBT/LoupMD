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
