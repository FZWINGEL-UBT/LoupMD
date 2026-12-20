# Full T24: does MIRAP-M close the fitting gap?

**Yes, on these matched examples.** MIRAP-M more than recovered the MIRAP-S deficit. It beat both S and V44 on both TRAIN and DEV in each seed. The improvement over S was about 2.4 meV/Å larger on TRAIN than on DEV; the lower end of that interval was just above zero. The analogous difference versus V44 was unresolved. These comparisons show stronger fitting and transfer together, not a pure effect of parameter count.

[Signed estimates, seeds and parity](medium_gap.json) · [Historical controls](mt_gap.json)

| Component RMSE (meV/Å) | DEV | TRAIN | DEV−TRAIN |
|---|---:|---:|---:|
| V44 (B) | 202.62 | 204.80 | −2.17 |
| MIRAP-S (S) | 214.43 | 216.89 | −2.47 |
| MIRAP-M (M) | 194.03 | 194.08 | −0.05 |
| M−S | −20.39 [−21.90, −18.89] | −22.81 [−24.68, −21.01] | +2.42 [+0.024, +4.79] |
| M−B | −8.59 [−10.44, −6.65] | −10.72 [−12.41, −9.05] | +2.13 [−0.30, +4.61] |

All 72 native epoch orders and graph counts matched S. The maximum absolute discrepancy from independent long120 DEV predictions was below 7.63 × 10⁻⁶ eV/Å; the largest RMS discrepancy was below 1.80 × 10⁻⁷ eV/Å. Independent scalar sums across 83,163 site–fit observations per side reproduced both M estimates within 10⁻⁸ meV/Å.

## Fixed diagnostic

Use the historical [2,046 development–TRAIN pairs](MT_GAP.md) and their unchanged [OMat24](https://arxiv.org/abs/2410.12771) labels, 27,721 sites on each side. Compare MIRAP-M (M) to MIRAP-S (S) first and V44 (B) second. All use C, the mixed two-head T stream, seeds 42–44 and terminal EMA at 98,304 updates (25,165,824 presentations per fit). No alternative objective, intermediate inference, longer run, reselection of pairs or new labels. This paired diagnostic is distinct from the [smaller nested probe](MEDIUM_RUN.md) and uses none of its learned weights.

Require the same initial V42 file, species, E0, every ordered native draw and graph work as S; the MIRAP-specific weights and frozen statistics differ. Each matched TRAIN example must keep seven or eight presentations, 14,582 / 14,604 / 14,606 total by seed. Reuse the archived B and S residuals; verify their paired estimates and intervals unchanged. After authorization and a complete signed training release, evaluate exactly three new checkpoints. Require independent DEV parity for all shared sites with identical reference components, identities and order, maximum absolute discrepancy below 10⁻⁴ and RMS below 10⁻⁶ eV/Å.

Report M−S and M−B for DEV, TRAIN and DEV−TRAIN force-component RMSE (meV/Å). Pool squared scalar residuals over sites and fits before the square root, not ensemble predictions. Keep both sides, every architecture and all seeds together within each matched group for [the same 10,000 paired bootstrap resamples](ROTATE_GAP.md). Give percentile intervals (2.5% and 97.5%) and per-seed estimates. Negative changes on a side favor M. A gap change alone cannot distinguish better transfer from worse fitting. Intervals condition on three fits, selected historical pairs and previously seen development masks. The [MIRAP](https://arxiv.org/abs/2612.16718) variants differ in both capacity and representation, use different native releases and are not matched for computational cost. This is not a locked test or promotion gate.

## Reproduction

Use [medium_gap.py](../../tools/loup_f3r_data/medium_gap.py) in a private `loup-f3r-medium-gap-v1` sibling of the historical roots under the [same replay conditions](MT_GAP.md#replay-provenance). `controls` is CPU-only. Use `predict --training TRAINING` only after a separate release on an idle, guarded sm89. Then run `score --training TRAINING --predictions PREDICTIONS --development DEVELOPMENT` on CPU. The three arguments are the SHA-256 digests of `results/medium_e24.json`, `predictions24/predictions.json` and `medium_development_e24.json`. For byte-exact historical MT, MT72 and P prediction scripts use revision `cb645849d6` (`rotate_gap.predict.py` SHA-256 `d8e86c1cb103e3628eee4d9c246c5adc962663b6c09dbb3bf7949fe457fced71`).
