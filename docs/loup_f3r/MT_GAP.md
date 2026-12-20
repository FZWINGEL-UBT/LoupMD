# MIRAP-S: matched TRAIN and development errors

**MIRAP-S lost about as much on seen TRAIN configurations as on development.** Every seed had higher force error on both sides than either control. The paired intervals show a clear loss on each side, but neither resolves a change in the DEV−TRAIN gap. The disadvantage is already present in the fit to these visited examples; it is not confined to transfer. This does not distinguish an architectural limit from the effect of this recipe or optimization budget on MIRAP-S.

[Signed estimates, prediction hashes and parity checks](mt_gap.json) · [MIRAP-S reference](https://arxiv.org/abs/2612.16718)

| Equal updates, force RMSE (meV/Å) | DEV | TRAIN | DEV−TRAIN |
|---|---:|---:|---:|
| RT | 206.16 | 207.89 | −1.73 |
| BT | 202.62 | 204.80 | −2.17 |
| MT | 214.43 | 216.89 | −2.47 |
| MT−BT | +11.80 [9.93, 13.71] | +12.10 [10.05, 14.20] | −0.29 [−2.90, 2.25] |
| MT−RT | +8.27 [6.39, 10.08] | +9.01 [6.99, 11.07] | −0.74 [−3.25, 1.75] |

All 72 MT epoch orders matched the signed T proof. Each fit used 98,304 updates; each matched TRAIN configuration appeared seven or eight times, for 14,582 / 14,604 / 14,606 exact visits by seed. The seed 44 fit moved to another device of the same model and driver before training. This comparison makes no timing claim. Maximum absolute force-component discrepancy against signed long120 predictions on the matched DEV sites was below 5.73 × 10⁻⁶ eV/Å. Independent scalar sums reproduced both MT RMSE values to within 10⁻⁸ meV/Å.

## Fixed comparison

Use only terminal EMA, the exact E24 T stream and seeds 42/43/44. Compare MT (V46) against BT (V44) and RT (V42). Reuse [the signed historical rotation probe](ROTATE_GAP.md) without rematching. CT has a [development comparison](CT.md) but no corresponding signed paired TRAIN residuals; do not score additional fits. The primary architecture screen remains separate. These probes are not used to select a model or checkpoint.

The fixed [OMat24](https://arxiv.org/abs/2410.12771) sample has 2,046 development–TRAIN pairs, 27,721 sites per side. All TRAIN rows were visited in every T fit; none of their parents gained a new configuration. These unchanged-parent observations do not test direct learning on rotating siblings. Use the private signed RT and BT sums of squared errors, with no repeat inference. Reproduce the signed E24 control scores and intervals before comparison. Require the exact ordered frame, parent, UID, low and slot hashes at every epoch, matching structure/site counts and updates; architectural changes to the graphs are not changes to the sampler. Check V46 predictions on each matched development site against independently signed terminal long120 output before interpreting the result.

Pool squared scalar residuals across the three fits, then take the square root. Report MT−BT and MT−RT differences in DEV RMSE, TRAIN RMSE and DEV−TRAIN gap, in meV/Å. Preserve all sites, seeds and arms together in 10,000 paired DEV-formula bootstrap replicates, in the same order and with the same seed as [E24](ROTATE_GAP.md). Use 2.5% and 97.5% percentiles. Intervals condition on three fits, not a population of training seeds. A change in the gap is not by itself evidence that more optimization would help; architectures can differ in both fit and transfer at equal updates.

## Replay provenance

For historical script hashes use revision `ef47f5479b`, `tools/loup_f3r_data/rotate_gap.predict.py` and `rotate_gap.score.py` (SHA-256 `390221f236a9bc7c9b99b4f00cd32e1ca55afd185575606c14be61fff254bd39` and `4dac4f9a329d13534636917bd4000f26e7c7a6ee35f8d2b6002327c7562e4ea9`). MT uses the same paired estimator with explicit three-arm contrasts, a single matched panel and the V46 core marker. No historical receipt or raw probe changes.

Under the [rotation replay conditions](ROTATE_GAP.md#reproduction), run [mt_gap.py](../../tools/loup_f3r_data/mt_gap.py) `controls` on CPU, then only upon explicit release `predict --training TRAINING` on an idle guarded sm89. After independent sign-off, run `score --training TRAINING --predictions PREDICTIONS --development DEVELOPMENT` on CPU. Capitalized arguments denote the SHA-256 values of `mt_e24.json`, `predictions24/predictions.json` and `mt_development_e24.json` respectively. The controls stage checks all twelve prior E24 terminal signatures and native orders and reproduces all paired point estimates, seed effects and intervals, including a reduced-arm contrast.
