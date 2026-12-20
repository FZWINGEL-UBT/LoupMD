# Did recipe P change fit or transfer on the mixed T stream?

**P left TRAIN force RMSE almost unchanged for both architectures.** MIRAP-S still had higher error than V44 on both sides for all three seeds. The DEV disadvantage narrowed from 11.80 to 10.03 meV/Å, but the interval for that change included zero. The TRAIN disadvantage changed by only +0.01 meV/Å. Neither architecture showed a resolved change in DEV−TRAIN. These findings concern RMSE, not the mean absolute errors in the [full development comparison](P_TRANSFER.md).

[Signed estimates, seeds and parity](p_gap.json) · [Reader](../../tools/loup_f3r_data/p_gap.py)

| Component RMSE (meV/Å) | DEV | TRAIN | DEV−TRAIN |
|---|---:|---:|---:|
| B, C | 202.62 | 204.80 | −2.17 |
| B, P | 205.16 | 204.75 | +0.41 |
| S, C | 214.43 | 216.89 | −2.47 |
| S, P | 215.18 | 216.86 | −1.68 |
| B: P−C | +2.53 [−0.53, 6.32] | −0.05 [−1.42, 1.28] | +2.58 [−0.81, 6.62] |
| S: P−C | +0.76 [−0.58, 2.09] | −0.04 [−1.33, 1.28] | +0.79 [−1.09, 2.65] |
| S−B under C | +11.80 [9.93, 13.71] | +12.10 [10.05, 14.20] | −0.29 [−2.90, 2.25] |
| S−B under P | +10.03 [5.80, 13.20] | +12.11 [9.97, 14.23] | −2.08 [−6.56, 1.79] |
| Change in S−B | −1.78 [−5.24, 0.95] | +0.01 [−1.38, 1.40] | −1.79 [−5.52, 1.36] |

All 144 native epoch orders matched. TRAIN exposure was 14,582 / 14,604 / 14,606 matched presentations per architecture by seed, with none unseen. Maximum absolute DEV discrepancy was below 7.63 × 10⁻⁶ eV/Å. Independent scalar sums reproduced all four P estimates within 10⁻⁸ meV/Å. Seed 44 uses the admitted S fit from initialization, not the interrupted attempt (disposition SHA-256 `be779489aef8dbd795ffbed444b1cce3e36931cc6afdd06fe4bd8b90065504d5`).

For replay under the [historical conditions](MT_GAP.md#replay-provenance), use `p_gap.py controls`, `predict --training TRAINING` and `score --training TRAINING --predictions PREDICTIONS --development DEVELOPMENT`. Use the digests from the signed estimates and the original signed `rotate_draw.csv` in the P training root. Only prediction requires a new guarded sm89 release.

## Fixed comparison

Use the [same 2,046 development–TRAIN pairs](MT_GAP.md), 27,721 sites per side, without reselection. For each of V44 (B) and MIRAP-S (S), measure the change P−C in force-component RMSE on each side and in DEV−TRAIN. Also report S−B under each objective and the change in that difference. Negative P−C means lower error on a given side. A negative change in the gap alone need not mean improvement: TRAIN could instead have worsened. These previously used OMat24 examples have unchanged parents. They do not measure performance on added siblings or on a new test set.

Use [the P objective](S29_BRIDGE.md) only, at 98,304 updates (T24 terminal EMA), seeds 42–44. Before scoring, match every native draw and corresponding initial checkpoint to [the signed historical controls](mt_gap.json). Each matched TRAIN frame must retain the same seven or eight presentations; no extra inference on historical controls. Reproduce the signed C estimates and intervals from archived residuals. Use only six new terminal predictions and verify all overlapping DEV sites against independently signed long120 predictions. No additional checkpoint selection, fitting or labels.

Pool squared force-component residuals over sites and seeds before taking the square root. Retain all seeds, arms, sites and sides within each of 2,046 matched groups in the [same 10,000 paired bootstrap resamples](ROTATE_GAP.md). Report meV/Å, 2.5–97.5 percentiles and per-seed effects. Uncertainty conditions on three fits. The [first-step bridge](S29_BRIDGE.md) does not establish full trajectory equivalence between engine versions, and P changes multiple loss terms at once. This is a diagnostic of the mixed stream, not the [nested experiment](CEILING_RUN.md), a causal decomposition or a promotion gate.
