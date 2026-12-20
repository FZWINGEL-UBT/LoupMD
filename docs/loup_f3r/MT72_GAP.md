# Does longer exposure change the MIRAP-S fit deficit?

**Both models improved on both sides. MIRAP-S did not measurably catch up.** Its error remained higher than V44's for each seed on the matched TRAIN configurations and the matched development configurations. The improvement on TRAIN was similar for the two architectures, not a compensating burst of late fitting by MIRAP-S.

[Signed estimates, intervals and parity](mt72_gap.json) · [Paired scoring](../../tools/loup_f3r_data/mt72_gap.py)

| Component force RMSE (meV/Å) | DEV | TRAIN | DEV−TRAIN |
|---|---:|---:|---:|
| BT24 | 202.62 | 204.80 | −2.17 |
| BT72 | 198.44 | 199.37 | −0.93 |
| MT24 | 214.43 | 216.89 | −2.47 |
| MT72 | 209.67 | 211.72 | −2.05 |
| BT72−BT24 | −4.18 [−5.13, −3.17] | −5.42 [−6.28, −4.57] | +1.25 [−0.04, 2.54] |
| MT72−MT24 | −4.76 [−5.60, −3.91] | −5.18 [−5.98, −4.39] | +0.42 [−0.73, 1.56] |
| MT72−BT72 | +11.22 [8.99, 13.35] | +12.34 [10.36, 14.38] | −1.12 [−3.93, 1.64] |
| Change in MT−BT | −0.58 [−1.81, 0.64] | +0.25 [−0.78, 1.27] | −0.83 [−2.38, 0.73] |

All 216 new epoch orders matched. The paired TRAIN frames had 21 or 24 visits each, totaling 43,746 / 43,812 / 43,818 by seed. The largest force-component difference from the signed development archive was below 5.73 × 10⁻⁶ eV/Å. Independent scalar sums reproduced both MT72 estimates to within 10⁻⁸ meV/Å.

## Fixed analysis

Use the [same 2,046 fixed OMat24 development–TRAIN pairs](MT_GAP.md), 27,721 sites on each side and three paired seeds. Reuse MT24 raw predictions and [BT24 and BT72 frame errors](ROTATE_GAP.md) under their signed hashes. Score only the three new MT72 terminal EMA checkpoints. Match independent signed long120 predictions on every shared development site before comparison. No rotating-sibling supplement, clock selection, extra fitting or new labels.

Report H72 minus E24 for each architecture, and **(MT72−MT24)−(BT72−BT24)** for DEV, TRAIN and DEV−TRAIN. A negative change in a side's RMSE contrast means the MIRAP-S deficit shrank on that side. Keep all sites, origins, arms and seeds paired in the 10,000 DEV-formula bootstrap draws from the E24 analysis; percentile 95% intervals condition on the three fits. Reproduce earlier terminal values, changes and intervals from the archived records first.

Require every matched TRAIN row to receive exactly three times its earlier presentations in the signed 72-epoch T order. These are separately annealed fits, not 48 more epochs appended to the E24 checkpoint. Comparing two horizons does not establish a plateau, isolate the learning-rate schedule or measure a data floor.
