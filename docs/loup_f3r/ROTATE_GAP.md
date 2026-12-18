# What changes when the sampled parent stays the same but its configuration rotates?

**At E24, rotation improves error on added configurations at a cost on some old configurations.** This is visible only in the rotating TRAIN families. The 2,046 historical TRAIN controls have no additions and see exactly the same visits in F and T. On that probe the richer backbone improves DEV and TRAIN together, with no clear change in their gap.

## E24 results

[Scores, exposure bands and per-seed estimates](rotate_gap.score24.json) · [Prediction hashes](rotate_gap.predictions24.json) · [Parity checks](rotate_gap.errors24.json)

All figures are component force RMSE or changes in meV/Å. Intervals are paired 95% bootstrap intervals conditional on the three fits. The full and common matched populations coincide. The architecture comparison **BT−RT** gives −3.53 [−4.61, −2.53] on DEV, −3.09 [−3.87, −2.33] on TRAIN and −0.45 [−1.74, +0.83] on their gap. The architecture-by-rotation interaction on DEV is −0.17 [−1.07, +0.72].

| Matched endpoint | RF | RT | BF | BT | RT−RF | BT−BF |
|---|---:|---:|---:|---:|---:|---:|
| DEV | 206.80 | 206.16 | 203.44 | 202.62 | −0.64 [−1.25, −0.05] | −0.82 [−1.53, −0.10] |
| Old TRAIN | 208.39 | 207.89 | 205.37 | 204.80 | −0.50 [−1.06, +0.06] | −0.58 [−1.19, +0.05] |
| DEV−TRAIN | −1.59 | −1.73 | −1.93 | −2.17 | −0.14 [−0.99, +0.69] | −0.24 [−1.15, +0.66] |

The separate **TRAIN-only** panel compares each configuration with itself. Rotation lowers added-row error in every stratum on both backbones. For old rows the increase is clear for +1 on both backbones and +3 on R. The large +1 baseline errors make comparisons of absolute changes **between** strata particularly hard to interpret. These are different parent populations, not randomized dose levels.

| Additions | Row | RF | RT | BF | BT | RT−RF | BT−BF |
|---|---|---:|---:|---:|---:|---:|---:|
| +1 | Old | 451.96 | 455.60 | 444.23 | 449.08 | +3.64 [+1.86, +5.49] | +4.84 [+2.99, +6.77] |
| +1 | Added | 422.30 | 412.82 | 418.48 | 408.18 | −9.48 [−11.98, −7.18] | −10.30 [−16.21, −5.49] |
| +2 | Old | 209.80 | 210.76 | 207.02 | 207.57 | +0.96 [−0.48, +2.41] | +0.55 [−0.75, +1.85] |
| +2 | Added | 214.44 | 212.19 | 211.53 | 209.36 | −2.25 [−3.13, −1.39] | −2.17 [−3.23, −1.11] |
| +3 | Old | 227.91 | 229.99 | 223.16 | 224.65 | +2.07 [+0.77, +3.58] | +1.49 [−0.68, +3.27] |
| +3 | Added | 207.08 | 204.85 | 203.34 | 201.68 | −2.22 [−3.68, −1.16] | −1.67 [−2.60, −0.80] |

The 12 terminal fits matched all 288 signed draw and parent hashes. Against the signed long120 predictions on the same 27,721 matched DEV sites per fit, maximum absolute component difference was 1.15 × 10⁻⁵ eV/Å or less. All raw component sums were independently cross-checked with decimal-point parsing. The probes did not enter the primary decision.

## H72 exposure check: V44 only

[H72 paired estimates](rotate_gap.score72.json) · [Prediction hashes](rotate_gap.predictions72.json) · [Parity checks](rotate_gap.errors72.json)

**Equal visits do not give equal errors.** On each sampled +2 parent, BT72 presents each of its three configurations as often as BF24 presents the original one. Yet BT72 lowers error on that same original row by **4.12 [2.29, 6.05] meV/Å** relative to BF24. On the two additions, which BF24 never presents, the reduction is 7.51 [6.04, 9.09]. The latter is not an exposure-matched comparison. BT72 also has three times as many updates, a different learning-rate history and more companion examples. Visits alone do not explain the error, and this result cannot separate those mechanisms.

On the unchanged matched probe, BF72 reaches DEV / TRAIN 198.87 / 200.39, BT72 198.44 / 199.37. Both improve on E24. The smaller DEV difference between samplers at H72 is unresolved.

| Contrast | ΔDEV | ΔTRAIN | Δgap |
|---|---:|---:|---:|
| BF72−BF24 | −4.57 [−5.50, −3.65] | −4.99 [−5.79, −4.20] | +0.41 [−0.83, +1.64] |
| BT72−BT24 | −4.18 [−5.13, −3.17] | −5.42 [−6.28, −4.57] | +1.25 [−0.04, +2.54] |
| BT72−BF72 | −0.42 [−1.10, +0.26] | −1.02 [−1.73, −0.31] | +0.59 [−0.37, +1.57] |

At the **same H72 budget** the supplementary TRAIN tradeoff persists in every stratum. Rotation fits the added configurations better but the old rows less closely.

| Additions | Row | BF72 | BT72 | BT72−BF72 |
|---|---|---:|---:|---:|
| +1 | Old | 435.70 | 446.39 | +10.69 [+7.24, +14.54] |
| +1 | Added | 420.00 | 402.02 | −17.98 [−24.53, −12.44] |
| +2 | Old | 200.76 | 202.90 | +2.13 [+0.77, +3.53] |
| +2 | Added | 207.78 | 204.02 | −3.76 [−5.51, −2.23] |
| +3 | Old | 214.18 | 219.38 | +5.20 [+0.98, +10.40] |
| +3 | Added | 199.55 | 197.56 | −1.99 [−3.26, −0.81] |

The six H72 terminals matched 432 draw and parent hashes, the same native build and the same frozen inputs. Maximum absolute component difference from signed long120 predictions was below 1.15 × 10⁻⁵ eV/Å; independent raw sums confirmed all H72 point estimates.

## Fixed diagnostic before prediction

These probes **cannot choose a backbone, a schedule, data, or any checkpoint**. They are separate from the primary experiment. Both E24 modes load identical M5 bytes. F (`base`) cycles through the G configurations of an ordinary anchor parent; T (`rotate`) cycles through its eligible G and added configurations. Both retain the five-row G exception. Protected-tail exposures are separate. A parent represented only in the protected G tail is not an ordinary anchor, even when M5 contains additional ordinary configurations for it. No data admission or change to a fit.

Use terminal EMAs only, pairing seeds 42/43/44. At E24 compare T−F within R (V42) and B (V44), B−R within each sampler, and the difference of those T−F effects. The separate H72 comparison, only if authorized for a backbone chosen independently, uses three repeats of its E24 parent streams with a continuing configuration cursor. Within that backbone report T72−F72, F72−F24 and T72−T24. Audit T72−F24 separately at exactly three configurations per eligible parent: compare old-row error and show added-row error separately. T72 should give **each** row the same number of visits as F24 gives the old row. Verify by parent and seed, not on average. This matches neither optimizer age nor total supervised work.

### 1. Historical DEV–TRAIN diagnostic

Reuse [SCALE_GAP](SCALE_GAP.md)'s 2,046 pairs in original order and byte-for-byte, with 27,721 sites on each side. Require the exact panel and pair-table digests, the original reference/UID/parent/formula commitments, and direct checks against the M5 index. Count ordinary G rows, M5 additions and protected siblings per original TRAIN parent. The historical diagnostic veto should prevent all additions for these parents. If so, **this tests how training elsewhere transfers to unchanged parents**, not direct exposure to rotating configurations. Never rematch, substitute or infer outcomes on the basis of missing strata.

Report DEV, TRAIN and DEV−TRAIN component force RMSE on the full probe and the fixed common subset where the exact TRAIN row is visited at least once by every E24 fit. Retain the same subset at H72. Compare with historical flat G/M5 E24 presentations separately; those do not have the same parent slots and are not paired treatment arms. Use the same DEV-formula paired bootstrap as SCALE_GAP.

### 2. Supplementary TRAIN-only configuration dose

Freeze **before scoring** from the signed [M5 TRAIN release](SCALE_BOUNDARY.md), without opening DEV, monitoring, validation or locked labels. No errors, model outputs, reference magnitudes or visits enter selection. Restrict to parents with one G ordinary row, no protected sibling (including dynamics), and exactly +1, +2 or +3 ordinary additions. Per stratum take the lowest 512 SHA-256 values (or all if fewer), breaking ties by parent string. Hash the ASCII bytes `F3R-rotation-dose-v1`, one zero byte and the exact `agm` parent ID. Include **all** configurations of each selected parent. Freeze the private order by additions count, parent, old before added, then UID (ASCII ascending). Publish aggregate counts and digests, not individual IDs. This balanced sample is not population weighted. Source: [OMat24](https://arxiv.org/abs/2410.12771), Barroso-Luque et al., official 241018 TRAIN, CC BY 4.0.

Score old and added configurations for both F and T, including configurations ineligible under F. They are not validation examples; their parents train the model. Distinguish absent from the historical G pool, physically present but ineligible in F, and eligible with zero visits. Compare identical configurations within addition count and origin. Report presentations, first exposure, fraction of eligible frame–fit combinations never visited, and component force RMSE. Fixed exposure bands of 0, 1, 2–3 and ≥4 exact visits are descriptive, not paired effects; do not put ineligible rows in the zero band. Show support and leave empty bins empty. Do not select or rematch by observed exposure.

[TRAIN freeze](rotate_gap.freeze.json) · [Selection and extraction](../../tools/loup_f3r_data/rotate_gap.py). The signed index yielded 1,474,556 ordinary anchor parents; 318,088 added rows lack an ordinary anchor. The restriction below excludes protected siblings and the five-configuration G exception. Selection fixes **1,536 parents, 4,608 configurations and 68,217 sites**. The private file `families.csv` commits the complete ordered UID list and individual byte spans; its SHA-256 is `1b3f5125f401ce9b64f9588b698120aa54162d901fd1b0b9b172c060555354a3`.

| Additions | Eligible parents | Selected parents | Old sites | Added sites |
|---|---:|---:|---:|---:|
| +1 | 7,948 | 512 | 9,179 | 9,179 |
| +2 | 1,070,675 | 512 | 7,133 | 14,266 |
| +3 | 169,048 | 512 | 7,115 | 21,345 |

### Replay and uncertainty

Bind native replay to the signed input order and every logged epoch hash. Count presentations and first global update (one-based; 0 means no presentation) for the exact configuration and its parent. Require equal slots and low replays across F/T and backbones. Keep the protected tail separate from ordinary rotation. Frame visits are not force-site gradients. For all predictions check the signed model, native executable and head, core correction, frame/site order, atomic numbers, finite outputs and original reference components. Require agreement with corresponding signed long120 predictions on matched DEV sites before interpreting either probe.

Pool squared residual components over sites and all three seeds, then take the square root (meV/Å). Use 10,000 paired multinomial draws (NumPy `default_rng(20261217)`, 50 blocks of 200), restarting per population. Keep each DEV pair together and each TRAIN-only parent’s configurations together across seeds, arms and epochs. Resample whole parents within each addition count. Compute paired contrasts within draws, reporting 2.5% and 97.5% quantiles, conditional on the fits. These exploratory intervals are unadjusted. Label distributions, other configurations, interference between updates and optimization history can all alter error; observed visit counts do not identify a causal dose response.

## Signed order audit

[Presentation counts](rotate_gap.dose.json) · [TRAIN payload commitment](rotate_gap.families.json) · [Private ordinal join](../../tools/loup_f3r_data/rotate_gap.replay.py)

The CPU proof describes the planned orders, not completed training. It binds 72 epochs × two modes × three seeds. **All 2,046 matched TRAIN parents have exactly one ordinary G row and no additions.** Eight also have one protected sibling. Exact visits in F24 and T24 are identical: 14,582 / 14,604 / 14,606 by seed; the eight siblings account for another 192 visits per seed. First update is unchanged for every matched row. There are 5,312 frame–fit combinations with seven visits and 826 with eight, none unseen. Common thus equals full, unlike historical flat M5 (169 / 188 / 171 unseen in the same three seeds).

Mean presentations per eligible configuration per seed, independent of backbone. Added rows in F are ineligible, not sampled zeros. All eligible supplement rows are seen by E24. The exact triplet equality holds separately for each configuration, parent and seed, not only for the means.

| Additions | F24 old | T24 old | T24 added | F72 old | T72 old | T72 added |
|---|---:|---:|---:|---:|---:|---:|
| +1 | 7.148 | 4.000 | 3.148 | 21.445 | 11.148 | 10.297 |
| +2 | 7.130 | 2.400 | 2.365 | 21.391 | 7.130 | 7.130 |
| +3 | 7.143 | 1.803 | 1.780 | 21.430 | 5.367 | 5.354 |

The first pass starts on the old row. Median first update for added rows in +1 / +2 / +3 is 20,472 / 27,545 / 34,469, compared with 6,982 / 6,516.5 / 6,959 on old rows. Exposure bins therefore also reflect when training first encounters a configuration.

## Reproduction

Use an empty private workspace directly below `/mnt/homes/zwingel`, with `HOME`, `TMPDIR` and caches there, `LC_ALL=C`, one BLAS/OpenMP thread, the signed `loup-f2-refs` Python environment and `tools/loup_f3r_screen` on `PYTHONPATH`. Resolve all script names in `tools/loup_f3r_data`. Use CPU only except for an expressly released, guarded `predict` stage. Keep all per-frame files private. Arguments in capitals below are the SHA-256 values of the corresponding signed inputs.

1. `rotate_gap.py freeze` consumes only the signed TRAIN ledger. Commit the public order receipts before loading configuration bytes with `rotate_gap.py extract --freeze FREEZE`. Reproduce the historical probe and load the native order proof via `rotate_gap.replay.py PROOF`. `dose.json` binds per-configuration counts and first updates for all seeds.
2. After a signed whole training release, [native prediction](../../tools/loup_f3r_data/rotate_gap.predict.py) uses `predict EPOCHS TRAINING DOSE`, with separate OMat24 calls for each panel. Do not retry a busy sample or guard refusal automatically. After independent DEV sign-off, use `verify EPOCHS TRAINING DOSE --development DEVELOPMENT --predictions PREDICTIONS`. This ties the V42/V44 branch, core setting, signed terminal model, labels and prediction order to the long120 controls.
3. [Paired estimation](../../tools/loup_f3r_data/rotate_gap.score.py) takes `ERRORS24` and, only for a separately approved follow-up, `--e72 ERRORS72`. [Analytical checks](../../tools/loup_f3r_data/rotate_gap.test.py) cover parent weighting, paired interactions, triplet contrasts and the distinction between withheld and unseen.
