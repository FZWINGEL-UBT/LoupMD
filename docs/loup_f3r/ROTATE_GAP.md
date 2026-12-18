# What changes when the sampled parent stays the same but its configuration rotates?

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
