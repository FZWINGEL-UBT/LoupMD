# Does development error still fall once every TRAIN index has been drawn?

**Yes, but TRAIN improves more.** From epoch 60 to 100 of the [long fits](PRETRAIN_E100.md), matched OMat24 development force RMSE fell for every seed of both arms. TRAIN fell roughly 1.5 meV/Å further. This is a small widening of the development-minus-TRAIN gap, **not** a reversal on development. The terminal gaps themselves are close to zero and uncertain.

| E100 trajectory | E24 DEV / TRAIN | E60 DEV / TRAIN | E100 DEV / TRAIN | E100 gap [95%] |
|---|---:|---:|---:|---:|
| B0 (V35) | 221.33 / 223.79 | 210.11 / 211.40 | 205.88 / 205.57 | +0.31 [−12.25, +13.23] |
| P (V42) | 219.69 / 220.71 | 206.95 / 208.26 | 202.92 / 202.80 | +0.12 [−12.26, +12.77] |

| E100 minus E60 | Δ DEV [95%] | Δ TRAIN [95%] | Δ gap [95%] |
|---|---:|---:|---:|
| B0 | −4.23 [−5.02, −3.40] | −5.84 [−6.55, −5.14] | +1.61 [+0.55, +2.68] |
| P | −4.02 [−4.71, −3.33] | −5.46 [−6.13, −4.80] | +1.43 [+0.45, +2.43] |

All values are component RMSE or changes in meV/Å. Use the [same 2,046 matched pairs and bootstrap](TRAIN_GAP_E24.md#fixed-diagnostic) (27,721 atoms per side, three fits per arm). The interval for a **change** can be narrower than either endpoint's interval because the same pairs recur. Resample development formulas 10,000 times, preserving partners, seeds and checkpoints together. These intervals are conditional on the fitted models and matching, not seed-population intervals. This is a fit diagnostic on the original 720,896-row OMat24 component and matched general development structures, not a held-out test, a model selection rule or a conclusion about other masks.

The result persists when fixed to 2,043 pairs whose TRAIN member every seed had drawn by E24 (27,669 atoms per side). Late gap changes were +1.57 [+0.51, +2.66] for B0 and +1.31 [+0.35, +2.30] for P. On the earlier 1,964-pair E12 subset they were +1.47 and +1.33. Filter whole pairs by TRAIN index **before** sorting by development formula.

## Completed short schedule versus long schedule

The **completed short E24** EMAs scored 209.57 / 211.41 for B0 and 206.81 / 208.54 for P (DEV / TRAIN). The long runs at the same epoch were worse on DEV by 11.77 and 12.88 despite identical ordered draws. At E100 they beat the short terminal DEV scores by **3.69** [2.78, 4.56] and **3.89** [2.65, 5.08], respectively. TRAIN improved by 5.84 and 5.73. The long schedule is a fresh fit with different annealing, not a continuation. Comparing its own E24 to E100 would overstate the improvement over the completed short schedule.

## Verified coverage and replay

[Counts and hashes](train_gap_e100_visits.csv) · [checkpoints](train_gap_e100_models.csv) · [long scores](train_gap_e100.csv) · [short replay](train_gap_e100_short.csv) · [paired changes](train_gap_e100_change.csv)

| Seed | Unique TRAIN indices at E24 | Unique at both E60 and E100 | Matched visits E24 → E60 → E100 (min–max) |
|---|---:|---:|---:|
| 42 | 2,018,881 | 2,019,167 | 1–16 → 8–31 → 15–45 |
| 43 | 2,018,835 | 2,019,167 | 1–15 → 7–32 → 14–46 |
| 44 | 2,018,891 | 2,019,167 | 0–16 → 6–29 → 14–45 |

All 300 ordered draws replayed exactly for both arms (600 logged hashes), including the same first 24 epochs as the short fits. The E24 count arrays were byte-identical across schedules. The long fits each used 104,857,600 presentations, 409,600 updates; these are neither full passes nor counts of unique chemistries. A visit does not imply every force component was supervised.

Apply the [E24 replay commands and pins](TRAIN_GAP_E24.md#reproduction) with these changes:

* Work in a fresh directory. Retained raw outputs: `/mnt/homes/zwingel/loup-f3r-e100-gap/`. Reuse `matched/` and `tools/` from `loup-f3r-e24-gap/`. Set `runs=$C/loup-f3r-e100/runs`. For CPU replay change **only** the snapshot condition in `replay73.cpp` with `sed 's/ep==1||ep==5||ep==100/ep==24||ep==60||ep==100/'`. Keep the original 100-epoch check. Resulting source SHA-256 `b32fe501d856866fd95bea128178112e1361d93cefe43a04c2b9d13b2ea35e7c`. Validate visit sums, hash agreement and unique indices as before.
* Check the [long campaign hashes](pretrain_e100.csv) for epochs `24 60 100` and the [short terminal hashes](train_gap_e24_models.csv) for epoch `24`. Use `inc=$C/loup-f3r-e100/src86/tools/loup_f_gate1` for **both** prediction loops. Native pin `27631295837f4ecd09a4d9ff91a757e8063f4026`, `loup_f_forces` SHA-256 `abcf8c7f8a573a4accfcc4fe4f39b8e1134cc8af0198d1ac98cf2fac91de40a3`, guarded idle `coraline`, RTX A4000. Predict into `pred/` for the long fits and `short/pred/` from `$C/loup-f3r-e24/runs` for the short fits. Short DEV and TRAIN RMSE differed from the prior Ada replay by less than 0.000002 meV/Å.
* Use unchanged `matched_train_gap.py score` separately for `train_gap_e100.csv` and `train_gap_e100_short.csv`, in seed order 42, 43, 44. `B0-E24` and `P-E24` mean **different checkpoints** in the two files. In the changes table only `short24` denotes the completed short run. Use the [same paired change calculation](TRAIN_GAP_E24.md#native-scoring-and-uncertainty) for every recorded contrast; the recalculation matched each full-panel gap and its interval bounds within 1e−9 meV/Å.
