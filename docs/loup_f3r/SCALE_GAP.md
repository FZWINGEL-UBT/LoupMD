# Does expansion dilute learning on old TRAIN frames?

**M5 fits the original TRAIN probes less closely, without a clear change on matched development.** Relative to G, its matched TRAIN exposure falls from 7.10 to 2.35 visits per fit. TRAIN error rises by 1.51 meV/Å, while the development change is −0.22 meV/Å with an interval spanning zero. This is consistent with dilution of learning on old examples, not evidence that dilution hurt development or that additional updates would improve it.

[Signed estimates, intervals, counts and parity checks](scale_gap.json) · [Primary comparison](SCALE_E24.md)

## Fixed diagnostic before scoring

Use the [historical OMat24 matched probe](TRAIN_GAP_E24.md#fixed-diagnostic) without replacement or rematching. The primary quantity is the **change in development-minus-TRAIN component force RMSE for M5 minus G**. M3 minus G and X3 minus M3 are secondary. Use terminal V42 EMA only at 24 × 4,096 updates, seeds 42/43/44. G means the signed [guarded G fits](CURATED_E24.md), not historical P or a new refit. This diagnostic supplements, never selects or changes, the [scale comparison](SCALE_E24.md).

1. Require both pinned files in `loup-f3r-e24-gap/matched` ([hashes](TRAIN_GAP_E24.md#reproduction)), 2,046 development–TRAIN pairs, 27,721 sites per side, matching identities, frame hashes and reference labels. Both sides must be covered by the original [admission exclusions](SCALE_BOUNDARY.md) by UID, parent and formula. The original TRAIN identities must still be in the same ordinary slots in G, M3, M5 and X3. The exclusions prevent **new** additions from matching either side; they do not retroactively remove existing G TRAIN probes. Do not substitute any missing record. No upstream test or locked labels.
2. Before looking at errors, replay every native draw and verify ordered hashes for every epoch and fit. MatPES: 315,276 base rows plus 65,536 low replays from 132,598 eligible. OMat24: 229,325 protected plus 438,439 ordinary draws, without replacement within epoch. Count actual visits for each matched TRAIN slot and unseen counts by arm and seed. M3 and X3 must agree by index, not by UID in the replaced tranche. Report availability and observed exposure separately.
3. Score all 2,046 fixed pairs as the primary diagnostic, including unpresented TRAIN members. Also score a single, common subset: the TRAIN member was presented at least once by epoch 24 in **all 12 fits**. Keep both sides of each pair. The subset is fixed by labels-independent draw histories, not errors. Use the same signed native sm89 inference executable and the same panel for all fits. Pool squared component residuals across fits, not averaged forces. Report component RMSE in meV/Å, per-seed values, DEV minus TRAIN gaps and their changes.
4. [Same paired formula bootstrap](TRAIN_GAP_E24.md#native-scoring-and-uncertainty): sort by DEV reduced formula within each population. Draw 50 blocks of 200 multinomial weight vectors, each of size the number of pairs with equal probabilities, restarting NumPy `default_rng(20261217)` for each population. Keep each pair, the three seeds and every arm together. Compute each RMSE on its resampled component count, then differences within each draw. Report 2.5% and 97.5% percentiles. These intervals condition on the fits and matching, not seed-population uncertainty.

A more negative gap change can arise from worse old-TRAIN performance or better development performance; report both. Less exposure with worse old-TRAIN error is consistent with dilution, not proof it caused development changes. Each addition changes more than visits, including the native draw sequence. Even the common subset does not equalize visit counts. The probe covers the original 720,896-frame OMat24 component only, not the additions, protected tail, MatPES or rare endpoints. Data: [Barroso-Luque et al., OMat24](https://arxiv.org/abs/2410.12771), official TRAIN and historical validation, CC BY 4.0.

## Availability versus presentation

The [predeclaration](https://github.com/FZWINGEL-UBT/LoupMD/blob/8813ce88ff81a0beb57f2ffd6fdb2585afdd6e80/docs/loup_f3r/SCALE_GAP.md) preceded inference. All 4,092 rows passed byte checks against the historical panel and the original G TRAIN slots. All 4,092 UIDs, parents and reduced formulas passed their respective membership checks in the signed denial sets. The ordinary G prefix is byte-identical across arms. Neither the six MatPES removals nor the X3 substitution moves these TRAIN probes.

| Arm | Ordinary pool | Matched TRAIN visits, seeds 42 / 43 / 44 | Mean visits per frame per fit | Matched TRAIN unseen, seeds 42 / 43 / 44 |
|---|---:|---:|---:|---:|
| G | 1,474,560 | 14,410 / 14,731 / 14,447 | 7.101 | 1 / 0 / 1 |
| M3 | 2,455,399 | 8,893 / 8,794 / 8,589 | 4.281 | 12 / 22 / 22 |
| M5 | 4,455,399 | 4,786 / 4,800 / 4,847 | 2.351 | 169 / 188 / 171 |
| X3 | 2,455,399 | 8,893 / 8,794 / 8,589 | 4.281 | 12 / 22 / 22 |

**All 2,046 remain available**, but only 1,510 are presented in every fit. Counts are frame presentations, not counts of force-site gradients. The native sampler has only 10,522,536 ordinary presentations per fit across all 24 epochs. M5 therefore gets about a third of G's matched exposure, with 8.6% of matched frame–fit combinations never presented. M3 and X3 share the entire visit vector, so differences between them cannot be explained by changes in presentations of the matched G frames.

## Terminal results

All **288** ordered native draw hashes agreed. The common subset has **1,510 pairs and 20,387 sites per side**. It still averages 7.12 visits for G, 4.33 for M3 and X3, and 2.58 for M5. Differences between populations are not an estimate of the effect of missing a presentation: for example, the absolute G gap changes sign on this subset.

Pooled component RMSE in meV/Å. Gap is DEV minus TRAIN; these are different frames, so the absolute gap need not be positive.

| Arm | Full DEV | Full TRAIN | Full gap | Common DEV | Common TRAIN | Common gap |
|---|---:|---:|---:|---:|---:|---:|
| G | 206.861 | 209.011 | −2.150 | 211.734 | 206.982 | +4.752 |
| M3 | 207.078 | 209.213 | −2.135 | 212.439 | 207.037 | +5.402 |
| M5 | 206.639 | 210.519 | −3.880 | 211.789 | 208.199 | +3.591 |
| X3 | 206.702 | 209.650 | −2.948 | 212.000 | 207.753 | +4.247 |

Paired changes with 95% formula bootstrap intervals, meV/Å:

| Contrast | Population | ΔDEV | ΔTRAIN | Δgap |
|---|---|---:|---:|---:|
| M5−G | Full | −0.22 [−1.07, +0.64] | +1.51 [+0.71, +2.29] | −1.73 [−2.84, −0.62] |
| M5−G | Common | +0.06 [−0.93, +1.07] | +1.22 [+0.38, +2.05] | −1.16 [−2.41, +0.06] |
| M3−G | Full | +0.22 [−0.83, +1.52] | +0.20 [−0.55, +0.94] | +0.01 [−1.25, +1.47] |
| M3−G | Common | +0.71 [−0.59, +2.38] | +0.06 [−0.82, +0.93] | +0.65 [−0.95, +2.48] |
| X3−M3 | Full | −0.38 [−1.16, +0.34] | +0.44 [−0.12, +1.01] | −0.81 [−1.75, +0.11] |
| X3−M3 | Common | −0.44 [−1.39, +0.40] | +0.72 [+0.05, +1.40] | −1.15 [−2.31, −0.07] |

The primary full Δgap is negative in all seeds (−1.30, −2.24, −1.65). The M5 TRAIN penalty persists even among examples presented in every fit, though the **gap change** there is less precise and its interval includes zero. M3 shows no clear penalty. X3 changes the gap on the common subset despite matching M3’s exposure exactly; the full secondary interval spans zero. These secondary intervals are unadjusted. The comparison cannot assign a causal fraction to exposure, chemistry or optimization.

## Reproduction

[Audit and scoring](../../tools/loup_f3r_data/scale_gap.py) · [CPU sampler](../../tools/loup_f3r_data/scale_gap.cpp) · [Estimator edge cases](../../tools/loup_f3r_data/scale_gap.test.py)

Use the original signed workstation releases under `/mnt/homes/zwingel`, a new private workspace immediately below that home and the original `loup-f2-refs` Python environment. Set `HOME`, `TMPDIR` and caches to the workspace, `PYTHONPATH` to `tools/loup_f3r_screen`, `LC_ALL=C` for decimal-point CSV tools and BLAS and OpenMP to one thread. Never publish private probe or visit vectors. For `scale_gap.py`:

- CPU-only `prepare` checks membership and produces `visits.json`. Use its SHA-256 as `--audit` in subsequent stages. It contains the private per-pair exposure counts. The public count digests use one unsigned byte per pair in original file order.
- Only on independent release of an idle sm89 GPU and signed terminals, `primary --audit A --primary P` scores nine terminal models, then separately `x3 --audit A --primary P --x3 X` scores three. `P` and `X` are the signed `scale_e24.json` and `x3_e24.json` digests, respectively. A busy sample or guard refusal stops the request; do not retry automatically.
- CPU-only `parity --audit A --primary P` checks G, M3 and M5 before X3. `report --audit A --primary P --x3 X` repeats the G parity gate and checks every native log, terminal, prediction and reference before pooling. The public receipt contains the per-seed estimates in seed order, pooled estimates and paired intervals. The common-set digest uses ascending zero-based pair indices as little-endian uint32.

### Check against the signed G control

The [archived G evaluation](curated_development.json) used sm86, not the sm89 driver used uniformly here. On the original 2,048 general DEV frames, the archived force CSVs reproduce the signed per-seed RMSEs of 206.850, 207.161 and 206.200. Removing the two unmatched frames (zero-based 783 and 1,873) gives 206.974, 207.285 and 206.323. Across all **27,721 matched DEV sites per seed**, the largest absolute component difference between archived and new predictions is 0.00001336 eV/Å, RMS below 0.000001 eV/Å. The comparison checks the checkpoint, head, core correction, frame and site indices, atomic numbers and reference components (absolute tolerance 10⁻¹² eV/Å). RMSE uses **three scalar components per atom**.
