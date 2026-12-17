# Where do the force errors concentrate?

[CPU analysis](../../tools/loup_f3r_data/attribution.py) · [Data and signed development protocol](DATA.md) · [Fixed TRAIN matches](TRAIN_GAP_E24.md)

**Most of the OMat24 residual is not confined to uncommon element pairs.** At E100, P still scores 202.82 general and 332.91 rare meV/Å on the respective well-supported subsets (≥100 pair parents for general; ≥100 high-contact parents for rare). By contrast, the internal MatPES monitor exposes a specific missing chemistry, KrF₂. The much broader low-force DEV gap is in a different population and is not explained by that frame.

[Receipt](attribution.json) · [Partitions and seed results](attribution_summary.csv) · [Matched support](attribution_controls.csv) · [Tails](attribution_concentration.csv) · [Leading formulas](attribution_outliers.csv) · [Paired changes](attribution_contrasts.csv) · [TRAIN matches](attribution_gap.csv)

## Where the error persists

Component RMSE (meV/Å). Shared and parallel are percentages of each model's total SSE, **not** of its difference from GRACE. Low and validation low overlap.

| Model | General | Rare | Low | Validation low |
|---|---:|---:|---:|---:|
| Original E24 B0 / P | 209.44 / 206.69 | 347.80 / 340.89 | 151.55 / 145.31 | 110.87 / 105.59 |
| E100 B0 / P | 205.75 / 202.80 | 343.09 / 336.24 | 146.29 / 141.03 | 108.42 / 100.23 |
| Angular E24 B0 / P / Q | 209.22 / 206.65 / 208.28 | 345.05 / 341.29 / 347.20 | 150.83 / 147.08 / 148.45 | 111.28 / 105.08 / 108.36 |
| GRACE | 120.39 | 196.17 | 116.02 | 127.82 |
| E100 P: shared / parallel | 90.6% / 48.6% | 86.3% / 49.7% | 81.7% / 49.1% | 82.1% / 54.3% |
| Angular Q: shared / parallel | 91.6% / 48.6% | 89.1% / 50.6% | 86.0% / 49.9% | 85.5% / 54.0% |

The E100 P mean signed parallel errors are −31.3 / −37.5 / −8.8 / −13.6 meV/Å. About half the SSE remains transverse. Angular Q likewise leaves about half transverse; Q worsens versus its matched P in every seed on 370 general and 163 rare formulas, and improves consistently on 305 and 137. E100 P beats original P on 1,406/2,048 general formulas pooled but just 547 in all seeds (580/1,024 and 191 on rare). See [signed comparisons](DATA.md) for conditional paired intervals.

The worst 1% of E100 P sites account for **22.7 / 18.7 / 27.3 / 27.8%** of SSE. Of 278 general sites in each seed's top 1%, 178 appear in all three (18.1% of SSE); 146 appear in exactly one (4.6%). Rare: 13 recurrent sites (13.3%) versus 23 single-seed sites (6.7%). Low: 52 recurrent sites (19.4%) versus 62 single-seed sites (8.0%). For angular Q the corresponding recurrent site shares are 17.9 / 15.9 / 19.4%. This repeatability is compatible with model limitations, systematic coverage gaps **or** shared reference difficulties.

## OMat24: widespread error, with a contact tail

* **E100 P general:** reference norms ≥5 eV/Å are 19.4% of sites and 41.1% of SSE. The remaining 80.6% still account for **61.6% of net excess MSE vs GRACE**. Compressed proxy contacts are 38.5% of sites and 56.9% of SSE, but only 51.2% of net excess. RMSE at nominal 300 / 500 / 1,000 K is 198.9 / 204.8 / 204.0. No dominant temperature. On rare endpoints, 5–10 eV/Å contributes 55.9% of SSE; ≥20 eV/Å contributes 13.5% from 5.3% of sites.
* **Support:** only 7 general and 14 rare sites have a proxy pair with <100 same-head TRAIN parents. Their SSE shares are 0.011% and 2.52%; even zeroing *all* that error in isolation would save only 0.011 and 4.26 meV/Å. Neither comparison has enough matched support for an adjusted estimate. Of 4,283 general and 2,529 rare compressed high sites, none have a proxy type with <10 high-contact TRAIN parents. Among rare endpoints, 77 with 10–99 contribute 4.95% of SSE (429 RMSE), versus 95.05% from the remainder (333). For Q, the same 77 contribute 3.99%. Parent abundance does not imply the same local geometry, charge or magnetic state.
* **Total error versus excess:** the five leading general formulas all contain Ce; all recur in the top percentile for every E100 P seed. They carry 8.14% of SSE, but GRACE is worse on **each**. Ce sites alone are 0.76% of sites and 6.55% of SSE (595 vs 612 RMSE). Ce–Ce proxies have 694 vs 756 RMSE. By contrast O and N sites together are 3.45% of sites but 12.6% of net excess. Rare errors are more dispersed: Nb, C and Mo sites contribute 6.3%, 5.7% and 6.0% of net excess. These descriptive rankings do not diagnose bad labels.
* **Matched TRAIN:** E100 P scores 202.92 DEV vs 202.80 TRAIN. DEV minus TRAIN changes sign across matched peak-force bands: −9.99 / −15.45 / +18.80 / −1.38 for <4 / 4–8 / 8–16 / ≥16 eV/Å. The highest band contributes 24.5% DEV vs 24.8% TRAIN SSE. Only two matched DEV frames have a sparse pair, so this is not a sensitive test of sparse-pair extrapolation. [Full matched study and limitations](TRAIN_GAP_E100.md).

## MatPES: distinguish three different questions

1. **Low DEV:** E100 P has 76.6% of SSE on the 53.6% of sites from upstream `train.parquet` (not fitted identities); 76.0% on the 52.9% whose formulas are unseen in the released TRAIN pool. These are strongly overlapping splits. Validation low actually beats GRACE by 27.6 meV/Å. The low-force comparison is also sensitive to direction: below 0.1 eV/Å, P scores 115.3 vs 67.8, accounting for 79.4% of the net low excess. Low coordination (<3 neighbors) accounts for 37.7% of SSE and 55.6% of net excess on 23.1% of sites. O contributes 41.7% of SSE but only 14.6% of net excess. N/C/S together contribute 19.3% of SSE and 52.0% of net excess on 7.8% of sites. The latter grouping is descriptive, not a preselected hypothesis.
2. **Pair support:** 901 low sites with sparse pairs account for 5.91% of SSE (perfect isolated repair ≤4.23 meV/Å). On the 794 sparse and 5,509 dense sites in overlapping source/force cells, adjusted RMSE is 110.67 vs 113.27. Sparse minus dense is −2.60; seed contrasts +1.62 / −9.43 / −0.40, delete-one range −10.81 to +2.37. The descriptive dense-MSE substitution would *raise* full low RMSE by 0.17. This does not support a simple low-force scarcity penalty by pair count.
3. **Internal VALID:** KrF₂ leads four of six E100 MatPES monitors. Its share is 13.2% / unknown / 28.1% for B0 and unknown / 14.9% / **51.8%** for P (P-44 frame RMSE 9.42 eV/Å). In all nine angular terminals `mp-1212362`, not KrF₂, leads (10.7–12.2%). The TRAIN census finds three MatPES and four OMat24 Kr parents, zero and one containing both Kr and F, and **no KrF₂ formula** in either head. This is a credible narrow risk, not the source of long120 low error.

For a dataset comparison, preserve ordinary contexts and moderate forces alongside independent compressed contacts. Test broader low-force chemistry and low coordination at matched exposure before assuming further replay of already frequent pairs will close the gap. These are hypotheses for TRAIN-only sampling, not permission to mine development identities.

## Exploratory cross-checks

[Secondary receipt](attribution_detail.json) · [Cross-tabs](attribution_detail.csv) · [Historical witness types](attribution_witness.csv) · [CPU analysis](../../tools/loup_f3r_data/attribution.detail.py)

These questions were added **after** the primary attribution and do not change its groups. No formula, UID or threshold was used to select training rows. Values below are for E100 P.

**Upstream split is confounded with formula coverage.** The 200 unseen formulas from upstream TRAIN carry 73.1% of all low SSE and 46 of 52 sites that recur in the top percentile of all three seeds. In the converse direction 265 of 294 upstream-validation formulas occur in the available TRAIN pool. Only 1.53% of total low SSE comes from the 1,426 sites below 0.01 eV/Å (45.66 vs GRACE 32.98 RMSE). The large excess below 0.1 eV/Å does not mean almost-zero forces dominate.

| MatPES low source | Formula in TRAIN | Formulas | Sites | Below 0.01 | SSE (eV/Å)² | RMSE P / GRACE |
|---|---|---:|---:|---:|---:|---:|
| train | Yes | 16 | 482 | 147 | 20.08 | 117.83 / 77.68 |
| train | No | 200 | 4,746 | 432 | 425.45 | 172.86 / 107.11 |
| validation | Yes | 265 | 4,108 | 737 | 119.56 | 98.49 / 131.32 |
| validation | No | 29 | 415 | 110 | 16.75 | 116.00 / 85.78 |

**What does “rare” mean now?** Recompute historical composition frequency on the first 131,072 OMat24 TRAIN frames per [the original census](../../tools/loup_f_gate1/targeted_scan.py): count a type once per frame, including a diagonal for each present element. For each high endpoint recover every compressed, distinct, non-H incident type with historical frequency <100 frames. This reproduces the exact endpoint indices in all 1,024 contact frames. The smallest scaled-distance witness is the primary proxy type on 2,014/2,529 sites; 151 sites have multiple qualifying types. The proxy alone is therefore **not** a historical witness reconstruction.

Across the **current** OMat24 blocks, count distinct parents with the **same type** compressed and at least one endpoint ≥5 eV/Å. The closest historical witness now has ≥100 such parents on 2,427 sites (93.74% of SSE); the other 102 sites have 10–99. Even taking the least-supported type at each endpoint, the minimum is 23 parents, and 2,412 sites (92.29% of SSE) have ≥100 for **every** witness type. This is coverage of a pair type somewhere in a parent, not the same endpoint species at high force, environment or local geometry.

**Repeatable OMat24 error:** neither mask contains a single-element phase. General shared SSE splits 59.7 / 40.3% below / above the 5 eV/Å cut (78 / 100 recurrent sites). The 2–5 band alone contributes 33.7%. By element Ce, O, N contribute 7.1%, 6.6%, 3.7% (33, 23, 15 recurrent sites). Rare shared SSE splits 57.2 / 29.9 / 13.0% at 10 and 20 eV/Å (7 / 3 / 3 recurrent sites). Nb, Mo and C contribute 5.2%, 5.0%, 4.4% but only one recurrent site between them. At 300 / 500 / 1,000 K the general shared shares are 28.6 / 34.9 / 36.5%, rare 28.0 / 38.4 / 33.7%. Shared SSE uses the variance correction; recurrence uses each seed's own error ranking within a mask, not a significance test.

## Fixed comparison

Use final EMA predictions only, paired seeds 42–44. **Do not pool different schedules or builds.** Compare P to B0 at E100; Q to B0 and P within the independent angular E24 triplets; and E100 P to original E24 P. The last contrast changes the learning-rate schedule as well as exposure and fit variability. Original E24 B0 is a schedule companion. No repeat-42, muted weights, best epoch, ensemble or new inference. Interpret the released GRACE-3L-OMAT-large predictions as a same-site comparison, not a data ceiling or an independent test: external pretraining overlap is unknown.

Use all original sites on each [long120 development mask](../loup_f/long120_blind.csv): 27,755 general, 2,529 preselected heavy rare high endpoints, 9,751 MatPES low and the nested 4,523 upstream-validation low sites. No reclassification of the exact rare sites using the new TRAIN counts. Never combine these four populations. No upstream test or independent lock labels. These analyses describe existing development errors; they do **not** choose TRAIN identities, tune thresholds or certify unseen performance.

## Error accounting

* On each site average the squared vector residual over the three fits, then sum across sites. Component RMSE is the square root after division by three times the number of sites. Report meV/Å, also per seed. Shares are fractions, not percentages. For a partition, compare its site fraction with its share of total squared error (SSE). Give the signed group contribution to the **whole-mask** MSE gap to GRACE, its share of that net gap, and its share of the sum of positive **site-level** gaps. Net shares may be negative or exceed one; positive-only shares ignore offsets and are not the net improvement available.
* Project on the **reference force**, not a bond. Parallel SSE is the fitted-seed mean of squared projections; transverse is the remainder, including the whole error at zero force. Negative mean projection means underprediction along the force. Subtract the sum of unbiased across-seed component variances from the pooled SSE to estimate the residual shared across fits. Retain negative estimates. This is not a label-noise estimate; three seeds do not characterize all training variability.
* Count how often the **same** site or formula is among the top 1% by SSE in all three fits versus exactly one. Use the ceiling of 1% and original-order tie breaking. Show top-one, top-five and top-1% pooled shares separately. Report the top five formulas with the worst included site as context; never remove them. Each long120 formula has one parent and frame. Also count sites and formulas improved or worsened in every seed pair, keeping all other shifts in the pooled difference. These post-hoc ranks describe concentration, not independent evidence about named chemistries.

## Support and controls

* Split by source (OMat24 rattled validation nominal 300/500/1,000 K; MatPES PBE train or validation parquet), reference norm (cuts 0.1, 0.5, 2, 5, 10, 20 eV/Å; also ≥5), site element, unordered partner pair, coordination (cuts 3, 6, 9, 13), compression and formula presence in either TRAIN head. Each partition is separate. Report site and formula counts; do not generalize individual element/pair rows with fewer than ten formulas.
* Use [Cordero radii](https://doi.org/10.1039/B801115J) from ASE. Count periodic neighbors within 1.2 times summed radii, including nonzero self-images. For the **environment proxy** pick one distinct basis-site partner minimizing periodic distance divided by summed radii. On exact rare endpoints restrict to compressed non-H partners. Compressed means distance <1 Å or ratio ≤0.8. The closest partner need not be the witness of the historical rarity criterion. This proxy does not decompose a many-body force into pair forces. A missing distinct partner is not zero support.
* Join the six-block TRAIN census by head. Count distinct parents, not frames, repetitions, presentations or supervised sites. Separate element, distinct-site pair co-occurrence, compressed pair, and compressed pair with at least one endpoint ≥5 eV/Å. Use 0, 1–9, 10–99 and ≥100 parent bins. For the latter two partitions the count describes that **pair type's TRAIN support** irrespective of whether the current site is compressed. The formula flag is cross-head and checked against the development audit.
* Compare <100 vs ≥100 pair parents. Separately, on compressed high-force sites, compare <10 vs ≥10 compressed-high parents. Match within source × `floor(4 log2(max(0.025, force norm)))` cells, keeping cells with at least five distinct formulas on **each** side. Give each side the same target weights proportional to the smaller site count per cell. Report counts before and after the restriction and mean norms. Blank contrasts mean insufficient overlap. Report sparse minus dense RMSE per seed and pooled, GRACE's contrast, and delete-one-formula range at fixed target weights. These are sensitivity checks, not confidence intervals. Residual chemistry, structure and difficulty differences prevent causal interpretation.
* To put an upper limit on error confined to a sparse group, report its actual SSE fraction and the whole-mask RMSE reduction if that group's error were zero and all other predictions stayed unchanged (`perfect_sparse_gain`). A separate descriptive substitution assigns only overlapping sparse sites the dense mean squared error in their source × force cell, at actual site weights (`equalized_gain` and `equalized_SSE_share`). Positive means less error. Neither quantity predicts what collecting data will do. The pair and compressed-high groups overlap; **do not add them**.
* Use only the original 2,046 fixed OMat24 general–TRAIN pairs (27,721 sites per side) for the TRAIN gap. Compare both E100 arms with their original E24 terminals re-evaluated on the matching device. Break down by matched nominal temperature and peak-force band (4, 8, 16 eV/Å cuts) and whether the **DEV member** contains any sparse pair proxy. Preserve both sides of each pair. The last split is not a match on TRAIN chemistry. It does not estimate a gap on rare endpoints, MatPES or the angular fits.
* KrF₂ `mp-558928` belongs to **internal MatPES logging validation**, not long120. Use the separate terminal `[Influence]` joins; if that frame was not the largest contributor its individual error is unknown, not zero. Count available Kr, F, Kr–F and KrF₂ TRAIN parents separately by head. Do not admit validation siblings to repair a blind spot.

## CPU replay

From the signed checkout on the shared workstation, supply a fresh output directory under the same home. The analysis authenticates final model, prediction and label identities against development receipts, the GRACE archive, the matched panel and force receipts, the TRAIN census digest and native validation peak records. It does not stream the six TRAIN files again.

```sh
C=/mnt/homes/zwingel
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$C" XDG_CACHE_HOME="$C/.cache"
"$C/loup-f2-refs/.venv/bin/python" -B tools/loup_f3r_data/attribution.py "$C" "$OUT"
"$C/loup-f2-refs/.venv/bin/python" -B tools/loup_f3r_data/attribution.detail.py "$C" "$DETAIL_OUT"
```

Retained CPU results on `trillian` (NumPy 2.2.6, ASE 3.29.0): `$C/loup-f3r-attribution/v1/{result,detail}`. The secondary analysis authenticates the committed primary receipt rather than replacing it. Use a separate fresh `DETAIL_OUT`.

`attribution.json` records input and output digests and internal validation diagnostics. `attribution_groups.csv` contains the exhaustive partitions in the cache; `attribution_summary.csv` omits only named pair and species rows with fewer than ten formulas. `attribution_controls.csv` contains the overlap-restricted contrasts, `attribution_concentration.csv` and `attribution_outliers.csv` the tail diagnostics, `attribution_contrasts.csv` the paired changes, and `attribution_gap.csv` the matched TRAIN breakdown. Data sources: [Kaplan et al., MatPES](https://arxiv.org/abs/2503.04070), [Barroso-Luque et al., OMat24](https://arxiv.org/abs/2410.12771). No raw structures or predictions redistributed.
