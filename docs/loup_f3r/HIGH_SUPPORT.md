# V45: which centers can use the high-order fields?

**H is available at 53.43% of general and 66.71% of rare developer sites, but only 16.99% of low-force sites.** An H-focused comparison has substantial general/rare coverage. Keep the O-only path for low forces: 71.03% of that mask is rank-3 capped. These are structural eligibility counts, not measured activation, gradient signal or evidence of accuracy gains.

## Native mask and controls

[Stage-1 emission](../../tools/loup_f_gate1/loup_f_model.cuh) uses `cfg.sp_lmax[atom_sp[i]]` at the **receiving center** `i`, not the sender `j`. Here O means the rank-3 field, H rank 4, not chemical symbols. With implicit rank-2 coupling, `T=(Ox)₂`, `D=(HQ)₂`, `M=STF((QR+RQ)/2)`, `P=2 STF(HH)+sqrt(75/28) STF(OO)`, `HHH=2 H_ijkl H_klmn H_mnij`. In zero-based order `[T:Q,D:R,P:Q,HHH,T:D,D:M,P:M,P:D]`, rank 2 permits none, rank 3 permits **0,2,6** via O (including OO), rank 4 permits all eight. These are raw product paths; symmetry, neighbors and learned weights can still suppress them. The new mixer starts at zero. A low-rank atom can still feel forces through neighbors' centers.

Use **Sr=2** (negative), **O and Si=3** (OO allowed, H forbidden), **Ti and Ni=4** (full eligibility); read the native configuration in fixtures. SrTiO₃ exercises all three. The alternative Ti=3/Sr=4 reading used an incorrect array stride of 88 instead of 89.

## Site census

Every count is sites, not frames. Rank 1 is zero throughout. Percentages use all sites in each row; O requires ≥3 and H requires 4. Subsets and totals overlap.

| Population | Sites | Rank 2 | Rank 3 | Rank 4 | O % | H % |
|---|---:|---:|---:|---:|---:|---:|
| G OMat ordinary | 20,674,236 | 1,999,699 | 7,502,715 | 11,171,822 | 90.33 | 54.04 |
| Eligible additions | 36,904,620 | 3,633,950 | 13,246,771 | 20,023,899 | 90.15 | 54.26 |
| Masked additions (excluded) | 4,108,513 | 633,656 | 1,729,571 | 1,745,286 | 84.58 | 42.48 |
| G protected TRAIN suffix | 3,250,133 | 441,572 | 1,370,127 | 1,438,434 | 86.41 | 44.26 |
| G MatPES | 2,598,559 | 256,891 | 1,502,974 | 838,694 | 90.11 | 32.28 |
| ↳ MatPES low-eligible frames, all sites | 1,358,069 | 158,415 | 797,931 | 401,723 | 88.34 | 29.58 |
| F inventory (G) | 26,522,928 | 2,698,162 | 10,375,816 | 13,448,950 | 89.83 | 50.71 |
| T inventory (G + eligible) | 63,427,548 | 6,332,112 | 23,622,587 | 33,472,849 | 90.02 | 52.77 |
| long120 general | 27,755 | 2,733 | 10,192 | 14,830 | 90.15 | 53.43 |
| long120 rare | 2,529 | 184 | 658 | 1,687 | 92.72 | 66.71 |
| long120 low | 9,751 | 1,168 | 6,926 | 1,657 | 88.02 | 16.99 |

TRAIN counts each eligible row once, without loss weights or repeated visits. The inventory difference **does not** imply different F/T rank exposure: the [matched draws](ROTATE_AUDIT.md) preserve formula and cell size per slot. The MatPES low pool counts complete frames, unlike the long120 low site mask.

## Checked recipe (metadata only)

1. Verify `loup-f3r-curated-e24/runs/G-{42,43,44}/epoch-0.loupf` against [the G pins](curated_e24.json) (`fits.G-<seed>.initial`, `header.config_sha256`). V42 little-endian configuration starts at byte 16, `(S,heads)=(83,2)`. Read 83 int32 atomic numbers at file byte 24 and 83 int32 maxima at **380** (`24+4*89`); match by position. All seeds give 0/10/28/45 species at ranks 1/2/3/4. SHA-256 of interleaved `(Z,lmax)` unsigned byte pairs in vocabulary order: `4014662efe4142872e55ea0f9cacc8d79e70eb5b42fd673e5c35ddaf95ed24ff`.
2. Verify `loup-f3r-integrity/v1/frames.csv` and `loup-f3r-scale-v1/index.csv` against [independent_inputs.frames and .index](rotate_audit.json). From the former take MatPES minus the six [G removals](curation.json), 315,276 rows (132,598 with `2*low_sites >= sites`). From the latter take 1,474,560 ordinary rows, partition the next 2,980,839 by exact parent membership in those 1,474,556 ordinary parents (2,662,751 eligible, 318,088 excluded), then 229,325 protected rows. Parse `reduced_formula` completely as `(element, integer count)` pairs. Require every element mapped and `sites % sum(counts) == 0`; add `count * (sites // sum(counts))` to that element's rank bin.
3. Verify `loup-f3r-attribution/v1/result/attribution_groups.csv` against [outputs](attribution.json). Sum `sites` by `level` mapped to rank for `field=species`, one copy (`model=e100/B0`), masks general/rare/low only. Use the complete cached aggregates, not the public summary that omits sparse species. No DEV rescoring, raw structures, locked panels or prediction values required.
