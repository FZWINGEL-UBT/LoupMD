# Single-source fitting ceilings: nested T data

**Question:** how closely can V44 and MIRAP-S fit the same observations as the number of distinct configurations falls? Compare 16,384 → 2,048 → 256 frames, including the identical 256-frame core at all sizes. A separate 2,048-frame **internal TRAIN monitor** measures transfer within this restricted population. Never include the monitor in a fit, a normalization pass, a choice of checkpoint or a change to the recipe. No DEV, upstream validation, reserve or test data enter this release.

[Ordinal freeze](../../tools/loup_f3r_data/ceiling.json) · [Release manifest](../../tools/loup_f3r_data/ceiling_release.json) · [T eligibility](PARENT_DRAW.md) · [Independent rotation proof](ROTATE_AUDIT.md) · [Source boundaries](SCALE_BOUNDARY.md)

## What is in the files?

Private workstation path: `/mnt/homes/zwingel/loup-f3r-ceiling-v1`. Verify `manifest.json` SHA-256 `88a4bb1b03d12efa28d1326b0972849a87eb377adc9890ad3b1d6fcc405f9b84`, then each `files[name].sha256`, `bytes`, `frames` and `sites`. Each stem below has `.xyz` and `.csv` in identical row order. No individual structures or label files are published here.

| Stem | Frames | Sites | Low sites | High sites | Rare endpoints | Distinct prototype stems | AGM tags | Minimum sites per element |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fit-256` | 256 | 3,608 | 285 | 743 | 65 | 193 | 162 | 4 |
| `fit-2048` | 2,048 | 28,374 | 1,893 | 5,929 | 752 | 932 | 804 | 22 |
| `fit-16384` | 16,384 | 226,690 | 15,509 | 47,476 | 5,696 | 2,941 | 3,156 | 296 |
| `eval` | 2,048 | 28,278 | 1,988 | 5,992 | 681 | 616 | 674 | 7 |

Every file contains the same 77 elements. The matrix of per-frame elemental counts has rank 77 in each: this checks support, **not** the precision of small-tier elemental references. The minimum element has only four sites in the core. `species` in the manifest is the atomic-number list in first-encounter order in the core, not a required sorting convention for a model. Larger fit XYZs start with the smaller fit files **byte for byte**; do not concatenate tiers. The CSV's `shell` is the smallest containing tier, or 0 for the monitor. The three disjoint training shells have 256, 1,792 and 14,336 frames.

`frame` and `byte_offset` index the local file. `omat_ordinal` is the row of the signed M5 OMat24 ledger, `t_ordinal` is the native M5 order including the preceding 315,276 MatPES rows, and `source_offset` is local to `source_file`. All ordinals and offsets are zero-based. The original ASE key is **not** an ordinal. `uid`, `parent`, `trajectory`, `reduced_formula`, `stem`, `tag`, `stratum` and `frame_sha256` identify and group the observations. `sets[stem].uid_sha256` hashes each UID followed by LF in file order.

Low/high count force norms <0.5 / ≥5 eV/Å. A rare endpoint is a high-force site in a non-H pair of distinct basis atoms with minimum-image distance <1 Å or ≤0.8 times the sum of [Cordero radii](https://doi.org/10.1039/B801115J). Count each site at most once. Pair support is <100 frames in the historical 131,072-frame OMat24 TRAIN prefix, including diagonal species pairs. These [contact counts](../../tools/loup_f_gate1/targeted_contacts.cpp) describe coverage only; they do not condition the fits or define a DEV mask.

## How sampling was frozen

1. Start with **241018 [OMat24](https://arxiv.org/abs/2410.12771) TRAIN** (Barroso-Luque et al., CC BY 4.0), static rattled subsamples only. Reconstruct the signed T population: one ordinary G anchor, two M5 additions and no protected sibling. This leaves 1,070,675 triplet parents. Remove the 512 triplets in the [historical TRAIN probe](ROTATE_GAP.md), leaving 2,140,326 candidate **additions**. Do not select the anchors. No MatPES, protected, dynamic or masked protected-only additions are eligible.
2. For each reduced formula keep the minimum SHA-256 rank of the UID across all its eligible additions. Each parent supplies exactly two candidates, hence the same chance per parent within a formula. Veto all formulas represented by the historical rotation probe, removing a further 483 nominations. This leaves 792,654 formulas, each with a single configuration and a distinct parent. A subsequent exclusion never triggers a replacement sibling.
3. Partition by **both** the prototype label before `:` and the lineage tag in the AGM UID, not by anonymous stoichiometry. For each key independently assign the monitor side if the first byte of its domain-separated hash is below 85, otherwise the fit side. Discard the 376,139 disagreements. Reject 5,750 non-unit or peak >35 eV/Å nominations. Fix the vocabulary to elements in at least 1,000 remaining **fit-side** formulas. Reject 747 unsupported nominations, leaving 334,884 fit and 75,134 monitor candidates. No monitor-derived scaling, vocabulary or quotas.
4. Jointly stratify temperature, site count, peak force and chemical family. Allocate 256 places proportionally to fit-side counts by largest remainder; 104 of 135 cells receive a place. Multiply these same integer quotas by 8 for both 2,048 sets and by 64 for 16,384. Fill the core first for vocabulary coverage, in ascending fit-side species support, choosing the lowest-ranked available formula within quota for each still-uncovered species. Fill remaining places in each cell by formula hash and shuffle by hash within each shell. Use independent monitor ranks. The [selection code](../../tools/loup_f3r_data/ceiling.py) fixes the hash domains and tie order. No prediction, residual or fitted statistic enters selection.

| Axis | Ordered bins | Frames per 256 |
|---|---|---:|
| Rattle temperature (K) | 300 / 500 / 1,000 | 77 / 93 / 86 |
| Sites | ≤12 / 13–16 / >16 | 123 / 96 / 37 |
| Peak force norm (eV/Å) | <5 / [5,10) / [10,35] | 75 / 93 / 88 |
| First matching element group | O / F,Cl,Br,I / S,Se,Te / N,P,As,Sb,Bi / other | 15 / 34 / 29 / 27 / 151 |

These are **joint** quota matches, not exact site, force, species or neighbor-count matches. Chemical groups describe elemental presence, not oxidation states. The smallest core deliberately favors species coverage; this is not a representative sample of all T, and the monitor is not independent of historical T training. T rotates through the selected additions; the [signed exposure proof](ROTATE_AUDIT.md) gives 2–3 visits per configuration at E24 and 7–8 at H72 for these triplets. Do not treat those models as fresh generalization controls.

## Admission and use

The [extractor](../../tools/loup_f3r_data/ceiling_release.py) requires the ordinal freeze SHA-256 `0b57740186124917107d93074e554f6f29e0d28a7baf528c2d655cd237e94ce7`, published before payload extraction. It rechecks the signed M5 ledger, TRAIN member and allow-list tuples, hard identity and geometry vetoes, and public formula supplement. One benchmark ID remains formula-unresolved and blocked by ID; there is no universal benchmark non-overlap claim. Each selected block must match its original byte hash and raw periodic signature. The release preserves the existing wrapped coordinates, original DFT energy, force and tensile stress labels and weight 1. No claim of independently verified SCF convergence.

CPU readback verified all eight immutable files, exact nesting, the 104 joint quotas and separation by UID, parent, trajectory, formula, prototype stem, tag, frame hash and species-labeled periodic signature. Periodic fingerprints compare sorted distances and volume at 10⁻⁶ Å and Å³ precision; they do not establish arbitrary structural or electronic novelty. The 18,432 unique configurations also passed the source label, size, distance and cell checks.

Use a **fresh single `omat24` head per tier and seed**. Derive elemental offsets and all fitted statistics from that tier alone, matching offsets across architectures. Compute architecture-specific descriptor statistics over eligible fit atoms only. No G checkpoint statistics, low replay, protected suffix or parent rotation. Every pass is a permutation of the tier, batch 128, giving 2 / 16 / 128 updates per pass in ascending tier order. The 4,096-update comparison therefore has 2,048 / 256 / 32 passes. Equal updates are not equal visits per frame; compare the first 32 passes separately. Match frame order, sites and updates across architectures, not graph sizes at different cutoffs.

For an authorized rebuild use a fresh, private CPU workspace directly below `/mnt/homes/zwingel`, with the signed M5, scale proofs, rotation probe and historical TRAIN ledger mounted. Run only if **both fixed destinations are absent**. Set `D` to the checkout's absolute `tools/loup_f3r_data` directory and `P` to the approved Python interpreter with NumPy, ASE, LMDB and orjson. The contact census needs a C++17 compiler; the existing pinned periodic library is read-only. Neither stage overwrites a release.

```sh
set -eu
umask 077
C=/mnt/homes/zwingel
export HOME="$PWD" TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/cache" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LOUPF_DATA_ROOT="$C" LOUPF_TRAIN_LMDB="$C/loup-f-balance/data/raw"
export PYTHONPATH="$C/loup-f-qualify/Prototype/site:$D"
"$P" -B "$D/ceiling.py"
# Check the printed freeze digest against the ordinal freeze above before extraction.
"$P" -B "$D/ceiling_release.py"
```
