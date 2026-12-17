# Loup-F3R released-data integrity

[Experiment lock](BASELINES.json) · [Data contract](DATA.md) · [CPU audit](../../tools/loup_f3r_data/integrity.py) · [Periodic matching](../../tools/loup_f3r_data/integrity.cpp)

**Audit population: 2,019,167 available TRAIN frames**, not sampler presentations. Preserve the [bp100](../loup_f/holdout_purge.json) MatPES drops and [protected-growth](../loup_f/growth.json) random arm. The six TRAIN blocks in order are `bp100`, `omat24_million`, `growth_random`, `omat24_targeted`, `omat24_radial`, `random`. The last is diverse65/random, not another growth arm. This diagnostic neither fits a model nor removes, changes or reweights a label. Discovery of a tail does not establish that filtering it improves a potential.

## Results on the released pool

[Full receipt](integrity.json), Linux `leto`, six CPU threads, FP64. The six XYZ files total 3,381,746,454 bytes and 26,523,062 sites. The frame hashes, raw MIC digests, UIDs and source shard/keys each have **2,019,167 distinct values**. There are 1,782,749 parents and 1,229,556 reduced formulas. Only the million and targeted OMat24 blocks share parents (3,437); this is not a repeated-frame count.

| TRAIN | Parents | Formulas | Peak force p99 | Stress p99 | Stress >1 | Of these, Ce/Eu/Gd | Non-H <1 Å |
|---|---:|---:|---:|---:|---:|---:|---:|
| bp100 | 84,206 | 56,394 | 6.74 | .216 | 52 | 0 | 44 |
| omat24_million | 720,892 | 704,336 | 38.37 | .421 | 1,303 | 1,296 | 249 |
| growth_random | 753,664 | 464,063 | 39.95 | .425 | 687 | 672 | 0 |
| omat24_targeted | 30,816 | 28,883 | 47.61 | .958 | 308 | 306 | 2,452 |
| omat24_radial | 131,072 | 131,072 | 9.37 | .211 | 175 | 175 | 0 |
| random | 65,536 | 65,536 | 10.09 | .137 | 7 | 6 | 8 |

Force in eV/Å, stress is maximum absolute component in eV/Å³, last three columns count frames. Of 1,703,885 OMat24 frames, 61,272 contain Ce, Eu or Gd; they account for **2,455 of 2,480** above 1. This concentration is not evidence that the forces are incorrect. All 11 TRAIN stresses above 2 are MatPES. The largest (3.938, `bp100:24841`) accompanies a 102.39 eV/Å peak force, minimum distance/radii sum 0.481 and existing weight 0.200. Only 44 MatPES frames have a non-H pair below 1 Å. Across heads 2,452 of 2,753 such frames are in targeted OMat24. Removing large labels would change contact coverage.

**Net translation is localized.** All 31,827 frames with drift above 1 meV/Å come from the 54,694 AIMD frames in `random`, not the 10,842 relaxations. Of 286 above 10 meV/Å, counts are 136/104 for 1000 K NPT/NVT and 23/23 for 3000 K. Peak drift 360.66 meV/Å (`random:26548`). Component floors are 1.831 meV/Å for `random`, 0.394 for OMat24, 0.374 for TRAIN and below 0.000002 for either long120 head. Thus a real translation defect affects specific rows, but its contribution to total TRAIN force-label squares is only 1.35×10⁻⁸. No label was centered in the release.

**Near is not exact.** Of 373,764 candidate pairs, zero share the distance-and-volume signature and zero are confirmed exact. No equal-size cross-head or OMat24 near pair passed alignment, so no same-geometry cross-DFT discrepancy can be estimated. The 435 MatPES TRAIN near pairs span 840 frames; 40 pairs share a parent. Median force RMS contrast is 64.7 meV/Å, median absolute work residual 0.140 meV/atom (reversed stress 0.817, omitted stress 0.452). The tail deserves separate review: 52 above 10, 15 above 50 and six above 100 meV/atom. A separate robust parent-energy flag hits 1,488 of 222,940 eligible rows, all in MatPES. These events should not be equated.

**Exclusions.** Neither TRAIN nor either development set shares a UID, parent or formula with the independent lock. TRAIN shares no raw MIC hash with that lock or the thermal reserve. It shares 125 formulas but no UID or parent with the reserve. Some prototype overlap was deliberate: 735 TRAIN stems occur in the lock's *seen* tier, none among the other tiers. No locked labels or reserve structures were opened. The release includes 65,536 explicit trajectory IDs, each once, all from diverse65; MatPES has no comparable trajectory key in the ledgers. TRAIN shares 1,178 of 1,184 long120 annotated stems. A formula veto preserves many of these structural relatives; a blanket stem veto would be a different experiment.

## Would a stricter split change TRAIN?

[Guard and provenance receipt](integrity.guard.json) · [Read-only analysis](../../tools/loup_f3r_data/integrity.guard.py)

UID, parent and confirmed exact periodic overlap are **zero in every TRAIN × panel head comparison**. Distinct reduced formulas shared with TRAIN are below. Unions are not sums: the two TRAIN heads can contain the same formula.

| TRAIN | long120 MatPES | long120 OMat24 | Monitor MatPES | Monitor OMat24 |
|---|---:|---:|---:|---:|
| MatPES | 267 | 0 | 210 | 18 |
| OMat24 | 54 | 0 | 67 | 39 |
| Either | 281 | 0 | 223 | 52 |

The two monitor heads share one formula. Long120 and monitor share 17 formulas (15 MatPES–MatPES and two MatPES–OMat24), no UID, parent, exact or near link. The six TRAIN–panel near links below are **all MatPES**, all with distinct parents. None is a repeated geometry or a repeated trajectory step established by metadata. All four long120 links are to upstream `validation.parquet`.

| Panel, local frame | TRAIN bp100 local frame | Formula | Aligned RMS Å |
|---|---:|---|---:|
| long120 183 | 79577 | C2Fe2O7 | .00749 |
| long120 361 | 59891 | Co3Li2O8Sn1 | .03493 |
| long120 400 | 64931 | Al1O4P1 | .00706 |
| long120 445 | 114256 | Cl3Cs1Pb1 | .01926 |
| monitor 15 | 106826 | Cr1Fe3Li2O8 | .00568 |
| monitor 190 | 43206 | Co2Cr3Li4O16Sn3 | .04574 |

Two possible controls, **not applied**. Close the six near links over TRAIN parents: still only six rows, 134 sites. Alternatively veto the entire reduced formula across both heads and close over parents. No additional row is needed for parent closure here. The table counts potential exclusions; force bins use site norms in eV/Å, not peaks. Neither screen relies on panel errors.

| Formula veto | TRAIN rows | Share | Parents | Formulas | <0.5 | 0.5 to <5 | ≥5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| long120 | 4,973 | .2463% | 2,261 | 281 | 34,310 | 27,308 | 2,386 |
| Monitor | 6,733 | .3335% | 2,923 | 274 | 38,195 | 45,740 | 7,978 |
| Either | 10,382 | .5142% | 4,358 | 542 | 59,845 | 57,368 | 8,577 |

The union is concentrated in bp100 (8,988; 2.85% of that block), OMat24 million (170; 0.024%) and OMat24 targeted (1,224; 3.74%). Other blocks contribute zero. A new fit would have to account for different head sizes, low replay and protected-tail exposure. It would not be a prototype-disjoint experiment. The receipt includes per-block peak bins and the optional unweighted projection diagnostic: subtracting the mean force per site would reduce squared force norm by `translation_F2 = sum(n*drift²)`. This is an identity for uniform site weights, not a prediction of training gain.

### What the union guard would lose

[Vocabulary receipt](integrity.vocab.json) · [Manifest-only calculation](../../tools/loup_f3r_data/integrity.vocab.py)

All **83 species** retain support in each head, though Ar has just one MatPES and seven OMat24 frames. Ordered distinct-site pairs present together in at least one frame stay at 6,251 MatPES, 6,277 OMat24, 6,317 combined out of 6,889 possible. This counts both directions of unlike pairs; like pairs require two sites. It does **not** certify cutoff, compressed-contact or well-sampled support.

However, a reduced formula merges every allotrope of a pure element. The union veto would erase **2,247 of 4,486 unary frames** (1,077 MatPES, 1,170 OMat24), losing unary coverage for B, Ba, Bi, C, Ce, Dy, Eu, F, Fe, Ga, Ge, H, Hf, In, Ir, Lu, N, Nb, Ni, Os, P, Pd, Rh, S, Sb, Se, Si, Sr, Ta, W and Zr. MatPES would retain 52 of 83 unary elements and OMat24 51 of 82 (no unary Sm initially). This is a material change to elemental support, e.g. all 303 carbon and 181 silicon frames. Use the narrow near-parent screen to isolate structural adjacency, not the broad veto, unless formula extrapolation is the intended test.

At 1,048,576 draws, `--balance-low matpes=65536` remains feasible: 128,566 of 306,294 base frames meet `2×quiet ≥ sites`, versus 132,602 originally. To preserve the intended OMat24 suffix, `--protect-tail omat24=228101` would cover 31,493 targeted + 131,072 radial + 65,536 diverse frames. The old 229,325 is numerically legal but would also force 1,224 ordinary examples. With the adjusted suffix, draw 448,645 from 1,474,390 ordinary frames without replacement. This describes [native sampling](../../tools/loup_f_gate1/README.md), not a new fit.

## Six large MatPES work residuals

Rejoined **all 12 TRAIN rows** to SHA-pinned PBE v2025.3 `train.parquet` by literal zero-based row. UID, MP ID, species order, cell, PBC, energy and forces matched; periodic position discrepancies were below 5.001×10⁻⁹ Å and stress matched the signed kbar conversion at release precision. Differences of cohesive energies per atom reproduce ΔE/atom in all six pairs. These large energy differences already exist upstream.

| Formula | bp100 A → B | RMS Å | Work residual meV/atom | ΔF RMS meV/Å | Moment RMS lower bound μB |
|---|---|---:|---:|---:|---:|
| Cs2N2Tb6Te7 | 95553 → 5154 | .03890 | +1276.3 | 175 | 3.405 |
| Co9In3Sm2 | 132718 → 110794 | .01829 | +437.6 | 70 | 1.914 |
| F4Fe1Li1 | 139624 → 68295 | .03536 | +241.9 | 448 | 1.323 |
| Mg2Pr1Yb1 | 163116 → 70253 | .000007 | +176.2 | 0 | 1.128 |
| Mn2Nb2O9Zn2 | 61072 → 1693 | .03735 | −129.8 | 338 | 1.155 |
| Li4Mn1O8V3 | 44915 → 74216 | .03600 | −100.2 | 190 | 1.199 |

All six have substantially different stored magnetic moments, even after minimizing RMS over arbitrary within-species permutations and global spin reversal. Five are distinct static parent pairs from Materials Project v2023.11.1. The exception, `mp-981397`, compares NpT step 0 (v2022.10.28) with a static frame (v2023.11.1). Both have zero forces, but the lattice changes (stretch deviation .00591); mean absolute site moments are .584 and .008 μB. The largest energy contrast has mean absolute site moments 2.035 and .029 μB. The pattern is consistent with different magnetic or electronic states, **not** an established conversion error. These are near structures and a selected tail, not proof of SCF failure, not a measure of magnetic prevalence, and not a basis for choosing one label to discard.

## Replay on the shared Linux CPU host

Use a clean checkout, the frozen cache and a fresh path under `$C/loup-f3r-integrity`. No accelerator, downloads or installs. After CPU handoff, set `TMPDIR` and caches to a writable job directory under the shared home.

```sh
C=/mnt/homes/zwingel
P=$C/loup-f2-refs/.venv/bin/python
A=tools/loup_f3r_data
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
"$P" -B "$A/integrity.test.py" && "$P" -B "$A/integrity.py" "$C" "$C/loup-f3r-integrity/replay"
```

For the supplementary guard, retain the signed `v1` cache (receipt SHA-256 `dca5b3e050caed3db3a2c0cde1846daa8f7f710a24ca748dff60ff2dad256650`) and the original TRAIN parquet. Use the existing data-preparation environment:

```sh
export PYTHONPATH=$C/loup-f-qualify/Prototype/site OMP_NUM_THREADS=1
"$C/environments/mace_cueq_latest/bin/python" -B "$A/integrity.guard.py" "$C/loup-f3r-integrity/guard-replay"
# Uses the signed guard-v1 cache, not the replay output.
"$C/environments/mace_cueq_latest/bin/python" -B "$A/integrity.vocab.py" "$C/loup-f3r-integrity/vocab-replay.json"
```

`guard-v1/guard.csv` contains the potential exclusions only, keyed by `block,frame`. `formula_mask` and `parent_mask` use bits 1/2 for long120 MatPES/OMat24 and 4/8 for monitor MatPES/OMat24. `near_parent_mask` separately uses 1 for long120 and 2 for monitor. Use the receipt's `guard.guard_sha256` before joining it. It is not a new training manifest.

Compare the receipts' input, source and artifact hashes before using output. Host/compiler details can differ across replays. Only the receipts belong in Git. Three `v1` cache tables are keyed as follows:

* `frames.csv`: TRAIN only. `block,frame` is the released block name and **zero-based local** frame, not the pre-purge origin or cumulative head row. `origin,origin_frame` address the source ledger. `byte_offset,bytes,frame_sha256` allow exact recovery from the pinned block; verify the hash. Includes shard/key (literal LMDB keys), UID, parent, reduced formula, family, source, temperature, annotated stem, trajectory/step when recorded, raw geometry digest, size, weight, contacts and label summaries. Flags are a bit mask defined in `labels.flag_bits`, **not** rejection or downweighting criteria.
* `support.csv`: `head,kind,key,parents,frames`. Use the source head `matpes` or `omat24`. `formula` uses the ledger's reduced formula, `element` uses atomic number, `pair` requires two distinct sites in a frame; pair code is `100*min(Z)+max(Z)`. `compressed` requires a pair MIC <1 Å or ≤0.8 summed [Cordero radii](https://doi.org/10.1039/B801115J) via ASE. `high` additionally requires either endpoint norm ≥5 eV/Å. Includes H; restrict explicitly for non-H analyses. Self-images are not pairs. Each key counts a frame and a parent at most once. Absent keys have zero support. Parent counts are not counts of independent phases.
* `links.csv`: `block_a,frame_a,block_b,frame_b` include confirmed near and exact links and unconfirmed matching distance signatures. `dev_*` means public long120, `valid_*` the training monitor; neither enters TRAIN support. `i,j` are stream ordinals, not training IDs. No locked or reserve geometries or labels enter matching.

## What the checks mean

Read seven TRAIN ledgers and six released XYZ files once, skipping only rows authenticated by `bp100/drop.csv`. Check whole-file and per-frame SHA-256, frame, shard, key, UID, parent, species-derived formula, site count, peak force, minimum distance, volume and reciprocal norms. Reconcile prefix, targeted, radial, diverse and growth provenance and counts, and the [E24 metadata audit](e24_development.json). The monitor and long120 are separate, hash-pinned development inputs. Compare membership with **only** the pinned lock records, conditional certificate and reserve index, never their labels. A null overlap indicates unavailable keys. A prototype stem is an annotation, not a geometric proof. MatPES ensemble names are not stems, missing trajectory IDs are not independent trajectories, and anonymous stoichiometry is only a conservative veto for the certified shapes.

Use [MatPES PBE](https://arxiv.org/abs/2503.04070) and [OMat24](https://arxiv.org/abs/2410.12771) [release units](../loup_f/million_sources.json): raw total eV, eV/Å forces, tensile eV/Å³ stress. MatPES stress is already converted from kbar by −0.1/160.2176634, in `xx yy zz yz xz xy` order; OMat24 is the symmetric 3×3 ASE expansion. Verify finite arrays, full periodicity, nonsingular cells and stress layout. Pressure is −trace/3. This checks serialization and consistency, not a new raw DFT replay or SCF/spin certification. The prior [Ce/Eu/Gd TRAIN audit](../loup_f/rare_earth_train.json) motivates a separate chemistry stratum; stress-square shares use the full Frobenius norm, not model SSE.

Quantiles weight frames equally. `peak_eVA` is the maximum site force norm, `net_eVA` the norm of the total force and `drift_eVA` that norm divided by atom count. For a translationally invariant energy, the unweighted force-component RMSE on **all** sites has lower bound `sqrt(sum(n*drift²)/(3*sum(n)))`; it need not apply to a masked endpoint score. `min_ratio` minimizes distance divided by summed radii over distinct sites. Shortest nonzero self-image distance is reported separately. Flag parent energy deviations only within a TRAIN head, parent and formula with ≥5 frames, above both 0.5 eV/atom and 8 × 1.4826 median absolute deviations from that group's median. High pressure, short bonds and large energies may be physically meaningful.

## Geometry and label comparisons

1. Count recorded raw MIC digests and complete labelled-frame hashes separately. For equal composition and site count compute all species-labelled MIC distances using reciprocal-vector image bounds for skew cells. `signature` means the sorted distances and volume match after rounding to 10⁻⁶ Å and Å³. Homometric structures can collide. `ordered` means identical parsed cell, coordinates and species in original order.
2. Compare increasing-volume pairs up to a ratio of 1.031 whose sorted distances differ by at most 0.200002 Å + 1% of the smaller-volume frame's distance. Enumerate unimodular cell rebasings, separate O(3) rotation/reflection from stretch, align the least abundant species under all candidate translations, then verify a periodic species-preserving bijection and center displacements. `exact` requires maximum displacement ≤2×10⁻⁷ Å and stretch deviation ≤10⁻⁸ (Frobenius). `near` allows RMS ≤0.05 Å, maximum ≤0.1 Å and stretch deviation ≤0.01. A `signature_only` pair failed alignment. The search does not reduce unequal-size supercells. The grouping and tolerance limits matter; a null result does not exclude wider linkage.
3. Among admissible maps, prefer exact then minimum RMS displacement plus strain, independent of labels. Report signed `dE` per atom, component RMS `dF` after permutation and rotation, full-tensor RMS `dS` after rotation. An exact same-head pair is flagged as conflicting if |ΔE| >1 meV/atom or **no** exact map agrees within 10 meV/Å force RMS and 1 meV/Å³ stress RMS together. Across heads report differences only, never classify a conflict: the energy references and DFT settings differ.
4. For same-head links compare ΔE with trapezoidal work on a path linear in fractional sites and aligned cell. `force_work` uses −F·dr for nonaffine motion, `stress_work` uses Vσ:dε for cell motion, both per atom. `residual` is ΔE minus both. Also compare reversed and omitted stress work. A finite-step residual mixes curvature, numerical error and possible label variation; it does not identify a corrupt label. Multiple admissible alignments and repeated parents create dependent comparisons.
