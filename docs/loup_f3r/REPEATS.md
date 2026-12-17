# Can existing OMat24 TRAIN parents take G to three million?

**Not under the current acquisition contract.** [Guarded G](CURATION.md) has 2,019,161 frames. Three million requires **980,839 more**. The [full source census](../../tools/loup_f3r_data/sources.json) found **263** same-parent candidates across 98 previously represented static parents and 96 stems, not new chemical coverage. Even if every candidate passed a new release review, that would leave **980,576** frames missing. No candidate is released here.

## Two different questions

1. **Are there more nominal snapshots?** The [metadata join](../../tools/loup_f3r_data/repeats.py) binds the ordered OMat24 UID/parent stream to G’s digest, including the final diverse65 block. Only the four static blocks can authorize static augmentation. It then joins the retained [241018 TRAIN census](../../tools/loup_f_gate1/million_data/census.py) to those parent IDs and removes the exact shard/key of every active static record. A different key need not be a different UID, geometry, conformer or magnetic state.
2. **How many passed the separate full history and raw checks?** Reuse the published [source screen](../../tools/loup_f3r_data/sources.py), not another archive read. It disallowed overlaps with the non-TRAIN inventory, queried records, prior arms and indexed pools, as well as missing prototype evidence and cross-size formula ambiguity. It checked the source identity, periodic geometry fingerprints, arrays, cell, contacts, stress and force bounds. Of the 263 candidates, 68/126/69 came from static 300/500/1,000 K shards. None came from the scanned MD/relaxation prefixes or larger cells. There were 261 frames with a force norm ≥5 eV/Å, 65 ≥35, and 379 historical rare endpoints. This is a skewed augmentation option, not broad new support. The independent census’s 59 unique representatives are a separate quantity; adding those too would still leave 980,517 frames missing.

## Static TRAIN metadata accounting

The [join receipt](../../tools/loup_f3r_data/repeats.json) counts **keys**, not certified structures. The static sidecars retain parent number, sorted species, key and force peak after a 2–64 site prefilter. They omit full UIDs, prototype labels, raw cell/positions, magnetic state and most DFT data. The active parent annotation is a necessary consistency check, **not** evidence that another key has that same annotation.

| Stage | Keys remaining |
|---|---:|
| Static TRAIN records named by source manifests | 11,319,164 |
| Indexed after original prefilter | 11,263,274 |
| AGM parent in G’s static blocks | 9,728,196 |
| Remove 1,638,349 active static keys | 8,089,847 |
| Remove 45,497 above 50 eV/Å | 8,044,350 |
| Remove 415,082 with unresolved lineage, formula or site-count ambiguity | **7,629,268** |

Before any historical screen these keys span 1,542,177 existing parents. The ceiling is not a forecast of additive independent structures. In particular, 5,453,207 keys already have a ≥5 eV/Å peak.

### Which checks remove the headroom?

These are **first-hit** counts under the current exclusion rules where the metadata permit a join. Start from the 7,629,268-key ceiling. The parent’s existing formula, stem and tag are necessary conditions for same-lineage reuse; changed or unknown candidate annotations never establish eligibility. The 1,408 shards cover 1,633,007 static TRAIN parents. Unresolved rows below are *not* passed candidates.

| Cumulative metadata screen | Keys still unresolved | Parents still unresolved |
|---|---:|---:|
| Initial sidecar ceiling | 7,629,268 | 1,542,177 |
| Reservations, lock and conditional metadata, pressure/harmonic probes | 10,707 | 2,669 |
| Additional panel identities and available prototype metadata | 4,594 | 1,247 |
| Queried/committee and historical acquisition cohorts | 4,192 | 1,133 |
| Pre-purge MatPES formula and anonymous shapes | 679 | 236 |
| Alternate and retired TRAIN arms | 390 | 139 |
| Prior pool indices and diverse65 TRAIN trajectories | 390 | 139 |

* The first group combines the long120 reservations, independent lock records and conditional exclusions, thermal reserve, pressure/hull and harmonic ledgers. In that group 11,638 keys first hit parent, 574,973 formula, 6,167,969 prototype stem or tag, and 863,981 anonymous stoichiometry. The anonymous-shape check includes the shapes of the reserved formulas, as in the source screen’s [`phonondb_pairs.boundary`](../../tools/loup_f_gate1/phonondb_pairs.py) and `protect_history`. **A shape match is not a prototype or duplicate proof.** Even before accounting for other vetoes, reserved shapes intersect 7,617,992 keys. Parent and formula alone would be a very different boundary.
* The panel step uses the full cached `hold` identities, not the original generator’s reduced `denied` set: both heads of internal validation, long120, balance, context, MP, capacity, overlap and experts. Queried cohorts include fresh53, candidates61b and the hot67 and coverage104 arms. Treat these as exclusions, not unused TRAIN supply.
* Many vetoes overlap. Independently of order, alternate arms intersect 2,617,120 keys by parent and 7,609,549 by stem/tag. Yet they remove only 289 additional keys in this order. The pre-purge MatPES shape overlap is 7,627,917 by itself; its formula and shape checks remove 3,513 more after reservations, panel and query checks. The receipt includes separate overlapping and first-hit tables; do not sum overlapping counts. **Even before the purely historical TRAIN screens, there is no million-row margin under the protected-family rules.**
* The 390 metadata rows cannot be turned into a release by assuming the difference from 263 is a single rejection reason. The sidecars lack raw geometry and UID checks, the rest of the 166-file historical inventory, probe/official screen identities and the TRAIN-as-validation slices. The 263 figure comes from the separately signed, full raw screen, not an accepted subset identified by this join. Its scope predates any later campaign-specific queries. Retain the [matched-gap](TRAIN_GAP_E24.md) TRAIN probes in any updated review.

## Decision boundary

A historical TRAIN encounter is not itself evaluation leakage. Conversely, an active TRAIN identity can also have been queried, used as validation or inspected in a diagnostic. Agreement with a known TRAIN parent is **not** certification that the parent was TRAIN-only. Do not waive identity, trajectory, formula, prototype, unknown-shape, quarantine, probe or reserve checks to meet a size target. A key passing a partial join remains unknown. No new TRAIN, DEV, internal validation, upstream evaluation or locked label file was read by this diagnostic.

Before any append, require independently reviewable per-key provenance, retained all-history denials (including prior TRAIN-as-validation and subsequently scored probes), raw TRAIN E/F/S and geometry checks, identity and duplicate closure against G and each other, and a new signed membership and exposure audit. The source receipt is aggregate-only, not an allow-list. A genuine three-million release needs additional compatible and cleared sources; repeating existing draws is extra exposure, not a larger dataset.

## CPU reproduction

Use the previously prepared million-data Python environment and local cached ledgers with the published G and source receipts. No download or raw database access. The restricted unpickler accepts only builtin census objects. Each sidecar must reference its signed TRAIN shard, temperatures must reproduce the archived totals, and all G static keys must match their parent. `pins.sidecars` hashes the ordered `name SHA256\n` list (LMDB shard name, sidecar digest). It is a replay pin, not independent authentication of how prefiltering was originally performed.

```sh
C=/mnt/homes/zwingel
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$C/loup-f-qualify/Prototype/site TMPDIR=$C/loup-f3r-integrity XDG_CACHE_HOME=$C/loup-f3r-integrity
nice -n 10 "$C/environments/mace_cueq_latest/bin/python" -B tools/loup_f3r_data/repeats.py "$C/loup-f3r-integrity/repeats-replay.json"
```

[OMat24](https://arxiv.org/abs/2410.12771), Barroso-Luque et al., CC BY 4.0. No structures redistributed.
