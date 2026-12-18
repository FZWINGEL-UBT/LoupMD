# What is allowed to change in the scale study?

**Density, not chemistry.** G is the signed 2,019,161-frame [curated control](CURATION.md). The static experiment adds 980,839 OMat24 frames for 3M, then 2,000,000 more for 5M. It preserves all G frame identities, labels, weights and their relative order. No new parent, reduced formula, cell size (atom count), AGM tag or prototype stem is authorized for those additions. This does **not** make G or either enlarged corpus globally disjoint from historical evaluation. [OMat24](https://arxiv.org/abs/2410.12771), Barroso-Luque et al., CC BY 4.0, official 241018 TRAIN only for these additions. MatPES PBE stays frozen.

## Boundary, then additive veto

The [primary receipt](scale_boundary.json) commits to a private, pre-label `parents.csv` and `hard.json`. These are **not** a rerun of an all-history novelty test. Merely having been considered for a TRAIN-only alternative does not make an otherwise valid interpolation a holdout. Evaluation and query histories do: the signed records cover development and monitoring (including long120), archived diagnostic identities, committee/query pools, reserves, pressure/physics and benchmark controls, prior TRAIN-as-probe selections, removed parents and independent exclusions. UID, parent, trajectory and formula exclusions apply across heads. Rejecting the complete reduced composition also protects any exact species-preserving geometry of a withheld composition even when coordinates are unavailable.

- Preserve the independent lock's 2,100 key exclusions and 254 non-seen prototype stems. Reject whole quarantined and probe members by member name and digest. On the separate prospective track the five screened 251210 TRAIN members retain all 183 forbidden keys; these are not opened for labels. No unresolved locked prototype was accepted. The 28 conditional MatPES certificates and their six shapes do not authorize any MatPES change.
- For ordinary DEV, a stem or anonymous ratio alone is not a geometry match. G already shares prototypes with DEV. Interpolation only repeats *the same* G parent, formula, size, stem and tag. New coverage in the separate prospective partition must not introduce protected stems/tags or previously unrepresented shapes of unannotated cases. This is not a claim of prototype-disjoint evaluation.
- Of 1,633,007 static G parents, the first veto removes 26,053 by identity and a further 191,237 by formula. Every surviving authorization was rejoined to the signed G ledger. The 1,408 historical metadata sidecars yield **6,954,990 provisional key slots**, not usable additions: same parent and atom count, peak ≤50 eV/Å, excluding 1,638,349 active static keys, before final lineage, quality, geometry, uniqueness and overlay checks.
- The [public supplement](../../tools/loup_f3r_data/scale_public.json) ([Cavignac et al.](https://doi.org/10.1088/2515-7639/ae6620), CC BY 4.0) is strictly additive. All 214,722 benchmark IDs were already blocked. Beyond 190,101 IDs with prior formula metadata, 24,620 more map to 23,442 formulas. All 507 active G rows for the 295 recovered parents agree, as do the 2,563 prior-ID rows. The [overlay](scale_overlay.json) adds 15,329 formula denials, excludes 8,868 previously authorized static parents and leaves 1,406,849. The remaining ID `agm002135948` is blocked, absent from G and not mapped in the retained static census or identity projection. **Its formula is unknown.** No universal benchmark formula-disjointness claim follows. G itself is not purged again.

## Independent proof and replay

The [independent receipt](scale_audit.json) binds release `cf9e3c0c…` to proof `e7769764…`. Both tiers pass without a new parent or formula, with **zero** raw-versus-reparsed MIC discrepancies or signature collisions. All 30 selected archive checks agree in species, PBC, cell, UID, energy, forces, stress axes/sign and weight. Maximum residual after subtracting integer image translations: 5.33 × 10⁻¹⁵ Å.

| Tier | Added frames | Added sites | Distinct repeated parents | Distinct repeated formulas |
|---|---:|---:|---:|---:|
| 3M | 980,839 | 13,508,115 | 980,839 | 769,670 |
| 5M | 2,980,839 | 41,013,133 | 1,400,345 | 1,041,912 |

3M adds a single observation per selected parent. For 5M the additional counts per parent are one (9,508 parents), two (1,201,180), or three (189,657). The 3M additions are a prefix, not independent observations from a second draw.

The producer must pass a separate admission check on the **published bytes**, not just on candidate counts. Read `scale_boundary.json` and `scale_overlay.json` here for the private manifest digests. Private files are directly below the approved workstation home, under `loup-f3r-scale-boundary-v1`, `loup-f3r-scale-overlay-v1`, `loup-f3r-scale-v1` and `loup-f3r-scale-audit-v1`. Do not replace an existing release. No raw XYZ or protected per-row identities belong in Git.

Use the existing pinned `prepare_million.py` CPU environment, with the original TRAIN cache mounted, project sources on the import path and a **fresh private build directory separate from the source directory**. Use CPU-only single-threaded BLAS; the main proof uses at most three helper threads. Set `D` to the absolute `tools/loup_f3r_data` directory and `P` to the pinned Python. The publisher runs only once on an empty destination. Consumers load `scale_boundary.load(C, boundary_sha256)` or `scale_boundary.prospective(C, boundary_sha256)` and apply `scale_overlay.load_overlay(overlay_sha256)` in addition. They must still verify member, key, UID, trajectory and geometry, not treat the parent ledger as authorization of a frame.

```bash
set -eu
umask 077
C=/mnt/homes/zwingel
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$C/loup-f-qualify/Prototype/site"
"$P" -B "$D/scale_keys.test.py"
"$P" -B "$D/scale_overlay.test.py"
"$P" -B "$D/scale_keys.py" .
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "$D/scale_validate.cpp" -lcrypto -o scale_validate.so
"$P" -B "$D/scale_body.py"
"$P" -B "$D/scale_validate.test.py"
"$P" -B "$D/scale_validate.py" "$MANIFEST_SHA" "$ACTIVE_SHA"
```

`ACTIVE_SHA` is the emitted `active.json` digest, binding a local parser binary, G bytes and private serialized signatures; `MANIFEST_SHA` comes independently from the producer. The checker verifies original and expanded indices, complete non-overlapping byte spans, hash and order of both G heads, origin, parent lineage, dose, label bounds, force thresholds, drift, cell and pair distances, stress symmetry and weight. It checks every addition against prior and within-release raw and re-parsed species-labelled minimum-image distance signatures plus volume (10⁻⁶ Å and Å³). A match vetoes; a rounded fingerprint is neither a proof of crystallographic equivalence nor a screen for arbitrary near neighbours, supercells or electronic states.

The independent archive spot check only reopens selected new static TRAIN records. Per temperature and added slice, it takes peak-force extrema, a hash-ranked control and, where present, hash-ranked low (<0.5) and downweighted (>35 eV/Å) examples. Minimum peak is **not** a relaxation trajectory. Require exact UID, species order, full PBC, cell, total energy, forces, ASE stress including sign and off-diagonal axes, and the original nine-significant-digit weight rule. Positions may differ only by integer lattice translations to <10⁻¹⁰ Å. Full-supply DFT convergence is not inferred from these checks.

## Optional dynamic tranche (not 3M or 5M)

The [independent dynamic receipt](scale_dynamic_audit.json) approves 83,971 distinct trajectories and parents: 32,597 exact static G parent repeats and 51,374 new parents. It covers 1,929,439 sites, including 669,020 below 0.5 eV/Å and 12,316 at or above 5 eV/Å. There are 9,936 cells above 64 sites. No ticket was lost to the M5 alias check.

The [dynamics inventory](DYNAMICS.md) nominates **one** observation per unambiguous parent before label QA, not multiple steps from a trajectory. Keep two distinct descriptions: `repeat` requires the exact static G tuple and no prior G dynamic parent; `novel` requires both parent and formula absent from G and no new protected lineage exposure. Neither is an authorization to change the static campaign.

The separate audit joins each released frame back to its signed nominee, QA ticket and source allow-list and rechecks the boundary, public overlay, lock keys, trajectory/step, ordinal and payload. It checks every ticket surviving the signed alias veto, re-parses the emitted cells (up to 120 sites), and intersects raw and re-parsed signatures with both representations of the primary corpus. It uses no additional archive access. Unknown SCF is **not** an affirmative convergence check. From the same private build directory and retained primary proof:

```bash
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "$D/scale_dynamic.cpp" -lcrypto -o scale_dynamic.so
"$P" -B "$D/scale_dynamic.test.py"
"$P" -B "$D/scale_dynamic_audit.py" "$DYNAMIC_RELEASE_SHA" "$PRIMARY_PROOF_SHA"
```

## X3: exactly which positions changed?

The separate [X3 proof](scale_x3_audit.json) composes the two signed inputs. In zero-based OMat24 order it replaces only `[2,371,428, 2,455,399)`: the final 83,971 hashed-parent positions of M3's `add3.xyz`, not the final positions of OMat24. It retains all 896,868 earlier static additions, then inserts the entire approved dynamic tranche in signed order. Ordinary and protected G blocks, the MatPES head and all retained weights are byte-identical. The receipt gives ordered OMat24 UID commitments (one UID plus LF per record) and little-endian float32 weight commitments for native readback.

| At 3,000,000 frames | M3 | X3 | Change |
|---|---:|---:|---:|
| Sites | 40,031,043 | 40,803,508 | +772,465 |
| Sites below 0.5 eV/Å | 4,309,410 | 4,898,730 | +589,320 |
| Sites at least 5 eV/Å | 7,990,745 | 7,750,815 | −239,930 |

Compared with G and M3, X3 adds 51,374 parents and 50,696 reduced formulas, losing none. The denominator for pair coverage is **the 83 elements present in G's OMat24 head**, not all elements in the periodic table, a union with MatPES or just the incoming tranche. The proof records `G_omat_elements=83`, `G_omat_ordered_copresence=6277` and `new_ordered_copresence=0`. Both M3 and X3 therefore cover 6,277 of 83² = 6,889 possible ordered combinations. This is the union of each formula's element set crossed with itself, including diagonal combinations. **Zero gain in co-presence does not imply zero gain in local environments:** no distances, coordination, multiplicity or temperature enter this count.

No X3 addition shares a formula with the 3,584 long120 panel identities. This says nothing about overlap inherited through G. The private `new_formulas.txt` lists only newly represented TRAIN formulas, not panel IDs.

This compares equal frame counts, not equal sites, force populations, chemistry, or processing time. It does not isolate a causal dynamics effect or establish novelty beyond the stated comparison. To repeat the X3 check against a fresh destination use `"$P" -B "$D/scale_x3.test.py"` then `"$P" -B "$D/scale_x3_audit.py" "$X3_MANIFEST_SHA"` after both parent proofs. None of these checks changes either primary arm.
