# Dynamic OMat24 TRAIN: how much could substitute for static augmentation?

**Optional TRAIN add-on, separate from G and the primary M3/M5 study.** The [signed release](../../tools/loup_f3r_data/dynamic_release.json) contains 83,971 original OMat24 DFT frames from as many distinct AGMs and trajectories. This analysis uses cached OMat24 TRAIN only ([Barroso-Luque et al.](https://arxiv.org/abs/2410.12771), CC BY 4.0); neither upstream validation/test nor locked labels are inputs. It is not evidence that more dynamics helps a model.

The private directory `/mnt/homes/zwingel/loup-f3r-dynamics-v1` contains `dynamic.xyz` (217,665,482 bytes), `index.csv` (the same ordered fields as the static additions, frame and offset local to this file), `lineage.csv` (local frame to upstream QA ticket, relation, serialized MIC and SCF status), and `release.json`. The source locator is the home-relative raw member path plus literal LMDB key. No coordinates or per-frame labels are redistributed here.

* [Build](../../tools/loup_f3r_data/dynamic_release.py): after G and M5 exclusions, rejoin every ticket to the original approved TRAIN member and raw row SHA-256. Recheck identity, labels and periodic coordinates, then verify every disk frame against the source-derived bytes and serialized geometry. Full 83,971/83,971 rejoins and readbacks passed.
* Independent guard `loup-f3r-dynamics-audit-v1/audit.json` SHA-256 `fbbf8a2958bc1b6f972daa955ff5d8c503cb6a75abbef86e146fe269478767b1` and CPU `read_extxyz_checked` proof `loup-f3r-dynamics-native-v1/native.json` SHA-256 `f08a4fc4c426f8ff0cb837422af091ba2821b0985318fc45eabbfabdf8164fe2` passed. Strict G vocabulary (83 species, no growth), OMat24 head 1 of two, E/F/S present throughout; 31 non-unit weights.
* 49,486 AIMD and 34,485 relaxation frames. The 51,374 new AGMs introduce 50,696 formulas relative to both G and M5; M5 only adds known-parent static rows. The other 32,597 AGMs are exact authorized G static repeats, **not** repetitions of G trajectories. No coordination-number threshold.
* 39,367 quiet frames (at least half the sites below 0.5 eV/Å) and 888 rare high-force endpoints, 814 of them on novel parents. Of the 888, 721 are AIMD (712 at 3000 K) and 167 relaxation. A rare endpoint is a distinct ≥5 eV/Å site incident to a non-H pair at <1 Å or ≤0.8 summed [Cordero radii](https://doi.org/10.1039/B801115J), with pair support <100 among the original first 131,072 OMat TRAIN frames. [Periodic test](../../tools/loup_f_gate1/targeted_contacts.cpp). These describe TRAIN, not development masks.

## Identity census before labels

[Source allow-list](../../tools/loup_f3r_data/sources.json) and [signed census](../../tools/loup_f3r_data/dynamic.json). The 261 retained 241018 HOT/EXPANDED members and five 251210 official TRAIN members were checked against the signed boundary by path **and** digest. No quarantined member or probe was opened. In the five retained members 183 forbidden keys were skipped before decompression; counts below include them only in the raw denominator. The other locked keys are not in the approved members. A release date is not a new independent trajectory.

| TRAIN source | Raw rows | Locked keys | Passed identity | Additional unique UIDs | Additional trajectories |
|---|---:|---:|---:|---:|---:|
| 241018 1000 K NpT | 2,289,816 | 0 | 605,098 | 605,098 | 13,788 |
| 241018 1000 K NVT | 2,307,821 | 0 | 625,277 | 625,277 | 14,187 |
| 241018 3000 K NpT | 327,953 | 0 | 58,433 | 58,433 | 2,285 |
| 241018 3000 K NVT | 287,006 | 0 | 32,254 | 32,254 | 1,379 |
| 241018 rattled relax | 2,402,537 | 0 | 602,979 | 602,979 | 24,085 |
| 251210 1000 K NpT | 211,578 | 49 | 47,492 | 42,947 | 34,381 |
| 251210 1000 K NVT | 201,512 | 49 | 41,881 | 37,006 | 29,462 |
| 251210 3000 K NpT | 60,477 | 26 | 11,706 | 11,317 | 9,426 |
| 251210 3000 K NVT | 78,011 | 22 | 14,471 | 14,206 | 11,830 |
| 251210 rattled relax | 100,543 | 37 | 21,598 | 15,673 | 13,165 |
| **Total** | **8,267,254** | **183** | **2,061,189** | **2,045,190** | **153,988** |

“Additional” counts first occurrences **after identity screening**, 241018 first. There are 15,999 repeated eligible UIDs. Do not extrapolate this duplicate rate to denied or unavailable rows. Distinct trajectories collapse to 145,823 AGMs; 2,133 ambiguous parents are quarantined. One UID-ranked frame per remaining parent fixes the sample before checking E/F/S. A rejected frame has no runner-up. The cap prevents multiple accepted steps from a trajectory or multiple trajectories from the same parent. The count is conservative, not the maximum obtainable by trying every step.

- **55,684 repeat nominees** match an authorized G static AGM, its reduced formula, size and prototype lineage. This excludes G's existing dynamic parents.
- **88,006 novel nominees** have neither parent nor reduced formula in G. The scale boundary disallows new protected shape or prototype reach. An anonymous stoichiometry is not a crystallographic prototype; a label stem and an AGM tag are provenance checks, not a new symmetry determination. Unknown or conflicting lineage cannot certify novelty. Novel here never means unseen by all public models or absent from every historical TRAIN candidate.

These are pre-overlay, pre-quality **ceilings**, not usable additions. The [boundary](../../tools/loup_f3r_data/scale_boundary.py) controls this distinct scale investigation; it does not retroactively grant any admission under the earlier evaluation-history rules.

## What survives quality screening?

The [public Alexandria supplement](../../tools/loup_f3r_data/scale_public.json) ([Cavignac et al.](https://doi.org/10.1088/2515-7639/ae6620), CC BY 4.0) mapped 24,620 of the 24,621 residual public benchmark IDs. Of 23,442 supplement formulas, 15,329 are new denials. Before opening candidate labels the signed overlay removed another 243 repeats and 229 novel parents, leaving 55,441 and 87,777 respectively. All 214,722 benchmark IDs are blocked directly; the missing ID has no recovered formula, so **indirect formula overlap with that ID is unknown**. This additional veto governs additions; it does not clean existing G.

The [TRAIN quality check](../../tools/loup_f3r_data/dynamic_qa.py) revalidates each selected member, key, compressed-row digest and identity. G checks use the frozen TRAIN ledger, including six dropped rows as conservative vetoes. A species-count or size mismatch precludes a fingerprint collision, so only matching compositions and site counts require a seek to the signed XYZ coordinates. The primary key is species-labelled minimum-image pair distances at 10⁻⁶ Å with periodic cell volume. The serialized-position checks also use wrapped Cartesian and fractional grid fingerprints. Candidate keys cover both raw and round-tripped coordinates. No claim is made about arbitrarily distorted near neighbours, supercells or trajectories without shared provenance.

Use the OMat24 ASE convention: total eV, forces eV/Å, tensile eV/Å³ stress in `xx yy zz yz xz xy` order expanded into a symmetric matrix. No sign change, energy shift, force correction, label rounding or trajectory interpolation. Require finite values, full periodicity, volume per atom 3–120 Å³, maximum reciprocal norm ≤1 Å⁻¹, intersite MIC ≥0.75 Å, energy per atom [−30, 5] eV, peak site norm ≤50 eV/Å and maximum absolute stress component ≤2 eV/Å³. The **mean force vector norm** must be ≤0.001 eV/Å, stricter than <0.01. Weight follows the G rule `min(1,(35/peak)^1.5)` (one at zero). Explicit failed electronic-convergence flags are vetoes; absence of a positive SCF flag is unknown, not proof of convergence or evidence of failure. Ionic relaxation progress is not electronic convergence. The private checks do not replace independent QA for any admission.

**83,971 private tickets; the census alone does not grant admission.** Among 143,218 post-overlay candidates, first vetoes were 73 invalid cells, 124 short contacts, 145 E/F/S bounds failures and **58,905 force-drift failures**, all of the latter in AIMD. This strongly selects the surviving AIMD sample. The G check covered 72,748 matching serialized frames. No remaining G or cross-ticket fingerprint collision was found. All retained rows round-trip exactly in E/F/S and have identical raw and serialized MIC keys. Maximum retained drift was 0.00099999742 eV/Å. All 83,971 have **unknown SCF status** under the explicit electronic flag rule; requiring affirmative per-row SCF evidence would leave zero. See the [signed QA receipt](../../tools/loup_f3r_data/dynamic_qa.json) for edition, chemistry and first-veto counts.

| Source | Repeat | Novel | Sites | Low sites | High sites |
|---|---:|---:|---:|---:|---:|
| 1000 K NpT | 9,014 | 8,639 | 232,417 | 93,318 | 129 |
| 1000 K NVT | 8,990 | 7,600 | 218,742 | 84,486 | 146 |
| 3000 K NpT | 6 | 7,050 | 503,905 | 90,129 | 5,587 |
| 3000 K NVT | 3 | 8,184 | 594,727 | 103,191 | 4,625 |
| Rattled relax | 14,584 | 19,901 | 379,648 | 297,896 | 1,829 |
| **Total** | **32,597** | **51,374** | **1,929,439** | **669,020** | **12,316** |

Low/high mean site force norm <0.5 / ≥5 eV/Å. Across 80 elements only one ticket contains Xe. The separate **novel** track covers 50,696 formulas, 1,461,044 sites, 401,624 low and 11,377 high. It includes all 9,936 tickets with 65–120 sites. These new parents cannot serve as same-AGM swaps. Only 4,430 repeats come within ±5% volume per atom of a G static row for the same parent; this is a reference count, not the support in the new additions.

## Distinct questions for a mixed arm

**Same-parent comparison.** Consider only approved repeats. Require identical AGM, formula and site count, hence identical elemental multiplicities (not necessarily identical atom order). Compare `add3` and the *incremental* `add5` separately; M5 contains both. The union counts one ticket per AGM, not two if both blocks contain viable counterparts. Veto collisions against the *entire* static pool, including potential outgoing rows. Within each scope take the smallest absolute fractional volume-per-atom difference, breaking ties by static slot. The ±5% diagnostic constrains dynamic/static volume per atom to [0.95, 1.05]; the unrestricted one drops only this volume constraint. Neither controls for the force distribution.

The [signed static join](../../tools/loup_f3r_data/dynamic_match.json) checked all 2,980,839 additions, including 89,382 with matching composition and size requiring full serialized fingerprints. No raw or serialized alias removed a ticket. Support is **sparse**: only 3,389 of the 980,839 `add3` slots support same-parent ±5% swaps. Of the 9,156 union matches at ±5%, only **one** is from 3000 K. The high-force tail shrinks even under the volume constraint.

| Scope | V/atom | AGMs | Sites | Static low → dynamic low | Static high → dynamic high | Incoming 1000 K / 3000 K / relax |
|---|---|---:|---:|---:|---:|---:|
| add3 | Any | 22,879 | 328,710 | 23,457 → 188,679 | 67,884 → 640 | 12,623 / 5 / 10,251 |
| add3 | ±5% | 3,389 | 46,168 | 2,444 → 27,629 | 9,200 → 116 | 1,754 / 1 / 1,634 |
| add5 | Any | 32,423 | 463,562 | 30,057 → 265,943 | 100,491 → 895 | 17,891 / 5 / 14,527 |
| add5 | ±5% | 6,549 | 89,293 | 4,298 → 52,541 | 18,486 → 171 | 3,518 / 0 / 3,031 |
| Union | Any | 32,517 | 465,854 | 25,674 → 266,684 | 108,298 → 912 | 17,951 / 7 / 14,559 |
| Union | ±5% | 9,156 | 125,121 | 6,141 → 74,017 | 26,030 → 253 | 4,878 / 1 / 4,277 |

The two blocks share 22,785 possible AGMs (782 at ±5%). These are separate diagnostic projections, not two disjoint supplies.

**D3 exact-size feasibility.** This distinct design is allowed to change chemistry. Preserve every G frame, both heads, the protected tail and the M3 sampler, seed and draw order. Only `add3` ordinals can change. Within each exact site count, rank incoming rows novel first, then by SHA-256 of `loup-f3r-D3-size-v1:incoming:` + UID. Independently rank the static alternatives by SHA-256 of `loup-f3r-D3-size-v1:outgoing:` + UID. Pair in order up to the smaller group size. No label, density, temperature, element, coordination, exposure or parent-prevalence ranking. No replacement is repeated and all other slots remain unchanged. Identical counts and ordinal sizes preserve atoms for the same draws, **not** edge counts, stress/force distributions or wall time. This is a feasibility calculation, not a D3 dataset or a reported fit.

**D3 was not adopted or materialized.** [Exact feasibility](../../tools/loup_f3r_data/dynamic_size.json): 48,590 replacements (16,027 novel, 32,563 repeats) exclude 35,381 rows, including 35,347 novel AGMs. No `add3` system has 2–9 sites or >64 sites. Novel support is 8,407 at 1000 K, 180 at 3000 K and 7,440 relaxations; repeats are 17,983 at 1000 K and 14,580 relaxations. Across 700,465 replaced sites, low sites would rise from 48,446 to 397,532 (+349,086), high sites fall from 152,427 to 1,511 (−150,916). Relative to exact-parent `add3` without the volume band, dropping the parent constraint adds 25,711 potential matches.

## X3: separate full-tranche companion, not part of the primary study

**Question:** At fixed available frame count and fixed draw ordinals, what is the value of the complete optional tranche instead of the same number of static additions? This is not a test isolating chemistry, volume, size or dynamics. No G frame is removed. [M3/M5](SCALE_E24.md) and their training and evaluation inputs are unchanged.

The [X3 manifest](../../tools/loup_f3r_data/dynamic_x3.json), SHA-256 `5616580e35f42fc32c7b96458a58e2412764d632c0dc18a18b5970cd4e68d0af`, commits five ordered segments in `/mnt/homes/zwingel/loup-f3r-x3-v1`. The 759-byte `index.csv` describes segments, **not** per-frame metadata. `start` is a zero-based ordinal within its head, `source` is home-relative, `source_frame` is zero throughout. Per-frame metadata comes from the signed scale and dynamics ledgers; the protected block follows the final M5 addition in the scale ledger, not directly after `add3`. The only copied XYZ bytes are the 1,584,246,934-byte prefix, verified byte-for-byte; the other four paths are links to immutable files.

| Head | File in load order | Start | Frames |
|---|---|---:|---:|
| MatPES | `matpes.xyz` | 0 | 315,276 |
| OMat24 | `ordinary.xyz` | 0 | 1,474,560 |
| OMat24 | `add3_prefix.xyz` | 1,474,560 | 896,868 |
| OMat24 | `dynamic.xyz` | 2,371,428 | 83,971 |
| OMat24 | `protected.xyz` | 2,455,399 | 229,325 |

Only the last 83,971 hashed `add3` rows are displaced, in favor of the entire independently checked `dynamic.xyz` in its existing order. The outgoing static rows comprise 25,137 / 29,818 / 29,016 at 300 / 500 / 1000 K. The incoming parents comprise 51,374 new AGMs and 32,597 G repeats. Of the repeats, 9,718 had G only in M3, 20,938 also have a retained `add3` row and 1,941 occur in the displaced set. This last number is an overlap of sets, **not** per-slot parent matches. No new parent was selected using performance or exposure.

| Available support | M3 | X3 | X3 − M3 |
|---|---:|---:|---:|
| Frames | 3,000,000 | 3,000,000 | 0 |
| Sites | 40,031,043 | 40,803,508 | +772,465 |
| Low sites | 4,309,410 | 4,898,730 | +589,320 |
| High sites | 7,990,745 | 7,750,815 | −239,930 |
| OMat24 parents | 1,698,543 | 1,749,917 | +51,374 |
| OMat24 trajectories | 65,536 | 149,507 | +83,971 |

The exchanged blocks have 1,092 → 39,367 quiet frames and 1,220 → 31 non-unit weights. OMat24 parents with one / two / at least three available rows change from 715,518 / 980,003 / 3,022 to 839,024 / 887,137 / 23,756. The 50,696 new formulas enter without removing any G chemistry.

**Design expectation, not realized training.** Keep M3's draws: every epoch all 315,276 base MatPES plus 65,536 low replay, 438,439 of 2,455,399 ordinary OMat24 rows without replacement and all 229,325 protected rows. The new dynamic rows are ordinary, not protected. For a uniform draw fraction `p = 438439/2455399`, each has `24p = 4.28547` expected visits and `1−(1−p)^24` probability of at least one visit assuming independent epochs. This yields about 359,855 new dynamic presentations across 83,223 distinct frames, in addition to the unchanged 1,572,864 protected trajectory presentations. Expected changes in presented sites / low / high are +3,310,375 / +2,525,513 / −1,028,213. Check actual native draw and low-replay ordinals against M3 before training; changed UIDs, atoms, edges and elapsed time are not equal-work guarantees.

**Native CPU replay, 24 epochs.** The independent X3 guard `loup-f3r-x3-audit-v1/audit.json` (`3e54488732dbe2144fe22199a5069ccbb66bd5634c46843790061b9098885857`) passed. The signed `loup-f3r-x3-e24/prepared.json` (`3f81fb8c4bb746c3758296118ffc3926abea15b05338df2835cff082a77f3bff`) binds the same X3 manifest to the native replay and `substitutions.csv`. Changes below are **presentations**, not available pool counts or completed optimizer work. At identical frame ordinals, low-force exposure increases while exposure to rare compressed high-force endpoints decreases.

| Seed | Substitutions | Distinct new rows | Δ atoms | Δ low | Δ high | Δ rare endpoints |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 358,879 | 83,226 | +3,336,119 | +2,519,676 | −1,025,058 | −125,011 |
| 43 | 360,452 | 83,250 | +3,316,288 | +2,535,191 | −1,031,071 | −127,249 |
| 44 | 359,074 | 83,237 | +3,298,913 | +2,516,234 | −1,026,156 | −125,415 |

## Private replay

Authorized NFS workstation only, from this checkout on the pinned `prepare_million.py` stack. Use fresh private destination names; no downloads, GPU, tests or training. The seed prefix is `loup-f3r-mixed-dynamics-v1:`; minimize SHA-256 of prefix + UTF-8 UID, then member and numeric key. Membership tables and per-frame results stay private. The public JSON files contain counts and SHA-256 commitments, not structures or individual labels.

```bash
set -euo pipefail
umask 077
ulimit -c 0
C=/mnt/homes/zwingel
P=$C/environments/mace_cueq_latest/bin/python
D=tools/loup_f3r_data
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/cache" PYTHONPATH="$C/loup-f-qualify/Prototype/site"
B=670bdbbcdec803feb0224dcb5407b76598813792a90c9aed0598e6ea41b82456
O=3e9a5a7623232b9b1a74cba08dad20c09adda86becde883cfc3d6ecfea83cae6
I=be8e6a485949cd86a7543284de314ab3ffe2cc557a5a890ca772a17d8ad003dd
J=4110be5d8ff1ffd08d0e3b75ff8975d95f75595ae92fab08189a8912e125e5c6
S=01921f9c832127c7b571b2e17a80918923cd874a47fb3347f06aef07f5e467be
A=$C/loup-f3r-mixed-index-v1
nice -n 10 "$P" -B "$D/dynamic.py" "$B" "$A" --workers 6
Q=$C/loup-f3r-mixed-check-v3
nice -n 10 "$P" -B "$D/dynamic_qa.py" "$A" "$I" "$O" "$Q" --workers 6
M=$C/loup-f3r-mixed-matches-v1
T=774541e51211da67969503d30fc04c01b4f4ea9f173b53456f6150bdb455b9a2
nice -n 10 "$P" -B "$D/dynamic_match.py" "$Q" "$J" "$S" "$T" "$M"
H=3dea78fdacdd19ee688edb09e5d8046d1187514ee92d6b4007cb913fde8b445d
R=a5d608eead0ff1c10373c15b688551283455a0bcde1a43fede22fd1e7aa61912
# Publication refuses an existing destination; do not overwrite the signed release.
nice -n 10 "$P" -B "$D/dynamic_release.py" "$Q" "$M" "$H" --workers 6
nice -n 10 "$P" -B "$D/dynamic_size.py" "$R" "$C/loup-f3r-mixed-size-v1"
# Only with both independent dynamics proofs and the signed primary audit.
nice -n 10 "$P" -B "$D/dynamic_x3.py"
```

`$A/inventory.json` hashes the identity-only `nominees.csv`. `$Q/qa.json` hashes the private exclusion lists: `tickets.csv` SHA-256 `09fd726a4a636a5131d1ba195a25326e2f49fd5088d21a02e6d75f0d247aa3ec`, `novel.csv` SHA-256 `eafefda48dbf876f556b7d2b591b453d642d48606af59d5aa6616ccfa524f9db`. The latter is a **subset**, never a second independent dose.
