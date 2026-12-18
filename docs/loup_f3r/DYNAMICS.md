# Dynamic OMat24 TRAIN: how much could substitute for static augmentation?

**Exclusion inventory, not a dataset.** No dynamic frame is admitted to any training pool. No change to G, the static scaling controls, or the evaluation boundary. This analysis uses cached OMat24 TRAIN only ([Barroso-Luque et al.](https://arxiv.org/abs/2410.12771), CC BY 4.0); neither upstream validation/test nor locked labels are inputs. It is not evidence that more dynamics helps a model.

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

**83,971 private tickets, zero admissions.** Among 143,218 post-overlay candidates, first vetoes were 73 invalid cells, 124 short contacts, 145 E/F/S bounds failures and **58,905 force-drift failures**, all of the latter in AIMD. This strongly selects the surviving AIMD sample. The G check covered 72,748 matching serialized frames. No remaining G or cross-ticket fingerprint collision was found. All retained rows round-trip exactly in E/F/S and have identical raw and serialized MIC keys. Maximum retained drift was 0.00099999742 eV/Å. All 83,971 have **unknown SCF status** under the explicit electronic flag rule; requiring affirmative per-row SCF evidence would leave zero. See the [signed QA receipt](../../tools/loup_f3r_data/dynamic_qa.json) for edition, chemistry and first-veto counts.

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
```

`$A/inventory.json` hashes the identity-only `nominees.csv`. `$Q/qa.json` hashes the private exclusion lists: `tickets.csv` SHA-256 `09fd726a4a636a5131d1ba195a25326e2f49fd5088d21a02e6d75f0d247aa3ec`, `novel.csv` SHA-256 `eafefda48dbf876f556b7d2b591b453d642d48606af59d5aa6616ccfa524f9db`. The latter is a **subset**, never a second independent dose.
