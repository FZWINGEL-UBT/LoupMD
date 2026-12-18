# V42 scale v1: nested static OMat24 TRAIN

## Protocol fixed before training

[Original G study](CURATED_E24.md) · [Native draw replay](../../tools/loup_f3r_screen/scale_draw.cpp) · [Release and capacity checks](../../tools/loup_f3r_screen/scale_preflight.py) · [Launcher and audit](../../tools/loup_f3r_screen/scale.py)

**Question:** At fixed optimizer work, does presenting more distinct static DFT configurations of already represented OMat24 parents improve the terminal V42 EMA? Primary contrast: 5,000,000 available frames (M5) minus the signed 2,019,161-frame G control. Secondary: M3 (3,000,000) minus G and M5 minus M3. No new parents, formulas, dynamics records, weighting intervention or architecture. Use only separately admitted 241018 TRAIN additions. Never use development scores or locked labels to choose the corpus, seed, epoch or learning policy.

| Arm | MatPES | Old ordinary OMat | New ordinary OMat | Protected OMat | Expected visits / ordinary frame at E24 |
|---|---:|---:|---:|---:|---:|
| G | 315,276 | 1,474,560 | 0 | 229,325 | 7.136 |
| M3 | 315,276 | 1,474,560 | 980,839 | 229,325 | 4.285 |
| M5 | 315,276 | 1,474,560 | 2,980,839 | 229,325 | 2.362 |

M3 is a prefix of the additions to M5, not a prefix of the full sampled stream. File order is `matpes.xyz`, `ordinary.xyz`, `add3.xyz`, then `add5.xyz` for M5 only, then `protected.xyz`. In each epoch present every base MatPES row, replay 65,536 among the 132,598 low-eligible MatPES rows, protect the same 229,325 OMat rows and sample 438,439 ordinary OMat rows without replacement. This includes **65,536 existing trajectory frames per epoch** inside the protected suffix, not an enlarged trajectory pool. The six-row MatPES exclusion remains in force.

### Pairing and clocks

* Reuse G from `35a3edcf82`, not a rerun or the earlier unguarded P. Load the signed `G-SEED/epoch-0.loupf` before each new fit, using the same angular build `fe1c4d6c62a9da08246b85798f6c6236d0ad9bad`, GPU UUID and driver as G. Seed 42: trillian, M5 then M3; 43: leto, M3 then M5; 44: leeloo, M5 then M3. G is historical, not interleaved.
* Require byte-identical initial live and EMA, E0, vocabulary and standardization to G. Use G's centered blocked SOAP, refresh 32, LR 0.003 → 0.0001 with 5% warm-up, EMA 0.98, E/F/S 1/20/100 and force denominator `3 × 12` over **all** force sites. Fit 24 uninterrupted epochs × 4,096 updates of 256 frames = 25,165,824 presentations. Save every epoch, check terminal bytes against epoch 24. No G refit, new statistics or best-epoch selection.
* Same seed and counts do **not** mean the same ordering, atoms or edges. The native sampler uses one RNG from `seed + 777`. It shuffles the low pool, ordinary pool, then the combined draw. Changing ordinary length leaves the first low subset unchanged, changes the combined order immediately and also changes low samples after epoch one. Record the actual low-set intersections with G. Verify every native FNV index hash, cumulative atom count and both CSR edge counts against a CPU replay, not against the other arms. As in the original G receipt, `uid_fnv` folds the ordered per-UID byte hashes; detect duplicate or colliding UID hashes and bind the underlying ordered ledger by SHA-256.
* Secondary time sensitivity: for each seed take the **minimum of all three terminal native training times**, then each arm's latest saved whole epoch at or below that time. Report attained seconds and epochs. Also record the analogous cut at G's terminal time. Neither interpolation nor extrapolation. Partial epochs are not credited. A shorter attained horizon also changes the position on the cosine schedule. Report trainer wall time (including input, graph building, validation and snapshots) separately; G alone fitted the clean initial statistics. These measurements are not MD throughput claims.

### Exposure, sampling uncertainty and capacity

Count actual and distinct frames, parents, trajectory IDs and presentations by source block. `scale_uptake.csv` seed/epoch zero denotes **available**, positive epochs give per-epoch presentations and **cumulative** distinct counts. Parent sets overlap across blocks: use de-duplicated totals from `scale_draw.csv`, not sums over blocks. TRAIN low counts are sites with reference force norm below 0.5 eV/Å. OMat rare counts follow the historical [attribution witness](../../tools/loup_f3r_data/attribution.detail.py), not all ≥5 sites: count each incident site with force norm ≥5 eV/Å once for a distinct-basis non-H pair at <1 Å or ≤0.8 summed [Cordero radii](https://doi.org/10.1039/B801115J), whose elemental pair occurred in <100 of the original first 131,072 OMat frames. This describes TRAIN exposure, not assignment to a held-out stratum.

For an ordinary pool of N rows, d = 438,439 per epoch, each UID has expected visits 24d/N and probability `1 − (1 − d/N)^24` of being seen. Under uniform independent epochs without replacement within each, expected new-row presentations ± one design SD are 4,203,355 ± 1,440 (M3) and 7,039,995 ± 1,449 (M5); expected unique additions 972,101 and 2,732,754. For a row-level count y, use `24d(N−d)/(N−1) × [mean(y²) − mean(y)²]` for variance of summed exposure. For unique counts use the two-row omission covariance. Report realized seed spread separately. These design uncertainties do not imply independent DFT samples or uncertainty in model accuracy.

Before release the CPU audit on trillian reproduced all 72 G draw/UID hashes and atom and edge totals from the archived training report. Largest G batches: 3,694 atoms and 111,640 edges per list. The G frame heap plus CSR census was 54.03 GB before the outer `vector<Frame>` (824 bytes per slot). For each new tier charge both separate 5.2 Å lists at their actual geometric allocation capacities, parser-owned vectors and the outer append capacity. Require available physical RAM after cgroup limits ≥ `ceil(1.15 × resident GiB) + 24 GiB`, without swap. This is a conservative planning estimate, not peak RSS. Record actual trainer maximum RSS. The frozen trainer stores TRAIN in ordinary host vectors, not corpus-sized pinned or CUDA memory. GPU allocations grow with batch maxima. Require the variable FP32 device allowance below 1 GiB and at least 14 GiB free GPU memory with the same model/optimizer.

### Native preflight and exposure

[Signed preparation](scale_prepared.json) `161426b2af3afeef79daa7125f70ee8d2dbf9ed05a177f413dcf428d8349807b` binds the independent [admission](scale_audit.json), build, recipes, [file order](scale_frozen.json), [graph census](scale_capacity.csv), [ordered draw witness](scale_draw.csv) and [uptake ledger](scale_uptake.csv). M3 contains 40,031,043 sites; M5 contains 67,536,061. Resident estimates were 82,695,625,920 and 136,609,481,456 bytes (113 and 171 GiB free required). Replay maxima were 3,696 and 3,671 atoms, 116,716 and 113,010 edges/list; variable-device bounds 192,178,784 and 190,666,768 bytes respectively.

Native replay over the three seeds, mean ± sample SD, rounded to counts. A site presentation counts each occurrence, including repeats. “Old” here means the original, unprotected OMat pool. “New” combines both admitted tiers for M5.

| Exposure over E24 | G | M3 | M5 |
|---|---:|---:|---:|
| New presentations | 0 | 4,204,057 ± 1,354 | 7,041,474 ± 1,324 |
| Distinct new | 0 | 972,158 ± 133 | 2,732,855 ± 409 |
| Old low sites | 9,619,518 ± 2,207 | 5,772,489 ± 1,758 | 3,183,606 ± 3,041 |
| New low sites | 0 | 3,995,788 ± 3,847 | 6,705,253 ± 807 |
| Old rare endpoints | 3,689,110 ± 3,105 | 2,216,334 ± 4,164 | 1,222,155 ± 852 |
| New rare endpoints | 0 | 1,502,774 ± 2,053 | 2,491,781 ± 2,078 |
| All distinct frames | 2,018,839 ± 28 | 2,978,218 ± 163 | 4,629,004 ± 664 |
| All atom presentations | 304,015,773 ± 6,550 | 302,969,050 ± 1,516 | 302,180,526 ± 16,198 |

The larger pools expose many more configurations but **fewer distinct parents** at fixed update count. Across seeds, G touched 1,782,390–1,782,443 parents; M3 1,777,228–1,777,396; M5 1,763,209–1,763,357. All touched the same 65,536 trajectories and protected 14,811,456 low sites and 2,343,024 rare endpoints. E2–24 MatPES low-replay intersections with G were 32,078–32,585 (M3) and 32,154–32,614 (M5) out of 65,536. Additional static draws therefore change diversity and dose, not just row count.

### Completed primary fits

[Signed report](scale_e24.json) `2735f2d5190b51e2f8f0ed580a93505cd7787af6b539fdefb0f2b4a9d897e107` · [216 epoch records](scale_e24.csv) `94a82390aecec35cbc428b76c1543d3e32621630a40710e158ee3a8e386cf869`. The six new processes exited successfully under the guard. All 144 new work records matched the independent native replay. Live/EMA initialization, saved terminal identity, source, device and policy checks passed. Maximum measured trainer RSS: 79,770,408 KiB (M3), 132,107,384 KiB (M5). Private logs, plans, model files and digests: `/mnt/homes/zwingel/loup-f3r-scale-e24/runs/{M3,M5}-{42,43,44}/`; archived G under `loup-f3r-curated-e24/runs/G-SEED/`.

| Seed | Arm | Terminal train s | Trainer wall s | Common-cut epoch | Attained train s | Terminal loss | VALID F MatPES / OMat (meV/Å) |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | G | 535.684404 | 570.631 | 23 | 513.310173 | 1.0111 | 265.34 / 212.13 |
| 42 | M3 | 532.051452 | 568.757 | 23 | 509.840663 | 1.0086 | 288.42 / 208.70 |
| 42 | M5 | 530.308045 | 588.441 | 24 | 530.308045 | 0.9922 | 263.86 / 211.49 |
| 43 | G | 439.833841 | 474.453 | 23 | 421.485316 | 1.0135 | 269.56 / 211.83 |
| 43 | M3 | 440.260931 | 477.463 | 23 | 421.893268 | 1.0083 | 264.87 / 212.02 |
| 43 | M5 | 438.790267 | 500.071 | 24 | 438.790267 | 0.9914 | 264.39 / 210.61 |
| 44 | G | 433.263131 | 467.194 | 23 | 415.182843 | 1.0101 | 280.28 / 214.30 |
| 44 | M3 | 431.598343 | 467.735 | 23 | 413.585120 | 1.0117 | 271.84 / 209.37 |
| 44 | M5 | 431.093598 | 489.261 | 24 | 431.093598 | 0.9878 | 264.99 / 209.40 |

The shortest terminal train time was M5 in every pair despite a longer trainer wall time. The common cut grants M5 an entire extra epoch (4,096 updates), although M3-44 missed by only 0.505 s. At the supplemental G clock all fits reach E24 except M3-43, which reaches E23. Neither timing cut replaces the primary equal-update endpoint. Wall time excludes the guard and input checksum phase. Training losses reflect different sampled rows. The internal 512+512 VALID heads are diagnostics, **not** external DEV evidence or a promotion decision.

### Execution contract

All paths under `/mnt/homes/zwingel`; use a fresh sibling of the signed `loup-f3r-curated-e24` and `loup-f3r-angular-e24` archives. Link `src86`, `src89`, `build.json` and `source.tar` to the angular archive. Use the reviewed runner checkout and create `runs`, per-host temp and cache directories under the study root. Only the CPU preparation reads the independent admission proof to authorize a fresh draw census. Each fit and the report recheck pinned inputs and manifests. Never submit to an occupied device or bypass a guard exit.

```sh
C=/mnt/homes/zwingel
R=$C/loup-f3r-scale-e24
PY=$C/loup-f2-refs/.venv/bin/python
tool=tools/loup_f3r_screen/scale.py
h=$(hostname -s)
mkdir -p "$R/runs" "$R/tmp/$h" "$R/cache/$h"
export HOME=$R TMPDIR="$R/tmp/$h" XDG_CACHE_HOME="$R/cache/$h" CUDA_CACHE_PATH="$R/cache/$h" LOUP_CACHE_DIR="$R/cache/$h"
export TZ=Europe/Berlin OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# Once on trillian, with approved SHA-256 of loup-f3r-scale-audit-v1/audit.json:
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 "$PY" -B "$tool" prepare "$R" "$proof"
# Only after approval of the resulting prepared.json digest and fresh idle checks:
python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" "$PY" -B "$tool" fit "$R" "$prepared"
# Once after all six new fits, CPU only:
CUDA_VISIBLE_DEVICES='' "$PY" -B "$tool" report "$R" "$prepared"
```
