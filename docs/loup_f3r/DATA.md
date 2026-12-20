# Loup-F3R data and development benchmark

[Experiment lock](BASELINES.json) · [matched scores](BASELINES.csv) · [archived prediction replay](BASELINES.replay.json) · [decision gates](README.md#decision-gates)

Use the existing Loup-F cache. **No upstream test labels, network access or new fit are needed.** The baseline replay is CPU-only; the separate [start32 comparison](#start32-versus-released-models) needs a guarded GPU for native predictions. The paths below are relative to the cache unless otherwise noted. From the repository root on the shared Linux workstation:

```sh
C=/mnt/homes/zwingel
P=$C/loup-f2-refs/.venv/bin/python
F=tools/loup_f3r_data/freeze.py
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -B "$F" catalogue
"$P" -B "$F" replay "$C"
"$P" -B "$F" smoke "$C"
"$P" -B "$F" args "$C"
"$P" -B "$F" exposure 42 "$C/loup-f-refine/a116/results/spline115m0-42/train.log"
```

`catalogue` emits CSV from hash-pinned local tables. A missing population is **unavailable**, not zero. `replay` reads the three archived final checkpoint files, logs and force predictions plus cached GRACE predictions, and checks development identities, labels, masks and scores. The reference replay used CPU on leto (NumPy 2.2.6, ASE 3.29.0); these are **rescored existing fits**, not new inference or a full TRAIN rehash. `smoke` prints a JSON argv list for two older TRAIN subsets (8,253 MatPES / 8,526 OMat24) and two 512-frame validation files. These subsets predate the purge: use only for plumbing, never initialize a scored fit from smoke weights.

`args` streams SHA256 over **all** ordered TRAIN and validation files before emitting a JSON argv list including epoch, batch and sampling options. Pass it as tokens, not a shell command. Do not mix `growth-release` with `protected-growth`. [bp100](../loup_f/holdout_purge.json) and [growth](../loup_f/growth.json) pin the six blocks:

| Order | Head / source | Available | Per epoch |
|---|---|---:|---:|
| 1 | MatPES PBE, bp100 | 315,282 | 315,282 base + 65,536 low replay |
| 2–3 | OMat24 million + protected-growth/random | 720,896 + 753,664 | 438,433 ordinary |
| 4–6 | OMat24 targeted + radial + diverse65/random | 32,717 + 131,072 + 65,536 | 229,325 protected |

That's 2,019,167 available, 1,048,576 presentations per epoch, batch 256. At E12: 49,152 updates, 12,582,912 presentations. `exposure` checks each seed's balance, draw order and cumulative updates, structures and atoms every epoch against [the original curves](../loup_f/cross117_curves.csv). Do not require the same edge counts for different radii. Use fresh fits and final EMA, never validation-best or selected trajectories. For B0: V35 P14 spline, site rank 16, no extra transport, 5.2 Å lists, centered blocked SOAP refreshed every 32 steps, learning rate .003 → .0001, EMA .98, E/F/S 1/20/100. See archived `run.cmd` under each fit and [checkpoint pins](../loup_f/cross117_models.csv). Architecture controls are not new datasets.

## How to read the scores

Primary force-component RMSE (meV/Å) on **full development**: all 27,755 general OMat24 sites; the exact [preselected](../loup_f/long120_blind.csv) 2,529 non-H rare compressed endpoints with reference norm ≥5 eV/Å; 9,751 MatPES sites below 0.5 eV/Å. B0 **213.47 / 351.73 / 152.72** vs released GRACE-3L-OMAT-large **120.39 / 196.17 / 116.02**. The [common](../loup_f/million_coverage.csv) masks intersect archived MACE eligibility (2,910 of 3,584 frames). `validation_low` also requires upstream `validation.parquet` (4,523 full / 4,293 common sites); its ordering can reverse. Neither replaces full low. The development panel includes upstream TRAIN samples; external training overlap is unknown. No refit or head remapping. See [release sources and licenses](../../tools/loup_f_gate1/benchmark_external_models.py).

Pool squared component errors over seeds 42–44, not model predictions. [Paired screening](../../tools/loup_f_gate1/paired_screen.py) uses 2,000 paired reduced-formula bootstrap draws, RNG seed 20261217; percentile 95% intervals condition on fitted checkpoints. Report all fits and individual formula influence separately. A trajectory series is one dependent group; use parent or prototype blocks for those analyses. Keep independent lock metadata for exclusions only. Never read or score `independent/labels` here.

Report full-mask candidate minus B0 deltas: general ≤−5, rare ≤−10, low ≤+2 for the research screen; separately report whether low actually improves (<0). Require no systematic energy or stress degradation, numerical checks, thermal-reserve review and small-cell physics evidence as in the contract. No production qualification from these numbers: retain the 1 fs, 10 ps, ≤0.02 meV/atom physical excursion gate on **every** required start, no damping or trajectory removal.

`exposure` returns `cumulative_edges` separately by native list and epoch. B0's two 5.2 Å lists are **not** the F3R 6 Å list. Compare actual edge counts between arms with the same list definition and cutoff only.

## Acquisition: zero new structures released

[Measured exclusion ledger](acquisition.json) · [CPU indexer](../../tools/loup_f3r_data/acquire.py) · [upstream pool builder](../../tools/loup_f_gate1/thermal_pool.py)

The three retained OMat24 TRAIN indices contain **873,735 rows**, not that many independent parents. CPU metadata census on leto, first applicable exclusion per row:

| Index | Rows | Prior parent | Prior formula | Prior stem or tag | Unresolved shape | Preliminary |
|---|---:|---:|---:|---:|---:|---:|
| thermal60b | 106,768 | 51,552 | 13,008 | 41,679 | 456 | 73 |
| hot66 | 86,756 | 62,712 | 9,182 | 14,849 | 13 | 0 |
| growth103 | 680,211 | 607,067 | 27,203 | 45,160 | 781 | 0 |

All 73 preliminary rows belong to two parents and one annotated stem. Their anonymous stoichiometry (4:4:7) also occurs in the pre-purge MatPES ledger without an AFLOW annotation. **Quarantine all 73.** Anonymous counts alone cannot establish that two structures have the same prototype. Zero recipients survive even before the remaining history checks, so the raw-label and serialization path was not run. A one-slot release request failed with no output directory. This is a result for these retained indices and vetoes, not a claim about all of OMat24.

**Historical controls only**, checked slot by slot across random and temporal-stratified ledgers: hot67 matches 8,192 frames, 2,048 parents, 574,824 atoms per arm; coverage104 matches 65,536 frames, 16,384 parents, 811,708 atoms per arm. The two arms share 5,993 and 46,718 frames respectively. Do not count those controls as new acquisitions or as model scores.

Use the [million-data CPU stack](../../tools/loup_f_gate1/prepare_million.py) with assertions enabled and a fresh output outside the checkout:

```sh
export PYTHONPATH=$C/loup-f-qualify/Prototype/site
A=tools/loup_f3r_data/acquire.py
"$C/environments/mace_cueq_latest/bin/python" -B "$A" index "$C" "$C/f3r-new-index"
```

`index` validates pinned CSVs and writes `audit.json`, `index.csv` and `excluded.csv` (preliminary survivors subsequently quarantined). Parent closure spans ensembles and trajectory steps. Exclusions include historical acquisition arms, committee queries, pressure and harmonic identities, reserve and independent lock metadata. The periodic fingerprint checks species-labelled minimum-image distances and volume. Excluding the entire reduced formula is stronger than a distance threshold for species-preserving near duplicates, including permuted, displaced and repeated cells; it intentionally rejects distinct polymorphs too. Missing or inconsistent stem data widen exclusions rather than demonstrate novelty.

For a new approved TRAIN prefix, first pin its pool, audit and raw-member source in `POOLS` with the same provenance as the retained indices. Remaining candidates trigger the full historical inventory, both growth variants, prior TRAIN probes and screened parents. Only `release CACHE FRESH --count N` produces native OMat24 training files, and only with enough independent parents, formulas and stems. Draw one representative by seeded hash, then use the [matched contact sampler](../../tools/loup_f_gate1/prepare_diverse.py) with identical source and atom count per slot. Check archive and compressed-row digests, identities and periodic geometry against raw TRAIN before writing either arm. Use one arm per fit in a separate data study, never silently change B0 exposure.

Data sources: [Kaplan et al., MatPES](https://arxiv.org/abs/2503.04070), PBE v2025.3 (BSD-3-Clause); [Barroso-Luque et al., OMat24](https://arxiv.org/abs/2410.12771), TRAIN 241018 and 251210 (CC BY 4.0). [Original provenance](../loup_f/PRETRAINING_LONG.md). No structures or weights redistributed.

## start32 versus released models

**Neither 32-update smoke checkpoint approaches the public models on this slice.** R6 has higher low-force RMSE than R1 and is nearly tied on general OMat24. This is a separate diagnostic, not a ranking of converged fits or qualification. The development panel was used in earlier Loup research. Only the slice selection and native predictions are new. No upstream test or locked panel was opened. Public models' training overlap with these structures is unknown.

Force component RMSE / MAE in meV/Å. Each column uses the **same sites**. All-site rows include the atoms omitted by the more selective rows, not independent samples.

| Development subset | Frames / sites | R1 | R6 | GRACE-3L-OMAT-large | DPA4-Mini-OMat24-v20260805 | ILMlip OAM-M-omat |
|---|---:|---:|---:|---:|---:|---:|
| OMat24 general | 8 / 110 | 1406.33 / 951.86 | 1406.39 / 946.78 | 112.07 / 54.96 | 152.77 / 76.46 | 179.67 / 114.40 |
| OMat24 heavy rare high endpoints | 8 / 23 | 3577.94 / 2792.25 | 3584.96 / 2837.04 | 174.67 / 102.91 | 372.51 / 217.64 | 401.53 / 240.99 |
| OMat24 all sites | 16 / 238 | 2536.89 / 1530.58 | 2584.68 / 1539.14 | 128.33 / 72.17 | 218.95 / 121.37 | 303.85 / 178.99 |
| MatPES validation low | 16 / 369 | 510.03 / 306.49 | 705.65 / 414.99 | 184.73 / 67.22 | 174.11 / 73.33 | 185.71 / 89.31 |
| MatPES all sites | 16 / 379 | 524.13 / 315.07 | 710.17 / 419.23 | 192.68 / 72.78 | 178.46 / 76.84 | 192.79 / 93.95 |

[Receipt with IDs, masks, digests and scores](release_slice.json) · [selection and scoring](../../tools/loup_f3r_data/release_slice.py) · [start32 fits](screen_start32.json)

* Sample the historical development **full-support masks**, never `common`. Use only upstream validation shards, at most 64 atoms and species seen in the corresponding start32 TRAIN head. Low means force norm below 0.5 eV/Å on the selected MatPES `validation.parquet` frames; this is neither the full low nor the entire validation-low panel. The rare mask uses the original high-force endpoint indices. Within each stratum take eligible UIDs in ascending SHA-256 order with prefix `F3R-start32-dev-v1:` before opening prediction CSVs. No prediction-dependent substitutions.
* Exclude both start32 heads' 512 training and 32 validation frames, checked byte-for-byte against their TRAIN ledger entries. Reject repeated UID, parent, shard/key, reduced formula, anonymous stoichiometry, available OMat24 prototype stem or periodic geometry fingerprint, also within the selected set. The fingerprint uses volume and sorted minimum-image distances rounded to five decimals. The composition veto also rejects displaced cells and supercells of the same chemistry. MatPES lacks comparable prototype annotations; anonymous counts are a conservative veto, **not** a prototype assignment. These restrictions bias this small slice toward unusual stoichiometries.
* `matpes-20240214_1093742_14` (`mp-1093742`) is upstream `train.parquet:1955`, million frame 3360. It is **start32 validation frame 15**, not start32 training. It is excluded here. No claim is made about exclusion from the original million-frame training corpus for every previously published model.
* Compare native FP32 forces with the pinned full prediction archives after checking checkpoint and input hashes, atom/frame indices, atomic numbers, finite outputs and every reference force within 1e-12 eV/Å. All three archived models use their recorded single head. The measured replay used the `ce0b95054c` sm_86 binary on guarded `trillian` (RTX A4000). The script checks its digest.

With `C` the shared cache root and `GPU_GUARD` the workstation guard, choose two fresh output paths. The first call is CPU-only. Follow workstation preflight rules before the second.

```sh
PY="$C/loup-f2-refs/.venv/bin/python"
A=tools/loup_f3r_data/release_slice.py
MD="$C/loup-f3r-screen/integrated-ce0b950/build/loup_f3r_md/sm_86/loup_f3r_md"
"$PY" -B "$A" "$C" "$ID_OUT"
python3 -B "$GPU_GUARD" "$PY" -B "$A" "$C" "$SCORE_OUT" --md "$MD"
cmp "$ID_OUT/selection.json" "$SCORE_OUT/selection.json"
```

## Does the projected joint explain mature V35 force residuals?

**Frozen diagnostic, not retraining.** Use the three archived P14 final EMAs,
not validation-best weights. Keep all 721,767 parameters, species order, heads,
standardization, energy offsets and core unchanged. At fixed gates
`(c0,d0,c1,d1)=(.75,.5,−.75,.5)`, the projected joint is affine in four
amplitudes. [Native FP64 responses](../../tools/loup_f_gate1/joint_response.cu)
differentiate the complete energy through both endpoints. Zero amplitudes
must recover B0. A simultaneous nonzero prediction must close against the
eight separate columns in energy per atom, every force and tensile stress
component (absolute tolerance 1e−8 in eV units).

[Selection](../../tools/loup_f3r_data/joint_split.py): take 2,048 distinct
TRAIN formulas per head by SHA-256 of `F3R-response-1:` plus UID among the
first 65,536 bp100 MatPES / million OMat24 released frames (≤64 atoms).
Exclude all long120 formulas from the solve. Exclude the earlier smoke,
curve, release-slice and transfer identities, plus reserve and lock metadata,
by UID, parent and reduced formula. Score only the remaining **upstream
validation** frames with the original general, rare endpoint and validation-low
masks. No retained UID or parent matched the seven historical B0 metadata
ledgers after bp100 drops. The available B0 pool contained 127/142 retained
low formulas, versus no general or rare formulas. The 15 unseen low formulas
are a sensitivity check only. This is not a new test set, a complete historical
geometry/prototype audit or evidence of transfer to unseen chemistry.

[Projection](../../tools/loup_f3r_data/joint_response.py): equal total weight
per head, uniform over its TRAIN force components. Compare changes to four
old P14 coefficients (`Q[k]`, `S[k,k]` for each even radial channel) against
the four joint amplitudes and the eight-column union. Column-normalized
FP64 SVD on TRAIN only, no ridge, reject rank loss at relative 1e−10;
QR residualization checks the joint contribution conditional on those four
old directions, **not** on every retrainable encoder degree of freedom.
Freeze all solves before DEV inference. Pool squared errors across seeds
and use the same 2,000 paired reduced-formula bootstrap draws as above.

**[V40 receipt](joint_response.json): no material held-out gain.** Rank four
survived conditioning in each seed (38–99% of individual column norms), but
the nested solve removed just 0.022–0.041 meV/Å of TRAIN RMSE beyond the
old four-direction control. DEV force-component RMSE (meV/Å), positive Δ
means worse. These are **subsets**, not the original full-panel scores.

| Mask | Formulas / sites | B0 | Old | Joint | Nested | Nested − old [95%] |
|---|---:|---:|---:|---:|---:|---:|
| General | 1945 / 26325 | 210.958 | 210.977 | 210.984 | 210.982 | +0.006 [−0.020, +0.032] |
| Rare | 921 / 2261 | 354.911 | 354.994 | 355.023 | 354.990 | −0.004 [−0.081, +0.076] |
| Validation low | 142 / 2171 | 103.286 | 103.363 | 103.380 | 103.484 | +0.121 [−0.047, +0.337] |

The unseen low subset reversed direction (−0.250 [−0.425, −0.059], 195 sites,
mixed seed signs). Joint-only MatPES energy and OMat24 stress RMSE rose
slightly in every seed; see per-head E/F/S in the receipt. This does not
test end-to-end retraining. On all TRAIN and the first 32 DEV frames per
head, lift and affine closure errors were ≤3.18e−14. DEV uses direct native
predictions at the frozen coefficients. Base force RMS disagreement with
the archived FP32 predictions was ≤8.32e−7 eV/Å.

Guarded `coraline`, RTX A4000, MD `13a2f5dbd6`, CUDA 13.2.86. Use fresh
directories in the shared home. `train` means response extraction and
projection only. Each native call is guarded and capped at 35 s. The receipt
retains separate binary hashes: after the original 60 s campaign cap,
completed TRAIN arrays were reused and the direct DEV scorer's TRAIN path
was checked on matched first packs (max difference 1.43e−14).
Set `C` to the archive root, `PY` to the NumPy/ASE interpreter,
`GPU_GUARD` to the workstation guard script, and `SPLIT`, `BIN`, `OUT`
to unused paths under the shared home. Keep BLAS single-threaded.

```sh
A=tools/loup_f3r_data
"$PY" -B "$A/joint_split.py" "$C" "$SPLIT"
nvcc -arch=sm_86 -O3 -std=c++17 --expt-relaxed-constexpr -DLOUPF_F64 \
  tools/loup_f_gate1/joint_response.cu -o "$BIN"
for phase in train dev; do
  "$PY" -B "$A/joint_response.py" "$phase" "$GPU_GUARD" "$C" "$SPLIT" "$BIN" "$OUT" || exit
done
```

**[V41 scalar receipt](scalar_response.json): no material benefit either.**
Same split, EMAs, weighting and controls, **not independent confirmation**.
At `e51e5515e0` each scalar row starts at `[0, 0, .5, −.25, .5, .25]`;
only the first two amplitudes enter the joint response. Conditional rank
four (89–100% norms retained) removed just 0.008–0.040 meV/Å of TRAIN
RMSE. In DEV, low-force error increased in all seeds for the nested
contrast. On the 15 unseen formulas it was inconclusive (−0.242
[−0.715, +0.321]). Intervals describe formula sampling for the fixed EMAs,
not seed uncertainty or simultaneous coverage.

| Mask | Scalar | Nested | Nested − old [95%], meV/Å |
|---|---:|---:|---:|
| General | 210.953 | 210.971 | −0.005 [−0.031, +0.020] |
| Rare | 354.998 | 355.098 | +0.104 [+0.028, +0.179] |
| Validation low | 103.594 | 103.724 | +0.361 [+0.086, +0.661] |

Use the same build and phase loop with a fresh output directory and append
`--scalar-from "$V40_OUT"` to each `joint_response.py` call. Retain the
V40 raw `.f64` and JSON files: their hashes bind the reused B0 and P14
controls. Only TRAIN controls are read before freezing. Checks on the V41
build: V40 first-pack replay within 2.14e−14, V40 cached metrics and
intervals reproduced, shared control differences ≤6.33e−15, scalar
lift/closure errors ≤2.45e−14.

**V42: moving the interaction before P14.** Use `--site-from "$V40_OUT"`
instead of `--scalar-from`, again with fresh output. V42 is **nonlinear**
in its four gains. The native V35 lift takes twelve unit columns of the
learned shared W1, ranked by squared energy-head weight summed over heads
and species (ties by column index). The first four are feedback directions,
the next four receiver and the last four sender projections. Keep all
three blocks fixed. They use standardized scalar, Gram and Gaunt features,
not the three P14 scalars. This is a local information test for those
particular directions, not an upper bound on a trainable site encoder.

Predeclared checks before DEV: require zero gains to recover B0 (1e−8).
Use symmetric FP64 differences at ±2⁻¹⁰ and ±2⁻¹¹ on all TRAIN samples.
For each gain, head and E/F/S quantity, require RMS disagreement ≤max(1e−8,
0.001 × fine RMS). Fit the fine derivatives by the same four-vs-four and
nested force projection. Re-evaluate the **actual** nonlinear TRAIN models
at both frozen solutions. Reject DEV for all seeds if either solution in
any seed has nonfinite predictions, an actual force change above 10% of
B0 force-error RMS, or disagreement with the tangent above 25% of the
predicted force-change RMS (equal head weight). No line search, retuning,
or DEV linearization. This reuses the V40 cohort, not a new experiment
on unseen labels.

**[V42 receipt](site_response.json): independent directions, little residual
signal.** Angular row norms were 0.764–0.962. Rank four survived
conditioning in each EMA, retaining 95.81–99.86% of individual column norms.
Zero-lift discrepancy ≤2.85e−14; maximum relative stencil disagreement
5.89e−7. All six nonlinear TRAIN checks passed: at most 2.58% relative
force change, 0.361% discrepancy relative to the predicted change.

| Seed | Actual site − old | Actual nested − old | Actual nested − tangent |
|---|---:|---:|---:|
| 42 | +0.01106 | −0.00515 | −0.000015 |
| 43 | +0.04645 | −0.00818 | −0.000104 |
| 44 | +0.00590 | −0.02145 | +0.000111 |

Above: equal-head TRAIN force RMSE differences in meV/Å. `train` in the
receipt is the linear estimate; `direct_train` is attained. Below: direct
DEV force RMSE (meV/Å). No resolved improvement over the old control, even
on the small unseen low subset (nested − old −0.188 [−0.377, +0.033]).

| Mask | Site | Nested | Site − old [95%] | Nested − old [95%] |
|---|---:|---:|---:|---:|
| General | 210.959 | 210.978 | −0.018 [−0.055, +0.025] | +0.002 [−0.021, +0.028] |
| Rare | 354.927 | 354.988 | −0.067 [−0.188, +0.048] | −0.006 [−0.071, +0.062] |
| Validation low | 103.236 | 103.300 | −0.127 [−0.316, +0.054] | −0.063 [−0.164, +0.039] |

At MD `2763129583` on `coraline`, 15 native TRAIN windows including
stencils took 148.10 s total and three direct DEV windows 12.26 s
(maximum 11.45 s each; includes native setup/I/O, excludes guard, Python
and compilation; **not** MD or training throughput). V40/V41 first-pack
comparisons stayed within 2.71e−14 of the archived responses.

## E24 paired pretraining: full development

[Scoring tool](../../tools/loup_f3r_data/development.py) · [evaluation receipt](e24_development.json)

Compare fresh B0 and V42 (`P`) **final EMA at 98,304 updates**, not
best checkpoints. Same six released blocks, 1,048,576 presentations per
epoch, 24 epochs and batch 256. The primary comparison pairs seeds 42–44
at equal updates. Intermediate checkpoints are a resolution diagnostic.
The last P epoch completed inside each B0 training-time budget is secondary:
the schedules may be at different phases. Archived E12 is a separate
completed schedule, not the midpoint of E24. The extra B0 run at seed 42
is a repeat on another A4000, not a fourth seed or a noise distribution.

**V42 improved all three primary force errors in each seed but missed
the −5 general and −10 rare thresholds.** The low shift was favorable
rather than just within the +2 margin. Force components, meV/Å; Δ is P
minus B0. Intervals use 2,000 paired reduced-formula bootstrap replicates
of seed-averaged squared or absolute errors (not averaged predictions).
They condition on these fits, not the population of training runs.

| Full mask | B0 → P RMSE | ΔRMSE [95%] | B0 → P MAE | ΔMAE [95%] |
|---|---:|---:|---:|---:|
| General | 209.44 → 206.69 | −2.76 [−3.65, −1.84] | 133.72 → 132.35 | −1.37 [−1.79, −0.96] |
| Rare | 347.80 → 340.89 | −6.90 [−11.01, −2.99] | 238.21 → 236.20 | −2.01 [−4.04, +0.14] |
| Low | 151.55 → 145.31 | −6.25 [−10.92, −1.75] | 79.83 → 76.15 | −3.68 [−5.56, −1.95] |
| Validation low | 110.87 → 105.59 | −5.28 [−12.83, +0.61] | 57.08 → 54.05 | −3.03 [−4.65, −1.55] |

**When could we distinguish the fits?** At epoch 1 all four ΔRMSE
intervals spanned zero. General separated from epoch 4 onward, rare
from epoch 12. Low separated at epoch 4, not 8 or 12, then consistently
from epoch 16. The receipt includes validation low and per-fit curves.
These repeated measurements are correlated; intervals are pointwise.
Each cell shows pooled **B0 → P RMSE**, then Δ [95%], all in meV/Å.
Errors still fell from E20 to E24 in both arms, but by less than
1.4 general, 3.4 rare and 0.7 low. This does not establish convergence.

| Epoch | General | Rare | Low |
|---|---:|---:|---:|
| 1 | 293.34 → 292.50<br>−0.85 [−2.17, +0.14] | 528.70 → 526.92<br>−1.78 [−7.64, +3.52] | 202.14 → 200.70<br>−1.45 [−4.24, +1.10] |
| 4 | 240.25 → 238.54<br>−1.71 [−2.92, −0.61] | 421.40 → 424.44<br>+3.04 [−4.03, +11.41] | 178.57 → 169.91<br>−8.66 [−15.13, −2.08] |
| 8 | 227.12 → 225.41<br>−1.70 [−3.13, −0.44] | 387.70 → 384.27<br>−3.43 [−7.78, +1.14] | 163.75 → 160.58<br>−3.17 [−6.31, +0.09] |
| 12 | 220.66 → 218.39<br>−2.27 [−3.15, −1.38] | 371.06 → 365.63<br>−5.43 [−9.58, −1.13] | 159.43 → 158.62<br>−0.81 [−5.49, +4.23] |
| 16 | 214.31 → 211.73<br>−2.58 [−3.52, −1.66] | 359.46 → 353.75<br>−5.71 [−9.34, −1.94] | 155.09 → 150.13<br>−4.96 [−8.84, −1.13] |
| 20 | 210.78 → 208.00<br>−2.78 [−3.60, −1.90] | 351.16 → 343.96<br>−7.20 [−10.92, −3.57] | 152.16 → 145.97<br>−6.19 [−10.56, −2.00] |
| 24 | 209.44 → 206.69<br>−2.76 [−3.65, −1.84] | 347.80 → 340.89<br>−6.90 [−11.01, −2.99] | 151.55 → 145.31<br>−6.25 [−10.92, −1.75] |

For all seeds the last P checkpoint within B0's training seconds was E21.
P21 minus B0-24 was −2.14 [−3.10, −1.23] / −5.41 [−9.51, −1.33] /
−3.95 [−8.36, +0.52] (general / rare / low). Against archived final E12,
B0-24 shifted −4.03 / −3.93 / −1.17; only general excluded zero.
MatPES energy and stress worsened in each B0 seed versus E12, by +2.32
meV/atom and +6.264 meV/Å³ pooled. This direction differs from the E24
architecture comparison below.

| Full-panel E24 | B0 → P energy RMSE (meV/atom) | B0 → P stress RMSE (meV/Å³) |
|---|---:|---:|
| MatPES | 108.75 → 103.37 | 14.050 → 9.994 |
| OMat24 | 97.79 → 96.57 | 81.344 → 81.358 |

No E/S metric worsened in all three pairs. This is not equivalence:
OMat24 stress rose slightly when pooled, and B0 MatPES stress varied
from 10.713 to 18.694 across fits. The energy and stress scores above
pool the native, rounded per-head RMSEs.

**Reliance versus refitting.** The RMS of the component-wise change in
predictions was 74.68 / 134.29 / 83.19 for P versus B0, compared with
50.14 / 99.03 / 52.71 for the seed-42 B0 repeat versus B0-42. That
repeat alone shifted rare RMSE by −6.05, close to the pooled architecture
shift. Separately, setting just the four deployed EMA gains to zero in
byte-checked temporary V42 copies worsened RMSE by +167.30 / +289.70 /
+266.97 (prediction change RMS 313.00 / 529.44 / 389.94). This measures
how strongly the fitted model relies on the interaction, **not** what
retraining without it costs. Nothing here qualifies a model for MD.

**Limits of the panel.** No UID, parent or shard/key in long120 matched the
2,019,167 available TRAIN entries after bp100 drops. Each of the 3,584
DEV frames has its own reduced formula. No OMat24 formulas overlapped
TRAIN, but 281/512 MatPES formulas did. The low mask includes 216 frames
from upstream TRAIN; excluding those frames is not the same as excluding
seen chemistry. The established 3,008-frame retained panel has further
historical exclusions and upstream-validation-only labels; 127 of its
142 low formulas still occur in the available pool. Both are previously
used development panels. UID/parent exclusion is not prototype or geometry
novelty. The 1,024 logging-validation frames share no UID or parent with
long120 but share 17 formulas.

The available pool had zero matches to the 2,100 locked records by UID,
parent, reduced formula or raw geometry digest. The thermal reserve shared
125 formulas but no UID, parent or raw geometry digest. Only exclusion
metadata was used. Long120 had no UID, parent or formula overlap with
either; geometry digests were not available there. No upstream test or
independent lock labels were scored.

Within the same predictions, the 3,008 retained frames gave general
−2.86 [−3.77, −1.94], rare −6.80 [−11.13, −2.68] and validation low
−4.36 [−7.78, −0.88]. Splitting **full low** instead by formula presence
in the TRAIN pool gave −4.55 [−11.90, +1.12] for seen formulas (281/281
frames with low sites; 4,590 sites) and −7.44 [−13.72, −1.06] for unseen
(229/231 frames; 5,161 sites). These subsets have different chemistry
and force distributions, so their difference is not a causal effect.

**Replay.** Use the exact E24 training root, native sm86 binaries and the
hash-pinned `loup-f3r-mature/slice1/split.json` under `$C`. Use a fresh
`$OUT` under the shared home. After workstation clearance, run `predict`
under the guard only for completed fits; the two loops need not hold a GPU
between calls. Native `loup_f_forces` uses EMA, adds the analytic core once
and preserves label order. `loup_f_train --load-ckpt` in EVAL-ONLY mode
reports per-head E/F/S on the same long120 frames, **not** training-log
validation. Its energy/atom and tensile stress residuals use the stored
head offsets, core and six-component order xx, yy, zz, xy, xz, yz. The
force CSV and all-site per-head F must agree to logging precision.

```sh
D=tools/loup_f3r_data/development.py
R="$C/loup-f3r-e24"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -B "$D" audit "$R" "$OUT" || exit
for run in B0-repeat-42 B0-42 P-42 B0-43 P-43 B0-44 P-44; do
  python3 "$GPU_GUARD" "$PY" -B "$D" predict "$R" "$OUT" --runs "$run" || exit
done
for run in P-42 P-43 P-44; do
  python3 "$GPU_GUARD" "$PY" -B "$D" predict "$R" "$OUT" --runs "$run" --budget-only || exit
done
"$PY" -B "$D" score "$R" "$OUT" && "$PY" -B "$D" verify "$R" "$OUT"
```

## E100 development protocol

This is a fresh 409,600-update schedule, not an E24 continuation. Freeze
the same six blocks, initialization, masks, conditional paired formula
bootstrap and thresholds as E24. The primary comparison is final EMA
V42 minus B0, paired seeds 42/43/44, pooled component RMSE and MAE
on full long120. Report each seed, leave-one-formula sensitivity, the
retained subset, validation low and seen/unseen low. The E24 coverage and
overlap caveats apply unchanged. No repeat, gain intervention, locked
evaluation or checkpoint selection.

Measure the same full-head E/F/S at epochs 1, 4, 8, 12, 16, 24, 40,
60, 80, 90 and 100 and at the latest V42 epoch within each B0's native
training seconds. Plotting or comparing those milestones is descriptive.
Independently compare **final E100 minus final E24** within each arm,
not epoch 24 of E100. Require matching initialization and first 24 epochs
of draws and work; reuse only the archived final predictions authenticated
against [the E24 receipt](e24_development.json), including model, log and
CSV hashes. The contrast includes the schedule change and fit variability.
It does not establish convergence or an isolated effect of step count.

Replay with the E24 commands above, replacing `R` by `$C/loup-f3r-e100`,
setting a fresh `OUT`, adding `--epochs 100` to **every** stage and omitting
`B0-repeat-42`. The signed E24 runs and
`$C/loup-f3r-mature/development/by-formula` must remain in place. Use a
single guarded GPU and one matching sm86 or sm89 pair of native binaries
from `2763129583` throughout the new study. Historical E24 alone remains
replayable at `6bd7cd1d65`.

### E100 results

[Signed development receipt](e100_development.json) · evaluation code
`1a010d5c9a` · single guarded trillian A4000 · 68 distinct snapshots

**Longer training lowered errors but did not widen V42's advantage over
B0 appreciably.** The final general and rare shifts still missed −5 and
−10 meV/Å. Low improved beyond the +2 guardrail. General and low improved
in all three seeds; rare worsened for seed 43. The paired intervals below
are conditional on these fits, not estimates of training variability.

| Full mask | ΔRMSE by seed 42 / 43 / 44 | MAE B0 → P | ΔMAE [95%] |
|---|---:|---:|---:|
| General | −2.55 / −4.75 / −1.54 | 130.89 → 129.38 | −1.52 [−1.96, −1.07] |
| Rare | −10.95 / +2.29 / −11.94 | 234.53 → 231.83 | −2.71 [−5.40, −0.32] |
| Low | −2.49 / −8.41 / −4.95 | 76.85 → 74.07 | −2.78 [−4.81, −0.98] |
| Validation low | −4.34 / −13.73 / −6.56 | 55.23 → 51.88 | −3.35 [−5.27, −1.61] |

**Learning curves:** pooled B0 → P RMSE, then Δ [pointwise 95%], meV/Å.
From E90 to E100, P gained 0.41 / 0.50 / 0.38, while B0 still gained
2.01 on low. These small late changes do not prove convergence.

| Epoch | General | Rare | Low |
|---|---:|---:|---:|
| 1 | 343.99 → 343.77<br>−0.22 [−0.66, +0.27] | 616.37 → 615.32<br>−1.05 [−2.63, +0.61] | 223.32 → 223.27<br>−0.05 [−1.02, +0.88] |
| 4 | 249.47 → 249.65<br>+0.18 [−0.95, +1.36] | 446.10 → 443.08<br>−3.01 [−10.49, +2.57] | 187.67 → 184.23<br>−3.44 [−7.37, +0.35] |
| 8 | 234.29 → 232.55<br>−1.73 [−3.05, −0.53] | 405.92 → 400.10<br>−5.82 [−9.49, −2.32] | 167.96 → 167.33<br>−0.63 [−3.66, +2.43] |
| 12 | 228.59 → 226.39<br>−2.20 [−3.32, −1.05] | 392.66 → 383.48<br>−9.19 [−14.32, −3.72] | 164.87 → 164.38<br>−0.49 [−4.34, +3.17] |
| 16 | 224.27 → 223.07<br>−1.20 [−2.64, +0.60] | 384.95 → 378.47<br>−6.48 [−10.91, −2.04] | 161.77 → 157.19<br>−4.58 [−9.76, +0.28] |
| 24 | 221.20 → 219.56<br>−1.65 [−3.93, +2.10] | 374.31 → 367.47<br>−6.83 [−10.95, −3.00] | 157.20 → 155.82<br>−1.39 [−5.26, +2.71] |
| 40 | 215.25 → 212.30<br>−2.95 [−4.10, −1.81] | 360.67 → 355.27<br>−5.39 [−10.08, −1.00] | 154.88 → 152.55<br>−2.32 [−6.32, +1.70] |
| 60 | 209.98 → 206.82<br>−3.16 [−4.37, −2.00] | 352.86 → 343.99<br>−8.87 [−14.21, −4.10] | 150.90 → 146.89<br>−4.01 [−8.94, +0.16] |
| 80 | 206.97 → 203.79<br>−3.17 [−4.37, −2.06] | 345.38 → 338.88<br>−6.50 [−12.57, −0.94] | 148.49 → 141.87<br>−6.62 [−11.71, −1.90] |
| 90 | 206.11 → 203.21<br>−2.91 [−4.24, −1.55] | 343.80 → 336.74<br>−7.06 [−13.83, −1.10] | 148.30 → 141.41<br>−6.88 [−11.86, −2.41] |
| 100 | 205.75 → 202.80<br>−2.95 [−4.15, −1.77] | 343.09 → 336.24<br>−6.85 [−13.30, −1.13] | 146.29 → 141.03<br>−5.26 [−10.63, −0.60] |

**Time and schedule:** the last P epoch inside each paired B0 native
training budget was 90 / 89 / 89. Restricting P to those epochs changed
the contrast little. The two lower rows instead compare complete
schedules within one architecture, over 4.17× as many updates.

| ΔRMSE [95%] | General | Rare | Low |
|---|---:|---:|---:|
| P within budget − B0 E100 | −2.72 [−3.94, −1.49] | −6.93 [−13.36, −1.20] | −5.38 [−10.16, −1.23] |
| B0 E100 − B0 E24 | −3.69 [−4.60, −2.76] | −4.71 [−9.09, −0.38] | −5.26 [−8.60, −1.74] |
| P E100 − P E24 | −3.88 [−5.04, −2.67] | −4.65 [−10.55, +1.63] | −4.27 [−8.90, +0.95] |

**Support matters.** Leave-one-formula ΔRMSE stayed negative for all
three full masks. On the retained 3,008 frames, general shifted −2.91
[−4.23, −1.64], rare −5.65 [−12.34, +0.26] and validation low −7.72
[−14.47, −2.07]. Full validation low shifted 108.42 → 100.23 (−8.20
[−16.92, −0.70]). Separating full low by TRAIN formula availability gave
−8.30 [−16.96, −1.82] seen and −3.83 [−10.31, +2.53] unseen. The
unseen subset had higher absolute error (172.83 → 169.00 versus
109.00 → 100.70); these chemically different groups are not randomized.

Final full-head energy / stress RMSE (meV/atom / meV/Å³) moved from
108.450 / 11.334 to 100.220 / 10.742 on MatPES and from 90.158 /
81.154 to 90.070 / 81.105 on OMat24. No metric worsened in all three
pairs, but MatPES stress increased by 8.69 for seed 44. Against each
arm's own E24 terminal, pooled MatPES stress fell by 2.716 for B0 but
rose by 0.747 for P. All per-fit E/F/S scores and the descriptive
validation-low curve are in the receipt.

## E24 angular-transport development protocol

This is a **separate** set of nine fits (three seeds, each a fresh
B0/V35, P/V42 and Q/V43 triplet). Use the same signed TRAIN blocks,
full long120 masks, paired formula analysis and overlap cautions as
above. Do not mix in B0 or P predictions from a different build.
Primary: final Q minus B0 at 98,304 updates with the same general,
rare and low thresholds and E/S checks. Secondary: final Q minus P.
Neither a threshold nor an interval by itself qualifies an architecture.

Report per-seed errors, pooled RMSE and MAE, full-head E/F/S, retained
support and low sensitivities. E12, E16 and E20 are descriptive only.
Compare Q also at its latest epoch within each reference arm's native
training seconds for that seed. No repeat, muted model or checkpoint
selection. Replay the E24 commands above with `$C/loup-f3r-angular-e24`,
a fresh `OUT` and `--angular --pin "$PIN"` on all stages, where `PIN`
is `fe1c4d6c62a9da08246b85798f6c6236d0ad9bad` (the native release for
all nine fits, with [training driver](../../tools/loup_f3r_screen/angular.py)
at `8382f79793`). Predict all B0, P and Q runs for seeds 42–44
and request `--budget-only` for just Q-42, Q-43
and Q-44. Both reference-time points share one prediction if equal.
The paired E100 evaluation code is archived separately at `1a010d5c9a`.

### Angular E24 results

[Signed development receipt](angular_development.json) · evaluation
`6564d327e8` · guarded trillian A4000 · 39 distinct snapshots

**Q did not improve on P.** Q reduced general RMSE slightly relative
to B0, but not by the required 5 meV/Å. Rare RMSE increased rather than
falling by 10. Low RMSE stayed within the +2 guardrail; its paired
interval included no change. Both general and rare favored P over Q
in the pooled comparison. All numbers below use only the fresh triplets.

| Full mask | RMSE B0 / P / Q | MAE B0 / P / Q | ΔRMSE Q − B0 [95%] | ΔRMSE Q − P [95%] |
|---|---:|---:|---:|---:|
| General | 209.22 / 206.65 / 208.28 | 133.68 / 132.20 / 133.11 | −0.94 [−1.67, −0.25] | +1.63 [+0.76, +2.56] |
| Rare | 345.05 / 341.29 / 347.20 | 237.03 / 235.59 / 237.43 | +2.15 [−0.56, +4.97] | +5.91 [+2.53, +9.40] |
| Low | 150.83 / 147.08 / 148.45 | 79.53 / 76.86 / 79.60 | −2.39 [−4.96, +0.13] | +1.37 [−3.09, +5.92] |
| Validation low | 111.28 / 105.08 / 108.36 | 57.00 / 54.08 / 55.99 | −2.92 [−6.09, +0.15] | +3.28 [−2.77, +10.52] |

Force units are meV/Å. The paired reduced-formula intervals condition
on the three fits per arm. Q's general RMSE was between B0 and P for
each seed. Rare shifts were +2.87 / +5.08 / −1.51 against B0 and
+6.19 / +12.31 / −0.74 against P (42 / 43 / 44). At E12, E16 and
E20 the pooled general differences were already negative against B0
and positive against P. The receipt gives the pointwise intervals,
per-seed shifts, leave-one-formula ranges and all per-head scores.

**Time sensitivity.** In every seed the last Q epoch within B0's
training seconds was 20 and within P's was 22. At these checkpoints
rare RMSE was higher for Q in every seed, not just in the pooled result.

| ΔRMSE [95%] | General | Rare | Low |
|---|---:|---:|---:|
| Q20 − B0-24 | +0.30 [−0.48, +1.04] | +5.40 [+2.43, +8.34] | −0.85 [−3.99, +2.13] |
| Q22 − P24 | +1.98 [+1.07, +2.94] | +7.37 [+3.62, +11.03] | +2.37 [−2.30, +7.06] |

**Sensitivity to panel composition.** On the 3,008 retained frames,
general / rare / validation-low ΔRMSE was −0.97 / +2.47 / −1.78
against B0 and +1.72 / +6.08 / +2.77 against P. Full low ΔRMSE
against B0 was −3.73 [−6.47, −1.25] on formulas present in the TRAIN
pool but −1.71 [−5.28, +1.87] on those absent. Against P the shifts
were +3.41 [−2.27, +10.41] and +0.30 [−6.21, +6.65]. The E24 panel
limitations apply; these are not independent generalization tests.

| Final full-head RMSE | B0 | P | Q |
|---|---:|---:|---:|
| MatPES energy (meV/atom) | 114.676 | 104.517 | 104.154 |
| MatPES stress (meV/Å³) | 10.951 | 10.863 | 8.967 |
| OMat24 energy (meV/atom) | 97.502 | 96.625 | 97.420 |
| OMat24 stress (meV/Å³) | 81.331 | 81.356 | 81.386 |

Q improved MatPES E/S against B0 in each seed but **increased OMat24
stress RMSE in all three pairs** (+0.071 / +0.055 / +0.040 meV/Å³).
The increases against P (+0.027 / +0.063 / +0.001) include
one at the native reporting resolution. This checks the prespecified
sign criterion; it does not establish a physically important change.

## Matched V42 curation: development protocol

[Separate evaluator](../../tools/loup_f3r_data/curated_development.py).
Freeze long120, its site masks and the same three seeds at 98,304
updates. G is the guarded uniform control, S the shuffled-weight control
and L the local-diversity weighting. All use the same guarded TRAIN
identities and native V42 build as the angular study's P arm, **except**
that the curated pool excludes [six adjacent TRAIN rows](integrity.guard.json).
Require identical starting weights, paired draws and work within each
triplet. The final EMA **L − G** is primary. L − S tests the allocation
of weights, S − G the effect of shuffled weighting. G minus historical
angular P is confounded by changes in eligible rows, draws, normalization
and run variation; do not identify it with a six-row causal effect.

Use full and retained support, per-seed component RMSE and MAE, 2,000
paired reduced-formula bootstrap draws conditional on the three fits,
leave-one-formula ranges and full-head E/F/S. E12 and E20 are descriptive.
Do not advance L on any increase versus G in pooled general, rare, low
or validation-low RMSE, low MAE, or any all-seed E/S deterioration.
Require low RMSE to improve against **both** controls. Passing these
conditions would still require interpretation of uncertainty and
independent physics checks. Neither S nor a selected subset is a candidate.

**Low sensitivities.** Subtract the guarded TRAIN parents from the
signed support census before checking formula availability in either
head. No long120 frame changes seen/unseen status. On the full low mask,
the upstream train / validation × seen / unseen cells contain 482 / 4,746
and 4,108 / 415 sites respectively (16 / 200 and 265 / 29 formulas).
Upstream provenance is not evidence that a particular frame was fitted.
Also report the fixed [attribution](ATTRIBUTION.md) groups below 0.1 eV/Å
and below coordination three (5,724 and 2,255 sites) versus their separate
complements. These overlapping exploratory groups are not tuning targets.

**Replay.** Use the released angular inference environment on trillian,
including the original P predictions and the signed TRAIN support census.
`SHA` is the approved `loup-f3r-curated-v1/curation.json` digest and
`OUT` a fresh directory. Wait for all nine completed runs before `audit`;
the final score also checks the trainer's `results/curated_e24.json`.

```sh
D=tools/loup_f3r_data/curated_development.py
R="$C/loup-f3r-curated-e24"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -B "$D" audit "$R" "$OUT" --curation "$SHA" || exit
for run in G-42 S-42 L-42 G-43 S-43 L-43 G-44 S-44 L-44; do
  python3 "$GPU_GUARD" "$PY" -B "$D" predict "$R" "$OUT" --curation "$SHA" --runs "$run" || exit
done
"$PY" -B "$D" score "$R" "$OUT" --curation "$SHA" &&
  "$PY" -B "$D" verify "$R" "$OUT" --curation "$SHA"
```

### Curation results

[Signed development receipt](curated_development.json) · protocol
`b10075ae72` · native V42 `fe1c4d6c62` · 27 snapshots, guarded trillian
A4000. The approved [curation manifest](curation.json) SHA256 is
`f2cf0d1194cf9d3374ade023fe4165eacf3827223748984fc6191577c7490bf6`.

**Reject L.** Low RMSE worsened in all three seeds against both G and S.
Compared with G, the shifts at seeds 42/43/44 were +5.06 / +6.72 / +3.55
meV/Å. The paired formula interval includes zero, yet dropping any single
formula leaves +3.31 to +5.93. Against S, the shifts were +1.51 / +8.31 /
+6.04 and the leave-one-formula range +4.44 to +5.99. Low MAE increased
by +2.09 [+0.69, +3.56] versus G and +1.34 [+0.01, +2.75] versus S.
No compensating rare improvement was resolved against either control.

| Full mask | RMSE G / S / L | MAE G / S / L | ΔRMSE L − G [95%] | ΔRMSE L − S [95%] |
|---|---:|---:|---:|---:|
| General | 206.74 / 207.11 / 206.98 | 132.63 / 132.77 / 132.68 | +0.24 [−0.45, +0.93] | −0.14 [−0.83, +0.59] |
| Rare | 344.79 / 342.29 / 341.35 | 236.44 / 236.28 / 235.54 | −3.43 [−8.17, +0.62] | −0.94 [−4.16, +2.08] |
| Low | 144.47 / 144.29 / 149.58 | 76.40 / 77.15 / 78.49 | +5.11 [−0.20, +10.45] | +5.29 [+1.29, +9.09] |
| Validation low | 107.78 / 107.15 / 109.40 | 55.22 / 55.71 / 56.03 | +1.62 [−3.84, +7.10] | +2.25 [−0.48, +5.24] |

Intervals in meV/Å condition on these fits. At E12 / E20, low ΔRMSE
was already +3.67 / +4.25 versus G and +3.34 / +4.02 versus S. On the
retained 3,008 frames, final general / rare / validation-low L − G
was +0.19 / −3.38 / +2.62. S − G on the full general / rare / low masks
was +0.38 / −2.50 / −0.18. G minus historical angular P was +0.09 /
+3.50 / −2.61. All three latter intervals spanned zero: these results
cannot isolate the effect of removing the six rows.

**Where did the extra low error occur?** The 2,255 sites with fewer
than three neighbors contributed 94.1% of the net increase in low squared
error versus G and 97.2% versus S. Sites from unseen formulas in upstream
train contributed 87.0% and 86.9%. These are **overlapping** partitions of
the change in error, not independent causes or shares of baseline error.

| Low subset | Sites | ΔRMSE L − G [95%] | ΔRMSE L − S [95%] |
|---|---:|---:|---:|
| Upstream train, seen | 482 | +2.74 [−4.52, +12.53] | −1.77 [−9.70, +6.73] |
| Upstream train, unseen | 4,746 | +7.54 [−1.40, +16.96] | +7.80 [+1.08, +14.07] |
| Validation, seen | 4,108 | +1.35 [−4.52, +7.04] | +2.23 [−0.79, +5.59] |
| Validation, unseen | 415 | +4.34 [−5.34, +13.20] | +2.36 [−2.51, +6.41] |
| Force norm <0.1 eV/Å | 5,724 | +1.34 [−3.64, +5.97] | +1.52 [−3.13, +5.82] |
| Force norm ≥0.1 eV/Å | 4,027 | +8.93 [−0.38, +18.65] | +9.12 [+2.19, +15.87] |
| Coordination <3 | 2,255 | +16.10 [+1.65, +31.23] | +17.26 [+8.07, +26.54] |
| Coordination ≥3 | 7,496 | +0.44 [−3.41, +4.15] | +0.22 [−3.44, +4.11] |

**Descriptive oxygen check.** Split each original full site mask at
atomic number 8 in the signed E24 CSVs. Pool squared component errors
over sites and seeds before taking the square root. Oxygen accounts for
81.7% and 68.7% of the net low increase versus G and S respectively
(subset count × change in squared RMSE divided by the same quantity
for the whole mask). The rare oxygen subset is just 22 sites from 14
formulas. Changing oxygen's weight alone was not tested.

| Mask | Oxygen sites | Oxygen RMSE G / S / L | Other sites | Other RMSE G / S / L |
|---|---:|---:|---:|---:|
| General | 645 | 351.371 / 359.539 / 354.020 | 27,110 | 202.039 / 202.093 / 202.181 |
| Rare | 22 | 482.069 / 499.301 / 501.096 | 2,507 | 343.339 / 340.594 / 339.620 |
| Low | 3,620 | 155.511 / 156.878 / 165.801 | 6,131 | 137.534 / 136.307 / 139.117 |
| Validation low | 1,593 | 125.695 / 125.493 / 128.824 | 2,930 | 96.657 / 95.719 / 97.223 |

Full-head G / S / L energy RMSE (meV/atom) was 106.853 / 100.596 /
105.590 on MatPES and 97.017 / 97.174 / 96.934 on OMat24. Stress RMSE
(meV/Å³) was 11.504 / 8.466 / 9.154 and 81.365 / 81.364 / 81.510,
respectively. L increased OMat24 stress RMSE against G in each seed
(+0.186 / +0.124 / +0.126), another failure of the stated screen.

## Same-parent static expansion: V42 development protocol

[Scale evaluator](../../tools/loup_f3r_data/scale_development.py).
Freeze the comparison before training. G is the signed 2,019,161-row
guarded control above. M3 and M5 expand the pool to 3 and 5 million
total structures, using **fresh static OMat24 frames of existing
parents**, not new chemistry. Require the independent release proof
to show zero new parents or formulas in either nested tier. Keep
MatPES unchanged. Use each signed G epoch-zero V42 checkpoint to start
both expanded fits on its original device. Match updates and draw
quotas, not sampled identities: the larger pools change sampling.

**Primary: M5 − G at final E24 EMA** (98,304 updates, seeds 42/43/44).
Secondary: M3 − G and M5 − M3. E12 and E20 are descriptive. For the
time sensitivity, cap every arm at the minimum of the three terminal
native training times within each seed. Use the latest whole epoch
inside that cap, without interpolation or extrapolation. This is not
wall time. Reuse verified G predictions whenever available.

Keep the same full long120 and retained masks, component RMSE/MAE,
seed-wise contrasts, paired 2,000-draw reduced-formula intervals,
leave-one-formula influence and per-head E/F/S. Pool seed errors,
not predictions. On low sites report the frozen G formula × upstream,
coordination and force-norm strata and oxygen versus other elements.
Because same-parent admission requires unchanged formula membership,
any new formula invalidates this protocol rather than changing strata.

**Screen for a larger data experiment, not model acceptance.** Require
M5 − G to have a 95% upper limit below zero on general or rare RMSE;
neither pooled RMSE may worsen. Reject any increase in low RMSE,
validation-low RMSE or low MAE, or any E/S metric worse in all seeds.
Review the sensitivities even if these numeric criteria pass. Preserve
the stronger −5 / −10 / +2 research margins separately. The intervals
condition on these fits, DEV has already informed the research
question, and physical qualification remains independent. No locked
observations, architecture tuning or checkpoint selection.

**Replay.** Keep the signed G control and its prediction root
`$C/loup-f3r-mature/development/curated-e24` intact. After all six new
fit receipts are available, use the same guarded trillian device.
`PREP` and `PROOF` are the approved SHA256 digests of the trainer's
`prepared.json` and the independent `loup-f3r-scale-audit-v1/audit.json`.
Start with a fresh `OUT`. `predict` skips archived G points and computes
only the union of missing time points and the fixed milestones.
`score` also requires the signed trainer report `results/scale_e24.json`.

```sh
D=tools/loup_f3r_data/scale_development.py
R="$C/loup-f3r-scale-e24"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -B "$D" audit "$R" "$OUT" --prepared "$PREP" --proof "$PROOF" || exit
for run in G-42 M3-42 M5-42 G-43 M3-43 M5-43 G-44 M3-44 M5-44; do
  python3 "$GPU_GUARD" "$PY" -B "$D" predict "$R" "$OUT" \
    --prepared "$PREP" --proof "$PROOF" --runs "$run" || exit
done
"$PY" -B "$D" score "$R" "$OUT" --prepared "$PREP" --proof "$PROOF" &&
  "$PY" -B "$D" verify "$R" "$OUT" --prepared "$PREP" --proof "$PROOF"
```

### Static expansion results

**The 5M pool improved rare-site force error but did not clear the
further-scale screen.** The extra static frames added neither parents nor
formulas. [Verified scores](scale_development.json), SHA-256
`e972fe120c64cba7cf93e2e371c3409a02fc8025fa3c8bdd822148e8efad247f`,
bind the native training report `2735f2d5190b…`, independent admission
`e77697646997…` and preparation `161426b2af3a…`. The signed G predictions
and all new predictions used the same guarded RTX A4000 on trillian.

Final EMA component force RMSE (meV/Å), pooled across the three fits.
Brackets are conditional 95% paired formula intervals, **not** uncertainty
over future training seeds. The final column gives RMSE changes at equal
updates in seed order 42/43/44. Differences use unrounded errors.

| DEV mask | G | M3 | M5 | M5 − G [limits] | Per seed |
|---|---:|---:|---:|---:|---:|
| General | 206.74 | 206.95 | 206.52 | −0.22 [−1.07, +0.60] | +0.53 / −0.42 / −0.79 |
| Rare | 344.79 | 340.12 | 338.18 | −6.61 [−13.12, −1.01] | −4.85 / −6.65 / −8.32 |
| Low | 144.47 | 145.99 | 147.90 | +3.43 [−1.48, +8.21] | +2.77 / +7.38 / +0.06 |
| Validation low | 107.78 | 105.46 | 109.36 | +1.58 [−4.57, +10.74] | −2.83 / +8.06 / −0.66 |

* Rare-site M5 − G at E12/E20/E24 was −3.88/−8.36/−6.61. At E24,
  dropping one formula at a time kept it between −7.08 and −4.69;
  the retained panel gave −7.38 [−14.26, −1.48]. Neither M3 − G
  (−4.67 [−10.91, +0.58]) nor M5 − M3 (−1.94 [−5.37, +1.34])
  separately resolved the rare improvement.
* M5 − G MAE changes in table order were −0.42, −2.95, **+0.52**
  and −0.18. Low RMSE increased in all seeds, but the formula interval
  included zero. Omitting one formula gave +2.05 to +4.16 for low;
  validation low ranged from −2.36 to +2.99 and gave just +0.03 on
  retained support. The low masks overlap; they are not replications.
* Exploratory low RMSE changes: G-seen/unseen +1.53/+4.64, force norm
  below/at least 0.1 eV/Å +1.55/+5.38, oxygen/other +5.20/+2.25.
  CN < 3 gave +12.31 [−2.01, +26.46] at 2,255 sites versus −0.34
  at 7,496 other sites. None of these subgroup intervals excluded zero.
* Pooled MatPES/OMat24 energy RMSE changed by −1.685/−0.959 meV/atom
  and stress by −2.627/+0.103 meV/Å³. OMat24 stress increased slightly
  in **all three** fits (+0.083/+0.110/+0.115). This, low and
  validation-low RMSE, and low MAE failed the predeclared safeguards.
  None of the stricter −5/−10/+2 force margins were met either.
* Common native training ceilings were 530.31/438.79/431.09 s by seed.
  G/M3/M5 reached E23/E23/E24 for each: M5 − G became
  −0.57/−7.40/+2.91/+1.81 in table order. Small timing differences
  cost a full checkpoint, so this is a sensitivity, not a speed ranking.

## X3 companion: equal-size replacement protocol

[Separate evaluator](../../tools/loup_f3r_data/x3_development.py). Ask whether
replacing the **last 83,971 static additions** of M3 with the complete
admitted dynamic tranche helps at three million total frames. The guarded
G rows, MatPES inputs, native V42 build, initial checkpoints, seeds and
E24 update budget stay fixed. The substitution changes chemistry, parent
coverage, forces, sizes, atom and edge counts; this is **not** a controlled
estimate of a temperature effect. It cannot change the prior M5 decision.

Require the separate admission proof and the signed static study before
scoring. Check that the added dynamic formulas do not cross either DEV
head. Retain the same G formula, source, oxygen, coordination and force
strata. The main companion contrast is terminal X3 − M3; X3 − G gives
context. Also score the last whole epoch of each arm within the shortest
terminal training time of that seed, no interpolation. Reuse authenticated
predictions from the G and static campaigns. Do not select checkpoints.

Use the same conditional paired formula intervals, influence checks,
full and retained masks, per-seed E/F/S and further-scale numeric screen
as above, applied to **X3 − M3**. An advantage over G alone is insufficient.
Use the same DEV labels, no locked scoring and no changes to any primary
inputs, predictions, scripts or receipts.

```sh
D=tools/loup_f3r_data/x3_development.py
R="$C/loup-f3r-x3-e24"
OUT="$C/loup-f3r-mature/development/x3-e24"
# Set PRIMARY to the published scale_development.json digest, PREP to the
# signed X3 prepared.json digest and PROOF to the independent X3 audit digest.
x3_eval() {
  "$PY" -B "$D" "$1" "$R" "$OUT" --prepared "$PREP" --proof "$PROOF" --primary "$PRIMARY"
}
x3_eval audit
for s in 42 43 44; do
  python3 "$GUARD" "$PY" -B "$D" predict "$R" "$OUT" \
    --prepared "$PREP" --proof "$PROOF" --primary "$PRIMARY" --runs "G-$s" "M3-$s" "X3-$s"
done
x3_eval score
x3_eval verify
```

### X3 companion results

**The substitution did not demonstrate an improvement over M3.** All four
terminal RMSE intervals include zero. [Verified scores](x3_development.json),
SHA-256 `bab53ce3c4009d50bab2d2f58ff04703c829c16c199e4bf98d2745906f6c5d22`,
bind the primary scores above, training report `4dbdc4a5635f…`, admission
`3e54488732db…` and preparation `3f81fb8c4bb7…`. The substitution added
51,374 parents and 50,696 reduced formulas relative to the OMat pool.
No dynamic formula crossed the two DEV heads, so G availability strata
did not change. Only the six X3 E23/E24 checkpoints required new inference.

Force RMSE in meV/Å, same conditional intervals as above. Seed order
42/43/44. Deltas are computed before rounding.

| DEV mask | X3 | X3 − M3 [limits] | Per seed vs M3 | X3 − G [limits] |
|---|---:|---:|---:|---:|
| General | 206.58 | −0.38 [−1.18, +0.30] | −0.85 / +0.32 / −0.59 | −0.16 [−0.97, +0.67] |
| Rare | 341.45 | +1.33 [−2.24, +4.97] | −0.21 / +1.95 / +2.25 | −3.34 [−8.52, +1.38] |
| Low | 146.90 | +0.91 [−2.10, +3.85] | +5.14 / −1.45 / −1.02 | +2.43 [−2.09, +6.45] |
| Validation low | 107.01 | +1.55 [−1.90, +5.67] | +1.07 / −2.85 / +6.15 | −0.77 [−7.39, +6.66] |

* X3 − M3 MAE changes were −0.12/+1.57/+0.23/+0.30 in table order.
  Pooled MatPES/OMat24 energy RMSE rose +2.533/+0.123 meV/atom and
  stress +0.583/+0.069 meV/Å³. OMat24 stress rose for each seed
  (+0.035/+0.052/+0.121). The further-scale screen failed; of the
  stricter force margins only the +2 low ceiling was met.
* Dropping one formula gave low RMSE changes of +0.27 to +1.33.
  Validation low changed sign on retained support (−2.56 [−5.96, +0.43]).
  Exploratory low changes were +1.52/+0.62 for G-seen/unseen,
  −1.40/+3.23 below/at least 0.1 eV/Å, +0.62/+1.06 below/at least
  three neighbours and +1.13/+0.77 for oxygen/other. None resolved.
* G/M3/X3 reached E23/24/23, E24/23/23 and E23/24/23 by seed at
  532.05/439.83/431.60 s ceilings. X3 − M3 was then
  −0.25/+1.35/+1.18/+1.72 in table order. This concerns one fixed
  substitution and budget, not the general value of dynamic data.

## Parent-balanced architecture and exposure protocol

[Evaluator](../../tools/loup_f3r_data/rotate_development.py) ·
[Paired contrasts](../../tools/loup_f3r_data/rotate_effects.py).
Freeze two experiments in order. **The second is a dose diagnostic even
when neither architecture qualifies.** A larger campaign is a different
decision. The earlier G, static scale and X3 scores do not enter the
architecture contrast.

### E24: matched capacity test

Use three paired seeds (42, 43, 44), four fresh fits per seed on one
device within seed. All load identical signed M5 TRAIN bytes and the same
seed's guarded G epoch-zero V42 checkpoint. R is V42. B is V44, retaining
the shared prefix and adding a species-conditioned angular-product branch
with a zero initial mixer. Check both live and EMA, initial predictions,
activation and numerical validity. Do not silently drop a failed seed or
substitute a different start. Match native optimizer, schedule, losses,
batch 256 and 98,304 updates; use only the completed E24 EMA.

* **F** cycles the 1,474,560 G ordinary OMat rows across 1,474,556 parents.
  One parent has five G rows and cycles them in **both** modes.
* **T** rotates 4,137,311 eligible ordinary rows within those same
  parents. Exclude 318,088 additions anchored only in protected G.
  This is not sampling all five million rows. Match each slot's parent,
  head, protected order and low replay to F, not the atoms or labels.
  Within each mode match **every ordered UID** across architectures.
  The per-epoch quotas are 315,276 MatPES + 65,536 low replays, 438,439
  ordinary OMat and 229,325 protected OMat. Parent balance applies to the
  ordinary slots only, not the unchanged protected suffix.
* Primary **BT − RT**. Report BF − RF, RT − RF, BT − BF and
  **(BT − RT) − (BF − RF)**. A negative interaction means rotation
  favours B more than R, not necessarily that either improvement resolves.
  Also score the latest whole epoch of each fit within that seed's
  shortest terminal native train time across the four; report attained
  epochs and times, not extrapolated equal-cost scores. Wall time is separate.

Use signed long120 DEV only. Keep full, retained and exploratory low masks
from the static study. Validation low uses upstream validation provenance;
it overlaps full low and is not an independent replication or the native
512-frame training monitor. Report force-component RMSE/MAE, per-seed
changes, omit-one-formula influence and full-head E/F/S. Pool seed errors,
not predictions. For each mask apply the same 2,000 paired reduced-formula
resamples as `paired_screen.py` (RNG 20261217), carrying **all cells**
together and recomputing nonlinear scores before taking contrasts. Use
central 95% percentile limits conditional on these three fits. The interaction
is not a difference of interval endpoints. Secondary contrasts and masks are
descriptive, not opportunities to change the decision.

### Numeric decision, diagnostic branch and physics

Apply the established −5/−10/+2 meV/Å research margins to **candidate
minus competitor on T** in either direction, not to an unmatched historical
baseline. For a directional numeric win require all of:

1. Both general and rare RMSE meet the margins, upper paired limits are
   strictly negative, and each improves in at least two seeds. Neither
   reverses sign on retained support or at the common training clock.
2. No pooled worsening of low RMSE, validation-low RMSE or low MAE.
   Low RMSE must not worsen for at least two seeds. Report strict low
   improvement separately; the +2 exploratory tolerance cannot excuse
   an increase here.
3. No head has energy or stress RMSE increase in every seed.

No automatic incumbent victory on a tie. For H72 use **B by default**,
or R on an explicit reverse numeric win. Technical rejection (nonfinite
training or repeated trained-derivative failure) is not a comparative
victory: stop and resolve the fault before launch. Any exceptional
diagnostic switch must be documented separately. H72 is conditional on
this choice; it is not an independent confirmation of the chosen model.
A numeric result alone never authorizes further scaling. Require physics
improvement or a specifically isolated actionable cause, with **no**
relaxation of the [numerical and physical gates](README.md#decision-gates).
No production promotion unless every required 1 fs, 10 ps start passes.

### H72: exposure diagnostic, not model selection

Start the chosen F/T pair **afresh** from the same common initial states,
with 294,912 updates and the longer horizon's annealing. Repeat the
E24 parent/slot, head, low and protected schedule three times, continuing
the configuration cursor across repeats. Compare completed H72 final
EMAs with the **completed E24** fits of the same architecture, never the
intermediate epoch 24 of H72. Report T − F at each horizon, both within-mode
changes, **(T − F)72 − (T − F)24** and the descriptive T72 − F24 comparison.
Use a separate minimum terminal training clock across the two H72 fits per
seed for the time sensitivity.

For a parent visited *v* times at E24 (7 or 8), H72 gives exactly *3v*
ordinary slots. Each of the **1,073,202 three-configuration parents**
thus contributes *v* visits to **every** T configuration: the same as
that parent's single G row in F24. This identity holds from initialization,
not for arbitrary sliding windows. The 223,844 singlets and 8,090
doublets receive more visits per row; the 169,419 quartets receive fewer.
The single five-row G family already rotates in F, so report it separately.
Publish dose distributions for every multiplicity. There is **no** global
per-UID match. More presentations also change the learning-rate path and
repeat MatPES and protected data. The interaction asks whether extra budget
helps rotation beyond ordinary repetition; a null result does not prove a
capacity ceiling. No second H72 architecture is inferred from this pair.

### Replay

Use the approved engine, training report, input proof and matched runner
for that horizon in a separate evaluator snapshot. Use the same signed
G and long120 archive as above. The CPU admission audit checks the build,
all terminal models, each ordered architecture draw, cyclic parent and
low replay, and dose distributions. H72 also requires the published
`rotate_development_e24.json` digest and original E24 predictions.
Only `predict` uses the GPU, on explicit handoff and a fresh idle check.
Do not run both horizons concurrently. Use a fresh `OUT` for each study.

```sh
D=tools/loup_f3r_data/rotate_development.py
# Set E=24 and names="RF RT BF BT"; later E=72 and names to just the
# chosen pair. TRAINING is the released rotate_e${E}.json SHA-256.
R="$C/loup-f3r-rotate-e$E"
OUT="$C/loup-f3r-mature/development/rotate-e$E"
set -- "$R" "$OUT" --training "$TRAINING"
if [ "$E" = 72 ]; then set -- "$@" --e24 "$E24_DEV"; fi
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" audit "$@"
for s in 42 43 44; do
  for a in $names; do
    python3 "$GUARD" "$PY" -B "$D" predict "$@" --runs "$a-$s"
  done
done
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" score "$@"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" verify "$@"
```

### E24 result: V44 improves all four masks but misses both target gains

[Verified E24 scores](rotate_development_e24.json) · SHA-256
`6166d369a4e7256813ad55fedab4982688f4d82dd81e3adc709b09f52d455460`.
The 12 signed fits (`02a1b04972cd…`, native `fee3e1710f…`) passed the
matched-draw and activation checks. Guarded trillian inference scored
12 terminal EMAs and nine additional common-clock checkpoints. Each
architecture saw the same ordered configurations within mode. F and T
had identical UIDs for the first three epochs and identical parent slots
throughout. For multiplicities 1/2/3/4/5, visits per eligible T row were
7–8 / 3–4 / 2–3 / 1–2 / 1–2. F gave each G row 7–8 visits except for
the five-row parent (1–2); the additions received zero.

Component force RMSE (meV/Å) after 98,304 updates. Brackets are conditional
95% paired formula limits. RF/RT are V42, BF/BT V44; F uses the G rows,
T rotates within the same parents. Contrasts use unrounded errors.

| Mask | RF | RT | BF | BT | Primary BT − RT [limits] | Seeds 42 / 43 / 44 |
|---|---:|---:|---:|---:|---:|---:|
| General | 206.68 | 206.03 | 203.32 | 202.50 | −3.53 [−4.53, −2.54] | −2.63 / −3.66 / −4.31 |
| Rare | 341.45 | 341.20 | 337.65 | 335.25 | −5.95 [−9.35, −2.55] | −7.31 / −6.80 / −3.74 |
| Low | 149.00 | 148.31 | 142.27 | 138.81 | −9.50 [−14.23, −4.83] | −9.16 / −8.25 / −11.10 |
| Validation low | 107.14 | 109.17 | 103.47 | 101.69 | −7.48 [−15.24, −1.25] | −6.71 / −6.52 / −9.16 |

**Neither direction cleared the numeric rule.** V44 improved each mask
in every seed and passed the safeguards. General and rare gains fell
short of 5 and 10 meV/Å respectively. The predeclared H72 diagnostic
therefore uses B by default, not because it qualified for scaling.

| RMSE change | General | Rare | Low | Validation low |
|---|---:|---:|---:|---:|
| BF − RF | −3.36 | −3.81 | −6.72 | −3.67 |
| RT − RF | −0.64 | −0.26 | −0.69 | +2.02 |
| BT − BF | −0.82 | −2.40 | −3.47 | −1.78 |
| Interaction | −0.17 [−1.05, +0.72] | −2.14 [−7.56, +2.76] | −2.78 [−7.46, +1.86] | −3.80 [−11.15, +1.37] |

Rotation reduced general RMSE slightly in both backbones. For B it also
reduced low RMSE (−3.47 [−6.02, −0.82]). **None of the interaction
intervals excluded zero**: a larger measured rotation gain in B does not
establish a different response to rotation.

* BT − RT MAE changed by −2.43/−4.95/−4.06/−2.52 in mask order.
  Removing one formula kept all four RMSE changes negative. Retained
  general, rare and validation-low RMSE changed by −3.70, −5.46 and
  −4.71; the last interval [−11.09, +0.14] included zero.
* Exploratory low RMSE changed by −8.32/−10.53 for G-seen/unseen,
  −9.65/−9.72 below/at least 0.1 eV/Å, −14.41/−7.56 below/at least
  three neighbours and −12.02/−7.82 for oxygen/other. Upstream
  validation **and** unseen had only 29 formulas (415 sites), with
  +3.76 [−3.95, +9.86]; broad improvement is not uniform evidence.
* Pooled full-head MatPES/OMat24 energy RMSE changed −5.720/−0.904
  meV/atom and stress −5.839/−0.090 meV/Å³. OMat24 stress increased
  by 0.006 for seed 42. Neither head worsened in every seed.
* BT took 604.40/491.36/485.15 native training seconds versus RT
  538.42/441.36/432.62. At the four-arm ceilings 536.31/441.05/432.62 s,
  both B cells reached E21; RF reached E24/24/23 and RT E23/23/24.
  BT − RT remained negative: −2.67/−5.15/−7.88/−6.40, with all four
  paired intervals below zero. This whole-epoch sensitivity changes
  schedule position and is not an inference-speed measurement.

### H72 result: extra updates helped general forces, but the low-force advantage reversed

[Verified H72 scores](rotate_development_e72.json) · SHA-256
`58d7e33ec53bff34340388563e600bebafa57e27f56810eea60c167030df7f24`.
Six complete V44 fits (`d8ccabe99587…`), compared with the completed
E24 controls above. The table gives component RMSE in meV/Å. Changes use
unrounded errors; the last column subtracts the E24 rotation effect
from the H72 rotation effect. Intervals condition on these fits.

| Mask | BF72 | BT72 | BF72 − BF24 | BT72 − BT24 | BT72 − BF72 [limits] | Interaction [limits] |
|---|---:|---:|---:|---:|---:|---:|
| General | 198.75 | 198.33 | −4.57 | −4.18 | −0.42 [−1.10, +0.27] | +0.40 [−0.62, +1.47] |
| Rare | 335.28 | 329.01 | −2.36 | −6.24 | −6.28 [−11.65, −0.98] | −3.88 [−9.37, +1.39] |
| Low | 135.18 | 139.36 | −7.09 | +0.55 | +4.17 [+0.83, +8.20] | +7.64 [+3.11, +12.54] |
| Validation low | 96.76 | 99.17 | −6.71 | −2.52 | +2.41 [+0.07, +5.01] | +4.19 [+0.74, +8.09] |

**Budget matters.** General RMSE fell for every seed in both modes.
The longer T schedule also reduced rare RMSE by 6.24 [1.29, 10.48].
That is not evidence that T benefits *more* from lengthening than F on
rare sites: the interaction spans zero. BT72 − BF24 was
−4.99/−8.64/−2.92/−4.30, changing both the budget and the data.

**Low sites tell a different story.** Rotation's low RMSE change went
from −3.47 at E24 to +4.17 at H72 (+5.34/+4.84/+2.32 by seed).
The difference mainly reflects improvement with F (−7.09 [−10.81, −3.56]),
not a resolved absolute worsening with T (+0.55 [−3.72, +5.08]).
Omitting one formula left the interaction between +5.91 and +8.31.
Low MAE also showed an interaction of +1.95 [+0.33, +3.61], though
its H72 T − F change alone was +0.93 [−0.16, +2.14].

* At common clocks of 1812.66/1476.09/1455.50 native training seconds,
  BF reached E71/72/72 and BT E72/71/71. T − F became
  −0.47/−4.91/+4.19/+2.43. Only low still excluded zero
  [+0.85, +8.32]. Retained general/rare/validation-low at the terminal
  were −0.34/−4.36/+2.51, all intervals crossing zero.
* Exploratory H72 low changes: seen/unseen +1.91/+5.57, force norm
  below/at least 0.1 eV/Å +2.45/+5.95, oxygen/other +5.30/+3.42,
  CN < 3 +11.12 [+1.66, +23.21] versus +1.23 otherwise.
  These subgroups overlap. Full-head MatPES/OMat24 energy RMSE
  changed −0.096/−1.299 meV/atom and stress +0.261/+0.024 meV/Å³.
* T72 visits per configuration at multiplicities 1/2/3/4/5 were
  21 or 24 / 10–12 / 7–8 / 5–6 / 4–5. F72 gave each G row 21 or
  24 visits except 4–5 in the five-row family. Of the 3,219,606
  triplet configurations, 438,723/437,997/438,048 received eight
  visits by seed, the rest seven. Each matched its own parent's F24
  dose. These are TRAIN exposure counts, not a triplet-only DEV panel.

The data support continued learning at fixed V44 capacity. They do
not isolate model capacity from annealing or establish a preferred
long-horizon architecture. This diagnostic grants no scaling approval.

## Separate V45 higher-order alternative: E24 preregistration

[CT evaluator](../../tools/loup_f3r_data/alternative_development.py).
Freeze this exploratory hypothesis **after** the V44 result but before
V45 training. C adds a higher-order angular branch to B. Train only CT,
three fresh E24 fits on the same T slots, seeds, devices, initialization
prefix, optimizer and update budget. Use the existing signed RT and BT
fits above, never refit or replace controls. No F, interaction or H72
claim follows from this comparison. It cannot change the prior exposure
diagnostic, and repeated use of long120 is not a new held-out test.

**Primary CT − RT**, plus the paired CT − BT increment. Use the same
E24 full masks, paired formula limits, per-seed RMSE/MAE, low strata,
retained support, influence and E/F/S. Use a separate three-way native
clock: latest whole epoch at or below the shortest of RT, BT and CT in
each seed. Reuse authenticated predictions, running only missing
checkpoints with each architecture's original signed executable.
Report uncertainty even when a difference from B is small.

Apply the same directional numeric rule as above to CT − RT: require
both −5/−10 force margins, negative upper limits and consistent seeds,
no general/rare reversal on retained support or at the new common clock,
no low RMSE, validation-low RMSE or low MAE regression, low seed
consistency and no all-seed E/S deterioration. Also require CT to match
or improve BT's **terminal** pooled general, rare and low RMSE, without
a tolerance. Common-time CT − BT is descriptive, not another veto.

For further scaling also require independent technical and contact
checks, lower median and worst 10 ps peak excursions than RT on **both**
cells, and no worse median or worst on either cell than BT with at least
as many passing starts as BT. Report any 200 fs deterioration. No numeric
win implies authorization; every required 10 ps start must still pass
for production.

Replay with the original signed rotation archive and separate CT native
build. Only `predict` needs an explicitly released idle guard. `TRAINING`
is the approved `results/ct_e24.json` digest, not the prior E24 digest.

```sh
D=tools/loup_f3r_data/alternative_development.py
R="$C/loup-f3r-ct-e24"
OUT="$C/loup-f3r-mature/development/ct-e24"
set -- "$R" "$OUT" --training "$TRAINING"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" audit "$@"
for s in 42 43 44; do
  python3 "$GUARD" "$PY" -B "$D" predict "$@" --runs "RT-$s" "BT-$s" "CT-$s"
done
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" score "$@"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" verify "$@"
```

### CT result: better general forces, but no numeric win

The [E24 receipt](ct_development_e24.json) uses signed training report
`75d038d5737a…`, C engine `7f46f5007c9b…` and the archived R/B predictions.
Only six C checkpoints required inference (E20 and E24, guarded trillian
RTX A4000). The first CPU aggregation passed the archived fit tuple unpacked
to a reader expecting one tuple. Correcting that call required no inference
or protocol change. Score and replay of the saved predictions
both gave `6f6882fd4afed34d3b0c8d1507660105b0fa97260aea249fc94b5ea515993391`.

Terminal component force RMSE (meV/Å); brackets are paired 95% formula
bootstrap limits conditional on these three fits per arm, not uncertainty
over new seeds. This reuses the same DEV labels as the R/B comparison.

| mask | RT | BT | CT | CT − RT | CT − BT |
|---|---:|---:|---:|---:|---:|
| general | 206.03 | 202.50 | 200.18 | −5.85 [−6.86, −4.84] | −2.32 [−3.13, −1.50] |
| rare | 341.20 | 335.25 | 333.21 | −7.99 [−11.82, −4.14] | −2.04 [−5.15, +1.33] |
| low | 148.31 | 138.81 | 139.87 | −8.44 [−12.92, −4.31] | +1.06 [−1.36, +3.64] |
| validation_low | 109.17 | 101.69 | 103.59 | −5.58 [−11.58, −0.78] | +1.90 [−0.38, +4.39] |

CT improves on RT in every seed on all four masks but misses the **−10
rare** point threshold. Against BT the general gain repeats across seeds;
rare changes by −0.90/+2.86/−8.12 and low by +1.84/+1.44/−0.11 in seed
order. The low point estimate fails the **no increase vs BT** requirement
even though the interval does not establish harm. Omitting any single
formula leaves CT−BT low at +0.67 to +1.51. Seen/unseen low changes are
+2.20/+0.48; these subgroups are descriptive. In table order CT force MAEs
are 127.70/228.40/74.17/53.36, changing by −4.23/−6.02/−3.50/−2.06 vs RT
and −1.80/−1.07/+0.55/+0.47 vs BT.

On retained general/rare sites CT−RT is −6.09/−7.62 and CT−BT is
−2.38/−2.16. At common training budgets 538.42/441.36/432.62 s the latest
eligible epochs are RT24/BT21/CT20 for each seed. In table order CT−RT is
−4.05/−6.19/−6.27/−4.65 and CT−BT is −1.70/−1.38/+2.17/+1.91.
These are whole-epoch comparisons, not interpolated equal-time scores.

Terminal MatPES/OMat24 energy RMSE changes (meV/atom) are −6.604/+0.046
vs RT and −0.884/+0.950 vs BT; stress (meV/Å³) −6.971/−0.079 vs RT and
−1.132/+0.011 vs BT. No head triggers the three-seed E/S veto vs RT;
OMat24 energy is worse than BT in all three seeds. Neither the general
gain nor a separate physics result can override the two failed criteria.

## V46 MIRAP-S on the T recipe: preregistration

**Question.** How does the local architecture of [Wu et al., arXiv:2612.16718,
Supplement S1](https://arxiv.org/abs/2612.16718) perform when fitted on our
data with our objective and optimizer? Primary contrast **MT − BT** (V44),
with MT − CT (V45) and MT − RT (V42) as context. Negative means lower
error. Use the completed epoch-24 EMA, seeds 42/43/44, with no tuning,
replacement seeds, best-epoch selection, promotion rule or scaling decision.
Only MT is fitted. The [R/B](rotate_development_e24.json) and
[C](ct_development_e24.json) controls are authenticated historical fits,
not new replications. Neither this test nor a difference from the paper's
reported MAEs identifies the effect of replacing our training recipe.

### What matches and what does not

* Match the [signed T draws](ROTATE.md#native-train-proof) in every epoch:
  1,048,576 presentations × 24, 98,304 updates of 256 frames. Require the
  same ordered native draw and parent hashes, linked UID, low and mandatory
  slot digests, structures and atoms. Keep the two heads, E0, TRAIN labels,
  weights and optimizer settings fixed: centered blocked SOAP refreshed
  every 32 steps, warm cosine 0.003 → 0.0001 and EMA 0.98.
* The physical targets are energy per atom, every Cartesian force component
  and six tensile stress components, not paper-specific label transforms.
  Each frame contributes `w × [(ΔE/n)² + (20/36) ΣΔF² + (100/6) ΣΔσ²]`
  with its original weight once, unit head weights and no robustification.
  `--force-sites 12` fixes a divisor, not a subsample.
* Unlike C's lift, M takes only the signed G vocabulary, heads, weights of
  the heads in the loss and reference energies, **not learned parameters**.
  Fit the descriptor means and inverse spans on the 4,681,912 distinct
  eligible TRAIN frames, once each, never DEV. M uses its own initial
  weights, feature scale and GPUMD ZBL (`# zbl=3`, controls `# zbl=2`).
  The residual labels therefore differ; compare full predictions with
  each core included exactly once. This is not a one-component ablation.
* The sole graph exception is architectural: M uses one 6 Å list and a
  5 Å angular subset, not the controls' two edge lists. Check cumulative
  radial and angular counts against the independent census, not against
  the controls. Second-list and tail counts must be zero.

### Fixed evaluation and cost sensitivity

Use only the original 3,584-frame long120 DEV panel, never lock labels.
Report all four full force masks (general, rare, low, validation_low) and
all sites separately for MatPES and OMat24. Validation low overlaps low;
some low formulas occur in TRAIN. This is reused development evidence.
Compute component RMSE and MAE per seed and pooled over errors, **not**
averaged predictions. Recompute each contrast within 2,000 paired
reduced-formula resamples (seed 20261217), carrying all arms and seeds
together. Central 95% limits condition on these fits, not new seeds.
Report per-head EMA energy and stress RMSE by seed and pooled in quadrature,
with paired changes. The signed historical logs have only aggregate E/S;
there is no formula-level E/S interval.

Independently recompute, for each seed, the minimum terminal native
`train_s` across **all four** T fits. Score each arm's latest complete
epoch at or below it, reporting the actual epoch, seconds, budget fraction
and next boundary when present. No interpolation or borrowing the old
three-arm clock. Check device, clock definition and endpoint compatibility;
wall time, including setup, is separate. This secondary comparison changes
update counts and annealing progress and is not an MD benchmark.
Reuse authenticated predictions where possible. If a valid paired endpoint
is unavailable, report the limitation rather than replace the control.

### Hardware amendment before scoring

The first MT-44 process on leeloo yielded with guard exit 75 **before
epoch zero or any update**. The [training amendment](MT.md) moves only
MT-44 to the signed MT-43 device on leto (same RTX 4000 Ada model, driver
and sm89 binary, different UUID). Bind `relocation.json` SHA-256
`c8b4a166d75287ed059b6dac4bd1ec259a6374c3327714b5a49d6b926612501f`,
including the interrupted attempt, prepared release and completed 42/43
fits. Keep the 44 initialization, draws, schedule and reference models.
This is a hardware change, not selection or a fourth fit.

The equal-update E24 comparison stays at three seeds. **Only seeds 42/43
enter paired training-time effects and their formula intervals.** Seed
44's clock boundaries are descriptive, not device-matched. Keep actual
endpoint times and training wall seconds separate; the one-time descriptor
normalization is part of MT wall time, not native update seconds.

### Replay

Use the signed MT runner and [DEV evaluator](../../tools/loup_f3r_data/mirap_development.py).
Bind the independent census (`298b3327eac0…`, FP64 geometric angular
membership), the rotation proof and both previous DEV receipts. The
original CT replay stays available at `5bce19de01`; the explicit core
check defaults to 2 there and in the current historical readers.
`TRAINING` is the approved `results/mt_e24.json` SHA-256. Use a fresh
output directory alongside `rotate-e24` and `ct-e24`. Only `predict`
needs the explicitly released, idle GPU. It skips archived points.

```sh
D=tools/loup_f3r_data/mirap_development.py
set -- "$C/loup-f3r-mt-e24" "$C/loup-f3r-mature/development/mt-e24" --training "$TRAINING"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" audit "$@"
for s in 42 43 44; do
  python3 "$GUARD" "$PY" -B "$D" predict "$@" --runs "BT-$s" "CT-$s" "RT-$s" "MT-$s"
done
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" score "$@"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" verify "$@"
```

### MT result: lower OMat24 energy error, higher force errors

At equal updates, MT had higher force RMSE **and** MAE than BT on all
four masks in each seed. The OMat24 energy comparison went the other way
in every seed. This tests the MIRAP-S implementation on the local T recipe,
not the paper's training results or the effect of changing optimizers.

[DEV receipt](mt_development_e24.json), SHA-256
`2126eefec976b248b4ee9cea524f48167dbdc6a5acd09789ae317fddc0bd2673`
(score and fresh CPU replay identical). [Training report](MT.md)
`98ad127eaf54…`, native `da894189d2…`, evaluator `d07e6529f8`.
The four-way audit verified the signed draws, graph exception, one host
change and terminal checkpoint identities. On guarded trillian (RTX A4000)
we reused all nine control E24 predictions and evaluated three MT EMAs plus
nine earlier control EMAs. Native full-head forces agreed with the CSV
reduction within the evaluator's 0.0055 meV/Å tolerance.

E24 component force errors (meV/Å), pooled across seeds 42/43/44.
Brackets are conditional 95% paired formula limits. The receipt gives
per-seed values and both intervals for all contrasts.

| Mask | MT RMSE / MAE | MT − BT RMSE | MT − BT MAE | ΔRMSE vs CT / RT |
|---|---:|---:|---:|---:|
| General | 214.30 / 136.78 | +11.80 [9.88, 13.63] | +7.28 [6.42, 8.12] | +14.11 / +8.26 |
| Rare | 353.91 / 243.42 | +18.66 [12.02, 25.90] | +13.94 [10.18, 17.81] | +20.70 / +12.71 |
| Low | 158.39 / 82.60 | +19.58 [4.69, 37.68] | +8.99 [5.83, 12.27] | +18.52 / +10.08 |
| Validation low | 107.09 / 58.09 | +5.40 [−0.61, 11.03] | +5.20 [2.40, 7.87] | +3.50 / −2.08 |
| MatPES all | 160.76 / 86.38 | +19.33 [5.92, 35.64] | +9.44 [6.40, 12.44] | +18.93 / +11.08 |
| OMat24 all | 242.59 / 153.86 | +12.58 [10.86, 14.41] | +7.97 [7.20, 8.79] | +14.99 / +8.97 |

Low RMSE is sensitive to individual formulas: MT−BT is +31.21/+10.02/+16.90
by seed; omitting one formula ranges from +11.51 to +22.26 pooled. The
validation-low RMSE interval includes zero despite three positive changes.

| Full-head E24 RMSE | MT | Δ vs BT | Δ vs CT | Δ vs RT |
|---|---:|---:|---:|---:|
| MatPES energy (meV/atom) | 104.812 | +6.352 | +7.236 | +0.632 |
| MatPES stress (meV/Å³) | 8.287 | −1.340 | −0.207 | −7.179 |
| OMat24 energy (meV/atom) | 76.030 | −19.401 | −20.351 | −20.305 |
| OMat24 stress (meV/Å³) | 80.619 | −0.713 | −0.724 | −0.804 |

**Native time sensitivity.** Cells give epoch / attained seconds (% of
that seed's budget). MT reached E24 first. Each earlier control's next
saved epoch exceeded the budget. The receipt includes those boundaries,
terminal train and wall times. MT descriptor preparation added
15.72/15.89/16.23 s to wall time outside these clocks.

| Seed | BT | CT | RT | MT |
|---|---:|---:|---:|---:|
| 42 | 16 / 402.65 (95.2%) | 15 / 398.08 (94.2%) | 18 / 403.40 (95.4%) | 24 / 422.81 (100%) |
| 43 | 16 / 327.43 (94.7%) | 16 / 344.20 (99.6%) | 18 / 330.94 (95.8%) | 24 / 345.61 (100%) |
| 44, crossed devices only | 17 / 343.55 (99.1%) | 16 / 338.11 (97.5%) | 19 / 342.34 (98.8%) | 24 / 346.62 (100%) |

On the **two same-device pairs** (42/43), the general/rare/low/validation-low
MT−BT RMSE changes at E24 are +11.51/+22.58/+20.90/+4.57. At the common
budgets they are **+5.61 [3.59, 7.58] / +10.01 [0.56, 20.15] /
+14.01 [−3.64, 35.20] / −1.52 [−9.10, 5.20]**. Thus the general and
rare gaps narrow but remain positive even against the earlier BT endpoints.
The low RMSE contrasts at these budgets do not resolve. This comparison
uses historical controls with fewer updates and less annealing; it does
not measure accuracy at exactly equal wall time or establish an MD speed.

## MT72: does the force gap narrow with more training?

Preregistered comparison of two **completed schedules**, not a search
over intermediate epochs. Fit only MT72, with the original T recipe.
Compare against the signed BT72 fits and the completed BT24 and MT24
references. Use the same three seeds at both horizons. Authenticate the
starts, frozen S12 statistics, native update counts, head assignments,
ordered draws and geometry census. The 72-epoch schedule has 294,912
updates and 75,497,472 presentations; it repeats the 24-epoch parent
schedule three times while continuing the sibling cursor. Different
annealing and replay counts are inseparable from the longer schedule.

* Primary: **MT72 − BT72**. Also report MT24 − BT24, each model's
  72 − 24 change and **(MT72 − BT72) − (MT24 − BT24)**. For a positive
  E24 gap, a negative interaction means narrowing, not necessarily
  reversal or parity. Do not compare a partially annealed E24 snapshot
  within a longer fit with a completed schedule.
* Use the exact [MT24](#fixed-evaluation-and-cost-sensitivity) long120
  force masks, both full heads and native EMA energy/stress RMSE.
  Carry all four cells and all three seeds together within each of
  2,000 paired reduced-formula resamples; recompute nonlinear metrics
  before contrasts. Report seed deltas and conditional 95% limits for
  force RMSE and MAE. Repeated DEV use is not independent confirmation.
  No locked labels, checkpoint choice or automatic scale-up.
* Exploratory clock: recompute each horizon's two-arm minimum terminal
  native `train_s` per seed. Compare only runs on the same physical GPU
  and driver, at the latest complete epoch of each arm within the bound.
  Report actual seconds, fractions and next boundaries; no interpolation,
  extrapolation or reuse of the previous four-arm cutoff. A crossed
  device does not disqualify an equal-update result but is not a timing
  pair. Keep descriptor setup and whole-process wall time separate.
* Late progress: on the same native **VALID** monitor (512 frames per
  head, distinct from long120), report E60, E66 and E72 and fit the
  ordinary least-squares slope against epoch across **all 13** final
  E60–72 EMA readings for E/F/S per head, per seed and pooled in
  quadrature. This is descriptive: adjacent readings are correlated,
  the learning rate is decaying, and neither a flat late window nor
  a 24→72 endpoint change establishes an optimization or capacity limit.

### Horizon replay

Use the [paired evaluator](../../tools/loup_f3r_data/mirap_horizon.py)
with the approved `results/mt_e72.json` digest and original runner. It
binds the independent 216-row census `0b52b9abc204…`, BT72 DEV
`58d7e33ec53b…` and MT24 DEV `2126eefec976…`. Keep a fresh output folder
alongside the read-only prior studies. Only `predict` uses a GPU; it
requires an explicit idle handoff and computes only missing points.

```sh
D=tools/loup_f3r_data/mirap_horizon.py
set -- "$C/loup-f3r-mt-e72" "$C/loup-f3r-mature/development/mt-e72" --training "$TRAINING"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" audit "$@"
for s in 42 43 44; do
  python3 "$GUARD" "$PY" -B "$D" predict "$@" --seed "$s"
done
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" score "$@"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" verify "$@"
```

### Horizon result: both improve, no resolved narrowing

[Full paired receipt](mt_development_e72.json) · [Native training](mt_e72.json) ·
[Separate TRAIN-only recipe diagnostic](CEILING_SCORE.md)

Both fits improved on general and rare forces. On general, BT improved
by **4.18** [3.14, 5.15] and MT by **4.76** [3.93, 5.59] meV/Å RMSE.
MT still had higher force error at E72. All three seeds agreed on this
direction for general, rare and low RMSE, but not validation-low.
The gap changes for **all four masks, both RMSE and MAE**, include zero:
this experiment does not resolve preferential catch-up or establish parity.

| Long120, meV/Å | BT RMSE 24→72 | MT RMSE 24→72 | MT−BT RMSE at 72 [95%] | Change in gap [95%] | MT−BT MAE at 72 [95%] |
|---|---:|---:|---:|---:|---:|
| General | 202.50→198.33 | 214.30→209.54 | +11.21 [8.87, 13.26] | −0.58 [−1.86, 0.62] | +6.88 [5.99, 7.72] |
| Rare | 335.25→329.01 | 353.91→345.65 | +16.65 [9.42, 24.00] | −2.01 [−9.62, 4.39] | +12.57 [8.97, 16.48] |
| Low | 138.81→139.36 | 158.39→153.76 | +14.40 [2.79, 24.93] | −5.18 [−19.54, 6.96] | +7.72 [4.44, 10.94] |
| Validation-low | 101.69→99.17 | 107.09→101.38 | +2.22 [−5.45, 8.76] | −3.18 [−7.82, 0.59] | +3.52 [1.11, 5.80] |

The energy contrast depends on the head. Final long120 OMat24 energy
RMSE was lower for MT (77.78 vs 91.01 meV/atom), although its own E24
value was 76.03. MatPES energy was higher (101.97 vs 97.22).
Stress RMSE was lower for MT on OMat24 (79.90 vs 81.08 meV/Å³)
and MatPES (7.75 vs 8.21). These are pooled point estimates.

**Clock sensitivity.** All three E72 pairs matched GPU UUID and driver.
MT completed E72 in 1,286.82 / 1,043.51 / 1,023.94 native training seconds;
the last eligible BT epochs were 51 / 50 / 50 at 99.82 / 98.24 / 98.77%
of those times. MT−BT RMSE was +7.71 [5.45, 9.78] general, +11.80
[4.32, 19.37] rare, +13.29 [1.79, 23.76] low and −0.47 [−7.70, 5.99]
validation-low. This compares fully annealed MT to partly trained BT.
The E24 clock comparison used seeds 42/43 only (MT24 vs BT16); do not
subtract the two time sensitivities as a paired trend.

**Late VALID dynamics.** OMat24 force RMSE at E60/66/72 was
202.33/201.57/201.05 (BT) and 215.47/214.03/214.34 (MT) meV/Å.
Descriptive 13-point slopes were −0.083 and −0.072 meV/Å per epoch.
MatPES was much noisier: 368.75/337.96/348.08 and 317.73/320.53/321.16,
slopes −1.636 and +0.178, with mixed signs across seeds for each model.
These monitor readings cannot establish a plateau.

Replayed with evaluator `e9cc48b56c`, training `1a4b051f1fca…`,
admission `2a1461119597…`, receipt `30a99ddc49b1…`. Six missing EMA
points were predicted on the same guarded trillian A4000; all historical
points were read from their original archives. Seed 44 ran only after
three fresh spaced idle checks following a between-job utilization refusal.
CPU re-scoring reproduced the receipt exactly.

## P transfer to the mixed T schedule: terminal-only preregistration

The [small nested study](CEILING_SCORE.md) passed its conditional gate.
Does changing the loss still improve **held-out force and energy errors**
under the full two-head T schedule? P is the only follow-on recipe, with
the original optimizer. See the [native objective and bridge](S29_BRIDGE.md).
There is no selection of training length, optimizer or architecture here.

* B = V44 (BT), S = MIRAP-S (MT). Compare six fresh P fits to the
  six original C controls, not to the nested or H72 models. Require
  byte-identical same-architecture starts, including E0 and frozen
  descriptor statistics, three paired seeds (42–44), identical T order,
  atoms, heads and 98,304 updates per fit. Geometry counts must agree
  **within** architecture. No comparing training-loss values across
  objectives.
* Score **only** the E24 EMA on the same long120 development masks.
  Primary: P−C for each architecture on general OMat24 force RMSE and
  MAE. Report the other masks, both full heads, S−B for each recipe,
  and (S−B)P − (S−B)C. Negative error changes favor P or S respectively.
  Pool component errors across fits, and carry the four cells and all
  seeds through the same 2,000 paired reduced-formula draws per mask.
  Report 95% conditional limits and seed effects. Use native per-head
  energy and tensile-stress RMSE, pooled in quadrature; no frame-level
  intervals on those rounded logs.
* This is **historical control reuse**, not a randomized contemporaneous
  comparison. The first-batch release checks passed on both SM classes
  but do not establish trajectory identity, especially given B's noisy
  first centered SOAP step. Reusing these DEV panels tests transfer to a
  known regime, not independent final-test performance. No clock matching,
  interpolation, tuning, automatic H72 or promotion.

Replay the [P evaluator](../../tools/loup_f3r_data/p_development.py) with
the sealed training reader (`p_transfer.py` SHA-256 `5e98be54d694…`) and
the original sibling archives. Keep `p-e24` beside `nested-v1`, `mt-e24`,
`ct-e24` and `rotate-e24` without overwriting those controls. Supply
`TRAINING` from the independent signature of `results/p_e24.json`.
Only the guarded `predict` stage uses a GPU, after a direct release
and clean idle preflight.

```sh
D=tools/loup_f3r_data/p_development.py
set -- "$C/loup-f3r-p-e24" "$C/loup-f3r-mature/development/p-e24" --training "$TRAINING"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" audit "$@"
python3 "$GUARD" "$PY" -B "$D" predict "$@"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" score "$@"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" verify "$@"
```

### Transfer result: lower typical force errors and energy RMSE, not a general RMSE gain

[Six terminal EMAs and historical contrasts](p_development_e24.json)

**The nested gain transferred to general force MAE but not RMSE.**
For every paired seed and both architectures, P reduced general MAE and
increased general RMSE. The paired formula limits exclude zero for the MAE
reductions, not for the RMSE increases. The result on rare forces is a
warning: MIRAP-S RMSE **increased by 9.56** [2.24, 17.81] meV/Å.
On the complete OMat24 head S also increased RMSE (+1.84 [0.15, 3.43])
while reducing MAE (−1.97 [−2.45, −1.50]).

| Long120 mask | Model | P RMSE / MAE | P−C RMSE [95%] | P−C MAE [95%] |
|---|---|---:|---:|---:|
| General | B | 205.04 / 127.46 | +2.54 [−0.62, 6.43] | −2.05 [−2.67, −1.44] |
| General | S | 215.06 / 134.54 | +0.76 [−0.57, 2.10] | −2.24 [−2.76, −1.72] |
| Rare | B | 338.31 / 229.62 | +3.06 [−1.26, 7.63] | +0.15 [−2.36, 2.61] |
| Rare | S | 363.47 / 245.09 | +9.56 [2.24, 17.81] | +1.67 [−1.25, 4.78] |
| Low | B | 137.59 / 69.35 | −1.22 [−4.78, 2.43] | −4.26 [−5.62, −2.88] |
| Low | S | 147.00 / 75.95 | −11.39 [−28.03, 0.51] | −6.65 [−8.98, −4.51] |
| Validation-low | B | 101.27 / 48.75 | −0.43 [−5.38, 4.79] | −4.15 [−5.75, −2.52] |
| Validation-low | S | 103.59 / 52.73 | −3.50 [−7.90, 0.30] | −5.37 [−7.09, −3.66] |

All forces are in meV/Å. Under P, S−B on general remains **+10.02**
[5.61, 13.16] RMSE and **+7.08** [6.09, 8.01] MAE. Compared with C,
the changes were −1.78 [−5.37, 1.00] and −0.19 [−0.88, 0.46].
None of the four RMSE gap changes resolved. Low MAE moved toward S
by 2.39 [0.06, 4.73], but still favored B by 6.60 [3.75, 9.39];
these are unadjusted conditional intervals across multiple masks.

| Head | Model | Energy RMSE C→P (meV/atom) | Stress RMSE C→P (meV/Å³) |
|---|---|---:|---:|
| OMat24 | B | 95.43→58.05 | 81.33→83.13 |
| OMat24 | S | 76.03→61.22 | 80.62→83.13 |
| MatPES | B | 98.46→92.87 | 9.63→7.27 |
| MatPES | S | 104.81→96.09 | 8.29→7.11 |

Every seed reduced energy RMSE for both heads, improved MatPES stress
and worsened OMat24 stress. P therefore changes the trade-off; it does
not eliminate the force gap or warrant an across-the-board recommendation.

Evaluator `eaff824612`, training `87d446aae4c0…`, admission `a2feb547fc0d…`,
score `b9117fa3312f…`. The original P MT44 was interrupted during E9.
Amendment `31183e03afcd…` and disposition `be779489aef8…` admit only
its independent same-device restart from the exact original zero, not
a continuation or a choice between terminal fits. The canonical link,
command, plan, BT44 partner, and replacement fit and terminal digests
were checked before inference. Six P endpoints ran in one guarded job
on trillian after three idle observations. CPU verification reproduced
the receipt, including all historical S−B mask and head force contrasts
against the archived horizon analysis to within 10⁻¹⁰ meV/Å.

## MIRAP-M on mixed T24: preregistered C-only transfer diagnostic

The [nested size study](CEILING_SCORE.md#mirap-m-result-lower-fit-and-holdout-force-errors-than-s)
found lower errors for M than S on a small, single-head internal holdout.
Test whether that finding transfers to the original two-head T schedule.
The nested fits and their statistics are **not** initialization or scoring
data for this experiment.

* Restrict M (V47) to **C**, seeds 42/43/44, with the original 25,165,824
  presentations and 98,304 updates per fit. Score the E24 EMA only.
  No P, intermediate epochs, extra horizon, time cut or selection.
  Require the same ordered T stream and atoms as both controls, and
  matching geometry counts and eligible S12 support with S. Match
  tier-independent energy zeros and head/species metadata, not random
  tensors across widths.
* **Primary:** M−S (V46) general force RMSE and MAE; **secondary:**
  M−B (V44). Negative favors M. Report both contrasts on all four
  long120 masks and full heads. Restore original signed C predictions
  and check all seed effects and formula intervals before adding M.
  Use the same 2,000 paired reduced-formula resamples, component
  weighting and pooled head energy/stress RMSE as above. Preserve
  per-seed estimates; intervals are conditional on these three fits.
* Require complete signed training and separate device clearance before
  new inference. Interpret results as a comparison with **historical**
  controls: release, initialization and hardware differences preclude
  attributing the entire effect to width. Previously measured DEV data
  are not a fresh test. This diagnostic is not a promotion decision.

The [terminal evaluator](../../tools/loup_f3r_data/medium_development.py)
uses signed admission `dfdda3e5f081…`, the V47 build and the original
B and S inference receipts. `controls` is CPU-only. The remaining stages
require the released `results/medium_e24.json` digest and complete fits;
only `predict` uses a GPU after explicit approval and an idle handoff.

```sh
D=tools/loup_f3r_data/medium_development.py
set -- "$C/loup-f3r-medium-e24" "$C/loup-f3r-mature/development/medium-e24"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" controls "$@"
set -- "$@" --training "$TRAINING"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" audit "$@"
python3 "$GUARD" "$PY" -B "$D" predict "$@"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" score "$@"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" verify "$@"
```

### Mixed T24 result: M improves on S; the low-force comparison with B is mixed

[Signed terminal estimates and seed effects](medium_development_e24.json)

**The force advantage over S transferred.** M had lower RMSE and MAE
than S on all four masks and both full heads, with agreement across all
three seeds. General force RMSE fell from 214.30 to 193.92 meV/Å and
MAE from 136.78 to 122.35. General RMSE differences by seed 42/43/44
were −20.86 / −20.29 / −19.99 versus S and −9.31 / −8.83 / −7.62
versus B.

| Mask | M RMSE / MAE | M−S RMSE [95%] | M−S MAE [95%] | M−B RMSE [95%] | M−B MAE [95%] |
|---|---:|---:|---:|---:|---:|
| General | 193.92 / 122.35 | −20.38 [−21.94, −18.90] | −14.44 [−15.18, −13.71] | −8.58 [−10.51, −6.80] | −7.16 [−7.99, −6.37] |
| Rare | 314.87 / 213.72 | −39.03 [−46.19, −32.12] | −29.69 [−33.13, −26.26] | −20.37 [−27.19, −13.83] | −15.75 [−19.49, −12.10] |
| Low | 144.60 / 73.48 | −13.79 [−22.78, −5.70] | −9.12 [−10.89, −7.32] | +5.79 [−5.22, 17.66] | −0.14 [−2.96, 2.72] |
| Validation-low | 94.91 / 49.90 | −12.18 [−16.00, −7.83] | −8.19 [−10.11, −6.23] | −6.78 [−11.75, −1.99] | −2.99 [−5.16, −0.90] |

All forces are in meV/Å. M also improved over B on general and rare
forces, but **did not establish low-force noninferiority**. Low RMSE
rose versus B for all three seeds (+9.38 / +4.09 / +3.86), with a wide
formula interval. The smaller validation-low subset went the other way
for every seed. It is not a replacement for the full low mask.

| Full head | M force RMSE / MAE | Energy RMSE B / S / M (meV/atom) | Stress RMSE B / S / M (meV/Å³) |
|---|---:|---:|---:|
| OMat24 | 220.19 / 137.37 | 95.43 / 76.03 / 76.37 | 81.33 / 80.62 / 79.64 |
| MatPES | 148.23 / 77.57 | 98.46 / 104.81 / 95.88 | 9.63 / 8.29 / 7.00 |

Energy and stress are pooled point estimates. M had lower MatPES energy
and lower stress on both heads than either control. OMat24 energy was
close to S, with mixed seed differences. Full MatPES force RMSE was
6.80 [−3.10, 17.92] higher than B. These fixed-update results do not
measure time to accuracy or establish an overall production win.

**Verification.** Evaluator `787c43623e`, signed training `58cfd7db8c53…`,
admission `ddd74296a446…`, receipt `65b140583aa1…`. The V47 package,
training reader and input hashes matched. All three terminal EMAs ran
in one guarded trillian A4000 job after three idle observations. All
historical force contrasts, seed deltas and interval limits reproduced
within 10⁻¹⁰ meV/Å, and CPU replay reproduced the new receipt exactly.

## FACTO-S reconstruction on mixed T24: preregistration

**Question.** On the same two-head T budget and C objective, how do the
terminal force errors of the native [FACTO-S reconstruction](https://arxiv.org/abs/2611.03276v2)
(F, V48) compare with the signed M, B and S controls? This is a local
reconstruction, not a result for the authors' checkpoint or training
recipe. The model omits ACKS2. Its analytic core, descriptor and energy
construction differ; the comparison does not isolate a single change.

* Primary: **F−M** general and rare component RMSE and MAE. Secondary:
  **F−B** with particular attention to low-force protection, and **F−S**.
  Report all three contrasts on all four long120 masks, both full heads,
  and native energy and stress by head. A negative change favors F.
  Report low and validation-low separately; an unresolved change does
  not establish noninferiority.
* Fixed C, seeds 42–44, 98,304 updates of 256 frames, E24 EMA only.
  Require the same ordered T configuration, parent, protected and replay
  draws and atom counts. Check the 6 Å list against S. F has no M/S
  angular-subset count or S12 normalization. Verify the V48 branch and
  restored total force labels with its own core marker, not the M or B
  convention. Check both trained heads and original energy references.
* Reuse the previously signed full C panels, not the P fits, shorter
  subsets or H72 models. Use the same component weighting, paired seeds
  and 2,000 reduced-formula draws for all contrasts. Report unadjusted
  95% conditional limits and seed effects for force changes; pool native
  head RMSEs in quadrature. Reproduce old scores before admitting F.
* Equal updates do **not** mean equal cost. Preserve actual training
  clocks, process wall time and resources separately, without checkpoint
  interpolation or throughput claims. Different devices, executable
  releases and stochastic trajectories remain caveats. No test labels,
  model selection, promotion or inference of superiority at matched cost.

**CPU control replay.** [Training protocol](FACTO_T24.md) ·
[Terminal evaluator](../../tools/loup_f3r_data/facto_development.py).
Against the FT declaration `621ac1906510…`, the evaluator loaded the
archived V47 reader (`f23d43cecdf9…`) separately, checked all nine
control costs, and reconstructed `medium_development_e24.json` byte for
byte (`65b140583aa1…`). Use the same `C`, `PY` and signed workstation
archives as above. The CPU check needs no F binary or predictions.

```sh
D=tools/loup_f3r_data/facto_development.py
set -- "$C/loup-f3r-facto-e24" "$C/loup-f3r-mature/development/facto-e24"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" controls "$@"
```

The other stages require both `--prepared` and `--training` SHA-256
signatures. `audit` binds all three FT fits before any new inference;
`predict` requires separate authorization, fresh idle checks and the
guard on the historical inference device. `score` and `verify` are
CPU-only. `train_s` is the native training clock, `wall_s` process time
and `peak_kib` peak host RSS, **not** device memory. Control replay does
not certify a new checkpoint or release hardware.

**V48 runtime.** The immutable `FT` training root uses `prepared.json`
`c65691785664…`, native pin `7e80c7090b4e…`; the evaluator mirror needs
its `facto_t24.py`, `medium_t24.py` and `ceiling.py` readers. Preserve
the private cache and scratch settings. With `FT=$C/loup-f3r-facto-e24`
and `PKG=$C/loup-f3r-kernel/facto48`, use the signed loader (`22a842eb910a…`)
for the whole trillian inference group, not per frame:

```sh
tc=$C/benchmark-loup-20261112/prefix/toolchain
export PATH="$tc/bin:$PATH" LD_LIBRARY_PATH="$tc/lib" PYTHONDONTWRITEBYTECODE=1
L=$FT/tools/loup_f3r_screen/facto_loader.py
"$PY" -B "$L" 86 "$PKG/src86"
# Only after signed training, audit, independent release and fresh idle checks:
python3 "$GUARD" "$PY" -B "$L" 86 "$PKG/src86" -- \
  "$PY" -B "$D" predict "$@" --prepared "$PREPARED" --training "$TRAINING"
```

This verifies binary and library hashes and `ldd` resolution both before
and inside the guard. Preserve the loader evidence and abort on mismatch.

### Mixed T24 result: lower terminal force errors at higher training cost

[Signed E24 DEV scores, paired contrasts and clocks](facto_development_e24.json)

**At equal updates**, the FACTO-S reconstruction (F) had lower force
RMSE and MAE than M, B and S for every seed, on every mask and both
full heads. All corresponding paired 95% formula intervals excluded
zero. In contrast to the M−B comparison, F had lower low-force errors
than B on both low masks. This is a result for the **terminal EMA**,
not evidence that the large training-loss excursions were harmless.

| Mask | F RMSE / MAE | F−M RMSE [95%] | F−M MAE [95%] | F−B RMSE [95%] | F−S RMSE [95%] |
|---|---:|---:|---:|---:|---:|
| General | 169.35 / 104.91 | −24.56 [−27.08, −22.22] | −17.44 [−18.63, −16.41] | −33.15 [−35.90, −30.62] | −44.94 [−47.99, −42.10] |
| Rare | 282.47 / 187.48 | −32.40 [−40.98, −24.68] | −26.24 [−30.59, −22.27] | −52.78 [−61.16, −44.34] | −71.43 [−82.87, −61.33] |
| Low | 93.71 / 47.22 | −50.89 [−64.03, −38.21] | −26.25 [−29.93, −22.69] | −45.10 [−51.78, −38.80] | −64.68 [−84.47, −48.14] |
| Validation-low | 68.66 / 34.09 | −26.25 [−33.66, −19.06] | −15.81 [−18.79, −12.94] | −33.03 [−41.97, −25.29] | −38.43 [−45.76, −31.19] |

Forces in meV/Å. F−M RMSE changes for seeds 42/43/44 were −24.37 /
−24.39 / −24.93 on general and −30.26 / −28.31 / −38.59 on rare.
Omitting any single formula preserved the sign on all four masks.
F−B low MAE was −26.39 [−29.58, −23.57]. The limits describe variation
across formulas conditional on these three fits, not uncertainty over
future fits or unseen test sets.

| Full head | F force RMSE / MAE | F−M force RMSE | Energy M → F (meV/atom) | Tensile stress M → F (meV/Å³) |
|---|---:|---:|---:|---:|
| MatPES | 97.98 / 50.48 | −50.25 | 95.88 → 82.22 | 7.00 → 5.14 |
| OMat24 | 194.75 / 118.83 | −25.44 | 76.37 → 77.37 | 79.64 → 78.90 |

Energy and stress are pooled native RMSEs. OMat24 energy was slightly
higher than M (+1.00 meV/atom, mixed signs across seeds); force gains
did not transfer uniformly to every target.

**Time and scope.** F and M training matched physical GPU and driver
within each seed. These are historical runs, not interleaved timings.

| Seed (host) | Native train seconds M → F | F/M | Process wall seconds M → F |
|---|---:|---:|---:|
| 42 (trillian) | 2,342.49 → 11,923.85 | 5.09× | 2,415.10 → 12,009.50 |
| 43 (leto) | 1,357.10 → 10,595.87 | 7.81× | 1,429.27 → 10,681.08 |
| 44 (leeloo) | 1,330.92 → 10,497.37 | 7.89× | 1,400.49 → 10,581.33 |

Peak F host RSS was 99.82 GiB per fit. These observations do not measure
equal-time accuracy or MD throughput, and are not a promotion decision.

**Verification and limits.** Training `2c061775c09a…`, evaluation mirror
`de02a03d5430…`, admission `33a3329deb5a…`, score `1a7cbeb3843e…`.
All three F terminal models ran in one guarded trillian A4000 group
after three idle observations. Pre-guard and in-guard records matched
for all three native binaries and four libraries (`guard.log`
`d9db7d249732…`). The replay reproduced the score byte for byte.
Independent formula-count resampling from the component CSVs reproduced
all four F−M force RMSE/MAE estimates and interval bounds within
10⁻¹⁰ meV/Å.

This DEV comparison uses the original head-ordered panel on the same
SM86 device for all models. The separate 2,046-pair TRAIN-gap study's
original shared-site check **failed** its 10⁻⁶ eV/Å RMS tolerance for
all three F fits. Both hardware and frame grouping differed between the
two exports. The DEV receipt is unchanged and makes no cross-device
parity or matched TRAIN-gap claim.
