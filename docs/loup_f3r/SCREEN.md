# F3R development screen

[screen.py](../../tools/loup_f3r_screen/screen.py) runs native LoupGYM training and native LoupMD checks and predictions. It uses the [frozen manifest](BASELINES.json), not user-supplied label files or a checkpoint picked on development error. **No command here evaluates the independent test or establishes physics, scaling or production qualification.**

## CPU replay (no training)

From the LoupMD tree, use Python 3.12 with NumPy 2.2.6 and ASE 3.29.0, an absolute cache root and a fresh output directory:

```sh
screen=tools/loup_f3r_screen/screen.py
python -B "$screen" history "$CACHE" "$OUT/history"
```

This reconstructs the [published comparison](../loup_f/cross117_paired.csv) from six archived V35 fits. It checks final EMA, log and force hashes, and requires every full/common paired estimate and interval to reproduce. [CPU replay](screen_history.json): adaptive minus B0 was −1.42 general, +1.31 rare and −3.90 low meV/Å. **Neither arm is F3R.** The historical control uses seeds 42/43 on RTX A4000 and 44 on RTX 4000 Ada; the archived adaptive arm is a scoring regression, not a hardware-matched retrain.

## Native execution

Build `src/train/f3r` in the matching LoupGYM checkout with `MD` set to the absolute LoupMD root, and `tools/loup_f3r_md` in LoupMD. Use the same CUDA architecture, headers and engine for both. `TRAINER` is the absolute path to `build/f3r_train` under the trainer; `NATIVE` is LoupMD's `build/loup_f3r_md/$ARCH` containing both `check` and `loup_f3r_md`. Supply the actual source revisions, keep build products and input cache immutable, and use the same absolute cache path across machines. On workstations put all outputs, temporary files and caches in the experiment directory under the shared home. Check GPU load and free memory first. Run GPU commands under the workstation guard (exit 75 is not a pass):

```sh
native=(--trainer "$TRAINER" --native "$NATIVE" --md-rev "$MD_REV" --gym-rev "$GYM_REV")
python3 "$GPU_GUARD" python -B "$screen" pilot "$CACHE" "$OUT/tiny" "${native[@]}"
```

`pilot` is a **tiny integration check only**. It verifies both `smoke_only` SHA-256 values before copying unchanged DFT frames. The first eight frames per head train; zero-based MatPES 182/223 and OMat24 58/89 validate. These are disjoint frames with in-vocabulary elements, not a parent-independent generalization test. Each narrow R1–R6 fit uses seed 42, two epochs of 16 presentations, batch 4, microbatch 2, eight optimizer updates. The pinned CPU `--draw-only` plan for all arms is `e91bc43e6744fe2f`, `0d979375cb1b0a7b`, with 404 cumulative atom presentations and supervision fingerprint `84c7055b04f29731`. Planned draws alone never count as training.

Re-evaluation of the saved EMA uses the four validation frames, not the development panel. Reloaded and trainer E/F/S RMSE must agree within 0.01 meV/atom, 0.01 meV/Å and 0.0001 meV/Å³ respectively. The pilot emits no B0 delta or force decision.

### Separate tiny V35 control

After `pilot`, run [pilot_b0.py](../../tools/loup_f3r_screen/pilot_b0.py) on the same GPU class and driver. This is **not** `history` and produces no accuracy ranking.

```sh
python3 "$GPU_GUARD" python -B tools/loup_f3r_screen/pilot_b0.py "$CACHE" "$OUT/tiny" "$OUT/tiny-b0"
```

The control pins the archived seed-42 V35 P14 training command and both legacy CUDA executables by SHA-256. It replaces only data, exposure and output arguments: identical split bytes and hashes, the same seed, two whole-split shuffles without replay, batch 4, eight updates and terminal EMA. It checks actual draws and atom presentations against the completed pilot. The legacy trainer has no microbatching; capacity, initialization and the two 5.2 Å lists differ. E/F/S cover the same complete validation frames and sites. Gate 1 prints rounded per-head energy and stress; independently reloading the saved EMA must reproduce the terminal metrics. The force CSV is also checked against original labels and atom order. No small-cell or production decision follows.

### Recorded integration checks, not a model comparison

The [six narrow fits](screen_tiny.json) used LoupMD `581485f626` and LoupGYM `59e2f9454c6128362296e5fe74d5e270f525cd96` on an otherwise idle RTX A4000 at launch (coraline, CUDA 13.2, sm_86). **This predates the full-width stress precision fix `d94fbdde23`** and does not qualify that revision. One shared engine object was linked into the trainer, checker and prediction driver. The six initialization checks and 24 trained checks (two heads × synthetic and real geometry) passed. Across the 12 trained head evaluations the largest absolute differences between reload and trainer RMSE were 0.000023 meV/atom, 0.000024 meV/Å and 0.0000016 meV/Å³, rounded up. These are implementation agreement checks, not errors against DFT.

The [separate legacy fit](screen_tiny_b0.json) used the same four split digests, draws, 32 presentations, 404 atom presentations and eight updates. Each B0 list counted 9,824 edges; the F3R list counted 15,256. B0's tiny vocabulary gives 248,742 parameters, not the 721,767 of the historical control. **Do not rank** eight-update, unmatched-capacity models on four frames chosen for species coverage.

Observed file timestamp spans in seconds (coraline, 17 Dec 2026): F3R `plan.json` → `summary.json` **568.966857741**, legacy `commands.json` → `summary.json` **1.502970535**. The first includes 30 numerical suites; the second does not. These are elapsed receipt spans, **not** comparable training or inference benchmarks. Within F3R the intervals from each arm's `commands.json` through its last `omat24.csv` include training, trained checks and both predictions, excluding the initialized checks:

| R1 | R2 | R3 | R4 | R5 | R6 |
|---:|---:|---:|---:|---:|---:|
| 13.552734759 | 15.437697868 | 54.823927037 | 64.787732035 | 118.928669816 | 129.280465506 |

### Targeted replay after native changes

Use [reload_pilot.py](../../tools/loup_f3r_screen/reload_pilot.py) with the original pilot directory and a freshly built MD executable. This does **not** refit or repeat the full suite.

```sh
python3 "$GPU_GUARD" python -B tools/loup_f3r_screen/reload_pilot.py "$OUT/tiny" "$OUT/reload" \
  --md "$NATIVE/loup_f3r_md" --md-rev "$MD_REV"
```

The replay binds all six saved EMA hashes and both validation inputs to the recorded pilot. It checks every frame separately against the integrated executable's FP64 path. The [standard precision limits](../../tools/loup_f3r_md/CHECKS.md) are 1e−5 eV/atom, 1e−5 eV/Å component RMS and net force per atom, and 1e−7 eV/Å³ maximum stress error. The signed force diagnostic is the mean of `(F32 − F64) × sign(F64)`. A threshold failure is retained in the receipt and exits nonzero. This is not a new gradient, dynamics or independent accuracy qualification.

[Integrated replay at `147c62d50f`](screen_reload_147c62d.json): 24/24 frame checks passed on coraline in 8.439 s, including executable startup and output validation. Maximum absolute differences were 8.47e−8 eV/atom, 2.05e−7 eV/Å force RMS and 8.96e−9 eV/Å³ stress. Maximum absolute signed force bias was 9.06e−8 eV/Å. The checkpoints are unchanged from the earlier narrow fits.

[Integrated replay at `ce0b95054c`](screen_reload_ce0b950.json): all 24 frame checks again passed on coraline in 7.832 s. Maxima were 7.58e−8 eV/atom, 2.06e−7 eV/Å force RMS, 9.14e−9 eV/Å³ stress, 1.20e−15 eV/Å net force per atom and 9.14e−8 eV/Å absolute signed bias. Elapsed times include overhead and do not establish a speed change.

### Do full-width models learn in the first 32 updates?

**Yes on this split.** Held-out force RMSE and the weighted objective fell on both heads for every fit. [Start32 receipt](screen_start32.json) records the exact commands, input and model hashes, exposure, timing and per-head energy, force and stress at initialization and final EMA. Force changes below are final minus initial in meV/Å; negative means improvement. The objective uses equal head means, all labels and the actual force normalization of 12 sites. It is not the average live loss during updates.

| Fit | MatPES F (Δ) | OMat24 F (Δ) | TRAIN objective | Held-out objective | Train seconds |
|---|---:|---:|---:|---:|---:|
| B0 V35 P14 | 1523.24 → 1417.78 (−105.46) | 2075.41 → 1969.26 (−106.15) | unlogged → 54.92 | 66.85 → 59.78 | 0.078314 |
| R1 | 1571.48 → 1534.80 (−36.68) | 2088.14 → 1894.86 (−193.28) | 77.00 → 57.22 | 68.67 → 58.71 | 5.321603 |
| R2 | 1582.35 → 1513.85 (−68.50) | 2096.38 → 1890.01 (−206.37) | 77.27 → 56.43 | 69.34 → 58.06 | 5.535834 |
| R3 | 1589.47 → 1504.60 (−84.87) | 2093.95 → 1882.24 (−211.71) | 77.38 → 55.58 | 69.37 → 57.48 | 7.831504 |
| R4 | 1605.88 → 1515.40 (−90.48) | 2122.53 → 1872.83 (−249.70) | 78.81 → 56.36 | 71.11 → 57.40 | 10.028436 |
| R5 | 1588.38 → 1540.59 (−47.79) | 2126.77 → 1877.47 (−249.31) | 78.62 → 57.19 | 70.91 → 58.06 | 10.472843 |
| R6 | 1606.08 → 1601.30 (−4.78) | 2164.18 → 1856.96 (−307.22) | 80.27 → 57.35 | 73.15 → 58.52 | 12.124587 |

Guarded coraline RTX A4000, MD `ce0b95054c`, GYM `7f160518f1`, archived native B0. Per TRAIN smoke file, keep the first 256 distinct unit-weight IDs, then 16 new IDs with ≤16 atoms and species seen in the corresponding head. No overlap by `matpes_id`, `mp_id`, `sid` or the OMat ID prefix before `_`. Both heads include Sr, Ti, O and Si. No development or test data. Logs, models and exact input bytes: `/mnt/homes/zwingel/loup-f3r-screen/start32/`.

Seed/draw 42/42, one pass, batch 16 (F3R microbatch 16, B0 no accumulation), centered SOAP, 0.003 → 0.0001, EMA 0.98, E/F/S 1/20/100. Identical draw `2d3413d7365c4e51`, 512 frames and 7,013 atoms. F3R counted 304,754 directed edges at 6 Å; B0 counted 196,358 on each 5.2 Å list. The legacy logger prints rounded metrics and no epoch-zero TRAIN score when validation is present.

Throughput warrants attention before scaling: F3R took seconds for work B0 finished in under 0.1 s. This short run is not a sustained benchmark or an arm ranking. Training force RMSE fell on both heads for every F3R variant, but R6 improved by only 4.78 meV/Å on held-out MatPES despite a 218.52 decrease on TRAIN. Its held-out MatPES force MAE fell from 749.73 to 632.33. These small, single-seed changes cannot establish generalization.

**Post-hoc sensitivity only.** The same eight-atom Hf₂FeCu frame (index 15, `matpes-20240214_1093742_14`) contributed 84.05%, 82.62% and 86.35% of final MatPES squared force error for B0, R1 and R6 respectively. Omitting its 24 of 384 components would change the RMSE from 1417.78 to 584.86, 1534.80 to 660.80 and 1601.30 to 611.03 meV/Å respectively. The full scores stand. The B0 trainer logged frame influence directly; guarded R1 and R6 saved-EMA predictions on the 16 MatPES frames reproduced validation RMSE within 0.000012 meV/Å.

**Independent dynamics observation:** On leeloo, the R1 and R6 EMAs passed finite-difference and FP64 O(3) checks before matched 300 K, seed 42, MatPES graph velocity Verlet runs (1 fs). Peak absolute raw PE+KE change per atom over 40 fs exceeded 0.02 meV in all four cases: STO-40 R1 0.065400 (step 40), R6 0.025861 (35); Si12O4 R1 0.050985 (32), R6 0.063528 (36). No promotion, threshold change or extrapolation to long-run drift.

### Does the effect of OMat sampling depend on architecture?

[Factorial diagnostic](../../tools/loup_f3r_screen/factorial.py) uses the start32 executables, schedule, seeds, 256 MatPES training records and both original 16-frame validation sets. Its only intervention is **which 256 OMat TRAIN examples occupy the existing size slots**. It compares a size-matched random draw against a stratified draw, not against the nonrandom prefix. The B0/R1/R6 prefix models are reloaded for context; only six new 32-update fits are needed.

```sh
cd /mnt/homes/zwingel/loup-f3r-screen
python3 "$GPU_GUARD" "$PYTHON" -B tools/loup_f3r_screen/factorial.py .. start32 "$FRESH" \
  --md integrated-ce0b950/build/loup_f3r_md/sm_86/loup_f3r_md
```

The eligible pool comprises 8,066 smoke DFT records with unit weight, allowed sizes, only the original 75 OMat species, and no held-out OMat parent. Random sampling uses seed-42 hash priorities without replacement within size. Stratification cycles through occupied bins within size using those same priorities. A frame belongs to the rare chemistry group if any element appears in ≤3% of eligible frames. The second axis is force component RMS below 1, from 1 to <2, or ≥2 eV/Å. No score, validation force or acquisition row enters the sampler. Stratification changes rare frames from 82 to 126, and low/mid/high counts from 21/78/157 to 88/84/84. It tests a **joint** policy, not separate effects of chemistry and force.

The random and stratified fits share 164 OMat rows at exactly the same draw positions. The other 92 replacements preserve every batch's atom count. The original prefix shares 12 OMat rows with random and 8 with stratified. Each cell has 512 distinct configurations, 7,013 atoms and draw `2d3413d7365c4e51`. An independent comparison of exact cell and sorted species/Cartesian coordinates found no duplicate among the 32 validation structures or overlap with any training split; this does not exclude structurally related examples.

**Negative for this sampling rule.** Relative to random, stratification increased OMat force RMSE for every architecture. MatPES improved for B0 and R6 but worsened for R1. Below are held-out final EMA force RMSE / MAE in meV/Å. The [receipt](screen_factorial.json) retains row indices, input hashes, model and log hashes, interactions, timings, prefix reloads and all contrasts. Artifacts: `/mnt/homes/zwingel/loup-f3r-screen/factorial-1/`.

| Fit | MatPES random | MatPES stratified | OMat random | OMat stratified |
|---|---:|---:|---:|---:|
| B0 | 1536.55 / 596.60 | 1487.67 / 557.93 | 1972.60 / 1263.28 | 2004.64 / 1261.82 |
| R1 | 1522.65 / 600.75 | 1547.85 / 607.09 | 1835.49 / 1226.83 | 1929.97 / 1262.90 |
| R6 | 1569.60 / 575.96 | 1544.13 / 555.61 | 1918.10 / 1281.95 | 2000.35 / 1353.10 |

Define Δ as stratified minus random and ΔΔ as that change minus B0's change. Positive means worse.

| Contrast | MatPES RMSE / MAE | OMat RMSE / MAE |
|---|---:|---:|
| Δ B0 | −48.89 / −38.67 | +32.04 / −1.46 |
| Δ R1 | +25.20 / +6.34 | +94.48 / +36.07 |
| Δ R6 | −25.47 / −20.36 | +82.25 / +71.15 |
| ΔΔ R1 | +74.09 / +45.01 | +62.44 / +37.53 |
| ΔΔ R6 | +23.42 / +18.32 | +50.21 / +72.61 |

Hf₂FeCu still contributed 85.88–90.27% of MatPES force squared error across the six new fits. Omitting that frame **only for sensitivity** changes R6 MatPES ΔΔ RMSE from +23.42 to −23.61, while ΔΔ MAE remains positive (+10.05). Keep the full scores. With one seed, 16 held-out frames per head and no independent physics qualification, this does not justify choosing an architecture, adopting the policy or scaling.

### Matched development campaign

`full` is a long experiment, not a smoke test. Run once per `SEED` (42, 43, 44) with a shared experiment root. Device class must match that seed's B0 fit. Each invocation runs **all six** reference-width arms into a fresh `seed-N` directory. Only after all three complete, run the CPU `score` command once:

```sh
python3 "$GPU_GUARD" python -B "$screen" full "$CACHE" "$OUT/experiment" --seed "$SEED" "${native[@]}"
python -B "$screen" score "$CACHE" "$OUT/experiment"
```

- [freeze.py](../../tools/loup_f3r_data/freeze.py) replays the controls and verifies training bytes and order. The trainer gets the same protected suffix and replay quotas, training and draw seed, 12 epochs × 1,048,576, batch 256 (microbatch 16), 49,152 updates. The common policy is centered SOAP with refresh 32, warm cosine 0.003 → 0.0001, E/F/S weights 1/20/100, 12 force sites and EMA 0.98. Only `final.f3r` after the last update is evaluated. Validation is logged every epoch, never used to pick a checkpoint.
- Frozen exposure means equal draws, order, presentations, atoms and updates, **not equal cost**. Compare actual 6 Å list counts between F3R arms only. Report those separately from B0's 5.2 Å first and second lists. Compare parameter counts as well; equal widths need not imply equal active capacity.
- Require the [numerical suite](../../tools/loup_f3r_md/CHECKS.md) at the correct capacity before fitting. Check each resulting checkpoint on synthetic and real geometry for **both** heads before making predictions. Keep the plan, native commands, logs, SHA-256 receipts and summary together. A failed process or a partial shard is not evidence for a comparison; use a fresh destination on rerun.

## Interpretation

`paired/force.csv` retains per-fit scores. `paired/paired.csv` comes directly from [paired_screen.py](../../tools/loup_f_gate1/paired_screen.py): pool squared errors, not predictions, and bootstrap reduced formulas jointly (2,000 replicates; intervals conditional on the fits). `summary.json` reports candidate minus B0, individual seed directions and intervals on the established **full** development masks. General OMat24 ≤ −5, rare high-force endpoints ≤ −10 and low-force MatPES ≤ +2 meV/Å are **exploratory only**. Positive low Δ is a regression even inside the margin. Require non-increasing low error (≤ 0), inspect consistency over seeds and distinguish strict improvement (< 0).

Report per-head energy/atom and tensile stress RMSE on the same 512 MatPES and 3,072 OMat24 development frames, not the training-validation summaries. Stress uses six components, converting ASE Voigt and row-major labels to xx, yy, zz, xy, xz, yz. The report flags worsening in all three fits beyond archived B0 rounding; absence of this flag is not an equivalence test. Systematic energy or stress degradation, inconsistent seeds and unresolved small-cell physics require review. Scaling additionally requires demonstrated physics improvement or an isolated actionable cause; promotion requires the separate all-start, undamped 1 fs, 10 ps physical-energy gate in the [contract](README.md).
