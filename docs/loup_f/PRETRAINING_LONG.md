# Loup-F V4: pretraining and checkpoint choice

## Joint K5: one trunk, two DFT heads

**Use the 24-epoch joint recipe as a transfer starting point, not for production MD.** The representative is seed 42, EMA `4044f8688e0f…`; 43 and 44 are replications, not an ensemble. `matpes` and `omat24` select different labels and energy references in the **same** 83-element, 222,077-parameter checkpoint. The broad fit uses open DFT labels only. The hot teacher and small QE sets enter later, only for specialists.

[49 fits, per-head metrics and checkpoint digests](frontier_fits.csv) · [Physics probes](frontier_md.csv) · [Training and MD timings](TRAINING_THROUGHPUT.md)

Medians over seeds 42–44 on the existing 512-frame development sets. E/F/S = RMSE in meV/atom, meV/Å per Cartesian component, meV/Å³. Timings are measured on RTX 4000 Ada; the process includes input, validation and saving, not queueing. Both schedules use 98,304 optimizer updates. Larger batches reduce epoch time, **not** total time at equal update count.

| K5 schedule (batch / SOAP refresh / stress weight) | MatPES PBE E/F/S | OMat24 E/F/S | Train s/epoch | Train s | Process s |
|---|---|---|---:|---:|---:|
| 12 (32 / 10 / 5) | 190.32 / 344.58 / 32.370 | 129.62 / 301.51 / 17.396 | 6.375 | 76.50 | 101.05 |
| 24 (64 / 32 / 100) | 170.36 / 326.28 / 32.220 | 108.00 / 285.12 / 13.556 | 3.877 | 93.04 | 117.45 |

The longer schedule lowered F on both corpora in all three pairs. At seed 42 alone, keeping stress weight 5 at 24 epochs gave slightly lower F (323.32 / 298.24) but worse S (40.396 / 15.944). The 24-epoch changes are a **recipe comparison**, not an isolated batch-size effect. Keep the 12-epoch alternative when cost matters.

- **Initialization:** start element-pair filters near a common value (`--pair-noise 0.1`) but update them independently. At three epochs on each direct fit, median F fell from 447.65 to 386.38 and 513.21 to 339.81, respectively, with no change to the MD calculation. MatPES median S rose from 32.417 to 35.121. Zero noise also worked at seed 42; the screen does not establish an optimum.
- **Sharing:** an experimental hard tie of the two species-specific site matrices sped up updates by 1.14× / 1.17×. It worsened seed-42 aligned F from 385.50 to 399.27 / 342.96 to 358.32. Not in the production trainer. `shared_expert=1` rows are experimental; `params` counts allocated coefficients, not independent ones.
- **Data balance:** same-size sources, equal head weights. At seed 42 and three epochs, reducing OMat24 weight to 0.11119 helped MatPES slightly (362.35 → 357.42) but hurt OMat24 (332.74 → 400.73). Replacing the 12-epoch schedule by eight epochs on 262,144 MatPES + 131,072 OMat24 frames also worsened both (344.77 / 298.92 → 350.06 / 310.68). Same frame presentations, not the same atoms.
- **Physics:** on the original two nonequilibrium cells, all ten checkpoint/head probes passed nominal and real sub-ångström FP64 parity, finite differences and O(3). All ten failed the 10 ps, 1 fs Verlet peak limit of 0.02 meV/atom. Only the four OMat24 runs passed with two fresh force evaluations per step (2MN). At 24 epochs, Verlet peaks were 0.454 / 0.117; 2MN peaks 0.072 / 0.009. Neither finite heating trajectories nor small fitted drift qualify a model for MD. See [protocol and units](../../tools/loup_f_md/README.md).

### Reproduce joint training

Use the original 131,072/512 splits for each corpus, not the extension. `screen` rows used an experimental trainer based on `0fe3cd9`; `native` rows used `e7db058` before the compact Jacobi optimization. Scores are **final EMA**, never a pooled best substituted for head-specific results. Times repeat across heads, not additive. The trainer prints epoch time to 0.01 ms; `train_s` is that time multiplied by epochs. Checkpoint hashes identify archived runs, not a bitwise reproducibility guarantee.

```bash
t=tools/loup_f_gate1/bin/loup_f_train
"$t" --train-head "matpes=$mat/train131072.xyz" --valid-head "matpes=$mat/valid512.xyz" \
  --train-head "omat24=$oma/train.xyz" --valid-head "omat24=$oma/validation.xyz" \
  --head-weight matpes=1 --head-weight omat24=1 \
  --s1-kind 1 --s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 \
  --basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 \
  --k2 5 --pair-noise 0.1 --epochs 24 --batch 64 --soap-refresh 32 --eval-every 8 \
  --lr 0.003 --lr-final 0.0001 --ema 0.98 --wE 1 --wF 20 --wS 100 --seed 42 --timing \
  --save-ckpt "$out/final.loupf" --save-best "$out/best.loupf"
```

For the cheaper schedule use `--epochs 12 --batch 32 --soap-refresh 10 --eval-every 4 --wS 5`. For the expanded training and separate composition challenges, point `raw` at the pinned PBE parquet files, `omat_raw` at the OMat24 cache and `fresh` at a new directory. Use Python ≥3.11 with NumPy, ASE, PyArrow and LMDB:

```bash
python3 tools/loup_f_gate1/prepare_frontier.py --matpes128k "$mat" --omat24-128k "$oma" \
  --raw-dir "$raw" --omat-raw-dir "$omat_raw" --outdir "$fresh"
```

## Historical K4: when does longer training stop helping forces?

**Epoch 60 is the direct-fit comparator.** Both 100-epoch runs reached their lowest sampled validation force error at epoch 60. The last 163,840 updates reduced training error but did not improve validation forces. On MatPES they also raised validation stress error by 44%. This is a validation result, not an independent test or an MD qualification.

[Training curves](pretraining_curves.csv) · [Three-epoch controls](pretraining_controls.csv) · [Force errors](pretraining_forces.csv) · [Force bins](pretraining_bins.csv) · [Highest-error frames](pretraining_outliers.csv) · [Chemistry support](pretraining_support.csv)

## Checkpoint choice

Each direct fit used one corpus, 131,072 training frames, 512 validation frames and seed 42. E/F/S are validation RMSE in meV/atom, meV/Å per Cartesian force component and meV/Å³ over six stress components. Training and validation scores evaluate the full sets at exponential moving average (EMA) weights, not live weights or averages of minibatch losses. Epoch 0 is validation at initialization only.

| Epoch / scheduled epochs | MatPES PBE E/F/S | OMat24 E/F/S |
|---|---|---|
| 3 / 3, [original direct fits](pretraining_fits.csv) | 416.79 / 465.13 / 46.440 | 280.27 / 501.14 / 28.867 |
| 12 / 12 | 305.82 / 411.74 / 27.210 | 209.31 / 420.05 / 24.968 |
| 30 / 30 | 244.64 / 406.03 / 42.063 | 178.56 / 390.48 / 21.134 |
| **60 / 100** | 227.71 / **360.97** / 39.843 | 159.51 / **378.95** / 19.721 |
| 100 / 100 | 219.45 / 366.60 / 57.428 | 148.48 / 380.05 / 19.331 |

Only the last two rows follow the **same runs**. Training F fell from 259.51 to 243.44 on MatPES and 312.10 to 293.89 on OMat24. Validation F rose by 5.63 and 1.10, respectively, while E improved on both. MatPES S rose from 39.843 to 57.428, versus 32.026 at epoch 40. OMat24 S improved slightly. Validate more frequently around epoch 60 on repeat runs; a new 60-epoch cosine schedule would be a different experiment.

## Three-epoch architecture screen

Two fresh baseline fits per corpus replicated the recipe with the long-run trainer (A) and the optimized trainer (B). A gave F of 457.33 / 506.13 on MatPES / OMat24. Compare the variants with **B’s fresh baseline** below, not A or the archived 3/3 row. Each used seed 42 and 12,288 updates. Δ is the difference in final validation F from B’s baseline.

| Change from V4 | MatPES F (Δ) | OMat24 F (Δ) |
|---|---:|---:|
| None | 458.72 | 507.90 |
| Remove stage 2 and its switch (`--p-dim 0 --sw-mode 0`) | 456.17 (−2.55) | 523.07 (+15.17) |
| Widen the stage-1 vector projection (`--k2 5`) | 439.99 (−18.73) | 511.65 (+3.75) |
| Factor the chemistry gates (`--s1-regime 2`) | 481.62 (+22.90) | 502.86 (−5.04) |

The wider projection (K5) also lowered MatPES S from 32.719 to 28.707 but worsened both metrics on OMat24. Factoring chemistry gave the lowest OMat24 F but raised MatPES F. No change improved forces on both. This single-seed screen neither explains the 100-epoch plateau nor selects a new model.

**Separate K5 repeats.** Build C repeated only `--k2 5` with the same seed, data and three-epoch schedule. Final F was **445.15 / 509.75** versus B’s **439.99 / 511.65**. C averaged **3.40 / 2.90 seconds per training epoch**, excluding setup and validation. MatPES used the same RTX 4000 Ada workstation for B and C; OMat24 switched to another of the same type. The controls table separates ten screen rows from the two repeats. They do not establish equal convergence or an accuracy gain from optimizing the FP32 computation. See [training throughput](TRAINING_THROUGHPUT.md).

## Same frames, native force predictions

The comparison uses the **final 100/100 EMA**, not the force-selected 60/100 checkpoint. The force table also covers 3, 12 and 30 epochs; 3 means the original seed-42 fits. Each corpus uses its own Loup-F model. Each MACE reference uses one fixed head on both sets; only the `omat_pbe` head of multi-head MH-1 is scored. All 512 frames per corpus are included in order (7,040 MatPES and 7,176 OMat24 atoms). MAE and RMSE pool Cartesian components in meV/Å. Relative RMS is 100 × RMSE divided by the RMS of the DFT components on the same subset, not a mean of per-atom percentages.

| Model | MatPES MAE / RMSE / relative RMS | OMat24 MAE / RMSE / relative RMS |
|---|---|---|
| Loup-F V4, 100/100 | 188.62 / 366.60 / 54.51% | 233.21 / 380.05 / 11.34% |
| MACE-MatPES PBE, `default` | 65.10 / 152.63 / 22.69% | 228.51 / 432.70 / 12.91% |
| MACE-OMAT-0 small, `omat_pbe` | 164.21 / 327.99 / 48.77% | 110.15 / 176.65 / 5.27% |
| MACE-OMAT-0 medium, `default` | 158.97 / 358.67 / 53.33% | 99.37 / 160.89 / 4.80% |
| MACE-MH-1, `omat_pbe` | 124.05 / 260.27 / 38.70% | 128.02 / 234.54 / 7.00% |

**The frames match, not the training histories.** Training budgets, objectives and label conventions differ. Upstream pretraining likely overlaps these source corpora; exact validation-frame exposure is unknown. The split audit applies only to Loup-F. This is not an equal-data architecture comparison or an independent generalization ranking.

MAE and RMSE can give different rankings. On MatPES, OMAT-0 medium has lower MAE but higher RMSE than small. Frame 271 (periodic cell composition N₂) contributes 21.27% of medium’s squared error. Frame 455 contributes 27.41% for MACE-MatPES, 12.06% for MH-1 and 6.23% for final Loup-F. On OMat24, MACE-MatPES has slightly lower MAE but higher RMSE than Loup-F. Its worst frame, 161, contributes 7.89%. The outlier table uses `atomic number:count` for cell composition and ranks the six largest **frame sums** of squared error per model and corpus. Frame indices start at zero in each file; no outliers were removed.

### Where final Loup-F errors concentrate

- **Force scale.** DFT component RMS is [672.53 / 3,352.28 meV/Å](SCALE_RESULTS.md). Below 0.5 eV/Å in DFT force magnitude, RMSE was 186.10 (155.34%) on MatPES and 172.04 (86.40%) on OMat24. At or above 5 eV/Å it was 1,500.98 (35.25%) and 601.78 (8.99%). Those large forces accounted for 10.00% of squared error on MatPES (42 atoms) and 55.20% on OMat24 (1,580 atoms). Report low-force errors separately; the aggregate OMat24 percentage hides them.
- **Chemistry.** Support counts frames in the corresponding **Loup-F 128k training file**, even for MACE rows. For each atom take the least frequent pairing of its element with another element in that frame (element count for single-species cells). This measures co-occurrence, not local bonding. Six MatPES atoms had unseen pairs and RMSE 2,586.82 but contributed only about 4.2% of squared error. Pairs seen in at least 100 frames still contributed about 75% on MatPES and 57% on OMat24. On OMat24 the 10–99 group had 21.54% of atoms but about 43% of squared error. A separate partition uses exact cell composition including atom counts; unseen compositions cover 59.57% / 92.53% of atoms. Do not combine the two partitions or infer a chemistry effect independent of geometry and force scale.
- **Stage-1 inputs.** Compare validation with 4,096 fixed training frames. From 3/3 to 100/100 the largest absolute train–validation mean difference across 50 standardized inputs fell from 0.061 to 0.026 on MatPES and 0.026 to 0.016 on OMat24. The 99th percentile of absolute validation values pooled across atoms and features fell from 2.02 to 1.10 and 0.91 to 0.56. No dimension had RMS above 10 in either split at any endpoint. This argues against widespread feature-scale blow-up, not against local failures.

## Reproduction

Use the [128k split recipe and exclusions](PRETRAINING_128K.md#reproduction): [MatPES PBE, Kaplan et al.](https://arxiv.org/abs/2503.04070) and [OMat24 rattled subsamples, Barroso-Luque et al.](https://arxiv.org/abs/2410.12771). Set `head` to `matpes` or `omat24`, `train` and `valid` to its train and validation files, and `out` to a fresh directory. Run the [native trainer](../../tools/loup_f_gate1/README.md) with `epochs/every` = `12/4`, `30/5` or `100/10`:

```bash
tools/loup_f_gate1/bin/loup_f_train --train-head "$head=$train" --valid-head "$head=$valid" \
  --s1-kind 1 --s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 \
  --basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 \
  --epochs "$epochs" --batch 32 --eval-every "$every" --lr 0.003 --lr-final 0.0001 \
  --ema 0.98 --wE 1 --wF 20 --wS 5 --seed 42 --timing \
  --save-ckpt "$out/final.loupf" --save-best "$out/best.loupf"
```

A (`67bbd59`) ran the 12/30 schedules on sm_86 and the 100 schedules on sm_89. For controls use `3/1` and replace the indicated flags (default `--k2 4`): A and B (`621bf55`) for baselines, B for variants, C (`8fbc518`) for separate K5 repeats. Each schedule has its own 5% warmup and cosine decay. The curves mark the lowest sampled validation F per run; checkpoint hashes are present only for selected and final epochs. Training and validation file hashes identify the splits.

### Reproduce the force comparison

The archived Loup-F predictions and feature diagnostics used an earlier native sm_86 probe (executable SHA-256 `c0c5ad4cb986234d3481d542b05ac38681fbef5611ded5e98e641398e9d25941`, model header `43bf57e1922c`). All eight force RMSEs match the trainers’ final validation F to printed precision. For the diagnostic use zero-based training indices `32*b + (17*b+3)%32`, `b=0…4095`. Apply `z = (raw − mu1) × istd1` before the first dense layer, not to hidden activations. Each checkpoint uses fixed statistics fitted across training atoms at initialization (`istd1 = 1/std` if `std > 10⁻⁴`, else 1); do not refit.

The [force tool](../../tools/loup_f_gate1/README.md#compare-forces-on-a-frozen-validation-set) introduced in `9d4bf11` and available in `8fbc518` reproduces force scoring, not the feature diagnostic. Use total forces including Loup-F’s shifted ZBL once, without offsets, filtering or clipping. It reports relative RMS as a fraction; the tables use percent. Percentiles use absolute component errors. Shares are fractions, and SSE means summed squared error. Bins are left-inclusive in eV/Å, with a blank upper edge for the open-ended bin. Join bins, outliers and chemistry by `(corpus, model_id)` to the force table. It records the original `.model` or `.loupf` SHA-256, head, validation SHA (`xyz_sha256`) and archived prediction CSV SHA. `loupf_support_train_sha256` identifies the support file, **not** a MACE training set.

Use the [MACE](https://arxiv.org/abs/2206.07697) releases [MatPES PBE](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_matpes_0), [OMAT-0](https://github.com/ACEsuit/mace-mp/releases/tag/mace_omat_0) and [MH-1](https://huggingface.co/mace-foundations/mace-mh-1) with the [indicated heads](../reference/models.md). Native LoupMD used periodic cells, 0.5 Å skin and library SHA-256 `078d96e67812258b4c52e1e2b383ce556601ca474052e5c441645113aa2cdf79`. For each model export one `.loup` per ordered atomic-number list in the [frozen plan](pretraining_cohorts.json): 53 density cohorts or 79 MH-1 cohorts. Use the same bundles on both sets and the explicit zero-based frame assignments for `matpes512` or `omat512`, not the first covering cohort.

Example from the repository root in Bash for MatPES 100/100, with `valid` and `out` as above and `bundles` the directory of density exports numbered 00 through 52:

```bash
make -C tools/loup_f_gate1 bin/loup_f_forces ARCH=sm_89
python tools/loup_f_gate1/compare_forces.py "$valid" "$out/ema.csv" \
  --loup-f "$out/final.loupf" --head matpes
python tools/loup_f_gate1/compare_forces.py "$valid" "$out/mace.csv" \
  --mace matpes-pbe --head default --bundles "$bundles"/mace-matpes-pbe_c{00..52}.loup \
  --cohorts docs/loup_f/pretraining_cohorts.json density_cap20 matpes512 \
  --sha256 a71e3d3bec10526267cc8bd965f67f971abedd86e1e4e08bee51fe69bd8c83a0
```

`cohort_chain_sha256` is SHA-256 of concatenated lowercase hex bundle hashes in cohort order without separators, not the source checkpoint SHA. The chain check requires the original bundle bytes. Fresh runs and different CSV serialization need not reproduce the archived file hashes.
