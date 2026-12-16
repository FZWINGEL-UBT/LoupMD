# Loup-F V4: more structures or more epochs?

**For the next SrTiO₃ gate, take the direct MatPES 128k parent through teacher training and replay.** It reduced QE force error in all three pairs versus training longer on 32k. For broad OMat24 prediction, choose direct OMat24 128k: it improved energy and forces in every pair, but its specialists lost on QE forces in all three. No model is cleared for production MD.

[Pretraining](pretraining_fits.csv) · [Teacher and replay](pretraining_transfer.csv) · [Checks and dynamics](pretraining_md.csv). These are **final EMA validation** results, not best checkpoints. E/F/S are RMSE in meV/atom, meV/Å per force component and meV/Å³ over six stress components. Error tables report medians across training seeds 42/43/44. Counts compare the same seed and head; lower is better.

For the same 128k splits, see [longer schedules, three-epoch controls and matched validation against MACE](PRETRAINING_LONG.md).

## Broad validation

The primary contrast is **32,768 × 12 vs 131,072 × 3 per head**: identical frame presentations and optimizer updates within each training mode (batch 32). Direct fits take 12,288 updates; joint fits take 24,576, shared across both heads. The shorter 32k × 3 controls take 3,072 direct or 6,144 joint updates. The short direct control comes from [the prior V4 study](STABILITY_RESULTS.md); all nine joint checkpoints here are new. Each joint checkpoint contributes two named validation rows, not two independent fits.

| Mode / head | 32k × 3 E/F/S | 32k × 12 E/F/S | 128k × 3 E/F/S | 128k lower vs 32k × 12, E/F/S (of 3) |
|---|---|---|---|---|
| Direct MatPES | 578.32 / 553.15 / 51.418 | 396.61 / 474.16 / 36.731 | 416.79 / 457.15 / 35.991 | 0 / 2 / 2 |
| Direct OMat24 | 422.47 / 748.09 / 34.407 | 305.41 / 567.76 / 28.404 | 281.07 / 501.14 / 28.867 | 3 / 3 / 1 |
| Joint MatPES | 512.35 / 532.60 / 33.896 | 368.47 / 437.34 / 33.041 | 372.31 / 433.24 / 42.411 | 1 / 3 / 1 |
| Joint OMat24 | 436.87 / 793.84 / 34.999 | 336.71 / 641.45 / 30.447 | 307.69 / 586.49 / 31.137 | 3 / 3 / 2 |

- At 32k, longer training reduced F for every seed in all four rows. At matched updates, expanding the data helped OMat24 F more consistently than MatPES E or S. Direct OMat24 paired ΔF was −88.57, −60.12, −54.27; direct MatPES was −9.03, −40.47, +5.86.
- At 128k, joint training lowered median MatPES F but worsened OMat24 E, F and S for every seed relative to direct. There is no joint-parent specialist comparison.
- These are not equal-compute or isolated data-size effects. The 12-epoch broad fits used sm_86, the 3-epoch broad fits sm_89. OMat24 direct vocabulary grew from 78 to 81 elements. The fitted residual-force scale (F − F_ZBL, eV/Å) changed from 0.6884 to 0.6787 for MatPES, 2.0645 to 2.0117 for OMat24 and 1.5394 to 1.5096 jointly. Transfer inherits that scale.

## SrTiO₃ transfer

Each direct final initialized the [same V4 hot teacher → replay recipe](STABILITY_RESULTS.md#exploratory-replay-during-qe-calibration): 96 updates on 16+48 teacher frames, then 468 on QE60 plus 12 nested hot frames (teacher weight 0.15, separate energy references). Both new specialist cohorts used sm_86. The DFT head was evaluated on 60 QE frames and separately against 48 held-out MH-1 teacher frames from disjoint trajectories. **Hot F/S are an extrapolation proxy, not DFT**; the energy references differ. The 32k × 3 reference is the published `v4_replay` arm.

| Direct parent | QE E/F/S | Hot F/S |
|---|---|---|
| MatPES 32k × 3 | 0.63 / 27.74 / 1.688 | 256.62 / 7.486 |
| MatPES 32k × 12 | 0.44 / 27.86 / 0.949 | 236.97 / 8.851 |
| MatPES 128k × 3 | 0.55 / 26.03 / 0.982 | 236.37 / 9.252 |
| OMat24 32k × 3 | 0.39 / 27.60 / 1.184 | 256.67 / 8.197 |
| OMat24 32k × 12 | 0.43 / 26.39 / 1.706 | 239.01 / 11.311 |
| OMat24 128k × 3 | 0.80 / 27.77 / 1.064 | 251.81 / 8.013 |

Against 32k × 12, expanded MatPES changed QE F by **−1.94, −2.55, −0.86** and expanded OMat24 by **+1.72, +2.60, +0.45**. Across both parents, 128k lowered QE E/F/S in 2, 3 and 3 of six pairs respectively, and hot F/S in 3 and 4 of six. The MatPES recommendation prioritizes forces, not a simultaneous improvement in all targets.

## Physics gates

[Native MD protocol](../../tools/loup_f_md/README.md): fixed cell, 300 K initial velocities, velocity seed 42, independent 10,000-step runs at 1 fs. The 128k probes cover the two direct and two joint broad heads at training seed 42 and all six replay specialists. Nominal and close checks at seed 42 passed **12/12** (including 0.8 Å STO contacts).

**Velocity Verlet failed 10/10** (exit 2). **2MN passed 10/10** separately, at two fresh force evaluations per full step. Each gate requires peak absolute total-energy excursion from that run’s initial energy ≤0.02 meV/atom, not low fitted drift. Replay peaks ranged from 0.02330–0.03080 for Verlet and 0.00154–0.00218 for 2MN. Even the passing broad 2MN runs ended at 939–1,662 K; integration accuracy does not establish physical stability.

Heating used a separate Langevin ramp from 300 to 5,000 K (100 fs damping). All 16 ramps completed, but **one reached <1 Å**. OMat24 128k replay seed 43 reached **0.832216648 Å** between O atoms 4 and 22 (zero-based) at step 9,921 (9.921 ps). Its last snapshot minimum was 1.02825 Å. The six 32k × 12 heat-only controls were added **post hoc**, matched by training seed, GPU, starting frame and velocity seed. These are trajectory minima, not endpoint values:

| Replay parent | 32k × 12 minimum Å, seeds 42 / 43 / 44 | 128k × 3 minimum Å, seeds 42 / 43 / 44 |
|---|---|---|
| MatPES | 1.450 / 1.415 / 1.466 | 1.444 / 1.465 / 1.422 |
| OMat24 | 1.467 / 1.410 / 1.437 | 1.444 / 0.832 / 1.460 |

Expanded replay final MSD ranged from 0.274 to 0.617 Å², with 5–7.5% of atoms displaced >1 Å. A single start cannot establish melting or attribute the contact to data size. Next, compare MatPES 128k replay with its 32k long control across independent initial conditions and check the short-contact region against DFT before relying on hot dynamics.

## Reproduction

Use the [scale study](SCALE_RESULTS.md#datasets-citations-input-hashes) MatPES PBE cache and original O–Ti exclusions (48 fixed IDs and geometries; [Kaplan et al.](https://arxiv.org/abs/2503.04070)), and the same public OMat24 rattled subsamples at 300/500/1,000 K with corrected validation ([Barroso-Luque et al.](https://arxiv.org/abs/2410.12771)). MatPES retains all 32,768 earlier frames exactly; OMat24 preserves the earlier byte prefix. Each 512-frame validation file is byte-identical across sizes. Neither same-lattice key (species plus wrapped Cartesian coordinates at six decimals or fractional coordinates at 10⁻⁶) matched across any of the four train/validation files. This is not a symmetry-equivalence proof.

From the repository root, `$raw` is the pinned MatPES parquet cache, `$slice` the excluded slice, `$old` the earlier scale data and `$data` a fresh staging directory. OMat24 selector revision `6e9463b59a`:

```bash
t=tools/loup_f_gate1
python3 "$t/prepare_scale_data.py" select --raw-dir "$raw" \
  --exclude-xyz "$slice/train.xyz" "$slice/validation.xyz" \
  --outdir "$data/matpes128k" --n-train 131072 --n-valid 512
python3 "$t/prepare_scale_data.py" verify --outdir "$data/matpes128k"
python3 "$t/prepare_omat24.py" --n-train 131072 --base-raw-dir "$old/omat24/raw" \
  --base-raw-dir "$old/omat24_32k/raw" --outdir "$data/omat24_128k"
```

Use the [scale fit commands](SCALE_RESULTS.md#reproducible-commands) with runner `7f02671`, core `3a3bccc`, `--regime 1 --zbl 2`, seeds 42/43/44 and `--epochs 12 --eval-every 4` or `--epochs 3 --eval-every 1`. For joint fits use the same native trainer flags, both named `--train-head` and `--valid-head` inputs in MatPES then OMat24 order and `--head-weight matpes=1 --head-weight omat24=0.1111864717` (fixed 32k direct scale ratio squared). Use the [prior specialist commands](STABILITY_RESULTS.md#reproduction) with replay, not single-head calibration. MD revision `6b2f177`: STO QE validation frame 0, or broad validation records 195/81 (close: 40/355), MatPES/OMat24 respectively, one-based.
