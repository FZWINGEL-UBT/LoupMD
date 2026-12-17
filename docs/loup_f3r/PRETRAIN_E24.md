# Full-pool E24: matched training records

[Epoch curves](pretrain_e24.csv) · [commands, initializations and SHA-256s](pretrain_e24.json) · [native launcher](../../tools/loup_f3r_screen/pretrain.py) · [CPU audit](../../tools/loup_f3r_screen/pretrain_report.py)

**Question:** after materially longer training, does a site interaction before P14 compression help relative to freshly trained V35? The epoch metrics here are the trainer's **internal validation** (512 MatPES + 512 OMat24 frames), not the external development masks or an independent test. No locked labels, checkpoint selection or hyperparameter search. The final EMA at update 98,304 is the primary checkpoint for all three pairs. No physical qualification or promotion follows from training loss.

## Fixed protocol

- Start from scratch. Use the same `27631295837f4ecd09a4d9ff91a757e8063f4026` source as the [V42 calibration](JOINT_SCREEN.md). `B0` is cubic V35 P14; `P` switches on only `--site-joint 1` (964 additional parameters). Both post-compression joint switches are off. At initialization require exact SHA-256 agreement for the 721,767 shared live and EMA entries within each pair. The receipt records separate hashes of the new block and the four feedback amplitudes.
- Use [the archived six-block recipe](BASELINES.json) in its original order, 2,019,167 available TRAIN frames. Each epoch presents 315,282 base MatPES, 65,536 low-force MatPES replays, 438,433 ordinary OMat24 and 229,325 protected OMat24 frames. This is **not** a unique full pass. Preserve the batch of 256 and the historical data seed equal to the model seed. Draw order, cumulative atoms, both edge counts and work counters must match historical B0 through epoch 12 and the paired arm through epoch 24.
- Each fit has 24 × 4,096 optimizer updates, 25,165,824 presentations. Use the original centered blocked SOAP, refresh 32, E/F/S 1/20/100, 12 force sites and EMA .98. Run one continuous .003 → .0001 cosine over **24** epochs with 5% warmup. This doubles the historic schedule, not a restart or continuation from an E12 model. Epoch 12 here is mid-schedule, not the historical terminal fit.
- Keep epoch 0, each completed epoch and `final.loupf` (byte-identical to `epoch-24.loupf`). Checkpoints hold model and EMA, not a resumable SOAP state. Predeclared external reads: epochs 1, 4, 8, 12, 16, 20 and 24. `train_s` is cumulative through completed optimizer steps; `wall_s` includes loading, preparation, validation and model writes, not external predictions. The attained-time diagnostic uses the last completed P epoch ≤ the paired B0 terminal training budget; a truncated schedule is not a speed-adjusted gate.

## Training results

All seven fits completed in one pass each, without restart. The CPU audit verified the checkpoints, commands, common initialization, exposure and work counters. In launch order by host, these are the final internal RMSEs in meV/atom, meV/Å and meV/Å³ respectively:

| Host (GPU) | Arm | Seed | Train / wall s | MatPES E / F / S | OMat24 E / F / S |
|---|---|---:|---:|---:|---:|
| coraline (A4000) | B0 | 42 | 485.69 / 520.53 | 103.55 / 271.53 / 17.846 | 63.73 / 212.86 / 11.358 |
| coraline | P | 42 | 537.72 / 572.57 | 96.77 / 264.08 / 16.455 | 62.95 / 212.92 / 11.240 |
| leto (4000 Ada) | P | 43 | 439.96 / 475.03 | 107.79 / 261.92 / 17.257 | 64.50 / 211.98 / 11.306 |
| leto | B0 | 43 | 396.53 / 431.41 | 104.00 / 274.85 / 18.095 | 65.64 / 212.71 / 11.334 |
| leeloo (4000 Ada) | B0 | 44 | 390.04 / 424.00 | 100.93 / 277.28 / 17.694 | 64.88 / 211.98 / 11.317 |
| leeloo | P | 44 | 435.39 / 469.20 | 100.75 / 267.60 / 18.918 | 64.75 / 209.16 / 11.253 |
| trillian (A4000) | B0 repeat | 42 | 485.28 / 519.72 | 100.16 / 265.16 / 16.583 | 64.00 / 214.91 / 11.326 |

**P − B0 internal force RMSE** (arithmetic mean of three paired deltas; meV/Å, negative favors P):

| Epoch | 1 | 4 | 8 | 12 | 16 | 20 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MatPES | −3.37 | −4.88 | +1.84 | −5.73 | −2.01 | −9.37 | −10.02 |
| OMat24 | −1.06 | −2.38 | +0.88 | −0.41 | −1.29 | −1.15 | −1.16 |

The advantage did not hold throughout training. At the endpoint MatPES force improved on all seeds (−7.45, −12.93, −9.68); OMat24 was mixed (+0.06, −0.73, −2.82). For context, the B0 repeat minus primary was −6.37 / +2.05 despite identical initialization and draws. This one repeat does not estimate a confidence interval. Terminal training loss fell on all three pairs; MatPES energy and stress did **not** consistently improve.

P took 1.107×, 1.110×, 1.116× the paired B0 training time. In all three cases P had completed epoch 21 (86,016 updates) at the B0 terminal budget, with MatPES / OMat24 forces of 268.59 / 214.88, 261.34 / 213.66, 268.38 / 210.09. This compares different schedule phases; these observed fit durations are not kernel benchmarks. Keep the independent development, train-gap and [physics](PHYSICS_PREP14_E24.md) analyses separate.

## Replay

In a fresh workspace under the archive cache, stage the screen and data tools, Gate 1 Python modules, `docs/loup_f3r/BASELINES.json`, and `docs/loup_f/{holdout_purge.json,growth.json,cross117_curves.csv,cross117_selection.csv}`. Use the adjacent `loup-f3r-v42` native workspace from the earlier screen, including its clean source archive, `build.json` and sm_89 binaries. The sm_86 build uses the same archive with CUDA 13.2, `NVCC_CCBIN=/usr/bin/g++`. `PY` is the project Python, `GUARD` the workstation GPU guard. Keep all temp and cache paths under the workspace, per host. The launcher checks the original archived recipe and the full input bytes before each fit.

```bash
mkdir src86 runs
tar -C src86 -xf ../loup-f3r-v42/source.tar
make -C src86/tools/loup_f_gate1 -j2 ARCH=sm_86 bin/loup_f_train bin/loup_f_forces
sha256sum src86/tools/loup_f_gate1/bin/* ../loup-f3r-v42/native/tools/loup_f_gate1/bin/* > binaries.sha256
"$PY" -B tools/loup_f3r_data/freeze.py args .. > frozen.json
```

Run once per assigned host only after idle-device and memory preflight (no compute processes, GPU utilization <5%, >14,000 MiB device free, ≥160 GiB host RAM available). Use `python3 -B "$GUARD" "$PY" -B tools/loup_f3r_screen/pretrain.py .` and honor exit 75. After all hosts finish, run `"$PY" -B tools/loup_f3r_screen/pretrain_report.py . --out results` once. The historical logs, epoch checkpoints and per-fit manifests remain in `/mnt/homes/zwingel/loup-f3r-e24/runs/{B0,P}-{42,43,44}/` and `B0-repeat-42/`. The extra B0 seed 42 on another A4000 uses the same binary and draw schedule; it estimates run variation, not a fourth independent seed.
