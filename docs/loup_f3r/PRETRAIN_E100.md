# Full-pool E100: V35 vs pre-P14 V42

[Epoch curves](pretrain_e100.csv) · [commands, initializations, SHA-256s](pretrain_e100.json) · [launcher](../../tools/loup_f3r_screen/pretrain.py) · [CPU audit](../../tools/loup_f3r_screen/pretrain_report.py)

**Question:** does the [E24](PRETRAIN_E24.md) pattern persist with more training? Fresh `B0` (V35) and `P` (V42, site interaction before P14 compression) use the identical native executables and data as E24. The only training change is `--epochs 100` instead of 24. Each run uses one uninterrupted warm cosine, not a continuation or checkpoint search. The primary models are the **final EMA** at 409,600 updates (104,857,600 presentations, batch 256). All checkpoint reads before that are diagnostics. No repeat arm at E100.

## Training results

All six fits completed without restart. The CPU audit verified all 600 completed epochs, initialization and final checkpoint hashes, all 300 paired exposures and all 144 overlapping E24 exposures. Internal VALID RMSEs below are in meV/atom, meV/Å and meV/Å³. Training is cumulative native work; wall includes preparation, internal validation and writes, not external predictions.

| Host (GPU) | Arm | Seed | Train / wall s | Loss | MatPES E / F / S | OMat24 E / F / S |
|---|---|---:|---:|---:|---:|---:|
| coraline (A4000) | B0 | 42 | 2030.14 / 2075.55 | .9516 | 92.26 / 282.30 / 18.686 | 62.99 / 208.17 / 11.078 |
| coraline | P | 42 | 2242.66 / 2287.92 | .9240 | 85.63 / 273.05 / 16.536 | 60.69 / 204.40 / 11.083 |
| leto (4000 Ada) | P | 43 | 1836.38 / 1881.62 | .9263 | 83.18 / 280.30 / 14.810 | 62.30 / 207.34 / 11.208 |
| leto | B0 | 43 | 1651.29 / 1696.13 | .9567 | 93.54 / 261.97 / 16.746 | 63.10 / 207.66 / 11.216 |
| leeloo (4000 Ada) | B0 | 44 | 1627.53 / 1671.40 | .9591 | 87.92 / 312.47 / 17.801 | 62.79 / 208.75 / 11.272 |
| leeloo | P | 44 | 1817.00 / 1861.17 | .9302 | 118.88 / 382.03 / 17.493 | 62.31 / 203.20 / 11.132 |

P took 1.105×, 1.112× and 1.116× the paired B0 training time. At each B0 terminal budget the latest completed P epoch was 90, 89 and 89 respectively. There is no interpolation: these checkpoints are earlier in the schedule. These are fit durations, not isolated kernel benchmarks.

### Internal validation concentration

P's terminal training loss was lower on each seed. The internal force RMSE differences (P − B0) on seeds 42/43/44 were −9.25, +18.33, +69.56 on MatPES and −3.77, −0.32, −5.55 on OMat24. The MatPES mean (+26.21) reflects large fluctuations from a few frames. For instance P-44 had internal MatPES force RMSE 276.65, 1993.45, 921.19 and 382.03 at epochs 24, 50, 75 and 100. In `runs/P-44/train.log`, native `[Influence]` attributes 98.27%, 91.91% and 51.81% of that head's squared force error to **KrF₂** at epochs 50, 75 and 100 respectively. The same frame accounted for 67.39% in P-43 at epoch 50.

Largest single frame's share of each head's terminal component SSE, shown as `global VALID index: %` (zero based). [Full IDs, shares and per-frame RMSE](pretrain_e100_influence.csv). These are descriptive statistics only; nothing is removed, rescored or used for checkpoint selection.

| Seed / arm | E24 MatPES | E100 MatPES | E24 OMat24 | E100 OMat24 |
|---|---:|---:|---:|---:|
| 42 B0 | 455: 11.92 | 23: 13.24 | 1012: 3.09 | 1012: 2.83 |
| 42 P | 455: 12.20 | 455: 10.90 | 1012: 3.63 | 1012: 2.80 |
| 43 B0 | 455: 11.13 | 455: 12.48 | 545: 3.73 | 1012: 3.57 |
| 43 P | 455: 11.90 | 23: 14.93 | 545: 2.56 | 545: 3.40 |
| 44 B0 | 455: 11.05 | 23: 28.08 | 1012: 3.15 | 1012: 3.90 |
| 44 P | 455: 11.50 | 23: 51.81 | 1012: 3.07 | 1012: 3.74 |
| 42 B0 repeat | 455: 12.05 | — | 1012: 3.24 | — |

MatPES 23 is `matpes-20240214_558928_4` (KrF₂), 455 is `mp-1212362` (Ho₂Si₃Pd). OMat24 545 and 1012 are local 33 and 500 respectively. Non-leading shares cannot be inferred. No conclusion about generalization or physics follows from this internal panel.

## Replay

Use screen pin `ff2007c409c679bc4f2d304a2ffed2297405b2aa` and native pin `27631295837f4ecd09a4d9ff91a757e8063f4026`. Stage the [E24 inputs](PRETRAIN_E24.md#replay) and the committed `pretrain_e24.csv` and `pretrain_e24.json` from `docs/loup_f3r` in the same relative paths. In a separate workspace beside `loup-f3r-e24`, link `src86` to `../loup-f3r-e24/src86`, copy `frozen.json` and `binaries.sha256` from there and create `runs/`. The sm_89 executables are from the same adjacent `loup-f3r-v42` archive as in E24. Use one fresh cache and temp directory per host under this workspace. After the same workstation idle, compute-PID, free device memory and RAM preflight as E24:

```bash
# Once per host; honor guard exit 75. Each host runs both arms in sequence.
sha256sum -c binaries.sha256
python3 -B "$GUARD" "$PY" -B tools/loup_f3r_screen/pretrain.py . --epochs 100
# Once, CPU only, after all six terminal manifests exist:
"$PY" -B tools/loup_f3r_screen/pretrain_report.py . --epochs 100 --out results
# Use influence.py from this receipt revision. Input ledgers must sit beside their CSVs.
"$PY" -B tools/loup_f3r_screen/influence.py docs/loup_f3r/pretrain_e24.json \
    results/pretrain_e100.json --out results/pretrain_e100_influence.csv
```

The launcher checks the full TRAIN and VALID files again before each fit via `freeze.py args`. It compares the new CLI and executable digests with the published E24 fit for the same arm and seed. The ledger checks initial live and EMA payloads against E24; within each E100 pair it requires identical initialization of the common 721,767 entries, device and executable hashes, draw hashes, and cumulative frame, atom, update and list-edge counts. It also checks the first 24 epochs against E24 and the first 12 against archived V35. Identical exposure does **not** imply identical LR or weights at epoch 24: one schedule has finished, the other has not.

Training artifacts: `/mnt/homes/zwingel/loup-f3r-e100/runs/{B0,P}-{42,43,44}/`. Each folder has `epoch-{0..100}.loupf`, `final.loupf`, native logs, `command.json`, `plan.json` and the atomically published `fit.json`. The host-level `.log` and `.exit` records are separate from the fit directories. The checkpoints contain live and EMA weights, not a resumable optimizer. The trainer's 512+512 internal VALID frames are neither the external development masks nor locked labels.
