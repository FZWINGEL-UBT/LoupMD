# Full-pool E24: matched angular transport study

[Epoch curves](angular_e24.csv) · [commands, initializations and SHA-256s](angular_e24.json) · [stand-alone launcher and audit](../../tools/loup_f3r_screen/angular.py)

**Question:** does directional transport before the contractions improve learning over V35 and over V42? All arms are fresh fits from the same native source. The [earlier paired study](PRETRAIN_E24.md) supplies a frozen recipe and exposure reference, not the controls. This is separate from the [E100 schedule comparison](PRETRAIN_E100.md).

| Arm | Native checkpoint | Site joint | Angular transport | Weights |
|---|---|---:|---:|---:|
| B0 | V35 | 0 | 0 | 721,767 |
| P | V42 | 1 | 0 | 722,731 |
| Q | V43 | 0 | 1 | 725,103 |

Both switches are explicit, both post-compression joint switches are off. Q adds two ranks of species-dependent roles and vector/tensor gains plus 16 shared radial entries. The ledger checks initial gains and radial values and records SHA-256s separately for each rank's roles, gains and radial terms. Each of the six EMA blocks must change. This activity check alone does not establish accuracy or stability.

Each arm uses the original six TRAIN blocks, replay/protected counts, centered blocked SOAP, 24-epoch warm cosine and 98,304 updates (25,165,824 presentations at batch 256). Use only the final EMA for the primary comparison. Keep every epoch. Within each seed, require exact shared live and EMA initialization and the same physical GPU. Require every draw hash and cumulative work counter to match the original E24 B0; record separately whether initialization also matches the older build. Rotate the order: trillian 42 B0/P/Q, leto 43 P/Q/B0, leeloo 44 Q/B0/P. There is no auxiliary repeat. No external development labels or locked tests enter training.

## Training results

All nine fits completed without restart. All 216 completed epochs matched the historical exposures. Every live and EMA prefix also matched the original E24 initialization. Both ranks' role, gain and radial EMA blocks changed in every Q fit. These checks cover model engagement, not accuracy.

Internal VALID RMSEs are in meV/atom, meV/Å and meV/Å³. The last column gives the largest single frame's percentage of each head's terminal force SSE, MatPES then OMat24. [Frame IDs and unrounded shares](angular_e24_influence.csv) come from native `[Influence]` records and hashed validation files; they do not adjust any score.

| Seed | Arm | Train / wall s | Loss | MatPES E / F / S | OMat24 E / F / S | Peak SSE % |
|---|---|---:|---:|---:|---:|---:|
| 42 | B0 | 486.25 / 521.13 | 1.0406 | 98.83 / 270.27 / 17.655 | 63.57 / 214.53 / 11.289 | 11.79 / 3.37 |
| 42 | P | 536.48 / 571.13 | 1.0120 | 88.48 / 269.37 / 18.109 | 63.33 / 213.12 / 11.289 | 11.49 / 3.82 |
| 42 | Q | 566.25 / 601.71 | 1.0325 | 106.74 / 281.29 / 18.143 | 63.21 / 210.29 / 11.357 | 10.69 / 2.54 |
| 43 | P | 440.48 / 475.33 | 1.0130 | 99.55 / 266.83 / 18.413 | 64.18 / 211.71 / 11.353 | 12.23 / 2.60 |
| 43 | Q | 471.67 / 507.53 | 1.0326 | 106.23 / 264.03 / 17.771 | 65.22 / 215.68 / 11.454 | 12.10 / 4.85 |
| 43 | B0 | 396.54 / 431.52 | 1.0408 | 107.75 / 269.50 / 18.253 | 66.29 / 214.39 / 11.371 | 11.94 / 3.41 |
| 44 | Q | 465.07 / 499.73 | 1.0271 | 100.17 / 268.31 / 18.056 | 64.31 / 211.86 / 11.279 | 11.19 / 3.65 |
| 44 | B0 | 390.81 / 424.84 | 1.0303 | 92.58 / 268.72 / 16.972 | 64.00 / 210.54 / 11.429 | 11.47 / 2.37 |
| 44 | P | 434.60 / 468.93 | 1.0046 | 104.37 / 268.42 / 17.711 | 64.68 / 209.34 / 11.271 | 10.97 / 3.39 |

Q's terminal training loss was below B0 and above P for all three seeds. Neither internal force panel showed consistent Q gains over both controls. The largest MatPES contributor was `mp-1212362` (Ho₂Si₃Pd, global index 455) in all nine fits. For OMat24, index 545 led for P-42, Q-43 and B0-43; 1012 led otherwise. Non-leading shares are unknown. These observations do not establish external performance or physics qualification.

On seeds 42/43/44, Q used 1.165×/1.189×/1.190× the B0 training time and 1.055×/1.071×/1.070× the P training time. In all three triplets Q had completed epoch 20 at B0's terminal training budget, and epoch 22 at P's. Those are different schedule phases, not full-cycle controls. Wall time includes setup, internal validation and writes; no external inference. Fit durations are not kernel benchmarks.

## Replay

Use `8382f7979382ed1f860503226053403891df0eb4` for `tools/loup_f3r_screen/angular.py`; shared helpers and E24 inputs are the [pinned E100 layout](PRETRAIN_E100.md#replay). In a fresh workspace beside the data cache, stage the original `frozen.json`, create `runs/` and supply `source.tar` from `git archive fe1c4d6c62a9da08246b85798f6c6236d0ad9bad tools/loup_f_gate0 tools/loup_f_gate1`. Build only the native trainer and force driver, for both sm_86 and sm_89. Set `NVCC` to the CUDA 13.2 compiler, `NVCC_CCBIN=/usr/bin/g++` and all temporary/cache paths under the workspace. Training requires idle-device and memory preflight as in E24, one guarded call per assigned host. Use the same `PY` and `GUARD` as the paired study; honor exit 75.

```bash
pin=fe1c4d6c62a9da08246b85798f6c6236d0ad9bad
tool=tools/loup_f3r_screen/angular.py
"$PY" -B "$tool" build . --pin "$pin"    # once, CPU
python3 -B "$GUARD" "$PY" -B "$tool" fit . --pin "$pin"    # once per host
"$PY" -B "$tool" report . --pin "$pin"    # once after all nine, CPU
# Use influence.py from the E100 receipt (4216550e3a) or this revision.
"$PY" -B tools/loup_f3r_screen/influence.py results/angular_e24.json \
    --out results/angular_e24_influence.csv
```

Raw artifacts: `/mnt/homes/zwingel/loup-f3r-angular-e24/`, with `build.json`, `src86/`, `src89/` and `runs/{B0,P,Q}-{42,43,44}/`. `fit.json` binds all saved models including the exact final/epoch-24 match, commands, plans and native logs to their hashes. The native 512+512 internal VALID panels are not external development or physics qualification.
