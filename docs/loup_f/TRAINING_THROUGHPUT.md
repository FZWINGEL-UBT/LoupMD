# Loup-F V4 training throughput

**The second optimization pass cut training time per update by about half versus `67bbd59`**, to 0.8145 ms on MatPES and 0.6971 ms on OMat24. These are measurements of direct V4 training on RTX 4000 Ada, not projections for a full corpus, joint training, other GPUs or MD.

| Corpus | Train ms/update A → B | Train speedup | By build order AB / BA | Warm native call (s) A → B | Call speedup |
|---|---:|---:|---:|---:|---:|
| MatPES | 1.6603 → 0.8145 | 2.0384× | 2.041× / 2.039× | 11.8038 → 6.5695 | 1.7968× |
| OMat24 | 1.5139 → 0.6971 | 2.1718× | 2.177× / 2.170× | 10.5239 → 5.4273 | 1.9391× |

A is the first-pass winner (B3, `67bbd59`), B the current [native trainer](../../tools/loup_f_gate1/README.md). Each side ran four times, **40 epochs × 128 updates** per run, each ≥3.55 s of training. Speedups are ratios of medians. Final EMA validation force RMSE (meV/Å) varied across repeats: MatPES A 453.65–465.89, B 445.13–459.17; OMat24 A 588.76–614.09, B 589.26–600.67. These short runs do not establish equal convergence.

**Earlier comparison, not cumulative.** At 18 epochs, `80ca593` (timer synchronized after its last update) → `67bbd59` took 5.1279 → 1.6633 ms/update for MatPES and 4.2416 → 1.5193 for OMat24, speedups 3.0830× and 2.7919×. Warm calls sped up 2.6294× and 2.4732×. The second pass remeasured `67bbd59` with a longer schedule. Do not multiply the ratios.

**Full-split check.** Fresh initialization, seed 42, 131,072 training frames × 3 epochs, batch 32, 512 validation frames. One standalone run per side and corpus on a strictly idle sm89 GPU, not ABBA. Training time fell in both cases; final EMA validation force RMSE rose slightly in both. One seed cannot resolve an accuracy trend.

| Corpus | Train ms/epoch A → B | Epoch 3 force RMSE (meV/Å) A → B |
|---|---:|---:|
| MatPES | 6819.33 → 3395.20 | 457.33 → 458.72 |
| OMat24 | 6133.64 → 2827.07 | 506.13 → 507.90 |

## Workload and timing

Both ABBA comparisons used the same [direct 128k × 3 final checkpoint](pretraining_fits.csv) per corpus (seed 42, Reg1, shifted ZBL), fresh optimizer state and no test split. From the ordered [128k training and 512 validation splits](PRETRAINING_128K.md), take frame `s*b + (17*b+3)%s` in each zero-based block `b` of length `s=32` for training or `8` for validation. This gives 4,096/64 frames. For `head=matpes` or `omat24`:

```sh
loup_f_train --load-ckpt "$checkpoint" --train-head "$head=$train4096" \
  --valid-head "$head=$valid64" --epochs 40 --batch 32 --eval-every 1 \
  --lr 0.003 --lr-final 0.0001 --ema 0.98 --wE 1 --wF 20 --wS 5 --seed 42 --timing
```

This reproduces the workload, not the paired harness. On an idle RTX 4000 Ada, build each side separately with CUDA 13.2.86, `-O3 -std=c++17 -arch=sm_89`, fresh caches and isolated symbols. Load both into one process, warm each for one epoch, then run ABBA without profiling. Repeat in a second process with reversed build/load order. Each arm reloads its starting checkpoint. Train time includes shuffling, uploads, forward/backward and completed optimizer steps. Native-main time also includes parsing, setup and evaluation every epoch, **not** process/library startup or checkpoint writes.

SHA-256 prefixes: second-pass source manifests A/B `15b4773fc89b` / `721863177003`, standalone B trainer sm89 `1e4f64a70f71`; MatPES/OMat24 starting checkpoints `2b63a0fcb3f6` / `768646d19689`.

## Where time goes now

Separate one-epoch CUPTI traces of B, **µs per update** over 128 updates. These are selected kernel groups, not wall times or independent speedups. SOAP eigensolves ran 13 times; the table amortizes their cost over all updates.

| Corpus | S1 sites | S1 edges | S2 pairs | SOAP matrix passes | SOAP eigen | Cautious Adam |
|---|---:|---:|---:|---:|---:|---:|
| MatPES | 204.50 | 169.49 | 149.70 | 77.27 | 210.47 | 14.64 |
| OMat24 | 206.23 | 113.52 | 88.77 | 76.81 | 211.09 | 14.76 |

- FP32 S1-B/P14 (`k2=4`, `H1=64`, `H_exp=16`) splits features, dense layers and packet work across warp lanes and accumulates W1 gradients in site groups. Other shapes and FP64 retain generic site evaluation.
- Reg1 specializes FP32 S1-B edges and P14 force and dual pair passes independently. The energy-only pair kernel stays generic. Directed edges, per-species angular limits, cutoffs and precision are unchanged.
- Two-sided FP32 SOAP partitions eligible matrices once, using a warp for widths ≤5 and shared projections for thin blocks such as 16×64 and 3×70. Other blocks keep their generic paths. Jacobi indexing and large-field Adam tiling change scheduling, not the preconditioner, refresh interval or field-wide cautious mask count.

## Second-pass numerical limits

One fixed update with the same live weights, first shuffled batch and **12-epoch** learning-rate schedule, separate from timing. Entries are **A/A repeat / A/B**, relative L2 against the first A. ΔP and ΔEMA compare the update vectors, not final weights. The optimizer gradient norm agreed with a host recomputation to relative tolerance `5e−6`.

| Corpus | Force | Loss | Gradient | ΔP | ΔEMA |
|---|---:|---:|---:|---:|---:|
| MatPES | 3.89e−7 / 4.17e−7 | 7.25e−9 / 2.98e−9 | 2.75e−6 / 3.49e−6 | 8.36% / 8.54% | 2.61% / 2.66% |
| OMat24 | 7.29e−8 / 7.30e−8 | 9.86e−9 / 5.97e−9 | 1.29e−6 / 1.38e−6 | 13.69% / 13.81% | 3.91% / 3.94% |

Mean `B−A` and mean `(B−A)·sign(A)` over components, respectively: MatPES forces `−1.62e−10 / −8.56e−9` eV/Å, gradients `−5.02e−9 / −1.23e−8`; OMat24 forces `−6.76e−9 / −2.83e−8` eV/Å, gradients `−4.41e−9 / −3.40e−8`. FP32 reduction order changes and baseline atomics are nondeterministic. Small gradient differences coexist with substantial update variability even on A/A. This is not bitwise replay.

Independent trained-EMA probes on actual validation frames, not synthetic compressions. Maximum absolute A/B component differences include all energy offsets and core terms. W is the six-component virial, not stress.

| Corpus / one-based frame | Closest pair (Å) | E (eV) | F (eV/Å) | W (eV) |
|---|---|---:|---:|---:|
| MatPES 195 | Si–O 1.65511 | 7.15e−7 | 3.58e−7 | 8.58e−6 |
| MatPES 40 | H–H 0.70721 | 2.38e−7 | 4.77e−7 | 4.77e−7 |
| OMat24 81 | Se–Se 2.35764 | 9.54e−7 | 2.38e−7 | 9.54e−7 |
| OMat24 355 | H–H 0.85903 | 5.96e−7 | 2.98e−7 | 1.91e−6 |

## Standalone checks

- **sm89: 18/18 invocations passed**, including 53/53 selftests each for FP32 and FP64, V3 P8+tail, an edgeless cell, V4 32+1 resume/reload on both corpora, ridge, Gate0A export, frozen-trunk transfer and nominal MD parity/finite differences/O(3). These are not timing comparisons.
- `loup_f_train_f64 --gradcheck` passed all six FP64 cases: F/W/parameter/ZBL finite differences `<1e−6`, O(3) E/F `<1e−12`, Newton III `<1e−13`. FP32 versus generic FP64 required `||g32−g64||₂ ≤ 5e−4 ||g64||₂ + 1e−7` for the whole gradient and each shared block. Relative L2 was `1.06e−6` overall and `1.85e−6 / 2.21e−6 / 2.00e−6 / 1.13e−6` for mix, S1 basis, pair coefficients and S2 basis. `paths=0x7f` confirms dual P14 and full-warp and fallback paths at all three reduction widths.
- An earlier native FP32 smoke reload failed (`1.53e−5` combined E/F RMSE drift vs `<1e−5`). Smoke now requires exact live/EMA state and that numerical gate on FP64 EMA evaluations. Native metrics must be finite; their difference is diagnostic. The sm89 round trip matched exactly, with FP64 drift `0` and native FP32 drift `9.87e−6`.
