# Loup-F V4 training throughput

**On RTX 4000 Ada, the optimized trainer took 1.66 ms/update for MatPES and 1.52 ms/update for OMat24.** These are measurements of one direct V4 workload, not projections for a full corpus, joint training, other GPUs or MD.

| Corpus | Train ms/update A → B | Train speedup | By build order AB / BA | Warm native call (s) A → B | Call speedup |
|---|---:|---:|---:|---:|---:|
| MatPES | 5.1279 → 1.6633 | 3.0830× | 3.075× / 3.091× | 14.3532 → 5.4588 | 2.6294× |
| OMat24 | 4.2416 → 1.5193 | 2.7919× | 2.792× / 2.793× | 12.0010 → 4.8524 | 2.4732× |

Medians of four runs per side, 18 epochs × 128 updates per run, each ≥3.49 s of training. Speedups are ratios of medians. Final EMA validation force RMSE (meV/Å) varied across repeats: MatPES A 407.04–411.05, B 406.98–415.23; OMat24 A 534.29–537.50, B 530.31–540.97. These short runs do not establish equal convergence.

## Workload and timing

A is `80ca593`, with only its host timer corrected to wait for the last optimizer step. B is the optimized [native trainer](../../tools/loup_f_gate1/README.md); its required epoch-loss readback provides the same synchronization. Both start from the same [direct 128k × 3 final checkpoint](pretraining_fits.csv) per corpus (seed 42, Reg1, shifted ZBL), with fresh optimizer state. No benchmark test split is used.

From the ordered [128k training and 512 validation splits](PRETRAINING_128K.md), take frame `s*b + (17*b+3)%s` in each zero-based block `b` of length `s=32` for training or `8` for validation. This gives 4,096/64 frames per corpus. For `head=matpes` or `omat24`:

```sh
loup_f_train --load-ckpt "$checkpoint" --train-head "$head=$train4096" \
  --valid-head "$head=$valid64" --epochs 18 --batch 32 --eval-every 1 \
  --lr 0.003 --lr-final 0.0001 --ema 0.98 --wE 1 --wF 20 --wS 5 --seed 42 --timing
```

This reproduces the workload, not the paired harness. On an idle RTX 4000 Ada, build each side separately with CUDA 13.2.86, `-O3 -std=c++17 -arch=sm_89`, fresh caches and isolated symbols. Load both into one process, warm each for one epoch, then run ABBA without profiling. Repeat in a second process with reversed build/load order. Each arm reloads its starting checkpoint. Train time includes shuffling, uploads, forward/backward and completed optimizer steps. Native-main time also includes parsing, setup and evaluation every epoch, **not** process/library startup or checkpoint writes.

SHA-256 prefixes: A/B source manifests `251ae527c3b9` / `15b4773fc89b`; MatPES/OMat24 starting checkpoints `2b63a0fcb3f6` / `768646d19689`; standalone B trainers sm89/sm86 `637845824fb4` / `cd0e9a2a78d0`.

## What changed

Separate CUPTI traces, one epoch (128 updates). Percentages are shares of A's device span, including gaps. B's trace confirms the split dense kernels, specialized dual P14 and 13 compact SOAP eigensolves per corpus.

| Corpus | Device span A → B (ms) | Dual S1 atom backward | Dual S2 pair | Dual S1 edge backward | Three kernels | Host→device |
|---|---:|---:|---:|---:|---:|---:|
| MatPES | 684.65 → 242.00 | 20.86% | 19.28% | 19.21% | 59.35% | 0.79% |
| OMat24 | 567.95 → 225.15 | 25.05% | 13.06% | 15.39% | 53.50% | 0.74% |

- FP32 S1-B/P14 with `k2=4`, `H1=64`, `H_exp=16` shares the 50×64×16 dense work across warp lanes and reuses site intermediates. Other shapes and FP64 retain generic site evaluation. Standardization stops after raw invariants.
- FP32 Reg1/P14 specializes the dual pair calculation. The primal force pass also returns pair energy without a collective or tail term. Edge kernels reuse radial intermediates. Full FP32 warps combine shared-weight gradients before atomic addition; partial or divergent warps use individual atomics.
- Blocked SOAP keeps the transposed Jacobi basis in shared memory for FP32 dimensions 65–72 when no larger side is active. The grid requests 41,760 bytes of dynamic shared memory (matrix stride 73); a larger dimension keeps the entire grid generic. The optimizer processes only registered Adam blocks in its Adam pass. No change to precision, directed-edge equations, cutoffs, loss or optimizer equations.

## Numerical limits

One fixed update with the same live weights, first shuffled batch and **12-epoch** learning-rate schedule, separate from timing. Entries are **A/A repeat / A/B**, relative L2 against the first A. ΔP and ΔEMA compare the update vectors, not final weights. The optimizer gradient norm agreed with a host recomputation to relative tolerance `5e−6`.

| Corpus | Force | Loss | Gradient | ΔP | ΔEMA |
|---|---:|---:|---:|---:|---:|
| MatPES | 3.98e−7 / 4.18e−7 | 3.16e−8 / 3.45e−8 | 2.91e−6 / 5.10e−6 | 8.49% / 8.39% | 2.65% / 2.62% |
| OMat24 | 7.47e−8 / 6.68e−8 | 6.39e−8 / 2.89e−8 | 1.89e−6 / 1.74e−6 | 13.86% / 13.72% | 3.96% / 3.92% |

Mean `B−A` and mean `(B−A)·sign(A)` over components, respectively: MatPES forces `−9.50e−10 / −6.81e−9` eV/Å, gradients `−1.04e−8 / +2.53e−8`; OMat24 forces `−8.71e−10 / −2.37e−8` eV/Å, gradients `+1.47e−9 / +2.88e−8`. FP32 accumulation order changes and baseline atomics are nondeterministic. Small gradient differences coexist with substantial update variability even on A/A. This is not bitwise replay or evidence of equivalent long-run accuracy.

Independent trained-EMA probes on actual validation frames, not synthetic compressions. Maximum absolute A/B component differences include all energy offsets and core terms. W is the six-component virial, not stress.

| Corpus / one-based frame | Closest pair (Å) | E (eV) | F (eV/Å) | W (eV) |
|---|---|---:|---:|---:|
| MatPES 195 | Si–O 1.65511 | 1.67e−6 | 7.15e−7 | 5.72e−6 |
| MatPES 40 | H–H 0.70721 | 2.38e−7 | 4.14e−7 | 4.77e−7 |
| OMat24 81 | Se–Se 2.35764 | 9.54e−7 | 2.98e−7 | 5.96e−7 |
| OMat24 355 | H–H 0.85903 | 2.38e−7 | 2.38e−7 | 9.54e−7 |

## Standalone checks

- On sm89, `loup_f_train_f64 --gradcheck` passed all six FP64 cases: F/W/parameter/ZBL finite differences `<1e−6`, O(3) E/F `<1e−12`, Newton III `<1e−13`. Production-width FP32 versus generic FP64 required `||g32−g64||₂ ≤ 5e−4 ||g64||₂ + 1e−7` for the whole gradient and each shared block. Relative L2 was `1.27e−6` overall; `1.94e−6 / 2.36e−6 / 1.61e−6 / 7.13e−7` for mix, S1 basis, pair coefficients and S2 basis. `paths=0x7f` confirms P14 specialization and full-warp and fallback paths at all three reduction widths.
- All 18 sm89 invocations passed, including V3 P8+tail, an edgeless cell, V4 32+1 resume/reload on both corpora, ridge and nominal MD parity/finite differences/O(3). sm86 also passed a trained V4 MatPES update. `--selftest`: 53/53 each for sm89 FP32/FP64 and sm86 FP32. Smoke, Gate0A export and frozen-trunk transfer passed on both GPUs. These are checks, not standalone timing comparisons.
- **Reload caveat:** an earlier FP32 smoke run failed its combined E/F RMSE drift check (`1.53e−5` vs `<1e−5`). The final smoke test requires exact checkpoint state plus that same numerical threshold on FP64 EMA evaluations before/after reload. Native metrics must be finite; their difference is diagnostic because FP32 atomics are order-dependent. Final sm89/sm86 state matched, FP64 differences were `0 / 6.39e−14` and native FP32 differences `5.39e−6 / 6.11e−6`.
