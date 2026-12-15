# Loup-F scale results: 24 direct fits (4k + 32k) and transfer set

For the matched shifted-core, hot-data and integrator comparisons using these controls, see [Stability results](STABILITY_RESULTS.md).

Complete primary set: 4096-frame (4k) and 32768-frame (32k) direct fits for
MatPES and OMat24, 24 fits total (the 512-frame pilot is excluded). Raw
per-fit values are in [`scale_metrics.csv`](scale_metrics.csv) (24 rows);
the downstream STO-QE hybrid arms and the joint two-head fits are in the
separate [`scale_transfer.csv`](scale_transfer.csv) (33 rows). This document
carries median comparisons only. Final-epoch (EMA) metrics are PRIMARY;
best-checkpoint values are diagnostic and are never substituted for finals.
No timing/speed claims are made. 32k covered/novel subset evaluations are
still pending and are not reported here.

## Setup

- Architecture (all direct fits): S1-B/P14, `sw=2 coll=0`, zbl=1, r² warp0,
  rc 4.2/5.2, tail 0/5.5, H1 64 / H-exp 16, EMA 0.98, lr 0.003→0.0001,
  wE/wF/wS 1/20/5, batch 32, seeds 42/43/44, regimes 0 and 1 paired by seed.
- Optimizer steps matched at 3072 across sizes: 4k = 24 epochs × 128 steps
  (`--eval-every 4`); 32k = 3 epochs × 1024 steps (`--eval-every 1`). The
  512-frame validation set is byte-identical (same SHA256) across sizes
  within each dataset. No test head is ever evaluated (`test=0` in every
  trainer Config line).
- GPUs are recorded per fit in the CSV (MatPES and OMat24-32k fits on
  RTX 4000 Ada sm_89; OMat24-4k fits split sm_89/sm_86).
- Zero-prediction validation F baselines (preflight): MatPES 672.532 meV/Å,
  OMat24 3352.282 meV/Å.

## Datasets, citations, input hashes

- **MatPES** (PBE): A. D. Kaplan, R. Liu, J. Qi, T. W. Ko, B. Deng,
  J. Riebesell, G. Ceder, K. A. Persson, S. P. Ong, "A Foundational
  Potential Energy Surface Dataset for Materials", arXiv:2503.04070 (2025).
  Dataset `materialyze/matpes`, config PBE, pinned SHA
  `d989f232ca2cf792b2aecdfa5d0086a81bc71f20` (v2025.3, BSD-3-Clause). The
  Gate-1 docs abbreviate this as "Kaplan et al., MatPES, arXiv:2503.04070"
  (first author and arXiv ID correct; the paper title is the full title
  above, MatPES being the dataset name).
- **OMat24**: L. Barroso-Luque et al., "Open Materials 2024 (OMat24)",
  arXiv:2410.12771. Dataset `facebook/OMAT24` (CC BY 4.0), rattled-subsample
  shards only; per-shard source hashes and selection rules are recorded in
  the staging `provenance.json` referenced by the reproducible-commands
  section.

Input SHA256 (identical for all seeds/regimes of a group):

| group | train SHA256 | valid SHA256 |
|---|---|---|
| matpes 4k | `ce0743eec5c817583a6f877ecd5182a3da1dcfbc8babe684ab37b77112b84da9` | `07909f99c012562e47584e18857595dc366fbfcef75d4a69e49bb97882f917c2` |
| matpes 32k | `620088e1c37d627e5fac56fc8568ea87393503314eadb2c0a3e7e71f4698da26` | `07909f99c012562e47584e18857595dc366fbfcef75d4a69e49bb97882f917c2` |
| omat24 4k | `79e055b214f1b1c557e7d8895d9f17f4ad074cadf56705ac1b39607620a118ac` | `66404231232ca6c130a4592bf322c2369ca2c9d5e9f1da52b88f51263ff474a4` |
| omat24 32k | `e33f91b222a196559ec63ee5558a40debe915c8bc91d013b14bcea32eae52d40` | `66404231232ca6c130a4592bf322c2369ca2c9d5e9f1da52b88f51263ff474a4` |

**Exclusions (MatPES):** both MatPES selections exclude every ID previously
used in the Gate-1 pure O–Ti slice (32 train + 16 validation frames;
manifest counter `excluded_prior_ids=48`). The exact 48 excluded IDs:

```text
matpes-20240214_1008677_1 matpes-20240214_1008677_11 matpes-20240214_1008677_12 matpes-20240214_1008677_2 matpes-20240214_1008677_9 matpes-20240214_1071163_11 matpes-20240214_1071163_7 matpes-20240214_1071163_9 matpes-20240214_1215_0 matpes-20240214_1215_1 matpes-20240214_1215_13 matpes-20240214_1215_36 matpes-20240214_1215_7 matpes-20240214_1217105_3 matpes-20240214_1217135_0 matpes-20240214_1217157_0 matpes-20240214_1426806_29 matpes-20240214_1426806_40 matpes-20240214_1426806_43 matpes-20240214_1426806_5 matpes-20240214_1426806_6 matpes-20240214_1426806_8 matpes-20240214_25433_11 matpes-20240214_25433_19 matpes-20240214_25433_31 matpes-20240214_25433_34 matpes-20240214_25433_7 matpes-20240214_2664_1 matpes-20240214_2664_2 matpes-20240214_754333_6 matpes-20240214_755264_14 matpes-20240214_755264_23 matpes-20240214_755264_3 matpes-20240214_755264_5 matpes-20240214_755264_9 matpes-20240214_766454_0 matpes-20240214_882_3 matpes-20240214_978968_1 mp-1101022 mp-1147 mp-1217135 mp-25262 mp-32813 mp-390 mp-458 mp-557812 mp-559964 mp-572822
```

## Median results, direct fits (validation; E meV/at, F meV/Å, S meV/Å³)

Learned = best-checkpoint F below the epoch-0 F (per run).

| dataset | size | regime | final median E | final median F | final median S | best median F (diag.) | paired final ΔF reg1−reg0 per seed | learned |
|---|---|---|---|---|---|---|---|---|
| matpes | 4k | 0 | 662.490 | 792.680 | 72.421 | 673.530 | — | 3/3 |
| matpes | 4k | 1 | 594.690 | 696.480 | 51.106 | 645.080 | −46.250, −176.390, −113.760 | 3/3 |
| omat24 | 4k | 0 | 625.880 | 5859.040 | 110.453 | 4270.900 | — | 1/3 |
| omat24 | 4k | 1 | 424.230 | 1474.910 | 32.262 | 1474.910 | −6930.490, −1715.110, −4429.980 | 3/3 |
| matpes | 32k | 0 | 670.960 | 652.560 | 61.950 | 602.440 | — | 3/3 |
| matpes | 32k | 1 | 597.270 | 562.280 | 44.137 | 562.280 | −90.280, −37.090, −174.740 | 3/3 |
| omat24 | 32k | 0 | 1792.530 | 6507.130 | 147.321 | 4915.060 | — | 1/3 |
| omat24 | 32k | 1 | 414.300 | 891.980 | 31.934 | 891.980 | −62265.670, −1119.670, −5615.150 | 3/3 |

Active species / parameters: MatPES S=83 (814976 params reg0, 215864 reg1);
OMat24 4k S=75 (679136 / 189416); OMat24 32k S=78 (728636 / 199184). Reading:

- Regime 1 beats regime 0 on the primary final F for every seed, dataset
  and size (all paired ΔF < 0 above).
- MatPES: both regimes learn vs epoch-0 at both sizes. At 4k the finals sit
  above the zero-prediction baseline (672.532) even though bests mostly beat
  it; at 32k regime 1 finals (median 562.280) are below the zero baseline,
  regime 0 straddles it.
- OMat24 regime 0 is unstable at the shared settings at both sizes (only
  1/3 seeds learned each time; 4k median final F 5859.040). This is a
  per-seed training instability, **not** evidence of universal regime-0
  architecture inferiority: OMat24-32k reg0 raw finals are 63126.700
  (seed 42, diverged), 2049.900 (seed 43, learned) and 6507.130 (seed 44) —
  see the CSV for the raw per-seed values. Regime 1 learns strongly on all
  seeds (32k median final F 891.980, all seeds below the zero baseline).

### Covered/novel subsets, 4k (corrected split)

Subset definition (native CSR geometry, cutoff 5.2 Å): distinct unordered
Z–Z pairs within the cutoff, including nonzero periodic self-images; a
validation frame is *novel* if at least one of its pairs is absent from the
4096-frame training set, else *covered*. Corrected 4k counts: MatPES
433 covered / 79 novel; OMat24 394 covered / 118 novel. Median final-EMA
subset F (meV/Å): MatPES reg0 covered 803.020 / novel 724.810, reg1
701.560 / 650.130; OMat24 reg0 covered 6306.700 / novel 3954.110, reg1
1327.140 / 1943.250. Meaning: regime 1 improves both subsets in both
datasets; OMat24-reg1 novel frames (unseen element pairs) remain harder
than covered frames, while MatPES novel medians sit slightly below covered
ones (frame-level novelty coexists with mostly-seen pairs). Consistency
check: atom-count-weighted recomposition of the subset F values reproduces
each full-validation final F within 0.007 meV/Å (print rounding; subset
evaluations ran on sm_89, including for sm_86-trained OMat24 fits), while
naive frame-count weighting deviates by up to 26 meV/Å — component
(atom) weighting is the correct recomposition.

## Downstream STO-QE hybrids and joint fits

Per-seed rows (including intermediate teacher-stage fits) are in
[`scale_transfer.csv`](scale_transfer.csv); settings common to all STO arms:
regime 1, S=3, 8984 params, batch 4; STO-QE train/valid 60/60 frames
(SHA256 `6196a977…58193` / `46369e43…7743`); STO teacher screen 16/6 frames
(`fd6ff049…56bd` / `e8f65913…c3c3`); parents are the per-seed 3072-step
regime-1 primary checkpoints (hashes per run in the CSV).

| arm | downstream steps | median final F |
|---|---|---|
| fresh_direct (QE only, 31 ep) | 465 | 49.41 |
| transfer_matpes32k (QE 31 ep) | 465 | 42.78 |
| transfer_omat32k (QE 31 ep) | 465 | 36.87 |
| matpes32k_qe37 (QE 37 ep) | 555 | 39.12 |
| omat32k_qe37 (QE 37 ep) | 555 | 33.33 |
| matpes32k_teacher_qe (teacher 96 + QE 465) | 561 | 28.66 |
| omat32k_teacher_qe (teacher 96 + QE 465) | 561 | 28.96 |

Against the nearest-duration QE-only controls, the teacher→QE hybrids win
3/3 paired seeds for both parents (MatPES 28.66 vs QE37 39.12; OMat24
28.96 vs 33.33), and every transfer/hybrid arm beats fresh QE-only 31ep.
Caveats: 561 vs 555 updates is near- but not exact step matching; teacher
frames carry 320 atoms vs QE frames 40 atoms, and the schedule restarts
between stages, so this is **not** equal-FLOPs and does **not** isolate an
effect of the teacher labels alone — the controlled element is the matched
3072-step parent per seed. Historical Gate-1 specialist `transfer_matched`
medians (Reg1 37.06 / Reg0 32.75) are not comparable on source cost (96 vs
3072 pretraining steps) and are not an improvement ordering.

Joint two-head fits (separate CSV rows, per-head metrics only): S=83,
regime 1, 221176 params, 65536 train frames (32768 per head) / 1024 valid
(512 per head), 3 epochs batch 32 = 6144 steps, head weights
W(matpes)=1, W(omat24)=0.04044059652 = (scale_MatPES32k/scale_OMat32k)²,
final checkpoint only (no pooled best). Median final per-head F:
matpes 537.15 (per-seed 522.54/537.15/545.61) vs direct-32k reg1 median
562.280; omat24 1050.02 (987.51/1050.02/1051.91) vs direct 891.980.

### Physics probes (native checks, no production promotion)

Native evaluation/MD checks of the seed-42 hybrid checkpoints on STO-QE
frame 0 (regime 1, 1 fs; tool and protocol in
[`../tools/loup_f_md/README.md`](../tools/loup_f_md/README.md)): E/F/S
parity vs the FP64 primal, finite-difference and O(3) checks PASS,
including the 0.8 Å close-contact check, for both hybrids; the joint
two-head checkpoint likewise passes parity on both named heads (joint
10 ps NVE was not run). The 10 ps NVE peak gate (≤0.02 meV/atom) FAILS for
both hybrids: MatPES→teacher→QE peak |ΔE| = 0.032902 meV/atom (fitted drift
−0.000231656 meV/atom/ps), OMat→teacher→QE peak 0.027826 (drift
+0.000121964) — small excursions with near-zero drift, but the peak gate is
not met. In 300→5000 K heating, closest contacts were 0.744739 Å (MatPES
hybrid, final MSD 10.2743 Å²) and 1.22991 Å (OMat hybrid, MSD 0.9866 Å²);
single-start heating establishes no melting-point claim, and the MatPES
hybrid shows the stronger short-range concern. These checkpoints are not
promoted to production dynamics.

## Reproducible commands

Data preparation (staged once per group; 32k MatPES reuses the same
512-frame validation file, hence the identical validation SHA):

```bash
# MatPES 4k (pyarrow+numpy+ase venv; CPU only); 32k: --n-train 32768
python3 tools/loup_f_gate1/prepare_scale_data.py select \
  --raw-dir <raw-cache> \
  --exclude-xyz <gate1-matpes-slice>/train.xyz <gate1-matpes-slice>/validation.xyz \
  --outdir <stage>/matpes --n-train 4096 --n-valid 512
python3 tools/loup_f_gate1/prepare_scale_data.py verify --outdir <stage>/matpes

# OMat24 (4k first; the 32k run reuses its raw shard cache read-only)
python3 tools/loup_f_gate1/prepare_omat24.py --n-train 4096 --outdir <stage>/omat24
python3 tools/loup_f_gate1/prepare_omat24.py --n-train 32768 \
  --base-raw-dir <stage>/omat24/raw --outdir <stage>/omat24_32k
```

Fits (paired CLI; repeat for seeds 42/43/44 × regimes 0/1, `--head matpes`
for MatPES groups and `--head omat24` for OMat24 groups):

```bash
# 4k primary
python3 tools/loup_f_gate1/run_scale.py \
  --train <matpes/train4096.xyz> --valid <matpes/valid512.xyz> \
  --head matpes --seed <42|43|44> --regime <0|1> \
  --epochs 24 --batch 32 --eval-every 4 --out <out>/matpes/<seed>-r<regime>

# 32k primary (3 epochs x 1024 steps = 3072; same validation file)
python3 tools/loup_f_gate1/run_scale.py \
  --train <matpes32k/train32768.xyz> --valid <matpes/valid512.xyz> \
  --head matpes --seed <42|43|44> --regime <0|1> \
  --epochs 3 --batch 32 --eval-every 1 --out <out>/matpes32k/<seed>-r<regime>

# Transfer/hybrid arms: add the matched init pair from the per-seed
# regime-1 parent final checkpoint (--init-trunk <parent> --init-head
# dft=<parent>, --head dft), then fit STO-QE (31 or 37 epochs); teacher
# stage first fits the STO screen (16/6, 24 epochs) from the parent.
```

Both CSVs were generated from the fit summaries/logs and re-verified
programmatically after the final edits: every direct row against its
`fit.log` Config line, final/best epoch E/F/S and train F, and recorded
input hashes (24/24 rows, 0 mismatches); every transfer/joint row against
its log's final (per-head) metrics and Config (33/33 rows, 0 mismatches);
the median tables above are computed from those verified CSV rows.
