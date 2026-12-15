# Loup-F Gate 1 Screen Results (81dc479)

> **Scope: tiny screen runs only — this is not a full Gate 1 pass.** No timing
> claims. 168 fits in 10 groups (78 matrix-summary fits + 90 hybrid fits).
> Metrics: [`GATE1_METRICS.csv`](GATE1_METRICS.csv) (192 data rows — the
> CSV expands each ridge fit into its 5 probes).
> Units everywhere: val E in meV/atom, val F in meV/Å, val S in meV/Å³
> (final-EMA evaluation; n3tbu has no stress labels, S is null there).

## Revision and runner

- Trainer revision: `81dc479ce372a5466822f4f3fbd0b02a4ae40cb4` (Gate0+Gate1
  archives; Gate0 binaries reused/shared per arch, not rebuilt).
- Screen runner: commit `f21cbc9` (includes base `5405afb`, which added
  `prepare_matpes_teacher.py`); `tools/loup_f_gate1/run_screen.py` at that
  commit has sha256
  `647516b145ddba19dc849715d5f87e5fb32e4c75acb452eea34f57e286324e1f`.
- Stability note: the dual-sigmoid overflow fix (stable at −89) is in this
  trainer revision; the previously failing seed-43 MatPES transfer fits are
  green here. Native FP64 smoke/gradient/local tests confirmed at this
  revision. STO Gate0A parity probe (S1-B/P14 fit, S2 export parity only,
  quoted verbatim from the fit log):
  `[Gate0A Export Parity -> k_b2p_simt<14,LPA=8,FP16-LUT>] dE/at=3.98e-06 F_rmse=2.46e-05 b_rmse=1.77e-05 wbar_rmse=3.05e-05 W6/V_max=2.90e-07 [PASS]`

## Hardware placements and guards

Strict idle-only GPU guard before every group (two utilization samples 2 s
apart both exactly 0, 0 compute apps, memory < 512 MiB; retry-until-clean
pair tolerated teardown lag). `TMPDIR`/CUDA cache under per-run scratch on
`/mnt/homes/zwingel/...` only. Same GPU within each comparison set.

| host (arch) | groups |
|---|---|
| leto (sm_89) | sto matrix, hybrid-sto, hybrid-sto-reg1, hybrid-matpes, hybrid-matpes-matched |
| leeloo (sm_89) | water matrix, n3tbu matrix |
| murphy (sm_89) | salt matrix, hea matrix |
| trillian (sm_86) | nanbocl4 matrix |

## Data provenance

- Screen subsamples: deterministic 16 train / 6 valid frames per chemistry
  from the original train/valid pools only (tests never read), staged under
  `<root>/screen/<chem>/{train16,valid6}.xyz` (`<root>` below =
  `/mnt/homes/zwingel/loup-f-gate1` on workstations, the local stage mirror
  locally). Teachers: sto/salt/hea MH-1 `omat_pbe`, water MACE-OFF24-medium,
  nanbocl4 fine-tuned Loup, n3tbu MACE-OFF24-medium.
- STO QE DFT (`<root>/dft/sto_qe/`): train = `train_ft` (60 fr), valid =
  `train_ev` only (60 fr); all test sets deliberately excluded.
- MatPES public slice: Kaplan et al., MatPES, arXiv:2503.04070; dataset
  `materialyze/matpes`, config PBE only, pinned sha
  `d989f232ca2cf792b2aecdfa5d0086a81bc71f20` (v2025.3, BSD-3-Clause).
  Pure O–Ti (`chemsys == "O-Ti"`) train 32 / validation 16, file-order
  parquet scan, deduped by `matpes_id` + geometry hash; stress converted
  VASP kbar → ASE eV/Å³ ×(−0.1/160.2176634), Voigt order unchanged.
- Matched Ti–O teacher labels: next 22 unique pure O–Ti TRAIN rows after
  the DFT 32+16 (16 train / 6 valid), DFT labels stripped, labelled with
  the native MH-1 `omat_pbe` bundle through `libloupmd.so` only (no torch,
  no `.model`): bundle `mace-mh-1_8_22_38_567a18e995efc22c.loup`,
  sha256 `979b0b5b0adbffc3dfc04e3c3a355964efd3cbddc4a0eecf46675134d421da32`.
  Teacher labels verified finite, 22/22 nonzero off-diagonal stress,
  teacher≠DFT on every frame (max |ΔE| 0.57 eV/frame, RMS ΔF 0.114 eV/Å vs
  held-out DFT sidecar), train/valid disjoint by id and geometry.
- Quarantined: the NaNbOCl₄ r²SCAN DFT pool is **not** used anywhere here
  (its frames fed teacher fine-tuning rounds; independence uncertifiable).
- No claim is made that any geometry is independent of the original
  foundation-model training corpora. No test-set tuning: all selection on
  validation, fixed seeds 42/43/44, final-EMA metrics.

## Reproducible commands

Guard requirements for every GPU command: local runs only via
`local_gpu.py run` queue (non-timing checks first); workstation runs only
under the strict idle-only guard above with caches under
`/mnt/homes/zwingel` scratch. Toolchain env on workstations:
`PATH=<toolchain>/bin:$PATH`, `LD_LIBRARY_PATH=<toolchain>/lib:<toolchain>/lib64`,
`NVCC=<toolchain>/bin/nvcc`.

```bash
# MatPES DFT slice (pyarrow venv; pinned parquet, pure O-Ti via tier order)
python3 tools/loup_f_gate1/prepare_matpes.py --parquet \
  --raw-dir <raw-cache> --tier-order 2,1,3 --outdir <root>/dft/matpes_pbe

# Extra matched O-Ti geometries (DFT labels stripped; CPU scan)
python3 tools/loup_f_gate1/prepare_matpes_teacher.py select \
  --raw-dir <raw-cache> \
  --exclude-xyz <root>/dft/matpes_pbe/train.xyz <root>/dft/matpes_pbe/validation.xyz \
  --outdir <stage>/ti_o_raw

# Native MH-1 omat_pbe labelling (LOUP_LIB must already point at an
# existing libloupmd.so; run under the GPU queue/guard)
LOUP_LIB=<libloupmd.so> python3 tools/loup_f_gate1/prepare_matpes_teacher.py label \
  --bundle <cache>/mace-mh-1_8_22_38_567a18e995efc22c.loup --head omat_pbe \
  --indir <stage>/ti_o_raw --outdir <stage>/screen/ti_o

# Matrix screen (example: sto; repeat per chemistry/host placement)
python3 tools/loup_f_gate1/run_screen.py matrix --chemistry sto \
  --train <root>/screen/sto/train16.xyz --valid <root>/screen/sto/valid6.xyz \
  --bin <src>/bin/loup_f_train --ridge-bin <src>/bin/gate1a_ridge \
  --out <scratch>/out/sto-matrix

# Hybrids (seeds 42/43/44; 27 fits with --teacher-root, 18 without)
python3 tools/loup_f_gate1/run_screen.py hybrid \
  --teacher-train <root>/screen/sto/train16.xyz --teacher-valid <root>/screen/sto/valid6.xyz \
  --dft-train <root>/dft/sto_qe/train.xyz --dft-valid <root>/dft/sto_qe/valid.xyz \
  --teacher-root <root>/screen --seed 42 --seed 43 --seed 44 \
  --bin <src>/bin/loup_f_train --out <scratch>/out/hybrid-sto
# regime-1 variant: add `--s1-regime 1` and `--out <scratch>/out/hybrid-sto-reg1`
# MatPES OOD specialist: same, teacher sto pair, --dft-train <root>/dft/matpes_pbe/train.xyz
#   --dft-valid <root>/dft/matpes_pbe/validation.xyz, NO --teacher-root (18 fits)
# MatPES matched specialist: --teacher-train <root>/screen/ti_o/train16.xyz
#   --teacher-valid <root>/screen/ti_o/valid6.xyz (18 fits)
```

## Matrix screen (seed 42, final EMA)

Best-by-F grid row plus matched S1-B controls (P0 = S1-only, coll = P14
collective, reg1 = P14 regime-1) and ridge probes (below). F in meV/Å.

| dataset | best grid (config, E/F/S) | S1-B P8 F | S1-B P14 F | S1-B P16 F | P0 ctrl F | coll1 F | reg1 ctrl F |
|---|---|---|---|---|---|---|---|
| sto | S1-C P16, 90.49/176.37/5.017 | 252.27 | 248.33 | 257.33 | 268.65 | 249.95 | 208.19 |
| water | S1-C P14, 117.00/364.08/6.028 | 492.60 | 467.33 | 427.37 | 519.65 | 478.77 | 294.57 |
| salt | S1-B P16, 98.12/240.71/2.098 | 242.61 | 245.79 | 240.71 | 259.12 | 245.04 | 243.31 |
| hea | S1-A P16, 393.03/578.11/50.626 | 692.47 | 722.80 | 607.57 | 741.41 | 693.73 | 577.22 |
| nanbocl4 | S1-A P14, 178.64/685.46/13.585 | 798.33 | 770.79 | 782.80 | 802.24 | 773.05 | 673.45 |
| n3tbu | S1-C P16, 472.47/545.61/— | 758.75 | 746.04 | 692.25 | 786.18 | 739.56 | 627.97 |

Ridge diagnostics (nested probes S1 → P8 → P14 → P16 → P16+chi from the
single ridge fit lineage; λ selected by validation — diagnostics versus
the S1 probe only, **not** independent trainings; F in meV/Å):

| dataset | S1 F | P8 F | P14 F | P16 F | P16+chi F |
|---|---|---|---|---|---|
| sto | 375.72 | 289.22 | 260.10 | 245.59 | 244.49 |
| water | 651.53 | 456.54 | 447.12 | 420.80 | 420.70 |
| salt | 282.46 | 263.88 | 251.97 | 245.23 | 244.99 |
| hea | 879.99 | 777.15 | 693.76 | 611.48 | 582.47 |
| nanbocl4 | 801.60 | 800.30 | 787.80 | 781.44 | 780.35 |
| n3tbu | 847.74 | 787.14 | 742.13 | 714.12 | 712.26 |

## Hybrid transfer (medians of seeds 42/43/44, final EMA)

Force medians in meV/Å (full E/F/S in the CSV). Step counts include
pretraining/replay optimizer steps — they are bookkeeping, **not**
cost- or wall-matched comparisons. Direct controls are independent fits
(GPU atomic-order variation applies); MatPES specialist-matched and OOD
cards are reported separately, never pooled.

| comparison | direct (steps) | transfer, no replay (steps) | transfer+replay (steps) |
|---|---|---|---|
| STO-QE reg0 (targeted warm-start) | 41.16 (555) | 32.75 (561) | 33.28 (552) |
| STO-QE reg0 shared arm | shared replay 32.14 (1032) | longer direct 29.29 (1035) | — |
| STO-QE reg1 (targeted transfer) | 45.32 | 37.06 | 38.45 — loses vs reg0, not promoted |
| MatPES OOD (STO teacher → MatPES) | 593.68 | 716.24 | 741.25 |
| MatPES matched (Ti–O teacher → MatPES) | 608.19 | 616.13 | 629.98 — uncertain |

Reading: on matched/targeted STO-QE, regime-0 specialist warm-start wins
on 3/3 paired seeds (transfer_matched vs direct_matched) at comparable
step totals including Stage A (561 vs 555 steps; replay 552) — no matched
atom- or wall-cost claim. The shared arm (14-species, 3-head
teacher/off24/nb_r3 source, transferred STO-only via `shared_sto_replay`)
loses to the longer direct control (1032 vs 1035 steps). On public
MatPES O–Ti, the STO-teacher OOD transfer clearly hurts (716–741 vs
594); the matched Ti–O teacher arm (384 steps incl. pretraining) is
within noise of direct on medians (608 vs 616/630), although its replay
fit beats `direct_dft_matched` on 2/3 paired seeds despite the higher
median — three seeds, inconclusive. Regime-1 loses to regime-0 on the
targeted transfer and is not promoted.

## Interpretation and limits

- This evidences **targeted teacher warm-start value only** — not universal
  replay benefit and not broad transfer. OOD MatPES transfer from the STO
  teacher is a clear negative; matched-chemistry teacher pretraining is
  neutral-to-slightly-positive within seed noise.
- Not whole-MD validation: no production MD, 10 ps NVE drift, melting, or
  tensor-core signed-error gates are claimed here. Runs are tiny
  (16-frame screens, ≤48-epoch fits) and noncompetitive by design.
- Foundation-corpus independence is not claimed for any geometry pool;
  the quarantined NaNbOCl₄ DFT pool remains excluded.
