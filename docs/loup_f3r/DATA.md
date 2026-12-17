# Loup-F3R data and development benchmark

[Experiment lock](BASELINES.json) · [matched scores](BASELINES.csv) · [archived prediction replay](BASELINES.replay.json) · [decision gates](README.md#decision-gates)

Use the existing Loup-F cache. **No upstream test labels, network access, new fit, or GPU are needed.** The paths below are relative to the cache unless otherwise noted. From the repository root on the shared Linux workstation:

```sh
C=/mnt/homes/zwingel
P=$C/loup-f2-refs/.venv/bin/python
F=tools/loup_f3r_data/freeze.py
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -B "$F" catalogue
"$P" -B "$F" replay "$C"
"$P" -B "$F" smoke "$C"
"$P" -B "$F" args "$C"
"$P" -B "$F" exposure 42 "$C/loup-f-refine/a116/results/spline115m0-42/train.log"
```

`catalogue` emits CSV from hash-pinned local tables. A missing population is **unavailable**, not zero. `replay` reads the three archived final checkpoint files, logs and force predictions plus cached GRACE predictions, and checks development identities, labels, masks and scores. The reference replay used CPU on leto (NumPy 2.2.6, ASE 3.29.0); these are **rescored existing fits**, not new inference or a full TRAIN rehash. `smoke` prints a JSON argv list for two older TRAIN subsets (8,253 MatPES / 8,526 OMat24) and two 512-frame validation files. These subsets predate the purge: use only for plumbing, never initialize a scored fit from smoke weights.

`args` streams SHA256 over **all** ordered TRAIN and validation files before emitting a JSON argv list including epoch, batch and sampling options. Pass it as tokens, not a shell command. Do not mix `growth-release` with `protected-growth`. [bp100](../loup_f/holdout_purge.json) and [growth](../loup_f/growth.json) pin the six blocks:

| Order | Head / source | Available | Per epoch |
|---|---|---:|---:|
| 1 | MatPES PBE, bp100 | 315,282 | 315,282 base + 65,536 low replay |
| 2–3 | OMat24 million + protected-growth/random | 720,896 + 753,664 | 438,433 ordinary |
| 4–6 | OMat24 targeted + radial + diverse65/random | 32,717 + 131,072 + 65,536 | 229,325 protected |

That's 2,019,167 available, 1,048,576 presentations per epoch, batch 256. At E12: 49,152 updates, 12,582,912 presentations. `exposure` checks each seed's balance, draw order and cumulative updates, structures and atoms every epoch against [the original curves](../loup_f/cross117_curves.csv). Do not require the same edge counts for different radii. Use fresh fits and final EMA, never validation-best or selected trajectories. For B0: V35 P14 spline, site rank 16, no extra transport, 5.2 Å lists, centered blocked SOAP refreshed every 32 steps, learning rate .003 → .0001, EMA .98, E/F/S 1/20/100. See archived `run.cmd` under each fit and [checkpoint pins](../loup_f/cross117_models.csv). Architecture controls are not new datasets.

## How to read the scores

Primary force-component RMSE (meV/Å) on **full development**: all 27,755 general OMat24 sites; the exact [preselected](../loup_f/long120_blind.csv) 2,529 non-H rare compressed endpoints with reference norm ≥5 eV/Å; 9,751 MatPES sites below 0.5 eV/Å. B0 **213.47 / 351.73 / 152.72** vs released GRACE-3L-OMAT-large **120.39 / 196.17 / 116.02**. The [common](../loup_f/million_coverage.csv) masks intersect archived MACE eligibility (2,910 of 3,584 frames). `validation_low` also requires upstream `validation.parquet` (4,523 full / 4,293 common sites); its ordering can reverse. Neither replaces full low. The development panel includes upstream TRAIN samples; external training overlap is unknown. No refit or head remapping. See [release sources and licenses](../../tools/loup_f_gate1/benchmark_external_models.py).

Pool squared component errors over seeds 42–44, not model predictions. [Paired screening](../../tools/loup_f_gate1/paired_screen.py) uses 2,000 paired reduced-formula bootstrap draws, RNG seed 20261217; percentile 95% intervals condition on fitted checkpoints. Report all fits and individual formula influence separately. A trajectory series is one dependent group; use parent or prototype blocks for those analyses. Keep independent lock metadata for exclusions only. Never read or score `independent/labels` here.

Report full-mask candidate minus B0 deltas: general ≤−5, rare ≤−10, low ≤+2 for the research screen; separately report whether low actually improves (<0). Require no systematic energy or stress degradation, numerical checks, thermal-reserve review and small-cell physics evidence as in the contract. No production qualification from these numbers: retain the 1 fs, 10 ps, ≤0.02 meV/atom physical excursion gate on **every** required start, no damping or trajectory removal.

Data sources: [Kaplan et al., MatPES](https://arxiv.org/abs/2503.04070), PBE v2025.3 (BSD-3-Clause); [Barroso-Luque et al., OMat24](https://arxiv.org/abs/2410.12771), TRAIN 241018 and 251210 (CC BY 4.0). [Original provenance](../loup_f/PRETRAINING_LONG.md). No structures or weights redistributed.
