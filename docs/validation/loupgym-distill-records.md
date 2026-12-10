# LoupGYM distillation and active learning: measurement records

Records behind the numbers quoted in [Auto-distillation](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/loupgym/distill.md) and [Active learning](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/loupgym/active.md). These are measurements at the time stated; the test suite does not re-run them.

## Distilled students, RTX 5060 Ti (`sm_120`)

Phase 2 students (`--speed fast50`), with MD timings in NVE at the real time step and 3x gate results. The first two columns are the architecture and the atoms.

| System | `FastLR-SK` architecture | Atoms (`N`) | NVE (us/atom-step) | Langevin (us/atom-step) | 3x gate (E / F / S) | Accuracy (float64) |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| SrTiO3 | `c=(4,4,0)` `t=[16,16,12,8]` `nb=(8,4)` `r=4.6` | 5,000 | 0.0462 | 0.0490 | pass (0.02x / 0.17x / 0.06x) | 960/960 phonons; test F 7.28 meV/A |
| Molten salt | `c=(4,4,0)` `t=[24,16,8,4]` `nb=(8,4)` `r=6.2` | 3,888 | 0.0451 | 0.0474 | pass (0.00x / 0.12x / 0.05x) | test F 8.22 to 8.40 meV/A |
| `n3tbu_v1` | `c=(4,4,0)` `t=[16,16,8,4]` `nb=(8,4)` `r=(4.2,4.8)` | 4,320 | 0.0464 | 0.0493 | pass (0.01x / 0.17x / 0.30x) | test F 20.81 meV/A |
| Water (first student, replaced; see below) | `c=(2,2,0)` `t=[16,16,16]` `nb=(8,8)` `r=(4.2,5.8)` | 5,184 | 0.0464 | 0.0497 | pass (0.11x / 0.31x / 0.59x) | target F 19.78 meV/A (COM 18.1, torque 12.8) |

### The first water student

Its deep wells lay below the closest pairs of its training data: for two rigid waters it gave -59 eV at an O-H distance of 1.25 A, where the teacher (MACE-OFF24-medium) gives +0.8 eV. About one 2 ps Langevin block in ten blew up at 5,184 atoms (300 K, 0.5 fs), and at 1.31M atoms the cell collapsed within 60 steps. The engine matched the PyTorch float64 student, so the defect was in the model.

Its replacement, `water_zG`, has the same architecture and was trained on labels that include close-contact frames (weight 0.03, 1,200 epochs), with ZBL radii 1.1 A (H-H), 0.8 A (O-H) and 2.0 A (O-O) and a ZBL switch at 2 eV. On the validation frames its force RMSE is 23.0 meV/A against 21.0 for the first student, and its largest force error is lower (0.150 against 0.207 eV/A). It ran 100 of 100 Langevin blocks of 2 ps at 5,184 atoms, and 8,000 steps at 1.31M atoms (4,000 NVE, then 4,000 Langevin) without a blow-up. One dip remains: -2.0 eV for two oxygens 1.6 A apart, behind a barrier of +1.9 eV at 1.8 A; no run brought two oxygens closer than 2.35 A.

### Short-range screen (water, RTX 4000 Ada, `sm_89`)

Two students with `auto_distill`'s quick budget and MACE-OFF24-medium as teacher, on the same frames, seed and architecture (`c=(2,2,0)` `t=[16,16,16]` `nb=(8,8)` `r=(3.7,5.8)`): one with `--contact-frames 240 --zbl-switch 2 --zbl-radii data`, one with the defaults. The contacts came out as 240 training and 48 test frames, with no rejection. In 100 Langevin blocks of 2 ps at 5,184 atoms (300 K, 0.5 fs):

| Student | Blocks blown | Force RMSE, validation (meV/A) | Force RMSE, test contacts (meV/A) | Contact energy RMSE against the teacher (eV) |
| :--- | ---: | ---: | ---: | ---: |
| With the options | 0 of 100 | 24.6 | 81 | 0.16 |
| Defaults | 10 of 100 | 20.6 | 18,778 | 25.8 |
| `water_zG` | 0 of 100 | 22.9 | 73 | 0.18 |
| First water student | 13 of 100 | 21.0 | 2,753 | 13.3 |

The options cost accuracy on normal water (24.6 against 20.6 meV/A; `water_zG` paid 22.9 against 21.0). Both new students passed the gate and the MD parity check. For O-O the student with the options keeps a dip of -10.1 eV at 1.5 A behind a barrier of +3.9 eV at 1.7 A, below 1.85 A, where its O-O contacts end. A wider range (`--contact-range inter:O-O=1.4:2.4`) was not screened. The validation frames were in the pool that `auto_distill` split, so these two accuracies compare with each other only.

## Speed on the A100 (A100-SXM4-40GB, `sm_80`)

The four benchmark students, NVE at the real time step, after the MD loop's graph-reuse fix (release 0.0.4). "One call" is a single 500-step call, rebuilds and graph captures included; "sustained" is the median of 1 s blocks after it.

| System | Atoms (`N`) | us per atom-step, one call | sustained |
| :--- | ---: | ---: | ---: |
| SrTiO3 | 5,000 | 0.0367 | 0.0366 |
| Molten salt | 3,888 | 0.0416 | 0.0411 |
| `n3tbu_v1` | 4,320 | 0.0449 | 0.0415 |
| Water | 5,184 | 0.0405 | 0.0401 |

Release 0.0.5 took a further 1 to 3% off these steps (sustained, relative to 0.0.4: SrTiO3 0.983, salt 0.994, `n3tbu_v1` 0.991, water 0.972). One 500-step call then ran at 0.0358, 0.0413, 0.0442 and 0.0392 us per atom-step.

At these sizes each per-step kernel runs at 0.24 to 1.93 waves on the 108 multiprocessors, so a step is more a chain of latencies than of throughput. From about 320,000 atoms the time per atom is flat, at 0.024 to 0.027 us per atom-step (NVE at a time step of 1e-4 fs, so without neighbour rebuilds; measured with an earlier build). The largest whole systems on the 40 GB card: water 1.53M atoms (stable student), SrTiO3 2.37M, salt 2.74M, `n3tbu_v1` 2.56M. Water needs about 27 KB per atom, the others 14 to 18 KB.

## Speed on the H200 (`sm_90`)

Release 0.0.4 on an NVIDIA H200 141 GB (Modal), with the launch variables set as in the 0.0.4 notes (`LOUP_LRSK_MLP4=1 LOUP_LRSK_HEADS_PER_SM=8,5.33 LOUP_H2ROW_BM=64 LOUP_NVE_BLK=64 LOUP_ILMLIP_PRE_SW16=0 LOUP_NB_GROUPS=1 LOUP_NL_LANES=32 LOUP_NL_ONEPASS=1 LOUP_PDL=1`); NVE at the real time step, sustained, nanoseconds per atom-step. From release 0.0.5 these settings are the default on compute capability 9.0.

| System | Atoms (`N`) | 0.0.4 defaults | With the variables | Against the A100's sustained |
| :--- | ---: | ---: | ---: | ---: |
| SrTiO3 | 5,000 | 26.3 | 22.0 | 0.60x |
| Molten salt | 3,888 | 41.7 | 26.0 | 0.63x |
| `n3tbu_v1` | 4,320 | 34.5 | 26.5 | 0.64x |
| Water | 5,184 | 32.9 | 23.9 | 0.59x |

At about 320,000 atoms (no rebuilds, a time step of 1e-4 fs) the step is 12.9 (SrTiO3), 12.3 (salt), 13.7 (`n3tbu_v1`) and 13.8 (water) ns per atom-step with the variables, against 14.4 to 15.8 without them. Beyond that the cost per atom stays flat: 12.7 ns for SrTiO3 at 5,000,000 atoms (about 85 GB) and 13.6 ns for water at 2.65M. The H100 has not been timed.

## Dispersion options (`n3tbu_v1`, omega-B97M-D3BJ)

Subtracting built-in D3(BJ) during training of a 120-epoch matched A/B retrain reduced held-out test force RMSE from 62.17 meV/A (baseline) to 57.23 meV/A (option B), 58.65 meV/A (option C, best energy 0.554 meV/atom) and 58.53 meV/A (option D, 10 A).

Cost of the options on 5,000-atom SrTiO3 (ms per evaluation): option B 1.104 (base 0.974 ms; standard engine D3 costs about 8.4 ms), option C 1.385, option D with `r_disp = 9 A` 3.862. Parity against float64 (energy / force / stress): B 6.5e-9 / 8.8e-9 / 6.1e-11; C 9.2e-9 / 8.9e-9 / 1.6e-10; D 5.2e-9 / 2.1e-8 / 9.3e-10.

## Active learning on the synthetic twin (30 November 2026)

Replay benchmark `loupgym loop bench --seeds 0,1,2,3,4,5 --arms all --batch 16 --cap 192 --preset accurate --taus 5,2,1 --stop-target 2`, six seeds. S3 (the loop) reached 1 to 5 meV/A with 16 to 41 labels, where S1's distilled students stayed at 3 to 47 meV/A until the DFT-only fallback took over at 100 labels. Most of that came from the soft weights of teacher labels: without them the saving factor falls from about 5 to 1.2 to 1.6. With the controller, 24 of 24 runs stopped either on the target with the true error below it or on the floor rule, and the error model's 90% bound covered 0.895 of audit atoms once calibrated. The twin's students have 40 to 70 parameters, so it tests the machinery (selection, audit, calibration, stop rule), not the students' appetite for data; the saving factor that counts comes from real data.
