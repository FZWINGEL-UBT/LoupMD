# Short-contact extrapolation in SrTiO₃

The experiment reuses the weights of the cold-trained `s21n20` student. Its original cold validation and test force RMSEs are 38.260 and 30.202 meV/Å. Two independent 4000 K and 5000 K teacher trajectories expose short cation contacts and a much larger force error. The fresh fixture contains eight snapshots at each temperature and has no trajectory IDs in common with the archived melt training set. [Measurements and raw log paths](oxide-results.json)

| Model | Cold valid | Cold test | Fresh hot | 5000 K ramp |
|---|---:|---:|---:|---:|
| Original s21n20 | 38.260 | 30.202 | 10,527.7 | 0/6 |
| Cation cap | 38.260 | 30.202 | 564.7 | 3/6 |
| Cation and O–O cap, extended O–O core | 38.260 | 30.202 | 603.9 | 6/6 |
| Archived melt-trained s20n19 | 14.912 | 11.881 | 109.1 | 6/6 |
| Archived melt-trained s20n20 | 12.191 | 9.594 | 94.9 | Unmeasured here |

Force entries are component RMSE in meV/Å. Each ramp used 320 atoms, the first cold validation structure, Langevin friction 0.01 fs⁻¹, 1 fs steps, two independent 4 ps blocks per seed and seeds 1, 2 and 3. The setpoint rose from 900 to 5000 K within each block. The simulator checked the kinetic temperature every 100 steps and marked a block failed above three times the current setpoint or if a value became nonfinite.

The cation-only cap still produced O–O separations under 0.8 Å, including in nominally surviving blocks. The shortest O–O separation in 1266 melt training structures was 1.202 Å. This observation motivated the oxygen experiment. The joint treatment completed all 24 ps across the six blocks, with a minimum separation of 1.359 Å, a maximum Cartesian force component of 28.71 eV/Å and final temperatures of 4527–5394 K. Both O–O ablations kept the cation cap active. Extending the core alone gave 570.6 meV/Å on the fresh set. Adding the O–O cap alone gave 608.4 meV/Å. The individual ablations were evaluated on snapshots. [Ablation and ramp logs](runs)

### Conservative change

For each affected pair, the learned network receives the vector `x * r̄/r`. Its angular direction is preserved. The thresholds R in Å are 3.44 for Ti–Ti, 2.80 for Ti–Sr, 3.23 for Sr–Sr and 2.12 for O–O. The corresponding minima over the original cold training set were 3.4410, 2.8005, 3.2370 and 2.1227 Å. The width parameter w is 0.10 Å.

- For r ≥ R, r̄ = r.
- For r ≤ R − 2w, r̄ = R − w.
- Inside the transition, t = (r − R + 2w)/(2w) and r̄ = R − w + w t³(2 − t).

The reverse pass applies the transpose Jacobian with radial eigenvalue 3t² − 2t³ within the transition and tangential eigenvalue r̄/r. Force assembly uses the physical displacement for the virial. The screened-nuclear term always uses the physical distance. The joint treatment extends the O–O screened-nuclear radius from 0.858 to 2.12 Å. All learned coefficients retain their original values. A double-precision central-difference check on fully capped and transition-region O–O pairs reached maximum discrepancies of 8.13 × 10⁻⁹ eV/Å for force directions and 1.50 × 10⁻⁶ eV for cell strains. [Private CUDA patch](short_contacts.patch) · [O–O checkpoint preparation](prepare_oxygen.py)

### Reproduction

The package contains the four original checkpoints, the exact fresh teacher fixture, the ramp initial structure and species-order reference, the two finite-difference starting structures, raw logs and digests. The driver extracts trainer sources from revision `f184ee2` and builds a private executable in `.tmp_o/oxide-reproduction`. CUDA, cuBLAS, GNU patch, Git, Bash, Python with NumPy and the local GPU queue are required. The ramp and finite-difference commands use the bundled inputs. For full E/F/S evaluation, set `STO_DATA` to a directory containing `train.xyz`, `valid.xyz` and `teacher-test.xyz`. The workspace default is `.tmp_o/ws_hub/data/sto`. [SHA-256 manifest](oxide-sha256.json)

```bash
driver=plans/bond-student/diagnostics/oxide/reproduce.sh
bash "$driver" build
bash "$driver" fd s21n20-oo
bash "$driver" eval s21n20-oo
for seed in 1 2 3; do bash "$driver" ramp s21n20-oo "$seed"; done
```

A clean private build reproduced the archived FP32 E/F/S values at the printed precision on all five evaluation splits. Its full FP64 perturbation output and its saved FP32 evaluation checkpoint matched the original experiment byte for byte. [Rebuild check](runs/rebuild-verification.json)

Additional cases are `s21n20`, `s21n20-cation`, `s21n20-oo-cap-only`, `s21n20-oo-core-only`, `s22n36`, `s22n36-cation`, `s20n19` and `s20n20`. Both the modified inference operator and the O–O checkpoint are needed for the joint case. The optional `make-fresh` action regenerates the seed-75031 trajectories with MH-1, head `omat_pbe`. The original settings for CUDA architecture, GPU queue and teacher installation can be changed through `CUDA_ARCH`, `GPU_QUEUE`, `TEACHER_PYTHON`, `LOUPMD_MODELS` and `LOUP_LIB`.

The weight-only control `s21n20-proj2` uses the ordinary model operator. Run `bash "$driver" prepare-filter` with `PYTHON` set to a Python installation with NumPy, then evaluate or ramp that case. Its validation RMSE was 39.25 meV/Å and all six blocks failed. [Cold-geometry filter fit](recondition.py)

The historical s20n19 WS20 whole-MD measurements were 2.8124–2.8131 ns per atom-step on B200 and 6.0891–6.0901 on A100-80GB, each over 320,000 atoms and 300 steps. Those measurements belong to the archived melt checkpoint. The new cap runs measure reference-operator E/F/S and short-ramp stability. Production-engine throughput for the cap and long-time structural or transport observables remain unmeasured. [Historical timing records](runs/s20n19-historical-timing.json)
