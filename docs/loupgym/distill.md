# Auto-distillation

`loupgym distill` (and `loupgym.auto_distill(...)`) automatically builds, trains, selects, exports, and verifies a compact **`FastLR-SK`** (`arch=ilmlip`) student potential tailored to your chemical system.

All three data sources (`--structure`, `--md-data`, `--dft-data`) are optional — provide any combination and LoupGYM adapts the pipeline automatically:

```bash
# Structure-only: runs teacher MD across temperatures, labels frames, trains & gates the best student
loupgym distill --teacher omat0-medium --structure cell.cif --speed fast50 --output ./student_out

# Existing MD trajectories + DFT frames (teacher labels MD frames, aligns energy offset to DFT)
loupgym distill --teacher mh1 --head matpes_r2scan --md-data md.extxyz --dft-data dft.extxyz --output ./student_out

# Direct DFT-only training (no teacher needed)
loupgym distill --dft-data dft_train.extxyz --speed balanced --output ./student_out
```

## Pipeline stages

1. **System analysis (`loupgym.distill.analyze`):** Inspects the input structures to classify the system (`ionic_crystal`, `molecular_liquid`, `isolated_molecule`, etc.), detects covalent molecular units and hydrogen bonds, measures neighbor densities, and proposes a tailored candidate pool of `FastLR-SK` student architectures.
2. **Dataset preparation (`loupgym.data`):**
   - If `--structure` is given without enough frames, runs short multi-temperature teacher MD trajectories (plus mild volume strains for periodic crystals) using `loupmd` on GPU to generate diverse training, validation, and held-out test frames.
   - Normalizes energy, forces, and 3×3 stress (auto-detecting `REF_energy`/`energy`, `REF_forces`/`forces`, `SinglePointCalculator`, or custom `--energy-key` / `--forces-key` / `--stress-key`).
   - When both `--teacher` and `--dft-data` are provided, fits per-species E0 alignment between teacher labels and DFT references so both datasets train coherently.
   - Attaches `mol_id` arrays automatically for molecular liquids so net-force and torque losses can be applied.
3. **Candidate tournament (`loupgym.distill.cuda_trainer`):** Trains candidate `FastLR-SK` students in pure CUDA (`build/libloup_lrsk_full_train_v3.so`), benchmarks each candidate's actual inference speed in `libloupmd.so`, and picks the most accurate student that meets the target speed budget.
4. **Optional active learning (`--active-learning-rounds`):** Runs short MD with the winning student, selects high-error/novel frames, relabels them with the teacher, and refines the student.
5. **Export & verification:** Exports the winning student to `student.loup` (`arch=ilmlip`) via `loupmd.export.ilmlip.export_ilmlip_checkpoint`, runs the 3× float32-vs-float64 accuracy gate against `libloupmd.so`, and writes `report.json`.

## Speed presets & budgets

| Preset (`--speed`) | Target MD step cost | Typical architecture |
| :--- | :--- | :--- |
| `fast50` *(default)* | `<= 0.05 µs/atom` (`~0.25 ms` on 5,000 atoms) | Compact 2-layer `FastLR-SK` (`c=(4,4,0)` or `c=(2,2,0)`, `nb=(8,4)`/`(8,8)`) |
| `balanced` | `<= 0.10 µs/atom` | Wider radial/angular basis and higher cutoff |
| `accurate` | `<= 0.25 µs/atom` | Largest candidate basis for maximum fidelity |

| Budget (`--budget`) | Scope |
| :--- | :--- |
| `quick` | Fast screening & shorter training epochs (smoke runs / prototyping) |
| `standard` *(default)* | Full candidate tournament + full training schedule |
| `thorough` | Extended epochs + larger candidate sweep + active learning refinement |

## Verified Phase 2 distilled student benchmarks (RTX 5060 Ti, `sm_120`)

| System | `FastLR-SK` Architecture | Atoms (`N`) | NVE (`µs/at`) | Langevin (`µs/at`) | 3× Gate (`E / F / S`) | Accuracy (`float64`) |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **SrTiO₃** | `c=(4,4,0)` `t=[16,16,12,8]` `nb=(8,4)` `r=4.6` | 5,000 | `0.0462` | `0.0490` | PASS (`0.02× / 0.17× / 0.06×`) | **960/960 phonons**; test F = `7.28 meV/Å` |
| **Molten Salt** | `c=(4,4,0)` `t=[24,16,8,4]` `nb=(8,4)` `r=6.2` | 3,888 | `0.0451` | `0.0474` | PASS (`0.00× / 0.12× / 0.05×`) | test F = `8.22–8.40 meV/Å` |
| **`n3tbu_v1`** | `c=(4,4,0)` `t=[16,16,8,4]` `nb=(8,4)` `r=(4.2,4.8)` | 4,320 | `0.0464` | `0.0493` | PASS (`0.01× / 0.17× / 0.30×`) | test F = `20.81 meV/Å` |
| **Water** | `c=(2,2,0)` `t=[16,16,16]` `nb=(8,8)` `r=(4.2,5.8)` | 5,184 | `0.0464` | `0.0497` | PASS (`0.11× / 0.31× / 0.59×`) | target F = `19.78 meV/Å` (COM `18.1`, torque `12.8`) |

### The water student was replaced

The water student in the table above has deep wells below its training data's closest pairs: for two rigid waters it
gives -59 eV at an O–H distance of 1.25 Å, where the teacher (MACE-OFF24-medium) gives +0.8 eV. About one 2 ps
Langevin block in ten blew up at 5,184 atoms (300 K, 0.5 fs), and at 1.31M atoms the cell collapsed within 60 steps.
The engine matched the PyTorch float64 student there, so this was a model defect, not an engine one.

Its replacement, `water_zG`, has the same architecture and was trained on labels that include close-contact frames
(weight 0.03, 1,200 epochs), with ZBL radii of 1.1 Å (H–H), 0.8 Å (O–H) and 2.0 Å (O–O) and a ZBL switch of 2 eV.
On the validation frames its force RMSE is 23.0 meV/Å, against 21.0 for the student above, and its largest force
error is lower (0.150 against 0.207 eV/Å). It ran 100 of 100 Langevin blocks of 2 ps at 5,184 atoms and 8,000 steps
at 1.31M atoms (4,000 NVE, then 4,000 Langevin) without a blow-up. One dip remains: -2.0 eV for two oxygens 1.6 Å
apart, behind a barrier of +1.9 eV at 1.8 Å; no run brought two oxygens closer than 2.35 Å.

!!! note "Not in `loupgym distill` yet"
    The close-contact frames and the per-pair ZBL radii came from a training script outside `loupgym`.
    `loupgym distill` sets the ZBL radii to 0.65 times the sum of the two covalent radii and the switch to 10 eV,
    and does not add contact frames. A student it writes for a liquid should be screened for short-range wells
    (rigid-molecule pair scans and a few ps of Langevin MD) before production use.

## Students on the A100 (A100-SXM4-40GB, `sm_80`)

The 0.0.4 library tunes the students' kernels and launch settings for compute capability 8.0. The same four
benchmark students (water: the student in the table above, so the numbers compare with earlier screens), NVE at the
real time step, after the MD loop's graph-reuse fix. "One call" is a single 500-step call, rebuilds and graph
captures included; "sustained" is the median of 1 s blocks after it:

| System | Atoms (`N`) | µs per atom-step, one call | sustained |
| :--- | ---: | ---: | ---: |
| **SrTiO₃** | 5,000 | `0.0367` | `0.0366` |
| **Molten Salt** | 3,888 | `0.0416` | `0.0411` |
| **`n3tbu_v1`** | 4,320 | `0.0449` | `0.0415` |
| **Water** | 5,184 | `0.0405` | `0.0401` |

At these sizes every per-step kernel runs at 0.24 to 1.93 waves on the A100's 108 multiprocessors, so a step is a
chain of latencies more than of throughput. From about 320,000 atoms on the time per atom is flat, at 0.024 to 0.027
µs per atom-step (NVE at a time step of 1e-4 fs, so without neighbour rebuilds; measured with an earlier build of
the library). The largest whole systems on the 40 GB card: water
1.53M atoms (stable student), SrTiO₃ 2.37M, salt 2.74M, `n3tbu_v1` 2.56M; water needs about 27 KB per atom, the
others 14 to 18 KB.

## Students on the H200 (`sm_90`)

The compute capability 9.0 code is compiled from the same changes. In 0.0.4 the A100's launch settings and
neighbour-list kernels apply on compute capability 8.0 only. On an H200 they are faster too, and the next release
makes them the default on compute capability 9.0 (with programmatic dependent launch).

With 0.0.4 on an H100 or H200, set these variables to get the same:

```bash
export LOUP_LRSK_MLP4=1 LOUP_LRSK_HEADS_PER_SM=8,5.33 LOUP_H2ROW_BM=64 LOUP_NVE_BLK=64 LOUP_ILMLIP_PRE_SW16=0
export LOUP_NB_GROUPS=1 LOUP_NL_LANES=32 LOUP_NL_ONEPASS=1 LOUP_PDL=1
```

Timings come from the 0.0.4 wheel on an NVIDIA H200 141 GB (Modal), with the same students and benchmark: NVE at the
real time step, sustained, nanoseconds per atom-step.

| System | Atoms (`N`) | 0.0.4 defaults | With the variables | Against the A100's sustained |
| :--- | ---: | ---: | ---: | ---: |
| **SrTiO₃** | 5,000 | 26.3 | 22.0 | 0.60× |
| **Molten Salt** | 3,888 | 41.7 | 26.0 | 0.63× |
| **`n3tbu_v1`** | 4,320 | 34.5 | 26.5 | 0.64× |
| **Water** | 5,184 | 32.9 | 23.9 | 0.59× |

These bench-size cells fill less than one wave of the H200's 132 multiprocessors. Larger cells use it better: at
about 320,000 atoms (no rebuilds, a time step of 1e-4 fs) the step is 12.9 (SrTiO₃), 12.3 (salt), 13.7
(`n3tbu_v1`) and 13.8 (water) nanoseconds per atom-step with the variables, against 14.4 to 15.8 without them. The
accuracy gate and the MD parity check pass with them. The H100 has not been timed.

## Built-in fast dispersion (Options B, C, and D)

Standard engine D3 (`dispersion="d3bj"`) costs ~8.4 ms on 5,000 atoms (~35× a `fast50` student step). Distilled `arch=ilmlip` bundles support three built-in GPU D3(BJ) options (`--dispersion`) that run on a dedicated side stream, use a `C¹` force-shifted cutoff (exact zero energy and force at `r_cut`), and automatically refuse accidental double-counting if `dispersion="d3bj"` is passed on top:

| Option | CLI flag | Method | 5,000-at SrTiO₃ (`ms/eval`) | GPU Parity vs `float64` (`dE / dF / dS`) | Best for |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **B (fixed C6 + tail)** | `--dispersion d3bj` | Force-shifted fixed-C6 D3(BJ) over student neighbour list + live-volume `K/V` tail | `1.104` (`+0.130 ms` vs `0.974` base) | `6.5e-9 / 8.8e-9 / 6.1e-11` | Bulk periodic crystals, salts, liquids (**65× faster** than exact D3) |
| **C (CN-dependent C6 + tail)** | `--dispersion d3bj-cn` | 3-pass coordination-dependent C6 + exact CN chain-rule forces/virial + `K/V` tail | `1.385` (`+0.411 ms`) | `9.2e-9 / 8.9e-9 / 1.6e-10` | Molecules / liquids needing exact local CN-dependent dispersion |
| **D (explicit far pairs)** | `--dispersion d3bj-far --dispersion-rcut 10.0` | On-device spatial cell-bin walk out to `r_disp` (9–12 Å) + optional tail beyond `r_disp` | `3.862` (`r_disp = 9 Å`) | `5.2e-9 / 2.1e-8 / 9.3e-10` | Slabs, interfaces, adsorbates, and fibres/clusters in vacuum (`use_tail=False`) |

Set `LOUP_ILMLIP_DISP=0` at runtime to toggle built-in dispersion off (zero overhead when off). On `n3tbu_v1` (ωB97M-D3BJ, 120-epoch matched A/B retrain), subtracting built-in D3(BJ) during training reduced held-out test force RMSE from `62.17 meV/Å` (baseline) to `57.23 meV/Å` (Option B), `58.65 meV/Å` (Option C, best energy `0.554 meV/at`), and `58.53 meV/Å` (Option D 10 Å).

## Using the distilled student in LoupMD

```python
import loupmd as lm

res = lm.md("cell.cif", model="./student_out/student.loup", temperature_K=300, steps=100_000, output="md_student")
print(res.summary)
```
