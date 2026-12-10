# Auto-distillation

`loupgym distill` (or `loupgym.auto_distill(...)`) builds a compact `FastLR-SK` student (`arch=ilmlip`) for one system. It analyses the data, trains candidate students on the GPU, keeps the most accurate candidate that meets the speed target, optionally runs one round of student MD against the teacher, and exports `student.loup`, which `loupmd` loads directly. The bundle is gated against `libloupmd.so` and checked for MD parity.

```bash
# Teacher MD from a starting structure, labels and training of the student
loupgym distill --teacher omat0-medium --structure cell.cif --output ./student_out

# Existing MD trajectories and DFT frames (the teacher relabels the MD frames)
loupgym distill --teacher mh1 --head matpes_r2scan --md-data md.extxyz --dft-data dft.extxyz --output ./student_out

# Labelled DFT frames only, no teacher
loupgym distill --dft-data dft_train.extxyz --speed balanced80 --output ./student_out
```

Every option is listed in the [CLI reference](reference.md#loupgym-distill).

## Inputs

At least `--teacher`, or labelled `--dft-data` or `--md-data`, is required. With `--teacher`, at least one of `--structure`, `--md-data` and `--dft-data` is required.

| Input | What happens |
| :--- | :--- |
| `--teacher MODEL` | The teacher labels its own MD frames and any unlabelled `--md-data`. Loaded as in `loupgym finetune`: `--head` for multi-head models, `--checkpoint` for an explicit file, `--sha256` or `--trusted` for a checkpoint outside the label table. |
| `--structure FILE` | Starting structures for teacher MD (`--n-md-frames` frames from the budget's temperatures). Needs `--teacher`. |
| `--md-data FILE` | MD frames. With `--teacher` they are relabelled by the teacher. Without it they must carry labels. |
| `--dft-data FILE` | DFT frames. Split 15 % validation and 15 % test; the test frames are never used for training. With `--teacher`, the teacher's energies are aligned to the DFT energies by a per-species offset. |
| `--dft-weight W` | Loss weight of the DFT frames against the teacher frames (default 3.0). |
| `--no-teacher-aug` | With `--teacher` and only DFT frames, teacher MD is not sampled from them. By default it is: MD from up to three DFT frames gives as many frames as there are DFT frames, at least 24 and at most 60. |

## Options

### Output and speed

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `-o`, `--output PATH` | `./distill_out` | Output directory, or a `.loup` path for the bundle. |
| `--speed {fast50,balanced80,accurate100,max}` | `fast50` | Target MD cost of the student (table below). |
| `--max-speed US_PER_ATOM` | none | An explicit target in microseconds per atom-step; overrides `--speed`. |
| `--budget {quick,standard,thorough}` | `standard` | Sampling, screening and training budget (table below). |
| `--epochs N` | budget | Final training epochs. Overrides the budget. |
| `--n-md-frames N` | budget | Teacher MD frames. Overrides the budget. |

Speed targets (`analyze.py` `SPEED_PRESET_US`):

| `--speed` | Target (us per atom-step) | Meaning |
| :--- | ---: | :--- |
| `fast50` (default) | 0.050 | Compact students (about 0.25 ms on 5,000 atoms). |
| `balanced80` | 0.080 | Wider basis; candidates above this cost are admitted. |
| `accurate100` | 0.100 | Larger basis and cutoff. |
| `max` | no limit | The most accurate candidate of the list. |

Budget presets (`distill/auto.py`, `BUDGET_PRESETS`):

| Setting | `quick` | `standard` (default) | `thorough` |
| :--- | :--- | :--- | :--- |
| Teacher MD frames (`--n-md-frames`) | 48 | 96 | 160 |
| Teacher MD temperatures (K) | 300, 500 | 250, 450, 700 | 200, 400, 650, 900 |
| Candidates screened | 2 | 3 | 4 |
| Epochs per screened candidate | 30 | 45 | 60 |
| Final training epochs (`--epochs`) | 100 | 200 | 320 |
| Student-MD active-learning rounds | 0 | 1 | 1 |
| Batch size | 4 | 4 | 4 |

The temperatures are set in Python (`auto_distill(temps_k=...)`); the command line uses the budget's list. The active-learning round runs only when a teacher is given: a short MD with the winning student, and when its force error against the teacher exceeds max(20 meV/A, 1.35 x the validation error) the student is polished for max(40, a quarter of the final epochs) epochs.

### Device, seed and data keys

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--device N` | `0` | CUDA GPU index for the candidate training and the MD checks. |
| `--seed N` | `42` | Random seed. |
| `--quiet` | off | Suppress progress output. |
| `--energy-key`, `--forces-key`, `--stress-key` | auto | Custom ASE `info` (energy, stress) or `arrays` (forces) keys for the input frames. |

### Dispersion (built-in D3(BJ) of the student)

The student can carry a built-in D3(BJ) term with a force-shifted cutoff, so the engine does not need the separate standard D3 evaluation. Use one or the other, not both.

| `--dispersion` | Method | Best for |
| :--- | :--- | :--- |
| `off` (default) | none | |
| `d3bj` | Option B: fixed-C6 D3(BJ) over the student's neighbour list, plus a live-volume tail | Bulk periodic crystals, salts and liquids. |
| `d3bj-cn` | Option C: coordination-number dependent C6, with exact chain-rule forces and virial, plus the tail | Molecules and liquids where local CN-dependent dispersion matters. |
| `d3bj-far` | Option D: explicit pairs out to `--dispersion-rcut` on a spatial cell-bin walk | Slabs, interfaces, adsorbates and clusters in vacuum. |

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--dispersion-functional NAME` | `pbe` | Parameters of D3(BJ): `pbe`, `r2scan`, `wb97m`, `b3lyp`, `pbe0`. |
| `--dispersion-rcut FLOAT` | `10.0` | Pair cutoff in A for `d3bj-far`. |

`LOUP_ILMLIP_DISP=0` at run time switches the built-in term off. Benchmarks of the three options are in the [distillation records](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/loupgym-distill-records.md).

### Short range: close-contact frames and ZBL

Students can be made stable at short range by training on teacher-labelled close-contact frames and by a ZBL repulsion below the data. The defaults keep the earlier behaviour: no contact frames, ZBL radii of 0.65 times the sum of the two covalent radii, and the switch at 10 eV.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--contact-frames N` | `0` | Close-contact frames added to the training set. Needs `--teacher`. A fifth as many (at least four) are made from the test frames for the report. |
| `--contact-weight W` | `0.03` | Loss weight of each contact frame (teacher frames 1, DFT frames `--dft-weight`). Must be positive. |
| `--contact-sites N` | `3` | Contacts per contact frame (at least 1). |
| `--contact-range KIND=LO:HI` | from the data | Distance range (A) of one contact kind, for example `inter:O-O=1.8:2.4`. Repeatable. |
| `--zbl-switch EV` | `10.0` | Per-atom ZBL energy (eV, positive) at which the learned energy is switched off. |
| `--zbl-radii SPEC` | `covalent` | ZBL radius per element pair: `covalent` (0.65 times the sum of the covalent radii), `data` (0.85 times the closest pair in the data, never below `covalent`), or `A-B=R,...` in A, for example `H-H=1.1,O-H=0.8,O-O=2.0`. |

Contact kinds (`--contact-range` takes these names):

- `inter:A-B`: an A...B contact between two molecules, or between two atoms when there are no molecules. The molecule holding B is turned rigidly about B by up to 60 degrees and moved to the target distance.
- `bond:A-B`: a compressed A-B bond; the terminal atom moves along the bond.
- `angle:A-B`: two atoms bonded to a common centre (the H-O-H of water) brought closer by closing the angle, with the bond lengths unchanged.

The range of a kind ends at 1.02 times the closest such pair in the training frames, and starts at 0.45 times that for intermolecular pairs with hydrogen, 0.76 for other intermolecular pairs, 0.82 for bonds and 0.78 for angles. A frame is rejected when the teacher places it more than 0.5 eV below its base frame, or gives a force above 80 eV/A. Contact frames are left out of the E0 fit and of the force and molecular loss scales, so they do not rescale the model.

For a molecular liquid:

```bash
loupgym distill --teacher off24-medium --md-data water.extxyz --contact-frames 240 --zbl-switch 2 \
    --zbl-radii data --epochs 1200 --output ./water_student
```

## Restrictions

- `--contact-frames` needs `--teacher`.
- `--contact-weight` must be positive; `--contact-sites` at least 1; `--zbl-switch` positive.
- The teacher must come from the label table, or be given with `--sha256` or `--trusted`, as for `loupgym finetune`.
- Without a teacher, every MD or DFT frame must carry labels.
- `--speed` takes only the four values above; `--max-speed` replaces it.

## Outputs

| File | Contents |
| :--- | :--- |
| `student.loup` | The student bundle (`arch=ilmlip`); `-o` with a `.loup` path names it instead. |
| `student.pt` | The PyTorch student checkpoint. |
| `report.json` | The selection, the errors of the three splits, the speed, the gate and MD-parity results, and a `short_range` section when contact frames were made. |
| `contact_frames.extxyz`, `contact_test.extxyz` | The contact frames, when `--contact-frames` is used. |
| `_scratch/` | Working files of the run. |

The exit status is 0 when the accuracy gate and the MD parity check both pass, and 1 otherwise.

## How a run proceeds

1. Load the teacher (when given).
2. Prepare the data: teacher MD, relabelling, DFT splits, E0 alignment.
3. Analyse the system and propose candidate students for the speed target.
4. Screen the candidates in pure CUDA and train the winner for the budget's epochs.
5. Optional active-learning round (with a teacher, `standard` and `thorough` budgets).
6. Export `student.loup`, then run the 3x float32-against-float64 gate and the MD parity check with `libloupmd.so`.

System classes reported by the analysis (`distill/analyze.py`), which select the candidate pool:

| Class | Rule |
| :--- | :--- |
| `isolated_molecule` | Not periodic. |
| `molecular_liquid` | Periodic, with molecular units joined by hydrogen bonds, and no metal. |
| `ionic_crystal` | Periodic, with a metal and an anion of O, F, S, Cl, Br or I, and no molecular units. |
| `covalent_solid` | Periodic, without molecular units, and not ionic. |
| `mixed_condensed` | Anything else. |

Metals are the elements outside H, He, B, C, N, O, F, Ne, Si, P, S, Cl, Ar, Se, Br, Kr, I and Xe (the non-metal set in `distill/analyze.py`).

## Using the student in LoupMD

```python
import loupmd as lm

res = lm.md("cell.cif", model="./student_out/student.loup", temperature_K=300, steps=100_000, output="md_student")
print(res.summary)
```

Speeds and accuracies of the benchmark systems, and the records of the A100 and H200 timings, are in the [distillation records](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/loupgym-distill-records.md). The engine variables that tune the students' kernels (`LOUP_LRSK_*`, `LOUP_PDL`, `LOUP_NL_*`) are listed in the [environment reference](../reference/environment.md). Since release 0.0.5 the settings for compute capability 8.0 and 9.0 are the defaults; the variables only override them.
