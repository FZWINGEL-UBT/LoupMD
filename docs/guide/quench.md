# Quench of a finished run

`loupmd quench DIR` takes a finished MD run made with a temperature schedule (`--schedule` or `--profile`) and a
trajectory. It picks frames by the thermostat's target temperature, relaxes each picked frame to its minimum at the
frame's cell, and writes the minima, one row per frame and a summary into `DIR/quench/`. This is the workflow of
annealing: the frames sampled hot are quenched to the energy of the nearest local minimum.

```bash
loupmd md structure.cif --model omat0-medium --profile anneal --timestep 1 --initial-velocities 10
loupmd quench structure.loupmd
```

The relaxation of single structures is described in [relaxation](relax.md).

## Which frames are picked

The thermostat's target temperature at each saved frame sorts the frames into two ramps, heating and cooling.
On each ramp:

- the bins run from `--min-K` up to the highest target of the run, in steps of `--bin-K`;
- in each bin, `--per-bin` frames are picked, at the fractions (j + 1/2) / `--per-bin` of the bin's step range, each
  taken from the nearest saved frame.

The final frame of the run is always quenched as well. The frames are quenched in step order.

## Settings and where they come from

Each setting comes from the first of these that gives it:

1. the command line;
2. the quench table of the run's profile, when the run was made with `--profile` and the profile has one (the
   `anneal` profile has one: 500 K, 100 K, 2, 0.01 eV/A, `gpu-LBFGS`, 5000 steps);
3. the defaults in the table below, which are FastMACE's.

From Python, `quench_run` takes no profile: without a `settings` argument it uses the defaults only.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--min-K` | 500 K | the lowest target temperature picked from |
| `--bin-K` | 100 K | the width of a temperature bin |
| `--per-bin` | 2 | frames picked per bin and ramp |
| `--fmax` | 0.01 eV/A | relax until the largest force on a free atom is below this |
| `--optimizer` | `gpu-LBFGS` | the optimiser: `gpu-LBFGS`, `ase-LBFGS` and `LBFGS` run LoupMD's LBFGS (on the GPU, where the engine offers it); `gpu-FIRE` and `FIRE` run LoupMD's FIRE on the host |
| `--max-steps` | 5000 | at most this many optimiser steps per frame |
| `--name` | `quench` | the folder of the results, inside `DIR` |
| `--device` | 0 | the GPU index |

The model is loaded again from the run's `metadata.json`, and a run with a D3 term is quenched with the same term.
The frames are relaxed at fixed cell (the frame's cell).

## Output

Results go into `DIR/quench/` (or the folder of `--name`):

| File | Contents |
| --- | --- |
| `settings.json` | the six settings, written first |
| `captured.traj` | the picked MD frames |
| `quenched.traj` | their minima |
| `quench.csv` | one row per frame, written after every frame (columns below) |
| `quench.json` | the settings, the selection and the summary, written last |

The columns of `quench.csv`, in order:

| Column | Unit | Meaning |
| --- | --- | --- |
| `phase` | | `heating`, `cooling` or `final` |
| `bin` | | the temperature bin, for example `500-600 K`; `final` for the final frame |
| `frame` | | index of the frame in the trajectory |
| `step` | | MD step of the frame |
| `time_ps` | ps | time of the frame |
| `target_K` | K | the thermostat's target at the frame |
| `md_temperature_K` | K | the MD temperature at the frame |
| `md_potential_eV_atom` | eV/atom | the MD potential energy per atom |
| `singlepoint_eV_atom` | eV/atom | the energy per atom stored with the MD frame (its potential energy, as the trajectory holds it) |
| `quenched_eV_atom` | eV/atom | the energy per atom of the minimum |
| `converged` | | whether the relaxation converged |
| `optimizer_steps` | | optimiser steps taken |
| `seconds` | s | time of the relaxation |
| `fmax_eV_A` | eV/A | the largest force at the end of the relaxation |
| `volume_A3_atom` | A^3/atom | volume per atom of the frame's cell |

`quench.json` holds the settings, with `fixed_cell`, `cell` and `selection` added; `frames`, `frame_every` and
`trajectory_frames`; `quench_wall_s` and `quench_seconds_sum` (s); `not_converged`; the `heating` and `cooling`
blocks, each with `frames`, `min_eV_atom`, `max_eV_atom` and `mean_eV_atom` (`null` for a ramp with no frames); and
`final_quenched_eV_atom`.

## Running and continuing

The command prints the range and mean of the quenched energies on each ramp, the final energy and the number of
frames that did not converge. It exits with 1 when any frame did not converge.

An interrupted quench continues after its last row when it is run again with the same settings. With other settings
it is refused: choose another `--name`. A complete quench (one with `quench.json`) is returned as it is.

## Python

```python
import loupmd as lm
from loupmd.quench import quench_run

ff = lm.load("omat0-medium")
summary = quench_run("structure.loupmd", ff,
                      {"min_K": 500.0, "bin_K": 100.0, "per_bin": 2, "fmax": 0.01,
                       "optimizer": "gpu-LBFGS", "max_steps": 5000})
```

`quench_run(directory, force_field, settings=None, *, name="quench", log=print)` returns the summary (the content of
`quench.json`). `settings` is a dict with exactly the six keys of the table above, or `None` for the defaults. `name`
is the folder inside `directory`. `log` receives one line per frame.

## What is refused

| Request | Refused because |
| --- | --- |
| a directory without `metadata.json` | it is not a run of `lm.md` or `loupmd md` |
| a run without a schedule or without a trajectory | there are no frames to pick by target temperature; make the run with `--schedule` or `--profile` |
| a run that is not complete | the run stopped inside its schedule; finish it with `loupmd run --resume DIR` |
| a trajectory whose frame count does not match the schedule | the run's files do not agree |
| an existing quench with other settings | choose another `--name`, or use its own settings |
| an optimiser name that is not in the table | only the names in the table are offered |
| a non-positive `--bin-K`, `--fmax`, `--per-bin` or `--max-steps` | the settings must be positive |
</content>
