# Restarts and resuming a run

A run with an output directory writes restart points. `Simulation.resume` and `loupmd run --resume` continue the run
from its last restart, in the same directory:

```python
import loupmd as lm

sim = lm.Simulation.resume("run/")
sim.run(10_000)
sim.save_restart()
sim.close()
```

```bash
loupmd run --resume run/                  # the rest of the run's steps or schedule
loupmd run --resume run/ --steps 5000     # 5,000 more steps
```

There is no `loupmd md --resume`: the `md` command starts a new run, and a new run refuses a directory that already
holds output. Resume with `loupmd run --resume DIR`, where `DIR` is the run's output directory (the one that holds
`restart.npz`, `simulation.json` and the output chunks).

## Resuming

`loupmd run --resume DIR` without `--steps` runs the rest of the schedule, or the rest of the steps the run was
started with. A run with nothing left is refused and asks for `--steps N`. The resume then writes a restart, updates
`metadata.json` (with the warning "resumed at step N") and prints the report.

`Simulation.resume(directory)` reads `simulation.json` and `restart.npz`, loads the model again (a label through the
label table, a file by its path with the recorded SHA-256) and checks everything before it changes anything. Options:

| Argument | Default | Meaning |
| --- | --- | --- |
| `force_field=` | none | a loaded model to use instead of loading the recorded one |
| `restart=` | `restart.npz` in the directory | another restart file |

The returned `Simulation` is at the restart's step and runs on with `run`, as a new one does.

## When a restart is written

| Event | Setting |
| --- | --- |
| every `restart_every` steps | `--restart-every N`, `lm.Output(restart_every=...)`; default 10,000 |
| end of every `lm.md` and `loupmd md` call | always, when the run has an output directory |
| `Simulation.save_restart()` | any time; without output give a path: `sim.save_restart("restart.npz")` |

`--restart-every 0` (`restart_every=None`) writes no restart points during the run. `close()` writes no restart. A run
stopped by a non-finite energy, a diverged cell or a killed process resumes from the last restart point before the
stop.

Restarts are chunk boundaries: the rows and frames up to a restart point are closed and fsynced, and the next
`thermo.<n>.csv` and `trajectory.<n>.traj` are opened ([output](../reference/output.md)).

## What a resume reproduces

- **The state:** positions, velocities and the cell come back from the state block. The integrator's own state comes
  back too: the Nose-Hoover chain, CSVR's transferred energy, and the barostat's state of LangevinBAOAB, BAOAB with a
  pressure, and MTK (the piston's momentum and forces, or the chains and cell momentum). The state block round-trips
  bitwise.
- **The noise:** the seed is the run's, and the thermostat's random stream goes on where it stopped. Monte Carlo
  attempts draw from a stream fixed by the seed and the step, so a resumed run that is given the same `mc=` moves
  again makes the same attempts. The moves themselves are not stored: `loupmd run --resume` continues without them
  ([Monte Carlo](monte-carlo.md)).
- **The schedule:** its position and target; the thermostat stays at the last target of a finished schedule.
- **The output:** rows and frames go on at the same cadences. Chunks written after the restart point by the stopped
  run are deleted, and the run continues in the next chunk, so the joined thermo file and trajectory have no gap and
  no duplicate.
- **The plan:** the execution mode recorded (whole cell or tiles). A tiled restart cannot be read by the whole-cell
  engine, nor the reverse ([large cells](large-cells.md)).
- **The barostat's volume reference:** a variable-cell restart holds V0, so the volume limits keep their reference
  ([constant pressure](npt.md)).

On the test engine (`tests/cpu`) a run stopped and resumed writes the same rows and frames as one run straight
through. On the GPU, float32 sums can differ in their last bits from one run to the next, so a resumed run follows
the uninterrupted one closely rather than bit for bit.

A resume does not run the accuracy gate again. It keeps the skin recorded in `simulation.json`. A dispersion term
with `long_range="auto"` repeats its setup check, so it may choose another method when two are close in time.

## Files

- `restart.npz`: the format (`loupmd.restart/1`), the step, the engine's state block, the seed, the model's SHA-256,
  the atomic numbers, masses, periodicity, cell, positions, velocities, potential energy, the fixed atoms, the
  schedule's position, the thermostat's target, the Monte Carlo counters, where the output chunks end, and for a
  variable-cell run the reference volume V0.
- `simulation.json`: how to make the run again: the format (`loupmd.simulation/1`), the model (label or path, head,
  charge, spin multiplicity, SHA-256), the integrator record, the output cadences, the seed, the skin, the elements of
  the bundle, the execution mode (whole, tiled or wavefront) and the dispersion record.

Both are written to a temporary file, fsynced and renamed, so a crash leaves the previous version in place.

## Versions

`Simulation.resume` checks the two format strings, the model's SHA-256 and the state block's size, atom count and
species; the state block has its own version (1 for a whole-cell run; 2 for a tiled run, which still reads version 1). The release that wrote a restart is recorded in `simulation.json`
but is not compared on resume. A restart written by a release before 0.0.7 holds a step counter with the older
counting (see [the changelog](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/CHANGELOG.md)), and resume reads
it as it is.

## What must match

`RestartMismatch` is raised when one of the following holds. Except for the state block's own check, nothing in the
directory has been changed by then:

- `restart.npz` or `simulation.json` is missing, or either has a format this version does not read;
- the model cannot be loaded again (pass `force_field=`), or its SHA-256 is not the one the restart was written with;
- the state block does not fit the restart's own record (another number of atoms, for example); this is found last,
  after the output chunks written after the restart point were removed;
- an output chunk up to the restart point is missing, or the chunks hold another number of rows or frames than the
  restart recorded (they were changed after it was written);
- the chunks written after the restart cannot be deleted (a read-only directory or file).

A new run, as opposed to a resume, refuses a directory that already holds output chunks. The directory may be moved:
a resume writes into the directory it was given.

Other limits: a variable-cell run that leaves its volume limits stops with `CellDivergedError`
([constant pressure](npt.md)), and the last restart point is kept. The [errors reference](../reference/errors.md)
lists every error with its message.
