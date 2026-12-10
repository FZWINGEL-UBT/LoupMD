# ASE

LoupMD has three ASE front ends: drop-in MD classes, drop-in optimisers and a calculator. A script written for
`ase.md` or `ase.optimize` runs after its import line changes and `model=` names the model. The drop-in classes
keep ASE's names, arguments and units, and the engine runs the whole loop. The calculator fits any ASE workflow,
but it makes one force call per ASE step.

```python
# ASE
from ase.md.langevin import Langevin
dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=300, friction=0.01 / units.fs)

# LoupMD: the import line and model= change
from loupmd.ase import Langevin
dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=300, friction=0.01 / units.fs, model="omat0-medium")
dyn.run(1000)
```

## Drop-in MD classes

Every class takes ASE's arguments in ASE's units, and these keywords besides:

| Keyword | Default | Meaning |
| --- | --- | --- |
| `model` | none (required) | A label, a checkpoint path or an `lm.load` result. `head=` and the load options as for `lm.calc` |
| `seed` | none | The seed of the thermostat's noise, drawn on the GPU |
| `output` | none | A directory or an `lm.Output` for LoupMD's own output ([output](../reference/output.md)), written without stopping the run |
| `check` | `"skip"` | The accuracy gate before the first step (see [models](models.md)) |

| Drop-in (`loupmd.ase`) | ASE class | Record in `lm.integrators` | LAMMPS equivalent | ASE arguments |
| --- | --- | --- | --- | --- |
| `VelocityVerlet` | `ase.md.verlet.VelocityVerlet` | `NVE` | `fix nve` | `timestep` |
| `Langevin` | `ase.md.langevin.Langevin` | `Langevin` | `fix nve` + `fix langevin` | `timestep`, `temperature_K` (or `temperature` in eV), `friction`, `fixcm=True` |
| `Bussi` | `ase.md.bussi.Bussi` | `CSVR` | `fix nve` + `fix temp/csvr` | `timestep`, `temperature_K`, `taut` |
| `NoseHooverChainNVT` | `ase.md.nose_hoover_chain.NoseHooverChainNVT` | `NoseHooverChain` | `fix nvt` | `timestep`, `temperature_K`, `tdamp`, `tchain=3`, `tloop=1` |
| `NVTBerendsen` | `ase.md.nvtberendsen.NVTBerendsen` | `Berendsen` (no barostat) | `fix nve` + `fix temp/berendsen` | `timestep`, `temperature_K` (or `temperature` in eV), `taut`, `fixcm=True` |
| `NPTBerendsen` | `ase.md.nptberendsen.NPTBerendsen` | `Berendsen` with a barostat | the above + `fix press/berendsen` | `temperature_K`, `pressure_au`, `compressibility_au`, `taut` (500 fs), `taup` (1000 fs), `fixcm=True` |
| `Inhomogeneous_NPTBerendsen` | `ase.md.nptberendsen.Inhomogeneous_NPTBerendsen` | `Berendsen` with `mask` | as `NPTBerendsen` | as `NPTBerendsen`, with `mask=(1, 1, 1)` |
| `LangevinBAOAB` | `ase.md.langevinbaoab.LangevinBAOAB` | `LangevinBAOAB` | `fix nve` + `fix langevin` + `fix press/langevin` | `temperature_K`, `externalstress` (a scalar), `hydrostatic=False`, `T_tau`, `P_tau` |
| `IsotropicMTKNPT` | `ase.md.nose_hoover_chain.IsotropicMTKNPT` | `MTK`, `cell_mode="hydrostatic"` | `fix npt ... iso` | `temperature_K`, `pressure_au`, `tdamp`, `pdamp`, `tchain`, `pchain`, `tloop`, `ploop` |
| `MTKNPT` | `ase.md.nose_hoover_chain.MTKNPT` | `MTK`, `cell_mode="full"` | `fix npt ... tri` | as `IsotropicMTKNPT` |

The `NPTBerendsen`, `Inhomogeneous_NPTBerendsen`, `LangevinBAOAB`, `IsotropicMTKNPT` and `MTKNPT` drop-ins are
experimental. The record
`LangevinBAOAB` keeps ASE's name; it is not the BAOAB splitting, which is `lm.integrators.BAOAB`. The integrator
equations, coefficients and degrees of freedom are in [integrators](../reference/integrators.md).

Refused arguments (`rng=`, `comm=`, `master=`, `restart=`, ASE's deprecated `pressure=` and `compressibility=`, and
others) and the refusals of each class are listed in [what LoupMD leaves out](not-in-loupmd.md).

### How the drop-ins differ from ASE

- **Trajectories follow LAMMPS's equations, not ASE's.** Since 0.0.7 the engine's integrators, thermostats and
  barostats use LAMMPS's equations, coefficients and step order. The ensemble is the same, but a run does not
  reproduce ASE's trajectory step for step.
- **Centre of mass.** With `fixcm=True` (ASE's default for `Langevin`, `NVTBerendsen` and `NPTBerendsen`) the
  total momentum is removed at the start of every `run` call, except for the Langevin records, which remove the
  mass-weighted mean of the noise at every step. ASE's projection of the noise differs from it for unequal masses.
  `VelocityVerlet`, `Bussi` and `NoseHooverChainNVT` pass `fixcm=False`, so they remove no centre-of-mass motion.
- **Degrees of freedom.** The temperature counts `3 N - 3` degrees of freedom with `fixcm` on, and `3 (N - fixed)`
  with `fixcm` off. The thermostats that count them (CSVR, the Nose-Hoover chain and the Berendsen thermostat) use
  the same count.
- **One force call per step with a barostat.** `NPTBerendsen` and `Inhomogeneous_NPTBerendsen` make one force call
  per step, so the first kick of a step uses the forces of the cell before the barostat scaled it.
- **Atoms with fixed positions.** Atoms under ASE's `FixAtoms` stay in place. Any barostat with fixed atoms is
  refused; see [NPT](npt.md).

### Run control and observers

`trajectory`, `logfile`, `loginterval` and `append_trajectory` mean what they mean in ASE: an ASE trajectory file
and ASE's `MDLogger` lines. `attach(function, interval)` calls a function at step 0 and every `interval` steps.

`run(steps)` hands the engine the steps between two observer calls in one piece; the piece is the greatest common
divisor of the observers' intervals. Before every observer call and at the end of `run`, `atoms` holds the current
positions, momenta and a calculator with the energy and forces. Each observer stops the engine, so a long run with
`loginterval=1` is slow. LoupMD's own `output=` is written without stopping the run.

`dyn.summary` is the run report so far, `dyn.simulation` the underlying `lm.Simulation`, and `dyn.close()` (or a
`with` block) closes the trajectory, the log and the output. The MD guide is [MD](md.md).

## Optimisers

`loupmd.ase` also has `LBFGS` and `FIRE` with ASE's arguments:

```python
from loupmd.ase import LBFGS

opt = LBFGS(atoms, trajectory="relax.traj", model="omat0-medium")
converged = opt.run(fmax=0.05)
```

They run `lm.optimize`, which ports ASE 3.27's LBFGS and FIRE and takes the same steps. LBFGS at fixed cell runs
on the GPU inside the engine, so a step costs little more than its force call. FIRE, and any relaxation with a cell
filter, takes its steps on the host around the engine's force call.

- `logfile` is standard output by default (`None` for none); `trajectory` writes an ASE trajectory.
- The cell is relaxed by wrapping the atoms in ASE's `FrechetCellFilter(atoms, scalar_pressure=...)`, or by passing
  `cell_filter=lm.optimize.FrechetCell(...)`. ASE's other filters are refused by name.
- A cell relaxation is refused with fixed atoms and for MACE-POLAR-1.
- `dispersion=` adds the D3 term, as `lm.calc(dispersion=)` does; without it the relaxation has none.

`restart=`, `use_line_search=True`, FIRE's `maxmove` (use `maxstep`), `FIRE`'s `downhill_check=True` and
`position_reset_callback` are not offered; see [what LoupMD leaves out](not-in-loupmd.md). ASE's other optimisers
(`BFGS`, `MDMin`, ...) work with `atoms.calc = lm.calc(...)`, with one calculator call per step. Relaxation details
and the `lm.optimize` records are in [relaxation](relax.md).

## The calculator

```python
import loupmd as lm
from ase.io import read

atoms = read("structure.cif")
atoms.calc = lm.calc("omat0-medium")
energy = atoms.get_potential_energy()      # eV
forces = atoms.get_forces()                # eV/A
stress = atoms.get_stress()                # Voigt order, eV/A^3
```

`lm.calc(model, ...)` takes what `lm.load` takes: a label, a checkpoint path or a URL, with `head`, `checkpoint`,
`sha256`, `trusted`, `download`, `charge`, `spin_multiplicity` and `device` (default GPU 0). See [models](models.md).
It also takes:

| Keyword | Default | Meaning |
| --- | --- | --- |
| `skin` | `0.5` A | The neighbour-list skin |
| `dispersion` | none | A D3 preset such as `"d3bj"`, or an `lm.Dispersion` ([dispersion](dispersion.md)) |

The calculator is `loupmd.ase.LoupCalculator`. Its properties are `energy`, `free_energy` (the same number),
`forces`, `stress` and `energies`:

- The stress is computed only when ASE asks for it.
- `atoms.get_potential_energies()` gives each atom's energy (its MACE node energy plus its E0; they sum to the
  energy). It costs one more energy-only pass. It needs a short-range model, so MACE-POLAR-1 has none.
- The cell must be periodic in all three directions. A molecule or a slab goes into a box with vacuum and
  `pbc=True`; any other cell is refused before the export.

The model file is found and checked when the calculator is made. The bundle and the engine are made at the first
calculation, for the structure's elements. The engine is kept while the atomic numbers stay. A change of their order
or count sets the system again on the same engine. An element outside the loaded bundle gets a new bundle and engine.

### One model, several calculators

`lm.calc` also takes a `ForceField` from `lm.load`. All calculators made from one `ForceField` share its engine, so
the model is exported and loaded once. Each calculator sets its own dispersion term on the engine before it runs.

```python
ff = lm.load("omat0-medium")
plain = lm.calc(ff)
with_d3 = lm.calc(ff, dispersion="d3bj")
```

The load options (`head`, `checkpoint`, `sha256`, `trusted`, `download`, `charge`, `spin_multiplicity`, `device`)
are refused with a `ForceField`: they belong to `lm.load`.

With `dispersion=`, `long_range="auto"` runs the plain sum, because the calculator has no setup structure to choose
on. Pass `long_range="split"` in an `lm.Dispersion` for the split sum.

### What the calculator is for

ASE calls a calculator once per step and moves the atoms itself, so each call copies positions to the GPU and
forces back. Use it for relaxations with ASE's tools, phonons, NEB and comparisons with other codes. For MD use
`lm.md`, `lm.Simulation` ([MD](md.md)) or the drop-in classes above, where the engine owns the loop.

## Fine-tuned bundles

`loupmd.ase.ref_calculator.LoupRefCalculator` is a float64 CPU ASE calculator for a `.loup` bundle, used to score
fine-tuned bundles. See [fine-tuning](../loupgym/finetune.md).
