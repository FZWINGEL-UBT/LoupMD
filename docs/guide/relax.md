# Relaxation

Relaxation moves the atoms of one structure downhill to a force minimum, and can relax the cell too. `loupmd relax`
and `lm.optimize.relax` do this with ports of ASE 3.27's `LBFGS` and `FIRE` (same steps, same defaults) and, for the
cell, ASE's `FrechetCellFilter`. Relaxing the frames of a finished MD run is a separate command, described in
[quench](quench.md).

```bash
loupmd relax structure.cif --model omat0-medium --fmax 0.01
```

`lm.md` and `loupmd md` never relax. A profile's `relax_fmax` (the `anneal` profile has 0.01 eV/A) is part of the
profile definition and has no effect on a run. To relax before MD, use `Simulation.relax` (below).

## Command line: `loupmd relax`

It relaxes the positions at fixed cell until the largest force on an atom is below `--fmax`, or until `--steps`
optimiser steps were taken. It writes the relaxed structure with its energy and forces as extended XYZ and prints
the result, the number of force calls and the times. It exits with 1 when the relaxation did not converge.

| Option | Default | Meaning |
| --- | --- | --- |
| `structure` | (required) | the structure file, any format ASE reads |
| `--model` | (required) | a label (see `loupmd models`), a checkpoint path or a URL |
| `--head` | none | the head of a multi-head model |
| `--checkpoint` | | the file of a label, when it is not in `LOUPMD_MODELS` |
| `--sha256` | | the stated hash of a file that is not in the label table |
| `--trusted` | off | load a file outside the label table without a hash |
| `--download` | off | download a label's checkpoint if it is missing |
| `--charge` | none | total charge in e (MACE-OMOL-0, MACE-POLAR-1) |
| `--spin-multiplicity` | | 2S + 1, for models with a spin embedding |
| `--device` | 0 | GPU index |
| `--optimizer` | `lbfgs` | `lbfgs` or `fire` |
| `--fmax` | 0.05 eV/A | converged when the largest force on a free atom is below this |
| `--steps` | 100,000,000 | at most this many optimiser steps |
| `--maxstep` | 0.2 A | the longest step of an atom |
| `--repeat A B C` | 1 1 1 | relax a supercell of the structure |
| `--dispersion` | none | a dispersion preset (`loupmd dispersion list`), the D3 term in every force call |
| `--d3-functional` | the model's | with `--dispersion`: the functional whose D3 parameters to use |
| `--output` | `<structure stem>.relaxed.extxyz` | the file written, in the current directory by default |

The command relaxes at fixed cell only. The cell is relaxed from Python.

## Python: `lm.optimize.relax`

```python
import loupmd as lm
from ase.io import read

ff = lm.load("omat0-medium")
result = lm.optimize.relax(ff, read("structure.cif"), lm.optimize.LBFGS(), fmax=0.01)
print(result)                  # converged after ... steps: largest force ... eV/A, energy ... eV
relaxed = result.atoms         # with energy and forces on a single-point calculator
```

`relax(force_field, atoms, optimizer=None, *, fmax=0.05, steps=100_000_000, skin=0.5, dispersion=None,
callback=None)`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `force_field` | (required) | what `lm.load` returns |
| `atoms` | (required) | the structure; it is not changed |
| `optimizer` | `LBFGS()` | an `lm.optimize` record, below; its `cell_filter` relaxes the cell |
| `fmax` | 0.05 eV/A | the convergence criterion |
| `steps` | 100,000,000 | at most this many optimiser steps |
| `skin` | 0.5 A | the neighbour-list skin of the engine that makes the force calls. It changes speed only, since the engine checks its list in every step. Unlike `lm.md`, there is no `skin="auto"` here |
| `dispersion` | none | a preset name or an `lm.Dispersion`, as `lm.calc` takes it ([dispersion](dispersion.md)). Without it the relaxation has no D3 term, whatever another calculator on the same force field uses |
| `callback` | none | `callback(step, positions, energy, max_force)`, called after every force call |

It returns a `RelaxResult` with these fields: `atoms` (the relaxed structure, with energy and forces on a
single-point calculator, and the stress when the cell was relaxed), `steps` (optimiser steps taken), `converged`,
`max_force` (eV/A), `energy` (eV), `force_calls` (steps + 1; for LBFGS at fixed cell on the engine, the engine's force passes), `force_s` (time in the force calls, s) and
`optimizer_s` (time in the optimiser, s).

### Optimisers

| Record | Fields and defaults (ASE's) |
| --- | --- |
| `LBFGS` | `maxstep_A=0.2` (at most 1.0, as ASE), `memory=100`, `damping=1.0`, `alpha=70.0`, `cell_filter=None` |
| `FIRE` | `dt=0.1`, `maxstep_A=0.2`, `dtmax=1.0`, `Nmin=5`, `finc=1.1`, `fdec=0.5`, `astart=0.1`, `fa=0.99`, `a=0.1`, `cell_filter=None` |

`dt` and `dtmax` of `FIRE` are in ASE time units. They are step-size parameters, not physical times.

**Where the steps run.** `LBFGS` at fixed cell runs inside the engine on the GPU, with its history on the device, so
a step costs little more than its force call. `FIRE`, and every relaxation with a cell filter, takes its steps on the
host around the engine's force call. The results are the same ASE steps either way.

## Convergence

The relaxation stops when the largest force on a free atom is below `fmax`, or after `steps` optimiser steps;
`converged` says which. A structure already below `fmax` takes no step. With a cell filter the three cell rows count
for `fmax` too, as in ASE. A non-finite energy or force stops the relaxation with `NonFiniteError`.

## Fixed atoms

Atoms under ASE's `FixAtoms` do not move, and their forces do not count for `fmax`. The cell cannot be relaxed while
atoms are fixed.

## Relaxing the cell

`cell_filter=lm.optimize.FrechetCell(...)` relaxes the positions and the cell together, as ASE's
`FrechetCellFilter`:

```python
cell = lm.optimize.FrechetCell(scalar_pressure_GPa=0.0)
result = lm.optimize.relax(ff, atoms, lm.optimize.LBFGS(cell_filter=cell), fmax=0.01)
```

| Field | Default | Meaning |
| --- | --- | --- |
| `scalar_pressure_GPa` | 0.0 | external pressure in GPa (ASE's `scalar_pressure`); the enthalpy E + p V is minimised |
| `hydrostatic_strain` | False | as ASE |
| `constant_volume` | False | as ASE |
| `mask` | none | six Voigt flags, or a 3 x 3 of flags, as ASE |
| `exp_cell_factor` | none (the number of atoms) | as ASE |

The result's atoms carry the stress as well.

## ASE drop-ins

`loupmd.ase.optimize.LBFGS` and `FIRE` take an ASE `Atoms`, or one wrapped in ASE's `FrechetCellFilter` (ASE's other
filters are refused). They run these optimisers with ASE's arguments ([ASE](ase.md)).

## Relaxing before MD

`Simulation.relax(optimizer=None, *, fmax=0.05, steps=100_000_000)` relaxes the starting structure at fixed cell with
the run's dispersion term, before the first step. It returns the `RelaxResult`. The run then starts from the relaxed
positions with the structure's velocities. The call is refused once the run has started, and so is an optimiser with
a cell filter: relax the cell with `lm.optimize.relax` first and make the `Simulation` from `result.atoms`.

```python
sim = lm.Simulation(atoms, ff, integrator=lm.integrators.Langevin(temperature_K=300, friction_per_fs=0.002),
                    output=lm.Output("run/"))
print(sim.relax(fmax=0.01))
sim.run(10_000)
```

The integrators are described in [integrators](../reference/integrators.md) and the run in [molecular dynamics](md.md).

## Large cells

Relaxation has no tiled mode. `lm.optimize.relax` and `loupmd relax` take no capacity option and make their force
calls on the whole-system engine of the force field, so a cell larger than the GPU does not fit them.
`Simulation.relax` refuses a run made with capacity mode `tiled` or `wavefront` (`PlanRefused`). For cells larger
than the GPU, see [large cells](large-cells.md).

## What is refused

| Request | Refused because |
| --- | --- |
| `LBFGS(use_line_search=True)` (ASE drop-ins) | not offered; use `LBFGS` without it, or `FIRE` |
| `FIRE(downhill_check=True)` | not in this version; leave it at `False` |
| `LBFGS(maxstep_A=...)` above 1.0 | ASE's limit on the longest step |
| a constraint other than `FixAtoms` | LoupMD holds atoms in place and nothing else |
| every atom fixed | nothing would move |
| `restart=` on the ASE drop-ins | the optimiser's history is not written to a file |
| a cell filter with fixed atoms | the cell cannot be relaxed while atoms are fixed |
| a cell filter with a long-range model (MACE-POLAR-1) | its long-range part has no stress the filter can use |
| a cell filter in `Simulation.relax` | the simulation's cell is fixed when it is made |
| a non-finite energy or force during the relaxation | `NonFiniteError` |
| a D3 term on an engine without one (tiled) | the term is not available there |
</content>
