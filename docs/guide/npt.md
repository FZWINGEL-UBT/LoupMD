# Constant pressure (NPT)

Use this page to run MD at a constant pressure. The cell changes with the atoms: the stress is computed in every step
and the barostat scales the cell. Every barostat is experimental in this release, and the run's report says so.

```python
import loupmd as lm

result = lm.md("structure.cif", model="omat0-medium", ensemble="NPT", temperature_K=300, pressure_GPa=1.0,
               steps=20_000, timestep_fs=1.0)
```

```bash
loupmd md structure.cif --model omat0-medium --ensemble NPT --temperature 300 --pressure 1.0 --steps 20000 --timestep 1
```

## Choosing a barostat

`ensemble="NPT"` (or `--ensemble NPT`) selects the default record, LangevinBAOAB. The other records are chosen with
`integrator=` in Python or an `[integrator]` table in a run file. The equations are those of the LAMMPS fixes named
below; the field tables are in [the integrator reference](../reference/integrators.md).

| Record | Atoms | Cell | LAMMPS equivalent | Use |
| --- | --- | --- | --- | --- |
| `LangevinBAOAB` (default) | Langevin thermostat | Langevin piston | `fix nve` + `fix langevin` + `fix press/langevin` (Gronbech-Jensen and Farago 2014) | production-style constant pressure, canonical |
| `BAOAB` with `pressure_GPa` | BAOAB Langevin | Langevin piston | `fix baoab` + `fix press/langevin` | BAOAB splitting of the atoms with the same barostat |
| `MTK` | Nose-Hoover chains | Nose-Hoover chains | `fix npt` `iso` (hydrostatic) or `tri` (full) | deterministic, canonical |
| `Berendsen` with `pressure_GPa` | Berendsen thermostat | Berendsen barostat | `fix temp/berendsen` + `fix press/berendsen` | equilibration only, not canonical |

The `LangevinBAOAB` name is historical: its atom step is the Langevin integrator of `fix langevin`, not the BAOAB
splitting. The record that runs BAOAB splitting with a pressure is `BAOAB` with `pressure_GPa`. The ASE drop-ins in
[ASE](ase.md) take ASE's names and arguments and run these same equations.

## Options

| Option | Records | Default | Meaning |
| --- | --- | --- | --- |
| `pressure_GPa` / `--pressure` | all | 0 in `lm.md` and `loupmd md` and for `LangevinBAOAB`; required for `MTK`; `BAOAB` and `Berendsen` have no barostat without it | target pressure, GPa |
| `cell_mode` / `--cell-mode` | LangevinBAOAB, BAOAB, MTK | `hydrostatic` | `hydrostatic`: the cell keeps its shape and only its size changes; `full` (LAMMPS `tri`): the six components of the triangular cell move |
| `friction_per_fs` / `--friction PER_FS` | LangevinBAOAB, BAOAB | 0.001965 per fs in `lm.md` and `loupmd md`; required in the records | the thermostat's friction |
| `barostat_tau_fs` | LangevinBAOAB, BAOAB | 20 / friction | the barostat's time constant (LAMMPS `Pdamp`); about 10 ps at the default friction |
| `tdamp_fs`, `pdamp_fs` | MTK | none | thermostat and barostat time constants, fs |
| `taut_fs`, `taup_fs`, `compressibility_per_GPa`, `mask` | Berendsen | none | time constants, the material's compressibility (1/GPa), and the cell vectors the barostat scales |

`pressure_GPa` and `cell_mode` belong to NPT: with another ensemble they are an error. `--thermostat csvr` is an NVT
thermostat and conflicts with `--ensemble NPT`.

## Running

- **Command line:** `loupmd md` with `--ensemble NPT`, `--pressure`, `--cell-mode`, and `--friction` for the friction.
  The command line builds the default record only; the other records need a run file or Python.
- **`lm.md`:** `lm.md(..., ensemble="NPT", pressure_GPa=...)` as above, or `lm.md(..., integrator=record)` with a
  record from `lm.integrators`:

```python
mtk = lm.integrators.MTK(timestep_fs=1.0, temperature_K=300, pressure_GPa=0.0, tdamp_fs=100, pdamp_fs=1000,
                         cell_mode="full")
result = lm.md("structure.cif", model="omat0-medium", integrator=mtk, steps=20_000)

ber = lm.integrators.Berendsen(timestep_fs=1.0, temperature_K=300, taut_fs=100, pressure_GPa=0.0, taup_fs=1000,
                               compressibility_per_GPa=0.006)
```

- **Run file:** `ensemble = "NPT"`, `pressure_GPa` and `cell_mode` select LangevinBAOAB. An `[integrator]` table with
  `type` set to `"LangevinBAOAB"`, `"BAOAB"`, `"MTK"` or `"Berendsen"` selects another record:

```toml
structure = "structure.cif"
model = "omat0-medium"
timestep_fs = 1.0
temperature_K = 300.0
steps = 20000

[integrator]
type = "MTK"
pressure_GPa = 0.0
tdamp_fs = 100.0
pdamp_fs = 1000.0
```

A profile with `ensemble = "NPT"` and `pressure_GPa` (default 0 GPa) runs at that constant pressure: `--profile`
then means LangevinBAOAB at the profile's pressure, `--pressure` overrides it, and an `[integrator]` table's barostat
runs at the profile's pressure unless the table names one. A profile at constant pressure refuses any other
`ensemble` and an integrator without a barostat. Temperature schedules work with every barostat; pressure schedules
are refused.

## Thermo and trajectory output

A variable-cell run adds two columns to the thermo rows after the usual ones:

| Column | Meaning |
| --- | --- |
| `volume_A3_atom` | cell volume per atom, A^3 |
| `pressure_GPa` | minus a third of the stress trace, plus the ideal-gas part 2 E_kin / (3 V), GPa |

Every trajectory frame carries its cell, and `Simulation.atoms` returns the current cell. The restart holds the cell,
so a resumed run goes on from it ([restarts](restart.md)).

## Volume limits

The engine stops a run whose volume leaves V0 / 20 to 20 V0, with V0 the starting volume (kept across restarts). The
run raises `CellDivergedError` and names the steps. Usually the structure has left its condensed phase or the barostat
has diverged: raise the pressure or lower the temperature.

## Dispersion

`dispersion=` adds the D3 term's stress to the model's, so the barostat sees it ([dispersion](dispersion.md)). The
plain sum, the three-body term and the split sum all run under the barostat in whole-cell mode.
`long_range="auto"` chooses its method once, at setup, on the starting cell; a change of cell does not repeat that
check. `Simulation.recheck_dispersion()` repeats it on the current cell.

## Restrictions

These are refused by name when the run starts:

| Case | Why |
| --- | --- |
| Fixed atoms (`FixAtoms`) with any barostat | the cell's scaling would move them |
| MACE-POLAR-1 (a long-range model) with any barostat | its k-space terms are set up for one cell in this release |
| `BAOAB` with `pressure_GPa` in tiled mode | not implemented for tiled runs |
| A tiled run with a dispersion term, with any barostat | that run integrates on the host, which runs no barostat |
| Pressure schedules, or a profile with another ensemble | a profile at constant pressure is one pressure |
| Berendsen `mask=(0, 0, 0)` | that is a run at fixed cell; use no barostat |
| `LangevinBAOAB` FastMACE fields (`external_stress_GPa`, `barostat_mass_factor`, `disable_cell_langevin`, `max_volume_ratio`, `max_cell_length_A`) other than at their defaults | not in this release |

Tiled execution runs the other barostats on the GPU, as the whole cell does ([large cells](large-cells.md)). The full
list of refusals is in [what is not in LoupMD](not-in-loupmd.md).

## Relaxing the cell

To bring a structure near its equilibrium cell before MD, relax positions and cell together with
`lm.optimize.FrechetCell` ([relaxation](relax.md)). It is refused with fixed atoms and for long-range models, as the
barostats are.
