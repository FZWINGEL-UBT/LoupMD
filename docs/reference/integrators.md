# Integrators

This page is the reference for the integrator records of `lm.integrators` and what the engine does with each one.
Pass a record as `integrator=` to `lm.md` or `lm.Simulation`, or write it in a run file's `[integrator]` table. The
shortest example, a Nose-Hoover chain at 300 K:

```python
import loupmd as lm

nhc = lm.integrators.NoseHooverChain(timestep_fs=1.0, temperature_K=300, tdamp_fs=100)
result = lm.md("structure.cif", model="omat0-medium", integrator=nhc, steps=10_000)
```

Units: time in fs, temperature in K, friction in 1/fs, pressure in GPa, compressibility in 1/GPa. A thermostat's
temperature, friction or time constant has no default: the physics is not chosen silently.

How to run MD is in [Molecular dynamics](../guide/md.md); constant pressure in general is in [NPT](../guide/npt.md).

Since 0.0.7 the engine's integrators, thermostats and barostats follow LAMMPS's fixes: their equations, coefficients
and step order. The records of `lm.integrators` keep the names of FastMACE and the drop-in classes of ASE keep ASE's
names and arguments, but neither makes the physics ASE's. See [LAMMPS equivalents](#lammps-equivalents) and
[ASE drop-in classes](#ase-drop-in-classes).

## Overview

`lm.integrators` exports these records (`__all__`): `NVE`, `Langevin`, `BAOAB`, `CSVR`, `NoseHooverChain`,
`Berendsen`, `LangevinBAOAB` and `MTK`. The last two are experimental, and so are the barostat settings of `BAOAB`.

| Record | Ensemble | LAMMPS equivalent | Engine kind | Scheme (`IntegratorConfig.scheme`) | Conserved quantity |
|---|---|---|---|---|---|
| `NVE` | NVE | `fix nve` (velocity Verlet) | 0 | `nve` | E_kin + E_pot |
| `Langevin` | NVT | `fix nve` + `fix langevin` | 1 | `langevin` | none |
| `BAOAB` | NVT | `fix baoab` (Leimkuhler-Matthews splitting) | 8 | `baoab` | none |
| `CSVR` | NVT | `fix nve` + `fix temp/csvr` | 2 | `csvr` | E_kin + E_pot minus the energy the thermostat transferred |
| `NoseHooverChain` | NVT | `fix nvt` (2nd-order Trotter) | 3 | `nose_hoover` | E_kin + E_pot plus the chain's energy |
| `Berendsen` | NVT, not canonical | `fix nve` + `fix temp/berendsen` | 4 | `berendsen` | none |
| `Berendsen` with barostat fields | NPT, experimental | + `fix press/berendsen` | 5 | `berendsen` (npt) | none |
| `LangevinBAOAB` | NPT, experimental | `fix nve` + `fix langevin` + `fix press/langevin` | 6 | `baoab` (npt) | none |
| `BAOAB` with `pressure_GPa` | NPT, experimental | `fix baoab` + `fix press/langevin` | 9 | `baoab_press` | none |
| `MTK` | NPT, experimental, deterministic | `fix npt` (`iso`, or `tri` for `cell_mode="full"`) | 7 | `mtk` | E_pot + E_kin plus both chains' energies, the cell's kinetic energy and P V |

The engine kind is the `LOUP_*` value of `include/loupmd.h` that the record runs (kind 9 is `BAOAB` with a pressure;
kind 6 is `LangevinBAOAB`). The conserved quantity is listed where the record documents one.

`LangevinBAOAB` is named after FastMACE's record and ASE's class it was written for. Its physics is the Langevin
thermostat of `fix langevin` with the Gronbech-Jensen and Farago barostat of `fix press/langevin`; it does not use the
BAOAB splitting. For the BAOAB splitting use `BAOAB`, with or without a pressure.

## Choosing a record

| How | Record |
|---|---|
| `loupmd md --ensemble NVE` | `NVE(timestep_fs=--timestep)` |
| `loupmd md` (default `--ensemble NVT`) | `Langevin` at `--temperature` or `--schedule`, friction `--friction` |
| `loupmd md --thermostat csvr --tau FS` | `CSVR` with `tau_fs=FS`; `--friction` is refused with it |
| `loupmd md --ensemble NPT [--pressure GPA] [--cell-mode MODE]` | `LangevinBAOAB` at that pressure (default 0 GPa) and cell mode (default `hydrostatic`) |
| a run file's `[integrator]` table with `type = "..."` | any of `NVE`, `Langevin`, `BAOAB`, `CSVR`, `NoseHooverChain`, `Berendsen`, `LangevinBAOAB`, `MTK` |
| `lm.md(..., integrator=...)`, `lm.Simulation(..., integrator=...)` | the record given |
| `lm.md(..., ensemble="NPT")` without `integrator=` | `LangevinBAOAB` with `pressure_GPa=` and `cell_mode=` |

The record decides the ensemble. An `ensemble=` other than `"NVT"` that names another ensemble is an error, and a
`temperature_K=` that differs from the record's is an error. A `timestep_fs=` other than the default 0.5 must equal the
record's timestep; when a record is given, its timestep is the one used.

The default friction of `lm.md` and `loupmd md` is 0.02 per ASE time unit, which is 0.001965 per fs
(`default_friction_per_fs`). The default timestep is 0.5 fs.

In a run file the `[integrator]` table holds `type` and the record's fields (`to_data`, `from_data`). The run file's
`timestep_fs` and starting temperature fill the fields that the table leaves out. Unknown keys, and fields without a
default that are missing, are refused by name. `loupmd init md` writes a run file ([Command-line reference](cli.md)).

## Centre of mass and degrees of freedom

`fixcm` keeps the centre of mass at rest. It is `"auto"` in every record but `LangevinBAOAB` (where it is `False`):
`"auto"` is on without fixed atoms and off with them, since fixed atoms pin the frame already. `True` with fixed atoms
is refused.

With `fixcm` on:

- `Langevin` and `LangevinBAOAB` remove the mass-weighted mean of their noise every step;
- every other integrator removes the total momentum at the start of every run call; `BAOAB` also removes it during
  its steps;
- the temperature counts three degrees of freedom fewer. The degrees of freedom are 3 N - 3 with `fixcm` on and
  3 (N - fixed) with fixed atoms, which is also the count the thermostats of ASE and LAMMPS use for their chains.

Atoms under ASE's `FixAtoms` stay where they are and count no degrees of freedom. The three barostats (`Berendsen`
with barostat fields, `LangevinBAOAB`, `MTK`) and `BAOAB` with a pressure refuse fixed atoms.

## Where each record runs

| Record | Whole cell (fits the GPU) | Tiled, device loop (`capacity` tiled or wavefront) | Tiled, host loop |
|---|---|---|---|
| `NVE`, `Langevin`, `BAOAB` (NVT), `CSVR`, `NoseHooverChain`, `Berendsen` (NVT) | yes | yes | NVE and Langevin only |
| `LangevinBAOAB`, `MTK`, `Berendsen` with barostat fields | yes | yes | refused |
| `BAOAB` with `pressure_GPa` | yes | refused | refused |

The tiled device loop is used for a cell that does not fit the GPU whole ([Large cells](../guide/large-cells.md)). The
host loop runs when a dispersion term is present or when `LOUP_TILED_HOST_MD=1` is set. It integrates in numpy with
the velocity Verlet and Langevin equations of ASE 3.27; those are the only steps of LoupMD that follow ASE.

A long-range model (MACE-POLAR-1) runs in tiled mode with every record that is not a barostat; any barostat is
refused with it. Fixed atoms with any barostat are refused.

## NVE

Velocity Verlet at constant energy, the LAMMPS `fix nve` step. Example: `lm.integrators.NVE(timestep_fs=1.0)`.

| Field | Default | Unit | Meaning |
|---|---|---|---|
| `timestep_fs` | required | fs | timestep |
| `fixcm` | `"auto"` | | centre of mass at rest ([above](#centre-of-mass-and-degrees-of-freedom)) |

## Langevin

Langevin thermostat with velocity Verlet, the LAMMPS `fix nve` and `fix langevin` pair (Schneider and Stoll). Example:
`lm.integrators.Langevin(timestep_fs=0.5, temperature_K=300, friction_per_fs=0.002)`.

| Field | Default | Unit | Meaning |
|---|---|---|---|
| `timestep_fs` | 0.5 | fs | timestep |
| `temperature_K` | required | K | target temperature |
| `friction_per_fs` | required | 1/fs | friction, `1 / damp` of `fix langevin` |
| `fixcm` | `"auto"` | | centre of mass at rest; the noise's mass-weighted mean is removed every step |

## BAOAB

BAOAB Langevin dynamics (Leimkuhler and Matthews; LAMMPS `fix baoab`, package EXTRA-FIX). Each step is a half kick, a
half drift, the exact Ornstein-Uhlenbeck step of the velocities, a half drift and a half kick. Example:
`lm.integrators.BAOAB(timestep_fs=1.0, temperature_K=300, friction_per_fs=0.002)`. With `pressure_GPa` the record runs
the same thermostat with the Langevin barostat of `fix press/langevin` (engine kind 9):
`lm.integrators.BAOAB(timestep_fs=1.0, temperature_K=300, friction_per_fs=0.002, pressure_GPa=0.0)`.

| Field | Default | Unit | Meaning |
|---|---|---|---|
| `timestep_fs` | required | fs | timestep |
| `temperature_K` | required | K | target temperature |
| `friction_per_fs` | required | 1/fs | friction, `1 / damp` |
| `pressure_GPa` | None | GPa | barostat target; giving it turns the barostat on |
| `barostat_tau_fs` | None | fs | `Pdamp`; None is 20 / `friction_per_fs`. Needs `pressure_GPa` |
| `cell_mode` | `"hydrostatic"` with a pressure | | `"hydrostatic"` (the cell keeps its shape) or `"full"`. Needs `pressure_GPa` |
| `fixcm` | `"auto"` | | centre of mass at rest ([above](#centre-of-mass-and-degrees-of-freedom)); unlike `LangevinBAOAB`, kept at rest in both forms |

With a pressure, the barostat's piston mass is (N + 1) k T `Pdamp`^2 at the target temperature (300 K for a target of
0 K). The run refuses fixed atoms and the tiled device loop ([Refusals](#refusals)).

## CSVR

Canonical sampling through velocity rescaling (Bussi, Donadio and Parrinello; LAMMPS `fix temp/csvr`). The velocities
are rescaled at the start of every step, and the step is then velocity Verlet. Example:
`lm.integrators.CSVR(timestep_fs=1.0, temperature_K=300, tau_fs=100)`.

| Field | Default | Unit | Meaning |
|---|---|---|---|
| `timestep_fs` | required | fs | timestep |
| `temperature_K` | required | K | target temperature |
| `tau_fs` | required | fs | `Tdamp`, the thermostat's time constant |
| `fixcm` | `"auto"` | | centre of mass at rest ([above](#centre-of-mass-and-degrees-of-freedom)) |

CSVR rescales the velocities it finds, so a structure at rest is refused: draw velocities first
(`initial_velocities` in [Molecular dynamics](../guide/md.md#timestep-velocities-and-seed)).

## NoseHooverChain

Nose-Hoover chains, LAMMPS `fix nvt` with its second-order Trotter splitting. Example:
`lm.integrators.NoseHooverChain(timestep_fs=1.0, temperature_K=300, tdamp_fs=100)`.

| Field | Default | Unit | Meaning |
|---|---|---|---|
| `timestep_fs` | required | fs | timestep |
| `temperature_K` | required, above 0 | K | target temperature |
| `tdamp_fs` | required | fs | `Tdamp`, the chain's time constant |
| `tchain` | 3 | | thermostats in the chain, 1 to 16 |
| `tloop` | 1 | | sub-steps per half step, 1 to 100 |
| `fixcm` | `"auto"` | | centre of mass at rest ([above](#centre-of-mass-and-degrees-of-freedom)) |

The first chain mass is N_dof k T `tdamp`^2 and the others are k T `tdamp`^2, at the current target. The masses
therefore follow a schedule. A run that starts at 0 K needs a nonzero `temperature_K` for the record, and its targets
in a schedule.

## Berendsen

Berendsen's thermostat (LAMMPS `fix nve` with `fix temp/berendsen`), not canonical: use it for equilibration only.
With `pressure_GPa`, `taup_fs` and `compressibility_per_GPa` it is also Berendsen's barostat (`fix press/berendsen`,
experimental). Examples: `lm.integrators.Berendsen(timestep_fs=1.0, temperature_K=300, taut_fs=100)`, and with the
barostat `lm.integrators.Berendsen(timestep_fs=1.0, temperature_K=300, taut_fs=100, pressure_GPa=0.0, taup_fs=1000,
compressibility_per_GPa=0.006)`.

| Field | Default | Unit | Meaning |
|---|---|---|---|
| `timestep_fs` | required | fs | timestep |
| `temperature_K` | required | K | target temperature |
| `taut_fs` | required, at least `timestep_fs` | fs | `Tdamp`, the thermostat's time constant |
| `pressure_GPa` | None | GPa | barostat target; any barostat field turns the barostat on |
| `taup_fs` | None | fs | `Pdamp`, the barostat's time constant; required with a barostat |
| `compressibility_per_GPa` | None | 1/GPa | the material's compressibility, the inverse of `fix press/berendsen`'s `modulus`; required with a barostat |
| `mask` | None | | three entries of 0 or 1; the cell vectors the barostat scales |
| `fixcm` | `"auto"` | | centre of mass at rest ([above](#centre-of-mass-and-degrees-of-freedom)) |

Without `mask` the cell keeps its shape (iso). `mask=(1, 1, 0)` lets the first two cell vectors follow their own
stress and leaves the third alone, as ASE's `Inhomogeneous_NPTBerendsen` does; `mask=(0, 0, 0)` is refused. The
barostat makes one force call per step, so the first kick of a step uses the forces of the cell before its scaling.

## LangevinBAOAB

Langevin thermostat and Gronbech-Jensen and Farago Langevin barostat at constant pressure (LAMMPS `fix nve`,
`fix langevin` and `fix press/langevin`; experimental). This is the record that `ensemble="NPT"` and
`loupmd md --ensemble NPT` use. Example:
`lm.integrators.LangevinBAOAB(timestep_fs=1.0, temperature_K=300, friction_per_fs=0.002, pressure_GPa=0.0)`.

| Field | Default | Unit | Meaning |
|---|---|---|---|
| `timestep_fs` | required | fs | timestep |
| `temperature_K` | required | K | target temperature |
| `friction_per_fs` | required | 1/fs | friction of the thermostat, `1 / damp` |
| `pressure_GPa` | 0.0 | GPa | target pressure |
| `cell_mode` | `"hydrostatic"` | | `"hydrostatic"` (iso: the cell keeps its shape) or `"full"` (tri: all six components) |
| `barostat_tau_fs` | None | fs | `Pdamp`; None is 20 / `friction_per_fs` |
| `fixcm` | False | | a bool; `True` takes the noise's mass-weighted mean out in every step, as for `Langevin` |

The piston's mass is (N + 1) k T `Pdamp`^2 at the target temperature (300 K for a target of 0 K). The fields below
exist for FastMACE's record and are accepted only at their defaults; any other value is refused by name
(`PlanRefused`): `external_stress_GPa` (None), `barostat_mass_factor` (1.0), `disable_cell_langevin` (False),
`max_volume_ratio` (20.0) and `max_cell_length_A` (1000.0). The run stops with `CellDivergedError`
([Errors](errors.md)) when the volume leaves a twentieth to twenty times its first volume.

## MTK

Martyna-Tobias-Klein NPT with Nose-Hoover chains on the atoms and on the cell (LAMMPS `fix npt`, after Shinoda, Shiga
and Mikami; experimental and deterministic). `cell_mode="hydrostatic"` is `iso`, `"full"` is `tri`. Example:
`lm.integrators.MTK(timestep_fs=1.0, temperature_K=300, pressure_GPa=0.0, tdamp_fs=100, pdamp_fs=1000)`.

| Field | Default | Unit | Meaning |
|---|---|---|---|
| `timestep_fs` | required | fs | timestep |
| `temperature_K` | required | K | target temperature |
| `pressure_GPa` | required | GPa | target pressure |
| `tdamp_fs` | required | fs | `tdamp`, the time constant of the atoms' chain |
| `pdamp_fs` | required | fs | `pdamp`, the time constant of the cell |
| `tchain` | 3 | | links of the atoms' chain, 1 to 8 |
| `pchain` | 3 | | links of the cell's chain, 1 to 8 |
| `tloop` | 1 | | sub-steps of the atoms' chain per half step, 1 to 100 |
| `ploop` | 1 | | sub-steps of the cell's chain per half step, 1 to 100 |
| `cell_mode` | `"hydrostatic"` | | `"hydrostatic"` or `"full"` |
| `fixcm` | `"auto"` | | centre of mass at rest ([above](#centre-of-mass-and-degrees-of-freedom)) |

The atoms' chain masses follow the current target of a schedule. The cell's mass and the cell chain's masses are made
for `temperature_K` and stay.

## Refusals

The records check their values when they are made and the run checks the rest. The refusals of this page:

| What | Refused by | Why |
|---|---|---|
| `fixcm=True` with fixed atoms | `PlanRefused` | fixed atoms pin the frame already |
| any barostat with fixed atoms (`Berendsen`, `LangevinBAOAB`, `MTK`, `BAOAB` with a pressure) | `PlanRefused` | the cell's scaling would move the fixed atoms |
| `BAOAB` with `pressure_GPa` in tiled mode | `PlanRefused` | the tiled loop has no such integrator |
| a barostat in the tiled host loop (dispersion term or `LOUP_TILED_HOST_MD=1`), or an integrator other than NVE and Langevin there | `PlanRefused` | the host loop keeps the cell fixed |
| a barostat with a long-range model (MACE-POLAR-1) | `PlanRefused` | the variable cell is not built for it |
| `mask=(0, 0, 0)` | `InputError` | it frees no axis: a run at fixed cell is an NVT record |
| a `LangevinBAOAB` FastMACE field not at its default | `PlanRefused` | not in this version |
| `BAOAB`'s barostat fields without `pressure_GPa` | `InputError` | the fields belong to the barostat |
| CSVR on a structure at rest | `InputError` | it rescales the velocities it finds |
| a missing temperature, friction or time constant | `TypeError` from a Python record (a required keyword); `InputError` from a run file's `[integrator]` table, naming the field | none has a default |
| a volume outside 1/20 .. 20 times the start (barostats) | `CellDivergedError` | the cell has left the range the integrator allows |
| an ASE constraint other than `FixAtoms` | `PlanRefused` | LoupMD holds atoms in place and nothing else |

## The engine's record: `IntegratorConfig`

`to_config(seed=..., fixed_atoms=...)` turns a record into an `IntegratorConfig`, which is what the engine runs. The
run's `metadata.json` and `simulation.json` store it under `integrator` ([Output](output.md)). Its fields: `ensemble`
(`nve`, `nvt`, `npt`), `scheme`, `timestep_fs`, `temperature_K`, `friction_per_fs`, `tau_fs`, `tchain`, `tloop`,
`mass_temperature_K`, `pressure_GPa`, `taup_fs`, `compressibility_per_GPa`, `mask`, `cell_mode`, `pchain`, `ploop`,
`seed` and `fixcm`.

Schemes by ensemble; the first is the default of the ensemble:

| `ensemble` | `scheme` | Record |
|---|---|---|
| `nve` | `nve` | `NVE` |
| `nvt` | `langevin` | `Langevin` |
| `nvt` | `baoab` | `BAOAB` |
| `nvt` | `csvr` | `CSVR` |
| `nvt` | `nose_hoover` | `NoseHooverChain` |
| `nvt` | `berendsen` | `Berendsen` |
| `npt` | `baoab` | `LangevinBAOAB` |
| `npt` | `baoab_press` | `BAOAB` with `pressure_GPa` |
| `npt` | `mtk` | `MTK` |
| `npt` | `berendsen` | `Berendsen` with barostat fields |

The record fields map onto the configuration's names as follows:

| Record field | `IntegratorConfig` field |
|---|---|
| `CSVR.tau_fs`, `NoseHooverChain.tdamp_fs`, `Berendsen.taut_fs`, `MTK.tdamp_fs` | `tau_fs` |
| `Berendsen.taup_fs`, `LangevinBAOAB.barostat_tau_fs`, `BAOAB.barostat_tau_fs`, `MTK.pdamp_fs` | `taup_fs` |

`mass_temperature_K` is the temperature the Nose-Hoover and MTK masses are made for; it defaults to `temperature_K`.
The thermostat's noise seed comes from the simulation (`seed=`), not from the record.

## LAMMPS equivalents

`run_style loupmd` lets the engine integrate between LAMMPS's output steps in place of the input's fixes. It takes
`fix nve`, `fix nve` with `fix langevin`, `fix nve` with `fix temp/csvr`, `fix nve` with `fix temp/berendsen` (and
`fix press/berendsen`), `fix nvt`, `fix npt ... iso`, and `fix setforce 0 0 0` and `fix momentum ... linear 1 1 1` on
`all`. It refuses `fix baoab`, `fix press/langevin` and any other fix that acts during the steps, by name; for those
use the pair style alone, with which LAMMPS integrates itself. The full table is in [LAMMPS](../guide/lammps.md).

## ASE drop-in classes

`loupmd.ase.md` (also importable from `loupmd.ase`) has classes with ASE's names, arguments and units. They run the
records above on LoupMD's engine: the same ensembles, not ASE's trajectories step for step.

| ASE class | Record |
|---|---|
| `VelocityVerlet` | `NVE` |
| `Langevin` | `Langevin` |
| `Bussi` | `CSVR` |
| `NoseHooverChainNVT` | `NoseHooverChain` |
| `NVTBerendsen`, `NPTBerendsen`, `Inhomogeneous_NPTBerendsen` | `Berendsen` |
| `LangevinBAOAB` | `LangevinBAOAB` |
| `IsotropicMTKNPT`, `MTKNPT` | `MTK` |

See [ASE](../guide/ase.md).
