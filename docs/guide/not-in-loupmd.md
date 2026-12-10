# What LoupMD leaves out

This is the complete list of what LoupMD refuses or does not offer. Each refusal raises `PlanRefused` or
`InputError` (unknown keyword arguments and `restart=` on the MD drop-ins raise `TypeError`), and the message
names what to use instead. The first three rows are left out on purpose; the others
are not built in this version.

## Numerics

| What | What LoupMD does | Use instead |
| --- | --- | --- |
| `precision="float64"` (float64 forces) | `lm.load(..., precision="float64")` is refused | float32, the default. Every supported model passes the 3x float32-vs-float64 gate (`loupmd validate --model LABEL`) except MACE-POLAR-1-S on `NaNbO3_c0`, which is left out of the gate because MACE's own float32 evaluation diverges from float64 there. For float64 reference values, run MACE itself with `default_dtype="float64"`. |
| `allow_reference=True`, `fallback=` (the MACE calculator as a fallback) | refused by `lm.md` | Run the model with `mace.calculators.MACECalculator` and ASE's MD drivers. A model LoupMD cannot run is refused with the reason (`loupmd models` lists what it runs). |
| `Workload(reproducible=True)` (bitwise-reproducible runs) | refused | `reproducible=False`. The seed fixes the thermostat's noise, and `Simulation.resume` continues a run from its saved state. Float32 atomic sums on the GPU differ in their last bits from run to run. |

## Execution

| What | What LoupMD does | Use instead |
| --- | --- | --- |
| FastMACE's execution switches `mode=`, `runner=`, `engine=`, `neighbours=`, `calibrate=` | refused by `lm.md` | Nothing: LoupMD has one execution path. |
| Tiled execution with a D3 dispersion term in `lm.calc` | refused | A smaller cell, or a calculator without dispersion. |
| A long-range model (MACE-POLAR-1) in LAMMPS's domain decomposition | refused | Run it in the whole-cell or tiled engine. |

## Dispersion

| What | What LoupMD does | Use instead |
| --- | --- | --- |
| `long_range="mesh"` and `long_range="tail"` | refused: only the plain sum (`"none"`) and the split sum (`"split"`) are built | `"none"`, `"split"` or `"auto"` ([dispersion](dispersion.md)). |

## Monte Carlo

| What | What LoupMD does | Use instead |
| --- | --- | --- |
| `Swap(velocities="rescale")` or `"redraw"` | refused | `velocities="exchange"` (the default). |
| `Transmute(velocities="redraw")` or `"redraw_all"` | refused | `velocities="rescale"` (the default): the kinetic energy is kept. |
| `Displace(adaptive=True)` | refused | A fixed displacement step ([Monte Carlo](monte-carlo.md)). |
| `min_mc_temperature_K=` | refused | Run the Monte Carlo moves with `mc=` over the whole run, or split the schedule into runs with and without moves. |

## Integrators and MD

| What | What LoupMD does | Use instead |
| --- | --- | --- |
| A CSVR thermostat on a structure at rest | refused: CSVR rescales the velocities it finds, so the structure would stay at rest | Add `initial_velocities = "maxwell_boltzmann"` (or a temperature in K) to the run file, or draw the velocities first. |
| `fixcm=True` with fixed atoms | refused | `fixcm="auto"`, which is off with fixed atoms. |
| Any barostat with fixed atoms (Berendsen NPT, `LangevinBAOAB`, `MTK`) | refused: the cell's scaling would move them | Free the atoms, or use a thermostat alone. |
| A barostat with a long-range model (MACE-POLAR-1) | refused | A thermostat alone, or a short-range model. |
| `BAOAB` with `pressure_GPa` in tiled mode | refused by name | The whole-cell run, or a thermostat alone. |
| Barostats in the tiled host loop (a dispersion term, or `LOUP_TILED_HOST_MD=1`) | refused; that loop runs NVE and Langevin only | The device loop, which runs every integrator except `BAOAB` with a pressure. |
| `NoseHooverChain` with `temperature_K=0` | refused: the thermostat masses are made for the temperature | Give the temperature the masses should be made for, and the targets as a schedule. |
| `LangevinBAOAB` with FastMACE's `external_stress_GPa`, `barostat_mass_factor`, `disable_cell_langevin`, `max_volume_ratio` or `max_cell_length_A` at a non-default value | refused | Leave them at their defaults; the run stops once the volume leaves a twentieth to twenty times its start. |
| Other `[integrator]` types in a run file | refused: the types are NVE, Langevin, BAOAB, CSVR, NoseHooverChain, Berendsen, LangevinBAOAB, MTK | One of those types. |
| Constraints other than ASE's `FixAtoms` | refused by name | Express the constraint with `FixAtoms`. |

## ASE drop-ins

| What | What LoupMD does | Use instead |
| --- | --- | --- |
| `rng=`, `comm=`, `master=` (not `None`) | refused | `seed=` for the noise. LoupMD runs in one process. |
| `restart=` on a drop-in | refused | Start the run again from its last frame. |
| Unknown keyword arguments | `TypeError` | The ASE argument or a LoupMD keyword ([ASE](ase.md)). |
| A `ForceField` with `head=` or the load options | refused | Pass them to `lm.load`. |
| `NPTBerendsen` with `pressure=` (bar) or `compressibility=` (1/bar) | refused: ASE's deprecated units | `pressure_au` (eV/A^3) and `compressibility_au` (A^3/eV). |
| `Bussi` on a structure at rest | refused | Give the atoms velocities first. |
| `LangevinBAOAB` without `temperature_K` or `externalstress`, with a stress tensor as target, with `P_mass`, with `P_mass_factor` other than 1, or with `disable_cell_langevin=True` | refused | Use `VelocityVerlet` or `Langevin` for constant volume and energy; a scalar `externalstress`. |

## ASE optimisers

| What | What LoupMD does | Use instead |
| --- | --- | --- |
| `use_line_search=True` (LBFGS) | refused | LBFGS without line search, or FIRE. |
| `restart=` (LBFGS, FIRE) | refused: the optimiser's history is not written to a file | Start the relaxation again from the last structure. |
| FIRE's `maxmove` | not offered | `maxstep`. |
| FIRE's `downhill_check=True` | refused | Leave it at `False`. |
| FIRE's `position_reset_callback` | not offered | Run without it. |
| ASE cell filters other than `FrechetCellFilter` (for example `UnitCellFilter`) | refused by name | `FrechetCellFilter`, or `cell_filter=lm.optimize.FrechetCell(...)` ([relaxation](relax.md)). |
| A cell relaxation with fixed atoms, or with MACE-POLAR-1 | refused | Relax at fixed cell, or free the atoms. |

## Calculator and models

| What | What LoupMD does | Use instead |
| --- | --- | --- |
| A cell that is not periodic in all three directions | refused before the export | A box with vacuum and `pbc=True` for a molecule or a slab. |
| `get_potential_energies()` for MACE-POLAR-1 | refused: it has no short-range model | `get_potential_energy()`. |
| `ForceField.features()` for MACE-POLAR-1 and the ILMLIP students | refused | Use a generic MACE model without long-range terms. |
