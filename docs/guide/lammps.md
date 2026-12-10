# LAMMPS

LoupMD runs inside LAMMPS on one CUDA GPU: the package `ML-LOUPMD` adds the pair styles `pair_style loupmd` and
`pair_style loupmd/kk`, and the run style `run_style loupmd`. Use `pair_style loupmd` with a plain LAMMPS input; add
`run_style loupmd` when you want the engine to do the time integration. The shortest working input is in
[Quick start](#quick-start).

The package is built into LAMMPS, is not part of the Python wheel, and is distributed under GPL-2.0 (`lammps/LICENSE`,
as LAMMPS is). `libloupmd.so` keeps LoupMD's licence and is linked through its C interface (`include/loupmd.h`).

## What the package provides

| style | what it does | when to use it |
|---|---|---|
| `pair_style loupmd` | LAMMPS integrates; positions and forces pass through host memory once per step | the default: any LAMMPS build, any fix |
| `pair_style loupmd/kk` | LAMMPS-Kokkos integrates; positions and forces stay on the GPU | Kokkos CUDA builds that also run other Kokkos styles |
| `run_style loupmd` | the engine integrates between LAMMPS's output steps, in the ensemble of the input's fixes | the engine's own step time for NVE, NVT, NPT and the Langevin, CSVR and Berendsen fixes |

All three run cells larger than the GPU in tiles (see [Cells larger than the GPU](#cells-larger-than-the-gpu)).
`run_style loupmd` needs `pair_style loupmd` and is not used with `loupmd/kk`.

The integrators the engine runs for each fix, and their equations, are described in
[Integrators](../reference/integrators.md).

## Install

Three steps: the engine library, a model bundle for your elements, and LAMMPS with the package.

```
# 1. the engine library (in the LoupMD checkout); CUDA_ARCH is your card's architecture, default sm_120
make -j4 CUDA_ARCH=sm_120                      # libloupmd.so

# 2. a model bundle (.loup) for your elements: the exporter, then the export
pip install "loupmd[export]"                  # or pip install -e ".[export]" in the checkout
python -m loupmd.export --model mace-omat-0-medium.model --elements 8,22,38 --output omat_O_Ti_Sr.loup

# 3. LAMMPS with the package
lammps/install.sh /path/to/lammps
cmake -S /path/to/lammps/cmake -B build -D PKG_ML-LOUPMD=ON -D LOUPMD_ROOT=/path/to/LoupMD
cmake --build build -j 8
```

`install.sh` copies the package's sources into a LAMMPS source tree and registers the package; running it again
updates the copies. The package was written against LAMMPS `stable_30Sep2026_update1`.

For `pair_style loupmd/kk`, configure LAMMPS also with `-D PKG_KOKKOS=ON -D Kokkos_ENABLE_CUDA=ON
-D Kokkos_ARCH_<GPU>=ON`.

`-D LOUPMD_ROOT` is the directory with `include/loupmd.h` and `libloupmd.so` (in that directory, `lib` or `lib64`).

## Quick start

```
units           metal
atom_style      atomic
atom_modify     map yes
boundary        p p p
read_data       srtio3.data

pair_style      loupmd
pair_coeff      * * omat_O_Ti_Sr.loup Sr Ti O        # one element per atom type, in type order

timestep        0.001
fix             1 all nvt temp 300.0 300.0 0.1
run_style       loupmd                               # the engine integrates fix nvt's ensemble
thermo          100
run             10000
```

Without the `run_style` line LAMMPS integrates itself, with any of its fixes, at a slower step (see
[Speed](#speed)).

Run the input without `-k on` and `-sf kk`. For `pair_style loupmd/kk` run it with
`lmp -k on g 1 -sf kk -in in.lammps`.

Three example decks are in `lammps/examples/`:

| file | what it shows |
|---|---|
| `in.npt` | LAMMPS integrates with `fix npt` (`pair_style loupmd`; with `-sf kk` the same deck runs `loupmd/kk`) |
| `in.engine_npt` | `run_style loupmd` takes over `fix npt ... iso` |
| `in.engine_langevin` | `run_style loupmd langevin T damp seed` names the ensemble on the line itself |

## Syntax

```
pair_style loupmd [device N] [skin S] [ghost yes|no] [ahead yes|no]
                  [capacity auto|whole|tiled|wavefront] [receivers N] [memory F]
pair_coeff * * model.loup El1 El2 ...
run_style loupmd
run_style loupmd nve
run_style loupmd langevin T damp seed
```

`pair_style` keywords are optional and may come in any order. A new `pair_style` command resets every keyword to its
default.

### pair_style keywords

| keyword | default | meaning |
|---|---|---|
| `device N` | 0 (`loupmd/kk`: the device Kokkos uses) | the CUDA device; must be 0 or more |
| `skin S` | the `neighbor` skin of LAMMPS | the skin of the engine's own neighbour list, in A; must be 0 or more |
| `ghost yes\|no` | `yes` | `no` tells LAMMPS the pair cutoff is zero, so it creates no ghost atoms. The engine does not need them; LAMMPS then warns that the communication cutoff is 0 and switches atom sorting off. Recommended for tiled cells |
| `ahead yes\|no` | `no` | the engine queues each next force pass ahead of the call that needs it. Measured: 2 to 7% off the step on cells of a few hundred atoms, nothing at 5,000 atoms. Off by default, because between two steps the engine's GPU stream then holds work that cannot run, and any other GPU library in the process could wait for it forever. Use it only when LoupMD is the process's one GPU user |
| `capacity auto\|whole\|tiled\|wavefront` | `auto` | how the cell is evaluated (see [Cells larger than the GPU](#cells-larger-than-the-gpu)) |
| `receivers N` | 0 (the plan's choice) | at most N atoms per tile; 0 lets the plan choose |
| `memory F` | 0.9 | the share of the card's free memory the plan may use; above 0 and at most 1 |

`ahead yes` is forced off, whatever the keyword says, when the KOKKOS or GPU package is active, or another fix of the
`GPU` style exists: the engine then keeps its stream free. It has no effect in tiled mode (LAMMPS logs
`LoupMD: 'ahead yes' has no effect in tiled mode`). `LOUP_EVAL_ARM=0` in the environment turns it off for every
handle; `=1` switches it on for every handle (see [Environment](../reference/environment.md)).

`pair_coeff` takes the bundle and one element symbol per atom type, in type order. Every element must be in the
bundle. `NULL` is refused, since the engine evaluates every atom.

## run_style loupmd

`run_style loupmd` with no argument reads the input's fixes and runs the engine's integrator of their ensemble in
their place. `run_style loupmd nve` and `run_style loupmd langevin T damp seed` name the ensemble on the line itself;
then no fix may act during the steps.

Each fix that acts during the steps is either taken over, as in the first table, or refused by name, as in the
second. Nothing is dropped silently. Fixes that do not act during the steps are untouched.

### Fixes the engine takes over

| in the input | the engine runs | notes |
|---|---|---|
| `fix nve` | velocity Verlet | |
| `fix nve` + `fix langevin Tstart Tstop damp seed` | Langevin, the `fix langevin` scheme, friction 1 / `damp` | `zero yes` keeps the centre of mass at rest. Not with `omega`, `angmom` or `scale`, a variable temperature, or `fix_modify temp` |
| `fix nve` + `fix temp/csvr Tstart Tstop Tdamp seed` | velocity rescaling of Bussi, Donadio and Parrinello | needs LAMMPS's EXTRA-FIX package. The noise is seeded once from the fix's generator |
| `fix nve` + `fix temp/berendsen Tstart Tstop Tdamp` | Berendsen thermostat | not canonical; a variable temperature and `fix_modify temp` are refused |
| `fix nve` + `fix temp/berendsen` + `fix press/berendsen iso P P Pdamp modulus M` | Berendsen thermostat and barostat, compressibility 1 / `M` | `iso`, or `aniso` and single directions with one pressure and one `Pdamp` (see the refusals) |
| `fix nvt temp Tstart Tstop Tdamp` | Nose-Hoover chain (`tchain`, `tloop`) | no `drag`; `tchain` 1 to 16 |
| `fix npt temp Tstart Tstop Tdamp iso P P Pdamp` | Martyna-Tobias-Klein, isotropic (`tchain`, `pchain`, `tloop`, `ploop`) | `iso` only (orthogonal or triclinic box; the shape is kept) |
| `fix setforce 0.0 0.0 0.0` on a group | the atoms of the group are held in place | the group must be at rest; not with a barostat |
| `fix momentum N linear 1 1 1` on `all` | the centre of mass is kept at rest | the frequency `N` is not used: the engine removes the centre-of-mass motion in every step |

The log names what runs, one `Ensemble` line per taken-over fix:

```
  Ensemble      : fix 1 (nvt 300 -> 300 K, Tdamp 0.1 ps, tchain 3): Nose-Hoover chain
  Integrator    : the LoupMD engine's
```

The `Integrator` line adds `tiled MD` in tiled mode, and `; centre of mass kept at rest (3N - 3 degrees of freedom)`
when that applies. Held atoms are counted on a line of their own.

The settings carry over as written: temperatures in K with their ramp over the run, `Tdamp` and `Pdamp` in ps, pressures
in bar, the chain lengths. The integrators follow LAMMPS's equations and step order; the stochastic thermostats use
GPU Philox random numbers, not LAMMPS's `RanMars`.

### Refused

A refused fix stops the run before the first step, with the fix's name and the reason, and the text `Use the default
run style (run_style verlet) with pair_style loupmd for this input`. Use the plain pair style for these inputs: LAMMPS
then integrates, with any fix.

| fix or input | outcome | why |
|---|---|---|
| `fix baoab` | refused | not taken over by `run_style loupmd`; the engine's BAOAB is reached only from the Python package. Use `pair_style loupmd` |
| `fix press/langevin` | refused | not taken over by `run_style loupmd`. Use `pair_style loupmd` |
| `fix npt ... aniso` or `tri` | refused | only `iso` is taken over |
| `fix npt` with a pressure ramp, `mtk no`, `dilate` with a group, a deviatoric target | refused | the engine has none of these |
| `fix npt` with a group other than `all` | refused | the whole cell is scaled, so the group must be all |
| `fix npt` with `tchain` outside 1 to 8, or `pchain` outside 1 to 8 | refused | the engine's limits |
| `fix nvt` with `tchain` outside 1 to 16 | refused | the engine's limit |
| `fix nvt` with `drag` | refused | not in the engine |
| `fix nvt` with a barostat, or `fix npt` with a second thermostat | refused | one integrator and one thermostat or barostat at a time |
| `fix press/berendsen` without `fix temp/berendsen` (with `fix nve` alone, or with `langevin` or `temp/csvr`) | refused | the engine's Berendsen barostat comes with the Berendsen thermostat |
| `fix press/berendsen` with `fix nvt` or `fix npt` | refused | the engine has no Berendsen barostat there |
| `fix press/berendsen` on a group, with a ramp, with different pressures or `Pdamp` per direction | refused | the engine has one pressure and one `Pdamp` for the cell |
| `fix press/berendsen` with `aniso` in a triclinic box, or `aniso` with `couple` | refused | the engine takes `iso` (coupled), or `aniso` and single directions without `couple` in an orthogonal box |
| `fix press/berendsen` with no `modulus` | not refused, but the compressibility is then unset | give the material's `modulus`: LAMMPS's default of 10 bar makes a solid's box explode |
| `fix langevin` without `fix nve` | refused | no integrator; `fix langevin` is a thermostat of `fix nve` |
| `fix langevin` or `fix temp/berendsen` with a variable temperature, or `fix_modify temp` | refused | the engine needs a constant temperature and its own temperature |
| `fix temp/csvr` in a LAMMPS built without EXTRA-FIX | refused | the fix is not in that build |
| `fix setforce` other than `0.0 0.0 0.0`, or with a region or variables | refused | only held atoms are taken over |
| `fix momentum` other than `N linear 1 1 1` on `all` | refused | only the centre-of-mass rule is taken over |
| `fix setforce 0 0 0` with a barostat | error at the first run (the engine refuses it; `run_style loupmd` does not check it earlier) | scaling the cell would move the held atoms |
| a fix that acts during the steps, such as `fix nph`, `fix addforce`, `fix shake`, `fix ave/time` | refused | the engine has no counterpart |
| two integrators (`fix nve` and `fix nvt`), or two thermostats | refused | one ensemble runs |
| the integrator's group is dynamic | refused | the engine decides once per run which atoms move |
| `run_style loupmd` with the KOKKOS package on (`-k on`, `-sf kk`) | refused | the engine integrates on the GPU itself |
| bonded or kspace styles | refused | the engine computes all forces |
| `pair_style hybrid` | refused | `run_style loupmd` needs `pair_style loupmd` alone (`hybrid/overlay` works with the pair styles, not with `run_style loupmd`) |
| every atom held | error | nothing to integrate |
| `run_style loupmd nve` or `langevin` with any fix acting during the steps | refused | the named ensemble runs alone |

### Degrees of freedom

LAMMPS's thermostats count 3N - 3. The engine counts the same when it keeps the centre of mass at rest: with
`fix momentum` or `zero yes`, and, for `nvt`, `npt`, `temp/berendsen` and `temp/csvr`, whenever the starting velocities
have no total momentum (`velocity ... mom yes`) and no atom is held. Otherwise it counts three per moving atom.

### Output, state and what LAMMPS still computes

- The engine runs blocks of steps up to the next step with thermo, dump or restart output. Then LAMMPS gets positions,
  velocities and the box back, and the pair style evaluates energy, forces and pressure for the output. Each output
  costs about two force evaluations.
- From one `run` command to the next the engine keeps its state, with the thermostat's and the barostat's variables,
  when nothing changed in between (positions, velocities, box, masses, the fixes' settings). After a change those
  variables start from zero, as under a newly defined fix. The noise of `langevin` and `temp/csvr` does not repeat
  from run to run.
- The fixes themselves do not run, so their own outputs (`f_ID`, `ecouple`, `econserve`) stay as they were. `temp`,
  `pe`, `ke`, `press` and the box in the thermo output are LAMMPS's own, computed on the state the engine returned.
  The forces LAMMPS writes for atoms under `fix setforce 0 0 0` are zero.

## Requirements and limits

- `units metal`, a 3D system periodic in x, y and z (orthogonal or triclinic box), one MPI process, one GPU.
- Atom IDs must be consecutive (1 to N): the engine keeps atoms by ID, so LAMMPS may sort and reorder them freely. Use
  `reset_atoms id` after deleting atoms.
- Energy, forces and the global virial (pressure, `fix npt`, `fix box/relax`). No per-atom energies or virials
  (`compute pe/atom`, `compute stress/atom`).
- An isolated molecule needs a periodic box with more than 2 (cutoff + skin) of vacuum.
- LAMMPS's own fixes work with the pair styles as with any pair style. Fixes with an integrator in `run_style loupmd`
  are those in the first table above. `fix npt` with LAMMPS's own integrator rebuilds the engine's neighbour list in
  every step of a whole cell; `run_style loupmd` runs `fix npt ... iso` at the engine's step time instead.
- MACE-POLAR-1 models run with the charge and spin their bundle was exported with (neutral singlet unless
  exported with `--charge` / `--spin-multiplicity`; `pair_style loupmd` has no keyword for them), in zero field.

## Cells larger than the GPU

A cell whose whole evaluation does not fit the card runs in tiles, as in the Python package (see
[Large cells](large-cells.md)). The engine cuts the cell into tiles of at most `receivers` atoms, evaluates them one
after another, each with the atoms around it, and sums energy, forces and stress. The results are those of the whole
cell to float32 rounding.

- **When the plan is decided.** At each send of the system to the engine: a run's setup after a change in the atom
  count, an atom type, a mass, the skin or the capacity keywords. Under `capacity auto` the engine plans the whole cell
  when it fits in `memory` of the card's free memory, else tiles of the largest size that fits. A cell that fits in no
  tile size is refused with the sizes.
- **Capacity modes.** `whole`: the whole cell, with no plan. `tiled`: always in tiles. `wavefront`: tiles with the
  wavefront schedule, for models of two layers. In LAMMPS, `tiled` and `wavefront` are refused for MACE-POLAR-1
  (long range), and under `auto` a cell too large to run whole is refused with that reason.
- **The log says what runs.** At the first step, and at the end of each run:

  ```
  LoupMD: 50820 atoms run tiled: 8 tiles of at most 12288 atoms, tile lists on the device; the whole cell would need 24.74 GiB, 12.16 GiB free
  LoupMD: tiled mode in this run: 2 tiled force calls, 100 tiled MD steps, tile lists built 1 times; 8 tiles of at most 12288 atoms
  ```

  The force calls are the setup's and the output's; the steps between them are the engine's tiled MD. With the pair
  style alone every step is a force call. A cell that fits runs whole:
  `LoupMD: 5000 atoms run whole: the cell needs ... GiB, ... GiB free`. A tiled run with the wavefront schedule says
  `(wavefront schedule)` after `run tiled`.
- **Host memory and the wavefront.** Where the tiles' neighbour lists, or also the layer state, do not fit on the card,
  the plan puts them in pinned host memory. The log then says `tile lists in host memory` or `tile lists and layer
  state in host memory`. From about a million atoms, with 12 or more layers of tiles along the cell's first axis,
  models of two layers run the wavefront schedule, unless their tiles fold the skip chain and that smaller state fits
  on the card. The input does not choose among these; `capacity wavefront` forces the schedule.
- **The three styles.**
  - `pair_style loupmd`: each step is one tiled call. The stress is formed only on steps that need the virial.
  - `pair_style loupmd/kk`: in tiled mode it works on LAMMPS's host arrays. The transfers take milliseconds; a tiled
    step takes hundreds of milliseconds on cells that need tiles.
  - `run_style loupmd` runs the engine's tiled MD between the output steps, for every ensemble in the first table
    above, including `fix npt ... iso` and `fix nve` with `fix temp/berendsen` and `fix press/berendsen`. The tile lists
    stay across output steps and from one `run` command to the next.
- **Barostats.** Under `run_style loupmd` the engine moves the cell in tiled MD as it does whole, and LAMMPS's box
  follows it at each output step. With the pair style and LAMMPS's own `fix npt`, `fix deform` or `fix box/relax`, the
  box changes in every step, and the tile lists stay across those changes.
- **Kept lists.** The tile lists are kept from step to step until an atom has moved half the skin. In a box that
  changes, the strain since the build takes part of the skin. LAMMPS's sorting and re-wrapping do not break them: the
  pair style passes unwrapped positions by atom ID.
- **`ghost no`** is recommended for tiled cells: LAMMPS's ghost atoms of a 100,000-atom cell are host work the engine
  never reads.

## Speed

Measured on 19 and 20 November 2026, before LoupMD 0.0.7 changed the integrators to LAMMPS's equations, so the numbers
are not the current engine's. On an RTX 5060 Ti under WSL 2, 5,000 atoms of SrTiO3 with MACE-OMAT-0 medium, Langevin
at 300 K: `run_style loupmd` took 7.8 ms per step, `pair_style loupmd` 8.2 ms, and LAMMPS's Symmetrix foundation
pair style for comparison 13.5 ms. The full tables (ensembles and sizes, tiled cells, and the fixes measured) are in
[the LAMMPS records](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/lammps-records.md).

## Tests

The LAMMPS tests are in `tests/gpu/test_lammps.py`, `test_lammps_run_style.py` and `test_lammps_tiled.py`. They need
`LOUPMD_LMP`, the path of an `lmp` built with `lammps/install.sh` against the library under test; without it they are
skipped (see [Development](../development.md)).

## Files

```
lammps/install.sh                          copies the sources into a LAMMPS tree and registers the package
lammps/cmake/ML-LOUPMD.cmake               finds loupmd.h and libloupmd.so (LOUPMD_ROOT)
lammps/ML-LOUPMD/pair_loupmd.{h,cpp}       pair_style loupmd
lammps/ML-LOUPMD/integrate_loupmd.{h,cpp}  run_style loupmd
lammps/KOKKOS/pair_loupmd_kokkos.{h,cpp}   pair_style loupmd/kk
lammps/examples/                           input decks (in.npt, in.engine_npt, in.engine_langevin)
lammps/LICENSE                             GPL-2.0, as LAMMPS
```
