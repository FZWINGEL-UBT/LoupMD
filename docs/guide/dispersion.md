# Dispersion (D3)

MACE models trained on PBE or r2SCAN data describe little or no dispersion. `dispersion=` adds Grimme's D3 two-body
term to every force evaluation: energy, forces, stress, per-atom energies and the energy-only calls of Monte Carlo
moves. The term runs on the GPU inside the MD step, after the model. Add it to a run:

```python
import loupmd as lm

result = lm.md("structure.cif", model="omat0-medium", temperature_K=300, steps=10_000, dispersion="d3bj")
```

```bash
loupmd md structure.cif --model omat0-medium --temperature 300 --steps 10000 --dispersion d3bj
```

In a run file, `dispersion = "d3bj"` names a preset; a table gives the fields of `lm.Dispersion` directly:
`dispersion = {damping = "zero", pair_cutoff_bohr = 50.0}`.

`loupmd dispersion list` prints the presets, the dampings, the summation methods with their known limits and the
parameter sets with their sources.

## Presets

| preset | what it is |
|---|---|
| `d3bj` | Becke-Johnson damping, the model's training functional, pairs and coordination numbers to 40 bohr, no three-body term. The default choice. The long-range method is chosen at setup ([below](#the-automatic-choice)). |
| `d3bj-mace` | the numbers of `mace_mp(dispersion=True)` (torch-dftd) and FastMACE's `d3bj`: Becke-Johnson damping, the plain sum cut at 40 bohr |
| `d3zero`, `d3bjm`, `d3zerom` | zero damping and the two modified dampings of Smith et al. (2016), with `d3bj`'s cutoffs |
| `d3bj-atm` | `d3bj` plus the three-body (Axilrod-Teller-Muto) term over triangles whose sides are within 20 bohr |
| `d3-reference` | the defaults of simple-dftd3's Python interface: pairs to 60 bohr, coordination numbers and the three-body term to 40 bohr, plain sum |
| `auto` | `d3bj` when the model's functional has a parameter set and its training data hold no dispersion; refused otherwise |

The parameters follow the model's training functional: PBE for MACE-OMAT-0, MP-0, MPA-0, MatPES-PBE and MH-1's
`omat_pbe`, `mp_pbe_refit_add` and `oc20_usemppbe` heads; r2SCAN for MatPES-r2SCAN and MH-1's `matpes_r2scan` head.
r2SCAN has Becke-Johnson parameters only, so zero damping is refused for it. `lm.Dispersion(functional="pbe")` uses
another functional's set and warns. `lm.Dispersion(parameters={...})` takes raw parameters; the run's record then
names them as given by the user.

## Options

`lm.Dispersion` fields (defaults as in `loupmd/dispersion.py`):

| field | default | meaning |
|---|---|---|
| `damping` | `"bj"` | `"bj"` (Becke-Johnson), `"zero"`, `"bjm"`, `"zerom"` |
| `functional` | the model's | the parameter set of this functional |
| `parameters` | none | raw parameters (`s6`, `s8`, `a1`, `a2` for the Becke-Johnson dampings; `s6`, `s8`, `rs6` (required) with optional `rs8` (1.0) and `alpha` (14.0) for `zero`; the same plus `beta` for `zerom`) |
| `pair_cutoff_bohr` | 40.0 | pair sum cutoff, in bohr |
| `cn_cutoff_bohr` | 40.0 | cutoff of the coordination numbers that the damping uses, in bohr |
| `three_body` | `False` | add the three-body term |
| `three_body_cutoff_bohr` | 40.0 | three-body cutoff: every side of a triangle lies within it; at most `pair_cutoff_bohr` |
| `smoothing` | `"none"` | width in bohr of a switch that takes the pair sum (and the three-body term) to zero at its cutoff; `"none"` is a hard cutoff, as in simple-dftd3 |
| `long_range` | `"auto"` | `"auto"` (chosen at setup), `"none"` (the plain sum) or `"split"`; `"tail"` and `"mesh"` are not built in this version |
| `mesh_spacing_A` | none | mesh spacing of `"split"`, in A; the default is 0.8 A |
| `auto_methods` | none | the methods `"auto"` may pick, among `"none"`, `"split"`; the others are left out. Only with `long_range="auto"` |
| `update_every` | 1 | must be 1; other values are refused |

Command-line flags:

| command | flag | meaning |
|---|---|---|
| `loupmd md`, `loupmd relax` | `--dispersion PRESET` | a preset |
| `loupmd md`, `loupmd relax` | `--d3-functional NAME` | with `--dispersion`: the functional whose parameters to use (default: the model's) |
| `loupmd validate` | `--dispersion PRESET`, `--functional NAME` | the check of the term (below) |

## Accuracy

The pair arithmetic is float32 on relative vectors with float64 sums. `tests/gpu/test_d3.py` checks the term against
simple-dftd3 at the same settings for each damping, on NbCl5, paracetamol and SrTiO3: energies agree to 1e-6 eV/atom,
forces to 1e-5 eV/A and stress to 1e-7 eV/A^3. The record of the summation methods is in
[`docs/validation/dispersion-bakeoff.md`](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/dispersion-bakeoff.md).

`smoothing` gives continuous energy and forces at the cutoff. Without it the cutoff is hard, as in simple-dftd3 and
torch-dftd.

## Checking the term on your structures

`loupmd validate --dispersion PRESET` evaluates LoupMD's term and simple-dftd3 (the `dftd3` Python package, installed
separately: `pip install dftd3`) on the same structures at the same settings. It passes when they agree within 1e-6
eV/atom, 1e-5 eV/A and 1e-7 eV/A^3, and exits with code 1 otherwise. The model is not run. `--model` must be a label
of `loupmd models`, because its training functional is taken from it; give `--functional NAME` instead for any other
functional. Without `--structure` the check uses a validation set: `--set` chooses `oxide` (the default), `organic` or `crystals`.

```bash
loupmd validate --dispersion d3bj-atm --model omat0-medium --structure structure.cif --json check.json
```

The check refuses `smoothing`, because simple-dftd3 has no switch of the same form, and structures that are not
periodic in all three directions.

## Three-body term

`three_body=True`, or the presets `d3bj-atm` and `d3-reference`, adds the Axilrod-Teller-Muto term with s9 = 1. It
follows simple-dftd3 for every damping: C9 from the three pair C6 values, a zero damping of the triangle, and every
side within `three_body_cutoff_bohr`. In the crystals of the
[design note](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/design/dispersion.md) (section 3.2) it is
repulsive and about 4 to 7% of the two-body energy, and it counts for up to 0.5 GPa of pressure. Its cost grows with
the square of the number of neighbours within its cutoff. With `smoothing=w` each side of a triangle is switched off
over the last `w` bohr before the three-body cutoff.

## Split sum

`long_range="split"` sums the pair term without truncating it. The damped pair energy minus its smooth long-range
part runs in real space to `pair_cutoff_bohr`; that smooth part, for every pair and periodic image, runs in reciprocal
space on a mesh (smooth particle-mesh Ewald). This needs no combination rule: D3's C6 and C8 coefficients separate
exactly into a few channels per atom. The coordination numbers are still summed to `cn_cutoff_bohr`.

- **Accuracy.** The development record gives 10 to 300 times closer to the infinite sum in energy than the plain
  40 bohr sum, and closer in forces and stress at 25 bohr. The same record gives the time: 1.05 to 1.7 times the plain
  sum's on an RTX 5060 Ti, for 2,000 to 1,000,000 atoms. The split sum is an accuracy option, not a speed-up
  ([development plan](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/PLAN.md), record of the split sum).
- **Mesh.** B-splines of order 8 at `mesh_spacing_A` (default 0.8 A). The development record measured the default mesh
  against the direct reciprocal sum: 1.4e-6 eV/A in force on NbCl5, against the 1e-5 eV/A bound.
- **Needs** a periodic cell in all three directions and cuFFT. LoupMD's wheel installs cuFFT; for a source install,
  `pip install 'cuda-toolkit[cufft]'`.
- **Where it fits.** Large cells, where the plain sum's cutoff truncation matters (for example the pressure of a big
  cell).

## The automatic choice

`long_range="auto"` (the presets `d3bj` and `auto`) chooses the method at setup, on the starting structure:

1. The reference is the split sum at tight settings: a 30 bohr real-space cutoff and a 0.6 A mesh.
2. The candidates are the plain sum at the record's cutoffs and the split sum at 20 and 25 bohr with the default
   mesh. `auto_methods` restricts them. Without cuFFT the split candidates are left out.
3. Each candidate is evaluated once. It is kept when its energy, largest force and stress deviations from the
   reference are each no larger than the plain sum's. The plain sum is always kept.
4. The kept candidates are timed, six replays each in two orders, and the fastest is used.

The check reruns after a composition change by an event, and `Simulation.recheck_dispersion()` reruns it on request.
A resumed run checks again, so it may choose differently when two candidates are close in time. The report and
`metadata.json` (`dispersion.long_range_choice`) list every candidate with its deviations, its time and the reason for
dropping it. `lm.calc` and the optimisers have no setup structure, so `auto` runs the plain sum there; name
`long_range="split"` to use the split sum.

## Relaxations and the ASE calculator

`lm.calc("omat0-medium", dispersion="d3bj")` adds the term to every energy, force and stress calculation.
`lm.optimize.relax(ff, atoms, dispersion="d3bj")`, `loupmd relax --dispersion d3bj` and `dispersion=` on the ASE
optimisers of `loupmd.ase` do the same during a relaxation ([relaxation](relax.md), [ASE](ase.md)).
`Simulation.relax` and `loupmd quench` use the run's term ([quenching](quench.md)).

## Restrictions

What is refused, and why:

| case | behaviour |
|---|---|
| Tiled MD (a cell that does not fit the GPU whole) with a dispersion term | the integrator runs on the host and supports NVE and Langevin only. Other integrators, and every barostat (NPT), are refused by name. `LOUP_TILED_HOST_MD=1` gives the same host loop. |
| Relaxations and `lm.calc` | they use the whole-cell engine, not the tiled execution |
| Cells not periodic in all three directions | refused: the term needs a periodic cell; a molecule or slab needs a box and `pbc=True` |
| MACE-OFF (wB97M-D3(BJ) training data), MH-1's `spice_wB97M` head | refused: the training data already contain D3(BJ) |
| MACE-OMOL-0, MH-1's `omol` head | refused: the training data (wB97M-V, with its VV10 term) already describe dispersion |
| MACE-POLAR-1 | refused: it models long-range interactions of its own and names no single training functional |
| Bundles of the ILMLIP family (`ilmlip-disp`) | refused: the bundle already includes a built-in D3(BJ) term |
| Zero damping with r2SCAN, or a damping with no parameter set for the functional | refused; use `parameters={...}` with their source |
| `long_range="tail"` or `"mesh"` | refused by name: not built in this version |
| `update_every` other than 1 | refused |
| `three_body_cutoff_bohr` above `pair_cutoff_bohr`; `smoothing` outside (0, pair cutoff), or not shorter than the three-body cutoff | refused |
| D4 dispersion | not in this version; see the note below |

The list of everything refused or left out is in [what LoupMD does not do](not-in-loupmd.md).

D4 is available outside LoupMD: the calculator `dftd4.ase.DFTD4` can be added to `lm.calc` through ASE's
`SumCalculator`:

```python
from ase.calculators.mixing import SumCalculator
from dftd4.ase import DFTD4

atoms.calc = SumCalculator([lm.calc("omat0-medium"), DFTD4(method="PBE")])
```

## Cost

The term walks every pair within `pair_cutoff_bohr` (40 bohr, about 21 A, by default), which is far more pairs than
the model's 6 A cutoff: on small cells it can cost as much as the model. It holds about 200 bytes per atom on the GPU,
so it fits where the model has to be tiled. The report's plan lines name the settings in use. Measured times are in
the development records linked above.

## See also

- [Benchmark on your machine](benchmark.md): time a run with and without the term.
- [`loupmd` command reference](../reference/cli.md) and [API](../reference/api.md).
