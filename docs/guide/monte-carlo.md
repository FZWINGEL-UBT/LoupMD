# Monte Carlo between MD steps

`lm.mc` has three Monte Carlo moves: `Swap` exchanges two species, `Transmute` changes one atom's element, and
`Displace` moves one atom. They run every few MD steps of a run, or as blocks between two `run` calls. Each attempt
costs one energy-only pass of the engine (no forces), and the Metropolis rule is applied on the host.

```python
import loupmd as lm

moves = [lm.mc.Swap(pairs=[("Cu", "Au")], every=100, attempts=20),
         lm.mc.Displace(delta_A=0.1, every=50, attempts=10)]
result = lm.md("alloy.cif", model="omat0-medium", temperature_K=600, steps=20_000, mc=moves)
print(result.metadata["mc"]["counters"])
```

Monte Carlo needs a thermostat: the attempts are made at its target temperature. An NVE run refuses `mc=`.

## The moves

Species are element symbols or atomic numbers. Every move has these fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `every` | 1 | MD steps between blocks of attempts |
| `attempts` | 1 | attempts per block |

Fixed atoms (ASE's `FixAtoms`) are never chosen by any move.

| Move | Fields | One attempt | Accepted with |
| --- | --- | --- | --- |
| `Swap` | `pairs` (required), `velocities="exchange"` | picks a pair type uniformly from `pairs`, then one atom of each species uniformly, and exchanges them | min(1, exp(-dE / kT)) |
| `Transmute` | `species` (required, at least two), `mu=None`, `velocities="rescale"` | picks an atom of the set uniformly, then another element of the set uniformly | min(1, exp(-(dE - dmu) / kT)) |
| `Displace` | `delta_A` (required, in A), `adaptive=False` | moves one atom uniformly within a sphere of radius `delta_A` | min(1, exp(-dE / kT)) |

**Swap.** The two atoms exchange positions and velocities (FastMACE's `velocities="exchange"`, the only choice). Each
atom keeps its index, element and mass. A pair whose species are not both in the structure is skipped; a `Swap` with
no usable pair is refused.

**Transmute** (semi-grand canonical). `mu` maps species to configurational chemical potentials in eV; a species left
out has 0, and dmu = mu(new) - mu(old). The atom takes the new element's standard mass, and its velocity is rescaled
so that its kinetic energy is kept (`velocities="rescale"`, the only choice). Each attempt sets the engine's system for
the trial composition; that time is counted in `setup_s`. Every element of `species` must be in the run's bundle:
`lm.md` adds them itself, and `lm.Simulation` takes them as `elements=[...]`.

A transmutation that is accepted changes the run's composition: the atoms of the run take the new elements and masses,
the trajectory frames written after it carry them, and the restart file stores the new atomic numbers and masses
([restart](restart.md)).

**Displace.** The step is fixed, which keeps detailed balance; `adaptive=True` is refused. Choose `delta_A` from a
short trial run; about 30 % acceptance is usual.

## Moves during a run

`lm.md(mc=...)` and `Simulation.run(steps, mc=...)` take one move or a list of them. A move is due at every
`move.every`-th step, counted by `Simulation.step`. The run is cut at those steps, so each due step is reached
exactly. At a due step the move makes `move.attempts` attempts at the thermostat's target temperature at that step
(with a schedule, the schedule's target there). The moves due at a step run in their list order, after the steps of
the call and before that step's trajectory frame and restart are written. On a thermo step the thermo row is written
after the moves, so it reads the state after them.

- The random stream of each block follows from the run's seed, the step and the move's place in the list. A resumed
  run given the same `mc=` again makes the same attempts as an uninterrupted one.
- The moves are stored in `metadata.json`, but not in the restart file: `loupmd run --resume` continues without them.
  Resume a Monte Carlo run from Python with `lm.Simulation.resume(...)`, then `run(steps, mc=moves)`
  ([restart](restart.md)).
- `lm.md` refuses FastMACE's `min_mc_temperature_K=`. To leave out part of a schedule, split it into `Simulation.run`
  calls with and without `mc=`.
- `lm.md` also accepts a move written as a dict, for example `{"move": "swap", "pairs": [["Cu", "Au"]], "every": 100}`.
  `Simulation.run` takes move objects only.

In a run file the moves are a list of tables, each naming its move:

```toml
[[mc]]
move = "swap"
pairs = [["Cu", "Au"]]
every = 100
attempts = 20
```

The command line has no option for moves; use a run file with `loupmd run` ([molecular dynamics](md.md)).

## Blocks between runs

`lm.mc.swap`, `lm.mc.transmute` and `lm.mc.displace` make one block of attempts on a `Simulation` that is not running:

```python
sim = lm.Simulation(atoms, lm.load("omat0-medium"), integrator=lm.integrators.Langevin(
    timestep_fs=1.0, temperature_K=600, friction_per_fs=0.01), output=lm.Output("run"))
sim.run(steps=1000)
block = lm.mc.swap(sim, lm.mc.Swap(pairs=[("Cu", "Au")], attempts=500), seed=1)
print(block.counters.acceptance, block.energy_eV)
sim.run(steps=1000)
```

Each takes `temperature_K=` (default: the thermostat's), `seed=` and `attempts=` (default: the move's). It returns the
block's counters and the potential energy after it, in eV. The state the chain ends in is set on the engine once; with
nothing accepted the engine's state is put back unchanged.

## Counters

Each kind of move has these counters: `attempted`, `accepted`, `rejected_nonfinite` (trial energies that were not
finite; rejected, never patched) and `setup_s` (transmute only, in s). `acceptance` is accepted / attempted.

They are summed over the run in `Simulation.mc_counters` (keys `"swap"`, `"transmute"`, `"displace"`), in
`metadata.json` under `mc` together with the moves, and in the restart file, so a resumed run continues them.
`RunResult.metadata["mc"]` holds the same. See [output](../reference/output.md).

## Dispersion

With `dispersion=` the D3 term is part of every energy-only pass, so the Metropolis rule sees the model plus D3. Each
attempt costs more, and on small cells the term can cost as much as the model. The cutoffs depend on the preset:

| Preset | Pair cutoff | Coordination-number cutoff | Long-range treatment |
| --- | --- | --- | --- |
| `d3bj` (and `d3zero`, `d3bjm`, `d3zerom`) | 40 bohr | 40 bohr | automatic choice |
| `d3bj-mace` | 40 bohr | 40 bohr | plain sum |
| `d3bj-atm` | 40 bohr, three-body term to 20 bohr | 40 bohr | automatic choice |
| `d3-reference` | 60 bohr, three-body term to 40 bohr | 40 bohr | plain sum |

See [dispersion](dispersion.md) for the choice of a preset.

## What is refused

| Request | Refused because |
| --- | --- |
| `mc=` on an NVE run | the attempts need a temperature |
| `min_mc_temperature_K=` in `lm.md` | not in this version |
| `Displace(adaptive=True)` | an adapted step breaks detailed balance |
| `Swap(velocities=...)` other than `"exchange"` | the only treatment in LoupMD |
| `Transmute(velocities=...)` other than `"rescale"` | the only treatment in LoupMD |
| `Transmute` to an element the run's bundle lacks | name it with `elements=[...]` when the run is made |
| `Swap` with no pair whose species are both in the structure | nothing to swap |
| `Transmute` with no atom of the set that is not fixed | nothing to change |
| a block (`lm.mc.swap` and the others) while the simulation is running | blocks apply between two `run` calls |
| a move that is not `Swap`, `Transmute` or `Displace` | not a Monte Carlo move |
</content>
