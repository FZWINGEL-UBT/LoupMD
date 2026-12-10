# Cells that do not fit the GPU

LoupMD runs a cell whole when it fits the GPU and splits a larger cell into tiles. Each tile is a block of at most
`receivers` atoms plus the atoms within the model's reach around it. The forces agree with the whole-cell call to
float32 rounding. The mode is chosen for you by `capacity="auto"`, so this is the shortest working example:

```python
import loupmd as lm

result = lm.md("big.cif", model="omat0-medium", ensemble="NVT", temperature_K=300, steps=10_000)
print(result.plan["execution"], result.plan.get("receivers"))      # "tiled", 65536
```

```bash
loupmd md big.cif --model omat0-medium --temperature 300 --steps 10000 --capacity auto
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `capacity` (`lm.md`, `lm.Simulation`, `loupmd md --capacity`) | `"auto"` | `"auto"`, `"whole"` (the whole-cell call, or an out-of-memory error), `"tiled"` or `"wavefront"` |
| `CapacityConfig.mode` | `"auto"` | The same four modes, for `lm.Simulation` |
| `CapacityConfig.memory_fraction` | `0.9` | Share of the free GPU memory the plan may use; above 0 and at most 1 |
| `CapacityConfig.receivers` | `None` | Atoms per tile; `None` takes the largest tile the plan fits |
| `CapacityConfig.state` | `"auto"` | Where a tiled run's layer state lives: `"auto"` or `"device"`. `"host"` is refused in this version; the plan moves state to host memory itself |

`lm.md` and the command line take the mode only. For the other options, pass a configuration:
`capacity=lm.config.CapacityConfig(mode="tiled", receivers=8192)` to `lm.Simulation`. The `capacity` argument of
`lm.md` takes a string only.

## The report line

The report says which mode the run took. For 320,000 atoms on a 16 GB card it reads, abridged:

```
Plan
  8 tiles of at most 65,536 atoms on GPU 0 (NVIDIA GeForce RTX 5060 Ti, ...) (the cell does not fit the card
  whole); the integrator runs on the device
  memory: the whole system would need 29.27 GiB; tiled 9.10 GiB planned, 11.80 GiB free on the card
```

For 1,080,000 atoms on the same card the plan reads 27 tiles of at most 49,152 atoms. A wavefront run adds "the tiles
run in the wavefront order" to the same line.

## What fits a 16 GB card

Measured on an RTX 5060 Ti (16 GB, 13.1 to 13.6 GiB free) in a machine with 39 GiB of host memory, on cubic
`SrTiO3` cells of MACE-OMAT-0 medium with `capacity="auto"` and the default memory fraction. Device and pinned host
figures are planned and then measured in the call; times are per force call.

| Atoms | Mode chosen | Tiles (largest) | Device, planned / peak (GiB) | Pinned host, planned / used (GiB) | Seconds per call |
|---|---|---|---|---|---|
| 121,945 | whole cell | 1 | 11.20 / - | none | 0.197 |
| 135,000 | tiles, on the device | 8 (65,536) | 4.12 / 4.05 | none | 0.246 |
| 320,000 | tiles, on the device | 8 (65,536) | 9.11 / 9.03 | none | 0.580 |
| 1,080,000 | tiles, folded state on the device | 27 (49,152) | 12.23 / 11.87 | none | 1.985 |
| 2,560,000 | tiles, lists and layer state in host memory | 64 (49,152) | 11.75 / 11.65 | 12.62 / 12.33 | 5.142 |
| 5,000,000 | tiles, lists and layer state in host memory | 216 (32,768) | 11.42 / 11.33 | 21.87 / 22.07 | 10.105 |
| 8,008,065 | wavefront, lists in host memory | 2,016 (6,144) | 11.65 / 11.62 | 6.54 / 5.94 | 16.906 |
| 10,985,000 | wavefront, lists in host memory | 3,825 (4,096) | 11.67 / 11.58 | 8.41 / 8.15 | 24.206 |

The table is from 18 November 2026; the 1,080,000-atom row is the folded plan of 22 November. Later builds run larger
cells on the same card. OMAT-0 medium ran 20,480,000 atoms in tiles, with its layer state on the device, at 38 to 40 s
per force call; OMAT-0 small ran 20,480,000 atoms at 24.5 s. The plan decides from what it measures on the machine, so
other models, cards and host memory give other limits. The records and the planning figures are in
[large-cells-records.md](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/large-cells-records.md),
and the full tables with their memory columns are in
[capacity.md](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/capacity.md).

## What runs in tiles

### Integrators

The tiled device loop runs every integrator on the GPU with the whole-cell run's kernels, except `BAOAB` with a
pressure (`lm.integrators.BAOAB` with `pressure_GPa`): `NVE`, `Langevin`, `CSVR`, `NoseHooverChain`, `BAOAB` (NVT),
`Berendsen` with or without a pressure, `LangevinBAOAB` and `MTK`. Positions, velocities and forces stay on the card
between steps, and under a barostat the cell, its momentum and the virial too. The equations of each are in
[integrators](../reference/integrators.md).

A tiled Langevin or CSVR run draws the whole-cell run's noise, so it follows the whole-cell trajectory to float32
force rounding, and a resumed run continues the noise stream and the thermostat's state.

### Dispersion

With a dispersion term the D3 energy is added on the host each step, and the integrator runs on the host in numpy.
That host loop runs `NVE` and `Langevin` only, with ASE 3.27's Langevin and velocity-Verlet equations and its own
noise stream, and it keeps the cell fixed: a barostat is refused there. `LOUP_TILED_HOST_MD=1` forces this loop
without a dispersion term. The report says where the integrator ran. See [dispersion](dispersion.md).

### MACE-POLAR-1

MACE-POLAR-1's long-range part (charge equilibration, SCF and k-space) needs the whole cell, but its message-passing
layers do not. In tiles the layers run tile by tile, every layer's output is kept for the whole cell, and the
long-range part runs once on the whole cell between the forward and the backward sweeps. Where its per-atom buffers
for the whole cell do not fit, that part runs its per-atom work in chunks of 8,192 rows; the charges, potentials and
degree-l features stay whole. On a 16 GB card POLAR-1-M runs 110,592 NaCl atoms in tiles on the device and 262,144
with the layer state in host memory; POLAR-1-S runs 512,000 and 681,472. With the layer state in host memory, POLAR-1-M
at 46,656 atoms needs 9.0 GB on the card instead of 10.5 GB and takes about 1.6 s per force call instead of 0.7 s
with the state on the device. The idea of the barrier comes from ERStream (Yu, Chen and Zhong, arXiv:2611.37665v1,
Sec. II.A); what LoupMD took and what differs is in
[ERSTREAM_IDEAS.md](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/ERSTREAM_IDEAS.md).

For these models the wavefront is not used (the plain tiled order runs and the report says "tiled"), and every
barostat is refused.

### Fixed atoms and the centre of mass

Fixed atoms are held as in the whole-cell run. Two combinations are refused by name: a barostat with fixed atoms, since
the cell's scaling would move them, and `fixcm=True` with fixed atoms, which pin the frame already.

### Neighbour lists

Each tile keeps its list across steps. All lists are rebuilt once any atom has moved half the skin. When the cell
changes under a barostat, the strain since the lists were built takes part of the skin: they are rebuilt once an atom
has moved, beyond what the strain and a uniform shift explain, more than
(r<sub>list</sub> (1 − |F − I|) − r<sub>max</sub>) / 2, with F the cell's deformation since the build,
r<sub>max</sub> the model's cutoff and r<sub>list</sub> = r<sub>max</sub> + skin.

### Restarts

A restart records the capacity settings, and a resume uses the mode the run recorded. See [restarts](restart.md).

## Modes

`capacity="auto"` plans the run before the first step:

1. It sets up one probe tile of at most 4,096 atoms and measures the memory per atom and per neighbour edge.
2. It runs the whole cell when that fits in 90% of the free GPU memory, with room for the scratch buffers of a first
   call, and the neighbour list stays under 536,870,911 edges.
3. Otherwise it uses the largest tile size of 65,536, 49,152, 32,768, 24,576, 16,384, 12,288, 8,192, 6,144 or 4,096
   atoms whose state and workspace fit.
4. When the tiles' state does not fit on the GPU, parts of it move to pinned host memory, which the GPU reads and writes
   directly. First the tiles' neighbour lists go there (at most half of the available host memory); then the layers'
   outputs and gradients for the whole cell (lists and state together at most two thirds of it). The report's memory
   line names what moved.
5. From 2^20 atoms, two-layer models whose layer state fits neither the GPU nor that host share run the tiles in the
   wavefront order (see below). A two-layer model whose tiles fold the skip chain keeps its state on the GPU wherever
   it fits there, because the folded state is smaller and the call does less work; that beats both the host state
   and the wavefront.
6. A cell that fits in none of these ways at 4,096-atom tiles is refused before anything runs, with the memory it
   would need.

The free GPU memory is what other programs leave at that moment. Under WSL 2, CUDA's own figure leaves out most of what
Windows programs hold, so the engine asks NVML as well and takes the smaller of the two. The variables that tune the
tiled modes (`LOUP_TILE_*`, `LOUP_POLAR_CHUNK`) are listed in [environment](../reference/environment.md).

### Plain tiled and host state

In the plain tiled call every layer's output and its gradient are kept for the whole cell: on the GPU while they fit,
otherwise in pinned host memory (the host state). With OMAT-0 medium the host then holds about 5.6 GiB at 1,080,000
atoms and 22 GiB at 5,000,000, lists included.

### Wavefront

Two-layer models can run the tiles in the wavefront order. The tiles lie in layers along the first cell axis, and each
tile's first pass runs just before the first tile that needs its output; its last pass runs just after the last tile
that adds to it. Only a moving band of tiles is held, in a pool of rows on the GPU, or in pinned host memory when the
host pool is taken. The forces are those of the plain tiled call to float32 rounding.

`capacity="auto"` uses the wavefront from 2^20 atoms, when the plan has 12 or more layers of tiles along the first
axis and the layer state does not fit as above. `capacity="wavefront"` forces it. Forcing it on a model with three
layers (OMOL-0) raises an error; the auto mode uses the plain tiled call for such models.

### Folding the skip chain

On GPUs where the fold is on by default (such as the RTX 5060 Ti), a two-layer model's tiles fold the chain of matrix
products between its layers, in the plain order and in the wavefront, and with the state in host memory. Against the
same order without the fold, the gains on the RTX 5060 Ti were 6% (OMAT-0 medium) and 13% (MACE-MH-1) on the device,
4% and 15% in the wavefront, 2 to 3% and 17% with the host state, and 37% for MH-1 with the host pool. The folded and unfolded orders differ by about 2e-6 eV/A in the forces. Records are in
[large-cells-records.md](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/large-cells-records.md).

## In LAMMPS

The LAMMPS package runs the same tiled mode, and `capacity auto` is its default. The pair style takes
`capacity auto|whole|tiled|wavefront`, `receivers N` and `memory F`, which are the counterparts of `capacity`,
`receivers` and `memory_fraction`, and `run_style loupmd` runs the engine's tiled MD in the ensembles it supports. See
[LAMMPS](lammps.md) for the keywords, the fixes and the refusals.

## What is refused

- `CapacityConfig(state="host")`: not in this version.
- `capacity="whole"` on a cell that does not fit: the engine's out-of-memory error.
- `capacity="wavefront"` on a model with three layers: an error.
- Any barostat with fixed atoms, and `fixcm=True` with fixed atoms.
- A barostat with a dispersion term, and with MACE-POLAR-1.
- Integrators outside the list above in a host loop: NVE and Langevin only.

## Speed

Per atom and force call on the RTX 5060 Ti (OMAT-0 medium): 1.61 us for the whole cell, 1.81 to 1.82 us in tiles on
the device, 2.00 to 2.02 us with the lists and the layer state in host memory, and 2.11 to 2.20 us in the wavefront
order. A tiled step therefore costs 1.1 to 1.4 times the whole-cell call per atom.

The first call of a run builds the tiles' neighbour lists and tunes the GEMMs for the tile shapes: 1.8 s at 135,000
atoms, 3.6 to 3.9 s at 1,080,000 with the folded plan (7.9 s before the fold), and 79 s at 10,985,000 atoms. The plan
itself took 21.5 s at 10,985,000 atoms.
