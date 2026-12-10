# LAMMPS records (measured before LoupMD 0.0.7)

Repository record, not part of the site. The numbers were measured on 19 and 20 November 2026, before LoupMD 0.0.7
changed the engine's integrators to LAMMPS's equations and before 0.0.8 changed the wavefront and host-memory modes.
They are kept for history; re-measure before quoting them for the current release. The current page is
[LAMMPS](../guide/lammps.md) (on the site).

Hardware: RTX 5060 Ti under WSL 2. MACE-OMAT-0 medium unless stated.

## Speed, SrTiO3 (19 November 2026)

From the benchmark inputs, 100 warm-up and 256 measured steps, two runs each. Milliseconds per step, Langevin at 300 K.

| | 5,000 atoms | 320 atoms |
|---|---|---|
| `run_style loupmd` | 7.84 - 7.86 | 0.61 - 0.63 |
| `pair_style loupmd` | 8.20 | 0.86 - 0.90 |
| `pair_style loupmd/kk` | 8.14 - 8.19 | 0.97 - 1.03 |
| Symmetrix `symmetrix/mace/foundation/float32/kk` (same LAMMPS version, same job) | 13.47 - 13.54 | 1.55 - 1.59 |

With `pair_style loupmd` a step is the engine's force pass plus about 0.2 ms: the start of the engine's step on an
idle GPU, which the engine's own loop hides by queueing ahead, and LAMMPS's own CPU work (another 0.2 ms at 5,000
atoms). `run_style loupmd` avoids both.

Under WSL 2 every blocking exchange between host and GPU costs 0.1 - 0.2 ms, and LAMMPS-Kokkos makes several per step:
with a zero-strength Lennard-Jones potential on 648 atoms it takes 2.4 ms per step by itself. That is why
`loupmd/kk` trails the plain style there. On native Linux the Kokkos style has not been measured.

## Ensembles of the fixes (rattled SrTiO3 cells, 300 K, 1 fs, 2,000 steps after 200, thermo every 1,000)

Two runs each with fresh GEMM plans; ms per step.

| atoms | input | the Python package's own loop | `run_style loupmd` | LAMMPS integrates (`pair_style loupmd`) |
|---|---|---|---|---|
| 320 | `fix nvt` | 0.647, 0.647 | 0.651, 0.647 | 0.810, 0.837 |
| 320 | `fix npt iso` | 0.795, 0.780 | 0.783, 0.792 | 1.309, 1.287 |
| 320 | `fix nve` + `fix langevin` | 0.580, 0.573 | 0.594, 0.578 | 0.795, 0.801 |
| 1,080 | `fix nvt` | 1.748, 1.751 | 1.775, 1.761 | 1.969, 2.007 |
| 1,080 | `fix npt iso` | 1.847, 1.863 | 1.844, 1.847 | 2.630, 2.643 |
| 1,080 | `fix nve` + `fix langevin` | 1.718, 1.711 | 1.718, 1.716 | 1.986, 2.032 |
| 5,000 | `fix nvt` | 7.689, 7.678 | 7.743, 7.729 | 8.069, 8.083 |
| 5,000 | `fix npt iso` | 7.687, 7.666 | 7.674, 7.663 | 8.891, 8.861 |
| 5,000 | `fix nve` + `fix langevin` | 7.659, 7.676 | 7.663, 7.677 | 8.192, 8.166 |

The run style was within 1% of the package's own loop in every row; LAMMPS integrating itself took 1.04 to 1.27 times
as long with `fix nvt` and 1.16 to 1.65 times with `fix npt`.

## Cells larger than the GPU, MACE-MH-1 on SrTiO3 (20 November 2026)

100 warm-up and 200 measured NVE steps, `capacity auto`, milliseconds per step. Whole, the two cells need 24.7 and
47.8 GiB; under LAMMPS they used to run out of memory.

| atoms | tiles | Python package | `pair_style loupmd` | `run_style loupmd` | `pair_style loupmd/kk` |
|---:|---|---:|---:|---:|---:|
| 50,820 | 8 of at most 12,288 | 420 | 418 | 423 | 425 |
| 98,415 | 27 of at most 8,192 | 836 | 830 | 838 | 845 |

`loupmd/kk` with `-pk kokkos newton on neigh half`: LAMMPS-Kokkos's default full lists refuse `newton on`.

Further tiled results from the same records: MACE-OMAT-0 medium on 320,000 atoms (8 tiles of 65,536) took 537 ms per
step under the run style and 513 in the Python package, over 40 measured steps; the difference is the block's two
output steps (thermo every 10 steps made the run style 8% slower than every 200). Under `fix npt` through the pair
style the tile lists stayed across the box's changes: 412 and 413 ms per step on the 50,820 atoms, against 410 and
413 at a fixed cell with the virial in every step (before the lists were kept: 491 against 424).

Accuracy of tiles against the whole cell: on 5,760 atoms of SrTiO3 with MACE-OMAT-0 medium in 12 tiles of 600 atoms,
the energy was within 1e-8 eV/atom and the forces within 3.2e-6 eV/A of the whole call over the test runs (both without
the hybrid GEMMs).

## Fixes run by run_style loupmd (19 November 2026)

`nve`, `nvt`, `npt`, `nph`, `langevin`, `temp/csvr`, `temp/berendsen`, `press/berendsen`, `setforce`, `spring/self`,
`momentum`, `recenter`, `addforce`, `deform`, `nve/limit`, `viscous`, `shake`, `rattle`, `rigid/nve/small`,
`rigid/nvt/small`, `box/relax` with `minimize`, `hybrid/overlay`, all with the pair styles. `fix press/berendsen`
needs the material's `modulus`: LAMMPS's default of 10 bar makes a solid's box explode.

## Still open

- The speed and tiled numbers above predate the 0.0.7 integrator change and the 0.0.8 wavefront changes; re-measure.
- The Kokkos style has not been measured on native Linux.
