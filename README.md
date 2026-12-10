# LoupMD

LoupMD runs molecular dynamics with pretrained [MACE](https://github.com/ACEsuit/mace) potentials on NVIDIA GPUs.
The model, the neighbour list and the integrator run in one C++/CUDA engine, and a whole MD step is replayed as a
CUDA graph. The Python package loads a model by label, exports it to the engine's format, checks it against PyTorch
MACE, and writes the trajectory and a report. The runtime needs no PyTorch and no CUDA compiler.

```python
import loupmd as lm

result = lm.md("structure.cif", model="omat0-medium", temperature_K=300, steps=10_000, output="run")
print(result.summary)
```

The same run from the command line:

```bash
loupmd md structure.cif --model omat0-medium --temperature 300 --steps 10000
```

## Install

```bash
pip install "loupmd[export]"    # the engine, and PyTorch and MACE to export a model the first time it runs
loupmd doctor                   # checks the GPU, the driver, the libraries and the model files
```

It needs Linux x86_64 (glibc 2.28 or newer) or WSL2, an NVIDIA GPU of compute capability 8.0 or newer with a driver
for CUDA 13, and Python 3.10 or newer. The [install guide](https://fzwingel-ubt.github.io/LoupMD/install/) has the
details.

## What it does

- NVT, NVE and NPT molecular dynamics on the GPU. The integrators follow LAMMPS's fixes (`fix nve`, `fix langevin`,
  `fix temp/csvr`, `fix nvt`, `fix npt` and others), not ASE's equations
  ([integrators](https://fzwingel-ubt.github.io/LoupMD/reference/integrators/)).
- Relaxation of positions and of the cell, Monte Carlo swaps and displacements, quenches of a finished run.
- Cells too large for the GPU, split into tiles.
- The D3 dispersion correction.
- An ASE calculator and drop-in ASE classes, and LAMMPS: `pair_style loupmd`, `pair_style loupmd/kk` and
  `run_style loupmd` in the package ML-LOUPMD of the repository's `lammps/` folder (GPL-2.0, built into LAMMPS, not
  in the wheel; [its guide](https://fzwingel-ubt.github.io/LoupMD/guide/lammps/)).
- LoupGYM (`loupgym`): fine-tuning of foundation MACE models and distillation of compact MD students.

The [documentation](https://fzwingel-ubt.github.io/LoupMD/) has the guides, the command-line and Python reference
and "Coming from FastMACE". Its sources are in `docs/` of the repository and build with `mkdocs build --strict`.
The runnable examples are in `examples/`. The [changelog](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/CHANGELOG.md)
lists what each version brought, and the [releases](https://github.com/FZWINGEL-UBT/LoupMD/releases) hold each
version's files with their checksums.

## Licence

LoupMD's own code is MIT-licensed (`LICENSE`). The engine's thermostats and barostats follow LAMMPS's fixes and
are GPL-2.0-only, as LAMMPS is; the code that follows ASE is LGPL-2.1-or-later, as ASE is: the optimisers and the
engine's minimiser. The compiled engine library (`libloupmd.so`) contains them and is distributed under GPL-2.0-only
as a whole; its source is the repository at the release's tag. The tensor-core GEMM kernels compiled from CUTLASS headers are BSD-3-Clause. `NOTICE.md`
lists every file of each, the origins of the data, and the licences of the run-time dependencies. Each MACE model
keeps its own licence, which `loupmd models` prints. The LAMMPS package in `lammps/` is GPL-2.0, as LAMMPS is
(`lammps/LICENSE`); it is not part of the wheel.
