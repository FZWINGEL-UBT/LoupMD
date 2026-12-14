# LoupMD

LoupMD runs molecular dynamics with pretrained [MACE](https://github.com/ACEsuit/mace) potentials on NVIDIA CUDA and
AMD ROCm/HIP GPUs.
The model, the neighbour list and the integrator run in one single-source C++/GPU engine, and a whole MD step is
replayed as a GPU graph. The Python package loads a model by label, exports it to the engine's format, checks it
against PyTorch MACE, and writes the trajectory and a report. The runtime needs no PyTorch and no GPU compiler.

```python
import loupmd as lm

result = lm.md("structure.cif", model="omat0-medium", temperature_K=300, steps=10_000, output="run")
print(result.summary)
```

The same run from the command line:

```bash
loupmd md structure.cif --model omat0-medium --temperature 300 --steps 10000
```

## What it does

- NVT, NVE and NPT molecular dynamics on the GPU (equations following LAMMPS's fixes; ASE drop-in classes available).
- Relaxation of positions and of the cell (ASE's LBFGS and FIRE, and its `FrechetCellFilter`).
- Monte Carlo swaps, transmutations and displacements between MD steps.
- Cells too large for the GPU, split into tiles.
- The D3 dispersion correction, with a choice of damping, three-body term and long-range sum.
- An ASE calculator and drop-in ASE MD and optimiser classes.
- LAMMPS: `pair_style loupmd`, `pair_style loupmd/kk` and `run_style loupmd`, in the package ML-LOUPMD of the
  repository's `lammps/` folder (GPL-2.0, built into LAMMPS, not in the wheel;
  [its guide](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/lammps/README.md)).

Every model runs in float32 on the engine. Before a run LoupMD can compare energies, forces and stress with PyTorch
MACE in float64 on rattled copies of your structure (`check="gate"`, `loupmd validate`): the gate allows three
times the error of float32 MACE.

## Install

```bash
pip install "loupmd[export]"    # the engine, and PyTorch and MACE to export a model the first time it runs
pip install "loupmd[gym]"       # optional companion training package (loupgym, separate repo FZWINGEL-UBT/LoupGYM)
loupmd doctor                   # checks the GPU, the driver, the libraries and the model files
```

`pip install loupmd` alone installs the engine without PyTorch; it runs models that are already exported.
Starting with `0.0.9`, companion training (`loupgym finetune`, `loupgym distill`) is distributed separately in
[FZWINGEL-UBT/LoupGYM](https://github.com/FZWINGEL-UBT/LoupGYM) (`pip install loupgym` or `pip install "loupmd[gym]"`).

It needs Linux x86_64 (glibc 2.28 or newer) or WSL2, an NVIDIA GPU of compute capability 8.0 or newer with a
driver for CUDA 13 (or an AMD GPU with ROCm 7.2+, see below), and Python 3.10 or newer. The
[install guide](https://fzwingel-ubt.github.io/LoupMD/install/) has the details.

### AMD ROCm / HIP

Starting with `0.0.9`, the `loupmd` `manylinux_2_28` wheel ships prebuilt AMD ROCm/HIP engine binaries
(`loupmd/_lib/hip/libloupmd.so`) alongside the NVIDIA CUDA binary (`loupmd/_lib/libloupmd.so`), targeting `gfx90a`
(MI200), `gfx942` (MI300), and `gfx1100` (RDNA3). LoupMD automatically selects the ROCm/HIP binary when an AMD GPU
is detected (override with `LOUP_GPU=hip|rocm|cuda`, `LOUP_ARCH`, or `LOUP_LIB`), and also supports source builds
(`tools/build_hip.sh` / `make GPU=hip`), `amd-smi` / `rocm-smi` discovery, `loupmd doctor` ROCm checks, `hipcc`
kernel plugins, and LAMMPS `ML-LOUPMD` / Kokkos-HIP. The HIP backend is **compiled and linked with ROCm 7.2.4 with
zero undefined symbols; AMD GPU hardware validation is pending** (see `docs/guide/rocm.md`).

The MACE gates (OMAT-0 medium and small, OFF23 medium, MH-1, MACE-POLAR-1-M against MACE float64) pass on every
supported NVIDIA compute capability (8.0, 8.6, 8.9, 9.0, 10.0 and 12.0; see `docs/validation/` in the repository for
the per-release records). Each GPU's defaults come from a screen on it. Use the latest release (`0.0.10`): the 0.0.6
wheel crashes on A100s, and `loupgym` fine-tuning does not load from the 0.0.7 wheel (split into the standalone
`loupgym` package starting with 0.0.9).

## Documentation

The documentation is at <https://fzwingel-ubt.github.io/LoupMD/>: install, quickstart, guides, the command-line
and Python reference, and "Coming from FastMACE". Its sources are in `docs/` of the
[repository](https://github.com/FZWINGEL-UBT/LoupMD) and build with `mkdocs build --strict`
(`pip install -e ".[docs]"`). The runnable examples are in `examples/`.

## Licence

LoupMD's own code is MIT-licensed (`LICENSE`). The engine's thermostats and barostats follow LAMMPS's fixes and
are GPL-2.0-only, as LAMMPS is; the code that follows ASE is LGPL-2.1-or-later, as ASE is: the optimisers and the
engine's minimiser. The compiled engine library (`libloupmd.so`) contains them and is distributed under GPL-2.0-only
as a whole; its source is the repository at the release's tag. The tensor-core GEMM kernels compiled from CUTLASS
headers are BSD-3-Clause. `NOTICE.md` lists every file of each, the origins of the data, and the licences of the
run-time dependencies. Each MACE model keeps its own licence, which `loupmd models` prints. The LAMMPS package in
`lammps/` is GPL-2.0, as LAMMPS is (`lammps/LICENSE`); it is not part of the wheel.
