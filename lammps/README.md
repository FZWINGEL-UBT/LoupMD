# LoupMD in LAMMPS

MACE models in LAMMPS through the LoupMD engine, on one CUDA GPU. The package `ML-LOUPMD` adds `pair_style loupmd`,
`pair_style loupmd/kk` and `run_style loupmd`.

Install, input decks, the keywords, the list of fixes the engine takes over and the ones it refuses, and the tiled
cells are on the documentation site: https://fzwingel-ubt.github.io/LoupMD/guide/lammps/

```
# the engine library and a model bundle (.loup) for your elements, in the LoupMD checkout and with pip
make -j4 CUDA_ARCH=sm_120                      # libloupmd.so
pip install "loupmd[export]"
python -m loupmd.export --model mace-omat-0-medium.model --elements 8,22,38 --output omat_O_Ti_Sr.loup

# LAMMPS with the package
lammps/install.sh /path/to/lammps
cmake -S /path/to/lammps/cmake -B build -D PKG_ML-LOUPMD=ON -D LOUPMD_ROOT=/path/to/LoupMD
cmake --build build -j 8
```

The files in `lammps/` are built into LAMMPS and are distributed under the GNU General Public License version 2,
as LAMMPS is (`lammps/LICENSE`; the owner's decision of 19 November 2026). `libloupmd.so` is GPL-2.0-only too (its
integrators follow LAMMPS; `NOTICE.md`) and is linked through its C interface (`include/loupmd.h`).
