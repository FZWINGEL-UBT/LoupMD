# Release verification: 0.0.5

The release is version 0.0.5. The owner asked for it on 3 December 2026 (`PLAN.md` O54): "Can you now merge and push
and make this release 0.0.5 and tell me the command to upload to pypi?", after the fix of `loupgym finetune`'s energy
conservation. On the checks of that fix: "We just dont want to have to repair from now on no? Still keep it in so
that we can fix our models": the release checks that a new fine-tune needs no repair; `loupgym repair` stays in the
package with its CPU tests. The first wheel's fast tier then failed the full-cell MTK test in a new environment with
ASE 3.30 (below); the owner: "fold it into 0.0.5 and rebuild. Can we maybe build the wheels faster somehow?"

The wheels were run on one machine: an NVIDIA GeForce RTX 5060 Ti (compute capability 12.0, 16 GB) in WSL 2 (Ubuntu)
on Windows 11. The CPU suite ran on the workstation leto. The students' A100 and H200 numbers in `CHANGELOG.md` come
from builds of the same sources on Colab and Modal, not from the wheel.

- Date: 3 December 2026.
- Code: `release/v1` at `8e20059`, the commit tagged `v0.0.5`. Since `v0.0.4` (`f1d1226`, 29 commits) it carries:
  - the record of 0.0.4 and the documentation brought up to it (`b9fcc33`, `2bea6db`, `4a55124`);
  - `loupgym distill`'s close-contact frames and per-pair ZBL radii (`d9e1191`, merged in `00f7679`) and their
    documents (`a8a4be1`, `a2e3ece`);
  - the students' launch settings and kernels for compute capability 9.0 and 8.0 (`aaf8e9f`, `ilmlip p35` to `p45`,
    `p44b`) and the H200 and A100 rounds' records;
  - the fix of `loupgym finetune`'s energy conservation (`29481c5`, `044d844`, `24bc93f`);
  - the version, the changelog and the documentation (`5d81bd2`);
  - the full-cell MTK barostat chain with ASE 3.30's 6 degrees of freedom, and the faster release build (`8e20059`).
  `CHANGELOG.md` lists them for users.
- After the tag, documents only: this record.
- Wheel: built from `8e20059` by `tools/release/make_release.sh`. Its library has SHA-256 `40b52ec72c54d352...`.

## The fix

`loupgym finetune`'s CUDA trainer in 0.0.4 also trained the rows of `L0.first_C0_*` that weigh the layer-0 radial
chain's constant column. That column is 1.0 up to and at the cutoff; exports leave those rows at zero and the library
drops the column when they are. A fine-tune with them nonzero has an energy that jumps when a pair crosses `r_max`,
which forces cannot see: its NVE runs heat up at a rate that does not depend on the timestep. A colleague's LAMMPS
runs of an OFF24-medium fine-tune on 6,480 atoms of `n3tbu` showed it; LoupMD's own engine reproduced it, and matches
the float64 reference of `loupmd/export/ref_generic.py` (forces by autograd) to 0.02 meV/A, so the engine is right
and the model is discontinuous.

- `29481c5`: the trainer keeps those rows at their pretrained values (gradient zeroed before the norm, values and EMA
  copied back from the anchor after each step); `loupgym repair` (report, or write a copy with the rows zeroed); the
  library warns when it loads a bundle that has them.
- `044d844`: `loupgym repair` on a missing file is an input error, not a traceback.

Drift of the total energy over 10 ps (linear fit), 6,480 atoms of `n3tbu`, float64 velocity Verlet over LoupMD's
energies and forces, 300 K start, on the branch's library:

| Model | 0.5 fs | 0.25 fs |
| --- | ---: | ---: |
| Foundation OFF24-medium | -0.50 meV/ps | -0.01 meV/ps |
| 0.0.4 fine-tune | +54.8 meV/ps | +54.7 meV/ps |
| The same, after `loupgym repair` | -0.13 meV/ps | |
| Fine-tune with the fixed trainer, same data and settings | -0.26 meV/ps | +0.06 meV/ps |

(The figures in `CHANGELOG.md` are of the first 2 ps, where the 0.0.4 fine-tune heats fastest.) The fixed fine-tune's
test errors: force 15.66 meV/A (15.61 with 0.0.4's trainer, 32.72 zero-shot), energy 0.45 meV/atom (0.35 with 0.0.4's
trainer, 0.50 zero-shot): the bias rows had bought 0.1 meV/atom of energy error with a step at the cutoff.

## The MTK barostat and ASE 3.30

The first wheel (of `5d81bd2`) failed one test of its fast tier, in a new environment that pip filled with ASE
3.30.0: `test_mtk_gpu.py::test_the_engine_takes_ase_s_steps[full-cell]`, the volume 1.7e-3 from ASE's `MTKNPT` after
200 steps where the bound is 1e-5. The same library passed it with ASE 3.27.0. ASE 3.30 changed `MTKBarostat`: the
full cell's Nose-Hoover chain counts the symmetric cell momentum's 6 degrees of freedom (first chain mass, first
link's force, its energy in the conserved quantity), where ASE 3.27 to 3.29 counted 9 (marked `TODO` in 3.27). The
isotropic barostat is the same in all of them. `8e20059` gives the engine ASE 3.30's count, and the test's full-cell
case needs ASE 3.30 (with an older ASE it is skipped, with the reason). The engine and ASE 3.30 then agree; with ASE
3.27 the other five cases pass and the full-cell one is skipped.

## Summary

The results are those of the released wheel, `8e20059`.

| Check | Command | Result |
| --- | --- | --- |
| CPU suite | `pytest -q tests/cpu` on leto, `git archive` of `8e20059` | 801 passed, 5 skipped |
| Documentation site | `mkdocs build --strict`, `git archive` of `8e20059` | built |
| Release build | `tools/release/make_release.sh` | wheel and source tarball of `8e20059` built in the container in 1,067 s; six compute capabilities for all four libraries; 89.6 MB, under PyPI's limit; `twine check --strict` passed; nothing uploaded |
| The 0.0.5 wheel with its export extra | `pip install "<wheel>[export]"` into a new environment, `loupmd doctor`, `loupmd bench --quick --model omat0-medium`, `loupmd md --check gate` | doctor 9 checks, none failed, no warning; bench status ok; MD gate passed |
| `loupgym` from the wheel | the three training libraries through `loupgym`'s lookups; `loupgym finetune` end to end; `loupgym repair` on its bundle; NVE of that bundle | all three load; the fine-tune ran and verified; no step at the cutoff; drift +4.2 meV/ps at 0.5 fs, +0.29 at 0.25 fs over 2 ps |
| Gates from the wheel's package | `loupmd validate`, its exporter writing the bundles | 2 of 2 passed (MACE-OMAT-0 medium oxide, OFF23-S organic) |
| GPU, fast tier on the wheel's library | `pytest -q tests/gpu -m fast` with `LOUP_LIB` set to the installed library, one file at a time, ASE 3.30 | 372 passed, 77 skipped, none failed |

## The release build

In `dist/release-0.0.5-8e20059e1ecb/` on the build machine:

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `loupmd-0.0.5-py3-none-manylinux_2_28_x86_64.whl` | 89,624,948 | `fc1f0e4a812d4e5e705a0ac4b6f43b1cee0ad1a47ce286c38ffe6e459c134cf5` |
| `loupmd-0.0.5-src.tar.gz` (`git archive` of the commit) | 4,250,090 | `85a3f532595fe501627c45dd83babc77f9a8017b16e342c4f1490392488d08c0` |

- The build image is the one of 0.0.1 to 0.0.4 (`tools/release/Dockerfile.wheel`: CUDA 13.3.1 on Rocky Linux 8,
  gcc-toolset-13; nvcc 13.3.73, g++ 13.3.1, glibc 2.28).
- Build time: 1,043 s for the four libraries, 1,067 s in all. The first wheel (of `5d81bd2`) took 1,922 s for the
  engine library and 972 s for the training libraries, one after the other, with four `make` jobs and one nvcc thread
  per file. `8e20059` compiles each file's six architectures in parallel (nvcc's `--threads`, `WHEEL_THREADS` in the
  `Makefile`, default 0), runs six `make` jobs, and builds the engine and the training libraries in one `make`, so
  their long files compile side by side: 2.7 times faster on the 24-thread build machine. The training libraries
  came out with the same sizes as the first wheel's; `libloupmd.so` is 59,942,216 bytes (59,942,208), its integrator
  changed.
- `libloupmd.so` (SHA-256 `40b52ec72c54d352c7274847d13137dfcfce9c7972449d7cde52cc084e5952f2`) holds 18 ELF images
  for each of compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0. `loupgym/_lib` holds `libloupstrain.so` (one ELF
  image per compute capability), `libloup_lrsk_full_train_v3.so` (two) and `libloupmd_ft.so` (five), for the same six.
- `libloupmd.so` asks for symbol versions up to `GLIBC_2.27`, `GLIBCXX_3.4.22` and `CXXABI_1.3.11`; the training
  libraries up to `GLIBC_2.27`, `GLIBCXX_3.4.21` and `CXXABI_1.3.9`. All are within `manylinux_2_28`.
- The wheel has 190 files, all of the required ones, none outside the two packages; 12 training recipes and 61
  `loupgym` modules.
- The first wheel's files are in `dist/release-0.0.5-5d81bd2a6d15/` (wheel SHA-256 `6dd97b7aa284d1a4...`); they were
  not published.

## The 0.0.5 wheel

The wheel was installed with its export extra into a new virtual environment (Python 3.12.3; torch 2.15.0+cu132 and
ASE 3.30.0 came with it), with an empty cache and no `LOUP_LIB`, so every check ran the installed `libloupmd.so`.

- `loupmd` and `loupgym`: 0.0.5, both from the environment's `site-packages`; the four libraries with the sizes and
  sums of the build; `loupgym`'s three training libraries load.
- `loupmd doctor`: 9 checks, none failed, no warning. Library `0.0.5+0523b967d7c02d31`, driver 621.14, the `sm_120`
  GEMM cubin, 18 of 18 released model files with matching hashes.
- `loupmd bench --quick --model omat0-medium`: SrTiO3 6x6x6 (1,080 atoms), status ok, 296 K, no dangerous step. The
  desktop card serves correctness checks only, so its step times are not results.
- `loupmd md --check gate` (NbCl5, MACE-OMAT-0 medium): passed, worst ratios energy 0.61, force 1.14, stress 0.72 of
  the 3 allowed.

### Gates from the wheel's package

`loupmd validate` with the cells the release's gates use, its exporter writing the bundles; MACE references computed
in the run. Worst ratios of the three allowed, energy / force / stress:

| Model, set | Result |
| --- | --- |
| MACE-OMAT-0 medium, oxide (NbCl5, three convolution variants) | 0.60 / 2.02 / 1.78 |
| MACE-OFF23-S, organic | 0.00 / 0.67 / 2.75 |

Both passed. The organic set's largest stress ratio read 2.62 in the first wheel's run; the MACE float32 yardstick is
computed again in each run.

### `loupgym` from the wheel

`loupgym finetune --model off24-medium` on the `n3tbu_v1` frames that reproduced the drift (`--strategy full`,
50 epochs, the CUDA backend), from the wheel's `libloupmd_ft.so`: trained and verified; test force error 15.66 meV/A
(32.72 zero-shot), energy 0.45 meV/atom (0.50 zero-shot). `loupgym repair` on the bundle it wrote: no step at the
cutoff (largest bias weight 0). NVE of that bundle on 6,480 atoms from the wheel's engine: +4.17 meV/ps at 0.5 fs
(4,000 steps), +0.29 meV/ps at 0.25 fs (8,000 steps).

### GPU test tier

With `LOUP_LIB` set to the installed library and the models in `LOUPMD_MODELS`, one file at a time, fast tier
(`-m fast`): 372 passed, 77 skipped, none failed.

- The skips: the LAMMPS tests (44, no `LOUPMD_LMP`), the teacher-table test of `loupgym`'s distillation, and 32 D3
  cases: the new environment has no D3 reference packages (`dftd3`, `torch_dftd`). `test_d3.py` on the first wheel's
  library from an environment that has them: 46 passed, 7 skipped (NbCl5_R2SCAN.cif not on the run's path, as in
  0.0.4's run); `8e20059` does not change the D3 code.
- `test_mtk_gpu.py` with ASE 3.27.0 against the wheel's library: 5 passed, the full-cell case skipped with its reason.

## The release from PyPI

The owner uploaded the wheel to PyPI on 3 December 2026 (15:18 UTC). PyPI's `loupmd` 0.0.5 lists one file,
`loupmd-0.0.5-py3-none-manylinux_2_28_x86_64.whl`, 89,624,948 bytes, SHA-256 `fc1f0e4a812d4e5e...`: the wheel of
the release build above, and the file `pip download loupmd==0.0.5` fetched had the same sum. `pip install
"loupmd[export]==0.0.5"` by name into a new virtual environment (Python 3.12.3, ASE 3.30.0), with an empty cache:
`loupmd` and `loupgym` 0.0.5; `loupmd doctor` 9 checks, none failed, no warning; `loupmd md --check gate` (NbCl5,
MACE-OMAT-0 medium) passed, worst ratios energy 0.61, force 1.21, stress 0.57 of the 3 allowed.

## Not checked

- The wheel on any GPU but the RTX 5060 Ti. The workstations' GPUs were in use by other jobs while the release was
  checked. The code for compute capability 8.0, 8.6, 8.9, 9.0 and 10.0 was compiled from the same sources and not run
  from the wheel.
- The full GPU tier, the LAMMPS tests (`LOUPMD_LMP`), the acceptance tier, the quickstart, the gates of MH-1 and
  POLAR-1-S, and `loupmd build-kernels` from the wheel.
- `loupgym distill` end to end from the wheel.
- Timings: the step times in `CHANGELOG.md` are the branches' measurements.
