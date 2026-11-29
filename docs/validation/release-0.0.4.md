# Release verification: 0.0.4

The release is version 0.0.4. The owner asked for it on 29 November 2026 (`PLAN.md` O46): "I started docker desktop
go ahead and push and set it as a new release as 0.0.4 then go ahead and tell me the command to upload to pypi".
Before that, the same day: "loupgym should ship in the wheel" (O45). The first wheel was too large for PyPI, and the
owner asked to "try to compress more"; the released wheel is the second one (below).

The wheels were run on one machine: an NVIDIA GeForce RTX 5060 Ti (compute capability 12.0, 16 GB) in WSL 2
(Ubuntu) on Windows 11. The CPU suite ran on the workstation leto. The A100 numbers in `CHANGELOG.md` come from
builds of the same sources on Colab A100-SXM4-40GB VMs (`plans/ilmlip-a100-h100-kernels.md`,
`STATUS_AND_PROFILE.md` §9), not from the wheel.

- Date: 29 November 2026.
- Code: `release/v1` at `f1d1226`, the commit tagged `v0.0.4`. Since `v0.0.3` (`6d5e5d8`, 160 commits) it carries:
  - the record of 0.0.3 (`199b651`);
  - the Loup-S distillation work and the `loupgym` training package: the fast CUDA training engine, the stage 0 and
    distillation records, the pull request of `Nilsgoe/loup-s-distillation-ideas` (`3acfc08`), the training stack
    moved into `loupgym` and `src/train/{mace_ft,lrsk,strain}` (`651ab60`), pure-CUDA foundation MACE fine-tuning
    (`e2ced5c`), the merge of `loup-s-train-engine` (`7d614c5`) and its documentation (`311e01f`);
  - the students' built-in D3(BJ) terms, Options B, C and D (`efdf7c2`, `481ab42`, `a905fa9`);
  - the students' A100 / H100 kernels and launch settings (35 commits, `ilmlip p1` to `p33`) and their record
    (`0aa4bcf`);
  - the MD loop's graph-reuse fix (`06746d9`) and its record (`4143617`);
  - `loupgym` in the wheel with its training libraries (`967a326`);
  - the version, the changelog and the documentation (`8ee53a7`);
  - the second round of water students, documents only (`1294c9e`);
  - the wheel's device code compressed for size, and a build that refuses a wheel above PyPI's limit (`f1d1226`).
  `CHANGELOG.md` lists them for users.
- After the tag, documents only: water_zG as the benchmarks' water student (`b9fcc33`, O48), the documentation
  brought up to 0.0.4 (`2bea6db`, O49: the testing switches, the water student's replacement, the students' A100
  numbers, the compressed wheel in `CHANGELOG.md`) and this record. The documentation site is built from them.
- Wheel: built from `f1d1226` by `tools/release/make_release.sh`. Its library has SHA-256 `47cb8cbf1bf90c7e...`.

## Two wheels

The first wheel, of `8ee53a7`, was 126,562,779 bytes: above PyPI's limit of 100 MB per file. Its `libloupmd.so` had
grown from 0.0.3's 62.8 MB to 159.9 MB, and `loupgym`'s three training libraries added 51 MB to the wheel. The
growth is the students' kernels: `src/ilmlip.cu` is 54.8 MB of device code for one compute capability (1,315
kernels, most of them the instances of the edge kernels for the students' channel forms), three quarters of the
library's code.

`f1d1226` compresses the wheel's device code for size (`WHEEL_COMPRESS` in the `Makefile`, nvcc's
`--compress-mode=size`; drivers from CUDA 12.4 on read it, and the wheel's CUDA 13 runtime needs a later one) and
changes nothing else that goes into the wheel: `8ee53a7` and `f1d1226` differ in the `Makefile`, the release scripts
and documents. The wheel became 89,362,142 bytes:

| File in the wheel | Size, `8ee53a7` | In the wheel, `8ee53a7` | Size, `f1d1226` | In the wheel, `f1d1226` |
| --- | ---: | ---: | ---: | ---: |
| `loupmd/_lib/libloupmd.so` | 159,852,360 | 74.1 MB | 59,631,432 | 50.8 MB |
| `loupgym/_lib/libloupstrain.so` | 42,352,920 | 36.9 MB | 33,558,808 | 28.1 MB |
| `loupgym/_lib/libloupmd_ft.so` | 28,663,504 | 7.2 MB | 5,095,120 | 4.2 MB |
| `loupgym/_lib/libloup_lrsk_full_train_v3.so` | 28,891,552 | 6.8 MB | 5,077,408 | 4.7 MB |
| the wheel | | 126.6 MB | | 89.4 MB |

Every check below ran on both wheels; the results are those of the released one, `f1d1226`, unless said otherwise.

## Summary

| Check | Command | Result |
| --- | --- | --- |
| CPU suite | `pytest -q tests/cpu` on leto, `git archive` of `8ee53a7` | 776 passed, 5 skipped (the later commits change the `Makefile`, the release scripts and documents, which no CPU test reads) |
| Documentation site | `mkdocs build --strict`, `git archive` of the commit that adds this record | built |
| Release build | `tools/release/make_release.sh` | wheel and source tarball of `f1d1226` built in the container; six compute capabilities for all four libraries; 89.4 MB, under PyPI's limit; `twine check --strict` passed; nothing uploaded |
| The 0.0.4 wheel with its export extra | `pip install "<wheel>[export]"`, then `loupmd models --download`, `loupmd doctor`, `loupmd bench --quick` from an empty cache, `loupmd md --check gate`, the quickstart | all ran; doctor 9 checks, none failed; MD gate passed |
| `loupgym` from the wheel | the three training libraries through `loupgym`'s own lookups | all three load |
| Gates from the wheel's package | `loupmd validate`, its exporter writing the bundles | 8 of 8 passed (MACE-OMAT-0 medium, MH-1, POLAR-1-S, OFF23-S) |
| Distilled students from the wheel | the A100 screens' gate and MD runs of the four benchmark students | gate 11 of 11 frames passed; 8 of 8 MD runs finite and passed |
| GPU, fast tier on the wheel's library | `pytest -q tests/gpu -m fast` with `LOUP_LIB` set to the installed library, one file at a time | 396 passed, 52 skipped, 1 failed: the long-range memory prediction, 5.45% from a measurement that other programs move; passed in three more runs |
| GPU, full tier on the wheel's library | `pytest -q tests/gpu -m full`, the same library | 60 passed, 21 skipped (LAMMPS), none failed |

## The release build

In `dist/release-0.0.4-f1d122647617/` on the build machine:

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `loupmd-0.0.4-py3-none-manylinux_2_28_x86_64.whl` | 89,362,142 | `3499292ee4623fb8204c65681918ff0b60d26f8a10966b60ad9ed946832fe0ef` |
| `loupmd-0.0.4-src.tar.gz` (`git archive` of the commit) | 4,173,919 | `d8f6d9a121ef5f8ee663fa33289e478998e26c8c09f7c67bb31c5731695c79aa` |

- The build image is the one of 0.0.1 to 0.0.3 (`tools/release/Dockerfile.wheel`: CUDA 13.3.1 on Rocky Linux 8,
  gcc-toolset-13; nvcc 13.3.73, g++ 13.3.1, glibc 2.28). The engine library took 1,906 s and the training libraries
  1,044 s.
- `libloupmd.so` holds 18 ELF images for each of compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0; 0.0.3's held
  16. `loupgym/_lib` holds `libloupstrain.so` (one ELF image per compute capability), `libloup_lrsk_full_train_v3.so`
  (two) and `libloupmd_ft.so` (five), for the same six.
- `libloupmd.so` asks for symbol versions up to `GLIBC_2.27`, `GLIBCXX_3.4.22` and `CXXABI_1.3.11`; the training
  libraries up to `GLIBC_2.27`, `GLIBCXX_3.4.21` and `CXXABI_1.3.9`. All are within `manylinux_2_28`. They need
  `libcudart.so.13` and `libcublas.so.13` (the engine also `libcublasLt.so.13`) from the pinned NVIDIA wheels.
- The wheel has 187 files, all of the required ones, none outside the two packages; 12 training recipes and 58
  `loupgym` modules.
- The first wheel's files are in `dist/release-0.0.4-8ee53a7f5cbf/` (wheel SHA-256 `6f9f25c1db57ac66...`); they were
  not published.

## The 0.0.4 wheel

The wheel was installed with its export extra into a new virtual environment (Python 3.12.3; torch 2.15.0+cu132,
mace-torch 0.3.17, e3nn 0.4.4, cuequivariance 0.12.0 came with it), with an empty cache and no `LOUP_LIB`, so every
check ran the installed `libloupmd.so` (SHA-256 `47cb8cbf1bf90c7e...`).

- `loupmd --version` and `loupgym --version`: 0.0.4; both packages from the environment's `site-packages`, the four
  libraries with the sizes and sums of the build, 12 training recipes.
- `loupmd doctor`: 9 checks, none failed; the one warning is that no model files were there yet. Library
  `0.0.4+9f4e4469d3fc12d1`, driver 621.14, the `sm_120` GEMM cubin.
- `loupmd bench --quick`: exported MACE-OMAT-0 medium from the empty cache and ran in 55 s; again from the cache in
  4 s. Its status: ok, 296 K, no dangerous step. The desktop card serves correctness checks only, so its step time is
  not a result.
- `loupmd md --check gate`: passed, worst ratios energy 0.41, force 1.53, stress 1.24 of the 3 allowed.
- The quickstart (command line, Python, ASE): ran; `loupmd relax` of a rattled cell converged in 23 steps to a largest
  force of 0.0082 eV/A.
- `loupgym`'s lookups find its three libraries in the wheel: `libloupstrain.so` (ABI 6), `libloupmd_ft.so` and
  `libloup_lrsk_full_train_v3.so` load.

### Gates from the wheel's package

`loupmd validate` with the cells the release's gates use (`LOUPMD_BENCH_STRUCTURES`), its exporter writing the
bundles; MACE references computed in the run. Worst ratios of the three allowed, energy / force / stress:

| Model, set | Whole system | Tiled |
| --- | --- | --- |
| MACE-OMAT-0 medium, oxide | 0.56 / 2.03 / 2.75 | 0.55 / 2.05 / 2.82 |
| MACE-MH-1, crystals | 0.10 / 0.83 / 0.41 | 0.10 / 0.84 / 0.38 |
| MACE-POLAR-1-S, crystals | 0.00 / 0.69 / 1.09 | |
| MACE-OFF23-S, organic | 0.00 / 0.64 / 1.40 | |
| MACE-POLAR-1-S, organic, charge +1 | 0.00 / 0.15 / 0.34 | |
| MACE-POLAR-1-S, organic, charge -1, doublet | 0.00 / 0.18 / 0.20 | |

All passed. The largest ratios are SrTiO3_3x3x3_c1's stress. LoupMD's error there is the first wheel's (largest
stress error 2.40e-7 against 2.39e-7 eV/A^3, largest force error 5.51e-5 against 5.53e-5 eV/A); MACE's float32
yardstick, computed again in each run, came out smaller (the first wheel's run read 2.18 and 1.89 there).

### Distilled students

The A100 screens' gate and MD runs of the four benchmark students (`sto`, `salt`, `n3`, `water`; the screens' copy,
whose water student is the one the screens timed), on the wheel's library, against the PyTorch students in float64 with their float32
error as the yardstick (the 3x rule; below, fractions of its limit): the gate's 11 frames passed (worst energy /
force / stress 0.021 / 0.245 / 0.437). The 8 MD runs (NVE and Langevin for each student) stayed finite, ending at
304-310 K (`sto`, `water`, `n3`, started at 300 K) and 848-851 K (`salt`, started at 800 K), and each run's last
frame passed the same rule (worst 0.018 / 0.181).

### GPU test tiers

With `LOUP_LIB` set to the installed library and the models in `LOUPMD_MODELS`, one file at a time:

- Full tier (`-m full`): 60 passed, 21 skipped, none failed. The skips are the LAMMPS tests (no `LOUPMD_LMP`).
- Fast tier (`-m fast`): 396 passed, 52 skipped, 1 failed. The skips are the LAMMPS tests (44), seven D3 cases and
  the teacher-table test of `loupgym`'s distillation.
- The failure, `test_memory_plan.py::test_prediction_for_a_long_range_model`: MACE-POLAR-1-S on 8,000 atoms of NaCl,
  predicted 2,555.1 MB against 2,423.0 MB measured, 5.45% where the bound is 5%. The measurement is the drop in the
  card's free memory while the engine is set up, and other programs on the desktop held 4.4-4.5 GB of the card
  meanwhile. Run three more times on the same library: measured 2,585.2, 2,499.8 and 2,492.5 MB against the same
  prediction, all passed; the first wheel's run passed it too. 0.0.3's record has the same kind of failure of this
  file.
- In that test the POLAR-1-S engine prints that its two-half FP16 GEMMs met an operand beyond binary16's range and
  were switched off for the engine, which then computes in FP32 (the guard working as designed). It does so in every
  run; 0.0.3's release run printed it too, in its POLAR-1-S crystals gate.

## Not checked

- The wheel on any GPU but the RTX 5060 Ti. Its code for compute capability 8.0, 8.6, 8.9, 9.0 and 10.0 was compiled
  from the same sources and not run from the wheel. The students' A100 kernels were measured and gated on A100s with
  builds of the branch (`OPTIMISATION_LEDGER.md`); the cc 9.0 code is not measured on an H100.
- A fresh environment (see above), the LAMMPS tests (`LOUPMD_LMP`), the acceptance tier, and `loupmd build-kernels`
  from the wheel.
- Training from the wheel: `loupgym finetune` and `loupgym distill` were not run end to end; their libraries load.
- How long the compressed library takes to load against the first wheel's: the desktop card serves correctness
  checks only.
- Timings: the step times in `CHANGELOG.md` are the branch's measurements.
