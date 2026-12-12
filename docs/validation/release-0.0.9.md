# Release verification: 0.0.9

The release is version 0.0.9. On 12 December 2026 the owner asked to add single-source AMD ROCm / HIP support to
current LoupMD (including `1afef86`, MACE-POLAR-1 external electrostatic field coupling), split `loupgym` into its own
repository and PyPI package so dual CUDA + ROCm wheels stay under PyPI's 100 MB per-file cap, and prepare the 0.0.9
releases of both `loupmd` and `loupgym`.

- Date: 12 December 2026.
- Code:
  - `FZWINGEL-UBT/LoupMD` `release/v1` tag `v0.0.9` at `4d3dec195285` (built on top of `1afef86` on `release/v1`).
  - `FZWINGEL-UBT/LoupGYM` `main` tag `v0.0.9` at `3ec0bb70b4be` (standalone training companion package `loupgym`).
- Wheels: built by `tools/release/make_release.sh` in Rocky Linux 8 containers (`loupmd-wheel-build:rocm7.2.4-rocky8`
  for 3-arch ROCm/HIP and `loupmd-wheel-build:cuda13.3.0-rocky8` for 6-arch CUDA 13.3.0, tagged
  `py3-none-manylinux_2_28_x86_64`).

## What changed

- **Single-source AMD ROCm / HIP backend (`gfx90a`, `gfx942`, `gfx1100`).** Every C++/CUDA translation unit across
  `LoupMD` and `LoupGYM` now builds cleanly for both NVIDIA CUDA and AMD ROCm 7.2.4 through `src/gpu_compat.cuh`
  (wave64-safe 32-lane primitives, RTC-embeddable), `src/gpu_api.hpp`, and `src/hip_cub_compat.cuh`. Runtime `dlopen`
  supports `libhiprtc.so` (HIPRTC JIT) and `libhipfft.so` (PME/SPME meshes), `loup_gpu_backend()` reports `"cuda"` or
  `"hip"` (ABI 1 preserved), `loupmd/_core.py` and `loupgym/_lib.py` auto-select shipped `_lib/hip/*.so` libraries on
  AMD ROCm nodes, `loupmd doctor` / `runtime_info()` recognize `amd-smi` / `rocm-smi` and ROCm libraries, and
  `lammps/ML-LOUPMD` supports `Kokkos::HIP`. **Note: compiled, linked, and statically audited against ROCm 7.2.4; AMD
  GPU hardware runtime validation is pending.**
- **MACE-POLAR-1 external electrostatic field coupling and zero-extra-pass multipole readout (`1afef86`).** Includes
  `loup_get_charges`, `loup_get_charges_device`, `loup_set_external_field`, `loup_get_external_field_adjoint`, and
  `LoupEngine` / `ForceField` wrappers, ported cleanly to ROCm/HIP (0 VGPR spills on `gfx942`, 66/66 C ABI parity).
- **`loupgym` split into standalone `FZWINGEL-UBT/LoupGYM` (`pip install loupgym` / `pip install "loupmd[gym]"`).**
  Combined 6-arch CUDA + 3-arch ROCm binaries would exceed PyPI's 100 MB per-file cap (~134 MB). Splitting `loupgym`
  keeps both dual-backend `manylinux_2_28` wheels comfortably under 100 MB (`loupmd` 77.85 MB, `loupgym` 56.57 MB).

## Summary

| Check | Where | Result |
| --- | --- | --- |
| Static ROCm audit (`tools/check_rocm_port.py`) | Local WSL2 | `LoupMD`: 65/65 files, 0 issues; `LoupGYM`: 50/50 files, 0 issues (92/92 pre-split) |
| Full ROCm/HIP builds (`gfx90a,gfx942,gfx1100` + single-arch `gfx90a`) | Local WSL2 (ROCm 7.2.4) & Rocky 8 Docker | All `.so` & `loupstrain_cli` link with 0 undefined symbols (`ldd -r`); 1-to-1 C ABI parity (`libloupmd` 66/66, `libloupmd_ft` 24/24, `libloup_lrsk_full_train_v3` 34/34, `libloupstrain` 27/27) |
| Offline AMD register / spill census (`-Rpass-analysis=kernel-resource-usage`) | Local WSL2 (ROCm 7.2.4, 23 units, 4,196 kernels/target) | 0 spills in `generic`, `generated_generic`, `hgemm2`, `polar`, `polar_mesh`, `neighbors`, `sgemm` on `gfx90a`/`gfx942`; full table in `docs/guide/rocm.md` |
| Standalone `LoupMD` CPU suite | `pytest -q tests/cpu -n 24` on `leto`, `git archive` of `4d3dec1` | 553 passed, 5 skipped, 0 failed (`test_packaging.py` 10/10, `test_rocm_support.py` 12/12) |
| Standalone `LoupGYM` CPU suite | `pytest -q tests/cpu -n 24` on `leto`, `git archive` of `06bf86b` | 340 passed, 0 skipped, 0 failed |
| CUDA `sm_120` 3× accuracy gates & GPU suites | Local RTX 5060 Ti (via `local_gpu.py`) | `OMAT-0-S` oxide 6/6 (max F 1.33, S 1.34); `POLAR-1-M` crystals 18/18 (max F 2.14, S 2.38); `test_jit.py` + `test_finetune_cuda.py` + `test_d3.py` 69/69; `test_polar_external_field.py` 9/9 |
| Docs site strict build | `mkdocs build --strict` | 0 warnings, 0 errors |
| Dual-backend release wheel builds (`manylinux_2_28`) | Rocky 8 Docker (`rocm7.2.4-rocky8` + `cuda13.3.0-rocky8`) | `loupmd-0.0.9` (77,854,239 B) & `loupgym-0.0.9` (56,566,591 B); `GLIBC <= 2.27`, `GLIBCXX <= 3.4.22`, `CXXABI <= 1.3.11`; clean `/opt/rocm/lib` `RUNPATH`; `twine check --strict` PASSED on both |
| Fresh-venv wheel verification (`Python 3.11`, `ase==3.30.0`, zero `torch`) | Local RTX 5060 Ti (via `local_gpu.py`) | `loupmd doctor` 0 failed; all 4 CUDA `.so`s load with `RTLD_NOW`; `LOUP_GPU=hip` resolves all 4 shipped `_lib/hip/*.so`s; 200-step water MD passes (0 dangerous rebuilds); exact wheel `libloupmd.so` `omat0-small` oxide gate 6/6 PASS (max E 0.37, F 1.35, S 1.49) |

## The release builds

### `LoupMD` (`dist/release-0.0.9-4d3dec195285/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `loupmd-0.0.9-py3-none-manylinux_2_28_x86_64.whl` | 77,854,239 | `84f59c6f2e3ada6f699a23515784f9b844c6b5d47e6ad14dfdd450e6ab6f5e92` |
| `loupmd-0.0.9-src.tar.gz` (`git archive` of `4d3dec195285`) | 3,923,271 | `a7b8d41fbe9232f43b8749954e9783b0ee1bb041f098136cd0ce3274fa27383c` |

- `loupmd/_lib/libloupmd.so` (CUDA, 60,963,912 B, `sm_80, 86, 89, 90, 100, 120`, 19 ELF images each, CUDA 13.3.0): SHA-256 prefix `e166bd1b08bdb7c7`, library version `0.0.9+8dc52ce1fffe4d8a`.
- `loupmd/_lib/hip/libloupmd.so` (ROCm/HIP, 90,783,472 B, `gfx90a, gfx942, gfx1100`, 30 code objects each, ROCm 7.2.4): SHA-256 prefix `1943bd5801eb1581`.

### `LoupGYM` (`dist/release-0.0.9-3ec0bb70b4be/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `loupgym-0.0.9-py3-none-manylinux_2_28_x86_64.whl` | 56,566,591 | `4eea0d80432a727a3e54aca44fc4621808dcf478ddd99201000f3a83a4f2d0c8` |
| `loupgym-0.0.9-src.tar.gz` (`git archive` of `3ec0bb70b4be`) | 1,006,275 | `f359d5063ea66fe6a00ea285dc4e673547262fa7fb812d6c3a5fecebea155c7a` |

- Ships `libloupstrain.so`, `libloup_lrsk_full_train_v3.so`, and `libloupmd_ft.so` for both CUDA 6-arch (`loupgym/_lib/`) and ROCm 3-arch (`loupgym/_lib/hip/`).

## Not checked

- **AMD GPU hardware execution:** No AMD GPU is attached to the build machine. Every ROCm/HIP binary is compiled,
  linked (`ldd -r` clean), ABI-matched, `manylinux_2_28`-verified, and register-audited, but runtime numerical parity,
  NVE conservation, HIPRTC JIT execution, hipFFT PME forces/stress, and HIP graph replay remain unverified until run on
  an MI200 / MI300 / RDNA3 node (`docs/guide/rocm.md` checklist).
- **Multi-architecture CUDA wheel runtime beyond `sm_120`:** The 0.0.9 wheel was tested on an RTX 5060 Ti (`sm_120`);
  `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_100` ELF images were verified present with `cuobjdump -lelf` under the
  same pinned CUDA 13.3.0 (`nvcc V13.3.33`) image as 0.0.8, and cloud A100/H100/B200 checks were not run (cloud CU at 0).
