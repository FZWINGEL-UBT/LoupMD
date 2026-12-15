# Release verification: 0.0.11

The release is version 0.0.11. On 15 December 2026 the owner approved merging `perf/v0011` onto `release/v1` and
publishing `0.0.11` on GitHub and PyPI — combining the verified High-Precision (strict 3× FP32-vs-FP64 gate) foundation
model MD optimizations across A100 (`sm_80`), Blackwell RTX PRO 6000 (`sm_120`), and L4 (`sm_89`) with a cleanly
separated opt-in low-precision mode (`LOUP_LOW_PRECISION=1|fp16|2mma`, default `0`).

- Date: 15 December 2026.
- Code: `FZWINGEL-UBT/LoupMD` `release/v1` tag `v0.0.11` at `0dba15d049e8`.
- Wheel: built by `tools/release/make_release.sh` in Rocky Linux 8 containers (`loupmd-wheel-build:rocm7.2.4-rocky8`
  for 3-arch ROCm/HIP and `loupmd-wheel-build:cuda13.3.0-rocky8` for 6-arch CUDA 13.3.0, tagged
  `py3-none-manylinux_2_28_x86_64`).

## What changed

- **High-Precision Foundation-Model MD Speedups (strict 3× gate, default ON):**
  - **L1 Convolution (Plan 1A + 1B):** Sparse-layout L1 forward (`LOUP_LAB_FORWARD=sparse` default) and combined
    force-matrix K L1 reverse (`LOUP_LAB_REVERSE=combined` default; `planes_comb` at `REG:64 STACK:0` on
    `sm_80`/`sm_90`/`sm_120`, `gconv_bwd_L1_comb` on `sm_89`), HBM-auto `LOUP_CONV_EXPAND` (`sm_80`/`sm_90` only), and
    `LOUP_SMALL_EDGE_TILES` enabled on `sm_120` as well as `sm_80`.
  - **Product & Multi-GPU Dispatch (Plan 1C + E2/E3/E4):** Euler-identity symmetric product (`ae0a447b` FP32 + `_h2`,
    2× occupancy), SO(3)-collapsed `dd662f9d` and `00dc9085` backward kernels, multi-GPU `gate_fwd_l1` and
    `lin_half_fold_tiles=min(sms, 36)` defaults, `LOUP_POLAR_HFOLD=15` default (`l=0/1/2` fold for `MACE-POLAR-1`), and
    `loupmd.export.compact_radial --svd --clean-subnormals` for exact (`<= 6.3e-7 eV/Å`) offline L0 compaction.
  - **Multi-Arch `hgemm2` Auto Tile Dispatch (`LOUP_LAB_H2=auto` default):** Calibrated `64x64`, `64x128_256s`,
    `64x128_128c`, and W2T tile selection across `sm_80`, `sm_89`, and `sm_120` (with `N <= 256` W2T guard on `sm_80`).
- **Cleanly Separated Opt-In Low-Precision Mode (`LOUP_LOW_PRECISION=1|fp16|2mma`, default `0`):**
  - Pairs `fp16` (or ultra-accurate `2mma`) tensor-core GEMMs in `src/hgemm2_tiles.cuh` with arch-calibrated low-precision
    L1 convolution (`h2bwd` `half2` backward + 8B `C^0` quadratic table on `sm_80`/`sm_90`; `tbl` 8B `C^0` quadratic table
    + FP32 1A/1B on `sm_120`/`sm_89`).
- **Correctness & Test Coverage Fixes (`fix/paper-v0011`):**
  - Fixed `POLAR-1-L` `H2_LR` default, unconditional non-finite kinetic-energy guard, and vacuum wavefront check; added
    forced `conv_fwd_variant=0` coverage to `tools/dev/test_gate.py`.

## Summary

| Check | Where | Result |
| --- | --- | --- |
| Static ROCm audit (`tools/check_rocm_port.py`) | Local WSL2 | 67/67 files, 0 issues |
| Full ROCm/HIP build (`gfx90a,gfx942,gfx1100`) | Rocky 8 Docker (`rocm7.2.4-rocky8`) | 0 errors, 30 code objects/arch, clean `/opt/rocm/lib` `RUNPATH`, `GLIBC <= 2.27` |
| Full CPU test suite | `pytest -q tests/cpu -n 24` on 48-core Colab G4 (`loup-v11-g4-2`) | 598 passed, 6 skipped, 0 failed in 12.79 s |
| Trained-checkpoint 3× accuracy gates (`tools/dev/test_gate.py`, incl. forced variants `0,1,2`) | Colab A100 (`sm_80`), Blackwell G4 (`sm_120`), L4 (`sm_89`) | `OMAT-0-M` oxide 24/24 PASS & `MH-1` oxide 24/24 PASS on all 3 archs |
| High-Prec End-to-End ABBA/BAAB + Gate C (0.80 Å contacts + 10 ps NVE) | Colab A100, Blackwell G4, L4 | A100: OMAT-5k `-7.8%` (`4.188->3.861 ms`), OMAT-20k `-8.5%`, MH-1 `-4.6%`; G4: OMAT-5k `-3.4%`, MH-1 `-6.8%` (`5.757->5.364 ms`), POLAR-1-M `-1.3%` (`-2.4%` w/ `--svd`); L4: OMAT-5k `-1.8%`; 0.80 Å finite & 10 ps NVE excursion `0.0075-0.0086 meV/at` (identical to stock) |
| Opt-In Low-Prec (`LOUP_LOW_PRECISION=1`) ABBA/BAAB + Gate C (0.80 Å + 10 ps NVE) | Colab A100, Blackwell G4, L4 | A100: `1.32×` OMAT-5k/20k (`4.188->3.174 ms`), `1.50×` MH-1 (`11.005->7.334 ms`); G4: `1.12×` OMAT-5k, `1.36×` MH-1 (`5.773->4.236 ms`); L4: `1.18×` OMAT-5k, `1.53×` MH-1 (`47.276->30.848 ms`); `dF_rms 0.60-0.90 meV/Å`, 0.80 Å finite, 10 ps NVE excursion `0.036-0.060 meV/at` |
| Dual-backend release wheel build (`manylinux_2_28`) | Rocky 8 Docker (`rocm7.2.4-rocky8` + `cuda13.3.0-rocky8`) | `loupmd-0.0.11` `81,531,126` B (18.47 MB under 100 MB cap); `GLIBC <= 2.27`, `GLIBCXX <= 3.4.22`, `CXXABI <= 1.3.11`; `twine check --strict` PASS |
| Wheel packaging & metadata verification (`sm_80..sm_120` + `gfx90a/942/1100`) | Rocky 8 Docker + Colab install (`0dba15d049e8` wheel) | `121 files; missing: none`, `auditwheel` `manylinux_2_28` clean, `twine check --strict` PASS, `loupmd --version` -> `0.0.11` |

## The release build

### `LoupMD` (`dist/release-0.0.11-0dba15d049e8/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `loupmd-0.0.11-py3-none-manylinux_2_28_x86_64.whl` | 81,531,126 | `b24c58806171734449c6929b7cf2f82280100cdd7d31d54683686e9776fd20f5` |
| `loupmd-0.0.11-src.tar.gz` (`git archive` of `0dba15d049e8`) | 4,136,917 | `88b5b3579687ee5d35524e23afac6180d398d613ebd78fe8409fbe4005c5df0d` |

- `loupmd/_lib/libloupmd.so` (CUDA, 64,635,472 B, `sm_80, 86, 89, 90, 100, 120`, 19 ELF images each, CUDA 13.3.0 / `nvcc V13.3.33`): SHA-256 prefix `a84c76469726d71c`.
- `loupmd/_lib/hip/libloupmd.so` (ROCm/HIP, 92,806,200 B, `gfx90a, gfx942, gfx1100`, 30 code objects each, ROCm 7.2.4): SHA-256 prefix `7715c71b7fb3cb63`.
