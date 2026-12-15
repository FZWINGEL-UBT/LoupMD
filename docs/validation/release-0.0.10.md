# Release verification: 0.0.10

The release is version 0.0.10. On 15 December 2026 the owner asked to bring the newest LoupMD work onto the release
branch — combining the `5686373` / `31babe9` OMAT-0 and MH-1 CUDA+HIP foundation-model MD optimizations with the
verified `LoupMD-tiled` MACE-POLAR-1, rank-3 `lx=2` convolution, `BAOAB` NPT, bugfix, and `GPL-2.0-only` licensing
updates — and verify, tag, and publish `0.0.10` on GitHub and PyPI.

- Date: 15 December 2026.
- Code: `FZWINGEL-UBT/LoupMD` `release/v1` tag `v0.0.10` at `4fc714bb7a8a` (built atop `31babe9` on `release/v1`).
- Wheel: built by `tools/release/make_release.sh` in Rocky Linux 8 containers (`loupmd-wheel-build:rocm7.2.4-rocky8`
  for 3-arch ROCm/HIP and `loupmd-wheel-build:cuda13.3.0-rocky8` for 6-arch CUDA 13.3.0, tagged
  `py3-none-manylinux_2_28_x86_64`).

## What changed

- **OMAT-0 and MH-1 foundation-model MD speedups (`5686373` / `31babe9`):** Receiver-plane layer-1 backward
  convolution (`LOUP_CONV_PLANES`, automatic from 5,000 atoms on A100), optional predecoded backward splines
  (`LOUP_CONV_EXPAND`), small-edge reverse tiling (`LOUP_SMALL_EDGE_TILES`, automatic up to 160 atoms on A100), wide
  CUDA MMA projections (`LOUP_H2_WIDE`) and fused later-layer gate stores (`LOUP_GATE_FWD_L1`), compact MH-1 radial
  exporter (`loupmd.export.compact_radial`), and motion-aware per-step MD graphs (`LOUP_BURST_MD=1` restores bursts;
  ILMLIP students remain bursted by default).
- **MACE-POLAR-1 speedups and safety fixes:** Split `LOUP_POLAR_H2_LR` / `LOUP_POLAR_H2_BB` (backbone default ON on
  NVIDIA cc 12.0/8.9/8.6 for `lmax_x <= 1` models `POLAR-1-S`/`M`, opt-in for `lmax_x >= 2` such as `POLAR-1-L`);
  made `LOUP_W2T_HALF`/`LOUP_W2F_HALF` opt-in for long-range models (fixes `POLAR-1-S` binary16 overflow from 1,728
  atoms); stopped MD cleanly on non-finite kinetic energy/velocities; enabled FP32 smooth-PME k-space mesh by default
  on NVIDIA cc 12.0/8.9/8.6 (CUDA cuFFT and ROCm hipFFT R2C/C2R, FP64 k-sums/energy/virial/gathers); reused forward
  field gradients and Hessians in reverse mesh (`38 -> 26` FFTs) while preserving `0.0.9` external-field and multipole
  readout hooks; and fixed wheel-installed `libcufft.so.12` / `libhipfft.so` preloading before `loup_create` under
  default `LOUP_POLAR_KSPACE=auto` (plus retry on failed `dlopen` in `pme::cufft_api()`).
- **Generic convolution rank-3 Cartesian `gconv_bwd_L2`:** Paths `(2,1,3)` and `(2,3,3)` (`OFF23-L`, `POLAR-1-L`,
  `OMOL-0 XL`) evaluated in symmetric traceless rank-3 Cartesian form (`0` spills on `gfx90a`/`gfx942`/`gfx1100`).
- **Integrators, bugfixes, and `GPL-2.0-only` licence alignment:** Exported `lm.integrators.BAOAB` NPT (`baoab_press`)
  and tiled `BAOAB` NVT; fixed `lm.md(..., timestep_fs=0.5)` validation, NPT `GateConfig.strain`, and `Simulation.relax`
  tiled/wavefront refusal; aligned `src/integrator.cu`, `src/cell.cu`, and compiled `libloupmd.so` to `GPL-2.0-only`
  (`LICENSES/GPL-2.0-only.txt`, `NOTICE.md`).

## Summary

| Check | Where | Result |
| --- | --- | --- |
| Static ROCm audit (`tools/check_rocm_port.py`) | Local WSL2 | 65/65 files, 0 issues |
| Full ROCm/HIP build (`gfx90a,gfx942,gfx1100`) & C ABI parity | Local WSL2 (ROCm 7.2.4) & Rocky 8 Docker | 0 errors, `ldd -r` 0 undefined, CUDA vs HIP `loup_*` C ABI 66/66 exact match |
| Offline HIP VGPR/spill audit & HIPRTC compile | Local WSL2 (ROCm 7.2.4, HIPRTC 9.0) | 0 spills across all 311 modified-TU kernels on `gfx90a`/`gfx942` (0 spills in `generic`/`generated_generic`/`polar_mesh` P=4/6/8 on `gfx1100`); HIPRTC 12/12 PASS across `gfx90a`/`gfx942`/`gfx1100` (incl. rank-3 `gconv_bwd_L2`) |
| Full CPU test suite | `pytest -q -rs tests/cpu -n 24` on `murphy` (`git archive` of `4fc714b`) | 572 passed, 5 skipped, 0 failed in 21.51 s (`test_packaging.py` 10/10, `test_rocm_support.py` 16/16 incl. 4 `ensure_cufft` preload tests, `test_quick.py` 37/37, `test_simulation_npt.py` 18/18, `test_validate.py` 21/21, `test_gpu_screen.py` 5/5) |
| CUDA `sm_120` GPU suites | Local RTX 5060 Ti (via `local_gpu.py`) | `test_polar_mesh.py` 10/10, `test_polar_external_field.py` 9/9, `test_baoab_gpu.py` 10/10, `test_tiled_md.py` 16/16, `test_jit.py` 5/5, `test_d3.py` 46/46 (+7 optional `nbcl5` skips); fast tier 496 passed, 52 skipped (3 local 25% free-VRAM tiled refusals verified passing `[0-1000]` in isolated process: plan 2538 MB, peak 2414 MB) |
| Trained-checkpoint 3× accuracy gates (`tools/dev/test_gate.py`) | Local RTX 5060 Ti (via `local_gpu.py`) | `OMAT-0-S` oxide 6/6 (`1.21×` F / `1.25×` S), `OMAT-0-M` oxide 18/18 (`1.78×`/`1.50×`), `POLAR-1-S` oxide 6/6 (`FP32=1` `1.06×`/`0.25×`, `FP32=0` `1.27×`/`0.26×`) & crystals 5/5 (`0.30×`/`0.33×`), `POLAR-1-M` crystals 18/18 (`FP32=1` `1.90×`/`2.34×`, `FP32=0` `1.88×`/`2.15×`) & oxide 18/18 (`1.05×`/`0.87×`), `OFF23-L` organic 8/8 (`0.49×`/`1.18×`), `POLAR-1-L` oxide 6/6 (`NaCl`/`NbCl5` `<=0.88×`/`<=1.20×`; `POLAR-1-L` crystals `NaNbO3_c0` held at `3.20×`/`3.06×` vs `0.0.9`'s `3.36×`/`3.26×`, `2.39×`/`2.15×` PASS with `LR=0 BB=0`) |
| Docs site strict build & CLI check | Local WSL2 | `gen_cli_reference.py --check` exit 0; `mkdocs build --strict` 0 warnings, 0 errors |
| Dual-backend release wheel build (`manylinux_2_28`) | Rocky 8 Docker (`rocm7.2.4-rocky8` + `cuda13.3.0-rocky8`) | `loupmd-0.0.10` `79,108,964` B (20.89 MB under 100 MB cap); `GLIBC <= 2.27`, `GLIBCXX <= 3.4.22`, `CXXABI <= 1.3.11`; clean `/opt/rocm/lib` `RUNPATH`; 5 `.dist-info/licenses/` entries incl. `GPL-2.0-only.txt`; `twine check --strict` PASS |
| Fresh-venv wheel verification (`sm_120`, Python 3.11.16, `ase==3.30.0`, zero `torch`) | Local RTX 5060 Ti (via `local_gpu.py`, exact `4fc714bb7a8a` wheel) | `loupmd doctor` 0 failed; `RTLD_NOW` OK; `LOUP_GPU=hip` resolves `_lib/hip/libloupmd.so`; 100-step water NVT, 50-step `BAOAB` NPT (`baoab_press`), tiled `BAOAB` NVT, and `POLAR-1-M` unset-`LOUP_POLAR_KSPACE` (`N=216`, `1,728`, 0 warnings) all pass with 0 dangerous rebuilds; exact-wheel `LOUP_LIB` 3× gates `OMAT-0-S` oxide 6/6 (`1.21×`/`1.24×`) and `POLAR-1-M` crystals 18/18 (`1.65×`/`1.55×`) PASS |
| Fresh-venv wheel verification (`sm_86`, Python 3.10.12, `ase==3.29.0`, zero `torch`, zero system CUDA 13) | `coraline` RTX A4000 (exact `4fc714bb7a8a` wheel) | `loupmd doctor` 0 failed; unmodified unset-`LOUP_POLAR_KSPACE` `POLAR-1-S` loaded wheel `nvidia/cu13/lib/libcufft.so.12` with 0 warnings, timed both `direct` & `mesh` at `N=216` & `1,728`, 50-step MD 0 dangerous rebuilds; `MH-1` 200-step MD, `BAOAB` NPT, and `POLAR-1-S`/`M` FP32 vs FP64 mesh (`<=6.68e-7` / `2.42e-5 eV/Å`) PASS |
| Fresh-venv wheel verification (`sm_89`, Python 3.11.16, `ase==3.30.0`, zero `torch`) | `leto` RTX 4000 Ada (`43351b5` wheel, shared with non-timing LoupDFT job) | `loupmd doctor` 0 failed; `MH-1` 200-step MD, `BAOAB` NPT, `POLAR-1-S` FP32 vs FP64 mesh (`6.68e-7 eV/Å`) + 100-step MD, and `POLAR-1-S` 1,728-atom NaCl MD (binary16 overflow fix) PASS with 0 dangerous rebuilds and 0 NaNs |
| Fresh-venv wheel verification (`sm_80`, Python 3.13.18, `ase==3.30.0`, zero `torch`) | Google Colab NVIDIA A100-SXM4-40GB (exact `4fc714bb7a8a` wheel) | `loupmd doctor` 0 failed (`gemm_tc_hyb_sm80.cubin` OK); 0 Xid 13 / illegal address; `OFF23-S` 648-at water 200 steps (`0.369 ms/step`), `MH-1` 128-at (`LOUP_SMALL_EDGE_TILES` auto, `9.36e-8 eV/Å`, `0.744 ms/step`) & 5,832-at (`LOUP_CONV_PLANES`/`LOUP_H2_WIDE`/`LOUP_GATE_FWD_L1` auto, `1.15e-7 eV/Å`, `10.047 ms/step`), unmodified unset-`LOUP_POLAR_KSPACE` `POLAR-1-S` 0 warnings, `POLAR-1-S` mesh FP64 default vs FP32 (`5.90e-7` / `2.49e-5 eV/Å`) + 100-step MD, and `BAOAB` NPT (`0.857 ms/step`) all PASS with 0 dangerous rebuilds |

## The release build

### `LoupMD` (`dist/release-0.0.10-4fc714bb7a8a/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `loupmd-0.0.10-py3-none-manylinux_2_28_x86_64.whl` | 79,108,964 | `90ec4e12a66d7638032691470e37a369d4f137efef01c72e6022b97aab18e8fa` |
| `loupmd-0.0.10-src.tar.gz` (`git archive` of `4fc714bb7a8a`) | 3,997,210 | `259bb21e4e3946cbced5cb9ccb4d16ef160663a587985b5822644b553570f863` |

- `loupmd/_lib/libloupmd.so` (CUDA, 62,125,064 B, `sm_80, 86, 89, 90, 100, 120`, 19 ELF images each, CUDA 13.3.0 / `nvcc V13.3.33`): SHA-256 prefix `078d96e67812258b`, library version `0.0.10+ba053aa8c6087850`.
- `loupmd/_lib/hip/libloupmd.so` (ROCm/HIP, 91,859,216 B, `gfx90a, gfx942, gfx1100`, 30 code objects each, ROCm 7.2.4): SHA-256 prefix `b7d28530ed4abc64`.

## Not checked

- **AMD GPU hardware execution:** No AMD GPU is attached to the build machine. Every ROCm/HIP binary is compiled,
  linked (`ldd -r` clean), ABI-matched (66/66), HIPRTC-compiled (12/12), `manylinux_2_28`-verified, and
  register-audited (0 spills on `gfx90a`/`gfx942`), but runtime numerical parity, NVE conservation, HIPRTC JIT
  execution, hipFFT R2C/C2R PME forces/stress, and HIP graph replay remain unverified until run on an MI200 / MI300 /
  RDNA3 node (`docs/guide/rocm.md` checklist).
- **CUDA `sm_90` / `sm_100` wheel runtime:** ELF images (19 each) were verified present with `cuobjdump -lelf` under
  the pinned CUDA 13.3.0 (`nvcc V13.3.33`) container; runtime verification for `0.0.10` covered `sm_80` (A100),
  `sm_86` (RTX A4000), `sm_89` (RTX 4000 Ada), and `sm_120` (RTX 5060 Ti).
