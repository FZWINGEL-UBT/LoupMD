# Release verification: 0.0.7

The release is version 0.0.7. The owner asked on 9 December 2026 to "consolidate and test everything on every gpu by
using the workstations local pc and modal for the rest so that we deliver best performance possible on any nvidia
gpu", before a new release.

- Date: 9 December 2026.
- Code: `perf-all-gpus` at `cc1939f` (the version commit), on top of `release/v1` (`020d88c`). Since 0.0.6 it carries
  pull requests #5, #6, #8, #9 and #3 (MACE-POLAR-1 k-space, tiled MACE-POLAR-1, Born charges), the B200 defaults and
  tensor-core cubin, the Antigravity kernel pass, the exact Langevin restart, the CUDA 13.3.0 pin and the per-GPU
  defaults below (`CHANGELOG.md`, 0.0.7).
- Wheel: built from `cc1939f` by `tools/release/make_release.sh`.

## The A100 crash of 0.0.6

The 0.0.6 wheel from PyPI, and every wheel of the release image, failed most MD runs on A100s (Modal A100-80GB):
"unspecified launch failure" / illegal memory access, Xid 13 MMU faults; `compute-sanitizer` named no kernel. The same
sources built in WSL for `sm_80`, with and without the release's compression flag, passed 16 of 16 runs, and the
foundation kernels' SASS was identical between the builds. A wheel from the same sources in the image's CUDA 13.3.0
variant (nvcc V13.3.33) runs clean; the image's CUDA 13.3.1 (nvcc V13.3.73) is the cause. `tools/release/Dockerfile.wheel`
is pinned to `nvidia/cuda:13.3.0-devel-rockylinux8` (`2e64d3a`) and `make_release.sh` defaults to that image
(`cc1939f`). The 0.0.7 wheel runs clean on an A100-SXM4-40GB (Colab) and its predecessor build on an A100-SXM4-80GB
(Modal, 276 screen runs and the gates below).

## Per-GPU defaults

`tools/dev/gpu_screen.py` ran seven foundation cases and MACE-POLAR-1-M with the defaults, every GPU-gated switch
flipped and the alternative tensor-core cubins, in ABBA order with a fresh plan cache per run, on each compute
capability: RTX 5060 Ti (12.0, local), RTX 4000 Ada (8.9, leeloo and murphy), RTX A4000 (8.6, trillian), A100-80GB
(8.0), H100 (9.0) and B200 (10.0) on Modal. What changed is in `CHANGELOG.md` (0.0.7); the screen of the release's
predecessor wheel (`65d7bfc`) confirmed it on A100, H100 and B200, where every switch flipped from its new default is
equal or slower except `LOUP_LIN_HALF` on 9.0 and 10.0, which a second two-round screen adopted (`b7bf9d4`: H100
0.948-0.991, B200 0.919-0.990 of the short-range step).

## Summary

| Check | Where | Result |
| --- | --- | --- |
| CPU suite | `pytest -q tests/cpu -n 24` on leto, `git archive` of `cc1939f` | 880 passed, 5 skipped |
| GPU suite | `pytest -q tests/gpu`, `sm_120` build of `65d7bfc`, RTX 5060 Ti | 535 passed, 75 skipped |
| MACE gates (3x rule against MACE float64): OMAT-0 medium 18, OMAT-0 small 6, OFF23 medium 24, MH-1 (matpes_r2scan) 18, MACE-POLAR-1-M 18 rows | RTX 5060 Ti (`sm_120` build of `65d7bfc`); A100-80GB, A10G, L4, H100, B200 (Modal, wheel of `65d7bfc`) | all pass on all six; worst force ratio 1.90-2.10, stress 1.70-2.41 of the 3 allowed |
| `LOUP_LIN_HALF=1` gates (short-range models) | H100, B200 (Modal, wheel of `65d7bfc`) | all pass |
| Release build | `tools/release/make_release.sh cc1939f` | wheel and source tarball; `twine check --strict` passed; nothing uploaded |
| The 0.0.7 wheel, RTX 5060 Ti | `pip install --target`, `loupmd doctor`, `loupmd md water216.extxyz --model off24-medium --temperature 300 --steps 200 --check gate` | doctor 9 checks, none failed; gate passed, worst ratios energy 0.0001, force 0.22, stress 0.44; 1.45 ms/step |
| The 0.0.7 wheel, A100-SXM4-40GB (Colab) | `loupmd doctor`; 256 MD steps x 6 runs each of OMAT-0 medium SrTiO3, MH-1 NbCl5, OFF23-medium water, MACE-POLAR-1-M NaCl | doctor: no failure (warnings: no model files, no export extra on the VM); all runs finished, 4.36, 4.31, 3.66, 6.16 ms/step |

## The release build

In `dist/release-0.0.7-cc1939f2a186/` on the build machine:

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `loupmd-0.0.7-py3-none-manylinux_2_28_x86_64.whl` | 91,543,273 | `84badc6812de34f10de96a1cba978aa6331f457fedb11066d58c20c0d69d3bb8` |
| `loupmd-0.0.7-src.tar.gz` (`git archive` of the commit) | 4,563,162 | `abce8f64a95d366c0beeea2a330991d29f1bea399b4e3b26f2057b7abf907bc5` |

- Build image `loupmd-wheel-build:cuda13.3.0-rocky8` (`nvidia/cuda:13.3.0-devel-rockylinux8`, gcc-toolset-13).
- `libloupmd.so` SHA-256 `68f65078f61588fefc6e51ff89abf1ed114b8de5985b94520ebc186807981c60`, library version
  `0.0.7+0d5237f5735aa4bb`, code for compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0.

## Not checked

- The MACE gates from the 0.0.7 wheel itself on Modal: they ran from the wheel of `65d7bfc`, which differs from it by
  the `LOUP_LIN_HALF` default on 9.0 / 10.0 (gated separately with `LOUP_LIN_HALF=1`) and the version.
- The GPU suite on any GPU but the RTX 5060 Ti; the LAMMPS tests, the acceptance tier, `loupgym` from the wheel.
- The tiled and wavefront modes off the RTX 5060 Ti.
- GPUs below compute capability 8.0 (no code for them in the wheel).
