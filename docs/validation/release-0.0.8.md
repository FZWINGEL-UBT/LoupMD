# Release verification: 0.0.8

The release is version 0.0.8. The owner asked on 9 December 2026 to keep improving the tiled, wavefront and host-state
modes "until there are no big gains anymore", and on 10 December to merge that work and prepare the release.

- Date: 10 December 2026.
- Code: `release/v1` at `1c3eb29`, the merge of pull request #11 (`tiled-modes`). On top of 0.0.7 it carries the
  tiled-mode work below, the version commit `754f5ec` and the fine-tuning library fix `88d7786` (`CHANGELOG.md`, 0.0.8).
- Wheel: built from `1c3eb29` by `tools/release/make_release.sh`.

## What changed

- **Cells larger than the GPU.** The wavefront's row pool in host memory packs its blocks, sends gradients on a stream
  of its own, runs each sweep one step ahead (`LOUP_TILE_WAVE_SLACK`) and keeps four copies in flight each way
  (`LOUP_TILE_WAVE_RING`). On an RTX 5060 Ti, 3.4M OMAT-0 medium atoms: 8,815 to 6,406 ms per call, 1.04x the
  device pool's time instead of 1.43x. On an RTX 4000 Ada, 26.8M atoms: 66.6 to 59.0 s, equal to the device plan.
  Thinner wavefront layers, 12 B tile rows, 3 B host list edges and narrower whole-system arrays raise the largest
  OMAT-0 medium cell the 5060 Ti holds with the layer state on the device from 10,985,000 to 20,480,000 atoms
  (29,160,000 planned with the host pool). MACE-POLAR-1's long-range part runs in chunks where it does not fit whole:
  POLAR-1-M 54,872 to 110,592 atoms on the device, 262,144 with the host state.
- **The fine-tuning library of the 0.0.7 wheel does not load.** `loupgym/_lib/libloupmd_ft.so` linked POLAR-1's code
  without its smooth-PME mesh (`undefined symbol: loup::PolarMesh::energy`, six symbols in the 0.0.7 wheel's copy). Both
  link lists now include `polar_mesh.o`; the 0.0.8 wheel's copy has no undefined `PolarMesh` symbol.
- The per-GPU defaults of 0.0.7 are unchanged.

## Summary

| Check | Where | Result |
| --- | --- | --- |
| CPU suite | `pytest -q tests/cpu -n 8` on trillian, `git archive` of `754f5ec` | 880 passed, 5 skipped |
| GPU suite | `pytest -q tests/gpu`, `sm_120` build of `754f5ec`, RTX 5060 Ti | 554 passed, 82 skipped, 5 failed: 4 fine-tuning tests (no `libloupmd_ft.so` in the checkout, then the missing symbol, fixed in `88d7786`: 13 of 13 pass in the rerun) and `test_the_tiled_plan_is_the_calls_device_peak[0.25]`, which passes in that rerun |
| Tiled test files, after each change of the branch | RTX 5060 Ti | 142-143 passed; the two `test_the_tiled_polar_plan_is_the_calls_device_peak` cases fail while other programs hold 3-4 GB of the card, as on the build before the branch |
| MACE gates (3x rule against MACE float64) during the branch | RTX 5060 Ti | OMAT-0 medium, MH-1, MACE-POLAR-1-M (also `LOUP_POLAR_FOLD=0`) pass |
| Release build | `tools/release/make_release.sh 1c3eb29` | wheel and source tarball; `twine check --strict` passed; nothing uploaded |
| The 0.0.8 wheel, RTX 5060 Ti | `pip install --target`; `loupmd doctor`; the wheel's three training libraries loaded with `RTLD_NOW`; `loupmd md water216.extxyz --model off24-medium --temperature 300 --steps 200 --check gate` | doctor 9 checks, none failed; libraries load; gate passed, worst ratios energy 0.00, force 0.22, stress 0.41; 1.417 ms/step |
| The 0.0.8 wheel, A100-SXM4-80GB (Modal) | `loupmd doctor`; `tools/dev/test_gate.py` of `1c3eb29`: OMAT-0 medium 18, OMAT-0 small 6, OFF23 medium 24, MH-1 (matpes_r2scan) 18, MACE-POLAR-1-M 18 rows | doctor 9 checks, none failed; 84 of 84 rows pass, worst force ratio 2.24 and stress 2.15 of the 3 allowed (OMAT-0 medium) |
| The 0.0.8 wheel, L4 (Modal) | `loupmd doctor`; `loupgym`'s training libraries through its loader (`shipped_lib`, `finetune.cuda_backend._load_lib`) | doctor clean; all three load |

## The release build

In `dist/release-0.0.8-1c3eb2929827/` on the build machine:

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `loupmd-0.0.8-py3-none-manylinux_2_28_x86_64.whl` | 92,294,390 | `c5bf90f2904070bcb039077bfa49b5af1fecc372da68857cc9805cf3a1a1657b` |
| `loupmd-0.0.8-src.tar.gz` (`git archive` of the commit) | 4,620,248 | `d39932dd9d408b50ed6267562a38ccbf085d2132d133f8acd6f8224012449bfa` |

- Build image `loupmd-wheel-build:cuda13.3.0-rocky8` (`nvidia/cuda:13.3.0-devel-rockylinux8`, gcc-toolset-13).
- `libloupmd.so` SHA-256 `b66c743fe4cd77a26c4618a22fbbb47c2e3ca81349e95d148b20e408836b908d`, library version
  `0.0.8+1602fb263cb0fd11`, code for compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0.
- `loupgym/_lib/libloupmd_ft.so` SHA-256 `c585e27eb83c4f0531ebadc924cdf97b3ee356829e0e1a621b3a9ad95478b965`.

## Not checked

- The MACE gates from the 0.0.8 wheel on 8.6, 8.9, 9.0 and 10.0: they passed there for 0.0.7 (wheel of `65d7bfc`,
  `release-0.0.7.md`); 0.0.8 changes the tiled modes and leaves the whole-system defaults alone, and its wheel
  passed on 8.0 and 12.0.
- The tiled modes off the RTX 5060 Ti and the RTX 4000 Ada (murphy); the record calls at 40M (leto) and 110M atoms
  (A100) were planned, not run.
- MACE-POLAR-1 on large NaCl cells gives very large forces (POLAR-1-S at 110,592 atoms: largest force 14,269 eV/A, the
  same on the 0.0.7 library). Open.
- A fine-tuning run from the wheel (its libraries load; the CUDA fine-tuning tests ran from the source build).
- GPUs below compute capability 8.0 (no code for them in the wheel).
