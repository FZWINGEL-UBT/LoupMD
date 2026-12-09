# Release verification: 0.0.6

The release is version 0.0.6. The owner asked for it on 4 December 2026 (`PLAN.md` O55): "yes push and then merge
into release branch and make a new release for pypi", after the fix of the tiled call's compact-slot restore below.

The wheel was run on one machine: an NVIDIA GeForce RTX 5060 Ti (compute capability 12.0, 16 GB) in WSL 2 (Ubuntu)
on Windows 11. The CPU suite ran on the workstation leto.

- Date: 4 December 2026.
- Code: `release/v1` at `0770aee`, the commit tagged `v0.0.6`. Since `v0.0.5` (`8e20059`) it carries:
  - the records of 0.0.5 (`4a2eae0`, `23458d2`);
  - the fix and its test (`eeeb468`, cherry-picked from `fast-tiers` `b42a140`);
  - the version, the changelog and the documentation (`0770aee`).
  Nothing else from `fast-tiers` is in it.
- After the tag, documents only: this record.
- Wheel: built from `0770aee` by `tools/release/make_release.sh`. Its library has SHA-256 `5a337829dd0bdccf...`.

## The fix

A colleague's benchmark of OFF24-medium water at 4,924,800 atoms in tiles, on an RTX 4000 Ada (20 GB), stopped with
`loup_run: non-finite energy (nan) in the tiled call`. It reproduced on the RTX 5060 Ti with the 0.0.5 wheel: one
tiled call of the 648-atom water box repeated (n, 20, 20) gave NaN at 777,600, 1,036,800, 3,110,400 and 4,147,200
atoms and finite energies at 518,400 and 2,073,600, with 76-91% of the forces non-finite. The failing calls were the
ones whose plan kept the active edges of some tiles in compact slots (8 B per edge, restored in each later sweep),
which the plan sets up when full slots cannot cover every tile in flight; `LOUP_TILE_KEEP_COMPACT=0` or
`LOUP_TILE_KEEP_ACTIVE=0` gave the right energy on every failing cell. On a 41,472-atom cell with compact slots
forced, OFF24 medium and OFF23 medium gave NaN on every atom; OMAT-0 small, the model of the existing compact-slot
test, did not.

`tile_restore_active_kernel` chose each edge's radial table as `pair_sym ? sym_pair(s, t, S) : s * S + t`, a rule
older than S116 (ledger `gen-single-table`), which gives models whose per-pair radial tables are byte-identical one
table for every pair (`pair_sym = 2`: the OFF families, whose radial network does not see the species). It took 2
for 1 and read past the single table. The compaction (`scatter_active_edges_kernel`) uses `loup::table_pair`, which
maps 2 to table 0; `eeeb468` makes the restore use it too. Its test,
`test_compact_active_slots_of_a_single_table_model_give_the_compaction_result` (OFF23 medium water, device and host
lists), compares compact slots only and one full and one compact slot against a compaction in every sweep.

One tiled call of OFF24-medium water, RTX 5060 Ti:

| Cell | 0.0.5 wheel | Fixed library |
| --- | --- | --- |
| 41,472 atoms, 4,096-atom tiles, compact slots only | NaN, every atom | -693.7446528 eV/atom, fmax 1.2611 eV/A |
| 1,036,800 atoms, the default plan | NaN, 91% of the atoms | -693.7446528 eV/atom, fmax 1.2611 eV/A |
| 4,147,200 atoms, the default plan (lists and layer state in host memory) | NaN, 85% of the atoms | -693.7446528 eV/atom, fmax 1.2611 eV/A |

The passing cells of 0.0.5 gave the same energy per atom and largest force. The 4,924,800-atom cell does not fit the
free memory of the 16 GB card, so it was not run.

## Summary

The results are those of the released wheel, `0770aee`, unless the row says otherwise.

| Check | Command | Result |
| --- | --- | --- |
| CPU suite | `pytest -q tests/cpu -n 24` on leto, `git archive` of `0770aee` | 801 passed, 5 skipped |
| Release build | `tools/release/make_release.sh` | wheel and source tarball of `0770aee` built in the container in 1,095 s; six compute capabilities for all four libraries; 89.6 MB, under PyPI's limit; `twine check --strict` passed; nothing uploaded |
| The fix, on the branch's library | `tests/gpu/test_tiled.py -k "compact_active_slots or compact_device_lists or tiled_call_gives_the_whole_system_result"`, `fast-tiers` + the fix, `sm_120` build | 17 passed |
| The 0.0.6 wheel with its export extra | `pip install "<wheel>[export]"` into a new environment, `loupmd doctor`, `loupmd md --check gate` | doctor 9 checks, none failed, no warning; MD gate passed |
| The reproduction, from the wheel | one tiled call of OFF24-medium water, 41,472 atoms with compact slots forced and 1,036,800 atoms with the default plan | both finite, -693.7446528 eV/atom, fmax 1.2611 eV/A |
| GPU, fast tier on the wheel's library | `pytest -q tests/gpu -m fast` with `LOUP_LIB` set to the installed library, one file at a time | not run before the upload |

## The release build

In `dist/release-0.0.6-0770aee7c7b6/` on the build machine:

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `loupmd-0.0.6-py3-none-manylinux_2_28_x86_64.whl` | 89,636,559 | `f2e433a8df7fab7f70690b2f8437ea7788d4973540757e7c01ee6dac703af2bc` |
| `loupmd-0.0.6-src.tar.gz` (`git archive` of the commit) | 4,253,965 | `b2e2e9ed313028de99d1d9d77573c52e688f08223868c56df3449ba0a1d2144a` |

- The build image is the one of 0.0.1 to 0.0.5 (`tools/release/Dockerfile.wheel`: CUDA 13.3.1 on Rocky Linux 8,
  gcc-toolset-13; nvcc 13.3.73, g++ 13.3.1, glibc 2.28).
- Build time: 1,061 s for the four libraries, 1,095 s in all.
- `libloupmd.so` (SHA-256 `5a337829dd0bdccf3f5cb71f5dc1dd1218a1a680a93270eef199a8b457fd785b`) holds 18 ELF images
  for each of compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0; `loupgym/_lib` holds `libloupstrain.so` (one
  ELF image per compute capability), `libloup_lrsk_full_train_v3.so` (two) and `libloupmd_ft.so`, for the same six.

## The 0.0.6 wheel

The wheel was installed with its export extra into a new virtual environment (Python 3.12.3; torch 2.15.0+cu132 and
ASE 3.30.0 came with it), with no `LOUP_LIB`, so every check ran the installed `libloupmd.so`.

- `loupmd` and `loupgym`: 0.0.6.
- `loupmd doctor`: 9 checks, none failed, no warning. Library `0.0.6+ecfcd93fddac3d09`, driver 621.14, the `sm_120`
  GEMM cubin, 18 of 18 released model files with matching hashes.
- `loupmd md water_216.extxyz --model off24-medium --check gate` (200 steps of NVT at 300 K): the gate passed, worst
  ratios energy 0.00, force 0.22, stress 0.33 of the 3 allowed, on 2 rattled copies; the run finished.
- `loupmd bench --quick` refused to time: the card was 87% busy with work outside the GPU reservation before it
  started. The desktop card serves correctness checks only, so its step times would not be results anyway.

## The release from PyPI

The owner uploaded the wheel on 4 December 2026 (PyPI upload time 23:05:59 UTC); PyPI holds no source distribution
for 0.0.6, as for the earlier releases. Checked on 9 December 2026: PyPI's `loupmd-0.0.6-py3-none-manylinux_2_28_x86_64.whl`,
89,636,559 bytes, has SHA-256 `f2e433a8df7fab7f70690b2f8437ea7788d4973540757e7c01ee6dac703af2bc`, the wheel of the
release build above. The tag `v0.0.6` (on `0770aee`) and the GitHub release, with the wheel, the source tarball and
`SHA256SUMS` of that build, were made the same day. `release/v1` moved on after the tag: the LAMMPS integrators of
pull request #6 (`9630232`, merged as `eda9f0f`) are not in 0.0.6. No install by name from PyPI was run.

## Not checked

- The wheel on any GPU but the RTX 5060 Ti, in particular the colleague's RTX 4000 Ada and the 4,924,800-atom cell
  itself. The code for compute capability 8.0, 8.6, 8.9, 9.0 and 10.0 was compiled from the same sources and not run
  from the wheel. The fix changes no code that differs between them.
- The full GPU tier, the LAMMPS tests, the acceptance tier, `loupgym` from the wheel (no change since 0.0.5).
- Timings.
