# Changelog

## 0.0.14 — 2026-12-18

- **1.001B-atom exact-FP32 moving MD in pure host RAM (`3.46×` faster, zero SSD):**
  - Eliminated `~134 GB` of duplicate/dead host arrays during `1B`-atom setup and MD (`loupmd/_core.py`, `loupmd/tiled_engine.py`, `loupmd/simulation.py`, `src/engine.cu`).
  - Parallelized `src/tile_plan.cu` (`4.94×`: `10M` `1244.7 → 251.8 ms`, `1.001B` `122.6 s → 30.34 s`, bit-identical hash `d8784e9b8c1dccd7`).
  - Added automatic hugepage pageable-RAM host-wavefront pool (`hstate_pageable` fallback above `55%` of `MemAvailable`), automatic `4 → 3 → 2` `wpipe` ring-slot shrink, persistent `HostThreadPool`, zero-skin `stream_lists`, 4-slot async `host_whole` pinned rings, and adaptive `FALLOC_FL_PUNCH_HOLE` for opt-in `mmap` SSD spill.
  - Added automatic Tier-4 `auto_wave_thin()` and `slack: 1 → 0` fallback so users never have to set `LOUP_TILE_WAVE_THIN` or `LOUP_TILE_WAVE_SLACK` manually.
  - **Measured on RTX 4000 Ada 20 GB (`murphy`, `OMAT-0-M`, `SrTiO₃`, 250 GiB RAM):** `1,001,008,125` atoms in pure hugepage host RAM at **`2.758 µs/atom-step`** (`2,761.17 s` step, `3,371.78 s` setup+step0, `17.35 GiB` VRAM, `242.41 GiB` RSS, zero SSD / zero swap; `3.46×` faster step and `4.05×` faster setup than `0.0.13`'s NVMe `mmap` run).
- **Full triclinic wavefront support (`src/tile_plan.cu`):**
  - Occupied interplanar spacing product in `rule_grid()`/`fit_grid()`, general triclinic `best_sweep_axis`, and conservative Cartesian point-to-AABB ghost pruning (`!g.ortho`).
- **Kernel speedups (default ON, exact parity):**
  - **Zero-copy `cufftPlanMany`/`hipfftPlanMany` FFT batching** (`src/polar_mesh.{hpp,cu}`, `LOUP_POLAR_MESH_BATCH=0` to disable): cuts `features()` 6 → 3 calls and `features_bwd()` 6–8 → 2–3 calls. **8/8 ABBA wins** on RTX 4000 Ada: `POLAR-1-S` `water_648` **`-4.66%`** (FP64) / **`-1.33%`** (FP32), `POLAR-1-M` `water_648` **`-1.92%`** (FP64) / **`-0.63%`** (FP32), `water_13824` `-0.50%` (FP64) / `-0.19%` (FP32); exact FP64 parity (`|ΔE| = 0`, `dF = 7.46e-9`).
  - **`sm_89` `H2 auto` tile selector fix** (`src/hgemm2_tiles.cuh`, 0 ULP bit-identical): removes the suboptimal `64x64_128C` forced fallback on `MH-1` gated/row projections (`64x128_128C` where eligible, else `stock`), recovering **`-1.71%` to `-1.74%`** (`-0.46 ms/step`) on `MH-1` `5,000` SrTiO₃ (`leto` & `murphy` mirrored ABBA; ties `64x128c` on `OMAT-0-M` and beats `stock`/`64x128`/`w2t`).
  - Confirmed `LOUP_POLAR_MESH_FP32=1` win on previously untimed `sm_86` (RTX A4000, `coraline`): `-1.93%` (`POLAR-1-S` `648`), `-2.18%` (`POLAR-1-M` `5,184`), `-3.94%` (`POLAR-1-M` `13,824`, `dF ≤ 2.62e-5`).

## 0.0.13 — 2026-12-17

- **1B-atom single-GPU host-wavefront moving MD (exact FP32):**
  - Added on-the-fly GPU tile neighbor-list rebuilding (`stream_lists`, default when `host_lists` is active; override via `LOUP_TILE_STREAM_LISTS=0`), eliminating host-pinned edge arrays and per-tile `row_ptr` GPU storage.
  - Added host-resident whole-system state (`host_whole`) for host-wavefront mode, eliminating GPU `whole_pos`, `ref_pos`, `forces`, `row_atom`, and `img` allocations (`<14 GiB` device state even at `1.001B` atoms).
  - Replaced fixed-block host-wavefront pool allocation with a coalescing variable-size free-list allocator and fixed `row_slot` VRAM accounting in `host_state` mode.
  - Added exact-FP32 SSD-backed `mmap` host-wavefront pool support (`LOUP_TILE_HSTATE_MMAP=<dir>`) with auto-unlinked temp files and `MADV_SEQUENTIAL`.
  - Streamed `TileDomain` construction one tile at a time (`O(1)` setup host RAM), made `TiledEngine.set_state` zero-copy, and dropped duplicate `atoms.arrays["momenta"]` during tiled runs.

## 0.0.12 — 2026-12-16

- **Host-wavefront moving MD scaling (`131M–155.9M` atoms on single 16–20 GB GPUs):**
  - Fixed a VRAM collision in `loup_tiled_set_state` / `loup_tiled_run` (`src/engine.cu`): `tiled_set_state_impl` now calls `h->free_system()` before allocating `TiledMD` GPU buffers (with rollback on OOM), `tiled_run_impl` frees stale tiled workspace and resets `md->receivers = 0` when VRAM is tight before allocating Langevin `rnd_vel`/`rnd_pos`, and `evaluate_tiled_impl` releases unused `h->tiled_md` on host calls.
  - Updated `TiledEngine` (`loupmd/tiled_engine.py`) so `_push()` passes the user-requested `receivers` cap (`0` when auto) instead of the pre-`TiledMD` `evaluate()` cap, `run()` falls back seamlessly to the host integrator if GPU-resident `TiledMD` OOMs at step 0 while keeping host-wavefront GPU force evaluation, and the host Langevin step updates in-place to minimize transient host RAM at `100M+` atoms.
  - **Measured single-GPU moving 300 K MD (`OMAT-0-M`, `SrTiO3`):** `155,889,360` atoms on RTX 4000 Ada 20 GB (`16.95 GiB` VRAM, `185.79 GiB` RSS, `4.813 µs/at`) and `130,990,365` atoms on RTX A4000 16 GB (`13.94 GiB` VRAM, `148.59 GiB` RSS, `4.269 µs/at`), up `13.3×–15.8×` from `9.84M`.

## 0.0.11 — 2026-12-15

- **Foundation-model High-Precision MD speedups (strict 3× FP32-vs-FP64 gate, default ON):**
  - **L1 convolution (Plan 1A + 1B):** Sparse-layout L1 forward (`LOUP_LAB_FORWARD=sparse` default) and combined force-matrix K L1 reverse (`LOUP_LAB_REVERSE=combined` default; `planes_comb` at `REG:64 STACK:0` on `sm_80`/`sm_90`/`sm_120`, `gconv_bwd_L1_comb` on `sm_89`), HBM-auto `LOUP_CONV_EXPAND` (`sm_80`/`sm_90` only), and `LOUP_SMALL_EDGE_TILES` enabled on `sm_120` as well as `sm_80`.
  - **Product & multi-GPU dispatch (Plan 1C + E2/E3/E4):** Euler-identity symmetric product (`ae0a447b` FP32 + `_h2`, 2× occupancy), SO(3)-collapsed `dd662f9d` and `00dc9085` backward kernels, multi-GPU `gate_fwd_l1` and `lin_half_fold_tiles=min(sms, 36)` defaults, `LOUP_POLAR_HFOLD=15` default (`l=0/1/2` fold for `MACE-POLAR-1`), and `loupmd.export.compact_radial --svd --clean-subnormals` for exact (`<= 6.3e-7 eV/Å`) offline L0 compaction.
  - **Multi-arch `hgemm2` auto tile dispatch (`LOUP_LAB_H2=auto` default):** Calibrated `64x64`, `64x128_256s`, `64x128_128c`, and W2T tile selection across `sm_80`, `sm_89`, and `sm_120`.
  - **Measured High-Precision speedups vs 0.0.10:** A100 OMAT-0 5k `-7.8%` (`4.188 -> 3.861 ms`), OMAT-0 20k `-8.5%` (`16.588 -> 15.181 ms`), MH-1 5k `-4.6%` (`11.005 -> 10.500 ms`); Blackwell RTX PRO 6000 OMAT-0 5k `-3.4%`, MH-1 5k `-6.8%` (`5.757 -> 5.364 ms`), POLAR-1-M 4k `-1.3%` (`-2.4%` with `--svd`); L4 OMAT-0 5k `-1.8%`.
- **Cleanly separated Opt-In Low-Precision Mode (`LOUP_LOW_PRECISION=1|fp16|2mma`, default `0`):**
  - Pairs `fp16` (or ultra-accurate `2mma`) tensor-core GEMMs with arch-calibrated low-precision L1 convolution (`h2bwd` `half2` backward + 8B `C^0` quadratic table on `sm_80`/`sm_90`; `tbl` 8B `C^0` quadratic table + FP32 1A/1B on `sm_120`/`sm_89`).
  - **Measured Opt-In Low-Precision speedups vs 0.0.10:** A100 **1.32×** OMAT-0 5k/20k (`4.188 -> 3.174 ms`) & **1.50×** MH-1 5k (`11.005 -> 7.334 ms`); Blackwell G4 **1.12×** OMAT-0 5k & **1.36×** MH-1 5k (`5.773 -> 4.236 ms`); L4 **1.18×** OMAT-0 5k & **1.53×** MH-1 5k (`47.276 -> 30.848 ms`), with `dF_rms = 0.60–0.90 meV/Å`, 100% finite 0.80 Å close contacts, and 10 ps NVE excursion `0.036–0.060 meV/at`.
- **Correctness & fixes (from `fix/paper-v0011`):**
  - Fixed `POLAR-1-L` `H2_LR` default, unconditional non-finite kinetic-energy guard, and vacuum wavefront check; added forced `conv_fwd_variant=0` coverage to `tools/dev/test_gate.py`.

## 0.0.10 — 2026-12-15

- **OMAT-0 and MH-1 foundation-model MD speedups on the shared CUDA + ROCm/HIP engine (`5686373`):**
  - Receiver-plane layer-1 backward convolution (`LOUP_CONV_PLANES`, automatic from 5,000 atoms on A100), optional
    predecoded backward radial spline table (`LOUP_CONV_EXPAND`), small-edge reverse tiling (`LOUP_SMALL_EDGE_TILES`,
    automatic up to 160 atoms on A100), wide CUDA MMA projections (`LOUP_H2_WIDE`) and fused later-layer gate stores
    (`LOUP_GATE_FWD_L1`) for large MH-1 systems on A100, plus a separate opt-in compact MH-1 radial exporter
    (`loupmd.export.compact_radial`) certified on both value and derivative (`<= 1e-7` relative). ROCm/HIP keeps its
    native matrix kernels and compiles with zero CDNA register spills.
  - Motion-aware per-step MD graphs by default for foundation models (`LOUP_MD_ADAPTIVE_MARGIN`, on by default on CUDA
    cc 8.0 and 12.0; the half-skin neighbour-list validity check still runs on every step). Multi-step burst graphs
    (since `0.0.4`) now default to ILMLIP students only (`LOUP_BURST_MD=1` restores bursts for all models), recovering
    15–50% MD speed on foundation models (RTX 4000 Ada, Langevin 300 K: `MACE-POLAR-1-M` NaCl 216 `5.23 -> 3.50`
    ms/step, NbCl5 `27.5 -> 26.4`; `MH-1` NaCl 216 `1.72 -> 1.45`, NbCl5 `13.1 -> 11.2`).
- **MACE-POLAR-1 speedups and numerical safety fixes:**
  - Split `LOUP_POLAR_H2` into `LOUP_POLAR_H2_LR` (long-range head row GEMMs, default on NVIDIA cc 12.0, 8.9, 8.6 and
    8.0) and `LOUP_POLAR_H2_BB` (backbone row GEMMs, now on by default on NVIDIA cc 12.0, 8.9 and 8.6 for `lmax_x <= 1`
    models `POLAR-1-S`/`M`, opt-in for `lmax_x >= 2` such as `POLAR-1-L`; 0.84–0.89× MD step on RTX 4000 Ada and RTX
    A4000; together with the burst fix, `POLAR-1-M` NaCl 216 MD on RTX 4000 Ada drops from 5.2 to 3.0 ms/step).
  - Made `LOUP_W2T_HALF` and `LOUP_W2F_HALF` opt-in (`=1`) for long-range models, avoiding binary16 gradient overflow on
    `POLAR-1-S` from 1,728-atom NaCl cells onward.
  - Fixed MD runs continuing silently with NaN velocities when forces turned non-finite while the potential energy
    stayed finite: `run_md_loop` now stops the block with an error on non-finite kinetic energy/velocities and drops the
    two-half GEMMs for that engine.
  - Smooth-PME k-space mesh in FP32 (`LOUP_POLAR_MESH_FP32`, float grid and R2C/C2R cuFFT/hipFFT transforms; k-space
    factors, energy/virial sums, and gather stencil sums remain FP64) is now on by default on NVIDIA cc 12.0, 8.9 and
    8.6 (falls back to FP64 if R2C/C2R is unavailable). Passes the 3× accuracy gates (`POLAR-1-S` 6/6, `POLAR-1-M` 18/18,
    within `7e-7 eV/Å` of the FP64 mesh; RTX 4000 Ada `POLAR-1-M` NaCl 13,824 MD `191.7 -> 180.7` ms/step, direct sum
    `209.3`).
  - Reverse smooth-PME mesh reuses forward per-atom u-space field gradients and Hessians (576 B/atom), cutting FFTs per
    POLAR-1 call from `38 -> 26` (`30` with stress); exact (FP64-mesh gate digits preserved; RTX 4000 Ada `POLAR-1-M`
    NaCl 13,824 MD `180.7 -> 177.0` ms/step, NaCl 4,096 `53.8 -> 52.3`, tying the direct sum at `52.7`).
  - Fixed wheel-installed `libcufft.so.12` / `libhipfft.so` not being preloaded before `loup_create` under default
    `LOUP_POLAR_KSPACE=auto` in fresh zero-torch environments without a system CUDA 13 toolkit (`LoupEngine.__init__`
    now preloads cuFFT/hipFFT before `loup_create` unless `LOUP_POLAR_KSPACE=direct`, and `pme::cufft_api()` retries
    `dlopen` instead of permanently caching an initial lookup failure).
- **Generic convolution rank-3 Cartesian backward (`lx=2` models):**
  - `gconv_bwd_L2` (`OFF23-L`, `POLAR-1-L`, `OMOL-0 XL`) now evaluates the last two `x`-degree-2 paths `(2,1,3)` and
    `(2,3,3)` as symmetric traceless rank-3 Cartesian forms, dropping edge spherical harmonics, `dY[16]`, the 16-value
    shared-memory fold, and `sh16_grad` (`sm_89` SASS `1,416 -> 944`, static shared memory `256 B -> 0`). Exact to
    run-to-run float32 noise; `OFF23-L` water MD is 3% faster on RTX 4000 Ada (`31.83 -> 30.77` ms/step).
- **Integrators and bugfixes:**
  - Exported `lm.integrators.BAOAB` (LAMMPS `fix baoab`, Leimkuhler and Matthews) with an optional Langevin barostat
    (`pressure_GPa`, `barostat_tau_fs`, `cell_mode`: `fix baoab` + `fix press/langevin`, engine kind
    `LOUP_BAOAB_PRESS_NPT`, scheme `baoab_press`; experimental, refused in tiled mode and with fixed atoms) and added
    tiled device-loop support for `BAOAB` NVT. Updated docstrings, `include/loupmd.h`, run reports, and documentation to
    match LAMMPS's fix equations (used since `0.0.7`).
  - Fixed `lm.md(..., integrator=record, timestep_fs=0.5)` ignoring an explicit `0.5` when the record had another
    timestep; any explicit `timestep_fs` differing from the record's timestep is now refused.
  - Fixed NPT accuracy gates (`check="gate"`) ignoring `GateConfig.strain`: constant-pressure gates now evaluate the two
    cell-strained copies (`1 ± strain`, default `0.02`).
  - `Simulation.relax` now refuses runs with capacity mode `tiled` or `wavefront` up front (`PlanRefused`) instead of
    attempting a whole-cell evaluation.
- **Licence alignment:**
  - The engine's integrator kernels (`src/integrator.cu`, `src/cell.cu`) follow LAMMPS's fixes (since `0.0.7`) and are
    now licensed under `GPL-2.0-only`, so the compiled engine library (`libloupmd.so`) is distributed under
    `GPL-2.0-only` as a whole (`LICENSES/GPL-2.0-only.txt`, `NOTICE.md`). LoupMD's own code remains `MIT`, the
    ASE-derived optimisers and minimiser remain `LGPL-2.1-or-later`, and the CUTLASS tensor-core GEMM kernels remain
    `BSD-3-Clause`.

## 0.0.9 — 2026-12-12

- **MACE-POLAR-1 zero-extra-pass multipole readout and inhomogeneous external electrostatic field coupling** (`1afef86`,
  Batatia et al. 2026, arXiv:2602.19411):
  - Added C ABI entry points `loup_get_charges`, `loup_get_charges_device`, `loup_set_external_field`, and
    `loup_get_external_field_adjoint`, exposed on `LoupEngine` and `ForceField` (`get_charges`, `get_charges_device`,
    `set_external_field`, `clear_external_field`, `get_external_field_adjoint`).
  - Supports per-atom smeared external potentials (`phi_ext`), gradients (`grad_phi_ext`), and optional symmetric
    Hessians (`hess_phi_ext`) with exact total energy adjoints and conservative nuclear forces across both direct
    k-space and smooth-PME mesh paths (`POLAR-1-S` and `POLAR-1-M`), restoring the zero-overhead default path when
    cleared.
- **Single-source AMD ROCm / HIP backend and dual-backend wheel binaries:**
  - Single-source HIP build (`make GPU=hip`, `make wheel-hip-lib`, `tools/build_hip.sh`) targeting `gfx90a` (MI200),
    `gfx942` (MI300), and `gfx1100` (RDNA3) across the MD engine (`libloupmd.so`, `label-lib`), Python runtime
    auto-selection (`LOUP_GPU=hip|rocm|cuda`, `LOUP_ARCH`, `LOUP_LIB`, `loup_gpu_backend()`, `amd-smi`/`rocm-smi`,
    `ensure_fft`/`libhipfft`, `loupmd doctor` ROCm checks), `hipcc` kernel plugins (`loupmd build-kernels`), JIT
    product codegen (`loupmd/export/gen_product.py`), LAMMPS `ML-LOUPMD` / `loupmd/kk` (`Kokkos::HIP`), offline
    static audit (`tools/check_rocm_port.py`), and offline register census (`make GPU=hip hip-census`).
  - Two-stage Rocky Linux 8 `manylinux_2_28` wheel build (`tools/release/Dockerfile.wheel-rocm` + `Dockerfile.wheel`)
    shipping both `loupmd/_lib/libloupmd.so` (CUDA 8.0–12.0) and `loupmd/_lib/hip/libloupmd.so` (ROCm `gfx90a`,
    `gfx942`, `gfx1100`) under PyPI's 100 MB limit. Compiled and linked with ROCm 7.2.4 with zero undefined symbols;
    AMD GPU hardware validation pending (`docs/guide/rocm.md`).
- **Standalone `loupgym` split:** Extracted `loupgym` and its three native training libraries (`libloupmd_ft.so`,
  `libloup_lrsk_full_train_v3.so`, `libloupstrain.so`, `loupstrain_cli`) into its own repository and distribution
  ([FZWINGEL-UBT/LoupGYM](https://github.com/FZWINGEL-UBT/LoupGYM); install via `pip install loupgym` or
  `pip install "loupmd[gym]"`), keeping `loupmd` a standalone MD/inference package and enabling dual CUDA + ROCm
  wheels for both packages under PyPI's 100 MB limit.

## 0.0.8 (10 December 2026)

- Fixed: the fine-tuning library (`loupgym`, `libloupmd_ft.so`) of the 0.0.7 wheel does not load: it links POLAR-1's code without its smooth-PME mesh (`undefined symbol: loup::PolarMesh::energy`). The library now links `polar_mesh.o` too.
- The wavefront's row pool in host memory keeps four tiles' copies in flight each way instead of two: another 5% faster on an RTX 5060 Ti (`LOUP_TILE_WAVE_RING`).
- The wavefront's row pool in host memory packs its blocks and runs its host-side copies a sweep ahead: 24% faster on an RTX 5060 Ti (3.4M OMAT-0 atoms), 11% on an RTX 4000 Ada (26.8M), a quarter to a third less pinned memory, and larger tiles where the host memory binds (29M atoms on 39 GiB: 8,192 instead of 6,144 receivers).
- Tiled calls keep the build's positions (only the skin check reads them) in float32, and the tiled MD allocates the Langevin noise arrays only for the integrators that use them: 12 B fewer per atom in every tiled call and 68 B fewer in tiled NVE, CSVR, NHC and MTK runs; trajectories and energy drift are unchanged.
- MACE-POLAR-1's tiled calls run the long-range part's per-atom work in chunks where the whole of it does not fit: POLAR-1-M holds 110,592 NaCl atoms with the layer state on a 16 GB card (was 54,872) and 262,144 with it in host memory, POLAR-1-S 512,000 / 681,472 (was 140,608); `LOUP_POLAR_CHUNK=0` turns it off, `LOUP_POLAR_CHUNK=<rows>` forces it.
- The wavefront plan uses layers twice as thin along its axis: its row pool is about a third smaller, and the 5060 Ti runs 20,480,000 OMAT-0 medium atoms with the layer state on the GPU (was 10,985,000 in 0.0.7); `LOUP_TILE_WAVE_THIN=1` keeps cubic blocks.
- MACE-POLAR-1's tiled host state overlaps its host copies and adds with the sweeps (POLAR-1-M 46,656 atoms 7% faster); `LOUP_TILE_HOST_PIPE=0` turns it off.
- Tiled calls keep 12 B per tile row instead of 56 and share the tiled MD's position and force arrays: 13,720,000 OMAT-0 medium atoms fit the 5060 Ti's device state (was 10,985,000).
- Tile lists in host memory take 3 B per edge instead of 8 (about 310 instead of 820 B of pinned memory per atom); `LOUP_TILE_HOST_EDGE3=0` keeps 8 B.
- The wavefront's row pool in host memory overlaps its copies and host work with the sweeps, as the plain host state does: 12% (MH-1) to 32% (OMAT-0 medium, 1.08M atoms) faster on an RTX 5060 Ti; `LOUP_TILE_HOST_PIPE=0` keeps it sequential.
- The tiled capacity plan tries the layer state in host memory (the plain host state, then the wavefront's host pool) where its estimate found a cap that the exact plan does not fit, instead of refusing; the refusal names the host memory share where that stops it.
- Tiled calls with the layer state in host memory (the host state and the wavefront's host pool) fold the skip chain too, except for MACE-POLAR-1: MH-1 17% (host state) and 37% (host pool) and OMAT-0 medium 2-3% faster on an RTX 5060 Ti, and MH-1 cells of 2.5-5 million atoms now plan on it.
- Tiled calls in the wavefront order fold the skip chain of two-layer models on GPUs that build the fold (the RTX 5060 Ti), as the plain order on the device did: MH-1 15% and OMAT-0 medium 4% faster there; `LOUP_TILE_FOLD=0` keeps them unfolded.
- `LOUP_DEBUG_PLAN=1` also prints each receiver cap the tiled capacity plan tries (device memory against the allowed figure, the host state's pinned memory against its share) and the chosen plan's device bytes per atom by item.

## 0.0.7 (9 December 2026)

- Changed: the engine's integrators, thermostats and barostats follow LAMMPS's equations, coefficients and step order
  (`fix nve`, `fix langevin`, `fix temp/csvr`, `fix nvt` / `fix npt`, `fix temp/berendsen`, `fix press/berendsen`,
  `fix press/langevin`) in place of ASE's, with `fix baoab` as `LOUP_BAOAB` (NVT) and `LOUP_BAOAB_PRESS_NPT`;
  stochastic draws stay on the GPU's Philox stream. The saved state's step counter counts the steps taken (a
  Langevin run of n steps had counted n + 1), and a Langevin run resumed from `loup_export_state` /
  `loup_import_state` continues the uninterrupted run's trajectory and noise stream: setup recovers the mid-step
  velocity the uninterrupted run takes its drag from (LAMMPS's own restart recomputes it from the end-of-step
  velocity instead).
- `loupgym finetune --backend pytorch` takes the distillation recipes' optimizers: `--optimizer adamw|adam|muon|soap`
  and `--optimizer-options JSON` (the keys of a recipe's `optimizer` block). `muon` and `soap` run
  `fasttrain.muon.MuonAdam`, one per parameter group, on the per-path matrices of e3nn linears and tensor products,
  the radial MLPs and the symmetric contractions (`finetune.optim.finetune_matrix_views`); CuEquivariance is off
  for them. `MuonAdam` takes an optional `views` rule and works without Adam tensors.
- `loupgym finetune --swa-epochs N --swa-lr LR` (both backends): a stage of constant learning rate and 20x
  energy weight (the CUDA backend: its tail weights) after `--epochs`, whose per-epoch weight average is the result.
  With `--backend cuda`, `--optimizer` takes `adamw` or `soap` and `--optimizer-options` the CUDA trainer's options
  (below); `muon` and `adam` need `--backend pytorch`. Defaults leave fine-tuning as it was.
- `--optimizer-options` takes the same names on both backends: with `--backend cuda` the PyTorch recipe's `betas`,
  `soap_betas`, `cautious` (`""` / `"adam"`) and `amsgrad` become the CUDA trainer's `adam_b1/2`, `soap_b1/2` and
  flags, the keys PyTorch's `soap` ignores are dropped, and what the CUDA trainer does not do (another `eps` or
  `betas` for its AdamW, whose constants are fixed; `soap_eig="eigh"`; `cautious="all"`; `muon_wd`) is an InputError
  instead of being ignored.
- The CUDA fine-tune library times its optimizer steps on the GPU (`mace_ft_optimizer_time`); the log and
  `report.json` (`optimizer_time`) give the ms per step and the share of the training batches' time.
- Pure-CUDA fine-tuning (`libloupmd_ft.so`, `loupgym.finetune(..., backend="cuda")`): a stress loss (virial from the
  force pass's edge derivatives, ASE sign, ZBL included; refused for `PolarLR` models), per-frame weights
  (`frame_weight` info key, `train_weights`, replay groups with their own weights), the E0 fit on composition
  fractions with a truncated SVD (`e0_fit="fractions"`) with the replay references shifted alike, and blocked SOAP
  (`optimizer="soap"`) with the Loup-T student's kernels. SOAP splits every matrix side above `soap_max_dim` (128)
  into tiles (`soap_split`), so MH-1's 512- and 2048-wide sides are preconditioned too, and clips on the same
  lr-factor-weighted gradient norm as AdamW. Stresses agree with MACE float64 and `libloupmd.so` to 1.5e-7 eV/Å³;
  the parity gate checks stresses. On NaMOCl4's round-0 MH-1 data the AdamW engine reproduces the PyTorch
  `ft_mh1.py` run (valid F 41.95 against 41.06 meV/Å) in about 2 minutes of training instead of about 70; see
  LoupGYM's fine-tuning page for the SOAP screen and the recommended settings (`recipe="soap"`: tiled SOAP, valid F
  37.3 against AdamW's 44.0 meV/Å). `--recipe` and `--cuda-option KEY=JSON` on the CLI.
- `loupmd.ase.ref_calculator.LoupRefCalculator`: a float64 CPU ASE calculator on a `.loup` bundle (the reference
  executor of `loupmd.export.ref_generic`), for scoring fine-tuned bundles, which have no exact MACE `.model`
  counterpart. Agrees with MACE float64 on an untrained MH-1 bundle to 1e-5 meV/atom and 3e-6 eV/Å.
- `loupgym loop` (experimental): the closed active-learning loop's tools for distilled students: the replay
  benchmark on a synthetic twin, LoupDFT labelling into a label store, and its status (LoupGYM's Active learning page).
- Per-atom node features: `ForceField.features(atoms)` (`LoupEngine.evaluate_features`, C API `loup_feature_width`
  and `loup_evaluate_features`) returns every layer's invariant (l = 0) node features per atom, `[n_atoms, width]`,
  as mace-torch's `get_descriptors(atoms, invariants_only=True)`, from one extra energy-only pass outside the captured
  graphs; the force pass and the MD steps are unchanged. Against MACE float64 the largest deviation per layer is
  2e-7 to 1.8e-5 of the layer's largest feature (MACE-MH-1, OMAT-0 medium, MPtrj-2022.9, OFF24 medium; MH-1's second
  layer the largest, 3 to 5 times MACE float32's own), alike with the chain fold, the compact layers, the species
  tables and the two-half GEMMs on or off. Generic MACE models without long range; MACE-POLAR-1, the ILMLIP students
  and tiled execution are refused.
- MACE-POLAR-1's k-space can run on a smooth-PME mesh with FP64 cuFFT transforms (order 8, grid spacing at most
  0.7 Å). The idea is taken from ERStream (Yu, Chen and Zhong, "Scaling charge-aware machine learning molecular
  dynamics through memory-bounded GPU streaming", arXiv:2611.37665v1, Methods Eq. 5-6); the mesh is built from the D3
  dispersion mesh's B-splines and cuFFT loader, now shared (`src/pme_common.cuh`). It passes the 3x gate on
  POLAR-1-S, -M and -L crystals with `LOUP_POLAR_FOLD` both ways. Which path is faster depends on the size, the model
  and the GPU (POLAR-1-M's MD step on the mesh: 1.60x the direct sum's time on NaCl 216 and 0.93x on 13,824 atoms on
  an RTX 5060 Ti, 1.31x and 0.80x on an A100), so by default (`LOUP_POLAR_KSPACE=auto`) the engine times both at the
  system's size in its first pass and keeps the faster; `direct` and `mesh` force one, `LOUP_DEBUG_POLAR_KSPACE=1`
  prints the timings. Design and attribution: `ERSTREAM_IDEAS.md`.
- MACE-POLAR-1 runs in the tiled call (`evaluate_tiled`): the message-passing layers tile by
  tile, the long-range part as one whole-system stage between the forward and the backward sweeps, after ERStream's
  electrostatic barrier (Sec. II.A, Algorithm 1). On an RTX 5060 Ti POLAR-1-M runs 46,656 NaCl atoms in tiles,
  where the whole system would need 32 GB, and POLAR-1-S 110,592 atoms (34 GB whole). With the host state
  (`LOUP_TILE_HOST_STATE`, or the plan where nothing fits on the device) every layer's output stays in pinned host
  memory and the long-range stage reads it over the bus: POLAR-1-M 46,656 atoms in 9.0 instead of 10.5 GB, 1.7 instead
  of 0.7 s per call. The wavefront mode is accepted and runs these models in the plain tiled order. LAMMPS's domain
  decomposition stays refused for long-range models.
- Born effective charges of MACE-POLAR-1 (`LoupEngine.born_charges`, `loup_born_charges`, `loup_born_charges_tiled`;
  off the MD path), after ERStream (Methods Eq. 7): Z* = dμ/dr from the model's final charges and atomic dipoles,
  every dependence differentiated by seeded backward passes (`loup_charge_gradients[_tiled]` for any linear function
  of the charges), in whole and tiled calls, device or host state. The default frame is the derivative of MACE's own
  `dipole` (seven force passes, sum rule exact; its sums over a crystal's sublattices are the zone-centre Born
  charges); `frame="atom"` takes each atom's minimum-image frame (three passes per atom, `atoms=` picks some). No
  calibration factor: against DFPT see `ERSTREAM_IDEAS.md`. A seeded pass whose adjoints leave binary16's range drops
  the two-half FP16 GEMMs, as a non-finite evaluation does.
- The tiled call drops the two-half FP16 GEMMs and runs again when a result is non-finite, as the whole call does.
- Fixed: the 0.0.6 wheel crashed on A100s (illegal memory access in most MD runs). The cause was the release image's
  compiler, CUDA 13.3.1 (nvcc V13.3.73): the same sources built with 13.3.0 or in WSL run clean. The release build
  (`tools/release/Dockerfile.wheel`) is pinned to `nvidia/cuda:13.3.0-devel-rockylinux8`, and every release wheel is
  run on an A100 before it ships.
- Per-GPU defaults from a screen on six GPUs (`tools/dev/gpu_screen.py`: every GPU-gated switch flipped, the
  alternative tensor-core cubins, seven foundation models and MACE-POLAR-1-M, ABBA order, a fresh plan cache per run)
  on an RTX 5060 Ti (12.0), RTX 4000 Ada (8.9), RTX A4000 (8.6), A100 (8.0), H100 (9.0) and B200 (10.0):
  - H100 and B200: the skip-chain fold is on for short-range models (0.21-0.66 of the step on H100, 0.20-0.64 on
    B200); for MACE-POLAR-1 the POLAR fold (0.82 / 0.80) and the own-SGEMM extensions (0.96 / 0.85) are on.
  - B200: tensor-core GEMMs (`gemm_tc_hyb_sm100.cubin`, TF32 + FP16 hybrid; until now a B200 ran every GEMM in
    float32): 4-14% of the step. The one-pass neighbour rebuilds and the hoisted NVE / Langevin step kernels are on
    for compute capability 10.0 as on 8.0 and 9.0 (rebuilds 1.53-1.91x, NVE steps 1.86x, Langevin 1.53x faster).
  - Every GPU: `LOUP_GATE_FWD_L1` is off by default (MH-1 0.93-0.95 of the step, MACE-POLAR-1-M 0.86-0.91, the
    others unchanged), and MACE-POLAR-1's per-row two-half long-range GEMMs (`LOUP_POLAR_H2`) are opt-in (0.82-0.89
    of the MACE-POLAR-1-M step without them on 12.0, 8.9 and 8.6). The POLAR fold is also on for 8.6 and 8.9.
  - H100 and B200: the plain linear maps of short-range models on the two-half FP16 GEMMs (`LOUP_LIN_HALF`), as
    on the other GPUs: 0.95-0.99 of the step on H100, 0.92-0.99 on B200 (two rounds each).
- Kernels: the conv backward's lower paths with shared algebra and lazily loaded Q (no local-memory spills in
  `gconv_bwd_L1` / `gconv_bwd_L2lp`), the layer-0 force scatter folding a warp of one receiver's atomics into three,
  and the two-half FP16 GEMMs without the inner column test.
- `tools/dev/gpu_screen.py`: the per-GPU default screen above, for any new GPU.

## 0.0.6 (4 December 2026)

- Fixed: tiled runs of the OFF families (OFF23 S / M / L, OFF23b M, OFF24 M) could stop with "non-finite energy
  (nan) in the tiled call". Where the GPU's memory keeps the active edges of only some tiles in full, the others
  keep them in compact slots (8 B per edge) and restore them in later sweeps. The restore picked the radial table
  of each species pair by a rule older than the single shared table that models whose radial network does not see
  the species get (the OFF families), and read past that table: every force of such a tile was NaN. It showed on
  large cells only, at sizes that depend on the free memory (OFF24 medium water: 0.78M to 4.15M atoms on a 16 GB
  card, 4.9M atoms on a 20 GB one). The restore now uses the same rule as the compaction. With 0.0.5,
  `LOUP_TILE_KEEP_COMPACT=0` avoids it.

## 0.0.5 (3 December 2026)

- Fixed: bundles from `loupgym finetune` (the CUDA backend, 0.0.4) did not conserve energy. The trainer also trained
  the per-species rows of `L0.first_C0_*` that weigh the radial chain's constant column, a radial-MLP bias that MACE
  does not have and that exports leave at zero. That column is 1 up to the cutoff, so the energy jumped whenever a
  pair crossed `r_max`; forces cannot see the jump, and NVE runs heated up at a rate that does not depend on the
  timestep (an OFF24-medium fine-tune on 6,480 atoms: +123 meV/ps at 0.5 fs, +144 at 0.25 fs, against -2.6 and -0.1
  for the foundation model). The trainer now keeps those rows at their pretrained values. `loupgym repair BUNDLE -o
  FIXED.loup` zeroes them in a bundle that has them (every other byte unchanged), and the library prints a warning
  when it loads such a bundle. Retrained with the fixed trainer on the same data, the fine-tune drifts +4.2 meV/ps at
  0.5 fs and +0.3 at 0.25 fs; its test force error is 15.66 meV/Å (15.61 before), its energy error 0.45 meV/atom
  (0.35 before, 0.50 for the foundation model).
- Changed: the full-cell MTK barostat (`MTKNPT`, `lm.integrators.MTK` with `cell_mode="full"`) gives its
  Nose-Hoover chain the 6 degrees of freedom of the symmetric cell momentum, as ASE 3.30 does: the chain's first
  mass, its force and its energy in the conserved quantity use 6 kT where ASE 3.27 to 3.29 and LoupMD 0.0.4 used 9.
  The engine takes ASE 3.30's `MTKNPT` steps; ASE's older versions differ in the trajectory and in the conserved
  quantity. The isotropic barostat is unchanged.
- The release build compiles each file's GPU architectures in parallel (nvcc's `--threads`) and the engine and
  training libraries in one `make`.
- Distilled students on compute capability 9.0 (H100, H200) take the A100's launch settings and neighbour-list kernels,
  and launch their per-step kernels with programmatic dependent launch (`LOUP_PDL=0` turns that off). On an H200 the
  four benchmark students run at 22 to 26 ns per atom and MD step at real time steps on 3,900 to 5,200 atoms, against
  26 to 42 ns with 0.0.4. At about 320,000 atoms they run at 12.3 to 13.8 ns. Not timed on an H100.
- The students' kernels on compute capability 8.0 and 9.0: the polarisation edge kernels' radial sums, the sum-swap
  kernels (three species, and the 16-lane form) and the lf2 node backward. On an A100-SXM4-40GB a student's MD step
  takes 0.97 to 0.99 of before at real time steps (water 0.972, SrTiO₃ 0.983, `n3tbu_v1` 0.991, salt 0.994);
  0.0358 to 0.0442 µs per atom and step in a 500-step call. The cc 9.0 code is compiled from the same changes and not
  timed.
- `loupgym distill` can train a student's short range: `--contact-frames N` adds N teacher-labelled close-contact
  frames (intermolecular contacts by rigid-molecule moves, compressed bonds and closed angles, below the data's
  closest pairs, at `--contact-weight`, default 0.03), `--zbl-radii data` or `A-B=R,...` sets the ZBL radius per element
  pair, and `--zbl-switch` sets the ZBL energy at which the learned energy is switched off. This is the recipe that
  removed the water student's short-range wells (`water_zG`); the defaults keep the earlier behaviour (LoupGYM's
  Auto-distillation page, "Short range").

## 0.0.4 (29 November 2026)

- Distilled students: `.loup` bundles of `arch=ilmlip` (the FastLR-SK students that `loupgym distill` writes) run in
  the engine like the MACE models, MD loop and neighbour list included. A student can carry a built-in D3(BJ)
  dispersion term: fixed C6 with a force shift, coordination-number dependent C6, and a far-pair tail.
- The students' kernels and launch settings are tuned for the A100 (compute capability 8.0; the cc 9.0 code is
  compiled from the same changes and not measured on an H100 yet). On an A100-SXM4-40GB the four benchmark students
  run at 0.037 to 0.045 us per atom and MD step on 3,900 to 5,200 atoms at real time steps.
- MD runs no longer capture their CUDA graphs again after a neighbour-list rebuild that the host finishes (after a
  pipelined step, or inside a burst). The graphs that already hold the device rebuild stay valid there; until now all
  seven were captured again. At real time steps this takes 3 to 10% off a 500-step call of the students on the A100.
- New `loupgym` training package (`loupgym finetune`, `loupgym distill`) keeping `loupmd` free of training entry points:
  - Pure-CUDA foundation MACE fine-tuning (`libloupmd_ft.so`, zero PyTorch in training or inference) covering all foundation model families (density, residual, multi-head MH-1, OFF, OMOL-0, and POLAR-1 with `PolarLR`).
  - Automatic student distillation (`loupgym.auto_distill`) with ILMLIP / FastLR-SK pure-CUDA training and direct `.loup` bundle loading in `loupmd`.
  - `loupgym` ships in the `loupmd` wheel with its three training libraries (`libloupmd_ft.so`, `libloup_lrsk_full_train_v3.so`, `libloupstrain.so`) built for the same six GPU generations as `libloupmd.so`, its training recipes and the water protocol's launch script; `pip install "loupmd[export]"` brings the torch and mace-torch its trainers need. `loupgym --version` reports the wheel's version.
- The wheel's device code is compressed for size (nvcc's `--compress-mode=size`): the wheel with its four libraries is
  89 MB, against 127 MB with nvcc's default, under PyPI's limit of 100 MB per file, and the release build refuses a
  larger one. A GPU decompresses its own architecture's code when the library loads; this needs a driver from CUDA 12.4
  on, which the CUDA 13 runtime needs anyway.
- Fixed history-dependent energies, forces and stress when reusing an evaluator across periodic cell changes. The graph that rebuilds the neighbor list on the GPU now uses the current cell instead of replaying a previous cell's periodic images.
- `make CUDA_ARCH=sm_89 label-lib` builds `build/sm_89-label/libloupmd.so` without replacing the MD library. Set `LOUP_LIB` to that absolute path when qualifying teacher labels sensitive to convolution-table packing.
- Per-system MACE distillation: periodic engine labels with stress, two-phase training, gated bundle export and student-trajectory fidelity reports.

## 0.0.3 (24 November 2026)

- MACE-POLAR-1 takes the cell's total charge and spin multiplicity: `charge=` and `spin_multiplicity=`, or
  `--charge` and `--spin-multiplicity`, as for MACE-OMOL-0. Up to 0.0.2 the `polar1-*` models refused both and ran
  every cell as a neutral singlet. The model holds the summed atomic charges of its two spin channels to
  (Q + M - 1) / 2 and (Q - M + 1) / 2; the engine had both targets fixed at zero. Energies, forces and stress of
  charged and open-shell cells are gated against MACE with the same settings.
- `loupmd validate` with `--charge` or `--spin-multiplicity` on a `polar1-*` model compares the stress with a
  reference of the same charge and spin (the reference was computed for the neutral singlet).
- Faster kernels on the tensor cores. The products of the projections and linear maps run in FP16 with each operand
  split into two halves and FP32 accumulation, inside the same 3x accuracy gate; a system whose values leave
  binary16's range falls back to FP32 by itself. On an RTX 5060 Ti against 0.0.2 (before the last of these changes):
  MACE-MH-1 on 5,000 atoms of SrTiO3 30.6 to 23.4 ms per evaluation, on 216 atoms of NaCl 1.33 to 1.03 ms per MD
  step; MACE-OMOL-0 XL on 216 water molecules 21.3 to 16.6 ms; MACE-OMAT-0 medium and MACE-OFF23 medium 5 to 7%
  faster. MACE-POLAR-1's long-range products take the same kernels (MD steps 1.13 to 1.22 times faster again).
- The tuned defaults, until now those of compute capability 12.0 only, also apply on 8.9 (RTX 4000 Ada: 1.08 to
  1.88 times faster than its previous defaults), 8.6 (RTX A4000: steps at 0.63 to 0.92 of before) and 8.0 (A100:
  MACE-MH-1 at 0.81 to 0.86 of its previous step, MACE-OMOL-0 XL 0.82, MACE-POLAR-1 0.57 to 0.84, MACE-OMAT-0
  medium and MACE-MP-0b3 0.95 to 0.96 on large cells). Each was measured and gated on that GPU with a build of
  these sources; the wheel itself was run on the RTX 5060 Ti only.
- Tiled runs keep the gated layers' forward results for the backward sweep and fold the skip chain.
- `loup_evaluate` stages its upload and results without copy nodes.

## 0.0.2 (20 November 2026)

- The export extra installs torch 2.15.0 and mace-torch 0.3.17 on Python 3.11 and newer. Python 3.10 keeps torch
  2.14.1 and mace-torch 0.3.16, the last versions that support it. With torch 2.15 the CUDA libraries are those of
  cuda-toolkit 13.2.2 (13.0.3 on Python 3.10).
- mace-torch 0.3.17 is the first whose stress for the MACE-POLAR-1 models has the cell dependence of the
  long-range term. LoupMD's stress has always had it: against mace-torch 0.3.16 the two differed by about 0.02 GPa
  on a water box, against 0.3.17 they agree.
- The export extra installs `graph_longrange`, which MACE's POLAR-1 models are built on. With 0.0.1 a `polar1-*`
  model could not be exported after a plain `pip install "loupmd[export]"`. An environment without the package is
  now told what to install.
- Faster kernels for every model family. MD step times on an RTX 5060 Ti against 0.0.1's library (one A B B A
  round each, Langevin at 300 K): MACE-MP-0 medium on 1,080 atoms of SrTiO3 1.76 to 0.67 ms; MACE-POLAR-1-S on
  216 atoms of NaCl 1.30 to 1.12 ms; MACE-OMAT-0 medium on 5,000 atoms of SrTiO3 7.82 to 7.67 ms; MACE-OMAT-0
  small, MACE-OFF23 medium (water, 648 atoms) and MACE-MH-1 (NaCl, 216 atoms) 1.5 to 2.4% faster.
- One set of kernels. The kernels specialised to MACE-OMAT-0 medium are gone, since the generic kernels have
  overtaken them: `LOUP_GENERIC` and the `generic` argument of `loupmd.bundles` are ignored, and
  `loupmd validate --specialised` is refused. A bundle exported for the specialised kernels is refused with a
  message; the bundle cache exports it again by itself.
- LAMMPS. The folder `lammps/` of the repository holds the LAMMPS package ML-LOUPMD: `pair_style loupmd`,
  `pair_style loupmd/kk` for the KOKKOS package, and `run_style loupmd`, which lets the engine integrate between
  LAMMPS's output steps (`lammps/README.md`). It is built into LAMMPS and is GPL-2.0; it is not part of the wheel.
- LAMMPS, `run_style loupmd`: the engine runs its own integrator in place of the input's `fix nve`, `fix nvt`,
  `fix npt ... iso`, `fix langevin`, `fix temp/csvr`, `fix temp/berendsen` and `fix press/berendsen`, with
  `fix setforce 0 0 0` as held atoms and `fix momentum` as a centre of mass at rest. Such an input runs at the
  engine's own step time (measured on an RTX 5060 Ti: within 1% of the Python package's loop; LAMMPS integrating
  itself takes 1.04 to 1.27 times as long with `fix nvt` and 1.16 to 1.65 times with `fix npt`). A fix the engine
  has no integrator for is refused by name.
- LAMMPS, cells larger than the GPU: the three styles run them in tiles, as the Python package does. The pair
  styles take `capacity auto|whole|tiled|wavefront`, `receivers N` and `memory F`; `capacity auto`, the default,
  runs a cell whole when it fits and else in tiles, with the tile lists or the layer state in host memory and the
  wavefront schedule where the plan needs them. `run_style loupmd` then runs the engine's tiled MD (`fix nve`,
  `fix langevin`, `fix temp/csvr`, `fix temp/berendsen`, `fix nvt`, with `fix setforce 0 0 0` and `fix momentum`).
  The log says at the first step which mode runs and why. Measured on an RTX 5060 Ti: MACE-MH-1 on 50,820 and
  98,415 atoms of SrTiO3, which ran out of memory under LAMMPS before, now take 418 and 830 ms per step with the
  pair style, 425 and 845 with `loupmd/kk`, and 423 and 838 with the run style (the Python package: 420 and 836).
  Barostats run in tiled mode too: `run_style loupmd` takes `fix npt ... iso` and `fix press/berendsen` there and
  sets LAMMPS's box from the engine's cell, and with the pair style under LAMMPS's own `fix npt` the tile lists stay
  across the box's changes, where they used to be built in every step. Measured on an RTX 5060 Ti, MACE-MH-1 on
  50,820 atoms: 412 and 413 ms per step under `fix npt`, against 410 and 413 at a fixed cell with the virial in
  every step; before, 491 against 424.
- Tiled execution runs the barostats: `LangevinBAOAB`, `MTK` and `Berendsen` with a pressure run on the GPU in
  tiled mode with the whole cell's kernels, where 0.0.1 refused them. On 5,000 atoms in tiles they follow the whole
  cell's trajectory for 20 steps to 1e-7 A in the positions and the cell. A tiled restart carries the cell and the
  barostat's state, and the volume limits stop a tiled run as they stop a whole one. A tiled run with a dispersion
  term integrates on the host and still refuses a barostat. MTK on 50,820 atoms (MACE-MH-1, RTX 5060 Ti) took 411
  and 412 ms per step in tiles, against 410 and 411 for NVE.
- The tiled force call keeps its tile lists across small changes of the cell: they stay while the strain since their
  build leaves the atoms room within the skin, by the rule of the whole cell's variable-cell step. A caller that
  changes the cell in every step (LAMMPS's `fix npt` or `fix deform` through the pair style) no longer builds them
  in each. The C interface gains `loup_tiled_get_cell`; `loup_tiled_run` takes `LOUP_BERENDSEN_NPT`,
  `LOUP_BAOAB_NPT` and `LOUP_MTK_NPT`, and `loup_set_reference_volume` sets the tiled MD's V0.
- MTK with the centre of mass held (`fixcm`): the barostat's mass counted 3N degrees of freedom in the first call
  on an engine and 3N - 3 in later ones, so a run in blocks (output steps, `run_style loupmd`) and an unbroken run
  differed in the barostat's mass by 1 part in N. Every call now counts 3N - 3.
- The C interface gains `loup_evaluate_tiled`, the tiled force call. It is 0.0.1's `loup_debug_evaluate_tiled`
  under its public name; the old name stays.
- An evaluation between two blocks of a run (`loup_evaluate` after `loup_run`, as at every output step) no longer
  makes the engine capture its step graphs again: output every 10 steps cost 0.92 ms per step on a 320-atom cell
  and costs 0.73 now.
- The C interface gains `loup_compute_device` (an evaluation on position and force arrays that stay on the GPU),
  `loup_cutoff`, `loup_species` and `loup_set_evaluate_ahead`; nothing else in it changed (interface version 1).
  `loup_evaluate` on an unchanged cell is one launch on the GPU, with no blocking transfer.
- A system too large for the GPU now fails with "out of memory" under WSL 2 as well, where the driver used to
  accept the allocations and page them out to system memory: a step then took minutes, and the card stayed full
  until the run was stopped. Measured on an RTX 5060 Ti: MACE-MH-1 on 98,415 atoms, whole, used to fill the card;
  now it is refused within about 2 s, and the caller can go on with `capacity="tiled"` (the MACE-POLAR-1 models,
  which are not tiled, with a smaller system). This concerns `capacity="whole"`, the LAMMPS pair style and the
  MACE-POLAR-1 models, which the capacity plan does not cover.
  An allocation is refused when it is larger than the card's free memory as NVML reports it.
- On RTX 50-series GPUs a system whose neighbour list is not rebuilt within 50 steps (a crystal near its lattice, a
  short run, LAMMPS's pair style under `fix npt`) now gets the faster convolution kernel as well: the kernel
  variants are timed then, instead of only at the first rebuild. MACE-OMAT-0 medium on 5,000 and 10,000 atoms of
  SrTiO3 from rest: 2.2% faster per step; MACE-MH-1: 0.8%.
- An engine freed in another thread no longer breaks a run. Python's garbage collector can free an engine in one of
  the package's output threads while another engine starts a run; that run could fail ("operation failed due to a
  previous error during capture"), the next engine could not be created, or the process crashed. An engine may now
  be freed in any thread while others run.
- Every bundle is exported again on its first use (the cache key changed, and a bundle now carries the source of
  its product kernels). A kernel plugin built by 0.0.1's `loupmd build-kernels` is not loaded: build it again.

## 0.0.1 (18 November 2026)

The first public release of LoupMD (`PLAN.md` Stages 0 to 7).

- The C++/CUDA engine with the CUDA-graph MD step, the generic kernels for every supported MACE family and the
  specialised kernels for MACE-OMAT-0 medium; one library for compute capability 8.0 to 12.0 in a
  `manylinux_2_28` wheel that needs no PyTorch at run time.
- `lm.md`, `lm.Simulation`, `lm.load` and the `loupmd` command (`md`, `init`, `run`, `relax`, `quench`, `bench`,
  `validate`, `models`, `doctor`, `cache`, `dispersion`, `build-kernels`); run files and restarts.
- NVT (Langevin, CSVR, Nose-Hoover chain, Berendsen), NVE and NPT (Langevin BAOAB, MTK, Berendsen) as ASE 3.27's
  classes; temperature schedules and profiles.
- Relaxations with ports of ASE's LBFGS (on the GPU at fixed cell), FIRE and `FrechetCellFilter`; quenches of
  annealing runs.
- Monte Carlo swaps, transmutations and displacements.
- Cells larger than the GPU, run in tiles.
- The D3 dispersion correction (BJ, zero, BJM and zerom damping; three-body term; plain, split and automatically
  chosen long-range sums), in MD, NPT, Monte Carlo, the tiled execution, relaxations and the ASE calculator.
- The accuracy gate against PyTorch MACE in float64, and `loupmd validate`.
- An ASE calculator and drop-in ASE MD and optimiser classes.
- Documentation site, examples, and "Coming from FastMACE".
- Licences: MIT for LoupMD's own code; LGPL-2.1-or-later, as ASE, for the code that follows ASE (the optimisers,
  and the engine's thermostats, barostats and minimiser), so the compiled engine library is LGPL-2.1-or-later as a
  whole; BSD-3-Clause for the tensor-core GEMM kernels (`NOTICE.md`).
