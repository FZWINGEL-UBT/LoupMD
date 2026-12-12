# AMD ROCm / HIP Backend

LoupMD compiles the same single-source C++/GPU engine (`libloupmd.so`) and LAMMPS `ML-LOUPMD` package for both
NVIDIA CUDA and AMD ROCm / HIP. Starting with **0.0.9**, the `loupmd` `manylinux_2_28` wheel ships prebuilt binaries
for both backends — NVIDIA CUDA at `loupmd/_lib/libloupmd.so` and AMD ROCm/HIP at `loupmd/_lib/hip/libloupmd.so`
(`gfx90a`, `gfx942`, `gfx1100`) — and automatically selects the matching library for the detected GPU.

The companion training libraries (`libloupmd_ft.so`, `libloup_lrsk_full_train_v3.so`, `libloupstrain.so`) are
distributed in the separate [`loupgym`](../loupgym/index.md) package (`pip install loupgym` or
`pip install "loupmd[gym]"`, [FZWINGEL-UBT/LoupGYM](https://github.com/FZWINGEL-UBT/LoupGYM)), which ships its own
dual CUDA + ROCm/HIP wheel.

!!! warning "AMD hardware validation pending"
    The ROCm/HIP port is **compiled and linked with ROCm 7.2.4 for `gfx90a`, `gfx942`, and `gfx1100` with zero
    undefined symbols (`ldd -r`); AMD GPU hardware validation is pending**. Treat numerical parity, 10 ps NVE energy
    conservation, and throughput on AMD hardware as unverified until the runtime validation checklist below has been
    executed on physical CDNA / RDNA3 GPUs.

## Portability Architecture

LoupMD isolates CUDA and HIP vendor APIs behind two headers while keeping the CUDA (`!defined(LOUP_HIP)`) code path
and SASS unchanged:

1. **Device portability header (`src/gpu_compat.cuh`):** Zero host/STL dependencies so it is embedded directly by both
   NVRTC and HIPRTC JIT compilation (`Makefile` `JIT_HDRS`) as well as ahead-of-time `.cu` / `.cuh` units.
   - **Wave-size portability:** All warp/sub-group exchanges operate on logical 32-lane groups (`LOUP_WARP_SIZE = 32`)
     via `loup_shfl_xor32`, `loup_shfl_xor_w`, `loup_shfl_xor16_low`, `loup_shfl_down32`, `loup_shfl_up32`,
     `loup_shfl32`, `loup_ballot32` (`__ballot(pred) >> (__lane_id() & 32)` on wave64 CDNA), `loup_any32`,
     `loup_all32`, and `loup_sync32`. Identical kernel logic runs safely on both AMD CDNA (wave64: `gfx90a`,
     `gfx942`) and RDNA3 (wave32: `gfx1100`).
   - **HIP launch bounds (`LOUP_HIP_BOUNDS(n)`):** Supplies explicit `__launch_bounds__` under HIP so HIP-Clang does
     not default to 1024-thread workgroups (which caps CDNA at 128 VGPRs/lane), while expanding to empty under CUDA.
2. **Host & runtime portability header (`src/gpu_api.hpp`):** Maps CUDA runtime, streams, events, graphs, memory,
   module loading, and cuBLAS calls to HIP (`libamdhip64.so`) and hipBLAS (`libhipblas.so`) under `-DLOUP_HIP`, and
   provides `loup::GpuFftHandle` (`hipfftHandle` pointer on HIP vs `int` on CUDA) plus a self-contained
   `src/hip_cub_compat.cuh` for device scan/radix-sort primitives.
3. **Runtime-loaded libraries (`dlopen`, zero link dependency):**
   - **HIPRTC (`libhiprtc.so.7` / `libhiprtc.so`):** `src/jit.cu` compiles embedded/bundle kernels to HSACO at runtime
     and loads them with `hipModuleLoadData` + `hipModuleGetFunction`, mirroring `libnvrtc.so` on CUDA.
   - **hipFFT (`libhipfft.so.0` / `libhipfft.so`):** `src/pme_common.cuh` opens hipFFT lazily for D3 split-sum and
     MACE-POLAR-1 smooth-PME meshes, mirroring `libcufft.so` on CUDA.
4. **CUDA-only primitives & HIP fallbacks:**
   - **Inline PTX (`mma.sync`, `ldmatrix`, `cp.async`, `bar.sync`, `prefetch`):** Strictly guarded under
     `#if !defined(LOUP_HIP)` (audited statically by `tools/check_rocm_port.py`). Under `LOUP_HIP`, GEMMs route to
     portable HIP kernels and `hipBLAS` with FP32 accumulation, synchronous guarded loads replace `cp.async`, and
     workgroup-wide `__syncthreads()` replaces partial named `bar.sync`.
   - **Conditional CUDA graphs & cubins:** Conditional graph nodes (`cudaGraphCondTypeIf` / `Switch`) and precompiled
     CUTLASS `.cubin` files are CUDA-only and guarded under `#if !defined(LOUP_HIP)`; HIP runs standard HIP graphs or
     stream launches and skips cubin loading.

## OMAT-0 and MH-1 kernels

The new receiver layout and optional decoded backward table use the same logical 32-lane
reductions on CDNA and RDNA3. HIP keeps its existing defaults. On AMD hardware, test
`LOUP_CONV_PLANES=1` with and without `LOUP_CONV_EXPAND=1` before using the extra table
in a production run. Set both variables before loading the model. The MH-1
[compact bundle](../reference/models.md#compact-mh-1-radial-tables) is independent of the GPU.

The wide two-half projection uses NVIDIA MMA instructions. HIP ignores `LOUP_H2_WIDE` and
keeps its own matrix kernels, including the row-scaled and gated cases. HIP finishes
neighbour-list rebuilds on the host even when the displacement predictor avoids a redundant
force evaluation. The A100 speed measurements do not establish AMD performance.

On ROCm 7.2.4 the packed and expanded receiver kernels compiled with zero register spills
and zero private scratch bytes per lane on all three targets. The library loaded with
immediate symbol resolution. HIPRTC also compiled both receiver layouts and both edge
group counts for each target. These checks cover compilation and loading only. Run the
hardware checks below before enabling new defaults on AMD.

## Prebuilt Wheel & Runtime Selection

Install `loupmd` as usual (`pip install "loupmd[export]"` or `pip install loupmd`) on a Linux x86_64 host with
ROCm 7.2+ runtime libraries (`libamdhip64.so`, `libhipblas.so`, `libhipfft.so`, `libhiprtc.so`) installed under
`/opt/rocm` (or `$ROCM_PATH`):

- When an AMD ROCm GPU is detected (and no NVIDIA GPU is present), `loupmd` automatically loads
  `loupmd/_lib/hip/libloupmd.so` and preloads the host ROCm runtime libraries.
- Override automatic selection with `LOUP_GPU=hip` (or `LOUP_GPU=rocm`), `LOUP_GPU=cuda`, `LOUP_ARCH=gfx942`, or an
  explicit `LOUP_LIB=/path/to/libloupmd.so`.
- `loupmd build-kernels` automatically compiles custom symmetric-contraction kernel plugins with `hipcc` when the
  HIP backend is active (or when `--arch gfx...` is passed).

```bash
loupmd doctor
python -c "import loupmd as lm; print(lm.runtime_info())"
```

## Building from Source for ROCm / HIP

Requires ROCm 7.2+ (`hipcc`, `hip-dev`, `rocm-llvm`, `hipblas-dev`, `hipfft-dev`):

```bash
# Default fat engine library: gfx90a (MI200) + gfx942 (MI300) + gfx1100 (RDNA3)
tools/build_hip.sh

# Wheel library (build/wheel-hip/libloupmd.so)
tools/build_hip.sh --wheel

# Single target (e.g., MI300)
HIP_ARCH=gfx942 tools/build_hip.sh

# Strict FP32 convolution-table teacher library
make -j12 GPU=hip label-lib
```

Checkout HIP objects and binaries live under `build/hip/<targets-joined-by-hyphen>/` (for example
`build/hip/gfx90a-gfx942-gfx1100/libloupmd.so`), leaving CUDA builds at `./libloupmd.so` untouched. Point Python at
a checkout HIP build with `LOUP_ARCH` or `LOUP_LIB`:

```bash
export LOUP_ARCH=gfx90a-gfx942-gfx1100
# or: export LOUP_LIB=/path/to/LoupMD/build/hip/gfx90a-gfx942-gfx1100/libloupmd.so
```

### LAMMPS with Kokkos-HIP

The `ML-LOUPMD` LAMMPS package (`lammps/`) supports both host-coupled `pair_style loupmd` / `run_style loupmd` and
device-resident `pair_style loupmd/kk` with `Kokkos::HIP` (`hipStream_t` handoff via `loup_compute_device`):

```bash
lammps/install.sh /path/to/lammps
cmake -S /path/to/lammps/cmake -B build \
  -D CMAKE_CXX_COMPILER=hipcc \
  -D PKG_KOKKOS=ON -D Kokkos_ENABLE_HIP=ON -D Kokkos_ARCH_AMD_GFX942=ON \
  -D PKG_ML-LOUPMD=ON -D LOUPMD_ROOT=/path/to/LoupMD
cmake --build build -j 8
```

Pass `-D LOUPMD_GPU=hip` (auto-enabled when `Kokkos_ENABLE_HIP=ON`) and optionally `-D LOUPMD_HIP_ARCH=gfx942` to
select a specific build folder under `build/hip/`.

## Offline Static Audit & Register Census

Verify that zero raw warp-sync intrinsics (`__shfl*_sync`, `__ballot_sync`, `__syncwarp`, `warpSize`), unguarded raw
CUDA headers, or unguarded inline PTX / `nvcuda::wmma` remain in `src/`, `codegen/`, or `loupmd/export/gen_product.py`:

```bash
python3 tools/check_rocm_port.py
```

Collect per-architecture static VGPR and scratch-memory usage via `hipcc -Rpass-analysis=kernel-resource-usage`:

```bash
tools/build_hip.sh --census
# or: make GPU=hip hip-census
```

### Offline Register Census for 0.0.9 (ROCm 7.2.4)

Measured with `hipcc -O3 -std=c++17 -x hip -DLOUP_HIP -Rpass-analysis=kernel-resource-usage` across all 19 engine
translation units in `libloupmd.so` (matching `make GPU=hip hip-census`) and all 4 companion LoupGYM training units
(`mace_ft_train.cu`, `lrsk_train.cu`, `lrsk_full_train.cu`, `strain.cu`, split into
[FZWINGEL-UBT/LoupGYM](https://github.com/FZWINGEL-UBT/LoupGYM) in `0.0.9`; 23 units / 4,196 kernels per architecture):

| Scope / Target | Total Kernels | Spilling Kernels | Max VGPRs | Max Scratch (B/lane) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`libloupmd.so` (19 units)** — `gfx90a` (MI200, wave64) | 2,162 | 403 | 256 | 2,536 | Core MACE MD: 4/535 spills (`integrator` 3, `d3_pair` 1); 0 spills in `generic`, `generated_generic`, `hgemm2`, `polar`, `polar_mesh`, `neighbors`, `sgemm` |
| **`libloupmd.so` (19 units)** — `gfx942` (MI300, wave64) | 2,162 | 404 | 256 | 2,680 | Core MACE MD: 4/535 spills; remainder in `ilmlip` (255/1,331) and `ilmlip_lrsk_fast` (145/296) |
| **`libloupmd.so` (19 units)** — `gfx1100` (RDNA3, wave32) | 2,162 | 161 | 256 | 1,888 | Core MACE MD: 7/535 spills (+1 `polar`, +2 `polar_mesh` at 36 B/lane); `ilmlip` drops to 22/1,331 |
| **LoupGYM trainers (4 units)** — `gfx90a` (MI200, wave64) | 2,034 | 91 | 256 | 23,216 | `mace_ft` 7/48 (336 B), `lrsk_train` 10/12 (5,920 B), `lrsk_full_train` 25/129 (1,952 B), `strain` 49/1,845 (23,216 B in `lst::mlpt::k_bwd<0>`) |
| **LoupGYM trainers (4 units)** — `gfx942` (MI300, wave64) | 2,034 | 91 | 256 | 23,280 | `mace_ft` 7/48 (332 B), `lrsk_train` 10/12 (5,904 B), `lrsk_full_train` 25/129 (1,952 B), `strain` 49/1,845 (23,280 B) |
| **LoupGYM trainers (4 units)** — `gfx1100` (RDNA3, wave32) | 2,034 | 140 | 256 | 17,156 | `mace_ft` 3/48 (412 B), `lrsk_train` 10/12 (5,696 B), `lrsk_full_train` 24/129 (1,952 B), `strain` 103/1,845 (17,156 B) |

Across the combined 23-unit corpus (4,196 kernels/target): `gfx90a` has 494 spilling kernels (max 256 VGPRs, 23,216 B/lane),
`gfx942` has 495 (max 256 VGPRs, 23,280 B/lane), and `gfx1100` has 301 (max 256 VGPRs, 17,156 B/lane). Most engine-side
spills occur in `ilmlip.cu` and `ilmlip_lrsk_fast.cu` (2-arg NVIDIA occupancy `__launch_bounds__` hints on CDNA); replacing
those with single-argument `LOUP_HIP_BOUNDS` is a straightforward follow-up once AMD hardware profiling begins.

## Pending AMD Hardware Verification Checklist

Before declaring ROCm/HIP builds production-ready, an AMD GPU node (MI210 / MI250X / MI300A / MI300X or RDNA3) must
verify:

1. **Full GPU test suite & 3× accuracy gates:** Run `loupmd validate` across MACE-OMAT-0, MACE-MH-1, MACE-OFF23/24,
   MACE-POLAR-1 (direct and hipFFT mesh), and ILMLIP students against float64 MACE references, plus close-contact
   cells (`< 1.0 Å`) and 10 ps NVE energy-conservation drift.
2. **Wave64 32-lane primitives:** Confirm exact parity on `gfx90a` / `gfx942` (wave64) and `gfx1100` (wave32) for
   convolution kernels, factored product reductions (`loup_shfl_xor32` / `loup_shfl_xor16_low`), neighbor-list
   lane-groups, and ILMLIP subwarp reductions.
3. **HIPRTC JIT & hipFFT PME:** Confirm runtime compilation of product/layer-0/conv kernels via `libhiprtc.so` (and
   disk cache reload), plus D3 split-sum and POLAR-1 smooth-PME forces/stress via `libhipfft.so`.
4. **HIP graphs & tiled execution:** Verify whole-system MD step graphs, non-conditional rebuild fallback, tiled MD
   with device/host state, and `loup_compute_device` under LAMMPS `loupmd/kk` (`Kokkos::HIP`).
5. **LoupGYM native training parity:** Verify finite-difference gradients and training convergence for
   `libloupmd_ft.so`, `libloup_lrsk_full_train_v3.so`, and `libloupstrain.so` / `loupstrain_cli`.

## See Also

- [Install](../install.md) — CUDA wheels and building from source for ROCm/HIP
- [Development](../development.md) — building from source and running tests
- [Environment and cache](../reference/environment.md) — `LOUP_LIB`, `LOUP_ARCH`, `ROCM_PATH`
- [Large cells](large-cells.md) — tiled execution and memory planning
