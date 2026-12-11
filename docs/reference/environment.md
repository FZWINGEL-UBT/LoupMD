# Environment variables and cache

This page lists the environment variables LoupMD and LoupGYM read, the cache directory, and the per-GPU defaults of
the engine's switches. Run options are arguments of `lm.md`, `lm.Simulation` and `loupmd md`, not environment
variables. Most users need only the first table: set `LOUPMD_CACHE` to a directory outside the Python installation
if the default `~/.cache/loupmd` is not suitable.

```bash
export LOUPMD_CACHE=/data/loupmd-cache    # the cache root (checkpoints, bundles, GEMM plans, gate references)
loupmd cache size                         # bytes per kind of cached file
```

Installation is in [Install](../install.md); common problems are in the [FAQ](../faq.md). Errors that mention a
variable are described in [Errors](errors.md).

## Cache, models and library

| Variable | Value | Default | What it does |
| --- | --- | --- | --- |
| `LOUPMD_CACHE` | directory | `~/.cache/loupmd` | the cache root (see [Cache](#cache)). Must lie outside the Python installation (`sys.prefix`), otherwise `CacheLocationError` |
| `LOUP_CACHE_DIR` | directory | unset | an older name of the cache root, used when `LOUPMD_CACHE` is unset. The engine also keeps its GEMM plan files here, see [GEMM plan files](#gemm-plan-files) |
| `LOUPMD_MODELS` | directory | unset | searched for a label's checkpoint before `<cache root>/models`; an empty file there is skipped. Search order in [Models](models.md#finding-and-trusting-the-file) |
| `LOUP_LIB` | path to `libloupmd.so` | unset | the library this process loads, instead of the one in the package (`loupmd/_lib/libloupmd.so`) or, in a source checkout, the one `make` installs at its root. It must have the package's C interface version; another version raises `BackendError` |
| `LOUP_KERNEL_PATH` | directories separated like `PATH` | the cache's `lib` folder is appended | folders searched for kernel plugins `loupmd-kernels-<signature>.so` when a bundle needs a product the library was not built with (made by `loupmd build-kernels`) |
| `LOUP_GATE_CACHE` | directory | `<cache root>/gate_refs` | where the accuracy gate keeps its cached MACE float64 and float32 references |
| `LOUPMD_BENCH_STRUCTURES` | directories separated like `PATH` | unset | folders searched for the structure files of `loupmd bench` that are not shipped with the package |
| `LOUPMD_EXPORT_FASTMACE` | path to a FastMACE checkout | the vendored copy | the bundle exporter takes its names from that checkout |
| `CUDA_HOME`, `CUDA_PATH` | CUDA toolkit root | unset | where `loupmd build-kernels` looks for `bin/nvcc`, after `PATH` and before `/usr/local/cuda` |

`LOUP_HYBRID_CUBIN` (a tensor-core GEMM cubin to load instead of the shipped one) is listed under
[Engine switches](#engine-switches); `loupmd doctor` reads it too.

### Cache

The cache root is `$LOUPMD_CACHE`, else `$LOUP_CACHE_DIR`, else `~/.cache/loupmd`. Its sub-directories:

| Kind | Directory | Content | Removed by `loupmd cache prune` |
| --- | --- | --- | --- |
| `models` | `<root>/models/` | downloaded checkpoints (`--download`) | only with `--kind models` |
| `bundles` | `<root>/bundles/` | exported `.loup` bundles, one per model contents and path, element set, head, charge and spin, and exporter sources | yes |
| `plans` | `plans_*.bin` files in the root itself (and a `<root>/plans/` folder, which no current version writes) | GEMM plans, see below | yes |
| `gate_refs` | `<root>/gate_refs/` | MACE float64 and float32 references of the accuracy gate | yes |
| `lib` | `<root>/lib/` | kernel plugins built by `loupmd build-kernels` | only with `--kind lib` |
| `train` | `<root>/train/` | what training runs derive and can make again (mace's Clebsch-Gordan matrices) | yes |

`loupmd cache list` shows every cached file with its size and last use, `loupmd cache size` the bytes per kind, and
`loupmd cache prune --older-than DAYS` or `--max-size SIZE` removes files ([Command-line reference](cli.md)). Prune
leaves files another process holds a lock on. Bundles and plans are made again when they are missing; models are
downloaded again only with `--download`.

### GEMM plan files

The engine times the GEMM kernels for each matrix shape once and stores the choice in a plan file,
`plans_<gpu>_sm<major><minor>_lt<cublasLt version>_hyb<0|1>_<library build>[_c<cubin hash>].bin`, in the directory
`LOUP_CACHE_DIR` names (else `$HOME/.cache/loupmd`). When only `LOUPMD_CACHE` is set, the package points
`LOUP_CACHE_DIR` at the cache root, so `loupmd cache` counts the plans. A plan file is keyed by the GPU, the library
build and the loaded tensor-core cubin, so a new library times again. Two runs of the same build can differ in speed
by a few percent because of plan choices; a fresh `LOUP_CACHE_DIR` per run gives each run its own plans.

## Variables LoupMD sets

| Variable | Set to | When |
| --- | --- | --- |
| `LOUP_KERNEL_PATH` | what the caller set, followed by `<cache root>/lib` | in the process's environment, each time an engine is made (`loupmd/_core.py`) |
| `PYTHONPATH` | the package's parent directory first | in the export processes that write a bundle (`loupmd/bundles.py`), in `loupmd bench` (`loupmd/bench/__init__.py`) and in the model probe subprocess (`loupmd/forcefield.py`) |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` | `1`, where unset | by the modules that unpickle checkpoints: the exporter, the gate's references, the model probe and `loupmd bench --compare` |
| `CUDA_VISIBLE_DEVICES` | empty, where unset | in the export processes, which then see no GPU |

## Defaults by GPU

Several engine switches have a default that depends on the GPU's compute capability. The table gives the default
for each capability; "on" and "off" are the value when the variable is unset. Each row of the variable tables below
refers to this table where its default depends on the GPU. "ILMLIP students" are the distilled students of
[LoupGYM distill](../loupgym/distill.md) on compute capability 8.0 and 9.0 (`ilm_a100_defaults`).

| Switch | 12.0 | 8.9 | 8.6 | 8.0 | 9.0 | 10.0 |
| --- | --- | --- | --- | --- | --- | --- |
| `LOUP_EVAL_MAPPED` | on | on | on | on | off | off |
| `LOUP_OWN_EXT` | on | on | on | off while a GEMM cubin is loaded (on for POLAR-1, which loads none) | on for POLAR-1 only | on for POLAR-1 only |
| `LOUP_NB_GROUPS` | on | on | on | on | ILMLIP students only | on |
| `LOUP_NL_ONEPASS` | off | off | off | ILMLIP students only | ILMLIP students only | on |
| `LOUP_GATE_FWD_L0` | 1 | 1 | 1 | 2 | 2 | 2 |
| `LOUP_GATE_FWD_L1` | off | off | off | off | off | off |
| `LOUP_W2T_HALF`, `LOUP_W2F_HALF` (short-range models) | on | on | on | on | off | off |
| `LOUP_LIN_HALF` (short-range models) | on | on | on | on | on | on |
| `LOUP_CHAIN_FOLD` (two or more layers, not POLAR-1) | on | on | on | on | on | on |
| `LOUP_SPECIES_TABLES` | on | on | on | on | off | off |
| `LOUP_POLAR_FOLD` (POLAR-1) | on | on | on | on | on | on |
| `LOUP_POLAR_H2_LR` (POLAR-1) | on | on | on | on | off | off |
| `LOUP_POLAR_H2_BB` (POLAR-1) | on | on | on | off | off | off |
| `LOUP_POLAR_MESH_FP32` (POLAR-1) | on | on | on | off | off | off |
| `LOUP_PDL` | off | off | off | off | on | off |
| `LOUP_NVE_BLK` | 256 | 256 | 256 | 64 for ILMLIP students, else 256 | 64 for ILMLIP students, else 256 | 256 |
| `LOUP_NL_LANES` | 8 | 8 | 8 | 32 for ILMLIP students, else 8 | 32 for ILMLIP students, else 8 | 8 |
| `LOUP_LRSK_MLP4` (ILMLIP students) | - | - | - | on | on | - |

Notes on the table:

- `LOUP_W2T_HALF` and `LOUP_W2F_HALF` default to on for short-range models on 12.0, 8.9, 8.6 and 8.0.
  `LOUP_LIN_HALF` is also on by default on 9.0 and 10.0. For MACE-POLAR-1, `LOUP_W2T_HALF` and `LOUP_W2F_HALF` are off by
  default and run only when set to `1` with the backbone's part of `LOUP_POLAR_H2` on; their gradients can leave
  binary16's range (MACE-POLAR-1-S from 1,728-atom NaCl cells). `LOUP_LIN_HALF` never applies to it.
- `LOUP_CHAIN_FOLD` never applies to MACE-POLAR-1 (long-range models do not fold the skip chain).
- `LOUP_SPECIES_TABLES` is the same set for long-range and short-range models: on for 12.0, 8.9, 8.6 and 8.0.
- ILMLIP students on 8.0 and 9.0 also use the defaults of `LOUP_LRSK_HEADS_PER_SM` (8 and 5.33 blocks per
  multiprocessor) and `LOUP_LRSK_MLP2_MIN_N` (10,000 atoms on 8.0, 40,000 on 9.0), see [ILMLIP students](#ilmlip-students).
- Setting a switch to `0` or `1` forces it on any GPU; the default rules above apply only when it is unset.

## Performance switches

### Engine switches

| Variable | Values | Effect |
| --- | --- | --- |
| `LOUP_NO_HYBRID` | `1` | no tensor-core hybrid GEMM cubin |
| `LOUP_HYBRID_CUBIN` | path | loads this GEMM cubin instead of the shipped one (`loupmd doctor` checks the path) |
| `LOUP_LR_HYBRID` | `1` | the hybrid cubin for long-range models too |
| `LOUP_FORCE_TC` | `1` | every GEMM the tensor-core cubin can take runs on it; no plans are read or stored (for accuracy gates of the cubin) |
| `LOUP_OWN_EXT` | `0`, `1` | the own-SGEMM extensions, see [Defaults by GPU](#defaults-by-gpu) |
| `LOUP_NB_GROUPS` | `0`, `1` | the lane-group neighbour-list kernels |
| `LOUP_EVAL_MAPPED` | `0`, `1` | `loup_evaluate`'s upload and results: `0` through copy nodes, `1` staged through mapped memory. Read at engine creation |
| `LOUP_GATE_FWD_L0` | `1`, `2` | layer 0's gated store in its projection's epilogue: `1` forces the own `sgemm128` above 1,600 rows, `2` uses it only where it is the plan |
| `LOUP_GATE_FWD_L1` | `0`, `1`, `2` | the same for later gated layers. `0` is the default; `1` forces the own `sgemm128` above 1,600 rows; `2` uses it only where it is the plan. Needs `LOUP_OWN_EXT` |
| `LOUP_GATE_FUSE`, `LOUP_GATE_FUSE_FWD` | `0` | the gate kernels of gated layers instead of the gate in the neighbouring GEMM's epilogue, backward and forward |
| `LOUP_H2_SPLITK` | `0` | the two-half kernels run unsplit (no split-K on small, long products) |
| `LOUP_H2_SPLITK_KPS` | `1` to `4` | the fewest K steps per split-K slice (default 4) |
| `LOUP_H2ROW_BM` | `32`, `64`, `128` | the per-row two-half GEMM's row tile, forced |
| `LOUP_W2T_HALF`, `LOUP_W2F_HALF`, `LOUP_LIN_HALF` | `0`, `1` | the two-half FP16 tensor-core GEMMs of the reverse projections, the forward projections and the plain linear maps (each operand split into two binary16 halves, FP32 accumulation). Default: [Defaults by GPU](#defaults-by-gpu). A system whose operands leave binary16's range falls back to the FP32 GEMMs |
| `LOUP_RES_BWD` | `0` to `3` | how the residual connection's backward is formed (default `3`: one product per degree) |
| `LOUP_RETUNE` | any value | the engine times every GEMM again instead of reading its plan file; the new plans still overwrite the file |
| `LOUP_JIT` | `0`, `1` | the run-time compiler: `0` off; unset: conv layers and products the library was not built with are compiled at load, where NVRTC is found (else the built-in kernels run); `1` also the first layer's kernels |
| `LOUP_NVRTC` | path | the NVRTC library the run-time compiler loads |
| `LOUP_NO_NVML` | `1` | the device's free memory from CUDA alone, not the smaller of CUDA's and NVML's figures. Under WSL 2 CUDA's figure leaves out memory held by other programs, so the default is the safer one |

### Model-specific switches

| Variable | Values | Effect |
| --- | --- | --- |
| `LOUP_CHAIN_FOLD` | `0`, `1` | the skip-chain fold of multi-layer models. `0`: the generic kernels without the fold; `1`: the fold on any GPU. Default: [Defaults by GPU](#defaults-by-gpu) |
| `LOUP_SPECIES_TABLES` | `0`, `1` | `0`: layer 0's species-only GEMMs instead of per-species tables (OMOL-0, MH-1, POLAR-1); `1`: the tables on any GPU |
| `LOUP_POLAR_FOLD` | `0`, `1` | MACE-POLAR-1's SCF and electron-energy GEMMs: `0` unfolded; `1` folded. Default: [Defaults by GPU](#defaults-by-gpu) |
| `LOUP_POLAR_HFOLD` | `0` to `3` | MACE-POLAR-1's long-range hidden fold per degree (bit `l - 1` for degree `l`); `0` forms every layer's output |
| `LOUP_POLAR_KSPACE` | `auto`, `direct`, `mesh` | MACE-POLAR-1's k-space terms: the direct sum over k-vectors, a smooth-PME mesh with cuFFT transforms, or `auto` (default), which times both at the system's size in the first pass and keeps the faster. Without cuFFT, `auto` uses the direct sum alone |
| `LOUP_POLAR_MESH_FP32` | `0`, `1` | the mesh's grid and transforms: `1` FP32 (a float grid, R2C / C2R), `0` FP64; the k-space energy and virial sums stay FP64 either way. Default: [Defaults by GPU](#defaults-by-gpu); a default FP32 mesh falls back to FP64 on a cuFFT without R2C / C2R |
| `LOUP_POLAR_MESH_SPACING` | Å | the mesh's largest grid spacing (default 0.7) |
| `LOUP_POLAR_PME_ORDER` | `4`, `6`, `8`, `10` | the mesh's B-spline order (default 8) |
| `LOUP_POLAR_KSPLIT` | integer | the k passes' blocks per multiprocessor (default 4; a value of 0 or less also gives 4) |
| `LOUP_POLAR_WBLK` | `0` | the strided weight slices instead of contiguous blocks |
| `LOUP_POLAR_ZBLK` | `0` | runs the GEMMs of exactly-zero weight blocks, which are skipped by default |
| `LOUP_POLAR_H2` | `0`, `1` | MACE-POLAR-1's GEMMs on the per-row two-half kernel, both parts: the long-range head's (on by default on 12.0, 8.0, 8.6 and 8.9, off on 9.0 and 10.0) and the backbone's (on by default on 12.0, 8.9 and 8.6; `LOUP_W2T_HALF=1` / `LOUP_W2F_HALF=1` add its two-half `W2T` / `W2F` products); `LOUP_POLAR_H2_MINM` sets the row count from which a product takes it |
| `LOUP_POLAR_H2_LR`, `LOUP_POLAR_H2_BB` | `0`, `1` | one part of `LOUP_POLAR_H2` alone (the head's, the backbone's), before `LOUP_POLAR_H2`; `LOUP_POLAR_H2_LR_MINM` / `LOUP_POLAR_H2_BB_MINM` that part's row count, before `LOUP_POLAR_H2_MINM` |
| `LOUP_POLAR_CHUNK` | `0`, rows | MACE-POLAR-1 in tiled calls: `0` keeps the long-range part's per-atom work whole; `<rows>` always runs it in chunks of that many rows. Unset: chunks of 8,192 rows where no plan fits with it whole |
| `LOUP_LIN_COMPACT` | `0` | the dense projections and product kernels instead of a layer's live channels |
| `LOUP_CONV_PRUNE` | `0` | keeps every conv path of a layer whose higher-degree projections are exactly zero, instead of the pruned paths |
| `LOUP_D3_KSUM` | `direct` | D3 split sum: the direct k sum instead of the mesh |
| `LOUP_D3_PME_ORDER` | `4`, `5`, `6`, `8` | D3 mesh: the B-spline order (default 8) |
| `LOUP_D3_ATM_PROJ` | `0` | D3 three-body term: the per-triangle C6 table walk |

### Tiled and wavefront modes

Tiled calls split a system that does not fit the GPU into tiles (see [Large cells](../guide/large-cells.md)). The
defaults below are chosen by the memory plan, so "automatic" means the plan decides from the free device memory and
the host's available memory. `LOUP_TILE_*` switches are read when a plan or a state is made, as noted in the code.

| Variable | Values | Default | Effect |
| --- | --- | --- | --- |
| `LOUP_TILE_WAVEFRONT` | `0`, `1` | automatic | the wavefront schedule (two-layer models): `1` forces it on, `0` off. Automatic: on from 2^20 atoms, unless the plain order folds and fits |
| `LOUP_TILE_FOLD` | `0` | on | `0` keeps a two-layer model's tiles from folding the skip chain |
| `LOUP_TILE_HOST_STATE` | `0`, `1` | automatic | the layer outputs and gradients in pinned host memory. `1` forces it; `0` keeps them on the device. A plan that would pin over 90% of the available host memory is refused |
| `LOUP_TILE_HOST_LISTS` | `0`, `1` | automatic | the tile lists' edges in pinned host memory (automatic: host only when no cap fits with the lists on the device) |
| `LOUP_TILE_HOST_STAGE` | `0`, `1` | automatic | `0`: host lists read over the bus; `1`: copied into device buffers one sweep ahead (automatic: staged where the two buffers fit) |
| `LOUP_TILE_HOST_PIPE` | `0` | on | `0` runs the host state's and the wavefront host pool's copies one after another, not overlapped with the sweeps |
| `LOUP_TILE_HOST_ALIAS` | `0` | on for two-layer models | `0` keeps a separate gradient array in the host state |
| `LOUP_TILE_HOST_EDGE3` | `0` | on (3 B per edge) | `0` keeps host lists at 8 B per edge |
| `LOUP_TILE_HOST_COMPACT` | `0` | on (8 B per edge) | `0` keeps host lists in the full form (28 B per edge) |
| `LOUP_TILE_DEVICE_COMPACT` | `0` | on (8 B per edge) | `0` keeps device lists in the full form (28 B per edge) |
| `LOUP_TILE_WAVE_RING` | `2` to `6` | 4 | staging slots each way in the wavefront's host pool |
| `LOUP_TILE_WAVE_SLACK` | integer | 1 | the wavefront host pool's sweep order; `0` the device pool's order |
| `LOUP_TILE_WAVE_THIN` | `1` to `8` | 2 | the wavefront's layers this many times thinner along its axis than cubic blocks; `1` cubic |
| `LOUP_TILE_KEEP_ACTIVE` | `0`, count | automatic | `0`: no tile keeps its active edges across sweeps; a count: at most that many slots |
| `LOUP_TILE_KEEP_COMPACT` | `0`, count | automatic | `0`: no compact slots of kept active edges; a count: at most that many |
| `LOUP_TILE_KEEP_L0` | `0`, `1` | automatic | each tile's first-layer messages kept for its backward sweep (automatic: where the free memory allows and the model keeps layer 0 in the sweep) |
| `LOUP_TILE_SHARE_LAYERS` | `0` | on | `0` gives every layer its own buffers instead of one arena the layers share |
| `LOUP_TILE_GEMM_BUCKETS` | `0` | on | `0` times every tile row count's GEMMs instead of one decision per size bucket |
| `LOUP_GATE_FWD_TILED` | `0` | on | `0` keeps the gated store of later layers to whole passes (not the tiled sweeps) |
| `LOUP_SWEEP_ZERO` | `0` | on | `0` zeroes every buffer in every sweep instead of only what the sweep accumulates into |
| `LOUP_TILED_HOST_MD` | `1` | off | tiled MD on the host: NVE and Langevin only, with numpy steps (ASE 3.27's equations) instead of the device loop. Barostats are refused there |

### MD loop and minimiser

| Variable | Values | Default | Effect |
| --- | --- | --- | --- |
| `LOUP_MD_REBUILD` | `host`, `fallback` | device rebuild | every neighbour rebuild on the host, or the device rebuild's fallback to the host in every rebuild |
| `LOUP_NO_FLAT_MD` | `1` | flat loop on | the per-step path instead of the flat loop (NVE, Langevin, CSVR and Berendsen NVT with a skin, no thermo output, fixed cell) |
| `LOUP_NO_BURST_MD` | `1` | bursts on (ILMLIP students) | no bursts of several steps between list checks |
| `LOUP_BURST_MD` | `1` | bursts for the ILMLIP students only | bursts for every model once its rebuild variants are tuned (a foundation model's MD runs 15-50% slower with them on the RTX 4000 Ada) |
| `LOUP_BURST_STEPS` | `0` to `32` | 24 | steps in a burst; below 2 there are no bursts |
| `LOUP_NVE_BLK` | `32`, `64`, `128`, `256` | see [Defaults by GPU](#defaults-by-gpu) | block size of the integrator's per-atom kernels |
| `LOUP_NL_LANES` | `16`, `32` | see [Defaults by GPU](#defaults-by-gpu) | lanes per atom in the neighbour list's kernels |
| `LOUP_NL_ONEPASS` | `0`, `1` | see [Defaults by GPU](#defaults-by-gpu) | the one-pass neighbour-list rebuild in the device rebuild |
| `LOUP_VARIABLE_CELL` | `1` | off | sends a `loup_run` call through the variable-cell step |
| `LOUP_MIN_AHEAD` | `0`, `1` | the engine's choice | the minimiser's list check before (`1`) or after (`0`) the force pass |
| `LOUP_PDL` | `0`, `1` | see [Defaults by GPU](#defaults-by-gpu) | programmatic dependent launch of the per-step kernels (cc 9.0 only) |
| `LOUP_ZBL_STREAM` | `1` | off | ILMLIP students' ZBL repulsion on its own stream |
| `LOUP_ZBL_PER_SM` | number | | ILMLIP students' ZBL kernel: at most that many blocks per multiprocessor |
| `LOUP_ZBL_FOLD` | `0` | folded on cc 8.0 | `0` runs the two ZBL kernels instead of folding them into the layer-1 node kernels on cc 8.0 |

### ILMLIP students

These switches tune the kernels of distilled students of [LoupGYM distill](../loupgym/distill.md). The defaults are in
[Defaults by GPU](#defaults-by-gpu) and the text of each row; they are performance choices, measured on the A100 and
the H200, and a bundle does not need any of them.

| Variable | Values | Effect |
| --- | --- | --- |
| `LOUP_ILMLIP_DISP` | `0` | a bundle's built-in D3(BJ) dispersion off |
| `LOUP_ILMLIP_F64_FORCES` | `1` | forces accumulated in FP64 instead of FP32 |
| `LOUP_ILMLIP_H2`, `LOUP_ILMLIP_H2_CC90` | `0`; `1` | the readout and node GEMMs in FP32 (`0`); `1` the two-half kernel on cc 9.0 too |
| `LOUP_ILMLIP_NO_NODE_H2` | `1` | the node GEMMs off the two-half kernel |
| `LOUP_ILMLIP_RO_FUSE`, `LOUP_ILMLIP_RO_FULL` | `0`; `0`, `2`, `3` | the readout's fused kernels: none, or the single or split form forced |
| `LOUP_ILMLIP_L1_SW16`, `LOUP_ILMLIP_PRE_SW16` | `0`, `1` | layer 1's lanes per edge: `0` the 32-lane forms |
| `LOUP_ILMLIP_L2_SENDER` | `0` | layer 2's receiver-side edge backward instead of the sender-side one |
| `LOUP_ILMLIP_NO_LF2_FAST` | `1` | the general node and layer-2 kernels instead of the fast forms |
| `LOUP_ILMLIP_NO_COMPACT`, `LOUP_ILMLIP_NO_F32_COMPACT` | `1` | every listed edge instead of the compacted active edges |
| `LOUP_ILMLIP_PACK_VS` | `0` | compacted edges with a separate sender array |
| `LOUP_COMPACT_PF`, `LOUP_COMPACT_L2` | `1`, `2` | the edge compaction's prefetching kernels; the reference vectors' L2 policy (both rejected by screens) |
| `LOUP_LRSK_RO2_FUSE` | `0`, `1`, `2` | FastLR-SK students' two-layer readout of width 64: `0` unfused, `2` fused at any size (default: fused up to 4,608 atoms) |
| `LOUP_LRSK_Q16`, `LOUP_LRSK_Q32` | `0`; `1` | the polarisation forward: `0` without the 16-lane multipole kernel; `1` the 32-lane form |
| `LOUP_LRSK_HEADS_PER_SM` | `a` or `a,b` | the heads kernels' blocks per multiprocessor with small and with large staged tables (defaults 8 and 5.33 on cc 8.0 and 9.0) |
| `LOUP_LRSK_HEADS_SMEM` | `0` | the heads kernels without shared-memory staging |
| `LOUP_LRSK_MLP4` | `0`, `1` | the polarisation MLP on four warps off or on (default on for cc 8.0 and 9.0). A set value holds at every size |
| `LOUP_LRSK_MLP2_MIN_N` | integer | from this many atoms on, the two-warp MLP (default 10,000 on cc 8.0, 40,000 on cc 9.0) |
| `LOUP_P29_FWD_HOIST` | `1` | the feature-scale loads with the A loads in layer 1's node forward |

## Test and debug switches

These switches change which kernels or code paths run. They exist for the accuracy gate, comparisons and debugging.
A result obtained with them has not been through the release's gates in that form; do not use them for production
runs.

| Variable | Values | Effect |
| --- | --- | --- |
| `LOUP_DEBUG_ERRORS` | any value | prints every library error to standard error |
| `LOUP_DEBUG_PLAN` | `1` | prints the free device memory at the steps of a system's set-up and first call, and the memory plan's counters |
| `LOUP_DEBUG_PLAN_FREE` | MiB | the capacity plan counts at most this much device memory as free |
| `LOUP_DEBUG_ALLOC_FREE` | MiB | the allocations of a system's buffers count at most this much as free, and fail with "out of memory" above it |
| `LOUP_DEBUG_EDGE_LIMIT` | integer | lowers the largest neighbour-edge count of a whole-system list, for the test of its refusal |
| `LOUP_DEBUG_CELL_RATE` | number | scales the cell and positions by `1 + r` in every variable-cell step |
| `LOUP_DEBUG_TILE_TIMES` | `1` | prints a tiled call's phase times, the row pool and the kept slots |
| `LOUP_DEBUG_GEMM`, `LOUP_DEBUG_GEMM_BUCKETS` | any value | print GEMM plan diagnostics and bucketed timings (`LOUP_DEBUG_GEMM` also prints each legacy `cublasSgemm`) |
| `LOUP_DEBUG_GRAPHS`, `LOUP_DEBUG_SPLINE` | any value | print CUDA graph diagnostics and kernel-variant timings |
| `LOUP_DEBUG_EVAL_TIMES` | `1` | when a handle is destroyed, prints where its `loup_evaluate` calls spent their time |
| `LOUP_DEBUG_ARM`, `LOUP_DEBUG_COMPACT`, `LOUP_DEBUG_JIT` | `1` | print why nothing is queued ahead, the compacted layers, and the run-time compiler's builds and cache reads |
| `LOUP_DEBUG_PACK` | any value | prints the packed tables' relative error per layer |
| `LOUP_DEBUG_W2T_HALF`, `LOUP_DEBUG_GOUT`, `LOUP_DEBUG_LIN_AMAX` | any value | print the two-half GEMMs' deviation from FP32, the gate outputs' and the linear maps' largest magnitudes |
| `LOUP_DEBUG_FEATURES` | any value but `0` | prints which path gives each layer's node features |
| `LOUP_DEBUG_HIDE_KERNEL` | signature | hides the library's own kernels of that signature, so a plugin can be tested |
| `LOUP_DEBUG_POLAR_KSPACE` | `1` | prints `auto`'s timings of both k-space paths and its pick |
| `LOUP_FORCE_BURST_MD` | `1` | the first burst runs whatever the displacement estimate says |
| `LOUP_EVAL_ARM` | `0`, `1` | `loup_set_evaluate_ahead` for every handle. With it on, other GPU work of the process between two `loup_evaluate` calls can wait forever (`include/loupmd.h`) |
| `LOUP_NL_ONEPASS_CHECK` | `1` | after a host-driven rebuild, the one-pass kernels run again into scratch and are compared bit for bit with the list |
| `LOUP_SWEEP_REPLAY` | any value | a whole system runs the sweep schedule of a tiled one (not for long-range models) |
| `LOUP_CONV_FWD_VARIANT` | `0`, `1`, `2` | forces the generic conv forward variant |
| `LOUP_CONV_TUNE` | `0`, `1` | per-system timing of the conv forward variants off, or on for any GPU |
| `LOUP_CONV_GENERIC`, `LOUP_JIT_PRODUCTS` | `1` | every conv layer on the run-time-width kernels; every product compiled from the bundle's source (tests of the run-time compiler) |
| `LOUP_JIT_PAIR`, `LOUP_JIT_BAKE_GRID` | `0`; `1` | the first-layer kernels without the paired-edge decode; the radial grid written into the kernel source |
| `LOUP_SENDER_BWD` | `0` | the receiver-owned backward of a pruned conv layer on whole systems |
| `LOUP_LIN_HALF_PARTS` | integer (bit mask) | which pieces run on the two-half kernel (tests) |
| `LOUP_LIN_HALF_EXP`, `LOUP_W2F_HALF_EXP` | integers | the split exponents of the two-half operands |
| `LOUP_LIN_HALF_SPECIES_ROWS`, `LOUP_LIN_HALF_FOLD_TILES` | integers | the row count from which a species' rows take the two-half kernel; the fold's tile count |
| `LOUP_H2_SPLITK` | `0` | see [Engine switches](#engine-switches) |
| `LOUP_POLAR_MONO` | `0` | MACE-POLAR-1 models of `lmax` 0 without the monopole shortcut (tests, A/B) |
| `LOUP_FT_PROFILE`, `LOUP_FT_SOAP_VERBOSE` | `1` | the training libraries print phase times and SOAP diagnostics |
| `LOUP_BENCH_GROUP_PROJECTIONS` | any value | groups the generic layers' projections by species in benchmarks |
| `LOUPMD_LMP` | path to `lmp` | the LAMMPS executable the tests in `tests/gpu/test_lammps*.py` use (read by the tests only) |

## LoupGYM (training)

These variables are read by the training package `loupgym`. The first group selects libraries; the others tune or
switch parts of the fast trainer (`loupgym/fasttrain`, see [LoupGYM](../loupgym/index.md)). They are not needed for a
default run.

### Libraries

| Variable | Value | Default | Read by |
| --- | --- | --- | --- |
| `LOUP_FT_LIB` | path to `libloupmd_ft.so` | the wheel's (`loupgym/_lib`) or a checkout's | foundation fine-tuning, [Fine-tuning](../loupgym/finetune.md) |
| `LOUP_LRSK_FT_LIB` | path to `libloup_lrsk_full_train_v3.so` | the wheel's or a checkout's | FastLR-SK student training, [Distillation](../loupgym/distill.md) |
| `LOUP_STRAIN_LIB` | path to `libloupstrain.so` | the wheel's `loupgym/_lib` | Loup-S training library (`loupgym/fasttrain/cuda.py`) |

### LoupDFT labeller

| Variable | Default | Meaning |
| --- | --- | --- |
| `LOUPDFT_ROOT` | unset | the LoupDFT checkout put on `sys.path` by the labeller (`loupgym/active/labellers/loupdft.py`); the CLI's `--loupdft-root` overrides it |
| `LOUPDFT_LIB` | unset | the LoupDFT library the labeller worker loads (`loupdft_worker.py`) |
| `LOUP_WORKER_TRACEBACK` | unset | any value: the labeller worker prints the full traceback of a failed label |

### Fast trainer switches

| Variable | Default | Meaning |
| --- | --- | --- |
| `LOUP_FASTTRAIN` | `1` | `0` runs stock mace |
| `LOUP_FASTTRAIN_ENGINE` | `cuda` | `triton` forces the Triton engine instead of the training library |
| `LOUP_FASTTRAIN_EVAL` | `1` | `0` keeps mace's evaluation during training |
| `LOUP_FASTTRAIN_TABLES` | `1` | `0` keeps mace's error tables (`run.py`) |
| `LOUP_RECIPE` | `mace` | a recipe name or path: replaces mace's epoch loop by a configurable recipe (`loupgym/fasttrain/recipe.py`) |
| `LOUP_FT_EQ_LIBS` | `0` | `1` lets mace import cuEquivariance and OpenEquivariance |
| `LOUP_FT_CORE_DEV`, `LOUP_FT_PAIR_DEV` | the model's device | the device for the frames' ZBL core terms and reverse-edge pairing (`cpu` for the core terms on the host) |
| `LOUP_FT_FRAMES_BATCHED` | `1` | `0` keeps the per-frame host path for frame conversion |
| `LOUP_FT_DATA_THREADS` | `1` | torch threads for mace's data path; `0` leaves torch's count |
| `LOUP_FT_NODE_ORDER` | `1` | `0` does not send the node order to the training library (`loupgym/fasttrain/cuda.py`) |
| `LOUP_FT_CUDA_EVAL` | `1` | `0` uses the Triton evaluator instead of the library's |
| `LOUP_FT_CUDA_EVAL_B` | `4` | frames per call of the library's evaluator |
| `LOUP_FT_TABLE_BATCH` | `16` | frames per batch in the final error tables |
| `LOUP_FT_CG_CACHE` | `1` | `0` recomputes mace's Clebsch-Gordan matrices (otherwise cached in `<cache root>/train/cg`) |
| `LOUP_FT_FAST_AVGNB`, `LOUP_FT_FAST_STATS` | `1` | `0` keeps mace's average-neighbour and statistics computations |
| `LOUP_FT_JIT_MEMO` | `1` | `0` turns off the JIT memo of the recipe's training steps (`run.py`) |
| `LOUP_FT_FAST_EXIT` | `1` | `0` turns off the fast exit after a run (`run.py`) |
| `LOUP_FT_LAZY_DYNAMO` | `1` | `0` turns off the deferred import of torch's dynamo |
| `LOUP_DEBUG_LAZY_DYNAMO` | `0` | `1` logs the stack of the deferred import's first use |
| `LOUP_FT_WARM`, `LOUP_FT_WARM_GEMM`, `LOUP_FT_WARM_TRITON` | `1`, `1`, `0` | the background thread that loads the kernel libraries and cuBLAS while mace reads its data; its GEMM preload; its Triton warm-up |
| `LOUP_SOAP_TOL` | `1e-7` | the SOAP Jacobi stop tolerance (`0` runs all sweeps; parity checks) |

## Removed variables

These variables were read by earlier versions and are no longer read. `LOUP_GENERIC` is still accepted and ignored,
so old scripts keep running; the others have no effect.

| Variable | Status |
| --- | --- |
| `LOUP_GENERIC` | accepted and ignored: every model family runs on the generic path (`loupmd/bundles.py`) |
| `LOUP_SPLINE_VARIANT`, `LOUP_WPRIME_THREADS`, `LOUP_WPRIME_RCV`, `LOUP_M1_CHUNK` | no longer read; they belonged to the retired specialised kernels |
