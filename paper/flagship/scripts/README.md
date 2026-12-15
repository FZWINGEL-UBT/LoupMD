# Path A Flagship Benchmark, Capacity & Validation Suite (`paper/flagship/scripts/`)

Self-contained, peer-review-grade benchmark and validation harnesses for the flagship LoupMD Path A manuscript. Every script uses **isolated fresh worker subprocesses** so that:

- `LoupMD` executes in a **zero-PyTorch** Python venv while competitors (`MACE+cuEquivariance`, `Symmetrix-XL`, `MACE+OpenEquivariance`) execute in their own venvs.
- Real peak VRAM is captured continuously via an **NVML background poller** (`pynvml`, with `nvidia-smi` fallback), catching all CUDA allocators (`cudaMalloc`, cuBLASLt, cuFFT, PyTorch, Kokkos).
- Real peak host RSS is captured per fresh process via `/proc/self/status` `VmHWM` and `ru_maxrss`.
- Exclusive GPU ownership (zero foreign compute PIDs) is enforced before and monitored throughout every timed run.
- `OMP_NUM_THREADS=4` and `OMP_PROC_BIND=spread` are enforced uniformly across all engines.
- Every engine starts from the **exact same 300 K thermalized positions & velocities** pinned by SHA-256 under `../structures/` (100% self-built; zero Materials Project CIFs).

## Files

| Script | Role |
|---|---|
| `bench_common.py` | Pinned model SHA-256 registry, structure `.npz`/`.extxyz` I/O, hardware/software provenance, exclusive-GPU check, `NvmlMonitor`, `VmHWM` host RSS, Student-$t$ 95% CI & IQR statistics, transient mode-700 `/dev/shm` Symmetrix-XL JIT cache |
| `prep_structures.py` | Deterministic self-built 300 K structure generator (`srtio3_5000`, `nacl_4096`, `water_648`, `water_5184`, `water_13824`, `srtio3_slab_60000`, `srtio3_rod_80000`, unit templates + `manifest.json` + `SHA256SUMS`); supports optional `--equilibrate-loupmd` GPU Langevin equilibration |
| `bench_speed.py` | Head-to-head moving 300 K Langevin MD shootout (`n=5` interleaved repeats, `>=100` warmup, sustained `>=3.0 s` & `>=200` steps) across `OMAT-0-med/small`, `MH-1`, `OFF24-med`, `POLAR-1-S/M/L` (default vs direct vs SPME FP64 vs SPME FP32 on in-domain water `648 / 5,184 / 13,824`), and `OMOL-0-XL` |
| `bench_capacity.py` | Single-GPU atom-count scaling ladder (`1k -> 50M+` atoms, BOTH moving MD and static forces+stress) comparing `MACE+cuEq` OOM ceiling, `Symmetrix-XL` standard & tiled OOM ceilings, and `LoupMD` across all 6 modes (`auto`, `whole`, `folded_tiled`, `device_wavefront`, `host_tiled`, `host_wavefront`), with host-RAM OOM guard + live GPU vacuum-slab & rod orientation screening (`--orientation-test`) |
| `bench_validation_md.py` | Four-part physics & accuracy verification: (1) default-path 3× accuracy gate vs FP64 MACE + FD strain verification of the upstream MACE-POLAR-1 stress bug, (2) paired-timestep $O(\Delta t^2)$ NVE conservation (`20–50 ps`, 3 seeds) in BOTH whole-cell and tiled/wavefront modes, (3) 300 K liquid water NPT density + NVE RDF $g(r)$ & Einstein MSD diffusion $D$ (`OFF24-med` & `POLAR-1-M` SPME default), and (4) 200k–1M atom moving tiled/wavefront MD stability |

## Quickstart CLI Invocations

### 0. (Optional) GPU-equilibrate shared 300 K starting frames once on GPU
The self-built 300 K frames are already generated under `../structures/` (`manifest.json` + `SHA256SUMS`). If desired, run short GPU Langevin equilibration with the fixed wheel before launching speed trials:
```bash
$PY_LOUPMD prep_structures.py \
  --outdir ../structures \
  --equilibrate-loupmd \
  --model-dir "$MODELS_DIR" \
  --no-large-extxyz
```

### 1. Head-to-Head Moving 300 K MD Shootout (`bench_speed.py`)
```bash
$PY_LOUPMD bench_speed.py \
  --outdir "$OUT/speed" \
  --structures-dir ../structures \
  --model-dir "$MODELS_DIR" \
  --loupmd-python "$PY_LOUPMD" \
  --mace-python "$PY_MACE" \
  --symmetrix-python "$PY_SXL" \
  --symmetrix-cache-dir "$OUT/symxl_json" \
  --lmp-sym-bin "$LMP_SYM_BIN" \
  --symmetrix-latest-json-dir "$SYM_LATEST_MODELS" \
  --engines loupmd loupmd_direct loupmd_spme_fp64 loupmd_spme_fp32 symmetrix_lammps mace_cueq symmetrix_xl \
  --repeats 5 \
  --warmup-steps 100 \
  --min-steps 200 \
  --min-window-s 3.0 \
  --wheel-path "$WHEEL_PATH" \
  --git-sha "$LOUPMD_GIT_SHA" \
  --resume
```
Notes:
- **Newest `wcwitt/symmetrix` (`f82a0952`):** Pre-built on NFS under `/mnt/homes/zwingel/loupmd-paper-v0011/symmetrix-latest/`:
  - `murphy` (`sm_89`, `ADA89`): `LMP_SYM_BIN=/mnt/homes/zwingel/loupmd-paper-v0011/symmetrix-latest/install-sm89/bin/lmp`
  - `coraline` (`sm_86`, `AMPERE86`): `LMP_SYM_BIN=/mnt/homes/zwingel/loupmd-paper-v0011/symmetrix-latest/install-sm86/bin/lmp`
  - Per-(model, species) JSONs: `SYM_LATEST_MODELS=/mnt/homes/zwingel/loupmd-paper-v0011/symmetrix-latest/models`
  - Add `symmetrix_lammps_direct` (for Polar direct k-space) or `symmetrix_lammps_mixed` (for FP16 tensor-core `float32-mixed`) to `--engines` if desired.
- Add `--oeq-python "$PY_OEQ"` and include `mace_oeq` in `--engines` when OpenEquivariance is installed.
- Add `--lmp-bin "$LMP_BIN"` and include `symmetrix_xl_lammps` in `--engines` to also time Symmetrix-XL via Kokkos LAMMPS.
- Add `loupmd_ase` in `--engines` to quantify ASE vs native `lm.Simulation` overhead.
- Use `--models omat0-medium polar1-m` or `--systems srtio3_5000 water_5184` to run a subset.

### 2. Single-GPU Capacity Scaling Ladder & Live Orientation Test (`bench_capacity.py`)
Workstation 250 GiB RAM (push to 26.8M–50M+ atoms):
```bash
$PY_LOUPMD bench_capacity.py \
  --outdir "$OUT/capacity" \
  --structures-dir ../structures \
  --model-dir "$MODELS_DIR" \
  --loupmd-python "$PY_LOUPMD" \
  --mace-python "$PY_MACE" \
  --symmetrix-python "$PY_SXL" \
  --symmetrix-cache-dir "$OUT/symxl_json" \
  --lmp-sym-bin "$LMP_SYM_BIN" \
  --symmetrix-latest-json-dir "$SYM_LATEST_MODELS" \
  --models omat0-medium omat0-small \
  --systems srtio3 \
  --sizes 1000 5000 10000 50000 100000 250000 500000 1000000 2500000 5000000 10000000 26796875 50000000 \
  --workloads md static \
  --modes loupmd_auto loupmd_whole loupmd_folded_tiled loupmd_device_wavefront loupmd_host_tiled loupmd_host_wavefront symmetrix_lammps mace_cueq symmetrix_xl_standard symmetrix_xl_tiled \
  --orientation-test \
  --min-free-ram-gib 12.0 \
  --wheel-path "$WHEEL_PATH" \
  --git-sha "$LOUPMD_GIT_SHA" \
  --resume
```
Datacenter H100 80 GB / A100 40 GB (check VM host RAM reserve `--min-free-ram-gib 12.0` on 83 GB Colab VMs):
```bash
$PY_LOUPMD bench_capacity.py \
  --outdir "$OUT/capacity_h100" \
  --structures-dir ../structures \
  --model-dir "$MODELS_DIR" \
  --loupmd-python "$PY_LOUPMD" \
  --mace-python "$PY_MACE" \
  --models omat0-medium \
  --systems srtio3 \
  --sizes 1000 10000 100000 500000 1000000 2500000 5000000 10000000 20000000 \
  --workloads md static \
  --modes loupmd_auto loupmd_whole loupmd_folded_tiled loupmd_device_wavefront loupmd_host_tiled loupmd_host_wavefront mace_cueq \
  --orientation-test \
  --min-free-ram-gib 12.0 \
  --wheel-path "$WHEEL_PATH" \
  --git-sha "$LOUPMD_GIT_SHA" \
  --resume
```

### 3. Default-Path Accuracy, Paired-Timestep NVE, Water Observables & Large MD (`bench_validation_md.py`)
```bash
# Default-path 3x accuracy gate (all models + upstream POLAR stress bug FD verification)
$PY_LOUPMD bench_validation_md.py --task accuracy \
  --outdir "$OUT/validation" --structures-dir ../structures --model-dir "$MODELS_DIR" \
  --loupmd-python "$PY_LOUPMD" --mace-python "$PY_MACE" --ref-device cpu \
  --wheel-path "$WHEEL_PATH" --git-sha "$LOUPMD_GIT_SHA" --resume

# Paired-timestep NVE conservation (whole-cell AND tiled/wavefront, 3 seeds, 20 ps)
$PY_LOUPMD bench_validation_md.py --task nve \
  --outdir "$OUT/validation" --structures-dir ../structures --model-dir "$MODELS_DIR" \
  --loupmd-python "$PY_LOUPMD" --nve-ps 20.0 --nve-seeds 11 23 37 \
  --wheel-path "$WHEEL_PATH" --git-sha "$LOUPMD_GIT_SHA" --resume

# Liquid water 300 K NPT density + NVE RDF & MSD self-diffusion (OFF24-medium & POLAR-1-M SPME)
$PY_LOUPMD bench_validation_md.py --task water_obs \
  --outdir "$OUT/validation" --structures-dir ../structures --model-dir "$MODELS_DIR" \
  --loupmd-python "$PY_LOUPMD" --models off24-medium polar1-m \
  --npt-ps 120.0 --npt-discard-ps 40.0 --prod-ps 200.0 \
  --wheel-path "$WHEEL_PATH" --git-sha "$LOUPMD_GIT_SHA" --resume

# Large-scale 250k-1M atom moving tiled/wavefront MD stability (5-10 ps)
$PY_LOUPMD bench_validation_md.py --task large_md \
  --outdir "$OUT/validation" --structures-dir ../structures --model-dir "$MODELS_DIR" \
  --loupmd-python "$PY_LOUPMD" --models omat0-medium --system srtio3 \
  --large-atoms 500000 --large-ps 5.0 --capacity-mode auto \
  --wheel-path "$WHEEL_PATH" --git-sha "$LOUPMD_GIT_SHA"
```
