# Loup-F3R native evaluation and molecular dynamics

Build from the LoupMD worktree root for the GPU that will run it:

```sh
make -C tools/loup_f3r_md NVCC="$(command -v nvcc)" ARCH=sm_89 loup_f3r_md
bin=build/loup_f3r_md/sm_89/loup_f3r_md
```

This standalone executable reads a **trained F3R deployment checkpoint** from LoupGYM, not a legacy `.loupf` file or optimizer state. No training command is installed into `loupmd`. Use the required GPU guard for each run. Benchmark only on an eligible native workstation, never the local development GPU.

## Deployment decision: HOLD — 17 December 2026

**No F3R tier qualifies for release, compression or A100 execution.** These are design ceilings, not measured F3R results. Each row applies to one model and precision, not the best score from each of several fits. R1–R6 identify architectural variants, not deployment tiers.

| Target | General OMat24 | Rare contacts | Low-force MatPES | A100, 5,000-atom STO |
|---|---:|---:|---:|---:|
| F3R-FAST | 205 | 340 | 160 | 90 |
| F3R-BALANCED | 175 | 285 | 130 | 120 |
| F3R-ACCURATE | 155 | 240 | 100 | 220 |
| F3R-REFERENCE | 120 | 190 | 90 | No initial speed ceiling |

Force columns are component RMSE in meV/Å on the [full development masks](../../docs/loup_f3r/DATA.md#how-to-read-the-scores). The last column is moving, whole-step ns/atom-step, including list updates, forces, energy, stress and integration. **Unmeasured for F3R.** Do not substitute legacy K5 rates, extrapolate from Ada, or use the exploratory +2 meV/Å low-force margin for promotion.

* **Accuracy not established.** The [32-update fits](../../docs/loup_f3r/screen_start32.json) used a single TRAIN-derived smoke split. They do not supply the matched three-seed development results or independent, parent- and prototype-disjoint confirmation. Require the [numerical checks](CHECKS.md), [decision gates](../../docs/loup_f3r/README.md#decision-gates), energy/stress and response checks, and independent thermal and trajectory evidence before promotion.
* **Physical limit already exceeded on tested starts.** The [matched R1/R6 runs](../../docs/loup_f3r/SCREEN.md#do-full-width-models-learn-in-the-first-32-updates) reached 0.065400/0.025861 meV/atom on STO-40 and 0.050985/0.063528 on Si12O4. All four were `NOT_10PS` (40 fs, 300 K, seed 42); none can establish a pass. No other variant has a recorded all-start pass. Require **every** prescribed start and velocity seed to stay at or below 0.020 meV/atom maximum absolute physical PE+KE excursion over 10,000 undamped 1 fs Verlet steps. Missing starts, alternate integrators and corrected energies do not count.
* **Hardware not authorized.** A shared-runtime availability note is not an allocation or permission. Preserve the hold until a scientifically eligible checkpoint and explicit A100 authorization both exist. A throughput-constrained tier then needs actual target-GPU evidence before release.

**Offline build receipt.** A clean Git archive of `ce0b95054c6e4bb33059460522cf856181298f49` built and linked `driver.cu` and `engine.cu` in WSL with CUDA 13.3 (`nvcc V13.3.33`). `cuobjdump --list-elf` found three `sm_80` cubins in the executable (observed executable SHA-256 `a8c1c4bafd21687c5d5ce47b4a9cb5c57f2cb84afb46fe6f2a1cb6c47dd05fe4`). This confirms code generation and linkage only: no A100 runtime, memory, numerical or timing result.

```sh
make -C tools/loup_f3r_md NVCC=/usr/local/cuda-13.3/bin/nvcc ARCH=sm_80 -j2 loup_f3r_md
/usr/local/cuda-13.3/bin/cuobjdump --list-elf build/loup_f3r_md/sm_80/loup_f3r_md
```

Decision sign-off: Dynamics, native MD qualification review — **HOLD**.

## Single structures and numerical checks

```sh
args=(--ckpt model.f3r --head matpes --xyz periodic.xyz --frame 0)
"$bin" "${args[@]}" --mode eval
"$bin" "${args[@]}" --mode check
"$bin" "${args[@]}" --mode check --contact 0.8
"$bin" "${args[@]}" --mode eval --precision fp64 --no-graph
```

`eval` is the default. The head name must be present in the checkpoint; a geometry may be evaluated with any supported head. `--frame` selects one zero-based extended XYZ record. Use `--precision fp32` (default) or `fp64` for the model. Positions, cell, Cartesian periodic translations, force output, energy accumulation, strain output and integration are double precision. `--no-graph` disables CUDA graph replay.

Outputs are total cell energy (eV, including offsets and core), force components (eV/Å) and **tensile-positive configurational stress** (eV/Å³) in `xx yy zz xy xz yz` order, not ASE six-vector order. For an isolated geometry without a volume, `eval` prints the strain derivative in eV instead. The RMS and maximum are over force components, not errors against input labels. Periodic lists contain every image within cutoff plus skin, including nonzero self images. `list_edges` counts those candidates, not just active edges. Single-point isolated and partial-periodic inputs use direct image enumeration. Moving trajectories and `check` require three periodic axes.

`check` compares deployment against the same trained potential evaluated in FP64 on an independently enumerated, unpadded-by-skin neighbor list. It measures the FP32 baseline with that enumeration as well. The limits are three times the baseline absolute energy error per atom, component force RMS error and maximum stress error, with floors `1e-5 eV/atom`, `1e-5 eV/Å` and `1e-7 eV/Å³`. It reports mean signed force error, checks net force per atom, compares the deployment force at the largest reference component and all six stresses to central differences of FP64 energy, and checks a rotation and a reflection of the atoms and cell. `--contact A` moves a distinct atom along the shortest bond to the specified separation before checking. These checks do **not** measure accuracy against DFT or independently validate the model equations. Exit 2 means a numerical gate failed; exit 1 denotes an input or execution error.

## Paired development predictions

```sh
mkdir predictions
for head in matpes omat24; do
  "$bin" --mode forces --ckpt model.f3r --head "$head" --xyz "panel/$head.xyz" \
    --properties "predictions/$head-properties.csv" > "predictions/$head.csv"
done
```

`forces` processes **all** records in order, one structure at a time. Input force labels are required; an explicit frame head must match. Standard output is exactly `frame,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz` for [paired_screen.py](../loup_f_gate1/paired_screen.py). Both indices start at zero. The optional new file `--properties` contains `frame,atoms,energy_eV,xx,yy,zz,xy,xz,yz` with model stress in eV/Å³ and requires nonzero volumes. Keep the model and input hashes with each prediction directory. Check the process exit code before scoring.

## Moving trajectories

```sh
"$bin" "${args[@]}" --mode nve --integrator verlet --dt-fs 1 --temp 300 --seed 42 --steps 10000 --every 250
"$bin" "${args[@]}" --mode nvt --temp 300 --damp-fs 100 --steps 1000
"$bin" "${args[@]}" --mode heat --temp 300 --end-temp 5000 --steps 10000 \
  --hold-steps 2000 --cool-steps 10000 --damp-fs 100 --trajectory cycle.xyz
"$bin" "${args[@]}" --mode npt --temp 300 --pressure-bar 1 --damp-fs 100 --pdamp-fs 1000 --trajectory pressure.xyz
```

Each command starts from the given positions and freshly seeded Maxwell velocities with center-of-mass motion removed and kinetic energy set for `3N−3` degrees of freedom. At least two atoms are required. The step is **1 fs**, with one fresh full conservative force per step after initialization. The default neighbor skin is `0.5 Å`; `--skin` changes only the list margin. Displacement is checked before each force; the GPU rebuilds when necessary. NPT accounts for cell deformation in that check and updates periodic translations every step.

* `nve` uses velocity Verlet, never thermostatting or substituting a shadow energy. `--every` controls reporting only. From step zero through every physical endpoint, `dE_meV_at` is `1000 × [(PE + KE) − (PE₀ + KE₀)] / N`. The summary reports its final value, maximum **absolute** excursion, peak step, and fitted change over the run. Only exactly 10,000 steps qualify for `gate10ps`; the limit is **0.02 meV/atom**. A failed gate returns 2, shorter or longer runs report `NOT_10PS`. A tiny fitted checkpoint or a short finite trajectory is not production qualification.
* `nvt` and `heat` use the LoupMD Langevin integrator with zero-sum random forces. `heat` ramps the target over `--steps`, then optionally holds and cools back to `--temp`. Those extra steps are additive and retain velocities and noise state. Reports include both schedule junctions. Temperature, closest listed pair, unwrapped mean squared displacement and fraction displaced by more than 1 Å are diagnostics, not proof of melting.
* `npt` uses LoupMD's isotropic MTK integrator (three-link thermostat and barostat chains). Positive pressure is compressive. `P_bar` includes the kinetic term; the predicted stress does not. The displacement includes affine cell motion. The displayed change in physical energy for thermostatted or barostatted trajectories is **not** a conservation gate.

`--trajectory` creates a **new** extended XYZ file at report boundaries, including step zero and the last step. Positions are unwrapped (Å); `velocity_A_fs`, `pred_force`, `pred_PE_eV`, `KE_eV` and `pred_stress_eV_A3` are physical endpoint values, not reference labels. `closest_A` covers all sampled endpoints. A separation of `inf` means no listed neighbor. For LAMMPS integrator provenance and licensing see [NOTICE](../../NOTICE.md) and [the engine integrators](../../src/integrator.cu).

## Whole-trajectory measurements

```sh
"$bin" "${args[@]}" --mode nve --benchmark --steps 300 --every 100
"$bin" "${args[@]}" --mode nve --compare-ckpt other.f3r --steps 10000 --every 250
```

`--benchmark` times a single run. `--compare-ckpt` runs `A B B A B A A B` in one process, mapping the named head and elements separately and restarting from identical initial conditions. `--steps` must be at least twice `--every`; trajectory output is disabled. Wall time excludes initialization and the first `--every` steps but includes neighbor refresh, integration, every-step diagnostics, reporting and memory sampling. The gate includes warm-up. `nve_clock` reports steps/s, ns/day, ns/atom-step, rebuilds and replay counts. Sampled device-wide memory includes other processes and is not peak model residency. `nve_ratio` gives B/A wall-time ratios for both orders and combined. Log GPU sharing and clocks, sustain at least three measured seconds per arm on power-capped Ada and repeat both build orders before interpreting a speed difference. The printed fingerprints are identity tags, not cryptographic hashes.
