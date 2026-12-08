# Compressing the water student's angular state

The 16-bit implementation kept the calibrated four-radial student's water force accuracy with **7.3% shorter whole-MD steps** in the clean-build comparison on an RTX 5060 Ti. The two angular buffers shrank from **162.0 to 40.5 MiB** at 331,776 atoms. A version that reconstructs the original mixed-precision projections exactly also beat the control. Two independently learned alternatives gave much larger force errors. The experiment uses liquid water and the MACE-OFF24-medium teacher. [Final timing and allocation measurements](results/clean16-timing.json) · [Previously measured frontier](../bond-student/frontier.md)

## What to run

Use the **calibrated four-radial water checkpoint, its matching radial sidecar, and 16-bit angular replay**. The first layer accumulates four radial densities for neighboring H and four for O. For each of eight angular components, these eight numbers determine 32 learned projections. The ordinary engine writes the 32 projections for the force calculation. The new implementation stores the eight densities, then regenerates the projections in the reverse pass. The 16-bit version uses the same rounded density in both passes. No retraining was needed. [Weights](../bond-student/weights/water_radial4_calibrated_table.loupt) · [Radial sidecar](../bond-student/weights/water_radial4_basis.txt) · [Precision implementation](packed_replay.py) · [Build and verification](replay/README.md)

The clean build allocated the reduced buffers and ran the two checkpoints in forward and reverse order. The original s23n05w took **14.902**, the calibrated four-radial student took **15.196**, and its 16-bit implementation took **14.094 ns/atom-step**. The two 16-bit readings were 14.1002 and 14.0870. The force time with the skinned lists fell from 12.101 to 10.976 ns/atom-step. Amortized neighbor rebuilding stayed near 2.81. CUDA free-memory measurements around the two allocations gave **164 → 42 MiB**, including allocator rounding. The resulting 121.5 MiB reduction in requested memory applies to these buffers at this atom count. [Raw instrumented timing block](results/clean16-timing.json)

The clean build reproduced the 16-bit validation and test teacher RMSEs below. Individual force components moved by **0.986 meV/Å RMS on validation and 0.997 on test** relative to the ordinary engine. The maximum absolute teacher error on the archived test was **240.53 meV/Å**, versus **240.49** for the same calibrated weights and **202.42** for s23n05w. Compute Sanitizer reported zero memory errors on a 648-atom force call. [Clean validation](results/clean16-compare.json) · [Clean test](results/clean16-test.json) · [Memory check](results/clean16-memcheck.json) · [Binary hashes](results/clean16-build.json)

| Water checkpoint and angular representation | Angular payload, bytes/atom | Validation force RMSE | Archived test force RMSE | Whole MD, ns/atom-step |
|---|---:|---:|---:|---:|
| s23n05w fast reference, ordinary engine | 512 | 33.461 | 33.432 | 15.094 |
| Calibrated four-radial, ordinary engine | 512 | 32.403 | 32.527 | 15.217 |
| Same weights, exact replay | 256 | 32.403 | 32.527 | 14.499 |
| Same weights, 16-bit replay | 128 | **32.389** | **32.515** | **14.041** |
| Same weights, 12-bit replay | 96 | 32.671 | 32.804 | 13.967 |

Force entries are deployed Cartesian component RMSE in meV/Å against 30 validation and 60 archived test cells. Each timing is the mean of two runs in one forward/reverse ordering of all five configurations. They used 331,776 atoms, a 30-step warmup, 300 timed 1 fs NVE steps, CUDA graphs and displacement-triggered neighbor rebuilds. The 16-bit runs measured 14.0808 and 14.0003. The four-radial control measured 15.2164 and 15.2179. An earlier four-run comparison gave 14.0892 for 16-bit and 14.4658 for exact replay. The bytes describe the two angular banks. The timing block above reused the original allocations. [Five-way timing block](results/precision-comparison.json) · [Four-run comparison and force scores](results/precision.json) · [Exact replay qualification](replay/README.md)

Exact replay reproduced all 174,960 validation and test force components bit-for-bit. It stores both halves of each compensated tensor-core input and repeats the original multiply, accumulation and rounding. The 16-bit version stores the leading half. Its force RMSE changes by less than 0.02 meV/Å on each split. Its validation energy RMSE was **0.414 meV/atom**, versus **0.400** for exact replay. On the independent 16-frame 300/450 K fixture, 16-bit force RMSE was **33.320 meV/Å**, versus **33.335** for the ordinary calibrated engine. Its 48-frame close-contact force RMSE was **76.542 meV/Å**. Repeated use of the fresh fixture across studies limits its value as a blind test. [Split and molecular observables](results/observables.json) · [Fresh reference comparison](../bond-student/frontier.md)

### What limits further compression

| Angular representation | 300 K initial condition, 10 ps ΔE | 450 K initial condition, 10 ps ΔE | Rotation and permutation force discrepancy |
|---|---:|---:|---:|
| Ordinary | +0.0503 | +0.0250 | 0.658 |
| Exact replay | +0.0053 | +0.0297 | — |
| 16 bit | +0.0192 | +0.0544 | 0.819 |
| 12 bit | **+1.3246** | **+1.6204** | **6.085** |

Energy entries are endpoint changes in meV/atom for two 5,184-atom NVE runs per representation, one starting geometry at each temperature and 1 fs steps. The rotation test uses the RMS component discrepancy in meV/Å after jointly rotating, translating, and permuting each of four validation cells. The 12-bit version saved only 0.074 ns/atom-step over 16-bit and accumulated much larger energy changes. E4M3 at eight bits gave **48.195 meV/Å** on six prespecified cells, versus **31.958** for exact replay. The 16-bit choice passed the practical force comparison. Stress, long-run transport, other model shapes and other GPUs still require qualification for that choice. [NVE endpoints](results/nve.json) · [Rotation measurements](results/rotation.json) · [Six-frame screen](results/precision.json)

### High-accuracy water checkpoint

Keep the ordinary implementation for the calibrated Wave 15 student. Its eight radial functions per sender species give 16 inputs per angular component. The 16-bit implementation stored a 256-byte angular payload per atom in the original 512-byte allocation. The initial prototype omitted the derivative of Wave 15's equivariant gate and failed the force check. Restoring that operation gave finite predictions. In the corrected four-run timing block, stock took **38.992** and replay took **38.699 ns/atom-step**, a 0.75% shorter step. Deployed validation/test force RMSE rose from **18.725/18.767** to **18.852/18.887 meV/Å**. Fresh force error rose from 19.089 to 19.257. The 300 K and 450 K 10 ps endpoint energy changes increased from **0.045/0.042** to **0.393/0.435 meV/atom**. This checkpoint gave up measurable accuracy and energy conservation for a small timing difference. [Wave 15 results](results/wave.json) · [Wave 15 source and build](wave/README.md) · [Original checkpoint qualification](../bond-student/frontier.md)

## Independently learned representations

**Five density probes per flexible water.** One probe sits at the oxygen, two along the O–H bonds and two on opposite sides of the molecular plane. Each sums three compact radial functions for external H and three for external O. The state is 30 environmental scalars plus three internal coordinates per molecule. A symmetry-constrained polynomial converts the state into an energy. Differentiating the probe positions returns forces to the physical atoms. The water topology is fixed. Off-nuclear water sites have a long precedent. The tested choice here is the compressed density field and its learned cooperative energy. [Model and analytic forces](probe_density.py) · [Five-site water precedent](https://www.stat.berkeley.edu/~mmahoney/pubs/JCP08910.pdf)

The 532-coefficient version was fitted on all 540 training frames. On validation, the oxygen-only readout scored 150.92, the five-probe quadratic readout 85.08, and the stretch/bend-coupled readout **82.84 meV/Å**. The latter scored **83.06** on the archived test and **84.59** on the fresh fixture. Its six-coordinate finite-difference check agreed within 2.50 × 10⁻⁸ eV/Å. At 331,776 atoms the standalone CUDA prototype measured **138.47 and 139.64 ns/atom-step**, each with 39 probe-list rebuilds in 300 steps. Its force graph and host-triggered rebuild implementation differ from the optimized student engine. The GPU force calculation agreed with the CPU model to under 0.001 meV/Å RMS on the seed geometry. [Fit, controls and tests](results/results.json) · [Learned weights](results/weights.npz) · [Whole-MD log](results/md.log) · [CUDA source](probe_md.cu)

Adding all five probes to the native 4.3 Å checkpoint reduced validation force error from 36.07 to 35.27 meV/Å. For the faster 4.5 Å checkpoint the change was 34.65 to 33.89. Even with the additional readout, both missed the original 4.8 Å native reference's 33.21. [Residual fit](residual.py) · [Residual measurements](results/residual.json)

**Force-selected atomic density products.** A separate atomic model differentiates a scalar energy built from selected radial and angular moments and their products. On a stratified 64-frame training subset, the compact 44+128-term model reached **54.44 validation and 54.99 test meV/Å**. The larger 44+896-term dictionary reached **49.69 and 50.39**. The compact model has a 3,670-byte weights archive and a NumPy predictor for energy, forces and stress. [Dictionary study](dictionary/README.md)

**Molecule-pair neighbor records.** This alternative keeps all three atomic heads and all atomic pair messages. It shares one neighbor index and a nine-bit atom-pair mask between two waters. On 331,776 atoms its best forward gather, including packing, fell from **1.295 to 0.952 ns/atom**. For s23n05w, whole-MD means rose from **14.896 to 15.439 ns/atom-step** in the first block and from **14.966 to 15.337** in a second comparison within the same binary. Combining molecule blocks with the calibrated student's exact angular replay raised whole-MD time from **14.508 to 15.061**. The production list includes the skin, rebuilding the block indices consumes time, and the reverse pass still uses the original atomic list. [Implementation and benchmark](blocks/README.md)

The archive review included earlier single-layer models, B2 variants, hub and molecular graphs, sparse edge masks, radial compression, readout pruning, and the bond/site student. Novelty here is relative to the project archive. [History digest](../loup-t-history-digest.md) · [Current study ledger](../loup-t-ideas-to-try.md)

## Reproduction

Build the private 16-bit implementation from the repository root in Linux or WSL with CUDA and cuBLAS. The following commands use the project's local GPU queue. Use an unused build/output directory.

```bash
PKG="$PWD/plans/probe-density-student"
OUT="$PWD/.tmp_o/reproduce-angular16"
WATER="$PWD/.tmp_o/ws_hub/water_data"
GATE=/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py
python3 "$PKG/replay/build.py" --out "$OUT" --packed-bits 16 --arch sm_120 --jobs 2
python3 "$GATE" run --purpose 'water validation' --wait-minutes 180 -- \
  python3 "$PKG/replay/verify.py" compare --bin "$OUT" --xyz "$WATER/valid.xyz" --out "$OUT/valid"
python3 "$GATE" run --purpose 'water holdout' --wait-minutes 180 -- \
  python3 "$PKG/replay/verify.py" compare --bin "$OUT" --xyz "$WATER/teacher-test.xyz" --out "$OUT/test"
python3 "$GATE" run --purpose 'water whole MD' --wait-minutes 180 -- \
  python3 "$PKG/replay/verify.py" timing --bin "$OUT" --xyz "$WATER/valid.xyz" --out "$OUT/md"
```

For the standalone five-probe model, use Python with NumPy and SciPy. Its CPU fit accepts the archived water XYZ directory and optionally the expanded fresh fixture. The MD driver accepts the exported cubic seed cell. It uses double-precision coordinates and velocity Verlet, FP32 forces, a 1.2 Å skin, and checks maximum real and virtual-site displacements before each force evaluation. [Training and tests](fit_probe.py) · [Benchmark exporter](export_md.py)

```bash
python "$PKG/fit_probe.py" --data "$WATER" --out "$OUT/site"
python "$PKG/export_md.py" "$OUT/site"
nvcc -O3 -std=c++17 -arch=sm_120 "$PKG/probe_md.cu" -o "$OUT/probe_md"
python3 "$GATE" run --purpose 'five-probe whole MD' --wait-minutes 180 -- \
  "$OUT/probe_md" "$OUT/site/md-input.bin" 8 300
```
