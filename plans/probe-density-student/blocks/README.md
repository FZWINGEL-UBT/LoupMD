# Water molecule-pair neighbor blocks

This experiment leaves the frozen s23n05w potential, atom energies and individual hydrogen forces intact. The production second-layer gather visits the directed neighbors of one receiving atom. The alternative visits the neighbors of all three atoms in a water molecule together. One 32-bit record identifies a donor molecule, its periodic image and a nine-bit mask specifying the original atom pairs. Each selected pair still evaluates its own distance, species-specific cubic table and scalar/dipole messages. Distinct image shifts produce separate records. This requires known, fixed O–H–H membership.

Molecular and cluster-pair lists have precedents in classical MD. GROMACS documented three-site water groups, and Páll and Hess evaluated SIMD and GPU kernels that reuse particle loads across pairs of spatial clusters. Here the shared data are the learned sender features of a directed neural-potential gather. [GROMACS water-group algorithm](https://manual.gromacs.org/2019.4/reference-manual/algorithms/molecular-dynamics.html) · [Páll and Hess, 2013](https://arxiv.org/abs/1306.1737)

## Forward gather

The matched control instantiates the production `k_ws_b2r_gather_f16<2,1,128,true,0,2,false,0>` kernel. Both kernels receive the same CUDA-resident s23n05w first-layer outputs, quantized spline coefficients, geometry, periodic image shifts and neighbor list. The reported alternative includes packing current positions and sender features into molecule order each call and writes its outputs back into the original order. The microbenchmark builds its mask on the CPU once, outside timing.

| Water atoms | Production gather | Four lanes per molecule | Eight lanes | Sixteen lanes |
|---:|---:|---:|---:|---:|
| 648 | 14.396 | 34.580 | 36.156 | 30.503 |
| 41,472 | 1.321 | 1.221 | 1.136 | 1.222 |
| 331,776 | 1.295 | 0.952 | 1.023 | 1.125 |

Times are median ns/atom over four interleaved timing blocks on the local RTX 5060 Ti. The 331,776-atom cell had 15,313,920 directed atom pairs and 2,719,744 packed molecule/image records. All five gathered channels were verified for each launch shape and cell. The largest absolute discrepancy was 1.38×10⁻⁶ and the largest relative channel RMS discrepancy was 3.42×10⁻⁷. The 648-atom hot case lost time to the extra kernel launch.

The moving-list implementation rebuilds the molecule/image masks from the native atom CSR whenever the outer or second-layer list changes. It packs current positions and sender features at each force evaluation. The original force backward pass also reads the atom CSR. Fixed-capacity tile rows allow CUDA graph capture and add 65.8 MiB at 331,776 atoms, including the molecule index, positions and features. A row exceeding 128 distinct donor/image records stops this private diagnostic.

On the initial 300 K cell the 4.8 Å interaction graph touches 24.59 donor molecules per receiving molecule. The 5.65 Å neighbor list, including the 0.85 Å skin, touches 37.71. Of its molecule pairs, 34.8% have zero active atom pairs at these coordinates. A skinned molecular record therefore averages 3.67 active interactions and 5.89 stored atom pairs. This CPU census groups periodic images of the same donor molecule together. [Reproduce the geometry counts](census.py)

## Whole MD

The original atom list gave the faster MD step on both frozen students. Each comparison used a single binary in reference–blocks–blocks–reference order on the RTX 5060 Ti. Each leg ran 30 warmup and 300 timed 1 fs NVE steps on 331,776 atoms at an initial 300 K, using CUDA graphs and 2.50/0.85/0.40 Å outer/second/first neighbor skins. Means below are ns/atom-step. The directed-pair test used the calibrated four-function basis sidecar and the 32-bit exact replay with its right-sized workspace.

| Model | Whole MD, reference → blocks | Change | Force with skin, reference → blocks | Amortized rebuild, reference → blocks |
|---|---:|---:|---:|---:|
| s23n05w | 14.966 → 15.337 | +2.48% | 11.816 → 11.869 | 2.812 → 3.204 |
| Calibrated radial4 with replay | 14.508 → 15.061 | +3.81% | 11.355 → 11.503 | 2.827 → 3.268 |

Both calibrated paths rebuilt the outer list 13 times and the intermediate list 41 times per timed leg. Their total energy changes ranged from +0.0027 to +0.0035 meV/atom over 300 steps. A separate preliminary s23n05w comparison gave 14.896 versus 15.439 ns/atom-step. The isolated unskinned gather savings did not survive the skinned traversal and rebuilding the additional molecule index. [Per-leg measurements](results.json) · [Raw logs](runs)

## Physical force agreement

The same-process check compares complete Cartesian forces at exactly the same coordinates and on the same rebuilt CSR. A second stock evaluation gave zero difference in all four cases. Changing the gather reduction order can change the downstream mixed-precision forces. On each fixture, the RMS difference in the table also bounds the change in force RMSE against any common teacher. These are differences between implementations, in meV/Å.

| Model and geometry | Atoms | RMS force-component difference | Max component difference |
|---|---:|---:|---:|
| s23n05w, 300 K | 41,472 | 0.12797 | 16.108 |
| s23n05w, 450 K | 5,184 | 0.07952 | 2.608 |
| Calibrated radial4 with replay, 300 K | 41,472 | 0.02229 | 1.328 |
| Calibrated radial4 with replay, 450 K | 5,184 | 0.01509 | 0.742 |

Both students also completed 300-step dynamic checks on each geometry. Each instrumented run compared all five fields of 368 gather calls, including warmup and component checks. The largest absolute field difference over all four runs was 1.32×10⁻⁶. The runs each executed 64–69 molecule-index builds. [Machine-readable checks](results.json) · [Raw logs](runs)

## Reproduce

Use the Linux checkout or its WSL mount. The experiment requires a CUDA toolkit with `sm_120` support and the local FastMACE GPU FIFO. The staging script supplies the actual 300 K and 450 K validation fixtures from the archived s23n05w study. The source checkout supplies the frozen checkpoint, production kernels and trainer.

```bash
python3 plans/probe-density-student/blocks/stage.py
cd .tmp_o/design_dec5_blocks_repro
bash build.sh
python3 run.py
bash build_md.sh
python3 md_run.py verify
python3 md_run.py timing
bash build_combo.sh
python3 md_run.py combo_verify
python3 md_run.py combo_timing
python3 direct.py
python3 summarize.py > results.json
```

The build can reuse a compatible archived Wave-15 object set if it exists. Passing `--clean` to the build scripts compiles the necessary production units from source. All GPU executions go through `local_gpu.py run`. The microbenchmark and MD timing both use native mixed-precision evaluation with `LOUPT_WS_DG=2`.
