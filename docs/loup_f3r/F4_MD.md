# V49 revision 1: native MD checks

**Both Cavity G and the FACTO-S reconstruction passed 12/12 terminal static controls but failed conservation on all six starts each.** Every trajectory exceeded 0.02 meV/atom within 200 fs. Both families showed large excursions and heating on Si12O4. These diagnostics are separate from the [16k research screen](F4_SCREEN.md): no rankings, held-label comparisons, timings or deployment claims follow from them.

## Terminal 16k models: 10 ps on the OMat24 head

Recipe C, 16,384 structures, 4,096 updates, terminal epoch-32 EMA, fit seeds 42–44. All three archived FACTO-S reconstruction fits had new trajectories on the **same revision-one sm86 MD executable** as G, through its V48 reader. The older [MatPES results](PHYSICS_FACTO_E24.md) use a different head and training exposure and are **not** the control.

Each measured model/cell passed the nominal and separate 0.8 Å graph checks described below. Only nominal frame 0 entered undamped velocity Verlet: same periodic cells, elemental masses, initial 300 K velocity seed 42, FP32 graph, skin 0.5 Å, 10,000 steps at 1 fs, every step recorded. Fit seed is **not** velocity seed. The gate is the largest absolute change in physical PE + KE from step zero, ≤0.02 meV/atom. First is the first violating step. Energy values retain their signs in meV/atom; times are fs. The 200 fs column is the peak of that prefix of the same trajectory, not another run.

| Model / fit | Cell | First | 200 fs | Peak @ fs | Final | K at peak / max K | Drift per ps |
|---|---|---:|---:|---:|---:|---:|---:|
| G 42 | STO-40 | 10 | −0.0580592 | −0.070444734 @ 8035 | −0.00702963 | 492 / 530 | +0.00005032 |
| G 43 | STO-40 | 22 | −0.0213901 | −0.049092843 @ 6542 | −0.00708468 | 549 / 594 | −0.00042098 |
| G 44 | STO-40 | 8 | −0.0758626 | −0.094441414 @ 2037 | −0.05685487 | 529 / 560 | +0.00071493 |
| FACTO-S 42 | STO-40 | 65 | −0.0235864 | −0.036446765 @ 9262 | −0.02053440 | 415 / 415 | +0.00010675 |
| FACTO-S 43 | STO-40 | 131 | −0.0231437 | −0.041419744 @ 661 | +0.01023767 | 430 / 516 | +0.00011578 |
| FACTO-S 44 | STO-40 | 16 | −0.0354728 | −0.058374491 @ 7085 | −0.01804465 | 442 / 505 | −0.00030555 |
| G 42 | Si12O4 | 3 | −0.1101791 | −0.76449215 @ 4040 | −0.04608078 | 3012 / 3508 | −0.00290431 |
| G 43 | Si12O4 | 2 | −0.1645261 | −1.2131135 @ 9487 | −0.00354705 | 2872 / 3568 | −0.00716545 |
| G 44 | Si12O4 | 2 | −0.1116234 | −0.41752594 @ 1088 | −0.06626134 | 1929 / 2296 | −0.00112896 |
| FACTO-S 42 | Si12O4 | 2 | −0.1598477 | −0.78542027 @ 4426 | −0.15357325 | 2809 / 3594 | −0.00174512 |
| FACTO-S 43 | Si12O4 | 2 | −0.2142512 | −0.58101333 @ 9874 | −0.10615948 | 3614 / 3631 | −0.00355347 |
| FACTO-S 44 | Si12O4 | 2 | −0.1543998 | −0.51703755 @ 6601 | −0.11803629 | 2699 / 3333 | −0.00020536 |

All twelve runs completed with `gate10ps=FAIL` and native status 2. All 120,012 endpoints reconciled to printed PE and KE within 6.26e−8 meV/atom. Five final values alone would falsely pass, including G43 on Si12O4: its final change was just −0.00355 despite a −1.21311 peak only 513 fs earlier. No steps were excluded or repeated. The three guards exited 0: the groups retained the failed trajectories, not a pass on the energy gate. The FACTO-S client connection timed out during the last trajectory; the original guarded group completed and retained every command status and log without a restart.

**Matched observations.** On STO-40 the absolute peaks and maximum temperatures were higher for G in all three pairs. On Si12O4 the direction changed with seed: G minus FACTO-S absolute peak was −0.02093, +0.63210 and −0.09951 meV/atom for 42, 43 and 44. Every Si12O4 trajectory crossed the limit by 3 fs and reached at least 2,296 K. Temperature reflects kinetic energy, not total-energy loss; the 300 K initial condition was not thermostatted.

**Fluctuations versus drift.** Drift is the signed least-squares slope of the physical energy change against time in ps, with intercept, on all 10,001 endpoints per start. The absolute fitted 10 ps change was 0.71–8.58% of peak for G and 0.39–6.12% for FACTO-S. Linear time explained <3.14% of the variance in each trace. Each returned inside ±0.02 after its peak, even the late Si12O4 peak at 9,874 fs. This is evidence against steady linear drift as the dominant source of the observed peaks, **not** evidence of bounded error beyond 10 ps. Static derivative agreement and these time series cannot apportion the excursions between integration error, the sampled potential's curvature and finite-precision force or energy evaluation.

### Terminal reproduction and receipts

Use the [guarded procedure below](#private-reproduction-and-signatures) with `graph=()`, nominal and contact checks, and `--steps 10000` for nominal motion. Select `ck=$R/runs/F4G-C-16384-$seed/final.loupf` for G or `ck=$C/loup-f3r-facto-run-v1/runs/F-C-16384-$seed/final.loupf` for FACTO-S. Require `LOUPFV49` with `F4=Cavity-v3 variant=G` or `LOUPFV48` with `FACTO-S=1 reconstruction`, respectively. The [historical report](facto.json) and [corrected runtime manifest](facto.runtime.json) bind the same C fit hashes. Three groups (G42/44, FACTO-S 42–44, G43) verified training receipts, epoch-32 equality, head, model tags and executable hashes before and inside each guard. The private receipts include file hashes, raw PE + KE checks, first crossings, peaks, temperature maxima and times, endpoint temperatures, drift fits and ten consecutive 1 ps windows. SHA-256 under `$C/loup-f4-md/v49-26377216ed93/screen/` and for the terminal inputs:

```text
81355952b86abf88a3116d885a04e28a9f32f91c06b5e5c4ceedc3d3d06ab701  G42-44/physics.json
c0296cef341fb14c3bbc07126bb2b1f8d4986e9e00c4cf645f12244f39a0e38a  G43/physics.json
b8fcf90093d09c831a6421367ad978716653a838c2a3c52c50be5b14937f3c81  FACTO-C-42-43-44/physics.json
9a706be697fe0f77ead6d46248015fe840c9b35da9b1c30b9917c8609057d041  G 42 final.loupf
075f72cc05932ff1ad7c37432ab6511b2b4fda0b57e6b55375638078e2fd9c18  G 43 final.loupf
e2564f074132b8bf86159426043378779a7aef9158055f7b46ae3cfda3537a4f  G 44 final.loupf
00eaadf94855e446aa5f244215a02dfcd6eba0824226d4e768bccd35c0f6ff21  FACTO-S 42 final.loupf
668d6c5bb5d3d4bd5d4684a235e220346f59ff2e634554da3ab5059f6c7515da  FACTO-S 43 final.loupf
1d8253f64fddb9950f883dc34d30813806d8cd49ada7ea604bb84f42b0582f35  FACTO-S 44 final.loupf
```

## Separate 40-update mechanical checks

**All eight smoke controls passed. Both 200 fs smoke trajectories exceeded 0.02 meV/atom.** These short fits are distinct from the terminal models above.

These are the **40-update, seed-42 TRAIN smoke EMAs** (5,120 presentations), not scored fits. MD used G, OMat24 only, frame 0 of each cell as geometry only. There was no MatPES comparison or label scoring. Only the corrected [revision-one release](F4_CHECKS.md) and its fresh weights were used.

### Technical controls

On STO-40 and Si12O4, evaluate the nominal frame and a separate perturbation of its shortest distinct-atom bond to 0.8 Å, each with and without a CUDA graph. All four graph/eager pairs agreed in **printed** energy, six stresses and check diagnostics. This is not a bitwise claim about every force component. Worst errors across both cells and modes: energy in eV/atom, force in eV/Å, tensile stress in eV/Å³.

| Geometry | FP64 comparison: ΔE / force RMSE / max ΔS | Signed force range | Net force/atom | Energy FD: ΔF / max ΔS | O(3): ΔE / force RMSE / max ΔS |
|---|---|---|---:|---|---|
| Nominal | 1.196e−7 / 1.0924e−6 / 2.2793e−8 | −1.6447e−8 to +2.6558e−8 | 3.3307e−16 | 4.10886e−7 / 2.26875e−8 | 3.72529e−8 / 9.47072e−7 / 3.42374e−8 |
| 0.8 Å | 2.9505e−8 / 1.0302e−6 / 4.8697e−8 | −5.5181e−8 to −3.6755e−8 | 2.7478e−15 | 7.28393e−7 / 4.83096e−8 | 2.98023e−8 / 9.3352e−7 / 4.52716e−8 |

The [native checks](../../tools/loup_f_md/check.cuh) use the larger of 3× the corresponding FP32-oracle error against FP64 and floors of 1e−5 / 1e−5 / 1e−7 for E/F/S. Net force is the largest absolute summed component divided by N, limited by the force tolerance. Signed force is the mean error projected onto the reference component signs. Rotation and reflection transform atoms and lattice, with twice the E/F/S limits. FP64 central energy differences compare directly to deployed FP32 output: the strongest reference force component (step 1e−5 Å) and six strain components (step 2e−6). Limits are the larger of 1e−6 times the absolute reference derivative in output units and 5× the force or 2× the stress tolerance.

### Physical diagnostic, separate from technical acceptance

Nominal cells only. Fixed cell, undamped velocity Verlet, 1 fs, 300 K initial velocities with seed 42, FP32 graph, skin 0.5 Å. Every endpoint counts. Signed changes are `1000 × [(PE + KE) − (PE₀ + KE₀)] / N` in meV/atom. First is the first absolute change above 0.02; peak retains the sign at the largest magnitude. Steps equal fs.

| Cell | First @ step | Peak @ step | Final | Max K | Min Å | List builds |
|---|---:|---:|---:|---:|---:|---:|
| STO-40 | −0.031001613 @ 5 | −0.70067439 @ 192 | +0.13485571 | 6,484.25 | 1.47093 | 32 |
| Si12O4 | −0.083735092 @ 1 | −2.3777014 @ 17 | −0.95583661 | 11,031.76 | 1.47575 | 40 |

All 402 consecutive endpoints reconciled to printed PE and KE within 3.13e−7 meV/atom, including the same peak steps. Both processes exited 0 with `gate10ps=NOT_10PS`: completion is **not** a conservation pass. No endpoints were removed, no corrected energy substituted and neither start was retried. These observations alone do not identify the cause of the excursions. The [deployment gate](F4_CONTRACT.md) remains the full 10 ps, 1 fs all-start test on the relevant trained fits.

## Compute Sanitizer: force evaluation only

The G and H smoke EMAs each produced 19 finite force rows on the same odd-sized OMat24 TRAIN frame. All six unfiltered processes exited 0: memcheck and synccheck reported zero errors, racecheck zero errors and warnings. This does **not** cover training or MD graph execution. The initial wrapper exited 1 because it expected the G memcheck summary on stderr. The preserved stdout contained the clean summary; the corrected parser checked it offline. Only the remaining five cases ran under the next authorization and guard. G memcheck was not repeated.

## Private reproduction and signatures

Use the [signed loader and guard protocol](F4_SCREEN.md#private-reproduction) with `C=/mnt/homes/zwingel`, `R=$C/loup-f4-screen-v1`, `pkg=$C/loup-f4-kernel/v49-26377216ed93`, `SM=86`. Source tree `26377216ed93a954288b43146b81e5b11198a2c3`; package sums SHA-256 `8da95c2821c3a6844fdfba03b2a70c97db1f4a7d922a74694a4cc33f9c74812d`. Exclusive coraline RTX A4000, driver 595.99.02. Verify inputs and loader before and inside the guard. MD admission observed no compute PIDs, 0% utilization and 15,967 MiB free in three samples 10 s apart and again inside the guard. Guard exit 0.

Argument vectors for authorized groups, **not standalone launches**. For `xyz` use `$C/loup-f-experts/exp1/sto-40.xyz` then `$C/loup-f-tensor/sy1/panel/Si12O4.xyz`. For each run all four check combinations (`graph=()` or `graph=(--no-graph)`, `contact=()` or `contact=(--contact 0.8)`). Run NVE once per cell after the static checks. Sanitizer is separate: `arm=G,H` in turn and `tool=memcheck,racecheck,synccheck` in turn.

```bash
src=$pkg/src86
ck=$R/smoke/F4G-C-16384-42/final.loupf
base=("$src/build/loup_f_md/sm_86/loup_f_md" --ckpt "$ck" --head omat24 --xyz "$xyz" --frame 0 --skin 0.5)
check=("${base[@]}" --mode check "${graph[@]}" "${contact[@]}")
nve=("${base[@]}" --mode nve --integrator verlet --dt-fs 1 --temp 300 --seed 42 --steps 200 --every 1)
sanitize=(compute-sanitizer --tool "$tool" --error-exitcode 64 "$src/tools/loup_f_gate1/bin/loup_f_forces"
          "$R/smoke/F4${arm}-C-16384-42/final.loupf" omat24 "$R/mixed/odd.xyz")
```

The two MD receipts under `$C/loup-f4-md/v49-26377216ed93/smoke/G42/` bind the inputs, commands, logs and exit statuses. The sanitizer receipt binds both groups. SHA-256:

```text
3a535692876955984fd4c99b6d65fd1d542651c53def291afb0bb61814e08d3a  controls.json
15ff5bc8c4eaecd7b902c53fdf344465d0eb6f75e1ac7858a2939193b8f0a374  nve.json
9c0397ce62ba38fae8adfcd6c1e0225dd65f216a894e8c58897293daf1e86d5d  $C/loup-f4-sanitizer-26377216ed93-five/exit.json
fd6a50fea6afa85ca07ecb35248712e60f3af92317daadbf2471eb36c0d40606  $C/loup-f4-sanitizer-26377216ed93/G-memcheck.csv
c445c6cb123b81e2fb969e469e4b6bf1d1fc450b144fbce02730d59d273b38c4  loup_f_md
8cdd7eec5cb460cdae58f82d6ea150caa9262215fae7197e1710a6fa055d2c9a  G final.loupf
1fb6ad7d01304523e919211e31664fefc7d0594e2ff953cd1ad8278097c9ad91  H final.loupf
4dd50808a9882bc76b61c9b745661d8f1487d0ab0d86794686244c76d9e3b008  mixed/odd.xyz
c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451  sto-40.xyz
aa61b2446b117c86dcea7107756dd76b8ea43df8d2798d66810219976b81dfbf  Si12O4.xyz
```
