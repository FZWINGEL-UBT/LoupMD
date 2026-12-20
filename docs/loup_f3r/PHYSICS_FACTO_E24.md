# FACTO-S reconstruction: terminal T24 C physics

**Only STO-40 seed 43 passed 10 ps.** All three STO starts passed the 200 fs prefix, but seeds 42 and 44 later crossed the limit. Every Si12O4 start failed by 3 fs. The 12 numerical checks passed. This native reconstruction does not meet the [preregistered all-start requirement](FACTO_T24.md#joint-terminal-diagnostics).

## Matched outcomes

Absolute 10 ps peak in meV/atom, median / worst across fit seeds 42–44. All arms use terminal C EMAs at 98,304 updates. Only F was run here. The other results are archived, not retrained or rerun.

| Arm | STO-40 | Si12O4 | Pass 200 fs | Pass 10 ps |
|---|---:|---:|---:|---:|
| F (FT) | 0.022685906 / 0.023892675 | 0.65695868 / 0.66964601 | 3/6 | 1/6 |
| [M (MED), primary](PHYSICS_MEDIUM_E24.md) | 0.019761784 / 0.020067374 | 0.84892068 / 1.4695488 | 3/6 | 2/6 |
| [B (BT)](PHYSICS_ROTATE_E24.md) | 0.018117995 / 0.020863411 | 0.54997055 / 0.64033835 | 3/6 | 2/6 |
| [S (MT)](PHYSICS_MT_E24.md) | 0.018376553 / 0.018493336 | 0.77860477 / 1.3505213 | 3/6 | 3/6 |

Against M, F reduced all three Si peaks but raised all three STO peaks. The same held against S. Against B, every Si peak increased. These are trajectory comparisons, not evidence about official FACTO weights, label accuracy or superiority at equal cost.

## Every-step physical energy

Signed PE + KE changes from step zero in meV/atom. `Peak @ step` retains the sign at the largest absolute excursion. First is the first step outside ±0.02 and its signed value. Steps equal fs. Each 200 fs prefix comes from the same full trajectory.

| Fit / cell | Through 200 fs | First: change | Through 10 ps | Final | Max K |
|---|---:|---:|---:|---:|---:|
| 42 STO | +0.013313504 @ 9 | 7065: +0.020082622 | +0.022685906 @ 8345 | +0.0039079007 | 360.2 |
| 43 STO | +0.013653887 @ 9 | — | +0.019413383 @ 4020 | +0.012612169 | 353.0 |
| 44 STO | +0.013142638 @ 9 | 1629: −0.020815686 | −0.023892675 @ 1631 | −0.000030796582 | 363.8 |
| 42 Si | −0.17441034 @ 166 | 2: −0.02033748 | −0.57580489 @ 6145 | +0.019947238 | 2961.0 |
| 43 Si | −0.14213312 @ 149 | 3: −0.02802343 | −0.66964601 @ 6399 | −0.0016838553 | 3308.6 |
| 44 Si | −0.17815095 @ 162 | 3: −0.027660985 | −0.65695868 @ 9232 | −0.23283915 | 2997.4 |

All 60,006 consecutive endpoints reconciled to printed PE and KE within 4.26e−8 meV/atom. Peak, final change, gate and exit status agreed, including all five failures (exit 2). **Every 250th step alone would falsely pass both failed STO starts**, reporting 0.014736494 and 0.011294091. Final values alone would miss four of five failures. The static checks do not determine the cause of the excursions.

Paired **absolute** peak differences, F minus each matched control in meV/atom. Positive is worse.

| Fit / cell | 200 fs: F−M / F−B / F−S | 10 ps: F−M / F−B / F−S |
|---|---:|---:|
| 42 STO | +0.000723059 / +0.000167724 / +0.001066389 | +0.002924122 / +0.004567911 / +0.004192570 |
| 43 STO | +0.001292650 / +0.001453689 / +0.000974595 | +0.001870714 / −0.001450028 / +0.003713954 |
| 44 STO | −0.001987576 / +0.001176388 / +0.000541503 | +0.003825301 / +0.006536366 / +0.005516122 |
| 42 Si | −0.15839463 / −0.06396746 / +0.02658945 | −0.27311579 / +0.02583434 / −0.77471641 |
| 43 Si | +0.00969880 / +0.043699847 / −0.03075550 | −0.08235170 / +0.02930766 / −0.10895876 |
| 44 Si | −0.00516400 / +0.06244735 / +0.06194662 | −0.81259012 / +0.17157434 / −0.02021568 |

## Numerical controls

6/6 nominal and 6/6 separate 0.8 Å probes passed; no quarantines. Native FP64 parity, FP64 central energy differences against the deployed strongest force component and six strains, rotation and reflection used the original scale-dependent limits. Maxima across starts except signed force ranges; E in eV/atom, F in eV/Å, tensile stress in eV/Å³. The [independent release checks](FACTO_CHECKS.md) are separate from these terminal tests.

| Geometry | ΔE / F RMSE / max ΔS | Signed F range | Net F/atom | FD ΔF / max ΔS6 | O(3) ΔE / F RMSE / max ΔS |
|---|---|---|---:|---|---|
| Nominal | 6.2681e−7 / 2.0157e−6 / 7.0358e−8 | −3.4404e−8 to +3.1761e−7 | 4.4409e−16 | 3.41149e−6 / 7.08187e−8 | 1.76951e−7 / 1.64499e−6 / 3.19417e−8 |
| Contact | 5.5344e−7 / 6.1539e−6 / 8.7278e−8 | +7.7987e−8 to +6.9997e−7 | 3.2918e−15 | 4.51089e−5 / 8.7409e−8 | 2.95043e−7 / 7.4176e−6 / 1.04067e−7 |

## Reproduction and signatures

Under `C=/mnt/homes/zwingel`, use the [static and NVE commands](PHYSICS_MT_E24.md#reproduction-and-receipts) without fragments. Set `src=$C/loup-f3r-kernel/facto48/src89`, `bin=$src/build/loup_f_md/sm_89`, `ck=$C/loup-f3r-facto-e24/runs/FT-{seed}/final.loupf` per fit. Geometry-only MatPES frame 0, FP32 graph, skin 0.5 Å, fixed periodic cell, undamped 1 fs Verlet, initial 300 K seed 42, `--steps 10000 --every 1`. No retests or timings.

Exclusive leeloo, RTX 4000 Ada 595.99.02. Three observations 10 s apart and an in-guard check: no compute PIDs, 0% utilization, 20,010 MiB free. Use `tc=$C/benchmark-loup-20261112/prefix/toolchain`, prefix `PATH` with `$tc/bin`, set `LD_LIBRARY_PATH=$tc/lib` only. Run [facto_loader.py](../../tools/loup_f3r_screen/facto_loader.py) with `89 "$src"` before the guard, then as its direct child with `89 "$src" --` followed by the command group. Both checks verified train, force and MD binaries and the resolution and SHA-256 of cuBLAS, cuBLASLt, libstdc++ and libgcc_s. Guard exit 0.

Native `7e80c7090b4e51cfbcd0f86d1a8fc02f5ada2bb1`; `LOUPFV48 EMA`, `FACTO-S=1 reconstruction`, `ZBL=4`, 6 Å. Initial files matched the signed scratch starts, with identical source readouts, species scales one and offsets zero. Metadata and E0 matched the original anchors. No S12 table. The two readouts separated and the monitored shared and source groups changed in both live and EMA. The final files matched epoch 24 byte for byte.

Retained `$C/loup-f3r-md/facto-e24/`: raw logs, statuses, loader and idle records, paired differences and technical checks. Verify `sha256sum --check receipt.sha256` there. SHA-256:

```text
2c061775c09a5277516eb9adf23e67c0e012972a9aa7c620152df11ecb7de725  loup-f3r-facto-e24/results/facto_e24.json
22a842eb910a30fc2b06a0144e1054164e1e26932c8d16b07c57d2e42cc86241  facto_loader.py
02ce443c1b5f17b8f62b086bf1b25ceacced79cd7499640e6b526c92141274d1  loup_f_md
a14ac69ed0b2e1e53eab79f2d890bf46da9c3263c2fd3df73dee26c40be3ea21  FT-42
34ac772541e1109393216b5abefdf8052ebc3a32f6cafc8a1552bf9ac55a25ea  FT-43
5cf4d2f95c14964fc0893378022c822de0699efc9751ee29ed8ee082b0ebc162  FT-44
88f32ef56692dd0d0b3c31e491555e6efbcf8b09e2dc1c437263435c0d09a8c7  manifest.json
a8818d3b7fff485ebe0e40661c416f4cad1577797191f555149b1b1768a54714  physics.json
3cb73ecb952ac6753c885188d5672f4f8a5b380a046becacd95f525133c6aed4  receipt.sha256
```
