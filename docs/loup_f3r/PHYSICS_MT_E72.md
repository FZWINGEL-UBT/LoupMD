# MIRAP-S: terminal MT72 physics

**No physical qualification.** All three STO-40 trajectories passed; all three Si12O4 trajectories crossed the 0.02 meV/atom limit by 3 fs. The 200 fs and 10 ps pass counts were both 3/6. All six nominal and six 0.8 Å technical checks passed. The longer training horizon did not fix the Si failures.

## Matched comparison

Absolute 10 ps excursion in meV/atom, median / worst across fit seeds 42–44. The two archived controls were not rerun.

| Terminal EMA | STO-40 | Si12O4 | Passed |
|---|---:|---:|---:|
| [BT72](PHYSICS_ROTATE_E72.md) | 0.021464131 / 0.02373455 | 0.61869394 / 0.69269155 | 1/6 |
| [MT24](PHYSICS_MT_E24.md) | 0.018376553 / 0.018493336 | 0.77860477 / 1.3505213 | 3/6 |
| MT72 | 0.018199897 / 0.019746275 | 1.3733869 / 1.5300915 | 3/6 |

Against BT72 at equal updates, MT72 reduced the STO peaks for seeds 43 and 44 but raised the seed-42 peak. **Every MT72 Si peak was larger than its BT72 and MT24 counterparts.** Compared with MT24, MT72 actually reduced the 200 fs Si peaks for 42 and 43; those short-window changes did not predict the full-window result. MT72 starts from scratch with a 72-epoch schedule, not a continuation of MT24. These are trajectory diagnostics, not model selection, wall-time comparisons or label accuracy.

## Physical energy, every step

Signed change in physical PE + KE from step zero in meV/atom. Peaks are signed values at the largest absolute excursion, `value @ step` (steps equal fs). First is the first step outside ±0.02, with its signed change. Each prefix belongs to the same 10 ps trajectory. Velocity seed 42, 300 K initial velocities, fixed periodic cell, undamped 1 fs Verlet, no retests.

| Fit / cell | Through 200 fs | First: change | Through 10 ps | Final | Max K |
|---|---:|---:|---:|---:|---:|
| 42 STO | +0.012975044 @ 13 | — | +0.019746275 @ 6477 | +0.003483467 | 342.7 |
| 43 STO | +0.01321094 @ 108 | — | +0.018060881 @ 9817 | −0.00062417194 | 344.8 |
| 44 STO | +0.013498267 @ 182 | — | +0.018199897 @ 1443 | −0.0016929023 | 369.4 |
| 42 Si | −0.12615815 @ 165 | 3: −0.027477856 | +1.5300915 @ 9909 | +1.2076336 | 4271.6 |
| 43 Si | −0.14140787 @ 194 | 2: −0.026495181 | −0.93050374 @ 4074 | +0.3771244 | 3743.6 |
| 44 Si | −0.16953541 @ 172 | 2: −0.020685765 | −1.3733869 @ 5130 | −0.32208891 | 4035.3 |

All 60,006 consecutive endpoints reconciled to printed PE and KE within 8.13e−8 meV/atom. The independent reductions agreed with all peak and final summaries and exit codes, including the three gate failures (exit 2). Every 250th step alone would understate all six peaks, e.g. 0.83386486 instead of 1.3733869 for Si seed 44. Si temperatures reached 1,427–1,749 K by 200 fs. Neither these temperatures nor static parity identify the cause of the crossings.

## Numerical controls

No quarantines. Maxima across starts, except ranges for signed force error. Units: eV/atom, eV/Å, eV/Å³. FP64 here is the native reference; the [independent smoke checks](MIRAP_CHECKS.md) and [MT24 composition caveat](PHYSICS_MT_E24.md#changing-composition-is-not-replication) are separate, not repeated terminal probes.

| Geometry | FP64 ΔE / F RMSE / max ΔS | Signed F range | Net F/atom | FD ΔF / max ΔS6 | O(3) ΔE / F RMSE / max ΔS |
|---|---|---|---:|---|---|
| Nominal | 1.1087e−5 / 1.0911e−5 / 2.6735e−6 | −2.0676e−6 to +5.6521e−6 | 6.2399e−8 | 1.11914e−5 / 2.6735e−6 | 1.17719e−6 / 2.39857e−6 / 1.28286e−7 |
| Contact | 1.16e−5 / 4.0424e−5 / 3.0417e−6 | −4.2966e−6 to +8.8711e−6 | 2.6729e−7 | 3.10828e−4 / 3.04176e−6 | 1.25915e−6 / 1.85717e−5 / 2.64641e−7 |

The [native checks](../../tools/loup_f_md/check.cuh) use the original scale-dependent limits, not the absolute floors alone. For example, MT-44 STO contact E/F/S tolerances were 3.511e−5 / 1.2689e−4 / 9.232e−6. Its strongest force component differed from the FP64 central energy slope by 3.10828e−4, below 5× the F tolerance. All six strain derivatives and both rotation and reflection passed.

## Reproduction and signatures

Use the [MT24 commands](PHYSICS_MT_E24.md#reproduction-and-receipts) with `ck=$C/loup-f3r-mt-e72/runs/MT-{seed}/final.loupf` for each fit, `C=/mnt/homes/zwingel`; no fragment run. MatPES frame 0, same geometry-only inputs, 0.5 Å skin, graph on, `--steps 10000 --every 1`. Guarded exclusive leto, RTX 4000 Ada 595.99.02, 0% utilization, no compute PIDs and 20,010 MiB free before each fit. Unchanged native `da894189d2d45de6cbf7261fff67054e0c37bb0c`, sm89 FP32, `LOUPFV46 EMA`, `MIRAP-S=1`, `ZBL=3`. Epoch-zero bytes and frozen S12 matched each paired MT24 start. All 30 live and EMA groups changed; final files equalled epoch 72 (294,912 updates, 75,497,472 presentations per fit).

Archive `$C/loup-f3r-md/mt-e72/` includes every-step logs, control lines, guard records and per-seed changes in absolute peaks relative to both controls. Verify `sha256sum --check receipt.sha256` there. SHA-256:

```text
1a4b051f1fcaaaa0afa479283cc2e0f473bfd6636a1a2409630216817d96a42b  loup-f3r-mt-e72/results/mt_e72.json
65e895785980126be2d8834ac97f67ec2894c536f419361d5f039d208b9b51fb  loup_f_md
638f57471771932f52530b8eba8bd65196d569ed3c4f779e902efaaac3005ab9  MT-42
52bd4e81f2bcee7d887b40b500b25db4a4b7c3cbe9e4f6fc2377dd7f55832e08  MT-43
426647274202e2e69c45a2522255cd587bf743810726e243b115b3cf298cd3d6  MT-44
7370ea56981b0085be31695655ddf96fba9265909580e11013f4e149d6fc7ed5  manifest.json
5f04bbbca09b164e43b793060faa2be1509c18b55618b34885ce1be07601cd88  physics.json
6d06b096fbc8eb740aefac65787e60ca464cbc2900a5ce88e65232b9c63bc7ac  receipt.sha256
```
