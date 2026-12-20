# MIRAP-S: terminal MT physics at equal updates

**3/6 starts passed at 200 fs and at 10 ps.** All three STO-40 trajectories stayed within 0.02 meV/atom. All three Si12O4 trajectories crossed at **2 fs**. No nominal or contact control failed. This is a fixed protocol diagnostic, not a production qualification or a model selection rule.

## Physical energy

[MT](MT.md) terminal EMAs only, 98,304 updates per fit. Geometry-only MatPES frame 0, fixed periodic cell, undamped velocity Verlet, 1 fs, 300 K initial velocities, velocity seed 42, graph enabled. Signed excursion is 1,000 × change in physical PE + KE from step zero divided by atom count, in meV/atom. The gate uses the largest **absolute** excursion. The 200 fs column is a prefix of each full trajectory, not another start. Steps equal fs.

| Fit / cell | First outside (step: signed) | 200 fs signed peak @ step | 10 ps signed peak @ step | Final | Max K |
|---|---:|---:|---:|---:|---:|
| 42 STO | — | +0.012247115 @ 13 | +0.018493336 @ 7119 | +0.005102124 | 346.5 |
| 43 STO | — | +0.012679292 @ 113 | +0.015699429 @ 1409 | −0.003523459 | 336.1 |
| 44 STO | — | +0.012601135 @ 11 | +0.018376553 @ 7693 | −0.002261405 | 361.9 |
| 42 Si | 2: −0.021612913 | −0.14782089 @ 104 | +1.3505213 @ 9162 | +0.96780014 | 3321.3 |
| 43 Si | 2: −0.021125563 | −0.17288862 @ 98 | −0.77860477 @ 8239 | +0.093102252 | 3580.1 |
| 44 Si | 2: −0.023262158 | −0.11620433 @ 32 | +0.67717436 @ 7211 | +0.092478988 | 3029.5 |

All 60,006 consecutive endpoints were finite and reconciled to printed PE and KE within 6.88e−8 meV/atom; maxima, terminal values and gate exits agreed. A 250-step sample would understate every peak, e.g. 0.96780014 instead of 1.3505213 for MT-42 Si. The Si starts heated strongly (1,393–1,761 K at 200 fs). The static checks do not isolate the cause of the excursions.

| E24 arm | STO median / worst absolute peak | Si median / worst absolute peak | Passed at 10 ps |
|---|---:|---:|---:|
| [RT](PHYSICS_ROTATE_E24.md) | 0.021020992 / 0.022103712 | 0.65532968 / 0.90027829 | 1/6 |
| [BT](PHYSICS_ROTATE_E24.md) | 0.018117995 / 0.020863411 | 0.54997055 / 0.64033835 | 2/6 |
| [CT](PHYSICS_CT_E24.md) | 0.019217288 / 0.019861320 | 0.52017831 / 0.73402933 | 3/6 |
| MT | 0.018376553 / 0.018493336 | 0.77860477 / 1.35052130 | 3/6 |

Each cell summarizes three fit seeds. MT had the smallest worst STO excursion but larger median and worst Si excursions than any archived control. No control reruns, relative promotion threshold, paired-clock comparison or locked labels.

## Technical controls

All 6 nominal and 6 independent 0.8 Å checks passed; no quarantines. Each checked deployment against native FP64, central FP64 energy differences against the deployed strongest force component and six strains, rotation and reflection. This FP64 path shares native training code; the [independent oracle](MIRAP_CHECKS.md) was a separate smoke test. Maxima across starts, except signed force ranges; E in eV/atom, F in eV/Å, tensile stress in eV/Å³:

| Geometry | ΔE / F RMSE / max ΔS | Signed F range | Net F/atom | FD ΔF / max ΔS | O(3) ΔE / F RMSE / max ΔS |
|---|---|---|---:|---|---|
| Nominal | 5.4575e−6 / 5.125e−6 / 1.4302e−6 | −8.8414e−7 to +1.0339e−6 | 6.7987e−8 | 5.34217e−6 / 1.43019e−6 | 5.10365e−7 / 1.46857e−6 / 6.53824e−8 |
| Contact | 5.4913e−6 / 3.0658e−5 / 1.4452e−6 | −7.2242e−7 to +1.0087e−5 | 6.4243e−7 | 2.35475e−4 / 1.4452e−6 | 6.31437e−7 / 5.54363e−6 / 7.50027e−8 |

These are not absolute-floor-only tests. [Native limits](../../tools/loup_f_md/check.cuh) use the larger of 3× the FP32 baseline discrepancy and the E/F/S floors 1e−5/1e−5/1e−7. For example, MT-42 STO contact had force tolerance 7.4779e−5, so its FD discrepancy 2.35475e−4 was below even the 5× tolerance term 3.73895e−4.

## Changing composition is not replication

The [composition gate](../../tools/loup_f_md/README.md) depends on whole-frame species fractions. At fixed composition the independent smoke check covered permutation with image shift; periodic doubling preserved gate weights exactly and repeated forces to 2.11e−15 eV/Å. This does **not** imply size consistency for subsystems of different composition.

For terminal MT-42, evaluate three frames in the same 32 Å periodic cube: A = Si(8,8,8), O(9.625,8,8), O(7.375,9.5,8); B = Ti(24,8,8), O(25.875,8,8), O(23.25,9.75,8); then A followed by B unchanged. Minimum-image cross-fragment x separations alone are ≥13.5 Å, beyond the 6 Å radial support plus 0.5 Å skin. No cross edges. Deployment gave E(A), E(B), E(A+B) = −16.808732743, −20.136666004, −37.423312008 eV. **E(A+B) − E(A) − E(B) = −0.477913260 eV** (native FP64 −0.477913721 eV). Force components changed by 0.2970388 eV/Å RMS, 0.6806223 maximum. Thus disconnected constituents can influence each other via the shared composition gate, not a long-range pair force. This synthetic static probe is separate from the six trajectories and is not an accuracy score.

## Reproduction and receipts

Native `da894189d2d45de6cbf7261fff67054e0c37bb0c`, `LOUPFV46 EMA`, `[S1] MIRAP-S=1`, `ZBL=3`, FP32 deployment. All physics ran on **leto**, RTX 4000 Ada, driver 595.99.02, sm89, exclusive (0% utilization, no compute PIDs, 20,010 MiB free before each guarded fit). MT-44 training relocated to leto before scoring; all three count for equal updates. No inference timings here.

Under `C=/mnt/homes/zwingel`, `bin=$C/loup-f3r-kernel/mirap46/src89/build/loup_f_md/sm_89`. Use `ck=$C/loup-f3r-mt-e24/runs/MT-{seed}/final.loupf` for each of 42, 43, 44; `xyz` is `$C/loup-f-experts/exp1/sto-40.xyz` or `$C/loup-f-tensor/sy1/panel/Si12O4.xyz`. Within the exclusive workstation guard, per start:

```bash
a=(--head matpes --ckpt "$ck" --xyz "$xyz" --frame 0 --skin 0.5)
"$bin/loup_f_md" "${a[@]}" --mode check
"$bin/loup_f_md" "${a[@]}" --mode check --contact 0.8
"$bin/loup_f_md" "${a[@]}" --mode nve --integrator verlet --dt-fs 1 --temp 300 --seed 42 --steps 10000 --every 1
```

Keep exit 2 gate failures. For MT-42 fragments use `--mode eval --frame i` on `panel.xyz` for i = 0,1,2 instead of the trajectory, plus `"$bin/oracle_panel" "$ck" matpes panel.xyz`. Receipt root `$C/loup-f3r-md/mt-e24/` holds the panel, every-step logs, statuses, guard evidence, per-start summaries and signed input map. Live and EMA parameter digests were checked against the scratch starts and terminal report, including gate blocks; frozen S12 matched epoch zero, final bytes matched epoch 24. SHA-256:

| Artifact | Digest |
|---|---|
| `$C/loup-f3r-mt-e24/results/mt_e24.json` | `98ad127eaf5490a487b411ec54611456c0de78321f14c9eba59ef510be0c8b23` |
| `loup_f_md` | `65e895785980126be2d8834ac97f67ec2894c536f419361d5f039d208b9b51fb` |
| `oracle_panel` | `fdd7057418c8d18c2afad30f8013755f9e2803c8010c8f92e32965ed4e026a12` |
| MT-42 | `99911b3367cee61f8212eee9c5243535913e51912a2e3f1a4767238acde959f9` |
| MT-43 | `8ffd17be85db2e997126ad3ac0efc9564b5702976f83c080955ec27935140806` |
| MT-44 | `6458b312da64b27e36063f439ad4084d3e5f44fbb956723b32c5dfeba5cba72e` |
| `manifest.json` | `41afed32baa9828db101f11213765867a58a37384be430469721fad451fb9ae1` |
| `physics.json` | `6dd7e5e668a192452f0f8a36a72ef04943a22e48ee960687d3201a045cbd9ba6` |
| `receipt.sha256` | `b6d5a701c5c7306d8e268f59a64be424f2879a123b4fc58b940d3dbc8798426a` |
