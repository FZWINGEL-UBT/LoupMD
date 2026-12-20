# MIRAP-M on mixed T24: terminal physics

**M did not pass the [preregistered all-start gate](MEDIUM_T24.md#joint-terminal-analyses).** Three starts passed through 200 fs, but only two passed 10 ps: STO-40 with fit seeds 42 and 43. Seed 44 crossed at 4,005 fs. All three Si12O4 starts failed by 3 fs. All 12 technical checks passed.

## Matched comparison

Absolute 10 ps peak, median / worst across fit seeds 42–44, in meV/atom. Only M was run; the C-recipe controls are archived terminal EMAs at the same 98,304 updates.

| Model | STO-40 | Si12O4 | Pass 200 fs | Pass 10 ps |
|---|---:|---:|---:|---:|
| [S (MT), primary](PHYSICS_MT_E24.md) | 0.018376553 / 0.018493336 | 0.77860477 / 1.3505213 | 3/6 | 3/6 |
| [B (BT), secondary](PHYSICS_ROTATE_E24.md) | 0.018117995 / 0.020863411 | 0.54997055 / 0.64033835 | 3/6 | 2/6 |
| M (MED) | 0.019761784 / 0.020067374 | 0.84892068 / 1.4695488 | 3/6 | 2/6 |

Relative to S, M increased every STO peak. It reduced two of three Si peaks, but both the median and the worst peak were higher on both cells. Compared with B, M increased all three Si peaks. This does not isolate a cause for the excursions or establish a label-accuracy ranking.

## Physical energy, every step

Signed PE + KE change from step zero in meV/atom. `Peak @ step` retains the sign at the largest absolute excursion. First is the first step outside ±0.02 and its signed value. Steps equal fs. The final two columns subtract the matched control's **absolute** 10 ps peak from M's, so positive means worse.

| Fit / cell | Through 200 fs | First: change | Through 10 ps | Final | M − S | M − B |
|---|---:|---:|---:|---:|---:|---:|
| 42 STO | +0.012590445 @ 13 | — | +0.019761784 @ 9601 | +0.0083877335 | +0.001268448 | +0.001643789 |
| 43 STO | +0.012361237 @ 69 | — | +0.017542669 @ 2597 | +0.0070258343 | +0.001843240 | −0.003320742 |
| 44 STO | +0.015130214 @ 181 | 4005: +0.020067374 | +0.020067374 @ 4005 | −0.00063992438 | +0.001690821 | +0.002711065 |
| 42 Si | −0.33280497 @ 191 | 2: −0.022622095 | −0.84892068 @ 8754 | −0.41172633 | −0.50160062 | +0.29895013 |
| 43 Si | −0.13243432 @ 176 | 3: −0.027001135 | +0.75199771 @ 7485 | +0.36426158 | −0.02660706 | +0.11165936 |
| 44 Si | −0.18331495 @ 171 | 2: −0.024132083 | −1.4695488 @ 7121 | −0.95159104 | +0.79237444 | +0.98416446 |

The 200 fs prefixes came from the full traces. All 60,006 consecutive endpoints reconciled to printed PE and KE within 6.88e−8 meV/atom. The independent reductions agreed with all peak and final summaries and exit codes, including four physical failures (exit 2). **Every 250th step alone would give a false pass for STO-44**: peak 0.014702751 instead of 0.020067374. Si reached 1,425–2,010 K by 200 fs, with maxima of 3,323–3,771 K. No reruns, alternate timestep or damping.

## Numerical controls

6/6 nominal and 6/6 separate 0.8 Å contacts passed; no quarantines. Native FP64 parity, FP64 central energy differences against the deployed strongest force component and six strains, rotation and reflection used the original scale-dependent limits. Maxima across starts except signed force ranges; E in eV/atom, F in eV/Å, tensile stress in eV/Å³.

| Geometry | ΔE / F RMSE / max ΔS | Signed F range | Net F/atom | FD ΔF / max ΔS6 | O(3) ΔE / F RMSE / max ΔS |
|---|---|---|---:|---|---|
| Nominal | 3.295e−6 / 2.2549e−6 / 3.6995e−7 | −1.2288e−7 to +4.9747e−7 | 4.7032e−8 | 5.34861e−6 / 3.69952e−7 | 2.95229e−7 / 1.17314e−6 / 3.02913e−8 |
| Contact | 3.5845e−6 / 5.5561e−5 / 5.3567e−7 | −1.7265e−6 to +1.8999e−5 | 6.3889e−7 | 2.04702e−4 / 5.35642e−7 | 5.21541e−7 / 6.68155e−6 / 6.43933e−8 |

The [independent oracle and fixed-composition duplication](MIRAP_M_CHECKS.md) were separate smoke checks. These trajectories keep species fractions fixed; they do not establish additivity when the shared composition gate changes.

## Reproduction and signatures

Under `C=/mnt/homes/zwingel`, use the [MT24 static and NVE commands](PHYSICS_MT_E24.md#reproduction-and-receipts) without fragments, with `bin=$C/loup-f3r-kernel/mirap47/src89/build/loup_f_md/sm_89` and `ck=$C/loup-f3r-medium-e24/runs/MED-{seed}/final.loupf` per fit. Geometry-only MatPES frame 0, FP32 graph, skin 0.5 Å, fixed periodic cell, undamped 1 fs Verlet, initial 300 K seed 42, `--steps 10000 --every 1`. Exclusive guarded leeloo, RTX 4000 Ada 595.99.02. Three observations 10 s apart and an in-guard check: no compute PIDs, 0% utilization, 20,010 MiB free. Guard exit 0. No timing claims.

Native `3d548451a94f33ac45ee67874d8cc16ebf0770e9`; `LOUPFV47 EMA`, `MIRAP-M=1`, `ZBL=3`, 6/5 Å. Each M-specific scratch parameter digest matched the signed native start; head metadata and E0 matched the paired anchor. Frozen S12 and all 30 live and EMA parameter-group digests were checked, with movement in every group. The final files matched epoch 24 byte for byte.

Retained `$C/loup-f3r-md/medium-e24/`: every-step logs, statuses, paired differences and technical checks. Verify `sha256sum --check receipt.sha256` there. SHA-256:

```text
58cfd7db8c53d0231af57fe65594dc88131723eb257fe150f1184640a02bc32f  loup-f3r-medium-e24/results/medium_e24.json
7b51d251cdcaf75d0f3e48b387ac2c79d0ec2fa17ae7e64e0a1f121345cbc3d8  loup_f_md
e4efcb77631d1bee37587cf1c608f797f2620da29eac43b0b6374d2d3880d890  MED-42
039c3a0e0e3be7a15e34e53fc643b5ddc610506ea232959301dc40806ada8eb6  MED-43
b210c156dfe8dd84ff6a4045cb06c8683c6625e0dbb1169536c5fc6022913ac4  MED-44
d783aef3e28326a5b0d9eb5ac4c7adcbc31cfae0b1ef8e0f3080c7f50cc59925  manifest.json
add325dcb1baea2a91a926eb945fe5665ebc53ca0a5440fb715cc46988ecb713  physics.json
54f5263faac93cea7778672a866645eaf2af178be430af2d7b1f279eed03709a  receipt.sha256
```
