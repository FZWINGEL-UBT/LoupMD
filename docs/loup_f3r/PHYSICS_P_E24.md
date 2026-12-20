# T24 P transfer: terminal physics

**Neither architecture passed the physical gate.** With [recipe P](S29_BRIDGE.md#recipe-cli-map), BT passed one of six starts at 10 ps, MT two of six. Each lost one pass relative to its own archived C control. All six Si12O4 starts crossed at 2–3 fs and had larger 10 ps peaks than their matched controls. Every BT STO-40 peak also increased. MT improved on STO-40 at seeds 43 and 44 but newly failed at 42.

## Matched outcomes

Absolute 10 ps peak in meV/atom, median / worst across fit seeds 42–44. C is archived, not refitted or rerun. No comparisons at different training horizons, timings or model selection.

| Arm | STO-40 | Si12O4 | Pass 200 fs | Pass 10 ps |
|---|---:|---:|---:|---:|
| [BT C](PHYSICS_ROTATE_E24.md) | 0.018117995 / 0.020863411 | 0.54997055 / 0.64033835 | 3/6 | 2/6 |
| BT P | 0.02191745 / 0.02216203 | 0.83864075 / 1.5128621 | 3/6 | 1/6 |
| [MT C](PHYSICS_MT_E24.md) | 0.018376553 / 0.018493336 | 0.77860477 / 1.3505213 | 3/6 | 3/6 |
| MT P | 0.017945549 / 0.020306866 | 1.4700236 / 1.5483091 | 3/6 | 2/6 |

Each entry below is a P trajectory. Signed excursions are physical PE + KE changes from step zero in meV/atom. Peaks retain the sign at the largest absolute excursion, with step (fs). First is the first step outside ±0.02 and its signed value. Δpeak compares absolute 10 ps peaks P minus C at the same architecture, cell and fit seed; positive is worse. The 200 fs prefix is from the full trajectory.

| Fit/cell | Through 200 fs | First: change | Through 10 ps | Δpeak | Final | Max K |
|---|---:|---:|---:|---:|---:|---:|
| BT-42/sto | +0.013329945 @ 169 | — | +0.019590841 @ 9439 | +0.00147285 | +0.0046384082 | 382.0 |
| BT-43/sto | +0.015715695 @ 181 | 7091: +0.0203828 | +0.02216203 @ 7092 | +0.00129862 | −0.0069617812 | 358.1 |
| BT-44/sto | +0.012984199 @ 174 | 3317: +0.020757922 | +0.02191745 @ 9637 | +0.00456114 | +0.0083295432 | 378.0 |
| MT-42/sto | +0.013036248 @ 12 | 9132: +0.020306866 | +0.020306866 @ 9132 | +0.00181353 | +0.0050003612 | 351.5 |
| MT-43/sto | +0.012402372 @ 12 | — | +0.014896465 @ 677 | −0.00080296 | +0.0020951818 | 361.5 |
| MT-44/sto | +0.014887305 @ 183 | — | +0.017945549 @ 9295 | −0.000431 | +0.0090542144 | 379.1 |
| BT-42/si | −0.091764777 @ 200 | 2: −0.020053064 | −0.83864075 @ 2274 | +0.2886702 | −0.088370759 | 3462.6 |
| BT-43/si | −0.12782694 @ 195 | 3: −0.028162115 | −0.81350004 @ 4467 | +0.17316169 | −0.17531502 | 3203.2 |
| BT-44/si | −0.16900957 @ 191 | 2: −0.021742854 | −1.5128621 @ 7071 | +1.02747776 | +0.14271696 | 4025.2 |
| MT-42/si | −0.15725995 @ 156 | 2: −0.022567035 | +1.4700236 @ 7517 | +0.1195023 | +1.0644609 | 3826.8 |
| MT-43/si | −0.13616375 @ 191 | 2: −0.020032315 | −1.5483091 @ 5648 | +0.76970433 | −0.14946722 | 3486.1 |
| MT-44/si | −0.15725302 @ 103 | 2: −0.022905018 | −0.7264731 @ 4892 | +0.04929874 | −0.11143982 | 3481.5 |

The 12 traces contain 120,012 consecutive finite endpoints. Printed PE and KE reconstructed native changes within 8.13e−8 meV/atom. Peak, final change, gate and exit code agreed in every case. **Sampling every 250 fs would miss all three STO failures**: sparse peaks BT-43 0.016340821, BT-44 0.015543111, MT-42 0.019539592. Even on Si the prefix need not predict the response to changing recipe: BT-42 improved by 0.146613023 at 200 fs but worsened by 0.2886702 at 10 ps. These observations do not separate integration error from force or energy precision.

## Numerical controls

**12/12 nominal and 12/12 separate 0.8 Å checks passed; no quarantines.** Original scale-dependent limits, deployed outputs against native FP64, central FP64 energy differences for the strongest force component and six strains, rotation and reflection. Maxima across starts except signed force ranges; E in eV/atom, F in eV/Å, tensile stress in eV/Å³.

| Geometry | ΔE / F RMSE / max ΔS | Signed F range | Net F/atom | FD ΔF / max ΔS6 | O(3) ΔE / F RMSE / max ΔS |
|---|---|---|---:|---|---|
| BT nominal | 2.353e−7 / 7.9558e−7 / 5.0974e−8 | −8.5607e−8 to +1.7382e−7 | 5.2314e−8 | 1.4876e−6 / 5.11068e−8 | 1.13621e−7 / 1.21027e−6 / 4.17231e−8 |
| BT contact | 3.7707e−7 / 3.227e−6 / 7.9809e−8 | −1.2758e−7 to +1.0766e−6 | 1.4706e−7 | 1.42994e−5 / 7.98163e−8 | 2.14297e−7 / 5.95712e−6 / 5.65549e−8 |
| MT nominal | 1.7603e−6 / 2.9464e−6 / 7.4134e−7 | −7.3589e−8 to +6.1361e−7 | 3.4459e−8 | 2.75879e−6 / 7.41339e−7 | 3.72995e−7 / 1.35369e−6 / 4.78706e−8 |
| MT contact | 1.9445e−6 / 1.5811e−5 / 6.6199e−7 | −1.4948e−6 to +2.3835e−6 | 3.0082e−7 | 1.07178e−4 / 6.6198e−7 | 2.64496e−7 / 3.87204e−6 / 9.08716e−8 |

## Reproduction and signatures

Trainer `1c10e9fae67cb036cbacb5829ed4df9b593eeb38` trained P from each corresponding archived epoch zero without recalibration. The six starts matched byte for byte, headers and initialization hashes matched, live and EMA groups changed, and terminal bytes matched epoch 24 (98,304 updates, 25,165,824 presentations per fit). Only the signed fresh MT-44 replacement was used, not the interrupted attempt. Its canonical path resolved to the sibling `loup-f3r-p-e24-new44/runs/MT-44`.

Use the [fixed trajectory and static commands](PHYSICS_MT_E24.md#reproduction-and-receipts) without fragments. Under `/mnt/homes/zwingel,` use `loup-f3r-p-e24/runs/{BT,MT}-{42,43,44}/final.loupf` and **the historical MD binary for each arm**, not the P trainer:

| Arm | Native source | Binary under `loup-f3r-kernel/` | Active path |
|---|---|---|---|
| BT | fee3e1710f0a0b93d675ed01684cba9a33a3aaca | backbone44/src89/build/loup_f_md/sm_89/loup_f_md | V44 site joint + ACE |
| MT | da894189d2d45de6cbf7261fff67054e0c37bb0c | mirap46/src89/build/loup_f_md/sm_89/loup_f_md | V46 MIRAP-S |

Guarded exclusive leto, RTX 4000 Ada 595.99.02, 0% utilization, no compute PIDs, 20,010 MiB free before each fit. MatPES frame 0, geometry only, FP32 deployment, graph on, 0.5 Å skin, 300 K initial velocities (seed 42), undamped 1 fs Verlet, 10,000 steps, every step. No retests. Raw logs, exit codes, controls and paired reductions: `loup-f3r-md/p-e24/`. Verify there with `sha256sum --check receipt.sha256`. SHA-256:

```text
87d446aae4c044809bce87302e9dc0edd77be6268557f2e5572e221bdf475fdd  loup-f3r-p-e24/results/p_e24.json
31183e03afcdeaffca2402f93b8c7dfb5d2a624db8d1c59e7e996d83ced2ec59  amendment.json
be779489aef8dbd795ffbed444b1cce3e36931cc6afdd06fe4bd8b90065504d5  disposition.json
a37849066b0ab0f4c46b726bc913353396b675cd5c4074e20210614b738b2a4a  BT loup_f_md
65e895785980126be2d8834ac97f67ec2894c536f419361d5f039d208b9b51fb  MT loup_f_md
9d2465d25be2319b0776580a09baee36dcced5ba569a4ec341da8a3b797c7586  BT-42
afd81fbfb6b5fdc1f286f987521a906bebbcf15b3b57c3cecc1288dc7c1be335  MT-42
49ae964d968a72528fd7f2bdcb7c50c76bbb0becdbc65f3432842058429c2da0  BT-43
5c53b56880da256ecb6e874c204ca14930b4a2fd00be55535c7481cc71ad327e  MT-43
ef4160d59513eabebc694d7c94bf0f9f2911651f3c8b2a6961124617d477b88d  BT-44
d5880d6b3a88e887055a5bb0d77657dc9c52c81de533d598741f3b6185f86e57  MT-44
ceda3541a059af7734c5eaa713517c58f52f14c54c9d92d8fba653e4a5c6cb87  manifest.json
4074810f2be6d2d490e19e5c398281b933106a20d468d5fa6aa096c9e54192a5  physics.json
4c4fcc7882d746d653d642ef7ac389744392993c5f5b9a830583340353efda30  receipt.sha256
```
