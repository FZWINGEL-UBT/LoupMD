# Parent rotation E24: matched terminal physics

**No production promotion.** All four arms pass 3/6 starts at 200 fs. At 10 ps V42 with base draws (RF) passes 1/6 and with rotation (RT) 1/6; V44 with base draws (BF) passes 0/6 and with rotation (BT) 2/6. All 48 numerical controls pass. No starts are quarantined or removed.

**BT versus RT, the primary comparison:** the median and worst absolute 10 ps peaks decrease on both cells. BT improves four of six paired peaks (both cells for seeds 43 and 44), adding one STO-40 pass. Both peaks worsen at seed 42. Every Si12O4 start fails by 3 fs, and BT has larger Si12O4 peaks than RT for all three seeds through 200 fs. This is directional improvement on the predeclared full-window metric, not a uniform gain or a resolution of the Si12O4 failure. The [scaling gate](README.md#scaling-gate-stricter-than-the-screen) additionally requires independent accuracy, low-force consistency and energy/stress evidence; physics alone cannot authorize scale.

| Arm | STO-40 median / worst | Si12O4 median / worst | 10 ps passing starts |
|---|---:|---:|---|
| RF | 0.023965493 / 0.024462961 | 0.61018629 / 0.66051374 | STO-40 seed 42 |
| RT | 0.021020992 / 0.022103712 | 0.65532968 / 0.90027829 | STO-40 seed 42 |
| BF | 0.023734791 / 0.024283059 | 0.51067513 / 0.69806626 | None |
| BT | 0.018117995 / 0.020863411 | 0.54997055 / 0.64033835 | STO-40 seeds 42, 44 |

## Every-step physical energy

Each value above summarizes absolute peaks over the three fit seeds. Below, signed change from initial physical PE + KE at the largest absolute excursion, in meV/atom @ step (fs). First = first absolute excursion >0.02. Median = median absolute change over the 10,001 endpoints **within** that trajectory. No median, slope or final value substitutes for the full peak. All 24 trajectories have consecutive endpoints, and each peak, final change, gate and exit status agrees with the independent reduction. Printed PE + KE reconstruct native dE within 4.38e-8 meV/atom. The 200 fs prefix comes from the same 10 ps trace.

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Median | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---:|---|
| BF-42 / STO-40 | 0.01220515 @ 11 | 2091 | 0.023734791 @ 7226 | 0.0045321 | 0.0097904744 | 357.0 | FAIL |
| BF-43 / STO-40 | 0.012634762 @ 11 | 9690 | 0.024283059 @ 9704 | 0.0037994 | -0.0026542841 | 355.5 | FAIL |
| BF-44 / STO-40 | 0.012623763 @ 10 | 3982 | 0.023719297 @ 4702 | 0.0041637 | -0.0077292988 | 367.3 | FAIL |
| BT-42 / STO-40 | 0.01314578 @ 12 | — | 0.018117995 @ 5076 | 0.0051345 | 0.010684716 | 353.3 | PASS |
| BT-43 / STO-40 | 0.012200198 @ 10 | 1340 | 0.020863411 @ 8896 | 0.0041849 | 0.00058243759 | 375.8 | FAIL |
| BT-44 / STO-40 | 0.01196625 @ 11 | — | 0.017356309 @ 6670 | 0.0038928 | 0.0064228502 | 363.9 | PASS |
| RF-42 / STO-40 | 0.015127205 @ 181 | — | 0.019614661 @ 9683 | 0.0041193 | 0.0095822421 | 366.9 | PASS |
| RF-43 / STO-40 | 0.012586835 @ 12 | 1053 | 0.024462961 @ 1055 | 0.0046445 | -0.00094325744 | 365.7 | FAIL |
| RF-44 / STO-40 | 0.012879514 @ 11 | 4881 | -0.023965493 @ 4928 | 0.0042297 | 0.0033728852 | 361.7 | FAIL |
| RT-42 / STO-40 | 0.013692253 @ 11 | — | 0.016904854 @ 7995 | 0.0056493 | 0.00818443 | 375.3 | PASS |
| RT-43 / STO-40 | 0.013744375 @ 105 | 1285 | 0.022103712 @ 1286 | 0.0043258 | 0.0015933461 | 354.8 | FAIL |
| RT-44 / STO-40 | 0.012879245 @ 11 | 1579 | 0.021020992 @ 2484 | 0.0041482 | 0.0031793077 | 368.2 | FAIL |
| BF-42 / Si12O4 | -0.086876628 @ 89 | 2 | -0.45759151 @ 7610 | 0.0642045 | -0.22894117 | 3450.4 | FAIL |
| BF-43 / Si12O4 | -0.10517649 @ 123 | 3 | -0.69806626 @ 2820 | 0.1078165 | -0.49240209 | 3126.0 | FAIL |
| BF-44 / Si12O4 | -0.099901202 @ 96 | 2 | -0.51067513 @ 1954 | 0.0608050 | -0.051045676 | 3230.3 | FAIL |
| BT-42 / Si12O4 | -0.2383778 @ 198 | 3 | -0.54997055 @ 8097 | 0.0782717 | -0.058169163 | 3511.5 | FAIL |
| BT-43 / Si12O4 | -0.098433273 @ 124 | 2 | -0.64033835 @ 8055 | 0.0791719 | -0.17283269 | 3575.8 | FAIL |
| BT-44 / Si12O4 | -0.1157036 @ 194 | 3 | -0.48538434 @ 7825 | 0.0872706 | 0.017663101 | 2965.9 | FAIL |
| RF-42 / Si12O4 | -0.090725118 @ 98 | 3 | -0.49153963 @ 7993 | 0.0889633 | -0.0037153064 | 2819.4 | FAIL |
| RF-43 / Si12O4 | -0.10658528 @ 199 | 2 | -0.61018629 @ 7605 | 0.0981438 | -0.17596245 | 3078.6 | FAIL |
| RF-44 / Si12O4 | -0.10603016 @ 95 | 2 | -0.66051374 @ 7589 | 0.1005284 | -0.10569985 | 3868.8 | FAIL |
| RT-42 / Si12O4 | -0.11151522 @ 98 | 2 | -0.54476081 @ 5808 | 0.0525504 | -0.026493038 | 3156.2 | FAIL |
| RT-43 / Si12O4 | -0.11310404 @ 193 | 3 | -0.65532968 @ 2042 | 0.0529073 | -0.052948917 | 3116.1 | FAIL |
| RT-44 / Si12O4 | -0.097969175 @ 97 | 2 | -0.90027829 @ 9909 | 0.1161838 | -0.069248457 | 3142.0 | FAIL |

Every 250th frame would miss **all eight STO-40 failures**. On Si12O4 every first crossing is negative and occurs while the nearest separation is still above 1.66 Å, before the later heating to 1333–1951 K by 200 fs. In particular BT-42 crosses at 3 fs (−0.024996249 meV/atom, 363.6 K, 1.66303 Å) and reaches −0.2383778 by 198 fs. The first crossings are not events at the separate 0.8 Å stress-test distance. The logs do not isolate integration versus force/readout error. No FP64 path attribution, damping, retests or alternate timestep.

## Numerical controls and activation

**24/24 nominal and 24/24 separate 0.8 Å perturbations passed.** Native scale-dependent FP64 parity limits, the largest-force-component and six-strain comparisons with FP64 energy derivatives, and rotation/reflection checks were unchanged. Absolute maxima across all starts in eV/atom, eV/Å and eV/Å³:

| Geometry | FP64 ΔE / force RMSE / max ΔS | Net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 3.4364e-7 / 9.8246e-7 / 6.7533e-8 | 7.5642e-8 | 2.07476e-6 / 6.75848e-8 | 1.36322e-7 / 1.40552e-6 / 4.64289e-8 |
| Contact | 6.4953e-7 / 8.7342e-6 / 1.7132e-7 | 5.6388e-7 | 6.72227e-5 / 1.7142e-7 | 3.76138e-7 / 1.35878e-5 / 1.32237e-7 |

All 12 final EMAs matched their signed epoch 24 bytes (98,304 updates, 25,165,824 presentations). F and T used identical epoch-zero files within each architecture and seed. Both live and EMA prefixes of 722,731 doubles matched the corresponding G initialization. B added active role blocks and a 128 × 80 mixer, initially zero; the largest absolute terminal EMA mixer entries ranged from 2.7294 to 3.6643 across the six B fits. Native banners confirmed ACE active only on B, site joint on throughout and other joint/transport switches off. No other study or intermediate checkpoint contributes.

## Reproduction and retained hashes

Guarded idle leeloo, RTX 4000 Ada 595.99.02. [Offline auditor](../../tools/loup_f3r_screen/rotate_physics.py) verifies the signed trainer report, initial/terminal bytes and native logs. Under `/mnt/homes/zwingel`, use `root=loup-f3r-rotate-e24`, a fresh output directory and `md=/mnt/homes/zwingel/loup-f3r-kernel/backbone44/src89/build/loup_f_md/sm_89/loup_f_md`. Set `pin=fee3e1710f0a0b93d675ed01684cba9a33a3aaca` and use the SHA-256s below. Run the CPU preflight first:

```bash
python3 -B rotate_physics.py prepare "$root" "$out" --epochs 24 --pin "$pin" \
  --report-sha "$report_sha" --md "$md" --md-sha "$md_sha"
```

Use the [fixed commands and fixture paths](PHYSICS_PREP14_E24.md#reproduction-and-retained-hashes) with absolute `$root/runs/<fit>/final.loupf` paths under the workstation guard after fresh idle and free-memory preflight. Use frame 0, MatPES geometry only, graph on, 0.5 Å skin, 300 K initial velocities (seed 42), undamped 1 fs Verlet, 10,000 steps, every step. Write each output to `$out/<fit>/{sto,si}/{check,contact,nve}.log` and append `<mode> <exit-code>` to the adjacent `status` in that order. Quarantine numerical failures; never run motion on failed nominal geometry. A physical exit 2 is a measured failure. Run `python3 -B rotate_physics.py collect "$out"` to verify all endpoints. Retained raw archive: `/mnt/homes/zwingel/loup-f3r-md/rotate-e24/`, verify with `sha256sum --check receipt.sha256`.

```text
53d1e765883b5f8444412c2171041c36f47077652c62aab25dc36e26d55c2946  receipt.sha256
48a404fc501a22336bec31a2a1c0b99760b9c7de687cac26d3374916a27d105f  physics.json
38e0495d1d063122627a6142c3dc476f9e6ab9850537248ae4ce479e81b2e9d5  manifest.json
02a1b04972cdffcd209fea6d06418ed5a5f9a63f4d1bd5acccc3150d404900b5  results/rotate_e24.json
a37849066b0ab0f4c46b726bc913353396b675cd5c4074e20210614b738b2a4a  loup_f_md
c791fb645c4000deffb6165c6d4af31cc9217ba662ae73b9f5ee9c71d5a722c2  RF-42
5c87bcecb86412d8239fea4f22036ee4a93d29e26b2ff023aa2cba70ed647efc  RF-43
9f44652a7dff0192fac7ea07d10a8ae292fc1bd1166091dece0f3c3e509e599f  RF-44
fe9766e4bb6cb91b43cc8744011d6e04bf6b786ecfdda4f022b2be0625be7974  RT-42
5ae3f28d3e9bbb9d00946c573bb7caf3a84f4769395138b7cceb5aee997be122  RT-43
6647cd0b5b11c834eb1b066c394b58b1f4dc8c61cf43b0a49ad18c07ccd97d25  RT-44
ddfb30d181fb9cac7f6184a7b19f4c3708df5af64908c848105908f267e77778  BF-42
475562920e5fb178a4bcbb1777111ba4d4875fa708333ca7ee6b02fcd1223caf  BF-43
c1db581ad9d90e9a9731dc7ec21c915d1beeea31b89412c9d6a33244ac7b4898  BF-44
e64ee85990bb2a7e5a40ec8186f86df87d27d49dc78e677142799514dad1d15d  BT-42
90b1529e69c8d96767b3962aee48fb72090c2c28da80d8493c7b275298eb2543  BT-43
113c1ec4660f286c48a1a184d808fa062f14997d11e808b97e50cb7b55357e1e  BT-44
```
