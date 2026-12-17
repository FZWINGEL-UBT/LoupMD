# Fresh V35 versus scalar joint V41: small-cell conservation

**HOLD.** All twelve starts stayed below 0.020 meV/atom through 200 fs. At 10 ps, **3/6 V41 starts passed versus 0/6 fresh V35 controls**. No fit passed both cells. V41 lowered the absolute peak in five pairs; on Si12O4 seed 44 it increased it. One velocity seed on two unrelaxed geometries is not production qualification.

These are the [standalone scalar fits](JOINT_SCREEN.md#standalone-v41-scalar-joint), not the [directional V40 experiment](PHYSICS_JOINT.md). Each pair shares a training seed, 2,048 TRAIN structures, 288 development frames and 512 updates. The V35 checkpoints were freshly fitted and differ between experiments. Cross-experiment differences do not isolate architecture effects.

## Every-step physical energy

Signed PE+KE change at **maximum absolute excursion** (meV/atom @ step). The short column is the actual 0–200 fs prefix of each undamped 10 ps trajectory. First over is the first step exceeding 0.020 in absolute value; a dash denotes a pass. No failed start was dropped.

| Fit | Cell | Through 200 fs | Through 10 ps | First over |
|---|---|---:|---:|---:|
| B0-42 | STO-40 | −0.009970 @93 | −0.093487152 @8349 | 1184 |
| S-42 | STO-40 | −0.004725 @182 | −0.032908294 @4544 | 2464 |
| B0-42 | Si12O4 | −0.015196 @93 | −0.034335466 @4590 | 4351 |
| S-42 | Si12O4 | −0.005053 @200 | −0.017313330 @792 | — |
| B0-43 | STO-40 | +0.004250 @24 | −0.242368610 @1437 | 206 |
| S-43 | STO-40 | −0.004207 @159 | −0.011336360 @1864 | — |
| B0-43 | Si12O4 | +0.015499 @152 | −0.217213850 @8313 | 297 |
| S-43 | Si12O4 | −0.008280 @130 | −0.128173050 @688 | 627 |
| B0-44 | STO-40 | +0.002478 @42 | −0.034620290 @1149 | 1139 |
| S-44 | STO-40 | −0.002092 @12 | −0.006093164 @9070 | — |
| B0-44 | Si12O4 | −0.008745 @85 | −0.078018583 @8391 | 1384 |
| S-44 | Si12O4 | −0.004823 @135 | +0.093008026 @7210 | 421 |

B0-43 STO crossed only six steps beyond the short screen. Sampling every 250 steps would miss B0-42 Si12O4, S-42 STO and S-44 Si12O4. Final values alone would miss eight of nine failures, including all three V41 failures. S-43 Si12O4 reached 1,489 K and finished at 815 K from a 300 K start. Even the passing S-42 Si12O4 run ended at 148 Å² mean squared displacement. An excursion pass does not imply structural stability.

## Numerical checks and reproduction

**24/24 passed**, including all twelve 0.8 Å contacts. Across both arms, maximum absolute errors vs Gate 1 FP64 were 4.0064e−8 eV/atom energy, 1.2504e−7 eV/Å force RMS, 1.281e−8 eV/Å³ stress, 7.567e−9 eV/Å net force per atom and 2.6254e−8 eV/Å signed bias. Maximum discrepancies against FP64 energy differences: 4.24771e−7 eV/Å at the largest reference force component and 1.2747e−8 eV/Å³ across six stresses. Both O(3) transforms passed.

Guarded leeloo RTX 4000 Ada, driver 595.99.02, CUDA 13.2.86 `sm_89`. Use the [paired build and check procedure](PHYSICS_JOINT.md#reproduction) at `e51e5515e04e8196b3a4dcd3597c512d5b0f1487` for **both** arms. Executable SHA-256 `cafe8283e4608b2daabfd537b6c3a0439b4549b71903c1be50b2272c86710f9d`. Verify `loup-f3r-v41/runs/{B0,S}-{42,43,44}/final.loupf` against `fit.json` and `epoch-4.loupf`. EMA SHA-256 prefixes in seed order: B0 `9a1b9eb0f68a`, `7a06f6e1cdce`, `911718d7b8a0`; S `87363823992d`, `03cb5442d610`, `69981d2e1749`. Verified `LOUPFV35` / `LOUPFV41`, scalar joint 0 / 1 and bond joint 0 in both.

After the nominal and contact checks, run on the **original** frame under the guard, once per fit and geometry:

```bash
build/loup_f_md/sm_89/loup_f_md --ckpt "$ckpt" --head matpes --xyz "$xyz" --frame 0 \
  --mode nve --integrator verlet --dt-fs 1 --temp 300 --seed 42 --skin 0.5 --steps 10000 --every 1
```

All 120,012 `dE_meV_at` records retained, graph on. Each maximum agrees with the native summary and gate exit (0 pass, 2 fail). Use physical changes, not differences of rounded PE and KE columns. Logs and hashes: `/mnt/homes/zwingel/loup-f3r-md/scalar-e51e5515e0/`, `receipt.sha256` SHA-256 `15e1b6cdaad93fa5764d6bc9d6bd611d0ea38d1c1e23a58dddf919957b64b329`.
