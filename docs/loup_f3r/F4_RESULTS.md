# Cavity v3 (V49 revision 1): fixed-budget OMat24 results

**24/24 fits verified and independently scored. Cavity missed the objective.** At 4,096 updates, the prespecified model G had **343.60 meV/Å** force-component RMSE on the 2,048-frame internal holdout versus **262.16** for the native FACTO-S reconstruction. G minus FACTO C was **+81.44 [72.52, 89.11] meV/Å**. All three seeds were worse. None of A–H reached the strict target below 245. There is no promotion, deployment or speed claim.

## What the evidence establishes

- **Implementation:** The native conservative [Cavity architecture](F4_CONTRACT.md) uses factorized angular moments rather than explicit triplet lists. G uses direct chemical contrast, dispersion and transverse transport. A–H are the fixed architecture controls; F4F is not FACTO. The spline correction in `76006ed` invalidated the earlier V49 weights. The corrected revision passed the [trained numerical checks](F4_CHECKS.md) on sm86 and sm89, the [mechanical probes](F4_SCREEN.md) and six G/H sanitizer checks. Those checks do not measure accuracy.
- **Fixed work:** Each C-recipe fit used 16,384 OMat24 TRAIN frames, 32 passes, batch 128, 4,096 native blocked-SOAP updates and the final EMA. That is 524,288 frame presentations, 7,254,080 atom presentations and 244,498,880 directed 6 Å edges per fit (no S2 or tail edges). The verifier matched the draw order and work against the original FACTO-S reconstruction on the same GPU UUID and driver. The TRAIN-only anchors supply vocabulary, head and E0, not learned weights or optimizer history. The [input and recipe contract](F4_SCREEN.md) fixes the differences allowed between architectures.
- **Deployment remains blocked.** In the separate [matched OMat physical diagnostics](F4_MD.md), G and FACTO C each passed 12/12 static nominal/contact controls. Each passed **0/6** nominal starts at the 0.02 meV/atom peak excursion limit, both at 200 fs and at 10 ps with a 1 fs step. These results do not isolate force error from integration error or justify a timing run.

## Terminal accuracy on the fixed panels

The [independent paired analysis](F4_SCORE.md) pooled component errors, not seed RMSEs or predictions. The 95% intervals use 2,000 paired reduced-formula resamples, conditional on the three fits. The primary RMSE difference ranged from +80.55 to +84.21 meV/Å when omitting one formula at a time. The corresponding pooled MAE difference was +58.57 [56.11, 60.99] meV/Å. Neither an early checkpoint nor another arm replaced the primary. No external validation or locked labels were used.

| Seed | G holdout RMSE | FACTO C holdout RMSE | G − FACTO C (meV/Å) |
|---|---:|---:|---:|
| 42 | 343.52 | 261.45 | +82.07 |
| 43 | 340.13 | 263.65 | +76.48 |
| 44 | 347.12 | 261.37 | +85.75 |

Forces are component **RMSE / MAE** in meV/Å. E/S are energy RMSE in meV/atom and tensile stress RMSE in meV/Å³. FIT is all 16,384 training frames. The last three rows are historical C-recipe controls; only FACTO C is the primary comparator.

| Arm | Holdout force | FIT force | Holdout E / S | FIT E / S |
|---|---:|---:|---:|---:|
| F4A | 372.99 / 231.49 | 343.05 / 222.54 | 154.81 / 37.67 | 176.45 / 33.16 |
| F4B | 346.57 / 214.86 | 298.26 / 198.70 | 127.68 / 36.86 | 152.42 / 32.66 |
| F4C | 349.73 / 216.63 | 303.47 / 201.69 | 135.76 / 37.12 | 158.78 / 33.01 |
| F4D | 358.79 / 221.10 | 307.84 / 205.06 | 140.79 / 37.33 | 160.79 / 33.15 |
| F4E | 348.29 / 215.35 | 297.45 / 198.31 | 126.83 / 36.94 | 150.56 / 32.65 |
| F4F | 350.70 / 218.07 | 303.66 / 202.45 | 137.69 / 37.29 | 160.95 / 33.09 |
| F4G | 343.60 / 213.71 | 296.43 / 197.74 | 123.10 / 36.72 | 149.08 / 32.67 |
| F4H | 355.39 / 219.57 | 305.02 / 202.78 | 136.49 / 37.13 | 159.04 / 32.95 |
| FACTO C | 262.16 / 155.14 | 121.27 / 88.73 | 60.66 / 35.43 | 65.44 / 29.36 |
| V44 | 371.42 / 222.71 | 161.49 / 119.27 | 107.36 / 36.17 | 116.14 / 30.35 |
| MIRAP-M | 299.56 / 179.15 | 160.60 / 114.90 | 80.19 / 35.17 | 81.01 / 30.35 |

The deficit is already visible on FIT, so it cannot be explained solely by a change in generalization. This fixed budget does not distinguish an optimization limit from a capacity limit. Within Cavity, adding contrast and scalar communication to local moments reduced holdout RMSE (B−A: −26.42 [−30.75, −22.00]). Transverse transport alone did not show a resolved gain (E−B: +1.72 [−0.79, +4.41]). Dispersion helped in two seeds (G−E: −4.69 [−8.98, −1.26]); H−G was +11.79. These are exploratory architecture comparisons, not a basis for selecting another arm. The [sanitized score](f4_score.json) includes all contrasts, the fixed 256-frame FIT prefix, per-seed estimates and intervals.

## Cost at the same update count

Signed native training seconds exclude the separate evaluations. Process wall seconds include loading, validation and checkpoint writes, not subsequent prediction export. RSS is peak **host** memory in KiB. These are historical, non-interleaved training runs, not MD rates, equal-time quality comparisons or a speed ranking. The control is the original FACTO **C** fit, not a rerun, P, or the excluded historical attempt.

Each column lists **train seconds / process wall seconds / peak RSS (KiB)** for one seed and its exact matched device. Driver 595.99.02. The private approval binds the UUIDs. Costs come from CPU replay of the authenticated groups and the `resources` entries of the [signed FACTO reference](F4_SCREEN.md), not the external monitoring process.

| Arm | 42 · trillian, RTX A4000 | 43 · leto, RTX 4000 Ada | 44 · leeloo, RTX 4000 Ada |
|---|---:|---:|---:|
| F4A | 8.313178 / 11.11 / 801672 | 6.426684 / 8.73 / 800184 | 6.290423 / 8.69 / 802188 |
| F4B | 15.785898 / 20.23 / 803060 | 12.163128 / 15.75 / 803092 | 11.974880 / 15.66 / 802096 |
| F4C | 15.373350 / 19.58 / 817592 | 12.139014 / 15.50 / 801900 | 11.980387 / 15.33 / 816392 |
| F4D | 15.464942 / 19.67 / 803000 | 12.129128 / 15.49 / 802456 | 11.972135 / 15.32 / 802088 |
| F4E | 17.086894 / 21.99 / 801816 | 12.842928 / 16.64 / 801244 | 12.637395 / 16.68 / 816984 |
| F4F | 16.553501 / 21.03 / 804292 | 12.787631 / 16.36 / 801636 | 12.609502 / 16.17 / 803188 |
| F4G | 17.217967 / 21.98 / 802432 | 12.896114 / 16.72 / 801416 | 12.753947 / 16.55 / 802508 |
| F4H | 18.790606 / 23.71 / 804300 | 14.442577 / 18.40 / 816464 | 14.357172 / 18.13 / 816760 |
| FACTO C | 284.413222 / 322.55 / 974200 | 246.059003 / 275.81 / 981132 | 242.217202 / 272.38 / 981616 |

## Verification chain

Private root `$R=/mnt/homes/zwingel/loup-f4-screen-v1`. The kernel input Git tree is `26377216ed93a954288b43146b81e5b11198a2c3`, not an inferred checkout revision. The following are SHA-256 digests. Keep the original data, models and predictions private.

| Shared input | Digest |
|---|---|
| Kernel package `sha256sums` | `8da95c2821c3a6844fdfba03b2a70c97db1f4a7d922a74694a4cc33f9c74812d` |
| OMat24 manifest | `88a4bb1b03d12efa28d1326b0972849a87eb377adc9890ad3b1d6fcc405f9b84` |
| Draw ledger | `79446748f68fc0da68e95bfe65872e0a5a09640ee98d28b613d336e111a63fc0` |
| Historical FACTO report | `45e8188bdba454a027edb2ebd055f2f90133c321a5779c547cb9dac57565a22d` |
| Corrected FACTO runtime | `1b2d92d4b0cc527be085dd06b29a534f209a59bfaa47fe1ce6f02e0f30d45a7c` |
| `prepared.json` | `46ca176d0dd570d7f537bff2576bca635c5d860ce6506c5b7f956883dddd14fb` |
| `gates.json` | `dd49aec441451913a0680f76ee6b676cd6f7eb9d0f2e0c20e43a41c5b2b13bf7` |
| `approval.json` | `14e58480e8d5f998c1138a2a8349d51181b0d93f87f30836baf239a9de8817fd` |
| `results/runtime.json` | `764040219dc8e252a8cc371a231b4494bbe81a46e0f104046ce136ea125b69d0` |
| `results/f4.json` (training) | `d5b3a0f76db4352459cb784bda2ca578af68f07da9f170fac95c32a8be8f8c89` |
| Independent private score | `4b4f664532b192175ce4305069fb14c705cb1f1f17be3002d92cdcde50645b71` |
| [Public score](f4_score.json) | `016a8c565912134c3f4867fa787e3157777069a94217e3676be759974bf1ae2b` |

Each `runtime/<seed>/exit.json` binds the admission, guard log and `complete.json`. The latter binds all eight `runs/F4<arm>-C-16384-<seed>/fit.json` records, including the files for the exact command, native work, terminal predictions and checkpoints. `epoch-32.loupf` must equal `final.loupf` byte for byte. The successful seed-42 guard status is independent of an outer log follower that exited nonzero after opening the log before creation; the group passed CPU verification and was not repeated.

| Record | SHA-256 |
|---|---|
| 42 `anchor.loupf` | `6ff2327d5a68db4dc6fcc8f562415a55b1a40dcb87721a3fdfe55778352a00ea` |
| 42 `exit.json` | `0bc40717c4f72ee3a1fb284a21adc63e2263eb44e8e6e6f817d7bea5aa05c3cf` |
| 42 `complete.json` | `c4fd7d77e030c92a52c91b9ecf2fcb69aec1735556c2641bb6d522ddec4e3169` |
| 42 G terminal EMA | `9a706be697fe0f77ead6d46248015fe840c9b35da9b1c30b9917c8609057d041` |
| 43 `anchor.loupf` | `d622996e1a4207a686271f64585943053dfce564a22d8ff49d458fff9e214d73` |
| 43 `exit.json` | `0d673b45116c28922235136bc8f2d39ff875357c2cd81ec126362d68fc81de9c` |
| 43 `complete.json` | `96c1468a6b169706bdf82dbb0a3d2dbb72434a8ebad0153c4b1a32606c4cec95` |
| 43 G terminal EMA | `075f72cc05932ff1ad7c37432ab6511b2b4fda0b57e6b55375638078e2fd9c18` |
| 44 `anchor.loupf` | `c6fe3e21197e29aa56fe5dd56e7ad1a898ea635c7c44de7fbd7014214594b9b7` |
| 44 `exit.json` | `a29a8eb97281a19736966f16d92d7544ee88b7c4c7a2e414f11dbc8e06bfc8d6` |
| 44 `complete.json` | `a194e9e4fae1c2cf26d3a2d7194896f0b87d81808b2d5aab21bac64721af8135` |
| 44 G terminal EMA | `e2564f074132b8bf86159426043378779a7aef9158055f7b46ae3cfda3537a4f` |

## Reproduce the signed result without rerunning training

Orders were 42 `ABCDEFGH`, 43 `HGFEDCBA`, 44 `EFGHABCD`. Seed 43 ran only after leto became independently idle, under fresh admission using the same prepared and approval hashes. No seed was substituted, repeated or stitched. All three groups are complete; **do not launch again**.

Use the [private environment](F4_SCREEN.md#private-reproduction) through the `t` assignment, skipping preparation, guard launches and report creation. Replay the pinned training result on CPU:

```bash
TRAINING_SHA=d5b3a0f76db4352459cb784bda2ca578af68f07da9f170fac95c32a8be8f8c89
CUDA_VISIBLE_DEVICES='' "$PY" -B "$t" verify "$TRAINING_SHA"
```

Then use the [independent score verifier](F4_SCORE.md#cpu-replay-only-after-central-clearance) with that training digest and the private score. Compare the private digest above, not the digest of the redacted public file. Neither step trains a model or requires GPU access.
