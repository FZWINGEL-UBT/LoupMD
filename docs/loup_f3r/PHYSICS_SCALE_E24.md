# V42 scale-up: 3M and 5M physical gates

**Neither larger pool qualifies at 1 fs.** G, M3 and M5 each pass 3/6 starts through 200 fs. At 10 ps [retained G](PHYSICS_CURATED_E24.md) passed 1/6 (STO-40 seed 42); M3 passes 1/6 (STO-40 seed 43), M5 0/6. M5 reduces the absolute Si12O4 peak versus G for all three matched seeds, but every Si12O4 start still crosses the limit within 2–3 fs. G is a research comparator, not a qualified deployment baseline. No G reruns, intermediate checkpoints or secondary treatments are counted here.

## Every-step physical energy

Unchanged [MD commands and geometry files](PHYSICS_PREP14_E24.md#reproduction-and-retained-hashes) and [G build](PHYSICS_CURATED_E24.md#replay-and-retained-hashes). Periodic frame 0, MatPES geometry only, graph on, 0.5 Å skin, 300 K initial velocities (seed 42 for every fit), undamped 1 fs velocity Verlet. Signed physical energy change at the largest absolute excursion from step 0, meV/atom @ step in fs. First = first absolute excursion >0.02. The 200 fs prefix and 10 ps gate use the same path. Each log contains all 10,001 consecutive endpoints. PE + KE differences reconstructed from printed energies agree with native dE within 4.26e-8 meV/atom. Peak, final, native gate and exit status agree in every case.

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---|
| M3-42 / STO-40 | 0.012541121 @ 11 | 4353 | 0.021391938 @ 9988 | -0.0094466875 | 360.2 | FAIL |
| M3-43 / STO-40 | 0.013426928 @ 11 | — | 0.019721385 @ 9504 | 0.0033408272 | 364.6 | PASS |
| M3-44 / STO-40 | 0.015169839 @ 183 | 4248 | -0.021049742 @ 5168 | 0.010773418 | 359.9 | FAIL |
| M5-42 / STO-40 | 0.012954516 @ 11 | 7891 | 0.020127968 @ 7891 | 0.0023527736 | 357.8 | FAIL |
| M5-43 / STO-40 | 0.013365731 @ 12 | 9088 | 0.023299161 @ 9090 | 0.011059216 | 337.4 | FAIL |
| M5-44 / STO-40 | 0.013760817 @ 186 | 4448 | 0.02014358 @ 4449 | 0.006004195 | 355.3 | FAIL |
| M3-42 / Si12O4 | -0.10909636 @ 200 | 2 | -0.65620277 @ 8995 | -0.18622084 | 3189.7 | FAIL |
| M3-43 / Si12O4 | -0.115738 @ 200 | 3 | -0.87530739 @ 8700 | -0.22447523 | 3419.8 | FAIL |
| M3-44 / Si12O4 | -0.12676565 @ 94 | 2 | -0.76137626 @ 7114 | -0.16415345 | 3846.0 | FAIL |
| M5-42 / Si12O4 | -0.094076771 @ 94 | 2 | -0.69495179 @ 7469 | -0.2029966 | 3273.8 | FAIL |
| M5-43 / Si12O4 | -0.1015783 @ 69 | 2 | -0.84260695 @ 3563 | -0.0099889046 | 3153.1 | FAIL |
| M5-44 / Si12O4 | -0.12917004 @ 184 | 2 | -0.53143776 @ 8176 | -0.10866931 | 3277.5 | FAIL |

Sampling every 250 fs would miss **all five STO-40 failures**. M5-43 passes STO-40 for more than 9 ps before first crossing at 9088 fs. Its Si12O4 endpoint is also inside the limit, despite a peak of −0.84260695. The six Si12O4 starts reach 1564–2042 K by 200 fs; these are not equilibrated 300 K trajectories. No retries, retuning or FP64 path attribution.

## Numerical controls

**12/12 nominal and 12/12 separate 0.8 Å perturbations passed.** Native scale-dependent FP64 precision limits, production force-component and six-strain comparisons against FP64 energy derivatives, and rotation/reflection checks were unchanged. Only the original geometries entered MD. Absolute maxima in eV/atom, eV/Å and eV/Å³:

| Geometry | FP64 ΔE / force RMSE / max ΔS | Net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 4.864e-7 / 1.0015e-6 / 1.4426e-7 | 4.9509e-8 | 2.03499e-6 / 1.44082e-7 | 1.97499e-7 / 1.30121e-6 / 2.92735e-8 |
| Contact | 5.161e-7 / 7.1187e-6 / 1.7154e-7 | 1.7261e-7 | 4.84668e-5 / 1.71534e-7 | 4.19212e-7 / 1.21316e-5 / 1.58745e-7 |

## Replay and retained hashes

Guarded idle leeloo, RTX 4000 Ada 595.99.02. Pin `fe1c4d6c62a9da08246b85798f6c6236d0ad9bad`, binary `/mnt/homes/zwingel/loup-f3r-md/angular-e24-fe1c4d6c62/build/loup_f_md/sm_89/loup_f_md`. Under `/mnt/homes/zwingel/loup-f3r-scale-e24/runs/<fit>/`, `final.loupf` matched the signed trainer report and epoch 24 bytes (98,304 updates, 25,165,824 presentations per fit). Verified the per-arm frozen data arguments, fit manifests, release and boundary hashes, and byte identity of each epoch 0 with its matching G initialization. All six V42 EMAs had nonzero site feedback. Runtime banners confirmed only the site joint enabled; angular transport and both post-P14 joints were off.

In `/mnt/homes/zwingel/loup-f3r-md/scale-e24-fe1c4d6c62/` run `sha256sum --check receipt.sha256` and `sha256sum --check validated.sha256`. These cover guard logs, nominal/contact/NVE logs, statuses, analysis, binary, geometries, checkpoints and signed trainer identities. SHA-256:

```text
0d84c5846e58eba9c0f8094ace4f520499b1956cb932700331cbe80438d2ba34  receipt.sha256
2735f2d5190b51e2f8f0ed580a93505cd7787af6b539fdefb0f2b4a9d897e107  results/scale_e24.json
255de4d5a1a55afc878642807a7f516ddd7abda0457c4f197aaee7e1fe1d9e66  loup_f_md
de35171e4cedce64fc47375fdb7f079220d5312f8cf8ea2306fcd9b3a8665495  M3-42
ac599d73d9fd8d5a64bff0f338cb54b5f5a545319dad1037d9b8e5b26de100ec  M3-43
e1dbebd01275faeb87859a5dfd7600f7d1e4a84437b85b3a228915379b5f8294  M3-44
97b0e34700c382a9edf407a24b7182fb34fd803245b1c344e05a00bfa0a2e111  M5-42
ff8a0ae4d049e10af03f5cb00f50f41e8b92bf42f2bc207f713f0b716711344b  M5-43
71e3eea4ba937d4a30e0c6211238f3ba9375cabd68e081081d2a5a5272b34f6b  M5-44
```
