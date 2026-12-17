# Curated E24: matched G/S/L physical gates

**No arm qualifies.** At 200 fs G, S and L each pass 3/6 starts. At 10 ps each passes 1/6: only STO-40 with G-42, S-42 or L-43. The S arm reduces every Si12O4 peak relative to G but all nine Si12O4 trajectories exceed the limit within 2–3 fs. The 36 static numerical controls pass. These measurements do not establish accuracy on unseen labels.

## Physical energy, every step

Same [MD commands and geometry files](PHYSICS_PREP14_E24.md#reproduction-and-retained-hashes) with the [angular sm_89 executable](PHYSICS_ANGULAR_E24.md#replay-and-retained-hashes) and the nine final V42 files below. Periodic MatPES frame 0, graph enabled, 0.5 Å skin, 300 K initial velocities (seed 42 for every fit), undamped 1 fs velocity Verlet. Signed physical energy change at the largest absolute excursion from step 0, meV/atom @ step in fs. First = first absolute excursion >0.02. The 200 fs prefix and 10 ps gate use the same path. Each log has 10,001 consecutive samples; raw PE + KE differences from printed energies agree with native dE within 4.38e-8 meV/atom. All peaks, final changes, gate decisions and exit codes agree.

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---|
| G-42 / STO-40 | 0.016951193 @ 184 | — | 0.019030987 @ 9240 | 0.0064220077 | 365.6 | PASS |
| G-43 / STO-40 | 0.012803476 @ 10 | 1706 | -0.022989124 @ 1717 | 0.010785086 | 380.2 | FAIL |
| G-44 / STO-40 | 0.013662681 @ 11 | 4893 | 0.020362808 @ 4893 | -0.0031212577 | 363.2 | FAIL |
| S-42 / STO-40 | 0.016749749 @ 181 | — | 0.018196102 @ 4529 | 0.0074104212 | 365.4 | PASS |
| S-43 / STO-40 | 0.01282043 @ 10 | 5285 | 0.020186245 @ 5285 | -0.0014344432 | 349.0 | FAIL |
| S-44 / STO-40 | 0.013818521 @ 11 | 2928 | 0.021623795 @ 2929 | 0.0053568654 | 374.3 | FAIL |
| L-42 / STO-40 | 0.014535055 @ 182 | 992 | 0.021613675 @ 993 | -0.0025881548 | 356.2 | FAIL |
| L-43 / STO-40 | 0.013348061 @ 11 | — | 0.019443472 @ 9548 | -0.0000077422257 | 349.9 | PASS |
| L-44 / STO-40 | 0.016509577 @ 178 | 880 | 0.022028263 @ 2811 | 0.0064226651 | 373.4 | FAIL |
| G-42 / Si12O4 | -0.095551327 @ 98 | 2 | -0.7259832 @ 5021 | -0.28346873 | 2960.6 | FAIL |
| G-43 / Si12O4 | -0.095325976 @ 200 | 2 | -0.91009358 @ 5751 | 0.029416907 | 3739.5 | FAIL |
| G-44 / Si12O4 | -0.11117482 @ 190 | 2 | -0.65452397 @ 7751 | -0.095456296 | 3400.5 | FAIL |
| S-42 / Si12O4 | -0.089913342 @ 69 | 2 | -0.65463282 @ 5618 | 0.0088070586 | 3239.9 | FAIL |
| S-43 / Si12O4 | -0.10998567 @ 199 | 2 | -0.57371157 @ 5256 | -0.15226479 | 3095.6 | FAIL |
| S-44 / Si12O4 | -0.1198931 @ 193 | 3 | -0.64051246 @ 4677 | -0.057380474 | 3370.4 | FAIL |
| L-42 / Si12O4 | -0.093604258 @ 198 | 2 | -0.75176867 @ 5154 | 0.11674004 | 3921.7 | FAIL |
| L-43 / Si12O4 | -0.12283128 @ 125 | 2 | -0.724433 @ 5047 | -0.22110743 | 3139.4 | FAIL |
| L-44 / Si12O4 | -0.15225543 @ 189 | 2 | -0.94775782 @ 5777 | -0.089017679 | 3584.4 | FAIL |

Sampling every 250 fs would miss **all six** STO-40 failures. S-42 Si12O4 also illustrates why a terminal value is insufficient: +0.00881 at 10 ps versus −0.65463 at 5618 fs. Si12O4 reaches 1556–1958 K by 200 fs; these are not equilibrated 300 K trajectories. No retries, threshold changes or FP64 path attribution.

## Numerical controls

**18/18 nominal and 18/18 separate 0.8 Å perturbations** passed native scale-dependent precision limits, production force-component and six-strain comparisons with FP64 energy derivatives, and rotations/reflections. Contact cells were never used in motion. Absolute maxima in eV/atom, eV/Å and eV/Å³:

| Geometry | FP64 ΔE / force RMSE / max ΔS | Net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 3.7512e-7 / 1.2598e-6 / 8.4462e-8 | 4.6868e-8 | 1.9287e-6 / 8.44896e-8 | 1.99885e-7 / 1.37958e-6 / 3.67363e-8 |
| Contact | 6.2323e-7 / 1.2081e-5 / 1.6649e-7 | 6.0168e-7 | 7.67842e-5 / 1.66515e-7 | 6.51926e-7 / 1.09095e-5 / 1.08106e-7 |

## Replay and retained hashes

Guarded idle leeloo, RTX 4000 Ada 595.99.02. Source `fe1c4d6c62a9da08246b85798f6c6236d0ad9bad`, binary `/mnt/homes/zwingel/loup-f3r-md/angular-e24-fe1c4d6c62/build/loup_f_md/sm_89/loup_f_md`. Under `/mnt/homes/zwingel/loup-f3r-curated-e24/runs/<fit>/`, `final.loupf` matched the epoch 24 bytes (98,304 updates, 25,165,824 presentations). Verified the per-arm frozen data arguments, fit manifests and trainer report identities. For each seed G started fresh; S and L loaded its epoch 0 file, and all three epoch 0 hashes matched. All nine terminal EMAs had nonzero site feedback. Native banners confirmed V42 site joint enabled with angular transport, bond and scalar joint off.

In `/mnt/homes/zwingel/loup-f3r-md/curated-e24-fe1c4d6c62/`, run `sha256sum --check` separately on `receipt.sha256`, `curated.inputs.sha256` and `curated.training.sha256`. These cover guard logs, nominal/contact/NVE logs, statuses, analysis, binary, geometries, checkpoints and training manifests. SHA-256:

```text
0cc13372f179e225567ebb979204cc7f7bcb43e8339593da2889d7e5e6b07283  receipt.sha256
235bcb6cf0127cc0e4f3f750b64352564b11fdae7517a49570d71d0ab444e199  results/curated_e24.json
7f4e2a4c18dcba4495bb0cb42177e7fad7180e0c16a2d7addf66776a171bb43f  prepared.json
255de4d5a1a55afc878642807a7f516ddd7abda0457c4f197aaee7e1fe1d9e66  loup_f_md
7b848e9174e18da23dd80cccfb79a9e55799f7dbb24d3d4e7995c373d6ea8ce3  G-42
13a5e0580ff9e37027800e68941492fe4f92bafe50a55a07102d28b5c8d4c042  G-43
1ded04db19a264137afd0d0d1a60d9ceade6a9cea27bf21664aa3485390cd2c3  G-44
a4837cdf32492dd939dfbbd0e7482a7dd94b1611c3f0602b9f608122e0e1b12e  S-42
6871f00d9ffece10e099753200595064678610b73d1e88b00f71e695cce0f4e0  S-43
be96544dac864992bd0aa7b3132982b43294a4b5db7754168fc51daa2f2adf94  S-44
c4d4bbd1b34de53562b2d5f179ef77ab1bd1c1ee524248e143e5eef1ccb25585  L-42
c6ef597a14395986cf4ab7ac73c0d9eccbe38ed24a2a68f75eb12941ffc80520  L-43
2225a68ee3c31421815ce5876cbdf5dcac96e770c65ecc7459a8d3b66a3165dc  L-44
```
