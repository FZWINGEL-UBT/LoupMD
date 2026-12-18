# V44 H72: separate parent-rotation dose study

**No physical qualification or consistent rotation win at 72 epochs.** Both arms pass 3/6 starts through 200 fs and only 1/6 at 10 ps (STO-40 seed 42). At matched H72 exposure, rotating configurations (BT) lowers every absolute Si12O4 peak versus base draws (BF) but raises every STO-40 peak. BT’s 10 ps peak also worsens on all six starts versus [BT E24](PHYSICS_ROTATE_E24.md). This is a separate dose diagnostic, not a pooled result or proof that further training solves the stability failures.

| H72 arm | STO-40 median / worst peak | Si12O4 median / worst peak |
|---|---:|---:|
| BF | 0.020751892 / 0.020865021 | 0.81909837 / 0.97139836 |
| BT | 0.021464131 / 0.02373455 | 0.61869394 / 0.69269155 |

## Every-step physical energy

The summary uses the absolute 10 ps peaks across three fits. Below, signed change from initial physical PE + KE at the largest absolute excursion, meV/atom @ step (fs). First = first absolute excursion >0.02. Median = median absolute change across the 10,001 endpoints **within** that path. The 200 fs prefix and 10 ps results come from one trajectory per start. All 12 traces have consecutive endpoints, and each peak, final change, gate and exit status agrees with the independent reduction. Printed PE + KE reconstruct native dE within 4.38e-8 meV/atom.

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Median | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---:|---|
| BF-42 / STO-40 | 0.012929244 @ 179 | — | 0.017021292 @ 8184 | 0.0043623 | 0.0067272878 | 377.5 | PASS |
| BF-43 / STO-40 | 0.012900829 @ 11 | 7982 | 0.020751892 @ 7983 | 0.0041191 | 0.00075947597 | 354.7 | FAIL |
| BF-44 / STO-40 | 0.013136571 @ 176 | 4315 | 0.020865021 @ 9915 | 0.0043592 | -0.0028779191 | 371.2 | FAIL |
| BT-42 / STO-40 | 0.01341221 @ 12 | — | 0.019323563 @ 1510 | 0.0048896 | 0.0053120448 | 351.4 | PASS |
| BT-43 / STO-40 | 0.012740275 @ 10 | 9034 | 0.021464131 @ 9035 | 0.0045557 | 0.0074128458 | 352.4 | FAIL |
| BT-44 / STO-40 | 0.012676054 @ 11 | 3589 | 0.02373455 @ 3590 | 0.0045732 | -0.0072729807 | 379.9 | FAIL |
| BF-42 / Si12O4 | -0.08793921 @ 97 | 2 | -0.81909837 @ 9024 | 0.0640235 | 0.0028759731 | 3420.8 | FAIL |
| BF-43 / Si12O4 | -0.099981825 @ 67 | 2 | -0.97139836 @ 5718 | 0.0891648 | -0.091700495 | 3968.2 | FAIL |
| BF-44 / Si12O4 | -0.15179002 @ 97 | 2 | -0.75933023 @ 2964 | 0.1165627 | -0.21621479 | 3659.0 | FAIL |
| BT-42 / Si12O4 | -0.099218564 @ 91 | 2 | -0.56552249 @ 7163 | 0.0739794 | -0.098463198 | 3699.8 | FAIL |
| BT-43 / Si12O4 | -0.11640719 @ 96 | 2 | -0.69269155 @ 9837 | 0.0942504 | -0.043735127 | 3786.4 | FAIL |
| BT-44 / Si12O4 | -0.10227078 @ 96 | 2 | -0.61869394 @ 3610 | 0.0821149 | -0.1503719 | 2907.5 | FAIL |

Sampling every 250 fs would miss all four STO-40 failures, including BT-43’s first crossing at 9034 fs. Every Si12O4 trace crosses at 2 fs while the nearest separation is still above 1.66 Å. By 200 fs these cells reach 1557–1902 K; the later high temperatures alone do not explain the onset. BT has worse 200 fs Si12O4 peaks than BF at seeds 42 and 43 despite lower full-window peaks. No alternate timestep, damping, retests or FP64 path attribution.

## Numerical controls and activation

**12/12 nominal and 12/12 separate 0.8 Å perturbations passed.** No quarantine. Native scale-dependent FP64 parity limits, the largest-force-component and six-strain comparisons with FP64 energy derivatives, and rotation/reflection checks were unchanged. Absolute maxima across all starts in eV/atom, eV/Å and eV/Å³:

| Geometry | FP64 ΔE / force RMSE / max ΔS | Net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 5.231e-7 / 1.1907e-6 / 4.212e-8 | 5.3155e-8 | 3.21039e-6 / 4.21027e-8 | 1.73808e-7 / 1.49042e-6 / 5.81256e-8 |
| Contact | 5.5188e-7 / 1.1911e-5 / 1.7715e-7 | 3.6985e-7 | 8.74021e-5 / 1.77055e-7 | 5.61238e-7 / 6.8717e-6 / 7.37176e-8 |

All six terminal EMAs matched their signed epoch 72 bytes (294,912 updates, 75,497,472 presentations per fit). F and T used identical epoch-zero files within each seed. Both live and EMA prefixes of 722,731 doubles matched G initialization. The 128 × 80 ACE mixer was initially zero and the largest absolute terminal EMA entries ranged from 6.8470 to 7.6570 across fits. All native banners confirmed V44 ACE and site joint active, other joint and transport switches off.

## Reproduction and retained hashes

Guarded idle leeloo, RTX 4000 Ada 595.99.02. Use the [E24 replay commands and auditor](PHYSICS_ROTATE_E24.md#reproduction-and-retained-hashes) with `root=/mnt/homes/zwingel/loup-f3r-rotate-e72`, a fresh output directory, `--epochs 72 --winner B`, the report digest below, and unchanged pin `fee3e1710f0a0b93d675ed01684cba9a33a3aaca` and sm_89 binary. Frame 0, MatPES geometry only, graph on, 0.5 Å skin, 300 K initial velocities (seed 42), undamped 1 fs Verlet, 10,000 steps, every step. No timings. Retained raw archive: `/mnt/homes/zwingel/loup-f3r-md/rotate-e72/`, verify with `sha256sum --check receipt.sha256`.

```text
cf5173b3e4aaa2dfb52660dd852b08af5cffe45a16eda02f81c3127dc67d4ccc  receipt.sha256
bf7ac838cfd75af34c4cfe4caca87a3fa7f8a25e616b20328e04246d59657186  physics.json
3087edcecd4a0dcace63779f25d975aaed03eeb1ce6710d7b66bc5c6386c4bb7  manifest.json
d8ccabe99587733bafa4ed5e77a774c88839d50b279fb3845209499d2b90753b  results/rotate_e72.json
a37849066b0ab0f4c46b726bc913353396b675cd5c4074e20210614b738b2a4a  loup_f_md
a20375161fe3c8ee35c65449c6b372341bc3c2cf434c0b6c53406df2ab32bb41  BF-42
2ca57c7c71a4e4d8dd1428ff36cd0b3e88ce8ad1ae5cbea96a2044c64fcf21fe  BT-42
4e2af2cc9e592bb3f1967fda84b9f6b5bc5b7b8e5266475bd8cb08866848513c  BF-43
81f443152d1d089c17ccb69318052b4063e12bd134a59011f14868bd64f87a62  BT-43
5281c61fdf66ca95965dba87e663d2c8a13e2f1e01888394a74021c8566ae754  BF-44
ce5b1d88c0cc1052b95d805096922c28ef862ff836124e8d6ee66b7c2f209e78  BT-44
```
