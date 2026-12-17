# E100: V35 and pre-P14 terminal physical gates

**Neither qualifies.** At 200 fs B0 and P each pass 3/6 starts. At 10 ps V35 B0 passes 2/6 and V42 P passes 1/6. P improves the STO-40 peak only at seed 42. Every Si12O4 start fails within 2–3 fs. B0-42 also fails the separate STO-40 0.8 Å stress precision control. No retries or tolerance changes.

## Matched starts

Exactly the [E24 replay commands and inputs](PHYSICS_PREP14_E24.md#reproduction-and-retained-hashes) with fresh E100 `loup-f3r-e100/runs/<fit>/final.loupf` files, verified identical to epoch 100 (409,600 updates, 104,857,600 presentations). Same source `27631295837f4ecd09a4d9ff91a757e8063f4026` and sm_89 executable SHA-256 `5059222141b3f014671125ec05f1c5eabacc2b6dee78ae8dbfaf5643bd837073`. Guarded idle RTX 4000 Ada, driver 595.99.02: leto for 42, leeloo for 43/44. Training manifests, EMA versions and nonzero P amplitudes checked; production banners confirmed only P enabled site joint. No post-P14 joint. Frame 0, MatPES geometry only, graph on, 0.5 Å skin, 300 K initial velocities (seed 42), undamped 1 fs Verlet. This compares terminal fits, not a continuation of E24 or a change in deployment settings.

Signed physical energy change at the largest absolute excursion `@` step in fs, in meV/atom relative to step 0. First = first absolute excursion >0.02. Prefix from the same 10 ps run. Each of the 12 logs contains all 10,001 endpoints. Reconstructed PE + KE differences from printed energies agree within 6.88e-8 meV/atom with native `dE_meV_at`; peak, final, native gate and exit status agree in every case.

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---|
| B0-42 / STO-40 | 0.012369488 @ 11 | — | 0.019911874 @ 9259 | 0.002745615 | 371.7 | PASS |
| P-42 / STO-40 | 0.016342338 @ 180 | — | 0.018907276 @ 2100 | 0.0071091512 | 359.8 | PASS |
| B0-43 / STO-40 | 0.014646894 @ 148 | — | 0.019150405 @ 3730 | 0.0080066972 | 358.0 | PASS |
| P-43 / STO-40 | 0.012118294 @ 11 | 4640 | 0.023395252 @ 4641 | 0.0096686394 | 359.7 | FAIL |
| B0-44 / STO-40 | 0.011251551 @ 10 | 6331 | 0.020364351 @ 8389 | 0.0082436793 | 367.4 | FAIL |
| P-44 / STO-40 | 0.012825013 @ 11 | 2854 | 0.022714376 @ 2855 | 0.0041583878 | 370.4 | FAIL |
| B0-42 / Si12O4 | -0.10174284 @ 195 | 2 | -0.77053101 @ 7681 | -0.1504489 | 3654.8 | FAIL |
| P-42 / Si12O4 | -0.14253155 @ 169 | 2 | -0.8658317 @ 5585 | -0.19099978 | 3431.2 | FAIL |
| B0-43 / Si12O4 | -0.091675665 @ 103 | 2 | -0.5601066 @ 7254 | -0.1471954 | 3212.8 | FAIL |
| P-43 / Si12O4 | -0.11476957 @ 165 | 3 | -1.1073694 @ 3376 | -0.68592142 | 3862.5 | FAIL |
| B0-44 / Si12O4 | -0.1500624 @ 192 | 2 | -0.46549514 @ 6061 | -0.10203751 | 3343.6 | FAIL |
| P-44 / Si12O4 | -0.1103657 @ 194 | 2 | -0.58990768 @ 3104 | -0.0090957451 | 3123.3 | FAIL |

Every 250th frame would falsely pass all three STO-40 failures. Si12O4 reaches 1556–2028 K by 200 fs; these are not equilibrated 300 K comparisons. No FP64 trajectory or work attribution.

## Numerical controls

Nominal **12/12**, independent 0.8 Å **11/12**. Only B0-42 STO-40 contact failed (`vs_fp64`, exit 2): stress error 1.2125e-7 > 1e-7 eV/Å³, energy error 1.4777e-8 eV/atom and force RMSE 1.7443e-6 eV/Å within limits. Native tolerances are scale-dependent per input. All force-component and six-strain FP64 energy derivatives, rotations and reflections passed. The contact perturbation never enters MD. Absolute maxima across all fits, including the negative control:

| Geometry | FP64 ΔE / force RMSE / max ΔS | Net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 1.6301e-6 / 1.4953e-6 / 1.1302e-7 | 4.0105e-8 | 3.21902e-6 / 1.12936e-7 | 2.44007e-7 / 1.44351e-6 / 3.59117e-8 |
| Contact | 1.458e-6 / 1.0367e-5 / 1.6565e-7 | 8.6874e-7 | 7.25019e-5 / 1.65554e-7 | 4.01516e-7 / 2.26863e-5 / 2.8218e-7 |

## Retained SHA-256s

In `/mnt/homes/zwingel/loup-f3r-md/e100-prep14-2763129583/` verify `sha256sum --check receipt.sha256` and `sha256sum --check *.inputs.sha256` for guard logs, check, contact, NVE, per-mode exit codes, analyses, binaries, geometries and terminal checkpoints.

```text
5c0e49566a35f536ba49ebd37bab649c63ccafee3e9d530221c081b9fa62e81f  receipt.sha256
9c19f052e74f9acc49878fddfd2ece1d64abb65fdca31f7bea5cf72a2c7aa0b6  B0-42
5829e0475e1e00497fb7408db20a443e73b36d217d40d92fbb9c146a29421ce1  P-42
58115b50ab732d092de8974422a1c3485a3e723e6595cea7a8d4cc77c4f73dbd  B0-43
24b0eed75e76ee32590030cf653634cd7fb4aeda53d68986497e950be3adf0c1  P-43
7ad46272a0048f536f5dbc3cb9ad4bcb11f59ebe56ecaa2caea9d6fe7bd3cf75  B0-44
7a02ffd3c78ab0965b9e09355fb184501b464942cf865d9a5b0a40923c471da2  P-44
```
