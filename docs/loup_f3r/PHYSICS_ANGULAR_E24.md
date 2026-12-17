# Angular E24: matched physical gates

**No arm qualifies.** Fresh B0 (V35), P (V42 pre-P14) and Q (V43 angular transport) each pass 3/6 starts through 200 fs. At 10 ps they pass **0/6, 1/6 and 1/6** respectively. Q-43 passes STO-40 motion but fails that cell's separate 0.8 Å stress precision test. Q-42 crosses the physical limit by just 0.000036192 meV/atom at 787 fs; rounding the peak to 0.02 would hide the failure. No retries, tolerance changes or pooling with earlier fits.

## Every-step trajectories

The [E24 physical protocol](PHYSICS_PREP14_E24.md#reproduction-and-retained-hashes) uses MatPES frame 0, full periodic geometry only, graph on, 0.5 Å skin, 300 K initial velocities (seed 42 for every start), fixed-cell undamped velocity Verlet at 1 fs. Signed physical energy change at the largest absolute excursion from step 0 in meV/atom, @ step in fs. First = first absolute excursion >0.02. The 200 fs prefix is part of the same 10 ps trajectory. All 18 logs contain 10,001 consecutive endpoints, and each peak, final, native gate and exit status agrees with the every-step reduction. Independently reconstructed PE + KE differences from printed energies agree with native dE within 4.13e-8 meV/atom.

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---|
| B0-42 / STO-40 | 0.012863042 @ 11 | 5563 | 0.023356184 @ 5565 | 0.013278339 | 351.5 | FAIL |
| P-42 / STO-40 | 0.015014012 @ 154 | — | 0.017330447 @ 1333 | 0.0066242298 | 351.1 | PASS |
| Q-42 / STO-40 | 0.01292569 @ 11 | 787 | 0.020036192 @ 787 | 0.0047401044 | 369.3 | FAIL |
| B0-43 / STO-40 | 0.012137182 @ 10 | 8239 | 0.020530146 @ 8250 | 0.0034381841 | 389.8 | FAIL |
| P-43 / STO-40 | 0.015038973 @ 149 | 4608 | -0.025288389 @ 9506 | -0.0023944729 | 366.1 | FAIL |
| Q-43 / STO-40 | 0.012838784 @ 147 | — | 0.01994396 @ 7855 | 0.011405229 | 388.8 | PASS |
| B0-44 / STO-40 | 0.01239915 @ 10 | 5719 | 0.023995969 @ 7750 | 0.0028353533 | 369.1 | FAIL |
| P-44 / STO-40 | 0.013415913 @ 10 | 8192 | 0.021346354 @ 8193 | 0.012244797 | 361.2 | FAIL |
| Q-44 / STO-40 | 0.013311259 @ 11 | 3638 | 0.024218937 @ 8107 | 0.0020062636 | 379.8 | FAIL |
| B0-42 / Si12O4 | -0.10464956 @ 127 | 2 | -0.44628343 @ 8084 | -0.14874175 | 3016.5 | FAIL |
| P-42 / Si12O4 | -0.10001825 @ 67 | 2 | -0.73186958 @ 5401 | -0.25073784 | 3397.1 | FAIL |
| Q-42 / Si12O4 | -0.088997422 @ 193 | 2 | -0.6578579 @ 3418 | 0.05243493 | 2908.7 | FAIL |
| B0-43 / Si12O4 | -0.13014714 @ 175 | 2 | -0.61240551 @ 8997 | -0.11662561 | 3072.9 | FAIL |
| P-43 / Si12O4 | -0.099246058 @ 68 | 2 | -0.53146859 @ 8065 | -0.06196484 | 3259.2 | FAIL |
| Q-43 / Si12O4 | -0.12249402 @ 173 | 3 | -1.0336331 @ 8027 | 0.027834052 | 3360.8 | FAIL |
| B0-44 / Si12O4 | -0.11355345 @ 98 | 2 | -0.42344427 @ 2468 | -0.07867694 | 3175.6 | FAIL |
| P-44 / Si12O4 | -0.10956702 @ 89 | 2 | -0.44535526 @ 4259 | -0.1270315 | 3013.3 | FAIL |
| Q-44 / Si12O4 | -0.10312599 @ 200 | 2 | -0.64140414 @ 8961 | -0.1317848 | 3151.5 | FAIL |

Sampling every 250 fs would miss the STO-40 failures of B0-42, P-44, Q-42 and Q-44. All Si12O4 starts cross within 2–3 fs and reach 1553–1791 K by 200 fs. These are not equilibrated 300 K comparisons. No FP64 dynamics or path-work attribution.

## Numerical controls

**18/18 nominal; 17/18 separate 0.8 Å perturbations.** Q-43 STO-40 contact failed native `vs_fp64` (exit 2): stress error 1.2351e-7 > 1.1354e-7 eV/Å³, while energy error 1.6463e-7 eV/atom and force RMSE 9.4972e-6 eV/Å passed limits 1e-5 and 1.1541e-5. Native limits are scale-dependent per input. All production force-component and six-strain comparisons to FP64 energy derivatives and all rotation/reflection checks passed. Motion uses only unperturbed nominal starts. Absolute maxima across all fits, including the negative control:

| Geometry | FP64 ΔE / force RMSE / max ΔS | Net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 8.5175e-7 / 9.8445e-7 / 1.2392e-7 | 6.4145e-8 | 2.2461e-6 / 1.23939e-7 | 1.94705e-7 / 1.22346e-6 / 4.43892e-8 |
| Contact | 7.5406e-7 / 1.2422e-5 / 2.6077e-7 | 2.0768e-7 | 8.86636e-5 / 2.60805e-7 | 5.5469e-7 / 1.43606e-5 / 1.62131e-7 |

## Replay and retained hashes

Guarded idle leto RTX 4000 Ada (595.99.02). Use the linked commands and geometry files, substituting `loup-f3r-angular-e24/runs/<fit>/final.loupf` and the binary below. All nine checkpoints matched the handed-off SHA-256s and epoch 24 bytes at 98,304 updates (25,165,824 presentations). Training logs, versions and native banners verified the switches: only P enabled site joint and only Q enabled angular transport, with both post-P14 joint switches off. All P files had nonzero site feedback. Each Q EMA had finite angular parameters with nonzero gains in all four vector/quadrupole gain columns across species and ranks.

Archive `fe1c4d6c62a9da08246b85798f6c6236d0ad9bad` paths `tools/loup_f_md tools/loup_f_gate0 tools/loup_f_gate1 include src`; build with `NVCC_CCBIN=/usr/bin/g++ make -C tools/loup_f_md ARCH=sm_89 NVCC=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/nvcc all`. In `/mnt/homes/zwingel/loup-f3r-md/angular-e24-fe1c4d6c62/` verify `sha256sum --check receipt.sha256` and `sha256sum --check angular.inputs.sha256` for archive, build log, guard logs, check, contact, NVE, exit codes, analysis, binary, geometries and terminal checkpoints.

```text
1c9f44cd396c1e1b839d3afc6c77c2853cc426a92de513df6de6964a10769be0  receipt.sha256
3e0ed1446e73d64c2bbfdd1a492643da1ab97de0d0e8acb441570dbdfe44ee37  source.tar
255de4d5a1a55afc878642807a7f516ddd7abda0457c4f197aaee7e1fe1d9e66  build/loup_f_md/sm_89/loup_f_md
2185da5f8c95cf7ef03002656942a51721fbd0a0ab3a644c21a4eb5408ed62ea  B0-42
173a691d4e5b3bc19a919ebf672ae68224ec8f825f838cb68611bf9764b004df  P-42
c3dd23bf33b61689a7f99853228734018e41dd747654dbe33dfae25f6a5abac0  Q-42
4705edddcaf317878a9453691ccccbda9e35f95fbb68b0d061989d4d561ab60a  B0-43
df5cc32e52a98ab910aac15efce38e3655942b4dd34c158bf1cd4b4339a5b6a9  P-43
b13b62bd53cec7df89dda945c725ebfeb4b4cea4ebcd30bdfa2038231738602d  Q-43
9cd03eaaa8cfcfa1e7da3768173c9c69afb6425a133d39d5a0e15ab8a4d7237e  B0-44
24c7acd9927d97b15fc2875c2b15d21de7c17b91aaf452364fa0a39b42803263  P-44
d297f9d7608c84665bd89500b7b10029650419678e73ae705ead8cd18f691191  Q-44
```
