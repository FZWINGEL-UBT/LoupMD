# V44 ACE: numerical checks on the short fit

**Passed on all six geometries.** The short-fit V44 EMA responds to both quartic families separately. The FP64 identity lift from archived G preserves predictions, while the shared mixer already has nonzero training gradients at the lift. This is a numerical smoke result, not a comparison of trained V44 versus V42 accuracy or a 10 ps qualification.

## Results

The lift changed learned energy by 2.22e-16 eV, forces by at most 3.33e-16 eV/Å and cell derivatives by at most 1.55e-15 eV on Odd-7. The new chemistry adjoints were exactly zero. Mixer gradient norms for E/F/S were 0.0656295 / 1.01594 / 0.0157473. This is FP64 agreement, not a bitwise FP32 replay claim.

Across the trained cases, the largest absolute product error was 6.66e-16, and the largest pre-joint input intervention error was 5.10e-15. All three raw off-diagonal STF components were exercised. The worst energy, force and cell derivative covariance errors were 5.33e-15 eV, 1.08e-14 eV/Å and 7.28e-14 eV. Odd-7 had 28 directed self-image entries at both separations.

The three mute columns show the largest absolute change in any force component in eV/Å. Columns 6 and 7 remove only (Qx)·(Ry) or M:M, respectively. FD columns give the largest normalized derivative errors, W over all six strains. Net is the norm of the summed learned forces in eV/Å. All 82 coordinate/strain checks passed; the largest separately normalized ZBL error was 1.45e-9.

| Cell | Pair | Mute all | Mute 6 | Mute 7 | FD force | FD W | Net |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Odd-7 | nominal | 1.6340e-1 | 2.0161e-2 | 2.5604e-3 | 5.2490e-8 | 3.7933e-9 | 1.3019e-16 |
| Odd-7 | 0.8 Å | 1.5418e-1 | 2.1233e-2 | 3.6328e-3 | 7.9114e-8 | 1.3012e-8 | 4.0126e-16 |
| STO-40 | nominal | 2.2178e-1 | 1.4689e-2 | 8.9195e-3 | 7.6245e-12 | 8.8371e-10 | 1.1482e-15 |
| STO-40 | 0.8 Å | 2.0474e-1 | 3.9337e-2 | 8.5365e-3 | 2.5237e-11 | 2.1909e-10 | 2.0136e-15 |
| Si12O4 | nominal | 2.4627e-1 | 2.2304e-2 | 5.0026e-3 | 3.8807e-12 | 9.7647e-10 | 1.2626e-15 |
| Si12O4 | 0.8 Å | 2.4370e-1 | 2.3374e-2 | 4.6330e-3 | 3.3854e-13 | 2.2167e-11 | 1.4057e-15 |

Both Odd-7 cases passed all **444 directional FD comparisons** and **276 FP32 gradient comparisons** in total. No active role, rank or shared field had a zero gradient. Here each column reports the worst block for that metric; the signed diagnostic retains its sign at maximum absolute bias.

| Loss | Normalized FP64 FD error | Gradient FP32 relative L2 | Signed gradient bias |
|:--|--:|--:|--:|
| E | 7.6982e-10 (chem.3.0) | 1.7954e-6 (ace.Z38.y) | 2.0807e-9 (theta_tm) |
| F | 1.9668e-9 (joint.sender) | 1.2725e-5 (order.sender) | 7.7894e-8 (M_mix1) |
| S | 8.0671e-11 (chem.1.0) | 5.7031e-6 (ace.Z8.y) | -1.1833e-9 (theta_tm) |

The [separate native production MD receipt](../../tools/loup_f_md/README.md) for the same 32-update EMA reports matching STO-40 graph and eager step output, both nominal and contact controls on both real cells, and a 39-atom sanitizer check. Its worst FP32 versus FP64 force RMSE and stress discrepancy were 4.181e-7 eV/Å and 1.936e-8 eV/Å³ respectively. Source release: `fee3e1710f0a0b93d675ed01684cba9a33a3aaca`.

## What this checks

The executable [ace_check.cu](../../tools/loup_f3r_screen/ace_check.cu) reads an archived G-42 V42 initialization, its V44 identity lift and a nonzero short-fit V44 EMA. No random parameters enter an evaluation. It uses MatPES geometry only; no file label is a target. This checks differentiation and activation, not accuracy or trajectory stability. The [ACE construction](https://doi.org/10.1103/PhysRevB.99.014104) motivates the products; the eight contractions and normalization here are specific to V44.

1. Growth preserves reference energies, species and head order, the V42 weights and standardization, with the new shared mixer zero. Compare FP64 residual energy, all forces and all six cell derivatives separately. Require a zero adjoint for the new element rows and a nonzero shared mixer adjoint for each of E, F and S.
2. Reconstruct the 16 × 8 products in host FP64 from the raw device densities. Use full symmetric 3 × 3 matrices with xy, xz, yz divided by √2, rather than the kernel's five-coordinate algebra. Normalize x, y, Q and R separately by √(1/16 + squared norm). With M = STF((QR + RQ)/2), check the eight fields x·y, Q:R, x·Qy, x·Ry, M:Q, M:R, (Qx)·(Ry) and M:M after multiplying by 1 + s/√(1 + s²) from the ten scalar channels.
3. Zero only the 128 × 80 shared mixer, then separately its rows for quartic indices 6 and 7. Compare each change to the Cartesian projection into the saved pre-joint input. Require peak field and input errors below 1e-11 and peak input and force changes above 1e-10 in each intervention. Keep all other weights, gains and statistics fixed.
4. Exercise an asymmetric seven-site triclinic cell with periodic self-images, four active species and an odd final half-warp. Run it and the first STO-40 and Si12O4 frames both unmodified and with the nearest distinct pair moved to 0.8 Å. Test Newton balance, reflection, proper rotation, reversal of atom order with a periodic shift, and all six affine derivatives under simultaneous deformation of positions and lattice. Check every force coordinate of the odd fixture and the strongest learned component on each real frame. E0 is constant; separate the learned and ZBL energy differences so the core cannot hide a missing branch. The learned force and cell derivative error is divided by max(1e-6, |FD|), the core error by max(1, |FD|); each must be below 1e-6. Net force norm must be below 1e-13, covariance errors below 1e-12 for energy and force and 1e-11 for the cell derivative.
5. On the odd fixture in both conditions, seed separate squared E, F and stress losses with fixed residuals, weights 1, 20 and 100 and force-site denominator 12. Differentiate through the complete energy model, not just the ACE kernel. For each of the five roles of each active element and each of the eight shared field families, require a nonzero gradient in every rank for each loss. Check two deterministic, gradient-independent unit directions per block. Also probe the upstream radial, two-ended chemical and order coefficients, V42 site exchange, W1 and P14 contractions. Parameter finite differences use fourth-order central Richardson at h = 1e-3 and h/2. Evaluate differences of squares before summation. Require |AD − FD| / max(1e-4, |FD|) < 1e-6. For FP32 gradients require ‖g32 − g64‖₂ ≤ 5e-4 ‖g64‖₂ + 1e-7 per block and loss. Report the mean of (g32 − g64) sign(g64) alongside relative L2.

## Reproduction

18 December 2026, 13:37 CET. Compiled on murphy with NVCC 13.2.86, host /usr/bin/g++ 11.4.0 and sm_89. Offline product kernel register counts (forward/reverse) were 40/64 FP32, 64/128 dual FP32, 56/126 FP64 and 128/254 dual FP64; no stack, local storage or LDL/STL in those kernels. Murphy had an existing GPU process, so execution used the handed-off **leeloo** RTX 4000 Ada Generation (driver 595.99.02) exclusively: empty PID list, two idle samples, 2 MiB in use. The probe exercises native training paths; production MD graph/eager and sanitizer checks are separate release requirements.

From the matched source root in a fresh directory under the workstation home, with HOME and TMPDIR pointing to owned scratch:

```bash
set -euo pipefail
C=/mnt/homes/zwingel
TC=$C/benchmark-loup-20261112/prefix/toolchain
export NVCC_CCBIN=/usr/bin/g++ LD_LIBRARY_PATH=$TC/lib LC_ALL=C PYTHONDONTWRITEBYTECODE=1
"$TC/bin/nvcc" -O3 -std=c++17 -arch=sm_89 --expt-relaxed-constexpr -Iinclude -Isrc \
  -DLOUPF_F64 tools/loup_f3r_screen/ace_check.cu -ldl -o check-b
source "$C/loup-f-experts/exp1/guard_idle.sh"
loupf_scale_setup "$PWD/gate-b"
export LOUP_CACHE_DIR=$LOUPF_SCRATCH/plan
mkdir "$LOUP_CACHE_DIR"
guard_idle_once || exit 75
python3 "$C/loupmd-s140-20261119/gpu_guard.py" ./check-b \
  "$C/loup-f3r-curated-e24/runs/G-42/epoch-0.loupf" \
  "$C/loup-f3r-kernel/backbone44/qa/B/epoch-0.loupf" \
  "$C/loup-f3r-kernel/backbone44/qa/B/final.loupf" \
  "$C/loup-f-experts/exp1/sto-40.xyz" "$C/loup-f-tensor/sy1/panel/Si12O4.xyz"
```

Inputs below are relative to the workstation home. The executable, source snapshot, compiler census and gate log are under `loup-f3r-check/ace-58c7b499fc/`. SHA-256:

```text
70806a7bbd28897686dcc05c545ced6c40eb7d7a36b9cd8b1ceaf6f0ce78e924  loup-f3r-curated-e24/runs/G-42/epoch-0.loupf
0e9fbe418c15873b4eacbde61ed8df6dcbf88d037e8c5a612fd548308ac8c939  loup-f3r-kernel/backbone44/qa/B/epoch-0.loupf
2d3bc721c496f1c147e7fab59bb67947127fb9891aee28bf7bf15bb3222c2de8  loup-f3r-kernel/backbone44/qa/B/final.loupf
c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451  loup-f-experts/exp1/sto-40.xyz
aa61b2446b117c86dcea7107756dd76b8ea43df8d2798d66810219976b81dfbf  loup-f-tensor/sy1/panel/Si12O4.xyz
7656e94c1e2c98091912f40f23d14e2a57336a0342c22075a496dd59f53213a1  tools/loup_f_gate1/ace.cuh
4a0a9d4cb5b171253c021f10fced1b6f9e21efa753490efda40621b1cfad3f50  tools/loup_f_gate1/ace_mix.cuh
58c7b499fcc09ad89124c00e865c0458e5ddf90924c29ac3cd8fa027b3ea866a  tools/loup_f_gate1/loup_f_model.cuh
e8c6a7e8c7faa1c2bae4727d56052f6a958c4286aa8de12c4360ede2fc856112  tools/loup_f_gate1/site_joint.cuh
3e699d68544f6ae88e26d25773cbceea11c99040f9ccba61c24caf801c35d61f  tools/loup_f3r_screen/ace_check.cu
75050a44fc8d8c3de1d434ed57dea0edc93fd3037a16aab04cf191a7a58836a4  check-b
f142583377561489917af66c4d66e7c6cbf829842aab00e180a4e3f7a4cfde76  evidence/gate-b.log
```
