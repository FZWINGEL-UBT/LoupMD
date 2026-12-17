# V43 angular transport after 24 epochs

**48/48 scans passed** on the three fresh B0/P/Q triplets (seeds 42–44). The five-site open chain and the seven-site paired ends both show a signed torsion in every Q fit. **The sign is not consistent across seeds.** This is a test of directional dependence, not evidence that these forces are correct for STO, a DFT comparison, or a numerical or dynamics qualification of the checkpoints.

The [original fixed probe](ANGULAR_TWIST.md) was replayed without rebuilding or changing any thresholds, inputs other than weights, or ablation masks. B0 is V35, P is V42 and Q is V43. All use EMA, MatPES, FP64. Each of 48 scans has 24 points (0° to 345° by 15°) and 246 evaluations including the auxiliary checks.

* B0, V42, and Q with zero gains are null at both sizes. Removing Q→Q before normalization or keeping only vector→vector also eliminates the seven-site response. Across these nulls the largest energy span was 1.42109e-14 eV and peak absolute torque 8.88178e-16 eV/rad. V42's packet still responds to the separate length intervention (minimum change 3.84217e-4).
* Worst analytic versus FD torque error was 4.75871e-12 eV/rad; worst left/right imbalance 8.88178e-16 eV/rad. Maximum covariance errors were 2.48690e-14 eV and 1.15463e-14 eV/Å. Reflection, opposite-end motion, co-rotation, lattice shift, half-turn symmetry where applicable and both edge-list checks passed. The paired response disappears under the direct Q→Q cut despite other allowed directions of transport.

## Signed and absolute responses

Span and discrete cosine coefficients c1 and c2 are in eV. Peak is maximum absolute right torque. τ45 is the signed right torque at +45° about +x. ΔτA and ΔτE are changes on the fixed end when the other end moves from −45° to +45°. Torques in eV/rad. Rank labels refer to the learned copies, not angular momentum.

| Seed | EMA or intervention | Sites | Span | Peak | τ45 | c1 | c2 | ΔτA | ΔτE |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | B0 | 5 | 3.55271e-15 | 2.22045e-16 | -2.22045e-16 | -3.80070e-16 | 5.52454e-16 | 0 | 0 |
| 42 | B0 | 7 | 3.55271e-15 | 4.44089e-16 | -4.44089e-16 | 8.70165e-16 | -7.40149e-16 | 0 | 0 |
| 42 | V42 | 5 | 7.10543e-15 | 2.22045e-16 | 0 | 5.57676e-16 | 1.32164e-15 | 0 | 0 |
| 42 | V42 | 7 | 3.55271e-15 | 8.88178e-16 | 4.44089e-16 | -9.46791e-16 | 4.83754e-16 | 0 | 0 |
| 42 | V43 | 5 | 7.45941e-6 | 3.72971e-6 | 2.74131e-6 | 3.72971e-6 | 5.20066e-8 | -5.48262e-6 | -5.48262e-6 |
| 42 | V43 | 7 | 1.97807e-8 | 1.97807e-8 | -1.97807e-8 | -6.18992e-16 | -9.89035e-9 | 3.95614e-8 | 3.95614e-8 |
| 42 | gains_zero | 5 | 0 | 2.22045e-16 | 2.22045e-16 | 0 | 0 | 0 | 0 |
| 42 | gains_zero | 7 | 3.55271e-15 | 8.88178e-16 | 0 | 9.46791e-16 | -4.83754e-16 | 0 | 0 |
| 42 | rank0_only | 5 | 3.54569e-7 | 1.81950e-7 | 1.03947e-7 | 1.77285e-7 | -1.07062e-8 | -2.07893e-7 | -2.07893e-7 |
| 42 | rank0_only | 7 | 2.48663e-8 | 2.48662e-8 | -2.48662e-8 | 1.76774e-15 | -1.24331e-8 | 4.97325e-8 | 4.97325e-8 |
| 42 | rank1_only | 5 | 4.55028e-6 | 2.29629e-6 | 1.80611e-6 | 2.27514e-6 | 9.86729e-8 | -3.61222e-6 | -3.61222e-6 |
| 42 | rank1_only | 7 | 4.03369e-8 | 4.03369e-8 | 4.03369e-8 | 7.98762e-16 | 2.01685e-8 | -8.06738e-8 | -8.06738e-8 |
| 42 | no_Q_to_Q | 5 | 5.76794e-6 | 2.88397e-6 | 2.03927e-6 | 2.88397e-6 | -3.75008e-12 | -4.07853e-6 | -4.07853e-6 |
| 42 | no_Q_to_Q | 7 | 0 | 4.44089e-16 | 0 | 0 | 0 | 0 | 0 |
| 42 | v_to_v_only | 5 | 2.15754e-7 | 1.07877e-7 | 7.62804e-8 | 1.07877e-7 | -9.13533e-15 | -1.52561e-7 | -1.52561e-7 |
| 42 | v_to_v_only | 7 | 0 | 8.88178e-16 | -8.88178e-16 | 0 | 0 | 0 | 0 |
| 43 | B0 | 5 | 3.55271e-15 | 2.22045e-16 | 0 | -2.09346e-16 | -7.93289e-17 | 0 | 0 |
| 43 | B0 | 7 | 3.55271e-15 | 4.44089e-16 | -4.44089e-16 | 9.46791e-16 | -4.83754e-16 | 0 | 0 |
| 43 | V42 | 5 | 0 | 2.22045e-16 | 0 | 0 | 0 | 0 | 0 |
| 43 | V42 | 7 | 0 | 4.44089e-16 | 0 | 0 | 0 | 0 | 0 |
| 43 | V43 | 5 | 1.16171e-7 | 1.09881e-7 | -7.95106e-8 | 2.14754e-8 | -4.73480e-8 | 1.59021e-7 | 1.59021e-7 |
| 43 | V43 | 7 | 2.70283e-7 | 2.70283e-7 | 2.70283e-7 | 1.02342e-15 | 1.35141e-7 | -5.40565e-7 | -5.40565e-7 |
| 43 | gains_zero | 5 | 0 | 2.22045e-16 | -2.22045e-16 | 0 | 0 | 0 | 0 |
| 43 | gains_zero | 7 | 3.55271e-15 | 4.44089e-16 | 0 | -3.62568e-32 | -5.92119e-16 | 0 | 0 |
| 43 | rank0_only | 5 | 2.62278e-6 | 1.37566e-6 | 1.14520e-6 | 1.31139e-6 | 1.08954e-7 | -2.29040e-6 | -2.29040e-6 |
| 43 | rank0_only | 7 | 2.42193e-7 | 2.42193e-7 | 2.42193e-7 | 7.98762e-16 | 1.21096e-7 | -4.84386e-7 | -4.84386e-7 |
| 43 | rank1_only | 5 | 9.12690e-6 | 4.69991e-6 | 3.81075e-6 | 4.56345e-6 | 2.91953e-7 | -7.62151e-6 | -7.62151e-6 |
| 43 | rank1_only | 7 | 1.58205e-6 | 1.58205e-6 | 1.58205e-6 | 1.81479e-15 | 7.91024e-7 | -3.16410e-6 | -3.16410e-6 |
| 43 | no_Q_to_Q | 5 | 4.76328e-6 | 2.38164e-6 | 1.68407e-6 | 2.38164e-6 | -2.32813e-12 | -3.36814e-6 | -3.36814e-6 |
| 43 | no_Q_to_Q | 7 | 0 | 4.44089e-16 | -4.44089e-16 | 0 | 0 | 0 | 0 |
| 43 | v_to_v_only | 5 | 2.13484e-5 | 1.06742e-5 | 7.54779e-6 | 1.06742e-5 | -7.65608e-12 | -1.50956e-5 | -1.50956e-5 |
| 43 | v_to_v_only | 7 | 0 | 4.44089e-16 | 0 | 0 | 0 | 0 | 0 |
| 44 | B0 | 5 | 0 | 2.22045e-16 | 0 | 0 | 0 | 0 | 0 |
| 44 | B0 | 7 | 1.42109e-14 | 4.44089e-16 | 0 | 3.78717e-15 | -1.34290e-15 | 0 | 0 |
| 44 | V42 | 5 | 0 | 3.33067e-16 | 0 | 0 | 0 | 0 | 0 |
| 44 | V42 | 7 | 0 | 4.44089e-16 | 0 | 0 | 0 | 0 | 0 |
| 44 | V43 | 5 | 2.41117e-5 | 1.20559e-5 | -8.28631e-6 | -1.20559e-5 | 1.19238e-7 | 1.65726e-5 | 1.65726e-5 |
| 44 | V43 | 7 | 6.44106e-9 | 6.44106e-9 | 6.44106e-9 | 2.85971e-16 | 3.22053e-9 | -1.28821e-8 | -1.28821e-8 |
| 44 | gains_zero | 5 | 0 | 2.22045e-16 | -2.22045e-16 | 0 | 0 | 0 | 0 |
| 44 | gains_zero | 7 | 0 | 4.44089e-16 | -4.44089e-16 | 0 | 0 | 0 | 0 |
| 44 | rank0_only | 5 | 7.18146e-5 | 3.59073e-5 | -2.53814e-5 | -3.59073e-5 | 4.45338e-9 | 5.07628e-5 | 5.07628e-5 |
| 44 | rank0_only | 7 | 1.28087e-7 | 1.28087e-7 | 1.28087e-7 | 1.02364e-23 | 6.40436e-8 | -2.56174e-7 | -2.56174e-7 |
| 44 | rank1_only | 5 | 1.03065e-5 | 5.15323e-6 | -3.29632e-6 | -5.15323e-6 | 1.73785e-7 | 6.59264e-6 | 6.59264e-6 |
| 44 | rank1_only | 7 | 1.96131e-7 | 1.96131e-7 | 1.96131e-7 | 1.59232e-23 | 9.80656e-8 | -3.92263e-7 | -3.92263e-7 |
| 44 | no_Q_to_Q | 5 | 3.88933e-5 | 1.94467e-5 | -1.37510e-5 | -1.94467e-5 | -7.65209e-11 | 2.75021e-5 | 2.75021e-5 |
| 44 | no_Q_to_Q | 7 | 3.55271e-15 | 4.44089e-16 | -4.44089e-16 | -9.46791e-16 | 4.83754e-16 | 0 | 0 |
| 44 | v_to_v_only | 5 | 5.22809e-7 | 2.61405e-7 | -1.84760e-7 | -2.61405e-7 | 4.02810e-11 | 3.69521e-7 | 3.69521e-7 |
| 44 | v_to_v_only | 7 | 7.10543e-15 | 4.44089e-16 | 0 | 1.02558e-15 | -7.50777e-16 | 0 | 0 |

## Message checks

The first four columns after seed give each copy’s largest update and discrepancy against the independent message calculation. The last four give full Q's central transverse signals as defined in the [protocol](ANGULAR_TWIST.md). Paired terminals cancel m1, leaving m2.

| Seed | Update 0 | Error 0 | Update 1 | Error 1 | 5 m1 | 5 m2 | 7 m1 | 7 m2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 6.47668e-3 | 3.08990e-17 | 2.05320e-2 | 2.00323e-17 | 2.26831e-4 | 5.14234e-6 | 0 | 7.13286e-6 |
| 43 | 9.65865e-3 | 3.05237e-17 | 9.85902e-3 | 1.47547e-17 | 4.04507e-4 | 5.05969e-5 | 0 | 9.13761e-5 |
| 44 | 1.23430e-2 | 3.06288e-17 | 5.48546e-3 | 9.61433e-18 | 6.46544e-4 | 5.35854e-7 | 0 | 8.81080e-8 |

## Replay and provenance

17 December 2026 CET, trillian, exclusive GPU guard. Engine fe1c4d6c62a9da08246b85798f6c6236d0ad9bad; probe commit 15e81e2e40. Use the original build and guard instructions; for each seed s run `./twist runs/B0-$s/final.loupf runs/P-$s/final.loupf runs/Q-$s/final.loupf`. Here `runs/` is under `loup-f3r-angular-e24/` and the executable and full point logs under `loup-f3r-check/twist-fe1c4d6c62/`, relative to the workstation home. Raw logs include total energy, ΔE, both torques and the finite difference for all 1,152 sampled points.

SHA-256:

```text
edb8782027597afacc70b0cdb201860dff6d8efdf392ef261926bc6696db2188  twist
8ee63f3820a0a72d3648b149f96352d5cd84559daf09ce2e01e55fc7ed78943d  tools/loup_f3r_screen/angular_twist.cu
2185da5f8c95cf7ef03002656942a51721fbd0a0ab3a644c21a4eb5408ed62ea  runs/B0-42/final.loupf
173a691d4e5b3bc19a919ebf672ae68224ec8f825f838cb68611bf9764b004df  runs/P-42/final.loupf
c3dd23bf33b61689a7f99853228734018e41dd747654dbe33dfae25f6a5abac0  runs/Q-42/final.loupf
c4f371c98d3c152ca6a1daa00543c9cb233533177436c65417c22bb1d22e05e9  evidence/e24-42.log
4705edddcaf317878a9453691ccccbda9e35f95fbb68b0d061989d4d561ab60a  runs/B0-43/final.loupf
df5cc32e52a98ab910aac15efce38e3655942b4dd34c158bf1cd4b4339a5b6a9  runs/P-43/final.loupf
b13b62bd53cec7df89dda945c725ebfeb4b4cea4ebcd30bdfa2038231738602d  runs/Q-43/final.loupf
1f5682329cbc1d47ffb92fcbdf5caabd8018448cc7d0d661c22951e22f8f7457  evidence/e24-43.log
9cd03eaaa8cfcfa1e7da3768173c9c69afb6425a133d39d5a0e15ab8a4d7237e  runs/B0-44/final.loupf
24c7acd9927d97b15fc2875c2b15d21de7c17b91aaf452364fa0a39b42803263  runs/P-44/final.loupf
d297f9d7608c84665bd89500b7b10029650419678e73ae705ead8cd18f691191  runs/Q-44/final.loupf
8b21a342268a1ca1d05453acb8fd55111932399de69e38443ce5f7986c4e2c6f  evidence/e24-44.log
```
