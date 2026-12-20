# V48 · independent FACTO-S reconstruction checks

**Final result: PASS on sm86 and sm89, both C and P, without changing the original gates.** The initial failure and its diagnosis are retained below.

The subject is our five-block **reconstruction** of [Liu et al., §2.1, §4.1 and Table A1](https://arxiv.org/abs/2611.03276v2), not parity with an official release. Two trained, two-head EMAs (C and P) are frozen for every comparison below, including the arithmetic change. This tests derivatives and numerical behavior, not fit quality, throughput, generalization, or MD stability. No predictions or weights are distributed here.

## Independent tests

- [`facto_oracle.cuh`](../../tools/loup_f3r_screen/facto_oracle.cuh) uses the declared R31 element inputs but decodes the flat weight layout independently. The FP64 host computation enumerates periodic images via reciprocal bounds, evaluates the two smooth cutoffs as Bernstein tails and uses real integral-normalized associated Legendre functions. It computes attention *without* factoring query and key gates outside the edge sum, uses the two per-degree channel matrices independently, and evaluates the isolated reference analytically. Production instead uses shared reciprocal-pair projections, factored attention and isolated dummy rows.
- [`facto_check.cu`](../../tools/loup_f3r_screen/facto_check.cu) compares energy-only and force-enabled forward calls, all post-block scalars, `x`, normalized scalars, signed tensors, normalized tensors and feedback dots **before** the reverse pass. Each tensor channel denominator is `sqrt(mean(h²) + mean_m(T²) + 1e-8)`, with channelwise gains. Removing the scalar term in the host tensor denominator changes the asymmetric fixture energy by 44.60/48.07 eV (C nominal/contact) and 9.97/8.67 eV (P). These are interventions, not accuracy metrics.
- The conventional real harmonic gauge is ordered `m = −l,…,l`, negative `m` sine, positive `m` cosine, no Condon–Shortley phase. The addition theorem sets the norm to `(2l+1)/(4π)`. In a central O plus octahedral shell of six identical Si atoms 2 Å away, the odd orders and quadrupole must vanish at the center; degree four need not. Center peaks for degree four were 0.4811 (C) and 1.0355 (P). Each separate zero-ξ intervention zeros its own degree exactly in every block while the others remain active. Across the four angular degrees, two fixtures and both checkpoints the smallest peak changes were 0.1879 eV/Å in force and 0.4918 eV in virial.
- The seven-site asymmetric periodic cell contains nonzero self-images; the other fixtures are STO-40 and Si12O4. Each is tested at nominal geometry and 0.8 Å minimum contact. All Cartesian force components are differenced on the seven-site fixture, the strongest on each material. The six homogeneous strains deform both Cartesian positions and lattice vectors; simple shear carries no extra factor two. Richardson differences compare the learned and fixed pair energies separately. Additional tests cover proper and improper transforms, atom permutation plus a periodic image shift, zero net force, cell doubling and the 1 Å / 6 Å cutoff joins. One-sided fourth-order formulas at 0.0005 Å and half-step are extrapolated separately from each side. The fixed MatGL-inspired pair prior uses the C² quintic, distinct from the learned C³ envelope.
- On a single O, Si, Ti or Sr in either head, the learned energy equals δ, forces and virial vanish and **only δ** receives the predicted energy-loss gradient. On a nonempty graph there is no tensor feedback in the first block (`T=0`) and no injection in the last (no later consumer). The last additive B bias is present but cancels exactly in `h⁵−h⁵_iso`; a separate finite perturbation checks the gauge. δ has no F/S gradient. Absent descriptor rows, unused species and the other head have zero gradient. None of these structural zeros is counted as a live-channel pass.
- The 4,255,308 coefficients are partitioned exactly once. Each head exercises 433 live blocks, separating Q, K, V, A, B and each degree's injection, gains, U, V and feedback, tiling dense matrices up to 128×128. There are 9,156 unused coefficients per fixture and 384 final B gauge coefficients. For each recipe the checker uses 5,148 directional comparisons (two directions per nonscalar block, one per scalar; E/F/S separately) and 2,582 live FP32 block comparisons. C uses squared errors with weights 1/20/100 and fixed 12-site force normalization. P uses 20/20/5 energy MAE per atom, mean force-vector norm and virial MAE per atom. The independent loss differences exclude the fixed core and E0. Scaled FD error must be below `1e-6` with denominator `max(1e-4, |FD|)`. The FP32 threshold is `||Δg||₂ ≤ 5e-4 ||g64||₂ + 1e-7`.
- Heterogeneous packed batches include the same geometry in both heads, a short-contact cluster and an isolated atom. Reverse order, change masks, zero a weight, then replay after poisoning scalar, tensor and gradient memory. Compare with eager execution and appropriately reweighted separate frames. Rectangular GEMMs also exercise the packed and noncontiguous primal/tangent and adjoint orders.

## Initial failure and cause

The original paired build on murphy **failed** one of 5,164 live precision checks. C, head 1, oxygen scale, stress-only seed at 0.8 Å: `g64 = 9.16153915741e-4`, `g32−g64 = −1.36138550272e-6` versus `5.58076957871e-7` allowed. Its FP64 directional difference agreed to `6.52e-11` scaled. All 10,296 directional comparisons passed. The full failure log was retained (`fa119fcd5aba3e015fdb3a5217694057ddcb6e31de384763cbb162a217650f83`).

A separate single-case diagnosis on leeloo reproduced the miss. The λ contraction had `Σ|w·dh| / |Σ w·dh| ≈ 1245` (absolute values taken before summation). Replacing **only** the stress direction by the FP64 direction reduced the FP32 error to `+4.865e-9`; injecting the FP32 direction into FP64 gave `−1.376e-6`. FP64 on rounded displacements and parameters gave `−1.781e-7`. Summing the FP32 edge derivatives in FP64 still left `−1.118e-6`. The host double dot on the same FP32 hidden tangents corrected the result by only `−3.82e-9`. The dominant error entered through the predicted virial used to seed the loss, not the final readout reduction. Diagnostic log SHA-256: `3863f967d3c835c1cded91d29733a3fd42a49ea8a01764a90c4cf30a289fb442`.

## Final independent acceptance

Native release `7e80c7090b4e51cfbcd0f86d1a8fc02f5ada2bb1` (source archive `b289bb661e84aa652bcbd3dcb1cbad2d2667151b974fb494a4cd61798d074490`). The final arithmetic uses four 96-row partial products for the 384-input Q/K/V projection with FP64 combination, plus higher-precision radial, RMS and virial operations. The isolated reference and learned parameter layout did not change.

Each GPU ran the same 10,296 directional comparisons and 5,164 live precision comparisons. The C oxygen-scale stress error is now `−3.17372897e-7` (sm86) and `−9.10615111e-8` (sm89). Neither the stress labels nor the `5.58077e-7` limit changed.

| GPU and recipe | Max scaled parameter FD (E / F / S) | Max FP32 relative L2 (E / F / S) |
|---|---|---|
| sm86 C | 8.861e-9 / 1.454e-7 / 3.764e-9 | 4.451e-6 / 2.423e-5 / 3.464e-4 |
| sm86 P | 2.883e-7 / 7.131e-7 / 5.772e-8 | 1.142e-6 / 7.411e-5 / 1.996e-6 |
| sm89 C | 1.046e-8 / 1.454e-7 / 3.764e-9 | 2.454e-6 / 6.856e-5 / 9.940e-5 |
| sm89 P | 2.386e-7 / 7.131e-7 / 5.772e-8 | 1.125e-6 / 6.354e-5 / 1.671e-6 |

| Maximum across both architectures | C | P |
|---|---:|---:|
| Host energy discrepancy (including forward-only) | 2.274e-13 | 2.274e-13 |
| `x` / raw tensor / normalized tensor | 2.558e-13 / 1.454e-13 / 2.931e-14 | 6.395e-14 / 6.242e-14 / 3.426e-14 |
| Scaled force / strain derivative discrepancy | 7.834e-10 / 2.235e-8 | 5.661e-11 / 1.888e-9 |
| Scaled fixed core derivative discrepancy | 4.377e-9 | 4.377e-9 |
| One-sided cutoff force absolute discrepancy | 6.396e-10 | 5.048e-10 |
| Symmetry maximum over E / F / W | 1.279e-13 | 1.563e-13 |
| Isolated non-δ gradient leakage | 9.464e-18 | 8.637e-19 |
| Packed vs separate gradient | 4.263e-14 | 1.819e-12 |
| Poisoned graph vs eager gradient | 1.954e-14 | 2.842e-14 |

## Frozen matched virial panel

[`facto_virial.cu`](../../tools/loup_f3r_screen/facto_virial.cu) compares FP32 to FP64 for the **learned** virial under each build's own forward pass. Both builds use the same trained weights. The 120 cases are the Cartesian product of C/P, both heads, three geometries, nominal/contact, and five presentations: identity, two oblique proper rotations, reflection, and atom reversal with periodic image shift. Each case contributes six equally weighted Voigt components. The geometric presentations exercise arithmetic and covariance; they are not independent samples of new materials.

| Metric, paired → final | trillian RTX A4000 (sm86) | leto RTX 4000 Ada (sm89) |
|---|---:|---:|
| Pooled W RMS, µeV | 20.0108 → 11.0511 | 18.9118 → 11.3568 |
| Pooled W peak, µeV | 105.708 → 68.8124 | 94.4949 → 68.8124 |
| Pooled stress RMS, eV/Å³ | 5.89726e-8 → 2.83829e-8 | 5.61019e-8 → 2.87697e-8 |
| Mean `(W32−W64) sign(W64)`, µeV | +1.815 → +3.052 | −1.321 → +3.800 |
| C W RMS, µeV | 20.8169 → 14.5459 | 19.7060 → 14.6796 |
| P W RMS, µeV | 19.1709 → 5.7161 | 18.0827 → 6.5163 |
| Nominal W RMS, µeV | 21.0515 → 12.7058 | 21.4092 → 12.1289 |
| Contact W RMS, µeV | 18.9130 → 9.1005 | 16.0300 → 10.5282 |
| Asymmetric W RMS, µeV | 7.6839 → 2.8485 | 7.2655 → 2.8243 |
| STO W RMS, µeV | 32.1451 → 18.2660 | 30.0628 → 18.8995 |
| Si12O4 W RMS, µeV | 10.4379 → 4.9621 | 10.7893 → 4.6648 |

The pooled W RMS dropped **44.77% / 39.95%** (sm86/sm89). Each geometry, head, recipe, contact and orientation group improved when pooled separately. Not every case improved: 106/120 and 111/120 did. **Mean signed bias increased in absolute value** on both GPUs. Maximum FP64 virial covariance error on either build was `2.274e-13` eV. This comparison concerns the complete arithmetic change; it does not isolate a speed or accuracy benefit of any one kernel.

## Reproduction and immutable receipts

NVCC 13.2.86, driver 595.99.02. On 20 December 2026 CET both workstations passed three observations 10 seconds apart and three more inside `gpu_guard.py`, with `guard_idle_once` immediately before admission. Zero apps and utilization, memory reservation below 512 MiB, at least 16 GiB system memory available. Windows: 19:53:33–19:54:15 (leto), 19:58:03–19:58:45 (trillian). An earlier busy leeloo admission and a later busy murphy diagnostic admission each returned 75 without launching. Fresh releases were independently authorized.

Build from the repository root, setting `arch` to `sm_86` or `sm_89`. Run only inside the approved workstation guard. Use the same `facto_virial.cu` on both source pins; `facto_check` is the acceptance gate.

```sh
flags="-std=c++17 -arch=$arch --default-stream per-thread --expt-relaxed-constexpr -Iinclude -Isrc -DLOUPF_F64"
nvcc -O2 $flags tools/loup_f3r_screen/facto_virial.cu -lcublas -ldl -o facto_virial
nvcc -O3 $flags tools/loup_f3r_screen/facto_check.cu -lcublas -ldl -o facto_check
./facto_virial C/final.loupf P/final.loupf sto-40.xyz Si12O4.xyz
./facto_check C/epoch-0.loupf C/final.loupf P/final.loupf sto-40.xyz Si12O4.xyz
```

| Artifact | SHA-256 |
|---|---|
| Native base | `11609b198598548fef2357c5f499293cc682405860fa9dc3ab242bcece83497a` |
| Candidate overlay | `2f13f5fa07d770993705f9d4b95651db72b59ca82b1418df287e7802d7f43972` |
| Standalone MD check overlay | `e26952bc0c290aeb16d4869c68fcea10f664b9018126731042fb909ab7d49a0e` |
| Paired overlay (old) | `d9586de596d128a8ebd24949060efc9f388f6166bde6efad7bff0091567802ad` |
| Additional stable overlay | `43a9fcf6d8a334ce7db4eefffa93a5aed3a6df918b2c528f2aad19b03f4ad305` |
| Additional precision overlay (final) | `e38cff2a1b4534789ff198348f6d0753954c1b16bf3ccb3a6178b379df525533` |
| Common epoch zero | `e79c8fb1ce4d1833eae1ef5739bf5e500a939d5d3b35af140d4b8ae52352d279` |
| C 40-step EMA | `1ce82bd0a392a27b4be9ac4d94ca4cab5956bbfb0ba67979db3470174735599a` |
| P 40-step EMA | `b672f4a50af3fef5770f87d8d64c110c7d6f2e4f9e09b81d4ac4ab0328660a8c` |
| STO-40 | `c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451` |
| Si12O4 | `aa61b2446b117c86dcea7107756dd76b8ea43df8d2798d66810219976b81dfbf` |
| sm86 paired panel | `e26ef2dc72b458a6bc93f56ada2140892b1d1cc6c1f44e06ed2bde9ca11961e3` |
| sm86 final panel | `c9d0bc5bb74cf1917e32c2a57f814527e21a5d171cd8ed6251d9d2689bf33064` |
| sm86 full gate | `16e9dcf4f51e1ac4e0a9f24e0000cabf7d79a9e8d2792d9e059e7285174e0cea` |
| sm89 paired panel | `9b83e182c1dab950a8ed50de84a13a868dd065864e3418576e59c044315a1a3d` |
| sm89 final panel | `402b5460aff0545539367a261dc1d8fa105477a0b2a8e906f0e05238cd3a4677` |
| sm89 full gate | `bef8c5a1ec8c034343c4f440de5030673ba98bc46bdd68c483ce16a2aeef7988` |
