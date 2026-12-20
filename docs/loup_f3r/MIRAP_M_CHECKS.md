# V47 · independent MIRAP-M numerical acceptance

**PASS — both 40-step EMAs, C and P.** This is a derivative and isolation check, not an E24 fit, an accuracy result or a dynamics qualification. It uses the two-head, 83-element implementation of [MIRAP, supplement S1 and Table S2](https://arxiv.org/pdf/2612.16718). No external labels are compared for the geometry probes. Energy offsets are excluded from differences; the fixed core is checked separately.

## What was compared

- [`mirap_m_oracle.cuh`](../../tools/loup_f3r_screen/mirap_m_oracle.cuh) evaluates periodic neighbors, real harmonics, unfused sender conditioning, 393 raw invariants and all eight experts on the host. It shares the previous S oracle's scalar helpers, not the CUDA contractions or the production merged expert weights. Degree-four triple products have degree at most 12. Comparing independent angular grids (7 × 13 and 10 × 21, also checked offline against 14 × 32) gave 402 nonzero terms and a maximum coefficient discrepancy of `9.15934e-16`.
- [`mirap_m_check.cu`](../../tools/loup_f3r_screen/mirap_m_check.cu) compares native FP64 against that energy and its position and six homogeneous-strain derivatives. It covers the asymmetric seven-site periodic fixture, STO-40 and Si12O4 at nominal geometry and 0.8 Å contact. All Cartesian components on the asymmetric fixture and the strongest component on each material are checked. Proper and improper transformations, permutation/image changes, net force and periodic duplication are separate controls.
- Parameter differences use native **forward** observables and independent host residual arithmetic, not a second invocation of reverse. C uses squared errors with weights 1/20/100 and fixed 12-site force normalization. P uses 20/20/5 energy MAE per atom, mean force-vector norm and virial MAE per atom. Both use a separate seed for each channel. Two directions per active block and Richardson differences at `h=1e-3` and half-step test the gradient, including mixed force and strain derivatives. The relative test uses `max(1e-4, |FD|)` and a `1e-6` limit. The FP32 block error must satisfy `||Δg||₂ < 5e-4 ||g64||₂ + 1e-7`.
- Each recipe exercises **200 active blocks** on each of two fixtures (nominal/head 0, contact/head 1), including species FiLM and low modes, M1–4/V1–4, gate and embedding weights, both 128-column slabs in all experts, and live head/species readouts. W1 descriptor rows split 99/98/98/98, plus 32 embedding rows. Of 1,530,094 coefficients, the other 125,994 per fixture had exactly zero gradient. That is 2,400 directional tests and 1,200 FP32 block comparisons per recipe.

## Measured maxima

Absolute differences unless marked **scaled** (finite difference denominator with floor) or **relative L2**. The signed column preserves the sign of the largest-magnitude `signed` statistic reported by the per-block FP32 check.

| Recipe / seed | Scaled parameter FD | M4/V4 only | FP32 relative L2 | Signed |
|---|---:|---:|---:|---:|
| C / E | 7.85978524425e-10 | 8.84048870994e-12 | 1.36176170456e-6 | +1.88418394607e-8 |
| C / F | 3.16288160484e-8 | 3.55938045831e-11 | 2.78584370434e-5 | −8.20861926246e-6 |
| C / S | 8.22677192482e-10 | 1.03395487071e-11 | 8.68155921423e-6 | −2.62528048658e-8 |
| P / E | 4.24855091788e-8 | 1.45691516047e-11 | 7.90339241917e-7 | −8.42393529742e-7 |
| P / F | 7.41069846335e-8 | 8.84385493483e-11 | 1.75431586909e-5 | −4.41388446941e-5 |
| P / S | 2.2631156118e-8 | 2.48956606547e-11 | 1.41158610266e-6 | −1.31790145967e-7 |

| Independent control | C | P |
|---|---:|---:|
| Degree-four moment | 1.01862962509e-14 | 1.07691633389e-14 |
| Raw descriptor | 9.76996261670e-15 | 1.15463194561e-14 |
| Expert probabilities | 8.32667268469e-17 | 1.66533453694e-16 |
| Learned energy | 7.10542735760e-15 | 2.84217094304e-14 |
| Learned force, scaled | 7.41447302746e-11 | 7.28329293908e-9 |
| Learned strain, scaled | 1.76176510769e-9 | 1.79624817541e-8 |
| Core derivative, scaled | 5.29544456895e-10 | 5.29544456895e-10 |
| Symmetry, max over E/F/W | 1.15463194561e-14 | 1.42108547152e-14 |
| Net force norm | 3.89686700126e-15 | 3.76822190084e-15 |
| Periodic duplication, max over E/F/W | 6.21724893790e-15 | 2.22044604925e-15 |
| Cutoff force vs one-sided host slopes | 1.38733382421e-12 | 1.82691535511e-12 |
| Packed vs separate gradient | 8.88178419700e-15 | 7.81597009336e-14 |
| Poisoned graph vs eager gradient | 1.06581410364e-14 | 5.68434188608e-14 |

The cutoff scan uses a moving Si, an O center and an off-axis Ti neighbor; it probes both sides and the boundary at 5 and 6 Å. Si angular channels vanished at and beyond 5 Å while radial force persisted, then force vanished exactly at and beyond 6 Å. The graph replays four frames including a single isolated atom, then reverses frame order and changes masks and weights with a zero-weight neighbor. The merged buffers and gradient are poisoned before replay. Both the packed and graph comparisons gave identical gate probabilities to their respective controls.

## Evidence the added paths are live

The epoch-zero readouts were zero and expert matrices identical. After training, the smallest pairwise maximum coefficient gap between experts was `0.0338075994514 / 0.0273874104023` (C, W1/W2) and `0.0413597431034 / 0.0407268945128` (P). Rearranging positions without changing composition left probabilities identical but shifted energy by `0.467803782973 / 0.343424878768` eV (C/P). Changing composition shifted probabilities by up to `0.120559947027 / 0.0855116437685`.

Setting **only M4 to −I** cancels the degree-four residual mix exactly. All seven affected groups (`134`, `224`, `244`, `334`, `444`, diagonal degree-four power, same-channel `134`) were live beforehand. All 70 affected raw channels became exactly zero, and all 323 others were unchanged. This is a raw descriptor intervention, not zeroing the corresponding normalized readout rows. The independent host oracle also checks the cut model before restoring the original weights.

| Recipe / fixture | Absolute ΔE (eV) | Peak ΔF (eV/Å) | Peak ΔW (eV) |
|---|---:|---:|---:|
| C / nominal | 0.186164353412 | 0.326284829635 | 0.22017062507 |
| C / contact | 0.347035987607 | 1.65754041379 | 3.45846792859 |
| P / nominal | 0.0888009155044 | 0.428520884367 | 1.08707634454 |
| P / contact | 0.669892803583 | 2.33361315172 | 3.53345825769 |

## Replay and provenance

Native source release `3d548451a94f33ac45ee67874d8cc16ebf0770e9`; the measured build used the base and overlay pinned below. Build from repository root with NVCC 13.2.86. Run the second command **only inside an authorized fresh idle guard and active `gpu_guard.py`** with the files below. The checker has no training mode.

```sh
nvcc -O3 -std=c++17 -arch=sm_89 --default-stream per-thread --expt-relaxed-constexpr -Iinclude -Isrc -DLOUPF_F64 tools/loup_f3r_screen/mirap_m_check.cu -ldl -o mirap_m_check
./mirap_m_check C/epoch-0.loupf C/final.loupf P/final.loupf sto-40.xyz Si12O4.xyz
```

20 December 2026 CET, leto RTX 4000 Ada, driver 595.99.02. Three 10-second-spaced observations from 17:34:49, fresh guard at 17:35:11, checked again inside at 17:35:12: no compute PID, 0% utilization, 2 MiB used and 20,010 MiB free. Public M, public S replay and trained M ran serially in one guarded group, all exit 0. Offline disassembly found no MMA instructions. These were non-timing checks.

| Artifact | SHA-256 |
|---|---|
| Staged native base | `f4670a80deb0c23f3e95caae2272adfe5d18cc254bf44da60642f24042411a85` |
| Native overlay | `6bf09109a8cf79b16c6a58a24b83eee5dd2f37ff2b97fe557526a7d083aa5d31` |
| Check binary | `b16a8e77bf7ecf6e1a28a82669d2de5faf8dabdc226df6735fd99b85fd7df1b9` |
| C epoch zero | `c24e8d8d14b25f8cbf129f0b8e1caeb18f8dfd352b29f955a81725a9f0e0efc2` |
| C final | `3d36b05d49641003c1aefbac45f37012171519439ad0eab14f6b29ece993b59e` |
| P final | `5c3704214e5b28d0895691d1d8addfbae7f542478db62ec91ec457c9c076f79d` |
| STO | `c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451` |
| Si12O4 | `aa61b2446b117c86dcea7107756dd76b8ea43df8d2798d66810219976b81dfbf` |
| `trained_M.out` | `15b88598d9445ce1c5034a41157f7051871650bf52581f320614718f5096e7be` |
