# Loup-F stability: shifted core, hot data and integration

## Finite-displacement curvature

Atsushi Togo's [PhononDB](https://github.com/atztogo/phonondb), NIMS MDR,
CC BY 4.0: [diamond Si, mp-149](https://mdr.nims.go.jp/datasets/634c64a4-2849-47ae-9011-f53d1cf6bcac),
[cubic STO, mp-5229](https://mdr.nims.go.jp/datasets/3befc128-a9c1-44cd-beab-54f3d23774a8),
[Im-3m silica, mp-639741](https://mdr.nims.go.jp/datasets/d7d8c1ee-ba99-4d54-8a9a-d849b067ab23).
**Development diagnostics**, not chemistry-disjoint, and the PBEsol
reference is not an exact functional match to either model head.

[Procedure](../../tools/loup_f_gate1/phonon_dev.py): regenerate the
ordered DFT supercells, apply the recorded 0.01 Å displacements, subtract
the model's own undisplaced force at the **same geometry**. Use the
recorded reference forces. Fit both using [Phonopy](https://phonopy.github.io/phonopy/phonopy-yaml.html)
2.48.0 traditional force constants and two acoustic-sum-rule symmetrization
iterations, without non-analytical corrections. Compare sorted signed
frequencies per commensurate q, not tracked dispersion branches.
Si / STO / SiO₂: 64/135/144 sites, 1/4/12 displacements and 32/27/2
q points (192/405/432 modes). See the reference-geometry residual force
too: several models are far from stationary on silica.

| Frequency RMSE (THz) | Si | STO | SiO₂ |
|---|---:|---:|---:|
| K5, 12 epochs, OMat head | 1.526 | 1.214 | 1.571 |
| Ordered, bp100 100, OMat head | 1.566 | 0.970 | 1.403 |
| V14, bp100 12, OMat head | 1.533 | 1.030 | 1.215 |
| V14, bp100 100, OMat head | 1.159 | 1.037 | 1.045 |
| V14, bp100 100, MatPES head | 1.334 | 1.184 | 1.639 |
| ILMlip OAM-M | 0.514 | 0.423 | 0.332 |
| DPA4C Plus | 0.446 | 0.442 | 0.256 |
| DPA4 Mini | 0.131 | 0.336 | 0.344 |
| GRACE-3L-OMAT-large | 0.124 | 0.219 | 0.180 |

[Short fits](phonon_dev.csv) · [scaling and head weighting](phonon_scale.csv)
· [ten released models](phonon_external.csv). These are measured accuracies,
not timing comparisons. Loup uses native MD evaluation; releases use their
reference CPU calculators. The long V14 OMat head remains too soft on Si
(mean −1.057 THz) and silica (−0.973 THz). It misses all three STO modes
below −0.5 THz and gives eight such modes on silica vs DFT zero. Improving
a Verlet peak by further reducing frequencies would move the model in the
wrong direction. Preserve the 1 fs gate and test independent DFT force
*differences* with their own functional head.

## Does smoothing the learned shells rescue 1 fs? No (17 Dec 2026)

Matched seed 42, original distribution, 12 epochs, ordered chemical matrix, P14, 12-site weighting. Change only `--cutoff-order 2` → `4`. Motivated by the smoothness diagnostics of [Fu et al.](https://arxiv.org/abs/2502.12147); this is a different envelope. C4 on **learned shells** is not a claim that the ZBL switch or the whole PES is C4. Changing the envelope also changes its shape. Use new fits, not a basis swap in an old checkpoint.

| Development force RMSE (meV/Å) | C2 | C4 | Paired change, 95% interval |
|---|---:|---:|---:|
| OMat24 general | 242.41 | 243.91 | +0.3 to +2.8 |
| Rare high-force endpoints | 404.74 | 399.61 | −10.7 to +0.0 |
| MatPES low | 183.50 | 184.87 | −2.9 to +6.0 |
| Upstream validation low | 146.39 | 145.47 | −5.7 to +3.4 |

[Component metrics](smooth42_force.csv) · [paired intervals, not across training seeds](smooth42_paired.csv) · [training exposure](smooth42_curves.csv) · [checkpoint selection and Verlet](smooth42_selection.csv) · [48 separate trajectories](smooth42_nve.csv).

At 10 ps, 1 fs, 0.02 meV/atom **peak** absolute excursion: small STO Verlet 1/3 → 0/3. SY4 passes 6/6 STO for each, but **0/6** each on unrelaxed Si₁₂O₄ (worst 0.05895 → 0.06395). MA4 and 4MN both pass all six Si starts for each fit at four/five fresh forces. Conservation alone doesn't validate this hot rearrangement. No rescue; keep C2 and do not scale C4.

[Whole NVE timing including rebuilds](matrix_ada_sy4.csv), trained K5 vs the earlier V14 seed 42, RTX 4000 Ada, same input, thermostat off, 1 fs, SY4, seed 42, both checkpoint orders, 250-step warmup. At 5,000 STO atoms 141.20 → 142.17 ns/atom-step, peak ≤0.000132 in all repeated 10 ps runs. At 1,080 atoms 222.22 → 223.67, 20 ps for sustained timing, **not** the 10 ps gate. Peak sampled total device usage 215,023,616 / 187,760,640 bytes respectively including context, not isolated model allocations. Each step samples the physical total energy. These repeats measure timing scatter, not independent velocity seeds. Not A100 results.

## Earlier specialist stability screens

**V4 + hot teacher data + replay is the strongest candidate for further study, not release.** Before replay, all-V4 improved held-out hot teacher forces in 6/6 pairs and QE forces in 4/6, but reached sub-ångström contacts in two heating runs. Replay avoided them in this screen at extra training cost and with worse median QE stress. Neither passed any velocity-Verlet peak gate.

[Final EMA fits and SHA256 lineage](stability_fits.csv) · [Compression scans](stability_scan.csv) · [Numerical checks and MD](stability_md.csv). The 72 primary fits (12 direct, 30 teacher and 30 QE) include [historical controls](SCALE_RESULTS.md). Six exploratory calibrations bring totals to 78 fits, 36 hot evaluations, 192 scan points and 126 MD/check records. Only final EMA validation metrics are used, never a best checkpoint or test set. E/F/S are RMSE in meV/atom, meV/Å per component and meV/Å³ over six stress components.

## Matched fits

Reg1, seeds 42/43/44, 32,768 train / 512 validation, 3,072 updates per direct fit. V3 is the legacy `--zbl 1`; V4 uses `--zbl 2`, subtracting the quadratic Taylor expansion of screened ZBL at its cutoff to give a C² join to zero. See the [trainer guide](../../tools/loup_f_gate1/README.md). Three-seed medians:

| Parent | V3 E/F/S | V4 E/F/S | Residual force scale V3 → V4 (eV/Å) |
|---|---|---|---|
| MatPES | 597.27 / 562.28 / 44.137 | 578.32 / 553.15 / 51.418 | 0.6737 → 0.6884 |
| OMat24 | 414.30 / 891.98 / 31.934 | 422.47 / 748.09 / 34.407 | 3.3501 → 2.0645 |

V4 reduced direct F in all six pairs but raised both median S values. The automatic scale uses **F − F_ZBL**. Changing the core changes residual normalization as well as the potential; transfer inherits the parent scale. This is not a fixed-scale comparison.

### SrTiO₃ specialists

Each parent/seed supplies the same 96 teacher updates (320 atoms; 16 frames × 24 epochs or 16+48 frames × 6 epochs, batch 4), then 465 QE updates (40 atoms; 60 frames × 31 epochs, batch 4). QE validation uses 60 frames. Hot train and validation each contain 12 real MH-1 OMat teacher frames per 2,000/3,000/4,000/5,000 K bin from disjoint trajectories (28 train, 12 held out). No hot train contact was below 1.44 Å. Hot F/S on all 30 QE finals are an **extrapolation proxy, not DFT**; the teacher energy reference differs, so no hot E comparison.

Medians over six parent/seed pairs. “Downstream” applies to both teacher and QE. `core_melt` switches a V3 parent to V4; `v4_melt` starts from the new V4 parent.

| Arm | Parent → downstream | Added hot | QE E | QE F | QE S | Hot F | Hot S |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | V3 → V3 | 0 | 0.450 | 28.810 | 1.7205 | 504.190 | 16.2015 |
| core | V3 → V4 | 0 | 0.480 | 31.105 | 1.5860 | 488.855 | 16.3800 |
| legacy_melt | V3 → V3 | 48 | 0.475 | 29.305 | 1.4295 | 462.410 | 13.2515 |
| core_melt | V3 → V4 | 48 | 0.545 | 31.850 | 1.6210 | 453.535 | 12.4555 |
| v4_melt | V4 → V4 | 48 | 0.460 | 28.190 | 1.2225 | 444.055 | 11.1315 |

- `v4_melt` minus baseline: median **paired** QE ΔE/F/S = +0.025 / −1.225 / −0.6075 (3/6, 4/6, 4/6 lower); hot ΔF/S = −69.255 / −6.9815 (6/6, 5/6 lower). QE ΔF by seed: MatPES −1.92, +4.09, −2.15; OMat24 +0.83, −3.07, −0.53.
- Holding V3 parents fixed, adding hot frames lowered proxy F in 6/6 with either downstream core. Switching downstream alone to V4 **worsened QE F in 6/6** both with and without hot frames. Switching the broad parent too (`v4_melt` vs `core_melt`) reduced QE F in 5/6 but hot F in only 3/6. The latter comparison also changes specialist GPU (sm_86 → sm_89).

## Primary physics checks

[Native MD protocol](../../tools/loup_f_md/README.md), 104 rows. STO-QE validation frame 0, fixed cell, velocity seed 42 throughout; listed seeds vary **training**, not the start. Each NVE run starts at 300 K and checks the peak absolute total-energy excursion relative to its own initial energy over 10,000 full 1 fs steps. Limit ≤0.02 meV/atom; neither endpoint nor fitted drift overrides it. Optional 2MN uses two new full force evaluations per step, not a Verlet pass. Heating is a separate Langevin start (300→5,000 K, 100 fs damping), not evidence of melting. `COMPLETED` is not a physical pass.

| Specialist | VV / 2MN median peak (meV/atom) | Heating minimum Å, MatPES seeds 42/43/44 | OMat24 seeds 42/43/44 | <1 Å |
|---|---|---|---|---:|
| baseline | 0.02881 / 0.00167 | 0.745, 0.827, 1.141 | 1.230, 1.428, 1.422 | 2/6 |
| core_melt | 0.03243 / 0.00163 | 1.387, 1.427, 1.012 | 1.413, 1.362, 1.064 | 0/6 |
| v4_melt | 0.02793 / 0.00201 | 1.008, 1.004, 1.372 | 1.450, 0.948, 0.966 | 2/6 |

`core` and `legacy_melt` were probed only at seed 42; their MatPES ramps reached 0.898 and 0.741 Å. **All 22 specialist VV runs failed; all 22 specialist 2MN runs passed the peak criterion.** The contact screen remains start- and checkpoint-dependent.

The four broad seed-42 probes also failed VV. V4 2MN failed on MatPES (0.04619) and passed on OMat24 (0.00257), yet ended at 1,773 and 1,344 K respectively. These are separate geometries: MatPES validation record 195 and OMat24 record 81 (one-based); real close checks use 40 and 355. No broad V3 2MN comparison.

Numerical checks: 14/14 nominal and 13/14 close passed. **OMat24 `core`, seed 42, 0.8 Å failed** maximum stress parity, 3.8666×10⁻⁷ vs limit 3.6502×10⁻⁷ eV/Å³. The logged FD flag carries cumulative state; it is not an independent FD failure. Both O(3) checks passed.

### Full-potential scans

Ten seed-42 DFT-head finals × two pairs × eight points = 160. From the unmodified STO frame above, fix the MIC geometric midpoint and unit direction **u** from i to j, displacing only i,j symmetrically to separation r. Zero-based O–O (34,37) and Ti–O (11,17); original distances 2.525017 and 1.803761 Å. Report ΔE relative to that original frame and outward force `(Fj−Fi)·u/2 = −dE/dr`, not a generated label. At sampled compressions 0.7, 0.8, 0.9, 1.0, 1.2, 1.4 and 1.6 Å, the only inward values were MatPES O–O at 1.2 Å: baseline −0.0763 and `legacy_melt` −0.4839 eV/Å. No inference between points or guarantee against other contacts.

## Exploratory: replay during QE calibration

After the two `v4_melt` contact failures, `v4_replay` reused each matching teacher EMA, cloning its head into `dft` and `teacher` with separate energy references. Each epoch mixed QE60 with 12 of the same 48 hot frames (three per temperature, teacher weight 0.15; no new labels). Validation was QE60 only. All reported evaluations, including the hot proxy, use the DFT head.

- **Not compute-matched:** 26 epochs × 18 batches = 468 updates vs 465. Calibration alone used 26 × (60 × 40 + 12 × 320) = **162,240** atom presentations vs 31 × 60 × 40 = **74,400** (2.18×, not timing), with fewer QE exposures.
- Median QE E/F/S **0.47 / 27.67 / 1.436**; hot F/S **256.645 / 7.909**. Against `v4_melt`, QE F improved in 5/6 and hot F in 6/6, but QE S improved in only 2/6.
- Heating minima **1.398–1.464 Å**, 0/6 below 1 Å. Final MSD was just **0.333–0.446 Å²**, with 5–10% of atoms displaced >1 Å. Reduced mobility is not proof of correct hot dynamics or melting.
- At 1 fs, VV failed 6/6 (peak 0.02868–0.03241 meV/atom); 2MN passed 6/6 (0.00141–0.00255) at twice the fresh force evaluations. Both seed-42 nominal and close checks passed for both parents. All 28 displaced scan points were outward; the CSV includes the four untouched references too.

## Reproduction

Revisions: `9260cd5` hot split, `3a3bccc` core, `7f02671` runner, `6b2f177` MD. From the repo root, use the [scale 32k commands](SCALE_RESULTS.md) with `--regime 1 --zbl 1` or `--regime 1 --zbl 2`. Supply the original screen, QE and MH-1 corpora as `$screen`, `$qe`, `$mh`; `$hot` is the output directory. The raw MH-1 `train_melt.xyz` SHA256 is `e000a56c1835ab33886c7c92477c0fd5ae24538cdeda8e772d103d5fde60729e`.

```bash
python3 tools/loup_f_gate1/prepare_gate1_data.py hot-adjunct --source "$mh/train_melt.xyz" \
  --exclude "$screen/train16.xyz" --exclude "$screen/valid6.xyz" \
  --exclude "$qe/train.xyz" --exclude "$qe/valid.xyz" --exclude "$qe/valid_r1.xyz" \
  --exclude "$mh/train.xyz" --exclude "$mh/valid.xyz" --outdir "$hot"
```

Example hot arm: set `$parent` to the matched direct final, `$head` to `matpes` or `omat24`, `$seed` to 42/43/44 and `$z` to the downstream mode. Use a fresh output directory per fit and the required GPU guard for each command. For cold arms omit the second `--train-head` and use 24 teacher epochs with `--eval-every 24`.

```bash
t=tools/loup_f_gate1/bin/loup_f_train
cfg=(--s1-kind 1 --s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5
     --basis-r2 1 --warp1 0 --warp2 0 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 --batch 4
     --lr 0.003 --lr-final 0.0001 --ema 0.95 --wE 1 --wF 20 --wS 5 --seed "$seed" --zbl "$z")
"$t" "${cfg[@]}" --train-head teacher="$screen/train16.xyz" --train-head teacher="$hot/melt48.xyz" \
  --valid-head teacher="$screen/valid6.xyz" --init-trunk "$parent" --init-head teacher="$head" \
  --epochs 6 --eval-every 6 --save-ckpt "$out/teacher.loupf"
"$t" "${cfg[@]}" --train-head dft="$qe/train.xyz" --valid-head dft="$qe/valid.xyz" \
  --init-trunk "$out/teacher.loupf" --init-head dft=teacher --epochs 31 --eval-every 31 --save-ckpt "$out/final.loupf"
"$t" --load-ckpt "$out/final.loupf" --valid-head dft="$hot/melt_valid.xyz"
```

For replay, reuse the `v4_melt` teacher and change only the QE command: add `--train-head teacher="$hot/melt12.xyz" --head-weight teacher=0.15 --init-head teacher=teacher`, replace 31 with 26 for both epochs and evaluation, and save to a separate output. `hot_train_sha256` identifies the extra input on that row; `parent_sha256` links the unchanged teacher.

Use the linked MD commands with `--head dft --xyz "$qe/valid.xyz" --frame 0`, adding `--contact 0.8` only to the STO close check. Run `--mode nve` separately with `--integrator verlet` and `--integrator 2mn`. For scans use `--mode eval` on each displaced geometry, retaining the original cell and all other coordinates.
