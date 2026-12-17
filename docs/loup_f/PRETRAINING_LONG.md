# Loup-F: pretraining and checkpoint choice

## Loup-F2 development evidence

Use component force RMSE (meV/Å) on the same three masks throughout:
general OMat24, rare compressed non-H endpoints with reference norm ≥5 eV/Å,
and MatPES sites below 0.5 eV/Å. **Development, not final test.**
Do not join different panels or timings by architecture name.

### Change S1 range alone, not the second interaction

Cubic V35 P14, seed 44. Vary only `--rc1`; support for each pair is
80–100% of the listed value. Same 49,152 updates, 12,582,912 draws,
152,024,164 atoms and 3,930,317,074 second-list edges. The S1 counts
are list entries, not the number inside each pair's support. All use
final EMAs. [Exposure](radii124_curves.csv), [forces](radii124_force.csv),
[checks](radii124_selection.csv), [formula intervals](radii124_paired.csv).

| S1 list Å | S1 edges, billions | Train s | General | Rare | Low | Small STO /3 |
|---|---:|---:|---:|---:|---:|---:|
| 4.7 | 2.867 | 179.97 | 214.38 | 356.94 | 156.98 | 2 |
| 5.2 | 3.930 | 197.59 | 213.47 | 352.20 | 152.07 | 0 |
| 5.8 | 5.492 | 218.34 | 211.89 | 353.53 | 158.07 | 1 |

All pass five numerical checks and the separate large 10 ps test.
Longer range improves general Δ −1.57 [−3.07,−.09] but worsens low
+6.00 [+1.5,+10.8]. Shorter range resolves no primary difference,
with all three estimates worse. [Paired 5 ps Ada timing](near124_ada.csv)
at 5k STO, same protocol as below: 153.21 → 147.58 ns/atom-step,
only 3.7% lower despite 27% fewer S1 list entries. These are single-fit
diagnostics. Retain 5.2 Å as control; do not assume speed scales with
list length or that a longer local range solves rare contacts.

### Quintic radial functions: smoother trajectories but no clear force gain

Change **only** `--spline-degree 5` on V35 P14. Use the same three
seeds, devices, full 2,019,167-structure pool, draw hashes, candidate
edges, 49,152 updates, 12,582,912 presentations, final EMAs and
721,767 parameters. See [basis](ARCHITECTURE.md#interior-regularity-at-fixed-control-count-v37-experimental),
[exposure](quint123_curves.csv), [forces](quint123_force.csv),
[checks](quint123_selection.csv). Seed 44 training 197.59 → 201.39 s.
[Mirrored 5 ps windows](quint123_ada.csv), 5,000 moving STO atoms,
RTX 4000 Ada, same protocol as V35: 155.50 → 162.59 ns/atom-step,
**+4.6%**. Sampled device maximum 219,217,920 bytes in both arms.

| Component RMSE (meV/Å) | V35 | V37 | Paired Δ, formula 95% |
|---|---:|---:|---:|
| General OMat24 | 213.47 | 212.70 | −1.57 to +0.06 |
| Rare non-H high | 351.73 | 351.29 | −4.50 to +4.00 |
| Low MatPES | 152.72 | 153.23 | −3.05 to +3.72 |

[Intervals](quint123_paired.csv) condition on the fits. No effect
resolves on these masks. [Thermal high](quint123_reserve.csv) rises
536.72 → 574.83, Δ [−29.34,+105.20]; removing BeH₂Sb reverses
the sign ([influence](quint123_influence.csv), [sources](quint123_reserve_sources.csv)).
[WBM](quint123_pressure_summary.csv) does not resolve force, pressure
or span changes ([errors](quint123_pressure_errors.csv), [pins](quint123_pressure_files.csv)).
[Cross-method displacement](quint123_curvature.csv): MatPES .26020 →
.25485 eV/Å² [−.01129,−.00005], OMat24 unresolved on [256 formulas](quint123_per_formula.csv).
[NIMS](quint123_phonon.csv) frequency RMSE improves for silicon and
STO on both heads but silica worsens on both. OMat-head silica modes
below −0.5 THz rise 26 → 46 across seeds.

**Keep as a physics control, not a long-run candidate.** The
[matched dynamics](STABILITY_RESULTS.md#quintic-versus-cubic-at-1-fs)
narrow the gap for two-force integration. Verlet still fails; the
routine STO-40 gate moves from 4/9 to 5/9. All three 5k tests pass.
Numerical parity falls 15/15 → 14/15. At 0.8 Å, seed 43 gives
max stress discrepancy 2.5207e−7 vs limit 1.5082e−7 eV/Å³,
despite passing the separate finite differences and O(3) checks.

### Can local channel selection replace extra transport?

**A cheaper general-force result, not a physical upgrade.** Use the
V35 P14 control below, then change only `--packet-gates 1` for
[V36](ARCHITECTURE.md#local-selection-of-outgoing-tensor-channels-v36-experimental)
or only `--warp1 1.5` for the inward control. Same final-EMA E12
budget, blocked centered SOAP, 83 elements, seeds 42–44 and draws.
One Ada and two A4000 fits per arm. Errors are pooled per component
in meV/Å, not ensemble errors. Intervals condition on these fits.

| Change to P14 | General | Rare | Low | Small STO Verlet /9 |
|---|---:|---:|---:|---:|
| None | 213.47 | 351.73 | 152.72 | 4 |
| Independent gates | 212.09 | 352.78 | 152.01 | 3 |
| Inward spline spacing | 211.93 | 350.71 | 155.90 | 1 |

- [Gate pairs](copy119_paired.csv): general −1.38 [−2.08,−0.74],
  other primary changes unresolved. [Forces](copy119_force.csv),
  [training](copy119_curves.csv), [checks](copy119_selection.csv).
  [5k STO on Ada](copy119_ada.csv) 155.62 → 157.32 ns/atom-step.
  Seed 44 train-only 197.59 → 205.13 s. The V35→V36 tied-gate
  transfer check differs by at most 4.18e−7 eV/Å on STO-40.
- [Versus adaptive V35](copy119vs9_paired.csv): general +0.04
  [−0.78,+0.87], rare −0.25 [−3.25,+2.98], low +3.19
  [−0.75,+6.75]. Not an equivalence test. [Same-process clocks](copy119vs9_ada.csv)
  177.89 → 156.79 ns/atom-step (−11.9%). [Forces](copy119vs9_force.csv),
  [exposure](copy119vs9_curves.csv), [identities](copy119vs9_selection.csv).
  Training device changes for seeds 42 and 44. Both clock pairs use
  seed 44 and the mirrored 5 ps, 1 fs Verlet protocol below.
- [V36 thermal](copy119_reserve.csv): new formulas 112.70 → 111.71
  [−1.84,−0.14]; [hot sites](copy119_reserve_sources.csv) unresolved
  ([influence](copy119_influence.csv)). [WBM](copy119_pressure_summary.csv)
  25 GPa forces 133.96 → 120.77 [−27.36,−0.82], 150 GPa unresolved.
  [Errors](copy119_pressure_errors.csv), [pins](copy119_pressure_files.csv).
  However [PBEsol displacement response](copy119_curvature.csv) on the
  MatPES head **worsens** .26020 → .27528 eV/Å² [+.00628,+.02383]
  across [256 formulas](copy119_per_formula.csv). [NIMS](copy119_phonon.csv):
  MatPES Si frequency RMSE .856 → .760 THz, STO 1.871 → 1.903.
- [Inward](inner118_paired.csv): general −1.54 [−2.45,−0.68],
  low +3.18 [−0.26,+7.11]. [Fits](inner118_force.csv),
  [exposure](inner118_curves.csv), [checks](inner118_selection.csv),
  [Ada](inner118_ada.csv) 153.01 → 153.57. [Thermal](inner118_reserve.csv)
  and [displacement](inner118_curvature.csv) inconclusive. Reject:
  [WBM](inner118_pressure_summary.csv) 25 GPa pressure RMSE rises
  3.06 → 3.58 GPa and enthalpy-span MAE 149.28 → 173.60 meV/atom
  [Δ +9.95,+39.06]. [Frames](inner118_pressure_errors.csv),
  [files](inner118_pressure_files.csv), [phonons](inner118_phonon.csv),
  [formula errors](inner118_per_formula.csv), [sources](inner118_reserve_sources.csv)
  and [sensitivity](inner118_influence.csv).

All three arms pass 15/15 numerical checks and three large-cell starts.
Neither new variant clears the paired accuracy and conservation screen.

### Replicating the spline screen with and without transport

**The E12 accuracy and time gains replicate. The conservation gain does
not exist.** Use V35 without the extra pass as the new short-screen cost
control, not as the production model. No long run on the strength of
the force masks alone. All scores below are final EMAs, pooled squared
errors across seeds 42–44, not prediction averages. Same 49,152 updates,
draws, atoms and candidate edge counts within each seed. The seed-44
pilot below is included once. Both modes use P14 and pair cutoffs.

| Interaction / S1 | General | Rare | Low | STO-40 Verlet /9 |
|---|---:|---:|---:|---:|
| P14 / V32 | 215.96 | 357.99 | 155.20 | 5 |
| P14 / V35 | 213.47 | 351.73 | 152.72 | 4 |
| Adaptive / V32 | 214.83 | 357.75 | 153.22 | 6 |
| Adaptive / V35 | 212.05 | 353.04 | 148.82 | 2 |

- [P14](cubic117_paired.csv): Δ 95% by formula [−3.60,−1.49],
  [−11.62,−1.48], [−5.60,+0.63]. [Fits](cubic117_force.csv),
  [work](cubic117_curves.csv), [checks](cubic117_selection.csv).
- [Adaptive](adapt117_paired.csv): [−3.80,−1.73], [−8.75,−0.82],
  [−7.92,−0.81]. [Fits](adapt117_force.csv), [work](adapt117_curves.csv),
  [checks](adapt117_selection.csv). Seed 42 uses the Ada-trained
  `ada103pair-42`, not the other same-seed fit in `factor108`.
  The rare gain on **common support** is unresolved in both comparisons.
- [Adding transport to V35](cross117_paired.csv): general −1.42
  [−2.34,−0.47], rare +1.31 [−1.60,+4.12], low −3.90 [−7.84,+0.14].
  [Same six fits](cross117_selection.csv), [per fit](cross117_force.csv),
  [exposure](cross117_curves.csv); seed 42 changes device in this last
  contrast. Intervals condition on these fits, not retraining uncertainty.
- Every arm passed 15/15 numerical checks and 3/3 large 10 ps starts.
  [Independent velocities](STABILITY_RESULTS.md#spline-replication-at-1-fs)
  still expose small-cell failures on the P14 fits.

**Against released weights.** On [identical sites](cross117_external.csv),
adaptive V35 minus ILMlip OAM-M: +6.09 [+3.79,+8.55] general,
+14.73 [+5.16,+24.50] rare, −6.42 [−18.99,+5.23] low. Restricting
low to upstream validation gives −27.90 [−48.10,−7.42]. This is a
different mask, not a replacement. [Checkpoint hashes](cross117_models.csv)
and [other comparators](cross117_residual.csv); `site` denotes cubic
P14 in those files. Independent training exposure is not established.

**Whole-step time.** Same-process mirrored ABBA/BAAB, 250 steps of
warmup per leg, every timed leg ≥3 s. Moving STO at 300 K, 1 fs Verlet,
0.5 Å skin. Times in ns/atom-step include integration, observables
and rebuilds. Compare within rows only. None are A100 or LOB4 clocks.

| GPU / atoms / model | Seed | Timed steps per leg | V32 | V35 | Peak sampled device bytes, both |
|---|---:|---:|---:|---:|---:|
| [Ada 1,080 P14](size118_ada.csv) | 44 | 22,250 | 276.34 | 231.93 | 194,052,096 |
| [Ada 5,000 P14](cubic115_ada.csv) | 44 | 4,750 | 193.00 | 154.92 | 219,217,920 |
| [Ada 20,480 P14](size118_ada.csv) | 44 | 1,500 | 178.80 | 143.12 | 321,978,368 |
| [A4000 5,000 P14](cubic117_ampere.csv) | 42 | 4,750 | 261.51 | 215.72 | 219,086,848 |
| [Ada 5,000 adaptive](adapt117_ada.csv) | 42 | 4,750 | 216.86 | 178.06 | 219,217,920 |
| [A4000 5,000 adaptive](adapt117_ampere.csv) | 43 | 4,750 | 301.03 | 253.37 | 219,086,848 |

**Does it transfer?** No resolved change on the 382 new thermal
formulas in either mode. On 240 hot atoms from 29 formulas, [P14](cubic117_reserve.csv)
**worsens** 519.92 → 536.72 [Δ +1.28,+32.18]. The increase is at least
6.68 under [all single-formula deletions](cubic117_influence.csv).
[Adaptive](adapt117_reserve.csv) 559.57 → 544.93 is unresolved and
[reverses without BeH₂Sb](adapt117_influence.csv).
[Sources, P14](cubic117_reserve_sources.csv) and [adaptive](adapt117_reserve_sources.csv).

On [WBM P14](cubic117_pressure_summary.csv) and [adaptive](adapt117_pressure_summary.csv),
25 GPa force RMSE improves 148.74 → 133.96 and 150.08 → 124.07.
Enthalpy-span MAE improves 166.04 → 149.28 and 175.05 → 155.50
meV/atom. Neither 150 GPa force change resolves.
[P14 frames](cubic117_pressure_errors.csv), [hashes](cubic117_pressure_files.csv),
[adaptive frames](adapt117_pressure_errors.csv), [hashes](adapt117_pressure_files.csv).
On PBEsol displacements, [P14](cubic117_curvature.csv) changes neither
head decisively. [Adaptive](adapt117_curvature.csv) improves MatPES
.25433 → .24807 eV/Å² [−.01273,−.00029], not OMat24. Formula records
[P14](cubic117_per_formula.csv) / [adaptive](adapt117_per_formula.csv).
[NIMS P14](cubic117_phonon.csv) reduces OMat-head spurious silica modes
40 → 26; [adaptive](adapt117_phonon.csv) worsens OMat-head silicon and
silica frequency RMSE. These are development and cross-method checks.

### Four active spline coefficients: first matched screen

V35 vs V32, rank 16, P14 without extra transport, seed 44. Only
`--spline-knots 16` changes. The [radial representation](ARCHITECTURE.md#local-support-in-radial-coefficient-space-v35-experimental)
uses 721,767 rather than 721,639 parameters. Same [E12 draws and candidate
edges](spline115m0-44-eval_curves.csv); train-only 200.36 → 197.59 s
on RTX 4000 Ada. [General](spline115m0-44-eval_force.csv)
215.68 → 213.47, rare 356.79 → 352.20, low 153.86 → 152.07.
Only general [resolves](spline115m0-44-eval_paired.csv), −2.22
[−3.55,−0.86] conditional on these fits.

[Paired 5 ps clocks](cubic115_ada.csv): 193.00 → 154.92 ns/atom-step,
**19.7% lower time**. As below, 5k STO on Ada, both build orders,
eight windows each, 1 fs Verlet. Peak sampled device bytes 219,217,920
for both. Not an A100 result. [Five numerical checks](spline115m0-44-eval_selection.csv)
and the separate large 10 ps run pass for both. Small STO falls from
2/3 to **0/3**; cubic peaks .02307, .02165, .02393 meV/atom. Replicate
both the force and physics results; no deployment promotion.

### Pair support at E100: is the extra pass worth paying for?

Same rank-16 V32, seed 42, guarded SOAP, [409,600 matched updates](long111_curves.csv)
and final EMAs. Neither is strictly local. The [extra pass](long111_paired.csv)
does not resolve any primary force difference at this seed. Keep P14
alone for the cost control, but test transport for thermal transfer.

| Model | General | Rare | Low | Train s | Ada ns/atom-step |
|---|---:|---:|---:|---:|---:|
| P14 | 207.72 | 343.42 | 144.99 | 1674.00 | 189.56 |
| P14 + adaptive | 206.99 | 345.06 | 145.24 | 1869.48 | 214.59 |

[Full masks](long111_force.csv), [mirrored 5 ps STO-5k](long111_ada.csv)
as below. The adaptive fit is the same one as in the earlier V32
support comparison, not another seed. [Numerical and 10 ps checks](long111_selection.csv):
both 1/3 small, 1/1 large. P14 alone passes 4/5 numerical checks,
missing imposed-contact stress (2.1125e−7 vs 1e−7 eV/Å³). Adaptive 5/5.

- [Thermal transfer](long111_reserve.csv): overall 147.71 → 143.19;
  382 new formulas 109.34 → 102.32 [−12.66,−1.94], still better
  under [every one-formula deletion](long111_influence.csv).
  [High sites](long111_reserve_sources.csv) 639.14 → 608.31 unresolved.
- [WBM](long111_pressure_summary.csv) 25 GPa force RMSE improves
  139.22 → 108.16 [−62.18,−1.94]. No resolved 150 GPa or span gain.
  [IDs](long111_pressure_files.csv), [frame errors](long111_pressure_errors.csv).
- [PBEsol response](long111_curvature.csv) 0.23859 → 0.24002 and
  0.17132 → 0.17831 eV/Å² on MatPES and OMat24 heads, neither resolved
  across [256 formulas](long111_per_formula.csv). [NIMS](long111_phonon.csv):
  OMat-head Si improves 1.603 → 0.730 THz; STO and silica worsen
  0.945 → 1.439 and 0.659 → 0.993 THz.

### Which interaction to keep as the baseline?

**Preserve the reciprocal P14 interaction. Treat the extra adaptive
pass as optional.** Cross physical support and adaptive transport at
rank 16. Modes 0 and 9 both retain P14. All 12 final EMAs use 49,152
updates, matching per-epoch draw, structures, atoms and P14 edges
within seed, and S1 edges within support. Seeds 42/43 on A4000 and
44 on Ada. This reuses the short-support packet study; do not count
the same fit twice. [Curves](factor108_curves.csv), [checkpoint and
physics checks](factor108_selection.csv), [per-fit forces](factor108_force.csv).

| S1 support | Extra adaptive pass | General | Rare | Low | Small STO /9 |
|---|---|---:|---:|---:|---:|
| Fixed 4.2 Å | No | 220.91 | 364.18 | 156.31 | 2 |
| Fixed 4.2 Å | Yes | 218.58 | 358.69 | 155.10 | 3 |
| Pair 4.16–5.2 Å | No | 215.96 | 357.99 | 155.20 | 5 |
| Pair 4.16–5.2 Å | Yes | 214.58 | 357.72 | 153.21 | 5 |

Changing support alone [reduces general and rare](factor108_paired.csv)
by 4.95 and 6.19. With that support the [extra pass](factor108_vs_site.csv)
gives −1.38 [−2.47,−0.34] general, −0.28 [−4.04,+3.70] rare and
−1.98 [−5.80,+1.38] low. This is not an equivalence or interaction
test. Both pair arms passed all numerical checks and large starts.
[Whole-step clocks](factor108_ada.csv), seed 44: **190.05 → 212.65
ns/atom-step** (+11.9%) for the extra pass on RTX 4000 Ada. Mirrored
same-process ABBA/BAAB, 5,000 moving STO atoms, 1 fs Verlet, 250 warm
+ 4,750 timed steps per window, including integration and rebuilds.
Not a 10 ps test or an A100 result. Neither model is strictly local.

The extra pass does contribute to [PBEsol displacement response](factor108_curvature.csv).
[Resampling 256 formulas](factor108_per_formula.csv) gives RMSE
.26546 → .25102 eV/Å² on the MatPES head, difference [−.01953,−.00914],
and .17736 → .17247 on OMat24 [−.00947,−.00009]. Different DFT methods:
not a same-surface phonon pass. [NIMS checks](factor108_phonon.csv)
still find imaginary modes. The [thermal reserve](factor108_reserve.csv)
has only 29 high-force formulas. There, relative to short, the
site/pair gains of 68.70/36.32 shrink to 27.41/22.35 after omitting
[Be₁H₂Sb₁](factor108_influence.csv). Do not choose depth from that tail.
[Source breakdown](factor108_reserve_sources.csv). Against short, pair
worsens [150 GPa pressure RMSE](factor108_pressure_summary.csv) by
1.38 GPa [+.06,+2.78] and enthalpy-span MAE by 17.47 meV/atom
[+.90,+35.23]. [Inputs](factor108_pressure_files.csv) and
[per-structure errors](factor108_pressure_errors.csv). Keep P14 with
pair supports but **without** adaptive transport as the cost control.

### Measuring the fit ceiling before adding depth

At fixed rank 16 and pair supports, compare joint E/F/stress against
`--mask-train-head matpes`. The mask preserves all source frames for
E0, scale, descriptor standardization and batch order. Only TRAIN loss
weights change; it is not pure-OMat pretraining. Fit every point from
scratch on the same input bytes, draw seed and parameter seed. No best
epoch search. Never deploy or score the masked MatPES head as a model.

`matched_train_gap.py prepare CACHE MATCHED` then `fit_ceiling.py CACHE
MATCHED OUT` make the [nested inputs](fit113_data.csv). Exclude reserved
parents and formulas in both sources. Each OMat prefix contains the same
2,046 matched TRAIN anchors, then elemental coverage and a random fill;
no DEV labels mixed into TRAIN. These are development diagnostics, not
independent tests. Fixed 24,576 updates, batch 256, EMA .98, blocked
SOAP .003 → .0001, 32-step refresh, audit and centering. Each run visits
4,194,304 OMat and 2,097,152 MatPES slots. Distinct OMat structures
4,096 / 32,768 / 262,144 mean 1,024 / 128 / 16 epochs. This changes
revisit count and corpus size together. Compare only within size for
the source effect. Require identical draw hashes, atoms and list edges.

A drop in TRAIN RMSE alone is not a generalization win. If removing
MatPES resolves ≥5 meV/Å on general OMat across paired seeds with
no rare regression, test method separation before adding depth.
If the small set memorizes but the large-set TRAIN gap vanishes,
check coverage and optimization at matched visits. If even the small
set resists fitting, isolate the energy/stress tradeoff before investing
in a new backbone. Keep low-force and conservation requirements for
any proposed replacement.

**Result: keep both sources. Do not spend the same budget revisiting
small pools.** Seeds 42/43, final EMAs. TRAIN is full OMat TRAIN;
general and rare use the unchanged OMat development masks. Masked
scores remove MatPES loss, not its slots. Values pool squared component
errors, not predictions, in meV/Å.

| Distinct OMat | Visits | Updates | Joint TRAIN | Joint general / rare | Masked general / rare |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 16 | 384 | 358.40 | 667.30 / 1358.88 | 656.38 / 1343.14 |
| 4,096 | 1,024 | 24,576 | 3.12 | 664.82 / 1357.94 | 643.87 / 1317.13 |
| 32,768 | 16 | 3,072 | 252.95 | 304.28 / 562.31 | 302.79 / 553.49 |
| 32,768 | 128 | 24,576 | 131.82 | 355.00 / 748.67 | 361.76 / 759.04 |
| 262,144 | 16 | 24,576 | 223.52 | 227.12 / 399.16 | 225.26 / 391.90 |

Removing MatPES clears the intervention threshold only in the smallest,
severely overfit regime. At 262,144 it gives −1.86 [−3.34,−0.40] general
and −7.26 [−15.76,−0.05] rare, paired 95% formula intervals conditional
on these fits. The latter barely excludes zero; no adjustment for multiple
contrasts. At 32,768 neither contrast resolves. Do not interpret masking as
a gain on both methods. On 2,046 matched anchors the joint DEV−TRAIN gap
falls from 662.19 to 12.88 [1.43,24.81] at equal updates, **not zero**.
The model can memorize. This does not distinguish an approximation limit
on diverse environments from insufficient optimization. The equal-visit
rows use independent cosine schedules, not early stops on the long runs.

Reproduce with S1-D `--s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0
--tail-k 0 --basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 5.2 --rc2 5.2
--shell-phase 4 --H1 64 --H-exp 16 --k2 6 --message-pass 0 --site-rank 16
--ordered 1 --chemical-mix 4 --wE 1 --wF 20 --wS 100 --soap-center
--soap-audit --force-sites 12 --pair-noise 0.1 --timing`. Supply
`--train-head` and `--valid-head` in MatPES then OMat24 order, lower-case
head names; use both 512-frame validation files. Set `--eval-every` to
epochs/8 and `--draw-seed` equal to `--seed`. `score_fit_ceiling.py
CACHE MATCHED FRESH NAME=RUN42,RUN43 ...` checks work and draws before
pooling. Use `--visits` for the short controls. The 262,144 point is
shared. No additional fit or independent evaluation at that point.

- Fixed updates: [checkpoints](fit113_selection.csv), [work](fit113_curves.csv),
  [errors](fit113_force.csv), [paired](fit113_paired.csv), [matched](fit113_gap.csv).
- Fixed visits: [checkpoints](fit114_selection.csv), [work](fit114_curves.csv),
  [errors](fit114_force.csv), [paired](fit114_paired.csv), [matched](fit114_gap.csv).

### Context-conditioned rotations: stop after three seeds

Change only `--rotate-channels 1` on V32 mode 9, first on seed 42,
Ada. [Exact work](rotor109-42-eval_curves.csv),
224.26 → 224.68 training seconds. [Force errors](rotor109-42-eval_force.csv)
215.94 / 355.97 / 152.71 → 215.35 / 355.57 / 147.78.
Only [low resolves](rotor109-42-eval_paired.csv), −4.94 [−9.32,−0.86].
[Checks](rotor109-42-eval_selection.csv) 5/5 numerical and 1/1 large
each, small STO 3/3 → 1/3.

The low-force effect **did not replicate** on 43 and 44. Holding
[draws and both edge counts](rotor113_curves.csv) fixed by seed,
[static → rotating](rotor113_paired.csv) across three E12 fits:
general 214.83 → 214.50, rare 357.75 → 355.88, low 153.22 → 152.44
meV/Å. All three paired 95% intervals cross zero. [Per-fit scores](rotor113_force.csv).
[Numerical](rotor113_selection.csv) 15/15 each, large 3/3 each,
small 6/9 → 4/9. [Seed 42 Ada](rotor113_ada.csv), mirrored 5 ps as
above: 216.80 → 218.51 ns/atom-step. [Displacement](rotor113_curvature.csv)
RMSE moves .25433 → .24970 and .17306 → .17328 eV/Å² (MatPES,
OMat24); neither resolved over [256 formulas](rotor113_per_formula.csv).
Use the matched Ada rerun for seed 42, not the Ampere realization in
the four-way interaction screen. Do not scale V34.

V34 built for sm_86 and sm_89. On sm_89, local/adaptive FP64
finite differences for force, virial and parameters ≤1.77e−7;
FP32 mixed-gradient relative L2 on rotation weights 9.09e−7 and
1.75e−6. Smoke modes 0/9/11, identity trunk transfer and unchanged
printed V30/32/33 energies and forces passed. No memcheck, racecheck
or synccheck findings for the trained mode-9 smoke MD evaluation.
On sm_86 both selftests, full gradient check, three smoke modes,
checkpoint compatibility, transfer and all three sanitizers also passed.

**Fit diagnostic, not another candidate.** For the replicated adaptive
V30 E100 fits, [within-seed spread](long105_residual.csv) is the
sum of squared deviations from the three-fit mean divided by total
squared error. Thus `RMSE * sqrt(1 − spread)` gives the RMSE of
averaging their predictions: 202.65 / 330.19 / 134.81. Even this
three-model diagnostic misses Balanced. Site and adaptive mean
residuals have cosine .960 general and .946 rare. Along with the
[matched TRAIN comparison](long105_train_gap.csv), this argues for
testing what the current representation and objective can actually
fit, not treating seed noise or unfamiliar formulas as the whole gap.
It does not identify a unique cause or a data-scaling limit.

### Pair-dependent support at 100 epochs: not a replacement

V30 adaptive versus V32, seed 42, rank 16. The same [100 draws](support105s42_curves.csv)
and 409,600 updates, 104,857,600 structures, 1,266,758,570 atoms,
32.75 billion S2 slots each. S1 **candidate** edges increase from
17.02 to 32.75 billion. Final EMA, no panel selection. Training
1,688.47 → 1,869.48 s on RTX 4000 Ada. At the control's terminal
clock V32 has 90 epochs and median last-ten joint validation force
RMSE 262.52 vs 240.13. Not a time-to-accuracy win on that metric.

| Force RMSE, meV/Å | V30 | V32 | Δ, formula 95% |
|---|---:|---:|---:|
| General OMat24 | 211.16 | 206.99 | −5.92 to −2.38 |
| Rare non-H high | 343.04 | 345.06 | −6.68 to +10.33 |
| Low MatPES | 143.43 | 145.24 | −4.66 to +8.75 |
| Thermal new formulas | 110.24 | 102.32 | −12.47 to −3.75 |

[Forces](support105s42_force.csv) · [intervals](support105s42_paired.csv) ·
[thermal](support105s42_reserve.csv) · [sources](support105s42_reserve_sources.csv) ·
[influence](support105s42_influence.csv). Conditional on this pair of fits.
Thermal high is inconclusive. The separate 512-frame MatPES **trainer**
validation gets worse, 266.84 → 301.15. [Per parent](support105s42_parents.csv):
the ten-site N structure `mp-1080711` rises 0.774 → 3.871 eV/Å and
contributes +431.63 (eV/Å)² to a net +411.54 squared-error change.
The other 511 improve 265.43 → 263.63. Keep that parent in the score
and out of TRAIN. [Peak contributors every epoch](support105s42_heads.csv).
Neither the low-force mask nor the aggregate alone shows this risk.

- [WBM](support105s42_pressure_summary.csv): 150 GPa pressure RMSE
  improves 20.34 → 15.24 GPa [−9.64,−0.74]. Force and enthalpy-span
  changes unresolved. [Frames](support105s42_pressure_errors.csv),
  [inputs](support105s42_pressure_files.csv). The short-screen pressure
  regression did not persist for this seed.
- [PBEsol displacement response](support105s42_curvature.csv), 256
  [paired formulas](support105s42_per_formula.csv): OMat head .1639 →
  .1783 eV/Å² [+.0034,+.0261], despite lower force error on those
  structures. MatPES .2412 → .2400, unresolved. Cross-method, not
  same-surface phonons. [NIMS checks](support105s42_phonon.csv).
- [Checks and hashes](support105s42_selection.csv): 5/5 numerical and
  1/1 large each, STO-40 Verlet 0/3 → 1/3. [V32 velocities 93–98](support105s42_dynamics.csv):
  Verlet passes 3/6 STO and 0/6 strongly relaxing Si₁₂O₄; worst peaks
  .02733 and .82909 meV/atom. LOB4 passes all 12 with peaks .000491
  and .00813. Same 10 ps, 1 fs, .02 meV/atom, 30,002 vs 10,001
  evaluations. [Whole-step STO-5k](support105s42_ada.csv): **Verlet**
  207.76 → 216.46 ns/atom-step, mirrored 5 ps windows as below.
  Not LOB4 throughput, A100 performance or production qualification.

### Separate transport filters: weak contact signal

V32 vs V33, mode 9 vs 11. Rank 16, E12, seeds 42–44 with identical
draws, atoms and both edge counts within each seed. [Work](split108_curves.csv),
[checks](split108_selection.csv), [force](split108_force.csv),
[intervals](split108_paired.csv). Full general 214.83 → 214.24
[−1.38,+0.11], rare 357.75 → 354.67 [−6.05,−0.14], low 153.22 →
152.86 [−4.34,+4.10]. The rare effect does not resolve on common
elements. 15/15 numerical and 3/3 large starts for each; small STO
6/9 → 5/9. Formula intervals are conditional on fits, not corrected
for architecture selection.

The [first two fits](split106_selection.csv) on each side are
**nested**, not a second replication. Their [general effect](split106_paired.csv)
looked stronger (−1.18, [−2.13,−0.28]). [Masks](split106_force.csv),
[draws](split106_curves.csv). On these same fits [thermal](split106_reserve.csv)
changes are unresolved ([sources](split106_reserve_sources.csv),
[influence](split106_influence.csv)); [WBM](split106_pressure_summary.csv)
150 GPa force error **increases** 424.43 → 467.95 [5.75,77.66].
[Errors](split106_pressure_errors.csv), [inputs](split106_pressure_files.csv).
[Seed 42 mirrored Ada](split106_ada.csv) 214.71 → 213.76 ns/atom-step;
do not infer a speedup. Insufficient reason to scale.

### One state per additional trajectory

Same V32 seed-42 budget for all three fits: 12 × 1,064,960 structures,
49,920 updates. Control keeps the original pool, 454,817 ordinary
OMat draws. Expansion adds 16,384 structures from as many parents
to the protected suffix, now 245,709, leaving 438,433 ordinary draws.
The original MatPES and protected OMat counts stay fixed. From each
four-state selection below take the first random record or maximize
(rare endpoints, peak force) among the four coverage records.
[Hashes](one107_selection.json). Both selectors agree on 202,927 atom
slots and ordered parents, not edge counts. The control matches
updates and presentations, not the draw stream.

Despite 44 → 449 rare endpoints and 1 → 27 pair types on multiple
parents, no resolved [advantage over random](one107pair_vs_random.csv).
Control / random / coverage: 215.00 / 215.77 / 215.77 general,
356.26 / 356.66 / 358.51 rare, 151.92 / 152.13 / 155.54 low.
[Vs control](one107pair_paired.csv), [per fit](one107pair_force.csv),
[exposures](one107pair_curves.csv), [checks](one107pair_selection.csv).
Single seed; no matched fixed-support or temporal-quartile result
for this one-state comparison. More endpoints alone are not evidence
of diversity or an accuracy gain.

### Replication: pair-specific supports gain transfer but lose compression accuracy

Three paired seeds 42–44 on Ada, including the [pilot](#which-neighbors-buy-accuracy-at-fixed-parameter-count).
Same adaptive rank 16, P14 5.2 Å, optimizer and draws across all
nine fits. [Learning curves](pair103_curves.csv) count list candidates.
Pooled force RMSE across fits, not the RMSE of averaged predictions.

| S1 radius | General | Rare | Low | Mean training s | Small STO / 9 |
|---|---:|---:|---:|---:|---:|
| 4.2 Å | 218.61 | 358.95 | 154.77 | 202.63 | 5 |
| V32 4.16–5.2 Å | 215.08 | 357.82 | 152.15 | 222.02 | 6 |
| 5.2 Å | 218.17 | 367.97 | 156.55 | 241.90 | 5 |

[Vs short](pair103_paired.csv): general −3.54 [−4.60,−2.43],
neither rare nor low resolves. [Vs long](pair103_vs_fixed.csv):
general −3.10, rare −10.16, low −4.41, all intervals below zero.
Upstream-validation low alone does **not** resolve vs long.
[Individual force masks](pair103_force.csv), [hashes and gates](pair103_selection.csv).
45/45 numerical and 9/9 large pass. No 1 fs small-cell clearance.

Transfer tests use **only short and V32**, in that order:

- [Thermal reserve](pair103_reserve.csv): overall 154.15 → 150.45,
  382 new formulas 114.59 → 110.39 [−6.48,−2.02]. The latter gain
  survives [all single-formula deletions](pair103_influence.csv).
  High 543.77 → 553.90 unresolved. [By source](pair103_reserve_sources.csv).
- [Displacement response](pair103_curvature.csv), pooled over 256
  [formulas](pair103_per_formula.csv): OMat 0.17950 → 0.17123 eV/Å²
  (paired formula interval −0.01452 to −0.00271 at fixed fits),
  MatPES 0.25998 → 0.25373 unresolved. [Phonons](pair103_phonon.csv):
  silica improves on both heads, STO does not.
- [WBM at 150 GPa](pair103_pressure_summary.csv): pressure 13.47 →
  15.08 GPa, forces 378.79 → 431.61 meV/Å, and 25–150 GPa ΔH MAE
  155.85 → 171.40 meV/atom, all intervals above zero.
  [Frames](pair103_pressure_errors.csv), [provenance](pair103_pressure_files.csv).
  This is a reason to test compressed-state supervision independently,
  not to promote the ambient-force winner.

### Which neighbors buy accuracy at fixed parameter count?

Keep V30 adaptive rank 16 (738,903 parameters), 12 epochs, 49,152
updates, 12,582,912 presentations, 2,019,167 available structures.
Compare final EMAs. First test fixed radii on RTX A4000. Paired seeds
42/43, S1/P14 4.2/5.2 → 4.6/4.9 or 4.6/5.2 Å: general 218.30 →
217.43 or 217.28, rare 357.98 → 362.21 or 358.10, low 154.28 →
153.47 or 155.27. None of those full-mask [intervals](exchange95_paired.csv)
exclude zero. [Force](exchange95_force.csv), [work](exchange95_curves.csv),
[checks](exchange95_selection.csv). Reducing **only** P14 to 4.9 Å on
seed 42 improved low by 6.43 but cost 1.32 general, both resolved.
[Contrasts](exchange95all_paired.csv), [force](exchange95all_force.csv),
[work](exchange95all_curves.csv), [checks](exchange95all_selection.csv).
Do not shorten P14 on that evidence.

**V32 pilot.** Instead vary the physical support of S1 by
[element pair](../../tools/loup_f_gate1/README.md), keeping P14 at 5.2 Å.
Seed 44, RTX 4000 Ada. The short, pair-specific and uniformly long S1
arms score 219.14, 214.47 and 218.16 on general. Pair-specific minus
[4.2 Å](support99_paired.csv) −4.67 [−6.31,−3.08], minus
[5.2 Å](support99_vs_fixed.csv) −3.69 [−5.62,−1.84]. Neither rare
nor low resolves. [Masks](support99_force.csv), [checks](support99_selection.csv),
[training](support99_curves.csv) 205.27, 220.81 and 240.83 s respectively.
Count list candidates, not active edges: the last two arms have
identical candidate geometry. Replicate including both controls.

Paired STO-5k MatPES Verlet whole steps on Ada, 1 fs, 250 warm +
4,750 timed, two counterbalanced build orders, ABBA/BAAB within each:
[short vs pair](support99_ada.csv) 206.10 → 213.62,
[long vs pair](fixed103_ada.csv) 227.49 → 213.98 ns/atom-step.
Sampled peak 219,217,920 bytes in each arm. These are neither 10 ps
gates nor A100 results.

**Not a conservation fix.** All fifteen numerical checks and three
large trajectories passed, STO-40 only 1/3, 1/3 and 2/3 respectively.
[FP64 fixed-image diagnostic](support99_oracle.json) for the pair
checkpoint (training seed 44, velocity 42), 10 ps at 1 fs: peak
0.023972 meV/atom at step 8,909, fitted −0.000104 meV/atom/ps.
65,152 physical S1 crossings, 4,314 P14 crossings; 42 list rebuild
comparisons differed by at most 4.89e−15 eV/Å in force, 1.43e−15
eV/atom in energy, 1.05e−16 eV/Å³ in stress. Neither lower precision
nor list updates are necessary for the gate miss.

### Does the site effect survive 100 epochs?

**Yes for general forces in the first pair. Not a qualification.**
Same seed 42 on RTX 4000 Ada, same [guarded SOAP protocol as V24](#100-epochs-directed-v19-versus-wider-v24),
add only `--site-rank 8`. Compare final EMAs; do not select by these
panels. 409,600 updates, 104,857,600 presentations, 1,266,758,570 atoms
and 17,021,332,270 / 32,750,008,340 S1 / S2 directed edges per fit.

| Force component RMSE, meV/Å | V24 | Rank 8 | Δ, 95% by formula |
|---|---:|---:|---:|
| OMat24 general | 219.70 | 214.05 | −7.29 to −4.09 |
| Rare non-H endpoints | 358.43 | 353.02 | −13.53 to +2.37 |
| MatPES low | 159.18 | 152.03 | −15.22 to +1.38 |

[Head and mask errors](site100_force.csv), [paired estimates](site100_paired.csv),
[checks and hashes](site100_selection.csv). General p99 falls 772.30 →
755.51. On common support the rare delta shrinks to −0.11. MatPES
stress **worsens** 7.960 → 10.912 meV/Å³. [Learning curves](site100_curves.csv):
training time 1,367.62 → 1,483.57 s. Through the V24 terminal clock
(100 vs 92 completed epochs), median last-ten joint validation force RMSE
263.54 → 250.07. The new curve still spikes: 387.42 at E60, with
six atoms of KrF₂ contributing 70.18% of the MatPES head SSE.

**Against released models.** Rejoin the [pinned force files](site100_models.csv)
to identical structures, sites and DFT labels before [pairing by
formula](site100_external.csv). Rank eight minus ILMlip OAM-M:
general +8.09 [+5.63,+10.71], rare +14.71 [+5.11,+25.52],
low −3.21 [−16.79,+9.43]. The smaller upstream-validation low subset
alone favors Loup (−24.70 [−44.88,−3.75]). DPA4 Mini and GRACE-3L
lead on all three full masks, including general gaps of 66.0 and
93.7. [Residuals](site100_residual.csv): on rare contacts, lower RMSE
coexists with **more** mean underprediction along the DFT force
(−24.40 → −32.39). Same evaluation, not matched training exposure,
functional-specific fitting or inference costs.

- [Thermal](long82a_reserve.csv): overall 154.96 → 152.64 and
  new formulas 116.99 → 115.24, neither resolved. High 684.26 → 559.86
  [−247.20,−3.75], but only −16.51 omitting BeH₂Sb. [Sources](long82a_reserve_sources.csv),
  [influence](long82a_influence.csv). [Compression](long82a_pressure_summary.csv)
  gets worse point estimates for forces but better ones for pressure
  at 25 and 150 GPa; all four intervals include zero.
  [Frames](long82a_pressure_errors.csv), [IDs](long82a_pressure_files.csv).
- [Phonons](site100_phonon.csv): Si frequency RMSE **worsens** on
  both heads (MatPES 1.289 → 2.456, OMat 1.138 → 2.466 THz).
  Silica improves on both, STO worsens on both. Check this by seed
  before attributing the shifts to the architecture.
- [48 additional trajectories](site100_dynamics.csv): both finals,
  MatPES head, STO-40 and Si₁₂O₄, 300 K initial velocities 93–98,
  10 ps, 1 fs, 0.5 Å skin. Every step counts, unchanged 0.02 meV/atom
  maximum excursion. **0/24 Verlet, 24/24 LOB4**. Worst STO peaks
  0.03237 → 0.03113 with Verlet, 0.000575 → 0.000594 with LOB4;
  Si₁₂O₄ 0.616 → 0.795 and 0.00411 → 0.00842 respectively.
  The latter is a strongly relaxing start, not an equilibrium test.
  LOB4 uses 30,002 evaluations including startup, **not** Verlet's
  10,001. No LOB4 speed or 100 ps inference from the short run.

### Three paired E100 fits: site mixing helps forces, not stiffness

V24 vs V30 rank eight, extending the seed-42 comparison to seeds 43
and 44 on A4000. Final EMA, no averaging predictions. Same draws
within seed through all 409,600 updates; intervals resample reduced
formulas conditional on these fits. [Training](long87_curves.csv),
[checks and checkpoint SHA256s](long87_selection.csv),
[per-fit forces](long87_force.csv), [paired statistics](long87_paired.csv).

| Full force mask, meV/Å | V24 | Rank 8 | 95% Δ RMSE | MAE, V24 → rank 8 |
|---|---:|---:|---:|---:|
| General OMat24 | 219.86 | 214.64 | −6.37 to −4.05 | 142.50 → 139.08 |
| Rare contacts | 362.84 | 356.16 | −11.82 to −1.55 | 248.60 → 243.40 |
| Low MatPES | 159.38 | 150.79 | −13.59 to −3.53 | 84.42 → 80.46 |

All nine within-seed changes favor site mixing. [Pinned releases](long87_models.csv)
on [identical sites](long87_external.csv): still +8.68 and +17.85 vs
ILMlip OAM-M on general and rare; −4.44 [−17.94,+8.16] on low.
[Rare p99](long87_residual.csv) falls only 1,197 → 1,189. On the
[2,046 matched TRAIN/development pairs](long87_train_gap.csv) rank
eight gets 216.34 / 214.77, vs 221.19 / 220.00. No resolved gap.
An additional 8.5–8.9% train time buys better fit on **both** sets.

- [Mirrored 5,000-atom STO Verlet](site100_ada.csv), seed-42 parents,
  RTX 4000 Ada, 300 K initial, MatPES, 1 fs, 0.5 Å skin, 250 warm
  + 9,750 timed, ABBA/BAAB then swap checkpoint order. Means
  181.29 → 181.01 ns/atom-step; treat as equal. Both sample up to
  219,217,920 total device bytes; all 16 large starts pass.
  Across fits 15/15 numerical probes for each, 1/9 → 3/9 small STO
  Verlet. The [inward-warp pilot](warp87_dyn.csv) also fails all
  12 additional Verlet starts; LOB4 passes all 12.
- [Thermal high](long87_reserve.csv): 671.90 → 593.69, Δ −131.94
  to −12.74. Without BeH₂Sb the gain is 30.56. [Influence](long87_influence.csv)
  and [sources](long87_reserve_sources.csv). Overall and new-formula
  changes unresolved. [WBM](long87_pressure_summary.csv) 25/150 GPa
  force 132.60/468.05 → 144.47/439.99; both unresolved.
  [Errors](long87_pressure_errors.csv), [files](long87_pressure_files.csv).
- [PBEsol response](long87_curvature.csv), [formula SSE](long87_per_formula.csv):
  average SSE across fits per formula, then repeat the 4,000 paired
  draws. MatPES 0.2364 → 0.2456 eV/Å² (Δ +0.0014 to +0.0171);
  OMat 0.1785 → 0.1812 (−0.0037 to +0.0087). Individual CSV
  comparisons use the baseline named in each row. [Phonons](long87_phonon.csv):
  OMat-head Si 1.160 → 1.861 THz RMSE; STO 1.045 → 1.102; silica
  0.814 → 0.578. Both heads worsen on Si and STO. Test paired
  displacement supervision rather than trading away real frequencies.

**Rank 16, E100 seed 42.** [Same budget](rank87_curves.csv), 1,526
train s. [Forces](rank87_force.csv), [vs V24](rank87_paired.csv),
[vs rank eight](rank87_conditional.csv): 213.21 / 355.77 / 150.74.
None resolve against eight. [Checks](rank87_selection.csv):
nominal and eager stress miss (1.2252e−7 vs 1.1615e−7 and 1e−7);
1/3 small Verlet. [New velocities](rank87_dyn.csv): 2/12 Verlet,
12/12 LOB4. [Thermal](rank87_reserve.csv) improves vs V24 overall
and on high (542.87); [influence](rank87_influence.csv) and
[sources](rank87_reserve_sources.csv). [Pressure](rank87_pressure_summary.csv)
25→150 GPa ΔH MAE 159.95 → 129.40 meV/atom vs V24, no resolved
force benefit. [Frames](rank87_pressure_errors.csv), [IDs](rank87_pressure_files.csv).
[Response](rank87_curvature.csv), [formula SSE](rank87_per_formula.csv):
MatPES rises to 0.2549 (+0.0030 to +0.0231 vs rank eight).
[Si phonons](rank87_phonon.csv) still worse than V24. Do not select
from general force point estimates alone.

### Restoring differential response without fitting the panel

The E100 site model softens on a 256-formula PBEsol diagnostic.
Reuse the separate paired displacement **training** split. Starting
from each rank-eight EMA, clone MatPES → PBEsol, keep existing E0s.
Hold replay, ordering, optimizer and budget fixed. Control masks pair
labels, delta uses only the difference and mixed adds a 0.001 center
weight. Pair weight 20, separation 0.02 Å, 6,977 pairs plus 65,536
ordinary frames per epoch, four epochs at batch 96, LR 2.5e−5 →
2.5e−6, force sites 12, E/F/S 1/20/100, EMA .98, SOAP refresh 32.
[Work](bend90_curves.csv): 3,316 steps, 317,960 structures, 9,194,740
atoms per fit. Mean 13.41 / 13.43 / 13.48 training s on 4000 Ada.

| Final EMA | MatPES response | OMat response | PBEsol response | PBEsol F | General / rare / low |
|---|---:|---:|---:|---:|---:|
| Unchanged | .2456 | .1812 | — | — | 214.64 / 356.16 / 150.79 |
| Mask | .2392 | .1780 | .2405 | 136.97 | 214.78 / 357.36 / 151.44 |
| Delta | .2183 | .1620 | .1439 | 148.33 | 214.77 / 357.35 / 152.29 |
| Mixed | .2101 | .1567 | .1699 | 103.01 | 214.74 / 357.31 / 152.11 |

Response RMSE in eV/Å² on identical PBEsol pairs, not same-method
phonons for the other heads. Force RMSE in meV/Å. PBEsol head has
no phase-energy validation. [Per formula](bend90_per_formula.csv),
[by fit](bend90_curvature.csv), [pooled](bend90_effects.csv).
Mixed minus mask: −.0404 to −.0180 MatPES and −.0313 to −.0123
OMat (95% paired intervals). Independent [NIMS displacements](bend90_phonon.csv):
all six frequency RMSEs fall vs mask, OMat silica .570 → .387 THz,
STO 1.086 → 1.019; Si barely moves, 1.724 → 1.713. No reduction
in spurious silica modes below −0.5 THz.

**Against which control?** [Forces](bend90_force.csv), [vs mask](bend90_conditional.csv):
mixed loses 0.67 [+0.17,+1.27] low; general and rare unresolved.
[Vs original](bend90_paired.csv): mixed loses 1.32 low and 1.15
rare, both resolved. Even masking loses 1.21 on rare. Isolate
the paired update from replay before increasing supervision.

[Checks](bend90_selection.csv): 3/9, 0/9, 3/9 small STO Verlet
passes respectively, all large pass. Mixed seed 43 nominal and eager
stress 1.5853e−7 vs 1e−7. [PBEsol check](bend90_stress.csv) fails
seed 44 mixed, 1.6874e−7 vs 1.6394e−7. Retain the rejection and
finish diagnostics on its original checkpoint and predictions. No
promotion.

### Can a smaller site model match shared wide in less time?

S1-B K5, shared vs rank eight (437,877 vs 516,893 parameters),
and shared S1-D K6 reference. Same E12 protocol as the V30 study.
[Draws](compact81_curves.csv), [final checks](compact81_selection.csv),
[per-fit force](compact81_force.csv), [paired](compact81_paired.csv).

| Model | General | Rare | Low | Small STO / 9 |
|---|---:|---:|---:|---:|
| K5 shared | 233.06 | 385.31 | 170.65 | 4 |
| K5 rank eight | 228.47 | 377.49 | 163.98 | 3 |
| K6 shared | 228.52 | 378.27 | 166.69 | 1 |

All three resolve vs compact shared. [Vs K6](compact81_vs_wide.csv)
none resolve (not an equivalence test). Training 132.55 vs 164.14 s
on Ada, 157.41 vs 200.90 on A4000. K5 site modification alone:
5 ps mirrored 5k STO [Ada](compact81_ada.csv) 157.56 → 157.63,
[A4000](compact81_ampere.csv) 211.76 → 211.75 ns/atom-step, no
speed claim across separately scheduled runs. Both compact arms pass
15/15 numerical and 3/3 large starts.

[Thermal](compact81_reserve.csv): low 107.30 → 105.92 [−2.58,−0.28],
high 588.33 → 602.24 unresolved, vs 553.16 for shared wide. [Source
groups](compact81_reserve_sources.csv), [influence](compact81_influence.csv).
[WBM](compact81_pressure_summary.csv) 25/150 GPa forces 132.79/376.12
and ΔH MAE 147.49, unresolved vs compact shared. [IDs](compact81_pressure_files.csv),
[errors](compact81_pressure_errors.csv). [NIMS](compact81_phonon.csv):
OMat Si/STO/silica 1.387/1.386/1.368 → 1.198/1.250/.965 THz.
This is a candidate for the cheaper tier, not a fully qualified model.

### Replicated E100 adaptive model: fitting versus generalization

Compare final EMAs from seeds 42–44. **Joint** change: rank eight,
mode 0 → rank 16, mode 9. The [seed-42 comparison below](#adaptive-rank-16-after-100-epochs)
isolates mode at rank 16, this one does not. Same 2,019,167 available
frames and exact per-epoch draw, atom and edge counts within each seed.
409,600 updates per fit; no model averaging. [Curves](long105_curves.csv)
and [selection](long105_selection.csv). Train time Ada 1,483.57 →
1,688.47 s, A4000 mean 1,820.39 → 2,072.28 s. At each control's
terminal time the adaptive run had completed 87 epochs. Median joint
validation force RMSE over the last ten epochs at those budgets:
249.83/254.15/250.91 → 240.63/239.12/241.33 meV/Å.

| Full force mask | Rank 8 | Adaptive | Δ RMSE, paired 95% | MAE, rank 8 → adaptive |
|---|---:|---:|---:|---:|
| General OMat24 | 214.64 | 210.01 | −5.72 to −3.61 | 139.08 → 135.65 |
| Rare non-H high | 356.16 | 349.18 | −15.72 to +2.45 | 243.40 → 237.63 |
| MatPES low | 150.79 | 145.67 | −11.32 to +1.52 | 80.46 → 77.73 |

[Per fit](long105_force.csv), [paired formulas](long105_paired.csv).
Only the general RMSE contrast resolves on full masks. On common
support rare improves 350.51 → 335.90, not the headline definition.
[By element](long105_elements.csv) lower SSE on 67/78, 52/74 and 54/78
respectively. Largest rare regression is F. [Rare p99](long105_residual.csv)
1,189 → 1,146. Matched [2,046 seen vs development pairs](long105_train_gap.csv)
210.84 vs 210.14, Δ dev − TRAIN −0.70 [−13.03,+12.10]. No evidence
that the remaining general error is mainly novel structures.

[Same external predictions](long105_models.csv), [same sites](long105_external.csv):
adaptive minus ILMlip OAM-M +4.05 [+1.51,+6.71] general, +10.87
[−0.88,+23.98] rare, −9.56 [−23.03,+3.35] low. Low MAE is lower,
−6.52 [−11.80,−1.58]. General RMSE still +61.96 vs DPA4 Mini and
+89.62 vs GRACE-3L-OMAT-large. No common speed measurement implied.

- [Thermal](long105_reserve.csv): overall 152.33 → 147.94, new
  formulas 116.41 → 110.35, both resolved. [High sites](long105_reserve_sources.csv)
  593.69 → 568.80 unresolved, Δ +3.94 [without BeH₂Sb](long105_influence.csv).
- [Displacement](long105_curvature.csv), [SSE by formula](long105_per_formula.csv):
  OMat 0.18120 → 0.16992 eV/Å² (fixed-fit formula interval
  −0.01930 to −0.00363), MatPES 0.24561 → 0.24042 unresolved.
  [NIMS](long105_phonon.csv) OMat Si/STO/silica 1.861/1.102/0.578 →
  1.428/1.046/0.735 THz. Spurious silica modes below −0.5 THz rise
  from 2 to 16 over three fits.
- [WBM](long105_pressure_summary.csv): 150 GPa pressure RMSE
  14.71 → 19.35 GPa [+1.76,+7.87]. ΔH-span MAE and force changes
  unresolved. [Frame errors](long105_pressure_errors.csv), [files](long105_pressure_files.csv).
  Both arms pass 15/15 numerical and 3/3 large starts, but small STO
  Verlet **3/9 → 0/9**. Keep the site baseline; no promotion.

### Adaptive rank 16 after 100 epochs

**First matched pair, not a promotion.** Start both fits from scratch as
in the guarded V24 run, seed 42, draw seed 42, `--site-rank 16`. Change
only `--message-pass 0` to `9` (adaptive). Use the final EMA, not a
panel-selected checkpoint. [Training](current94_curves.csv) matches all
100 draw hashes and both edge counts at every epoch. RTX 4000 Ada:
1,525.71 → 1,688.47 s. [Mirrored 5 ps windows](current94_ada.csv), 5,000
moving STO atoms, 1 fs Verlet: 183.83 → 207.79 ns/atom-step, +13.0%.
Identical reported storage, 219,217,920 bytes. Neither is an A100 result.

| Force component RMSE | Site | Adaptive | Δ, formula 95% | Adaptive − ILMlip OAM-M, 95% |
|---|---:|---:|---:|---:|
| General | 213.21 | 211.16 | −3.90 to −0.34 | +2.49 to +8.10 |
| Rare | 355.77 | 343.04 | −23.20 to −2.90 | −7.44 to +17.63 |
| Low | 150.74 | 143.43 | −14.80 to −0.44 | −24.81 to +0.30 |

[Per fit](current94_force.csv) · [within architecture](current94_paired.csv) ·
[matched external](current94_external.csv) · [tails](current94_residual.csv) ·
[identities](current94_models.csv). Same stored external forces as the
three-seed comparison, not equal training exposure. Low MAE falls to
77.93 vs OAM-M 84.25 [Δ −11.43, −1.28]; do not claim a low RMSE win.
Rare p99 falls 1,152.64 → 1,110.84, still above OAM-M 1,086.17.
On the [2,046 matched structures per side](current94_gap.csv), adaptive
TRAIN 210.42 vs development 211.28, difference −11.48 to +13.52.
The improvement does not look confined to memorizing those examples.

**Transfer is mixed.** [Differential response](current94_curvature.csv)
on [paired displacements](current94_per_formula.csv) improves .2549 →
.2412 MatPES and .1759 → .1639 OMat. [NIMS](current94_phonon.csv)
frequency RMSE improves for Si and silica but regresses for STO on both
heads. OMat silica has a spurious mode at −2.14 THz. [Thermal](current94_reserve.csv)
all 147.90 → 147.24, new formula Δ −5.61 to −.76. [High sites](current94_reserve_sources.csv)
542.87 → 621.70 [Δ −12.65,+154.33]; [omitting BeH₂Sb](current94_influence.csv)
shrinks Δ +78.83 to +5.61. This is not the rare-contact panel.
[Pressure](current94_pressure_summary.csv) does regress: 150 GPa pressure
RMSE 14.47 → 20.34 GPa [Δ +2.08,+10.08], 25→150 GPa ΔH MAE 129.40 →
170.09 meV/atom [Δ +14.74,+67.78]. [Frames](current94_pressure_errors.csv)
and [hashes](current94_pressure_files.csv). Test broad pressure replay
before adding more parameters.

[Checks and digests](current94_selection.csv): 3/5 → 5/5, both pass
5,000-atom STO 10 ps, small STO 1/3 → 0/3. [Six more velocities](current94_dyn.csv)
per system at 1 fs, 10 ps, adaptive: Verlet passes 2/6 STO-40, 0/6
Si₁₂O₄ (worst 1.035 meV/atom). LOB4 passes all 12, worst .00804,
but takes 30,002 evaluations instead of 10,001. No Verlet cost claim
for the passing integrator. Apply .02 meV/atom to every trajectory.

### Does an adaptive fit recover pressure response with broad replay?

**Yes for transfer, no for deployment.** Start from the adaptive E100
seed-42 checkpoint above. Reuse the [matched slots](#broad-pressure-continuation-match-the-replay-eligibility-too)
and [thermal quartiles](hot67_selection.json). Both arms append the
same 8,192 3,000 K OMat frames twice at the protected end (245,709
slots). Append 8,192 additional MatPES F+stress-only frames: **quiet**
or **50 GPa**, matching atom counts and replay eligibility. No pressure
energies. `--load-ckpt`, fresh guarded SOAP, draw seed 1742, 65,536
quiet repeats, batch 256, EMA .98, LR .0001 → .00001 in four sampled
epochs. [Work](heated102_curves.csv): 16,384 updates, 4,194,304 frames,
54,375,248 atoms per arm, 71.44 vs 71.65 training seconds on 4000 Ada.
Same indices, not same geometries or neighbor counts.

| WBM metric, 128 formulas | Quiet | 50 GPa | Δ, paired 95% |
|---|---:|---:|---:|
| 25 GPa force RMSE (meV/Å) | 132.99 | 126.50 | −11.72 to −1.03 |
| 150 GPa force RMSE (meV/Å) | 480.99 | 469.39 | −24.35 to −0.54 |
| 150 GPa pressure RMSE (GPa) | 20.82 | 18.46 | −3.31 to −1.36 |
| ΔH MAE over 25→150 GPa (meV/atom) | 170.62 | 138.12 | −47.98 to −18.21 |

[Pressure summary](heated102_pressure_summary.csv), [frame errors](heated102_pressure_errors.csv),
[file identities](heated102_pressure_files.csv). Pressure recovery is
partial vs the original nonadaptive fit. [Ambient](heated102_force.csv)
210.87 / 344.41 / 142.54 → 210.89 / 344.34 / 142.45. No resolved
change [between arms](heated102_paired.csv) or [vs E100](heated102_parent.csv).
[Thermal all](heated102_reserve.csv) 145.30 → 145.12; [high sites](heated102_reserve_sources.csv)
613.47 → 608.44, [Δ omitting BeH₂Sb](heated102_influence.csv) only −.89.
This comparison does not isolate the effect of hot replay itself.

[No promotion](heated102_selection.csv): 5/5 → 2/5 numerical probes.
The 50 GPa checkpoint misses stress on nominal, eager and 0.8 Å;
nominal maximum 1.372e−7 vs 1e−7 eV/Å³. STO-40 Verlet 2/3 → 1/3;
both pass STO-5k. [Phonons](heated102_phonon.csv): both OMat heads
have nine spurious silica modes below −0.5 THz.

### Is the final reciprocal pair pass dispensable?

**Not with the V31 field readout.** In this [matched E12
pilot](field97-grade_paired.csv) replace the final P14 pair traversal
with a nonlinear site contraction after the equivariant gather. Keep
the V30 rank-16 S1-D trunk and setup (seed 44, Ada, centered SOAP,
4.2 / 5.2 Å, no warp, switch 2). The default and adaptive controls are
the existing seed-44 packet fits, not two new fits.

| Message mode | General | Rare | Low | Training s |
|---|---:|---:|---:|---:|
| 0 reciprocal | 220.90 | 369.37 | 154.75 | 184.86 |
| 9 adaptive then reciprocal | 219.14 | 360.12 | 156.72 | 205.27 |
| 10 field only | 223.09 | 366.29 | 161.60 | 180.50 |

[Work](field97-grade_curves.csv), [forces](field97-grade_force.csv),
[checks](field97-grade_selection.csv). All three pass all five numerical
checks and the 5,000-atom gate, but only 1/3 small STO starts each.
Relative to 0, mode 10 worsens general +2.19 [+0.73,+3.70] and low
+6.86 [+0.43,+13.54] meV/Å. Neither its rare gain nor superiority of
an arbitrary pair readout is established. **Stop this version**, even
though it trains faster. No whole-MD speed claim. In e7a0630 the
FP32 field pullback uses 44 registers, reverse gather 95, both with
zero stack on sm86/89. Trained 40-atom eager evaluation clean under
memcheck and racecheck on sm86; not an MD stability test.

### Does transport still help the direct matrix?

Hold the [direct control](#does-a-direct-site-matrix-earn-its-parameters)
fixed; add `--message-pass 9` at rank 64, 972,631 parameters. Three
paired E12 comparisons, including rather than re-counting the first
two pilots. [Paired formula intervals](full96_paired.csv), [per
fit](full96_force.csv), [training curves](full96_curves.csv).

| Full mask | RMSE direct → adaptive | 95% Δ RMSE | MAE direct → adaptive |
|---|---:|---:|---:|
| General | 218.48 → 217.01 | −2.33 to −0.63 | 142.07 → 140.85 |
| Rare | 359.00 → 356.77 | −5.82 to +1.26 | 247.35 → 245.85 |
| Low | 155.10 → 152.96 | −5.48 to +1.19 | 82.54 → 81.81 |

The general effect reverses on seed 44. Mean A4000 training time
244.10 → 267.50 s; Ada 197.45 → 219.44 s. [Mirrored 5k STO Ada](full96_ada.csv)
seed 44, 5 ps windows, same protocol as rank 16: 182.93 → 206.30
ns/atom-step, sampled device bytes 219,217,920 → 221,315,072.
[Numerical](full96_selection.csv) 15/15 each, small 1 fs Verlet
3/9 → 4/9, large all pass; MatPES stress 9.51 → 9.98 meV/Å³.

- [Thermal reserve](full96_reserve.csv): overall 154.72 → 153.37
  [−2.70,−0.07], new formula 116.40 → 113.51 [−4.51,−1.26],
  high unresolved. [Influence](full96_influence.csv) and [sources](full96_reserve_sources.csv).
- [PBEsol displacement](full96_curvature.csv), [per formula](full96_per_formula.csv):
  MatPES 0.2763 → 0.2605 [−0.0224,−0.0083] eV/Å²;
  OMat 0.1863 → 0.1846 unresolved. [NIMS](full96_phonon.csv)
  STO frequency RMSE worsens on **both** heads, 1.702 → 1.826 and
  1.033 → 1.175 THz. OMat silica modes below −0.5 THz rise 11 → 16.
- [WBM](full96_pressure_summary.csv): neither 25/150 GPa forces
  nor ΔH resolves ([IDs](full96_pressure_files.csv), [frames](full96_pressure_errors.csv)).
  This does not justify scaling direct transport over rank 16.

### Does a direct site matrix earn its parameters?

**A modest improvement at fixed clocks, with a pressure regression.**
From 0651056, evaluate `--site-rank 32` vs `64` (direct additive
matrix, no right factor). 912,871 → 955,367 weights. Start from the
same rank-32 draw, multiplying it out for the direct parameterization.
No extra neighbor passes or MD adapter. Both the hypothesis class and
the optimizer coordinates change. S1-D, mode 0, same paired E12
protocol, seeds 42/43 on A4000 and 44 on Ada, new fits in this build.

| Force mask, meV/Å | Rank 32 | Direct | Paired Δ RMSE, 95% | MAE, 32 → direct |
|---|---:|---:|---:|---:|
| General | 219.69 | 218.48 | −1.82 to −0.61 | 142.73 → 142.07 |
| Rare heavy contacts | 362.04 | 359.00 | −5.93 to −0.23 | 248.59 → 247.35 |
| Low MatPES | 156.19 | 155.10 | −3.55 to +1.47 | 82.89 → 82.54 |

[All masks](dense93_paired.csv), [per fit](dense93_force.csv).
Both OMat changes have the same sign across all seeds. Low does not:
seed 44 loses 5.06. [Gates](dense93_selection.csv) 12/15 → 15/15
numerical, small STO 5/9 → 3/9, all six large STO pass. [Training](dense93_curves.csv)
243.29 → 244.10 s mean A4000, 197.42 → 197.45 s Ada. Matched 5 ps
[5k STO Ada](dense93_ada.csv), seed 44, eight windows per arm as
below: 182.82 → 183.40 ns/atom-step, equal sampled bytes. No A100
inference. [Seed-44 pilot](dense93-44_paired.csv) is included in
these aggregates, not independent.

- [Thermal](dense93_reserve.csv): overall 154.80 → 154.72,
  high 538.56 → 547.22; no resolved improvement.
  [Leverage](dense93_influence.csv), [source groups](dense93_reserve_sources.csv).
- [Displacement response](dense93_curvature.csv) unresolved on
  [both heads](dense93_per_formula.csv). Nevertheless all six
  [pooled NIMS frequency RMSEs](dense93_phonon.csv) improve.
  OMat Si/STO/silica 1.037/1.145/0.906 → 0.862/1.033/0.783 THz.
  Silica modes below −0.5 THz fall 22 → 11; DFT: zero.
- [WBM pressure](dense93_pressure_summary.csv): 25/150 GPa force
  130.94/390.26 → 138.01/421.11, both differences unresolved.
  Enthalpy-difference MAE **worsens** 146.51 → 168.26 meV/atom
  [Δ +8.09,+36.51]. [Frame errors](dense93_pressure_errors.csv),
  [inputs](dense93_pressure_files.csv). No production promotion.

A [separate Ada seed-44 pilot](joint95-44_paired.csv) adding
adaptive transport to the earlier rank-32 control improves neither
OMat mask conclusively (general −0.69, rare +0.09).
[Checks](joint95-44_selection.csv) worsen 5/5 → 4/5 numerical and
3/3 → 1/3 small Verlet. Test whether the message readout can
replace the reciprocal pass instead of paying for both.

### Capacity or a second interaction after specialization?

Use the same centered SOAP E12 protocol as the site screen: three
paired final EMAs per comparison, 49,152 updates, 12,582,912 presentations.
These are **two separate** reruns of rank 16. Pool squared errors across
fits, resample formulas together. Component force RMSE in meV/Å.

| Comparison | General | Rare | Low | Numerical | STO-40 Verlet |
|---|---:|---:|---:|---:|---:|
| Site 16 | 220.91 | 364.18 | 156.31 | 14/15 | 2/9 |
| + adaptive transport | 218.58 | 358.69 | 155.10 | 13/15 | 3/9 |
| Site 16, second cohort | 220.68 | 364.42 | 158.22 | 15/15 | 3/9 |
| Site 32 | 219.24 | 361.71 | 156.87 | 15/15 | 5/9 |

All twelve large-cell 10 ps starts pass. Each clock below is a separate
5,000-atom STO whole-MD comparison on RTX 4000 Ada, seed-44 fits, 1 fs
Verlet, 250 warm + 4,750 measured steps, mirrored same-process ABBA
and BAAB in swapped assignments. Means of eight windows, peak sampled
219,217,920 device bytes. Not A100 or a 10 ps qualification.

**Adaptive.** V30 rank 16 (`--message-pass 0` vs `9`); A4000 seeds
42/43, Ada 44. [Intervals](packet86_paired.csv) −3.17 to −1.45
general, −10.03 to −1.35 rare, −3.98 to +1.70 low. [Both OMat masks
improve in each pair](packet86_force.csv). [MatPES stress](packet86_selection.csv)
worsens 7.56 → 8.77 meV/Å³. All three live misses are seed-43
stress: contact in both arms plus adaptive nominal. [Training](packet86_curves.csv)
223.33 → 247.84 s on A4000, 184.86 → 205.27 on Ada.
[MD](packet86_ada.csv) 184.03 → 208.06 ns/atom-step.

- [Thermal reserve](packet86_reserve.csv): overall 158.35 → 154.43,
  new formula 118.74 → 114.99, low 101.61 → 99.77, high 588.62 →
  551.30. Intervals exclude zero even for high (−49.92 to −20.29).
  [Omit any one high formula](packet86_influence.csv) and retain
  31.28–42.14 of improvement. [Source breakdown](packet86_reserve_sources.csv).
- [PBEsol displacement response](packet86_curvature.csv), [paired
  formula losses](packet86_per_formula.csv): MatPES 0.2842 → 0.2616
  and OMat 0.1901 → 0.1820 eV/Å², both resolved. [NIMS](packet86_phonon.csv)
  OMat Si improves 1.094 → 0.745 THz, but STO worsens 1.136 → 1.245
  and silica modes below −0.5 THz rise 24 → 29. [Pressure](packet86_pressure_summary.csv)
  150 GPa forces 369.06 → 368.62 unresolved. [Frames](packet86_pressure_errors.csv),
  [files](packet86_pressure_files.csv). Take to guarded E100, not deployment.

**Increased rank.** Seeds 42/44 on Ada, 43 A4000. [Intervals](site88_paired.csv)
−2.11 to −0.76 general, −6.74 to +1.08 rare, −3.86 to +1.22 low.
[Forces](site88_force.csv), [selection](site88_selection.csv),
[training](site88_curves.csv) 181.52 → 197.70 s Ada, 223.68 → 242.98
A4000. [MD](site88_ada.csv) 183.78 → 184.47 ns/atom-step. Same
packed shape, no demonstrated speedup.

- [Thermal](site88_reserve.csv): overall 157.70 → 156.02 and new
  formula 118.74 → 117.46 both narrowly resolve. High 578.30 →
  531.30 does not; the gain falls to 10.82 without BeH₂Sb.
  [Sensitivity](site88_influence.csv), [sources](site88_reserve_sources.csv).
  [WBM](site88_pressure_summary.csv) 25 GPa force 141.89 → 126.80,
  150 GPa 388.11 → 394.33, neither resolved. [Frames](site88_pressure_errors.csv),
  [checksums](site88_pressure_files.csv).
- [Neither head](site88_curvature.csv) resolves on [displacement
  response](site88_per_formula.csv). [Phonons](site88_phonon.csv)
  improve on Si but worsen on STO and silica in both heads. A single
  compact K4 P14 Stage-B smoke on A4000 increased synthetic training
  force 547.92 → 640.21 despite exact initialization and freezing.
  [16 additional cases](site88_freeze.csv) pass unchanged; do not
  count them as undoing the original failure.
- [249 SVDs](site88_spectrum.csv), median participation 10.89.
  [Frozen truncation](site88_intervention.csv) to 16 retains 95.72%
  of squared norm at median yet raises general RMSE by 126.04;
  at 24, 99.77% retained still costs 18.71. At 31 the loss is
  0.021 [−0.001,+0.042]; all 32 reconstruct predictions within
  0.002 RMS. Sensitivity of trained factors does not imply a
  retrained wider model wins. Test a direct matrix control.

Seed-44 pilots are **not extra replicates**: [rank](site88-44_paired.csv),
[transport](packet86r16-44_paired.csv), [warp](rad88-44_paired.csv).
Only `--warp1 1.5` changes in the last one: 220.69/364.49/156.37 →
220.17/363.15/162.35, none resolved. [MatPES response](rad88-44_curvature.csv)
improves, [OMat](rad88-44_per_formula.csv) does not resolve. Stop this
warp line. Response CSVs sometimes name a different reference in a
row; use per-formula SSE with the matched arm to compare.

### Can the response update transfer without replay drift?

The masked replay continuation also changes predictions. Subtract its
EMA from the paired-supervision EMA, not from the labels. Following
[Ilharco et al.](https://arxiv.org/abs/2212.04089), form **one**
native checkpoint per dose: `lift(parent) + λ (mixed − mask)`.
Lift the E100 rank-eight parent with the continuation's vocabulary,
E0 and normalization; clone `pbesol` from `matpes`. Require the two
continuations to share layout and references. Use the paired FP32
EMA difference, scale and add in double, store FP32 in live and EMA.
No inference ensemble. Three corresponding seeds at each dose.

| λ | General | Rare | Low | MatPES response | OMat response | PBEsol response |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 214.64 | 356.16 | 150.79 | 0.2456 | 0.1812 | 0.2456 |
| 0.5 | 214.64 | 356.16 | 151.12 | 0.2306 | 0.1693 | 0.2054 |
| 1 | 214.65 | 356.18 | 151.59 | 0.2163 | 0.1589 | 0.1730 |

[Force](contrast91_force.csv) in meV/Å, [response](contrast91_curvature.csv)
on PBEsol labels in eV/Å². Zero dose reproduces original-head scores.
[Against the parent](contrast91_paired.csv), full dose costs 0.002
[−0.054,+0.058] general, 0.024 [−0.146,+0.176] rare and 0.803
[+0.317,+1.388] low. Thus the point estimates meet the one-unit
budget, but the low-force interval does not establish noninferiority.
[Formula pairing](contrast91_per_formula.csv) gives full-dose changes
[−0.0403,−0.0184] MatPES and [−0.0324,−0.0130] OMat. All six
pooled [NIMS](contrast91_phonon.csv) frequency RMSEs fall, e.g.
silica OMat 0.578 → 0.348 THz but Si only 1.861 → 1.849.
[Lineage and gates](contrast91_selection.csv): 18/18, 17/18,
18/18 numerical (half-dose contact stress miss), all nine large
starts pass, but **3/9, 0/9, 1/9** small Verlet. An effective
response intervention, not an integration fix.

### Which changes still help after elemental mixing?

Two matched E12 screens, **not** a single five-way race. All final EMAs,
seeds 42/43 on A4000 and 44 on RTX 4000 Ada, same sampling, objectives,
SOAP and workloads as [the site experiment](#elemental-site-mixing-at-fixed-inference-width).
Force RMSE in meV/Å. Bootstrap formulas with all fits kept together.
All reported panels here are development panels.

**Double the rank without adding inference work.** Rerun rank eight
in the rank-16 build (ca2f638); 626,023 vs 721,639 trainable weights.
Do not recycle the previous rank-eight fits as independent replicates.

| Rank | General | Rare | Low | Small STO Verlet | Mean train s, A4000 / Ada |
|---|---:|---:|---:|---:|---:|
| 8 | 223.29 | 367.83 | 159.86 | 5/9 | 218.33 / 175.16 |
| 16 | 221.18 | 363.51 | 158.89 | 5/9 | 223.48 / 180.38 |

[Paired](rank79_paired.csv) Δ intervals: [−2.92,−1.27],
[−7.96,−0.56], [−5.18,+3.88]. [Per seed](rank79_force.csv), general
and rare improve in all three pairs. [Draws](rank79_curves.csv),
[gates](rank79_selection.csv): 30/30 numerical, 6/6 large STO.
S1-D sm_89 dual site reverse went from 48 to 64 registers, no local
loads/stores in either binary. The two orientations of each effective
matrix still have the same size. Mirrored whole-step 5 ps windows,
5,000 STO atoms, 250 warm steps: [A4000](rank79_ampere.csv)
250.75 → 250.06 and [RTX 4000 Ada](rank79_ada.csv) 183.41 → 183.25
ns/atom-step. The differences are below 0.3%; treat as a tie.

[Reserve](rank79_reserve.csv): low 102.55 → 101.48 [−1.95,−0.22].
Neither high 580.17 → 544.39 nor new formulas 119.39 → 119.08 resolve.
[Sources](rank79_reserve_sources.csv), [leverage](rank79_influence.csv).
[WBM](rank79_pressure_summary.csv) 25/150 GPa forces 136.03/352.97 →
141.15/371.76, neither resolved. [Frames](rank79_pressure_errors.csv),
[files](rank79_pressure_files.csv). [Phonon RMSE](rank79_phonon.csv)
improves on five of six head/material combinations, but MatPES STO
worsens 1.842 → 1.905 THz and the same head predicts 10 → 15 silica
modes below −0.5 THz across the three fits (DFT: zero). Worth a longer
test, not a basis for defaulting to larger rank.

**Radial resolution × site rank.** Add only `--warp1 1.5` to the two
original arms below. [Same exposures](site78_curves.csv),
[per-fit forces](site78_force.csv), [gates](site78_selection.csv),
[paired vs shared](site78_paired.csv).

| Warp / rank | General | Rare | Low | Thermal high | Small STO Verlet |
|---|---:|---:|---:|---:|---:|
| 0 / 0 | 228.52 | 378.27 | 166.69 | 553.16 | 1/9 |
| 0 / 8 | 223.21 | 367.88 | 159.69 | 593.93 | 2/9 |
| 1.5 / 0 | 228.10 | 375.48 | 165.57 | 535.41 | 2/9 |
| 1.5 / 8 | 222.61 | 363.74 | 157.06 | 507.92 | 4/9 |

Adding the warp [at rank eight](site78_vs_rank8.csv) has unresolved
primary differences [−1.57,+0.34], [−8.49,+0.42], [−5.90,+0.71].
But on [thermal high](site78_cond_reserve.csv), 240 atoms, 29 formulas,
the reduction is 86.01 [4.32,172.02]. It is at least 24.48 omitting
any one formula, including BeH₂Sb. These are **not** rare-contact labels.
[All arms](site78_reserve.csv), [influence](site78_influence.csv),
[by source](site78_reserve_sources.csv), [conditional influence](site78_cond_influence.csv),
[conditional sources](site78_cond_reserve_sources.csv).

- [By element](site78_elements.csv), 38/78 general, 50/74 rare and
  35/78 low improve with warp at rank eight. Rare p99 1,203 → 1,190.
  [By geometry](site78_distance.csv), the 630 low-force sites with a
  nearest periodic neighbor below 1.25 Å improve 259.83 → 242.44;
  540 at 2.75–3.00 Å **worsen** 72.76 → 76.50. Shorter than 1.75 Å
  accounts for more than the entire net general reduction in SSE.
  Nearest neighbor within 4.2 Å, including periodic self-images, not
  necessarily the rare pair. Bins are left-inclusive, no neighbor
  enters the last bin, formulas can span bins. Parallel SSE projects
  along the nearest bond, ties ordered by species and Cartesian offset.
  Separate exploratory partitions, no multiplicity correction.
- [Phonons](site78_phonon.csv): Si improves on both heads but **four
  of six** pooled frequency RMSEs worsen. [Pressure](site78_pressure_summary.csv):
  versus shared unwarped, 25→150 GPa enthalpy-difference MAE improves
  170.60 → 151.20 meV/atom [−36.83,−1.68], but force RMSE point
  estimates worsen at both pressures (140.81/370.83 → 150.76/412.72).
  [Frames](site78_pressure_errors.csv), [hashes](site78_pressure_files.csv).
- Both warped arms pass 15/15 numerical and 3/3 large starts each.
  Same mirrored 5 ps windows as below, changing warp at rank eight:
  [A4000](site78_ampere.csv) 250.03 → 251.60, [Ada](site78_ada.csv)
  181.49 → 182.39 ns/atom-step.

The gain is concentrated in short bonds. Test whether a **bounded
pair-dependent rational warp** retains the gain without costing long
bonds or frequency accuracy. Compare to both zero and uniform shift;
the earlier covalent quartic changes polynomial order as well.

**Bounded control (seed 44 only).** Keep S1-D rank eight and the E12
budget, change the rational warp from zero to
`clamp((2.5 Å / (Ri + Rj))² − 1, 0, 1.5)` per pair. Compare zero /
uniform 1.5 / bounded: general 222.75 / 222.58 / 222.15, rare
369.97 / 365.75 / 368.17, low 158.96 / 160.50 / 159.16. No clear
gain over zero. Bounded passes 1/3 small starts and only 3/5 numerical
probes: nominal and eager fail the same stress comparison. Do not
scale it. [Work](cap44_curves.csv), [forces](cap44_force.csv),
[paired](cap44_paired.csv), [gates](cap44_selection.csv).

### Does the inward warp still help at 100 epochs?

Seed 42, guarded SOAP, **identical** exposure and number of updates
to the site pilot above. No change to cutoff or radial order. In
order: V24 / site rank eight / rank eight + `--warp1 1.5`.
[Curves](warp87_curves.csv), [checks](warp87_selection.csv),
[errors](warp87_force.csv), [vs V24](warp87_paired.csv),
[conditional on site rank](warp87_conditional.csv).

| Full mask, force RMSE | V24 | Rank 8 | Rank 8 + warp | Warp alone, Δ 95% |
|---|---:|---:|---:|---:|
| General | 219.70 | 214.05 | 213.83 | −1.8 to +1.4 |
| Rare | 358.43 | 353.02 | 351.11 | −10.7 to +6.6 |
| Low | 159.18 | 152.03 | 148.97 | −9.3 to +3.5 |

Relative to V24, general and low resolve. **No main mask resolves
against the unwarped site model.** MatPES stress RMSE 7.96 / 10.91 /
7.10 meV/Å³. All three pass all five numerical probes and large-cell
Verlet; **0/9** STO-40 Verlet starts at 1 fs.

- [Thermal](warp87_reserve.csv): overall 154.96 / 152.64 / 149.80,
  low 100.04 / 98.71 / 97.23, high 684.26 / 559.86 / 477.72.
  The high gain from warp alone drops from 82.14 to 13.61 without
  BeH₂Sb; keep the formula. [Influence](warp87_influence.csv),
  [sources](warp87_reserve_sources.csv), [vs rank eight](warp87_cond_reserve.csv),
  [conditional influence](warp87_cond_influence.csv),
  [conditional sources](warp87_cond_reserve_sources.csv).
- [PBEsol displacement response](warp87_curvature.csv), same 256
  PhononDB development formulas, **not** a functional match:
  OMat head 0.1729 / 0.1764 / 0.1628 eV/Å². [One row per formula](warp87_per_formula.csv):
  vs unwarped site rank, paired 4,000 draws (seed 20261217), Δ
  −0.0261 to −0.0014. MatPES head 0.2340 / 0.2415 / 0.2295,
  Δ −0.0256 to +0.0019. [NIMS phonons](warp87_phonon.csv):
  Si OMat frequency RMSE 1.138 / 2.466 / 1.027 THz; both heads
  improve vs site alone on Si and STO but worsen on silica.
- [WBM](warp87_pressure_summary.csv): 150 GPa force RMSE
  393.98 / 425.12 / 447.43; differences vs V24 unresolved, not
  evidence of improved compression. [Per frame](warp87_pressure_errors.csv),
  [hashes](warp87_pressure_files.csv). Keep warp for curvature
  replication, not as a pressure remedy.

### How much error changes with seed?

[Same saved predictions](spread85_files.csv), **within** six paired
three-fit groups (V24 E100, shared/site/joint E12 and a separate E12
rank 8/16 comparison). Compare the pooled single-fit RMSE to averaging
three force vectors before scoring. [Estimates](spread85_summary.csv):
mean cross-seed residual cosine 0.917–0.924 on general. Rank 16 E12
221.18 / 363.51 / 158.89 becomes 215.30 / 350.63 / 151.63, still
well above target. Not a single-model result. `spread_fraction` is
within-seed-group variance divided by MSE; `cross_ratio` is mean
off-diagonal inner product divided by MSE. Intervals use 2,000
paired draws of reduced formulas.

For each held seed rank formulas by mean squared difference of the
other two predictions per site. The top tenth (rounded up) accounts
for 29.0 / 25.7 / 50.2% of held-seed SSE on 9.6 / 10.5 / 14.6% of
the sites for rank 16. Average the three held-seed fractions. This
is a development diagnostic, not a selection or retraining gain.

### Elemental site mixing at fixed inference width

**Advance to a longer pilot, not production.** Compare V24 and
[V30](ARCHITECTURE.md#element-specific-mixing-before-the-nonlinearity)
with `--site-rank 0` vs `8` before SiLU. Same S1-D, switched P14,
unwarped phase, 2,019,167 available examples, centered blocked SOAP,
12 epochs, 49,152 updates, 12,582,912 presentations. 530,407 vs
626,023 weights. Seeds 42/43 on A4000 and 44 on RTX 4000 Ada, same
device within pairs. Compare paired arms, not another cohort's control.
Final EMA, pooled squared errors, no ensembling. The 95% intervals
resample groups of data, **not training seeds**.

| Mask | Shared | Rank 8 | Paired Δ, 95% | Elements improved |
|---|---:|---:|---:|---:|
| General OMat24 | 228.52 | 223.21 | −6.69 to −4.11 | 74/78 |
| Rare heavy contacts | 378.27 | 367.88 | −15.06 to −5.60 | 51/74 |
| Low MatPES | 166.69 | 159.69 | −10.36 to −3.43 | 50/78 |

All three effects have the same sign in every seed. [Force](site75_force.csv),
[paired intervals](site75_paired.csv), [work and curves](site75_curves.csv),
[checks and checkpoints](site75_selection.csv). General MAE drops
148.48 → 145.01 and absolute component p99 drops 800.30 → 784.04.
On rare contacts p99 falls 1,272.16 → 1,203.22 but component bias
along the reference sign becomes more negative, −19.54 → −22.55.
[Element totals](site75_elements.csv) pool over fits; improvement
counts are descriptive, not individual significance tests.

[Thermal development](site75_reserve.csv): overall 161.19 → 158.83,
new formulas 121.85 → 119.40, low 105.58 → 102.85. The 29 high-force
formulas go **553.16 → 593.93** (Δ interval −29.10 to +120.25).
Without BeH₂Sb the change is −16.17. Do not remove that formula
or claim resolved high-temperature transfer. [Influence](site75_influence.csv),
[source split](site75_reserve_sources.csv). Five of six pooled head ×
material [phonon RMSEs](site75_phonon.csv) improve, but STO MatPES
worsens 1.536 → 1.736 THz. MatPES stress also worsens on two seeds,
notably 7.736 → 11.737 meV/Å³ on seed 43.

**Cost at fixed work.** A4000 training mean 200.90 → 218.16 s,
Ada 164.14 → 177.97 s. Whole-step means below include list rebuilds,
integration and observables. MatPES, 5,000 moving STO atoms, 300 K
start, velocity seed 42, 1 fs Verlet, 0.5 Å skin, 250 warm and 4,750
timed steps per window. Eight windows per arm, mirrored ABBA/BAAB,
both construction orders. No claim for A100 or for the 10 ps gate
from these 5 ps windows.

| GPU / fit seed | Shared ns/atom-step | Rank 8 ns/atom-step | Peak sampled device bytes, both |
|---|---:|---:|---:|
| [A4000 / 42](site75_8_ampere.csv) | 249.984 | 251.075 | 219,086,848 |
| [4000 Ada / 44](site75_8_ada.csv) | 181.437 | 181.177 | 219,217,920 |

The difference is under 0.5% in both trials, with opposite signs.
Both trained rank-eight probes were clean under memcheck and racecheck.
Complete numerical gates improve 12/15 → 15/15, including two real
contacts per fit. Large STO 3/3 in both; small STO 1/9 → 2/9.
The original 0.02 meV/atom excursion requirement still fails.

**Is rank eight used?** [SVD](site75_spectrum.csv) of each fitted
`A_Z B_Zᵀ` (249 matrices) gives median participation ratio 5.81
and median squared norm retained at rank seven 96.11%. Replace both
factors by `U sqrt(S)` and `V sqrt(S)`, zero discarded columns and
round back to FP32. Reconstructing all eight directions changes
general forces by 0.00037 meV/Å RMS. Discarding just the last changes
forces by 169.29 and raises RMSE by 56.12. Setting all corrections to
zero raises RMSE by 322.14. [Frozen interventions](site75_intervention.csv)
measure sensitivity, **not** gains from fitting at higher rank.

### Can V24 fit the residual on known structures?

The [matched sample](#is-the-omat-general-gap-mainly-unseen-chemistry)
does not separate fit capacity from competition between structures.
Restart the three guarded E100 V24 finals with `--load-ckpt` (restore
live parameters and EMA, fresh optimizer). Train **only** on the
2,046 previously seen TRAIN rows. Evaluate on their 2,046 disjoint
development partners. Split `matched_train_gap.py prepare` output by
the `group` column, preserving order; verify each frame SHA and use
the original `pairs.csv` digest. No development data in optimization.
This is a deliberately narrow fitting diagnostic, not new pretraining.

Use the OMat24 head only, seeds 42–44 matching the parents. Centered
SOAP with refresh 32, LR 0.0003 → 0.00001, EMA 0.98, force-sites 12,
batch 256, 256 full passes (2,048 updates, 523,776 presentations per
fit). Alternate execution order across seeds. Evaluate EMA after the
first pass and every eight thereafter. The frozen control changes
`--freeze-s1` only. The force-only control keeps a conservative energy
model but sets `--wE 0 --wS 0` instead of 1 and 100. All use `--wF 20`.

| Final EMA | TRAIN | Paired development | Gap, 95% |
|---|---:|---:|---:|
| E100 parent | 221.19 | 220.00 | −13.43 to +11.71 |
| Freeze S1 | 161.63 | 252.84 | +80.05 to +102.72 |
| Joint E/F/S | 82.13 | 327.83 | +232.92 to +259.23 |
| Force loss only | 75.39 | 315.52 | +229.27 to +251.24 |

[Curves](fit76_curves.csv), [paired formula bootstrap](fit76_gap.csv).
**The model can fit far more of this slice, but the improvement does
not transfer.** After just eight joint passes TRAIN is 204.94 while
development is 224.75. Freezing the first stage limits both adaptation
and damage. Removing energy and stress supervision buys only another
6.74 on TRAIN and worsens final development energy RMSE from 99.47 to
144.72 meV/atom. This does not identify a universal error floor, or
predict the result of training on more diverse structures. Reject
concentrated replay as a general-purpose remedy.

### Chemical shell phase versus the rational warp

Use nine fresh E12 fits of S1-D at equal exposure (three seeds, arm
order 012/120/201). Compare `--warp1 1.5` with `--warp1 8 --shell-phase`
1 or 2. At `t = r²/rc1²` the latter use `s = Kt²/(1−t+Kt²)`. K is 9,
or 9 times `(2.3 Å / (Ri + Rj))⁴` with that multiplier clipped to
[0.25, 4]. Keep the same C2 envelope in **t**, P14, centered SOAP,
and no inter-site field. Seeds 42/44 on Ada, 43 on A4000.

| Phase | General | Rare | Low | Thermal high |
|---|---:|---:|---:|---:|
| Rational | 228.51 | 374.06 | 165.36 | 532.51 |
| Fixed quartic | 229.94 | 375.81 | 167.31 | 722.76 |
| Chemical quartic | 227.03 | 374.27 | 161.83 | 604.43 |

[Curves](shell74_curves.csv), [forces](shell74_force.csv),
[paired](shell74_paired.csv), [gates](shell74_selection.csv).
All 45 numerical checks and nine large runs pass. Each phase clears
4/9 small STO starts. Reject the fixed quartic: general regresses
(+0.35 to +2.59), as does [thermal high](shell74_reserve.csv)
(+2.00 to +379.97). Chemistry improves general (−2.55 to −0.32)
and narrowly low (−7.02 to −0.02), not rare. The chemical high-force
estimate is unresolved (−4.22 to +160.55), +6.11 without BeH₂Sb
rather than +71.93. [Sensitivity](shell74_influence.csv) and
[source breakdown](shell74_reserve_sources.csv). [Phonons](shell74_phonon.csv):
both heads improve on silicon with chemical phases but worsen on STO.
No replacement of the standard radial basis.

### Radial resolution and conditional transport: replication

Two **separate** three-seed trials (42–44), not one factorial. Both use
V24 S1-D, 2,019,167 available examples, 65,536 low-force replay places,
centered SOAP, 12 epochs × 4,096 updates of 256. Within each trial the
per-epoch draw, structure, atom and neighbor counts agree across arms.
Final EMA, pooled squared errors, 95% paired data-group intervals
conditional on these fits. Do not treat the first V28 pilot again as
independent evidence.

**Move radial resolution inward without adding a channel.** Keep the
first envelope and second layer fixed; replace the S1 polynomial
coordinate `t = r²/rc1²` by `(1+w)t/(1+wt)` with `--warp1 w`, `--warp2 0`.
All three fits per arm ran on RTX 4000 Ada.

| w | General | Rare | Low | Small STO passes | Mean training s |
|---:|---:|---:|---:|---:|---:|
| 0 | 228.63 | 378.96 | 167.86 | 2/9 | 163.55 |
| 0.5 | 228.29 | 373.57 | 164.62 | 2/9 | 162.40 |
| 1.5 | 228.42 | 375.40 | 165.52 | 3/9 | 163.63 |

Only the mild change on rare contacts resolves (−5.39, −10.63 to
−0.88) on these three masks. [Selection](warp69_selection.csv),
[curves](warp69_curves.csv), [force](warp69_force.csv),
[paired](warp69_paired.csv). Nominal, eager, imposed and real-contact
numerical checks: 12, 15, 14 of 15, respectively. All nine large STO
runs pass. Mirrored ABBA/BAAB at 5,000 moving STO atoms, 250 warm and
4,750 measured 1 fs Verlet steps per window, medians of eight, seed 42:
[0 vs 0.5](warp69_05_ada.csv) 181.975 vs 181.208 ns/atom-step;
[0 vs 1.5](warp69_15_ada.csv) 181.966 vs 181.950. No meaningful cost
increase on this system. Not an A100 measurement.

The [thermal reserve](warp69_reserve.csv) changes the ranking.
On its 29 high-force formulas, 569.93 → 597.60 / 532.29. The mild
effect changes sign without BeH₂Sb; the stronger warp gains 37.64
(7.36–63.26) and retains 27.54–47.93 under any one-formula deletion.
Neither gain on the whole panel resolves. [Influence](warp69_influence.csv),
[source split](warp69_reserve_sources.csv). On STO the MatPES
[phonon](warp69_phonon.csv) frequency RMSE **worsens** from 1.571 to
1.794 / 1.745 THz, while the mean predicted maximum falls from 20.79
to 20.16 / 20.00 THz. Retain the stronger warp as a thermal hypothesis,
not a new default or an energy-conservation fix.

**Adapt the incoming scalar, vector and tensor field.** Using A4000
throughout, repeat `--message-pass 0` vs `9` with the original phase.
[Curves](cross74_curves.csv), [selection](cross74_selection.csv),
[forces](cross74_force.csv), [paired](cross74_paired.csv).

| Full mask | Off | Adaptive | Difference, 95% |
|---|---:|---:|---:|
| General | 228.24 | 225.85 | −3.31 to −1.50 |
| Rare | 377.49 | 372.49 | −9.21 to −0.79 |
| Low | 165.88 | 163.41 | −5.94 to +0.92 |

All 30 numerical checks and six large STO runs pass. Small STO Verlet
passes 2/9 vs 4/9, still insufficient. Mean train time rises from
200.56 to 220.05 s. All six head-by-material [phonon](cross74_phonon.csv)
RMSEs improve when pooling the three seeds. For instance, silica
mp-639741 goes from 2.068 to 1.624 THz with MatPES and from 1.236 to
0.962 with OMat24. This does not establish correct mode stability.

The [reserve](cross74_reserve.csv) improves on new formulas (121.91
to 118.53) and low force (105.83 to 103.91), but not overall.
The high-force change is +41.14 (−19.10 to +95.05); without BeH₂Sb
it is −2.24. Keep the untrimmed result. [Sources](cross74_reserve_sources.csv),
[influence](cross74_influence.csv). The replicated gains are small for
the extra whole-step cost below. Test whether chemistry can be moved
out of the edge traversal; no promotion on intervention strength.

### Conditional packet transport: engagement versus net gain

**Seed 42 pilot.** Does the receiver need a learned interaction
between its own moments and the arriving packet? Fix S1-D, P14,
centered SOAP, 12 epochs, 49,152 updates and all sampled structures
on one RTX A4000. `--message-pass` 0/5/9 means none, static or
[adaptive](ARCHITECTURE.md#conditional-packet-transport-v28-experimental).
Evaluate final EMAs. Do not select on the best validation epoch.

| Mode | General | Rare | Low | Training s | Small Verlet |
|---|---:|---:|---:|---:|---:|
| 0 | 228.42 | 374.96 | 166.31 | 200.74 | 2/3 |
| 5 | 228.38 | 377.37 | 164.80 | 219.36 | 1/3 |
| 9 | 226.24 | 372.19 | 163.57 | 219.76 | 1/3 |

[All masks](cross70_force.csv) · [versus 0](cross70_paired.csv) ·
[versus 5](cross70_static.csv) · [curves](cross70_curves.csv) ·
[hashes and physics](cross70_selection.csv). General resolves vs 0
(−2.18 [−3.84,−0.64]) and 5 (−2.14 [−4.3,−0.3]); rare and low
do not. All 15 numerical checks and all three large STO trajectories
pass. Worst small peak for mode 9 is 0.02728 meV/atom. CUDA memcheck
and racecheck on both new trained paths reported zero errors or hazards.

[Frozen V28 interventions](cross70_intervention.csv) zero the specified
rows or columns of the 16×13 matrix for **all** elements. Removing the
whole gate moves general force predictions by 188.92 meV/Å RMS and
increases RMSE by 68.47. Zeroing only output columns 0–2 (scalar),
3–10 (polar), or 11–12 (quadrupole) raises general RMSE by 61.32,
14.30 or 0.44 respectively. Zeroing input rows 3–10 (all local ×
incoming overlaps) costs 40.26; rows 6–14 (angular overlaps and
incoming angular norms) cost 5.47. These are not additive effects
or gains over retraining. The two matched controls are essential.

**Cost.** RTX A4000, 5k STO, MatPES, 1 fs Verlet, 250 warm + 4,750
timed steps, mirrored same-process ABBA/BAAB, mean of eight windows:
[static](cross70_5_ampere.csv) 250.44 → 282.31, [adaptive](cross70_9_ampere.csv)
247.48 → 283.04 ns/atom-step. All arms peaked at 219,086,848 bytes
sampled device usage, not allocation high-water. A 14.4% whole-step
penalty for less than 1% general improvement in this pilot. Replicate
adaptive, not static, before considering the extra passes.

### Is the OMat general gap mainly unseen chemistry?

**The fit error itself is large.** Match 2,046 of the 2,048 general
development frames to different OMat24 training frames from the
720,896-frame base, before seeing predictions. Match the rattling
temperature, atom count, number of elements and quarter-octave bin of
the peak reference force. Exclude all development parents and reduced
formulas on the TRAIN side. Sample a distinct parent and formula for
each match, using a reservoir over first eligible occurrences. Each
side has 27,721 atoms. This does not equate electronic states, motifs,
coordination or every aspect of difficulty.

| E100 model | Fits | TRAIN | Dev | Dev − TRAIN, 95% |
|---|---:|---:|---:|---:|
| V19 | 3 | 225.23 | 222.92 | −14.64 to +10.65 |
| V24 | 3 | 221.19 | 220.00 | −13.43 to +11.71 |
| V27 rank 4 | 1 | 219.50 | 217.89 | −14.21 to +11.42 |

[Component force RMSE](train_gap73.csv), meV/Å, squared errors
pooled over fits. Resample paired formulas, keeping fits together.
[Checkpoints and predictions](train_gap73_models.csv) include early
EMAs: E1 → E5 V24 TRAIN 368.27 → 263.11, dev 361.48 → 257.36.
Only call those early frames *eligible*, not necessarily seen.
[Actual presentations](train_gap73_visits.csv): replay `BalancedDraw`
with the original ordered pool, seed + 777, 65,536 low replays and
229,325 protected rows. All 300 per-epoch shuffle hashes agree.
Across 6,138 frame–seed pairs, 4,362 had not been drawn at E1, 1,095
at E5, **none** at E100 (14–46 visits, mean 29.87).

[Rebuild and score](../../tools/loup_f_gate1/matched_train_gap.py).
This diagnostic neither establishes a noise floor nor rules out data
scaling. It argues against treating the roughly 45 meV/Å gap to the
balanced goal as purely a generalization problem. Prioritize a reduction
in training and development error together, at fixed work. Never use
these TRAIN examples to claim independent generalization.

### Does rank four still help at 100 epochs?

**Keep as an accuracy ablation, not the next default.** One full
from-scratch seed 42, guarded SOAP on the same RTX 4000 Ada.
[All 100 draws](tp100b_curves.csv) agree in hashes, frames, atoms
and both edge lists: 104,857,600 structures and 409,600 updates per
model. Train-only 1,367.62 vs 1,401.46 s. Use the final EMA, not
the validation-best epochs (59 and 88).

| Mask, meV/Å | V24 | V27 rank 4 | Paired Δ, 95% by formula |
|---|---:|---:|---:|
| General | 219.70 | 217.76 | −3.49 to −0.53 |
| Rare | 358.43 | 359.57 | −6.40 to +8.48 |
| Low | 159.18 | 158.18 | −8.51 to +6.92 |

[Force statistics](tp100b_force.csv) · [intervals](tp100b_paired.csv) ·
[checkpoints and qualification](tp100b_selection.csv).
General improves, but the short-screen rare gain is absent here.
Both pass all five routine numerical probes and 5,000-atom Verlet,
neither passes any of three 40-atom starts. The rank-4 worst
excursion is 0.02702 vs 0.02561 meV/atom. Validation MatPES stress
RMSE rises from 7.96 to 12.34 meV/Å³.

[Reserve](tp100b_reserve.csv): overall −2.31 [−7.16,+1.67].
[High sites](tp100b_reserve_sources.csv) appear 149.26 better,
but [omitting BeH₂Sb](tp100b_influence.csv) leaves 11.36, and
the full interval includes zero. [PBEsol spectra](tp100b_phonon.csv):
MatPES-head frequency RMSE worsens on all three systems, including
STO 1.196 → 1.306 THz. STO maximum rises from 22.68 to 23.88 THz,
but neither fit recovers the unstable branches. No further long
replicates on this evidence.

### Local tensor refinement at fixed neighbor work

**The short screen selected rank 4 for the long comparison above.**
Test whether cross-radial products improve the existing P14 model
without a second edge tape. [Mechanism and checkpoint format](ARCHITECTURE.md#cross-radial-tensor-products-v27-experimental).
Fresh controls in one Ada build, V24 recipe below, `--tensor-rank 0/4/8`.
Order 048/480/804 over seeds 42/43/44. Centered blocked SOAP,
12 epochs, 49,152 updates, 12,582,912 draws, same structures,
atoms and directed edges by seed. Evaluate the final EMA.

| S1-D + P14 | General | Rare high | Low | Mean training s | Small Verlet |
|---|---:|---:|---:|---:|---:|
| V24 | 228.63 | 378.96 | 167.86 | 163.55 | 2/9 |
| V27 rank 4 | 227.63 | 373.42 | 167.66 | 167.84 | 3/9 |
| V27 rank 8 | 227.78 | 375.44 | 166.00 | 167.29 | 4/9 |

[Pooled component RMSE](tp63_paired.csv), [per-fit errors](tp63_force.csv),
[exposure and time](tp63_curves.csv), [checks and checkpoints](tp63_selection.csv).
95% paired formula intervals vs V24: rank 4 [−1.69,−0.34],
[−10.06,−1.21], [−3.51,+3.20]; rank 8 [−1.53,−0.18],
[−7.20,+0.25], [−4.70,+0.88]. [8 vs 4](tp63_vs_rank4.csv)
unresolved. These are exploratory intervals conditional on the trained
fits, not independent evidence that a selected rank wins across seeds.

- [Mute trained outputs, seed 42](tp63_intervention.csv). Removing
  both paths in rank 4 changes general predictions by 104.48 meV/Å RMS
  and increases RMSE by 23.32. Muting only the vector or only the
  quadrupole costs 14.92 or 6.61. This shows reliance, not the value
  of adding these channels to a retrained model.
- [Remove P14](tp63_local_paired.csv), seed 42: local 252.75/406.27/179.51,
  local + rank 8 251.03/401.28/174.46, P14 229.10/376.99/169.23.
  The two local fits used A4000, P14 used Ada. Not a timing comparison.
  [Curves](tp63_local_curves.csv) · [checks](tp63_local_selection.csv) ·
  [force](tp63_local_force.csv).
- [Additional OMat24 trajectory development panel](tp63.csv):
  4,096 frames, 512 formula groups. Overall 162.39 → 160.79 → 161.79;
  rank 4 minus control [−3.72,+0.12]. Both improve the low subset,
  but [only 29 formulas](tp63_sources.csv) support the high subset.
  No resolved hot high-force gain. Do not equate this with the rare
  compressed endpoint mask.
- Same-process mirrored build orders, STO 5,000, graph Verlet 1 fs,
  250 warm + 4,750 timed moving steps, RTX 4000 Ada:
  [181.75 → 185.77](tp63_r4_ada.csv) and
  [181.89 → 186.31](tp63_r8_ada.csv) ns/atom-step. Not A100.
  All nine fits pass the 5,000-atom 10 ps test. Neither rank
  qualifies at 40 atoms; do not reduce the timestep.
- [54 spectra](tp63_phonon.csv), same three PBEsol systems and
  procedure as [V26](STABILITY_RESULTS.md#does-pre-contraction-relay-fix-the-sto-frequencies).
  STO MatPES-head frequency RMSE **worsens** 1.571 → 1.795 → 1.665 THz;
  mean upper frequency 20.79 → 20.21 → 20.66 vs 24.65 THz.
  All miss the unstable branches. Do not reward a softer spectrum
  for a lower integration error. V27 passed 30/30 numerical probes,
  V24 12/15: seed 43 missed FP64 stress parity in graph, eager and
  imposed 0.8 Å contact. Keep those misses in the denominator.

### Thermal DFT acquisition and held-back trajectories

The question is which *states of a given system* to add, not whether
to replace DFT with a teacher. [Pinned archive members](../../tools/loup_f_gate1/thermal_shards.py)
from [OMat24](https://huggingface.co/datasets/fairchem/OMAT24) TRAIN
(241018) only. [Pool builder](../../tools/loup_f_gate1/thermal_pool.py):
reject prior and held parents, reserved formulas and prototype stems,
invalid labels, short distances and repeated periodic geometries. Keep
head, trajectory, structure and archive identity. All splits below are
**development**; none establishes a locked test or a disjoint prototype
split between acquisition and reserve.

- [Five sources](thermal60_audit.json), 29 members: 742,657 numeric
  keys → 106,768 eligible unique structures (≤64 sites), 3,528 parents,
  3,564 trajectories, 935 structural families, 3,495 formulas. Only
  2,607 frames reach 5 eV/Å. 164 rare endpoints in 29 pair types,
  just **three** recurring on independent parents.
- [Candidate and reserve builder](../../tools/loup_f_gate1/thermal_teacher.py).
  1,839 parents support eight temporal bins and the released native
  MACE-OMAT-0 Medium conversion banks. Take 1,024 by hash for the query,
  one snapshot per bin (8,192 frames, 128,784 atoms). Reserve 512 other
  parents disjoint by parent, formula, trajectory and periodic fingerprint;
  4,096 frames, 66,896 atoms. Only 68 reserve frames reach 5 eV/Å and
  none has a rare endpoint. [Scoring](../../tools/loup_f_gate1/thermal_transfer.py):
  pool squared component errors over atoms and fits and resample formulas
  10,000 times, grouping all time points.
- [Three guarded V24 E100 models](thermal64_baseline.csv) score 154.52
  overall. [Concentration](thermal64_baseline_sources.csv): the 18
  3,000 K NPT parents supply 49% of total squared error and 91.7%
  of high-site squared error. One formula alone supplies 57.6% of
  high-site error. A large change on that subset need not generalize.
- [Larger hot pool](hot66_audit.json): increase bounded member prefix
  to 1,536 MiB for the two 3,000 K streams, allow up to 120 sites,
  exclude previous pool parents and reserve formulas. 614,959 keys →
  86,756 unique structures, 3,233 parents, 3,139 formulas, 700 families.
  35,703 structures above 64 sites. 13,057 high frames and 1,491 rare
  endpoints in 85 pair types, 29 recurring on independent parents.
  [Matched draws](hot67_selection.json) via [thermal_hot.py](../../tools/loup_f_gate1/thermal_hot.py):
  2,048 common parents × four states = 574,824 atoms per arm. Random,
  one random per temporal quartile, or maximize rare endpoint count then
  peak force per quartile. These yield 123/131/281 rare endpoints and
  11/10/19 repeated pair types. Selection uses DFT labels already paid
  for. More contacts are not evidence of lower error.

#### More trajectories versus more parents

**680,211 eligible frames are only 18,929 parents.** Take 3,072 MiB
from each OMat24 241018 TRAIN archive below. Exclude the reserved
members, the same history and locked prototypes as before, both prior
thermal pools by parent and periodic fingerprint, plus reserve formulas.
[Audit](growth103_audit.json): 220 complete new-or-overlapping archive
members, 7,000,174 numeric keys. The accepted frames cover 19,788
trajectories, 18,528 reduced formulas and 3,186 parent-prototype stems.
Those are counts within the pool, **not** counts of new prototypes.

```sh
for src in rattled-relax aimd-from-PBE-1000-nvt aimd-from-PBE-1000-npt; do
  python thermal_shards.py "$RAW" --source "$src" --prefix-mib 3072
done
python thermal_pool.py "$CACHE" "$RAW" "$COMMITTEE" "$INDEX" --workers 8 --expand "$INITIAL/pool.csv" "$HOT/pool.csv" "$RESERVE/pool.csv"
python thermal_hot.py "$CACHE" "$RAW" "$INDEX/pool.csv" "$RESERVE/pool.csv" "$OUT" --expand
```

Use the original `thermal_pool.py` inputs, `COMMITTEE` = the pinned
fresh committee CSV. Choose one trajectory with ≥4 steps by hash per
parent, then 16,384 parents by hash. Keep the same slot order, parent,
trajectory, species and size across all three [draws](coverage104_selection.json):
65,536 frames, 811,708 atoms and 16,078 formulas each. Random draws
four different steps; stratified draws one per time quartile; cover
starts at the step closest to the mean force vector, then repeatedly
takes the step farthest from its nearest selection in the same trajectory
([Gonzalez](https://doi.org/10.1016/0304-3975(85)90224-5)). Use the
upstream order of the atoms and Cartesian axes, not a match across
structures. This is **curation with known DFT forces**, not a prospective
method for saving DFT calls.

| Draw | Frames ≥5 eV/Å | Rare endpoints | Pair types | Types on ≥2 parents |
|---|---:|---:|---:|---:|
| Random | 627 | 203 | 53 | 5 |
| Time quartiles | 651 | 212 | 59 | 6 |
| Force coverage | 2,061 | 698 | 135 | 28 |

The draws share 8,315 frames, union 135,919. Use only one per fit.
Set `DRAW` to `random`, `stratified` or `cover`. Append `--train-head omat24=$OUT/$DRAW.xyz`
after the protected blocks, change `--protect-tail omat24=294861`;
keep low MatPES replay at 65,536 and total draws at 1,048,576.
This gives 2,084,703 available frames and 372,897 unprotected draws.
Compare against unchanged sampling too: new labels displace some
presentations of the old pool. More rare endpoints need not improve
rare forces or preserve equilibrium accuracy.

#### Four snapshots per parent: transfer at the expense of general accuracy

Seed 42, rank 16 with adaptive transport, 12 epochs, 49,152 updates.
Single-seed contrasts within each support on the same board. The
fixed-4.2 Å controls are on A4000 and pair-dependent ones on Ada;
do not estimate a pure interaction between architecture and data
from this table. The three expansion arms match per-epoch draw
indices, structures and atoms, not edges. The incumbent also differs
in which ordinary frames are drawn and in fitted normalization.

| Support, draw | General | Rare | Low | Thermal new formulas | Thermal low |
|---|---:|---:|---:|---:|---:|
| Fixed, original | 218.39 | 357.78 | 156.11 | 113.58 | 98.72 |
| Fixed, random | 220.40 | 361.97 | 153.28 | 111.51 | 96.18 |
| Fixed, quartiles | 221.13 | 363.56 | 156.23 | 111.27 | 96.43 |
| Fixed, coverage | 220.39 | 361.11 | 153.62 | 111.57 | 96.41 |
| Pair, original | 215.94 | 355.97 | 152.71 | 111.08 | 95.87 |
| Pair, random | 218.98 | 358.44 | 151.68 | 108.51 | 91.36 |
| Pair, quartiles | 218.52 | 357.64 | 150.85 | 109.36 | 92.64 |
| Pair, coverage | 218.90 | 362.75 | 148.25 | 108.27 | 91.71 |

All six general regressions and thermal low improvements resolve by
paired formula. None of the three main full masks distinguishes
coverage from random on either backbone. In particular 3.4× more
rare endpoints **did not** buy better rare predictions. Thermal high
is inconclusive. WBM ΔH-span MAE worsens under fixed-support coverage
148.20 → 169.25 meV/atom, Δ [+0.44,+42.73]. The three new pair-support
fits clear only 4/9 small STO starts, despite all 15 parity checks and
three large STO passes. Do not scale this displacement policy.

| Receipts | Fixed | Pair |
|---|---|---|
| Force contrasts | [Original](dist104old_vs_original.csv), [random](dist104old_paired.csv), [fits](dist104old_force.csv) | [Original](dist104pair_vs_original.csv), [random](dist104pair_paired.csv), [fits](dist104pair_force.csv) |
| Work and gates | [Curves](dist104old_curves.csv), [checks](dist104old_selection.csv) | [Curves](dist104pair_curves.csv), [checks](dist104pair_selection.csv) |
| Thermal | [Reserve](dist104old_reserve.csv), [source](dist104old_reserve_sources.csv), [influence](dist104old_influence.csv) | [Reserve](dist104pair_reserve.csv), [source](dist104pair_reserve_sources.csv), [influence](dist104pair_influence.csv) |
| Pressure | [Scores](dist104old_pressure_summary.csv), [errors](dist104old_pressure_errors.csv), [files](dist104old_pressure_files.csv) | [Scores](dist104pair_pressure_summary.csv), [errors](dist104pair_pressure_errors.csv), [files](dist104pair_pressure_files.csv) |

#### More hot DFT states versus more aggressive targeting

**Keep the expanded thermal pool. Do not privilege the hardest snapshot.**
Same E100 V24 parents (42–44), pressure replay and optimizer restart
as the next experiment. Replace the 2,048 × 8 snapshot slots per epoch
with 8,192 × 2 from the larger 3,000 K pool. Random, temporal quartiles
and contact targeting match on parents, atom counts and draws within
each fit seed. The two acquisition experiments differ in system size
and chemistry; their budgets are not mutually interchangeable.

| Thermal selector | General | Rare | Low | Reserve | Reserve high |
|---|---:|---:|---:|---:|---:|
| Random | 219.67 | 362.64 | 157.89 | 153.17 | 661.28 |
| Temporal quartiles | 219.67 | 362.53 | 157.77 | 153.19 | 662.32 |
| Contact then peak | 219.68 | 362.57 | 157.83 | 153.27 | 668.22 |

Pooled component RMSE (meV/Å), [per fit](hot70_force.csv),
[paired vs random](hot70_paired.csv), [vs quartiles](hot70_vs_strat.csv).
The quartile advantage on rare endpoints is resolved but just 0.11
[0.03,0.19]. Doubling the number of rare endpoints did not help.
[Work](hot70_curves.csv): 16,384 updates, 54.37–54.38M atom
presentations, 69.1–69.8 training seconds per A4000 fit.
[Qualification](hot70_selection.csv): 9/9 large, 13/27 small STO
Verlet starts at 1 fs, 44/45 numerical checks. Random 44 at 0.8 Å
missed stress (1.929e−7 vs 1.855e−7 eV/Å³). No promotion.

[Reserve](hot70_reserve.csv): random vs parent improves overall by
1.36 [0.48,2.31] and high sites by 10.62 [4.78,17.28]. The latter
gain stays 8.28–12.13 on deleting any one formula. The separate
pressure-only continuation used a different draw seed. Do not
attribute all differences vs parent to the new data alone.

Seed 42 suggested a **7.44 improvement** from contact targeting vs
random on the high reserve. Pooling three fits instead gives **6.94
worse** [−1.25,+14.12]. Removing BeH₂Sb reverses that contrast
(−0.34). Reserve low worsens 0.088 [0.026,0.153]. [Sources](hot70_reserve_sources.csv)
and [omission ranges](hot70_influence.csv). There are no rare sites
in the reserve. Keep the two high-force assessments separate.

#### Snapshot selection with a teacher

**Keep the DFT labels and skip the teacher query for this recipe.**
From the same eight candidates per parent, choose two by random draw,
student peak force, MACE–V24 disagreement, a random control matched
to the disagreement picks' predicted-force bins, or the actual V24
force error (retrospective oracle). [Acquisition](snapshot61_acquisition.json):
teacher disagreement found harder frames (156.67 vs 123.99 meV/Å
student frame RMS for random), but did not improve transfer reliably.

Use the same guarded V24 E100 seed 42, pressure replay and optimizer
restart. Each arm adds 2,048 DFT structures × eight appearances per
epoch. Same batch size, draws, 16,384 updates, 4,194,304 structures
and atoms across arms; edges differ. [Training exposure](snapshot61_curves.csv)
and [physical gates](snapshot61_selection.csv), final EMA. This is
**one training seed**, not a universal conclusion about distillation.

| Selector | General | Rare | Low | Reserve | Reserve high |
|---|---:|---:|---:|---:|---:|
| Random | 219.46 | 358.41 | 157.68 | 154.06 | 690.24 |
| Peak | 219.46 | 358.49 | 157.55 | 154.04 | 690.96 |
| Stratified | 219.46 | 358.43 | 157.57 | 154.07 | 692.56 |
| Teacher | 219.45 | 358.38 | 157.58 | 153.83 | 691.99 |
| Oracle | 219.46 | 358.52 | 157.55 | 153.94 | 694.36 |

Force component RMSE, meV/Å. [Slices](snapshot61_force.csv),
[paired vs random](snapshot61_paired.csv) and [vs stratified](snapshot61_vs_strat.csv).
[Reserve](snapshot61_reserve.csv): teacher minus random −0.23
[−0.62,+0.11], teacher minus stratified −0.24 [−0.62,+0.07].
[Sources](snapshot61_reserve_sources.csv) and
[leave-one-formula-out sensitivity](snapshot61_influence.csv): high-site
error *increases* vs random by 1.75, or 0.16 excluding BeH₂Sb. Omission
is diagnostic only. The oracle also fails to separate from random on
reserve or on rare OMat24. This does not test teacher curvature targets.

### Does the specialist's vector field transfer to the generalist?

**No resolved DFT gain at the matched budget.** Keep V24. The control
is a fresh fit with the *same* binary, not a row copied from an older
screen. Use the V24 centered SOAP recipe below (12 epochs, 49,152
updates, 12,582,912 draws) plus `--relay 0/1/2` for no transfer, scalar,
or polar. Same protected input order, draws, atom and neighbor counts
within each seed. Cycle 0/2/1, 1/0/2, 2/0/1 over seeds 42/43/44. One
Ada seed and two A4000 seeds per arm. Final EMA, no validation selection.
[Design and checkpoint rules](ARCHITECTURE.md#relay-transport-before-contraction-v26-experimental).

| S1-D + P14 | general | rare high | low | 40-atom Verlet passes |
|---|---:|---:|---:|---:|
| V24 | 228.29 | 377.93 | 166.70 | 0/9 |
| V26 scalar | 228.40 | 376.78 | 168.27 | 1/9 |
| V26 polar | 228.04 | 376.49 | 167.42 | 5/9 |

[Pooled component RMSE](field59_paired.csv), meV/Å. For polar minus
V24, paired 95% formula intervals [−0.9,+0.4], [−4.9,+1.7],
[−1.8,+3.3]. [Polar minus scalar](field59_vs_scalar.csv) also unresolved.
Formula bootstrap keeps paired fits, not a confidence interval over
training runs. [Per-fit scores](field59_force.csv) · [learning curves](field59_curves.csv)
· [hashes and gates](field59_selection.csv). All 45 numerical checks
pass including 0.8 Å, both close-contact panels and eager execution.
All nine 5,000-atom STO runs pass 10 ps, 1 fs Verlet. Even polar misses
the 0.02 meV/atom small-cell gate for four velocity/fit combinations;
a higher pass fraction does not establish correct curvature.

**Is the field used?** Yes. On the seed-42 V26 polar final, zero only
filters B–E (coefficients 3:15 of every Relay row, raw and EMA), keeping
A, input statistics and every other weight fixed. Prediction changes
are 84.10/140.95/111.70 meV/Å RMS. Errors rise 15.31/25.30/32.90.
[Interventions](field59_intervention.csv) also include removing A alone
and all filters. A large response to muting does not imply a benefit
over retraining the simpler model.

**Replace rather than augment P14?** Seed 42: `--relay 2 --p-dim 0
--sw-mode 0` improves local-only 252.50/400.77/178.03 to
247.10/391.17/175.60. All three are still significantly worse than
228.94/376.54/165.62 with P14. Same draw and S1 counts; remove
3,929,703,866 P14 edges. Do not spend two more seeds on replacement.
[Paired](field59_sub_paired.csv) · [slices](field59_sub_force.csv) ·
[work](field59_sub_curves.csv) · [physics](field59_sub_selection.csv).

**Cost.** CUDA 13.2 sm_89 MD forward/reverse registers: scalar 38/40,
polar 39/56, zero local memory and stack. Native Ada, 5k STO,
1 fs Verlet, 250 warm + 4,750 timed, complete graph steps, same-process
ABBA and BAAB in both assignments, ≥3 s per measurement. V24 →
[polar](field59_polar_ada.csv) 181.45 → 191.11 ns/atom-step, V24 →
[scalar](field59_scalar_ada.csv) 184.84 → 194.37 in a separate pairing,
V24 → [polar without P14](field59_sub_ada.csv) 181.50 → 156.50.
The five-ps timing windows are **not** the ten-ps tests. No A100 inference.

### STO Relay: separate range, vector transport and the extra hop

These are **specialist** LoupGYM validation errors on the 366-frame STO
train and 30-frame validation split, not OMat24 results. No test frames
scored. In the original `tools/pareto/receipt.json`, scalar to polar was
a clean 60-epoch comparison; best extended-range and three-hop entries
also changed training duration or cutoffs. Refit all four modes at
H=32, R=L=5.3 Å, taper 0.85, 580 epochs (212,280 updates), LR 0.0035,
seeds 42–44. Force RMSE in meV/Å, pooled squared errors of independent
fits, not prediction averaging. Select minimum EMA validation F within
each fit; final-epoch column checks sensitivity to that selection.

| updater | transport | selected F | final F | selected stress RMSE (meV/Å³) |
|---|---|---:|---:|---:|
| native | local | 36.625 | 36.640 | 0.15980 |
| native | scalar | 16.425 | 16.440 | 0.08487 |
| native | polar | 11.465 | 11.476 | 0.05946 |
| native | conditioned polar | 11.025 | 11.030 | 0.06507 |
| matched | polar | 11.525 | 11.533 | 0.06146 |
| matched | conditioned polar | 11.232 | 11.241 | 0.06551 |

[Selection and checks](relay58_selection.csv) · [all validation
observations](relay58_curves.csv). Native mode 3 changes the parameter
layout. [Controlled comparison](../../tools/loup_f_gate1/relay_control.py):
use the same padded optimizer and zero prepass for both, disable modulation
only for the polar control. Hash-identical initial parameters and identical
initial predictions per pair. Re-export and check each model with the
unmodified native evaluator (FP64 mixed, displacement and affine
derivatives, O(3), FP32 replay). Paired selected force changes −0.440,
−0.154, −0.292, modest and consistent on this one validation trajectory;
stress **worse** pooled. No evidence that this replaces a fast Loup-T
student, or that extending range alone produced the old gain. The 74.53
ns/atom-step Relay and 19.03 Edge receipts use different MD protocols.
Carry scalar and polar transport into the matched Loup-F screen, not
the additional conditioned pass.

The subsequent optimized frozen student is a different implementation.
`LoupGYM-matrix-moment/.tmp_o_/pareto_dec17/tune17/paired-{sto,water}.log`
has reference/packed ABBA BAAB means 76.25/50.34 ns/atom-step on STO
(320k, 246 steps, 1 fs) and 119.65/67.99 on water (41,472, 1,200,
0.5 fs). This is an implementation gain for frozen Relay3, not a change
to the force model or a comparison to Loup-F. The specialized layouts
unroll an explicit 2/3-species basis; the 83-element generalist instead
compiles active species and transports shared densities.

### DFT-specific senders: validation is not the low-force gate

V24, shared (`--ordered 1`) versus head-specific (`--ordered 2`) factors,
seeds 42–44, identical protected 12-epoch draws and centered SOAP. Only
the development validation low-force subset resolves (129.75 → 125.88
meV/Å). On the established panels: general 228.28 → 227.89, rare
377.66 → 376.21, low 167.14 → 166.32. Paired formula intervals for
all three include zero. Do not fork the production basis by method
on this evidence; keep the existing DFT heads and their labels distinct.

[Receipts](source54_selection.csv) · [curves](source54_curves.csv) ·
[slices](source54_force.csv) · [paired errors](source54_paired.csv).
See [per-process memory](../../tools/loup_f_md/README.md#mirrored-whole-nve-comparison)
for the separate 13-model, two-size deployment comparison.

### V24 pressure transfer and prospective acquisition

**Retain broad force + stress replay for pressure, not as a general accuracy fix.**
Repeat the V19 broad continuation on each guarded 100-epoch **V24** final.
Use the same 8,192 quiet vs 50 GPa slots, common optimizer restart,
4 × 1,048,576 draws, batch 256, draw seed 1500 + fit seed,
65,536 low-force replay and 229,325 protected OMat24. [Draws, atoms,
edges and elapsed training](span3_curves.csv) match in draws and atoms
within seed, not edges. 54.0–55.8 s per fit on Ada. No pressure-energy
targets. Score the final EMA, never pick the best seed.

| Development metric | Quiet | 50 GPa | Paired Δ, 95% by formula |
|---|---:|---:|---:|
| General F | 219.35 | 219.38 | −0.02 to +0.09 |
| Rare F | 362.30 | 362.60 | −0.07 to +0.70 |
| Low F | 158.16 | 158.39 | −0.11 to +0.55 |
| 25 GPa F | 132.46 | 124.92 | −11.45 to −3.97 |
| 150 GPa F | 465.94 | 446.07 | −26.65 to −13.02 |
| 25→150 GPa ΔH MAE (meV/atom) | 164.68 | 143.75 | −30.41 to −12.51 |

[Force masks](span3_force.csv), [paired against quiet](span3_controls_paired.csv)
and [against parent](span3_paired.csv). Same 128 fixed WBM pairs:
[matched comparison](span3_controls_pressure_summary.csv), [parent comparison](span3_pressure_summary.csv),
[frame errors](span3_pressure_errors.csv), [hashes](span3_pressure_files.csv).
This does not overtake pressure-adapted V19 on 150 GPa forces or ΔH.
[Checkpoints and gates](span3_selection.csv): dose passes 15/15 numerical
probes but **0/9** STO-40 Verlet starts. [LOB4](span3_lob.csv) passes
36/36 at 1 fs, 10 ps, worst 0.00580 meV/atom. [100 ps Si₁₂O₄](span3_long.csv)
peaks at 0.01432/0.01433/0.02847 vs 4MN 0.00981/0.01556/0.01593.
These longer diagnostics use Ampere, the 10 ps runs Ada.

**Harder examples did not yield better generalization.** From the
alternative 251210 OMat24 TRAIN pool, 17,050 eligible structures with
distinct parents, trajectories and formulas, new to the random-prefix
recipe, not necessarily to all previous data experiments. Use V19
guarded 42–44 predictions to rank, never to label. Select 2,048
structures per arm, 39,388 atoms in identical source/size slots.
Stratification also matches the committee's predicted peak-force bins.
[Ledger, digests and overlap](committee53_selection.json). Training-pool
error below is the square root of mean frame MSE of the committee mean,
not the evaluation statistic.

| Selector | Selected TRAIN error | General F | Rare F | Low F |
|---|---:|---:|---:|---:|
| Random | 161.06 | 219.44 | 358.67 | 158.17 |
| Predicted peak | 271.07 | 219.47 | 358.81 | 158.55 |
| Stratified | 222.80 | 219.51 | 358.95 | 158.24 |
| Committee | 296.24 | 219.51 | 358.59 | 158.37 |

[One matched seed, 42](committee53_selection.csv), all arms restart
from V24 E100, **not** from a pressure continuation. Use the same dose
recipe above plus 8 copies of each selected OMat24 file, protected tail
245,709. At fixed budget these displace 16,384 random draws per epoch.
[Identical shuffles and 51,028,575 atoms per fit](committee53_curves.csv);
65.8–66.8 s on A4000. [Masks](committee53_force.csv), [against random](committee53_paired.csv),
[against stratified](committee53_controls_paired.csv). Rare Δ vs random
−0.08 [−0.82,+0.61]. Stop this concentration of replay; no evidence
to scale it. This does not test acquiring more distinct trajectories.

```sh
# In tools/loup_f_gate1; use the prepare_matpes.py environment.
python committee_train.py prepare "$CACHE" pool
mkdir pred
for seed in 42 43 44; do
  ck=$CHECKPOINTS/secure1-$seed/final.loupf
  bin/loup_f_forces "$ck" omat24 pool/pool.xyz >"pred/$seed.csv"
  sha256sum "$ck" "pred/$seed.csv" pool/pool.xyz | cut -d' ' -f1 >"pred/$seed.sha256"
done
python committee_train.py select pool pred slots
```

### 100 epochs: directed V19 versus wider V24

Same 2,019,167-frame pool, 65,536 low-force replay, guarded SOAP,
409,600 updates per fit. Seed 42 on RTX 4000 Ada, seeds 43–44 on A4000.
The [600 work records](scale3_curves.csv) match at **every** epoch on
shuffle hash, presentations, atoms and both directed lists. Use the
final EMA as the fixed-budget comparison, pool squared residuals (not
model outputs), resample whole formulas together across models and fits.
The intervals condition on the trained fits; three seeds do not give
a small training-seed confidence interval.

| Full force RMSE, meV/Å | V19 | V24 | Paired Δ, 95% | V24 MAE |
|---|---:|---:|---:|---:|
| OMat24 general | 222.78 | 219.86 | −3.89 to −1.95 | 142.50 |
| OMat24 rare endpoints | 366.92 | 362.84 | −9.25 to +0.99 | 248.60 |
| MatPES low | 163.31 | 159.38 | −7.98 to −0.13 | 84.42 |
| Of which upstream validation | 125.93 | 119.83 | −11.18 to −2.00 | 60.71 |

[Final fits](scale3_force.csv) · [intervals](scale3_paired.csv) ·
[checkpoint digests and physical gates](scale3_selection.csv) ·
[optimizer](scale3_audit.csv) · [head tails](scale3_heads.csv) ·
[KrF₂](scale3_kr.csv). Rare **MAE** drops 4.56 [−7.19, −1.88] but
the rare RMSE advantage of seed 42 alone does not resolve in the pool.
[Validation-selected fits](scale3_best_force.csv) instead give V24
222.05/366.30/161.30; only the upstream-validation low subset resolves
among these [paired differences](scale3_best_paired.csv). No selection
by the three reporting masks. Neither width has a MatPES validation
epoch above 500. Elemental OOD remains weak.

**Cost.** 437,877 → 530,407 parameters. Training-only seconds
1,055.7 → 1,367.6 on Ada and 1,264–1,265 → 1,673–1,676 on A4000.
At each V19 terminal clock, V24 had 77/75/75 complete epochs. Median
last-ten validation force RMSE at that budget changes 254.41 → 263.00,
258.26 → 258.73, 260.91 → 258.28. Not a consistent time-to-accuracy win.
[Stable-order mirrored clocks](scale3_ada.csv), STO 5k, seed 42,
1 fs Verlet, eight 10 ps windows per model with both argument orders:
155.12 → 181.28 ns/atom-step. Both pass every large-cell start. Small
Verlet passes 3/9 → 1/9. V24 passes the usual 15/15 numerical tests but
fails a separate 0.7 Å force check. [Reconstructing the S1 radial
phase](radial48_long42.csv) cuts that error from 17.64 to 3.91 µeV/Å
and passes 16/16 in this pair only. [Ampere LOB4](scale3_lob_ampere.csv)
passes 48/48 on the two A4000 seeds, with the three-force overhead.
These are not A100 measurements or long-horizon clearance.

**Generalization.** [Six ACWF fits](scaleprops47_phases.csv),
[paired by element](scaleprops47_paired.csv). OMat relative-phase RMSE
191.18 → 178.64 meV/atom [−30.84, −1.01]; curve RMSE 25.35 → 23.72
[−2.90, −0.47]. No resolved gain on well counts or equilibrium volumes.
[WBM scores](scale-pressure49_summary.csv) · [frames](scale-pressure49_errors.csv)
· [IDs](scale-pressure49_files.csv). 25/150 GPa forces 140.35/418.63 →
132.60/468.05 (neither resolved). Fixed-geometry ΔH MAE worsens
142.56 → 163.61 meV/atom [+1.68, +42.49]. Keep V19 as a lower-cost
control. Do not select by ambient error alone.

**Is more of this width sufficient?** [Residual diagnostics](scale3_residual.csv)
· [fit IDs](scale3_sources.csv). Averaging the three V24 predictions
would yield 213.71/346.75/149.69. Only 5.5%, 8.7%, 11.8% of their
respective squared error is within-fit dispersion about the mean.
Cosines between mean V19 and V24 residuals are 0.967/0.953/0.933.
Released OAM-M scores 205.96/338.30/155.24; DPA4 Mini (not DPA4C)
148.05/248.20/124.96 and GRACE-3L-OMAT-large 120.39/196.17/116.02.
For the general mask the mean signed residual along the DFT unit force
is −39.06 for V24 versus −15.06 for DPA4 Mini. This projection is
neither a force RMSE nor evidence that a global rescaling would fix it.

### Finding difficult structures without using their DFT labels

[Acquisition probe](../../tools/loup_f_gate1/acquisition_probe.py) ·
[scores](scale3_acquisition.csv). On each existing development stratum
rank **whole frames** using the three V19 finals; measure errors of
the three separate V24 finals. No retraining or data acquisition from
these panels. Equal frame weights, all atoms in each frame, squared
component errors averaged before square root. This is not the atom- or
endpoint-weighted leaderboard. Random is the exact expected frame MSE;
stratified random matches the selected counts in atom-count × predicted
peak-force bins. Bootstrap formulas at these fixed selections, not
learned policies. The panels themselves were curated with DFT labels.

| Top tenth by V19 disagreement | Frames | Random RMS | Matched RMS | Selected RMS | Selected share of frame MSE |
|---|---:|---:|---:|---:|---:|
| General | 205 | 220 | 253 | 400 | 33.0% |
| Contact | 102 | 296 | 331 | 525 | 31.4% |
| Low force | 51 | 141 | 225 | 292 | 43.0% |

All three excess-error intervals versus matched sampling exclude zero.
For general/contact, ranking by predicted peak alone captures 17.9/17.0%.
For low-force frames this cheaper rule actually captures 46.4%.
Ranking by disagreement with released GRACE-3L gives 405/537/292.
Use native disagreement as a candidate selector, not as evidence of a
training gain. No teacher replaced DFT.

### Broad pressure continuation: match the replay eligibility too

For the three guarded V19 finals, test whether the original narrow
73,728-slot continuation caused the ambient regression. Retain the full
pool and protected suffix; add one TRAIN file under the MatPES head.
Use exactly the original 8,192 distinct 50 GPa F+stress-only geometries
(109,509 atoms), or the same count of ordinary MatPES F+stress-only
frames, **all** eligible for low-force replay, matched in atom count
at every slot. Recreate the new control after `pressure_train.py sample`:

```sh
python pressure_train.py quiet "$CACHE" slots/stress.xyz quiet.xyz
```

Control SHA256 `290672e7a47f82a533a67ae08b505433d3b2b76504cb34916239bca0750fa2ef`.
Continue from EMA, no new energy references, fresh guarded SOAP,
learning rate 0.0001 → 0.00001, 4 × 1,048,576 presentations, batch 256,
draw seed = fit seed + 1500. All 12 paired draws and atom counts match;
edge counts change with geometry. [Work](broad3_curves.csv), 41.7–43.5 s
training per fit on Ada. [Checks](broad3_selection.csv), [forces](broad3_force.csv),
[vs parent](broad3_paired.csv), [vs quiet](broad3_controls_paired.csv).

| WBM, fixed geometry | Parent | Quiet | 50 GPa | Δ vs quiet, 95% |
|---|---:|---:|---:|---:|
| F RMSE at 25 GPa, meV/Å | 140.35 | 140.31 | 133.73 | −11.70 to −2.55 |
| F RMSE at 150 GPa | 418.63 | 417.84 | 407.40 | −17.79 to −3.97 |
| ΔH MAE, meV/atom | 142.56 | 142.53 | 127.65 | −20.50 to −9.42 |

[Parent contrast](broad3_pressure_summary.csv) · [quiet contrast](broad3_controls_pressure_summary.csv)
· [paired frames](broad3_pressure_errors.csv) · [IDs](broad3_pressure_files.csv).
Pressure residual MAE also drops 0.21/0.87 GPa vs quiet. Unlike the
narrow replay experiment, the 25 GPa H penalty does not resolve.
Ambient scores 222.31/366.45/162.57 vs quiet 222.32/366.47/162.47;
none of those contrasts resolves. **This is not proof of equivalence.**
All 30 standard numerical probes and 6 large STO starts pass. Small
Verlet 5/9 quiet vs 3/9 pressure. Positive transfer without a resolved
ambient cost, not a production pass.

### More independent radial moments: V19 versus V24

**Width helps accuracy but costs more.** Use the 2,019,167-frame pool,
65,536 low-force replay slots, identical draw and supervision hashes, 12 ×
4,096 updates of 256 structures, `--soap-center --soap-audit` on **both**
sides, seeds 42–44. Unlike the rotated-draw optimizer study, draw seed is
the weight seed here. V19 `--s1-kind 1 --k2 5` versus V24
`--s1-kind 3 --k2 6`, Reg1, chemical mix 4, switched P14, 4.2/5.2 Å,
64/16 readout. The internal dimensions change initialization; the paired
seeds are not a common parameter tensor. Every minimum was at epoch 12.

| Full development force RMSE (meV/Å) | V19 | V24 | Paired Δ, 95% |
|---|---:|---:|---:|
| General OMat24 | 232.90 | 228.28 | −5.68 to −3.53 |
| Rare heavy high-force endpoints | 384.90 | 377.66 | −12.73 to −0.94 |
| Low MatPES | 171.45 | 167.14 | −8.75 to −0.25 |
| Low, upstream validation only | 132.56 | 129.75 | −5.73 to −0.27 |

These are pooled errors, not an ensemble. [Paired intervals](width3_paired.csv)
resample data groups, not training seeds. General improved separately
in all three pairs. No MatPES epoch exceeded 500 in either arm. Both
passed all 15 numerical checks and all three large STO trajectories.
**Small STO Verlet regressed** from 7/9 to 4/9, worst peak 0.02251 →
0.02602 meV/atom. Compare [selection and physics](width3_selection.csv),
[force](width3_force.csv), [work and curves](width3_curves.csv),
[head attribution](width3_heads.csv), [SOAP audit](width3_audit.csv)
and [KrF₂ receipts](width3_kr.csv).

On RTX 4000 Ada, mean training time was 126.73 → 164.26 s (+29.6%).
At a common 124.7 s cap the last completed validation was epoch
11/12/11 vs 9/9/9; combined validation force improved on seeds 42
and 43 but not 44. This is not a matched-time win on all panels.
[Whole-step clocks](width_ada_5000.csv) for the seed-42 finals:
5,000-atom STO, MatPES, 1 fs Verlet, 250 warm + 9,750 timed steps,
ABBA and BAAB in both assignments. 157.47 → 184.94 ns/atom-step
(+17.4%); maximum sampled device usage 217,120,768 → 219,217,920
bytes, not an allocation peak. All 16 trajectories passed. Advance to
a matched guarded long pilot, not production. Do not combine these
numbers with K5's A100 speed.

**Can local S1-D replace P14? No at this budget.** In a seed-42
[ablation](localv24_paired.csv) use `--p-dim 0 --sw-mode 0`. Keep the
same 12,582,912 structures and 2,042,466,236 S1 edges, remove all
3,929,703,866 S2 edges. Training takes 127.79 s. Force RMSE becomes
252.50/400.77/178.03 vs V19 232.74/384.08/169.11 and V24 P14
228.16/373.77/167.65. General and rare regress even against V19.
[Mirrored Ada clocks](localv24_ada.csv): 150.40 vs 157.37 ns/atom-step
for V19. Do not spend two more seeds for that trade. [Masks](localv24_force.csv),
[work](localv24_curves.csv), [physics](localv24_selection.csv).

**Independent elemental properties.** [Six finals, both heads](widthprops47_phases.csv);
[paired by element](widthprops47_paired.csv). On the 252 ACWF curves
defined below, V24 OMat pressure RMSE changes 9.44 → 8.33 GPa
[−3.33,+0.89]; MatPES 9.73 → 8.69 [−3.57,+1.38]. No resolved gain on
the phase, volume or curve measures. Pool errors across the three fits
before taking roots. The 10,000 resamples of 63 elements (seed 20261217)
keep all phases, volumes and fits of the same element together. Count a
missing well as a miss, never exclude it from the volume denominator.

**Pressure transfer of the same six 12-epoch fits.** On the frozen
128 WBM pairs, the gains on ambient masks do not resolve at pressure.
[Scores](width-pressure49_summary.csv) · [frames](width-pressure49_errors.csv)
· [prediction IDs](width-pressure49_files.csv). Force RMSE 140.98 → 144.93
at 25 GPa and 382.03 → 398.03 at 150 GPa. ΔH MAE 160.71 → 174.10
meV/atom, paired interval [−3.13, +29.72]. For the separate long V19
guard test, ΔH MAE 158.85 → 142.56 [−30.60, −2.84] but neither force
interval excludes zero. [Scores](secure-pressure49_summary.csv) ·
[frames](secure-pressure49_errors.csv) · [IDs](secure-pressure49_files.csv).
These are fixed-geometry predictions, not relaxed phases.

### Compact V25: smaller tensors did not make a faster step

Stop this layout after the first pair. Compare V19 with
[S1-E](ARCHITECTURE.md#compact-independent-moments-v25) at seed 42
with the same centered SOAP, high replay, 12 epochs, 64+16 readout,
cutoffs and switched P14 as the V24 screen. [Matched exposures](compact42_curves.csv),
[checks](compact42_selection.csv), [force](compact42_force.csv),
[paired intervals](compact42_paired.csv). Full RMSE 232.67/382.12/168.52
→ 231.28/376.18/168.08. All three intervals include zero. Training
128.22 → 149.06 s. Both pass all five numerical checks and the large
STO gate, but only 1/3 and 0/3 small STO starts respectively.

[Mirrored Ada 5k clocks](compact42_ada.csv), old bin order:
157.46 → 187.00 ns/atom-step (+18.8%), versus +17.4% for the larger V24
in a separate pair. CUDA 13.2 sm89 forward/reverse disassembly for
V19, V24, V25 respectively: 1056/2656, 1120/3200, 1176/2984 static
instructions. S1-E still uses 254/255 registers with zero spill and
25,088 bytes forward shared memory. The smaller descriptor didn't
lower measured cost. Keep V24 for the longer experiment.

### Long V19: prevent projected SOAP outliers without changing the model

**Keep the guard as a training control, not a qualified checkpoint.**
Three paired 100-epoch runs, 409,600 updates per fit. Same 2,019,167
structures and high replay recipe. Explicit `--draw-seed` equal to
weight seed; `--soap-audit` both sides, `--soap-guard` only on secure1.
Same binary and GPU per pair (42 Ada, 43–44 A4000), equal per-epoch
draw and work signatures. Mean training 1194.66 → 1194.86 s across
this hardware mix. Compare within this run, not against older binaries.

| Measure | Audit | Guard |
|---|---:|---:|
| MatPES validation epochs above 500 / 300 | 70 | 0 |
| Above 1,000 / 300 | 27 | 0 |
| Worst MatPES epoch, meV/Å | 5,990.13 | 449.82 |
| KrF₂ largest SSE contributor / 300 | 234 | 27 |
| Final MatPES validation RMSE | 320.12 | 285.07 |
| Same excluding the six KrF₂ atoms | 290.60 | 282.68 |
| Same, elemental frames only | 581.11 | 464.09 |
| KrF₂ alone | 4,608.49 | 1,294.54 |

All 70 spikes are dominated by `mp-558928` (63.1–99.8% of SSE).
This is a numerical training failure mode, not a broad 35 meV/Å win.
The guard caps the projected update, not the physical force. The
[audit](secure3_audit.csv) measures **pre-cap** violations. See
[all epochs by head](secure3_heads.csv), [per-fit diagnostics](secure3_kr.csv),
[learning curves](secure3_curves.csv) and [selection](secure3_selection.csv).

| Full masks, general / rare / low, meV/Å | Audit | Guard |
|---|---|---|
| [Final](secure3_force.csv) | 222.97 / 368.60 / 161.87 | 222.78 / 366.92 / 163.31 |
| [Validation-selected](secure3_best_force.csv) | 223.91 / 371.14 / 163.74 | 222.77 / 367.29 / 163.27 |

[Final differences](secure3_paired.csv) all include zero. Only general
resolves for [selected](secure3_best_paired.csv) (−1.95 to −0.37);
epochs 97/84/73 → 88/97/98. Each arm passes 3/9 small and 3/3 large
STO Verlet starts. Numerical checks 15/15 → 13/15: guarded seed 43
nominal and eager stress errors both 1.9976e−7 eV/Å³, limits
1.3421e−7 and 1e−7. Do not relax those checks.

[Independent ACWF predictions](guardprops47_phases.csv), same pooling
as above. [Element bootstrap](guardprops47_paired.csv) does **not**
establish better elemental EOS. MatPES pair-order accuracy even
falls 92.77% → 91.80% [−1.76,−0.35 percentage points]. Containing
a single catastrophic force outlier does not fix phase energetics.

### Compression changes the ranking against MACE-MatPES

[De Breuck et al., WBM-MatPES](https://arxiv.org/abs/2610.14891),
[Alexandria data](https://alexandria.icams.rub.de/data/matpes/wbm/README.md)
(CC BY 4.0). **Fixed DFT geometries, not the published relaxation task.**
No relaxations, fitting or selection on these structures. Compare the
MatPES head with the [MACE-MatPES PBE default head](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_matpes_0).
These are the epoch-100 expanded V19 fits, not an ensemble. Pressure
residual measures stationarity against imposed pressure, **not** stress
error: no six DFT stress labels in these archives. Forces use the actual
DFT residuals, not zeros. H = E + PV; never add PV twice.

| GPa | Model | Component F RMSE (meV/Å) | H MAE (meV/atom) | Pressure residual MAE (GPa) |
|---:|---|---:|---:|---:|
| 25 | V19 expanded | 136.36 | 79.51 | 2.04 |
| 25 | MACE-MatPES | 100.97 | 48.14 | 2.95 |
| 150 | V19 expanded | 405.99 | 176.52 | 10.92 |
| 150 | MACE-MatPES | 676.71 | 226.79 | 20.63 |

[Paired comparisons](pressure_dev_summary.csv): 10,000 resamples of
128 formulas, retaining both pressures and all fits. MACE minus expanded
F RMSE intervals [−60.15, −9.70] and [+79.06, +465.90]. The **change**
in H between pressures cancels constant element offsets: MAE 214.97
MACE vs 142.76 expanded [+35.69, +111.94] meV/atom. Original V19
161.70 vs expanded 142.76 [−36.94, −0.57] for expanded minus original;
no resolved force improvement from expansion at either pressure.

**Influence.** BiCl₅ at 150 GPa contributes 74% of MACE pressure
squared residual and 25% of force SSE. Stock CPU MACE predicts
**−305.514 GPa** there. With both BiCl₅ frames excluded for sensitivity
only, 150 GPa F RMSE is 402.51 vs 588.26 and pressure residual RMSE is
15.13 vs 23.89 GPa (expanded vs MACE). Keep all frames in scoring.
[Native vs stock](pressure_dev_stock.csv), all 256 geometries:
maximum |ΔE|/atom 4.28e−5 eV, within-frame force component RMS
difference 1.01e−4 eV/Å and |ΔP| 2.57e−5 eV/Å³ (rounded up).
Stock comparison: released checkpoint, `mace-torch 0.3.16` calculator
in float64 on CPU, ASE 3.27.0, single points only. These are discrepancies
between implementations, **not** DFT errors or deployment parity gates.
An independent native replay was not bit-identical: maximum |ΔE|
8.49e−7 eV per cell, |ΔF| 2.08e−6 eV/Å per component and |ΔP|
1.59e−7 eV/Å³. All 120 estimates and their interval endpoints agreed
within 3.1e−5 in reported units; hashes identify runs, not a determinism
contract.

[Support audit](pressure_dev_audit.json): reject unsupported species and
known parent or reduced formula across both pretraining pools (even
dropped rows), existing development, locked and phonon panels. Of 1,927
common eligible formulas, 716 fit at least one frozen release export.
Take up to 16 distinct hash-ranked formulas per cohort in a greedy
eight-cohort cover; match parent and formula across endpoints (670 atoms
each). This is **development**, not a random draw from the archive;
no guarantee against external training overlap. The OMat tag is unseen
at both endpoints for 23 pairs; tags are incomplete, not certified
prototype exclusion. [Frame index](pressure_dev_frames.csv),
[checkpoint hashes](pressure_dev_models.csv), [prediction hashes](pressure_dev_files.csv),
[errors](pressure_dev_errors.csv), [release bundles and −dE/dV checks](pressure_dev_mace.json).
No pressure benchmark examples are eligible for training.

Reproduce from `tools/loup_f_gate1` with Python 3.10, NumPy 2.2.6,
PyYAML and ASE 3.27.0. Use the existing frozen data root, the two
`matpes_P{025,150}_test_00000.json.bz2` archives in `WBM` and the
original `mace-matpes-pbe_cNN.loup` exports in `BUNDLES`:

```bash
D=../../docs/loup_f
python pressure_dev.py "$CACHE" "$WBM" "$D/pretraining_cohorts.json" dev
python pressure_mace.py dev "$D/pressure_dev_mace.json" "$BUNDLES" ref
for fit in k5 matrix symmetric directed{42,43,44} expanded{42,43,44}; do
  "$ORACLE_PANEL" "$CKPTS/$fit.loupf" matpes dev/pressure.xyz >"$fit.csv"
  bin/loup_f_forces "$CKPTS/$fit.loupf" matpes dev/pressure.xyz >"$fit-forces.csv"
done
python pressure_score.py dev comparison expanded=expanded42,expanded43,expanded44 \
  directed=directed42,directed43,directed44 K5=k5 V14=matrix V17=symmetric MACE=ref/mace
```

### Does equilibrium data at pressure transfer beyond its own pressure?

**Yes for compression, not for ambient accuracy.** Start three separate
continuations of each expanded V19 final. Keep 65,536 replay geometries
(16,384 MatPES plus 49,152 OMat) and add 8,192 MatPES slots. Compare
extra ordinary TRAIN replay, one 50 GPa force-only slot per distinct
formula, and the same forces **plus** the DFT stress. Match every added
slot on atom count. Do not mix in hull energies, ambient energy zeros
or any WBM labels. 3,456 updates, 884,736 presentations, 11,098,008
atoms per fit. The denser geometries cost 305M vs 285M S2 edges.
Three RTX 4000 Ada GPUs in rotating arm order, training only.

| Added slots | Seconds | F at 25 / 150 GPa | P MAE at 25 / 150 GPa | ΔH MAE | General / rare / low |
|---|---:|---:|---:|---:|---:|
| Unchanged checkpoint | — | 136.36 / 405.99 | 2.04 / 10.92 | 142.76 | 222.77 / 370.34 / 163.16 |
| Replay | 9.13 | 142.14 / 405.82 | 1.99 / 11.15 | 147.48 | 224.27 / 376.51 / 167.82 |
| 50 GPa F | 9.40 | 126.18 / 390.45 | 1.87 / 9.81 | 124.57 | 224.46 / 375.95 / 167.82 |
| 50 GPa F+S | 9.41 | 124.79 / 385.93 | 1.73 / 9.38 | 114.53 | 224.47 / 375.89 / 168.29 |

Forces: component RMSE in meV/Å. P: GPa against imposed pressure;
ΔH: meV/atom. [Against unchanged](hull3_pressure_summary.csv),
[against replay](hull3_pressure_matched.csv), [stress increment](hull3_pressure_stress.csv).
Versus replay, 50 GPa F+S reduces F at both endpoints [−24.66, −11.16]
and [−30.67, −10.47], and ΔH [−48.14, −20.36]. **Absolute H at
25 GPa gets worse** by 8.72 [4.68, 12.66] meV/atom while 150 GPa
improves by 45.44. Adding stress at fixed geometry reduces ΔH a further
10.04 [6.10, 13.94] but costs 0.47 [0.27, 0.69] on low-force MatPES.
[Ambient versus replay](hull3_matched.csv) does not resolve a force
difference for F+S, yet [all continuations](hull3_paired.csv) degrade all
three established masks relative to the starting fits. Do not replace
V19 with this fine-tune. 45/45 numerical and 9/9 large-cell checks pass;
small STO Verlet only 2/9, 5/9, 4/9, respectively. [Stress-only contrast](hull3_stress.csv),
[work](hull3_curves.csv), [physical checks](hull3_selection.csv),
[inputs](pressure_train_manifest.json), [outputs](hull3_pressure_files.csv),
[errors](hull3_pressure_errors.csv).

Adapted from [Alexandria, Cavignac et al.](https://doi.org/10.1088/2515-7639/ae6620)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)),
[50 GPa MatPES PBE hull, Jan 2026](https://alexandria.icams.rub.de/data/matpes/p050/).
No test structures acquired as training sources. Build a veto from
parent, reduced formula and prototype ID across **all** 182,427 ambient
and 47,792 pressure WBM entries. Apply it to the new hull, along with
reserved data, anonymous purged shapes, known training parents and
harmonic chemistry. Of 58,546 entries, 14,349 are eligible. Deterministic
hash sample: 8,192 distinct formulas, 6,913 not found in prior ledgers,
109,509 atoms and 80 elements. Symmetrize stress and convert raw kbar to
ASE tension in eV/Å³. Peak site force median 0.00352, maximum 0.01190
eV/Å. **This is not high-force acquisition.** The veto does not establish
non-overlap between old training sets and the full WBM archive.

```bash
python pressure_train.py veto "$WBM" veto.csv
python pressure_train.py sample "$CACHE" veto.csv convex_hull.json.bz2 slots
# Repeat for each starting final, coupling the seed to the original fit.
bin/loup_f_train --load-ckpt "$FINAL" --train-head matpes="$REPLAY/matpes.xyz" \
  --train-head omat24="$REPLAY/omat24.xyz" --train-head matpes="slots/$ARM.xyz" \
  --valid-head matpes="$CACHE/loup-f-large/matpes128k/valid512.xyz" \
  --valid-head omat24="$CACHE/loup-f-large/omat24_128k/validation.xyz" \
  --batch 256 --epochs 12 --skip-train-eval --eval-every 1 --lr .0001 \
  --lr-final .00001 --wE 1 --wF 20 --wS 100 --soap-refresh 32 --ema .98 \
  --seed "$SEED" --draw-seed "$SEED" --data-threads 4 --timing \
  --save-ckpt final.loupf --save-best best.loupf
```

`ARM` is `replay`, `force` or `stress`; `REPLAY` is the frozen
`harmonic-dev/replay83` set. The checkpoint restores both live and EMA
weights; optimizer moments restart. Report final EMA. Use distinct parent
directories for each prediction stem when scoring multiple fits.

### Can the high-pressure transfer protect ambient accuracy?

Repeat the nine 50 GPa transfers above, **only** adding `--freeze-s1 1`.
Same epoch-100 initializations, active 83-species vocabulary, 12 epochs,
884,736 presentations and 3,456 updates. Keep the final EMA, not a
pressure-selected checkpoint. [Receipts and checks](frozen3_selection.csv);
[checkpoint hashes](frozen3_pressure_files.csv) and [per-frame contributions](frozen3_pressure_errors.csv).
“Trained” in the tables is the preceding **unfrozen** F+S transfer.

| Frozen S1 | General / rare / low (meV/Å) | STO-40 pass | Mean training (s) |
|---|---:|---:|---:|
| Ordinary extra replay | 223.05 / 371.90 / 164.80 | 3/9 | 7.01 |
| 50 GPa F | 223.11 / 371.75 / 163.40 | 3/9 | 7.25 |
| 50 GPa F+S | 223.12 / 371.83 / 163.96 | 1/9 | 7.30 |

All 45 numerical comparisons and 9 large-cell trajectories pass. For
F+S versus the [unchanged model](frozen3_paired.csv), the rare regression
is still resolved [+0.24,+2.85], while general and low include zero.
None of the three changes resolves against [frozen replay](frozen3_matched.csv).
[Unfreezing](frozen3_unfreeze.csv) worsens all three ambient scores:
[+1.00,+1.70], [+1.94,+6.17], [+2.52,+6.09].

[Pressure response](frozen3_pressure_summary.csv): frozen F+S lowers
25→150 GPa ΔH MAE 142.76 → 124.27 meV/atom [−30.21,−8.78] and F RMSE at
25 GPa 136.36 → 128.46 meV/Å, not resolved at 150 GPa (405.99 → 401.30).
Absolute H MAE at 25 GPa **rises** 79.51 → 88.94. ΔH beats
[matched replay](frozen3_pressure_matched.csv) [−34.73,−10.52], but
[unfreezing](frozen3_pressure_unfreeze.csv) buys another 9.74 meV/atom
[5.57,14.04]. Retain as a specialist trade-off only. The three rare
regressions under quite different extra labels argue for varying replay
breadth and update budget before increasing the high-pressure fraction.

### Centered SOAP: correct the projected mean, not the force

**Test.** Keep V19, both data sources, protection, 12 epochs, `--soap-audit`
and the same native binary on Ada. Add only `--soap-center` vs raw SOAP.
Pair initializations 42/43/44 with draws 43/44/42, respectively. Test the
moving-basis mechanism: the normalized step should not exceed the
equal-decay bound, and validation spikes should disappear without a
force or gradient clamp. Not a comparison against `--soap-guard`.
[Work](central3_curves.csv), [optimizer audit](central3_audit.csv),
[leading residuals](central3_heads.csv), [checkpoint selection](central3_selection.csv).

| 36 epochs per arm | Raw | Centered |
|---|---:|---:|
| Block-epochs exceeding the bound | 2,704 | 0 |
| MatPES validation F RMSE >500 meV/Å | 13 | 0 |
| Largest MatPES F RMSE, meV/Å | 64,399.98 | 385.80 |
| KrF₂ leads head squared error | 27 | 1 |
| Mean training, s per 12 epochs | 125.30 | 125.40 |
| STO-40 Verlet pass | 6/9 | 3/9 |

The control at seed 44, epoch 2 assigns 99.9973% of MatPES SSE to
the six-atom KrF₂ frame (2,206 eV/Å component RMSE). Its best epoch
was 1, vs 11 centered. The [pooled final head](central3_kr.csv)
collapses 1,226.37 → 299.77 meV/Å, **but the other 511 structures**
move 295.65 → 296.31. Do not call this a fourfold accuracy gain.

[Final paired development masks](central3_paired.csv), meV/Å:
general 233.18 → 232.60 [−1.16,−0.03], rare 384.28 → 387.33
[+0.66,+5.52], low 171.36 → 171.09 [−2.83,+2.11]. These grouped
intervals do not quantify seed uncertainty. Both pass 15/15 numerical
comparisons and 3/3 large-cell trajectories. **Reject general promotion.**
Use the same centered optimizer on both sides of the independent-width
screen to avoid selecting a new geometry by one catastrophic control.

### Does the sparse optimizer explain catastrophic extrapolation?

Expanded V19, 12 epochs, 49,152 updates, 12,582,912 presentations.
Each intervention uses the same three seeds, same draws, equal evaluation
budget and its **own build's control**. A change must improve generalization
without sacrificing a panel or physical qualification. Do not select by
the one KrF₂ frame. The first three rows share the same control.

| Update rule | General | Rare | Low | MatPES >500 epochs /36 | Small STO passes /9 |
|---|---:|---:|---:|---:|---:|
| Standard | 232.95 | 388.47 | 170.36 | 5 | 4 |
| Active cautious Adam | 232.88 | 385.70 | 171.95 | 5 | 2 |
| SOAP β₁=β₂=0.98 | 234.42 | 388.61 | 171.90 | 3 | 6 |
| Standard, second build | 232.56 | 386.42 | 170.65 | 11 | 3 |
| Hold absent SOAP matrices | 233.08 | 387.61 | 169.88 | 0 | 4 |

`--active-caution` regresses upstream-validation-only low by 1.89
[+0.07, +3.60]; general and rare unresolved. Seed 44 epoch 3:
**250.58 eV/Å** on KrF₂ alone. Shorter SOAP memory worsens general
[+0.33, +3.00]. `--active-soap` suppresses all >500 events **in this
screen**, but the 11 control events are one fit and general worsens
[+0.04, +1.02]. The control reaches 138,361 eV/Å on KrF₂ (epoch 3,
seed 44); the full head reaches 4,039,268 meV/Å. Training loss also
spikes. Near-unit SSE shares rounded to nine significant digits cannot
recover the remainder reliably; those diagnostics are blank. All
75 numerical and 15 large-cell checks pass. No optimizer promotion.

- Active: [contrasts](active3_paired.csv), [heads](active3_heads.csv),
  [work](active3_curves.csv), [checks](active3_selection.csv).
- Short memory: [contrasts](beta3_paired.csv), [heads](beta3_heads.csv),
  [work](beta3_curves.csv), [checks](beta3_selection.csv).
- Hold: [contrasts](hold3_paired.csv), [heads](hold3_heads.csv),
  [work](hold3_curves.csv), [checks](hold3_selection.csv).

**Crossed randomness.** For weight seeds 42/43/44, draw seeds
42/43/44, [44/42/43](draw3_heads.csv) and [43/44/42](cycle3_heads.csv)
complete the 3×3 grid. The three permutations show 5, 2 and 16 MatPES
epochs over 500; KrF₂ leads all 23. General RMSE across these groups is
232.95, [235.31](draw3_paired.csv), [232.92](cycle3_paired.csv).
The two controls change both order **and the sampled ordinary subset**
for an individual fit; only the full exposure multiset across three fits
is identical. Even [repeating identical binaries and draws](same3_heads.csv)
gives 1 event instead of 5; same A4000s in 43/44, second Ada in 42.
[Repeated scores](same3_paired.csv) 233.24/388.60/170.46, all intervals
include zero. Do not infer a treatment effect from one tail trajectory
or interpret a formula bootstrap as uncertainty across training runs.

[Reconstructed 100-epoch exposure](growth3_exposure.csv): reproduce
all 300 draw hashes with `BalancedDraw`, counting the five Sb–Kr–F
siblings, one Kr–Si example and elemental Kr separately. Batch positions
are one-based; −1 means absent or no prior encounter. Of 113 MatPES
head spikes above 500, 89 fall in epochs 21–70, only 2 in 71–100.
Sixteen occur in 53 epochs with **no** joint Kr+F presentation. The
three worst epochs each saw two joint frames and no Kr–Si. This does
not identify causes or recover unsaved model outputs.

### SOAP basis audit: which parameters are at risk?

With equal β, fixed coordinates imply |bias-corrected mean| ≤ RMS.
The 144 epoch maxima in two paired 12-epoch studies (including pre-guard
measurements) fall in S1 chemical matrices 138 times, **Kr 69, Ar 58**.
Read `sp_z` from the saved model, not atomic-number order. Blocks
2–665 are indexed by term, species, then A/B. Across the first three
pairs the largest unguarded normalized update is 788.49 (Kr); a guarded
run would have reached 981.38 before bounding (also Kr). This is
**before** learning rate and back-projection, not the norm of the
parameter change. Peaks do not prove the cause of an individual spike.

- [Ordinary draws](guard3_paired.csv): 233.08/388.10/169.84 →
  232.83/387.32/170.24. No resolved gain. KrF₂ leads MatPES SSE in
  9→2/36 epochs; none over 500. [Audit](guard3_audit.csv),
  [head attribution](guard3_heads.csv), [qualification](guard3_selection.csv).
- [Rotated draws](rot3_paired.csv): 233.23/384.97/170.40 →
  232.92/383.85/171.69. Low regresses [0.015, 2.585]; upstream-only
  low interval includes zero. KrF₂ leads 17→3/36, head over 500 in
  2→0. [Audit](rot3_audit.csv), [attribution](rot3_heads.csv),
  [qualification](rot3_selection.csv). Only 5→6/18 small STO passes
  across both experiments. No promotion on short runs.

Two unguarded graph/eager parity failures at seed 42 are **one**
STO-40 stress discrepancy, 1.948e−7 eV/Å³. A previous diagnostic
printed the cumulative failure on the finite-difference line too.
Replaying all nine graph/eager/0.8 Å combinations for three checkpoints
passes the derivative-only test in all nine; those two comparisons to
FP64 still fail and still return exit 2. No tolerance changed.

### Replication of the 100-epoch recipe comparison

Three paired seeds, same [diagonal comparison](#larger-v19-pool-at-fixed-100-epoch-budget)
on RTX A4000. The independent variables are **both** pool size and replay.
Hold V19, 409,600 updates, 104,857,600 presentations, optimizer, split and
evaluation definitions fixed. Reverse execution order at seed 43.
[Mean train-only time](growth3_curves.csv) 1,248.28 → 1,267.36 s.
Scores pool squared component errors; no inference ensemble. Intervals
resample matched formula groups, not independent draws of training seeds.

| Mask | Original 32k | Expanded 64k | 95% Δ | Original selected | Expanded selected |
|---|---:|---:|---:|---:|---:|
| General OMat24 | 224.70 | 222.77 | −2.92 to −0.92 | 224.81 | 224.92 |
| Rare high-force contacts | 376.39 | 370.34 | −14.09 to +2.15 | 377.07 | 373.79 |
| Low MatPES | 168.22 | 163.16 | −10.79 to −0.26 | 167.16 | 163.16 |
| Low, upstream validation only | 127.69 | 125.91 | −4.86 to +1.39 | 126.85 | 125.42 |

[Epoch 100](growth3_force.csv), [paired](growth3_paired.csv) versus
[best validation](growth3_best_force.csv) (epochs 93/98/96 → 55/100/80).
All [selected intervals](growth3_best_paired.csv) include zero. In
[final numerical checks](growth3_selection.csv) the original seed 43
misses synthetic 0.8 Å stress (1.7032e−7 vs limit 1.3031e−7 eV/Å³);
other 29 checks pass. Both recipes pass just 1/9 small and 3/3 large
STO Verlet starts. No promotion or larger campaign.

**Outlier cost.** On the separate 512-frame MatPES validation split,
[per-head logs](growth3_heads.csv) show 10 → 113 of 300 post-training
epoch evaluations above 500 meV/Å, and 2 → 56 above 1,000. Neither
OMat24 validation series exceeds 500. The expanded seed 44 at epoch 28
scores 7,461.63 on MatPES but 239.02 on OMat24. This is not a saved
checkpoint; assigning a specific parent to that spike is not possible.

[Replay](growth3_replay.csv) of 109 successive validation minima plus
six finals reproduces logged MatPES RMSE within 0.005 meV/Å. The
expanded seed 43 selected and final rows are separate evaluations of the
same checkpoint. At epoch 100 the pooled MatPES validation error rises
286.66 → 339.62. [KrF₂](growth3_kr.csv) per seed: 1.59/1.92/1.77 →
9.94/1.86/4.69 **eV/Å**; the remaining 511 frames: 282.12 → 283.03
meV/Å. [Elemental sites](growth3_influence.csv) worsen 431.53 → 469.77.
No outlier is removed for model selection.

The 1,408 retained OMat24 static TRAIN shard censuses contain only two
joint Kr+F parents: five siblings of `agm005290458` (Sb₂Kr₆F₂₂),
already trained, and five of `agm005231779` (Kr₄F₈), vetoed by the
held-out reduced formula. **No new admissible joint parent here.**
The expansion adds one Kr–Si frame. This is not a survey of all
available DFT archives.

### Free directed filters versus chemical factorization

Can a separate 20 × 8 radial correction per ordered pair improve the
accuracy of the **same compiled inference path**? V19 → V23 (437,877 →
1,540,117 trainable coefficients, zero-initialized corrections). Same
expanded 64k-replay sample streams, 49,152 updates, reverse run order
for the second seed. Stop early on a resolved general regression or a
major extrapolation failure. Both occur.

[Final scores](free2_force.csv) and [paired intervals](free2_paired.csv),
seeds 42/43: general 232.14 → 233.82 (+0.17 to +3.43), rare
386.45 → 386.61 and low 171.11 → 170.59 (both unresolved). On
[KrF₂](free2_impact.csv), 2.53 → **134.45 eV/Å** in seed 42;
2.55 → 4.42 in seed 43. The 511 other frames change 296.0 → 297.9
and 292.7 → 290.3 meV/Å respectively. [Train-only](free2_curves.csv)
126.45 → 139.70 s on Ada, 150.22 → 165.78 s on A4000.
[Checks](free2_selection.csv): 20/20 numerical, large STO 2/2 each,
small STO 1/6 → 3/6. Do not trade extrapolation for two extra passes.

### Periodic chemistry versus a shuffled grouping

Can periodic neighbors provide a useful prior for the pair gates?
Keep the V19 potential and its initial function fixed. Use
`--pair-basis 0`, `1` (periodic columns), `2` (shuffled membership with
the same group sizes). Change trainable coordinates only. The control
for an apparent gain from periodicity is **both** the original model and
the shuffled basis. Same expanded random pool, replay 65,536, 12 epochs,
49,152 updates per fit, three paired seeds 42–44. Rotate order; seeds
42 and 44 on RTX 4000 Ada, 43 on RTX A4000. Final EMA, no seed selection.

| Frame/atom mask | Unshared | Periodic | Shuffled |
|---|---:|---:|---:|
| General OMat24 | 232.89 | 232.71 | 232.54 |
| Rare high-force contacts | 387.45 | 385.96 | 385.48 |
| Low MatPES | 169.32 | 172.64 | 171.83 |
| Low, upstream validation only | 130.85 | 133.29 | 134.27 |
| STO-40 Verlet passes | 2/9 | 5/9 | 4/9 |

[Pooled component RMSE](basis3_paired.csv) in meV/Å. Neither alternative
resolves general or rare errors against unshared at 95% by formula.
Periodic sharing worsens the low mask (+0.30 to +6.10); shuffled worsens
validation-only low (+1.14 to +6.06). All nine large runs pass.
Stress parity misses: unshared seed 44 nominal, shuffled seed 42
nominal and eager. No adjustments to tolerances.
[KrF₂](basis3_impact.csv) improves in all three periodic comparisons,
but the 511 other frames get worse for two seeds. Do not scale this
grouping. [Per-fit scores](basis3_force.csv), [work](basis3_curves.csv),
[checks and checkpoint hashes](basis3_selection.csv).

### Elemental phases: missing data and missing wells

[TRAIN census](unary_census.csv) over the six source files in the
expanded random arm: 4,486/2,019,167 single-element structures (49,043
atoms; 2,031 MatPES and 2,455 OMat24). **Zero** in the new block of
753,664. Only 48 in the original 720,896 ordinary OMat24 frames; 2,407
in the protected suffix. `low` means ≥half of sites below 0.5 eV/Å;
`peak_ge5` means at least one force norm ≥5 eV/Å. `expected_epoch`
accounts for the 65,536 low replays, ordinary sampling and protection.
These are full structures, not counts of same-species bonds in compounds.

**Independent property reference, development use only.** Use the 63
elements and four cubic phases of [Tahmasbi et al.](https://doi.org/10.1038/s41524-026-02251-2)
([roster](https://doi.org/10.14278/rodare.4596)), not the placeholder
labels in their input XYZ. Reconstruct SC, BCC, FCC and diamond primitive
cells at the seven [ACWF VASP-PBE](https://doi.org/10.1038/s42254-023-00655-3)
volumes, −6% to +6%, 1,764 structures per model. The same DFT grid
is used for all methods. Not necessarily the same PAWs or magnetic
states as training. No formula or prototype disjointness claim.

| Model, final EMA for Loup | Interior /252 | Volume within 4% /252 | Lowest /63 | Phase RMSE | Curve RMSE | Pressure RMSE |
|---|---:|---:|---:|---:|---:|---:|
| K5, OMat24 | 133 | 114 | 48 | 248.0 | 27.88 | 8.68 |
| V19 original, OMat24 | 152 | 136 | 49 | 213.1 | 26.16 | 8.64 |
| V19 expanded, OMat24 | 154 | 142 | 48 | 193.1 | 25.52 | 8.92 |
| V19 expanded, MatPES | 162 | 149 | 49 | 177.0 | 24.95 | 9.00 |
| ILMlip OAM-M | 186 | 177 | 56 | 137.3 | 20.88 | 9.65 |
| DPA4C Mini | 210 | 203 | 53 | 144.1 | 17.13 | 13.03 |
| DPA4C Air | 207 | 200 | 55 | 90.0 | 14.21 | 8.28 |
| DPA4C Plus | 208 | 195 | 58 | 86.9 | 14.37 | 6.26 |
| DPA4 Mini | 218 | 213 | 57 | 81.2 | 10.32 | 3.65 |
| GRACE-3L-OMAT-large | 214 | 211 | 60 | 55.1 | 14.00 | 10.76 |

[All 18 evaluations](unary34_summary.csv) · [phase records](unary34_phases.csv)
· [paired differences](unary34_paired.csv). Require an interior sampled
minimum and a lower, positive-curvature stationary point inside the grid
in a third-order Birch–Murnaghan fit. All 252 DFT volumes and moduli
reproduce the published fits to <5e−7 relative error. Report symmetric
percentage differences `200*(prediction-reference)/(prediction+reference)`
for fits only. Failed fits **do** count against the 4% volume total.
Lowest phase and all six pair gaps per element use fixed central DFT
volumes, not fitted minima. Phase and curve errors in meV/atom, the
latter for the six energies relative to each phase's center. Pressure
in GPa across all seven volumes. Outliers matter: for GRACE, median
per-curve pressure RMSE is 0.54 GPa but three hydrogen phases exceed
80 GPa. No thermodynamic stability claim.

10,000 paired resamples of entire elements, seed 20261217. Against the
expanded OMat24 head, OAM-M gets +13.9 percentage points within 4%
[+7.5,+20.6]; DPA4 Mini +28.2 [+21.8,+34.9]. The two V19 pools are not
resolved on volume, curve, pressure or phase RMSE. The gap is broader
than force tails. These intervals do not include training-seed variance.

Reproduce with [`unary_eos.py`](../../tools/loup_f_gate1/unary_eos.py)
and the pinned source URL in its help. Use `SOURCE prepare PANEL.xyz`,
then `oracle_panel CHECKPOINT HEAD PANEL.xyz > PRED.csv` (FP64 EMA) or
`SOURCE external PRED.csv MODEL WEIGHTS_DIR` with the release calculator.
For all models use `SOURCE score phases.csv NAME=PRED.csv ...` then
`SOURCE aggregate phases.csv summary.csv paired.csv --baseline NAME
--checkpoint NAME=WEIGHTS ...` (repeat the last option for each model).
No energy or volume fit to model outputs enters the DFT reference.

### Does higher elemental loss weight repair the gap?

**Reject fourfold weighting for the general model.** Same expanded pool,
12 epochs, high replay, V19 seed 42, [matched work](weight42_curves.csv),
`--unary-weight 1` vs `4`. Same [draw hash](weight42_selection.csv),
4,486 affected TRAIN structures, unchanged E0 fit. Training 123.84 vs
124.02 s on Ada. [OMat24 head volume successes](weight42_summary.csv)
rise 123 → 139/252 ([+2.8,+10.3 percentage points](weight42_properties.csv)),
but pair order stays 338/378, lowest stays 45/63, and the phase RMSE
interval crosses zero. MatPES volume success change is unresolved.

[Force RMSE](weight42_force.csv) **worsens on every panel**: general
231.67 → 232.94, rare 380.60 → 388.01, low 168.58 → 172.79.
[Formula intervals](weight42_paired.csv) exclude zero, also for
validation-only low. [MatPES elemental sites](weight42_impact.csv)
428 → 472; KrF₂ 3.66 → 9.42 eV/Å. STO-40 Verlet 1/3 for both.
This is one seed, not a rejection of new elemental environments.

### Does independent sender and receiver sharing help?

V22 replaces one even radial product by additive element roles. The other
even product and both skew terms remain. [Paired seeds 42 and 44](role2_selection.csv),
same expanded recipe, [work and draws](role2_curves.csv), 12 epochs.
V19 → V22 [general/rare/low](role2_force.csv) 233.03/385.18/167.23 →
233.29/385.25/168.55, [all intervals](role2_paired.csv) cross zero.
[KrF₂](role2_impact.csv) improves in both fits but the remaining 511
validation frames and the elemental subset both worsen in both fits.
Small STO Verlet 1/6 → 3/6. Do not scale based on one parent.

### Larger V19 pool at fixed 100-epoch budget

Compare the two diagonal cells of the [12-epoch factorial](#separating-data-diversity-from-low-force-replay)
on trillian, seed 42. A joint recipe test, **not** an estimate of the
effect of data alone. Keep 409,600 updates, 104,857,600 presentations and
the directed P14 backbone. Different pools imply different draws; S1/S2
work grows 16.53/31.75 → 17.02/32.75 billion directed edges. Train only
1,247.91 → 1,264.41 s. [Learning curves](growlong_curves.csv).

| Pool / quiet replays | Selection | General | Rare | Low | Small STO Verlet |
|---|---|---:|---:|---:|---:|
| 1.266M / 32,768 | Final | 224.33 | 376.54 | 169.99 | 0/3 |
| 2.019M / 65,536 | Final | 222.20 | 367.27 | 162.69 | 0/3 |
| 1.266M / 32,768 | Validation, epoch 93 | 224.29 | 377.45 | 168.19 | 1/3 |
| 2.019M / 65,536 | Validation, epoch 55 | 226.90 | 377.11 | 163.26 | 1/3 |

[Final](growlong_force.csv) paired formula [intervals](growlong_paired.csv):
general −3.9 to −0.3, rare −21.1 to +1.7, low −15.3 to −1.0.
On upstream validation-only low, 131.08 → 123.79. Against the expanded
12-epoch fit, [general and rare improve](growlong_scale.csv), not
clearly [low](growlong_scale_force.csv). At [validation minima](growlong_best_force.csv)
the general effect **reverses** (+0.6 to +4.4); [other intervals](growlong_best.csv)
include zero. All four pass their five [numerical](growlong_selection.csv)
[checks](growlong_selected.csv) and large STO runs.

Do not promote. On the separate 512-structure MatPES validation set,
[KrF₂](growlong_kr.csv) rises 1.59 → 9.94 eV/Å at the final epoch and
accounts for 51.2% of expanded SSE. Including it: 280.7 → 405.8 meV/Å.
Diagnostic excluding it: 276.9 → 283.7. [Elemental sites](growlong_influence.csv)
also regress 376.6 → 493.2. No challenge sibling or label is added to TRAIN.

### Does normalizing the tensors stabilize extrapolation?

**No evidence for scaling V21.** Change only `--tensor-norm C` on V19,
2.019M pool, high replay. Normalize each nonscalar radial multiplet
before forming Gram and cubic invariants. Test whether compressing large
multiplet norms without discarding amplitudes improves rare contacts by
at least 1% without degrading general or quiet sites. Refit C=0 in the
same build. [Nine fits](tensor3_selection.csv), paired seeds 42–44,
12 epochs, identical draws and work within seed, final EMA.

| C | General | Rare | Low | Small STO Verlet passes |
|---:|---:|---:|---:|---:|
| 0 | 233.00 | 387.05 | 170.75 | 4/9 |
| 1 | 232.44 | 385.18 | 169.30 | 3/9 |
| 4 | 233.04 | 384.32 | 171.16 | 3/9 |

[Formula intervals](tensor3_paired.csv) include zero for both comparisons
on all three panels and validation-only low. All 45 numerical checks
and nine large-cell trajectories pass. [Per-fit scores](tensor3_force.csv),
[work curves](tensor3_curves.csv). The [KrF₂ outlier](tensor3_impact.csv)
gets worse at seed 42 (2.69 → 11.81 → 48.60 **eV/Å**); seed 44 goes
the other way at C=4 (4.87 → 1.63). Not a reliable repair.

### Which force terms fail on rare chemistry?

[Signed decomposition](growlong_attribution.csv), `force_components`
on all 512 MatPES validation frames at eight checkpoints. Keep the
entire differentiable path to each energy term. Report component RMS
(eV/Å) and dot products with the force error divided by its squared
norm. The four projections **minus** the DFT projection sum to one;
RMS values do not add. Maximum FP64 vector closure error <1.4e−13,
RMS disagreement with the FP32 predictor <8.4e−6 eV/Å.

* On `mp-558928` the expanded final model's shared head, elemental
  readout and packet have RMS 12.73, 5.00 and 0.50; projections +1.276,
  −0.482 and −0.045. The core is zero. At validation epoch 55 the
  head and elemental readout still have RMS 8.79 and 11.73 despite
  net error 2.45. **Cancellation is not calibration.**
* On the same frame at V21 C=4, seed 42, the elemental readout explains
  +0.856 of the signed residual vs +0.013 from P14. The failing term is
  not consistently the same across fits. Test support and local readout
  conditioning before spending more compute on packet transport.
* `others` excludes KrF₂, N (`mp-1080711`) and Ho₂Si₃Pd (`mp-1212362`)
  only for sensitivity analysis: 259.96 → 259.13 meV/Å at E100.
  Keep all 512 structures for model comparison.

The [5,000-atom Ada comparison](growlong_ada.csv) at fixed V19
architecture gives 153.943 → 153.945 ns/atom-step, not A100 data.
[Phonon RMSE](growlong_phonons.csv) worsens on all three cells:
1.002 → 1.385 THz Si, 0.986 → 1.167 STO, 0.698 → 0.752 SiO₂.
The OMat24 head still misses all three negative STO modes; spurious
negative silica modes fall from eight to five. These are cross-method
PBEsol references, not held-out OMat24 labels.

### Can a wider packet neighborhood rescue a cheaper first stage?

[Four fresh fits](shell42_selection.csv), expanded V19, high replay, 12
epochs, seed 42 on leeloo. Same draws and [optimizer work](shell42_curves.csv).
Relative to 4.2/5.2 Å, moving P14 to 6.0 Å increases its directed edge count
3.93 → 6.10 billion, training 123.84 → 139.85 s, without a resolved
[force improvement](shell42_paired.csv). Reducing S1 to 3.8 Å saves 26%
of its edges, but general increases 232.28 → 239.71. The 3.8/6.0 combination
costs 133.04 s and regresses general to 238.38 and rare to 390.78, both
intervals above zero. [All masks](shell42_force.csv). Keep 4.2/5.2;
[Mirrored Ada whole-step windows](near38_ada.csv), STO 5,000, 10,000
steps of 1 fs per run, same P14 cutoff: median 153.88 → 145.14
ns/atom-step at 3.8 Å. The 5.7% saving comes with a 7.43 meV/Å
general error increase; this is a tradeoff, not a free improvement.

### How broad is the remaining error?

Compare the original-pool V19 epoch 100 below, not a seed ensemble,
with released weights on **identical full-mask structures**. This does
not imply identical training exposure or that any model used the same DFT
surface in training. In particular several external models use a single
head when scored on both sets. Force component RMSE in meV/Å.

| Checkpoint | OMat24 general | OMat24 rare | MatPES low |
|---|---:|---:|---:|
| Directed V19 | 224.33 | 376.54 | 169.99 |
| ILMlip OAM-M | 205.96 | 338.30 | 155.24 |
| DPA4C Mini | 220.56 | 368.15 | 212.23 |
| DPA4C Plus | 194.61 | 317.88 | 180.83 |
| DPA4 Mini (not DPA4C) | 148.05 | 248.20 | 124.96 |
| GRACE-3L-OMAT-large | 120.39 | 196.17 | 116.02 |

[Inputs](long19res_inputs.csv) · [residuals](long19res_summary.csv) ·
[by element](long19res_elements.csv). On general OMat24 V19 beats V17
for 65/78 elements but Plus for only 1/78 and GRACE for none. Residual
cosines with V19 are 0.904 for V17, 0.760 for Plus, 0.510 for GRACE.
V19's projection slope on DFT is 0.995. Roughly half the excess squared
error over Plus is parallel to the reference forces. A global rescale
or filling a few isolated holes is unlikely to suffice.

[Geometry strata](long19res_coord.csv) are descriptive. S1 counts
neighbors within 4.2 Å including nonzero periodic images, S2_only counts
4.2–5.2 Å, distinct S1 counts species. CN uses a 1.25× sum of ASE
covalent radii within 5.2 Å. Dipole and quadrupole are the norm of the
mean unit vector and √(3/2) times the Frobenius norm of the mean traceless
unit dyad over CN, both zero for CN=0. `gap_share` is a bin's V19 minus
Plus SSE divided by the total difference. `stage_share` uses local minus
P14 for the separate 12-epoch seed 42 fits. Of 27,755 general sites,
15,712 have fewer than 12 S1 neighbors and contribute 64.9% of that
stage gain. This motivates testing the outer range separately, not
assuming a longer cutoff must help.

### Which gains survive a long run?

At epoch 100 the directed S1 filters improve general OMat24. This is
one paired fit, not a population estimate across training seeds. Same
trillian RTX A4000, seed 42, original bp100 pool, 32,768 low-force
replays, identical draws through 409,600 updates, 104,857,600 structures,
16.53 billion S1 and 31.75 billion S2 interactions. Force component
RMSE (meV/Å) on the established **development** masks, not locked tests:

| Initial choice | General | Rare | Low | Low, upstream validation only | Train s |
|---|---:|---:|---:|---:|---:|
| Symmetric V17 | 228.40 | 387.55 | 167.63 | 134.31 | 1197.68 |
| Directed V19 | 224.33 | 376.54 | 169.99 | 131.08 | 1247.91 |

[Paired formula intervals](skew19long_paired.csv) for the first three
differences: −5.82 to −2.26, −29.01 to +4.45 and −7.05 to +12.12.
General MAE improves by 3.43 [2.65, 4.17]. Do not promote for rare
chemistry from these point estimates. [Errors](skew19long_force.csv) ·
[work](skew19long_curves.csv) · [gates](skew19long_selection.csv).
Against its own independent [12-epoch fit](skew19long_scale_force.csv),
V19 improves general by 10.28 [8.20, 12.18] and rare by 10.63 [0.42, 21.83];
[low is unresolved](skew19long_scale.csv). The short run has its own LR
decay; it is not epoch 12 of the long run.

Both validation minima occur at [epoch 93](skew19long_selected.csv).
There the same comparison is 228.27/388.80/167.73 → 224.29/377.45/168.19;
only general resolves ([errors](skew19long_best_force.csv),
[intervals](skew19long_best.csv)). At epoch 100, on the full 512-frame
[MatPES validation set](skew19long_influence.csv), other elemental sites
excluding mp-1080711 improve 447.1 → 342.6 while mp-1080711 worsens
745.4 → 840.9. The largest term remains Ho₂Si₃Pd. On the separate
[PhononDB PBEsol diagnostic](skew19long_phonons.csv), V19 OMat24
RMSE is 1.002/0.986/0.698 THz for Si/STO/SiO₂. It misses all three STO
modes below −0.5 THz and gives eight such modes in silica where DFT has none.

[Whole steps](skew19long_ada.csv), 5,000-atom STO, MatPES head, RTX 4000
Ada leeloo, mirrored ABBA/BAAB and swapped build order, 250 warm + 9,750
timed Verlet steps per window: 140.84 → 153.82 ns/atom-step (+9.2%),
217,120,768 sampled device bytes for both. All 16 large trajectories pass;
small STO-40 seed 42–44 passes 1/3 → 0/3 for final weights and 1/3 → 1/3
for selected. All 20 numerical checks pass. Not A100 or deployment clearance.

#### Separating data diversity from low-force replay

Full V19 factorial, three paired seeds, 12 epochs, protected tails
unchanged. Increasing replay displaces ordinary OMat24 slots, not the
229,325 protected draws. [Per-fit errors](joint19_force.csv) ·
[paired intervals](joint19_paired.csv) · [work](joint19_curves.csv) ·
[validation](joint19_influence.csv) · [physics](joint19_selection.csv).

| Pool | Replay | General | Rare | Low | Small Verlet pass |
|---|---:|---:|---:|---:|---:|
| Original | 32,768 | 234.56 | 392.75 | 173.78 | 3/9 |
| Original | 65,536 | 234.46 | 388.51 | 168.86 | 5/9 |
| Expanded random | 32,768 | 233.25 | 386.72 | 175.50 | 5/9 |
| Expanded random | 65,536 | 232.74 | 388.81 | 168.53 | 2/9 |

At [high replay](joint19_orig64.csv), expansion improves general by
1.72 [0.74, 2.74], not rare or low. Within the [expanded pool](joint19_grow64.csv),
replay improves low by 6.96 [3.66, 10.30] and upstream-validation low by
5.09 [2.89, 7.21], not general or rare. At the two additional corners,
V19 beats V17 on all three masks ([original 64k](joint19_origrank.csv)
and [expanded 32k](joint19_growrank.csv)). All large runs pass but five
of 60 numerical gates fail. Scale expanded 64k only as an accuracy test.

#### Does a second interaction buy enough accuracy?

Retain P14. Same expanded 64k, 12 epochs, seed 42, identical draws;
the S1-only row drops S2 work. V20 replaces the P14 readout with 12
radial scalar/vector/quadrupole channels; mode 8 adds axial weighting.
All clocks as above, paired separately against P14 on leeloo. The
V20 fits use the faster standardization pass; setup is outside the clocks.

| Model | General | Rare | Low | Whole ns/atom-step | Paired P14 |
|---|---:|---:|---:|---:|---:|
| V19 P14 | 232.19 | 384.00 | 166.45 | — | — |
| [Strictly local](local19_ada.csv) | 256.37 | 413.08 | 178.88 | 124.74 | 153.03 |
| [Transport](joint7_ada.csv) | 234.02 | 384.75 | 170.82 | 182.76 | 153.56 |
| [Axial transport](joint8_ada.csv) | 232.82 | 387.57 | 170.15 | 195.54 | 154.00 |

[Local loses on all masks](interact42_paired.csv); its sampled allocation
is 206,635,008 vs 217,120,768 bytes. [Errors](interact42_force.csv) ·
[work](interact42_curves.csv) · [gates](interact42_selection.csv).
On [three paired seeds](interact3_paired.csv), transport costs 19% more
per MD step in the seed-42 comparison without a resolved force improvement:
232.74/388.81/168.53 → 233.24/385.86/168.82. Differences [−0.57,+1.58],
[−8.71,+2.37], [−4.44,+5.27]. Small gate 2/9 → 4/9, not clearance.
[Errors](interact3_force.csv) · [work](interact3_curves.csv) ·
[gates](interact3_selection.csv). Do not extend these banks to 100 epochs.

### Directed radial shapes: a gain at fixed update count

Does the *shape* of the radial filter need to depend on which atom
receives a message? V17 has a directional gain but four symmetric factor
pairs for each radial mixing entry. `--chemical-mix 4 --ordered 1`
(V19) retains two symmetric terms and gives the other two **odd exchange
parity**: `A_i B_j − B_i A_j`, exactly zero on elemental pairs. Same
437,877 parameters, 20 channels, P14, cutoff, objective and sample
sequence within each comparison. Compile both directions once per
trajectory. They share the basis; differentiate **both** contributions
to the same scalar energy. No exchange of unlike species in a fixed
environment is assumed. The change costs extra directed rows, not
another message pass.

Three paired fits (42–44), 12 epochs, 49,152 blocked SOAP steps,
12,582,912 presentations per fit. All values are full development
RMSE; intervals for V19 minus V17 include paired fits and formula
resampling. Only three independent seeds.

| Pool and low-force replay per epoch | Mask | V17 | V19 | Paired 95% change |
|---|---|---:|---:|---:|
| Original, 32,768 | General | 240.32 | 234.56 | −6.79 to −4.75 |
| | Rare | 396.35 | 392.75 | −9.71 to +3.64 |
| | Low | 177.03 | 173.78 | −7.14 to +0.50 |
| Random expansion, 65,536 | General | 238.29 | 232.74 | −7.07 to −4.25 |
| | Rare | 396.29 | 388.81 | −13.00 to −1.51 |
| | Low | 174.12 | 168.53 | −8.85 to −2.36 |

Original: [paired](skew19_paired.csv), [errors](skew19_force.csv),
[work](skew19_curves.csv), [gates](skew19_selection.csv),
[influence](skew19_influence.csv). Expanded: [paired](skew19low_paired.csv),
[errors](skew19low_force.csv), [work](skew19low_curves.csv),
[gates](skew19low_selection.csv), [influence](skew19low_influence.csv).
The [cross-pool comparison](skew19low_distribution.csv) also changes the
replay count and should **not** be read as a pure effect of data volume.
On the expanded pool the upstream-validation-only low mask improves
137.96 → 131.13. Validation KrF₂ in fit 44 drops 30.22 → 5.72 eV/Å
but still contributes 24% of MatPES squared error. Keep it in the score.

**Not a production pass.** Original-pool V19 fails nominal graph and
eager stress for fit 43 (1.2131e−7 vs 1.0e−7 eV/Å³). Original STO-40
Verlet passes 1/9 → 3/9; expanded 3/9 → 2/9 despite all 30 expanded
numerical checks passing. Every large STO trajectory passes.
Expanded train-only cost, seconds per 12 epochs: 120.05 → 124.30 on
Ada, mean 143.95 → 152.22 on A4000. The [separate original-pool
whole-step comparison](skew19_ada.csv), seed 42, 5,000-atom STO on
RTX 4000 Ada, same process with both build orders, gives 141.67 →
154.22 ns/atom-step (+8.9%), sampled device allocation 217,120,768 B
for both. Not an A100 timing. Test whether the gain persists at the end
of a matched long schedule before scaling this variant.

### Higher rank without more neighbor work

V17 uses four symmetrized factor pairs per S1 radial basis and channel
instead of one: rank **at most** eight instead of two. Added factors have
one side zero at initialization. The 437,877-weight fit still compiles to
the same active-pair 20 × 8 table as the 278,517-weight V14 fit. Use
`--ordered 1 --chemical-mix 3` vs `1` for the mix, with the bp100/random
settings below, **12 epochs**, seeds 42–44. The optimizer, initialization
of the common weights, sampling and neighbor counts are matched. The
higher rank costs training time, not an extra traversal in dynamics.

| Full development mask | Rank 2 | Rank 8 | Paired change, 95% |
|---|---:|---:|---:|
| General | 244.02 | 240.45 | −4.73 to −2.50 |
| Rare high force | 406.14 | 396.25 | −14.53 to −5.33 |
| Low MatPES | 182.39 | 176.68 | −9.73 to −1.75 |
| Low, upstream validation only | 143.56 | 139.79 | −10.47 to +0.96 |

[Per-fit errors](rank3_force.csv) · [paired formulas](rank3_paired.csv)
· [draws and learning curves](rank3_curves.csv) · [checkpoints and gates](rank3_selection.csv)
· [validation tails](rank3_influence.csv). Pool squared errors, not
predictions. General, rare and low improve for each seed. The intervals
resample formulas conditional on these three fits; they do not capture
training-seed uncertainty. Mean A4000 training time 133.62 → 142.10 s
for 49,152 updates. All 30 reference checks pass. Small STO Verlet
passes 1/9 → 2/9; large 3/3 → 3/3. Advance to a matched longer fit,
not production.

[Mirrored Ada Verlet](rank3_ada.csv), 5,000-atom STO, seed 42, 1 fs,
250 warm + 9,750 timed steps, same native graph protocol below. Mean
140.774 → 140.663 ns/atom-step, no material difference. Max sampled
device use 212,926,464 → 217,120,768 bytes; not model weights alone.
All 16 windows passed the 10 ps peak gate. Not A100.

#### The short-run rank advantage does not persist at epoch 100

Use the [same long-run protocol](#matched-100-epochs-chemistry-helps-but-one-nitrogen-cell-gets-much-worse)
and change only `--chemical-mix 1` to `3`, same draw digest, seed 42.
[Curves](ranklong_curves.csv) · [final](ranklong_selection.csv) ·
[validation-selected](ranklong_selected.csv). Train-only time on separate
A4000 boards: 1,123.54 vs 1,197.68 s. Rank eight has an epoch-loss spike
to **993.82** at epoch 40, after 41.81 at 39. The EMA validation RMSE did
not show the same spike. Do not equate this with stable optimization.

| Full mask, force RMSE (meV/Å) | Rank two 100 | Rank eight 100 | Paired Δ, 95% | Rank two 91 | Rank eight 93 |
|---|---:|---:|---:|---:|---:|
| OMat24 general | 228.77 | 228.40 | −2.03 to +1.19 | 229.11 | 228.27 |
| Rare high force | 388.96 | 387.55 | −16.08 to +13.35 | 389.55 | 388.80 |
| MatPES low | 168.30 | 167.63 | −7.72 to +7.26 | 168.53 | 167.73 |
| Low on upstream validation only | 134.13 | 134.31 | −6.51 to +8.76 | 133.32 | 133.09 |

[Final force errors](ranklong_force.csv) · [paired formulas](ranklong_paired.csv) ·
[best vs final](ranklong_best_force.csv) · [selection intervals](ranklong_best.csv).
These are one-pair conditional intervals, not a demonstration of equivalence.
Relative to [separately scheduled 12 epochs](ranklong_scale_force.csv),
rank eight at 100 gained 12.11 general and 7.52 low. The rare gain was
6.25, [interval](ranklong_scale.csv) −16.90 to +6.78 on the signed change.
The largest [validation](ranklong_influence.csv) term is now `mp-1212362`.
The ten-atom nitrogen structure improves (2,306 → 745), but the other
elemental atoms regress (310 → 447). All 20 numerical checks and four
large STO runs passed. At 1 fs Verlet, 40 atoms, velocity seeds 42–44,
both final and selected rank two pass 0/3; both rank-eight fits pass
1/3, **different** starts. None is qualified.

[PhononDB](ranklong_phonons.csv), same three PBEsol systems and procedure
as the earlier cross-method diagnostic. Final OMat24 head RMSE in THz:
Si 1.134 → 1.664, STO 1.044 → 1.116, SiO₂ 0.960 → 0.944. Neither recovers
the STO soft modes; each predicts spurious instabilities in SiO₂. Keep
the lower rank as a reference, not a wider model by default.

[Matched whole steps](ranklong_ada.csv), MatPES head, RTX 4000 Ada,
same mirrored protocol as the 12-epoch clocks. Means over eight windows,
including graph launches, integration, virials and neighbor maintenance.
Memory is device-wide sampled use including context, not peak allocation.

| STO atoms | Steps | Rank two ns/atom-step | Rank eight ns/atom-step | Max bytes, two | Max bytes, eight |
|---:|---:|---:|---:|---:|---:|
| 1,080 | 25,000 | 220.03 | 219.59 | 187760640 | 191954944 |
| 5,000 | 10,000 | 141.36 | 141.09 | 212926464 | 217120768 |
| 20,480 | 2,000 | 129.89 | 129.54 | 307298304 | 309395456 |

Only the 5,000-atom test is the specified 10 ps gate. All 16 windows
pass, worst peak 0.006024 meV/atom. No meaningful rank speed gain.

[Six-velocity controls](ranklong_dynamics.csv), each final model, 1 fs,
10 ps: SY4 passes 12/12 on STO-40 but **0/12** on Si₁₂O₄ (worst
0.09140). MA4 and 4MN both pass 12/12 on Si₁₂O₄ (0.01479 and 0.00977).
These use four and five fresh evaluations per step, not the clocks above.

[Thermal development probes](ranklong_thermal.csv): MatPES head,
`--mode heat --steps 10000 --every 100 --temp 300 --damp-fs 100`
with `--end-temp 300` or `5000`, seeds 42–44. All 48 completed.
At a fixed 300 K target, STO-40 and Ho₂Si₃Pd (`mp-1212362`) stay near
their starting configurations (median final MSD <0.07 Å² per model).
The ten-atom N cell instead reaches **4,076 / 3,089 K** at sampled
points, with potential drops up to 1.575 / 1.417 eV/atom and closest
N–N distances 0.965 / 1.011 Å. Si₁₂O₄ also rearranges at 300 K
(median final MSD 3.08 / 2.21 Å²). These starts have nonzero DFT forces.
Neither a physical reconstruction nor model collapse can be established
from displacement alone. The 5,000 K ramps are not melting temperatures.

#### What actually moved on the thermal probes?

[Cycles](ranklong_cycles.csv) · [same-frame release replay](ranklong_replay.csv)
· [STO-40](ranklong_order2.csv) · [STO-1080](ranklong_order6.csv)

Repeat the 48 paths above with `--trajectory NEW.xyz`; for the hot arm
append `--hold-steps 2000 --cool-steps 10000` without resetting the bath
or velocities. All completed at 1 fs. Compare steps 0, 100, 500, 1000,
5000, 10000 and, on cycles, 12000, 17000, 22000. Run
[`thermal_replay.py`](../../tools/loup_f_gate1/thermal_replay.py)
on the **same 360 snapshots** for three released OMat models. The 1,080
single points are alternative potentials, **not DFT**, and not dynamics
generated by those models. Each energy difference uses that model's own
step zero. No predicted quantity enters a training label.

| Mean ΔPE at 10 ps, 300 K target (eV/atom, 3 velocity seeds) | Native MatPES | DPA4 Mini | GRACE-3L | ILMlip OAM-M |
|---|---:|---:|---:|---:|
| N, rank two path | −1.533 | −1.020 | −1.085 | −0.998 |
| N, rank eight path | −1.375 | −1.017 | −1.093 | −1.011 |
| Si₁₂O₄, rank two path | −0.426 | −0.486 | −0.476 | −0.476 |
| Si₁₂O₄, rank eight path | −0.427 | −0.493 | −0.483 | −0.481 |

In `mp-1080711` all six isothermal endpoints contain four mutual-nearest
N–N pairs below 1.25 Å (periodic minimum image, each pair counted once).
There are five at the end of each cycle. This is a geometric count, not
a bond assignment. All releases favor the energy decrease; the **excess**
is the concern. After cooling, rank eight's mean ΔPE (−1.666) lies within
the release range (−1.706 to −1.549); rank two's (−1.854) is still below
it (−1.699 to −1.537). Test short nitrogen contacts against DFT before
drawing conclusions about stability.

On 6×6×6 STO repeat the 10 ps up/down ramps with **20 ps** at 5,000 K,
`--every 250`, seeds 42–44 and both final checkpoints. For the last 10 ps
of the hold run [`thermal_order.py`](../../tools/loup_f_md/thermal_order.py)
with `--repeat 6 --start-ps 20 --end-ps 30 --lag-ps 4`. The axial Bragg
intensity is the mean over axes of
$|N^{-1}\sum_j\exp(4\pi i n s_{ja})|^2$ for fractional positions $s$
and repeat $n$. It averages 0.352–0.357 during this window and returns
to 0.907–0.917 after cooling. Oxygen still has 8.67–11.07 Å² residual
MSD; Sr and Ti each have <0.041 Å². Time-origin averaged oxygen MSD
slopes divided by six are 0.051–0.116 Å²/ps for lags 2.25–4 ps; both
cation magnitudes are <0.001. Negative short-window slopes are retained.
The 2×2×2 control uses 10–12 ps and maximum lag 0.8 ps, **not** a
size-matched estimate. Mobile oxygen with ordered cations does not
establish bulk melting, a diffusion coefficient or NPT qualification.

#### Large standardized features: smooth compression

Rank eight, same seed-42 12-epoch draws on Ada. V18
`--invariant-compression 0.25` replaces each standardized scalar $x$
before the first dense layer by
$x/\sqrt{(1+\sqrt{1+(0.25x)^2})/2}$. This limits the influence of
large features, not the force or the measured error. [Training](compress42_curves.csv)
and [checks](compress42_selection.csv): 117.97 → 118.03 s, ten numerical
passes; small STO 0/3 → 1/3. [General / rare / low](compress42_force.csv):
239.78 / 393.60 / 176.15 → 240.57 / 395.53 / 175.55. All
[paired intervals](compress42_paired.csv) cross zero. No accuracy case
for another long run of this variant.

#### What the three seeds disagree on

[Decomposition](../../tools/loup_f_gate1/force_residuals.py) ·
[summary](rank_errors_summary.csv) · [elements](rank_errors_elements.csv)
· [prediction hashes](rank_errors_inputs.csv). For each atom compute
the unbiased sample variance of its three prediction errors, sum over
atoms and components and divide by the mean per-fit SSE. For rank eight
this ratio is **10.2% general, 11.4% rare and 17.5% low**. It includes
initialization, shuffling and numerical differences. It is not a DFT
noise estimate. The intervals in the summary resample formulas, not fits.

The cosine between mean rank-eight and rank-two residual vectors is
0.967 general / 0.960 rare. Against GRACE-3L-OMAT-large it is 0.497 /
0.491. The DFT-axis share of rank-eight SSE is 49.4% / 50.4%, with
through-origin slopes 0.994 / 0.998. Roughly half the error is transverse
to the **force**, not necessarily to the bond. No global rescaling or
seed averaging resolves that shared error. O accounts for 46.5% of
low-force SSE on 283 formulas but only 6.8% of general SSE. General
Ce RMSE is 645 vs 612 for GRACE; the corresponding N values are 455 vs
172. Avoid treating every large residual as a label problem.

#### Higher angular order costs more without a resolved RMSE gain

[Draws and gates](ang42_selection.csv) · [curves](ang42_curves.csv)
· [errors](ang42_force.csv) · [paired intervals](ang42_paired.csv)
· [STO clocks](ang42_ada.csv)

Use the V14 bp100/random screen, seed 42. Override `--lmax-z Z=4` for
Z = 1, 3–9, 11–17, 19–20, 31–35, 37–38, 49–53, 55–56 and 81–83 only.
General / rare / low changes from **243.12 / 403.80 / 183.33** to
**242.17 / 403.52 / 180.46** meV/Å. Even upstream-validation low,
145.85 → 136.92, has a paired interval crossing zero [−22.7, +0.3].
Small STO goes 0/3 → 1/3, numerical checks 10/10. Training takes 113.01 →
118.05 s. The same 5,000-atom Ada mirrored Verlet protocol costs 141.73 →
155.13 ns/atom-step; 16/16 pass. Do not expand angular support globally.

#### Radius, resolution and per-parent controls

Single-seed screens; compare each with its own board and trainer control.

- [Shorter second shell](narrow42_paired.csv), 4.2/5.2 → 4.2/4.4 Å:
  [140.810 → 132.855 ns/atom-step](narrow42_ada.csv) on Ada but general
  243.57 → 251.17 (95% change +5.2 to +9.7). Do not clip the 4.392 Å
  Cs repulsive core to allow 4.2/4.2. [Fits](narrow42_force.csv),
  [work](narrow42_curves.csv), [gates](narrow42_selection.csv).
- [Shared 4.7 Å](radius42ad_paired.csv) changes general 243.08 → 243.96,
  rare 402.30 → 404.78 and low 180.19 → 180.25, all inconclusive.
  [141.155 → 140.692 ns/atom-step](radius42ad_ada.csv) is too small
  to justify replacing 4.2/5.2. At 5.2/5.2 training takes 139.08 vs
  110.65 s; no clear gain. [Fits](radius42ad_force.csv),
  [work](radius42ad_curves.csv), [gates](radius42ad_selection.csv).
- [Warping both rank-eight radial coordinates](warp42_paired.csv)
  from `t=(r/rc)^2` to `2t/(1+t)` worsens general 240.51 → 243.83,
  and fails nominal graph and eager stress (1.3532e−7 vs limit
  1.014e−7 eV/Å³). [Fits](warp42_force.csv), [work](warp42_curves.csv),
  [gates](warp42_selection.csv). Keep the original basis.
- [Cap MatPES weight](../../tools/loup_f_gate1/parent_balance.py) at
  192 weighted sites per parent, then restore total base site mass;
  [1,140 of 84,206 parents clipped](parent192.json), identical draws.
  This changes both the reference fit and losses, not a pure gradient
  ablation. Low-force RMSE changes 180.19 → 177.28 for V14 and
  175.15 → 177.77 for V17, neither resolved. Validation nitrogen
  `mp-1080711` worsens [0.86 → 1.45](radius42ad_influence.csv) and
  [0.99 → 2.63 eV/Å](warp42_influence.csv). Capped V17 also fails
  nominal graph and eager stress (1.3265e−7 vs limit 1.1954e−7 eV/Å³).
  Do not scale the cap.

### Two-million-frame TRAIN pool

[Generation](../../tools/loup_f_gate1/prepare_growth.py) · [digests and coverage](growth.json).
From [OMat24](https://arxiv.org/abs/2410.12771) 241018 TRAIN (CC BY 4.0),
add **one** 753,664-frame block to the bp100/random pool for 2,019,167
frames. These are different AGM parents, **not** new source families:
static rattles at 300, 500 and 1,000 K. Exclude prior parents from
both original arms, 164 historical XYZ digests, validation, probes and
the independent lock. Block their non-TRAIN formulas, plus the PhononDB
development formulas and 254 non-seen locked stems. Repeated TRAIN
formulas on other parents are allowed. Each accepted row has its
uncorrected energy, forces, ASE stress, geometry and source identity
checked against the raw LMDB. No new test labels were read.

Run `prepare_growth.py CACHE_ROOT FRESH_OUT` with the million-frame census,
bp100 release and indexed phonon data present. The random and novelty-priority
arms match temperature and atom count **per slot** (10,823,207 atoms),
share 727,443 frames and introduce 249,741 vs 259,663 formulas absent from
both prior TRAIN ledgers. A peak force ≥5 eV/Å occurs in 575,274 vs
574,836 frames; this is **not** the rare-contact metric. Insert
`--train-head omat24=FRESH_OUT/{random OR novel}/omat24.xyz` immediately
after the original 720,896 OMat frames and **before** the three protected
blocks. Keep `--epoch-samples 1048576 --balance-low matpes=32768
--protect-tail omat24=229325` and batch 256: the same 471,201 ordinary
slots now draw from a larger population. Compare new arms at identical
indices, not identical structures. The old-pool control matches updates
and quotas, not RNG sequence or atom count.

#### Pool size × chemical rank × low-force replay

All rows are final EMAs after 12 epochs, 49,152 updates, 12,582,912
presentations. Pair by seed and workstation (42 Ada, 43 and 44 A4000).
Rank two and eight match draw digests, atoms and both neighbor counts
for all nine comparisons at 32,768 replay. At 65,536 low-force draws,
replace only ordinary OMat slots (471,201 → 438,433); the final 229,325
protected slots and 315,282 base MatPES draws stay intact. The effects
below are paired, not independent samples of new test data.

| S1 rank | Pool | Low draws | General | Rare | Low | Small STO pass |
|---|---|---:|---:|---:|---:|---:|
| 2 | original | 32,768 | 244.06 | 406.98 | 182.89 | 1/9 |
| 2 | random | 32,768 | 241.32 | 400.05 | 184.57 | 3/9 |
| 2 | novelty | 32,768 | 240.64 | 400.92 | 184.13 | 5/9 |
| 8 | original | 32,768 | 240.32 | 396.35 | 177.03 | 1/9 |
| 8 | random | 32,768 | 239.18 | 394.59 | 181.11 | 4/9 |
| 8 | novelty | 32,768 | 238.81 | 398.65 | 179.32 | 2/9 |
| 8 | original | 65,536 | 240.98 | 401.72 | 173.42 | 3/9 |
| 8 | random | 65,536 | 238.29 | 396.29 | 174.12 | 3/9 |
| 8 | novelty | 65,536 | 239.53 | 400.21 | 173.92 | 4/9 |

- At rank two both expansions improve general and rare RMSE; for random
  the paired 95% intervals are [−4.12, −1.11] and [−12.04, −1.82].
  At rank eight neither expansion resolves either improvement with the
  original replay. Random **hurts** low by 4.08 [+0.1, +8.3].
  Novelty priority does not beat the matched random control at either rank.
- Raising replay on the expanded rank-eight pools restores low accuracy:
  random −6.99 [−11.0, −3.2], novelty −5.40 [−9.2, −1.6]. On the original
  pool it worsens rare by 5.37 [+0.35, +10.61]. Compare random expansion
  **at fixed higher replay**: general −2.69 [−3.9, −1.4], rare −5.43
  [−10.3, −0.6], low +0.70 [−2.3, +3.6]. Use this as a screening
  contrast, **not** a reason to run 5M static rattles.
- All 27 large STO integrator gates pass (worst 0.00704 meV/atom rounded
  up), but only 133/135 numerical checks. Higher-replay novelty seed 43
  misses nominal and eager stress (1.744e−7 vs 1.540e−7 eV/Å³).
- **Tail failure outside the low panel:** on the 512-frame MatPES
  development set random/65,536 seed 44 gives **931.5 meV/Å**. Six atoms
  in KrF₂ `mp-558928` contribute 89.7% of squared error (30.22 eV/Å
  component RMSE). The same seed gives 3.85 on random/32,768 and 1.71
  on novelty/65,536. Native vs FP64 on the bad fit differs by only
  3.68e−5 eV/Å. Removing the frame yields 299.0 meV/Å **only as an
  influence diagnostic**. Neither expansion adds a single Kr+F structure;
  all five joint occurrences remain siblings of one Sb–Kr–F parent.
  Do not admit development KrF₂ siblings to fix this blind spot.

Rank two: [curves](growth14three_curves.csv), [gates](growth14three_selection.csv),
[errors](growth14three_force.csv), [contrasts](growth14three_paired.csv),
[priority](growth14three_pick.csv), [influence](growth14three_influence.csv).
Rank eight: [curves](replay3_curves.csv), [gates](replay3_selection.csv),
[errors](replay3_force.csv), [contrasts](replay3_paired.csv),
[priority](growth3_pick.csv), [32k influence](growth3_influence.csv),
[64k influence](replay3_influence.csv). Rank contrasts:
[random](growth_rankrandom.csv), [novelty](growth_ranknovel.csv).
Replay contrasts: [random](replay3_random.csv), [novelty](replay3_novel.csv),
[original](orig64_paired.csv), [fixed higher replay](orig64_expanded.csv).
Original control [curves](orig64_curves.csv), [gates](orig64_selection.csv),
[errors](orig64_force.csv), [influence](orig64_influence.csv).

### Matched 100 epochs: chemistry helps, but one nitrogen cell gets much worse

Fresh ordered and V14 EMA fits, seed 42, after bp100 purge, random
additions, same 1,265,503-frame pool. Factored C2, K5, P14, ordered 1,
12-site denominator. Keep 32,768 low MatPES replays and 229,325 protected
OMat tail slots per epoch. SOAP refresh 32, batch 256, EMA 0.98, 5% warmup,
cosine 0.003 → 0.0001, E/F/S 1/20/100. Change only `--chemical-mix 0`
to `1`. The [200 epoch records](matrix100_curves.csv) match draw hashes,
409,600 updates, 104,857,600 structures, 1,262,368,421 atoms and
16,534,786,632 / 31,749,066,272 directed S1/S2 edges per fit. Train-only
A4000 seconds 1,121.70 / 1,135.44 on different boards, not a timing A/B.

| Full development mask | Ordered 100 | Matrix 100 | Difference, 95% | Matrix 100 MAE | Matrix 61 RMSE |
|---|---:|---:|---:|---:|---:|
| General | 239.71 | 230.01 | −11.71 to −7.70 | 148.77 | 233.89 |
| Rare high force | 408.26 | 387.24 | −32.61 to −8.76 | 265.81 | 388.80 |
| Low MatPES | 176.72 | 166.41 | −18.85 to −2.89 | 90.44 | 170.38 |
| Low, upstream validation only | 141.27 | 131.95 | −14.66 to −4.35 | 67.63 | 132.16 |

[All errors and tails](matrix100_force.csv) · [paired formula intervals](matrix100_paired.csv)
· [12 vs 100](matrix100_scale.csv). The intervals condition on a single pair
of fits. Against a separately scheduled 12-epoch matrix fit, final general,
rare and low fall by 13.22, 15.86 and 15.79 meV/Å. One seed is not
replication. On the common element subset the 100-epoch matrix result is
226.29 / 377.90 / 166.89, still behind MACE-OMAT-0 Medium. No independent
lock, common-clock or A100 claim here.

**Selection risk.** The trainer validates on 512 + 512 frames, not the
development panels. Global validation force RMSE selected epochs 96 and 61.
For V14, epoch 61 → 100 improves OMat validation 236.36 → 232.51 but
regresses MatPES 311.02 → 332.24. One ten-site nitrogen structure,
`mp-1080711` (zero-based frame 20), goes from 2.67 to **4.47 eV/Å** RMSE,
10.44% → 25.74% of MatPES validation SSE. The other 511 improve
294.55 → 286.51 meV/Å. This is a real tail regression, not a reason to
remove the frame. [All 512 contributions](matrix100_influence.csv).
Retain both checkpoints, monitor worst-parent error separately and use
other source families for training, never this validation structure.

[Final E/F/S and MD](matrix100_selection.csv) and [validation-selected E/F/S
and MD](matrix100_selected.csv) give run hashes and both checkpoint hashes;
the latter uses `best_sha256`, at `valid_best_epoch`, with full-run cost.
All 20 derivative checks, including close contacts, and four large STO
starts pass. Ordered final passes 1/3 and matrix final 0/3 small STO
Verlet starts (worst 0.029005 meV/atom); both selected pass 0/3. No
promotion. [NIMS response errors](STABILITY_RESULTS.md#finite-displacement-curvature).

**Counterexample to global source upweighting.** With the same 12-epoch
bp100 random draws, seed 42, change MatPES weight 1 → 4. Low improves
182.20 → 171.96 (validation-only 148.53 → 129.29); general regresses
243.23 → 253.53 and rare 403.10 → 416.39, both intervals above zero.
Small STO Verlet improves 0/3 → 2/3 but phonons get worse. Do not scale
this recipe. Different GPUs; do not compare elapsed time.
[Errors](emphasis42_force.csv) · [intervals](emphasis42_paired.csv) ·
[work](emphasis42_curves.csv) · [checks](emphasis42_selection.csv).

### Whole-step cost and second-stage chemistry after V14

[Verlet](matrix100_ada_verlet.csv) and [SY4](matrix100_ada_sy4.csv),
5,000-atom STO, MatPES, 300 K initial, 1 fs, 0.5 Å skin, 10 ps, velocity
seed 42. Trained `scaled-42` K5 vs the **final** V14 epoch 100. Same-process
ABBA BAAB, then swapped checkpoint order with a new cache, excluding the
first 250 steps of each run from timing but not from the gate. Counts
include integration, forces, virials, thermodynamics and list maintenance.

| RTX 4000 Ada | K5 ns/atom-step | V14 ns/atom-step | V14 worst peak meV/atom | Sampled device bytes, both |
|---|---:|---:|---:|---:|
| Verlet | 140.665 | 141.968 | 0.005286 | 212,926,464 |
| SY4 | 139.878 | 141.014 | 0.000115 | 215,023,616 |

Different boards between rows. Eight repeated windows per model, not eight
independent initial conditions or a method speed comparison. Memory includes
context. Neither result is A100 evidence.

[Final](matrix100_final_nve.csv) and [validation-selected](matrix100_nve.csv)
starts instead use velocities 42–47. All four fits/selections pass SY4 on
40-atom STO (24/24) and fail SY4 on distorted Si₁₂O₄ (0/24). V14 final
worst 0.001523 and 0.136323 meV/atom respectively. On the latter cell
MA4 and 4MN both pass 24/24 at 40,001 and 50,001 force calls, vs 10,013
for SY4. The integration result does not validate the hot disordered phase.

**V16**: do independent element shifts on the four reciprocal P14 radial
filters help after fitting V14? Change only `--chemical-mix 1` → `2`,
seed 42, bp100 random continuation pool, fresh 12-epoch fits at the same
49,152 updates. General 243.02 → 242.72 [−1.8,+1.3], rare 404.61 → 402.26
[−8.5,+3.6], low 181.19 → 180.02 [−6.5,+3.5]. No ≥1% win; 0/3 small
Verlet starts each. MatPES panel stress RMSE worsens 9.874 → 13.032
meV/Å³. Don't scale. [Errors](shape42_force.csv) · [intervals](shape42_paired.csv)
· [curves](shape42_curves.csv) · [selection and checks](shape42_selection.csv).

### Chemical mixing matrix, V14

Does element identity need to change the **shape**, not just the amplitude,
of each radial channel? Keep the 12-epoch original `scaled` draw, P14,
`--ordered 1 --force-sites 12`, optimizer and loss fixed. Add
`--chemical-mix 1` (53,120 more weights, 278,517 total). The symmetric
factor pair per channel and basis is shared across species combinations.
[Filter definition](../../tools/loup_f_gate1/README.md). Each MD run folds
the matrices once; no additional neighbor pass.

[Final EMA](matrix3_selection.csv) · [all masks](matrix3_force.csv) ·
[paired formula bootstrap](matrix3_paired.csv) · [work](matrix3_curves.csv).
Seeds 42–44, identical sample hashes per pair. Pooled component errors in
meV/Å. Intervals for **differences** condition on those fits. These fits and
the MD clock used the original expanded C2 polynomial, before refactoring
the cutoff. The later factored run below is a separate control.

| Development subset | Ordered RMSE | Matrix RMSE | 95% difference | Matrix MAE |
|---|---:|---:|---:|---:|
| General | 256.51 | 242.69 | −16.59 to −11.74 | 158.01 |
| Rare contact | 427.24 | 401.23 | −31.47 to −20.32 | 277.95 |
| Low MatPES | 190.79 | 180.98 | −20.06 to −2.31 | 98.31 |
| Low, upstream validation only | 148.24 | 143.30 | −11.00 to +3.15 | 73.29 |

Pass the 1% predictive screen for general and rare. No demonstrated RMSE
gain on the low validation-only slice. **Not a deployment pass:** all
15 derivative/contact checks and all three 5k STO starts passed, but
only 1/9 small STO Verlet starts passed versus 3/9 for ordered. Peak
excursion across the nine increased to 0.02758 meV/atom.

- Time to accuracy, A4000: even before training optimization, by epoch 9
  (mean 129.71 train seconds) matrix reaches mean logged validation force
  RMSE 279.75 vs ordered 289.66 at epoch 12 (131.65 s). This is the trainer
  validation mix, **not** a panel score. Matrix epoch 12: 276.79 at 173.12 s.
- [5000-atom STO](matrix_ada_abba.csv), same mirrored protocol below,
  RTX 4000 Ada: `scaled-42` 139.37 vs `matrix-old-42` (B) 140.14 ns/atom-step,
  8/8 passes each, worst peaks 0.00687 and 0.00577, maximum sampled usage
  212,926,464 bytes for both. Do not assign the historical A100 rate to V14.
- [Removing P14](matrix_dev_paired.csv), seed 42: 242.95 / 403.09 / 182.30
  becomes 268.64 / 436.04 / 186.75. General and rare regress beyond the
  3% limit even with richer local chemistry. [Masks](matrix_dev_force.csv),
  [checks](matrix_dev_selection.csv), [work](matrix_dev_curves.csv).
- [Fresh bp100](matrix_clean_paired.csv), random additions, seed 42.
  Same factored C2 build for both fits, identical draws. Ordered
  254.87 / 426.68 / 189.81 → matrix 243.23 / 403.10 / 182.20.
  Train-only 131.94 → 142.61 s. Low validation only 146.21 → 148.53
  (difference interval −12.2 to +24.0). [Scores](matrix_clean_force.csv),
  [ordered checks](matrix_clean_selection.csv) and [work](matrix_clean_curves.csv);
  the matrix fit is `clean-matrix-random` in the previous bullet's checks
  and work. These are development results **after purging**, not results
  on the 28 reserved prototypes.
- [V14, independent starts](matrix3_nve.csv): same three original EMA
  checkpoints, factored evaluator, 10 ps, 1 fs, 300 K initial, no thermostat,
  velocity seeds 42–44. SY4 passes 54/54 outside Si12O4 including every
  40-atom STO start (worst STO 0.00206). On Si12O4, **0/9** SY4 vs
  **9/9** 4MN, peaks up to 0.10299 vs 0.00625. Different force budgets.
  These tests measure integration accuracy, not the physical correctness
  of the rapid heating on the distorted starts.

### Periodic-to-molecular adaptation

Can periodic DFT pretraining help on molecules without a molecular teacher?
[Locked source and exclusions](molecular_transfer_lock.json) ·
[preparation](../../tools/loup_f_gate1/prepare_molecular_transfer.py).
[OpenFF SPICE2/OMol25](https://huggingface.co/datasets/openforcefield/descent-format-spice/tree/df0c8e3448e0bb9245e92cc0493d8be03417194d)
(CC BY 4.0), [OMol25](https://arxiv.org/abs/2505.08762) ωB97M-V/def2-TZVPD
recalculations, neutral singlet CHNOFS only. Nested training prefixes
from 405 formulas, DEV 1,024 conformers / 64 disjoint reduced formulas.
Not the official OMol test. The additional 64-formula TEST remains sealed.

Use `--train-head mol=trainN.xyz --valid-head mol=dev.xyz --epochs 48
--batch 32 --eval-every 4 --skip-train-eval --wE 1 --wF 20 --wS 0
--ema .98 --soap-refresh 32 --lr-final .00005` and the corresponding
architecture. Fit E0 per prefix. Compare fresh `--pair-noise 0.1`
against `--init-trunk PARENT --init-head mol=matpes` with all weights
unfrozen. Parent normalization transfers too; not a weights-only contrast.
K5 uses `control-best` epoch 98. Ordered and matrix use the corresponding
12-epoch site-weighted seed 42. Fine-tune seeds 42–44. Final EMA, no
best-epoch shopping. Intervals resample formulas, not conformers.

| Architecture | Prefix | Initial LR | Scratch RMSE | Transfer RMSE | Paired 95% difference | Transfer train s |
|---|---:|---:|---:|---:|---:|---:|
| K5 | 1,024 | .003 | 308.82 | 263.64 | −53.96 to −36.27 | 1.80 |
| Ordered | 1,024 | .003 | 311.48 | 264.37 | −55.70 to −38.96 | 2.12 |
| K5 | 4,096 | .003 | 239.82 | 223.89 | −25.03 to −7.71 | 7.04 |
| Ordered | 4,096 | .003 | 238.86 | 217.83 | −28.80 to −14.56 | 8.49 |
| K5 | 16,384 | .001 | 220.25 | 214.76 | −12.95 to +1.49 | 33.65 |
| Ordered | 16,384 | .001 | 218.97 | 206.92 | −20.41 to −5.22 | 40.95 |

[Paired](molecular_transfer_paired.csv), [forces](molecular_transfer_force.csv),
[fits](molecular_transfer_selection.csv), [curves](molecular_transfer_curves.csv).
Suffix `3` denotes .003 on Ada, others .001 on A4000. Average seconds exclude
pretraining and validation. Changing LR alone is a strong control: at 4,096
the .003 K5 scratch fit even beats the .001 transfer point estimate. At
equal .003, transfer still helps both architectures. Do not compare times
across devices.

[Factored C2 replay](mol14_paired.csv), same .003 Ada protocol, ordered
and matrix in one build. `new` = fresh matrix. Matrix scratch → transfer
306.24 → 259.14 at 1,024 and 233.45 → 215.34 at 4,096. Transfer costs
2.33 and 8.82 train seconds. Versus *transferred ordered* the intervals
are −13.02 to +1.68 and −9.15 to +4.40: no clear advantage yet.
[Forces](mol14_force.csv) · [fits](mol14_selection.csv) · [curves](mol14_curves.csv).

**E100 transfer, V24 vs V30 rank eight.** Same OMol25/SPICE2 DEV,
48 epochs, LR .003, one Ada, 24 fits. Use S1-D, mix 4, ordered 1,
switched P14, default frame weighting, rank 0 or 8. Pretraining and
fine-tuning seeds are paired (42–44); copy `mol=matpes` on transfer,
refit E0, update all weights. No teacher. No molecular TEST evaluation.

| Conformers | V24 fresh → transferred | V30 fresh → transferred | Transferred Δ, 95% | V30 train s |
|---|---:|---:|---:|---:|
| 1,024 | 281.09 → 244.79 | 281.24 → 239.83 | −9.21 to −1.28 | 2.52 |
| 4,096 | 222.18 → 204.78 | 214.55 → 203.85 | −4.18 to +2.36 | 10.19 |

[Paired by formula](mol89_paired.csv), [per fit](mol89_force.csv),
[checkpoint lineage](mol89_selection.csv), [work](mol89_curves.csv).
Both architectures benefit from periodic initialization at both
prefixes. The advantage of the transferred site model over transferred
V24 resolves only at 1,024. Not a zero-shot molecular result or a
timing inclusive of periodic pretraining.

### Matched released checkpoints

[External calculator runner](../../tools/loup_f_gate1/benchmark_external.py)
and [release pins](../../tools/loup_f_gate1/benchmark_external_models.py).
CPU single points on the same frozen 3,584 frames. The **common** masks
intersect the earlier native MACE vocabulary (2,910 eligible frames);
**full** masks use the whole development panel. External pretraining may
overlap these sources, in particular the 202 MatPES frames from upstream
TRAIN. `validation_low` in the CSVs excludes these. No dispersion correction,
zero-point refit or cross-head relabeling.

| Model | Common general | Common rare | Common low | Full general | Full rare | Full low |
|---|---:|---:|---:|---:|---:|---:|
| K5 222k, epoch 98 | 236.46 | 408.68 | 196.00 | 239.91 | 416.22 | 197.55 |
| MACE-OMAT-0 small | 171.59 | 270.46 | 159.82 | — | — | — |
| MACE-OMAT-0 medium | 160.03 | 253.83 | 146.94 | — | — | — |
| MACE-MatPES PBE | 425.95 | 924.71 | 60.67 | — | — | — |
| ILMlip OAM-XS | 225.94 | 374.31 | 195.18 | 230.30 | 382.59 | 193.80 |
| ILMlip OAM-S | 209.89 | 344.81 | 167.15 | 211.92 | 351.64 | 166.05 |
| ILMlip OAM-M | 204.08 | 328.37 | 155.37 | 205.96 | 338.30 | 155.24 |
| DPA4C Nano | 255.48 | 459.21 | 268.06 | 258.99 | 463.32 | 265.30 |
| DPA4C Mini | 217.95 | 365.51 | 214.66 | 220.56 | 368.15 | 212.23 |
| DPA4C Neo | 212.33 | 345.21 | 216.06 | 214.26 | 349.23 | 213.33 |
| DPA4C Air | 202.57 | 331.85 | 196.72 | 204.74 | 339.83 | 194.91 |
| DPA4C Plus | 191.93 | 313.60 | 182.79 | 194.61 | 317.88 | 180.83 |
| DPA4 Nano | 186.95 | 304.88 | 151.71 | 189.86 | 316.09 | 150.66 |
| DPA4 Mini | 144.17 | 230.82 | 125.62 | 148.05 | 248.20 | 124.96 |
| GRACE-1L-OMAT | 190.06 | 302.25 | 195.85 | 192.22 | 315.69 | 195.13 |
| GRACE-1L-OMAT-medium-base | 181.99 | 293.92 | 200.98 | 184.23 | 300.34 | 199.43 |
| GRACE-1L-OMAT-large-base | 175.29 | 273.40 | 176.29 | 178.17 | 286.27 | 176.93 |
| GRACE-2L-OMAT | 156.06 | 248.18 | 140.60 | 158.39 | 261.46 | 139.79 |
| GRACE-2L-OMAT-medium-base | 144.63 | 231.28 | 139.87 | 148.19 | 247.94 | 138.74 |
| GRACE-2L-OMAT-large-base | 140.79 | 221.98 | 133.77 | 143.81 | 239.75 | 132.59 |
| GRACE-3L-OMAT-large | 115.20 | 170.57 | 116.24 | 120.39 | 196.17 | 116.02 |

- GRACE OMat: [force](grace_force.csv), [E/F/S](grace_efs.csv),
  [checkpoint IDs and data hashes](grace_provenance.json). These are
  separately trained releases; the gap by depth isn't a depth ablation.
- [ILMlip](https://jhaens.github.io/ilmlip/models.html): [force](oam_force.csv),
  [energy, forces, stress](oam_efs.csv), [provenance](oam_provenance.json).
- [DPA4C](https://huggingface.co/OutisLi/DPA4C-Paper) and
  [noncompact DPA4](https://huggingface.co/deepmodelingcommunity/DPA4-OMat24):
  [force](dp_force.csv), [E/F/S](dp_efs.csv), [provenance](dp_provenance.json).
  Neo, Air and Plus: [force](dp_extended_force.csv), [E/F/S](dp_extended_efs.csv),
  [provenance](dp_extended_provenance.json).
  Mini is **not** interchangeable between these model families.
- [Original native scores](million_force.csv) and [paired differences](external_paired.csv).
  K5 is the validation-selected `control-best`; `resume` here is one
  targeted continuation (seed 42), not the three-seed pooled estimate.
  The paired 95% interval for DPA4 Mini minus K5 full contact RMSE is
  −194 to −147 meV/Å. The [DPA4 paper](https://arxiv.org/abs/2606.02419)
  motivates testing adaptive edge aggregation, not attributing this entire
  gap to any one component. Training exposures and sources are not matched.
- No DeepTensorMoment number: the [checkpoint deposit](https://zenodo.org/records/24503861)
  referenced by [DataCite](https://doi.org/10.5281/zenodo.24503860) was
  withdrawn. No inference speed ranking follows from CPU single points.

### Stress concentration in corrected OMat24 validation

The [raw audit](dft_stress_audit.json) checks 3,072 comparison and 512
monitor frames against the [OMat24](https://huggingface.co/datasets/facebook/OMAT24)
LMDBs. Labels, atomic numbers and cells agree; the maximum wrapped
coordinate difference is 1.43e−14 Å. Eight structures with a reference
stress component above 1 eV/Å³ in magnitude account for 85.0–85.3% of
stress SSE across seven external fits. All eight contain Ce, Eu or Gd.
The 132 frames with any of these elements account for over 99% of stress
SSE but not of force SSE. This grouping is post hoc. The ASE records do
not establish electronic convergence. Keep every frame in the scores.
[Reproduce](../../tools/loup_f_gate1/benchmark_dft_audit.py) with
`CACHE oam-full dp-full --tables docs/loup_f`.

[TRAIN-only source audit](rare_earth_train.json) with [matched controls](../../tools/loup_f_gate1/rare_earth_audit.py):
Ce/Eu/Gd rows account for 1,777 of 1,786 baseline OMat24 TRAIN examples
exceeding 1 eV/Å³ in any component. In 3,323 pairs matched before using
stress, 349 targeted vs 2 control examples exceed 0.5. Even with similar
minimum distance and volume, 31/334 vs 0/334 exceed that threshold.
Matched MatPES has no such outliers. [FAIR's PBE54 inputs](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-data/fairchem-data-omat/src/fairchem/data/omat/vasp/PBE54Base.yaml)
use different PAW choices for these elements than for most other lanthanides.
Neither unequal PAW choices nor initial magnetic moments certify SCF failure.

### Ordered chemistry and force weighting

Use the same 12-epoch protocol and masks as below. The [three-seed
factorial](ordered3_paired.csv) pools squared errors, not predictions.
`strat-o` trains `--ordered 1` on the 65,536 extra stratified frames
plus the retained inputs. [Per-fit scores](ordered3_force.csv),
[additional work curves](ordered3_curves.csv) and [checks](ordered3_selection.csv)
complete the seed-42 records. The training draw hashes match within
each data arm. Full force RMSE (meV/Å):

| Training input | Sender | General | Rare | Low | Low, upstream validation only |
|---|---|---:|---:|---:|---:|
| Original | K5 | 259.10 | 434.64 | 207.47 | 163.01 |
| Original | Ordered | 256.15 | 429.74 | 204.21 | 160.04 |
| Stratified | K5 | 261.05 | 435.65 | 202.21 | 160.07 |
| Stratified | Ordered | 256.44 | 428.25 | 200.09 | 158.24 |

Only general clears the 1% gate with a paired interval below zero for
ordered versus K5 on the original input. The ordered + stratified
rare difference versus original K5 is −6.39 [−13.2, +0.5]. Not a
demonstrated tail win. Use the ordered model as a screening control,
not a new production checkpoint.

[Force loss pilot](site42_paired.csv) on original inputs, seed 42, ordered
filters: `--force-sites 12` changes only the frame force divisor from 3N
to 36. Low RMSE fell from 201.37 to 184.09 [difference −23.2, −11.6];
upstream-validation-only low fell from 156.57 to 145.79. General and rare
increased by 1.63 and 1.11. The separate `--force-huber 0.5` arm reached
256.67 / 430.40 / 200.10, no convincing gain. [Scores](site42_force.csv),
[work](site42_curves.csv), [reload and NVE](site42_selection.csv).
Neither loss passed all three 40-atom Verlet starts.

[Three-seed site replay](sites3_paired.csv) supports retaining `--force-sites 12`
for the next screens. Ordered → ordered with site weighting, identical draw hashes:

| Force subset | RMSE before | RMSE after | 95% paired difference | MAE after |
|---|---:|---:|---:|---:|
| General | 256.15 | 256.51 | −0.50 to +1.19 | 168.33 |
| Rare contact | 429.74 | 427.24 | −7.10 to +1.85 | 299.32 |
| Low MatPES | 204.21 | 190.79 | −18.79 to −6.44 | 104.57 |

Low upstream-validation-only RMSE also fell from 160.04 to 148.24.
[All fits](sites3_force.csv), additional seeds [work](sites3_curves.csv)
and [physics](sites3_selection.csv). All three site-weighted fits pass
the 5k test; only three of nine 40-atom starts pass Verlet.
[Named DFT senders](source42_paired.csv) instead of a shared sender, with
site weighting held fixed, seed 42: 256.17 / 433.16 / 180.04. General
is flat and all three intervals include zero. [Scores](source42_force.csv),
[work](source42_curves.csv), [checks](source42_selection.csv).

### Conditional radial, pressure and attention screens

Test whether element interactions should specialize by functional, whether
unusual hydrostatic residuals divert training away from ordinary forces, and
whether selective aggregation improves on a simple independent radial bank.
Compare final EMA after the same 49,152 updates, 12,582,912 presentations,
ordered chemistry and site weighting. Require a ≥1% general or rare gain
with a paired interval below zero, no deterioration on the other masks
or conservation, and no loss of throughput advantage before scaling.

| Fit | Seeds | General | Rare | Low | Low, validation only | Small STO passes |
|---|---:|---:|---:|---:|---:|---:|
| Shared senders | 42–44 | 256.51 | 427.24 | 190.79 | 148.24 | 3/9 |
| Named DFT senders | 42–44 | 256.69 | 430.72 | 187.18 | 146.15 | 4/9 |
| Shared senders | 42 | 256.21 | 426.51 | 184.09 | 145.79 | 1/3 |
| Hydrostatic pseudo-Huber, D=0.05 | 42 | 255.91 | 428.49 | 187.50 | 146.26 | 0/3 |
| No stress loss | 42 | 255.66 | 424.64 | 191.27 | 149.85 | 1/3 |
| Four axial channels, mode 7 | 42 | 256.01 | 428.12 | 189.56 | 148.51 | 2/3 |
| With shell attention, mode 8 | 42 | 254.58 | 428.73 | 185.35 | 148.33 | 1/3 |

- [Source conditioning](source3_paired.csv) changes low RMSE by −3.61
  (paired interval −9.9 to +1.1) and rare by +3.48 (−1.6 to +9.9).
  Keep shared senders. [Metrics](source3_force.csv), [work](source3_curves.csv),
  [checks](source3_selection.csv).
- [Pressure](stress42_paired.csv): neither intervention clearly improves
  general or rare. Removing all stress supervision raises low-force error
  by 7.18 (+2.7 to +12.6); robustifying only the trace raises it by 3.41
  (+0.6 to +6.4). Keep quadratic stress; do not remove rare earths.
  [Metrics](stress42_force.csv), [work](stress42_curves.csv), [checks](stress42_selection.csv).
- [Attention](bank42_paired.csv) vs shared: −1.63 general (−3.8 to +0.4).
  Even the point estimate is below the gate. [Ada mirrored clocks](attention_ada_abba.csv)
  at 5,000 atoms: K5 139.01, mode 8 181.43 ns/atom-step, same protocol
  below. Not a speed estimate for mode 7. [Metrics](bank42_force.csv),
  [work](bank42_curves.csv), [checks](bank42_selection.csv).

### Fresh fits after excluding reserved prototypes

Discard the inherited weights and exclude the 12,449 additional MatPES
frames before fitting the two 1,265,503-frame pools. Hold low-force replay,
tail protection, 49,152 updates and the random number stream fixed, seed 42.
The scores are still on development data, not the reserved structures.

| Fit | General | Rare | Low | Low, upstream validation only | A4000 train s | Small STO passes / 3 |
|---|---:|---:|---:|---:|---:|---:|
| K5, random append | 260.84 | 434.23 | 202.08 | 164.78 | 126.86 | 1 |
| K5, stratified | 262.24 | 439.07 | 202.78 | 166.17 | 127.77 | 0 |
| Ordered, site weighting, random | 256.22 | 428.38 | 190.03 | 147.85 | 133.48 | 0 |
| Ordered, site weighting, stratified | 255.90 | 428.64 | 190.35 | 146.01 | 133.76 | 1 |

[Paired comparisons](fresh42_paired.csv) against random K5: with the same
random append the combined model/loss change reduces general RMSE by 4.62
(formula-bootstrap 95% interval 2.11–7.41), but the rare interval includes
zero. This is not a benefit from stratification. The stratified ordered fit
also **fails** the 0.8 Å stress check (4.6794e−7 vs limit 4.2025e−7 eV/Å³);
all four pass 5,000-atom STO. No promotion. [Metrics](fresh42_force.csv),
[curves](fresh42_curves.csv), [checkpoints and gates](fresh42_selection.csv).

### Whole-step cost and integration controls

[Released models](release_ada_sto.json), RTX 4000 Ada, same input STO,
velocity seed, skin, Verlet timestep and 10 ps duration as below. All pass
the peak gate. Single whole-run wall clocks after initialization, not
mirrored trials. Each host-stress step requests energy, forces and stress.
MACE native uses LoupMD's pipelined GPU integrator without per-step virial.
ILMlip uses JAX FP32 and a device list. The reference loops and Loup-F
differ in graph capture, observables (including minimum separation) and
timing windows. Do not divide these by Loup-F numbers as kernel speedups.

| Model | Native ns/atom-step | Host-stress ns/atom-step | Host-stress peak meV/atom |
|---|---:|---:|---:|
| MACE-OMAT-0 Small | 963.89 | 1004.70 | 0.01163 |
| MACE-OMAT-0 Medium | 1773.92 | 1870.67 | 0.01282 |
| ILMlip OAM-XS | — | 1389.63 | 0.01358 |
| ILMlip OAM-S | — | 1521.76 | 0.01172 |
| ILMlip OAM-M | — | 1780.77 | 0.01227 |
| DPA4C Mini | — | 423.17 | 0.01337 |
| DPA4C Air | — | 569.06 | 0.01222 |
| DPA4C Plus | — | 881.70 | 0.01325 |
| GRACE-1L-OMAT | — | 2320.68 | 0.01058 |
| GRACE-2L-OMAT | — | 5733.94 | 0.01265 |
| GRACE-3L-OMAT-large | — | 52006.96 | 0.01164 |

[DPA4C clocks](dpa4c_ada_sto.json): [official OMat24 weights](https://huggingface.co/OutisLi/DPA4C-Paper),
DeePMD-kit 3.2.1, canonical compressed export with AOTInductor, no
communication nodes; Vesin neighbor graph, 0.5 Å skin. Same geometry
**and velocity hashes** as the other 5,000-atom releases. Exclude
compilation and initialization; include every host-stress step. The
second-half clocks are 421.73, 568.97 and 882.44 ns/atom-step. One
trajectory per model on the same RTX 4000 Ada (130 W, driver 595.99.02);
not A100 and not a comparison of production inference kernels.

Reproduce with [`build_dpa4c_reference.sh`](../../tools/loup_f_md/build_dpa4c_reference.sh)
then `benchmark_reference.sh DPA4C-Mini-OMat24 --dp-export compact
--atoms 5000 --steps 10000 --every 250 --mode host-stress`, substituting
Air and Plus. The stock wheel lacked the canonical CUDA operator.
Compile the **upstream** operator shards for sm89 from the pinned sdist,
not a new model. The checked environment used Python 3.12.12, ASE 3.29.0,
e3nn 0.5.9, Vesin and vesin-torch 0.6.2, Torch 2.11.0+cu130 and Triton
3.6.0 **for the external release only**. The graph-only export is a
separate diagnostic. [Parity](dpa4c_compact_parity.csv) against CPU
predictions on STO-40, initial and atom 0 displaced by 0.01 and 0.03 Å
in x, nine comparisons: worst absolute energy per atom 1.72e−6 eV,
force component RMSE 2.48e−6 eV/Å, maximum stress error 2.72e−7
eV/Å³. These are implementation checks, not errors against DFT.

[Small-cell control](dpa4c_ada_sto40.json): repeat canonical DPA4C
with `--atoms 40`, identical velocity and geometry hashes across the
three releases, 10,000 steps at 1 fs, 300 K initial. Mini, Air and Plus
all fail the unchanged 0.02 meV/atom peak gate (0.03295, 0.03223,
0.03359). This does not qualify a Loup-F checkpoint or change the limit.

[GRACE clocks](grace_ada_sto.json) use the released
[GRACE](https://arxiv.org/abs/2508.17936) academic checkpoints and the
CUDA runtime, not the training backend. Stage `tools/loup_f_md` beside
the matching `tools/loup_f_gate1` utilities. Use `benchmark_reference.sh`
with the model name first and `--atoms 5000 --steps 10000 --mode host-stress`.
`grace-runtime-cuda12 0.1.4`, `nvidia-cublas-cu12 12.9.1.4`, Python 3.12,
strict GPU dispatch (sm80 kernels on RTX 4000 Ada), no CPU fallback.
These numbers apply to this runtime and host loop, **not** to optimized
LAMMPS deployments. All three are single runs; no speed ranking from
unmatched loops.

[RTX 4000 Ada](ordered_ada_abba.csv) and [RTX A4000](ordered_ampere_abba.csv):
5,000-atom STO, MatPES, 300 K initial, velocity seed 42, 0.5 Å skin,
1 fs Verlet, 10,000 steps. `--compare-ckpt` with `--every 250` excludes
only the first 250 steps from timing, not the physical gate. Each process
runs ABBA BAAB, then repeat with swapped checkpoint arguments in a new
cache. `model=B` denotes ordered, not necessarily execution arm B. The
two checkpoints are `scaled-42` and `ordered-old-42`, both at 12 epochs,
not the long-run or historical A100 model.

| GPU | K5 mean ns/atom-step | Ordered mean | Worst peak meV/atom | Max sampled device use, bytes |
|---|---:|---:|---:|---:|
| RTX 4000 Ada | 139.19 | 140.26 | 0.006862 | 212,926,464 |
| RTX A4000 | 192.36 | 194.05 | 0.006866 | 212,795,392 |

All 32 windows include rebuilds, integration, per-step virial and
thermodynamics. Each timed 9,750 graph launches and lasted at least 6.77 s.
Device use includes context, sampled at synchronized report boundaries;
not a peak allocation estimate. The first reporting script mistakenly
tested a 1e−5 **cell** eV bound on repeated starts. Reprocessing the
same trajectories in eV/atom gives maximum deviations below 1e−8, with
identical initial KE. No change to the integrator or peak gate.

[SY6 on 60 trained starts](sy6_60.csv): 15/15 40-atom STO starts pass
and 30/30 on five additional systems pass. **0/15 Si12O4** starts pass.
The worst peaks for control and tensor are 0.102 and 0.160 meV/atom,
worse than SY4's 0.083 and 0.112. Five 4MN starts then one fresh force
per step (10,021 forces total), physical endpoint KE+PE, original 1 fs
and 0.02 meV/atom. Reject as a general replacement; this is not Verlet.

[Four-force integrators](four_stage.csv): same six trained models,
40-atom STO and Si12O4, 300 K initial, seeds 42–44, 10,000 full 1 fs steps,
**40,001** full force calls including initialization. MA4 passes 18/18
per cell, worst peaks 0.001053 and 0.018115 meV/atom respectively. VEFRL
passes 18/18 and 13/18 (0.002365 and 0.031809). Same initial states;
no rescaling or shadow-energy correction. MA4 is non-palindromic: inverse
order is required to reverse it. These are separate experiments, not
evidence for the one-force Verlet rates or long-time stability.

[Unseen velocity starts](ma4_unseen.csv) overturn the apparent clean MA4
sweep. Four fits × seven cells × seeds 45–47: 83/84 pass. Ordered sites,
Si12O4 seed 47 reaches **0.02858**. [4MN](stiff5.csv) passes all 24 starts
on this cell (same four fits × 42–47, worst 0.00830); 50,001 calls.

[Cutoff arithmetic](c2_precision.csv): same nine trained checkpoints, same
Ada, compare expanded vs factored C2 on nominal STO, contacts 0.7–1.0 Å
and two real close frames. Median FP32 vs FP64 force RMSE improves
3.54e−6 → 1.63e−6 eV/Å, median maximum stress error 1.59e−7 → 6.92e−8
eV/Å³. Full checks 63/63 → **62/63**: clean random ordered at 0.9 Å misses
stress (1.21e−7 vs 1.00e−7). Keep the original precision limits. The
factored value and slope decay to the boundary instead of losing the
root to cancellation. [Dynamics](c2_nve.csv), three checkpoints × six
velocities per method: 40-atom STO Verlet passes 2 → 1, Si12O4 MA4
17 → 16. The cancellation fix is not an integration fix.

### Local compression versus a second interaction

[Per-fit scores](refine3_force.csv), [paired uncertainty](refine3_paired.csv),
[seed 42 factorial scores](directional42_force.csv) and [intervals](directional42_paired.csv).
Use [paired_screen.py](../../tools/loup_f_gate1/paired_screen.py) with CSVs
from `loup_f_forces`. Check all identities, reference components and masks.
Average squared errors across training seeds **before** the square root;
never average predictions. Resample whole reduced formulas 2,000 times
with matching draws across arms. Intervals are conditional on these fits,
not estimates of training-seed variance. Final EMA after 12 × 4,096 updates,
same learning rates, blocked SOAP and sample-index hashes as `scaled`.

- K5 → `--refine 1` before scalar compression, seeds 42–44:
  **259.10 / 434.64 / 207.47 → 257.20 / 431.80 / 207.39** (full).
  The general difference is reproducible in this panel (95% interval
  −3.5 to −0.4), but neither general nor rare meets the 1% improvement
  screen. Rare interval −11.8 to +4.4. No long run for this refinement.
- Removing P14 (`--p-dim 0 --sw-mode 0`) at seed 42 changes
  262.17 / 440.85 / 209.49 to **287.15 / 482.01 / 227.24**.
  Refining the local tensors gives 287.60 / 472.37 / 222.17. Neither
  meets the allowed 3% penalty. This rejects these local models, not
  strict locality in general.
- Replacing the tensor change with `--ordered 1` on P14 at seed 42:
  **254.58 / 425.40 / 201.37**. With the stratified trajectory addition
  below: **255.46 / 423.04 / 197.73**. Directional chemistry warrants
  replication. The extra data alone give 263.30 / 439.55 / 201.49
  versus 262.08 / 436.43 / 201.94 random. More rare endpoints did not
  establish a rare-accuracy gain. Do not select using the independent lock.

### Three-seed data × backbone comparison

[Matched errors](cross3_force.csv) · [pooled paired differences](cross3_paired.csv)
· [additional curves](cross3_curves.csv) · [checkpoint and gate results](cross3_selection.csv).
Final EMA, seeds 42–44, identical budget. General / rare / low, full panel:

| Model | Training distribution | General | Rare | Low | Low on upstream validation only |
|---|---|---:|---:|---:|---:|
| K5 | scaled | 259.10 | 434.64 | 207.47 | 163.01 |
| Refined | scaled | 257.20 | 431.80 | 207.39 | 161.16 |
| K5 | stratified additions | 261.05 | 435.65 | 202.21 | 160.07 |
| Refined | stratified additions | 259.33 | 433.94 | 204.12 | 168.05 |

At fixed exposure the addition trades away general accuracy on K5
(+1.95, 95% interval +0.9 to +3.1) without demonstrating a rare gain.
The upstream-only low-force slice even reverses the direction of the
apparent improvement for the refined model. Neither change justifies
longer pretraining by itself.

### Fixed-step conservation audit

The original 40-atom distorted STO start, MatPES head, 300 K initial,
velocities 42–44, 10,000 × 1 fs, no thermostat. Use **peak absolute
physical PE + KE excursion over every step** (limit 0.020 meV/atom).
For `resume-42` the same failure survives three independent checks:

| Velocity seed | Native FP32 PES | Nonlinear FP64 PES | Local quadratic FP64 PES |
|---|---:|---:|---:|
| 42 | 0.02426 | 0.02652 | 0.02575 |
| 43 | 0.02965 | 0.02940 | 0.02308 |
| 44 | 0.02313 | 0.02387 | 0.02207 |

1. [Two-width FP64 force stencils](harmonic_40.csv) at 0.0001 and
   0.0002 Å, fixed image identities. Keep the force at the distorted start
   as the affine term. This is a local Hessian, **not** a phonon calculation
   at equilibrium. The targeted checkpoint has no negative modes and the
   highest frequency is 24.68 THz. Verlet exceeds the gate even for this
   quadratic, while the analytic solution conserves energy. Do not interpret
   indefinite quadratic models as finite excursions; the table omits those.
2. [Full FP64 replay](nonlinear_40.csv) checks a fixed superset of periodic
   images with per-step active filtering against fresh enumeration at the
   **same coordinates**. Over four checkpoints and 12 starts: 508 rebuild
   comparisons, max differences 4.27e−15 eV/atom, 7.21e−15 eV/Å and
   2.50e−16 eV/Å³. The maximum displacement 0.778 Å is below the 2 Å
   superset guard. Verlet's kick-work identity residual is below 8e−14
   meV/atom per step; this is a diagnostic, not a correction. Only 2/12
   passed the energy peak. The executable's exit code checks the diagnostics,
   **not** production eligibility.
3. [Independent FP64 ILMlip](external_oscillator.csv), OAM-XS/S/M using
   the same frozen positions and velocities: 0/9 nonlinear Verlet peaks
   passed. Do not interpret the saddle-point quadratic extensions or a
   projection onto positive modes as qualification.

This establishes a finite-step contribution large enough to fail at 1 fs.
It does not establish that the nonlinear curvature is accurate. Neither
roundoff nor image maintenance alone explains the misses. Keep the gate
and the physical frequencies; do not train against the peak as a label.

Build `harmonic` and `oracle-verlet` from `tools/loup_f_md`, then run under
the guard, with `bin` pointing at the built architecture directory:

```bash
python3 harmonic.py --native "$bin/harmonic" --ckpt "$ckpt" --head matpes \
  --xyz "$sto40" --seeds 42 43 44 --all-modes --save-start start.npz
"$bin/oracle_verlet" "$ckpt" matpes "$sto40" 0 42 43 44 --trace trace.csv > replay.jsonl
# CPU only, in the ILMlip reference environment:
python3 harmonic_external.py --start start.npz --xyz "$sto40" --models "$weights" --workers 12
```

## Independent trajectory and structural-family reservation

[Selection](../../tools/loup_f_gate1/lock_diverse.py) · [metadata lock](holdout_lock.json)
· [identities](holdout_records.csv) · [label digests](holdout_release.json).
The lock SHA256 `4d7bf040ff188fcbd15e5ab597a5bcece2a0d9fbd92dfa05091fafbe66ea8b84`
precedes label decoding. It checks 166 historical XYZ digests and TRAIN
ledgers including both 65k additions. Use `lock` then `release --expect`
with the recorded digest. No filtering by prediction error or DFT labels.
**Not for early stopping, feature selection or hyperparameter tuning.**
These are [upstream OMat24](https://huggingface.co/datasets/facebook/OMAT24)
TRAIN records; independence here is for Loup, not a guarantee about external fits.

Never pool tiers. Fresh 241018 shards give 1,846 new-chemistry examples on
735 known TRAIN stems and 71 examples on 71 stems absent from annotated
history. All have unseen parent and reduced formula. Those 71 are
**conditional**: missing MP and other historical annotations could contain
the same stem. After excluding all such anonymous stoichiometries there
are **zero** fresh, certified novel stems. The 183 different certified stems
from the 251210 data screen are a separate secondary diagnostic, **not**
untouched. In all tiers a stem means the exact upstream parent label before
the colon, not an inference from the distorted snapshot.

[Optional TRAIN purge](../../tools/loup_f_gate1/purge_diverse.py) ·
[manifest](holdout_purge.json). To measure exact upstream-stem extrapolation
on **fresh** fits only, `bp100` removes 12,449 MatPES frames including full
parent closure, retaining 1,265,503 training frames and all 83 species.
No annotated OMat24 TRAIN parent matches the selected stems; every unannotated
TRAIN parent with matching anonymous stoichiometry is excluded. This certifies
28 of the 71 conditional frames against that training set, not against historical
experiments. Use the same `certified.csv` for the random and stratified arms.
No initialization or transfer from unpurged fits. The tighter `bp10` removes
1,074 frames but certifies only three. No metric has been used to choose these
subsets.

## Matched trajectory and relaxation additions

[Recipe](../../tools/loup_f_gate1/prepare_diverse.py) · [audit](diverse_data_audit.json)
· [OMat24](https://huggingface.co/datasets/facebook/OMAT24) (CC BY 4.0).
The old TRAIN pool is the full 1,212,416-frame `scaled` pool below. Each new
arm **appends** 65,536 different parents and reduced formulas from the
251210 TRAIN subsplit for 1,277,952 frames. Use one addition, never both.
The additions share 43,589 frames with each other. Each slot has identical
source and site count across arms: 54,694 AIMD (NPT/NVT, 1000/3000 K)
and 10,842 rattled relaxation structures, 1,108,332 atoms. The sampler
excludes prior TRAIN and protected evaluation parents and formulas. It does
not enforce novelty of every prototype or represent the unrestricted corpus:
it keeps 2–64 sites, the original 83 species and the documented label
and geometry filters. Labels were checked against raw records, not teachers.

Of 652,121 upstream rows, 159,629 independent candidates remained. Random
selection gives 1,466 rare high-force endpoints covering 270 pair types.
Stratification gives 3,491 covering 407, **not** a measured accuracy gain.
The contact criterion is unchanged. For reproduction use `--count 65536`,
append `--train-head omat24=$out/{random OR stratified}/omat24.xyz` after
the previous last OMat24 block, and change `--protect-tail omat24=163789`
to `--protect-tail omat24=229325`. Keep `--balance-low matpes=32768`.
At 1,048,576 presentations per epoch the extra 65,536 slots reduce the
unprotected OMat24 draw from 524,288 to 458,752, **not** the MatPES draw.
A matched presentation budget does not imply matched edge counts.


**[Independent radial channels and coordination](#independent-radial-channels-and-coordination):** the 251k model improves general OMat24 over the same-data 222k control. Low-force MatPES improves over the previous sampler, but rare-force errors and 1 fs small-cell Verlet still block promotion. Keep the 222k speed reference.

**[Targeted chemistry and tensor transport](#targeted-chemistry-and-tensor-transport):** keep the added DFT examples and the 222k architecture. A learned second interaction changes forces but does not earn its runtime cost. The single-force history method resolves the 40-atom energy excursion in these tests, not the mandatory Verlet gate. No production promotion.

**[Million-structure result](#million-structure-experiment):** keep the 222k control as the fast periodic baseline. The 1.01M model improves low-force accuracy at matched epoch 100, but adds 18% to measured Ada step time without improving rare contacts. Neither clears the 40-atom Verlet gate. Use the validation-selected seed-42 wide checkpoint for the primary accuracy comparison, not the best-looking final test row.

**Earlier transfer baselines:** [robust K5](#harder-omat24-training-geometries) and joint 24 remain the reference and transfer control. The new split tests periodic materials; it does not resolve the [prototype](#prototype-disjoint-evaluation) or [molecule](#molecule-disjoint-evaluation) failures. See the [1 fs tests](../../tools/loup_f_md/README.md) and [earlier A100 results](TRAINING_THROUGHPUT.md).

## Independent radial channels and coordination

**Backbone.** Use `--message-pass 6` or `7` with shared S1-B Reg1, P14 and `--sw-mode 2`. These V9 modes **replace** the reciprocal pair energy; there is no B2 term or Gate0A pair export. The first stage, analytic ZBL core, cutoffs, DFT heads and 222,077-parameter speed reference are unchanged. The modes borrow the idea of directional messages from [PaiNN](https://arxiv.org/abs/2102.03150) and products after neighborhood aggregation from [MACE](https://arxiv.org/abs/2206.07697); they are not implementations of those models.

Each of four channels learns a different projection of a neighbor’s three scalar features, two vector projections on the bond and the quadrupole projection on real $Y_2$. Three independent eight-term radial filters with symmetric element-pair gains multiply that amplitude and $(1,\hat r,Y_2)$ respectively: **12 learned shapes, 36 pooled components**. For each channel let $m$ be its nine-component sum, $u=m/\sqrt{4+\|m\|^2}$ and $a(x_i)$ the matching projection of the receiver. Its contribution is a learned gain times $\mathrm{SiLU}(a(x_i)\cdot u+b\|u\|^2)$, weighted by the site switch. The self-product includes cross-neighbor terms. Training differentiates energy, forces and stress through the sums; MD folds the filters for the active pairs and uses two directed gathers without an edge tape.

Mode 7 adds 996 parameters. For $D=\sum_j (1-r_{ij}^2/r_c^2)_+^5$ and the same-element subtotal $H$, its per-element, per-channel multiplier is $1+\tanh(b_Z+d_Z D/(4+D)+h_Z H/(1+D))$. This is smooth even as neighbors cross the cutoff. The discrete support counts below are **audit labels only**.

**Data and budget.** Reconstruct the [targeted prefix](#targeted-chemistry-and-tensor-transport) and run `python prepare_radial.py --cache-root CACHE --million MILLION --targeted EXTRA --outdir FRESH` in `tools/loup_f_gate1`. [Audit](radial_data_audit.json): 131,072 OMat24 TRAIN parents with distinct new reduced formulas, none shared with either previous head or 23,885 protected evaluation frames. Rejoined all energies, forces and stresses to [OMat24](https://arxiv.org/abs/2410.12771). Of those frames, 50,121 have peak force ≤2 eV/Å, 24,464 contain a coordination type previously seen in <10 training frames, and 1,433 types are new. No new pure-element formulas were required or assumed. Formula exclusion for the **addition** is not proof that the whole model is prototype-disjoint.

Use the [million recipe](#reproduce-the-fits), width 16, seeds 42–44, 12 epochs, `--epoch-samples 1048576 --batch 256 --eval-every 1 --skip-train-eval --balance-low matpes=32768`. Append EXTRA/{matpes,omat24}.xyz to the respective MILLION heads. `balanced` uses that 1,081,344-frame pool, mode 0, `--protect-tail omat24=32717`. For `scaled` (0), `radial` (6) and `chem` (7), also append FRESH/omat24.xyz last and use `--protect-tail omat24=163789`. This gives 1,212,416 unique structures. Keep all 327,731 MatPES frames and replay 32,768 distinct frames with at least half the sites below 0.5 eV/Å each epoch. Both designs retain the targeted tail every epoch. The new block displaces ordinary OMat24 draws (655,360 → 524,288), not low-force replay. Training statistics and reference energies are fit on each whole pool. The data contrast therefore measures the pool **and** sampling change, not isolated data volume.

[Validation curves](radial_curves.csv) · [checkpoint identities and training time](radial_selection.csv) · [native E/F/stress](radial_native.csv). Score epoch-12 EMA, not a held-panel-selected checkpoint. Exactly 49,152 optimizer updates per fit. [Per-model scores](radial_force.csv) · [pooled scores](radial_pooled.csv) · [per-frame losses](radial_frames.csv) · [paired differences](radial_paired.csv). Pool squared component errors over the seeds before taking the square root (not prediction ensembling). Intervals resample the same frames for both models 10,000 times; they do not capture training-seed uncertainty.

**Matched results.** Force RMSE, meV/Å. `low` means the 9,751 sites below 0.5 eV/Å; the 2,529 rare sites are high-force endpoints of rare non-H contacts. These are slices, not whole-head scores. `targeted` is the [prior unbalanced comparator](tensor_frames.csv); see [paired differences to that comparator](radial_replay.csv).

| 12-epoch EMA | Parameters | OMat24 general | OMat24 rare | MatPES low |
|---|---:|---:|---:|---:|
| targeted, previous sampler | 222,077 | 257.35 | 431.91 | 211.57 |
| balanced, same pool | 222,077 | 258.78 | 432.86 | 205.35 |
| scaled, enlarged pool | 222,077 | 259.10 | 434.64 | 207.47 |
| radial, enlarged pool | 250,057 | 257.97 | 436.27 | 203.57 |
| chem, enlarged pool | 251,053 | 256.43 | 432.77 | 203.12 |

- **Sampling:** replay improved low-force error by 6.22 against `targeted`, but general OMat24 worsened by 1.42. Enlarging the pool alone showed no resolved improvement on the three slices. The complete `chem` recipe improved low-force error by 8.45 (paired 95% interval −17.67 to −0.67); neither general nor rare improvement is established against `targeted`.
- **Chemistry:** compared with the same-data 222k control, `chem` gained 2.68 on general OMat24 (−4.13 to −1.21), of which 1.55 (−2.61 to −0.44) was the incremental gain over `radial`. The general score improved in two of three seeds; seed 42 got worse. Rare-contact change vs `scaled`: −1.87 (−8.44 to +4.74). On the entire MatPES panel, stress RMSE was worse for `chem` than `radial` (14.27 vs 9.89 meV/Å³). These are exploratory frame intervals, not a basis for a longer run by themselves.
- **Elemental phases:** [development data](radial_development.csv), 47 structures, 241 sites: 483.52 → 426.32 from `scaled` to `chem` (−130.72 to +17.61). [Nitrogen](radial_nitrogen.csv) is still very poor: 1,027.97 → 909.43 on six structures. The other 41 elemental frames improved from 377.86 to 332.24. The held MatPES panel has only **three** pure-element frames, and their error rose from 154.52 to 164.14. Do not infer general elemental transfer.
- **Sparse sites:** define a type by central Z, nearest in-shell Z (or 0), and periodic coordination capped at 16, using 1.2 times summed ASE covalent radii ([Cordero et al.](https://doi.org/10.1039/B801115J)). Count distinct TRAIN frames before expansion. At <10, `scaled` → `chem` was 320.60 → 306.08 on 127 general OMat24 sites and 418.97 → 396.92 on 168 contact-panel sites, but **85.89 → 103.61** on 58 MatPES sites. All three intervals included zero. `expanded_cn` additionally requires at least one new training support. The development and held masks use only geometry and element IDs; a 125-atom evaluation cell required increasing the census scratch capacity from 120 to 125, not changing the definition.

**Are all twelve filters used?** [Frozen interventions](radial_muted.csv), `chem` seeds 42 and 43. Change only the named coefficients in both checkpoint arrays, verify the remaining bytes, export forces on the same ordered atoms. Repeating the original across Ada and Ampere changed general OMat24 forces by ≤0.00032 meV/Å RMS. Zeroing a single filter (index $3c+\ell$) changed them by **34.98–311.29** and worsened general RMSE by **1.81–149.21** across all 24 interventions. Muting the density and same-species coefficients together (bias retained) cost 4.16 and 5.05 there. Muting the same-species coefficient alone actually *improved* the elemental MatPES slice by 1.20–1.41. Effects after freezing demonstrate use, not superiority over retraining the simpler model. [Filter spectra](radial_filters.csv) on all six new models: at each angular rank, four normalized Chebyshev rows have numerical rank four. Independence is not orthogonality: a scalar pair reaches absolute cosine 0.9962.

**Conservation and speed.** [Numerical probes](radial_checks.csv) cover the trained graph, eager path, 0.8 Å perturbation and real close contacts in both heads. All 30 new-backbone probes passed, 59/60 overall. `scaled-44` missed the artificial contact stress limit (FP32 vs FP64 2.86×10⁻⁷ vs 1.92×10⁻⁷ eV/Å³, also missed strain finite differences). No tolerance change.

[10 ps NVE](radial_nve.csv), same STO geometry, 300 K, MatPES head, skin 0.5 Å, steps of 1 fs throughout. Each arm passed only **1/9** small-cell Verlet starts (three checkpoints × three velocity seeds); no checkpoint passed all three. Worst `chem` 40-atom excursion 0.03230 meV/atom, limit 0.020. All 12 larger 5,000-atom Verlet starts passed, worst 0.00727. All 12 experimental 40-atom SY4 runs at velocity seed 42 passed the peak test, worst 0.001992; these are `verlet_gate10ps=NOT_RUN`, not substitutes for failed Verlet. No promotion.

[Mirrored timing samples](radial_timing.csv). One native binary on an idle RTX 4000 Ada, 5,000-atom STO, graph, 1 fs, 300 K, velocity seed 42, skin 0.5 Å. Median of four windows per case in mirrored order, each paying for 15,000 steps after 1,000 warm-up. These separate-process windows are a diagnostic, not a same-process kernel A/B or an A100 measurement. Original epoch-98 222k EMA `e5fddb5a…`: **138.68 ns/atom-step** (Verlet), 139.33 (experimental SY4). Seed-42 final `radial`: 168.89; `chem`: **169.12** with Verlet, 22% slower than the original. Keep that V4 reference. On Ada, native train-only times were 9.70–9.92 s/epoch for `radial` and 9.73–9.98 s/epoch for `chem`. Controls 42 and 44 ran on A4000; compare within hardware, not across the pooled runtimes.

## Targeted chemistry and tensor transport

### Controlled changes

[Append audit](targeted_audit.json) · [rebuild from TRAIN](../../tools/loup_f_gate1/prepare_targeted.py) · [transport equations](ARCHITECTURE.md#second-message-pass-p14-v9)

**1,081,344 periodic DFT structures, 13,079,874 atoms.** Append 51 MatPES PBE and 32,717 OMat24 structures to the byte-identical [million](#million-structure-experiment) prefixes. No teacher, new elements, synthetic labels or change to the stress filter. The OMat24 addition brings 22,013 new reduced formulas and 27,379 new parents. The 38 new pure-N MatPES frames are 120-atom structures from **one** TRAIN parent, not 38 independent phases. Another 70 come from 16 OMat24 parents. No ID, parent or raw/serialized geometry collision against the 23,885 protected records. All 3,072 OMat24 panel formulas remain unseen in TRAIN. This is a reused diagnostic panel, not a new blind split or evidence of prototype or molecular transfer.

| TRAIN coverage | Before | After |
|---|---:|---:|
| Pure-element structures | 2,041 | 4,486 |
| Pure nitrogen structures | 57 | 165 |
| Frames with N–N below 1.2 Å | 4,021 | 10,297 |
| Frames with a non-H pair below 1 Å | 296 | 2,748 |
| Rare high-force endpoints | 274,500 | 361,893 |
| Pair types represented by those endpoints | 1,055 | 1,099 |

For both TRAIN heads, use the fixed <100 structure support in the first 131,072 OMat24 frames. Count a ≥5 eV/Å endpoint once if its periodic non-H pair distance is <1 Å or ≤0.8 times the sum of [Cordero radii](https://doi.org/10.1039/B801115J).

**Interaction, not width.** Keep K5, 55→64→16 and both energy heads. V9 `--message-pass 5` gathers scalar, polar-vector and traceless rank-two environments over directed edges. Both endpoints receive a bounded, species-dependent update before their reciprocal energy is evaluated. The update adds 8 coefficients per element, 222,077 → 222,741 parameters. The force, stress and training pullback include the transport path. No inference-time mixture or routing. The old model stays V4, mode 0. `--basis-r2 0` separately changes the radial coordinate from squared to linear distance. The name `smooth` denotes that intervention with transport, not a claim of improved smoothness.

Use the [million recipe](#reproduce-the-fits) with width 16 and seeds 42–44. First run `python prepare_targeted.py --cache-root CACHE --million MILLION --outdir FRESH` in `tools/loup_f_gate1` with the complete original reconstruction including its scratch ledgers. Except for `ref`, add `--train-head matpes=FRESH/matpes.xyz --train-head omat24=FRESH/omat24.xyz` (same head names). Set `--epoch-samples 1048576 --epochs 12`, keeping batch 256: **49,152 updates** each, not 12 complete passes through the expanded pool. Draw without replacement within each epoch. Extra coverage does not delete old examples, but an expanded epoch samples only 32/33 of its pool. The four-epoch comparison uses seeds 42/43, the same sample budget per epoch, `--init-trunk` from the matched 222k validation-selected `control`/`paired43` EMA, no `--pair-noise`, `--lr .00025 --lr-final .000025`. This refits E0 and resets the optimizer. New transport gains start at zero on copied species.

[Continuous validation](tensor_curves.csv) · [selection and checkpoint IDs](tensor_selection.csv) · [native E/F/S](tensor_native.csv). Score **final** EMAs at matched updates, not whichever checkpoint wins on the panel. `best` is recorded by joint development force RMSE at every epoch. Seeds 42/43 ran on RTX 4000 Ada. Seed 44 used Ada for the reference and targeted fits, then RTX A4000 for targeted evaluation and the remaining three fits and evaluations. Cross-device summation is a potential confound. The matched seed-42/43 comparison does not have this switch.

### What changes the forces?

[Pooled errors](tensor_pooled.csv) · [all models, MAE and signed errors](tensor_force.csv) · [per-frame contributions](tensor_frames.csv) · [paired intervals](tensor_paired.csv) · [MatPES development](tensor_development.csv) · [six nitrogen cases](tensor_nitrogen.csv)

Force-component RMSE (meV/Å) on identical atoms, pooling squared errors, **not** predictions. Same definitions as the [million panel](#what-changed-after-scaling): 27,755 general sites, 2,529 label-selected rare high-force endpoints and 9,751 low-force sites. The N column is diagnostic only (24 atoms, six previously identified development cells). It is not part of the panel.

| Arm | Data | Message | Radial | General | Rare | Low | N diagnostic |
|---|---|---:|---|---:|---:|---:|---:|
| ref | million | 0 | r² | 257.52 | 442.08 | 210.36 | 1,585.26 |
| targeted | expanded | 0 | r² | 257.35 | 431.91 | 211.57 | 894.52 |
| tensor | expanded | 5 | r² | 256.22 | 433.58 | 211.28 | 800.16 |
| radius | expanded | 0 | r | 259.17 | 434.30 | 215.96 | 1,028.02 |
| smooth | expanded | 5 | r | 257.34 | 430.43 | 213.83 | 1,017.90 |
| resume, four epochs | expanded | 0 | r² | 239.12 | 405.66 | 194.10 | 1,489.62 |
| lift, four epochs | expanded | 5 | r² | 238.99 | 405.46 | 194.35 | 1,491.16 |

**Keep the expanded pool.** At equal updates, rare RMSE improves for each seed (about −3, −10, −17). The pooled difference is −10.17 [−18.38, −2.70]; rare MAE improves by 4.54. General changes by −0.17 [−1.31, +0.92], low by +1.21 [−3.41, +6.01]. This is not a guarantee of low-force non-regression. The intervals are paired frame percentiles over 10,000 resamples (seed 20261216), conditional on these fits, without a multiple-comparison correction. Do not equate adding high-force examples with resolving all rare chemistry.

**Do not replace V4 with mode 5.** At r², adding transport changes general RMSE by −1.13 [−2.19, −0.05] but rare RMSE by +1.67 [−3.10, +6.39]. With r, transport helps general by 1.83 relative to its own weaker control. Its apparent rare gain against `ref` mixes three interventions. Comparing `smooth` to `radius` gives −3.87 [−9.42, +3.04]. A larger follow-on fit is not justified by these numbers. Train-only time on the two Ada cards averaged 8.92 s/epoch for `targeted` and 10.60 s for `tensor` at the matched batch size.

**Is the new path active?** On [frozen copies](tensor_muted.csv), zero all eight gains for each species in both parameter arrays, or zero just gain 5 (zero-based), the quadrupole *output*. Do not refit; the shared norm and quadrupole contributions to other channels remain in the latter experiment. Across six fresh mode-5 fits the general-panel prediction changes by 78.53–93.32 meV/Å RMS for the whole block and 9.15–22.05 for the quadrupole output alone. Removing that output worsens RMSE by only 0.06–0.61. For the two transfers, removing the whole block changes predictions by 16.77–17.03 and costs 0.67–0.76 RMSE. A frozen knockout measures reliance, not the gain over retraining mode 0.

**Use `resume` as the accuracy-per-cost candidate for further experiments, not production.** The two [unmodified parent EMAs](million_force.csv) pool to 241.09 / 413.42 / 195.04. A four-epoch native refit without transport improves all three pooled numbers. That comparison includes additional updates and an optimizer restart. A matched transport refit changes them by only −0.14 / −0.21 / +0.25 relative to `resume`. The old N failure is still much worse than in the short fresh models. No across-budget comparison isolates the architecture.

### 1 fs small cells and inference cost

[Static probes](tensor_checks.csv) · [every-step Verlet peaks](tensor_nve.csv) · [two-force controls](tensor_split.csv) · [single-force history and paired stress tests](tensor_history.csv) · [local curvature](tensor_stiffness.csv) · [timings](tensor_timing.csv)

**Do not promote.** All 95 nominal, eager, perturbed 0.8 Å and real close-contact checks passed their FP64, force/strain difference and O(3) limits. All 19 5,000-atom STO runs passed Verlet (worst <0.00927 meV/atom). Only **1/57** 40-atom Verlet starts passed: `tensor-44`, velocity 43. The same checkpoint fails both other starts. The linear radial coordinate did not fix the problem (0/18). Use MatPES head, initial 300 K, 0.5 Å skin, graph on, 10,000 steps of 1 fs, velocities 42–44 for the small cell and 42 for the large one, no relaxation or thermostat. The criterion remains **maximum absolute PE + KE excursion ≤0.02 meV/atom at any step**, not an endpoint or fitted slope.

At the original 40-atom geometry, compare the MatPES head with the QE label as a **cross-source** probe, not a held-out MatPES score. All 21 checkpoints (19 final and two parent EMAs) project below unity onto the reference force: `F_pred · F_QE / ‖F_QE‖²` = 0.795–0.915. Deliberately softening the forces to pass a numerical gate would be suspect. Central force differences for every coordinate at ±0.001 and ±0.002 Å give highest local mass-weighted frequencies of 23.50–25.46 THz at the finer spacing. The symmetrized matrices differ by <0.052% in relative Frobenius norm. This is a curvature diagnostic at a distorted start, not an equilibrium phonon spectrum.

**The integration method matters at fixed timestep.** The five-model 2MN subset passed all 15 starts but needs 20,001 force calls. The new [symmetric four-step method](../../tools/loup_f_md/README.md#experimental-single-force-nve-after-startup) (`--mode nve --integrator sy4`) takes 10,013 calls including startup, versus 10,001 for Verlet. It passed **63/63** STO starts (21 checkpoints × 3 velocities, worst 0.002696). Same timestep, masses and initial conditions, original PE and ordinary kinetic energy using reconstructed endpoint velocities. Each peak includes startup. The 48→96 step oscillator errors fell 14.6× in state and 16.0× in peak energy. Graph and eager agreed at each printed step of a 200-step forced-rebuild test. Multistep history has resonance risks; its verdict is explicitly **not** a Verlet pass.

**Stress test:** use the other six [qualification cells](qualification_nve.csv) byte for byte, matching DFT heads, three velocities, the original seed-42 222k control (A4000) and `tensor-42` (4000 Ada). No transfer of trajectories between methods; always restart. Only compare integrators within the same checkpoint and device. Verlet passed 18/36; SY4 passed 30/36 including every Cd₄Se₁₂ start. All six SY4 misses were unrelaxed Si₁₂O₄ (0.05687–0.11202). [4MN reruns](tensor_stiff_cell.csv) passed those six at 1 fs, worst 0.005675, but require 50,001 calls and ended at 2,022–2,980 K. These are **post-failure diagnostics**, not a universal integrator pass, a runtime selection rule or proof of a stable phase.

**Cost.** On one idle RTX 4000 Ada, the unchanged epoch-98 control (`e5fddb5aa84c…`) measured **138.62 ns/atom-step** with Verlet and **139.15** with SY4. The `tensor-42` and `smooth-42` finals with Verlet measured **161.19** and **160.99**. Median of four windows per case, same binary, separate processes in ABCDDCBA / DCBAABCD order (A control, B tensor, C smooth, D control with SY4). Each uses 1,000 warm and 15,000 timed steps of 5,000-atom STO, between synchronized step reports, skin 0.5 Å, 300 K initial, velocity 42. SY4 startup is outside the timed interval. These are whole-run rates, not an isolated kernel speedup, an A100 measurement or evidence of equivalent trajectories.

## Million-structure experiment

### Data and controls

[TRAIN audit](million_audit.json) · [element-pair counts](million_pairs.csv) · [sources, splits and SHA-256](million_sources.json) · [OMat24 TRAIN members](million_shards.csv)

**1,048,576 distinct periodic DFT geometries, 12,601,905 atoms, 83 elements.** The union has 811,989 MP/AGM parents, 762,069 reduced formulas (594,912 new), 259,438 element sets and 3,112 distinct unlike element pairs. A pair count is co-occurrence in a frame, not necessarily a short bond. No pseudo-labels, repeats counted as structures, or molecular data.

| TRAIN source | Frames | Parents | Formulas | Frames with max ‖F‖ ≥5 eV/Å | Non-H pair <1 Å |
|---|---:|---:|---:|---:|---:|
| [MatPES PBE](https://arxiv.org/abs/2503.04070), v2025.3 | 327,680 | 91,097 | 62,014 | 7,168 | 47 |
| [OMat24](https://arxiv.org/abs/2410.12771), 241018 rattled subsamples | 720,896 | 720,892 | 704,336 | 506,214 | 249 |

Both previous TRAIN sets are byte-identical prefixes. Rank new MatPES examples by previous parent and formula occurrences, with shuffled ties. Scan 11,319,164 OMat24 rows across 1,408 nonempty shards, then interleave 300/500/1,000 K families while prioritizing novel formulas. New OMat24 examples have peak force ≤50 eV/Å. Five 500 K frames of **one** F₁₁Kr₃Sb parent are the only intentional OMat24 siblings. The five 300 K KrF₂ rows stay out because KrF₂ was previously unseen and present in development.

Check raw and serialized geometries against 23,885 development and prior panel records: no shared ID, parent or geometry fingerprint. A match on **any** of these vetoes a frame: volume and sorted species-labelled minimum-image pair distances at 10⁻⁶ precision, or cell and sorted species positions (wrapped fractional or Cartesian) at 10⁻⁴. These are geometric deduplication rules, not prototype clustering. All 3,072 OMat24 formulas of the [120-epoch panel](long120_blind.csv) remain unseen. MatPES has 218 unseen and 294 previously represented formulas. The panel was used before; it is not a new blind test.

Run [prepare_million.py](../../tools/loup_f_gate1/prepare_million.py) with `--cache-root CACHE --outdir FRESH` on Linux. See its module header for dependencies and names. The split requires the pinned historical prefixes and evaluation XYZs in addition to raw TRAIN. The script looks up OMat24 keys from the prefix IDs during the raw scan. It emits per-frame source and label digests, independently rereads the serialized frames and checks both XYZ hashes. A clean CPU reconstruction reproduced both XYZs, both frame ledgers, the audit and pair counts byte for byte.

Both widths use the shared 55→64 S1-B trunk, K5, P14, Reg1, shifted ZBL and two DFT heads. Only the element-specific readout width changes, 16→160. Each atom uses one block (10,240 active matrix weights at width 160), not an ensemble. **222,077 vs 1,010,909 parameters**, with one caveat for interpreting capacity: SOAP's default 128-dimensional limit makes the wide expert matrix one-sided. The same seed fixes the data order, not every initialized weight.

Before scaling, four full passes over 16,779 training examples on one idle RTX 4000 Ada took 395/291/225/192 ms per epoch at batches 64/128/256/512 respectively for the wide model (train-only, short screen, not inference). Batch 256 retains twice the updates of 512 at a 17% time premium here. Both widths use 409,600 updates, a 5% warmup and cosine decay, every TRAIN frame once per epoch. Validation uses the two original 512-frame sets at every epoch; `best` minimizes their joint force-component RMSE, `final` is epoch 100. No checkpoint is selected by the comparison panel.

### What changed after scaling?

**Most of the OMat24 gain is already present in the 222k control.** The wide model yields a small further improvement in general OMat24 and recovers some low-force MatPES accuracy, but does not reduce rare-contact RMSE. These are native EMA **force-component RMSE in meV/Å**, not vector errors. The rows use identical atoms. `old` is seed 42 of the [266,708-frame experiment](#full-data-120-epoch-pretraining), not the three-seed pooled score. It differs in batch, duration and data; the old-to-new difference is not an isolated causal estimate for data alone.

| Fit | Epoch | OMat24 general | OMat24 rare contact | MatPES low |
|---|---:|---:|---:|---:|
| old best | 42 | 279.32 | 513.96 | 190.65 |
| control best | 98 | 239.91 | 416.22 | 197.55 |
| wide best | 79 | 239.35 | 416.69 | 187.00 |
| paired43 best | 48 | 242.26 | 410.61 | 192.50 |
| replicate best | 42 | 238.71 | 415.98 | 191.34 |
| old final | 120 | 269.18 | 538.49 | 179.76 |
| control final | 100 | 239.83 | 415.11 | 198.93 |
| wide final | 100 | 238.46 | 418.55 | 183.72 |
| paired43 final | 100 | 238.11 | 402.60 | 189.55 |
| replicate final | 100 | 235.10 | 419.87 | 178.80 |

General: all 27,755 atoms of 2,048 formulas. Contact: 2,529 distinct endpoints in 1,024 separate, label-selected structures. Use a true periodic minimum image, non-H pairs with original TRAIN support <100, distance <1 Å or ≤0.8 summed [Cordero radii](https://doi.org/10.1039/B801115J), and endpoint reference force norm ≥5 eV/Å. Low: 9,751 atoms below 0.5 eV/Å in 510 of 512 MatPES structures whose peak force is ≤1 eV/Å. Do not mix the deliberately enriched contact slice into a generalization claim.

[Errors and signed biases](million_force.csv) · [per-frame contributions](million_frames.csv) · [paired 95% intervals](million_paired.csv) · [native full-head E/F/S](million_native.csv). [Matched widths](million_width.csv) pool squared errors over both seeds before taking the square root, not ensemble predictions. `control`/`wide` are the original matched pair at seed 42. `paired43` is the extra 222k control added after the 1.01M `replicate` showed a large development regression at seed 43. Use the same frame draw across widths and seeds. Each frame has a distinct formula and parent within the panel. The paired 95% bootstrap intervals (10,000 resamples, seed 20261216) measure panel uncertainty **conditional on these two seeds**, not variation across retraining.

| Wide minus narrow, meV/Å | General | Rare contact | MatPES low |
|---|---:|---:|---:|
| Selected by validation | −2.06 [−3.84, −0.31] | +2.92 [−8.85, +16.02] | −5.86 [−13.93, +1.30] |
| Matched epoch 100 | −2.18 [−3.94, −0.40] | +10.31 [−1.65, +23.95] | −13.02 [−20.96, −5.82] |

### Same structures against three foundation checkpoints

[Model identities and licenses](million_models.json) · [frame coverage](million_coverage.csv) · [element cohorts](million_cohorts.json) · [reference prediction digests](million_reference.csv)

Restrict **every** model to the same 2,910 of 3,584 original frames: 1,733 general, 697 contact and 480 MatPES. The archived native exports lack exact pair tensors for 674 frames. This is a local export limitation, not evidence that the upstream models lack those elements. Missing pairs can bias the comparison, especially on rare contacts. Keep the original frame and atom IDs; intersect each mask above with `included=1`. All Z and DFT force labels were checked before scoring. No clipping, fitting or centering.

| Model, force RMSE / MAE (meV/Å) | General (23,530 atoms) | Rare contact (1,722 atoms) | MatPES low (9,287 atoms) |
|---|---:|---:|---:|
| Loup-F control best | 236.46 / 154.44 | 408.68 / 279.94 | 196.00 / 106.95 |
| Loup-F wide best | 236.21 / 152.64 | 417.27 / 281.45 | 187.14 / 100.58 |
| [MACE-OMAT-0 small](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_omat_0) | 171.59 / 103.43 | 270.46 / 184.72 | 159.82 / 78.62 |
| MACE-OMAT-0 medium | 160.03 / 94.09 | 253.83 / 171.04 | 146.94 / 72.63 |
| [MACE-MatPES PBE](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_matpes_0) | 425.95 / 220.98 | 924.71 / 558.70 | 60.67 / 28.52 |

External models use [MACE](https://arxiv.org/abs/2206.07697) via native LoupMD 0.0.10, built-in core once, no D3. The 184 cohorts use only explicitly stored species and pair coefficients from the same model, with both directions and layers checked. Compared to prior native exports on 354 controls per model, the worst component discrepancy was 6.49×10⁻⁶ eV/Å. These are native comparisons, not independent verification against another implementation.

**External training overlap is not ruled out.** The MatPES intersection includes 202 upstream TRAIN and 278 validation records. On the latter alone, low-force RMSE on 4,293 atoms is 144.67 for wide, 138.19/129.43 for OMAT small/medium and 55.71 for MatPES PBE (`validation_low`). OMat24 uses upstream validation shards. Compare within each source; this is not an equal-data or blind leaderboard.

### Continuous validation and failure modes

[Epoch curves](million_curves.csv) · [selected and final checkpoint hashes](million_selection.csv) · [development errors](million_development.csv) · [influence calculations](million_influence.csv)

| Fit | Best validation F | Final validation F | Train seconds/epoch |
|---|---:|---:|---:|
| control, 42 | 279.17 | 280.35 | 8.79 |
| wide, 42 | 277.42 | 281.00 | 12.11 |
| paired43, 43 | 288.69 | 297.63 | 8.76 |
| replicate, 43 | 278.60 | 320.56 | 12.25 |

These rates are observed train-only time across 100 passes, one independent idle RTX 4000 Ada per fit. Do not select `replicate-final` post hoc for its panel scores. Its development MatPES force RMSE rose from 310.77 to 382.55. Six elemental nitrogen cells (24 of 7,040 atoms) account for **40.63% of final MatPES squared force error**. On the two-atom `matpes-20240214_1061298_774`, the error reached 11.83 eV/Å per component. The matching narrow seed also struggled there (4.76 eV/Å); nitrogen cells contributed 22.78% of its MatPES squared error. Removing those six cells **only for diagnosis** changes the wide final RMSE to 295.25 meV/Å. Of 66,753 nitrogen-bearing training frames, [only 57 are pure nitrogen](million_nitrogen.csv), all inherited. In contrast, the old KrF₂ outlier falls from 6,654 to 728 meV/Å comparing seed-42 old and wide finals. Do not infer general Kr–F transfer from this one example.

### Inference and conservation

[Native checks](million_checks.csv) · [Verlet trajectories](million_nve.csv) · [timings](million_timing.csv). All 40 numerical probes passed on the eight trained EMAs: nominal graph and eager, 0.8 Å perturbed STO, and close MatPES and OMat24 inputs. This includes FP64 agreement, energy finite differences and rotations/reflections; it is not a trajectory pass. All eight 5,000-atom 10 ps STO trajectories passed the 0.02 meV/atom maximum excursion gate (worst 0.00934). **All eight 40-atom starts failed** (0.02154–0.03461). Same MatPES head, 300 K initial velocities, velocity seed 42, Verlet at 1 fs, 0.5 Å skin, graph on, no thermostat. Keep the existing production decision.

At seed 42, the selected 222k and 1.01M models took **137.20 and 161.98 ns/atom-step** (18.1% higher for the wide model). Absolute rates on one idle RTX 4000 Ada, same binary and starting structure, separate processes in ABBA/BAAB order. Medians of four complete 15,000-step timed windows per model after 1,000 warm steps, measured between synchronized step reports (`--every 1000`); includes neighbors, forces, virial, integration and diagnostics. These are distinct trained potentials, not an isolated kernel speedup, an A100 measurement or the 10 ps acceptance runs.

### Reproduce the fits

Build `bin/loup_f_train`, `bin/loup_f_train_f64`, `bin/loup_f_forces` in `tools/loup_f_gate1/` and `all` in `tools/loup_f_md/` with `ARCH=sm_89` (CUDA 13.2, revision `629afbf`). Use separate output paths for `(WIDTH, SEED) = (16,42), (160,42), (160,43), (16,43)` in that order for `control`, `wide`, `replicate`, `paired43`. `T` is the recreated TRAIN folder and `CACHE` is the historical cache used for preparation. The named development paths are pinned in the input manifest. Invoke under the applicable GPU reservation.

```bash
bin/loup_f_train --train-head matpes="$T/matpes.xyz" \
  --valid-head matpes="$CACHE/loup-f-large/matpes128k/valid512.xyz" \
  --train-head omat24="$T/omat24.xyz" \
  --valid-head omat24="$CACHE/loup-f-large/omat24_128k/validation.xyz" \
  --head-weight matpes=1 --head-weight omat24=1 --s1-kind 1 --s1-regime 1 \
  --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 --basis-r2 1 \
  --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp "$WIDTH" \
  --k2 5 --message-pass 0 --epochs 100 --batch 256 --eval-every 1 --skip-train-eval \
  --lr .003 --lr-final .0001 --ema 0.98 --wE 1 --wF 20 --wS 100 --seed "$SEED" \
  --soap-refresh 32 --pair-noise 0.1 --timing --save-ckpt "$OUT/final.loupf" \
  --save-best "$OUT/best.loupf"
```

Use [prepare_long120.py](../../tools/loup_f_gate1/prepare_long120.py) for the frozen XYZs. For each checkpoint and head, run `bin/loup_f_forces MODEL.loupf HEAD PANEL/HEAD.xyz` (zero-based frame and atom IDs); evaluate native E/F/S using `bin/loup_f_train --load-ckpt MODEL.loupf --epochs 0 --valid-head matpes=PANEL/matpes.xyz --valid-head omat24=PANEL/omat24.xyz`. GPU summation order can change the last digits and the selected epoch.

## Full-data 120-epoch pretraining

**Question:** does the 24-epoch screen underestimate what the shared model can learn? Run the same 222,077-parameter, 83-element K5 chemistry model with the shifted repulsive core and separate [MatPES PBE](https://arxiv.org/abs/2503.04070) and [OMat24](https://arxiv.org/abs/2410.12771) DFT heads. No new architecture, hidden-width change, teacher, force clipping or change to MD. This is a longer fit requested despite the earlier joint gate failures, not permission to deploy.

Each of three fresh seeds (42–44) gets **all** 131,072 MatPES and 135,636 OMat24 structures each epoch, including the 4,096 and 468 appended high-force examples. No subsampling, replay or new loss weights. At batch 64 the last partial batch has 20 frames. Each fit makes 4,168 updates per epoch, 500,160 total and 32,004,960 frame presentations. The native FP32 trainer uses blocked SOAP and the same learning-rate endpoints stretched over 120 epochs. The three seeds are independent fits, not a distributed fit or prediction ensemble.

Selection uses the lowest pooled force-component RMSE on the **existing** 512 + 512 development structures, at epoch 1 and every sixth epoch thereafter. `best` is that EMA, `final` is epoch 120, `early` is the best available through epoch 24 **within the same schedule**. `expanded` is the earlier 24-epoch winner on rare sites. It has a different schedule, the first append only and 262,144 random presentations per epoch, so its difference is not attributable to epochs alone. Report the same three seeds for every comparison, without selecting on held-out panels or trajectories.

### New evaluation panel

[Manifest](long120_blind.csv) from the offline eligibility pools, sealed before evaluating any of these checkpoints. In order of SHA-256 salted by `loup-f-long120-eval-v1:` (reduced formula, UID, then source offset to break ties):

- 2,048 general OMat24 validation structures, then 1,024 more enriched for exact rare compressed non-H contacts, peak ≤150 eV/Å. All 3,072 formulas are new. The latter contain 2,529 distinct high-force sites under the [previous mask](#evaluation-boundaries); these are deliberately difficult and **not** a general RMSE estimate.
- 512 MatPES PBE structures with peak reference force norm ≤1 eV/Å. **New parents and geometries, seen compositions**. This is not a new composition test. Report low sites (<0.5 eV/Å) separately. Neither upstream test split was accessed.
- No matches by ID, parent or the recorded geometry fingerprints against prior history. The `balance` and `context` panels are reused regression sets. No claim of unseen prototypes, independent molecular coverage or a leaderboard score.

Forces are Cartesian components in meV/Å. Pool squared or absolute errors over components, sites and three fixed fits, never predictions. Signed differences are candidate minus comparator. Paired 95% intervals resample formulas 10,000 times (seed 20261216) and do not capture training-seed uncertainty. No interval below ten formulas. Only the general OMat24 panel measures broad OMat24 error here.

### Fit and checkpoint choice

| Seed | Selected epoch | Train F at 24 → selected → 120 | Development F at 24 → selected → 120 | Development S at selected → 120 | Train s/epoch |
|---|---:|---|---|---|---:|
| 42 | 42 | 290.13 → 270.96 → 245.24 | 318.01 → 311.48 → 327.56 | 32.878 → 53.130 | 4.019 |
| 43 | 48 | 293.68 → 265.38 → 243.60 | 316.78 → 307.14 → 317.21 | 26.984 → 50.951 | 3.946 |
| 44 | 30 | 301.65 → 279.27 → 242.83 | 316.77 → 311.67 → 326.68 | 31.169 → 49.864 | 4.062 |

Training and development use the EMA. Force F in meV/Å per component, stress S in meV/Å³ over six components. Train-only timing is from three RTX 4000 Ada workstations; elapsed training-loop times including evaluations were 538–552 seconds. All three `early` minima are at epoch 24. From the selected checkpoint to the end, training force errors **fall** while development force and stress errors **rise** in all three runs. Development energy error still falls. The divergence is consistent with overfitting force labels; it is not evidence that the final weights are universally worse or that the architecture is at its theoretical limit.

### Does longer fitting generalize?

| Evaluation subset | Sites | Expanded 24 | Within-run 24 | Selected | Final 120 | Selected − within-run 24 [95%] |
|---|---:|---:|---:|---:|---:|---:|
| New OMat24 general | 27,755 | 279.91 | 286.45 | 278.99 | 268.10 | -7.47 [-9.07, -5.71] |
| New OMat24, low sites | 2,060 | 150.65 | 151.50 | 147.37 | 141.13 | -4.13 [-5.85, -2.49] |
| New OMat24, sites ≥5 eV/Å | 5,387 | 409.66 | 420.76 | 410.68 | 401.65 | -10.09 [-15.18, -4.76] |
| New OMat24, exact enriched sites | 2,529 | 515.66 | 528.35 | 514.07 | 526.27 | -14.28 [-24.17, -4.48] |
| New MatPES low-force frames, all sites | 10,626 | 191.11 | 195.92 | 191.14 | 181.69 | -4.77 [-8.71, -0.61] |
| New MatPES, low sites | 9,751 | 189.94 | 193.64 | 189.21 | 179.78 | -4.43 [-8.53, +0.08] |
| Balance OMat24 general | 14,082 | 290.31 | 298.34 | 290.60 | 279.50 | -7.74 [-10.59, -4.95] |
| Balance OMat24 exact | 2,508 | 535.78 | 553.27 | 541.61 | 553.08 | -11.67 [-18.83, -3.67] |
| Balance MatPES low sites | 18,915 | 172.45 | 178.47 | 173.33 | 164.02 | -5.14 [-8.30, -1.95] |
| Context MatPES general | 37,016 | 218.45 | 225.81 | 228.11 | 247.55 | +2.30 [-5.73, +13.14] |

- From epoch 24 to 120 in the **same fits**, general OMat24 improves by 18.35 meV/Å (6.4%; paired interval for the difference −21.03 to −15.34), in every seed and 1,742 of 2,048 formulas. MAE falls from 187.92 to 172.33. Against the previous separately trained `expanded` comparator the improvement is smaller: −11.81 [−14.19, −9.38]. High-force sites (norm ≥5 eV/Å) contribute 43.6% of the final squared error on this general panel.
- MatPES low sites on the 512 new geometries also improve in all three fits: −13.86 [−18.42, −8.99] from epoch 24 to 120. **Not** a universal MatPES gain: the older context panel deteriorates. The selected checkpoints do not reliably improve over `expanded` on either new general OMat24 or new MatPES low sites.
- The 2,529 exact high sites improve at the validation minimum, but not convincingly at the end: −2.08 [−21.21, +18.19] final vs epoch 24. General accuracy improves well past the pooled validation minimum; the hardest rare contacts do not show the same effect. Keep the validation selection rule and report both checkpoints, not the best per eval set.

### Why does development RMSE rise?

[Per-frame errors](long120_development.csv) on both development heads and the older general MatPES panel show a concentrated failure. With seeds pooled, MatPES development RMSE rises 334.18 → 359.16 from epoch 24 to 120, yet MAE falls 178.47 → 165.41 and 398/512 structures improve. One six-atom KrF₂ frame (`matpes-20240214_558928_4`) rises from 1,723 to 6,117 meV/Å. Removing that one frame *only as an influence diagnostic* reverses the RMSE trend to 330.52 → 311.76. On the separate context panel, `mp-30011` and `mp-30010` (KrSbF₇ and KrAsF₇) also deteriorate sharply; without them the trend is 222.45 → 206.15 instead of 225.81 → 247.55. All three are kept in every headline metric. The new panel has no Kr and cannot detect this failure.

The [training support census](long120_support.csv) finds just five MatPES frames and one OMat24 frame containing Kr, **all elemental Kr**. Not one of the 266,708 training frames contains both Kr and F. The repeated errors on Kr compounds expose a coverage gap; they do not prove a specific mechanism or that filling that gap alone would fix the force tails. Prioritize genuinely different Kr-containing compounds for training and reserve different parents/formulas for future evaluation.

### No production MD promotion

Same 10 ps, 1 fs Verlet, 300 K initial STO protocol with the MatPES head. Absolute maximum energy excursion in meV/atom, seeds 42 / 43 / 44, ceiling 0.020. The seeds refer to training, not initial velocities.

| EMA | 40 atoms | 5,000 atoms |
|---|---|---|
| Selected | 0.02017 / 0.01890 / 0.02149 | 0.00617 / 0.00705 / 0.00760 |
| Final | 0.01706 / 0.02218 / 0.02323 | 0.00550 / 0.00710 / 0.00596 |

Only 2/6 small-cell runs pass, versus 6/6 large-cell runs. 25/26 numerical probes pass. At the forced 0.8 Å contact, final seed 44 misses the FP32 vs FP64 stress tolerance (2.7173e-7 vs 1.3172e-7 eV/Å³) and the finite-difference check. Both O(3) tests pass. No timestep, tolerance or integrator change to rescue the run.

### Reproduce the long run

Build the [native trainer and force exporter](../../tools/loup_f_gate1/README.md) and prepare the [balanced study inputs](#which-gaps-were-filled) without enabling the replay sampler. `M0` and `O2` refer to the unmodified training XYZs there; `MV` and `OV` are the original 512-frame development files. The [checkpoint and selection table](long120_selection.csv) uses the SHA-256 of the entire native file (live weights plus EMA); evaluate the EMA with `--load-ckpt`, not the live weights or an ensemble. From `tools/loup_f_gate1` for one seed per run:

```bash
python prepare_long120.py --raw-dir "$RAW" --outdir "$WORK/long120-blind"
seed=42  # also 43 and 44
bin/loup_f_train --train-head matpes="$M0" --valid-head matpes="$MV" \
  --train-head omat24="$O2" --valid-head omat24="$OV" \
  --head-weight matpes=1 --head-weight omat24=1 --s1-kind 1 --s1-regime 1 \
  --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 --basis-r2 1 \
  --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 --k2 5 \
  --message-pass 0 --epochs 120 --batch 64 --eval-every 6 --lr .003 --lr-final .0001 \
  --ema 0.98 --wE 1 --wF 20 --wS 100 --seed "$seed" --soap-refresh 32 --pair-noise 0.1 \
  --timing --save-ckpt "$out/final-$seed.loupf" --save-best "$out/best-$seed.loupf"
```

The `--save-best` path is overwritten on every new validation minimum. To keep the within-run comparator too, archive the file on each `*BEST*` log line through epoch 24 (line-buffer stdout). [Training curve](long120_curves.csv) · [Development reloads](long120_dev.csv) · [New panel assignments](long120_blind.csv) · [Native E/F/stress](long120_native.csv) · [Component errors](long120_force.csv) · [Paired uncertainty](long120_paired.csv) · [Fresh frame losses](long120_frames.csv) · [Numerical probes](long120_checks.csv) · [Trajectories](long120_nve.csv). Native per-head metrics combine strata in each file; do not use the contact-enriched mixture as a general score.

## Joint K5: one trunk, two DFT heads

**Use the 24-epoch joint recipe as a transfer starting point, not for production MD.** The representative is seed 42, EMA `4044f8688e0f…`; 43 and 44 are replications, not an ensemble. `matpes` and `omat24` select different labels and energy references in the **same** 83-element, 222,077-parameter checkpoint. The broad fit uses open DFT labels only. The hot teacher and small QE sets enter later, only for specialists.

[49 fits, per-head metrics and checkpoint digests](frontier_fits.csv) · [Physics probes](frontier_md.csv) · [Training and MD timings](TRAINING_THROUGHPUT.md)

Medians over seeds 42–44 on the existing 512-frame development sets. E/F/S = RMSE in meV/atom, meV/Å per Cartesian component, meV/Å³. Timings are measured on RTX 4000 Ada; the process includes input, validation and saving, not queueing. Both schedules use 98,304 optimizer updates. Larger batches reduce epoch time, **not** total time at equal update count.

| K5 schedule (batch / SOAP refresh / stress weight) | MatPES PBE E/F/S | OMat24 E/F/S | Train s/epoch | Train s | Process s |
|---|---|---|---:|---:|---:|
| 12 (32 / 10 / 5) | 190.32 / 344.58 / 32.370 | 129.62 / 301.51 / 17.396 | 6.375 | 76.50 | 101.05 |
| 24 (64 / 32 / 100) | 170.36 / 326.28 / 32.220 | 108.00 / 285.12 / 13.556 | 3.877 | 93.04 | 117.45 |

The longer schedule lowered F on both corpora in all three pairs. At seed 42 alone, keeping stress weight 5 at 24 epochs gave slightly lower F (323.32 / 298.24) but worse S (40.396 / 15.944). The 24-epoch changes are a **recipe comparison**, not an isolated batch-size effect. Keep the 12-epoch alternative when cost matters.

- **Initialization:** start element-pair filters near a common value (`--pair-noise 0.1`) but update them independently. At three epochs on each direct fit, median F fell from 447.65 to 386.38 and 513.21 to 339.81, respectively, with no change to the MD calculation. MatPES median S rose from 32.417 to 35.121. Zero noise also worked at seed 42; the screen does not establish an optimum.
- **Sharing:** an experimental hard tie of the two species-specific site matrices sped up updates by 1.14× / 1.17×. It worsened seed-42 aligned F from 385.50 to 399.27 / 342.96 to 358.32. Not in the production trainer. `shared_expert=1` rows are experimental; `params` counts allocated coefficients, not independent ones.
- **Data balance:** same-size sources, equal head weights. At seed 42 and three epochs, reducing OMat24 weight to 0.11119 helped MatPES slightly (362.35 → 357.42) but hurt OMat24 (332.74 → 400.73). Replacing the 12-epoch schedule by eight epochs on 262,144 MatPES + 131,072 OMat24 frames also worsened both (344.77 / 298.92 → 350.06 / 310.68). Same frame presentations, not the same atoms.
- **Physics:** on the original two nonequilibrium cells, all ten checkpoint/head probes passed nominal and real sub-ångström FP64 parity, finite differences and O(3). All ten failed the 10 ps, 1 fs Verlet peak limit of 0.02 meV/atom. Only the four OMat24 runs passed with two fresh force evaluations per step (2MN). At 24 epochs, Verlet peaks were 0.454 / 0.117; 2MN peaks 0.072 / 0.009. Neither finite heating trajectories nor small fitted drift qualify a model for MD. See [protocol and units](../../tools/loup_f_md/README.md).

### Composition challenge: the old and new checkpoints

[All scores and hashes](frontier_challenge_summary.csv) · [Paired intervals](frontier_challenge_paired.csv) · [Force bins](frontier_challenge_force_bins.csv) · [Per-element errors](frontier_challenge_per_element.csv)

Each challenge has 2,048 validation structures from 2,048 distinct source parents and 2,048 distinct reduced formulas. The formulas and wrapped four-decimal geometry fingerprints are absent from both training sets, the MatPES expansion and the 512-frame development sets. This is **not** a prototype-disjoint split or an official test set. Different sampling and reference force distributions make raw scores on dev and challenge non-interchangeable. No evaluation used unlabelled or filtered-out force components.

The 21 checkpoint/head pairs (15 distinct checkpoint hashes) were locked before scoring, with the K4 direct comparator first and joint 24 seed 42 primary. The table gives that pair of comparisons, not the best seed on each split. Δ is candidate minus comparator. Pointwise 95% percentile intervals use 10,000 paired parent resamples (NumPy `default_rng(20261216)`), recomputing component-pooled RMSE on each draw. Intervals are conditional on fixed weights and not adjusted for multiple comparisons.

| Challenge | Direct K4 F | Joint 12 F | Joint 24 F | Δ vs K4 [95% interval] | Joint 24 MAE / p99 |
|---|---:|---:|---:|---|---|
| MatPES PBE | 232.79 | 188.76 | 185.02 | −47.76 [−84.99, −24.39] | 94.50 / 687.89 |
| OMat24 | 498.23 | 348.29 | 354.36 | −143.87 [−276.08, −56.84] | 198.87 / 1,121.02 |

Joint 24 vs 12: ΔF −3.74 [−9.35, +3.05] / +6.07 [−10.71, +25.93]. **No resolved RMSE advantage over the cheaper recipe.** Joint 24 has lower MAE on both and better specialist transfer. Three-seed median F is 185.02 / 358.05 at 24 epochs versus 188.76 / 356.80 at 12. On OMat24 the worst 21 frames account for 35% of primary force SSE. Ordinary component bias is nearly zero, but projection onto the reference signs gives −21.07 / −32.21 meV/Å. These are model-to-DFT residuals, not FP32-to-FP64 errors.

Among elements appearing in ≥10 challenge structures, the largest primary RMSEs were Ga (413, 87 structures) on MatPES and Tc (1,094, 71 structures) on OMat24. Oxygen accounted for 16.4% of OMat24 SSE. Separately, [same-formula probes](frontier_oxides.csv) on unseen MatPES parents gave 78.86 for NaNbO₃ and 50.35 for NaTaO₃. Only one eligible validation structure each; none for NaNbCl₆. All three formulas were in training.

For the primary comparison, run `python compare_forces.py "$fresh/matpes_challenge.xyz" "$out/matpes.csv" --loup-f "$out/final.loupf" --head matpes --by-element` from `tools/loup_f_gate1` with absolute paths and the native force binary built. Substitute `omat24` for the other corpus. Use `--load-ckpt "$out/final.loupf" --valid-head "matpes=$fresh/matpes_challenge.xyz" --epochs 0` in the trainer for energy and stress. Bin edges in the CSV refer to reference **atom** force norm in meV/Å; tails use absolute component errors. Check support counts before interpreting individual elements. The MACE comparisons below use the original 512-frame sets only; the exported cohorts did not cover all new frames.

### Specialist transfer

[All transfer scores](frontier_transfer.csv) · [Calibration sweep](frontier_calibration.csv) · [Early replay dynamics](frontier_early_replay_md.csv)

Copy the `matpes` head and trunk into a family specialist; never average the DFT methods. Median F over three training seeds, **after** adaptation, not zero shot. Li–Na–K–Cl, Mo–Nb–Ta–W and water each use 16 teacher frames, 96 updates and 30/90/30 held-out frames respectively. Their labels are MH-1 `omat_pbe` for the first two and OFF24-medium for water, **not DFT**. The first two STO columns use separate QE PBE sets (60 validation, 96 R1); hot is agreement of the DFT head with 48 withheld teacher frames, not a DFT or melting score. Energy references across methods are not comparable.

| Parent | Salt | Alloy | Water | STO QE | STO R1 | STO hot |
|---|---:|---:|---:|---:|---:|---:|
| Direct MatPES 3, original initialization | 127.06 | 287.99 | 99.25 | 25.95 | 34.70 | 233.52 |
| Direct MatPES 3, aligned | 102.51 | 167.94 | 84.40 | 24.33 | 32.34 | 225.08 |
| Joint 12 | 75.90 | 128.15 | 82.02 | 23.03 | 29.86 | 210.72 |
| Joint 24 | 74.30 | 123.45 | 80.63 | 20.74 | 27.11 | 212.63 |

The 24-epoch parent beat 12 on both QE sets in all three pairs, but median water stress rose from 1.662 to 4.384. The table uses the [original replay schedule](STABILITY_RESULTS.md#exploratory-replay-during-qe-calibration) for STO. On validation frame 0, training seed 42, three velocity starts, the direct aligned specialist reached **0.882 Å O–O** on one ramp. Joint 24 stayed above 1.42 Å. All six 1 fs Verlet runs failed; all six 2MN runs passed the peak criterion.

**STO calibration sweep.** With the joint-24 parent, keep the six-epoch teacher stage fixed and change QE calibration. The two low-weight options use 208 epochs, 3,744 updates, weight 0.0375 on the teacher head and identical QE data. The 48-frame version replays all the hot training frames, not extra validation labels. Changing batch size to keep updates matched changes the stochastic optimization as well. R1 and the hot proxy were inspected in the sweep; these are development scores.

| Replayed hot frames / batch / weight | QE F | R1 F | Hot F | Hot S | Calibration-only train s / process s |
|---|---:|---:|---:|---:|---:|
| 12 / 4 / 0.0375 | 13.91 | 19.18 | 234.14 | 11.498 | 3.03 / 3.45 |
| 12 / 4 / 0.15 | 14.97 | 20.43 | 221.11 | 10.773 | 3.13 / 3.61 |
| 48 / 6 / 0.0375 | 14.77 | 19.93 | 199.91 | 9.674 | 6.64 / 7.19 |

At weight 0.0375 the 12-frame option clears 20 meV/Å on both QE sets in every seed; the 48-frame alternative misses R1 once (20.42) but lowers hot F in every seed. Calibration times exclude the teacher fit, broad pretraining and evaluation of R1/hot. `frontier_calibration.csv` includes the shorter runs and the seed-42 416-epoch control that worsened hot F. Blank scores mean not evaluated.

**None of these three recipes passed all seeds.** In [compressed-pair scans](frontier_compression.csv) using the [fixed midpoint protocol](STABILITY_RESULTS.md#full-potential-scans), the low-weight 12-frame model reversed O–O at 1.2 Å for seed 44. At weight 0.15 there were three inward points across seeds 43–44. With 48 frames, seed 42 was inward at 0.9, 1.0 and 1.2 Å (−26.43 eV/Å at 1.0). All 63 compressed Ti–O points were outward. No force labels were inferred from these scans.

[Small-cell checks](frontier_specialist_md.csv): each model used velocity seed 42; training seed 42 also used velocities 43 and 44. The 12-frame, low-weight seed 43 failed nominal stress parity (1.0943×10⁻⁷ vs 10⁻⁷ eV/Å³). Its dynamics are diagnostic only. At 1 fs, 0/15 Verlet and 15/15 2MN starts met the peak limit. All heating minima exceeded 1.39 Å; heating alone missed the inward-force failures. The two seed-42 12-frame checkpoints passed both sampled compression and numerical checks but **not** small-cell Verlet.

Reproduce from the [teacher and replay commands](STABILITY_RESULTS.md#reproduction) with `z=2`, adding `--k2 5 --lmax-z 8=3 --lmax-z 22=4 --lmax-z 38=2` to both stages. Use the same seed as the joint parent. For the specialist replace the QE-stage command with the following; use `count=12; batch=4` or `count=48; batch=6`. Start from the teacher EMA, **not** from a 26-epoch final. `cfg` below is the original specialist array with those K5 and element settings; omit its `--batch 4` entry.

```bash
"$t" "${cfg[@]}" --batch "$batch" --soap-refresh 10 --train-head "dft=$qe/train.xyz" \
  --train-head "teacher=$hot/melt$count.xyz" --valid-head "dft=$qe/valid.xyz" \
  --head-weight teacher=0.0375 --init-trunk "$out/teacher.loupf" \
  --init-head dft=teacher --init-head teacher=teacher --epochs 208 --eval-every 208 \
  --timing --save-ckpt "$out/final.loupf"
```

### STO: adding compressed training examples

**Prefer the contact-trained 9,517-parameter specialist for further STO experiments, not production MD.** Use the `dft` head. The seed-42 checkpoint starts with `969e6e20651a…`. The broad parent and its held-out results are unchanged. This is a response to a development failure, not a blind test of the original recipe.

| Calibration from the same three teacher fits | Updates | Train s | QE F | R1 F | Hot F | Outward on frame 0 |
|---|---:|---:|---:|---:|---:|---:|
| 12 hot, 208 epochs | 3,744 | 3.03 | 13.91 | 19.18 | 234.14 | 41/42 |
| 12 hot, 243 epochs | 4,374 | 3.61 | 13.61 | 18.88 | 237.11 | 41/42 |
| 12 hot + 12 compressed, 208 epochs | 4,368 | 3.47 | 13.85 | 19.43 | 225.45 | 42/42 |

[Per-seed scores and digests](frontier_contact_scores.csv). Medians; train times exclude label generation and the upstream fits. All six additional fits were below 20 meV/Å on each QE set. Extra updates without contact data gave slightly better ambient QE errors but still produced an inward O–O point at 1.4 Å for seed 44 (−2.29 eV/Å). The contact fit improved hot force agreement for each seed relative to 243 epochs. These are small, correlated samples, not independent estimates of a failure probability.

To reproduce, use `prepare_gate1_data.py sto-contacts` in the [hybrid workflow](../../tools/loup_f_gate1/README.md#hybrid-workflow-stage-a-teacher--stage-b-dft-head) and append `--train-head "teacher=$out/contacts.xyz"` to the 12-frame, 208-epoch command above. Keep the 0.0375 teacher weight; the contact file includes a frame multiplier for effective weight 0.001. The 243-epoch control changes both `--epochs` and `--eval-every` to 243 with no contact file.

- Start with QE training frames 0, 5, …, 55. Move both atoms of the nearest minimum-image O–O pair around its fixed midpoint, cycling through 1.05, 1.30 and 1.55 Å. No validation IDs, cells or geometries matched. Use all 12 new MH-1 `omat_pbe` E/F/S labels, **not** the unperturbed DFT labels. Both MH-1 and a separate MatPES PBE check were outward on all twelve; only MH-1 entered training. These are teacher predictions, not compressed-cell DFT.
- [Full-potential scans](frontier_contact_scan.csv): minimum outward force over three seeds was +11.64 eV/Å for O–O and +7.82 for Ti–O on frame 0. A second check on validation frame 8 (O atoms 2 and 4; 0.85, 1.10, 1.25, 1.45 Å) gave 12/12 outward, minimum +12.21. This was a new compression probe on a known validation structure, not a new composition. No guarantee between points, on other environments or on a regenerated checkpoint.
- [40-atom checks](frontier_contact_md.csv): 6/6 nominal and 0.8 Å probes passed. Five heating ramps stayed above 1.42 Å. All five 10 ps, 1 fs Verlet runs failed the 0.02 meV/atom peak gate; all five 2MN runs passed. **Do not waive the Verlet gate.**
- [5,000-atom trajectories](frontier_contact_sto5k.csv): all five Verlet and one 2MN runs passed. At 0.5 Å skin, 300 K initial, velocity seed 42, three training seeds, median Verlet wall cost **176.66 ns/atom-step** on RTX 4000 Ada. For seed 42, skins 0.1/0.5/1.4 Å gave 3,145/643/1 list builds including initialization. This is a rebuild sensitivity check, not an A/B speedup. It does not establish the A100 target.
- Regenerating the labels reproduced the same geometries and weights, not the same bits (max force difference 3.19×10⁻⁶ eV/Å). A separate seed-42 refit with the regenerated file gave 13.81 / 19.53 on QE / R1. The physics tables refer to the archived checkpoints only.

### Qualification boundary

Use joint 12 for cost-sensitive screens, joint 24 for transfer, and a validated method-specific head rather than assuming a universal energy zero. OMol coverage, full simultaneous-species throughput, phonons, elastic or barrier accuracy, NPT, melting and transport remain unestablished.

### What the dynamics show

**Target-size result:** [5,000-atom STO](frontier_sto5k.csv), 10 ps, 1 fs, 300 K initial. Seven of seven Verlet runs passed: joint 24 (MatPES head) 0.00674–0.00817, 48-frame QE 0.00898–0.01005 and 12-frame QE 0.00902 meV/atom peak. The first two vary velocity seeds 42–44 and the third uses 42, all with **training seed 42**. Median wall costs on RTX 4000 Ada were 173.72, 172.47 and 172.62 ns/atom-step, excluding initialization. Two additional seed-42 2MN runs passed. A cell average over 5,000 atoms can hide local errors; neither this nor a stable ambient trajectory certifies compressed or small cells.

The two original starts are not relaxed crystals. Their DFT component force RMS is 911 and 1,423 meV/Å. [Matched native MACE controls](frontier_reference_md.csv) used the same masses, momenta, positions and 1 fs Verlet steps. MatPES PBE on Si₁₂O₄ and OMAT-0 medium on Cd₄Se₁₂ also heated to 1,897 and 1,785 K, releasing 3.10 and 2.88 eV/cell of potential energy. Both failed the peak gate (0.584 and 0.096 meV/atom). Heating alone is not evidence of numerical energy creation. These comparisons do **not** waive the failures.

[Four additional starts](frontier_lower_force_md.csv) used the two lowest DFT force RMS records with different reduced formulas per dev set, before running the student (8–48 atoms, 3D periodic, nearest distance 1.15–3.5 Å, 6–60 Å³/atom, mass ≥10 u). No equilibration. Three passed Verlet, all four passed 2MN. Na₃AsCl₆ failed Verlet (0.02733); both OMat24 cells moved substantially even on energy-conserving runs.

On STO frame 0, [permutation, wrapped translation, replication and skin checks](frontier_invariance.csv) for the joint-24 MatPES head and 48-frame QE specialist gave maximum force-component changes below 3×10⁻⁶ eV/Å. These were independent neighbor-list builds, not a comparison of dynamic rebuild histories.

### Reproduce joint training

Use the original 131,072/512 splits for each corpus, not the extension. `screen` rows used an experimental trainer based on `0fe3cd9`; `native` rows used `e7db058` before the compact Jacobi optimization. Scores are **final EMA**, never a pooled best substituted for head-specific results. Times repeat across heads, not additive. The trainer prints epoch time to 0.01 ms; `train_s` is that time multiplied by epochs. Checkpoint hashes identify archived runs, not a bitwise reproducibility guarantee.

```bash
t=tools/loup_f_gate1/bin/loup_f_train
"$t" --train-head "matpes=$mat/train131072.xyz" --valid-head "matpes=$mat/valid512.xyz" \
  --train-head "omat24=$oma/train.xyz" --valid-head "omat24=$oma/validation.xyz" \
  --head-weight matpes=1 --head-weight omat24=1 \
  --s1-kind 1 --s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 \
  --basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 \
  --k2 5 --pair-noise 0.1 --epochs 24 --batch 64 --soap-refresh 32 --eval-every 8 \
  --lr 0.003 --lr-final 0.0001 --ema 0.98 --wE 1 --wF 20 --wS 100 --seed 42 --timing \
  --save-ckpt "$out/final.loupf" --save-best "$out/best.loupf"
```

For the cheaper schedule use `--epochs 12 --batch 32 --soap-refresh 10 --eval-every 4 --wS 5`. For the expanded training and separate composition challenges, point `raw` at the pinned PBE parquet files, `omat_raw` at the OMat24 cache and `fresh` at a new directory. Use Python 3.12, NumPy 2.5.5, ASE 3.30.0, PyArrow 26.0.1 and LMDB 3.0.0 for the original byte pins:

```bash
python3 tools/loup_f_gate1/prepare_frontier.py --matpes128k "$mat" --omat24-128k "$oma" \
  --raw-dir "$raw" --omat-raw-dir "$omat_raw" --outdir "$fresh"
```

## Harder OMat24 training geometries

`robust` is a continuation of joint 24, **not** a new architecture or an ensemble. Starting from each final checkpoint (42–44), run four epochs of native blocked SOAP, 16,384 updates, with the original MatPES set. The matched `control` continues on unchanged OMat24. `robust` replaces 26,090 of 131,072 OMat24 geometries with siblings from TRAIN, matched by exact parent, prototype and species inventory. Select a sibling by its largest reference atom norm $v$ in [8,150] eV/Å, subject to the geometric and label guards in [prepare_tail.py](../../tools/loup_f_gate1/prepare_tail.py). Of the replacements, 21,768 increase $v$. Apply frame weight $\min(1,(35/v)^{1.5})$ to replacements only; 2,126 were attenuated. No force clipping or new teacher.

[Matched fit ledger](qualification_tail_fits.csv): median training cost 3.944 s/epoch robust vs 3.940 s control on idle RTX 4000 Ada, excluding data preparation and evaluation. Seed 42 robust EMA `ff4b3aecb4a5…`. The earlier 2,048-frame challenges became **development** data for this experiment. [Per-seed scores](qualification_tail_dev.csv), [worst elements](qualification_tail_dev_elements.csv) and [deletion analysis](qualification_tail_dev_paired.csv): OMat24 median force RMSE 358.05 → 343.85, vs 356.45 control. The replacement-only ablation reached 343.03; do not credit attenuation separately. MatPES dev512 stress RMSE **worsened**, 32.22 → 34.77 meV/Å³ (32.74 control).

**Fresh formula evaluation.** Freeze all nine checkpoints before scoring the next 4,096 OMat24 and remaining 364 MatPES eligible validation parents. One frame and one distinct reduced formula per parent, disjoint across these two panels and from the original training, expansion, dev and challenge sets. No E/F/S selection on these panels. The [full scores](qualification_fresh.csv) include tails, sign bias and all seeds. Force units below are meV/Å per Cartesian component, pooling squared errors over atoms and the three fixed fits, never averaging predictions.

| Fresh panel / atom mask | Atoms | Joint 24 | Control | Robust | Robust − control, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| OMat24 all | 56,409 | 337.59 | 336.72 | 325.79 | −23.08 to −2.44 |
| Rare | 13,593 | 390.41 | 388.98 | 383.64 | −10.32 to −2.09 |
| High force | 12,479 | 545.68 | 545.00 | 514.14 | −60.91 to −7.51 |
| Rare and high | 3,234 | 594.76 | 592.63 | 577.95 | −27.86 to −6.01 |
| All atoms of frames with max norm ≤50 | 56,087 | 304.73 | 303.48 | 300.64 | −4.32 to −1.65 |
| MatPES all | 5,892 | 352.22 | 351.97 | 352.45 | +0.13 to +1.17 |

Rare means an atom has at least one co-occurring species with <100 original same-head training structures containing the pair (unary: element count). High means reference atom norm ≥5 eV/Å. [Paired parent bootstrap](qualification_fresh_paired.csv): 10,000 resamples of contributing parents shared across fits, RNG 20261216, percentile intervals conditional on these seeds, blank below ten parents. The ceiling row is a sensitivity analysis, not the headline. Only 2,012/4,096 parents improved over control despite lower pooled OMat24 RMSE. [Element breakdown](qualification_fresh_elements.csv): Ni improved 803.83 → 709.67 but Sn regressed 224.91 → 230.59. No general MatPES gain.

### Reproduce the continuation and holdouts

Run the previous preparation command first, then use a **different** directory for `reserve`. For the scored reserve, replacement and prototype serializations use the [workstation environment](qualification_proto_inputs.csv) (Python 3.10.12, NumPy 2.2.6, ASE 3.27.0, PyArrow 25.0.1, LMDB 3.0.0). Both environments selected identical offsets in identical order (`.rows` SHA256 MatPES `a92aba69387c75ec4949c373c2b0aebc3fbd7c0d29dbde04e341280c51a029e2`, OMat24 `652a0a483bd8f03ffa5c8e9d0f2aa5c9c7f91d1748608b796dab526b7e613858`). Header and force labels matched exactly; periodic wrapping changed coordinate bytes by at most 1.42×10⁻⁸ Å modulo lattice translations. Keep each panel with its own manifest.

```bash
g=tools/loup_f_gate1
python3 "$g/prepare_frontier.py" --matpes128k "$mat" --omat24-128k "$oma" \
  --raw-dir "$raw" --omat-raw-dir "$omat_raw" --reserve-from "$fresh" --outdir "$reserve"
python3 "$g/prepare_tail.py" --omat24-128k "$oma" --raw-dir "$omat_raw" \
  --raw-dir "$omat32_raw" --recipe robust --outdir "$hard"
# Repeat per seed with parent=matching joint final. Control: replace $hard/train.xyz with $oma/train.xyz.
"$t" --load-ckpt "$parent" --train-head "matpes=$mat/train131072.xyz" --train-head "omat24=$hard/train.xyz" \
  --valid-head "matpes=$mat/valid512.xyz" --valid-head "omat24=$oma/validation.xyz" \
  --epochs 4 --batch 64 --soap-refresh 32 --eval-every 4 --lr .0006 --lr-final .00004 \
  --ema .98 --wE 1 --wF 20 --wS 100 --seed "$seed" --timing --save-ckpt "$dest"
```

For either panel, use [score_tail.py](../../tools/loup_f_gate1/score_tail.py) with the locked checkpoints, native `loup_f_train` valid-head E/F/S logs and `loup_f_forces` dumps as described in its header. Each record must match frame, atom, Z and reference force; the native and reconstructed force RMSE must agree within 0.006 meV/Å. New fits need a new lock.

## Fixed element experts

**The first-layer split is a small but reproducible gain on new OMat24 compositions. It does not fix extrapolation.** Test the split against an equal-update continuation, not against the shorter-trained parent alone. In all three fits the ordinary K5 residual branch already uses one 16-unit expert selected by the central atom's element. In the new arm, the 55-input **first** matrix also specializes: 48 common columns and 16 of its own for each of 83 elements. Each atom still evaluates 64 columns, with no learned gate or mixture weights. LOUPFV5 stores 294,237 parameters versus 222,077 for V4. This is not the proposed overlapping 64-of-128 selection.

**Matched training.** [Six final checkpoints, training hashes and epoch-zero parity](expert_fits.csv), native trainer `95f9710`. For each seed 42–44 start from the matching robust EMA. Refit the per-head energy references identically, copy the standardization and scale, and clone the final 16 shared columns into all element blocks for the private arm. Epoch-zero E/F/S matched between arms at printed precision. Both see the same training data, 32,768 blocked SOAP updates and no new teacher. Compare the final EMA only. Median train-only seconds/epoch on idle RTX 4000 Ada: 3.960 shared, 4.032 private. These are fit costs, not a paired inference benchmark.

```bash
# Use the robust recipe's paths above. For each seed set parent to its robust final.
for w in 0 16; do
  "$t" --init-trunk "$parent" --private-width "$w" \
    --train-head "matpes=$mat/train131072.xyz" --train-head "omat24=$hard/train.xyz" \
    --valid-head "matpes=$mat/valid512.xyz" --valid-head "omat24=$oma/validation.xyz" \
    --s1-kind 1 --s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 \
    --basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 \
    --k2 5 --epochs 8 --batch 64 --soap-refresh 32 --eval-every 4 --lr .0006 \
    --lr-final .00004 --ema .98 --wE 1 --wF 20 --wS 100 --seed "$seed" --timing \
    --save-ckpt "$out/w$w-s$seed.loupf"
done
```

**New formulas.** Freeze all nine checkpoints before scoring. [Raw IDs, zero-based source rows and per-frame RMSE](expert_formulas.csv) in evaluation order. No duplicated or previously used reduced formulas, IDs or parents across the two panels against a history of 181,181 formulas. No official tests, no selection on label magnitude or model error. [MatPES PBE](https://arxiv.org/abs/2503.04070): 2,012 unused native train and 36 validation frames. Previous training screens condition what is left: just 1,058 eligible formulas up to 32 atoms. The other 990 have 33–42 atoms. [OMat24](https://arxiv.org/abs/2410.12771): corrected rattled-subsample validation, 10–32 atoms. [Panel composition](expert_distribution.csv). These are not standard leaderboard splits.

Pooled per-component force RMSE (meV/Å) across three fixed seeds, **not** ensemble predictions. Rare and high as above. [Paired formula bootstrap](expert_paired.csv) uses the same 10,000-draw protocol; intervals below are for private minus shared and do not estimate variation from retraining. [All masks, seeds and reused development panels](expert_force.csv) · [Per-element scores](expert_elements.csv) · [Native E/F/S, force bias and digests](expert_native.csv).

| Panel | Atoms | Robust parent | Shared | Private | Δ, 95% interval |
|---|---:|---:|---:|---:|---:|
| OMat24 | 28,026 | 314.43 | 312.76 | 311.27 | −1.94 to −1.05 |
| Rare | 6,881 | 383.55 | 381.84 | 379.46 | −3.19 to −1.63 |
| High force | 6,270 | 463.28 | 461.27 | 458.56 | −4.02 to −1.46 |
| Rare and high | 1,699 | 549.81 | 547.58 | 543.05 | −6.62 to −2.55 |
| MatPES | 40,673 | 331.82 | 334.44 | 335.95 | −3.00 to +6.55 |
| Rare | 12,032 | 226.98 | 226.02 | 224.60 | −2.06 to −0.78 |

Private lowered OMat24 RMSE for each seed and squared error for 1,417/2,048 formulas. On MatPES, MAE improved 140.32 → 139.50 but RMSE was unresolved. At ≤32 sites RMSE fell 426.26 → 418.77; in the larger stratum it rose 320.08 → 323.19. **Keep the extremes in the result.** Sixteen MatPES frames with peak force above 50 eV/Å contribute 53.97% of private squared error. The other 2,032 give 230.22 → 229.18. Frame 1101 alone contributes 23.42%: the worst atom is Li with an O neighbor at 0.998 Å. Force projected toward O is −38.13 eV/Å in DFT versus −72.56, −41.91, −58.90 in the private fits. Omitting that one frame reverses the overall delta from +1.52 to −1.20. This is a sensitivity analysis, not a corrected score.

**Previously examined prototype panels.** [Native scores](expert_prototype_native.csv) · [per-frame losses](expert_prototype_frames.csv) · [paired structure intervals](expert_prototype_paired.csv). Shared → private RMSE: 226.23 → 225.88 on 98 MatPES parents and 3,080.56 → 3,065.53 on 151 OMat24 parents. Both intervals include zero. On the 80 OMat24 parents below the 50 eV/Å frame ceiling, 663.16 → 661.34 is still worse in point estimate than the robust parent's 655.30. The 16-parent strict OMat24 subset favors private (2,429.91 → 2,306.23); too small to override the full comparison.

**Zero-shot molecules.** On the [same rMD17 diagnostic](#molecule-disjoint-evaluation), [median over three seeds](expert_molecules.csv) fell from 414.07 to 411.74 (MatPES head) and 439.14 to 434.78 (OMat24). Both heads got worse at seed 43. The paired median changes were only −1.61 and −0.68, respectively; ten correlated molecule series are not evidence of molecular coverage.

**Where to get more hard labels?** [MatPES TRAIN-only donor census](expert_siblings.csv). Exclude held-out parents/formulas, require PBE, finite E/F/S, minimum distance 0.7 Å, volume ≥2 Å³/atom, minimum cell height 1 Å, an unused ID and a peak atom force of 8–150 eV/Å above that of an existing frame. At ≤32 sites there are only 309 possible one-to-one swaps matching both MP parent and formula when excluding prior training expansions, or 669 allowing historical training IDs. This cannot reproduce the 26,090-swap OMat24 intervention. Test targeted, method-matched training geometries against a replay-only control, not a larger router alone. Retire the new formulas as development data for any change prompted by their errors.

**Routing and dynamics.** All [26 numerical probes](expert_checks.csv) passed FP64 parity, energy finite differences and O(3), including real short contacts from both panels, 0.8 Å compression and seed-42 eager checks. Maximum absolute signed force discrepancy 1.41 × 10⁻⁶ eV/Å or less. This checks differentiation, **not** short-range DFT accuracy. In the private seed-42 EMA all 83 blocks differed. In a 32 Å box, combining separated SiO₂ and C₂H fragments in either order preserved forces at printed precision. Zeroing only the Si private block changed SiO₂ forces by up to 1.16 eV/Å and left C₂H unchanged.

[18 trajectories](expert_nve.csv) on SrTiO₃, `matpes` head, 300 K initial, velocity seed 42, skin 0.5 Å, 10 ps at 1 fs, 0.02 meV/atom **peak** limit. Both arms passed 3/3 with Verlet at 5,000 atoms. At 40 atoms, shared passed 3/3; private passed **2/3** (seed 42 peaked at 0.02428). The separate 4MN check passed all six 40-atom starts at the same timestep, but costs five new force evaluations per step. It does not erase the Verlet failure. No universal stability or inference-speed claim.

## Hard MatPES geometries and an overlapping element bank

**Keep the shared default.** The extra TRAIN geometries improved sub-ångström errors. The bank helped on the enriched OMat24 panel, not reliably on general compositions or rare high-force chemistry. Neither intervention passed all physics gates.

### Matched continuations

Use the [fixed-expert recipe](#fixed-element-experts) above, not V5 as the starting point. `parent` is the robust EMA; `shared` is its unchanged eight-epoch continuation. For `coverage` and `bank`, replace **only** the MatPES train file with the output of:

```bash
python tools/loup_f_gate1/prepare_matpes_contacts.py \
  --train "$mat/train131072.xyz" --raw-dir "$raw_matpes_pbe" --outdir "$contacts"
```

Use `--train-head "matpes=$contacts/train.xyz"` and replace `--private-width "$w"` with `--overlap-bank 0` or `--overlap-bank 1` respectively, saving to distinct paths. [Six fits](overlap_fits.csv), seeds 42–44: the two new arms start independently from the same robust EMA per seed with refitted energy references, identical epoch-zero E/F/S at printed precision, unchanged robust OMat24, 262,144 frames, 32,768 updates, no teacher and no best-epoch selection. Coverage used the original shared executable, bank used `dd584de`. V5 on the old mix is **not** a matched bank control.

[309 TRAIN replacements](overlap_donors.csv) across 290 parents, out of 131,072 MatPES frames. Use the strict donor census above, preserve first occurrences of species, maximize the number of replacements, then exact atom inventories (300), then total increase in peak atom force. No new parent or reduced formula; 130,763 frames byte-identical. Downweight only the incoming frames by `min(1,(35/peak)^1.5)` (132 affected), preserving every DFT label. This tests selection **and** weighting together. Among replaced frames only, median minimum distance fell from 1.876 to 1.296 Å; 281 got closer. Frames with any distinct-site pair below 1 Å rose from 19 to 53; those with a non-H/non-H pair below 1 Å rose from zero to 42.

[Bank training and transfer](../../tools/loup_f_gate1/README.md): 225,597 instead of 222,077 parameters, 64 active first-layer columns either way. [Masks](overlap_routes.csv) are hex bytes in eight groups of eight. Each bit selects an entire block from its twin matrix. Distinct masks among the 83 elements: 65/70/69. Mean shared columns per unordered element pair: 32.23/31.81/32.45. Pearson correlations across seeds of the 3,403 pairwise overlap counts were −0.016, −0.010 and +0.011. Do not interpret these fits as a reproducible chemical taxonomy. Median train-only seconds/epoch on idle RTX 4000 Ada: 3.875 coverage, 3.906 bank plus 3.313 s **once** for calibration. Not a paired inference benchmark.

### Fresh compositions, not a leaderboard split

The previous 4,096 formulas are now `dev`. There, coverage cut MatPES pooled F RMSE from 334.44 to 303.55 meV/Å and sub-Å RMSE from 1,330.55 to 1,001.72. On the prior strict prototype subsets the shared → coverage → bank scores were 258.19 → 259.33 → 259.95 (59 MatPES parents) and 2,429.91 → 2,450.14 → 2,478.36 (16 OMat24 parents). These are diagnostic panels, not new independent tests.

[Fresh source rows and per-frame scores](overlap_formulas.csv), [distribution](overlap_distribution.csv). Freeze the panels without predictions, then seal all 12 checkpoints before scoring. No repeated reduced formula, parent or ID within or across heads or against indexed history (185,278 formulas). Use unused MatPES PBE train/validation and corrected OMat24 rattled-subsample validation, never official tests. General: take 1,024 formulas per corpus by SHA-256 of `loup-f-overlap-eval-v1:` + formula, breaking member ties by the same hash of the ID. No force-magnitude screen. Contact: among the remaining frames with peak ≤150 eV/Å, cycle through shortest pair below 1 Å, lowest ratio ≤0.80 and highest peak ≥8 eV/Å until 1,024 formulas or exhaustion. History and geometry requirements condition both samples: all selected MatPES cells have 33–42 atoms; OMat24 has 10–32. Do not pool these strata to estimate population performance or reuse them as a blind test.

Force RMSE, meV/Å per Cartesian component, pooled over **errors**, not predictions, of the three final EMAs. Last column isolates the bank on identical training data. Brackets: pointwise 95% paired percentile intervals, 10,000 resamples of contributing formulas at fixed seeds; no multiplicity correction.

| Fresh stratum / atom subset | Frames | Shared | Coverage | Bank | Bank − coverage |
|---|---:|---:|---:|---:|---:|
| MatPES general | 1,024 | 692.76 | 685.50 | 693.14 | +7.64 [0.47, 13.03] |
| MatPES contact | 590 | 583.42 | 579.91 | 578.20 | −1.71 [−5.55, 2.18] |
| MatPES contact, below 1 Å | 183 | 420.22 | 387.59 | 389.44 | +1.86 [−7.15, 15.81] |
| OMat24 general | 1,024 | 309.16 | 310.00 | 309.29 | −0.71 [−2.11, 0.21] |
| OMat24 general, rare and high | 251 | 526.25 | 531.48 | 531.62 | +0.14 [−1.84, 2.52] |
| OMat24 contact | 1,024 | 853.53 | 845.50 | 837.66 | −7.84 [−13.62, −2.19] |
| OMat24 contact, below 1 Å | 214 | 1,430.96 | 1,406.94 | 1,394.41 | −12.53 [−27.45, 2.40] |
| OMat24 contact, rare and high | 468 | 1,315.79 | 1,302.76 | 1,303.84 | +1.08 [−6.03, 8.67] |

- **Isolate coverage first.** On sub-Å atoms in the contact strata it beat shared in all three seeds for both heads. Pooled differences: MatPES −32.63 [−62.81, −2.54], OMat24 −24.03 [−44.27, −3.78]. For the wider `short` definition, both coverage-only intervals include zero. On OMat24 `short`, the bank added −10.67 [−18.47, −2.89]; this is not a uniform win across seeds.
- **Contact composition matters.** Post-hoc split `lt1A_heavy` includes either endpoint of any non-H/non-H pair below 1 Å, not just the shortest pair in each frame. `lt1A_H_only` is the remaining sub-Å atoms. Of 1,759 sub-Å MatPES contact atoms only 16 in four formulas belong to the former. On OMat24, 56 such atoms in 28 formulas scored 3,382.40 → 3,295.14 → 3,243.46, while the other 460 scored 950.87 → 947.95 → 948.88. These errors remain large. A close bond is not necessarily a collision.
- **Keep extreme frames visible.** One general MatPES cell, `mp-1100893` (Mn₁₁S₂₀Y₆, peak 213.69 eV/Å), accounts for 74.6% of bank squared error. The 1,019 general cells with peak ≤50 score 246.82 → 245.92 → 245.79. This diagnostic is not the headline result.
- [Force scores by seed](overlap_force.csv), [paired changes](overlap_paired.csv), [elements](overlap_elements.csv), [native E/F/S and hashes](overlap_native.csv). `short` means a distinct-site minimum-image distance <1 Å **or** distance divided by summed [ASE covalent radii](https://doi.org/10.1039/B801115J) ≤0.80. `rare` means minimum same-head training pair count <100, `high` means reference atom norm ≥5 eV/Å. `frame_*` uses whole cells. Bootstrap unit is parent for the prototype panel; omit intervals below ten units. Native head totals include both strata on the fresh panel.

### Deployment gates

[26 numerical checks](overlap_checks.csv). Bank 13/13 passed, including 0.8 Å compression, real short contacts from both corpora, FP64 comparison, finite differences and O(3). Coverage 12/13: seed 43 nominal stress reached 1.0997 × 10⁻⁷ against 1.0826 × 10⁻⁷ eV/Å³; the subsequent FD status includes the previous failure. No tolerance changes. On bank seed 42, combining separated SiO₂ and C₂H in either order preserved forces at printed precision. Flipping only the Si mask changed SiO₂ forces by up to 0.24638 eV/Å and did not change C₂H. V6 transfer to a reordered four-element vocabulary and resume preserved masks by Z.

[18 trajectories](overlap_nve.csv) under the same 10 ps, 1 fs, 300 K SrTiO₃ protocol as above. At 5,000 atoms Verlet passed all six. At 40 atoms, coverage passed 2/3 (seed 42: 0.02255 meV/atom); bank passed **1/3** (42: 0.02062, 44: 0.02114) at the unchanged 0.02 peak limit. Separate 4MN checks passed all six at 1 fs. They do not qualify the one-force Verlet path. No new A100 timing or inference-speed claim.

## Compressed non-H coverage, representation and capacity

### Matched DFT training sets

[OMat24 241018 rattled TRAIN](https://arxiv.org/abs/2410.12771), 93 pinned
shards, 741,030 source rows. Start with the **geometries**, not the
checkpoint, from `robust`. Match unused static siblings by exact parent,
prototype label and elemental inventory, allowing a different sampling
temperature. Require periodic E/F/S, minimum distance 0.75 Å, volume
3–120 Å³/atom, lattice heights ≥1 Å, energy −30 to 5 eV/atom, maximum
absolute stress ≤2 eV/Å³ and peak atom force 8–150 eV/Å. No teacher.
The 38,367 incoming IDs and geometries had zero matches against 148
distinct historical XYZ files (1,602,069 records) and 72 pilot offsets.
Geometry checks use wrapped coordinates rounded to four decimals and
species-labelled minimum-image distances and volume at 10⁻⁶ resolution,
not full structural equivalence.

Protect all 34,384 frames with peak <5, all 3,570 with peak ≥35,
every existing sub-Å non-H contact, one high-force example per compressed
non-H pair type and one per rare high-force element. At each remaining
slot require no decrease in atom counts for high, rare-high, compressed
non-H, compressed non-H high, sub-Å, sub-Å non-H and sub-Å non-H high.
Require a strict increase for at least one of the three high-force
intersections. Rank lexicographically by sub-Å non-H high, sub-Å non-H,
compressed non-H high, rare high, high, compressed non-H, frame weight,
peak and source ID. Retain the robust weight rule for replacements only;
815 new rows have weight below one. This tests a changed mix at fixed
size, not a pure reweighting or a larger training set.

[Counts](capacity_training.csv) · [independent endpoint audit](capacity_endpoints.csv) · [pair types](capacity_pairs.csv).
Count atoms once per mask, not once per incident pair. High means DFT
force norm ≥5 eV/Å. Heavy means either endpoint of a distinct-site
non-H/non-H pair with periodic distance <1 Å or ≤0.80 times summed
[ASE covalent radii](https://doi.org/10.1039/B801115J). Rare means an
element pair present in fewer than 100 original same-head training
frames; composition and therefore those support counts are unchanged.
`rare_high` tests any co-occurring species. `heavy_rare_high` requires
the **compressed pair itself** to be rare, not a third element in the cell.

| OMat24 TRAIN | Control | Targeted |
|---|---:|---:|
| Frames / atoms | 131,072 / 1,799,799 | 131,072 / 1,799,799 |
| Rare high-force atoms | 80,058 | 102,618 |
| Compressed non-H high-force atoms | 345,246 | 455,120 |
| Of those, rare compressed pair | 34,340 | 46,191 |
| Non-H sub-Å high-force atoms | 148 | 274 |
| Rare compressed high-force pair types | 963 | 980 |

Among the 980 rare pair types with a high-force compressed endpoint,
776 gained endpoints and 55 lost some. Counts by pair can overlap
when an atom touches several species. No entire existing type disappeared.
The intervention mainly adds examples of known chemistry, not new species.

### Reproduce the four fits

The [source map](capacity_donors.csv) uses zero-based slots in the
original OMat24 128k file, native LMDB keys and explicit TRAIN shard
names. Use `contact_key` and its shard if present; otherwise use
`robust_key` on the original shard. This replaces 56,690 original
slots, including 7,767 where a new sibling superseded a robust one.
The other 92,705 frames relative to robust are byte-identical.
Both TRAIN files were reconstructed byte-for-byte. Use the same
`$contacts/train.xyz` MatPES split as the preceding experiment.

```bash
g=tools/loup_f_gate1
python3 "$g/prepare_tail.py" --omat24-128k "$oma" --raw-dir "$omat_raw" \
  --raw-dir "$omat32_raw" --recipe contacts --outdir "$targeted"
# $hard/train.xyz = prior --recipe robust output. Use a fresh $out directory.
for seed in 42 43 44; do
  for arm in control hard rich wide; do
    oma_train=$targeted/train.xyz; width=16; extra=()
    case $arm in
      control) oma_train=$hard/train.xyz ;;
      rich) extra=(--extra-gaunt 1) ;;
      wide) width=32 ;;
    esac
    "$g/bin/loup_f_train" --train-head "matpes=$contacts/train.xyz" --valid-head "matpes=$mat/valid512.xyz" \
      --train-head "omat24=$oma_train" --valid-head "omat24=$oma/validation.xyz" \
      --head-weight matpes=1 --head-weight omat24=1 --s1-kind 1 --s1-regime 1 --p-dim 14 --sw-mode 2 \
      --coll 0 --tail-k 0 --tail-rc 5.5 --basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 \
      --H1 64 --H-exp "$width" --k2 5 "${extra[@]}" --epochs 24 --batch 64 --eval-every 8 \
      --lr .003 --lr-final .0001 --ema 0.98 --wE 1 --wF 20 --wS 100 --seed "$seed" \
      --soap-refresh 32 --pair-noise 0.1 --timing --save-ckpt "$out/$arm-$seed.loupf"
  done
done
```

All four train from scratch, 98,304 blocked SOAP updates per fit.
Compare the final EMA only. `control` → `hard` isolates the OMat24
intervention. `hard` → `rich` changes the [local representation](ARCHITECTURE.md)
from 55 to 64 invariants at fixed hidden width. `hard` → `wide`
changes only the dense residual width from 16 to 32. The 64-unit shared
first layer, 83 elements, P14 packet and cutoffs are fixed. No arm uses
private columns or the overlap bank. Equal updates do not imply equal
wall time, identical parameter initialization across shapes or equal
convergence. This tests readout capacity at one budget, not every possible
way to enlarge the network.

### Fit and capacity diagnosis

[Twelve final EMAs](capacity_fits.csv) · [learning curves](capacity_learning.csv).
Medians over seeds. Idle RTX 4000 Ada, one seed per workstation,
staggered arm order. Native FP32 training time only, excluding evaluation
and data preparation. These are fit costs, not paired MD timings.

| Arm | Parameters | s/epoch | Train F | Dev F | Dev E | Dev stress |
|---|---:|---:|---:|---:|---:|---:|
| Control | 222,077 | 3.913 | 264.36 | 309.33 | 156.78 | 22.442 |
| Hard | 222,077 | 3.945 | 269.43 | 306.34 | 150.24 | 25.328 |
| Rich | 222,653 | 3.955 | 271.26 | 313.20 | 163.60 | 30.512 |
| Wide | 309,725 | 4.248 | 266.37 | 310.94 | 155.61 | 32.784 |

Train and dev columns are RMSE over both heads in meV/Å, meV/atom
and meV/Å³ respectively. The 1,024 dev structures are shared. Do not
compare train error across different data mixes. At epoch 24, `wide`
lowered train force error versus `hard` in **all three** fits (−2.04,
−6.20, −2.39) but changed dev F by −1.68, +6.81, +5.02. At epoch 16
the corresponding median train errors were still 279.17 and 279.77.
Extra readout capacity helps fit the data; this is not evidence that
the base model has saturated or that the extra capacity transfers.

### Held-out chemistry

[Source offsets](capacity_records.csv) · [panel composition](capacity_distribution.csv).
Use the same [MatPES](https://arxiv.org/abs/2503.04070) revision
`d989f232ca2cf792b2aecdfa5d0086a81bc71f20` (TRAIN and validation) and
OMat24 validation shards. No official tests. The 3,076 DFT structures
share **no ID, parent or reduced formula** with one another or the indexed
history (437,517 IDs, 237,436 parents, 188,940 formulas including the
previous 3,662, now development). This is not a new prototype split.
Retire these formulas from future blind evaluation.

1. Periodic cells, finite E/F/S, minimum lattice height 1 Å, elements in
   both heads. Take 1,024 formulas per head before targeting either head,
   MatPES first. Sort by SHA-256 of `loup-f-capacity-eval-v1:` + reduced
   formula, then by the same hash of ID and finally source offset.
   Formula order is alphabetical by symbol with explicit unit counts.
   No E/F/S magnitude screens here. This `general` sample is conditional
   on geometry and remaining history, not an IID public benchmark.
2. Select `contact` from the remainder up to 150 eV/Å peak. Cycle
   through queues for sub-Å non-H high, compressed non-H high on a rare
   atom, compressed non-H high and rare high. Most qualifying atoms
   first, then the same hash ordering. This deliberately uses labels.
   Do **not** pool it with general to claim population accuracy.
   `heavy_high_rare_atom` is the loose intersection used for selection;
   `heavy_rare_high` in the force scores is the stricter pair-local test.
3. OMat24 yielded 1,024 targeted formulas but **no** eligible sub-Å
   non-H pair in either stratum. MatPES general spans 33–42 atoms; one
   frame contributes all eight sub-Å non-H endpoints. Only four MatPES
   targeted formulas remained, none with compressed non-H contacts.
   Neither panel supports a fresh sub-Å conclusion.

### Does the extra coverage transfer?

Freeze all twelve checkpoint hashes before scoring. [Native E/F/S and
force-dump hashes](capacity_native.csv) cover 72 evaluations (four arms,
three seeds, two heads, three panels). Native F and reconstruction from
aligned per-atom forces agree within 0.006 meV/Å. Native E/S are for
the combined files, not the general stratum alone. Force scores below
pool **losses**, not predictions, over three fixed seeds, atoms and
Cartesian components, in meV/Å. [Seed scores and signed errors](capacity_force.csv)
· [paired differences](capacity_paired.csv) · [frame errors](capacity_frames.csv).
95% percentile intervals resample contributing formulas together across
all fits (parents on the prototype challenge), 10,000 draws, RNG
20261216. Stratify combined panels by selection stratum. No interval
below ten units, no seed resampling or multiple-comparison correction.

| Fresh panel and subset | Atoms | Control | Hard | Rich | Wide | Hard − control 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| OMat24 general, RMSE | 14,119 | 304.88 | 305.13 | 307.66 | 306.22 | −2.29 to +2.80 |
| OMat24 general, rare compressed high RMSE | 379 | 543.33 | 528.25 | 536.79 | 550.30 | −30.83 to +1.21 |
| OMat24 contact, RMSE | 18,528 | 481.99 | 476.90 | 477.14 | 478.95 | −12.69 to +1.73 |
| ↳ compressed non-H high RMSE | 10,771 | 542.48 | 533.80 | 533.83 | 538.54 | −19.69 to +1.27 |
| ↳ rare compressed high RMSE | 3,968 | 636.65 | 625.75 | 626.57 | 629.16 | −33.36 to +8.97 |
| ↳ rare compressed high **MAE** | 3,968 | 433.95 | **425.70** | 429.67 | 428.71 | **−14.38 to −2.01** |
| MatPES general, RMSE | 36,997 | 294.45 | 276.73 | 272.18 | 265.64 | −42.96 to +4.26 |
| ↳ excluding the one peak >50 frame | 36,964 | **213.34** | 216.27 | 216.75 | 215.89 | **+1.21 to +4.71** |
| ↳ atom norm <0.5 eV/Å | 31,331 | **183.27** | 186.58 | 187.19 | 187.11 | **+1.39 to +5.29** |

- `hard` reduced OMat24 contact MAE (324.86 → 320.93, difference
  −6.00 to −1.87) and improved squared error on 600/1,024 formulas.
  On the stricter rare-pair subset, MAE improved in every seed; RMSE
  improved in two of three. The interval for RMSE includes zero.
  The nearest-rank 99th percentile of **frame RMSE** rose from 1,116.64
  to 1,165.23. Do not equate lower MAE with eliminating extreme errors.
- [Post-hoc exposure](capacity_exposure.csv): of 3,968 targeted rare
  endpoints, 3,861 touched at least one pair type with more high-force
  training endpoints. Their RMSE changed 623.29 → 605.14 (−40.71 to
  +0.47). Among 96 with prior examples but no increase, 839.63 → 980.43.
  Eleven from four formulas had no compressed high-force training example
  for any qualifying pair in either split. This is a descriptive partition,
  not a randomized treatment. [Element scores](capacity_elements.csv) and
  [intervals](capacity_elements_paired.csv) also show heterogeneity:
  targeted Hf improved 465.7 → 436.3, F regressed 557.1 → 595.6.
- MatPES general contains one 33-atom Ba₂C₁₂CuO₁₈ cell with 150.71 eV/Å
  peak. Removing it reverses the apparent advantage of targeted training.
  General MatPES MAE increased 132.95 → 134.54 (+0.36 to +2.74).
  Neither extra invariants nor width recovered the low-force loss.
- Development only: 56 OMat24 sub-Å non-H endpoints from 28 earlier
  contact formulas scored 2,977.37 / 2,412.40 / 2,066.43 / 2,330.25 RMSE
  in table order. `rich` minus `hard` spans −843.44 to +167.38.
  This is a reason to collect independent labels, not to promote `rich`.
- On the reused structural challenge below, 98 MatPES parents scored
  231.20 / 228.51 / 225.37 / 220.94 and 151 OMat24 parents scored
  2,724.15 / 2,758.64 / 2,788.73 / 3,008.69. OMat24 strict subset
  (16 parents): 2,431.08 / 2,255.76 / 2,295.84 / 2,255.03.
  Intervals include zero for the data, width and representation contrasts.
  No new prototype-disjointness claim.

**Decision:** keep the shared 55×64×16 default and the overlapping bank
experimental. The targeted mix is useful for contact MAE but not a general
replacement. The larger dense readout (+39.5% parameters, +7.7% median
training time) and nine extra contractions (+0.26% parameters) did not
produce a reliable rare-contact advantage over `hard`. Prioritize an
anchored mix of low-force frames and new high-force pair families before
further width scaling.

### Numerical and dynamics gates

[52 numerical checks](capacity_checks.csv): nominal and 0.8 Å SrTiO₃,
both close-contact DFT heads and seed-42 eager checks. Both O(3)
transforms passed throughout. Maximum absolute mean signed force error
against FP64 was 2.69×10⁻⁶ eV/Å. **51/52 passed**: `wide` seed 44 at
0.8 Å failed stress parity (2.309×10⁻⁷ vs limit 1.747×10⁻⁷ eV/Å³).
The FD line inherits the parity failure in [check.cuh](../../tools/loup_f_md/check.cuh);
the separate measured force and strain residuals satisfied their own
bounds in all 52. The rejected check still counts as a failure.

[36 trajectories](capacity_nve.csv): MatPES SrTiO₃, 10 ps, **1 fs**,
300 K, velocity seed 42. The 0.02 meV/atom peak excursion gate is unchanged.

| Arm | 40-atom Verlet passes | Peak by fit seed 42 / 43 / 44 (meV/atom) |
|---|---:|---|
| Control | 3/3 | 0.018056 / 0.018987 / 0.017676 |
| Hard | 3/3 | 0.017647 / 0.019860 / 0.019211 |
| Rich | 1/3 | **0.020598** / 0.017548 / **0.020181** |
| Wide | 2/3 | 0.019483 / 0.018383 / **0.020015** |

All 12 passed 5,000-atom Verlet (worst 0.007668) and 40-atom 4MN
(worst 0.000621). The latter uses five fresh forces per step and does
not rescue Verlet. These checks cover one material and one velocity
seed, not general stability. No new A100 timing.

## Append-only data and environment-dependent pair interactions

### Which examples were new?

Keep **every byte** of both 131,072-frame controls (MatPES after contact
substitutions, OMat24 robust, **not** the harder replacement variant).
Append real periodic DFT, with no model or teacher selection:

- [OMat24 TRAIN](context_omat24.csv): 741,030 records in 93 shards yielded
  just 2,225 eligible unexposed reduced formulas. Pick one geometry per new
  formula **and** parent. 1,536 have peak atom norm 8–50 eV/Å or are one of
  seven non-H sub-Å exceptions up to 150. Favor compressed high-force
  environments, rare chemistry and new prototype stems, allocating scarce
  families first. Add 512 below 5 eV/Å; weight `min(1,(35/peak)^1.5)`.
  Of 2,048 new chemistry-specific prototype labels, just 23 geometries cover
  18 new structure stems (prefix before `:` vs original OMat24 TRAIN).
  This is mainly **chemical**, not structural, diversity.
- [MatPES PBE TRAIN](context_matpes.csv): 1,383 new parents at weight 2,
  all with peak ≤1 eV/Å (median 0.104). Their 1,131 reduced formulas were
  already seen in training. These protect the low-force regime; they do not
  add 1,383 new compositions. Neither append adds elements to its head.
- Reject historical IDs, parents, evaluation formulas and matching geometry
  fingerprints. The OMat24 append also excludes historical training formulas.
  Fingerprint filtering is not proof of crystallographic inequivalence.

Sources: [Kaplan et al., MatPES](https://arxiv.org/abs/2503.04070),
[Barroso-Luque et al., OMat24](https://arxiv.org/abs/2410.12771).
Replay from the PBE train/validation parquet and the original 93 TRAIN and
three validation ASE shards. `source_zero_based` means a parquet row or a
literal ASE LMDB key, **not** a sorted-key index. All four reconstructed
files must match SHA-256. The replay used NumPy 2.2.6, ASE 3.27.0,
pyarrow 25.0.1 and lmdb 3.0.0. Do not mix the `blind/` files into TRAIN
or validation.

```bash
# From tools/loup_f_gate1. M0 and O0 are the two unmodified controls above.
python prepare_context.py --matpes "$M0" --omat24 "$O0" --raw-dir "$RAW" --outdir "$WORK/context"
# MV and OV are the original 512-frame validation files. OUT is a fresh directory.
for seed in 42 43 44; do
  for arm in control balanced chem axial both; do
    m="$WORK/context/train/matpes.xyz"; o="$WORK/context/train/omat24.xyz"
    case $arm in
      control)  m=$M0; o=$O0; mode=0;;
      balanced) mode=0;;
      chem)     mode=1;;
      axial)    mode=2;;
      both)     mode=3;;
    esac
    bin/loup_f_train --train-head matpes="$m" --valid-head matpes="$MV" \
      --train-head omat24="$o" --valid-head omat24="$OV" --head-weight matpes=1 --head-weight omat24=1 \
      --s1-kind 1 --s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 \
      --basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 --k2 5 \
      --pair-context "$mode" --epoch-samples 262144 --epochs 24 --batch 64 --eval-every 8 \
      --lr .003 --lr-final .0001 --ema 0.98 --wE 1 --wF 20 --wS 100 --seed "$seed" \
      --soap-refresh 32 --pair-noise 0.1 --timing --save-ckpt "$OUT/$arm-$seed.loupf"
  done
done
```

Every fit starts fresh and uses **98,304 blocked SOAP updates**. Shuffle
the whole pool each epoch and draw without replacement. Expanded arms have
265,575 frames, hence 23.69 expected visits per geometry vs 24 for control.
Full-pool train statistics and E0 are recomputed. Balanced vs control thus
measures the data **recipe**, including weights, changed order and E0, not
just the new high-force rows. Within expanded arms the draw budget and data
are identical. Use the final EMA, never validation-best or a selected seed.
Run all five arms of a seed on the same GPU: RTX A4000 for 42, RTX 4000 Ada
for 43 and 44, identical source, counterbalanced order (mean position 3).

### What can the second interaction distinguish?

`chem` gates two element-pair radial channels using both endpoints'
learned environment scalars. This changes chemical response without adding
parameters. `axial` adds two learned coefficients to the reciprocal message.
At fixed distance, parallel and transverse equal-length vector packets can
have identical mutual dot product; the traceless projection on the bond
distinguishes them. This is a distinction in the **message**, not a claim
that the full old potential maps those geometries to the same energy.
`both` enables both effects. No extra hop, scalar Gaunt input, expert bank
or increased cutoff. All forces and virials differentiate the same energy.

### Held-out protocol

[Decision rule frozen before training](context_promotion.json) ·
[identities and exact endpoints](context_blind.csv) ·
[panel composition](context_distribution.csv).

Use 3,072 distinct formulas, IDs and parents disjoint from both appends
and an index of 192,016 historical formulas. This is a **conditional**
composition split, not IID, not prototype-disjoint and not an official test.
Draw 1,024 general formulas per head by hash before targeting. Only 1,049
MatPES formulas remained, all 33–42 sites; the OMat24 pool had 57,415.
Of 7,197 remaining eligible OMat24 contact formulas take 960 by hash and
64 by largest remaining exact endpoint force. Keep these separate from
general scores. Retire this panel after this comparison.

The primary target counts 2,565 distinct atoms with DFT norm ≥5 eV/Å on
a **specific** non-H pair with <100 original OMat24 TRAIN co-occurrences
and distinct-site MIC distance <1 Å or ≤0.8 times the sum of
[ASE covalent radii](https://doi.org/10.1039/B801115J). A rare third atom
or nearby hydrogen cannot qualify that pair. No fresh non-H sub-Å contacts
or frame peaks >50 eV/Å remain; `frame_max50` duplicates the full set here.
Use the older stress panel only as a regression diagnostic.

Pool squared and absolute Cartesian component errors over the same three
seeds before taking roots. Intervals below are paired 10,000-draw formula
bootstraps (seed 20261216), stratified by draw, conditional on these seeds.
Negative means better. A gain requires lower target RMSE on **each** seed,
negative 95% upper bounds for RMSE and MAE, plus a negative 98.75th
percentile for RMSE across four comparisons to control. A new interaction
must also beat balanced. Require non-increasing low-force (<0.5 eV/Å)
RMSE and MAE on **each** general head, upper 95% RMSE differences ≤2%
of baseline for low and all, and all numerical and Verlet gates. No
promotion by averaging failures away.

### Did the new data actually cover the target?

The OMat24 append contains 1,459 frames with compressed non-H high-force
endpoints, spanning 1,460 pair types, **237** rare under the strict
pair-specific definition. Of 566 rare compressed target pair types, just
175 gained such an example. [Endpoint exposure](context_exposure.csv):
910 of 2,565 atoms in 395 of 1,024 formulas had at least one of their
qualifying pair types covered by the append. For **615** of the 910, the
best-covered qualifying pair gained only one frame. The remaining 1,655
atoms had no match. These are counts of *added* examples, not of all
prior support. Coverage is observational, not randomized. The exposure
table stores element pairs as `min(Z):max(Z)` and indices from zero.

For a directional diagnostic use the smallest normalized distance among
each endpoint's qualifying pairs (first index breaks ties). Store the MIC
unit direction **u** from atom to partner. Resolve the force error **e**
into parallel squared error `(e·u)²` and transverse per-component squared
error `(|e|²−(e·u)²)/2`. Thus the parallel and twice the transverse MSE
sum to three times the Cartesian MSE. Splits by coverage and by hash vs
enriched draw are diagnostics, not alternative promotion targets.

### Matched results: keep the original shared K5 as the reference

**Do not scale any candidate.** None improved target RMSE on all three
seeds; every target MAE point estimate was worse than control. Every
adjusted upper RMSE bound was positive. The lowest target RMSE alone would
have selected the combined variant and missed a low-force regression.

Force errors in meV/Å, pooled final EMAs. Low columns use general atoms
only (32,238 MatPES / 1,108 OMat24). Last column is 40-atom Verlet passes.

| Arm | Target RMSE | Δ vs control [95%] | Target MAE | Low MatPES | Low OMat24 | Small NVE |
|---|---:|---:|---:|---:|---:|---:|
| Control | 612.64 | — | 396.44 | 193.42 | 145.79 | 1/3 |
| Balanced | 613.84 | +1.20 [−20.66, +21.78] | 399.31 | 194.73 | 145.40 | 3/3 |
| Chemical | 611.19 | −1.45 [−26.47, +21.45] | 397.13 | 195.37 | 147.38 | 2/3 |
| Axial | 620.05 | +7.41 [−14.10, +27.66] | 399.65 | 193.11 | 145.08 | 0/3 |
| Both | 607.96 | −4.68 [−33.39, +22.44] | 398.18 | 194.72 | 147.45 | 1/3 |

- Only axial passed the low-force protection rule. Balanced raised MatPES
  low RMSE and both heads' low MAE. Combined raised OMat24 low MAE by
  1.79 [0.47, 3.14]. General RMSE for MatPES / OMat24 was 218.04 / 289.32
  for control, 219.44 / 289.27 for balanced, 220.31 / 290.33 for both.
- Against **balanced**, target ΔRMSE was −2.65 [−24.19, +19.87] for
  chemical, +6.21 [−6.06, +19.60] for axial and −5.88 [−25.52, +13.94]
  for both. Against control the combined variant changed RMSE by −11.23,
  −13.73 and +10.55 by seed. The 960 hash draws got **worse** (+4.54);
  the 64 enriched formulas drove the pooled decrease (−66.52). Neither
  subgroup interval excludes zero. On the 910 newly covered endpoints
  balanced was +18.14 [−7.24, +44.45], not a demonstrated transfer gain.
- [Directional diagnostics](context_components.csv): control parallel /
  transverse RMSE 809.66 / 484.99. Against balanced, axial reduced
  transverse error by 4.70 [0.55, 8.95] but increased parallel error by
  19.16 [−7.83, +48.13]. These are exploratory, unadjusted contrasts.
- [Frozen interventions](context_knockout.csv): on separate copies, turn
  off chemical modulation or zero just the two axial coefficients. Use
  the same A4000 executable for both sides, no refit. Full-model target
  scores match the original inference within 0.00004 meV/Å. Disabling
  chemistry raises pooled target RMSE by 93.92 (chemical) or 99.05 (both).
  Disabling axial changes it by just +0.013 (axial) or −0.003 (both);
  corresponding RMS changes to the forces themselves are 1.38 and 0.67.
  The fits use the chemical gate but can learn around its absence when
  retrained. The extra directional path has very little direct leverage;
  the differences between entire retrainings are not its isolated effect.
- On the **reused** OMat24 stress panel's 56 sub-Å non-H endpoints
  (28 formulas), control / balanced / chemical / axial / both give
  3038 / 3216 / 3009 / 3047 / 3338. No general short-range claim.
  The older strict prototype OMat24 slice has only 16 parents, 11 after
  the peak ≤50 filter. Neither is a fresh confirmation.

[15 fits](context_fits.csv) · [120 native E/F/S scores and hashes](context_native.csv)
· [force scores](context_force.csv) · [paired intervals](context_paired.csv)
· [decisions](context_decision.csv) · [frames](context_frames.csv)
· [elements](context_elements.csv) · [element contrasts](context_elements_paired.csv).
The train-only timer spans 3.85–4.00 s/epoch on Ada, 4.82–4.90 s on
Ampere. Context arms were within 0.7% of balanced on each host. These
are observed training costs, not a speedup or an MD benchmark.

### Numerical and integration gates

[64/65 checks passed](context_checks.csv), including all 39 for the
context architectures. Balanced seed 44 at 0.8 Å failed FP32 stress parity
(2.8491e−7 vs 2.8151e−7 eV/Å³). Its reported FD status includes that
failure; the separate directional force and strain residuals are within
their FD bounds. No threshold was relaxed. Both O(3) transforms passed on
all checks; max absolute mean signed force difference 1.263e−6 eV/Å.

[45 trajectories](context_nve.csv): MatPES SrTiO₃, 300 K initial
velocities (seed 42), 10 ps, 1 fs per outer step, max absolute energy
excursion ≤0.02 meV/atom. All 15 large (5,000-atom) Verlet runs passed,
worst 0.00781421. Just 7/15 small Verlet runs passed. Even the best count
(balanced) came within 0.000103 of the limit in one seed. All 15 small
4MN runs passed, worst 0.00066017, at **five** fresh force evaluations per
step. That is not a Verlet pass. The original model remains a comparator,
not a qualified deployment. The bank remains experimental and off.

## Repeated high-force pairs and a second equivariant message pass

**No promotion or longer fit.** The targeted DFT addition beats the control on rare contacts. The new interaction uses directional information but does not establish a gain over the data-only fit. No candidate passes both low-force protection and improved conservation.

### How much coverage is actually new?

[OMat24](https://arxiv.org/abs/2410.12771) rattled-subsample **TRAIN** (241018, CC BY 4.0): the next 16 nonempty members at each of 300, 500 and 1,000 K, beyond the previous 93. The 500 K member at ordinal 45 is empty. Of 395,241 rows, append 4,096 different parents and reduced formulas (1,080 / 1,368 / 1,648 by temperature). Keep all 131,072 robust frames byte-for-byte; the old context append is history for exclusions, **not** part of either arm. No new MatPES training data, teacher labels or validation donors. All new formulas, IDs and parents were excluded from the reserved panel and checked against history. No geometry matches in the historical coordinate and species-distance audit.

A qualifying site has force norm ≥5 eV/Å and is itself one end of a non-H contact, periodic minimum-image separation <1 Å or ≤0.8 times the sum of [Cordero radii](https://doi.org/10.1039/B801115J). That same unordered element pair must occur in fewer than 100 original OMat24 training frames. Count sites once even with multiple partners. Retain the robust geometry, peak and label guards; 62 donors receive `min(1,(35/peak)^1.5)` below one. There are 12,182 such sites; only 23 donor frames have sub-Å non-H contacts. This is mostly **relative compression**, not thousands of sub-Å collisions.

[Independent before/after counts](message_exposure.csv) on serialized coordinates: all 856 selected pairs have qualifying contacts across ≥2 appended parents and ≥2 anonymous families, 652 across ≥4 families. Only **24** had no such high-force contact in robust, and 82 had fewer than two labeled families there. For example Na–Mo goes from zero to ten qualifying parents in ten families. For 559 pairs the range of the per-frame minimum distance/radii ratio spans ≥0.1 in the append. A stem strips chemistry after `:`; a family additionally ignores assignment to A/B/... by using Pearson symbol, space group and sorted Wyckoff blocks. Relative to labeled robust + context parents, the append adds 414 stems and **124 families** (954 frames), touching 513 pairs in new families. These are parent-label proxies, not relaxed-structure equivalence proofs.

[Source hashes and URLs](message_shards.csv) · [TRAIN assignments, masks and weights](message_donors.csv) · [Reserved formulas and exact site indices](message_blind.csv). Rebuild from the same raw validation and [MatPES PBE](https://arxiv.org/abs/2503.04070) cache as the preceding screen. `O0` is robust, `M0` is the unchanged 131,072-frame MatPES training set. Pass `--train-raw-dir` instead of `--train-archives` for uncompressed shards. Both input forms reproduce all three XYZ hashes.

```bash
python prepare_message.py --omat24 "$O0" --raw-dir "$RAW" --train-archives "$PREFIXES" --outdir "$WORK/message"
```

### Does direction matter before and after fitting?

The [new interaction](ARCHITECTURE.md#second-message-pass-p14-v9) gathers learned scalar and vector packets, **then** recomputes a nonlinear invariant energy at each receiver. A neighbor's first shell can influence another atom through this path. The old reciprocal term stays intact. The V9 variants add 664 coefficients, not hidden width or an expert bank.

Before fitting, extend the three preceding [context controls](context_fits.csv) with `(1,1,0.5,1)` for each element and channel in both live and EMA arrays. Change only the direction selector across V9 copies. Evaluate frozen EMA on 2,565 exact sites in the **retired** OMat24 contact panel, never the fresh formulas. Require RMS force-component changes ≥10 meV/Å versus mode 3 (no directional conversion) and ≥5 versus mode 2 (cutoff-scaled displacement) **for each seed**. Observed 2,326–4,290 and 2,163–3,899 respectively. This large disturbance actually worsened error without refitting. It demonstrates sensitivity, not accuracy.

After all final EMAs were sealed, repeat on the new exact sample with no parameter changes. To remove the entire pass (`base`), strip only the appended readout and restore the old configuration/parameter count. No knockout is a separately trained control. [Matched mode swaps and knockouts](message_knockout.csv) report RMS prediction changes and DFT errors in meV/Å. `zero` preserves scalar→scalar and vector→vector messages, not the directional conversions.

| Fixed weights | Unit directions | Cutoff-scaled | No conversions | Whole pass off |
|---|---:|---:|---:|---:|
| `message` | 515.67 | 519.87 | 521.74 | 591.14 |
| `raw` | 571.35 | 524.64 | 525.69 | 575.12 |

Unit-trained weights still move by 52.8–98.6 meV/Å RMS when conversions are removed. Removing the whole pass worsens RMSE in all six fits, but removing conversions slightly **improves** RMSE at seed 44 for both variants. A network relying on a term does not establish that training a network with the term is better.

### Matched screening procedure

Use the preceding joint K5 screen from scratch with `--pair-context 0`, `--epoch-samples 262144`, original equal head weights, 24 epochs, batch 64, seeds 42/43/44. Every fit sees 6,291,456 frame presentations and 98,304 optimizer updates. For each seed use the same GPU, development sets and optimizer schedule. Final EMA only. `control` uses M0/O0. `expanded` changes O0 to `message/train/omat24.xyz` (266,240 frames jointly). `message` and `raw` use that same expanded pool and change only `--message-pass` to 1 or 2 respectively. Shuffle without replacement within epochs. Identical sample budgets do not mean identical atoms, updates to each element, or elapsed seconds. Only the expanded-pool arms share the same sampling population.

Reserve one new formula per frame: 1,024 OMat24 general and 1,024 exact-contact formulas selected by hash without tail enrichment, plus 226 fresh MatPES PBE formulas. All 2,274 formulas are different. MatPES is a **size-shift** test (100–240 atoms); four frames exceed 50 eV/Å and the maximum is 427.61. Keep those, show the ≤50 frame sensitivity and score low-force atoms separately. These are internal validation draws, not official tests. Lock all twelve fits before inference. The earlier context and stress panels are retired diagnostics.

Primary endpoint: Cartesian component RMSE on the 2,542 exact sites of the new OMat24 contact sample. Pool losses across the three fits, never predictions. Paired 10,000-draw formula bootstrap (seed 20261216) with fits fixed; no interval below ten formulas. Demand lower RMSE at every seed, negative upper 95% paired bounds for both RMSE and MAE, and negative 98.75th percentile RMSE difference versus control. Require the message arms to beat `expanded` too. Protect each general head versus control: no point increase in low-force (<0.5 eV/Å) RMSE or MAE on fresh and context panels, and upper 95% RMSE increases ≤2% on fresh low, all and frame-peak ≤50 subsets. Require all numerical checks, all 10 ps, 1 fs Verlet peaks ≤0.02 meV/atom on both STO sizes, and lower mean 40-atom peak. No integrator substitution or longer fit on a failed gate.

### What improved at the same budget?

RMSE / MAE in meV/Å per Cartesian component. Low-force columns use 1,037 OMat24 and 10,034 MatPES sites. Median training seconds per epoch on RTX 4000 Ada exclude input, validation and saving. These are screen costs, not a separate inference benchmark.

| Fit | Exact high OMat24 | Low OMat24 | Low MatPES | s/epoch |
|---|---:|---:|---:|---:|
| `control` | 541.59 / 357.13 | 138.36 / 96.14 | 243.18 / 157.09 | 3.925 |
| `expanded` | 519.91 / 346.80 | 137.95 / 96.01 | 250.08 / 157.70 | 3.912 |
| `message` | 515.67 / 345.76 | 140.32 / 97.68 | 251.19 / 160.73 | 4.522 |
| `raw` | 524.64 / 345.93 | 143.16 / 99.19 | 255.21 / 160.52 | 4.534 |

- **Data helps the targeted chemistry.** `expanded` minus `control` is −21.69 [−40.35, −3.98] RMSE and −10.33 [−17.36, −3.90] MAE on exact contacts. RMSE improves in all three fits; the 98.75th percentile is −1.70. OMat24 general RMSE also improves by 5.00 [1.35, 8.89]. But low-force MatPES RMSE increases by 6.91 [−0.77, 15.02]. The guard fails; this is not proof of a statistically significant regression.
- **The architecture gain is unresolved.** `message` beats `control` by 25.92 [9.00, 44.30] but versus `expanded` its difference is only −4.23 [−16.55, +7.83] RMSE and −1.04 [−5.92, +3.79] MAE. It wins RMSE in two of three fits. Unit minus cutoff-scaled is −8.97 [−22.95, +2.84]. Both message variants cost about 16% more per training epoch and miss low-force protection. Raw MatPES all-site RMSE appears better (469.12 vs 491.93), but excluding just the four frames above 50 eV/Å reverses the comparison (414.42 vs 409.13).
- **Repeated exposure is not unseen-family transfer.** The append repeats an exact pair for 2,491/2,542 sites in 1,005 formulas. There `expanded` gains 23.01 [4.75, 42.26] and `message` gains 28.65 [12.39, 47.47] versus control. On 288 sites in 115 formulas with unseen labeled OMat24 TRAIN families, neither gain is resolved: −6.14 [−39.94, +33.28] and −15.11 [−47.67, +18.80]. Repeated-contact membership is not randomized. Only 19 sites in eight formulas involve a pair with zero previous exact examples but positive new coverage. Do not extrapolate from that tiny subset. The largest control error, a La–Gd endpoint in DyGdLaPr, has no qualifying donor pair in this append.

[Fits and checkpoint hashes](message_fits.csv) · [Native E/F/S](message_native.csv) · [Force subsets](message_force.csv) · [Paired intervals](message_paired.csv) · [Fresh formulas](message_frames.csv) · [Exact endpoints](message_endpoints.csv) · [Exposure subsets](message_dose.csv) · [Elements](message_elements.csv) · [Element comparisons](message_elements_paired.csv) · [Gate decisions](message_decision.csv)

### Conservative derivatives versus finite-step dynamics

[All 52 checks](message_checks.csv) passed: native FP32 MD versus FP64, force and six stress finite differences, reflection and rotation. Cases include nominal 40-atom STO, a forced 0.8 Å contact, real close contacts on both heads and seed-42 eager replay. Worst force-component RMSE was 9.77e−6 eV/Å, absolute mean signed difference 1.57e−6 eV/Å and maximum stress error 3.26e−7 eV/Å³. All three V9 modes passed FP64 mixed gradients, update, reload, trunk-transfer and frozen eager/graph probes. Frozen V4–V8 validations matched the archived printed metrics.

[Peak absolute excursion](message_nve.csv) in meV/atom for seeds 42 / 43 / 44. Same initial velocities (seed 42, 300 K), 10,000 steps × 1 fs, MatPES head. 4MN uses five fresh forces per step and is diagnostic only.

| Fit | 40 atoms, Verlet | 5,000 atoms, Verlet | 40 atoms, 4MN |
|---|---:|---:|---:|
| `control` | 0.01956 / 0.01675 / 0.01789 | 0.00724 / 0.00770 / 0.00616 | 0.00042 / 0.00041 / 0.00047 |
| `expanded` | 0.01701 / 0.01953 / 0.01871 | 0.00644 / 0.00533 / 0.00772 | 0.00054 / 0.00039 / 0.00055 |
| `message` | 0.02083 / 0.02422 / 0.01789 | 0.00541 / 0.00416 / 0.00647 | 0.00051 / 0.00031 / 0.00069 |
| `raw` | 0.01849 / 0.01694 / 0.01934 | 0.00596 / 0.00592 / 0.00626 | 0.00037 / 0.00029 / 0.00040 |

The 40-atom Verlet means are 0.01807 / 0.01842 / 0.02098 / 0.01826 in table order. Only `message` fails the absolute bound (42 and 43), but none lowers the mean versus the concurrent control. Do not interpret small differences between three-seed means as statistically resolved. Passing force derivatives does not ensure integration accuracy; 4MN does not rescue the Verlet gate.

## Balanced replay, targeted contacts and bounded messages

### What was controlled?

Six arms, seeds 42–44, 24 epochs × 262,144 TRAIN presentations, batch 64, 98,304 updates each. All fits start from scratch. Use `--epoch-samples 262144` and the preceding [message experiment](#repeated-high-force-pairs-and-a-second-equivariant-message-pass) optimizer, labels, loss weights, final EMAs and 1 fs dynamics protocol. Control and expanded are concurrent refits, not their previously reported scores. `M0` is the same 131,072-frame [MatPES PBE](https://arxiv.org/abs/2503.04070) set throughout. `O0` denotes robust [OMat24](https://arxiv.org/abs/2410.12771), `O1` adds the prior 4,096 donors, `O2` adds the new gap donors to `O1` without changing its prefix.

| Arm | OMat24 data | `--message-pass` | `--balance-low` | `--protect-tail` |
|---|---|---:|---|---|
| `control` | O0 | 0 | omitted | omitted |
| `expanded` | O1 | 0 | omitted | omitted |
| `balanced` | O1 | 0 | matpes=8192 | omat24=4096 |
| `targeted` | O2 | 0 | matpes=8192 | omat24=4564 |
| `unit` | O2 | 1 | matpes=8192 | omat24=4564 |
| `smooth` | O2 | 4 | matpes=8192 | omat24=4564 |

**Sampling.** Draw every MatPES frame exactly once, then replay 8,192 *distinct* frames sampled from 67,762 with ≥half the atoms below 0.5 eV/Å reference force norm. Guarantee all appended OMat24 donors once, filling the remaining slots without replacement from robust. Shuffle the combined draw. An [independent reconstruction](balance_draws.csv) from the serialized forces matches every instrumented epoch hash. The extra draws average 117,211 low-force sites per epoch (+10.8% over 1,084,660) rather than simply multiplying loss weights. Moving from `balanced` to `targeted` replaces 468 of the ordinary OMat24 slots with new donors; the other draws and their positions are identical. Reference energies and automatic scaling are computed on the respective unduplicated TRAIN pools. `targeted`, `unit` and `smooth` use exactly the same order within each seed. Equal frame/update counts are not equal numbers of atoms or seconds.

**Conditioning.** [Mode 4](ARCHITECTURE.md#second-message-pass-p14-v9) bounds the aggregate by replacing each four-component scalar/vector packet `t` with `t / sqrt(1 + t·t)` before the energy nonlinearity. This is equivariant, has identity derivative at zero and retains exact energy derivatives. No change to pair filters, switch, channel count, coefficient count, cutoff, timestep or integrator. Before fitting mode 4, switch only this selector on the three previous mode-1 EMAs. On 2,542 retired exact sites the [frozen force change](balance_intervention.csv) is 62.39 / 74.50 / 36.19 meV/Å RMS (required >1 each). On identical STO starts, 40-atom Verlet peaks change from 0.02083 / 0.02422 / 0.01789 to 0.02126 / 0.02014 / 0.01721 meV/atom. Two still fail; this is a sensitivity test, not a trained comparison.

### Which gaps were filled?

Use the previous message TRAIN XYZ as an immutable prefix, not its evaluation sets. Acquire full [OMat24 TRAIN](https://arxiv.org/abs/2410.12771) rattled-subsample archives at 300, 500 and 1,000 K. Select using retired pair/family identities and TRAIN labels, not errors on the new panels. Candidates must have an exact compressed high-force endpoint, not just both elements in the cell. Reject ID, parent, reduced-formula or geometry overlap with prior data or reservations. The 468 added frames (72 / 222 / 174 by temperature) cover 157 anonymous parent families, 2,043 exact sites and 321 actual pair types. Of those frames, 463 are from newly accessed shards. Seven frames have sub-Å non-H contacts. Retain the same DFT quality guards and weight attenuation as the previous append.

- **OMat24-specific gaps:** all 34 unordered pairs from the previous OMat24 evaluation strata missing in the 4,096-donor append now occur in at least two families each in the new append. For 32 of 34, at least two of these families are also new to that pair relative to robust. Only N–Gd, Ti–Lu, V–Lu and Mo–Lu had zero prior exact TRAIN contacts; each now has eight parents. La–Gd had four robust parents but only one family and no previous append hit. The new donors add four parents from four *other* families (13 high sites). See the [coordinate recount](balance_pair_dose.csv); `previous_gap` refers to this 34-pair set, not to absence from all TRAIN.
- **Broader target list:** among all retired panels and heads, 72 pair types had no prior append hit. Eight MatPES-only targets fall outside the OMat24 rarity threshold. All 64 eligible omissions received examples; 63 span ≥2 new families (Mn–Eu: two parents, one family). All 182 low-support targets received hits. These sets overlap. Of 235 targeted **pair plus family** combinations, 73 received donors and 56 received multiple parents. This does not close the remaining 162 family gaps. [All retired codes and eligibility](balance_coverage.csv) · [Family requests](balance_families.csv).

Replay from [shards](balance_shards.csv), [donors](balance_donors.csv) and [reserved frames](balance_blind.csv). `--train-archives` accepts full archives instead of `--train-raw-dir`. Replaying from extracted shards reproduced both evaluation files and TRAIN byte-for-byte.

```bash
python prepare_balance.py --omat24 "$WORK/message/train/omat24.xyz" --raw-dir "$RAW" \
    --train-raw-dir "$BALANCE_RAW" --outdir "$WORK/balance"
```

### Evaluation boundaries

- Fresh OMat24 validation: 1,024 general formulas plus 1,024 selected for exact contacts (2,508 high-force sites), disjoint by ID, parent, reduced formula and geometry. Same physical mask as above: actual non-H endpoints with force norm ≥5 eV/Å, species-pair support <100 in original TRAIN and either <1 Å or ≤0.8 summed [Cordero radii](https://doi.org/10.1039/B801115J) under periodic minimum image. A multiply partnered site counts once. The general panel is not pooled with the label-selected contact panel for promotion.
- Fresh MatPES: 1,024 new parents, IDs and geometries at peak ≤1 eV/Å with **previously seen compositions**. This measures low-force geometry transfer only. Keep the 25 remaining new formulas separate and descriptive. The prior `mp` and `context` panels are retired regression checks; they informed which chemistry to acquire, so any improvement on their gaps is not blind evidence.
- Final EMAs sealed before scoring. Pool squared or absolute force-component errors, not predictions. Paired 10,000-draw formula bootstrap with the three fits fixed; no interval below ten formulas. Require primary OMat24 exact-site RMSE wins at all three seeds, upper paired 95% RMSE and MAE differences below zero and the 99th percentile RMSE difference below zero versus control (five comparisons). Message variants must also clear the 95% and seed criteria versus `targeted`.
- Require nonincreasing low-force RMSE and MAE on each new safety panel and both retired general panels versus concurrent control. On each fresh safety panel the upper 95% RMSE increase must be ≤2% for low, all and frame peak ≤50. Require all numerical checks, both STO sizes below the 0.02 meV/atom peak ceiling at every seed, and lower mean 40-atom peak. Do not replace Verlet with 4MN to qualify a model.

### What changed on held-out structures?

**No arm passes the joint gate. Do not extend these fits.** Component RMSE / MAE in meV/Å, pooled over seeds. Low denotes reference norm <0.5 eV/Å on the respective safety panel (1,053 OMat24 and 18,915 MatPES sites). Time is the median training seconds per epoch across the three RTX 4000 Ada fits, not an MD timing. The MatPES column is not an unseen-composition result.

| Arm | OMat24 exact high | OMat24 general low | MatPES low | s/epoch |
|---|---:|---:|---:|---:|
| `control` | 564.44 / 374.48 | 148.22 / 101.97 | 171.79 / 98.25 | 3.924 |
| `expanded` | 535.78 / 356.01 | 148.57 / 101.73 | 172.45 / 98.27 | 3.917 |
| `balanced` | 548.86 / 360.82 | 150.90 / 103.34 | 172.44 / 97.58 | 3.998 |
| `targeted` | 545.22 / 359.64 | 151.15 / 103.29 | 172.23 / 97.76 | 3.991 |
| `unit` | 544.34 / 361.52 | 149.30 / 103.14 | 169.03 / 96.85 | 4.673 |
| `smooth` | 548.45 / 364.16 | 151.96 / 104.65 | 168.98 / 97.38 | 4.673 |

- **Expansion alone** is the only arm to pass the primary accuracy gate. Difference vs control −28.66 [−41.53, −16.83] RMSE and −18.48 [−24.29, −12.76] MAE (paired 95% intervals); three seed wins, RMSE upper 99th percentile −14.43. It misses both fresh low-force RMSE point guards and all three small-cell runs.
- **Low-force replay** vs expanded changes MatPES low RMSE by −0.007 [−2.93, +2.88], not an established gain. The exact high-force penalty is +13.08 [+1.39, +25.37]. Protecting donor counts does not protect their accuracy when replacing ordinary OMat24 examples.
- **Acquisition** vs balanced reduces exact RMSE in all three fits, −3.65 [−9.68, +2.23] overall. The interval includes zero. Versus control it loses seed 42. On the [exploratory subset](balance_gap_effect.csv) with at least one pair missing from the first append but present in the new donors, 77 sites from 35 new formulas improve from 521.49 to 452.78 (−68.71 [−144.72, −1.19]). Just 20/35 formulas improve; HLu₂Ti and AlHoLuRu account for 86% of the net squared-error reduction. Do not extrapolate to all rare chemistry. Only nine sites from five formulas involve a pair with **zero** previous exact TRAIN contacts; no confidence interval there.
- **Original second pass** improves fresh low MatPES vs control (−2.76 [−5.63, −0.05] RMSE, three seed wins). It regresses on the retired `mp` low MatPES set (251.97 → 264.08), misses the OMat24 low guards and does not beat `targeted` on the primary task (−0.88 [−11.32, +9.81]). Bounding the second pass changes primary RMSE by +4.11 [−3.76, +12.40] vs `unit`.
- **Remaining gaps:** the [fresh contact audit](balance_remaining.csv) finds 15 pair types missing from both appends. Only Li–Eu, Fe–Eu and As–Lu have no exact TRAIN contact in the robust prefix either; each occurs in just one fresh test formula. None were fed back into the selection. Treat these panels as retired for subsequent design.

[Fit receipts](balance_fits.csv) · [Native E/F/stress](balance_native.csv) · [Force subsets by seed](balance_force.csv) · [Paired differences](balance_paired.csv) · [Fresh frames](balance_frames.csv) · [Exact sites](balance_endpoints.csv) · [Pooled elements](balance_elements.csv) · [Element differences vs control](balance_elements_paired.csv) · [Append exposure](balance_exposure.csv) · [Promotion decisions](balance_decision.csv). `gap_new_pair` means absent from the **first append**, not necessarily absent from robust. `no_prior_exact` additionally requires zero previous robust support. Cohorts overlap; secondary intervals are unadjusted. Blank target-vs-targeted gates are inapplicable to non-message arms.

### 10 ps conservation and local stiffness

[All 78 numerical checks](balance_checks.csv) passed including parity, finite differences and O(3). [Dynamics](balance_nve.csv) use the MatPES head, the same STO cell and initial velocities (seed 42), 300 K initial temperature, 1 fs throughout. Values are maximum absolute excursions in meV/atom over **every** step. The three seeds vary the fit, not the initial velocity. These are not terminal errors or fitted slopes.

| Arm | 40 atoms, Verlet 42 / 43 / 44 | Mean | Worst 5,000 atoms | Worst 40 atoms, 4MN |
|---|---:|---:|---:|---:|
| `control` | 0.02178 / 0.01782 / 0.01870 | 0.01943 | 0.00696 | 0.00063 |
| `expanded` | 0.02234 / 0.02117 / 0.02434 | 0.02262 | 0.00654 | 0.00051 |
| `balanced` | 0.01956 / 0.020001833 / 0.01924 | 0.01960 | 0.00733 | 0.00065 |
| `targeted` | 0.02058 / 0.02289 / 0.01848 | 0.02065 | 0.00765 | 0.00051 |
| `unit` | 0.02082 / 0.01949 / 0.02039 | 0.02023 | 0.00647 | 0.00060 |
| `smooth` | 0.01846 / 0.02955 / 0.01856 | 0.02219 | 0.00761 | 0.00054 |

- 18/18 large-cell passes but only 8/18 small-cell Verlet passes. Every arm has at least one failure. The near miss `balanced-43` is 0.020001833, not a pass. It would be wrong to round before applying the gate.
- `smooth` improves two individual training seeds over `unit`, yet worsens the mean and worst peak. `smooth-43` reaches 0.029548339 despite terminal error +0.003382 and fitted slope +0.000197 meV/atom/ps. All 18 diagnostic 4MN runs pass; none count toward the Verlet gate.
- [Same-weight intervention](balance_postfit.csv): on a separate RTX A4000, run both selectors for each of the six new message EMAs. Changing the selector moves the fresh exact-site forces by 52–107 meV/Å RMS. Switching on the bound reduces the peak on only 2/6 comparisons. Compare within each pair: do not subtract trajectories across machines. The stored RMSE columns evaluate the two selectors on **one fixed fit**, not two trained arms.
- [Initial stiffness diagnostic](balance_curvature.csv): form the 40-atom energy Hessian by centered FP64 force differences at ±0.0002 and ±0.0001 Å, Richardson extrapolate, symmetrize and mass-weight with ASE atomic masses. Largest relative step change <3e-7 and antisymmetric fraction <7e-8. Highest local frequency equivalents for `unit` → `smooth` are 22.71 → 22.58, 23.28 → 23.61 and 23.25 → 22.65 THz. No consistent softening. One nonstationary starting geometry does not give a phonon spectrum or bound stiffness along a trajectory.

## Prototype-disjoint evaluation

This is a **structural**, not formula-disjoint, challenge. [Generate the parent labels](../../tools/loup_f_gate1/prepare_prototype_parents.py) then [build both panels](../../tools/loup_f_gate1/prepare_prototype.py), including the sibling geometries, the new reserve and both prior challenges in the exclusion set. No tuning on this set. [Audit](qualification_proto_audit.csv): 432,917 historical rows; zero shared IDs, parents, accepted prototype keys or near-neighbor profiles under the following test.

- Ignore elements when matching space group (>2) and the sorted counts of orbits per distinct Wyckoff letter at 0.03 and 0.15 Å, including cross-tolerance matches. This tolerates relabeling by an origin shift. Include OMat24 parent metadata and block SID families: the rattled structures alone mostly look like P1. MatPES uses non-MD validation parents; 10,066 historical MP parents lack static proxies.
- Also require RMS separation >0.02 in units of $(V/N)^{1/3}$ between projected periodic neighbor distance distributions (12 ranks × 8 equal-mass bins). This is not a full structure matcher or proof of novelty under arbitrary distortion. See [spglib](https://doi.org/10.1080/27660400.2024.2384822) and [Widdowson & Kurlin](https://arxiv.org/abs/2108.04798).

| Prototype panel | Parents | Joint 24 | Control | Robust | Robust − control, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| MatPES | 98 | 228.96 | 227.17 | 227.55 | −0.47 to +1.23 |
| OMat24 | 151 | 2,946.83 | 3,013.71 | 2,937.98 | −172.75 to +45.18 |
| OMat24, whole frames with max norm ≤50 | 80 | 661.82 | 663.31 | 655.30 | −16.31 to +1.08 |

No resolved overall improvement here. Do not compare these scores directly to the formula panels. OMat24 has **71/151** parents above the original training ceiling; [262/6,393 atoms](qualification_proto_force_bins.csv) at ≥50 eV/Å contributed 90.54% of joint-24 seed-42 squared error. The strict OMat24 subset (16 parents) regressed in point estimate, 2,264 → 2,484. Only 4 MatPES and 42 OMat24 frames have ≤32 atoms. [Per-seed E/F/S](qualification_prototype.csv), [elements](qualification_prototype_elements.csv), [paired subsets](qualification_prototype_paired.csv). Independent [K4 vs joint-24](qualification_proto_summary.csv) comparisons use [paired single-seed changes](qualification_proto_paired.csv); [per-frame results](qualification_proto_frames.csv) include seed dispersion, not calibrated uncertainty.

## Molecule-disjoint evaluation

Use [revised MD17](https://doi.org/10.6084/m9.figshare.12672038.v4) PBE/def2-SVP labels and [pinned author splits](qualification_molecules_sources.csv), not teachers. [Preparation and training](../../tools/loup_f_gate1/prepare_molecules.py) and [scorer](../../tools/loup_f_gate1/prepare_molecules_score.py). Two reciprocal five-molecule folds, 192 training and 256 evaluation conformers per molecule; pool 2,560 unseen-molecule structures (39,936 atoms) per seed. Report the **median** of three pooled force RMSEs. These time-correlated conformers are not independent replicates.

| Model | Unseen molecule | Seen molecule, new conformer |
|---|---:|---:|
| Joint 24, MatPES / OMat24, zero shot | 421.39 / 454.31 | — |
| Robust, MatPES / OMat24, zero shot | 416.31 / 436.39 | — |
| Joint 24 MatPES → molecular head and trunk | 737.60 | 71.43 |
| Matched molecular scratch | 657.01 | 92.67 |

[Transfer scores](qualification_molecules.csv) show **negative force transfer** to unseen molecules despite better energy RMSE (55.31 vs 95.45 meV/atom). [By molecule](qualification_molecules_detail.csv): training fold B has no N–N example. On seed 42 the two azobenzene N atoms account for 84.89% of fold A transfer force SSE, [outward error +10.98 eV/Å](qualification_molecules_azo.csv). [Robust zero shot](qualification_molecules_robust.csv) reuses the panel without molecular fitting or a matched continuation arm. These ten neutral CHNO molecules are treated as closed shell; no charge/spin labels, ion, radical or OMol coverage claim.

## Historical K4: when does longer training stop helping forces?

**Epoch 60 is the direct-fit comparator.** Both 100-epoch runs reached their lowest sampled validation force error at epoch 60. The last 163,840 updates reduced training error but did not improve validation forces. On MatPES they also raised validation stress error by 44%. This is a validation result, not an independent test or an MD qualification.

[Training curves](pretraining_curves.csv) · [Three-epoch controls](pretraining_controls.csv) · [Force errors](pretraining_forces.csv) · [Force bins](pretraining_bins.csv) · [Highest-error frames](pretraining_outliers.csv) · [Chemistry support](pretraining_support.csv)

## Checkpoint choice

Each direct fit used one corpus, 131,072 training frames, 512 validation frames and seed 42. E/F/S are validation RMSE in meV/atom, meV/Å per Cartesian force component and meV/Å³ over six stress components. Training and validation scores evaluate the full sets at exponential moving average (EMA) weights, not live weights or averages of minibatch losses. Epoch 0 is validation at initialization only.

| Epoch / scheduled epochs | MatPES PBE E/F/S | OMat24 E/F/S |
|---|---|---|
| 3 / 3, [original direct fits](pretraining_fits.csv) | 416.79 / 465.13 / 46.440 | 280.27 / 501.14 / 28.867 |
| 12 / 12 | 305.82 / 411.74 / 27.210 | 209.31 / 420.05 / 24.968 |
| 30 / 30 | 244.64 / 406.03 / 42.063 | 178.56 / 390.48 / 21.134 |
| **60 / 100** | 227.71 / **360.97** / 39.843 | 159.51 / **378.95** / 19.721 |
| 100 / 100 | 219.45 / 366.60 / 57.428 | 148.48 / 380.05 / 19.331 |

Only the last two rows follow the **same runs**. Training F fell from 259.51 to 243.44 on MatPES and 312.10 to 293.89 on OMat24. Validation F rose by 5.63 and 1.10, respectively, while E improved on both. MatPES S rose from 39.843 to 57.428, versus 32.026 at epoch 40. OMat24 S improved slightly. Validate more frequently around epoch 60 on repeat runs; a new 60-epoch cosine schedule would be a different experiment.

## Three-epoch architecture screen

Two fresh baseline fits per corpus replicated the recipe with the long-run trainer (A) and the optimized trainer (B). A gave F of 457.33 / 506.13 on MatPES / OMat24. Compare the variants with **B’s fresh baseline** below, not A or the archived 3/3 row. Each used seed 42 and 12,288 updates. Δ is the difference in final validation F from B’s baseline.

| Change from V4 | MatPES F (Δ) | OMat24 F (Δ) |
|---|---:|---:|
| None | 458.72 | 507.90 |
| Remove stage 2 and its switch (`--p-dim 0 --sw-mode 0`) | 456.17 (−2.55) | 523.07 (+15.17) |
| Widen the stage-1 vector projection (`--k2 5`) | 439.99 (−18.73) | 511.65 (+3.75) |
| Factor the chemistry gates (`--s1-regime 2`) | 481.62 (+22.90) | 502.86 (−5.04) |

The wider projection (K5) also lowered MatPES S from 32.719 to 28.707 but worsened both metrics on OMat24. Factoring chemistry gave the lowest OMat24 F but raised MatPES F. No change improved forces on both. This single-seed screen neither explains the 100-epoch plateau nor selects a new model.

**Separate K5 repeats.** Build C repeated only `--k2 5` with the same seed, data and three-epoch schedule. Final F was **445.15 / 509.75** versus B’s **439.99 / 511.65**. C averaged **3.40 / 2.90 seconds per training epoch**, excluding setup and validation. MatPES used the same RTX 4000 Ada workstation for B and C; OMat24 switched to another of the same type. The controls table separates ten screen rows from the two repeats. They do not establish equal convergence or an accuracy gain from optimizing the FP32 computation. See [training throughput](TRAINING_THROUGHPUT.md).

## Same frames, native force predictions

The comparison uses the **final 100/100 EMA**, not the force-selected 60/100 checkpoint. The force table also covers 3, 12 and 30 epochs; 3 means the original seed-42 fits. Each corpus uses its own Loup-F model. Each MACE reference uses one fixed head on both sets; only the `omat_pbe` head of multi-head MH-1 is scored. All 512 frames per corpus are included in order (7,040 MatPES and 7,176 OMat24 atoms). MAE and RMSE pool Cartesian components in meV/Å. Relative RMS is 100 × RMSE divided by the RMS of the DFT components on the same subset, not a mean of per-atom percentages.

| Model | MatPES MAE / RMSE / relative RMS | OMat24 MAE / RMSE / relative RMS |
|---|---|---|
| Loup-F V4, 100/100 | 188.62 / 366.60 / 54.51% | 233.21 / 380.05 / 11.34% |
| MACE-MatPES PBE, `default` | 65.10 / 152.63 / 22.69% | 228.51 / 432.70 / 12.91% |
| MACE-OMAT-0 small, `omat_pbe` | 164.21 / 327.99 / 48.77% | 110.15 / 176.65 / 5.27% |
| MACE-OMAT-0 medium, `default` | 158.97 / 358.67 / 53.33% | 99.37 / 160.89 / 4.80% |
| MACE-MH-1, `omat_pbe` | 124.05 / 260.27 / 38.70% | 128.02 / 234.54 / 7.00% |

**The frames match, not the training histories.** Training budgets, objectives and label conventions differ. Upstream pretraining likely overlaps these source corpora; exact validation-frame exposure is unknown. The split audit applies only to Loup-F. This is not an equal-data architecture comparison or an independent generalization ranking.

MAE and RMSE can give different rankings. On MatPES, OMAT-0 medium has lower MAE but higher RMSE than small. Frame 271 (periodic cell composition N₂) contributes 21.27% of medium’s squared error. Frame 455 contributes 27.41% for MACE-MatPES, 12.06% for MH-1 and 6.23% for final Loup-F. On OMat24, MACE-MatPES has slightly lower MAE but higher RMSE than Loup-F. Its worst frame, 161, contributes 7.89%. The outlier table uses `atomic number:count` for cell composition and ranks the six largest **frame sums** of squared error per model and corpus. Frame indices start at zero in each file; no outliers were removed.

### Where final Loup-F errors concentrate

- **Force scale.** DFT component RMS is [672.53 / 3,352.28 meV/Å](SCALE_RESULTS.md). Below 0.5 eV/Å in DFT force magnitude, RMSE was 186.10 (155.34%) on MatPES and 172.04 (86.40%) on OMat24. At or above 5 eV/Å it was 1,500.98 (35.25%) and 601.78 (8.99%). Those large forces accounted for 10.00% of squared error on MatPES (42 atoms) and 55.20% on OMat24 (1,580 atoms). Report low-force errors separately; the aggregate OMat24 percentage hides them.
- **Chemistry.** Support counts frames in the corresponding **Loup-F 128k training file**, even for MACE rows. For each atom take the least frequent pairing of its element with another element in that frame (element count for single-species cells). This measures co-occurrence, not local bonding. Six MatPES atoms had unseen pairs and RMSE 2,586.82 but contributed only about 4.2% of squared error. Pairs seen in at least 100 frames still contributed about 75% on MatPES and 57% on OMat24. On OMat24 the 10–99 group had 21.54% of atoms but about 43% of squared error. A separate partition uses exact cell composition including atom counts; unseen compositions cover 59.57% / 92.53% of atoms. Do not combine the two partitions or infer a chemistry effect independent of geometry and force scale.
- **Stage-1 inputs.** Compare validation with 4,096 fixed training frames. From 3/3 to 100/100 the largest absolute train–validation mean difference across 50 standardized inputs fell from 0.061 to 0.026 on MatPES and 0.026 to 0.016 on OMat24. The 99th percentile of absolute validation values pooled across atoms and features fell from 2.02 to 1.10 and 0.91 to 0.56. No dimension had RMS above 10 in either split at any endpoint. This argues against widespread feature-scale blow-up, not against local failures.

## Reproduction

Use the [128k split recipe and exclusions](PRETRAINING_128K.md#reproduction): [MatPES PBE, Kaplan et al.](https://arxiv.org/abs/2503.04070) and [OMat24 rattled subsamples, Barroso-Luque et al.](https://arxiv.org/abs/2410.12771). Set `head` to `matpes` or `omat24`, `train` and `valid` to its train and validation files, and `out` to a fresh directory. Run the [native trainer](../../tools/loup_f_gate1/README.md) with `epochs/every` = `12/4`, `30/5` or `100/10`:

```bash
tools/loup_f_gate1/bin/loup_f_train --train-head "$head=$train" --valid-head "$head=$valid" \
  --s1-kind 1 --s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 \
  --basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 \
  --epochs "$epochs" --batch 32 --eval-every "$every" --lr 0.003 --lr-final 0.0001 \
  --ema 0.98 --wE 1 --wF 20 --wS 5 --seed 42 --timing \
  --save-ckpt "$out/final.loupf" --save-best "$out/best.loupf"
```

A (`67bbd59`) ran the 12/30 schedules on sm_86 and the 100 schedules on sm_89. For controls use `3/1` and replace the indicated flags (default `--k2 4`): A and B (`621bf55`) for baselines, B for variants, C (`8fbc518`) for separate K5 repeats. Each schedule has its own 5% warmup and cosine decay. The curves mark the lowest sampled validation F per run; checkpoint hashes are present only for selected and final epochs. Training and validation file hashes identify the splits.

### Reproduce the force comparison

The archived Loup-F predictions and feature diagnostics used an earlier native sm_86 probe (executable SHA-256 `c0c5ad4cb986234d3481d542b05ac38681fbef5611ded5e98e641398e9d25941`, model header `43bf57e1922c`). All eight force RMSEs match the trainers’ final validation F to printed precision. For the diagnostic use zero-based training indices `32*b + (17*b+3)%32`, `b=0…4095`. Apply `z = (raw − mu1) × istd1` before the first dense layer, not to hidden activations. Each checkpoint uses fixed statistics fitted across training atoms at initialization (`istd1 = 1/std` if `std > 10⁻⁴`, else 1); do not refit.

The [force tool](../../tools/loup_f_gate1/README.md#compare-forces-on-a-frozen-validation-set) introduced in `9d4bf11` and available in `8fbc518` reproduces force scoring, not the feature diagnostic. Use total forces including Loup-F’s shifted ZBL once, without offsets, filtering or clipping. It reports relative RMS as a fraction; the tables use percent. Percentiles use absolute component errors. Shares are fractions, and SSE means summed squared error. Bins are left-inclusive in eV/Å, with a blank upper edge for the open-ended bin. Join bins, outliers and chemistry by `(corpus, model_id)` to the force table. It records the original `.model` or `.loupf` SHA-256, head, validation SHA (`xyz_sha256`) and archived prediction CSV SHA. `loupf_support_train_sha256` identifies the support file, **not** a MACE training set.

Use the [MACE](https://arxiv.org/abs/2206.07697) releases [MatPES PBE](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_matpes_0), [OMAT-0](https://github.com/ACEsuit/mace-mp/releases/tag/mace_omat_0) and [MH-1](https://huggingface.co/mace-foundations/mace-mh-1) with the [indicated heads](../reference/models.md). Native LoupMD used periodic cells, 0.5 Å skin and library SHA-256 `078d96e67812258b4c52e1e2b383ce556601ca474052e5c441645113aa2cdf79`. For each model export one `.loup` per ordered atomic-number list in the [frozen plan](pretraining_cohorts.json): 53 density cohorts or 79 MH-1 cohorts. Use the same bundles on both sets and the explicit zero-based frame assignments for `matpes512` or `omat512`, not the first covering cohort.

Example from the repository root in Bash for MatPES 100/100, with `valid` and `out` as above and `bundles` the directory of density exports numbered 00 through 52:

```bash
make -C tools/loup_f_gate1 bin/loup_f_forces ARCH=sm_89
python tools/loup_f_gate1/compare_forces.py "$valid" "$out/ema.csv" \
  --loup-f "$out/final.loupf" --head matpes
python tools/loup_f_gate1/compare_forces.py "$valid" "$out/mace.csv" \
  --mace matpes-pbe --head default --bundles "$bundles"/mace-matpes-pbe_c{00..52}.loup \
  --cohorts docs/loup_f/pretraining_cohorts.json density_cap20 matpes512 \
  --sha256 a71e3d3bec10526267cc8bd965f67f971abedd86e1e4e08bee51fe69bd8c83a0
```

`cohort_chain_sha256` is SHA-256 of concatenated lowercase hex bundle hashes in cohort order without separators, not the source checkpoint SHA. The chain check requires the original bundle bytes. Fresh runs and different CSV serialization need not reproduce the archived file hashes.
