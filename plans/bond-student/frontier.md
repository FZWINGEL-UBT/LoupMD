# Local tests of the distilled-student frontier

5 December 2026. Water labels are MACE-OFF24-medium. The trainer checks below use the original per-frame labels and the saved checkpoint energy offsets. The timed engine uses its mixed-precision force path. Whole-MD measurements use the local RTX 5060 Ti, 331,776 water atoms, 300 one-femtosecond NVE steps, graph execution and periodic neighbor-list rebuilds. The archived B200 and A100 measurements answer a different hardware question. [Study ledger](../loup-t-ideas-to-try.md)

![Deployed teacher force error against whole molecular-dynamics step time for the same water checkpoints](water_frontier.png)

The 4.3 Å water checkpoints averaged **13.86–13.97 ns/atom-step** across the two matched studies and kept deployed validation below 37 meV/Å. The clearest gain on an independent observable came from fitting the existing pair table to pressure as well as energies and forces. The independently designed water bond network learned directional interactions, but its 94.11 meV/Å validation error exceeded the fast reference's 33.21. All new GPU measurements used the local queue. [Plot data and raw result hashes](measurements.json) · [Architecture and runnable predictor](design.md)

| Selected water checkpoints | Deployed validation force RMSE (meV/Å) | Local whole MD (ns/atom-step, mean) |
|---|---:|---:|
| [Projected 4.3 Å](weights/water_compact_4p3.loupt) | 36.471 | 13.858 |
| [Calibrated 4.3 Å](weights/water_compact_4p3_calibrated.loupt) | 36.349 | 13.930 |
| [Continued 4.5 Å](weights/water_compact_4p5.loupt) | 34.721 | 14.345 |
| [Original 4.8 Å, s23n05w](weights/water_s23n05w_original.loupt) | 33.461 | 14.919 |
| [Directed outer layer, 12 radial terms, calibrated](weights/water_outer_widened_calibrated.loupt) | 32.874 | 15.114 |
| [Four learned first-layer radial functions](weights/water_radial4_dense.loupt) | 32.411 | 15.232 |
| [Four learned radial functions, calibrated](weights/water_radial4_calibrated_dense.loupt) | 32.403 | 15.285 |
| Historical s22n40w | 31.730 | 15.906 |
| Both layers widened, original fit | 31.495 | 18.368 |
| [Both layers widened, calibrated](weights/water_both_widened_calibrated.loupt) | 31.510 | 18.479 |
| Historical s29n04w8 | 20.480 | 36.086 |
| [Wave 15, 16-unit compressed readout](weights/water_wave15_pruned16.loupt) | 19.060 | 38.048 |
| [Recovered s31n19w](weights/water_wave15_original.loupt) | 18.780 | 39.280 |
| [Calibrated s31n19w](weights/s31n19w_calibrated.loupt) | 18.863 | 39.159 |
| [s31n19w fitted against deployed training forces](weights/water_wave15_deployed_fit.loupt) | 18.725 | 39.154 |

Each row uses force error and timing from the same weights. The 4.8 Å reference, both calibrated widened models, the original s31n19w and its native calibration were interleaved in the same forward/reverse timing block. The other rows come from the matched experiments below. In the 30-warmup final block, the two runs of the original s31n19w shifted total energy by +0.0040/+0.0039 meV/atom, compared with +0.0044/+0.0044 for its calibration. The separate comparison against s29n04w8 used 20 warmup steps.

The outer-layer refit improved deployed force error from 32.986 to 32.874 and native test error from 32.654 to 32.568. The other two calibrations improved native energy, force and stress on the fresh samples, with a small deployed validation force penalty. For the doubly widened student, fresh native energy/force/stress after calibration were 0.1925 meV/atom, 32.0998 meV/Å and 0.1034 meV/Å³.

## Water accuracy and cost

The fresh water check comprises 16 snapshots drawn from two independent teacher trajectories at 300 and 450 K. Their frame and trajectory IDs are disjoint from the archive. Later candidates reused this small set for reporting, so the comparisons share trajectory-level sampling uncertainty. None of its labels enters the fitted coefficients. [Teacher fixture](diagnostics/water/fresh96637.xyz.gz)

| Water student | Validation force RMSE (meV/Å) | Archived test force RMSE (meV/Å) | Interpretation |
|---|---:|---:|---|
| s23n05w, native FP32 | 33.207 | 33.221 | Fast reference |
| Standalone bond and site model with O–O-axis and distal-distance features removed | 127.89 | 125.98 | Matched control, 64 training frames |
| Standalone directional bond and site model | 94.11 | 92.23 | Reached 94.07 on a fresh two-trajectory test |
| s23n05w with 133 linear residual features | 32.877 | 32.896 | Small force gain with worse test stress |
| s23n05w with jointly fitted 36-term pair table | 33.154 | 33.176 | Same runtime table dimensions and substantially lower stress |
| s31n19w, native FP32 | 18.750 | 18.802 | Recovered 11,352-parameter Wave 15 checkpoint |

### Frozen pair-table calibration

The existing force kernel tabulates each pair energy and its derivative on 128 intervals at load time. Increasing the number of training coefficients from 12 to 36 per species pair leaves the tabulated evaluation the same size. I fitted one conservative energy to the 540 training frames using atomic force residuals, per-atom frame energies and all nine components of the symmetric stress tensor. The energy offset used only the training frames. Of 81 fits, 15 improved all three validation metrics. The frozen selection minimized validation force error within that group. A prior force-only fit increased archived test stress RMSE from 0.399 to 0.538 meV/Å³.

| Split, FP32 | Energy RMSE, meV/atom, original → calibrated | Force RMSE, meV/Å, original → calibrated | Stress RMSE, meV/Å³, original → calibrated |
|---|---:|---:|---:|
| Validation, 30 frames | 0.3999 → 0.3971 | 33.2067 → 33.1543 | 0.4222 → 0.0950 |
| Test, 60 frames | 0.2387 → 0.2349 | 33.2215 → 33.1761 | 0.3993 → 0.1167 |
| Close contacts, 48 frames | 0.3744 → 0.3613 | 80.2385 → 80.2978 | 0.4360 → 0.2029 |
| Fresh trajectories, 16 frames | 0.1908 → 0.1784 | 34.0798 → 34.0405 | 0.4315 → 0.1123 |

At native matrix rounding, archived test energy/force/stress changed from 0.3689/33.2704/0.4155 to 0.3523/33.2235/0.1146 in the same units. The close-contact force regression also survived rounding. For the FP32 fit, baseline values at both ends of a local A–B–B–A whole-MD run were 14.8649 and 14.9096 ns/atom-step, versus 14.9592 and 14.9307 for the candidate. Their means were **14.8873** and **14.9450**. All four runs included 13 or 14 outer rebuilds. This trial establishes a stress improvement with a measured 0.39% whole-step cost difference. Timing precision limits the interpretation of that small difference. [Checkpoint](weights/water_balanced_tail.loupt)

The deployed mixed-precision kernel measured against teacher forces on all 30 validation cells gave **33.4614 → 33.4236 meV/Å**. For the fresh calculation I generated eight 300 K and eight 450 K frames with seed 96637, 1,500 burn-in steps and 250 steps between samples. These are two short correlated trajectories. The 74.0% reduction in stress RMSE generalizes to this sample. Its molecular net-force RMSE improved from 33.318 to 33.286 meV/Å, and its molecular torque RMSE increased from 23.576 to 23.596 meV. The stress result has a much larger effect size than either force change. [Per-observable results](diagnostics/water/native_fresh_metrics.json)

To reproduce the pair-table fit, use the existing checkpoint, teacher XYZ and physical E/F/stress exports. Run `fused_tail.py --prep train`, `--prep valid`, and `--prep test` to accumulate conservative feature statistics, then run `balanced.py` and `balanced.py --test-frozen` in that order. The scripts default to the fast water checkpoint and the existing local study directories. `LOUPT_PAIR_CHECKPOINT`, `LOUPT_PAIR_DATA`, `LOUPT_PAIR_EFS`, and `LOUPT_PAIR_OUT` select another water checkpoint, compatible extxyz data, frame-aligned E/F/stress input and a separate output directory. [Feature and checkpoint code](diagnostics/calibration/fused_tail.py) · [Balanced estimator](diagnostics/calibration/balanced.py)

A second fit raised the close-contact training weight from 0.03 to 0.30. Selection required both nominal validation and close-contact training E/F/stress to improve together. Against the original, every aggregate E/F/stress metric improved on ordinary validation, archived test, the 48-frame close test and the fresh 16-frame sample in both FP32 and native matrix rounding. Its close-test force error was **80.226** versus **80.238 meV/Å**. Its fresh FP32 E/F/stress errors were **0.1775/34.0420/0.1112** against **0.1908/34.0798/0.4315**. The first calibration had already exposed the archived close-test issue. This second selection used training and validation values and was frozen before seeing the new native holdout results. [Contact-aware calibration](diagnostics/calibration/close_aware.py) · [Contact-aware weights](weights/water_close_aware.loupt)

The stress gain comes chiefly from correcting a systematic pressure error. On the archived test, the mean diagonal teacher-minus-student stress moved from **+0.6622** to **−0.0384 meV/Å³** with the contact-aware fit. The RMS of the traceless stress components changed from **0.08568** to **0.08549**. The pressure improvement and the much smaller shear and force improvements describe different aspects of the fitted potential. [Hydrostatic and deviatoric stress errors](diagnostics/water/stress_decomposition.json)

The exact contact-aware checkpoint also completed its own alternating timing check. The original took **14.8815/14.9702** ns per atom-step, and the contact-aware fit took **15.0278/14.9830**. The respective means were **14.9259** and **15.0054**, a 0.53% difference. Its 300-step endpoint energy shifts were +0.0052 and +0.0061 meV/atom.

### Radial support and model capacity

I tested the native s23n05w message functions at shorter radii without changing the model into a permanent-molecule potential. Directly changing the 4.8 Å radius to 4.5 raised validation force error from 33.21 to 122.62 meV/Å. Projecting each learned radial function **and its derivative** onto a compact basis at the new radius gave 39.05 before any training. At 4.3 Å the direct change gave 195.74 and the projection gave 51.12. Padding the basis at unchanged cutoff reproduced the original exported forces byte for byte.

After 160 epochs, the saved 4.5 Å projected model gave **34.648/34.685** validation/test, **35.492** on the fresh sample and **82.281** on close contacts. The equally trained direct-cut model gave 34.667/34.796, 35.640 and 81.887. Thus the clearest benefit of radial projection was its starting point. The saved 4.3 Å projected model gave 36.241/36.487, 37.341 and 82.137. All errors are force-component RMSE in meV/Å.

In the matched local A–B–B–A test, the original 4.8 Å checkpoint took **14.9486/14.9127** ns per atom-step, and the 4.5 Å projected checkpoint took **14.2542/14.2314**. That is a **4.61% reduction in step time** within the 40 meV/Å accuracy target. The number of second-layer entries carried per atom fell from 74.025 to 63.065. At the original radius, none of the seven tested changes to skin thickness or bin width beat the bracketing reference. [Short-radius training and timings](../../.tmp_o/design_compact/comparison.json)

The original archived 4.5 Å student, when given the same 160 additional epochs, won the prespecified validation selection among the three 4.5 Å models. Its saved weights reached **34.5895** native and **34.7209** deployed validation, 34.8803 native archived test, and 35.4375 native fresh test. The projected 4.5 Å student's deployed validation was **34.8540**. Both methods have a similar final accuracy at 4.5 Å. [Continued historical checkpoint](weights/water_compact_4p5.loupt) · [Projected 4.5 Å checkpoint](weights/water_projection_4p5.loupt)

In the final 4.3/4.5/4.5/4.3 run sequence the 4.3 Å checkpoint took **13.9441/13.9969** ns per atom-step versus **14.3698/14.3197** for the selected 4.5 Å checkpoint. Its deployed validation error was **36.4709** meV/Å. The faster endpoint therefore costs 1.75 meV/Å in deployed validation relative to that 4.5 Å checkpoint while reducing matched step time by 2.61%. The 4.3 Å NVE endpoint shifts were +0.0075/+0.0099 meV/atom. [Projected 4.3 Å checkpoint](weights/water_compact_4p3.loupt)

At the full 4.8 Å radius, a second experiment duplicated the original symmetric H–O message coefficients into independent H←O and O←H blocks, and appended zero coefficients to take the radial expansion from 8 to 12. This preserves the starting energy. The production second-layer tables have the same number of intervals. After an equal 160-epoch continuation on the 540 training frames, the widened model reached **32.77** validation meV/Å against **33.14** for the continued original. A further equal 320 epochs at the original first-layer width stayed at **32.77**. Widening the first-layer radial basis from four to eight in that continuation reached **31.46**. These are training-program validation reports; qualification of saved weights is a separate measurement.

On reloading those two checkpoints, direct mixed-precision validation and whole-MD timing gave **32.986 meV/Å at 15.033 ns/atom-step** for the wider second layer and **31.495 at 18.362** for both layers widened. The original measured **33.461 at 14.905** in this run sequence. The closest historical comparison, s22n40w, gave **31.730 at 15.906**. It took 15.5% more time to reduce deployed validation error from 31.730 to 31.495 using the two-layer expansion. The larger numerical gain in the training report compares against the weaker original architecture. The doubly widened student's native fresh and close-test force errors were **32.144** and **75.081 meV/Å**, versus **34.080** and **80.238** for the original.

The two radial expansions can be reproduced with `expand_radial.py second SOURCE DESTINATION` and `expand_radial.py first SOURCE DESTINATION`. The latter takes the already continued first checkpoint from the experiment. Both conversions reproduced every header and parameter of the files used for training. [Radial checkpoint conversion](diagnostics/calibration/expand_radial.py)

The same preselected contact-aware calibration was also applied to the 4.3 Å student at its own cutoff. It reduced deployed validation **36.471 → 36.349 meV/Å**, with 27/30 cells improving. Native archived test/fresh/close force errors were **36.318/37.201/81.897** after calibration, compared with **36.487/37.341/82.137** before. Native validation stress fell from **0.286 to 0.103 meV/Å³**. The calibrated weights took **13.992/13.868 ns/atom-step** against **13.897/13.818** in the bracketing original runs. Matrix-rounded fresh energy error rose from 0.220 to 0.312 meV/atom. [Calibrated fast checkpoint](weights/water_compact_4p3_calibrated.loupt)

### Four learned radial functions in the first layer

The eight-basis model uses eight first-layer distance functions per neighbor. I replaced them with four learned linear combinations of the eight original functions. H/H, H/O, O/H and O/O share the same four functions, as do angular orders 0, 1 and 2. Species- and angular-order-specific coefficients mix the four radial responses into the original 16 channels. The four functions and their derivatives compile into one 64-interval table. The forward pass and the force derivative read the same table. [Private inference engine and build](diagnostics/radial-engine/README.md) · [Training and conversion](diagnostics/compression/README.md)

I initialized the shared subspace on 45 training geometries by fitting both the radial responses and their Cartesian derivatives, then fitted the complete student for 160 epochs on 540 training frames. The matched control used the ordinary first four distance functions and refitted their coefficients. On a disjoint 45-frame geometry check, the learned subspace reconstructed the parent fields to 4.07% relative RMS and their Cartesian Jacobians to 8.77%, compared with 4.32% and 9.99% for the control. Before refitting the full student, their native validation force errors were **117.20** and **74.57 meV/Å**, respectively. The ordering of these zero-shot force errors illustrates the limits of using internal reconstruction scores to choose a model.

After training, the learned basis gave **32.411 meV/Å deployed validation** at **15.232 ns/atom-step**, versus **32.736** at **15.073** for the matched conventional basis. That is a 0.325 meV/Å gain at a 1.06% longer step. Native archived test/fresh force errors were **32.476/33.294**, compared with **32.556/33.400** for the control. The original eight-basis calibrated model reached 31.510 deployed at 18.479 ns/atom-step in a separate timing block. The reduced model retains much of its accuracy at lower cost. The compact model requires the matching sidecar. The dense equivalent runs in the standard native evaluator. [Compact checkpoint](weights/water_radial4_table.loupt) · [Learned radial basis](weights/water_radial4_basis.txt) · [Dense equivalent](weights/water_radial4_dense.loupt)

The four-function fit also accepted the pressure calibration at the original 36-coefficient table width. It gave **32.4032 meV/Å** on deployed validation and **32.5269 meV/Å** on the 60-cell deployed test. On the fresh native sample the pair calibration changed energy/force/stress from **0.2073/33.2939/0.3221** to **0.1999/33.2896/0.1062**. The previously reported s23n05w native errors on those same frames were **0.1908/34.0798/0.4315**. Fresh energy slightly favors s23n05w. Direct deployed force error on those 16 new teacher frames was **33.3352 meV/Å** for the calibrated four-function model versus **34.2603** for s23n05w. In a single forward/reverse timing block, s23n05w, the four-function model and its calibration averaged **14.9315, 15.2166 and 15.2854 ns/atom-step**, respectively. The calibrated model cuts deployed validation force error by 3.16% for a 2.37% increase in step time against s23n05w. [Standard native evaluation](weights/water_radial4_calibrated_dense.loupt) · [Compact timed model](weights/water_radial4_calibrated_table.loupt) · [Required sidecar and loading instructions](weights/README.md)

### Wave 15 force evaluation

The saved Gram-off s31n19w retains `l2_rv=4`, `l2_rq=3` and `l2_skip=1`. Its broader changes include a 32-unit second readout, 12 second-layer radial functions, directed species-pair weights and the additional third-order terms. The older control is the saved s29n04w8. Each measurement used the actual fitted weights. The local DG2 force kernel reached **18.7800** meV/Å against the teacher on all 30 validation cells, compared with **20.4800** for s29n04w8. It improved all 30 individual frames. The fresh teacher trajectories gave **19.124** for s31n19w in native FP32.

A–B–B–A whole-MD times were **39.0794/39.2952** ns per atom-step for Wave 15 and **36.0087/36.1638** for the control. These are an 8.30% error reduction and an 8.59% increase in step time. Endpoint NVE energy changes were −0.0507/−0.0510 meV/atom and −0.0477/−0.0488, respectively. They exceed the 0.010 meV/atom observed in the earlier ws27 timing set on other models. A 300-step endpoint difference does not establish a sustained drift rate. The native FP32 checkpoint gave 18.802 on the archived test. Its rounded-matrix trainer result is distinct from the direct deployed-kernel result. [Local speed and accuracy record](../../.tmp_o/design_wave15)

The direct deployed-kernel test across 60 held-out cells gave **18.8025 meV/Å** for the recovered checkpoint. Jointly recalibrating its longer 5.5 Å pair table then reduced native FP32 validation/test F to **18.6683/18.7108**. On the fresh two-trajectory test, E/F/stress changed from **0.1570/19.1238/0.3389** to **0.1095/19.0363/0.1039**. The calibrated 48-frame close-contact split gained on force and stress, while energy RMSE rose from 0.2276 to 0.2487 meV/atom. The 39.19 ns timing above belongs to the recovered original weights. [Calibrated checkpoint](weights/s31n19w_calibrated.loupt)

On direct deployed evaluation of the 60-cell archived test, the control scored **20.6522** and Wave 15 scored **18.8025**. Every held-out cell improved, with individual reductions of 1.03–2.74 meV/Å. The recovered checkpoint completed graph-on memcheck at 5,184 atoms with zero errors and graph-off racecheck at 648 atoms through four forced-rebuild steps with zero reported hazards. The workspace engine now dispatches this Gram-off H2=32 shape. [Timing, parity and sanitizer checks](diagnostics/compression/wave15-qualification.json)

### Fitting the deployed force calculation

The native calibration improved physical stress but made deployed validation forces worse. To fit the path used for MD, I exported the deployed parent forces on 48 prespecified training cells (28 target, 12 hot, 8 close) and fitted the pair potential using the 128-interval cubic response as a function of squared distance. The energy and stress terms still use the full 540-frame native training set. The degree, regularization and relative loss weights were fixed to the earlier Wave 15 fit. The deployed validation error fell from **18.7800 to 18.7247** with 28/30 cells improving. On the 60-cell archived test, deployed error fell from **18.8025 to 18.7665** and 46 cells improved. Matched whole-MD means were **39.3320** for the original and **39.1541 ns/atom-step** for the refit. The 0.45% timing difference is small relative to variation across timing blocks. Fresh native stress changed from **0.3389 to 0.1141 meV/Å³**, while fresh native force changed from **19.1238 to 19.1912 meV/Å**. Running the actual deployed engine on those same 16 fresh frames gave **19.1316 to 19.0892 meV/Å**. [Training-force export](diagnostics/calibration/export_deployed.py) · [Deployed-response fit](diagnostics/calibration/deployed_fit.py) · [Weights](weights/water_wave15_deployed_fit.loupt)

### Compressing the 32-unit readout

I measured the effect of deleting each readout unit on the joint energy, force and stress loss, using 36 training frames. Deleting a unit from both species and compensating the surviving linear coefficients gave **20.332 meV/Å** native validation at 16 units. The equal-size magnitude control gave **30.345**. Fitting the compressed coefficients directly to the teacher during deletion gave **20.337**. The predeclared validation comparison selected the parent-imitation fit for another 160 epochs on the 540 training frames. [Selection and reproduction](diagnostics/compression/README.md)

The resulting 9,240-parameter checkpoint scored **19.060 deployed validation**, **19.023 native archived test** and **19.291 native fresh**. The matched whole-MD means were **38.048 ns/atom-step** at 16 units and **39.278** at the parent's 32 units. That exchanges 0.280 meV/Å of deployed validation accuracy for a 3.13% shorter step. Halving the readout leaves the expensive neighbor work in place. [Compressed checkpoint](weights/water_wave15_pruned16.loupt) · [Fresh teacher fixture](diagnostics/water/fresh96637.xyz.gz)

### Standalone geometry and hot oxide

The water bond model responds to O–H stretch and bend, the distance and orientation of the opposite oxygen, and interactions between neighboring oxygen pairs. The fitted version, the orientation control and the feature-level ablations are documented in the architecture review. Final force error remains over twice the 40 meV/Å retention threshold. The 2.63 ns/atom force-only pilot for the 50 linear edge features cannot be used as timing for the complete nonlinear model. [Architecture, controls, and runnable predictor](design.md)

For SrTiO₃ the cheap s21n20 and under-20 s22n36 both failed all six blocks in the 900→5,000 K ramp. A terminal readout refit with a small amount of hot data brought s21n20 from 9.193 to 1.374 eV/Å on the held-out hot snapshot set, and its normal validation force error went from 38.26 to 39.20 meV/Å. The s22n36 refit obtained 2.083 eV/Å on hot snapshots and 19.55 meV/Å on normal validation. Both refits also failed all six ramp blocks. The protocol used 320 atoms, three seeds, two blocks per seed, 4 ps per block, 1 fs per step and the same Langevin schedule. The historical melt-trained controls `kn0`, `kn1`, and `kn2` each completed six of six. [Historical stability trials](../loup-t-ideas-to-try.md)

| SrTiO₃ model | Cold validation / test force RMSE (meV/Å) | Fresh hot force RMSE (eV/Å) | Matched heating blocks completed |
|---|---:|---:|---:|
| Cold-trained s21n20 | 38.260 / 30.202 | 10.528 | 0/6 |
| Same weights, cap the learned cation distances | 38.260 / 30.202 | 0.565 | 3/6 |
| Same weights, cation and O–O caps plus extended O–O repulsion | 38.260 / 30.202 | 0.604 | **6/6** |
| Archived melt-trained s20n19, rerun with the same protocol | 14.912 / 11.881 | 0.109 | **6/6** |

The cation-only variant allowed an O–O approach to 0.535 Å during a failure. The joint fix caps the learned O–O distance below 2.12 Å and extends the physical O–O screened repulsion to 2.12 Å. It uses the same learned parameters. Its shortest contact over all six blocks was **1.359 Å**, its maximum force component was **28.71 eV/Å**, and endpoint temperatures were **4,527–5,394 K**. The stricter repulsion slightly increases hot snapshot force RMSE relative to the cation-only cap. The 24 ps of accumulated ramp time establish short-ramp stability. The modified oxide operator still needs a production-engine throughput measurement. [Reproduction, checkpoints and finite differences](diagnostics/oxide/README.md)

The worst 1% of s21n20 hot atoms contributed 98.93% of squared force error. The largest opposing force errors occurred on close Ti–Sr and Ti–Ti contacts. A compact, distance-gated cation pair fit brought 9.193 to 2.243 eV/Å on hot validation and 12.053 to 2.340 on an independent hot confirmation. Its support was empty on every cold validation and test frame. The fitted pair correction became strongly attractive below the sampled separations. It serves as a diagnostic of the missing short-contact physics.

### Conservative short-contact geometry for SrTiO₃

The oxide variant changes the distance presented to the learned geometry for Ti–Ti, Ti–Sr and Sr–Sr contacts. It keeps the true interatomic separation in the physical repulsion. For each of these species pairs, use the physical distance above its threshold, respectively **3.44, 2.80 and 3.23 Å**. With transition half-width $w=0.10$ Å and upper threshold $r_c$, the effective radius below the threshold is

\[
t=\max(0,(r-r_c+2w)/(2w)),\qquad \bar r=r_c-w+w t^3(2-t).
\]

The effective bond vector is $(\bar r/r)\mathbf r$. Its Jacobian multiplies the radial derivative by $d\bar r/dr$ and each transverse derivative by $\bar r/r$. The inference prototype applies the transpose of that Jacobian to the energy gradient and computes the virial using physical vectors. At the two transition boundaries the effective radius has continuous first and second derivatives. This retains orientation information in a short contact while flattening the unsupported radial extrapolation.

With the **original s21n20 weights**, typical validation and test E/F/stress were unchanged to the reported precision. On the disjoint hot sets, force RMSE fell from **9.193 to 0.546** and **12.053 to 0.556 eV/Å**. For one configuration deliberately containing both a fully capped pair and a pair inside the transition, double-precision finite differences verified the force to $5.4\times10^{-9}$ eV/Å and the virial to $1.13\times10^{-6}$ eV. Hot snapshot agreement and heating-ramp survival are separate measurements. [Finite-difference components](diagnostics/oxide/cap-finite-differences.json)

Two independently generated teacher trajectories supplied 16 further snapshots at 4,000 and 5,000 K. On these frames the cap reduced s21n20 force error from **10.528 to 0.565 eV/Å**, and s22n36 from **30.393 to 0.487**. The previously trained melt controls were substantially more accurate on these same fresh frames. s20n19 gave **0.1091 eV/Å** with cold validation/test **14.912/11.881 meV/Å**. s20n20 gave **0.0949 eV/Å** with cold **12.191/9.594 meV/Å**. Earlier whole-MD timing of the actual s20n19 weights was **2.8124–2.8131 ns/atom-step on B200** and **6.0891–6.0901 on A100-80GB** at 320,000 atoms. Those GPU times come from the earlier ws20 study. [New hot data and model comparisons](diagnostics/oxide/oxide-results.json)
