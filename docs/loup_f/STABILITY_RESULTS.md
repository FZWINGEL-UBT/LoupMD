# Loup-F stability: shifted core, hot data and integration

## Beyond the gate: does the spline gain survive to 100 ps?

No. [All 18 matched Si₁₂O₄ traces](drift125.csv) use the MatPES
head and 300 K initial velocities, 1 fs, 0.5 Å skin, 100,000 physical
steps. One further velocity per fit (42/99, 43/102, 44/105), same
binary for each matched pair. The peak is measured every step, not
just at the 250-step print stride. Compare to 0.02 as a diagnostic;
these runs are **not** 10 ps gate results.

| Method | Calls | V35 peaks (meV/atom) | V37 peaks (meV/atom) |
|---|---:|---|---|
| HM4 | 200,002 | .04391, .04683, .08440 | .03792, .05208, .04807 |
| LOB4 | 300,002 | .03326, .03391, .04965 | .04773, .02205, .03254 |
| 4MN | 500,001 | .01248, .01485, .04747 | .02216, .00890, .02213 |

Even 4MN exceeds the reference level on three starts. Do not infer
a reliable long-time solution from higher order, extra calls, or
interior smoothness. The 100 ps experiment changes initial conditions
as well as duration relative to the 10 ps experiment below. Neither
establishes how much of the long-run error is FP32 force noise.

## Quintic versus cubic at 1 fs

Replace only the first-stage cubic functions in the V35 experiment
below. Same motion, inputs, 300 K initial velocities 93–98 and raw
10 ps threshold. [144 V37 trajectories](quint123_dyn.csv), three
separate fits per method. Count repeated velocity seeds across fits as
matched starts, not independent initial conditions.

| Method | STO-40 passes /18 | Si₁₂O₄ passes V35 → V37 /18 | V37 worst Si₁₂O₄ peak, meV/atom |
|---|---:|---:|---:|
| Verlet | 10 | 0 → 0 | .95136 |
| HY4 | 18 | 8 → 17 | .02131 |
| HM4 | 18 | 7 → 17 | .02496 |
| LOB4 | 18 | 18 → 18 | .01032 |

HY4 misses on fit 42, HM4 on fit 43. There is no single two-force
method passing all starts. Do not select an integrator per trajectory.
The comparison changes the learned PES as well as interior smoothness.
It neither establishes a cause nor qualifies the [V37 clock](quint123_ada.csv).

## Equal-weight midpoint quadrature does not replace LOB4

**Reject HM4 for deployment.** Test the [two-force recurrence](../../tools/loup_f_md/README.md#experimental-two-force-hybrid-at-1-fs)
against HY4 with the same three E12 P14 fits of each model and the
same velocities 93–98 as Verlet and LOB4. One case per fit, velocity
and cell. Same physical 10 ps, 1 fs, 300 K initial, no rescaling.
The extra oscillator test gives state errors 1.898e−6 and 1.204e−7
at 96 and 192 steps over the same interval. Both GPUs pass the
three-step HY4 startup comparison, 32-step graph/eager replay and
memcheck, racecheck and synccheck. This does not predict stiff MD.

| Method | Calls incl. startup | V32 Si₁₂O₄ passes /18, peak | V35 Si₁₂O₄ passes /18, peak | V32 / V35 STO-40 passes /18 |
|---|---:|---:|---:|---:|
| Verlet | 10,001 | 0, .73432 | 0, 1.36427 | 7 / 8 |
| HY4 | 20,002 | 15, .02587 | 8, .04297 | 18 / 18 |
| HM4 | 20,002 | 15, .03023 | 7, .03781 | 18 / 18 |
| LOB4 | 30,002 | 18, .01257 | 18, .01392 | 18 / 18 |

Worst physical peak in meV/atom, limit 0.02. [HY4 and HM4](hm121_dyn.csv)
share input and checkpoint hashes with the rows below. On V35 Si₁₂O₄,
the worst absolute fitted slope falls .00504 → .00174 meV/atom/ps,
but fewer runs pass. Reducing the response to one frequency is
insufficient. There is also a consistent difference between fits
using global polynomials and cubic splines. This is not a controlled
isolation of continuity at the knots: the trained potentials differ.

**Full cost** on 5,000 moving STO atoms, RTX 4000 Ada, same E12
seed-44 checkpoints, 1 fs, velocity 42, 250 warm + 9,750 timed steps,
ABBA/BAAB and swapped argument order. [HM4](cubic121_hm.csv) V32/V35
375.05/299.15 and [LOB4](cubic120_lob.csv) 554.29/440.46 ns/atom-step.
Peak sampled device usage 221,315,072 / 219,217,920 bytes respectively.
All clock legs pass the large-cell gate; repeated timings are not
independent velocities. Compare [single-force times](cubic115_ada.csv)
separately: the V35 LOB4 clock is about 2.84× the 5 ps Verlet clock,
not a force-kernel speedup. Integration protocols are not interchangeable.

## Spline replication at 1 fs

Re-run unrelaxed STO-40 and Si₁₂O₄ on velocities 93–98. All entries
are 10 ps, 300 K initial, no damping, peak physical energy excursion
over all endpoints in meV/atom, unchanged 0.02 cutoff. **LOB4 costs
30,002 evaluations, Verlet 10,001.** Do not mix the former's physics
with the latter's timings.

| Fit | STO-40 Verlet passes, peak | Si₁₂O₄ Verlet passes, peak | LOB4 passes both, worst peak |
|---|---:|---:|---:|
| [V32 P14 E12 seed 42](cubic117_dyn.csv) | 2/6, .02787 | 0/6, .60328 | 12/12, .00520 |
| [V35 P14 E12 seed 42](cubic117_dyn.csv) | 1/6, .02560 | 0/6, 1.36427 | 12/12, .01069 |
| [V32 P14 E12 seed 43](cubic117_dyn43.csv) | 2/6, .02444 | 0/6, .73432 | 12/12, .01257 |
| [V35 P14 E12 seed 43](cubic117_dyn43.csv) | 3/6, .02734 | 0/6, .89331 | 12/12, .01392 |
| [V32 adaptive E12 seed 42](adapt117_dyn.csv) | 3/6, .02378 | 0/6, .90081 | 12/12, .00832 |
| [V35 adaptive E12 seed 42](adapt117_dyn.csv) | 1/6, .02799 | 0/6, .62619 | 12/12, .00700 |
| [V32 P14 E12 seed 44](cubic115_dyn.csv) | 3/6, .02727 | 0/6, .69659 | 12/12, .00374 |
| [V35 P14 E12 seed 44](cubic115_dyn.csv) | 4/6, .02543 | 0/6, .89778 | 12/12, .01040 |
| [V32 P14 E100 seed 42](long111_dyn.csv) | 1/6, .02875 | 0/6, .77666 | 12/12, .00647 |
| [V32 adaptive E100 seed 42](support105s42_dynamics.csv) | 3/6, .02733 | 0/6, .82909 | 12/12, .00813 |

For the V35 pilot at velocity 42 on STO-40, even the FP64 fixed-list
oracle misses at .022577 (step 8,031; fitted slope +.0000334 meV/atom/ps).
The production peak was .023068. FP32 and list rebuilds are not required
for the miss. Small fitted drift does not imply a small excursion.
Neither these outcomes nor the [paired force results](PRETRAINING_LONG.md#replicating-the-spline-screen-with-and-without-transport)
is a long-trajectory qualification.

## Does pre-contraction Relay fix the STO frequencies?

No. [All 54 spectra](field59_phonon.csv) use the same three
[NIMS](https://mdr.nims.go.jp/) finite-displacement structures, both
heads and all nine [matched final checkpoints](field59_selection.csv).
Use the same commensurate-q comparison below, not an absolute validation
of MatPES PBE against PBEsol. STO, MatPES head, three fits per arm:

| 12 epochs | RMS frequency error, THz | Signed bias, THz | Mean upper frequency, THz | 40-atom Verlet passes |
|---|---:|---:|---:|---:|
| V24 | 1.583 | −0.813 | 20.780 | 0/9 |
| V26 scalar | 1.578 | −0.824 | 20.862 | 1/9 |
| V26 polar | 1.577 | −0.809 | 20.729 | 5/9 |

All nine miss the three reference modes below −0.5 THz; the reference
upper frequency is 24.645 THz. Polar raises the upper frequency in two
pairs and lowers it in the third. Its seed-44 fit passes two velocity
starts yet has the **worst** polar frequency error (1.911 THz). This
diagnostic neither explains the excursion changes by uniform softening
nor establishes that the dynamics are accurate. Keep the 0.02 meV/atom
gate at 1 fs and the independent frequency check.

## Off-centre reflected probes at 1 fs: LOB4

**96/96 pass the original peak test for this integrator**, not Verlet.
Use the [native recurrence](../../tools/loup_f_md/README.md#experimental-reflected-lobatto-probes-at-1-fs)
with `--mode nve --integrator lob4 --head matpes --dt-fs 1 --temp 300
--steps 10000 --every 250 --skin 0.5`. Score actual PE + KE at every
endpoint including startup. No rescaling, fitted correction or exclusions.
Evaluate 30,002 full forces (HY4: 20,002; Verlet: 10,001). Count the
initial and startup evaluations and check list expiry at each probe.

[LOB4 results and hashes](lob4_dynamics.csv) match all 72
[HY4 trajectories](hy4_dynamics.csv) by input, checkpoint and velocity
seed. Trained V19 original/expanded, both seed-42 selected and final,
both seed-43 final. Unrelaxed cells; same 10 ps, same 0.02 meV/atom
threshold. Add 24 starts using both seed-44 finals and velocities 69–74.

| Cell, matched starts | HY4 → LOB4 passes | Median peak, meV/atom | Worst peak | Worst absolute fitted slope, meV/atom/ps |
|---|---:|---:|---:|---:|
| Si₁₂O₄ | 31 → 36 / 36 | 0.01132 → 0.00350 | 0.02636 → 0.00953 | 0.002478 → 0.000786 |
| STO-40 | 36 → 36 / 36 | 0.000546 → 0.000448 | 0.000854 → 0.000703 | 0.0000473 → 0.0000200 |

32/36 Si₁₂O₄ peaks and 29/36 STO peaks decrease. Neither extra
cohort raises the worst peak. Across all 96, nearest contacts including
probes were 1.352 and 1.684 Å respectively. These are development
replications, not a held-out chemistry suite or long-time stability proof.
At fixed oscillator duration, 48→96 steps reduce the state error
3.498e−5→2.197e−6 and peak 5.259e−6→3.063e−7. Reversing the full
extended state returns to within 4.45e−16; restarting with positions and
velocities alone is **not** that inverse.

[LOB4 clocks](lob4_ada.csv), **separate short V19/V24 seed-42 fits**,
RTX 4000 Ada, same mirrored order and inputs as the width study.
At 5,000 atoms: 442.46/523.14 ns/atom-step (10 ps, all 16 pass).
At 40 atoms: 10,034/10,822 ns/atom-step over 22,500 steps for timing;
these are not counted as 10 ps tests. Both workloads discard 250 warm
steps, then record exactly three force graph launches per timed step.
Do not report Verlet throughput alongside a LOB4 qualification.

[Additional 72 starts](lob4_new.csv): same LOB4 recipe on the final
guarded V19 100-epoch and centered V24 12-epoch fits (seeds 42–44).
Six velocities per fit and cell, 93–110 and 75–92 respectively. All
pass; worst Si₁₂O₄ peaks 0.01222 and 0.00761 meV/atom. Neither cohort is
a V24 **100-epoch** test. These and the original 96 use the original
unsorted neighbor bins. Requalify after changing summation order.

### Trajectory reproducibility, precision and the 100 ps test

One STO-40 graph/eager replay first differed **before stepping**.
The atomic bin cursor permitted different orders within a bin. Use atom
order for the single-bin case and stable key grouping otherwise.
Verlet and LOB4 now agree between eager and graph through 32 steps with
multiple rebuilds on STO-40 and STO-5000, including velocities and forces.
Tested queued sm120 V24/V25 and Ada V19/V24/V25. This is not a general
bitwise energy guarantee: on the large long-V24 start, the PE difference
reached 1.46e−15 eV/atom. [Same 72 starts after sorting](lob4_stable.csv):
72/72 still pass, but 36 peaks change. These are not 72 new starts.

**Precision is a separate release blocker.** Compare 14 trained
checkpoints × graph, eager, four imposed separations (0.7/0.8/0.9/1 Å)
and two real close contacts. [Stable grouping](bins49.csv) passes
110/112 vs 108/112 in the concurrent control. Guarded V19 seed 43 still
misses twice (stress 1.998e−7 eV/Å³). The tolerance includes three times
a separate FP32 oracle's discrepancy; its reduction order can change
a marginal verdict even if the native result is identical. Retain all
runs and the absolute errors, not the most favorable pass count.

[Separate unsorted diagnostic](radial48.csv): store the FP64 squared
distance minus its FP32 reconstruction in the fourth displacement lane.
Restore it for FP64 basis evaluation before projection, keeping FP32
directions. `s1` applies the correction only in S1; `phase` applies it
in both stages; `pair` also accumulates projections in FP64. Median
maximum stress errors (10⁻⁷ eV/Å³) 0.813 → 0.350/0.368/0.335; median
force discrepancies (10⁻⁶ eV/Å) 1.438 → 0.983/1.001/0.776. All variants
still miss both seed-43 probes. No switch to these slower arithmetic
paths on this evidence. [Long seed 42](bins49_long42.csv): the new V24
fit also misses 0.7 Å force parity with both bin orders.

[Ada arithmetic follow-up](center74.csv), **17 distinct trained
checkpoints** with stable bins × the same eight probes × four builds.
`recompute` is native FP32. `center` precomputes the S1 unwarped
Chebyshev coordinate `2r²/rc1²−1` in FP64, stores one float in the
unused fourth displacement lane, and evaluates the warp and envelope
in FP32. `angular` applies a compensated Newton correction to reciprocal
length and uses the direct radial gradient `2d` rather than reconstructing
it via the unit vector. Keep the independent FP32 oracle and all gates.

| Variant | Failures / 136 | Median F RMSE, µeV/Å | Median max S, µeV/Å³ | Worst F RMSE, µeV/Å |
|---|---:|---:|---:|---:|
| Recompute | 11 | 1.315 | 0.0944 | 56.44 |
| Center | 4 | 1.343 | 0.0491 | 167.14 |
| Angular | 10 | 1.320 | 0.1000 | 52.41 |
| Both | 7 | 1.300 | 0.0524 | 171.23 |

Reject the substitution. Centering helps typical stress but worsens
the worst compressed force. `res15-42` at 0.7 Å passes the adaptive
FP64 comparison for center but fails the independent energy difference
(0.001315 eV/Å on the selected component). Count the complete check,
not just its first line. Neither the FP32 baseline nor this diagnostic
qualifies the whole matrix.

**Longer is not equivalent to more independent 10 ps runs.**
[100 ps from velocity seed 93](drift49.csv), fixed 1 fs, 300 K initial
conditions, MatPES head, guarded final seed 42. Every step contributes
to the absolute peak and fitted slope. The 10 ps gate is not applied
to a different horizon.

| Si₁₂O₄ | Peak meV/atom | Slope meV/atom/ps | Forces including startup |
|---|---:|---:|---:|
| V19 LOB4 | 0.04409 | −0.000364 | 300002 |
| V19 4MN | 0.01556 | −0.000054 | 500001 |
| V24 LOB4 | 0.02075 | −0.000177 | 300002 |
| V24 4MN | 0.00756 | −0.000050 | 500001 |

STO-40 stays below 0.00092 for all four trajectories. Use 4MN as
the long-horizon comparator. This single paired start per model does
not establish a drift law or qualify either for arbitrary durations.

[Two more trained seeds on Ampere](drift52.csv) add four Si₁₂O₄
starts, one per fit, not independent samples of a single PES. Across
the six paired starts, LOB4 has a negative slope in all six and goes
above 0.02 in three. 4MN stays below it in all six (worst 0.01890).
[Stable Ada V24 replay](scale3_lob_ada.csv) still passes **36/36**
actual 10 ps gates, worst 0.01007. Do not count repeat runs on different
hardware as new initial conditions. [Seeds 43–44 numerical checks](bins49_long4344.csv)
pass 16/16 stable, 15/16 unsorted: the latter misses 0.7 Å on seed 44
(1.0378e−7 vs 1e−7 stress). [Separate precision comparison](radial48_long4344.csv)
accepts even the unsorted control with the same absolute error against
a different FP32 oracle limit. No evidence that this marginal flip fixes
the underlying arithmetic.

### Is the S1 polynomial or the compiled site matrix responsible?

[RTX 4000 Ada](phase85_ada.csv), 15 fitted checkpoints × eight probes.
`fold` forms the element-specific first-layer matrix in FP64, then
casts to FP32. `phase` stores the residual of r² in the fourth
displacement lane, restores r² and computes the cutoff and warped
coordinate plus derivatives in FP64, then runs the Chebyshev recurrence
in FP32. `both` combines these. `full` additionally uses FP64 through
the S1 recurrence; projections and the remaining kernels still use
FP32. No changes to the derivative or oracle criteria.

| Variant | Passed | Median F RMSE, µeV/Å | Median max S, µeV/Å³ | Mean signed F, µeV/Å |
|---|---:|---:|---:|---:|
| Native | 114/120 | 1.406 | 0.0880 | −0.052 |
| Fold | 115/120 | 1.353 | 0.0805 | −0.044 |
| Phase | 117/120 | 1.413 | 0.0434 | −0.172 |
| Both | 118/120 | 1.334 | 0.0396 | −0.189 |
| Full | 119/120 | 1.041 | 0.0355 | −0.142 |

The mean gives equal weight to each probe's mean discrepancy along the
FP64 component sign. Full lowers peak force RMSE 36.51 → 19.67 µeV/Å,
but misses stress on V30 rank eight E100 at 0.7 Å (1.2364e−7 vs
1e−7). Importantly, the independent FP32 oracle yields **different**
3× tolerances across runs. Re-evaluating the recorded discrepancies
using the native run's limits gives 114 / 114 / 118 / 117 / 120,
not a replacement for the live gate. [Local smoke](phase85_local.csv):
seven fits × eight probes, 54 / 52 / 56 / 56 / 56 pass. No timing
claim, no default change, and no implication for integration errors.

[Seven further fits on Ada](phase89_ada.csv), same eight probes
and order of methods: live passes **53, 56, 56, 55, 55 of 56**.
Nominal, eager and 0.7 Å fail on the native E100 rank 16. Combined
fold + phase misses the warped rank-16 0.7 Å force; full misses
the unwarped transport control's 0.8 Å stress. Full reduces median
force discrepancy from 1.675 to 1.263 µeV/Å but the peak is still
39.33. At the absolute floors alone the counts would be 34, 38,
44, 49, 49; diagnostic only. Do not select a precision default
from live pass count on this cohort.

### Why change where forces are evaluated?

[Step-resolved Si₁₂O₄ traces](phase_error.csv), matching initial position,
velocity and force hashes. `old`, `best`, `fresh`, `new` denote original
42 final/54, expanded 42 selected/60, expanded 43 final/68, expanded 44
final/71 (training fit / velocity). Three known HY4 misses and one
different fit. Repeat with `--every 1 --trajectory NEW.xyz`. Use unwrapped
positions and the physical velocities, masses and forces in consistent
units. For central derivative D of order 4, 6 or 8, over steps 4–9996:

```text
D(PE+KE) = (D PE + F·D x) + (D KE − Mv·D v)
         + F·(v − D x) + (Mv·D v − F·v)
```

Check the identity to 2e−11 meV/atom per step. Fit the slopes of
cumulative residuals as diagnostics only. Verlet's energy oscillations
correlate 0.977–0.997 with the leading kick-drift-kick expression
`h² (v·D F/12 + F·M⁻¹F/24)`. The ratio of raw energy slope to
cumulative first-term slope at order eight is +1.02…+1.07 for SY4,
−0.51…−0.38 for HY4 and −0.54…−0.26 for HFG4. This sign change
motivated testing the response to one cycle per step. LOB4 reduces
absolute slopes on the three selected HY4 misses but its ratios
(−0.27…+0.08) **do not** track a single-frequency quadrature factor.
Aliasing is a hypothesis, not a complete explanation. No shadow
Hamiltonian enters the gate.

## Three fresh forces per step: shifted midpoint at 1 fs

`--mode nve --integrator hfg4` tests a symmetric, fourth-order,
**not symplectic** [Hessian-free force-gradient splitting, Eq. 24](https://arxiv.org/html/2403.10370v2#S3.E24).
Restore the physical position after evaluating the shifted force; no
shadow-energy substitution. Includes an initial force, 30,001 total for
10 ps, 0.5 Å skin, 300 K initial velocities, MatPES head. Test the same
0.02 meV/atom peak excursion at physical steps as for the other methods.
A pass here cannot qualify single-force Verlet.

- [Five checkpoints × two cells × six velocity seeds (42–47)](hfg27.csv):
  30/30 STO-40, worst 0.000809 meV/atom. Only 27/30 on unrelaxed
  Si₁₂O₄, worst 0.02505, max absolute fitted slope 0.002843 meV/atom/ps.
- [Three expanded-pool V19 fits × two cells × six starts (45–50)](hfg27low.csv):
  18/18 STO-40, **16/18** Si₁₂O₄ (worst 0.03449). Count 0.0200009 as
  a failure; do not round before applying the gate.

Across the 48 Si₁₂O₄ starts the median final kinetic temperature was
1,947 K vs 306 K on STO. The unrelaxed `mp-32566` start has nonzero
DFT forces. Potential energy release is not itself a failure of *total*
energy conservation, nor does a good total-energy trace validate that
release against DFT. Do not select easy velocities.

### Matched expanded V19 integrators

Same 36 starts in each row: 3 checkpoints × 6 velocities (45–50) ×
2 cells. Identical checkpoint, XYZ and executable hashes, physical
endpoints every 1 fs, 10,000 steps. The peaks are **worst cases** in
meV/atom, not final errors or fitted slopes.

| Method | Force calls per run | STO pass / peak | Si₁₂O₄ pass / peak |
|---|---:|---:|---:|
| [Verlet](verlet30.csv) | 10,001 | 6/18 / 0.02640 | 0/18 / 0.80719 |
| [SY4](sy430.csv) | 10,013 | 18/18 / 0.00158 | 0/18 / 0.10279 |
| [HFG4](hfg27low.csv) | 30,001 | 18/18 / 0.00072 | 16/18 / 0.03449 |
| [MA4](ma430.csv) | 40,001 | 18/18 / 0.00062 | 18/18 / 0.01217 |
| [4MN](four_mn30.csv) | 50,001 | 18/18 / 0.00055 | 18/18 / 0.00524 |

MA4 uses the fewest force evaluations of the methods that clear this
panel, but [failed an earlier checkpoint](ma4_unseen.csv). Keep 4MN
as the numerical reference. Neither result clears single-force deployment.
The HFG4 row is the second cohort above, not another 36 runs.

### Long V19: fresh starts at 1 fs

[120 more 10 ps trajectories](skew19long_dynamics.csv) with identical
starts across methods, velocities 51–56, 300 K initial, final epoch 100
and validation-selected epoch 93 of the same fit. MatPES head. Count
every peak, not just endpoint drift. Same 0.02 meV/atom limit.

| Method | STO-40 | Si₁₂O₄ | Worst peak (meV/atom) | New forces/step |
|---|---:|---:|---:|---:|
| Verlet | 1/12 | 0/12 | 0.64775 | 1 |
| SY4 | 12/12 | 0/12 | 0.07547 | 1 after startup |
| HFG4 | 12/12 | 10/12 | 0.02404 | 3 |
| MA4 | 12/12 | 12/12 | 0.01114 | 4 |
| 4MN | 12/12 | 12/12 | 0.00713 | 5 |

HFG4 misses two additional Si₁₂O₄ starts on the final checkpoint.
Keep MA4 as the least costly passing method **on this panel**, not
as a single-force result. Neither an integration pass nor accurate
derivatives certify the potential: the [phonon challenge](skew19long_phonons.csv)
still has missing and spurious imaginary modes.

### Expanded V19: independent starts at the same timestep

[120 more 10 ps trajectories](growlong_dynamics.csv) with seed-42
V19 trained on the expanded pool, EMA at epochs 100 and 55 (validation
selection), six new velocity seeds 57–62 per cell and checkpoint.
The same physical energy, 1 fs endpoints, 0.02 meV/atom excursion
limit and original initial structures. Worst absolute peaks in meV/atom:

| Method | STO-40 passes / peak | Si₁₂O₄ passes / peak |
|---|---:|---:|
| Verlet | 4/12 / 0.02916 | 0/12 / 0.72130 |
| SY4 | 12/12 / 0.00175 | 0/12 / 0.14688 |
| HFG4 | 12/12 / 0.00083 | 12/12 / 0.01827 |
| MA4 | 12/12 / 0.00064 | 12/12 / 0.01121 |
| 4MN | 12/12 / 0.00065 | 12/12 / 0.00557 |

HFG4 clears this sample with three new forces, but not the preceding
one. MA4 and 4MN still need four and five respectively. Do not combine
these pass counts with the single-force speed measurement or use
checkpoint selection to declare the integration problem solved.

### Can two new force evaluations replace HFG4's three?

[Reflected midpoint (HY4)](../../tools/loup_f_md/README.md#experimental-reflected-midpoint-at-1-fs)
uses HFG4 for the first 1 fs step, then reflects the previous off-grid
probe through the current endpoint with an acceleration correction.
Hypothesis: retain fourth-order accuracy with one less full force
evaluation per subsequent step. Reject as a substitute if **any**
10 ps peak exceeds 0.02 meV/atom. Measure actual physical PE + KE at
every endpoint, not shadow energy.

[72 trajectories](hy4_dynamics.csv). First 48: same checkpoint hashes,
input hashes, temperatures and seeds as the preceding two cohorts,
including both final and validation-selected weights. Use the same
`--mode nve --head matpes --dt-fs 1 --temp 300 --skin 0.5 --steps 10000
--every 250` and `--integrator hy4`. Counts include initialization.

| Method | Force evaluations | Passes / 48 | Worst peak, meV/atom |
|---|---:|---:|---:|
| Verlet | 10,001 | 5 | 0.72130 |
| SY4 | 10,013 | 24 | 0.14688 |
| HY4 | 20,002 | 45 | 0.02636 |
| HFG4 | 30,001 | 46 | 0.02404 |
| MA4 | 40,001 | 48 | 0.01121 |
| 4MN | 50,001 | 48 | 0.00713 |

Replication: final weights of the two seed-43 fits, velocity seeds
63–68, both cells. Another 2/12 misses on Si₁₂O₄, 12/12 passes on
STO. Across all 72 HY4 starts, worst absolute fitted slope
0.00248 meV/atom/ps. **Do not promote.** The harmonic trajectory is
fourth order, matches the discrete-mode solution and reverses to
within 3 × 10⁻¹⁶ in the oscillator check. That does not bound the
nonlinear drift or eliminate the alternating mode. Counts are not timings.

### Packed-force precision at fixed weights

Fifteen trained checkpoints, eight tests per checkpoint: STO-40 graph
and eager, synthetic 0.7/0.8/0.9/1.0 Å contacts, real close MatPES and
OMat24 frames. Native `--mode check`, including symmetries and
finite differences, original tolerances; `status=2` counts a miss.
Validation uses an independent FP64 evaluator and the same rule based
on the FP32 trainer error for every variant. The trainer uses atomic
reductions, so an individual numeric tolerance can vary between launches.
These include deliberately challenging checkpoints, not estimates of a
failure probability.

| Radial arithmetic | Passes | Median force discrepancy, µeV/Å |
|---|---:|---:|
| [Production FP32](rho28.csv), recompute r² from rounded coordinates | 111/120 | 1.559 |
| [Cache FP64-origin r²](rho28.csv), rounded once to FP32 | 109/120 | 1.479 |
| [Cached + FP64 basis](rho29.csv), FP32 projections | 115/120 | 1.045 |
| [Cached + FP64 projections](rho29.csv), FP32 basis | 115/120 | 1.391 |
| [Cached + both](rho29.csv), outputs still FP32 | 117/120 | 0.854 |

[Twelve other fitted checkpoints](rho29_hold.csv), same tests:
production → both 88/96 → 94/96. Median force discrepancy drops
1.450 → 0.841 µeV/Å but mean signed component discrepancy along the
reference sign moves −0.087 → −0.196 µeV/Å. Two synthetic contact
stress failures remain. No change to production arithmetic. This is
neither a timing nor evidence for improved trajectory conservation.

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

## Training on opposite displacements, not equilibrium assumptions

Atsushi Togo's [2018-04-17 PhononDB snapshot](https://github.com/WMD-group/phononDB/tree/b5fa78d25c2d983d8fdfaf4ce063d713a529bfc2),
CC BY 4.0, PBEsol. [Lock one parent and antipodal pair per formula](../../tools/loup_f_gate1/phonondb_pairs.py)
before reading forces. Exclude the NIMS and MD chemistries, evaluation
identities and anonymous counts of the 28 purged prototypes. No synthesized
zero forces, no energies and no teacher. The extra PBEsol head has **no
absolute energy calibration**. Do not rank phases with it.

6,977 TRAIN and 256 DEV formulas. DEV has 512 frames and 27,193 paired sites.
[Exposure](curvature_exposure.csv): 164 parents and 202 formulas occurred
in bp100 pretraining, 15 and 33 in [65,536 replay frames](../../tools/loup_f_gate1/phonondb_replay.py).
54 formulas are unseen by either source, **not** a prototype-disjoint test.
No corresponding exposure guarantee for releases. No independent lock opened.

[Score](../../tools/loup_f_gate1/score_curvature.py) the finite-displacement
response `−(F+ − F−)/0.02 Å` relative to DFT over all sites and axes.
This is one directional column per crystal, not a full Hessian. Report
RMSE in eV/Å², slope through zero, and longitudinal stiffness at the
displaced atom. Intervals use 4,000 paired formula draws. Pin the XYZ
and index, confirm both sites and all DFT labels before scoring. The
first named model defines the comparison. [Ten CPU release calculators](curvature_external.csv)
on identical frames: OAM-M 0.0882, DPA4C Plus 0.0983, DPA4 Mini 0.0534,
GRACE-3L 0.0484. These are not speeds or matched training budgets.

Start each trial from V14 epoch 100 EMA, seed 42. Same active architecture
and `--init-head pbesol=matpes`, ordinary MatPES then OMat24 then PBEsol
TRAIN pairs. Four epochs, batch 96, SOAP refresh 32, EMA 0.98, 12-site
denominator, E/F/S 1/20/100, all trainable. Use final EMA, never the best
absolute validation epoch. Per fit: 317,960 frame slots, 9,194,740 atoms,
151,978,696 / 286,679,408 directed edges, 3,316 updates. `control` masks
the pair loss but keeps the slots, shuffles, normalization and update count.

For the force residuals of the two signs, let `d=(e+ − e−)/2` and
`m=(e+ + e−)/2`. Minimize the specified weights on `d²` and `m²`.
The original panel columns are the **old heads**, not PBEsol.

| LR 0.0001 → 0.00001 | d² | m² | PBEsol F meV/Å | Response | Slope | General / rare / low meV/Å |
|---|---:|---:|---:|---:|---:|---:|
| Starting MatPES | — | — | 147.44 | 0.2407 | 0.865 | 230.01 / 387.24 / 166.41 |
| Replay control | 0 | 0 | 151.69 | 0.2297 | 0.874 | 230.95 / 390.73 / 168.24 |
| Absolute | 20 | 20 | 73.76 | 0.5041 | 0.658 | 244.25 / 404.48 / 151.20 |
| Weak absolute | .02 | .02 | 106.83 | 0.2550 | 0.851 | 230.83 / 390.80 / 167.06 |
| Difference | 20 | 0 | 172.72 | 0.1393 | 0.992 | 230.95 / 390.75 / 169.19 |
| Mixed | 20 | .02 | 111.19 | 0.1705 | 0.927 | 230.85 / 390.76 / 169.11 |

[Responses](response42_curvature.csv) · [errors](response42_force.csv)
· [paired changes from prior](response42_paired.csv) · [work](response42_curves.csv)
· [checks](response42_selection.csv) · [spectra](response42_phonon.csv).
Use `--paired-forces pbesol=delta --head-weight pbesol=20 --pair-center-weight .001`
for mixed. `masked/weak/mixed` refit E0 on replay. `preserve/fixweak/fixed`
repeat those three with `--keep-replay-e0`: the old initial validation
energies improve 142.77/85.60 → 131.54/81.52 meV/atom without changing
forces, but this does not remove replay regression. Compared with replay
alone, mixed improves OMat-head SiO₂ frequency RMSE 0.872 → 0.599 THz
and STO 1.024 → 0.989, but Si worsens 0.957 → 0.990. All three unstable
STO modes are still missed. Strong absolute fitting more than doubles
response error; **lower force error alone is not evidence for better phonons**.

**Quarter learning rate, retained E0** (`slow`): same schedule and work.
[Response](slow42_curvature.csv) · [errors](slow42_force.csv) · [intervals](slow42_paired.csv)
· [curves](slow42_curves.csv) · [checks](slow42_selection.csv). Initializing
PBEsol from **OMat24** instead trades off accuracy: mixed response 0.1925
→ 0.1632, absolute forces 117.44 → 124.52. Its own replay control already
gets 0.1794. [Crossed init](crossinit42_curvature.csv) · [forces](crossinit42_force.csv)
· [paired](crossinit42_paired.csv) · [work](crossinit42_curves.csv) · [gates](crossinit42_selection.csv).

**Three independent adaptation shuffles**, identical pretraining parent,
MatPES initialization, quarter LR 0.000025 → 0.0000025. Pool squared
errors across seeds 42–44, not predictions. Mixed vs the masked replay
control brings PBEsol F 149.37 → 117.46 and response 0.23087 → 0.19191
[−0.05382,−0.02413]. On the 54 unseen formulas 0.30181 → 0.23943
[−0.09319,−0.02933]. OMat-head response 0.17957 → 0.16437
[−0.02240,−0.00862]. Not a general accuracy win: 230.02 → 229.99 general,
387.84 → 387.93 rare, 166.76 → 167.42 low [+0.1,+1.3]. Both pass 3/3
large and **0/9** small STO Verlet starts. No production promotion.

[Single-fit exposure slices](response42_fresh.csv) · [three-shuffle contrasts](response3_response.csv)
· [directional scores](response3_curvature.csv) · [NIMS](response3_phonon.csv)
· [force panels](response3_force.csv) · [paired](response3_paired.csv)
· [work](response3_curves.csv) · [checks](response3_selection.csv).
`exclude=all` in the contrast table denotes the entire development panel;
`replay` and `bp100` omit both seen parents and seen formulas. Intervals
condition on these fits, not uncertainty over independent parent training.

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
