# Cavity v3 paired screen: F4G versus FACTO

**Protocol, not a result. F4F is Cavity arm F; FACTO is the historical
V48 FACTO-S reconstruction.** C is the training recipe for every fit,
including F4C. See the [Cavity contract](F4_CONTRACT.md),
[native screen](F4_SCREEN.md) and [signed historical result](facto_score.json).

## Single primary comparison

At pass 32 (4,096 updates), compare F4G minus FACTO on the **2,048-frame
internal holdout**, using pooled force-component RMSE in meV/Å. Negative
favors F4G. Report the paired estimate, conditional interval and all
three seed differences alongside the absolute RMSE. The preregistered
objective is strictly below 245 meV/Å before rounding; report it without
turning an exploratory success into a replacement for the default.
The FACTO C anchor is 262.16 meV/Å. The FACTO P estimate of 247.95 is
not a comparator. No alternate checkpoint, objective or endpoint may
substitute for the primary.

Every other comparison is **exploratory**. Report all A–H versus FACTO,
force MAE, full FIT, its fixed 256-frame prefix, and native energy and
tensile stress RMSE for the full FIT and holdout. The prefix is not an
independent population. Historical FACTO−V44 and FACTO−MIRAP-M are replay
checks. Report the following signed within-F4 contrasts in this order:

| Left minus right | Interpretation and limitations |
|---|---|
| G−E | Dispersion added to direct contrast with transverse transport |
| E−B | Transverse transport versus scalar reconstruction with direct contrast |
| B−C | Direct contrast versus original ridge with scalar reconstruction |
| C−D | Original versus degree-balanced ridge |
| E−F | Direct contrast versus original ridge with transverse transport |
| H−G | Ridge and projected alignment versus contrast, dispersion and transverse transport; joint change |
| B−A | Contrast architecture versus local moments; also adds scalar communication |
| F−C | Transverse transport versus scalar reconstruction with ridge |
| C−A | Ridge versus local moments; also adds scalar communication |

These are architectural contrasts, not necessarily single-parameter
interventions. In particular switching operator families also changes
their chemical features and normalization. Even with matched data and
budget the FACTO comparison changes model size, initialization map,
build and implementation. No threshold on an exploratory interval is a
selection or multiple-testing guarantee.

## Admission and estimates

* Require exactly 24 signed cells: A–H × 42, 43, 44. Use only the original
  OMat24 TRAIN ceiling release `88a4bb1b03d1…`, 16,384 unit-weight FIT
  frames and the fixed disjoint holdout, never mixed DEV or locked labels.
  Batch 128 × 4,096 updates = 524,288 presentations. Match the archived
  TRAIN-only anchor, E0, draw order `79446748f68f…`, 6 Å list counts,
  native evaluation roles and terminal EMA. Match seed devices to FACTO.
  A shared anchor does not imply identical architecture-specific tensors.
* The signed screen verifier checks native provenance, admission and
  runtime. Bind FACTO training `45e8188bdba4…`, corrected runtime
  `1b2d92d4b0cc…` and scores `c3d5cabb4933…`. The original excluded
  attempt is not a control. Check every CSV frame, local site, atomic
  number and reference vector in order; require the correct restored
  core and finite values. Keep the existing 10⁻¹² eV/Å reference and
  0.01 meV/Å native-versus-CSV force tolerances. Reproduce historical
  per-seed and pooled forces, contrasts and interval limits to 10⁻¹⁰
  meV/Å and the native E/S values exactly.
* Pool squared or absolute errors across seeds and components, not
  predictions or seed RMSE differences. Use `rotate_effects.force` with
  2,000 paired reduced-formula draws (seed 20261217, lexicographic
  formula order) and unadjusted 2.5/97.5 percentiles. One formula is
  one frame here. Resample formulas jointly across arms and seeds,
  retaining component counts, and report single-formula omission ranges.
  Intervals condition on three fits, not on independent training repeats.
  Native energy (meV/atom) and stress (meV/Å³) are point estimates pooled
  in quadrature; no frame-level uncertainty is implied.
* Report native training seconds, process wall seconds and peak host RSS
  per fit. Pair native clocks with FACTO on the same GPU UUID and driver.
  These historical runs are not interleaved timing pairs, and host RSS
  is not VRAM. **No equal-time conclusion** follows. Testing the regression
  kill rule at equal time would require a separately preregistered study
  with observed matched-time checkpoints; do not interpolate or change
  this fixed-budget panel.

## CPU replay only after central clearance

Use the existing workstation environment and an immutable F4 source
mirror in `src` below the private output root. The command uses the
approved launcher's own verifier, not the similarly named data module.
The output and `tmp` directories must already exist and be private.

```sh
set -eu
C=/mnt/homes/zwingel
R=$C/loup-f4-screen-v1
O=$C/loup-f4-score-v1
PY=$C/loup-f2-refs/.venv/bin/python
D=$O/src/tools/loup_f3r_data/f4_score.py
export HOME=$O TMPDIR=$O/tmp XDG_CACHE_HOME=$O/tmp/cache CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$R/tools/loup_f3r_screen:$O/src/tools/loup_f3r_data
"$PY" -B -P "$D" controls
# TRAINING_SHA is the independently released SHA-256 of $R/results/f4.json.
: "${TRAINING_SHA:?require the complete signed 24-cell release}"
"$PY" -B -P "$D" score "$TRAINING_SHA" "$O/f4_score.json"
"$PY" -B -P "$D" verify "$TRAINING_SHA" "$O/f4_score.json"
```

`controls` is historical QA only; it neither imports the F4 launcher
nor opens any candidate files. Partial and unqualified engineering QA
runs are not formal screen entries. If central release is withheld,
record a non-scoring receipt instead of running `score` or `verify`:

```sh
"$PY" -B -P "$D" hold incomplete-roster "$O/f4_hold.json"
```

Use `numerical-clearance` or `release-withheld` for those reasons. A
rejected signed admission or data mismatch also leaves a `HOLD` receipt
at the requested fresh score path and exits unsuccessfully. Never treat
that file as an estimate. A successful `SCORED` receipt contains
`results.16384-32.eval.eval` for holdout, `fit.16384` and `fit.core` for
FIT, and `heads` for each full role; its primary key is `F4G-FACTO`.
No F4 training, inference, test access or promotion occurs in the scorer.

## Paired results: revision 1, all 24 fits

**F4G missed the primary objective.** Its terminal holdout RMSE was
343.60 meV/Å versus 262.16 for FACTO C: **+81.44 [72.52, 89.11]**.
The pooled MAE difference was +58.57 [56.11, 60.99] (213.71 versus
155.14). All eight arms exceeded 245 and had higher RMSE and MAE than
FACTO for every seed. The [aggregate receipt](f4_score.json) gives all
arms and endpoints; [native results](F4_RESULTS.md) describe costs.

| Holdout RMSE (meV/Å) | 42 | 43 | 44 |
|---|---:|---:|---:|
| F4G | 343.52 | 340.13 | 347.12 |
| FACTO C | 261.45 | 263.65 | 261.37 |
| F4G−FACTO | +82.07 | +76.48 | +85.75 |

Omitting any one of the 2,048 holdout formulas left the primary gap
between +80.55 and +84.21. F4G was also worse on FIT: 296.43 versus
121.27, a difference of +175.16 [172.33, 177.93]. The gap was already
present on the training data. These observations do not isolate
architecture from optimization or cost.

### Exploratory holdout contrasts

Left minus right, meV/Å. Limits are conditional and unadjusted; the last
column counts seeds with a strictly lower RMSE on the left. F is F4F.

| Contrast | ΔRMSE [95%] | ΔMAE [95%] | Lower RMSE |
|---|---:|---:|---:|
| G−E | −4.69 [−8.98, −1.26] | −1.64 [−2.65, −0.72] | 2/3 |
| E−B | +1.72 [−0.79, 4.41] | +0.49 [−0.22, 1.15] | 1/3 |
| B−C | −3.16 [−7.08, 0.72] | −1.77 [−2.81, −0.70] | 1/3 |
| C−D | −9.06 [−13.23, −5.10] | −4.47 [−5.50, −3.50] | 2/3 |
| E−F | −2.42 [−6.72, 2.69] | −2.72 [−3.81, −1.59] | 1/3 |
| H−G | +11.79 [8.42, 15.17] | +5.86 [4.80, 6.96] | 1/3 |
| B−A | −26.42 [−30.75, −22.00] | −16.63 [−17.94, −15.28] | 3/3 |
| F−C | +0.98 [−1.66, 3.66] | +1.44 [0.66, 2.25] | 1/3 |
| C−A | −23.27 [−27.69, −18.64] | −14.86 [−16.20, −13.54] | 3/3 |

Both B and C improved on local-only A across seeds, but both also add
communication. Neither B−C nor E−F resolves a force RMSE advantage of
direct contrast over ridge. Dispersion (G−E) reduced pooled error but
not on seed 42. Neither transport comparison (E−B, F−C) resolved a
reduction in RMSE. These fixed-update results cannot answer the
equal-time part of the regression retention rule.

### Verification

The CPU scorer checked the corrected tree `26377216ed93`, complete
roster, historical control statistics and unchanged labels. Maximum
native versus CSV force discrepancy was below 0.004949 meV/Å. A second
pass reproduced the private receipt byte for byte. An independent
formula-count calculation from the primary holdout CSVs recovered both
force estimates and all four interval limits within 10⁻¹⁰ meV/Å.

| Record | SHA-256 |
|---|---|
| Training report (`TRAINING_SHA`) | `d5b3a0f76db4352459cb784bda2ca578af68f07da9f170fac95c32a8be8f8c89` |
| Runtime groups | `764040219dc8e252a8cc371a231b4494bbe81a46e0f104046ce136ea125b69d0` |
| Scorer source | `b6238e079b6cd1faf597cfde286c91d9ad1d5e181720685997515d34d49708f6` |
| Private score | `4b4f664532b192175ce4305069fb14c705cb1f1f17be3002d92cdcde50645b71` |
| Public score | `016a8c565912134c3f4867fa787e3157777069a94217e3676be759974bf1ae2b` |

The public JSON retains the private digest, device class, driver,
compute capability, clocks and all aggregate estimates. It omits host
names, GPU UUIDs and the identities of influential formulas. Replay
compares against the private score, not the sanitized file.
