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
