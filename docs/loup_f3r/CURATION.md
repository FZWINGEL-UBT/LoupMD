# Loup-F3R: guarded TRAIN and local diversity control

[Manifest and diagnostics](curation.json) · [Integrity, split and electronic-state review](INTEGRITY.md) · [Generator](../../tools/loup_f3r_data/curate.py)

**Three variants, one ordered corpus.** G removes all TRAIN records belonging to the six near-linked MatPES parents. L tests greater loss weight on underrepresented local environments. S shuffles L’s weights within matched strata to distinguish local targeting from weight dispersion. These are provenance and exposure checks, not evidence that weighting improves predictions.

## Release and membership

The shared release is `/mnt/homes/zwingel/loup-f3r-curated-v1`. Verify `curation.sha256` and compare the manifest with the version in Git. For each `arm` in `G,S,L` load exactly `variants[arm].matpes.path` then `variants[arm].omat24.path`, checking file length and SHA-256. Do not append older blocks. The two files hold 315,276 and 1,703,885 examples. The latter preserves million → growth random → targeted → radial → diverse65 random order, including the original protected suffix.

* G is the literal concatenation of the six frozen TRAIN blocks minus `bp100` zero-based local frames 43,206, 59,891, 64,931, 79,577, 106,826 and 114,256. The guard follows the signed [near-parent index](integrity.guard.json), **not** predictions or errors. No sibling or trajectory of an excluded parent remains. No electronic-state choices, force shifts or other edits to DFT labels. No validation, DEV or locked XYZ is opened by the generator.
* `index.csv` contains exactly one row per emitted frame; `head,index` is zero-based inside its bundle, `block,frame` zero-based in the original freeze. Join `uid,parent` to the [integrity tables](INTEGRITY.md). `sites` is the atom count. `low_eligible` is a MatPES replay flag; always zero on OMat24. `G,S,L` are the positive **final** frame weights, not additional multipliers. `trace` pins each head’s ordered `uid,parent\n` stream and original G bytes. `weight_f32le_sha256` pins the contiguous little-endian float32 weight stream with unit head multiplier.
* **Independent strict view only:** select `strict_drop == 0` in the G index, preserving order. This excludes 10,376 additional rows, 10,382 total, leaving 2,008,785. The full quarantine including the six absent rows is the signed `guard-v1/guard.csv` under `loup-f3r-integrity`. This is a reduced-formula and parent veto against both development panels, not a prototype veto. It removes every unary example for 31 elements, despite retaining each element in compounds. Do not use for G/S/L comparisons, carry L/S weights into this view, or assume its old tail quota is correct. See [coverage and revised quotas](INTEGRITY.md#what-the-union-guard-would-lose).

## What the weights change

Count each TRAIN parent at most once in each class, across structures, sites and blocks of a head. The [native CPU census](../../tools/loup_f3r_data/curate.cpp) uses the frozen parser and reciprocal-cell MIC search. Site classes combine:

1. DFT head, central element and reference force norm in `[0,.1)`, `[.1,.5)`, `[.5,5)` or `[5,∞)` eV/Å.
2. Coordination `<3`, `3–5`, `6–8`, `9–12` or `≥13`. Count all images within 1.2 summed [Cordero radii](https://doi.org/10.1039/B801115J) from ASE, including nonzero self-images.
3. Element of the distinct basis site minimizing periodic distance divided by summed radii (lower atomic number breaks ties), and whether that contact is below 1 Å or has ratio ≤0.8. The search extends beyond the coordination shell. This describes all sites, not a list of particular chemistries.

The raw frame score is the site mean of `(parent_count + 32)^(-1/4)`. It cannot create a missing class. Hold the original weight fixed if already non-unit, peak force >35 eV/Å, maximum absolute stress >1 eV/Å³ or norm of mean force >0.01 eV/Å. All these frames still count toward parent support. Otherwise stratify by block, source family/temperature, exact atom count, whether at least half the sites are below 0.5 eV/Å, and frame peak band with cuts 0.5, 2, 5, 10, 35 eV/Å. No formulation, upstream split, ID or prediction enters the score.

For L solve `mean(clip(scale × score, 0.5, 2)) = 1` independently per mutable stratum. Apportion residual units of 2⁻²⁰ by largest fractional remainder. This gives exact FP32-representable factors and equal total frame and atom mass. For S send the identical multiset to destinations sorted in the same stratum by [SplitMix64](https://doi.org/10.1145/2660193.2660195) key of mutable-row ordinal plus 42. The permutation is campaign-fixed, not reselected by fit seed. A singleton gets one. Only the `weight=` header token can differ from G. The generator verifies the unweighted bytes for every rewritten frame, and the complete output hashes after writing.

## Measured TRAIN exposure

All arms retain **2,019,161 frames and 26,522,928 sites**. Total frame mass `Σw = 2,013,706.363` and site mass `Σnw = 26,415,147.166` match across arms, including within blocks and the low replay pool. Frame ESS `(Σw)²/Σw²` is 2,017,617 for G and 1,970,943 for both S and L. The mutable population has 2,732 strata, 461 singletons; 1,987,114 weights change per weighted arm. Mutable factor p01/median/p99 = 0.652/0.997/1.408. The 31,577 held rows include all 27,381 existing non-unit weights, 28,825 peaks above 35, 2,532 stress extremes and 286 drift extremes, with overlap. **None changed.**

The census finds 189,776 joint classes (63,242 MatPES and 126,534 OMat24), median eight independent parents. All three arms have identical class membership. A single parent supports 18,516 MatPES classes and 16,594 OMat24 classes. Weighting changes exposure to these environments, not the number of examples or parents.

Change relative to G in weighted **site** mass, percent, before sampling:

| Site subset | MatPES S | MatPES L | OMat24 S | OMat24 L |
|---|---:|---:|---:|---:|
| Class with ≤10 parents | +0.04 | +13.70 | −0.09 | +17.71 |
| Class with ≥100 parents | −0.02 | −11.54 | +0.01 | −1.28 |
| Force <0.1 | +0.00 | +0.95 | −0.13 | +6.91 |
| Force 0.1 to <0.5 | −0.01 | −0.53 | −0.01 | +2.22 |
| Force <0.5 and CN <3 | −0.12 | +3.20 | −0.05 | +3.35 |
| Force <0.1 and CN <3 | −0.13 | +4.00 | −0.14 | +7.05 |
| Force ≥5 | −0.09 | +1.38 | −0.00 | +0.77 |
| Force ≥5 and compressed nearest contact | −0.15 | +7.63 | +0.01 | +0.64 |

A **frame** peak stratum fixes frame and atom mass, not the weights of each force band or element inside it. L shifts oxygen site mass by −10.99% MatPES and −4.20% OMat24; nitrogen by +1.96% and +1.51%. Element changes span −10.99% (O) to +26.32% (Xe) on MatPES, −9.89% (La) to +53.98% (Yb) on OMat24. Small denominators matter: Xe starts at just 502 weighted MatPES sites. The receipt gives all elemental totals. These shifts make stratified assessment important; there is no guarantee of a benefit on common environments.

## Native handoff

Use `--epoch-samples 1048576 --balance-low matpes=65536 --protect-tail omat24=229325` and batch 256. Expected balance line: `low_head=matpes base=315276 eligible=132598 replay=65536 tail_head=omat24 protected=229325 other=438439`. The training order and eligibility are invariant. Weights change **loss contribution**, not draw probabilities. Actual sampled weight mass must still be measured by seed and epoch, not inferred from equal whole-corpus mass.

The [native parser](../../tools/loup_f_gate1/common/extxyz_dataset.hpp) multiplies the header by the head weight once. The [loss](../../tools/loup_f_gate1/loup_f_model.cuh) receives that cast weight through `DevBatch` and uses it once for energy per atom, each force contribution and stress. Do not also multiply by the index columns. Native per-head E0 regression itself uses frame weights. Equal mass does **not** imply equal E0. For a loss-only comparison initialize G fresh per seed, then use [native `--load-ckpt`](../../tools/loup_f_gate1/loup_f_train.cu) from its epoch-zero checkpoint for S and L, not fresh E0 fits or trunk transfer. This preserves the G reference fit, scale and standardization. Independently verify parsed weights, live and EMA initialization and draw traces before interpreting a fit.

## CPU reproduction

Use the existing shared cache, with the frozen `v1` integrity and `guard-v1` receipts and tables. Run from a checkout under the shared home on a free CPU slot. Set a fresh output name; existing releases are not replaced. The absolute output paths in a replay receipt differ; compare hashes and summaries.

```sh
C=/mnt/homes/zwingel
A=tools/loup_f3r_data
PY="$C/loup-f2-refs/.venv/bin/python"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 OMP_THREAD_LIMIT=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$C/loup-f3r-integrity" XDG_CACHE_HOME="$C/loup-f3r-integrity"
"$PY" -B "$A/curate.test.py"
nice -n 10 "$PY" -B "$A/curate.py" "$C/loup-f3r-curated-v1-replay"
```

The release requires at least 14 GiB free. It stages the payload under the shared home and publishes by directory rename only after the census, closure, weight and byte checks pass. No model or GPU is needed. Data provenance: [MatPES PBE](https://arxiv.org/abs/2503.04070), [OMat24](https://arxiv.org/abs/2410.12771); keep upstream licenses with any redistribution.
