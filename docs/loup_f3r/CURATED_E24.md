# V42 E24: matched training on the guarded corpus

[Corpus and exclusions](CURATION.md) · [Frozen commands](curated_prepared.json) · [Sampled weights](curated_draw.csv) · [Curves](curated_e24.csv) · [Fit identities](curated_e24.json)

**Nine uninterrupted fits; epoch 24 EMA only.** G uses the six-parent exclusion and original frame weights. L increases the weight of underrepresented local environments. S is the negative control: the same weight distribution as L shuffled within strata. The primary comparison is L against G; L against S distinguishes targeting from weight dispersion. The native 512 + 512 VALID rows below are training diagnostics, **not** the long120 development masks, a model selection rule or a physics qualification. No locked test was used.

## Matched controls

* Reused the [angular E24](ANGULAR_E24.md) V42 P build `fe1c4d6c62a9da08246b85798f6c6236d0ad9bad` on the same GPU UUID per seed; no V43 or post-pooling joint. Order: G/S/L on trillian (42, RTX A4000), G/L/S on leto (43, RTX 4000 Ada), G/S/L on leeloo (44, RTX 4000 Ada). All guards returned zero.
* G was freshly initialized per seed on the **clean** 2,019,161 TRAIN frames. S and L used native `--load-ckpt runs/G-SEED/epoch-0.loupf --epochs 24`. This loads the model, not optimizer history. All three start at update zero with fresh centered blocked SOAP. Across each triplet the entire epoch-zero checkpoint matched byte for byte: both live and EMA arrays (721,767 shared + 964 site-joint parameters), configuration with force scale and input statistics, 83-species order, two unit head weights and 166 reference energies. The configuration and E0 were unchanged at termination.
* The signed historical P initial parameter arrays matched G by seed, but its E0 digest `00fe7022…` did not match clean G `579d3957…` (common to all nine). Historical P versus G also changes the low pool and ordinary draws. It is not a matched estimate of the weighting effect.
* Each epoch: 315,276 MatPES rows, 65,536 low replays from 132,598 eligible, 229,325 protected OMat24 and 438,439 ordinary OMat24. The 24 epochs give 25,165,824 presentations and 98,304 updates of 256 frames. LR at update fraction `x` is `min(1,x/.05) × (.0001 + .0029 × (1+cos(πx))/2)`; EMA decay 0.98, SOAP refresh 32. No best-checkpoint substitution. All nine terminal files byte-match their epoch-24 snapshots.

## Effective exposure and timing

The CPU audit used the pinned [native parser](../../tools/loup_f_gate1/common/extxyz_dataset.hpp) on all six bundles. The ordered signed index agreed on head, sites, low eligibility and positive weight, with E/F/S present throughout. The 27,381 existing non-unit weights stayed fixed. With unit head multipliers [the native loss](../../tools/loup_f_gate1/loup_f_model.cuh) uses the FP32 frame weight once: `w × [(ΔE/n)² + (20/36) ΣΔF² + (100/6) ΣΔσ²]`. `--force-sites 12` fixes the denominator, not the number of sites evaluated. Stress uses six components. The logged epoch loss divides by presentations, not weight mass; the weighted and unweighted objectives differ.

`curated_draw.csv` has one row per seed, epoch, arm and head. `draw` hashes ordered indices as in native training. `uid_fnv` folds the FNV-1a hashes of their indexed UID bytes in that order. Identity relies on the signed **ordered** manifests, not hash equality alone. All 216 native epoch draw hashes and cumulative atom counts matched the independent CPU replay. Work, including both edge lists, matched exactly within seed. Each list accumulated 7,859,251,272 / 7,860,520,450 / 7,859,535,650 edges for seeds 42/43/44.

| Seed | Arm | Σw | Σnw | Train / wall s | VALID force MatPES / OMat24 (meV/Å) |
|---:|:---:|---:|---:|---:|---:|
|42|G|25,117,074|303,043,569|535.684 / 570.631|265.34 / 212.13|
|42|S|25,116,649|303,034,724|535.480 / 559.988|273.20 / 212.29|
|42|L|25,116,978|303,042,128|536.861 / 561.151|276.12 / 211.51|
|43|G|25,116,963|303,052,150|439.834 / 474.453|269.56 / 211.83|
|43|L|25,116,599|303,047,350|440.147 / 465.303|282.70 / 210.83|
|43|S|25,116,854|303,050,090|439.999 / 465.187|265.91 / 210.25|
|44|G|25,117,067|303,046,963|433.263 / 467.194|280.28 / 214.30|
|44|S|25,116,973|303,045,985|432.652 / 457.234|280.84 / 213.91|
|44|L|25,117,453|303,051,733|431.882 / 456.552|273.07 / 212.43|

Mass is rounded across both heads and all 24 epochs. Whole-corpus equality does not imply equality after subsampling. The largest absolute L−S site-mass difference within a head and seed was below 0.010% of S. Presentation ESS `(Σw)²/Σw²` was 99.943–99.944% of draws for G and 97.549–97.550% for S/L, not a count of independent parents. Train seconds are native cumulative active training time. Wall measures the trainer subprocess including reads, validation and 25 snapshot writes plus final; only G fits E0 and standardization. Neither is an inference throughput benchmark.

## Replay

Recorded root `/mnt/homes/zwingel/loup-f3r-curated-e24`; `runs/ARM-SEED/fit.json` binds all native files. The [runner](../../tools/loup_f3r_screen/curated.py) and [CPU replay](../../tools/loup_f3r_screen/curated_draw.cpp) are at `8f56977ce3`. Their preparation digest is `7f4e2a4c18dcba4495bb0cb42177e7fad7180e0c16a2d7addf66776a171bb43f`; final training report `235bcb6cf0127cc0e4f3f750b64352564b11fdae7517a49570d71d0ab444e199`.

For an authorized independent replay, work under a **fresh** sibling directory with `runs/` present. Link `src86`, `src89`, `build.json` and `source.tar` to the signed angular root; keep that root and the released `loup-f3r-curated-v1` intact. Use the runner checkout under the shared home. Absolute paths are part of the signed recipe: verify the replay commands and exposure against the published versions, then use the new preparation digest. Fresh optimization is not expected to reproduce terminal weight hashes bitwise.

```sh
C=/mnt/homes/zwingel
PY=$C/loup-f2-refs/.venv/bin/python
tool=tools/loup_f3r_screen/curated.py
h=$(hostname -s)
mkdir -p "$R/tmp/$h" "$R/cache/$h"
export HOME=$R TMPDIR="$R/tmp/$h" XDG_CACHE_HOME="$R/cache/$h" CUDA_CACHE_PATH="$R/cache/$h" LOUP_CACHE_DIR="$R/cache/$h"
export TZ=Europe/Berlin OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -B "$tool" prepare "$R" f2cf0d1194cf9d3374ade023fe4165eacf3827223748984fc6191577c7490bf6  # once, CPU
# Set H to the reviewed SHA-256 of R/prepared.json. Once on each assigned idle device,
# after fresh RAM (>160 GiB available), free memory (>14,000 MiB) and utilization (<5%) checks:
python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" "$PY" -B "$tool" fit "$R" "$H"
"$PY" -B "$tool" report "$R" "$H"  # once after all nine, CPU
```
