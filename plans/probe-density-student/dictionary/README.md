# Sparse water density dictionary

A 3,670-byte checkpoint with **172 fitted energy terms** reaches **54.44 meV/Å validation, 54.99 original teacher test and 55.95 on a second pair of teacher trajectories**. It uses atom positions and chemical species. Each scalar energy term contributes to both the force and the potential stress through its analytic derivative. The independent directional bond-and-site model trained on the same 64 frames reached 94.11, 92.23 and 94.07 on those three sets. The native fast s23n05w model reached 33.21 validation and 33.22 test with its larger training corpus. [Standalone replay](replay.json) · [Earlier water studies](../../bond-student/frontier.md)

## Matched force comparisons

All rows used the same 64 training configurations, the same force objective and a training-only energy offset. Each configuration has 648 atoms. Columns give Cartesian force-component RMSE in meV/Å. Term counts include the 44 common pair, stretch and bend terms and exclude one additive energy offset. Gaussian dictionary rows also store their support vectors and projection matrices. [Full controls and settings](controls.json)

| Energy model | Fitted terms | Validation, 30 | Teacher test, 60 | Fresh seed 96637, 16 | Close contact, 48 |
|---|---:|---:|---:|---:|---:|
| Pair, stretch and bend | 44 | 133.83 | 133.05 | 133.31 | 611.97 |
| Symmetrized flexible dimer Gaussian dictionary | 300 | 102.19 | 101.92 | 102.19 | 442.76 |
| Atom-centered PCA and Gaussian dictionary | 316 | 87.06 | 87.52 | 88.64 | 396.50 |
| Force-selected linear power terms | 172 | 59.14 | 59.72 | 61.00 | 237.90 |
| Force-selected linear and product terms | 108 | 58.76 | 59.14 | 59.96 | 249.11 |
| **Packaged linear and product model** | **172** | **54.44** | **54.99** | **55.95** | **215.61** |
| All linear and product terms | 940 | 49.69 | 50.39 | 52.11 | 204.61 |

Training uses 32 target, 16 hot and 16 close frames sampled uniformly by index within each regime of the original 540-frame training split. Force rows from close frames have weight 0.03. The original validation and test each contain two target frames per hot frame. The fresh set has eight 300 K and eight 450 K frames and has also been used to check other research models. The close-contact set measures deliberately distorted water geometries. [Data hashes and separate temperature results](replay.json)

## Energy model and selection

For neighbor species and radial index $a=(s,n)$, let $M_{ia\ell}=\sum_{j:Z_j=s}R_n(r_{ij})\,\hat r_{ij}^{\otimes\ell}$. Six Gaussian radial functions between 0.90 and 4.15 Å use width 0.75 times their grid spacing. A quintic switch tapers the functions from 3.75 to 4.40 Å. The invariants $P_{iab\ell}=M_{ia\ell}:M_{ib\ell}$ use every unordered pair of species/radial channels and degrees zero through three. Receiver H and O have separate coefficients. This gives 312 scalar candidates per receiver species. Density power invariants are established features and also occur in Loup-T. The change tested here is direct selection of individual density contractions and their local products from teacher-force residuals. [Loup-T contraction history](../../loup-t-history-digest.md) · [Fitting source](train.py)

The first fit retains the 44 common terms and orders the power features by the remaining regularized force-error reduction. The first 16 coordinates selected per species become parents for 136 within-site quadratic products per species. A second fit chooses 128 of the 896 linear and product features. The packaged model retains 82 ordinary power terms and 46 products in total. Coefficients use ridge $10^{-7}$ after force-column normalization. The energy offset is the mean residual of the 48 target and hot training frames. All selections and offsets use training data. [Feature selection order](selection.json) · [Checkpoint](water172.npz)

The 172-term model gives validation/test energy RMSE of **0.882/0.649 meV/atom** and stress RMSE of **1.249/1.199 meV/Å³**, measured over all nine Cartesian tensor entries. Its mean pressure error is **+2.151/+2.062 meV/Å³**. No stress labels entered training. On three validation frames, 12 energy directional differences agreed with analytic force to $5.25\times10^{-7}$ eV/Å. Six homogeneous cell strains per frame agreed with analytic stress to $9.68\times10^{-10}$ eV/Å³. Atom permutations and a joint translation and rotation changed the corresponding force components by under $2.4\times10^{-13}$ eV/Å. The experiment establishes compactness and held-out prediction accuracy. Whole-step throughput and dynamical stability remain unmeasured. [Derivative checks and split metrics](replay.json)

## Run from the checkout root

The predictor and replay require Python 3 and NumPy. The scripts use the archived periodic water extxyz schema. Import `WaterDictionary` and call `evaluate(species, positions, cell)` for energies, forces and tensile-positive configurational stresses from raw arrays. [Predictor](predict_water.py)

```powershell
$study = 'plans/probe-density-student/dictionary'
python -B "$study/predict_water.py" .tmp_o/ws_hub/water_data/teacher-test.xyz --frame 0
python -B "$study/replay.py"
python -B "$study/train.py" .tmp_o/ws_hub/water_data/train_aug.xyz .tmp_o/water172-refit.npz
```

The training command fits the packaged topology. Add `--discover` to perform both stages of feature selection from the underlying dictionary. The original experiment formed density features in float32 and solved the normal equations in float64. The packaged predictor evaluates in float64. Rounding and platform-dependent BLAS reductions can affect close pursuit choices. [Frozen-predictor replay](replay.json)
