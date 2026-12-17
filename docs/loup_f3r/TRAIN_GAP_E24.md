# What does the second half of a 24-epoch fit improve?

**Development improves almost as much as TRAIN.** Each seed of both arms improved on both sides. On this matched OMat24 slice there is no clear widening of the development-minus-TRAIN gap from E12 to E24. This holds even when every TRAIN member was demonstrably seen by the midpoint. It does not show that continued fitting beyond E24 would help.

Component force RMSE (meV/Å), pooled over the three fits, not an ensemble. Changes are E24 minus E12; brackets are paired 95% intervals.

| Arm | TRAIN E12 → E24 | Development E12 → E24 | Development change | Gap change |
|---|---:|---:|---:|---:|
| B0 | 222.83 → 211.41 | 220.79 → 209.57 | −11.23 [−12.35, −10.13] | +0.20 [−1.27, +1.71] |
| P | 220.93 → 208.54 | 218.52 → 206.81 | −11.71 [−13.09, −10.52] | +0.68 [−1.09, +2.41] |

On **1,964 fixed pairs** (26,591 atoms per side) whose TRAIN member all seeds had seen by E12, B0 improved by 11.56 on TRAIN and 11.37 on development; P improved by 12.46 and 11.89. Gap changes were +0.19 [−1.30, +1.68] and +0.57 [−1.23, +2.31]. An interval spanning zero is not proof of equal errors. This compares two points within a changing learning-rate schedule; it cannot isolate the effect of additional presentations from annealing.

[Matched errors, gaps and prediction hashes](train_gap_e24.csv) · [paired changes and seen subset](train_gap_e24_change.csv) · [visits and count-array hashes](train_gap_e24_visits.csv) · [fit and checkpoint hashes](train_gap_e24_models.csv) · [campaign](PRETRAIN_E24.md)

## How much of TRAIN was actually drawn?

All 72 distinct ordered epoch draws matched the CPU replay; the two arms agreed for each seed (144 logged hashes). The first 12 draws per seed also matched the [earlier B0 ledger](../loup_f/cross117_curves.csv). Cumulative counts apply to **each arm separately**. There were 12,582,912 presentations per fit by E12 and 25,165,824 by E24, not 12 or 24 full passes.

| Seed | Unique TRAIN indices E12 → E24 (of 2,019,167) | Matched TRAIN members presented E12 → E24 (of 2,046) | Mean matched visits E12 → E24 |
|---|---:|---:|---:|
| 42 | 1,997,904 → 2,018,881 | 2,022 → 2,046 | 3.55 → 7.12 |
| 43 | 1,997,756 → 2,018,835 | 2,020 → 2,046 | 3.62 → 7.22 |
| 44 | 1,997,645 → 2,018,891 | 2,014 → 2,043 | 3.61 → 7.18 |

Thus **three** of 6,138 matched frame–seed combinations remained undrawn at E24, all at seed 44. Even then, not all indices of the full pool had been presented.

## Fixed diagnostic

Compare the epoch-12 and epoch-24 EMAs **of the same E24 trajectory** for B0 (V35) and P (V42 pre-P14 joint), seeds 42–44. The midpoint is not the final EMA of an E12 cosine schedule. Both epochs are fixed in advance. This supplements validation; it does not select a model or use a locked test. We ask whether force error falls on matched OMat24 development structures as well as examples eligible for training.

Use the [original matching procedure](../../tools/loup_f_gate1/matched_train_gap.py) on [OMat24](https://arxiv.org/abs/2410.12771). Sample from the original 720,896-row TRAIN component of the 2,019,167-row joint pool, **not all training sources**. Match the general development panel on nominal temperature, exact atom count, element count and `floor(4 log₂ peak force)` with force in eV/Å. Disallow parent and reduced-formula overlap with the general panel. Matching uses labels, never model errors. It controls some differences in difficulty but not all chemistry or structural differences.

The regenerated panel is byte-identical to the [earlier diagnostic](../loup_f/train_gap73.csv): 2,046 pairs, 27,721 atoms per side, 4,092 distinct parents and formulas. Development indices 783 and 1873 could not be matched. This is not the 2,048-frame full or 1,733-frame common score, the separate in-training validation set, or evidence about MatPES or rare contacts. Every frame identity and serialized hash was checked. The pool includes sampled training rows whether or not a given fit had drawn them. For a **fixed seen subset**, also keep only pairs with a TRAIN member presented to all three seeds by epoch 12; keep the same subset at epoch 24. A structure presentation does not mean every site contributed a force target.

## Reproduction

Cache root `C=/mnt/homes/zwingel`; retained working directory `$C/loup-f3r-e24-gap`. Use a fresh directory to replay. All working, temporary and cache paths belong under `C`. Source pin `27631295837f4ecd09a4d9ff91a757e8063f4026`; Python stack NumPy 2.2.6, ASE 3.27.0, PyYAML 6.0.3. Stage the unchanged `tools/loup_f_gate1/*.py` archive from that pin. The built-in checks pin the two XYZ files, the OMat24 TRAIN index and `general.csv`.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=$C/loup-f-qualify/Prototype/site
py=$C/environments/mace_cueq_latest/bin/python
m=tools/loup_f_gate1/matched_train_gap.py
"$py" -B "$m" prepare "$C" matched
sha256sum matched/{pairs.csv,pool.xyz}
```

| File | SHA-256 |
|---|---|
| `matched_train_gap.py` | `b1d37f7d8d4483a4fc8763762416295edfbde085bc70e7b69ac3e75da5f16609` |
| `matched/pairs.csv` | `c6f2ec8e4ee4997b48e99665747b2ace272a9ed4d29843cd970a6b377e7f0860` |
| `matched/pool.xyz` | `d000cf66a4b3f675879a90829f65b85b26cd5c3bb4126c894e942861ec666b39` |
| `loup-f3r-e24/frozen.json` (input order; campaign overrides `--epochs` to 24) | `7878ddc308637128918fea2d38502525750d8e8620b567749deb6b5a3387fa68` |
| `loup-f-refine/replay73.cpp` | `89c14be9638d6674f79237332657f33c4b2f526f16494fa045af320d88313a86` |
| `common/extxyz_dataset.hpp` | `a18f36747e47ce214fce8e28dfe06e9be5651f5d3d75d0c3566f6b3efbfac947` |
| CPU replay source after literal substitutions | `efce7e26470e89892137d704ba4f93029a4bbc524438cd3c5118e766f0a7050b` |
| `bp100/matpes.xyz` | `88977c45ab11c74f59fbef8f4ed59bd3c15f0f5abf7459190087018ae51b52b1` |
| `bin/loup_f_forces` (sm_89) | `cea942036a739314fb93c5e6c3aaf4d8a232eea68c454aca5cd733b589b8623e` |

### From logged draw hashes to presentations

Use the historical CPU replay with only its snapshot epochs, final epoch and status text changed. Do not edit the cached source. GCC 11.4, host build:

```sh
src=$C/loup-f-refine/replay73.cpp
inc=$C/loup-f3r-v42/native/tools/loup_f_gate1
runs=$C/loup-f3r-e24/runs
base=$C/loup-f2-data/independent/purge/release/bp100/matpes.xyz
sed 's/ep==1||ep==5||ep==100/ep==12||ep==24/;s/ep!=100/ep!=24/;s|100/100|24/24|' "$src" |
  g++ -std=c++17 -O3 -pthread -D__host__= -D__device__= -D__forceinline__=inline \
      -I"$inc" -x c++ - -o replay
for s in 42 43 44; do
  cmp <(grep '^\[Draw\]' "$runs/B0-$s/train.log") <(grep '^\[Draw\]' "$runs/P-$s/train.log") || exit 1
done
mkdir visits
./replay "$base" "$runs/B0-" visits/v-
```

Seed `s+777` initializes the native shuffler. Each epoch draws 315,282 base rows, 65,536 low-force replays from 132,602 eligible base rows, all 229,325 protected rows, and 438,433 ordinary OMat24 rows without replacement from 1,474,560. Shuffle the resulting 1,048,576 indices and require the ordered FNV-1a hash to equal `[Draw]` for every epoch. The 256-row batches give 4,096 updates/epoch. Do not count low replays twice for unique-index coverage.

Read `visits/v-SEED-EPOCH.bin` as a 1,474,560-element `uint8` array in ordinary-pool index order. Require sum = `438433 × epoch`, maximum ≤ epoch. Unique presented indices across all sources = `315282 + 229325 + count_nonzero(array)`. This is not a count of chemical systems, independent samples or labelled force components. The first 720,896 entries correspond directly to zero-based `index` for `group=train` in `pairs.csv`.

### Native scoring and uncertainty

On idle `leto` (RTX 4000 Ada, driver 595.99.02), after workstation preflight, run the prediction loop under `gpu_guard.py`. Check each run's `fit.json` and `files` digests against `plan.json`, `command.json`, `train.log`, `epoch-{12,24}.loupf` and `final.loupf`; require E24 and final to be byte-identical. All 12 checkpoint hashes matched the [campaign ledger](pretrain_e24.csv). No repeat fit was pooled.

```sh
mkdir pred
export inc runs
python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" bash -c '
  set -euo pipefail; set -C
  for arm in B0 P; do for e in 12 24; do for s in 42 43 44; do
    "$inc/bin/loup_f_forces" "$runs/$arm-$s/epoch-$e.loupf" omat24 matched/pool.xyz >"pred/$arm-$e-$s.csv"
  done; done; done' || exit 1
specs=()
for arm in B0 P; do for e in 12 24; do
  specs+=("$arm-E$e=pred/$arm-$e-42.csv,pred/$arm-$e-43.csv,pred/$arm-$e-44.csv")
done; done
"$py" -B "$m" score matched train_gap_e24.csv "${specs[@]}"
```

`score` checks every reference force, atom, atomic number and frame order. For change intervals use the same paired bootstrap as for each gap: sort pairs by development formula, sum squared component errors over all three seeds for each member, and keep both members, epochs and arms together. For each subset separately, initialize `numpy.random.default_rng(20261217)` and draw 50 blocks of 200 multinomial weight vectors, each of size `n` with probabilities `1/n` over the `n` pairs. Each RMSE is `1000 × sqrt(weighted SSE / (9 × weighted atom count))`. Form the development-minus-TRAIN gaps and then E24-minus-E12 changes **within each draw**, taking the 2.5% and 97.5% quantiles. The full-pool recomputation reproduced every endpoint and gap bound to 1e−9 meV/Å. Intervals describe matched-panel variation conditional on these fits, not uncertainty over future seeds or rematching.
