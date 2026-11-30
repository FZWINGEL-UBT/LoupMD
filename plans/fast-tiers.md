# Faster Loup students: three routes (plan and results)

Started 30 November 2026, worktree `D:\Margraf\LoupMD-fasttiers` (branch `fast-tiers` off `release/v1` `435ccb8`).
Measured figures are marked **measured** with their venue; everything else is an estimate or a reading of the code.

## The question

The FastLR-SK students (`arch=ilmlip`, `fast50`) run at 12.3-13.8 ns per atom-step on an H200 from ~320K atoms on
and about 24-27 on the A100. The kernel work left is worth perhaps 1-2 ns. The owner asked for three routes to a much
faster student, measured:

1. a lighter preset of the same family (fewer channels, LMAX 2, shorter cutoff), 1.5-3x faster at a measured cost;
2. multiple time-stepping (impulse r-RESPA) on the long-range part, if that part is separable;
3. a one-layer, short-cutoff student as a separate fast tier: an accuracy probe first.

## What the code allows (read from the release head)

**The student.** `loupgym/distill/fast_lrsk.py` (`FastLRSKStudent`), exported by `loupmd/export/ilmlip.py`:

- **L1**, an ACE-like layer within `r_max`: A1 = sum over neighbours of `R_nl(r) Y_lm`, products of body order 3
  and 4 (`nu2`, `nu3` paths up to `lfeat`), invariants `x1` into a readout MLP (`h`), site energy `u_Z . h`.
- **LR-SK**, a second message pass within `r_max2`: per-atom charges `q` (c0 channels, from `h`) and dipoles `p`
  (c1 channels, from the L1 equivariants gated by `h`) meet in a learned pair energy `e_ij(q, p, r)`; with
  `pol_field` a field (Phi, E) is summed from the neighbours' `q`, `p` and an MLP turns `[Phi, E.E, p.E, h]` into
  `e_pol`. The "long range" is 5.8 A (water) or 4.6 A (sto), not k-space; the receptive field is about 10 A.
- ZBL with a per-atom switch: `E = sw (E_site + E_LR) + E_ZBL`.

**Training** (`lrsk_full_trainer_zbl.py` + `libloup_lrsk_full_train_v3.so`, the recipe of water_zG): lmax <= 3,
lfeat <= 2, any taper, n_base / n_base2 <= 16, c0 / c1 / c2 <= 16 (0 allowed), `pol_field` on or off, `sym` required,
`r_max2 < r_max` allowed, readout of any depth and width.

**Bundles and the engine** (`src/ilmlip.cu`):

| Feature | Allowed | Fast path needs |
| --- | --- | --- |
| LMAX | 1-3 | 2 or 3 (L1 sum-swap, precontract) |
| lfeat | 0-2 | 1 or 2 with the canonical path tables (lf1 / lf2 node kernels) |
| channels `n_l` | <= 64 | <= (64, 32, 32, 32); runtime, not templated |
| radial basis | n_base <= 32 | n_base in {8, 12, 14, 16}; n_base2 <= 12 |
| LR-SK | c0, c1 <= 16, c2 <= 8 | `sym`, c0, c1, c2 <= 4, S <= 4, c1 > 0 |
| interactions | LR-SK, ILMlip layer 2 (`n_msg` > 0), or **one layer** (`n_msg` = 0, no LR-SK) | one layer: own node kernels (`fast_l1_node_1L_lf1` / `lf2`) |

So a lighter preset (fewer channels, LMAX 2, shorter cutoffs) stays on the tuned kernels, and a one-interaction
student is an L1-only bundle (`lrsk=0`, `n_msg=0`) that the engine already runs on its own kernels. The trainer has
no one-layer mode, but an LR-SK student with c0 = c1 = c2 = 0, no `pol_field` and `r_max2` below every pair distance
(the pair term then never sees an edge) trains exactly the one-layer energy; its `nu3` paths of L = 0 come first and
match the exporter's one-layer table, so the checkpoint converts by dropping `W_lr_rad` and setting `lrsk=0`.

## Is the long-range part separable? (route 2, from the code)

- **Additive in the energy: yes.** `E = sw (E_site + E_LR) + E_ZBL`, `E_LR = sum_i [0.5 esc sum_j e_ij + e_pol,i]`.
  In the bundle `u_Z` and `pol_u` carry the energy scale, and the engine uses `energy_scale` only for the pair term
  (`half_esc`, `ilmlip.cu:9602`, `:9966`). Scaling `half_esc` and `lrsk_pol_u` by M gives exactly
  `sw (E_site + M E_LR) + E_ZBL`; scaling them by 0 gives the fast part alone.
- **Not separable in cost.** `q` and `p` come from the L1 readout and features, so `-grad E_LR` runs back through the
  L1 node backward and the precontract: E_LR alone costs nearly a full pass. A plain r-RESPA split (evaluate F_slow
  separately every M steps) would cost more than it saves.
- **Impulse MTS still fits, with one pass per outer step.** At the junction of two outer steps the kicks add up to
  `dt (F_fast + M F_slow) = -dt grad (E_fast + M E_LR)`: one ordinary force pass with the LR energy scaled by M. The
  M - 1 inner steps need only `E_fast = sw E_site + E_ZBL`, the one-layer subset of the kernels (no heads for q / p,
  no polarisation edge kernels, no MLP, a single neighbour cutoff). Cost per M steps: `C_full + (M - 1) C_fast`.
- **Physics risk.** `q` and `p` follow the L1 environment, which moves with the fastest bonds (O-H stretch, ~9 fs).
  The slow force therefore has fast components; with water at 0.5 fs, M = 3-4 puts the outer step at 1.5-2 fs.
  Energy drift decides it, so it is measured before any engine work.

## Experiments

One Colab A100 job (`ft-*` sessions), one library for every bundle (`int_44`'s `sm_80` build = the release head's
sources, p44). Students are trained with the CUDA trainer and the recipes of `water_zG` (wtrain2 flags) and
`sto_final` (its checkpoint's flags) on the same frames, seeds and epochs per system.

Data:
- water: `train_aug.xyz` (300 teacher frames + 240 contact frames at weight 0.03), valid 30, teacher-test 60,
  close-test 48 (MACE-OFF24-medium labels; `~/loup_dc/water_fix_src/job`).
- sto: `sto_train_allgreen_ei.xyz` (366 frames of 320 atoms, MH-1 omat_pbe labels), valid 30, teacher-test 60
  (`~/loup-train/fast-a/inputs`; no frame shared with the training set). `sto_final` was trained with 48 more
  synthetic close-contact frames (`cc48`, on the workstations' NFS), so the sto baseline is retrained here on the
  local frames.

Students (names: W = water, S = sto):

| Name | Route | Shape |
| --- | --- | --- |
| W0 | baseline | `water_zG` as deployed (lmax 2, lfeat 2, taper 16,16,16, c=(2,2,0), r=(4.2,5.8)) |
| W0b | noise | W0's recipe, seed 22 |
| WLa | 1 | lmax 2, lfeat 2, taper 12,8,8, c=(2,2,0), r=(3.9,5.0) |
| WLb | 1 | lmax 2, lfeat 1, taper 8,8,8, c=(2,2,0), r=(3.7,4.6) |
| W1a | 3 | one layer, lmax 2, lfeat 2, taper 16,16,16, r 5.5 |
| W1b | 3 | one layer, lmax 2, lfeat 2, taper 16,16,16, r 4.5 |
| W1c | 3 | one layer, lmax 2, lfeat 1, taper 8,8,8, r 4.0 |
| S0d | baseline | `sto_final` as deployed (lmax 3, lfeat 1, taper 16,16,12,8, c=(4,4,0), r 4.6) |
| S0 | baseline | S0d's recipe retrained on the local frames |
| SLa | 1 | lmax 2, lfeat 1, taper 16,12,8, c=(4,4,0), r 4.2 |
| SLb | 1 | lmax 2, lfeat 1, taper 12,8,8, c=(2,2,0), r 4.0 |
| S1a | 3 | one layer, lmax 3, lfeat 1, taper 16,16,12,8, r 5.5 |
| S1b | 3 | one layer, lmax 3, lfeat 1, taper 16,16,12,8, r 4.4 |
| S1c | 3 | one layer, lmax 2, lfeat 1, taper 12,8,8, r 4.0 |

Per student: E / F / S RMSE on the held-out frames (engine), water close-test and stability blocks, NVE drift and
RDFs from short MD, and the sustained NVE step at dt 1e-4 at the bench size and ~320K atoms against the baseline on
the same VM. Route 2: `F` (one-layer subset) and `W_M` (LR scaled by M) bundles of W0 and S0d, an impulse-MTS NVE
harness (PyTorch integrator, engine forces through `loup_compute_device`), M = 1-4.

## Results

### The split bundles are exact (measured, Colab A100-SXM4-40GB, int_44 `sm_80` library, 30 Nov)

`check_split.py` on two valid frames per system (648-atom water, 320-atom SrTiO3), engine (float32) against the
float64 PyTorch student, largest force difference over all atoms:

| Bundle | water_zG (W0) | sto_final (S0d) |
| --- | ---: | ---: |
| full student vs PyTorch | 2.4e-5 eV/A | 3.5e-5 eV/A |
| F (one-layer subset, `to_one_layer`) vs PyTorch site-only | 2.3e-5 | 1.7e-5 |
| x0 (LR scaled by 0) vs PyTorch site-only | 2.4e-5 | 1.2e-5 |
| x3 (LR scaled by 3) vs PyTorch E_site + 3 E_LR | 2.8e-5 | 1.1e-4 |
| one-layer checkpoint (PyTorch) vs PyTorch site-only | 3e-14 | 3e-14 |

A one-layer student trained with the CUDA trainer (c0 = c1 = c2 = 0, no `pol_field`, `r_max2` 0.5 A; 2 epochs,
smoke) converts and runs on the engine's one-layer kernels: 2.6e-5 eV/A against PyTorch. So route 2's bundles and
route 3's students need no engine work to be measured.

How much of the force is the long-range part (same frames): water_zG E_LR = +262 meV/atom, F_LR RMS 0.448 eV/A
against a total of 0.74-0.79 (the site-only force alone is 0.88-0.94: the two parts cancel); sto_final E_LR =
-587 meV/atom, F_LR RMS 0.37 against 0.51-0.54 (site-only 0.26-0.28). The "slow" part is the larger share of the
force, not a small correction.

### Route 2: impulse MTS loses to a larger plain time step (measured, Colab A100, 30 Nov)

`ftbench.py mts`: velocity Verlet in float64 PyTorch with engine forces (`loup_compute_device`); every M-th step
takes the bundle with E_LR x M (one ordinary pass), the others the one-layer subset F. 2 ps Langevin, then 10 ps NVE
from the same state, 5,184 water / 5,000 SrTiO3 atoms; E_tot = full model's energy + kinetic every 50 fs; drift = slope
of a line through E_tot, std = scatter about it. Cost per step relative to plain Verlet at the same dt is
(1 + (M - 1) C_F / C_full) / M, with C_F / C_full = 0.49 measured for water_zG at 5,184 atoms (0.47 at 331,776;
sto_final 0.61 at 5,000 and 0.64 at 320,000; speed section below), so M = 2 / 3 / 4 would make a step 1.36 / 1.55 /
1.67x faster for water and 1.22 / 1.31 / 1.36x for SrTiO3 at ~320K atoms. Plain Verlet at the dt of the same cost per
simulated ps is the fair comparison.

| water_zG, 300 K | dt fs | cost / 0.5 fs step | drift meV/atom/ps | E_tot std meV/atom | max dg(r) vs 0.5 fs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verlet | 0.5 | 1.00 | 0.000 | 0.004 | 0 |
| MTS M = 2 (outer 1.0) | 0.5 | 0.75 | 0.000 | 0.008 | 0.65 |
| Verlet (same cost as M = 2) | 0.67 | 0.75 | 0.000 | 0.008 | 0.23 |
| MTS M = 3 (outer 1.5) | 0.5 | 0.66 | 0.006 | 0.021 | 1.01 |
| Verlet (same cost as M = 3) | 0.75 | 0.67 | 0.000 | 0.010 | 0.61 |
| Verlet | 1.0 | 0.50 | 0.000 | 0.019 | 0.87 |
| MTS M = 4 (outer 2.0) | 0.5 | 0.62 | 0.125 | 0.063 | 2.51 |
| Verlet | 1.5 | 0.33 | 0.229 | 0.080 | 3.15 |
| Verlet | 2.0 | 0.25 | blown after 25 steps | | |

| sto_final, 300 K | dt fs | drift meV/atom/ps | E_tot std meV/atom |
| --- | ---: | ---: | ---: |
| Verlet | 1.0 | 0.000 | 0.0006 |
| MTS M = 2 / 3 / 4 | 1.0 | 0.000 / 0.000 / 0.000 | 0.0016 / 0.0036 / 0.0057 |
| Verlet | 1.25 / 1.4 / 2.0 | 0.000 / 0.000 / 0.000 | 0.0010 / 0.0013 / 0.0023 |
| Verlet | 3.0 / 4.0 | 0.000 / 0.000 | 0.0056 / 0.0110 |

(dg(r): largest difference of a partial g(r) from the 0.5 fs run's, bins 0.02 A, 20 snapshots. Runs that should agree
with their reference, Verlet at 0.67 fs (water) and 1.25 fs (SrTiO3), differ by 0.23 and 0.27, so differences below
~0.6 are sampling noise at 10 ps; only water's M = 4 and 1.5 fs stand out.)

At equal cost per simulated ps, plain Verlet conserves energy as well as or better than impulse MTS in both systems:
water's M = 2 matches Verlet at 0.67 fs, M = 3 is twice as noisy as Verlet at 0.75 fs and worse than Verlet at 1.0 fs
(which costs less), M = 4 heats. SrTiO3 at 300 K runs plain Verlet at 3 fs with the scatter of MTS M = 4 at 1 fs. The
reason is the one the code predicts: q and p follow the L1 environment, so the "slow" LR force carries the fast bond
motion (it is 60% of the force RMS in water) and cannot be held for several steps. **Route 2 is not worth engine work
as impulse MTS.** What the runs do show is time-step headroom: water_zG holds energy at 1.0 fs (no drift over 10 ps,
scatter 0.02 meV/atom) and sto_final at 2-3 fs, i.e. 2x and 2-3x per simulated ps without touching the model.

### Routes 1 and 3: accuracy (measured, Colab A100, engine float32, 30 Nov)

All twelve students trained to the end (CUDA trainer v3, 7 at a time on the A100: water 1,200 epochs in 17-52 min,
sto 300 epochs in 3-14 min). Engine against PyTorch on two valid frames: largest force difference 1e-5 to 4e-5 eV/A
for most, W1a 1.2e-4, S1b 2.6e-4, S1c 1.9e-3 (one-layer students with large forces; float32 noise, not a fault).
RMSEs from the engine on the held-out frames (water: valid 30 / teacher-test 60 / close-test 48 frames of 648 atoms;
sto: valid 30 / teacher-test 60 frames of 320 atoms):

| Student | shape | F valid meV/A | F test | F close | E valid meV/atom | S valid meV/A^3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W0 (water_zG) | lmax 2, lfeat 2, 16,16,16, c 2,2, r 4.2 / 5.8 | 22.9 | 23.1 | 72.9 | 0.17 | 0.093 |
| W0b (seed 22) | same | 22.8 | 22.9 | 80.3 | 0.16 | 0.289 |
| WLa | lfeat 2, 12,8,8, r 3.9 / 5.0 | 26.9 | 26.8 | 80.1 | 0.34 | 0.579 |
| WLb | lfeat 1, 8,8,8, r 3.7 / 4.6 | 29.4 | 29.6 | 105.8 | 0.41 | 0.605 |
| W1a | one layer, lfeat 2, 16,16,16, r 5.5 | 35.3 | 35.5 | 110.7 | 0.53 | 0.248 |
| W1b | one layer, lfeat 2, 16,16,16, r 4.5 | 40.4 | 41.1 | 88.5 | 0.60 | 0.628 |
| W1c | one layer, lfeat 1, 8,8,8, r 4.0 | 45.4 | 46.6 | 96.8 | 0.58 | 1.102 |
| S0d (sto_final) | lmax 3, lfeat 1, 16,16,12,8, c 4,4, r 4.6 | 9.9 | 7.3 | | 0.09 | 0.095 |
| S0 (retrained here) | same | 9.1 | 6.7 | | 0.06 | 0.128 |
| SLa | lmax 2, 16,12,8, c 4,4, r 4.2 | 12.4 | 9.3 | | 0.04 | 0.058 |
| SLb | lmax 2, 12,8,8, c 2,2, r 4.0 | 17.9 | 14.1 | | 0.09 | 0.191 |
| S1a | one layer, lmax 3, 16,16,12,8, r 5.5 | 30.6 | 25.0 | | 0.15 | 0.307 |
| S1b | one layer, lmax 3, 16,16,12,8, r 4.4 | 63.1 | 51.6 | | 0.60 | 0.933 |
| S1c | one layer, lmax 2, 12,8,8, r 4.0 | 87.7 | 68.5 | | 0.29 | 1.322 |

Seed noise (W0 against W0b): forces 0.1 meV/A on valid and test, 7 meV/A on close-test, stress 3x. So the lighter
two-layer presets cost 4-7 meV/A (WLa, +17%) and 6.5 (WLb, +28%) on water, 2.5 (SLa, +25%) and 8 (SLb, +80%) on
SrTiO3; one layer costs 12-23 meV/A on water (+55% to +100%) and 3-9x the force error on SrTiO3, where the second
pass (the LR block, 4.6 A) carries most of the force (F_LR is 0.37 of 0.51-0.54 eV/A RMS).

### Routes 1 and 3: MD and stability (measured, Colab A100, 30 Nov)

`ftbench.py md`: 2 ps Langevin, then 10 ps NVE (water 300 K, dt 0.5 fs, 5,184 atoms; SrTiO3 300 K and 900 K (5 ps
NVE), dt 1 fs, 5,000 atoms). `ftbench.py blocks`: Langevin blocks of 2 ps from fresh velocities (water 20 at 300 K,
SrTiO3 10 at 900 K; friction 0.002/fs), a block counts as blown when the energy or temperature turns non-finite or
T exceeds 3 T0 (checked every 100 fs).

| Student | NVE drift meV/atom/ps | E_tot std meV/atom | max dg(r) vs baseline | first peak r, g | blocks blown |
| --- | ---: | ---: | ---: | --- | ---: |
| W0 | 0.000 | 0.004 | 0 | O-H 0.97, 41.1 | 0 / 20 |
| W0b | 0.000 | 0.005 | 0.55 | O-H 0.97, 40.6 | 0 / 20 |
| WLa | 0.000 | 0.005 | 0.33 | O-H 0.97, 40.9 | 0 / 20 |
| WLb | 0.000 | 0.005 | 0.50 | O-H 0.97, 40.6 | 0 / 20 |
| W1a | 0.000 | 0.005 | 0.28 | O-H 0.97, 40.9 | 0 / 20 |
| W1b | 0.000 | 0.004 | 0.37 | O-H 0.97, 41.0 | 0 / 20 |
| W1c | 0.000 | 0.004 | 1.08 | O-H 0.97, 40.1 | 0 / 20 |
| S0d (300 / 900 K) | 0.000 / 0.000 | 0.001 / 0.002 | 0 / 0 | Ti-O 1.95, 14.3 / 1.91, 9.3 | 0 / 10 (900 K) |
| S0 | 0.000 / 0.000 | 0.001 / 0.002 | 0.30 / 0.32 | | 0 / 10 |
| SLa | 0.000 / 0.000 | 0.001 / 0.002 | 0.26 / 0.39 | | 0 / 10 |
| SLb | 0.000 / 0.000 | 0.001 / 0.002 | 0.25 / 0.48 | | 0 / 10 |
| S1a | 0.000 / 0.000 | 0.001 / 0.002 | 0.27 / 0.41 | | 0 / 10 |
| S1b | 0.000 / 0.000 | 0.001 / 0.002 | 0.38 / 0.50 | | 0 / 10 |
| S1c | 0.000 / blown at step 100 (900 K) | 0.001 / - | 0.29 / - | | **5 / 10** (onsets 600-1,700 steps) |

Every student but S1c holds energy and runs its blocks; the RDF differences are at the seed-noise level (W0b: 0.55)
except W1c's 1.08 (its O-H peak 40.1 against 41.1). S1c, the smallest SrTiO3 one-layer student, is not usable hot.

### Routes 1 and 3: speed (measured, Colab A100-SXM4-40GB, 30 Nov)

`ftbench.py speed`: sustained NVE at dt 1e-4 fs (no list rebuilds: the same setting as the H200 figures), each run
in its own process with a fresh plan cache, 60 warm-up steps, then four blocks of at least 3 s, median of blocks 2-4;
baseline first, in the middle and last, the others twice in opposite orders. The baseline's three runs agree within
0.05%, so did every pair; the SM clock read 1,410 MHz after every run (85-96 W: the step is far from the A100's power
limit). F: the one-layer subset of the deployed student (route 2's inner step).

| Student | water 5,184 ns/atom-step | water 331,776 | x faster (331,776) | F valid meV/A (vs 22.9) |
| --- | ---: | ---: | ---: | ---: |
| W0 (water_zG) | 35.56 | 25.78 | 1.00 | 22.9 |
| WLa | 30.26 | 20.45 | 1.26 | 26.9 (+17%) |
| WLb | 25.67 | 17.54 | 1.47 | 29.4 (+28%) |
| W1a (one layer, r 5.5) | 24.90 | 17.96 | 1.44 | 35.3 (+54%) |
| W1b (one layer, r 4.5) | 18.65 | 13.12 | 1.97 | 40.4 (+76%) |
| W1c (one layer, small) | 13.81 | 9.22 | 2.80 | 45.4 (+98%) |
| W0_F (W0's L1 alone) | 17.45 | 12.00 | 2.15 | |

| Student | sto 5,000 ns/atom-step | sto 320,000 | x faster (320,000) | F valid meV/A (vs 9.9) |
| --- | ---: | ---: | ---: | ---: |
| S0d (sto_final) | 34.21 | 22.47 | 1.00 | 9.9 |
| SLa | 25.50 | 16.47 | 1.36 | 12.4 (+25%) |
| SLb | 23.89 | 15.41 | 1.46 | 17.9 (+80%) |
| S1a (one layer, r 5.5) | 25.40 | 18.24 | 1.23 | 30.6 (3.1x) |
| S1b (one layer, r 4.4) | 20.34 | 14.17 | 1.59 | 63.1 (6.4x) |
| S1c (one layer, small) | 14.67 | 9.42 | 2.39 | 87.7 (8.9x), unstable at 900 K |
| S0d_F (S0d's L1 alone) | 20.76 | 14.49 | 1.55 | |

- **Route 1 (lighter preset): 1.26-1.47x** at ~320K atoms for +17-28% force error on water, 1.36-1.46x for +25-80% on
  SrTiO3. The owner's 1.5-3x is not reached within the family at an acceptable cost: half of the step does not
  shrink with the channels and cutoffs (the census below shows what it is).
- **Route 3 (one layer): 2-2.8x** on water at +76-98% force error (W1b, W1c), stable; on SrTiO3 one layer costs 3-9x
  the force error for 1.2-2.4x, and the fastest one is unstable. A one-layer tier is a water-type option at most.
- The one-layer subset of the deployed students costs 0.47 (water) and 0.64 (sto) of the full step at ~320K atoms
  (0.49 and 0.61 at 5K): the LR block is half the water step and a third of the SrTiO3 step.

### Where a step's time goes: model against neighbour list and the rest (measured, Colab A100, 30 Nov)

`ftprof.sh`: one `cudaProfilerApi` range of 300 (320K) or 500 (5K) NVE steps under `nsys --cuda-graph-trace=node`,
after 300 warm-up steps (dt 1e-4) or 2,000 (MD dt, so the list rebuilds run at their steady rate); kernels grouped by
role (`ftprof.py`). Step = the sustained NVE step without the profiler, same settings, own process. At ~320K atoms
the profiled step equals the kernel sum (no launch gaps), so the shares are shares of the step:

| Student, N | dt fs | step ns/atom | model kernels | graph building (per step) | list rebuild | integrator, guards | rebuild every |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W0 (water_zG), 331,776 | 1e-4 | 25.78 | 22.71 (87%) | 3.04 (12%) | 0 | 0.21 (1%) | never |
| W0, 331,776 | 0.5 | 30.02 | 23.27 (77%) | 3.06 (10%) | 3.52 (12%) | 0.26 (1%) | 12 steps |
| S0d (sto_final), 320,000 | 1e-4 | 22.47 | 21.08 (93%) | 1.30 (6%) | 0 | 0.21 (1%) | never |
| S0d, 320,000 | 1.0 | 24.20 | 21.65 (90%) | 1.33 (6%) | 0.85 (4%) | 0.22 (1%) | 23 steps |
| W1c (one layer), 331,776 | 1e-4 | 9.22 | 7.76 (83%) | 1.37 (15%) | 0 | 0.21 (2%) | never |
| W1c, 331,776 | 0.5 | 10.97 | 7.87 (71%) | 1.38 (13%) | 1.50 (14%) | 0.26 (2%) | 12 steps |
| S1c (one layer), 320,000 | 1e-4 | 9.42 | 8.00 (84%) | 1.30 (14%) | 0 | 0.20 (2%) | never |
| S1c, 320,000 | 1.0 | 10.30 | 8.06 (78%) | 1.29 (12%) | 0.80 (8%) | 0.22 (2%) | 23 steps |

(model kernels: the student's edge, node, MLP, GEMM and ZBL kernels; graph building: the per-step compaction of the
Verlet list (r_outer + skin 0.9 A) to the active edges within each cutoff, `compact_active_ilmlip_f32(_dual)`; list
rebuild: binning, `count_neighbors`, `fill_neighbors`, `sort_gather_rows`; integrator, guards: NVE kernels, skin
check, step guard, publication.) At 5K atoms nsys stretches the step (W0: 43.4 against 35.6 ns unprofiled), so only
shares: water at 0.5 fs model 84%, graph building 8%, rebuild 3%, integrator and guards 4%, launch gaps 6% of the
profiled step; SrTiO3 at 1 fs 91 / 5 / 1 / 4%, gaps 8%.

- **ML inference is 77-93% of the step for the deployed students**; what is outside it is the per-step graph
  building (6-12%, twice as large in water as in SrTiO3 because water_zG has two cutoffs, 4.2 and 5.8 A: the dual
  compaction scans a list at 6.7 A) and, at the MD time step, the list rebuilds (12% in water at 0.5 fs, one rebuild
  every 12 steps costing ~1.8 model steps; 4% in SrTiO3 at 1 fs). Integrator, guards and host glue are 1-2%, launch
  gaps nothing at 320K atoms.
- At the MD time step the step costs +16% (water_zG) and +8% (sto_final) over the dt 1e-4 figures at ~320K atoms
  (+9% and +4% at 5K), so the speed tables at dt 1e-4 flatter water.
- The non-model part does not shrink with the model: for the one-layer W1c it is 3.1 of 11.0 ns at 0.5 fs (29%).

Model kernels by part at ~320K atoms, dt 1e-4 (ns per atom-step):

| Part | W0 (water_zG) | S0d (sto_final) | W1c (one layer, 8,8,8, r 4.0) |
| --- | ---: | ---: | ---: |
| LR-SK polarisation edges, backward / forward | 5.64 / 3.50 | 3.21 / 1.75 | |
| L1 edges, backward (precontract) / forward (sum-swap) | 3.75 / 2.15 | 4.16 / 3.65 | 3.31 / 1.97 |
| L1 node, backward / forward | 1.75 / 0.98 | 2.12 / 1.14 | 1.02 / 0.67 |
| polarisation MLP | 1.65 | 1.71 | |
| q / p heads, backward / forward | 0.92 / 0.68 | 0.94 / 0.67 | |
| GEMMs (readout) | 1.71 | 1.71 | 0.78 (fused readout) |

**Why route 1 bought so little: channels are not what the edge kernels pay for.** W1c has half of W0's channels
(8,8,8 against 16,16,16) and lfeat 1, yet its L1 edge kernels cost 0.88x and 0.92x of W0's, which is just the ratio
of edges, (4.0 / 4.2)^3 = 0.86. The sum-swap and precontract kernels accumulate each edge into a basis tensor
G[lm][species][k] of size (lmax + 1)^2 x S x n_base and contract with the channel weights once per atom
(`ilmlip_l1_edge_fwd_sumswap16_kernel`, `src/ilmlip.cu:1528`; `ilmlip_l1_edge_bwd_precontract_kernel`, `:6679`), so
the edge work scales with edges x (lmax + 1)^2 x n_base, and channels only enter the node kernels and readout (a
fifth of the model). The LR-SK edge kernels likewise scale with the edges within r_max2 (5.8 A in water: 2.6x the
L1 edges). The levers for a faster student of this family are therefore the cutoffs (above all r_max2), lmax and
n_base (the fast path takes n_base 8, 12, 14, 16; 8 is already the smallest), not the channel widths.

## FACTO (arXiv 2611.03276, ByteDance Seed, 2 Nov 2026): what could transfer

FACTO is a foundation model (D 384-2,048, L 4-6, 5 blocks, 6 A cutoff); its fastest variant, FACTO-OAM-S, does 53.7
ASE calls/s on 8,000 Si atoms, about 2.3 us per atom-step (the paper's own figure; GPU not stated in the text read). The
fast50 students run at 13 ns (H200) to 25 ns (A100) per atom-step, about 100x less per atom, so the model as a whole is
not a faster student. Its ideas, against FastLR-SK:

| FACTO idea | In FastLR-SK today | Speed lever for us? |
| --- | --- | --- |
| Atom-centred state; neighbour work only as fusible radial-weighted sums (factorised scalar attention, tensor injection / transport from per-atom projections) | yes: A1 = sum R Y (density trick), q and p formed on atoms, pair and field terms are radial-weighted neighbour sums | no |
| Receiver-owned accumulation without atomics | yes: the LR-SK edge kernels use atomics only for the energy / virial totals (once per warp), not per edge | no |
| Radial filters as linear projections of a fixed basis, no radial MLP | yes | no |
| One cutoff, geometry (r, Y, radial basis) computed once and reused by every block | no: water_zG has 4.2 A (L1) and 5.8 A (LR), two edge sets; compaction 1.26 ns in water against 0.58 in sto (shared 4.6 / 4.6) | **test: WS, WPS** |
| Last block scalar-only, plain reductions, no extra MLP on edges | partly: the LR block's polarisation field (Phi, E, field MLP, heads) is ~7 of 13.9 ns in water, ~5 of 13.1 in sto | **test: WP, WPS, SP (pol_field off)** |
| CG-free coupling by per-atom dot products; body order from depth (5 blocks) | our nu2 invariants are those dot products; the nu3 products (precontract + sum-swap, 3.2 water / 4.7 sto ns) are the CG part | partly in route 1 (lfeat 1: WLb, W1c); a deeper dot-product-only design is a new architecture (trainer + engine), not before the cheap tests say so |
| BF16x3 tensor-core FP32 emulation of the dense projections | the engine has 3xTF32 / hybrid GEMMs for the big models; the students' GEMMs are ~0.9 of 13-14 ns | at most ~0.5 ns: no |
| Muon optimiser, coupled RMS norm | no | accuracy side; might let a smaller student hold accuracy (not tested) |

**Measured (Colab A100, 30 Nov, `ft2.sh` / `ft2b.sh`)**: WP (zG recipe, no polarisation field), WS (zG with one
shared cutoff 4.6 / 4.6), WPS (both), SP (sto_final recipe, no polarisation field), trained like the other students,
engine against PyTorch 2e-5 to 8e-5 eV/A, all stable in 10 ps NVE and in their blocks (water 20 x 2 ps at 300 K,
SrTiO3 10 x 2 ps at 900 K, none blown):

| Student | valid F meV/A | close-test | x faster, ~320K atoms (ns/atom-step) | x faster, 5K |
| --- | ---: | ---: | ---: | ---: |
| W0 (water_zG) | 22.9 | 72.9 | 1.00 (25.78) | 1.00 (35.56) |
| WP: no field | 27.2 (+19%) | 101.8 | 1.03 (25.12) | 0.78 (45.43) |
| WS: one cutoff 4.6 | 27.3 (+19%) | 79.5 | 1.19 (21.59) | 1.14 (31.31) |
| WPS: both | 31.6 (+38%) | 83.6 | 1.29 (19.99) | 1.03 (34.64) |
| S0d (sto_final) | 9.9 | | 1.00 (22.47) | 1.00 (34.20) |
| SP: no field | 20.1 (2.2x) | | 1.21 (18.57) | 1.01 (33.72) |

- Dropping the polarisation field buys nothing in water at the engine's current paths (WP: the field-free LR-SK
  runs off the tuned `fast_sym` kernels) and costs SrTiO3 2.2x its force error: the field stays for oxides.
- One shared cutoff is the better FACTO lesson: WS keeps close-test at the baseline's level and is 1.19x faster
  (one compaction pass, half the LR edges, more L1 edges). It is in the same class as route 1's WLa (26.9, 1.26x).

### Time-step headroom of the lighter students (measured, Colab A100, 30 Nov, `ft3.sh`)

- **Every student holds the larger step.** Water at 1.0 fs (twice water_zG's deployed 0.5 fs): 10 ps NVE with drift
  at most 0.002 meV/atom/ps and E_tot std 0.017-0.021 meV/atom, RDF within max dg 0.17-0.47 of W0, 20 x 2 ps blocks
  at 300 K none blown (W0, WLa, WLb, W1a, W1b, W1c, WP, WS, WPS). SrTiO3 at 2.0 and 3.0 fs (300 K) and 2.0 fs (900 K):
  drift at most 0.001, 10 x 2 ps blocks at 900 K none blown (S0d, SLa, SLb, S1a, S1b, SP).
- Step cost at that step, rebuilds included (~320K atoms, 2,000 warm-up steps; ns/atom-step): water at 1.0 fs W0 33.68,
  WLa 25.32, WLb 21.98, W1b 17.01, WP 32.92, WS 26.25, WPS 24.35; SrTiO3 at 2.0 fs S0d 25.23, SLa 18.69, SLb 17.44,
  S1b 15.98, SP 21.05 (S0d at 3.0 fs 26.21). Against dt 1e-4 (W0 25.78, S0d 22.47) the rebuilds add ~31% in water at
  1 fs and ~12% in SrTiO3 at 2 fs. Per simulated ps, W0 at 1.0 fs costs 0.65 of W0 at 0.5 fs.

### Edge-lean presets: today's channels, shorter cutoffs (measured, Colab A100, 30 Nov, `ft4.sh`)

| Student | what | valid F meV/A | test F | close F | ns/atom-step, ~320K, dt 1e-4 | x faster |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W0 (water_zG) | 16,16,16, lfeat 2, c 2,2, r 4.2 / 5.8 | 22.9 | | 72.9 | 25.78 | 1.00 |
| WE1 | as W0, r 3.9 / 4.6 | 28.4 (+24%) | 28.5 | 81.1 | 20.02 | 1.29 |
| WE2 | as W0, r 3.7 / 4.6 | 29.1 (+27%) | 29.2 | 79.9 | 19.75 | 1.31 |
| WE3 | as W0, r 3.7 / 4.2 | 31.4 (+37%) | 31.7 | 76.0 | 18.61 | 1.39 |
| WLb (route 1) | 8,8,8, lfeat 1, r 3.7 / 4.6 | 29.4 | | | 17.54 | 1.47 |
| S0d (sto_final) | lmax 3, 16,16,12,8, c 4,4, r 4.6 / 4.6 | 9.9 | | | 22.47 | 1.00 |
| SE1 | lmax 2, 16,16,16, c 4,4, r 4.0 / 4.0 | 13.7 (+38%) | 10.4 | | 16.93 | 1.33 |
| SLb (route 1) | lmax 2, 12,8,8, c 2,2, r 4.0 / 4.0 | 17.9 | | | 15.41 | 1.46 |

- All stable: 10 ps NVE (water at 0.5 and 1.0 fs, SrTiO3 at 300 and 900 K), blocks none blown; engine against
  PyTorch as in the earlier rounds.
- WLb's figure is ft4's second (reversed-order) run, equal to the first round's 17.54; ft4's first WLb run (20.96)
  overlapped a 15-second correctness job of this session on the VM (16:41 VM time) and is discarded.
- **Conclusion for FastLR-SK**: cutoffs, channels, lmax and the field (routes 1-3, FACTO tests, edge-lean presets)
  give at most ~1.3-1.5x within the owner's +50% bar. Anything beyond that needs a new architecture
  (`plans/fast-student-redesign.md`, Loup-T).

## Estimates

(kept apart from the measurements)

From the H200 kernel sums of the fast50 students at ~320K atoms (ns per atom-step; nsys, so the parts, not the step):

| Part | water_zG | sto_final | In the one-layer subset (F)? |
| --- | ---: | ---: | --- |
| L1 precontract | 2.02 | 2.47 | yes |
| L1 sum-swap | 1.14 | 2.25 | yes |
| LR-SK polarisation backward | 3.18 | 1.97 | no |
| LR-SK polarisation forward | 1.96 | 1.02 | no |
| L1 node backward | 0.82 | 1.11 | yes (one-layer kernels) |
| L1 node forward | 0.53 | 0.69 | yes |
| polarisation MLP | 1.02 | 1.06 | no |
| edge compaction | 1.26 | 0.58 | partly (one cutoff) |
| GEMMs | 0.94 | 0.94 | partly (readout) |
| heads (q, p) | 0.82 | 0.86 | no |
| sum | 13.85 | 13.11 | |

- **F (route 2's inner step, and roughly a one-layer student of the same L1)**: about 6-7 of 13.9 (water) and 7.5-8 of
  13.1 (sto), so C_F / C_full ~ 0.5 (water) and ~0.6 (sto).
- **Impulse MTS** at the same inner dt: (1 + (M - 1) C_F / C_full) / M = 0.75 / 0.67 / 0.63 of a step for M = 2 / 3 / 4
  (water), 0.80 / 0.73 / 0.70 (sto): 25-37% off, if the drift allows it.
- **One layer**: C_F scaled by the neighbour count (r_max^3) and the channel widths; below 1 ns per atom-step needs
  a much smaller L1 than fast50's (taper 8,8,8, lfeat 1, r 4.0 is the probe).
