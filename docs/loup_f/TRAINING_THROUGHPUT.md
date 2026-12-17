# Loup-F V4 training throughput

## V35 first interaction: evaluate four live controls

On sm_89, static `cuobjdump -sass` counts in the production S1-D
forward/reverse kernels (V32 → V35): FFMA 300/1409 → 169/1014,
LDG 232/567 → 119/342. No local load/store instructions. Register
counts 255/255 → 147/254 on both sm_86 and sm_89. These are counts
in the binary, not dynamic issue or memory transactions. The reverse
still has high register pressure. See [training and whole-step clocks](PRETRAINING_LONG.md#four-active-spline-coefficients-first-matched-screen)
for the trained comparison; training does not speed up proportionally.

## Training normalization on the directed model

One full input-standardization pass, **not an optimizer epoch**. RTX 4000
Ada, fresh builds and caches in both orders, two warm-ups per process,
≥3.1 s per measured arm, batch 256. [Individual timings and numerical
checks](standardization30.csv). Same trained V19 snapshot, all 16,779
structures (219,752 atoms, 3,355,996 directed first-shell edges) from the
two smoke splits already prepared on the host. Include packing, transfers,
feature computation and host statistics. Exclude file I/O and neighbor setup.

| Order | Original, s | S1-only, s |
|---|---:|---:|
| ABBA | 0.16138 | 0.05438 |
| BAAB | 0.16212 | 0.05418 |

The new pass fits the same 55 means and inverse deviations with one
chemical table per pass and up to 256 frames per chunk instead of 32.
Max change across all calls including warm-ups: 5.51e−10 standard
deviations in the mean, 1.12e−8 relative in the inverse deviation.
Recompute the table on the next evaluation or optimizer step. Use
`--timing` on a fresh fit to see `standardization_s`; no claim about
training convergence, full-pool speedup or the cost of resuming a fit.

## V14 chemical filters: full blocked-SOAP updates

Three successive changes on real DFT data. First reduce the matrix adjoint by pair in a CTA before scattering to the element factors. Then rotate **both** the basis and destinations of the eight table atomics by lane XOR. Finally share 320 radial contractions per CTA before the eight projections, costing 1,280 B shared and 38 → 40 forward registers on A4000. None changes MD. At 256 frames/update (last batch partial), 16,779 training frames per epoch, same-process ABBA then BAAB, reversed build order and fresh caches, including completed optimizer work:

| Change | GPU | Updates/arm | ABBA A → B, µs/update | BAAB A → B | Evidence |
|---|---|---:|---:|---:|---|
| Original → CTA | RTX A4000 | 1,320 | 3939.52 → 3316.00 | 3962.70 → 3339.36 | [updates](matrix_cta_updates.csv), [parity](matrix_cta_parity.csv) |
| CTA → striped | RTX A4000 | 1,320 | 3355.66 → 3220.98 | 3402.59 → 3269.33 | [updates](matrix_stripe_updates.csv), [parity](matrix_stripe_parity.csv) |
| CTA → striped | RTX 4000 Ada | 1,584 | 2950.50 → 2779.14 | 2953.44 → 2781.38 | [updates](matrix_stripe_ada_updates.csv), [parity](matrix_stripe_ada_parity.csv) |
| Striped → shared projection | RTX A4000 | 1,320 | 3224.40 → 3185.24 | 3261.50 → 3230.05 | [updates](matrix_projection_updates.csv), [parity](matrix_projection_parity.csv) |

Do not multiply independent timings or extrapolate to the million-frame mix. On A4000 the [table reverse](matrix_training_trace.csv) fell 700.88 → 30.33 µs (40 → 38 registers, 3,200 B shared, no stack); [S1 mixed edge reverse](matrix_stripe_trace.csv) 821.63 → 570.11 µs (80 registers, 192 B stack unchanged). These are CUPTI kernel means over 192 interior updates, not epoch timings.

One trained 278,517-weight parent, same 3,210-atom batch (59,332/114,390 directed edges); check gradient, energy, forces, learned virial before the common ZBL and first optimizer step, including the 0.707 Å probe. Gradient relative L2 A/B ≤4.2e-6. First **update** differences are much larger (~18% relative L2 even A/A), EMA ~0.018%; not a bitwise replay. Use independent fits to measure generalization. The fast table reverse must also add to existing pair gradients when accumulating batches, verified against generic FP64 on C2 and C4, K4/K5, local and P14.

## A100 qualification at 5,000 atoms

**Robust K5 now meets the 120 ns/atom-step target with Verlet.** The standalone native executable took **111.36 ns/atom-step** (0.557 ms/step) on the 5,000-atom STO benchmark below. This is a whole-step rate at 1 fs, not a force-call estimate or a general small-cell stability result. The trained checkpoint, FP32 contractions, analytic gradients, stress, skin and timestep are unchanged. Only the MD input adjoint reads transposed dense weights, prepared once at model load. Checkpoints and training still use their original layout.

[Standalone trajectories](qualification_a100_packed_runs.csv), same protocol and hardware as below. Each trajectory passed its 10 ps peak-energy gate. The target applies to the single-force path; the more stable 4MN integrator still costs five forces.

| Robust / MatPES | Velocity seeds | ns/atom-step | Worst peak meV/atom |
|---|---|---:|---:|
| Verlet | 42–44 | 111.36 | 0.007655 |
| 2MN | 42 | 212.33 | 0.000243 |
| 4MN | 42 | 514.49 | 0.000119 |

[40-atom reference checks](qualification_a100_packed_parity.csv): robust K5 and direct K4 passed nominal and 0.8 Å contact in original, packed graph and packed eager modes. The separate contact specialist remains unqualified: at 0.8 Å its force RMSE was identical at printed precision (3.0068 × 10⁻⁵ eV/Å) in all three modes. The FP32-derived bound varied, passing the original in this repeat and failing both packed runs. The original also failed in the first measurement below. No tolerances were changed.

### Where the second interaction spends time

[CUPTI activities](trace108.csv) on RTX 4000 Ada, the same moving
5,000-atom STO input and V33 executable for all four checkpoints.
Sum device activities from geometry through force completion over
1,249 interior steps per model. The step span also includes time
outside that region. **Neither column is an uninstrumented clock.**

| Seed 42 checkpoint | Force activities µs | S1 edge forward + reverse share | Step span µs |
|---|---:|---:|---:|
| V30 rank 16, P14, E100 | 845.91 | 45.33% | 934.14 |
| + adaptive transport, E100 | 964.93 | 39.66% | 1,056.61 |
| V32 pair support, adaptive, E12 | 1,007.62 | 41.60% | 1,099.39 |
| V33 separate transport filters, E12 | 1,003.19 | 41.81% | 1,094.48 |

V32 S1 edge reverse, forward and geometry take 260.01, 159.18
and 155.52 µs respectively. Increasing computation at every edge
is not free. Compare to the [actual paired whole-step windows](support105s42_ada.csv)
before spending MD time on more passes. The E12 and E100 fits are
different checkpoints; this is not a scaling law or an A100 estimate.

### Force-kernel profile

The original site dense reverse kernel took **151 µs**, about a quarter of the eleven force kernels. In the reverse dot products, adjacent lanes previously read weights 64 or 16 floats apart. A read-only transpose gives contiguous reads in both loops without changing summation order. For 83 elements it adds 348 KiB plus at most 124 bytes of alignment on the device.

[Original per-kernel timings](qualification_a100_profile.csv) and [sampling windows](qualification_a100_profile_runs.csv): CUDA 13.2 CUPTI concurrent kernel, copy and memset activities, graph node timestamps, no dropped records. Use the same command below with 1,500 steps; average steps 251–1,499, excluding setup, warmup and teardown. At skin 0.5 Å, the median across seeds 42–44 was 598.19 µs in the eleven force kernels, 9.80 µs amortized in list kernels and 31.14 µs in integration and sampling. Copies and clears were another 9.37 µs. The remaining traced gaps include instrumentation and scheduling; they are not a CPU time measurement. Untraced 6,000-step controls gave a median 138.30 ns/atom-step. The single-seed 0.2 and 1.0 Å skin controls gave 135.88 and 147.65, respectively. Neither reached 120.

**Isolated layout experiment.** Both layouts in one process, mirrored compilation and execution order (ABBA seed 42, BAAB seed 43), fresh cache per process, A original / B transposed. Each [untraced arm](qualification_a100_layout.csv) ran 10,000 full steps and passed; all arms retained, including the first at 147.29. Pooled median 136.41 → 110.80 ns/atom-step (1.231×; by order 1.278× and 1.233×). [Separate traces](qualification_a100_layout_trace.csv) confirmed B engaged: reverse dense 151.20 → 17.61 µs, sum of all force kernels 602.09 → 469.08 µs. [Full-cell force comparison](qualification_a100_layout_parity.csv): cross-layout RMS differences 2.13–2.24 × 10⁻⁷ eV/Å, within repeat variation. [Nominal and contact checks](qualification_a100_layout_checks.csv) passed for both builds. The standalone rates above are not included in this paired ratio.

**Next targets.** In the [standalone packed trace](qualification_a100_packed_trace.csv) (seed 42), S1 reverse took 104.77 µs, P14 78.42 µs and S1 forward 73.21 µs of 467.65 µs total. Start with sender-gradient gathers in S1 reverse and the half-warp moment reduction in S1 forward. The [original resource census](qualification_a100_profile_sass.csv) reports 204/195 registers per thread respectively, no local spills. Register pressure is a hypothesis, not a measured stall breakdown. The census counts static SASS instructions, not executed instructions.

### Original layout baseline

At 120 ns/atom-step the budget is 0.600 ms/step. [Robust K5](PRETRAINING_LONG.md#harder-omat24-training-geometries) originally took 0.6824 ms at 1 fs, 13.7% above budget. [Individual trajectories](qualification_a100.csv), NVIDIA A100-SXM4-40GB, 400 W cap, driver 620.70.10, native CUDA 13.2 `sm_80`, one trajectory on one GPU. Absolute measurements, not a paired kernel speedup.

| EMA seed 42 / head | Integrator | Fresh forces/step | ns/atom-step | Largest peak error (meV/atom) |
|---|---|---:|---:|---:|
| Robust / MatPES | Verlet | 1 | 136.47 | 0.007647 |
| Joint 24 / MatPES | Verlet | 1 | 136.50 | 0.008169 |
| Contact / QE | Verlet | 1 | 137.39 | 0.010108 |
| Robust / MatPES | 2MN | 2 | 263.86 | 0.000245 |
| Robust / MatPES | 4MN | 5 | 645.33 | 0.000121 |

Time the **entire** step, not a force call. STO QE validation frame 0, repeated 5×5×5 without changing density. Velocity seeds 42–44 for Verlet (median time, worst peak), 42 only for 2MN/4MN. The three Verlet checkpoints ran in table order, reversed order, then table order. Each run used a new process and cache; record monotonic wall time between flushed steps 0 and 10,000, divided by 50 million atom-steps. This includes skin checks, rebuilds, integration, energy, force, virial and output, not setup or the initial force. NVML sampled clocks, power, device memory and compute processes every 50 ms; no second compute process observed. All eleven 10 ps runs passed the 0.02 meV/atom physical energy threshold. Only the nine Verlet runs test the one-force gate.

[Separate 40-atom checks](qualification_a100_checks.csv) used the original untiled frame, first nominal and then with `--contact 0.8`. All three passed nominal checks, but **only robust passed both**. Joint 24 missed the close stress bound (1.960 vs 1.743 × 10⁻⁷ eV/Å³); the contact specialist missed the force bound (3.007 vs 2.977 × 10⁻⁵ eV/Å). Both O(3) tests passed in every case. The finite-difference status is cumulative after parity. Do not infer cross-device parity from the earlier Ada checks, or small-cell stability from an extensive average.

```bash
make -C tools/loup_f_md ARCH=sm_80 NVCC="$(command -v nvcc)" all census
# The measured executable relinked the same object with static host runtimes.
nvcc -arch=sm_80 build/loup_f_md/sm_80/loup_f_md.o -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -ldl -o md-sm_80
./md-sm_80 --ckpt "$ckpt" --head "$head" --xyz sto-5000.xyz --mode nve --skin 0.5 \
  --integrator "$method" --dt-fs 1 --steps 10000 --every 250 --seed "$seed" --temp 300
```

Use `head=matpes` for both broad fits, `head=dft` for the specialist, and `method=verlet`, `2mn` or `4mn` as above. Leave graphs enabled. The [small-cell protocol](../../tools/loup_f_md/README.md) defines the peak and the distinct gate keys.

## K5 compact SOAP and schedule cost

On a strictly idle RTX 4000 Ada, the compact Jacobi specialization (`dfe9a4f`) reduced **full update** cost from 0.821953 to 0.811250 ms on MatPES and from 0.699688 to 0.688242 ms on OMat24. Same-process ABBA, both build orders, trained K5 inputs, 44 × 128 updates per arm (≥3.87 s). AB / BA speed ratios: 1.01364 / 1.01361 and 1.01658 / 1.01628. Whole-call savings: 0.71% / 1.12%. The larger Jacobi-only trace improvements (205.70 → 178.85 and 204.99 → 181.65 µs/update) are **not** whole-trainer savings.

All 25 warm/cold solver comparisons matched bitwise. Integrated gradient relative L2 A/A vs A/B was 1.25e−6 vs 1.39e−6 and 8.06e−7 vs 8.18e−7. Maximum nominal/close force difference was 2.39e−7 eV/Å or smaller. Optimization does not make the entire training trajectory deterministic. See [the two-head runs](PRETRAINING_LONG.md#joint-k5-one-trunk-two-dft-heads) for actual time to accuracy on different schedules. Those fits predate this change; do not compound speed ratios.

## Joint K5 whole-step cost

[36 individual runs](frontier_timings.csv) on RTX 4000 Ada (130 W cap); the same `dfe9a4f` native binary, MatPES head, EMA seed 42, STO QE validation frame 0 tiled 5³ / 10³ / 20³. Median of three strict-idle runs per cell in **ns/atom-step**, 1 fs NVE, 300 K initial, 0.5 Å skin, graph on. Wall time from step zero through final output includes rebuilds, integration, forces, energy, virial and diagnostics, not initialization. All measurements ≥4.4 s. These are absolute rates for two different trained checkpoints, not a kernel speedup comparison.

| Model / new full forces per step | 5,000 atoms | 40,000 | 320,000 |
|---|---:|---:|---:|
| Joint 12 / Verlet (1) | 174.87 | 160.03 | 158.57 |
| Joint 24 / Verlet (1) | 175.76 | 160.75 | 158.49 |
| Joint 12 / 2MN (2) | 340.66 | 315.39 | 311.86 |
| Joint 24 / 2MN (2) | 342.49 | 316.62 | 312.70 |

All of these timing trajectories report `NOT_10PS`. Do not infer a 10 ps pass or an A100 rate from them.

## Earlier direct K4 passes

**The second optimization pass cut training time per update by about half versus `67bbd59`**, to 0.8145 ms on MatPES and 0.6971 ms on OMat24. These are measurements of direct V4 training on RTX 4000 Ada, not projections for a full corpus, joint training, other GPUs or MD.

| Corpus | Train ms/update A → B | Train speedup | By build order AB / BA | Warm native call (s) A → B | Call speedup |
|---|---:|---:|---:|---:|---:|
| MatPES | 1.6603 → 0.8145 | 2.0384× | 2.041× / 2.039× | 11.8038 → 6.5695 | 1.7968× |
| OMat24 | 1.5139 → 0.6971 | 2.1718× | 2.177× / 2.170× | 10.5239 → 5.4273 | 1.9391× |

A is the first-pass winner (B3, `67bbd59`), B the [native trainer](../../tools/loup_f_gate1/README.md) at `621bf55`. Each side ran four times, **40 epochs × 128 updates** per run, each ≥3.55 s of training. Speedups are ratios of medians. Final EMA validation force RMSE (meV/Å) varied across repeats: MatPES A 453.65–465.89, B 445.13–459.17; OMat24 A 588.76–614.09, B 589.26–600.67. These short runs do not establish equal convergence.

**Earlier comparison, not cumulative.** At 18 epochs, `80ca593` (timer synchronized after its last update) → `67bbd59` took 5.1279 → 1.6633 ms/update for MatPES and 4.2416 → 1.5193 for OMat24, speedups 3.0830× and 2.7919×. Warm calls sped up 2.6294× and 2.4732×. The second pass remeasured `67bbd59` with a longer schedule. Do not multiply the ratios.

**Full-split check.** Fresh initialization, seed 42, 131,072 training frames × 3 epochs, batch 32, 512 validation frames. One standalone run per side and corpus on a strictly idle sm89 GPU, not ABBA. Training time fell in both cases; final EMA validation force RMSE rose slightly in both. One seed cannot resolve an accuracy trend.

| Corpus | Train ms/epoch A → B | Epoch 3 force RMSE (meV/Å) A → B |
|---|---:|---:|
| MatPES | 6819.33 → 3395.20 | 457.33 → 458.72 |
| OMat24 | 6133.64 → 2827.07 | 506.13 → 507.90 |

## Workload and timing

Both ABBA comparisons used the same [direct 128k × 3 final checkpoint](pretraining_fits.csv) per corpus (seed 42, Reg1, shifted ZBL), fresh optimizer state and no test split. From the ordered [128k training and 512 validation splits](PRETRAINING_128K.md), take frame `s*b + (17*b+3)%s` in each zero-based block `b` of length `s=32` for training or `8` for validation. This gives 4,096/64 frames. For `head=matpes` or `omat24`:

```sh
loup_f_train --load-ckpt "$checkpoint" --train-head "$head=$train4096" \
  --valid-head "$head=$valid64" --epochs 40 --batch 32 --eval-every 1 \
  --lr 0.003 --lr-final 0.0001 --ema 0.98 --wE 1 --wF 20 --wS 5 --seed 42 --timing
```

This reproduces the workload, not the paired harness. On an idle RTX 4000 Ada, build each side separately with CUDA 13.2.86, `-O3 -std=c++17 -arch=sm_89`, fresh caches and isolated symbols. Load both into one process, warm each for one epoch, then run ABBA without profiling. Repeat in a second process with reversed build/load order. Each arm reloads its starting checkpoint. Train time includes shuffling, uploads, forward/backward and completed optimizer steps. Native-main time also includes parsing, setup and evaluation every epoch, **not** process/library startup or checkpoint writes.

SHA-256 prefixes: second-pass source manifests A/B `15b4773fc89b` / `721863177003`, standalone B trainer sm89 `1e4f64a70f71`; MatPES/OMat24 starting checkpoints `2b63a0fcb3f6` / `768646d19689`.

## Wider S1-B sites (`--k2 5`)

Compared with `621bf55`, using the same two-order ABBA procedure and 4,096/64 workload above. At each width both sides loaded the **same trained checkpoint**, not the same weights across widths. For width 4 use the checkpoints above; for width 5 use the corresponding seed-42 direct 128k × 3 controls trained with `--k2 5` (SHA-256 prefixes MatPES `26d295a27f61`, OMat24 `556d30325c94`). The checkpoint supplies the width at load. These are short throughput measurements, not full-split or long-fit accuracy results.

| Corpus | Width 5 train ms/update | Speedup AB / BA | Median train / call speedup | Default width 4 train / call time change |
|---|---:|---:|---:|---:|
| MatPES | 2.62473 → 0.82523 | 3.187× / 3.174× | 3.181× / 2.776× | +0.08% / +0.01% |
| OMat24 | 2.54535 → 0.70141 | 3.628× / 3.626× | 3.629× / 3.201× | +0.35% / +0.29% |

On the first width-5 update (40-epoch schedule), gradient relative L2 for baseline repeat / optimized versus baseline was `1.59e−6 / 1.52e−6` on MatPES and `8.25e−7 / 9.31e−7` on OMat24. Across the four nominal and close-contact EMA probes below, maximum absolute force differences were ≤4.77e−7 eV/Å. Interleaving widths 4 → 5 → 4 and reloading width 5 changed pooled E/F/W by at most 2.91e−7 relative L2. The native FP64 gradcheck passed, including FP32 comparisons against generic FP64 for widths 3–6, mixed angular masks and the last of 55 input-gradient rows.

## Setup and time to validation accuracy

Building all cutoffs together and fitting the energy offsets on the species
present in each structure reduces CPU setup time. For the two 4,096-frame
training samples together (g++ 11.4, `-O3 -std=c++17`, serial, same-process
ABBA), parsing through ZBL and E0 fitting took 526 → 278 ms and 521 → 278 ms
in the two build orders. With a 5.5 Å tail: 729 → 338 ms and 738 → 338 ms.
The ordered neighbor lists, ZBL energies/forces/virials and all 162 atomic
offsets matched bitwise. This does **not** shorten a GPU training epoch.

**Larger training pools, host setup.** On `leto`, C++17 `-O3`, warm files,
`--data-threads 1,8,4,4,8,1` in one process. Mean read + prepare seconds
per call for the two 1/8-thread observations, respectively: 8,253 MatPES
structures 0.254 → 0.064, 8,526 OMat24 structures 0.234 → 0.048. Both
CSR lists, ZBL energies/forces/virials, labels, frame order and vocabularies
matched the previous serial loader exactly. On a separate Ada workstation
the 2,019,167-frame random expansion took 7.14 s to read/assign and
8.17 s to prepare with eight threads. These times exclude standardization,
device upload and training. They are **not** per-epoch speedups.

Separate K5 schedule screen **before** the CPU change: `8fbc518`, one
fresh seed-42 fit per row on the [128k splits](PRETRAINING_128K.md),
same initial and final LR, 12,288 updates. Times are train-only / whole
process in seconds. Validation E/F/S are final EMA RMSE in meV/atom,
meV/Å and meV/Å³. All runs used the same 512 validation frames per corpus.

| Corpus | Batch / SOAP refresh | Epochs | Seconds | E / F / S |
|---|---:|---:|---:|---:|
| MatPES | 32 / 10 | 3 | 10.06 / 27.28 | 425.64 / 452.04 / 28.755 |
| MatPES | 32 / 32 | 3 | 9.06 / 25.48 | 423.40 / 454.44 / 30.101 |
| MatPES | 64 / 32 | 6 | 13.17 / 29.63 | 374.10 / 418.39 / 34.695 |
| OMat24 | 32 / 10 | 3 | 8.82 / 21.94 | 306.83 / 510.29 / 31.329 |
| OMat24 | 32 / 32 | 3 | 7.76 / 20.76 | 301.05 / 512.94 / 30.502 |
| OMat24 | 64 / 32 | 6 | 10.40 / 23.61 | 285.83 / 484.25 / 28.206 |

Increasing refresh spacing alone saved training time but gave slightly
higher F in both fits. Doubling the batch at equal updates showed the model
twice as many frames, cost more time and lowered F, but raised MatPES stress
error. Batch 32 sampled epochs 1/2/3 and batch 64 sampled 1/3/6. These
are single runs, not evidence that changing refresh preserves accuracy.

## Second-pass kernel breakdown

Separate one-epoch CUPTI traces of B, **µs per update** over 128 updates. These are selected kernel groups, not wall times or independent speedups. SOAP eigensolves ran 13 times; the table amortizes their cost over all updates.

| Corpus | S1 sites | S1 edges | S2 pairs | SOAP matrix passes | SOAP eigen | Cautious Adam |
|---|---:|---:|---:|---:|---:|---:|
| MatPES | 204.50 | 169.49 | 149.70 | 77.27 | 210.47 | 14.64 |
| OMat24 | 206.23 | 113.52 | 88.77 | 76.81 | 211.09 | 14.76 |

- FP32 S1-B/P14 (`H1=64`, `H_exp=16`) splits features, dense layers and packet work across warp lanes and accumulates W1 gradients in site groups. The trace used `k2=4`; the same path now covers `k2=5` and `6` (both capped at five vector channels). Other shapes and FP64 retain generic site evaluation.
- Reg1 specializes FP32 S1-B edges and P14 force and dual pair passes independently. The energy-only pair kernel stays generic. Directed edges, per-species angular limits, cutoffs and precision are unchanged.
- Two-sided FP32 SOAP partitions eligible matrices once, using a warp for widths ≤5 and shared projections for thin blocks such as 16×64 and 3×70. Other blocks keep their generic paths. Jacobi indexing and large-field Adam tiling change scheduling, not the preconditioner, refresh interval or field-wide cautious mask count.

## Second-pass numerical limits

One fixed update with the same live weights, first shuffled batch and **12-epoch** learning-rate schedule, separate from timing. Entries are **A/A repeat / A/B**, relative L2 against the first A. ΔP and ΔEMA compare the update vectors, not final weights. The optimizer gradient norm agreed with a host recomputation to relative tolerance `5e−6`.

| Corpus | Force | Loss | Gradient | ΔP | ΔEMA |
|---|---:|---:|---:|---:|---:|
| MatPES | 3.89e−7 / 4.17e−7 | 7.25e−9 / 2.98e−9 | 2.75e−6 / 3.49e−6 | 8.36% / 8.54% | 2.61% / 2.66% |
| OMat24 | 7.29e−8 / 7.30e−8 | 9.86e−9 / 5.97e−9 | 1.29e−6 / 1.38e−6 | 13.69% / 13.81% | 3.91% / 3.94% |

Mean `B−A` and mean `(B−A)·sign(A)` over components, respectively: MatPES forces `−1.62e−10 / −8.56e−9` eV/Å, gradients `−5.02e−9 / −1.23e−8`; OMat24 forces `−6.76e−9 / −2.83e−8` eV/Å, gradients `−4.41e−9 / −3.40e−8`. FP32 reduction order changes and baseline atomics are nondeterministic. Small gradient differences coexist with substantial update variability even on A/A. This is not bitwise replay.

Independent trained-EMA probes on actual validation frames, not synthetic compressions. Maximum absolute A/B component differences include all energy offsets and core terms. W is the six-component virial, not stress.

| Corpus / one-based frame | Closest pair (Å) | E (eV) | F (eV/Å) | W (eV) |
|---|---|---:|---:|---:|
| MatPES 195 | Si–O 1.65511 | 7.15e−7 | 3.58e−7 | 8.58e−6 |
| MatPES 40 | H–H 0.70721 | 2.38e−7 | 4.77e−7 | 4.77e−7 |
| OMat24 81 | Se–Se 2.35764 | 9.54e−7 | 2.38e−7 | 9.54e−7 |
| OMat24 355 | H–H 0.85903 | 5.96e−7 | 2.98e−7 | 1.91e−6 |

## Standalone checks

- **sm89: 18/18 invocations passed**, including 53/53 selftests each for FP32 and FP64, V3 P8+tail, an edgeless cell, V4 32+1 resume/reload on both corpora, ridge, Gate0A export, frozen-trunk transfer and nominal MD parity/finite differences/O(3). These are not timing comparisons.
- `loup_f_train_f64 --gradcheck` passed all six FP64 cases: F/W/parameter/ZBL finite differences `<1e−6`, O(3) E/F `<1e−12`, Newton III `<1e−13`. FP32 versus generic FP64 required `||g32−g64||₂ ≤ 5e−4 ||g64||₂ + 1e−7` for the whole gradient and each shared block. Relative L2 was `1.06e−6` overall and `1.85e−6 / 2.21e−6 / 2.00e−6 / 1.13e−6` for mix, S1 basis, pair coefficients and S2 basis. `paths=0x7f` confirms dual P14 and full-warp and fallback paths at all three reduction widths.
- An earlier native FP32 smoke reload failed (`1.53e−5` combined E/F RMSE drift vs `<1e−5`). Smoke now requires exact live/EMA state and that numerical gate on FP64 EMA evaluations. Native metrics must be finite; their difference is diagnostic. The sm89 round trip matched exactly, with FP64 drift `0` and native FP32 drift `9.87e−6`.

## Warp sites in fixed-cell MD

On an idle RTX A4000 (sm86), replacing the serial site kernels with the warp forward and input-only reverse accelerated [native MD](../../tools/loup_f_md/README.md) in both build orders. For **5k / 40k / 320k atoms** (5³ / 10³ / 20³ copies of SrTiO₃ QE validation frame 0), median **ns/atom-step** went from 527 / 626 / 743 to **423 / 386 / 396** (1.25× / 1.62× / 1.88×) for the width-4 MatPES 128k replay specialist (`dab757131105`) and from 554 / 680 / 791 to **455 / 411 / 419** (1.22× / 1.65× / 1.89×) for the width-5 broad MatPES 128k × 3 repeat (`0be6a6b1c59f`). These compare implementations at fixed weights, not widths. Each same-process ABBA arm timed ≥4.19 s after warmup, excluding output but including graph launches, 0.5 Å skin checks and rebuilds, energy, forces, virial and synchronized diagnostics. Each 1 fs **2MN** step uses two fresh force evaluations. In separate 10 ps probes of the specialist and both widths on each corpus’s nominal frame above, **all five Verlet runs failed** the 0.02 meV/atom peak gate. Four passed 2MN; width-5 MatPES failed (0.04216). Both width-5 broad checkpoints reproduced the serial kernels’ logged trajectories for both integrators, including that failure.
