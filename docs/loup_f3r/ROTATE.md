# Parent-balanced V42/V44 training

[Sampling rule](PARENT_DRAW.md) · [Study decisions](DATA.md) · [Native replay](../../tools/loup_f3r_screen/rotate_draw.cpp) · [Training and signed reports](../../tools/loup_f3r_screen/rotate.py)

## E24 training receipt — 18 December 2026

[Signed report](rotate_e24.json) `02a1b04972cdffcd209fea6d06418ed5a5f9a63f4d1bd5acccc3150d404900b5` · [288 epoch rows](rotate_e24.csv) · [commands and controls](rotate_e24_prepared.json) · [build hashes](rotate_e24_build.json) · [inputs and order](rotate_e24_frozen.json).

All **12** fits completed at the fixed 24-epoch budget: 1,179,648 optimizer updates and 301,989,888 presentations in total. The three guards started at 13:39:08 CET on idle GPUs. Training exited cleanly on leeloo at 14:14:54, leto at 14:15:20 and trillian at 14:21:32. The complete CPU audit signed at 14:22:42. No retry, dropped fit, replacement seed or best-checkpoint selection. Peak trainer RSS across fits was 132,202,944 KiB (126.1 GiB); GPU free memory at admission is **not** peak device usage.

The [native build](rotate_e24_build.json) was `fee3e1710f0a0b93d675ed01684cba9a33a3aaca`. The [E24 preparation](rotate_e24_prepared.json) hash is `1fb339551643c7ed2e8515a134d209023dc6f62a4329414023378f82a4bfed94`; it binds independent dose audit `c9cb18d9e7092918bcd02e61b12bb973bd17ed2988307c2e79558701926228cf`. For each architecture and seed the two modes started from the same model. The live and EMA prefixes matched the signed G anchor, including the V42 site joint. Trained B changed all projection, gate and mixer groups in both live and EMA values. Native draws, parent hashes, atoms and both graph lists matched the replay in every epoch. The CSV's per-head E/F/S values are the **training monitor**, not the long120 DEV comparison. Training admission alone does not establish accuracy, numerical safety, stability or eligibility to scale.

### Observed cost

Cells give **native train / whole trainer wall seconds**. The last column gives the within-mode native B/R ratios, not MD inference speed.

| Seed | RF | RT | BF | BT | B/R (F, T) |
|---|---:|---:|---:|---:|---:|
| 42 | 536.312 / 594.690 | 538.420 / 597.289 | 604.016 / 661.971 | 604.405 / 679.700 | 1.126, 1.123 |
| 43 | 441.048 / 544.221 | 441.356 / 505.508 | 491.936 / 551.952 | 491.361 / 551.310 | 1.115, 1.113 |
| 44 | 433.264 / 490.589 | 432.615 / 490.757 | 485.034 / 542.939 | 485.151 / 542.304 | 1.119, 1.121 |

At the common native clock, the latest saved checkpoints were **epoch / attained seconds**:

| Seed | Budget (s) | RF | RT | BF | BT |
|---|---:|---:|---:|---:|---:|
| 42 | 536.312272 | 24 / 536.312 | 23 / 515.897 | 21 / 528.435 | 21 / 528.790 |
| 43 | 441.048353 | 24 / 441.048 | 23 / 422.952 | 21 / 430.445 | 21 / 429.876 |
| 44 | 432.615219 | 23 / 415.221 | 24 / 432.615 | 21 / 424.377 | 21 / 424.569 |

The B arms are still on the 24-epoch cosine at E21. The R arm stopping at E23 missed the final checkpoint by only 2.108, 0.308 and 0.649 seconds for seeds 42–44. Those whole-epoch cutoffs do not compare completed schedules. No interpolation or shortening of either schedule was used.

### What the data contrast changes

T replaces G presentations with sibling configurations. Although total atoms match exactly, force/contact support and total weight do not. Differences below are **T − F** over one full fit, summed from [uptake by block](rotate_uptake.csv); weights are sums of the unchanged input frame weights, not a renormalization.

| Seed | Total atoms in either arm | Δ low sites | Δ high sites | Δ rare sites | Δ edges per list | Δ weight |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 304,010,124 | +263 | −81,208 | −38,858 | −627,588 | +327.131 |
| 43 | 304,003,071 | +875 | −79,388 | −40,652 | −687,988 | +279.890 |
| 44 | 304,014,026 | +1,388 | −80,513 | −40,524 | −684,998 | +289.938 |

The T arms present about 0.64–0.67% fewer rare sites. Changes in held-out error cannot be attributed to diversity alone. The architecture comparison **within** a mode keeps those presentations identical.

## H72 exposure diagnostic — 18 December 2026

[Signed report](rotate_e72.json) `d8ccabe99587733bafa4ed5e77a774c88839d50b279fb3845209499d2b90753b` · [432 epoch rows](rotate_e72.csv) · [commands and prior](rotate_e72_prepared.json) · [input order](rotate_e72_frozen.json). The original [E24 DEV decision](DATA.md) yielded no numeric winner. The predeclared default B was used, not selected as a qualified model. No R fit was added at H72.

All six uninterrupted fits started from their corresponding E24 **epoch-zero** checkpoint values. They used the same `fee3e1710f` builds, hosts, GPU identities and per-seed F/T schedules, with 72 epochs of annealing instead of 24. Across six fits: **1,769,472 updates, 452,984,832 presentations**. The guarded stations completed on leto at 15:17:54, leeloo at 15:22:09 and trillian at 15:28:44 CET. All exited successfully; the full audit signed at 15:29:35.

Every one of the 144 E1–24 rows matched the E24 counterpart on data order and work. Every E25–72 row matched the corresponding E1–24 parent, mandatory-slot and low order. After the first cycle, the frame order differed from its E1–24 counterpart in **144/144** BT epochs and **38/144** BF epochs. Even F advances the one five-row G family's cursor. Neither arm restarts the configuration cursor. The signed hashes and work counters therefore realize the [triplet result below](#why-exposure-matches-only-the-triplets), not equal per-configuration exposure for every family.

| Seed | BF train / wall (s) | BT train / wall (s) | Native budget (s) | BF attained epoch / s | BT attained epoch / s |
|---|---:|---:|---:|---:|---:|
| 42 | 1812.794 / 1877.764 | 1812.663 / 1879.416 | 1812.663344 | 71 / 1787.580 | 72 / 1812.663 |
| 43 | 1476.092 / 1542.568 | 1476.414 / 1542.619 | 1476.092261 | 72 / 1476.092 | 71 / 1455.909 |
| 44 | 1455.503 / 1525.899 | 1456.588 / 1521.703 | 1455.502641 | 72 / 1455.503 | 71 / 1436.355 |

The slower terminal fit exceeded its seed's common budget by just **0.131, 0.322 and 1.086 s**, respectively. Rounding down by one full epoch removes 4,096 updates; it is not evidence of a meaningful training-speed difference. The primary horizon contrast uses both complete cycles. Compare BT − BF at 72 and 24, then their difference. Do not mix intermediate E24 checkpoints from the longer schedule with the completed short fits.

| Seed | Atoms per fit | T sibling presentations | Δ low sites | Δ high sites | Δ rare sites | Δ edges per list |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 912,030,372 | 18,120,798 | +625 | −242,842 | −118,563 | −1,931,782 |
| 43 | 912,009,213 | 18,120,440 | +3,604 | −244,991 | −119,276 | −2,075,726 |
| 44 | 912,042,078 | 18,120,516 | +2,312 | −241,999 | −119,817 | −2,007,110 |

Here Δ is BT minus BF over 72 epochs and siblings are the admitted M5 additions. Despite exact atom counts, exposure to force and contact regimes differs. Training completion and the internal validation curves are not a DEV, physics or further-scaling decision.

## Fixed experiments

**E24** is a fresh 2×2 factorial. R is V42 and B is V44 with the additional ACE backbone. F cycles the ordinary G examples; T rotates through the eligible ordinary examples of the same parents. Compare **BT − RT** at the full update budget first. BF − RF, RT − RF, BT − BF and the architecture-by-rotation interaction are controls. Each fit uses 24 uninterrupted epochs = 98,304 optimizer updates = 25,165,824 frame presentations. Do not select a best epoch. Score the final EMA and, separately, the most recent saved epoch of each arm no later than its seed's **shortest terminal native train time across all four**.

**H72** is a separate exposure diagnostic, not authorization to scale. After the E24 decision in [DATA.md](DATA.md), fit only the designated backbone (B by default) on both F and T. Restart from the initial state, **not** from E24 weights. Use the same learning-rate endpoints and optimizer with the full 72-epoch horizon: 294,912 updates and 75,497,472 presentations per fit. Compare the completed H72 pair with the completed E24 pair of that same architecture. Epoch 24 within the longer cosine cycle is not a replacement for the shorter fit. The H72 timing sensitivity takes a new minimum across just those two arms per seed. Further scaling is separate and requires an explicit decision including physics.

| Seed | Host | E24 order | H72 order |
|---|---|---|---|
| 42 | trillian (A4000) | RF, BT, BF, RT | F, T |
| 43 | leto (4000 Ada) | BT, RF, RT, BF | T, F |
| 44 | leeloo (4000 Ada) | RT, BF, BT, RF | F, T |

Use the same GPU UUID and driver as the signed G anchor for each seed. Both architectures start at the archived G epoch zero with the same 722,731 live and EMA values, species, E0, head order, head weights and fitted normalization. V44 appends species-conditioned rank projections and a zero-initialized product mixer for a total of 778,123 parameters. Verify the projection and mixer live/EMA groups change after training. All arms use centered blocked SOAP refreshed every 32 steps, batch 256, EMA 0.98, LR 0.003 → 0.0001, E/F/S 1/20/100 and the original all-site force loss with `--force-sites 12`. No architecture-specific adjustment to sampling, loss weights, learning rate, duration or input preprocessing.

## Native TRAIN proof

[Signed proof](rotate_proof.json) `c452fdd243c3c8a7a89e182a4a86b2d296d940f1103c810d265804ec077b0071` · [draws](rotate_draw.csv) · [uptake](rotate_uptake.csv) · [visit histograms](rotate_hist.csv) · [capacity](rotate_capacity.csv). This is scheduled exposure from a native CPU replay, not evidence that any training was completed. It binds the immutable [M5 admission](scale_audit.json), native parent sampler and six private raw streams of 72 × 1,048,576 little-endian 32-bit TRAIN ordinals. Only their digests, not the identifiers or labels, are published. The three seeds give 452,984,832 slots across F/T. Native logs must independently agree with this proof on every ordinal and parent hash, atom and edge counter. Ordered UID hashes use the immutable ledger and the replayed ordinal stream.

All arms parse the same five million TRAIN frames. The native sampler uses one ordinary slot per selected parent per epoch. Of 1,474,556 ordinary G parents, one already has five G rows and cycles through all five in both arms. Exclude 318,088 static additions that have no ordinary G anchor; a protected-only parent must not create an ordinary slot. Every epoch includes 315,276 MatPES plus 65,536 low replays, 438,439 ordinary OMat and 229,325 protected OMat. No weight or quota substitution. F and T have **identical parent, low and mandatory slots and atom counts**, not generally equal edge counts. The first visit is canonical G: E1–3 have identical ordered frame hashes; divergence begins during E4. For a given mode the two architectures must match every frame, atom and edge.

Both modes present all 1,474,556 ordinary parents by E24. F presents all 2,019,161 distinct G frames. T presents 4,681,912 distinct frames, including 2,662,751 additions. New-frame presentation counts at E24 are 5,991,549, 5,992,629 and 5,992,843 for seeds 42, 43 and 44. `rotate_uptake.csv` gives first visits, cumulative unique frames and per-epoch site counts; definitions of low, rare and protected groups are those in [the static scale experiment](SCALE_E24.md).

### Why exposure matches only the triplets

`--parent-period 24` repeats the entire parent, mandatory-slot and low order, **without resetting any configuration cursor**. Each ordinary parent receives seven or eight presentations over 24 epochs and exactly three times that at 72. Replay checks each member's count, not just the collective mean. Observed visits per configuration, excluding masked additions:

| Eligible ordinary configurations per parent | Parents | F24 G | T24 all | F72 G | T72 all |
|---:|---:|---:|---:|---:|---:|
| 1 | 223,844 | 7 or 8 | 7 or 8 | 21 or 24 | 21 or 24 |
| 2 | 8,090 | 7 or 8 | 3 or 4 | 21 or 24 | 10, 11 or 12 |
| 3 | 1,073,202 | 7 or 8 | 2 or 3 | 21 or 24 | **7 or 8** |
| 4 | 169,419 | 7 or 8 | 1 or 2 | 21 or 24 | 5 or 6 |
| 5 | 1 | 1 or 2 | 1 or 2 | 4 or 5 | 4 or 5 |

Every one of the **3,219,606** T72 triplet configurations exactly matches that parent's F24 G count in each seed. F assigns zero visits to additions. The [full histogram](rotate_hist.csv) retains those zeros and breaks counts down by seed, source and epoch. This is not a global per-configuration match: singletons and doublets are overexposed and quartets underexposed relative to the F24 G row. It is also not a learning-rate or total-compute match. H72 repeats the other heads and changes the optimizer schedule as well as the number of visits.

## Release and execution

The CPU graph census estimated 136,609,541,408 host bytes plus a separate 4 GiB allowance for parent state. Require at least 176 GiB available after cgroup limits and without swap. Across all six schedules the maximum batch held 3,750 atoms and 116,628 edges per list. The static variable-device allowance is from V42, **not** a measured V44 peak. Require the separate production V44 smoke, a fresh idle guard and sufficient device memory before authorizing a fit. The release binds the native build and independent admission; it is not itself a GPU authorization.

Use a new private root per horizon under `/mnt/homes/zwingel`; all caches and temporary files remain there. The CPU proof uses the matching `tools/loup_f_gate1` headers and the immutable V42 ledger reader. Link the proof output files `rotate_input.bin`, `rotate_{draw,uptake,hist}.csv`, `capacity.csv` into each fresh study root; link `src86`, `src89` and `source.tar` from the common production build. Use the same reviewed runner and its dependencies on every host. The private root contains `runs/ARM-SEED/{plan.json,command.json,train.log,train.stderr,epoch-N.loupf,final.loupf,fit.json}`. SHA-256 verification covers the full input set at preparation, per host process and at the final audit; the process also checks each file identity, size, change and modification time before and after each arm. Report whole trainer wall time (including graph construction, validation and snapshot writes) separately from the native cumulative train seconds. Neither is an inference throughput measurement.

```sh
C=/mnt/homes/zwingel
PY=$C/loup-f2-refs/.venv/bin/python
T=tools/loup_f3r_screen
# CPU proof once; use a fresh root with the approved headers.
GATE=$C/loup-f3r-kernel/backbone44/src86/tools/loup_f_gate1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 "$PY" -B "$T/rotate_proof.py" "$C/loup-f3r-rotate-proof" "$GATE"
# After the independent audit and approved native pin, set E=24 or E=72.
R=$C/loup-f3r-rotate-e$E
h=$(hostname -s)
mkdir -p "$R/runs" "$R/tmp/$h" "$R/cache/$h"
export HOME=$R TMPDIR="$R/tmp/$h" XDG_CACHE_HOME="$R/cache/$h" CUDA_CACHE_PATH="$R/cache/$h" LOUP_CACHE_DIR="$R/cache/$h"
export TZ=Europe/Berlin OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
set -- both
if [ "$E" = 72 ]; then set -- "$DIAGNOSTIC" --prior "$E24_TRAINING_SHA"; fi
CUDA_VISIBLE_DEVICES='' "$PY" -B "$T/rotate.py" prepare "$R" "$AUDIT_SHA" "$NATIVE_PIN" "$@"
# Per host, only after explicit release and fresh hardware checks.
python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" "$PY" -B "$T/rotate.py" fit "$R" "$PREPARED_SHA"
# Once after all arms, before any scoring or physical handoff.
CUDA_VISIBLE_DEVICES='' "$PY" -B "$T/rotate.py" report "$R" "$PREPARED_SHA"
```
