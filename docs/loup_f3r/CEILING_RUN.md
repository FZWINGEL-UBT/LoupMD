# Single-source fitting and recipe comparison

**[Verified release: 72 of 72 fits](ceiling.json).** The nine seed × size groups contain 48 fits at 16,384 structures and 12 each at 2,048 and 256. Each fit used 4,096 updates and 524,288 structure presentations. Within a group, all comparisons shared the same GPU, training order and anchor; each architecture started from identical weights across recipes. The two architectures differ in graph work, so equal exposure is not equal compute.

| Structures | Seed 42 | Seed 43 | Seed 44 |
|---:|---|---|---|
| 16,384 | coraline | leto | leeloo |
| 2,048 | trillian | murphy | leeloo |
| 256 | trillian | murphy | murphy |

The [seed 42 continuation](ceiling.continuation.json) covered only nine unstarted fits on the original device. The seven completed receipts were preserved. The release binds all 72 fit manifests to their [prepared inputs](ceiling.prepared.json).

This experiment asks whether MIRAP-S (S) or the V44 baseline (B) fits the same DFT examples more closely at a fixed update budget, and whether the answer changes with the objective. It is not a claim about a limiting error, an independent generalization test, or a reproduction of the [MIRAP optimizer](https://arxiv.org/abs/2612.16718). Only the frozen [OMat24](https://arxiv.org/abs/2410.12771) TRAIN source is eligible. No long120 labels or prior learned weights enter this study.

## Locked before training

Use the [nested TRAIN release](CEILING_DATA.md) with 16,384 → 2,048 → 256 single-head fits and the same disjoint 2,048-frame internal monitor. All tiers contain the core 256 in the same order. No validation frame supplies a statistic. One V42 initialization per tier and seed fixes that tier's vocabulary, head and E0 from its own fit only. B grows from that start with its fitted scale and standardizers. S uses only vocabulary, head and E0 and initializes fresh parameters; its S12 statistics see each fit frame once. Never use G, a larger fit, a previously fitted network or a monitor-selected checkpoint for initialization.

Both architectures use seeds 42, 43 and 44, matching each epoch's exact training permutation. Each full pass visits every example once, at batch 128. No resampling, masked heads or protected replay. Use 4,096 optimizer updates per run, i.e. 524,288 presentations: 32, 256 or 2,048 passes respectively. Use the same centered blocked SOAP + cautious Adam schedule (5% warmup and cosine .003 → .0001), clipping and EMA 0.98. Compare **terminal EMA** at equal updates, and compare the saved EMA at **32 visits per example** (4,096 / 512 / 64 updates). These answer different questions: the smallest equal-visit comparison is still warming up, and the largest is fully annealed. Use pass-one native metrics for context, not selection. No best-checkpoint reporting or test-based adaptation.

| Recipe | Change from C |
|---|---|
| C | E/F/S 1/20/100, squared objective, 12-site force denominator, stress, SOAP refresh 32 and default multiplier |
| W | Weights only, 20/20/5 |
| R | Absolute energy, vector-force and tensor shape only, retaining the reference normalization |
| N | Atom force reduction and virial per atom only |
| O | Refresh SOAP every 8 steps only |
| A | SOAP learning-rate multiplier 1 instead of the default only |
| P | W + R + N: MIRAP-inspired S29 objective with baseline optimizer |
| X | P plus the refresh change O |

Use all eight recipes on 16,384 (48 fits), and C and P on 2,048 and 256 (24 more). Reuse the largest C and P fits; the baseline is trained with the same executable as the treatments. Comparisons with C isolate one change for W/R/N/O/A; P is composite, X−P isolates the refresh change under P. This is not a full factorial. Evaluation remains in physical units, independent of the objective or denominator used for training.

## Checks and reporting

Require immutable tier and binary receipts, matching seed, initialization, input order and complete native epoch hashes, exact cumulative presentation and atom counts, finite metrics, actual optimizer and architecture markers, and trained terminal live and EMA states. Only retain epoch zero, visit 32 and terminal states. Evaluate signed native OMat24 force components for every fit frame and every monitor frame at both horizons, once when identical. Report pooled component RMSE and MAE over all sites and seeds, and separately on the core 256; the monitor is not part of the fit. Use native energy per atom and stress RMSE on each complete split; core-only E/S are not implied. Report paired uncertainty conditional on these seeds, not just point estimates. Training loss itself is not comparable across recipes. Neither a low fit error nor a small gap certifies a new production model.

## Reproduction

The [runner](../../tools/loup_f3r_screen/ceiling.py) expects a new private `/mnt/homes/zwingel/loup-f3r-ceiling-run-v1` workspace with home, temporary files and caches there. Use the `loup-f2-refs` Python, one BLAS/OpenMP thread and `LC_ALL=C`. Only `run` accesses an accelerator. All hashes below are SHA-256 except the native revision.

1. CPU `prepare DATA PIN SUMS QA` binds the TRAIN manifest, Git revision, native package checksum list, native QA receipt and independently replayed training permutations.
2. Only after explicit authorization, launch `run PREPARED SIZE SEED HOST GPU` through the owner GPU guard. `GPU` is the complete approved model, UUID, driver and compute capability. A group uses one device and one reservation; fresh idle, PID and memory checks must pass. No automatic retries. Each fit records native commands, logs, checkpoints and predictions in `runs/ARCH-RECIPE-SIZE-SEED`. Only 16,384-frame B/C and B/P also record the per-frame energy residual alongside existing force inference.
3. CPU `report PREPARED` verifies all 72 full fit receipts against the frozen design before issuing `results/ceiling.json`. Raw data, models and predictions stay on the private workstation filesystem.

### Between-cell reservation boundary

[Original admission](ceiling.prepared.json) · [Frozen completed prefix and pending cells](ceiling.continuation.json) · [Restricted continuation](../../tools/loup_f3r_screen/ceiling_continue.py)

The 16,384-frame seed 42 group yielded after seven complete fits when another compute process appeared. No eighth cell had started. Keep those seven untouched: the continuation verifies every recorded file, the original shared anchor and the initial B and S checkpoints. It admits only the nine unused names, on the same physical device after a new exclusive release. It does not resume a model, rerun a completed cell or alter the training order. Verify with CPU `prepare`, then only with authorization use guarded `run --release SHA` with the continuation receipt digest. Wall time across this reservation boundary is not a paired measure.
