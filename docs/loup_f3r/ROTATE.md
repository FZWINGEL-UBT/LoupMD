# Parent-balanced V42/V44 training

[Sampling rule](PARENT_DRAW.md) · [Study decisions](DATA.md) · [Native replay](../../tools/loup_f3r_screen/rotate_draw.cpp) · [Training and signed reports](../../tools/loup_f3r_screen/rotate.py)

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
