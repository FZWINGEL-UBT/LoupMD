# V49 Cavity: training QA and fixed-budget 16k screen

**Preregistered protocol.** For the completed 24-fit revision-one comparison, see [Cavity results and reproducibility](F4_RESULTS.md). The [original pre-release V49 artifacts](f4_invalid_95acd5efa01a.json) remain **invalid** and do not enter those results.

The short fits test the native machinery. They supply no score, initialization, hyperparameter or arm selection for the [paired screen](F4_SCORE.md). Neither a successful calibration nor a small fitting improvement qualifies a model for deployment. NVE and the other physical promotion gates remain separate.

## What stays fixed

The only scored data come from the [OMat24 TRAIN release](CEILING_DATA.md) ([Barroso-Luque et al.](https://arxiv.org/abs/2410.12771)). All 16,384 unit-weight frames (226,690 sites) enter each pass. The disjoint 2,048-frame internal holdout is not an external validation set. Require distinct UID, frame SHA, parent and reduced formula, no common stem and an exact nested prefix. No external, locked or test labels. All seeds use their original TRAIN-only V42 epoch-zero vocabulary, head and E0, **not** the V42 learned model, scale or SOAP state. V49 initializes its own tensors from the paired seed. The 6 Å directed S1 list counts must match the signed V48 FACTO-S reconstruction ([paper](https://arxiv.org/abs/2611.03276v2)); S2 and pair-tail lists stay empty. Both use analytic core 4. F4F is an ablation, not FACTO.

| Immutable input | SHA-256 |
|---|---|
| OMat24 ceiling manifest | `88a4bb1b03d12efa28d1326b0972849a87eb377adc9890ad3b1d6fcc405f9b84` |
| TRAIN anchors and original fits | `28bf079bf885ae65c3406c08559cec3a13e81136e31ba04b6d9648cac718b760` |
| Draw ledger | `79446748f68fc0da68e95bfe65872e0a5a09640ee98d28b613d336e111a63fc0` |
| FACTO reference fits | `45e8188bdba454a027edb2ebd055f2f90133c321a5779c547cb9dac57565a22d` |
| Corrected FACTO runtime; never the excluded try | `1b2d92d4b0cc527be085dd06b29a534f209a59bfaa47fe1ce6f02e0f30d45a7c` |
| Mixed TRAIN fixture source only | `75688fe43f214b7770f5da9a1b891b27b9134a0b4f0316b2f2a65575e7e10cd3` |

Use [the original C command builder](../../tools/loup_f3r_screen/ceiling.py) with `--f4 A` through `--f4 H` replacing `--facto-s 1`. Squared E/F/stress, frame reduction, weights 1/20/100, 12 force sites, centered native blocked SOAP, clip 1, LR multiplier 1.5, refresh 32. Batch 128, warm cosine .003 → .0001, EMA .98. No validation-based stopping or selection. At 32 passes and 4,096 updates there are 524,288 presentations per fit. Evaluate at 0 (internal holdout), 1 and every fourth pass; save 0 and 32. Only terminal EMA is scored, requiring epoch-32 and final checkpoint bytes identical. See the [contrast definitions and thresholds](F4_SCORE.md); F4G versus FACTO C is primary. Report all results, including unfavorable ones. There is no comparison at equal time.

| Seed | Required historical device | Fixed arm order |
|---|---|---|
| 42 | trillian, sm86 | ABCDEFGH |
| 43 | leto, sm89 | HGFEDCBA |
| 44 | leeloo, sm89 | EFGHABCD |

Match the exact GPU UUID and driver from the corrected FACTO C run for each seed. Dissimilar architectures need not have identical trainable widths or initialization tensors. Native training seconds exclude the separate evaluation intervals. Process wall time includes loading, validation and snapshot writes but excludes subsequent prediction exports; peak RSS is host memory, not device memory. Historical timing is descriptive, not interleaved.

## Separate mechanical gates

`LOUPFV49` has a 2,648-byte configuration with a 1-based variant at offset 2,640 and an independent revision tag at 2,644. Require `0x46340100 + variant`. Both the CPU reader and the native checkpoint loader must reject the archived `0x46340000 + variant` mixed-head G checkpoint **before any training update**. Never rewrite a tag to migrate weights: the original potential itself was wrong. The archived model is used only for this rejection probe.

1. First release **G42 only**: seed 42, same signed 16k TRAIN input and epoch-zero anchor, first 5,120 indices of the actual first permutation, 40 × 128 updates on a one-epoch cosine with a SOAP refresh. No monitor, separate predictions or scores. Confirm native budget, draw fingerprint, atoms, S1 only, finite loss and work, exact metadata, fresh live/EMA equality and movement of each nonempty layout block in both arrays. Archive `smoke/F4G-C-16384-42/{epoch-0,epoch-1,final}.loupf`. Stop for independent checks and clearance.
2. Separate authorization: same smoke A–F,H (never repeat G), plus two real-source access checks. `mixed/matpes.xyz` and `mixed/omat24.xyz` are the first 256 complete extXYZ rows per source of the [signed mixed TRAIN sample](medium_e24_sample.json), in the original byte order. No row duplication across heads and no validation inputs. Native standalone creation uses `--f4 G --train-head matpes=... --train-head omat24=... --epochs 1 --batch 128 --epoch-samples 512` with **no** anchor; per-head E0 comes from that input alone. Continue with `--load-ckpt .../smoke/F4G-mixed-42/final.loupf --epochs 1 --epoch-samples 128`, both TRAIN heads and **no** `--f4`. Require both arrays at load to match the fresh run's terminal bytes before one new update. This checks checkpoint continuation, not optimizer-history persistence. Exact native arguments for every fit are in `commands.json`.
3. The second release also requires `loup_f_train --selftest`, rejection before any update of a truncated checkpoint, changed variant or redundant tag, and an incompatible explicit `--f4` switch on V49. Use separate corrupted copies only. `mixed/odd.xyz` is the first odd-site-count single TRAIN frame for independent sanitizer checks. For legacy QC, replay the first **32** original FIT frames as one exact producer pack with the V48 F-C-16384-42 final checkpoint. On trillian compare with its signed first prediction batch. If a separate authorized host is necessary, authenticate **both** binary releases before and inside the guard and compare old versus new predictions in that same slot. Require identical layout and labels, RMS ≤1e−6 and maximum ≤1e−4 eV/Å, not cross-device bitwise equality. No accuracy score is computed.
4. Independent trained numerical evidence on all paths, graph/eager including head isolation, sanitizer and technical checks must pass. Preserve all failures. The 24-cell study needs another explicit release. Scientific NVE results are reported separately, never used to adjust the panels or numerical tolerances.

## Private reproduction

Stage LF bytes under `$R/tools/loup_f3r_screen/`: [launcher](../../tools/loup_f3r_screen/f4_screen.py), [inputs](../../tools/loup_f3r_screen/f4_inputs.py), [audit](../../tools/loup_f3r_screen/f4_audit.py), [runtime](../../tools/loup_f3r_screen/f4_loader.py), unchanged `facto_loader.py` and `ceiling.py`. The kernel release is separate. `TREE` is the full Git tree of **actual scoped inputs including the uncommitted overlay**, never the checkout HEAD. `SUMS` is the independently supplied SHA-256 of `sha256sums` for `$C/loup-f4-kernel/v49-${TREE:0:12}`. Check its `provenance.json`, source tar, architecture-specific inputs and binaries. Never fill pins by accepting candidate bytes implicitly.

```bash
set -eu
C=/mnt/homes/zwingel
R=$C/loup-f4-screen-v1
PY=$C/loup-f2-refs/.venv/bin/python
tc=$C/benchmark-loup-20261112/prefix/toolchain
export HOME=$R TMPDIR=$R XDG_CACHE_HOME=$R/cache PYTHONDONTWRITEBYTECODE=1
export PATH="$tc/bin:$PATH" LD_LIBRARY_PATH=$tc/lib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$R"
t=$R/tools/loup_f3r_screen/f4_screen.py
CUDA_VISIBLE_DEVICES='' "$PY" -B "$t" prepare "$TREE" "$SUMS"
```

`prepare` does not run native code. Record the emitted `prepared.json` hash as `PREPARED`. Each `launch` command below requires its own prior approval and a freshly released host. Run separately, **not** as an unattended sequence. The driver invokes the pinned loader checks before admission and inside the owner guard; no external guard around the driver itself. It requires three clean observations ten seconds apart, zero GPU utilization and compute applications, under 512 MiB used, ≥14 GiB free device and ≥16 GiB available host memory. No overrides. Stop on any denial or interruption including exit 75; retain evidence, do not overwrite, stitch or retry.

```bash
# Stage 1 only after clearance. Use the actual authorized host name.
"$PY" -B "$t" launch "$PREPARED" first "$HOST"
# After separate authorization: FIRST is the independently confirmed runtime/first/exit.json SHA.
"$PY" -B "$t" launch "$PREPARED" rest "$HOST" "$FIRST"
```

For **other** authorized native groups such as derivative and sanitizer checks, define `pkg=$C/loup-f4-kernel/v49-${TREE:0:12}` and `SM=86` or `89`. Use `gate=("$PY" -B "$R/tools/loup_f3r_screen/f4_loader.py" "$SUMS" "$SM" "$pkg")`. Require `"${gate[@]}"` before the three fresh observations and `python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" "${gate[@]}" -- "${cmd[@]}"` inside the slot. The loader replaces itself with the native command. Check any other executable outside the train/forces/MD trio separately against the released manifest.

The independently approved `gates.json` binds `prepared`, `first` and `rest` to their exact SHA-256 receipts, `decision` to `PASS` and `evidence` to a map with at least `numerics`, `graph_eager`, `sanitizer`, `technical`. Each entry records its own `decision`, absolute private `path` and `sha256`. Use the owner's SHA as `GATES`. Verify the historical controls and get the `approval.json` hash before any scored fit.

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -B "$t" seal "$PREPARED" "$GATES"
# Only after full release, one group per corresponding seed host:
"$PY" -B "$t" launch "$PREPARED" "$SEED" "$HOST" "$APPROVAL"
# CPU only after all 24 exits, then independent replay of the report SHA:
CUDA_VISIBLE_DEVICES='' "$PY" -B "$t" report "$PREPARED" "$APPROVAL"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$t" verify "$TRAINING_SHA"
```

`runs/F4A-C-16384-42/` illustrates the naming convention. Keep raw TRAIN data and predictions private. `results/runtime.json` binds every guarded group. `results/f4.json` binds the roster, commands and input digests through the fit hashes, native terminal work and E/F/stress measurements, process cost and corrected controls. The [paired scorer](F4_SCORE.md) independently checks the prediction rows against the panels and native terminal metrics before any interpretation. Missing release, invalid evidence or any partial roster means **HOLD**, not a score.

## Invalid diagnostic archive and required replacement

**INVALID — diagnostic only.** All nine trained comparisons on tree `95acd5efa01a` failed independent FP64 checks starting at the local features. Production evaluated two interior cardinal-quintic pieces in the wrong direction on each half. At a knot the six weights were `[1,1,26,66,26,0]/120` instead of `[1,26,66,26,1,0]/120` from Cox–de Boor. The global control weights were discontinuous. Graph/eager agreement was not a correctness check for this shared defect.

The [invalidation record](f4_invalid_95acd5efa01a.json) supersedes the [unchanged historical mechanical receipt](f4_mechanical.invalid-95acd5efa01a.json) (`9a1f2aba2d07…`), including its mechanical `PASS` field. The latter records only that the programs ran, parameter blocks moved, and the legacy fixture and rejection probes passed. No derived checkpoint, prediction or receipt may qualify a replacement. Preserve this private evidence under `loup-f4-screen-invalid-95acd5efa01a/`; keep the original two zero-update pre-guard holds separate.

## Revision 1: unscored mechanical results

The [revision-one receipt](f4_mechanical.rev1-26377216ed93.json) (`90af3519025f…`) covers fresh fits on `26377216ed93`, not a retag of earlier weights. On coraline each arm used the same first 5,120 TRAIN frames (70,554 atom presentations, 2,390,110 directed edges). Every active block moved in live and EMA arrays. Fresh mixed-head creation and continuation passed. The native loader rejected the actual retired mixed model plus four malformed or incompatible loads before any update. Native selftests passed 84/84. Paired V48 replay on the same host gave zero RMS and maximum discrepancy over 1,299 components. This is **not** numerical or scientific clearance.

With the receipt's `prepared`, `first` and `rest` digests, run `CUDA_VISIBLE_DEVICES='' "$PY" -B tools/loup_f3r_screen/f4_mechanical.py verify "$PREPARED" "$FIRST" "$REST"` from the private canonical root. The [CPU reader](../../tools/loup_f3r_screen/f4_mechanical.py) reconstructs the mechanical checks from both guard groups and ten checkpoint pairs against `results/mechanical.json`. Use `publish` instead of `verify` only to create a new receipt.
