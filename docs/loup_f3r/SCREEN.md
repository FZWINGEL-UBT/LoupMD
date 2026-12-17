# F3R development screen

[screen.py](../../tools/loup_f3r_screen/screen.py) runs native LoupGYM training and native LoupMD checks and predictions. It uses the [frozen manifest](BASELINES.json), not user-supplied label files or a checkpoint picked on development error. **No command here evaluates the independent test or establishes physics, scaling or production qualification.**

## CPU replay (no training)

From the LoupMD tree, use Python 3.12 with NumPy 2.2.6 and ASE 3.29.0, an absolute cache root and a fresh output directory:

```sh
screen=tools/loup_f3r_screen/screen.py
python -B "$screen" history "$CACHE" "$OUT/history"
```

This reconstructs the [published comparison](../loup_f/cross117_paired.csv) from six archived V35 fits. It checks final EMA, log and force hashes, and requires every full/common paired estimate and interval to reproduce. [CPU replay](screen_history.json): adaptive minus B0 was −1.42 general, +1.31 rare and −3.90 low meV/Å. **Neither arm is F3R.** The historical control uses seeds 42/43 on RTX A4000 and 44 on RTX 4000 Ada; the archived adaptive arm is a scoring regression, not a hardware-matched retrain.

## Native execution

Build `src/train/f3r` in the matching LoupGYM checkout with `MD` set to the absolute LoupMD root, and `tools/loup_f3r_md` in LoupMD. Use the same CUDA architecture, headers and engine for both. `TRAINER` is the absolute path to `build/f3r_train` under the trainer; `NATIVE` is LoupMD's `build/loup_f3r_md/$ARCH` containing both `check` and `loup_f3r_md`. Supply the actual source revisions, keep build products and input cache immutable, and use the same absolute cache path across machines. On workstations put all outputs, temporary files and caches in the experiment directory under the shared home. Check GPU load and free memory first. Run GPU commands under the workstation guard (exit 75 is not a pass):

```sh
native=(--trainer "$TRAINER" --native "$NATIVE" --md-rev "$MD_REV" --gym-rev "$GYM_REV")
python3 "$GPU_GUARD" python -B "$screen" pilot "$CACHE" "$OUT/tiny" "${native[@]}"
```

`pilot` is a **tiny integration check only**. It verifies both `smoke_only` SHA-256 values before copying unchanged DFT frames. The first eight frames per head train; zero-based MatPES 182/223 and OMat24 58/89 validate. These are disjoint frames with in-vocabulary elements, not a parent-independent generalization test. Each narrow R1–R6 fit uses seed 42, two epochs of 16 presentations, batch 4, microbatch 2, eight optimizer updates. Re-evaluation of the saved EMA uses the four validation frames, not the development panel. The report compares reloaded and trainer E/F/S RMSE; it emits no B0 delta or force decision.

`full` is a long experiment, not a smoke test. Run once per `SEED` (42, 43, 44) with a shared experiment root. Device class must match that seed's B0 fit. Each invocation runs **all six** reference-width arms into a fresh `seed-N` directory. Only after all three complete, run the CPU `score` command once:

```sh
python3 "$GPU_GUARD" python -B "$screen" full "$CACHE" "$OUT/experiment" --seed "$SEED" "${native[@]}"
python -B "$screen" score "$CACHE" "$OUT/experiment"
```

- [freeze.py](../../tools/loup_f3r_data/freeze.py) replays the controls and verifies training bytes and order. The trainer gets the same protected suffix and replay quotas, training and draw seed, 12 epochs × 1,048,576, batch 256 (microbatch 16), 49,152 updates. The common policy is centered SOAP with refresh 32, warm cosine 0.003 → 0.0001, E/F/S weights 1/20/100, 12 force sites and EMA 0.98. Only `final.f3r` after the last update is evaluated. Validation is logged every epoch, never used to pick a checkpoint.
- Frozen exposure means equal draws, order, presentations, atoms and updates, **not equal cost**. Compare actual 6 Å list counts between F3R arms only. Report those separately from B0's 5.2 Å first and second lists. Compare parameter counts as well; equal widths need not imply equal active capacity.
- Require the [numerical suite](../../tools/loup_f3r_md/CHECKS.md) at the correct capacity before fitting. Check each resulting checkpoint on synthetic and real geometry for **both** heads before making predictions. Keep the plan, native commands, logs, SHA-256 receipts and summary together. A failed process or a partial shard is not evidence for a comparison; use a fresh destination on rerun.

## Interpretation

`paired/force.csv` retains per-fit scores. `paired/paired.csv` comes directly from [paired_screen.py](../../tools/loup_f_gate1/paired_screen.py): pool squared errors, not predictions, and bootstrap reduced formulas jointly (2,000 replicates; intervals conditional on the fits). `summary.json` reports candidate minus B0, individual seed directions and intervals on the established **full** development masks. General OMat24 ≤ −5, rare high-force endpoints ≤ −10 and low-force MatPES ≤ +2 meV/Å are **exploratory only**. Positive low Δ is a regression even inside the margin. Require non-increasing low error (≤ 0), inspect consistency over seeds and distinguish strict improvement (< 0).

Report per-head energy/atom and tensile stress RMSE on the same 512 MatPES and 3,072 OMat24 development frames, not the training-validation summaries. Stress uses six components, converting ASE Voigt and row-major labels to xx, yy, zz, xy, xz, yz. The report flags worsening in all three fits beyond archived B0 rounding; absence of this flag is not an equivalence test. Systematic energy or stress degradation, inconsistent seeds and unresolved small-cell physics require review. Scaling additionally requires demonstrated physics improvement or an isolated actionable cause; promotion requires the separate all-start, undamped 1 fs, 10 ps physical-energy gate in the [contract](README.md).
