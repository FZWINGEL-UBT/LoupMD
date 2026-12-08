# Water compression experiments

The readout experiment removes 16 of the 32 second-layer units of s31n19w. The radial experiment learns four functions of distance shared by all four directed H/O species pairs and all three first-layer angular orders. The two experiments start from different checkpoints. [Results and controls](../../frontier.md)

## Readout selection

Run `prune_prep.py` from the checkout to prepare 36 predetermined training frames and an instrumented native CUDA trainer. Set `LOUPT_PRUNE_WORK` to choose another working directory and `LOUPT_PRUNE_PARENT` to choose the recovered s31n19w checkpoint. Compile the generated `prune/prune.cu` with the repository's `src/train/loupt` include path, `-DLOUPT_NO_TC` and cuBLAS. On the study GPU the target was `-arch=sm_120`.

Run the trainer under the local GPU queue with `LOUPT_PRUNE_NORMAL` pointing to the working directory's `prune/head.normal`. Supply the recovered parent with `--load`, the generated `prune/screen.xyz` with `--train`, and the ordinary water validation set with `--valid`. The selection uses `--epochs 0 --polish-mode readout --w-stress 30 --mol-loss 18 --w-ei 1 --bs 4 --scale-exclude-regime close --regime-weight close=0.03`.

`prune_fit.py` reads that normal matrix. It deletes the same unit index for both species, compensates the surviving linear coefficients at each deletion and writes magnitude-only, parent-imitation and teacher-residual checkpoints. The selected unit indices and incremental costs are in [selection.json](selection.json).

## Shared radial basis

1. Run `rank4.py` and then `native.py`. The first program fits a four-dimensional subspace on 45 training geometries and evaluates the reconstruction on a different 45 training geometries. The second writes the native factorized student, an equal-width conventional control and the corresponding compact inference weights. It checks consistency against an ordinary eight-basis expansion. Inputs and outputs are configurable with `LOUPT_RADIAL_PARENT`, `LOUPT_RADIAL_TRAIN`, and `LOUPT_RADIAL_WORK`. [Geometry comparison](rank4.json) · [Serialization checks](native_checks.json)
2. Run `tie_prepare.py` and compile its generated `tied.cu` as a native CUDA trainer. It averages the four copies of the radial-matrix gradient before each optimizer step. With identical initial matrices and Adam states, the four pairs retain exactly the same learned basis.
3. Use both initial checkpoints with the same 540 water training frames, disjoint 30-frame validation set and `--w-stress 30 --w-ei 1 --mol-loss 18 --weight-decay 1e-4 --bs 4 --lr-final 2e-5 --lr-peak 0.0015 --soap-every 8 --scale-exclude-regime close --regime-weight close=0.03 --epochs 160 --round16 --seed 1 --q16 0`.
4. Run `export_tied.py FITTED_CHECKPOINT OUTPUT_DIRECTORY`. The export verifies the four saved matrices are equal. `dense.loupt` folds them into the ordinary eight-basis coefficients and runs in the standard native evaluator. `table4.loupt` and `basis.txt` together represent the four-function inference model.
