# FACTO-S reconstruction on the original nested prefixes

## Verified release

The [fit report](facto.json) admits **12 of 12** planned cells. The
[runtime receipt](facto.runtime.json) binds them to six paired dispatches
and to the exclusion below. The same physical GPU was used as in the
M comparison for all 12 cells and as in S for 8 of 12. The two S pair
differences (16,384 seed 42 and 2,048 seed 43) preserve device class
and driver.

Each fit made 4,096 updates of 128 structures from its original anchor.
The release covers 1,728 epoch-order checks and 36 prediction CSVs.
Across the admitted fits, native training totaled 3,106.60 s and
summed trainer wall time was 3,359.65 s; peak host RSS was 982,508 KiB.
These are resource counts, not concurrent elapsed time or a speed comparison.

## Runtime admission amendment (before scoring)

The [admission](facto.prepared.json) pins the native programs. The
[amendment](facto.amendment.json) also pins their dynamic libraries. Two
launches stopped in the loader (status 127, no training). On the third host
the first 16,384-frame seed-43 P process mapped the system CUDA 13.0
libraries, not the QA versions. Exclude that entire attempted pair without
scoring; its C launch was blocked. Keep all original evidence outside the
admissible run directories. Use fresh directories, the *same* original
anchors, commands and order, and a fresh clearance for the corrected pair.

For **every** admitted pair, use the QA toolchain's `bin` first on `PATH`
and its `lib` alone on `LD_LIBRARY_PATH`. Run
[`facto_loader.py`](../../tools/loup_f3r_screen/facto_loader.py) with the
device class (`86` or `89`) and signed `src86` or `src89` path before the
idle check and again under the owner guard with `--` and the unmodified
runner command. Preserve that environment through execution. Bind both
loader checks and the guard log to both fit receipts. A binary hash alone
cannot establish identical cuBLAS arithmetic.

## Fixed comparison

Compare the local [FACTO-S reconstruction](https://arxiv.org/abs/2611.03276v2) (F) with MIRAP-M (M) first, then V44 (B) and MIRAP-S (S). Neither the weights nor this implementation are official, and this variant omits ACKS2. Architecture, readout, repulsive core and compute differ: a comparison at equal updates cannot establish matched-cost superiority. Keep this study separate from mixed-stream transfer and physics qualification.

Use the [same two nested OMat24 TRAIN prefixes](MEDIUM_RUN.md), 2,048 and 16,384 structures, fixed disjoint 2,048-frame monitor, seeds 42–44 and objectives C and P. Train only 12 new F cells, no 256 tier or added ablations. The historical [B/S](ceiling.json) and [M](medium.json) receipts, original V42 anchors, frame bytes and epoch permutations remain fixed. Share the original vocabulary and E0, not historical learned weights. F has no MIRAP calibration. Check F's initial scales and shifts, and require identical F initial files between objectives within each size and seed. Pair C/P on the same physical device, using the historical GPU model, driver and compute capability, and record exact UUID matches against S and M.

Use 4,096 updates of 128 structures under the same centered blocked SOAP schedule. Require the exact training order, graph counts and site exposures. Compare the fit prefix and monitor after 32 presentations per frame and at terminal EMA (256 presentations for 2,048, 32 for 16,384). Do not duplicate coincident snapshots. Record native training time, trainer process wall time and peak resident host memory in KiB. These are resource records, not synchronized throughput benchmarks or GPU memory estimates. No choice of checkpoint, objective or model from the monitor.

## Reproduction

[CPU replay](facto.controls.json) reconstructed all 84 historical B/S/M manifests. It also checked the six original draw streams. Relative to M, only the training architecture switch and binary package change in the argument lists. Use revision `9b2bb8488e` for historical byte-exact M replay.

Under the [same private environment](MEDIUM_RUN.md#reproduction), put [medium.py](../../tools/loup_f3r_screen/medium.py) and [ceiling.py](../../tools/loup_f3r_screen/ceiling.py) in a separate `loup-f3r-facto-run-v1` sibling. Use `medium.py --facto controls`, then `--facto prepare REPLAY PIN SUMS QA` with the approved V48 package. The replay digest alone is not launch authorization. Only after independent numerical and resource clearance, explicit device handoff and three strict idle observations ten seconds apart, run `--facto run PREPARED SIZE SEED HOST GPU` through a fresh owner guard per pair. Verify with `--facto report PREPARED` on CPU after all six groups pass. Never replace a failed group or bypass a guard denial.
