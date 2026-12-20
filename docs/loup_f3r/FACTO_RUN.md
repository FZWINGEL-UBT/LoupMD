# FACTO-S reconstruction on the original nested prefixes

## Fixed comparison

Compare the local [FACTO-S reconstruction](https://arxiv.org/abs/2611.03276v2) (F) with MIRAP-M (M) first, then V44 (B) and MIRAP-S (S). Neither the weights nor this implementation are official, and this variant omits ACKS2. Architecture, readout, repulsive core and compute differ: a comparison at equal updates cannot establish matched-cost superiority. Keep this study separate from mixed-stream transfer and physics qualification.

Use the [same two nested OMat24 TRAIN prefixes](MEDIUM_RUN.md), 2,048 and 16,384 structures, fixed disjoint 2,048-frame monitor, seeds 42–44 and objectives C and P. Train only 12 new F cells, no 256 tier or added ablations. The historical [B/S](ceiling.json) and [M](medium.json) receipts, original V42 anchors, frame bytes and epoch permutations remain fixed. Share the original vocabulary and E0, not historical learned weights. F has no MIRAP calibration. Check F's initial scales and shifts, and require identical F initial files between objectives within each size and seed. Pair C/P on the same physical device, using the historical GPU model, driver and compute capability, and record exact UUID matches against S and M.

Use 4,096 updates of 128 structures under the same centered blocked SOAP schedule. Require the exact training order, graph counts and site exposures. Compare the fit prefix and monitor after 32 presentations per frame and at terminal EMA (256 presentations for 2,048, 32 for 16,384). Do not duplicate coincident snapshots. Record native training time, trainer process wall time and peak resident host memory in KiB. These are resource records, not synchronized throughput benchmarks or GPU memory estimates. No choice of checkpoint, objective or model from the monitor.

## Reproduction

[CPU replay](facto.controls.json) reconstructed all 84 historical B/S/M manifests. It also checked the six original draw streams. Relative to M, only the training architecture switch and binary package change in the argument lists. Use revision `9b2bb8488e` for historical byte-exact M replay.

Under the [same private environment](MEDIUM_RUN.md#reproduction), put [medium.py](../../tools/loup_f3r_screen/medium.py) and [ceiling.py](../../tools/loup_f3r_screen/ceiling.py) in a separate `loup-f3r-facto-run-v1` sibling. Use `medium.py --facto controls`, then `--facto prepare REPLAY PIN SUMS QA` with the approved V48 package. The replay digest alone is not launch authorization. Only after independent numerical and resource clearance, explicit device handoff and three strict idle observations ten seconds apart, run `--facto run PREPARED SIZE SEED HOST GPU` through a fresh owner guard per pair. Verify with `--facto report PREPARED` on CPU after all six groups pass. Never replace a failed group or bypass a guard denial.
