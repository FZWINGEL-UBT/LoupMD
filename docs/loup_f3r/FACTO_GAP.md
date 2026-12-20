# FACTO-S reconstruction: matched fit and transfer on mixed T24

**Runtime.** Use the [same QA library environment](FACTO_RUN.md#runtime-admission-amendment-before-scoring)
for all three terminal calls. The FT prediction runner verifies the pinned
`facto_loader.py` before and inside the single owner guard. Keep the
combined console output in a fresh `guard.log` with pipeline failures
propagated; the score binds its digest and requires matching loader evidence.
For earlier comparisons that pin the previous reader, use revision `03475886da`.

## Fixed diagnostic

Compare the [FACTO-S reconstruction](https://arxiv.org/abs/2611.03276v2) with MIRAP-M first (F−M), then V44 and MIRAP-S (F−B, F−S). Use the same signed [2,046 development–TRAIN pairs](MEDIUM_GAP.md), 27,721 sites per side, and all three seeds. No new labels, rematching, new strata, control inference, P objective, intermediate predictions or extended training. This is separate from the [nested diagnostic](FACTO_RUN.md), not a claim about official weights, ACKS2, locked tests or equal cost.

Use only the C objective and terminal EMA at 98,304 updates (25,165,824 presentations per fit). Match the original ordered mixed T stream, every native epoch hash, anchor, vocabulary, E0 and graph counters to S. Each matched TRAIN configuration must receive the original seven or eight presentations, totals 14,582 / 14,604 / 14,606 by seed. The fixed matched sample covers unchanged parents, not direct learning from rotating siblings. Check complete signed FT release, V48 model headers, driver, head, core and independently signed long120 predictions before interpretation. Require the same sites, reference components and ordering, with maximum discrepancy below 10⁻⁴ and RMS below 10⁻⁶ eV/Å on every shared DEV panel.

Pool squared scalar residuals over sites and fits before the square root. Report all three contrasts on DEV and TRAIN component force RMSE and on DEV−TRAIN, in meV/Å. Negative on a side favors F. A smaller gap alone does not establish better transfer. Preserve all sites, seeds, arms and sides within the same 2,046 matched groups in the [original 10,000 paired bootstrap resamples](ROTATE_GAP.md). Give percentile intervals (2.5% and 97.5%) and per-seed estimates. This uncertainty conditions on three fits, historical software releases and previously inspected DEV masks.

## Reproduction

The CPU replay reconstructs the [B/S](mt_gap.json) and [full mixed M](medium_gap.json) estimates, intervals and per-seed changes. It does not substitute the nested monitor for mixed-stream DEV. Use `9b2bb8488e` for the historical M scripts. Use [medium_gap.py](../../tools/loup_f3r_data/medium_gap.py) under the [same private conditions](MEDIUM_GAP.md#reproduction) in the separate `loup-f3r-facto-gap-v1` sibling. Run `--facto controls` on CPU. Only after separate authorization and signed three-fit handoff use `--facto --build BUILD predict --training TRAINING` on an idle, guarded sm89. For CPU parity and analysis use `--facto --build BUILD score --training TRAINING --predictions PREDICTIONS --development DEVELOPMENT`. Arguments are SHA-256 values of `build.json`, `results/facto_e24.json`, `predictions24/predictions.json` and `facto_development_e24.json`.
