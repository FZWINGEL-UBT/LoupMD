# Paired projected-joint development screen

[Native recipe and measurements](screen_joint.json) · [runner](../../tools/loup_f3r_screen/joint.py) · [fixed split and prior fits](SCREEN.md#paired-512-update-curves--reduced-development-only)

**The directional V40 arm did not meet the accuracy gate.** It stayed within 1.3× the fresh control's training time, but the pooled general and rare errors increased. Energy RMSE rose for both heads in all three pairs. This reused 288-frame development slice does not establish a physics pass or justify scaling.

## Matched comparison

Both arms were freshly built from the same Git archive `13a2f5dbd61542e650b87d086d3b5614290f43fa` and run with the same executable on an idle, guarded `leto` RTX 4000 Ada. B0 is V35 P14; H adds `--bond-joint 1` before pooling. The first 693,492 live and EMA entries matched byte for byte within each pair at initialization. The eight extra H parameters were present and their EMA changed. No warm start. Arm order was B0/H for 42, H/B0 for 43, B0/H for 44, then a separate B0 repetition at 42. Every full fit used centered native SOAP (refresh 32), warm cosine .003 → .0001, E/F/S 1/20/100, 12 force sites and EMA .98. Same 2,048 TRAIN structures × four complete passes, batch 16: 512 updates, 8,192 presentations, 120,496 atoms, 3,619,736 directed edges per list. Each draw matched the independent native draw record. Checkpoint 4 matched final bytes, never best. No prior fit or repetition enters the three-pair estimate.

Masked component RMSE in meV/Å. Intervals use 2,000 paired reduced-formula bootstrap samples conditional on the three fits (96 formulas per mask, not a seed uncertainty estimate). The reduced gate requires pooled H−B0 ≤ −5/−10/0 and consistent seeds, plus energy, stress and separate physics review.

|Mask|B0|H|Δ [95% interval]|Δ 42 / 43 / 44|
|---|---:|---:|---:|---:|
|General OMat24|1044.23|1047.96|+3.73 [−8.06, +14.06]|−8.87 / −3.78 / +24.27|
|Rare contact|2303.25|2320.91|+17.66 [−21.93, +57.98]|+22.79 / +33.41 / −4.47|
|Low MatPES|182.00|181.27|−0.73 [−7.59, +7.89]|+11.09 / −0.13 / −10.77|

The largest rare Δ shift comes from dropping C₄H₁Hf₅ (+6.18 left). Au₁B₁C₂Fe₁P₁ has the largest rare squared-error share (B0 20.81%, H 19.82%); excluding it leaves +28.64. Neither changes the conclusion. These are sensitivities, not replacements. The receipt gives all-site E/F/S for each head and masked RMSE/MAE at every epoch; E/S use native log precision. OMat24 stress decreased in every pair; MatPES stress directions differed.

|Seed|B0 train / wall s|H train / wall s|Latest H step ≤ B0 train seconds|Δ general / rare / low at that step vs final B0|
|---|---:|---:|---:|---:|
|42|0.835355 / 2.012|0.836239 / 1.917|384|+15.64 / +60.41 / −4.52|
|43|0.838106 / 1.889|0.838947 / 1.876|384|+13.54 / +67.15 / −7.89|
|44|0.837159 / 1.870|0.837536 / 1.867|384|+95.62 / +24.02 / −30.22|

**Time resolution is coarse.** H at 512 exceeded each corresponding B0 budget by only 0.38–0.88 ms, so the latest saved point within budget drops a full epoch and compares different schedule phases. No interpolation or model selection. Wall includes initialization, validation and writes; post-fit prediction is separate. These short fits are not an inference benchmark or a precise throughput comparison.

### Build and run sensitivity

The same-binary seed42 B0 repetition yielded different terminal bytes and changed general/rare/low by +0.29/+13.68/+7.25. Fresh B0 minus the earlier archived-binary B0 was −0.52/−23.74/−6.87 for 42 and −12.24/−39.65/+2.38 for 43. Do not attribute these differences solely to compilation: repeated fits themselves vary. Against historical R6, H was −72.01/+136.49/−11.73 and −4.91/+61.84/+13.28 respectively. Neither historical comparison substitutes for matched controls. If the wide rare interval warrants another diagnostic, prespecify independent paired B0/H repeats and B0/B0 scatter at unchanged exposure before considering a larger fit.

### Replay

In a new workspace, stage `tools/loup_f3r_screen/`, `tools/loup_f3r_data/`, Gate 1's Python modules and `docs/loup_f3r/BASELINES.json` from this screen revision. Produce `source.tar` using Git Bash `git archive --format=tar 13a2f5dbd61542e650b87d086d3b5614290f43fa tools/loup_f_gate0 tools/loup_f_gate1`. The clean native extraction checks the embedded Git pin; the receipt records the archive, build, binaries, commands and input digests. CUDA 13.2, `NVCC_CCBIN=/usr/bin/g++`, sm_89. Set all temporary/cache paths inside the workspace. Use the same read-only curve workspace with the original adjacent archive cache. On eligible idle `leto` only:

```bash
pin=13a2f5dbd61542e650b87d086d3b5614290f43fa
runner=tools/loup_f3r_screen/joint.py
"$PY" -B "$runner" build . ../loup-f3r-curve "$pin" || exit $?
python3 -B "$GUARD" "$PY" -B "$runner" fit . ../loup-f3r-curve "$pin" || exit $?
"$PY" -B "$runner" score . ../loup-f3r-curve "$pin"
```

Raw logs, exact per-fit `command.json`, `fit.json`, predictions, initial/epoch snapshots and terminal `final.loupf` files: `/mnt/homes/zwingel/loup-f3r-hybrid/runs/{B0,H}-{42,43,44}/`. The auxiliary run is `B0-repeat-42/`.
