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

## Standalone V41 scalar joint

[Separate scalar receipt](screen_joint_scalar.json). V41 (`S`) adds 12 scalar parameters with the directional joint **off**. A new V35 control was fitted for each seed using the same build as S, not pooled with any previous build. All other data, exposure, loss, optimizer, ordering and evaluation choices were unchanged, including the independent B0 repeat. Each pair matched the old live and EMA payload at initialization. The V41 EMA moved.

**No gate success.** General OMat24 force error and OMat24 energy error increased in all three pairs. Rare and low-force signs were inconsistent; neither stress head worsened in every seed. Masked component RMSE, meV/Å, conditional paired intervals:

|Mask|Fresh B0|S|S−B0 [95% interval]|Δ 42 / 43 / 44|
|---|---:|---:|---:|---:|
|General OMat24|1046.81|1077.67|+30.86 [+8.69, +54.60]|+11.59 / +34.37 / +47.03|
|Rare contact|2325.73|2303.35|−22.38 [−80.96, +22.19]|−15.95 / −95.52 / +46.89|
|Low MatPES|183.95|179.77|−4.19 [−17.24, +6.13]|+2.54 / +4.15 / −19.52|

Removing Co₂F₁Nb₁ reduces the rare gain to −0.23; omitting the largest squared-error contributor Au₁B₁C₂Fe₁P₁ leaves −22.89. The same-binary B0 repetition at 42 shifted general/rare/low by −11.94/−31.54/−10.00. Fresh B0 minus the earlier curve B0 was −3.28/+14.21/+7.38 and −14.08/−2.73/+6.01 for seeds 42 and 43; S minus historical R6 was −54.31/+135.70/−6.04 and +31.40/−30.17/+21.19. These historical contrasts are not paired comparisons within this build.

|Seed|B0 train / wall s|S train / wall s|Latest S step ≤ B0 train seconds|
|---|---:|---:|---:|
|42|0.841091 / 2.020|0.835375 / 1.857|512|
|43|0.837928 / 1.870|0.837451 / 1.873|512|
|44|0.836877 / 1.861|0.836794 / 1.862|512|

The attained-time comparison therefore uses the same terminal scores. The smallest measured margin is only 0.083 ms; this is not evidence of faster inference or statistically distinguishable training speed.

For replay, use a separate workspace and archive pin `e51e5515e04e8196b3a4dcd3597c512d5b0f1487`, passing `--scalar` to each `build`, `fit` and `score` command above. The raw workspace is `/mnt/homes/zwingel/loup-f3r-v41/runs/{B0,S}-{42,43,44}/`. The `verify` stage recomputes the receipt from saved artifacts without running a trainer or predictor; it reproduced the original V40 result unchanged.

## V42 site interaction before P14 compression

[Pre-P14 receipt](screen_joint_pre_p14.json). **This 512-update calibration did not meet the accuracy gate.** P improved pooled general error, but rare and low errors increased. Every mask changed direction across seeds; all three conditional 95% intervals include zero. Neither energy nor stress consistently worsened on either head. This scratch-fit comparison is separate from tests of frozen features, numerical correctness and physical stability.

P activates `--site-joint 1`, with both post-compression joint switches off. Pair each seed with its own V35 B0 built from the same pin. Keep the 2,048 TRAIN and 288 development frames, draws, schedule, terminal EMA and ordering above. Live and EMA prefixes (693,492 parameters) matched at initialization; the receipt hashes the 964 additional values separately and records only the four amplitudes, which changed from their common initialization. No V40 or V41 fits enter this comparison.

|Mask (meV/Å)|Fresh B0|P|P−B0 [95% interval]|Δ 42 / 43 / 44|
|---|---:|---:|---:|---:|
|General OMat24|1049.38|1042.38|−7.01 [−23.37, +6.14]|−23.65 / +7.13 / −3.65|
|Rare contact|2306.70|2314.78|+8.08 [−33.26, +39.86]|−16.75 / +17.20 / +24.74|
|Low MatPES|188.19|194.31|+6.13 [−7.21, +17.97]|+13.50 / −2.01 / +8.09|

Rare influence: removing Co₂F₁Nb₁ changes Δ to +20.46. Removing the largest squared-error contributor, Au₁B₁C₂Fe₁P₁ (19.8% B0, 20.5% P), changes it to −2.67, still short of −10. No omission enters the primary score. The independent same-binary seed42 B0 repeat shifted general/rare/low by −15.51/−15.18/+6.30. The general improvement is smaller than that observed single-run variation; one repetition cannot estimate its distribution. Fresh B0 minus the earlier curve B0 was +16.88/−6.13/−2.78 and −21.42/−27.04/+5.20 for seeds 42/43. P minus earlier R6 was −69.40/+114.56/−5.24 and −3.17/+58.24/+14.22. The historical differences cannot isolate a build effect.

|Seed|B0 train / wall s|P train / wall s|P over B0 budget at 512|Δ general / rare / low, P384 vs B0 at 512|
|---|---:|---:|---:|---:|
|42|0.836676 / 2.014|0.867641 / 1.899|30.965 ms|+5.58 / +41.61 / −1.75|
|43|0.838116 / 1.864|0.869698 / 1.907|31.582 ms|+25.88 / +68.69 / −11.90|
|44|0.836470 / 1.864|0.867977 / 1.944|31.507 ms|+13.68 / +60.67 / −7.96|

P used 1.037–1.038× B0 training time. All three overruns were shorter than one epoch. The last completed P checkpoint within budget therefore had only 384 updates and an unfinished cosine schedule. **This is not a speed-adjusted failure.** The prespecified shorter full-cycle sensitivity required positive, consistent fixed-update accuracy and a missed budget. The accuracy condition was not met; no extra schedules or larger fits were run.

Replay with a separate workspace, archive pin `27631295837f4ecd09a4d9ff91a757e8063f4026` and `--pre-p14` for `build`, `fit` and `score`. Logs and checkpoint hashes: `/mnt/homes/zwingel/loup-f3r-v42/runs/{B0,P}-{42,43,44}/`, plus `B0-repeat-42/`. The same runner's read-only `verify` stage reproduced both original V40 and V41 receipts from their archived predictions.
