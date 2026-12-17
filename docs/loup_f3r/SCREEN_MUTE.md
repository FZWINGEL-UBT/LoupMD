# Frozen R6: which joint paths affect development forces?

**Degree 0 × 0 has the largest effect among the individual input pairs tested.** Muting those four ordered, parity-resolved paths alone worsened general/rare RMSE by 95.28/176.92 and 92.34/28.49 meV/Å for seeds 42 and 43. Keeping only those paths retained much of the general advantage, but worsened rare error in both seeds (+16.09, +34.43). Keeping all joint paths with both input degrees ≤2 got closer on rare (−1.38, +9.12). This suggests testing learned products of endpoint scalar environments before pooling, then adding low-degree paths for rare sites. It does **not** identify what a refit would learn or equate these paths with P14 or V40.

[Receipt](screen_mute.json) · [matched curve](screen_curve.json). No updates. Both R6 step-512 EMA checkpoints, same restricted 2,048/288 train/development split, existing sm_89 FP32 inference. General / rare / validation-low are the exact 96-frame masks (1,331 / 250 / 1,521 sites). Intact pooled RMSE was **1088.31 / 2271.08 / 175.74**; [R6 minus R1](SCREEN.md) was −144.92 / −268.22 / +4.84. Each table reports muted minus intact component RMSE (positive is worse) and RMS of the force-component change from intact, all in meV/Å, pooling squared errors across seeds. Changes are not additive. A near-zero RMSE delta can hide changed predictions.

## Original controls

Only the named path coefficients were zeroed across three transports and 24 channels. “Both” means joint and dynamic; the static paths, shared maps and gates remain. Static alone is a separate mute. Neither is R1. The reload checks preserve every other parameter and energy offset bitwise. Intact force differences from the archived predictions were below 0.00052 meV/Å RMS per seed and head; full E/F/S and mask RMSE reproduced within 0.001 in the curve's milli-units. Native MD check mode passed frame 0 for each seed/head (FP64 comparison, finite differences and O(3)).

|Muted|Δ general|Δ rare|Δ low|Force change general / rare / low|
|---|---:|---:|---:|---:|
|All joint|92.52|142.32|-1.39|389.37 / 662.10 / 56.70|
|Dynamic|11.13|24.89|2.81|185.73 / 309.59 / 42.61|
|Both|108.77|196.44|0.80|447.93 / 828.56 / 65.66|
|Static|26.14|76.43|-2.61|279.66 / 509.35 / 46.08|
|Joint 2×2|-2.01|-0.37|-0.02|16.62 / 25.19 / 5.40|
|Joint except 2×2|93.79|142.07|-1.45|387.66 / 659.07 / 56.57|

Joint removal hurt general and rare in both seeds. The pooled effect exceeded static removal, but on rare seed 43 static removal hurt more (+80.55 vs +66.29). The low-site sign for joint removal differed across seeds.

## Exploratory decomposition after the original controls

Input pairs are unordered **degrees**, retaining both endpoint orders, parities and every allowed output unless specified. Degree 0 includes pseudoscalars. Scalar output means the even sector only. Low means both input degrees ≤2, not a limit on the output. The first four rows partition all 260 paths (4 + 16 + 56 + 184). Keeping 2×2 only is the last original control above. The two extra mutes below test 0×0 and the union of 0×2 with 2×2, not just one endpoint order.

|Joint paths retained|Δ general|Δ rare|Δ low|Force change general / rare / low|
|---|---:|---:|---:|---:|
|0×0|-4.87|25.44|-3.94|130.85 / 261.87 / 31.80|
|Low, one degree 0 only|87.93|123.81|1.64|367.64 / 598.96 / 51.10|
|Low, both nonzero|95.26|130.83|-1.39|383.25 / 640.18 / 55.47|
|At least one degree >2|94.00|130.63|-0.78|383.42 / 628.88 / 54.95|
|Both degrees >2|92.82|142.06|-1.25|389.35 / 661.58 / 56.88|
|All low|-3.92|3.97|-0.62|45.95 / 93.99 / 14.17|
|0×1|90.60|124.43|1.07|379.09 / 625.33 / 54.43|
|1×1|93.36|135.83|-1.22|386.33 / 647.17 / 56.07|
|0×2|89.90|139.86|-0.90|378.38 / 631.04 / 53.34|
|1×2|92.90|137.49|-1.50|387.56 / 657.26 / 56.21|
|Low, scalar output only|-3.06|22.99|-4.18|120.92 / 245.50 / 30.72|
|All degrees, scalar output only|-2.86|23.82|-4.05|120.14 / 245.81 / 30.70|
|All except 0×0|93.78|102.57|2.43|360.23 / 545.95 / 47.84|
|All except 0×2 and 2×2|-0.86|-3.38|-0.93|58.19 / 123.01 / 17.39|

## Replay

Use the [curve](SCREEN.md) environment, existing curve workspace `C=/mnt/homes/zwingel/loup-f3r-curve`, its sm_89 MD build, the same Python environment, and a fresh NFS-home directory `W` including temporary files and caches. From the repository root, after the idle GPU preflight:

```bash
S=tools/loup_f3r_screen
nvcc -ccbin /usr/bin/g++ -O3 -std=c++17 -arch=sm_89 --expt-relaxed-constexpr \
  -I"$C/md/include" -I"$C/md/src" "$S/curve_mute.cu" -o "$W/mute"
python3 -B "$GUARD" "$PY" -B "$S/curve_mute.py" "$C" \
  docs/loup_f3r/screen_curve.json "$W/mute" "$W/replay"
```

This runs all cases afresh. For the reported extension, `--reuse /mnt/homes/zwingel/loup-f3r-mute/output` reused the original controls after checking model and prediction hashes. The receipt includes their first-run receipt digest. Each prediction digest covers the sorted JSON filename-to-SHA256 map of both heads' CSVs, properties and stderr. Native FP32 reductions need not yield byte-identical CSVs on replay. The model hashes, not prediction hashes, must match across reruns.
