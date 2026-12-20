# Does MIRAP-M transfer to the mixed T24 stream?

## Preregistration

This is a new three-fit diagnostic, not an extension of the [12-cell nested study](MEDIUM_RUN.md). That smaller experiment showed a held-out advantage for [MIRAP-M](https://arxiv.org/abs/2612.16718) over S, but even the S-versus-B ordering changed between the nested holdout and full T. Neither its learned weights nor its scoring data enter this study. Compare **M−S primary, M−B secondary**, C only. No adoption, scaling, P fit, time-match substitution, horizon extension, seed selection or hyperparameter search.

* Three V47 scratch starts: `MED-42` on trillian (A4000), `MED-43` on leto, `MED-44` on leeloo (both RTX 4000 Ada). Require signed GPU UUID, full free device memory, zero compute applications and utilization, ≥145 GiB host available, three fresh checks 10 s apart and the strict guard at every launch. Exit 75 yields immediately. No unapproved restarts, replacements or stitching.
* Replay the [MT24](MT.md) C command, changing only the binary path and `--mirap-s 1` to `--mirap-m 1`. Use all 83 species and the original G V42 epoch-zero anchor for each seed; require identical species, heads and E0, not identical hidden weights across widths. The 1,530,094 M parameters must match the [V47 QA seeds](MIRAP_M_CHECKS.md) at initialization, live=EMA with zero readouts. Compute the 393+393 S12 statistics once on the same eligible support as S (4,681,912 rows, 63,427,548 atoms), not on the full five million rows. Keep statistics fixed; require both live and EMA movement in all 30 groups and active linear readouts on both heads.
* Keep all 24 epochs of 1,048,576 presentations: 315,276 MatPES base + 65,536 replay + 229,325 protected OMat + 438,439 rotating ordinary slots. Compare every native draw and parent hash, presentation, atom and geometry counter to the signed T schedule and [6/5 Å census](mirap_capacity.json) used by S. B uses different cutoffs. Batch 256, 98,304 steps, .003→.0001 cosine, squared C loss 1/20/100, 12 sites, original stress and frame reduction, clip 1, blocked centered SOAP refresh 32 and multiplier 1.5, EMA .98. Retain all checkpoints and native internal VALID; **score only epoch 24 EMA after all three fits are signed**. No peeking at partial scores. No locked labels.
* The controls are signed historical V46 S and V44 B, not new same-build refits. Historical S44 used leto. Report cumulative training and process wall seconds as costs, not performance benchmarks. The [S29 bridge](S29_BRIDGE.md) covered the earlier control binaries, not a V47 first-update equivalence proof. Distinct architecture, releases, starts, compute and prior DEV use preclude a width-only or fresh-test claim.

### Joint terminal analyses

1. [Mixed DEV](DATA.md#mirap-m-on-mixed-t24-preregistered-c-only-transfer-diagnostic): general force component RMSE and MAE; preserve both contrasts on all four long120 masks, full heads, per-seed effects, and energy/stress. Pool scalar residuals before reducing, not predictions. Keep the paired 2,000 reduced-formula bootstrap draws and conditional 95% intervals.
2. [2,046 fixed pairs](MEDIUM_GAP.md): TRAIN, DEV and DEV−TRAIN; same 10,000 paired-group resamples and intervals. Require shared-site parity with DEV before interpretation.
3. Physics: V47 terminal only against archived S and B, unchanged thresholds and starting states. Six nominal plus six 0.8 Å contact tests, FP64 force and six-strain finite differences, net and O(3) checks. Quarantine numerical failures; never run unsafe motion. For all six safe starts, signed MatPES STO-40 and Si12O4 frame 0, FP32 graph skin 0.5 Å, 300 K initial seed 42, 1 fs Verlet, 10 ps, per-step logs. Use the same-run 200 fs prefix and require peak absolute PE+KE change ≤0.02 meV/atom on every start. Preserve early failures and report paired peaks. No retries.

## Training result

All three starts reached the unique 98,304-update terminal on the assigned GPU; no retries, interruptions or early releases. All three guard processes exited 0. The [training receipt](medium_e24.json) (`58cfd7db8c53d0231af57fe65594dc88131723eb257fe150f1184640a02bc32f`) binds each final checkpoint to the [72 epoch records](medium_e24.csv) (`d3bd331523abe6bebce6c16e0ec39e482fbfef2c4c40d9f9e646f1d50319b743`).

| Seed | Host | M train / wall (s) | Archived S train / wall (s) | M / S train | Atoms | Radial edges |
|---|---|---:|---:|---:|---:|---:|
| 42 | trillian | 2342.485936 / 2415.102221 | 422.806190 / 487.597769 | 5.54× | 304,010,124 | 12,192,760,642 |
| 43 | leto | 1357.095868 / 1429.269240 | 345.612908 / 410.794886 | 3.93× | 304,003,071 | 12,192,152,078 |
| 44 | leeloo | 1330.922189 / 1400.493434 | 346.620792 / 412.166470 | 3.84× | 304,014,026 | 12,192,868,454 |

Wall includes parsing, S12, internal validation and writes, not queueing, guard checks or external inference. Native train time per update was 23.83, 13.81 and 13.54 ms. The ratios describe these fits only, especially seed 44 where S ran on leto rather than leeloo.

All 72 ordered draws, parent streams and work records matched archived S, as did initial energy zeros, species order and S12 eligibility (`ca4339cd6a5abccb`). Angular counts in the table of epoch records are the signed census values; the native work log directly measures total S1, S2 and tail edges. M's own frozen normalization and seeded weights are not S's. Every parameter group moved in live and EMA, with zero reported guarded or excess SOAP blocks. Checkpoints 1–24 were rehashed against the table, and every final matched epoch 24 byte for byte. Internal VALID is retained for audit only.

## Admission and reproduction

The [launcher](../../tools/loup_f3r_screen/medium_t24.py) runs in private `/mnt/homes/zwingel/loup-f3r-medium-e24`. Link signed MT24 `docs`, `capacity.csv`, `rotate_{input.bin,draw.csv,hist.csv,uptake.csv}` and `census.json`, and V47 `source.tar`, `src86`, `src89` from `loup-f3r-kernel/mirap47`. Preserve the archived MT72 readers and byte extractor `s29_bridge.py` under `tools/loup_f3r_screen` next to the launcher. Use private `tmp`, `cache`, `smoke`, `pending`, `runs`; all temporary paths and caches stay below this root. Native release `3d548451a94f33ac45ee67874d8cc16ebf0770e9`; `build.json` SHA-256 `1039c5b08a7bf9867173f2828173fa3c6519dc2f135c21143c5da1a9b0831a6a`.

CPU admission verifies both historical streams and all M5 bytes. Maximum T256 batch: 3,750 atoms, 178,412 radial and 102,360 angular edges. Host allowance 112,804,481,424 bytes. At allocated capacities the M-specific increment over S is 543,193,280 bytes; including the existing variable bound and 512 MiB optimizer allowance gives 1,288,663,436 bytes, not a measurement of total VRAM.

The [calibration](medium_e24_smoke.json) used only the [first 10,240 signed T42 presentations](medium_e24_sample.json) as a multiset (3,670 MatPES, 6,570 OMat), grouped by head and shuffled afresh by the trainer. Independent single-epoch schedule and subset S12, not an exact prefix fit or a scored arm. On trillian: 40 updates, 125,137 atoms, 5,018,020 edges, 0.936196 train / 2.443404 wall s, 15,265 MiB minimum sampled free over 109 observations (not a high-water guarantee). All 30 live and EMA groups moved; no SOAP guards or excess blocks. Guard exit 0. No calibration weights are reused.

```sh
D=tools/loup_f3r_screen/medium_t24.py
P=dfdda3e5f081e88365bcb1c3f3b2bb2146a256a06d806689b5d91e02dec0e097
S=8d122f7d201cd2dbfe57015c8536e1bfd967e490bb6a3ff0ebdc211826d539ae
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" sample
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" prepare 75688fe43f214b7770f5da9a1b891b27b9134a0b4f0316b2f2a65575e7e10cd3
# After independent admission on trillian, save smoke.idle, smoke.log and smoke.exit.
python3 "$GUARD" "$PY" -B "$D" smoke "$P"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" gate "$P"
# Separate approval and fresh admission on each host, retaining HOST.idle, HOST.log and HOST.exit.
python3 "$GUARD" "$PY" -B "$D" fit "$P" "$S" "$SEED"
# Once all three guards exited successfully:
CUDA_VISIBLE_DEVICES='' "$PY" -B "$D" report "$P" "$S"
```

[CPU seal](medium_e24_prepared.json) and smoke hashes above apply to this release only. Use separate fresh strict guards for downstream terminal work: trillian DEV, leto residuals, leeloo physics after direct handoffs.
