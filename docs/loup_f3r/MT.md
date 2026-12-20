# MT: MIRAP-S on the signed E24 rotation

The treatment is a **fresh architecture**, not a fine-tune or a replication of the paper's training run. Use [MIRAP, Table S2 and supplement S1](https://arxiv.org/html/2612.16718v1#as1_S1.T2): 6 Å radial and 5 Å angular supports, widths 16/8/6/4, probe ranks 2/2/1, 119 descriptor features, a 32-dimensional element embedding, two 128-wide hidden layers and eight composition-conditioned experts. Retain the elemental linear term and typewise ZBL. The local fit has 83 species and two source-specific outputs. `--load-ckpt` points to the paired G epoch zero **only** for vocabulary/order, head names and weights, and E0. None of the G neural parameters or standardizers are a MIRAP initialization.

For Eq. S12, compute unweighted descriptor means and ranges once at initialization, per seed, over the 63,427,548 atoms of the 4,681,912 distinct eligible T frames. Exclude the 318,088 masked siblings, all repeated draws and all monitors. Freeze the result. The eligible ordinal fingerprint is separate from the per-epoch draw fingerprints. Zero initial linear and nonlinear readouts make a G or CT initial-prediction equality test inappropriate.

The signed native QA manifest `c6399819488b5cbcc77cd21a4115d57438512584687b9f93563d6576ae610671` fixes the three scratch parameter digests independently of S12. Compare both initial live and EMA arrays exactly. Require movement in all 28 native groups (with the two output matrices additionally split by head) in live and EMA at the terminal fit and the 32-update QA. The two-update seed checks are for initialization: the readouts start at zero and the experts identical, so the first update trains the readouts, the second can separate experts, and the gate can first change on the third. None of the QA data or fitted descriptors transfer to E24.

## Fixed comparison

| Seed | Host | Accelerator | New | Archived controls only |
|---|---|---|---|---|
| 42 | trillian | RTX A4000 | MT | RT, BT, CT |
| 43 | leto | RTX 4000 Ada | MT | RT, BT, CT |
| 44 | leeloo controls → leto MT (amendment below) | RTX 4000 Ada | MT | RT, BT, CT |

Use the signed RT command with the new executable and `--mirap-s 1`, not any ACE, site-joint or post-pooling switch. M5 bytes, head order, initialization seed, native parent rotation with period 24, and training recipe stay fixed. Per epoch: 315,276 MatPES + 65,536 low replays, 229,325 protected OMat24 and 438,439 ordinary parent slots. Train for 24 epochs × 4,096 updates of 256 frames = 25,165,824 presentations per seed. Centered blocked SOAP, refresh 32, LR .003 → .0001, E/F/S 1/20/100, all-site loss with the fixed 12-site denominator and EMA 0.98 are inherited, not the paper's optimizer. No fresh control, restart, best-epoch choice or adaptive schedule.

Require exact native epoch, draw, parent, frame, update and atom agreement with the signed T stream. UID, low and slot hashes are from its signed ordinal replay, **not** additional independent native observations. Do not equate edges across models: `s1_edges` counts packed 6 Å directed edges, `s2_edges` is zero, `angular_edges` is the independently derived 5 Å subset, not a second list. Verify native work against the TRAIN-only geometry census. Save live and EMA states for epochs 0–24, require byte equality between final and epoch 24, and record both internal VALID heads (512 each) at every epoch. VALID is a monitor, not a selection set.

The primary horizon is terminal EMA at **equal updates**. Secondary: within each seed use the shortest of RT, BT, CT and MT terminal native training seconds. Keep each arm's last complete epoch at or below that budget; no interpolation, nearest-epoch rounding, speed extrapolation or best checkpoint. Report attained epochs because the cosine horizons are truncated unequally. Native update time excludes the one-time descriptor pass; report its cost separately and include it, graph preparation, validation and snapshot writes in executable wall time. Historical controls were not interleaved with MT; these clocks are not inference benchmarks. DEV and physical qualification are separate, with no locked labels or promotion inferred from this ledger.

The independent TRAIN census `298b3327eac04a2a8db6bfc16aff918afddbe220be3916ee01cde13564f22f03` gives an ascending eligible-ordinal FNV of `ca4339cd6a5abccb`. Use 145 GiB minimum available host memory and the existing 14,336 MiB idle GPU floor. The S12 pass has larger 256-frame maxima (6,497 atoms and 838,138 packed edges) than the optimizer draws (3,750 and 178,412); the census excludes runtime and VALID overhead. `radial_fp32` and `angular_fp32` are separate CPU non-contracted FP32 cutoff diagnostics, not GPU counters; near-boundary rounding can change them slightly.

## Reproducible admission

Under `/mnt/homes/zwingel/loup-f3r-mt-e24`, use the signed CT `tools/loup_f3r_screen` dependencies plus `mt.py`, the original rotation draw table and immutable data links, and a fresh `runs/` directory. `src86`, `src89` and `source.tar` link to the approved `loup-f3r-kernel/mirap46` package; `census.json` is the independently signed `loup-f3r-mt-census` result. Leave all control roots untouched. `history` is CPU-only; `prepare` binds the approved native Git pin, digest of `sha256sums`, geometry digest, native QA starts and exact commands. A preflight digest is **not** permission to run.

```sh
py=../loup-f2-refs/.venv/bin/python
runner=tools/loup_f3r_screen/mt.py
"$py" -B "$runner" history "$PWD"
"$py" -B "$runner" prepare "$PWD" "$pin" "$sums" "$graph"
# Original fits 42/43 only, after authorization and idle/memory admission:
python3 -B ../loupmd-s140-20261119/gpu_guard.py "$py" -B "$runner" fit "$PWD" "$prepared"
```

Keep temporary files and caches in the study root. `runs/MT-{42,43,44}` retain the command, logs, peak RSS and snapshots. Only an independently checked terminal set can be handed to downstream evaluators; they consume `results/mt_e24.json` and `results/mt_e24.csv`.

## Admission and interrupted attempt

Native `da894189d2d45de6cbf7261fff67054e0c37bb0c`; `source.tar` SHA-256 `7b7f565058765536a69ae468c71bc1394054420a246bc06fe9635cea31463f65`; `sha256sums` SHA-256 `2c53dc1fb47811c49603fc30934eef90cd8e100226c6567aadc821e1f527f925`. Runner `aa2f83dc048b099a71b9862e197cb1e2832897ca902f5497fd679acbdee2b9e5`; prepared release `988e15c98bc96bbd5653091e621321e19669f609a5607cde22973a1777ee6d00`.

MT-44 attempt 1 (leeloo, 20 December 2026, 15:37:56–15:38:26 CET) passed the initial idle check, then the active guard yielded to other GPU use (exit 75). The four-line trainer log ends at loading G-44 metadata. No normalization result, validation metric, epoch-0 file, draw or work record exists. The signed `--save-epochs` command requires a successful epoch-0 snapshot before entering the first draw loop, so **zero optimizer updates** were possible. This is a resource interruption, neither a model failure nor a scored observation. Preserve the seed, device, recipe and budgets; do not resume partial state, count startup against an attained train clock or replace a result based on scores.

Private evidence: `attempts/leeloo-153826-yield75/sha256sums` SHA-256 `03762ccf2441b946d78fd2503438429f086d7acbfccdc9222bd3ab4b089b31fd`; `MT-44/train.log` SHA-256 `b5ce1de71d6774b83506c34ebe3145f92b1ca0a20e7ca82f9d51ba3dd7079389`. The archived plan and exact argv were checked against the same prepared release.

## Pre-score hardware amendment

After the interrupted attempt and two subsequent occupied-device observations, the only approved change for seed 44 was from leeloo to the exact GPU used by MT-43 on leto. Same RTX 4000 Ada, driver 595.99.02, sm89 binaries, seed-44 scratch initialization, training inputs, argv, schedule and checks. This is a fresh start; both completed fits remain immutable. No model or score determined the change. The first leto admission at 15:49:12 CET stopped before invoking the trainer because the device was busy.

[Signed amendment](mt_relocation.json) `c8b4a166d75287ed059b6dac4bd1ec259a6374c3327714b5a49d6b926612501f` binds both UUIDs, both completed receipts, the interrupted evidence and `mt_leto.py` SHA-256 `2bb95be1ee6c0d00ea61ebdef1bbdeb6b7902faa4b0ee9be2e7e6413e416ad07`. Require three idle observations 10 seconds apart, zero compute applications, 20,010 MiB free, the same RAM floor and a separate active guard.

**All three seeds remain in the primary equal-update comparison. Only seeds 42 and 43 support same-device paired clock comparisons.** The seed-44 time budget and attained epochs are descriptive across devices. Do not combine them into a three-seed paired time result.

```sh
amend=tools/loup_f3r_screen/mt_leto.py
"$py" -B "$amend" prepare "$PWD"
# Only the separately authorized seed 44 on cleared leto:
python3 -B ../loupmd-s140-20261119/gpu_guard.py "$py" -B "$amend" fit "$PWD" "$relocation"
# CPU only after all three signed fits:
"$py" -B "$amend" report "$PWD" "$relocation"
```

## Signed terminal fits

All three runs completed 98,304 updates with unchanged paired TRAIN ordinals and atom counts. The 72 seed-epochs matched the independently counted 6 Å list and T draw/parent hashes. S12 matched `ca4339cd6a5abccb` in every run. The two initial weight arrays matched the respective QA digest; all 30 separately checked groups moved in both live and EMA. All final files were byte-identical to their epoch-24 snapshots.

| Seed | Host | Native train s | S12 s | Executable wall s | Attained RT / BT / CT / MT epochs at minimum train s |
|---|---|---:|---:|---:|---|
| 42 | trillian | 422.806190 | 15.715186 | 487.597769 | 18 / 16 / 15 / 24 |
| 43 | leto | 345.612908 | 15.892378 | 410.794886 | 18 / 16 / 16 / 24 |
| 44 | leto | 346.620792 | 16.232274 | 412.166470 | 19 / 17 / 16 / 24 (cross-device, descriptive only) |

MT set the shortest terminal native train clock for each seed. At the two paired budgets the archived controls were still mid-schedule; compare the fixed 24-epoch endpoints first. Wall times include S12, not time awaiting an idle device or the interrupted pre-training attempt. No production speed or generalization conclusion follows from these training clocks or internal monitors.

Leto remained occupied at 15:55:30 CET. On 20 December 2026 at 16:00:30, :40 and :50 CET, each sample observed 0% utilization, no compute applications and 20,010 MiB free. The active guard and post-digest check passed, and MT-44 exited successfully at 16:07:54 CET. The archived and completed MT-44 commands are byte-identical. Private `leto44.idle` SHA-256: `190ba3661ed35dd6d0e4d3ed7b23d2c42d2b8e4fa848624f50d14bfcf8e5de33`.

- [Signed command, initialization and terminal ledger](mt_e24.json): `98ad127eaf5490a487b411ec54611456c0de78321f14c9eba59ef510be0c8b23`.
- [Per-epoch work, loss, head monitors and checkpoint digests](mt_e24.csv): `5edbe02defcbba8edd4e243dcf5e2c097a9c92273ff7f48c7997704bf7bba63a`.
