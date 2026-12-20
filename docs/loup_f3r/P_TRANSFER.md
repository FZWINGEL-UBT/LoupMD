# S29 P transfer to the original mixed T24 study

**Six fits only.** Compare terminal-EMA P−C for V44 (BT) and MIRAP-S (MT) separately and `(MT−BT)P − (MT−BT)C`. Pair by seed 42, 43 and 44, not by predictions averaged into an ensemble. Use the same previously inspected development masks and paired formula intervals, not a locked test. Report all three seeds, component RMSE and MAE, energy and stress, the fixed 2,046-frame residual diagnostics and trained physical gates separately. No best checkpoints, replacement recipes, new control training, longer schedule or automatic promotion.

## Why run this comparison?

The [nested trigger](CEILING_SCORE.md) passed for P on both safety ratios and both force and energy improvement criteria. That small OMat24-only result does not imply transfer to the original two-head study. The CPU admission pins its 72-fit report `28bf079bf885ae65c3406c08559cec3a13e81136e31ba04b6d9648cac718b760`, signed score `ebc94599940151e4210d18cc77258f1653fe469d41ea778eaea2fb75e1b4d9bc`, [independent numerical qualification](S29_CHECKS.md) and [historical first-step bridge](S29_BRIDGE.md). The last comparison passed against within-build scatter; in V44 that scatter was about one quarter of the first EMA step. This is a historical comparison across native releases, **not** a contemporaneous default refit or bitwise reproduction of a trajectory.

## Fixed treatment

- Use the signed [BT24](rotate_e24.json) and [MT24](mt_e24.json) epoch zeros, not already-trained snapshots. `--load-ckpt` restores the respective full model, including live, EMA, E0, 83-species order and applicable normalization. No architecture-growth switch, recalibration, optimizer history or network transfer between architectures. Require each new epoch-zero file to equal its own original byte for byte.
- Native training and force inference `1c10e9fae67cb036cbacb5829ed4df9b593eeb38`, blocked centered SOAP refresh 32, LR multiplier 1.5, clip 1, same warm cosine .003 → .0001 and EMA .98. P changes only the objective: `--wE 20 --wF 20 --wS 5 --loss-shape absolute --force-sites 0 --force-reduction atoms --stress-unit virial-atom`. See [Wu et al., S29](https://arxiv.org/abs/2612.16718) and the [native reductions](S29_CHECKS.md). The scalar losses have different units across C and P; compare physical errors instead.
- Unchanged M5 bytes, 24 epochs, batch 256, 98,304 updates, 25,165,824 presentations per fit. Preserve all TRAIN weights, low replay, protected suffix, rotation, mixed-head order and all-site 512+512 internal VALID monitors. Native ordinal and parent fingerprints, updates, atoms and graph counts must match each architecture's signed C run every epoch. UID, low and slot fingerprints come from the corresponding signed replay. Graph counts need not agree across architectures. All 25 snapshots must exist; final must equal epoch 24. Require finite values and trained live and EMA blocks throughout the terminal checks.
- Seed 42 trillian BT then MT, 43 leto MT then BT, 44 leeloo BT then MT. Both new arms per seed use one GPU. Historical MT44 was on leto; its timing is not paired with the transfer. Record train and wall time only as realized costs. Compare equal updates, never equal time or differently truncated schedules. Physics uses the unmodified model-specific historical MD binaries.

## MT44 interruption and prospective amendment

At 17:29:28 CET on 20 December, the mandatory GPU guard returned **75** on leeloo when another compute process appeared. The BT44 terminal was already complete. The unscored MT44 attempt ended with epoch 8 written (32,768 updates, 8,388,608 presentations, 101,334,335 atoms, 4,064,252,666 S1 edges, 112.156022 native train seconds). Epoch 9's draw was logged, but not its work counter; the exact number of additional updates is unknown. There was no terminal model. Nothing from this attempt enters scoring, equal-update work or paired timing.

The interrupted directory `pending/MT-44` and original guard files are unchanged. Copies under `attempts/leeloo-172928/` match the [amendment](p_e24_amendment.json). The only new authorization was **one independent start** under `/mnt/homes/zwingel/loup-f3r-p-e24-new44` on the same GPU UUID, with the original command, original epoch-zero digest and the full uninterrupted 24-epoch schedule. No optimizer state, timing or checkpoint was stitched. None of the other five cells may be run by the [amendment wrapper](../../tools/loup_f3r_screen/p_new44.py).

Set `PYTHONPATH` to the original study's `tools/loup_f3r_screen` and work in the new sibling with its own `pending/`, `runs/` and private caches. `p_new44.py prepare` pinned the old guard evidence and completed BT44, yielding `31183e03afcdeaffca2402f93b8c7dfb5d2a624db8d1c59e7e996d83ced2ec59`. Four spaced observations from 17:32:01 to 17:32:32 CET found the original device at 0% utilization, zero compute applications and 20,010 MiB free. Only then did a new `gpu_guard.py` invoke `p_new44.py run AMENDMENT_SHA`. After a successful independent guard exit, CPU `p_new44.py publish AMENDMENT_SHA` verifies the original evidence again and publishes only the new terminal by linking `runs/MT-44` to the new sibling's `runs/MT-44`. The original `p_transfer.py report` checks all six final identities without any exemption.

## Training receipt

All six scheduled cells have one admitted terminal. The [signed report](p_e24.json) (`87d446aae4c044809bce87302e9dc0edd77be6268557f2e5572e221bdf475fdd`) and [144 epoch records](p_e24.csv) (`bab6d719c5cb2c5f18006d20ea6b4928d0f0a3480dcffd28ebc3dfd7cbd7446f`) cover **98,304 updates and 25,165,824 presentations per fit**. All six epoch-zero files matched their respective historical controls byte for byte. The draw hashes and per-architecture exposure counters matched at every epoch. BT and MT see the same atoms, not the same interaction graph.

| Seed | Host | Atoms presented per arm | BT train / wall (s) | MT train / wall (s) |
|---|---|---:|---:|---:|
| 42 | trillian | 304,010,124 | 599.634984 / 658.304866 | 422.891014 / 472.194960 |
| 43 | leto | 304,003,071 | 490.029455 / 549.317710 | 344.394313 / 393.541250 |
| 44 | leeloo | 304,014,026 | 482.328019 / 539.995887 | 338.412332 / 388.006624 |

Train is the cumulative native work counter. Wall spans the complete admitted trainer invocation including initialization, internal validation and checkpoint writes, not queueing, guard checks or external evaluation. These are costs, not kernel benchmarks. MT44 here is exclusively the new independent run (guard exit 0 at 17:39:02 CET). Its [disposition](p_e24_disposition.json) pins the guard, idle observations, fit and terminal `d5880d6b3a88e887055a5bb0d77657dc9c52c81de533d598741f3b6185f86e57`. The interrupted work above is additional cost.

Internal VALID and loss traces document the fit only. The comparison with archived controls requires independent DEV scoring, the paired residual analysis and physical checks; a complete training receipt is not a qualification.

## Reproduction

Use a new private sibling of `loup-f3r-mt-e72`; this study uses `/mnt/homes/zwingel/loup-f3r-p-e24`. Reuse the archived MT72 Python dependencies with [p_transfer.py](../../tools/loup_f3r_screen/p_transfer.py) and [s29_bridge.py](../../tools/loup_f3r_screen/s29_bridge.py). Link `source.tar`, `src86` and `src89` to the immutable `loup-f3r-kernel/recipe` package and `census.json` to the signed MT24 census. Create private `pending`, `runs`, temporary and cache directories, export HOME, TMPDIR and caches beneath the study root, and use one BLAS/OpenMP thread. Full input hashing precedes and follows the runs; compare resolved NFS identities before and after each fit.

```sh
py=../loup-f2-refs/.venv/bin/python
runner=tools/loup_f3r_screen/p_transfer.py
CUDA_VISIBLE_DEVICES='' "$py" -B "$runner" prepare "$PWD"
# Once on each assigned workstation after explicit release and three
# full-memory 0% utilization, zero-application observations 10 s apart:
python3 -B ../loupmd-s140-20261119/gpu_guard.py "$py" -B "$runner" fit "$PWD" "$prepared"
# All six complete, guard exits zero:
CUDA_VISIBLE_DEVICES='' "$py" -B "$runner" report "$PWD" "$prepared"
```

A trainer runs in `pending/ARM-SEED` and publishes to `runs/ARM-SEED` only after admission. An interruption leaves evidence; no blind retries. DEV and residual/physics work wait for the full training signature and independent guard clearances.
