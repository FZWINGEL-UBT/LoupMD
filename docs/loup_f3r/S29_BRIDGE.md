# S29 release bridge on the original two-head T batches

**Question:** can the old V44 and MIRAP-S default runs be used as historical controls for a conditional P experiment? This checks one update on the unchanged objective, not accuracy or the result of a P fit. It is not a trajectory-equivalence claim. The native API probes are rebuilt against the same source archives; they are not the original `loup_f_train` executables and do not test CLI parsing or multi-epoch scheduling.

## Controls and thresholds

Use the first 256 **ordered** TRAIN ordinals from each signed `T-42.bin` and `T-43.bin` under [the original proof](ROTATE_AUDIT.md). One batch per compute capability. Materialize the exact MatPES and OMat24 extXYZ bytes without sorting or changing labels or weights. Restore order by the original global ordinals, not by concatenating the two files. No low replay deduplication, growth, shuffle, refitting, development or locked labels. Each archived, architecture-specific epoch-zero checkpoint must retain its live and EMA arrays, species order, both heads, E0 and (for S) frozen S12 statistics byte for byte. The two architectures have different neural parameters; shared metadata must agree.

| T seed | MatPES / OMat24 | Sites | Nonunit weights | Ordinal FNV64 | Hardware class |
|---|---:|---:|---:|---|---|
| 42 | 78 / 178 | 3,057 | 2 | `3a06e59223a8ea4e` | sm86 |
| 43 | 81 / 175 | 3,078 | 1 | `225da5873e8b1ec5` | sm89 |

[V44 BT](rotate_e24.json) `fee3e1710f0a0b93d675ed01684cba9a33a3aaca` and [MIRAP-S MT](mt_e24.json) `da894189d2d45de6cbf7261fff67054e0c37bb0c` each face the same `1c10e9fae67cb036cbacb5829ed4df9b593eeb38` source. The [CPU admission](s29_bridge.prepared.json) binds all three release manifests, archived `epoch-0.loupf` paths and SHA-256, native reader and probe sources, draw-stream and interleaved byte hashes. The original CLI smoke comparison for V46 → recipe uses a different, 64-frame fixture (`loup-f3r-kernel/recipe/qa/receipt.json`, SHA-256 `14daad563c390ecc8f378ba0a54bbd186f6a0a7347da4514cd538795cb432afb`). See also [independent loss, gradient and finite-difference checks](S29_CHECKS.md).

Run four independent *first* steps per build per architecture, reloading the same anchor and fresh optimizer each time. Use [the native model and blocked optimizer](../../tools/loup_f3r_screen/s29_bridge.cu) at the first 5%-warmup cosine rate of a 98,304-step schedule, not the terminal rate of a one-step run. Compare new minus old repeat zero. For each quantity, same-side noise is the maximum RMS difference of repeats 1–3 from that side's repeat zero. Let `n` be the larger side's noise. The gates are absolute loss delta ≤ `1e-5 × max(1, |old|)`, gradient RMS delta ≤ `max(3n, 2e-5 × old gradient RMS)`, and live and EMA update RMS deltas each ≤ `3n` for their own noise. RMS divides the squared sum by **parameter count** before the square root. Relative error uses the **update** RMS, not the unperturbed weights. Keep signed mean differences, maxima and failures; no tolerance fitting or reruns.

## Result

**PASS, four comparisons out of four** ([signed ledger](s29_bridge.json), SHA-256 `cf25fab9f1f3761fe7f17fd188b4ee43b7dc4f6b4cd73180f7efbd625e9a7bb1`). trillian (42) and leeloo (43) passed all three idle observations and the independent guards. These devices exercise both compute capabilities, not identical historical devices for every batch. Each of the eight loaded checkpoints reserialized identically.

| Seed / architecture | Relative loss delta | Relative gradient RMS | Relative live-step RMS | Relative EMA-step RMS | EMA RMS delta / old noise / new noise |
|---|---:|---:|---:|---:|---|
| 42 B | 4.78e−9 | 2.68e−7 | 0.2549 | 0.2552 | 9.00e−8 / 9.03e−8 / 9.10e−8 |
| 43 B | 4.25e−9 | 2.42e−7 | 0.2732 | 0.2740 | 9.62e−8 / 9.71e−8 / 9.53e−8 |
| 42 S | 1.71e−15 | 8.55e−8 | 1.78e−6 | 1.78e−6 | 3.26e−13 / 6.23e−13 / 4.41e−13 |
| 43 S | 3.54e−16 | 8.94e−8 | 9.20e−8 | 9.41e−8 | 1.71e−14 / 4.34e−14 / 5.73e−14 |

The large B differences are real: the first EMA step differs by **25–27% of the reference update** even though the gradient change is tiny. Same-build repeats show comparable scatter. This does not isolate a binary regression, nor does it bound later nonlinear divergence. Comparisons with historical fits retain a release and optimization-noise caveat. This check is not an A/A training control.

## Recipe CLI map

These are native training switches, **not** arguments to the bridge. Use [Wu et al., Supplement S1H, Eq. S29 and Table S1](https://arxiv.org/abs/2612.16718) for P. Default C: `--wE 1 --wF 20 --wS 100 --force-sites 12 --soap-refresh 32 --soap-center --soap-audit --lr .003 --lr-final .0001 --ema 0.98`. The multiplier is 1.5, clipping 1; squared, per-frame and stress defaults are omitted. Each line below replaces only the named settings relative to C; never append conflicting switches.

| ID | Replacement or additional switches |
|---|---|
| W | `--wE 20 --wF 20 --wS 5` |
| R | `--loss-shape absolute` |
| N | `--force-sites 0 --force-reduction atoms --stress-unit virial-atom` |
| O | `--soap-refresh 8` |
| A | `--soap-lr-mult 1` |
| P | `--wE 20 --wF 20 --wS 5 --loss-shape absolute --force-sites 0 --force-reduction atoms --stress-unit virial-atom` |
| X | P plus `--soap-refresh 8` |

P uses absolute per-atom E, vector-norm force error and absolute six-component virial per atom. Labelled denominators are unweighted; the frozen frame weight appears once in the numerator. The trainer uses batch size times the mean, so the scalar objective values from C and P are not commensurate. Only P, with the original optimizer, is a candidate for the separate conditional T24 confirmation. No optimizer sweep is implied. Require [nested eligibility](CEILING_SCORE.md), numerical gates and explicit authorization first. A confirmation would use `--load-ckpt` with each corresponding original zero, no growth switch, the original 24-epoch mixed T order, and check all six reloaded starts and 144 exposure rows against the frozen controls.

## Reproduction

Use a new private sibling of `loup-f3r-rotate-proof` on the signed filesystem. Copy [admission](../../tools/loup_f3r_screen/s29_bridge.py), the `.cu` probe and [guarded worker/report](../../tools/loup_f3r_screen/s29_probe.py) there. Root for this measurement: `/mnt/homes/zwingel/loup-f3r-t24-bridge`. Set HOME, TMPDIR, caches and `LOUP_CACHE_DIR` beneath that root, OpenMP and BLAS threads to one. The CPU admission requires Python 3.12 and hashes the entire XYZ and index files and both ordinal streams. Explicitly expose **no** GPU to the admissions and builds. Use g++ 11.4 and nvcc 13.2.86 with `NVCC_CCBIN=/usr/bin/g++`.

```sh
py=../loup-f2-refs/.venv/bin/python
CUDA_VISIBLE_DEVICES='' "$py" -B s29_bridge.py "$PWD"
for key in BT MT recipe; do
  CUDA_VISIBLE_DEVICES='' nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 --expt-relaxed-constexpr \
    -I"$key/tools/loup_f_gate1" s29_bridge.cu -o "$key/probe"
done
# Only after approval, direct release, three clean 10 s-spaced observations and fresh guard.
# Once per seed; pin the actual three probe digests before launch.
python3 -B ../loupmd-s140-20261119/gpu_guard.py "$py" -B s29_probe.py run "$seed" "$old_b" "$old_s" "$new"
CUDA_VISIBLE_DEVICES='' "$py" -B s29_probe.py report "$seal42" "$seal43"
```
