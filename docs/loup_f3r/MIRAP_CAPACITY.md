# MT: TRAIN geometry and capacity before fitting

[CPU receipt](mirap_capacity.json) `298b3327eac04a2a8db6bfc16aff918afddbe220be3916ee01cde13564f22f03` · [T exposure proof](ROTATE_AUDIT.md) · [MT protocol](MT.md)

**The normalization pass, not a training update, sets the TRAIN memory envelope.** Its largest 256-frame chunk packs 838,138 directed edges versus 178,412 at the largest training update. MT needs a single 6 Å list. The angular support is a strict 5 Å subset, not a second list. No compact replacement or duplicated corpus is needed for this estimate.

## Which examples count?

The sealed 5,000,000 M5 frames (67,536,061 atoms) hold 2,407,762,186 directed 6 Å edges, 1,361,819,720 inside 5 Å. Maximum degree is 226 and maximum frame length 21,020 edges. Image enumeration includes periodic self-images but not the zero self-edge. `s1_edges` counts the packed host list, `s2_edges` is zero, `angular_edges` counts FP64 squared distances below 25 Å². The `edges` and `max_batch_edges` fields are **only the prior 5.2 Å control**. A separate FP32 cast and uncontracted comparison gives 2,407,761,972 radial and 1,361,819,632 angular edges. Neither diagnostic is a measured CUDA activation count; contraction may move near-boundary values.

For [MIRAP Eq. S12](https://arxiv.org/html/2612.16718v1#as1_S1.T2), keep all MatPES and protected TRAIN rows, all ordinary anchors and only additions sharing an ordinary anchor parent. This excludes 318,088 siblings. Require the descriptor pass to use **4,681,912 rows, 63,427,548 atoms**, unweighted, ascending ordinal, once each, with no replays or monitors. The eligible set contains 2,278,786,892 packed and 1,288,015,064 angular edges. SHA-256 of ascending zero-based little-endian uint32 ordinals: `c89aeb346c56a65a1c20ae24d0d0b193b373d2d149a40ac575bd5674cdbc5301`; FNV-1a, one whole ordinal per fold: `ca4339cd6a5abccb`. These pins establish population and order, not the numerical values of the 119 feature means and ranges.

| T seed, epochs 1–24 | Sites | Packed 6 Å | Inside 5 Å | Prior 5.2 Å per list |
|---|---:|---:|---:|---:|
| 42 | 304,010,124 | 12,192,760,642 | 6,951,134,580 | 7,859,288,362 |
| 43 | 304,003,071 | 12,192,152,078 | 6,950,803,906 | 7,858,925,554 |
| 44 | 304,014,026 | 12,192,868,454 | 6,951,075,346 | 7,859,217,718 |

All 75,497,472 ordered TRAIN presentations matched the signed T schedule. The replay verifies ordinal, UID, parent, mandatory/ordinary slot and low-replay hashes at every epoch, together with cumulative sites, unique rows, original edge counts and batch peaks. Every seed covers exactly the eligible set. Native weights match the ledgers and cumulative frame and site-weighted masses match the prior proof. Keep unit head weights and one frame-weight application: before batch reduction the squared-force contribution is `weight × 20 × sum(dF²) / 36` over **all** components, not a 12-site subsample. The receipt binds the previous command and population, not execution of a new loss kernel. Require the new runner to check initialization, settings, fingerprints and work counters separately.

## Resource guard

| 256-frame pass | Peak atoms | Peak packed edges | Peak angular edges |
|---|---:|---:|---:|
| T updates | 3,750 | 178,412 | 102,360 |
| Ascending S12 | 6,497 | 838,138 | 489,174 |

Each column is a separate maximum. Count 5,541,350 allocated frame slots × 824 bytes, 6,214,161,072 bytes of frame heap including a ZBL force buffer, and 97,729,280,656 bytes of CSR capacity. This is 108,509,514,128 bytes resident plus the historical 4 GiB parent allowance. Require **at least 145 GiB** available physical memory after cgroup limits (`ceil(1.15 × host GiB) + 24`), never swap. Keep any stricter launcher guard. This is not a measured fit RSS.

The planned FP32 model + batch array envelope uses 6,676 B/atom, 288,100 B/frame, 24 B/packed edge, two dummy slots, and separate geometric capacities of 9,809 atoms, 392 frames and 1,257,463 edges. That gives 208,599,244 variable bytes plus a 64 MiB optimizer allowance. **Not total VRAM**: no CUDA context, allocator overhead, independent scratch or validation peak is inferred. No VALID graphs or labels were opened. Keep separate smoke, idle and actual device-memory gates.

## MT72: extended exposure, same normalization

[72-epoch CPU receipt](mirap_capacity_72.json) `0b52b9abc204d01051682af1bd6347f9b95b9b4bd3da970d9626f82aec8b0013` · [BT72 control](rotate_e72.json) · [MT24 control](mt_e24.json)

All **226,492,416** ordered TRAIN presentations were replayed, not extrapolated. The 216 seed-epochs match the archived BT72 work and order commitments, including both 5.2 Å control counts. Every E1–24 census row is identical to the earlier receipt and matches the archived MT24 work. In **144/144** subsequent seed-epochs the parent, fixed-slot and low-replay hashes match 24 epochs earlier, while both the actual TRAIN ordinal and UID hashes differ. Tiling the first 24 epochs would be wrong.

| T seed, epochs 1–72 | Sites | Packed 6 Å | Inside 5 Å | Prior 5.2 Å per list |
|---|---:|---:|---:|---:|
| 42 | 912,030,372 | 36,578,181,720 | 20,853,364,760 | 23,577,816,288 |
| 43 | 912,009,213 | 36,576,374,028 | 20,852,386,080 | 23,576,764,714 |
| 44 | 912,042,078 | 36,578,582,064 | 20,853,254,722 | 23,577,700,934 |

All 1,296 seed × epoch × block rows match the [signed uptake ledger](rotate_uptake.csv) exactly for frame count, sites, weight and site-weighted mass. Compare those sums in their original block reduction order. The running `sum_nw` in the census instead follows presentation order to preserve the E24 prefix. For example, at E72 seed 42 the two reductions give 909,138,394.5249599 and 909,138,394.5249724 respectively; this difference is floating-point summation, not a change of weights.

The H72 T update maxima are 3,750 sites, 179,574 packed and 102,868 inner edges. S12 remains the larger pass; its exact eligible set, fingerprint and counts are unchanged. The host estimate including parent allowance is 112,804,489,184 bytes; the 145 GiB minimum and variable device bound remain unchanged. The CPU receipt binds the archived V46 source package, both header trees, prior seed-specific initial files and S12 digests. Check these starts, the actual counters and the runtime guards separately at fitting. This is a new 72-epoch schedule, **not** an E24 restart or a claim that the first 24 trained weights will match under different annealing.

## Reproduction

On an authorized CPU workstation set `CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=8` and private `TMPDIR` below `/mnt/homes/zwingel`. Run `nice -n 15 python3 -B tools/loup_f3r_data/mirap_capacity.py --epochs 72` for a fresh `loup-f3r-mt-census-72` destination. It requires the original `loup-f3r-mt-census` and both archived training ledgers. The default horizon 24 targets only a fresh `loup-f3r-mt-census`; the exact earlier E24 tooling is pinned at `0a89902bd6`. Never overwrite either result.

The [driver](../../tools/loup_f3r_data/mirap_capacity.py) checks the TRAIN manifests, historical proof `c452fdd2…`, signed order streams, independent audit and archived BT arguments. The [C++ reader](../../tools/loup_f3r_data/mirap_capacity.cpp) uses the frozen `common/extxyz_dataset.hpp` (`26d06bc9…`), not a mutable sampler or RNG; exact periodic cutoff controls run before parsing. It builds and frees one CSR per worker per frame and retains scalar counts only. Compare the count and hash fields across environments; allocator charges and compiler provenance may vary.
