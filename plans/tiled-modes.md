# Tiled, wavefront and host-state modes: status and work list (9 December 2026)

Owner's request: make the large-cell modes (`loup_plan_execution`, `LOUP_EXEC_TILED` / `LOUP_EXEC_WAVEFRONT`,
`LOUP_TILE_HOST_STATE`) as fast as possible and extend their capacity, following the existing plan. Written on branch
`tiled-modes` (from `perf-all-gpus` `2e64d3a`). Planning only: nothing below is built or measured in this run.
Figures are RTX 5060 Ti (16 GB, WSL 2, 39 GiB host) and OMAT-0 medium on `SrTiO3` unless named otherwise.

## Sources read

- `PLAN.md`: Stage 5 table (S5-T05 to S5-T11) and its done table; decisions O31, O32, O33, D62, D64, D67, D68, D69,
  D85, D86, D88, D99, O55.
- `STATUS_AND_PROFILE.md`: §6.13-6.24, §6.34 (tiled MD, the O31/O32 speed and host-memory work), §6.35 (plan
  against peak, capacity), §6.38-6.41, §11.2 (tiled MACE-POLAR-1, host state and wavefront for long-range models).
- `OPTIMISATION_LEDGER.md`: the "Tiled mode (Stage 5)" table (about 40 `tile-*` entries), `tile-chain-fold`,
  `tile-fold-plan`, `ideas-20261122-list19` to `-list22`.
- `LAMMPS_TILED_PLAN.md` (LT0-LT6 (a) done; LT6 (b) waits for a user case), `docs/guide/large-cells.md`,
  `docs/validation/capacity.md`.
- FastMACE: `plans/tiled-concurrent-tiles.md`, `plans/ideas-20261111-tiled.md`, `plans/ideas-20261111-tiled-round2.md`,
  `docs/design/tiled-wavefront.md`.
- Code: `src/engine.cu` (`TileList`, `TiledState`, `HostPipe`, `plan_execution_impl`'s `tiled_at` and passes 0-3).

## What is done

| Plan item | State |
| --- | --- |
| S5-T05 memory plan, S5-T06 tiled MD | done; integrators on the device (`tile-md-device`), every thermostat and barostat (LT6 (a)) |
| S5-T08 wavefront (device row pool) | done; `auto` from 2^20 atoms and 12 layers |
| S5-T09 large boxes, 64-bit audit | done |
| S5-T10 speed at 1M | closed by D68 (graphs, device list builds bounded at 1-1.5% at the plan's caps) |
| S5-T11 capacity | done for the 5060 Ti only: 10,985,000 atoms (OMAT-0 medium), 20,480,000 (small); Ada and A100 wait for the owner |
| S5-T07 / O31 step 1 (host lists) | done: compact 8 B per edge, staged one compaction ahead (`tile-host-stage`, `-compact`) |
| O32 host state (plain order) | done: pinned `x`/`dx`, two-stream pipeline, `dx` aliased onto `x` with windows (`tile-host-alias`), +5% over the device state at 320,000 atoms |
| O32 wavefront row pool on the host | built but unpipelined (`tile-wave-host-pool`: +37%); only forced or as the plan's last pass |
| O31 speed items | list borrow, active edges once, keep layer 0 (plain and gated), sweep zeroing, shared layer arena, GEMM buckets, compact device lists and slots, list arena, pinned reuse |
| Skip-chain fold in tiles | plain order on the device only (`tile-chain-fold`, `tile-fold-plan`): OMAT-0 medium 0.943, MH-1 0.869-0.876 |
| MACE-POLAR-1 | tiled at an electrostatic barrier; host state over the bus (no pipeline, no alias) |

Where the time is now (per atom and force call): whole 1.58-1.61 us; tiled on the device 1.81 (320,000), 1.84
(1,080,000, folded); host state 2.00-2.02 (1M-5M); wavefront 2.11 (8.0M, cap 6,144) and 2.20 (11.0M, cap 4,096).
MH-1: folded plain 6.08 us at 1.05M, wavefront 7.18 at 2.1M (cap 4,096); the wavefront against the folded plain
order at one cap 0.724 in the plain order's favour (80,000 atoms).

## What is open

1. **Neither the wavefront nor the host state folds** (`fold_want`; "the host state never folds"). Every plan above
   about 2M atoms (OMAT-0) or 1.05M (MH-1) therefore runs unfolded: the fold's 5% (OMAT-0) and 13% (MH-1) are lost
   there, and MH-1's state stays at 16 KB instead of 4.2 KB per atom.
2. **The wavefront's host pool has no pipeline**: +37% against the device pool, so the plan keeps the device pool and
   shrinks the cap to fit it (6,144 at 8M, 4,096 at 11M: 2,016 and 3,825 tiles, a halo of about 1.5 rows per
   receiver). The limit at 12.3M atoms is the device side ("11.9 GiB of state and workspace against 11.8").
3. **S5-T07's acceptance is not met**: under 150 B of device memory per atom outside the workspace at 5M atoms.
   With the device pool it is about 1 KiB per atom; even the host-pool form keeps float64 positions, reference
   positions and forces (72 B) and 32 B per tile row (halo included) on the device, and tiled MD adds its own
   position, velocity, force and mass arrays beside the tiled state's.
4. **Host lists at 8 B per edge** (about 880 B per atom at 100 edges): 8.15 GiB of the 11.0M run. O31 asked for int16
   sender ranks; FastMACE's form is about 3-4 B per edge. Host memory is the next limit once item 2 is built.
5. **Overheads at capacity sizes**: about 1 ms per tile (measured at 320,000 atoms) is about 3.8 s of the 24 s call at
   3,825 tiles if it holds there (not measured); the plan took 21.5 s and the first call 79 s at 11.0M; a list rebuild
   costs about 1.7 s over a kept call at 2.56M.
6. **MACE-POLAR-1**: host state 1.74 s against 0.71 s on the device (46,656 atoms; head over the bus 3.6x, sweeps 2x);
   capacity bound by the head's whole-system buffers (about 140 kB per atom for POLAR-1-M), not the layers.
7. Docs: `large-cells.md`'s first paragraph still says tiled runs do not fold; most capacity rows predate the fold.
8. Not tiled-speed work, left as they are: LT6 (b) (waits for a user case), S5-T12 (B) (post-release), three-layer
   models in the wavefront (OMOL-0 only), D3 in tiled MD (host loop).

## Progress

- Item 1 done (9 December): ledger `tile-capacity-census`, status §12.1. 12.3M OMAT-0 atoms: the search's estimate (10.70 GiB) fits at 4,096, the exact plan (11.88 of 11.47) does not, so the host pool is never tried; GPU idle per tile 5.4% at cap 4,096 (2.56M atoms, 891 tiles). `large-cells.md`'s fold sentence fixed.
- Item 2 done (9 December): ledger `tile-fold-wavefront`, status §12.2. MH-1 80,000 atoms in the wavefront `0.851`, OMAT-0 medium 1,081,600 `0.963` and 8,008,065 (the plan's wavefront) `0.958`; OMAT-0's folded pool is 3% larger per row (10,985,000 atoms still fit).
- Item 3 done (9 December): ledger `tile-fold-host-state`, status §12.3. Host state MH-1 320,000 `0.833`, OMAT-0 medium 320,000 `0.968` and 1,080,000 `0.977`; the wavefront's host pool MH-1 80,000 `0.631`. MH-1 cubes plan up to 5,000,000 atoms (18.2 GiB pinned; not run).
- Item 4, first part (9 December): ledger `tile-plan-exact-retry`, status §12.4. The exact plan's refusal now retries the later host forms; 12.3M OMAT-0 atoms at 12,500 MiB free reach the host pool, refused here by the host share (24.1 GiB pinned against 22.9).
- Item 4, second part (9 December): ledger `tile-wave-host-pipe`, status §12.5. The host pool pipelined: MH-1 80,000 `0.878`, OMAT-0 medium 1,081,600 `0.680` against the unpipelined pool; no alias (a block's `x` and `dx` live over the same sweeps).
- Rules re-measured (9 December): ledger `tile-host-state-rules`, status §12.6. Both device-against-host-state rules kept (OMAT-0 1.08M `1.039`, MH-1 1.08M / 1.7M `0.98`-`0.99` for 5-7 GiB pinned, OMAT-0 8M on leto `1.013`). 12.3M OMAT-0 atoms run on leto (plain host state, 2.21 us/atom).
- Item 5 done (9 December): ledger `tile-host-edge3`, status §12.7. Pinned lists 822 -> 308 B per atom; 8,008,065 `0.986`, 1,080,000 `0.995`.
- Item 6 done (9 December): ledger `tile-rows-placed`, status §12.8. Device state at the limit 948 -> 830 B per atom; 5060 Ti record 13,720,000 atoms.
- Item 8 done (9 December): ledger `tile-lr-host-pipe`, status §12.9. POLAR-1-M 46,656 host state `0.927` (1.68 -> 1.56 s; the head over the bus stays); long range 139 kB per atom against a 33 kB layer state.
- Item 7 done (9 December): ledger `tile-wave-thin`, status §12.10. Pool 0.229 -> 0.150 of the atoms; 5060 Ti device-state record 20,480,000 atoms; 8.0M `0.988`.
- Item 12 (9 December), plans only: status §12.13. leto (RTX 4000 Ada) plans 40,000,000 OMAT-0 medium atoms with the device state (49.7M refused) and 60.8M with the host state (75 GiB pinned); the Colab A100-SXM4-40GB 109,760,000 with the device state (31.5 GiB of pinned lists). No record calls: leto's GPU busy with another session's job, the A100 VM lost while planning 135M atoms.
- List 2 item 1 done (9 December): ledger `tile-lr-chunks`, status §12.12. POLAR-1's head in chunks of 8,192 rows where it does not fit whole: 139 -> 17.6 kB per atom (M), 71 -> 5.3 kB (S); 5060 Ti capacity M 54,872 -> 110,592 (device) / 262,144 (host state), S 140,608 -> 512,000 / 681,472; 46,656 atoms `0.997`. The owner stopped list 2 here; items 2-6 to another session.
- Items 9, 10, 11 measured and estimated (9 December): below 3%, not done (status §12.11): per-tile gaps under 1.5% at the default plans' caps now (4.9% upper bound at the 20.5M limit); a list rebuild 38-73% of a call, 2.5-4.9% per MD step at one rebuild per 15 steps, about half removable; one-pass tiles 1.37-1.51x the work; two streams bounded by the idle share.
- List 2 idea 2 measured (9-10 December): ledger `tile-host-pool-default`, status §12.14. The plan already takes the host pool where the device state does not fit: 5060 Ti 29,160,000 OMAT-0 medium atoms (122 B of device memory per atom, 22.8 GiB pinned), Ada with 250 GB 135,000,000 (108 B, 123 GiB); S5-T07's 150 B met. Where the device pool fits it is faster (26.8M atoms on the Ada `1.134` for the host pool). No change.
- List 2 idea 3 bounded (9 December): ledger `tile-recompute-l0`, status §12.15. Layer 0's forward is 11.5-12% of an OMAT-0 medium call and 16.5% of MH-1's; running it on 1.6-2.7 rows per atom costs +8% to +28%; saves about 187 B per atom at the device state's limit, which the host pool already passes. Not built.
- List 2 idea 4 rejected (9 December): ledger `tile-state-half`, status §12.16. The 3x gates as tiled calls with the layer state rounded as BF16 / FP16 storage: every row fails for OMAT-0 medium, MH-1 and MACE-OFF23 medium (BF16 31-536x float32's force error, FP16 3-67x); float32 passes 60 of 60. Not built.
- List 2 idea 5 done (10 December): ledger `tile-whole-narrow`, status §12.17. Float32 reference positions (skin check made conservative), no unused `sqrt_inv_m`, Langevin noise arrays on first use: tiled calls 72 -> 60 B per atom, tiled MD 168 -> 100 B (NVE, CSVR, NHC, MTK); NVE drift identical; 1.08M calls `1.009` / `1.004`, 110k tiled MD `1.002`. Forces and positions stay float64.
- Census after list 2, items E1-E3 done (10 December): ledger `tile-host-pool-pack`, status §12.18. Host pool blocks packed by best fit (rows 1.48x -> 1.12x the device pool), a gradient stream, schedule slack 1: 3.4M atoms 8,815 -> 6,710 ms (`0.761`), 26,796,875 atoms on an RTX 4000 Ada (murphy, cap 65,536, host pool forced): 66,555 -> 59,190 ms (`0.889`, A B B A); 29.16M atoms cap 6,144 -> 8,192.
- Census E4 done (10 December): ledger `tile-host-pool-ring`, status §12.19. Host pool ring 2 -> 4 slots: 3.4M atoms 6,737 -> 6,406 ms (`0.951`), 26,796,875 atoms on an RTX 4000 Ada (murphy, cap 65,536, host pool forced, where the host pool already ran at the device plan's 58.8 s): 58,952 -> 59,021 ms (`1.001`, A B B A).
- Census: capacity plan vs host pool at larger caps measured (10 December, status §12.20): 20.48M atoms default device plan 38.4-39.6 s a call, host pool at cap 24,576 38.0 s (`0.977` of the default's mean; first call 113-129 -> 66-71 s); not taken (owner's choice: 20 GiB pinned).

## Ordered work list

Gains are estimates from the measurements named, not results. "Risk" covers correctness and the machine (pinned host
memory took WSL down on 15-17 November; status §6.34).

| # | Work | Expected gain | Effort | Risk |
| --- | --- | --- | --- | --- |
| 1 | **Census at the limit** (planner only, short local GPU use for the probe): the device and host bytes per atom by item at 8M, 11M, 12.3M, 20M (OMAT-0 medium, MH-1), which pass binds and why pass 3 (host pool) is not taken at 12.3M; per-tile overhead at cap 4,096 from one `nsys` call at 2-3M atoms. Fix `large-cells.md`'s fold sentence | decides 3-6 below; no speed by itself | 0.5 day | low |
| 2 | **Fold in the wavefront** (device pool): the hand-over buffers (`hand_`, `hid`) indexed by pool slot; plan counts `fold_per_atom` for the pool | wavefront calls -5% (OMAT-0) to -13% (MH-1); MH-1 pool 3.8x smaller, so larger caps | 1-2 days | medium (bounds exist: folded vs folded whole) |
| 3 | **Fold in the plain host state** (ring slots, alias windows and gathers at the hand-over widths) | host-state calls -5% / -13%; MH-1 host bytes per atom 3.8x smaller (its 1M-2M plans move off the wavefront) | 2 days | medium |
| 4 | **Pipelined wavefront host pool**: the host state's `HostPipe` (copies on two streams, host gathers and adds one tile ahead) and the `dx`-onto-`x` alias for pool blocks; then the plan takes it at large caps where the device pool forces small ones | +37% -> about +5-10% against the device pool (the host state's path); at 8M-11M caps 4,096-6,144 -> 32,768-65,536: about 2.1-2.2 -> 2.0 us/atom (-5 to -10%); device near the 150 B/atom target, so capacity bound by host RAM | 3-5 days, 3-4 commits | high (pinned memory on WSL: runs above a few GB only with the owner's go and the PC quiet) |
| 5 | **Host lists at about 3 B per edge** (O31's int16 sender ranks: sender as a rank within the tile's rows or a cell window, 1 B image code; decoded in `tile_decode_edges_kernel`) | host lists 880 -> about 330 B/atom; 11.0M: 8.2 -> about 3 GiB pinned; with 4, the 39 GiB host holds roughly 2x the atoms | 2 days | low-medium (decode cost: `tile-host-compact` was faster than the wider form) |
| 6 | **Device per-atom diet**: one float64 position and force array shared by `TiledMD` and `TiledState`, reference positions as float32 offsets or on the host, tile rows' 32 B narrowed (int32 offsets per tile), the planner's host transient | S5-T07's 150 B/atom; with 4 and 5 the device stops binding before about 50M atoms (estimate) | 1-2 days | low |
| 7 | **Thin wavefront layers** (FastMACE idea 4): grid blocks thinner along the wavefront's axis | device pool about -50% for about +12% halo rows; only worth it if the device pool stays the default after 4 | 1 day (CPU test of pool rows first) | low |
| 8 | **POLAR-1 host state pipelined** (the head's rows staged instead of read over the bus; alias); census of the head's 140 kB/atom | host state 1.74 s -> about 1.0 s (estimate); capacity: unknown until the census | 2-3 days | medium |
| 9 | **Per-tile overhead at small caps** (graphs per bucket, fewer syncs), only if 1 shows it above 3% of a call after 4 | up to about 15% at 3,825 tiles if 1 ms/tile holds; near 0 if 4 moves plans to large caps | 1-2 days | medium |
| 10 | **Plan and build time at capacity**: the schedule replay per candidate cap (`wave_pool_rows`), multithreaded host planning, the first call's list build; rebuild cost in MD | 11.0M: plan 21.5 s and first call 79 s; MD with a rebuild every about 20 steps: a few % per step | 2 days | low |
| 11 | **Research, bounds only**: two tiles at once on two streams (FastMACE's unbuilt plan; the tiled call's GPU is idle 0.7% of its span, so only co-residency can pay), and one-pass tiles with a two-cutoff halo (no layer state at all; FastMACE's model 1.15-1.21x the whole call, LoupMD's tiled call is about 1.15x already) | unknown; stop below 3% | 0.5 day each | low (no build) |
| 12 | **Capacity records on the Ada (leto, 250 GB host) and an A100** after 4-6 (S5-T11; each machine needs the owner's go) | the records the host-memory work is for | 1 day each | low |

Recommended order: 1, then 2 and 3 (speed for every large plan, no host-memory risk), then 4 with 5 and 6 (the
capacity step; 4 needs the owner's go for its large runs), then 8, and 7, 9, 10 only where 1 and 4 leave them worth
it; 11 as a side measurement; 12 last. Each step: tests in `tests/gpu/test_tiled.py` and `test_memory_plan.py`,
A B B A with fresh `LOUP_CACHE_DIR` per run, ledger entry and status section, and `large-cells.md` /
`capacity.md` updated where the plan's choices change.
