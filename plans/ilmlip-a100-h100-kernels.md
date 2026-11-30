# FastLR-SK students on A100 and H100: kernel plan

**Status (28 November 2026):** proposal only. No LoupMD code has run on an A100 or an H100 for these students yet.
Done so far:

- an offline register and spill census of the production kernels for `sm_80`, `sm_90` and `sm_120` (tree `311e01f`, CUDA 13.3, no GPU used);
- one Colab A100 probe through `colab --auth adc` (hardware, driver, toolkit and profilers; no LoupMD code).

Two H100 assignments the same night returned `Service Unavailable` (Colab had no free capacity). Everything below
that says "H100" waits for one.

**Scope:** the four `final_fast50` students (`arch=ilmlip`, engine `v41`, ledger `p2-ilmlip-fastlrsk-v41`). Every
change is gated on the device, so the `sm_120` code path keeps its launch configuration and SASS bit for bit.
Items are labelled `A100 only` / `H100 only` in the ledger, unless the owner widens the scope.

## What runs today

| Bundle | N (bench) | S | lmax / lfeat | L1 channels | n_feat | c0 = c1 | 5060 Ti NVE / LGV, us/atom |
|---|---:|---:|---|---|---:|---:|---|
| sto (SrTiO3) | 5,000 | 3 | 3 / 1 | 16,16,12,8 | 140 | 4 | 0.0462 / 0.0490 |
| salt | 3,888 | 4 | 3 / 1 | 24,16,8,4 | 140 | 4 | 0.0451 / 0.0474 |
| n3tbu | 4,320 | 4 | 3 / 2 | 16,16,8,4 | 128 | 4 | 0.0464 / 0.0493 |
| water | 5,184 | 2 | 2 / 2 | 16,16,16 | 144 | 2 | 0.0464 / 0.0497 |

The four bundles share the rest of their settings:

- `lrsk_sym`, `pol_field`, `pol_gram`, `sw_mp`, ZBL switch;
- readout depth 1, width 64; polarisation MLP width 32;
- no layer 2 and no `c2`;
- cutoffs 4.2 Å (L1) and 5.8 Å (LR-SK).

A step is about 0.23 ms for about 14 kernels, so each kernel takes 10-20 µs on the 5060 Ti.

One force pass is one chain on the main stream; ZBL runs on a side stream. Register, stack and shared-memory figures
come from `cuobjdump --dump-resource-usage` on this tree; stack is in bytes.

| # | Kernel (production instance) | Grid at N = 5,000 | sm_80 regs / stack | sm_90 regs / stack | sm_120 regs / stack | smem |
|---:|---|---|---|---|---|---|
| 1 | `ilmlip_l1_edge_fwd_sumswap<3,8,S,true>`; water: `sumswap16<2,2,true>` | N/4 CTAs (water N/8): warp per atom | 72 / 0 (63) | 72 / 0 (64) | 80 / 0 (70) | 13-14 KB (9-10) |
| 2 | `ilmlip_zbl_fwd`, side stream | ≤ 128 CTAs | 40 / 0 | 56 / 8 | 56 / 16 | - |
| 3 | `lrsk_l1_node_fwd_lf1<3>` (sto, salt); `l1_node_fwd_lf2_msg_L3/L2` (n3tbu, water) | N/8 | 47-56 / 0 | 48-56 / 0 | 40-55 / 0 | ≤ 1 KB |
| 4 | readout `hgemm2f_row_kernel<64,…>` (two-half FP16 tensor cores), M = N, N = 64, K = 128-192 | ceil(N/64) = 79 CTAs | 128-150 / 0 | 130-154 / 0 | 150-162 / 0 | 1 KB |
| 5 | `lrsk_heads_fwd_silu_sym` | min(…, 216 or 144) CTAs | 56 / 0 | 59 / 0 | 68 / 0 | 1 KB |
| 6 | `lrsk_edge_sym_pol_fwd_q16<4>`; water: `q16_c2<8>` | N/8 | 79 / 0 (77) | 79 / 0 (77) | 68 / 0 (89) | 6-10 KB |
| 7 | `lrsk_pol_mlp_tc<…,96 or 80>` (mma.sync m16n8k16) | N/16 × 64 threads | 112-122 / 0 | 109-126 / 0 | 128 / 0-24 | 9-11 KB |
| 8 | `lrsk_edge_sym_pol_bwd_q16<4>` / `q16_c2<8>` (forces into FP32) | N/8 | 96 / 0-8 | 96 / 0 | 96 / 0-24 | 10-16 KB |
| 9 | `lrsk_heads_bwd_silu_sym` | min(…, 216 or 144) CTAs | 48 / 0 | 48 / 0 | 77 / 0 | 1.5 KB |
| 10 | dx GEMM `hgemm2f_row_kernel<64,…>` | 79 CTAs | as 4 | as 4 | as 4 | 1 KB |
| 11 | L1 node backward (lf1 / lf2_msg) | N/8 | 40-72 / 0 | 48-71 / 0 | 48-80 / 0 | 1.4 KB |
| 12 | `ilmlip_l1_edge_bwd_precontract<3,8,…,32,true>`; water `<2,8,…,16,true>` | warp per atom (water half-warp) | 93 / 0 (74) | 92 / 0 (78) | 95 / 0 (80) | 1 KB |
| 13 | `ilmlip_zbl_bwd`, side stream | ≤ 128 CTAs | 56-72 / 0 | 64-80 / 32 | 72-80 / 24-32 | - |
| 14 | `ilmlip_add_forces_f32`, or the deferred flush into the integrator | - | 12 | 12 | 12 | - |

Each step also runs the engine's active-edge compaction and the fused integrator. The production MD path is a burst
graph of K steps with no memset nodes.

## What changes on the bigger GPUs

Peak figures come from vendor data sheets. The 5060 Ti's tensor-core rates come from the comment in `src/hgemm2.cu`,
and its 2.68 GHz is the measured sustained clock. Colab's H100 variant (SXM or PCIe) is not known yet.

| | RTX 5060 Ti (sm_120) | A100-SXM4-40GB (sm_80, probed) | H100 SXM (sm_90) | H100 PCIe |
|---|---:|---:|---:|---:|
| SMs | 36 | 108 | 132 | 114 |
| Warp slots per SM | 48 | 64 | 64 | 64 |
| Sustained / max SM clock | 2.68 GHz | 1.41 GHz | 1.98 GHz | 1.755 GHz |
| FP32 lanes × clock vs 5060 Ti | 1 | 0.79x | 2.7x | 2.1x |
| FP16 tensor, FP32 accumulate | 52.7 TF | 312 TF | 989 TF | 756 TF |
| DRAM | 448 GB/s | 1,555 GB/s | 3,350 GB/s | 2,000 GB/s |
| L2 | 32 MB | 40 MB | 50 MB | 50 MB |
| Shared memory per SM | ~100 KB | 164 KB | 228 KB | 228 KB |
| FP64 : FP32 | 1 : 64 | 1 : 2 | 1 : 2 | 1 : 2 |
| PDL, clusters, TMA | PDL yes | no | yes | yes |

Three consequences follow for these kernels.

1. **At the production size (~5,000 atoms) the big GPUs are under-filled.**
   - The edge kernels run one warp per atom at 72-95 registers, which leaves about 24 resident warps per SM on all
     three GPUs (all three have 64 K registers per SM).
   - The waves are therefore about 5.8 on the 5060 Ti, 1.9 on the A100 and 1.6 on the H100 SXM.
   - A latency-bound kernel then costs about two waves of one warp's serial chain at a lower clock. Rough bounds
     against the 5060 Ti, to be replaced by Phase 0's measurements:

     | | Latency-bound | FP32-issue-bound |
     |---|---:|---:|
     | A100 | 1.5x faster | 0.8x (slower) |
     | H100 SXM | 2.1x faster | 2.7x faster |

   - The fixed cost of each of the ~14 boundaries does not shrink at all.
2. **On the A100, FP32 issue is the weak resource and the tensor cores are the strong one.**
   - The A100 has less FP32 issue than the 5060 Ti but six times its FP32-accumulated tensor-core rate.
   - Work moved from SIMT FP32 onto `mma.sync` pays more there than it did on the 5060 Ti.
3. **Large systems stop fitting in L2 (from about 30-50 K atoms), and the edge stream becomes DRAM traffic.**
   - Each active edge is 16 B (`act_vec_len` float4, the sender packed into `.w`: `PACK_VS`, `act_senders` null). The
     compaction writes it, and kernels 1, 6, 8 and 12 read it again.
   - The A100 has 3.5x and the H100 7.5x the 5060 Ti's bandwidth, so the big GPUs pull ahead there if the
     kernels are bandwidth-bound.

## What the code assumes today

- **F1. The H100 gets none of the tuned defaults.**
  - `h2_gpu_ok` (`src/ilmlip.cu:7393`) accepts cc 12.0, 8.0, 8.6 and 8.9 only. On cc 9.0 the readout and dx GEMMs
    (kernels 4 and 10) fall back to FP32 `in.gemm` through the engine's GEMM selection (cuBLAS / cuBLASLt /
    `tf32x3_hyb_sm90.cubin`).
  - In `loup_create` (`src/engine.cu:2737-2755`), `own_ext`, `nb_groups_ok` and `eval_mapped` are off on cc 9.0.
  - The A100 already has the two-half GEMMs, `nb_groups`, `eval_mapped` and `gemm_tc_hyb_sm80.cubin`.
  - The fused polarisation MLP (kernel 7) has no device gate and runs everywhere.
- **F2. Grid caps sized for 36 SMs.**
  - The heads kernels cap at 216 or 144 CTAs (`src/ilmlip_lrsk_fast.cu:4776`, `:4807`; 6 × 36 and 4 × 36).
  - On a 132-SM H100, 216 CTAs put two on 84 SMs and one on 48, so about a fifth of the kernel runs half-empty.
  - ZBL caps at 128 CTAs (`ilmlip.cu:8192`) and D3 at 256 (`:8066`). Both run on side streams, where a cap may be
    deliberate.
- **F3. The readout GEMM does not fill the GPU.**
  - It uses 64-row tiles: 79 CTAs at N = 5,000, which is 73% of the A100's SMs and 60% of the H100's.
  - The kernel splits K only from 8 K-steps; this K has 4-6.
- **F4. Every edge kernel stages a 6-16 KB table into shared memory in each of its N/4-N/8 CTAs before a
  `__syncthreads`.** That is 625-1,250 serial prologues per kernel at N = 5,000. On `sm_90`, programmatic
  dependent launch (PDL) could hide them behind the previous kernel's tail; on `sm_80`, only fewer, longer-lived
  CTAs can.
- **F5. Spills are not an A100 or H100 problem.**
  - No production kernel spills on `sm_80`.
  - On `sm_90` only the ZBL kernels do (16-80 B, side stream).
  - `sm_120`, the tuned target, spills more: `pol_bwd_q16<4,true>` 24 B and `pol_mlp_tc<96>` 20 B.
  - The roughly 150 spill warnings per architecture in `ilmlip.cu` belong to kernels these bundles do not run
    (layer 2, non-sumswap and edge-parallel variants).
  - Shared memory never limits occupancy (≤ 16 KB per CTA); registers do.
- **F6. Not on this path.**
  - The `LOUP_LRSK_RO2_FUSE` wave gate (N ≤ 4,608, "72/wave on 36-SM") needs readout depth 2; these bundles have
    depth 1.
  - The FP32 force accumulator and the "zero-FP64" compaction were chosen for the 5060 Ti's 1:64 FP64 rate.
    `LOUP_ILMLIP_F64_FORCES=1` exists and has never been timed on a GPU with 1:2 FP64.

## Test setup (Colab, `--auth adc`)

**A100 probe result:**

- A100-SXM4-40GB (108 SMs, 40 MB L2, 400 W, 1,410 MHz max)
- driver 580.82.07 (CUDA 13.0); `/usr/local/cuda-13.0` with nvcc 13.0.88; `nsys` and `ncu` installed
- the job runs as root, so `ncu` works despite `RmProfilingAdminOnly: 1`
- 12 vCPUs, 83 GB RAM, Ubuntu 24.04, Python 3.13, torch 2.14.1+cu130
- balance 1,031.81 CU and no live sessions afterwards

**Build:**

1. Build side libraries locally, after `local_gpu.py check --cpu-only`:
   ```bash
   make -j4 CUDA_ARCH=sm_80 build/sm_80/libloupmd.so
   make -j4 CUDA_ARCH=sm_90 build/sm_90/libloupmd.so
   ```
   One `ilmlip.cu` object takes about 4.5 minutes per architecture here.
2. Upload them in pieces of 16 MB or less, together with the bundles and the `.pt` students.
3. The first session checks that a CUDA 13.3 build loads and runs under driver 580; minor-version compatibility
   should hold, since the build is SASS only with a static runtime.
4. Fallback: `make` with nvcc 13.0 on the VM itself (12 cores; it costs VM time).

**Harness:** one script per session, `tools/dev/ilmlip_colab_bench.py`, to be written. It runs everything for one
GPU, writes a tarball, and the session is stopped at the end. It reuses `loupgym/distill/auto.py`'s gate pieces:

- `FastLRSKStudent` in FP64 as the reference;
- 50-step NVE parity;
- `_make_benchmark_supercell` and warmed 3 × 500 `run_nve`.

It adds:

- an N sweep;
- `nsys --cuda-graph-trace=node` kernel sums;
- `ncu` on chosen kernels;
- an engine-concurrency run.

**Timing rules:**

- Variants are A B B A in separate processes inside one VM. Two VMs are never compared: Colab can hand out a
  different board or clock limit.
- Each run gets a fresh `LOUP_CACHE_DIR`.
- Measure at least 3 s back to back and read the second half, sampling `nvidia-smi --query-gpu=clocks.sm,power.draw`.
- Each session records the board name, SM count and power limit.
- `nsys` adds about a third to a small cell's step: read kernel sums from it, never the step time.

## Phase 0: baseline, no code change (one A100 session, one H100 session)

For each GPU, on the library built from the tree as it is:

1. **Correctness:** the 3× FP32-vs-FP64 gate and 50-step NVE and Langevin burst parity for all four bundles. Run
   with the defaults and with `LOUP_ILMLIP_F64_FORCES=1`.
2. **Speed by size:** NVE and Langevin µs/atom/step for sto and water. Sizes are the bench cell (about 5 K), then
   20 K, 80 K and 320 K, plus 1.3 M if `loup_plan_memory` allows on 40 GB. Repeat on the 5060 Ti numbers' cells.
3. **Where the time goes:** `nsys` kernel sums per force pass at 5 K and 320 K, and the side stream's overlap.
4. **Why:** `ncu` on the five largest kernels at both sizes: achieved occupancy, issue-slot use, DRAM and L2
   throughput, top stall reasons. Classify each kernel as latency-, issue- or memory-bound.
5. **Throughput of small systems:** 1, 2 and 4 engines at 5 K atoms, as separate processes, with and without MPS
   (the VM runs as root): aggregate atom-steps per second.
6. **H100 only:** the engine switches the H100 does not get by default, one at a time: `LOUP_NB_GROUPS=1`,
   `LOUP_OWN_EXT=1`, `LOUP_EVAL_MAPPED=1`. Record which GEMM runs the readout (`LOUP_DEBUG_GEMM=1`).

**Exit:** a table per GPU of time by kernel and size, with each kernel's bound. It decides whether Phase 2 or
Phase 3 comes first. If the A100 at 5 K atoms is slower than the 5060 Ti, the explanation is written down before
any kernel change.

## Phase 1: launch shapes that follow the GPU (low risk)

1. **SM-count caps.**
   - Read `cudaDevAttrMultiProcessorCount` once at load.
   - Size the heads caps as SMs × resident CTAs per SM (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`).
   - Scale the ZBL and D3 side-stream caps by the same count. Phase 0's overlap trace decides the factor.
   - On 36 SMs the formula must give 216 and 144 again, so the 5060 Ti keeps its launches. Check by printing the
     grids on all three devices.
2. **Two-half GEMMs on the H100 (`H100 only`).**
   - Accept cc 9.0 in `h2_gpu_ok`, only after measuring Hopper's `mma.sync` FP32 accumulation: truncation, and the
     restart and `jam4` behaviour of `hgemm2.cu`.
   - Measure with the 21 November probe kind (16 products, alignment) and the mean signed error on the engine's own
     readout operands, not the RMS alone.
   - Then gate all four bundles. If it fails, the H100 keeps FP32 and the result goes in the ledger.
3. **Readout GEMM fill (`A100 only` / `H100 only`).** When `ceil(M/64)` is below the SM count, take one of two
   routes:
   - Run the existing split-K at 4-6 K-steps (2-way, with its reduce).
   - Or add a 32-row instance.

   Take the split-K first, since it adds no new tile code. The plain instances must keep their SASS: the earlier
   form with the split in every instance lost 1.5-1.9% (`gen-h2-splitk`).
4. **The H100's engine defaults.** Adopt each Phase 0 step 6 switch that wins in both orders.
5. **FP64 forces.** If `LOUP_ILMLIP_F64_FORCES=1` ties on the A100 or the H100, propose it as that GPU's default
   for the margin. This is an owner decision, because results then differ by GPU in the last bits.

**Acceptance (each item):**

- every bundle passes the 3× gate on the GPU it changes;
- NVE and Langevin burst parity;
- ABBA win or tie in both orders;
- unchanged `sm_120` SASS (`cuobjdump -sass` diff of the `sm_120` objects) and unchanged `sm_120` launch shapes.

## Phase 2: small systems (5-20 K atoms), latency

Order these by Phase 0's numbers.

1. **PDL (`H100 only`; `sm_120` can run it too).**
   - Launch the chain's kernels with programmatic stream serialisation, so the graph capture records programmatic
     edges.
   - Each kernel stages its tables and weights before `griddepcontrol.wait` (`cudaGridDependencySynchronize`), and
     signals `launch_dependents` once its last global reads are issued.
   - About 13 boundaries per pass are eligible; the side-stream joins stay ordinary edges.
   - A 5060 Ti screen is a separate item under the usual bar and the owner's say-so.
2. **Fewer boundaries (both, the A100's main lever).** Readout depth 1 makes the readout's 64 outputs per atom
   exactly what the heads read.
   - Move the heads forward (kernel 5) into the readout GEMM's epilogue, and the heads backward (kernel 9) into the
     dx GEMM's prologue.
   - This removes two kernels and the `d_pre` round trips.
   - Next candidate: the L1 node forward (3) into the tail of the edge forward (1), which already owns the atom as a
     warp.
   - Each fusion is its own item and needs Phase 0 to show that boundary cost matters.
3. **More lanes per atom when waves are under two (A100 / H100 only).**
   - The sumswap and precontract kernels give each atom one warp (water: half a warp).
   - Below about two waves, split each atom's edges over two warps and combine in shared memory: the inverse of
     `sumswap16`.
   - Switch by `N × warps_per_atom` against resident warps, read on the device; the `sm_120` shapes stay as they are.
4. **Persistent edge kernels.**
   - Launch SMs × resident-CTAs CTAs, stage the table once per CTA, and take atom groups from an atomic counter.
     Degree varies, so use a counter rather than a fixed stride.
   - The counter's reset goes into the previous kernel, because the path has no memset nodes and must not gain any.
   - This targets F4 on the A100, which has no PDL.
5. **Moving FP32 work onto tensor cores (`A100 only` first).**
   - Per the census, kernels 1, 8 and 12 are register-heavy FP32 contractions over 8 radial bases × channels.
   - If `ncu` shows them issue-bound on the A100, prototype the contraction as `mma.sync` with the two-half
     (hi + lo) split already used in `hgemm2.cu`.
   - On the 5060 Ti such a form pays half rate and its power limit; on the A100 it pays neither.
   - Gate with the mean signed error rule (`tc-accumulation-bias`).
6. **Several systems per GPU (owner decision).**
   - A 5 K-atom system cannot fill an H100. If Phase 0 step 5 shows that 2-4 engines nearly multiply throughput,
     that is the cheap answer for ensembles and needs no kernel work.
   - A batched multi-system API would be a design change, not part of this plan.

## Phase 3: large systems (100 K atoms and up), bandwidth

1. **Smaller edge records.**
   - The tiled path already has an 8 B compact edge form (sender + integer image shift; `LOUP_TILE_DEVICE_COMPACT`).
   - For whole systems, let kernels 1, 6, 8 and 12 read that form and rebuild the vector from L2-resident positions,
     instead of the 16 B records the compaction writes each step.
   - Do this only if Phase 0's `ncu` shows these kernels at DRAM bandwidth.
2. **Atom order.** `LOUP_REORDER=1` lost on the generic families. Re-screen it for these students at large N on the
   A100 and the H100, where locality decides DRAM traffic (`rescreen-rejected-switches`).
3. **L2 persistence** (`cudaAccessPolicyWindow`) for the per-atom feature arrays in the 50-300 K range, where they
   alone would fit in 40-50 MB.
4. **Neighbour rebuild and memory ceiling.** Measure the rebuild's share at 320 K and 1.3 M, and the largest whole
   system on 40 GB; tiled mode covers more.

## Phase 4 (H100 only, conditional)

- `cp.async.bulk` (TMA) for the table staging, if PDL leaves that prologue visible.
- Thread-block clusters, only if `ncu` shows L2 contention on the shared tables. Not expected: the tables are 16 KB
  or less.

## Not planned, and why

- **wgmma or TMA GEMMs.** The GEMMs come to about 0.3 GFLOP per step at 5 K atoms, under 1 µs of tensor-core time
  on either GPU. They are bound by latency and fill, not by FLOPs.
- **Spill work for `sm_80` / `sm_90`.** The census found none on the production path (F5).
- **SIMT `half2` arithmetic** (FP16 off the tensor cores: the A100 runs it at 4x FP32, the H100 at 2x). Single-pass
  reduced precision has failed the force gate before. Tensor-core two-half forms are the route that has passed.
- **The RO2 fusion wave gate.** These bundles do not take that path (F6).

## Sessions and cost

| Session | GPU | Content | VM time |
|---|---|---|---|
| 0a | A100 | Phase 0, all steps | about 1.5 h |
| 0b | H100 | Phase 0, all steps (when capacity allows) | about 1.5 h |
| 1a / 1b | A100 / H100 | Phase 1 items as one ABBA batch plus gates | about 1.5 h each |
| 2.x | as indicated | one session per Phase 2 item that Phase 0 supports | about 1-1.5 h each |

Each session needs a VM for about 1.5 hours; the plan needs 8-12 of them, about 10-15 GPU hours in all. Colab's
hourly rate in compute units shows in `colab usage` while a session runs: read it in session 0a and budget against
the 1,031.81 CU from that. Builds and SASS checks stay local, so no VM time goes to compiling.

## Owner decisions (28 November 2026)

1. **Scope labels: yes.**
   - Items gated to cc 8.0 or 9.0 are adopted on their own GPU's evidence and labelled `A100 only` / `H100 only`.
   - The `sm_120` SASS-identity and launch-shape check replaces a 5060 Ti and `sm_89` ABBA for them.
   - PDL or fusions that would also change `sm_120` still need the full bar.
2. **Target: the speed of one trajectory.**
   - Phase 2 item 6 (several systems per GPU) and Phase 0 step 5 (engine concurrency) are dropped.
   - Phase 2 is ranked by single-trajectory step time at the bench sizes.
3. **FP64 forces: yes, where they are free.** If `LOUP_ILMLIP_F64_FORCES=1` ties the FP32 accumulator in both
   orders on a GPU, it becomes that GPU's default (Phase 1 item 5).
4. **H100: keep retrying.** Assignments are retried every 5 minutes; the A100 sessions do not wait for it.

## Results so far (A100-SXM4-40GB, Colab, 28 November 2026)

Method: `screen.sh` on one VM. A = the `efdf7c2` library for `sm_80` with no extra environment; B = the patched
library with the variant's environment. Order A B B A, one process per run, fresh `LOUP_CACHE_DIR` each run.
NVE at dt 1e-4 fs (no rebuilds): 100 warm-up steps, 500 timed steps, then sustained blocks. "b/a" is the sustained
step-time ratio, so below 1 is faster. Gates are the 3x FP32-vs-FP64 rule; MD parity is the 8-row burst check.

### Phase 0 (no code change)

- A step at the bench sizes takes about 186-213 us on the A100: sto 5000 0.198 ms, salt 3888 0.166, n3 4320 0.186,
  water 5184 0.213. The bench sizes run at about 1.5x the per-atom cost of 320,000 atoms (153 us of kernels per
  5,000 atoms at 320 K atoms vs 234 us at 5,000, both nsys sums).
- The biggest per-atom gaps against 320 K atoms, sto 5000 (us per step): `pol_mlp_tc` 19.6 vs 6.6, precontract
  48.1 vs 34.8, sum-swap 31.9 vs 20.5, the two readout GEMMs 21.4 vs 9.0, node forward 11.6 vs 5.6, `pol_bwd_q16`
  25.7 vs 18.5. Within a graph the gap between kernels is about 0.06 us: the loss is fill and tail inside kernels.
- The heads kernels run 216 / 144 CTAs (2 / SM) at every size, under 17% SM throughput.
- The burst boundary looked like about 200 us of GPU idle per 24-step burst in the node-level nsys trace. That
  trace makes one `cudaGraphLaunch` of the burst graph take about 430 us on the host; the bench's own number is
  measured by burst length instead (screen s3: `LOUP_BURST_STEPS` 16 / 24 / 32).
- FP64 forces (`LOUP_ILMLIP_F64_FORCES=1`) are not free on the A100: sto `1.011`, n3 `1.005`. They stay off there.

### Screen s1 (launch shapes; library p1)

| Variant | sto | salt | n3 | water | Verdict |
|---|---:|---:|---:|---:|---|
| NULL (same library, no env) | 0.999 | 1.000 | 1.000 | 1.000 | noise |
| H4: heads 4 / 2.67 CTAs per SM | 0.984 | 0.984 | 0.986 | 0.977 | |
| H8: heads 8 / 5.33 per SM | 0.970 | 0.966 | 0.971 | 0.966 | candidate |
| H16: heads 16 / 10.67 per SM | = H8 | = H8 | = H8 | = H8 | same grid below 6,912 atoms |
| Q32 (`LOUP_LRSK_Q32=1`) | 1.011 | 1.004 | 0.982 | 1.153 | REJECTED |
| PRE16 (`LOUP_ILMLIP_PRE_SW16=1`) | 1.033 | 1.014 | 0.999 | 1.000 | REJECTED |

### Screen s2 (library p234: p2 register caps on `sm_80`, p3 readout tile knob, p4 four-warp polarisation MLP)

Against the unpatched library; "P2" is the p234 library with no environment, so it carries only the `sm_80`
launch bounds of p2 (`pol_bwd_q16` 79 registers, `q16_c2` 80, precontract `LMAX 3` 80, no spills).

| Variant | sto | salt | n3 | water |
|---|---:|---:|---:|---:|
| P2 | 0.982 | 0.998 | 0.995 | 1.001 |
| MLP4 (`LOUP_LRSK_MLP4=1`) | 0.971 | 0.985 | 0.984 | 0.989 |
| BM64 (`LOUP_H2ROW_BM=64`) | 0.977 | 0.994 | 0.995 | 0.995 |
| BM32 (`LOUP_H2ROW_BM=32`) | 0.982 | 0.992 | 0.996 | 0.999 |
| M4H8 (MLP4 + H8) | 0.940 | 0.951 | 0.956 | 0.957 |

All variants of s1 and s2 pass the gates (worst rF 0.257, rS 0.585) and MD parity. The effects multiply: M4H8 is
P2 x MLP4 x H8 within 0.2%.

### Real time steps: the neighbour rebuild (prof2, nsys, library p234)

At the bench's real time steps the list is rebuilt every 12-15 steps, and the rebuild is the largest item outside
the force pass:

| System, dt | step at dt 1e-4 | step at real dt (graph trace) | rebuilds / 300 steps |
|---|---:|---:|---:|
| salt 3888, 1.0 fs | 0.166 ms | 0.243 ms | 24 |
| water 5184, 0.5 fs | 0.213 ms | 0.284 ms | 20 |

- One host rebuild per run re-captures the 7 MD graphs (capture, instantiate, destroy: about 7 ms in one block).
  It happens once per call, not per rebuild; the other rebuilds run on the device inside the graphs.
- A device rebuild costs about 335 us (salt) / 340 us (water) of kernels, two steps' worth: `fill_neighbors`
  175 / 158 us, `count_neighbors` 74 / 57 us, `sort_gather_rows` 28 / 74 us, the CUB scans 17 / 15 us, the rest
  about 40 us. The lane-group kernels run 8 lanes per atom (243 / 324 CTAs of 128 threads), about 9 warps per SM.
- At one rebuild per 12-15 steps that is 23-27 us per step, 11-16% of the step.

Correction and breakdown (28 November, later; node and graph traces of prof2 read per graph execution):

- The 0.243 / 0.284 ms above are under nsys. The bench's own real-dt steps (Phase 0 `md_dt`, NVE / Langevin) are
  sto 0.230 / 0.210, salt 0.205 / 0.205, n3 0.244 / 0.216, water 0.250 / 0.253 ms.
- Most of the difference to dt 1e-4 is the state, not the stepping: at dt 1e-4 nothing moves from the start
  configuration, while at the real dt the 810 K salt melts and the force pass itself takes about 220 us instead of
  166 us (node trace, kernels back to back; the same effect as the ledger's `meas-temperature-cost`).
- Salt, 300 steps (graph trace): 23 bursts of 8 steps (1,456 us each, about 182 us per step), 73 single steps on the
  flat graph (189 us plus 5 us of host gap each), 31 step graphs with the device rebuild (410 us each). Steps outside
  bursts cost about 15 us more than steps inside them; 104 of 288 steps ran outside. That is about 2.6% of the run;
  the rebuild's kernels are about 12%.
- Within the rebuild, the neighbourhood of every atom is scanned three times: once in `count_neighbors` and twice in
  `fill_neighbors` (its own per-bin counts for the write offsets, then the writes). Patch p12 below scans it once.

### Screen s4 (A100; A = unpatched library, B = the patch library named, all B sides with CMB = MLP4 + heads 8 / 5.33 + BM64)

s4a, dt 1e-4 (no rebuilds), b/a sustained NVE:

| Variant | sto | salt | n3 | water | Verdict |
|---|---:|---:|---:|---:|---|
| CMB on p234 | 0.927 | 0.946 | 0.954 | 0.941 | |
| C567: + p5 tc4 prefetch, p7 precontract loads ahead | 0.938 | 0.925 | 0.952 | 0.929 | splits by system |
| C510: + p8 sum-swap unroll | 0.946 | 0.922 | 0.950 | 0.929 | splits by system |
| K2: C510 + split-K 2 K steps per slice | 0.994 | 0.950 | 0.973 | 0.955 | REJECTED |
| S0: C510 + heads without SMEM staging | 0.969 | 0.931 | 0.964 | 0.939 | REJECTED |
| B32: C510 + bursts of 32 steps | 0.946 | 0.922 | 0.950 | 0.928 | tie with C510 |

- p5 + p7 gain 2.1% on salt and 1.3% on water but lose 1.2% on sto; p8 loses another 0.8% on sto and gains 0.3% on
  salt. The s5 kernel sums are to show which template instance sto loses in, so the patches can be scoped per
  instance.

s4b, real time steps (rebuilds every 12-15 steps), b/a sustained NVE:

| Variant | sto (1.0 fs) | salt (1.0 fs) | n3 (0.5 fs) |
|---|---:|---:|---:|
| CMB on p234 | 0.931 | 0.953 | 0.958 |
| C510 | 0.942 | 0.939 | 0.953 |
| N16: C510 + 16 neighbour lanes per atom | 0.935 | 0.907 | 0.940 |
| N32: C510 + 32 lanes per atom | 0.934 | 0.902 | 0.939 |

- 32 lanes per atom in the lane-group list kernels gain 0.8-3.9% over C510's 8: salt, the densest, gains most.

### p11 PDL forced on `sm_120` (correctness only, 5060 Ti, 28 November)

A test library of the dev tree (p5-p12) built with `-DLOUP_PDL_ALL_ARCH`, run with `LOUP_PDL=force`, so the
programmatic launches and `griddepcontrol` instructions run on the 5060 Ti (124 / 88 / 24 functions of `ilmlip`,
`ilmlip_lrsk_fast`, `hgemm2` change in SASS; no function's registers or stack size change: the 192 `ilmlip` and 59
`ilmlip_lrsk_fast` functions with a stack frame have it in both builds, as in the base).

- Gates 11 / 11 and MD parity 8 / 8 pass with PDL on; no launch was refused.
- 300-step trajectories (NVE and Langevin, four systems, real time steps): PDL on against off differs by as much as
  two PDL-off runs differ from each other (positions 2.3e-5 / 2.4e-5 A, forces 1.7e-4 / 1.4e-4 eV/A at most), with
  the same rebuild counts. No ordering defect shows. The H100 screen decides its speed.

s4c, larger cells (dt 1e-4), b/a sustained NVE:

| Variant | sto 20,480 | sto 320,000 | water 23,328 |
|---|---:|---:|---:|
| CMB on p234 | 0.896 | 0.879 | 0.927 |
| C510 | 0.871 | 0.874 | 0.930 |
| H16: C510 + heads 16 / 10.67 per SM | 0.878 | 0.874 | 0.933 |

- On the larger sto cells p5 + p7 + p8 gain (2.5% at 20,480 atoms) where they lose at 5,000: the loss is a
  small-cell effect. Heads 16 / 10.67 gain nowhere over 8 / 5.33, which stay.

### The rebuild's kernels under ncu (prof3, A100, one rebuild, ncu's fixed clocks of 1.08 GHz)

| Kernel (us) | salt, 8 lanes | salt, 32 lanes | water, 8 lanes |
|---|---:|---:|---:|
| `count_neighbors` | 75.1 | 44.5 | 68.7 |
| `fill_neighbors` | 180.6 | 104.1 | 174.8 |
| `sort_gather_rows` | 29.3 | | 86.7 |
| `compact_active_ilmlip` (host FP64 form, twice) | 13.6 + 13.2 | | 24.2 + 24.2 |

- 32 lanes cut count and fill by about 42%, in line with s4b. Water's row sort is the next largest rebuild
  kernel (its rows are longer).

### The per-step compaction (Phase 0 kernel sums, base library)

Per step, outside the force pass, `compact_active_ilmlip_f32_dual` takes 18.1 us of water's 240.8 us (7.5%) and
`compact_active_ilmlip_f32` 9.1 of sto's 233.6; `nve_mid_step_skin_zero` 6.9 / 6.1 us. The compaction runs one
warp per atom over 32-edge chunks, and each chunk waits on two dependent loads (the edge's reference vector, then
the sender's displacement) before its ballot.

- p13 (`LOUP_COMPACT_PF=1|2`, default 0 = the kernels as they were): new kernels load the next chunk's reference
  vectors while the current chunk is tested (mode 1 with streaming loads, mode 2 cached). The old kernels' SASS is
  unchanged on `sm_120`. A bit-identity test against the old kernels (24 cases: single / dual list, packed or
  not, skip flag absent / 0 / 1, 6,000 and 20,000 atoms, three seeds) passes for both modes; gates 11 / 11 and MD
  parity 8 / 8 pass with mode 2. On `sm_80` the dual packed kernel takes 48 registers and an 8-byte stack frame
  (40 and none before). Screen s6 times it.

### p14: the A100 defaults (host only, cc 8.0)

The settled winners become the defaults on cc 8.0, each variable still overriding on any GPU:

- heads 8 / 5.33 CTAs per SM and the four-warp polarisation MLP (`src/ilmlip.cu`, set when the model loads);
- 64-row tiles for the ILMLIP students' row GEMMs (`hgemm2_f32a_row_bm`, a new entry point; the engine's
  `gemm_h2_row` passes 64 for ILMLIP models on cc 8.0, so MACE's two-half path keeps its rule);
- 32 lanes per atom in the lane-group list kernels for ILMLIP models.

Nothing changes for other GPUs: no kernel is touched (the `sm_120` objects are compared function by function).

### Screen s5 (A100; kernel sums, the one-pass rebuild)

Kernel sums (nsys, 200 steps per process, dt 1e-4). The runs are too short for the A100's clocks to settle: kernels
that no patch between two libraries touches (heads, node, ZBL, row GEMM, polarisation q16) read 0.84-1.24x from one
process to the next, consistently within a process (spread under 3%). Divided by that factor, against CMB on p234:

| Kernel, ratio | sto | salt | n3 | water |
|---|---:|---:|---:|---:|
| precontract, p7 (C567) | 1.003 | 0.933 | 0.952 | 0.892 |
| sum-swap, p8 (C510 against C567) | 0.993 | 0.908 | 0.934 | 0.995 |
| `pol_mlp_tc4`, p5 (C567) | 0.965 | 1.003 | 0.998 | 0.925 |

- p5, p7 and p8 do not slow sto's kernels; the 1.2% that s4a lost on sto is not inside them. They stay on cc 8.0.

s5a, real time steps, absolute B step times in ms (b/a times A):

| Variant | sto | salt | n3 | water |
|---|---:|---:|---:|---:|
| CMB (p512) | 0.2069 | 0.1851 | 0.2008 | 0.2259 |
| N32 | 0.2054 | 0.1774 | 0.1973 | 0.2212 |
| ONE: one-pass rebuild (p12), 8 lanes | 0.2042 | 0.1741 | 0.1959 | 0.2184 |
| ONE16 | 0.2041 | 0.1724 | 0.1947 | 0.2166 |
| ONE32 | 0.2036 | 0.1720 | 0.1947 | 0.2173 |

- The one-pass rebuild with 16 or 32 lanes gains 0.9-3.0% over N32. Gates 11 / 11 and MD parity 8 / 8 pass for
  every variant. s5b (sto 20,480, water 23,328): ONE32 ties N32 (sto 0.876 / 0.876; water 0.929 / 0.930 on the
  clean blocks). p15 makes it the default for ILMLIP students on cc 8.0 (with p14's 32 lanes).

### Water Langevin blocks that blow up (found in s4b / s5, all libraries)

Some sustained Langevin blocks of water (5,184 and 23,328 atoms, 0.5 fs) ran 1.1-19x slower than the run's other
blocks, on the unpatched library as on the patched ones. On the 5060 Ti (diagnostic, p515 library) one of six 2 ps
blocks from the bench's start state ended at 2e13 K: 1,735 rebuilds, 1,577 of them finished on the host, 11,039 graph
captures. The slow blocks are trajectories that blow up, not a slow path of the engine.

Rate and cause (5060 Ti, 20 blocks of 2 ps per variant from the bench's start state, blown = above 3x the target
temperature):

| Variant | blown | onsets (step) |
|---|---:|---|
| default | 2 / 20 | 2800, 3400 |
| FP64 forces (`LOUP_ILMLIP_F64_FORCES=1`) | 2 / 20 | 400, 2600 |
| dt 0.25 fs (same 2 ps) | 2 / 20 | 5200, 6000 |
| host rebuilds (`LOUP_MD_REBUILD=host`) | 2 / 20 | 400, 4000 |

- Within 100 fs a block goes from 300 K to 1e6-1e11 K; the pairs then sit at 0.06-0.35 A (H...H, O...H). FP64 forces
  and the host rebuild blow up in the same block on the same pair (H2378-H4865) before their trajectories part.
- The student's energy has deep wells at short range: two rigid waters, H...H +219 eV at 0.6 A then -1,964 eV at
  0.5 A and -14,620 eV at 0.3 A; O...H -59 eV at 1.25 A. The ZBL switch acts only below
  `rs = 0.65 (r_cov,i + r_cov,j)`: 0.40 A for H-H, 0.63 A for O-H. The PyTorch student in float64 gives the same
  energies to 0.02 eV, so this is the model, not the engine.
- For timing: the screens' water ratios use the NVE sustained blocks and the classic Langevin window, which no
  blown block entered; the Langevin sustained blocks of water are not used.

### The per-step kernels under ncu (prof4, A100, free clocks, library p513 with CMB)

Water, 5,184 atoms, one force pass (us; FMA = FP32 pipe use; waves at the kernel's own CTA limit):

| Kernel | us | SM % | FMA % | occupancy (theor.) | regs | CTAs, waves |
|---|---:|---:|---:|---:|---:|---|
| `pol_bwd_q16_c2` | 39.1 | 66 | 73 | 26 (37.5) | 80 | 648, 1.0 |
| precontract (L1 backward) | 31.7 | 35 | 41 | 29 (37.5) | 80 | 648, 1.0 |
| `pol_fwd_q16_c2` | 20.1 | 52 | 60 | 29 (37.5) | 77 | 648, 1.0 |
| `compact_active_ilmlip_f32_dual` | 16.8 | 22 | | 63 (75) | 40 | 1,296, 1.0 |
| sum-swap16 (L1 forward) | 15.6 | 54 | 57 | 29 (50) | 63 | 648, 0.8 |
| `pol_mlp_tc4` | 12.5 | 23 | | 16 (25) | 122 | 324, 0.8 |
| `node_bwd_lf2` | 11.5 | 45 | | 28 (75) | 40 | 648, 0.5 |
| `heads_bwd` | 9.4 | 30 | | 34 (62.5) | 48 | 648, 0.6 |
| `hgemm2f_row` (x2) | 8.8 | 22 | | 9 (19) | 150 | 162, 0.5 |
| `node_fwd_lf2` | 8.5 | 43 | | 29 (62.5) | 47 | 648, 0.6 |
| `heads_fwd` | 7.8 | 35 | | 32 (56) | 56 | 648, 0.7 |

- The four edge kernels take 107 of about 190 us. Their grids hold 6 CTAs of 8 atoms per SM, all resident at once,
  so the warps per SM cannot rise without more lanes per atom.
- `pol_bwd_q16_c2` is close to its FP32 limit: 221 of the 282 instructions of its edge loop (`sm_80` SASS) are
  FP32, 88 of them the radial contraction (W g and W dg, NB2 = 8, five slots per channel). Only fewer FP32
  instructions would speed it up, for example the radial contraction on tensor cores (see "Next" below).
- The precontract kernel waits on loads: a third of its samples are in Phase 1 (one global weight load per FMA),
  a third in the edge loop (gathers, then three force atomics per edge), and about 14% at the end-of-row warp sync,
  where the warp's first atom waits for its second.
- prof4pf (p13 mode 2): the single-list compaction gets faster (sto 7.7 to 6.6 us) and the dual list slower
  (water 16.8 to 20.0 us, occupancy 63 to 48%).

### Screen s6 (A100; A = unpatched library, B = p513 = p5-p13, or p514 = p5-p14)

| Variant, b/a | sto | salt | n3 | water |
|---|---:|---:|---:|---:|
| s6a, dt 1e-4: CMB | 0.946 | 0.922 | 0.950 | 0.929 |
| PF1 (`LOUP_COMPACT_PF=1`) | 0.945 | 0.923 | 0.951 | 0.940 |
| PF2 (`LOUP_COMPACT_PF=2`) | 0.971 | 0.928 | 0.959 | 0.960 |
| s6b, real dt: N32 | 0.936 | 0.899 | 0.938 | 0.916 |
| N32PF2 | 0.954 | 0.904 | 0.943 | 0.942 |
| s6c, real dt: DEF (p514, no variables) | 0.935 | 0.899 | 0.937 | 0.916 |
| ENV (p514, the same switches set) | 0.938 | 0.902 | 0.938 | 0.914 |

- p13 is REJECTED in both modes: the step gets slower although the single-list kernel itself is faster. It was off
  unless asked for; the integration tree can drop it.
- p14's defaults match the switches set by hand (within 0.3%) and read as N32. Gates 11 / 11 and MD parity 8 / 8
  pass for every variant.

### p16: the integrator kernels' launch shape (cc 8.0)

At 256 threads a 5,000-atom system fills 21 of the A100's 108 SMs in the per-atom integrator kernels of the MD loop
(NVE first half, mid step and second half, Langevin second half; about 6-7 us per step for the mid step). They are
one thread per atom with warp-level reductions only, so p16 launches them at 64 threads for the ILMLIP students on
cc 8.0 (`LOUP_NVE_BLK=32|64|128|256` forces a size on any GPU; the step-at-a-time path keeps 256).

- `sm_120` objects are identical function by function; `tests/gpu/test_engine.py` (the three rebuild paths and the
  MD loop) passes 35 / 35 with the size forced to 64 and to 32 on the 5060 Ti.
- Screen s7 times it, together with the layer-1 edge kernels at 32 lanes per atom for the LMAX 2 students
  (`LOUP_ILMLIP_PRE_SW16=0`, `LOUP_ILMLIP_L1_SW16=0`), which no screen had timed on the A100.

### Screen s7 (A100; A = unpatched library, B = p516 = p5-p16, no environment unless named)

| Variant, b/a | sto | salt | n3 | water |
|---|---:|---:|---:|---:|
| s7a, dt 1e-4: DEF (p16: integrator kernels at 64 threads) | 0.946 | 0.922 | 0.947 | 0.929 |
| B256 (`LOUP_NVE_BLK=256`, the launch before p16) | 0.947 | 0.925 | 0.950 | 0.929 |
| B32 (`LOUP_NVE_BLK=32`) | 0.945 | 0.920 | 0.948 | 0.928 |
| PRE32 (`LOUP_ILMLIP_PRE_SW16=0`: precontract at 32 lanes) | 0.946 | 0.922 | 0.947 | 0.922 |
| L132 (`LOUP_ILMLIP_L1_SW16=0`: both layer-1 kernels at 32 lanes) | 0.946 | 0.922 | 0.949 | 0.944 |
| s7b, real dt: DEF | 0.927 | 0.869 | 0.918 | 0.920 * |
| B256 | 0.933 | 0.869 | 0.923 | 0.897 |

\* One B run of water's DEF had a 1.815 ms sustained block among blocks of 0.217 ms. Every run had the same rebuild
count and temperature, so this was a host or VM hiccup; the block medians tie (0.2169 / 0.2169 ms).

- p16 stays the cc 8.0 default: it gains 0-0.6% and never loses. 32 threads reads the same as 64 within noise.
- PRE32 gains 0.75% on water; the LMAX 3 students already run 32 lanes. With both kernels at 32 lanes water loses,
  because the forward sum-swap at 32 lanes takes 1.27x its 16-lane time (kernel sums), while the precontract takes
  0.926x. p20 makes the 32-lane precontract the cc 8.0 default for the LMAX 2 students and keeps the forward kernel
  at 16 lanes.
- Gates 11 / 11 and MD parity 8 / 8 for every variant.

### p17 / p18: the precontract kernel's prologue and Phase 1b (cc 8.0 / 9.0)

Both are compiled for cc 8.0 / 9.0 only (`LOUP_ON_BIG`); the `sm_120` objects are identical function by function.

- p17 moves the empty-row exit (`if (eb >= ee) return;`) from right after the row offsets' loads to after Phase 1.
  Under ncu (prof4, sto) 12.8% of the kernel's stall samples sat at that branch, because every Phase 1 load waited
  for the row offsets. The first edge's vector and sender species are now loaded during Phase 1 and reused in the
  edge loop's first pass. An empty row writes nothing in either place, so the results do not change.
- p18 reads Phase 1b's scratch rows four channels at a time: one LDS.128 per m replaces an LEA, a predicated LDS.32
  and an FFMA per channel. It needs every channel count to be a multiple of 4 and a 16-byte aligned scratch, checked
  at run time; all four students qualify. Each accumulator adds the same operands in the same order, so the results
  are bit-identical.
- `sm_80` resources: the students' instances keep 80 registers and no stack. Some opt-in forms gain 8-24 bytes of
  stack with p17: FP64 forces, `LMAX 3` at 16 lanes, and the stress forms of those.
- Screen s8 times them (libraries p517 = p5-p17 and p518 = p5-p18, against p516). It also compares forces, energies
  and stresses on the gate frames. On the GPU the float atomics make two runs of one library differ by about 1e-6
  relative (5060 Ti, water), so the comparison checks that p517 and p518 stay within that floor; it cannot show bit
  identity.

### Screen s8 (A100; A = p516 = p5-p16, B = p518 = p5-p18, P17 = p517 = p5-p17, no environment)

| System | P17 sustained | P18 sustained | P18 real dt | precontract kernel P17 / P18 (clock-normalised) |
|---|---:|---:|---:|---:|
| n3 4,320 | 0.998 | 0.995 | 0.997 | 0.989 / 0.943 |
| salt 3,888 | 0.998 | 1.015 | 1.012 | 0.988 / 1.136 |
| sto 5,000 | 1.001 | 1.000 | 0.999 | 0.991 / 0.997 |
| water 5,184 | 1.003 | 1.011 | 1.010 | 1.010 / 1.165 |

- p17 is a tie and p18 loses on salt and water: both rejected and reverted in the dev tree (p21). Gate frames: p517
  and p518 differ from p516 by no more than p516 from itself (worst relative 2.6e-7 against 2.0e-7). Gates 11 / 11,
  MD 8 / 8 everywhere.
- p19 (sum-swap in runs of equal sender species) passed the 5060 Ti test of the A100 forms (`sm_120` library built
  with `-DLOUP_ON_BIG=1`): gates 11 / 11, MD 8 / 8, gate-frame forces at the run-to-run floor. Library p521 = p5-p16
  + p19 + p20 (LMAX 2 precontract at 32 lanes on cc 8.0) is screened in s10.

### Screen s10 (A100; A = p516, B = p521 = p5-p16 + p19 + p20, no environment unless named)

| System | sustained, dt 1e-4 | real dt | sum-swap kernel (clock-normalised) | precontract kernel |
|---|---:|---:|---:|---:|
| n3 4,320 | 0.996 | 0.998 | 0.958 | 0.993 |
| salt 3,888 | 0.992 | 0.993 | 0.921 | 1.002 |
| sto 5,000 | 0.999 | 1.000 | 0.974 | 0.995 |
| water 5,184 | 0.990 | 0.989 | 0.951 | 0.919 |
| water, precontract at 16 (`LOUP_ILMLIP_PRE_SW16=1`: p19 alone) | 0.997 | | 0.959 | 0.998 |

- p19 (sum-swap in runs) and p20 (water's precontract at 32 lanes on cc 8.0) are adopted (A100 only; p19 is also
  compiled for cc 9.0, not timed there). Gates 11 / 11, MD 8 / 8. Gate frames: worst relative difference 4.0e-7
  against p516's own 2.0e-7 (float atomics).
- The first kernel-sum table of s10 read p521s16's file for p521 on three systems (ksum.sh matched files by prefix);
  the table above is from the exact files, and ksum.sh / ksum2.sh now match exactly. No earlier table had two
  variant names where one is a prefix of the other.

### Screen s9: large cells (A100; A = unpatched library, B = p516, no environment)

Microseconds per atom-step, sustained, NVE (Langevin within 0.0002 everywhere); `b/a` is the patches' gain:

| System | ~20K | ~80K | ~320K | ~1.3M | b/a at ~320K |
|---|---:|---:|---:|---:|---:|
| sto, dt 1e-4 | 0.0282 | 0.0262 | **0.0254** | 0.0255 | 0.874 |
| salt, dt 1e-4 | 0.0269 | 0.0245 | **0.0239** | 0.0240 | 0.875 |
| n3, dt 1e-4 | 0.0297 | 0.0269 | **0.0262** | 0.0265 | 0.889 |
| water, dt 1e-4 | 0.0313 | 0.0278 | **0.0268** | 0.0269 | 0.923 |
| sto, 1.0 fs (100-step window) | | | 0.0282 | 0.0283 | 0.880 |
| salt, 1.0 fs (100-step window) | | | 0.0286 | 0.0282 | 0.890 |
| n3, 0.5 fs (100-step window) | | | 0.0301 | 0.0303 | 0.895 |
| water, 0.5 fs (100-step window) | | | 0.0322 | (blew up) | 0.922 |

Sizes: sto 20,480 / 78,125 / 320,000 / 1,310,720; salt 21,600 / 84,672 / 313,632 / 1,259,712; n3 19,200 / 82,320 /
319,440 / 1,321,920; water 17,496 / 81,000 / 331,776 / 1,314,144.

- Against the v41 5060 Ti bench at 5,000 atoms (NVE, dt 1e-4: sto 0.0462, salt 0.0451, n3 0.0464, water 0.0464 us),
  the A100 at ~320K atoms is 1.82x (sto), 1.89x (salt), 1.77x (n3) and 1.73x (water) faster per atom-step; at the
  bench's own ~5K atoms it is 1.13-1.22x.
- Per atom, both kinds of step are flat from ~320K atoms on. The real-dt rows are the 100-step windows. The
  sustained blocks first read 0.0273 / 0.0290 (sto, ~320K / ~1.3M) and looked like a rebuild that costs twice as
  much per atom at ~1.3M, but they are an artefact of the block lengths. The bench sizes a block to 2 s (230 steps
  at ~320K, 52 at ~1.3M), and each block starts from `set_state`, with a fixed cost per call. A fit of the 100-step
  window against the blocks gives about 50 ms per call at ~320K and 100 ms at ~1.3M at the real dt, and 8 / 33 ms
  at dt 1e-4. A trajectory that does not reset its state between calls does not pay it.
- s11 (nsys kernel sums, p521) shows the same: sto at 1.0 fs is 28.4 ns of kernels per atom-step at 320K atoms
  and 28.7 at 1.31M. The neighbour kernels grow a little (fill 0.43 -> 0.48, count 0.16 -> 0.19 ns per atom-step)
  and the force kernels stay within 2%. Against dt 1e-4 (25.6 ns), the real dt costs 2.8 ns per atom-step. About
  0.8 of that is the rebuild's kernels; the rest is the force kernels on the moving state (sum-swap 4.37 -> 4.76,
  node backward 2.43 -> 2.77 ns).
- Water at ~1.3M atoms and 0.5 fs rebuilt 53 times in its first 100 timed steps (86 ms per step), against 8 at
  ~332K. The run had blown up: its temperature at the end of the window was 2.6e8-7.8e8 K. s13 below traces it to
  an intermolecular O...H pair falling into the student's short-range hole within 50 steps. The rebuilds of the
  healthy systems are 4-10 per 100 steps at both sizes.

### Screen s12 (A100; the integration tree's library int1 = 481ab42 + p1-p16 + p19 + p20)

int1 against p521 (the same patches on efdf7c2), b/a, rebuild-free:

| System | NVE | sustained NVE | Langevin |
|---|---:|---:|---:|
| n3 4,320 | 1.000 | 0.999 | 1.000 |
| salt 3,888 | 1.000 | 1.000 | 1.000 |
| sto 5,000 | 0.985 | 1.000 | 1.000 |
| water 5,184 | 0.999 | 1.000 | 1.000 |

int1 against the unpatched library (base80 = efdf7c2), the cumulative gain on the A100 at ~5K atoms:

| System | NVE dt 1e-4 | sustained | Langevin | NVE real dt | sustained | Langevin |
|---|---:|---:|---:|---:|---:|---:|
| n3 4,320 (0.5 fs) | 0.944 | 0.944 | 0.948 | 0.924 | 0.915 | 0.922 |
| salt 3,888 (1.0 fs) | 0.915 | 0.914 | 0.919 | 0.870 | 0.865 | 0.881 |
| sto 5,000 (1.0 fs) | 0.932 | 0.946 | 0.947 | 0.929 | 0.929 | 0.933 |
| water 5,184 (0.5 fs) | 0.920 | 0.920 | 0.921 | 0.894 | 0.886 | 0.899 |

- int1 ties p521, as it should. Against p521 its forces differ within the float-atomics floor (worst relative
  2.28e-07, the same as p521 against itself in a second process). Gates 11 / 11 and MD 8 / 8 pass in both screens.

### s13: water at 1.31M atoms, and device memory against N (A100-SXM4-40GB, library int1)

Water, 1,314,144 atoms, NVE at 0.5 fs from the bench's start state (Maxwell-Boltzmann 300 K, seed 42), closest
intermolecular pairs after every 10 steps:

| Step | T (K) | rebuilds | O...H | O...O | H...H |
|---:|---:|---:|---:|---:|---:|
| 10 | 301 | 0 | 1.446 | - | 1.551 |
| 30 | 303 | 1 | 1.170 | 2.384 | 1.500 |
| 40 | 298 | 1 | 1.059 | 2.172 | 1.530 |
| 50 | 295 | 1 | 0.965 | 1.775 | 1.546 |
| 60 | 185,864 | 9 | 0.441 | 1.664 | 0.563 |
| 80 | 4.7e6 | 10 | 0.307 | 0.276 | 0.195 |

- The training data's closest intermolecular O...H is 1.419 A, and the student has a well there (-59 eV at 1.25 A
  for two rigid waters, where the teacher gives +0.8 eV). With 438,048 molecules, one H-bond reaches it within
  30 steps; the pair then falls in, and at step 60 the cell is at 186,000 K. The 53 rebuilds of s9 are this collapse.
  At 5,184 atoms the same holes blow up about one 2 ps block in ten (above).

Device memory, NVML `memory.used` peak during the bench's speed command at the real time step (10 + 20 steps NVE,
then Langevin), after an idle card:

| Student | N | used (MiB) | at 5.2M atoms |
|---|---:|---:|---|
| water | 1,314,144 | 34,676 | refused at the model's rows (7,594 MB asked, 6,499 free) |
| sto | 1,310,720 | 22,418 | refused (7,310 MB asked, 5,689 free) |
| salt | 1,329,696 | 18,682 | refused (322 MB asked, 211 free) |
| n3 | 1,321,920 | 19,756 | refused (1,929 MB asked, 45 free) |

- Water's set-up at 1.31M: about 1.45 GB is in use before the system (context, bundle, plans), the per-atom rows of
  the model take 11.8 GB, and the lists and edges another 22.0 GB. Water needs about twice the memory per atom of
  the other students (26.5 against 13.6-16.8 KB). It has more edges: about 126 neighbours per atom within the list
  radius (second cutoff 5.8 A plus the skin of 0.9 A, at 0.100 atoms per A^3), against 59 for sto (4.6 A, 0.084)
  and 37 for salt (6.2 A, 0.025).
- The ILMLIP students run as whole systems only (the tiled mode needs a generic-path bundle), so the card bounds
  the size. Linear in N from these rungs: about 1.5M atoms of water, 2.4M of sto, 3.0M of salt and 2.8M of n3 on
  the 40 GB A100, and about twice that on an 80 GB card. A finer ladder near each limit is queued (wvram).

### wtrain: a water student without the short-range holes (A100-SXM4-40GB, library int1, 28 November)

Teacher MACE-OFF24-medium. Labels: per-atom energies on the 300 training frames, plus 240 training and 48 test
frames with three close contacts each (intermolecular H-H 0.65-1.50 A, O-H 0.74-1.45, O-O 1.81-2.39; intramolecular
H-H 1.00-1.30, O-H 0.72-0.87), from a rigid rotation and translation of one molecule about its contact atom. No frame
was rejected (teacher dE below -0.5 eV or Fmax above 80 eV/A). The contact frames are left out of E0 and the force
and molecular scales. Three students on the deployed recipe (seed 21, 600 epochs, about 20 minutes side by side):

| Student | ZBL radii H-H / O-H / O-O (A), switch | contact weight |
|---|---|---:|
| zA | 1.1 / 0.8 / 2.0, 2 eV | 0.3 |
| zB | 1.1 / 0.8 / 2.0, 2 eV | 0.7 |
| zC | 0.403 / 0.631 / 0.858 (deployed), 10 eV | 0.3 |

All the new radii are below the data's closest pairs (H-H 1.284, O-H 0.858, O-O 2.361 A), so ZBL stays off in normal MD.

Engine accuracy (E RMSE meV/atom, F RMSE meV/A; contact dE: student minus teacher energy of a contact frame relative
to its base frame, eV):

| Student | valid E / F | teacher-test E / F | close-test F (Fmax err) | contact dE RMSE (min, max) |
|---|---:|---:|---:|---:|
| deployed | 0.154 / 21.0 | 0.106 / 21.1 | 2,753 (200.5) | 13.27 (-57.1, +3.5) |
| zA | 0.217 / 26.1 | 0.150 / 26.2 | 77.8 (7.0) | 0.118 (-0.44, +0.23) |
| zB | 0.184 / 27.3 | 0.138 / 27.5 | 71.9 (4.2) | 0.168 (-0.31, +0.68) |
| zC | 0.226 / 25.9 | 0.147 / 26.1 | 74.1 (4.3) | 0.144 (-0.36, +0.32) |

Two rigid waters, energy relative to far (eV):

| Pair, d (A) | teacher | deployed | zA | zB | zC |
|---|---:|---:|---:|---:|---:|
| H-H 0.40 | -40.4 | -4,168 | 11.4 | 11.4 | -234.3 |
| H-H 0.50 | 4.0 | -2,585 | 7.2 | 7.2 | 5.9 |
| H-H 0.55 | 5.2 | -184.0 | 5.8 | 5.8 | 5.9 |
| O-H 0.60 | 9.1 | -518.8 | 8.9 | 9.3 | -20.5 |
| O-H 1.25 | 0.79 | -0.94 | 0.76 | 0.70 | 0.77 |
| O-O 1.20 | 6.4 | 28.6 | 5.2 | 5.1 | -34.1 |
| O-O 1.40 | 5.3 | 27.1 | 0.8 | -3.1 | 5.2 |

Stability and speed (engine, int1):

| Test | deployed | zA | zB | zC |
|---|---|---|---|---|
| 100 Langevin blocks of 2 ps, 5,184 atoms, 300 K, 0.5 fs: blown | 11 | 0 | 0 | 0 |
| 1.31M atoms, 4,000 steps NVE then 4,000 Langevin | 1e12 K within 200 steps | 298.7 / 298.5 K | 298.7 / 299.0 K | 298.7 / 298.8 K |
| 1.31M atoms, step (100-step window, skin 0.9) | 86.8 ms, 53 rebuilds | 40.9 ms, 8 | 40.9 ms, 8 | - |
| 5,184 atoms, step | 0.260 ms | 0.260 ms | 0.260 ms | - |

- The data, not the radii, closes the holes in the sampled range: zC with the deployed ZBL is as stable in these runs,
  but keeps deep wells below the data (H-H -234 eV at 0.40 A, O-O -34 eV at 1.20 A, O-H -20.5 eV at 0.60 A). zA is
  positive in every scan point; zB dips below zero at O-O 1.40 A. zA is the pick.
- The fix costs accuracy on normal water: F RMSE 21.0 -> 26.1 meV/A (+24%), E 0.154 -> 0.217 meV/atom on valid. zC
  pays the same, so the cost is the contact frames' share of the fit, not the radii. A lower contact weight, more
  epochs or a wider model are the levers; not tried.
- Engine against the float64 torch student on 8 contact frames: dF max 7.0e-5 eV/A (zA), 2.5e-3 (deployed).
- Water at 1.31M atoms now runs at 29.9-31.1 ns per atom-step, against 66.1 for the blown-up deployed student.

### wtrain2: winning back the accuracy (A100-SXM4-40GB, library int1, 29 November)

zA's labels and ZBL radii (1.1 / 0.8 / 2.0 A, 2 eV switch), seed 21. The weight of the contact frames and the epochs
vary (`wjob2.sh`):

| Student | contact weight | epochs |
|---|---:|---:|
| zA (round 1) | 0.3 | 600 |
| zD | 0.1 | 600 |
| zE | 0.1 | 1,200 |
| zF | 0.3 | 1,200 |
| zG | 0.03 | 1,200 |

Engine accuracy (E RMSE meV/atom, F RMSE meV/A, Fmax err eV/A; contact dE as in wtrain, eV):

| Student | valid E / F (Fmax err) | teacher-test E / F | close-test F (Fmax err) | contact dE RMSE (min, max) |
|---|---:|---:|---:|---:|
| deployed | 0.154 / 21.0 (0.207) | 0.106 / 21.1 | 2,753 (200.5) | 13.27 (-57.1, +3.5) |
| zA | 0.217 / 26.1 (0.232) | 0.150 / 26.2 | 77.8 (7.0) | 0.118 (-0.44, +0.23) |
| zD | 0.169 / 24.4 (0.157) | 0.119 / 24.4 | 73.4 (4.4) | 0.131 (-0.34, +0.43) |
| zE | 0.173 / 24.3 (0.167) | 0.121 / 24.5 | 69.0 (3.7) | 0.141 (-0.42, +0.29) |
| zF | 0.189 / 25.7 (0.177) | 0.133 / 25.8 | 69.7 (2.8) | 0.162 (-0.56, +0.26) |
| zG | 0.174 / 23.0 (0.150) | 0.129 / 23.1 | 72.9 (3.5) | 0.183 (-0.47, +0.26) |

Two rigid waters, energy relative to far (eV):

| Pair, d (A) | teacher | deployed | zA | zD | zE | zF | zG |
|---|---:|---:|---:|---:|---:|---:|---:|
| H-H 0.30 | -173.8 | -9,087 | 19.1 | 19.3 | 19.2 | 19.3 | 19.2 |
| H-H 0.50 | 4.0 | -2,585 | 7.2 | 7.4 | 7.2 | 7.3 | 7.3 |
| O-H 0.60 | 9.1 | -518.8 | 8.9 | 9.6 | 9.7 | 8.9 | 9.3 |
| O-H 1.25 | 0.79 | -0.94 | 0.76 | 0.77 | 0.79 | 0.75 | 0.78 |
| O-O 1.20 | 6.4 | 28.6 | 5.2 | 5.3 | 6.2 | 5.5 | 7.2 |
| O-O 1.40 | 5.3 | 27.1 | 0.8 | 1.1 | -2.8 | 1.3 | 1.5 |
| O-O 1.60 | 5.1 | 12.2 | 4.9 | 5.1 | 4.6 | 4.9 | -2.0 |

Stability: all four ran 100 of 100 Langevin blocks of 2 ps at 5,184 atoms without a blow-up, and 1.31M atoms for
4,000 steps of NVE and then 4,000 of Langevin (T at the end 298.2-299.6 K; closest pairs H-H 1.49, O-H 1.35, O-O
2.35 A; 39-40 ms per step, 17 rebuilds per 200 steps at skin 0.9).

- A lower contact weight wins back part of the accuracy: F RMSE on valid 24.4 at 0.1 (zD) and 23.0 at 0.03 with
  1,200 epochs (zG), against 26.1 for zA and 21.0 for the deployed student. More epochs help at 0.3 (zF 25.7) and not
  at 0.1 (zE 24.3).
- zG's largest force error on valid (0.150 eV/A) is below the deployed student's (0.207), and its energy error is
  0.174 against 0.154 meV/atom.
- zD keeps every scan point positive, as zA does. zE dips to -2.8 eV at O-O 1.40 A and zG to -2.0 eV at O-O 1.60 A
  (teacher +5.3 and +5.1). Two oxygens that close are far below the data's closest O-O (2.36 A) and were not reached
  in any run (closest 2.35 A at 1.31M atoms).
- None of them matches the deployed student on normal water, so the owner's rule ("if it's better") does not decide
  it alone. zD (no dip anywhere, F +16%) and zG (F +9%, one shallow O-O dip) were the candidates. zG's dip lies
  behind a barrier: its O-O scan rises to +1.9 eV at 1.8 A before it falls to -2.0 at 1.6 A (teacher +2.9 and +5.1).
  The bundles: WSL `~/loup_dc/water_students_20261129/`.
- Adopted (the owner, 29 November: "do the zG then"; `PLAN.md` O48): `~/loup-s-phase1/final_fast50/water_final.loup`
  / `.pt` are zG's files (SHA-256 `47fa61a8...` / `9da4f519...`, also there as `water_zG`); the previous ones and
  their sums are in `backup_20261129_water_final/`, and `water_final_HISTORY.txt` says what changed. The screens'
  copy in `stage/students/` keeps the previous student, so the H100 screen stays comparable with the A100 ones.

### wtrain3: zG's recipe as `loupgym distill` options (RTX 4000 Ada, `sm_89`, murphy + leeloo, 29 November)

Branch `distill-contact` (`d9e1191`): `--contact-frames`, `--contact-weight`, `--contact-sites`, `--contact-range`,
`--zbl-switch`, `--zbl-radii` (`docs/loupgym/distill.md`, "Short range"). A stability screen, so no step times. Colab
answered "Service Unavailable" to seven A100 requests, so it ran on the workstations, every GPU step under
`gpu_guard.py` (run folder `/mnt/homes/zwingel/loupmd_dc_screen`, the 0.0.4 wheel with the branch's `loupgym` over
it; results in WSL `~/loup_dc/distill_contact_screen/results_ws/wscreen/`).

- Two `auto_distill` arms, quick budget, MACE-OFF24-medium, 1,200 epochs, md_data = water train + valid +
  teacher-test (390 frames, split 293 / 58 / 39 by `auto_distill`): `dc_contact` with 240 contact frames, weight
  0.03, switch 2 eV and the data radii (1.0916 / 0.7398 / 2.0065 A); `dc_control` with the defaults, trained on the
  contact arm's winner (`c=(2,2,0)` `t=[16,16,16]` `nb=(8,8)` `r=(3.7,5.8)`, readout 1 x 64) with the same split.
- Contact frames: 240 training (+48 test), no rejection, teacher dE against the base frames 0.59-25.2 eV (median
  9.6). Site ranges, A: inter H-H 0.67-1.49, inter O-H 0.67-1.44, inter O-O 1.85-2.40, bond O-H 0.73-0.89, angle H-H
  1.02-1.31.
- Both passed the gate and the MD parity check; `auto_distill`'s test F 24.53 (contact) and 21.09 (control) meV/A.

Blocks (100 x 2 ps Langevin, 300 K, 0.5 fs, 5,184 atoms; `blocks.py`, blown = T above 900 K):

| Student | blown | onsets (steps) | T of the others (K) |
|---|---:|---|---|
| dc_contact | 0 | - | 296-302 |
| zG (`water_zG`) | 0 | - | 296-303 |
| dc_control | 10 | 400-3,400 | 294-302 |
| deployed (the old `water_final`) | 13 | 600-3,800 | 295-302 |

Engine accuracy (as in wtrain2; dc_* valid and teacher-test frames were in `auto_distill`'s pool, so compare the two
dc_* students with each other only):

| Student | valid E / F (Fmax err) | teacher-test E / F | close-test F (Fmax err) | contact dE RMSE (min, max) |
|---|---:|---:|---:|---:|
| dc_contact | 0.150 / 24.6 (0.157) | 0.131 / 24.7 | 81.2 (4.9) | 0.160 (-0.38, +0.47) |
| dc_control | 0.165 / 20.6 (0.133) | 0.106 / 20.7 | 18,778 (2,312) | 25.75 (-28.1, +140.0) |

Engine against the float64 student on the close frames: dF max 3.1e-5 eV/A (dc_contact), 0.012 (dc_control).

Two rigid waters, energy relative to far (eV):

| Pair, d (A) | teacher | zG | dc_contact | dc_control |
|---|---:|---:|---:|---:|
| H-H 0.30 | -173.8 | 19.2 | 19.4 | -4,084 |
| H-H 0.50 | 4.0 | 7.3 | 7.5 | -562 |
| O-H 0.60 | 9.1 | 9.3 | 6.3 | 250 |
| O-H 0.70 | 7.8 | 6.8 | 7.9 | -23.4 |
| O-O 1.00 | 8.1 | 20.3 | 17.1 | -54.1 |
| O-O 1.40 | 5.3 | 1.5 | -4.7 | -10.3 |
| O-O 1.50 | 5.4 | 0.95 | -10.1 | -21.8 |
| O-O 1.60 | 5.1 | -2.0 | 2.0 | -8.1 |
| O-O 1.70 | 4.2 | -0.2 | 3.9 | 0.0 |
| O-O 1.80 | 2.9 | 1.9 | 2.6 | 2.8 |

- The options reproduce zG's stability: 0 of 100 blocks, where the same architecture and frames with the defaults
  blew 10.
- They cost accuracy on normal water: valid F 24.6 against 20.6 meV/A (+19%), more than zG's 23.0 against 21.0
  (+9%), whose hand-made frames, labels and seed (21) differed.
- dc_contact keeps an O-O dip of -10.1 eV at 1.5 A behind +3.9 eV at 1.7 A, below the 1.85 A where its O-O contacts
  end (zG's hand-made ones ended at 1.80). No block fell into it (none blew up; closest pairs were not recorded);
  `--contact-range inter:O-O=1.4:2.4` is the untested remedy.

### The neighbour list at 1.31M atoms of water (zA, zB, zC; 400-step windows, 0.5 fs, NVE / Langevin)

| Skin (A) | 0.5 | 0.7 | 0.9 | 1.1 | 1.3 |
|---|---:|---:|---:|---:|---:|
| step (ms) | 41.27 | 39.95 | 39.36 | 39.19 | 39.00 |
| rebuilds / 400 steps | 64 | 45 | 35 | 28 | 23 |

- The 53 rebuilds per 100 steps were the blow-up: a healthy student rebuilds 8-9 times per 100 steps at skin 0.9.
- One rebuild costs about 28 ms at this size (s13), so at skin 0.9 the rebuilds are about 2.4 ms of the 39.4 ms step
  (6%). A larger skin saves 0.4% (1.1 A) or 0.9% (1.3 A) of the step and costs list memory: the list radius goes
  from 6.7 to 7.1 A at 1.3, about 19% more pairs, against water's memory limit below. Skin 0.9 stays the default.

### wvram: device memory near each limit (A100-SXM4-40GB, whole systems)

| Student | largest N that ran | NVML peak (MiB) | step NVE (ms) | next rung |
|---|---:|---:|---:|---|
| water zA | 1,533,168 | 40,302 | 49.7 (32.4 ns / atom-step) | 1.65M target: `loup_set_state` out of memory |
| sto | 2,372,760 | 40,198 | 68.1 (28.7) | 2.5M target: out of memory |
| salt | 2,742,336 | 37,914 | 86.8 (31.6) | 3.0M target: out of memory |
| n3 | 2,555,520 | 37,602 | 84.0 (32.9) | 2.8M target: out of memory |

- The limits on the 40 GB card: water 1.53-1.65M atoms, sto 2.37-2.5M, salt 2.74-3.0M, n3 2.56-2.8M, in line with
  s13's linear estimates. Every failure is `loup_set_state`'s allocation at the next rung.
- The slopes between the last two rungs that ran: water 26.9 KB per atom, sto 17.5, salt 14.0, n3 15.1. With
  another 40 GB, an 80 GB card would take about 3.1M (water), 4.7M (sto), 5.7M (salt) and 5.3M (n3) atoms; not
  measured.
- The first run of this ladder failed for sto, salt and n3 at `loup_create` (their bundles were not in the job);
  the second ran on a new A100 VM (dc-a100-s5, about 19:45 after two "Service Unavailable" answers).

### Where the per-step kernels stall, per instruction (prof5, A100, ncu source pages, library of the p516 era)

- **Per-step compaction** (water, 5,184 atoms): 16.7 us, DRAM throughput 45%, L2 hit rate 59%, 85% of the stall
  samples long-scoreboard. It reads each list edge's reference vector with a streaming (evict-first) load, so every
  step reads the whole 10.4 MB list from DRAM again, although the list would fit in the 40 MB L2. This is p22 below.
- **Sum-swap** (sto): about 32% of the samples sit in the post-sum contraction with C1, whose stride `n_tot1` is
  only known at run time (two 64-bit address additions per load), and 12% in the reductions.
- **Dependent loads.** In water's sum-swap, the largest single stall (8.4% of the samples) is the address of
  `species[j]` waiting for the edge record, and the shared store of `z_j` waiting for `species[j]` is the third
  (3.2%). The polarisation kernels show the same chain: the pair index `z_i S + z_j` waits for `species[j]` in 4.8%
  (forward) and 2.3% (backward) of the samples. Carrying `z_j` in the edge record would remove that second load.
  The first wait, for the record itself, stays. Estimate: under 1% of water's step. It would touch the compaction
  and every kernel that decodes the packed sender.
- **Precontract** (water, the 16-lane instance): the divergent-shuffle slow path (`BRA.DIV`, `CALL` / `RET`) holds
  about a quarter of the samples (`BRA.DIV` 12.2%, the shuffle, return and move of the slow path 12.7%). On the A100 this instance no longer runs: p20 made the 32-lane form the cc 8.0 default.
  It still matters for the H100 and `sm_120`.

### p22: the compaction's reference vectors kept in L2 (branch p22 on int1, `LOUP_COMPACT_L2=1|2`)

- New copies of the two f32 compaction kernels that load each reference vector with `ld.global.nc.L1::no_allocate`
  (mode 1: L2 evict-normal) or with an L2 evict-last cache policy as well (mode 2). The engine takes them only when
  the variable asks and the list (`E_cap` x 16 B) fits in half the L2. Without the variable the library runs int1's
  kernels: the SASS of every int1 function in `neighbors.o` and `engine.o` is unchanged (39 + 44 functions,
  `sm_120`).
- The first form (p22) passed the policy into the load as an operand. ptxas kept it in two general registers across
  the loop: the `sm_80` dual packed kernel went from 40 to 48 registers with 8 B of stack, and the `sm_90` single
  unpacked kernel got 8 B of stack. That is the occupancy loss that sank p13's mode 2. p22b makes the policy inside
  the load's own asm block (a PTX-local register). Every mode-2 kernel now has the registers and stack of the kernel
  it copies, on `sm_80`, `sm_90` and `sm_120`. The SASS then moves the policy into a uniform register per load (two
  `R2UR`). The policy-free `.L2::evict_last` load qualifier exists only for 256-bit loads (ptxas refuses it for
  `.v4.f32` on cc 8.0 and 9.0).
- 5060 Ti, correctness only:
  - The bit-identity test (p13's test against the p22 launcher, dual / pack / skip x modes 1 and 2): 24 of 24 cases
    are byte-identical, for three seeds (about 700,000 edges each).
  - Gates and MD parity in both modes: 11 + 8 of 11 + 8.
  - 300-step trajectories in modes 1 and 2 differ from mode 0 by no more than two mode-0 runs differ from each
    other.
  - nsys: mode 2 runs `compact_active_ilmlip_f32_dual_l2_kernel<true, 2>` on water.
- Screen s14 on the A100 (`stage/s14_plan.txt`):
  - bitcmp of int1 and p22 with no variable set;
  - kernel sums at 5K atoms for int1, M1, M2 and M2P (mode 2 with 24 MB of persisting L2 set aside,
    `BENCH_PERSIST_L2_MB`);
  - ABBA on the bench step and at the real time steps.
- s14 results (dc-a100-s6, 20:57-21:18). Gates 11 / 11 and MD parity 8 / 8 in every mode. With no variable set,
  p22 against int1 is at the float-atomics floor (worst relative difference 5.4e-7, against 2.3e-7 between two int1
  runs).

| b/a (sustained) | sto | salt | n3 | water |
|---|---:|---:|---:|---:|
| OFF (p22 without the variable) | 1.000 | 1.000 | 1.000 | 1.000 |
| M1 (no L1 allocation) | 0.998 | 1.000 | 0.999 | 1.000 |
| M2 (L2 evict-last) | 1.018 | 1.012 | 0.999 | 1.014 |
| M2P (M2 + 24 MB persisting L2) | 1.118 | 1.093 | 1.077 | 1.122 |
| real dt: M2 | 1.021 | 1.013 | 1.000 | 1.030 |
| real dt: M2P | 1.119 | 1.087 | 1.073 | 1.121 |

- Kernel sums (s14k; share of each process's own total, since the per-process clock factor moves the totals):
  M2 makes the compaction itself shorter (water 7.6% -> 6.9% of the kernel time, sto 4.4% -> 3.3%). But the step
  gets slower: the evict-last list crowds the other kernels' data out of L2. With L2 set aside as persisting, every
  other kernel loses that part of the cache.
- p22 is REJECTED in all three modes (A100 only). The streaming load int1 uses is the right choice.

### p23 / p24 (cc 8.0 / 9.0 device code; `sm_120` SASS unchanged)

- **p23, the sum-swap contraction with C1 at a fixed column stride.** In sto's instance the contraction issues
  781 IADD3 for 400 LDG, two 64-bit address additions per load, because the k stride `n_tot1` is a run-time value.
  - A transposed, k-contiguous copy was considered and dropped. Lanes run over columns, so a k-contiguous layout
    would turn one coalesced 128-byte line per load into one line per lane: about 8x the L1 wavefronts.
  - p23 instead passes a copy of C1 with its columns padded to 160 floats, the largest `n_tot1` the sum-swap path
    takes (`n_l` <= 64 / 32 / 32 / 32). The NB loads of a column then share one base register with immediate
    offsets.
  - Values and FMA order are unchanged. The copy is a trailing kernel argument on every GPU, so host and device
    agree whatever code the device runs.
- **p24, the NVE / Langevin step kernels with every load first.** In the `sm_80` SASS of `nve_mid_step_skin_zero`
  each load follows a store (f32 flush, forces, velocity, position, one component after another): about ten
  dependent memory round trips per atom. That fits the kernel's 6-7 us per step at 5,000 atoms, for 1.3k cheap
  updates.
  - The p24 bodies (NVE first half, mid step, second half; Langevin mid step) issue all of an atom's loads before
    the skip flag and before the first store: 14-18 loads in one round.
  - The FP64 instructions are the same, by kind and count, in all four kernels (`sass_ops.py`).
  - `-DLOUP_INTEG_HOIST=1` forces it for a 5060 Ti test build.
- **p25, the precontract kernel's Phase 1b from a padded C1 copy.** In prof5 (sto, the 32-lane LMAX 3 instance),
  Phase 1 / 1b hold 57% of the kernel's stall samples and 54% of its executed instructions (about 860 per atom, against
  577 for the whole edge loop). Each C1 load of the p7 form costs a clamp (`IMNMX`), a multiply by the run-time column
  stride `S*NB` and a 64-bit address (`IMAD.WIDE`), and each gA read a clamped shared address.
  - p25 passes `C1q[S][64][32]`: column blocks at 0 / 24 / 40 / 56 (the p7 caps 24 / 16 / 16 / 8), rows `(zj, k)` at a
    stride of 32, zero elsewhere. An atom's 64 loads then share one base register with immediate offsets.
  - gA is read past each block's channels without the clamp. Those reads land in the next block, or in 16 zeroed
    floats after each warp's gA, and they meet the copy's zero padding. So they add +0 to sums that start at +0 (round
    to nearest never turns them into -0). The results are bit-identical and the real terms keep their FMA order.
  - The host passes the copy and the pad only on a cc 8.0 / 9.0 device and sizes the shared memory with the pad. On
    any other device the kernel keeps the p7 path. `-DLOUP_P25_ANYDEV=1` makes a 5060 Ti test build take the p25 path.
- p23 local checks (branch p23, commit 9399453):
  - `sm_120`: the 42 sum-swap kernels are SASS-identical to p22's (`sass_pair.py` pairs them by template arguments,
    since the extra parameter renames them).
  - `sm_80`, sto's instance `<3, 8, 3>`: 4,576 -> 3,280 instructions, IADD3 827 -> 212, LDG 416 -> 256, 80 registers,
    and the 24 B of stack gone. The other 32-lane instances look the same. On `sm_90`, `<3, 8, 3>` goes 4,560 ->
    3,344 and loses its 16 B of stack.
  - The 16-lane form (water on the A100, `<2, 2>`) gets 1,176 -> 1,208 instructions and 62 -> 64 registers, from
    LEA-based addressing in its per-atom part. If s15 shows water slower, that form keeps the old text.
  - Big-forms `sm_120` library (`-DLOUP_ON_BIG=1`) on the 5060 Ti: gates 11 / 11, MD parity 8 / 8. The gate-frame dumps
    against p22's big library differ by the same as two p22 runs (worst relative 1.36e-6 both ways).
- p24 local checks (branch p24 from p23):
  - `sm_120` integrator SASS: 28 of 28 functions identical. On `sm_80` / `sm_90`, only the four step kernels change.
  - `nve_mid_step` on `sm_80`: 17 loads before the first store instead of 1, with the same FP64 instructions by kind
    and count.
  - Big-forms `sm_120` library (`-DLOUP_ON_BIG=1 -DLOUP_INTEG_HOIST=1`): `tests/gpu/test_engine.py` 35 passed (the
    three rebuild paths and the MD loop), gates 11 / 11, MD parity 8 / 8.
  - 300-step trajectories have the same rebuild counts. Their force spreads lie inside those of same-library pairs
    (water NVE: 1.5e-4 to 3.2e-4 over nine pairs of p23 / p24 / p25 runs).
- p25 local checks (branch p25 from p24, commit 94f6311):
  - `sm_120`: the 88 precontract kernels are SASS-identical to p24's.
  - `sm_80` / `sm_90`: registers and stack unchanged (80 / 0 on `sm_80`, 96 / 0 for LMAX 3 on `sm_90`). The new path
    adds exactly the expected 64 / 56 loads and 208 / 152 FMAs (LMAX 3 / 2) beside the p7 one.
  - The p25 Phase 1b of sto's instance is about 550 instructions: 64 LDG with immediate offsets, 207 FFMA, 214 LDS and
    about 60 integer instructions. The p7 block it replaces is about 1,200, of which 55 are `IMNMX`, 220 `LEA`, 152
    `IMAD` and 130 `IADD3`.
  - Big-forms `sm_120` library with `-DLOUP_P25_ANYDEV=1` (the 5060 Ti takes the p25 path): gates 11 / 11, MD parity
    8 / 8. Gate-frame dumps are at the float-atomics floor: two p25 runs differ by 1.67e-6, two p24 runs by 1.24e-6,
    p25 against p24 by 1.30-1.62e-6. Trajectories are inside the same-library spread.
- Screen s15 (`stage/s15_plan.txt`; dc-a100-s7, A100-SXM4-40GB, 28 November evening). A = p22 with no variable (int1's
  code). Each variant library holds the ones before it.
  - Gates 11 / 11 and MD parity 8 / 8 with every library. Gate frames against p22 are at the float-atomics floor
    (worst relative 2.97e-7 / 2.77e-7 / 2.48e-7, against 2.23e-7 between two p22 runs).

| b/a | sto | salt | n3 | water |
|---|---:|---:|---:|---:|
| P23, sustained (dt 1e-4) | 0.963 | 0.992 | 0.989 | 0.997 |
| P24, sustained | 0.949 | 0.979 | 0.981 | 0.984 |
| P25, sustained | 0.944 | 0.961 | 0.966 | 0.976 |
| P25, real dt | 0.949 | 0.960 | 0.967 | 0.977 |

  - Kernel sums, clock-normalised against p22:
    - p23's sum-swap 0.937 / 0.936 / 0.948 / 1.006 (water's 16-lane form ties);
    - p24's `nve_mid_step_skin_zero` 0.59-0.69;
    - p25's precontract 0.903 / 0.875 / 0.887 / 0.931.
  - p23, p24 and p25 are adopted (DEFAULT, A100 only; compiled for cc 9.0, not timed on an H100).
  - Kernel shares after p25 (sto / salt / n3 / water):
    - precontract 20.4 / 16.5 / 14.7 / 14.3%;
    - `pol_bwd_q16(_c2)` 11.9 / 11.5 / 14.7 / 19.7%;
    - sum-swap 13.7 / 12.7 / 12.4 / 7.9%;
    - readout row GEMMs 9.4 / 10.0 / 7.6 / 9.0%;
    - `pol_mlp_tc4` 7.4 / 8.5 / 7.2 / 6.4%;
    - `nve_mid_step` now 1.7-2.0%.
- The H100 retry loop (`h100_loop4.sh`) now uploads p25's `sm_90` library with `stage/h3_plan.txt`: gate frames
  against the unpatched library, Phase 0, the compile-time patches alone and with PDL, the A100 launch defaults forced
  by their variables one by one and together, the neighbour-list choices at the real time steps, large cells, kernel
  sums, and prof3.
- s16 (prof5 with p25, A100-SXM4-40GB, dc-a100-s8), the precontract kernel cut at its shuffles and branches
  (`src_seg.py`, `src_mix.py`):
  - sto (LMAX 3, 32 lanes, 5,000 atoms): Phase 1a 18.5% of the stall samples (195 instructions per atom, long_sb on
    its A1 / dA1 loads), Phase 1b 34.2% (523 per atom: 208 LDS, 208 FFMA, 64 LDG, 3 STS.128), Phase 2 18%, the
    prologue's exits and the final reductions the rest.
  - Phase 1b is bound by L1 / shared-memory wavefronts, not by its FMAs. Per atom it costs 208 LDS wavefronts (one
    broadcast float per LDS), 52 store wavefronts (36 for 3 STS.128 where 9 is ideal: at a row stride of 16 floats the
    eight rows of a quarter warp fall on two bank groups) and 64 L1 requests for C1: about 324 wavefronts at one per
    SM cycle, against about 260 SM cycles per atom measured (32.1 us at the base clock under ncu).
  - water (LMAX 2, 32 lanes, snb 16): Phase 1b 18.5% of the samples, 392 instructions per atom (152 LDS, 152 FFMA,
    56 LDG); half of the lanes idle there.
- p26, p27 and p28 (branches on p25 in `~/loup_dc/int`, cc 8.0 / 9.0 only, same terms in the same order):
  - p26: Phase 1b reads the gA rows as float4 broadcasts when every block's channel count is a multiple of 4 (the
    four students: sto and salt (16, 16, 12, 8), water (16, 16, 16), n3 44 channels), l0 to 16 channels when
    nl0 <= 16, and the host pads gA by 20 floats instead of 16 (the two atoms of a 16-lane warp on different banks).
    Expected: sto's 208 LDS wavefronts per atom become 52, water's 152 become 38. Its first form spilled on `sm_80`
    and `sm_90` (stack 16-48 B): the compiler hoisted the rows' shared addresses out of the `p` loop and kept them
    live. The second commit streams the rows one float4 at a time with offsets from kernel parameters only (uniform
    registers, `[R + UR + imm]`) and runs the 32-lane form under `if (lane < snb)` (snb <= 32, at most one row per
    lane): stack 8 B there (one value saved at the kernel's start), 16-40 B in the 16-lane forms (kernel-wide values
    saved once, reloaded outside the inner loops). The first form passed the big-forms `sm_120` checks (gates
    11 / 11, MD parity 8 / 8, trajectories inside the same-library spread); `sm_120` SASS 1,309 / 1,309 identical.
  - p27: the LMAX 3 Gt rows at a stride of 20 floats (eight distinct bank groups per quarter warp); Phase 2 reads
    at the same stride; the host sizes the Gt part for 20 on every device, since the `sm_80` code also runs on other
    8.x cards (elsewhere the kernel keeps 16 and leaves the rest unused).
  - p28: an atom without edges leaves after Phase 1a instead of before it, so Phase 1a's loads and the species load
    go out with the row_ptr / row_end loads.
- p29 (branch p29 on p28, `ilmlip_lrsk_fast.cu`, cc 8.0 / 9.0 only, same products in the same order): the lf1 node
  kernels (sto, salt; prof6: one wave of 625 blocks at about 31% occupancy, waiting on latency).
  - A four-message form, picked by the host when `n_msg == 4`, runs the `q < n_msg` loops without their branches:
    about 40 blocks of an LDS and three FFMAs that carried about a third of the backward's executed instructions.
  - The backward loads every dx * inv_std_x product of its terms (and the 16-lane form's second l0 half) with the A
    loads, before dI1 goes to shared memory.
  - `__launch_bounds__(128, 6)` on `sm_80` (80 registers, so 625 blocks fit the 648 slots), (128, 5) on `sm_90`
    (96 registers, 660 slots).
  - Offline, with the two kernels compiled alone (`exp_p29.sh`): the `sm_80` LMAX 3 16-lane backward goes from 1,368
    to 1,176 instructions and from 70 to 28 branches, with its 48 global loads in one batch, 80 registers and 8 B of
    stack; `sm_90` 1,680 -> 1,208, no stack; the forward 1,176 -> 1,096 on `sm_80`.
  - Loading the forward's `mu_x` / `inv_std_x` with its A loads costs instructions on `sm_80` (1,200 against
    1,096), so it is a screening form (`LOUP_P29_FWD_HOIST=1`, a kernel of its own).
  - `sm_120`: the 20 lf1 kernels are identical to p28's.
- p30 (branch p30 on p29, cc 8.0 / 9.0 only, the same words in the same places): the heads kernels stage their
  weight tables (`S x 64 x 16` floats per block, 625 blocks) with 4-byte `cp.async` copies and one wait before the
  barrier, instead of a load and a shared store per weight. prof6: the backward's staging loop (unrolled by about 4,
  24 weights per thread, one memory round trip per batch, and no PDL on the A100 to hide it) holds 42% of the
  kernel's stall samples on sto and 30% on water; the forward's (unrolled by 16) about 14%. Offline: registers
  unchanged, no stack, 34 `LDGSTS` in the backward; `sm_120` identical.
- The readout row GEMMs (`hgemm2f_row`, 64-row tiles, three per step, about 8.7 us each on sto) run 79 blocks on 108
  SMs, one warp per scheduler (prof6). The main loop is 59% of the samples and issues about half the time (selected
  49%, wait 20%); per K step it runs 470 instructions for 48 HMMA, since the split of A into two halves, the jam and
  the FP32 adds of each MMA dominate. The prologue (first stage's loads, `eA`, instruction-cache misses) is 29%.
  p3 tied 32-row tiles against 64 (0.982 / 0.992 / 0.996 / 0.999 against 0.977 / 0.994 / 0.995 / 0.995) before
  p19-p29, so s17 screens them again.
- p31 (branch p31 on p30, cc 8.0 / 9.0 only, the same MMA inputs in the same order): `pol_mlp_tc4` (13.6 us on sto,
  12.3 us on water in prof6; 16 atoms per block, 0.72 waves, 0.28 issued instructions per scheduler cycle) split one
  16 x 16 slice of its forward A tile per K step between two barriers; that loop held about 18% of the stall
  samples. p31 splits every K step's slice in one pass behind one barrier and then runs the MMAs back to back.
  Offline (`exp_p31.sh`): the `sm_80` sto instance goes from 15 to 5 barriers and 124 to 122 registers, no stack,
  15 KB of static shared memory (four blocks per SM fit); water's from 13 to 5 barriers and 122 to 106 registers;
  `sm_120` identical. The local tests run the big-forms library with `LOUP_LRSK_MLP4=1`, since the 5060 Ti
  otherwise takes the two-warp kernel.
- Local checks of p26-p31 (big-forms `sm_120` libraries bt28-bt31 on the 5060 Ti, no timing): each passed gates
  11 / 11 and MD parity 8 / 8 with the same rebuild counts, and its 300-step trajectories lie inside the spread of
  two runs of one library (water NVE forces 1.3e-4 to 1.8e-4). In the `sm_80` / `sm_90` builds p27 changes 40 of
  the 88 precontract kernels (the LMAX 3 forms) and p28 all 88, registers unchanged; p29 / p30 / p31 change only
  their kernels, with no stack in the heads and tc4 kernels and none in p29's `sm_90` lf1 kernels (8 B in the
  `sm_80` 16-lane backward).
- The H100 retry loop now uploads p31's `sm_90` library with `stage/h4_plan.txt` (h3's screens with p31 in p25's
  place: P31 and P31FH, PDL, the A100 defaults forced one by one and together, the neighbour-list choices, large
  cells, kernel sums, prof3).
- prof6, all kernels at once (`ncu_brief.py`): every per-step kernel of sto and water runs at 0.24-1.93 waves, so
  most step time is one block's critical path rather than throughput (row GEMM 0.24-0.73 waves at one warp per
  scheduler; heads, node and polarisation kernels 0.58-1.0).
- s17 (staged; `launch_s17.sh` waits for libs p25-p30, then up to 90 min for p31, and runs `stage/s17p_plan.txt`
  with p31 or `stage/s17_plan.txt` without it): gate frames p25-p31, kernel sums (with P31FH = p31 and
  `LOUP_P29_FWD_HOIST=1`), the sustained and real-dt screens against p25, water's precontract at 16 lanes
  (`LOUP_ILMLIP_PRE_SW16=1`; p20 chose 32 lanes on cc 8.0 before p25-p28), the row GEMM at 32-row tiles
  (`LOUP_H2ROW_BM=32`), prof5 with the newest library.

### Screen s17 (A100-SXM4-40GB, 29 November; A = p25's library, B = p31 unless named)

Sustained step b/a sto / salt / n3 / water at dt 1e-4 (one A B B A round per system) and at real dt; kernel sums from
one nsys run per library, divided by the median ratio of eight kernels that p26-p31 leave alone (sum-swap,
`pol_fwd_q16`, `pol_bwd_q16`, the row GEMM, compaction, ZBL forward and backward, the NVE mid step;
`ks_norm2.py`), since the processes' clocks differed by up to 1.25x.

| Library | dt 1e-4 | real dt | Kernels that moved (p25 = 1) |
| --- | --- | --- | --- |
| p26 | 0.994 / 1.008 / 0.992 / 1.006 | - | precontract sto 1.008, salt 0.990, n3 0.921, water 1.053 |
| p27 | 0.994 / 1.006 / 0.991 / 1.006 | - | precontract n3 0.909 |
| p28 | 0.990 / 1.006 / 0.990 / 1.005 | 0.987 / 1.000 / 0.992 / 0.996 | precontract sto 0.996, salt 0.982, n3 0.902, water 1.045 |
| p29 | 0.978 / 0.987 / 0.990 / 1.006 | 0.983 / 0.983 / 0.990 / 1.005 | lf1 node forward sto 0.908, salt 0.912; backward 0.916 / 0.848 |
| p30 | 0.982 / 0.987 / 0.989 / 1.007 | 0.980 / 0.984 / 0.991 / 1.007 | heads forward up to 1.019, backward 1.012-1.037 |
| p31 | 0.978 / 0.983 / 0.985 / 1.006 | 0.981 / 0.982 / 0.987 / 0.990 | `pol_mlp_tc4` 0.945 / 0.943 / 0.950 / 0.965 |
| p31 + `LOUP_P29_FWD_HOIST=1` | 0.975 / 0.986 / 0.985 / 1.006 | 0.980 / 0.991 / 0.986 / 0.980 | lf1 node forward 0.944 / 0.941 (p31: 0.897 / 0.917) |
| p31 + `LOUP_ILMLIP_PRE_SW16=1` | water 1.050 | water 1.044 | - |
| p31 + `LOUP_H2ROW_BM=32` | 0.983 / 1.001 / 0.994 / 1.009 | - | - |

- Gates 11 / 11 and MD parity 8 / 8 on every library and switch. Gate frames (24,313 values): two p25 runs differ in
  15,195 (worst relative 2.0e-7), p26-p31 in 15,914-16,110 (worst 2.1-3.0e-7): the float-atomics floor.
- Adopted: p26-p28 for the LMAX 3 forms, p29's four-message lf1 kernels, p31. Rejected: p30 (the 4-byte `cp.async`
  copies cannot take the L1-bypassing `.cg` form, so each weight still costs an instruction through the MIO queue),
  the hoisted lf1 forward, SW16 and BM32 again.
- Water (lmax 2) loses about 5% in the precontract with p26: its rows are short, so fewer wavefronts gain little, and
  its 16-lane form carries 16 B of stack. Salt's dt 1e-4 reading of p26-p28 (+0.6%) disagrees with its kernel sums
  (step total 0.996) and its real-dt reading (1.000), so s18 repeats P28.
- The water real-dt column moves by up to 3% between rows (Langevin 1.124 once): one round is not enough there.
- p32 (branch p32 on p31): reverts p30 (cb3d4f2) and gives the precontract's LMAX 2 forms p25's Phase 1b back
  (`v4 = LMAX == 3 && ...`; the loop-free 32-lane form only for LMAX 3). Expected against p25: water about 0.997-1.0,
  sto and salt about 0.975, n3 about 0.982.
- prof7 (ncu, p31, SM clock 1.40 GHz): per force pass sto spends 30.6 us in the precontract, 24.5 in the sum-swap,
  22.1 in `pol_bwd_q16`, 12.9 in `pol_mlp_tc4`, 11.8 in `pol_fwd_q16`, 11.4 / 9.3 in the lf1 node backward / forward,
  11.2 / 8.2 in the heads, 17.5 in the two row GEMMs and 7.8 in the compaction; water 38.9 in `pol_bwd_q16_c2`, 26.9
  in the precontract, 20.0 in `pol_fwd_q16_c2`, 17.0 in the dual compaction, 15.3 in the sum-swap and 12.1 in the
  tc4 kernel. Kernel time is within about 5 us of the step (graph gaps are small on the A100).
- p33 (branch p33 on p32, `neighbors.cu` only, reached with `LOUP_COMPACT_PF=3`): water's dual compaction runs at
  44% of DRAM bandwidth and 69% of its samples wait on each chunk's two dependent loads. p13 prefetched the next
  chunk in registers and lost the dual kernel's occupancy (48 registers, 8 B stack). p33 copies the next chunk's
  reference vectors into a 512-byte shared slot per warp with `cp.async`; each lane refills its slot after the
  gather that depends on its read. Offline: `sm_80` dual packed 40 registers, no stack, 8 KB shared (6 KB before);
  existing functions identical on all three archs.
- s18 (staged, `launch_s18.sh`, session `dc-a100-s10`; waits for libs p32 / p33): gate frames p25 / p31 / p32 / p33,
  kernel sums (p25, p31, p32, p33, PF3, PF1), two rounds of the dt 1e-4 screen (P28, P31, P32, P33, PF3) and of
  the real-dt screen (P31, P32, PF3), prof8 with PF3. The H100 loop switches to p33 with `stage/h5_plan.txt` (h4
  with PF3 in P31FH's place) once p33's local checks pass.

### Screen s18 (A100-SXM4-40GB, 29 November; A = p25's library, B = p33, two A B B A rounds per system)

| Library | dt 1e-4 | real dt |
| --- | --- | --- |
| p28 | 0.996 / 1.003 / 0.993 / 1.006 | - |
| p31 | 0.978 / 0.984 / 0.995 / 1.006 | 0.979 / 0.988 / 0.994 / 1.005 |
| p32 | 0.979 / 0.983 / 0.990 / 0.996 | 0.983 / 0.987 / 0.991 / 0.997 |
| p33 (no variable) | 0.978 / 0.983 / 0.990 / 0.996 | - |
| p33 + `LOUP_COMPACT_PF=3` | 0.993 / 0.994 / 1.003 / 1.013 | 0.991 / 0.991 / 1.000 / 1.010 |

- p32 is adopted: water's step goes from 1.006 to 0.996 (its precontract kernel 0.983 of p25's against p31's
  1.040), and the p30 revert gives n3 0.5%. The p26-p28 rows for salt tie within the spread (1.003 over two rounds).
- PF3 (p33) is rejected. In the step the dual kernel takes 20.5 against 19.2 us at the same clock and the
  precontract, later in the step, slows by 10% on n3 and 8% on salt; under ncu, one kernel at a time with flushed
  caches, the single kernel is 10% faster. `cp.async.cg` keeps the reference vectors at L2's normal priority where
  `__ldcs` streams them out. Register prefetch (p13), L2 policies (p22) and the shared-memory prefetch (p33) have
  each failed on the compaction; it is about 10% of water's kernel time at half the DRAM bandwidth, and further
  gains would need another structure (more lanes per row, or no per-step compaction).
- Gates 11 / 11 and MD parity 8 / 8 on every library and with PF3; gate frames at the float-atomics floor.
- The A100 step against p25 is now 0.978 / 0.983 / 0.990 / 0.996 at dt 1e-4 and 0.983 / 0.987 / 0.991 / 0.997 at
  real dt. p25 itself read 0.944 / 0.961 / 0.966 / 0.976 against int1 (s15), and int1 0.865-0.946 against the
  unpatched library (s12).

### Screen s19 (A100-SXM4-40GB, 29 November; A = rel = p1-p33 on `a905fa9`, B = rel + `06746d9`, the graph-reuse fix)

The failure of `test_md_graph_reuse.py` (item 6 below) came from `run_md_loop`: every neighbour rebuild that the host
finishes (after a pipelined step, or flagged inside a burst) dropped all seven MD graphs whenever the device rebuild was
possible, so the next step captured the set again, although graphs captured with the rebuild branch stay valid there
(what such a rebuild reallocates or re-buckets drops them itself; the branch's gate checks its row widths). `06746d9`
drops only graphs captured without the branch. 5060 Ti (counts, no timing): the students re-captured 7-35 graphs per
500-step call at real dt before, none past the first call after; the test 9 / 9 three times, `tests/gpu -m "not
acceptance"` all files pass, MD parity 8 / 8, MD forces after every call against fresh evaluations at the same level.

| sto / salt / n3 / water | NVE, one 500-step call | NVE, sustained 1 s blocks | Langevin, one call |
| --- | --- | --- | --- |
| real dt (two rounds) | 0.907 / 0.958 / 0.895 / 0.967 | 0.964 / 0.993 / 0.972 / 0.995 | 1.000 / 0.954 / 0.954 / 0.961 |
| dt 1e-4 (control, one round) | 0.980 / 1.000 / 1.000 / 1.001 | 1.000 / 0.999 / 1.001 / 1.000 | 1.000 / 1.002 / 1.002 / 1.000 |

- Same trajectories on both sides: equal rebuild counts (14 / 40 / 31 / 33 per 500 steps) and final temperatures.
- Gates 11 / 11 and MD parity 8 / 8 with B. Real-dt us per atom-step of one call: 0.0367 / 0.0416 / 0.0449 / 0.0405
  (A: 0.0405 / 0.0435 / 0.0502 / 0.0419).
- Adopted (a bug fix on every GPU, `engine.cu` only; ledger `ilm-graph-reuse`). Committed on the local `release/v1`
  as `06746d9`.

### H200 Phase 0 (Modal, 29 November; the 0.0.4 wheel)

The first run of the cc 9.0 code on a Hopper GPU (Colab gave no H100 in over 70 attempts). The owner asked whether
the month's remaining Modal credit could time the students on an H200 and gave the go ("yes go ahead"; `PLAN.md`
O50). Every profile had $28.71-29.76 of its $30 metered; FastMACE's budget guard (`FastMACE/tools/modal/budget.py`,
imported read-only) allowed one job on `third` (worst case $1.13 at 540 s + 300 s start). Job folder WSL
`~/loup_dc/h200_20261129/` (`loup_h200.py`, `stage/job.sh`; the wheel and the stage copy of `bench.py`, its data and
the four students, water the old one as in every screen; results in `results/run1/out`). NVIDIA H200 141 GB, driver
620.70.06; the SM clock stayed at 1,980 MHz, at most 349 W of 700. The job took 209 s; metered $0.36 (ledger row
`loupmd-h200-20261129`).

- The 0.0.4 wheel's library (`47cb8cbf...`) with its export extra; `loupmd doctor` 9 checks, none failed, the
  `sm_90` GEMM cubin.
- Gate 11 / 11 (worst 0.029 / 0.273 / 0.355 of the limit), MD parity 8 / 8 (0.016 / 0.200).
- Sustained us per atom-step (medians; H200: two real-dt passes, one at dt 1e-4; A100: s19's B side, the same
  library state, bench and students), and the H200 against the A100:

| System, dt | A100 NVE / Langevin | H200 NVE / Langevin | H200 / A100 |
| --- | --- | --- | --- |
| sto 5,000, 1 fs | 0.0366 / 0.0368 | 0.0263 / 0.0262 | 0.721 / 0.711 |
| salt 3,888, 1 fs | 0.0411 / 0.0413 | 0.0417 / 0.0403 | 1.014 / 0.976 |
| n3 4,320, 0.5 fs | 0.0415 / 0.0420 | 0.0344 / 0.0344 | 0.830 / 0.819 |
| water 5,184, 0.5 fs | 0.0401 / 0.0406 | 0.0330 / 0.0331 | 0.823 / 0.815 |
| sto, 1e-4 fs | 0.0352 / 0.0355 | 0.0230 / 0.0230 | 0.654 / 0.648 |
| salt, 1e-4 fs | 0.0366 / 0.0369 | 0.0262 / 0.0262 | 0.718 / 0.710 |
| n3, 1e-4 fs | 0.0387 / 0.0389 | 0.0273 / 0.0271 | 0.706 / 0.698 |
| water, 1e-4 fs | 0.0369 / 0.0371 | 0.0237 / 0.0237 | 0.643 / 0.639 |

- Without rebuilds the H200 runs the step at 0.64-0.72 of the A100's time. At real dt the gap narrows with the
  rebuild rate: salt rebuilds 40 times per 500 steps, and its real-dt step costs 1.59x its dt 1e-4 step on the H200
  against 1.12x on the A100. The A100's launch defaults for the rebuild and the integrator (32-lane neighbour
  kernels, the one-pass rebuild, 64-thread integrator blocks; p9, p12, p15, p16), the heads caps and MLP4 (p14), the
  64-row readout tiles (p3) and the 32-lane precontract (p20) are scoped to cc 8.0, so none of them ran here. `stage/h5_plan.txt`'s screens h1a-h1c force them on cc 9.0
  (A1D, one-pass, PDL): that is the next H200 / H100 job, with December's credit.
- The rebuild on cc 9.0 is not the A100's: `nb_groups_ok` (`src/engine.cu`, `loup_create`) is on for `sm_120` and
  cc 8.0 / 8.6 / 8.9 only, so the H200 counts and fills the list with the one-thread-per-atom kernels (32-thread
  blocks), which the lane-group kernels at 32 lanes replaced on the A100 (s4b N32: salt 0.902 of C510's step). That
  is the likely cause of salt's 1.59x. The A100's list defaults on cc 9.0 need `LOUP_NB_GROUPS=1 LOUP_NL_LANES=32
  LOUP_NL_ONEPASS=1` (h5_plan's ONE32 sets the last two only, so its lane-group kernels would not engage).
- 10 ns per atom-step (the owner's question, 29 November): at the bench sizes that is a step of 39-52 us, against
  102-123 us now at dt 1e-4 (2.3-2.7x) and 131-171 us at real dt. The A100 at ~320K atoms spends 25.6 ns of kernels
  per atom-step (s11, sto, dt 1e-4); scaled by the H200's resources against the A100's per kernel kind (SMs x clock
  1.7x for the shared-memory and latency-bound kernels, FP32 issue 3.4x, DRAM 3.1x, s15's kernel shares), today's
  kernels would run about 11-13 ns at large N if they filled the H200. An estimate, not a measurement: the second
  round's size sweep measures it. Launch shapes, PDL and the list kernels change fill and boundaries, not the work
  per atom, so 10 ns at the bench sizes would also need less work per atom (fusions, the radial contraction on
  tensor cores, fewer compaction passes).
- The second pass's water Langevin sustained blocks read 1.11 us per atom-step: a block blew up (the old student's
  short-range wells, wtrain above). The table takes the first pass for water's Langevin figure.
- One run, no A / B: the figures are one library on one GPU against another session's A100 figures.

### H200 second round (Modal, 29 November evening; the 0.0.4 wheel)

The owner, 29 November: "Go ahead with the h200 jobs try to get it under 10 ns/atomstep" (`PLAN.md` O51). Three jobs
ran in parallel, one per profile, each through FastMACE's budget guard. Job folder WSL `~/loup_dc/h200_20261129/job2/`:
`loup_h200b.py` (`H200_JOB` = screen / sweep / realdt), `launch2.sh`, `stage2/job2.sh` with the plans `screen.txt`,
`sweep.txt` and `realdt.txt`; `stage2/bench.py` is the stage copy with a `--kinds` option. Results are in
`results/<job>/out`. Each speed line ran as its own `bench.py` process with a fresh `LOUP_CACHE_DIR`. The SM clock
stayed at 1,980 MHz (1,965 at the lowest, in the sweep), at a median of 233-546 W of 700.

| Job | Profile | Wall | Metered | Profile after |
| --- | --- | ---: | ---: | ---: |
| screen (bench sizes, dt 1e-4) | `third` | 253 s | $0.44 | $29.43 |
| sweep (20K to 1.3M atoms) | `second` | 195 s | $0.37 | $29.17 |
| realdt (bench sizes, the real time steps) | `sixth` | 243 s, with `job2.sh` cut at 240 s, so water lacks its reverse pass | $0.28 | $29.39 |

Variants (environment only, the A100's values forced on cc 9.0):
- A1D = `LOUP_LRSK_MLP4=1 LOUP_LRSK_HEADS_PER_SM=8,5.33 LOUP_H2ROW_BM=64 LOUP_NVE_BLK=64 LOUP_ILMLIP_PRE_SW16=0`
  (p3, p14, p16, p20);
- NL80 = `LOUP_NB_GROUPS=1 LOUP_NL_LANES=32 LOUP_NL_ONEPASS=1` (p9, p12, p14, p15);
- A100 = A1D + NL80;
- PDL = `LOUP_PDL=1` (p11);
- H2 = `LOUP_ILMLIP_H2_CC90=1` (the two-half readout GEMMs on cc 9.0, an arithmetic change).

With all of them on (A100 + PDL + H2), the gate passed 11 / 11 (worst 0.021 / 0.253 / 0.430 of the limit) and MD
parity 8 / 8 (0.018 / 0.177).

Screen, bench sizes, dt 1e-4, sustained NVE. b/a is against the wheel's defaults, the mean of one forward and one
reverse pass; the two passes agree within 0.3%.

| b/a | sto 5,000 | salt 3,888 | n3 4,320 | water 5,184 |
| --- | ---: | ---: | ---: | ---: |
| PDL | 0.994 | 0.960 | 0.979 | 1.002 |
| A1D | 0.917 | 0.900 | 0.921 | 0.909 |
| A1D + PDL | 0.906 | 0.890 | 0.907 | 0.915 |
| A1D + PDL + H2 | 0.907 | 0.914 | 0.915 | 0.909 |
| defaults, ns per atom-step | 22.97 | 26.20 | 27.30 | 23.61 |

Realdt, bench sizes at the real time steps (sto and salt 1 fs, n3 and water 0.5 fs), sustained NVE, one forward and
one reverse pass (water forward only):

| b/a | sto | salt | n3 | water |
| --- | ---: | ---: | ---: | ---: |
| NL80 | 0.917 | 0.698 | 0.845 | 0.790 |
| A100 | 0.844 | 0.635 | 0.781 | 0.724 |
| A100 + PDL | 0.836 | 0.625 | 0.768 | 0.726 |
| defaults, ns per atom-step | 26.29 | 41.67 | 34.47 | 32.88 |
| A100 + PDL, ns per atom-step | 21.98 | 26.03 | 26.46 | 23.85 |
| against the A100's sustained figures (`docs/loupgym/distill.md`) | 0.60 | 0.63 | 0.64 | 0.59 |
| rebuilds per 500 steps | 14 | 40 | 31 | 33 |

Sweep, NVE, ns per atom-step. The ~20K-320K rows are sustained figures; the ~1.3M rows and the real-dt rows are the
300-step windows of one call, which the s9 note above shows read the same as sustained blocks without rebuilds.

| System | ~20K | ~80K | ~320K | ~320K, A100 + PDL | ~1.3M | ~1.3M, A100 + PDL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sto, dt 1e-4 | 16.95 | 15.40 | 14.96 | **12.88** | 14.71 | **12.68** |
| salt, dt 1e-4 | | | 14.36 | **12.28** | 14.14 | |
| n3, dt 1e-4 | | | 15.78 | **13.71** | 15.58 | |
| water, dt 1e-4 | 18.81 | 16.30 | 15.77 | **13.80** | 15.52 | |
| sto, 1 fs (12 rebuilds per 300 steps) | | | 15.96 | | | |
| salt, 1 fs (29 rebuilds per 300 steps) | | | 16.43 | 14.34 | | |

- A repeat of sto at ~320K (`base2`) read the same 14.96 ns; its Langevin blocks read 14.94 ns.
- At ~320K atoms A100 + PDL is 0.861 (sto), 0.855 (salt), 0.869 (n3) and 0.875 (water) of the defaults, more than at
  the bench sizes. Against the A100 at ~320K (s9; p516's library, older than the wheel's): 0.51 / 0.51 / 0.52 / 0.51.
- PDL alone helps salt and n3, ties sto and costs water 0.2-0.7%; on top of A1D it gains 0.9-1.7% on sto, salt and n3
  and costs water 0.6% at dt 1e-4 (a tie at real dt). The two-half readout GEMMs gain nothing on top: they tie sto
  and water and cost salt and n3 0.9-2.7%. They stay off on cc 9.0.
- The neighbour list was most of the real-dt gap: NL80 alone is 0.70 of salt's step.
- 10 ns per atom-step: the best H200 figures are 12.3 ns (salt) to 13.8 ns (water) at ~320K atoms and dt 1e-4,
  and 12.7 ns for sto at ~1.3M. Under 10 ns needs another 19% (salt) to 28% (water) off the work per atom, on top of the
  new defaults. The bench sizes, 22-26 ns per atom-step at the real time steps, are far from it: there the grids fill
  0.8 of a wave on 132 SMs.
- p34 (`src/engine.cu`, `src/ilmlip.cu`, `src/pdl.cuh`, host code only) makes A100 + PDL the cc 9.0 default for the
  ILMLIP students; ledger `ilm-h200-defaults`. The two-half readout GEMMs stay off (`ilm-h200-h2`). Local check on the
  5060 Ti (`sm_120` takes none of the new paths): gate 11 / 11, MD parity 8 / 8.
- Next, prepared and not launched: kernel sums on the H200 and four launch knobs at ~320K atoms on p34's defaults. They
  are in WSL `~/loup_dc/h200_20261129/job3/` (`loup_h200c.py`, `stage3/job3.sh`, `stage3/ks.txt`), on profile
  `second`, with the guard's worst case at $0.78 (to $29.84).
  - Kernel sums come from torch's CUPTI profiler (`stage3/ks_torch.py`), since the image has no nsys. A 5060 Ti smoke
    run showed it sees every kernel inside the MD graphs: 16.5 launches per step on sto 5,000.
  - The knobs: the 16-lane precontract for every LMAX, the heads caps 12 / 8 and 6 / 4, and the two-warp polarisation
    MLP.
  - Which kernels carry the remaining 19-28% decides the kernel work. The job needs the owner's go.

### H200 third round: kernel sums, the largest cells, knobs (Modal, 29 November night; the 0.0.4 wheel)

The owner, 29 November: "1 yes ... also you can try higher atom counte if that brings us under 10 ns" (`PLAN.md`
O52). One job on `second`, `job3/` as prepared, with two lines added at the largest cells. Every line ran on p34's
defaults forced by their variables (A100 + PDL). The job took 160 s of plan in 277 s of wall, metered $0.34;
`second` is now at $29.39. The SM clock had a median of 1,980 MHz and a low of 1,905, at a median of 612 W (660 W
peak) of 700: at ~320K atoms the H200 is near its power limit.

The largest cells, NVE at dt 1e-4, a 200-step window of one call:
- sto 5,000,000 atoms, about 85 GB: **12.70 ns per atom-step**, against 12.88 at ~320K and 12.68 at ~1.3M;
- water 2,654,208: **13.58 ns**, against 13.80 at ~332K.

Per atom the step is flat from ~320K atoms on. Larger cells do not bring it under 10 ns.

Knobs at ~320K atoms, sustained NVE, b/a against A100 + PDL (the A side ran first and last and read the same both
times: sto 12.88 / 12.88, water 13.81 / 13.80 ns):

| Variant | sto | water |
| --- | ---: | ---: |
| `LOUP_ILMLIP_PRE_SW16=1` (16-lane precontract, every LMAX) | 1.055 | 0.995 |
| `LOUP_LRSK_HEADS_PER_SM=12,8` | 1.014 | 1.013 |
| `LOUP_LRSK_HEADS_PER_SM=6,4` | 1.015 | |
| `LOUP_LRSK_MLP4=0` (two-warp polarisation MLP) | **0.981** | |

Kernel sums through CUPTI (`ks_torch.py`), one 50-step NVE call at dt 1e-4, ns per atom-step, with each kernel's
share of the kernel sum. The sums are 1-2% above the profiled step (side-stream overlap); 15.3 launches per step.

| Kernel | sto 320K | salt 314K | n3 319K | water 332K | sto 5,000 | water 5,184 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| precontract (L1 backward) | 2.47 (18.9%) | 2.30 (18.3%) | 2.29 (16.5%) | 2.02 (14.6%) | 4.83 | 3.19 |
| sum-swap (L1 forward; water `sumswap16`) | 2.25 (17.1%) | 2.12 (16.9%) | 2.11 (15.1%) | 1.14 (8.2%) | 3.14 | 1.94 |
| `pol_bwd_q16` (water `_c2`) | 1.97 (15.0%) | 1.83 (14.6%) | 2.33 (16.7%) | 3.18 (22.9%) | 4.71 | 3.71 |
| `pol_fwd_q16` (water `_c2`) | 1.02 (7.8%) | 0.98 (7.8%) | 1.24 (8.9%) | 1.96 (14.2%) | 2.32 | 2.41 |
| node backward (lf1; n3 / water lf2) | 1.11 | 1.07 | 1.57 | 0.82 | 1.28 | 1.27 |
| node forward | 0.69 | 0.72 | 0.99 | 0.53 | 1.09 | 1.00 |
| `pol_mlp_tc4` | 1.06 | 1.07 | 1.07 | 1.02 | 3.17 | 1.60 |
| compaction (sto, salt single; n3, water dual) | 0.58 | 0.48 | 0.63 | 1.26 (9.1%) | 0.77 | 1.45 |
| `fm_tf32x3_rc` + `rr` (the hybrid cubin's GEMMs) | 0.94 | 0.94 | 0.66 | 0.94 | 2.27 | 2.20 |
| heads backward + forward | 0.86 | 0.88 | 0.89 | 0.82 | 4.61 | 2.02 |
| kernel sum | 13.11 | 12.52 | 13.92 | 13.85 | 29.17 | 21.73 |

- At ~320K the four edge kernels (precontract, sum-swap, the polarisation forward and backward) take 52-60% of the
  kernel time; no single kernel takes more than 23%. At the bench sizes the heads, `pol_mlp_tc4` and the GEMMs grow
  2-5x per atom: they run at most one wave there.
- 10 ns per atom-step at ~320K needs 2.3 (salt) to 3.8 (water) ns off the step. The items left, with their size here:
  - **The polarisation edge kernels' radial contraction on tensor cores** (`ilm-radial-tc`). Its A100 estimate was
    -10% of `pol_bwd` and of `pol_fwd`, which is -0.5 ns on water here and -0.3 ns on sto.
  - **The compaction in another structure** (`ilm-compact-rows`): water's dual kernel is 1.26 ns, the others
    0.5-0.6.
  - **MLP4 off at large N:** -1.9% on sto (0.24 ns). The bench sizes and the other students were not measured; on the
    A100 MLP4 was chosen at the bench sizes.
  - **The precontract and sum-swap:** 4.3-4.7 ns on sto and salt. They are bound by shared-memory and L1 wavefronts
    (s16), which the H200 has only 1.7x of per SM-clock.
  - Together the known items come to perhaps 1-2 ns on any one student. **Under 10 ns needs the precontract and the
    sum-swap restructured, about halved, on top of them**, or a lighter student (fewer channels or a lower LMAX).
    Launch settings and cell size are used up.
- One job, one forward pass for the knobs with A first and last; the kernel sums are one process each.

### Screen s20 (A100-SXM4-40GB, 30 November; A = k35 = `fc63867`, the release head; B = the stacked branches p35-p39)

p35 (`ilm-pol-chain`), p36 (`ilm-pre-split`), p37 (`ilm-ss-split`), p38 (`ilm-pre-fold`) and p39 (`ilm-ss16-banks`)
on the `k35` branch of `~/loup_dc/int`, each on the one before; P36 = p35 + p36, P38 = p35-p38, P39 = p35-p39. Two
A B B A rounds per system, NVE dt 1e-4 (sustained 1 s blocks) and Langevin; s20b at real dt.

| sto / salt / n3 / water | NVE dt 1e-4, sustained | Langevin |
| --- | --- | --- |
| P36 | 0.996 / 0.994 / 0.993 / 0.981 | 0.995 / 0.994 / 0.994 / 0.981 |
| P38 | 0.984 / 0.997 / 0.991 / 0.981 | 0.983 / 0.997 / 0.991 / 0.981 |
| P39 | 0.984 / 0.997 / 0.991 / 0.968 | 0.983 / 0.997 / 0.991 / 0.968 |
| P39, real dt | 0.983 / 0.997 / 0.991 / 0.971 | 0.983 / 0.998 / 0.991 / 0.971 |

- Gates 11 / 11 and MD parity 8 / 8 on every library (5060 Ti big-forms builds and the A100); `sm_120` SASS identical
  for every patch.
- nsys kernel sums of one 200-step window (s20k) moved 15-20% between processes with the A100's clock, more than any
  patch: they cannot place a 1% change. s21 therefore times the kernels under ncu at base clock (`stage/ncuab.sh`).

### Screen s21 (A100-SXM4-40GB, 30 November; leave-one-out against P39)

`stage/ncuab.sh`: each library's step under ncu with only `gpu__time_duration` and `--clock-control base`, one kernel
at a time, rounds in reversed order; us per step per kernel and the spread over rounds. The clock-locked times move
0.3-1% between rounds for most kernels and 2-4% for the precontract. N37 = P39 built with `LOUP_P37_SS=0`, GS0 =
`LOUP_P37_GS=0`, N38 = `LOUP_P38_FOLD=0`; s21a / s21b are step screens with A = P39.

| Kernel (ncu, base clock, k35 = 1) | sto | salt | n3 | water |
| --- | --- | --- | --- | --- |
| `pol_bwd_q16` (water `_c2`) | 0.957 | 0.956 | 0.952 | 0.930 |
| `pol_fwd_q16` (water `_c2`) | 0.984 | 0.981 | 0.965 | 0.965 |
| sum-swap, P39 (water `sumswap16`) | 0.928 | 1.063 | 1.012 | 0.864 |
| sum-swap, N37 | 1.004 | 0.996 | 1.000 | 0.867 |
| kernel total, P39 | 0.987 | 1.002 | 0.992 | 0.976 |

| Step against P39 (NVE dt 1e-4, sustained, two rounds) | sto | salt | n3 | water |
| --- | --- | --- | --- | --- |
| N37 (p37 off) | 1.009 | - | 0.999 | - |
| GS0 (p37's G stride off) | 1.007 | - | 1.009 | - |
| N38 (p38 off) | 1.000 | 1.001 | 1.001 | 1.001 |

- p35 and p39 carry water's gain; p37 gains 7% in sto's three-species sum-swap and loses 1-6% in the four-species
  instance (n3, salt), which p37's message had called unchanged: with four species each half warp already took two.
  p42 below keeps p37 at `S_MAX == 3`.
- p38 is a tie (rejected). GS stays with p37.

### Screen s22 (A100-SXM4-40GB, 30 November; A = P39; p40-p42 stacked on p39)

p40 (`ilm-h2row-p40`), p41 (`ilm-lf2-bwd-hoist`) and p42 (`ilm-ss-split-s3`) each on the one before, so P41 and P42
carry p40; N36 = P39 built with `LOUP_P36_SPLIT=0`. ncu at base clock (s22n, two rounds) and step screens (s22a three
rounds at dt 1e-4, s22b two rounds at real dt, s22c N36 on water, three rounds).

| Kernel (ncu, base clock, P39 = 1) | sto | salt | n3 | water |
| --- | --- | --- | --- | --- |
| `hgemm2f_row<64>`, P40 | 1.059 | 1.050 | 1.044 | 1.053 |
| lf2 node backward (`msg_L3` / `msg_L2`), P41 against P40 | - | - | 0.995 | 0.987 |
| sum-swap, P42 against P41 | 1.001 | 0.933 | 0.994 | - |
| kernel total P40 / P41 / P42 / N36 | 1.007 / 1.009 / 1.006 / 1.000 | 1.003 / 1.004 / 0.998 / 1.000 | 1.006 / 1.002 / 1.004 / 1.001 | 1.009 / 1.006 / 1.006 / 1.002 |

| Step against P39 (NVE dt 1e-4, sustained) | sto | salt | n3 | water |
| --- | --- | --- | --- | --- |
| P40 | 1.005 | 1.007 | 1.004 | 1.005 |
| P41 | 1.005 | 1.007 | 1.004 | 1.004 |
| P42 | 1.005 | 1.002 | 1.005 | 1.004 |
| P42, real dt | 1.004 | 1.001 | 1.004 | 1.004 |
| N36 (p36 off) | - | - | - | 1.000 |

- p40 is rejected: the epilogue's eight more shared loads per thread cost 4-6% in the row GEMM, which carries the
  whole +0.4-0.7% of P40-P42's steps.
- p41 is adopted for its kernel gain (0.987 on water's lf2 node backward), within the step's spread.
- p42 is adopted: salt's sum-swap 0.930 against P41, salt's kernel total and step back to P39's.
- p36 is a tie (rejected); s20's water gain at P36 was p35's.
- The release set is p35, p37, p39, p41 and p42 (`rel35`, cherry-picked onto `fc63867`); p36, p38 and p40 stay out.
  Gates 11 / 11 and MD parity 8 / 8 on every library.

### Screen s23 (A100-SXM4-40GB, 30 November; A = k35 = `fc63867`, B = rel35 = k35 + p35, p37, p39, p41, p42)

The release set cherry-picked onto the release head (`~/loup_dc/int` branch `rel35`; on the local `release/v1` as
`3ad9750`..`79f2537`, the same tree). Offline: `sm_120` `ilmlip.o` 1,315 / 1,315 and `ilmlip_lrsk_fast.o` 296 / 296
functions identical to k35's. Big-forms `sm_120` library: gates 11 / 11, MD parity 8 / 8.

| rel35 against k35 | sto | salt | n3 | water |
| --- | --- | --- | --- | --- |
| step, NVE dt 1e-4, sustained (three rounds) | 0.982 | 0.994 | 0.993 | 0.969 |
| step, Langevin dt 1e-4 | 0.982 | 0.994 | 0.994 | 0.969 |
| step, real dt, sustained (two rounds) | 0.983 | 0.994 | 0.991 | 0.972 |
| kernel total (ncu, base clock, three rounds) | 0.983 | 0.992 | 0.990 | 0.976 |
| `pol_bwd_q16` (water `_c2`) | 0.960 | 0.958 | 0.956 | 0.948 |
| `pol_fwd_q16` (water `_c2`) | 0.995 | 0.985 | 0.972 | 0.954 |
| sum-swap (water `sumswap16`) | 0.923 | 0.997 | 0.993 | 0.871 |
| lf2 node backward | - | - | 0.991 | 0.988 |
| us per atom-step, one 500-step NVE call, dt 1e-4 / real dt | 0.0344 / 0.0358 | 0.0366 / 0.0413 | 0.0386 / 0.0442 | 0.0358 / 0.0392 |

- As s20-s22 predicted (about 0.984 / 0.992 / 0.991 / 0.968): sto and water from p35, p37 and p39, n3 from p35 and
  p41, salt from p35 alone now that p42 keeps p37 out of its sum-swap (0.997 against s21's 1.063).
- Gates 11 / 11 and MD parity 8 / 8 on the A100 in both screens.
- The kernel tables of a 3-step ncu window list `publish_flat_kernel` (5.4-5.7 us), `kinetic_energy` and
  `add_forces_f32`: in the MD loop's bursts these run once per burst or once per call (nsys s20k: 3, 1 and 1 launches in
  200 steps), so they are not per-step costs. Per step a burst runs the 13 network kernels, `zbl_fwd`, `zbl_bwd` and
  `nve_mid_step_skin_zero`.

### Screen s24 (A100-SXM4-40GB, 30 November; A = B = rel35, the variant's variables on B)

The per-step kernels of a burst are the 13 network kernels, `zbl_fwd`, `zbl_bwd` and `nve_mid_step_skin_zero`
(s23). The two ZBL kernels return at once when no pair is inside a ZBL radius, yet take 3.1-3.2 us each under ncu at
base clock (about 2.2 us in nsys). s24 tried the existing knobs around them and re-screened two switches rejected
before p25-p42. Two rounds at NVE dt 1e-4 (sustained), one at real dt; gates 11 / 11 and MD parity 8 / 8 with every
variant.

| Step against rel35 | sto | salt | n3 | water |
| --- | --- | --- | --- | --- |
| ZST (`LOUP_ZBL_STREAM=1`) | 1.033 | 1.075 | 1.033 | 1.031 |
| ZST, real dt | 1.028 | 1.055 | 1.026 | 1.024 |
| Z25 (`LOUP_ZBL_PER_SM=0.25`, 27 CTAs) | 0.998 | 0.996 | 0.997 | 0.998 |
| Z25, real dt | 0.998 | 0.996 | 0.997 | 0.998 |
| Z1 (1 per SM, 108 CTAs; control) | 1.000 | 1.000 | 1.000 | 1.000 |
| ZST + Z25 | 1.031 | 1.072 | 1.030 | 1.030 |
| PRE16 (`LOUP_ILMLIP_PRE_SW16=1`) | 1.044 | 1.048 | 1.032 | 1.027 |
| MLP40 (`LOUP_LRSK_MLP4=0`) | 1.027 | 1.014 | 1.014 | 1.024 |

- ZST is rejected: the fork and join cost the step 5-11 us, more than the 2.2 us kernel they hide (ledger
  `ilm-zbl-stream`). The ZBL backward cannot leave the stream for these students: their edge kernels add into the FP64
  forces with plain read-modify-writes.
- Z25 gains 0.2-0.4% (each ZBL kernel 3.15 -> 2.85 us under ncu), but with a close pair anywhere both kernels scan
  every row on 27 CTAs, about 46 rows per warp against about 10: rejected for that tail (ledger `ilm-zbl-cap`).
- The 16-lane precontract and the two-warp polarisation MLP still lose at the bench sizes.
- The compaction restructure (item 3 below) was looked at again: at sto's 5,000 rows all row warps already sit in one
  wave (about 46 per SM), so four warps per row trade three chunk latencies in one wave for one chunk in about three
  waves; at full DRAM bandwidth for its 11.8 MB the water kernel could lose about 4 us of 13.5 (ncu), the others
  about 2. Not built.

### H200 fourth round: the two-warp polarisation MLP against N (Modal, 30 November; rel35's `sm_90` library)

The owner, 30 November: "1 yes 2 sure do it now" (`PLAN.md` O53), 2 being this check of the third round's open knob.
Two jobs, each on its own profile under FastMACE's budget guard:
- m4a on `second`: worst case $0.60, metered $0.10, the profile at $29.37;
- m4b on `sixth`: the guard refused it at a 160 s timeout (worst case $30.03 against the $30 limit); at 135 s the
  worst case was $0.57, metered $0.13, the profile at $29.55.

Both ran rel35's `sm_90` library (`0.0.4+8fbff573813130e5`, the CUDA 13.3 runtime it ships, driver 620.70.06) on
p34's defaults: sustained NVE at dt 1e-4, each line its own process with fresh plans. A is the default four-warp
kernel `lrsk_pol_mlp_tc4`, B is `LOUP_LRSK_MLP4=0` (the two-warp `lrsk_pol_mlp_tc`). A ran first and last with B
twice between them; the bench sizes got one A and one B. The SM clock had a median of 1,980 MHz under load, at a
median of 558-590 W (611 W peak) of 700.

| Student | Atoms | A, ns per atom-step (first / last) | B / A |
| --- | ---: | ---: | ---: |
| sto | 320,000 | 12.86 / 12.85 | **0.981** |
| salt | 313,632 | 12.25 / 12.25 | **0.981** |
| n3 | 319,440 | 13.62 / 13.62 | **0.983** |
| water | 331,776 | 13.88 / 13.89 | **0.980** |
| sto | 40,000 | 13.72 / 13.72 | 0.998 |
| water | 41,472 | 14.80 / 14.80 | 0.995 |
| sto | 5,000 | 20.84 | 1.023 |
| water | 5,184 | 21.09 | 1.026 |

- At ~320K atoms the two-warp kernel gains 1.7-2.0% on all four students. sto's 0.981 repeats the third round's
  number.
- The crossover lies between 5,000 and 40,000 atoms. At ~40K the gain is 0.2-0.5%; at the bench sizes the four-warp
  kernel wins by 2.3-2.6%, so the A100's choice there (p14) holds on the H200 too.
- p44 (host code only, `53a0d83` on the local `release/v1`; ledger `ilm-mlp2-big`) uses the two-warp kernel on cc
  9.0 from 40,000 atoms on. It
  adds `pol_mlp2_min_n_`, `LOUP_LRSK_MLP2_MIN_N` to set the size (0 = never), and an explicit `LOUP_LRSK_MLP4` holds
  at every size. The A100's size: s25c / s26e below.
- With B, ~320K atoms run at 12.61 (sto), 12.02 (salt), 13.39 (n3) and 13.61 (water) ns per atom-step: 0.23-0.28 ns
  off, still 2.0-3.6 ns above 10.
- rel35's A sides against the third round's 0.0.4 wheel at ~320K (another job and VM): sto 12.85 against 12.88,
  water 13.88 against 13.80. p35-p42's A100 gains at the bench sizes (0.97-0.99 of the step) do not show at this
  size on the H200. The two jobs ran on different VMs, so a difference under about 1% is not resolved; h6_plan's
  rel35 / k35 A / B on an H100 would measure it in one job.

### Screens s25 and s26 (A100-SXM4-40GB, 30 November): the ZBL fold, the two-warp MLP on the A100

The two ZBL kernels return at once without a close pair yet cost the step about 2.2 us each (s24). Both folds below
do their work inside kernels that run anyway, so neither ZBL kernel is launched; `LOUP_ZBL_FOLD=0` restores them.
p43f (s25) put the forward at the end of the sum-swap edge forward and the backward at the end of the precontract
(cc 8.0 / 9.0). p45 (s26) put them at the end of the L1 node forward and backward kernels (cc 8.0 only). Gates 11 / 11
and MD parity 8 / 8 with every library and variant. A = rel35; three rounds at dt 1e-4, two at real dt, sustained.

| Step against rel35 | sto | salt | n3 | water |
| --- | --- | --- | --- | --- |
| p43f (s25) | 0.993 | 0.985 | 0.987 | 0.986 |
| p43f, real dt | 0.993 | 0.985 | 0.989 | 0.986 |
| p43f, `LOUP_ZBL_FOLD=0` | 1.011 | 1.029 | 1.015 | 1.003 |
| p43f, ncu kernel sum (base clock) | 0.989 | 0.982 | 0.982 | 0.980 |
| p45 (s26) | 0.987 | 0.999 | 0.981 | 0.987 |
| p45, real dt | 0.986 | 0.995 | 0.984 | 0.988 |
| p45, `LOUP_ZBL_FOLD=0` | 1.006 | 1.029 | 1.000 | 1.000 |
| p45, ncu kernel sum (base clock) | 0.980 | 0.978 | 0.979 | 0.978 |

| Large cells against rel35 (two rounds, dt 1e-4) | sto 40,000 | sto 320,000 | water 41,472 | water 331,776 |
| --- | --- | --- | --- | --- |
| p43f (s26d) | 1.004 | 1.007 | - | 1.002 |
| p45 (s26c) | 0.995 | 0.994 | 0.989 | 0.992 |

- p43f is rejected (ledger `ilm-zbl-fold`): its per-row work sits in edge kernels whose time grows with N (s25n:
  water's 16-lane sum-swap 1.038, the precontract 1.013), while the two kernels it removes cost the same at every
  size, so it loses from 40,000 atoms on.
- p45 is adopted for cc 8.0 (ledger `ilm-zbl-fold-node`, `7760ff4` on the local `release/v1`). A node kernel's rows
  are atoms, and without a close pair the fold costs one flag read per thread; it gains at every size measured.
- Adding the fold's parameter to the existing lf2 message kernels changed their SASS on `sm_90` and `sm_120` too,
  where the fold is compiled out: NVVM numbers virtual registers in an order keyed to the mangled name. The committed
  form keeps each kernel as rel35 has it (its body in a `*_body.cuh`) and adds a `_zf_kernel` twin that carries the
  fold; `sm_120` `ilmlip.cu` is identical to rel35.
- Salt's step does not follow its kernel sum (0.999 against 0.978 under ncu). Its lf1 node kernels carry the fold
  inline in p45 and read 1.055 / 1.088 (backward / forward), 1.036 / 1.037 with the fold off. p45c gives them the
  plain + twin split and reads the flag per thread (each thread's own `ld.global.cg` at the kernel start instead of
  thread 0's load before the first barrier): rejected in s27 below.
- The two-warp polarisation MLP on the A100 (s25c, s26e; rel35 with `LOUP_LRSK_MLP4=0` on B): 0.983 (sto 320,000),
  0.984 (water 331,776), 0.987 (sto 78,125), 0.988 (water 81,000), 0.989 (sto 40,000), 1.002 (sto 20,480), 0.992
  (water 23,328), 0.990 (sto 10,985), 0.990 (water 11,664); 1.014-1.027 at the bench sizes (s24). p44b (host code
  only) takes it on cc 8.0 from 10,000 atoms on; s27d below.

### Screen s27 (A100-SXM4-40GB, 30 November): p45c, p44b

p45c (on p45): the lf1 node kernels as plain kernel plus fold twin, like the lf2 message kernels, and every fold twin
reads the ZBL flag per thread (an `ld.global.cg` into a register at the kernel start) instead of thread 0 into shared
memory before the block's first barrier. p45cm = p45c + p44 + p44b. Gates 11 / 11 and MD parity 8 / 8 in every
screen.

| Step | sto | salt | n3 | water |
| --- | --- | --- | --- | --- |
| p45c against p45, dt 1e-4 (three rounds) | 1.015 | 1.008 | 1.010 | 1.007 |
| p45c against p45, real dt (two rounds) | 1.011 | 1.006 | 1.010 | 1.006 |
| p45c against rel35 (two rounds) | 1.000 | 1.010 | 0.982 | 0.993 |

| p44b: p45cm against p45c (two rounds, dt 1e-4) | sto 5,000 | sto 10,985 | water 11,664 | water 23,328 |
| --- | --- | --- | --- | --- |
| b / a | 1.000 | 0.990 | 0.990 | 0.992 |

- p45c is rejected (ledger `ilm-zbl-flag-thread`). Under ncu (s27n) every fold twin is 0.2-1.4 us slower than
  p45's, the lf2 twins too, where only the flag read changed (n3's L3 backward 23.83 -> 25.00 us, water's L2 forward
  13.03 -> 13.96): the volatile load at the top of every thread costs more than thread 0's load and the barrier.
- p44b engages from 10,000 atoms and not at the bench size; adopted (`170efc7` on the local `release/v1`).

### Next

State after s23 / s24 (30 November; s24 adopted nothing). On the A100 at the bench sizes the step is, against the
unpatched library
(`efdf7c2`, products of s12, s15, s18, s19 and s23): sto 0.858, salt 0.858, n3 0.897, water 0.866 sustained at
dt 1e-4; at real dt, with the graph fix, 0.822 (sto), 0.809 (salt), 0.844 (n3) and 0.835 (water). These are products
of ratios from different sessions, not one A / B. After s18 the state was 0.874 / 0.863 / 0.903 / 0.894 (dt 1e-4).
Every kernel that takes more than 5% of a step has now been worked on; the remaining ideas below are each under
about 1% except items 3 and 4. What is left, in order of expected gain (water at 5,184 atoms, about 180 us per force
pass):

1. Done: s12 (int1 ties p521; 0.865-0.946 against the unpatched library), s13, and wtrain (above): water_zA has no
   short-range holes in the scans, runs 1.31M atoms stably and halves that step (86.8 -> 40.9 ms), at +24% force
   RMSE on normal water. wtrain2 (above) wins part of the accuracy back: zD at +16% (no dip in any scan), zG at +9%
   (one shallow O-O dip at 1.6 A). The owner chose zG (29 November); it is now the benchmarks' water_final.
2. Done: the sum-swap (p19 runs of equal sender species, p23 the fixed C1 stride), the precontract (p25-p28, p32),
   the lf1 node kernels (p29), `pol_mlp_tc4` (p31), the integrator (p24); in s20-s23 the polarisation edge kernels'
   radial sums (p35), the 32-lane sum-swap's split at three species (p37, p42), the 16-lane sum-swap's loads and
   banks (p39), the lf2 node backward's dx reads (p41). Rejected: p30 (heads staging), p33 / PF3 and before it p13 /
   p22 (the compaction), p36 (the LMAX 2 precontract's split Phase 1b, a tie), p38 (one shuffle tree for the
   precontract's forces, a tie), p40 (the row GEMM's epilogue scales in shared memory, +5% in that kernel). The heads
   and node kernels run 0.5-1.0 waves with one lane per channel, so a lanes knob would only add idle lanes. The row
   GEMM `hgemm2f_row<64>` (79 blocks, one per SM, 150 registers) has its stalls spread over the instruction stream;
   32-row tiles, split-K and p40 have each lost. `pol_bwd_q16_c2` (80 registers, 24 warps per SM, one wave) is
   bound by the register file; its 8 B spill sits outside the edge loop.
3. The compaction (water's dual kernel 19.2 us, about 10% of its kernel time, at half the DRAM bandwidth) needs
   another structure: several warps per row with the chunks' counts exchanged in shared memory before the stores
   (order kept), or no per-step compaction at all. Neither is estimated beyond "a few us on water". s24's look: the
   kernel is 13.5 us on water and 6.5-7.1 us on the others under ncu at base clock (5.1% / 2.8-3.0% of the kernel
   time); at full DRAM bandwidth water's 11.8 MB would take about 7.6 us, so a restructure is worth at most about
   1.5% on water and 1% elsewhere, and more warps per row do not shorten the critical path at sto's size (one wave
   of 46 row warps per SM now). Three prefetch forms have failed on it.
4. Tensor-core radial contraction in `pol_bwd_q16(_c2)` / `pol_fwd_q16(_c2)`. In the backward kernel the FP32 pipe is
   at 73%, and 88 of the edge loop's 221 FP32 instructions are the radial contraction (W g and W dg). Estimate for
   water: the contraction for one warp's 32 edges costs about 352 FP32 issue cycles now, against about 192 for
   3xTF32 `m16n8k8` (FP32 accuracy needs the three-term split). The results then have to be moved from the MMA layout
   to the lane layout, and that offsets part of the gain. Expected: about -4 us in the backward kernel and -2 us in
   the forward one, about 2.5-3% of water's step; sto's 4-channel form fills the MMA tiles better. Several days of
   work for both kernels and both channel forms. Owner, 29 November: not now, keep it documented (ledger
   `ilm-radial-tc`, OPEN).
5. H100: nothing is measured yet. p5, p7, p8, p19 and p23-p32 are compiled for cc 9.0 on A100 evidence alone (p17 /
   p18 are reverted). p11 (PDL) and `stage/h5_plan.txt` (gate frames, Phase 0, the compile-time patches with and
   without PDL, the A100 launch defaults one by one, the neighbour-list choices, large cells, kernel sums, prof3, with
   p33's `sm_90` library) wait for a VM; Colab has answered "Service Unavailable" to every H100 request on 28 and
   29 November (more than 230 requests by 30 November morning). Since 30 November the retry loop carries
   `stage/h6_plan.txt` instead: rel35 against k35 and the unpatched library (gate frames, ncu kernel times, the step
   at dt 1e-4 and real dt with and without PDL, large cells, prof3), with rel35's `sm_90` library.
6. Integration: the stack p1-p33 rebased onto `release/v1`'s tip `a905fa9` (D3 Options C / D, the other session's)
   without conflicts, branch `rel_p33` in `~/loup_dc/int`; the rebased diff equals the screened one. Local checks of
   its `sm_120` build (5060 Ti, scratch cache, one reservation per job and per test file): gates 11 / 11, MD parity
   8 / 8, `tests/gpu -m "not acceptance"` all files pass but `test_md_graph_reuse.py::
   test_short_calls_reuse_the_graphs_and_the_forces` (7 graph captures in the later 20 calls, the test allows 3).
   That one fails the same way, three runs each, with p33's library, with the unpatched `efdf7c2` build and with the
   release worktree's own `./libloupmd.so` and package: it predates these patches. Owner, 29 November: commit it
   here. The 35 commits are on the local `release/v1` after `a905fa9` (`ilmlip p1` ... `ilmlip p33`, tree identical
   to `rel_p33`), with the ledger section and status section 9; not pushed. Owner, 29 November: look into the
   failure. Done: the MD loop dropped graphs that a host-finished rebuild leaves valid; fixed in `06746d9` (s19
   above), the test passes.
7. Integration of s20-s23: p35, p37, p39, p41 and p42 are on the local `release/v1` after `fc63867` as `ilmlip p35`
   ... `ilmlip p42` (`3ad9750`..`79f2537`, tree identical to the screened `rel35`); pushed with `216368e` on 30 November.
8. H200 fourth round (above): the two-warp polarisation MLP gains 1.7-2.0% at ~320K atoms on all four students
   and loses 2.3-2.6% at the bench sizes. p44 (`53a0d83`, ledger `ilm-mlp2-big`) makes it the cc 9.0 default from
   40,000 atoms on. On the A100 (s25c / s26e) it gains 0.8-1.7% from about 11,000 atoms on; p44b (`170efc7`)
   makes it the cc 8.0 default from 10,000 atoms (s27d: 0.990-0.992 at 11K-23K, 1.000 at 5K).
9. s25 / s26 (above): the ZBL fold in the edge kernels (p43f) is rejected, in the node kernels (p45, `7760ff4`)
   adopted for cc 8.0: 0.981-0.987 of the step on sto, n3 and water, 0.989-0.995 at 40K-320K atoms. p45c (the lf1
   node kernels as plain + twin, the flag per thread) lost 0.6-1.5% against p45 in s27: rejected.
10. p46 (the per-step f32 compaction inside the 32-lane sum-swap, cc 8.0; sto and salt): built on p45 + p44 + p44b,
    SASS checked (`sm_120` identical), local checks and the A100 screen s28 pending.
