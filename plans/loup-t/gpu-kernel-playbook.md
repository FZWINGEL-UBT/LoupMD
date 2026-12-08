# Loup-T GPU Kernel & Whole-MD Engineering Playbook

> **Purpose:** Reusable CUDA hardware models, cross-GPU portability rules, Ada/Ampere microarchitecture findings, whole-MD neighbor-list/NVE recipes, and the future tiled large-cell architecture distilled from all A100, H200, B200, RTX 4000 Ada, and RTX 5060 Ti logs (Nov–Dec 2026).

---

## 1. Roofline & Issue-Slot Model (B200 / A100 / H200)

### 1.1 Executed Warp Instructions per Atom (`wi/atom`) Is the True Metric
Loup-T force kernels are **issue- and latency-bound**, not arithmetic- or DRAM-bandwidth-bound (at `<= 320K` atoms). Every kernel proposal must be budgeted in **executed warp instructions per atom (`wi/atom`)** via `ncu`/SASS census before writing code:
- **B200 (`sm_100`, 148 SMs, 1,965 MHz, 4 warp schedulers/SM):** Peak issue = `4 × 148 × 1.965 = 1,163 wi/ns`. Measured issue efficiency is **`56–60%`** (`km0` at 36.3 edges: `1,343 wi` in `2.01 ns` = `668 wi/ns`, `59%`).
- **Sub-1 ns B200 budget:** Reaching `< 1.0 ns/atom-step` on B200 requires **`<= ~670 wi/atom` total** across all kernels (and whole-MD overhead leaves even less for forces).
- **Cross-GPU scaling ratios (measured, 320K atoms):**
  - `B200 / A100 ≈ 2.00–2.08×` — tracks `SMs × clock` (`1.91×`), **not** Tensor-Core FLOPs (`7.2×`) or HBM bandwidth (`4.1×`).
  - `A100 → H200 ≈ 1.9–2.1×` (SMs × clock `1.72×`).
  - `RTX 4000 Ada (sm_89, 360 GB/s) → A100 (1,935 GB/s, 5.4× BW) ≈ 1.89–2.1×` on V16 (`1.33×` on `LOUPT_WS` `s32w05`).

### 1.2 Per-Edge vs Per-Atom Instruction Census (`5060 Ti ncu`)
| Component | Per-Edge Cost (`wi/edge`) | Per-Atom Fixed (`wi/atom`) | Breakdown & Bottleneck |
| --- | ---: | ---: | --- |
| **Layer 1 (`k1 + k3`)** | **`27.5`** (`12.1` + `15.4`) | **`345`** | `13.0` elementwise FP32 (`3.8 + 9.2`), **`0.5` `HMMA`** (`2–4%` of total), `~14` non-FP moves/int/predicates/staging. |
| **Layer 2 (`B2-V`: `k2h + k2bp`)** | **`46.0`** (`12.3` + `33.7`) | **`572`** | `k2bp` has `0` MMA (`~20` real FP32/edge for radial filters + adjoints); sender gathers are `10–13%`, rest is dependent chains & occupancy. |

**Key design consequences:**
1. **Short cutoffs shift the bottleneck from edges to per-atom work and radial sweeps:** At `12–15` edges/atom, Layer 1's `345 wi/atom` fixed stage (`~0.52 ns` B200) plus `k0 + k0b + tail` (`~0.5–0.6 ns`) rival or exceed all angular edge work.
2. **`FFMA2 == HFMA2` issue rate on B200 (`sm_100`):** Packed FP32 (`__ffma2_rn`) issues 2 FP32 FMAs per instruction — the **exact same rate** as `HFMA2` on `half2`. Dropping SIMT geometry or contractions to FP16 gains **nothing** on B200, only precision loss (`FFMA2` is default on `sm_100`: `-2.1%` to `-5.5%` on `k3` SB, `-2.3%` to `-2.7%` on Layer 2). Lower precision pays on B200 **only** on Tensor-Core operands (`1` MMA instead of `3`).
3. **Why `HMMA` is only `2–4%` of `k1`/`k3`:** Edge geometry (`rsqrtf`, radial recurrence, `Y_lm`, chain-rule derivatives) is elementwise SIMT; `tcgen05` matches `mma.sync` (`0.97–1.03×`) on dense atom GEMMs and cannot run narrow `M = NLM <= 16` edge MMAs without `4–8×` padding.

### 1.3 System-Size Regimes: Small-Cell Underfill, L2→DRAM Transition & Warp Crossover
| Regime (`N` atoms) | Hardware Behavior | Engineering Rule |
| --- | --- | --- |
| **Small cells (`~5,000` atoms)** | Under-filled big GPUs: 1 warp/atom at `72–95` regs gives `24` resident warps/SM → **`5.8` waves** on 5060 Ti (`36` SMs), **`1.9` waves** on A100 (`108` SMs), **`1.6` waves** on H100/H200 (`132` SMs). Per-atom cost is `~1.5×` slower than `320K`; heads/GEMMs run `< 1` wave. | Never hardcode 36-SM grid caps (`216`/`144` CTAs); scale caps by `SMs × resident_CTAs`. Use `64`-thread integrator blocks (`p16`) and `4`-warp `pol_mlp_tc4` (`MLP4`) at small `N`. |
| **L2 → DRAM transition (`30–50K` atoms)** | Working set exceeds L2 (`32 MB` 5060 Ti, `36 MB` Ada, `40 MB` A100, `50 MB` H100, `128 MB` B200); edge streams (`16 B/edge`) become DRAM traffic. `40K`-atom benches read **`15–20%` off** (A100 slower via tail waves; `leto` faster via L2 residency). | Always benchmark sustained throughput at **`164K–320K` atoms** (per-atom time is flat from `320K` to `5M` atoms). |
| **`N`-dependent warp-count crossover** | Measured on H200 (`sm_90`, `lrsk_pol_mlp_tc` 2-warp vs `tc4` 4-warp): **4-warp wins by `+2.3–2.6%` at `5K`**, ties at `40K` (`0.995–0.998`), and **2-warp wins by `1.7–2.0%` at `320K`** (`p44` crossover at `N = 40,000`). | Switch warp/CTA counts dynamically by `N` (`N × warps_per_atom` vs resident warps). |
| **L2 cache pollution (`LOUP_COMPACT_L2`)** | Pinning scan-once neighbor lists in L2 (`evict_last` `p22`, `24 MB` persisting L2, or `cp.async.cg` `p33`) speeds up compaction in isolation (`ncu`) while slowing the whole step by **`+1.2% to +12.2%`** by evicting active model arrays. | Always use **streaming loads (`__ldcs`)** for large scan-once neighbor lists when L2 holds model state. |

*(Sources: [deep-research-assessment-2026-12-03.md](../archive/logs/deep-research-assessment-2026-12-03.md), [loup-t-history-digest.md](../archive/logs/loup-t-history-digest.md), [ilmlip-a100-h100-kernels.md](../archive/logs/ilmlip-a100-h100-kernels.md).)*

---

## 2. Cross-GPU Portability Trap (`sm_120` → `sm_100` / `sm_80`)

Optimizations tuned on consumer GDDR Blackwell (`sm_120` RTX 5060 Ti) or Ampere (`sm_80` A100) **repeatedly reversed** on datacenter Blackwell (`sm_100` B200) and vice versa:

| Optimization / Change | `sm_120` (5060 Ti) | `sm_80` (A100) | `sm_100` (B200) | Correct Arch-Gated Rule |
| --- | --- | --- | --- | --- |
| **`V12-8` (`k0b` branchless `PAIR_ZT`)** | — | **Win** (`-0.018..-0.027 ns`) | **Loss** (`+0.009..+0.016 ns`) | Gate `PAIR_ZT` to `sm_80`; `sm_100` keeps `!same_sp` skip. |
| **`V24-K1` (`LOUPT_WS_B2R_H2`, `__hfma2` splines)** | **Win** (`-6%`) | **Win** (`-2.0..-2.3%`, `-0.11..-0.17 ns`) | **Loss** (`+0.025 ns`) | `0` on `sm_100` (`FFMA2 == HFMA2`), `1` on `sm_80`/`sm_120`. |
| **`V24-K2` (`L=1` `LOUPT_WS_FUSE_DG`)** | **Win** (`-2.4..-6.0%`, 7/7) | **Win** (when `!b2v_tl`) | **Loss** (`+0.033..+0.044 ns`) | `1` on `sm_120 L=1` & `sm_80 !b2v_tl`; `0` on `sm_100`. |
| **`V23-K1` (`B2-R`/`B2-P` `LDG` vs SMEM splines)** | `B2RG_LDG=1` **-19.6%**; `B2RB/P=1` win | `B2RG_LDG=0` **-0.16..-0.23 ns**; `B2RB/P=1` **-0.03 ns** | `B2RG_LDG=1` **-0.04 ns**; `B2RB/P=0` **-0.09..-0.13 ns** | Split `B2RG_LDG` (`sm_100+` only) vs `B2RB/B2P_LDG` (`sm_80`/`sm_120`). |
| **`V10-2`/`V14-4` (`USE_HFMA2` in `l1_bwd_l2`)** | Win (`C0=0`) | **Loss** (`C0>0`: `+0.085 ns`); Win (`C0=0`: `-0.119 ns`) | **Win** (`warp=0` STO, `C0=0` Wat) | `(C0 == 0 && cc >= 8) \|\| (warp == 0 && cc >= 10)`. |
| **`V11-3`/`V12-2` (`STAGE_SPI` in `l1_bwd_l2`)** | — | **Loss** (`+0.024..+0.139 ns`) | **Win** (`-0.006..-0.022 ns`) | Gate `STAGE_SPI` to `sm_100` only; `sm_80` keeps `spi`/`spj` in regs. |
| **`ws25 → ws27` (`V26–V33b` tuned on `sm_120`)** | Local wins across all models | **Win** (`-2% to -5%` heavy models) | **Regression `+6% to +18%`** (`s14n12` `2.70 → 3.19`, `s12b12` `3.35 → 3.83`, `s23n05w` `3.06 → 3.44 ns`) | Unattributed `sm_120` tuning leak (`l1f`/`l1dg`/rebuild); **must bisect & arch-gate on `sm_100`**. |

### Mandatory Portability Protocol
1. **Arch-gate every micro-optimization** (`#if __CUDA_ARCH__` / runtime `cc_maj`) unless verified by **same-GPU, opposite-order (ABBA) A/B** on all target SKUs (`sm_80`, `sm_89`, `sm_100`, `sm_120`).
2. **Use load-time autotuning (`LOUPT_WS_AUTOTUNE=1`, `U7`/`E6`):** Micro-benchmark eligible kernel flags at model load (warmup + multiple timed runs, take median, require `>= 1.5%` margin over default, cache by `(GPU, arch_hash)`). Never rely on single-shot timing (MTP-GPU `P1` suffered `20–39%` mis-selections on single-shot autotuning).
3. **Compile & sanitizer gates:** Every release build must check `ptxas -v` (track register/spill budgets), `cuobjdump -sass` (verify untouched archs stay bit-identical), and `compute-sanitizer` (`memcheck` with CUDA graphs **on**, `racecheck` with graphs **off**).

*(Sources: [loup-t-ideas-to-try.md](../archive/logs/loup-t-ideas-to-try.md#L897-L902), [L1105-L1121](../archive/logs/loup-t-ideas-to-try.md#L1105-L1121), [L1559](../archive/logs/loup-t-ideas-to-try.md#L1559), [loup-t-history-digest.md](../archive/logs/loup-t-history-digest.md#L790), [L838-L842](../archive/logs/loup-t-history-digest.md#L838-L842).)*

---

## 3. Ada (`sm_89`) / Ampere (`sm_86`) Hardware Rules (`TCE1–16c`)

Verified on `murphy`/`leeloo` (RTX 4000 Ada `sm_89`, `36 MB` L2, `102,400 B` max SMEM/SM) and `coraline` (`sm_86`) across `TCE1–TCE16c` (pushing `TCE-Rad-TS M=1` from `50.8 → 22.4 ns/at` on `sm_89` with `0` spills and `10/10` clean wins):

1. **`ReservedSmemPerBlock = 1,024 B/blk` → `5 blk/SM` Cutoff Is `<= 19,456 B`:**
   - Ada reserves `1,024 B` of driver SMEM per resident block (`5 × (19,456 + 1,024) = 102,400 B`).
   - `head_fwd_bwd_v13<1>` at `20,416 B` dropped to `4 blk/SM`; replacing `+4` SMEM padding with bank-conflict-free **XOR swizzle** `g1_idx(row, idx) = idx ^ ((row & 15) << 2)`, shrinking `pv`/`pq`, and removing `X_bwd` via direct `h2_pack` cut SMEM to **`19,200 B`**, unlocking **`5 blk/SM`** and winning `10/10` (`-1.76%` to `-5.38%`).
2. **`cudaSharedmemCarveoutMaxL1` Collapses SMEM to `8 KB` (`+250%` Slowdown):**
   - Setting `MaxL1` on **any** kernel with non-zero SMEM (even `1,152 B + 1,024 B` reserved) drops Ada's SMEM carveout to `8 KB`, collapsing occupancy from `16 blk/SM → 3 blk/SM` (`+250%` slowdown). Always leave default carveout on small-SMEM kernels (use `MaxShared` only on large-SMEM kernels).
3. **`L1::no_allocate` (`ldg.cs`) Eviction Hazard:**
   - Using `ldg.cs` (`tce_ldg_cs_u32`) on neighbor-list arrays (`col0`/`col1`) evicts reusable lists across steps (`l0_fwd`) and between `l1_fwd` and `l1_bwd`. Keep normal cached loads on `col0`/`col1` and restrict **`cp.async.cg` / `LDGSTS` strictly to single-use tensors like `dG1`**.
4. **Fire-and-Forget `RED.E.ADD.F32` Beats Synchronous `LDG.E.128` RMW:**
   - Replacing `l0_bwd_v7`'s constant-folded `M0+4` SMEM + fire-and-forget `RED.E.ADD.F32` with synchronous `float4 F_out[i]` `LDG.E.128` RMW + runtime XOR indexing (`m0 ^ sp_j`, `+48` insns/edge) regressed `l0_bwd` by **`+5.8% to +26.9%`**. Similarly, `RED.E.ADD.F16x2` / `RED.E.ADD.F32` in `l1_bwd_v9+` eliminated all `ATOM` stalls.
5. **Folded `(1 - s(t))²` Hermite LUT (`TCE12`):**
   - Pre-folding the smooth cutoff envelope `w² = (1 - s(t))²` directly into the `K = 64` cubic Hermite table (`max err 7.38e-5` on `s >= 0.02`) eliminates all per-edge envelope algebra (`w, w2, dw`) across all 6 forward/backward edge sweeps (`-5.0%` to `-10.4%` end-to-end).
6. **L2-Resident Chunking (`CT = 864`) & Spill-vs-Occupancy Trade-Off:**
   - Chunking atom-tiles to `CT = 864` keeps intermediate `G`/`dG` resident in Ada's `36 MB` L2, cutting end-to-end time **`-10.3% to -15.2%`** vs unchunked (and beating `CT = 432, 576, 1296, 1440, 2160`).
   - Do not blindly relax `__launch_bounds__` to eliminate minor non-inner-loop spills: `LOUPT_WS_SPILL_FIX` zeroed `86` `ptxas` spill entries on `sm_89` but slowed whole-MD by `+0.01–0.04 ns/at` due to lower occupancy.

*(Source: [loup-t-ideas-to-try.md](../archive/logs/loup-t-ideas-to-try.md#L1436), [L1524-L1527](../archive/logs/loup-t-ideas-to-try.md#L1524-L1527), [L1606-L1676](../archive/logs/loup-t-ideas-to-try.md#L1606-L1676).)*

---

## 4. Whole-MD, Neighbor Lists & NVE Conservation

### 4.1 Whole-MD Engine Architecture (`LOUPT_WS` V17–V33b)
Force-only benchmarks hide `20–35%` of real MD cost once kernels reach `1–3 ns/atom-step`. Always optimize and report **whole-MD time** (force kernels + skin edges + integration + `pos_s` refresh + amortized rebuilds + graph sync):
- **GPU-resident CUDA Conditional Graph (`V20–V21`):** `WHILE` + `IF(h_reb)` + `IF(h_force)` eliminates per-step host-sync round trips.
- **3-tier neighbor lists + `PART_L2` Front-Live / Back-Skin CSR (`V22–V23`):**
  1. **Outer bin rebuild:** Fine **`r_outer / 2.0` bins** with sphere-trimmed stencil (no bitonic distance sort; `bin_pos.w`-packed `k_md_fill_outer` → `-12% to -16%` outer rebuild time).
  2. **Inner filter (`V33b-MD`):** `32` lanes/atom, `2×` double-fetch, coalesced `128 B` smem flushes (`k_md_filter_multi` `2.64 → 2.25 ms`), building tight per-layer lists (`L2`, `L1`).
  3. **`PART_L2` CSR partitioning:** Partitions each L2 row into front-live (`r <= rc2`) and back-skin edges, cutting Water L2 skin tax **`-29% to -40%`** (`-0.55 to -0.87 ns` A100) and overall Water rebuilds **`-45%`** (`0.991 → 0.545 ns` B200).
- **Fused Verlet integration (`V25-MD2b`, `V33-MD2`):** Because `LOUPT_WS` is zero-atomic, each atom's final force is complete inside its own thread in the last backward kernel (`l1_bwd` or `k_ws_tail_lpa8`). Fusing leapfrog kick+drift, skin check, and `pos_s` update there removes 1 kernel launch and force read/zero traffic.

### 4.2 Optimal 3-Tier Skins (`outer / L2 / L1`)
| System & Mode | Optimal Skins (`Å`) | Critical Physical / Performance Note |
| --- | --- | --- |
| **SrTiO₃ (600 K NVE)** | **`2.00 / 0.45 / 0.25`** | **Lattice-shell trap:** Raising L1 skin from `0.25` to `0.45 Å` pushes `3.60 + 0.45 = 4.05 Å` across the **`3.905 Å` STO lattice shell**, inflating L1 edges `1.15× → 1.35×` (`+0.047 ns` B200 / `+0.097 ns` A100 on `s21n20`). Never exceed `0.25 Å` L1 skin on `rc1=3.6` STO. |
| **Water (300 K NVE, `dt=0.5 fs`)** | **`2.50 / 0.85 / 0.40`** | Verified optimal on both V24 and V33b; beats tighter `2.50/0.60/0.30` (`+0.066/+0.123 ns`) and wider `2.50/1.15/0.45` (`+0.117/+0.295 ns`). |
| **Water (`U1-Water` `k=3` r-RESPA, `dt_out=1.5 fs`)** | **`3.00 / 1.05 / 0.50`** | Wider outer step (`1.5 fs`) favors slightly wider skins (`17.139` vs `17.187` at `2.50/0.85/0.40` and `17.506 ns` at `3.40/1.25/0.55`). |

### 4.3 Precision, NVE Conservation & Timestep Rules
1. **`DG=1` is mandatory for `lmax=1` NVE conservation:**
   - `lmax=1` at `DG=2` leaks **`+0.365 meV/at`** (`s32w02w`, 10 ps NVE) and `+0.0859 meV/at` (`s31n05`); forcing **`DG=1`** restores `+0.060` and `-0.0064 meV/at`.
   - `lmax=2` runs clean at **`DG=2`** (`|dE| <= 0.009 meV/at` STO, `<= 0.031 meV/at` Water).
2. **Trained-weight precision & `e0` refit:** Always gate precision on **trained weights** (random weights understate error `2–8×`), verify mean signed force error (TC FP32 truncation), keep energy/virial reductions in FP64, and refit per-species `e0` after FP16 rounding (`1.0–2.2 → 0.03–0.2 meV/at`).
3. **Exact-NVE timestepping:**
   - **Homogeneous stiff crystals (STO, no H):** Plain Velocity Verlet at **`dt = 1.75–2.0 fs`** gives `1.75–2.0×` `ns/day` with `|dE| <= 0.010 meV/at` (`sm_86`, 10 ps) / `+0.012–0.018` (`sm_89`).
   - **Covalent / H-bearing molecular liquids (Water):** Require `U4` timescale pre-screen `tau_slow / tau_fast >= 2.50`. `U1-Water` intramolecular splitting (`tau_res / tau_intra = 4.62`) enables exact-NVE **`k=3` (`0.5 / 1.5 fs`) r-RESPA** (`2.37–2.77×` verified `sm_89`, `|dE| <= 0.006 meV/at` at `331K` atoms).

### 4.4 Verified `sm_120` Kernel & Trainer Findings (`LOUPT_WS` + `TC-UniMP v3`, 8 Dec 2026)
1. **`LOUPT_WS` `L1_GRAM` `2 blk/SM` fix (`src/train/loupt/loupt_ws_tc.cuh`):** Eliminating `sDfGram[4][72][16]` (`18 KB`) via zero-SMEM warp-shuffle (`0` spills, `0` sanitizer errors) drops RTX 5060 Ti whole-MD on `s31n07` (`320k` STO) to **`32.43–32.53 ns`** (`26.37 ns` exact) and `s31n20w` (`331.8k` Water) to **`40.77–40.89 ns`** (`33.06 ns` exact).
2. **AoS-to-SoA + Warp-Transposed Scaled FP16 `dG1` (`15×` DRAM Write Drop in 1-Thread/Atom Kernels):** Writing `[N, 135]` FP32 `dG1` from a 1-thread/atom kernel creates `135 × 32 B = 4,320 B/at` of uncoalesced 32 B sector traffic (`~11.4 ns` on 5060 Ti). Converting atom-to-atom tensors (`pre1`, `dH1_s2`, `B_f32`) to 32-aligned SoA `[D, N_stride]` and warp-transposing `dG1` into melt-safe scaled FP16 `uint4` (`[CG_EFF, N, 6/4]`, `288 B/at` coalesced) cut `k_s1_atom_bwd` by **`-4.1 to -5.1 ns`** and `k_s1_edge_bwd` by **`-1.3 to -3.4 ns`** at `<= 0.002 meV/Å` parity delta and `+0.0066..+0.0133 meV/at` 10 ps FP64 NVE drift.
3. **Avoid Dynamic Indexing of Per-Thread Register Arrays (`#pragma unroll 1` Trap):** Indexing `pre[H]` or `dpre[H]` inside an unrolled-1 loop forces `nvcc` to place the entire array in local DRAM stack (`224–480 B` frame, `~4,000` local ops/atom). Keep static `#pragma unroll` `float4` chunks (and transposed `W1_2_T` for backward) + hoisted Gaunt `(1,2,3)/(2,3,3)` loops (`6×` fewer iterations) to hold atom kernels at `~0` stack.
4. **Zero-Spill `cuBLAS` + Warp-Tile `Dual<Real>` Trainers:** Moving atom MLP forward/backward to `cuBLAS` GEMMs and keeping edge kernels in warp-tile registers achieves **`0 B` stack across 85/85 trainer kernels** (`cuobjdump --dump-resource-usage`) and `16/16` FP64 gradchecks, enabling ~20× faster model sweeps than naive per-atom scalar trainers.
5. **Sub-Warp Lane Count on Zero-`rsqrt` Scalar Long Sweeps (`k_long_fwd/bwd`):** On `~55`-edge STO `5.5 Å` lists, **`8` lanes/atom** (`16` atoms/CTA: `1.74 + 2.47 = 4.21 ns`) beat `16` lanes/atom (`2.02 + 3.29 = 5.31 ns`, `+1.04 ns` slower due to warp-tail waste and halved atoms/CTA).

*(Sources: [loup-t-ideas-to-try.md](../archive/logs/loup-t-ideas-to-try.md#L834-L843), [L893-L904](../archive/logs/loup-t-ideas-to-try.md#L893-L904), [L989](../archive/logs/loup-t-ideas-to-try.md#L989), [L1001](../archive/logs/loup-t-ideas-to-try.md#L1001), [L1235](../archive/logs/loup-t-ideas-to-try.md#L1235), [L1337-L1345](../archive/logs/loup-t-ideas-to-try.md#L1337-L1345), [L1409-L1423](../archive/logs/loup-t-ideas-to-try.md#L1409-L1423), [tc-unimp-v2-design.md](tc-unimp-v2-design.md#5-measured-screen-0--screen-1--screen-2-results-rtx-5060-ti-sm_120-8-dec-2026).)*

---

## 5. Future Design: Tiled Large-Cell PCIe Bus-Bound Engine

*(Extracted in full from [fast-student-redesign.md §12](../archive/logs/fast-student-redesign.md#L2066-L2124) so it is preserved when FSR is archived. All figures are engineering estimates prior to implementation.)*

### 5.1 Why Standard Host-List / Host-State Tiling Fails for Loup-T
For slow models like MACE (`~2 µs/atom-step`), PCIe traffic is invisible. For `5–10 ns/atom-step` Loup-T students, **the problem is the PCIe bus, not RAM capacity**:
- **Raw bytes/atom (0.5 Å skin):** `28–58` edges/atom (`280–470 B` at `8 B/edge` host lists) + two-hop inter-tile state (`dSend 64–80 B + dVr 48 B + dXmb 64 B + dVsb/dVrb 96–192 B = 350–550 B`) + base `x/v/f/type` (`~100 B`) + in-flight tile working memory (`2–3 KB/atom`).
- **PCIe bottleneck:** At `~25 GB/s` (PCIe 4 ×16 / PCIe 5 ×8), moving `1–1.5 KB/atom-step` costs **`40–60 ns/atom-step`** — `3–5×` slower than the `5–10 ns` A100 model; overlap alone cannot hide it.
- **Model-bound bus budget:** `<= 25 GB/s × t_model` → **`<= 250 B/atom-step` on A100** (`10 ns`), **`<= 600–750 B/atom-step` on 5060 Ti** (`25–30 ns`).

### 5.2 Four-Part Design (`1–1.5 KB` → `60–120 B/atom-step`)
1. **No neighbor lists over the bus:** Rebuild each tile's list on the device from a cell list (`28–52` edges/atom, `~1–2 ns/atom`). Where lists must persist across the skin's lifetime, order atoms along a space-filling curve and store neighbors as **16-bit offsets from the tile base** (`2 B/edge` instead of `8 B/edge` → `~80 B/atom`, fitting `~200M` atoms on a 16 GB card without host lists).
2. **Halo-only layer state:** A two-hop model needs Layer-1 outputs and adjoints only where another tile reads them — an `rc2 (~3.7 Å)` shell at the tile faces (`~10%` of atoms in `1M`-atom tiles, shrinking `~500 B → ~50 B/atom`). With LoupMD's wavefront row pool, the band stays on the device (`~0.1 KB/atom`) and never crosses PCIe.
3. **Narrow types:** Layer outputs and adjoints in **FP16/BF16**; positions as **float32 offsets from the tile origin**; forces float32 back.
4. **Stream only what changes:** Run the integrator on the device per tile; stream only `x` and `v` in/out (`types` once) = **`~50–60 B/atom-step`** (`~2.5 ns` at `25 GB/s`), double-buffered behind the previous tile's compute.

**Result:** **`~60–120 B/atom-step`** across PCIe (inside both A100 and 5060 Ti budgets), with host RAM as the sole capacity limit (`~0.15–0.2 KB/atom` on host).

### 5.3 Projected Capacity Table
| Tiling Mode | Device / Atom | Host / Atom | 5060 Ti (`16 GB` VRAM, `38 GiB` RAM) | A100 (`80 GB` VRAM, `512 GB` RAM) |
| --- | --- | --- | ---: | ---: |
| In-core (whole cell) | `2.5–3.5 KB` | — | `~5M` | `~25–30M` |
| Two-hop, plain tiled, all on device | `~0.9 KB` | — | `~15M` | `~80M` |
| Two-hop, plain, host lists + host state | slots | `0.8–1.0 KB` | `~25M` | `~300M` |
| Two-hop, wavefront, host lists | band `0.05–0.1 KB` | `0.4–0.5 KB` | `~40M` | `~400M+` |
| One-layer, plain, host lists | slots | `0.55–0.6 KB` | `~45M` | `~450M` |
| **One-layer, device-rebuilt lists** | **slots** | **`0.1–0.15 KB`** | **`~150–200M`** | **`~2–3B`** |

### 5.4 Failure Modes & Implementation Sequence
- **Where it breaks:**
  - **Small tiles (`~65K` atoms):** Two-hop halo grows to `~60%` extra Layer-1 work; keep tiles large (`~1M` atoms, `~3 GB` working memory) so the halo stays `~10%`.
  - **Multi-step communication-avoiding tiles (`k × (rc + rc2)` halo):** Recomputation exceeds bandwidth savings for two-hop models (viable only for 1-layer models with very large tiles).
  - **NVLink-C2C hosts (GH200, `~450 GB/s`):** Even unoptimized `1–1.5 KB` host modes become model-bound.
- **Staged implementation steps:**
  - **(a)** Pinned host↔device bandwidth microbenchmark on `leto` + fake `5 / 10 / 25 ns` compute kernel overlapping `60–120 B/atom-step` double-buffered `x/v/f` + device cell-list rebuild.
  - **(b)** Add `Loup-T` as a `libloupmd` model class (1-layer first: independent tiles, no wavefront).
  - **(c)** Add device list rebuild + 16-bit offset lists to LoupMD's tiled engine.
  - **(d)** Add 2-hop halo-only FP16 state & wavefront band on the existing row pool.
  - **(e)** Measure actual capacities and throughput against the table above.
