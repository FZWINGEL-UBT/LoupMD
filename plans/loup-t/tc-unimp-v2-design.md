# `TC-UniMP v2` (+ `TC-UniMP-Lite`): Next-Generation Conservative Student Design

> **Status:** Screen-0, Screen-1, and Screen-2 **COMPLETED & HONESTLY FALSIFIED / VERIFIED** on RTX 5060 Ti (`sm_120`, 8 Dec 2026). See [§5](#5-measured-screen-0--screen-1--screen-2-results-rtx-5060-ti-sm_120-8-dec-2026) for complete silicon measurements, verified wins, and honest architectural barriers.
> **Contract:** Strictly conservative atomistic PES ($E$, exact $\mathbf{F} = -\nabla E$, exact virial/stress), valid across NVE (`|ΔE| <= 0.03 meV/at` over 10 ps), NVT, NPT, relaxation, defects, surfaces, and 5,000 K melting.

---

## 1. Why Current `LOUPT_WS` and `TCE16c` Both Hit a Wall (Measured Root Causes)

1. **`LOUPT_WS` (`B2-V` / `B2-R`) bottlenecks:**
   - **Zero Tensor Cores on $O(N \cdot E)$ edge sweeps:** `B2-R` `a3f + a3b` consumes **64.9%** of Water `s31n20w` force time (`6.25 / 9.64 ns` B200; `114–122` regs, 18 splines/edge) and **42–45%** of STO `s31n07`.
   - **Hidden `L1_GRAM` `2 blk/SM` occupancy cliff (`loupt_ws_tc.cuh:1647,1679`):** Allocating `sDfGram[4][72][16] = 18 KB` forces `__launch_bounds__(128, 2)`, jumping `l1dg` **3.9×** (`0.400 → 1.546 ns` B200 on `s31n07`). *(Fixing this + bisecting `ws25 → ws29` immediately recovers ~1.3–1.8 ns B200 on existing `LOUPT_WS` — all comparisons below are against **bug-fixed `LOUPT_WS`**!)*
   - **3rd `L0` CSR list & heavy `nb=12` backward:** On STO Fast (`s22n36`/`s32w05`), `k0 + k0b` (`0.48–0.50 ns`) + whole-MD overhead eats `42–48%` of the step; raw `nb=12` balloons `l1b` by `+59%`.
2. **`TCE16c` (`TCE-Rad-TS`) bottlenecks:**
   - **6 separate CSR edge sweeps** (`l0f/l0b`, `longf/longb`, `l1f/l1b`), **`11–18` global `RED.E.ADD`s/edge** (`750–1,230` L2 atomic RMWs/atom on Water, blocking Verlet fusion), **`4,096 B/at` `G1`/`dG1` DRAM round-trip** forcing `CT=864` chunking, and a flat **`5.52 ns` Ada `head`** (`37%` of STO `00m`).
   - **Hidden `s=(r/rc)^2` O–H compression bug (`tce_train_core.cuh:60,358`):** Warping $s = r^2/r_c^2$ compresses Water's `0.96 Å` O–H bond `3.6×` (`w(s)=0.125` vs `w(r/rc)=0.449`, causing `+1.5–3.0 meV/Å` error), while `rc_long=5.5` is scalar-only and blind to Water's `[3.6, 5.5] Å` O–H dipoles (`D1`: `H = 12.25 ≈ O = 13.38 meV/Å`).

---

## 2. The Unified Architecture: `TC-UniMP v2` (+ `TC-UniMP-Lite`)

`TC-UniMP v2` fuses the **accuracy-per-edge** of full $O(3)$ CG tensor contractions (`TCE-Rad` + `S-F lmax=3` + `B2-R` induced fields) with **`LOUPT_WS`'s zero-atomic symmetric gather, 2-list `PART_L2` whole-MD, and fused Verlet** — eliminating `TCE`'s `4,096 B/at` `G1` traffic, `5.5 ns` head, `RED.E.ADD` scatter, and 3rd CSR list, while cutting `LOUPT_WS`'s heavy edge sweeps via Tensor Cores and shorter cutoffs.

### 2.1 Stage 1 — Local Equivariant Encoder (Zero `L0`, 1 Short CSR List `rc1`)

- **Symmetric learned pair radials (`sp1=1`):** $\phi^{(1)}_{\{z_i, z_j\}, \ell, r}(r)$ (unordered pairs: 3 Water, 6 STO, 10 Salt/HEA; degree-12 Chebyshev in warped linear $t = r/r_{c1}$, `a=2` Water / `a=0` Salt+HEA, folded into **`NI=128` rational-$d^2$ FP16 Hermite LUTs**; `α=6` on Water gives ~20 intervals across `[0.75, 1.20] Å`, `< 1e-4` deriv err). Symmetric radials cut `s1_bwd` splines `2×` (`11` `L2` / `13` `L3` once/edge).
- **Compact `C_g`-embedded atomic density (prevents `S=4` SMEM overflow):**
  $$G^{(1)}_i[\ell m, r, c] = \sum_{j \in \mathcal{N}_1(i)} \phi^{(1)}_{\{z_i, z_j\}, \ell, r}(r_{ij})\,Y_{\ell m}(\mathbf{u}_{ij})\,e_{z_j}[c]$$
  - Water (`S=2, L2`): $C_g=2$, $e_{z_j}=\mathbf{1}_{z_j}$ (`256 B` FP32/atom).
  - STO (`S=3, L3` with `Sr=L1` mask `--l1-lmax1-z 38`): $C_g=2$, `45×2 = 90` floats (`360 B` FP32/atom; `32` atoms = `15.0 KB <= 19,456 B` Ada `6 blk/SM`).
  - Molten Salt & Metal HEA (`S=4, L3` + Gaunt `(1,2,3)/(2,3,3)`): learned $C_g=2$ embedding (`360 B` FP32/atom; proven in `sf4` `8.32` Salt and `ho1` `55.3` HEA).
- **FP32 `G^(1)` default on all Acc tiers** (avoids Wave-15 16-bit replay NVE drift `+0.393/+0.435 meV/at`; 16-bit `G^(1)` restricted strictly to NVE-gated Fast Water `> 25 meV/Å`).
- **Fused `k_s1_fwd_atom` + Compact Gram (`K_v1=6, K_q1=4`):** Eliminates `G^(1)` forward DRAM traffic and fixes `LOUPT_WS`'s `L1_GRAM` `2 blk/SM` cliff (`31` Gram pairs vs `72`). Produces local energy $E^{(1)}_i$, an equivariant gate on $(\mathbf{v}^{(1)}_i, \mathbf{Q}^{(1)}_i)$, and an $O(3)$-equivariant **soft-bounded (`||B_i|| <= 16`) 16-channel FP16 sender packet $\mathbf{B}_i$**:
  - **Water / STO / Salt (Multipole Packet):** $\mathbf{B}_i = [q_{0..3}(4),\; \mathbf{p}_{0..1}(6),\; \mathbf{Q}_0(5),\; 1.0]$ (`16` floats = `32 B` FP16).
  - **Metal HEA (Vector-Dominant Packet, zero kernel change via $C$):** $\mathbf{B}_i = [q_0(1),\; \mathbf{p}_{0..4}(15)]$ (`Cv=5` $d$-band vector transport, avoiding `B2-R`'s monopole failure on HEA).

### 2.2 Stage 2 — Zero-Atomic Dual-Factor TC Contraction (`rc2`) with Melt-Safe `PACK64`

1. **Forward (`k_s2_fwd`, epilogue-fused sparse CG — `0 B` `G^(2)` DRAM traffic):**
   - Over `K=16` neighbor tiles on `4 B/edge` CSR (`col2`, L1-cached `LDG.128` on `B_j` — fixing `TCE16c`'s L1-bypass `cp.async.cg` on reused `B_j`), form:
     $$G^{(2)}_i = \sum_{j \in \mathcal{N}_2(i)} \mathbf{A}^{(2)}_{ij}\,\mathbf{B}_j^T \in \mathbb{R}^{M_2 \times N_2}, \qquad M_2 = 16\; (2s + 3p + 1d,\; 6\text{ splines}),\quad N_2 = 16.$$
   - Fuse `pair_p` (36-term joint E/F/S calibrated pair potential) into the same sweep (`NI=128` rational-$d^2$ FP16 LUT, `10.8 KB` Wat / `21.5 KB` STO / `35.8 KB` Salt+HEA — 100% L1-resident).
   - **Epilogue-fused species-shared sparse CG (`~147` nonzeros = `588 B` in `__constant__`):** Contract register-resident $G^{(2)}_i$ directly into a compact **15-component receiver field** $\mathbf{Y}_i \in \mathbb{R}^{15}$:
     $$Y_i[a] = \sum_{m, n} C[a, m, n]\,G^{(2)}_i[m, n] \quad\text{(`4 φ + 2 E + 1 T = 15` for Wat/STO/Salt; `5 E = 15` for HEA)}.$$
   - **Impact:** Drops `G^(2)/dG^(2)` traffic **`4,096 B → 0 B`**, removes `CT=864` multi-chunk launches, and shrinks `k_s2_atom` (nonlinear $O(3)$ bilinears + `vQv` + `Tr(Q^3)` + `H2` MLP + `E^(2)_i`) to a **pure-FP32 1-thread/atom kernel (`<= 3.6 KB` SMEM, `~0.28 ns` B200 / `~1.00 ns` Ada — 6–8× faster than `TCE16c` `head_v13`)**!

2. **Melt-Safe `PACK64` (`D_Y = 15` + Per-Atom Block Scale $\sigma_i$ in Slot `#15`):**
   - Packs `[B_j (32 B), dY_j_hat (30 B), σ_j (2 B)]` into **one 64 B cache line (`4 × uint4`)**, where:
     $$\sigma_j = \max\!\left(\frac{\max_a |\mathrm{d}Y_j[a]|}{64.0},\; 2^{-14}\right), \qquad \widehat{\mathrm{d}Y}_j[a] = \mathrm{fp16}\!\left(\frac{\mathrm{d}Y_j[a]}{\sigma_j}\right) \in [-64, 64].$$
   - Provides **`> 10^6×` intra-tile dynamic range** before FP16 subnormals and stays `1,000×` below FP16 overflow even during `5,000 K` STO close contacts (`28.7 eV/Å`), avoiding `+4` MMAs / `PACK96` `PD=2` overhead.

3. **Zero-Atomic Dual-Factor TC Backward (`k_s2_bwd`, `11,264 B` SMEM = `8 blk/SM` Ada, `sp2=1`):**
   - Prologue expands receiver's `(dY_i, B_i)` through constant $C$ into SMEM `sm_dG` (`2 KB`) and parity-signed `sm_Bt_pi` (`2 KB`, $\tilde{B}^\pi_i[m,a] \equiv +\pi_m \tilde{B}_i[m,a]$ with $\pi_m = (-1)^{\ell_m}$, negating $\ell=1$ rows once).
   - For each `K=16` neighbor tile $t$: 4 warp-shuffles compute $\sigma_t = \max_{j \in t} \sigma_j$; rescale $\mathrm{d}Y^{\text{tile}}_j = (\sigma_j / \sigma_t)\,\widehat{\mathrm{d}Y}_j \in [-64, 64]$; execute **6 FP16→FP32 `mma.m16n8k16`** (`2` for $\mathrm{d}G_i B_j$, `2` for $\tilde{B}^\pi_i \mathrm{d}Y^{\text{tile}}_j$, `2` for $A_{ij}\mathrm{d}Y^{\text{tile},T}_j$):
     $$\mathrm{d}A^{\text{eff}}_{ij} = \mathrm{d}G_i\,B_j + \sigma_t\left(\tilde{B}^\pi_i\,\mathrm{d}Y^{\text{tile}}_j\right) \quad\Longrightarrow\quad \mathbf{F}^{(2)}_i = -\sum_j \mathrm{d}A^{\text{eff}}_{ij}\cdot\nabla_{\mathbf{v}_{ij}}\mathbf{A}^{(2)}_{ij}$$
     $$H_i[m,a] = \pi_m \sum_{\text{tile } t} \sigma_t \sum_{j \in t} A^{(2)}_{ij}[m]\,\mathrm{d}Y^{\text{tile}}_j[a] \qquad (\text{flip }\ell=1\text{ rows of }H_i\text{ once post-loop}).$$
   - Because `sp2=1` ($\nabla_{\mathbf{r}_i} A_{ji} = +\pi_m \nabla_{\mathbf{r}_i} A_{ij}$), both force terms merge into **one `sm_dAT` writeback and one chain-rule pass**, eliminating all `RED.E.ADD` atomics and enabling Velocity-Verlet fusion in `k_s1_bwd_verlet`.

4. **Hybrid `PART_L2` TC Front-Live + Compacted Back-Skin Epilogue:**
   - Dense front-live edges (`~96%` active) run `K=16` TC tiles; sparse back-skin edges (`~2–4` active out of `~37` on `5.5 Å` Water) run a fast distance-only scan (`~14` insns / 32 edges) + `__ballot_sync`/`__popc` compaction into `sm_U` (direct SIMT eval if `n_act <= 3`, else `<= 1` packed tail tile), avoiding wasted sparse `K=16` MMAs.

5. **Silicon Crossover Law — `TC-UniMP-Lite` for Fast Tiers:**
   - `mma.m16n8k16` wins when $M_2 \times N_2 \ge 128\text{–}256$ (`16×16` Acc/Mid tiers).
   - For Fast tiers (`M2=8` `2s+2p` = 4 splines, no `Y_2`, `N2=8`, `D_Y=7+σ`, `PACK32` → $8\times 8 = 64$), forcing `M=8` onto `M=16` MMA wastes 50% of slots; **`TC-UniMP-Lite`** therefore uses **zero-atomic `LPA=8` SIMT Stage 2** (with 1-list `3.6/3.6 Å` on STO Fast, removing `k0/k0b` and the 3rd CSR list completely).

6. **Orthogonal Multipliers (Preserved & Composable):**
   - Mandatory `train_melt.xyz` + DAgger + conservative $C^2$ short-contact cap on STO finalists (`6/6` 5,000 K ramp + `<= 0.12 eV/Å` hot F).
   - `dt = 1.75–2.0 fs` Velocity Verlet on STO (`1.75–2.0×` `ns/day`); `U1-Water` / generalized reactive `E_fast` `k=3` exact-NVE r-RESPA on covalent H-bearing liquids (`2.4–2.7×` `ns/day`).
   - Contingency only: self-adjoint 1-sweep outer kernel `k_far_selfadj` (`TC-SplitPolar`) is **dropped on Water** and **deferred on STO/Salt** unless 2-hop `TC-UniMP v2` fails `< 5.8` STO or `< 8.0` Salt.

---

## 3. Calibrated Whole-MD Budget vs **Bug-Fixed `LOUPT_WS`** (`320k` STO / `331.8k` Water)

*Bug-fixed `LOUPT_WS` = `ws25` speeds + `loupt_ws_tc.cuh:1647` `L1_GRAM` `2 blk/SM` fix (`s31n07` `7.33 → ~5.85 ns`, `s31n20w` `11.44 → ~10.0 ns` B200). `TC-UniMP v2` per-edge rates are anchored to measured `TCE16c M0` (`0.095` vs `0.104 ns/edge` Ada `s2_fwd`, `0.125` `sp1` / `0.160` `sp2` `s2_bwd`), `11.0 KB` `k_s2_bwd` SMEM (`8 blk/SM` Ada), and FP32 `G^(1)` on Acc tiers:*

| Tier / System | `TC-UniMP v2` Config | Target `valid F` (meV/Å) | **B200 Exact / Whole (ns)** | **Ada Whole (ns)** | **Bug-Fixed `LOUPT_WS` (B200 / Ada)** | **Honest Speedup vs Bug-Fixed `LOUPT_WS`** |
|---|---|---:|---:|---:|---|---:|
| **STO Fast** | `Lite` 1-List `3.6/3.6` `L2d,Sr1` `LPA=8` `PACK32` | `~10–13` | `2.04` / **`2.40`** | **`9.1`** | `s14n12` `10.44` (`2.70 / 10.5`); `s32w05` `15.40` (`2.90`) | **`1.13×`** vs `s14n12` (`1.21×` vs `s32w05` @ `-30%` err) |
| **STO Acc (Short `rc2`)** | `v2` `3.6/4.2` `L3,Sr1` `N2=16,sp1` | `~5.6–6.0` | `4.20` / **`4.92`** | **`18.3`** | `s31n07` `6.39` (`~5.85 / 24.5`); `fmr2b5` `5.88` (`~8.5 / 34.5`) | **`1.19×` vs `s31n07`, `1.73×` vs `fmr2b5`** (`1.34–1.89×` Ada) |
| **STO Acc (Matched `rc2`)** | `v2` `3.8/4.5` `L3,Sr1` `N2=16,sp1` | **`~5.4–5.8`** | `4.83` / **`5.68`** | **`21.2`** | `s31n07` `6.39` (`~5.85 / 24.5`); `fmr2b5` `5.88` (`~8.5 / 34.5`) | **`1.03×` vs `s31n07` (`-0.8` err), `1.50×` vs `fmr2b5`** |
| **Water Fast** | `Lite` `3.5/4.8` `L2` `LPA=8` `PACK32` | `~24–27` | `2.86` / **`3.81`** | **`13.5`** (`5.3` `U1`) | `s15n08w` `27.36` (`4.75 / 17.5`); `s32w07w` `25.17` (`~6.40`) | **`1.25×` vs `s15n08w`, `1.68×` vs `s32w07w`** |
| **Water Acc (Short `rc2`)** | `v2` `3.5/4.8` `L2` `N2=16,sp1` *(sp2)* | **`~17.8–18.5`** | `5.15` / **`6.27`** *(6.87)* | **`22.2`** *(24.6)* | `s31n20w` `18.60` (`~10.0 / 36.5`) | **`1.59×` (`sp1`) / `1.46×` (`sp2`)** (`~2.3 ns/eff` `U1`) |
| **Water Acc (Matched `rc2`)** | `v2` `3.6/5.5` `L2` `N2=16,sp1` *(sp2)* | **`~16.5–17.5`** | `6.85` / **`8.30`** *(9.17)* | **`29.2`** *(32.5)* | `s31n20w` `18.60` (`~10.0 / 36.5`) | **`1.20×` (`sp1`) / `1.09×` (`sp2`)** + **`-1..2 meV/Å` err** |
| **Salt / HEA (`S=4, L3`)** | `v2` `C_g=2`: Salt `4.5/6.0`; HEA `5.0/3.6` (`Cv=5`) | Salt `<7.5` / HEA `<55` | `~6.8` / `~4.6` (est) | `~25` / `~17` | `V16` A100 `13.1 / 18.1` (`~6.5 / 9.0` B200 force) | **First `LOUPT_WS`-class `S=4 L3` whole-MD (`~1.5–2×` vs `V16`)** |

**Key Strategic Takeaway:** At matched `5.5 Å` with `sp=2`, `TC-UniMP v2` beats bug-fixed `LOUPT_WS` mostly in accuracy (`-1..2 meV/Å`) and only `1.09×` in speed (`1.20×` with `sp=1`). The **decisive `1.46–1.73×` single-step whole-MD speedup + lower error** comes from combining **`sp=1` Dual-Factor TC + `0 B` fused `G^(2)` + compacted back-skin** WITH **cutoff shortening (`rc2 = 4.8 Å` Water `-32%` edges; `4.2–4.5 Å` STO `-30..50%` edges)** unlocked by full $O(3)$ CG contractions + `L3 (Sr=1)`.

---

## 4. Non-Negotiable Staged Falsification Gates (Pure CUDA/C++)

### Screen-0: Silicon & Precision Micro-Falsifier (`< 1 day`, BEFORE full engine)
1. **Fix `LOUPT_WS` baseline first:** Fix `loupt_ws_tc.cuh:1647` `L1_GRAM` `2 blk/SM` cliff and bisect `ws25 → ws29` `sm_100` regression to lock the true bug-fixed `LOUPT_WS` ABBA reference on Ada + B200.
2. **Standalone `k_s2_fwd` + `k_s2_bwd` (`M2=16, N2=16, D_Y=15+σ_64`, `sp=1`, `NI=128`, compacted back-skin):**
   - `0` `ptxas` spills; `k_s2_bwd` SMEM `<= 12,288 B` (`>= 8 blk/SM` Ada); `memcheck` + `racecheck` `0` errors.
   - `float64` central-FD forces `< 1e-8`, virial `< 1e-6`, $O(3)$ `< 1e-11`, bitwise determinism `0` diff.
   - `5,000 K` STO close-contact (`28.7 eV/Å`) `σ_t` FP16 stress test: `0` NaN/Inf, `< 0.5 meV/Å` vs FP32; Water `NI=128` (`α=6`) Hermite deriv err `< 1e-4` on `r ∈ [0.75, 1.20] Å`.
   - **Speed kill gate:** On Ada `sm_89` (`331k` Water, `68.3` edges), exact `s2_fwd + s2_bwd <= 15.5 ns` (`<= 0.227 ns/edge`, `>= 20%` faster/edge than `s31n20w` `a3f+a3b`) AND compacted back-skin (`37` edges) `<= 2.2 ns` Ada (`<= 0.65 ns` B200).

### Screen-1: Representation & Accuracy Falsifier (`1–2 days`, pure-CUDA `Dual<Real>` trainer)
Run 3 decisive ablations (**`M2=16` vs `M2=32`**, **`sp2=1` vs `sp2=2`**, **shared $C$ vs per-species $C_{z_i}$**) + cutoff sweep (Water `rc2 ∈ {4.5, 4.8, 5.2, 5.5}`, STO `rc2 ∈ {3.6, 4.0, 4.2, 4.5}`) with SOAP + DAgger + `36`-term E/F/S pair calibration:
- **Water Acc:** `<= 18.5 meV/Å` at `rc2 <= 4.8 Å` **OR** `<= 17.5 meV/Å` at `rc2 = 5.5 Å` (`close_F <= 75`, `S <= 0.13 meV/Å³`).
- **Water Fast (`Lite` `3.5/4.8`):** `<= 26.5 meV/Å`.
- **STO Acc (`L3, Sr=1`, `rc2 <= 4.5 Å`):** `<= 5.80 / 4.10 meV/Å` valid/test; **STO Fast (`Lite` 1-List `3.6/3.6`):** `<= 11.5 meV/Å`.
- **STO 5,000 K Melt (`train_melt.xyz` + $C^2$ short-contact cap):** `6/6` ramp survival AND hot-snapshot force RMSE `<= 0.12 eV/Å`.
- **Molten Salt (`S=4, C_g=2, L3`):** `<= 8.0 meV/Å` (`train_big`).
- **Metal HEA (`S=4, C_g=2, L3`, `Cv=5`):** `<= 58.0 meV/Å` (`720` fr; stretch `<= 55.3`).
- **Branch/Kill Rule:** If `sp2=1` loses `> 0.6 meV/Å` vs `sp2=2` or `M2=16` loses `> 0.8 meV/Å` vs `M2=32`, promote the winner only if its Screen-0 calibrated whole-MD speed still beats bug-fixed `LOUPT_WS` by `>= 1.25×` at equal/better accuracy.

### Screen-2: Full Whole-MD & Multi-GPU Promotion Gate (`320k` STO / `331.8k` Water, B200 + A100 + Ada + 5060 Ti)
1. **Trained-Weight Parity (NEVER random weights):** `< 0.8 meV/Å` force RMSE vs FP32 trainer, mean signed force bias `< 1e-4 eV/Å`, post-`e0`-refit energy `< 0.2 meV/at`.
2. **Conservative 10 ps FP64 NVE:** `|ΔE| <= 0.03 meV/at` on 300 K & 450 K Water (`dt=0.5 fs` and `k=3` `U1`/reactive `E_fast` r-RESPA) and 600 K STO (`dt=1.0` & `2.0 fs`), enforcing `DG=1` on `L=1`/Sr and FP32 `G^(1)` on Acc tiers.
3. **ABBA Whole-MD Dominance:** Strictly Pareto-dominates **bug-fixed `LOUPT_WS`** (lower valid/test F RMSE AND `>= 1.25–1.5×` faster whole-MD) across STO Acc, Water Acc, and Water Fast on B200, A100, and Ada with `0` sanitizer errors, `0` spills, arch-gated `FFMA2`/`HFMA2`, and `LOUPT_WS_AUTOTUNE=1`.

## 5. Measured Screen-0 / Screen-1 / Screen-2 Results (RTX 5060 Ti `sm_120`, 8 Dec 2026)

### 5.1 Screen-0: Bug-Fixed `LOUPT_WS` Baseline & Kernel Microbenchmarks
1. **Verified `LOUPT_WS` `L1_GRAM` `2 blk/SM` fix (`src/train/loupt/loupt_ws_tc.cuh`):** Replaced `sDfGram[4][72][16]` (`18 KB`) with zero-SMEM warp-shuffle (`0` spills, `memcheck`+`racecheck` `0` errors), locking the honest **bug-fixed `LOUPT_WS`** 5060 Ti 500-step ABBA baselines:
   - **STO `s31n07` (`320,000` at, `6.39 / 4.37 meV/Å`):** `26.36–26.37 ns` exact / **`32.43–32.53 ns` whole-MD** (`dE = -0.011 meV/at`).
   - **Water `s31n20w` (`331,776` at, `18.60 / 18.74 meV/Å`):** `33.06–33.07 ns` exact (`l1f=5.22, a3f=9.10, a3b=9.61, l1dg=5.00, l1b=4.08`) / **`40.77–40.89 ns` whole-MD** (`dE = -0.006 meV/at`).
2. **Stage-2 & Long Silicon Microbenchmarks (`.tmp_o/tc_unimp_s0/`):**
   - `M2=16, sp=1` (`125r, 0 spills, 11,136 B` SMEM): Water `5.5 Å` `13.98 ns` exact / `17.77 ns` `PART_L2`; STO `4.2 Å` `7.04` exact / `9.59` `PART_L2`.
   - `M2=32, sp=1, perC`: Water `5.5 Å` **`28.24 ns` exact / `34.00 ns` `PART_L2`** (`2.02×` heavier than `M2=16` → **speed-killed**).
   - Zero-`rsqrt` Two-Scale `G_long` (`STO 5.5 Å, 320k`): **`2.39 ns` exact / `2.93 ns` `PART_L2`** (`0` spills, `0` `rsqrt`).

### 5.2 Screen-1: Pure-CUDA Zero-Spill Trainer & Trained Accuracy Sweep
Built a pure-CUDA/C++ `cuBLAS` + warp-tile `Dual<Real>` trainer (`.tmp_o/tc_unimp_s1/tc_unimp_train_v3_{f32,f64}_sm120`: **`0 B` stack across 85/85 kernels**, `16/16` FP64 central-FD gradchecks PASS) and swept `TC-UniMP v2/v3` across all 4 chemistries:

| System & Model (`TC-UniMP v2/v3`) | Config | Valid / Test `F` (meV/Å) | Valid / Test `E` (meV/at) | Valid / Test `S` (meV/Å³) | Screen-1 Verdict |
|---|---|---:|---:|---:|---|
| **STO Acc (`v3`)** | `L3, Sr1, M2=16, perC, 3.8/4.2+long55` | **`6.15 / 4.20`** | `0.023 / 0.018` | `0.034 / 0.031` | **Beats `s31n07` (`6.39/4.37`)** |
| **STO 1-List (`v3`)** | `L3, Sr1, M2=16, perC, 3.6/3.6+long55` | **`7.04 / 4.91`** | `0.042 / 0.035` | `0.067 / 0.065` | **Beats `s12b09` (`7.44/5.21`)** |
| **STO `shC=1` (`v2`)** | `L3, Sr1, M2=16, shC=1, 3.6/4.2` (no long) | `12.31 / —` | `0.044 / —` | `0.080 / —` | `shC=1` loses `~6 meV/Å` on 3-sp STO |
| **STO Lite (`v3`)** | `L2, M2=8, N2=8, 3.6/3.6+long55` | `10.53 / 7.73` | — | — | Matches `s14n12` (`10.44/7.39`) |
| **STO Melt (`v3`, `cap_oo=1`)** | `train_melt.xyz`, `3.8/4.2+long55` (500 ep) | `8.42 / 6.54` | — | — | Melt-trained variant (`3/6` 5,000 K ramp) |
| **Water `M2=32` (`v3`, speed-killed)** | `L3, h48, M2=32, perC, sp12, 3.6/5.5` | **`17.88 / 18.00`** | — | — | **New Water single-model F record**, speed-killed |
| **Water Acc (`v3`)** | `L3, h48, M2=16, perC, 4.2/5.5+long55` | `18.88 / 18.95` | `0.157 / 0.130` | `0.376 / 0.375` | `close_F = 71.27`; `+0.28` vs `s31n20w` |
| **Water Mid (`v3`)** | `L3, h48, M2=16, perC, 3.6/5.5` | `19.15 / 19.27` | — | — | `close_F = 76.79` (`sp12`: `18.99/19.13`, `close_F=64.69`) |
| **Water `L2 shC=1` (`v2`)** | `L2, h32, M2=16, shC=1, 3.6/5.5` | `20.90 / 20.95` | `0.141 / —` | `0.186 / —` | **Fastest `~21 meV/Å` `TC-UniMP` Water** |
| **Water Fast-Mid (`v2`)** | `L2, h32, M2=16, shC=1, 3.5/4.8` | `25.01 / 25.12` | `0.289 / —` | `0.425 / —` | Beats `s32w07w` (`25.17/25.46`) |
| **Water Lite (`v3`)** | `L2, M2=8, N2=8, 3.5/4.8` | `28.86 / 28.63` | — | — | `close_F = 76.46` |
| **Molten Salt (`v3`, `S=4, use_ez=1`)** | `L3, cg=2, M2=16, perC, 5.5/6.0` | **`7.18 / 7.11`** | `0.186 / 0.160` | `0.023 / 0.025` | **Beats V16 `sf4` (`8.32`) by `-1.14`, matches `V17` `7.16`** |
| **Molten Salt short (`v3`)** | `L3, cg=2, M2=16, perC, 4.5/4.5+long65` | `24.91 / 23.84` | — | — | **Negative:** scalar long cannot replace `rc2=6.0` |
| **Metal HEA (`v3`, `S=4, hea-vec`)** | `L3, cg=2, M2=16, perC, 5.0/3.6` | `71.38 / 69.13` | — | — | **Negative:** loses to `V16 hn1` (`58.6`) |

### 5.3 Screen-2: Full Whole-MD Engine (`src/train/tc_unimp/`), Sanitizer, 10 ps NVE & Locked ABBA Speed
Implemented the full pure-CUDA whole-MD engine (`tc_unimp_model.hpp`, `tc_unimp_s1_kernels.cuh`, `tc_unimp_s2_kernels.cuh`, `tc_unimp_md.cu`) with CUDA Conditional Graphs, 3-tier `PART_L2` neighbor lists, zero-atomic symmetric gather, SoA atom buffers (`pre1`/`dH1_s2`/`B_f32`), and warp-transposed scaled FP16 `dG1`:

- **Parity & Sanitizer:** Bitwise deterministic (`det_diffs = 0`), exact trained-weight parity (`<= 0.002 meV/Å` vs FP32 trainer: STO `6.1601`, Water Acc `18.8789`, Water `shC=1` `20.9007`/`25.0068`, Molten Salt `7.1801`), **`compute-sanitizer` `memcheck` `0` errors & `racecheck` `0` errors / `0` warnings** across STO, Water L3, Water L2, Molten Salt, and 5-step MD.
- **10 ps FP64 NVE Conservation (5/5 PASS, target `|ΔE| <= 0.03 meV/at`):**
  - STO Acc `600 K` (`2,560` at, `dt=1.0 fs`, `10,000` steps): **`ΔE = +0.0107 meV/at`**; `dt=2.0 fs` (`5,000` steps): **`ΔE = +0.0066 meV/at`**.
  - Water Acc `300 K` (`5,184` at, `dt=0.5 fs`, `20,000` steps): **`ΔE = +0.0111 meV/at`**; `450 K`: **`ΔE = +0.0112 meV/at`**.
  - Water `L2 shC=1 3.6/5.5` `300 K` (`20,000` steps): **`ΔE = +0.0133 meV/at`**.
- **6-Seed `5,000 K` STO Melt Ramp (`sto_v3_melt_capoo`, `300 → 5,000 K`, `5,000` steps, `2,560` at):** **3/6 PASS** (`T_end = 4,722–4,818 K`, `F_max = 16.3–33.0 eV/Å`), **3/6 FAIL** (`NaN` near `4,300–4,800 K` after `~700–814` rebuilds — honest partial pass; needs stronger all-pair cap or longer melt training).
- **Locked ABBA Whole-MD on RTX 5060 Ti (`sm_120`, 500 steps; 300 steps Salt):**

| System (Atoms) | Model | Valid / Test `F` | Whole-MD (`ns/at`) | Per-Kernel Profile (`ns/at`) | vs Bug-Fixed `LOUPT_WS` |
|---|---|---:|---:|---|---|
| **STO (`320,000`)** | **Bug-fixed `LOUPT_WS s31n07`** | `6.39 / 4.37` | **`32.43–32.53`** | `k0=0.77, l1f=4.86, a3f=5.12, a3b=3.75, l1dg=5.83, l1b=4.49, k0b=1.60` (exact `26.37`) | Baseline (`1.00×`) |
| **STO (`320,000`)** | `TC-UniMP v3` Acc `perC` (`3.8/4.2+long55`) | **`6.15 / 4.20`** | **`48.90`** | `lf=1.74, s1f=5.45, s1a=3.13, s2f=3.32, s2a=2.66, s2b=14.28, s1ab=7.22, s1eb=5.98, lb=2.47` | **`0.66×`** (more accurate, `1.50×` slower) |
| **STO (`320,000`)** | `TC-UniMP v3` 1-List `perC` (`3.6/3.6+long55`) | `7.04 / 4.91` | **`45.82`** | `lf=1.76, s1f=4.73, s1a=3.14, s2f=2.78, s2a=2.66, s2b=13.51, s1ab=7.21, s1eb=5.41, lb=2.51` | **`0.71×`** |
| **STO (`320,000`)** | `TC-UniMP v2` `shC=1` (`3.6/4.2`, no long) | `12.31 / —` | **`35.12`** | `s1f=4.70, s1a=2.91, s2f=3.43, s2a=2.19, s2b=8.05, s1ab=6.82, s1eb=5.42` | **`0.92×`** (proves `perC` costs `+6.23 ns`) |
| **Water (`331,776`)** | **Bug-fixed `LOUPT_WS s31n20w`** | `18.60 / 18.74` | **`40.77–40.89`** | `l1f=5.22, a3f=9.10, a3b=9.61, l1dg=5.00, l1b=4.08` (exact `33.06`) | Baseline (`1.00×`) |
| **Water (`331,776`)** | `TC-UniMP v2` `L2 shC=1` (`3.6/5.5`) | `20.90 / 20.95` | **`37.90`** | `s1f=4.69, s1a=1.62, s2f=6.01, s2a=2.18, s2b=12.77, s1ab=3.80, s1eb=3.89` | **`1.08×` faster** (`+2.3` err) |
| **Water (`331,776`)** | `TC-UniMP v2` `L2 shC=1` (`3.5/4.8`) | `25.01 / 25.12` | **`33.57`** | `s1f=4.43, s1a=1.62, s2f=4.74, s2a=2.19, s2b=10.50, s1ab=3.81, s1eb=3.81` | **`1.22×` faster** (vs `s31n20w`) |
| **Water (`331,776`)** | `TC-UniMP v3` Mid `L3 h48 perC` (`3.6/5.5`) | `19.15 / 19.27` | **`51.33`** | `s1f=5.03, s1a=3.82, s2f=5.83, s2a=3.58, s2b=15.77, s1ab=8.67, s1eb=5.48` | **`0.80×`** (`1.26×` slower) |
| **Water (`331,776`)** | `TC-UniMP v3` Acc `L3 h48 perC` (`4.2/5.5+long55`) | `18.88 / 18.95` | **`61.77`** | `lf=2.26, s1f=7.00, s1a=4.00, s2f=6.02, s2a=4.05, s2b=15.51, s1ab=9.00, s1eb=6.75, lb=3.82` | **`0.66×`** (`1.51×` slower) |
| **Salt (`216,000`)** | `TC-UniMP v3` `S=4 use_ez=1` (`5.5/6.0`) | **`7.18 / 7.11`** | **`50.94`** | `s1f=5.57, s1a=3.30, s2f=3.64, s2a=2.24, s2b=18.64, s1ab=7.43, s1eb=7.55` | **First `S=4 L=3` whole-MD** (`-1.14` vs V16 `sf4`) |

### 5.4 Honest Architectural Verdict — Why 2-Hop `TC-UniMP v3` Did Not Beat Bug-Fixed `LOUPT_WS` on STO/Water Acc Speed
The Screen-2 silicon data falsifies the original `1.25–1.59×` Acc-tier speedup projection against **bug-fixed `LOUPT_WS`** and isolates **three fundamental 2-hop vs 1-hop hardware barriers**:
1. **`perC` (`shared_c = 0`) species fragmentation in 2-hop TC backward (`+6.23 ns` STO, `+3.00 ns` Water, `+7+ ns` Salt):** Receiver-species CG weights `C_{sp_i}` require neighbor-species `C_{sp_j}` in backward, forcing `S` species-partitioned tile loops in `k_s2_m16_bwd`. Splitting STO's `21.6` edges into 3 species (`~13/4/4`) triples prologues/epilogues/back-skins (`8.05 → 14.28 ns`), yet setting `shC=1` drops STO accuracy from `6.15` to `12.31 meV/Å`.
2. **True 2-hop 3-GEMM + `64 B/edge` `PACK64` backward floor (`12.77` vs `9.61 ns` Water):** Even with `shC=1` and half the channel count (`M2=16` vs `LOUPT_WS` `M=32`), a true 2-hop MPNN backward (`da1`, `da2`, `H` = 3 GEMMs + random-`j` `64 B` `PACK64` loads) is `1.33×` heavier than 1-hop `LOUPT_WS` `a3_bwd` (1 contraction, zero random-`j` message loads).
3. **`L=3` + 2-stage atom-MLP tax (`13.0–16.1 ns` vs `LOUPT_WS` `l1dg = 5.00 ns`):** Even after SoA buffers, zero-stack streaming, hoisted Gaunt, and warp-transposed FP16 `dG1` (which cut total atom+`s1eb` time from `92.7 → 19.0 ns`), `L=3` Gaunt + 2 MLPs (`s1a + s2a + s1ab`) still cost `+8–11 ns/at` above `LOUPT_WS`'s single `L=2` atom kernel.

**What to keep & promote:**
- **Keep & merge the `LOUPT_WS` `L1_GRAM` zero-SMEM warp-shuffle fix (`loupt_ws_tc.cuh`)** — recovers `~6–7 ns` on 5060 Ti (`38.5 → 32.48 ns` STO, `48.5 → 40.83 ns` Water) with zero accuracy change.
- **Keep the `TC-UniMP v3` `S=4 L=3` Molten Salt engine (`7.18 / 7.11` @ `50.94 ns` whole-MD)** and **Water `L2 shC=1` (`20.90` @ `37.90 ns`, `25.01` @ `33.57 ns`)**, plus the **zero-spill `cuBLAS` + warp-tile trainer architecture** (`0 B` stack across 85/85 kernels) as the template for future student trainers.
- **Next architectural lesson:** To beat bug-fixed `LOUPT_WS` in **both** accuracy and speed on STO/Water Acc, future architectures should stay **1-hop / `L=2`-first** (avoiding 3-GEMM `PACK64` 2-hop backward and `perC` species-partitioning), or exploit **timestep multipliers** (`U1-Water` / reactive `E_fast` `k=3` r-RESPA `P1.1` + STO `dt=2.0 fs`).

*Related live docs:* [frontier.md](frontier.md) · [spec.md](spec.md) · [tce-and-experimental-architectures.md](tce-and-experimental-architectures.md) · [gpu-kernel-playbook.md](gpu-kernel-playbook.md) · [negative-results.md](negative-results.md) · [backlog.md](backlog.md)
