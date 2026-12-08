# Next-Generation ≥ 2× Student Architecture Proposals (Adversarial Review, 8 Dec 2026)

This note stress-tests the three candidate ≥ 2× paths beyond `Loup-T` (`LOUPT_WS` with `B2-R`/`B2-V`, `FMR-3`, `U1-Water` r-RESPA, and DAgger) against our empirical `ws29` Modal B200/A100 logs, `sm_89` (`murphy`) measurements, SASS/NCU opcode censuses, and archive geometry studies ([loup-t-ideas-to-try.md](loup-t-ideas-to-try.md), [fast-student-redesign.md](fast-student-redesign.md)).

## Executive Summary

| Proposal | Verdict | Projected / Verified Speedup vs `Loup-T` | Scope & Applicability | Why it wins or dies |
|---|---|---|---|---|
| **1. `Loup-T-DF` — Direct-Force Equivariant Student** | **KILLED ON SCREEN (8 Dec 2026)** | Prototype `73.5–82.6 ns/at` (`10.4–11.7×` slower vs `7.082 ns/at` `LOUPT_WS` on RTX 5060 Ti); Amdahl ceiling breaks `>= 1.7×` once `rc/lmax` widened | **Killed** (see [Section 5](#5-experimental-screen-loup-t-df-prototype-results-rtx-5060-ti-8-dec-2026)) | Fails the `<= +10%` force RMSE gate by `3.4–4.9×` on STO (`60.4–64.4` vs `17.57 meV/Å` at `rc=3.8 Å`; `33.2` vs `6.76 meV/Å` at `lmax=2, rc=4.5 Å`) and `~50%` at 200 ep on Water (`47.0` vs `31.17 meV/Å`). Widening cutoff/angular order to chase accuracy makes forward-only runtime slower than conservative `s32w05` (`7.082 ns/at`). |
| **2. Generalized Fast–Slow Splitting + Exact-NVE r-RESPA (`E_fast` + `Loup-T`)** | **VIABLE (covalent / molecular)** | **`2.37–2.68×` verified** on Water (`sm_89`), **`~2.4–3.0×`** projected for covalent liquids / polymers / MOFs | **Exact NVE, NVT, NPT** where fast bond modes exist (`tau_slow / tau_fast >= 2.5`) | Evaluates tiny short-range 2B+3B bonded terms every `0.5 fs` and slow `Loup-T` every `1.5–2.0 fs`. **KILLED for homogeneous crystals like SrTiO₃** (`tau_far / tau_near = 1.10`; use plain `dt = 2.0 fs` Velocity Verlet instead). |
| **3. B200 Block-Sparse Spatial Tensor-Core ("FlashAttention for MLIPs")** | **KILLED ON REVIEW** | Negative to neutral (`7.4–25×` pair bloat) | N/A | `.tmp_o/v16/celltile/pairfrac.py` + `ncu` SASS census already falsified both dense 3D cell tiles (`3–13.5%` fill multiplying `13.0` elementwise FP32 warp-insns/edge by `7–25×`) and cell-center polynomial GEMMs (`165 × 16 = 2,640` cols, catastrophic FP16 cancellation). |

---

## 1. Idea 1 — Direct-Force `Loup-T-DF` (NVT / NPT Sampling)

### 1.1 Empirical B200 Bottleneck Data (`ws29` Modal Logs)

Measured from `RESULT_WS` and `RESULT_WS_MD` pass-1 records in `ws29a_b200_20261206-171528` (`320,000`-atom SrTiO₃) and `ws29b_b200_20261206-171935` (`331,776`-atom Water). Here `fwd = k0 + l1f + a3f`, `bwd = a3b + l1dg + l1b + k0b`, `reb+i = reb_amort + integ`, and `DF_proj` estimates single-pass whole-MD as `1.05 * fwd * (force_skin / kernel) + reb+i + 0.5 * sync_overhead`:

| System & Model | `kern` (`ns/at`) | `fwd` (`ns/at`) | `bwd` (`ns/at`) | `bwd` Share | `whole_md` (`ns/at`) | `force_skin` (`ns/at`) | `reb+i` (`ns/at`) | `DF_proj` (`ns/at`) | Projected Whole-MD Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STO `s21n20` | 0.923 | 0.451 | 0.550 | 59.5% | 1.224 | 0.986 | 0.183 | ~0.716 | **1.71×** |
| STO `s32w05` | 2.315 | 0.953 | 1.453 | 62.8% | 2.900 | 2.587 | 0.228 | ~1.388 | **2.09×** |
| STO `s32w06` | 3.233 | 1.373 | 1.952 | 60.4% | 4.187 | 3.715 | 0.263 | ~2.023 | **2.07×** |
| STO `s32w17` | 6.023 | 2.487 | 3.629 | 60.2% | 6.798 | 6.414 | 0.228 | ~3.087 | **2.20×** |
| STO `s32w09` | 6.536 | 2.639 | 3.990 | 61.0% | 7.881 | 7.455 | 0.264 | ~3.505 | **2.25×** |
| Water `s32c02w` | 2.631 | 1.072 | 1.630 | 61.9% | 3.810 | 3.155 | 0.591 | ~1.972 | **1.93×** |
| Water `s32w07w` | 5.932 | 2.747 | 3.259 | 54.9% | 7.361 | 6.685 | 0.597 | ~3.888 | **1.89×** |
| Water `s32w08w` | 8.358 | 3.185 | 5.241 | 62.7% | 10.156 | 9.319 | 0.732 | ~4.514 | **2.25×** |
| Water `s31n20w` | 9.642 | 4.148 | 5.574 | 57.8% | 11.441 | 10.616 | 0.723 | ~5.570 | **2.05×** |

Because backward sweeps (`a3b + l1dg + l1b + k0b`) account for **`54.9%–62.8%`** of kernel time across all main `B2-R`/`B2-V` shapes, eliminating backward passes puts **`~1.9–2.25×` whole-MD speedup** directly on the table without touching neighbor lists or cutoffs.

### 1.2 Concrete Hybrid Architecture

Keep an **exact conservative short-range core** (`ZBL` + tabulated pairwise `pair_p` repulsive/dispersion spline) for close-contact safety and exact short-range action–reaction, paired with a **single forward pass** of the `Loup-T` backbone (`k0 + l1f + a3f`):
- **Zero backward storage & zero backward edge sweeps:** No `dG`, `dS0`, `dL0sc`, or activation saves between kernels; no backward geometry recomputation; no `atomicAdd` scatter (`l1_bwd` / `b2r_bwd` / `k0b` completely removed).
- **Two Equivariant Force/Stress Head Designs:**
  - **Variant 1A — Atom-Vector Head + Global COM Subtraction + Symmetric $l=0/2$ Stress Head (Fastest):**
    - Compute scalar gate weights $\alpha_c(h_i)$ from the final invariant atom state $h_i$, and combine existing equivariant $l=1$ vector channels from Layer 1 and `B2-R` ($\mathbf{v}_{i,c} \in \{ \mathbf{v}_r, \mathbf{d}_1, \mathbf{d}_2, \mathbf{E}_i, \mathbf{Q}_i \cdot \mathbf{v} \}$):
      \[
      \mathbf{F}^{\text{ML,raw}}_i = \sum_c \alpha_c(h_i)\,\mathbf{v}_{i,c}, \qquad \mathbf{F}^{\text{ML}}_i = \mathbf{F}^{\text{ML,raw}}_i - \frac{1}{N}\sum_{j=1}^N \mathbf{F}^{\text{ML,raw}}_j.
      \]
    - Global mean subtraction guarantees exact zero net drift / center-of-mass momentum conservation at negligible cost (one warp/block reduction).
    - Emit per-atom symmetric virial/stress for NPT via invariant scalar pressure + equivariant $l=2$ symmetric traceless quadrupoles $\mathbf{Q}_{i,c}$:
      \[
      \boldsymbol{\sigma}^{\text{ML}}_i = c_0(h_i)\,\mathbf{I} + \sum_c \beta_c(h_i)\,\mathbf{Q}_{i,c}.
      \]
  - **Variant 1B — Antisymmetric Pairwise Edge Force in `B2-R` Forward Sweep:**
    - Predict scalar pairwise magnitudes/weights directly along each undirected edge $(i,j)$ during the `B2-R` forward sweep so $\mathbf{f}_{ij} = -\mathbf{f}_{ji}$ by construction.
    - Guarantees exact Newton's 3rd law and exact pairwise virial $\mathbf{W} = \frac{1}{2}\sum_{i,j} \mathbf{r}_{ij}\otimes \mathbf{f}_{ij}$ in a single pass, at slightly higher forward register/compute cost than 1A.

### 1.3 Training Recipe & Scope Contract
- **Training loss:** Exact teacher force MSE + teacher energy (if scalar `E_i` head kept) + virial/stress MSE (for Variant 1A/1B NPT compatibility), optionally regularized with finite-difference curl / Jacobian symmetry $\mathbb{E}[\|\mathbf{J}_{ij} - \mathbf{J}_{ji}^T\|^2]$ on sampled training pairs to suppress non-conservative rotational modes, plus existing `DAgger` (`dag250`) + `train_melt` frames for high-$T$ robustness.
- **Strict Scope Gate:** Explicitly restricted to **NVT / NPT / local relaxation** workflows (and potentially outer step of Langevin MTS). **Never claim NVE conservation.**

### 1.4 Kill Criteria (`Loup-T-DF`)
1. Matched-backbone validation/test force RMSE degrades by **`> 10%`** vs conservative `Loup-T`.
2. Species-resolved temperatures ($T_{\text{O}}$ vs $T_{\text{H}}$ in Water; $T_{\text{Sr}}, T_{\text{Ti}}, T_{\text{O}}$ in STO) diverge by **`> 5 K`** under Bussi or Langevin NVT (equipartition violation from non-conservative curl).
3. Equilibrium observables (RDF peaks, self-diffusion, or 300 K NPT density) drift outside the teacher uncertainty band.
4. Whole-MD speedup on B200 is **`< 1.7×`** at matched backbone.

---

## 2. Idea 2 — Generalized Fast–Slow Splitting + Exact-NVE r-RESPA (`E_fast` + `Loup-T`)

### 2.1 Verified Proof-of-Concept (`U1-Water` Baseline)

Already implemented and verified in `loupt_ws_md.cuh` (`loupt_ws_respa_sm89`, [loup-t-ideas-to-try.md](loup-t-ideas-to-try.md#L1409-L1423)):
- **Timescale Separation (`U4 + U1` audit, Water NVT 300 K):** Analytic `U1-Water` intramolecular O–H/H–O–H forces give `RMS(F_intra) = 0.7618 eV/Å`, `tau_intra = 9.46 fs`, leaving `RMS(F_res) = 0.2649 eV/Å`, `tau_res = 43.67 fs` (**`tau_res / tau_intra = 4.617×`**, `13.3×` smaller `|dF/dt|`).
- **Exact-NVE `331,776`-atom Water Speedup (`sm_89`, `k=3`, `dt_in = 0.5 fs` / `dt_out = 1.5 fs`):**
  - `u1_dag_s32c02w` (`31.22 / 31.47 meV/Å`): `13.505 -> 5.701–5.813 ns/eff-inner` (**`2.32–2.37×`** `sm_89`, `~1.61 ns/eff-inner` B200 proj, `10 ps dE = -0.006 meV/at`).
  - `u1_dag_s32w07w` (`24.53 / 24.69 meV/Å`): `25.997 -> 9.799 ns/eff-inner` (**`2.65×`** `sm_89`, `10 ps dE = +0.003` / `-0.005 meV/at`).
  - `u1_dag_s31n20w` (`18.03 / 18.12 meV/Å`, **all-time Water accuracy record**): `40.216 -> 14.537 ns/eff-inner` (**`2.77×`** `sm_89`, `331k dE = -0.004 meV/at`).
- Subtracting stiff intramolecular modes improved accuracy (`18.60 -> 18.03 meV/Å`) while cutting dynamic range in FP16 LUTs.

### 2.2 Generalization Beyond Fixed-Topology Water (`E_fast`)

Instead of hardcoding fixed `mol_id` triplets for H₂O only, generalize the inner potential to any **covalent molecular liquid, electrolyte, polymer, or MOF** using a **topology-free reactive $E_{\text{fast}}$**:
- **Form:** Smoothly switched ($C^2$ quintic taper ending at $r_{\text{cut,fast}} \le 1.8\text{–}2.2\text{ Å}$, covering only bonded covalent neighbors: `~2–4` edges/atom) sum of:
  1. Species-pair short radial splines $\sum_{i<j} u_{z_i z_j}(r_{ij})$ (covalent bond stretches + Pauli core).
  2. Smoothly switched symmetric 3-body bond-angle splines $\sum_{i, j<k} s_{z_i z_j}(r_{ij})\,s_{z_i z_k}(r_{ik})\,g_{z_i z_j z_k}(r_{ij}, r_{ik}, \hat{r}_{ij}\cdot\hat{r}_{ik})$ (bond bending + cross stretch-bend, continuous across bond forming/breaking — no fixed molecular topology needed).
- **Cost:** With only `2–4` bonded neighbors inside `2.2 Å` on a tiny inner neighbor list, $E_{\text{fast}}$ runs in **`< 0.15–0.30 ns/at` on B200** (`< 0.5 ns/at` on `sm_89`), leaving `~90–95%` of computational cost inside the slow outer `Loup-T` residual step every `k = 3–4` steps (`2.4–3.0×` exact-NVE `ns/day`).

### 2.3 Physics Applicability Gate (When NOT to Use r-RESPA)

- **Hard Pre-Screen (`U4` Timescale Audit):** Before building or training an r-RESPA split, evaluate `tau = RMS(F) / RMS(dF/dt)` (10 MD triplets, `eps = 0.001 fs`) on $F_{\text{fast}}$ vs $F_{\text{teacher}} - F_{\text{fast}}$. **Require `tau_slow / tau_fast >= 2.50`.**
- **Closed Negative Case (Homogeneous Oxide Crystals — SrTiO₃):** Already tested in `u4_respa_screen.py` (`fmr10s` `3.8 vs 5.5 Å`): `tau_near = 44.60 fs` vs `tau_far = 49.03 fs` → **`tau_far / tau_near = 1.099` (`KILL`)**. In STO, acoustic/optical phonon modes already sit at ~45 fs globally; outer-shell or pairwise splitting buys nothing. For STO and stiff crystals without light H bonds, **plain larger `dt = 1.75–2.0 fs` Velocity Verlet** is the clean `2.0×` `ns/day` win (already verified on `coraline` `sm_86` at `10 ps dt=2.0 fs`: `dE = +0.0003..+0.0084 meV/at` across `s32w05`, `s32w06`, `s32w09`, `fmr8s`, `fmr10s`).

### 2.4 Multiplicative Composition (Ideas 1 + 2 for NVT/NPT Molecular Systems)

Because Idea 2 cuts *how often* `Loup-T` runs (`k = 3`) and Idea 1 cuts the *per-call cost* of the outer `Loup-T` step (`~2×`), they compose multiplicatively on NVT/NPT molecular liquids:
- **Exact-NVE r-RESPA (`2.5×`) × `Loup-T-DF` Outer (`~2.0×`) ≈ `~4.5–5.5×` net `ns/day`**:
  - Fast Water (`~31 meV/Å`): projected `~0.8 ns/eff-inner` on B200 (vs `3.81 ns` plain `s32c02w`).
  - Accurate Water (`~18 meV/Å`): projected `~2.0–2.5 ns/eff-inner` on B200 (vs `11.44 ns` plain `s31n20w`).

### 2.5 Kill Criteria (`E_fast` r-RESPA)
1. Timescale ratio **`tau_slow / tau_fast < 2.50`**.
2. `10 ps` NVE drift **`|dE| > 0.05 meV/at`** at `k = 3` (`dt_out = 1.5 fs` on H-bearing liquids).
3. Residual force RMSE worsens by **`> 0.5 meV/Å`** vs full conservative `Loup-T`.

---

## 3. Idea 3 (KILLED ON REVIEW) — B200 Block-Sparse Spatial Tensor-Core ("FlashAttention for MLIPs")

The proposal to replace per-atom CSR neighbor lists with spatially sorted micro-cell pair blocks evaluated via dense Tensor-Core `mma` / `tcgen05` operations **fails all four quantitative archive checks** and is **killed**:

1. **3D Union-Box Candidate Bloat (`7.4×–25×` Wasted Work):**
   - Previously measured directly on 320-atom SrTiO₃ in `.tmp_o/v16/celltile/pairfrac.py` ([fast-student-redesign.md](fast-student-redesign.md#L2801-L2816)): real interacting pairs are only **`10–13%`** of candidates for 8-receiver tiles (`rc = 3.6–4.7 Å`), **`4–9%`** for 16–32-atom tiles, and **`3–11%`** on `rc/2`–`rc/3` grids — an **`8–25×`** dilution factor.
   - Even at the accurate cutoff **`rc = 5.5 Å`** (STO density `~0.083 at/Å³`), a 16-atom cube (`L ≈ 5.77 Å`) interacting with neighboring cells has a minimum bounding interaction sphere/box of `(5.77 + 2×5.5)^3 ≈ 16.8^3 Å³` containing `~394` candidate senders per atom vs `53.4` real edges = **`13.5%` fill (`7.4×` bloat)**. Unlike 1D causal attention masks where tiles are `50–100%` dense, 3D Euclidean spheres inside cubic cell unions suffer inescapable cubic volume blowup.
2. **Elementwise Nonlinear Geometry Cannot Run on Tensor Cores:**
   - Exact B200/5060 Ti `ncu` opcode census (`rc 4.7 - rc 3.8`) measured `27.5` warp instructions per edge (`k1 12.1 + k3 15.4`), of which **`13.0` (`3.8 + 9.2`) are elementwise FP32 instructions** (`rsqrt`, polynomial envelope, Chebyshev radial recurrence, spherical harmonics, and chain-rule derivatives) and only **`0.5`** is `HMMA`.
   - Cell tiling cannot move nonlinear radial-angular evaluations onto Tensor Cores; instead, masking dense cell pairs multiplies the `13.0` elementwise FP32 instructions by `7.4–25×`.
3. **Cell-Center Polynomial Expansion Fails on Both FLOPs and FP16 Conditioning:**
   - Putting pair geometry into a GEMM requires expanding $\text{env}(r)\,Y_{\ell m}(\hat{r})\,\phi_n(r)$ in monomials of $(\mathbf{x}_i - \mathbf{c}_A)$ and $(\mathbf{x}_j - \mathbf{c}_B)$ with a `0/1` cutoff mask matrix. As already calculated in [fast-student-redesign.md](fast-student-redesign.md#L2811-L2815), a degree-8 smooth basis needs `165` monomials × `C=16 = 2,640` columns (`~0.8 MFLOP/at` forward, `~2.4 MFLOP/at` fwd+bwd), and terms of `(5 Å)^8` cancelling to `10^-3` lose precision catastrophically in FP16.
4. **Spatial Ordering Alone Is Already Saturated (`Morton` Neutral):**
   - Morton ordering was already benchmarked in [loup-t-ideas-to-try.md](loup-t-ideas-to-try.md#L727) (`9.90` vs `9.92 ns`) because `LOUPT_WS` already builds bin-sorted CSR neighbor lists that sit inside L2 cache (`128 MB` on B200).
- **Only surviving sub-piece (non-2×):** Keeping **exact sparse CSR neighbor lists** while widening Tensor-Core contractions (`TCE-Rad-TS` style), which improves heavy oxide force kernels by `~20–30%` on `sm_89` (`22.6` vs `27.5–32.8 ns`) — nowhere near `2×`.

---

## 4. Recommended Low-Cost Screening Sequence

Before writing any new production MD engine kernels, run two cheap CPU/CUDA falsifiers (total effort `< 1 day`):

1. **Direct-Force `Loup-T-DF` Offline Feasibility + Equipartition Check (First):**
   - Prototype Variant 1A (`alpha(h_i)` combination of existing `L1 + B2-R` `l=1` vector channels + global COM subtraction + symmetric $l=0/2$ stress head) in `loupt.cu` on:
     - **STO:** `s32w05` (`rc=3.8`) and `s32w09` (`rc=4.5/3.8`).
     - **Water:** `s32c02w` (`rc=4.8/3.5`) and `s31n20w` (`rc=5.5/3.6`).
   - Measure: (i) force & stress RMSE vs conservative baseline (`<= +10%` gate), and (ii) `10 ps` Bussi/Langevin NVT per-species temperatures ($T_{\text{O}}, T_{\text{H}}, T_{\text{Sr}}, T_{\text{Ti}}$ within `±5 K`), O–O/O–H RDFs, and self-diffusion.
   - If passed, benchmark single-pass (`k0 + l1f + a3f`) CUDA-graph whole-MD vs conservative `LOUPT_WS`.
2. **Topology-Free Reactive `E_fast` Residual Fit + `U4` Timescale Audit (Second):**
   - Fit a smooth short-range (`rc_fast = 2.0 Å`) 2B+3B bonded potential on `U1-Water` frames and one reactive/organic liquid/electrolyte benchmark, verify exact central-FD parity (`< 1e-8`), and run the `U4` timescale audit (`tau_slow / tau_fast >= 2.50`) + `10 ps` `k=3` NVE test.

---

## 5. Experimental Screen: `Loup-T-DF` Prototype Results (RTX 5060 Ti, 8 Dec 2026)

### 5.1 Implementation & Mathematical Verification (`PASS`)

Built a standalone pure-CUDA `Loup-T-DF` trainer (`df_train_f64_sm120`, `df_train_f32_sm120`) and inference/MD driver (`df_md_sm120`) under `.tmp_o/loupt_df/` (`df_common.cuh`, `df_train_core.cuh`, `df_train.cu`, `df_md.cu`, `build_df.sh`), compiled cleanly for `sm_120` with **`0` errors, `0` warnings, and `0` spill stores/loads** reported by `ptxas -v`:
- **Throughput engineering (`df_train.cu` / `df_train_core.cuh`):** Moved training batches, loss reduction, and AdamW+EMA updates onto GPU (`GpuTrainState`), plus float32 SMEM block reductions (`B2rSmAcc` and `EmlpSmAcc`) in backward edge kernels (`sto_fast_df0`: `244.2 s` for `1500` ep @ `bs=4`; `sto_fast_v2`: `426.9 s` for `1500` ep @ `bs=8`).
- **Three architecture iterations screened:**
  - **v1:** Variant `1A` atom vector head + global COM subtraction (`df_mode=0`), Variant `1B` antisymmetric pairwise `B2-R` edge forces (`df_mode=1`), and Hybrid `1A+1B` (`df_mode=2`), paired with conservative `ZBL + pair_p` polynomial core and $l=0/2$ stress head.
  - **v2:** Increased radial basis `NB1 = 12`, widened channels (`Cm=8, Cv=4`), added dataset radial density normalization `inv_sigma0`, and added Stage-1 direct `A1` force head (`W_F1, b_F1`).
  - **v3:** Added an exact-antisymmetric $O(3)$-equivariant nonlinear pairwise edge-force MLP (`k_df_emlp_edge` / `k_df_emlp_edge_bwd`, 16-wide SiLU MLP scattering `±0.5 f` and exact pairwise virial) plus signed linear vector/quadrupole gates (`signed_vgate=1`).

- **`float64 --gradcheck` & Deployed Parity (`100% PASS`):**
  - **v1 (`5/5 PASS`):** `sumF <= 1.51e-15`, `O(3) E=0 / F <= 6.70e-15 / S <= 3.73e-16`, `pairFD <= 6.10e-09`, `P_err <= 3.86e-08` (`bad=0`), `GPU_par <= 3.41e-13`.
  - **v2 (`5/5 PASS`, `STO lmax=1 df_mode=0/1/2`, `STO lmax=2 df_mode=2`, `Water lmax=1 df_mode=2 rc0=0`):** `sumF <= 2.21e-15`, `O(3) E=0 / F <= 6.82e-15 / S <= 2.03e-16`, `pairFD <= 5.73e-09`, `P_err <= 2.45e-08` (`bad=0`), `GPU_par <= 1.99e-13`.
  - **v3 (`3/3 PASS`, `STO lmax=1/2` & `Water lmax=1` w/ `emlp=1 vgate=1`):** `sumF <= 2.36e-15`, `O(3) E=0 / F <= 5.89e-15 / S <= 2.29e-16`, `pairFD <= 3.88e-09`, `P_err <= 2.59e-08` (`bad=0`), `GPU_par <= 2.84e-13`.
  - **Deployed parity (`df_md_sm120` on `sto_v3_fast.ltdf`, `valid.xyz`):** `E = 1.034 meV/at | F = 64.351 meV/Å | S = 0.328 meV/Å³` (exact match to trainer `valid`).

---

### 5.2 Accuracy & Causal Stagnation Ablation

| Run | Ver. | Config | Epochs / Time | `valid_E` (`meV/at`) | `valid_F` (`meV/Å`) | `test_F` (`meV/Å`) | `valid_S` (`meV/Å³`) | `test_S` (`meV/Å³`) | `curl_ratio` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Conservative `s32w05` | — | STO Fast `lmax=1, rc=3.8` (`2,559` params) | `—` / `707.9 s` | 0.101 | **17.565** | **13.030** | 0.245 | 0.195 | 0.0000 |
| Conservative `s32w09` | — | STO Acc `lmax=2, rc=4.5/3.8` (`13,050` params) | `—` | 0.055 | **6.757** | **4.611** | 0.102 | 0.131 | 0.0000 |
| Conservative `s32c02w` | — | Water Fast `lmax=2, rc=4.8/3.5` (`4,246` params) | `—` | 0.359 | **31.174** | **31.245** | — | — | 0.0000 |
| `sto_fast_df0` | v1 | STO `lmax=1, mode=0, rc=3.8, w=2.0` (`bs=4`) | 1500 / 244.2 s | 0.938 | 66.485 | 55.825 | 0.276 | 0.205 | 0.0443 |
| `sto_fast_df2` | v1 | STO `lmax=1, mode=2, rc=3.8, w=2.0` (`bs=4`) | 1500 / 322.2 s | 1.030 | 66.987 | 55.880 | 0.247 | 0.159 | 0.0347 |
| `diag_clip1` | v1 | STO `lmax=1, mode=2, rc=3.8, clip=1, lr=3e-3` | 150 / 25.6 s | 2.594 | 69.836 | — | 0.726 | — | 0.0419 |
| `diag_sto_l2` | v1 | STO `lmax=2, C=16, rc=4.5/3.8/4.5` | 150 / 75.8 s | 0.920 | 37.979 | — | 0.196 | — | 0.0253 |
| `diag_wat_l1` | v1 | Water `lmax=1, rc=0/3.5/4.8, zbl=0.8` | 150 / 146.8 s | 2.116 | 51.765 | — | 0.250 | — | 0.0220 |
| `sto_fast_v2` | v2 | STO `lmax=1, NB1=12, Cm=8, Cv=4, W_F1, sig0, rc=3.8` | 1500 / 426.9 s | 1.138 | 64.295 | 54.243 | 0.272 | 0.201 | 0.0588 |
| `probe_w0` | v2 | `sto_fast_v2` delta: `warp_s=0.0` | 200 / 57.0 s | 1.624 | 65.747 | 55.398 | 0.371 | 0.237 | 0.0318 |
| `probe_l2_38` | v2 | `sto_fast_v2` delta: `lmax=2, warp_s=0.0, rc=3.8` | 200 / 71.5 s | 1.166 | 61.425 | 52.085 | 0.169 | 0.145 | 0.0242 |
| `probe_l1_45` | v2 | `sto_fast_v2` delta: `lmax=1, warp_s=0.0, rc=4.5/3.8` | 200 / 81.9 s | 1.267 | **41.864** | **33.102** | 0.331 | 0.268 | 0.0236 |
| `sto_v3_fast` | v3 | STO `lmax=1, emlp=1, vgate=1, warp=0, rc=3.8` | 300 / 139.8 s | 1.034 | 64.351 | 54.444 | 0.328 | 0.320 | 0.0340 |
| `sto_v3_fast_l2` | v3 | STO `lmax=2, emlp=1, vgate=1, warp=0, rc=3.8` | 300 / 168.5 s | 0.712 | 60.416 | 51.393 | 0.209 | 0.211 | 0.0271 |
| `sto_v3_acc` | v3 | STO `lmax=2, C=16, emlp=1, vgate=1, rc=4.5/3.8` | 300 / 293.2 s | 1.060 | **33.234** | **26.661** | **0.130** | **0.098** | 0.0182 |
| `wat_v3_fast` | v3 | Water `lmax=1, emlp=1, vgate=1, rc=0/3.5/4.8` | 200 / 652.7 s | 2.365 | **47.011** | **47.597** | 0.282 | 0.278 | 0.0203 |

*(Note: `wat_v3_fast` also measured `close_F = 93.732 meV/Å`, `close_E = 6.233 meV/at`, `close_S = 0.485 meV/Å³`; compare `s32c02w` `close_F = 79.647 meV/Å`.)*

---

### 5.3 Physical Diagnosis: Why Direct Forces Underfit `Loup-T` Backbones

1. **Pure underfitting, not overfitting or bad optimization:** In `sto_fast_v2`, training converged cleanly to `loss = 0.73090` (`w_F=100, rms_f=0.7457 eV/Å`, implying `train_F ≈ 63.7 meV/Å` vs `valid_F = 64.30 meV/Å`) and was flat from epoch `600` (`64.31`) to `1500` (`64.30`). Meanwhile, even-parity stress (`S`) matched conservative `s32w05` (`0.159–0.247` vs `0.195–0.245 meV/Å³`), confirming the backbone encodes $l=0, 2$ invariants cleanly.
2. **2-hop missing-edge physics in SrTiO₃ (`rc = 3.80 Å < a_STO = 3.905 Å`):** At `rc = 3.80 Å`, direct `Ti–Ti`, `Sr–Sr`, and axial `O–O` edges are excluded (`a = 3.905 Å`). Conservative `s32w05` (`lmax=1`) obtains anisotropic rank-2 stiffness and full multi-channel **2-hop** forces (`Ti–O–Ti`, `Sr–O–Sr`, `O–Ti–O`) automatically through the backward pullback $-\partial E_j / \partial \mathbf{r}_i$.
3. **Hard direct-force expressivity ceiling at `rc = 3.8 Å`:** Removing radial warp (`probe_w0`: `65.75`), widening `Cm/Cv` + `NB1=12` + `W_F1` (`sto_fast_v2`: `64.30`), adding `lmax=2` at `rc=3.8` (`probe_l2_38`: `61.43`), and adding a full $O(3)$-equivariant nonlinear edge-force MLP + signed gates (`sto_v3_fast`: `64.35`, `sto_v3_fast_l2`: `60.42`) left STO `rc=3.8 Å` stuck **`3.4–3.7×` worse** than conservative `s32w05` (`17.565 meV/Å`).
4. **Crossing `3.905 Å` helps only partially:** Raising cutoff to `rc = 4.5/3.8/4.5 Å` (`probe_l1_45`) immediately dropped `valid_F` by `-23.9 meV/Å` (`65.75 -> 41.86`), and `sto_v3_acc` (`lmax=2, C=16, rc=4.5, emlp=1`) reached `33.23 / 26.66 meV/Å` in `300` epochs — still **`4.9×` worse** than conservative `s32w09` (`6.76 / 4.61 meV/Å`) and `~1.9×` worse than fast `s32w05`.

---

### 5.4 Speed Reality Check (`RTX 5060 Ti sm_120` Only) & Final Verdict

Interleaved CUDA-graph force-pass shootout on local **RTX 5060 Ti (`sm_120`)** (`job_bench_v1.sh`, `69,120`-atom STO `6x6x6` and `81,000`-atom Water `5x5x5`):

| Engine & Model | System (`N`) | Kernel Total (`ns/at`) | Breakdown (`ns/at`) |
|---|---|---:|---|
| `LOUPT_WS` `s32w05` (`DG=1`) | STO (`69,120`) | **7.082** | `k0 0.598 + l1f 1.653 + a3f 0.858` (`fwd 3.11`) + `bwd 3.97` |
| `LOUPT_WS` `s32w09` (`DG=1` / `DG=2`) | STO (`69,120`) | **25.787** / **26.381** | `DG=1`: `fwd 9.85` + `bwd 15.93` |
| `LOUPT_WS` `s32c02w` (`DG=1` / `DG=2`) | Water (`81,000`) | **9.169** / **9.487** | `DG=1`: `k0 0.035 + l1f 2.253 + a3f 1.765` (`fwd 4.05`) + `bwd 5.12` |
| `LOUPT_WS` `s31n20w` (`DG=1` / `DG=2`) | Water (`81,000`) | **33.500** / **35.347** | `DG=1`: `fwd 14.07` + `bwd 19.43` |
| `df_md_sm120` v1 `sto_fast_df0` (`FP32` / `FP16-act`) | STO (`69,120`) | `73.821` / `73.539` | `l0 2.24 + l1 16.60 + b2r/head 54.91 + fin 0.06` (`10.4×` slower) |
| `df_md_sm120` v1 `sto_fast_df2` (`FP32` / `FP16-act`) | STO (`69,120`) | `82.569` / `82.068` | `l0 2.34 + l1 16.77 + b2r/head 64.69 + fin 0.06` (`11.7×` slower) |

- *(Disclosure: speeds above were measured on RTX 5060 Ti `sm_120` only; `10 ps` NVT/NVE MD runs were skipped because both accuracy and speed-ceiling criteria had already killed the approach.)*
- **Amdahl / Pareto kill:** Even assuming a hypothetical fully Tensor-Core-tiled direct-force forward engine matching `LOUPT_WS` forward throughput (`3.11 / 4.05 ns/at` on Fast, `9.85 / 14.07 ns/at` on Acc), widening `rc` (`3.8 -> 4.5+ Å`) and/or `lmax` (`1 -> 2`) plus a nonlinear edge MLP just to chase `s32w05` (`17.57 meV/Å`) pushes even forward-only runtime above `10 ns/at` — **slower than full conservative `s32w05` (`7.082 ns/at`)**.
- **Final Verdict — `KILL` `Loup-T-DF`:** Retire Idea 1. Keep **Idea 2 (`E_fast` + exact-NVE r-RESPA, `2.37–2.77×` verified)** for covalent/molecular systems with fast bond vibrations, and **`dt = 2.0 fs` Velocity Verlet (`2.0×`)** for stiff oxide crystals like SrTiO₃.
