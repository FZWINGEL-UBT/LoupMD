# Experimental & Alternative Student Architectures (TCE, MS1, Loup-T-DF, U1-Water & Extensions)

> **Purpose:** Complete record of every experimental architecture family and major post-Wave-17 try explored alongside mainline `LOUPT_WS` (`B2-V` / `B2-R`), **including attempts that failed, regressed, or remain unpromoted**. Mainline `Loup-T` equations live in [spec.md](spec.md); canonical Modal Pareto tables live in [frontier.md](frontier.md); concise kill-table entries live in [negative-results.md](negative-results.md).

---

## Summary of All Alternative / Post-Wave-17 Tracks

| Track / Family | Core Idea | Best Verified Accuracy (`valid / test F`, meV/Å) | Best Verified Speed | Verdict / Status |
|---|---|---|---|---|
| **`TC-Edge` (`TCE1` → `TCE-Rad` → `TCE-Rad-TS`, kernels `TCE1–TCE17`)** | All-Tensor-Core (`mma.m16n8k16`) edge + atom contractions $G_i = A_i B_i$ with learned degree-11 radials & two-scale scalar long branch | STO: **`6.09 / 4.27`** (`00s`, `3.8/5.5` DAgger), `8.91 / 6.32` (`M=0`); Water: **`20.92 / 21.02`** (`00t`, `U1+TS`), `22.88 / 22.98` (standalone) | Ada `sm_89` force-only (`TCE16c`): STO **`22.64 ns`** (`00s`), **`17.08 ns`** (`M=0 TS`), **`13.25 ns`** (`M=0 Rad`); Water **`32.36 ns`** (`TS`) | **Active / Promising on Ada** (`TCE16c` 10/10 wins, 10 ps NVE pass); `TCE17` compiled, whole-MD & B200/A100 benchmarks open |
| **`U1-Water` + Exact-NVE r-RESPA** | Subtract 10-term analytic Morse O–H + H–O–H angle potential (`68.6%` of raw force), leaving slow `43.7 fs` neural residual for `k=3` r-RESPA | Water: **`18.03 / 18.12`** (`u1_dag_s31n20w`, all-time record), `24.53 / 24.69` (`u1_dag_s32w07w`), `31.22 / 31.47` (`u1_dag_s32c02w`) | Ada `sm_89` `331k` `k=3` (`0.5/1.5 fs`): **`5.71 ns/eff-inner`** (`s32c02w`, `2.37×`), **`14.54 ns`** (`s31n20w`, `2.68×`); est. `~1.61 ns` B200 | **Verified Win** (non-reactive Water; generalized reactive `E_fast` is P1.1 in [backlog.md](backlog.md)) |
| **`FMR-3` (Banded Multipoles + `iter=2` Relay)** | $C^2$ quintic LUT taper to narrow far packet (`8 B` scalar or `20 B` `PACK20`) + 2nd damped equivariant polarization pass | STO: **`5.88 / 4.20`** (`dag_s3_fmr2b5`), **`5.59 / 3.91`** (`sf_fmr2b5_l3`); Salt: **`14.14 / 14.05`** (`-36%`); Water: `19.66` (`+1.09` worse) | Ada `sm_89` whole-MD: `fmr2b4` `27.53 ns`, `fmr2b3` `34.74 ns`, `fmr2b5` `38.20 ns` (`-1.91 ns` from band split) | **Mixed:** **WIN on STO & Molten Salt** (`LOUPT_WS` STO verified); **KILLED on Water** |
| **`S-F` (`lmax=3`) & `--l1-lmax1-z 38` (Sr mask)** | Higher angular order at short `rc`, or dropping `l >= 2` on Sr only | `sf_sto_l3_36` (`rc=3.6`, 15.3 edges): **`9.69 / 6.95`**; `sf_fmr2b5_l3`: **`5.59 / 3.91`**; Sr-mask on `B2-R`: `+0.20..+0.23` (PASS); on `B2-V`: `+1.52` (FAIL) | Trainer-only (`LOUPT_WS` port in [backlog.md](backlog.md#p0--immediate--high-impact-open-items)) | **Win (Accuracy):** `lmax=3` sets STO/Salt/U1-Water records; Sr-mask works on `B2-R` only |
| **`MS1` / `MS1-v2` (Mono-Sweep SIMT)** | Table-free Horner/Chebyshev `r^2` single-sweep SIMT architecture (`0` LUTs, `16 B`/`32 B` packets, `8×8` vector Gram head) | STO: **`14.03 / 10.67`** (`ms1v2b_sto_38_dag`), `17.79 / 13.93` (`16 B`); Water: **`28.25 / 28.48`** (`rc=4.5`), `29.79 / 30.04` (`4.2`) | Ada `sm_89` force-only: `6.98 ns` (v2b core stub), **`15.46–23.63 ns`** (full `MS1-v2` STO), **`19.27–35.65 ns`** (Water) | **Superseded / Lost Speed:** Parity & 10 ps NVE pass, but `2.5×` slower than `LOUPT_WS` `dag_s1_s32w05` (`8.91 ns`) at equal STO accuracy |
| **`Loup-T-DF` (Direct-Force Student, v1–v3)** | Drop `55–63%` backward pass via direct forward vector head (v1/v2) or antisymmetric pairwise edge-force MLP (v3) | STO `rc=3.8`: `60.4–64.4` (vs `17.57`); STO `rc=4.5`: `33.23` (vs `6.76`); Water: `47.01` (vs `31.17`) | 5060 Ti prototype: `73.5–82.6 ns/at` (`10–12×` slower than `LOUPT_WS`) | **KILLED (8 Dec 2026)** — underfits 3.4–4.9× (misses 2-hop pullback); full screen in [../next-2x-student-ideas.md](../next-2x-student-ideas.md) |
| **`P3` (Rigid Fixed-Charge DSF Baseline)** | Subtract fitted Wolf/DSF pair electrostatics + Buckingham/LJ, fit residual student | STO `s32w09`: `6.57 → 16.44` (`2.5–2.8×` worse); `s32w05`: `17.57 → 32.17`; Water `u1+p3`: stress `0.55 → 4.11 meV/Å³` | `< 0.15 ns` classical baseline | **KILLED** on both STO & Water |
| **`A8` (UF3 Triplet Residual) & `S-D` (Pair Cutoffs)** | 336 linear pair+triplet features on frozen STO residuals (`A8`); shortened H–H/O–H cutoffs on `B2-R` Water (`S-D`) | `A8`: `8.155 → 8.154` (`0%` closed); `S-D`: `31.17 → 44.06 / 55.69` | CPU (`A8`) / trainer (`S-D`) | **Both KILLED** |
| **Bond-Student / Calibration (Local 5060 Ti)** | Bond-centered water prototype (negative), rank-4 shared L1 radials, deployed pair-table calibration, STO short-contact cap | Bond water: `94.11` (KILLED); `water_radial4_cal`: **`32.40`** (stress `-74%`); `s31n19w` cal: **`18.73`**; STO cap: `6/6` 5,000 K ramp | 5060 Ti whole-MD: `15.29 ns` (`radial4_cal`), `39.15 ns` (`s31n19w`) | **Mixed:** Bond-centered water KILLED; calibration & O–O cap WON ([../bond-student/frontier.md](../bond-student/frontier.md)) |
| **Probe-Density / Angular Compression (Local 5060 Ti)** | 5-probe water & sparse atomic dictionary (negative); 16-bit vs 12-bit vs FP8 angular-state replay compression | 5-probe: `82.84`, dict: `49.69` (KILLED); **16-bit replay**: **`32.39`** (`162 → 40.5 MiB`); 12-bit/FP8/Wave-15 replay fail NVE/accuracy | 5060 Ti whole-MD: **`14.04 ns`** (`-7.3%` vs `15.20 ns`, fastest 5060 Ti `<34` Water) | **Mixed:** 16-bit replay WON on 4-radial Water; probes/dict/12-bit/FP8/Wave-15 KILLED ([../probe-density-student/README.md](../probe-density-student/README.md)) |

---

## 1. `TC-Edge` (`TCE1` → `TCE-Rad` → `TCE-Rad-TS`, Kernels `TCE1`–`TCE17`)

**Motivation:** In `LOUPT_WS`, Tensor Cores (`mma.sync.m16n8k16`) run only on atom-side $O(N)$ contractions, while every $O(N \cdot E)$ edge sweep (`50–74%` of heavy runtime) runs on SIMT. `TC-Edge` moves **both forward and backward edge sweeps and atom contractions onto Tensor Cores** by tiling each atom's neighbors in chunks of $K = 16$ (`1` warp/atom or `2` atoms/warp) and expressing edge aggregation as $G_i = A_i B_i$ (`mma.m16n8k16`), with exact Tensor-Core backward $\mathrm{d}A_i = \mathrm{d}G_i B_i^T$ and $\mathrm{d}B_i = A_i^T \mathrm{d}G_i$.

**Prototype locations (uncommitted scratch workspace `.tmp_o/`):**
- Base `TCE1`: `.tmp_o/tce_kernel/` (`tce_common.cuh`, `tce_kernels.cuh`, `tce_kernels_v2.cuh`, `tce_train.cu`, `tce_bench.cu`)
- `TCE-Rad`: `.tmp_o/tce_rad/` (`tce_common.cuh`, `tce_rad_kernels.cuh`, `tce_rad_bench.cu`, `tce_train.cu`)
- `TCE-Rad-TS`: `.tmp_o/tce_rad_ts/` (`tce_common.cuh`, `tce_rad_ts_kernels.cuh`, `tce_rad_ts_bench.cu`, `tce_train.cu`)

### 1.1 Architecture Evolution (`TCE1` → `TCE-Rad` → `TCE-Rad-TS`)

All three variants share two angular modes and a `16`-channel FP16 sender packet $B_j = [s_0..s_3, \mathbf{p}_0(3), \mathbf{p}_1(3), \mathbf{Q}(5), 1.0]$ (`1 × uint4` 128-bit load) produced by a per-species Layer-0 mixing MLP (`L0_IN -> 32 -> 16`) + `Pv0` (`16 -> 8` vectors) + `Pq0` (`16 -> 4` quadrupoles):
- **`MODE=0` (`TCE-A`, $\ell_{\max}=1$):** $M_0 = M_1 = 16$ (`4` radial × `4` SH).
- **`MODE=1` (`TCE-B`, $\ell_{\max}=2$):** $M_0 = M_1 = 32$ (`5s + 4p × 3 + 3d × 5`).

| Variant | Params | Radial Basis | Invariants & Head MLP | Long-Range Branch | Accuracy Gain |
|---|---:|---|---|---|---|
| **`TCE1` (base)** | 25,924 | Fixed analytic Horner $r^2$ Chebyshev polynomials (`0` learned radials) | `G1_SC`, `L0_SC`, `K0V=8`, `V_GRAM=36` (`KV=8`), `Q_GRAM=10` (`KQ=4`), `KQ=4` (`HEAD_IN = 112/128`); 1-layer **`HEAD_IN -> 32 -> 1`**; `pair_p[8]` | None | Baseline |
| **`TCE-Rad`** | 54,020 | **Learned per-species-pair degree-11 Chebyshev** `Wrad0[16][5][12]` (symmetrized) & `Wrad1[16][12][12]` (directed), folded into `K=64` cubic Hermite LUTs at inference | Adds **`10 vQv` mixed cross-invariants** + **`4 Tr(Q^3)` cubics** (`MODE=1`) + **2-layer `HEAD_IN -> 64 -> 32 -> 1`** head | None | **`-18%` to `-25%`** force RMSE vs `TCE1` at same cutoff |
| **`TCE-Rad-TS` (`"TCE2RTS1"`)** | 60,996 | Same `Wrad0/Wrad1` on short directional `rc0 = rc1 = 3.6–4.2 Å` + extended `pair_p[12]` | Same 2-layer head (`HEAD_IN = 128/144`, `L0_IN = 48 = 32 short + 16 long`) | **Two-scale scalar-only** `Wrad_long[16][4][12]` out to **`rc_long = 5.5 Å`** (`16` long scalar channels fed into L0 MLP & head) | **`-38%` to `-45%`** STO force RMSE vs `TCE-Rad 3.8 Å` with only 16 directional neighbors |

All three passed `float64 --gradcheck` (`F_err <= 2.8e-8`, `S_err <= 6.4e-11`, `P_rel <= 3.6e-5`) and `3× 10 ps` FP64 NVE (`|dE| <= 0.013 meV/at` on `TCE16c`). Training uses pure-CUDA `Dual<Real>` reverse-over-forward with `--w-e-tail 400` energy ramp and EMA.

### 1.2 Complete Trained Accuracy Table (`TCE1`, `TCE-Rad`, `TCE-Rad-TS`)

| Run ID | Variant / Mode | System & Cutoffs (Å) | `valid / test F` (meV/Å) | `close_F` (Wat) | `valid / test E` (meV/at) | `valid / test S` (GPa) | `TCE16c-H2` Ada `sm_89` Force-Only (ns/at) |
|---|---|---|---:|---:|---:|---:|---:|
| `01_tce_sto_m0_38` | `TCE1` `M=0` | STO `3.8` | 20.64 / 15.97 | — | 0.055 / 0.075 | 0.239 / 0.131 | *(legacy `TCE3`: 22.06)* |
| `06_tce_sto_m0_38_dag` | `TCE1` `M=0` | STO `3.8` + DAgger | 19.81 / 15.88 | — | 0.106 / 0.142 | 0.258 / 0.097 | — |
| `02_tce_sto_m1_38` | `TCE1` `M=1` | STO `3.8` | 13.40 / 10.02 | — | 0.055 / 0.054 | 0.126 / 0.142 | *(legacy `TCE3`: 34.79)* |
| `07_tce_sto_m1_38_dag` | `TCE1` `M=1` | STO `3.8` + DAgger | 13.04 / 9.96 | — | 0.044 / 0.026 | 0.134 / 0.140 | — |
| `04_tce_sto_m0_45` | `TCE1` `M=0` | STO `4.5` | 12.78 / 9.52 | — | 0.423 / 0.333 | 0.273 / 0.079 | — |
| `05_tce_sto_m1_36_45` | `TCE1` `M=1` | STO `rc0=3.6, rc1=4.5` | 11.82 / 8.54 | — | 0.043 / 0.028 | 0.071 / 0.086 | — |
| `03_tce_sto_m1_45` | `TCE1` `M=1` | STO `4.5` | 9.41 / 6.91 | — | 0.031 / 0.018 | 0.077 / 0.048 | *(legacy `TCE3`: 39.01)* |
| `08_tce_sto_m1_45_dag` | `TCE1` `M=1` | STO `4.5` + DAgger (RAW) | 8.77 / 6.67 | — | 0.434 / 0.406 | 0.081 / 0.046 | — |
| `00b_tce_rad_m0_38` | **`TCE-Rad` `M=0`** | STO `3.8` | **16.42 / 11.90** | — | 0.054 / 0.070 | 0.168 / 0.125 | **13.25** (`F32: 15.16`) |
| `00c_tce_rad_sto_m1_38` | **`TCE-Rad` `M=1`** | STO `3.8` | 11.02 / 7.77 | — | 0.029 / 0.023 | 0.110 / 0.123 | **18.57** (`F32: 20.51`) |
| `00f_tce_rad_sto_m1_38_dag` | **`TCE-Rad` `M=1`** | STO `3.8` + DAgger | **10.29 / 7.65** | — | 0.036 / 0.028 | 0.129 / 0.101 | **18.57** |
| `00d_tce_rad_sto_m1_45` | **`TCE-Rad` `M=1`** | STO `4.5` | 7.37 / 5.24 | — | 0.030 / 0.028 | 0.044 / 0.038 | **24.86** (`F32: 28.12`) |
| `00g_tce_rad_sto_m1_45_dag` | **`TCE-Rad` `M=1`** | STO `4.5` + DAgger | **7.02 / 5.22** | — | 0.031 / 0.021 | 0.068 / 0.087 | **24.86** |
| `00k_tce_rad_ts_sto_m0_38_55` | **`TCE-Rad-TS` `M=0`** | STO `3.8 / 5.5` | 9.67 / 6.60 | — | 0.038 / 0.078 | 0.195 / 0.047 | **17.08** (`F32: 19.60`) |
| `00r_tce_rad_ts_sto_m0_38_55_dag` | **`TCE-Rad-TS` `M=0`** | STO `3.8 / 5.5` + DAgger | **8.91 / 6.32** | — | 0.036 / 0.065 | 0.168 / 0.050 | **17.08** |
| `00n_tce_rad_ts_sto_m1_36_55` | **`TCE-Rad-TS` `M=1`** | STO `3.6 / 5.5` | 6.76 / 4.68 | — | 0.035 / 0.013 | 0.064 / 0.085 | **22.39** (`F32: 24.85`) |
| `00p_tce_rad_ts_sto_m1_36_55_dag` | **`TCE-Rad-TS` `M=1`** | STO `3.6 / 5.5` + DAgger | **6.53 / 4.57** | — | 0.025 / 0.020 | 0.071 / 0.073 | **22.39** |
| `00j_tce_rad_ts_sto_m1_38_55` | **`TCE-Rad-TS` `M=1`** | STO `3.8 / 5.5` | 6.79 / 4.57 | — | 0.027 / 0.014 | 0.092 / 0.066 | **22.64** (`F32: 25.25`) |
| `00m_tce_rad_ts_sto_m1_38_55_dag` | **`TCE-Rad-TS` `M=1`** | STO `3.8 / 5.5` + DAgger | **6.30 / 4.41** | — | 0.027 / 0.018 | 0.052 / 0.065 | **22.64** |
| `00s_tce_rad_ts_sto_m1_40_55_dag` | **`TCE-Rad-TS` `M=1`** | STO `4.0 / 5.5` + DAgger | **6.09 / 4.27** | — | 0.026 / 0.020 | 0.051 / 0.046 | *~23–24* (`3.8/5.5 = 22.64`) |
| `11_tce_wat_m0_42` | `TCE1` `M=0` | Water `4.2` | 35.41 / 35.77 | 87.78 | 0.415 / 0.295 | 0.272 / 0.248 | *(legacy `TCE3`: 26.57)* |
| `12_tce_wat_m1_45` | `TCE1` `M=1` | Water `4.5` | 28.02 / 27.99 | 191.36 | 0.329 / 0.227 | 0.094 / 0.097 | *(legacy `TCE3`: 42.94)* |
| `13_u1_tce_wat_m1_45` | `TCE1` `M=1` | Water `4.5` + `U1` | 25.02 / 25.16 | 96.45 | 0.276 / 0.228 | 0.142 / 0.126 | — |
| `00e_tce_rad_wat_m1_45` | **`TCE-Rad` `M=1`** | Water `4.5` | 23.15 / 23.37 | 80.02 | 0.298 / 0.237 | 0.404 / 0.385 | **31.46** (`F32: 35.76`) |
| `00i_u1_tce_rad_wat_m1_45` | **`TCE-Rad` `M=1`** | Water `4.5` + `U1` + DAgger | **21.97 / 22.08** | 80.83 | 0.337 / 0.272 | 0.408 / 0.377 | **31.46** *(r-RESPA ÷2.5–3)* |
| `00l_tce_rad_ts_wat_m1_38_55` | **`TCE-Rad-TS` `M=1`** | Water `3.8 / 5.5` | 25.33 / 25.36 | 78.94 | 0.365 / 0.240 | 0.207 / 0.194 | **27.88** (`F32: 31.01`) |
| `00o_tce_rad_ts_wat_m1_42_55` | **`TCE-Rad-TS` `M=1`** | Water `4.2 / 5.5` | **22.88 / 22.98** | **73.60** | 0.304 / 0.211 | 0.144 / 0.142 | **32.36** (`F32: 36.36`) |
| `00q_u1_tce_rad_ts_wat_m1_42_55` | **`TCE-Rad-TS` `M=1`** | Water `4.2 / 5.5` + `U1` | 22.05 / 22.12 | 82.56 | 0.381 / 0.276 | 0.150 / 0.146 | **32.36** *(r-RESPA ÷2.5–3)* |
| `00t_u1_tce_rad_ts_wat_m1_45_55` | **`TCE-Rad-TS` `M=1`** | Water `4.5 / 5.5` + `U1` | **20.92 / 21.02** | 76.15 | 0.329 / 0.255 | 0.161 / 0.149 | *~34–36* *(r-RESPA ÷2.5–3)* |

### 1.3 Complete Kernel Optimization History (`TCE1` → `TCE17`, Ada `sm_89`, `69k` STO & `81k` Water)

Every iteration — including rejected / failed kernels — is tracked here so no dead optimization is repeated:

| Version | What Changed | STO `3.8` `M0 / M1` Rad (ns) | STO `3.8/5.5` `M0 / M1` TS (ns) | Wat `4.5` Rad / `4.2/5.5` TS `M1` (ns) | Outcome & Lesson |
|---|---|---:|---:|---:|---|
| **`TCE1 / TCE2`** | Initial 7-kernel TC-Edge (`tce_kernels_v2.cuh`, `MaxShared`, bank-padded `sm_G1`, `VG/QG` LUTs) | 27.78 / 47.13 | — | 55.17 / — | **Baseline.** `18/18` parity pass (`<= 0.13 meV/Å`), 10 ps NVE pass; `head` is `53–58%` of step |
| **`TCE3`** | 4-warp cooperative `head` | 22.06 / 34.79 | — | 42.94 / — | **WIN:** `head` `-45.2%` (`27.59 → 15.12 ns`) |
| **`TCE4`** | Lane-per-atom SIMT `l0m`/`head_v4`/`l0mb` | 25.16 / 38.36 | — | 46.15 / — | **FAILED overall:** `head_v4` won `-18..-22%`, but SIMT `l0m/l0mb` (`168r`) regressed `1.7–3.1×` vs TC `l0_mix_v2` |
| **`TCE4-Rad` / `TCE5-Rad-V3`** | Added `Wrad0/1` + zero-atomic 128-thr `head_v3` (`29.3 KB`, `72r`) | 27.37 / 41.82 | 38.82 / 50.29 | 48.66 / 53.74 | **WIN:** Zero-atomic `head_v3` cut `head` `-17..-22%`; `TCE5-V3` NVE `+0.0037 meV/at` |
| **`TCE5-Rad-DG`** | Dual-Gather (`l1b` without atomic scatter) | 39.5 / 85.6 | — | — | **FAILED:** `l1b` regressed `3.0–3.6×` (`18.7–46.6 ns`) |
| **`TCE6-Rad`** | SMEM `Wrad0_T/Wrad1_T` + streaming Chebyshev | 27.74 / 39.52 | — | 54.28 / — | **WIN:** `l1f` `-34..-42%` |
| **`TCE7-Rad / TS`** | `K=64` cubic Hermite LUT + double-buffered `head_v3` + `pair_p` fix | 21.70 / 34.33 | 29.38 / 40.92 | 47.99 / 44.24 | **WIN:** Beats both `TCE6-Rad` & `TCE3` end-to-end (`longf+longb` `8.91 → 5.66 ns`) |
| **`TCE8`** | 2-warp `l0_mix_bwd_v3` + unpadded `head_v4` + 2× LUT `l1_bwd_v6` | — | — | — | **PARTIAL FAIL:** `l0_mix_bwd_v3` won strongly, but stripping SMEM padding regressed `head_v4` `+2.0 ns` (and `__half pre1` pushed NVE `+0.0517`); 2× LUT `l1_bwd_v6` slower |
| **`TCE8.5`** | Kept `l0_mix_bwd_v3` + `l1_bwd_v5`; mode-dispatched `M0 ? head_v5 : head_v3` | 21.23 / 33.25 | 29.14 / 40.35 | 47.23 / 49.43 | **WIN:** Beats `TCE7` on 10/10 configs |
| **`TCE9 / 9.1`** | **L2-resident `CT=864` chunking** (`432/864/1440/2160` sweep) + `head_v6` + `STG.128` + `TRANS_LONG` | 18.28 / 28.65 | 25.57 / 35.17 | 42.35 / 44.40 | **BIG WIN (`-10%..-15%`):** `CT=864` keeps `G1`/`dG1` resident in 36 MB Ada L2 |
| **`TCE10 / 10.1`** | `head_v7` + `l1_bwd_v7` + `l0_mix_bwd_v4` (fixed 3 SMEM warp races over `TCE10`) | 16.36 / 24.08 | 20.62 / 28.72 | 38.10 / 38.73 | **BIG WIN (`-10%..-19%`):** `head` `9.73 → 7.14` (Rad), `10.39 → 7.97` (TS) |
| **`TCE11.1`** | `STS.128` + `ldmatrix.x4_trans` + closed-form Gram + `RED.E.ADD.F16x2/F32` (`0 ATOM`) | 14.75 / 21.30 | 19.18 / 25.90 | 34.22 / 34.90 | **WIN (`-7%..-11%`):** 10 blk/SM `l1_bwd_v9` with zero `ATOM` |
| **`TCE12`** | **Folded `(1-s)^2` Hermite LUT** + AoS `L0sc` + reg-cached invariants (`0 LDG.E.U8`, `11` vs `16` barriers) | 13.60 / 19.09 | 17.73 / 23.43 | 32.02 / 32.61 | **WIN (`-5%..-10%`):** `0` kernel regressions `> 3%`, 3× 10 ps NVE pass (`<= +0.034 meV/at`) |
| **`TCE13`** (`v2=25/26`) | 2-atom/warp batching across all 7 kernels, 8-warp `head_v10`, `MaxL1` `l0_bwd_v8` | *(unpromoted)* | *(unpromoted)* | *(unpromoted)* | **SUPERSEDED / NOT PROMOTED:** Prototype in `.tmp_o/tce_rad*`; `MaxL1` on `l0_bwd_v8` hit Ada's 8 KB carveout trap |
| **`TCE14`** (`v2=27/28`) | 64-atom super-tile `head_v11` (`49 KB`, `2 blk/SM`) + 32-lane `l1_bwd_v12` | *(lost 10/10)* | *(lost 10/10)* | *(lost 10/10)* | **NOT PROMOTED:** `l1_bwd_v12` won `-5.2..-8.9%`, but `head_v11` regressed `+1.6..+1.8 ns` |
| **`TCE15`** (`v2=29/30`) | Kept `TCE14` wins + `l0_bwd_v10` (16-lane) + `l1_bwd_v13` (`ldg.cs col1`) + `head_v12` | 13.22 / 18.72 | 17.12 / 22.74 | 32.27 / 32.40 | **NOT PROMOTED:** Won `7/10` total, but `l0_bwd_v10` (`+13.6..34.2%`) & `l1_bwd_v13` (`+4.9%`) failed `<= 3%` per-kernel gate |
| **`TCE16a / 16b`** | `l0_bwd_v11` experiments | *(reverted)* | *(reverted)* | *(reverted)* | **FAILED (diagnostic gold):** `16a` hit `MaxL1` `+250%` & `ldg.cs` L2 eviction; `16b` proved `LDG.E.128` RMW + runtime XOR loses `+5.8..26.9%` vs `RED.E.ADD` |
| **`TCE16c`** (`v2=31/32`) | XOR-swizzled **`19,200 B` `head_v13`** (**`5 blk/SM`** on Ada!), `cp.async.cg` on `dG1` only, restored `l0_bwd_v7` | **13.25 / 18.57** | **17.08 / 22.64** | **31.46 / 32.36** | **PROMOTED (`10/10` wins vs `TCE12`):** `2.1–2.5×` faster than `TCE2`; `0` spills, parity `< 0.76 meV/Å`, 3× 10 ps NVE **`<= +0.013 meV/at`** |
| **`TCE17`** (`v2=33/34`) | F16-MMA accumulators (`l1_fwd_v10`, `head_v14`, `l1_bwd_v15`, `l0_mix_bwd_v8`), `__half dAT32_h`, `__match_any_sync` dedup | *(compiled 8 Dec, pending)* | *(compiled 8 Dec, pending)* | *(compiled 8 Dec, pending)* | **OPEN:** Binaries compiled in `.tmp_o/tce_rad*`; needs parity/NVE/shootout verification |

### 1.4 Honest Comparison: `TCE16c` vs `LOUPT_WS` on Same GPU (Ada `sm_89`)
- **High-accuracy STO (`~6–7 meV/Å`):** `TCE16c` (`TCE-Rad-TS 00s/00m`: `6.09/4.27` & `6.30/4.41` @ **`22.64 ns`** force-only) is **faster** than `LOUPT_WS` `s32w09` (`6.76/4.61` @ `24.13 ns` force / `29.79 ns` whole-MD) and `fmr2b5` (`6.00/4.14` @ `32.79 ns` force / `38.20 ns` whole-MD).
- **Mid/fast STO (`10–20 meV/Å`):** `LOUPT_WS` is much faster (`dag_s1_s32w05` `15.40/11.81` @ `6.50 ns` force / `8.91 ns` whole-MD vs `TCE16c` `00b` `16.42/11.90` @ `13.25 ns` force).
- **Water (`~20–23 meV/Å`):** `TCE16c` `00t` (`20.92/21.02` @ `~34 ns` force) / `00o` (`22.88/22.98` @ `32.36 ns` force) is roughly comparable to `LOUPT_WS` `s31n20w` (`18.60/18.74` @ `33.34 ns` force / `38.20 ns` whole-MD), and `LOUPT_WS` wins cleanly below `25 ns`.
- **Missing to decide promotion:** Whole-MD integration harness (`TCE` timings above are force-only CUDA graphs) and Modal B200/A100 shootouts (where B200's `7.2×` TC ratio over A100 could strongly favor `TCE`).

---

## 2. `MS1` / `MS1-v2` (Mono-Sweep Table-Free SIMT Student) — Superseded

**Motivation:** Budget-first conservative SIMT architecture targeting `< 1.0–1.3 ns` B200 whole-MD at `15–20 meV/Å` STO / `< 34 meV/Å` Water by eliminating LUTs (analytic `r^2` polynomials), Tensor-Core staging, and transpose CSR rebuilds (`bwd_send` walks undirected `il[i]` with $-\mathbf{r}_{ij}$). Implemented in `.tmp_o/ms1_kernel/`.

- **`MS1` Screen 1 (Proxy inside `LOUPT_WS`, `lmax=1, H2=0`):** Passed accuracy easily (`ms1_s1` `18.17/13.56`, `ms1_s2` `17.26/13.00`, `ms1_s3` `10.09/7.16`, `ms1_s4` `9.41/6.74` STO; `ms1_w1` `32.39/32.86`, `ms1_w2` `26.86/27.19` Water; `dag_s2_ms1s2` reached `0/5` blown on 5,000 K ramp!).
- **`MS1` Screen 2 / 2b Core Kernel Benchmarks (untrained `sm_89`, `69k` STO):**
  - 4-kernel core (`ms1_bench.cu`, 4 lanes/atom register+warp-shuffle head): **`3.281 ns/at`** (`rc=3.6`), **`3.330 ns/at`** (`rc=3.8`).
  - 7-kernel conservative `L0 + Main + Head + Bwd + L0-Bwd` (`ms1_full_bench.cu`, `Half8` `d_l0` + `uint4 __ldg`): **`6.978 ns/at`** (`rcS=rc=3.6`), **`7.073 ns`** (`3.8/3.8`), **`8.136 ns`** (`3.6/4.0`).
- **`MS1-v1` Trainer (FAILED accuracy):** Raw monomials + wrong `w_F`/`w_S` + no L0 quad/Gram stuck at `36.56 / 28.90` (`rc=3.6`) and `34.63 / 27.92` (`rc=3.8`) on STO.
- **`MS1-v2` Pure-CUDA `Dual<Real>` Trainer & Verified Benchmark (`13,280` params, `PDEG=8` Chebyshev, `L0 12->16->15` + `Q[2][5]`, `--quad-edge 0|1` `16 B / 32 B` packet, `21->8` + `8×8` Gram `73->32->1` head, 4/4 `float64` gradcheck PASS):**

| Model (`MS1-v2`) | Packet / Cutoffs | `valid / test F` (meV/Å) | `close_F` | `valid / test E` | `sm_89` Force Graph (ns/at) | `10 ps` NVE `dE` (meV/at) |
|---|---|---:|---:|---:|---:|---:|
| `ms1v2a_sto_36` | `16 B` (`quad=0`), `3.6` | 21.31 / 16.08 | — | 0.087 / 0.088 | 15.46 | +0.0255 |
| `ms1v2a_sto_38` (`+dag250`) | `16 B`, `3.8` | 19.18 / 14.62 (**17.79 / 13.93**) | — | 0.066 / 0.050 | 16.42 (16.59) | +0.0287 (+0.0319) |
| `ms1v2b_sto_36` | `32 B` (`quad=1`), `3.6` | 17.48 / 13.14 | — | 0.065 / 0.068 | 22.64 | +0.0301 |
| `ms1v2b_sto_38` (`+dag250`) | `32 B`, `3.8` | 14.68 / 10.84 (**14.03 / 10.67**) | — | 0.049 / 0.036 | 23.55 (23.63) | +0.0285 (+0.0261) |
| `ms1v2b_sto_40` | `32 B`, `4.0` | 14.16 / 10.39 | — | 0.043 / 0.044 | 26.57 | +0.0306 |
| `ms1v2b_sto_38_melt` | `32 B`, `3.8` `train_melt` | 19.59 / 16.09 | — | 0.171 / 0.156 | 24.06 | +0.0311 |
| `ms1v2a_wat_42` (`+U1`) | `16 B`, `4.2` `warp=3` | 33.95 / 34.01 (**33.15 / 33.33**) | 78.21 (81.42) | 0.415 / 0.260 | 19.27 (19.63) | +0.0082 |
| `ms1v2b_wat_42` (`+U1`) | `32 B`, `4.2` `warp=3` | 29.79 / 30.04 (**29.18 / 29.41**) | **69.99** (83.14) | 0.346 / 0.211 | 30.31 (30.37) | +0.0129 |
| `ms1v2b_wat_45` | `32 B`, `3.6 / 4.5` `warp=3` | **28.25 / 28.48** | 75.57 | 0.346 / 0.232 | 35.65 | +0.0103 |

- **Why `MS1-v2` was shelved:** Although parity (`0.17–0.25 meV/Å`) and `10 ps` NVE passed cleanly (`dt=2.0 fs` STO drifted `+0.103 meV/at`), adding the `L0` `15->128` MLP (`6.7–8.4 ns`), `head` (`4.1–4.6 ns`), and quadratic `B2` send (`9.9–11.1 ns`) pushed `MS1-v2` to `15.5–23.6 ns` on Ada — **~2.5× slower** than multi-sweep `LOUPT_WS` at matched accuracy (`dag_s1_s32w05` `15.40/11.81` @ `8.91 ns` whole-MD; `dag_s5_ms1s3` `9.73/7.08` @ `15.23 ns` whole-MD).

---

## 3. `U1-Water` Analytic Intramolecular Residual + Exact-NVE r-RESPA — Verified Win

Subtracting a 10-term exact analytic intramolecular Morse O–H + anharmonic H–O–H angle potential (`max FD err 5.9e-11`, `O(N)` cell-hash H₂O pairing in `loupt_ws_md.cuh`, `0` spills) removes **`68.55%`** of raw Water force RMS (`860.6 → 270.6 meV/Å`) and puts 100% of the neural network on a **`43.67 fs`** manifold (`tau_res / tau_intra = 4.62×` vs `9.46 fs` intra), enabling exact-NVE `k=3` (`0.5 fs` analytic inner / `1.5 fs` neural outer) r-RESPA with **optimal skin `3.00 / 1.05 / 0.50 Å`**:

| Model (`U1-Water`) | `valid / test / close F` (meV/Å) | `valid / test E` | `valid / test S` | Ada `sm_89` `331k` `k=0` → `k=3` eff-inner (ns) | Speedup (`k=3`) | `81k` `10 ps` NVE `dE` (`k=3` / `k=4`, meV/at) |
|---|---:|---:|---:|---:|---:|---:|
| `p3u1_s32c02w_u1` | 31.45 / 31.51 / 80.83 | 0.381 / 0.215 | 0.555 / 0.530 | `13.51 →` **`5.70`** (est. `~1.61` B200) | **`2.37×`** | +0.024 / +0.088 |
| `u1_dag_s32c02w` | 31.22 / 31.47 / 85.45 | 0.291 / 0.223 | 0.435 / 0.409 | `13.51 →` **`5.81`** | **`2.32×`** | +0.024 / — |
| `u1_s32w07w` | 24.68 / 24.99 / 78.77 | 0.267 / 0.192 | 0.448 / 0.439 | `26.00 →` **`10.08`** | **`2.58×`** | +0.003 / +0.111 |
| `u1_dag_s32w07w` | **24.53 / 24.69 / 76.48** | 0.195 / 0.169 | 0.483 / 0.468 | `26.00 →` **`9.80`** | **`2.65×`** | +0.003 / — |
| `sf_u1_wat_l3_48` (`lmax=3`) | **24.43 / 24.66 / 76.78** | 0.281 / 0.201 | 0.460 / 0.445 | *(trainer-only `lmax=3`)* | — | — |
| `u1_s31n20w` | 18.17 / 18.20 / 78.90 | 0.108 / 0.101 | 0.109 / 0.106 | `40.22 →` **`15.02`** | **`2.68×`** | +0.054 / +0.111 |
| `u1_dag_s31n20w` | **18.03 / 18.12 / 69.59** | **0.096 / 0.103** | 0.128 / 0.119 | `40.22 →` **`14.54`** | **`2.77×`** | +0.040 / — |
| `u1_dag_s32w10w` | 18.16 / 18.19 / 77.07 | 0.103 / 0.107 | **0.096 / 0.092** | *(`H2=32` `rc=5.5/3.6`)* | — | — |

*(Note: `k=4` `dt_out=2.0 fs` gives `2.91–3.46×` speed but drifts `+0.088..+0.111 meV/at` over 10 ps NVE; `k=5` `2.5 fs` drifts `+0.473 meV/at`. Use **`k=3` (`1.5 fs`)** for strict NVE.)*

---

## 4. `Loup-T-DF` (Direct-Force Non-Conservative Student, v1–v3) — KILLED (8 Dec 2026)

Tested in pure CUDA/C++ (`.tmp_o/loupt_df/`) on RTX 5060 Ti to determine whether dropping the `55–63%` backward pass could yield `~2×` NVT/NPT speedup. **All three iterations failed the `<= +10%` accuracy gate by `3.4–4.9×` on STO and `~50%` on Water:**
- **v1 (atom vector head, `rc=3.8, lmax=1`):** STO `60.37` (df0) / `63.69` (df2) vs conservative `s32w05` `17.57 meV/Å`.
- **v2 (wide `NB=12`, `W_F1`, `H=32`, 1,500 ep):** STO `rc=3.8` `64.39` (`lmax=2` `rc=3.8` `63.84`, `lmax=1 rc=4.5` `60.22`, `lmax=2 rc=4.5` `33.23` vs `s32w09` `6.76`); Water `47.01` vs `s32c02w` `31.17`.
- **v3 (antisymmetric pairwise edge-force MLP + signed gates, exact $\sum F_i = 0$):** STO `rc=3.8` `lmax=1` `63.89`, `lmax=2` `64.31`, `rc=4.5 lmax=2` `33.27`; Water `47.19`.
- **Root cause:** Conservative pullback $-\partial E_j / \partial \mathbf{r}_i$ transmits 2-hop angular stiffness across $a_{\text{STO}} = 3.905\text{ Å}$ for free; a direct-force forward pass cannot see 2-hop pullback without widening `rc`/`lmax`, which breaks the `>= 1.7×` Amdahl speedup ceiling (`df_md` prototype also ran `73.5–82.6 ns/at` vs `7.082 ns` `LOUPT_WS`). Full audit: [../next-2x-student-ideas.md](../next-2x-student-ideas.md#5-experimental-screen-loup-t-df-prototype-results-rtx-5060-ti-8-dec-2026).

---

## 5. Other Post-Wave-17 Structural Screens (Complete Accounting)

- **`S-F` (`lmax=3`, `--k3-paths 3`) — WIN (Accuracy, awaiting `LOUPT_WS` port):**
  - `sf_sto_l3_36` (`rc=3.6`, 15.3 edges/at, `4,735` params, `H2=0`): **`9.693 / 6.948 meV/Å`** (`-47%/-49%` vs `lmax=1` `ms1_s1` `18.17/13.56` at identical cutoff!).
  - `sf_sto_l3_38_c16` (`4.5/3.8`, `15,098` params): **`6.231 / 4.211`** (`-7.8%/-8.7%` vs `lmax=2` `s32w09` `6.76/4.61`).
  - `sf_fmr2b5_l3` (`B2-R + FMR-3`, `15,113` params): **`5.585 / 3.912`** (all-time single-model STO record).
  - Molten Salt `fmr_ms_l3_rb45_pack20_iter2` (`18,652` params): **`14.137 / 14.052`** (`-5.1%/-5.9%` vs `lmax=2`).
  - Water `sf_u1_wat_l3_48`: **`24.425 / 24.660`** (modest `-0.11` vs `u1_dag_s32w07w`; Water stays `lmax=2`).
- **`--l1-lmax1-z 38` (Per-Species `lmax=1` Mask for Sr on STO) — CONDITIONAL WIN:**
  - **Passes on `B2-R`** (`<= +0.3 meV/Å` gate): `lmax1_sr_s32w09` `6.773 / 4.717` (`+0.201/+0.178`), `lmax1_sr_sf_l3` `6.458 / 4.384` (`+0.227/+0.173`, improved E & S) — `B2-R` Layer-2 quadrupole recovers Sr's cuboctahedral distortion.
  - **Fails on `B2-V`**: `lmax1_sr_s32w06` `9.676 / 7.396` (`+1.521/+1.677` regression) because `B2-V` lacks an L2 quadrupole channel.
- **`FMR-3` on HEA Metal (`fmr_hea_l3_rb46_iter2`) — MARGINAL / BEATEN BY `B2-V`:**
  - `66.935 / 64.498 meV/Å` (`T2400 = 99.47`) improves slightly over `hea_b2r_l3_rc50` (`67.32 / 64.32`), but `B2-V` `hn1_l3_rc50` (`61.86 / 60.77`) still leads HEA by `~5 meV/Å`.
- **`S-I` Molten Salt `--rc-ang` Ablation — KILLED:** `rc=6.5` control `26.93/26.39` → `rc_ang=4.5` `35.47/34.80` (+8.55) → `rc_ang=3.8` `43.58/43.27` (+16.65), proving strong angular coupling past `4.5 Å`.
- **Other Deferred / Rejected Post-Wave-17 Concepts (Never Built):** `CF` (3.5 Å coarse-field stencil grid — breaks $O(3)$/translation invariance & $C^{-1}$ forces), `TSS` (explicit smem halo staging + tile-major `uint16` CSR — 1 warp/blk caps occupancy at 5–7 warps/SM), `#1` (per-receiver L2 gate — $p^{16}$ dilution + NVE jump), `U3/P4` (dynamic cutoff truncation — NVE jump), `P2` (Taylor-skin — 4–5 step windows), `P6` (whole-cell neural MH — $e^{-O(\sqrt{N})}$ acceptance collapse), `P7` (1-bead CG water), `#7-HMR` (alters H dynamics), `U1-STO` (lattice-tied FFT dynamical matrix — breaks on defects/melting). See [negative-results.md](negative-results.md).

*Related live docs:* [frontier.md](frontier.md) · [spec.md](spec.md) · [gpu-kernel-playbook.md](gpu-kernel-playbook.md) · [training-and-optimizers.md](training-and-optimizers.md) · [negative-results.md](negative-results.md) · [backlog.md](backlog.md)
