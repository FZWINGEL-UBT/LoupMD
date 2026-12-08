# Loup-T Active Backlog

> **How to use this backlog:** This file lists **only genuinely open, untried, or in-progress work**. Never add chronological lab logs or re-list killed ideas here. When an item is tested, move it to [`frontier.md`](frontier.md) if it wins or to [`negative-results.md`](negative-results.md) if it fails/is killed.

---

## P0 — Immediate / High-Impact Open Items

| # | Item | Concrete Next Action | Exit / Acceptance Gate |
|---|---|---|---|
| **P0.1** | **Bisect the unattributed `ws25 → ws27` B200 regression (`+6%` to `+18%`)** | Rerun `ws25` settings (`LOUPT_WS_LITE=0`, `LOUPT_WS_MD_PART=2`) on V33b for 4–6 anchors (`s21n20`, `s22n36`, `s14n12`, `s12b12`, `s12b06w`, `s23n05w`), both opposite-order passes, then bisect `V26 → V33b` on `sm_100` (A100 improved `-2%..-5%` on the same checkpoints). Arch-gate any `sm_120`-tuned change that regresses `sm_100`. | B200 whole-MD recovers to `<= ws25` baseline (`s14n12 <= 2.70 ns`, `s21n20 <= 1.11 ns`, `s23n05w <= 3.06 ns`) with `<= 0.3%` 2-pass drift. |
| **P0.2** | **Complete missing `ws27` / Wave-15 / `FMR-3` Modal B200 & A100 whole-MD timings** | Split into two Modal calls so pass 2 completes cleanly: (a) missing heavy Water checkpoints (`s29n04w4/8`, `s29n06w8`, `s27n07w`), (b) Wave 15 (`s31n*`), and (c) `FMR-3` STO (`fmr2b2/3/4/5`, `dag_s3_fmr2b5`) + `U1-Water` r-RESPA (`u1_dag_s32c02w`, `u1_dag_s32w07w`, `u1_dag_s31n20w`). | 2-pass verified B200 & A100-SXM4-80GB whole-MD numbers recorded in [`frontier.md`](frontier.md). |
| **P0.3** | **Full MD stability & observable gate on Loup-T finalists** | Retrain remaining STO Pareto finalists (`s22n36`, `s14n12`, `s12b12`, `s29n12`/`s31n07`) on `train_melt.xyz + dag250` (`melt_dag_s32w05` & `melt_dag_fmr2b5` already passed `0/5` blown). Run `10 ps` FP64 NVE, `300 -> 5,000 K` (STO) / `300 -> 2,000 K` (Water) Langevin ramps, and teacher-matched observables (RDF for Water/Salt; lattice constant for STO/Metal). | `0/5` blown on high-$T$ ramps, `|dE| <= 0.01–0.05 meV/at` in `10 ps` NVE, observables within teacher band. |
| **P0.4** | **Port remaining trainer-only accuracy winners into `LOUPT_WS`** | (a) **`--l1-gram 1` `2 blk/SM` fix ALREADY DONE** in `src/train/loupt/loupt_ws_tc.cuh` (verified `0` spills, `0` sanitizer errors, `32.48 ns` STO / `40.83 ns` Water on 5060 Ti — still needs Modal B200/A100 timing); (b) **`lmax=3`** (`S-F`: `sf_sto_l3_36` `9.69/6.95`, `sf_fmr2b5_l3` `5.59/3.91`) and **4-species Molten Salt `FMR-3`** (`14.14/14.05`, or benchmark `TC-UniMP v3` `S=4 L=3` `7.18/7.11` on B200/A100); (c) **per-species `lmax=1` mask (`--l1-lmax1-z 38`)** for Sr in `B2-R`. | `0` spills, `compute-sanitizer` memcheck+racecheck clean, trained parity `< 1–2 meV/Å`, Pareto win on B200/A100. |
| **P0.5** | **Fix remaining `k_ws_b2r_bwd_f16` spills (`4–36 B`) without losing occupancy** | 20 of 627 `B2-R` instances (`Cq=1` / `Cm=4, Cv=2`) spill on `sm_120`, and `b2r_bwd` is `25–32%` of the Water step. Avoid dropping blocks/SM (`U5 Part 1` and `LOUPT_WS_SPILL_FIX` proved occupancy beats zero-spill if blocks/SM drop). | `0` spills at equal or higher occupancy and net Water whole-MD win on B200/A100. |
| **P0.6** | **Validation hygiene upgrade (FSR §11)** | Expand SrTiO₃, Water, and Molten Salt validation sets from 30 frames to `>= 120` frames (teacher-test untouched) and add a held-out 5th system (e.g., surface or interface cell) to test recipe generality. See [`training-and-optimizers.md`](training-and-optimizers.md#31-the-30-frame-valid-set-winners-curse-fsr-11). | `>= 120`-frame valid sets live in screening scripts; 5th-system generalization check run on finalists. |

---

## P1 — Next ≥2× Speedup Candidates

Full bottleneck math, kill criteria, and screening details live in [`../next-2x-student-ideas.md`](../next-2x-student-ideas.md).

- **P1.1 — Generalized Topology-Free Reactive `E_fast` + Exact-NVE r-RESPA (`~2.4–3.0×` `ns/day`, covalent/molecular systems):**
  - Extends the verified `U1-Water` r-RESPA (`2.37–2.77×` exact-NVE on `sm_89`, `tau_res / tau_intra = 4.62`, `u1_dag_s31n20w` `18.03 meV/Å` @ `14.54 ns/eff-inner`) beyond fixed-topology H₂O to arbitrary covalent liquids, electrolytes, polymers, and MOFs via a smoothly switched ($C^2$ quintic taper, $r_{\text{cut,fast}} \le 1.8\text{–}2.2\text{ Å}$) 2B+3B bonded potential (`< 0.15–0.30 ns/at` B200).
  - **Next step:** Fit `E_fast` on `U1-Water` + one reactive/organic liquid benchmark in pure CUDA/C++, verify exact central-FD parity (`< 1e-8`), pass the mandatory `U4` timescale audit (`tau_slow / tau_fast >= 2.50`), and pass `10 ps` `k=3` NVE drift (`|dE| <= 0.05 meV/at`).
  - **Scope boundary:** Does **not** apply to homogeneous stiff crystals like SrTiO₃ (`tau_far / tau_near = 1.10`); use plain **`dt = 1.75–2.0 fs` Velocity Verlet** (`1.75–2.0×` `ns/day`, already verified on STO) instead.
- **P1.2 — Whole-MD overhead trimming toward `< 1.0 ns` B200 STO (`s21n20` at `1.114 ns`) & faster Water rebuilds:**
  - Extend fused force + Verlet integration (`V25-MD2b` / `V33-MD2`) to remaining `C0 > 0` models, and test bin-shared `k_md_fill_outer` (load each neighbor bin into `__shared__` once per home bin instead of per atom) to cut Water outer rebuilds (`~0.15 ns` B200 / `~0.30 ns` A100).

- **P1.3 — `TC-UniMP v2/v3` Follow-Up (Screen-0/1/2 COMPLETE on 5060 Ti, 8 Dec 2026):**
  - Full verified results & honest falsification live in [`tc-unimp-v2-design.md`](tc-unimp-v2-design.md#5-measured-screen-0--screen-1--screen-2-results-rtx-5060-ti-sm_120-8-dec-2026).
  - **Done:** Fixed `LOUPT_WS` `loupt_ws_tc.cuh` `L1_GRAM` `2 blk/SM` cliff (`32.48 ns` STO / `40.83 ns` Water on 5060 Ti); built zero-spill `cuBLAS`+warp-tile trainer (`0 B` stack across 85/85 kernels) and full `src/train/tc_unimp/` whole-MD engine (`5/5` 10 ps FP64 NVE `<= +0.0133 meV/at`, `0` sanitizer errors).
  - **Outcome:** Beats `s31n07` on STO accuracy (`6.15/4.20` vs `6.39/4.37`), beats V16 `sf4` on `S=4` Salt (`7.18/7.11` @ `50.94 ns` whole-MD), and beats bug-fixed `s31n20w` (`40.83 ns`) on Water `L2 shC=1` (`33.57–37.90 ns`), **but does NOT beat bug-fixed `LOUPT_WS` on STO/Water Acc whole-MD speed** (`48.90 vs 32.48 ns` STO; `51.33 vs 40.83 ns` Water) due to `perC` species-partitioning (`+6.23 ns` STO) + 2-hop 3-GEMM/`PACK64` backward floor.
  - **Optional follow-ups:** (a) Benchmark bug-fixed `LOUPT_WS` (`L1_GRAM` fix) + `TC-UniMP v3` (`S=4` Salt & Water `L2 shC=1`) on Modal B200/A100; (b) investigate `3/6` STO `5,000 K` melt ramp failures (`--cap-all` / stronger `zbl_rs` / longer `train_melt` epochs); (c) keep `src/train/tc_unimp/` trainer promoted alongside engine if desired.

> **Explicitly Retired from P1 (do not re-propose):**
> - **`Loup-T-DF` (Direct-Force Equivariant Student) — KILLED ON 8 DEC 2026** ([`../next-2x-student-ideas.md`](../next-2x-student-ideas.md#5-experimental-screen-loup-t-df-prototype-results-rtx-5060-ti-8-dec-2026), [`negative-results.md`](negative-results.md)). Failed the `<= +10%` force RMSE gate by `3.4–4.9×` on STO and `~50%` on Water; widening `rc`/`lmax` to chase accuracy makes forward-only runtime slower than conservative `s32w05`. *(Supersedes the stale "VIABLE" summary in `loup-t-ideas-to-try.md`.)*
> - **B200 Block-Sparse Spatial Tensor-Core ("FlashAttention for MLIPs") — KILLED ON REVIEW** ([`../next-2x-student-ideas.md`](../next-2x-student-ideas.md#3-idea-3-killed-on-review--b200-block-sparse-spatial-tensor-core-flashattention-for-mlips), [`negative-results.md`](negative-results.md)).

---

## P2 — Transfer to Foundation Models (`libloupmd`)

Full technical plan and ground rules live in [`../loupmd-foundation-from-student-kernels.md`](../loupmd-foundation-from-student-kernels.md). Every conv change goes into `codegen/gen_generic.py` (NVRTC-compatible inline PTX, no CUTLASS headers).

| ID | Technique | Target & Expected Gain | First Step / Go-No-Go Gate |
|---|---|---|---|
| **F1** | **Edge sums on Tensor Cores** (`Y · (R ∘ x_j)` with edges on `K`, commuted-CG trick for `x1`/`x2` senders) | `gconv_fwd_L1/L2a` & `gconv_bwd_L1/L2`; est. `1.5–2.5×` on conv | **Census first** on `sm_80`/`sm_100` + `nsys` on OMAT-0 medium (5,000-atom STO + water). Build only if `acc` chain `> 50%` of edge loop and conv `> 40%` of step. Check mean signed force error (short-`K` MMA accumulation). |
| **F2** | **Zero-atomic backward (determinism)** | `gconv_bwd_L1` first (receiver-owned gathers over reverse edge list); `~2.6–3.1%` speed, **primary win: bitwise-reproducible forces** | Prototype `gconv_bwd_L1`, verify bitwise-equal forces across 10 runs, measure per-edge buffer memory at 5M atoms, then A/B speed. |
| **F3** | **Species-sorted atom blocks** | Product & readout kernels in `generic.cu` (load per-species tables once per CTA) | Census product kernels to verify per-species weight load share before modifying neighbor-list rebuild sort key. |
| **F4** | **Low-rank radial basis (`k <= 16`)** | Replaces `10·C` (~2.5 KB/edge) spline slabs with Chebyshev × envelope; requires foundation distillation/retraining | Parked until F1 is measured. |
| **F5** | **Small-cell CUDA 13 conditional WHILE graph** | Few-hundred-atom foundation cells only (launch-overhead bound) | Compare per-atom step time at 648 vs 5,000 atoms first; low priority. |

**Order:** `F1 census → F1 prototype → F2 (parallel, bwd only) → F3 census → F4/F5 later`.

---

## P3 — Local 5060 Ti Follow-On, Large-Cell Tiling & Low-Priority Items

- **P3.1 — Port local 5060 Ti compressed-state & pair-calibration wins into `LOUPT_WS`:**
  - From [`../probe-density-student/README.md`](../probe-density-student/README.md): 16-bit compressed angular state (`512 -> 128 B/at`, GPU allocation `162.0 -> 40.5 MiB` at 331k Water, `15.20 -> 14.09 ns` whole-MD on 5060 Ti at unchanged force RMSE; keep 16-bit, **not** 12-bit which leaked `1.32–1.62 meV/at` in NVE).
  - From [`../bond-student/frontier.md`](../bond-student/frontier.md): deployed pair-table calibration (`0.4315 -> 0.1112 meV/Å³` Water stress on fresh 300/450 K trajectories) and physical O–O repulsion cap (`0/6 -> 6/6` 5,000 K STO ramp survival at unchanged cold error).
  - **Next step:** Port into main `LOUPT_WS` and verify on Modal B200/A100.
- **P3.2 — Tiled Large-Cell PCIe Bus-Bound Engine (`150M–2B` atoms):**
  - Full byte-budget design (`60–120 B/atom-step` vs `1–1.5 KB` in current host modes via device-rebuilt / 16-bit lists + halo-only FP16 state) is preserved in [`gpu-kernel-playbook.md`](gpu-kernel-playbook.md).
  - **Next steps (starts once student Pareto front settles):** (a) pinned-host ↔ device bandwidth + fake-compute overlap microbench on `leto`; (b) register `Loup-T` as a `libloupmd` model class (1-layer independent tiles first); (c) device list rebuild + 16-bit lists in `libloupmd` tiled engine; (d) 2-hop halo-only FP16 state on existing wavefront + row pool.
- **P3.3 — Low-priority / conditional items:**
  - **Load-time autotuner (`U7` / `LOUPT_WS_AUTOTUNE=1`):** Already verified on `sm_89`; expand candidate switch set and persist cache by `(GPU, arch_hash)` once `P0.1` (`ws25→ws27`) is resolved.
  - **`TCE16c` / `TCE17` (`TCE-Rad` / `TCE-Rad-TS`) validation & datacenter shootout:** `TCE16c` is verified `10/10` on `sm_89` (`22.64 ns` STO `6.09/4.27 meV/Å`, `32.36 ns` Water `20.92/21.02`, 3× 10 ps NVE `<= +0.013 meV/at`), and `TCE17` (`v2=33/34`, F16-MMA accumulators + `__match_any_sync` dedup) is compiled in `.tmp_o/tce_rad*/` but not yet gated/benchmarked. Next: run `TCE17` parity/NVE/shootout vs `TCE16c`, add whole-MD harness, and benchmark on Modal B200/A100 vs `LOUPT_WS` (see [`tce-and-experimental-architectures.md`](tce-and-experimental-architectures.md)).
  - **`A9` Hessian / FD distillation:** Dataset `sto_train_a9_fd.xyz` already built; low priority on capacity-bound STO/Water, revisit only for data-limited chemistries.
