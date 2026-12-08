# Loup-T Training, Optimizers & Experimental Discipline Playbook

Practical, high-signal playbook for distilling accurate, MD-stable conservative students in the native CUDA/C++ trainer (`src/train/loupt/`). Synthesized from [`../../OPTIMISER_NOTES.md`](../../OPTIMISER_NOTES.md), [`../archive/logs/loup-t-history-digest.md`](../archive/logs/loup-t-history-digest.md), [`../archive/logs/fast-student-redesign.md`](../archive/logs/fast-student-redesign.md), [`../archive/logs/loup-t-ideas-to-try.md`](../archive/logs/loup-t-ideas-to-try.md), and [`../../AGENTS.md`](../../AGENTS.md).

---

## 1. Optimizer Selection & Hyperparameters

### 1.1 Default Stack: Blocked SOAP + Cautious Adam

All three optimizers (Adam, Muon, SOAP) run inside fused CUDA step kernels with zero Python overhead. The default recipe applies **SOAP** to the weight matrices (radial MLPs, e3nn/degree linear maps, `skip_tp`, `weights_max`, up to `soap_max_dim = 128` in Loup-T / `64` in Loup-S) with two Loup-specific additions:

- **Blocked eigenbases (`soap_block`):** One Kronecker eigenbasis per equivariant degree block rather than one for the whole matrix. Symmetry prevents cross-degree mixing, and smaller eigenproblems converge in fewer sweeps.
- **Cautious Adam (`cautious: adam`):** Applied to species embeddings, readouts, and small contraction weights; masks elementwise updates whose sign disagrees with the gradient.

**Benchmark summary** (SrTiO₃ `s64l0` student, 300 train / 30 valid / 60 test frames, RTX 5060 Ti; valid force RMSE in meV/Å; see [`../figs/optimizers_3dec.png`](../figs/optimizers_3dec.png) and [`../../OPTIMISER_NOTES.md`](../../OPTIMISER_NOTES.md)):

| Optimizer & Setting | Budget | Valid F (meV/Å) | Step Time (bs=1) | Key Takeaway |
|---|---:|---:|---:|---|
| Adam (AMSGrad, MACE default, L2 WD `5e-7`) | 150 ep (bs=4) | 12.8 (test 9.0) | — | ~40 min in stock MACE (L4); optimizer-limited |
| Adam (our schedule, grad clip 1, peak LR 0.05) | 60 ep (bs=4) | 12.0–12.9 | 1.83 ms | Clipping at 1 (vs MACE's 10) is Adam's biggest lever |
| Adam (no L2 weight decay) | 60 / 240 ep (bs=4) | 11.0–11.45 / 8.14 | 1.83 ms | MACE's `5e-7` L2 WD costs ~1 meV/Å; still falling at 240 ep |
| Muon (8+2 NS steps, no WD, `fast60`) | 60 / 240 ep (bs=4) | 7.25–7.39 / 5.86 | 2.17 ms | Passes Adam's 60-ep level by epoch 19; NS runs every step |
| Muon (momentum `0.99`, found later) | 60 ep (bs=4) | 5.82 / 5.92 / 5.92 | 2.17 ms | `0.95 -> 0.99` saves >1 meV/Å; `0.995` diverges |
| Muon (bs=1) | 60 ep (bs=1) | 5.76 / 5.81 | 2.17 ms | Smaller batch beats batch 4 at equal epochs |
| **SOAP (`soap_block` + cautious Adam, betas `0.95`)** | 60 ep (bs=4 / bs=1) | 5.73–5.82 / 5.48–5.57 | **1.94–1.95 ms** | Eigenbasis refresh every 10 steps costs less than Muon's NS |
| **SOAP (tuned betas `0.995 / 0.997`, bs=1)** | **30 / 40 / 60 / 120 ep** | **4.76 / 4.50 / 4.21 / 3.89** | **1.94–1.95 ms** | 30-ep SOAP beats earlier 120-ep recipes; schedule forgiving |
| `loupstrain_cli` (BF16 TC SOAP + QR refresh + readout solve) | 21 ep (2.6 s GPU) | 4.37–4.49 (test 2.74–2.82) | — | Beats 7,230 s stock MACE FP64 (test 8.54–9.23) |

### 1.2 Batch-1 Beta Coupling (`0.995` / `0.997` Together)

Published SOAP betas (`0.95 / 0.95`) assume large-batch LLM training. At batch 1 (~300 steps/epoch), much longer averaging windows (~200 steps, ~2/3 of an epoch) are required:

| Recipe | `0.95 / 0.95` | `0.995 / 0.995` | `0.997 / 0.997` |
|---|---:|---:|---:|
| `soap30` | 5.80 | **4.76** | 4.80 |
| `soap40` | 5.50–5.56 | 4.52 | **4.50** |
| `soap60` | 5.22 | 4.28 | **4.21** |
| `soap120` | 4.88 | 4.00 | **3.89** |

- **Hard rule — raise both betas together:** `0.95 / 0.95` leaves >1 meV/Å on the table at every budget. Raising `beta1 >= 0.99` while leaving `beta2 = 0.95` **diverges**. Pushing to `0.999` loses again (`5.10` at 40 ep). Use `0.995` for 30–40 ep and `0.997` for 60–120 ep.
- **Other SOAP settings that matter:** SOAP-block LR multiplier `1.5×` vs Adam tensors; Adam `beta2 = 0.99`; batch 1 (batch 2 ties at equal time, batch 4 loses).
- **Settings that tie or lose (keep simple):** Refresh interval 5/20/40 vs 10; Nesterov off; decoupled WD on SOAP blocks (`1e-4`–`1e-3` tie, `3e-3` loses); EMA `0.98–0.998`; grad clip 3; cosine/geometric decay (worse than linear in Loup-S; in Loup-T, cosine to `lr-final 5e-5` with `lr-peak 0.01`, `EMA 0.96` at bs 4 is standard and insensitive within ±1.5%).

### 1.3 Muon Rules & Metal-Only SOAP-Muon (+ L-BFGS Polish)

- **Never apply L2 weight decay to Muon tensors:** Because Muon's orthogonalized step does not shrink with the gradient norm, late-stage L2 decay dominates the direction (`9.56` with L2 vs `7.62 meV/Å` without).
- **Muon momentum is razor-thin:** `0.95 -> 0.99` saves >1 meV/Å at 60–120 ep, but `0.995` diverges, and `0.99` diverges at the higher 30-ep peak LR. Of DPA4's HybridMuon additions, only extra Newton-Schulz steps (`8+2`) helped (`7.42` vs `7.65`); Magma-lite damping (`8.22`), decoupled WD `1e-3` (`7.88`), and its schedule (`7.75`) all hurt.
- **SOAP-Muon (`--opt soapmuon`) + L-BFGS polish (`--polish 200`) is a Metal-only win:**
  - On BCC HEA **NbMoTaW** (`hr2` base, `58.6 meV/Å`): SOAP-Muon reaches **`57.37` (`-2.1%`)**, and adding 200 full-batch L-BFGS polish iterations reaches **`57.17` (`-2.4%`)**. Plain Muon (`59.97–60.44`) and PSGD-Kron (`59.07–59.42`, NaN at LR `0.02`) lose.
  - **Do not use SOAP-Muon outside Metal:** It regresses SrTiO₃ (`6.14 -> 6.90`, `5.60 -> 5.97`) and Water (`23.95 -> 24.27`), and L-BFGS polish buys nothing on SrTiO₃ (`7.37 -> 7.41`) or Water (`25.25 -> 25.34`).

### 1.4 Non-Bit-Reproducibility & 1,500-Epoch Saturation

- **SOAP is not bit-reproducible (even in FP64):** Atomic-add gradient ordering differs at `1e-16` and is amplified by eigenbasis rotations of near-degenerate eigenvalues, producing `0.1–0.2` parameter divergence after 30 steps (plain Muon stays at `1e-14`). Seed spread on validation F is `~1%` (`55.5 / 55.2` Metal, `6.14 / 6.20` SrTiO₃, `25.42 / 25.14` Water). **Always compare recipes across multiple seeds.**
- **Training saturates near 1,500 epochs — students are capacity-limited:**
  - Going from `1,500 -> 3,000` epochs changes valid F by `< 1%` (`C1`: `8.48 -> 8.43`; `K3P3`: `7.14 -> 7.17`; Water: `25.52 -> 25.42`) and makes Water weights *more* sensitive to FP16 rounding (`+0.4 -> +2.2 meV/Å` on `r16`). Use `600–1,000` epochs for fast screens and `1,500` epochs for finalists.
  - **Exact-readout + Levenberg-Marquardt polish proof (3 Dec):** Running exact closed-form readout solve + full-parameter LM-CG from trained SOAP checkpoints moved valid F by only **`-0.2%` to `-1.5%`** (`kx7` `25.70 -> 25.64`, `kx9` `17.14 -> 17.09`, `kyb0` `11.31 -> 11.14`, Water `kx14` `34.93 -> 34.64`), with train F moving equally and remaining above valid F. Loup-T students sit at their optimizer optimum; further accuracy gains come from architecture/resolution or targeted failure-mode data, not second-order optimizers or SAM.

---

## 2. Data, Stability & Chemistry-Specific Recipes

### 2.1 Mandatory Melt Data for 5,000 K SrTiO₃ Stability

- **Every SrTiO₃ Loup-T student trained only on ~600 K equilibrium frames blows up** in the `900 -> 5,000 K` (4 ps) or `300 -> 5,000 K` (`5 × 2 ps`) Langevin ramp (`onsets 1,925–4,744 K`, seed scatter `~600–1,300 K`). Neither `2×` equilibrium data (`mean onset 2,802 K` vs `3,314 K`) nor `900/1,500 K` hot frames (`2,398 K`) buys MD margin.
- **Why `softnorm 1` alone fails (`S-A`):** Bounding layer-1 feature density without melt data failed **`24 / 24` ramp blocks** (`kya0–kya3`: onset lifted by `+650 K` at `rc=3.6`, zero lift at `rc=4.7`). Radial regularity priors (`--rad-prior`, `km1–km4`) also failed `24 / 24` while degrading valid F by `+1.35` to `+4.60 meV/Å`.
- **`train_melt.xyz` solves 5,000 K stability (`100%` survival):**
  - 1-layer `kn0/1/2`: **`0 / 18` blown** to 5,000 K (at a `+4.7 meV/Å` equilibrium tax: `14.23 -> 18.85–18.99`).
  - Wave-17 / `FMR-3` finalists on `train_melt.xyz` (`5 × 2 ps`, `300 -> 5,000 K` ramp):
    - `melt_s32w05`: `23.03 / 19.37 meV/Å` (**`0 / 5` blown**, `rmin 1.468 Å`).
    - `melt_dag_s32w05` (`train_melt + dag250`): **`22.14 / 18.49 meV/Å`** (**`0 / 5` blown**, `rmin 1.470 Å`).
    - `melt_fmr2b5`: `7.35 / 5.64 meV/Å` (**`0 / 5` blown**, `rmin 1.356 Å`).
    - `melt_dag_fmr2b5` (`train_melt + dag250`): **`7.04 / 5.41 meV/Å`** (stress `-35% / -40%`, **`0 / 5` blown**, `rmin 1.428 Å`).
  - **Physical O–O repulsion cap (`-oo`, `w=0.1`):** Eliminates catastrophic close-contact explosions on `fresh-75031.xyz` (`s32w16`: `10.18M -> 1,195 meV/Å`; `s32w15`: `4.00M -> 590 meV/Å`) and lifted matched 5,000 K ramp survival from `0 / 6 -> 6 / 6` at unchanged cold error.
- **Workflow policy:** Screen architectures on equilibrium `train.xyz` for speed/accuracy; retrain Pareto finalists on `train_melt.xyz` (+ DAgger) and run the 5,000 K ramp gate before deployment.

### 2.2 On-Policy Committee DAgger Refinement (`--regime-weight dagger=0.4`)

Harvesting student-MD trajectories (`400 -> 1,600 K` STO, `300 -> 900 K` Water), ranking frames by checkpoint-zoo committee disagreement (frame-level std correlates with true error at Pearson **`0.95–0.99`**), teacher-relabeling the top `250` finite frames (`max|F| <= 25 eV/Å`), and retraining delivers **zero-runtime-cost** accuracy, stress, and stability gains:

| Model | Baseline `valid / test F` (meV/Å) | DAgger `valid / test F` (meV/Å) | Additional Gain |
|---|---:|---:|---|
| `dag_s1_s32w05` (STO fast) | 17.565 / 13.030 | **15.400 / 11.812** | `-12.3% / -9.3%` at 0 ns cost |
| `dag_s2_ms1s2` (STO fast) | 17.257 / 12.995 | **16.644 / 12.811** | `300->5000 K` ramp `blown 1 -> 0` |
| `dag_s3_fmr2b5` (STO acc) | 6.000 / 4.140 | **5.877 / 4.195** | `< 5.9` valid F; stress `-17% / -11%` |
| `dag_s7_fmr2b3` (STO 8 B far) | 6.245 / 4.322 | **5.978 / 4.263** | `< 6.0` valid F w/ 8 B scalar far channel |
| `melt_dag_fmr2b5` (STO melt) | 7.345 / 5.641 | **7.041 / 5.410** | Stress `-35% / -40%`; `0/5` blown to 5,000 K |
| `dag_w3_s32c02w` (Water fast) | 31.174 / 31.245 (`close 79.65`) | **30.745 / 30.842** (`close 74.74`) | Dominates on E, F, S, and `close_F` |
| `u1_dag_s31n20w` (Water acc) | 18.166 / 18.202 (`close 78.90`) | **18.031 / 18.120** (`close 69.59`) | All-time Water record; `-9.3` `close_F` |

### 2.3 Chemistry-Specific Recipes

Different systems hit completely different physical bottlenecks (resolution, range, or body order — never channel width `C/H`):

| System | Radial Basis & Warp | Key Accuracy Levers | Data Scaling & Recipe Notes |
|---|---|---|---|
| **SrTiO₃** (oxide, MH-1 `omat_pbe`) | **`--basis-r2 1`** (zero-`rsqrtf` solid harmonics + `s=(r/rc)^2` wins on STO) | Angular order (`lmax=2/3`), `L0 +dir/+quad` (for `L=1`), 2-layer `B2-V TL` / `B2-R` + `FMR-3` relay; `nb=4` (or `rad_rank=4, nb=12`) | Capacity-bound (`366` fr, `-5.5%`/doubling); `w_stress=40`; `--q16 0`; mandatory `train_melt.xyz` + `dag250` for finalists |
| **Water** (covalent H-bond, OFF24-medium) | **`--basis-r2 0 --warp 2.0`** (**NEVER `--basis-r2 1`** — squaring compresses the `0.96 Å` O–H bond and loses `1.5–3 meV/Å`!) | Radial resolution (`nb=8–12`, `nbv=4`), `rc2 >= 4.5–5.5 Å` (2nd H-bond shell), `NO-L0` `B2-R`/`B2-P` + fused tail; `lmax=2` (`lmax=3` costs `+20%` for `-2.8%`) | Capacity-bound (`540` fr); `w_stress=30`; keep `G` low halves (`DG=2`) to avoid rounding drift; `--regime-weight close=0.35` trades `+1.4` eq for `-6..-8` `close_F` (DAgger improves both) |
| **Molten Salt** (`LiCl-NaCl-KCl`, 1,200 K) | `--basis-r2 0 --warp 0` (`warp 1/2` hurt: `9.29/9.41` vs `8.96`) | Range-bound (`rc >= 6.0–6.5 Å`, `rc2 = 6.0 Å`) + `nb=8` (`--l0-cs 1 --l0-c 2 --nb 8` fills 16 G cols for 4 species) + `FMR-3 PACK20 iter=2` (`14.14 / 14.05` at `lmax=3`) | **Data-bound** (`152 -> 552` fr = `-10%`, largest single lever); `600` ep on 552 fr saturates |
| **Metal** (`NbMoTaW` bcc HEA) | `--basis-r2 0 --warp 0` | Angular + body-order bound (`lmax 2->3` `-18%`, `3->4` `-5%` for cubic `Q4`, Gaunt triples `-4..-6.5%`), short range (`rc=4.6–5.0 Å`); `B2-V` beats `B2-R` | Saturating near `720` fr (`67.8 / 61.4 / 58.6` at `180/360/720`); use **SOAP-Muon + L-BFGS polish** (`-2.4%`) |

### 2.4 Short-Range / ZBL, Pair Tails & Classical Separation Lessons

- **ZBL switch & post-rounding `e0` refit:** Keep the ZBL core switch for close-contact safety, and **always refit per-species `e0[z]` after `--round16`** at export (reduces FP16 energy offset from `1.0–2.2` to `0.03–0.2 meV/at` with zero force change).
- **Learned pair tail (`--tail-rc 5.5`):** Pays on short-cutoff 2-layer STO (`-0.6 to -1.4 meV/Å` at `rc=3.4–3.6 Å`, `+0.25 ns` B200 via 512-interval Hermite table) and when fused into `B2-P`/`B2-R` on Water; buys nothing on 1-layer STO (`11.74 -> 11.84`) or beyond `5.5 Å` (`6.5 Å == 5.5 Å`).
- **Fixed-charge classical DSF (`P3`) is KILLED:** Subtracting rigid fixed-charge DSF + pair electrostatics degrades STO residuals by **`1.8–2.8×`** (`s32w09`: `6.57 -> 16.44 meV/Å`) and regresses Water stress (`+3.5 meV/Å³`). Long-range oxide forces in MH-1 are multi-hop many-body induction (`FMR-3`), not rigid pairwise Coulomb.
- **No long-range polarization field (`B2-Q`) for short-range teachers:** Field-free `B2-E`/`B2-V`/`B2-R` consistently beat `B2-Q` on MH-1 and OFF24-medium labels.
- **Analytic intramolecular `U1-Water` separation WINS (non-reactive Water):** Subtracting a 10-term analytic Morse O–H + anharmonic H–O–H angle potential removes `68.55%` of raw force RMS (`860.6 -> 270.6 meV/Å`), *improves* neural accuracy (`18.60 -> 18.03 meV/Å` on `u1_dag_s31n20w`), and creates a `4.62×` timescale gap (`9.46 fs` intra vs `43.67 fs` residual) enabling exact-NVE `k=3` r-RESPA (`2.37–2.77×` `ns/day`).

### 2.5 Teacher Locality Profiles (`D1`) & Committee Ensembles (`#2` / `A9`)

- **`D1` Teacher Locality Profiles (explains why `FMR-3` works on STO and fails on Water):**
  - **SrTiO₃ (`MACE-MH-1` `omat_pbe`, `float64`):** Perturbing all atoms at $r > R$ gives `3.5 Å: 506.6`, `4.0 Å: 299.4`, `4.5 Å: 235.4`, **`5.5 Å: 194.7`** (`Ti=269.1, O=141.8, Sr=66.3`), `6.5 Å: 126.5`, `7.5 Å: 104.2 meV/Å` (shell `[5.5, 6.5] Å` = `168.3 meV/Å`). Yet pairwise DSF differs by only `11 meV/Å` between `5.5` and `7.5 Å`, proving STO's long-range tail is **multi-hop many-body induction** (`FMR-3 Part B` `--b2r-iter 2`).
  - **Water (`MACE-OFF24-medium`):** Rigid H₂O outer $r_O > R$ gives `3.0 Å: 43.3`, `3.6 Å: 21.2`, `4.5 Å: 17.8`, `5.5 Å: 12.7`, `6.5 Å: 9.1`, `8.0 Å: 4.9 meV/Å`. Crucially, in shell `[3.6, 5.5] Å`, **H-only (`12.25 meV/Å`) nearly equals O-only (`13.38 meV/Å`)** because outer H positions modulate the O–H bond dipole — which is why both `FMR-3` banding/H-quieting and `S-D` shortened H–H/O–H cutoffs fail on Water.
- **`#2` Checkpoint-Zoo Ensembles & Uncertainty Calibration:**
  - **STO (Top-3 committee: `fmr2b3 + fmr2b2 + s31n07`):** **`5.412 / 3.782 meV/Å`** (`-13.3% / -12.3%` below best single `6.24 / 4.31`); frame-level committee std correlates with true force error at **Pearson `0.9907` / Spearman `0.9537`** (`valid`) and `0.882 / 0.840` (`test`).
  - **Water (5-model committee):** **`17.277 / 17.333 meV/Å`** (`-7.0% / -7.3%` below `s31n20w` `18.57 / 18.70`); frame-level std vs error **Pearson `0.9481 / 0.9429`**, Spearman `0.860 / 0.855`.
  - This strong calibration powers zero-cost on-policy DAgger frame selection (`§2.2`); an additional `A9` committee-FD probe dataset (`sto_train_a9_fd.xyz`, 366 base + 730 probes) and `sto_train_distill50.xyz` (alpha=0.50 ensemble soft-label set) are built in `distill_work/` for future data-limited chemistries.
- **Angular order (`S-F` `lmax=3`) & per-species masking (`--l1-lmax1-z 38`):** Upgrading `lmax=2 -> 3` cuts STO error `-7.8..-8.7%` (`sf_sto_l3_38_c16` `6.23/4.21`, `sf_fmr2b5_l3` `5.59/3.91`) and Molten Salt `-5.1..-5.9%` (`14.14/14.05`), and breaks `< 10 meV/Å` at just `15.3` edges/at (`sf_sto_l3_36` `9.69/6.95`). Masking Sr to `lmax=1` (`--l1-lmax1-z 38`) **passes** (`<= +0.23 meV/Å`) on `B2-R` (`lmax=2` & `3`) because Layer-2 quadrupoles recover Sr distortion, but **fails** (`+1.52 meV/Å`) on `B2-V`.

---

## 3. Evaluation Hygiene & Experimental Discipline

### 3.1 The 30-Frame Valid-Set Winner's Curse (FSR §11)

Early screening ranked ~400 runs on **30-frame** validation sets (SrTiO₃, Water, Salt) where seed-to-seed spread is `~1%` (`0.06–0.3 meV/Å`). Follow these rules to stay out of the noise:

1. **Require `>= 2%` or multi-seed agreement:** Any single-seed delta `< 2%` is a tie until confirmed on 2–3 seeds.
2. **Guard valid E and S alongside valid F:** Valid E can shift `2.5×` between optimizer runs of identical valid F (`hw4` vs `hw1`); reject candidates whose valid E or S regress `> +10%` without justification.
3. **Successive halving + cost on every point:** Screen broadly at `200–600` ep (1 seed) with an offline cost/census estimate attached; promote only the top third to `1,500` ep (2–3 seeds).
4. **Validation hygiene:** Target `>= 120` validation frames per system and keep `teacher-test` strictly untouched for final reporting.

### 3.2 Trained-Weight vs Random-Weight Precision Traps

- **Random-weight benches understate precision error by `2–8×`.** Never make a precision or quantization decision on random-init weights:
  - `PD 1` read `1.1e-3` on random weights (`~0.8 meV/Å`) but exploded to `6–10e-3` (**`4–7 meV/Å`**) on trained checkpoints (`r1`, `u1`, `u2`).
  - Plain binary16 (`a16`, `PE 1 PD 1`) read `3.8e-3` on random weights but added **`7.3–9.7 meV/Å`** vs the FP32 trainer (`+2.6–2.9 meV/Å` in quadrature) on trained `kob` / `km0` → **rejected**.
  - Split FP16 + `PD 3` + `G` hi/lo drops trained engine-vs-trainer error to **`0.01–0.10 meV/Å`** (cost `+3.0–3.6%` B200 for `PD 3`; `+2.8%` on Water for `G` low halves).
- **Use `--q16 0` (FP16-aware straight-through training) for 2-layer models:** Recovers ~half of the FP16 weight rounding loss at zero engine cost (`kob` `9.32 -> 9.07`, `koa` `7.76 -> 7.61`). Do **not** use `--g16` (rounds more aggressively than the engine and hurts accuracy).
- **Mandatory `LOUPT_WS` `DG` precision rule:** `lmax=1` students **must** run `DG=1` for tight NVE conservation (`s32w02w`: `+0.060 meV/at` at `DG=1` vs `+0.365` at `DG=2`; `s31n05`: `-0.0064` vs `+0.0859`). `lmax=2` students are clean at `DG=2` (`|dE| <= 0.03 meV/at`).
- **Always check mean signed force error:** Tensor-core FP32 accumulation truncates toward zero; a coherent signed bias fails contact cells even when RMS looks small.

### 3.3 Mandatory Verification & MD Stability Gates

1. **Math gate (before any training):** `float64 --gradcheck` checking forces, virial, parameter gradients (`rel <= 1e-6`), and $O(3)$ rotation invariance (`<= 1e-12`).
2. **Engine gate (before any Modal timing):** `compute-sanitizer --tool memcheck` (with CUDA Graph on) + `--tool racecheck` (graph off) with `0` errors/hazards; deployed parity vs FP32 trainer on **trained** checkpoints (`< 1–2 meV/Å` STO, `< 3–4 meV/Å` Water).
3. **MD gate (before declaring a finalist):**
   - `10 ps` FP64 NVE drift: target `|dE| <= 0.01–0.05 meV/at` (at production `dt`: `1.0–2.0 fs` STO, `0.5 fs` Water or `0.5 / 1.5 fs` `k=3` r-RESPA).
   - High-$T$ Langevin ramp: `0 / 5` blown on `300 -> 5,000 K` (`5 × 2 ps`) for melt-trained STO, and `0 / 5` blown on `300 -> 2,000 K` for Water.
   - Equilibrium observables vs teacher: RDF (Water, Salt) and lattice constant (STO, Metal).

### 3.4 Pure CUDA/C++ Prototyping & Full Student Contract (`AGENTS.md`)

- **Pure CUDA/C++ only (never PyTorch):** Always prototype, gradcheck, train, and benchmark new architectures directly in pure CUDA/C++ (`src/train/loupt/`). It is orders of magnitude faster than PyTorch and eliminates Python-to-engine translation surprises.
- **Full conservative student contract:** Mainstream speed/accuracy work must preserve everything current Loup-T students support:
  - General conservative atomistic PES with exact $F = -\nabla E$ and exact virial/stress.
  - All ensembles and workflows: **NVE, NVT, NPT, relaxation, defects, surfaces, and melting**.
  - Full atomic dynamics (no coarse-graining, no lattice-tied dynamical matrices, no NVT-only / equilibrium-only shortcuts). Ensemble-restricted or coarse-grained methods belong only on separate, explicitly scoped tracks.
