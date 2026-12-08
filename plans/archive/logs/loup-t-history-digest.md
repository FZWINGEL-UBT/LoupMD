# Loup-T fast-student project: history digest (30 Nov - 3 Dec 2026)

Condensed from the plan files below by a reading pass on 3 Dec 2026; the plan files are the record and win where they differ.

Sources: `plans/fast-student-redesign.md` (FSR; section / round names cited as "FSR 9b", "round ko" etc.),
`plans/deep-research-assessment-2026-12-03.md` (DRA), `plans/loup-t-spec.md` (SPEC), `plans/fast-tiers.md` (FT),
`plans/ilmlip-a100-h100-kernels.md` (headings only). "M" = measured, "E" = estimate (as the files mark them).
Units: force RMSE in meV/A ("valid F" = validation-set force RMSE unless named), speed in ns per atom-step
(force pass at dt 1e-4 fs, no list rebuilds, ~320K atoms, unless stated). "leto" = RTX 4000 Ada (sm_89) workstation;
A100 = A100-SXM4-40GB (Colab / Modal) unless noted; B200 = Modal sm_100 (148 SMs, 1,965 MHz).

---------------------------------------------------------------------------------------------------------------------

## 0. Goal, bars, conventions

- Owner's request (30 Nov): a student "as fast as possible ... ideally under 1 ns/atom-step" (originally on the H200).
  Later (2 Dec): **each system its own model, every one aiming at 5 ns/atom-step on the A100 inside its bar**;
  2 Dec night: a **one-layer B200 < 1 ns demo** as feasibility only (accuracy not required). Current brief:
  < 1 ns on B200 and <= 5 ns on A100, conservative forces (F = -dE/dx). MTS: owner says it "never worked", low priority.
- **Accuracy bars** (owner 30 Nov, FSR 10): +50% of the deployed fast50 force RMSE: **water valid F <= 34** (W0 22.9),
  **SrTiO3 <= 15** (S0d 9.9); "stable blocks" in MD. Stage-1 internal decision threshold 13.5 for SrTiO3 (leaves 1.5
  for seed noise + FP16); 9.9 called a "stretch bar". **No numeric bar is stated for the molten salt or the metal**
  (ambiguous; salt rms F 0.50 eV/A, metal rms F 1.23 eV/A).
- Teachers: water MACE-OFF24-medium; SrTiO3, salt and metal MACE-MH-1 (`omat_pbe` head). (The brief says MH-1 for all;
  the file says water labels are MACE-OFF24-medium.)
- Speed convention: sustained force pass at ~320K atoms (water 331,776 = 8x8x8 replicas of a 648-atom frame; SrTiO3
  320,000 = 10x10x10 of 320 atoms). The engine bench (`--bench` of `src/train/loupt/loupt.cu`) times the model kernels
  only; **neighbour-list rebuilds, integration and stress are not included and have never been measured on the B200**
  (DRA 1.6, 5.5). 40K-atom benches read ~15-20% off (A100 slower at 40K due to tail waves; leto faster at 40K by L2
  residency) - use 164K-320K figures (FSR p43-p47, 13).
- GPU ratios (M): A100 -> H200 1.9-2.1x on fast50 (SM x clock 1.72x); leto -> A100 for the V16 kernels: k1 2.98 / 2.35,
  k3 2.23 / 1.94, k2 1.93 / 2.08, k2b 1.41 / 1.42, k0/k0b 3.1-3.5 (memory-bound); overall leto/A100 ~1.89-2.1
  (FSR Stage 3 A100 run 1; 13 A100 reading). **B200 / A100 = 2.0-2.08x** for the A100 builds (issue/latency-bound code
  scales with SMs x clock, 1.91x, not tensor cores), k3 FP32 lane-per-edge 2.29x (FSR 13 B200).

---------------------------------------------------------------------------------------------------------------------

## 1. Starting point: deployed FastLR-SK (`arch=ilmlip`) "fast50" students (FSR 1, FT)

| | water_zG (W0) | sto_final (S0d) | W1c (one layer, smallest) |
| --- | ---: | ---: | ---: |
| A100 step, ~320K atoms, dt 1e-4 (M) | 25.78 | 22.47 | 9.22 |
| H200 step (M) | 12.3-13.8 | 12.3-13.8 | ~4.6-5 (E) |
| valid F (M) | 22.9 | 9.9 | 45.4 |

Shapes (FT): W0 lmax 2, lfeat 2, channels 16,16,16, c 2,2, cutoffs r 4.2 (L1) / 5.8 (LR); S0d lmax 3, lfeat 1,
16,16,12,8, c 4,4, r 4.6 / 4.6; W1c one layer, lfeat 1, 8,8,8, r 4.0. All stable in 10 ps NVE and Langevin blocks except
S1c (one layer SrTiO3 lmax 2 12,8,8 r 4.0: 87.7 meV/A, 5/10 blocks blown at 900 K).

Where the step went (FT "Where a step's time goes", A100, M):
- Model kernels 77-93% of the step; per-step edge compaction 6-15% (W0 3.04 ns, two cutoffs -> dual compaction of a
  6.7 A list); list rebuilds at MD dt 4-14% (W0 at 0.5 fs: 3.52 ns, rebuild every 12 steps, ~1.8 model steps each,
  42 ns/atom per rebuild, ~0.35 ns per list entry); integrator + guards 1-2%; no launch gaps at 320K.
- Model by part (ns/atom-step, W0 / S0d / W1c): LR-SK polarisation edges bwd/fwd 5.64/3.50, 3.21/1.75, -; L1 edges bwd
  (precontract)/fwd (sum-swap) 3.75/2.15, 4.16/3.65, 3.31/1.97; L1 node bwd/fwd 1.75/0.98, 2.12/1.14, 1.02/0.67;
  polarisation MLP 1.65, 1.71; q/p heads 0.92/0.68, 0.94/0.67; readout GEMMs 1.71, 1.71, 0.78.
- **Edge kernels 52-60% and scale with edges x (lmax+1)^2 x n_base, not channels**: W1c (8,8,8, r 4.0) pays 0.88x of
  W0's L1 edge time (16,16,16, r 4.2) = the edge ratio (4.0/4.2)^3 = 0.86. Precontract bound by shared-memory / L1
  wavefronts, not FMAs.
- Long-range block most expensive: water polarisation edges 9.1 of 26 ns + heads/field MLP 3.3. Dropping the field:
  water +19% (WP 27.2), SrTiO3 2.2x (SP 20.1). One shared cutoff 4.6 (WS) 27.3, 1.19x faster.
- One layer not enough for oxides (3-9x force error on SrTiO3; water +55-100%).
- Channels are cheap; dense maps already on tensor cores (two-half FP16, ~15% of model). A100 drew 85-96 W of 400 W.
- Within FastLR-SK, cutoffs/channels/lmax/field give at most ~1.3-1.5x inside +50% (FT routes 1-3, edge-lean presets
  WE1-3, SE1, SLa/b). Impulse MTS loses to a larger plain dt (FT route 2: LR force is 60% of water's force RMS and
  follows bond motion); water_zG holds 1.0 fs, sto_final 2-3 fs.
- H200 kernel sums (FT Estimates, nsys): water_zG 13.85, sto_final 13.11 ns.

---------------------------------------------------------------------------------------------------------------------

## 2. The model as it stands (Loup-T, "V16" engine shape)

### 2.1 Equations (SPEC + FSR additions)

Geometry (SPEC 1): full ordered edge list (both directions), vec_e = x_i - x_j + shift, r, u = vec/r.
Radial basis: t = r/rc, envelope env(t) = 1 - 21t^5 + 35t^6 - 15t^7, warp w(t) = (1+a)t/(1+at) (a = `radial_warp`),
x = 2w - 1, phi_n = T_n(x) env(t) (Chebyshev), n = 0..nb-1, |phi_n| <= 1. Y_lm component-normalised real harmonics
(l = 1 is sqrt(3)(x,y,z)), in the engine computed as homogeneous polynomials with grad Y = (dP - l Y u)/r and Euler's
theorem for the contraction (kt_l1 v5, v9). Cost per edge: one rsqrt + one rcp (MUFU) + short FMA chain.
Optional switches added later: `--ron` / `--ron2` flat-top C2 switch 1 - 10u^3 + 15u^4 - 6u^5, u = (r - r_on)/(rc - r_on)
per hop (FSR 9e Stage 1).

**Layer 0 (compressed, `--l0 nb0 --r0 r0 --l0-c c0`; FSR 9e MicroHop rounds, round b):** per-sender linear features
of j's own neighbourhood inside r0: per-species radial sums (Fq = 9 feature columns at nb0 3, 3 species, no dipoles;
optional dipole Gram `--l0-dip`, neutral/harmful), compressed by a learned Wl0 (c0 x Fq) to c0 sender scalars
s_j = W0 w_j. In the engine `k0` computes s_j = W0s phi0(r_jk) (8 lanes an atom) and `k0b` its force backward
(gather, no atomics). These c0 columns join the species blocks of G: G has (S + c0) x nb columns per lm (SrTiO3 S 3,
c0 1, nb 4 = 16 = the MMA's K). `--l0-cs 1`: the species one-hot goes into layer 0's mixing instead of its own G block,
so G has c0 x nb columns whatever the element count (salt / metal layout `--l0-cs 1 --l0-c 2 --nb 8` = 16 columns).
Default ranges: nb0 3, r0 4.3 (= rc in later rounds, "r0 = rc").

**Layer 1 (SPEC 2):**
```
G_i[lm, s, n]  = sum_{e=(i<-j), z_j=s} Y_lm(u_e) phi_n(r_e)          (+ c0 layer-0 columns: phi_n s_j)
A_i^l[m, c]    = sum_{s,n} G_i[lm, s, n] C1_l[z_i, s, n, c]            c = 0..C-1
soft norm f_i  = (a0/sigma0)(1 + q_i/(sigma0^2 kappa^2))^(-1/2), q_i = sum A^2 / D_A   (later --softnorm 0: no loss)
P^l = Ah^l U_l^T, Q^l = Ah^l V_l^T  (K2 projections);  d^l[k] = sum_m P^l[m,k] Q^l[m,k]   (nu2, FACTO eq. 6)
K3 / nu3 (option): t112 = p(P1)^T M(R2) p(Q1);  t222 = tr(M(P2) M(Q2) M(R2))  (M = symmetric traceless 3x3 of l=2)
x_i = ([Ah^0, d^1..L, t] - mu)/std;  h_i = SiLU(W1 x_i + alpha[z_i]);  E1_i = scale <u[z_i], h_i>
```
K3 path options: `--k3-paths 1` = p112^T M(r112) q112 only ("path 0"); `--k3-paths 3` = p M q + tr(M(a)^3) (one
projection in all three slots); `--k3-paths 4` adds p^T M(a)^2 p (no gain). With softnorm 0 and np = 2 K2 = C,
Wp_l and Wv fold into C1 (`C1F_l[z] = C1_l[z] Wp_l^T`, `C1V`): k1 forms P/Q and vr directly from G (the "fold").
**K3g / A2 (Gaunt triples, `--k3g`):** t_k = sum G(l1 a, l2 b, l3 c) P_a Q_b R_c with the Gaunt table of the trainer's
own harmonics; new couplings at lmax 3: (1 2 3), (2 3 3); at lmax 4: (1 3 4), (2 2 4), (3 3 4), (2 4 4), (4 4 4).
"Aliased" slots (`/ppp`, `/ppq`, ...) reuse the power spectrum's own P/Q columns (no new projection tiles): **A2** =
123:8/ppp + 233:8/ppq; **A4** = A2 + 123:8/qqq + 233:8/qqp; "new columns" = own projections per slot.

**Layer 2 variants (SPEC 3, FSR 4.2, 9c-9e):**
- **none** (one-layer student).
- **B2-S**: xm_j = Wx h_j + bx; m_i[k] = sum_n W2[n,k] sum_e phi_n xm_j[k]; h2 = SiLU(W3[h, m] + alpha2); E2 = scale <u2, h2>.
- **B2-E**: equivariant aggregation of scalar senders: G2_i[lm,n,k] = sum_e Y phi xm_j[k], contraction C2, cross nu2
  terms with layer 1, MLP.
- **B2-Q**: FastLR-SK's LR-SK block (charges, dipoles, pair energy, polarisation field) on the shared cutoff.
- **B2-V (the adopted layer 2)**: scalar messages G2 (Cm channels) plus Cv l=1 vectors v_j of layer 1 sent through 4
  depthwise radial filters: transport g_t(r) v_j (`Wvt`), longitudinal dipole-dipole g_l(r)(v_j.u)u (`Wvl`),
  dipole-divergence g_d(r)(v_j.u) (`Wvd`), scalar-gradient g_g(r) x_j u (`Wvg`); contracted with the receiver's v_r
  into 5 O(3) invariants (v_r.d1, v_r.d2, |d1|^2, |d2|^2, d1.d2) -> head MLP (H2). No spherical harmonics in layer 2.
  `--nbv` = layer 2's own radial count; `--rc2 < rc` short second hop with flat-top `--ron2`.
- **B2-P / B2-Q one-pass bilinear (FastLR-SK receiver-owned pair energy, `--layer2 P / Q`)**, P1 P-block, B2-VT
  (vector + tensor senders), B2-EF, B2-V-Trim: see section 4.

**Energy / forces (SPEC 4):** E_i = sw_i E_ml_i + Ezbl_i + e0[z_i] (ZBL switch), g_e = dE/dvec_e, F_j += g_e,
F_i -= g_e, virial sum sym(vec (x) g). Conservative everywhere. e0 refit after FP16 rounding (rounded energy offsets
1.0-2.2 meV/atom -> 0.03-0.2).
**Pair tail (`--tail-rc RT`, round kt):** learned two-body radial term per species pair, K Chebyshev x
(1 - (r/RT)^2)^3 out to RT (5.5-6.5 A), linear in its weights; engine `k_v16_tail` (Chebyshev) or `k_v16_tail_tab`
(512 Hermite cubics in u = r^2 per species pair, no sqrt).

### 2.2 Hyperparameter names and the current models

Engine ("narrow") shape: **C 16, K2 8, H 32 (layer 1); Cm 16, Cv 4, H2 32 (layer 2); nb 4** (water nb 8 / nbv 4);
kH2 32 / kCm 16 / H 32 / K2 8 are hard-coded lane layouts in the V16 kernels; Cv 8 runs only on the generic (slower)
layer-2 kernels; TcShape takes NB 4 or 8 and G's 16 columns per lm (S + C0 groups x NB = 16).

| name | layers | lmax | rc (rc2 / ron2) | widths | layer 0 | extra | valid F | notes / source |
| --- | --- | --- | --- | --- | --- | --- | ---: | --- |
| run 2 | 2 (B2-V) | 2 | 4.6 (3.7 / 3.0) | C16 K2 8 H32, Cm16 H2 32, nb 4, Cv4 | none | | 12.39 (seed 2 12.58) | SrTiO3, 600 ep, Stage 1 |
| n6 | 2 | 2 | as run 2 | as run 2 | nb0 3, r0 4.3, no dip, uncompressed | | 9.04 | SrTiO3 (Modal) |
| C1 | 2 | 2 | 4.3 (3.7 / 3.0) | as run 2 (Cm 16; Cm 8 candidate 8.87 at c0 2) | c0 1, r0 4.3 | | 9.00 | SrTiO3 engine candidate, A100 9.75 |
| u1 | 2 | 2 | C1 layout, softnorm 0 | | c0 1 | K3 paths 3 | 7.48 / 7.54 (600), 7.14 / 7.13 (1,500) | SrTiO3 |
| ks1 | 2 | 3 | rc2 3.7 | | c0 1 | K3P3 | 6.39 (1,500; seeds 6.39/6.44/6.41) | SrTiO3, A100 10.64-11.14 |
| u3r | 2 | 2 | 4.3 (3.2) | engine shape | c0 1, index list in k0 | K3 | 7.86 (600; 7.83-8.01) | SrTiO3 cheap two-layer, A100 8.39-9.90 |
| km0 | 1 | 2 | 4.7 | C16, l0c 1 | c0 1 | K3 | 14.23 (3,000 ep), 5.1k params | SrTiO3 = "L2_47" bench shape |
| kq2 | 1 | 2 | 4.7 | C16 | l0c 3 | | 11.74 | SrTiO3 (engine time not measured: 6 G groups) |
| ko6 / ko5 | 1 | 2 | 4.7 | C16 / C32 K2 16 H64 | l0c 8 | | 11.68 / 10.42 (9.2k / 21k params) | SrTiO3 trainer-only |
| kob | 2 | 2 | 3.6 (3.6) | engine (narrow) shape | (c0 1) | | 8.91 (seed 2 8.88), r16 9.32, --q16 0: 9.07 | SrTiO3 = "2L36" (15.4 edges/atom) |
| kod | 2 | 2 | 3.8 | narrow | | | 8.11 | SrTiO3 |
| koe | 2 | 2 | 3.6 | narrow | l0c 8 | | 8.70 | SrTiO3 |
| koa | 2 | 2 | 4.0 (4.0) | narrow, 8.4k params | | | 7.53 (r16 7.76, q16 0.5 7.61) | SrTiO3 = "2L40" (20.2 edges) |
| ko7 / ko8 / ko9 | 2 | 2 | 3.6/3.6, 4.0/4.0, 4.0/3.2 | C32, Cm32 Cv8 H2 64, 34k params | | | 7.21 / 6.12 / 6.66 | SrTiO3 wide (trainer only); ko8_melt 7.29 |
| koc | 2 | 2 | 3.6 | narrow layer 1, wide layer 2 (Cm32 Cv8 H2 64) | | | 7.98 | DRA 1.4 |
| kq3 | 2 | 2 | 3.6 | narrow | l0cs 4 | | 8.78 (q16 9.03) | SrTiO3 |
| kt6 | 2 | 2 | 3.6 | kob | | tail RT 5.5 | 8.23 (q16 8.36); seed 2 8.30 | SrTiO3 |
| kw0 | 2 | 2 | 3.6 | kq3 | l0cs 4 | tail 5.5 | 8.13 | SrTiO3 |
| "2L43" | 2 | 2 | 4.3 (3.2) | engine | | | (u3r shape) | B200 bench shape (24.7 / 12.0 edges) |
| "L3_46" | 1 | 3 | 4.6 | | c0 1 | | 13.48 (1,500) | B200 bench shape |
| wl1 | 2 | 2 | 4.5 (4.4) | nb 8 / nbv 4, Cv 4 | none (S 2 C0 0) | K3P3 | 25.58 (1,500), 25.42 (3,000) | water, A100 14.27 |
| wz3 | 2 | 2 | 4.5 (4.4 / 3.7) | nb 4 | c0 2 | K3P3 | 27.57 / 27.80, 26.85 (1,500) | water |
| nv1 | 2 | 2 | 4.5 (4.4) | nb 8 / nbv 4 | none | K3P3 | 26.10 (seed 2 25.96) | water |
| sf1 / sf4 / sf8 / sg5 | 2 | 2 / 3 / 2 / 3 | 6.5/6, 6.5/6, 6/5.95, 6/5.95 | c0 2 x nb 8 / nbv 4 (--l0-cs) | cs c0 2 | K3 | 8.96 / 8.32 / 9.25 / 8.51 (552 frames) | salt |
| hm1 / hn1 / hn3 / ho1 | 2 | 2 / 3 / 3 / 3 | 5.0/4.6, 5.0/4.6, 5.0/3.6, 5.0/4.6 | salt layout; ho1 Cv 8 + nbv 8 | cs c0 2 | K3 | 74.9 / 61.4 / 62.2 / 58.5 (360 fr); 71.4 / 58.6 / 59.3 / 55.3 (720 fr) | metal |

(Hyperparameter meanings: lmax = angular order of Y in layer 1; rc = layer-1 cutoff; rc2 = layer-2 cutoff; C = layer-1
atom mixing width (C1 maps, applied after G - not an edge width); K2 = nu2 projection count; K3 = three-body projection
count; H = layer-1 MLP hidden; Cm / Cv = layer-2 scalar / vector message channels; H2 = layer-2 head hidden; nb / nbv =
radial basis size layer 1 / layer 2; nb0, r0, c0 = layer-0 basis, range, compressed columns; l0c / l0cs = --l0-c /
--l0-cs columns.)

### 2.3 Training recipe and data

- Native CUDA C++ trainer (`src/train/loupt/`), **no PyTorch** (owner 30 Nov). Loss gradient by reverse-over-forward
  (tangent pass of the force pass along v = dl/dF, then reverse; SPEC 5); float64 and float32 builds of one source;
  every option float64-gradchecked (relative 1e-6-1e-9). Speed: 600-epoch SrTiO3 run 87-133 s on workstations (leto
  0.14 s/epoch, A100 0.17), salt 0.054 s/epoch.
- Recipe inherited from water_zG / sto_final (FSR 5): stress weight 30 (water) / 40 (sto), molecular COM/torque terms,
  contact weight 0.03, E0 per species, cosine schedule, lr-final 5e-5, weight decay, EMA (cap 0.96 at bs 4). Optimizer
  default **SOAP** (soap_max_dim 128; rest cautious Adam), lr peak 0.01. Screens: phase 1 400 epochs water / 150 SrTiO3;
  later rung lengths 600 / 1,500 / 3,000 epochs. Training saturates near 1,500 epochs (SrTiO3 C1 softnorm 0: 600 8.86,
  1,500 8.48, 3,000 8.43; K3P3 1,500 7.14, 3,000 7.17).
- `--round16`: evaluate with dense weights rounded to FP16 (engine's PD 2); `r16` columns. `--q16`: FP16-weight
  training (straight-through, master weights FP32).
- Data (frames x atoms): **water** `train_aug` 540 / valid 30 / test 60 / close 48 (192-648 atoms; MACE-OFF24-medium).
  **SrTiO3** 366 train / 30 valid / 60 test (320 atoms; MH-1 omat_pbe); training data at ~600 K (MD section); `train_melt`
  adds melt frames up to 5,000 K (round kn); a "2x" set and a "hot" set (900 / 1,500 K) in round kk/kl. **Molten
  LiCl-NaCl-KCl** at 1,200 K: 152 train frames (216 atoms, 4 species) / valid 30 / test 60, later `train_big` 552
  frames; rms F 0.50 eV/A; 12.4 edges/atom at 5.0 A. **Metal NbMoTaW** bcc HEA: 250-atom 5x5x5 cells, a0 x 0.985 / 1 /
  1.015, 300 / 1,200 / 2,400 K; 360 train / 90 valid / 90 test, later 720 train; rms F 1.23 eV/A; teacher a0 3.2348 A.
- Seed spread ~1% (metal 55.5/55.2, SrTiO3 6.14/6.20, water 25.42/25.14); valid sets of 30 frames ranked ~400 runs
  (winner's curse flagged, FSR 11).

---------------------------------------------------------------------------------------------------------------------

## 3. Engine

### 3.1 Kernels (V16: `loupt_tc_v16.cuh`, generated `loupt_tc_v16_l2*.cuh`)

- **k0**: layer-0 sender scalars s_j (8 lanes an atom; later index list, bit 24). **k0b**: layer-0 forces (gather).
- **k1**: layer-1 forward on tensor-core tiles of 16 same-species atoms (warp per tile, TW 2 = two warps a tile):
  edge stage (r, Y, phi, hi/lo split, staging Phi rows), edge MMA G = Y^T Phi (m16n8k16, edges on K), dense forward
  (C1F products, nu2, K3), head MLP, writes h, xm, vs (FP16 packed sender rows) and G for k3.
- **k2 / k2h**: layer-2 forward (gather j's rows, radial filters SIMT FP32, head on tensor cores; k2h = two atoms a
  warp, P3 prefetch, PL pipelined gather). **k2b / k2bp**: layer-2 backward (zero-atomic: each pair's force computed
  from both ends; k2bp = 4 atoms a block, 2-edge batches; no MMA at all).
- **k3**: layer-1 reverse: Z1b + Xb, dense reverse (C1FT), recompute edge geometry, edge MMA for T (dE/dY, dE/dphi) or
  **SB** lane-per-edge FP32 backward (OPT 4096), force contraction + atomics (sender by `red.global.add`, receiver by
  warp sum).
- **tail**: `k_v16_tail` / `k_v16_tail_tab` (8 lanes an atom).
- Earlier kernels: `kt_l1` v1-v10 (one-layer fused TC kernel), `kf_l1` (SIMT fused), B2-S (`loupt_tc_b2s.cuh`, k1/k2/k2b/k3),
  B2-E (`loupt_tc_b2e.cuh`), B2-V v1-v3 C 32 (`loupt_tc_b2v*.cuh`), B2-P (`loupt_tc_b2p.cuh`).
- One-layer engine path `LOUPT_V16_ONE=1` (k0 + k1 + k3 + k0b; no k2/k2b), chunked edges `LOUPT_V16_CH=1` (OPT 2048,
  16-edge chunks, two a pass), lane-per-edge k3 backward `LOUPT_V16_SB=1` (OPT 4096).

### 3.2 Precision scheme

- PE = edge-product precision, PD = dense-product precision: **3** = HH + LH + HL (hi/lo split FP16, ~22 bits),
  **2** = HH + LH (exact when weights are FP16 numbers), **1** = single binary16. "a16" = PE 1 PD 1 (plain binary16);
  "ae2" = PE 2. PD 3 on the fold = unrounded weights as hi/lo uint4 packs (bit 20). Bit 15 = G crosses k1 -> k3 as one
  binary16 (rounded to nearest; truncation gave a -1.04e-3 mean signed force bias); "G low halves kept" = bit 15 off
  (hv 1582067 / 7873523).
- Rules (FSR 3, 6.3): only split forms passing the 3x float32-vs-float64 gate; single-pass FP16 failed on FP32-trained
  students (LOUP_S_DESIGN 732). TC FP32 accumulation truncates (mean signed error check required).
- **Measured precision on trained checkpoints (round "trained-weights", "precision 2x2"; engine vs FP32 trainer, rms
  meV/A on six valid frames):**

| hv | saved G | dense weights | kob (2L rc 3.6) | km0 (1L rc 4.7) |
| --- | --- | --- | ---: | ---: |
| 6857715 (production) | single half | PD 2 | 2.85-3.75 | 2.74-3.42 |
| 7906291 | single half | PD 3 | 1.16-1.31 | 0.72-0.90 |
| 6824947 | hi + lo | PD 2 | 2.60-3.53 | (path bug) |
| 7873523 | hi + lo | PD 3 | **0.08-0.10** | **0.01-0.02** |
| 7119859 (plain binary16) | | | 7.33-7.99 | 8.35-9.73 (kn0 melt: split 1.05-1.39, plain 6.77-7.38) |

  Plain binary16 adds +2.9 (kob) / +2.6 (km0) meV/A in quadrature: **rejected for one and two layers**. Random-weight
  bench underestimates trained-weight error 2-8x: precision decisions only on trained checkpoints (FSR "engine on
  trained checkpoints"). PD 1 on trained weights: 6-10e-3 of rms F (4-7 meV/A): withdrawn. FP16 weight rounding vs
  teacher: kob 8.91 -> 9.32, koa 7.53 -> 7.76, km0 14.23 -> 14.27 (round16); `--q16 0` trains back half (kob 9.07).
- Water's PD 3 / G-low-halves story: deviation grew with training (nv1 3.7-4.6, p1 6.3-7.2 meV/A at bit 15); keeping
  G's low halves for k3 gives 0.08-0.19 meV/A (water) for +2.8% time; SrTiO3 +7.6% for 0.7 meV/A (not taken there).
- B200 cost of PD 3 (7906291) +3.0-3.6% (round m); on leto +1.1-1.7%.
- Folds: W1 istd fold, Wp/Wv into C1 (`C1F`) packed in double then rounded once (leto -15%, k3 -34%, deviation 4x
  lower). FP16 overflow on folded W1 istd for tiny-std nu3 features (fz18 guard, then unfolded istd in fz21).

### 3.3 Per-kernel times (ns/atom-step, M)

A100 (320K atoms):
- **C1** (hv 41971, exact best, 1-2 Dec): k0 0.36, k1 1.57, k2 1.86, k2b 2.68, k3 2.86, k0b 0.40 = **9.75**; PD 1
  variant 74739 9.36 (later withdrawn on trained weights).
- **u3r** (2 Dec A100 reading): k0 0.35, k1 2.01, k2 1.72, k2b 2.41, k3 2.97, k0b 0.44 = **9.90**; ks1 0.36 / 2.15 /
  1.95 / 2.76 / 3.50 / 0.44 = 11.14. After occupancy caps (k2h bound 4, k2bp bound 4: 2:24683507) u3r 9.44, ks1 10.64;
  packed rows u3r **9.17** (k2 1.37, k2b 2.00); stall fixes **9.12**; k3 MINB 7 on sm_80 u3r HI 8.72; SB u3r HI **8.42**
  (k3 2.29), round 7/8 u3r HI SB **8.39**; u3r PD 2 + SB 7.90.
- A100 phase profile (u3r): k1 = edge basis + stage 50.7%, edge MMA + G 29.9%, G out 4.7%, dense fwd 9.3%, head 5.3%;
  k3 = Z1b + Xb 11.8%, G in 2.3%, dense reverse 18.8%, edge geometry + stage 33.2%, edge MMA + T 20.4%, contract +
  atomics 13.5%. Of layer 1's 5.0 ns: per-edge SIMT ~2.0, edge MMAs ~1.2, force contraction ~0.4, everything C/H touch
  ~1.2. Layer 2's per-edge work ~4.1.
- One layer (A100, SrTiO3): rc 3.6 PD 2 3.97 (k0 0.29, k1 1.16, k3 2.11, k0b 0.39) -> k3 MINB 7 3.76 -> SB **3.43**
  (k3 1.53), rc 3.3 SB 3.18, bit 24 off **3.10**; rc 4.0 5.03, rc 4.6 5.85 (PD 3 4.78 at rc 3.6). Round 8: L2 rc 4.6
  **5.01** (k0 0.47, k1 1.64, k3 2.35, k0b 0.53).
- Water (A100, 2:24650739, G low halves): wl1 4.5/4.4: k1 2.66, k2 2.82, k2b 4.75, k3 3.99 = 14.27; 4.0/3.6 9.74
  (2.00/1.93/2.90/2.86), packed 9.50; 4.2/3.2 8.76 -> 8.73 (stall fixes).

leto (sm_89, 320K): u3r k0 0.51, k1 4.72, k2 3.57, k2b 3.43, k3 5.78, k0b 0.66 = 18.7 (p47). Layer 2 on leto: per-edge
slopes k2 0.07 / k2b 0.12 ns, intercepts ~2.7 / ~1.9 ns (round z). leto phase profile p51: k1 edge basis + stage 44.5%,
edge MMA + G 38.6%; k3 edge geometry + stage 32.1%, edge MMA + T 22.2%, dense reverse 16.7%.

B200 (320K, latest builds):
- u3r 4.23 (k0 0.14, k1 0.93, k2 0.69, k2b 1.00, k3 1.30, k0b 0.18); with SB **3.88** (k3 0.97); u3r at 878K 4.05;
  water 4.2/3.2 4.23; two-layer rc 3.3/3.2 SB 3.27.
- One layer: rc 3.3 SB 1.49 (k0 0.105, k1 0.595, k3 0.634, k0b 0.141; MMA backward 1.69); rc 3.6 1.61.
- Round k/l/m (two layers, a = per-lmax k3 MINB): 2L36 3.516 (a), a16 **3.270** (k1 0.51, k2 0.77, k2b 1.11, k3 0.60);
  2L40 4.211 / a16 3.927; 2L43 3.689 / a16 3.407 (k2 0.69, k2b 1.00); round l production 2L36 3.296 (k2 0.771 /
  k2b 1.117), 2L43 3.432; round m with FFMA2 (6857715) 2L36 3.45, 2L40 4.15, 2L43 3.63, L2_47 2.41 (PD 3: +3.0-3.6%).
  **Layer 2 = 57% of the two-layer step at 15 edges/atom** (k2 + k2b 1.89 of 3.30).
- One layer L2_47 (rc 4.7): round f 2.570 -> 2.517 (FFMA2 split), round h 2.478, round i 2.439 (k1 0.973, k3 1.037),
  round j 2.441, round k (a) **2.415**, a16 2.081 (k1 0.70, k3 0.95; precision rejected). L3_46: 2.686 (k3 1.295-1.299).
- Pair tail on B200: Chebyshev 0.43 ns (2L36 + 5.5 A, 56.5 pairs/atom), 0.56 (2L40 + 6.0 A, 76 pairs); table form
  0.256 / 0.320; 8 lanes/atom 0.250 -> **kt6 shape 3.46 + 0.25 = 3.71**.

### 3.4 Instruction censuses (M)

- kt_l1 v1 (water rc 4.0 one layer, precision 3): 1,740 warp instr/atom, IPC 1.24, 255 regs, occupancy 12.5%; MMAs
  ~104 per atom (~210 SM-cycles, 1.4 ns A100) of ~9.65 ns; v2 1,592, IPC 1.70; v9 IPC 2.02, 496M instr; v10 486M.
  Plan count (FSR 9, E): ~275 SM-cycles/atom (1.8 ns A100) for a two-interaction layer 1; A100 = 152 SM-cycles per
  atom-ns.
- B2-S v2 ncu: k2 + k2b 1.04 billion SIMT instructions (56% of time on water rc 4.5). B2-E k2 4.58B instr.
- **One-layer A100 rc 3.6 PD 2 (2 Dec night): k0 82, k0b 111, k1 393, k3 588 = 1,174 warp instr/atom** -> 1.93 ns A100 /
  1.04 ns B200 at full issue; k3 166 regs, 12 warps/SM, issue 47%; k1 118 regs, issue 57%. Flat SB k3 at rc 3.3: 115M
  instr (MMA path 188M at rc 3.6), 128 regs, 25% occupancy.
- **Per edge (5060 Ti ncu, rc 4.7 - 3.8 difference): k1 12.1, k3 15.4 warp instr/edge = 27.5**; elementwise FP32 3.8 +
  9.2 = 13.0, HMMA 0.5, rest moves/integer/control (~14 non-FP). Per atom fixed ~345 (layer 1). At 36.3 edges:
  1,343 warp instr/atom -> 1.19 ns B200 floor at 4 issue x 148 SMs x 1.9 GHz; measured k1 + k3 2.01 ns = 59% issue
  efficiency (DRA 1.1; ncu says 56-60% issue use).
- Static SASS (sm_100a): per-edge geometry 167 SASS of 312 forward + backward; k1 instance 11,336 SASS instructions.
- **Layer 2 (5060 Ti ncu, rc2 3.2 -> 3.8): k2h 12.3 warp instr/edge + 236/atom; k2bp 33.7/edge + 336/atom**; layer 2
  = 46/edge, 572/atom vs layer 1 27.5 / 345. At 2L36 ~1,280 of ~2,050 warp instr/atom (62%; 57% of time). k2bp edge
  cost mostly real FP32 (~20 of 34: per-edge radial filters NB x Cm, Cv terms and adjoints). Static: k2h 80 HMMA +
  533-783 FFMA; k2bp no MMA, 555-1,036 FFMA, 134-200 regs. FFMA2 in k2bp: 13,272 -> 12,824 static instructions.
- Bound probes (A100): reading the receiver's own rows instead of j's: layer 2 4.14 -> 3.70 (u3r) -> sender gathers
  10-13% of layer 2; trivial edge basis: k3 -0.13 / -0.36 ns; k3 atomics off: -2.5% / -0.7% (A100), -2.6 to -3.1%
  (B200). **Neither layer is bound by arithmetic or gathers alone: the time is per-atom dependent chains, staging
  (splits, shared stores, syncs) and occupancy.**
- Registers (sm_80 census): k1/k3 168/166 at production; lmax 3 k3 172 (5 blocks) -> MINB 6 = 168; k2h 137 regs
  27 KB smem (leto 3 blocks), k2bp 204 regs; sm_100: k3 151 -> 128 (7 blocks), k1 110 -> 96 (9 blocks).

### 3.5 Blackwell / tcgen05 experiments (FSR "Blackwell features", rounds f-p)

- Before: kernels use only Ampere-era `mma.sync` m16n8k16, `ldmatrix`, `cp.async`, plus float2 atomics and FFMA2.
- tcgen05 primitives verified (TMEM alloc, smem descriptors, `tcgen05.mma.kind::f16`, commit -> mbarrier; no-swizzle
  K-major: LBO = K-direction core-matrix stride, SBO = 8-row-group stride; D and cross terms match FP64 to 1e-6 at N 32
  and species-concatenated N 96). **Rate vs mma.sync on the dense-phase GEMM: 1.00-1.03 at NLM 9 (N 32/96), 0.97 at
  NLM 16; HMMA is 2-4% of k1/k3 instructions -> tcgen05 port dropped** (round i).
- Edge MMA (M = NLM <= 16 per receiver) cannot use M = 64/128 tcgen05 without 4-8x padding. Species concatenation and
  spatial mixed-species clusters of 128 atoms (49-66% of sender edges cluster-local vs 29% today): upper bound ~2-3%
  (all force atomics off = -2.6 to -3.1%) -> not pursued. TMA: ~9 issue slots/lane saved, too little alone; gather4 no
  gain over per-lane LDG.
- FFMA2 (`__ffma2_rn`): SB contraction in packed FP32: L2_47 -2.1%, L3_46 -5.5%, demo +3.7% (A/B attributed); layer 2
  FFMA2 worth 2.3-2.7% of the step (kept, default sm_100). FFMA2 = same rate as HFMA2, so SIMT FP16 gains nothing on B200.
- float2 atomicAdd for force rows (A), two-stage record fetch (B): small, per-lmax.
- Producer/consumer barrier in k1 (`LOUPT_K1_ARRIVE`): +3% k1, rejected. Pass-loop unroll 2: k3 +9-18%, rejected.
- k3 MINB 9/10/12: lmax 2 -1.1%, lmax 3 +4.7-13% -> per-lmax MINB adopted (-0.6 to -1.2%).

### 3.6 The sub-1 ns B200 demo (FSR "B200 below 1 ns")

| one-layer SrTiO3 shape | B200 ns | k1 / k3 | engine vs trainer | valid F (1,500 ep) |
|---|---|---|---|---|
| lmax 1, no K3, no layer 0, rc 3.3 | **0.75** (MMA bwd 1.00; later 0.754-0.767) | 0.39 / 0.30 | 2.36 meV/A | 132.0 |
| same, rc 3.6 | 0.81 | 0.42 / 0.33 | 2.41 | 126.1 |
| lmax 1, layer 0 c 1, rc 3.3 | 1.09 | 0.41 / 0.41 | 2.55 | 51.5 |
| lmax 2, K3 8, rc 3.3 | 1.50 | 0.60 / 0.64 | 6.56 | 34.9 |
| lmax 2, rc 5.0 (in bar) | 2.98 | 1.15 / 1.37 | 13.6 | 12.0 |
| lmax 3, rc 5.0 (in bar) | 3.78 | 1.34 / 1.97 | 4.60 | 10.4 (3,000: 10.1) |

A100 equivalents: lmax 1 rc 3.3 one layer 2.26 (layer 0) / 1.59 (none). Sub-ns needs no layer 0 and lmax 1 -> 132
meV/A: a speed demonstration only. Nothing inside the SrTiO3 bar is below 2.4 ns on the B200 (L2_47 at 14.23).

---------------------------------------------------------------------------------------------------------------------

## 4. Every idea tried, by theme

### 4.1 Layer-2 forms (accuracy screens; SrTiO3 C32, water C32, lmax 2 unless noted)

| idea | numbers | verdict |
| --- | --- | --- |
| Phase 1 grid (94 runs, FSR 9c): water rc 3.6/4.0/4.5 x none/S/E/Q x C32/64 x nu3 0/8 | water rc 4.0: none 43.99, S 36.69, E **33.25**, Q 36.65; rc 4.5: none 39.51, S 32.60, E 29.50 (n8 28.72), Q 32.38; SrTiO3 rc 4.6 lmax 2: none 53.38, S 12.66, E 9.53 (n8 8.26), Q 9.95; lmax 3 E n8 7.45; rc 4.0 none 85.66 | two layers needed; C 64 adds <= 0.5 (none); nu3 8 -0.8 to -2.0; **no polarisation field needed** (B2-E 9.53 < B2-Q 9.95) |
| B2-S (scalar messages) | see grid; fused engine v4 water rc 4.0 10.78 ns, SrTiO3 rc 4.6 17.57 (A100) | superseded by B2-V (~2.8 worse than B2-V on SrTiO3) |
| B2-E (equivariant scalar senders) | accurate (9.53) but engine 45-98 ns (v2: water rc 4.0 45.45, SrTiO3 rc 4.6 54.44) | rejected on cost |
| B2-Q (LR-SK, field) | 9.95 SrTiO3, 32.38 water rc 4.5 | rejected (field gives nothing locally; teacher MH-1 is short-range) |
| P1 P-block (8 O(3) bilinear couplings on Ah[0..2]) | B2-S+P1 R32 SrTiO3 9.91, water 4.5 30.63; B2-V+P1 R32 7.32 / 22.04; fused cost: P1 alone +13.6 ns in k1+k3 (B2-V+P1 R16 water 4.5 40.30 ns) | rejected on cost |
| **B2-V** (vector senders, 4 filters, 5 invariants) | SrTiO3 rc 4.6 Cv8 9.03, water rc 4.0 29.15, 4.5 24.80; lmax 1 + B2-V water 4.0 Cv8 32.79; fused v2 A100 water 4.0 L2 Cv4 14.84, SrTiO3 nb4 Cv4 16.90 | **adopted** |
| B2-V nb 4 (SrTiO3) / nb 8 (water) | SrTiO3 Cv8 nb4 9.51 at 19.93 ns (-24%); water nb4 28.65 (needs nb 8 in layer 1) | nb 4 SrTiO3 adopted |
| B2-V v3 (FP16 messages, zero-atomic k2b) | Cv8 -1-2%, water Cv4 +3-6% | mixed; dSend/dRecvB FP16 kept |
| B2-VT (vector + tensor senders) | 9.87 vs B2-V Cv4 nb4 ~10.6 (150 ep); old engine never < 28 ns; backward needs ~900 B/edge | rejected |
| B2-EF (only `g`) / B2-V-Trim (`t,l`) masks | run 6 `g` 16.41, Cv8 16.86, run 8 `tl` 16.35 vs 14.60 all four; after K3: dtl 7.70, tlg 7.64, tl 8.13, g 8.42 vs 7.48 | rejected (all four filters needed) |
| PolField-Analytic, VLF-MLIP (latent charge/dipole field solve), PM-NO (grid/FFT), Delta-Coulomb (DSF/Wolf charges) | bounded by run 6 (~16.4); B2-Q never beat field-free | rejected / not built |
| HubNet (only cations carry energy/layer 2) | h1 74.68 (E 733 meV/atom) vs control 12.60; with layer 0 18.25 vs 9.16; modes 1/2 lose 1.4-6 | rejected |
| Bipartite-MO (layer 2 on metal-O pairs) | not run; rc2 3.5 evidence (14.65) against | not run |
| One-pass bilinear layer 2 (B2-P / B2-Q on koa's layer 1, round kv) | kp0 11.01, kp2 10.70 vs koa 7.53 (est. 0.37-0.43x layer-2 instructions) | rejected (pair sums cannot multiply two neighbours' messages) |
| Short second hop `--rc2 < rc` | SrTiO3 rc2 4.6/4.0/3.5: 11.75/12.91/14.65; water rc2 3.6 33.54; flat-top rc2 3.7/ron2 3.0 12.39 (+1.3 vs 3.5) | adopted (rc2 3.2-3.7 SrTiO3, 3.2-4.4 water) |
| Layer-2 widths (C1 base): Cm 8 | 9.28 vs 9.02 (uncompr.), 8.87 vs 8.72 (c0 2); after K3: Cm 8 7.92, Cm8 Cv2 8.08, H2 16 7.68 vs 7.48 | small costs; engine kept Cm 16 Cv 4 H2 32 |
| Cv 8 | SrTiO3 lmax3 +Cv8 6.42 vs 6.71; water wy7 26.82 vs 27.57 but engine +33% (leto) / +66% (metal A100) / +2.7 ns (u3r A100) | rejected on the engine (only generic kernels) |
| nbv (layer-2 radial count) | water nb 8 / nbv 4 26.10 vs nb 8 both 25.54, engine 24.87 vs 28.29 ns leto; nbv 2 SrTiO3 7.54 (-1.6% time), water 26.54 (-4.4% time), kt8 kob nbv 2 9.09 vs 8.91 | nbv 4 adopted for water |
| Wide layer 2 (round ko, koc) | Cm32 Cv8 H2 64 on rc 3.6: 7.98 vs 8.91 | ~1 meV/A available, not ported |
| No layer 2 with K3 (round z) | rc 4.3 18.13, rc 4.6 15.75 vs 7.48 | layer 2 carries ~8 meV/A on SrTiO3 at rc 4.3 |

### 4.2 Layer 1: capacity, resolution, body order

| idea | numbers | verdict |
| --- | --- | --- |
| C 32 vs 64 (Phase 1) | <= 0.5 on water, neutral/worse SrTiO3 | C 32 then C 16 |
| C 16 vs 32 (B2-V Cv8) | water 4.0 29.46 (+0.31), SrTiO3 9.19 (+0.16); Stage 1 run 5 C32 13.47 vs C16 14.60; engine k1 at C 16 = 0.67x C 32 (nb 4) | C 16 adopted |
| C 8 / C 4 diets (rounds io/in/iq) | water C8 25.77, C4 27.89 (base 25.0-25.2); SrTiO3 C8 8.48, C4 9.70, all diets (H16, H2 16, Cm8 Cv2) + K3 4 9.50 (1,500: 8.78-10.00) | inside bars, but C/H touch only ~1.2 ns of 5.0 (max ~0.6 ns gain): **width is not the cost** |
| Width oracles (round h, hq) | SrTiO3 H64 7.22, H2 64 7.27, K2 16 7.37, K3 16 7.41, C32 7.56; water H64 27.21, H2 64 27.11 (r16 31.02); metal all within ±2 | **no width pays** |
| lmax 3 (round n) | SrTiO3 6.71 (-10%), 1,500 ep 6.39; water -2.8% (25.36 vs 26.10) at +20% time; salt -6 to -8%; metal lmax 2 -> 3 -18% | adopted for SrTiO3 accurate end, metal, salt; not water |
| lmax 4 | metal -5.1 to -5.8% (55.6 vs 58.6); SrTiO3 6.91 (worse), salt 8.30, water 25.20 | metal-only; engine needs 2nd m tile (~38 KB/tile, est. +20-25% A100); held |
| nb 8 / nb 12 (radial resolution) | water nb 8 24.38 (-12%), nb 12 23.86; SrTiO3 nb 8 7.20; salt nb 8 needed (15.7 -> 9.75) | water and salt resolution-limited |
| `--rad-rank R` (learned low-rank radial) | u3r R2 9.80 vs 7.86; nb 8 R4 7.83 = base; only pays where SN > 16 | trainer option, no engine work |
| K3 (nu3) | C1 softnorm 0 + K3 8 7.51 vs 8.86/9.20 ("largest lever since layer 2"); paths 3 7.48 (1,500 7.14); water -3 to -5%; K3 4/8/16: 8.02/7.48/7.50; one layer: K3 adds ~12% (11.82 -> 10.39) | adopted (paths 3, K3 8) |
| Gaunt triples `--k3g` (new columns) | metal (1 2 3)+(2 3 3) K8 56.1 (-4.2%), K16 55.4; lmax 4 five triples 51.9, + Cv8 nbv8 49.5, all seven 48.84 (best metal); SrTiO3 6.32, K16 5.97, Cv8/nb8 + K8 5.50; water 24.37, K16 24.17, Cv8+K8 23.56; salt 7.89, K16 7.69 | trainer-only gains on all four systems; not ported (est. +5 n tiles at lmax 3) |
| Aliased triples A2 / A4 (zero new tiles) | SrTiO3 A2 6.14 (1,500 5.99), Cv8/nb8+A2 5.60; water 24.68 / 24.57; metal 57.1 / 56.9; salt 7.96; engine A2 path (OPT 963) leto 22.4 ns, +3 ns on SrTiO3 (k3 +2.2), A100: one layer + A2 doubles k3 (6.0-6.9 ns) | ported to engine; costly; only ~0.3-0.8 meV/A |
| P-block / higher body order beyond K3 (k3-paths 4) | 7.49/7.94, 1,500 7.16: no gain | rejected |
| Softnorm off | 8.86/9.20 vs 9.08/9.30 | adopted (enables Wp fold) |
| Flat-top first hop (rc 4.2, ron 3.3) | loses 2.1-2.3 vs rc 4.6 standard envelope | rejected |
| `--rc-ang` (l >= 1 only inside shorter radius) | salt 5.5: 10.45 vs 9.75; water 4.0 26.43 vs 25.52 | rejected |
| Per-species-pair cut-offs (round kn kp1-kp4) | kp2 (O-* 5.1, cations 4.3) 12.04 at 49.3 edges = plain rc 5.0 (12.01, 48.0 edges) | rejected (nothing over plain rc) |

### 4.3 Layer 0 (sender environment)

| idea | numbers | verdict |
| --- | --- | --- |
| MicroHop-L (linear layer-0 features) one layer | 56.48 -> 17.37 (nb0 3 r0 4.3); n2 nb0 4 r0 4.6 17.45; C32 15.99 | one layer stalls at 16-18 |
| layer 0 on two-hop run 2 | 12.39 -> 9.04 | adopted |
| compression c0 (`--l0-c`) | rc 4.6: Fq 9 9.02, c0 1 8.72, c0 2 8.44; rc 4.3: 9.68 / 9.00 / 8.88 | c0 1 in engine (c0 2 doubled k1+k3: 17.73 vs 11.50 ns A100) |
| c0 2 water (S 2 C0 2 fills 16 columns) | 28.52 vs 29.58, + rc2 4.4 27.57; k3 +0.64 ns (dDs atomics) | adopted for wz3 |
| `--l0-cs` (species in layer-0 mixing) | SrTiO3 cs4 8.88 vs 9.08 (two layers), one layer +1.5; engine +4.6% / +11% with fold | element-count-independent option; salt/metal layout |
| l0c 1 -> 3 -> 8 (one layer, round ko/kq) | 14.23 -> 11.74 -> 11.68 | "learned sender columns are the cheap win"; engine C0 up to 8 is DRA's #2 item (not built) |
| layer 0 off | SrTiO3 one layer 10.39 -> 38.38; two layers without layer 0 rc 4.3 13.45, 15.93 at u3r caps; metal +25%; salt 56.5 vs 50.1 | essential |
| index list in k0/k0b (bit 24) | leto 164K -6.5 to -8.1%; in k1/k3 (bit 25) +2.1 ns; in k2 (bit 26) +0-0.3 | bit 24 adopted (large N); 25/26 rejected; bit 24 off at A100 one layer (k0b 0.36 -> 0.28) |

### 4.4 Cut-offs (system by system)

- **SrTiO3** (edges/atom: rc2 3.5 14.8, 3.7 15.7, rc 4.0 19.8, 4.2 22.1, 4.3 24.2, 4.6 32.5): two layers rc/rc2
  4.0/3.2 8.49, 3.8/3.2 8.96, 3.6/3.2 9.76, 3.5/3.2 10.55, 3.4/3.2 11.33-11.77, 3.3/3.2 13.34-14.05, 3.4/3.0 13.10-13.14,
  3.2/3.0 19.41, 3.4/2.8 15.73; layer 2's rc2 matters more than layer 1's; dropping the Sr-Ti 3.38 A shell from layer 2
  (rc2 3.2) +6% on the best layout. One layer: lmax 2 rc 4.2 19.7-20.2, 4.6 15.30 (3,000 15.06; 6,000 14.95), 4.7
  14.23-14.33, 4.8 13.46-14.71, 5.0 12.0, 5.5 12.11; lmax 3 4.4 15.08, 4.6 13.48-14.12, 4.8 11.87, 5.0 10.14-11.98; rc
  3.3-3.8 one layer 25.8-34.9 (C 64 does not help at rc 3.8: 20.69).
- **Water**: needs rc >= 4.0 and rc2 >= 3.6 (H-bond second shell at 3.2-3.6 A). 1,500 ep: 4.5/4.4 25.58; 4.0/3.9 30.00;
  4.0/3.6 32.14; 4.0/3.4 33.40 (lmax 3); 4.2/3.2 32.76; 4.2/3.4 31.79; 4.4/3.2 31.45; 4.3/3.2 32.22; 4.0/3.2 34.83
  (fails); 4.2/3.0 34.00 (fails); 3.6/3.2 40.56; 3.3/3.2 47.7. Water's c0 2 + rc2 4.4 -2.0.
- **Salt** (range-bound): rc 5.0/4.4 50.1, 5.5/4.8 27.1, 6.0/5.0 16.2; rc 7/6 14.6; layer 1 saturates at rc 6-6.5 once
  rc2 is 6; rc2 5.0 at rc 6 11.15-11.81 (layer 2 needs 6 A); one layer rc 6-8 29.0-31.7.
- **Metal**: range does not help (rc 5.0/4.6 74.9, 5.5 77.6, 6.0 80.7); rc 4.6 62.4, 4.4 63.3 (lmax 3); two-shell layer
  2 rc2 3.6 +1.3%.
- Shell-1L (one layer, long l <= 1 tail to 7 A) proposed as a $0.2 kill test; not reported as run (ambiguous).
- BondGraph-2H (rc = rc2 = 3.2-3.6): low prior, not run as such; later short-cutoff two-layer runs (kob, ko7) cover it.

### 4.5 Data, recipe, optimizers

| idea | numbers | verdict |
| --- | --- | --- |
| Data size, SrTiO3 (round d) | 366 / 183 / 92 frames: 7.14 / 7.54 / 8.03 (~-5.5% per doubling); train error 8.81 > valid 7.14 | capacity-bound |
| Data size, water | 540 / 270 / 135 frames: 26.85 / 27.46 / 27.75 | capacity-bound |
| Data, salt | 152 -> 552 frames: rc 6.5/6 9.90 -> 8.87 (-10%) | largest salt lever |
| Data, metal | 180 / 360 / 720: 67.8 / 61.4 / 58.6 (fit levels at ~56, alpha 1.2); error flat 4.1-5.4% of rms F per temperature | saturating; expressivity floor |
| SrTiO3 2x / hot data (round kk/kl) | 2x: ~-0.4 meV/A, no MD margin; hot frames +0.3, no margin | rejected for stability |
| **Melt data `train_melt` (round kn)** | 0/18 blocks blow to 5,000 K, but valid F 14.2 -> 18.9 | stability fix, accuracy cost (ko8_melt 7.29) |
| Training length | saturates ~1,500 ep (SrTiO3, water: 3,000 ep +-1%); long runs make water more rounding-sensitive | 1,500 standard |
| EMA decay | 0.99-0.999: noise | default |
| lr, weight decay | lr 0.006/0.015, wd 1e-4/4e-4, wd 0/5e-5, lr 0.005/0.02: noise (+-1.5%) | default |
| Muon | metal 59.97-60.44 vs 58.6 | rejected |
| **SOAP-Muon** | metal 57.37 (-2.1%), + L-BFGS polish 57.17 (-2.4%); SrTiO3 A2 6.90 vs 6.14, water 24.27 vs 23.95 | metal-only option |
| PSGD-Kron | 59.07-59.42, NaN at 0.02 | rejected |
| L-BFGS polish | metal -0.4%; SrTiO3/water none | rejected except with SOAP-Muon on metal |
| Geometric loss weights (DeepTensorMoment, round es) | SrTiO3 8.28 / 8.73 vs 7.83; water 32.91/33.50 vs 32.84 | rejected |
| Radial regularity prior (round km) | 15.58-18.83 vs 14.23, no MD stability gain | rejected |
| `--g16` (G rounded in training) | wz3 27.57 -> 29.16 eval; training with it worse | rejected |
| `--q16` FP16-weight training | kob 9.32 -> 9.07 (q16 0), koa 7.76 -> 7.61 | adopted for two layers |
| Pair tail (round kt / kw) | kob 8.91 -> 8.23 (5.5 A; seed 2 8.88 -> 8.30); kq3 8.78 -> 8.13; koa 7.53 -> 7.41; rc 3.4 10.85 -> 9.41; one layer: none (11.74 -> 11.84); 6.5 A = 5.5 A | adopted for short-cutoff two-layer students (+0.25 ns B200) |
| Per-atom teacher energies, Hessian distillation, FSD screen, close-contact frames | listed (14th lit pass, 3 Dec) | not built yet |

### 4.6 Kernel-level ideas

| idea | numbers | verdict |
| --- | --- | --- |
| SIMT fused one-layer (`kf_l1`) | 41-126 ns; "even at full issue ~17 ns" | rejected; tensor cores needed |
| TC kt_l1 v1 -> v10 | water rc 4.0 lmax 2 9.65 -> 4.83 (forces in kernel): forces in kernel (-19 to -46% vs gather), swizzled smem, grad P via homogeneous polys (146 regs), launch bounds, float4 records, fast rsqrt, analytic sh_contract, two-half MLP, bit-mask split | adopted lineage |
| Precision PE 1 / PD 1 | PE 1 fails (mean signed -3e-3); PD 1 8-25% faster on random weights, 4-7 meV/A on trained | rejected |
| Two-warp blocks / occupancy | registers bound 2 warps/scheduler at 192 regs; sm_80 k3 MINB 6 -> 7 (-10%), k2h/k2bp bound 4 (u3r 9.89 -> 9.44) | adopted on A100; leto unaffected |
| B2-V layer 2 on tensor cores (k2t, k2bt; FACTO linear filter) | A100 u3r k2t +3%, k2bt +58%; B200 2L36 k2t 3.696 vs 3.296, k2bt 4.434 | **rejected: layer 2 is latency/gather-bound, not arithmetic** |
| Half list in k2bp (bit 23, each pair once, atomics to j) | leto k2b 3.90 -> 4.07/4.97; A100 2.20 -> 2.41; B200 2L36 4.040 | rejected |
| **Packed 16-byte sender rows** (`LOUPT_V16_PACK`) | A100 u3r 9.46 -> 9.17, water 9.76 -> 9.50; lmax 2 only | adopted |
| Stall fixes (whole words, early species load) | u3r 9.19 -> 9.12 | adopted |
| Morton / space-filling order | u3r 9.90 vs 9.92 | rejected |
| Cluster compressed neighbour list (Thaler & Keller) | would only help k0/k0b | not built |
| Two atoms a warp in layer 2 (k2h/k2bh) | -0.92 ns A100 | adopted |
| Chunked edges `LOUPT_V16_CH` | k3 -11% at rc 3.6 A100, +5% at rc 4.3 | opt-in |
| **SB lane-per-edge k3 backward** | A100 one layer rc 3.6 3.81 -> 3.43, u3r HI 8.79 -> 8.42; B200 u3r 4.21 -> 3.88 | adopted (NB 4; water NB 8 not yet) |
| Fused one-layer kernel `kt_v16_k13` (k1 + k3 one kernel, G in smem) | 2.69 vs 2.55 ns separate (DRAM 23% busy; fused at 128 regs, spills) | rejected |
| G as one binary16 rounded (bit 15) | leto -7%; A100 9.86 -> 9.75 | adopted (trained-weight error noted) |
| silu' recomputed / early prologue / cp.async / persistent k1 / 4-edge k2bp batches | GPU-dependent ±1-3%; persistent k1 +0.7-2.8%, 4-edge batches +3-15% | mostly rejected |
| Register caps (minimum blocks 9-12; DRA "64 regs, 32 warps") | +-1% or up to +13% | rejected beyond per-lmax MINB |
| Producer/consumer barrier, unroll 2, tcgen05, clusters, TMA | see 3.5 | rejected |
| Plain binary16 (a16) with SB on B200 | L2_47 2.081 (-14%), 2L36 3.270 | rejected on trained-weight precision |
| FFMA2 | layer 2 -2.3-2.7%, SB k3 -2 to -5.5% | adopted on sm_100 |
| Cell-tiled dense pair blocks (no list) | real pairs 3-13% of candidates; geometry is elementwise (13 FP instr/edge), would multiply by 8-25x; polynomial-monomial GEMM 2,640 columns, binary16 cancellation | rejected on counts |
| Solid harmonics r^l Y + radials in u = r^2 | 217-236 SASS vs 167 today; unit-Y + 4 splines in u 144 (-7% edge work) | rejected as proposed; 4-spline radial a possible small item |
| Pair-tail table vs Chebyshev | 0.256 vs 0.378-0.43 ns | table adopted |
| k0 folded into k1, k0b into k3; Y/phi kept from k1 for k3; s0 in position row; dXmb tile-major | estimates 0.06-0.5 ns | open |
| Reusing per-edge basis across MD steps; caching basis + Jacobian | history-dependent / 5.4 ns HBM floor | rejected (DRA) |
| Layer 2 radial filters factored out of the edge sum (W2 on the atom) | proposed after census | open |

### 4.7 Outside proposals

- **Antigravity sets 1-4 (1 Dec)**: B2-S-Gate (dropped), B2-EF / B2-V-Trim (masks lost ~1.8-2.0), flat-top switch
  (adopted for the second hop only), MicroHop-E2 (fused one-layer with scalar 3.1 A layer 0: no accuracy evidence; later
  one-layer runs show layer-0 one layer stalls ~16-18 at rc 4.6), PolField-Analytic, BondGraph-2H, Bipartite-MO, VLF-MLIP,
  SK-Net (= layer 1 with C = 4 copies; hop 2 tensor transport = B2-VT, +0.7), PM-NO, HubNet, Shell-1L, Delta-Coulomb:
  all rejected or bounded by existing runs; "Antigravity's totals stack unmeasured factors".
- **FACTO (arXiv 2611.03276)**: already the V16 layout (atom-side mixing, receiver-owned sums, split precision); its
  cross-channel alignment gate would add Cv^2 per edge; its linear filter on TCs measured as k2t (rejected).
- **Deep-research report (DRA, 3 Dec)**: designs **A** (compact moments + neural head, 1.0-1.6 ns budget), **B** (wide
  atom state + narrow second-hop messages, 1.5-2.4 ns), **C** (compact moments + polynomial head, 0.75-1.2 ns). Held up:
  issue-bound cost model (executed warp instructions per atom as metric; 1,343 instr/atom, 1.19 ns floor, 59% issue
  efficiency); "per-atom work must shrink too" (per-atom fixed part ~26% at rc 4.7); "C 16 -> 64 adds no neighbour
  information"; B = our layer-2 V design (measured 3.30 ns a16, layer 2 1.89). Wrong / done: "rank reduction of
  species-only sender channels 576 -> 108" does not apply (G already species-factored, 144 floats at lmax 2; one column
  is a learned layer-0 feature); "unpartitioned 0.43 ns" = layer 0 (k0 0.18 + k0b 0.24, 20% of 2.08 ns); squared-distance
  radials / solid harmonics save < 1%; register caps measured (no); analytic backward already ~9 FP warp instr/edge
  (near minimum); A/B/C speeds are instruction budgets (655-950, 950-1,450, 420-640 instr/atom), not designs. C
  (polynomial head) low priority: attacks a 26% share with extrapolation risk in melts. FP8/FP4 out of scope.
  Ranked follow-ups: (1) layer-2 kernels with layer 1's chunked edges / lane-per-edge backward (2L36 -> ~2.3 ns E);
  (2) more learned sender columns in the engine (C0 up to 8: G 16 -> 44 (pad 48) columns; two GEMM-shaped products per
  receiver); (3) layer 0 fusion (0.42 of 2.08 ns); (4) edge overhead (~14 non-FP warp instr/edge: edge-to-atom map,
  records in consumption order, FFMA2 in k1, single-segment receiver sum); (5) whole-step B200 timing; (6) per-kernel
  precision budget.
- **Ozaki**: only mentioned as "tf32 reduces Ozaki split count" in the B200 translation notes (FSR Blackwell notes);
  no Ozaki experiment is recorded in these files (ambiguous).
- **MTS**: impulse MTS rejected (FT route 2); direct-force head MTS (Bigi et al. 2412.11569, est. 4.5-5.5 ns effective at
  k = 8) planned last, not built.
- Literature (FSR passes 1-15): no published MLIP below ~2 ns/atom-step; NEP/Wisevolve 7-9 ns on RTX 5090 (scalar);
  ILMlip S on B200 ~45-86 ns; FACTO ~2.3-17 us; PEACE 0.107 us H100; DPA4C ~61 ns H20; DeepTensorMoment ~9.5 ns 5090
  (one-layer moments, 155 meV/A).

### 4.8 Tiled large-cell design (FSR 12, estimates only)

Bus-bound, not capacity-bound: host modes would move ~1-1.5 KB/atom-step (40-60 ns at 25 GB/s) vs 5-10 ns of model.
Design: device-rebuilt lists, 16-bit neighbour offsets (2 B/edge), halo-only layer state, FP16 bands, stream only x/v
(~60-120 B/atom-step). Not built.

---------------------------------------------------------------------------------------------------------------------

## 5. Findings that constrain new designs

1. **Edge cost scales with edges x (lmax+1)^2 x nb, not channels** (FT). Channel width (C, H, K2, Cm, H2) touches only
   ~1.2 of ~5 ns of layer 1 on the A100 (phase profile); widths buy no accuracy either (round h, hq). Capacity in
   channels pays only for learned sender columns (l0c) and wide layer 2 (~1 meV/A).
2. **One layer is not enough for oxides at short range**: SrTiO3 one layer needs rc >= 4.6-4.7 (15.3 / 14.2) and layer 0;
   one layer at rc 3.8 loses 6-11 meV/A at any width; water needs two layers (one layer +55-100%). **Layer 0 (sender
   environment) is essential** for one-layer SrTiO3 (10.4 -> 38.4) and the metal (+25%).
3. **Two layers at short cut-offs beat one layer at long ones on accuracy** (kob rc 3.6 8.91 at 15 edges vs km0 rc 4.7
   14.23 at 36 edges), but on the B200 two layers cost more (2L36 3.27-3.5 vs 1L 2.08-2.44) because **layer 2 costs
   46 warp instr/edge + 572/atom vs layer 1's 27.5 + 345**; layer 2 is latency/gather/per-atom-chain bound, not
   arithmetic (tensor-core layer 2 lost).
4. **Neither layer is arithmetic-bound**: per-edge SIMT geometry ~13 FP warp instr/edge + ~14 non-FP; HMMA 0.5/edge;
   tcgen05 gives no rate gain at these sizes; occupancy and dependent chains dominate. Issue efficiency ~56-60%.
5. **Resolution, not width, is the accuracy limit**: water wants radial resolution (nb 8: -12%), SrTiO3 angular (lmax 3:
   -10%), metal angular + body order (lmax 2 -> 3 -18%, 3 -> 4 -5%, Gaunt triples -4 to -6.5%, l 4 = first cubic
   invariant), salt range in layer 2 (rc2 6) and radial resolution.
6. **Capacity-bound, not data-bound** for SrTiO3 and water (training error > valid error; halving data costs 2-5%);
   salt and metal gain 5-10% per doubling. Training saturates ~1,500 epochs.
7. **No long-range field needed** for these (short-range-teacher) labels: B2-Q never beat field-free layer 2; per-pair
   cut-offs give nothing over plain rc; a learned pair tail to 5.5 A helps only short-cutoff two-layer students (-0.6).
8. **Water is the binding system** (bar margin 1.4x): needs rc >= 4.0 and rc2 >= 3.6 (H-bond second shell); rc2 4.4
   gains ~2 meV/A; best cheap water 32.76 at 8.73 ns A100.
9. **MD stability**: every SrTiO3 Loup-T student without melt data blows up in a 900 -> 5,000 K ramp (onsets 1,925-4,744 K,
   seed scatter ~600-1,300 K > any data/prior effect); melt data stops all blow-ups (18/18 survive) at +4.7 meV/A.
   Radial prior and hot frames do not help. (FastLR-SK students were stable at 300/900 K blocks.)
10. **Precision**: plain binary16 operands cost 2.6-2.9 meV/A in quadrature on trained weights; split FP16 ~3 meV/A
   (mostly weight rounding); PD 3 + G hi/lo exact (0.01-0.10) at +3-4% B200 time. SIMT FP16 gains nothing on B200
   (FFMA2 = HFMA2 rate). Random-weight benches understate errors 2-8x.
11. **B200 = ~2x A100** for this code; sub-1 ns at B200 currently requires one layer, lmax 1, no layer 0, rc 3.3
   (132 meV/A).
12. Whole-step costs (lists, integrator) are outside every quoted figure; on fast50 they were 6-29% of the step.

---------------------------------------------------------------------------------------------------------------------

## 6. Open items and the current Pareto front

### 6.1 Open items (as of 3 Dec)

- Layer-2 kernels rebuilt with layer 1's chunked edges / lane-per-edge backward / segmented sums (target 2L36 ~2.3 ns
  B200, E); factor W2 out of the layer-2 edge sum; FFMA2 in k1.
- Learned sender columns C0 up to 8 in the engine (G 16 -> 44/48 columns).
- k0/k0b fusion into k1/k3; edge overhead (edge-to-atom map, records in consumption order, single-segment receiver sum).
- Aliased/new Gaunt triples via a generated feature stage (estimates only); lmax 4 second m tile (metal).
- Whole-step B200 timing incl. list rebuilds and integration.
- Per-kernel precision error budget; `--q16` on all finalists; SB for water (NB 8).
- MD gate on measured front points; melt-data versions of the ko winners (ko4/ko5/ko8_melt) to win back accuracy;
  FSD screen; close-contact frames; Hessian distillation.
- Successive-halving workflow, larger validation sets (>= 120 frames), held-out fifth system (FSR 11).
- Tiled large-cell design (FSR 12).
- MTS direct-force head: last.

### 6.2 Pareto front (measured engine time unless marked; valid F meV/A)

**SrTiO3 (bar 15):**

| model | layers / lmax / rc (rc2) | A100 ns | B200 ns | valid F |
| --- | --- | ---: | ---: | ---: |
| demo | 1 / 1 / 3.3, no layer 0 | 1.59 | **0.75** | 132.0 (out) |
| demo + layer 0 | 1 / 1 / 3.3 | 2.26 | 1.09 | 51.5 (out) |
| | 1 / 2 / 3.3, K3 8 | 3.10 (SB, bit 24 off) | 1.50 | 34.9 (out) |
| L2_47 (km0) | 1 / 2 / 4.7 | ~5.0 (E; rc 4.6 = 5.01) | 2.41-2.44 (a16 2.08, rejected) | 14.23 (melt-trained kn0 18.9) |
| | 1 / 2 / 4.6 | **5.01** | - | 15.30 (3,000: 15.06) |
| | 1 / 3 / 4.4 | 6.08 | - | 15.08 |
| | 1 / 2 / 5.0 | 6.52 | 2.98 | 12.0 |
| L3_46 | 1 / 3 / 4.6 | 6.59 | 2.69 | 13.48 |
| | 1 / 3 / 4.8 | 7.64 | - | 11.87 |
| | 1 / 3 / 5.0 | 8.50 | 3.78 | 10.14 |
| kq2 | 1 / 2 / 4.7, l0c 3 | not timed | not timed | 11.74 |
| kob = 2L36 | 2 / 2 / 3.6 (3.6) | - | 3.30-3.55 (split) | 8.91 (q16 9.07) |
| kt6 = kob + tail 5.5 | 2 / 2 / 3.6 | - | **3.71** | 8.23 (q16 8.36) |
| kq3 + tail (kw0) | 2 / 2 / 3.6, l0cs 4 | - | not timed (E ~3.7) | 8.13 |
| 2L43 / u3r | 2 / 2 / 4.3 (3.2) | **8.39** (HI SB) / 9.12 (no SB) | 3.63-3.69 (u3r SB 3.88) | 7.86 |
| koa = 2L40 | 2 / 2 / 4.0 (4.0) | - | 4.15-4.21 | 7.53 (q16 7.61) |
| C1 | 2 / 2 / 4.3 (3.7) | 9.75 | - | 9.00 |
| ks1 | 2 / 3 / 4.3 (3.7) | 10.64-11.14 | - | 6.39 |
| trainer-only best | 2 / 3, Cv8 nb8 + K16 triples | - | - | **5.07** (1,500 ep); A2 5.60-5.99 |

**Water (bar 34)** (A100, 2:24650739 / packed; 1,500 epochs):

| rc / rc2 | A100 ns | B200 ns | valid F |
| --- | ---: | ---: | ---: |
| 4.2 / 3.2 | **8.73** | 4.23 | 32.76 |
| 4.2 / 3.4 | 9.36 | | 31.79 |
| 4.0 / 3.6 | 9.50 | | 32.14 |
| 4.4 / 3.2 | 9.78 | | 31.45 |
| 4.2 / 3.6 | 10.00 | | 30.52 (this accuracy is lmax 3; the time is the lmax 2 shape: ambiguous pairing in the file) |
| 4.0 / 3.9 | 10.19 | | 30.00 |
| 4.5 / 4.4 (wl1) | 14.27 | | 25.58 |
| trainer-only best | | | 23.01 (Cv 8 K16, 1,500 ep) |

**Molten salt** (A100, 552 frames): sf8 rc 6/5.95 12.22 ns @ 9.25; sg5 lmax 3 12.46 (capped) @ 8.51; sf1 rc 6.5/6
12.82 @ 8.96; sf4 lmax 3 13.08 @ 8.32; trainer-only best 7.16 (nbv 8 Cv 8 K16 + A2, rc 6.0/5.95).

**Metal NbMoTaW** (A100; valid F at 360 / 720 frames): hn3 (lmax 3, rc2 3.6) **10.89** @ 62.2 / 59.3; hm1 (lmax 2)
12.47 @ 74.9 / 71.4; hn1 (lmax 3) 12.67 @ 61.4 / 58.6; ho1 (Cv 8 + nbv 8) 18.14 @ 58.5 / 55.3; trainer-only best
48.84 (lmax 4, Cv 8/nbv 8, all seven Gaunt paths K8).

Bottom line (FSR 11, 13, round k/m): no measured point inside the SrTiO3 bar is under 5.0 ns on the A100 (best 5.01 at
15.30, just outside) or under ~2.4 ns on the B200; water's cheapest in-bar point is 8.73 (A100) / ~4.2 (B200); salt
and metal sit at 10.9-13 ns on the A100. Sub-1 ns on the B200 exists only for the 132 meV/A demo. The accuracy axis has
large slack on SrTiO3 (5-8 meV/A available vs bar 15) but the cost axis is 2-5x from the targets.

## 7. After the digest (3 Dec evening; implementing session)

- **Round q** (Modal B200 + A100, cs4 one-layer + tail 5.5): today's base step times; ns/atom-step:

  | shape | B200 | A100 |
  | --- | ---: | ---: |
  | lmax 1 rc 3.3 | 1.62 | 3.78 |
  | lmax 1 rc 3.6 | 1.74 | 4.20 |
  | lmax 2 rc 3.3 | 1.99 (a16 1.73) | 4.40 (a16 4.06) |
  | lmax 2 rc 4.2 | 2.55 (a16 2.26) | 5.89 (a16 5.43) |

  (kernel + the bench's "zbl" column, which holds the ZBL switch edges and the pair tail.) The kx5 shape (lmax 1
  rc 3.6, 35.8 meV/A) is the first SrTiO3 student under 5 ns on the A100 inside a bar (the 40 bar of 3 Dec). The edge-paired FP16 k3 (E5) lost everywhere (k3 +8-48%): rejected.
- **Round ky S-A** (softnorm 1 = density bound, no melt data): accuracy unchanged at rc 3.6 (25.67 / 25.55 kappa 3 vs
  25.70); ramps pending. **S-B**: two layers at rc 3.3 / 3.2 + tail 11.32 at 12.7 edges, the diet layer 2 13.40.
- **A1** (`--l0-dir 1`, directional layer-0 sender columns tau_e = p_j . u_e, dipole form): trainer code and float64
  gradchecks passed; screens on Colab (round kw).
- **S-A ramps** (900 -> 5,000 K): every softnorm 1 student without melt data blew (24 / 24 blocks; onset +650 K at
  rc 3.6, none at rc 4.7 against kx9); melt-trained kx10 1 / 6. A2 rejected: melt data stays required.
- **Round r (E4)**: k0b fused into the tail sweep: B200 +1.1-2.4%, A100 -0.3-1.3% (kernel + zbl), against the
  census's -35% of the sweeps' instructions; default off.
- **Round ky S-B / S-C / S-H**: two layers rc 3.6 / 3.2 + tail, diet layer 2: **10.43** (15.3 edges); one layer with
  l >= 1 only inside 3.6 A and l = 0 to 5.5 A: **11.78** (r0 5.5: 11.25; angular 3.3: 12.85; lmax 1 angular 3.3:
  24.92); the tail at rc 3.6 is worth 0.56 (26.26 without).
- **Round s (A4 shell engine, 3 Dec)**: l = 0 shell to 5.5 with angular 3.6 (S-C's 11.78 meV/A shape) runs 3.66 ns on
  the B200 and 8.10 on the A100 (kernel + zbl), +1.3 / +2.9 ns over rc 3.6 + tail (2.33 / 5.25); the shell sweeps
  cost ~5x a tail edge. Table-driven shell next.
- **Round kz / kw2 (3 Dec)**: lmax 3 + k3g at rc 4.2 15.10 (-12%); width diets all inside +3, full diet at rc 4.2 19.89;
  radial rank 2 costs +1.5 / +3.0; A1 dipole columns -11 to -17% on SrTiO3 (kx9 + dipole 14.75), -4% on water.
- **Round t (shell sweeps)**: lmax 2 shell 5.5 / angular 3.6 3.65 -> 3.23 ns B200, 8.02 -> 7.27 A100, almost all from
  stored-vector lists; still +1.1 / +2.6 ns over the base (2.15 / 4.68). nb 8 lmax 2 base 3.51 / 6.81.
- **Rounds d / u / a (3 Dec, five Modal profiles in parallel)**: diets -1% to -6% step; k3 nb 8 spill fix -9% (B200
  base) to -16% (lmin 2), A100 tie, adopted; dipole engine +49-55% B200, +100-118% A100: not merged.

- **Polish diagnostic (3 Dec)**: exact readout solve + LM on all weights from trained checkpoints: valid F -0.2% (kx7,
  kx9) to -1.5% (kyb0), water kx14 -0.8%; train F moves alike. Students are at the optimum; limit is capacity.
- **Round sp / spn (3 Dec)**: species-only shell senders fail (sp0 24.16 vs full shell 11.78): the shell is a second
  hop. Layer 0 to 5.5 A without a shell gives 13.95 (spn1, nb 8) / 15.07 (nb 4) from kx7 25.70; engine cost unmeasured.
- **ncu headroom (3 Dec)**: one-layer V16 kernels are latency-bound at low occupancy; ranked levers give 3-10%
  (k3 9 blocks/SM at lmax 1 measured -3.4% B200); half lists in k1/k3, persistent fusion and FP16 gathers rejected.
- **Round s1n (3 Dec)**: lmax 1 one layer under the bar needs rc >= 3.3 + tail + dipole (34.69) or rc 3.6 (35.84);
  rc 3.0 67.0, rc 3.1 54.1, no tail +7; sub-1 ns via smaller cut-offs closed on accuracy.
- **kw8 / kw9 (3 Dec)**: kx7 + dipole + nb 8 shell 9.35 / 8.60 (r0 5.5): one layer reaches two-layer accuracy, at
  about twice the two-layer B200 cost.


## 8. Zero-atomic warp-striped engine (`LOUPT_WS` V1-V8) & `s2n..s9n` Pareto breakthrough (4 Dec 2026)

- **Engine architecture (`LOUPT_WS=1`, [loupt_ws.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh), [loupt_ws_tc.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws_tc.cuh))**:
  - Species-sorted atoms padded to 128-thread blocks (uniform species per block, zero warp divergence); zero `atomicAdd` instructions in the entire force pass (symmetric-gather backward on L1, A3/B2-V, B2-P, and L0/k0b).
  - Hybrid neighbor lists: coalesced `float4` warp-striped for short-range L1 / B2-V (`E4=0` default for HBM B200/A100; `E4=1` opt-in for GDDR), zero-padding 4 B/edge CSR + LPA=8 + `__shared__` rational-`d^2` FP16 Hermite splines for long-range L0 (`k0`/`k0b`), fused pair tail, and single-pass `B2-P` (learned charges & dipoles, `q1` / `q2d1`).
  - Self-contained `mma.sync.m16n8k16` Tensor-Core L=2 kernels (`k_ws_l1_fwd_tc_l2`, `k_ws_l1_dG_tc_l2`) supporting 1L, `B2-P` (`q1`/`q2d1`), and full-width `2L L=2 B2-V` (`TWO_L=true`), with `STAGE_DG` coalesced 16-byte `uint4` smem flushes (`2.12x` faster `l1dg` on A100), full `C0=1 + --l0-dir 1` support, and `--basis-r2 1` (E1 zero-`rsqrtf` solid harmonics + `s=(r/rc)^2` radial basis; wins on SrTiO3, hurts Water by ~1.5-3 meV/A due to compressing the 0.96 A O-H bond).
  - Verified on `sm_120`/`sm_100`/`sm_80`: `STACK:0` on all production V8 kernels, `0.64-1.36 meV/A` parity vs exact FP32 trainer on SrTiO3 (`0.15-0.49` FP32 `dg0`), and 12/12 `compute-sanitizer` (`memcheck` 0 errors, `racecheck` 0 hazards).

- **Modal `round ws8` (4 Dec 2026; 320,000-atom SrTiO3 & 331,776-atom Water, 2 opposite-order passes, `<= 0.28%` drift; `ws8_b200_20261204-030914`, `ws8_a100_20261204-030906`)**:

  | Model | System & Shape | valid F / test F (meV/A) | B200 (ns) | A100 (ns) | Parity dev (meV/A) |
  | --- | --- | ---: | ---: | ---: | ---: |
  | `s8n01_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2` E1 | **35.71 / 27.20** | **0.905** | **1.997** | 0.97 |
  | `s8n12_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2 + t45` E1 | 34.13 / 25.91 | 1.155 | 2.557 | 1.28 |
  | `s8n02_r2` | SrTiO3 `2L L=1 r0=4.5` E1 | **20.80 / 15.97** | **1.418** | **3.466** | 1.23 |
  | `s6n01` | SrTiO3 `2L L=1 r0=5.5` | 19.08 / 14.22 | 1.631 | 4.136 | 2.82 |
  | `s8n19_r2` | SrTiO3 `2L L=1 Sp=3 C0=1+dir` E1 | **18.17 / 13.57** | **1.788** | **4.416** | 1.07 |
  | `s8n04_r2` | SrTiO3 `2L L=1 C=16 H=32` E1 | **16.81 / 12.38** | **1.913** | **4.832** | 1.36 |
  | `s8n13_r2` | SrTiO3 `2L L=2 diet r0=4.5` E1 | **13.65 / 10.10** | **2.423** | **5.072** | 0.99 |
  | `s9n02_r2` | SrTiO3 `2L L=2 C=16 r0=4.5` TC E1 | **11.89 / 8.65** | **2.641** | **5.588** | 1.04 |
  | `s9n01_r2` | SrTiO3 `2L L=2 C=16 r0=5.5` TC E1 | 11.19 / 8.10 | 2.833 | 6.211 | 1.10 |
  | `s9n12_r2` | SrTiO3 `2L L=2 C=16 Sp=3 C0=1+dir 3.3/3.2` TC E1 | **10.29 / 7.40** | **2.875** | **6.595** | 0.99 |
  | `s9n11_r2` | SrTiO3 `1L L=2 C=16 Sp=3 C0=1+dir B2-P q2d1` TC E1 | **9.79 / 6.96** | **3.213** | **7.408** | 0.64 |
  | `s8n08_r2` | SrTiO3 `1L L=2 C=16 C0=4+dir q1` TC E1 | 8.70 / 6.21 | 4.556 | 11.784 | 0.95 |
  | `s8n24_r2` | SrTiO3 `1L L=2 C=16 C0=4+dir q2d1` TC E1 | 8.44 / 5.96 | 5.034 | 12.653 | 1.01 |
  | `s7n16_w` | Water `2L L=2 diet 3.6/3.4` | 36.79 / 36.97 | 3.520 | 7.485 | 2.33 |
  | `s8n17_w` | Water `2L L=2 diet 4.0/3.8` | 34.29 / 34.40 | 4.244 | 8.729 | 2.35 |
  | `s9n07_w` | Water `2L L=2 C=16 3.8/3.6` TC | **32.48 / 32.62** | **4.425** | **9.148** | 3.60 |
  | `s8n26_w` | Water `1L L=2 C=16 Sp=2 C0=1 B2-P q2d1` TC | **31.80 / 31.92** | **4.254** | **9.377** | 2.92 |
  | `s6n15_w` | Water `1L L=2 C=16 C0=4+dir B2-P q2d1` TC | 29.17 / 29.17 | 6.759 | 15.651 | 3.88 |

- **Key architectural takeaways**:
  1. `Sp=S, C0=1 + --l0-dir 1` replaces `Sp=0, C0=4 + --l0-dir 1` at near-zero extra runtime (`+0.02-0.04 ns` B200 over `C0=1` without `dir`!) while delivering `-0.9` to `-1.1 meV/A` accuracy gain (`s9n11` 9.79/6.96 beats `s8n07` 9.86/7.21 at `1.55x` faster A100; `s9n12` 10.29/7.40 hits `2.875 ns` B200 / `6.595 ns` A100).
  2. `2L L=2` full-width `C=16, H=32` on Tensor Cores (`TWO_L`) beats `1L + B2-P` on both B200 and A100 (`s9n12` `2.875 / 6.595` vs `s9n11` `3.213 / 7.408`), and on Water `s8n26_w` (`31.80 @ 4.25 B200 / 9.38 A100`) and `s9n07_w` (`32.48 @ 4.43 B200 / 9.15 A100`) cut Water `<34 meV/A` latency by `1.3-1.56x` vs `ws5b`.
  3. Verified V8 Pareto figure: [pareto_3dec_f.png](file:///d:/Margraf/LoupMD-fasttiers/plans/figs/pareto_3dec_f.png).

## 9. `LOUPT_WS` V9b (`k0b` occ + `sGi l1_bwd_l2` + `b2p PACK16/!SW/NI128`) & `s9n13..25` Frontier Breakthrough (4 Dec 2026)

- **Engine V9b ([loupt_ws.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh), [loupt_ws_tc.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws_tc.cuh), [loupt.cu](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt.cu))**:
  - **V9-1 (`k_ws_k0b_lpa8_f16`)**: Tightened `C0=1` launch bounds (`3 -> 5/6` blocks/SM), cutting `sm_80` `FUSE_TAIL=1` register usage from `REG:76 -> 39–46, STACK:0` (`+67–100%` occupancy on A100 -> `1.47–1.56x` faster `k0b`, `-0.30 to -0.57 ns` on every `C0=1` model on A100!).
  - **V9-2 (`k_ws_l1_bwd_l2`)**: Replaced 144 regs of unpacked FP32 `gi/gj` arrays (`REG:168–176, STACK:8`) with packed `uint4` streaming + zero-bank-conflict `sGi_c0[18][128]` / `sGi_sp[18][128]` (`18 KB` smem, zero `__syncthreads()`), keeping exact FP32 dot products (`REG:70–96, STACK:0`, `5–6` blocks/SM = `2.5x` V8 occupancy -> `1.43–1.54x` faster `l1b` on B200!).
  - **V9-3 (`k_ws_b2p_lpa8`)**: Single-`uint4` FP16 sender gather (`d_b2p16`, halving random neighbor fetches from 4 to 2), zero-load `!HAS_SW` path (skipping `sw_in`, `bez_in`, `Fzs` when ZBL inactive), and `NI=128` (`10.8 KB` vs `22.1 KB` smem) -> `1.19–1.26x` faster `b2p` with `< 0.02 meV/A` parity delta (`0.641` SrTiO3, `2.935` Water).
  - **V9-4 (`k_ws_a3_fwd`)**: Added `H2 in {8, 16}` template support for free-workstation `s10n` `--H2 16` models.
  - Verified on `sm_120`/`sm_100`/`sm_80`: `STACK:0` on all `k0b_f16<C0=1>`, `l1_bwd_l2<DG>0>`, `b2p_lpa8`; 15/15 parity checks passed; 14/14 `compute-sanitizer` (`7/7 memcheck 0 errors, 7/7 racecheck 0 hazards`).

- **Modal `round ws9` (4 Dec 2026; 320,000-atom SrTiO3 & 331,776-atom Water, 2 opposite-order passes, `<= 0.32%` drift; `ws9_b200_20261204-042103`, `ws9_a100_20261204-042116`)**:

  | Model | System & Shape | valid F / test F (meV/A) | B200 (ns) | A100 (ns) | Parity dev (meV/A) |
  | --- | --- | ---: | ---: | ---: | ---: |
  | `s8n01_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2` E1 (`ws8` lb=8) | **35.71 / 27.20** | **0.905** | **1.997** | 0.97 |
  | `s8n02_r2` | SrTiO3 `2L L=1 r0=4.5` E1 | **20.80 / 15.97** | **1.428** | **3.195** | 1.23 |
  | `s8n19_r2` | SrTiO3 `2L L=1 Sp=3 C0=1+dir` E1 | **18.17 / 13.57** | **1.805** | **4.054** | 1.07 |
  | `s8n04_r2` | SrTiO3 `2L L=1 C=16 H=32` E1 | **16.81 / 12.38** | **1.918** | **4.374** | 1.36 |
  | `s8n13_r2` | SrTiO3 `2L L=2 diet r0=4.5` E1 (**NEW `< 5 ns` A100!**) | **13.65 / 10.10** | **2.202** | **4.787** | 0.99 |
  | `s9n18_r2` | SrTiO3 `2L L=2 diet+dir r0=4.5` E1 | 13.05 / 9.54 | 2.357 | 5.059 | 0.99 |
  | `s9n02_r2` | SrTiO3 `2L L=2 C=16 r0=4.5` TC E1 | **11.89 / 8.65** | **2.409** | **5.288** | 1.04 |
  | `s9n19_r2` | SrTiO3 `2L L=2 C=16+dir r0=4.5` TC E1 | **10.97 / 7.80** | **2.545** | **5.525** | 0.75 |
  | `s9n23_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=4.5` TC E1 | **8.99 / 6.31** | **2.741** | **5.946** | 0.71 |
  | `s9n21_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=5.5` TC E1 | **8.57 / 6.07** | **2.981** | **6.504** | 0.76 |
  | `s9n22_r2` | SrTiO3 `2L L=2 C=16+dir 3.8/3.6 r0=5.5` TC E1 | **8.17 / 5.74** | **3.099** | **6.746** | 0.67 |
  | `s9n11_r2` | SrTiO3 `1L L=2 C=16+dir rc3.6 B2-P q2d1` TC E1 | 9.79 / 6.96 | 2.962 | 6.552 | 0.64 |
  | `s9n16_r2` | SrTiO3 `1L L=2 C=16+dir rc3.8 B2-P q2d1` TC E1 | 9.35 / 6.72 | 3.052 | 6.757 | 0.76 |
  | `s7n16_w` | Water `2L L=2 diet 3.6/3.4` | 36.79 / 36.97 | 3.180 | 6.827 | 2.33 |
  | `s9n10_w` | Water `1L L=2 C=16 Sp=2 C0=1 rc3.6 B2-P q2d1` TC | **32.58 / 32.65** | **3.469** | **7.718** | 3.60 |
  | `s9n25_w` | Water `1L L=2 C=16 Sp=2 C0=1+dir rc3.6 B2-P q2d1` TC | **31.18 / 31.31** | **3.709** | **8.177** | 3.85 |
  | `s8n26_w` | Water `1L L=2 C=16 Sp=2 C0=1 rc3.8 B2-P q2d1` TC | 31.80 / 31.92 | 3.720 | 8.276 | 2.96 |
  | `s9n13_w` | Water `1L L=2 C=16 Sp=2 C0=1+dir rc3.8 B2-P q2d1` TC | **30.73 / 30.71** | **3.970** | **8.738** | 2.69 |
  | `s9n07_w` | Water `2L L=2 C=16 3.8/3.6` TC | 32.48 / 32.62 | 4.038 | 8.486 | 3.60 |
  | `s9n14_w` | Water `2L L=2 C=16+dir 3.8/3.6` TC | 31.70 / 31.74 | 4.309 | 8.952 | 2.82 |
  | `s9n24_w` | Water `2L L=2 C=16+dir 4.0/3.8` TC | **30.37 / 30.58** | **4.678** | **9.662** | 2.71 |

- **Key takeaways**:
  1. `s8n13_r2` (`13.65 / 10.10`) broke the `<= 5.0 ns` A100 barrier at **`4.787 ns` A100 / `2.202 ns` B200** (`-0.285 ns` A100, `-0.221 ns` B200 vs V8).
  2. `2L L=2 C=16 Sp=3 C0=1+dir` (`s9n23` `8.99 @ 2.74/5.95`, `s9n21` `8.57 @ 2.98/6.50`, `s9n22` `8.17 @ 3.10/6.75`) completely dominates `2L36 (kob)` (`9.07 @ 3.45/7.20`), `kt6` (`8.23 @ 3.71/7.75`), `s8n08_r2` (`8.70 @ 4.48/11.78`), and `s8n24_r2` (`8.44 @ 4.85/12.31`) on BOTH B200 and A100.
  3. On Water, `1L Sp=2 C0=1(+dir) B2-P q2d1` at `rc1=3.6` (`s9n10_w` `32.58 @ 3.47/7.72`, `s9n25_w` `31.18 @ 3.71/8.18`, `close_F 77.05`) and `rc1=3.8` (`s9n13_w` `30.73 @ 3.97/8.74`) slashed `<34 meV/A` latency to `< 3.5 ns` B200 / `< 7.8 ns` A100 (`1.6–1.8x` faster than V8/ws5b `C0=4`).
  4. Early free-workstation `s10n` screens confirm zero-engine-cost spline upgrades (`--l0 6 --nb2 8 --tail-k 12`: `s10n01` `9.50/6.79` vs `s9n11` `9.79/6.96`, `-0.29 meV/A` for `0.000 ns`) and near-free `--H2 16` (`s10n03` `9.80/6.90` vs `s9n12` `10.29/7.40`, `-0.50 meV/A`).
  5. Verified V9b Pareto figure: [pareto_3dec_g.png](file:///d:/Margraf/LoupMD-fasttiers/plans/figs/pareto_3dec_g.png).

## 10. `LOUPT_WS` V10b (reg-acc `l1f` + `PACK12` + `sDr2 l1dg` + fused `k0b` + arch-aware `HFMA2`) & `s10n` Frontier (4 Dec 2026)

- **Engine V10b ([loupt_ws_tc.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws_tc.cuh), [loupt_ws.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh), [loupt.cu](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt.cu))**:
  - **V10-1 (`k_ws_l1_fwd_tc_l2`)**: Moved `SP > 0` Phase-1 edge accumulation from shared memory (`144 LDS/STS`/edge) into registers (`a[9][4]` + `b[9][4]`) + `__ffma2_rn` on `sm_100` (`REG:118–128, STACK:0`), plus `PACK12` (`LM_STR=192`, `PQ_STR=128` for `NEED_SAVE && SP>0 && (SP+C0)*4 <= 12` — Water `Sp=2,C0=1` & `NO-L0 Sp=3,C0=0`), shrinking smem `38.7 -> 29.5 KB` (`+25%` A100 / `+40%` B200 occupancy) -> **`1.28–1.35x` faster `l1f` on SrTiO3, `1.47–1.59x` on Water**.
  - **V10-2 (`k_ws_l1_bwd_l2`)**: Added `bool USE_HFMA2` template + `LOUPT_WS_HFMA2` env toggle with arch-aware default (`(o.warp == 0.0 && cc_maj >= 10) ? 1 : 0`): `USE_HFMA2=true` (`REG:80/78, STACK:0, 6 blk/SM`) wins on B200 SrTiO3 (`s9n21` `2.617` vs `2.649 ns`), while `USE_HFMA2=false` wins on A100 (`5.674` vs `5.765 ns`, `2x` tighter parity `0.761` vs `1.383 meV/A`) and avoids Chebyshev derivative cancellation on `warp=2` Water (`2.53–2.69` vs `4.7–6.7 meV/A`).
  - **V10-3 (`k_ws_k0b_lpa8_f16<C0=1, HAS_DIR=1>`)**: Fused pre-differentiated `sK0` + `sKp` into single `uint4 sK0p[S_T * NI]` (`1 LDS.128` vs `2 LDS.64`) + single `!same_sp` branch + `__launch_bounds__(256, 6)` -> `REG:40/39, STACK:0`, **`1.10–1.13x` faster `k0b`** (`0.493 -> 0.438 ns` B200, `1.142 -> 1.021 ns` A100).
  - **V10-4 (`k_ws_a3_fwd`)**: Restored `H2=8` to `8 blk/SM` (`s8n01` `0.906 ns` B200, `1.845 ns` A100) + zero-bank-conflict `sD[12][128]` staging (`H2=16` `STACK: 32 -> 0`) -> **`1.17–1.18x` faster `a3f`**.
  - **V10-5 (`k_ws_l1_dG_tc_l2` + `k_ws_tail_lpa8` + `--nb2 8` host fix)**: Deferred `a2 -> da2` past `lm=1..3` + staged `dr2` in `sDr2[4][5][4][32]` -> `REG:128, 4 blk/SM`, **`1.16–1.33x` faster `l1dg`** (`0.384 -> 0.323 ns` B200, `0.800 -> 0.637 ns` A100). Fused `Eg_out` into `k_ws_tail_lpa8`. Fixed host bug `loupt.cu:3511` (`const int nb2 = b2p ? o.nb2 : (two_l ? m.D2.nb : 0);`) that previously truncated `--nb2 8` `B2-P` splines to 4 terms (`s10n01` `dg0 = 0.179 meV/A`, `s10n02_w` `dg0 = 0.268 / dg2 = 2.648 meV/A`).
  - Verified on `sm_120`/`sm_100`/`sm_80`: `cuobjdump` audited, 14/14 `compute-sanitizer` (`7/7 memcheck 0 errors, 7/7 racecheck 0 hazards`), FP32 parity verified across SrTiO3 & Water.

- **Modal `round ws10` (4 Dec 2026; 320,000-atom SrTiO3 & 331,776-atom Water, 2 opposite-order passes, `<= 0.17%` drift; `ws10_b200_20261204-052316`, `ws10_a100_20261204-052309` — note Modal assigned `NVIDIA A100-SXM4-80GB, 500 W` on `ws10_a100` vs `40GB` in `ws8/ws9`, ~1–4% HBM advantage on unchanged kernels)**:

  | Model | System & Shape | valid F / test F (meV/A) | B200 (ns) | A100-80GB (ns) | Parity dev (meV/A) |
  | --- | --- | ---: | ---: | ---: | ---: |
  | `s8n01_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2` E1 (`<1 ns` record!) | **35.71 / 27.20** | **0.906** | **1.845** | 0.97 |
  | `s10n05_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2 H2=16` E1 (2nd `<1 ns`!) | **35.32 / 26.96** | **0.983** | **1.970** | 1.00 |
  | `s10n06_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 H2=16` E1 | **32.10 / 25.03** | **1.063** | **2.154** | 1.14 |
  | `s8n02_r2` | SrTiO3 `2L L=1 r0=4.5` E1 | **20.80 / 15.97** | **1.418** | **3.030** | 1.23 |
  | `s10n08_r2` | SrTiO3 `2L L=1 diet+dir r0=4.5 H2=16` E1 (**NEW `<20` record!**) | **18.86 / 14.42** | **1.594** | **3.360** | 1.32 |
  | `s8n19_r2` | SrTiO3 `2L L=1 Sp=3 C0=1+dir r0=5.5` E1 | **18.17 / 13.57** | **1.742** | **3.766** | 1.07 |
  | `s8n04_r2` | SrTiO3 `2L L=1 C=16 H=32 r0=5.5` E1 | **16.81 / 12.38** | **1.911** | **4.218** | 1.36 |
  | `s8n13_r2` | SrTiO3 `2L L=2 diet r0=4.5` E1 | 13.65 / 10.10 | 2.172 | **4.477** | 1.75 |
  | `s9n02_r2` | SrTiO3 `2L L=2 C=16 r0=4.5` TC E1 | **11.89 / 8.65** | **2.119** | **4.534** | 1.79 |
  | `s9n19_r2` | SrTiO3 `2L L=2 C=16+dir r0=4.5` TC E1 (**NEW `<=5 ns` A100!**) | **10.97 / 7.80** | **2.230** | **4.883** | 1.35 |
  | `s10n03_r2` | SrTiO3 `2L L=2 C=16+dir 3.3/3.2 r0=5.5 H2=16` TC E1 | 9.80 / 6.90 | 2.548 | 5.562 | 1.21 |
  | `s10n01_r2` | SrTiO3 `1L L=2 C=16+dir rc3.6 B2-P q2d1 l0=6 nb2=8` TC E1 | 9.50 / 6.79 | 2.633 | 6.046 | 1.34 |
  | `s9n23_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=4.5` TC E1 | **8.99 / 6.31** | **2.391** | **5.238** | 1.55 |
  | `s9n21_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=5.5` TC E1 (`noh2` A100) | **8.57 / 6.07** | **2.617** | **5.674** | 1.38 / 0.76 |
  | `s9n22_r2` | SrTiO3 `2L L=2 C=16+dir 3.8/3.6 r0=5.5` TC E1 | **8.17 / 5.74** | **2.707** | **5.947** | 1.44 |
  | `syn_s1104` | SrTiO3 `2L L=2 C=16 NO-L0 3.6/3.4 + tail 5.5 + H2=16` (timing probe) | training | **1.946** | **3.890** | `frel 1.0e-3` |
  | `s7n16_w` | Water `2L L=2 diet 3.6/3.4` | 36.79 / 36.97 | 3.179 | 6.627 | 2.33 |
  | `s10n13_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.3 B2-P q2d1 l0=6 nb2=8` TC (**NEW `<34` record!**) | **31.84 / 31.81** | **3.018** | **6.554** | 3.03 |
  | `s10n14_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.4 B2-P q2d1 l0=6 nb2=8` TC | **31.36 / 31.35** | **3.122** | **6.799** | 4.89 |
  | `s9n25_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.6 B2-P q2d1` TC | **31.18 / 31.31** | **3.295** | **7.170** | 3.85 |
  | `s10n12_w` | Water `2L L=2 C=16+dir 3.6/3.4 l0=6 H2=16` TC | 31.51 / 31.77 | 3.378 | 7.182 | 2.56 |
  | `s10n04_w` | Water `2L L=2 C=16+dir 3.8/3.6 l0=6 H2=16` TC | 30.93 / 31.27 | 3.683 | 7.848 | 2.54 |
  | `s10n02_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.8 B2-P q2d1 l0=6 nb2=8` TC (**NEW `<30` record!**) | **29.62 / 29.65** | **3.495** | **7.617** | 2.65 |
  | `s9n24_w` | Water `2L L=2 C=16+dir 4.0/3.8` TC | 30.37 / 30.58 | 3.848 | 8.216 | 2.71 |

- **Key takeaways**:
  1. **Zero-cost spline resolution wins massively**: `--l0 6 --nb2 8 --tail-k 12` adds `0.000 ns` on BOTH B200 and A100 (`s10n01` `2.633/6.046` vs `s9n11` `2.633/6.043`; `s10n02_w` `3.495/7.617` vs `s9n13_w` `3.491/7.622`), while dropping Water by **`-1.11 meV/A`** (`30.73 -> 29.62`, breaking `30 meV/A` at `3.495 ns` B200 / `7.617 ns` A100!) and SrTiO3 by `-0.29 meV/A`.
  2. **SrTiO3 Pareto crushed across every tier**: Two sub-1 ns B200 models (`s8n01` `35.71 @ 0.906`, `s10n05` `35.32 @ 0.983`); `<20 meV/A` record `s10n08` (`18.86 @ 1.594 / 3.360`); `2L L=2 C=16` TC (`s9n02` `11.89 @ 2.119`) now beats SIMT diet (`s8n13` `13.65 @ 2.172`) on BOTH accuracy and B200 speed; `<= 5.0 ns` A100 record now **`10.97 / 7.80 meV/A`** (`s9n19` @ `2.230 / 4.883`); and **`8.17 / 5.74 meV/A`** now runs at **`2.707 ns` B200 / `5.947 ns` A100** (`-0.391 ns` B200 vs V9b!).
  3. **Water `< 34 meV/A` crushed**: `s10n13_w` (`rc1=3.3`) hits **`31.84 / 31.81 @ 3.018 ns` B200 / `6.554 ns` A100** (`-0.452 ns` B200, `-1.165 ns` A100, `-0.74 meV/A` vs V9b `s9n10_w`!); cutting `r0` to `4.5 A` on 2L Water (`s10n18_w` `34.25`) loses `+2.74 meV/A` vs `r0=5.5` (`s10n12_w` `31.51`), confirming Water relies heavily on `5.5 A` L0 solvation-shell features.
  4. Verified V10b Pareto figure: [pareto_3dec_h.png](file:///d:/Margraf/LoupMD-fasttiers/plans/figs/pareto_3dec_h.png).

## 11. `LOUPT_WS` V11b (FP16 SoA `b2p` + `FUSE_TAIL` + vectorized `a3_fwd` + `do_fuse_dg` fix) & `s10n10..20` Frontier (4 Dec 2026)

- **Engine V11b ([loupt_ws.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh), [loupt.cu](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt.cu))**:
  - **V11-1 (`k_ws_b2p_lpa8_f16` + `FUSE_TAIL`)**: Packed `b2ptab` into SoA-paired FP16 spline tables (`b2ptab16_01`, `b2ptab16_23`, `b2ptab16_4`) pre-multiplied by `m.scale` (`5.1 KB` smem vs `10.2 KB`, `2x LDS.128 + 1x LDS.64` vs `5x LDS.128`), Horner derivative, `__ffma2_rn` on `sm_100`, loop-invariant `we=1.0f` when `!HAS_SW`, `sI_b2p[32][5]` warp broadcast, plus optional `FUSE_TAIL` (fusing 5.5 A pair tail directly into `b2p` when `C0==0 && tail_rc == rc2`). Cuts `b2p` by **`1.25x` on B200 (`0.778 -> 0.623 ns`, `-0.154 ns`)** and **`1.17x` on A100 (`1.548 -> 1.324 ns`, `-0.224 ns`)** with `+0.014 meV/A` parity delta (`3.034` vs `3.048 meV/A`).
  - **V11-2 (`k_ws_a3_fwd`)**: Expanded `sD[12][128] -> sD[18][128]`, `float4 LDS.128` on 16B-aligned `sW3`, `float2`/`__ffma2_rn` MLP2 on `sm_100`, arch-aware `WS_A3F_MINB` (`REG:80 STACK:0 6 blk/SM` for `H=32,H2=16`). Cuts B200 `H2=16` `a3f` by **`-0.054 to -0.099 ns`** (`H2=16` overhead on B200 shrinks `2.6x` to `+0.032 ns`!).
  - **V11-3/4/5 (`k0`, `l1_bwd_l2`, `a3_bwd` + A100 `do_fuse_dg`)**: Restricting default `do_fuse_dg` on A100 to `C==8` cut `s10n09_r2` by `-0.200 ns` (`4.120 -> 3.920`) and `s8n04_r2` by `-0.158 ns` (`4.218 -> 4.059`). **Diagnosed `sm_80` regressions to fix in V12**: forcing `minBlocks=6` on `k_ws_k0_lpa8_f16` cost `+0.030–0.099 ns` on A100 `k0`, and `sSpi`/L1-`spj` reload in `k_ws_l1_bwd_l2` cost `+0.024–0.139 ns` on A100 `L=2` `l1b` (while winning `-0.006–0.022 ns` on B200); on B200, `k_ws_l1_bwd` (`L=1`) lacked an explicit `minBlocks=8` bound (`+0.029 ns` on `s8n01`).
  - Verified on `sm_120`/`sm_100`/`sm_80`: `cuobjdump` `STACK:0`, 16/16 `compute-sanitizer` (`8/8 memcheck 0 errors, 8/8 racecheck 0 hazards`), FP32 parity verified across all checkpoints.

- **Modal `round ws11` (4 Dec 2026; 320,000-atom SrTiO3 & 331,776-atom Water, 2 opposite-order passes, `<= 0.18%` drift; `ws11_b200_20261204-061508`, `ws11_a100_20261204-061633` on `NVIDIA A100-SXM4-80GB`)**:

  | Model | System & Shape | valid F / test F (meV/A) | B200 (ns) | A100-80GB (ns) | Parity dev (meV/A) |
  | --- | --- | ---: | ---: | ---: | ---: |
  | `s8n01_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2` E1 | **35.71 / 27.20** | **0.923** | **1.835** | 0.97 |
  | `s10n05_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2 H2=16` E1 | **35.32 / 26.96** | **0.996** | **1.958** | 1.00 |
  | `s10n06_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 H2=16` E1 | **32.11 / 25.05** | **1.078** | **2.144** | 1.14 |
  | `s11n02_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 + t55 H2=16` E1 | **28.19 / 22.07** | **1.368** | **2.765** | 0.81 |
  | `s8n02_r2` | SrTiO3 `2L L=1 r0=4.5` E1 | **20.80 / 15.97** | **1.404** | **3.061** | 1.23 |
  | `s10n08_r2` | SrTiO3 `2L L=1 diet+dir r0=4.5 H2=16` E1 | **18.86 / 14.42** | **1.596** | **3.382** | 1.32 |
  | `s10n09_r2` | SrTiO3 `2L L=1 C=16+dir r0=4.5 H2=16` E1 | **17.55 / 13.09** | **1.904** | **3.920** | 1.34 |
  | `s8n04_r2` | SrTiO3 `2L L=1 C=16 r0=5.5` E1 | **16.81 / 12.38** | **1.923** | **4.059** | 1.36 |
  | `s9n02_r2` | SrTiO3 `2L L=2 C=16 r0=4.5` TC E1 | **11.89 / 8.65** | **2.046** | **4.650** | 1.79 |
  | `s9n19_r2` | SrTiO3 `2L L=2 C=16+dir r0=4.5` TC E1 | **10.97 / 7.80** | **2.175** | **4.923** | 1.35 |
  | `s10n10_r2` | SrTiO3 `2L L=2 C=16+dir 3.3/3.2 r0=4.5 l0=6 H2=16` TC E1 | **10.53 / 7.40** | **2.222** | 5.078 | 1.20 |
  | `s10n03_r2` | SrTiO3 `2L L=2 C=16+dir 3.3/3.2 r0=5.5 l0=6 H2=16` TC E1 | 9.80 / 6.90 | 2.440 | 5.635 | 1.21 |
  | `s10n01_r2` | SrTiO3 `1L L=2 C=16+dir rc3.6 B2-P q2d1 l0=6 nb2=8` TC E1 | 9.50 / 6.79 | 2.453 | 5.947 | 1.37 |
  | `s9n23_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=4.5` TC E1 | 8.99 / 6.31 | 2.345 | 5.288 | 1.55 |
  | `s10n20_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=4.5 l0=6 H2=16` TC E1 | **8.64 / 6.08** | **2.377** | **5.453** | 1.30 |
  | `s10n11_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=5.5 l0=6 H2=16` TC E1 | **8.18 / 5.72** | **2.601** | **6.016** | 1.46 |
  | `s9n22_r2` | SrTiO3 `2L L=2 C=16+dir 3.8/3.6 r0=5.5` TC E1 | 8.17 / 5.74 | 2.652 | 6.042 | 1.44 |
  | `s10n19_r2` | SrTiO3 `2L L=2 C=16+dir 3.8/3.6 r0=5.5 l0=6 H2=16` TC E1 (**NEW accuracy record!**) | **7.65 / 5.37** | **2.690** | **6.216** | 1.42 |
  | `syn_s1124` | SrTiO3 `1L L=2 C=16 NO-L0 rc3.6 B2-P + FUSE_TAIL` (probe; trained `s11n24` 28.55) | 28.55 / 22.56 | 1.482 | 3.363 | `frel 9.1e-4` |
  | `s10n13_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.3 B2-P q2d1 l0=6 nb2=8` TC (**NEW `<34` record!**) | **31.84 / 31.81** | **2.789** | **6.468** | 3.05 |
  | `s10n13_w` (`b32`) | Water `s10n13_w` with `LOUPT_WS_B2P16=0` A/B control | 31.84 / 31.81 | 2.947 | 6.688 | 3.03 |
  | `s10n17_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.6 r0=4.5 B2-P q2d1 l0=6 nb2=8` TC | **31.85 / 32.03** | **2.800** | **6.478** | 3.05 |
  | `s10n14_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.4 B2-P q2d1 l0=6 nb2=8` TC | **31.36 / 31.35** | **2.892** | **6.711** | 4.91 |
  | `s9n10_w` | Water `1L L=2 Sp=2 C0=1 rc3.6 B2-P q2d1` TC | 32.58 / 32.65 | 2.874 | 6.671 | 3.57 |
  | `s10n15_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.6 B2-P q2d1 l0=6 nb2=8` TC | **30.36 / 30.44** | **3.060** | **7.106** | 3.62 |
  | `s10n12_w` | Water `2L L=2 C=16+dir 3.6/3.4 l0=6 H2=16` TC | 31.51 / 31.77 | 3.182 | 7.350 | 2.56 |
  | `s10n02_w` | Water `1L L=2 Sp=2 C0=1+dir rc3.8 B2-P q2d1 l0=6 nb2=8` TC (**NEW `<30` record!**) | **29.62 / 29.65** | **3.259** | **7.590** | 2.73 |
  | `s10n04_w` | Water `2L L=2 C=16+dir 3.8/3.6 l0=6 H2=16` TC | 30.93 / 31.27 | 3.470 | 8.042 | 2.54 |
  | `s9n24_w` | Water `2L L=2 C=16+dir 4.0/3.8` TC | 30.37 / 30.58 | 3.724 | 8.428 | 2.70 |
  | `syn_s1122w` | Water `1L L=2 C=16 NO-L0 rc3.8 B2-P + FUSE_TAIL` (probe, training) | training | **1.968** | **4.194** | `frel 1.2e-3` |

- **Key takeaways**:
  1. **Water `< 34 meV/A` smashes the 3.0 ns B200 barrier**: `s10n13_w` (`31.84 / 31.81`) drops `3.018 -> 2.789 ns` B200 / `6.468 ns` A100 (`-0.229 ns` B200), `s10n17_w` (`r0=4.5, rc2=5.5`, `31.85`) hits `2.800 ns` B200 (proving `r0=4.5` works on `1L B2-P` Water!), `s10n15_w` (`30.36`) hits `3.060 ns`, and `< 30` record `s10n02_w` (`29.62`) drops `3.495 -> 3.259 ns` B200!
  2. **SrTiO3 reaches `2L40`-class accuracy (`7.65 / 5.37`) at `2.690 ns` B200 (`1.54x` faster than `2L40` `4.15 ns`!)**: `s10n19_r2` (`7.65 @ 2.690`), `s10n11_r2` (`8.18 @ 2.601`), `s10n20_r2` (`8.64 @ 2.377`), and `s10n10_r2` (`10.53 @ 2.222`) shift the entire high-accuracy front left and down.
  3. **Early `s11n` scientific outcomes**: `s11n06_r2` (`r0=6.5`: `7.79` vs `7.65` at `r0=5.5`) confirms `r0=5.5` is already saturated on SrTiO3; `s11n07_r2` (`3.3/3.2 r0=4.0`) hits **`11.47 / 8.12 meV/A`** (strong new `<5 ns` A100 candidate!); `s11n03/04/05` & `s11n24` confirm SrTiO3 `L=2` needs L0 (`17.8–28.6` without L0); `s11n08_w` (`rc2=4.5, r0=4.5`: `34.78`) shows Water `B2-P` needs `rc2 >= 5.0 A`, while `s11n09_w` (`rc2=5.0`) and `s11n10_w` (`q1` charge-only!) are tracking strongly below `34.0`.
  4. Verified V11b Pareto figure: [pareto_3dec_i.png](file:///d:/Margraf/LoupMD-fasttiers/plans/figs/pareto_3dec_i.png).

## 12. `LOUPT_WS` V12c + Modal `round ws12` + Water `NO-dir`/`q1`/`NO-L0 rc4.2` & SrTiO3 `4.0/3.8` Breakthroughs (4 Dec 2026)

- **Engine V12c changes** (`src/train/loupt/loupt_ws.cuh`, `loupt.cu`; 0 warnings across `sm_120`/`sm_100`/`sm_80`, `STACK:0`, exact FP32 parity, `compute-sanitizer` `memcheck` + `racecheck` 0 errors / 0 hazards):
  - **V12-4 (`k_ws_a3_fwd`, `LOUPT_WS_A3H2=1` default when `dm_fp16==1`)**: FP16x2 `sW3_h` + `__hfma2` MLP2 with FP32 `silu`/`e2` and exact power-of-2 `16.0f`/`0.0625f` backward scaling -> `REG:72 STACK:0 7 blk/SM` on both `sm_100` & `sm_80`! Measured **`-0.051 to -0.067 ns`** B200 / **`-0.102 to -0.156 ns`** A100 on `H2=16` models (verified by `s10n06_h20` & `s10n10_h20` A/B controls!).
  - **V12-2 (`k_ws_l1_bwd_l2`)**: Arch-gated `STAGE_SPI` to `sm_100` only (`sm_80` keeps `spi`/`spj` in regs at `5 blk/SM REG:85 STACK:0`) -> recovered **`-0.056 to -0.136 ns`** on A100 `L=2`!
  - **V12-3 (`k_ws_l1_bwd`, `L=1`)**: Explicit `__launch_bounds__(128, (C0==0)?8:((C0==1&&DG_MODE>0)?5:4))` -> `-0.008 ns` A100 `L=1`.
  - **V12-5 (`k_ws_b2p_lpa8_f16`)**: Charge-only `q1` (`Cm=1, Cv=0`) zero-smem `qi0_reg` (`8 blk/SM REG:32 STACK:0` -> **`0.330 ns` B200 / `0.747 ns` A100** vs `0.614 / 1.306 ns` for `q2d1`!) + `float4 sI4[32]` (`-0.009 ns` B200 / `-0.018 ns` A100 across all `q2d1` Water models).
  - **V12-8 (`k_ws_k0b_lpa8_f16`)**: `zt`-specialized branchless SoA-paired `sK0_d`/`sKp_p` + Horner `sTail`: won **`-0.018 to -0.027 ns`** on A100 (`sm_80`) but cost `+0.009 to +0.016 ns` on B200 (`sm_100`, where skipping `!same_sp` wins) -> arch-gate to `sm_80` in V13!
  - **Diagnostic catch (`V12-1`)**: Dropping `WS_K0_MINB` from `6 -> 4` on `sm_80` regressed `HAS_DIR=1` A100 `k0` by `+0.099 to +0.210 ns` (occupancy `6 -> 4 blk/SM`); restoring `minBlocks=6` on `sm_80` immediately recovers `-0.10 to -0.21 ns` A100 in V13!
  - **Diagnostic catch (`TC_DIET`)**: On `1L B2-P DIET` (`s11n11_w`), `LOUPT_WS_TC_DIET=1` (`dg=2`, `3.00 meV/A` parity) beat scalar `TC_DIET=0` (`dg=1`) by **`-0.345 ns` B200 (`2.965 vs 3.310`) / `-0.296 ns` A100 (`6.901 vs 7.197`)** -> default `tc_diet = b2p ? 1 : 0` in V13!
- **Modal `round ws12` verified timings** (320K SrTiO3 & 331,776 Water; 2 opposite-order passes; **B200 `fourth` `\$1.81` metered, `<= 0.26%` drift**; **A100-SXM4-80GB `sixth` `\$0.74` metered, `<= 0.09%` drift**):

  | model | architecture | valid / test F (meV/A) | B200 (ns) | A100-80GB (ns) | dev (meV/A) |
  | --- | --- | ---: | ---: | ---: | ---: |
  | `s8n01_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2 H2=8` E1 | **35.71 / 28.08** | **0.923** | **1.805** | 1.23 |
  | `s10n05_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2 H2=16` E1 (`-0.050 / -0.102 ns!`) | **35.32 / 27.67** | **0.945** | **1.856** | 1.22 |
  | `s10n06_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 H2=16` E1 (`-0.059 / -0.115 ns!`) | **32.11 / 24.48** | **1.020** | **2.029** | 1.39 |
  | `s11n02_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 + t55 H2=16` E1 | **28.19 / 22.07** | **1.309** | **2.653** | 1.03 |
  | `s10n08_r2` | SrTiO3 `2L L=1 diet+dir r0=4.5 H2=16` E1 (**`<20` record!**) | **18.86 / 14.42** | **1.549** | **3.374** | 1.65 |
  | `s10n09_r2` | SrTiO3 `2L L=1 C=16+dir r0=4.5 H2=16` E1 | **17.55 / 13.09** | **1.882** | **3.898** | 1.53 |
  | `s9n02_r2` | SrTiO3 `2L L=2 C=16 r0=4.5` TC E1 | **11.89 / 8.65** | **2.048** | **4.624** | 1.78 |
  | `s11n07_r2` | SrTiO3 `2L L=2 C=16+dir 3.3/3.2 r0=4.0 l0=6 H2=16` TC E1 (**NEW!**) | **11.47 / 8.12** | **2.123** | **4.702** | 1.37 |
  | `s10n10_r2` | SrTiO3 `2L L=2 C=16+dir 3.3/3.2 r0=4.5 l0=6 H2=16` TC E1 (**NEW `<=5 ns` A100!**) | **10.53 / 7.40** | **2.201** | **4.922** | 1.37 |
  | `s10n20_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=4.5 l0=6 H2=16` TC E1 | **8.64 / 6.08** | **2.361** | **5.294** | 1.35 |
  | `s10n11_r2` | SrTiO3 `2L L=2 C=16+dir 3.6/3.4 r0=5.5 l0=6 H2=16` TC E1 | **8.18 / 5.72** | **2.585** | **5.901** | 1.49 |
  | `s10n19_r2` | SrTiO3 `2L L=2 C=16+dir 3.8/3.6 r0=5.5 l0=6 H2=16` TC E1 | **7.65 / 5.37** | **2.675** | **6.106** | 1.43 |
  | `syn_s12b09` | SrTiO3 `2L L=2 4.0/3.8 l0=6 H2=16` probe (real ckpt `s12b09_r2`: **7.44 / 5.21!**) | 7.44 / 5.21 (ckpt) | 2.877 (syn) | 6.576 (syn) | 1.33 (ckpt) |
  | `s11n22_w` | Water `1L L=2 NO-L0 rc3.8 B2-P q2d1 + FUSE_TAIL` | 34.40 / 34.63 | **1.958** | **4.176** | 2.70 |
  | `s11n23_w` | Water `1L L=2 NO-L0 rc4.0 B2-P q2d1 + FUSE_TAIL` | 34.38 / 34.51 | **2.057** | **4.389** | 4.65 |
  | `s11n20_w` | Water `1L L=2 rc3.3 NO-dir B2-P q2d1 l0=6 nb2=8` (**NEW `<34` CHAMP!**) | **31.30 / 31.30** | **2.623** | **6.063** | 3.77 |
  | `s11n10_w` | Water `1L L=2 rc3.6+dir B2-P q1 (zero dipoles!) l0=6 nb2=8` (**NEW!**) | **32.92 / 33.12** | **2.751** | **6.602** | 2.83 |
  | `s11n09_w` | Water `1L L=2 rc3.6+dir rc2=5.0 r0=5.0 B2-P q2d1 l0=6 nb2=8` (**NEW!**) | **32.49 / 32.67** | **2.793** | **6.551** | 4.01 |
  | `s11n11_w` | Water `1L L=2 rc3.6+dir DIET (C=8 H=16) TC_DIET=1` (**NEW!**) | **32.87 / 32.85** | **2.965** | **6.901** | 3.00 |
  | `s10n15_w` | Water `1L L=2 rc3.6+dir B2-P q2d1 l0=6 nb2=8` | **30.36 / 30.44** | **3.055** | **7.191** | 3.62 |
  | `s10n02_w` | Water `1L L=2 rc3.8+dir B2-P q2d1 l0=6 nb2=8` (**`<30` CHAMP!**) | **29.62 / 29.65** | **3.252** | **7.639** | 2.73 |
  | `syn_s12b26w` | Water `NO-dir + DIET + rc2=5.0 r0=5.0 + q1` probe (training) | training | **2.243** (syn) | **5.295** (syn) | 4.08 |

- **Post-pack free-training breakthroughs (for Modal `round ws13`)**:
  - **`s12b06_w`** (`1L B2-P NO-L0 rc1=4.2 + FUSE_TAIL`): **`valid_F = 33.26 / test_F = 33.33 meV/A`** (`2.75 meV/A` FP32 parity) — breaks the `34.0` Water bar with ZERO L0 (expected `~2.17 ns` B200 / **`~4.65 ns` A100**, first sub-5.0 ns A100 Water model under `34.0`!!).
  - **`s12b09_r2`** (`2L L=2 4.0/3.8 l0=6 H2=16`): **`valid_F = 7.44 / test_F = 5.21 meV/A`** (`test_E = 0.015 meV/atom`, `1.33 meV/A` FP32 parity) — beats `2L40 (koa)` (`7.53`) in accuracy while running `~1.44x` faster (`syn_s12b09` `2.877 / 6.576 ns`)!
  - Verified V12c Pareto figure: [pareto_3dec_j.png](file:///d:/Margraf/LoupMD-fasttiers/plans/figs/pareto_3dec_j.png).


## 13. `LOUPT_WS` V13 + V14b (`VAR_CM` + `PACK8/!HAS_HI` + `8 blk/SM HFMA2`) & Modal `round ws13`/`ws14` (4 Dec 2026)

- **Engine V13 (`6f75c9d`) + V14b ([loupt_ws_tc.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws_tc.cuh), [loupt_ws.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh), [loupt.cu](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt.cu))**:
  - **V13**: Restored `k0` `sm_80` `8 blk/SM REG:31` (`-0.15..-0.30 ns` A100), arch-split `k0b` (`PAIR_ZT` branchless on `sm_80`, fused `uint4` skip on `sm_100`), defaulted `tc_diet=1` for `L=2 C=8 B2-P`, vectorized `k_ws_a3_bwd` (`float2` FFMA2 on `sm_100`, `7 blk/SM` -> L=1 B200 wins `-0.020..-0.050 ns`), native `q2d0`/`q4d0` `k_ws_b2p_lpa8_f16`, and `0.0625f` headroom scaling in `k_ws_l1_bwd_l2<HFMA2>` (enabling Water `HFMA2=1`!).
  - **V14-1 (`VAR_CM`)**: Unified `B2P_CM in {1,2,4}, B2P_CV==0` into a single `4,0` template with unrolled `cm < cm_n` guard, removing 312 TC/L2D instantiations (cut compile time `381 s -> 140-155 s` / binary `33 MB -> 23 MB` and recovered `ws13`'s `l1dg` I-cache regression completely: `s10n19_r2` `2.707 -> 2.675 ns`, `s12b09_r2` `2.904 -> 2.878 ns`!).
  - **V14-2 (`PACK8 + !HAS_HI`)**: For `SP==2 && C0==0` (`NO-L0` Water), packed `LM_STR=128` (`sG` `27.9 -> 18.7 KB`), skipped dead `ah[2..3]/al[2..3]` loads, and skipped 100% of dead second-N-tile `d1v`/`d1x` MMAs (`C0T/C1T/C2T` halved!). On `sm_100`, `s12b06_w` `l1f` dropped `0.700 -> 0.519 ns` (`1.35x` faster!) and `k_ws_l1_dG_tc_l2` dropped to `REG=128 STK=0`.
  - **V14-3/4**: `ws_a3_bwd_edge_fp16<COMPACT>` on `sm_80`; `8 blk/SM` (`REG=64 STK=0`) on `sm_100` `k_ws_l1_bwd_l2<C0=0,HFMA2=1>`; arch-calibrated `use_hfma2 = (C0 == 0 && cc_maj >= 8) || (o.warp == 0.0 && cc_maj >= 10)` (verified by `ws14` A/B: `HFMA2=1` wins `-0.069 B200 / -0.119 A100` on `s12b06w` and `-0.026 B200` on `s12b10_r2`, while `HFMA2=0` wins `-0.085 A100` on `C0>0` `s12b10_r2`).
  - Verified on `sm_120`/`sm_100`/`sm_80`: all 17 FP32/DG=2 parity checks passed (`frel 2.6e-4..5.2e-4` at `DG=0`), and 9/9 `compute-sanitizer` (`memcheck` 0 errors, `racecheck` 0 hazards).

- **Modal `round ws14` verified timings** (320K SrTiO3 & 331,776 Water; 2 opposite-order passes; **B200 `fourth` `\$1.03` metered, `<= 0.27%` drift**; **A100-80GB-PCIe (300 W) `sixth` `\$0.31` metered, `<= 0.82%` drift**):

  | model | architecture | valid / test F (meV/A) | B200 (ns) | A100-80GB-PCIe (ns) | dev (meV/A) |
  | --- | --- | ---: | ---: | ---: | ---: |
  | `s8n01_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2 H2=8` E1 | **35.71 / 28.08** | **0.926** (`0.923` ws12) | 1.901 (`1.805` SXM4) | 1.23 |
  | `s10n05_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2 H2=16` E1 | **35.32 / 27.67** | **0.943** | 1.950 (`1.856` SXM4) | 1.23 |
  | `s10n06_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 H2=16` E1 | **32.11 / 24.48** | **1.019** | 2.134 (`2.029` SXM4) | 1.39 |
  | `s12b14_r2` | SrTiO3 `2L L=1 nol0 3.8/3.4 H2=16` E1 (**NEW!**) | **30.30 / 24.01** | **1.048** | **2.182** | 1.04 |
  | `s13n08_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 + t42 H2=16` E1 (**NEW!**) | **29.93 / 23.41** | **1.188** | **2.499** | 1.63 |
  | `s8n02_r2` | SrTiO3 `2L L=1 r0=4.5` E1 | **20.80 / 15.97** | **1.378** | 3.062 (`3.037` SXM4) | 1.35 |
  | `s10n08_r2` | SrTiO3 `2L L=1 diet+dir r0=4.5 H2=16` E1 (**`<20` champ!**) | **18.86 / 14.42** | **1.519** | **3.333** | 1.65 |
  | `s12b13_r2` | SrTiO3 `2L L=2 3.3/3.2 r0=4.5 H2=8` TC E1 (**NEW!**) | **10.67 / 7.63** | **2.183** | 5.090 | 1.48 |
  | `s10n10_r2` | SrTiO3 `2L L=2 3.3/3.2 r0=4.5 H2=16` TC E1 | **10.53 / 7.40** | **2.210** (`2.201` ws12) | 5.158 (`4.922` SXM4) | 1.37 |
  | `s12b10_r2` | SrTiO3 `2L L=2 3.5/3.3 r0=4.0 H2=16` TC E1 (**NEW `<10`!**) | **9.76 / 6.88** | **2.243** | **5.155** (`h0`) | 1.56 / 1.00 |
  | `s12b11_r2` | SrTiO3 `2L L=2 3.6/3.4 r0=4.0 H2=16` TC E1 (**NEW!**) | **9.21 / 6.53** | **2.288** | **5.347** | 1.36 |
  | `s12b12_r2` | SrTiO3 `2L L=2 3.8/3.6 r0=4.5 H2=16` TC E1 (**NEW!**) | **8.16 / 5.72** | **2.460** | **5.739** | 1.40 |
  | `s10n19_r2` | SrTiO3 `2L L=2 3.8/3.6 r0=5.5 H2=16` TC E1 | **7.65 / 5.37** | **2.675** | 6.275 (`6.106` SXM4) | 1.43 |
  | `s12b09_r2` | SrTiO3 `2L L=2 4.0/3.8 r0=5.5 H2=16` TC E1 (**ALL-TIME RECORD!**) | **7.44 / 5.21** | **2.878** | 6.741 (`6.661` 40GB) | 1.34 |
  | `s11n23_w` | Water `1L NO-L0 rc4.0 B2-P q2d1 + FUSE_TAIL` | 34.38 / 34.51 | **1.893** | **4.051** | 7.03 |
  | `s12b06_w` | Water `1L NO-L0 rc4.2 B2-P q2d1 + FUSE_TAIL` (**BREAKS 2.0 ns!**) | **33.26 / 33.33** | **1.998** | **4.287** | 3.68 |
  | `s11n21_w` | Water `1L rc3.2 NO-dir B2-P q2d1 l0=6 nb2=8` | **31.90 / 31.88** | **2.577** | 5.934 (`5.927` 40GB) | 4.26 |
  | `s11n20_w` | Water `1L rc3.3 NO-dir B2-P q2d1 l0=6 nb2=8` | **31.30 / 31.30** | **2.668** (`2.623` ws12) | 6.150 (`5.995` 40GB) | 3.77 |
  | `s12b16_w` | Water `1L rc3.6 NO-dir DIET TC` | 33.39 / 33.45 | **2.797** | 6.437 (`6.421` 40GB) | 3.61 |
  | `syn_nl44` | Water `1L NO-L0 rc4.4` probe (`s13n13_w` training) | training | **2.107** | **4.525** | 3.25 |
  | `syn_r033` | Water `1L NO-dir rc3.3 r0=3.3` probe (`s14n02_w` training) | training | **2.311** | **5.185** | 2.96 |

- **Key takeaways**:
  1. **Water `< 34.0 meV/A` breaks `2.000 ns` on B200**: `s12b06_w` (`33.26 / 33.33`) hits **`1.998 ns` B200 / `4.287 ns` A100-80GB-PCIe** (`-0.196 ns` B200 / `-0.440 ns` A100 vs `ws13`!), and `syn_nl44` (`2.107 / 4.525 ns`) + `syn_r033` (`2.311 / 5.185 ns`) show massive further headroom on Water.
  2. **SrTiO3 Pareto crushed across 7.4–35.7 meV/A**: `s12b09_r2` (`7.44 / 5.21 @ 2.878 ns`), `s12b12_r2` (`8.16 / 5.72 @ 2.460 ns`, `-0.125 ns` faster than `s10n11`!), `s12b11_r2` (`9.21 / 6.53 @ 2.288 ns`), `s12b10_r2` (`9.76 / 6.88 @ 2.243 ns`, matching `s10n10`'s `5.155 vs 5.158 ns` on A100-PCIe!), `s10n08_r2` (`18.86 @ 1.519 / 3.333 ns`), `s13n08_r2` (`29.93 @ 1.188 ns`), `s12b14_r2` (`30.30 @ 1.048 ns`).
  3. **Strategic pivot to new architectures**: Pure kernel optimization on fixed architectures is now in the ~1-3% diminishing-returns zone; moving next to untested architectures from [loup-t-ideas-to-try.md](file:///d:/Margraf/LoupMD-fasttiers/plans/loup-t-ideas-to-try.md) (**Schur-Polar induced-field Layer 2**, **Quadrupole + Nonlinear Layer 0**, and `tl`/`Cv=1` minimal Layer 2).
  4. Verified V14b Pareto figure: [pareto_3dec_l.png](file:///d:/Margraf/LoupMD-fasttiers/plans/figs/pareto_3dec_l.png).


## 14. `LOUPT_WS` V15 (Zero-Atomic `B2-R`, `A3 TL_ONLY+Cv=1`, Zero-Atomic `--l0-quad 1`) + 7-Way Split Build & Modal `round ws15` (4 Dec 2026)

- **Engine V15 ([loupt_ws.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh), [loupt_ws_tc.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws_tc.cuh), [loupt_ws_part.cu](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws_part.cu), [loupt.cu](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt.cu), [build.sh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/build.sh))**:
  - **V15-A (`0efe1b5`)**: Zero-atomic two-pass `B2-R` (`o.var == 7`, Schur-Polar / QMP-2H Field-MLP: `k_ws_b2r_fwd_f16` + `k_ws_b2r_bwd_f16`, `PACK20`, `FUSE_TAIL`, `H2 in {0,8,16}`, `STACK:0`, exact FP32 parity `0.35–0.48 meV/A`, 6/6 sanitizer clean).
  - **V15-B (`0efe1b5`)**: `A3 TL_ONLY + Cv=1` (`--b2v-terms tl`, `Cv in {1,2}`, 16B/20B `dM`, drops `gd/gg/md/d2`, `STACK:0`, exact parity, 8/8 sanitizer clean).
  - **V15-C (`007b972`)**: Zero-atomic `--l0-quad 1` (`k0qtab16` rational-$d^2$ spline, 0 `rsqrtf`, warp-uniform `if (W.l0quad)` in TC forward for zero template bloat, `STACK:0` on all production kernels, `0.477–0.877 meV/A` FP32 parity, 8/8 sanitizer clean).
  - **Dev-speed (`7d5528c`)**: Split `LOUPT_WS` into 7 parallel cached `.cu` units (`loupt_ws_part.cu` + `WsLaunchCtx`), cutting clean `build.sh ws` on `leto` from **`249 s -> 52 s` (`4.8x` faster)** and incremental `loupt.cu` rebuilds to **`30 s` (`8.3x` faster)** with zero warnings and identical bit-for-bit parity.
  - **Trainer Architecture #5 (`2c945f6`)**: Implemented SpeedForce-inspired Query–Key Layer-2 edge gate (`--qk-dim Dk`) on `B2-R` (`Wq/Wk/bq/bk`), passed 5/5 float64 `--gradcheck`s (`worst rel 6.86e-7..6.24e-6`), deployed to workstations, queued `s16n01..06`.

- **Modal `round ws15` verified timings** (320K SrTiO3 & 331,776 Water; 2 opposite-order passes; **B200 `sixth` `\$0.70` metered, `<= 0.12%` drift**; **A100-SXM4-40GB `second` `\$0.40` metered, `<= 0.31%` drift**):

  | model | architecture | valid / test F (meV/A) | B200 (ns) | A100-SXM4-40GB (ns) | dev B200 / A100 (meV/A) |
  | --- | --- | ---: | ---: | ---: | ---: |
  | `s14n13_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 H2=16 Cv=1 TL` (**NEW FASTEST `<40`!**) | **37.43 / 29.44** | **0.920** | **1.997** | 1.19 / 1.13 |
  | `s10n05_r2` | SrTiO3 `2L L=1 nol0 3.6/3.2 H2=16` (anchor) | **35.32 / 27.67** | **0.937** | **2.013** | 1.22 / 1.16 |
  | `s14n09_r2` | SrTiO3 `2L L=1 nol0 3.6/3.4 H2=16 Cv=2 TL` | 36.00 / 28.11 | 0.946 | 2.070 | 0.96 / 1.00 |
  | `s10n08_r2` | SrTiO3 `2L L=1 diet+dir r0=4.5 H2=16` (anchor) | **18.86 / 14.42** | **1.533** | **3.402** | 1.64 / 1.62 |
  | `s14n10_r2` | SrTiO3 `2L L=1 diet+dir 3.6/3.4 r0=4.5 H2=16 TL` | 18.69 / 14.34 | 1.612 | 3.582 | 1.45 / 1.43 |
  | `s15n27_r2` | SrTiO3 `NO-L0 L=1 rc3.6 B2-R rc2=4.5 q2d1 + sep tail` | 27.61 / 21.84 | 1.757 | 3.830 | 1.20 / 1.20 |
  | `s15n14_r2` | SrTiO3 `2L L=1 diet+dir+quad 3.6/3.4 r0=4.5 TL` (**L=1 `<15`!**) | **14.40 / 10.60** | **2.137** | **4.922** | 1.43 / 1.37 |
  | `s14n12_r2` | SrTiO3 `2L L=2 full+dir 3.5/3.3 r0=4.0 Cv=1 TL` (**NEW PARETO!**) | **10.44 / 7.39** | **2.140** | **5.006** | 1.54 / 1.04 |
  | `s14n11_r2` | SrTiO3 `2L L=2 full+dir 3.5/3.3 r0=4.0 Cv=2 TL` (**NEW PARETO!**) | **10.23 / 7.22** | **2.167** | **5.061** | 1.62 / 0.97 |
  | `s12b10_r2` | SrTiO3 `2L L=2 full+dir 3.5/3.3 r0=4.0` (anchor) | **9.76 / 6.88** | **2.224** | **5.190** | 1.56 / 1.00 |
  | `s15n26_r2` | SrTiO3 `NO-L0 L=2 rc3.6 B2-R rc2=5.5 q2d1` | 13.47 / 10.01 | 2.520 | 5.811 | 1.74 / 1.71 |
  | `s15n21_r2` | SrTiO3 `NO-L0 L=1 rc3.6 B2-R rc2=5.5 q4d2` | 18.03 / 13.48 | 2.592 | 5.586 | 0.78 / 0.78 |
  | `s15n16_r2` | SrTiO3 `2L L=2 full+dir+quad 3.5/3.3 r0=4.0 TL` | **9.38 / 6.57** | 2.685 | 6.211 | 1.66 / 0.84 |
  | `s15n11_r2` | SrTiO3 `NO-L0 L=2 rc3.6 B2-R rc2=5.5 q4d2` | 11.05 / 8.04 | 3.208 | 7.176 | 1.23 / 1.23 |
  | `s12b06_w` | Water `1L NO-L0 rc4.2 B2-P q2d1 + FUSE_TAIL` (anchor) | **33.26 / 33.33** | **2.008** | **4.303** | 3.68 / 3.68 |
  | `s15n25_w` | Water `NO-L0 rc3.3 B2-R q2d1 H2=16` (`dg2` / `dg1`) | **31.48 / 31.61** | **2.697** / 2.582 | **6.108** / 6.060 | 6.25 (`3.35` h0) / 8.46 |
  | `s15n02_w` | Water `NO-L0 rc3.6 B2-R q2d1 H2=16` | 31.87 / 31.94 | 2.835 | 6.366 | 5.44 / 5.43 |
  | `s15n01_w` | Water `NO-L0 rc4.2 B2-R q2d1 H2=16` | **31.16 / 31.21** | **3.127** | **6.944** | 4.71 / 4.72 |
  | `s10n02_w` | Water `1L rc3.8+dir B2-P q2d1` (anchor) | **29.62 / 29.65** | **3.260** | **7.535** | 2.73 / 2.73 |

- **Key takeaways & V16 roadmap**:
  1. **`A3 TL_ONLY + Cv=1` delivers verified Pareto wins across the SrTiO3 board**: `s14n13_r2` (`37.43 @ 0.920 ns` B200, NEW fastest in-bar), `s14n12_r2` (`10.44 / 7.39 @ 2.140 ns` B200 / `5.006 ns` A100-40GB, `-0.184 ns` faster than `s12b10` on the same GPU!), and `s14n11_r2` (`10.23 / 7.22 @ 2.167 ns` B200 / `5.061 ns` A100-40GB).
  2. **`B2-R` v1 profiling pinpoints a massive `~0.55 ns` B200 / `~1.1 ns` A100 speedup**: On Water `s15n25_w` (`31.48 meV/A`, ZERO L0, `rc1=3.3`), L1 takes ONLY **`0.977 ns` B200 / `2.19 ns` A100**, while `b2r_fwd` (`1.011 / 2.17 ns`) is `1.50x` slower than `b2p` (`0.673 / 1.45 ns`) and even slower than `b2r_bwd` (`0.759 / 1.77 ns`) despite doing zero derivatives or forces! Root cause: the `H=32, H2=16` MLP epilogue forces `5 blk/SM` and heavy smem/register pressure inside the 68-edge loop, plus `send_q + send_vz` does 2 random neighbor fetches vs `b2p16`'s single `uint4`. Splitting the `0.04 ns` per-atom MLP out + single-`uint4` `b2r16` gather targets **`s15n25_w` `31.48 @ ~2.1 ns` B200 / `~4.8 ns` A100** (and fixing `HFMA2=0` cuts `s15n25_w` `dg=2` parity `6.25 -> 3.35 meV/A`!).
  3. **`--l0-vec 1` (`A1 Form (b)`) beats `--l0-quad 1` on BOTH accuracy AND engine cost**: `--l0-quad 1` added `+0.37 ns` B200 / `+0.86–0.94 ns` A100 in `k0b` (`s15n16_r2` `9.38 @ 2.685`), whereas **`--l0-vec 1`** (`s15n17_r2`: **`8.42 / 5.76 meV/A`** at `3.5/3.3/4.0`; `s15n20_r2`: **pure 1L `L=1` `25.78 / 20.28 meV/A`**; `s15n19_r2`: **pure 1L `L=2` `18.21 / 14.27 meV/A`**; `s15n05_w`: **`31.80` Water**) reuses existing `k0`/`k0b` (`0.256 ns`, ZERO quad `k0b` tax!) and commutes CG recoupling inside the short `e1` edge sum (only 48 halfs/atom for `L=2`, 16 halfs for `L=1`)!
  4. Verified V15 Pareto figure: [pareto_3dec_m.png](file:///d:/Margraf/LoupMD-fasttiers/plans/figs/pareto_3dec_m.png).
