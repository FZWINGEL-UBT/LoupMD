# Loup-T: Live Mathematical, Architecture, Precision & Engine Specification

This document is the canonical live specification for `Loup-T` as implemented in `src/train/loupt/` (native CUDA C++ trainer and inference engines `LOUPT_WS` and `V16`). Every engine kernel must compute the same conservative energy function $E(\mathbf{x})$ defined here, with exact forces $\mathbf{F} = -\nabla_{\mathbf{x}} E$ and exact virial/stress.

---

## 1. Geometry, Radial & Angular Bases

- **Species & Edges:** Species index $z_i \in \{0, \dots, S-1\}$. Ordered edges $e = (i \leftarrow j)$ for every pair with $r_e < r_c$ (full neighbor list, both directions):
  $$\mathbf{v}_e = \mathbf{x}_i - \mathbf{x}_j + \mathbf{s}_e, \qquad r_e = \|\mathbf{v}_e\|, \qquad \mathbf{u}_e = \mathbf{v}_e / r_e.$$
- **Standard Radial Basis (`--basis-r2 0`, required for Water):**
  Let $t = r / r_c$, $C^3$ envelope $\mathrm{env}(t) = 1 - 21 t^5 + 35 t^6 - 15 t^7$, rational warp $w(t) = \frac{(1 + a) t}{1 + a t}$ (`--warp a`, default `a = 2.0` for Water to resolve the 0.96 Å O–H bond), $x = 2w - 1$:
  $$\phi_n(r) = T_n(x)\,\mathrm{env}(t), \qquad n = 0 \dots n_b - 1, \quad |\phi_n| \le 1$$
  where $T_n$ are Chebyshev polynomials.
- **Zero-`rsqrtf` $r^2$ Solid-Harmonic Basis (`--basis-r2 1`, default for SrTiO₃):**
  Uses $s = (r/r_c)^2$, Chebyshev polynomials in $s$ with smooth $s$-envelope, and unnormalized solid harmonics $r^\ell Y_{\ell m}(\mathbf{u})$ (no `rsqrtf` in geometry evaluation). Wins on SrTiO₃ speed and FP16 parity; hurts Water by `+1.5–3.0 meV/Å` by compressing the short O–H bond.
- **Flat-Top $C^2$ Switch (`--ron`, `--ron2`):**
  Optional per-hop flat-top switch $1 - 10 u^3 + 15 u^4 - 6 u^5$ for $u = \mathrm{clamp}\!\left(\frac{r - r_{\text{on}}}{r_c - r_{\text{on}}}, 0, 1\right)$ (adopted for short Layer-2 cutoffs `--rc2 < rc` with `--ron2`).
- **Low-Rank Learned Radial Basis (`--rad-rank R`):**
  Contracts $n_b$ raw basis functions (e.g., `--nb 12`) through a learned per-species-pair linear map to $R$ channels (e.g., `R = 4`). In `LOUPT_WS`, the contracted radial functions and their derivatives are **folded at load time into cubic Hermite spline tables** (`NI = 128` intervals in $u = r^2$ or rational-$d^2$), giving higher radial resolution at zero runtime cost.
- **Spherical Harmonics $Y_{\ell m}(\mathbf{u})$:**
  Component-normalized real harmonics (`analytical_sh_list`), e.g. $\ell = 1$ is $\sqrt{3}(x, y, z)$, total $(\ell_{\max} + 1)^2$ components flattened over `lm`. In engine kernels, computed as homogeneous polynomials with $\nabla Y = (\nabla P - \ell Y \mathbf{u}) / r$ and Euler's theorem for contraction.
- **Edge Basis:** $b_e[lm, n] = Y_{lm}(\mathbf{u}_e)\,\phi_n(r_e)$.
- **Pair Tail (`--tail-rc RT --tail-k K`):**
  Learned two-body radial energy per unordered species pair out to $R_T$ (typically 4.5–6.5 Å): $K$ Chebyshev polynomials times $(1 - (r/R_T)^2)^3$, linear in its weights. Evaluated in the engine via tabulated cubic Hermite splines in $u = r^2$ (no `sqrt`), and **fused into `B2-P`/`B2-R`** (`FUSE_TAIL`) at zero extra pass when `tail_rc == rc2`.

---

## 2. Layer 0 (Sender Environment Summaries)

Layer 0 precomputes compact environment summaries for each sender atom $j$ within radius `--r0` (optionally two-radius `--r0-short` folded into the same spline table at zero runtime cost), before Layer 1:

- **Compressed Scalar Columns (`--l0 nb0 --r0 r0 --l0-c c0`):**
  Per-sender linear radial sums over $j$'s neighbors $k$ inside $r_0$ (per neighbor species $z_k$ and radial $n_0 \in [0, n_{b0})$), compressed by a learned matrix $W_{l0}$ ($c_0 \times F_q$) into $c_0$ sender scalars $s_j = W_{l0} w_j$. These $c_0$ columns append to the species blocks of Layer 1's $G_i$, giving $(S + c_0) \times n_b$ columns per `lm`.
- **Species-Mixed Layer 0 (`--l0-cs 1`):**
  Folds the sender species one-hot vector into Layer 0's mixing instead of allocating separate species blocks in $G_i$. Thus $G_i$ has $c_0 \times n_b$ columns regardless of species count $S$ (standard layout for 4-species Salt/Metal: `--l0-cs 1 --l0-c 2 --nb 8` = 16 columns).
- **Directional Dipole & Quadrupole Columns (`--l0-dir 1`, `--l0-quad 1`, Form (a)):**
  Builds sender dipole $\mathbf{p}_j = \sum_k \rho_1(r_{jk}, z_j, z_k)\,\mathbf{u}_{jk}$ (3 components) and/or traceless symmetric quadrupole $\mathbf{Q}_j = \sum_k \rho_2(r_{jk}, z_j, z_k)\,\mathbf{Y}_2(\mathbf{u}_{jk})$ (5 components), contracted onto the outgoing Layer-1 edge $e = (i \leftarrow j)$ as scalar edge columns:
  $$\tau_e = \mathbf{p}_j \cdot \mathbf{u}_e \quad (\text{odd}), \qquad q_e = \sum_{m} Q_{j,m}\,Y_{2m}(\mathbf{u}_e) \quad (\text{even}).$$
  `--l0-quad 1` (paired with `--l0-dir 1`, zero `l0vec`) supplies $\ell=2$ geometry to `L=1` (`K3=0`) and `L=2 DIET` models (`-3.6` to `-6.4 meV/Å` on STO).
- **Vector Sender Columns (`--l0-vec`, Form (b)) & Sweep B (`--l0-sweepb`, `--r0b`):**
  Passes $\mathbf{p}_j$'s 3 Cartesian components directly as sender columns into Layer 1 and recouples them on the receiver via constant Clebsch-Gordan rows folded into $C_1$. Optional two-stage Layer 0+ (`--l0-sweepb`, `--r0b`) adds a nonlinear scalar code MLP (`--l0-mlp`, `--l0-mlp-c`) before code-weighted Cartesian moments (trainer-verified for pure-1L ultra-accuracy, slower than 2L in whole-MD).

---

## 3. Layer 1 (Equivariant Atomic Density & Invariants)

```
G_i[lm, g, n]   = sum_{e=(i<-j)} b_e[lm, n] * sender_col_e[g]            g covers species one-hot + Layer-0 cols
A_i^l[m, c]     = sum_{g, n} G_i[l m, g, n] C1_l[z_i, g, n, c]           c = 0..C-1, per l = 0..lmax
```

- **Soft Norm (`--softnorm 0|1`):**
  When `--softnorm 1`: $q_i = \frac{1}{D_A} \sum_{l,m,c} (A_i^l[m,c])^2$ ($D_A = (\ell_{\max}+1)^2 C$), $f_i = \frac{a_0}{\sigma_0}(1 + q_i / (\sigma_0^2 \kappa^2))^{-1/2}$, $\hat{A}_i^l = f_i A_i^l$.
  **Production default is `--softnorm 0`** ($\hat{A}_i^l = A_i^l$), which loses no accuracy, allows `--q16`, and enables folding projection matrices $U_l, V_l$ directly into $C_{1,l}$ (`C1F_l[z] = C1_l[z] Wp_l^T`).
- **Equivariant Gate (`--l1-eqgate 1`):** Optional per-atom scalar gate modulating $\hat{A}_i^{\ell \ge 1}$ channels from $\hat{A}_i^0$ invariants (supported in `LOUPT_WS` via TC gate GEMM).
- **Per-Species $\ell_{\max}=1$ Mask (`--l1-lmax1-z Z`):** Zeroes $\ell \ge 2$ Layer-1 features for specified atomic numbers (e.g. Sr `Z=38` in `B2-R` STO, verified $\le +0.23\text{ meV/\AA}$).
- **Two-Body Power Spectrum ($\nu_2$) & Full Gram (`--l1-gram 1`):**
  - Default (`--l1-gram 0`): $P_i^l = \hat{A}_i^l U_l^T$, $Q_i^l = \hat{A}_i^l V_l^T$ ($U_l, V_l \in \mathbb{R}^{K_2 \times C}$, $l = 1 \dots \ell_{\max}$),
    $$d_i^l[k] = \sum_m P_i^l[m, k]\,Q_i^l[m, k] \qquad (\text{FACTO eq. 6}).$$
  - Full symmetric Gram (`--l1-gram 1`): Uses $K_2$ projections $P_i^l$ and forms all $K_2(K_2+1)/2$ upper-triangular inner products $d_i^l[a,b] = \sum_m P_i^l[m,a] P_i^l[m,b]$ ($a \le b$), giving a consistent `-0.2` to `-0.3 meV/Å` gain.
- **Three-Body Invariants ($\nu_3$, `--K3`, `--k3-paths`, `--k3g`):**
  - Cartesian $\ell \le 2$ (`--k3-paths`): With $\mathbf{p} = Y_1$-components and $M(\mathbf{q})$ the orthonormal symmetric traceless $3\times 3$ matrix of `_l2_matvec` ($\sum_m q_m q'_m = \mathrm{tr}(M M')$):
    $$t_{112,i}[k] = \mathbf{p}(P_1)^T M(R_2)\,\mathbf{p}(Q_1), \qquad t_{222,i}[k] = \mathrm{tr}(M(P_2) M(Q_2) M(R_2)).$$
    `--k3-paths 1` uses $t_{112}$ only; **`--k3-paths 3` (adopted)** uses $t_{112}$ + $\mathrm{tr}(M(a)^3)$ (shared projection in all 3 slots); `--k3-paths 4` adds $\mathbf{p}^T M(a)^2 \mathbf{p}$ (no gain).
  - **Gaunt Triples (`--k3g`):** $t_k = \sum G(\ell_1 a, \ell_2 b, \ell_3 c)\,P_a Q_b R_c$ using the Gaunt table of the trainer's harmonics for $\ell_{\max} \ge 3$: `(1,2,3)`, `(2,3,3)` at $\ell_{\max}=3$; plus `(1,3,4)`, `(2,2,4)`, `(3,3,4)`, `(2,4,4)`, `(4,4,4)` at $\ell_{\max}=4$. Aliased slots (`/ppp`, `/ppq`) reuse $\nu_2$'s $P/Q$ columns (`A2` = `123:8/ppp,233:8/ppq`).
- **Layer-1 Readout:**
  ```
  x_i   = ([Ah_i^0[0, :], d_i^1..lmax, t_i] - mu) / std       mu, std calibrated at init, fixed
  h_i   = SiLU(W1 x_i + alpha[z_i])                            W1: [H, D_in]
  E1_i  = scale * <u[z_i], h_i>                                scale = train force RMS
  ```

---

## 4. Layer 2 Variants (`--layer2`)

| Flag | Variant | Equations & Production Role |
|---|---|---|
| `none` | One-layer | $E_{\text{ml},i} = E_{1,i}$. Used only for ultra-fast demos or Sweep-B 1L research. |
| `S` | `B2-S` (legacy) | Scalar messages $x_{m,j} = W_x h_j + b_x[z_j]$; $m_i[k] = \sum_n W_2[n,k]\sum_e \phi_n(r_e) x_{m,j}[k]$; $h_{2,i} = \mathrm{SiLU}(W_3[h_i, m_i] + \alpha_2[z_i])$; $E_{2,i} = \mathrm{scale}\langle u_2[z_i], h_{2,i}\rangle$. Superseded by `B2-V` and `B2-R`. |
| `E` / `Q` | `B2-E` / `B2-Q` (legacy) | `B2-E`: equivariant aggregation of scalar senders (rejected on cost). `B2-Q`: FastLR-SK polarisation field on shared cutoff (rejected: no gain over field-free). |
| `V` | **`B2-V`** (STO & HEA workhorse) | Sends `Cm` scalars $x_{m,j}$ and `Cv` $\ell=1$ vectors $\mathbf{v}_j$ through 4 depthwise radial filters (`--nbv`, `--rc2`, `--ron2`): transport $g_t(r)\mathbf{v}_j$ (`Wvt`), longitudinal dipole-dipole $g_l(r)(\mathbf{v}_j\cdot\mathbf{u})\mathbf{u}$ (`Wvl`), divergence $g_d(r)(\mathbf{v}_j\cdot\mathbf{u})$ (`Wvd`), scalar-gradient $g_g(r)x_j\mathbf{u}$ (`Wvg`); contracted with receiver $\mathbf{v}_r$ into 5 $O(3)$ invariants ($\mathbf{v}_r\cdot\mathbf{d}_1$, $\mathbf{v}_r\cdot\mathbf{d}_2$, $\|\mathbf{d}_1\|^2$, $\|\mathbf{d}_2\|^2$, $\mathbf{d}_1\cdot\mathbf{d}_2$) $\to$ `H2` MLP. **Adopted minimal form (`--b2v-terms tl --Cv 1`)** keeps only `t, l` filters and `Cv=1` vector, dominating STO whole-MD. |
| `P` | **`B2-P`** (single-pass bilinear) | Receiver-owned single-pass bilinear multipole energy from learned scalar charges (`Cm`) and dipoles (`Cv`) (`q1` / `q2d1`), using LPA=8 rational-$d^2$ FP16 splines (`k_ws_b2p_lpa8_f16`, optional `FUSE_TAIL`). Fast Water `<34` option (`s12b06w`). |
| `R` | **`B2-R`** (**Schur-Polar / QMP-2H**, Water & high-acc STO champion) | Two-pass induced-field nonlinear Layer 2: Pass 1 gathers scalar potentials $\phi_i$ (`Cm`), vector fields $\mathbf{E}_i$ (`Cv`), optional traceless quadrupole fields (`--Cq 1`, `PACK40Q`/`PACK64Q`), and optional electric field gradients (`--b2r-efg 1\|2`) over `rc2` via pre-tabulated FP16 splines; atom stage forms $O(3)$ self/cross bilinears (`--b2r-x`), optional rank-3 contractions (`--b2r-t3 1`), and residual/skip projections (`--l2-rv`, `--l2-rq`, `--l2-skip`) into `H2` MLP (`H2 in {0, 8, 16, 32}`); Pass 2 computes exact symmetric-gather forces and sender adjoints. Supports species-pair splines (`--b2r-sp 0\|1\|2`, where `2` = directed $z_i \leftarrow z_j$). *Trainer option `--qk-dim` (SpeedForce QK edge gate) exists and passed gradcheck, but was dropped on accuracy.* |

### FMR-3 Extension inside `B2-R` (Banded Multipoles + Equivariant Relay)
- **Part A — Banded Channel Taper (`--b2r-rband`, `--b2r-band-w`, `--b2r-far-cm/cv/ct`, `--b2r-far-quiet-z`):**
  Applies a $C^2$ quintic Hermite taper ($1 \to 0$ across $[r_{\text{band}} - w, r_{\text{band}}]$) pre-baked into the cubic-Hermite LUTs (zero runtime ops) to drop heavy channels beyond $r_{\text{band}}$, leaving a narrow far packet (8 B scalar or 20 B `PACK20`) out to `rc2`. `LOUPT_WS_B2R_BAND_SPLIT=1` executes Launch 1 (dropped channels on short `il1`) + Launch 2 (narrow far packet on `il2`).
- **Part B — Equivariant Multipole Relay (`--b2r-iter 2`):**
  Performs a second damped $O(3)$-equivariant induced-polarization pass over kept channels (`tanh` scalar relay + $\mathbf{E}/\sqrt{1+\|\mathbf{E}\|^2}$ vector relay) feeding back into `rphi, rE` (11–14 Å cooperative receptive field). Implemented in both trainer and `LOUPT_WS` (zero-spill, 5 relay helper kernels). Wins strongly on STO and Molten Salt; killed on Water.

---

## 5. Energy, Forces & Stress

```
E_i   = sw_i * E_ml_i + Ezbl_i + e0[z_i]       sw_i, Ezbl_i: FastLR-SK's ZBL switch (geometry only)
g_e   = dE / dvec_e,   F_j += g_e,  F_i -= g_e (j = sender)
Vir   = sum_e sym(vec_e (x) g_e),   stress = Vir / V
```

After FP16 weight rounding (`--round16` / `--q16`), per-species energy offsets `e0[z_i]` are refitted on the training frames (reducing rounded energy offset error from `1.0–2.2` to `0.03–0.2 meV/atom`).

---

## 6. Loss Gradient by Reverse Over Forward (Exact Trainer Equations)

The loss $l(E_g, F, \mathrm{Vir}_g, E_i^{\text{node}})$ (FastLR-SK's `k_loss_ef_s`, node energy and molecular terms) gives $c_g = \partial l / \partial E_g$, $c_i = \partial l / \partial E_i^{\text{node}}$, $v_a = \partial l / \partial F_a$, $\varepsilon_g = \mathrm{sym}(\partial l / \partial \mathrm{Vir}_g)$. Then:

```
dl/dtheta = d/dtheta Psi,   Psi = sum_i alpha_i E_ml_i + beta_i Edot_ml_i    (c, v, eps held fixed)
w_e       = (v_j - v_i) + eps_g vec_e                                       perturbation of vec_e
swdot_i   = sum_{zbl e of i} (dsw_i / dvec_e) . w_e
alpha_i   = (c_g + c_i) sw_i + swdot_i,   beta_i = sw_i
Edot_ml_i = directional derivative of E_ml_i along vec_e -> vec_e + w_e      (tangent / forward mode)
```

because $\sum_a v_a \cdot F_a + \varepsilon : \mathrm{Vir} = \sum_e g_e \cdot w_e$. Layer 1's tangent input is $\dot{G}_i = \sum_e (\partial b_e / \partial \mathbf{v}_e)\,w_e$ (an edge pass with $G$'s geometry); everything after it is per atom.

Per training step:
1. Forward pass.
2. Reverse pass for $\partial E / \partial G$ and the force edge pass.
3. Loss evaluation ($c_g, c_i, v_a, \varepsilon_g$).
4. Tangent edge pass ($\dot{G}_i$).
5. Per-atom tangent forward pass ($\dot{E}_{\text{ml},i}$).
6. Reverse of $\Psi$ through the per-atom maps (and Layer 2's / Layer 0's edge passes) to all parameters $\theta$.

Every linear map acts on the stacked rows `[x; xdot]` (one GEMM for both); weight gradients are $\bar{W} = [\bar{y}; \bar{\dot{y}}]^T [x; \dot{x}]$; biases see the primal rows only. Element-wise tangent and reverse-over-forward rules (for bars of primal and tangent outputs `yb`, `ydb`):

| Op | Tangent | Reverse (`xb`, `xdb`) |
|---|---|---|
| `y = s(x)` | `yd = s'(x) xd` | `xb = s'(x) yb + s''(x) xd ydb`, `xdb = s'(x) ydb` |
| `d = sum_m p q` | `dd = sum_m (pd q + p qd)` | `pb = db q + ddb qd`, `qb = db p + ddb pd`, `pdb = ddb q`, `qdb = ddb p` |
| `Ah = f(q) A` | `Ahd = f'(q) qd A + f Ad` | through `f'`, `f''` (closed form) |

---

## 7. Verification & Gradcheck Rules

Every new architecture op or engine kernel must pass all four gates before promotion:
1. **Float64 Gradcheck (`--gradcheck`):** Forces and stress against central finite differences of $E$ (positions, strain); $\partial l / \partial \theta$ against central finite differences of $l$ for **every** parameter block (relative error $\le 10^{-6}\text{--}10^{-5}$); $O(3)$ rotation invariance ($|\Delta E|, |\Delta F| \le 10^{-11}$). Float32 build checked against float64 on identical weights.
2. **Engine Parity (`DG=0/1/2`):** Measured on **trained checkpoints** (never random weights alone) against the exact FP32 trainer (`< 1.2 meV/Å` at `DG=0`).
3. **Memory & Race Hygiene:** `compute-sanitizer --tool memcheck` (CUDA graph on, `0` errors) and `--tool racecheck` (graph off, `0` shared-memory hazards), plus `ptxas -v` register/spill audit.
4. **Conservative NVE Gate:** 10 ps FP64 Velocity-Verlet NVE drift $|\Delta E| \le 0.01\text{--}0.05\text{ meV/atom}$ (`DG=1` required for `lmax=1`).

---

## 8. Precision Contract (`PE` / `PD` / `DG` / `--q16`)

- **Split-FP16 Tensor Core Contract:**
  - `PE` (edge-product) / `PD` (dense-product) precision: **3** = `HH + LH + HL` (~22-bit mantissa), **2** = `HH + LH` (exact when weights are FP16), **1** = single binary16 (`a16`).
  - **Why plain binary16 (`a16` / `PD 1`) is rejected:** On trained checkpoints, plain binary16 adds `+2.6–2.9 meV/Å` in quadrature (`7.3–9.7 meV/Å` engine-vs-trainer error) and fails conservative energy checks. Random-weight benches understate trained-weight error by `2–8×`.
  - **Production policy:** Train finalists with **`--q16 0`** (straight-through FP16 weights, FP32 master weights, plus post-rounding `e0` refit) so `PD 2` (`HH + LH`) is exact on weights (`0.01–0.10 meV/Å` with `G` hi+lo; `~0.4–1.4 meV/Å` with rounded single-half `G`).
- **`LOUPT_WS` `DG` Precision Rule (`LOUPT_WS_DG`):**
  - `DG=0`: Full FP32 `dG` reference (`0.15–0.50 meV/Å` parity).
  - `DG=1`: Mandatory for **`lmax=1`** models to keep 10 ps NVE tight (`+0.060` vs `+0.365 meV/at` leak at `DG=2` on `s32w02w`).
  - `DG=2`: Production default for **`lmax=2`** models (`|dE| <= 0.01–0.03 meV/at` over 10 ps NVE).
- **Splines & `HFMA2`:**
  - Pre-differentiated FP16 cubic Hermite splines in $u = r^2$ or rational-$d^2$ (`NI = 128`) keep parity within `< 0.02 meV/Å` of FP32 tables.
  - `k_ws_l1_bwd_l2<USE_HFMA2>` uses exact power-of-2 `0.0625f` headroom scaling to prevent FP16 overflow on warped Water Chebyshev derivatives.

---

## 9. Inference Engines Summary (`LOUPT_WS` & `V16`)

### `LOUPT_WS` (Production Zero-Atomic Engine: `loupt_ws.cuh`, `loupt_ws_tc.cuh`, `loupt_ws_md.cuh`, `loupt_ws_part.cu`)
- **Zero-Atomic Symmetric-Gather Design:** Atoms are species-sorted and padded to 128-thread blocks (uniform species per block, zero warp divergence). Every backward pass (`L1`, `B2-V`/`A3`, `B2-P`, `B2-R`, `L0`/`k0b`, `FMR-3`) visits edges symmetrically from both endpoints, eliminating **all** `atomicAdd` instructions in the force pass.
- **Hybrid Neighbor Lists & 3-Tier MD Builder:**
  - Short-range `L1` / `B2-V` use coalesced `float4` warp-striped lists; long-range `L0`, `tail`, `B2-P`, and `B2-R` use zero-padding 4 B/edge CSR with `LPA=8` and `__shared__` FP16 Hermite splines.
  - **3-tier neighbor lists:** Rare outer bin rebuild (`r_outer / 2.0` fine bins, 8-bin-in-flight builder) $\to$ frequent inner distance filters (`32` lanes/atom, coalesced 128 B smem flushes) building tight per-layer lists (`L2` and `L1`).
  - **`PART_L2`:** Templated Front-Live / Back-Skin L2 CSR cuts Water L2 skin tax by `-29` to `-40%`.
  - **Whole-MD Graph & Fused Verlet:** Single GPU-resident CUDA Conditional Graph (`WHILE` + `IF(rebuild)` + `IF(force)`) with Velocity-Verlet kick+drift+skin-check fused into the final zero-atomic backward kernel (`V25-MD2b` / `V33-MD2`).
- **Load-Time Autotuning & Build:** `LOUPT_WS_AUTOTUNE=1` (`U7`) micro-benchmarks arch-dependent kernel toggles (`B2R_H2`, `B2RG_LDG`, `FUSE_DG`, `HFMA2`, etc.) at model load and selects the fastest exact variant. `LOUPT_WS_SPLIT` builds across 7 parallel `.cu` units (`build.sh ws`, `~52 s` clean).
- *See [gpu-kernel-playbook.md](gpu-kernel-playbook.md) for full hardware roofline, occupancy, and cross-GPU (`sm_80`/`89`/`100`/`120`) tuning rules.*

### Legacy `V16` Engine (`loupt_tc_v16.cuh`, `loupt_tc_v16_l2*.cuh`)
- Warp-per-16-atom-tile `mma.sync.m16n8k16` kernels (`k0`, `k1`, `k2h`, `k2bp`, `k3` with lane-per-edge `SB` FP32 backward, `k0b`, `k_v16_tail_tab`).
- Superseded by `LOUPT_WS` for all 2–3 species SrTiO₃ and Water shapes; still used for 4-species Molten Salt and Metal HEA (`--l0-cs 1 --l0-c 2 --nb 8`, `lmax=3`) until those shapes are ported to `LOUPT_WS`.

*Related live docs:* [frontier.md](frontier.md) · [gpu-kernel-playbook.md](gpu-kernel-playbook.md) · [training-and-optimizers.md](training-and-optimizers.md) · [negative-results.md](negative-results.md) · [backlog.md](backlog.md)
