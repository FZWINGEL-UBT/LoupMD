# Loup-T: model and training equations (spec for the native trainer)

Companion to `plans/fast-student-redesign.md` (sections 4 and 5). Written 30 November 2026. This file defines the
model exactly as `src/train/loupt/` trains it; the engine kernels (phase 3) must compute the same function.

## 1. Geometry

- Species index `z_i` in `0..S-1`; edges `e = (i <- j)` for every ordered pair with `r_e < r_c` (full list, both
  directions), `vec_e = x_i - x_j + shift_e` (FastLR-SK's convention: `vec = pos[rcv] - pos[snd] + shifts`),
  `r_e = |vec_e|`, `u_e = vec_e / r_e`.
- Radial basis (FastLR-SK's `_chebyshev`): `t = r / r_c`, envelope `env(t) = 1 - 21 t^5 + 35 t^6 - 15 t^7`,
  warp `w(t) = (1 + a) t / (1 + a t)` (a = `radial_warp`), `x = 2 w - 1`, `phi_n(r) = T_n(x) env(t)`,
  `n = 0..n_b-1` (Chebyshev polynomials). All `|phi_n| <= 1`.
- Spherical harmonics `Y_lm(u)` of `analytical_sh_list` (`fast_lrsk.py` 35): component-normalised, l = 1 is
  `sqrt(3) (x, y, z)`, l = 2 and 3 as there; `(L + 1)^2` components, `lm` flat.
- Edge basis `b_e[lm, n] = Y_lm(u_e) phi_n(r_e)`.

## 2. Layer 1

```
G_i[lm, s, n]   = sum_{e=(i<-j), z_j = s} b_e[lm, n]                     geometry only: cached per training frame
A_i^l[m, c]     = sum_{s, n} G_i[l m, s, n] C1_l[z_i, s, n, c]           c = 0..C-1, per l
q_i             = sum_{l, m, c} (A_i^l[m, c])^2 / D_A,  D_A = (L+1)^2 C
f_i             = (a0 / sigma0) (1 + q_i / (sigma0^2 kappa^2))^(-1/2)    soft norm (FastLR-SK), sigma0 calibrated
Ah_i^l          = f_i A_i^l
P_i^l = Ah_i^l U_l^T,  Q_i^l = Ah_i^l V_l^T                               U_l, V_l: [K2, C], l = 1..L
d_i^l[k]        = sum_m P_i^l[m, k] Q_i^l[m, k]                          nu2, projected (FACTO eq. 6)
nu3 (option, L >= 2), with Cartesian forms p = Y1-components, M(q) = the symmetric traceless matrix of
  `_l2_matvec` (orthonormal: sum_m q_m q'_m = tr(M M')):
  t112_i[k]     = p(P1)^T M(R2) p(Q1)        projections P1, Q1 of Ah^1, R2 of Ah^2 (each [K3, C])
  t222_i[k]     = tr(M(P2) M(Q2) M(R2))      projections of Ah^2
x_i             = ([Ah_i^0[0, :], d_i^1..L, t_i] - mu) / std              mu, std calibrated at init, fixed
h_i             = SiLU(W1 x_i + alpha[z_i])                               W1: [H, D_in]
E1_i            = scale * <u[z_i], h_i>                                   scale = train force RMS (FastLR-SK)
```

## 3. Layer 2 (variants)

- **none**: `E_ml_i = E1_i`.
- **B2-S** (scalar messages):
  ```
  xm_j        = Wx h_j + bx[z_j]                                   C_m channels
  G2_i[n, k]  = sum_{e=(i<-j)} phi_n(r_e) xm_j[k]                  edge pass, theta-dependent
  m_i[k]      = sum_n W2[n, k] G2_i[n, k]                          radial filter per channel
  h2_i        = SiLU(W3 [h_i, m_i] + alpha2[z_i])                  H2 hidden
  E2_i        = scale * <u2[z_i], h2_i>
  ```
- **B2-E** (equivariant aggregation of scalar senders, Loup-S layer 1):
  ```
  G2_i[lm, n, k] = sum_e Y_lm(u_e) phi_n(r_e) xm_j[k]
  A2_i^l[m, c]   = sum_{n, k} G2_i[l m, n, k] C2_l[n, k, c]        C2 channels
  s2_i           = A2_i^0[0, :]
  d2_i^l[k]      = sum_m (A2_i^l U2_l^T)[m, k] (Ah_i^l V2_l^T)[m, k]    cross terms with layer 1, l = 1..L
  h2_i           = SiLU(W3 [h_i, s2_i, d2_i] + alpha2[z_i]);  E2_i = scale * <u2[z_i], h2_i>
  ```
- **B2-Q**: FastLR-SK's LR-SK block (charges, dipoles, pair energy, field) on the shared cutoff; trained by the
  existing `src/train/lrsk/` kernels (with `r_max2 = r_max`: the WS student of `fast-tiers.md`), not re-derived here.

## 4. Energy, forces, stress

```
E_i   = sw_i E_ml_i + Ezbl_i + e0[z_i]       sw_i, Ezbl_i: FastLR-SK's ZBL switch (geometry only)
g_e   = dE / dvec_e,   F_j += g_e, F_i -= g_e (j = sender),   Vir = sum_e sym(vec_e (x) g_e),   stress = Vir / V
```

## 5. Loss gradient by reverse over forward

The loss `l(E_g, F, Vir_g, E_i^node)` (FastLR-SK's `k_loss_ef_s`, node energy and molecular terms) gives
`c_g = dl/dE_g`, `c_i = dl/dE_i^node`, `v_a = dl/dF_a`, `eps_g = sym(dl/dVir_g)`. Then

```
dl/dtheta = d/dtheta Psi,   Psi = sum_i alpha_i E_ml_i + beta_i Edot_ml_i    (c, v, eps held fixed)
w_e       = (v_j - v_i) + eps_g vec_e                                       perturbation of vec_e
swdot_i   = sum_{zbl e of i} (dsw_i / dvec_e) . w_e
alpha_i   = (c_g + c_i) sw_i + swdot_i,   beta_i = sw_i
Edot_ml_i = directional derivative of E_ml_i along vec_e -> vec_e + w_e      (tangent / forward mode)
```

because `sum_a v_a . F_a + eps : Vir = sum_e g_e . w_e`. Layer 1's tangent input is
`Gdot_i = sum_e (db_e / dvec_e) w_e` (an edge pass with `G`'s geometry); everything after it is per atom.

Per training step: (1) forward, (2) reverse for `dE/dG` and the force edge pass, (3) loss, (4) tangent edge pass,
(5) per-atom tangent forward, (6) reverse of `Psi` through the per-atom maps (and layer 2's edge passes) to the
parameters. Every linear map acts on the stacked rows `[x; xdot]` (one GEMM for both); weight gradients are
`Wbar = [ybar; ydotbar]^T [x; xdot]`; biases see the primal rows only. Element-wise rules:

| op | tangent | reverse (bars of primal and tangent outputs `yb`, `ydb`) |
| --- | --- | --- |
| `y = s(x)` | `yd = s'(x) xd` | `xb = s'(x) yb + s''(x) xd ydb`, `xdb = s'(x) ydb` |
| `d = sum_m p q` | `dd = sum_m (pd q + p qd)` | `pb = db q + ddb qd`, `qb = db p + ddb pd`, `pdb = ddb q`, `qdb = ddb p` |
| `Ah = f(q) A` | `Ahd = f'(q) qd A + f Ad` | through `f'`, `f''` (closed form) |

## 6. Checks

Float64 build: forces and stress against central differences of `E` (positions, strain), `dl/dtheta` against
central differences of `l` for every parameter block; float32 against float64 on the same weights.
