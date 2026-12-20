# Loup-F4 — Cavity contract (Release 1: architecture and preregistration)

**Status:** Release 1 freezes the mathematical architecture, the factorial
arms, and the falsification gates below. **Code is unchanged by this
release.** Nothing in this document is a measured result for F4: every
F4 number stated as a target is a preregistered objective, not evidence.

**Claim-status legend.** *Proposal* = equation/design choice in Cavity
v2/v3. *Measured anchor* = existing signed receipt cited by path/line.
*Resolved choice* = frozen for Release 1 implementations.

## 1. Scope, units, exclusions

- Conservative interatomic potential: total energy is a sum of
  method-conditioned atomic energies plus a fixed short-range physical
  core; forces and virial/stress are exact analytical derivatives
  ($F=-\nabla E$). No direct-force path, no global composition
  dependence (two infinitely separated systems must not couple).
- Units: lengths Å; energies meV/atom; forces and force RMSE
  meV/Å; stress meV/Å³; dimensionless internal features unless stated.
- **No explicit triplets.** All three-body-and-higher angular content
  enters through factorized angular moments (addition theorem), never
  an enumerated neighbor-pair/triplet list. The only place explicit
  triplets appear is the independent FP64 reference used to *verify*
  the factorization (Gate 1).
- Excluded from Release 1 claims: author-official status for any
  reconstruction; training-speed claims; MD-throughput claims;
  production/scaling/promotion decisions (require Gates 2–4 below).

## 2. Reference point and preregistered objectives

Screen protocol (frozen): established 16,384-structure fitting
experiment, 4,096 optimizer updates, 3 seeds, internal holdout.

| Model | Holdout force RMSE, meV/Å | Source |
|---|---:|---|
| V44 | 371.42 | Cavity v2 Gate 2 table |
| MIRAP-S | 323.31 | Cavity v2 Gate 2 table |
| MIRAP-M | 299.56 | Cavity v2 Gate 2 table |
| FACTO-S reconstruction, recipe C | **262.16** | measured anchor: `docs/loup_f3r/CEILING_SCORE.md:351` (F-C holdout 262.16/155.14 RMSE/MAE, vs M 299.56) |
| **F4 preregistered objective** | **< 245** | this contract (primary Gate-2 objective) |

FACTO-S under recipe P scored 247.95 meV/Å on the same screen; that is
a different training recipe and is **not** the Gate-2 comparator
(`docs/loup_f3r/CEILING_SCORE.md:351-352`).

Evaluation separation (frozen):

- **Gate 2 (screen):** internal holdout only; decides advancement.
- **Gate 3 (full):** strongest arms advance to the established
  4.68M-structure, 24-epoch protocol (3 seeds, 98,304 updates,
  matched ordering). Development panels are previously used;
  **independent (locked) panels remain untouched** and are scored at
  most once, after arm selection is frozen, if ever authorized.
  No arm is selected by locked data; no candidate is eliminated on a
  512-update screen (rankings have reversed at longer exposure).
- **Speed:** target <100 ns/atom-step on A100 is **unmeasured** for
  F4. Any future claim must use the whole-step protocol of the
  measured 111.36 anchor (A100-SXM4-40GB, 5,000-atom STO, 1 fs Verlet,
  fresh process/cache, skin/rebuild/integration/output included,
  setup excluded): `D:/Margraf/LoupMD-loup-f/docs/loup_f/TRAINING_THROUGHPUT.md:53,98-108`.
- **Physics:** absolute 0.02 meV/atom excursion gate, undamped
  1 fs × 10 ps, every-step recording (sparse sampling misses
  crossings; cf. `OPTIMISATION_LEDGER.md:1932-1935`). F4 target is
  6/6 small-cell passes; FACTO-S reconstruction achieved 1/6.

Program-level stretch targets from Cavity v3 (general 150 / rare 215 /
low 65 meV/Å full-recipe DEV RMSE) are **not** Gate-2 criteria and
must not be reported as screen results.

## 3. Default architecture (Cavity v3): factorized chemical contrast

### 3.1 Shared environment accumulation (resolved choice)

- Environment radius **6.0 Å**, contextual interaction radius
  **4.2 Å** (both Cavity versions agree).
- Per atom $i$ and chemical bank $h$, accumulate angular moments
  $$M_{i,h,\ell}=\sum_f w_h(f)\,Y_\ell(\hat r_f)\otimes[1,\;y_f,\;\|y_f\|^2]$$
  over the 6 Å neighborhood, by the spherical-harmonic addition
  theorem. No neighbor-pair list is formed; cost is linear in
  directed edges at fixed channel counts.
- Element embedding 48 learned dimensions + elemental priors; radial
  representation 24 spline controls; raw local chemical channels 8;
  conditional chemical channels 4 even + 4 odd; local angular
  resolution through degree 4; two spatial stages; local and final
  nonlinear widths 128; transmitted angular state 1 vector + 1 STF
  tensor; directed chemical packet 8 scalars.

### 3.2 Even/odd angular banks (no triplets)

For query bond $e=i\!\to\! j$ and candidate neighbor $f=i\!\to\! k$,
with $t=\cos\theta_{jik}$:

- **Bank E (degrees 0, 2):** $A_E(t)=\tfrac12\bigl(1+\gamma_e P_2(t)\bigr)$,
  $\gamma_e$ bounded learned. Symmetric under reversal; distinguishes
  axial from transverse coordination. Accumulated size:
  6 angular × 6 chemical = 36 scalars/atom.
- **Bank O (degrees 0, 1, 3):** $A_O(t)=\tfrac12\bigl(1+\alpha_e t+(1-\alpha_e)t^3\bigr)$,
  $0.25\le\alpha_e\le0.75$ (strictly monotonic, nonnegative). Contains
  the degree-3 term that resolves alternating-cube chemical patterns
  invisible through degree 2. Accumulated size:
  11 angular × 6 chemical = 66 scalars/atom.
- Independent raw chemical moments: 72 scalars/atom. Degree-4
  geometric field: 9 scalars/atom. Total accumulated: **183
  scalars/atom** (proposal accounting; not a runtime claim).

Compatibility weight per bank:
$K^{(h)}_{ef}=w_h(Z_i,Z_k,r_{ik})\,A_h(Z_i,Z_j,r_{ij},\cos\theta_{jik})$.

### 3.3 Leave-one-out chemical contrast — exact self-cancellation

With $D^{(h)}_e=\sum_{f\ne e}K^{(h)}_{ef}$ over the 4.2 Å contextual
set for bond $e$:

$$J^{(h)}_e=\frac{\sum_{f\ne e}K^{(h)}_{ef}\bigl(y^{(h)}_e-y^{(h)}_f\bigr)}{1+D^{(h)}_e},
\qquad
V^{(h)}_e=\frac{\sum_{f\ne e}K^{(h)}_{ef}\,\|y^{(h)}_e-y^{(h)}_f\|^2}{1+D^{(h)}_e}.$$

**Exact self-cancellation rule (frozen):** the numerator is evaluated
from the *inclusive* full-density moments — the $f=e$ term is
identically zero ($y_e-y_e=0$), so the central bond cancels
analytically and **must not be subtracted a second time**. The
denominator uses the *removed* density $D_e$ (self term excluded).
Isolated bonds and chemically identical neighborhoods give $J=0$;
$V$ additionally exposes chemical heterogeneity that a signed mean
cancels. Raw chemical features remain available independently.
Adjoint (for training): $\bar N=\bar J/(1+D)$,
$\bar D=-\bar J^\top J/(1+D)$ on numerator/denominator parts.

### 3.4 Transverse vector and quadrupole transport

For bond direction $n$, let $P=I-nn^\top$ (transverse projector).
From a neighbor tensor state $Q_j$:

$$v^\perp_{j\to i}=P\,v_j,\qquad
Q^\perp_{j\to i}=P\,Q_j\,P-\tfrac12 P\,\operatorname{tr}(PQ_j),$$

i.e. the purely transverse, traceless part. Chemically gated
accumulation at the receiver:
$R^{(2)}_i=\sum_j g^{(2)}_{ij}Q^\perp_{j\to i}$, exposing
$\|R^{(2)}_i\|^2$ (admits $\cos2\theta$ cross-neighbor signal when
vector terms cancel) and the isolated cross term
$\|\sum_jT_j\|^2-\sum_j\|T_j\|^2$ (interactions between distinct
incoming fields, still without enumerating pairs). A retained
challenger variant adds degree-3/4 cross-bond alignment
$b^\top J b_{\mathrm{rev}}$ on transverse vectors $b$; it is an arm
option (§5), not default-on.

### 3.5 Readout and derivatives

Local Gram/quartic invariants and the contrast/transport features
feed the atom network (width 128 → compact scalar/vector/tensor
state); the 4.2 Å interaction couples both ends; a reconstructed
equivariant environment (original moments contracted with updated
moments, incl. isolated-subtraction cross terms) feeds the final
network (width 128) and method-conditioned heads. No matrix
inversion anywhere in the default path. Smoothness (frozen
requirement): compact radial envelopes with at least C², preferably
C³, continuity for the interaction envelope; all derivatives
analytical, including contrast self-exclusion, angular projectors,
and radial dependencies. No numerical clamping that silently changes
the potential.

## 4. Retained challenger (Cavity v2): cavity regression

Regression arms (§5: v3 arms C, D, F) retain the v2 operator exactly,
as the faithful-regression challenger. With $q(u)$ the 9-component
embedding ($1+3+5$: scalar, vector, STF quadrupole;
$q(u)=\tfrac1{\sqrt3}[1,\,u,\,\sqrt{3/2}\,\mathrm{STF}(uu^\top)]$,
unit-norm), monotonic kernel
$k(t)=\bigl(\tfrac{2+t}{3}\bigr)^2$ with squared sector weights
$(13/27,\,4/9,\,2/27)$ (no angular aliases; $k'(t)\ge2/9$):

- $x_e=\chi_e q_e$, $v_e=\chi_e y_e$ ($\chi_e$ smooth bounded radial
  envelope, $y_e$ learned signed chemical-radial features, 16 channels);
- $G=I+\sum_e x_ex_e^\top$ (9×9, 45 independent components),
  $B=\sum_e x_ev_e^\top$ (9×16), $U=G^{-1}B$ — **one 9×9 factorization
  per atom**, reused for every edge and derivative;
- leverage $h_e=x_e^\top G^{-1}x_e\in[0,\tfrac12]$ for $\|x_e\|\le1$;
  exact bond-removal residual $r_e=(v_e-U^\top x_e)/\sqrt{1-h_e}$
  (removing bond $e$ changes the optimal regularized objective by
  exactly $r_{e,k}^2$ per channel);
- $K=B^\top G^{-1}B$ (9×9), $D_k=1+\sum_ev_{e,k}^2-K_{kk}$,
  normalized innovation $s_{e,k}=r_{e,k}/\sqrt{D_k}$, $|s_{e,k}|\le1$.
  Reference implementations must also match the nonnegative form
  $D_k=1+\|U_k\|^2+\sum_e(v_{e,k}-U_k^\top x_e)^2$ within tolerance,
  derivatives included.

Known v2 weaknesses (why it is challenger, not default): sector
regularization imbalance (effective coordination 2.08 / 6.75 / 67.5
for degrees 0/1/2 under the monotonic kernel; balanced conditioning
and strict monotonicity cannot hold simultaneously in the
single-kernel form), saturation $\mu\to\mu/(1+\mu)$, and $D_k$
normalization suppressing a bond's signal when invisible chemistry
inflates the denominator. Degree-balanced regression (arm D) tests
per-degree regularization as the repair.

## 5. Factorial arms (frozen; identical exposure/readout/data)

Cavity v3 factorial (primary):

| Arm | Chemical interaction | Angular communication |
|---|---|---|
| A | Ordinary local moments | None |
| B | Factorized contrast | Scalar reconstruction |
| C | Original cavity regression (§4) | Scalar reconstruction |
| D | Degree-balanced cavity regression | Scalar reconstruction |
| E | Factorized contrast | Transverse transport (§3.4) |
| F | Original cavity regression (§4) | Transverse transport |
| G (**default**) | Factorized contrast + dispersion $V$ | Transverse transport |
| H | Original v2-style ridge (§4) | $\tau_1..\tau_4$ projected endpoint alignment |
| Reference | FACTO-S reconstruction (262.16 C-recipe anchor, §2) | existing implementation |

Arm letters are F4-local. The F3R V48 model letter "F" denotes the
FACTO-S reconstruction (the Reference row), **not** arm F above.
Arm definitions A–H and the default (G) are locked by NativeEngine.

Cavity v2 arms (published mapping, retained for traceability; not
run as separate arms in Release 1): A local-only, B local+exchange,
C local+regression, D full-without-alignment, E complete v2,
F original Cavity. Where v2 and v3 arm letters collide, the v3 table
above governs Release-1 execution.

Key comparison: regression vs direct chemical contrast at equal
geometry, capacity, readout, and exposure. All arms train from
scratch with identical data ordering, initialization policy, native
blocked SOAP, and DFT supervision.

## 6. Falsifiers and gates (preregistered)

- **Gate 1 — mathematical correctness (before any training spend):**
  factorized contrast vs explicit-triplet enumeration in an
  independent FP64 reference; exact bond-removal identities vs
  explicit recomputation (§4); angular alias/tetrahedral,
  prism/octahedron, and two-/three-/four-fold torsional probes;
  rotation/reflection/permutation/periodic-image invariance;
  analytical force, virial, and mixed-parameter derivatives;
  extreme-coordination and close-contact checks. Failure of the
  factorization identity at reference tolerance falsifies §3.2.
- **Gate 2 — screen:** §2 protocol. **Objective: holdout RMSE
  < 245 meV/Å** (vs FACTO-S C-recipe 262.16). Missing the objective
  on the primary contrast arms falsifies the v3 default; regression
  arms are then judged on their own preregistered comparison only.
- **Gate 3 — full training:** §2 separation. Falsifiers: primary
  F−M-style contrasts unresolved or sign-inconsistent across seeds;
  loss-spike instability of the FACTO type unresolved by the new
  operator (monitored explicitly, not assumed away).
- **Gate 4 — deployment prerequisites:** physics gate (§2) at 6/6;
  Hessian/phonon curvature checks; **measured** whole-step A100
  timing under the §2 protocol (target <100 ns/atom-step; unmeasured
  until run). No promotion or scaling claim before Gate 4.
- **Kill rule:** if the regression operator (§4) does not beat the
  equally expressive direct-moment control (arm A) at equal updates
  and equal GPU time, it is removed. Novelty is not a retention
  reason.

## 7. Implementation ownership and CLI

Engine integration, shared layout/config, versioned checkpoints,
model dispatch, and trained-evaluation entry points are owned by the
NativeEngine workstream in the existing native trees
(`tools/loup_f_gate1`, `tools/loup_f_md` conventions; no behavior
change to V48 or older models; pure C++/CUDA, no PyTorch). Component
ownership as agreed: factorized descriptor/bridge and ridge
challenger paths, dense atom readout, compiled chemical radial
functions/elements, and the independent FP64 oracle/QA checker are
separate worker-owned files.

CLI (locked by NativeEngine): arm selection via `--f4 <A|B|C|D|E|F|G|H>`
(default `G`), model version tag `LOUPFV49`. No GPU, timing, or
accuracy claim attaches to the CLI itself. Engineering specifics
(layouts, kernels, checkers) live in worker documents, not here.

## 8. References (paths/lines)

- FACTO-S C-recipe holdout anchor 262.16 and P-recipe 247.95:
  `docs/loup_f3r/CEILING_SCORE.md:351-352`; physics outcomes/failure steps:
  `OPTIMISATION_LEDGER.md:1932-1935`; gap thresholds held:
  `OPTIMISATION_LEDGER.md:1941-1946` (all in this tree's inherited
  ledger at Release 1).
- Whole-step A100 timing protocol and 111.36 anchor:
  `D:/Margraf/LoupMD-loup-f/docs/loup_f/TRAINING_THROUGHPUT.md:53,59-63,90,98-108`.
- Edge-count anchors (6 Å / 5.2 Å directed edges):
  `docs/loup_f3r/SCREEN.md:82,145`.
- V43 angular-transport precedent and its inconsistent-signs
  outcome: Cavity v3 §4 (proposal record); see
  `docs/loup_f3r/ANGULAR_TWIST_E24.md` in this tree.
- Proposal records: Cavity v2 and v3 texts by Main (2026-12-21,
  session history turns 2–3); equations above are transcribed with
  the $q$-dimension correction (9 = 1+3+5) applied.
