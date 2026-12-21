# Loup-F4 — Cavity architecture contract

Cavity is a conservative interatomic potential for method-conditioned
atomic energies: $F=-\nabla E$ exactly, with analytical virial/stress.
Lengths are in Å. Internal training quantities follow the native
trainer in eV (forces eV/Å); all reported errors are converted to
meV/Å (forces) and meV/atom (energies). No explicit triplet list is
ever formed in the model; three-body-and-higher content enters only
through factorized angular moments. There is no global composition
dependence.

## 1. Default architecture: factorized chemical contrast

### 1.1 Environment accumulation

Per atom $i$ and chemical bank $h$, accumulate over the **6.0 Å**
neighborhood, by the spherical-harmonic addition theorem,

$$M_{i,h,\ell}=\sum_f w_h(f)\,Y_\ell(\hat r_f)\otimes[1,\;y_f,\;\|y_f\|^2].$$

Element embedding: 48 learned dimensions + elemental priors. Radial
representation: 24 spline controls. Raw local chemical channels: 8.
Conditional chemical channels: 4 even + 4 odd. Local angular
resolution through degree 4; two spatial stages; atom-network widths
128 (local) and 128 (final); transmitted angular state: 1 vector +
1 STF tensor; directed chemical packet: 8 scalars.

### 1.2 Even and odd angular banks

For query bond $e=i\!\to\!j$ and candidate neighbor $f=i\!\to\!k$,
$t=\cos\theta_{jik}$:

- **Bank E (degrees 0, 2):** $A_E(t)=\tfrac12\bigl(1+\gamma_eP_2(t)\bigr)$,
  $\gamma_e$ bounded learned; reversal-symmetric, axial-vs-transverse
  sensitive. Accumulation: 6 angular × 6 chemical = 36 scalars/atom.
- **Bank O (degrees 0, 1, 3):** $A_O(t)=\tfrac12\bigl(1+\alpha_et+(1-\alpha_e)t^3\bigr)$,
  $0.25\le\alpha_e\le0.75$; strictly monotonic, nonnegative; the
  cubic term resolves alternating-cube chemical patterns invisible
  through degree 2. Accumulation: 11 angular × 6 chemical = 66/atom.

Compatibility weights
$K^{(h)}_{ef}=w_h(Z_i,Z_k,r_{ik})\,A_h(Z_i,Z_j,r_{ij},\cos\theta_{jik})$.
Independent raw chemical moments (72/atom) and the degree-4 geometric
field (9/atom) bring the accumulated total to 183 scalars/atom
(accounting only, not a runtime claim).

### 1.3 Leave-one-out contrast: queries < 4.2 Å, candidates < 6.0 Å

Contrast statistics are evaluated for **query bonds $e$ with
$r_e<4.2$ Å** against **candidate neighbors $f$ with $r_f<6.0$ Å**.
The exclusion removes **only the exact directed image bond $e$**
(same $i$, $j$, and periodic image); other images of the same pair
remain candidates. With $D^{(h)}_e=\sum_{f\ne e}K^{(h)}_{ef}$ summed
over candidates:

$$J^{(h)}_e=\frac{\sum_{f\ne e}K^{(h)}_{ef}\bigl(y^{(h)}_e-y^{(h)}_f\bigr)}{1+D^{(h)}_e},
\qquad
V^{(h)}_e=\frac{\sum_{f\ne e}K^{(h)}_{ef}\,\|y^{(h)}_e-y^{(h)}_f\|^2}{1+D^{(h)}_e}.$$

The numerator is evaluated from inclusive full-density moments: the
$f=e$ term vanishes identically ($y_e-y_e=0$), so the central bond
cancels analytically and is **not subtracted a second time**; the
denominator uses the removed density $D_e$. $J$ is the signed
chemical mismatch, $V$ the chemical dispersion (heterogeneity that
signed means cancel), and $D/(1+D)$ the relevant coordination
density. Raw chemical features remain available independently.
Training adjoint: $\bar N=\bar J/(1+D)$, $\bar D=-\bar J^\top J/(1+D)$
applied to numerator/denominator parts.

### 1.4 Transverse transport

For bond direction $n$, $P=I-nn^\top$:

$$v^\perp_{j\to i}=Pv_j,\qquad
Q^\perp_{j\to i}=PQ_jP-\tfrac12P\,\operatorname{tr}(PQ_j),$$

the purely transverse vector and traceless quadrupole. Gated
accumulation $R^{(2)}_i=\sum_jg^{(2)}_{ij}Q^\perp_{j\to i}$ exposes
$\|R^{(2)}_i\|^2$ — a $\cos2\theta$ cross-neighbor signal surviving
complete vector cancellation — and the isolated cross term
$\|\sum_jT_j\|^2-\sum_j\|T_j\|^2$.

### 1.5 Readout, smoothness, interface

The local atom network, prior to the bridge, uses local features
only (local Gram/quartic invariants and local moments). Contrast
and dispersion then condition the directed packets; packet-
conditioned reconstruction plus transported fields feed the final
readout (method-conditioned heads, plus the short-range physical
core). The 4.2 Å interaction couples both bond ends. Default path contains
**no matrix inversion**. Radial envelopes are at least C², preferably
C³ for the interaction envelope; every derivative is analytical
(contrast self-exclusion, angular projectors, radial parts), with
no clamping that silently changes the potential.

CLI: arms are selected explicitly as `--f4 <A|B|C|D|E|F|G|H>` (arm G
must be spelled out; there is no legacy flag and no implied default),
model version tag `LOUPFV49`. Omitting `--f4` keeps legacy (V48 and
older) models dispatchable, unchanged.

## 2. Retained challenger: cavity regression

With $Y_2=\sqrt{3/2}\,\mathrm{STF}(uu^\top)$ (5 components, unit
Frobenius norm for unit $u$), the 9-component angular embedding
(1+3+5) is sector-weighted:

$$q(u)=\bigl[\sqrt{13/27},\;\sqrt{4/9}\,u,\;\sqrt{2/27}\,Y_2\bigr].$$

For arms C and F the chemical vector is $y$ with **8 channels**; for
arm D the sector masses are instead **1/9, 3/9, 5/9**:
$q_D(u)=[\sqrt{1/9},\;\sqrt{3/9}\,u,\;\sqrt{5/9}\,Y_2]$.
With $x_e=\chi_eq_e$, $v_e=\chi_ey_e$ ($\chi_e$ a smooth bounded
radial envelope):

$$G=I+\sum_ex_ex_e^\top\;(9\times9,\ \text{45 independent}),\qquad
B=\sum_ex_ev_e^\top\;(9\times8),\qquad U=G^{-1}B,$$

one 9×9 factorization per atom, reused for all edges and
derivatives. Leverage $h_e=x_e^\top G^{-1}x_e\in[0,\tfrac12]$ for
$\|x_e\|\le1$; exact bond-removal residual
$r_e=(v_e-U^\top x_e)/\sqrt{1-h_e}$ (removing bond $e$ changes the
optimal regularized objective by exactly $r_{e,k}^2$ per channel).
The chemical response matrix is

$$K=B^\top G^{-1}B\quad(8\times8\ \text{for C/F/D}),$$

with $D_k=1+\sum_ev_{e,k}^2-K_{kk}$ and normalized innovation
$s_{e,k}=r_{e,k}/\sqrt{D_k}$, $|s_{e,k}|\le1$; **$K$ is never 9×9**
— its size is the chemical channel count. Reference checks must
also match the nonnegative form
$D_k=1+\|U_k\|^2+\sum_e(v_{e,k}-U_k^\top x_e)^2$, derivatives
included.

**Arm H chemistry:** $v=[y_8;\mathrm{raw}_8]$, 16 channels, hence
$K$ is 16×16; the local path uses the fixed normalized combination
$(y+\mathrm{raw})/\sqrt2$ projected through $K$. **Arm H angular
communication** uses projected overlaps per degree,
$\tau^{(\ell)}_{ij}=(-1)^\ell T_i^{(\ell)\top}P_\ell T_j^{(\ell)}$
with $P_\ell=I-Y_\ell(\hat r_{ij})Y_\ell(\hat r_{ij})^\top$
(unit-normalized harmonics) and parity $(-1)^\ell$ — not transverse
vector transport.

Known regression weaknesses under test: sector regularization
imbalance of the monotonic kernel (effective coordination
2.08/6.75/67.5 for degrees 0/1/2; arm D's 1/9-3/9-5/9 masses are the
repair), saturation $\mu\to\mu/(1+\mu)$, and denominator
suppression by chemically invisible neighbors.

## 3. Arms (identical data/protocol; parameter counts differ by construction)

| Arm | Chemical interaction | Angular communication |
|---|---|---|
| A | Ordinary local moments | None |
| B | Factorized contrast (§1.3) | Scalar reconstruction |
| C | Cavity regression, 8ch (§2) | Scalar reconstruction |
| D | Degree-balanced regression, 8ch (§2) | Scalar reconstruction |
| E | Factorized contrast | Transverse transport (§1.4) |
| F | Cavity regression, 8ch (§2) | Transverse transport |
| G | Factorized contrast + dispersion | Transverse transport |
| H | Regression, 16ch combined (§2) | Projected overlaps $\tau^{(1..4)}$ |
| Reference | FACTO-S reconstruction (F3R V48 model) | existing implementation |

Arm letters are F4-local; the reference model is always named
FACTO-S reconstruction here, never bare "F". Screen comparisons are
made at equal optimizer updates only; equal-GPU-time comparison is
a separate future requirement (§4). No
claim of identical learnable parameter counts across arms is made.
Key comparison: regression vs direct chemical contrast (arm A/B/E/G
family vs C/D/F/H family) at matched exposure.

## 4. Objectives and gates

**Screen (Gate 2, primary).** Established 16,384-structure fitting
protocol, 4,096 updates, 3 seeds, internal holdout. Primary
comparison: **arm G vs FACTO-S reconstruction at matched recipe C**
(FACTO-S C holdout force RMSE 262.16 meV/Å,
[CEILING_SCORE.md](CEILING_SCORE.md); P recipe 247.95 is a different
recipe, not the comparator). **<245 meV/Å is an aspirational screen
objective**, not a pass guarantee. Rankings from 512-update runs are
never used for selection.

**Full training (Gate 3).** Advancing arms use the established
4.68M-structure, 24-epoch protocol (3 seeds, 98,304 updates, matched
ordering) before any promotion discussion. Development panels are
previously used; independent locked panels stay untouched by
selection. Program targets on those full-recipe DEV panels:
general / rare / low RMSE **150 / 245 / 80 meV/Å**, stretch
**135 / 215 / 65**. These are program targets, not screen criteria.

**Speed.** <100 ns/atom-step on A100 is a target and is **not
measured** for F4. Any claim must follow the whole-step protocol of
the 111.36 anchor (5,000-atom STO, 1 fs Verlet, fresh process/cache,
skin/rebuild/integration/output included, setup excluded):
[TRAINING_THROUGHPUT.md](../loup_f/TRAINING_THROUGHPUT.md).

**Physics.** Absolute 0.02 meV/atom excursion gate, undamped
1 fs × 10 ps with every-step recording
([OPTIMISATION_LEDGER.md](../../OPTIMISATION_LEDGER.md)); target 6/6
small-cell passes (FACTO-S reconstruction: 1/6). Plus
Hessian/phonon curvature checks distinguishing model curvature from
integrator error.

**Gate 1 (mathematics, trained smoke permitted).** Before screen
selection — with a trained smoke run allowed for checking, carrying
no selection weight: factorized contrast vs explicit-triplet FP64
enumeration; bond-removal identities vs explicit recomputation (§2);
rotation/reflection/permutation/periodic-image invariance; analytic
force/virial/mixed derivatives; extreme-coordination and
close-contact checks; **near-precision edge probes** including the
angular-alias construction (equal-weight kernel aliasing and
tetrahedral stationarity, repaired by §2 weights) and the missing
two-fold construction (relative terminal rotation with vanishing
central transverse vector; recovery required via $Q^\perp$
transport, cf. [ANGULAR_TWIST_E24.md](ANGULAR_TWIST_E24.md)).

**Falsifiers.** Gate-2 primary contrast (G vs FACTO-S, matched C)
unresolved or seed-inconsistent; factorization identity failing at
FP64 reference tolerance; regression arms not beating arm A at equal updates in this screen
(equal-GPU-time comparison is a separate future gate; then regression is excluded from the
production default — an arm decision, never a deletion of
reproducibility controls from the code, which are retained
regardless); live-training instability carried over unresolved;
physics gate failing. No promotion or scaling claim before all
gates pass.

## 5. References

- Signed anchors in this tree: [CEILING_SCORE.md](CEILING_SCORE.md)
  (FACTO-S 262.16 C / 247.95 P holdout),
  [OPTIMISATION_LEDGER.md](../../OPTIMISATION_LEDGER.md) (physics
  outcomes, held gap thresholds),
  [SCREEN.md](SCREEN.md) (6 Å/5.2 Å directed-edge counts),
  [FACTO_T24.md](FACTO_T24.md),
  [ANGULAR_TWIST_E24.md](ANGULAR_TWIST_E24.md).
- Timing protocol anchor:
  [TRAINING_THROUGHPUT.md](../loup_f/TRAINING_THROUGHPUT.md)
  (111.36 ns/atom-step whole-step protocol).
- Directional message passing: Gasteiger et al., *Directional Message
  Passing for Molecular Graphs* (DimeNet),
  https://arxiv.org/abs/2003.03123.
- Factorized linear attention: Katharopoulos et al., *Transformers
  are RNNs: Fast Autoregressive Transformers with Linear Attention*,
  https://arxiv.org/abs/2006.16236.

## 6. Measured results

The objectives and hypotheses above describe the original design. See the
[completed revision-one screen](F4_RESULTS.md) for all 24 fits and the
[matched OMat24 diagnostics](F4_MD.md) for the corresponding physical
gates. The historical physics reference in §4 is not the matched OMat24
control.
