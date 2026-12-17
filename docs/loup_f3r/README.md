# Loup-F3R — design contract and implementation map

This document maps the Loup-F3R design contract onto the implementation in
the linked sources, and separates that implementation from the hypotheses
and decision gates it is meant to test. It makes **no speed or outcome
claims**. Executable interfaces are documented in the linked driver and
trainer READMEs, not reproduced here. Evaluation-mask definitions live in
[DATA.md](DATA.md) and the ledgers under [Provenance](#provenance).

**Implemented now** (in the linked sources): the native engine API
(`evaluate`/`mixed`), variants R1–R6 selected by `Config.variant`, the
LoupGYM native trainer, the `loup_f3r_md` driver, and the numerical
checks. **Hypotheses, not established results**: that any variant beats
B0 by the gate margins below, that richer variants beat poorer ones, and
that any checkpoint satisfies the physics or production gates. Those are
exactly what the gates in §Decision gates define how to test.

## Reference anchor and capacities

- **Six local refinement blocks and three communication stages**,
  interleaved as local, local, communication, local, local, communication,
  local, communication, local (`communicate()` in
  [`plan.hpp`](../../src/loup_f3r/plan.hpp) fires after blocks 2, 4, 5).
  Local depth does not by itself extend the spatial receptive field.
- A **persistent geometric anchor**: the initial equivariant density is
  retained (`anchor` in [`engine.cu`](../../src/loup_f3r/engine.cu)) and
  mixed into every local block.
- **One canonical parity convention**: sector $s=\ell+5p$ transforms with
  inversion $(-1)^{\ell+p}$; components are ordered
  $- \ell,\ldots,+\ell$ (negative sine, positive cosine, $z$ polar) in
  both parities, with real Clebsch–Gordan coefficients from Racah's
  factorial sum — odd degree sums are retained, unlike a Gaunt product
  ([`couplings.hpp`](../../src/loup_f3r/couplings.hpp),
  [conventions](../../tools/loup_f3r_md/PAPER_SOURCES.md)).
- **6 Å initial cutoff** (`Config.cutoff` default).

State components per atom (`Shape.W` in `plan.hpp`: sum over sectors of
width × $(2\ell{+}1)$):

| Capacity | Natural parity ($\ell=0\ldots4$) | Opposite parity | Total |
|---|---|---|---|
| Reference widths $\{256,96,64,32,24\}$, chemical 128, rank 24 | 256+288+320+224+216 = **1304** | 24×25 = **600** | **1904** |
| Narrow widths $\{8,4,4,3,2\}$, chemical 8, rank 2 (`Config::narrow()`) | 8+12+20+21+18 = **79** | 25×2 = **50** | **129** |

Opposite-parity sectors take width equal to the projection rank for every
degree, hence $25K$ components. Parameter count is **not** a fixed
constant: `Layout.size` is computed by `Plan` from the variant, widths,
chemical width, rank, species vocabulary size, and head count (the
`element`, `method`, and per-readout `energy` blocks scale with those
vocabularies), so a reference-R6 parameter count is meaningful only
together with its vocabulary.

## Variants R1–R6

Communication means transport of *sender state*; a receiver always builds
its own directional density from geometry and species. All variants share
the anchor depth, cutoff, and readout unless a capacity-matched control
is stated explicitly.

| Variant | Communication | Joint endpoint products |
|---|---|---|
| R1 | **Purely local.** No sender state is transported — no attention, edge-conditioned energy, hidden scalar sender projection, or retained P14 interaction. No transport blocks are allocated. | No |
| R2 | **Scalar sender context only.** Only invariant scalar ($0^+$) sender context is transported; no sender directional/tensor state reaches the receiver. | No |
| R3 | **Static tensor transport.** Directional sender state with a static (not endpoint-conditioned) operator; no receiver projection is allocated. | No |
| R4 | **Endpoint-conditioned dynamic tensor transport.** Coefficients are modulated by a gate built from both endpoint projections (scalar and vector sectors). | No |
| R5 | **Static tensor transport plus joint endpoint products** (R3 communication, plus the per-edge joint correlation below). | Yes |
| R6 | **Both**: endpoint-conditioned dynamic tensor transport plus joint endpoint products. | Yes |

R3–R6 form the factorial \{static, dynamic endpoint\} × \{joint off, on\};
in `plan.hpp` the `dynamic` block exists only for R4/R6 and the `joint`
block only for R5/R6.

## Current implementation, mapped to the design

### Geometry and canonical couplings

[`geometry.cuh`](../../src/loup_f3r/geometry.cuh) precomputes, per directed
edge, unit direction, real harmonics $Y_{\ell m}$ (to $\ell=8$ for
transport modes $\ge3$, else $\ell=4$), a cutoff envelope, and a cardinal
cubic radial spline (24 controls, 4 active). [`couplings.hpp`](../../src/loup_f3r/couplings.hpp)
builds two coefficient tables from real Clebsch–Gordan coefficients:
local products ($b\le4$, all parities) and bond kernels ($b\le8$,
parity-allowed paths only), where $b$ is the bond-harmonic degree in
$B_\ell \times Y_b \to O_L$.

### Multiplicative ordered density

In [`density.cuh`](../../src/loup_f3r/density.cuh), with embedding
$e_{i,h}=E_{Z_i,h\bmod C}+M_{\mathrm{head},h\bmod C}$ ($C$ = chemical
width) and radial spline value $R_h(r_{ij})$, each neighbour contributes

$$
A_{i,h,\ell m} \mathrel{+}= \tfrac14\,
\bigl(1+\alpha^{R}_{h} e_{i,h}\bigr)\bigl(1+\alpha^{S}_{h} e_{j,h}\bigr)\,
R_h(r_{ij})\,\mathrm{env}(r_{ij})\,Y_{\ell m}(\hat r_{ij}),
$$

with **distinct ordered receiver/sender factors** $\alpha^R_h$,
$\alpha^S_h$ (`density.order` block). The first $C$ natural-scalar
channels are seeded with $e_{i,h}$. A bounded scalar triple product of
vector density channels seeds opposite-parity components in chiral
environments; Clebsch–Gordan products create opposite-parity paths
independently of that seed.

### Local refinement

[`local.cuh`](../../src/loup_f3r/local.cuh) `project`/`couple`/`mix`/
`refine` implement, per block: independent left/right channel projections
per sector (never shared across parity), successive products
$Q=A{\cdot}B$, $U=Q{\cdot}A$, $V=U{\cdot}B$ (quadratic/cubic/quartic)
with learned coefficient per ordered path, a mix over current state,
products, and the persistent anchor, then a residual update gated by a
sigmoid of the full scalar sector and scaled by a smooth norm,
$x \leftarrow x + g\,(1+\lVert y\rVert^2)^{-1/2} y$ per channel.

### Bond transport in the Cartesian laboratory frame

`send` in [`transport.cuh`](../../src/loup_f3r/transport.cuh) works in the
fixed laboratory basis: the complete
$B_\ell \times Y_b \to O_L$ expansion with $b=|\ell-L|\ldots\ell+L$
($b\le8$) is equivalent to mixing equal magnetic orders in a bond frame,
with no transverse-axis gauge. For rank $k$ and path coefficients
$c^{\text{static}}$, $c^{\text{dyn}}$,

$$
v_{ijk} = \sum_{\text{paths}} B_{j,a,k}\,Y_{b}(\hat r_{ij})\,
\mathrm{CG}\;\bigl(c^{\text{static}}_{\text{path},k} +
g_{ijk}\,c^{\text{dyn}}_{\text{path},k}\bigr),
$$

where the dynamic alignment gate (R4/R6 only) is the $Y_1$ projection

$$
g_{ijk}=\tanh\Bigl(A^{R}_{i,0,k} + 2A^{S}_{j,0,k} +
\sum_{m=-1}^{1} Y_{1m}(\hat r_{ij})
\bigl(A^{R}_{i,1m,k}-A^{S}_{j,1m,k}\bigr)\Bigr),
$$

from receiver ($A^R$) and sender ($A^S$) projections of the scalar and
vector sectors. Endpoint gates therefore interpolate between learned
operator arrays; they do not rescale a shared message. R2 is the
scalar-only special case ($v$ from the sender $0^+$ projection, static
coefficients only).

### Joint endpoint correlation (R5/R6)

`correlate` in `transport.cuh` first applies, **per edge and at both
endpoints**, the bond-axis projector for degree $\ell$,

$$
\hat A_{i,\ell k} = (I + Y_\ell Y_\ell^{\top})\,A_{i,\ell k},
\qquad
\hat B_{j,\ell k} = (I + Y_\ell Y_\ell^{\top})\,B_{j,\ell k},
$$

then forms $\sum_{\text{paths}} \hat A_a \hat B_b\,\mathrm{CG}\;
w^{\text{joint}}_{\text{path},k}$, weighted per edge and summed over
neighbours. Because the projector depends on that edge's bond direction,
the joint term is $\sum_j w_{ij}\,\mathrm{CG}(P A_i, P B_j)$ evaluated
edge by edge: it **cannot be commuted through the neighbour sum and does
not reduce to a product of aggregate fields** such as
$\mathrm{CG}(A_i, \sum_j w_{ij} B_j)$ — that reduction is precisely the
no-projector control the checks use ([CHECKS.md](../../tools/loup_f3r_md/CHECKS.md)).

### Aggregation, readout, energy, forces, stress

`aggregate` in `transport.cuh` combines raw and count-normalized messages
through independent output projections, plus a smooth log-count scalar
term. Readouts after blocks 2, 4, and 6 (`readout` in `local.cuh`) sum
signed natural-scalar features and, for every other sector, smooth norms
$\sqrt{1+\lVert x\rVert^2}-1$. Total energy, forces, and strain are

$$
E = \sum_i \sum_{t\in\{2,4,6\}} E_i^{(t)}
  + \sum_i E_0[\mathrm{head}, Z_i] + E_{\mathrm{ZBL}},
\qquad
\mathbf F_a = -\frac{\partial E}{\partial \mathbf R_a},
$$

with $E_0$ (fixed per-head/species offsets) added **once per atom** at
the first readout and the shifted ZBL pair core counted **once** in the
total (half per directed image in
[`geometry.cuh`](../../src/loup_f3r/geometry.cuh) `forces`).
Strain output is $+\partial E/\partial(\text{deformation})$, upper
triangle, no factor of two, order xx, yy, zz, xy, xz, yz (eV);
stress $=$ strain$/V$ ([`engine.cuh`](../../src/loup_f3r/engine.cuh)
`Output`). `Engine::evaluate` is the forward+reverse evaluation;
`Engine::mixed` is the dual-over-reverse parameter VJP. Capacities
(max atoms/edges) are fixed at construction.

### Initialization priors

`Layout::initialize` in [`weights.hpp`](../../src/loup_f3r/weights.hpp)
draws block-wise normal initial values keyed by block name (so ablations
preserve shared coordinates), then adds smooth periodic-table priors to
the `element` rows only: covalent radius $-1.4$ on coordinate 0,
$(\text{period}-4)\times0.2$ on coordinate 1, and
$(\text{group}-9)\times0.07$ on coordinate 2 (lanthanides share group 3).
These are initialization offsets, not frozen descriptors; every
coordinate remains freely optimizable.

### Engine, trainer, driver, and checks

| Component | Source |
|---|---|
| Engine API and configuration | [`engine.cuh`](../../src/loup_f3r/engine.cuh), [`engine.cu`](../../src/loup_f3r/engine.cu) |
| Model layout / parameter blocks | [`plan.hpp`](../../src/loup_f3r/plan.hpp), [`weights.hpp`](../../src/loup_f3r/weights.hpp) |
| Geometry, density, local refinement, transport | [`geometry.cuh`](../../src/loup_f3r/geometry.cuh), [`density.cuh`](../../src/loup_f3r/density.cuh), [`local.cuh`](../../src/loup_f3r/local.cuh), [`transport.cuh`](../../src/loup_f3r/transport.cuh), [`couplings.hpp`](../../src/loup_f3r/couplings.hpp) |
| Native trainer (LoupGYM, branch `feat/loup-f3r-training`; local checkout `D:\Margraf\LoupGYM-F3R`) | [trainer README](https://github.com/FZWINGEL-UBT/LoupGYM/blob/feat/loup-f3r-training/src/train/f3r/README.md) — the only training executable; `--arm` selects R1–R6; `--save-ema` writes the `.f3r` inference format the engine reads |
| MD driver / evaluation | [driver README](../../tools/loup_f3r_md/README.md) — trained `.f3r` checkpoints only; no training entry point in `loupmd` |
| Numerical checks | [CHECKS.md](../../tools/loup_f3r_md/CHECKS.md) — synthetic + real-geometry suites, variant information-flow and projector controls |
| Screen protocol | [SCREEN.md](SCREEN.md), [`screen.py`](../../tools/loup_f3r_screen/screen.py) |
| Data / benchmarks | [DATA.md](DATA.md), [`freeze.py`](../../tools/loup_f3r_data/freeze.py) |
| Physics diagnostic | [PHYSICS.md](PHYSICS.md) — recorded-trajectory PE+KE decomposition at 1 fs |

### Explicit non-features

No charge variables, electronegativity equilibration, or charge solve
exists in the engine or trainer sources. FACTO-ACKS2 (below) is cited
only as a contrasting, charge-density-informed design point; adding any
charge/long-range response to F3R would be a new hypothesis, not part of
the current implementation above.

## Decision gates

### Research screen vs. B0 (exploratory)

B0 is the V35 P14 control defined in [DATA.md](DATA.md). With
$\Delta_X = \mathrm{RMSE}_X(\text{candidate}) - \mathrm{RMSE}_X(\mathrm{B0})$
in meV/Å (force-component RMSE, established full development masks, matched
exposure and protocol):

- $\Delta_{\text{general}} \le -5$ meV/Å (general OMat24),
- $\Delta_{\text{rare}} \le -10$ meV/Å (rare contacts),
- $\Delta_{\text{low}} \le +2$ meV/Å (low-force MatPES) — **exploratory
  only**: $+2$ is a non-inferiority margin for the screen, and any
  positive $\Delta_{\text{low}}$ is still a low-force regression. Report
  strict improvement ($\Delta_{\text{low}} < 0$) separately.

Energy and stress metrics must not systematically degrade. Before any
screen, the [mandatory numerical checks](../../tools/loup_f3r_md/CHECKS.md)
must pass with no tolerance relaxation for the new architecture.

### Scaling gate (stricter than the screen)

The $+2$ low-force margin does **not** carry into a scaling decision:
scaling requires **no low-force worsening** ($\Delta_{\text{low}} \le 0$,
checked for seed consistency), no systematic energy/stress degradation,
and demonstrated small-cell physics improvement — or an isolated,
actionable cause for any remaining physics failure. Accuracy alone does
not authorize scaling.

### Production promotion gate (separate and stricter)

No production promotion without **every** required start passing the
fixed-step gate: physical PE+KE excursion $\le 0.02$ meV/atom over a
1 fs, 10 ps trajectory (10,000 steps), with **no damping** (no shadow-energy
substitution, no removal of failed starts). More expensive integrators,
if reported, are separate diagnostics with all force evaluations counted;
they do not replace this gate.

## Provenance

Original Loup-F ledgers (relative paths, same repository):
[Pretraining ledger](../loup_f/PRETRAINING_LONG.md) ·
[Stability results](../loup_f/STABILITY_RESULTS.md) ·
[Training throughput](../loup_f/TRAINING_THROUGHPUT.md) ·
[Scale results](../loup_f/SCALE_RESULTS.md). Numerical-convention sources are
tabulated in [PAPER_SOURCES.md](../../tools/loup_f3r_md/PAPER_SOURCES.md).

External reference points for related equivariant and efficient
machine-learned interatomic potentials:

- Lysogorskiy, Bochkarev & Drautz, *Efficient Machine Learning
  Interatomic Potentials* (GRACE), arXiv:2611.22444 —
  https://arxiv.org/abs/2611.22444
- Hänseroth & Dreßler, *ILMlip: fast and universal machine-learning
  interatomic potentials*, arXiv:2611.33538 —
  https://arxiv.org/abs/2611.33538
- Li et al., *DPA4: Pushing the Accuracy–Cost Frontier of Interatomic
  Potentials with EMFA SO(2) Convolution*, arXiv:2606.02419 —
  https://arxiv.org/abs/2606.02419
- Liu et al., *FACTO: fast atom-centered tensor operator for accurate and
  efficient foundational machine-learned interatomic potentials*,
  arXiv:2611.03276 — https://arxiv.org/abs/2611.03276
- Hu et al., *FACTO-ACKS2: A charge-density-informed machine learning
  interatomic potential for reactive electrode-electrolyte interfaces*,
  arXiv:2612.23832 — https://arxiv.org/abs/2612.23832
  (contrast only; see Explicit non-features above)
