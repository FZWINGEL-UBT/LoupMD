# Loup-F v2 — Architecture Specification

Status: Gate 0 engineering spec (`feat/loup-f-gate0`, based on `release/v1` @ `49778e6`).
This document is the authoritative design contract for Loup-F v2 kernel work.
Gate 0 sources living outside this branch are listed in §7; nothing here claims
a later gate is implemented or validated.

## 1. Goal and non-negotiable contract

Loup-F is a research family of conservative potentials targeting the
accuracy–cost frontier for materials and molecules. The following are
**original design targets**, not demonstrated coverage, deployment
support or measurements. The [measured development comparisons](PRETRAINING_LONG.md)
use separate trained checkpoints; no global Pareto claim.

- Target throughput: **~15–21 ns/atom-step on A100** vs. **~800 ns/atom-step
  for `MACE-OMAT-0-M`** — i.e. **~40× faster** at comparable accuracy on the
  gated benchmarks.
- **Exactly conservative**: forces are always $F = -\nabla E$ obtained by
  differentiating a single scalar energy, with the exact virial/stress
  consistent with that $E$. No direct-force head, no non-conservative shortcut.
- Newton's third law holds **exactly** (bitwise antisymmetric pair forces),
  including under the per-species angular early-exit masking of §3.4.
- Full NVE/NVT/NPT/melting behaviour is preserved; accuracy gates decide
  precision (no blanket low-precision substitution).
- `loupmd` has zero training entry points; training/fine-tuning belongs to
  LoupGYM. Loup-F is an inference/MD engine.

Pipeline (per step):

```
neighbors -> Stage 1: species-aware equivariant environment encoder (per atom)
          -> Stage 2: reciprocal single-pass bilinear message passing (per pair)
          -> Stage 3: shared MLP + per-element experts + multi-head readout (+ ZBL/D3/SPME)
          -> E, F = -grad E, virial
```

## 2. Notation

- $S$ / $S_{\text{cell}}$: number of distinct species $Z$ present in the cell.
- $R = (R_0, R_1, R_2, R_3, R_4)$: radial resolution per angular channel
  $\ell = 0..4$; $R_{\text{tot}} = \sum_\ell R_\ell$.
- $d$: unit pair displacement direction, $\rho = r^2$ (squared pair distance).
- $w_i$: per-atom scalar switch/gate in FP32 (see §4.1).

## 3. Stage 1 — Dual-Regime Equivariant Environment Encoder

### 3.1 Full-rank layout candidates

Three candidate layouts are carried into Gate 0B; selection is by the
census + ABBA gate (§6), not by assertion:

| Candidate | $C_g$ | $R$ per $\ell=0..4$ | $R_{\text{tot}}$ (splines) | Environment size |
|---|---|---|---|---|
| `S1-A` | 1 | $(8,6,4,4,2)$ | 24 | 192 B `dG1` |
| `S1-B` | 1 | $(6,5,4,3,2)$ | 20 | 160 B + 4 B `sig` |
| `S1-C` | 2 | $(4,4,3,2,1)$ | 14 | 224 B `dG1` |

All three are **full-rank** in the radial×angular basis (no low-rank
compression of the environment tensor). The backward pass uses **zero-atomic
replay** (the `tc_unimp_s1_kernels.cuh` idiom): the forward environment is
recomputed in the backward sweep instead of atomically accumulating
$f_{i\alpha}$ gradients into $dE/dG$, so the backward is race-free by
construction and bit-reproducible under reordering.

### 3.2 Regime A — few species ($S_{\text{cell}} \le 16$): direct LUT

For cells with at most 16 distinct species, the radial basis is evaluated
directly from an **active-pair FP16-cubic LUT** with `LUT_NI = 64`
interpolation nodes over the pair-distance range. Only species pairs actually
present in the cell are materialised, so the table size scales with the
active pair list, not with $89^2$.

### 3.3 Regime B — many species ($16 < S_{\text{cell}} \le 89$): shared-basis LUT

For full-periodic-table cells the pair table must not explode as $S^2$:

- One **8 KB shared-memory 16-basis LUT** (species-independent radial basis,
  FP16-cubic as in Regime A).
- A **1.5 KB `__constant__` mixing matrix** $M[R_{\text{tot}}][16]$ mapping the
  shared basis onto each layout's radial channels.
- Species dependence enters only through a **symmetric pair gate**, either:
  - materialised as $G_{\text{pair}}[N_{\text{pair}}][16]$ (128 KB, held in L2), or
  - **rank-2 factored** as $\psi[89][2][16]$ (5.7 KB, held in L1), with the
    pair gate reconstructed as a symmetric combination of the two endpoint
    factors — symmetric by construction, zero $S^2$ explosion ($89$ species
    max, gate storage $O(89)$, not $O(89^2)$).

Regime selection is a per-cell dispatch on $S_{\text{cell}}$; both regimes
produce the same environment tensor within the gated tolerance.

### 3.3a Cross-radial representation versus dense capacity

The shared S1-B K5 site has 55 invariant inputs.
The optional `--extra-gaunt 1` representation uses
the same edge moments but adds nine scalar
[ACE-style contractions](https://doi.org/10.1103/PhysRevB.99.014104).
For the vector ($V$) and quadrupole ($Q$) projections, the zero-based
radial triples are:

| Angular coupling | Radial indices |
|---|---|
| $V V Q$ | 222, 333, 440, 023, 132, 241 |
| $Q Q Q$ | 222, 333, 012 |

All use $\ell\le2$, so the features survive every supported angular
cutoff. They enter the first dense matrix alongside the other invariants
and can affect both the local energy and the outgoing packet. At width
64 this adds 576 shared coefficients. It changes neither the P14 message
width nor the 16-unit residual branch. The separate `--H-exp 32` control
keeps the original 55 inputs and doubles the dense residual width per
element. Both retain a single conservative energy. The overlapping bank
is a separate opt-in experiment, not part of either change.

### Directional chemical factors (V11)

A single scalar sender weight limits the ways two species can differ
across radial shells. Test whether a shared low-rank modulation helps
pairs with few examples, keeping the reciprocal energy and basis fixed.
After symmetric pair conditioning and radial mixing, multiply channel
$r$ at center $i$ by $e_{Z_j}(1+A_{Z_i r}B_{Z_j r})$. Initialize $A,B$
from alternating [covalent radius](https://doi.org/10.1039/B801115J) and
log-mass contrasts; neither mass nor radius is an MD state variable.
This adds 40 trainable scalars per element, not a second dense pair table.
The primal and reverse share the base radial polynomial; the adjoint
from the other endpoint uses **its own** ordered factor before angular
parity is applied. No inverse gate is needed, even for zero weights.

### Independent moment width (V24)

`--s1-kind 3 --s1-regime 1 --chemical-mix 4 --k2 6 --H1 64 --H-exp 16`
uses 10 scalar, 6 vector, 6 quadrupole, 4 octupole and 2 rank-four
radial channels. Compare with V19's 6/5/4/3/2 at fixed cutoffs, readout
and optimizer budget. The question is whether adding independent densities
*before* compression is more effective than adding contractions to a
fixed density set. Related: [Walsh et al.](https://arxiv.org/abs/2611.11544)
learn independent radial transforms for each polynomial; here the 28
ordered filters are shared across contractions.

The complete per-degree Gram matrices give 55 angular invariants.
Together with the ten scalar densities and the same 15 cubic terms this
is 80 inputs, not 80 hidden units. Retain the same 64+16 readout,
local-only or reciprocal P14. All 104 components, including the additional
quadrupoles, derive from the same neighbor list and geometry. Compile only
the ordered chemical coefficients before MD. No extra inference passes.
The larger representation changes parameter shapes: train a fresh model,
do not reinterpret a V19 checkpoint.

### Interior regularity at fixed control count (V37, experimental)

V35 has jumps in the third derivative at interior knots. V37 uses
degree five with the same sixteen *trainable* coefficients. In the
[coordinate below](#local-support-in-radial-coefficient-space-v35-experimental),
replace 13 spans by 11 and apply the six consecutive nonzero uniform
B-splines on each span (de Boor, *A Practical Guide to Splines*, 2001).
Their first four derivatives match across interior knots; the cutoff,
ZBL and second-stage filters are unchanged. This is not a globally
C4 potential. Larger support per control also changes effective
resolution. Compare fresh fits, never reinterpret cubic coefficients.

### Local selection of outgoing tensor channels (V36, experimental)

V35 predicts two polar vectors and one traceless tensor per site. The
six input copies to each output were combined in a fixed ratio, then
rescaled by a single gate. Instead let the nonlinear site state $h$
select **which radial copies** to send. For each output $b$ use

$$
P_b=\sum_{k=1}^6 x_{bk}\,[1+\tanh(h^\top W_{Z,bk})]\,T_{bk}.
$$

$T$ is the corresponding local vector or quadrupole. Each gain is a
scalar shared across its spatial components, so the sum transforms
like the input. Unlike [V34](#scalar-conditioned-channel-rotations-v34-experimental),
this uses all local invariants after nonlinear mixing and does not
change the features entering that layer. Related: the gated equivariant
updates of [PaiNN](https://arxiv.org/abs/2102.03150). Keep the common
14-component normalization, pair energy and both neighbor lists.

Start with identical columns within each output; allow their gradients
to diverge. At 83 elements this adds 79,680 parameters. A V35 lift
duplicates columns and preserves the function in real arithmetic;
there is no general inverse. A gate in (0,2) does not bound its slope
as a function of position. Check displacement response separately.

### Local support in radial coefficient space (V35, experimental)

V32's pair radius sets *which* neighbors interact. V35 changes *how*
a neighbor contributes within that radius. In place of a degree-seven
global expansion use sixteen independent controls for each of the
sixteen learned radial functions. This adds 128 trainable scalars, not
eight independent weights for every species pair. Unlike a coordinate
warp, learning one interior control only changes four adjacent spans.

For $t=r^2/r_{c,ij}^2<1$ let $u=13(1+w)t/(1+wt)$, $i=\min(12,\lfloor u\rfloor)$,
$x=u-i$, $y=1-x$. Multiply the existing C² cutoff by the four weights

$$
(y^3,\;4-6x^2+3x^3,\;4-6y^2+3y^3,\;x^3)/6.
$$

These are uniform cubic B-splines (de Boor, *A Practical Guide to
Splines*, 2001). Both passes use controls $i$ through $i+3$ and the
derivative of **both** the envelope and the basis. Neighbor exchange
shares the interval but not the ordered coefficients. The interval
index changes discretely; each fixed coefficient has matching value,
slope and curvature across the join. Third derivatives can jump.
Neither low curvature nor improved energy conservation follows.

Related: [DPA4C](https://arxiv.org/abs/2608.19041) compresses learned
distance mappings. Here there is no fitted lookup approximation after
training. Compile chemical mixing into ordered controls before a
trajectory. Train from the same random draws sampled at the interior
control abscissae, repeating endpoints. The initial function is not
identical. Keep P14 and its original radial basis unchanged.

### Element-specific mixing before the nonlinearity (V30)

Keep all 80 S1-D descriptors and both site widths. Each central
element Z learns an independent low-rank change to the shared matrix:
`h = SiLU(xW + (xA_Z) B_Zᵀ + b_Z)`. This is not a discrete expert
router and adds no environment-dependent neighbors. Both W and the
two factors are trained. Compare [low-rank adaptation (Hu et al.)](https://arxiv.org/abs/2106.09685),
which instead freezes a pretrained base. Here the chemical conditioning
can be **compiled**: before a trajectory form `W + A_Z B_Zᵀ` once for
each element present, pack both orientations, and differentiate with
the same matrix. There is no separate per-step adapter multiply.

`--site-rank 8` adds 95,616 parameters for 83 elements. At training
time two projections per site, `xA_Z` and `bar(h_pre) B_Z`, suffice
for the input and both factor gradients, including the dual pass for
force and virial loss. Use one warp per site, not a series of small
matrix launches indexed by the elements of a structure. Ranks 16
and 32 double and quadruple the extra trainable weights, respectively,
without changing the packed shape. At rank 32 each lane owns one
latent coordinate; no cross-lane sum is needed. The
[rationale](PRETRAINING_LONG.md#elemental-site-mixing-at-fixed-inference-width)
is a measured loss of predictive information on truncation, not an
assumption that a larger factorization must train better.

With `--site-rank 64` train the additive matrix directly: initialize
it from the product of the rank-32 factors, then use an independent
blocked SOAP matrix per element. No second factor or extra adapter
on the MD path. Training reuses the shared weight gradient outer
product for the center element's block. The [matched comparison](PRETRAINING_LONG.md#does-a-direct-site-matrix-earn-its-parameters)
tests parameterization as well as effective rank.

### Conditional packet transport (V28, experimental)

Is fixed mixing the bottleneck in the second interaction? Compare the
same S1-D, switched P14, ordered filters and heads, with
`--message-pass 0` (V24), `5` (static transport) or `9` (adaptive
transport). Modes 5 and 9 add a forward and a reverse edge traversal
on the existing second list, not a second list build. They exclude
Relay and pooled rank. The shared MD/training implementation is in
[message.cuh](../../tools/loup_f_gate1/message.cuh).

Normalize the transported scalar, polar and traceless tensor packet
as $m=M/\sqrt{16+M\cdot M}$. Mode 9 computes 16 invariants: three
incoming scalars, their three products with the corresponding local
scalars, the four local–incoming vector dots, one tensor overlap, three
entries of the symmetric incoming vector Gram, and squared norms of
incoming tensor and scalar blocks. For receiver element $Z$, apply
$\tanh(zW_Z)$ with a learned $16\times13$ matrix and no bias. Use
three outputs as scalar increments, eight to mix the two local and
two incoming polar vectors into two residuals, and two for a tensor
residual. The unchanged reciprocal energy then consumes the updated
packet. This extends the invariant-controlled equivariant update in
[Schütt et al., PaiNN](https://arxiv.org/abs/2102.03150) to the P14
basis. The coefficients are bounded; that is not a bound on energy
curvature or a stability guarantee.

Transport vanishes with the incoming field. A V24 trunk lift starts
with exactly zero transport weights; fresh mode-9 fits initialize them
independently of the V24 weights. The reverse includes both the gain
derivatives and the derivative of the common normalization. Primal
and mixed parameter gradients use the same pullback. The screen
requires a resolved gain on a primary error mask without material
regression elsewhere; an extra edge pass must also earn its cost in
a whole-step comparison. Do not select by training loss.

### Scalar-conditioned channel rotations (V34, experimental)

S1-D projects the angular densities with a matrix fixed for a given
central element. Can the local scalar densities steer which radial
combinations participate in tensor products and packet emission?
Keep all 28 filters, 80 scalar descriptors and 64 hidden units.
Rotate **radial copies**, not the spatial axes, before any contraction.
For the 6, 6, 4 and 2 copies of angular degrees 1 through 4, pair the
first half with the second. For each of nine pairs and each center Z:

$$
x=g/\sqrt{1+g^\top g}, \quad t=x^\top W_{Z,j}, \qquad
(u,v)=(a-tb,b+ta)/\sqrt{1+t^2}.
$$

Here $g$ contains the ten raw scalar densities. The same transform for
every component commutes with rotations and reflections and preserves
the joint squared norm. It does **not** bound derivatives of the PES.
Use the combined packet and contraction adjoints to compute
$\bar t=(u\cdot\bar v-v\cdot\bar u)/(1+t^2)$, rotate the component
adjoints back, then differentiate $x$ including its denominator.
The warp uses existing invariant scratch for the nine tangents and
their adjoints. No new neighbor loop, edge features or trajectory tape.

The comparator is the unrotated model at identical site rank, support,
transport, exposure and optimizer settings. A gain must resolve on a
primary mask without material regression elsewhere. Separately test
force parity, compression, 1 fs dynamics and whole-step time. A nonzero
angle alone is not evidence that the extra capacity helps.

### Independent transport filters (V33, experimental)

Mode 9 uses the same four radial shapes and pair gains to transport
the incoming field and to score the resulting packets. These are
different objectives: a neighbor useful for determining a site's
environment need not have the same distance response in the final
interaction energy. Mode 11 keeps the [adaptive update](#conditional-packet-transport-v28-experimental)
and the reciprocal P14 energy, but separates their radial weights.
Unlike V20 and V31, this experiment does **not** replace the pair term.

Initialize the transport block as a copy of the energy block, then
differentiate and optimize them independently. Four eight-term profiles
and four gains per unordered pair add 13,976 parameters for 83 species.
Both directions of a given interaction use the same compiled table.
No additional edge traversal, per-edge projection, packet width or
site tape. This is a work count, not a measured timing.

Compare mode 9 and 11 final EMAs at matched cutoffs, site rank, draws,
updates and list edges. Require a resolved force gain without trading
away the low-force or contact controls; remeasure whole-step time
and physical gates before scaling.

### Nonlinear field energy (V31, experimental)

Can the second interaction usefully evaluate a many-body energy once
per receiver instead of changing the packets and traversing the edges
again for a reciprocal pair energy? Compare `--message-pass 10` with
0 and 9 at fixed S1-D, site rank, chemistry, sw-mode 2 and cutoffs.
Mode 10 keeps mode 9's directional transport and the smooth incoming
field $m=M/\sqrt{16+M\cdot M}$. For local packet $x$ build 24 invariants:

- Three incoming scalars, nine local × incoming scalar products.
- Four local × incoming vector dots and one quadrupole contraction.
- Three unique incoming vector Gram entries, incoming quadrupole
  norm squared and three individual incoming scalar squares.

For receiver $i$ with switch $w_i$ and element $Z$, use
$E^{(2)}_i=w_i\,u^\top\operatorname{SiLU}(z_i W_Z)$, with 32 shared
output coefficients and a 24×32 matrix per element. No bias: zero
incoming field gives exactly zero additional energy. The switch
is a receiver weight, not a pair average. Both endpoints contribute
to forces and strain derivatives. The derivative of the normalization
is $(I-mm^\top)/\sqrt{16+M\cdot M}$. A warp computes the energy
and its pullback; reuse the 14-component field for its own adjoints.
The native trainer differentiates this same computation for mixed
gradients. Related: [PaiNN](https://arxiv.org/abs/2102.03150).

The hypothesis is a resolved OMat gain over mode 0 without losing
low-force accuracy, at lower whole-step cost than mode 9. Stop on
a resolved general regression or a severe extrapolation failure.
Two gathers instead of three traversals is not a speed measurement.

### Cross-radial tensor products (V27, experimental)

`--s1-kind 3 --chemical-mix 4 --tensor-rank 4` or `8` (no Relay).
Unlike the diagonal V10 update, mix independently learned radial channels
**before** coupling angular orders. The design is motivated by the pooled
products of [Chen et al.](https://arxiv.org/abs/2611.40243), not their
full network or edge attention. At each center and rank form two vectors
$x,y$ and one traceless tensor $Q$ by three independent four-term linear
combinations of the first four raw densities of the appropriate order.
For each of the last two vector and tensor channels $k$ add

$$
\Delta v_k=\sum_r A_{rk}d_r Q_r x_r,\qquad
\Delta Q_k=\sum_r B_{rk}d_r\,\mathrm{STF}(x_r y_r^\top),\qquad
d_r=(1+x_r^2+y_r^2+Q_r:Q_r)^{-1/2}.
$$

Here STF symmetrizes and removes the trace. The 12 input and 4 output
weights per rank are element-specific. The existing projections, Gram,
Gaunt and optional P14 packet all see the result. No new edge traversal
or tape: input and destination channels are disjoint. A rank-wide CUDA
subwarp does both products and reduces their contributions. Reverse
differentiates the joint denominator as well as both products and sends
the combined adjoints to the unchanged geometric reverse for forces and
stress. The same kernel on dual numbers supplies mixed derivatives.

Fit with one rank-by-16 SOAP block per species; `--freeze-s1 1` freezes
these blocks too. Fresh inputs have standard deviation 1/2, outputs
$1/(4\sqrt{R})$, using separate streams by element and seed. Trunk
transfer from V24, or rank 4 to 8, zeros only the added output weights
for shared species, not their inputs. Reducing rank is rejected. Rank
zero retains the original checkpoint layout and computation.

### Relay transport before contraction (V26, experimental)

On S1-D add `--relay 1` for the scalar control, `--relay 2` for polar
transport. Off by default. This is a reduced transfer of the LoupGYM
Relay field operator (`src/train/relay/kernels.cuh`), **not** the Relay
student, trained weights or its conditioned extra hop. Use the first
uncontracted scalar and polar-vector densities of neighbor j, q and v.
For u = (r_j - r_i)/rc1 including the periodic image, add to the last
scalar and vector channels at i, respectively, before the Gram matrices,
cubic contractions and P14 emission:

```
Δs_i += A q + B (v·u)
Δv_i += C v + u [D (v·u) + E q]
```

Only A is present in the scalar control. Each function is an independent
receiver-element polynomial of degree two in `2|u|²−1`, multiplied by
`(1−|u|²)³/8` inside the cutoff and zero outside. This keeps the map
O(3)-equivariant without normalizing small vectors. The incoming channels
already contain ordered chemical information. Sender and receiver slots
are disjoint so neither pass needs a copy of the old moments. MD gathers
the reciprocal displacement derivative on the force owner, counting only
the directed derivative in the virial. The two additional traversals use
the existing list, with no global edge tape. A V24 trunk lifted to V26
starts with zero added terms for matching species; scalar → polar also
starts with exactly the original scalar term. The reverse, lossy transfer
is rejected.

### Compact independent moments (V25)

Change V24 to `--s1-kind 4` (S1-E). Keep six vector channels, all
four octupoles and both rank-four channels. Remove three scalar and
one quadrupole channel. The resulting 7/6/5/4/2 layout has 24 filters,
96 components, 49 Gram entries and 71 inputs including the unchanged
15 triples. This tests whether angular resolution can retain the
general-force gain without paying for all 28 filters. Keep the 64+16
readout, chemical mix, cutoffs, paired budget and P14 interaction fixed.
Train from scratch. The checkpoint is distinct even though both
V24 and V25 take `--k2 6`.

### Direction-preserving tensor conditioning (V21)

`--chemical-mix 4 --tensor-norm C` applies the same transform to all
components of each projected angular channel before the Gram, Gaunt and
P14 paths. $C=0$ is unchanged V19; $0<C\le16$ selects V21. For one
$M=2\ell+1$ component irrep $x$, define $a=C/(4M)$ and

$$
y=x\sqrt{\frac{2}{1+\sqrt{1+4a\,x^\top x}}},\qquad
x=y\sqrt{1+a\,y^\top y}.
$$

Inspired by [FACTO](https://arxiv.org/abs/2611.03276), but retain a
one-to-one map of magnitudes rather than projecting onto a sphere. This
commutes with rotations, stays regular at zero and attenuates coherent
high-density channels before products, unlike V18's standardized scalar
compression. The combined adjoint $g$ of all consumers maps to
$(g-a\,y(y^\top g)/(1+2a\,y^\top y))/\sqrt{1+a\,y^\top y}$.
No trainable parameters or edges are added. Do not mix normalization
strengths in a transferred trunk or change one on reload.

[Fixed-weight intervention](norm21_probe.csv), expanded V19 P14 fit
42, C=1/4/16: OMat24 RMS changes by 18/56/136 meV/Å, MatPES by
36/93/184. These are prediction differences, not improvements.
Matched-weights rerun noise is below 0.0004 meV/Å on both.

### Local tensor refinement (V10)

The [DeepTensorMoment](https://arxiv.org/abs/2611.40243) ablation motivates
testing products on the pooled tensors **before** scalar compression. For
each of the first four learned radial projections of a site let $v,Q$ be its
polar vector and orthonormal traceless quadrupole. With two trainable gains
per channel and central element, compute simultaneously

$$
d=(1+v^\top v+Q:Q)^{-1/2},\qquad
v'=v+a d Qv,\qquad Q'=Q+b d(vv^\top-I\,v^\top v/3).
$$

Both products use the original tensors. Their growth is at most linear in
the joint norm. This does not bound the energy Hessian. The invariant
readout and optional reciprocal packet both consume the refined channels.
A fifth vector and higher angular orders pass through unchanged. Compare
`--refine 0` and `1` at both P0 and P14 with the same core, first cutoff,
data and optimizer budget. No inference-time ensemble or extra edge pass.

### 3.4 Per-$Z$ angular cutoff $\ell_{\max}(Z)$ with exact masking

Each element carries $\ell_{\max}(Z) \in \{2,3,4\}$ (heavy/high-coordination
species get 4; light species exit early):

- **Forward**: skip all channels with $\ell > \ell_{\max}(Z_i)$ for atom $i$.
- **Backward replay**: evaluate channels up to
  $\max(\ell_{\max}(Z_i), \ell_{\max}(Z_j))$ for the pair $(i,j)$.

The asymmetric-looking rule is what makes Newton's third law **exact**: the
backward contribution of a pair is computed identically at both endpoints, so
$F_{ij} = -F_{ji}$ bitwise, even when $\ell_{\max}(Z_i) \ne \ell_{\max}(Z_j)$.
Any simpler rule (e.g. masking the pair by $\min$) silently breaks
conservation and is rejected.

### 3.5 Species tiling

- **Warp-aligned 32-atom species tiles** for the bulk species in a cell.
- **Mixed-species remainder tiles** for the leftover atoms, so a trace dopant
  (1–2 atoms of an 89th species) never forces padding a whole 128-atom tile.
  Target: **zero 128-atom trace-dopant padding waste**.

## 4. Stage 2 — `B2-P14+` Reciprocal Single-Pass Bilinear Message & `B2-SplitRecip`

### 4.1 The 14-wide packet (`B2-P14+`)

One message packet per atom, **32 B total**, 14 signal channels organised as
$(n_0, n_1, n_2, n_3) = (3, 2, 1, 0)$ — 3 scalars ($\ell{=}0$), 2 polar vectors
($\ell{=}1$), 1 orthonormal traceless quadrupole ($\ell{=}2$), no $\ell{=}3$:

| Bytes | Content |
|---|---|
| 0–27 | 14 FP16 packet coordinates |
| 28–31 | full **FP32** switch $w_i$ |

Rules:

- **Word 7 (bytes 28–31) is zeroed before every MMA**, so the FP32 switch
  never leaks into tensor-core operand words; $w_i$ is applied exactly, in
  FP32, outside the MMA.
- **Reciprocity**: the *identical dequantized packet* is used in both endpoint
  roles ($i$ as sender and $j$ as sender). A pair therefore sees one packet
  pair, traversed in two roles of one bilinear form — never two independently
  rounded copies.

Controls carried alongside (same harness, same cells):

| Variant | Layout $(n_0,n_1,n_2,n_3)$ | Role |
|---|---|---|
| `B2-P14+` | $(3,2,1,0)$, 32 B | primary candidate |
| 16-wide | $(5,2,1,0)$ | paired control (62 couplings, 292 nonzeros) |
| `B2-P8` | $(2,2,0,0)$ | minimal baseline |

### 4.2 Geometry and couplings

- **Exactly 8 geometry coordinates** per pair,
  $(f_0,\ f_1,\ g_0 t,\ g_1 t)$, expressed in $\rho = r^2$ (squared distance).
  Working in $r^2$ makes the radial factors polynomial/rational in $\rho$ —
  **zero `rsqrtf` calls** on the pair path.
- **36 free couplings** $T_m$ (symmetric + skew-symmetric blocks) for the
  14-wide packet: **212 nonzeros** in the assembled bilinear form
  (16-wide control: 62 free / 292 nonzeros).
- **Single-pass reciprocity**: instead of evaluating a kernel per direction,
  one bilinear evaluation serves both directions via
  $K(-d) = K(d)^{\mathsf T}$ — the transpose identity is exact for this
  coupling set, so the pair energy is symmetric and $F_{ij} = -F_{ji}$ by
  construction (one evaluation, two endpoint contributions).
- **Runtime dispatch**: SIMT kernel vs. `mma.m16n8k16` tensor-core kernel,
  selected by neighbour-list length and target architecture (sm_80/86/89/90…).
  Both paths must pass the same exactness gate before either ships.

#### Second message pass (P14, V9)

Experimental `--message-pass` modes 1–4 keep the reciprocal pair energy and
**also** update the receiver after gathering all its neighbors. This is
a two-channel scalar/vector interaction, inspired by
[Schütt, Unke & Gastegger, PaiNN, ICML 2021](https://proceedings.mlr.press/v139/schutt21a.html),
not a reproduction of their architecture. For each of the first two
learned S1-B packet channels, let $s_i,v_i$ denote a scalar and a polar
vector. The existing four learned, species-pair gated radial filters give
$a_{ij},b_{ij}$ (channels $k,k+2$, zero-based). With $d_{ij}=r_j-r_i$
including periodic images, use $u=d/|d|$ (1), $d/r_{c2}$ (2), or zero (3).

$$
m_i = \tfrac14\sum_j(a_{ij}s_j+b_{ij}u_{ij}\cdot v_j),\qquad
q_i = \tfrac14\sum_j(a_{ij}v_j+b_{ij}u_{ij}s_j).
$$

$$
z_i=s_i+c_0m_i+c_1v_i\cdot q_i+c_2 q_i\cdot q_i,\qquad
\Delta E_i=w_i\sum_k c_3[\operatorname{SiLU}(z_i)-\operatorname{SiLU}(s_i)]_k.
$$

Here $w_i$ is the site switch. Each channel has four learned receiver-element
coefficients initialized to $(1,1,1/2,1)$. The subtraction makes the energy
increment zero without neighbors. Squaring the summed vector and applying
SiLU **after** aggregation couples distinct neighbors and their first-shell
environments. No force head is used. Reverse propagation includes sender and
receiver packet derivatives, the switch, filter gradients and, for mode 1,
$(I-uu^\top)/|d|$. Mode 3 removes only the direction-dependent conversions,
not all vector information. The bank and the earlier pair-context ablations
are separate, mutually exclusive experiments.

**Conditioned unit messages (`--message-pass 4`).** Keep the same filters,
unit directions and coefficients as mode 1. Before forming $z_i$, map each
summed four-vector $t=(m_i,q_i)$ to $y=g t$, with
$g=(1+t^\top t)^{-1/2}$. Its norm is below one and the map is equivariant
with identity derivative at zero. Reverse uses $g(I-yy^\top)$, including
the scalar/vector cross terms and their tangents for force and stress
training. This limits the quadratic message contribution without a
discontinuous coordination count or force clipping. It does not bound
the whole energy Hessian or guarantee finite-step energy conservation.

**Tensor transport (`--message-pass 5`).** Instead of adding a separate
energy correction, first update **both** endpoints of every reciprocal
energy term. Let $Q$ denote the sender's traceless symmetric tensor in
the orthonormal P14 basis, $Y=[u\otimes u]_2$ and $[\,]_2$ the symmetric
traceless projection. For $k=0,1$ use the two scalar and vector sums
above, without the factor $1/4$. For each directed edge add the following
terms to the receiver's packet sum $M$ (all inputs on the right are
from the original sender, $f_0,\ldots,f_3$ are the four pair filters):

$$
\begin{aligned}
M_{v_1}&\mathrel{+}=f_3 Q u,\\
M_{s_2}&\mathrel{+}=f_0 s_2 + f_2(Q:Y),\\
M_Q&\mathrel{+}=f_1 Q + f_2 s_2 Y + f_3[v_1\otimes u]_2 .
\end{aligned}
$$

The reciprocal kernel now consumes $X'=X+A_Z M/\sqrt{16+M^\top M}$.
The species map has three scalar gains, a full two-by-two vector mixing
matrix shared over Cartesian axes, and one tensor gain. Start at $I/4$
or zero for shared elements when transferring a mode-0 trunk. The eight
coefficients per species have different meanings from modes 1–4. The
original switch, local energy and core remain unchanged. No extra learned
pair table or wider dense layer is needed.

Both derivatives of the reciprocal energy feed the update. The pullback
includes the normalization projection, both sender and receiver paths,
the radial filters, and the unit-direction Jacobian. The MD gathers reuse
the environment-adjoint buffer until the site reverse; the training graph
differentiates the same operations through the force and strain loss.

#### Optional second-stage context (P14, V8)

Let $s_{ik},v_{ik}$ be scalar and vector channels of the normalized
element-specific packet, $t=d/r_{c2}$, and $u_k=x_i^T T_k x_j$ the
even contraction for $k=0,1$. Replace $f_k u_k$ by

$$
f_k \left(1+\tfrac12(s_{ik}+s_{jk})\right)
\left[u_k + a_k\left((v_{ik}\cdot t)(v_{jk}\cdot t)
-\tfrac13 |t|^2(v_{ik}\cdot v_{jk})\right)\right].
$$

`--pair-context 1` uses only the first factor on $u_k$ (chemical
modulation of the pair-dependent radial response). `2` uses only the
bracket (two new trainable axial coefficients). `3` uses both. In
particular, when both local packets consist of parallel vectors only,
the old interaction cannot distinguish longitudinal from transverse
alignment relative to the bond at fixed distance. The traceless term
can. Neither proposal adds a neighbor pass, increases the receptive
radius, nor changes the 55 local inputs.

Both corrections are symmetric under endpoint exchange and $t\to-t$.
The SIMT force pass differentiates through both packets and the explicit
bond direction. With chemical gates the energy is not linear in a
receiver packet, so evaluate it directly, not via a packet-adjoint dot
product. The older tensor-core kernel is not used for these modes.

### 4.3 `B2-SplitRecip` — dual-list split

Long-range pairs are handled on a second neighbour list so the short-range
list stays dense and TC-friendly:

- `il1` (near list): $[0,\ r_{c1} + s_1)$, i.e. $r^2 < r_{c1}^2$.
- `il_far` (far list): $\mathbf{[r_{c1} - s_2,\ r_{c2} + s_2)}$, i.e.
  $r_{c1}^2 \le r^2 < r_{c2}^2$.

The skins $s_1, s_2$ overlap the lists deliberately. The Gate 0C acceptance
proof obligations are:

1. **Zero dropped pairs**: every pair with $r < r_{c2}$ appears in at least
   one list at every step between rebuilds (list ranges above are the
   contract; a pair in the overlap must be counted exactly once per list
   role, never zero or twice in the energy).
2. **Energy conservation**: $|\Delta E_{\text{NVE}}| \le 0.02$ meV/atom over
   10 ps NVE on the gated cells (split vs. unsplit reference, same process).

### 4.4 Optional scalar collective-response repair

If the gated error budget needs it, a cheap scalar collective correction
(§4 of `Loup_Foundation_Pareto.md`):

$$E_{\text{coll}} = \tfrac{1}{2} \sum_i w_i\, \chi\, \phi_i^2$$

with per-atom field $\phi_i$, switch $w_i$, and scalar susceptibility $\chi$.
It is a true scalar potential term (differentiated exactly like every other
term); it is **optional** and only adopted if it passes its own A/B gate.

## 5. Stage 3 — Readout and Long-Range

- **Trained K5 baseline**: each atom uses the same 64-column first weight
  matrix with an element-specific bias. Its 16-unit residual SiLU branch
  uses only that element's weights. This is static specialization, not
  learned top-k routing. Heads `matpes` and `omat24` distinguish two
  open DFT label sources. There is no trained OMol head in these fits.
- **[Fixed-split control](../../tools/loup_f_gate1/README.md)**:
  `--private-width 16` splits the *first* matrix into 48 shared and 16
  private columns per element, keeping both the active width and the
  downstream expert branch unchanged. It does not pool across atoms or
  change which route is used when a distant species enters the cell.
- **[Experimental overlap bank](../../tools/loup_f_gate1/README.md)**:
  `--overlap-bank 1` learns one static 64-of-128 mask per element. Each
  eight-column group chooses one of two weakly tied copies. Cluster
  per-element training gradients separately for each group, defaulting to
  the majority copy at low support. Preserve column order and jointly
  retrain the full energy model: these nonlinear features also feed the
  packet, so a frozen linear deletion score would not measure their effect.
  This restricted search does not explore arbitrary 64-column subsets.
  Neither experimental layout is the production default.
- **Additional heads** for other functionals and molecular labels are
  targets, not evidence of coverage.
  Head selection is a runtime choice; heads are calibrated per corpus, never
  silently mixed.
- **ZBL close-contact core** (Ziegler–Biersack–Littmark): short-range repulsive
  core for close contacts ($< 1.0$ Å cells are a mandatory gate), smoothly
  joined to the MLIP energy.
- **Optional D3 dispersion and SPME electrostatics** for long-range physics,
  behind the same exact-virial contract as the rest of the engine.

## 6. Gate roadmap

| Gate | Scope | Acceptance (all in-process, same-process ABBA where timed) |
|---|---|---|
| **0A** | `B2-P14+` Stage-2 packet kernel in isolation (`gate0a_b2p14`) | `--smoke`: reciprocity $K(-d)=K(d)^{\mathsf T}$, $F_{ij}=-F_{ji}$ exact, packet byte-layout exact (word 7 zeroed pre-MMA). `--bench`: sustained ≥ 3 s mirrored **ABBA** vs. 16-wide control and `B2-P8` baseline; SIMT and TC paths both verified engaged. |
| **0B** | Stage-1 dual-regime encoder (`gate0b_s1_dual`) | `--smoke`: Regime A vs. B environment agreement; $\ell_{\max}(Z)$ masking exactness (Newton III under asymmetric $\ell_{\max}$); zero-atomic replay = atomic reference gradient. `--bench`: ≥ 3 s ABBA on few-species and 89-species cells; census output (layout bytes, tile occupancy, padding waste = 0 for trace dopants). |
| **0C** | `B2-SplitRecip` dual-list (`gate0c_split_nve`) | Zero dropped pairs over gated NVE trajectories; $|\Delta E_{\text{NVE}}| \le 0.02$ meV/atom over 10 ps vs. unsplit reference; close-contact ($<1.0$ Å) cells included. |
| **1** | End-to-end single-teacher parity on trained checkpoints | Force/energy error vs. teacher on gated corpus; tensor-core signed-error check; 10 ps NVE drift. |
| **2** | Full periodic-table cells ($S_{\text{cell}}$ up to 89) | Regime A/B dispatch correctness at scale; Stage 3 experts + multi-head readout parity; sustained ≥ 3 s ABBA on A100-class hardware toward the 15–21 ns/atom-step target. |
| **3** | Long-range completion | D3/SPME (as adopted) exactness, NPT/melting regression vs. teacher. |
| **4** | Release candidate | Full physics regression suite, wheel/cubin packaging, ledger entry with Pareto numbers (ns/atom-step vs. force RMSE). |

Rules applying to every gate: gate on **trained checkpoints** (never random
weights); verify side B actually engaged (SASS/kernel census, not timings
alone); mirrored ABBA in both build orders with a fresh cache dir; sustained
runs ≥ 3 s on power-capped parts; never extrapolate a microbenchmark to
whole-MD throughput.

Tonight's workstation runner (`tools/loup_f_gate0/run_ws_abba.sh`) executes
Gates 0A–0C exactly as specified above: census → `--smoke` → `--bench` ABBA,
on `sm_89` (leto/leeloo/murphy) or `sm_86` (trillian/coraline) hardware.

## 7. Paper and repo sources

| Source | What Loup-F takes from it |
|---|---|
| `Loup_Foundation_Pareto.md` (Loup research doc) | Pareto target numbers (§1), candidate layouts, and §4 scalar collective-response repair $E_{\text{coll}} = \frac12\sum_i w_i\chi\phi_i^2$ |
| `tc_unimp_s1_kernels.cuh` (research kernel tree) | Zero-atomic backward replay idiom for Stage 1 (§3.1) |
| `tc_unimp_s2v5.cuh` (research kernel tree) | Stage-2 reciprocal bilinear kernel lineage for `B2-P14+` (§4) |
| `loupt_ws.cuh` (research kernel tree) | Workstation (Ada/Ampere) kernel idioms and dispatch patterns |
| Batatia et al., *MACE: Higher Order Equivariant Message Passing Neural Networks*, NeurIPS 2022 (arXiv:2206.07697) | Equivariant message-passing formulation; teacher `MACE-OMAT-0-M` baseline |
| Bartók, Kondor & Ceriotti, *Parallel-closed-form Gaussian processes / SOAP*, Phys. Rev. B 87, 184115 (2013) | Smooth neighbour-density / SOAP-style descriptor lineage for Stage 1 |
| Ziegler, Biersack & Littmark, in *The Stopping and Range of Ions in Solids* (1985) | ZBL universal short-range repulsive potential (§5) |
| Grimme et al., *J. Chem. Phys.* 132, 154104 (2010) (D3) | Optional pairwise dispersion correction (§5) |
| Essmann et al., *J. Chem. Phys.* 103, 8577 (1995) (SPME/PME) | Optional smooth particle-mesh Ewald electrostatics (§5) |

## 8. Explicit non-goals

- No direct-force prediction, larger-timestep, multi-timestep, multi-structure
  batching, or multi-GPU shortcuts to hit the ns/atom-step target.
- No PyTorch training path in `loupmd`; no training entry points at all.
- No silent precision reduction: TC/FP16 paths ship only behind the
  gated exactness checks of §6.
