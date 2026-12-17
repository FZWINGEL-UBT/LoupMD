# Loup-F3R — experimental contract

This document defines the intended Loup-F3R architecture variants,
conventions, and decision gates. It is an **experimental contract, not a
claim of implementation, training, accuracy, speed, or qualification**, and
it specifies no command-line interface. Any executable interface must be
documented separately, once verified. Definitions of the established
evaluation masks are not repeated here; see the ledgers under
[Provenance](#provenance).

## Reference anchor

The anchor configuration is:

- **Six local refinement blocks and three communication stages**,
  interleaved as local, local, communication, local, local, communication,
  local, communication, local. Local refinement depth does not by itself
  extend the spatial receptive field.
- A **persistent geometric anchor**: the initial equivariant density is
  retained and reused by later local blocks.
- A **single canonical parity convention** for every angular degree: one
  real-spherical-harmonic ordering and normalization, explicit inversion
  parity per irreducible representation (including opposite-parity
  intermediate channels where a variant uses them), canonical
  Clebsch–Gordan couplings, bond-frame rotations, Cartesian tensor
  conversion, and pullbacks. Per-degree legacy axis conventions are not
  carried over.
- **6 Å initial cutoff**.
- Reference capacity, as in `Config` in
  [`src/loup_f3r/engine.cuh`](../../src/loup_f3r/engine.cuh): channel
  widths by degree $\ell = 0\ldots4$ of $\{256, 96, 64, 32, 24\}$
  (256 + 288 + 320 + 224 + 216 = 1304 state components per atom),
  chemical width 128, and rank 24 independent projections per irrep for
  tensor products.
- Narrow capacity, as in `Config::narrow()` in the same header: widths
  $\{8, 4, 4, 3, 2\}$ (79 state components per atom), chemical width 8,
  rank 2.

## Variants R1–R6

All variants share the anchor depth, cutoff, chemical embedding, and
readout unless a capacity-matched control is stated explicitly; disabling
a feature must not be confounded with removing its parameters silently.
Communication below means transport of *sender state* between atoms; a
receiver always builds its own directional density from geometry and
species.

| Variant | Communication | Joint endpoint products |
|---|---|---|
| R1 | **Purely local.** No sender state is transported — no attention, edge-conditioned energy, hidden scalar sender projection, or retained P14 interaction. | No |
| R2 | **Scalar sender context only.** Only invariant scalar sender context is transported; no sender directional or tensor state reaches the receiver. | No |
| R3 | **Static tensor transport.** Directional/tensor sender state is transported with a static operator that is not conditioned on the endpoint environments. | No |
| R4 | **Endpoint-conditioned dynamic tensor transport.** The transport operator depends dynamically on the endpoint environments. | No |
| R5 | **Static tensor transport plus joint endpoint products** (R3 communication, plus explicit joint products of the two endpoint states). | Yes |
| R6 | **Both**: endpoint-conditioned dynamic tensor transport plus joint endpoint products. | Yes |

R3–R6 thus form a factorial study: \{static, dynamic endpoint\} ×
\{joint products off, on\}.

## Energy, forces, and stress conventions

Schematically, an atom's equivariant density is

$$
A_{i,n\ell m} = \sum_j f_c(r_{ij})\,
R_{n\ell}(r_{ij}, Z_i, Z_j)\, Y_{\ell m}(\hat r_{ij}),
$$

followed by local refinement of the atomic state and, at communication
stages, a sender-state transport contribution restricted per variant
above. The total energy is

$$
E = \sum_i \sum_t E_i^{(t)} \;+\; \sum_i E_0[\mathrm{head}, Z_i] \;+\; E_{\mathrm{ZBL}},
$$

where $t$ indexes readout depths contributing local energies, $E_0$ is a
fixed per-atom offset for the selected head and species, added **once per
atom**, and $E_{\mathrm{ZBL}}$ is the short-range pair core, counted
**once** in the total. Forces are conservative,

$$
\mathbf F_a = -\frac{\partial E}{\partial \mathbf R_a}.
$$

The strain output is defined as $+\partial E / \partial(\text{deformation})$,
upper triangle with no factor of two, in component order
xx, yy, zz, xy, xz, yz, in eV; stress is strain divided by cell volume,
$\sigma = \text{strain} / V$. These are the output conventions of
`Output` in `engine.cuh`.

## Decision gates

### Research threshold (vs. B0)

B0 is the V35 P14 control. For a candidate at matched exposure and
protocol, with $\Delta_X = \mathrm{RMSE}_X(\text{candidate}) -
\mathrm{RMSE}_X(\mathrm{B0})$ in meV/Å (force-component RMSE on the
established full development masks):

- $\Delta_{\text{general}} \le -5$ meV/Å (general OMat24),
- $\Delta_{\text{rare}} \le -10$ meV/Å (rare contacts),
- $\Delta_{\text{low}} \le +2$ meV/Å (low-force MatPES non-inferiority
  margin; a research threshold, not a claim of improvement).

Energy and stress metrics must not systematically degrade. Accuracy alone
does not authorize scaling: a scale-up decision additionally requires
demonstrated small-cell physics improvement, or an isolated, actionable
cause for any remaining physics failure. Before any screen, the mandatory
numerical checks must pass: translation invariance, proper-rotation
equivariance, reflection/parity behaviour, permutation invariance,
periodic-image consistency, energy–force and strain finite differences,
and smooth cutoff crossings — with no tolerance relaxation for the new
architecture.

### Production promotion gate (separate and stricter)

No production promotion without **every** required start passing the
fixed-step gate: physical PE+KE excursion $\le 0.02$ meV/atom over a
1 fs, 10 ps trajectory (10,000 steps), with **no damping** (and no
shadow-energy substitution, and no removal of failed starts). More
expensive integrators, if reported, are separate diagnostics with all
force evaluations counted; they do not replace this gate.

## Provenance

Original Loup-F ledgers (relative paths, same repository):

- [Pretraining ledger](../loup_f/PRETRAINING_LONG.md)
- [Stability results](../loup_f/STABILITY_RESULTS.md)
- [Training throughput](../loup_f/TRAINING_THROUGHPUT.md)
- [Scale results](../loup_f/SCALE_RESULTS.md)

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
