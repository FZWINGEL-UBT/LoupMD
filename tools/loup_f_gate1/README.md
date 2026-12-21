# Loup-F Gate 1 — Native CUDA Trainer, Ridge diagnostic & Hybrid Protocol

Pure C++/CUDA, blocked SOAP. Zero PyTorch. Binaries (Makefile, `ARCH ?= sm_120`, override e.g. `ARCH=sm_89`):

| Binary | Build | Role |
|---|---|---|
| `bin/loup_f_train` | FP32 trainer | Gate-1 training / strict checkpoint evaluation / hybrid transfer |
| `bin/loup_f_train_f64` | `-DLOUPF_F64` | FP64 gradcheck suite + FP64 trainer |
| `bin/gate1a_ridge` | FP32 ridge diagnostic | P16+coll nested-feature ridge screen (separate owner; see its `--help`) |

```bash
make -C tools/loup_f_gate1 ARCH=sm_120        # WSL only; git only from Git Bash
```

Local RTX 5060 Ti rule: **every** GPU process runs under
`python3 /mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py run --purpose "..." --wait-minutes 240 -- <cmd>`
(check `--cpu-only` before heavy local CPU). No local timings/VRAM claims — the trainer prints
wall-times only with opt-in `--timing` (off by default).
The train timer includes shuffling, upload and completed optimizer steps, not
setup or EMA validation. On RTX 4000 Ada, 4,096-frame direct V4 training was
2.04× faster for MatPES and 2.17× faster for OMat24 than `67bbd59`. See
[training throughput and numerical checks](../../docs/loup_f/TRAINING_THROUGHPUT.md)
for workload, whole-call measurements and FP32 run-to-run variation.

`--data-threads N` (1–64, default 1) uses at most N host threads for
ExtXYZ decoding and neighbor/ZBL preparation, including validation and
checkpoint evaluation. Select a count within the CPU allocation. Frame
order, vocabulary construction, reference energies and optimizer order
stay serial. `--timing` reports `[Data]` read/setup, preparation and
fresh-fit standardization separately from training. Standardization
still uses the complete TRAIN set in file order. No additional GPU
processes are started.

## Cavity (experimental LOUPFV49)

Run from the repository root on a reserved CUDA host. Replace `sm_89` with
the GPU architecture and `dft` with your source name. Supply labelled
ExtXYZ in eV and Å, including stress in eV/Å³, or set `--wS 0` if absent.
A fresh fit needs **no other model**. Repeat `--train-head NAME=FILE` for
a second method, using a distinct name.

```bash
make -C tools/loup_f_gate1 ARCH=sm_89 bin/loup_f_train bin/loup_f_forces
trainer=tools/loup_f_gate1/bin/loup_f_train
$trainer --f4 G --train-head dft=train.xyz --epochs 1 --batch 16 --save-ckpt first.loupf
$trainer --load-ckpt first.loupf --train-head dft=train.xyz --epochs 1 --save-ckpt next.loupf
$trainer --load-ckpt next.loupf --valid-head dft=valid.xyz
```

`G` is the full model: two angular contrast banks with dispersion,
short-range chemical reconstruction and transverse vector/tensor transfer.
Controls: `A` local only; `B` contrast with scalar reconstruction;
`C/D` monotone/degree-balanced ridge instead of contrast; `E/F` add
transverse transfer to `B/C`; `H` is the v2 control with 16 regression
channels, pooled response Gram, eight communicated innovations and
degree 1–4 projected overlap instead of transverse transfer.

V49 uses centered blocked SOAP and cautious Adam, fresh TRAIN-only
element references by method, fixed scale and no fitted site statistics.
For a matched study only, adding `--load-ckpt anchor.loupf --seed SEED`
**with** `--f4` requires the original unfrozen V42 epoch-zero fit at that
seed. It preserves vocabulary, method weights and E0, not trunk weights.
Legacy degree limits are metadata only; V49 uses degrees through four
for every species. For a V49 **continuation or evaluation**, omit `--f4`.
Continuation restores live and EMA weights, not optimizer moments or
the data schedule. Evaluation uses EMA. See [MD usage](../loup_f_md/README.md#cavity-loupfv49).
The supported V49 format is spline revision 1. Revision 0 used discontinuous
radial functions; its checkpoints are rejected and must be retrained, not
retagged.

## Modes (`loup_f_train[_f64]`; `--help` prints the same summary)

| Mode | Invocation | Behaviour |
|---|---|---|
| Gradcheck | `--gradcheck` (FP64 binary, no other flags) | 10-case FP64 FD/O(3)/Newton-III suite including shifted ZBL, private columns, overlap bank, cross-radial features and wider readout, plus production-width FP32 vs FP64 gradients |
| Selftest | `--selftest` (no other flags) | Targeted regressions: CLI strictness, extxyz malformed/unwrapped, exactly-once weighting, swapped head/species-order transfer, freeze-S1 identity + live updates, NaN-metric rejection |
| Smoke | `--smoke` | **Only** mode using synthetic data. Trains, checkpoint reload parity, Gate0A parity, Stage-B freeze/clone sub-test at `--lr-final`. Default save paths `smoke_test.loupf`/`smoke_best.loupf` are refused if they already exist (pass explicit new paths to override) |
| Fresh train | `--train-head …` (+ optional `--valid-head/--test-head`) | Dataset-defined vocab; standardization + per-head e0 fitted on train; scale = `--scale` or train force RMS |
| Hybrid transfer | `--init-trunk CKPT --init-head dst=src` | Target vocab from datasets; transfer by Z and head **name** (see below) |
| Checkpoint eval | `--load-ckpt CKPT --valid-head/--test-head …` (no `--epochs`, or `--epochs 0`) | **Eval-only**: checkpoint vocab+geometry read **before** datasets; EMA metrics at loaded weights; no writes |
| Resume | `--load-ckpt CKPT --epochs N>0 --train-head …` | Continues training from checkpoint (checkpoint config still governs architecture/geometry; `--freeze-s1` may be reset) |

Strict CLI: unknown flags, missing values, duplicate singletons, non-finite/out-of-range numbers
and invalid combinations are hard errors (exit 1 + usage). Nothing is silently ignored or defaulted
to synthetic data.

`--smoke` requires exact live and EMA weight round trips and matching checkpoint
metadata. It checks the sum of absolute changes in validation E and F RMSE
(meV/atom and meV/Å) against `<1e-5` using FP64 EMA evaluations before and after
reload. Native metrics must be finite; `native_FP32_diff` is diagnostic because
FP32 atomic reductions can vary even with identical weights.

## Exact CLI config names

Datasets/heads (all repeatable; the **same head name may repeat across files**, e.g. 3 teacher heads × 6 files):

```
--train-head NAME=PATH   --valid-head NAME=PATH   --test-head NAME=PATH
--head-weight NAME=W     --init-head DST=SRC      --lmax-z Z=L   (L in {2,3,4})
--load-ckpt PATH         --init-trunk PATH
--save-ckpt PATH         --save-best PATH         --check-gate0a-parity
--smoke                  --selftest               --gradcheck    --timing   --help
```

Architecture/geometry (rejected with `--load-ckpt`; `--scale` also rejected with `--init-trunk`):

```
--s1-kind {0,1,2}  --s1-regime {0,1,2}  --p-dim {0,8,14,16}  --sw-mode {0,1,2}   --coll {0,1}
--tail-k 0..8      --tail-rc R          --basis-r2 {0,1}      --warp1 X  --warp2 X
--zbl {0,1,2}      --rc1 R              --rc2 R
--k2 1..6          --H1 1..64           --H-exp N             --freeze-s1 {0,1}
--private-width {0,16}
--overlap-bank {0,1}
--extra-gaunt {0,1}
```

Kernel-array bounds behind `--H1`/`--k2`: the S1 atom kernels use local arrays `h1[64]`,
`dh1_pre[64]`, `hat_h1[64]` (⇒ `H1 ≤ 64`) and projection arrays `V1[3][6]`, `Q1[5][6]`, `O1[7][6]`
(⇒ `k2 ≤ 6`).

With default flags `--private-width 0 --overlap-bank 0 --extra-gaunt 0`,
the first weight matrix `W1` is shared across all species. Biases and the
subsequent `--H-exp` branch are already element-specific.

`--extra-gaunt 1` requires S1-B, `--k2 5` or `6` and shared `W1`. It adds
nine cubic scalar features formed from the higher radial channels of the
vector and quadrupole projections, not nine neurons. This changes the
input dimension from 55 to 64 and requires LOUPFV7. In contrast,
`--H-exp 32` doubles the width of the existing dense residual readout
without changing the local inputs. Both choices have native warp paths
for P14 with `--H1 64` and can be used together. Trunk transfer requires
matching feature and readout dimensions.

`--H-exp 160` with shared W1, S1-B P14, `--H1 64 --k2 5 --extra-gaunt 0`
selects the wide warp readout in training and MD. Each atom evaluates
only its central element's block. With 83 elements, two heads and the Reg1
arithmetic-switch recipe, this gives 1,010,909 parameters. It does not
increase the edge count or add neighbor passes. The width exceeds the
default SOAP dimension limit of 128, so only the 64-row side is preconditioned.

`--pair-context` is an opt-in P14 interaction (LOUPFV8 for nonzero
modes, shared W1, `--extra-gaunt 0`). `1` modulates the two even
element-pair channels separately with scalar features of **both** local
environments. `2` adds two learned traceless bond projections between
vector features on opposite sites. `3` combines them. The default `0`
keeps the existing bilinear interaction. Transfer between two P14 models
requires matching modes. These switches do not change the cutoffs.

`--message-pass 1` adds a second neighbor aggregation and nonlinear local
energy readout to shared S1-B, regime 1, P14 with an arithmetic or product
switch. Use `2` for displacement divided by the cutoff instead of unit
vectors, or `3` to suppress scalar/vector conversion but retain like-to-like
messages. Mode `4` uses unit directions with a smooth bound on each summed
scalar/vector channel before site readout. Mode `5` instead updates the
three scalars, two vectors and quadrupole **before** the reciprocal energy
calculation. This is a second interaction, not a wider readout. The
default `0` keeps the original model and checkpoint bytes.
Modes `6`–`8` replace the pair term by four independent scalar, vector
and tensor moment channels (`--sw-mode 2`). Mode `7` adds coordination
conditioning. Mode `8` also weights incoming neighbors by a learned
function of the directed sender and chemical radial value; normalize by
a smooth shell mean including the central self weight. Unlike a discrete
top-k selection, both the numerator and normalization remain smooth at
the cutoff. Modes `7` and `8` also accept ordered filters. Mode `8` and
combined ordered banks use LOUPFV13. Plain S1-B modes 1–7 use LOUPFV9.
S1-D accepts `--message-pass 5` (fixed element-specific transport)
or `9` (environment-conditioned transport) with switched P14 and no
Relay or pooled tensor rank. With shell phase 0 these save LOUPFV28
without site factors and LOUPFV30 with them. Mode 9 uses the same
bounded incoming scalar/vector/quadrupole field as mode 5, but learns
a 16×13 matrix per receiver element. Local/incoming dot products and
incoming norms condition scalar shifts and mixing of like irreps before
the reciprocal energy. A zero incoming field leaves the packet unchanged.
Use the same S1-D configuration with mode 0 for the no-transport control.
A mode-0 trunk lifts into either transport model with zero initial update.
`--message-pass 10` on S1-D with `--p-dim 14 --sw-mode 2` replaces
the reciprocal pair term with a [receiver field energy](../../docs/loup_f/ARCHITECTURE.md#nonlinear-field-energy-v31-experimental).
The second shell is still equivariant through the quadrupole. Use
`--site-rank 0`, `8`, `16`, `32` or `64`; no Relay, shell phase or
pooled rank. Train as a new model: a pair-energy checkpoint cannot
supply this readout. The trainer saves LOUPFV31, not a Gate0A pair.
`--message-pass 11` (LOUPFV33) retains mode 9's reciprocal energy
but learns independent [message filters](../../docs/loup_f/ARCHITECTURE.md#independent-transport-filters-v33-experimental).
Use the same S1-D, with fixed support or `--shell-phase 4`.
All message modes are incompatible with private experts, the
overlap bank, extra Gaunt features, pair context, collective or tail terms.
See [equations and controls](../../docs/loup_f/ARCHITECTURE.md#second-message-pass-p14-v9).
Do not specify the flag with `--load-ckpt`; transfer of stage two requires
the same mode except for `0` → `5` or S1-D `0` → `9`/`11` (zero new
residual gains), or S1-D `9` → `11` (copy both radial blocks from the
shared one) via `--init-trunk`. This applies to shared elements; the
target E0 is still refit. The frozen gate-0 kernel probes only the reciprocal pair
branch; use `loup_f_md --mode check` for end-to-end force and stress parity.

### Matched objectives and initialization

Training-only choices do not change checkpoint formats, EMA evaluation,
the conservative force law or the definition of reported RMSEs. Omit the
options below for the original quadratic, frame-reduced stress loss.
`[Recipe]` records the effective settings. For the weighted analogue of
[Wu et al., Eq. S29 and Table S1](https://arxiv.org/abs/2612.16718) use:

```
--loss-shape absolute --stress-unit virial-atom --force-reduction atoms
--force-sites 0 --wE 20 --wF 20 --wS 5
```

* `--loss-shape squared` squares energy error per atom, each of six
  independent stress or virial errors and force components (site squared
  norm divided by three). `absolute` uses scalar absolute values and the
  **Euclidean norm of each site's three-vector**, not component MAE. At
  exact agreement the subgradient is zero. Average the six tensor
  components once each. Nondefault modes exclude Huber and paired losses.
* `--stress-unit stress` divides virial errors by volume (eV/Å³);
  `virial-atom` divides by atom count (eV/atom). Energy is always per
  atom (eV/atom); force errors are in eV/Å, before applying the loss.
* `--force-reduction frame` sums the labelled frame terms. Divide the
  sum of site penalties in each frame by its own atom count or by the
  fixed `--force-sites N` when N is positive. No site is sampled.
  `atoms` requires `--force-sites 0`: multiply the energy and tensor
  sums by B over the corresponding labelled frame count, and the sum of
  force penalties by B over all force-labelled atoms. B is the actual
  batch size, including a partial final batch. Missing terms are skipped.
  Counts are unweighted; apply each head × frame weight once.
* This gives **B times** the labelled batch mean before the unchanged
  global norm clip of one. This is not the paper's optimizer. Under
  centered blocked SOAP + cautious AMSGrad, `--soap-refresh 8` instead
  of 32 isolates basis refresh; `--soap-lr-mult 1` instead of 1.5 at
  unchanged refresh isolates the matrix-to-fallback step ratio.

To compare treatments on a **new TRAIN subset**, first create an unfrozen
V42 anchor with the ordered V35 geometry below, `--site-joint 1
--pair-noise 0.1 --init-only --train-head omat24=TRAIN.xyz --seed 42
--batch 128 --save-ckpt anchor.loupf`. Use a new path and no other split,
external scale, load, transfer, schedule or loss options. This fits E0,
force scale and feature statistics on TRAIN, writes identical initial
live and EMA values and exits before optimizer registration. Then train
from that anchor with `--load-ckpt anchor.loupf --epochs N`, the same
seed and TRAIN set, and one of `--ace-backbone 1`, `--mirap-s 1` or
`--mirap-m 1`. Both MIRAP tiers take the vocabulary and E0 only and
compute their own S12 once.
For **already paired** runs, load the appropriate V44, V46 or V47 epoch-zero
file directly, without growth flags. This retains the original frozen
statistics and restarts the optimizer, not a continuation of its moments.

`--save-epochs PREFIX --save-epoch 32 --eval-every 32` with explicit
`--epochs` saves only epochs 0 and 32. The selected epoch must be an
evaluation epoch. `--save-ckpt PATH` still writes the final state.
Without `--save-epoch`, per-epoch snapshots still require `--eval-every 1`.

`loup_f_forces CHECKPOINT HEAD PANEL.xyz --energy-residuals NEW.csv`
also writes signed predicted-minus-labelled eV/atom (`frame,atoms,residual_eV_atom`)
from the same EMA pass. Supply energy labels in addition to forces. The
ordinary force CSV stays on stdout. Never use development or validation
residuals to fit reference adjustments.

### Standalone FACTO-S reconstruction (experimental LOUPFV48)

Use `--facto-s 1 --load-ckpt G-42/epoch-0.loupf --seed 42 --epochs N`
with the same training, validation, draw and optimizer options as T, or
the matching single-source epoch-zero anchor. This creates a **new model**.
Only the ordered species, source names, source weights and E0 are retained.
The anchor's live and EMA weights must both match the original V42 seed.
To evaluate or resume V48 omit `--facto-s`; do not combine this switch with
MIRAP, ACE, `--init-trunk` or Loup feature flags. Expect
`[S1] FACTO-S=1 reconstruction`, `zbl=4` and no S12 calibration.

This is a native reconstruction of [Liu et al., §2.1, §4.1, Table A1,
Appendix Notes 1–2](https://arxiv.org/pdf/2611.03276v2), not an upstream
checkpoint, an optimizer reproduction or the [Hu et al. FACTO-ACKS2
electrostatic potential](https://arxiv.org/abs/2612.23832). There is no
charge model. The v1.5 inference optimizations are not a different backbone.

* Five blocks use scalar width 384, three 128-wide groups and tensor widths
  128, 64, 32, 16 at degrees 1–4. The spherical harmonics have unit integral
  norm. All blocks share 32 Gaussian radial functions (centers `k/31`,
  width `2.5/31` on `r/6`) and the C³ envelope `χ=f6(1−f1)`. With
  `φ=χ Gaussian`, use `ρ=χ SiLU(Wρ φ+bρ)` and `ξ=Wξ φ`, not a softmax.
  Tensor injection uses the sender's current attention output; feedback
  contracts two independent channel projections of the incoming normalized
  tensors. No optional tensor transport. Block 1 starts at zero tensor
  state, so it uses one affine scalar update without the redundant constant
  feedback factor. Block 5 updates only scalars. Each increment has scale
  `1/√40`.
* Explicit reconstruction choices where the paper does not supply a table
  or constants: fixed 31 inputs are group, period and s/p/d/f one-hot
  indicators plus `Z/89` and [Cordero radius](https://doi.org/10.1039/B801115J)
  divided by 2.60 Å. He uses s; La–Lu and Ac use f and the group-3 slot.
  The input map is affine with SiLU. Coupled RMS uses `ε=1e−8`, unit
  initial gains per channel, and tensor denominator
  `√(mean_D h² + mean_m T² + ε)`. Attention output has width 384;
  U and V preserve each degree's width. Scalar projections have zero-initial
  biases (including the injection precursor), except ξ and the energy
  projection. Tensor maps have no biases. Matrices use independent normal
  entries with standard deviation `1/√fan_in`. The fixed screened core
  follows [MatGL NuclearRepulsion](https://github.com/materialyzeai/matgl/blob/12de876b2a4a557142bc07ffc9e9e95fe24d105b/src/matgl/layers/_zbl.py)
  with the `p=3` polynomial `1−10x³+15x⁴−6x⁵`, `x=r/6` below 6 Å.
* Only Eq. 12 depends on the source. Each source has one bias-free
  1,920-vector (same initial draw for every source), species scales
  initialized to one and shifts initialized to zero. Subtract the same
  network's isolated state at each depth, **including its gradients**.
  Hence an isolated atom has energy `E0 + shift`; the last additive scalar
  bias cancels. Training targets exclude E0 and the core exactly once.
  Forces and all six strain derivatives come from that same energy.
* With `S` species and `H` sources, the 2,640-byte configuration is followed
  by head and E0 metadata, parameter count and FP64 live and EMA arrays.
  There are `4251136 + H*(1920 + 2*S)` parameters. The final arrays are
  `w[H,1920]`, `scale[H,S]`, `shift[H,S]`. T uses 277 two-sided SOAP
  tiles (up to 128 by 128, 4,236,416 matrix entries); biases, RMS gains and
  output parameters use cautious Adam. There is no learned edge state.
  FP32 training reuses one arena across primal, mixed and validation passes:
  the mixed floating tape is `91200*(N+S) + 1334*E + 2*S*H` scalars for
  `N` atoms and `E` directed edges (at least one reserved pair), plus
  `3*(N+S)+3+5*E/2` integers. This excludes batch, model, BLAS and optimizer
  storage. Physical frame sizes, not independently padded CSR capacities,
  drive the allocation.
* The fit and MD use FP32 cuBLAS in pedantic mode (no TF32). The query,
  key and value projections sum four 96-term SGEMM partials in FP64 for
  both primals and tangents. The partials occupy not-yet-produced gate
  buffers, with no extra tape. The coupled RMS, radii, Gaussian slopes
  and final force and virial contractions use FP64 locally to limit
  cancellation in the stress loss. The reference path uses FP64 throughout.

### Standalone MIRAP-M (experimental LOUPFV47)

Use `--mirap-m 1` **instead of** `--mirap-s 1` on the same initial V42
archive and matching seed. The two switches are mutually exclusive.
Load the resulting V47 **without either switch** for reuse or evaluation.
Expect `[S1] MIRAP-M=1` and `zbl=3`. The calibration population, S12
rule, 6/5 Å lists, S26 repulsion, frame gate, E0 and source-specific output
conventions are identical to the S tier below. This tests the published
M architecture, not the published optimizer or pretrained potential.
See [Wu et al., S1, Table S2](https://arxiv.org/abs/2612.16718),
[released presets](https://github.com/mushroomfire/mirap/blob/v1.0.0/mirap/presets.py)
and [OMat24 M input](https://github.com/mushroomfire/mirap/blob/v1.0.0/examples/omat24/input-m.toml).

* Widths `[24,12,10,8,6]` give 220 moment components through degree four
  plus two smooth coordinations. Probe counts are `[4,4,2,2]`. The 393
  fitting inputs are 24 scalars, 133 independent degree-one/two Gram
  entries, 162 probe bispectra, 16 coupled 211 norms, 14 degree-three/four
  diagonals, 42 same-channel triples (222, 112, 123, 233, 134) and both
  coordinations. The center embedding adds 32 inputs. The eight experts
  each have two full width-256 layers. No Loup features or messages.
* With `S` species and `H` sources, there are `1400448 + S*(264 + 649*H)`
  parameters. The 2,632-byte configuration is followed by head and E0
  metadata, 393 means and 393 inverse spans (FP64), the parameter count,
  live and EMA arrays. The parameter order follows V46, extending M1–M3
  and V1–V3 to M1–M4 and V1–V4. Each expert matrix uses consecutive
  128-column slabs `[expert, slab, input, 128]`. Biases stay contiguous.
  Neither this storage order nor the optimizer blocking removes connections.
* For blocked SOAP each slab of W1 is partitioned into 99/98/98/98
  descriptor rows and 32 embedding rows, W2 into 128/128 rows. Both
  dimensions stay at most 128. All four probe matrices are optimized
  with SOAP. The fallback stays cautious Adam, including the two linear
  readouts. Before the first update the readouts are zero, so upstream
  gradients start at zero. The first update is not a test of expert
  divergence.

### Standalone MIRAP-S on the two-source corpus (experimental LOUPFV46)

Use `--mirap-s 1 --load-ckpt G-42/epoch-0.loupf --seed 42 --epochs N`
with the same training, validation, draw and optimizer options as T. Substitute
the corresponding seed and G archive for each paired run. This **starts a
new model**: only the species and source order, source weights and E0 are
retained. The loader requires the matching V42 live and EMA initialization.
No P14, ACE, residual force scale, fitted G features or pretrained MIRAP
weights enter the fit. Do not combine with `--init-trunk`, ACE growth or
Loup architecture flags. To resume or evaluate V46, use `--load-ckpt`
**without** `--mirap-s`; the frozen normalization and trained weights load
from that archive. The marker is `[S1] MIRAP-S=1`.

This implements [Wu et al., arXiv:2612.16718](https://arxiv.org/abs/2612.16718),
Supplement S1A–C, F–G and Table S2,
[OMat24 S input](https://github.com/mushroomfire/mirap/blob/v1.0.0/examples/omat24/input-s.toml).
It tests the architecture, **not** the paper's training recipe. The active T
vocabulary has 83 species. Each source selects its own W and V output rows
and fixed E0 for a center; it does not change hidden features. Labels, loss,
blocked SOAP, cautious Adam, schedule and EMA are the native matched recipe,
without Muon, per-epoch reference corrections or final reference refit.

* One full directed 6 Å list, with 5 Å angular support inside it, uses nine
  Chebyshev functions, cosine envelopes and four FiLM modes per list. The
  sender selects the radial response. All centers use widths `[16,8,6,4]`,
  Schmidt harmonics through degree three and both smooth coordinations.
  `[Work] s1_edges` counts the 6 Å list; `s2_edges=0` is intentional.
* The 119 inputs are 16 scalars, 57 independent degree-one/two Gram entries,
  16 normalized Gaunt bispectra from probes `[2,2,1]`, four 211 coupled norms,
  four degree-three diagonals, 20 same-channel triples and both coordinations.
  S12 uses the **initial** atom mean and inverse range, not a standard
  deviation. As in [v1.0.0 model.py](https://github.com/mushroomfire/mirap/blob/v1.0.0/mirap/model.py),
  a range at most `1e-8 * max(1e-30, largest_range)` uses scale one.
  `[MIRAP]` reports seconds, frame count, atom count and the ordered ordinal
  FNV fold. With parent draws the pass takes the ascending union of eligible
  ordinary and mandatory TRAIN ordinals exactly once (no replay, excluded
  siblings, validation or test rows). Other fresh fits use all TRAIN once.
* A learned 32-vector for the center is appended before two width-128 SiLU
  layers. The same eight softmax weights mix both layers' matrices and
  biases. These weights come from the **frame's** mean of a separate learned
  16-vector per species, through a 32-wide SiLU gate. Experts start as eight
  copies of one Gaussian draw per layer. Biases and both output rows start
  at zero, so the initial learned residual is zero. Geometry gradients pass
  through S12 and both normalizers, not through the discrete composition.
* The analytic repulsion is S26 with the GPUMD radii, 0.7 typewise factor
  and 2.5 Å cap. Mode 3 uses the published code's inverse screening factor
  `2.134563`, not the reciprocal of the rounded number in the paper. No
  short-range distance remapping (S27). The labels have this core removed
  once; force export and MD restore it once.

`LOUPFV46` uses a 2,624-byte configuration followed by the usual head and
E0 metadata, then 119 means and 119 inverse spans (FP64), the parameter count,
live values and EMA values. The native 345,926-parameter layout on T is:
radial then angular `[Gamma, Lambda, gamma, beta, u]`, shared `M1,M2,M3`,
`V1,V2,V3`, center embedding, gate embedding, gate weights and biases by
layer, expert W1/b1/W2/b2, then head-major element W/V rows. See `mirap.cuh`
and `mirap_fit.cuh`. The first expert matrix is blocked at the 119/32 input
boundary for SOAP. This is not a reader for published MIRAP potential files.

### Octupole and hexadecapole orientations (experimental LOUPFV45)

Use `--ace-backbone 1 --ace-high 1` with the signed V42 G initialization,
matching `--seed` and positive `--epochs` as for V44. Omit **both**
switches to evaluate or resume V45. This is a separate hypothesis about
relative orientations missing from V44's learned products, not a change
to the S1 radial basis, cutoff or P14. All 778,123 V44 parameters,
including the original low-degree ACE branch, are retained.

Each of eight additional ranks learns independent species-conditioned
projections of the raw S1-D vector `x`, quadrupoles `Q,R`, octupole `O`
and hexadecapole `H`. Apply V44's `z/sqrt(1/16 + z:z)` to each one
independently, and use the same scalar gate formula with a new scalar
projection. The Cartesian representations are Frobenius-isometric in
the original real harmonic basis. For symmetric traceless projection
`STF`, repeated Cartesian indices summed:

```
T_ij = O_ijk x_k
D_ij = H_ijkl Q_kl
M    = STF((QR+RQ)/2)
P_ij = STF(2 H_iabc H_jabc + sqrt(75/28) O_iab O_jab)
HHH  = 2 H_ijkl H_klmn H_mnij
phi  = g * [T:Q, D:R, P:Q, HHH, T:D, D:M, P:M, P:D]
```

The two contributions to `P` each have expected squared norm 5/21 for
isotropic unit input in the respective irrep; they are not fitted scales.
The pure degree-four cubic `HHH` is odd in `H`, unlike the Gram matrix.
The center's checkpoint `sp_lmax` applies before projection **and**
in reverse. For 2 no new products are supported; for 3 only slots
0, 2 and 6 are supported (including `P:M`); for 4 all eight are
supported. An unlike neighbor cannot raise the center's degree limit.

V45 appends `[species,8,34]` in the order `x6,Q6,R6,O4,H2,s10`, then a
row-major `[64,80]` mixer; G has 805,819 parameters. Each role uses
inverse square-root fan-in Gaussian initialization, with a new species
stream seeded by seed XOR `(0x94d049bb133111eb * Z)`. The mixer starts
at zero, preserving the original G lift. Both blocks train via blocked
SOAP. The mixer adds its output to the same standardized site input
as V44, before the V42 exchange; there is no second standardization.
See [Drautz (2019)](https://doi.org/10.1103/PhysRevB.99.014104) for
density products and [Batatia et al. (2022)](https://arxiv.org/abs/2206.07697)
for equivariant products; the eight contractions and normalization here
are specific to this experiment.

The signed G-42/43/44 growth controls kept the V44 live and EMA prefixes,
E0 and normalization byte-identical. Seeds 43 and 44 each changed all
5,120 high mixer entries and none of the 22,576 added species coefficients
on update one; all six projection families moved by update two. V45
reload preserved the trained checkpoint byte for byte. The mixed-degree
synthetic gradcheck excites every supported role, checks inactive role
gradients are exactly zero, and measured high role/mixer FP32 vs FP64
relative L2 errors of `2.33e-6` and `1.80e-6`. These are derivative
controls only, not a measured improvement over V44.

### Learned angular density products before site communication (experimental LOUPFV44)

For a matched G control use `--load-ckpt G-42/epoch-0.loupf --seed 42 --epochs N`
with the same training options in both arms. Add **only** `--ace-backbone 1`
to grow the V44 arm. In particular use the same parent order, draw seed and
training exposure; see [parent cycling](../../docs/loup_f3r/PARENT_DRAW.md).
The native guard checks for an unfrozen V42, matching live and EMA, and exact
regeneration of **every** original FP32 weight at that seed (G pair noise 0.1).
Verify the archive SHA separately: regeneration does not authenticate E0,
standardization or provenance. For an existing V44, load without the growth
flag. Trained tails are retained. `--init-trunk` is not a V44 import path.

This replaces neither the site network nor its communication. Each atom uses
the original S1-D ten scalar, six vector and six symmetric traceless quadrupole
densities. At each of 16 ranks the central species learns independent projections
`x,y,Q,R,s` (six coefficients each for the first four, ten for the scalar).
Normalize each angular projection separately by `sqrt(1/16 + z:z)` using the
Euclidean or full Cartesian Frobenius metric. Put `M=STF((QR+RQ)/2)` and
`g=1+s/sqrt(1+s²)`. In rank-major order the eight features are

```
g * [x·y, Q:R, x·Qy, x·Ry, M:Q, M:R, (Qx)·(Ry), M:M].
```

These are selected learned density contractions through fourth order, **not**
a complete ACE basis (Drautz, [Phys. Rev. B 99, 014104](https://doi.org/10.1103/PhysRevB.99.014104);
compare Batatia et al., [MACE](https://arxiv.org/abs/2206.07697)).
A dense 128×80 matrix adds them to the *standardized* input before V42
projection, neighbor exchange and P14 emission. No extra edges or cutoff
changes. Each reverse includes both the density and standardization paths;
the new branch uses the raw density, not the standardized adjoint.

On disk, `LOUPFV44` requires V42 site communication, no angular transport
and the additional ACE bit. After the unchanged V42 parameter prefix, both
live and EMA append `[species,16,34]` in the projection order above, then
`[128,80]`, row-major. For G this is 722,731 + 45,152 + 10,240 = 778,123
parameters. Roles use species-local normalized Gaussian draws from seed XOR
`(0xd1342543de82ef95 * Z)` with inverse square-root fan-in. Only the mixer
starts at zero: the lift leaves the potential unchanged, its first gradient
trains the mixer, and subsequent updates also train the projections. The
mixer and per-species roles are separate blocked SOAP groups. Neither
evaluation nor optimization skips the branch at zero.

On the signed G-42, G-43 and G-44 archives the copied prefixes, live and
EMA, matched byte for byte. The two one-batch controls (43/44) changed
all 10,240 mixer entries and **no** projections on the first update;
all five projection groups changed by the second. Reload of trained
V44 preserved the complete checkpoint. The lift guarantees functional
identity, not bitwise reproducibility of the packed FP32 training
reductions: on start32 MatPES validation the lift/control component
RMS was `9.67e-8` eV/Å versus `1.09e-7` for a control self-repeat.
The nonzero-mixer gradcheck measured FP32 vs FP64 relative L2
`1.62e-6` for the roles and `1.50e-6` for the mixer.

### Pre-Gram angular transport (experimental LOUPFV43)

Add `--angular-transport 1` to the ordered cubic V35 P14 recipe
(`--s1-kind 3 --s1-regime 1 --p-dim 14 --sw-mode 2 --k2 6 --ordered 1
--chemical-mix 4 --shell-phase 4 --spline-knots 16 --site-rank 16`).
Keep all three joint switches and `--message-pass` off. Both the trainer
and MD identify the branch with `[S1] Angular transport=1`. The default
zero preserves the old checkpoint format and skips all V43 kernels.

This is an alternative to [V42](#pre-p14-site-interaction-experimental-loupfv42),
not an addition to it. V42 exchanges invariants **after** Gram/Gaunt
contractions; V43 exchanges vectors and symmetric traceless (STF) tensors
**before** them. The question is whether relative orientation between
two neighboring environments adds useful information. The
[E24 V42 comparison](../../docs/loup_f3r/DATA.md)
shows why neither short fits nor muting a frozen model decides that.

For each of two ranks and each element, four independent four-term
linear combinations of raw S1-D channels 0–3 form a receiver $(p,P)$
and sender $(v,Q)$. Normalize each pair separately, e.g.
$(v,Q)\gets(v,Q)/\sqrt{1/16+v^2+Q:Q}$. For a directed image $i\gets j$
let $u=(r_j-r_i)/r_{c1}$ include the image displacement, $t=2u^2-1$,
$h=[1-u^2]_+^3$, and $b=p_i\cdot v_j+P_i:Q_j$. With four independent
learned affine functions of $t$ per rank, accumulate

$$
M_i=\sum_j h\left(1+\frac{b}{\sqrt{1+4b^2}}\right)
\begin{pmatrix}
 A(t)v_j+B(t)Q_j u\\
 C(t)Q_j+D(t)\operatorname{STF}(v_j\otimes u)
\end{pmatrix},\qquad
Y_i=\frac{M_i}{\sqrt{1+\sum_jh+M_i\cdot M_i}}.
$$

STF takes the symmetric part and subtracts a third of its trace times
the identity. The five stored tensor coordinates use an orthonormal
basis: their dot product is the full Frobenius contraction. The adjoint
of $Q\mapsto Qu$ is $v\mapsto\operatorname{STF}(v\otimes u)$. Each
cross-degree path changes sign with the bond, giving a polar vector
and an even tensor under inversion. No unit vector or division by
distance is used. Each rank adds learned multiples of its vector and
tensor outputs to the corresponding raw channels 4 and 5. The ordinary
site projections, Gram/Gaunt inputs, energy and P14 all use these
updated moments. No pair energy or second readout is added.

Unlike [V26 and V27](../../docs/loup_f/ARCHITECTURE.md#relay-transport-before-contraction-v26-experimental),
this is neither a linear scalar/polar relay nor a local tensor product.
The weight depends on both oriented endpoints, not just the radius.
[V34](../../docs/loup_f/ARCHITECTURE.md#scalar-conditioned-channel-rotations-v34-experimental)
rotates local radial channels without exchanging directions. V28
transports a compressed packet, while V40 and V41 change the pair
energy on emitted packets. Related methods: [PaiNN](https://arxiv.org/abs/2102.03150)
and [NequIP](https://doi.org/10.1038/s41467-022-29939-5).

**Weights and lift.** The V35 parameter prefix is unchanged. For $S$
species, append $40S+16$ entries. Each species in vocabulary order
gets a 2×20 SOAP block. In each rank row the four input mixtures are
ordered $p,P,v,Q$ (four coefficients each) followed by two vector and
two tensor gains. A final shared 2×8 SOAP block holds constant and
slope for $A,B,C,D$ per rank. Columns 16–19 are the only gain slots;
muting them preserves the same graph and normalization statistics.

Fresh role weights have standard deviation 0.5 on separate element and
seed streams. The two gain rows start at `(0.15,0.075,-0.075,0.15)`
and `(-0.075,0.15,0.15,0.075)`. Radial rows start at
`(1,0.5,1.25,-0.25,1,-0.5,1.25,0.25)` and
`(1,-0.5,-1.25,0.25,1,0.5,1.25,-0.25)`. Fresh feature statistics are
fitted after transport. `--init-trunk` from matching V35 retains the
trunk statistics and zeros the four gains of each rank for every
transferred element. A V43 trunk copies learned rows by element and
keeps the shared radial filters. `--freeze-s1 1` freezes both kinds
of block. Cross-variant replacement and downgrading are rejected.

**Native numerical control, not a learning result.** On sm_86, start32
B0 seed 42 plus `--angular-transport 1` ran 32 blocked SOAP updates
(batch 16, 512 frames). Initial live and EMA prefixes were byte-equal to
B0; 3,306 of 3,336 new live entries moved. Re-importing the V43 EMA
preserved all 725,103 parameters exactly. Lifting E24 B0-42 in the
original vocabulary preserved its entire EMA prefix, E0 and input
statistics. On the first five `valid-matpes.xyz` frames, maximum FP64
changes in energy, force and cell derivative were respectively
$8.9\,10^{-16}$, $1.7\,10^{-15}$ and $7.6\,10^{-15}$. Only the gain
columns had nonzero added gradients there (norms 1.81 and 3.08).

On the **fresh trained** EMA and those frames, muting rank 0 or 1
changed the largest force component by 0.175 or 0.100 eV/Å and the
largest packet component by 0.0752 or 0.0287. Mixed force and strain
adjoints (`--force-sites 12`, weights 20 and 100) were checked against
FP64 central differences with Richardson extrapolation: all 16 shared
coefficients, the largest-gradient species for each of the 40 columns,
and ten trunk/packet parameters. Peak error divided by
$\max(10^{-4},|g_\mathrm{FD}|)$ was $1.97\,10^{-9}$ ordinary and
$2.03\,10^{-9}$ after setting the first Yb pair to 0.8 Å. The FP32
added-block relative L2 errors were $1.43\,10^{-6}$ and $1.58\,10^{-6}$.
Separate STO-40 MD checks, ordinary / 0.8 Å, gave FP64-reference force
RMSE below $2.37\,10^{-7}$ eV/Å and maximum stress error below
$1.39\,10^{-8}$ eV/Å³, with all six strains, O(3), graph and eager
execution checked. These are implementation errors, **not** DFT errors.

Reproduction: `/mnt/homes/zwingel/loup-f3r-screen/start32/plan.json`
`commands.B0`, replacing the binary with this trainer and appending
the angular switch. The native probes, `run.py`, `mature.log`,
`mixed.log`, `contact.log` and `bj{False,True}.log` are under
`/mnt/homes/zwingel/loup-f3r-kernel/hybrid43/`. `bj/final.loupf`
SHA256 `5d3b132502cc2c4827e801462d7132e8b44070cb9b6f2efb70ac5073f1b3d072`;
the zero-gain lift `original-vocab.loupf` is
`e58c40c89ab3c7b6b7f79c8ac673adcdd2ec84dfd7455aa62ccd4d90c6e0a9dd`.

### Pre-P14 site interaction (experimental LOUPFV42)

Use `--site-joint 1` on the ordered V35 recipe below, **instead** of
either P14 joint. `--site-joint 0` is the default. The trainer and MD
print `[S1] Site joint=1` when active. V42 does not alter the pair
energy formula or create a separate energy head. It changes what each
site knows before the hidden layer, expert, packet and switch.

Let $x_i$ be the 80 standardized S1-D scalar, angular Gram and Gaunt
inputs. For four independent channels use $f(t)=t/\sqrt{1+t^2}$,
$r_i=f(Rx_i)$ and $s_i=f(Sx_i)$. Aggregate directed messages, including
periodic images, on the ordinary S1 graph:
$$
h_{ij}=[1-|d_{ij}|^2/r_{c1}^2]_+^3,\quad
m_i=\frac{\sum_j h_{ij} f(2r_i\odot s_j)}{1+\sum_j h_{ij}},\quad
x'_i=x_i+C[a\odot f(2m_i)].
$$
This is a message-passing update in the sense of
[Gilmer et al., ICML 2017](https://proceedings.mlr.press/v70/gilmer17a.html).
The nonlinearity acts **before** summing. The residual is applied once,
without re-standardizing. Unlike V26, both endpoint roles see all
angular contractions, not one raw scalar or polar vector. The unchanged
ordered splines still use their element-pair supports. The message uses
the full `rc1`, even when those splines vanish earlier. No change to
the list cutoff or `rc2` is needed, but a packet can now see two hops.

V42 appends 964 parameters after the V35 weights: $a[4]$, then row-major
$R,S,C^\top$ of shape 4 by 80 each. For initialization, sort the 64
shared W1 columns by decreasing sum of squared head readout weights
over all elements and heads (lower index wins ties). Take normalized
columns 1–4 for $C$, 5–8 for $R$, 9–12 for $S$. They train independently
with blocked SOAP. The four amplitudes use cautious Adam and start at
$(0.2,-0.2,0.2,-0.2)$. `--freeze-s1` freezes all four blocks.

`--init-trunk` from matching V35 uses the transferred weights to choose
the directions, but starts all amplitudes at zero. With identical heads,
species and retained reference energies this is an identity lift.
Only the four amplitude directions have a nonzero first derivative of
the correction there. A V42-to-V42 transfer copies the learned blocks.
A V42 trunk cannot be silently downgraded or substituted for a P14 joint.
As for V35, a packed pair table alone is not the full model: generate
the packet from the matching site network.

#### Distance-four communication control

This is a structural check, **not** a learning or accuracy gate. A V35
site sees one hop; no V35 pair term depends on both terminals of a
four-edge chain. A V42 center site can depend on both. Test the same
trained V42 EMA twice, first unmodified and then with **only** the four
amplitudes zero. Do not retrain, re-standardize or change the graph.

For the `matpes` head use this fixed geometry in Å, periodic box
`diag(50,25,25)`:

```text
Si   6.00  6.00  6.00
O    8.86  6.43  6.21
Ti  11.84  5.97  6.11
Si  14.76  6.20  5.69
O   17.73  6.14  6.05
```

Move only the left terminal by ±0.05 Å along x, then repeat from the
original geometry moving only the right terminal. At every evaluation
both 5.2 Å lists have exactly eight directed edges, all between adjacent
sites, no image changes. In native FP64 subtract the force at the
negative displacement from the force at the positive displacement:
$\Delta F_x=F_{\mathrm{opposite},x}(+0.05)-F_{\mathrm{opposite},x}(-0.05)$
with $F=-\nabla E$. Also take the largest absolute plus/minus difference
among the 14 normalized center packet entries (`d_X[32:46]`).

| Moved terminal | Active ΔFx (eV/Å) | Active max packet difference | Muted ΔFx / packet |
|---|---:|---:|---:|
| Left Si | +6.33112e−7 | 1.24133e−4 | 0 / 0 |
| Right O | +6.05334e−7 | 1.04416e−5 | 0 / 0 |

Reproduction: use `commands.B0` from
`/mnt/homes/zwingel/loup-f3r-screen/start32/plan.json` with the V42
trainer, append `--site-joint 1`, and choose fresh output names. Seed 42,
512 MatPES/OMAT24 structures, batch 16, one epoch (32 updates),
`--lr .003 --lr-final .0001 --ema 0.98 --wE 1 --wF 20 --wS 100
--force-sites 12 --soap-refresh 32 --soap-center --pair-noise 0.1`.
The measured EMA checkpoint is `bj/final.loupf` (SHA-256
`be3735c25611fdd8c63eb3e5ea9935d4c35a16f08fd93b4926d3f91ae46e40a0`)
under `/mnt/homes/zwingel/loup-f3r-kernel/hybrid42/`, alongside the
native `probe.cu` and raw `mixed.log`. From that directory, under the
workstation GPU guard, run `./export-probe bj/final.loupf
../../loup-f3r-screen/start32/split/valid-matpes.xyz`. The first five
validation structures supply a separate mute and mixed-gradient check,
not the chain coordinates. The terminal response demonstrates a
communication path on this checkpoint and geometry; its magnitude does
not estimate a validation gain or a general interaction range.

### P14 joint alternatives

`--scalar-joint 1` (experimental LOUPFV41) tests a **separate** V35
alternative to `--bond-joint 1` below, with the same prerequisites.
[Muting R6 joint paths](../../docs/loup_f3r/SCREEN_MUTE.md) suggested
testing scalar products before pooling. That frozen-model evidence
does not establish an accuracy benefit for a new fit. This test uses
only the three normalized even scalars $s$ already in P14, not
pseudoscalars, new packet channels or an extra neighbor pass.

For each even radial channel $k=0,1$, use distinct receiver and sender
projections and average the two **nonlinear** ordered terms:
$$
t_{ij}=4(u_k^\top s_i)(v_k^\top s_j),\qquad
\phi_k(t)=\frac{a_k t^2+b_k t^3}{(1+t^2)^2},\qquad
\Delta Z_k=\tfrac12[\phi_k(t_{ij})+\phi_k(t_{ji})].
$$
The factor four rescales products of normalized inputs. The bounded
even and signed terms start at orders four and six in $s$, unlike
P14's bilinear scalar form and V8's linear gate on that form.
Let $l=(k+1)\bmod 3$, $m=(k+2)\bmod 3$. Fix $u_k[k]=v_k[l]=1$
to remove the inverse scaling ambiguity. The two appended rows
$(a_k,b_k,u_k[l],u_k[m],v_k[m],v_k[k])$ start at
$(\pm0.24,0.16,0.5,-0.25,0.5,0.25)$, plus for the first row.
An exact V35 trunk lift as below sets only $a_k,b_k$ to zero.
Both switches default to zero. They cannot be combined, and neither
joint checkpoint can be transferred into the other variant.

`--bond-joint 1` (experimental LOUPFV40) augments the **existing** V35
ordered cubic P14 pair energy. Use `--s1-kind 3 --s1-regime 1 --k2 6
--chemical-mix 4 --ordered 1 --shell-phase 4 --spline-knots 16
--site-rank 16 --p-dim 14 --sw-mode 2 --message-pass 0`, without
packet gates or matrix products. Zero (default) retains the old format.
No new neighborhood, packet, or second message pass is required.

For each normalized P14 endpoint use the soft bond-frame projection
$p_i=\sqrt{3/2}\,t^\top Q_i t/(t^\top t+0.01)$, $t=d_{ij}/r_{c2}$.
This is the longitudinal component of a traceless quadrupole without
an arbitrary choice of transverse axes (bond-frame motivation:
[Passaro & Zitnick, eSCN](https://arxiv.org/abs/2302.03655)).
For each even radial channel $k=0,1$, add to its invariant **before**
radial weighting, the arithmetic switch and summation:
$$
\Delta Z_k = [a_k p_i p_j+b_k(s_{ik}p_j+p_i s_{jk})]
(1+h_k/(1+h_k^2)),\quad h_k=c_k(p_i+p_j)+d_k(s_{ik}+s_{jk}).
$$
The gate lies in $[0.5,1.5]$. Both projections change with the bond;
the product contains angular degree four, absent from the V8 axial
term. Exchanging the endpoints and reversing the bond leaves the
result unchanged. The two rows $(a,b,c,d)$ start at
$(0.36,0.18,0.75,0.5)$ and $(-0.36,0.18,-0.75,0.5)$ after the V35
weights, with no change to shared random draws. They train like the
P14 coefficients (cautious Adam alongside the blocked SOAP matrices).

To lift a matched V35 EMA without changing its energy surface, pass
`--init-trunk old.loupf --keep-replay-e0` with unchanged species,
heads and core, omitting `--pair-noise`. Both output coefficients
$a,b$ start at zero per row; the gate becomes trainable as these
coefficients move. V40 → V40 copies all eight; discarding them via
trunk transfer is rejected. For ordinary `--load-ckpt` do not supply
architecture switches. Use `--save-epochs PREFIX --eval-every 1`
to save live and EMA weights at initialization and each completed
epoch (`PREFIX0.loupf`, `PREFIX1.loupf`, …), outside train-only timing.
Use a fresh prefix; these snapshots do not include optimizer state.

`--matrix-depth 1|2` (experimental LOUPFV39) on the S1-D spline
configuration mixes three copies each of scalar, polar and traceless
tensor densities into eight compact matrices. The first layer adds
normalized squares to the other three copies. Depth two exchanges the
roles, not the physical axes. Keep P14 and `--site-rank 16` for the
matched comparison; `--packet-gates` must be off. Increasing depth
with `--init-trunk` starts new updates at zero. Dropping layers is
rejected. Related: [SPACE, II.5](https://arxiv.org/abs/2610.10830).

`--s1-kind 5 --k2 8` (experimental LOUPFV38, S1-F) on the S1-D
`--shell-phase 4 --spline-knots 16` recipe uses eight independent
vector and quadrupole channels each. Both cubic and quintic are
supported. Use local or reciprocal P14, not rotating or copy gates.
The new block Gram layout has 80 inputs like S1-D but their meaning
changes: train from scratch, do not transfer the S1-D trunk.

`--spline-knots 16 --spline-degree 5` (experimental LOUPFV37) uses
six live controls across eleven spans, replacing the default cubic's
four across thirteen. The interior knots are C4 but the outer cutoff
is still C2. Train from scratch or transfer from another quintic fit.
Changing degree on a trained trunk would change its radial functions.
On S1-D the `--packet-gates 1` option works with either degree.

`--packet-gates 1` (experimental LOUPFV36) requires the V35 spline
configuration and reciprocal P14. Instead of rescaling each of the
three angular outputs, independently modulate its six radial copies
before summation. The same local hidden state drives all 18 gates.
The default is off. Fresh fits start at tied values, not tied parameters.
Trunk transfer from V35 replicates the three gate columns for matched
species. A collapse back to V35 is not lossless and is rejected.

`--spline-knots 16` (experimental LOUPFV35, S1-D with `--shell-phase 4`,
no channel rotations) replaces the eight global S1 Chebyshev coefficients
by sixteen trainable cardinal cubic controls spanning thirteen intervals.
Only four controls per radial channel contribute at a given distance.
Use the same squared-distance coordinate, optional rational warp, C2
envelope and pair supports. P14 is unchanged. Initialize from samples of
the original random filters, not an exact lift: train from scratch or
transfer from another V35. Zero (default) retains the original basis.

`--rotate-channels 1` (experimental LOUPFV34) applies
[scalar-conditioned radial rotations](../../docs/loup_f/ARCHITECTURE.md#scalar-conditioned-channel-rotations-v34-experimental)
on S1-D before Gram, Gaunt and optional packet emission. No Relay or
pooled tensor rank. Each element adds one 10×9 SOAP block. Fresh runs
use a separate random stream. `--init-trunk` from an unrotated S1-D
makes these rotations identities for shared species; the reverse
conversion is not lossless and is rejected.

`--site-rank 8`, `16` or `32` (experimental LOUPFV30) learns two matrices
with that many columns per central element. The matrix before the first SiLU
is `W1 + A_Z B_Zᵀ`, so all projected Gram and Gaunt combinations
can specialize without widening the site or adding a neighbor pass.
Related: [low-rank adaptation](https://arxiv.org/abs/2106.09685).
Here the shared matrix is also trained. Both factors use blocked SOAP.
Fresh fits scale B by the inverse square root of the rank. Importing
a matching rank-zero trunk zeros B on shared species. Expanding rank
copies the trained columns and zeros B only for the new columns.
Reducing rank is rejected. `--freeze-s1` freezes both factors.
`--site-rank 64` uses a full `D×64` additive matrix for each element
instead of factors. Start with the rank-32 draw multiplied out and
train the correction and shared matrix with separate blocked SOAP
states. A transfer from smaller rank folds the original correction.
This is a full-width parameterization, not a claim of 64 independent
directions for the 50- or 55-input sites.
Use Reg1, `--chemical-mix 4 --H1 64 --H-exp 16`, with or without P14:
S1-B `--k2 4` or `5` (50 or 55 inputs) or S1-D `--k2 6` (80 inputs,
optionally shell phase). No Relay or tensor rank. On S1-D alone,
`--shell-phase 0` or `4` also allows P14 transport (`--message-pass 5`, `9` or `11`).
Compare against `--message-pass 0` at the same rank. Lifting a V30
mode-0 checkpoint with `--init-trunk` preserves the site factors while
initializing the transport correction to zero for shared species.
`0` keeps the original checkpoint.

`--shell-phase 4` (experimental LOUPFV32, S1-D, `--basis-r2 1`)
makes `--rc1` an upper bound. Multiply it by
`clamp(0.8 + (R_i + R_j - 2)/7, 0.8, 1)` with the
[Cordero radii](https://doi.org/10.1039/B801115J) in Å.
Unlike the element maximum in [ILMlip](https://arxiv.org/abs/2611.33538),
use the sum so that even a large central atom sees different supports
for unlike neighbors. The envelope and polynomial both use this length.
The ordered radial filters still share one support, the second stage
and ZBL are unchanged. Report S1 candidate edges, not the smaller
number of nonzero filters. Do not warm-start across support rules.

`--shell-phase 1|2|3` (LOUPFV29, or V30 with site rank) on S1-D with `--basis-r2 1` changes
only the Chebyshev argument. Write `t=(r/rc1)^2`, `K=1+warp1`. Mode 1
uses `s=K*t*t/(1-t+K*t*t)` instead of `K*t/(1-t+K*t)`. Mode 2
also multiplies K by `(2.3 Å / (R_i+R_j))^4` clipped to [0.25,4]
using the [covalent radii](https://doi.org/10.1039/B801115J).
Use `--warp1 7` for half phase at about 2.29 Å in mode 1 at rc1=4.2.
Mode 3 retains the original **rational** coordinate with a separate
`w = min(warp1, max(0, (2.5 Å / (R_i+R_j))² - 1))` per element pair
and `K=1+w`. `--warp1 1.5` limits the inward shift for small atoms
and leaves pairs with a radius sum ≥2.5 Å unwarped. The cap must be
nonnegative; zero gives the ordinary unwarped basis.
The C2 envelope, S2, core and number of filters are unchanged. Do
not combine with Relay, tensor rank or message passing. Changing
phase requires fresh weights. Mode 0 retains the original basis.

`--ordered 1` (LOUPFV11) applies distinct trainable center and sender
factors to each of the 20 mixed Stage 1 radial channels. It has the same
layout restrictions as `--refine 1` below except for the joint banks above.
Initializing from the unmodified trunk preserves its predictions by
zeroing just the inherited sender factors. Frozen trunks include both
factors. Compiled MD stores only the active ordered pair weights.

`--ordered 2` (LOUPFV12) keeps the center shared and specializes each
sender by named DFT head **before** collecting moments. Its gain is
`1 + center[i,r] * sender[head,j,r]`. All heads start with identical
senders. MD compiles one active head into the same table as V11. V11
transfer broadcasts its shared sender; V12 transfer uses exact names or
`--init-head dst=src` for the sender as well as the readout. Collapsing
V12 to a shared sender is not supported.

`--invariant-compression c` (LOUPFV18 for `0 < c <= 1`) tests a smooth
alternative to clipping outliers. After TRAIN standardization and before
the first dense layer, map each scalar `x` to
`x / sqrt((1 + sqrt(1 + (c*x)^2))/2)`. The slope at zero is one and
the large-input growth is proportional to the signed square root. This
changes the energy, not the force labels or dynamics. It requires a
chemical mixing model; use `0` (default) as the identity control. Keep
the same `c` on trunk transfer. Checkpoint loading restores it directly.

`--chemical-mix 4 --ordered 1 --p-dim 14 --sw-mode 2 --message-pass 7`
(LOUPFV20) tests the directed radial trunk with a second equivariant
interaction instead of the reciprocal pair energy. Mode 8 also enables
axial attention. Both modes accept `--ordered 2` for head-specific
sender factors and require C2 without invariant compression. Use a
fresh fit for comparisons with the pair model. The two readouts are
incompatible for `--init-trunk` if both models have a second stage.

`--chemical-mix 6` (LOUPFV23) tests the opposite limit of chemical
sharing. Add a free 20 × 8 Chebyshev matrix for each **ordered** pair
to the V19 filters, before the optional ordered gain and sender scale.
The increment is `D[center,sender]/8`. All D start at zero, including
when lifting a V19 trunk. This retains a learned prior for unobserved
pairs, but frequent pairs are no longer rank constrained. It costs
160 S² extra trainable values; use the sparse pair-gate Adam update
inside the blocked-SOAP trainer. The production neighbor loop still
consumes one precompiled row. Same local or switched P14 shapes as V19;
no tensor normalization or separate message-passing bank. Transferring
V23 maps both axes by element identity. Do not load it as V19.

`--chemical-mix 5` (LOUPFV22) replaces the second symmetric product
in V19 with independent center and sender contributions `(A_i+B_j)/4`
per S1 mixing coefficient. These start at zero. The other three terms,
initial predictions, number of weights and directed compilation layout
are unchanged. Use for fresh fits, not to reinterpret V19 factors.

`--chemical-mix 4 --tensor-norm C` (LOUPFV21 for `0 < C <= 16`)
smoothly rescales each complete angular channel before the local
contractions and packet. Both experiments require C2 and exclude a
second message pass and invariant compression. See
[the normalization and its derivative](../../docs/loup_f/ARCHITECTURE.md#direction-preserving-tensor-conditioning-v21).

`--chemical-mix 4` (LOUPFV19) tests ordered S1 *shapes* at the V17
parameter count. For each channel and basis coefficient the first two
terms are `A_i B_j + B_i A_j`, the last two `A_i B_j - B_i A_j` (zero
for identical elements). This changes the radial shape on exchanging the
endpoints, not just its amplitude. Only the learned site descriptor is
directed: forces and virials differentiate both ends of the scalar energy.
Use C2, shared S1-B and local or switched P14, without invariant
compression. The cold start and V14 lift leave all three added terms
zero with trainable gradients. Transfers between V17 and V19 are rejected
because they would reinterpret trained weights. For MD, static S1 coefficient
storage grows from one to two rows per active heteroatomic pair.

`--chemical-mix 3` (LOUPFV17) replaces the single symmetric factor pair
in V14 with four independent pairs, giving rank at most eight per S1
mixing coefficient. It starts at the same function as V14: the three
additional pairs each have one random and one zero factor. Use C2 and
either local or switched P14. `--init-trunk` can lift V14 to V17 but
cannot discard trained terms or V16's reciprocal element filters.

`--chemical-mix 2` (LOUPFV16) retains V14 and gives the four reciprocal
P14 filters element-dependent radial shapes. Each of the eight basis
coefficients is `G[i,j,c] * (W[c,k] + A[i,c,k] + A[j,c,k])`. Both
contributions apply to self pairs. A starts at zero; a V14 transfer
preserves the original shapes. These are Stage 2 parameters (trainable
with frozen S1). Requires switched P14, C2. Dropping shapes on transfer
is rejected. Use `--chemical-mix 1` as the matched control.

`--cutoff-order 4` with `--chemical-mix 1` (LOUPFV15) is a fresh-fit
experiment. Both learned shells use the survival function of Beta(8,5)
instead of Beta(5,3), with four instead of two derivatives vanishing at
the boundary. The ZBL core is unchanged; this is not a claim that the
whole potential is C4. The default stays 2. Transfer cannot change the
order. Motivation: [Fu et al., ICML 2025](https://arxiv.org/abs/2502.12147).

`--chemical-mix 1` (LOUPFV14) gives each S1 mixing coefficient a
symmetric matrix over pairs of elements. For channel `r` and basis `b`,
use `M[r,b] + A[i,r,b] B[j,r,b] + A[j,r,b] B[i,r,b]` before contracting
the pair gates and basis. This changes function shape, not just amplitude.
Use S1-B Reg1, K4–6, local or switched P14 as below, optionally ordered.
MD folds these into the same active pair coefficients. FP32 training
builds one table per primal evaluation and reuses it through the mixed
derivative. FP64 contracts the full expression per edge. Transfer maps
both factors by element; from older checkpoints B starts at zero for
inherited species. Freezing S1 also freezes A and B.

`--refine 1` (LOUPFV10) updates the first four projected vector and
quadrupole channels before the invariant readout. Use shared S1-B Reg1,
`--k2 4` or `5`, with `--p-dim 0 --sw-mode 0` for a local fit or
`--p-dim 14 --sw-mode 2` for the reciprocal control. Do not combine with
other experimental branches or a tail. Both accept the same `--zbl 2`.
Transferring an unrefined trunk starts the added gains at zero for
inherited species. `--freeze-s1 1` also freezes these gains.
With `--timing`, each validation interval reports cumulative TRAIN work:
structures, atoms, directed edges by list, updates and elapsed training
seconds including staging, excluding validation. Edge counts are input
presentations, not kernel visits.

`--epoch-samples N` fixes the sample budget when comparing different
TRAIN sizes. Shuffle the entire pool each epoch and use the first N
distinct frames; `N` must be positive and cannot exceed the pool size.
The optimization schedule uses `ceil(N / batch)` steps per epoch. E0,
standardization and the reported train RMSE still use the full TRAIN set.
Omit the flag for full epochs.

`--balance-low NAME=N` requires an explicit epoch budget. Draw that whole
TRAIN head once and replay N different frames from it, each with at least
half its sites below 0.5 eV/Å in reference force **norm**. Optional
`--protect-tail OTHER=K` guarantees inclusion of the last K frames of a
different TRAIN head (in input order, across files). Fill the remaining
slots without replacement from the other frames, then shuffle. The budget
cannot exceed the unduplicated training population. Infeasible quotas,
absent heads and missing reference forces on the replay head are errors.
The trainer logs eligibility and an order hash for matching seeds. This
changes only draws, not the energy baselines, loss weights, geometry lists
or validation set. For the 4,096-frame OMat24 append, for example:

```sh
--epoch-samples 262144 --balance-low matpes=8192 --protect-tail omat24=4096
```

`--private-width 16` requires `--H1 64`: evaluate 48 common columns and the
central element's 16 private columns. No learned gate, neighbor routing, or
competition between atoms. The optimizer fits the shared matrix and each
private block separately. This changes parameter count, not active width.

`--overlap-bank 1` is an alternative, not an extra layer. Use `--H1 64`
and `--private-width 0`. For a new bank use the FP32 S1-B P14 warp path.
Two copies of the shared `W1` start identical. In one extra, frozen pass
over TRAIN, accumulate per-element `W1` gradients of the joint E/F/S loss.
For each eight-column block, split normalized gradient directions into two
groups by spherical two-means. The group with more atoms uses copy 0.
Elements with fewer than `min(64, floor(n_atoms / (4 * n_species)))`
training atoms or no usable direction use copy 0. No validation labels,
coordinates at inference or other atoms' route choices enter the mask.

The eight bits per element select 64 of 128 columns in their original
positions. Fit both matrices with separate SOAP blocks. While unfrozen,
add `1e-4 / 2 * ||W1[0] - W1[1]||²` per frame to the optimization
objective, not to the reported data loss or the interatomic energy.
Calibration time is separate from epoch time. This experimental layout
is off by default; see [paired results](../../docs/loup_f/PRETRAINING_LONG.md).

Training: `--epochs N --batch N --eval-every N --lr X --lr-final X --beta1 X --beta2 X --ema X
--soap-lr-mult X --soap-refresh N --wd X --wE X --wF X --wS X --seed N --scale X`
(defaults: epochs 30, batch 4, lr 1e-2→1e-4 cosine+warmup, β=0.995/0.995 SOAP, ema 0.98,
wE/wF/wS = 1/20/5, seed 42).

`--draw-seed N` changes just the shuffle and replay stream, not the
model initialization. Omit it for the original coupled `--seed`.
`--timing` also logs the largest force squared-error contributor per
validation head after each evaluation epoch: zero-based frame index
in the concatenated validation inputs, atom count, component RMSE and
fraction of that head's total squared force error. No frames are removed.

`--active-caution` is a training-only control for
[cautious Adam](https://arxiv.org/abs/2411.16085) within blocked SOAP.
For each parameter array multiply accepted updates by the count of
nonzero clipped gradients divided by one plus the number agreeing with
the momentum sign. Normally the numerator is the array size, including
absent species. All moment and EMA updates are preserved. No MD change.

`--active-soap` independently suppresses momentum-only displacements of
whole matrices with zero clipped gradient in the current batch. At
β = 0.995 ordinary SOAP carries information from a rare species through
many batches without that species. Here moments, covariance, eigenbasis
refresh, decoupled weight decay and EMA still run on the original clock.
This is **not** per-entry masking or a change to the potential. Both
support controls default off.

`--soap-audit` reports the number of matrices with a pre-update normalized
coordinate above 1.00001 in magnitude since the last evaluation. The peak
is the largest magnitude above one (zero if none); `block` is its zero-based
registration index. With equal betas and a fixed orthogonal basis,
the bias-corrected mean squared cannot exceed the bias-corrected second
moment. [SOAP](https://arxiv.org/abs/2409.11321) refreshes the projection;
the momentum is reprojected but the diagonal variance history can then
refer to other directions. `--soap-guard` bounds only the normalized
projected step to ±1 before transforming back, not the gradient, weights,
forces or EMA. This does not reconstruct the full covariance. Both flags
require equal betas, work independently and default off.

`--soap-center` is an alternative training-only remedy. With coupled
β and `D=1−βᵗ`, store `C=V−M²/D`. For projected gradient `g` and the
current projected, bias-corrected mean `μ`, update the centered history
as `βC+(1−β)D/(D−(1−β)) · (g−μ)²` and normalize by `sqrt(C/D+μ²)+ε`.
The first sample (or β=0) has zero centered history. In a fixed basis
this recovers the raw second moment; across refreshes the mean's
contribution follows the new basis. Centered covariance remains a
diagonal approximation, not an exact rotation. No clipping. Defaults
off; may use `--soap-audit`, not `--soap-guard` or `--active-soap`.

`--pair-basis 1` trains both radial gate banks in coordinates shared by
periodic-table families; `2` is the matched shuffled-family control, `0`
the independent default. Requires unfrozen Reg1 with four S2 filters and
at least one repeated family. Group unordered column pairs separately for
like and unlike atoms; keep H separate and group La–Lu with Ac.
If P averages each group, the physical gates are `(I+P)U/2` for trainable
coordinates U. This is invertible: initialize U with `(2I-P)G`, so initial
gates G and representable potentials are unchanged. The same transform
pulls back loss gradients before clipping. Checkpoints always contain
the decoded live and EMA gates. Repeat the flag when resuming.
See [Taleblou et al.](https://doi.org/10.1021/acs.jcim.6c01725) for
cross-element sharing, not this particular choice of basis.

`--mask-train-head NAME` is a source-interference control. Use the same
two training inputs, seed, draw seed and full epochs with and without
this flag. It zeroes the named source's energy, force and stress losses
**after** fitting E0, scale and descriptor statistics. Frames still
occupy the same batch slots. Validation and stored head weights are not
masked; repeat the flag on resume. This is not a single-source dataset
or a usable fit for the masked head. No paired draws, subsampling or
bank calibration. At least one unmasked label must remain for every
active objective. `--timing` reports a `[Draw]` index hash for each
epoch, including ordinary shuffles, plus per-head metrics at every
evaluation for all evaluated splits. Check the input hashes separately.

`--unary-weight X` multiplies each single-element TRAIN frame's existing
loss weight by a positive factor (default 1). The multiplier applies to
each active objective, not to labels, reference-energy fitting, input
statistics, evaluation or the sampler. A non-unit value requires at least
one unary TRAIN frame. Supply it again on resume; it is not a potential
parameter. It cannot be used in evaluation-only mode.

`--force-sites N` replaces the force-loss denominator `3 * atoms_in_frame`
with `3 * N` across all frames. Set N near the mean frame size for a
comparable force scale. `--force-huber D` applies vector pseudo-Huber to
the RMS force residual x of each site, in eV/Å:
`x² → 2 D² (sqrt(1 + (x/D)²) - 1)`. It preserves rotational invariance
and the small-error Hessian of squared loss. Both default to zero (off).
Energy, stress, sampling, validation metrics and inference are unchanged.
Repeat these training options explicitly on resume.

`--paired-forces pbesol=delta` keeps each adjacent TRAIN displacement
doublet on that head together and trains on the antisymmetric residual
`(error_at_plus - error_at_minus)/2` in eV/Å. Equal and opposite
displacements about a common reference remove any constant model force
and probe a Hessian column without assuming equilibrium. Use
`pbesol=absolute` for the same draws with ordinary forces. Both require
equal weights, labels, cell, PBC and atom order, a fixed separation on
one site, even batch size, full epochs and no bank calibration. Other
TRAIN heads use ordinary forces. Energy and stress terms are unchanged;
validation and checkpoint selection still use **absolute** forces.

`pbesol=control` keeps the same batch slots but gives the paired TRAIN
frames zero loss. Use it with `--init-trunk`, force-only pairs and at
least one ordinary TRAIN frame. This isolates what replay alone changes;
it does not mask validation. Count these slots as work, not supervision.

`--pair-center-weight C` (delta mode only) additionally retains a fraction
`C` of the squared mean residual `((error_at_plus + error_at_minus)/2)²`.
Zero isolates curvature; one restores the ordinary quadratic loss. If
`--force-huber` is enabled it robustifies the difference, not the mean.
No force at an undisplaced structure is assumed to be zero.

[PhononDB pairs](phonondb_pairs.py) uses the [2018-04-17 PBEsol
release](https://github.com/WMD-group/phononDB) by Atsushi Togo (CC BY 4.0).
Run `phonondb_pairs.py source.tar.gz WORKSPACE locked`, then
`phonondb_pairs.py source.tar.gz locked data --release`. The latter
selects one opposite pair per formula, adds the Cartesian displacements
to the recorded supercell and keeps the original forces. These are not
MatPES labels. Use a separate PBEsol head (e.g. `--init-head pbesol=matpes`).
No absolute energy labels exist on this head; do not use it to rank phases.

`--pressure-huber D` applies the same penalty only to the mean diagonal
stress residual `p = trace(S_pred - S_ref)/3` in eV/Å³. The stress
numerator is the squared Voigt-6 norm of `residual - p I` plus three
times the pseudo-Huber penalty of `p`. All structures remain included.
Zero (default) retains ordinary squared error. Requires nonzero `--wS`;
repeat on resume. This flag changes neither force weights nor validation.

For a large training set, `--eval-every 1 --skip-train-eval` keeps the
training loss and reports validation for each head every epoch, without a
second pass over TRAIN. Requires `--valid-head`. `Tr(E=- F=-)` means
not evaluated. Selection still uses the overall validation force RMSE.

For a fresh `--s1-regime 1` fit, `--pair-noise 0.1` starts the two stages'
radial pair gates near a common positive value. A fraction `p` in [0,1]
initializes each gate as `0.5 * (sqrt(1 - p*p) + p * N(0,1))`. The default
`1` keeps independent zero-mean draws. At `0` the initial gates are identical
but still learn independently. The same seed gives the same other weights;
input statistics are fitted after initialization. This is not a checkpoint
setting: omit the flag for resume, evaluation and trunk transfer.

## Conservative short-range core

`--zbl 0` disables the core. `--zbl 1` (default) retains the legacy switch ending at
0.65 times the sum of the covalent radii. `--zbl 2` selects a shifted screened Coulomb core.
For the universal ZBL potential U (Ziegler, Biersack & Littmark, *The Stopping and Range of
Ions in Matter*, 1985), subtract its quadratic Taylor polynomial at
`R = 1.8 sqrt(r_cov,i r_cov,j)` for `r < R` and use zero outside. This cutoff and shift are
Loup-F choices: the geometric mean reduces the range for dissimilar atomic sizes. Energy,
force and curvature vanish at R. The core is zero at equilibrium H₂ and O₂ separations,
but it can affect short multiple bonds. It is an additive repulsion, **not** a hard minimum
distance or a substitute for fitting real hot and close-contact data. The larger of `--rc1`
and `--rc2` must cover all active pair cutoffs in each frame.

Use `--init-trunk parent.loupf --zbl 2` with target training data to refit a mode-1 parent.
This changes the total potential; matching transferred weights do not preserve its predictions.
For subsequent mode-2 transfers, continue to pass `--zbl 2`. No other mode changes are allowed.
For evaluation/resume use `--load-ckpt` **without** `--zbl`; the stored core always governs.
Mode 2 requires LOUPFV4 or newer so older binaries reject it instead of applying the legacy switch.
`--selftest` checks pair repulsion, cutoff continuity, periodic images, strain and checkpoint transfer.

## Hybrid workflow (Stage A teacher → Stage B DFT head)

```bash
# Stage A — teacher supermodel (repeatable heads/files; separate metrics per head are printed)
loup_f_train --train-head teacher=<TRAIN.xyz> \
             --valid-head teacher=<VALID.xyz> \
             --save-ckpt stageA.loupf --epochs <N> <arch flags>

# Stage B — new DFT head cloned explicitly from the teacher head; source scale/mu/istd,
# shared-species weights and compatible S2/coll/tail are preserved by the transfer.
loup_f_train --train-head dft=<DFT_TRAIN.xyz> \
             --valid-head dft=<DFT_VALID.xyz> \
             --init-trunk stageA.loupf --init-head dft=teacher \
             --epochs <N> <same arch flags as Stage A, e.g. --freeze-s1 1>

# Optional Stage-B variant: keep a little teacher data in the loss (no teacher val needed;
# a train-only head never requires a matching valid file):
loup_f_train --train-head dft=<DFT_TRAIN.xyz> --train-head teacher=<TEACHER_TRAIN.xyz> \
             --head-weight teacher=0.15 \
             --valid-head dft=<DFT_VALID.xyz> \
             --init-trunk stageA.loupf --init-head dft=teacher --epochs <N> <arch flags>
```

For the [SrTiO₃ contact experiment](../../docs/loup_f/PRETRAINING_LONG.md#specialist-transfer),
generate a separate teacher file from the pinned 60-frame QE **training** split.
Run under the GPU guard with ASE, NumPy, `loupmd` and the native `LOUP_LIB`:

```bash
python3 prepare_gate1_data.py sto-contacts --train "$qe/train.xyz" \
    --bundle "$references/bounded/mh1-omat-stock.loup" --output "$out/contacts.xyz"
```

This accepts only the experiment's native MH-1 `omat_pbe` export and a new output
path. Add `--train-head "teacher=$out/contacts.xyz"` **after** the existing hot
replay file in Stage B. Use `--head-weight teacher=0.0375` once. The 12 compressed
frames carry their own multiplier, giving effective weight 0.001. Keep these
out of the DFT head and every validation set.

Transfer semantics (`init_trunk_from_ckpt`, LOUPFV3–V7):
- A shared source plus `--overlap-bank 1` clones both copies and learns
  routes once. V6-to-V6 transfers copy both matrices and remap masks by
  atomic number (new Z: majority copy). No recalibration on these transfers
  or `--load-ckpt`; omit layout flags on load. Do not mix private and
  overlapping layouts or collapse a bank back into a shared matrix.
- To branch from a shared `H1=64` checkpoint, set `--private-width 16`. Columns
  0–47 stay shared; columns 48–63 are copied into every target element block.
  For private-to-private transfer, blocks follow atomic number, not species
  order. Private-to-shared transfer is rejected: distinct blocks cannot be
  merged losslessly. `--load-ckpt` always uses the stored layout.
- Species matched **by Z** (lmax must agree), heads matched **by exact name**; a head that exists
  only in the target (e.g. `dft`) keeps its fresh init **unless** `--init-head dft=teacher` clones
  the named source head — there is no silent head-0 clone and no index-based reordering
  (covered by `--selftest` with swapped head *and* species order).
- Source `mu1/istd1` standardization and output `scale` are copied, so the shared-species residual is
  preserved even when the new labels have a different scale. `--scale` with `--init-trunk` is
  therefore rejected. By default per-head `e0` is fitted on target TRAIN.
  With `--keep-replay-e0` the original reference energies are retained
  by atomic number on same-name, non-cloned heads only. Use this only
  when replaying the same energy convention. Requires a matching head,
  unchanged core and no new species. New and explicitly cloned heads
  always use the target fit.
- Compatible Stage-2 (`theta_tm`, emitters, switch), collective (`chi/W_coll/G_coll`) and pair
  tail (`W_tail`) transfer when both sides enable them with matching geometry; mismatches reject.
- `--freeze-s1 1`: Stage-1 trunk blocks (radial/basis/mix/gates, `ez`, projections, `W1`, `b1`)
  are not registered with the optimizer and stay bit-identical (live + EMA). Expert branch
  (`W_exp/b_exp/u_exp`), **all** head readouts (`u_head`, incl. the new head), Stage-2, collective
  and tail still update. `--selftest` and `--smoke` verify both halves.

Strict `--load-ckpt` evaluation: the checkpoint is loaded before any dataset/edge is read; its
vocab (species by Z, heads by name, e0, lmax) and geometry govern. Valid/test files must only
contain species/heads present in the checkpoint. Architecture flags, `--lmax-z`, `--head-weight`,
`--scale`, training flags and save flags are rejected in eval mode instead of being ignored.

## Metrics (aggregation contract)

- Reported weights: **EMA** for valid/test/best. Epoch-0 line uses init/live weights.
- Per-component force RMSE (meV/Å), energy RMSE per atom (meV/atom), stress RMSE over the 6 Voigt
  components (meV/Å³). Any NaN/Inf prediction, reference or metric aborts with an error.
- Final-epoch line keeps the stable format (aggregators may parse it):
  `[Epoch N] loss=… | Tr(E=… F=…) Va(E=… F=… S=…) [*BEST*]`
  Per-head `Valid/Test Head[<name>]: …` lines follow when there is more than one head.
- `Va(…)` is printed **only** for a real `--valid-head` set. Without one, the line shows
  `Va(E=- F=- S=-)` and best-tracking is labelled `*TRAIN-BEST*` (train is never called validation);
  `--save-best` (best **valid**-F EMA checkpoint) requires a valid set.
- Test metrics use the best-valid EMA (`[Test @ Best EMA ep=N] …`), or the loaded EMA in eval mode.

## Compare forces on a frozen validation set

For ordinary P14 checkpoints, `make bin/force_components` then
`bin/force_components MODEL.loupf HEAD PANEL.xyz >components.csv` reports
signed FP64 Cartesian force components in eV/Å. `core`, `head`, `expert`
and `packet` are derivatives of separate scalar energy terms, including
the derivatives through packet inputs and switching. Their sum must
match an independent evaluation with all terms on. These are not
independent error estimates: large terms can cancel.

From `tools/loup_f_gate1`, use the same force-labelled ExtXYZ for every model.
The first two predictions require CUDA; rescoring needs only Python with ASE
and NumPy. Each command prints JSON. A failed prediction leaves an existing
CSV untouched.

```bash
make bin/loup_f_forces ARCH=sm_89
python compare_forces.py valid.xyz ema.csv --loup-f final.loupf --head matpes
python compare_forces.py valid.xyz mace.csv --mace matpes-pbe --head default --bundles reference.loup
python compare_forces.py valid.xyz ema.csv --by-element
```

Loup-F uses the checkpoint's FP32 EMA residual **plus its stored core force**.
For MACE, install `loupmd` and supply already exported `.loup` files. The label
(or source checkpoint SHA-256) and head must match each bundle. No model
conversion or Torch inference runs here.

If the element set is too large, group whole frames and export one bundle per
group using its union of atomic numbers. Pass paths in group order, e.g.
`--bundles c00.loup c01.loup --cohorts plan.json split validation`. For three
frames, a minimal plan is
`{"split":{"cohorts":[{"elements":[1,8]},{"elements":[6,8]}],"frame_cohort":{"validation":[0,1,0]}}}`.
The zero-based assignment decides ties, even when both bundles cover a frame.
Use the same assignment, ordered bundle hashes and native library as the
reference manifest. The comparison used anonymous files; ordinary `.loup`
files with the same bytes work with `loupmd.load`. The CSV `ckpt_sha256` is
the file hash for one model or, for cohorts, SHA-256 of concatenated lowercase
bundle hashes. With only a published CSV, rescore with `--head NAME --sha256 HASH`
using the manifest's `ckpt_sha256_header`. This checks the recorded identity
and references; it does not rerun inference.

The CSV uses zero-based frame and atom indices, Z and reference/predicted
Cartesian forces in eV/Å. Rescoring checks the XYZ digest, order, elements,
references and finite values. All components are pooled without filtering.
Errors are prediction minus reference (meV/Å); percentiles use absolute errors.
`--by-element` adds the same statistics separately for each element present,
keyed by chemical symbol. Check atom counts before comparing rare elements.
`signed_along_ref_sign_meV_A` averages each component error times the sign
of its reference, including zero contributions at zero reference. A negative
value indicates net underprediction along those directions; unlike the ordinary
signed mean it need not cancel between opposite forces.
`relative_RMS` is the error L2 norm divided by the reference L2 norm
(`undefined` at zero). Bins use the reference atom force norm in eV/Å.
`SSE_share` is a fraction of total squared error; the worst 1% of frames
rounds up to six of 512.

## Data contract & caveats

- ExtXYZ: strict parsing (bad counts/species/positions/forces/pbc/singular cells, truncated or
  empty files reject). Header `weight=` (frame) × `--head-weight` (head) is applied **exactly
  once** (`frame.weight = head_w × frame_w`); the loss uses `frame.weight` only.
- Every frame needs ≥1 label (E/F/S). Train needs F labels if `wF>0`, E if `wE>0`, S somewhere if
  `wS>0` (use `--wS 0` for molecule-only data). Every provided valid/test set needs force labels.
- Valid/test species and heads must already exist in the train (or checkpoint) vocab — unseen
  Z/head is an error, never silently added.
- Gate0A parity (`--check-gate0a-parity`, auto in `--smoke`): requires `p_dim=14`, switch prod/arith,
  a frame with Stage-2 edges, representable 27-shift edges (coords unwrapped by more than one cell
  reject — wrap into the home cell first), and a finite FP16 LUT. `W6/V` mismatch is part of the
  pass criterion (tol 1e-2). Any failure is fatal (exit 1), never a silent skip.
- FP32 automatically selects warp site kernels for S1-B/P14 with `H1=64`,
  `H_exp=16` or shared `H_exp=32` and `--k2 4` (50 inputs) or `--k2 5`
  (55 inputs), plus the shared 160-unit case above. The S1-B radial
  counts cap `--k2 6` at the same widths as 5. Other site shapes and
  FP64 stay generic. Reg1 specializes S1-B edges and P14 force/dual pairs
  independently. No extra flags are needed.
- Two-sided FP32 SOAP schedules small and thin matrices separately, preserving
  the blocked preconditioner. Large Adam fields use tiled updates with one
  cautious count per field.
- FP64 SOAP: dynamic shared memory `smem_a = 2·64·68·8 = 69632 B` exceeds the 48 KiB default;
  `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, …)` opt-in is set for
  `k_soap_a`, `k_soap_ap` and `k_soap_eig` in `common/loup_f_soap.cuh`.
  FP32 eigensolves request 41,760 B for a maximum active dimension of 65–72;
  any larger active dimension keeps the grid generic (66,048 B if a 65–128 tile
  is present; dimensions above 128 use global scratch).
- Checkpoints are LOUPFV3 (modes 0/1), LOUPFV4 (mode 2), or LOUPFV5
  (private columns, with the ZBL mode stored separately). Shared models
  retain the V3/V4 layout. All store named heads, weights, e0 and full config. Save paths must
  differ from load/init sources. `--save-ckpt` writes final live+EMA; `--save-best` overwrites on
  each valid-F improvement.
