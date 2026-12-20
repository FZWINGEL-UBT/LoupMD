# Loup-F trained CUDA evaluation and fixed-cell MD

This standalone executable uses EMA weights, not a random model. It reads LOUPFV3 (ZBL 0 off, 1 legacy), LOUPFV4 (ZBL 2 shifted), LOUPFV5 (48 shared + 16 element-private first-layer columns), LOUPFV6 (experimental overlapping 64-of-128 bank), LOUPFV7 (nine extra cross-radial invariants), LOUPFV8 (P14 chemical gates and/or axial coupling), and LOUPFV9 (second scalar/vector message pass). Check ZBL mode separately for V5–V9. For V6, the engine packs the selected 64 columns for each active element once for both forward and reverse evaluation. There is no per-step router. Shared first-layer checkpoints support 16- and 32-unit dense residual readouts on the warp path at H1=64 and k2 ≥4. A 160-unit per-element readout is supported with shared H1=64, k2 ≥5 and the original 55 invariants.

V9 also supports [mode 5 tensor transport](../../docs/loup_f/ARCHITECTURE.md#second-message-pass-p14-v9). It gathers complete P14 packets **before** the pair energy and pulls back through both endpoint updates. The checkpoint selects the mode; V3–V8 models incur no message launches.

It does not install a training or inference API into `loupmd`. Use an analytic S1-B local (`--p-dim 0 --sw-mode 0`) or P14 Reg0 or Reg1 checkpoint without collective or tail terms, a named head, and one fully periodic extended XYZ record. Use `--frame N` (zero-based) for a multi-record file. The checkpoint vocabulary can include inactive species; an 83-element vocabulary does not require an 83-element simulation. Unsupported layouts and missing heads are errors.

LOUPFV10 supports [local tensor refinement](../../docs/loup_f/ARCHITECTURE.md#local-tensor-refinement-v10) with or without the reciprocal interaction. Keep `--rc2 5.2` even for local fits: the Cs core reaches 4.392 Å, beyond the 4.2 Å learned radius. For local MD the list covers only the learned radius and active core. No second pass.

LOUPFV14 compiles the element-dependent mixing matrix into the same
eight coefficients per active pair and radial channel as the ordered path.
LOUPFV15 uses the same packing with C4 learned cutoffs. The checkpoint
determines both envelopes; do not override the cutoffs at deployment.
LOUPFV16 folds the two element shape shifts and the pair gate into
the existing four P14 coefficient rows. It retains C2 and the same
two neighbor passes, not a second per-edge network.
LOUPFV17 contracts all four S1 factor pairs at setup. It retains the
V14 active-pair layout and kernels, including the analytical reverse.
LOUPFV18 uses the checkpoint's smooth compression of standardized site
invariants. It needs no new neighbor pass. Use the same `check` and
energy-conservation criteria as for the uncompressed control.
LOUPFV19 compiles a separate radial shape for each direction of a
heteroatomic pair. LOUPFV20 keeps those filters but replaces P14 pair
energies with a second scalar, vector and quadrupole interaction
(mode 7 or 8). Both use the same `--mode check` command. Neither permits
deploying the other model's second-stage weights.
LOUPFV21 rescales projected angular channels before contractions.
LOUPFV23 adds independent ordered-pair coefficients to V19 at setup,
before the sender and head gains. It uses the same directed MD kernels.
LOUPFV22 compiles separate center and sender terms into the same
directed layout as V19. Neither adds a neighbor pass.
LOUPFV24 (S1-D) and LOUPFV25 (S1-E) both use six vector channels.
They have distinct radial shapes, Gram matrices and parameter layouts.
Each uses the same skin, packing and conservation protocol as V19.
LOUPFV28 selects [S1-D packet transport](../../docs/loup_f/ARCHITECTURE.md#conditional-packet-transport-v28-experimental)
before reciprocal P14. Mode 5 uses the static mixer; mode 9 mixes
according to local and incoming vector and tensor overlap. Both reuse
the second neighbor list but add forward and reverse edge work. Neither
is a drop-in replacement for the V24 timing or stability baseline.
LOUPFV30 folds the learned rank-8, rank-16, rank-32 or full additive
(`--site-rank 64`) correction into each present
element's site matrix (50/55×64 for S1-B, 80×64 for S1-D)
and its reverse transpose at setup. No
factor multiplication inside an MD step. For S1-D with packet transport,
the folded site feeds the V28 gather and its transpose receives the full
packet adjoint. This still costs two additional edge passes. Check against the independent
FP64 evaluation before using a new fitted checkpoint.

LOUPFV31 reports `P14-field`. It evaluates the
[nonlinear field energy](../../docs/loup_f/ARCHITECTURE.md#nonlinear-field-energy-v31-experimental)
between two second-shell gathers **instead of** the reciprocal pair
kernel. Use `--mode check` on a trained checkpoint, including stress
and contacts. Do not equate packet dimensions with the V28 cost.

For a **diagnostic**, build `make oracle-work` and run
`oracle_work CHECKPOINT HEAD XYZ SEED STEPS verlet|lob4|4mn` with a
single periodic frame. Uses 300 K initial velocities, 1 fs, 0.5 Å skin.
`WORK` gives the signed excursion at the worst physical step, decomposed
into FP64 force work plus reference potential change (`path`), force
roundoff work (`impulse`) and endpoint potential discrepancy (`readout`).
The latter two are relative to the independent Gate 1 FP64 evaluator.
All probes come from the actual native trajectory, not a second run.
This does not predict where a trajectory integrated in FP64 would go.
No energy correction, qualification credit or timing from this tool.
Exit 2 still means the regular 10 ps peak check failed.

## Cavity (LOUPFV49)

Use a [trained checkpoint](../loup_f_gate1/README.md#cavity-experimental-loupfv49),
its exact source name and one fully periodic ExtXYZ frame. From the
repository root on a reserved CUDA host:

```bash
make -C tools/loup_f_md ARCH=sm_89
md=build/loup_f_md/sm_89/loup_f_md
$md --ckpt next.loupf --head dft --xyz cell.xyz --mode check
$md --ckpt next.loupf --head dft --xyz cell.xyz --mode nve --dt-fs 1 --steps 100
```

The checkpoint selects the variant. The run prints `F4=Cavity-v3 variant=G`
for the full model. The ordered quintic splines and isolated references
are compiled at EMA load. A single directed 6 Å list covers the local
environment and screened core (`ZBL=4`); the 4.2 Å bridge uses that same
list. Forces and all six strain derivatives come from the scalar energy.
Use `--no-graph` for eager execution, `--mode eval` for a single point
and `--mode check --contact 0.8` for a close-contact check. The short
example above is not a conservation or throughput qualification.

## Other standalone checkpoints

`LOUPFV48` prints `[S1] FACTO-S=1 reconstruction` and `ZBL=4`.
Use the usual `--head` and `--mode check` or trajectory flags. This is the
[five-block FACTO-S reconstruction](../loup_f_gate1/README.md#standalone-facto-s-reconstruction-experimental-loupfv48)
of [Liu et al.](https://arxiv.org/pdf/2611.03276v2), not FACTO-ACKS2.
Both the learned interaction and the screened repulsion end at 6 Å.
Opposite images share one radial projection; angular derivatives stay
directed. The isolated reference is evaluated once at fixed EMA weights.
Source and species are fixed for the system. The native graph and eager
paths use strict FP32 matrix arithmetic, not TF32, with FP64 geometry
before rounding, core and force accumulation. Building requires cuBLAS.

`LOUPFV46` prints `[S1] MIRAP-S=1` and `LOUPFV47` prints
`[S1] MIRAP-M=1`. Both use `ZBL=3`. Use the usual `--head` and
`--mode check` or trajectory flags. The [S](../loup_f_gate1/README.md#standalone-mirap-s-on-the-two-source-corpus-experimental-loupfv46)
and [M](../loup_f_gate1/README.md#standalone-mirap-m-experimental-loupfv47)
tiers follow [Wu et al., S1, Table S2](https://arxiv.org/abs/2612.16718):
6 Å radial support, 5 Å angular support, a typewise cosine-switched
GPUMD ZBL core (S26) and no additional short-range distance transform.
The full skin list is masked at the physical radii; no second packet
list or angular neighbor cap is used. On system construction the engine
folds FiLM into sender Chebyshev coefficients and merges both expert layers
once for that composition, outside the force graph. Construct a new system
when changing species, source or composition. Replication preserves the
element fractions and hence the gate. Combining disconnected fragments of
different composition can change those fractions and is **not** an
additivity test at fixed gate. The forces and strain derivatives use fixed
discrete species and source.

LOUPFV45 prints `[S1] ACE high=1`, `[S1] ACE backbone=1` and
`[S1] Site joint=1`. Its [additional density products](../loup_f_gate1/README.md#octupole-and-hexadecapole-orientations-experimental-loupfv45)
use 64 more FP32 values (256 bytes) per atom than V44, with no added
edge work or graph inputs. Forward and adjoint respect each center's
degree limit even if the reverse edge has a higher-order environment.
The same `check` and trajectory flags apply. For mixed-degree testing
the signed G vocabulary has Sr/Ti/O at degrees 2/4/3; Si/O are both 3.
A material containing no degree-four centers cannot test `HHH`.

V45 sm86 execution control: signed G-42 after 32 start32 updates
(`ac24032d5a1c`), STO-40 and Si12O4 nominal and at 0.8 Å. Maximum
FP32 vs FP64 force RMSE `3.433e-7` eV/Å, stress difference `1.715e-8`
eV/Å³; energy differences gave maxima `5.246e-7` eV/Å for the probed
force and `1.716e-8` eV/Å³ over the six strains. Both O(3) signs
passed. The production sm89 binary passed the same four static checks,
including the mixed-degree contacts. On sm86, STO-40 graph and eager
had identical printed NVE step rows
through step 32 (300 K initial velocities, 1 fs Verlet, seed 42);
deleting the last atom for a partial CTA passed memcheck, racecheck
and synccheck. Raw logs and arguments:
`/mnt/homes/zwingel/loup-f3r-kernel/backbone45/qa/`. This checks
execution and derivatives, not a trajectory or accuracy qualification.

LOUPFV44 prints `[S1] ACE backbone=1` **and** `[S1] Site joint=1`.
It mixes [128 angular density products](../loup_f_gate1/README.md#learned-angular-density-products-before-site-communication-experimental-loupfv44)
into the 80 V42 site inputs before neighbor communication. The same
V42 list, reciprocity, graph and `check` controls apply. The extra
FP32 scratch is 128 floats (512 bytes) per atom, not per edge.
Reverse reuses that space for product adjoints; the extra density
forces enter the original S1 force and virial. `make census` includes
`ace::k_products` and `ace::mix`. Lifting with a zero mixer retains
this work. V42 and earlier checkpoints do not allocate or run it.

Native smoke receipt: the G-42 lift after 32 updates on start32 (`2d3bc721c496`)
passed STO-40 and Si12O4 `check` on sm89, at normal and 0.8 Å separation,
including both O(3) signs. Worst FP32 vs FP64 force RMSE was `4.181e-7`
eV/Å and stress discrepancy `1.936e-8` eV/Å³. Worst energy-difference
checks: `6.06e-7` eV/Å for the probed force and `1.94e-8` eV/Å³ across
six strains. STO-40 printed identical NVE step rows in graph and eager
mode (32 steps at 1 fs, 300 K initial velocities, Verlet, seed 42).
The two-checkpoint graph run recorded 31 timed graph launches per arm
per run. STO-40 minus the last atom passed memcheck, racecheck and
synccheck. See `/mnt/homes/zwingel/loup-f3r-kernel/backbone44/qa/`
for arguments, training checkpoints and logs. These are execution and
derivative checks, not accuracy, stability or throughput qualifications.

LOUPFV43 prints `[S1] Angular transport=1`. The
[pre-Gram vector and tensor update](../loup_f_gate1/README.md#pre-gram-angular-transport-experimental-loupfv43)
uses the existing S1 list out to `rc1` (5.2 Å for the matched V35
recipe), not the shorter element-pair spline support. It adds one
directed gather per image list and its reverse, with two ranks and
344 bytes of FP32 scratch per atom, no edge tape. Reverse uses the
negated image displacement for the incoming force and counts each
directed term once for strain. A zero-gain V35 lift still executes
both gathers. The P14 kernel, cutoff radii and MD CLI are unchanged.
Run `make census` to inspect `k_angular_md` and `k_angular_strain`.

**V43 replay fix, separate from the `fe1c4d6c62` study.** The original
two warps added rank forces to the same FP64 core force in unspecified
order. A two-order diagnostic on the initial STO-5000 frame found
513 unequal components **before** the final S1/P14 addition for E24
Q-42, zero for the zero-gain lift. Each atom now adds core, rank 0
then rank 1 in fixed order. The V43 strain increment uses a fixed
FP64 tree over rank partials stored temporarily in the consumed
packet-adjoint buffer. This is not a bitwise guarantee for the legacy
total energy or stress reductions.

On leeloo, the first 32 Verlet steps (`--seed 42 --temp 300 --dt-fs 1
--skin 0.5`) gave identical printed MSD for two graph launches and an
eager run. The 39-atom tail fixture (STO-40 minus its final atom)
passed memcheck, racecheck and synccheck. Q-42 passed FP64 parity,
energy differences for force and six strains, and O(3) on STO-40 and
Si12O4, nominal and 0.8 Å. The separate Q-43 STO contact stress
error remained `1.2351e-7` eV/Å³, **above** the original `1.1354e-7`
limit. A different FP32 reference reduction can change the printed
limit; it does not overturn that failure. Logs and diagnostic:
`/mnt/homes/zwingel/loup-f3r-kernel/angular-replay/`. No prior motion,
timing or model qualification result is replaced.

LOUPFV42 prints `[S1] Site joint=1` and performs an additional
[pre-P14 site update](../loup_f_gate1/README.md#pre-p14-site-interaction-experimental-loupfv42)
on the existing S1 list. Its smooth weight extends to `rc1`, **not** to
the shorter species-pair support of the S1 splines. The packet and
site energy both depend on this update. The existing V35 reciprocal
pair kernel is unchanged. The site pass and its transpose use atom-only
scratch (34 FP32 values per atom), including in CUDA graphs. Even with
zero feedback amplitudes the checkpoint takes the full V42 path;
a zero lift is a cost control, not a way to disable the kernels.

LOUPFV41 uses [nonlinear scalar products](../loup_f_gate1/README.md)
instead of the V40 quadrupole term. Both run in the same reciprocal
pass as standard P14, with different compiled specializations.
`[S2] Scalar joint=1` identifies V41; the bond joint is off.

LOUPFV40 adds the [bond joint](../loup_f_gate1/README.md) to V35 P14.
The existing reciprocal SIMT pass includes both quadrupole projections,
the nonlinear gate and their effect on forces and stress. No new list or
edge tape is needed. The executable reports `[S2] Bond joint=1` for this
checkpoint and `0` otherwise. Use the same `--mode check` and
`--contact 0.8` controls as V35; the checkpoint selects the variant.

LOUPFV39 applies one or two compact matrix products per latent
channel to S1-D before Gram, Gaunt and P14 emission. No additional
neighbor traversal. Check trained forces, virials and close contacts:
at depth two, undoing the second additive update in FP32 need not
reconstruct the first input bit-for-bit.

LOUPFV38 selects S1-F. Compile 32 directed filters rather than 28;
retain the same pair support and spline degree as the fit. Two
four-channel Gram blocks and one cross-block contraction per angular
rank 1 and 2 feed the same 80-input layer. P14 uses all eight copies
of each rank. No additional neighbor traversal.

LOUPFV37 uses the same sixteen first-stage controls as V35 but six
per interval, with a quintic cardinal basis. The interior joins are
C4. The physical cutoff and core keep their original smoothness.
The checkpoint selects both degree and packet gating.

LOUPFV36 changes how each site emits the two vectors and one quadrupole
of P14. Each radial copy gets an independent scalar multiplier shared
by all its spatial components. The same warp evaluates and differentiates
the gates. It reuses the angular adjoint buffer until the reverse writes
the projections; there is no new edge visit or stored edge feature.

LOUPFV35 compiles sixteen cubic spline controls per ordered pair and
first-stage channel. The forward and conservative force pass use four
adjacent controls with the same interval for both directions. The second
interaction still uses the original eight-term basis. No sampled-force
interpolation or additional edge traversal.

LOUPFV34 rotates pairs of projected radial channels with angles set
by the local scalar densities. Unlike static site weights, these
rotations change during MD. Both contractions and packet emission
use the rotated channels. The same force check covers their derivatives.

LOUPFV33 splits the adaptive transport filters from the reciprocal
pair filters. Both tables are compiled once for the active species.
The forward and reverse message gathers read the same transport table.
The optional pair-dependent S1 support still applies to S1 only.

LOUPFV32 uses [element-pair S1 cutoffs](../loup_f_gate1/README.md)
from 0.8 × `rc1` to `rc1`. The list still covers the full range of
both stages and the core. The two S1 passes skip inactive edges
before projecting the ordered filters. `harmonic` and `oracle_verlet`
count crossings at the pair-specific radius.

LOUPFV29 changes S1 radial resolution, not the cutoff or list.
Chemical quartic and bounded rational modes compile one constant per
active unordered pair at setup. Both directions share that phase and
its derivative. The cap applies to the chemical parameter, not distance.
Neighbor builds keep atom-index order within a bin. This fixes the
order of FP32 moment sums for graph and eager runs; FP64 global
energy and virial atomics still need roundoff tolerance.

From the worktree root, build for the device architecture with the CUDA compiler on PATH:

```sh
make -C tools/loup_f_md ARCH=sm_89 NVCC="$(command -v nvcc)" all census
bin=build/loup_f_md/sm_89/loup_f_md
```

Run **each** command under the required GPU reservation/idle guard. Replace `matpes` with the exact checkpoint head, e.g. `omat24` or `dft`, and supply the matching geometry.

For single-point property panels, the separate `oracle-panel` make
target builds `oracle_panel CHECKPOINT HEAD PANEL.xyz`. It evaluates
each periodic structure independently with the FP64 EMA reference.
Outputs are cell energy including E0 and the core, compression-positive
pressure, and component force RMS, not force error. `Z=0` denotes a
multi-element cell. This diagnostic is not an MD timing path.

```sh
"$bin" --ckpt model.loupf --head matpes --xyz nominal.xyz --mode eval
"$bin" --ckpt model.loupf --head matpes --xyz nominal.xyz --mode check
"$bin" --ckpt model.loupf --head matpes --xyz close.xyz --mode check
"$bin" --ckpt model.loupf --head matpes --xyz nominal.xyz --mode nve --temp 300 --dt-fs 1 --steps 10000 --every 250
"$bin" --ckpt model.loupf --head matpes --xyz nominal.xyz --mode heat --temp 300 --end-temp 5000 --damp-fs 100 --dt-fs 1 --steps 10000 --every 250
```

`eval` prints total energy (eV), forces (eV/Å) and tensile-positive configurational stress (eV/Å³, **xx yy zz xy xz yz**, not ASE's six-element order). `check` compares this full potential, including E0 and ZBL, against the Gate 1 FP64 primal with the same EMA parameters. This is numerical parity, **not** a fit score against the labels. Limits use three times the Gate 1 FP32 error with absolute floors (energy per atom and per-component force RMS: 1e-5; maximum stress: 1e-7). `F_signed` is the mean force error projected onto the sign of each reference component, so systematic shrinkage is negative. The finite differences differentiate FP64 total energy along the largest-magnitude force component and six homogeneous strains. The two O(3) checks transform the lattice and positions, comparing energy, rotated forces and rotated stress for a reflection and a proper rotation. The two FP32 evaluations get twice the single-evaluation limits. For a real short-contact probe pass its own file without any perturbation. Optional `--contact 0.8` instead **modifies** the shortest distinct-atom bond of the input cell for a separate diagnostic.

`nve` and `heat` are independent starts from the specified frame. NVE defaults to FP64 velocity Verlet; heating uses a Langevin target-temperature ramp. `--every` sets the reporting interval only. `min_A` is the sampled nearest separation; `closest_A` covers all steps. `MSD_A2` and `fraction_gt_1A` describe displacement from the starting configuration, not a thermodynamic melting criterion. Examine measured `T_K`, close encounters and potential energy as well as disorder; a completed heating run does not exclude collapse.

Heating also reports `closest_pair`, the atom indices (zero-based), and the step at the closest sampled periodic separation, including the initial frame. This identifies one pair if several tie.

To follow one continuous temperature cycle without restarting the velocities,
thermostat or noise sequence:

```sh
"$bin" --mode heat --ckpt model.loupf --head matpes --xyz nominal.xyz \
  --temp 300 --end-temp 5000 --damp-fs 100 --dt-fs 1 --steps 10000 \
  --hold-steps 2000 --cool-steps 10000 --every 250 --trajectory cycle.xyz
```

The two optional segments **add** steps to the first ramp. Hold keeps the
final target fixed; cooling requires a rising first ramp and returns the
target to `--temp`. Reports include both junctions, the start and the last
step. The measured temperature need not equal the target.

`--trajectory` writes a **new** ExtXYZ file at report boundaries in `nve`
or `heat` mode, never during mirrored timing. Positions are unwrapped (Å).
`velocity_A_fs` is in Å/fs, `pred_force` in eV/Å, `pred_PE_eV` and `KE_eV`
are cell energies. These predictions are not DFT labels. Use an independent
reference to interpret changes in short bonds or potential energy.

## Mirrored whole-NVE comparison

On a guarded native Linux workstation, use `--ckpt` for A and `--compare-ckpt` for B. For example, with matched K5 and V11 models and a common frame:

```sh
"$bin" --mode nve --ckpt "$k5" --compare-ckpt "$v11" --xyz "$xyz" --head matpes \
  --frame 0 --integrator verlet --dt-fs 1 --temp 300 --seed 42 --skin 0.5 --steps 10000 --every 250
```

Comparison requires explicit `--steps` at least twice `--every`. It runs **A B B A B A A B** sequentially in one process. Both checkpoints must support the named head and all input elements; head IDs and species indices are mapped independently. Each run starts from the original geometry and seeded velocities with a fresh model, CUDA constant uploads, neighbor list and force graph. The trajectories may diverge. Initialization and the first `--every` steps are untimed, but **all** steps count for the unchanged energy gate. A failed gate returns status 2 after both mirrors; a short run still reports `NOT_10PS`.

Each `nve_clock` line measures synchronized wall time through the last step, including force graph launches, integration, neighbor checks and rebuilds, observables, host transfers, reporting and memory sampling. `steps_s` and `ns_day` are physical steps per second and simulated nanoseconds per day; `ns_atom_step` is wall nanoseconds per atom per physical step. `total_forces` includes initialization; `timed_forces`, `timed_graph_launches` and `timed_rebuilds` cover only the measured interval. With `--no-graph`, the graph count should be zero. `nve_ratio` divides B wall time by A wall time separately for each four-run order and overall; below one means B took less time. Use sustained runs (at least three timed seconds per arm on power-capped Ada), recording shared processes and clocks.

At the synchronized warm boundary, each subsequent reporting boundary and the final step, `cudaMemGetInfo` samples **device-wide** free memory. `max_sampled_used_bytes = total_bytes − min_free_bytes` includes driver/context and other processes; it is neither a per-model allocation nor an absolute peak. The executable (`/proc/self/exe`), checkpoint and XYZ IDs use the engine's non-cryptographic file fingerprint. Record SHA-256 separately for archival comparisons. Do not use the local 5060 Ti for timings or VRAM.

For per-process residency set `LOUP_F_NVML_TRACE` to a new absolute
CSV path before running `benchmark_reference.sh`. Install `nvidia-ml-py`
in the observer environment. Use the same `benchmark_memory.py` observer
around native runs. Sample the child PID rather than subtracting two
device totals. Record both the synchronized MD window and full process,
which can include model conversion. The 20 ms samples include the CUDA
context and allocator caches and can miss transient peaks.

[Matched Ada observations](../../docs/loup_f/memory50.csv) use the same
two STO input hashes across 13 models. At 40 → 5,000 atoms, sampled MD
maxima in MiB were 168 → 198 for V19, 168 → 200 for V24, 246 → 676 and
280 → 800 for native MACE-OMAT-0 Small and Medium. Host-stress reference
paths ranged from 1,048 (GRACE-1L) to 7,544 (GRACE-3L-large) at 5,000;
DPA4C Mini used 1,352 in MD but 4,904 over the whole process. Different
libraries, run lengths, reporting cadence and warmup costs: these are
deployment footprints, **not** per-model tensor sizes, mirrored speed
trials or limits on feasible problem size. Exact settings, sample counts,
checkpoint, log and trace hashes are in the CSV.

## Optional two-stage NVE

`--mode nve` defaults to `--integrator verlet`. Only NVE accepts `--integrator`. To compare the two-stage minimum-norm integrator on exactly the same physical time grid, use:

```sh
"$bin" --ckpt model.loupf --head dft --xyz valid.xyz --frame 0 --mode nve --integrator 2mn --dt-fs 1 --temp 300 --steps 10000 --every 250
```

For physical step `h`, the kick-first palindrome is `K(λh) D(h/2) K((1−2λ)h) D(h/2) K(λh)`, where `K` changes velocity by force divided by mass times duration, and `D` advances position at fixed velocity. `λ = 0.1931833275037836`. See [Omelyan, Mryglod & Folk, Phys. Rev. E **65**, 056706 (2002)](https://doi.org/10.1103/PhysRevE.65.056706), [Eqs. (13) and (16)](https://arxiv.org/abs/cond-mat/0110438). This symmetric second-order splitting is not two half-sized Verlet steps. It needs **two new full force evaluations per step** (20,001 including initialization here), checking the neighbor list after both drifts. `min_A` includes both stages, while PE, KE and all energy statistics use only full-step states after the final kick. No energy correction is applied. `2mn_peak10ps` uses the same threshold below, but **cannot pass the required Verlet gate** (`verlet_gate10ps=NOT_RUN`).

## Experimental shifted-force NVE

`--mode nve --integrator hfg4` is a **three-force** reversible fourth-order
experiment ([Hessian-free force-gradient integrators, Eq. 24](https://arxiv.org/html/2403.10370v2#S3.E24)).
Use endpoint kicks of duration `h/6`, two drifts of `h/2`, and a central
kick of `2h/3` evaluated at `q_mid + h² F(q_mid)/(24 m)`. The unshifted
midpoint is restored before the second drift. Minimum separation and skin
checks include the displaced probe; PE, KE and saved trajectories use
physical endpoints. At 1 fs this costs 30,001 forces over 10 ps including
initialization. It is **not symplectic**: a passing `hfg4_peak10ps` is not
a Verlet pass or evidence against long-time drift.

## Experimental reflected midpoint at 1 fs

`--mode nve --integrator hy4` uses one [HFG4](https://arxiv.org/abs/2403.10370)
startup step. Keep its shifted midpoint `m−`. Instead of two midpoint
evaluations at every subsequent step, use the following symmetric
half-grid relation and evaluate the full force once there and once at
the new endpoint, with a skin check at both positions. For acceleration
`a = F/mass` and step `h`:

```text
m+ = 2 x − m− + h² a(x)/4
x' = x + h v + h² [a(x)/6 + a(m+)/3]
v' = v + h [a(x) + 4 a(m+) + a(x')]/6
```

The reflection matches the Taylor sum of positions at ±h/2 through
third order; the initial HFG4 probe also matches the half-step through
third order. The physical endpoint velocity drives the next step.
For a harmonic mode `s=(hω)²`, eliminating probes gives the position
recurrence `x[n+1]+x[n−1]=(2−s+s²/12)x[n]`. The probe also has a
parasitic alternating mode. Oscillator accuracy alone cannot establish
nonlinear stability. This is not a symplecticity claim or a restart
from `(x,v)` alone: reverse the history side by reflection first.

10,000 steps require 20,002 force evaluations including initialization.
The same physical `PE+KE` peak gate includes startup and all endpoints.
No subcycling, force reuse in place of a new evaluation, or energy
correction. The result is `hy4_peak10ps`, never a Verlet pass.

## Experimental two-force hybrid at 1 fs

`--mode nve --integrator hm4` uses three HY4 steps (including its
HFG4 startup), then one reflected midpoint and one fresh endpoint
evaluation per **1 fs**. Check skin and minimum separation at every
evaluation. Including startup: 20,002 forces in 10 ps, same as HY4.
`hm4_peak10ps` checks unmodified endpoint PE + KE including startup;
it does not run or qualify Verlet.

Use the displacement polynomial of SY4 below ([Quinlan 1999](https://arxiv.org/abs/astro-ph/9901136)),
but include the staggered probes. Write `a[n] = h² F(x[n])/mass`,
`p[n] = h² F(m[n])/mass`, where `m[n]` lies between steps n and n+1,
and `d[n] = x[n] − x[n−1]`. The recurrence derived here is

```text
m[n] = 2 x[n] − m[n−1] + a[n]/4
d[n+1] = d[n−2] + (9 a[n] + 6 a[n−1] + 9 a[n−2])/16
                 + (p[n] + 2 p[n−1] + 2 p[n−2] + p[n−3])/4
x[n+1] = x[n] + d[n+1]
```

Center on n−1. The endpoint and midpoint weights each sum to 3/2,
so the net response to an imposed sinusoid at one cycle per step
is zero on the exact time grid. Their joint second moment divided
by two is 5/4, matching the fourth derivative in the position
difference. This is a quadrature hypothesis, not a drift bound.
Reconstruct velocity independently from the last three displacements
as in SY4, using seven-point closed Newton–Cotes for the acceleration
integral. In half-step lags from the new endpoint the weights for
scaled accelerations in `h v` are `(41,180,18,136,9,36,0)/280`.
Velocity does not feed back into the positions after startup.

The three-step displacement mode and alternating probe mode can
both pick up errors. This is a history-dependent diagnostic, not a
symplectic splitting or a restart from coordinates and velocities alone.

## Experimental reflected Lobatto probes at 1 fs

`--mode nve --integrator lob4` is a separate fixed-cell experiment, not
Verlet. It evaluates three fresh full forces per physical 1 fs step
(two internal probes and the endpoint), plus the initial force and
one trial on startup: 30,002 evaluations in 10 ps. Every evaluation
checks the skin. Gate the actual endpoint PE + KE including startup.

Use four-point Gauss–Lobatto quadrature with nodes `0,c,d,1`, where
`c=(5−√5)/10`, `d=1−c`, and weights `(1,5,5,1)/12`. The goal is to
reduce aliasing of rapid force variations: the quadrature response
to a sinusoid of one cycle per step is `(1+5 cos(2πc))/6`, versus
−1/3 for Simpson. This is not a predicted accuracy ratio for real MD.

For each component, let `u=h v`, `a=h² F(x)/m` and `T(t)=x+t u+t² a/2`.
Subtract `(T(−c),T(−d))` from the last pair of probes in reverse order.
Reflect that residual by `R=I−2 w wᵀ/(wᵀw)`, `w=(c³,d³)`, and add
`(T(c),T(d))`. This flips the signed cubic Taylor term. On startup,
estimate `h³ x'''` by `(a(T(c))−a(x))/c` for the two cubic Taylor
predictions. With fresh scaled accelerations `p,q` at these positions:

```text
x' = x + u + (a + 5 d p + 5 c q)/12
h v' = u + (a + 5 p + 5 q + a(x'))/12
```

This explicit probe recurrence is not implicit collocation. The
extended state includes the previous two probe positions: reflect
to the other side of the endpoint and swap them before reversing.
Neither symplecticity nor nonlinear stability follows from the
oscillator. No velocity rescaling, shadow energy or altered threshold.

## Experimental single-force NVE after startup

`--mode nve --integrator sy4` tests a symmetric fourth-order **multistep** method. It does not change the timestep, energy, forces, masses or temperature initialization. It advances the positions differently from Verlet. It uses three physical steps of 4MN to start, then **one full new force per step**: 10,013 calls including initialization for 10 ps at 1 fs. All three startup steps count toward the peak. The skin is checked at every force evaluation. Only the startup uses internal stages.

For displacement `d[n] = x[n] − x[n−1]`, acceleration `a[n] = F[n]/m` and step `h`, use

```text
d[n+1] = d[n−2] + h² (5 a[n] + 2 a[n−1] + 5 a[n−2])/4
x[n+1] = x[n] + d[n+1]
v[n+1] = (d[n+1] + d[n] + d[n−1])/(3h)
         + h (13 a[n+1] + 36 a[n] + 9 a[n−1] + 2 a[n−2])/40
```

The velocity comes from integrating a cubic acceleration interpolant over the preceding three intervals, weighted by `1−u/3` for time `u` steps before the endpoint. It enters the ordinary kinetic energy, not the next displacement. There is no energy projection. For the position formula choose `ρ(z) = (z−1)²(z²+z+1)` and match Taylor coefficients through fourth order using [Quinlan, equations 2 and 7](https://arxiv.org/abs/astro-ph/9901136). This is not the paper's SY8. The extra roots allow parasitic three-step oscillations. Even linear stability requires `hω < √2` for a harmonic mode of angular frequency `ω`; nonlinear resonance can occur inside that interval. Check stiff contacts separately. Reinitializing from positions and velocities alone does not reproduce a multistep history.

This is a fixed-cell NVE diagnostic, not a production replacement. The runner reports `sy4_peak10ps` against the same physical peak threshold and always prints `verlet_gate10ps=NOT_RUN`. The native oscillator checks the force count and convergence of both state and energy; the existing reversal checks apply only to the splittings.

### Experimental six-step recurrence at 1 fs

`--mode nve --integrator sy6` is a separate fixed-cell diagnostic for stiff starts, **not** a Verlet result or a guarantee of better stability. It requires the original 1 fs step. Use the same input, seed and temperature as the controls:

```sh
"$bin" --ckpt "$checkpoint" --xyz "$xyz" --frame 194 --head matpes --mode nve \
  --integrator sy6 --seed 42 --temp 300 --dt-fs 1 --steps 10000 --skin 0.5 --every 250
```

The first five physical steps use 4MN, including all its neighbor checks and separation samples. Each later step evaluates the same conservative force once. For `N` steps the total is `1 + N + 4 min(N,5)` including initialization: **10,021** for 10 ps. Every endpoint, including startup, enters the unchanged **0.02 meV/atom** peak test of physical PE + KE. Output is `verlet_gate10ps=NOT_RUN sy6_peak10ps=...`. A short run never qualifies.

With `d` and `a` as above, the symmetric position recurrence and independent endpoint velocity are

```text
d[n+1] = d[n−4] + h² (67 (a[n] + a[n−4]) − 8 (a[n−1] + a[n−3]) + 122 a[n−2])/48
x[n+1] = x[n] + d[n+1]
v[n+1] = (d[n+1] + d[n] + d[n−1] + d[n−2] + d[n−3])/(5h)
         + h (610 a[n+1] + 2375 a[n] + 500 a[n−1] + 1250 a[n−2] + 250 a[n−3] + 55 a[n−4])/2016
```

These coefficients are derived here, not a tabulated SY8 method. Using [Quinlan (1999), §§2–3, 5](https://arxiv.org/abs/astro-ph/9901136), choose `ρ(z) = (z−1)(z⁵−1)` and match through sixth order. The velocity integrates a quintic acceleration interpolant at lags 0–5 with weight `1−u/5`, giving sixth-order reconstruction for smooth exact histories. It affects KE, never positions or forces. There is no energy correction. The 4MN starter is fourth order; its history errors can limit convergence, so sixth order of the recurrence does **not** guarantee sixth order of the complete run.

The four parasitic roots at zero frequency are the nontrivial fifth roots of unity. For an oscillator let `s = (hω)²`, `y = z + 1/z`. The characteristic polynomial divided by `z³` is

```text
P(y) = (y−2)(y²+y−1) + s (67 y²−8 y−12)/48.
```

For `0 < s < 12/17`, the signs at `y = −2, 0, 1, 2` are `−, +, −, +`: three distinct roots inside `(−2,2)` give six simple unit-circle roots. At `s = 12/17` a pair collides at `z = −1`. The linear interval is **narrower** than for `sy4`; anharmonic contacts can excite parasitic resonances even inside it. Positions and velocities alone are insufficient for a multistep restart.

The native `integrator-test` checks fresh forces at every step, state and physical energy orders on a smooth oscillator over more than one period, and bounded versus deliberately unstable trajectories at `hω = 0.83` and `0.85`. These dimensionless oscillator probes do not change MD timesteps or qualify a trained potential.

## High-accuracy NVE at 1 fs

Use `--integrator 4mn` for stiff starts such as unrelaxed Si₁₂O₄ where 2MN still fails. For the 40-atom contact-trained STO specialist, **prefer 2MN**: it met the same peak limit on all five starts with two rather than five new forces per step. Always run the separate Verlet control when evaluating the Verlet gate.

```sh
# Joint-24 MatPES head, zero-based development frame 194 (or frame 0 of its single-record export).
"$bin" --ckpt "$checkpoint" --xyz "$xyz" --frame 194 --head matpes --mode nve \
  --integrator 4mn --seed 42 --temp 300 --dt-fs 1 --steps 10000 --skin 0.5 --every 250
```

`4mn` is the fourth-order, symmetric Omelyan–Mryglod–Folk **4MN5FV** split, not four Verlet steps. For one physical step `h`, alternate six kicks and five drifts with the following signed fractions of `h` ([Takaishi & de Forcrand, Eqs. 24–25](https://arxiv.org/abs/hep-lat/0505020)):

- Kicks: `θ, λ, ½−λ−θ, ½−λ−θ, λ, θ` with `θ = 0.08398315262876693`, `λ = 0.6822365335719091`.
- Drifts: `ρ, μ, 1−2(ρ+μ), μ, ρ` with `ρ = 0.2539785108410595`, `μ = −0.03230286765269967`.

Each drift checks the skin, refreshes the full conservative force and contributes to the minimum separation. Reusing the endpoint force gives **50,001 evaluations** for 10,000 steps including initialization. Only the endpoint after the last kick contributes to PE + KE, with physical masses and no correction. `4mn_peak10ps` applies the unchanged limit; `verlet_gate10ps=NOT_RUN` is explicit.

For the [native oscillator test](../../docs/loup_f/qualification_nve_oscillator.csv), append `integrator-test` to the build command above and run `build/loup_f_md/sm_89/test_integrator` under the GPU guard. It checks force counts and reversal, and compares the numerical trajectory with the exact solution. Halving the step reduced 4MN state error by 16.0× and peak energy error by 16.1×; the largest reversal error across methods was below 5×10⁻¹⁶. These are smooth oscillator results, not an order guarantee on a learned potential.

### Experimental four-force NVE at 1 fs

To test a cheaper fourth-order splitting, replace `--integrator 4mn` in the same NVE command with `--integrator ma4` or `--integrator vefrl`. Each uses **four new full conservative forces per physical step**, including the endpoint reused for the next initial kick. No separate warm start: **40,001 evaluations** for 10,000 steps including initialization. Each signed drift checks the skin, refreshes the force and contributes to the minimum separation. Only full-step physical PE + KE enters the unchanged peak test (`ma4_peak10ps` or `vefrl_peak10ps`, always `verlet_gate10ps=NOT_RUN`).

- **MA4** is the asymmetric symplectic [McLachlan–Atela fourth-order RKN method](https://doi.org/10.1088/0951-7715/5/2/011) for quadratic kinetic energy. Apply `K(bᵢh) D(aᵢh)` in the listed order ([MD convention, Eq. 7](https://arxiv.org/abs/0711.3466)). There is **no final kick**. The inverse applies `D(−aᵢh) K(−bᵢh)` from the last pair back to the first, not the forward sequence with negative `h`.
  - `b = (0.1344961992774310892, −0.2248198030794208058, 0.7563200005156682911, 0.3340036032863214255)`
  - `a = (0.5153528374311229364, −0.0857820194129736460, 0.4415830236164665242, 0.1288461583653841854)`
- **VEFRL** uses the velocity-specific [Omelyan, Mryglod & Folk coefficients, Eqs. 19 and 21](https://arxiv.org/abs/cond-mat/0110585), **not** Eq. 17 used in the historical `efrl` screen below. Alternate five kicks `(ξ, χ, 1−2(χ+ξ), χ, ξ)` with four drifts `(½−λ, λ, λ, ½−λ)`, where `ξ = 0.1644986515575760`, `χ = 1.235692651138917`, `λ = −0.02094333910398989`. This palindrome is self-adjoint.

The native oscillator checks each forward force count, fourth-order convergence of state and peak physical energy error, and the actual inverse. Neither method is qualified on a stiff cell by oscillator convergence alone.

### Small-cell comparison

[Paired trajectories and commands](../../docs/loup_f/qualification_nve.csv) · [Nominal and close checks](../../docs/loup_f/qualification_nve_checks.csv) · [Fourth-order screen](../../docs/loup_f/qualification_nve_screen.csv)

Peak **meV/atom**, worst over the listed starts, 10 ps at 1 fs, 300 K initial, no equilibration, graph on, RTX 4000 Ada. These are [development probes](../../docs/loup_f/PRETRAINING_LONG.md), not independent test data. The joint-24 checkpoint uses seed 42, its matching DFT head and velocity seeds 42–44. STO uses the `dft` head of each contact specialist with velocity seed 42, plus velocities 43 and 44 for training seed 42.

| Cell | Starts | Verlet | 2MN | 4MN |
|---|---:|---:|---:|---:|
| STO, 40 atoms | 5 | 0.04196 | 0.00218 | 0.000444 |
| Si₁₂O₄ | 3 | 0.77170 | 0.10696 | 0.009762 |
| Cd₄Se₁₂ | 3 | 0.11697 | 0.00858 | 0.001346 |
| Na₃AsCl₆ | 3 | 0.03396 | 0.00626 | 0.001708 |
| Rb₂NaGdCl₆, Ba₄In₂Ag₄, PmDy₂Y₇ | 9 | 0.01797 | 0.00251 | 0.002233 |
| **Passed 0.02 peak** | **23** | **9** | **20** | **23** |

The separate `--no-graph` runs for training and velocity seed 42 on Si₁₂O₄ and STO agreed with graph mode at every printed step (`--every 1`) for all three integrators. Recomputing peak excursions from printed PE and KE gave the same decisions. `printed_PE_KE_peak_meV_at` uses only printed rows and their rounded energies; use `max_abs_meV_at` for the gate. The commands in the CSV use `xyz` matching the indicated SHA-256, with broad inputs exported as single records and STO using the full QE validation file. All ten numerical checks passed, including the two real sub-ångström probes and the 0.8 Å STO perturbations.

The Si₁₂O₄ screen compared four kick-first splittings. The three-force Forest–Ruth (`fr`) and four-force extended variant (`efrl`) passed 0/3 and 2/3 respectively ([Omelyan et al., Eqs. 8, 17 and 21](https://arxiv.org/abs/cond-mat/0110585)). Five-force 4MN and six-force [Blanes–Moan S₆, Table 2](https://personales.upv.es/serblaza/2002JCAM.pdf) (`bm6`, kicks `a`, drifts `b`) passed 3/3. Only the cheaper of those two is available here; `fr`, `efrl` and `bm6` identify experimental binaries, not current CLI options. The later Si₁₂O₄ runs repeat the same starts, not additional evidence of generalization.

**Numerical conservation is not a model validation.** Despite small 4MN energy errors, the two unrelaxed broad cells ended at 1,354–2,207 K with 99–190 Å² MSD. Changing integrators neither relaxes these structures nor establishes a stable phase or accurate forces.

### Separate robust-fit check

[Robust trajectories](../../docs/loup_f/qualification_nve_robust.csv) · [Numerical probes](../../docs/loup_f/qualification_nve_robust_checks.csv) · [Oscillator](../../docs/loup_f/qualification_nve_robust_oscillator.csv)

On the same two unrelaxed cells with the robust joint fits (training seeds 42–44, velocity seed 42), all 12 nominal and real close-contact checks passed. The full panel used an RTX 5060 Ti for accuracy only, graph on, 1 fs, 10 ps, same peak limit. Worst peak over training seeds in meV/atom:

| Cell | Verlet | 2MN | 4MN |
|---|---:|---:|---:|
| Si₁₂O₄ | 0.67372 | 0.13222 | 0.007493 |
| Cd₄Se₁₂ | 0.10941 | 0.00762 | 0.001251 |
| **Passed 0.02 peak** | **0/6** | **3/6** | **6/6** |

The 4MN final temperatures spanned 1,677–2,927 K. Do not compare the two panels as a training ablation: both weights and hardware differ. A separate, incomplete RTX 4000 Ada run of robust seed 42 on Si₁₂O₄ also failed Verlet and 2MN (0.98968 and 0.03998); those two results are not pooled with the complete panel.

## Local harmonic diagnostic

Build `make -C tools/loup_f_md ARCH=sm_89 NVCC="$(command -v nvcc)" harmonic`.
For a 40-atom periodic probe run `OPENBLAS_NUM_THREADS=1 python3 tools/loup_f_md/harmonic.py --native build/loup_f_md/sm_89/harmonic --ckpt MODEL.loupf --head matpes --xyz sto-40.xyz --seeds 42 43 44` under the GPU guard.
The FP64 central differences keep images fixed. Check `near_cutoff_edges` and the stencil residuals. The quadratic keeps the starting force and uses the same initial velocities as MD. A saddle can diverge even when the real potential is stable; positive-mode-only diagnostics are not replacements for either the full quadratic or nonlinear trajectory.

## NVE: peak excursion is not drift

For each step including the start, let `dE = 1000 * ((PE + KE) - (PE + KE)_initial) / N` in meV/atom. `final_meV_at` is the signed endpoint. `max_abs_meV_at` is the largest absolute excursion at **any step**, not just printed steps. The 10 ps gate passes only if this peak is at most **0.02 meV/atom**. A short run reports `NOT_10PS`, never a gate pass. `fitted_meV_at_ps` is the least-squares slope of dE versus time over all samples in meV/atom/ps; `fitted_meV_at` is that slope times the simulated duration. Neither a small fitted drift nor a small endpoint overrides a failed peak gate. Exit status 2 denotes a failed numerical or peak gate; status 1 reports an input or runtime error.

## Trained-checkpoint checks and physical limits

With the commands above (default seed 42, skin 0.5 Å, graph enabled), the two STO-QE specialists on validation frame 0 and the two seed-42 32k Reg1 checkpoints on their respective validation probes passed E/F/stress parity, finite differences and O(3). The separate unmodified real contacts also passed: MatPES record 40 (H₁₆, 0.707 Å) and OMat24 record 355 (H₄In₂Sn₄, 0.859 Å). Record numbers below refer to the original validation sets, **one-based**; a single-record export uses `--frame 0`.

| 10 ps probe | Fitted drift (meV/atom/ps) | Fitted total (meV/atom) | Peak (meV/atom) | Final NVE K | Final heat K | Heat MSD (Å²) | Heat minimum (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|
| STO-QE Reg0 | +0.000286 | +0.00286 | 0.02335 | 328 | 5551 | 20.23 | 0.740 |
| STO-QE Reg1 | +0.000282 | +0.00282 | 0.03052 | 302 | 5479 | 67.54 | 0.783 |
| MatPES 195 Si₁₂O₄ | −0.002303 | −0.02303 | 0.36485 | 2728 | 6147 | 247.36 | 1.027 |
| OMat24 81 Cd₄Se₁₂ | +0.0000456 | +0.000456 | 0.03566 | 2596 | 6552 | 61.86 | 1.953 |

**All four failed the 0.02 peak gate.** Both broad probes heated and disordered even without a thermostat. STO-QE reached sub-ångström contacts during heating, with Reg0 dropping below its starting potential energy. These small, single-start trajectories establish neither stable production dynamics nor a melting temperature.
