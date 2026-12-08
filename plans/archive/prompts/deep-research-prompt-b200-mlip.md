# Deep research prompt: a new tiny-MLIP architecture built for the B200

Written 3 Dec 2026 for a deep research agent. Self-contained: everything the agent needs about our models,
kernels and measurements is below.

---

## Your task

Design, from first principles, the fastest possible machine-learned interatomic potential (MLIP) *inference engine
plus model architecture* for NVIDIA B200 (sm_100, Blackwell datacentre), for **very small distilled student models**
(5k-40k parameters) used in molecular dynamics. Everything is open for redesign: neighbour-list construction and
reuse, atom ordering, what an "edge" is (or whether there are edges at all), the descriptor, the message passing (or
its absence), the precision scheme, the force/virial computation, and the kernel decomposition. The model may be
retrained from scratch: we distil from a large teacher, so any architecture that reaches the accuracy bar is
acceptable.

Do two things:

1. **Research.** Survey what is known that matters at *this* scale (not foundation-model scale): fast linear and
   polynomial potentials (ACE / PACE, MTP, SNAP and its Kokkos GPU kernels, UF3 / spline potentials, POLY4-style
   polynomial descriptors), tabulated / compressed models (DeePMD model compression, tabulated embeddings), equivariant
   but cheap designs (Allegro, MACE small, FACTO, Cartesian / STF tensor formulations, SO(2)-reduced convolutions),
   GPU MD kernel engineering (cell lists, Verlet skins, atom sorting / space-filling curves, warp-per-atom vs
   thread-per-pair, receiver-owned accumulation, recompute vs store), and the B200's features (tcgen05 MMA with
   tensor memory (TMEM), 2-CTA MMA, TMA, thread-block clusters and distributed shared memory, FP8 / FP6 / FP4 and
   block-scaled microscaling formats, the large shared memory, async pipelines). Cite sources; separate measured
   numbers from claims.
2. **Design.** Propose one or more complete architectures, each with: the model maths; the data layout; the kernel
   plan (what each kernel does, which unit runs it: tensor cores / FP32 SIMT / SFU / memory); a roofline estimate in
   instructions and bytes per atom-step on the B200; the precision scheme with an error estimate; and how forces and
   the virial come out exactly as the negative gradient of one energy. Rank them by expected ns per atom-step at our
   accuracy bar, and say what single experiment would falsify each one fastest.

Be quantitative. A design that does not come with a per-atom instruction / FLOP / byte budget is not useful to us.

## Targets and hard constraints

- **Speed target:** ~5 ns per atom-step on an A100 for every system (each system gets its own model); on the B200 the
  current best is ~2.4 ns per atom-step (see below); a feasibility demo below 1 ns per atom-step on the B200 is a goal.
- **Accuracy bar:** force RMSE against the teacher in the range we reach today (see table); 1-3 meV/A worse is
  acceptable only if speed improves a lot. Energy and stress must also be trained and stable.
- **Physics:** conservative forces (F = -dE/dx of one scalar energy), smooth to the cut-off (no force jumps),
  periodic boundary conditions, full virial / stress for NPT, 1-4 species per system, stable MD from 300 K up to
  melting and beyond (5,000 K for SrTiO3).
- **System sizes:** from ~300 atoms (where launch and latency dominate) to millions of atoms on one GPU (we have run
  5M atoms on an H200).
- **Training:** our trainers are native CUDA C++ (not PyTorch), with force-loss gradients by reverse-over-forward
  differentiation, finite-difference-checked in float64. Any architecture must be trainable that way; say what the
  trainer needs.
- Multiple time stepping has never worked for us; treat it as a last resort only.

## Systems and the accuracy we reach today

Teacher: large foundation MLIPs (MACE-family, MH-1). Systems: SrTiO3 perovskite (main test case), liquid water, a
molten fluoride salt, the NbMoTaW high-entropy alloy. SrTiO3 shells at a = 3.9 A: Ti-O 1.95 / 4.36 A; Sr-O 2.76 /
4.78 A; O-O 2.76 / 3.9 / 4.78 A; Sr-Ti 3.38 A; cation-cation 3.9 then 5.5 A. Density 0.085 atoms per A^3.

| SrTiO3 student | cut-off | edges/atom | params | force RMSE (meV/A) |
|---|---|---|---|---|
| one layer, lmax 2, C 16 | 4.7 A | 36.3 | 5.1k | 14.2 |
| one layer, lmax 2, C 16 | 5.0 A | 48.0 | 5.1k | 12.0 |
| one layer, lmax 3 | 4.6 A | ~34 | - | 13.0-13.5 |
| two layers (second layer 3.2 A, Cm 16 Cv 4 H2 32) | 4.3 A | 24.2 | 8.4k | 7.8 |
| one layer at 4.7 A trained with melt frames to 5,000 K | 4.7 A | 36.3 | 5.1k | 18.9 (but no MD blow-ups to 5,000 K) |

Edges per atom against cut-off (SrTiO3): 3.6 A 15.3; 3.8 A 16.4; 4.2 A 22.1; 4.6 A 32.5; 4.7 A 36.3; 5.0 A 48.0.

Findings so far:
- Water needs radial resolution (its shells crowd inside 3 A); SrTiO3 needs angular resolution (lmax 3 helps by
  ~10%, octahedral tilts).
- Range in a second layer beats long-range terms for dense melts.
- Per-species-pair cut-offs gave nothing over a plain larger cut-off at the same edge count.
- Without high-temperature (melt) data every model blows up between 2,700 and 3,600 K. With it, none do, but
  room-temperature error rises at fixed size.
- A screen is running now: wider channels (C 32 / 64), more learned sender features, shorter cut-offs (3.6-4.2 A),
  two layers with wide messages.

## The current engine (what you are trying to beat)

Model, one layer. Per edge, a radial basis (nb 4) times a smooth envelope, times real spherical harmonics up to lmax 2
or 3, times sender features h_j (species one-hot plus a few learned layer-0 columns, C = 16 columns). These are
summed over the neighbours into an atom density
G_i[lm, n, c] = sum_j Y_lm(r_ij) phi_n(r_ij) h_j[c].
Then come rotation-invariant contractions (power spectrum / bispectrum-like products, K2 = 8 and K3 = 8 paths) and a
small MLP (H 32) that gives the atomic energy. An optional second layer (V) passes scalar and vector messages over a
shorter cut-off.

Kernels per force step (V16 engine, receiver-tiled):
- **k0 / k0b:** layer-0 sender features.
- **k1:** builds G from the edges with mma.sync (FP16 operands, split high+low with cross terms, so effectively ~FP32
  accuracy), then runs the dense per-atom forward on one warp.
- **k2:** small.
- **k3:** the dense reverse, then the per-edge backward, one lane per edge, in FP32 SIMT. It sums receiver forces
  with warp-segmented shuffles and adds sender forces with FP32 atomics.

Edges are chunked per receiver tile, stored as compact index lists (4 B per edge, periodic shifts rebuilt), about
2.4 KB of state per atom.

B200 measurements (lmax 2, rc 4.7, ns per atom-step; whole step about 2.44, of which k1 0.97 and k3 1.04; lmax 3
2.69; a minimal lmax 1 demo 0.76):
- Issue-slot use is 56-60%, occupancy only 24-28% (k3 uses 128 registers), so the kernels are latency-bound at low
  occupancy. They are not limited by FLOPs or DRAM bandwidth.
- Tensor-core (HMMA) instructions are 2-4% of the instruction mix; integer instructions are 31-40%.
- Replacing mma.sync with tcgen05 changed nothing (ratio 1.00-1.03), because the MMA part is so small.
- Removing all atomics saves only about 3%.
- Executed SASS per edge (ncu, marginal per extra edge):
  - k1: 12.1 warp instructions per edge (FMUL 2.5, FADD 0.8, FFMA 0.6, LOP3 0.8, F2FP packing 0.7, ISETP 0.7,
    MOV 1.0, HMMA 0.5, the rest index / control / shared-memory traffic).
  - k3: 15.4 warp instructions per edge (FFMA 5.3, FMUL 2.6, FADD 1.3, SHFL 0.8, MOV 1.1, ISETP 0.6, LDS 0.6, the
    rest integer / control).
  - About 13 of the 27.5 warp instructions per edge are elementwise FP32 geometry: distance, envelope, radial basis,
    harmonics and their derivatives.
  - Per-atom fixed work is about 180 (k1) and 165 (k3) warp instructions.
- Rejected tweaks, measured on the B200: extra unrolling (slower), split arrive/sync barriers (no gain), higher or
  lower minimum blocks per SM (small effects).
- Precision: plain single-FP16 operands raise the engine-vs-FP32 force error from 1.3e-3 to about 4e-3 relative,
  about 3-4 meV/A against the 8-14 meV/A student-teacher error. BF16x3 keeps fewer bits than our split-FP16 scheme
  at the same MMA count.

Ideas we have already rejected (do not re-propose without new arguments):
- **Dense masked cell tiles (no neighbour list, attention-style blocks).** Real neighbours are only 3-13% of
  candidate pairs in any shared-sender tile, and the per-pair geometry is elementwise SIMT work, so the waste is
  8-25x on the dominant part.
- **Polynomial expansion of the pair geometry into GEMMs** (monomials of x_i and x_j about a cell centre, with the
  cut-off mask as a 0/1 matrix). About 165 monomials x C columns, ~2.4 MFLOP per atom with the backward, and FP16
  cancellation of terms of size (5 A)^8.
- **No-cut-off transformers.** The cost is O(N^2), and their accuracy comes from model sizes far above ours.

Our current hypothesis, which you should test, not assume: the tensor cores can only pay if capacity moves from
edges into channels. That means a short cut-off (few edges, little per-edge geometry), wide learned sender features
shared by all of a receiver's edges, and more dense per-atom work, possibly over two layers. Challenge this if the
literature or your analysis points elsewhere, for example:
- cheaper per-edge geometry (tabulated / spline radial-angular functions in shared memory or texture, recurrences,
  lower-precision geometry);
- reusing the pair geometry between forward and backward;
- Verlet-skin reuse of the per-edge basis across steps;
- an analytic backward that avoids storing or recomputing;
- edge-free descriptors;
- designs where FP8 / FP4 tensor-core work replaces FP32 SIMT work.

## What to deliver

1. A literature summary focused on the speed-accuracy frontier of small potentials, with the per-atom cost of each
   approach (instructions / FLOPs / bytes) wherever it can be derived.
2. Two to four complete architecture proposals as described above, each with a B200 roofline. Use, roughly:
   - 148 SMs, about 1.9 GHz;
   - dense FP16 tensor-core throughput about 2.2 PFLOP/s, FP8 twice that;
   - FP32 SIMT about 80 TFLOP/s;
   - HBM about 8 TB/s;
   - about 228 KB of shared memory and 256 KB of TMEM per SM.

   Verify these figures and state the ones you use.
3. For each proposal, the accuracy risk relative to the table above, and the cheapest training screen that would
   measure it, defined as a change in cut-off, channels, layers or descriptor that our trainer could run in about
   10 minutes per job.
4. A recommended order of experiments.
