# Student-kernel techniques for the libloupmd foundation kernels

Written 5 Dec 2026 by the ideas session, from reading `src/` only.
Nothing in this plan has been built or measured.
It is for the implementing session.

## Why most student work does not transfer

The student gains came from two places:

- tiny-width models (C = 8–32) whose kernels are latency/issue-bound;
- the MD loop: 3-tier lists, the CUDA 13 WHILE graph, zero-atomic sweeps.

Foundation models are a different load:

- width C = 128–256, rc about 6 Å, 50–100 edges per atom;
- about 1.6 µs per atom-step (OMAT-0 medium, SrTiO3: 8.1 ms for 5,000 atoms).

At that cost, the neighbour-list, integrator and launch-overhead work is below 1% of a step.
The exception is small cells, a few hundred atoms.

Things that do not transfer:

- layer-0 sender columns (`k0`/`k0b`, dir/quad);
- the B2-V/R/P variants;
- the fused tail;
- tiered skins.

## What the kernels look like today

The conv kernels are generated: `codegen/gen_generic.py` writes `src/generated_conv.cuh`, which is also compiled by NVRTC through `jit.cu`.
Every change below goes into the generator, never into the `.cuh`.

- **Forward** (`gconv_fwd_L0/L1/L1s/L2a/L2b`):
  - one thread per channel, receiver-per-block (R receivers per CTA);
  - 32-edge tiles; SH staged in `s_sh` (ED = 24 floats per edge);
  - per-pair spline slabs (`slab * 10 * C`, packed `uint2`);
  - per-channel register accumulators:

    | kernel | accumulators |
    |---|---|
    | L0 | `acc[16]` |
    | L1 | `acc[40]` (line 583) |
    | L2a | `acc[40]` (line 2271) |
    | L2b | `acc[31]` (line 2973) |

  - FMAs on CUDA cores only. Tensor cores (`mma.`) appear only in `hgemm2.cu`, `ilmlip.cu` and `ilmlip_lrsk_fast.cu`.
- **Backward** (`gconv_bwd_*`): 36 `atomicAdd` in total.
  - Sender-side feature gradients: `dx0_p[snd]`, `dx1_p[snd*3+m]`, `dx2_p[snd*5+m]` (atomics per channel and per edge).
  - Per-edge `edge_dvec[e*3+k]`.
- **Elsewhere:** atomics in `generic.cu` (15) and `layer0_kernels.cuh` (8).

## F1. Edge sums on tensor cores (main item)

**Idea.** The forward accumulation is a sum over edges:

    acc[lm, c] = Σ_e  Y_lm(e) · R_c(r_e) · x_j(e),c

This is the students' G MMA, with K = edges:

- A = Y, lm × E (already in `s_sh`);
- B = R ∘ x_j, E × C;
- result = acc, lm × C.

Building B stays on CUDA cores: a spline evaluation plus a sender gather, about 4–10 FMAs per channel per edge.
The 31–40 accumulation FMAs per channel per edge move to tensor cores.

**Vector and tensor senders (x1, x2).** Use the students' `l1v` commuted-CG trick:

1. Put the sender's m′ components into B's columns: B[e, (c, m′)] = R_c · x1_j,c,m′.
2. Run the edge sum as an MMA: A[lm, (c, m′)] = Σ_e Y_lm(e) · B[e, (c, m′)].
3. Do the CG contraction to the output paths once per atom, not once per edge.

Check the cost: the per-atom CG contraction must be cheaper than the per-edge work it replaces. At 50–100 edges per atom it should be easily.

**Precision.**

- Start with TF32 or BF16×3 split on the A100 and FP16 on the B200, and gate against today's FP32 path.
- Read [[tc-accumulation-bias]] first. Long K chains truncate on mma f32 accumulation.
- Keep K per MMA chain short, for example accumulate per 32-edge tile and then add in FP32 registers.
- Check the mean signed force error, not only RMS.

**Backward.**

- `dY`/`dR` per edge: (dAcc)ᵀ × B and A × dAcc are the same shapes transposed.
- `dx_j`: the sender gradient is an MMA over lm per edge, Yᵀ × dAcc, then the R scale.

Do forward first, then backward.

**Expected gain.** An unmeasured guess: 1.5–2.5× on the L1/L2 forward conv, similar on backward if it gets the same treatment.

**Steps.**

1. **Census first** ([[offline-kernel-census-first]]).
   - Compile `gconv_fwd_L1`, `gconv_fwd_L2a`, `gconv_bwd_L1` and `gconv_bwd_L2` for sm_80 and sm_100.
   - Count instructions in the edge loop and split them into: the `acc` FMA chain, spline/table loads, gathers, and SH.
   - Get the kernels' share of a whole step from an nsys timeline on OMAT-0 medium (SrTiO3 5,000 atoms; plus one water cell).
   - **Go/no-go:** build only if the `acc` chain is above about 50% of the edge loop and the conv kernels are above about 40% of the step.
2. Prototype the L1 forward with C = 128 for one model (OMAT-0 medium). Gate its forces against the FP32 path.
3. Generalise in `gen_generic.py` to L0, L2a and L2b, and to all C.
4. Backward.
5. A/B on the workstations ([[ab-across-builds-fresh-plans]]: fresh `LOUP_CACHE_DIR`, four runs each). Then one bundled A100 job.

**Risks.**

- **Register pressure.** acc[40] plus the MMA fragments, and the receiver-per-block layout may have to change to one warp per receiver group.
- **Ragged edge counts.** Pad tiles to 16/32; zero rows cost tensor work but no correctness.
- **NVRTC.** The JIT path must still compile, so inline PTX `mma` only, no CUTLASS headers.

## F2. Zero-atomic backward (determinism)

**Idea.** Replace the sender-side scatter with receiver-owned gathers over a transposed (reverse) edge list, as the students' `LOUPT_WS` engine does.

- **Sender gradients.** Each sender atom pulls its incoming-edge contributions from a per-edge buffer, or recomputes them.
- **`edge_dvec` atomics.** These are cross-channel reductions per edge. Use a warp or CTA reduction that owns the edge instead.

**Expected gain.**

- Speed: small. The students saw 2.6–3.1%.
- The real value is bitwise-reproducible forces. Foundation A/B runs and gate yardsticks would then stop moving per process ([[gate-yardstick-and-polar-cpu-refs]]).

**Cost.** One extra per-edge buffer, E × C × (1 + 3 + 5) floats at worst, or a recompute pass.
Measure the memory cost at 5M atoms before adopting it.

**Steps.** Do `gconv_bwd_L1` first. Show bitwise-equal forces across 10 runs, then A/B the speed.

## F3. Species-sorted atom blocks

**Idea.**

- Sort atoms by species at each neighbour-list rebuild. Check first whether the rebuild already reorders atoms (not verified); if it does, add species as a secondary key.
- Then a CTA's receivers share species, so per-receiver tables can be loaded once per CTA: product/symmetric-contraction weights, readout and gate parameters.
- In conv, `table_pair(species[snd], sa)` still varies per edge, so the gain there is small. The main targets are the product and readout kernels in `generic.cu`.

**Steps.**

1. Census the product kernels. Find what share of their time goes to loads of per-species weights.
2. Build only if that share is noticeable.

## F4. Model-side option: low-rank radial (needs retraining)

**Idea.** Students use a Chebyshev × envelope basis φ_k with a small W, instead of per-pair spline slabs of 10·C coefficients, about 2.5 KB per edge at C = 128.
With R_c(r) = Σ_k W[k,c] φ_k(r), the edge MMA becomes (Y ⊗ φ)ᵀ × h_j, followed by a per-atom contraction with W.

**Constraints.**

- This pays off only for k ≤ 16. MACE's radial MLP has a linear last layer with k = 64, which is too wide to be exact here.
- So it needs distillation or retraining of the foundation model. It is not a kernel port.
- Park it until F1 is measured.

## F5. Small cells only

The CUDA 13 conditional WHILE graph and launch trimming could help foundation MD on cells of a few hundred atoms, where launches show up.
Measure first: compare the per-step time at 648 atoms with the time at 5,000 atoms per atom.
This is low priority.

## Order

F1 census → F1 prototype → F2 (in parallel, separate files: bwd only) → F3 census → F4/F5 later.

## Ground rules

- Use the venue rules from memory: workstations first; timing on a GPU that nobody else is using; the A100 via Colab or Modal within budget.
- No local timing on the 5060 Ti.
