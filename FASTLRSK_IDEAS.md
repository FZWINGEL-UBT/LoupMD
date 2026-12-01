# Experiments for faster FastLR-SK students

Reviewed `release/v1` at `216368e` (2026-11-30): `loupgym/distill/fast_lrsk.py`, `loupmd/export/ilmlip.py`,
`src/ilmlip.cu`, `src/ilmlip_lrsk_fast.cu`, `plans/ilmlip-a100-h100-kernels.md`, `STATUS_AND_PROFILE.md` and
`docs/loupgym/distill.md`. The proposals come from our work on a hand-written CUDA engine for an exactly equivariant
two-hop potential, which ran into several of the same questions. All effects below are estimates from the profiles
documented in this repository. None has been run on a FastLR-SK student yet.

> **LoupMD still needs a cell that is periodic in all three directions.**
> - Molecules, clusters and slabs go into a box with at least one cutoff of vacuum on each open side
>   (`docs/guide/ase.md:33`, `docs/faq.md:94`).
> - The captured-graph evaluation is refused for open domains (`include/loupmd.h:563`).
> - [Section 1](#1-exact-open-boundaries) proposes exact open boundaries.

## Where a force pass spends its time

This is the water student at 5,184 atoms, one force pass of about 190 µs on an A100
(`plans/ilmlip-a100-h100-kernels.md:549-566`):

| Kernel | µs | FMA pipe | Section |
|---|---:|---:|---|
| `pol_bwd_q16_c2` (pair stage, backward) | 39.1 | 73 % | [2](#2-pair-stage-evaluate-each-pairs-position-derivative-once) |
| precontract (first hop, backward) | 31.7 | 41 % | 4b, 5a |
| `pol_fwd_q16_c2` (pair stage, forward) | 20.1 | 60 % | 3 |
| `compact_active_ilmlip_f32_dual` | 16.8 | – | [3](#3-fold-the-per-step-compaction-into-the-edge-kernels) |
| sum-swap16 (first hop, forward) | 15.6 | 57 % | 4a, 4b, 5a |
| `pol_mlp_tc4` | 12.5 | – | |
| `node_bwd_lf2`, `node_fwd_lf2` | 11.5, 8.5 | – | 4b |
| `heads_bwd`, `heads_fwd`, `hgemm2f_row` ×2 | 9.4, 7.8, 8.8 | – | |

For reference, the `n3tbu_v1` student runs at 41.5 ns per atom-step, sustained, at 4,320 atoms on an
A100-SXM4-40GB (`docs/loupgym/distill.md:148`).

## Already in place

Several ideas from our engine are already implemented here, so they are not proposed again:
- **The element table is folded at export.** The per-pair FiLM coupling of `fast_lrsk.py:214-222` becomes one
  `[S², 44, 8]` table. Sum-swap accumulates a density per sender species and contracts it once per atom with the
  receiver's slice of the table.
- **Sender-species runs** in the sum-swap accumulation (p19, `src/ilmlip.cu:919-925`).
- **Sparse Clebsch–Gordan products** from the selection rules, as generated straight-line code.
- **Other items:** four radial functions in the pair stage, per-kernel register caps, the fused polarisation MLP,
  compensated FP16 tensor-core GEMMs and burst graphs.

## 1. Exact open boundaries

This section is about correctness first, then speed.

Today an isolated system is simulated as a periodic one surrounded by vacuum. That is exact only while the vacuum
stays wider than the cutoff:
- A molecule that dissociates, evaporates or expands during MD can come within the cutoff of its own periodic image.
  Nothing reports when that happens.
- Slabs cannot be periodic in two directions only.
- The cell bins, and the benchmark boxes of `loupgym/distill/analyze.py:330-355`, also cover the vacuum.

**Proposal:** periodicity flags per direction, and an open-boundary mode for the cell list.
- In a non-periodic direction, bin over a box that encloses the atoms plus a margin. Never list a pair with a non-zero
  image in that direction.
- The box then affects only speed. The list stays the exact open-boundary list even if atoms leave the box, and a
  rebuild that finds an atom outside grows the box.
- Our engine's cell list works this way: it has a non-periodic mode next to the periodic one. The force kernels do not
  change, because only the pair list differs.

**Tests:**
- A molecule in a box smaller than its extent plus the cutoff gives the same energies and forces as in a very large
  box.
- A slab periodic in x and y only matches a vacuum-padded reference, as long as the padding is wide enough.
- Energy stays conserved in an open-boundary MD run in which a fragment leaves the box.

## 2. Pair stage: evaluate each pair's position derivative once

This change is exact.

`pol_bwd_q16_c2` gives every directed edge both directions of its pair:
- It weights the edge by `c_i + c_j` (`src/ilmlip_lrsk_fast.cu:4049-4050`) and forms the partner's adjoints
  (`:4100-4103`).
- It then writes only atom i's force. That avoids atomics and reverse slots, but the position derivative of every
  unordered pair is evaluated twice, once from each end.
- The kernel runs at 73 % FMA use and is the largest in the force pass, so arithmetic removed here should show up in
  the time.

**Proposal:** give each directed edge only its receiver-side terms, and exchange the rest through the reverse slot.
- For a directed edge e = (i ← j) with edge vector r_e = x_j − x_i + S·h, compute and store three floats:

      g_e = ∂/∂r_e [ c_i e_ij + λ_i · (terms of e in Φ_i and E_i) ]

  where λ_i are the adjoints of atom i's fields.
- The force on atom i is then

      F_i = Σ_{e ∈ row(i)} ( g_e − g_rev(e) )

- The partner's multipole and field adjoints stay as they are now. Only the position derivative is shared.

**What it needs:**
- **A reverse slot `rev(e)` on the list the pair stage reads.**
  - Build it once per neighbour-list rebuild, by matching (i, j, S) with (j, i, −S).
  - Carry it through the per-step compaction: the compacted index of `rev(e)` is a prefix-sum position, so this costs
    one gather per edge in `compact_active_ilmlip_f32_dual`.
- **Both directions of a pair active together.**
  - Compute the edge vector with the same operation order in both directions, `(x_j − x_i) + S·h`. Then |r| agrees
    bitwise and the cutoff test cannot split a pair.
  - Where that cannot be guaranteed, keep a guarded variant that multiplies the gathered term by the partner's
    activity flag. Both partners' quantities must then stay finite.
  - In our engine, an exact antisymmetry check sets a per-list flag that selects the cheaper unguarded path.
- **One store and one gather per edge:** 12 bytes plus a 4-byte index. As a side effect, the force sum becomes
  deterministic.

**Estimate:**
- If the duplicated position-derivative work is about half of the kernel's FMAs, the change removes about 15 µs of
  arithmetic.
- The extra store and gather cost 2–4 µs.
- Net, that is about 5–8 % of a force pass.
- Before implementing, take a SASS FMA census of `pol_bwd_q16_c2` and split it into the position part and the
  multipole/field part.

## 3. Fold the per-step compaction into the edge kernels

This change is exact, but measure before implementing it.

`compact_active_ilmlip_f32_dual` writes 16-byte edge records for both cutoffs every step. It takes 16.8 µs at 22 % SM
use, so it is a memory pass.

**How our engine avoids it:** it never compacts globally per step. It keeps the list from the last rebuild, and the
first edge kernel compacts the active slots of each 32-slot chunk with one warp ballot. Later kernels read only what
the first one stored.

**Proposal for FastLR-SK:**
- Sum-swap (4.2 Å) and `pol_fwd_q16_c2` (4.8 Å) each run the ballot over their own active slots on the rebuild-time
  rows. That removes the global pass.
- The cost is reading rows inflated by the skin twice. The change pays off only if the skin fraction is modest.
- Measure the skin fraction on water and `n3tbu_v1` first. The net effect can go either way: roughly −10 to +5 µs.

## 4. Smaller exact items

**a. Species buckets within each 32-edge batch.**
- p19 takes the runs in list order, so mixed H/C/N/O rows give short runs.
- One ballot per species compacts the lanes into at most S runs per batch.
- Expected gain is below 1 % of a step, because p19 already brought the n3 sum-swap to 0.958 of its time
  (`OPTIMISATION_LEDGER.md`, `ilm-ss-runs`).

**b. Kernel fusion.**
- Fuse `node_fwd_lf2` into the sum-swap epilogue, and `node_bwd_lf2` into the precontract prologue.
- This removes two launches and a global round trip of the 132-component density per atom.
- Expected gain 1–3 %. Watch the registers: the water build uses 63 in sum-swap16 and 80 in precontract.

## 5. Changes that need retraining

**a. A shared learned radial subspace in the first hop.**
- Project the 8 Chebyshev functions onto 4 learned profiles, shared by all pairs and channels.
- This halves the radial dimension of the density and of both table contractions, in sum-swap and in precontract.
- Estimate 3–10 % of a step.
- When we projected our own second hop onto 4 learned profiles, test force RMSE rose by about 3 %.

**b. Channel mixing inside the products.** This targets speed at equal accuracy.
- The order-2 and order-3 products are channel-diagonal today.
- A single linear channel mix before the product would add nothing, because the element table absorbs it.
- What helped in our tests on the `n3tbu_v1` split was to build each factor of a product from a different learned
  projection of the channels: a low-rank (CP) form, B³ = Σ_r (u_r·A)(v_r·A)(w_r·A). At the same width it was clearly
  more accurate than channel-diagonal products.
- It costs roughly 10–20 % per step. It pays off only if the width can then drop, for example from `t=[16,16,8,4]` to
  `[8,8,4,2]`.
- To decide, run a paired study: same data and three seeds, comparing test force RMSE against ns per atom-step.

## 6. The `n3tbu_v1` baseline

The student's test force RMSE of 20.81 meV/Å (`STATUS_AND_PROFILE.md:4034`) is measured on the DFT test set. The
recipe that produced it is not recorded: epochs, augmentation frames (`--aug-xyz`) and seed. The matched 120-epoch
retrain in `docs/loupgym/distill.md:201` gives 62.17 meV/Å. Recording the recipe would make the number reproducible,
and it would give every retraining proposal above a fixed baseline.

## Measurement protocol

For each change:
- A/B/B/A timings on the same GPU, at 4,320 atoms (`n3tbu_v1`), 5,184 atoms (water) and about 320,000 atoms.
- Sustained NVE ns per atom-step, plus per-kernel µs.
- The 3× E/F/S gate and MD parity.
- Keep an exact change only if it saves at least 2 % of the step.
