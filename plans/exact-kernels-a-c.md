# Review and plan: exact-kernel items A (POLAR-1) and C (open ledger items)

- **Date:** 11 December 2026
- **Base:** `docs-0.0.9` at `f7eb1a1` (worktree `D:/Margraf/LoupMD-tiled`)
- **Status:** review and plan only; nothing built or measured. Group B (Hopper / Blackwell) is out of scope here.
- **Rules that apply** (AGENTS.md and the owner's standing rules): every new path behind a `LOUP_*` switch; 3x gate
  (`tools/dev/test_gate.py`) on every force-path change; timing ABBA in separate processes with fresh
  `LOUP_CACHE_DIR`, on workstations / Colab A100 / Modal. The local 5060 Ti is for tests and gates only, reserved via
  `FastMACE/tools/ci/local_gpu.py run`. `tests/cpu` runs on a workstation with a free GPU.

---

## 1. Review

### A1. `LOUP_POLAR_H2`: the review is right that something is wrong, but not about what

**What the code does.** The one switch drives two independent things:

| Part | Where | Default today |
| --- | --- | --- |
| Long-range head row GEMMs (`P.h2_row`) | `src/polar.cu:1476-1486` | on for 12.0, 8.0, 8.6, 8.9; off for 9.0, 10.0 |
| Backbone row GEMMs and gates, plus the W2T / W2F halves that depend on them (`polar_h2_`) | `src/generic.cu:893-903`, `:1562`, `:1880` | off on every GPU (opt-in) |

The split is deliberate and documented (`docs/reference/environment.md:145`), so this is not a plain
mismatch. These are the real problems:

**What the release screens already timed** (checked 11 Dec). The 0.0.7 / 0.0.8 records ran two rounds of
`gpu_screen.py`, POLAR-1-M NaCl216 only:

- **Round 1** (12.0, 8.9, 8.6; script at `ccba221`): base both parts on; `LOUP_POLAR_H2=0` (both off) was
  0.82-0.89 of the step.
- **Round 2** (A100-80GB, H100, B200 on Modal, wheel of `65d7bfc`; raw table `D:/Margraf/LoupMD-pr5/.tmp_o/screen65.txt`):
  base both parts off; `LOUP_POLAR_H2=1` (both on) was:

| GPU | both on / both off |
| --- | --- |
| A100 | 1.010 / 1.036 |
| H100 | 1.158 |
| B200 | 1.187 |

  POLAR-1-M base times were 5.06 (A100), 3.44 (H100) and 3.43 ms (B200).
- **0.0.8** (10 Dec) ran POLAR gates only, no POLAR timing. The mesh was last timed in 0.0.7
  (`docs/validation/polar1-records.md`, same numbers as November). FP32 has never been tried.

1. **The A100's backbone default is measured, but only at NaCl216.** Commit `65d7bfc`'s message ("the A100 keeps
   its defaults") is stale: round 2 timed it and both-on lost 1-4%. Restoring 8.0 is **not** justified by this
   alone. The 1.76x (NbCl5, 14.40 -> 8.18 ms, `STATUS_AND_PROFILE.md:3533`) was on a different system and an
   older build.
2. **The shipped default was never a screen arm.** Both rounds compared both-off against both-on. The shipped
   default is head on with backbone off on 12.0 / 8.0 / 8.6 / 8.9, a third combination nobody timed on any GPU.
   The script now pins `LOUP_POLAR_H2=0` as the "default" for long-range models (`gpu_screen.py:63`), so its base
   arm runs with the head path off, which is not what users get.
3. **The 9 December screen contradicts the 23 November screens.** On the Ada (leeloo, ledger lines 3060 and
   3196-3198), turning `LOUP_POLAR_H2=0` was 1.18-1.27x *slower* on POLAR-1-M NaCl216 and NbCl5. On 9 December,
   on the same GPU class and the same NaCl216 case, it was 0.82-0.89 of the step, i.e. *faster*. Something changed
   in between: candidates are the nvcc 13.3.0 pin, the 0.0.8 "two-half GEMMs without the inner column test"
   change, or the gate-fusion defaults. Until this is explained, no default should flip either way.
4. **The review's proposed fix is contradicted by data.** Raising `polar_h2_min_m_` was screened on 23 November:
   `LOUP_POLAR_H2_MINM=256-2048` was 2-11% *slower* on NaCl216 and NbCl5. 64-1024 was within noise. M here is
   `N * dimL(l)`, which is 3,456 rows at l = 3 even for 216 atoms, so "fired at tiny M" does not hold. A per-GPU
   M threshold should come out of the re-measurement, not be set to 1024 in advance.
5. **The screen covered only NaCl216** (`gpu_screen.py:38`). That is the smallest POLAR case, and it decided
   the default for all sizes. The review is right on this point.

### A2. PolarMesh FFTs: one strong item, two weak ones

The source is `STATUS_AND_PROFILE.md` section 11.1 (5060 Ti, POLAR-1-M NaCl 4,096, 72^3 mesh). There the mesh
takes 7.3 ms and the direct sum 3.1 ms. Of the 7.3 ms, 4.5 ms are 38 FP64 FFTs (17 D2Z, 21 Z2D, 118 us each);
spreads and gathers take 1.2 ms each.

- **FP32 cuFFT (strong).** On 5060 Ti and Ada, FP64 runs at 1/64 rate. On the A100 the crossover did not move
  despite full FP64 (4,096-13,824 atoms), so there the FFT is bandwidth-bound and FP32 halves the bytes. Caveats:
  - **Owner decision.** FP64 mesh FFTs were the owner's choice ("3a", `polar_mesh.cu:10`), so FP32 needs their yes.
  - **Smaller ceiling than claimed.** Even with free FFTs the mesh is 2.8 ms against the direct sum's 3.1 ms at
    4,096 atoms. That is about 2.2x on the mesh, not 4-8x, and the crossover moves to about 4,096 atoms, not
    "well below".
  - **Missing entry points.** `pme::cufft_api` loads only plan3d / D2Z / Z2D, so R2C / C2R (and PlanMany) must
    be added to `src/pme_common.cuh`.
  - **The grids are FP64 too** (`grid_` as `double`, double atomics in the spreads). An FP32 path should spread
    into a float grid; the energy and virial k-sums stay FP64.
  - **The gate should pass.** MACE's own float32 reference runs its k-space in float32, and the mesh already
    sits 4e-7 to 2e-4 eV/A from the direct sum.
- **Spin packing into Z2Z (weak).** A complex transform of `f_up + i f_dn` costs about two D2Z. It halves the
  call count, not the FLOPs or bytes, and at 72^3 (118 us per FFT) the FFTs are throughput-bound, not
  launch-bound. Expect about 0. Only worth a quick check on small grids.
- **Batched `cufftPlanMany` (weak).** For the same reason, batching the 4 transforms saves launches, not work. In
  `features()` the second sigma output already reuses the first forward transform `F`.
- **Missed by the review: drop forward transforms in `features_bwd`.** `features_bwd` repeats the forward D2Z of
  the same spread charges that `features()` already transformed (2 of the 17 D2Z). The saving only holds if `q`
  is the same at both call sites (`polar.cu:2249` vs `:2657`; check), and it costs one stored half-spectrum per
  channel and SCF step. Small: about 5% of the mesh.

### C7. `gconv_bwd_L1` B1 (8 lanes per edge): low ceiling, one cheap falsifier at most

- The share is right: `gconv_bwd_L1` is about 2.9 of 7.4 ms on OMAT-0 medium SrTiO3 (5060 Ti).
- **B2 already shipped.** The shared `k` scalar for paths 1/4/7 that the round-5 report paired with B1 went in
  as `gen-conv-bwd-lp-algebra` and `gen-conv-bwd-ordered-lazy-q` (8 Dec, inner loop 455 -> 413).
- **The two-pass x0 / x1 form already lost.** In `gen-conv-sliced` (ledger :4649) it ran at 126 registers and
  3.71-3.89 ms against 2.94 ms. So list 11/12's "two-pass" idea is closed, not open.
- **B1's own report gives a far smaller estimate.** `omat0-round5-20261119/BackwardConvDiet/REPORT.md` puts thermal
  MD at 0-63 us (0-0.81%) and says fresh-sort locality "badly overstates" the 13-185 us. Since then, 512-thread
  blocks (`gen-conv-bwd-blk512`) lost 0.5-1.7% to per-warp edge tail imbalance, and B1 has the same risk (4
  independent edges per warp). The kernel's L1 hit rate is 9-11% and the arithmetic-stub lab took only 16.5% off
  it: it is table and L2 bound, and B1's 22.9 sectors per edge are from an address model, not a measurement.

### C8. Split-plane BFP24 `msgf`: correct as stated, but at most 1.2-1.6%

The CPU screen passes (ledger list 10 item 4). The ledger's own bound is 1.2-1.6% of an MH-1 SrTiO3 call
(estimate) for "a large build": `msgf` is written by the cross-term two-half W_2 product (`generic.cu:1873`), so
both that producer epilogue and every `gprod_*` consumer change, per generator family. This is the worst
gain-per-day ratio of the five.

### C9. Tiled rebuild diet: the numbers are mixed up, and the owner already ruled on it

- The "+75 s at 20.5M" in the review is not a rebuild. It is the plan (50.8 s) plus the first call, both once
  per run.
- A rebuild costs +7.3 s at 8.0M, and that was measured *before* item 7, at 2,016 tiles. The default plans now
  use 648 tiles of 16,384, so the per-tile double build should cost less than measured.
- The section 12.11 estimate: about half removable, 1.2-2.5% per MD step. Under the owner's rule of 9 December
  (only items of 3% or more), this was decided "not done".
- What is cheap inside it: MH-1 80,000 spends 40% of its rebuild re-allocating active slots (6 GB, 112 ms). Keeping
  those allocations is a small, low-risk change and the biggest single piece.

---

## 2. Plan

Order: **A1 -> A2 -> C9 (re-measure only) -> C7 (falsifier) -> C8 (only if the owner wants it)**.

### Step 1: A1, fix and re-measure `LOUP_POLAR_H2` (about 1-1.5 days, mostly waiting on GPUs)

**Build**

1. Split the switch so each part can be timed separately, keeping `LOUP_POLAR_H2=0|1` as "both" for backward
   compatibility:
   - `LOUP_POLAR_H2_LR=0|1` for the head (`polar.cu`).
   - `LOUP_POLAR_H2_BB=0|1` for the backbone and its W2T / W2F halves (`generic.cu`).
   - Separate MINM overrides for each, falling back to `LOUP_POLAR_H2_MINM`.
2. Leave the 8.0 backbone off (round 2 measured it at NaCl216). Change it only if the larger systems below
   disagree.
3. Fix `tools/dev/gpu_screen.py`:
   - The default arm must leave the POLAR switches unset, not pin `LOUP_POLAR_H2=0`.
   - Add arms for `h2_lr` and `h2_bb` separately and for MINM {128, 512, 2048}.
   - Add POLAR cases at four sizes: NaCl216, NbCl5 (3x3x3), NaCl 4,096, NaCl 13,824, plus POLAR-1-S and -L at
     NaCl216 and 4,096.

**Test**

- *Explain the 23 Nov / 9 Dec contradiction first.* On one Ada (leto or leeloo), ABBA POLAR-1-M NaCl216 and NbCl5
  with `LOUP_POLAR_H2=0` vs `1` on two builds: `f7eb1a1` and the 23 November commit of the leeloo screen. If they
  disagree, bisect the commits in between (about 6-8 builds) and record the cause in the ledger.
- *Gates.* Local 5060 Ti via `local_gpu.py`: `test_gate.py` POLAR-1-S (oxide), POLAR-1-M (oxide, 18 / 18) and
  POLAR-1-L (oxide, `--ref-device cpu`), for each of the 4 combinations of `H2_LR` x `H2_BB`. Then
  `pytest tests/gpu/test_polar_*.py`.
- *Do not repeat what the release screens already timed.* Both-on vs both-off at NaCl216 is known on all six GPUs
  (see above). New arms only: head-only (the shipped default), backbone-only, and MINM, plus every arm at NbCl5,
  NaCl 4,096 and 13,824.
- *Screen.* The fixed `gpu_screen.py` POLAR subset:
  - workstations: 8.9 leto / leeloo, 8.6 coraline;
  - Colab A100 (8.0);
  - one bundled Modal job for H100 (9.0) and B200 (10.0), within the budget guard;
  - the 5060 Ti (12.0) only with the owner's go for local timing.
- *Decide per GPU.* Pick the fastest of the 4 combinations, with a MINM threshold only if the sizes disagree.
  Write the defaults into `generic.cu` / `polar.cu` / `gpu_screen.py` / `docs/reference/environment.md`, and
  record the result in the ledger `polar-two-half` row and the CHANGELOG.

### Step 2: A2, FP32 PolarMesh (about 2-3 days; owner's yes 11 Dec 2026: FP32 if it passes the 3x gate, replacing "3a")

**Build**

1. In `src/pme_common.cuh`, load `cufftExecR2C`, `cufftExecC2R` and `cufftPlanMany` through the same `dlsym`
   table (optional symbols, so an old cuFFT simply leaves the FP32 path unavailable).
2. Add `LOUP_POLAR_MESH_FP32=0|1` (default 0 until measured):
   - a float grid, float spreads (`atomicAdd` float) and R2C / C2R plans;
   - the k-space kernels read `cufftComplex`, but the energy and virial sums stay `double`;
   - gathers read the float grid.
   - The existing `auto` picker then times FP32 mesh against direct with no other change.
3. Optional and separate: cache `F` from `features()` for `features_bwd` (`LOUP_POLAR_MESH_FCACHE`), only if the
   `q` check holds. Skip Z2Z spin packing and PlanMany unless a quick nsys check at a small grid (NaCl216's
   mesh) shows launch gaps.

**Test**

- *Correctness on the local 5060 Ti.*
  - `tests/gpu/test_polar_mesh.py` extended: FP32 vs FP64 mesh energy, forces and stress, tolerance set from the
    mesh-vs-direct spread; an orthorhombic and a triclinic cell.
  - FD force check on a 64-atom cell.
  - `test_gate.py` POLAR-1-S / M / L with `LOUP_POLAR_KSPACE=mesh LOUP_POLAR_MESH_FP32=1`, `LOUP_POLAR_FOLD`
    both ways.
  - A 2,000-step NVE drift on NaCl 4,096 against the FP64 mesh (same seed).
- *Timing.*
  - nsys kernel sums at NaCl 4,096 on a workstation Ada, same breakdown as section 11.1.
  - ABBA mesh-FP32 / direct and auto / direct at NaCl216, 4,096, 13,824 and 32,768 on Ada and A4000, plus the
    A100 on Colab, to give the new crossover per GPU.
- *Decide.* Default on per GPU where it gates and wins. `auto` keeps choosing per system.

### Step 3: C9, re-measure the rebuild, then build the cheap part only (about 0.5 day, plus about 1 day if kept)

1. Re-run `.tmp_o/rebuild_time.py` (`LOUP_DEBUG_TILE_TIMES=1`) on today's default plans, on a workstation Ada
   (not the 5060 Ti, per the timing rule): OMAT-0 medium 1.08M and 8.0M, and MH-1 80,000.
2. Keep the active-slot and state allocations across rebuilds when the plan's sizes do not grow
   (`LOUP_TILE_KEEP_SLOTS`, default on after the A/B). Test with `tests/gpu/test_tiled.py`, `test_tiled_md.py` and
   `test_polar_tiled.py`, plus a forced-rebuild MD parity run (positions and forces equal to the step before the
   change) and a PeakVRAM check that nothing grows across 10 rebuilds.
3. Single-pass tile builds and threaded host domains: only if step 1 shows them at 3% per MD step or more (the
   owner's rule), else record the new numbers in section 12.11 and stop.

### Step 4: C7, B1 falsifier only (about 1 day)

Generate B1 as a `codegen/gen_generic.py` variant behind `LOUP_CONV_BWD_LANES=8`:

1. **Offline SASS check** for sm_80 / 89 / 90 / 120: at most 64 registers, 0 stack.
2. **One ncu run** of `gconv_bwd_L1` on a workstation (L2 sectors per edge, duration) on OMAT-0 medium SrTiO3 from
   a thermal MD frame, not a freshly sorted one.
3. **If the kernel gains at least 3%**: 3x gate on OMAT-0 medium / MH-1 / OFF23-M, then step ABBA on Ada and
   A4000.
4. **Otherwise**: record it REJECTED in the ledger, with list 11/12's two-pass form marked closed by
   `gen-conv-sliced`.

### Step 5: C8, BFP24 `msgf`: not scheduled

The ceiling is 1.2-1.6% of an MH-1 call for a multi-day generator change in the W_2 producer and every `gprod_*`
consumer. Build only on the owner's explicit go. If it goes ahead, measure first with a timing stub: the `gprod_*`
kernels reading a 3-byte-per-element buffer with the real access pattern, so the bound is known before the
producer changes.

---

## 3. Deliverables per step

- Code behind its switch, with defaults changed only where a per-GPU screen supports it.
- A ledger row (ADOPTED / REJECTED with numbers and GPU names), a status-section update, a CHANGELOG line, and
  `docs/reference/environment.md` entries for new switches.
- `tests/cpu` (workstation) and `tests/gpu -m "not acceptance"` (local, reserved) before any merge request,
  following the full-suite-before-merge rule.
