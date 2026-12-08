# Loup-T: ideas to try (sorted 3 Dec 2026)

One ranked list of untested ideas for the fast students. Sources: five outside documents screened on 3 Dec (**DR1**
"new architectures": SplinACE-L0V, Schur-Polar, SoftProj; **DR2** orientation-aware layer 0; **DR3** nine ideas, arrived
cut off at its Part 2; **DR4** sparse motif tables, metric tables, local relaxation; **DR5** B200 co-design: SolidCast,
FACTO-STF, HyperSpline, WideTC), one paper read in full with its supplement (**P1** = MTP-GPU, Maslov, Logunov,
Shapeev, Orekhov, arXiv 2612.03837, 2 Dec 2026: moment tensor potentials on CUDA in LAMMPS / MLIP-3) and **own** =
derived in the sorting session from the records and the kernel sources.
Nothing in this file was run by the sorting session: the screens of section 4 are written for the engine / trainer
session. "E" marks an estimate; warp instructions are "wi".

## 0. Where we are

> Latest status (5 Dec 2026, 17:40): see the last section, "Executed & Verified Results — `LOUPT_WS` V25 → V33b,
> Modal `ws25` / `ws27`, Waves 7–15". The text below is the 3 Dec baseline.

Bars (owner, 3 Dec): ideally < 20 meV/A, must be < 40; a few meV/A of precision error is fine; MD stability still
required. Targets: < 1 ns/atom-step B200, <= 5 ns A100. Budget: B200 peak issue 4 x 148 x 1.965 = 1,163 wi/ns; at the
measured 56-60% issue efficiency (km0: 1,343 wi in 2.01 ns = 668/ns) **< 1 ns means ~670 wi per atom in total**.

Round kx, complete (one layer, --q16 0; SrTiO3 3,000 epochs, water 1,500; valid F meV/A; edges per atom):

| SrTiO3 shape | edges | valid F | | water shape (nb 8, c0 2, K3) | edges | valid F |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| lmax 1 rc 3.3, l0c 1 | 12 | 51.96 | | rc 4.5 | 38 | 32.76 |
| + l0-c 3 / l0-cs 4 | 12 | 47.87 / 48.78 | | rc 4.5 + tail 5.5 | 38 | 32.34 |
| + cs4 + tail 5.5 | 12 | 41.46 | | rc 4.0 | 27 | 36.49 |
| + nb 8 | 12 | 39.51 | | rc 4.0 + tail | 27 | 35.11 |
| lmax 1 rc 3.6 cs4 + tail | 15 | 35.84 | | rc 3.6 + tail | 20 | 39.18 |
| lmax 2 rc 3.3 / 3.6 cs4 + tail | 12 / 15 | 31.46 / 25.70 | | | | |
| lmax 2 rc 4.0 / 4.2 cs4 + tail | 20 / 22 | 20.26 / **17.14** | | | | |
| melt data: lmax 2 rc 4.7 cs4 | 36 | 16.82 (no melt: 12.84) | | | | |
| melt data: lmax 1 rc 3.3 cs4 + tail | 12 | 47.14 (no melt: 41.46) | | | | |

What this says:
- SrTiO3 below 20 needs rc >= 4.2 (22 edges) today; at 12-15 edges lmax 2 gives 25-32, lmax 1 36-41.
- Melt data costs +4.0 (rc 4.7) and +5.7 (lmax 1 rc 3.3): the cheapest shape leaves the 40 bar once melt-trained. MD
  stability without that tax is worth as much as an architecture lever.
- Water one layer is inside 40 from rc 3.6 + tail; one layer rc 4.5 (32.76) equals the two-layer 4.2 / 3.2 point: one
  layer is the main line for water too.

Where the time is (B200, measured unless E):
- one layer lmax 2 K3 rc 3.3: k1 0.60 + k3 0.64; lmax 1 with layer 0: 0.41 + 0.41; k0 + k0b 0.25 (rc 3.3) to 0.40
  (rc 4.7); pair tail 0.25. Layer 0 + tail = ~0.5 ns, a third of a 1.5 ns step.
- census: layer 1 = 27.5 wi/edge + 345 wi/atom. At 12-15 edges the per-atom stage (345 wi = 0.52 ns) is as large as
  all the edge work: **short cut-offs moved the bottleneck from the edges to the atom stage and the radial sweeps**.
- today's verdicts of the engine session (do not re-propose): monomial backward on `mma.sync` loses at the narrow shape
  (sm_100a: 10.0-15.6 wi/edge against the SB chain's 7.1; staging = 6 STS + 6 LDSM + 40 SHFL per 32 edges, or 4x
  repeated geometry), FP16 SIMT contraction wins (6.0; all FP16 4.7); tensor cores pay only once G widens; tcgen05 on the dense
  GEMM = `mma.sync` rate; solid harmonics that reproduce today's functions cost more SASS (217-236 against 167).
- A100: one layer lmax 2 rc 4.6 measured 5.01 ns, so the 17 meV/A shape (rc 4.2, cs4, tail) is ~5 ns (E, to bench):
  the A100 target is close for SrTiO3. The open goal is the B200 below 1 ns, so sm_100-only features are in scope.

What would have to hold for < 1 ns at < 20 meV/A on the B200 (a budget, not a forecast; all E): 12-15 edges at
8-10 wi/edge (E1 + E2 + FP16 contraction) = 100-150; atom stage 150-200 (E3); two fused radial sweeps 200-230 (E4);
total 450-580 wi = 0.7-0.87 ns - with the accuracy of those 12-15 edges brought under 20 by A1 / A3 / A4. The atom
stage is the least understood term.

---------------------------------------------------------------------------------------------------------------------

## 1. Ranked queue

| # | id | idea | kind | first step | pass / kill |
| ---: | --- | --- | --- | --- | --- |
| 1 | A2 | density bound instead of melt data | stability, accuracy | screen S-A (existing flags) | ramp survives without melt data at <= +1 meV/A |
| 2 | A3 | minimal layer 2 at 12-15 edges | accuracy per ns | screen S-B (existing flags) | diet two-layer at rc 3.3 / 3.2 stays < 20 |
| 3 | A4 | radial-only outer shell on the tail sweeps | accuracy per ns | screen S-C (existing flags) | closes > half of 25.7 -> 17.1 |
| 4 | A1 | directional layer-0 sender columns | accuracy | trainer code + gradcheck | lmax 2 rc 3.6: 25.7 -> < 20 |
| 5 | E1 | solid-harmonic basis in r^2 (model change) | speed, per edge | offline census, then trainer flag | forward geometry <= ~45 SASS/edge |
| 6 | E2 | edge accumulation without `mma.sync` staging: (a) SIMT registers, (b) tcgen05 + TMEM | speed, per edge | census rows; one B200 microbench for (b) | k1 edge part <= ~5 wi/edge |
| 7 | E3 | atom stage (345 wi) | speed, per atom | phase profile at the short shape; screen S-G | per-atom <= ~200 wi |
| 8 | E4 | radial sweeps fused (k0b + tail; k0 on the tail list) | speed | engine build, low risk | -0.12 ns or better |
| 9 | A5 | pair cut-offs for water | speed (edges) | screen S-D (existing flags) | <= 36 at <= 18 edges |
| 10 | A6 | radial rank 1-3 under the new bars | speed (edges) | screen S-E (existing flags) | <= +3 meV/A at the 17-26 shapes |
| 11 | A7 | lmax 3 at short rc; Lebedev triples | accuracy (accurate end, metal) | screen S-F; census of the atom stage | -10% or more at rc 3.6 / 4.2 |
| 12 | A8 | sparse triplet tables as a residual | accuracy per ns | linear residual fit, no kernel | closes > 1/3 of a gap |
| 13 | D1 | teacher locality profile | design tool | teacher evaluations only | - |
| 14 | A9 | Hessian / finite-difference distillation | accuracy, free at inference | trainer code | - |
| 15 | E6 | kernel-variant autotuning at load | speed across GPUs and shapes | engine build on the existing instance table | never slower than today's hand-picked default |
| 16 | W | whole step: list rebuilds, small cells | real throughput | measure on the B200 | - |

### 1b. Implementing session's assessment and working order (3 Dec, evening)

Checked against today's sources before queuing (the sorting session ran nothing):
- Every screen flag exists. Corrections: `--q16` is off only with `--q16 -1` (the base lines end in `--q16 0`, and
  `--q16` refuses `--softnorm 1`); the salt base `sf1` is in `jobs_sf.txt`, not `jobs_hs.txt`; the ramp protocol of
  rounds kh-kn is 900 -> 5,000 K over 4 ps, 2 blocks x 3 seeds (`.tmp_o/md_ramp/one3.sh`), not 300 -> 5,000 K;
  `--rc-ang` is refused only with a layer 2 at rc2 = rc (one layer: allowed); `--rc-pair` refuses `--tail-rc` (S-D,
  S-H have no tail, as written). `km4_..._sn1` in the ramp table is `--rad-prior-sn 1` on a softnorm 0 student: no
  softnorm 1 student has been ramped, as section 2 says.
- **Already built (E5)**: the edge-paired FP16 contraction in k3 (OPT 8192, `LOUPT_V16_PAIR=1`) and the factored
  envelope, checked against the trainer locally (forces rms diff / rms F 1.255e-3 -> 1.329e-3 at c0 1 lmax 2 rc 4.7,
  3.323e-3 -> 3.365e-3 at cs4 lmax 2 rc 4.2; float4 and index lists, PD 2 and a16). The FP32 lane-per-edge k3 (SB)
  did not handle the kx winners' cs4 shape (S 0, C0 4: it assumed a species block plus one channel); fixed in the same
  change. Timing: round q (B200 + A100, `.tmp_o/modal_v16/q.sh`), ready, not launched.

Assessment, idea by idea (only where it changes the plan):
- **A2 (S-A)** stays first, with a caveat the file did not state: softnorm 1 has **no fast engine** (the V16 fold and
  `--q16` need softnorm 0), so S-A can only prove the mechanism. A pass leads to the fold-compatible bound (trainer
  code) before anything can be timed. The ramp needs its own softnorm 0 control at the short shape (kx7 has never
  been ramped; every ramped no-melt student so far was rc 4.4-5.0).
- **A3 (S-B)**: the screen is cheap and likely passes (two layers at rc 3.3 / 3.2 gave 13.3-14.1). The speed half is
  the open part: today's layer 2 is 46 wi/edge + 572 wi/atom, and the 8-10 wi/edge diet needs a new tail-type kernel.
  Order: screen, then an offline census of that kernel, then build.
- **A4 (S-C)**: fine as written. The rc 5.5 runs train ~3x slower (about 80 edges an atom in the trainer).
- **A1**: the most valuable trainer code (it targets the 12-15-edge shapes directly). Starts now, while round ky runs.
- **Engine order changed**: at 12-15 edges the per-atom stage (345 wi) plus layer 0 (~190) and the tail sweep
  (~170) are about 60% of the step, and the FP16 contraction already trims k3's edge part. So **E4 (fused radial
  sweeps) and E3 (atom stage) move ahead of E1 / E2**. E2a's census comes next: lane = atom breaks the 16-atom MMA
  tile that the dense stage reads G from, so the census must count G's hand-off, not the accumulation alone. E1
  after E2a, and together with FP16 geometry (an r^2 basis without rsqrt suits binary16). E2b stays one B200
  microbench. E6 is low-risk infrastructure, done when an A/B shows a GPU-dependent winner again.

Working order (three tracks in parallel):

| track | now | next | then |
| --- | --- | --- | --- |
| screens (workstations) | round ky: S-A (4 jobs, incl. kappa 3), S-B (b0-b5), S-C (c0-c6, incl. rc-ang 3.9 / ron-ang 3.4), S-H (5 jobs) | S-A ramps (local GPU, with a kx7 softnorm 0 control); round kz: S-D, S-E, S-F, S-G, S-I | screens for A1's columns on kx4 / kx7 / kx9 / water kx13-15 |
| trainer code | A1 directional sender columns (dipole first), float64 gradcheck | the fold-compatible bound (if S-A passes) | `r0 > rc` / `--rc-ang` on l >= 2 only (if S-C passes) |
| engine | round q (paired FP16 k3, cs4 shapes; B200 + A100) | E4 fused k0b + tail sweep (census, then build) | E3 phase profile at the short shape; E2a census; E1 census |

### 1c. Results (3 Dec, evening; newest last)

Status (3 Dec 15:10): round q timed (paired k3 rejected); round ky S-A / S-B in, S-C / S-H running on the
workstations; S-A ramps on the local GPU; A1 built and gradchecked (`--l0-dir 1`, float64: worst relative 1.5e-7 over
five shapes incl. a V layer 2), its screens (round kw) and round kz (S-D, S-E, S-F, S-G, S-I) on Colab L4 VMs; E4 census
and build in progress.

**Round q** (Modal, `.tmp_o/modal_v16/q.sh`; SrTiO3 cs4 one-layer + tail 5.5, rc2 3.2; ns/atom-step = the bench's
"kernel" **plus its "zbl" column** (ZBL switch edges and the pair tail: 0.26 ns on the B200, 0.58 on the A100; a first
version of this table left it out); two passes in opposite orders agree to 0.5%; k3 in brackets):

| shape | B200 SB (FP32 k3) | B200 paired FP16 | A100 SB | A100 paired | valid F (round kx) |
| --- | ---: | ---: | ---: | ---: | ---: |
| lmax 1 rc 3.3 | **1.62** (0.58) | 1.68 (0.63) | **3.78** | 4.04 | 41.46 (kx3) |
| lmax 1 rc 3.6 | **1.74** | 1.82 | **4.20** | 4.55 | 35.84 (kx5) |
| lmax 2 rc 3.3 | **1.99** (0.77) | 2.34 (1.10) | **4.40** (2.00) | 4.97 (2.56) | - |
| lmax 2 rc 3.3 a16 | **1.73** | 2.11 | **4.06** | 4.58 | - |
| lmax 2 rc 4.2 | **2.55** (1.05) | 3.07 (1.55) | **5.89** | 6.80 | 17.14 (kx9) |
| lmax 2 rc 4.2 a16 | **2.26** | 2.76 | **5.43** | 6.28 | - |

- The edge-paired FP16 contraction (E5) **loses everywhere** (k3 +8% to +48%) although the census counted 286.5 ->
  192.5 SASS a lane-edge on sm_80: rejected as a default (section 6); `LOUPT_V16_PAIR` stays a bench switch.
- Today's base: the kx5 shape (lmax 1 rc 3.6 + tail, 35.8 meV/A, inside the 40 bar) runs at **4.20 ns on the A100**, the
  first SrTiO3 point under 5 ns inside a bar; kx7 (lmax 2 rc 3.6 + tail, 25.7) lies between 4.40 (rc 3.3) and 5.89
  (rc 4.2) and needs its own timing; a16 takes 0.3-0.45 ns off lmax 2. B200: 1.62-1.74 ns for the lmax 1 shapes.
- Where the short step goes (B200, lmax 1 rc 3.3): k0 0.14, k1 0.42, k3 0.58, k0b 0.20, tail + zbl 0.26: the radial
  sweeps (k0 + k0b + tail) are 0.60 of 1.62 ns.

**Round r** (E4: k0b fused into the tail-table sweep, `LOUPT_V16_FUSE0=1`, commit 9b7dcbf; same shapes and protocol;
kernel + zbl, separate -> fused): B200 1.614 -> 1.650 (lmax 1 rc 3.3), 1.744 -> 1.786 (rc 3.6), 1.990 -> 2.023 (lmax 2
rc 3.3), 2.553 -> 2.581 (rc 4.2): **+1.1% to +2.4%**; A100 3.757 -> 3.732, 4.170 -> 4.131, 4.397 -> 4.384, 5.875 ->
5.801: **-0.3% to -1.3%**. The census's -35% of the sweeps' instructions (152 + 118 -> 187 / 69 SASS an edge) does
not show: the sweeps are latency-bound (one F and et write, tail batching) and the fused kernel holds 80 registers
against 64-71. Default off; a GPU-dependent near-tie (E6 material), not the -0.14 ns E4 promised (section 6).

**Round s** (Modal, `.tmp_o/modal_v16/s.sh`, 3 Dec; A4's radial-only outer shell `LOUPT_V16_SHELL=1`, commit 04023a1,
against the cut-off bases with the pair tail to 5.5; cs4 one layer nb 4, index lists, FP32 k3; kernel + zbl ns/atom-step,
two passes in opposite orders agree to 0.1%):

| shape | B200 | A100 | valid F (S-C screens, nb 8) |
| --- | ---: | ---: | ---: |
| lmax 2 rc 3.6 + tail | **2.33** | **5.25** | 25.7 (kx7) |
| lmax 2 rc 4.2 + tail | 2.84 | 6.55 | 17.14 (kx9) |
| lmax 2 shell 5.5, angular 3.6 | 3.66 | 8.10 | **11.78** (kyc1) |
| lmax 2 shell 5.5, angular 3.6, r0 5.5 | 3.70 | 8.17 | 11.25 (kyc2) |
| lmax 2 shell 5.0, angular 3.6 | 3.48 | 7.67 | - |
| lmax 2 shell 5.5, angular 3.3 | 3.54 | 7.79 | 12.85 |
| lmax 1 rc 3.6 + tail | 1.93 | 4.50 | 35.8 (kx5) |
| lmax 1 shell 5.5, angular 3.6 | 3.29 | 7.07 | - |
| lmax 1 shell 5.5, angular 3.3 | 3.19 | 6.74 | 24.92 |

- The shell as built costs **+1.3 ns on the B200 and +2.9 ns on the A100** over the same angular cut with the tail,
  against the +0.45-0.9 ns projected: k0 0.18 -> 0.56 and k0b 0.28 -> 1.25 (the shell kernels sit in those event
  windows), k1 +0.15 (the smoothstep), tail 0.25 gone. About 32 ps a shell edge (41 an atom) against ~6 ps a tail
  edge: the shell kernels are latency-bound per atom (one atom a lane-group, nb 4 rows a channel, no table).
- All of round s ran on **index lists** (VARIANTS + 50331648, 4 B an edge; the shell needs them), and they cost the
  bases 12-14% against round q / r's stored vectors on the same B200: lmax 2 rc 4.2 2.55 -> 2.84, lmax 1 rc 3.6
  1.74 -> 1.93 (k0 0.146 -> 0.177, k1 0.461 -> 0.528, k0b 0.218 -> 0.275). The table compares like with like; against
  the vector-list bases the shell's cost is +1.6 ns (B200). The shell on stored vectors and a cheaper index-list
  gather are both open.
- Per meV/A the shell shape still leads: 11.78 at 3.66 / 8.10 ns against kx9's 17.14 at 2.84 / 6.55. Next: make the
  shell sweeps table-driven (per species pair R_n(r) tables like the tail, edge-parallel, sorted rows) and time again;
  the S-B two-layer shape (10.43 at 15.3 edges) needs its diet instance first.

**Round t** (Modal B200 + A100 80GB PCIe, `.tmp_o/modal_v16/t.sh`, 3 Dec; new shell sweeps `LOUPT_V16_SHELL_K=U:LPA`
and the stored-vector shell list `LOUPT_V16_SHELL_VEC=1`, commit e4529f5; shell 5.5 / angular 3.6; kernel + zbl
ns/atom-step, two passes; vec = stored vectors, il = index lists; nb 8 before the k3 spill fix c3e4bda):

| shape | B200 base vec / il | B200 old shell | B200 best new | A100 base vec / il | A100 old shell | A100 best new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nb 4 lmax 2 | 2.15 / 2.34 | 3.65 | **3.23** (4:4 vec) | 4.68 / 5.18 | 8.02 | **7.27** (4:4 vec) |
| nb 4 lmax 1 | 1.75 / 1.93 | 3.28 | **2.88** | 4.06 / 4.43 | 6.99 | **6.36** |
| nb 8 lmax 2 | 3.51 / 3.82 | 6.29 | **5.79** | 6.81 / 7.51 | 12.32 | **11.55** |
| nb 8 lmax 1 | 1.89 / 2.05 | 4.47 | **4.08** | 4.17 / 4.60 | 9.30 | **8.77** |

- The new sweeps alone gain ~1% on index lists (4:8 is slower); nearly all of the -0.4 ns (B200) / -0.75 ns (A100)
  is the stored-vector lists. The shell still costs +1.1 ns (B200) / +2.6 ns (A100) over the base: per-edge sender
  work, not latency, sets it. A cheap shell needs the species-only (tabulable) shell, round sp.
- nb 8 lmax 2 is the expensive base (3.51 vs 2.15 on the B200): round u times the spill fix.

**kw8 / kw9: dipole columns on the shell** (3 Dec, Colab round kf; SrTiO3, kx7 + `--l0-dir` + full shell 5.5 /
angular 3.6, nb 8 shell; valid F meV/A): kw8 r0 3.6 **9.35**, kw9 r0 5.5 **8.60** (shell alone kyc1 11.78 / kyc2 11.25;
dipole alone kw1 22.87). Best one-layer students so far, level with two layers (kob 8.91, kq3 8.13, koa 7.41-7.53).
Cost: nb 8 shell 5.68 ns B200 plus the dipole engine as built (+1.05-1.4 ns) against 2L36 3.27-3.5: two layers stay
cheaper at equal accuracy.

**Round s1n: sub-1 ns accuracy** (3 Dec, Modal A100 on sixth + fourth, 6 jobs per container; SrTiO3 lmax 1 one layer,
3,000 epochs; base kx3 = rc 3.3 cs4 + tail 41.46, kx5 = rc 3.6 35.84; valid F meV/A, r16 = engine FP16 rounding):

| job | change | valid F | r16 |
| --- | --- | ---: | ---: |
| s1n0 | kx3 no tail | 48.67 | 48.81 |
| s1n1 | kx3 full diet (C 8 K2 4 H 16) | 43.20 | 43.99 |
| s1n2 | kx3 H 16 | 42.00 | 41.97 |
| s1n3 | kx3 diet, no tail | 51.63 | 51.74 |
| s1n4 | kx3 rc 3.1 | 54.13 | 54.19 |
| s1n5 | kx3 rc 3.0 | 67.04 | 67.08 |
| s1n6 | kx3 + dipole (--l0-dir) | **34.69** | 34.80 |
| s1n7 | kx3 dipole, diet, no tail | 45.13 | 45.21 |
| s1n8 | kx5 diet, no tail | 40.78 | 40.84 |
| s1n9 | kx5 dipole, diet, no tail | **35.15** | 35.18 |
| s1n10 | kx3 dipole, H 16, no tail | 43.67 | 43.78 |
| s1n11 | kx3 rc 3.1, dipole, diet | 48.86 | 48.90 |

- Cut-off is the binding lever: rc 3.1 +12.7, rc 3.0 +25.6; no tail +7.2 (kx3), diet +1.7, H 16 +0.5.
- Under 40 only with dipole columns (s1n6, s1n9) or rc 3.6 (kx5 35.84). The rc 3.0 / no-tail route to <1 ns B200
  is closed on accuracy. Dipole engine as built costs +49-55% B200, so it needs a cheaper formulation to count.
- FP16 engine rounding costs 0-0.8 here.

**Round sp / spn: species-only shell and long layer 0** (3 Dec, workstations; SrTiO3 kx7 base, 3,000 epochs; branch
worktree-agent-ac8137337c63753d6: 2b809ff `--shell-species 1`, a28cdee `--r0` up to `--rc`; float64 gradchecks pass):

| job | shape | valid F | compare |
| --- | --- | ---: | --- |
| spc | kyc1 control (full shell 5.5, ang 3.6, nb 8) | 11.90 | kyc1 11.78 |
| sp0 | species-only shell 5.5, ang 3.6, r0 3.6 | 24.16 | kyc1 11.78; kx7 25.70 |
| sp1 | sp0, r0 5.5 | 13.94 | kyc2 11.25 |
| sp2 | ang 3.3, r0 3.3 | 28.67 | kyc4 12.85 |
| sp3 | species-only shell to 6.5, r0 3.6 | 17.56 | kyc1 11.78 |
| sp4 | lmax 1, shell 5.5, r0 5.5 | 25.07 | ku3 22.70 |
| sp5 | sp0 at nb 4 | 24.68 | ks0 13.07 |
| spn0 | no shell: layer 1 3.6 + tail 5.5, layer 0 to 5.5, nb 4 | 15.07 | kx7 25.70 |
| spn1 | spn0 at nb 8 | 13.95 | kyc2 11.25; sp1 13.94 |

- Species-only shell fails everywhere: the shell's gain is the senders' layer-0 features (a second hop), not a density.
  Not tabulable; closed.
- Layer 0 reaching 5.5 A (radial only) carries ~80% of the shell gain with layer 1 at 3.6 (spn1 13.95). Engine cost
  not measured (k0/k0b over ~55 edges/atom instead of ~15; V16 bench assumes r0 <= rc1). Against two layers (kyb0
  11.14-11.31, 2L36 3.27-3.5 ns B200) it needs k0 at 55 edges to stay under ~0.3 ns to be worth an engine path.

**Polish diagnostic** (3 Dec, workstations; exact readout solve, then Levenberg-Marquardt with CG on the
E/F/S residuals of every weight, from the trained checkpoints; float32 trainer `loupt_f32_pol`; valid F meV/A fp32):

| student | trained | + readout solve | + LM (best valid) | gain | train F trained -> LM | q16 after LM |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| kx7 (one layer rc 3.6) | 25.70 | 25.65 | 25.64 | -0.2% | 28.12 -> 28.02 | 25.67 |
| kx9 (one layer rc 4.2) | 17.14 | 17.10 | 17.09 | -0.3% | 20.03 -> 19.93 | 17.10 |
| kyb0 (two layers rc 3.3) | 11.31 | 11.19 | 11.14 | -1.5% | 13.97 -> 13.69 | 11.27 |
| kyc1 (nb 8 shell) | 11.59 | 11.54 | 11.49 | -0.9% | 14.48 -> 14.30 | 11.60 |
| kx14 (water rc 4.0) | 34.93 | 34.84 | 34.64 (iter 26, running) | -0.8% | 43.43 -> 43.11 | - |

- Both levers together buy 0.2-1.5%; train F moves as little as valid F. The Adam/SOAP-Muon students sit at their
  optimum: the error floor is the architecture (capacity), not the optimizer. Train F stays above valid F everywhere.
- Ideas 1 (variable projection) and 2 (Gauss-Newton / LM) closed for accuracy. Idea 3 (SAM / weight averaging) is
  pointless while train error >= valid error (nothing to generalise).

**Rounds d / u / a** (Modal, 3 Dec, run in parallel on five profiles; B200 + A100-SXM4-40GB; kernel + zbl ns/atom-step,
two passes; stored vectors unless "il"):

| round | shape | B200 | A100 | valid F |
| --- | --- | ---: | ---: | ---: |
| d (diets, 32fb774) | kx7 full (rc 3.6 + tail) | 2.08 | 4.81 | 25.70 |
| d | kx7 full diet | 1.95 (-6%) | 4.52 (-6%) | 27.48 |
| d | kx9 full (rc 4.2 + tail) | 2.49 | 5.89 | 17.14 |
| d | kx9 H 16 | 2.43 (-2%) | 5.79 (-2%) | 17.62 |
| d | kx9 C 8 K2 4 | 2.47 (-1%) | 5.74 (-3%) | 19.01 |
| d | kx9 full diet | 2.39 (-4%) | 5.60 (-5%) | 19.89 |
| u (k3 nb 8 spill, c3e4bda) | nb 8 lmax 2 rc 3.6 + tail | 3.51 -> **3.21** (-9%) | 6.94 -> 6.94 | - |
| u | nb 8 lmin 2 (l = 1 to 5.5) | 8.69 -> **7.28** (-16%) | 16.41 -> 15.96 (-3%) | - |
| u | nb 8 shell (4:8 vec) | 6.07 -> 5.68 (-6%) | 12.02 -> 11.91 (-1%) | 11.78 (kyc1) |
| a (--l0-dir engine, 0b5f924) | kx7 + dipole | 2.15 -> 3.20 (+49%) | 4.79 -> 9.64 (+101%) | 22.87 |
| a | kx9 + dipole | 2.56 -> 3.97 (+55%) | 5.87 -> 12.80 (+118%) | 14.75 |
| a | nb 8 kx7 / kx9 + dipole | 3.52 -> 4.61 / 4.34 -> 5.77 | 6.92 -> 11.10 / 8.48 -> 14.54 | - |

- Diets buy little speed (-1% to -6%): the MMAs they halve are not what bounds k1 / k3 (edge loops, gathers). The kx9
  full diet (19.89) runs 2.39 / 5.60 against kx7 full (25.70) at 2.08 / 4.81: the rc 4.2 diet buys 23% accuracy for
  +15% time.
- The nb 8 spill fix wins on the B200 (-6% to -16%) and ties on the A100: adopted (c3e4bda).
- The dipole engine as built costs +1.05-1.4 ns on the B200 and doubles the A100 step (estimate was +0.3-0.4 ns):
  k0b's per-edge dipole adjoints and k3's 4 extra atomics an edge (float4 atomics only on sm_90+, scalar on sm_80).
  Not merged into fast-tiers; kx9 + dipole (14.75 at 3.97 ns B200) loses to the nb 4 shell (13.07 at ~3.2 ns) and
  la0 (13.02, needs dipole + lmax 3). Needs a cheaper formulation before it is worth a default.

**Round ky, S-A and S-B** (workstations, 3,000 epochs, SrTiO3 train.xyz; valid F meV/A, edges an atom):

| job | shape | edges | valid F | ramp | verdict |
| --- | --- | ---: | ---: | --- | --- |
| kx7 (control) | lmax 2 rc 3.6 cs4 + tail, softnorm 0 | 15.3 | 25.70 | 6 / 6 blown, onset ~1,860 K | - |
| kya1 | kx7 + softnorm 1 | 15.3 | 25.67 | 6 / 6 blown, ~2,520 K | onset +650 K, still blows: fail |
| kya3 | kya1 + kappa 3 | 15.3 | 25.55 | 6 / 6 blown, ~1,940 K | fail |
| kya0 | lmax 2 rc 4.7 cs4, softnorm 1 | 36.3 | 12.75 | 6 / 6 blown, ~3,340 K | fail (kx9 rc 4.2 softnorm 0: 6 / 6, ~3,290 K; kya4 control queued) |
| kya2 | kya0 + kappa 3 | 36.3 | 12.75 | 6 / 6 blown, ~3,560 K | fail |
| kyb0 | two layers rc 3.3 / 3.2 + tail (kq3 base) | 12.7 | **11.32** | - | passes S-B's < 20 with room |
| kyb1 | kyb0 diet (Cm 4 Cv 2 H2 8 nbv 2) | 12.7 | **13.40** | - | passes; speed needs the layer-2 kernel (A3) |
| kyb2 | kyb0, Cm 2 Cv 2 H2 8 nbv 2 | 12.7 | 13.63 | - | passes |

S-A verdict (ramps 900 -> 5,000 K, 4 ps, 3 seeds x 2 blocks, local GPU, binary of da6bb6e): **fail**. No softnorm 1
student trained without melt data survives (24 / 24 blocks blown); the melt-trained softnorm 0 kx10 (rc 4.7, 16.82)
blows 1 of 6 (onset 4,795 K). The bound lifts the onset at rc 3.6 by ~650 K (kya1), kappa 3 takes it back. Melt data
stays required; A2's fold-compatible bound is not built (section 6). The MaxVol / extrapolation-grade option stays the
owner's question.

**Owner, 3 Dec (after S-A):** a student that needs melt / high-T frames to survive MD is fine; supplying them is the
user's job. Screens are judged on accuracy and speed; the ramp runs only on melt-trained finalists (round la trains
melt versions of kx9 + dipole, the shell r0 5.5, kx9 lmax 3 + k3g and the kx9 diet). A2-style bounds and the MaxVol
question are closed.

**Round kz (S-E, S-F, S-G) and round kw2 (A1 dipole, form a)** (Colab L4 / T4 VMs and the workstations, 3 Dec, 3,000
epochs SrTiO3, 1,500 water; valid F meV/A; controls kx7 25.70 (rc 3.6), kx9 17.14 (rc 4.2), kx4 39.51 (lmax 1 rc 3.3
nb 8), water kx13 36.49 (rc 4.0)):

| job | shape | valid F | vs control | verdict |
| --- | --- | ---: | ---: | --- |
| kze0 | kx7 rad-rank 2 | 27.18 | +1.48 | inside S-E's +3 |
| kze1 | kx9 rad-rank 2 | 20.18 | +3.04 | at the +3 bar: fail |
| kze2 | kx9 rad-rank 1 | 25.87 | +8.7 | fail |
| kze4 | kx4 nb 8 rad-rank 3 | 40.38 | +0.87 | inside; lmax 1 is outside the 40 bar anyway |
| kzf0 | kx7 lmax 3 | 24.90 | -0.80 (-3%) | S-F wants -10%: fail at rc 3.6 |
| kzf1 | kx9 lmax 3 | 15.79 | -1.35 (-8%) | near miss |
| kzf2 | kx9 lmax 3 + k3g 123:8/ppp,233:8/ppq | 15.10 | -2.04 (-12%) | **passes** S-F at rc 4.2 |
| kzg0 | kx7 diet C 8 K2 4 K3 4 H 16 | 27.48 | +1.78 | inside |
| kzg1 | kx7 H 16 | 25.85 | +0.15 | inside |
| kzg2 | kx7 C 8 K2 4 | 26.66 | +0.96 | inside |
| kzg3 | kx9 full diet | **19.89** | +2.75 | inside, and under the 20 target |
| kzg4 | kx9 H 16 | **17.62** | +0.48 | inside |
| kzg5 | kx9 C 8 K2 4 | 19.01 | +1.87 | inside |
| kw1 | kx7 + dipole columns | 22.87 | -2.83 (-11%; Colab control kw0 25.69) | A1 kill: not below 20 |
| kw4 | kx9 + dipole | 14.75 | -2.39 (-14%) | best rc 4.2 one-layer point |
| kw3 | kx4 + dipole | 32.74 | -6.77 (-17%) | A1 kill: not below 30 |
| kw5 | water kx13 + dipole | 34.92 | -1.57 (-4%) | weak on water |

- S-G: every diet stays inside its +3 at both cuts, the full diet at rc 4.2 under 20 (19.89). The engine has no
  C 8 / K2 4 / K3 4 / H 16 instance yet: build it (owner, 3 Dec: build what an idea needs), then time kx9 diet against
  kx7 full (25.70) -- same accuracy class question, rc 4.2 diet at 19.9 against rc 3.6 full at 25.7.
- A1 (dipole, form a) gives -11% to -17% on SrTiO3 and -4% on water: below its kill lines as written, but kw4 (14.75)
  is the best one-layer rc 4.2 student so far. Pending: kw2 (c0 6; first try died on the T4, fixed in 29122fc), kw8 /
  kw9 (dipole on the shell shape), kx14 / kx15 water; quadrupole and form b not built.
- S-I (salt one layer rc 6.5) first try refused `--nbv` with `--layer2 none`; rerun with `--nbv 0` queued (chunk kf).

**Round kz, rest (3 Dec):** S-D water pair cuts (control kx13 rc 4.0 36.49): HH 3.0 / OH 4.0 37.11, HH 2.6 / OH 3.6 43.21,
HH 2.6 / OH 3.2 51.75, rc 5.0 HH 2.6 / OH 3.6 41.82: **rejected** (no edges to save on water). S-E kze3 (kx9 nb 8 rank 3)
16.61 against kx9 nb 4 17.14: rank 3 is free at nb 8. Round ku (S-C follow-ups): ku5 two layers + l = 0 shell to 5.5
(angular 3.3 / 3.2, diet layer 2) **9.39**, the best student so far; ku4 shell 5.0 14.05; ku3 lmax 1 shell r0 5.5
22.70 (kx5 35.8). ks0-3 (shell at nb 4): 13.07 / 12.74 / 14.47 / 15.84 against nb 8 11.78 / 11.25 / 12.85: nb 8 is worth
1.3-1.6. Water A1: kx14 + dipole 33.66 (35.11), kx15 + dipole 37.77 (39.18): -4%, misses A1's water line.

**New one-layer ideas (3 Dec, owner asked how to give a one-layer student more information more cheaply):**
1. **Species-only density shell** (building: `--shell-species`): beyond rc-ang the shell's l = 0 rows carry only the
   sender's species, so each shell edge is a fixed function of (z_i, z_j, r) feeding the nonlinear readout (EAM-like
   density, many-body, unlike the additive tail) and the engine can sweep it from tables at tail cost (~6 ps an edge
   instead of ~32). Pass: within ~+1.5 meV/A of kyc1 / kyc2 (11.78 / 11.25).
2. **Latent charges + damped Coulomb**: q_i from the one-layer features, E += sum q_i q_j erfc(r / sigma) / r (cut and
   shifted, ~8 A); pair sweep from tables plus a dq/dx pass over the short edges. For SrTiO3 (ionic) and water.
3. **Richer per-atom sender summaries** (A1 continued): quadrupole columns, dipole columns on the shell (kw8 / kw9),
   form b; per-atom work compressed by --l0-cs, per-edge cost nearly flat.
4. **Two-radius layer 0**: a short bond range and a 5.5-6.5 A environment range plus |p_j|^2, compressed to c0 4: a
   second hop at the cost of one or two columns (r0 5.5 already helped: 11.25 vs 11.78).
5. **l = 1 to 5.5 without l = 2** (`--rc-ang-lmin 2`, engine path exists): ku0-2 rerunning.

---------------------------------------------------------------------------------------------------------------------

## 2. Accuracy ideas

### A1. Directional layer-0 sender columns (DR1, DR2, DR3 independently; own extension)

Layer 0 sends radial scalars s_j only; `--l0-dip` fed invariants of j's dipole and was neutral. No run has sent j's
environment relative to the outgoing bond. Why it should matter (DR3): across a 180 degree Ti-O-Ti' bridge a
transverse displacement of Ti' changes the O-Ti' distance only at second order, so a radial s_O is blind to octahedral
tilts and the polar mode at first order; in water s_O cannot carry a neighbour molecule's orientation. That is what
B2-V's vector senders carry (-3.6 meV/A over scalar senders).
- k0 builds p_j = sum_k rho1_{z_j z_k}(r_jk) r_jk (3 values) and Q_j = sum_k rho2(r_jk) Y_2(u_jk) (5 values).
- Form (a), scalar edge columns: tau_e = p_j . u_e (odd), q_e = sum_m Q_j[m] Y_2m(u_e) (even), entering G like s_j;
  either one summed column eta_e = s_j + lambda tau_e + mu q_e (today's layout, C0 unchanged) or separate columns.
- Form (b), vector columns (own): p_j's three components as plain sender columns, T[lm, n, a] = sum_e Y_lm phi_n p_ja,
  recoupled on the atom by constant Clebsch-Gordan rows folded into C1: the l = 1 rows give new scalars (divergence)
  and new l = 2 columns (symmetric traceless u (x) p), the l = 0 row gives transport vectors, the l = 2 rows more
  vectors; natural parity only (no u x p). A superset of (a) at lmax 2. With sender features on the MMA's N side these
  columns cost no per-edge arithmetic (three more values in the gathered record), but three more sender adjoints.
- Reverse: k3 adds lambda b_e Q_j[m] to its Y_2m adjoint (reuses sh_contract) and the tau term; 3 + 5 sender adjoints
  to j; k0b differentiates p_j / Q_j through j's own edges.
- Caveat: ideal cubic Ti / Sr sites have p = Q = 0; the signal is distortion and the O sites.
- Test: trainer code + float64 gradcheck; kx4 / kx6 / kx7 / kx9 and water kx13-kx15 as controls; dipole only,
  quadrupole only, both; forms (a) and (b).
- Kill: lmax 2 rc 3.6 not below 20 (from 25.7), lmax 1 rc 3.3 not below 30 (from 39.5), water rc 3.6 not below 34.

### A2. MD stability without melt data: a density bound (own reading of the records; ILMlip via DR5; DR1, DR3, DR4)

The soft norm f_i = (a0 / sigma0)(1 + q_i / (sigma0^2 kappa^2))^(-1/2) bounded layer 1's features as the density
grows; it went off on 2 Dec (`--softnorm 0`: 8.86 / 9.20 against 9.08 / 9.30, and it enables the C1 fold). The ramp
labels came after that: the 26 labelled SrTiO3 checkpoints (`hgmn-metanet/md_labels.csv`, all the softnorm 0 K3P3
family; 133 of 156 blocks blown) and the one-layer rounds kf-kn (km0 recipe, softnorm 0; none survived without melt
data). The
FastLR-SK students, which keep the bound, were stable in their 300 / 900 K blocks (never ramped). Without a bound nu2
grows as coordination^2 and K3 as coordination^3 under compression (phi_n is bounded, the sums are not). The
metanetwork study points the same way (its section 7.2): the head's gain features (lip1, lip2, W1 norm) anticorrelate
with the onset and close contacts do not explain the failures - feature growth times gain does. Its proposed
intervention is a gain penalty; bounding the features is the other half. No ramp has been run with the bound on.
- Step 0: screen S-A, `--softnorm 1` on train.xyz (no melt frames), then the 300 -> 5,000 K ramp.
- If it holds, make it fold-compatible (own): a scalar f_i from the l = 0 channels after projection,
  f_i = (1 + sum_c A0_i[c]^2 / (C kappa^2))^(-1/2), applied as A0 <- f A0, d <- f^2 d, t <- f^3 t: a few multiplies an
  atom, the fold stays. Alternatives of the same family: per-invariant saturation d / sqrt(1 + beta^2 d^2) after
  projection (DR3); a core-coordination gate between two heads (DR1, DR3); a residual that is exactly zero in the
  ordinary regime (DR4 idea 7).
- Kill: ramp survival below the melt-data students' 18 / 18, or more than +1 meV/A against the no-melt control.
- Adjacent, from the method family P1 serves (MLIP-3's extrapolation control, P1's refs 19-20; not in P1's kernels):
  an extrapolation grade per atom. The head is linear in its last weights, E_i = scale <u[z], h_i>, so MaxVol picks an
  active set A[z] (32 x 32) of training environments and gamma_i = max_j |(h_i A^-1)_j| says how far an atom is outside
  them (gamma > 1: extrapolating); one 32 x 32 product an atom, on the head's tensor-core tile or every few steps. Uses:
  a run-time monitor that stops or flags a trajectory before it blows up (stability inside the validated domain plus
  detection outside it - whether that may stand in for surviving the 5,000 K ramp is the owner's call); the selection
  rule of the active-learning plan; the switch signal for a gate or an exception residual above.

### A3. Minimal layer 2 at 12-15 edges (DR1 Schur-Polar, DR3 QMP-2H, DR2 narrow B2-VT, DR1 Factor-L2; promoted)

At rc 3.6 one layer gives 25.7 and two layers 8.2-8.9; at rc 3.3 / 3.2 two layers gave 13.3-14.1 against one layer's
31.5. There are 12-17 meV/A between today's layer 2 and the bar, and layer 2 costs 1.83 ns of a 3.3-3.45 ns step. After
K3 the layer-2 trims cost little: filters `tl` only 8.13, `tlg` 7.64 (all four 7.48); Cm 8 Cv 2 8.08; H2 16 7.68;
nbv 2 9.09 against 8.91.
Correction to the earlier entry: "layer 2 is gather-bound, cutting filters buys 1.6%" was measured on k2h / k2bp
(Cm 16, H2 32 head on tensor cores, 46 wi/edge + 572 wi/atom). A minimal layer 2 - 2-4 scalars and 2 vectors per
sender in one 16-byte record, 2-4 tabulated radial functions, a quadratic or 8-wide head - is a register sweep of the
pair-tail kind, and the tail kernel's 0.25 ns at 56.5 pairs is ~3 wi/pair (at 668 wi/ns), forces included. Estimate
8-10 wi/edge forward + backward, ~140-170 wi/atom at 12-15 edges (0.2-0.25 ns) against 1,124.
- Forms, in order of loss of generality: B2-V diet (Cm 4, Cv 2, H2 8, nbv 2, filters `tl`); quadratic field readout
  E2_i = u_i . d_i - 1/2 psi(d_i^T B_i d_i) with d_i = sum_j T(r_ij) u_j and no layer-2 MLP (Schur-Polar / QMP: the
  square of the summed field keeps the j1-i-j2 products that B2-P / Q lacked); one shared radial bank (B2-VT, R = 1).
- Step 0: screen S-B. Then an offline census of a tail-type k2 / k2b for the surviving diet.
- Kill: the diet at rc 3.3 / 3.2 or 3.6 / 3.2 above 20.

### A4. Radial-only outer shell carried by the tail sweeps (own; DR1 ShellSplit and DR3 MP-Tail are relatives)

`--rc-ang` (l >= 1 only inside a shorter radius) cost 3.5% on water (26.43 against 25.52 with l >= 1 cut at 4.0 of
rc 4.5, where cutting everything at 4.0 costs 15-17%) and 7% on salt: most of the outer shell's information is in
l = 0. The pair tail, a linear function of the outer l = 0 sums, already gives -7 at lmax 1 rc 3.3. So: full angular
edges only in a short inner shell, and beyond it a nonlinear l = 0 channel (species- and s_j-resolved radial sums
into the head) out to the tail range.
- Engine: outer pairs are radial-only, so they ride the tail-type sweeps (3 wi/pair class): the forward sums in the k0
  sweep, the force part in the k0b + tail sweep (E4). Estimate +0.15-0.3 ns for an outer shell to 5.5 A. The yardstick
  is full edges from rc 3.6 to 4.2: +0.28 ns for 25.7 -> 17.1; the outer shell must beat that per ns.
- The same sweeps give layer 0 the tail's range (r0 up to 5.5 A) at no extra traversal: senders that know their
  environment to 5.5 A. The trainer requires r0 <= rc today (needs a layer-0 list of its own; the tail has one).
- Later: l <= 1 in the outer shell (vector sums sum f(r^2) vec, no sqrt), the cheap form of ShellSplit; with layer-1
  charges and dipoles on the senders it becomes DR3's multipole tail.
- Step 0: screen S-C (existing flags; `--bench` has no rc-ang path yet).
- Kill: (rc 5.5, rc-ang 3.6) not better than ~21.

### A5. Pair cut-offs for water (own)

Two thirds of water's atoms are H, whose physics is mostly intramolecular plus one acceptor; the long range sits on
O-O. Edges per atom at liquid density (E): rc 4.5 for all pairs 38; (H-H 2.6, O-H 3.6, O-O 4.5) 16; (3.0, 4.0, 4.5)
21; (2.6, 3.2, 4.5) 14. The per-pair test on SrTiO3 (kp1-kp4, at ~5 A) found nothing, but that system has no such
asymmetry. `--rc-pair` exists (not together with `--tail-rc`; the engine needs per-pair lists and the scaled radial
argument). Step 0: screen S-D. Kill: above 36 at <= 18 edges (plain rc 4.0: 36.5 at 27 edges).
Relative (parked): DR4's molecular graph (O-centred graph, H through smooth OH sums).

### A6. Radial rank 1-3 under the new bars (DR2 N8 layout, DR5 FACTO-STF, DR1 SplinACE's moments)

Measured: `--rad-rank 2` 9.80 against 7.86 (two layers), nb 8 R4 = base. Under 20 / 40 a +25% loss is affordable
where a shape has slack. FACTO-STF's form: nb radials for l = 0, one learned envelope per (l, species) for l >= 1
(19-21 components an edge at lmax 3 instead of 64-96). The gain exists only where edge work scales with the
accumulated components: SIMT accumulation (E2a: 19 instead of 36 FMAs an edge, and the same in the contraction); in the
MMA layout a true N = 8 tile saves a few percent. Step 0: screen S-E. Kill: more than +3 meV/A at the 17-26 shapes.

### A7. Angular and body order at the accurate end (DR3 Lebedev; records)

- lmax 3 one layer at short rc (screen S-F): L3 rc 4.6 13.48 against L2 rc 4.6 15.3 (-12%); lmax 3 fills the 16 rows
  of an M = 16 accumulate exactly, so in an MMA / tcgen05 accumulate its rows are free; SIMT accumulation pays 64 / 36.
- Gaunt triples by exact Lebedev quadrature: a product of three l <= 3 functions has degree <= 9, which the 38-point
  rule integrates exactly: t_abc = sum_q w_q F_a(n_q) F_b(n_q) F_c(n_q), F = Upsilon P (constant 38 x 16 matrix). All
  even-parity triples at once, exactly invariant; replaces the costly A2 engine path (+3 ns SrTiO3). lmax 4 (metal)
  needs the 74-point degree-13 rule. Next: census of the atom stage; float64 check against the Gaunt table.
  The alternative is a generated contraction graph as in P1 (terms grouped by target, targets scheduled by dependency
  level across the threads, the reverse pass on the reverse schedule). P1's own profile is the warning: at its high
  levels the backward pass over the graph is 45-75% of the kernel. The quadrature has no graph to walk.
- Metal note: its error is 4.1-5.4% of rms F at every temperature; the 49-58 figures average frames up to 2,400 K.
  Per-temperature errors are needed before judging the metal against the 40 bar.

### A8. Sparse triplet tables as a residual (DR2 proposal 4, DR4 proposal 1, DR1 CoreSplit)

Per motif S_ijk = w(q) w(v) T_{z_i z_j z_k}(q, v, c) on (|a|^2, |b|^2, a.b), decorated by the outer atoms'
environments A = a0 + b0 (rho_j + rho_k) + c0 rho_j rho_k; supports O-Ti-O and Ti-O-Ti (3.6 motifs an atom on the
ideal lattice; recount on 600 K and melt frames), H-O-H and H-bond motifs in water. DR4 section 3 has the force,
virial and tangent equations. As a whole student it keeps less than the one-layer lmax 1 student (40-52), so it is a
residual on a cheap student. Step 0: linear (UF3-style) pair + triplet fit to the energy / force / virial residual of
a frozen kx3 or kx4 student. Kill: closes less than a third of the gap to the next richer shape.
The fit is a normal-equation solve; P1 assembles such a system on the GPU (866 coefficients, 476 configurations, 61-80 s
of assembly on an H200), and the trainer already links cuBLAS.

### A9. Hessian / finite-difference force distillation (DR2; on the open list)

Force differences on displaced copies of training frames as extra targets; no new analytic path. Low priority
(capacity-bound systems). Per-atom teacher energies are already in the recipe (`--w-ei`).

### D1. Teacher locality profile (own; a design tool, no student involved)

How far does the teacher's force on an atom reach, and in what form? (a) Hessian rows on one or two frames (finite
differences of teacher forces) -> the cumulative weight of H_ik by distance shell, split into its central pair part
(what a pair tail can carry) and the rest; (b) environment swap: keep everything within R of atom i, replace the
displacements beyond R by another frame's, and read the variance of the teacher's force on i: the floor of any model
with receptive field R. It tells per system whether 17 meV/A at rc 4.2 is a range limit or a capacity limit, and sets
rc, r0 and the tail range before training anything.

---------------------------------------------------------------------------------------------------------------------

## 3. Engine ideas (census first, as always)

### E1. Solid-harmonic basis in r^2 as a model change (DR5; not the form censused on 3 Dec)

The 3 Dec census re-expressed today's functions (unit Y x phi(r)) with solid harmonics, which needs r^-l radials per l
and breaks the rank-1 row. DR5's form changes the model's basis instead and keeps the row rank-1:
G = sum_e R_lm(d_e) phi_n(s_e) z_j with d = vec / rc, s = |d|^2, R_lm the regular solid harmonics (l 1: d; l 2: five
quadratics; plain polynomials of the vector), phi_n(s) = T_n(t(s)) env(s), t from q = 1 / (1 + alpha s) (one
reciprocal) or t = 2s - 1, env = (1 - s)^3 or a flat-top smoothstep in s. No rsqrt, no r, no unit vector. The
backward loses the (dP - l Y u) / r projection: dR_m / dd_a = sum_k (M_a)_mk R_k with constant sparse M (14 nonzeros
at lmax 2, 35 at lmax 3), so g = (2 / rc^2)(sum_m D_m R_m) vec + (1 / rc) sum (M_a)_mk A_m R_k with
A_m = sum_n dG[m, n] phi_n, D_m = sum_n dG[m, n] dphi_n / ds.
Estimate: forward geometry ~35 SASS/edge against 73.5, the backward's tail ~25 FMAs shorter (DR5 claims -30-40% FP
operations). The l >= 1 radial functions become r^l T_n: a different basis to train, accuracy risk low (DR5 reports
the rational-r^2 radial fits a crowded O-H shell better than Chebyshev in r; unverified). Check (1 - s)^3 against
the flat envelope: it is 0.13 at 0.7 rc where today's is 0.35. First step: offline census beside census_h2
(sm_80 / sm_100a); then a trainer basis flag with float64 gradcheck and the kx7 / kx9 / water controls.

### E2. Edge accumulation without `mma.sync` staging

Today HMMA is 0.5 of 27.5 wi/edge; the rest of the tensor-core path is hi / lo splits, staged rows, ldmatrix and
fragment assembly. At the narrow shape an edge feeds one species block plus the C0 block: 72 products.
- **(a) SIMT register accumulation (DR5's core claim; agrees with the monomial census).** Form to census: lane = atom
  (32 same-species atoms a warp, sorted by edge count; each atom's edges in species runs), the active block's
  accumulators in registers (36 at lmax 2 / nb 4), FFMA2 on sm_100, flushed once per run. No cross-lane reduction, no
  splits, G exact in FP32 (the single-half G error disappears), and it runs on sm_80. Estimate: geometry + 36-72
  FMAs, ~3-4 wi/edge forward against 12.1. Risks: 36 accumulators + geometry is ~70-100 registers (occupancy); lmax 3
  (64 accumulators) does not fit; liquids need the sort by edge count. Variant: two lanes an atom (one shuffle level).
  DR5's own layout (16-lane subwarps) needs a 36-value reduction per run, which costs more than it saves.
  Outside evidence for lane = atom at small per-atom state (P1, table S2): on the level-8 alloy model MTP-Kokkos'
  thread-per-atom path costs 0.039 us/atom-step against 0.067 for MTP-GPU's block of 128 threads per atom (H200, 128K
  atoms), and the block layout only wins from level 12-16 up, as the per-atom state and graph grow. The same crossover
  in our terms: registers per atom for the narrow shape, tensor cores (b) once G is wide.
- **(b) tcgen05 with TMEM accumulators and static block-sparse operands (own; sm_100 only).** The plan dropped the
  edge product on tcgen05 because M = 64 / 128 pads each receiver 4-8x. Padding costs only tensor-core time, and the
  tensor cores are ~50x underused (useful work ~20K MACs an atom; a B200 SM does ~3,900 FP16 MACs a cycle and an
  atom-ns has 291 SM-cycles).
  - Forward: 8 receivers x 16 lm rows = M 128; each receiver's 16 edge slots of a pass are its own K slice (K 128:
    eight f16 instructions, each issued by one thread); the zero pattern is static, written once; empty slots write
    zeros. ~8.5 SM-cycles of tensor-core time per atom-pass. The edge lanes become stateless: geometry, a few 128-bit
    stores of their Y and Phi rows, nothing kept; G lives in TMEM (16 columns for 8 atoms), not in registers.
  - Backward: edges on M (8 atoms x 16 edges = 128, no padding): a lane stores its Phi row and reads its own result
    row with `tcgen05.ld` (thread t = TMEM lane t). That replaces the staged `mma.sync` form's 6 LDSM + 40 SHFL per 32
    edges by one or two loads a lane, with no repeated geometry. Estimate 6.0 -> ~4 wi/edge at the narrow shape, and
    flat in G's width (C0 8, nb 8, lmax 3, A1's columns): the accuracy levers stop costing edge instructions.
  - Precision: plain FP16 operands (a16 class, now allowed) or `kind::tf32`: FP32 bit patterns stored straight from
    the lanes, no F2H and no packing (~50 thread instructions an edge in the forward), half the FP16 rate, 10-bit
    mantissa. With tf32 the D of one product can be the A of the next from TMEM (G -> G C1F -> P / Q) without a
    register round trip. FACTO reports 7x the FP32 energy noise in NVE for TF32 (DR5): NVE drift check required.
  - Occupancy is the second half of the case: k1 / k3 hold 96-128 registers and issue at 56-60%; stateless lanes need
    far fewer. A static census cannot show this; it needs a B200 run.
  - To verify in the PTX ISA: the A-from-TMEM form and tf32 element layout; MN-major descriptors; DR5 says M = 64
    runs half the datapath and each warp reads only its own 32 TMEM lanes (consistent with the 128-thread layout).
  - First steps: a tcgen05 row in `census_mono.cu` (compile only, sm_100a); a B200 microbench of the block-sparse
    accumulate (8 atoms, K 128) against k1's edge-MMA phase, reading registers, occupancy and issue use.
  - Caveat: at the narrow shape (a) forward + FP16 contraction backward may already be as cheap. (b)'s case is
    width at flat cost plus occupancy.

### E3. The atom stage (345 wi = 0.52 ns; half the step at 12-15 edges)

- Profile it at the short one-layer shape with the phase clocks (LOUPT_TC_PROF). At u3r the per-atom phases were 19%
  of k1 (G out 4.7, dense forward 9.3, head 5.3) and 33% of k3 (Z1b + Xb 11.8, G in 2.3, dense reverse 18.8).
- Re-screen the width diets (C 8, K2 4, K3 4, H 16; screen S-G). Old verdict: inside the bars but only ~0.6 ns on the
  A100, because C and H touch 1.2 of 5.0 ns. At a 1.5 ns B200 step with a third of it per atom that is no longer small.
- With diet widths the head and its reverse are ~1.2K FMAs: census a lane-per-atom FFMA2 head (32 atoms a warp, no
  staging, FP32) against the tensor-core head.
- The tile's second warp idles through the dense forward and the head (TW 2). Letting it start the next tile's edges
  measured +0.7-2.8% once (persistent k1); re-measure after the per-edge cuts, when the dense phase is a larger share.
- Diet by pruning instead of from scratch: prune a trained student to the diet shape (drop the weakest head inputs,
  hidden units and projections) and refit, as done for MTPs (P1's refs 26 and 28: optimised contraction graphs,
  post-training pruning with refitting). Costs one short fine-tune; may keep more accuracy than a diet trained cold.
- If the atom stage becomes small SIMT work (diet head, E2a), re-open the fused k1 + k3: it lost at 128 registers with
  the tensor-core stages in between (2.69 against 2.55 ns), but P1's whole kernel is this structure - one pass forms the
  moments, the atom work follows in the same block, and the second pass reads each neighbour's vector, radial values
  and derivatives back from shared memory ((4 + 2K) values a neighbour) at 32-56 registers a thread in FP32.
- With E2b: nu2 as a block-sparse tensor-core Gram (P and Q rows stored once from the row lanes, the sum over m done by
  the product): the full K2 x K2 Gram per l for ~8 thread instructions a row instead of products plus three shuffle
  levels; K3 and triples through the Lebedev stage (A7).

### E4. Radial sweeps (k0 0.105-0.14, k0b 0.14-0.18, tail 0.25 ns: a third of the short step)

- One backward sweep: k0b and the tail are both radial force sweeps over nested lists; one kernel over the tail list
  with force 2 vec (V'(u) + (ds_i + ds_j) w'(u)) and one table stencil for both. Estimate -0.12 to -0.15 ns.
- k0 on the same list with its radial table in u = r^2 (no sqrt, as k_v16_tail_tab): r0 up to the tail range for
  ~+0.1 ns (A4).
- s_j in the position record (open item) so k1's sender gather is one load; with A1, p_j in the same 32 bytes.
- Ghost-halo pre-shifted positions (DR5) for the index-list kernels (k0, k0b, tail): drops the shift-table load and
  three adds an edge. k1 / k3 read 16-byte float4 records and gain nothing.

### E5. Already planned by the engine session (kept ahead of the outside ideas)

Plain binary16 on the B200 (-14%); FP16 contraction (6.0, all FP16 4.7 wi/edge); factored envelope; sender features
on the MMA's N side; k0 / k0b fusion. DR5's "QAT-FP16, two MMAs against static FP16 weights" is `--q16` with PD 2.

Check protocol for every precision item here and in E2b (plain binary16, FP16 contraction, tf32), taken from P1's
single-precision validation: (1) NVE drift judged against a control, the reference-precision trajectory with the last
digit of its initial velocities changed, which sets the scale of chaotic variation (P1: the FP32 drift never exceeded
that control's); (2) the energies of the saved frames re-evaluated at reference precision, so the mode's own energy
noise neither hides nor fakes a drift; (3) sums over atoms (total energy, virial) kept in FP64. Usage note from the
same tests: with noisy energies conjugate-gradient relaxation stalls in its line search while FIRE converges, so
relaxations with binary16 students should be force-driven.

### E6. Kernel-variant autotuning at load (P1)

P1 does not hand-pick its kernel variant: for each potential it times the eligible variants (moment arrays in shared
or global memory, launch bounds for 6 / 8 resident blocks in FP64 and 12 / 16 in FP32) on the actual system and caches
the winner per device, block size and potential fingerprint. Our choices of the same kind are hand-tabulated per
architecture and went the other way more than once: k1 / k3 minimum blocks per lmax and GPU, scalar or float2 force
atomics per lmax on sm_100, chunked edges (k3 -11% at rc 3.6, +5% at rc 4.3 on the A100), the index list in k0 / k0b
(on at large N, off for the A100 one-layer shape), persistent warps, silu' recomputation (each +-1-3% and
GPU-dependent). With one model per system and five GPU types in use the table only grows. The instance table and the
OPT bits are the selection mechanism already; what is missing is the timed choice at model load.
Warning from P1's own data: its selection (each candidate timed once, close ones a second time) picked a variant
20-25% slower in one of five launches for 10 of its 62 single-GPU series on the H200; the largest spread, 39%, is a
two-GPU A100 series. Time each candidate several times, take the minimum, and keep the hand-picked default unless a
candidate wins clearly.

### W. Whole step (outside the bench convention; decisive below 1 ns)

- List rebuilds: fast50 measured 42 ns/atom per rebuild on the A100 (~0.35 ns per list entry), about every 12 steps.
  At that rate a 5.5 A tail list (~80 entries with skin) costs about as much as the whole model on the B200 (E; never
  measured there). Displacement-triggered rebuilds make the 600 K crystal rebuild-free; the tail list can carry a
  larger skin and rarer rebuilds since its pairs are cheap. DR5's 0.015-0.03 ns amortised figure is ~10x below our
  measurement and unverified.
- P1 times the complete LAMMPS loop and shows why the convention matters: with lists built on the host, list
  construction is 2-22% of a 100-250 ns step (a 1.0 A skin, the rebuild test every step), i.e. tens of ns per
  atom-step - an order of magnitude above our whole model. Device-built lists are a precondition, not an option.
- Confirm that the per-step refresh of the float4 edge vectors is inside the quoted kernel figure.
- Small cells: at ~300 atoms the kernels need ~0.3 us a step against ~2.5 us per eager launch times 5-6 kernels: CUDA
  Graph + programmatic dependent launch, one persistent kernel, or batched replicas (DR5). Matters only if small-cell
  MD speed matters (active-learning MD).

---------------------------------------------------------------------------------------------------------------------

## 4. Ready screens for the testing session (existing flags only; not run)

Bases are the job lines in `.tmp_o/ws_hub/jobs_kx.txt` (kx7 = lmax 2 rc 3.6 cs4 + tail; kx9 = rc 4.2; kx4 = lmax 1
rc 3.3 cs4 + tail + nb 8; kx12 = water one layer rc 4.5) and `orig_kv.txt` (kq3 = two layers rc 3.6 narrow l0cs 4).
Flags are appended (later flags win). Species numbers: H 1, O 8, Ti 22, Sr 38.

| screen | question | runs |
| --- | --- | --- |
| **S-A** density bound | does the soft norm stop the ramp blow-ups without melt data? | kx10's line on train.xyz and kx7, each with `--softnorm 1` and without `--q16` (it needs softnorm 0); optionally `--kappa 3`; then valid F and the 300 -> 5,000 K ramp (6 runs each, as round kn) against the softnorm 0 controls |
| **S-B** minimal layer 2 | how small can layer 2 be at 12-15 edges and stay < 20? | kq3 + `--tail-rc 5.5 --q16 0` with: (b0) `--rc 3.3 --rc2 3.2 --r0 3.3`; (b1) b0 `--Cm 4 --Cv 2 --H2 8 --nbv 2`; (b2) b0 `--Cm 2 --Cv 2 --H2 8 --nbv 2`; (b3) b1 `--b2v-terms tl`; (b4) b1 `--lmax 1 --K3 0`; (b5) b1 at `--rc 3.6 --rc2 3.2 --r0 3.6` |
| **S-C** outer shell | is the range beyond the inner shell mostly l = 0? | kx7 with: (c0) `--nb 8` (control); (c1) `--rc 5.5 --rc2 5.5 --rc-ang 3.6 --r0 3.6 --nb 8 --tail-rc 0`; (c2) c1 `--r0 5.5`; (c3) c1 at `--rc 4.6 --rc2 4.6`; (c4) c1 at `--rc-ang 3.3 --r0 3.3`; (c5) c4 `--lmax 1 --K3 0`. The l >= 1 switch runs from rc-ang - 0.6 to rc-ang: also try `--rc-ang 3.9 --ron-ang 3.4` |
| **S-D** water pairs | do short H-H / O-H cut-offs keep water inside the bar? | kx12 with `--rc-pair`: (d0) `1-1=2.6,1-8=3.6`; (d1) `1-1=3.0,1-8=4.0`; (d2) `1-1=2.6,1-8=3.2`; (d3) d0 at `--rc 5.0 --rc2 5.0 --r0 5.0` |
| **S-E** radial rank | what does rank 1-3 cost at the 17-26 shapes? | kx7, kx9 `--rad-rank 2`; kx9 `--rad-rank 1`; kx9 `--nb 8 --rad-rank 3`; kx4 `--rad-rank 3` |
| **S-F** angular order | is lmax 3 worth its rows at short rc? | kx7 `--lmax 3`; kx9 `--lmax 3`; kx9 `--lmax 3 --k3g 123:8/ppp,233:8/ppq` |
| **S-G** width diets | what do the diets cost under the new bars? | kx7, kx9 with `--C 8 --K2 4 --K3 4 --H 16`; `--H 16` alone; `--C 8 --K2 4` alone |
| **S-H** which 3.9 A shell | which pair type carries rc 3.6 -> 4.2? | no-tail controls: kx7, kx9 `--tail-rc 0`; kx9 `--tail-rc 0 --rc-pair` with all pairs at 3.6 except one left at 4.2: Ti-Ti (`8-8=3.6,8-22=3.6,8-38=3.6,22-38=3.6,38-38=3.6`), O-O, Sr-Sr |
| **S-I** salt | one-layer salt with a short angular shell | sf1's line (`jobs_hs.txt`) `--layer2 none --ron2 0 --rc2 6.5` (control); + `--rc-ang 4.5`; + `--rc-ang 3.8` |

Trainer code needed before a screen: A1 (sender dipole / quadrupole columns); the fold-compatible bound of A2; the
basis flag of E1; r0 > rc (layer 0 on its own list); `--rc-ang` acting on l >= 2 only (outer l <= 1 shell).

---------------------------------------------------------------------------------------------------------------------

## 5. Parked

- **SoftProj-Net (DR1)**: moments (s, v, Q), invariant edge projections through a 16-wide edge MLP, atom MLP. A new
  model class; its cost counts 0.47 wi/edge for an edge MLP with 16 SiLUs and their derivatives. Revisit if A1 fails
  and the metal needs l >= 3 cheaply.
- **Molecular graph for water (DR4)**: O-centred graph, H through smooth OH sums, explicit intramolecular energy
  (~13 O-O neighbours against 38 edges an atom). Water only; A1's sender vectors are its ingredient. After A5.
- **Per-receiver-species shapes (own)**: lmax 1 for Sr (a fifth of the atoms, ~27% of the edges at rc 3.3-3.6), lmax 2
  for Ti and O; tiles are single-species already. At most ~10-15% of the edge work; needs a trainer mask.
- **Two scalar hops in layer 0 (own)**: s2_j = sum_k w(r_jk) f(s_k) reaches rc + 2 r0 with radial sweeps only;
  central-force information only, and scalar sender columns saturate early (l0c 1 -> 3 -> 8: 14.23 -> 11.74 -> 11.68).
- **2D sender tables F(r^2, s_j) (DR3)**: could ride on A1 as a learned nonlinearity on s_j.
- **Metric bond tables (DR4)**: one radial-like channel after the sum; less state than the lmax 1 student.
- **Zero-MLP polynomial bond model (DR3)**: covered by A8's linear residual screen.

---------------------------------------------------------------------------------------------------------------------

## 6. Screened out, with the reason

- **E4 as built (k0b inside the tail-table sweep; round r, 3 Dec)**: B200 +1.1-2.4%, A100 -0.3-1.3% whole step, against
  a projected -0.14 ns. Switch `LOUPT_V16_FUSE0=1` kept for E6; the rest of E4 (k0 on the tail list, u = r^2 tables)
  is not worth building on this evidence.
- **A2, density bound instead of melt data (S-A, round ky, 3 Dec)**: softnorm 1 (and kappa 3) keeps the accuracy (25.67
  vs 25.70 at rc 3.6) but every no-melt student still blows up in the 900 -> 5,000 K ramp (24 / 24 blocks; onsets
  2,230-3,975 K against 1,720-2,130 K for kx7); melt-trained kx10 survives 5 of 6. Melt data stays; no fold-compatible
  bound.
- **Edge-paired binary16 k3 contraction (E5, OPT 8192; round q, 3 Dec)**: slower on both GPUs at every cs4 shape
  (B200 k3 0.77 -> 1.10 ns at lmax 2 rc 3.3, 1.05 -> 1.55 at rc 4.2; A100 2.00 -> 2.56), although the census cut the
  lane-edge from 286.5 to 192.5 SASS on sm_80. The per-atom conversion pass, the dead pad records and the two-edge
  dependency chain cost more than the HFMA2s save. Bench switch `LOUPT_V16_PAIR=1` kept, off by default.
- **Stale bars**: DR1-DR3 argue against 15 / 34 and DR5 against "7.8-14.2"; arguments of the kind "+1 meV/A from a wide
  layer 2" no longer decide anything.
- **Bottom-up speed estimates (DR1, DR3, DR4, DR5)**: source-level counts without SASS. DR1 allowed ~5 non-FP wi/edge
  (measured ~14) and 140 wi/atom (layer 1 alone 345) and put a lmax 2 + K3 + vector-L0 student below the measured
  0.75 ns of the lmax 1 demo. DR5's "audited roofline" is a model output as well.
- **Layer 0 off (DR5's SolidCast, FACTO-STF, HyperSpline)**: measured 10.4 -> 38.4 for one layer and 9.0 -> 13.5-15.9
  for two; HyperSpline without layer 0 fails the 40 bar on SrTiO3. Its 270-300 wi "hidden tax" is real (k0 + k0b =
  0.25-0.40 ns) and is E4's target, not a reason to drop the cheapest accuracy lever.
- **DR5's wide layer 2 (C 64, 278 wi/atom)**: today's layer 2 measures 46 wi/edge + 572 wi/atom at Cm 16 / Cv 4;
  tensor-core layer-2 filters measured slower (k2t +3%, k2bt +58%); 64 sender adjoints an edge have no costed delivery
  path (3 force atomics cost ~3%; water's c0 2, two dDs atomics an edge, added 0.64 ns to k3 on the A100).
- **DR5's pure-SIMT atom stage (HyperSpline)**: 15-24K MACs an atom are 240-750 wi alone.
- **Atom-batched tcgen05 as a rate gain (DR1 idea 4)**: tcgen05 = `mma.sync` rate on the dense GEMM; HMMA is 2-4% of
  the instructions. (E2b is about staging and registers, not rate.)
- **"Splines give nb 12 for free" (DR1)**: knot count is not rank; SplinACE has 2 radial functions at l 1, 1 at l 2.
- **Solid harmonics reproducing today's functions (DR1)**: census 217-236 SASS against 167. (E1 is the other form.)
- **Shuffle reduce-scatter of G (DR3 FS-SHRS)**: ~135 shuffles + adds per 16 edges for what the edge MMA does at 0.5.
- **Monomial backward on `mma.sync`**: censused and rejected by the engine session today.
- **One-pass bilinear layer 2, half lists with atomics, B2-Q, HubNet, per-pair cut-offs on SrTiO3 at ~5 A**: measured
  before; DR1 idea 7 (BondDual) and DR4 idea 4 fall with them.
- **Independent local relaxation (DR4)**: the term vanishes at every inversion-symmetric site whatever K is.
- **Explicit four-body paths, reference-response Hamiltonian (DR4), CountSketch channel mixing (DR3)**: no sparse
  low-rank support in sight; cannot cover melts; width is neither the cost nor the accuracy limit.
- **Spline tables for the nb 4-6 basis (DR1)**: DR5 and our census agree they lose; the table stays for the pair tail.
- **Morton order (DR5)**: measured 9.90 against 9.92. **INT8 Ozaki, FP8 / FP4 (DR5)**: out of scope; DR5 itself rules
  FP8 / FP4 out. **Basis reuse across steps, grid / FFT descriptors (DR5)**: rejected there and here.
- **DR2 section 3 and DR5 tables at 36-80 neighbours**: not our shapes (12-22 edges).
- **The moment tensor model and P1's two headline changes**: nothing to adopt. Radial functions evaluated once per
  neighbour and forces from a second pass without a stored Jacobian are how k1 / k3 already work (phi once per edge,
  geometry recomputed in k3). As a model MTP sits far off our front: on its four-component bcc alloy P1 measures
  56 / 67 / 121 / 790 / 2,820 ns per atom-step at levels 4 / 8 / 16 / 24 / 28 (H200, 128K atoms, FP64, full loop; 49-76
  in FP32 up to level 16) for force-vector errors of 0.72 / 0.51 / 0.27 / 0.21 / 0.20 eV/A against DFT, with the same
  diminishing returns as our lmax and triples ladder (level 24 -> 28: -4% error for 3.6x the cost). Level-16 Al and Mo
  cost 100-250 ns. Our students run at 0.75-3.7 ns (kernels only): P1 is a literature point for the manuscript, and it
  confirms DR5's quoted 250 ns for MTP-GPU on Al.
- DR3's Part 2 was not received. Citations and hardware latencies in DR5 were not verified, except the one above.

## Executed & Verified (4 Dec 2026 — `LOUPT_WS` V8, Modal `round ws8`)

- **Idea 2 (Learned charges & dipoles `B2-P`, `--layer2 P`)**: Built in trainer + single-pass zero-atomic LPA=8 spline kernel (`k_ws_b2p_lpa8`). Huge accuracy gain (`s9n11` `9.79 / 6.96` @ `3.213 B200 / 7.408 A100`, Water `s8n26_w` `31.80 / 31.92` @ `4.254 B200 / 9.377 A100`).
- **Idea 4 (Two-radius Layer 0, `--r0-short`)**: Folded into L0 spline tables at ZERO runtime cost; combined with `Sp=S, C0=1 + --l0-dir 1` to deliver `-1.0 meV/A` across L=1 and L=2 models (`s8n19` 18.17, `s8n22` 12.13, `s9n11` 9.79, `s9n12` 10.29).
- **E1 (`--basis-r2 1`, zero-`rsqrtf` solid harmonics + `s=(r/rc)^2`)**: Verified by float64 `--gradcheck`; wins on SrTiO3 (cuts `s8n01_r2` to `0.905 ns` B200 & `3.7x` cleaner FP16 parity on `s8n08_r2`), hurts Water on 4/4 head-to-head runs (keep `--basis-r2 0 --warp 2.0` on Water).
- **Full-width `2L L=2` (`C=16, H=32`) Tensor-Core engine (`TWO_L` + `STAGE_DG`)**: Verified (`s9n12` `10.29 / 7.40` @ `2.875 B200 / 6.595 A100`, `s9n02` `11.89 / 8.65` @ `2.641 B200 / 5.588 A100`, Water `s9n07_w` `32.48 / 32.62` @ `4.425 B200 / 9.148 A100`).
- **Engine V9b (Modal `round ws9`, 4 Dec 2026)**:
  - Fixed `k_ws_k0b_lpa8_f16<C0=1>` `sm_80` occupancy (`REG:76 -> 39–46`, `1.47–1.56x` faster `k0b` on A100); staged `gi_c0`/`gi_sp` in `sGi[36][128]` inside `k_ws_l1_bwd_l2` (`REG:168–176 -> 70–96, STACK:0`, `1.43–1.54x` faster `l1b` on B200); single-`uint4` FP16 sender gather (`d_b2p16`) + `!HAS_SW` + `NI=128` in `k_ws_b2p_lpa8` (`1.19–1.26x` faster `b2p`).
  - **Verified `ws9` breakthroughs**: `s8n13_r2` (`13.65 @ 2.202 B200 / 4.787 A100`, NEW `< 5 ns` A100!), `s9n23_r2` (`8.99 @ 2.741 B200 / 5.946 A100`), `s9n21_r2` (`8.57 @ 2.981 B200 / 6.504 A100`), `s9n22_r2` (`8.17 @ 3.099 B200 / 6.746 A100`), Water `s9n10_w` (`32.58 @ 3.469 B200 / 7.718 A100`), `s9n25_w` (`31.18 @ 3.709 B200 / 8.177 A100`), `s9n13_w` (`30.73 @ 3.970 B200 / 8.738 A100`).
- **Engine V10b (Modal `round ws10`, 4 Dec 2026)**:
  - Reg-acc `SP>0` Phase-1 + `PACK12` in `k_ws_l1_fwd_tc_l2` (`1.28–1.59x` faster `l1f`); `sDr2` + deferred `da2` in `k_ws_l1_dG_tc_l2` (`1.16–1.33x` faster `l1dg`); fused `uint4 sK0p` in `k_ws_k0b_lpa8_f16<C0=1,DIR=1>` (`1.10–1.13x` faster `k0b`); restored `H2=8` `8 blk/SM` + `sD` staging in `k_ws_a3_fwd` (`1.17–1.18x` faster `a3f`); arch-aware `USE_HFMA2` (`warp==0 && cc>=10`); fused `Eg_out` in `k_ws_tail_lpa8`; fixed `--nb2 8` `B2-P` spline truncation bug (`loupt.cu:3511`).
  - **Verified `ws10` breakthroughs**: SrTiO3 `s8n01` `35.71 @ 0.906/1.845`, `s10n05` `35.32 @ 0.983/1.970`, `s10n06` `32.10 @ 1.063/2.154`, `s10n08` `18.86 @ 1.594/3.360` (`<20` record!), `s9n02` `11.89 @ 2.119/4.534`, `s9n19` `10.97/7.80 @ 2.230/4.883` (`<=5 ns` A100 record!), `s9n23` `8.99 @ 2.391/5.238`, `s9n22` `8.17 @ 2.707/5.947`; Water `s10n13_w` `31.84 @ 3.018/6.554` (`<34` record!), `s10n02_w` `29.62 @ 3.495/7.617` (`<30` record!, `-1.11 meV/A` for `0.000 ns` via `--l0 6 --nb2 8 --tail-k 12`!).
- **Engine V11b (Modal `round ws11`, 4 Dec 2026)**:
  - FP16 SoA `k_ws_b2p_lpa8_f16` + `FUSE_TAIL` (`b2p` **`1.25x` faster on B200** `0.778 -> 0.623 ns`, **`1.17x` on A100** `1.548 -> 1.324 ns`, `+0.014 meV/A` parity delta); vectorized `float4`/FFMA2 `k_ws_a3_fwd` (`H2=16` `a3f` `-0.054 to -0.099 ns` on B200, cutting `H2=16` overhead `2.6x` to `+0.032 ns`); A100 `do_fuse_dg C==8` fix (`s10n09` `-0.200 ns`, `s8n04` `-0.158 ns`).
  - **Verified `ws11` breakthroughs**: Water `<34` breaks 3.0 ns B200 (`s10n13_w` `31.84 @ 2.789 / 6.468`, `s10n17_w` `r0=4.5` `31.85 @ 2.800 / 6.478`, `s10n15_w` `30.36 @ 3.060`, `s10n02_w` `29.62 @ 3.259 / 7.590`); SrTiO3 `s10n19_r2` **`7.65 / 5.37 @ 2.690 / 6.216`** (`1.54x` faster than `2L40`), `s10n11_r2` `8.18 @ 2.601`, `s10n20_r2` `8.64 @ 2.377`, `s10n10_r2` `10.53 @ 2.222`, `s10n01_r2` `9.50 @ 2.453`.
  - **Screened out in `s11n`**: SrTiO3 `r0=6.5` (`s11n06_r2` `7.79` vs `7.65` at `r0=5.5`); SrTiO3 `L=2 NO-L0` (`s11n03/04/05/24`: `17.82–28.55` dominated by `r0=4.0–4.5`); Water `rc2=4.5` (`s11n08_w` `34.78`, just over `34.0` bar).
- **Engine V12c (Modal `round ws12`, 4 Dec 2026)**:
  - FP16x2 `sW3_h` + `__hfma2` MLP2 in `k_ws_a3_fwd` (`LOUPT_WS_A3H2=1` -> `REG:72 7 blk/SM` on both GPUs, **`-0.050 to -0.067 ns` B200 / `-0.102 to -0.156 ns` A100**); arch-gated `STAGE_SPI` in `k_ws_l1_bwd_l2` (`-0.056 to -0.136 ns` A100); `q1` zero-smem `k_ws_b2p_lpa8_f16` (`0.330 / 0.747 ns` vs `0.614 / 1.306 ns` `q2d1`!) + `float4 sI4` (`-0.009 / -0.018 ns`); `TC_DIET=1` beats scalar diet `-0.345 ns` B200 / `-0.296 ns` A100; V12-8 branchless SoA `k0b` won `-0.018 to -0.027 ns` A100 but regressed `+0.009 to +0.016 ns` B200 (arch-gate to `sm_80` in V13); `WS_K0_MINB=4` on `sm_80` regressed `HAS_DIR=1` `k0` `+0.10–0.21 ns` A100 (restore `6` in V13!).
  - **Verified `ws12` breakthroughs**: SrTiO3 `s10n05` `35.32 @ 0.945 / 1.856`, `s10n06` `32.11 @ 1.020 / 2.029`, `s10n08` `18.86 @ 1.549 / 3.374`, `s11n07` `11.47 @ 2.123 / 4.702`, `s10n10` **`10.53 / 7.40 @ 2.201 / 4.922`** (NEW `<= 5.0 ns` A100 record!), `s10n19` `7.65 @ 2.675 / 6.106`; Water `s11n20_w` (**NO-dir**) **`31.30 / 31.30 (close 75.20) @ 2.623 / 6.063`** (beats `--l0-dir 1` on both accuracy AND speed!), `s11n10_w` (`q1`) `32.92 @ 2.751 / 6.602`, `s11n09_w` (`rc2=5.0`) `32.49 @ 2.793 / 6.551`, `s11n11_w` (`DIET`) `32.87 @ 2.965 / 6.901`.
  - **Fresh free-training breakthroughs queued for `ws13`**: **`s12b06_w`** (`1L B2-P NO-L0 rc1=4.2 + FUSE_TAIL`: **`33.26 / 33.33 meV/A`**, poised to smash `<= 5.0 ns` A100 & `~2.17 ns` B200 Water!) and **`s12b09_r2`** (`4.0/3.8`: **`7.44 / 5.21 meV/A`**, new all-time SrTiO3 accuracy record beating `2L40` `7.53` at `~2.88 ns` B200!).
- **Next high-leverage leads (Engine V13 + `s13n` untested architectures)**:
  1. **Engine V13**:
     - Restore `WS_K0_MINB = 6` on `sm_80` (`-0.10 to -0.21 ns` A100!), arch-gate V12-8 `k0b` to `sm_80` only (`-0.010 to -0.016 ns` B200!), default `tc_diet = b2p ? 1 : 0`.
     - Add **`Cm=2, Cv=0` (`q2d0`)** & **`Cm=4, Cv=0` (`q4d0`)** support in `k_ws_b2p_lpa8_f16` (1 `uint4` LDS.128, zero dipoles, `8 blk/SM`) for `s13n01..04/16`.
     - Optimize **`k_ws_a3_bwd`** (28% of `s10n06_r2` B200 `1.020 ns`, 39% of A100!) to push **`s10n06_r2` (`32.11`) UNDER `1.000 ns` B200**!
     - Optimize **`k_ws_l1_bwd_l2`** `phi`-only `__hfma2` for Water (`l1b = 0.58–0.91 ns` B200).
  2. **Untested `s13n` architectures (queued on 4 free workstations)**:
     - Water: `q2d0`/`q4d0` charge-only + `NO-dir`, `Sp=2 C0=2 NO-dir` (16-col 1-tile TC L0!), `NO-L0 rc1=4.4/4.6` & `NO-L0 rc1=4.2 rc2=5.0` & `NO-L0 rc1=4.2 DIET` & `NO-L0 rc1=4.4 q2d0`.
     - SrTiO3: `2L L=1 NO-L0 t42` (`3.905 Å` shell!), `2L L=1 NO-L0 C=16 H=32`, `2L L=1 diet dir r0=4.0` (`<1.45 ns` `<20`!), `H2=32` on `3.8/3.6` & `4.0/3.8`, `lmax=3 2L B2-V` (`<6.5 meV/A`!).

- **Engine V13 (`6f75c9d`) + V14b (Modal `round ws13`/`ws14`, 4 Dec 2026)**:
  - V14-1 `VAR_CM` unified `Cm in {1,2,4}, Cv==0` (`381 s -> 140-155 s` build, recovered `ws13` I-cache regression); V14-2 `PACK8 + !HAS_HI` halved dead `NO-L0` Water MMAs (`s12b06_w` `l1f 0.700 -> 0.519 ns`, `1.35x` faster!); V14-4 arch-calibrated `use_hfma2 = (C0 == 0 && cc >= 8) || (warp == 0 && cc >= 10)` + `8 blk/SM` (`REG=64`) on `sm_100 C0==0 l1b`.
  - **Verified `ws14` breakthroughs**: Water `< 34` breaks `2.0 ns` B200 (`s12b06_w` `33.26 @ 1.998 ns B200 / 4.287 ns A100-PCIe`); SrTiO3 `s12b09_r2` `7.44 @ 2.878 ns`, `s12b12_r2` `8.16 @ 2.460 / 5.739 ns`, `s12b11_r2` `9.21 @ 2.288 ns`, `s12b10_r2` `9.76 @ 2.243 / 5.155 ns`, `s10n08_r2` `18.86 @ 1.519 / 3.333 ns`, `s13n08_r2` `29.93 @ 1.188 ns`, `s12b14_r2` `30.30 @ 1.048 ns`.
  - **Screened out in `s13n`**: Water `q2d0`/`q4d0` without dipoles (`s13n01..04`: `35.47–38.40` vs `31.30` with `Cv=1` -> dipoles are worth `-4.17 meV/A` on Water!).
  - **Next (Architecture Pivot)**: (1) **Schur-Polar / QMP-2H** induced-field quadratic/nonlinear readout on `B2-P` fields (`phi_i`, `E_i`) to capture $j_1\text{-}i\text{-}j_2$ polarization/cooperativity out to 5.5 A; (2) **A1 Quadrupole sender columns** (`--l0-quad 1`, `Q_j : Y_2(u_e)` — nonzero on ideal cubic SrTiO3 O bridges and encodes Water H-O-H molecular plane!) + **A1 Form (b) Vector Sender Columns** (`--l0-vec`, CG recoupling) + **Nonlinear L0** (`--l0-mlp`); (3) **A7 Lebedev 3-body/4-body contractions** if (1)-(2) leave headroom.

## Executed & New Ideas (4 Dec 2026 — Architecture Pivot `s15n` & SpeedForce QK Gate)

- **Four brand-new architectures built, float64-gradchecked (16/16 PASS), and screened (`s15n`)**:
  1. **Schur-Polar / QMP-2H (`--layer2 R`, `b648db1`)**: Massive Pareto breakthrough on BOTH systems!
     - Water `s15n01_w` (`NO-L0 rc1=4.2 + B2-R Cm=2 Cv=1 H2=16`): **`31.16 / 31.21 meV/A` (`close 80.25`)** — **`-2.0 meV/A` better than `B2-P` `s13n13_w` (`33.18`)** with ZERO Layer 0!
     - SrTiO3 `s15n21_r2` (`L=1 diet C=8 H=16 NO-L0 rc1=3.6 + B2-R rc2=5.5`): **`18.03 / 13.48 meV/A`** — breaks `< 20` ideal bar with **`L=1` AND ZERO Layer 0** (beats `s10n08` `18.86` which needed Layer 0 + dir)!
     - SrTiO3 `s15n11_r2` (`L=2 full NO-L0 rc1=3.6 + B2-R rc2=5.5`): **`11.05 / 8.04 meV/A`** (`-17.53 meV/A` over `B2-P` `s11n24` `28.58` with ZERO Layer 0!).
  2. **A1 Quadrupole Sender Columns (`--l0-quad 1`, `352efea`)** & **A1 Form (b) Vector Sender Columns (`--l0-vec`, `502074b`)**:
     - SrTiO3 `s15n19_r2` (**PURE 1-LAYER** `--layer2 none`, `L=2 rc1=3.6 r0=4.5 + --l0-vec 1 --l0-quad 1`): **`18.21 / 14.27 meV/A`** — first pure 1-layer `rc1=3.6` model to break `< 20 meV/A` (`-7.49 meV/A` over `kx7` `25.70`)!
  3. **Nonlinear Equivariant Layer-0 MLP (`--l0-mlp H0 --l0-mlp-c C0nl --l0-dip 2`, `824ad04`)**: includes $Q_s : Q_{s'}$ 3-body quadrupole invariants; screening in `s15n`.
  4. **Minimal B2-V (`--b2v-terms tl --Cv 1`)**: `s14n13_r2` (`37.43 / 29.44`, `< 40` with 4x less L2 vector work), `s14n10_r2` (`18.69`, beats `s10n08` with 2x less L2 vector work), `s14n12_r2` (`10.44 / 7.39`, beats `s10n10` with 4x less L2 vector work!).
- **NEW IDEA (4 Dec, from SpeedForce analysis) — Environment-Dependent Q·K Edge Gate (`--edge-gate qk`) on Layer 2 (`B2-R` and `B2-V`)**:
  - **Mechanism**: Project each atom's Layer-1 state `Hh_i` once per atom into low-rank queries $Q_i \in \mathbb{R}^{H_g \times d_k}$ and keys $K_i \in \mathbb{R}^{H_g \times d_k}$ (e.g., `H_g = Cm` or `4` heads, `d_k = 4`, ~16 FMAs + 4 sigmoids/edge). Multiply each Layer-2 edge message by a Tersoff/bond-order gate $g_{ij,h} = \sigma\!\big((Q_{i,h} \cdot K_{j,h}) / \sqrt{d_k}\big)$ (or symmetric $Q_i \cdot Q_j$ / asymmetric $Q_i \cdot K_j$).
  - **Why it fits `LOUPT_WS` with ZERO atomics**: Unlike SpeedForce's scatter concern, our `LOUPT_WS` Layer-2 backward (`B2-R` Pass 2 and `B2-V` `a3_bwd`) **already visits every edge $(i, j)$ symmetrically from both endpoints**! So backpropagating $\partial E / \partial K_i$ from $j \leftarrow i$ adds **zero atomics and zero extra kernel launches** — just `d_k` extra halfs packed alongside `send`/`rbar`!
  - **Inter-hop vector Gram invariants (Point 3)**: Note that `B2-R` (`o.var == 7`) ALREADY computes all cross-channel vector inner products $p_a \cdot E_b$ and $E_a \cdot E_b$ (and Layer 1 already computes rank-`K2` bilinear vector dots $P_1 \cdot Q_1$). Adding sender self-Gram $p_a \cdot p_b$ to `B2-R` or cross-channel $d_{1,a} \cdot d_{1,b}$ to `B2-V` is zero engine cost and easy to test alongside `--edge-gate qk`.
  - **First step**: Implement `--edge-gate qk` (`--qk-dim 4`) on `B2-R` (highest synergy + cheapest engine path!) and/or `B2-V`, float64-gradcheck, and screen on Water (`s15n01_w` / `s15n02_w`) and SrTiO3 (`s15n21_r2` / `s15n11_r2` / `s10n08_r2`) at matched parameter count before engine work.
- **SrTiO3 Stability Finding (4 Dec, `s10n08` 600 K MD replay on `coraline`)**:
  - Force blowup traced to an attractive well in Layer-1 degree-1 (`C1_1 / Wp_1`) for untrained short **Sr–Sr pairs (`r = 2.92–3.11 A`)** below `train.xyz`'s minimum Sr–Sr distance (`3.24 A`; `train_hot.xyz` reaches `3.125 A`, still above `2.92 A`). Not an engine issue; ZBL/tail/L0 not involved.
  - **Mitigations to track**: (1) Verify minimum pair distances in `train_melt.xyz` and include compressed/melt frames for MD finalists (while keeping `train.xyz` apples-to-apples for architecture Pareto screening); (2) Optional **per-pair-species short-range repulsive prior** (or inner radial damping below each pair's training `r_min`) so untrained short pairs like Sr–Sr repel smoothly without requiring a full melt tax on the equilibrium accuracy!

- **Modal `round ws15` + 7-way `LOUPT_WS_SPLIT` (4 Dec 2026 — verified B200 & A100-SXM4-40GB, `<= 0.12%` / `0.31%` drift)**:
  - **Wins**: `A3 TL_ONLY + Cv=1` sets new verified Pareto points: `s14n13_r2` (`37.43 @ 0.920 ns` B200, fastest `< 40`), `s14n12_r2` (`10.44 / 7.39 @ 2.140 / 5.006 ns`), `s14n11_r2` (`10.23 / 7.22 @ 2.167 / 5.061 ns`).
  - **Fresh free-training breakthroughs (`s15n`)**:
    - **`s15n17_r2`** (`L=2 full + --l0-vec 1 + B2-V tl`, `3.5/3.3/4.0`): **`8.42 / 5.76 meV/A`** (`-1.81 meV/A` vs `s14n11` at exact same tiny cutoffs!).
    - **`s15n20_r2`** (**PURE 1L `L=1`**, `C=8 H=16`, `1,456` params, `rc1=3.6 r0=4.5 + --l0-vec 1 --l0-quad 1`): **`25.78 / 20.28 meV/A`** (`-10.06 meV/A` over `kx5` `35.84`, matching `L=2` triples `kx7` `25.70` with `L=1`!).
    - **`s15n30_w`** (`--l0-mlp 16` Water `rc1=3.3 r0=3.3 B2-P`): `34.96` vs `s14n02_w` `35.72` (`-0.76 meV/A`, 5x weaker than `--l0-vec 1` `s15n05_w` `31.80` (`-3.92`) and `B2-R` `s15n25_w` `31.48` (`-4.24`) -> equivariant geometric messages beat scalar L0 MLP 5:1!).
  - **Immediate V16 Engine Priorities (2 massive wins directly unlocked by `ws15` profiling)**:
    1. **V16-A (`--l0-vec 1` zero-atomic in `LOUPT_WS`)**: Commutes linear CG recoupling inside the short `e1` edge loop (`16` halfs/atom `L=1`, `48` halfs/atom `L=2`), reuses existing `0.256 ns` `k0`/`k0b` (ZERO quad `k0b` tax!), unlocks `s15n17_r2` (`8.42 / 5.76` at `~2.3 ns` B200!!), `s15n18_r2` (`6.50 / 4.49` all-time SrTiO3 record!), `s15n20_r2` (`25.78` pure 1L `L=1`), `s15n19_r2` (`18.21` pure 1L `L=2`), and `s15n05_w` (`31.80` Water)!
    2. **V16-B2 (`B2-R` split coalesced 1-thread/atom, committed `bf2c0dc`)**: Split `k_ws_b2r_gather_f16` (`REG 29-40, STACK 0, 8 blk/SM`) + 1-thread/atom `k_ws_b2r_atom_f16` (`STACK 0`, zero warp shuffles); `-11.3%` to `-23.0%` faster `a3f` across all 5 variants on 5060 Ti, 8/8 `compute-sanitizer` clean; unlocks `s15n08_w` (`27.36 / 27.43` all-time Water record!) and `s15n25_w` (`31.48`).

## New Architecture & Development-Speed Plan (4 Dec 2026 — "Layer 0+" + Trainer Speedups)

### A10. "Layer 0+" — Early Cheap Hop (Sweep A Scalar Code + Sweep B Code-Weighted Moments), Then 1 Tensor-Core Layer (No Layer 2)

- **Core thesis**: Layer 2's accuracy gain comes from three things: (1) neighbours' directional summaries, (2) reach to ~5.5 Å, and (3) receiver-side products (which Layer 1's `K3` products already provide for any sender features). A scalar/Cartesian radial sweep costs ~4.5–13 ps/pair (~7–10× cheaper per edge than Layer 2's 46 wi/edge), so sending directional environment summaries *before* Layer 1 instead of *after* it trades Layer 2's cost for two cheap sweeps.
- **Proposed architecture (NO Layer 2)**:
  1. **Sweep A (long scalar basis-table sweep, `r ≤ 5.5 Å`, shared with pair-tail list)**: accumulate `G_i[species, b]` (`B = 4–8` basis values per pair; per-pair cost scales with `B`, not output columns), then compute per-atom code `c_i = MLP(G_i)` with bounded activations (for melt safety).
  2. **Sweep B (code-weighted Cartesian moments, `r ≤ 4.0 Å`, `r²` splines, no `rsqrt`)**:
     - `p_i = Σ R_p(r) c_j u_ij` and (optionally) `Q_i = Σ R_Q(r) c_j (u⊗u − I/3)` — unlike `--l0-vec` / `--l0-quad` (species-weighted), weighting by neighbour code `c_j` turns Sweep B into a **cheap directional second hop** before Layer 1!
     - Per-atom invariants (`|p|²`, `p·Q·p`, `tr Q²`) feed back into `c_i`.
  3. **Layer 1 (`rc1 = 3.3–3.6 Å`, `lmax = 1–2`, tensor cores)**: senders carry `c_j, p_j, Q_j` via `--l0-vec` form (b); `K3` at the receiver supplies neighbour-neighbour products.
  4. **Pair tail as now. No Layer 2.**
- **Trainer-only diagnostics BEFORE any engine work** (float64 `--gradcheck` on every new op):
  1. **Ladder Step 0 (existing flags — zero code!)**: `spn1` (`r0 = 5.5 Å`, 1L `L=2`, `13.95` baseline) + `--l0-vec 1` (+ `--l0-quad 1`) — never screened! Also test `L=1` and shrunk `rc1 = 3.3 Å` (12.7 edges/atom).
  2. **Oracle senders (2 runs)**: freeze a trained 2L student (`s14n12` or `s15n17`, keeping autodiff through it for exact forces) and feed (a) its Layer-1 scalar invariants vs (b) its Layer-2 vector senders as fixed sender columns to a 1L student. Bounds how much scalar codes (Sweep A) vs vector summaries (Sweep B) can close the 1L→2L gap.
  3. **Ladder Step 1–2**: Sweep A low-rank basis-table `G_i[s, b] -> MLP -> c_i` at `B = 4, 8` (verify it keeps `spn1`'s `13.95`); then add Sweep B code-weighted `p_i` (and `Q_i`), testing both `L=2` and `L=1` and `rc1 = 3.3 Å`.
  4. **Alternative carrier**: low-rank shell senders (1, 2, 4 columns) between rank-0 (`24.16`) and full-rank (`11.78`).
  5. **Engine gate before kernel work**: offline instruction census of `k0` at 56 pairs/atom (`r0 = 5.5 Å`) against the tail's ~4.5 ps/pair (~0.25–0.30 ns threshold).
- **Risks**: Melt extrapolation on nonlinear long-range `c_i = MLP(G_i)` (use bounded activations); Water needs `r`-basis (`--basis-r2 0`) and has benefited less from long scalar range; keep compressed sender gather width to 8–16 halfs/atom.

### D2. Development-Cycle & Trainer Speedups (Target: 2–4× Faster Screening Waves)

Measured on workstation cluster (`leto`, `leeloo`, `murphy`, `trillian`, `coraline`): GPUs read 100% util at only 52–57 W / 130 W (0.8–2.3 GB VRAM) with 1 CPU thread at 100%, because SrTiO3 runs 3,000 epochs (2× past saturation) and every layer walks all edges out to `max(rc)` (4.5× wasted edges on Water `rc1=3.3` inside `rc=5.5`!). Ordered cheapest-first:
1. **SrTiO3 screening epochs `3000 -> 1500`** (instant `2×`, or `600–1000` with shortened cosine schedule for first-pass ranking, `1500` for finalists; digest shows 1,500 vs 3,000 is 8.48 vs 8.43 / 7.14 vs 7.17).
2. **`--phase-times` profile** (1,000 epochs, once per model kind: Water `B2-R`, SrTiO3 `2L`, SrTiO3 `1L+l0vec`) to pinpoint the top trainer kernel bottleneck before engineering.
3. **Distance-sorted static frame edges + per-layer `row_end` (`r0`, `rc1`, `rc2`, `tail`)** in trainer prep: sort each atom's row by `r` once at dataset load, remap `rev_edge`, and loop each layer only to its own `row_end` instead of zeroing out-of-range edges (expected `1.5–2.5×` on Water where `rc1=3.3` is 15 edges inside 68.4 at `5.5 Å`; verify with float64 `--gradcheck`).
4. **Concurrency / CUDA Graphs**: 2 concurrent jobs per dedicated GPU (NOT `leto` while shared) or CUDA graph capture of the fixed-shape SrTiO3 step (320 atoms/frame) once `--phase-times` confirms launch overhead share.

### W2. Whole-MD Step Optimization & Benchmarking Policy (4 Dec 2026 — User Directive)

- **Benchmarking policy (effective immediately)**: From now on, optimize and measure **whole MD step time (`ns/atom-step`)** (force kernels + skin edges + integration + position refresh + amortized neighbor-list rebuilds + graph launch), not just static exact-cutoff force calls, because force passes (`0.92–2.0 ns` B200) are now fast enough that non-force MD overhead (`~1.2–2.4 ns` today; `~0.25–0.55 ns` after quick `sm_100` hoist + `p12` 1-pass fixes) dominates or rivals the model itself.
- **Target whole-MD overhead (`0.25–0.55 -> ~0.10–0.15 ns/atom-step` on B200)**, ordered:
  1. **Fused leapfrog integration inside the last zero-atomic backward kernel (`0.065 -> ~0.02 ns`)**: Because `LOUPT_WS` is zero-atomic, each atom's final force is complete inside its own thread in the last backward pass. Fuse leapfrog kick+drift (`v += dt·F/m`, `x_next = x_prev + dt·v`), skin check, `pos_s` float4 conversion, and Langevin Philox noise there, using double-buffered `pos_prev` / `pos_next` swapped each step. Eliminates 1 kernel launch, force read/zero traffic, and `ws_update_pos_s`.
  2. **Two-level neighbor lists (`0.15–0.44 -> ~0.06–0.10 ns`)**:
     - Rare outer bin rebuild (`7.0–7.5 Å` every ~100–200 steps): drop the `54–56%` distance bitonic sort (unneeded by `LOUPT_WS`), use smaller bins with a sphere-trimmed stencil (NOT larger cubic `3×3×3` bins which scan `7,400` vs `4,300 Å³`!).
     - Frequent inner rebuild = pure distance-filter over the outer list (`~0.55–0.75 ns` / 20 steps = `0.03–0.04 ns/step`), building tight **per-layer lists** (`rc1 + 0.2 Å`, `rc2 + 0.3 Å`) when each layer's own skin runs out.
  3. **Per-layer tight skins + early cutoff reject (`r² >= rc1²`)**: Avoids paying `1.32–1.70×` Layer-1 skin edges from a shared `0.5–1.0 Å` skin (drops L1 edge inflation to `~1.17×` at `0.2 Å` skin, and skips radial/harmonic work for skin pairs outside `rc1`).
- **Layer-1 engine levers (census of `LOUPT_WS` `sm_100`/`sm_80` kernels FIRST)**:
  1. Instruction/register/occupancy census of `k_ws_l1_fwd_tc_l2` and `k_ws_l1_bwd_l2` (note `LOUPT_WS` already uses species-sorted edge ranges and atom-major `16×8` MMA tiles!).
  2. Test splitting `LOUPT_WS` L1 edge gather from per-atom TC `G·C1 + nu2/K3 + MLP` if register pressure (`~120 regs`) limits occupancy on B200/A100.
  3. 4-wide `r²` (or rational-warp) radial spline table for `phi_0..3(r) * env(r)` (especially Water `warp=2.0` where `rsqrtf` + warp + Chebyshev + envelope runs every edge).
  4. Shape-specialized compilation (already supported via template specialization / NVRTC in `libloupmd`).

## Executed & Verified Results — Rounds `ws17` / `ws18` / `ws19` (4 Dec 2026)

1. **Whole-MD Engine (`LOUPT_WS` V17 → V18 → V19, `0ce2818`, `fadc117`) — 100% Measured on B200 & Explicit `A100-SXM4-80GB`** (300-step FP64 NVE, `|dE| <= 0.013 meV/at`, 2 opposite-order passes `<= 0.38%` drift; figure: `plans/figs/pareto_3dec_n.png`):
   - **V18-MD + V18-K1 wins** (3-tier neighbor lists, unified `share_l1_a3`, CSR-sourced L1 inner filter, bin-sorted `p_atom`, `PACK40` B2-R `q4d2`, Water `l1rtab_f`, A100 `fuse_dg=0` default for `b2v_tl`):
     - **SrTiO3 B200 (320K atoms, 600K NVE, skin `2.0/0.45/0.25`)**:
       - `s14n13_r2` (`37.43 meV/Å`, 2L `L=1` B2-V TL): **`0.913 ns` exact / `1.237 ns` whole-MD** (`1.84×` faster whole-MD than V16; `0` outer / `0` L2 rebuilds; `integ 0.041`, `reb 0.157`).
       - `s14n12_r2` (`10.44 meV/Å`, 2L `L=2` B2-V TL `3.5/3.3 r0=4.0`): **`2.393 ns` exact / `2.807 ns` whole-MD** (`-0.254 ns` vs V17; `ws19`: `2.460 / 2.879` before `!HAS_DIR` register fix `167 -> 147` regs).
       - `s17n05_r2` (`17.64`, 1L `L=1` C=16 linear `spn1+vec1+quad`): `2.381` exact / **`3.107 ns` whole-MD** (beats 2L B2-R `s15n21` `18.03 @ 3.137`).
       - `s17n15_r2` (`13.49`, 2L `L=2` NO-L0 B2-R DIET): `2.707` exact / **`3.495 ns` whole-MD** (`-0.238 ns` vs V17).
       - `s16n07_r2` (`9.90`, 2L `L=2` B2-V TL `l0vec1`): `3.511` exact / **`4.191 ns` whole-MD** (`-0.384 ns` vs V17).
     - **SrTiO3 Explicit Same-SKU `A100-SXM4-80GB` (`ws19` vs `ws17` same-SKU)**:
       - `s14n13_r2`: **`2.029 ns` exact / `2.653 ns` whole-MD** (**`-0.529 ns`** vs V17 `3.182`!).
       - `s14n12_r2`: **`5.336 ns` exact / `6.245 ns` whole-MD** (**`-0.578 ns`** vs V17 `6.823`!).
       - `s16n07_r2`: **`7.906 ns` exact / `9.331 ns` whole-MD** (**`-0.792 ns`** vs V17 `10.123`!).
     - **Water B200 & `A100-SXM4-80GB` (331,776 atoms, 300K NVE, skin `2.5/0.8/0.35`, `< 34.0 meV/Å` bar)**:
       - `s12b06w` (`33.26`, 1L B2-P `rc4.2`): **`2.126` / `3.621 ns` whole-MD B200** | **`4.628` / `7.520 ns` whole-MD A100-80GB** (`reb_amort = 0.995 ns` B200, `13/43/57` rebuilds).
       - `s16n18w` (`31.90`, 2L B2-R DIET `rc2=4.8`): **`2.831` / `4.577 ns` whole-MD B200** | **`6.106` / `9.784 ns` whole-MD A100-80GB** (`-0.512 ns` vs V17).
       - `s15n08w` (`27.36`, 2L B2-R `C=16 rc1=3.6`): **`3.520` / `5.364 ns` whole-MD B200** | **`7.542` / `11.285 ns` whole-MD A100-80GB** (`-0.326 ns` vs V17).

2. **A10 ("Layer 0+" Sweep A + Sweep B, Pure 1-Layer, ZERO Layer 2) — COMPLETE VERDICT (`s18n`/`s19n` + `ws19`)**:
   - **Accuracy thesis CONFIRMED (world records with ZERO Layer 2!)**:
     - **SrTiO3**: `s18n07` (`1L L=2 C=16 r0=5.5 r0b=4.0 rc1=3.6 nodip c2_v2`) = **`6.92 / 4.90 meV/Å`** (world record!); `s19n12` (`r0b=rc1=3.6 c2_v2`) = **`7.07 / 4.95`**; `s19n11` (`DIET c2_v2`, 4.5k params) = **`8.50 / 6.14`**; `s19n03` (`C=16 c1_v1`) = **`9.34 / 6.63`**; `s18n18` (`DIET c1_v1`) = **`11.00 / 7.90`**; `s18n19` (`DIET rc1=3.3`) = **`11.92 / 8.75`**; `s19n04` (`DIET r0=4.5 rc1=3.3`) = **`14.10 / 10.35`**; `s19n02` (`L=1 C=16`) = **`18.00 / 13.58`**; `s19n01` (`L=1 DIET`) = **`19.75 / 14.91`**; `s19n05` (`L=1 DIET r0=4.0 rc1=3.3`) = **`29.39 / 22.68`**.
     - **Water**: `s19n14w` (`1L L=2 C=16 r0=5.5 r0b=rc1=3.6 nodip c2_v2`, ZERO Layer 2!) = **`30.71 / 31.05 meV/Å` (`close 74.47`)** (beats both 2L B2-R `s16n18w` `31.90` and `s16n16w` `31.27`!); `s19n13w` (`r0b=3.6 rc1=3.3`) = `32.76`; `s19n09w` (`r0b=rc1=3.3`) = `33.39`.
   - **Real-GPU speed verdict (B200 & A100-80GB `ws19`) — Layer 2 (`B2-V TL` / `B2-R`) wins by `1.8–2.4×` at equal accuracy**:
     - Verified zero-atomic V19-A/B (`DG=0` `0.066–0.280 meV/Å`, 11/11 `compute-sanitizer` memcheck+racecheck clean, 0 spills on `sm_100`).
     - Measured B200 exact / whole-MD: `s19n05` (`29.39`) `1.763 / 2.289` (`4.923` A100-80G), `s19n01` (`19.75`) `2.635 / 3.536`, `s19n04` (`14.10`) `3.704 / 4.497`, `s18n18` (`11.00`) `4.264 / 5.211`, `s19n03` (`9.34`) `4.466 / 5.448`, `s19n11` (`8.50`) `6.412 / 7.492`, `s19n12` (`7.07`) `6.793 / 7.873`, `s18n07` (`6.92`) `7.210 / 8.750`; Water `s19n09w` (`33.39`) `7.140 / 9.829`, `s19n14w` (`30.71`) `8.315 / 11.069` (vs 2L `s14n12` `10.44 @ 2.39 / 2.81` and Water 2L `s15n08w` `27.36 @ 3.52 / 5.36`).
     - **Root causes quantified**: (1) `r0=5.5` Sweep A+B (`56–68` pairs/at, `74–103` w/ skin) costs `1.61–1.74 ns` (`k0+k0b`) vs `1.23 ns` total (`k0+a3+k0b`) for `s14n12`'s `r0=4.0 + rc2=3.3` B2-V TL; (2) `--l0-vec 1/2` CG channels inject 12–24 scalar SIMT `Gvx` slots into Layer 1 (`l1f+l1b` jumps `1.34 -> 2.90 ns` for `c1_v1`, `5.14 ns` for `c2_v2`, and `6.61 ns` on Water vs `0.96 ns` for `s15n08w`); (3) skin amplification hits `r0=5.5` + wide L1 much harder (`+0.52..+1.71 ns` skin tax vs `+0.13 ns` on `s14n12`).
     - **Takeaway**: Pure-1L Sweep B pushes the **ultra-accuracy `< 7.1 meV/Å` tip** (`s19n12` `7.07`, `s18n07` `6.92`), while **compact 2L (`B2-V TL` on STO, `NO-L0 B2-R` on Water)** remains the undisputed **whole-MD speed-accuracy Pareto winner**!

3. **High-T `train_melt.xyz` Stability Validation (`600 K → 3000 K` Langevin ramp, `5 × 4 ps = 20,000 steps`, 320 atoms)**:
   - `train.xyz` baselines: `s14n13_old` **2/5 blown** (`2760 K, 2880 K`, `rmin 0.029 Å`), `s18n18_sb` **3/5 blown** (`2340–2940 K`, `rmin 0.056 Å`).
   - `train_melt.xyz` models: `s18n13_melt` (`45.66 / 36.64`) **0/5 blown** (`rmin 1.486 Å`, `max |F| 16.46 eV/Å`), `s19n06_melt` (1L Sweep B DIET, **`14.75 / 11.62 meV/Å`**) **0/5 blown** (`rmin 1.483 Å`, `max |F| 16.93 eV/Å`), `s18n14_melt` (2L B2-R DIET, `17.21 / 13.92`) **0/5 blown** (`rmin 1.504 Å`, `max |F| 15.22 eV/Å`) — **15/15 blocks survived up to 3000 K!**

4. **SpeedForce QK Edge Gate (`--edge-gate qk`, `s18n08..12`)**:
   - **DROPPED**: On `s15n21` (`18.03` baseline), QK gates (`d_k=4`, symmetric/asymmetric/L2) scored `22.74–35.19 meV/Å` — strictly worse accuracy than ungated `B2-R` with extra edge work.

5. **Next Highest-ROI Whole-MD Levers (Directly From `ws19` Anatomy)**:
   - **Water rebuilds (`0.93–1.00 ns` = 28% of `s12b06w` whole-MD!)**: optimize outer/inner bin rebuilds + test wider Water `skin_l1` / fused leapfrog integration (`-0.04 ns`) + skip-check amortizing `Sync`.
   - **SrTiO3 `< 1.0 ns` whole-MD (`s14n13_r2` is at `1.237 ns` whole-MD / `0.913 ns` exact)**: needs `-0.24 ns` across `a3` (`0.554 ns`), `l1f+l1b` (`0.416 ns`), and `integ+reb+sync` (`0.273 ns` -> fused leapfrog inside `l1b` + inner-rebuild reduction + `L1` split/TC census).
   - **Fast `< 10 meV/Å` STO whole-MD**: benchmark existing fast 2L `B2-V TL` champions (`s12b11` `9.21`, `s12b12` `8.16`, `s12b09` `7.44` — currently force-only `2.29–2.88 ns` B200 -> likely `~2.7–3.3 ns` whole-MD!) on whole-MD + train `train_melt.xyz` versions of `s14n12` & `s12b12` for rock-solid 3000K high-T accuracy!


## Executed & Verified Results — Rounds `ws20` / `ws21` / `ws22` / `ws23` / `ws24` (4 Dec 2026)

1. **Whole-MD Engine (`LOUPT_WS` V20 → V24b, commits `3d3ff12`, `f326059`, `48e6c38`, plus arch-optimal V24b) — 100% Measured on NVIDIA B200, Explicit `A100-SXM4-80GB` (400W), and `A100-80GB-PCIe` (300W)** (300-step FP64 NVE, `|dE| <= 0.015 meV/at`, 2 opposite-order passes `<= 0.31%` drift on B200; figure: `plans/figs/pareto_3dec_o.png`):
   - **V20–V21 MD Engine Wins**: Coalesced bin-sorted `k_md_fill_outer` + 1-pass `k_md_filter_multi` + zero-overhead single-branch GPU-resident CUDA Conditional Graph (`WHILE` + `IF(h_reb)` + `IF(h_force)`, eliminating host-sync round trips per step).
   - **V22–V23 Engine Wins (`f326059`, 10/10 `compute-sanitizer` memcheck + racecheck clean, 0 spills)**:
     - **`V22-MD1` + `V23-MD1` (`PART_L2` templated Front-Live / Back-Skin L2 CSR + fine `r_outer/2.0` bins + `bin_pos.w`-packed `k_md_fill_outer`)**: Cut Water L2 skin tax by **`-29 to -40%`** (`-0.55 to -0.87 ns` on A100-80GB!) and fine-bin `outer_reb` by **`-12 to -16%`** (`8.2 -> 6.9 ns` B200, `14.8 -> 13.1 ns` A100-80GB) with **0% overhead on STO/L1/L3**. Overall Water rebuilds dropped **`-45%`** (`0.991 -> 0.545 ns` B200 on `s22n03w`/`s22n40w`)!
     - **`V23-K1` (Arch-optimal split `B2-R`/`B2-P` spline caching)**: `LOUPT_WS_B2RG_LDG=1` on `sm_100+` (`-0.04 ns` B200, `-19.6%` 5060 Ti) / `0` smem on `sm_80` (`-0.16..-0.23 ns` A100-80GB!); `LOUPT_WS_B2RB_LDG=0` & `B2P_LDG=0` smem on `sm_100` (`-0.09..-0.13 ns` B200) / `1` on `sm_80`/`sm_120` (`-0.03 ns` A100).
     - **`V23-K2` (Fused `L=1 l0vec=1` backward, `LOUPT_WS_FUSE_L1V_BWD=1`, `FWD=0`)**: Reuses `sp0_in.w == s0` inside `k_ws_l1_bwd` with `4.6 KB` read-only smem (`0` spills), cutting `l1b` by **`-20–24%`** (`-0.12 ns` B200 / `-0.21 ns` A100 on `s22n16`/`s22n14`/`s22n21`). Fused forward (`FWD=1`) was proven slower (`+0.33 ns` locally from `+8 KB` smem occupancy drop) and kept off by default.
   - **V24 → V24b Forensic Cross-GPU A/B Lessons (`ws24` B200 + `A100-80GB-PCIe` + 5060 Ti)**:
     - **`V24-K1` (`LOUPT_WS_B2R_H2`, `__hfma2` splines in `B2-R`)**: Won **`-2.0 to -2.3%`** (`-0.11 to -0.17 ns`) on A100 (`sm_80`) and **`-6%`** on 5060 Ti (`sm_120`) with `0.420 meV/Å` `DG=0` parity, but regressed `+0.025 ns` on B200 (`sm_100`) -> arch-gated in V24b (`0` on `sm_100`, `1` on `sm_80`/`sm_120`).
     - **`V24-K2` (`L=1` `LOUPT_WS_FUSE_DG`)**: Won `-2.4 to -6.0%` across 7/7 models on 5060 Ti (`sm_120`), but regressed `+0.033 to +0.044 ns` on B200 (`sm_100`) -> arch-gated in V24b (`1` on `sm_120 L=1` & `sm_80 !b2v_tl`, `0` on `sm_100`).
     - **`V24-MD1` (STO `NO-L0` `L1` skin `0.45` vs `0.25 Å`)**: Same-GPU A/B (`s21n20` vs `s21n20sk25`) proved **`0.25 Å` beats `0.45 Å` on BOTH B200 (`-0.047 ns`) and A100 (`-0.097 ns`)** because `3.60 + 0.45 = 4.05 Å` enters the `3.905 Å` STO lattice shell (`1.35×` vs `1.15×` edges). Restored `0.25 Å` default for all STO in V24b.
     - **Water skin optimum**: `2.50 / 0.85 / 0.40` (`4.086` B200 / `8.562` SXM4-80G on `s20n06w`) beat both tighter `2.50 / 0.60 / 0.30` (`+0.066` / `+0.123`) and wider `2.50 / 1.15 / 0.45` (`4.203` / `8.857`).

2. **Wave 3–6 Free Workstation Cluster Architecture Discoveries (`jobs_s20n`–`jobs_s22n`, 44/44 Wave 6 runs complete)**:
   - **Grand Physical Finding — `l0quad` (`--l0-quad 1`) is the `L=1` Secret Sauce (`-3.6 to -6.4 meV/Å` at ZERO `l0vec` cost!)**:
     - Ablation `s22n16` (`L=1 DIET v1q` = `17.05`) vs `s22n22` (`v1`, no quad = `23.44`) proved `l0quad` alone gives **`-6.39 meV/Å`** on `L=1` (`K3=0`).
     - Removing expensive `l0vec` and keeping **`--l0-dir 1 --l0-quad 1` (`+dir+quad`, ZERO `l0vec`)** unlocked a brand-new Pareto family:
       - **`s22n36`** (`L=1 DIET +dir+quad 35/33 r0=4.0`, 1,556 params): **`18.39 / 13.62 meV/Å`** (`-3.70 meV/Å` vs `s20n38` `22.09`!).
       - **`s22n37`** (`L=1 C=16 +dir+quad 35/33 r0=4.0`, 3,396 params): **`15.97 / 11.70 meV/Å`** (`-3.60 meV/Å` vs `s22n12` `19.57`, matching `l0vec` `s22n14` `15.85` without `l0vec`!).
       - **`s22n38`** (`L=1 C=16 +dir+quad 36/34 r0=4.5`): **`15.39 / 11.18 meV/Å`**.
       - **`s22n42`** (`L=2 DIET +dir+quad 35/33 r0=4.0`, 2,324 params): **`13.04 / 9.23 meV/Å`**.
     - Contrast on full **`L=2 C=16` (`K3=8`)**: `s22n43` (`35/33 +dir+quad H2=8` = `10.51`) matched `s14n12` (`10.44`) because `L=2 C=16` already computes full `l=2` quadrupolar harmonics natively in Layer 1! Thus `l0quad` uniquely empowers `L=1` (`K3=0`) and `L=2 DIET` (`K3=4`).
   - **Water Fused-Tail `rc2=4.5/4.8` Revolution (`s20n`–`s22n`)**:
     - Replacing separate `tail_rc=5.5` with fused `tail_rc = rc2 = 4.5–4.8 Å` (`q4d2`, `NO-L0`, `L=2 C=16`) eliminated the 3rd CSR list and cut outer/L2 rebuilds dramatically:
       - **`s22n03w`** (`rc1=3.3 rc2=4.5 FT H2=0`, 4,318 params): **`32.48 / 32.81 meV/Å`** (`-0.78 meV/Å` better than 1L `s12b06w` at nearly equal speed!).
       - **`s22n40w`** (`rc1=3.3 rc2=4.5 FT H2=16`, 4,556 params): **`31.60 / 31.93 meV/Å`** (beats `s16n18w` `31.90` by `-0.30 meV/Å` at `rc2=4.5` speed!).
       - **`s22n02w`** (`rc1=3.3 rc2=4.8 FT H2=0`): **`31.08 / 31.20 meV/Å`**.
       - **`s20n06w`** (`rc1=3.3 rc2=4.8 FT H2=16`): **`30.81 / 31.01 meV/Å`**.
       - **`s20n41w`** (`rc1=3.6 rc2=5.0 FT H2=16`): **`29.30 / 29.52 meV/Å`**.
     - **Screened on Water `L=1`**: `s22n26w`/`s22n27w` (`L=1 NO-L0`) = `40.40`/`38.71`; `s22n28w` (`L=1 C=16 l0v1q`, `30.60`), `s22n30w` (`29.96`), `s22n39w` (`L=1 +dir+quad`, `31.99`) all proved `l0quad` also rescues `L=1` on Water (`-8.4 to -10.4 meV/Å`!), though `L=2 NO-L0` (`s22n40w`/`s22n02w`/`s20n06w`) stays ~6% faster in whole-MD because `L=2` avoids Layer-0 passes and the 3rd CSR list.

3. **Verified `ws23` & `ws24` Whole-MD Pareto Frontier Tables (100% Actual Measured, 2 Opposite-Order Passes)**:
   - **SrTiO3 (320,000 atoms, 300-step 600K NVE, skin `2.00/0.45/0.25`)**:

     | Model | Arch (Params) | Valid / Test F (meV/Å) | B200 Exact / Whole-MD (ns) | A100-80GB Exact / Whole-MD (ns, SKU) | Source |
     | --- | --- | --- | --- | --- | --- |
     | `s21n20` | 2L `L=1` DIET NO-L0 `36/34 H2=8` (1,292) | `38.28 / 30.11` | **`0.850 / 1.136`** | **`1.938 / 2.548`** (`SXM4`) | `ws23` |
     | `s14n13` | 2L `L=1` DIET NO-L0 `36/34 H2=16` | `37.43 / 29.44` | `0.910 / 1.186` | `1.947 / 2.564` (`SXM4`) | `ws23` |
     | `s20n16` | 2L `L=2` DIET NO-L0 `36/34` | `28.06 / 21.85` | **`1.382 / 1.681`** | **`2.899 / 3.550`** (`SXM4`) | `ws23` |
     | `s21n22` | 2L `L=2` DIET NO-L0 `38/36` | `23.71 / 18.29` | **`1.442 / 1.827`** | **`3.034 / 3.861`** (`SXM4`) | `ws23` |
     | `s20n38` | 2L `L=1` DIET dir `35/33 r0=4.0` | `22.09 / 16.92` | **`1.499 / 1.869`** | **`3.181 / 4.029`** (`SXM4`) | `ws23` |
     | `s22n35` | 2L `L=1` DIET `+dir+quad` `33/32` (1,556) | `20.73 / 15.64` | **`1.626 / 2.086`** | `3.736 / 4.796` (`PCIe`) | `ws24` |
     | `s22n12` | 2L `L=1` C=16 dir `36/34 r0=4.0` | `19.57 / 14.59` | `1.830 / 2.267` | **`3.824 / 4.763`** (`SXM4` `<5ns!`) | `ws23` |
     | **`s22n36`** | **2L `L=1` DIET `+dir+quad` `35/33` (1,556)** | **`18.39 / 13.62`** | **`1.729 / 2.165`** | **`3.952 / 4.940`** (`PCIe` `<5ns!`) | `ws24` |
     | `s22n16` | 2L `L=1` DIET `v1q` `35/33` (1,748) | **`17.05 / 12.67`** | **`1.890 / 2.321`** | `4.339 / 5.295` (`SXM4`) | `ws23` |
     | `s21n18` | 2L `L=2` C=16 NO-L0 `42/40` | `17.07 / 12.83` | `1.855 / 2.400` | **`3.880 / 5.089`** (`SXM4`) | `ws23` |
     | **`s22n37`** | **2L `L=1` C=16 `+dir+quad` `35/33` (3,396)** | **`15.97 / 11.70`** | **`2.213 / 2.668`** | **`4.770 / 5.793`** (`PCIe`) | `ws24` |
     | `s22n14` | 2L `L=1` C=16 `v1q` `35/33` (3,780) | `15.85 / 11.51` | `2.241 / 2.678` | `4.949 / 5.895` (`SXM4`) | `ws23` |
     | **`s14n12`** | **2L `L=2` C=16 dir `35/33 r0=4.0`** | **`10.44 / 7.39`** | **`2.362 / 2.744`** | **`5.131 / 6.005`** (`SXM4`) | `ws23/24` |
     | **`s12b12`** | **2L `L=2` C=16 dir `38/36 r0=4.5`** | **`8.16 / 5.71`** | **`2.728 / 3.377`** | **`5.970 / 7.554`** (`SXM4`) | `ws23` |
     | **`s12b09`** | **2L `L=2` C=16 dir `40/38 r0=5.5`** | **`7.44 / 5.21`** | **`3.201 / 3.899`** | **`7.056 / 8.630`** (`SXM4`, `ws21`; `8.960` `PCIe`) | `ws24/21` |
     | `s18n07` | Pure-1L Sweep B `c2_v2` (world record) | **`6.92 / 4.90`** | `7.210 / 8.750` | `16.880 / 20.184` (`SXM4`) | `ws19` |

   - **Water (331,776 atoms, 300-step 300K NVE, skin `2.50/0.85/0.40`, `< 34.0 meV/Å` bar)**:

     | Model | Arch | Valid / Test F (meV/Å) | B200 Exact / Whole-MD (ns) | A100-80GB Exact / Whole-MD (ns, SKU) | Source |
     | --- | --- | --- | --- | --- | --- |
     | `s12b06w` | 1L `B2-P` NO-L0 `rc4.2` | `33.26 / 33.33` | **`2.308 / 3.534`** | **`4.605 / 7.334`** (`SXM4`) | `ws23` |
     | **`s22n03w`** | **2L `B2-R` `C=16` `rc1=3.3 rc2=4.5` FT `H2=0`** | **`32.48 / 32.81`** | **`2.577 / 3.659`** | **`5.432 / 7.735`** (`SXM4`) | `ws23` |
     | **`s22n40w`** | **2L `B2-R` `C=16` `rc1=3.3 rc2=4.5` FT `H2=16`** | **`31.60 / 31.93`** | **`2.738 / 3.825`** | **`5.728 / 8.009`** (`PCIe`) | `ws24` |
     | **`s22n02w`** | **2L `B2-R` `C=16` `rc1=3.3 rc2=4.8` FT `H2=0`** | **`31.08 / 31.20`** | **`2.745 / 3.921`** | **`5.798 / 8.292`** (`SXM4`) | `ws23` |
     | `s20n06w` | 2L `B2-R` `C=16` `rc1=3.3 rc2=4.8` FT `H2=16` | `30.81 / 31.01` | `2.880 / 4.086` | `6.020 / 8.562` (`SXM4`) | `ws23` |
     | `s20n41w` | 2L `B2-R` `C=16` `rc1=3.6 rc2=5.0` FT `H2=16` | **`29.30 / 29.52`** | **`3.187 / 4.467`** | **`6.670 / 9.408`** (`SXM4`) | `ws23` |
     | **`s15n08w`** | **2L `B2-R` `C=16` `rc1=3.6 rc2=5.5` `H2=16`** | **`27.36 / 27.43`** | **`3.567 / 5.017`** | **`7.540 / 10.618`** (`SXM4`) | `ws23` |
     | **`s15n42w`** | **2L `B2-R` `C=16` `l0nodir` `33/45/55` (world rec)** | **`25.90 / 26.15`** | **`4.368 / 6.143`** | **`10.600 / 14.356`** (`PCIe`; `14.373` `SXM4`) | `ws23/24` |

4. **Next Highest-ROI Whole-MD Levers (Directly From `ws23`/`ws24` Anatomy)**:
   - **Push `s21n20` (`38.28`) under `1.00 ns` B200 whole-MD** (currently `1.136 ns`: `0.850` exact + `0.053` skin + `0.040` integ + `0.123` reb + `0.070` graph/sync):
     1. Fuse leapfrog kick+drift+skin-check directly into the end of `NO-L0` `k_ws_l1_bwd` (`-0.040 ns` integ + `-0.025 ns` launch/sync).
     2. Fuse `k_ws_a3_fwd` + `k_ws_a3_bwd` or 2-stage L1 split (`l1f+l1b` = `0.425 ns`, `a3f+a3b` = `0.377 ns`) + `r_l1` inner filter tuning to recover the last `~0.08 ns`.
   - **Push Water `B2-R` (`s22n03w` `3.66 ns`, `s22n40w` `3.83 ns`, `s15n08w` `5.02 ns` B200) further**:
     1. `k_ws_b2r_bwd_f16` (`a3b`) is still **33–38% of total Water force** (`0.84–1.26 ns` B200, `1.90–2.87 ns` A100) at `80 regs / 3 blk/SM` — try 4-lanes/atom (`64` atoms/blk, better L1 neighbor reuse) or FP16x2 dipole-force accumulation to unlock `64 regs / 4 blk/SM` with 0 spills.
     2. Bin-shared `k_md_fill_outer` (load each neighbor bin into `__shared__` once per home bin instead of `4.5×` per atom) to cut Water `out_reb` (`5.67–6.94 -> ~2.5–3.0 ns` B200, saving another `~0.15 ns` B200 / `~0.30 ns` A100 on Water whole-MD!).
   - **High-T `train_melt.xyz` retraining of finalists**: Train `train_melt.xyz` versions of `s22n36` (`18.39`), `s22n37` (`15.97`), `s14n12` (`10.44`), and `s12b12` (`8.16`) for 3000K-safe production MD.


## Executed & Verified Results — `LOUPT_WS` V25 → V33b, Modal `ws25` / `ws27`, Waves 7–15 (5 Dec 2026)

Status at 17:40, 5 Dec: all workstation jobs are finished (queue `jobs_s24n_b.txt`, 150 lines, ends with the 20 Wave 15
`s31n*` jobs; nothing running on `leto`..`coraline`). Figure: `plans/figs/pareto_3dec_p.png` (B200, `ws27`, pass 1).
Source state: V33b engine + trainer with `--l1-gram 1` (V34a attempt reverted, copy in `.tmp_o/v34a_attempt/`).

### 1. Engine changes (V25 → V33b) and what they bought

Measured on the local RTX 5060 Ti (sm_120) unless noted; every version passed `DG=0` parity (< 1.2 meV/A vs the FP32
trainer) and `compute-sanitizer` memcheck (graph on) + racecheck (graph off) before use.

| Version | Change | Effect |
| --- | --- | --- |
| V25 | B2-R species-pair splines (`b2r_sp`), cross bilinears (`b2r_x`), quadrupole `Cq=1` (`PACK40Q`, `q4d2Q1`); `V25-MD1` 8-bin-in-flight outer builder; `V25-MD2b` fused force + Verlet graph (C0 = 0) | Measured on Modal `ws25` (table 3a) |
| V26 | `PACK64Q` (one 64 B line per atom); `V26-K5` SEND32; `V26-K6` p_atom-ordered MD filter; `V26-K7` fused `acc_q`; `V26-MD1` coalesced smem-transpose CSR packer | Local wins, all models |
| V27 | `V27-K1` coalesced `NB=8` FP32 `dG`; `V27-K2` free FP32 reference VRAM | NB=8 Water models fit and run faster |
| V28 | `V28-K1` 2-chunk coalesced AoS `dG_sp_f32` + `MINB=3`; `V28-K2` unit-cell-tiled FP32 reference (`LOUPT_WS_LITE`); `V28-K3` port of Wave 10 `--l2-rv/--l2-rq/--l2-skip` | `s25n01w` 22.06 → 21.16 ns whole-MD (`l1dg` 4.48 → 3.55) |
| V29 | Port of Wave 11 `--l1-eqgate 1` (tensor-core gate GEMM, fwd + bwd) | eqgate models run in `LOUPT_WS` |
| V30–V31 | Port of Wave 12–13 `--b2r-efg 1/2`, `--b2r-t3`, `--b2r-sp 2`; packed layouts `PACK32EFG1`, `PACK40EFG2`, `PACK64EFG2`, `PACK40Q4D1` | EFG / t3 models run in `LOUPT_WS` |
| V32 / V32b | `V32-1` 2-thread-per-atom 16-atom Phase 1 (`HALF_TILE`, sG 19.8 KB → 2.5x occupancy); `DG_I16` NB=8 dG; `V32-3` smem transpose for the eqgate bwd | Local wins on L=2 / NB=8 |
| V33 | `bin_pos`/`peid` spatial outer list | **Reverted**: `pos_s` (5.3 MB) already fits in L2; the indirection cost +0.16 ms fill, +0.04 ms refresh |
| V33b | `V33b-MD` inner filters at 32 lanes/atom, 2x double-fetch, coalesced 128 B smem flushes; `V33-MD2` Verlet fused into `k_ws_tail_lpa8` (`fv=1` for `do_sep_tail` models); `V33-DG1` spill removal in `k_ws_l1_dG_tc_l2` / `k_ws_l1_bwd_l2` | `k_md_filter_multi` 2.64 → 2.25 ms, `filter_to_tmp` 1.20 → 1.00 ms; whole-MD −0.35 to −1.50 ns (5060 Ti) |
| V34a (dropped) | float4 smem `W3` rows and no local memory in `k_ws_b2r_atom_f16`, deduplicated spline loads in `acc_efg`, `H2=32` dispatch | Parity and sanitizer clean, but neutral to slower: `s29n12` +1.15 ns, `s30n07w` +0.54 ns, `s30n02w` −0.17 ns. Reverted |

Profiling findings (V33b, 5060 Ti, nsys + ncu):
- Water: `k_ws_b2r_bwd_f16` is the largest kernel (25–32% of the step), then `l1_fwd_tc_l2`, `b2r_gather`, `l1_dG_tc_l2`.
  `q2d2` (`Cm=2, Cv=2, Ct=2`) costs +4.8 ns in `a3f + a3b` over `pack20 efg1` (`s30n02w` 17.8 vs `s30n01w` 13.0 ns exact).
- `k_ws_b2r_gather_f16`: 63.6% long-scoreboard stall, 0.58 eligible warps/scheduler (latency bound on neighbour loads).
- `k_ws_b2r_atom_f16` (`EXT_RX`, H2=16): 148 regs, 24.8% warps active, 3.6 M local loads — the target of V34a, which
  removed the local memory but did not speed the step up.
- `k_ws_eqgate_bwd`: 86.6% DRAM throughput — bandwidth bound, ~3% of the step.
- ptxas (sm_120, PART 6): 20 of 627 B2-R kernel instances spill 4–36 B — `k_ws_b2r_bwd_f16` `Cq=1` and `Cm=4, Cv=2`
  variants (80 regs) and four `k_ws_b2r_atom_f16` `Cm=4, Cv=2, H2=0` variants (128 regs); not yet fixed.
- Water 3-tier skin `2.50/0.85/0.40` re-confirmed optimal on V33b (22.24 ns on `s29n15w` vs 22.36–22.95 for wider L2/L1).

### 2. Architecture waves (workstations, valid / test F in meV/A)

Waves 7–15 (`s23n`–`s31n`). Highlights only; full table: `.tmp_o/parse_leto.py` over `out/s2[3-9]n*`, `out/s3[01]n*`.

- **Wave 7–9 (`s23n`–`s25n`, B2-R extensions)**: `b2r_sp`/`b2r_x` and `Cq=1` quadrupole messages. Water `s23n12w`
  (`q4d2Q1 55/36`) 25.67; `s25n07w` (NB=8) 22.55; `s25n12w` (`l0dq45`) 21.99. SrTiO3 `s23n23` 8.01, `s24n28` 7.87.
- **Wave 10 (`s26n`, `--l2-rv/--l2-rq/--l2-skip`)**: `s26n09w` 26.39; small gains on SrTiO3 (`s26n13` 8.90).
- **Wave 11 (`s27n`, `--l1-eqgate 1`)**: Water `s27n07w` 23.55, `s27n05w` 26.56; SrTiO3 `s27n12` 12.87, `s27n14` 10.38.
- **Wave 12 (`s28n`, `--b2r-efg 1/2`)**: Water `s28n10w` (NB=8 q4d2Q1) 21.82, `s28n06w` 27.42, `s28n05w` 33.06 at rc 4.2/3.1.
  SrTiO3 `s28n18` 10.50 (L=1 with q4d2).
- **Wave 13 (`s29n`, rv4/rq3/skip + eqgate + NB=8)**: Water record **`s29n04w` NB=8 20.46** (`q4d2Q1 55/36`); `s29n15w`
  (pack20 efg2) 27.24. SrTiO3 record **`s29n12` 6.89** (L=2 C=16 dir, 38/45), `s29n11` 8.31, `s29n18` 12.31.
- **Wave 14 (`s30n`, `--b2r-sp 2`, `--b2r-t3 1`, `pack20 efg1`)**: Water `s30n12w` 22.86, `s30n10w` 24.48, `s30n09w` 25.41,
  `s30n08w` 26.66, `s30n01w` 30.56, `s30n07w` (DIET, 2,682 params) 31.90. SrTiO3 `s30n14` 22.60, `s30n15` 26.73, `s30n13` 30.26.
- **Wave 15 (`s31n`, new `--l1-gram 1`, `--nb2 12`, `--H2 32`)** — `--l1-gram 1` = full symmetric layer-1 Gram matrix
  `P_a . P_b` (a <= b) from K2 projections (half the projection width, K2(K2+1)/2 invariants); FP64 gradcheck passed in
  3 configurations (rel. err. <= 1e-7, rotation |diff| <= 1.4e-12).

  | Pair (same shape, gram off / on) | off | on |
  | --- | --- | --- |
  | SrTiO3 L=1 genQ dq 36/45 (`s31n02` / `s31n01`) | 17.90 | 17.68 |
  | Water pack20 efg1 45 (`s31n12w` / `s31n13w`) | 28.14 | 27.88 |
  | Water DIET pack20 42/31 (`s31n08w` / `s31n09w`) | 33.75 | 33.44 |
  | Water q4d2Q1 NB=8 55/36 (`s31n19w` / `s31n20w`) | 18.76 | 18.60 |

  New records: **Water `s31n20w` 18.60 / 18.74** and `s31n19w` 18.76 (q4d2Q1, NB=8, `H2=32`, `nb2 12`) — first Water models
  under 19; **SrTiO3 `s31n07` 6.39 / 4.37** (L=2 C=16 dir gram8, 38/45), `s31n06` 7.62, `s31n05` 8.49, `s31n04` 10.17.
  Other Water: `s31n16w` 23.71 (gram8 efg2 52/35), `s31n15w` 26.13, `s31n17w` 26.34, `s31n14w` 26.41.
  Verdict: `--l1-gram 1` gives a small, consistent 0.2–0.3 meV/A gain. `H2=32` alone is also small (direct pair
  `s31n18w` H2=16 28.26 vs `s31n12w` H2=32 28.14). The 1.7 meV/A step from `s29n04w` (20.46) to `s31n19w` (18.76) comes
  from the combined change (`b2r-sp 2`, `b2r-t3`, `nb2 12`, `H2=32`). The saved s31n19w checkpoint retains
  `l2_rv=4`, `l2_rq=3`, and `l2_skip=1`. The contributions of the changed options still need individual ablations.
  Wave 15 was absent from the B200/A100 whole-MD measurements below. The later local H2=32 test on the real
  Gram-off s31n19w checkpoint measured 39.19 ns/atom-step and 18.78 meV/Å deployed validation force error
  on the RTX 5060 Ti. [Local protocol and matched control](bond-student/frontier.md)

### 3. Modal whole-MD measurements (300-step FP64 NVE; Water 331,776 atoms skin 2.50/0.85/0.40, SrTiO3 320,000 skin 2.00/0.45/0.25)

**3a. `ws25` (V25 engine, 5 Dec 02:00; B200 + `A100-SXM4-80GB` at 400 W; 2 opposite-order passes, drift <= 0.3%)**

| Model | valid F | B200 exact / whole | A100 exact / whole |
| --- | --- | --- | --- |
| `s21n20` | 38.28 | 0.850 / **1.114** | 1.926 / 2.446 |
| `s24n07` | 35.42 | 0.977 / 1.300 | 2.115 / 2.725 |
| `s23n13` | 29.24 | 1.162 / 1.571 | 2.474 / 3.312 |
| `s20n16` | 28.06 | 1.368 / 1.634 | 2.973 / 3.544 |
| `s22n36` | 18.39 | 1.688 / **2.087** | 3.859 / **4.803** |
| `s23n16` | 17.26 | 2.179 / 2.662 | 4.923 / 6.007 |
| `s23n19` | 15.96 | 2.001 / 2.445 | 4.405 / 5.449 |
| `s23n21` | 10.82 | 3.083 / 3.552 | 6.786 / 8.023 |
| `s14n12` | 10.44 | 2.335 / **2.702** | 5.350 / 6.229 |
| `s23n22` | 9.47 | 3.064 / 3.494 | 6.779 / 7.918 |
| `s12b12` | 8.16 | 2.706 / 3.348 | 6.200 / 7.774 |
| `s23n23` | 8.01 | 3.463 / 4.277 | 7.709 / 9.789 |
| `s12b09` | 7.44 | 3.162 / 3.838 | 7.302 / 8.949 |
| Water `s23n05w` | 33.22 | 2.133 / **3.062** | 4.795 / 7.013 |
| Water `s12b06w` | 33.26 | 2.126 / 3.192 | 4.594 / 7.102 |
| Water `s22n40w` | 31.60 | 2.605 / 3.552 | 5.708 / 7.900 |
| Water `s20n41w` | 29.30 | 3.068 / 4.188 | 6.752 / 9.373 |
| Water `s15n08w` | 27.36 | 3.452 / 4.746 | 7.602 / 10.571 |
| Water `s23n12w` | 25.67 | 5.131 / 6.416 | 12.668 / 15.814 |
| Water `s15n42w` | 25.90 | 4.369 / 6.041 | 10.304 / 13.919 |

**3b. `ws27` (V33b engine, 5 Dec 10:00; B200 + `A100-SXM4-80GB` at 500 W). Pass 1 only**: both runs hit the function
timeout (B200 720 s: 30 of 36 entries; A100 960 s: 31 of 36), so no pass-to-pass drift is available for this round and
the heaviest Water models (`s29n06w8`, `s27n07w`, `s29n04w4/8`; on A100 `s29n04w8`) are missing. FP64 NVE |dE| <= 0.010 meV/at.

| Model | valid F | B200 exact / whole | A100 exact / whole |
| --- | --- | --- | --- |
| `s21n20` | 38.28 | 0.853 / 1.179 | 1.994 / 2.498 |
| `s14n13` | 37.43 | 0.916 / 1.220 | 2.003 / 2.511 |
| `s30n13` | 30.26 | 1.739 / 2.079 | 3.651 / 4.189 |
| `s29n17` | 28.99 | 2.084 / 2.492 | 4.291 / 5.234 |
| `s29n16` | 25.17 | 2.143 / 2.649 | 4.390 / 5.574 |
| `s30n14` | 22.60 | 2.975 / 3.478 | 5.498 / 6.405 |
| `s29n08` | 21.87 | 2.487 / 2.989 | 5.040 / 6.020 |
| `s29n09` | 18.82 | 2.751 / 3.350 | 5.725 / 6.793 |
| `s22n36` | 18.39 | 1.758 / **2.223** | 3.939 / **4.939** |
| `s27n13` | 17.02 | 3.248 / 3.699 | 6.608 / 7.647 |
| `s29n10` | 15.72 | 2.988 / 3.622 | 6.179 / 7.537 |
| `s28n17` | 14.64 | 2.676 / 3.296 | 5.478 / 6.771 |
| `s29n18` | 12.31 | 3.157 / 3.784 | 6.506 / 7.836 |
| `s28n18` | 10.50 | 3.588 / 4.353 | 7.123 / 8.672 |
| `s14n12` | 10.44 | 2.685 / **3.188** | 5.024 / **5.998** |
| `s29n11` | 8.31 | 4.755 / 5.425 | 8.934 / 10.410 |
| `s12b12` | 8.16 | 3.038 / **3.831** | 5.840 / **7.422** |
| `s29n12` | 6.89 | 5.233 / **6.426** | 10.138 / **12.605** |
| Water `s23n05w` | 33.22 | 2.414 / **3.439** | 4.833 / 6.895 |
| Water `s12b06w` | 33.26 | 2.322 / 3.486 | 4.630 / **6.842** |
| Water `s28n05w` | 33.06 | 3.371 / 4.441 | 6.590 / 8.660 |
| Water `s30n07w` | 31.90 | 3.021 / **4.065** | 6.204 / **8.261** |
| Water `s30n05w` | 30.63 | 3.364 / 4.402 | 6.907 / 8.981 |
| Water `s30n01w` | 30.56 | 3.377 / **4.431** | 6.772 / **8.828** |
| Water `s28n09w` | 29.06 | 4.191 / **5.331** | 8.213 / **10.408** |
| Water `s30n02w` | 28.84 | 4.993 / 6.140 | 9.645 / 11.894 |
| Water `s27n08w` | 27.87 | 4.224 / **5.460** | 8.447 / **10.787** |
| Water `s30n11w` | 27.40 | 4.875 / 6.324 | 10.284 / 13.289 |
| Water `s29n15w` | 27.24 | 4.420 / **5.650** | 8.694 / **11.043** |
| Water `s30n08w` | 26.66 | 5.503 / 6.658 | 10.556 / 12.801 |
| Water `s29n06w4` | 25.13 | 5.288 / **6.641** | 10.506 / 13.061 |
| Water `s29n04w4` | 21.92 | — | 13.657 / **16.561** |

**3c. `ws25` → `ws27` on the same checkpoints — B200 got slower, A100 mostly faster**

| Model | B200 whole `ws25` → `ws27` | A100 whole `ws25` → `ws27` |
| --- | --- | --- |
| `s21n20` | 1.114 → 1.179 (+6%) | 2.446 → 2.498 (+2%) |
| `s22n36` | 2.087 → 2.223 (+7%) | 4.803 → 4.939 (+3%) |
| `s14n12` | 2.702 → 3.188 (+18%) | 6.229 → 5.998 (−4%) |
| `s12b12` | 3.348 → 3.831 (+14%) | 7.774 → 7.422 (−5%) |
| Water `s12b06w` | 3.192 → 3.486 (+9%) | 7.102 → 6.842 (−4%) |
| Water `s23n05w` | 3.062 → 3.439 (+12%) | 7.013 → 6.895 (−2%) |

On B200 the regression is in the force kernels (exact `s14n12` 2.335 → 2.685: `l1f` 0.655 → 0.826, `l1dg` 0.378 → 0.538;
`s12b06w` `l1f` 0.616 → 0.729) and in rebuilds (`reb` 0.158 → 0.193 on `s14n12`, 0.634 → 0.694 on `s12b06w`).
**Not yet attributed.** The two rounds also differ in run settings, so this is not a clean A/B: `ws27` used
`LOUPT_WS_LITE=1` and `LOUPT_WS_MD_PART=1` for SrTiO3 (`ws25`: LITE off, PART=2), and the A100 ran at a 500 W limit
(`ws25`: 400 W). The V26–V33 changes were tuned on sm_120; V23/V24 showed several such wins reverse on sm_100.

**Best verified whole-MD points (pick by GPU):**
- B200 SrTiO3: `s21n20` 38.3 @ **1.114** (`ws25`), `s22n36` 18.4 @ **2.087** (`ws25`), `s14n12` 10.4 @ **2.702** (`ws25`),
  `s12b12` 8.2 @ 3.348 (`ws25`), `s12b09` 7.4 @ 3.838 (`ws25`), `s29n12` 6.9 @ 6.426 (`ws27`).
- B200 Water: `s23n05w` 33.2 @ **3.062** (`ws25`), `s22n40w` 31.6 @ 3.552, `s20n41w` 29.3 @ 4.188, `s15n08w` 27.4 @ 4.746,
  `s29n15w` 27.2 @ 5.650 (`ws27`), `s15n42w` 25.9 @ 6.041, `s29n06w4` 25.1 @ 6.641 (`ws27`).
- A100-SXM4-80GB SrTiO3: `s21n20` 2.45 (`ws25`), `s22n36` 18.4 @ **4.80** (`ws25`), `s14n12` 10.4 @ **6.00** (`ws27`),
  `s12b12` 8.2 @ 7.42 (`ws27`).
- A100-SXM4-80GB Water: `s12b06w` 33.3 @ 6.84 (`ws27`), `s30n07w` 31.9 @ 8.26, `s28n09w` 29.1 @ 10.41, `s27n08w` 27.9 @ 10.79,
  `s29n15w` 27.2 @ 11.04, `s29n04w4` 21.9 @ 16.56 (all `ws27`).

Neither target is met yet: no model is < 1 ns whole-MD on B200 (best `s21n20` 1.114 at 38.3), and at < 20 meV/A the
best B200 whole-MD is `s22n36` 2.09 ns.

### 4. Open items (ranked)

1. **Attribute the B200 regression**: rerun `ws25` settings (LITE off, PART=2) on V33b for 4–6 anchors, both passes, then
   bisect V26 → V33b on sm_100 (cheap: B200 runs of ~6 models fit in one 720 s function). Arch-gate any change that loses on sm_100.
2. **Rerun the missing `ws27` entries** (`s29n04w4/8`, `s29n06w8`, `s27n07w`) and pass 2, split into two Modal calls.
3. **Port `--l1-gram 1` to `LOUPT_WS`** for the remaining Gram-on Wave 15 checkpoints. The local study below
   qualified the Gram-off `H2=32` water model on the RTX 5060 Ti. B200 and A100 timing for those weights remains open.
4. `k_ws_b2r_bwd_f16` spills (4–36 B on `Cq=1` / `Cm=4, Cv=2`) and its 25–32% share of the Water step.
5. Melt-data retraining of the finalists (`s22n36`, `s14n12`, `s12b12`, `s29n12`/`s31n07`) for high-T MD stability.

Modal spend for `ws27`: B200 ≈ \$1.59, A100-80GB ≈ \$0.81 (estimates from the ledger `~/.fastmace-modal/modal-ledger.csv`;
the first `ws27` launch at 09:44 died with its WSL shell before reaching Modal and cost nothing).

### 5. Local architecture and frontier study, 5 December

The independent water bond/site model improved on its matched orientation control, reaching 94.11 validation and
92.23 test meV/Å. The existing fast s23n05w student reached 33.21 and 33.22 on those splits. A calibration of its
existing pair table was more effective for stress. On fresh 300 K and 450 K OFF24-medium trajectories the
contact-aware checkpoint gave 0.1112 meV/Å³ stress RMSE against 0.4315 for the original, with force RMSE
34.042 against 34.080 meV/Å. A student with four shared learned radial functions and pair calibration reached
32.403 deployed validation and 32.527 deployed test at 15.29 ns/atom-step on the local RTX 5060 Ti. The recovered
Wave 15 checkpoint measured 18.780 deployed validation at 39.28 ns/atom-step. Fitting its pair energy to the
deployed training forces gave 18.725 validation and 18.767 test at 39.15, while a 16-unit compressed readout gave 19.060 at 38.05.
For SrTiO₃, capping learned cation and O–O distances and extending physical O–O repulsion reduced fresh
hot force error from 10.528 to 0.604 eV/Å and raised matched 5,000 K ramp survival from 0/6 to 6/6 at unchanged cold error.
The archived melt-trained s20n19 also passed 6/6 and reached 0.109 eV/Å on the fresh hot snapshots.
All new GPU work used the local queue. [Architecture and runnable student](bond-student/design.md) ·
[Local frontier results](bond-student/frontier.md) · [Measurements and source hashes](bond-student/measurements.json)

### 6. Compressed angular state, 5 December

The calibrated four-radial water checkpoint can store its eight input densities per angular component and regenerate the 32 learned projections during the force calculation. Exact replay reproduced every deployed validation and test force component. Keeping the leading FP16 input reduced the saved angular state from 512 to 128 bytes/atom. In a five-way matched RTX 5060 Ti block, whole MD fell from **15.217 to 14.041 ns/atom-step**, with deployed force RMSE **32.403 to 32.389** on validation and **32.527 to 32.515 meV/Å** on the archived test. The 12-bit version reached 13.967 ns/atom-step, but its two 10 ps NVE energy changes were 1.32 and 1.62 meV/atom. The independent five-probe water model and sparse atomic dictionary missed matched accuracy. [Architecture, measurements and reproduction](probe-density-student/README.md)

The clean build reduced the two actual GPU allocations from **162.0 to 40.5 MiB** at 331,776 atoms. Its 16-bit whole-MD mean was **14.094 ns/atom-step**, compared with **15.196** for the same checkpoint and **14.902** for s23n05w. [Final timing and allocation records](probe-density-student/results/clean16-timing.json)

---

### 7. Post-Wave-17 Ideas Backlog & Scope Filter, 6 December

- **Scope contract gate:** Only prioritize speed/accuracy ideas that preserve **everything** current Loup-T students already support: general conservative atomistic PES ($E$, exact $F = -\nabla E$, exact virial/stress), all ensembles (NVE, NVT, NPT, relaxation, defects, melting, surfaces), and full atomic dynamics. Always prototype and test new architectures directly in pure CUDA/C++ (never PyTorch).

#### Vetted In-Contract Ideas Queue (Ranked)

1. **`D1` — Teacher locality profile (run first):** Offline teacher evaluations vs cutoff radius (`3.5 / 4.0 / 4.8 / 5.5 Å`) to establish the irreducible locality floor and size `#4` / `P3`.
2. **`FMR-3` (unifying `#4 + U6`) — Banded Multipole Narrowing + Optional Equivariant Relay inside B2-R:**
   - **Part A (Banded channel taper + channel-partitioned split):** Apply a $C^2$ quintic Hermite taper ($1 \to 0$ across $[r_{\text{band}}-0.4, r_{\text{band}}]$, pre-baked into the existing cubic-Hermite LUTs at `0` runtime ops so forces remain continuous $C^1$) to dropped far channels (`Cv[1]`, `Cq`, `dq/t3/efg`, `Cm[2..3]`). Anchor `r_band = rc1` first (`rc1+0.5` / `4.2 Å` as trainer-screen alternatives). Two far candidates (`far-scalar Cm=2..4`, `8–16 B` bwd; vs `far-PACK20 Cm=2, Cv=1, Cq=0`, `20 B` bwd keeping 1 far dipole), composing with `U6` (H-quiet far senders). Because `il2` covers `[0, rc2]`, **channel-partition the two graph launches** rather than filtering an annulus: Launch 1 evaluates *dropped channels only* on `il1` (`<= rc1`), Launch 2 evaluates *narrow `PACK20`/scalar* on `il2` (`<= rc2`, already `<= 64` regs / `0` spills / `>= 4 blk/SM`, simultaneously delivering `U5 Part 1` channel-tiling). Zero neighbor-list changes and zero warp divergence (`-49%` Water bwd bytes; `[E]` `-10–18%` whole-MD from banding alone).
   - **Part B (`D1`-gated) — Equivariant Multipole Relay (`--b2r-iter 2`):** One damped $O(3)$-equivariant far-segment induced-polarization pass $\mathbf{p}^{(1)}_j = \mathbf{p}^{(0)}_j + \alpha_1(s_j)\mathbf{E}^{\text{tot}}_j + \alpha_2(s_j)\mathbf{p}^{(0)}_j$, with $\alpha_{1,2} = \alpha_{\max}\tanh(\text{MLP}(\phi_j, \|\mathbf{E}_j\|^2, \mathbf{p}^{(0)}_j \cdot \mathbf{E}_j))$ ($\alpha$ zero-initialized for fine-tuning from Screen-1 winner; `E_j^tot = E_near + E_far` feeds back into `rbar_near` before the single `near_only_bwd` sweep at zero extra near sweep cost; dynamic LUT-norm / damped-`E` contraction guard keeps spectral radius `< 1` as LUTs train). Honest backward cost: two `il2` sweeps at `PACK20` (`~70–85%` of `1 × PACK64Q`), giving an `11–14 Å` cooperative receptive field.
   - **5-step screen chain (pure CUDA/C++, float64 gradcheck):** Screen `0` (per-species far ablation for `U6`), Screen `1` (banded training on `s22n40w`/`s14n12` at `{rc1, rc1+0.5}`: pass `<= +0.3 meV/Å`, kill `> +0.8`), Screen `2` (zero-init relay fine-tune: pass `>= 0.8 meV/Å` over banded baseline, kill `< 0.3`), Screen `3` (non-vacuous finite-size wraparound test: single-atom/local-cluster perturbation response $|\partial F_i/\partial r_j|$ at `6–14 Å` in `1×1×1` vs `2×2×2` + rattled `2×2×2` snapshots + 10 ps NVE drift gate), Screen `4` (`ptxas` `<= 64` regs / `0` spills / `>= 4 blk/SM` + B200 `ncu` load census before Modal A/B).
3. **`MS1` (Mono-Sweep — #1 fast-tier track behind `D1`):** Budget-first conservative architecture targeting `< 1.0–1.3 ns` B200 whole-MD at `15–20 meV/Å` on STO and `< 2.5 ns` at `< 34 meV/Å` on Water (frontier `<= 10 meV/Å` stays with `B2-R`/`FMR-3`): `<= 24` accumulators/lane (`l <= 1`, `4 × 4 × 2` split across `2` lanes/atom + fields), `0` inner-loop LUT loads (analytic `r^2` polynomials + `l <= 1` harmonics), `<= 64` regs / `>= 8 blk/SM` SIMT `HFMA2` (`5` single-template kernels, zero TC/fragment staging), `L0` at `rcS <= 3.6–4.0 Å` (`L0-bwd` priced over short `rcS`), and one main sweep (`G` + B2-P multipole fields + `--l0-quad` form-(a) scalars + vector Gram head). Tightenings locked before Screen 1: (i) packet size accounting (`16` halfs = `32 B` / `2 × LDG.128`, or drop quadrupole for `16 B` `1 × LDG.128` — screen both); (ii) zero transpose CSR rebuild (`bwd-send` walks undirected `il[i]` with $-\mathbf{r}_{ij}$); (iii) 2-lane channel-partitioned `dG` (`32 B` / `2 × LDG.128` per lane) so 2-edge software prefetch fits `<= 64` regs; (iv) test tightened STO radii `rcS = 3.6–3.8 / rc = 3.6–3.8` alongside `4.0/4.2` to avoid `1.73×` edge inflation vs `s22n36`. Screen 1 (pure CUDA/C++ in `loupt.cu` + gradcheck): pass STO `<= 22`, Water `<= 36`, kill STO `> 28`; Screen 2 (`main-fwd` `<= 64` regs / `0` spills / `>= 24 warps/SM` / `<= 0.5× (l1f+l1b)`); Screen 3 (Modal whole-MD both build orders).
4. **`P3` — Fitted classical pair baseline + residual student:** Fitted damped/shifted-force (Wolf/DSF) pair electrostatics + Buckingham/LJ (`<0.15 ns` pure pair LUT, translationally/rotationally invariant, defect/melt-safe, exact NVE; avoids bare truncated Coulomb and PME k-space cost) plus residual student on $F_{\text{teacher}} - F_{\text{classical}}$. Screen: offline classical fit + residual RMS and residual locality beyond `3.6–4.2 Å`. *(Sub-track `U1-Water` for non-reactive flexible water: analytic intramolecular Morse bond + anharmonic H–O–H angle `<0.05 ns`, freeing radial basis/FP16 LUT dynamic range and enabling exact-H-dynamics `0.5 fs / 2.0 fs` r-RESPA without HMR — explicitly scoped to non-reactive water.)*
5. **`U5 Part 1` — Channel-tiled `b2r_bwd` (`k_ws_b2r_gather_f16`):** Split `q4d2Q1` channels into two low-register passes to break the 80-reg / `sm_80` spill cliff (`28–60 B` spills observed under Track B5 prefetch), hitting B200's 128 MB L2 on pass 2. Exact conservative forces.
6. **`U7 (E6)` — Load-time kernel-variant autotuning:** Micro-benchmark candidate kernel switches at model load (warmup + median, `>= 1.5%` margin over default, cached by `(GPU, arch_hash)`) to replace brittle static `sm_80`/`100`/`120` arch gates. *(Low-priority fast-tier companion behind `D1`+`FMR-3`: **table-free `r^2`-polynomial radials** and **`<= 64`-reg sub-pass splitting** from TSS, tested directly inside existing `LOUPT_WS` bin-sorted CSRs without halo staging.)*
7. **`#7 (STO dt=2 fs)` & `U4` — Exact-NVE timestep & conservative range-split RESPA:** Audit `dt = 2.0 fs` on STO (lightest atom O = 16 amu, no HMR needed, pure 2× `ns/day`); screen outer-shell (`>3.6 Å`) force autocorrelation for exact-NVE `k=2` range-split RESPA (watching 9 fs O–H coupling on Water unless paired with `U6` H-quiet outer charges or `U1-Water`).
8. **`#3 + P5` — Synthetic close-contact augmentation + on-policy DAgger:** Softly weighted (`--regime-weight close`) pair-compressed equilibrium frames + high-disagreement student-MD frames harvested via free checkpoint-zoo committee, teacher-relabeled and fine-tuned to improve melt/tail accuracy at zero runtime cost.
9. **Cheap zero-training diagnostics (idle GPUs only):** `#5` B200 `ncu` stall census on `b2r_gather_f16`, and `#2` checkpoint-zoo force average on `valid.xyz` (low prior `1–3%` under capacity bound, ~2-min check).
10. **`TC-Edge` (`TCE1`) — All-Tensor-Core Edge + Atom Conservative MLIP:** Audit of [loupt_ws.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh#L141-L154) and [loupt_ws_tc.cuh](file:///d:/Margraf/LoupMD-fasttiers/src/train/loupt/loupt_ws_tc.cuh#L73-L80) shows `ws_mma` (`mma.sync.m16n8k16`) is currently restricted to atom-side `O(N)` contractions (`C1_0/C1F/W1`, `eqgate`, `a3_fwd`), while every `O(N·E)` edge sweep (`k0`, `k0b`, `l1_bwd*`, `b2r_gather_f16`, `b2r_bwd_f16` — `50–74%` of heavy runtime) runs 100% on SIMT. **`TCE1`** moves both forward and backward edge sweeps onto Tensor Cores with zero per-edge weights and zero LUTs by tiling neighbors in chunks of `K=16` per atom (`1` warp/atom, `32` lanes = `32` neighbors/iter): geometric basis $A_i$ (`M × 16`, smooth Horner `r²` Chebyshev polynomials × $Y_{\ell m}(\hat{r}_{ij})$) contracts with a `16`-channel FP16 sender packet $B_i$ (`16 × N`, `uint4` 128-bit load: `5s + 2v + 1Q` after `L0` species-batched `mma` mixing) via $G_i = A_i B_i$ (`mma.m16n8k16`), followed by `16`-atom species-sorted `mma` contractions (`Pv, Pq` + $O(3)$ Gram + `HEAD_IN -> 32 -> 1` SiLU MLP). Backward uses exact Tensor-Core GEMMs $\mathrm{d}A_i = \mathrm{d}G_i B_i^T$ (exact $\mathbf{f}_{ij}$ & virial) and $\mathrm{d}B_i = A_i^T \mathrm{d}G_i$. Two tiers: **`TCE1-A`** (`M=16`, `4` radial × `l<=1` SH, targeting `< 7.5 ns` on `sm_89`) and **`TCE1-B`** (`M=32`, `l<=2` `5s + 12p + 15d`, targeting `< 12 ns` on `sm_89` vs `19–40 ns` in `LOUPT_WS` `s32w06/s32w09/s31n20w`). Screen 1 gate (`tce_bench`): `0` stack spills, FP32 FD `< 1e-4`, FP16-MMA parity `< 0.5 meV/Å`, `10 ps` NVE `|dE| < 0.05 meV/at`; Screen 2 (`tce_train`, `Dual<Real>` + `float64` gradcheck): STO `<= 10 / 7 meV/Å` (`TCE1-A / B`) and Water `<= 25 / 19 meV/Å`.
    - **Bottleneck & Roofline Analysis (what actually limits speed):**
      - **Not DRAM bandwidth at 69k–81k atoms:** Working set (`pos_sp`, `S1`, `F`, `col` CSR) is `< 15 MB`, fitting inside L2 (`36 MB` Ada / `40 MB` A100 / `128 MB` B200). Evidence: `RTX 4000 Ada (360 GB/s) -> A100 (1,935 GB/s, 5.4× BW)` speeds `LOUPT_WS s32w05` by only `1.33×` (`6.50 -> 4.87 ns/at`), and `A100 -> B200 (4.1× BW, 7.2× TC)` speeds all 30 `LOUPT_WS` models by a flat `~2.0×`.
      - **`LOUPT_WS` today is limited by:** SIMT instruction issue on `O(N·E)` edge sweeps (`50–74%` of runtime), `64–80`-reg occupancy cliffs, and indirect neighbor gather + L2 `atomicAdd` scatter latency.
      - **`TCE1` roofline (`sm_89`):** Pure Tensor Core math (`~34` `mma.m16n8k16` / atom at `E ≈ 24`, `~140k` FLOPs/atom) is only **`~1.3 ns/atom-step`** on RTX 4000 Ada (`107 TFLOP/s` FP16→FP32) and `< 0.1 ns` on B200 — so TC FLOPs are unlikely to be the bottleneck. The likely real limiters in `TCE1` are:
        1. **Global `atomicAdd` scatter in `k_tce_l1_bwd` (likely #1):** `16` `atomicAdd`s into `dS1[j]` + `3` into `F[j]` = `19` atomics/edge (`~450`/atom at `E=24`, ~`3–6 ns/at` on `sm_89` under L2 atomic contention).
        2. **SIMT edge geometry + `smem`/`h2_pack` staging (`~2–4 ns/at`):** `rsqrtf`, Chebyshev, SH, `edge_dA_to_rij`, `__float2half_rn`, `__syncwarp()`, plus recomputing `A1` in both `l1_fwd` and `l1_bwd`.
        3. **Indirect neighbor gather latency across 4 separate edge sweeps** (`l0_fwd`, `l1_fwd`, `l1_bwd`, `l0_bwd`).
        4. **Whole-MD fixed overhead (`~0.6–2.4 ns/at`):** Neighbor-list build + Velocity-Verlet integration (untouched by force-kernel speedups; addressed instead by `dt = 2 fs` on STO and exact-NVE `k=3` r-RESPA on Water).
    - **Profile-guided `TCE2` follow-ups (choose after inspecting `tce_bench_sm_89` 7-kernel CUDA-graph breakdown):**
      - If `l1_bwd` dominates (`atomicAdd`-bound): **atomic-free gather-only symmetric backward** (compute `dS1[i]` and `F[i]` by gathering from $i$'s own neighbor list with zero `atomicAdd`s) and/or **`16×16` spatial-block union tiling** (cuts `S1[j]` loads up to 16×, reduces atomics in smem, fills `L0` TC width 100%, and optionally puts pairwise $D_{ij}$ on TC).
      - If `l0_fwd`/`l1_fwd`/`l1_bwd` staging dominates (SIMT-bound): hardware **`ldmatrix.sync.aligned.m8n8.x4`** replacing SIMT `h2_pack`, **learned radial basis GEMM (`poly(s) @ W_rad`)**, and **fusing `l1_bwd + l0_bwd`** when `rc0 == rc1` (3 edge sweeps instead of 4).
      - If `head`/`l0_mix` dominates (atom-side SIMT): **TC Gram matrices ($V^T V$, $Q^T Q$) & bilinear layers** (eliminating `lane < 16` half-warp idle).

#### Deferred / Out of Current Contract (Try Later)

- **Ensemble- or scope-restricted (try later on a separate track):** `P1` (forward-only direct-force — breaks NVE, NVT/NPT-only; note RESPA with non-conservative inner force remains non-conservative), `P6` (whole-cell neural Metropolis-Hastings — equilibrium-only and acceptance collapses as $e^{-O(\sqrt{N})}$ at MD scale), `P7` (1-bead CG water — loses atomistic detail), `#7-HMR` (alters H vibrational spectra; equilibrium thermo only), `U1-STO` (lattice-tied FFT dynamical matrix — breaks on defects/melting/anharmonic soft modes).
- **Rejected / physics- or CUDA-blocked:** `#1` (kernel-internal per-receiver L2 gate — $p^{16}$ tile dilution + symmetric sender-backward coupling + NVE jump), `U3` / `P4` (rebuild-time dynamic cutoff/edge truncation — NVE energy jumps + symmetric `max` graph dilution), `U5 Part 2` (forward-stored per-edge radial derivatives — `113 MB/step` / `226 MB` R+W overflows L2), **`CF` (Coarse-Field `3.5 Å` order-3 stencil grid) / `U2`** (cell-axis / egg-box ripple & NPT shear break $O(3)$/translation invariance, order-3 $C^1$ prolonged `E`/`∇E` makes forces $C^{-1}$, `3.5 Å` grid misses `4–7 Å` H-bond shells, and backward spline-derivative scatter + stencil transpose ~3× cost undercount; demoted to a `D1 > 6.5 Å` + sub-grid egg-box ripple gated isotropic continuum/reciprocal variant), **`TSS` explicit smem halo staging + tile-major `uint16` CSRs** (`32` atoms × `1 thread/atom` = `1 warp/block` × `30 KB` smem caps occupancy at `5–7 warps/SM`, `~2.5×` halo reuse loses to L1 cache on already bin-sorted CSRs, exact forces require unpriced Pass `S-bwd` over a `~580`-atom `5.5 Å` halo, and tile-union deduplication bloats inner rebuilds; only table-free `r^2` radials and `<= 64`-reg sub-passes are retained), `P2` (Taylor-skin — $N=69\text{k}$ extreme-value trigger cuts windows to ~4–5 steps, refresh resets inject NVE drift, frozen pair Jacobian misses 3-body L2 cross-couplings), `#8` (model-split MTS — fast residual decorrelation), `#6` permanent random edge dropout (hurts underfitting regime; only curriculum annealing makes sense after `D1`).

---

### 8. Wave 16–17 Results, `ws29` Modal Benchmarks & Post-Wave-17 Execution, 6 December

#### A. Wave 16–17 Training & Verification Summary

- **Water (Wave 16–17):**
  - `s32c01w` (`pack20`, `nb=8`, `rc=4.8`, `sp2+nb2=12`, `4,182` params): `valid_F = 31.979 / test_F = 32.223`, `close_F = 73.747`, `valid_E = 0.375 / test_E = 0.221 meV/atom`.
  - `s32c02w` (`pack20`, `nb=12`, `rc=4.8`, `4,246` params): `31.174 / 31.245`, `close_F = 79.647`, `valid_E = 0.359 / test_E = 0.207`.
  - `s32w01w` (`pack20`, `rc=4.3`, `4,246` params): `35.253 / 35.760`, `close_F = 76.699`.
  - `s32w02w` (`lmax=1`, `pack20`, `efg1`, `rc=4.8`, `6,618` params): `28.252 / 28.492`, `close_F = 89.879`.
  - `s32w07w` (`lmax=2`, `pack20`, `efg2`, `rc=4.8`, `10,276` params): **`25.168 / 25.458`** (`close_F = 75.765`); `s32w14w` (`H2=32` without `eqgate`, `9,266` params): `25.723 / 25.988`.
  - `s32w13w` (`lmax=1`, `q2d2+efg1+gram8`, `rc=4.8`, `8,622` params): `25.535 / 25.670` (`close_F = 78.782`).
  - `s32w12w` (`q2d1Q1`, `rc=5.2/3.5`, `8,684` params): `23.307 / 23.526` (`close_F = 72.136`).
  - `s32w11w` (`q4d2Q1`, `rc=5.5/3.6`, `nb=12`, `10,776` params): `19.276 / 19.302` (`close_F = 79.416`).
  - `s32w10w` (`q4d2Q1+gram8`, `12,312` params): **`19.165 / 19.299`** (`close_F = 77.752`, `valid_E = 0.150 / test_E = 0.122`).
  - `s29n04w` ablations: `s32w03w` (`t3` only): `20.594 / 20.592`; `s32w04w` (`H2=32` only): `20.433 / 20.477`; `s32w08w` (`sp2+nb2=12` only): **`18.991 / 19.019`**.
- **SrTiO₃ (Wave 17, `rad_rank=4, nb=12`):**
  - `s32w16` (`s30n13` base, `lmax=1`, `rc=3.4`, `3,044` params): `29.651 / 23.545` (`valid_E = 0.094`).
  - `s32w05` (`s22n36` base, `lmax=1`, `rc=3.8/3.6`, `l0=6`, `2,559` params): **`17.565 / 13.030`** (`valid_E = 0.101 / test_E = 0.068`).
  - `s32w15` (`s31n05` base, `lmax=1`, `rc=4.0/3.5`, `8,996` params): **`8.855 / 6.231`** (`valid_E = 0.049 / test_E = 0.025`).
  - `s32w06` (`s12b12` base, `lmax=2`, `rc=4.5/3.8`, `6,850` params): **`8.154 / 5.721`** (`valid_E = 0.040 / test_E = 0.020`).
  - `s32w17` (`s31n06` base, `lmax=2`, `rc=4.0/3.5`, `13,050` params): **`7.732 / 5.361`** (`valid_E = 0.031 / test_E = 0.017`, `valid_S = 0.047 / test_S = 0.037`).
  - `s32w09` (`s31n07` base, `lmax=2`, `rc=4.5/3.8`, `13,050` params): **`6.757 / 4.611`** (`valid_E = 0.055 / test_E = 0.017`).
- **`fresh-75031.xyz` close-contact holdout & 10 ps NVE / `compute-sanitizer` verification:**
  - Physical O–O repulsion cap (`-oo`, `w=0.1`) drops `fresh-75031.xyz` catastrophic explosion: `s32w16` `10,175,475 -> 1,195.40 meV/A` (`E: 34,295.8 -> 14.415 meV/at`), `s32w15` `4,002,735 -> 589.93 meV/A` (`E: 5.681`), `s32w17` `3.046e14 -> 61,252.5 meV/A`.
  - **`DG=1` vs `DG=2` precision rule:** `lmax=1` students MUST run `DG=1` for tight NVE conservation (`s32w02w`: `dE = +0.060` at `DG=1` vs `+0.365 meV/at` at `DG=2`; `s31n05`: `-0.0064` vs `+0.0859`; `s32w05`: `-0.0107` vs `+0.0185`; `s32w15`: `-0.0023` vs `+0.0014`). `lmax=2` models run clean at `DG=2` (`s31n07`: `-0.0077`, `s32w09`: `-0.0076`, `s32w17`: `-0.0093 meV/at`; Water `s32w07w`: `+0.0207`, `s32w10w`: `+0.0188`, `s32w11w`: `+0.0240`, `s31n20w`: `+0.0305 meV/at`).
  - **`compute-sanitizer` (`memcheck gr=1` + `racecheck gr=0`):** `0` errors and `0` shared-memory hazards across all `8` tested Wave 17 architectures (`s32w02w`, `s32w07w`, `s32w10w`, `s32w11w`, `s32w15`, `s32w16`, `s32w17`, `s32w09`).

#### B. Modal `ws29` Whole-MD Benchmarks (B200 & A100-80GB, 300-step 2-pass NVE)

Full Pareto frontier plotted in [pareto_3dec_p.png](figs/pareto_3dec_p.png) (0 `--load` mismatches, 0 NaNs; spend: `third` B200 `$25.235`, `sixth` A100 `$13.642`).

| STO model | `DG` | B200 `force_ex` | B200 `whole_md` | B200 `dE` (meV/at) | A100 `force_ex` | A100 `whole_md` |
|---|---:|---:|---:|---:|---:|---:|
| `s21n20` | 1 | 0.923 | 1.224 | 0.001 | 2.029 | 2.534 |
| `s30n13` | 1 | 1.800 | 2.116 | 0.005 | 3.661 | 4.207 |
| `s32w16` | 1 | 1.926 | 2.285 | 0.004 | 3.853 | 4.425 |
| `s22n36` | 1 | 1.796 | 2.248 | 0.007 | 4.019 | 5.043 |
| `s32w05` | 1 | 2.314 | 2.897 | 0.007 | 4.870 | 6.014 |
| `s20n19` | 1 | 2.521 | 3.026 | 0.008 | 5.014 | 6.065 |
| `s20n20` | 1 | 2.770 | 3.553 | 0.001 | 5.579 | 7.131 |
| `s12b12` | 1 | 2.848 | 3.637 | 0.002 | 5.734 | 7.312 |
| `s32w06` | 1 | 3.236 | 4.187 | 0.006 | 6.619 | 8.475 |
| `s31n05` | 1 | 4.719 | 5.472 | 0.005 | 9.250 | 10.731 |
| `s32w15` | 1 | 4.964 | 5.759 | 0.004 | 9.870 | 11.433 |
| `s31n06` | 2 | 5.657 | 6.336 | 0.004 | 11.195 | 12.659 |
| `s32w17` | 2 | 6.024 | 6.799 | 0.004 | 12.058 | 13.667 |
| `s31n07` | 2 | 6.131 | 7.329 | 0.004 | 12.349 | 14.905 |
| `s32w09` | 2 | 6.537 | 7.881 | 0.004 | 13.234 | 16.110 |

| Water model | `DG` | B200 `force_ex` | B200 `whole_md` | B200 `dE` (meV/at) | A100 `force_ex` | A100 `whole_md` |
|---|---:|---:|---:|---:|---:|---:|
| `s12b06w` | 2 | 2.176 | 3.304 | 0.014 | 4.648 | 6.871 |
| `s32c02w` | 2 | 2.632 | 3.811 | 0.002 | 5.276 | 7.593 |
| `s28n05w` | 2 | 3.314 | 4.385 | 0.026 | 6.440 | 8.520 |
| `s32w02w` | 1 | 3.775 | 5.015 | 0.006 | 7.383 | 9.640 |
| `s29n15w` | 2 | 4.377 | 5.609 | 0.018 | 8.549 | 10.904 |
| `s32w14w` | 2 | 5.173 | 6.518 | 0.003 | 10.339 | 12.981 |
| `s32w13w` | 1 | 5.636 | 7.010 | 0.005 | 10.958 | 13.464 |
| `s32w07w` | 2 | 5.931 | 7.362 | 0.001 | 11.827 | 14.688 |
| `s32w12w` | 2 | 6.108 | 7.596 | 0.003 | 12.111 | 14.959 |
| `s31n16w` | 2 | 6.495 | 7.939 | 0.005 | 12.768 | 15.555 |
| `s29n04w8` | 2 | 7.885 | 9.643 | 0.011 | 15.832 | 19.151 |
| `s32w11w` | 2 | 8.321 | 10.026 | 0.009 | 16.127 | 19.314 |
| `s32w08w` | 2 | 8.357 | 10.154 | 0.003 | 16.684 | 19.922 |
| `s31n19w` | 2 | 9.086 | 10.891 | 0.004 | 17.730 | 20.998 |
| `s31n20w` | 2 | 9.641 | 11.442 | 0.003 | 19.228 | 22.554 |

*(2-pass drift `<= 0.19%` across 29/30 runs; legacy `s12b06w` showed `0.42%` on B200.)*

#### C. Post-Wave-17 Execution (`#7`, `D1`, `FMR-3 Part A`)

- **`#7` STO `dt = 2.0 fs` 10 ps NVE audit (`leeloo`, 5,000 steps, `sto_dt2fs_nve.log`):**
  - `s32w05_dt2` (`DG=1`): `whole_md = 10.753 ns/at-step`, `T: 438.76 -> 439.82 K`, `dE = +0.0167 meV/at`.
  - `s32w06_dt2` (`DG=1`): `whole_md = 20.419 ns/at-step`, `T: 438.09 -> 438.41 K`, `dE = +0.0176 meV/at`.
  - `s31n07_dt2` (`DG=2`): `whole_md = 29.187 ns/at-step`, `T: 438.30 -> 438.98 K`, `dE = +0.0119 meV/at`.
  - `s32w09_dt2` (`DG=2`): `whole_md = 32.280 ns/at-step`, `T: 438.31 -> 438.79 K`, `dE = +0.0125 meV/at`.
  - **Verdict:** Stable (0 NaNs, <1 K drift over 10 ps), slightly above the strict `|dE| <= 0.01 meV/at` gate (+0.012–0.018 vs `-0.0035..-0.011` at `dt=1.0 fs`); `dt = 2.0 fs` works for NVT/NPT (~2× `ns/day`), and `dt = 1.5–1.75 fs` is candidates for strict `<= 0.01 meV/at` NVE.
- **`D1` Teacher Locality Profiles (`d1_sto.json`, `d1_water.json`):**
  - **SrTiO₃ (`mace-mh-1` `omat_pbe`, `float64`, 16 frames × 5 targets):** parity `0.0039 meV/A`. Cumulative `r > R`: `3.0 Å`: `531.15`, `3.5 Å`: `506.55`, `3.8 Å`: `411.92`, `4.0 Å`: `299.37`, `4.5 Å`: `235.44`, `5.0 Å`: `205.75`, **`5.5 Å`: `194.67`** (`O=141.82, Sr=66.31, Ti=269.13`), `6.5 Å`: `126.45`, `7.5 Å`: `104.22 meV/A`. Shells: `[3.5,4.0]`: `352.40`, `[4.0,4.8]`: `252.34`, `[4.8,5.5]`: `90.36`, **`[5.5,6.5]`: `168.33`**, `[6.5,7.5]`: `93.35 meV/A`. Strong non-local Ti–O sensitivity well past `5.5 Å` confirms multi-hop relay (`FMR-3 Part B`) is physically motivated on STO.
  - **Water (`MACE-OFF24_medium`, `float32`, 8 frames × 4 targets):** parity `0.6978 meV/A`. Rigid H₂O outer `r_O > R`: `3.0 Å`: `43.27`, `3.3 Å`: `27.81`, `3.6 Å`: `21.21`, `4.0 Å`: `23.90`, `4.5 Å`: `17.80`, `4.8 Å`: `16.45`, **`5.5 Å`: `12.74`**, `6.5 Å`: `9.11`, `8.0 Å`: `4.94 meV/A`.
  - **`U6` H-only vs O-only outer shell `[3.6, 5.5] Å`:** `H_3.6_5.5 = 12.247 meV/A` (`33.7` perturbed atoms) nearly equals `O_3.6_5.5 = 13.377 meV/A` (`16.7`), and `H_gt_3.6 = 11.979` vs `O_gt_3.6 = 17.727 meV/A` — outer H displacements modulate the O–H bond dipole, so `Screen 1` tests `pack20` vs `pack20 + HQ` (`--b2r-far-quiet-z 1`) head-to-head.
- **`FMR-3 Part A` Implementation, `gradcheck` & `Screen 0` (`loupt.cu`, `loupt_kernels.cuh`):**
  - Added `--b2r-rband`, `--b2r-band-w`, `--b2r-far-cm`, `--b2r-far-cv`, `--b2r-far-ct`, `--b2r-far-quiet-z` with $C^2$ quintic Hermite taper in `k_b2r_field_fwd`, `k_b2r_edge_force`, and `k_b2r_field_bwd`.
  - Clean `float64 --gradcheck` (`--no-zbl --tail-rc 0 --nb 4 --gc-h 1e-6 --gc-w 1,1,1,0,0`): **`q4d2Q1+dq` (`PACK20+HQ`)** rot `7.28e-12`, F `1.34e-06`, V `3.90e-04`, pgrad `3.75e-06` (`PASS`); **`pack20+efg2` (`scalar+HQ`)** rot `1.71e-13`, F `1.20e-06`, V `1.59e-04`, pgrad `2.86e-07` (`PASS`).
  - `Screen 0` zero-shot ablation (`screen0.log`, unloaded base weights): STO `s32w09` `base 6.758 / 4.613` -> `rb38_pack20 9.359 / 7.269 meV/A` (`+2.60` zero-shot); Water `s31n20w` `base 18.572` -> `rb36_pack20 43.987`, `rb41_p20_hq 43.692`, `rb36_p20_hq 57.758 meV/A`.
  - **`Screen 1` results (`logs_fmr3/`, 1,500-epoch retrain; STO PASS vs Water KILL):**
    - **SrTiO₃ (`s32w09` base `6.757 / 4.611`, `valid_S / test_S = 0.102 / 0.131`):**
      - **`fmr8s_s32w09_rb38_scalar`** (`r_band = 3.8 Å`, pure scalar `Cm=2` far): **`6.672 / 4.650 meV/Å`** (`valid_E / test_E = 0.025 / 0.015`, `S = 0.048 / 0.042`) — **beats full baseline on `valid_F` and cuts stress 2.5–3× with an 8 B far backward record** (`r16`: `6.672 / 4.651`).
      - **`fmr7s_s32w09_rb38_pack20`** (`r_band = 3.8 Å`, `PACK20` far): `6.833 / 4.702` (`E = 0.030 / 0.013`, `S = 0.041 / 0.040`) — passes (`+0.076 / +0.091`).
      - **`fmr9s_s32w09_rb35_scalar`** (`r_band = 3.5 Å`, scalar far `[3.5, 4.5] Å`): `6.898 / 4.824` (`E = 0.028 / 0.017`, `S = 0.055 / 0.050`) — passes even down to `3.5 Å` near band.
      - `fmr10s_s32w09_rc55_rb38_scalar` (`rc = 5.5 Å`, `r_band = 3.8 Å`, scalar far `[3.8, 5.5] Å`, `leeloo`, `1522.7 s`): **`6.485 / 4.516 meV/Å`** (`valid_E / test_E = 0.035 / 0.026`, `S = 0.044 / 0.039`, `r16: 6.486 / 4.517`) — best STO force+stress across all tested variants, extending `rc` to `5.5 Å` with an 8 B scalar far band.
      - `fmr11s_s32w17_rb35_scalar` (`s32w17`, `rc = 4.0 Å`, `r_band = 3.5 Å`, scalar far, `murphy`, `1099.1 s`): `7.864 / 5.379 meV/Å` (`E = 0.044 / 0.018`, `S = 0.101 / 0.108`; `+0.132 / +0.018` over `s32w17` `7.732 / 5.361`) — passes.
    - **Water (KILLED — confirms `D1` H-dipole locality):**
      - `fmr1w` (`s31n20w`, `rb=3.6`, `PACK20`, no HQ): `21.443 / 21.572` (`+2.87` over `18.572` `s31n20w`, kill `> +0.8`).
      - `fmr2w` (`rb=3.6`, `PACK20 + HQ`): `24.335 / 24.398` (`+5.76`; `U6` H-quiet adds `+2.89` more).
      - `fmr4w` (`rb=4.1`, `PACK20 + HQ`): `22.073 / 22.073` (`+3.50`, `S = 0.142 / 0.139`, still killed).
      - `fmr13w` (`rb=3.6`, `scalar`, no HQ, Colab L4): `26.539 / 26.792` (`+7.97`); `fmr3w` (`scalar + HQ`): `28.106 / 28.324`.
      - `fmr6w` (`s32w07w`, `rb=3.3`, `PACK20 + HQ`): `31.593 / 31.715` (`+6.43` over `25.168`); `fmr5w` (`scalar + HQ`): `36.105 / 36.712` (`+10.94`).
- **`P3` & `U1-Water` Offline Classical Baseline Screen (`fit_p3.py`, `p3_summary.json`, CPU, exact FD `max|dF| = 3.96e-10`):**
  - **Water (`train_aug` 300 eq frames; raw `860.58 / 861.80 meV/Å`):** 10-term analytic Morse O–H + angle (`U1-Water`) leaves `270.61 / 269.65 meV/Å` (**`68.55%`** reduction from intramolecular terms alone); adding intermolecular DSF (`q_H = +0.45e`) + smooth `5.5 Å` pair leaves **`190.84 / 189.63 meV/Å`** (**`77.82%`** total reduction; `7.5 Å` flat at `190.88 / 189.62`).
  - **SrTiO₃ (366 frames; raw `637.43 / 560.25 meV/Å`):** `DSF + pair` leaves `206.18 / 175.42` (`rc=4.5 Å`, `67.66%` reduction), `201.76 / 171.48` (`5.5 Å`, `68.35%`), and `190.53 / 163.26` (`7.5 Å`, `70.11%`). Only `11 meV/Å` separates `5.5` from `7.5 Å` in pairwise electrostatics despite `D1`'s `194.67 meV/Å` sensitivity beyond `5.5 Å`, confirming STO's long-range couplings are multi-hop many-body induction (`FMR-3 Part B`) rather than pairwise Coulomb.
- **`FMR-3 Part B` Implementation (`--b2r-iter 2` Equivariant/Scalar Multipole Relay, `loupt_kernels.cuh` + `loupt.cu`):**
  - Added `--b2r-iter 1|2` (`k_b2r_relay_fwd`, `k_b2r_relay_bwd`, `k_b2r_add_masked`, `k_b2r_mask_copy` + `b2r_field_bwd_exec` helper) implementing a smooth $O(3)$-equivariant Pass-1 -> Pass-2 relay over kept channels (`tanh` scalars + `E / sqrt(1 + |E|^2)` vectors) feeding back into `rphi, rE`.
  - **`float64 --gradcheck` PASSED (`--gc-h 1e-5`, `--gc-w 1,1,1,0,0`):**
    - `H2 > 0` (`PACK20 iter=2 + Wrelv + Wrels + H-quiet`): rot `0.000e+00`, F `2.223e-06` (`max 2.91e2`), V `1.262e-03` (`max 6.72e4`), `Wrels` rel `1.48e-07`, `Wrelv` rel `1.10e-07`, worst pgrad **`6.423e-06`** (`GRADCHECK PASS`).
    - `H2 == 0` (`lmax=1 PACK20 iter=2 + scalar relay`): rot `1.736e-12`, F `6.852e-08` (`max 5.33e1`), V `2.449e-06` (`max 1.14e3`), `Wrels` rel `6.19e-08`, worst pgrad **`1.779e-06`** (`GRADCHECK PASS`).
  - Built GLIBC-2.35-clean binaries (`loupt_f64_sm86`, `loupt_f32_sm86`, `loupt_f32_sm89`, `loupt_f64_sm89`) and `LOUPT_WS` banded binaries (`loupt_ws_fmr3_sm86`, `loupt_ws_fmr3_sm89`; `ptxas` far scalar `gather 27–29r / 0 spills`, `bwd 37–40r / 0 spills`).
  - **`Screen 2` (`FMR-3 Part B`) STO results (1,500 epochs, `+12..15` params over Part A):**
    - **`fmr2b3_s32w09_rc55_rb38_scalar_iter2`** (`leeloo`, `1713.3 s`, `13,062` params): **`valid_F = 6.245 / test_F = 4.322 meV/Å`** (`valid_E / test_E = 0.0295 / 0.0178`, **`S = 0.0362 / 0.0426 meV/Å³`**, `r16: 6.248 / 4.325`) — best STO force+stress accuracy overall (`-0.240 / -0.194` vs `fmr10s`, `-0.512 / -0.289` vs `s32w09`), using pure 8 B scalar far channel `[3.8, 5.5] Å`.
    - **`fmr2b2_s32w09_rb38_pack20_iter2`** (`murphy`, `1489.3 s`, `13,065` params): **`valid_F = 6.248 / test_F = 4.315 meV/Å`** (`E = 0.0230 / 0.0124`, `S = 0.0482 / 0.0427`, `r16: 6.248 / 4.315`) — **`-0.585 / -0.387 meV/Å`** over Part A `fmr7s` (`6.833 / 4.702`) and `-0.509 / -0.296` below `s32w09`.
    - `fmr2b1_s32w09_rb38_scalar_iter2` (`coraline`, `2181.5 s`, `13,062` params): `6.516 / 4.531 meV/Å` (`E = 0.0333 / 0.0157`, `S = 0.0460 / 0.0663`) — `-0.156 / -0.119` over Part A `fmr8s`.
    - **`fmr2b4_s32w17_rb35_scalar_iter2`** (`murphy`, `1175.3 s`, `13,062` params, `rc = 4.0 Å`, `19.82 edges/atom`): **`7.116 / 4.925 meV/Å`** (`E = 0.0576 / 0.0259`, `S = 0.0909 / 0.1303`, `r16: 7.117 / 4.928`) — **`-0.748 / -0.454`** over `fmr11s` (`7.864 / 5.379`) and `-0.616 / -0.436` below `s32w17` (`7.732 / 5.361`).
    - **`MS1` (`Screen 1`, STO `lmax=1, C=8, K2=6, H=16, H2=0`; Water `lmax=1, C=16, K2=8, H=32, H2=0`) results:**
      - **`ms1_s2_sto_38_p16`** (`coraline`, `1036.2 s`, `2,815` params, `rc=3.8 Å`, `16.37 edges/atom`, `Cm=2, Cv=1`): **`17.257 / 12.995 meV/Å`** (`E = 0.134 / 0.119`, `S = 0.383 / 0.290`, `r16: 17.256 / 12.995`) — **beats `s32w05` (`17.565 / 13.030`)** at `C=8, H=16, lmax=1` and 16 B packet.
      - **`ms1_s1_sto_36_p16`** (`leeloo`, `595.3 s`, `2,815` params, `rc=3.6 Å`, `15.31 edges/atom`, `Cm=2, Cv=1`): **`18.167 / 13.557 meV/Å`** (`E = 0.128 / 0.113`, `S = 0.369 / 0.281`, `r16: 18.167 / 13.559`) — **STRONG PASS** (gate `<= 22`).
      - **`ms1_s3_sto_38_p32`** (`leeloo`, `1013.8 s`, `6,260` params, `rc=3.8 Å`, `16.37 edges/atom`, `Cm=4, Cv=2, efg=1, t3=1, eqgate=1`): **`10.094 / 7.157 meV/Å`** (`E = 0.070 / 0.043`, `S = 0.102 / 0.125`, `r16: 10.095 / 7.156`) — **STRONG PASS**, approaching `s32w15` (`8.855 / 6.231`, `8,996` params).
      - **`ms1_s4_sto_40_p32`** (`murphy`, `1197.0 s`, `6,260` params, `rc=4.0 Å`, `19.82 edges/atom`, `Cm=4, Cv=2, efg=1, t3=1, eqgate=1`): **`9.405 / 6.736 meV/Å`** (`E = 0.061 / 0.041`, `S = 0.131 / 0.110`, `r16: 9.404 / 6.736`) — **STRONG PASS**, beating `10 meV/Å` valid with `lmax=1, C=8, H=16, H2=0`.
      - **`ms1_w1_wat_42_p16`** (`coraline`, `938.9 s`, `5,330` params, `rc=4.2/3.3 Å`, `31.19 edges/atom`, `Cm=2, Cv=1, efg=1, t3=1, eqgate=1, l0=0`): **`valid_F = 32.391 / test_F = 32.864 / close_F = 81.081 meV/Å`** (`E = 0.466 / 0.292`, `S = 0.907 / 0.894`, `r16: 32.387 / 32.863`) — **PASS** (gate `<= 36`, beating `s32w01w` `35.253 / 35.760`).
      - **`ms1_w2_wat_45_p32`** (`leeloo`, `2189.8 s`, `7,804` params, `rc=4.5/3.5 Å`, `38.18 edges/atom`, `Cm=4, Cv=2, efg=1, t3=1, eqgate=1, l0=0`): **`valid_F = 26.860 / test_F = 27.188 / close_F = 74.692 meV/Å`** (`E = 0.332 / 0.223`, `S = 0.390 / 0.386`, `r16: 26.859 / 27.188`) — **STRONG PASS**, beating `s32w02w` (`28.252 / 28.492`, `close_F = 89.879`) on both equilibrium & close-contact with `lmax=1, H2=0, l0=0`.
    - **`MS1` Screen 1 proxy speed in multi-sweep `LOUPT_WS` (`murphy` `sm_89` measured; dedicated single-sweep Mono-Sweep kernel not yet written):**
      - STO (`N=69,120`, 300-step NVE, `dt=1.0 fs`, `DG=1` for `lmax=1`, `DG=2` for `s32w09`): `s32w16` `kernel 5.689 / whole_md 6.852 ns` (`B200 1.926 / 2.285`), `s32w05` `6.501 / 8.908 ns` (`B200 2.314 / 2.897`), **`ms1_s1`** `6.667 / 8.778 ns` (`dE -0.0038`, `dev 0.657`), **`ms1_s2`** `6.830 / 9.514 ns` (`dE -0.0064`, `dev 1.015`), **`ms1_s3`** `12.178 / 15.234 ns` (`dE -0.0070`, `dev 0.855`), **`ms1_s4`** `13.763 / 16.971 ns` (`dE -0.0032`, `dev 0.872`), `s32w15` `13.837 / 16.509 ns` (`B200 4.964 / 5.759`), `s32w06` `15.393 / 19.011 ns` (`B200 3.236 / 4.187`), `s32w09` `24.132 / 29.790 ns` (`B200 6.537 / 7.881`). B200 projections calibrated via `s32w05` (`ms1_s1/s2`: `~2.85 / 3.09 ns` whole-MD) and `s32w15` (`ms1_s3/s4`: `~5.31 / 5.92 ns` whole-MD).
      - Water (`N=81,000`, 300-step NVE, `dt=0.5 fs`): `s32c02w` (`DG=2`) `9.203 / 12.708 ns` (`B200 2.632 / 3.811`), `s32w02w` (`DG=1`) `12.034 / 15.550 ns` (`B200 3.775 / 5.015`), **`ms1_w1`** (`DG=1`) **`10.050 / 13.242 ns`** (`dE -0.0033`, `dev 0.623`; `s32w02w`-calibrated B200 `~3.15 force / ~4.27 ns` whole-MD), **`ms1_w2`** (`DG=1`, `leeloo` `sm_89`) **`17.382 / 20.888 ns`** (`dE -0.0025`, `dev 0.969`; `a3f+a3b` = `12.810 ns` = `73.7%`).
      - Bottleneck confirmation: inside `LOUPT_WS`, `ms1_s1` spends `3.833 ns` in legacy LUT+TC `l1` (`l1f+l1dg+l1b`), `1.615 ns` in separate `B2-R` `a3f+a3b`, and `1.368 ns` in `k0+k0b`; enabling `--b2r-efg 1 --b2r-t3 1` (`ms1_s3/s4/w1`) puts `6.16–6.94 ns` (`51–62%`) into `a3f+a3b`. Fusing into one table-free SIMT sweep (`Screen 2`) is therefore the next required kernel step.
  - **`FMR-3 Part A` (`LOUPT_WS_B2R_BAND_SPLIT=1`) & `#7 (STO dt=1.5/1.75 fs)` Verification (`sm_89` `murphy` & `sm_86` `coraline`, 69,120-atom STO):**
    - **`LOUPT_WS` Split Launch 1/2 (`sm_89`):** `fmr10s` (`rc=5.5, rb=3.8, e2=53.43`) drops `a3b` `5.259 -> 3.896 ns` (`-25.9%`), `kernel` `27.659 -> 25.882 ns` (`-6.4%`), and `whole_md` `33.055 -> 31.507 ns` (`-4.7%`, `ws dev 0.393 meV/Å`, `dE -0.0075`); `fmr8s` (`rc=4.5, rb=3.8`) drops `a3b` `2.919 -> 2.415 ns` (`-17.3%`), `whole_md` `29.591 -> 29.021 ns` (`ws dev 0.573`). At tight `rc=4.0` (`fmr11s`, `e2=28.87`), `split=1` is neutral (`25.515 -> 25.773 ns`) because `l2_near` filter overhead offsets the small `a3b` cut.
    - **10 ps NVE (`10,000 steps @ dt=1.0 fs`, `sm_89`):** `fmr8s` **`dE = -0.0002 meV/at`** (`T: 438.5 -> 438.9 K`), `fmr10s` **`dE = +0.0015 meV/at`** (`438.6 -> 440.5 K`).
    - **`#7` STO `dt = 1.5 fs` (`6,667` steps = 10 ps) & `dt = 1.75 fs` (`5,715` steps = 10 ps) on `coraline` (`sm_86`, all PASS):**
      - `dt = 1.5 fs` `dE`: `s32w05` `+0.0070`, `s32w06` `+0.0095`, `s31n07` `+0.0060`, `s32w09` `+0.0073`, `fmr8s` `+0.0024`, `fmr10s` **`+0.0025`** meV/at.
      - `dt = 1.75 fs` `dE`: `s32w05` **`-0.0009`**, `s32w06` `+0.0104`, `s31n07` `+0.0012`, `s32w09` **`+0.0003`**, `fmr8s` `-0.0032`, `fmr10s` **`-0.0024`** meV/at (`1.75×` pure ns/day with `<0.011 meV/at` drift).
      - `dt = 2.0 fs` (`5,000` steps = 10 ps, `coraline` `sm_86`, ALL PASS): `s32w05` `+0.0045`, `s32w06` `+0.0084`, `s32w09` **`+0.0026`**, `fmr8s` **`+0.0003`**, `fmr10s` **`+0.0039`** meV/at (**`2.0×` pure ns/day verified safe on STO!**).
  - **`FMR-3 Screen 3` (2×2×2 2,560-atom Non-Local Response `|dF_i|/0.05 Å`, `screen3_nonlocal.py`) & `U4` Outer-Shell Timescale Audit (`u4_respa_screen.py`):**
    - **`Screen 3` finite-size non-locality (`[9.5, 11.5) Å` shell RMS):** `s32w09` `73.77`, `fmr10s` (`rc=5.5`) `73.99`, `fmr2b2` (`rc=4.5 iter=2`) `75.01`, `fmr2b3` (`rc=5.5 iter=2`) `72.51 meV/Å²` — all three `FMR-3` students reproduce baseline non-local response across `4.5–11.5 Å`.
    - **`U4` Outer-Shell Force Timescales (`10` triplets, `eps=0.001 fs`):**
      - **STO (`fmr10s`, `3.8 vs 5.5 Å`):** `tau_near = 44.60 fs` vs `tau_far = 49.03 fs` -> **`tau_far / tau_near = 1.099` (`KILL` < 2.50)** — lattice modes are already ~45 fs globally (`#7 dt=2.0 fs` beats range-split RESPA).
      - **Water (`s31n20w`, `3.6 vs 5.5 Å`):** `tau_near = 9.50 fs` vs `tau_far = 47.84 fs` -> **`tau_far / tau_near = 5.037` (STRONG PASS >= 2.50)**, `|dF_far|/|dF_near| = 0.015` (wide-open for `0.5 / 2.0 fs` exact-NVE Water r-RESPA).
  - **`#2` Checkpoint-Zoo Ensemble & `#5`/`P5` Uncertainty Trigger (`eval_zoo.py`):**
    - **STO (`10` models, `valid / test`):** best single `6.241 / 4.314 meV/Å` (`fmr2b3`/`fmr2b2`) -> **Top-3 committee (`fmr2b3+fmr2b2+s31n07`) `5.412 / 3.782 meV/Å` (`-13.3% / -12.3%`)**; **frame-level committee std vs error Pearson = `0.9907` / Spearman = `0.9537` (`valid`)** (`0.882 / 0.840 test`).
    - **Water (`5` models, `valid / test`):** best single `18.572 / 18.704 meV/Å` (`s31n20w`) -> **5-model uniform committee `17.277 / 17.333 meV/Å` (`-7.0% / -7.3%`)**; **frame-level std vs error Pearson = `0.9481 / 0.9429`, Spearman = `0.8598 / 0.8551`**.
    - Active runs: `fmr2b5` (`rc=5.5 PACK20 iter=2`, `murphy`), `fmr2b_wat_41_p20_iter2` (Water `iter=2`, `coraline`).
  - **`FMR-3 Part B` (`--b2r-iter 2`) Training + `LOUPT_WS` Verification & 10 ps NVE (`murphy` `sm_89`):**
    - **`fmr2b5` (`rc=5.5, rb=3.8, PACK20 Cvr=1, iter=2`, `13,065` params, `1882.5 s`):** **`valid_F = 6.000 / test_F = 4.140 meV/Å`** (`valid_E 0.038 / test_E 0.012`, `valid_S 0.085 / test_S 0.117`) — **`-8.7%` valid / `-8.8%` test** vs same-arch `s32w09` (`6.572 / 4.539`) and **new best STO model across the entire portfolio**.
    - **Implemented `--b2r-iter 2` inside `LOUPT_WS`** (`loupt_ws.cuh`, `loupt_ws_part.cu`, `loupt.cu`) for `Cm=2, Cv=1, Cq=1, Cmr=2, Cvr=0|1` via 5 `0`-spill relay/helper kernels (`10–38` regs on `sm_89` & `sm_86`), GLIBC-2.35 clean, verified on `69,120`-atom STO (`LOUPT_WS=1 LOUPT_WS_DG=2 LOUPT_WS_DM=1`):
      - **`fmr2b4`** (`rc=4.0, rb=3.5, Cvr=0`, `split=1`): **`ws dev = 0.439 meV/Å`**, `kernel = 23.717 ns` (`a3f 4.944, a3b 2.964`), **`whole_md = 27.533 ns`** (`step0 0.1825`, `300`-step `dE = -0.0109 meV/at`).
      - **`fmr2b2`** (`rc=4.5, rb=3.8, Cvr=1`, `split=1`): **`ws dev = 0.549 meV/Å`**, `kernel = 27.467 ns` (`a3f 5.793, a3b 4.536`), **`whole_md = 33.494 ns`** (`step0 0.0679`); **`10 ps NVE dt=1.0 fs` (`10,000` steps):** `whole_md = 34.051 ns`, **`dE = -0.0079 meV/at`**; **`10 ps NVE dt=2.0 fs` (`5,000` steps):** `whole_md = 35.555 ns`, **`dE = +0.0201 meV/at`**.
      - **`fmr2b3`** (`rc=5.5, rb=3.8, Cvr=0`): **`ws dev = 0.341 meV/Å`** (`split=1`: `kernel = 29.111 ns`, `whole_md = 34.737 ns` vs `split=0`: `kernel = 31.022 ns`, `whole_md = 36.096 ns` -> `-1.911 ns` kernel / `-1.359 ns` whole-MD from band split); **`10 ps NVE dt=1.0 fs`:** `whole_md = 35.772 ns`, **`dE = -0.0106 meV/at`**.
      - **`fmr2b5`** (`rc=5.5, rb=3.8, Cvr=1`): **`ws dev = 0.359 meV/Å`**, `kernel = 32.785 ns` (`split=1`, vs `32.825` `split=0`), `whole_md = 38.196 ns`; **`10 ps NVE dt=1.0 fs`:** `whole_md = 39.259 ns`, **`dE = -0.0088 meV/at`**; **`10 ps NVE dt=2.0 fs`:** `whole_md = 40.673 ns`, **`dE = +0.0174 meV/at`**.
    - **Water (`fmr2b_wat_41_p20_iter2`, `rc=5.5, rb=4.1, PACK20, iter=2`, `12,908` params, `coraline`, `6310.8 s`):** **`valid_F = 19.658 / test_F = 19.665 / close_F = 75.083 meV/Å`** (`valid_E 0.156 / test_E 0.136`, `S = 0.225 / 0.220`; `r16`: `19.941 / 19.993`, `e0 refit`: `0.130 / 0.122`). Recovers **`-2.41 meV/Å`** over Part A `fmr4w` (`22.073 / 22.073`), but stays `+1.09 / +0.96 meV/Å` behind full unbanded `s31n20w` (`18.572 / 18.704`), so full unbanded multipoles remain better on Water.
  - **`#3 + P5` Close-Contact & On-Policy Committee DAgger Wave 1 (`harvest_dagger.sh`, `select_dagger.py`, `murphy` + `leeloo`):**
    - Harvested `600` STO student-MD frames (`s32w05` `400 -> 1600 K`, `rmin 1.547 A`), committee-relabeled top `250/545` finite (`max|F| <= 25 eV/A`) frames (`std 7.81..200.45 meV/A`, median `7.12` -> `sto_train_dag250.xyz`); harvested `500` Water student-MD frames (`s32c02w` `300 -> 900 K`), selected top `250/500` (`std 9.14..19.98 meV/A`, median `9.13` -> `wat_train_dag250.xyz`).
    - **`dag_s1_s32w05_dag250`** (`s32w05`, `2,559` params, `1082.7 s`, `--regime-weight dagger=0.4`): **`valid_F = 15.400 / test_F = 11.812 meV/Å`** (`E = 0.137 / 0.073`, `S = 0.171 / 0.212`; `r16`: `15.409 / 11.818`) vs baseline `s32w05` (`17.565 / 13.030`) — **`-2.165 / -1.218 meV/Å` (`-12.3% / -9.3%`) at ZERO runtime cost!**
    - **`dag_s2_ms1s2_dag250`** (`ms1_s2`, `2,815` params, `1086.9 s`): **`valid_F = 16.644 / test_F = 12.811 meV/Å`** (`E = 0.128 / 0.084`, `S = 0.268 / 0.177`; `r16`: `16.645 / 12.811`) vs `ms1_s2` (`17.257 / 12.995`) — `-0.613 / -0.184` zero-cost gain; **AND on `1,1,1` `300 -> 5,000 K` `--md-ramp` (`5×2 ps`), goes `blown=1 -> blown=0` (`rmin 1.4526 Å`, `fmax 21.55 eV/Å`)!**
    - **`dag_s3_fmr2b5_dag250`** (`fmr2b5`, `13,065` params, `3185.6 s`): **`valid_F = 5.877 / test_F = 4.195 meV/Å`** (`E = 0.041 / 0.015`, `S = 0.0702 / 0.1043`; `r16`: `5.875 / 4.194`) — new best STO equilibrium `valid_F` (`< 5.9 meV/Å`) and stress (`-17%` valid / `-11%` test vs `fmr2b5`). (`1,1,1` `300 -> 5,000 K` `--md-ramp` without melt training blew at `1500 fs`, `T_set = 3825 K`, `rmin = 0.392 Å`.)
    - **`dag_s4_fmr2b4_dag250`** (`coraline` `sm_86`, `3242.9 s`, `13,062` params): **`valid_F = 6.959 / test_F = 5.059 meV/Å`** (`E = 0.038 / 0.020`, `S = 0.0651 / 0.0866`; `r16`: `6.960 / 5.057`, `0` overflow) — `-0.157 meV/Å` valid below `fmr2b4` (`7.116 / 4.925`).
    - **`dag_s6_s32w09_dag250`** (`leeloo` `sm_89`, `2103.1 s`, `13,050` params): **`valid_F = 6.398 / test_F = 4.550 meV/Å`** (`E = 0.027 / 0.027`, **`S = 0.0695 / 0.0341`**, `r16`: `6.399 / 4.550`, `0` overflow) — `-0.359` valid / `-35%` test stress vs `s32w09` (`6.757 / 4.611`) at zero runtime cost.
    - **`dag_s7_fmr2b3_dag250`** (`murphy` `sm_89`, `2978.7 s`, `13,062` params, scalar far channel): **`valid_F = 5.978 / test_F = 4.263 meV/Å`** (`E = 0.022 / 0.014`, `S = 0.0537 / 0.0500`; `r16`: `5.977 / 4.262`, `0` overflow) — breaks `< 6.0 meV/Å` valid (`-0.267 / -0.059` vs `fmr2b3` `6.245 / 4.322`) with pure 8 B scalar far band (`split=1` `-1.911 ns` kernel).
    - **`dag_s5_ms1s3_dag250`** (`ms1_s3` `lmax=1, rc=3.8, H2=0`, `6,260` params, `1759.7 s`): **`valid_F = 9.727 / test_F = 7.083 meV/Å`** (`E = 0.069 / 0.038`, **`S = 0.0782 / 0.1061`**, `r16: 9.726 / 7.082`) — breaks `< 10 meV/Å` valid at `lmax=1, H2=0, rc=3.8 Å`. (`1,1,1` `300 -> 5,000 K` `--md-ramp` without melt training blew `5/5` blocks at `1300–2000 fs`, `T_set = 3355–5000 K`, `rmin = 0.0556 Å`.)
    - **`dag_w1_s32c02w_cw035`** (Water `s32c02w`, `--regime-weight close=0.35`, `792.0 s`): **`valid_F = 32.547 / test_F = 32.797 / close_F = 71.282 meV/Å`** (`E = 0.379 / 0.224`, `S = 0.304 / 0.281`) vs `s32c02w` (`31.174 / 31.245 / 79.647`) — `-8.37` `close_F` for `+1.37` equilibrium.
    - **`dag_w2_ms1w2_cw035`** (Water `ms1_w2`, `close=0.35`, `2180.9 s`): **`valid_F = 28.396 / test_F = 28.466 / close_F = 68.778 meV/Å`** (`E = 0.361 / 0.238`, `S = 0.283 / 0.272`) vs `ms1_w2` (`26.860 / 27.188 / 74.692`) — `-5.91` `close_F` for `+1.54` equilibrium.
    - **`dag_w3_s32c02w_dag250`** (Water `s32c02w`, `wat_train_dag250.xyz`, `4,246` params, `leeloo`, `1113.7 s`): **`valid_F = 30.745 / test_F = 30.842 / close_F = 74.735 meV/Å`** (`E = 0.266 / 0.196`, `S = 0.318 / 0.296`; `r16`: `30.741 / 30.847 / 74.742`) — **dominates `s32c02w` (`31.174 / 31.245 / 79.647`, `E = 0.359 / 0.207`) on every metric at zero runtime cost!**
    - **`dag_w4_s31n20w_dag250`** (Water `s31n20w`, `wat_train_dag250.xyz`, `12,888` params, `leeloo`, `4508.4 s`): **`valid_F = 18.599 / test_F = 18.776 / close_F = 73.001 meV/Å`** (`E = 0.099 / 0.104`, `S = 0.260 / 0.250`; `r16`: `18.684 / 18.869 / 73.091`) — matches `s31n20w` (`18.60 / 18.74`) on equilibrium while halving `valid_E` and tightening `close_F` (`73.00`).
  - **`MS1` Pure-CUDA `Dual<Real>` Trainer & Gradcheck (`ms1_train.cu` + `ms1_train_core.cuh`):**
    - v1 (`2,493` params) `float64 --gradcheck` PASS (`F_err 1.801e-10`), `0.14 s/ep` on `coraline`, but raw monomials + wrong `w_F`/`w_S` ratio + no L0 quad/Gram scored `36.560/28.902` (`rc=3.6`) / `34.626/27.924` (`rc=3.8`).
    - **`MS1-v2`** (`13,280` params, `PDEG=8` Chebyshev $T_k(t)$, optional `--warp-s`, L0 `12->16->15` per-species MLP with `Q[2][5]` quadrupoles + skip `1+z[0]`, runtime `--quad-edge 0|1`, `21->8` per-species vector projection + `8x8` symmetric Gram `73->32->1` head, `w_F=100, w_S=40/30`, final-25% `w_E=4000`, EMA `0.995`) passed **4/4 `float64 --gradcheck` modes** on `coraline`: STO `quad=0` `F=2.015e-10, P_rel=2.226e-5`; STO `quad=1` `F=1.585e-10, P_rel=1.497e-5`; Water `quad=0` (`warp=3`) `F=1.162e-10, P_rel=1.027e-5`; Water `quad=1` (`warp=3`) `F=2.697e-10, P_rel=2.574e-5`.
    - Initial trained **`MS1-v2` checkpoints (`coraline` `sm_86`, 1,500 ep):**
      - **`ms1v2a_sto_36`** (`quad=0`, `16 B` pkt, `217.4 s`): **`valid_F = 21.311 / test_F = 16.078 meV/Å`** (`E = 0.087 / 0.088`, `S = 0.186 / 0.142`) — `-15.25 meV/Å` vs v1.
      - **`ms1v2a_sto_38`** (`quad=0`, `16 B` pkt, `226.7 s`): **`valid_F = 19.176 / test_F = 14.616 meV/Å`** (`E = 0.066 / 0.050`, `S = 0.121 / 0.123`) — **breaks `< 20 meV/Å` with a `16 B` packet!**
      - **`ms1v2b_sto_36`** (`quad=1`, `32 B` pkt, `230.7 s`): **`valid_F = 17.478 / test_F = 13.143 meV/Å`** (`E = 0.064 / 0.068`, `S = 0.151 / 0.133`) — beats `s32w05` (`17.565 / 13.030`) & `ms1_s1` (`18.167 / 13.557`) at `rc=3.6` with 2× better E & S!
      - **`ms1v2b_sto_38`** (`quad=1`, `32 B` pkt, `240.3 s`): **`valid_F = 14.677 / test_F = 10.835 meV/Å`** (`E = 0.049 / 0.036`, `S = 0.097 / 0.110`) — **`-2.58 meV/Å` valid / `-2.16 meV/Å` test** below `ms1_s2` (`17.257 / 12.995`) at same `rc=3.8`!
      - **`ms1v2b_sto_38_dag250`** (`quad=1`, `sto_train_dag250.xyz`, `406.1 s`): **`valid_F = 14.031 / test_F = 10.667 meV/Å`** (`E = 0.047 / 0.045`, `S = 0.134 / 0.122`).
      - **`ms1v2a_wat_42`** (`quad=0`, `warp=3.0`, `1017.5 s`): **`valid_F = 33.954 / test_F = 34.013 / close_F = 78.213 meV/Å`** (`E = 0.415 / 0.260`, `S = 0.376 / 0.353`) — inside `< 36` Water bar with `16 B` packet.
      - **`ms1v2b_wat_42`** (`quad=1`, `warp=3.0`, `1060.4 s`): **`valid_F = 29.786 / test_F = 30.038 / close_F = 69.991 meV/Å`** (`E = 0.346 / 0.211`, `S = 0.423 / 0.423`) — beats `s32c02w` (`31.174 / 31.245 / 79.647`) on equilibrium & close-contact!
      - **`ms1v2b_sto_40`** (Wave 2, `quad=1`, `rc=4.0`, `coraline`, `263.6 s`): **`valid_F = 14.160 / test_F = 10.388 meV/Å`** (`E = 0.043 / 0.044`, `S = 0.131 / 0.091`) — `-0.52 / -0.45` below `ms1v2b_sto_38`.
      - **`ms1v2b_sto_38_melt`** (`quad=1`, `train_melt.xyz`, `coraline`, `850.8 s`): **`valid_F = 19.592 / test_F = 16.092 meV/Å`** (`E = 0.171 / 0.156`, `S = 0.231 / 0.088`).
      - **`ms1v2b_wat_45`** (Wave 2, `quad=1`, `rcS=3.6, rc=4.5, warp=3.0`, `coraline`, `1200.9 s`): **`valid_F = 28.252 / test_F = 28.480 / close_F = 75.569 meV/Å`** (`E = 0.346 / 0.232`, `S = 0.263 / 0.253`) — ties `s32w02w` (`28.252 / 28.492`) on equilibrium while cutting `close_F` by `-14.3 meV/Å`!
      - **`u1_ms1v2a_wat_42`** (Wave 2, `quad=0`, `U1-Water` residual, `coraline`, `892.1 s`): **`valid_F = 33.151 / test_F = 33.325 / close_F = 81.415 meV/Å`** (`E = 0.397 / 0.255`, **`S = 0.261 / 0.242`**) — beats full `ms1v2a_wat_42` (`33.954 / 34.013`, `S 0.376 / 0.353`) by `-0.80 / -0.69 meV/Å` and cuts stress `-30%`.
      - **`u1_ms1v2b_wat_42`** (Wave 2, `quad=1`, `U1-Water` residual, `coraline`, `929.0 s`): **`valid_F = 29.184 / test_F = 29.410 / close_F = 83.136 meV/Å`** (`E = 0.365 / 0.232`, `S = 0.374 / 0.372`) — beats full `ms1v2b_wat_42` (`29.786 / 30.038`) by `-0.60 / -0.63 meV/Å`.
      - **`ms1v2a_sto_38_dag250`** (Wave 2, `quad=0`, `16 B` pkt, `sto_train_dag250.xyz`, `coraline`, `383.4 s`): **`valid_F = 17.789 / test_F = 13.925 meV/Å`** (`E = 0.054 / 0.053`, `S = 0.130 / 0.110`) — `-1.39 / -0.69 meV/Å` vs `ms1v2a_sto_38` (`19.176 / 14.616`). (`MS1-v2` Wave 2 `6/6` complete.)
    - **Verified `ms1_v2_bench` parity, speed, & `10 ps` NVE across all 7 Wave 1 models (`GLIBC [CLEAN]`, `Half8` `0`-spill `head` via `Ms1V2GlobalW`):**
      - **`sm_89` (`murphy` RTX 4000 Ada, `N=69,120` STO / `81,000` Water):**
        - `ms1v2a_sto_36`: FP32 `E=0.0874, F=21.3111` (FP16 diff `0.2024 meV/A`), **`graph = 15.459 ns/at`** (`l0f 2.299 swf 1.436 head 4.167 rec 1.526 snd 1.845 l0ba 2.029 l0bs 2.411`), `10 ps NVE dt=1.0` **`dE = +0.0255 meV/at`**.
        - `ms1v2a_sto_38`: FP32 `E=0.0656, F=19.1763` (FP16 diff `0.1707`), **`graph = 16.420 ns/at`** (`head 4.116`), `10 ps NVE` **`dE = +0.0287 meV/at`**.
        - `ms1v2b_sto_36` (`quad=1`): FP32 `E=0.0647, F=17.4783` (FP16 diff `0.1861`), **`graph = 22.640 ns/at`** (`head 4.297 rec 3.750 snd 4.142`), `10 ps NVE` **`dE = +0.0301 meV/at`**.
        - `ms1v2b_sto_38` (`quad=1`): FP32 `E=0.0486, F=14.6773` (FP16 diff `0.1876`), **`graph = 23.549 ns/at`** (`head 4.307`), `10 ps NVE` `dt=1.0` **`dE = +0.0285 meV/at`**, `dt=2.0` (`5,000` steps) **`dE = +0.1028 meV/at`**.
        - `ms1v2b_sto_38_dag250`: FP32 `E=0.0473, F=14.0314` (FP16 diff `0.2174`), **`graph = 23.626 ns/at`**, `10 ps NVE` **`dE = +0.0261 meV/at`**.
        - `ms1v2a_wat_42` (`5×5×5`, `N=81k`): FP32 `E=0.4143, F=33.9541` (FP16 diff `0.2496`), **`graph = 19.270 ns/at`** (`head 4.299`), `5k dt=0.5` **`dE = +0.0082 meV/at`**.
        - `ms1v2b_wat_42` (`5×5×5`, `N=81k`, `quad=1`): FP32 `E=0.3450, F=29.7861` (FP16 diff `0.1892`), **`graph = 30.312 ns/at`** (`head 4.555 rec 7.226 snd 8.069`), `5k dt=0.5` **`dE = +0.0129 meV/at`**.
      - **`sm_86` (`coraline`, `10 ps` NVE before `W1` global rewrite):** `ms1v2a_sto_36/38` `dE = +0.0294 / +0.0270`, `ms1v2b_sto_36/38/38_dag250` `+0.0299 / +0.0287 / +0.0254` (`dt=2.0` `+0.1069`), `ms1v2a/b_wat_42` `+0.0182 / +0.0130`.
      - **`sm_89` `MS1-v2` Wave 2 (`ms1_v2_bench_sm_89`, `murphy`):**
        - `ms1v2b_sto_40` (`6×6×6`, `69,120`): FP32 `E=0.0430, F=14.1603` (FP16 diff `0.1697 meV/A`, FD `6.553e-3`), **`graph = 26.573 ns/at`**, `10 ps NVE dt=1.0` **`dE = +0.0306 meV/at`**.
        - `ms1v2b_sto_38_melt`: FP32 `E=0.1708, F=19.5921` (FP16 diff `0.2047`, FD `5.060e-3`), **`graph = 24.063 ns/at`**, `10 ps NVE` **`dE = +0.0311 meV/at`**.
        - `ms1v2a_sto_38_dag250` (`16 B` pkt): FP32 `E=0.0540, F=17.7890` (FP16 diff `0.2120`, FD `4.880e-3`), **`graph = 16.587 ns/at`**, `10 ps NVE` **`dE = +0.0319 meV/at`**.
        - `ms1v2b_wat_45` (`5×5×5`, `81k`): FP32 `E=0.3446, F=28.2515` (FP16 diff `0.2004`, FD `1.668e-1`), **`graph = 35.654 ns/at`**, `5k dt=0.5` **`dE = +0.0103 meV/at`**.
        - `u1_ms1v2a_wat_42` / `u1_ms1v2b_wat_42` (`U1W/valid.xyz` parity): FP32 `E=0.3929, F=33.1513` (`graph = 19.632 ns/at`) & `E=0.3626, F=29.1844` (`graph = 30.372 ns/at`); standalone NVE without `U1` bonded forcefield blows (`nan K`) as expected for intra-residual weights.
      - **`sm_89` Speed-vs-Accuracy Synthesis:** At comparable STO accuracy, multi-sweep `LOUPT_WS` beats current `MS1-v2` end-to-end (`dag_s1_s32w05` `15.40 / 11.81` at `8.91 ns` vs `ms1v2b_sto_38` `14.68 / 10.84` at `23.55 ns`; `dag_s5_ms1s3` `9.73 / 7.08` at `15.23 ns` vs `ms1v2a_sto_36` `21.31 / 16.08` at `15.46 ns`); similarly on Water `U1-Water` r-RESPA (`5.71 ns/eff-inner` on `331k`) outpaces single-sweep `ms1v2a/b_wat_42` (`19.27 / 30.31 ns`). Pure-CUDA `MS1-v2` passes parity & NVE cleanly and isolates the remaining speed cost to the `L0` 15->128 MLP (`l0f + l0ba + l0bs = 6.7–8.4 ns`) & quadratic `B2` send (`swf + rec + snd = 9.9–11.1 ns`).
    - **`1,1,1` `--md-ramp` (`5×2 ps`, `leeloo` `sm_89`):** STO (`300 -> 5000 K`): `s32w05_base` `blown=1` (`2000 fs / 5000 K`), `dag_s1_s32w05` `blown=3`, `ms1_s2_base` `blown=1` (`1600 fs / 4060 K`, `rmin 0.288`), **`dag_s2_ms1s2` `blown=0`** (`rmin 1.4526 Å`, `fmax 21.55 eV/Å`); Water (`300 -> 2000 K`): **`5/5` clean `blown=0`** (`s32c02w_base` `rmin 0.7206 / fmax 15.71 / 573.4 s`, `dag_w1_cw035` `0.7890 / 14.41 / 568.6 s`, `dag_w3_dag250` `0.7773 / 15.20 / 573.2 s`, `ms1_w2_base` `0.7903 / 14.14 / 521.1 s`, `dag_w2_cw035` `0.7763 / 16.66 / 522.3 s`).
    - Initial **`ms1_v2_bench_sm_89`** (`leeloo`, before constant+SMEM `W1` head optimization, `69,120` STO): `ms1v2a_sto_36` `FP32 parity E=0.0874, F=21.3111` (FP16 diff `0.1875 meV/A`); `ms1v2a_sto_38` `E=0.0656, F=19.1763` (FP16 diff `0.1625 meV/A`); caught `bwd_recv` `dc_g` placement bug on `quad=1` & `W1` global read bottleneck -> fixed cleanly (`Half8` `56–80 r / 0 spills` on fwd+head+recv+l0, rebuilt & uploaded).
  - **`MS1` Screen 2b v2 (`Half8` `d_l0` + `uint4 __ldg`, `69,120`-atom STO, `leeloo` `sm_89`):**
    - `rcS=3.6, rc=3.6`: `FD 1.267e-5 | FP16 1.181e-7`, **`graph = 6.978 ns/atom-step`** (`l0f 0.573 + swf 1.299 + head 1.580 + rec 1.211 + snd 1.504 + l0ba 0.184 + l0bs 0.981`); `rcS=3.8, rc=3.8`: **`7.073 ns`**; `rcS=3.6, rc=4.0`: **`8.136 ns`**.
  - **Exact-NVE `U1-Water` r-RESPA in `loupt_ws_md.cuh` (`loupt_ws_respa_sm89`, `O(N)` cell-hash H₂O pairing, `0` spills, GLIBC CLEAN):**
    - Built-in FP64 FD assert PASSED: `FD max|an-fd| = 1.185e-10` (`81k`) and `5.914e-11` (`331,776`).
    - **`81,000`-atom (`5,5,5`) `10 ps` NVE on `leeloo` (`p3u1_s32c02w_u1.loupt`, `dt_in = 0.5 fs`):** `k=0` (`s32c02w`, `20,000` steps) `whole_md = 12.944 ns / eff_inner = 12.944 ns` (`dE = +0.0177 meV/at`); `k=1` `13.977` (`-0.0020`); `k=2` `15.801 / eff 7.901 ns` (`1.64×`, `+0.0067`); **`k=3`** (`6,667` steps, `dt_out = 1.5 fs`) `17.449 / eff 5.816 ns` (**`2.23×`**, `dE = +0.0244 meV/at`); `k=4` (`dt_out = 2.0 fs`) `18.703 / eff 4.676 ns` (`2.77×`, `+0.0878`, `T 288.9->290.5 K`); `k=5` (`dt_out = 2.5 fs`) `20.073 / eff 4.015 ns` (`+0.4734`).
    - **`331,776`-atom (`8,8,8`) Whole-MD Speed on `leeloo` (`300` outer steps):** `k=0` (`s32c02w`) `13.505 ns` (`dE -0.0020`); `k=1` `13.855` (`-0.0027`); `k=2` `15.462 / eff 7.731 ns` (`1.75×`, `+0.0064`); **`k=3`** `17.104 / eff 5.701 ns` (**`2.37×`**, `dE -0.0052`); **`k=4`** `18.587 / eff 4.647 ns` (**`2.91×`**, `dE -0.0127`); **`k=5`** `19.796 / eff 3.959 ns` (**`3.41×`**, `dE +0.0164`). B200 calibrated from `s32c02w` (`3.811 ns`) -> **`~1.61 ns/eff-inner` at `k=3`**!
    - **`331,776`-atom (`8,8,8`) `k=3` Skin Sweep (`leeloo`):** `2.50/0.85/0.40` -> `17.187 / eff 5.729 ns` (`force_skin 11.577`, `reb 3.838`, `dE -0.0056`); **`3.00/1.05/0.50`** -> **`17.139 / eff 5.713 ns`** (`force_skin 12.141`, `reb 3.179`, `dE -0.0053`, **best**); `3.40/1.25/0.55` -> `17.506 / eff 5.835 ns` (`force_skin 12.651`, `reb 2.985`, `dE -0.0051`). (`k_md_fill_outer_bin` already default-enabled in `loupt_ws_md.cuh`).
    - **`U1-Water` Residual Training (Wave `wave_next`) & r-RESPA (`loupt_ws_respa_sm89`, `murphy` `sm_89`):**
      - **`u1_s31n20w`** (`murphy`, `3188.1 s`, `12,888` params, `U1-Water` intra residual): **`valid_F = 18.166 / test_F = 18.202 / close_F = 78.898 meV/Å`** (`E = 0.108 / 0.101`, `S = 0.109 / 0.106`; `r16: 18.181 / 18.222 / 78.866`, `e0 refit: 0.130 / 0.112`) — **new best Water accuracy across all tested models**, beating full `s31n20w` (`18.60 / 18.74`) by `-0.43 / -0.54 meV/Å` while enabling exact-NVE r-RESPA.
        - r-RESPA (`3.00/1.05/0.50` skin): `k=0` `s31n20w` `81k` `35.031 kernel / 40.737 whole_md` (`10 ps dE=+0.0073`), `331k` `35.290 / 40.216` (`dE=-0.0020`); **`k=2`** (`dt=1.0 fs`): `81k` `10 ps eff 22.240 ns` (`dE=+0.0204`), `331k` `eff 21.739 ns` (`1.85×`, `dE=+0.0082`); **`k=3`** (`dt=1.5 fs`): `81k` `10 ps` (`6,667` steps) **`eff 15.382 ns`** (`whole_md 46.145`, `dE=+0.0544`), `331k` **`eff 15.018 ns`** (**`2.68×`**, `dE=-0.0039`); `k=4` (`dt=2.0 fs`): `81k` `10 ps eff 11.975 ns` (`dE=+0.1109`), `331k` `eff 11.639 ns` (`3.46×`, `dE=-0.0116`, `dev 1.811`).
      - **`u1_dag_s31n20w`** (`coraline` `sm_86`, `5461.4 s`, `12,888` params, `U1-Water` + `dag250` residual): **`valid_F = 18.031 / test_F = 18.120 / close_F = 69.589 meV/Å`** (`E = 0.096 / 0.103 / 0.232`, `S = 0.1276 / 0.1187 / 0.1953`; `r16 e0: 0.097 / 0.103 / 0.234`, `0` overflow) — **new all-time Water record across eq + E + S + close_F** (`-9.31 meV/Å` on `close_F` vs `u1_s31n20w`, `-0.57 / -0.62` vs `s31n20w`) with `2.68×` exact-NVE r-RESPA (`leeloo` `k=3`: `81k 10 ps` `eff 14.796 ns` `dE=+0.040`, `331k` `eff 14.537 ns` `dE=-0.004`).
      - **`u1_s32w07w`** (`leeloo`, `1414.5 s`, `10,276` params, `U1-Water` intra residual): **`valid_F = 24.679 / test_F = 24.992 / close_F = 78.770 meV/Å`** (`E = 0.267 / 0.192`, `S = 0.448 / 0.439`, `r16: 24.680 / 24.993 / 78.764`, `0` overflow) — **beats full `s32w07w` (`25.168 / 25.458`) by `-0.49 / -0.47 meV/Å` on equilibrium Water** while enabling exact-NVE r-RESPA.
        - r-RESPA (`3.00/1.05/0.50` skin): `k=0` `s32w07w` `81k` `20.477 kernel / 25.474 whole_md` (`10 ps dE=+0.0002`), `331k` `21.497 / 25.997` (`dE=-0.0024`); **`k=2`** (`dt=1.0 fs`): `81k` `10 ps eff 14.468 ns` (`dE=+0.0056`), `331k` `eff 14.385 ns` (`1.81×`, `dE=+0.0042`); **`k=3`** (`dt=1.5 fs`): `81k` `10 ps` (`6,667` steps) **`eff 10.125 ns`** (`whole_md 30.374`, **`dE=+0.0031`**), `331k` **`eff 10.075 ns`** (**`2.58×`**, `dE=-0.0028`, `dev 0.502`); `k=4` (`dt=2.0 fs`): `81k` `10 ps eff 7.999 ns` (`dE=+0.1105`), `331k` `eff 7.882 ns` (`3.30×`, `dE=-0.0077`).
      - **`u1_dag_s32w07w`** (`murphy` `sm_89`, `2125.3 s`, `10,276` params, `U1-Water` + `dag250` residual): **`valid_F = 24.533 / test_F = 24.686 / close_F = 76.482 meV/Å`** (`E = 0.195 / 0.169`, `S = 0.483 / 0.468`, `r16: 24.534 / 24.685 / 76.473`, `0` overflow) — improves eq, `E` (`-27%/-12%`), and `close_F` (`-2.29`) over `u1_s32w07w` with exact-NVE r-RESPA (`leeloo` `k=3`: `81k 10 ps` `eff 9.819 ns` `dE=+0.003`, `331k` `eff 9.799 ns` `dE=-0.005`).
      - **`u1_dag_s32c02w`** (`coraline` `sm_86`, `1398.2 s`, `4,246` params, `U1-Water` + `dag250` residual): **`valid_F = 31.224 / test_F = 31.470 / close_F = 85.453 meV/Å`** (`E = 0.291 / 0.223`, `S = 0.435 / 0.409`, `r16: 31.225 / 31.473 / 85.438`, `0` overflow) — cuts `E` & `S` vs `p3u1_s32c02w_u1` (`E 0.381/0.215, S 0.555/0.530`) while enabling `5.81 ns/eff-inner` exact-NVE r-RESPA (`leeloo` `k=3`: `81k 10 ps` `eff 5.848 ns` `dE=+0.024`, `331k` `eff 5.813 ns` `dE=-0.006`).
      - **`sf_u1_wat_l3_48`** (`coraline` `sm_86`, `1808.2 s`, `1.205 s/ep`, `11,812` params, `U1-Water`, `B2-R lmax=3 rc=4.8/3.3`): **`valid_F = 24.425 / test_F = 24.660 / close_F = 76.780 meV/Å`** (MAE `18.860 / 18.979 / 27.023`; `E = 0.281 / 0.201 / 0.328`, `S = 0.4601 / 0.4451 / 0.4943`, `r16: 24.423 / 24.661 / 76.781`, `0` overflow) — beats `u1_dag_s32w07w` (`24.533 / 24.686`, `lmax=2`) and `s32w07w` (`25.168 / 25.458`) while supporting exact-NVE `k=3` r-RESPA.
      - **`u1_dag_s32w10w`** (`murphy` `sm_89`, `4727.0 s`, `12,312` params, `U1-Water` + `dag250` residual, `--H2 32` `rc=5.5/3.6`): **`valid_F = 18.156 / test_F = 18.189 / close_F = 77.068 meV/Å`** (MAE `13.943 / 13.953 / 21.923`; `E = 0.103 / 0.107 / 0.292`, `S = 0.0956 / 0.0915 / 0.1907`, `r16: 18.156 / 18.190 / 77.053`, `r16 e0: 0.103 / 0.107 / 0.292`, `0` overflow) — finishes Wave 3 `100%`, cutting equilibrium Water stress by `-25%` (`0.1276/0.1187 -> 0.0956/0.0915`) relative to `u1_dag_s31n20w`.
    - **`S-D` Pair-Cutoffs on `B2-R` Water (`jobs_wave_next.txt`, negative confirmation):**
      - **`sd_wat_pair_26_36`** (`murphy`, `577.0 s`, `5,746` params, `HH=2.6, OH=3.6, OO=4.8`, no tail): **`valid_F = 55.685 / test_F = 56.138 / close_F = 99.343 meV/Å`** (`E = 0.768 / 0.594`, `S = 1.057 / 1.018`) — confirms `S-D` pair-cutoffs remain rejected on `B2-R` (`31.17 -> 55.69 meV/Å`).
      - **`sd_wat_pair_30_40`** (`coraline`, `769.8 s`, `5,746` params, `HH=3.0, OH=4.0, OO=4.8`, no tail): **`valid_F = 44.058 / test_F = 44.713 / close_F = 86.513 meV/Å`** (`E = 0.472 / 0.323`, `S = 0.616 / 0.598`) — still `+12.9 meV/Å` worse than full `s32c02w`, closing `S-D`.
    - **`S-F` (`lmax=3`, `--k3-paths 3`) Short-Range STO Screen (`jobs_wave_next.txt`):**
      - **`sf_sto_l3_36`** (`murphy`, `1968.6 s`, `4,735` params, `rc=3.6 Å`, `15.31` edges/at, `lmax=3, C=8, K2=6, K3=6, H=16, H2=0, Cm=2, Cv=1, b2r`): **`valid_F = 9.693 / test_F = 6.948 meV/Å`** (`E = 0.072 / 0.027`, `S = 0.203 / 0.164`; `r16`: `9.696 / 6.952`) — **STRONG PASS (`-47% / -49%` vs `lmax=1` `ms1_s1` `18.17 / 13.56` at identical `rc=3.6 Å`)**, breaking `< 10 meV/Å` valid at `15.3` edges/atom (`4,735` params, `H2=0`).
      - **`sf_sto_l3_38_c16`** (`coraline`, `3389.0 s`, `15,098` params, `rc=4.5/3.8 Å`, `29.74` edges/at, `lmax=3` upgrade of `s32w09`): **`valid_F = 6.231 / test_F = 4.211 meV/Å`** (`E = 0.043 / 0.016`, `S = 0.087 / 0.090`; `r16`: `6.231 / 4.210`, `e0`: `0.042 / 0.017`) — beats `lmax=2` `s32w09` (`6.757 / 4.611`) by **`-7.8% / -8.7%`** at the same `4.5/3.8 Å` cutoffs.
      - **`sf_fmr2b5_l3`** (`leeloo` `sm_89`, `2632.0 s`, `15,113` params, `lmax=3`, `B2-R + FMR-3` on `sto/train.xyz`): **`valid_F = 5.585 / test_F = 3.912 meV/Å`** (MAE `4.038 / 2.991`; `E = 0.030 / 0.018`, `S = 0.0454 / 0.0680`; `r16: 5.584 / 3.912`, `e0 refit: 0.029 / 0.017`, `0` overflow) — **new Wave 3 STO equilibrium leader**, breaking `< 4.0 meV/Å` on `teacher-test` and beating `sf_sto_l3_38_c16` (`6.231 / 4.211`) by **`-0.646 / -0.299 meV/Å`**.
    - **Melt-Data Retraining (`train_melt.xyz`, `jobs_wave_next.txt`):**
      - **`melt_s32w05`** (`murphy`, `2237.3 s`, `2,559` params): **`valid_F = 23.031 / test_F = 19.369 meV/Å`** (`E = 0.182 / 0.141`, `S = 0.341 / 0.093`; `r16`: `23.034 / 19.376`). **`1,1,1` `300 -> 5,000 K` `--md-ramp` (`5×2 ps`, `murphy`):** **`blown=0`** (`5/5` blocks survived, `10,000` steps, `rmin 1.4684 Å`, `fmax 19.7530 eV/Å`, `67.3 s`).
      - **`melt_dag_s32w05`** (`leeloo` `sm_89`, `2602.2 s`, `2,559` params, `sto_train_melt_dag250.xyz`): **`valid_F = 22.144 / test_F = 18.494 meV/Å`** (`E = 0.181 / 0.168`, `S = 0.4444 / 0.0959`; `r16`: `22.148 / 18.499`, `0` overflow) — `-0.887 / -0.875 meV/Å` vs `melt_s32w05` (`23.031 / 19.369`) from adding 250 DAgger frames. **`1,1,1` `300 -> 5,000 K` `--md-ramp` (`5×2 ps`, `leeloo`):** **`blown=0`** (`5/5` blocks survived, `10,000` steps, `rmin 1.4702 Å`, `fmax 20.8119 eV/Å`, `72.2 s`).
      - **`melt_fmr2b5`** (`leeloo` `sm_89`, `6481.6 s`, `13,065` params): **`valid_F = 7.345 / test_F = 5.641 meV/Å`** (`E = 0.065 / 0.024`, `S = 0.1380 / 0.1179`; `r16`: `7.345 / 5.639`, `0` overflow; `e0 refit: 0.079 / 0.031`) — only `+1.35 / +1.50 meV/Å` vs equilibrium `fmr2b5`, while cutting `melt_s32w05` (`23.031 / 19.369`) by `~3.1× / 3.4×`. **`1,1,1` `300 -> 5,000 K` `--md-ramp` (`5×2 ps`, `leeloo`):** **`blown=0`** (`5/5` blocks survived, `10,000` steps, `rmin 1.3556 Å`, `fmax 21.6785 eV/Å`, `151.0 s`).
      - **`melt_dag_fmr2b5`** (`murphy` `sm_89`, `8003.2 s`, `5.335 s/ep`, `13,065` params, `sto_train_melt_dag250.xyz`): **`valid_F = 7.041 / test_F = 5.410 meV/Å`** (MAE `5.304 / 4.213`; `E = 0.036 / 0.036`, `S = 0.0903 / 0.0711`; `r16: 7.044 / 5.415`, `r16 e0: 0.043 / 0.064`, `0` overflow) — improves `-0.304 / -0.231 meV/Å` and cuts stress `-35% / -40%` vs `melt_fmr2b5`. **`1,1,1` `300 -> 5,000 K` `--md-ramp` (`5×2 ps`, `leeloo`):** **`blown=0`** (`5/5` blocks survived, `10,000` steps, `rmin 1.4275 Å`, `fmax 20.9333 eV/Å`, `155.1 s`).
    - **`LOUPT_WS` `sm_89` `ptxas -v` Register/Spill Audit & `-DLOUPT_WS_SPILL_FIX` (`loupt_ws.cuh`, `loupt_ws_spill_sm89` `GLIBC [CLEAN]`):** Baseline (`E4=1`): `k_ws_a3_bwd_dg_l1<4,0,4,16,8,32>` `548 B` st / `368 B` ld (`488/428`, `168r`, `112 B` stk), `k_ws_l1_bwd<2/3,1,1/2,true>` `76/92/72` (`96r`), `k_ws_l1_bwd<2/3,0,1/2,...,true>` `28/40/16` (`64r`), `k_ws_l1_bwd_l2<2,0,2,...,8,false>` `8/16/8` (`96r`). Under `#ifdef LOUPT_WS_SPILL_FIX` (default off; relaxing `WS_A3BDG_MINB` at `C=16`, `WS_L1B1_MINB` on `PAIR_RTAB`, and `WS_L1B_MINB` at `NB=8`), all `86` modified entries drop to **`0/0/0` spills (`0 B` stack)** in `ptxas -v`. **`leeloo` `sm_89` A/B (`loupt_ws_respa_sm89` vs `loupt_ws_spill_sm89`, 300-step graph MD):** `s32w06` `15.319 -> 15.331` (`whole_md 18.155 -> 18.175`), `s32w05` `6.474 -> 6.489` (`9.160 -> 9.184`), `s31n20w` `33.340 -> 33.364` (`38.199 -> 38.294`), `s32w07w` `20.802 -> 20.839` (`25.286 -> 25.307`) -> **KEEP OFF** (higher occupancy beats zero spills by `0.01–0.04 ns/at`).
    - **`--l1-lmax1-z 38` (Per-Species `lmax=1` Mask on Layer 1) `float64 --gradcheck` Cleared (`bin_lmax1/loupt_f64_gc`, STO):** After fixing `loupt.cu:1934` (`l >= 2 && l1_lmax1_m` without `q16 >= 0` guard), 5/5 clean gradchecks passed: `Case 1` (`nb=4 --no-zbl --basis-r2 0 --softnorm 1 --gc-h 1e-6`: `rot 7.96e-13`, `F 1.21e-6`, `V 1.40e-5`, `pgrad 8.57e-7` PASS), `Case 2` (`--softnorm 0 --q16 0`: `pgrad 1.15e-6` PASS), `Case 3` (`--basis-r2 1 --gc-h 1e-5`: `F 4.03e-5/6.90e2`, `V 1.33e-2/1.15e5`, `pgrad 6.66e-6` PASS), `Test B` (`s32w06-like --layer2 V --nb 12 --l0 6 --q16 0`: `F[159,0] 9.69e-7`, `F 1.48e-4/2.06e3`, `V 6.75e-4/9.45e3`, `pgrad 8.08e-7` PASS), and `Test C2` (`old GC1 --nb 4 --nb2 4 --rad-rank 2`: `F[159,0] 2.92e-6`, `F 2.92e-6`, `V 1.38e-4`, `pgrad 7.85e-6` PASS). (`Test A` failed identically WITH and WITHOUT `--l1-lmax1-z 38` due to `nb=12` + `q16=0` random-weight FD scale `max|F| > 1e3`.)
      - **`lmax1_sr_s32w06`** (`leeloo` `sm_89`, `838.4 s`, `0.559 s/ep`, `6,850` params, `B2-V`, `--l1-lmax1-z 38`): **`valid_F = 9.676 / test_F = 7.396 meV/Å`** (`E = 0.117 / 0.098`, `S = 0.0874 / 0.0792`; `r16 e0: 0.117 / 0.098`, `0` overflow) — **`+1.521 / +1.677 meV/Å` regression** vs `s32w06` (`8.155 / 5.719`), failing the `<= +0.3` gate because `B2-V` lacks a Layer-2 quadrupole channel to recover Sr's cuboctahedral `l=2` distortion.
      - **`lmax1_sr_s32w09`** (`coraline` `sm_86`, `2026.8 s`, `1.351 s/ep`, `13,050` params, `B2-R`, `--l1-lmax1-z 38`): **`valid_F = 6.773 / test_F = 4.717 meV/Å`** (`E = 0.027 / 0.018`, `S = 0.0508 / 0.0466`; `r16 e0: 0.028 / 0.017`, `0` overflow) — **`+0.201 / +0.178 meV/Å`** vs `s32w09` (`6.572 / 4.539`, `+0.016 / +0.106` vs `6.757 / 4.611`), **PASSING `<= +0.3 meV/Å`** because `B2-R` recovers Sr's missing L1 quadrupole on Layer 2.
      - **`lmax1_sr_sf_l3`** (`leeloo` `sm_89`, `2055.9 s`, `1.371 s/ep`, `15,098` params, `B2-R lmax=3`, `--l1-lmax1-z 38`): **`valid_F = 6.458 / test_F = 4.384 meV/Å`** (MAE `4.652 / 3.359`; `E = 0.036 / 0.011`, `S = 0.0780 / 0.0978`; `r16 e0: 6.457 / 4.384`, `E 0.036 / 0.011`, `0` overflow) — **`+0.227 / +0.173 meV/Å`** vs `sf_sto_l3_38_c16` (`6.231 / 4.211`), **PASSING `<= +0.3 meV/Å`** while even improving energy (`0.043/0.016 -> 0.036/0.011`) and `valid_S` (`0.087 -> 0.078`). Both `B2-R` runs (`lmax=2` and `lmax=3`) pass `<= +0.3 meV/Å`, unlocking a `LOUPT_WS` per-species `lmax=1` kernel fast path for Sr!
    - **`S-I` Molten Salt (`Cl,K,Li,Na`, `N=216`, `600` epochs, `jobs_wave_extra.txt`):**
      - **`si_ms_ctrl_rc65`** (`murphy`, `91.1 s`, `5,920` params, 1L `rc=6.5 Å`): **`valid_F = 26.927 / test_F = 26.385 meV/Å`** (`E = 0.591 / 0.641`, `S = 0.0802 / 0.0826`; `r16`: `27.092 / 26.576`).
      - **`si_ms_ang45`** (`murphy`, `91.0 s`, `rc=6.5, rc_ang=4.5`): **`valid_F = 35.472 / test_F = 34.800 meV/Å`** (`E = 0.813 / 0.754`, `S = 0.1778 / 0.1739`; `+8.55` vs control).
      - **`si_ms_ang38`** (`murphy`, `91.1 s`, `rc=6.5, rc_ang=3.8`): **`valid_F = 43.577 / test_F = 43.267 meV/Å`** (`E = 1.243 / 1.303`, `S = 0.2996 / 0.3217`; `+16.65` vs control — strong angular signal past `4.5 Å`).
      - **`ms_b2r_rc55`** (`murphy`, `480.8 s`, `16,072` params, `B2-R rc=5.5/4.5, q16=0`): **`valid_F = 23.384 / test_F = 23.289 meV/Å`** (`E = 0.531 / 0.532`, `S = 0.1002 / 0.0992`; `r16: 23.385 / 23.290`, `0` overflow) — **beats 1L `si_ms_ctrl_rc65` (`26.927 / 26.385`) by `-3.54 / -3.10 meV/Å`** at `16.6` vs `27.8` edges/at!
      - **`fmr_ms_rb45_pack20_iter2`** (`coraline` `sm_86`, `1034.8 s`, `16,092` params, `B2-R rc=6.5, rb=4.5, PACK20 iter=2`): **`valid_F = 14.895 / test_F = 14.927 meV/Å`** (`E = 0.328 / 0.417`, `S = 0.0845 / 0.0648`; `r16: 14.895 / 14.927`, `0` overflow) — cuts force error by **`-36.3%`** vs `ms_b2r_rc55` (`23.384 / 23.289`) and **`-44.7%`** vs 1L `si_ms_ctrl_rc65` (`26.927 / 26.385`).
      - **`fmr_ms_l3_rb45_pack20_iter2`** (`leeloo` `sm_89`, `932.2 s`, `1.554 s/ep`, `18,652` params, `B2-R lmax=3 rc=6.5, rb=4.5, PACK20 iter=2`): **`valid_F = 14.137 / test_F = 14.052 meV/Å`** (MAE `11.048 / 10.968`; `E = 0.392 / 0.357`, `S = 0.0968 / 0.0857`; `r16: 14.137 / 14.052`, `r16 e0: 0.392 / 0.357`, `0` overflow) — **new Molten Salt record**, beating `lmax=2` (`14.895 / 14.927`) by **`-0.758 / -0.875 meV/Å` (`-5.1% / -5.9%`)**.
      - **`fmr_ms_rb45_scalar_iter2`** (`coraline` `sm_86`, `962.6 s`, `16,088` params, `B2-R rc=6.5, rb=4.5, scalar iter=2`): **`valid_F = 20.206 / test_F = 20.389 meV/Å`** (`E = 0.517 / 0.491`, `S = 0.1575 / 0.1546`; `r16: 20.206 / 20.389`, `0` overflow) — beats `ms_b2r_rc55` (`23.384 / 23.289`) by `-3.18 / -2.90`, while `PACK20` beats scalar by **`-5.31 / -5.46 meV/Å`** (`-26.3% / -26.8%`).
      - **`sf_ms_l3_rc55`** (`coraline` `sm_86`, `957.1 s`, `18,632` params, `B2-R lmax=3 rc=5.5/4.5`): **`valid_F = 22.573 / test_F = 22.674 meV/Å`** (`E = 0.455 / 0.449`, `S = 0.1317 / 0.1319`; `r16: 22.572 / 22.675`, `0` overflow) — `-0.81 / -0.62` vs `lmax=2` `ms_b2r_rc55` (`23.384 / 23.289`), while `rc=6.5` `fmr_ms_rb45_pack20_iter2` (`14.895 / 14.927`) remains far stronger.
    - **`HEA` (`Mo,Nb,Ta,W`, `N=250`, `600` epochs, `jobs_wave_extra.txt`):**
      - **`hn1_l3_rc50`** (`murphy`, `149.3 s`, `10,848` params, `B2-V`, `lmax=3, rc=5.0/4.6`): **`valid_F = 61.861 / test_F = 60.772 meV/Å`** (`T300 = 27.817`, `T1200 = 50.185`, `T2400 = 90.488 meV/Å`; `E = 0.520 / 0.471`, `S = 0.373 / 0.391`).
      - **`hea_b2r_l2_rc46`** (`murphy`, `363.1 s`, `16,072` params, `B2-R`, `lmax=2, rc=4.6/4.2`): **`valid_F = 80.141 / test_F = 76.432 meV/Å`** (`T300 = 31.604`, `T1200 = 58.010`, `T2400 = 122.080`).
      - **`hea_b2r_l3_rc50`** (`murphy`, `682.2 s`, `18,632` params, `B2-R`, `lmax=3, rc=5.0/4.6`): **`valid_F = 67.316 / test_F = 64.315 meV/Å`** (`T300 = 28.891`, `T1200 = 51.499`, `T2400 = 100.536 meV/Å`; `E = 0.556 / 0.692`, `S = 0.503 / 0.483`; `wave_extra` `7/7` complete on `murphy`).
      - **`fmr_hea_l3_rb46_iter2`** (`leeloo` `sm_89`, `901.4 s`, `18,652` params, `B2-R lmax=3, rc=5.5, rb=4.6, iter=2`): **`valid_F = 66.935 / test_F = 64.498 meV/Å`** (`T300 = 29.242`, `T1200 = 51.890`, `T2400 = 99.465 meV/Å`; `E = 0.467 / 0.460`, `S = 0.4905 / 0.4729`; `r16: 66.939 / 64.499`, `0` overflow) — slightly improves `valid_F` (`-0.38`), `T2400` (`-1.07`), and `E/S` over `hea_b2r_l3_rc50`, while `hn1_l3_rc50` (`B2-V`, `61.861 / 60.772`) still leads HEA.
    - **Post-Wave-3 Parts C–E (`leeloo` `sm_89`):**
      - **`1,1,1` `300 -> 5,000 K` `--md-ramp` (`5×2 ps`):** `melt_dag_s32w05` (**`blown=0`**, `rmin 1.4702 Å`, `fmax 20.81 eV/Å`, `72.2 s`) and `melt_dag_fmr2b5` (**`blown=0`**, `rmin 1.4275 Å`, `fmax 20.93 eV/Å`, `155.1 s`) hold `100%` solid through `5,000 K`; non-melt models blow `5/5` blocks at `3,590–4,765 K` (`dag_s6_s32w09_dag250`, `dag_s7_fmr2b3_dag250`, `sf_fmr2b5_l3`, `lmax1_sr_s32w09`, `lmax1_sr_s32w06`, `lmax1_sr_sf_l3`).
      - **`#2` + `A9` Top-3 STO Committee Datasets (`distill_work/`):** `sf_fmr2b5_l3` (`6.721`), `dag_s7_fmr2b3_dag250` (`7.507`), and `dag_s3_fmr2b5_dag250` (`7.365`) form a `6.324 meV/Å` (`E=0.042`) ensemble -> built `sto_train_distill50.xyz` (`366` frames, `alpha=0.50`) and `sto_train_a9_fd.xyz` (`366` base + `730` probes from `365/366` pairs, `probe max|F| med=2.89 / max=31.77 eV/Å`, `comm std med=8.88 / max=432.01 meV/Å`).
      - **`LOUPT_WS` shape check (Part E):** `S-F` (`lmax=3`) and `4`-species Molten Salt `FMR-3` report `LOUPT_WS=1: unsupported model shape` (custom `WS` paths needed if promoted).
    - **TC-Edge (`TCE1`/`TCE2` v3/v4) Pure Tensor-Core Kernel Verification (`tce_bench_v4`, `tce_train_v3`, `leeloo` `sm_89` & `coraline` `sm_86`, `0` spills, `GLIBC [CLEAN]`):**
      - Fixed `tce_pack_b` transpose bounds (`tce_kernels.cuh`), `MODE=1` `sm_G1` zeroing + odd/padded smem bank-conflict elimination + `VG_A/B` & `QG_A/B` lookup tables + `cudaSharedmemCarveoutMaxShared` (`tce_kernels_v2.cuh`), and inter-warp `sm_U[2]` union overlap (`tce_kernels.cuh` & `tce_kernels_v2.cuh`).
      - **Bit-Exact MMA-vs-FP32 Parity (`18/18` PASS `< 0.5 meV/Å` on `sm_89`):**
        - STO `rc=3.8` (`69k`): `TCE2-F32 MODE=0 / 1`: `E=0.0547 / 0.1084 meV/at`, **`F_rms = 0.1044 / 0.1290 meV/Å`** (`FD 8.34e-4 / 7.74e-4`); `TCE2-H2 MODE=0 / 1`: **`0.1179 / 0.1344 meV/Å`**; `TCE1 MODE=0 / 1`: **`0.1044 / 0.1290 meV/Å`**. (`sm_86`: `TCE2-F32 0.1044 / 0.1290`, `TCE2-H2 0.1167 / 0.1338`.)
        - STO `rc=4.5` (`--init-scale 0.1`): `TCE1 / TCE2-F32 / TCE2-H2 MODE=0`: `0.0005 meV/Å`, `MODE=1`: `0.0008 meV/Å`.
        - Water (`N=648`, `30` frames, `--init-scale 0.1`): `MODE=0` (`rc=4.2`): `E=0.0004 meV/at | F_rms = 0.0009 meV/Å`; `MODE=1` (`rc=4.5`): `E=0.0010 meV/at | F_rms = 0.0013 meV/Å` across `TCE1`, `TCE2-F32`, and `TCE2-H2`.
      - **7-Kernel Benchmark (`graph ns/at`, `sm_89` / `sm_86`, `TCE2-F32`):**
        - STO `rc=3.8` (`69,120`): `MODE=0` **`28.676 ns/at`** (`sm_86`: `35.658`; down from `40.306` via `l0f=0.887 l0m=0.931 l1f=1.974 head=15.252 l1b=6.504 l0mb=1.821 l0b=1.544`; `TCE2-H2` **`27.783 ns/at`**); `MODE=1` **`47.131 ns/at`** (`sm_86`: `64.011`; `l0f=1.420 l0m=1.436 l1f=3.636 head=27.536 l1b=7.221 l0mb=3.676 l0b=2.411`). `head` remains `53–58%` of step time -> target of `TCE3` multi-warp rewrite.
        - STO `rc=4.5` (`69k`): `MODE=0` `34.242` (`H2: 31.958`), `MODE=1` `52.954` (`H2: 51.477`); Water (`81k`): `MODE=0 rc=4.2` `35.211` (`H2: 32.583`), `MODE=1 rc=4.5` `57.930` (`H2: 55.172`).
      - **`tce_train_v3` `float64 --gradcheck` (`4/4` PASS on `sm_89` & `sm_86`):** STO `M=0/1` `F_err=3.48e-9 / 2.51e-9, P_rel=2.52e-7 / 3.56e-5`; Water `M=0/1` `F_err=9.36e-9 / 2.81e-8, P_rel=3.81e-8 / 1.41e-7` (`sm_89`).
      - **80-Epoch STO Smoke Checkpoints + `10 ps` NVE (`N=2560`, `10,000` steps, `dt=1.0 fs`, `T0=600 K`, `leeloo`):** `sto_smoke_m0` (`18.9 s`, `valid_F=24.510`) **`dE = +0.0280`** (`F32`) / **`+0.0481`** (`H2`) `meV/at`; `sto_smoke_m1` (`25.9 s`, **`valid_F=18.950 meV/Å`**) **`dE = +0.0441`** (`F32`) / **`+0.0222`** (`H2`) `meV/at` (`4/4 < 0.05 meV/at` PASS).
      - **`TCE3` (`tce_bench_v5_sm_89`, 4-warp cooperative `head`, `0` spills, `GLIBC [CLEAN]`, `leeloo`):** STO `rc=3.8` `TCE3-H2 M=0` **`22.058 ns/at`** (`head 9.563`), `TCE3-F32 M=1` **`34.792 ns/at`** (`head 15.115`, **`-45.2%`** on `head` vs `TCE2` `27.594`); STO `rc=4.5` `TCE3-H2 M=0/1` **`26.221 / 39.011 ns/at`**; Water `TCE3-H2 M=0(4.2)/M=1(4.5)` **`26.573 / 42.942 ns/at`**; `10 ps` NVE PASS on `tce_sto_m0_38` (`+0.0169 / +0.0158 meV/at`) & `tce_sto_m1_38` (`+0.0477 / +0.0117 meV/at`).
      - **Wave 4 STO Training (`w4_tce_pool`, `25,924` params, `murphy`/`leeloo` `sm_89`):**
        - `01_tce_sto_m0_38` (`M=0, rc=3.8`, `357.0 s`): `valid_F = 20.636 / test_F = 15.973 meV/Å` (`E=0.055/0.075`, `S=0.239/0.131`).
        - `02_tce_sto_m1_38` (`M=1, rc=3.8`, `482.2 s`): **`valid_F = 13.401 / test_F = 10.018 meV/Å`** (`E=0.055/0.054`, `S=0.126/0.142`).
        - `03_tce_sto_m1_45` (`M=1, rc=4.5`, `732.8 s`, EMA): **`valid_F = 9.413 / test_F = 6.906 meV/Å`** (`E=0.031/0.018`, `S=0.077/0.048`).
        - `04_tce_sto_m0_45` (`M=0, rc=4.5`, `481.6 s`, RAW; EMA `valid_E=0.054, F=12.783`): `valid_F = 12.782 / test_F = 9.522 meV/Å` (`E=0.423/0.333`, `S=0.273/0.079`).
        - `05_tce_sto_m1_36_45` (`M=1, rc0=3.6, rc1=4.5`, `711.1 s`, EMA): `valid_F = 11.824 / test_F = 8.541 meV/Å` (`E=0.043/0.028`, `S=0.071/0.086`).
      - **`TCE4` (`tce_bench_v6_sm_89`, Lane-per-Atom SIMT `l0m`/`head`/`l0mb`, `0` spills, `GLIBC [CLEAN]`, `leeloo`):**
        - `head_v4` (`168r, 17.4 KB`) beats `TCE3 head_v3` by **`-17.6%` to `-21.7%`** across all 4 systems: STO `3.8` `M=0/1` **`7.909 / 12.374`** (`TCE3 9.596 / 15.144`), STO `4.5` `M=0/1` `7.874 / 12.382`, Water `4.2 M=0` `7.648`, Water `4.5 M=1` `11.738` (`TCE3 14.991`).
        - However, `l0m_v4` (`1.77 / 2.46 ns/at`) & `l0mb_v4` (`5.55 / 8.52 ns/at`) regressed `1.7×–3.1×` vs `TCE3` Tensor-Core `l0_mix_v2` (`0.93/1.44` `l0m`, `1.80/3.66` `l0mb`), making end-to-end `TCE4` (`25.158 / 38.364` STO `3.8`, `29.178 / 42.357` STO `4.5`, `29.450 / 46.154` Water) slower overall than `TCE3`. Reason: `l0_mix_v4` uses `168` regs & `20×` `get_din0` calls whereas `v2` uses 16-atom `mma.sync`; `head_v3`'s bottleneck is 16-thread SMEM `atomicAdd` contention (`348`/atom) -> solved in `TCE4-Rad` via All-TC + Zero-Atomic 128-thread invariant backprop.
        - `6/6` `10 ps` NVE (`N=2560, 10k, dt=1.0 fs, 600 K`) PASS (`dE <= +0.0388 meV/at`): `tce_sto_m0_38` `+0.0223` (`F32`) / `+0.0239` (`H2`), `tce_sto_m1_38` `+0.0388` / `+0.0335`, `tce_sto_m1_45` `+0.0073` / `+0.0190` `meV/at`.
      - **`TCE-Rad` (`54,020` params, `Wrad0/1` degree-11 Chebyshev + 10 `vQv` + 4 `Tr(Q^3)` + 2-layer `64->32->1` head + `--w-e-tail 400` ramp):**
        - `float64 --gradcheck`: `5/5` PASS (`3` STO `F_err <= 5.41e-9, P_rel <= 2.00e-5` + `2` Water `F_err <= 1.41e-8, P_rel <= 1.77e-6`).
        - **`00b_tce_rad_gc_and_m0_38`** (`M=0, rc=3.8`, `624.0 s`, EMA): **`valid_F = 16.421 / test_F = 11.902 meV/Å`** (`E=0.054/0.070`, `S=0.168/0.125`) — beats `TCE1 M=0 3.8` (`20.636 / 15.973`) by **`-20.4% / -25.5%`**.
        - **`00c_tce_rad_sto_m1_38`** (`M=1, rc=3.8`, `743.9 s`, EMA): **`valid_F = 11.018 / test_F = 7.769 meV/Å`** (`E=0.029/0.023`, `S=0.110/0.123`) — beats `TCE1 M=1 3.8` (`13.401 / 10.018`) by **`-17.8% / -22.4%`** and clears `kyb0` (`11.3`) / `ms1v2b_sto_38` (`14.68`) at `rc=3.8 Å`.
        - **`00d_tce_rad_sto_m1_45`** (`M=1, rc=4.5`, `1096.6 s`, EMA): **`valid_F = 7.369 / test_F = 5.239 meV/Å`** (`E=0.030/0.028`, `S=0.044/0.038`) — beats `TCE1 M=1 4.5` (`9.413 / 6.906`) by **`-21.7% / -24.1%`**.
        - **`00e_tce_rad_wat_m1_45`** (Water, `M=1, rc=4.5, --w-stress 30 --w-e-tail 400`, `2815.6 s`, EMA): **`valid_F = 23.151 / test_F = 23.367 / close_F = 80.021 meV/Å`** (`E=0.298/0.237/0.331`, `S=0.404/0.385/0.416`) — beats `s32c02w` (`31.174 / 31.245 / 79.647`) by **`-25.7% / -25.2%`** on equilibrium Water and clears `ms1_w1` (`32.391`).
        - **`00i_u1_tce_rad_wat_m1_45`** (`U1-Water` residual + DAGGER `790` frames, `M=1, rc=4.5, --w-stress 30 --w-e-tail 400`, `murphy`, `4118.3 s`, EMA): **`valid_F = 21.969 / test_F = 22.079 / close_F = 80.831 meV/Å`** (`E=0.337/0.272/0.327`, `S=0.408/0.377/0.389`) — improves equilibrium Water further by `-1.18/-1.29 meV/Å` while enabling `3–4×` `U1` r-RESPA timestepping.
        - **`00f_tce_rad_sto_m1_38_dag`** (`M=1, rc=3.8, --w-e-tail 400`, `1247.0 s`, EMA): **`valid_F = 10.287 / test_F = 7.646 meV/Å`** (`E=0.036/0.028`, `S=0.129/0.101`) — breaks `10.5 meV/Å` at `16 edges/at` (`rc=3.8 Å`).
        - **`00g_tce_rad_sto_m1_45_dag`** (`M=1, rc=4.5, --w-e-tail 400`, `1772.9 s`, EMA): **`valid_F = 7.019 / test_F = 5.215 meV/Å`** (`E=0.031/0.021`, `S=0.068/0.087`).
      - **`TCE-Rad-TS` (`"TCE2RTS1"`, `60,996` params, two-scale `rc0=rc1=3.8`, scalar-only `rc_long=5.5` + `pair_p[12]`):**
        - **`00ac_tce_rad_ts_gc` `float64 --gradcheck` (`3/3` PASS):** STO `M=0` (`F_err=2.72e-9, S_err=1.27e-11, P_rel=2.91e-7`), STO `M=1` (`F_err=3.95e-9, S_err=6.40e-11, P_rel=3.82e-6`), Water `M=1` (`F_err=5.69e-9, S_err=5.84e-11, P_rel=1.10e-6`). Queued `00j/00k` (STO `M=1,0`) and `00l` (Water `M=1`).
        - **`00j_tce_rad_ts_sto_m1_38_55`** (`M=1, rc0=rc1=3.8, rc_long=5.5, --w-e-tail 400`, `1437.3 s`, EMA): **`valid_F = 6.785 / test_F = 4.570 meV/Å`** (`valid_E=0.027 / test_E=0.014`, `valid_S=0.092 / test_S=0.066`) — beats `TCE-Rad rc=3.8` (`00c` `11.02/7.77`) by **`-38% / -41%`** AND beats `TCE-Rad rc=4.5` (`00g` `7.02/5.22`, `00d` `7.37/5.24`) with only `16` directional neighbors!
        - **`00k_tce_rad_ts_sto_m0_38_55`** (`M=0, rc0=rc1=3.8, rc_long=5.5, --w-e-tail 400`, `1180.0 s`, EMA): **`valid_F = 9.674 / test_F = 6.602 meV/Å`** (`valid_E=0.038 / test_E=0.078`, `valid_S=0.195 / test_S=0.047`) — `M=0` Two-Scale beats `TCE-Rad M=0` (`16.42/11.90`) by **`-41%/-45%`** AND beats `TCE-Rad M=1 3.8` (`11.02/7.77`)!
        - **`00ae_bench_tce_rad_ts` (`tce_rad_ts_bench_sm_89`, `0` spills, `GLIBC [CLEAN]`, `leeloo`):** `6/6` parity PASS (`0.0001–0.0002 meV/Å`, `E=0.0001 meV/at`), `6/6` FD PASS (`1.20e-2` STO / `4.20e-2` Water). Benchmarks (`rc0=rc1=3.8, rcL=5.5`): STO `69k` `M=0 H2` **`38.817 ns/at`** (`l0f 2.370 + longf 4.766 + l0m 1.359 + l1f 4.328 + head 8.596 + l1b 8.457 + l0mb 2.316 + l0b 2.860 + longb 4.120`), STO `69k` `M=1 F32/H2` **`50.288 / 50.761 ns/at`** (`l0f 3.312 + longf 4.795 + l0m 1.614 + l1f 6.104 + head 13.547 + l1b 9.111 + l0mb 4.224 + l0b 3.754 + longb 4.112`), Water `81k` `M=1 H2` **`53.741 ns/at`** (`longf 5.830 + longb 5.357`). Note: untrained `--init-scale 0.5` synthetic NVE diverges (`T -> 5041 K`, non-repulsive random weights -> must run NVE on trained `00j` ckpt); `longf+longb` (`8.91 ns/at` STO) & `head` (`13.55 ns/at` M1) targeted by `TCE7` Cubic Hermite LUT + `head_v3` double-buffering/max-SMEM carveout.
        - **`00ag_bench_tce7_rad_ts` (`TCE7-Rad-TS`, `pair_p` symmetrization + `2*(c_rad+vp)` fix verified, `0` spills, `GLIBC [CLEAN]`, `leeloo`):** Trained `00j` (`tce_rad_ts_sto_m1_38_55.tce`): `REF(vs ref) E=0.0267 meV/at F=6.7848 meV/Å` (exact match to `00j`), `MMA-vs-REF` `E=0.0096 meV/at`, `F_rms = 0.5621 / 0.5749 meV/Å` (`F32/H2`), FD `2.276e-03 eV/Å`, **`10 ps` NVE PASS (`+0.0277` F32 / `+0.0338 meV/at` H2)**! Synthetic `6/6` FD PASS (`5.89e-05..6.53e-05 eV/Å`), parity (`0.0006–0.0012 meV/Å`). Benchmarks (`rc0=rc1=3.8, rcL=5.5`): STO `69k` `M=0 F32/H2` **`30.346 / 29.377 ns/at`** (`longf 2.837, longb 2.858`), `M=1 F32/H2` **`40.985 / 40.919 ns/at`** (`l0f 1.974, longf 2.835, l0m 1.588, l1f 4.058, head 13.543, l1b 7.664, l0mb 4.128, l0b 2.693, longb 2.825`), Water `81k` `M=1 F32/H2` **`45.354 / 44.241 ns/at`** (`longf 3.234 + longb 3.682`).
      - **`TCE4-Rad`, `TCE5-Rad`, `TCE6-Rad` (`00ad`), & `TCE7-Rad` (`00af`) (`leeloo` `sm_89`, `0` spills, `GLIBC [CLEAN]`):**
        - `head_v3` Zero-Atomic (`29.3 KB` smem, `72r`) cuts `head` `-22.4% / -16.8%` vs `TCE3` (`9.56 -> 7.42 ns/at` `M=0`, `15.12 -> 12.57 ns/at` `M=1`). `TCE4-Rad` & `TCE5-Rad-V3` pass `6/6` `10 ps` NVE (`+0.0164`..`+0.0336` `TCE4`, **`+0.0037` / `-0.0035 meV/at`** `TCE5-V3`), FD (`<= 4.02e-3 eV/Å`), and parity (`F_rms <= 0.660` STO trained, `<= 0.0002 meV/Å` ref).
        - `TCE4/5` (`graph ns/at`, STO `3.8` `69k` / STO `4.5` `69k` / Wat `4.2|4.5` `81k`): `TCE4-Rad-H2 M=0` `27.365` / `35.488` / `29.165` (`F32` `28.199`/`36.663`/`31.000`); `M=1` `42.957` (`F32 41.823`) / `53.346` (`F32 52.192`) / `48.661`. `TCE5-Rad-DG` (`Dual-Gather`) passed NVE (`+0.012..+0.037 meV/at`) cleanly, but `l1b` regressed `3.0–3.6×` (`18.7–46.6 ns/at`, graph `39.5–85.6`) vs `l1b_v2`.
        - **`TCE6-Rad` (`00ad`, SMEM `Wrad0_T`/`Wrad1_T` + streaming Chebyshev):** `4/4` `10 ps` NVE PASS (`+0.0123`, `+0.0138`, `+0.0392`, `+0.0314 meV/at`), trained parity `0.430–0.623 meV/Å`. Cut `l1f` `-34%/-42%` (`4.37/6.15` vs `6.55/10.50` on STO `3.8`), giving `graph ns/at`: STO `3.8` `M0 F32/H2 = 28.227 / 27.744`, `M1 F32/H2 = 39.520 / 40.331`; STO `4.5` `M0 H2 = 32.959`, `M1 F32/H2 = 45.643 / 46.049`; Water `M0/M1 H2 = 33.746 / 54.277`.
        - **`TCE7-Rad` (`00af`, `K=64` Cubic Hermite LUT + `head_v3` double-buffer, `48–125r`):** `4/4` `10 ps` NVE PASS (`+0.0237`, `+0.0156`, `+0.0182`, `+0.0345 meV/at`), FD `3.51e-3 eV/Å`, trained parity `0.434–0.626 meV/Å`, synthetic `0.0001–0.0002 meV/Å`. **Beats BOTH `TCE6-Rad` AND `TCE3` end-to-end:** STO `3.8` `69k` **`M0 H2 = 21.699 ns/at`** (`F32 23.256`; `l0f 1.222, l0m 0.950, l1f 2.648, head 7.527, l1b 5.914, l0mb 1.816, l0b 1.861` vs `TCE3 22.058`), **`M1 F32/H2 = 34.331 / 34.390 ns/at`** (`l0f 1.961, l0m 1.442, l1f 4.599, head 12.629, l1b 7.731, l0mb 3.667, l0b 2.614` vs `TCE3 34.792/35.548`); STO `4.5` `M0/M1 H2 = 27.305 / 40.152`; Water `4.2 M0 / 4.5 M1 H2 = 29.050 / 47.992`.
        - **`00m_tce_rad_ts_sto_m1_38_55_dag`** (`TCE-Rad-TS`, STO DAgger `616` frames, `rc0=rc1=3.8, rc_long=5.5`, `murphy`, `2488.1 s`, `60,996` params, EMA): **`valid_F = 6.300 / test_F = 4.414 meV/Å`** (`valid_E=0.027 / test_E=0.018`, `valid_S=0.052 / test_S=0.065`) — new STO `M=1` best at `3.8/5.5`!
        - **`00n_tce_rad_ts_sto_m1_36_55`** (`TCE-Rad-TS`, `rc0=rc1=3.6, rc_long=5.5`, `murphy`, `1448.9 s`, `60,996` params, EMA): **`valid_F = 6.757 / test_F = 4.682 meV/Å`** (`valid_E=0.035 / test_E=0.013`, `valid_S=0.064 / test_S=0.085`).
        - **`00l_tce_rad_ts_wat_m1_38_55`** (`TCE-Rad-TS`, Water `540` frames, `rc0=rc1=3.8, rc_long=5.5, --w-stress 30`, `leeloo`, `3902.4 s`, `60,996` params, EMA): **`valid_F = 25.330 / test_F = 25.364 / close_F = 78.937 meV/Å`**, `E = 0.365 / 0.240 / 0.382 meV/at`, **`S = 0.207 / 0.194 / 0.235 GPa`** (~2× tighter stress & better energy/close force vs `00i` `S=0.408/0.377/0.389`, trading equilibrium `test_F` `22.08 -> 25.36` at shorter `rc1=3.8`). Queued `00o` (`Water 4.2/5.5`) and `00p` (`STO 3.6/5.5 DAgger`).
        - **`TCE8` Diagnostic (`00ah` / `00ai` on `murphy`, `sm_89`, `0` spills, `GLIBC [CLEAN]`):** `l0_mix_bwd_v3` (2-warp cooperative `64` thr, `80–96r`) was a strong win (`l0mb` `2.668` on `TCE-Rad M1`, `3.337` on `TCE-Rad-TS M1`), whereas stripping `+8`/`+1` SMEM bank padding in `head_v4` (`+~2.0 ns/at` regression, plus `__half pre1` pushing `tce_rad_ts_sto_m0_38_55` F32 NVE to `+0.0517 meV/at`) and 2× LUT recompute in `l1_bwd_v6` were slower than `head_v3` + `l1_bwd_v5`.
        - **`TCE8.5` Ablation (`00aj` on `leeloo`) & Mode-Dispatched Final (`00ak` on `leeloo`, `sm_89`, `0` spills, `GLIBC [CLEAN]`):**
          - Keeping `l0_mix_bwd_v3` + `l1_bwd_v5` and building bank-padded FP32 `head_fwd_bwd_v5` (`29.3 KB` `M1` / `21.1 KB` `M0`, `72–77r`, 2-tile batched `W1` barriers, zero interior Step-8 `__syncthreads()`) revealed in `00aj` that `head_v5` wins cleanly on `MODE=0` (`7.52 -> 7.22`, `8.79 -> 8.37 ns/at`) while `head_v3` wins on `MODE=1` (`12.62 vs 13.40`, `13.65 vs 14.45 ns/at`), so final `TCE8.5` (`v2_mode = 13/14`) dispatches `MODE == 0 ? head_v5 : head_v3` + `l0_mix_bwd_v3` + `l1_bwd_v5`.
          - **`00ak_bench_tce85_final` Same-GPU Shootout (`leeloo` `sm_89`):** Beats `TCE7` across every system (`10/10` parity/FD/10 ps NVE passed in `00aj` `dE=+0.0088..+0.0354 meV/at`, and `3/3` final trained NVE passed in `00ak` `dE=+0.0135, +0.0204, +0.0406 meV/at`):
            - `TCE8.5-Rad` (`H2`, vs `TCE7-H2`): STO `69k M=0 3.8` **`21.233 ns/at`** (`head 7.158, l0mb 1.612` vs `TCE7 21.579` / `TCE3 22.058`), STO `69k M=1 3.8` **`33.245 F32 / 33.285 H2 ns/at`** (`l0mb 3.653 -> 2.611`, vs `TCE7 34.384`), STO `69k M=1 4.5` **`39.359 ns/at`** (`vs 40.148`), Water `81k M=0 4.2` **`28.521 ns/at`** (`vs 28.971`), Water `81k M=1 4.5` **`47.228 ns/at`** (`vs 47.843`).
            - `TCE8.5-Rad-TS` (`H2`, two-scale `rcL=5.5`, vs `TCE7-TS-H2`): STO `69k M=0 3.8/5.5` **`29.143 ns/at`** (`head 8.749 -> 8.365, l0mb 2.340 -> 2.068`, vs `29.673`), STO `69k M=1 3.8/5.5` **`40.354 ns/at`** (`l0mb 4.161 -> 3.254`, vs `41.086`), STO `69k M=1 3.6/5.5` **`40.076 F32 / 40.167 H2 ns/at`** (`vs 40.854`), Water `81k M=1 3.8/5.5` **`43.912 ns/at`** (`vs 44.514`), Water `81k M=1 4.2/5.5` **`49.429 ns/at`** (`vs 50.038`).
            - `00o_tce_rad_ts_wat_m1_42_55` (`leeloo`, `4162.768 s`, `60,996` params, EMA): `valid_F = 22.878311 / test_F = 22.983713 / close_F = 73.598681 meV/Å`, `E = 0.304474 / 0.211024 / 0.364733`, `S = 0.144006 / 0.142088 / 0.185213 GPa`.
            - `00p_tce_rad_ts_sto_m1_36_55_dag` (`murphy`, `2439.568 s`, `60,996` params, EMA): `valid_F = 6.531910 / test_F = 4.571867 meV/Å`, `E = 0.024529 / 0.019568`, `S = 0.070527 / 0.073091 GPa`.
            - Legacy base runs:
              - `06_tce_sto_m0_38_dag` (`leeloo`, `586.387 s`, `25,924`, EMA): `valid_F = 19.807248 / test_F = 15.876294 meV/Å`, `E = 0.105538 / 0.141800`, `S = 0.258108 / 0.096892 GPa`.
              - `07_tce_sto_m1_38_dag` (`murphy`, `832.990 s`, `25,924`, EMA): `valid_F = 13.044181 / test_F = 9.962472 meV/Å`, `E = 0.043726 / 0.026354`, `S = 0.133790 / 0.139738 GPa`.
              - `08_tce_sto_m1_45_dag` (`murphy`, `1213.907 s`, `25,924`, RAW): `valid_F = 8.765599 / test_F = 6.673108 meV/Å`, `E = 0.433734 / 0.405867`, `S = 0.081146 / 0.046071 GPa`.
              - `11_tce_wat_m0_42` (`murphy`, `1084.517 s`, `25,924`, EMA): `valid_F = 35.410665 / test_F = 35.767539 / close_F = 87.780932 meV/Å`, `E = 0.415 / 0.295 / 0.483`, `S = 0.272 / 0.248 / 0.298 GPa`.
              - `12_tce_wat_m1_45` (`leeloo`, `1616.890 s`, `25,924`, EMA): `valid_F = 28.016294 / test_F = 27.992966 / close_F = 191.364511 meV/Å`, `E = 0.329 / 0.227 / 0.535`, `S = 0.094 / 0.097 / 0.353 GPa`.
              - `13_u1_tce_wat_m1_45` (`murphy`, `2428.832 s`, `25,924`, EMA): `valid_F = 25.018716 / test_F = 25.157351 / close_F = 96.453888 meV/Å`, `E = 0.276 / 0.228 / 0.321`, `S = 0.142 / 0.126 / 0.239 GPa`.
            - Completed two-scale wave (`00q`–`00t`, `60,996` params, EMA):
              - `00q_u1_tce_rad_ts_wat_m1_42_55` (`murphy`, `6356.373 s`, `60,996`, EMA): `valid_F = 22.047028 / test_F = 22.124084 / close_F = 82.559218 meV/Å`, `E = 0.380648 / 0.276148 / 0.316226`, `S = 0.150136 / 0.145695 / 0.223165 GPa`.
              - `00r_tce_rad_ts_sto_m0_38_55_dag` (`leeloo`, `2670.193 s`, `60,996`, EMA): `valid_F = 8.912569 / test_F = 6.322613 meV/Å`, `E = 0.036156 / 0.065145`, `S = 0.167590 / 0.049734 GPa`.
              - `00s_tce_rad_ts_sto_m1_40_55_dag` (`leeloo`, `2902.831 s`, `60,996`, EMA): `valid_F = 6.094874 / test_F = 4.269671 meV/Å`, `E = 0.025820 / 0.019738`, `S = 0.051017 / 0.045516 GPa`.
              - `00t_u1_tce_rad_ts_wat_m1_45_55` (`murphy`, `6668.853 s`, `60,996`, EMA): `valid_F = 20.921956 / test_F = 21.015497 / close_F = 76.148568 meV/Å`, `E = 0.329085 / 0.255447 / 0.331389`, `S = 0.161415 / 0.148601 / 0.209248 GPa`.
            - **`TCE9` / `TCE9.1` (`v2=15/16` Chunked L2-resident `ct=864` + `head_v6` + `STG.128` + `TCE_LUT_KL=64` + `TRANS_LONG` + `long_bwd_v3`, uncontended `murphy` `sm_89` vs `TCE8.5` in `00am_bench_tce9_clean`):**
              - `TCE9-Rad-H2` (`ct=864` vs `TCE8.5-Rad-H2` / `TCE9U-H2` unchunked): STO `69k M=0 3.8` **`18.283 ns/at`** (`-14.6%` vs `21.405`; `head 7.144 -> 5.702, l1b 5.962 -> 5.190`), STO `69k M=1 3.8` **`28.645 ns/at`** (`-15.2%` vs `33.765`; `l1f 4.692 -> 4.161, head 12.799 -> 9.731, l1b 7.787 -> 6.543`), STO `69k M=1 4.5` **`34.927 ns/at`** (`vs 39.703`), Water `81k M=0 4.2` **`25.503 ns/at`** (`vs 28.472`), Water `81k M=1 4.5` **`42.352 ns/at`** (`vs 47.010`). Sweep on STO `69k M=1 3.8`: `ct=432` `29.031`, `ct=864` **`28.669`**, `ct=1440` `29.739`, `ct=2160` `31.735`, Unchunked `TCE9U` `30.896 ns/at`.
              - `TCE9-Rad-TS-H2` (`ct=864` vs `TCE8.5-Rad-TS-H2` / `TCE9U-TS-H2`): STO `69k M=0 3.8/5.5` **`25.565 ns/at`** (`-11.7%` vs `28.951`; `head 8.309 -> 6.452, longb 2.802 -> 2.118`), STO `69k M=1 3.8/5.5` **`35.167 ns/at`** (`-12.6%` vs `40.240`; `head 13.675 -> 10.390, l1b 7.769 -> 6.809, longb 2.757 -> 2.109`), STO `69k M=1 3.6/5.5` **`34.921 ns/at`** (`-13.0%` vs `40.135`), Water `81k M=1 3.8/5.5` **`39.214 ns/at`** (`-10.6%` vs `43.866`), Water `81k M=1 4.2/5.5` **`44.401 ns/at`** (`-10.3%` vs `49.499`).
              - Parity / FD / 10 ps NVE (`00al` & `00am` all pass): `TCE9-Rad-H2` STO `3.8` (`F_rms=0.5426, dE=+0.0190`), `TCE9-Rad-TS-H2` STO `3.8/5.5` (`F_rms=0.7347, dE=+0.0461`), STO `3.6/5.5` (`F_rms=0.5689, dE=+0.0450`), Water `4.2/5.5` (`F_rms=0.5870, dE=+0.0208`); `TCE9U-H2` STO `3.8` (`F_rms=0.5410, dE=+0.0163`) & TS STO `3.8/5.5` (`F_rms=0.7327, dE=+0.0291 meV/at`).
  - **`A8` Sparse Triplet Tables as Residual (CLOSED NEGATIVE, `screen_a8.cpp`, CPU):**
    - 336 linear UF3-style pair (`rc=4.5 Å`, 48 B-splines) + motif-symmetric triplet (`rc=3.4 Å`, 288 features) fitted by Ridge (`lambda = 1e-2..500`, central FD `max|an-fd| = 7.227e-09`) on frozen `s32w06` & `s32w17` residuals: `s32w06` `valid 8.155 -> 8.154` (`test 5.719 -> 5.717`), `s32w17` `7.731 -> 7.734` (`5.359 -> 5.361`) -> closes `0%` of gap -> **KILLED**.
  - **`P3` & `U1-Water` Conservative Residual Generation (`make_p3_residuals.py`, `jobs_p3_res.txt`):**
    - Joint `(F, w_s * S)` normal-equation fits verified `< 6e-8 eV/Å` FD force and `< 3e-11 eV/Å³` FD stress exactness across:
      - `U1-Water` (`mol_id:I:1` across all `540` `train_aug` & `48` `close_test` frames): valid `F: 860.58 -> 270.61 meV/Å`, `S: 2.735 -> 1.181 meV/Å³`.
      - `U1-Water + P3` (`qH=0.490`, `C^1` linear core below `0.85 Å`): valid `F -> 191.16 meV/Å`, `S -> 0.771 meV/Å³`, `close_test F: 1048.9 -> 283.1 meV/Å`.
      - `STO P3` (`q=(0.50, 2.93, -1.14)`): valid `F: 637.43 -> 202.09 meV/Å`, `S: 20.651 -> 1.185 meV/Å³`.
    - Completed `6/6` `worker_p3.sh` queue (`leeloo` + `murphy`; **`P3` KILLED on both systems**):
      - **`p3u1_s32c02w_u1`** (`leeloo`, `764.7 s`, `4,246` params): **`valid_F = 31.445 / test_F = 31.508 / close_F = 80.827 meV/Å`** (`E = 0.381 / 0.215`, `S = 0.555 / 0.530`) vs `s32c02w` full baseline (`31.174 / 31.245 / 79.647`) — neutral on forces (`+0.27`), confirming `s32c02w`'s ~31 meV/Å floor is intermolecular rather than O–H intramolecular stretch (`U1-Water` leaves `43.67 fs` residual timescale — see `U4` below).
      - **`p3u1_s32c02w_u1p3`** (`leeloo`, `764.6 s`, `4,246` params): **`valid_F = 32.162 / test_F = 32.361 / close_F = 78.369 meV/Å`** (`E = 0.265 / 0.264`, `S = 4.105 / 4.117`) — slight `-1.28 meV/Å` gain on `close_F` (`79.65 -> 78.37`) but `+0.99 meV/Å` regression on equilibrium `valid_F` and `+3.5 meV/Å³` stress degradation.
      - **`p3u1_ms1w1_u1`** (`leeloo`, `844.0 s`, `5,330` params): **`valid_F = 32.248 / test_F = 32.695 / close_F = 99.639 meV/Å`** vs `ms1_w1` full (`32.391 / 32.864 / 81.081`) — `-0.14 / -0.17` equilibrium, `+18.56` regression on `close_F`.
      - **`p3_s32w05_p3`** (`murphy`, `629.2 s`): **`valid_F = 32.170 / test_F = 25.430 meV/Å`** vs full `s32w05` (`17.565 / 13.030`, `~1.83–1.95×` worse).
      - **`p3_ms1s2_p3`** (`murphy`, `621.0 s`): **`valid_F = 31.099 / test_F = 24.827 meV/Å`** vs full `ms1_s2` (`17.257 / 12.995`, `~1.80–1.91×` worse).
      - **`p3_s32w09_p3`** (`murphy`, `1279.3 s`, `13,050` params): **`valid_F = 16.438 / test_F = 12.789 meV/Å`** (`E = 0.074 / 0.044`, `S = 0.160 / 0.171`) vs full `s32w09` (`6.572 / 4.539`, **`~2.5–2.8×` worse**). Rigid fixed-charge DSF residuals consistently hurt STO by `1.8–2.8×` and regress Water stress/close-contact, so `P3` is cleanly closed out.
    - **`U4 + U1-Water` Residual Force Timescale Audit (Water NVT `300 K`, 10 triplets, `eps = 0.001 fs`):**
      - Exact analytic `U1-Water` intra (`check_u1_u4.py`, `c_intra` fit `max err 5.42e-13`): `RMS(F_intra) = 0.7618 eV/A`, `RMS(dF_intra/dt) = 0.5062 eV/(A*fs)`, **`tau_intra = 9.46 fs`**.
      - Evaluating `p3u1_s32c02w_u1` on the same 10 triplets (`u4_u1_res_test.bin`): **`RMS(F_res) = 0.2649 eV/A`**, **`RMS(dF_res/dt) = 0.0381 eV/(A*fs)` (`13.3×` slower than intra!)**, **`tau_res = 43.67 fs`** (`tau_res / tau_intra = 4.617×`, far above `2.50×` gate!). Unlike `U4` outer-shell splitting, subtracting the cheap `10`-term intramolecular Morse+angle potential leaves **100% of the neural network** (short + long range!) on the **`43.67 fs`** manifold — ideal for `0.5 fs` analytic inner + `1.5–2.0 fs` neural outer exact-NVE r-RESPA on non-reactive Water (`3–4×` speedup).
  - **`MS1` Screen 2 & 2b Kernel Benchmarks (`ms1_bench.cu`, `ms1_full_bench.cu`, `69,120`-atom STO, `sm_89`):**
    - Implemented 4-kernel core (`k_ms1_fwd_sweep`, `k_ms1_head`, `k_ms1_bwd_recv`, `k_ms1_bwd_send`): `0` LUT loads (Horner `r^2` poly in smem), `16 B` `half8` sender packet, `<= 24` accs/lane, undirected symmetric CSR `bwd_send` (`-r_ij`). After rewriting `k_ms1_head` from `64` threads (bank-conflicted SMEM) to `4` lanes/atom (`256` threads/block, register+warp-shuffle MLP):
      - `rc = 3.60 Å` (`avg_edges = 14.56`): `FD CHECK max|an-fd| = 1.295e-06` (`rel 1.295e-03`), **`graph = 3.281 ns/atom-step`** (`fwd 0.714 + head 1.023 + recv 1.043 + send 1.143`, down from `5.228 ns` with `head 2.243 ns` -> **`-37.2%`**).
      - `rc = 3.80 Å` (`avg_edges = 14.56`): `FD CHECK max|an-fd| = 1.383e-05` (`rel 1.383e-02`), **`graph = 3.330 ns/atom-step`** (`fwd 0.708 + head 0.985 + recv 1.008 + send 1.100`, down from `5.276 ns` -> **`-36.9%`**).
    - **Screen 2b End-to-End 7-Kernel Conservative `L0 + Main + Head + Bwd + L0-Bwd` (`ms1_full_bench.cu`, `sm_89` & `sm_86`, GLIBC CLEAN):**
      - Added table-free `k_ms1_l0_fwd` (`56r / 0 spills`), `k_ms1_l0_bwd_atom` (`60r / 0 spills`), and undirected `k_ms1_l0_bwd_sweep` (`64r / 0 spills`; `head 56r / 0 spills`, `fwd_sweep 64r / 0 spills`, `bwd_recv 64r / 0 spills`, `bwd_send 64r / 8B spills`):
      - `rcS=3.60, rc=3.60`: `FP32 max|an-fd| = 1.360e-05 | FP16 vs FP32 max|dF| = 1.144e-07`, **`graph = 7.682 ns/atom-step`** (`l0f 0.587 + swf 1.270 + head 1.615 + rec 1.200 + snd 1.537 + l0ba 0.289 + l0bs 1.484`).
      - `rcS=3.80, rc=3.80`: `FP32 max|an-fd| = 1.450e-05 | FP16 vs FP32 max|dF| = 8.725e-08`, **`graph = 7.648 ns/atom-step`** (`l0f 0.612 + swf 1.287 + head 1.615 + rec 1.200 + snd 1.512 + l0ba 0.289 + l0bs 1.463`).
      - `rcS=3.60, rc=4.00`: `FP32 max|an-fd| = 3.492e-06 | FP16 vs FP32 max|dF| = 1.225e-07`, **`graph = 9.011 ns/atom-step`** (`l0f 0.585 + swf 1.603 + head 1.628 + rec 1.556 + snd 2.103 + l0ba 0.323 + l0bs 1.535`).
      - Optimization headroom visible: restoring `0.71 ns` `swf` / `0.98 ns` register-only `head` + `Half8`-packed `d_l0` (`2` LDG.128 vs `4`) projects `~5.4 ns` on `sm_89`. Next: `ms1_train.cu` pure-CUDA trainer + `float64 --gradcheck`.
  - **`U5 Part 1` (`CH_TILE` `k_ws_b2r_bwd_f16` Register Tiling) & `U7 (E6)` (`LOUPT_WS_AUTOTUNE=1`) Verification (`331,776`-atom Water & `69,120`-atom STO, `leeloo` & `murphy` `sm_89`):**
    - **`U5 Part 1` (CLOSED NEGATIVE):** Splitting `q4d2Q1` `b2r_bwd` into `CH_TILE=1,2` double-traverses the `il2` neighbor list and recomputes edge geometry/radials:
      - At `4 blk/SM` (`64r`, `136 B` stack / `276ss+176sl` spills in `CH_TILE=2` on `leeloo`): `s31n20w` `a3b` `8.741 -> 21.222 ns` (`kernel 32.970 -> 46.094`, `whole_md 39.196 -> 55.478`, `dev 1.790`); `s32w10w` `a3b` `8.787 -> 21.389 ns` (`kernel 30.585 -> 43.851`, `dev 1.090`).
      - At `3 blk/SM` (`80r`, `0` spills in `CH_TILE=1`, `56 B` stack in `CH_TILE=2` on `murphy`): `s31n20w` `a3b` `8.991 -> 13.272 ns` (`kernel 33.935 -> 38.907`, `whole_md 40.208 -> 45.745`, `dev 1.790`); `s32w10w` `a3b` `9.012 -> 13.287 ns` (`kernel 31.281 -> 36.121`, `dev 1.090`). Even zero-spill `CH_TILE` loses by `+4.3 ns` on `a3b`, so `b2r_tile=0` (`122r`, `0` spills) remains strictly optimal.
    - **`U7 (E6)` (`LOUPT_WS_AUTOTUNE=1`, VERIFIED):** Automatically micro-benchmarks kernel flags at load and keeps fastest exact variant (`s31n20w`: `def=11.019 ms -> best=11.019 ms | b2r_tile=0`, `dev 1.791`, `kernel 33.432 ns`; STO `s31n05`: `def=0.841 ms -> best=0.841 ms | b2r_tile=0`, `dev 0.692`, `kernel 13.067 ns`).


### TCE10.1 — Verified Clean Shootout, Parity & 10 ps NVE (`murphy` RTX 4000 Ada `sm_89`, uncontended)
- **Changes vs TCE9.1 (`v2=20` H2 / `v2=19` F32):**
  - 3 SMEM warp races fixed over TCE10: (1) `head_v7` Step 6a moved `tce_ldmatrix_x4(a0/a1, &sm_X[0..1])` + `__syncthreads()` before `E_out`; (2) `head_v7` Step 8 (`MODE == 1`) `PV1T` Batch 0 added `__syncthreads()` after `tce_ldmatrix_x4(a_pv)` before `stg_pv` overwrites `sm_X`; (3) `l0_mix_bwd_v4` Step 9 (`MODE == 0`) added `__syncthreads()` before `wid == 0 && hi == 0` cross-dot accumulation on `sm_dwv`.
  - Binary/PTXAS gates: `GLIBC [CLEAN]` on all 4 binaries (`sm_86`/`sm_89`); `0` spills on all `TCE10.1` kernels (`k_tce_rad_l0_mix_fwd_v3<0>` has pre-existing `64 B` stack frame, `0` spills).
- **Parity & Conservative Gates (all PASS):**
  - Synthetic parity + FD (`8/8` PASS across `TCE-Rad` / `TCE-Rad-TS`, `MODE=0/1`, `F32`/`H2`): `F_rms = 0.0014..0.0051 meV/Å`, `FD <= 1.208e-4 eV/Å`.
  - Trained parity (`H2 v2=20` / `F32 v2=19`): STO Rad `0.5473` / `0.5174`, STO TS `0.7382` / `0.7205`, standalone Water TS (`tce_rad_ts_wat_m1_42_55.tce`) `0.5962` / `0.5296` (`u1` Water TS `0.2521` / `0.2433`) meV/Å.
  - 10 ps NVE (`< 0.05 meV/at` gate PASS):
    - STO Rad (`N=2560`, `10k @ 1.0 fs`, 600 K): `H2` `dE = +0.0049 meV/at` (`F32`: `+0.0225`).
    - STO TS (`N=2560`, `10k @ 1.0 fs`, 600 K): `H2` `dE = +0.0130 meV/at` (`F32`: `+0.0073`).
    - Standalone Water TS (`N=5184`, `20k @ 0.50 fs`, 300 K, `tce_rad_ts_wat_m1_42_55.tce`): `H2` `dE = +0.0249 meV/at` (`300.00 -> 290.12 K`), `F32` `dE = +0.0299 meV/at` (`300.00 -> 297.53 K`).
- **Clean Graph Shootout (`murphy` `sm_89`, `ct=864`, `TCE10.1-H2 v2=20` vs `TCE9.1 v2=16`):**
  - `TCE-Rad`: STO `69k M=0 3.8` **`16.357`** vs `18.342` (`-10.8%`), STO `69k M=1 3.8` **`24.076`** vs `28.669` (`-16.0%` | `l0f=1.956 l0m=0.938 l1f=3.868 head=7.142 l1b=6.219 l0mb=2.067 l0b=2.431`), STO `69k M=1 4.5` **`30.312`** vs `34.977` (`-13.3%`), Water `81k M=0 4.2` **`23.912`** vs `25.496` (`-6.2%`), Water `81k M=1 4.5` **`38.101`** vs `42.381` (`-10.1%`).
  - `TCE-Rad-TS`: STO `69k M=0 3.8/5.5` **`20.617`** vs `25.573` (`-19.4%` | `l0f=1.273 longf=1.568 l0m=0.759 l1f=2.707 head=5.022 l1b=5.068 l0mb=1.509 l0b=1.476 longb=1.980`), STO `69k M=1 3.8/5.5` **`28.724`** vs `35.172` (`-18.3%` | `l0f=1.947 longf=1.535 l0m=1.013 l1f=3.761 head=7.974 l1b=6.214 l0mb=2.394 l0b=2.518 longb=1.929`), STO `69k M=1 3.6/5.5` **`28.494`** vs `34.984` (`-18.6%`), Water `81k M=1 3.8/5.5` **`33.468`** vs `39.211` (`-14.6%`), Water `81k M=1 4.2/5.5` **`38.727`** vs `44.429` (`-12.8%`).


### TCE11.1 — Verified Clean Shootout, Parity & 10 ps NVE (`murphy` RTX 4000 Ada `sm_89`, uncontended)
- **Changes vs TCE10.1 (`v2=22` H2 / `v2=21` F32):**
  - `k_tce_rad_l0_fwd_v6` & `k_tce_rad_l1_fwd_v6_chunked`: `tce_pack_h8` `STS.128` shared writes + `tce_ldmatrix_x4_trans` direct MMA loads.
  - `k_tce_rad_head_fwd_bwd_v8`: closed-form symmetric Gram indexing (eliminated `SYM_VG`/`SYM_QG` byte lookups), 128-thread Phase 10 invariant adjoints, `<=24 KB` SMEM budget, and compile-time `tce_static_for` unrolling in `Pv1`/`Pq1`/`G1_SC`.
  - `k_tce_rad_l1_bwd_v9_chunked` (`__launch_bounds__(64, 10)`): retains `v7`'s 4x-coalesced `j0`/`j8` scatter pattern + `90–91` regs (`M=1`) / `64–71` regs (`M=0`) + `9216 B` (`M=1`) / `5632 B` (`M=0`) SMEM (`10 blk/SM`) while adding `STS.128` (`AT`), `STS.64` + streaming `LDS.128` (`dAT[16][M1+4]`), and `RED.E.ADD.F16x2` / `RED.E.ADD.F32` (`tce_red_add_h2` / `tce_red_add_f32`). (Retains `l0_mix_fwd_v3` w/ 0-stack `constexpr` `ai[8]`/`bi[8]`, `l0_mix_bwd_v4`, and `l0_bwd_v5`.)
  - Binary/PTXAS/SASS gates: `GLIBC [CLEAN]` on all 4 binaries (`sm_86`/`sm_89`); `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on all `TCE11.1` kernels; `cuobjdump` on `l1_bwd_v9_chunked<1, H2>` confirmed `0 ATOM`, `0 LDL/STL`, `8 RED.E.ADD.F16x2`, `9 RED.E.ADD.F32`, `16 LDS.128`, `17 STS.128`, `16 STS.64`.
- **Parity & Conservative Gates (all PASS on idle `murphy`):**
  - Synthetic parity + FD (`8/8` PASS, `--init-scale 0.3`): `Rad` `0.0010` (M=0) / `0.0013` (M=1) meV/Å; `Rad-TS` `0.0049` (M=0/M=1) meV/Å for both `F32` and `H2`; `FD <= 5.915e-5 eV/Å`.
  - Trained parity (`H2 v2=22` / `F32 v2=21`): STO Rad `0.5454` / `0.5173`, STO TS `0.7371` / `0.7204`, standalone Water TS (`tce_rad_ts_wat_m1_42_55.tce`) `0.5951` (repeat `0.5964`) / `0.5297` meV/Å.
  - 10 ps NVE (`H2 v2=22`, `< 0.05 meV/at` gate PASS):
    - STO Rad (`N=2560`, `10k @ 1.00 fs`, 600 K): `T: 600.00 -> 435.77 K | dE = +0.0146 meV/at`
    - STO TS (`N=2560`, `10k @ 1.00 fs`, 600 K): `T: 600.00 -> 437.19 K | dE = +0.0459 meV/at`
    - Water TS (`N=5184`, `20k @ 0.50 fs`, 300 K): `T: 300.00 -> 290.53 K | dE = +0.0244 meV/at`
- **Clean Graph Shootout (`murphy` `sm_89`, `ct=864`, `TCE11.1-H2 v2=22` vs `TCE10.1-H2 v2=20` vs `TCE9.1-H2 v2=16`):**
  - `TCE-Rad`:
    - STO `69k M=0 3.8`: **`14.748`** vs `16.272` (`-9.4%`) vs `18.894` (`-21.9%`) | `l0f=0.843 l0m=0.615 l1f=2.376 head=4.180 l1b=4.773 l0mb=1.220 l0b=1.325`
    - STO `69k M=1 3.8`: **`21.299`** vs `24.049` (`-11.4%`) vs `28.594` (`-25.5%`) | `l0f=1.174 l0m=0.963 l1f=3.266 head=6.545 l1b=5.490 l0mb=2.044 l0b=2.445`
    - STO `69k M=1 4.5`: **`27.145`** vs `30.234` (`-10.2%`) vs `34.886` (`-22.2%`) | `l0f=1.608 l0m=0.938 l1f=4.441 head=6.584 l1b=8.911 l0mb=2.076 l0b=3.201`
    - Water `81k M=0 4.2`: **`21.753`** vs `23.789` (`-8.6%`) vs `25.477` (`-14.6%`) | `l0f=1.322 l0m=0.578 l1f=3.728 head=4.150 l1b=9.026 l0mb=1.238 l0b=2.218`
    - Water `81k M=1 4.5`: **`34.219`** vs `37.991` (`-9.9%`) vs `42.338` (`-19.2%`) | `l0f=2.310 l0m=0.930 l1f=6.307 head=6.701 l1b=12.250 l0mb=2.103 l0b=4.216`
  - `TCE-Rad-TS`:
    - STO `69k M=0 3.8/5.5`: **`19.179`** vs `20.583` (`-6.8%`) vs `25.548` (`-24.9%`) | `l0f=0.895 longf=1.576 l0m=0.727 l1f=2.136 head=4.685 l1b=4.762 l0mb=1.530 l0b=1.551 longb=1.972`
    - STO `69k M=1 3.8/5.5`: **`25.902`** vs `28.630` (`-9.5%`) vs `35.143` (`-26.3%`) | `l0f=1.406 longf=1.559 l0m=1.045 l1f=3.103 head=6.877 l1b=5.561 l0mb=2.428 l0b=2.554 longb=1.961`
    - STO `69k M=1 3.6/5.5`: **`25.552`** vs `28.435` (`-10.1%`) vs `34.951` (`-26.9%`) | `l0f=1.394 longf=1.563 l0m=1.051 l1f=3.055 head=6.887 l1b=5.379 l0mb=2.422 l0b=2.520 longb=1.963`
    - Water `81k M=1 3.8/5.5`: **`30.169`** vs `33.249` (`-9.3%`) vs `39.105` (`-22.9%`) | `l0f=1.521 longf=1.968 l0m=1.038 l1f=3.883 head=6.942 l1b=7.561 l0mb=2.476 l0b=2.894 longb=2.507`
    - Water `81k M=1 4.2/5.5`: **`34.901`** vs `38.375` (`-9.1%`) vs `44.397` (`-21.4%`) | `l0f=1.931 longf=1.968 l0m=1.050 l1f=5.063 head=6.982 l1b=10.055 l0mb=2.480 l0b=3.523 longb=2.507`


### TCE12 — Verified Clean Shootout, Parity & 10 ps NVE (`murphy` RTX 4000 Ada `sm_89`, uncontended)
- **Changes vs TCE11.1 (`v2=24` H2 / `v2=23` F32):**
  - **Folded `(1-s(t))^2` Hermite LUT (`tce_build_cheb_hermite_folded_lut` -> `lut_w0_g`, `lut_w1_g`, `lut_pair_g`, `lut_long_g`):** Pre-folds the `w^2 = (1-s(t))^2` envelope directly into the cubic Hermite table (exact max error `7.38e-5` on `s >= 0.02`, K=64), eliminating per-edge `w`, `w2`, and `dw` envelope algebra in `l0_fwd_v7`, `l1_fwd_v7_chunked`, `l0_bwd_v7`, `l1_bwd_v10_chunked`, `ts_long_fwd_v4`, and `ts_long_bwd_v5`.
  - **`k_tce_rad_l0_fwd_v7`, `k_tce_rad_l0_mix_fwd_v4`, `k_tce_rad_l0_mix_bwd_v6`, `k_tce_rad_l0_bwd_v7`:** AoS `L0sc_h_aos` tile layout (`64`-byte / `1 uint4/thread` store in `l0_mix_fwd_v4` instead of scattered per-atom `L0sc` writes); `l0_mix_fwd_v4` skips reading back `d_L0sc` in `head_v9` via coalesced `__ldg(uint2)` per `tid`; `l0_bwd_v7` skips unused `phi[4]` (`<= 64` regs -> `16-18 blk/SM`).
  - **`k_tce_rad_head_fwd_bwd_v9`:** Register-cached invariants (`0 LDG.E.U8`, `11 BAR.SYNC` vs `16 BAR.SYNC` / `149 LDG.E.U8` in `v8`), vectorized `g1sc`/`L0sc_h_aos` transfers, explicit zero writes eliminating zero-fill barrier, and `#pragma unroll 1` Phase 1/9 warp-slot dispatch deduplication (`79.2–79.6 KB` code size M=1 / `65.8–66.0 KB` M=0 vs `127.9 KB` in `v8`; `78–80` regs; `15,872 B` M=0 / `24,512 B` M=1 SMEM).
  - **`k_tce_rad_l1_fwd_v7_chunked` & `k_tce_rad_l1_bwd_v10_chunked`:** Batched 12-radial `eval_h3` in `M=1` with explicit `kt=0` (`LDSM.x4`) + `if (any_hi)` (`LDSM.x2` + `@!P0 BRA`, avoiding if-conversion); `l1_bwd_v10` computes pre-folded `(c_rad, phi)` weights and fixes `89` regs (`M=1`) / `64` regs (`M=0`), `0 ATOM`, `0 LDL/STL`, `14 LDSM`.
  - **`k_tce_rad_ts_long_fwd_v4` & `k_tce_rad_ts_long_bwd_v5`:** Branchless species mask accumulation (`fmaf`) with folded `lut_long_g` (`54–56` regs, `0` spills); single-stream CUDA Graph topology matching `TCE11.1` (avoiding `s2` L2/atomic contention).
  - **Binary/PTXAS/SASS gates:** `GLIBC [CLEAN]` on all 4 binaries (`sm_86`/`sm_89`); `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on every `TCE12` kernel (`l0_bwd_v7` `64r`/`56r`, `l0_mix_bwd_v6<1>` `56r`/`9472 B`, `l1_bwd_v10<1>` `89r`/`8960 B`, `head_v9<1>` `78–79r`/`24512 B`, `l1_fwd_v7<1>` `96r`/`8192 B`, `l0_mix_fwd_v4<1>` `40–48r`/`8704–8960 B`, `l0_fwd_v7<1>` `56r`/`6144 B`, `long_fwd_v4` `55r`, `long_bwd_v5` `55–56r`/`128 B`).
- **Parity & Conservative Gates (all PASS on idle `murphy`):**
  - Synthetic parity + FD (`8/8` PASS, `--init-scale 0.3` on STO):
    - `Rad` `MODE=0/1` (`F32` & `H2`): `E = 0.0009` / `0.0002 meV/at`, `F_rms = 0.0026` / `0.0025 meV/Å`, `FD <= 3.417e-5 eV/Å`.
    - `Rad-TS` `MODE=0/1` (`F32` & `H2`): `E = 0.0011` / `0.0004 meV/at`, `F_rms = 0.0085` / `0.0085 meV/Å`, `FD <= 5.915e-5 eV/Å`.
  - Trained parity (`H2 v2=24` / `F32 v2=23`): STO Rad `0.5612` / `0.5318`, STO TS `0.7523` / `0.7380`, standalone Water TS (`tce_rad_ts_wat_m1_42_55.tce`) `0.6104` / `0.5480` meV/Å.
  - 10 ps NVE (`H2 v2=24`, `< 0.05 meV/at` gate PASS):
    - STO Rad (`N=2560`, `10k @ 1.00 fs`, 600 K): `T: 600.00 -> 440.18 K | dE = +0.0160 meV/at`
    - STO TS (`N=2560`, `10k @ 1.00 fs`, 600 K): `T: 600.00 -> 436.99 K | dE = +0.0341 meV/at`
    - Water TS (`N=5184`, `20k @ 0.50 fs`, 300 K): `T: 300.00 -> 292.96 K | dE = +0.0158 meV/at`
- **Clean Graph Shootout (`murphy` `sm_89`, `ct=864`, 0 compute apps BEFORE/AFTER, `TCE12-H2 v2=24` vs `TCE11.1-H2 v2=22` vs `TCE10.1-H2 v2=20`, plus `TCE12-F32 v2=23`; 0 kernel regressions `> 3%`):**
  - `TCE-Rad`:
    - STO `69k M=0 3.8`: **`13.600`** (`F32: 15.536`) vs `14.697` (`-7.5%`) vs `16.228` (`-16.2%`) | `l0f=0.845 l0m=0.501(-18.1%) l1f=2.282(-3.6%) head=3.450(-17.2%) l1b=4.668 l0mb=1.146(-5.8%) l0b=1.280`
    - STO `69k M=1 3.8`: **`19.088`** (`F32: 20.894`) vs `21.292` (`-10.4%`) vs `24.051` (`-20.6%`) | `l0f=1.148 l0m=0.650(-32.5%) l1f=3.259 head=5.362(-18.0%) l1b=5.373 l0mb=1.974 l0b=1.817(-25.6%)`
    - STO `69k M=1 4.5`: **`25.008`** (`F32: 28.301`) vs `27.032` (`-7.5%`) vs `30.210` (`-17.2%`) | `l0f=1.591 l0m=0.630(-32.8%) l1f=4.432 head=5.420(-17.4%) l1b=8.829 l0mb=1.964(-5.4%) l0b=2.664(-16.6%)`
    - Water `81k M=0 4.2`: **`20.569`** (`F32: 24.223`) vs `21.658` (`-5.0%`) vs `23.742` (`-13.4%`) | `l0f=1.315 l0m=0.478(-17.0%) l1f=3.657 head=3.429(-16.9%) l1b=9.048 l0mb=1.207 l0b=1.979(-10.5%)`
    - Water `81k M=1 4.5`: **`32.022`** (`F32: 36.478`) vs `34.070` (`-6.0%`) vs `37.921` (`-15.6%`) | `l0f=2.278 l0m=0.622(-33.0%) l1f=6.376 head=5.499(-17.7%) l1b=12.319 l0mb=1.869(-11.0%) l0b=3.723(-11.4%)`
  - `TCE-Rad-TS`:
    - STO `69k M=0 3.8/5.5`: **`17.731`** (`F32: 20.135`) vs `18.989` (`-6.6%`) vs `20.467` (`-13.4%`) | `l0f=0.906 longf=1.591 l0m=0.608(-16.0%) l1f=2.151 head=3.711(-20.8%) l1b=4.801 l0mb=1.377(-9.9%) l0b=1.317(-15.3%) longb=1.937`
    - STO `69k M=1 3.8/5.5`: **`23.434`** (`F32: 25.896`) vs `25.683` (`-8.8%`) vs `28.521` (`-17.8%`) | `l0f=1.384 longf=1.571 l0m=0.768(-25.7%) l1f=3.159 head=5.680(-16.6%) l1b=5.481 l0mb=2.315 l0b=1.882(-25.8%) longb=1.909`
    - STO `69k M=1 3.6/5.5`: **`23.147`** (`F32: 25.486`) vs `25.389` (`-8.8%`) vs `28.299` (`-18.2%`) | `l0f=1.370 longf=1.569 l0m=0.772(-25.8%) l1f=3.104 head=5.669(-17.0%) l1b=5.279 l0mb=2.308 l0b=1.852(-26.1%) longb=1.909`
    - Water `81k M=1 3.8/5.5`: **`27.853`** (`F32: 30.930`) vs `30.125` (`-7.5%`) vs `33.128` (`-15.9%`) | `l0f=1.516 longf=1.972 l0m=0.765(-26.2%) l1f=3.912 head=5.701(-17.7%) l1b=7.519 l0mb=2.260(-8.4%) l0b=2.313(-19.9%) longb=2.430`
    - Water `81k M=1 4.2/5.5`: **`32.611`** (`F32: 36.638`) vs `34.690` (`-6.0%`) vs `38.275` (`-14.8%`) | `l0f=1.919 longf=1.960 l0m=0.775(-25.8%) l1f=5.082 head=5.683(-18.4%) l1b=10.044 l0mb=2.278(-7.9%) l0b=3.056(-13.1%) longb=2.412`

### TCE14 (Not Promoted — `head` Regression Blocked Overall Win)
- **What changed (`v2=27` F32 / `v2=28` H2):**
  - `l1_bwd` v12 cut `l1b` by `-5.2%..-8.9%` across all 10 configs (`4.417` vs `4.699`, `8.554` vs `9.126`, `11.473` vs `12.352`, `4.385` vs `4.814`, `9.450` vs `10.058`), and `l0f`/`longf`/`l0mb`/`longb` also improved.
  - However, the `head` refactor in `TCE14` regressed `head` by `+1.6..+1.8 ns/at` (`5.288` vs `3.460`, `7.189` vs `5.376`, `5.439` vs `3.709`, `7.392` vs `5.698`), causing `TCE14-H2` to lose 10/10 total graph times vs `TCE12-H2`.

### TCE15 (Not Promoted — `7/10` Graph Wins, Violated `<= 3%` Per-Kernel Gate)
- **What changed (`v2=29` F32 / `v2=30` H2):**
  - Kept `TCE14`'s `l0_fwd`/`l0_long_fwd`/`l0_mix_bwd`/`l0_long_bwd` wins, tested `l1_bwd_v13` and `l0_bwd_v10`.
  - Passed `8/8` synthetic parity (`F_rms = 0.0025 / 0.0085 meV/Å`, `FD <= 8.498e-5`), `6/6` trained parity (`0.5602 / 0.7546 / 0.6332 meV/Å`), and `3x 10 ps` NVE (`-0.0053 / +0.0265 / +0.0234 meV/at`).
  - Clean `murphy` shootout won `7/10` total graph times vs `TCE12-H2` (`Rad`: `13.223 / 18.718 / 25.291 / 21.193 / 32.272`; `TS`: `17.124 / 22.744 / 22.303 / 27.624 / 32.395`), but missed `Rad STO 4.5` (`25.291` vs `24.997`), `Rad WAT 4.2` (`21.193` vs `20.711`), and `Rad WAT 4.5` (`32.272` vs `32.058`), and `l0_bwd_v10` + `l1_bwd_v13` violated the `<= 3%` per-kernel regression gate (`l0b` up `+13.6%..+34.2%`, `l1b` up `+4.9%`).

### TCE16 (`TCE16c` — PROMOTED, `10/10` Wins vs `TCE12-H2`)
- **What changed (`v2=31` F32 / `v2=32` H2):**
  - **`k_tce_rad_head_fwd_bwd_v13` (`Rad` & `TS`):** Replaced `+ 4` SMEM padding with bank-conflict-free XOR swizzle `g1_idx(row, idx) = idx ^ ((row & 15) << 2)`, shrank `pv`/`dpv` to `24` and `pq`/`dpq` to `20`, buffered `pv`/`pq` in registers across `__syncthreads()`, removed `X_bwd` via direct `h2_pack`, and stored `pq01` as `__half`. Reduced `M=1` SMEM from `20,416 B` to `19,200 B` (`<= 19,456 B` effective budget on Ada after `1024 B/blk` reserved SMEM), unlocking **5 blocks/SM** on Ada (`head` won **10/10** by `-1.76%..-5.38%`).
  - **`k_tce_rad_l1_bwd_v14_chunked` (`Rad` & `TS`) & `k_tce_rad_l1_fwd_v9_chunked`:** Kept normal cached loads on `col1[e]` while keeping `cp.async.cg` / `LDGSTS` on `dG1` (avoiding L2 thrash of `col1`), recovering `l0f` and cutting `l1b` (`-1.31%..-5.69%`).
  - **`k_tce_rad_l0_bwd_v7` restored for `use_v16`:** After isolating two regressions in `l0_bwd_v11` (`TCE16a` `MaxL1` carveout collapsing SMEM occupancy to 3 blk/SM and `tce_ldg_cs_u32` evicting `col0`/`col1` from L2; `TCE16b` synchronous `LDG.E.128` RMW + runtime XOR indexing `m0^sp_j` losing `+5.8%..+26.9%` vs `v7`'s constant-folded `M0+4` SMEM + fire-and-forget `RED.E.ADD.F32`), restored `k_tce_rad_l0_bwd_v7` (verified `848` SASS instructions for `l0_bwd_v7<1, __half>`) and verified `0` unintended `^ sp_j` reads in `v5`/`v7`.
- **Verification & Build Gates (all PASS):**
  - `check_tce16_build.py` across all 4 binaries (`tce_{rad,rad_ts}_bench_sm_{86,89}`): `max=GLIBC_2.34`, `0` stack frames / `0` spill stores / `0` spill loads, `0` reg/SMEM/SASS failures (`head_fwd_bwd_v13<1>`: `96r / 19200 B`, `HMMA.16816.F16=10..13`, scalar `STG.E=1`; `l1_bwd_v14<1>`: `95r / 9216 B`, `HMMA=8..16`, `predicated_HMMA=0`, `LDGSTS=2..4`; `l0_bwd_v7`: `64r/56r`, `1152/640 B`).
  - `8/8` Synthetic Parity + FD (`STO`, `v2=31,32`): `Rad` `E=0.0000 meV/at`, `F_rms=0.0025 meV/Å`, `FD <= 1.581e-5 eV/Å`; `TS` `E=0.0005 meV/at`, `F_rms=0.0085 meV/Å`, `FD <= 8.498e-5 eV/Å`.
  - `6/6` Trained Parity (`v2=31` F32 / `v2=32` H2): `Rad STO` `0.5340 / 0.5609`, `TS STO` `0.7406 / 0.7538`, `TS Water` `0.5711 / 0.6364 meV/Å` (all `< 0.8`).
  - `3x 10 ps` NVE (`v2=32`, `< 0.05 meV/at` gate PASS): `Rad STO` `dE = +0.0115`, `TS STO` `dE = +0.0103`, `TS Water` `dE = +0.0131 meV/at`.
- **Clean Interleaved Shootout (`murphy` `sm_89`, `CT=864`, 0 compute apps BEFORE & AFTER, `TCE16-H2 v2=32` vs `TCE12-H2 v2=24` vs `TCE11.1-H2 v2=22`, plus `TCE16-F32 v2=31`; `10/10` wins, max per-kernel regression `+1.96% <= 3%`):**
  - `TCE-Rad`:
    - STO `69k M=0 3.8`: **`13.246`** (`F32: 15.157`) vs `13.718` (`-3.44%`) vs `14.928` (`-11.27%`) | `l0f=0.726(-14.49%) l0m=0.489(-2.00%) l1f=2.220(-3.52%) head=3.382(-2.59%) l1b=4.660(-1.31%) l0mb=1.011(-12.39%) l0b=1.295(+0.23%)`
    - STO `69k M=1 3.8`: **`18.574`** (`F32: 20.511`) vs `19.401` (`-4.26%`) vs `21.534` (`-13.75%`) | `l0f=1.017(-13.00%) l0m=0.649(-1.67%) l1f=3.192(-4.29%) head=5.231(-4.35%) l1b=5.367(-1.85%) l0mb=1.769(-10.66%) l0b=1.882(+1.73%)`
    - STO `69k M=1 4.5`: **`24.862`** (`F32: 28.118`) vs `25.500` (`-2.50%`) vs `27.772` (`-10.48%`) | `l0f=1.612(-1.29%) l0m=0.633(-1.40%) l1f=4.619(+1.47%) head=5.314(-4.42%) l1b=8.599(-5.08%) l0mb=1.797(-8.18%) l0b=2.786(+1.79%)`
    - Water `81k M=0 4.2`: **`20.418`** (`F32: 24.159`) vs `21.013` (`-2.83%`) vs `22.204` (`-8.04%`) | `l0f=1.285(-4.81%) l0m=0.476(-2.06%) l1f=3.767(+0.19%) head=3.453(-1.76%) l1b=8.829(-4.69%) l0mb=1.092(-11.00%) l0b=2.049(+0.64%)`
    - Water `81k M=1 4.5`: **`31.462`** (`F32: 35.760`) vs `32.727` (`-3.87%`) vs `34.859` (`-9.75%`) | `l0f=2.101(-9.36%) l0m=0.622(-1.11%) l1f=6.319(-2.63%) head=5.410(-3.46%) l1b=11.809(-5.69%) l0mb=1.805(-4.04%) l0b=3.854(+1.58%)`
  - `TCE-Rad-TS`:
    - STO `69k M=0 3.8/5.5`: **`17.079`** (`F32: 19.604`) vs `17.991` (`-5.07%`) vs `19.341` (`-11.70%`) | `l0f=0.775(-14.93%) longf=1.366(-15.63%) l0m=0.611(+0.00%) l1f=2.088(-4.00%) head=3.639(-3.01%) l1b=4.741(-2.39%) l0mb=1.403(+0.57%) l0b=1.338(+0.00%) longb=1.770(-9.79%)`
    - STO `69k M=1 3.8/5.5`: **`22.638`** (`F32: 25.254`) vs `23.921` (`-5.36%`) vs `26.285` (`-13.87%`) | `l0f=1.171(-16.54%) longf=1.365(-14.74%) l0m=0.710(-6.46%) l1f=3.037(-6.09%) head=5.517(-4.73%) l1b=5.402(-2.93%) l0mb=2.221(-4.60%) l0b=1.933(+0.83%) longb=1.766(-9.06%)`
    - STO `69k M=1 3.6/5.5`: **`22.388`** (`F32: 24.854`) vs `23.589` (`-5.09%`) vs `26.055` (`-14.07%`) | `l0f=1.152(-17.42%) longf=1.355(-15.47%) l0m=0.712(-7.05%) l1f=2.946(-7.56%) head=5.485(-5.38%) l1b=5.194(-3.55%) l0mb=2.218(-4.64%) l0b=1.892(+0.05%) longb=1.762(-9.46%)`
    - Water `81k M=1 3.8/5.5`: **`27.879`** (`F32: 31.009`) vs `28.369` (`-1.73%`) vs `30.778` (`-9.42%`) | `l0f=1.481(-4.20%) longf=1.760(-12.78%) l0m=0.756(-3.32%) l1f=4.064(+1.96%) head=5.561(-4.68%) l1b=7.324(-4.66%) l0mb=2.301(+1.01%) l0b=2.370(+0.21%) longb=2.256(-8.92%)`
    - Water `81k M=1 4.2/5.5`: **`32.363`** (`F32: 36.363`) vs `33.174` (`-2.44%`) vs `35.554` (`-8.98%`) | `l0f=1.868(-4.30%) longf=1.754(-12.34%) l0m=0.761(-2.93%) l1f=4.978(-3.19%) head=5.595(-3.32%) l1b=9.680(-5.13%) l0mb=2.301(+0.44%) l0b=3.146(+1.00%) longb=2.256(-8.14%)`
  - `CT` sweep (`v2=32`): `CT=864` (`18.754 / 31.505 / 22.753 / 32.391`) beats `CT=576` (`19.430 / 31.887 / 23.421 / 32.912`) and `CT=1296` (`19.258 / 32.132 / 23.370 / 33.028`).
  - **Key Ada (`sm_89`) Hardware Findings:**
  1. `ReservedSmemPerBlock = 1024 B/blk` on Ada (`MaxSmemPerSM = 102400 B`): effective budget for `5 blk/SM` is `<= 19,456 B` (`head_fwd_bwd_v13<1>` at `19,200 B` fits `5 blk/SM`; `20,416 B` drops to `4 blk/SM`).
  2. `cudaSharedmemCarveoutMaxL1` on any kernel with non-zero SMEM (`1152 B + 1024 B`) drops Ada SMEM carveout to `8 KB`, collapsing `16 blk/SM -> 3 blk/SM` (`+250%` slowdown). Keep default carveout.
  3. `L1::no_allocate` (`tce_ldg_cs_u32`) on `col0`/`col1` evicts reusable neighbor-list arrays across steps (`l0_fwd`) and between `l1_fwd` and `l1_bwd`; restricting `LDGSTS` (`cp.async.cg`) to `dG1` avoids L2 thrashing.
  4. Synchronous `float4 F_out[i]` RMW (`LDG.E.128` stall) + runtime XOR SMEM indexing (`+48` insns/edge) in `l0_bwd_v11` is slower (`+5.8%..+26.9%`) than `l0_bwd_v7`'s constant-folded `M0+4` SMEM + fire-and-forget `RED.E.ADD.F32`.

---

## ≥ 2× Beyond `Loup-T` Architecture Review (8 Dec 2026)

Full quantitative review, exact B200 `ws29` fwd/bwd breakdowns, kill gates, and screening order live in [next-2x-student-ideas.md](next-2x-student-ideas.md):
- **Idea 1 — `Loup-T-DF` Direct-Force Equivariant Student (VIABLE, NVT/NPT only):** Deletes the `54.9%–62.8%` backward sweep (`a3b+l1dg+l1b+k0b`) for `~1.89–2.25×` projected B200 whole-MD (`s32w05` `2.90 -> ~1.39 ns`, `s32w09` `7.88 -> ~3.51 ns`, `s31n20w` `11.44 -> ~5.57 ns`), using a conservative short-range core + single forward pass (`1A` atom vector+stress head w/ global COM subtraction, or `1B` antisymmetric pairwise `B2-R` forward edge forces). Strictly NVT/NPT; gated on `< 10%` force RMSE penalty and `<= 5 K` species equipartition skew.
- **Idea 2 — Generalized Topology-Free Reactive `E_fast` + Exact-NVE r-RESPA (VIABLE, covalent/molecular systems):** Extends `U1-Water` (`2.37–2.77×` verified `sm_89` exact-NVE, `tau_res/tau_intra = 4.62`) to general molecular/reactive systems via smoothly switched short-range (`<= 2.2 Å`) 2B+3B splines (`~2.4–3.0×` exact-NVE `ns/day`). Does **not** apply to homogeneous crystals (`STO` `tau_far/tau_near = 1.10`; use plain `dt = 2.0 fs` `Velocity Verlet` for `2.0×`). Composes multiplicatively with `Loup-T-DF` (`~4.5–5.5×` NVT/NPT).
- **Idea 3 — B200 Block-Sparse Spatial Tensor-Core ("FlashAttention for MLIPs") (KILLED ON REVIEW):** Rejected on measured archive counts ([fast-student-redesign.md](fast-student-redesign.md#L2801-L2816)): `7.4–25×` 3D union-box candidate bloat (`3–13.5%` fill), `13.0` elementwise FP32 warp-insns/edge cannot run on Tensor Cores, and degree-8 cell-center polynomial GEMMs (`2,640` cols) fail in FP16.
