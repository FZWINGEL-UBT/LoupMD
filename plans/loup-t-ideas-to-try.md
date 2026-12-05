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
  from the combined change (`b2r-sp 2`, `b2r-t3`, `nb2 12`, `H2=32`, no rv/rq/skip); it has not been split by ablation.
  **None of the Wave 15 models are timed**: `LOUPT_WS` rejects `--l1-gram 1` and `H2=32` (the V34a `H2=32` port was reverted).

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
3. **Port `H2=32` and `--l1-gram 1` to `LOUPT_WS`** so Wave 15 (`s31n19w/20w` 18.6–18.8 Water, `s31n07` 6.39 SrTiO3)
   can be timed. `H2=32` alone in V34a was correct; it was reverted only because it came bundled with the slower `b2r_atom` rewrite.
4. `k_ws_b2r_bwd_f16` spills (4–36 B on `Cq=1` / `Cm=4, Cv=2`) and its 25–32% share of the Water step.
5. Melt-data retraining of the finalists (`s22n36`, `s14n12`, `s12b12`, `s29n12`/`s31n07`) for high-T MD stability.

Modal spend for `ws27`: B200 ≈ \$1.59, A100-80GB ≈ \$0.81 (estimates from the ledger `~/.fastmace-modal/modal-ledger.csv`;
the first `ws27` launch at 09:44 died with its WSL shell before reaching Modal and cost nothing).
