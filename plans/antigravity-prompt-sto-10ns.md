# Prompt for antigravity: a SrTiO3 student under 10 ns/atom-step on the A100

Copy everything below the line.

---

## Task

Propose one to three new Loup-T student architectures for **SrTiO3** that meet both of these, rank them, and give a
screening plan. You may run the cheap SrTiO3 accuracy screens yourself (Modal A100, cents per run, see "Workflow").
Do not build new fused tensor-core engines until the owner has seen the proposal.

1. **Accuracy:** SrTiO3 valid force RMSE **<= 15 meV/Å** against the teacher (MH-1 `omat_pbe`) labels, on
   `valid.xyz` (30 frames), after `--round16`. Stretch goal: <= 9.9 (fast50 `sto_final` / S0d). Report test F, stress
   and energy beside it.
2. **Speed:** **< 10 ns/atom-step** for the fused engine's model pass (`kernel` in `RESULT_TC2V`-style lines: k1 +
   k2 + ... at `PE 3 PD 2 ASM 1`, best `nw`), ~330K atoms, on an **A100-SXM4-40GB**, FP32-exact forces (rms diff /
   rms F against the trainer's FP32 forward at the level the current engines reach, 1e-6 to 1e-4; energy < 1e-6 eV/atom).
3. **Constraints kept from the plan** (`plans/fast-student-redesign.md` sections 3, 10): native CUDA C++ trainer
   (`src/train/loupt/`, no PyTorch), float64 `--gradcheck` before any training, exact reverse-mode forces and virial,
   FP16 / tensor-core arithmetic only in split forms that keep forces FP32-exact (single-pass FP16 on the force path
   needs the float32-vs-float64 gate first). Each proposal should also say how it maps to B200 (`tcgen05`, TMEM).

For each proposal give: the math (what each atom sends, what each edge computes, what each kernel does), the number of
edge passes, a per-kernel time estimate **derived from the measured breakdowns below** (say which measured kernel you
scale and by what), the accuracy you expect and the measured evidence for it, the risks, and the cheapest screen that
would kill it.

## Where we are (all measured; A100, ~330K atoms unless noted)

### Reference points
| Model | A100 ns/atom-step | Valid F (meV/Å) |
| --- | ---: | ---: |
| fast50 `sto_final` (S0d, deployed FastLR-SK) | 22.47 | 9.9 |
| Accuracy bar (S0d + 50%) | - | 15 |
| **Target** | **< 10** | **<= 15** |

### SrTiO3 accuracy screen (trainer, rc 4.6, lmax 2, C 32, H 64, 150 epochs unless noted)
| Second layer | Valid F | Notes |
| --- | ---: | --- |
| none (one layer) | 53.4 | 600 epochs: 53.0; train F 53.8. One layer cannot reach the bar. |
| B2-S n0 / n8 (scalar messages) | 12.66 / 10.66 | passes the bar |
| B2-E n0 / n8 | 9.53 / 8.26 | lmax 3 n8: 7.45 |
| B2-Q (LR-SK physics, field on) | 9.95 | trained with the LR-SK trainer |
| B2-V Cv8 / Cv4 (nb 8) | 9.03 / 9.85 | |
| B2-V Cv8 nb 4 | 9.51 | nb 4 halves SNP for S = 3 (32 -> 16) |
| B2-V Cv4 nb 4 (rerun 1 Dec, 2 seeds) | 10.64 / 10.68 | 300 ep 10.10, **600 ep 9.92** |
| B2-V Cv4 nb 4, C 16 K2 8 H 32, 600 ep | 10.46 | |
| B2-V Cv8 C 16 | 9.19 | |
| B2-V Cv8 lmax 1 | 11.35 | |
| B2-V Cv8 at rc 4.0 (19.6 edges/atom) | 12.80 | |
| B2-V + P1 R32 / Cv8 + P1 R16 / Cv4 + P1 R16 | 7.32 / 7.50 / 8.05 | P1 is per-atom only |
| B2-VT 4,4 / 8,8 / 4,4 nb2 2 / 4,4 nb 4 | 9.23 / 8.23 / 9.95 / 9.87 | |
| B2-VT 4,4 with C 16; + P1 R8 | 9.70; 9.21 | |
| B2-VT 8,8 with layer-1 cutoff 3.8 (rc1) | 10.51 | clips the 3.90 Å shell |
| B2-P (bilinear, one pass) | 21.56 | fails |
| B2-Q new (species-pair, one pass, SiLU) | 21.32 (nb 4: 23.17) | fails: pairwise second layers miss j-k cross terms |

### Fused engine timings, SrTiO3 rc 4.6 (A100, ~330K atoms, PE 3 PD 2 ASM 1)
| Engine | Total | Breakdown | Valid F |
| --- | ---: | --- | ---: |
| one layer, `kt_l1` v9 (nw 2) | 10.46 (rc 4.0: 9.21) | fused fwd + bwd | 53.4 |
| B2-S v4 (4 kernels, nb 8) | 17.57 | v2: k1 3.78, k2 2.45, k2b 4.98, k3 7.09 | 12.66 |
| B2-E v2 | 54.44 | k2 42.2 | 9.53 |
| **B2-V v2 Cv4 nb 4** (best so far) | **16.90** | k1 2.96, k2 3.91, k2b 5.03, k3 5.00 | ~10.6 (150 ep) |
| B2-V v2 Cv8 nb 4 | 19.93 | 2.95 / 5.54 / 6.59 / 4.85 | 9.51 |
| B2-V v2 Cv4 / Cv8 nb 8 | 22.94 / 26.31 | 4.07 / 4.57 / 6.11 / 8.20 (Cv4) | 9.85 / 9.03 |
| B2-V Cv8 nb 4 + P1 R16 | 39.84 | | ~7.5 |
| B2-VT v3 4,4 nb 4 / 4,4 / 8,8 | 28.38 / 33.09 / 54.10 | k2 + k2b dominate | 9.87 / 9.23 / 8.23 |
| B2-VT16 (C 16 + P1 R8) VT44 nb 4 | 29.49 | 5.17 / 15.89 / - / 8.42 | 9.21 |
| B2-P | 15.32 | k1 3.37, k2 7.02, k3 4.93 | 21.6 |
| B200 (Modal), B2-V Cv4 / Cv8 | 10.64 / 12.16 | | |

Edges per atom: 32.5-33.1 at rc 4.6, 19.6 at rc 4.0. In B2-V the second layer's edge passes (k2 + k2b) are the
largest share (8.9 of 16.9 ns); k1 + k3 scale with SNP = S * nb padded to 16 and with C.

### What the 1 December runs showed (read these before proposing)
- **Capacity, not data or training, limits accuracy.** Train F >= valid F in every SrTiO3 run (B2-V C 32: train 11.33,
  valid 9.92, test 7.20). More frames of the same kind will not lower RMSE; 4x the epochs gains 7% (150 -> 600),
  diminishing; seed noise ~0.04. Gains have come from architecture: P1 (-1.5 to -2.3), Cv8 over Cv4 (-0.8),
  C 32 over C 16 (-0.5 after 600 epochs; the 150-epoch screen understated this as -0.16).
- **One-pass pairwise second layers fail on SrTiO3** (B2-P, new B2-Q at ~21): aggregate before the nonlinearity.
- **B2-VT is accurate but slow**: its k2 / k2b move per-atom matrices; it never got under 28 ns on SrTiO3.
- **B2-V v3 (FP16 messages, zero-atomic k2b, register-cached radial weights)**: fz32 was void (a struct field
  `rc2` was never set for B2-V, so layer 2's radial basis was 0 and its slope NaN; fixed in `loupt.cu`). Its timings
  still show: register-cached radial weights speed k2 by 5-9%; the zero-atomic k2b (both directions' force terms per
  edge) plus FP16 loads slows k2b by up to 23% on Cv4. k2b is issue-bound: halving bytes does not help, fewer
  instructions do. A same-job A/B of v2 against the fixed v3 is running (see "Pending").
- **`--round16` energy check**: rounding to FP16 weights leaves forces unchanged but inflated the energy error on some
  runs (C 16 600 ep: 0.04 -> 1.97 meV/atom). Check this before relying on PD 2 energies.

### Pending (read the results when they exist)
- **Short second hop, measured** (`--rc2` < `--rc` for B2-V, new in the trainer, float64 gradcheck passed): layer 1
  at the full cutoff, layer 2 on the inner edges only. SrTiO3 rc 4.6, nb 4, C 16 K2 8 H 32, Cv4, 150 epochs
  (`.tmp_o/modal_rc2/results/20261201-193213/s_r4.6_rc2_*.log`), valid F after `--round16` (train / test):

  | rc2 | lmax 2 | lmax 1 |
  | ---: | --- | --- |
  | 4.6 (full) | 11.75 (14.63 / 8.63) | 14.94 |
  | 4.0 | 12.91 (15.76 / 9.47) | 17.08 |
  | 3.5 | **14.65** (17.47 / 11.13) | 19.93 |

  lmax 2 at rc2 3.5 passes the bar at 150 epochs with little margin; 600 epochs gained ~7% on full-hop runs, so
  expect ~13.7. lmax 1 with a short hop fails. Water (rc 4.0, same widths) loses more: rc2 4.0 / 3.6 / 3.3 / 3.0 give
  31.4 / 33.5 / 35.6 / 37.3 meV/Å against its 34 bar. The arithmetic for the engine: second-hop edges ~33 -> ~15 at
  rc2 3.5 (it keeps Ti-O 1.95, Sr-O / O-O 2.76, Sr-Ti 3.38 Å), k2 + k2b ~8.9 -> ~4.6 ns, k1 + k3 at C 16 ~6.6 ns,
  merging k2b into k3 (no cross-atom dependency between them) ~-0.5 ns: ~10.7 ns at lmax 2, i.e. just over the
  target. The fused engine does not support rc2 < rc yet (`tw.rc2` exists in `TcW2v`; the per-row inner-edge prefix
  does not). Treat this as the baseline to beat: a proposal should either find the last ~1 ns here or do better.
- **B2-V v2 vs fixed v3 A/B, measured** (`.tmp_o/modal_ab/results/20261201-194246/out/ab.log`; one job, v2 v3 v3
  v2, passes agree within 0.4%; Modal placed it on an A100-SXM4-80GB although `A100-40GB` was asked, so absolute
  times may read a little low against the 40GB tables above, the ratios hold). Best PD 2, v2 -> v3 (k2 / k2b):
  SrTiO3 nb 4 Cv4 17.00 -> 16.98 (3.88 / 5.28 -> 3.92 / 5.24), nb 4 Cv8 20.25 -> 20.02 (k2 5.48 -> 5.20), nb 8 Cv8
  26.01 -> 25.54 (k2 5.96 -> 5.38); water rc 4.0 Cv4 14.56 -> 15.40 (k2b 4.93 -> 6.01), Cv8 16.93 -> 16.69; rc 4.5
  Cv4 19.09 -> 19.70, Cv8 22.73 -> 22.13. Exactness: no NaN; v3's FP16 messages raise water's frel from 3.5e-6 to
  2-4e-5 (SrTiO3 ~1e-4 on both), energy <= 1.2e-6 eV/atom. Reading: v3 wins 1-2% on Cv8 (register-cached k2), ties
  SrTiO3 Cv4, loses 3-6% on water Cv4 (zero-atomic k2b). Not a lever for 10 ns: the SrTiO3 Cv4 model is unchanged.

## Workflow (lessons from this project; follow them)
- **Accuracy screens: Modal A100s in parallel.** Template: `.tmp_o/modal_rc2/screen_long.py` (trainer compiled during
  the image build on CPU, `-arch=sm_80 -DLOUPT_NO_TC`; `.map` over runs; FastMACE's budget guard
  `/mnt/d/Margraf/FastMACE/tools/modal/budget.py` checks before each launch and writes the ledger). A SrTiO3 run is
  30 s at 150 epochs and 2 min at 600 on an A100; use **600 epochs** for SrTiO3 screens. Six Modal profiles have
  $30 each per month; check `metered_cost` and pick one with room.
- **Screen SrTiO3 first** (owner's request): it is cheaper than water and it is the case that needs the second hop.
  Bring water in only for ideas that touch radial resolution, short range or close contacts.
- **Timing: A100-SXM4-40GB only** (`gpu="A100-40GB"` on Modal, priced in the budget guard under the name `"A100"`,
  which it maps to `gpu_hour_cost_a100_40gb`; or Colab `ft-a100-3` while it lives), and every speed
  claim as an A/B against the committed version **in the same job** (template `.tmp_o/modal_ab/ab_b2v.py`, A B B A).
  Compile in the image build, never on the GPU's clock.
- **Builds and gradchecks on leto** (52 cores, RTX 4000 Ada sm_89, free when no process is on its GPU):
  `/usr/local/cuda-13.0/bin/nvcc` (the system `/usr/bin/nvcc` is CUDA 11.5). Float64 trainer build ~50 s:
  `-DLOUPT_F64 -DLOUPT_NO_TC`; gradcheck on `~/loupt_dev/water1.xyz` or `sto1.xyz`. Use `-DLOUPT_ONLY_<engine>`
  and `-Xptxas -v` (check spills) for engine builds.
- **Job scripts:** write them as files and copy them over; never through an outer shell that expands `$VAR` (fz32's
  script arrived with every variable blank and failed in 0.02 s, while it was reported as running). After every
  launch, read the job's log to confirm it started, and report a result only from a log you read.
- **Every engine change:** print and check frel and energy error against the trainer's FP32 forward; NaN or energy
  > 1e-6 eV/atom is a failure, not a footnote. When adding a field to a weight struct, set it on every setup path.
- Record results in `plans/fast-student-redesign.md` (section 9d onward), measured numbers only, with the round tag.
