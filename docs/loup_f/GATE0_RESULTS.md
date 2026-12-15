# Loup-F Gate 0 — Results

Gate 0 v1 verified 2026-12-15 (CET) on idle workstations, 0% contention
(precheck `0% 0%`, zero non-Gate-0 compute apps during runs, ABBA drift
typically `0.00–0.35%`):

- **leto** (RTX 4000 Ada, `sm_89`): Gate 0A + 0C smokes and 0A bench
- **leeloo** (RTX 4000 Ada, `sm_89`): Gate 0B smoke and bench (reusing leto's `build/sm_89/`)
- **trillian** (RTX A4000, `sm_86`): Gate 0A + 0B smokes and benches
- coraline (`sm_86`) was busy (92%→100%, other python job) and was excluded;
  trillian ran 0B after 0A instead.

All smokes `ALL PASS` (exit 0). Census (`make census`, cuobjdump
`--dump-resource-usage`): `PASS: All Gate 0A & 0B production kernels have
STACK=0 B.` on both arches. Full verbatim logs:
`/mnt/homes/zwingel/loup-f-gate0/logs/{census-sm_89-leto,census-sm_86-trillian,run-leto,run-leeloo,run-trillian}.log`
(+ `.smi.log` before/during/after GPU snapshots).
Sources: commit `3f94205` (Gate 0 suite) on `feat/loup-f-gate0`.
Toolchain note: conda nvcc 13.2 must run with its own gcc/g++ 13.4 first in
`PATH` (system gcc 11.4 fails on conda sysroot `_Float32` headers).

## Gate 0A — B2-P14+ shootout (ns/atom-step, `--bench --seconds 3.0`, min_block 3.00 s)

### sm_89 (leto, RTX 4000 Ada)

| N | M (cand) | P14-SIMT8 | P14-TC | P16-TC | P8-SIMT8 |
|---|---|---|---|---|---|
| 5000 | 18 (23.5) | 2.599 | 4.380 | 5.437 | 1.767 |
| 5000 | 22 (28.0) | 2.848 | 4.552 | 5.562 | 1.912 |
| 5000 | 32 (42.4) | 3.713 | 5.482 | 6.351 | 2.425 |
| 5000 | 48 (65.5) | 5.228 | 6.818 | 7.680 | 3.225 |
| 5000 | 64 (83.9) | 6.284 | 7.822 | 8.693 | 3.997 |
| 40000 | 18 (22.3) | **1.940** | 4.032 | 4.696 | 1.141 |
| 40000 | 22 (26.6) | **2.192** | 4.166 | 4.866 | 1.289 |
| 40000 | 32 (39.4) | 2.945 | 4.835 | 5.494 | 1.736 |
| 40000 | 48 (62.7) | 4.200 | 6.262 | 6.926 | 2.474 |
| 40000 | 64 (81.0) | 5.166 | 7.454 | 8.206 | 3.035 |

### sm_86 (trillian, RTX A4000)

| N | M (cand) | P14-SIMT8 | P14-TC | P16-TC | P8-SIMT8 |
|---|---|---|---|---|---|
| 5000 | 18 (23.5) | 3.274 | 5.863 | 7.178 | 2.363 |
| 5000 | 22 (28.0) | 3.771 | 6.300 | 7.565 | 2.576 |
| 5000 | 32 (42.4) | 5.029 | 7.644 | 8.774 | 3.371 |
| 5000 | 48 (65.5) | 7.043 | 9.493 | 10.584 | 4.545 |
| 5000 | 64 (83.9) | 8.496 | 10.934 | 12.007 | 5.460 |
| 40000 | 18 (22.3) | **3.101** | 6.122 | 7.110 | 1.832 |
| 40000 | 22 (26.6) | **3.484** | 6.329 | 7.333 | 2.060 |
| 40000 | 32 (39.4) | 4.660 | 7.290 | 8.304 | 2.775 |
| 40000 | 48 (62.7) | 6.696 | 9.402 | 10.461 | 3.997 |
| 40000 | 64 (81.0) | 8.259 | 11.222 | 12.398 | 4.990 |

**Decision:** **P14-SIMT8 beats P14-TC by 1.44×–2.08× on sm_89 Ada**
(1.94–2.19 ns/at at N=40000, M=18–22) **and 1.36×–1.97× on sm_86 A4000**,
with ~600× tighter Newton-III reciprocity (SIMT `2.0e-10` vs TC `1.38e-7`
N3L/at in smoke). SIMT is the primary Stage-2 path on Ada/Ampere;
tensor-core only where it wins. **B2-P14+ also beats B2-P16 by 10–24%**
(P14-TC vs P16-TC ratios 1.10–1.24 across all cells).

## Gate 0B — Dual-regime Stage-1 (ns/atom-step, N=40000 shown; S=12(dop) = trace dopant)

### sm_89 (leeloo, RTX 4000 Ada)

| Layout | S | RegA-Direct | RegB-PairGate | RegB-FactL1 |
|---|---|---|---|---|
| S1-A | 3 | 17.744 | 19.743 | 20.356 |
| S1-A | 12 | 19.970 | 20.166 | 21.008 |
| S1-A | 30 | 20.385 | 20.532 | 21.331 |
| S1-A | 89 | 23.658 | **20.594** | 21.546 |
| S1-A | 12(dop) | 17.938 | 19.869 | 20.444 |
| S1-B | 3 | **15.781** | 18.202 | 19.025 |
| S1-B | 12 | 17.965 | 18.715 | 19.573 |
| S1-B | 30 | 18.608 | 18.847 | 19.768 |
| S1-B | 89 | 20.399 | **19.222** | 20.152 |
| S1-B | 12(dop) | **15.897** | 18.341 | 19.105 |
| S1-C | 3 | 17.194 | 19.981 | 20.424 |
| S1-C | 12 | 19.880 | 20.686 | 21.331 |
| S1-C | 30 | 20.677 | 21.375 | 21.962 |
| S1-C | 89 | 20.926 | 21.976 | 22.846 |
| S1-C | 12(dop) | 17.463 | 20.018 | 20.573 |

### sm_86 (trillian, RTX A4000)

| Layout | S | RegA-Direct | RegB-PairGate | RegB-FactL1 |
|---|---|---|---|---|
| S1-A | 3 | 27.096 | 30.092 | 30.906 |
| S1-A | 12 | 29.717 | 31.419 | 32.693 |
| S1-A | 30 | 32.893 | 32.513 | 34.060 |
| S1-A | 89 | 44.417 | **33.133** | 34.818 |
| S1-A | 12(dop) | 27.333 | 30.301 | 31.154 |
| S1-B | 3 | **23.475** | 27.480 | 28.558 |
| S1-B | 12 | 25.809 | 28.657 | 29.996 |
| S1-B | 30 | 28.410 | 29.498 | 30.978 |
| S1-B | 89 | 38.524 | **29.972** | 31.431 |
| S1-B | 12(dop) | **23.712** | 27.767 | 28.796 |
| S1-C | 3 | 25.473 | 30.219 | 31.068 |
| S1-C | 12 | 29.013 | 32.429 | 33.457 |
| S1-C | 30 | 34.507 | 37.243 | 38.132 |
| S1-C | 89 | 47.082 | 40.769 | 41.614 |
| S1-C | 12(dop) | 25.731 | 30.488 | 31.275 |

Footprint at S=89 (4005 pairs), both arches:
`RegA LUT = 46.93/39.11/27.38 MB | RegB-PairGate = 137.5 KB | RegB-FactL1 = 15.2 KB`

**Decision — dual-regime crossover:** **RegA-Direct wins at S ≤ 12..16**
(15.78–17.74 ns/at Ada for S1-B/S1-A); **RegB-PairGate (137.5 KB L2) beats
RegA-Direct (47 MB LUT) by 13.0% on sm_89 Ada** (20.59 vs 23.66 ns/at,
S1-A, N=40000, S=89) **and 28.1% on sm_86 A4000** (31.79 vs 44.24 ns/at,
S1-A, N=5000, S=89; N=40000: 33.13 vs 44.42, 25.4%) at S=89, while beating
**RegB-FactL1 by 3–5% everywhere**. Dispatch: RegA for few-species cells,
RegB-PairGate for many-species cells; FactL1 is not the default.

**Warp tiling:** warp-aligned 32-atom tiles + mixed-species remainder tiles —
**S=12(dop) trace dopants cost only +0.12 to +0.20 ns/at over S=3**
(S1-B 15.90, S1-A 17.94 ns/at Ada, RegA) with **58.3× less padding waste**
(smoke: `pad32=24 (0.48%)` vs naive `pad128=1400 (28.00%)` at N=5000).

## Gate 0C — B2-SplitRecip (leto, sm_89, 10 ps NVE)

```
[Inward-Skin EXACT ] 10000 steps (10.0 ps) | <T>=821.5 K | max|dE|=0.00407 meV/at (gate<=0.02) | reb1=1136 rebFar=768 | dropped=0 double=0 | bf_dE=2.78e-17 bf_dF=7.77e-16 | PASS
[Buggy No-Inw-Skin ] 10000 steps (10.0 ps) | <T>=983.3 K | max|dE|=77.98002 meV/at | reb1=1231 rebFar=833 | dropped=38276 double=0 | bf_dE=5.19e-04 bf_dF=1.72e-02 | EXPECTED_FAIL_CONFIRMED
```

**Decision:** inward-skin band `[rc1 - s2, rc2 + s2)` is mandatory —
**0 dropped pairs, max|ΔE_NVE| = 0.00407 meV/at (leto) / 0.00454 meV/at
(local 5060 Ti) over 10 ps**, vs 38k–43k dropped pairs / ~78 meV/at without
the inward skin.

## Gate 0 v2 kernel optimizations (recorded with this revision)

`gate0a/b2p14_kernels.cuh`, `gate0b/s1_dual_kernels.cuh`, and
`gate0b/s1_sh4.cuh` contain the Gate 0 **v2** SASS/register optimizations
(**P14-SIMT8 123 → 80 regs, S1-A bwd 145/153 → 96/111 regs, P14-TC
HMMA 4 → 2, all `STACK = 0 B`**, verified on local `sm_120`).
sm_89 verification is appended below — note it does **not** confirm `STACK = 0` on sm_89.

## Gate 0 v2 — sm_89 Ada verification (2026-12-15, leto/leeloo)

Built in `/mnt/homes/zwingel/loup-f-gate0-v2/build/sm_89/` (fresh root,
shared NFS) with `make NVCC=<benchmark toolchain nvcc 13.2> ARCH=sm_89 all census`
(the prescribed `miniconda3/envs/loup_cuda128` PATH entry does not exist on
the workstations; the proven toolchain-bin PATH fix was used, gcc 13.4).
Both hosts idle (`0% 0%`, 20010 MiB free, zero shared compute apps);
`gate0a --smoke` and `gate0b --smoke` **ALL PASS** (exit 0), benches
`--seconds 3.0` DONE (leto 22:02:50→22:12:29, leeloo 22:02:51→22:17:26 CET;
during-run snapshots in `run-*-v2.smi.log`, power ≤130 W, clocks ≤2385 MHz).

**Census verdict: FAIL on sm_89** (contrary to the local sm_120 result).
`make census` exits 2: the four production P14-SIMT kernels reach the
claimed `REG:80` but spill `STACK:8` (fwd, sw=prod-off variants) /
`STACK:16` (sw=prod-on), `LOCAL:0`:

```
FAIL: non-zero stack in production kernel of gate0a_b2p14:
k_b2p_simt<14,0,true,16,false>: REG:80 STACK:8
k_b2p_simt<14,0,true,8,false>:  REG:80 STACK:8
k_b2p_simt<14,1,true,16,false>: REG:80 STACK:16
k_b2p_simt<14,1,true,8,false>:  REG:80 STACK:16
```

All Gate 0B production kernels are `STACK:0` by census inspection
(non-zero STACK elsewhere is only exempt `fp64_ref` / Gate 0C code).
Observed sm_89 register counts (v1 → v2): P14-SIMT prod `127/126 → 80`;
P14-TC `72–78 → 71–80` with `SHARED 7168 → 8448` B and HMMA halved
(SASS total `40 → 20`, i.e. 4 → 2 per TC kernel); S1 bwd prod
(`k_s1_dual_bwd`, all layouts/regimes) `96–128 → 94–125` regs but
`SHARED 1280–1728 → 9472–9920` B on the RegB variants. The sm_120-local
claims (SIMT8 `123 → 80`, S1-A bwd `145/153 → 96/111`, `STACK=0`) do **not**
transfer verbatim to sm_89.

**Speed (v2 vs v1, speedup = v1/v2 ns/at; >1 means v2 faster): v2 is not
faster on sm_89 Ada.** Gate 0A (50 cells): geomean `0.968×`, median
`0.991×` — P14-SIMT8 geomean `0.893×` (0.81–0.95×, i.e. 6–23% slower,
worst N=5000/M=64), P14-SIMT16 `0.954×`, P14-TC `0.986×`, P16-TC `1.009×`,
P8-SIMT8 `1.001×` (unchanged). Headline N=40000: SIMT8 `1.940 → 2.061`
(M=18) and `2.192 → 2.318` (M=22) ns/at; P14-TC `4.032 → 4.039` / `4.166 →
4.167`. Gate 0B (90 cells): geomean **`0.600×`** — v2 is ~1.67× slower
everywhere (RegA-Direct `0.677×`, RegB-PairGate `0.571×`, RegB-FactL1
`0.560×`; range 0.48–0.81×). E.g. N=40000 S=89 S1-A RegB-PairGate
`20.594 → 39.431` ns/at, S1-B `19.222 → 35.293`; the v1 RegB crossover win
at S=89 is gone in v2 on sm_89.

**Decision:** do **not** promote Gate 0 v2 kernels for sm_89 as-is.
v1 remains the sm_89/sm_86 reference. v2 needs the SIMT stack spill
eliminated and the S1 RegB shared-memory blow-up (→ ~9.5–9.9 KB) fixed,
then re-censused (`STACK=0`) and re-benched on sm_89 before adoption.
Full v2 logs: `/mnt/homes/zwingel/loup-f-gate0-v2/logs/{census-sm_89-v2-leto,run-leto-v2,run-leeloo-v2}.log`.

**Reverted:** the three kernel files (`gate0a/b2p14_kernels.cuh`, `gate0b/s1_dual_kernels.cuh`, `gate0b/s1_sh4.cuh`) were restored to the verified v1 versions from `3f94205` (the 2026-12-15 workstation-verified build).
v1 is census-clean (`STACK=0 B` on both `sm_89` and `sm_86`) and remains the production reference: `P14-SIMT8 = 1.940 ns/at` and `S1-A RegB-PairGate = 20.594 ns/at` (N=40000, Ada).
