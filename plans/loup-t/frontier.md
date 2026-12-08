# Loup-T Pareto Frontier & Architecture Playbook

> **Maintenance rule:** Overwrite tables and numbers **in place** when new verified champions land. Keep one canonical table per system and never append chronological wave logs here. Historical wave logs belong in `../archive/logs/`; dead ends belong in [negative-results.md](negative-results.md); open work belongs in [backlog.md](backlog.md).

**Targets & Conventions**
- **Contract:** Conservative atomistic PES ($E$, exact $\mathbf{F} = -\nabla E$, exact virial/stress), valid across NVE/NVT/NPT/relaxation/defects/melting.
- **Accuracy bars:** Water valid $F \le 34.0\text{ meV/\AA}$ (`MACE-OFF24-medium` teacher); SrTiO₃ ideal $< 20$, stretch $\le 15$, must $< 40\text{ meV/\AA}$ (`MACE-MH-1` `omat_pbe` teacher). Molten salt & metal use `MACE-MH-1` `omat_pbe` (no hard numeric bar).
- **Speed targets:** $< 1.0\text{ ns/atom-step}$ on B200, $\le 5.0\text{ ns/atom-step}$ on A100.
- **Benchmarking standard:** 300-step FP64 NVE **Whole-MD** (`ns/atom-step`, 2 opposite-order passes, drift $\le 0.3\%$, $|\Delta E| \le 0.015\text{ meV/at}$): SrTiO₃ 320,000 atoms (600 K, skin `2.00/0.45/0.25 Å`); Water 331,776 atoms (300 K, skin `2.50/0.85/0.40 Å`). **Force-only** (`exact`) excludes skin, integration, and rebuilds.

**Canonical Pareto Plots**
- **Latest B200 Whole-MD + Force-Only (Modal `ws29a/b`, Waves 15–17 + anchors):** [pareto_3dec_p.png](../figs/pareto_3dec_p.png)
- **Latest Multi-GPU B200 + Explicit A100-80GB SXM4/PCIe + Whole-MD Anatomy (`ws23/ws24`):** [pareto_3dec_o.png](../figs/pareto_3dec_o.png)

---

## 1. SrTiO₃ Canonical Pareto Frontier (320,000 atoms, 600 K NVE)

*Engine: `LOUPT_WS` (`--basis-r2 1`, `DG=1` for `lmax=1`, `DG=2` for `lmax=2`). Note: `ws25` (V25) is ~6–18% faster on B200 than `ws27`/`ws29` (V33b) due to an unattributed `sm_100` regression tracked in [backlog.md](backlog.md); both are noted where a `ws25` point holds the B200 speed record.*

| Model | Valid / Test F (meV/Å) | Valid / Test E (meV/at) | B200 Whole / Exact (ns) | A100-80G Whole / Exact (ns) | Key Architecture & Flags | Notes / Source |
|---|---:|---:|---:|---:|---|---|
| `s21n20` | 38.28 / 30.11 | — | **1.114** / **0.850** (`ws25`)<br>1.224 / 0.923 (`ws29`) | **2.446** / **1.926** (`ws25`)<br>2.534 / 2.029 (`ws29`) | 2L `L=1` DIET NO-L0 `36/34`, `B2-V TL Cv=1 H2=8` | Fastest `<40` whole-MD; 1,292 params |
| `s14n13` | 37.43 / 29.44 | — | 1.186 / 0.910 (`ws23`) | 2.511 / 2.003 (`ws27`) | 2L `L=1` DIET NO-L0 `36/34`, `B2-V TL Cv=1 H2=16` | `<1 ns` B200 exact force |
| `s20n16` | 28.06 / 21.85 | — | **1.634** / 1.368 (`ws25`) | **3.544** / 2.973 (`ws25`) | 2L `L=2` DIET NO-L0 `36/34`, `B2-V TL` | Fastest `<30` NO-L0 |
| `s30n13` | 30.26 / 23.90 | — | 2.116 / 1.800 (`ws29`) | 4.207 / 3.661 (`ws29`) | `L=1` `B2-R` `rc=3.4` (`sp2+t3`) | `ws29` anchor |
| `s22n36` | **18.39** / 13.62 | — | **2.087** / **1.688** (`ws25`)<br>2.248 / 1.796 (`ws29`) | **4.803** / **3.859** (`ws25`)<br>5.043 / 4.019 (`ws29`) | 2L `L=1` DIET `+dir+quad` `35/33 r0=4.0`, `B2-V TL` | **Fastest `<20` ideal bar** (1,556 params, `<5 ns` A100!) |
| `s32w05` (`dag_s1`) | 17.57 / 13.03<br>(**15.40** / 11.81) | 0.101 / 0.068<br>(0.137 / 0.073) | 2.897 / 2.314 (`ws29`) | 6.014 / 4.870 (`ws29`) | `s22n36` + `rad_rank=4 nb=12 l0=6 38/36` | `dag_s1` DAgger gives `-2.17 meV/Å` at `0 ns` cost |
| `s20n19` | 14.91 / 11.88 | — | 3.026 / 2.521 (`ws29`) | 6.065 / 5.014 (`ws29`) | 2L `L=2` `train_melt.xyz` | **5,000 K ramp-safe** (`6/6` blocks, `0.109 eV/Å` hot) |
| `s14n12` | **10.44** / 7.39 | — | **2.702** / **2.335** (`ws25`) | **5.998** / **5.024** (`ws27`) | 2L `L=2` C=16 `+dir` `35/33 r0=4.0`, `B2-V TL Cv=1` | **Sweet-spot `~10 meV/Å` champion** |
| `s12b12` | **8.16** / 5.72 | — | **3.348** / **2.706** (`ws25`)<br>3.637 / 2.848 (`ws29`) | **7.312** / **5.734** (`ws29`) | 2L `L=2` C=16 `+dir` `38/36 r0=4.5`, `B2-V TL` | **Fastest `<9 meV/Å` whole-MD** |
| `s12b09` | **7.44** / 5.21 | — / 0.015 | **3.838** / **3.162** (`ws25`) | **8.630** / **7.056** (`ws21`) | 2L `L=2` C=16 `+dir` `40/38 r0=5.5`, `B2-V TL` | **Fastest `<7.5 meV/Å` whole-MD** |
| `s31n06` | 7.62 / 5.31 | — | 6.336 / 5.657 (`ws29`) | 12.659 / 11.195 (`ws29`) | `L=2` `B2-R` `gram8` `40/35` | Wave 15 `B2-R` |
| `s31n07` | **6.39** / 4.37 | — | **7.329** / **6.131** (`ws29`) | **14.905** / **12.349** (`ws29`) | `L=2` C=16 `+dir` `gram8` `B2-R` `45/38` | **Best Modal-timed `<6.5 meV/Å`** |
| `dag_s7_fmr2b3` | **5.98** / 4.26 | 0.022 / 0.014 | *Ada `34.7 ns` whole* | — | `FMR-3` `rc=5.5 rb=3.8` scalar far `iter=2` + DAgger | `LOUPT_WS` verified (`ws dev 0.34`), 10 ps NVE pass |
| `dag_s3_fmr2b5` | **5.88** / 4.20 | 0.041 / 0.015 | *Ada `38.2 ns` whole* | — | `FMR-3` `rc=5.5 rb=3.8` `PACK20 iter=2` + DAgger | `fmr2b5` `6.00/4.14`; `melt_dag_fmr2b5` **7.04/5.41** (`5/5` 5,000 K safe) |
| `sf_fmr2b5_l3` | **5.59** / **3.91** | 0.030 / 0.018 | *trainer-only* | — | `L=3` `FMR-3` `PACK20 iter=2` (15.1k params) | **All-time single-model STO record** (breaks `<4.0` test) |

*Note: On STO, `dt = 1.75–2.0 fs` is verified safe over 10 ps NVE (`|dE| <= 0.011 meV/at` at `1.75 fs`; `<= 0.018` at `2.0 fs`), yielding `1.75–2.0×` ns/day without HMR.*

---

## 2. Water Canonical Pareto Frontier (331,776 atoms, 300 K NVE, bar $\le 34.0\text{ meV/\AA}$)

*Engine: `LOUPT_WS` (`--basis-r2 0 --warp 2.0`, `DG=2` for `lmax=2`, `DG=1` for `lmax=1`).*

| Model | Valid / Test F (meV/Å) | Valid / Test E (meV/at) | B200 Whole / Exact (ns) | A100-80G Whole / Exact (ns) | 5060 Ti Whole (ns) | Key Architecture & Flags | Notes / Source |
|---|---:|---:|---:|---:|---:|---|---|
| `s23n05w` | 33.22 / 33.22 | 0.400 / 0.239 | **3.062** / **2.133** (`ws25`) | 6.895 / 4.833 (`ws27`) | 14.90 | 2L `B2-R` NO-L0 `rc2=4.8` FT `pack20` | Fastest B200 `<34` whole-MD |
| `s12b06w` | 33.26 / 33.33 | — | 3.192 / 2.126 (`ws25`)<br>3.304 / 2.176 (`ws29`) | **6.842** / 4.630 (`ws27`)<br>6.871 / 4.648 (`ws29`) | — | 1L `B2-P` NO-L0 `rc=4.2` + `FUSE_TAIL` | Fastest A100 `<34` whole-MD |
| `water_radial4_cal` | **32.39** / 32.52 | 0.414 / — | — | — | **14.04** | 4 learned L1 radials + cal tail + **16-bit angular replay** | **Fastest 5060 Ti `<34`** (private replay engine) |
| `s22n40w` | 31.60 / 31.93 | — | **3.552** / 2.605 (`ws25`) | **7.900** / 5.708 (`ws25`) | 15.91 | 2L `B2-R` C=16 NO-L0 `33/45` FT `H2=16` | Strong `<32` anchor |
| `s32c02w` (`dag_w3`) | 31.17 / 31.25<br>(**30.75** / 30.84) | 0.359 / 0.207<br>(0.266 / 0.196) | 3.811 / 2.632 (`ws29`) | **7.593** / 5.276 (`ws29`) | — | 2L `B2-R` NO-L0 `pack20 nb=12 rc=4.8` | `dag_w3` dominates on all metrics at `0 ns`; `U1` r-RESPA `k=3` cuts eff. step `2.37×` |
| `s20n41w` | 29.30 / 29.52 | — | **4.188** / 3.068 (`ws25`) | **9.373** / 6.752 (`ws25`) | — | 2L `B2-R` C=16 NO-L0 `36/50` FT `H2=16` | Fastest `<30` whole-MD |
| `s32w02w` | 28.25 / 28.49 | — | 5.015 / 3.775 (`ws29`) | 9.640 / 7.383 (`ws29`) | — | `L=1` `B2-R` `pack20 efg1 rc=4.8` (`DG=1`) | Fast `L=1` `<29` |
| `s15n08w` | 27.36 / 27.43 | — | **4.746** / 3.452 (`ws25`) | **10.571** / 7.602 (`ws25`) | — | 2L `B2-R` C=16 NO-L0 `36/55 H2=16` | `<28` champion |
| `s29n15w` | 27.24 / — | — | 5.609 / 4.377 (`ws29`) | 10.904 / 8.549 (`ws29`) | — | `B2-R` `pack20 efg2 rv4 rq3 skip` | Wave 13 |
| `s32w07w` (`u1_dag`) | 25.17 / 25.46<br>(**24.53** / 24.69) | —<br>(0.195 / 0.169) | 7.362 / 5.931 (`ws29`) | 14.688 / 11.827 (`ws29`) | — | `L=2` `B2-R` `pack20 efg2 rc=4.8` | `u1_dag` + `k=3` r-RESPA gives `2.58×` speedup on Ada |
| `s32w12w` | **23.31** / 23.53 | — | **7.596** / 6.108 (`ws29`) | **14.959** / 12.111 (`ws29`) | — | `B2-R` `q2d1Q1 rc=5.2/3.5` | Strong `<24` frontier |
| `s29n04w8` | 20.46 / — | — | 9.643 / 7.885 (`ws29`) | 19.151 / 15.832 (`ws29`) | 36.09 | `B2-R` `q4d2Q1 NB=8 55/36` | First `~20 meV/Å` Water |
| `s32w08w` | **18.99** / 19.02 | — | **10.154** / 8.357 (`ws29`) | **19.922** / 16.684 (`ws29`) | — | `s29n04w8` + `sp2 + nb2=12` | Best `<19` speed/acc ratio |
| `s31n19w` | 18.76 / 18.80 | 0.157 / — | 10.891 / 9.086 (`ws29`) | 20.998 / 17.730 (`ws29`) | 39.15 | `q4d2Q1 NB=8 H2=32 sp2 t3 nb2=12` | Deployed-fit 5060 Ti `18.725 @ 39.15`; pruned `H2=16` `19.06 @ 38.05` |
| `s31n20w` | **18.60** / 18.74 | 0.099 / 0.104 (`dag`) | **11.442** / 9.641 (`ws29`) | **22.554** / 19.228 (`ws29`) | — | `s31n19w` + `--l1-gram 1` | **Best Modal-timed Water** (`dag_w4` halves `valid_E`) |
| `u1_dag_s31n20w` | **18.03** / **18.12** | **0.096** / 0.103 | *Ada `14.54` eff `k=3`* | — | — | `s31n20w` + `U1-Water` intra residual + DAgger | **All-time Water record** (`close_F 69.59`, `2.68×` r-RESPA) |

---

## 3. Molten Salt (`LiCl-NaCl-KCl`, 1,200 K) Canonical Frontier

*4 species (`S=4`). V16 engine uses `--l0-cs 1 --l0-c 2 --nb 8` (16 `G` columns); `LOUPT_WS` does not yet support 4-species `FMR-3`.*

| Model | Valid / Test F (meV/Å) | Valid / Test E (meV/at) | A100 Force-Only (ns) | Key Architecture & Flags | Notes / Source |
|---|---:|---:|---:|---|---|
| `sf8` | 9.25 / — | — | **12.22** (V16) | 2L `L=2` `B2-V`, `rc=6.0/5.95`, `l0-cs c0=2 nb=8`, `K3` | 552 train frames (`train_big`), V16 engine |
| `sg5` | **8.51** / — | — | **12.46** (V16) | 2L `L=3` `B2-V`, `rc=6.0/5.95`, `l0-cs c0=2 nb=8`, `K3` | Best A100-timed Salt speed/acc |
| `sf1` | 8.96 / — | — | 12.82 (V16) | 2L `L=2` `B2-V`, `rc=6.5/6.0`, `l0-cs c0=2 nb=8`, `K3` | 552 frames |
| `sf4` | **8.32** / — | — | 13.08 (V16) | 2L `L=3` `B2-V`, `rc=6.5/6.0`, `l0-cs c0=2 nb=8`, `K3` | Best V16-timed Salt accuracy |
| `fmr_ms_l3_iter2` | 14.14 / 14.05 | 0.392 / 0.357 | *trainer-only* | `L=3` `B2-R` `FMR-3` `rc=6.5 rb=4.5 PACK20 iter=2` | 152 frames (600 ep): `-45%` vs 1L `rc=6.5`, `-36%` vs `rc=5.5` |
| `trainer-best` | **7.16** / — | — | *trainer-only* | 2L `L=3` `B2-V`, `rc=6.0/5.95`, `nbv=8 Cv=8 K16 + A2` | 552 frames (`train_big`) |

---

## 4. Metal (`NbMoTaW` bcc HEA, 300–2,400 K) Canonical Frontier

*4 species (`S=4`), rms $F = 1.23\text{ eV/\AA}$. Angular order ($\ell_{\max}=3, 4$) and 3-body Gaunt invariants dominate; `B2-V` still beats `B2-R` on HEA.*

| Model | Valid F 360 / 720 fr (meV/Å) | Valid / Test E (meV/at) | A100 Force-Only (ns) | Key Architecture & Flags | Notes / Source |
|---|---:|---:|---:|---|---|
| `hn3` | 62.2 / **59.3** | — | **10.89** (V16) | 2L `L=3` `B2-V`, `rc=5.0/3.6`, `l0-cs c0=2 nb=8`, `K3` | **Fastest A100 HEA** (short `rc2=3.6` costs only +1.3%) |
| `hm1` | 74.9 / 71.4 | — | 12.47 (V16) | 2L `L=2` `B2-V`, `rc=5.0/4.6`, `l0-cs c0=2 nb=8`, `K3` | `L=2 -> L=3` gives `-18%` error |
| `hn1` | 61.4 / **58.6** | 0.520 / 0.471 | 12.67 (V16) | 2L `L=3` `B2-V`, `rc=5.0/4.6`, `l0-cs c0=2 nb=8`, `K3` | Beats `B2-R` (`hea_b2r_l3_rc50` 67.3 / `fmr_hea` 66.9) |
| `ho1` | 58.5 / **55.3** | — | 18.14 (V16) | `hn1` + `Cv=8 nbv=8` (generic L2 kernel) | Best V16-timed HEA accuracy |
| `trainer-best` | — / **48.84** | — | *trainer-only* | 2L `L=4` `B2-V`, `Cv=8 nbv=8`, all 7 Gaunt `--k3g` paths | `L=4` supplies first cubic invariant (`-5.5%` + `-4–6%` Gaunt) |

---

## 5. What Actually Moves the Pareto Frontier

1. **Resolution beats width everywhere:** Edge work scales with $\text{edges} \times (\ell_{\max}+1)^2 \times n_b$, while channel widths (`C`, `H`, `K2`, `Cm`, `H2`) barely move accuracy or speed. Zero-engine-cost spline resolution upgrades (`--l0 6 --nb2 12 --tail-k 12`, `--rad-rank 4 --nb 12`) buy `-0.3` to `-1.7 meV/Å` for `0.000 ns`.
2. **Match Layer 2 to the chemistry:**
   - **SrTiO₃:** Compact 2L `B2-V TL` (`--b2v-terms tl --Cv 1`) dominates whole-MD from `7.4` to `38 meV/Å`. For `<6.5 meV/Å`, `B2-R` + `FMR-3` (`--b2r-iter 2`) takes over.
   - **Water:** `NO-L0` `B2-R` (Schur-Polar with fused pair tail `rc2=4.5–5.5`) dominates whole-MD (`18.6–33.2 meV/Å`), avoiding the 3rd CSR list and Layer-0 rebuild tax.
   - **Molten Salt:** Range-bound in Layer 2 (`rc2 >= 6.0`); `FMR-3` (`PACK20 iter=2`) cuts error `-36%` vs `rc=5.5`.
   - **Metal HEA:** Angular/body-order bound (`lmax=3/4`, Gaunt triples); `B2-V` beats `B2-R`.
3. **`--l0-quad 1` (`+dir+quad`, zero `l0vec`) is the `L=1` secret sauce:** Supplies missing $\ell=2$ geometry to `L=1` (`K3=0`) and `L=2 DIET` models for `-3.6` to `-6.4 meV/Å` on STO (`s22n36` `18.39 @ 2.09 ns` B200) and `-8.4` to `-10.4` on Water, without `--l0-vec`'s expensive CG edge channels.
4. **Radial basis is chemistry-specific:** `--basis-r2 1` (zero-`rsqrtf` solid harmonics + $s=(r/r_c)^2$) wins on STO speed & FP16 parity; Water **must** use `--basis-r2 0 --warp 2.0` to resolve the 0.96 Å O–H bond (`--basis-r2 1` hurts Water `+1.5–3 meV/Å`).
5. **`FMR-3` (banded multipoles + `iter=2` relay):** Major win on STO (`6.00/4.14`, `sf_l3` `5.59/3.91`) and Molten Salt (`-36%`), **KILLED on Water** (outer H displacements carry strong O–H dipole coupling past 3.6 Å).
6. **Zero-runtime-cost training & MD multipliers:**
   - **On-policy DAgger** (`250` committee-relabeled frames): `-0.6` to `-2.2 meV/Å` at `0 ns` cost (`dag_s1_s32w05`, `dag_w3_s32c02w`, `dag_s3_fmr2b5`).
   - **MD timestepping:** STO holds `dt = 1.75–2.0 fs` (`1.75–2.0×` ns/day); non-reactive Water with `U1-Water` analytic intra residual + exact-NVE `k=3` r-RESPA (`0.5 / 1.5 fs`) achieves **`2.37–2.68×` effective speedup** while improving accuracy (`u1_dag_s31n20w` `18.03/18.12`).
   - **High-T STO stability:** Mandatory `train_melt.xyz` (`melt_dag_fmr2b5` `7.04/5.41`, `s20n19` `14.91`, `5/5` blocks survive 5,000 K ramp).
7. **Whole-MD engine wins (`LOUPT_WS`):** Zero-atomic symmetric-gather kernels + 3-tier neighbor lists + `PART_L2` front-live/back-skin CSR + GPU-resident CUDA Conditional Graph + fused Verlet cut Water rebuilds `-45%` and STO whole-MD overhead to `~0.26–0.40 ns`. Always use `DG=1` for `lmax=1` NVE (`DG=2` leaks energy).

---

## 6. Alternative Architecture & Local Follow-On Tracks

Beyond mainline `LOUPT_WS` (`B2-V` / `B2-R`), four experimental tracks have verified results (full specs, all tries, and negative outcomes in [tce-and-experimental-architectures.md](tce-and-experimental-architectures.md)):

| Track | Best Verified Result | Key Contribution & Verdict | Status & Link |
|---|---|---|---|
| **`TC-UniMP v2/v3` (2-Hop TC-MPNN + Bug-Fixed `LOUPT_WS` on 5060 Ti `sm_120`)** | STO Acc `6.15 / 4.20` (`48.90 ns`), 1-List `7.04 / 4.91` (`45.82 ns`); Water `M2=32` `17.88 / 18.00` (speed-killed), `L2 shC=1` `20.90 @ 37.90 ns` & `25.01 @ 33.57 ns`; Salt (`S=4, L=3`) **`7.18 / 7.11 @ 50.94 ns`** *(all 5060 Ti whole-MD; `5/5` 10 ps NVE `<= +0.0133 meV/at`, `0` sanitizer errors)* | Beats `s31n07` on STO accuracy (`6.15/4.20` vs `6.39/4.37`), beats V16 `sf4` on Salt (`7.18` vs `8.32`) in full `S=4` whole-MD, and beats bug-fixed `s31n20w` (`40.83 ns`) on Water `L2 shC=1` (`33.57–37.90 ns`), **but loses on STO/Water Acc speed** (`48.9 vs 32.48 ns` STO; `51.3 vs 40.83 ns` Water) due to `perC` `S`-species backward fragmentation + 2-hop 3-GEMM/`PACK64` floor; also delivered the **`LOUPT_WS` `L1_GRAM` `2 blk/SM` fix** (`s31n07` `32.48 ns`, `s31n20w` `40.83 ns` on 5060 Ti) | Complete (Screen-0/1/2 done, 8 Dec 2026); [tc-unimp-v2-design.md](tc-unimp-v2-design.md#5-measured-screen-0--screen-1--screen-2-results-rtx-5060-ti-sm_120-8-dec-2026) |
| **`TC-Edge` (`TCE-Rad` / `TCE-Rad-TS`, `TCE16c` on Ada `sm_89`)** | STO: `00s` **`6.09 / 4.27`** (`~23 ns`), `00m` **`6.30 / 4.41 @ 22.64 ns`**, `00r` `M=0` **`8.91 / 6.32 @ 17.08 ns`**, `00b` `16.42 @ 13.25 ns`; Water: `00t` `U1+TS` **`20.92 / 21.02`**, `00o` `22.88 @ 32.36 ns` *(all force-only `sm_89`)* | All-Tensor-Core (`mma.m16n8k16`) edge + atom contractions with learned degree-11 radials & two-scale scalar long branch; beats `LOUPT_WS` on Ada at `< 6.5 meV/Å` STO (`22.64` vs `24.13–32.79 ns` force), trails on fast tier; `0` spills, 10 ps NVE `<= +0.013 meV/at` | Active (`TCE17` compiled; whole-MD & B200/A100 pending); [tce-and-experimental-architectures.md](tce-and-experimental-architectures.md#1-tc-edge-tce1--tce-rad--tce-rad-ts-kernels-tce1tce17) |
| **`U1-Water` + Exact-NVE r-RESPA (`LOUPT_WS` on Ada `sm_89`)** | `u1_dag_s31n20w` **`18.03 / 18.12 @ 14.54 ns/eff`** (`2.77×`), `u1_dag_s32w07w` **`24.53 @ 9.80 ns/eff`** (`2.65×`), `s32c02w_u1` `31.45 @ 5.70 ns/eff` (`2.37×`, est. `~1.61 ns` B200) | 10-term analytic Morse O–H + angle residual removes `68.6%` of raw force and gives `4.62×` timescale gap for exact-NVE `k=3` (`0.5 / 1.5 fs`) r-RESPA on non-reactive Water | Verified win; generalized reactive `E_fast` is `P1.1` in [backlog.md](backlog.md); [tce-and-experimental-architectures.md](tce-and-experimental-architectures.md#3-u1-water-analytic-intramolecular-residual--exact-nve-r-respa--verified-win) |
| **`MS1-v2` (Mono-Sweep) & `Loup-T-DF` (Direct Force)** | `MS1-v2`: STO `14.03 / 10.67 @ 23.6 ns` (`sm_89`), Water `28.25 @ 35.7 ns`; `Loup-T-DF`: STO `60.4–64.4` (`3.8 Å`), `33.23` (`4.5 Å`), Water `47.01` | `MS1-v2` passes parity/NVE but is `~2.5×` slower than `LOUPT_WS` `dag_s1_s32w05` (`8.91 ns`); `Loup-T-DF` **KILLED (8 Dec)** on `3.4–4.9×` underfitting | Closed / negative; [tce-and-experimental-architectures.md](tce-and-experimental-architectures.md#2-ms1--ms1-v2-mono-sweep-table-free-simt-student--superseded) & [negative-results.md](negative-results.md) |
| **Bond-Student / Calibration (Local 5060 Ti)** | `water_radial4_calibrated` **32.40 meV/Å @ 15.29 ns**; `s31n19w` deployed-fit **18.725 @ 39.15 ns**; STO short-contact cap **6/6** 5,000 K ramp at unchanged cold F | Joint E/F/stress pair-table calibration cuts Water pressure/stress RMSE **-74%** (`0.43 -> 0.11 meV/Å³`) at ~0% runtime cost; 4 learned shared L1 radials; conservative cation/O–O short-contact distance cap for STO (bond-centered water `94.11` killed) | Complete; see [../bond-student/frontier.md](../bond-student/frontier.md) |
| **Probe-Density / Angular Compression (Local 5060 Ti)** | `water_radial4_calibrated` + **16-bit angular replay**: **32.39 meV/Å @ 14.04 ns** (clean build `14.09 ns`, **-7.3%** whole-MD, `162 -> 40.5 MiB`) | Stores 8 raw L1 densities (128 B/atom) and regenerates 32 projections in backward pass with zero retraining; 12-bit & FP8 rejected on NVE drift; 5-probe water (`82.84`) & sparse dictionary (`49.69`) killed on accuracy | Complete; see [../probe-density-student/README.md](../probe-density-student/README.md) |

*Related live docs:* [spec.md](spec.md) · [tce-and-experimental-architectures.md](tce-and-experimental-architectures.md) · [negative-results.md](negative-results.md) · [gpu-kernel-playbook.md](gpu-kernel-playbook.md) · [training-and-optimizers.md](training-and-optimizers.md) · [backlog.md](backlog.md)
