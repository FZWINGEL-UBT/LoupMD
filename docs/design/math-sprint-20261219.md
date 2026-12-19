# LoupMD Math Sprint Summary (19 Dec 2026)

Consolidated from Rounds 1–3 zero-retrain swarm experiments and workstation verification (`leto`, `leeloo`, `murphy` `sm_89`; `trillian`, `coraline` `sm_86`).

## 1. Live, Verified Optimizations on `feat/math-sprint-20261219`

1. **Auto dead `plane-1` skip in `loup_store_h2` (`7720649`)**
   - Skips dead second `FP16` plane write ignored by `hgemm2_lp_64x128_kernel<LP=1>` whenever `LOUP_LOW_PRECISION=1|fp16` (unless `LOUP_LAB_H2=stock|0|w2t`; override `LOUP_SKIP_H2_LO=0|1`). Strict `LP=0` untouched.
   - `MH-1 SrTiO3` 5k `sm_89`: `19.015 → 18.510 ms` (`-505 us`, `-2.66%`).
2. **Auto `fp16 msgf` (`LOUP_MSGF_EXP=2`) under `LOUP_LOW_PRECISION=1|fp16` (`ce7d8e0`)**
   - Stores `MH-1` `msgf[0..3]` (`C=512`, `dd662f9d`/`ae0a447b`) in `2 B/elem` inside existing `float` buffers (override `LOUP_LP_MSGF_H16=0|fp16|bf16`).
   - Combined with dead `plane-1` skip on `MH-1 SrTiO3` 5k: **`19.089 → 17.779 ms` (`-1.310 ms`, `1.074×` on `sm_89`)**, **`21.749 → 21.020 ms` (`-0.729 ms`, `1.035×` on `sm_86`)**.
   - `10 ps` NVE `SrTiO3` 135 at: `+0.0001 meV/at/ps` (`sm_89`), `-0.0016` (`sm_86`).
3. **`h2bwd` default for `LP=1` on `sm_86` / `sm_89` (`2638f6a`)**
   - Measured `OMAT-0-M LP=1` `tbl → h2bwd`: `-218..-241 us` (`sm_89`), `-477..-559 us` (`sm_86`).
4. **FP32 inner `z`-loop in `pm_gather_kernel` (`a75726c`)**
   - Active whenever `LOUP_POLAR_MESH_FP32=1`. Strict `MACE-POLAR-1-M oxide` `3×` gate: **12/12 PASS** (ratios `0.20–0.92`).
5. **Opt-in `Sp-BFP-16` host-wavefront compression (`6031ec4`)**
   - `LOUP_TILE_HSTATE_BFP16=1`: `32`-float E8M0 + `int16_t` blocks (`65 B` vs `128 B` FP32 = `1.969×`). Real `OMAT-0-M` `hx`/`hdx`: `F_max = 0.0044–0.0057 meV/Å` (`30×` below `0.156` gate).
6. **Ready Headers / Tools (Not Auto-Dispatched Yet)**
   - `src/halfbond_vjet.cuh`: standalone `gconv_bwd_vjet_hb_10p_kernel` (`1.965×`, `2.2186 → 1.1291 ms`, `40 regs`, `0 B` SMEM, `0` barriers on `murphy` `sm_89`).
   - `src/spline_int16.hpp`: standalone `4×INT16+E8M0/seg` codec (`12.80×` tighter `R_rms` than `4×FP16`).
   - `tools/dev/sr_mts.py`: dual-engine self-driven `SR-MTS` `r-RESPA` driver (`ε` census PASS on all 4 pairs: `OMAT-0m→MH-1` `0.028`, `MP-0m→MH-1` `0.044`, `OFF23-s→OFF24-m` `0.056`, `POLAR-1-S→L` `0.121` ≤ `0.30`).

## 2. Cleanly Falsified / Reverted (Do Not Re-Apply)

- **Unaligned `9 B/seg` `LOUP_SPLINE_INT16=1` wiring into `gconv_bwd_planes_comb`:** failed strict `oxide` gate (`dF_max = 4.336e-4 eV/Å`, `130×` on `NaCl_2x2x2_c0`) and **regressed** `OMAT-0-M srtio3` 5k `8.424 → 11.367 ms` (`0.741×` slower) due to unaligned byte loads. Reverted.
- **Full-list `Veronese-Jet` (`10p`) standalone:** `1.000×` on `sm_89` (DRAM-bound on `weights` table read).
- **`MR-SPME` on `POLAR-1-M` `NaCl 13,824`:** `0.4–1.9%` FFT share → `1.004–1.016×` ceiling (`NO-GO`).
- **`Sp-BFP-8`:** `F_max = 0.64–1.00 meV/Å` (`4–6×` over `0.156` gate, `NO-GO`).
- **Student `s12b12` plain Verlet `dt ≥ 12 fs`:** stalled/blew up (`dt=8 fs` drifted `+0.0684 meV/at`).
