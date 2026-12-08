# LoupMD Distilled-Student Plans (`fast-tiers`)

Welcome to the documentation hub for per-system distilled machine-learning interatomic potentials (MLIPs) on the `fast-tiers` branch. Every student here computes a **conservative** potential energy surface ($E$, exact forces $\mathbf{F} = -\nabla E$, exact virial/stress) distilled from MACE teachers (`MACE-MH-1` `omat_pbe` and `MACE-OFF24-medium`) and runs natively in CUDA/C++.

---

## Quick-Start Reading Order (`loup-t/`)

Read the seven live documents in [`loup-t/`](loup-t/) in this order:

1. **[`loup-t/frontier.md`](loup-t/frontier.md)** — Current Pareto champions, accuracy/speed targets, and architecture playbook across SrTiO₃, Water, molten salt, and metal.
2. **[`loup-t/spec.md`](loup-t/spec.md)** — Canonical mathematical, precision, and engine specification for mainline `Loup-T` (`src/train/loupt/`, `LOUPT_WS`, and `V16`).
3. **[`loup-t/tce-and-experimental-architectures.md`](loup-t/tce-and-experimental-architectures.md)** — Complete catalog of all alternative & post-Wave-17 architectures and tries — both wins and dead ends (`TC-Edge` `TCE1–TCE17`, `TCE-Rad`, `TCE-Rad-TS`, `MS1` / `MS1-v2`, `U1-Water` r-RESPA, `Loup-T-DF`, `S-F lmax=3`, Sr-mask, `P3`, `A8`, `S-D`).
4. **[`loup-t/gpu-kernel-playbook.md`](loup-t/gpu-kernel-playbook.md)** — CUDA roofline (`wi/atom`) models, cross-GPU portability rules (B200/H200/A100/Ada/Blackwell), and whole-MD neighbor-list/NVE recipes.
5. **[`loup-t/training-and-optimizers.md`](loup-t/training-and-optimizers.md)** — Blocked SOAP + Cautious Adam recipes, `D1` locality profiles, DAgger/melt stability, committee ensembles, and experimental discipline.
6. **[`loup-t/negative-results.md`](loup-t/negative-results.md)** — Searchable ledger of killed architectures, kernels, precision schemes, and optimizer choices (check **before** proposing new work).
7. **[`loup-t/backlog.md`](loup-t/backlog.md)** — Strictly open, untried, or in-progress P0/P1/P2/P3 work with concrete next actions and exit gates.

---

## The Three Student Generations

| Generation | Name / Track | Where It Lives | Summary |
|---|---|---|---|
| **Gen 1** | **Loup-S** | [`archive/studies/LOUP_S_DESIGN.md`](archive/studies/LOUP_S_DESIGN.md) | First per-system MACE-family student (`s64l0`/`s64r8`, Stage 0–Phase 2) and native `libloupstrain` trainer; established SOAP + gauge-centered distillation. |
| **Gen 2** | **FastLR-SK** | [`../docs/loupgym/distill.md`](../docs/loupgym/distill.md) | Compact low-rank symmetric-kernel students integrated into the LoupGym distillation pipeline; proved sub-10 ns A100 feasibility and motivated the sub-1 ns B200 redesign. |
| **Gen 3 (Active)** | **Loup-T (`LOUPT_WS`)** | [`loup-t/`](loup-t/) | Native CUDA C++ trainer (`src/train/loupt/`) and workspace-fused MD engines targeting `< 1.0 ns/atom-step` on B200 and `<= 5.0 ns/atom-step` on A100. |
| **Gen 3 (Experimental Tracks)** | **`TC-Edge` (`TCE1–17`), `U1-Water` r-RESPA, `MS1-v2`, `Loup-T-DF`** | [`loup-t/tce-and-experimental-architectures.md`](loup-t/tce-and-experimental-architectures.md) | All-Tensor-Core edge+atom `TCE-Rad` / `TCE-Rad-TS` (`TCE16c` verified on Ada `sm_89`, `TCE17` compiled), `U1-Water` `2.4–2.8×` exact-NVE r-RESPA, plus shelved/killed `MS1-v2` and `Loup-T-DF`. |
| **Gen 3 (Local 5060 Ti tracks)** | **Bond Student** & **Probe-Density Student** | [`bond-student/frontier.md`](bond-student/frontier.md), [`probe-density-student/README.md`](probe-density-student/README.md) | Self-contained experimental tracks exploring bond-explicit water models (killed), pair-table calibration & STO short-contact caps (won), and 16-bit angular-state replay compression (won) on RTX 5060 Ti. *(Do not move these directories; executable scripts hardcode their paths.)* |

---

## Active Strategy & Transfer Plans

- **[`loup-t/tc-unimp-v2-design.md`](loup-t/tc-unimp-v2-design.md)** — Red-team-vetted next-generation student architecture (`TC-UniMP v2` + `TC-UniMP-Lite`) co-designed from all `LOUPT_WS` & `TCE16c` lessons, with Screen-0/1/2 falsification gates.
- **[`next-2x-student-ideas.md`](next-2x-student-ideas.md)** — Bottleneck math, kill criteria, and experimental screening for the next 2× speedup beyond current `LOUPT_WS` (including `U1-Water` r-RESPA, `FMR-3`, and killed screens).
- **[`loupmd-foundation-from-student-kernels.md`](loupmd-foundation-from-student-kernels.md)** — Plan for transferring student-kernel wins back into full LoupMD foundation models.
- **Core `release/v1` docs (shared across branches):** [`stage-0-ground-rules.md`](stage-0-ground-rules.md), [`stage-1-core-api.md`](stage-1-core-api.md), [`baseline-20261115.md`](baseline-20261115.md).

---

## Canonical Figures (`figs/`)

Top-level [`figs/`](figs/) holds only the current canonical plots and their plotting scripts (historical snapshots live in [`figs/archive/`](figs/archive/)):

- **Latest B200 Whole-MD + Force-Only Pareto (Modal `ws29a/b`, Waves 15–17 + anchors):** [`figs/pareto_3dec_p.png`](figs/pareto_3dec_p.png) ([`pareto_3dec_p.py`](figs/pareto_3dec_p.py))
- **Prior B200 / A100 Reference Pareto (`ws28` / Waves 1–14):** [`figs/pareto_3dec_o.png`](figs/pareto_3dec_o.png) ([`pareto_3dec_o.py`](figs/pareto_3dec_o.py))
- **Optimizer Benchmark (SOAP vs Muon vs Adam on SrTiO₃ `s64l0`):** [`figs/optimizers_3dec.png`](figs/optimizers_3dec.png) ([`optimizers_3dec.py`](figs/optimizers_3dec.py))

---

## Archive

Historical wave logs, closed Gen 1/Gen 2 studies, deep-research prompts, and old figure snapshots are catalogued in **[`archive/README.md`](archive/README.md)**.

---

## Documentation Hygiene Rules

Keep this tree clean and navigable forever by following four rules:

1. **Overwrite live docs in place:** Update [`loup-t/frontier.md`](loup-t/frontier.md) and [`loup-t/spec.md`](loup-t/spec.md) in place when verified champions or equations change — never append chronological wave logs.
2. **Log failures immediately:** Record every failed or killed experiment in [`loup-t/negative-results.md`](loup-t/negative-results.md) (one concise table row with numbers and root cause) the moment it is killed.
3. **Keep the backlog strictly open-only:** [`loup-t/backlog.md`](loup-t/backlog.md) lists only untried or in-progress work; move completed items to [`loup-t/frontier.md`](loup-t/frontier.md) (if won) or [`loup-t/negative-results.md`](loup-t/negative-results.md) (if killed).
4. **Archive raw dumps and old snapshots:** Put raw session/wave logs in [`archive/logs/`](archive/logs/), closed studies in [`archive/studies/`](archive/studies/), prompts in [`archive/prompts/`](archive/prompts/), and historical figure snapshots in [`figs/archive/`](figs/archive/).
