# Distilled-Student Documentation Archive

This directory preserves historical wave logs, closed Gen 1 / Gen 2 studies, research prompts, and old Pareto figure snapshots with zero data loss. All actionable findings have been distilled into the seven live documents in [`../loup-t/`](../loup-t/).

---

## 1. Chronological Logs & Assessments (`logs/`)

| Archived File | Date / Era | Contents | Superseded By (Live Doc) |
|---|---|---|---|
| [`logs/fast-student-redesign.md`](logs/fast-student-redesign.md) | 30 Nov – 3 Dec 2026 | Original Loup-T sub-1 ns redesign plan and chronological build/kernel/experiment waves (`FSR` rounds). | [`../loup-t/frontier.md`](../loup-t/frontier.md), [`../loup-t/spec.md`](../loup-t/spec.md), [`../loup-t/gpu-kernel-playbook.md`](../loup-t/gpu-kernel-playbook.md) |
| [`logs/loup-t-history-digest.md`](logs/loup-t-history-digest.md) | 3 Dec 2026 | Condensed history digest summarizing early Loup-T waves (`FSR`, `DRA`, `SPEC`, `FT`) and ruled-out ideas. | [`../loup-t/frontier.md`](../loup-t/frontier.md), [`../loup-t/negative-results.md`](../loup-t/negative-results.md) |
| [`logs/loup-t-ideas-to-try.md`](logs/loup-t-ideas-to-try.md) | 3 – 8 Dec 2026 | Ranked queue of ideas (`DR1`–`DR5`, `P1`), `LOUPT_WS` Waves 7–17 (`ws8–ws29`), `FMR-3`, `MS1-v2`, `U1-Water` r-RESPA, and `TC-Edge` (`TCE1–TCE16c`). | [`../loup-t/tce-and-experimental-architectures.md`](../loup-t/tce-and-experimental-architectures.md), [`../loup-t/frontier.md`](../loup-t/frontier.md), [`../loup-t/negative-results.md`](../loup-t/negative-results.md), [`../loup-t/backlog.md`](../loup-t/backlog.md) |
| [`logs/ilmlip-a100-h100-kernels.md`](logs/ilmlip-a100-h100-kernels.md) | 28 Nov 2026 | Offline register/spill census (`sm_80`, `sm_90`, `sm_120`) and A100/H100 kernel plan for FastLR-SK students. | [`../loup-t/gpu-kernel-playbook.md`](../loup-t/gpu-kernel-playbook.md) |
| [`logs/deep-research-assessment-2026-12-03.md`](logs/deep-research-assessment-2026-12-03.md) | 3 Dec 2026 | Technical assessment of the three B200 architecture proposals (`A`, `B`, `C`) from the deep-research report. | [`../loup-t/negative-results.md`](../loup-t/negative-results.md), [`../loup-t/gpu-kernel-playbook.md`](../loup-t/gpu-kernel-playbook.md) |

---

## 2. Closed Studies & Superseded Specs (`studies/`)

| Archived File | Date / Era | Contents | Superseded By (Live Doc) |
|---|---|---|---|
| [`studies/loup-t-spec-v0.md`](studies/loup-t-spec-v0.md) | 30 Nov 2026 | Initial Loup-T model and training equations (`plans/loup-t-spec.md` v0) written for the native trainer bring-up. | [`../loup-t/spec.md`](../loup-t/spec.md) |
| [`studies/fast-tiers.md`](studies/fast-tiers.md) | 30 Nov 2026 | Three-route study on `fast-tiers` (Colab A100-40GB measurements) that motivated the Loup-T redesign. | [`../loup-t/frontier.md`](../loup-t/frontier.md), [`../loup-t/gpu-kernel-playbook.md`](../loup-t/gpu-kernel-playbook.md) |
| [`studies/LOUP_S_DESIGN.md`](studies/LOUP_S_DESIGN.md) | Nov 2026 (Gen 1) | Original Loup-S per-system student architecture design, Stage 0 qualification contract, and Ada baselines. | [`../loup-t/spec.md`](../loup-t/spec.md), [`../loup-t/training-and-optimizers.md`](../loup-t/training-and-optimizers.md) |
| [`studies/loup-s-stage0.md`](studies/loup-s-stage0.md) | Nov 2026 (Gen 1) | Loup-S Stage 0 working record tracking label integrity, 3× gates, and qualification blocks. | [`../loup-t/training-and-optimizers.md`](../loup-t/training-and-optimizers.md) |
| [`studies/loup-s-training-engine.md`](studies/loup-s-training-engine.md) | 24 Nov 2026 (Gen 1) | Design for the in-house differentiable FP32 training backend (`loupmd/fasttrain`) prior to Stage 1. | [`../loup-t/training-and-optimizers.md`](../loup-t/training-and-optimizers.md) |
| [`studies/loup-s-training-review.md`](studies/loup-s-training-review.md) | Nov 2026 (Gen 1) | Zero-CU audit of Loup-S training optimizations and label-integrity gates before Stage 1. | [`../loup-t/training-and-optimizers.md`](../loup-t/training-and-optimizers.md) |
| [`studies/handoff-loup-s-train.md`](studies/handoff-loup-s-train.md) | 25 Nov 2026 (Gen 1) | Session handoff for optimizing the native Loup-S training engine (`libloupstrain`). | [`../loup-t/training-and-optimizers.md`](../loup-t/training-and-optimizers.md) |
| [`studies/ideas-loup-s.md`](studies/ideas-loup-s.md) | Nov 2026 (Gen 1) | Proposed faster Loup-S student experiments built on Phase 2 starting points. | [`../loup-t/negative-results.md`](../loup-t/negative-results.md), [`../loup-t/frontier.md`](../loup-t/frontier.md) |
| [`studies/loup-s-phase2-distill-results.md`](studies/loup-s-phase2-distill-results.md) | Nov 2026 (Gen 1) | Loup-S Phase 1 & Phase 2 distillation benchmark tables (SrTiO₃, Water, Salt, Metal on 5060 Ti / 4000 Ada). | [`../loup-t/frontier.md`](../loup-t/frontier.md) |

---

## 3. Research & Session Prompts (`prompts/`)

| Archived File | Date / Era | Contents | Distilled Outcome |
|---|---|---|---|
| [`prompts/antigravity-prompt-sto-10ns.md`](prompts/antigravity-prompt-sto-10ns.md) | Late Nov 2026 | Prompt for designing a `< 10 ns/atom-step` SrTiO₃ student on A100. | [`../loup-t/frontier.md`](../loup-t/frontier.md) |
| [`prompts/deep-research-prompt-architectures.md`](prompts/deep-research-prompt-architectures.md) | Early Dec 2026 | Deep-research prompt soliciting fast conservative per-system MLIP architectures for A100/B200. | [`../loup-t/negative-results.md`](../loup-t/negative-results.md), [`../loup-t/backlog.md`](../loup-t/backlog.md) |
| [`prompts/deep-research-prompt-b200-mlip.md`](prompts/deep-research-prompt-b200-mlip.md) | 3 Dec 2026 | Self-contained deep-research prompt for a tiny-MLIP architecture co-designed for B200. | [`../loup-t/gpu-kernel-playbook.md`](../loup-t/gpu-kernel-playbook.md), [`../loup-t/negative-results.md`](../loup-t/negative-results.md) |
| [`prompts/deep-research-prompt-new-ideas.md`](prompts/deep-research-prompt-new-ideas.md) | Early Dec 2026 | First-principles architecture-invention prompt targeting `< 2 ns/atom-step` conservative MLIPs. | [`../loup-t/backlog.md`](../loup-t/backlog.md), [`../loup-t/negative-results.md`](../loup-t/negative-results.md) |
| [`prompts/loup-t-ideas-prompt.md`](prompts/loup-t-ideas-prompt.md) | 3 Dec 2026 | Implementing-session handoff prompt for executing the ranked queue in `loup-t-ideas-to-try.md`. | [`../loup-t/backlog.md`](../loup-t/backlog.md), [`../loup-t/frontier.md`](../loup-t/frontier.md) |

---

## 4. Historical Pareto Figures & Scratch Scripts (`../figs/archive/`)

| Archived Files | Date / Era | Contents | Superseded By (Live Figure) |
|---|---|---|---|
| [`../figs/archive/pareto_2dec.png`](../figs/archive/pareto_2dec.png), `pareto_2dec.py`, `pareto_2dec_b.*` – `pareto_2dec_e.png` | 2 Dec 2026 | Early Loup-T Pareto snapshots (`a`–`e`) and plotting scripts. | [`../figs/pareto_3dec_p.png`](../figs/pareto_3dec_p.png) |
| [`../figs/archive/pareto_all_2dec.png`](../figs/archive/pareto_all_2dec.png), `pareto_all_2dec.py` | 2 Dec 2026 | Combined multi-system Pareto snapshot from 2 Dec 2026. | [`../figs/pareto_3dec_p.png`](../figs/pareto_3dec_p.png) |
| [`../figs/archive/metal_levers_2dec.png`](../figs/archive/metal_levers_2dec.png), `metal_levers_2dec_b.png` | 2 Dec 2026 | Metal-system architectural lever plots (`a`–`b`). | [`../loup-t/frontier.md`](../loup-t/frontier.md) |
| [`../figs/archive/pareto_3dec.png`](../figs/archive/pareto_3dec.png), `pareto_3dec.py`, `pareto_3dec_b.*` – `pareto_3dec_n.*` | 3 – 7 Dec 2026 | Iterative Wave 1–14 Pareto frontier snapshots (`a` through `n`) and their plotting scripts. | [`../figs/pareto_3dec_p.png`](../figs/pareto_3dec_p.png), [`../figs/pareto_3dec_o.png`](../figs/pareto_3dec_o.png) |
| [`../figs/archive/go_c.sh`](../figs/archive/go_c.sh), [`../figs/archive/go_d.sh`](../figs/archive/go_d.sh) | Dec 2026 | Scratch shell helpers used to regenerate intermediate Pareto plots `c` and `d`. | [`../figs/pareto_3dec_p.py`](../figs/pareto_3dec_p.py) |
