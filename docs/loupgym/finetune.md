# Fine-tuning foundation models

`loupgym finetune` (and `loupgym.finetune(...)`) adapts any LoupMD foundation MACE model to your reference energies and forces and writes a verified `.loup` bundle.

By default (`backend="cuda"`), the entire training and evaluation loop runs in **`libloupmd_ft.so`** — a pure C++/CUDA double-backprop engine with **zero PyTorch** in the training loop.

```bash
# Default pure-CUDA backend (zero PyTorch in training; writes verified finetuned.loup)
loupgym finetune --model omat0-small --train train.extxyz --output ./ft_out --epochs 30

# Multi-head (MH-1), long-range (POLAR-1), and charged/open-shell (OMOL-0) examples
loupgym finetune --model mh1 --head matpes_r2scan --train solid.extxyz --output ./ft_mh1
loupgym finetune --model polar1-s --train water.extxyz --strategy top --output ./ft_polar
loupgym finetune --model omol0-xl --train mol.extxyz --charge 0 --spin-multiplicity 1 --output ./ft_omol
```

## Supported model families

The pure-CUDA trainer supports all 6 foundation model families (all 5 generic layer kinds `0..4`, all readout types `0/1/2`, ZBL pair repulsion, and `PolarLR` k-space electrostatics):

| Family | Layer kind | Foundation labels | Notes |
| :--- | :--- | :--- | :--- |
| **Density** | `kind 2 / 3` | `omat0-small`, `omat0-medium`, `mp0b3-medium`, `mpa0-medium`, `matpes-pbe`, `matpes-r2scan` | Full or top-layer fine-tuning |
| **Residual** | `kind 0 / 1` | `mp0-medium`, `mp0-large` | Scale-invariant AdamW handles `.loup` folded `1/(avg_num_neighbors * sqrt(C))` weights automatically |
| **Multi-head** | `kind 4` (SiLU+sigmoid gate) | `mh1-omat`, `mh1-mp`, `mh1-r2scan` (or `--model mh1 --head <name>`) | Active head exported into `.loup` and fine-tuned directly |
| **OFF** | `kind 0 / 1` | `off23-small`, `off23-medium`, `off23-large`, `off23b-medium`, `off24-medium` | Organic / molecular force fields |
| **OMOL-0** | `kind 4`, 3 layers (50.7M params) | `omol0-xl` | Pass `--charge` and `--spin-multiplicity`; `--strategy top` recommended |
| **POLAR-1** | `kind 4` + `PolarLR` (`has_lr=1`) | `polar1-s`, `polar1-m`, `polar1-l` | Exact `PolarLR` k-space electrostatics + local trunk double-backprop; `--strategy top` recommended |

## How the pure-CUDA engine works

`libloupmd_ft.so` (`src/train/mace_ft/`) operates directly on `LOUPC001` `.loup` bundles:

1. **Unfolded `.loup` loader & writer (`mace_ft_bundle.cuh`):** Reads all weights, spline radial tables, ZBL parameters, `PolarLR` parameters, and product kernel sources straight into GPU memory without PyTorch, and writes the best EMA weights back to `finetuned.loup`.
2. **Exact two-phase force double-backprop (`mace_ft_train.cu`, `mace_ft_gconv.cuh`, `mace_ft_kernels.cuh`):**
   - **Pass 1 (Forward `t = 0..L-1`):** Evaluates node embeddings, spherical harmonics (`sh16`), radial splines, Clebsch–Gordan convolutions, symmetric products, readouts, ZBL, and optional `PolarLR`.
   - **Pass 2 (First backward `t = L-1..0`):** Computes exact atomic forces `F = -dE/dR` (including `PolarLR` forces `F_lr` and `dh_lr`).
   - **Phase 3a (Reverse of Pass 2, `t = 0..L-1`):** Propagates force-loss tangents (`bar_F -> bar_edge_dvec -> tan_*`) using exact `sh16_jvp` and second-order layer/gate/readout kernels, accumulating force-loss weight gradients.
   - **Phase 3b (Reverse of Pass 1, `t = L-1..0`):** Propagates energy-loss adjoints (`bar_E`) and `bar_E * dh_lr` back through the trunk, accumulating total `d(L_E + L_F)/dW`.
3. **NVRTC Dual-number product HVP (`mace_ft_prod_jit.cuh`):** Mechanically lifts each layer's stored `L<t>.prod_src` kernel to `Dual{val, dot}` arithmetic via NVRTC (`loup::jit::build`, cached on disk), providing exact forward-over-reverse Hessian–vector products for every product signature across all 18 foundation models.
4. **Scale-invariant GPU AdamW + Anchor + EMA (`mace_ft_kernels.cuh`):**
   - Automatically rescales each parameter tensor's learning rate and gradient norm contribution by its initial RMS weight scale (`rms / 0.1` when `rms < 0.1`), compensating for `.loup` constant folding of `1 / (avg_num_neighbors * sqrt(C))`.
   - Applies L2 anchor regularization (`--anchor-weight`) toward the pretrained weights to prevent catastrophic forgetting, clips global gradient norm (`10.0`), and tracks an Exponential Moving Average (`decay_cap = 0.985`).
5. **Active-head E0 alignment & 2-stage schedule:** Fits per-species atomic energy offsets (`E0`) by least squares on the training split before and after training (`e0_fit`: `counts`, or `fractions` with a truncated SVD), shifts the replay references by the same offsets, uses linear warmup + cosine LR decay, and boosts the energy loss weight `20x` in the final 20% of epochs (`energy_tail_boost`).
6. **Stress loss:** the virial `sigma = (1/V) sum_e sym(dE/dv_e ⊗ v_e)` (ASE sign, eV/Å³, ZBL included) from the force pass's edge derivatives; its adjoint enters Phase 3a as `bar_edge_dvec += bar_W v_e`. Frames without a stress label (or without a cell) add nothing. Long-range (`PolarLR`) models refuse a stress loss.
7. **Optimizers:** the scale-invariant AdamW above (`optimizer="adamw"`, default) or blocked SOAP (`optimizer="soap"`): one Kronecker eigenbasis pair per weight block (each e3nn degree is its own `.loup` tensor; species-stacked tensors and the per-path rows of the linear layers get a block each), sides above `soap_max_dim` (128) unrotated, refreshed every `soap_every` (10) steps, cautious AMSGrad-Adam on embeddings, readouts and blocks with a side below 4. The kernels are the Loup-T student trainer's (`src/train/lrsk/lrsk_full_soap.cuh`).
8. **Parity verification:** After saving `finetuned.loup`, evaluates test frames with `libloupmd.so` (`LoupEngine`) and verifies energy, force and (periodic frames, short-range models) stress agreement (`dE < 0.05 meV/atom`, `dF_max < 1e-3 eV/Å`, `dS_max < 1e-5 eV/Å³`).

## Verified GPU benchmarks (RTX 5060 Ti, `sm_120`)

Every family was verified end-to-end with `loupgym.finetune(..., backend="cuda")` and checked for `libloupmd.so` parity:

| Family | Model | Strategy (Trainable Params) | Zero-shot F (meV/Å) | Fine-tuned F (meV/Å) | Fine-tuned E (meV/at) | `libloupmd.so` Parity (`max\|dF\|`) | Pure-CUDA Train Time |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Density** | `omat0-small` *(zero `torch`)* | `full` (554,784) | 52.04 | **8.82** | 0.467 | `2.41e-5 eV/Å` (PASS) | **0.62 s** (10 ep) |
| **Residual** | `mp0-medium` | `full` (544,544) | 138.35 | **37.19** | 0.410 | `5.70e-6 eV/Å` (PASS) | **2.21 s** (10 ep) |
| **Multi-head** | `mh1` (`matpes_r2scan`) | `full` (6,432,288) | 48.15 | **17.91** | 0.474 | `1.28e-5 eV/Å` (PASS) | **2.32 s** (10 ep) |
| **OFF** | `off24-medium` | `full` (812,704) | 21.67 | **19.82** | 0.296 | PASS | ~1 s (8 ep) |
| **OMOL-0** | `omol0-xl` (`q=0, s=1`) | `top` (17.19M / 50.68M) | 43.38 | **23.58** | 0.232 | `2.31e-5 eV/Å` (PASS) | **10.09 s** (6 ep) |
| **POLAR-1** | `polar1-s` (81-at H2O) | `top` (5.19M) | 122.57 | **44.53** | 0.873 | `9.80e-6 eV/Å` (PASS) | ~3 s (8 ep) |

On `omat0-small` (40-atom SrTiO3, 10 epochs), pure-CUDA wall time is **2.08 s** (`0.62 s` training loop, zero `torch` imported) vs **44.21 s** with PyTorch + CuEquivariance (**21.2× faster** wall-clock).

## Strategies & anti-forgetting

Choose `--strategy` based on dataset size and model size (or leave `--strategy auto`):

| Strategy | Trainable parameters | Recommended for |
| :--- | :--- | :--- |
| `auto` *(default)* | Selects `readout` (< 20 frames), `top` (large models / `PolarMACE` / `omol0-xl`), or `full` | General use |
| `full` | All linear, skip, product, gate, embedding, and readout tensors | Medium/large datasets (≥ 50 frames) on small/medium models |
| `top` | Final interaction layer + all readouts (`trunk_lr_mult = 0.25`) | Large models (`omol0-xl`, `polar1-*`, `mh1`) or limited data |
| `readout` | Readout layers only | Very small datasets (< 20 frames) or quick energy/force calibration |
| `lora` | Equivariant low-rank adapters (`--lora-rank`, `--lora-alpha`), merged back before export | Available with `--backend pytorch` when exporting a `.model` checkpoint |

To prevent forgetting outside your fine-tuning domain:
- Keep `--anchor-weight 1e-2` (default) to pull weights gently toward the pretrained checkpoint.
- Optionally pass `--replay-data replay.extxyz --replay-weight 0.25` to mix general-domain frames into every epoch.

## Pure-CUDA vs PyTorch backend

| Feature | `--backend cuda` *(default)* | `--backend pytorch` |
| :--- | :--- | :--- |
| Training engine | `libloupmd_ft.so` (pure C++/CUDA, zero `torch` when given a `.loup` bundle) | PyTorch (+ optional CuEquivariance) |
| Speed | **~20× faster** wall-clock on RTX 5060 Ti | Standard PyTorch speed |
| Output | Verified `finetuned.loup` + `report.json` | `finetuned.model` + exported `finetuned.loup` + 3× float64 gate |
| Stress loss | Yes (short-range models; refused for `PolarLR`) | Yes |
| Per-frame weights, replay groups | Yes (`frame_weight` info key, `train_weights`, `replay_group_weights`) | Replay weight only |
| Optimizers | Scale-invariant AdamW, blocked SOAP (`--optimizer adamw/soap`, `--recipe soap`) | AdamW, Adam, Muon, SOAP (`--optimizer adamw/adam/muon/soap`) |
| SWA stage | `--swa-epochs`, `--swa-lr` | `--swa-epochs`, `--swa-lr` |
| LoRA / `.model` export / CPU | No (use `--backend pytorch`) | Supported |

## Optimizers and SWA

With `--backend cuda` (the default), `--optimizer` is `adamw` (the scale-invariant AdamW) or `soap` (tiled SOAP, see
"SOAP tiles" below), and `--optimizer-options` takes the CUDA trainer's options (the `optimizer_options` row of the
table below). `--optimizer adamw` without options, the default, leaves the choice to `--recipe`: `--recipe soap` is
the screened SOAP setting. `muon` and `adam` exist on the PyTorch backend only.

The PyTorch recipe's option names work here too. `betas` and `soap_betas` become the CUDA SOAP's `adam_b1/2` (its
Adam part) and `soap_b1/2`; `cautious` `"adam"` and `amsgrad` become its flags; `eps`, `weight_decay`,
`soap_every` and `soap_max_dim` mean the same on both backends. The keys PyTorch's `soap` ignores (`momentum`,
`ns_steps`, ...) are dropped. The CUDA AdamW has fixed constants, those of the PyTorch default (betas (0.9, 0.999),
eps 1e-8, weight decay 1e-6), so other values for it are refused, as are `soap_eig="eigh"` (the CUDA SOAP rotates
with float32 Jacobi sweeps), `cautious="all"` and `muon_wd`. The log and `report.json` (`optimizer_time`) give the
GPU time per optimizer step and its share of the training batches.

`--backend pytorch` takes the optimizers of the distillation recipes. `--optimizer` names the kind, and
`--optimizer-options` (or `optimizer=` / `optimizer_options=` in Python) adds any other key of a recipe's
`optimizer` block:

| `--optimizer` | What it runs |
| :--- | :--- |
| `adamw` *(default)* | `torch.optim.AdamW` (weight decay 1e-6), as before |
| `adam` | `torch.optim.Adam` |
| `muon` | `loupgym.fasttrain.muon.MuonAdam`: the `matrix` rule (`ns`, `rms`, `normuon`, `soap`) on the weight matrices, Adam on the rest |
| `soap` | `muon` with `matrix` `soap` (Vyas et al. 2024), as in the `soapNN` recipes |

The matrices are the per-path blocks of every e3nn linear and tensor product (`weight_views`), the radial MLPs'
layers (e3nn or `nn.Linear`) and the symmetric contractions' `weights_max`; embeddings, readouts and the small
contraction weights stay with Adam. CuEquivariance is switched off for `muon` / `soap`, since its layouts have no
such views. The head and trunk groups keep their learning rates (one `MuonAdam` per group).

`--swa-epochs N` adds a stage after `--epochs`: a constant `--swa-lr` (default `--lr / 10`), the energy weight raised
20× (instead of in the last 20 % of `--epochs`), and the weights averaged at the end of every SWA epoch. The average
is the result (`report.json`: `final_weights` `swa_average`); without SWA it stays the best EMA weights. Both
backends run the same stage; on the CUDA backend the stage takes the tail's loss weights (`energy_tail_boost`, or
`tail_weights` when given), and the validation scores of SWA epochs (`history`, `"stage": "swa"`) are those of the
running average. The best-epoch choice (`best_metric`) looks at the main epochs only.

```bash
loupgym finetune --model mh1 --head matpes_r2scan --backend pytorch --train train.extxyz --valid valid.extxyz \
    --optimizer soap --lr 1e-4 --epochs 100 --swa-epochs 100 --swa-lr 1e-5 --output ./ft_mh1_soap
loupgym finetune --model mh1 --head matpes_r2scan --train train.extxyz --valid valid.extxyz \
    --recipe soap --epochs 40 --swa-epochs 20 --output ./ft_mh1_cuda_soap_swa
```

## Stress, frame weights and training options (`--backend cuda`)

Loss of one batch of `G` frames and `N` atoms (`w_g` the frame weight, `s_g` = 1 when frame `g` has a stress label):

```text
L = energy_weight/G sum_g w_g (dE_g/N_g)^2 + force_weight/(3N) sum_i w_g(i) |dF_i|^2
  + stress_weight/G sum_g w_g s_g mean_ab(dS_g,ab^2) + anchor_weight mean((W - W0)^2)
```

E in eV, F in eV/Å, S in eV/Å³ (ASE sign, from `REF_stress`, 3x3 or Voigt-6). `stress_weight=None` (default) means 10
when every training frame has a stress label and the model is short-range, else 0. Unit mapping: a stress weight `ws`
here equals `ws` in NaMOCl4's `ft_mh1.py` and in the Loup-T student trainer (which divides by 9 per frame with a
stress label: the same when every frame has one). An RMS stress error of 1 GPa (1/160.2 eV/Å³) costs
`ws / 160.2^2` loss units: 3.9 at `ws = 1e5`, 0.0012 at `ws = 30`; a force error of 0.1 eV/Å costs 1 at
`force_weight = 100`.

Options of `finetune_cuda` (Python: `loupgym.finetune(..., cuda_options={...})`; CLI: `--recipe NAME`,
`--cuda-option KEY=JSON`):

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `recipe` | `legacy` | `legacy` (AdamW, cosine to 0.05 x peak) or `soap` (tiled SOAP, see "Recipe screen" below; sets `optimizer`, `optimizer_options`, `schedule`, `lr`; explicit options win) |
| `frame_weight_key` | `frame_weight` | ASE `info` key with a training frame's weight (default 1) |
| `train_weights`, `replay_weights` | none | weight arrays, one per frame (override the info key) |
| `replay_group_key`, `replay_group_weights` | `replay_group`, none | replay weight per group, e.g. `{"hull": 0.1, "hull_MO": 0.03, "other": 0.05}`; frames of no listed group take `replay_weight` |
| `e0_fit`, `e0_rel_cut` | `counts`, `1e-6` | E0 fit on species counts (lstsq) or on composition fractions (truncated SVD) |
| `replay_e0_shift` | `True` | shift the replay references by the fitted E0 offsets |
| `energy_tail_boost`, `tail_start` | `20`, `0.8` | energy weight factor after `tail_start` x epochs |
| `tail_weights` | none | absolute weights after `tail_start`, e.g. `{"energy_weight": 4000}` (replaces the boost) |
| `best_metric` | `val_f` | keep the EMA weights of the best `val_f` or `val_loss` epoch |
| `eval_every` | `max(1, min(5, epochs // 5))` | validation interval (epochs) |
| `max_grad_norm`, `ema_decay_cap` | `10`, `0.985` | global clip; EMA decay `min(cap, (1+t)/(10+t))` |
| `optimizer`, `optimizer_options` | `adamw` | `adamw` or `soap`; options `soap_b1`, `soap_b2`, `adam_b1`, `adam_b2`, `eps`, `weight_decay`, `soap_every`, `soap_max_dim`, `sweeps_warm`, `sweeps_cold`, `soap_lr_mult`, `cautious`, `amsgrad`, `lr_scale_mode`, `min_soap_side`, `soap_split` (1: cut every side longer than `soap_max_dim` into near-equal tiles, each rotated; 0: leave such sides unrotated), `clip_norm_mode` (0: clip on the gradient norm weighted by each tensor's lr factor, as AdamW; 1: raw norm) |
| `schedule`, `lr_final` | `cosine`, `5e-5` | `cosine` (warm-up, cosine to 0.05 x peak), `cosine_final` (cosine to `lr_final`), `loupt` (Loup-T piecewise linear per step) |
| `frame_sampling` | `False` | `True` or `{power, uniform, is_beta, smooth, from_epoch}`: loss-proportional frame sampling with importance weights |

`lr_scale_mode` 0 multiplies each tensor's step by `min(1, rms/0.1)` (the folded-weight compensation above), 1 by its
`rms` (close to PyTorch's step on e3nn-normalised weights), 2 by 1.

### SOAP tiles

SOAP preconditions a weight matrix `G` (m x n) as `Q_L [(Q_L^T M Q_R) / sqrt(V)] Q_R^T` with the eigenbases of
EMAs of `G G^T` and `G^T G`. A side longer than `soap_max_dim` used to stay unrotated. In MH-1 most sides are longer
than 128 (`W_up` 128 x 512, `W_lin` 128 x 2048, `W_2`/`W_sc`/`W_p` 512 x 512, ...): 13 of the 33 trained tensors had
no rotation at all and the others one side only, so "SOAP" was mostly Adam. With `soap_split` 1 (default) every
long side is cut into near-equal tiles of at most `soap_max_dim` and each tile gets its own bases (a block-diagonal
Kronecker preconditioner): 636 tiles and 1272 rotated sides for MH-1 at 128. On 150 steps of round-0 data the
training loss fell to 0.63 with 128-tiles, 0.94 with 64-tiles, 0.98 with the old blocks and 1.47 with AdamW (trillian,
RTX A4000). The port matches a float64 numpy SOAP that takes the trainer's bases (open loop per step ~1e-5
relative; `tests/gpu/test_finetune_cuda.py::test_soap_tiles_match_numpy_reference`).

### Recipe screen (MH-1 `matpes_r2scan`, NaMOCl4 round 0, 6 December 2026)

64 training frames, 12 validation frames, replay `replay_noaudit_nomo` (group weights hull 0.1, hull_MO 0.03, other
0.05), `energy_weight` 1e3, `force_weight` 100, `stress_weight` 1e5, `anchor_weight` 1e-2, batch 4, 40 epochs,
`e0_fit="fractions"`, `best_metric="val_loss"`, warm-up + cosine. "student" = the Loup-T student's batch-4 betas
(bases and SOAP moments 0.98, Adam 0.85 / 0.961), refresh every 8 steps, `soap_lr_mult` 1, cautious and AMSGrad on
(the option defaults). Validation metrics of the
kept (best) EMA weights; F in meV/Å, E in meV/atom, S and mean pressure error dP in GPa.

| Run | Optimizer | lr | F | E | S | dP | GPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| PyTorch `ft_mh1.py` (reference) | AdamW | 5e-4 | 41.06 | 2.40 | 0.064 | -0.019 | RTX 5060 Ti |
| AdamW | AdamW | 2.5e-4 | 40.78 | 2.96 | 0.067 | -0.007 | RTX A4000 |
| AdamW (seeds 42 / 7) | AdamW | 5e-4 | 44.01 / 42.59 | 3.31 / 3.27 | 0.070 / 0.069 | +0.015 / +0.003 | RTX 5060 Ti |
| AdamW | AdamW | 1e-3 | 53.67 | 4.36 | 0.095 | +0.030 | RTX 5060 Ti |
| AdamW | AdamW | 2e-3 | 60.31 | 5.70 | 0.154 | +0.078 | RTX 5060 Ti |
| SOAP, old blocks (one side or none rotated) | SOAP | 1e-3 | 45.50 | 3.08 | 0.064 | +0.013 | RTX 5060 Ti |
| SOAP, old blocks | SOAP | 2e-3 | 56.57 | 4.37 | 0.090 | +0.056 | RTX 5060 Ti |
| SOAP, old blocks | SOAP | 4e-3 | 70.09 | 6.02 | 0.106 | +0.072 | RTX 5060 Ti |
| SOAP 128-tiles, student | SOAP | 2.5e-4 | 40.84 | 2.06 | 0.062 | -0.016 | RTX A4000 |
| **SOAP 128-tiles, student (`recipe="soap"`; seeds 42 / 7)** | SOAP | 5e-4 | **37.26 / 37.59** | 2.25 / 2.07 | 0.055 / 0.061 | -0.008 / -0.010 | RTX A4000 / RTX 5060 Ti |
| SOAP 128-tiles, student | SOAP | 1e-3 | 39.45 | 2.51 | 0.061 | +0.009 | RTX A4000 |
| SOAP 128-tiles, student | SOAP | 2e-3 | 44.15 | 2.88 | 0.062 | | RTX A4000 |
| SOAP 64-tiles, student | SOAP | 1e-3 | 41.36 | 2.74 | 0.062 | +0.008 | RTX 5060 Ti |
| SOAP 128-tiles, betas 0.95 | SOAP | 1e-3 | 40.19 | 2.78 | 0.064 | +0.006 | RTX 5060 Ti |
| SOAP 128-tiles, student, no AMSGrad | SOAP | 1e-3 | 39.84 | 2.47 | 0.060 | +0.009 | RTX 5060 Ti |
| 128-tiles, `cosine_final` to 5e-5 | SOAP | 5e-4 | 37.81 | 2.09 | 0.058 | -0.012 | RTX A4000 |
| 128-tiles, `stress_weight` 30 | SOAP | 5e-4 | 37.04 | 3.79 | 0.089 | +0.117 | RTX A4000 |
| 128-tiles, loss-proportional sampling | SOAP | 5e-4 | 38.20 | 2.05 | 0.061 | -0.012 | RTX A4000 |
| 128-tiles, `anchor_weight` 1e-3 | SOAP | 5e-4 | 37.43 | 2.05 | 0.056 | -0.014 | RTX A4000 |
| 128-tiles, student, batch 1 | SOAP | 5e-4 | 39.51 | 2.39 | 0.057 | +0.003 | RTX 5060 Ti |

Recommended for MH-1: `recipe="soap"` (tiled SOAP, lr 5e-4, warm-up + cosine) with the round-0 loss weights; it beats
AdamW at every lr tried (best 40.78 at 2.5e-4) and the PyTorch reference on forces at the same epochs. A weaker
anchor (1e-3) and loss-proportional sampling tie. A stress weight of 30 (the student's)
loses stress and pressure accuracy for no force gain. The library default stays `legacy` until the recipe has been
checked on other models. NaMOCl4 round 1 (128 training, 24 validation frames, same settings) confirms it: valid F
33.12 / 33.06 (seeds 42 / 7, RTX A4000) against AdamW 36.23 (RTX 5060 Ti).

Cost: a training step (batch 4, stress on, backward + optimizer step, refresh every 8 steps amortised; interleaved
blocks in one process) takes, AdamW / SOAP 128-tiles / 64-tiles / old blocks: 15.0 / 31.8 / 19.3 / 20.2 ms on the RTX
A4000 and 11.1 / 25.2 / 15.2 / 15.8 ms on the RTX 5060 Ti. The gap between 128- and 64-tiles points at the 128-wide eigenbasis work (not
profiled); 64-tiles are cheaper but less accurate (41.36 against 39.45 at lr 1e-3).

## Scoring a fine-tuned bundle in float64

A fine-tuned `.loup` has no exact MACE `.model` counterpart: the trainer changes the folded tensors (for example
layer 0's per-species `first_C0` blocks, which fold the embedding, `linear_up`, the radial output layer and
`linear_1`), and these need not factor back into MACE's parameters. To score it where a float64 MACE calculator is
expected, use the float64 CPU reference executor of the bundle (the GPU engine's algorithm in torch, autograd forces
and stress); the base checkpoint is read only for its symmetric-contraction programs:

```python
from loupmd.ase.ref_calculator import LoupRefCalculator

atoms.calc = LoupRefCalculator("ft_out/finetuned.loup", "mace-mh-1.model")
```

The fitted E0 of the fine-tune are stored in the bundle, so energies are on the reference of the training labels.

Checks (6 December 2026, CPU, MH-1 `matpes_r2scan`): the untrained bundle against `MACECalculator` float64 on 10
NaMOCl4 audit-type frames (8-56 atoms) agrees to 1.2e-5 meV/atom, 3.4e-6 eV/Å and 2.2e-6 GPa (the float32 spline
coefficients); five fine-tuned bundles against the GPU engine (float32) on 24 validation frames agree to 1.1e-3
meV/atom, 1.8e-5 eV/Å (9e-6 relative) and 3.9e-5 GPa; their energy RMSE against the DFT labels equals the
trainer's validation E (1.576 / 1.567 / 2.144 meV/atom).

## Using the fine-tuned bundle in LoupMD

The output `finetuned.loup` loads directly in `loupmd` without PyTorch or re-export:

```python
import loupmd as lm

ff = lm.load("./ft_out/finetuned.loup")
res = lm.md("cell.cif", model=ff, temperature_K=300, steps=50_000, output="md_ft")
```

## Bundles from 0.0.4: energy conservation

`loupgym finetune` in 0.0.4 also trained the weights of layer 0's radial bias column (the rows of `L0.first_C0_*`
that multiply the radial chain's constant column). MACE has no such weights and every export writes zeros for them.
The column is 1 up to the cutoff, so with nonzero weights the energy jumps whenever a pair of atoms crosses `r_max`.
Forces cannot see the jump: NVE runs heat up at a rate that does not depend on the timestep, while thermostatted
runs hide it. The trainer now keeps those weights at their pretrained values, and `libloupmd.so` prints a warning when
it loads a bundle that has them.

Check and repair a bundle trained with 0.0.4:

```bash
loupgym repair finetuned.loup                       # reports whether the energy steps at the cutoff
loupgym repair finetuned.loup -o finetuned_fixed.loup
```

The repaired bundle differs only in those weights. On an OFF24-medium fine-tune the repair brought the NVE drift on
6,480 atoms from +123 to +1.6 meV/ps (0.5 fs), and its force error on 100 periodic frames of its own system went
from 26.98 to 26.52 meV/Å.
