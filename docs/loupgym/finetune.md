# Fine-tuning foundation models

`loupgym finetune` (and `loupgym.finetune(...)`) adapts any LoupMD foundation MACE model to your reference energies, forces and stresses and writes a verified `.loup` bundle.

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
   - `--optimizer adam` and `--optimizer soap` replace AdamW ([Optimizers and SWA](#optimizers-and-swa)).
5. **Active-head E0 alignment & 2-stage schedule:** Fits per-species atomic energy offsets (`E0`) by least squares on the training split before and after training, uses linear warmup + cosine LR decay, and boosts the energy loss weight `20x` in the final 20% of epochs (or, with `--swa-epochs`, in the SWA epochs).
6. **Parity verification:** After saving `finetuned.loup`, evaluates test frames with `libloupmd.so` (`LoupEngine`) and verifies exact energy, force and, on periodic frames, stress agreement (`dF_max < 1e-3 eV/Å`, `dS_max < 1e-5 eV/Å³`).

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
| Stress loss | Supported (not for POLAR-1) | Supported |
| LoRA / `.model` export / CPU | Use `--backend pytorch` | Supported |
| Optimizers / SWA | `--optimizer adamw/adam/soap` (`muon` with `matrix` `soap` only), `--swa-epochs` | `--optimizer adamw/adam/muon/soap`, `--swa-epochs` |

**Stress.** Both backends fit the stress of periodic frames (`REF_stress`, or `--stress-key`; Voigt-6, 3×3 or 9
values) with `--stress-weight`. By default the weight is 10 when every training frame, replay frames included, has a
stress, and 0 otherwise; an explicit weight also applies only then. A batch with a frame without stress gets no stress
term. POLAR-1 models have no stress on the CUDA backend: the weight is 0, and an explicit weight above 0 is refused.
`report.json` gives the weight used (`stress_weight`) and the stress RMSE in GPa (`s_gpa`).

## Optimizers and SWA

Both backends take the optimizers of the distillation recipes. `--optimizer` names the kind, and
`--optimizer-options` (or `optimizer=` / `optimizer_options=` in Python) adds any other key of a recipe's
`optimizer` block:

| `--optimizer` | `--backend pytorch` | `--backend cuda` |
| :--- | :--- | :--- |
| `adamw` *(default)* | `torch.optim.AdamW` (weight decay 1e-6), as before | The trainer's AdamW, as before |
| `adam` | `torch.optim.Adam` | Adam without weight decay (`weight_decay` > 0 is refused: use `adamw`) |
| `muon` | `loupgym.fasttrain.muon.MuonAdam`: the `matrix` rule (`ns`, `rms`, `normuon`, `soap`) on the weight matrices, Adam on the rest | `matrix` `soap` only; `ns`, `rms` and `normuon` need `--backend pytorch` |
| `soap` | `muon` with `matrix` `soap` (Vyas et al. 2024), as in the `soapNN` recipes | SOAP in `libloupmd_ft.so` on the weight matrices, Adam on the rest |

On PyTorch the matrices are the per-path blocks of every e3nn linear and tensor product (`weight_views`), the radial
MLPs' layers (e3nn or `nn.Linear`) and the symmetric contractions' `weights_max`; embeddings, readouts and the small
contraction weights stay with Adam. CuEquivariance is switched off for `muon` / `soap`, since its layouts have no
such views. The head and trunk groups keep their learning rates (one `MuonAdam` per group).

On the CUDA backend `soap` takes `soap_betas` (default `[0.95, 0.95]`), `soap_every` (10), `soap_eps` (1e-8),
`soap_dtype` (`float64`, the default, or `float32`), `soap_eig` (`eigh`, the default, or `jacobi`), `soap_max_dim`
(0, no limit) and `muon_lr_mult`, and `betas`, `eps`, `amsgrad` and `cautious` for its Adam part. As on PyTorch,
`momentum`, `nesterov`, `scale`, `ns_steps`, `ns_polish`, `magma`, `normuon_beta`, `muon_wd` and `weight_decay`
have no effect under `soap`. `amsgrad` with `adam` / `adamw`, and `adam_rms`, need `--backend pytorch`. An option the
CUDA backend cannot run is refused with an `InputError` before training starts, `soap_eig` `jacobi` with a side above
256 that `soap_max_dim` does not cut among them (MACE-MH-1 has 512- and 2048-wide sides). `report.json` gives the
optimizer block as `optimizer` on both backends; the CUDA backend adds the library's settings as `optimizer_cuda`.

`--swa-epochs N` adds a stage after `--epochs`, on both backends: a constant `--swa-lr` (default `--lr / 10`), the
energy weight raised 20× (instead of in the last 20 % of `--epochs`), and the weights averaged at the end of every SWA
epoch. The validation of the SWA epochs scores the average, and the average is the result (`report.json`:
`final_weights` `swa_average`); without SWA it stays the best EMA weights (`best_ema`).

```bash
loupgym finetune --model mh1 --head matpes_r2scan --train train.extxyz --valid valid.extxyz \
    --optimizer soap --lr 1e-4 --epochs 100 --swa-epochs 100 --swa-lr 1e-5 --output ./ft_mh1_soap
```

### SOAP on the CUDA backend

- **Which tensors.** SOAP preconditions the same per-path blocks as PyTorch for the tensors both backends train:
  `W_lin`, `W_up`, `W_res`, `W_2` and `W_p` per path, `W_skip_msg` and `W_sc` per species. Adam takes the embedding,
  layer 0's radial weights `L0.first_C0_*` and the readouts. `report.json`'s `soap_stats` gives the refresh count,
  the last refresh time, the optimizer's device memory, the sides left unpreconditioned and the GPU time of all
  optimizer steps (`opt_ms`, refreshes included).
- **The symmetric contraction (`prod_w`)** is preconditioned as one whole block per species. PyTorch preconditions
  only its highest-correlation part (`weights_max`) and gives the lower orders to Adam; the bundle stores the
  contraction factored, with those rows interleaved, so the CUDA backend does not split them.
- **The first layer's `W_lin_*`, and its `W_up_*` unless the layer is gated (MH-1, OMOL-0, POLAR-1), are Adam
  tensors.** That layer computes its output from `first_C0` and never reads them, so they get no gradient. On
  MACE-MH-1 these are `L0.W_lin_0` to `L0.W_lin_3`; on OMAT-0 medium also `L0.W_up_0`.
- **Anchor and clipping.** Under `soap` the anchor term's gradient is added before the gradient-norm clip, so it
  counts in the clip norm. The `adamw` and `adam` path adds it after clipping.
- **Cost.** The basis refresh, every `soap_every` steps, dominates on large models. On MACE-MH-1 (25 SOAP tensors,
  741 MB of optimizer state) a float64 `eigh` refresh of its 62 matrices takes about 600–700 ms. cuSOLVER takes them
  one after another, so their number counts as much as their width: the 40 matrices 512 wide take about 340 ms, the
  four 2048 wide about 240 ms and the 16 of 128 about 60 ms. A step then averages about 90 ms with SOAP at
  `soap_every` 10, against about 11 ms with AdamW (4 frames of 112 atoms). To bring it down: a larger `soap_every`,
  or `soap_max_dim` 512, which leaves the 2048-wide sides unpreconditioned and on MH-1 brings the refresh to about
  400 ms, the state to 285 MB and the average step to about 70 ms. `soap_dtype` `float32` halves the state but saves
  little time here (a refresh of about 550 ms). These numbers are from an A100; GeForce and RTX cards compute in
  float64 far more slowly (1/64 of their float32 rate on recent ones), so use `soap_dtype` `float32` there.
- **cuSOLVER.** `soap_eig` `eigh` opens cuSOLVER when the optimizer is set up; it is not a dependency of the package.
  Install it with

  ```bash
  pip install 'cuda-toolkit[cusolver]==13.2.2'
  ```

  or name the library file with `LOUP_CUSOLVER_LIB`. Without it, `eigh` is refused at set-up with an `InputError`
  that gives that line. Restart Python after installing it: the library looks for cuSOLVER once per process. `adamw`,
  `adam` and `soap` with `jacobi` run without it.
- **Logging and tolerance.** At set-up the library prints one line: the SOAP and Adam tensors and weights, the
  learning-rate groups, the dtype and eigensolver, the state size and the unpreconditioned sides. It prints the time of
  the first refresh; `LOUP_DEBUG_SOAP=1` prints every refresh's time. After the last epoch the log gives the refresh
  count and the optimizer's share of the training batches' time (`SOAP: 2 basis refreshes (last 215.2 ms), …;
  optimizer steps 0.55 s of 0.67 s in the training batches (82 %)`). `LOUP_SOAP_TOL` sets the Jacobi tolerance
  (default 1e-7; up to 30 sweeps, warm-started from the previous basis).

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
