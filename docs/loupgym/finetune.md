# Fine-tuning foundation models

`loupgym finetune` (or `loupgym.finetune(...)`) adapts a LoupMD foundation MACE model to your reference energies, forces and stresses and writes a `.loup` bundle that `loupmd` loads without PyTorch. The default backend, `--backend cuda`, trains in `libloupmd_ft.so`, a C++/CUDA engine with no PyTorch in the training loop. `--backend pytorch` is the PyTorch path; it is the only one with LoRA, `.model` checkpoints, CPU training, `--dtype float64`, and the `adam` and `muon` optimisers.

```bash
loupgym finetune --model omat0-small --train train.extxyz --output ./ft_out --epochs 30
```

```python
import loupmd as lm
import loupgym as lg

ft = lg.finetune(model="omat0-small", train_data="train.extxyz", output="./ft_out", epochs=30)
ff = lm.load(ft.bundle_path)
```

More examples:

```bash
# Multi-head (MH-1), long-range (POLAR-1) and charged / open-shell (OMOL-0) models
loupgym finetune --model mh1 --head matpes_r2scan --train solid.extxyz --output ./ft_mh1
loupgym finetune --model polar1-s --train water.extxyz --strategy top --output ./ft_polar
loupgym finetune --model omol0-xl --train mol.extxyz --charge 0 --spin-multiplicity 1 --output ./ft_omol

# MH-1 with the tiled SOAP recipe and an SWA stage (CUDA backend)
loupgym finetune --model mh1 --head matpes_r2scan --train train.extxyz --valid valid.extxyz \
    --recipe soap --epochs 40 --swa-epochs 20 --output ./ft_mh1_cuda_soap_swa
```

Every option is listed in the [CLI reference](reference.md#loupgym-finetune).

## Options

### Model and data

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--model MODEL` | required | Foundation label (see the table below), a `.model` path, or a `.loup` bundle (the CUDA backend accepts a bundle). |
| `--head NAME` | none | Head of a multi-head model, for example `matpes_r2scan`. The `mh1-*` labels already select their head. |
| `--checkpoint PATH` | none | File of a label that is not in `$LOUPMD_MODELS` or the cache. |
| `--sha256 HEX` | none | Expected SHA-256 of an external checkpoint. |
| `--trusted` | off | Trust an external checkpoint without a hash. Checkpoints are pickles and run code when exported, so use this only for files you trust. |
| `--download` | off | Fetch a label's checkpoint when it is missing from the cache. |
| `--train FILE` | required | Training frames (`.extxyz`, `.xyz`, `.traj`); repeatable. |
| `--valid FILE` | none | Validation frames; repeatable. |
| `--test FILE` | none | Test frames for the zero-shot and fine-tuned scores in the report; repeatable. |
| `--replay-data FILE` | none | Frames mixed into every training epoch to limit forgetting; repeatable. Weight `--replay-weight`. |
| `-o`, `--output PATH` | `./finetune_out` | Output directory, or a `.loup` or `.model` path. |

Frame split, when the sets are not given:

- Neither `--valid` nor `--test`: 15 % of `--train` is held out for validation and 10 % for testing (seeded by `--seed`).
- `--test` only: 15 % of `--train` is validation.
- `--valid` without `--test`: the validation frames are also the test set.

Foundation labels: `mp0-medium`, `mp0-large`, `mp0b3-medium`, `mpa0-medium`, `omat0-medium`, `omat0-small`, `matpes-pbe`, `matpes-r2scan`, `mh1-omat`, `mh1-mp`, `mh1-r2scan`, `polar1-s`, `polar1-m`, `polar1-l`, `omol0-xl`, `off23-small`, `off23-medium`, `off23-large`, `off23b-medium`, `off24-medium`. The 18 checkpoints of these labels are in the `loupmd models` list.

### Training

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--backend {cuda,pytorch}` | `cuda` | Training engine (see the comparison below). |
| `--strategy {auto,full,top,readout,lora}` | `auto` | Which parameters train. |
| `--epochs N` | `30` | Training epochs. |
| `--lr FLOAT` | `5e-4` | Peak learning rate of the head and adapters. |
| `--trunk-lr-mult FLOAT` | `0.25` | Learning-rate factor of the trunk in the `full` and `top` strategies. |
| `--anchor-weight FLOAT` | `1e-2` | L2 pull towards the pretrained weights. |
| `--replay-weight FLOAT` | `0.25` | Loss weight of `--replay-data` frames. |
| `--batch-size N` | auto | Training batch size. |
| `--grad-accum N` | auto | Gradient accumulation steps. |
| `--dtype {float32,float64}` | `float32` | Training precision. **PyTorch backend only**; ignored by `--backend cuda`. |
| `--no-cueq` | off | Turn off CuEquivariance during training. **PyTorch backend only**; ignored by `--backend cuda`. |
| `--keep-e0` | off | Skip the least-squares per-species energy shift onto the active head. |
| `--lora-rank N`, `--lora-alpha FLOAT` | `8`, `16.0` | LoRA adapter rank and scaling (PyTorch backend). |
| `--seed N` | `42` | Random seed. |
| `--device N` | `0` | CUDA GPU index. `-1` selects the CPU, which the PyTorch backend only accepts. |
| `--quiet` | off | Suppress progress output. |

Strategies:

| Strategy | Trainable parameters | Use |
| :--- | :--- | :--- |
| `auto` (default) | Chosen by the rules below | General use. |
| `full` | All linear, skip, product, gate, embedding and readout tensors | Medium and large sets (about 50 frames or more) on small and medium models. |
| `top` | The last interaction layer and all readouts; the trunk at `--trunk-lr-mult` | Large models (`omol0-xl`, `polar1-*`, `mh1`) or limited data. |
| `readout` | Readout layers only | Very small sets, or a quick energy and force calibration. |
| `lora` | Low-rank adapters (`--lora-rank`, `--lora-alpha`), merged before export | `--backend pytorch` only. On `--backend cuda` the strategy runs as `top`, without an error. |

`auto` resolves to:

- `readout` when fewer than 12 training frames remain after the split (both backends);
- `top` when the model has more than 40 million parameters, or is a POLAR-1 model with three or more layers;
- `full` otherwise.

To prevent forgetting outside your domain, keep `--anchor-weight 1e-2` and, if you have general-domain data, add `--replay-data replay.extxyz --replay-weight 0.25`.

### Loss weights and stress

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--energy-weight FLOAT` | `1.0` | Energy loss weight. It is raised 20 times over the last 20 % of the epochs, or in the SWA epochs when `--swa-epochs` is set. |
| `--force-weight FLOAT` | `100.0` | Force loss weight. |
| `--stress-weight FLOAT` | auto | Stress loss weight (eV/A^3). Auto: 10 when every training frame has a stress label and the model is not a POLAR-1 model; otherwise 0. |

Loss of one batch of `G` frames and `N` atoms, with `w_g` the frame weight and `s_g` = 1 for a frame with a stress label:

```text
L = energy_weight/G sum_g w_g (dE_g/N_g)^2 + force_weight/(3N) sum_i w_g(i) |dF_i|^2
  + stress_weight/G sum_g w_g s_g mean_ab(dS_g,ab^2) + anchor_weight mean((W - W0)^2)
```

E in eV, F in eV/A, S in eV/A^3 (ASE sign, from `REF_stress`, 3x3 or Voigt-6). A stress error of 1 GPa (1/160.2 eV/A^3) costs `ws / 160.2^2` loss units at stress weight `ws`.

### Optimisers and SWA

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--optimizer {adamw,adam,muon,soap}` | `adamw` | Optimiser kind. `adamw` and `soap` on both backends; `adam` and `muon` need `--backend pytorch`. |
| `--optimizer-options JSON` | none | More keys of the optimiser block; see the two tables below. |
| `--recipe {legacy,soap}` | `legacy` | CUDA recipe. `soap` sets tiled SOAP and its betas, with learning rate 5e-4 and warm-up and cosine. |
| `--cuda-option KEY=JSON` | none | Any further CUDA option (table below); repeatable. A key given here and also as an argument is refused. |
| `--swa-epochs N` | `0` | SWA epochs after `--epochs` on both backends: constant learning rate, energy weight raised 20 times, weights averaged per epoch. The average is the result. |
| `--swa-lr FLOAT` | `--lr / 10` | Learning rate of the SWA epochs. |

Optimisers on `--backend pytorch` (`--optimizer` gives the kind, `--optimizer-options` adds keys of the recipe's `optimizer` block):

| `--optimizer` | What it runs |
| :--- | :--- |
| `adamw` (default) | `torch.optim.AdamW`, weight decay 1e-6. |
| `adam` | `torch.optim.Adam`. |
| `muon` | `loupgym.fasttrain.muon.MuonAdam` with the `matrix` rule (`ns`, `rms`, `normuon`, `soap`) on the weight matrices, Adam on the rest. |
| `soap` | `muon` with `matrix` `soap`, as in the `soapNN` recipes. |

The matrices are the per-path blocks of every e3nn linear and tensor product, the radial MLPs (e3nn or `nn.Linear`) and the symmetric contractions' `weights_max`. Embeddings, readouts and small contraction weights stay with Adam. CuEquivariance is switched off for `muon` and `soap`.

Optimisers on `--backend cuda`. `--optimizer-options` takes the CUDA trainer's own keys, and also the PyTorch recipe's names, which are translated: `betas` and `soap_betas` become `adam_b1/2` and `soap_b1/2`; `cautious` `"adam"` and `amsgrad` become flags; `eps`, `weight_decay`, `soap_every` and `soap_max_dim` mean the same on both backends. Keys that PyTorch's `soap` ignores (`momentum`, `ns_steps`, ...) are dropped. The CUDA AdamW has fixed constants (betas 0.9 and 0.999, eps 1e-8, weight decay 1e-6), so other values for it are refused, as are `soap_eig="eigh"` (the CUDA SOAP rotates with float32 Jacobi sweeps), `cautious="all"` and `muon_wd`.

`--optimizer adamw` without options leaves the choice to `--recipe`. The GPU time of each optimiser step, and its share of the training time, is written to the log and to `report.json` (`optimizer_time`).

```bash
loupgym finetune --model mh1 --head matpes_r2scan --backend pytorch --train train.extxyz --valid valid.extxyz \
    --optimizer soap --lr 1e-4 --epochs 100 --swa-epochs 100 --swa-lr 1e-5 --output ./ft_mh1_soap
```

SWA details: `final_weights` in `report.json` is `swa_average` when SWA ran and `best_ema` otherwise. On the CUDA backend the SWA stage uses the tail's loss weights (`energy_tail_boost`, or `tail_weights` when given). The validation scores of the SWA epochs are those of the running average. The best-epoch choice (`best_metric`) looks at the main epochs only.

### CUDA backend options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `recipe` | `legacy` | `legacy` (AdamW, cosine to 0.05 x peak) or `soap` (sets `optimizer`, `optimizer_options`, `schedule` and `lr`; explicit options win). |
| `frame_weight_key` | `frame_weight` | ASE `info` key with a training frame's weight. |
| `train_weights`, `replay_weights` | none | Weight arrays, one per frame (they override the info key). |
| `replay_group_key`, `replay_group_weights` | `replay_group`, none | Replay weight per group, for example `{"hull": 0.1, "other": 0.05}`. Frames of no listed group take `replay_weight`. |
| `e0_fit`, `e0_rel_cut` | `counts`, `1e-6` | E0 fit on species counts (least squares) or on composition fractions (truncated SVD). |
| `replay_e0_shift` | `True` | Shift the replay references by the fitted E0 offsets. |
| `energy_tail_boost`, `tail_start` | `20`, `0.8` | Energy weight factor after `tail_start` times the epochs. |
| `tail_weights` | none | Absolute weights after `tail_start`, for example `{"energy_weight": 4000}`; replaces the boost. |
| `best_metric` | `val_f` | Keep the EMA weights of the best `val_f` or `val_loss` epoch. |
| `eval_every` | `max(1, min(5, epochs // 5))` | Validation interval in epochs. |
| `max_grad_norm`, `ema_decay_cap` | `10`, `0.985` | Global gradient clip; EMA decay `min(cap, (1 + t)/(10 + t))`. |
| `optimizer`, `optimizer_options` | `adamw` | `adamw` or `soap`. SOAP options: `soap_b1`, `soap_b2` (0.995), `adam_b1`, `adam_b2` (0.9, 0.99), `eps`, `weight_decay`, `soap_every` (10), `soap_max_dim` (128), `soap_split` (1: cut sides longer than `soap_max_dim` into near-equal tiles, each rotated; 0: leave them unrotated), `sweeps_warm`, `sweeps_cold`, `soap_lr_mult`, `cautious`, `amsgrad`, `lr_scale_mode`, `min_soap_side` (4), `clip_norm_mode` (0: clip on the gradient norm weighted by each tensor's learning-rate factor; 1: raw norm). |
| `schedule`, `lr_final` | `cosine`, `5e-5` | `cosine` (warm-up, cosine to 0.05 x peak), `cosine_final` (cosine to `lr_final`), `loupt` (the Loup-T piecewise-linear schedule, per step). |
| `frame_sampling` | `False` | `True`, or `{power, uniform, is_beta, smooth, from_epoch}`: loss-proportional frame sampling with importance weights. |

`lr_scale_mode` 0 multiplies each tensor's step by `min(1, rms / 0.1)` (compensating the folded weights), 1 by its `rms`, 2 by 1.

Recipe `soap` (MH-1 with the round-0 loss weights, learning rate 5e-4): SOAP on 128-wide tiles of every weight matrix, refresh every 8 steps, betas 0.98 (bases and SOAP moments) and 0.85 / 0.961 (Adam). Its screen against AdamW is in the [fine-tuning records](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/loupgym-finetune-records.md). The library default stays `legacy` until the recipe has been checked on other models.

Tiled SOAP: a side longer than `soap_max_dim` is cut into near-equal tiles, each with its own eigenbases (`soap_split` 1). Before tiling, most sides of MH-1 were not rotated at all, so the optimiser was mostly Adam.

### Backend comparison

| Feature | `--backend cuda` (default) | `--backend pytorch` |
| :--- | :--- | :--- |
| Training engine | `libloupmd_ft.so` (zero `torch` when given a `.loup`) | PyTorch, with CuEquivariance where it applies |
| Output | `finetuned.loup` and `report.json` (the bundle is written before the gate check) | `finetuned.model`, `finetuned.loup` and the gate |
| Optimisers | `adamw`, `soap` (and `--recipe soap`) | `adamw`, `adam`, `muon`, `soap` |
| Stress loss | Yes, except long-range (`PolarLR`) models, which refuse it | Yes, except POLAR-1 models, which get stress weight 0 |
| Per-frame weights, replay groups | Yes | Replay weight only |
| LoRA, `.model` output, CPU | No (`lora` runs as `top`) | Yes |
| `--dtype`, `--no-cueq` | No effect | Used |

## Verification (gate)

After export, the bundle is checked against `libloupmd.so`. A failed gate makes `loupgym finetune` exit with status 1. On `--backend cuda` the bundle is written before the check, so a failed bundle is still on disk. `--no-verify` skips the check, and `--no-export` skips the bundle.

- **`--backend cuda`:** the first three test frames (the validation frames when no test frames are given) are evaluated by `libloupmd.so`. The gate passes when the largest energy difference is below 0.05 meV/atom, the largest force difference below 1e-3 eV/A, and, for periodic frames when the trainer computes stress, the largest stress difference below 1e-5 eV/A^3.
- **`--backend pytorch`:** the bundle is compared with float64 and float32 MACE references on up to three test frames (one frame for POLAR-1 frames above 200 atoms). The gate passes when the bundle's error against float64 is at most three times the float32 model's own error against float64, with floors of 0.01 meV/atom, 1e-5 eV/A and 1e-7 eV/A^3.

## Restrictions

- `--backend cuda` needs a CUDA GPU (`--device` 0 or more).
- `adam` and `muon` need `--backend pytorch`.
- `--backend cuda` refuses the optimiser options listed above that its trainer does not implement.
- Long-range (`PolarLR`) models refuse a stress loss on the CUDA backend. POLAR-1 models get stress weight 0 on the PyTorch backend.
- `--strategy lora` on `--backend cuda` runs as `top`.
- `--dtype` and `--no-cueq` apply to `--backend pytorch` only.
- `--charge` and `--spin-multiplicity` are used by POLAR-1 and OMOL-0 when the frames do not carry them.

## Using the fine-tuned bundle

The output `finetuned.loup` loads in `loupmd` without PyTorch or re-export:

```python
import loupmd as lm

ff = lm.load("./ft_out/finetuned.loup")
res = lm.md("cell.cif", model=ff, temperature_K=300, steps=50_000, output="md_ft")
```

To score a fine-tuned bundle where a float64 MACE calculator is expected, use the float64 CPU reference executor of the bundle. A fine-tuned bundle has no exact MACE `.model` counterpart (the trainer changes the folded tensors, for example layer 0's per-species `first_C0` blocks):

```python
from loupmd.ase.ref_calculator import LoupRefCalculator

atoms.calc = LoupRefCalculator("ft_out/finetuned.loup", "mace-mh-1.model")
```

The fitted E0 offsets are stored in the bundle, so energies are on the reference of the training labels. Agreement figures are in the [fine-tuning records](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/loupgym-finetune-records.md).

## Bundles trained with 0.0.4 (energy conservation)

Release 0.0.4 also trained layer 0's radial bias column (the rows of `L0.first_C0_*` that multiply the radial chain's constant column). MACE has no such weights, and exports write zeros for them. The column is 1 up to the cutoff, so with nonzero weights the energy jumps whenever a pair crosses `r_max`. Forces cannot see the jump, and NVE runs heat up at a rate that does not depend on the timestep. Since 0.0.5 the trainer keeps those weights at their pretrained values, and `libloupmd.so` warns when it loads a bundle that has them.

Check and repair an older bundle:

```bash
loupgym repair finetuned.loup                       # reports whether the energy steps at the cutoff
loupgym repair finetuned.loup -o finetuned_fixed.loup
```

The repaired copy differs only in those weights.

## Design

The engine's internals (the two-phase double-backprop, the Hessian-vector products of the product kernels, the optimiser kernels and the parity check) are described in the [fine-tuning engine design note](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/design/finetune-engine.md).
