# LoupGYM

LoupGYM (`loupgym`) is LoupMD's training package. It fine-tunes the foundation MACE models on your reference data, and it distils fast `FastLR-SK` students for one system. Its outputs are `.loup` bundles that `loupmd` runs without PyTorch.

```bash
loupgym finetune --model omat0-small --train dft.extxyz --output ./ft_out --epochs 30
loupgym distill --teacher omat0-medium --structure cell.cif --output ./student_out
```

```python
import loupmd as lm
import loupgym as lg

ft = lg.finetune(model="omat0-small", train_data="dft.extxyz", output="./ft_out", epochs=30)
run = lm.md("cell.cif", model=ft.bundle_path, temperature_K=300, steps=10_000, output="md_run")
```

## Workflows

| Workflow | Command or function | Use it to | Output |
| :--- | :--- | :--- | :--- |
| Foundation fine-tuning | `loupgym finetune`, `lg.finetune(...)` | Adapt one of the foundation models (`omat0`, `mp0`, `mp0b3`, `mpa0`, `matpes`, `mh1`, `off23` / `off24`, `omol0-xl`, `polar1-s/m/l`) to your labelled frames. | `finetuned.loup`, the same architecture and speed as the base model, with a report. |
| Auto-distillation | `loupgym distill`, `lg.auto_distill(...)` | Build a compact, system-specific `FastLR-SK` student (under 0.05 us per atom-step at the default speed) from a foundation teacher, your MD data or your DFT data. | `student.loup` (`arch=ilmlip`), a PyTorch checkpoint and `report.json`. |
| Active learning (experimental) | `loupgym loop` | Choose the DFT labels for a student: benchmark, label and inspect. | See [Active learning](active.md). |

The pages are:

- [Fine-tuning foundation models](finetune.md): options, strategies, optimisers, the gate and the bundle repair.
- [Auto-distillation](distill.md): inputs, speed and budget presets, short-range options and dispersion.
- [Active learning (experimental)](active.md): the loop's tools and how a round works.
- [CLI and Python API](reference.md): every flag of every command, the exit codes and the Python functions.

## Installing

`loupgym` ships in the `loupmd` wheel. `pip install "loupmd[export]"` installs `loupmd` with its `export` extra; the `loupgym` command comes with it. The trainers drive mace-torch models, so they need the `export` extra's torch and mace-torch; `loupmd` itself does not.

The wheel carries LoupGYM's three pure-CUDA training libraries in `loupgym/_lib`. They are built for the GPU generations of `libloupmd.so` (compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0). They are separate shared libraries, never linked into `libloupmd.so`.

`loupgym --version` prints the version of the wheel.

## Building the training libraries in a checkout

From a source checkout, build the libraries for your GPU:

```bash
# Pure-CUDA foundation MACE fine-tuning library (libloupmd_ft.so, copied to the repository root)
make -j4 mace-ft-lib CUDA_ARCH=sm_120

# Pure-CUDA FastLR-SK student distillation library (build/libloup_lrsk_full_train_v3.so)
make -j4 lrsk-train-lib CUDA_ARCH=sm_120

# Loup-S training library of loupgym.fasttrain (build/sm_120/libloupstrain.so)
make -j4 train-lib CUDA_ARCH=sm_120

# All three, for the wheel's GPU generations, into build/wheel (WHEEL_ARCHS narrows the list)
make wheel-train-libs
```

Replace `sm_120` with your GPU's architecture: `sm_80` for A100, `sm_86` for RTX A4000 and 30-series, `sm_89` for RTX 4000 Ada, L4 and 40-series, `sm_120` for RTX 50-series.

When `loupgym` runs, [`loupgym/_lib.py`](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/loupgym/_lib.py) finds the libraries in this order: the path in `LOUP_FT_LIB`, `LOUP_LRSK_FT_LIB` or `LOUP_STRAIN_LIB` ([environment variables](../reference/environment.md)); the wheel's copies; then the checkout's builds.
