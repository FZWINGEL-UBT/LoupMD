# LoupGYM

**LoupGYM** (`loupgym`) is LoupMD's companion training package for **pure-CUDA foundation MACE fine-tuning** and **automatic student distillation**.

It is intentionally kept separate from `loupmd`: `loupmd` stays a pure MD and inference runtime with zero training entry points, while `loupgym` handles adapting foundation potentials or distilling ultra-fast student models and outputs verified `.loup` bundles that load directly into `loupmd`.

```python
import loupmd as lm
import loupgym as lg

# 1. Pure-CUDA foundation fine-tuning (zero PyTorch in training or inference)
ft = lg.finetune(model="omat0-small", train_data="dft.extxyz", output="./ft_out", epochs=30)

# 2. Or auto-distill a fast student from any foundation teacher
dist = lg.auto_distill(teacher="omat0-medium", structure="cell.cif", speed="fast50", output="./student_out")

# 3. Run MD directly on the resulting .loup bundle (no PyTorch needed)
run = lm.md("cell.cif", model=ft.bundle_path, temperature_K=300, steps=10_000, output="md_run")
```

## Two workflows

| Workflow | Command / Function | When to use it | Output |
| :--- | :--- | :--- | :--- |
| **Foundation fine-tuning** | `loupgym finetune` / `lg.finetune(...)` | Adapt any of the 18 LoupMD foundation models (`omat0`, `mp0`, `mp0b3`, `mpa0`, `matpes`, `mh1`, `off23`/`off24`, `omol0-xl`, `polar1-s/m/l`) to your DFT data with minimal frames | Verified `.loup` bundle (`arch=generic`, same architecture & speed as base model) |
| **Auto-distillation** | `loupgym distill` / `lg.auto_distill(...)` | Distill a compact, system-specific `FastLR-SK` student (`< 0.05 µs/atom` MD) from a foundation teacher and/or your own MD/DFT data | Verified `.loup` bundle (`arch=ilmlip`) + PyTorch student checkpoint |

## Installing

Starting with **0.0.9**, `loupgym` is distributed as its own package and repository
([FZWINGEL-UBT/LoupGYM](https://github.com/FZWINGEL-UBT/LoupGYM)) so both `loupmd` and `loupgym` can ship dual
NVIDIA CUDA and AMD ROCm/HIP binaries inside PyPI's 100 MB wheel limit:

```bash
pip install loupgym                # installs loupgym and pulls in loupmd>=0.0.9
# or install alongside loupmd:
pip install "loupmd[gym]"
# include PyTorch and mace-torch for bundle export / PyTorch fallback:
pip install "loupmd[export,gym]"
```

The `loupgym` `manylinux_2_28` wheel carries LoupGYM's three native training libraries (`libloupmd_ft.so`,
`libloup_lrsk_full_train_v3.so`, `libloupstrain.so`) for both NVIDIA CUDA (`loupgym/_lib/`, compute capability
8.0, 8.6, 8.9, 9.0, 10.0 and 12.0) and AMD ROCm/HIP (`loupgym/_lib/hip/`, `gfx90a`, `gfx942` and `gfx1100`;
compiled and linked with ROCm 7.2.4 with zero undefined symbols, AMD GPU hardware validation pending). They are
separate shared libraries, never linked into `libloupmd.so`.

## Building the native training libraries in a checkout

From a [LoupGYM](https://github.com/FZWINGEL-UBT/LoupGYM) source checkout, build the libraries for your own GPU:

```bash
git clone https://github.com/FZWINGEL-UBT/LoupGYM.git
cd LoupGYM

# NVIDIA CUDA (replace sm_120 with sm_80, sm_86, sm_89, sm_90, sm_100, or sm_120)
make -j4 mace-ft-lib CUDA_ARCH=sm_120
make -j4 lrsk-train-lib CUDA_ARCH=sm_120
make -j4 train-lib CUDA_ARCH=sm_120

# AMD ROCm / HIP (gfx90a, gfx942, gfx1100; ROCm 7.2+)
tools/build_hip.sh --all
```

`make wheel-train-libs` builds all three CUDA libraries in `build/wheel` (`WHEEL_ARCHS` narrows the list), and
`make GPU=hip wheel-hip-train-libs` builds all three ROCm/HIP libraries in `build/wheel-hip`.

When `loupgym` runs, [loupgym/_lib.py](https://github.com/FZWINGEL-UBT/LoupGYM/blob/main/loupgym/_lib.py) locates
the libraries automatically: first `LOUP_FT_LIB`, `LOUP_LRSK_FT_LIB` or `LOUP_STRAIN_LIB` (see
[environment variables](../reference/environment.md)), then the wheel's CUDA or HIP copies (`LOUP_GPU=cuda|hip`
overrides auto-detection), then a checkout's builds.

## Next steps

- [Fine-tuning foundation models](finetune.md) — strategies, all 6 families, pure-CUDA engine design, and benchmarks.
- [Auto-distillation](distill.md) — system analysis, flexible input combinations, presets, and Phase 2 results.
- [LoupGYM CLI and Python API](reference.md) — full command-line flags and Python signatures.
