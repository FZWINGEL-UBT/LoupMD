# LoupGYM CLI and Python API

`loupgym` is distributed as its own package ([FZWINGEL-UBT/LoupGYM](https://github.com/FZWINGEL-UBT/LoupGYM)):
install it with `pip install loupgym` or `pip install "loupmd[gym]"`.

## Command line (`loupgym`)

Invoke via `loupgym COMMAND` or `python -m loupgym COMMAND`.

### `loupgym finetune`

Fine-tune any LoupMD foundation MACE model and output a verified `.loup` bundle.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--model MODEL` | *(required)* | Foundation label (`omat0-small`, `mh1`, `polar1-s`, …), `.model` path, or `.loup` bundle path |
| `--train FILE` | *(required, repeatable)* | Training frames (`.extxyz`, `.xyz`, `.traj`) |
| `--valid FILE` | auto-split | Validation frames (repeatable) |
| `--test FILE` | auto-split | Held-out test frames for zero-shot vs fine-tuned evaluation (repeatable) |
| `--replay-data FILE` | none | Replay frames mixed into training batches to prevent forgetting (repeatable) |
| `-o`, `--output PATH` | `./finetune_out` | Output directory, `.loup` path, or `.model` path |
| `--backend {cuda,pytorch}` | `cuda` | `cuda` (pure-CUDA `libloupmd_ft.so`, default) or `pytorch` |
| `--strategy {auto,full,top,readout,lora}` | `auto` | Fine-tuning strategy (`lora` requires `--backend pytorch`) |
| `--head NAME` | none | Head name for multi-head models (e.g. `matpes_r2scan`) |
| `--epochs N` | `30` | Number of training epochs |
| `--lr FLOAT` | `5e-4` | Peak learning rate for readout/head parameters |
| `--trunk-lr-mult FLOAT` | `0.25` | Learning-rate multiplier for trunk parameters |
| `--optimizer {adamw,adam,muon,soap}` | `adamw` | Optimizer: `adamw` or `soap` on both backends (CUDA: `adamw` without options leaves `--recipe`'s choice); `muon` / `adam` need `--backend pytorch` ([Optimizers and SWA](finetune.md#optimizers-and-swa)) |
| `--optimizer-options JSON` | none | PyTorch: more keys of a distillation recipe's `optimizer` block; CUDA: the trainer's options; e.g. `'{"soap_every": 10}'` |
| `--swa-epochs N` | `0` | SWA epochs after `--epochs` (both backends); the averaged weights are the result |
| `--swa-lr FLOAT` | `--lr / 10` | Constant learning rate of the SWA epochs |
| `--anchor-weight FLOAT` | `1e-2` | L2 anchor regularization toward pretrained weights |
| `--replay-weight FLOAT` | `0.25` | Relative loss weight on `--replay-data` |
| `--energy-weight FLOAT` | `1.0` | Energy loss weight (boosted 20× in final 20% of epochs, or in the SWA epochs) |
| `--force-weight FLOAT` | `100.0` | Force loss weight |
| `--stress-weight FLOAT` | auto | Stress loss weight (eV/Å³; auto: 10 when every training frame has a stress, short-range models) |
| `--recipe {legacy,soap}` | `legacy` | CUDA backend recipe ([Fine-tuning](finetune.md), "Recipe screen") |
| `--cuda-option KEY=JSON` | none | Further `finetune_cuda` option, e.g. `e0_fit="fractions"` (repeatable) |
| `--batch-size N` | auto | Training batch size |
| `--grad-accum N` | auto | Gradient accumulation steps |
| `--keep-e0` | off | Skip least-squares per-species E0 alignment |
| `--charge INT` | none | Total cell charge (`polar1-*` and `omol0-xl`) |
| `--spin-multiplicity INT` | none | Spin multiplicity `2S + 1` (`polar1-*` and `omol0-xl`) |
| `--energy-key`, `--forces-key`, `--stress-key` | auto | Custom ASE `info`/`arrays` keys |
| `--no-verify` | off | Skip post-training parity / gate verification |
| `--device N` | `0` | CUDA GPU index (`-1` for CPU with `--backend pytorch`) |
| `--seed N` | `42` | Random seed |
| `--quiet` | off | Suppress progress output |

### `loupgym distill`

Automatically distill a fast `FastLR-SK` (`arch=ilmlip`) student potential.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--teacher MODEL` | none | Teacher foundation label, `.model` path, or `.loup` bundle |
| `--head NAME` | none | Teacher head name for multi-head models |
| `--structure FILE` | none | Starting structure(s) for automatic teacher MD sampling (repeatable) |
| `--md-data FILE` | none | Pre-existing MD trajectory frames to label/train on (repeatable) |
| `--dft-data FILE` | none | Reference DFT frames with energy/forces (repeatable) |
| `-o`, `--output PATH` | `./distill_out` | Output directory or `.loup` path |
| `--speed {fast50,balanced,accurate}` | `fast50` | Target MD speed preset |
| `--budget {quick,standard,thorough}` | `standard` | Compute budget for candidate search & training |
| `--temps K [K ...]` | `300 600` | Temperatures (K) for automatic teacher MD sampling |
| `--dispersion {off,d3bj,d3bj-cn,d3bj-far}` | `off` | Built-in force-shifted D3(BJ): Option B (`d3bj`), Option C (`d3bj-cn`), or Option D (`d3bj-far`) |
| `--dispersion-functional NAME` | `pbe` | D3(BJ) functional parameters (`pbe`, `r2scan`, `wb97m`, `b3lyp`, `pbe0`) |
| `--dispersion-rcut FLOAT` | `10.0` | Explicit far-pair cutoff in Å for `--dispersion d3bj-far` |
| `--contact-frames N` | `0` | Teacher-labelled close-contact frames added to the training set (needs `--teacher`; [Short range](distill.md#short-range-close-contact-frames-and-zbl-radii)) |
| `--contact-weight W` | `0.03` | Per-frame loss weight of the contact frames |
| `--contact-sites N` | `3` | Close contacts per contact frame |
| `--contact-range KIND=LO:HI` | from the data | Distance range (Å) of one contact kind (`inter:A-B`, `bond:A-B`, `angle:A-B`); repeatable |
| `--zbl-switch EV` | `10.0` | Per-atom ZBL energy (eV) at which the learned energy is switched off |
| `--zbl-radii SPEC` | `covalent` | ZBL radius per element pair: `covalent` (0.65 × the covalent radii's sum), `data` (0.85 × the closest pair in the data) or `A-B=R,...` (Å) |
| `--active-learning-rounds N` | `0` | Optional student MD active-learning refinement rounds |
| `--device N` | `0` | CUDA GPU index |
| `--seed N` | `42` | Random seed |
| `--quiet` | off | Suppress progress output |

### `loupgym repair`

Check a fine-tuned bundle for layer-0 radial-bias weights, which make its energy jump at the cutoff (bundles of
`loupgym finetune` before 0.0.5; [Bundles from 0.0.4](finetune.md#bundles-from-004-energy-conservation)), and write a
copy with them set to zero.

| Argument | Default | Meaning |
| :--- | :--- | :--- |
| `BUNDLE` | (required) | The `.loup` file to check |
| `-o`, `--output FIXED.loup` | none | Where to write the repaired copy; without it the command only reports |

### `loupgym loop` (experimental)

Tools of the closed active-learning loop ([Active learning](active.md)).

| Action | Main options | What it does |
| :--- | :--- | :--- |
| `bench` | `--seeds`, `--arms` (`S0,S1,S2,S3`, ablations, or `all`), `--batch`, `--cap`, `--preset`, `--taus` (meV/Å), `--stop-target` (meV/Å), `--world KEY=VALUE`, `-o DIR` | Replay benchmark on the synthetic twin: learning curves, `B*(tau)`, DFT saving factors over seeds, the stop-rule check; writes `bench.json`, `runs.json`, `bench.md` |
| `label` | `--frames FILE` (repeatable), `--protocol JSON`, `--store DIR`, `--loupdft-root`, `--python`, `--prefix`, `--write-only`, `--read-job DIR` | Labels the frames not yet in the store under the protocol with the LoupDFT worker and adds one record per frame |
| `status` | `--store DIR` | Records per protocol hash and status (`ok`, `failed`, `rejected`) |

---

## Python API

`import loupgym as lg` exposes the functions and classes below lazily (importing `loupgym` does not import `torch`).
Full parameter docstrings and implementation details live in the
[LoupGYM repository](https://github.com/FZWINGEL-UBT/LoupGYM).

### Fine-tuning

| Symbol | Module | Summary |
| :--- | :--- | :--- |
| `finetune(model, train_data, ...)` | `loupgym.finetune.core` | Fine-tune any LoupMD foundation MACE model (`backend="cuda"` default via `libloupmd_ft.so`, or `backend="pytorch"`) and write a verified `.loup` bundle (`FinetuneResult`). |
| `FinetuneResult` | `loupgym.finetune.core` | Result record holding `bundle_path`, `output_dir`, zero-shot vs fine-tuned metrics, optimizer timing, and verification status. |
| `finetune_cuda(...)` | `loupgym.finetune.cuda_backend` | Low-level pure-CUDA/HIP fine-tuning loop driving `libloupmd_ft.so` directly (AdamW and blocked SOAP, optional SWA, stress loss, replay groups, composition-fraction E0 fit). |
| `CudaMaceTrainer` | `loupgym.finetune.cuda_backend` | `ctypes` wrapper around `libloupmd_ft.so` managing device graphs, forward/backward passes, optimizer steps, and bundle export. |
| `cutoff_bias(bundle_path)` | `loupgym.finetune.repair` | Inspect a `.loup` bundle for non-zero layer-0 radial-bias weights (`L0.first_C0_*`) produced by `0.0.4` fine-tunes. |
| `repair(bundle_path, output_path)` | `loupgym.finetune.repair` | Write a repaired copy of a `.loup` bundle with layer-0 radial-bias weights zeroed and all other bytes preserved. |

### Auto-distillation

| Symbol | Module | Summary |
| :--- | :--- | :--- |
| `auto_distill(...)` | `loupgym.distill.auto` | Automatically analyze structures, generate/label training data, run a pure-CUDA/HIP `FastLR-SK` (`arch=ilmlip`) candidate tournament, benchmark MD speed in `libloupmd.so`, and export a verified student bundle (`DistillResult`). |
| `DistillResult` | `loupgym.distill.auto` | Result record holding the winning student's `bundle_path`, checkpoint path, speed/accuracy summary, and tournament report. |

### Shared utilities

| Symbol | Module | Summary |
| :--- | :--- | :--- |
| `find_native_lib(name, env_var=None)` | `loupgym._lib` | Resolve one of LoupGYM's native training libraries (`libloupmd_ft.so`, `libloup_lrsk_full_train_v3.so`, `libloupstrain.so`) from environment overrides, `loupgym/_lib/` (CUDA) or `loupgym/_lib/hip/` (ROCm/HIP), or a source checkout. |
| `fit_fixed_d3bj(...)` | `loupgym.dispersion_d3` | Fit fixed-C6 force-shifted D3(BJ) dispersion parameters (Option B) for a student bundle. |
| `fit_cn_d3bj(...)` | `loupgym.dispersion_d3` | Fit coordination-number-dependent D3(BJ) dispersion parameters (Option C) for a student bundle. |
| `transform_labels_for_d3(...)` | `loupgym.dispersion_d3` | Subtract analytical D3(BJ) energies, forces, and stresses from reference frames before student training. |
