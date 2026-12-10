# LoupGYM CLI and Python API

## Command line

```text
loupgym [--version] [--debug] COMMAND [options]
python -m loupgym COMMAND [options]
```

| Command | Purpose |
| :--- | :--- |
| `finetune` | Fine-tune a foundation model and write a `.loup` bundle. |
| `distill` | Distil a `FastLR-SK` student (`arch=ilmlip`) and write `student.loup`. |
| `repair` | Check or repair a fine-tuned bundle whose energy steps at the cutoff. |
| `loop` | Active-learning tools (experimental): `bench`, `label`, `status`. |

Global options, before the command:

| Option | Meaning |
| :--- | :--- |
| `--version` | Print `loupgym <version>` (the version of the `loupmd` wheel that carries it) and exit. |
| `--debug` | Show the traceback of a LoupMD or LoupGYM error. Without it an error prints one line. |

Exit codes:

| Code | Meaning |
| :--- | :--- |
| `0` | Success. |
| `1` | A LoupMD or LoupGYM error. Also: `finetune` whose accuracy gate failed, and `distill` whose accuracy gate or MD parity check failed. |
| `2` | Usage error (no command, or an invalid option). |

Options are shown as `--name VALUE`. A flag marked "repeatable" may be given more than once; several values are then passed as a list.

### `loupgym finetune`

Fine-tune a foundation MACE model and write a verified `.loup` bundle. See [Fine-tuning foundation models](finetune.md) for the strategies, the optimisers and the gate.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--model MODEL` | required | Foundation label (for example `omat0-small`, `mh1-r2scan`, `polar1-s`), a `.model` path, or a `.loup` bundle (CUDA backend). |
| `--head NAME` | none | Head of a multi-head model, for example `matpes_r2scan`. |
| `--checkpoint PATH` | none | File of a label that is not in `$LOUPMD_MODELS` or the cache. |
| `--sha256 HEX` | none | Expected SHA-256 of an external checkpoint. |
| `--trusted` | off | Trust an external checkpoint without a hash. |
| `--download` | off | Fetch a label's checkpoint when it is missing from the cache. |
| `--train FILE` | required | Training frames (`.extxyz`, `.xyz`, `.traj`); repeatable. |
| `--valid FILE` | none | Validation frames; repeatable. Without `--test`, these are also the test set. |
| `--test FILE` | none | Test frames for the zero-shot and fine-tuned scores; repeatable. Without `--valid` and `--test`, 15 % of the training frames are validation and 10 % test. |
| `--replay-data FILE` | none | Replay frames mixed into training to limit forgetting; repeatable. |
| `-o`, `--output PATH` | `./finetune_out` | Output directory, `.loup` path or `.model` path. |
| `--backend {cuda,pytorch}` | `cuda` | Training engine: `libloupmd_ft.so` or PyTorch. |
| `--strategy {auto,full,top,readout,lora}` | `auto` | Trainable parameters. `auto`: `readout` below 12 training frames, `top` above 40 M parameters or for POLAR-1 with three or more layers, else `full`. `lora` runs as `top` on `cuda`. |
| `--epochs N` | `30` | Training epochs. |
| `--lr FLOAT` | `5e-4` | Peak learning rate of the head and adapters. |
| `--trunk-lr-mult FLOAT` | `0.25` | Learning-rate factor of the trunk in `full` and `top`. |
| `--optimizer {adamw,adam,muon,soap}` | `adamw` | Optimiser. `adam` and `muon` need `--backend pytorch`. With `--backend cuda`, `adamw` without options leaves the choice to `--recipe`. |
| `--optimizer-options JSON` | none | More keys of the optimiser, as a JSON object, for example `'{"soap_every": 10}'`. |
| `--recipe {legacy,soap}` | `legacy` | CUDA recipe. |
| `--cuda-option KEY=JSON` | none | A CUDA backend option, with its value as JSON (or a plain string); repeatable. Options are listed in [the fine-tuning page](finetune.md#cuda-backend-options). |
| `--swa-epochs N` | `0` | SWA epochs after `--epochs`, on both backends; the average is the result. |
| `--swa-lr FLOAT` | `--lr / 10` | Learning rate of the SWA epochs. |
| `--anchor-weight FLOAT` | `1e-2` | L2 pull towards the pretrained weights. |
| `--replay-weight FLOAT` | `0.25` | Loss weight of the replay frames. |
| `--energy-weight FLOAT` | `1.0` | Energy loss weight. Raised 20 times over the last 20 % of the epochs, or in the SWA epochs. |
| `--force-weight FLOAT` | `100.0` | Force loss weight. |
| `--stress-weight FLOAT` | auto | Stress loss weight (eV/A^3). Auto: 10 when every training frame has a stress label and the model is not POLAR-1; else 0. |
| `--batch-size N` | auto | Training batch size. |
| `--grad-accum N` | auto | Gradient accumulation steps. |
| `--dtype {float32,float64}` | `float32` | Training precision. PyTorch backend only. |
| `--no-cueq` | off | Turn off CuEquivariance during training. PyTorch backend only. |
| `--keep-e0` | off | Skip the least-squares per-species energy shift onto the active head. |
| `--lora-rank N` | `8` | LoRA rank (PyTorch backend, `--strategy lora`). |
| `--lora-alpha FLOAT` | `16.0` | LoRA scaling (PyTorch backend, `--strategy lora`). |
| `--charge NUMBER` | none | Total charge, used by POLAR-1 and OMOL-0 when the frames do not carry one. Read as a number, used as an integer. |
| `--spin-multiplicity N` | none | Spin multiplicity (2S + 1), used by POLAR-1 and OMOL-0 when the frames do not carry one. |
| `--energy-key KEY` | auto | ASE `info` key of the energy. Auto tries `REF_energy`, `energy`, `dft_energy`, `free_energy`, `E`, then the attached calculator. |
| `--forces-key KEY` | auto | ASE `arrays` key of the forces. Auto tries `REF_forces`, `forces`, `dft_forces`, `F`, then the attached calculator. |
| `--stress-key KEY` | auto | ASE `info` key of the stress. Auto tries `REF_stress`, `stress`, `dft_stress`. |
| `--no-export` | off | Skip writing the `.loup` bundle. |
| `--no-verify` | off | Skip the accuracy gate. |
| `--device N` | `0` | CUDA GPU index. `-1` selects the CPU, which the PyTorch backend only accepts. |
| `--seed N` | `42` | Random seed (also the split of the frames). |
| `--quiet` | off | Suppress progress output. |

### `loupgym distill`

Distil a `FastLR-SK` student bundle. See [Auto-distillation](distill.md) for the inputs, the budgets and the short-range options.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--teacher MODEL` | none | Teacher: a foundation label or a `.model` path. Needed for teacher MD, relabelling and contact frames. |
| `--head NAME` | none | Head of a multi-head teacher. |
| `--checkpoint PATH` | none | File of a teacher label that is not in the cache. |
| `--sha256 HEX` | none | Expected SHA-256 of an external teacher checkpoint. |
| `--trusted` | off | Trust an external teacher checkpoint without a hash. |
| `--structure FILE` | none | Starting structures for teacher MD (`.xyz`, `.cif`, `.traj`); repeatable. |
| `--md-data FILE` | none | MD frames or trajectories (`.xyz`, `.extxyz`, `.traj`); repeatable. Relabelled by the teacher when one is given. |
| `--dft-data FILE` | none | DFT frames with energies and forces (`.extxyz`, `.xyz`); repeatable. |
| `-o`, `--output PATH` | `./distill_out` | Output directory, or a `.loup` path for the bundle. |
| `--speed {fast50,balanced80,accurate100,max}` | `fast50` | Target cost: 0.050, 0.080 or 0.100 us per atom-step, or no limit (`max`). |
| `--max-speed US_PER_ATOM` | none | Explicit target in microseconds per atom-step; overrides `--speed`. |
| `--budget {quick,standard,thorough}` | `standard` | Sampling, screening, epochs and active-learning budget ([table](distill.md#options)). |
| `--epochs N` | budget | Final training epochs. |
| `--n-md-frames N` | budget | Teacher MD frames. |
| `--no-teacher-aug` | off | With a teacher and DFT frames only, do not sample teacher MD from them. |
| `--dft-weight FLOAT` | `3.0` | Loss weight of the DFT frames against the teacher frames. |
| `--dispersion {off,d3bj,d3bj-cn,d3bj-far}` | `off` | Built-in D3(BJ) term: option B, C or D. |
| `--dispersion-functional NAME` | `pbe` | D3(BJ) parameters: `pbe`, `r2scan`, `wb97m`, `b3lyp`, `pbe0`. |
| `--dispersion-rcut FLOAT` | `10.0` | Pair cutoff in A for `--dispersion d3bj-far`. |
| `--contact-frames N` | `0` | Teacher-labelled close-contact frames added to the training set. Needs `--teacher`. |
| `--contact-weight FLOAT` | `0.03` | Loss weight of each contact frame. Must be positive. |
| `--contact-sites N` | `3` | Contacts per contact frame. |
| `--contact-range KIND=LO:HI` | from the data | Distance range in A of one contact kind: `inter:A-B`, `bond:A-B` or `angle:A-B`; repeatable. |
| `--zbl-switch EV` | `10.0` | Per-atom ZBL energy (eV) at which the learned energy is switched off. |
| `--zbl-radii SPEC` | `covalent` | ZBL radii: `covalent`, `data`, or `A-B=R,...` in A. |
| `--energy-key KEY` | auto | ASE `info` key of the energy (auto as for `finetune`). |
| `--forces-key KEY` | auto | ASE `arrays` key of the forces. |
| `--stress-key KEY` | auto | ASE `info` key of the stress. |
| `--device N` | `0` | CUDA GPU index. |
| `--seed N` | `42` | Random seed. |
| `--quiet` | off | Suppress progress output. |

### `loupgym repair`

Check a fine-tuned bundle for the layer-0 radial-bias weights that make its energy jump at the cutoff (bundles of `loupgym finetune` before 0.0.5; see [the fine-tuning page](finetune.md#bundles-trained-with-004-energy-conservation)).

| Argument | Default | Meaning |
| :--- | :--- | :--- |
| `BUNDLE` | required | The `.loup` file to check. |
| `-o`, `--output FIXED.loup` | none | Where to write the repaired copy. Without it the command only reports. |

### `loupgym loop` (experimental)

Tools of the active-learning loop ([Active learning](active.md)). Each action has its own options.

`loupgym loop bench`: the replay benchmark on the synthetic twin.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--seeds LIST` | `0,1,2,3,4,5` | Comma-separated seeds. |
| `--arms LIST` | `S0,S1,S2,S3` | Comma-separated arms, or `all`. Arms and ablations are listed in [the active-learning page](active.md#commands). |
| `--batch N` | `16` | DFT frames per round. |
| `--cap N` | `192` | Labels per campaign. |
| `--preset {fast50,balanced,accurate}` | `accurate` | Capacity of the twin's student. |
| `--taus LIST` | `5,2,1` | Targets for `B*(tau)` in meV/A. |
| `--stop-target MEV_A` | none | Also run S3 with the controller to this target, and check where it stops. |
| `--stop-cap N` | `600` | Label cap of the stop-rule run. |
| `--world KEY=VALUE` | none | A `WorldConfig` field of the twin, for example `prod_traj=16`; repeatable. |
| `-o`, `--output DIR` | `./loop_bench` | Output folder: `bench.json`, `runs.json`, `bench.md`. |
| `--quiet` | off | Suppress progress output. |

`loupgym loop label`: label frames with a LoupDFT protocol into a label store.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--frames FILE` | required | Frames to label (`.extxyz`, `.xyz`, `.traj`); repeatable. |
| `--protocol JSON` | required | The labelling protocol: the fields of `Protocol` (see [the active-learning page](active.md#labelling-with-loupdft)). |
| `--store DIR` | required | The label store folder. |
| `--workdir DIR` | `STORE/jobs` | Job folders. |
| `--python PATH` | `~/environments/loupdft/bin/python` | LoupDFT's Python. |
| `--loupdft-root DIR` | `$LOUPDFT_ROOT` | LoupDFT checkout. |
| `--prefix WORDS` | none | Command prefix of the worker, for example a GPU reservation or `ssh`. |
| `--stratum NAME` | `production` | Stratum of frames without one. |
| `--write-only` | off | Write the job folder and stop; run the worker elsewhere, then `--read-job`. |
| `--read-job DIR` | none | Read a finished job folder into the store. |

`loupgym loop status`: counts of a label store.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--store DIR` | required | The label store folder. Prints the records per protocol hash and status (`ok`, `failed`, `rejected`). |

## Python API

`import loupgym as lg` exposes the functions and classes below lazily; importing `loupgym` does not import `torch`.

- `lg.finetune(model=..., train_data=..., output=..., ...)`: the same options as `loupgym finetune`, with Python names (`optimizer_options`, `swa_epochs`, `cuda_options={...}`); returns a `FinetuneResult` (`model_path`, `bundle_path`, `report_path`, `strategy`, `zero_shot_metrics`, `test_metrics`, `gate_passed`, `wall_time_s`, `report`; the gate's numbers are in `report`).
- `lg.finetune_cuda(...)`: the pure-CUDA backend directly.
- `lg.auto_distill(teacher=..., structure=..., output=..., speed=..., budget=..., temps_k=..., ...)`: the options of `loupgym distill` under the same names, plus `temps_k` (teacher MD temperatures, which the command line does not expose) and `md_weight_key`. Returns a `DistillResult` (`bundle_path`, `checkpoint_path`, `report_path`, `gate_passed`, `md_parity_passed`, `report`).
- `lg.fasttrain`, `lg.CudaMaceTrainer`, `lg.fit_fixed_d3bj`, `lg.fit_cn_d3bj`, `lg.transform_labels_for_d3`.

### Fine-tuning

::: loupgym.finetune.core.finetune

::: loupgym.finetune.core.FinetuneResult

::: loupgym.finetune.cuda_backend.finetune_cuda

::: loupgym.finetune.cuda_backend.CudaMaceTrainer

::: loupgym.finetune.repair.cutoff_bias

::: loupgym.finetune.repair.repair

### Auto-distillation

::: loupgym.distill.auto.auto_distill

::: loupgym.distill.auto.DistillResult

### Shared utilities

::: loupgym._lib.find_native_lib

::: loupgym.dispersion_d3.fit_fixed_d3bj

::: loupgym.dispersion_d3.fit_cn_d3bj

::: loupgym.dispersion_d3.transform_labels_for_d3
