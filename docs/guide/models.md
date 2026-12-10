# Models

A model is named by a label, a checkpoint path or a URL. LoupMD finds the file, checks that it may be loaded, exports
it once to its own `.loup` bundle for the structure's elements, and runs the bundle in float32 on the engine.

## Labels

`loupmd models` prints the label table: each label's file, head, training functional, licence, SHA-256 and where the
file was found. `loupmd models --long` adds the full hash, the release URL and the source of each functional.
[The model reference](../reference/models.md) has the full table with cutoffs, layers and elements.

| Labels | Checkpoint | Licence |
|---|---|---|
| `mp0-medium`, `mp0-large`, `mp0b3-medium`, `mpa0-medium` | MACE-MP-0, MP-0b3, MPA-0 | MIT |
| `omat0-medium`, `omat0-small` | MACE-OMAT-0 | ASL |
| `matpes-pbe`, `matpes-r2scan` | MACE-MatPES | ASL |
| `mh1-omat`, `mh1-mp`, `mh1-r2scan` | MACE-MH-1, heads `omat_pbe`, `mp_pbe_refit_add`, `matpes_r2scan` | ASL |
| `polar1-s`, `polar1-m`, `polar1-l` | MACE-POLAR-1 | ASL |
| `omol0-xl` | MACE-OMOL-0 extra large | ASL |
| `off23-small`, `off23-medium`, `off23-large`, `off23b-medium`, `off24-medium` | MACE-OFF23, OFF23b, OFF24 | ASL |

ASL is the Academic Software License (non-commercial use only). The licence of each label is printed by
`loupmd models` and stored in the run report.

## Loading and running

```python
import loupmd as lm

ff = lm.load("omat0-medium")
result = lm.md("structure.cif", model=ff, temperature_K=300, steps=10_000)
```

`lm.md` also accepts the label directly (`model="omat0-medium"`). The same model is available on the command line as
`loupmd md structure.cif --model omat0-medium`.

## Heads

A label fixes its head. A multi-head checkpoint without its own label takes the head by name, either as
`lm.load("mh1", head="omol")` or as the label `mh-1:omol`. There is no default head: a multi-head model without
`head=` is refused with its heads listed, also when its file is given by path. Only `loupmd validate` on a multi-head
file given by path without `--head` picks one itself (`omat_pbe`, `default` or `Default` where the file has one, else its last head).

## Finding the file

For a label LoupMD looks, in this order:

1. at `checkpoint=` (`--checkpoint PATH`), when given;
2. in the folder named by `LOUPMD_MODELS`;
3. in the cache, `<cache root>/models/`;
4. at the official release URL, only when the download is asked for.

```bash
loupmd models --download omat0-medium
```

`download=True` in Python and `--download` on `loupmd md`, `relax`, `bench` and `validate` do the same when the file is
missing. A download is checked against the table's SHA-256 and is deleted, never loaded, if it differs. The cache root
is described in [Environment](../reference/environment.md).

## The trust rule

A MACE checkpoint is a Python pickle and runs code when it is loaded. LoupMD unpickles a file only when:

- it is a label's file and its SHA-256 matches the table, or
- its SHA-256 matches `sha256=` (`--sha256 HEX`), or
- `trusted=True` (`--trusted`) is given.

```python
ff = lm.load("my_model.model", sha256="9b64b4fd...")             # the hash its publisher gives
ff = lm.load("https://example.org/my_model.model", sha256="...", download=True)
ff = lm.load("my_fine_tune.model", trusted=True)                # a file you made yourself
```

A label's file with another hash is refused unless `trusted=True`. A URL without `sha256=` or `trusted=True` is refused
before anything is downloaded. A path is refused without one of the two even when it is a released file; once
trusted, a released file is recognised by its hash and gets its elements and functional from the table. Every refusal
is a `CheckpointTrustError` ([errors](../reference/errors.md)).

For a file outside the table, the elements and heads are read in a separate process when torch and mace-torch are
installed.

## Charge and spin

Two families take the total charge and spin of the cell. MACE-OMOL-0 (`omol0-xl`) embeds them. MACE-POLAR-1
(`polar1-s`, `polar1-m`, `polar1-l`) holds its atomic charges to them. Pass them as `charge=` (in e) and
`spin_multiplicity=` (2S + 1), or `--charge` and `--spin-multiplicity`; the defaults are 0 and 1. Both must be
integers. The export writes them into the bundle, so each setting is its own bundle.

```python
ff = lm.load("polar1-m", charge=-1)                        # an anion in its box
ff = lm.load("polar1-m", charge=1, spin_multiplicity=2)    # a radical cation
```

LoupMD's cells are periodic, so a charged molecule is a charged periodic cell: the long-range term has no k = 0
Coulomb contribution, which amounts to a uniform neutralising background. Use a box large enough that the interaction
between the images is negligible. Up to 0.0.2 the POLAR-1 models refused `charge` and `spin_multiplicity` and ran
every cell as a neutral singlet.

The POLAR-1 charges of the two spin channels sum to (Q + M - 1) / 2 and (Q - M + 1) / 2 for total charge Q and spin
multiplicity M. The k-space paths of POLAR-1 (direct sum or smooth-PME mesh, with `LOUP_POLAR_KSPACE`) and its Born
effective charges (`LoupEngine.born_charges`) are described in
[the POLAR-1 records](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/polar1-records.md).
MACE-POLAR-1 runs in tiled mode, with its long-range part on the whole cell; see [large cells](large-cells.md).

## Direct `.loup` bundles

A `.loup` bundle can be passed to `lm.load` or `lm.md` directly, without a checkpoint:

```python
ff = lm.load("finetuned.loup")
res = lm.md("structure.cif", model=ff, temperature_K=300, steps=10_000)
```

Bundles come from [LoupGYM fine-tuning](../loupgym/finetune.md) and from
[auto-distillation](../loupgym/distill.md). Direct bundles are binary files, not pickles,
so they load without PyTorch and skip the export step. They still validate element coverage, and an optional
`sha256=` checksum is checked if given.

Distilled students are bundles too. A student written by [`loupgym distill`](../loupgym/distill.md) is a
`FastLR-SK` potential (`arch=ilmlip`); it loads with `lm.load("student.loup")` and runs in the engine with the MD
loop and neighbour list like a MACE model. Some student bundles carry a built-in D3(BJ) dispersion term.

To score a fine-tuned bundle on the CPU, use `loupmd.ase.ref_calculator.LoupRefCalculator(bundle, base_model)`, a
float64 ASE calculator that evaluates the bundle itself; see [ASE](ase.md). `base_model` is the MACE checkpoint the
bundle was exported from, and only its symmetric contraction programs are read.

## Bundles and their cache

The engine does not read PyTorch checkpoints. At the first evaluation or run, the model is exported to a `.loup`
bundle for the structure's elements. The export runs in a process of its own and needs the export extra
(`pip install 'loupmd[export]'`: torch, mace-torch, cuequivariance, graph_longrange). A structure with an element the
model has no embedding for is refused (`ModelElementError`) before any export.

Bundles are kept in `<cache root>/bundles/`. A bundle's file name carries a key over the model file's SHA-256, the
elements, the head, charge and spin, and the exporter's own sources, so a changed exporter never finds an old bundle.
Two processes that need the same bundle export it once; the export runs under a file lock.

`loupmd cache list --kind bundles` shows them; `loupmd cache prune --older-than DAYS` (or `--max-size SIZE`) removes
old ones, which are exported again when needed.

## Kernels

All models run the same generic kernels. Version 0.0.1 also had kernels specialised to MACE-OMAT-0 medium; they were
retired once the generic kernels had overtaken them. `LOUP_GENERIC` is ignored, `loupmd validate --specialised` is
refused, and a bundle exported for the specialised kernels is exported again by the cache.

The engine finds the product kernels of each layer in this order:

1. the library's own kernels, for the product signatures its release was built from;
2. a kernel plugin for the signature, if one is in `LOUP_KERNEL_PATH` or the cache's `lib` folder;
3. the bundle's own product source, compiled at load with NVRTC (the `libnvrtc` shared library), when NVRTC is installed and
   `LOUP_JIT` is not `0`.

If none of the three gives a kernel, loading fails with an error that names the signature and the command below.
A plugin built for 0.0.1 is not loaded by a later library: build it again.

### Kernel plugins

```bash
loupmd build-kernels my_model.model
```

`loupmd build-kernels MODEL` generates the kernels for the model's signatures and compiles them with `nvcc` into a
plugin, `<cache root>/lib/loupmd-kernels-<signature>.so`. The engine finds it by its signature, and the model then
loads as any other. It needs the CUDA toolkit (13.x), the export extra and the kernel sources (a source checkout, or a
wheel that ships them). `--arch sm_XY` compiles for another GPU than GPU 0; `--force` compiles again. A model with no
product the generic kernels cover is refused by `build-kernels` with `UnsupportedModel`.

The generator loads the checkpoint, so the trust rule applies: a file outside the label table needs `--sha256 HEX`
or `--trusted`.

## The accuracy gate

`loupmd validate --model LABEL` compares LoupMD's energy, forces and stress with MACE in float64. A quantity passes
when LoupMD's deviation from MACE float64 is at most three times MACE float32's own deviation on the same structure,
or below a floor:

| Quantity | Passes when | Floor |
|---|---|---|
| energy | dE <= max(3 dE32, floor) | 0.01 meV/atom |
| forces (largest component) | dF <= max(3 dF32, floor) | 1e-5 eV/A |
| stress (largest component) | dS <= max(3 dS32, floor) | 1e-7 eV/A^3 |

```bash
loupmd validate --model omat0-medium --structure structure.cif --json gate.json
```

- `--structure FILE` gates rattled copies of your structure (`--copies`, default 2; `--rattle`, default 0.05 A).
- `--set` chooses a shipped or built set instead:
  - `oxide` (default): NaCl and SrTiO3 are built in code; NbCl5 is read from `NbCl5_R2SCAN.cif`.
  - `organic`: urea, naphthalene, paracetamol and a 648-atom water box, all shipped with the package. No file is needed.
  - `crystals`: NaCl, NaNbO3 and NbCl5 from the files `NaCl.cif`, `NaNbO3.cif` and `NbCl5.cif`.
  The files that are not shipped are looked for in each folder named by `LOUPMD_BENCH_STRUCTURES`.
- `--ref-device cpu` computes the references on the CPU, for models whose float64 pass does not fit the GPU.
- `--capacity tiled` or `wavefront` gates the tiled execution.
- The references are cached in `<cache root>/gate_refs/`; `--no-ref-cache` computes them again.

For the MACE-POLAR-1 models the stress reference is the strain derivative of MACE's float64 energy, taken by central
differences. mace-torch up to 0.3.16 returns a stress for these models that lacks the cell dependence of the
long-range term; mace-torch 0.3.17 has the term. To compare LoupMD's stress of a POLAR-1 model with MACE's own, use
mace-torch 0.3.17 or newer.

The gate needs the export extra. It exits with code 1 when a quantity fails. Before an MD run, `check="gate"`
(`--check gate`) runs the same rule on rattled copies of the run's structure and stops with `GateFailed` if it fails.
With `"allow_unavailable"` a gate whose references cannot be computed is recorded as unavailable and the run goes on.

## Precision

`lm.load(..., precision="float32")` is the only setting, and the default. LoupMD computes forces in float32 with
float64 accumulation. For float64 reference values, run MACE itself with `default_dtype="float64"`
([not in LoupMD](not-in-loupmd.md)).

## What is refused

| Request | Refused with |
|---|---|
| `precision="float64"` | `PlanRefused`; float64 forces are not in LoupMD ([not in LoupMD](not-in-loupmd.md)) |
| A multi-head checkpoint without `head=`, by label, name or path | `InputError` listing the heads |
| A label's file whose SHA-256 differs from the table, with `trusted=False` | `CheckpointTrustError` |
| A path or URL with no `sha256=` and no `trusted=True` | `CheckpointTrustError`, before any download |
| A structure with an element the model has no embedding for | `ModelElementError` |
| `charge=` or `spin_multiplicity=` on a model other than OMOL-0 or POLAR-1 | refused at export |
| Per-atom energies (`evaluate_per_atom`) or per-atom features for MACE-POLAR-1 | refused by the engine (long-range models) |
