# LoupMD

LoupMD runs molecular dynamics with pretrained MACE potentials on NVIDIA GPUs. The model, the neighbour list and the
integrator run in one C++/CUDA engine, and a whole MD step is replayed as a CUDA graph. The Python package is the
front end: it loads a model by label, exports it to the engine's format, checks it against PyTorch MACE, and writes
the trajectory and a report.

```python
import loupmd as lm

result = lm.md("structure.cif", model="omat0-medium", temperature_K=300, steps=10_000, output="run")
print(result.summary)
```

The same run from the command line is `loupmd md structure.cif --model omat0-medium --temperature 300 --steps 10000`.
The [quickstart](quickstart.md) runs it three ways (command line, Python and ASE) and reads the output.

## Start here

- [Install](install.md): the requirements, `pip install`, the model files and `loupmd doctor`.
- [Quickstart](quickstart.md): one run, the output files, a relaxation.
- [Coming from FastMACE](guide/from-fastmace.md): which FastMACE scripts change, and what LoupMD leaves out
  ([the complete list](guide/not-in-loupmd.md)).

## Running simulations

- [Molecular dynamics](guide/md.md): the ensembles, thermostats, schedules and profiles, run files.
- [Constant pressure (NPT)](guide/npt.md): the barostats and the cell modes.
- [Restart and resume](guide/restart.md): continuing a run from its restart file.
- [Relaxation](guide/relax.md): positions and cell, LBFGS and FIRE.
- [Quenching a finished run](guide/quench.md): relaxing frames taken from a run with a schedule.
- [Monte Carlo](guide/monte-carlo.md): swaps, transmutations and displacements between MD steps.
- [Large cells](guide/large-cells.md): cells too large for the GPU, split into tiles.

The integrators follow LAMMPS's fixes (equations, coefficients and step order). The table of all records, their
ensembles and where each one runs is in [integrators](reference/integrators.md).

## Models and physics

- [Models](guide/models.md): the MACE families and labels, charge and spin, `.loup` bundles, kernel plugins, the
  accuracy gate.
- [Dispersion](guide/dispersion.md): the D3 correction, its dampings, three-body term and long-range sum.

## Accuracy

Every model runs in float32 (`precision="float32"`, the only setting). LoupMD can compare its energy, forces and
stress with PyTorch MACE in float64 on rattled copies of your structure before a run (`check="gate"`,
`loupmd validate`). A quantity passes when LoupMD's deviation is at most three times MACE's own float32 deviation, or
below a small floor. The tensor-core GEMMs are used where the gate holds. See
[the accuracy gate](guide/models.md#the-accuracy-gate) and [precision](guide/models.md#precision).

## Interfaces

- [ASE](guide/ase.md): an ASE calculator and drop-in ASE classes with ASE's names and arguments, running on the
  engine.
- [LAMMPS](guide/lammps.md): `pair_style loupmd`, `pair_style loupmd/kk` and `run_style loupmd`, in the
  ML-LOUPMD package (GPL-2.0, not in the wheel).
- Python: `lm.md`, `lm.load`, `lm.calc` and the record classes of `lm.integrators`. See the [Python API](reference/api.md).

## Performance

- [Benchmark yourself](guide/benchmark.md): `loupmd bench` on your GPU, against the shipped reference.

## LoupGYM (training)

LoupGYM (`loupgym`) is the companion training package: pure-CUDA fine-tuning of foundation MACE models
(`loupgym finetune`) and automatic distillation of compact MD students (`loupgym distill`).

- [Overview](loupgym/index.md)
- [Fine-tuning](loupgym/finetune.md), [distillation](loupgym/distill.md), [active learning](loupgym/active.md)
  (experimental), [CLI and Python API](loupgym/reference.md)

## Reference

[Command line](reference/cli.md) (generated from the parser), [Python API](reference/api.md),
[integrators](reference/integrators.md), [models](reference/models.md), [output files](reference/output.md),
[environment variables and caches](reference/environment.md), [errors](reference/errors.md), and the [FAQ](faq.md).

For work on LoupMD itself, see [development](development.md).
