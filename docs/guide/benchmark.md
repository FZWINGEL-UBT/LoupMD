# Benchmark on your machine

`loupmd bench` times MD steps with a model on fixed systems and prints ms/step, us per atom-step and ns/day. Start with
a short look, then the default suite:

```bash
loupmd bench --model omat0-medium --quick
loupmd bench --model omat0-medium --json bench.json
```

## Before you run

The GPU must be idle. `loupmd bench` refuses to time when another process is computing on the GPU, or when
nvidia-smi reports more than 20% utilisation before the run (the lowest of three readings taken 0.3 s apart). Under
WSL, nvidia-smi lists no processes, so the utilisation check is the one that applies there. `--force` times anyway;
the record then names what was on the GPU, and a warning is printed.

## Choose what is timed

| option | default | meaning |
|---|---|---|
| `--model MODEL` | required | a label (see `loupmd models`), a checkpoint path or a URL |
| `--suite NAME` | `standard` | `standard`, `quick` or `families` (see below) |
| `--quick` | off | short for `--suite quick` |
| `--system NAME` | none | time this system instead of a suite; repeatable |
| `--protocol NAME` | the suite's | `standard`, `fastmace` or `quick` (see below) |
| `--device N` | `0` | the GPU index |
| `--force` | off | time even if the GPU is in use |
| `--compare mace` | none | also time mace-torch on the same structure; repeatable |
| `--json FILE` | none | write the record (schema `loupmd.bench/1`); `-` writes it to standard output |
| `--ab SIDE ...` | none | development: A/B comparison of environment settings (see below) |

For a model that is not in the label table, or is in a file outside `LOUPMD_MODELS`:

| option | meaning |
|---|---|
| `--head NAME` | the head of a multi-head model (MH-1) |
| `--checkpoint PATH` | the file of a label, when it is not in `LOUPMD_MODELS` |
| `--sha256 HEX` | the stated hash of a file that is not in the label table |
| `--trusted` | load a file outside the label table without a hash |
| `--download` | download a label's checkpoint if it is missing |

## Suites and systems

| suite | systems | atoms |
|---|---|---|
| `standard` (default) | `NbCl5 3x3x3`, `SrTiO3 10x10x10` | 1,944; 5,000 |
| `quick` (`--quick`) | `SrTiO3 6x6x6` | 1,080 |
| `families` | one system for the model's family: `SrTiO3 10x10x10` (MP-0, MPA-0, OMAT-0, MatPES, MH-1), `NaCl 3x3x3` (POLAR-1), `water 216` (MACE-OFF, MACE-OMOL-0) | 5,000; 216; 648 |

`--system NAME` (repeatable) times named systems instead of a suite. The names are `NbCl5 3x3x3`, `SrTiO3 10x10x10`,
`SrTiO3 6x6x6`, `NaCl 3x3x3`, `water 216` and `water 216 2x2x2` (5,184 atoms).

`SrTiO3` and `NaCl` are generated in code, and the water box ships with the package. `NbCl5_R2SCAN.cif` is not shipped
with LoupMD: put it in a folder and name that folder in `LOUPMD_BENCH_STRUCTURES` (several folders are separated as
`PATH` is). Without it, run a suite that needs no file, such as `--quick`.

## What is timed

Each system runs Langevin dynamics in the engine's own loop: 300 K, 1 fs, friction 0.01/fs, a neighbour-list skin of
0.5 A, and starting velocities from a Maxwell-Boltzmann draw with seed 42. After the warm-up steps the steps run in
blocks, and the result is the median of the blocks' ms/step.

| protocol | warm-up steps | blocks | steps per block | use |
|---|---|---|---|---|
| `standard` | 100 | 6 | 256 | the default for `standard` and `families`; the numbers of the shipped references |
| `fastmace` | 300 | 4 | 300 | comparisons with FastMACE's published tables |
| `quick` | 50 | 2 | 128 | the default for `quick`; one short look |

The bundle is loaded before the timing starts (a bundle missing from the cache is exported and cached in
`<cache root>/bundles/` first), and the timed loop writes nothing. The timing is the engine
alone. An `lm.md` run adds its output and uses its own timestep (0.5 fs by default) and an automatic skin, so its
step time differs from a benchmark's.

## Reading the table

| column | meaning |
|---|---|
| `ms/step` | median over the blocks |
| `us/atom-step` | ms/step per atom, in microseconds |
| `ns/day` | simulated time per day at the protocol's timestep |
| `spread` | (largest - smallest block) / median |
| `T / K` | the temperature at the end; it should be near 300 K |
| `dangerous` | always 0. The engine checks the neighbour list at every step and rebuilds it before a force call could use a stale one; the column is kept for the record's format |
| `status` | `ok`, or `UNSTABLE` when the temperature is not finite |

An `UNSTABLE` row is not a valid timing, and the command exits with code 1.

## Comparing with the shipped references

The package ships `loupmd/bench/reference.json`: timings measured with `loupmd bench` itself. Each entry names the GPU,
the model file's SHA-256, the system, the protocol, the library build and the day. When a row matches an entry on all
four of GPU name, model hash, system and protocol, the table adds `reference` and `ratio` (measured / reference) and
names the entry. The shipped entries are for the NVIDIA GeForce RTX 5060 Ti:

| model | system | protocol | ms/step |
|---|---|---|---|
| `omat0-medium` | NbCl5 3x3x3 | standard | 1.720 |
| `omat0-medium` | SrTiO3 10x10x10 | standard | 7.725 |
| `omat0-medium` | SrTiO3 6x6x6 | quick | 1.704 |
| `omat0-small` | SrTiO3 10x10x10 | standard | 4.276 |

A reference is a figure to compare with, not a promise. Another GPU model has no reference.

## Comparing with mace-torch

`--compare mace` also times mace-torch's ASE calculator (float32, on the GPU) under ASE's Langevin integrator, on the
same structure: 10 warm-up steps, then the median of 3 blocks of 20 steps. It needs the export extra
(`pip install 'loupmd[export]'`). The printed ratio is mace-torch's step time over LoupMD's. A comparison that fails
is recorded with its error and does not stop the benchmark.

## A/B comparisons

Two settings differ by a few percent at most, which is about the size of the noise between runs. `--ab` runs the same
benchmark once per side, each in a fresh process, in the order a b b a, so drift and run order count equally on both
sides. A side is a list of environment variables, `ENV=VAL[,ENV=VAL...]`, or `-` for the environment as it is:

```bash
loupmd bench --model omat0-medium --ab - LOUP_NO_HYBRID=1 --json ab.json
```

It prints every run, the mean ms/step per side and system, and each mean's ratio to the first side. With `--json` it
writes the record with schema `loupmd.bench-ab/1`.

- The child runs take the model, suite, system, protocol, device and loading options, but not `--compare`: a
  comparison is not made in an A/B run.
- Keep the GPU idle and the system the same for all runs.
- The engine stores its GEMM plans per GPU and library build, and the plan chosen can move small cells by a few
  percent. Give each side its own plan folder to measure that noise, for example
  `--ab LOUP_CACHE_DIR=D:/plans/a LOUP_CACHE_DIR=D:/plans/b,LOUP_NO_HYBRID=1` (use folders of your own, in your OS's
  path form).
- Check the final temperatures: a side that did not stay near 300 K timed different dynamics.
- Call a difference real only when it holds in both orders.

## The record

`--json FILE` (or `-` for standard output) writes the record, schema `loupmd.bench/1`: the LoupMD and library versions,
the time and device, the GPU's name, compute capability and driver, the model's label, file, SHA-256 and head, the
protocol, the suite, one row per system with every block's time, any comparisons, and the GPU processes and
utilisation seen before the run.

## Restrictions

- The `capacity` suite is refused: it times the tiled call, which this version does not have. Use `standard`,
  `quick` or `families`.
- `--suite families` needs a model of the label table, because its family chooses the system. For a checkpoint
  path, name the system with `--system`.
- A structure file that is not found is reported before anything is exported or run; set `LOUPMD_BENCH_STRUCTURES`
  as above.
- `--compare` is not carried into `--ab` child runs (see above).
- `--ab` is a development option; its sides are environment settings of the engine.
