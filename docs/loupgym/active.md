# Active learning (experimental)

`loupgym.active` closes the loop between a distilled student (FastLR-SK, `arch=ilmlip`), its teacher (a
fine-tuned foundation model) and DFT. It chooses which frames get DFT labels, fine-tunes the teacher on them,
distils the student again, and stops when random audit frames show that the student meets a force target
against DFT, or when more labels stop helping.

The status of this package: the loop runs end to end on the CPU over pluggable back ends, it is tested on a
synthetic twin, and its LoupDFT labeller has labelled a real cell (8-atom silicon), agreeing with Quantum
ESPRESSO to 1e-5 eV/A in the forces. The real teacher and student back ends
(`loupgym.finetune`, `loupgym.auto_distill`) are wired but have not run a campaign yet; there is no
`loupgym loop run` command for them yet.

## Three models, three errors

Every round labels some frames drawn uniformly from the student's production MD before any model sees them
(the **audit** share). On those frames the loop measures, with intervals from a block bootstrap over
trajectories:

- `e_SD`: student against DFT, the number that matters;
- `e_TD`: teacher against DFT;
- `e_ST`: student against teacher.

When `e_TD` is the larger part, the next round buys DFT labels; when `e_ST` is, it changes the student's
training (teacher labels, harvest, then a slower speed preset) and buys only the audit share.

## Pieces

| Module | What it does |
| :--- | :--- |
| `frames` | frame hashes (species, positions to 1e-6 A, cell, periodicity) and tags: trajectory, stratum, condition, time |
| `protocol` | the labelling protocol and its hash (physics and pseudopotential file hashes, not paths); acceptance checks of a label |
| `store` | an append-only label store, one record per frame and protocol: `ok`, `failed` (two tries) or `rejected` |
| `labellers` | `Labeller.label(frames) -> records`: `replay`, an in-process function, and `loupdft` (a worker process in LoupDFT's environment) |
| `novelty` | per-atom leverage of foundation features against the labelled set (`trigger_scores`) |
| `errmodel` | `e_hat^2 = a^2 spread^2 + b^2 min(1, c leverage) e0^2`, fitted on out-of-fold errors, calibrated by split conformal on audit frames |
| `select` | routing and plausibility, the batch's audit / targeted / coverage shares (60/25/15 by default) with the posterior discount |
| `audit` | `e_SD`, `e_TD`, `e_ST` with studentized block-bootstrap bounds; the conformal factor |
| `controller` | the next round from the audit: DFT, student, or stop (two rounds running below the target, a floor, the budget) |
| `teacher`, `student` | the committee (K fold members and one on all labels); the student's training set with DFT weight 3 and soft teacher weights |
| `explore` | the student's own MD through the strata, tagged frames |
| `loop` | `Campaign`: round 0 and round r over all of the above |
| `twin`, `bench` | the synthetic twin and the replay benchmark |

## The replay benchmark on the synthetic twin

```bash
loupgym loop bench --seeds 0,1,2,3,4,5 --arms all --batch 16 --cap 192 --preset accurate \
    --taus 5,2,1 --stop-target 2 -o loop_bench
```

The twin is a Ni-Cu alloy in 32-atom cells with an EAM potential as "DFT". Its zero-shot teacher has small pair
offsets and a density bias that grows away from the bulk density, so it is wrong most next to divacancies and
in strained cells. Teachers are linear corrections on local features, students linear models on smaller bases
(`fast50`, `balanced`, `accurate`). The arms:

- **S0**: random frames, the student on DFT alone;
- **S1**: random frames, teacher fine-tuned, student distilled;
- **S2**: label-free coverage;
- **S3**: the loop; with ablations `S3-no-errmodel`, `S3-no-committee`, `S3-mean`, `S3-hard`, `S3-no-audit`.

Each arm's learning curve is the student's force RMSE against the truth on a large independent production set.
`B*(tau)` is the number of labels at which a curve first reaches `tau`; the DFT saving factor is
`DSF = B*_S1 / B*_S3` per seed, given as a geometric mean with a bootstrap interval over seeds.

What it showed over six seeds (30 November 2026, batch 16, `accurate`): S3 reached 1-5 meV/Å with 16-41
labels, where S1's distilled students stayed at 3-47 meV/Å until the DFT-only fallback took over at 100 labels.
Most of that came from the soft weights of teacher labels (without them the saving factor falls from about 5 to
1.2-1.6): a teacher fine-tuned on few frames is badly wrong on frames unlike them, and the error model finds
them. With the controller, 24 of 24 runs stopped either on the target with the true error below it or on the
floor rule, and the error model's 90% bound covered 0.895 of audit atoms once calibrated.

The twin tests the machinery: selection, audit, calibration, the stop rule. It does not stand in for the
student's appetite for data. Its students have 40-70 parameters, which a few dozen DFT frames determine, so S0
reaches the student's floor about as fast as any arm there. FastLR-SK has some 10^5 parameters and needs the
teacher's labels; the DSF that counts comes from real data (the plan's M0).

## Labelling with LoupDFT

```bash
loupgym loop label --frames frames.extxyz --protocol protocol.json --store labels \
    --loupdft-root /path/to/LoupDFT
loupgym loop status --store labels
```

`protocol.json` holds the `Protocol` fields (code `loupdft`, `xc`, `pseudopotentials` as `[element, path]`
pairs, `ecut_ev`, `kpts` or `kspacing`, `smearing`, `spin`, `d3`, `scf`). The worker runs in LoupDFT's own
environment (`--python`, default `~/environments/loupdft/bin/python`), keeps the calculator along a trajectory
so the SCF restarts warm, tries a frame twice (the second time cold, with twice the SCF iterations) and writes
one line per frame. `--prefix` puts the worker behind a GPU reservation or `ssh`; `--write-only` writes the job
folder for another machine, and `--read-job` reads it back. Frames already in the store under the same protocol
hash are skipped.

D3 is computed apart from the SCF and kept in the record (`energy_d3`, `forces_d3`, `stress_d3`), so the student
can be trained without it and get the built-in dispersion term instead.
