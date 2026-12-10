# Active learning (experimental)

`loupgym.active` closes the loop between a distilled student (`FastLR-SK`, `arch=ilmlip`), its teacher (a fine-tuned foundation model) and DFT. Each round it chooses which frames get DFT labels, refits the teacher, distils the student again, and stops when random audit frames show that the student meets a force target against DFT, or when more labels stop helping.

The command-line tools cover the replay benchmark, DFT labelling into a label store, and the store's status. The loop itself has no command yet: `loupgym loop run` does not exist, and the real teacher and student back ends (`loupgym.finetune`, `loupgym.auto_distill`) are wired in but have not run a campaign.

```bash
# Replay benchmark on the synthetic twin
loupgym loop bench --seeds 0,1,2,3,4,5 --arms all --batch 16 --cap 192 --preset accurate \
    --taus 5,2,1 --stop-target 2 -o loop_bench

# Label frames with LoupDFT into a label store, then inspect it
loupgym loop label --frames frames.extxyz --protocol protocol.json --store labels \
    --loupdft-root /path/to/LoupDFT
loupgym loop status --store labels
```

Options of the three actions are in the [CLI reference](reference.md#loupgym-loop-experimental).

## Commands

| Action | What it does | Output |
| :--- | :--- | :--- |
| `loop bench` | Runs the arms (below) on the synthetic twin over the given seeds and reports learning curves, `B*(tau)` (the labels at which each curve first reaches `tau`) and the DFT saving factor `DSF = B*_S1 / B*_S3`. | `bench.json`, `runs.json`, `bench.md` in `-o` |
| `loop label` | Labels the frames not yet in the store under the protocol with the LoupDFT worker, one record per frame. | Records in `--store` |
| `loop status` | Counts of records per protocol hash and status. | Printed |

Arms of `loop bench`: `S0` random frames, the student trained on DFT alone; `S1` random frames, teacher fine-tuned, student distilled; `S2` label-free coverage; `S3` the loop. The ablations are `S3-no-errmodel` (the targeted share goes to coverage), `S3-no-committee` (no spread term), `S3-mean` (frame value by the mean rather than the top-k atoms), `S3-hard` (every teacher label at weight 1) and `S3-no-audit` (no random audit share). `--arms all` runs every arm.

The synthetic twin is a Ni-Cu alloy of 32-atom FCC cells with an EAM potential as "DFT". Its zero-shot teacher has small pair offsets and a density bias that grows away from the bulk density. Teachers are linear corrections on local features; students are linear models on small bases (`fast50`, `balanced`, `accurate`). Its results are in the [distillation records](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/validation/loupgym-distill-records.md).

## How a round works

Every round labels some frames drawn uniformly from the student's production MD before any model sees them (the **audit** share). On those frames the loop measures three errors, with intervals from a block bootstrap over trajectories:

- `e_SD`: student against DFT, the number that matters;
- `e_TD`: teacher against DFT;
- `e_ST`: student against teacher.

The round's DFT batch has three shares. By default the audit share is 15 % of the batch and at least 16 frames; the rest is split 60 : 25 between targeted and coverage frames (`SelectConfig.shares` is `(0.60, 0.25, 0.15)` for targeted, coverage and audit):

- **audit** frames are the uniform production sample above;
- **targeted** frames are picked greedily by value: the top-k atoms' stratum-weighted `e_hat^2`, divided by the frame's predicted DFT cost. After each pick the remaining atoms are discounted by the posterior update, so the batch does not pick the same environment twice;
- **coverage** frames are label-free, picked greedily by the largest posterior variance (leverage) of any atom, continuing the same posterior.

The controller then decides the next round from the audit frames:

| Finding on the audit frames | Next round |
| :--- | :--- |
| `e_SD`'s upper 95 % bound below the target in two rounds running, and validation passes | Stop: target reached. |
| `e_TD` at least `e_ST` | DFT round. |
| `e_ST` above `e_TD` | Audit share only, plus teacher labels, harvest and a capacity change (a slower speed preset when the student is capacity-limited). |
| Gain per 100 labels below 2 % of the error for two rounds | Stop: floor reached; the report names the part that sets it (teacher or student). |
| Label budget spent | Stop, with a report. |

The two-round rule is deliberate: a rule that stops at the first success is optimistic.

Within a round, the student is trained on its DFT frames at weight 3 (`dft_weight`) and on the pool frames labelled by the teacher at the teacher's soft weights.

## Labelling with LoupDFT

`protocol.json` holds the fields of the labelling protocol: `code` (`loupdft`), `xc`, `pseudopotentials` (`[element, path]` pairs), `pseudo_sha256`, `ecut_ev`, `kpts` or `kspacing`, `kshift`, `smearing`, `spin`, `hubbard`, `d3`, `scf` and `stress`. The protocol hash covers the physics and the file hashes of the pseudopotentials, not their paths.

The worker runs in LoupDFT's own environment (`--python`, default `~/environments/loupdft/bin/python`). It keeps the calculator along a trajectory, so each SCF restarts warm. A frame is tried twice: the second try starts cold with twice the SCF iterations. Frames that fail twice get a `failed` record; labels that do not pass acceptance get `rejected`. Frames already in the store under the same protocol hash are skipped.

`--prefix` puts the worker behind a GPU reservation or `ssh`. `--write-only` writes the job folder and stops, so the worker can run elsewhere, and `--read-job` reads the finished folder back into the store.

D3 is computed apart from the SCF and kept in each record (`energy_d3`, `forces_d3`, `stress_d3`). The student can then be trained without it and use the built-in dispersion term instead.

## Restrictions

- The loop runs on the CPU over pluggable back ends; there is no campaign command for the real teacher and student yet.
- `loop label` needs a LoupDFT checkout (`--loupdft-root` or `$LOUPDFT_ROOT`) and its Python environment.

## Code layout

| Module | What it does |
| :--- | :--- |
| `frames` | Frame hashes (species, positions to 1e-6 A, cell, periodicity) and tags: trajectory, stratum, condition, time. |
| `protocol` | The labelling protocol, its hash, and the acceptance checks of a label. |
| `store` | Append-only label store, one record per frame and protocol: `ok`, `failed` or `rejected`. |
| `labellers` | `Labeller.label(frames)`: `ReplayLabeller` (reveals stored labels, for benchmarks), `FunctionLabeller` (an in-process function) and `LoupDFTLabeller` (a worker process in LoupDFT's environment). |
| `novelty` | Per-atom leverage of foundation features against the labelled set. |
| `errmodel` | Error model of the form `e_hat^2 = a^2 spread^2 + b^2 min(1, c leverage) e0^2`, fitted on out-of-fold errors and calibrated by split conformal prediction on audit frames. |
| `select` | Routing and plausibility, and the batch's three shares. |
| `audit` | `e_SD`, `e_TD`, `e_ST` with studentised block-bootstrap bounds and the conformal factor. |
| `controller` | The next round or the stop, from the audit. |
| `teacher`, `student` | The committee (fold members and one model on all labels); the student's training set with weights. |
| `explore` | The student's own MD through the strata, with tagged frames. |
| `loop` | `Campaign`: round 0 and round r over all of the above. |
| `twin`, `bench` | The synthetic twin and the replay benchmark. |
