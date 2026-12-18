# V45: a T-only comparison against signed E24

This conditional experiment admits **one new treatment only**, CT. It does not replace the [original architecture-by-data comparison](ROTATE.md), add CF, refit either control or change the H72 diagnostic. It cannot turn H72 into evidence that another architecture won E24.

**CPU admission:** [commands](ct_e24_prepared.json) `b6e2b71060679ddc055490a6cfcf195f1431f82504f474bbbf9e9565a00a3e19` · [input order](ct_e24_frozen.json) · [binary identities](ct_e24_build.json) · [independent numerical checks](HIGH_CHECKS.md). The [CT reader](../../tools/loup_f3r_screen/ct.py) verified the six old T controls, the initial live/EMA prefix of all three C smokes, every high-role group and mixer row active after fitting, and 18/18 independent lift cases at source pin `7f46f5007c9b6231160b0e00c54768690d79ae02`. These are admission checks, not E24 training results.

## Independent decisions

**No numeric win or physical qualification.** In the [signed development report](ct_development_e24.json), CT − RT general and rare force RMSE were −5.85 and −7.99 meV/Å. The rare improvement misses the −10 margin. Against BT, general and rare improve by 2.32 and 2.04 meV/Å, but low and validation-low worsen by **1.06 and 1.90 meV/Å**. Uncertainty spanning zero does not meet the no-worsening rule.

The [signed physical test](PHYSICS_CT_E24.md) passed 12/12 nominal and contact controls. Only **3/6** starts passed through 200 fs or through 10 ps, all STO-40. Si12O4 first exceeded 0.02 meV/atom after **3, 2 and 2 fs** (seeds 42–44). CT improved on RT but missed the BT comparison on STO median and Si12O4 worst peak. Passing a separate STO timing gate cannot reverse this result.

## Training result — 18 December 2026

[Signed CT report](ct_e24.json) `75d038d5737ae6912d6b8259a2f436a6565ccd99c4905291d998db92d6afffe0` · [72 epoch rows](ct_e24.csv) · [original RT/BT rows](rotate_e24.csv).

**Three completed CT fits, no replacement controls.** All three had the exact commissioned V45 epoch-zero identity, including both BT prefixes. All six high-role groups changed in live and EMA, and all 64 high-mixer rows became active in both. The `ACE backbone=1` and `ACE high=1` paths engaged. For every CT epoch, the seed, device, head schedule, structure count, parent and frame hashes, atom and edge counts matched the archived T arms. All terminal files were byte-identical to their saved epoch 24. Across CT: 294,912 optimizer updates, 75,497,472 presentations, 72 retained checkpoints plus three initial states. No restart or checkpoint selection.

| Seed | Host | Atoms | Edges per list | CT native / wall (s) | CT / BT native | CT / RT native |
|---|---|---:|---:|---:|---:|---:|
| 42 | trillian | 304,010,124 | 7,859,288,362 | 638.104 / 696.563 | 1.056 | 1.185 |
| 43 | leto | 304,003,071 | 7,858,925,554 | 516.612 / 577.137 | 1.051 | 1.171 |
| 44 | leeloo | 304,014,026 | 7,859,217,718 | 507.326 / 564.631 | 1.046 | 1.173 |

The three independent guards started between 15:32:41 and 15:32:43 CET after H72 evaluation handbacks. All exited successfully by 15:44:27. The complete CPU audit signed at 15:44:56. Peak trainer RSS was 132,205,296 KiB. Timings are trainer measurements, **not** MD costs. They span separate builds and separate runs on matching devices.

At the three-way minimum clock, all seeds use **RT24 / BT21 / CT20**. The first column below is the clock limit and also the time attained by RT. The other columns are the latest whole checkpoint times not exceeding it.

| Seed | RT24 (s) | BT21 (s) | CT20 (s) |
|---|---:|---:|---:|
| 42 | 538.420068 | 528.789878 | 531.238439 |
| 43 | 441.356456 | 429.875848 | 430.381556 |
| 44 | 432.615219 | 424.568720 | 422.691122 |

At this cutoff, RT has completed the learning-rate schedule and BT and CT have not. The **primary** comparison remains RT24 / BT24 / CT24. Training evidence cannot determine held-out accuracy, qualification or whether an early physical failure has been resolved.

## Fixed controls

* Reuse the [signed original 24-epoch training](rotate_e24.json) (`02a1b04972cdffcd209fea6d06418ed5a5f9a63f4d1bd5acccc3150d404900b5`) and the [unchanged draw proof](rotate_proof.json). Keep the original BT and RT commands, models and times. The independent [development decision](DATA.md) and physical checks remain separate. No locked examples or new labels are admitted.
* Run CT-42 on trillian, CT-43 on leto, CT-44 on leeloo, each on the original seed's GPU and driver. Each command is its BT command with only the executable path changed to the separately qualified V45 build and `--ace-high 1` appended. Both ACE switches must be on. Keep the original initial G checkpoint and 24-epoch continuous warm cosine, centered blocked SOAP, EMA, optimizer seeds, normalization and loss. Save epochs 0–24, retain all failures and require byte equality of the final and epoch-24 files. No restarts, best-epoch selection, support changes or budget tuning.
* Exactly 98,304 updates on 25,165,824 presentations per seed. The new trainer must reproduce the historical T draw, ordered parent hash, atom counts and both graph counts **every epoch**. The frame hash selects the same UID and mandatory/low slots under the same signed census. Compare the three final EMAs at the full budget. As a sensitivity, take the latest saved epoch **at or below the minimum terminal native train seconds of RT, BT and CT** per seed. Do not reuse the four-way cutoff, interpolate, or extrapolate. Whole-epoch truncation is not a shorter completed schedule. The old RT/BT train times from the [epoch ledger](rotate_e24.csv) are 538.420068/604.404814, 441.356456/491.360637 and 432.615219/485.150629 seconds. Wall seconds include graph construction, validation and snapshot writes. These are historical paired controls, not simultaneous timing experiments.

## Admission and evidence

The CPU wrapper `tools/loup_f3r_screen/ct.py` uses the independently approved rotation release, revalidates the frozen E24 reader and controls, and requires a distinct signed native package. The 805,819-parameter V45 lift must preserve **every** one of the prior BT seed's 778,123 live and EMA values and the original species, head order, E0 and normalization. The additional 83 × 8 × 34 role parameters must be initialized identically between live and EMA; the 64 × 80 output mixer must initially be exactly zero. Native smoke controls must confirm initial numerical equality within predeclared roundoff, nonzero mixer movement and engagement of all six role families. Require changes in each role family and both the live and EMA mixer at the terminal fit; this does not assert nonzero derivatives for angular orders unavailable to a species.

Independent numerical, activation, smoke-cost and H72 evidence, explicit authorization and fresh idle guards are prerequisites, not consequences of CPU preparation. The independent lift must pass for every seed on the odd seven-site, STO40 and Si12O4 controls at nominal and close contact: absolute B/C energy, force, virial and stress discrepancies each strictly below 1e−11 in eV, eV/Å, eV and eV/Å³ respectively. On the active gradient fixture, E/F/S require zero high-chemistry gradient at lift and nonzero finite mixer gradient.

Use a separate private `/mnt/homes/zwingel/loup-f3r-ct-e24` with the signed E24 reader, draw and dependency bundle and links to the `backbone45` native release. All temporary files and caches stay in that root. The prior RT/BT roots remain read-only. CPU `prepare ROOT NATIVE_SHA SHA256_OF_SHA256SUMS INDEPENDENT_LIFT_SHA256` binds commands, snapshots used at lift, binaries and reference identities. Guard `fit ROOT PREPARED_SHA` per station. Only after all three complete, CPU `report ROOT PREPARED_SHA` checks exposure, operator engagement and clocks and signs `results/ct_e24.{json,csv}`. This ledger contains **only** the three new CT fits, with three-way clocks and the prior training digest. Internal 512-frame-per-head validation monitors are not development scores or technical qualification.
