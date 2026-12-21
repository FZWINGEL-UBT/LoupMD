# V49 Cavity: trained numerical checks

**Revision 1 passed 9/9 numerical and 9/9 graph/eager cases on each of sm86 and sm89.** Both used the same eight seed-42 TRAIN smoke EMAs (A–H, 40 updates each) and fresh two-head G EMA (4 updates, not the continuation). These checks establish implementation agreement on the fixtures, not a held-out score, sanitizer result, trajectory qualification or screen release. See the [architecture](F4_CONTRACT.md) and [training protocol](F4_SCREEN.md).

## Why the first release failed

On `95acd5efa01a` **all nine** independent checks failed, starting in local features, despite 9/9 graph/eager passes. Two interior quintic pieces on each half ran in the wrong direction. The six weights at a knot were `[1,1,26,66,26,0]/120` instead of `[1,26,66,26,1,0]/120`; shifting the active window gave discontinuous global coefficients. The [invalid release](f4_invalid_95acd5efa01a.json) is preserved (failed numerical exit SHA-256 `037addbb894c4a0d41c3980bfb0547f0e93c17bd8a1e286eb13ddbf6765679bf`). Revision 1 corrected the orientation, changed the checkpoint tag and refit from scratch. No old weights were relabeled.

The [knot check](../../tools/loup_f3r_screen/f4_knots.cuh) compares production values, slopes and tangents with an independent truncated-power basis at 134 points per precision. It checks all 24 global coefficients through derivative four at 18 interior joins and both endpoints. Peak point errors were 1.87e−15 (FP64), 9.88e−7 (FP32); peak fourth-derivative discrepancies were 2.36e−14 and 8.10e−6 respectively. This tests the spline itself, not fourth-order smoothness of the cutoff envelope.

## Independent evidence

The [CPU oracle](../../tools/loup_f3r_screen/f4_oracle.cuh) enumerates periodic neighbors separately, uses Cox–de Boor splines and differentiates scalar energy. Its [operator](../../tools/loup_f3r_screen/f4_operator.cuh) sums explicit ordered query–key pairs, excluding only the query image, and solves ridge regression in neighbor space with actual drop-one recomputations. The [checker](../../tools/loup_f3r_screen/f4_check.cu) compares intermediates as well as outputs. Counts below are **per device**; errors are maxima across both, in native eV/Å units (E and virial in eV), not a claim of bitwise identity.

| Probe | Count | Worst discrepancy |
|---|---:|---:|
| Learned E / Cartesian F / six strain-derived virials | 319 / 5,352 / 1,914 | 1.14e−13 / 3.20e−14 / 4.55e−13 |
| Packet / ridge / K / inverse D | 319 traces, 304 explicit deletions | 1.18e−14 / 3.04e−15 / 2.89e−15 / 6.67e−16 |
| Parameter directional FD, E / force / stress seeds | 4,536 total | 5.87e−9 / 4.45e−9 / 5.80e−11 scaled |
| Active FP32 vs FP64 gradient blocks | 2,248 | 4.81e−4 relative L2; largest absolute signed mean 4.90e−7 |
| Masked/reordered graph replays vs eager | 18 | 4.45e−16 gradient |
| Orthogonal transforms, translation, permutation and periodic reimaging | 27 | E 5.33e−15, F 6.22e−15, virial 2.85e−14 |
| One-sided learned force at 0.8, 1.9, 42/19, 4.2 and 6 Å | 45 | 1.67e−10 eV/Å |

FD uses normalized parameter directions, Richardson differences at 0.001 and 0.0005 and independent geometric tangents for the mixed terms. Require `abs(AD−FD)/max(1e−4,abs(FD)) < 1e−6`. Active blocks require nonzero FP64 norm and `norm(delta) <= 5e−4*norm(g64)+1e−7`; the largest fraction of that allowance was 39.6%. Signed means project each difference onto `sign(g64)` before averaging. All 80 force/stress shift controls, unused-row leakage and isolated-site leakage were zero. Tests include empty neighbor rows, a single bond, disconnected fragments, self-images and compression to 292 neighbors (81 on ridge arms). The fixed repulsive core is checked separately; total force at 0.8 Å was outward. The 4.2 Å bridge cutoff does **not** require the whole learned force to vanish; 6 Å does.

## What the angular probes distinguish

The [geometry fixtures](../../tools/loup_f3r_screen/f4_geometry.cuh) check identities and null paths, not a preferred magnitude or sign of learned torque. Examples below use the single-head sm86 fits.

- **Cube and prism.** Swap Ti/O parity on eight corners at radius 3.75 Å around Si with a fixed Sr query at 1.83 Å along `+++`. The signed projection cancels through degree two but sums to 40/9 against P3. In G, raw leakage was 2.78e−17, the degree-three power change 9.71013e−4 and even/odd contrast changes 5.55e−17 / 0.0374911. Whole-cluster energy differences alone do not isolate that path. Two triangular rings at radius 5.5 Å, twisted 0–60° in 15° steps, gave the expected normalized powers `10(1+cos(3φ))/3` and `(119−70cos(3φ))/9` at degrees three and four.
- **Through a central atom.** Sr at zero, Ti at x = ±3.3 Å and one or two diametric O per end at x = ±5.4 Å, transverse radius 3.1 Å. Only parent–center and parent–terminal edges exist. Rotating the right end by `θ = 0, π/(2n), π/n` tests the center cross term `cross(0) cos(mθ)` for spin m = 1, 2 in E/F/G. At n = 2 spin one cancels; E/F/G midpoint torques were +1.39e−7, −1.25e−8 and +4.31e−7 eV/rad. A–D and H were null here: H's projected overlap is not transverse transport across the center.
- **Direct parent bond.** For n = 3, 4 remove Sr, put Ti at ±1.8 Å and n equally spaced O per end at ±4.6 Å, radius 2.3 Å. No parent sees the opposite terminal group. The ring cancels lower spins. A–G were null; H's projected scalar changed by 2.93e−5 and 3.70e−6 between endpoints, with midpoint torques −2.55e−3 and +6.32e−4 eV/rad. The checker compares analytic torque with energy FD, opposite-end balance, and the degree-n midpoint identity. Null tests require both absolute torque and energy change below 1e−11 in native units.

## Reproduction and pins

Use the [revision-one mechanical manifest](f4_mechanical.rev1-26377216ed93.json) (SHA-256 `90af3519025f9cdb5699fbe96a1da9d0919853ff365a892ee8d575121e945c61`) for fit and checkpoint bindings. Scoped source tree `26377216ed93a954288b43146b81e5b11198a2c3`, archive SHA-256 `ea4eeba0e5affc00494a3134c67eae0b20f60ea5ff260b9a061437bcc8a76558`, package sums SHA-256 `8da95c2821c3a6844fdfba03b2a70c97db1f4a7d922a74694a4cc33f9c74812d`.

| Device | `f4_check` SHA-256 | Numerical and graph/eager `exit.json` SHA-256 |
|---|---|---|
| RTX A4000 sm86 | `783b9e59b66905cb5e0f10d612f4e4ccd9e23b301733c48504d906b26fbf7782` | `c32a219d14c05bdbb1660734bb2e3663592a2e9c55be7813ab058d5af2277c5d` |
| RTX 4000 Ada sm89 | `276a22115f3924c691d115b23c33e86c058340ecbfd19945787fa12aebe1b3e3` | `041c58f3645818acb0e3c7f7cbe662e797467e9d3a6d91c4959497b5c8a5930d` |

Use the [private reproduction procedure](F4_SCREEN.md#private-reproduction) for `$R`, `$pkg`, `$SM`, loader, fresh idle admission and guard. Authenticate the checker and both checkpoints before and inside the authorized group. The following is the **argument vector**, not a standalone launch. Use `name=F4${arm}-C-16384-42` in G,A,B,C,D,E,F,H order, then `arm=G` and `name=F4G-mixed-42`.

```bash
fit=$R/smoke/$name
cmd=("$pkg/src$SM/tools/loup_f3r_screen/f4_check" "$arm" "$fit/epoch-0.loupf" "$fit/final.loupf")
```

Require exit 0 and `f4_check PASS` for every case, retaining per-case logs and hashes. The two private `loup-f4-check-rev1/{coraline,leeloo}/exit.json` receipts bind the respective admission, loader, checkpoint and output records. Both sets of file digests and the identical input bindings were independently checked on CPU.
