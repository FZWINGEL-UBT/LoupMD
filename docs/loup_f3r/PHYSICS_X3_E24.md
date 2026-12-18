# X3: separate 3M companion physical gates

**X3 does not qualify.** This secondary V42 treatment swaps the tail of the additional static training rows for supplementary dynamic labels at the same pool size. It does not change the [primary M3/M5 study](PHYSICS_SCALE_E24.md). X3 passes 3/6 starts through 200 fs and 1/6 at 10 ps, matching M3’s counts but not its passing seed: only STO-40 seed 42 passes X3, versus seed 43 for M3. All three Si12O4 starts cross at 2 fs. Their absolute 10 ps peaks decrease versus M3 only at seed 43.

## Every-step physical energy

Unchanged [MD commands and geometry files](PHYSICS_PREP14_E24.md#reproduction-and-retained-hashes) and [G build](PHYSICS_CURATED_E24.md#replay-and-retained-hashes). Periodic frame 0, MatPES geometry only, graph on, 0.5 Å skin, 300 K initial velocities (seed 42 for every fit), undamped 1 fs velocity Verlet. Signed physical energy change at the largest absolute excursion from step 0, meV/atom @ step in fs. First = first absolute excursion >0.02. The 200 fs prefix and the 10 ps gate use the same path. Each log has 10,001 consecutive endpoints. PE + KE differences reconstructed from printed energies agree with native dE within 4.26e-8 meV/atom. All peaks, final changes, gate decisions and exit codes agree.

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---|
| X3-42 / STO-40 | 0.013262907 @ 174 | — | 0.017535743 @ 5110 | 0.0095859045 | 388.4 | PASS |
| X3-43 / STO-40 | 0.013019385 @ 148 | 1679 | 0.024071313 @ 1689 | -0.00026798881 | 377.9 | FAIL |
| X3-44 / STO-40 | 0.013304251 @ 11 | 6618 | 0.023408546 @ 6660 | 0.011516852 | 365.4 | FAIL |
| X3-42 / Si12O4 | -0.12416459 @ 171 | 2 | -0.8849879 @ 3796 | -0.16569003 | 3620.9 | FAIL |
| X3-43 / Si12O4 | -0.087838952 @ 70 | 2 | -0.5064753 @ 9491 | -0.048346645 | 3435.2 | FAIL |
| X3-44 / Si12O4 | -0.13659555 @ 94 | 2 | -0.84736692 @ 7473 | -0.027737287 | 3568.1 | FAIL |

Sampling every 250 fs would miss both STO-40 failures. Si12O4 reaches 1812–1985 K by 200 fs; these are not equilibrated 300 K comparisons. No retries, retuning or FP64 path attribution.

## Numerical controls

**6/6 nominal and 6/6 separate 0.8 Å perturbations passed.** Native scale-dependent FP64 precision limits, production force-component and six-strain comparisons against FP64 energy derivatives, and rotation/reflection checks were unchanged. Only the original geometries entered MD. Absolute maxima in eV/atom, eV/Å and eV/Å³:

| Geometry | FP64 ΔE / force RMSE / max ΔS | Net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 2.4937e-7 / 8.9578e-7 / 7.0162e-8 | 5.1881e-8 | 1.3582e-6 / 7.03202e-8 | 9.24338e-8 / 1.32857e-6 / 3.49371e-8 |
| Contact | 3.7163e-7 / 6.6307e-6 / 1.5057e-7 | 3.1323e-7 | 5.22794e-5 / 1.5059e-7 | 3.25381e-7 / 4.48285e-6 / 6.15168e-8 |

## Replay and retained hashes

Guarded idle leeloo, RTX 4000 Ada 595.99.02. Pin `fe1c4d6c62a9da08246b85798f6c6236d0ad9bad`, binary `/mnt/homes/zwingel/loup-f3r-md/angular-e24-fe1c4d6c62/build/loup_f_md/sm_89/loup_f_md`. Under `/mnt/homes/zwingel/loup-f3r-x3-e24/runs/<fit>/`, `final.loupf` matched the signed trainer report and epoch 24 bytes (98,304 updates, 25,165,824 presentations per fit). Verified frozen data arguments, fit manifests, release and boundary hashes, and byte identity of each epoch 0 with its matching G initialization. All three terminal EMAs had nonzero site feedback. Runtime banners confirmed only the site joint enabled; angular transport and both post-P14 joints were off.

In `/mnt/homes/zwingel/loup-f3r-md/x3-e24-fe1c4d6c62/` run `sha256sum --check receipt.sha256` and `sha256sum --check validated.sha256`. These cover guard logs, nominal/contact/NVE logs, statuses, analysis, binary, geometries, checkpoints and signed trainer identities. SHA-256:

```text
3e023c41191161db0775ccbf3db96132cc908d2c4392113a7096f945e7e90a23  receipt.sha256
4dbdc4a5635fb594fba0e99960615e2a0ed396043820520ca01c9f1166c25144  results/x3_e24.json
255de4d5a1a55afc878642807a7f516ddd7abda0457c4f197aaee7e1fe1d9e66  loup_f_md
51cdc9409a07f480eb9d1425f3fa2e161c89e0afa782412307fed7ffbd8efc11  X3-42
042e900baf5d02f876e14b7236003a52ed5dac2ee09f0fb7b38276f8a9ec8670  X3-43
beb5ed51f8f9d312d1ca8df068af9c81abfba1d82a50c33c55ea7e76968602fa  X3-44
```
