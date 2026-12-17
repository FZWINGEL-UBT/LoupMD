# E24: matched pre-P14 physical gates

**Neither arm qualifies at 1 fs.** Both pass 3/6 starts through 200 fs. At 10 ps fresh V35 (B0) passes 3/6 and pre-P14 V42 (P) passes 1/6. P improves the STO-40 peak for fit seed 42 but fails that cell for 43 and 44. Every Si12O4 start crosses the limit within 2–3 fs. The test uses only the six [primary final EMAs](PRETRAIN_E24.md) at update 98,304, not the noise-control repeat, intermediate epochs or locked labels.

## Every-step physical energy

Same protocol as the [short-fit study](PHYSICS_PREP14.md): fixed periodic cells, MatPES frame 0, 300 K initial velocities (seed 42 for every fit), undamped velocity Verlet, 1 fs. The signed value at the largest absolute excursion of `1000 × [(PE + KE)ᵢ − (PE + KE)₀] / N` is in meV/atom, `@` step in fs. First is the first **absolute** excursion >0.02. The 200 fs prefix and the 10 ps gate use the same trajectory, including both endpoints. All 12 logs contain 10,001 consecutive samples; recomputing from printed PE and KE agrees with native `dE_meV_at` within 4.26e-8 meV/atom. All peak, terminal, gate and exit-code checks agree (0 pass, 2 fail).

| Fit / cell | Peak through 200 fs | First | Peak through 10 ps | Final | Max K | 10 ps |
|---|---:|---:|---:|---:|---:|---|
| B0-42 / STO-40 | 0.013495859 @ 12 | — | 0.019536694 @ 892 | 0.0030896518 | 364.1 | PASS |
| P-42 / STO-40 | 0.013122866 @ 11 | — | 0.01648325 @ 580 | 0.0042714019 | 363.5 | PASS |
| B0-43 / STO-40 | 0.012649568 @ 10 | — | 0.019448898 @ 7290 | 0.0019524561 | 368.7 | PASS |
| P-43 / STO-40 | 0.013363294 @ 10 | 3994 | -0.02027514 @ 3995 | 0.0067281559 | 374.6 | FAIL |
| B0-44 / STO-40 | 0.012977564 @ 11 | — | -0.019481513 @ 7386 | 0.0068605014 | 367.7 | PASS |
| P-44 / STO-40 | 0.013036271 @ 11 | 3310 | 0.022390961 @ 4319 | 0.0051404393 | 351.7 | FAIL |
| B0-42 / Si12O4 | -0.10795082 @ 127 | 2 | -0.73596544 @ 3467 | -0.035927638 | 2947.1 | FAIL |
| P-42 / Si12O4 | -0.10109763 @ 126 | 2 | -0.73572969 @ 5699 | -0.066263063 | 3058.1 | FAIL |
| B0-43 / Si12O4 | -0.10909928 @ 100 | 2 | -0.54992823 @ 4611 | -0.0058607638 | 2932.6 | FAIL |
| P-43 / Si12O4 | -0.090397283 @ 88 | 2 | -1.104104 @ 2715 | -0.15294369 | 3156.0 | FAIL |
| B0-44 / Si12O4 | -0.11669377 @ 166 | 2 | -0.57341839 @ 4309 | -0.03165363 | 3069.3 | FAIL |
| P-44 / Si12O4 | -0.10942271 @ 66 | 3 | -0.49268283 @ 5751 | -0.061739545 | 3447.2 | FAIL |

Sampling every 250 fs would miss both STO-40 failures (absolute peaks 0.015195729 and 0.012279626). Si12O4 is not an equilibrated 300 K trajectory: by 200 fs temperatures span 1630–1973 K. These starts test the specified geometries, not reference labels or equilibrium transfer. No E24 path-work decomposition or FP64 dynamics was run; the earlier short-fit attribution does not transfer.

## Native numerical controls

All 12 nominal and 12 separate 0.8 Å perturbations pass the original checks, including rotations and reflections. Maxima across starts below use eV/atom, eV/Å and eV/Å³ for energy, force and tensile stress respectively. FD checks the selected production force component and six strain derivatives against FP64 energy. No contact geometry enters the trajectories.

| Geometry | FP64 ΔE / force RMSE / max ΔS | Max net force/atom | FD ΔF / max ΔS6 | O(3) ΔE / force RMSE / max ΔS |
|---|---|---:|---|---|
| Nominal | 3.7558e-7 / 1.2174e-6 / 7.8256e-8 | 5.7938e-8 | 2.48234e-6 / 7.83265e-8 | 1.55909e-7 / 1.32568e-6 / 5.07275e-8 |
| 0.8 Å | 5.9248e-7 / 1.2428e-5 / 2.3311e-7 | 3.0318e-7 | 9.5185e-5 / 2.33144e-7 | 4.07905e-7 / 1.60427e-5 / 1.47917e-7 |

The native limits are scale-dependent: e.g. the largest contact FP64 force and stress differences (B0-42 STO-40) compare to 3.7278e-5 and 6.0934e-7, not constant floors. No threshold was changed.

## Reproduction and retained hashes

Guarded idle leeloo, RTX 4000 Ada, driver 595.99.02. Shared `loup_f_md` pin `27631295837f4ecd09a4d9ff91a757e8063f4026`, sm_89 analytic P14-SIMT8 FP32 with graph enabled. For each pair, verified training manifests, seed, 24-epoch work, byte equality of `final.loupf` and `epoch-24.loupf`, versions 35/42 and nonzero P amplitudes. Runtime banners confirmed only P enabled site joint; both post-P14 switches were off.

Under `/mnt/homes/zwingel`, set `md=loup-f3r-check/prep14-2763129583/build/loup_f_md/sm_89/loup_f_md`, `ck=loup-f3r-e24/runs/<fit>/final.loupf`, `xyz=loup-f-experts/exp1/sto-40.xyz` or `loup-f-tensor/sy1/panel/Si12O4.xyz`. With caches and temporary paths inside home, run under `loupmd-s140-20261119/gpu_guard.py` after idle and free-memory preflight. Record each command and exit separately, retaining failures; run motion only on safe nominal passes.

```bash
a=(--head matpes --ckpt "$ck" --xyz "$xyz" --frame 0 --skin 0.5)
"$md" "${a[@]}" --mode check
"$md" "${a[@]}" --mode check --contact 0.8
"$md" "${a[@]}" --mode nve --integrator verlet --dt-fs 1 --temp 300 --seed 42 --steps 10000 --every 1
```

SHA-256s; `loup-f3r-md/e24-prep14-2763129583/receipt.sha256` covers input manifests, guard logs, per-fit `{sto,si}` logs, exit statuses and analyses. Verify there with `sha256sum --check receipt.sha256` and `sha256sum --check *.inputs.sha256`.

```text
0135b18785902bb003c3b884cc64cefcb33ed8cf4e342cbec64698a286cc031f  receipt.sha256
5059222141b3f014671125ec05f1c5eabacc2b6dee78ae8dbfaf5643bd837073  loup_f_md
c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451  sto-40.xyz
aa61b2446b117c86dcea7107756dd76b8ea43df8d2798d66810219976b81dfbf  Si12O4.xyz
63a19d6ba79198a04b31647ba64ad583e353ffb5e489c4b43ab7b465b92e0aa6  B0-42
b8eabda467df69ea4fdd7ef5c0b127da5d24e26ccee3c95e80787c4b2abf1872  P-42
4074e4fecd55f79b39d4ad72a3e5f9c15d1b8c1e4d116153317e4d48caf21863  B0-43
01fb730055a706e58cd082dcc68a77d3675d60d9bda0a95bfabf71d9e1176be6  P-43
57c90fa8d66dcca230738386f615c91d3fffacc516a5f8788836ecd19218adb8  B0-44
969bd04a6269e5810ae20922efd17a6563ec2eb22bf9d999588712a4e5d41337  P-44
```
