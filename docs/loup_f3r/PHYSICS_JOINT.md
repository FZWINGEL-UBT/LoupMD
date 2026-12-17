# V35 and directional joint V40: paired small-cell checks

**HOLD for deployment.** At 1 fs, V40 stayed within 0.020 meV/atom on six of six starts through 200 fs, but **zero of six** through 10 ps. V35 went from five of six to **one of six**. These development fits were tested with one velocity seed; neither arm qualifies. No trajectory was discarded.

Each cell shows the **signed change in physical PE+KE at the largest absolute excursion**, in meV/atom: first 40 fs → entire 200 fs @ peak step. The 40 fs window is a prefix of the same trajectory. Seeds in the fit column are training seeds. Checkpoint IDs are SHA-256 prefixes of the fresh terminal EMAs (2,048 TRAIN, 288 development, 512 updates; no repeat fit).

| Fit | Checkpoint | STO-40 | Si12O4 |
|---|---|---:|---:|
| B0-42 | `2afc8a80eb27` | −0.001795 → −0.011404 @100 | −0.004306 → −0.006839 @124 |
| H-42 | `d58964b4ae52` | +0.001441 → −0.009734 @157 | −0.006451 → −0.006451 @26 |
| B0-43 | `cc1de9ff875e` | +0.003441 → +0.003441 @25 | −0.003585 → **+0.035893 @140** |
| H-43 | `1438c712cd5d` | +0.002050 → +0.002050 @25 | −0.002329 → −0.012312 @191 |
| B0-44 | `43e00d098db9` | +0.002387 → +0.002498 @41 | −0.003537 → −0.012061 @81 |
| H-44 | `5b53200ea4b5` | +0.001702 → +0.002237 @90 | −0.000845 → −0.012504 @95 |

**The B0-43 Si12O4 endpoint hides a failure.** The first crossing was −0.021236 at step 130. The largest excursion had the opposite sign at step 140, with a closest separation of 1.38593 Å. The final change was only −0.007786. At the peak, using the recorded forces and positions in the [Verlet balance](PHYSICS.md#reading-the-balance), the cumulative potential change plus trapezoidal force work was −0.071427 and the kinetic change minus that work was +0.107320 meV/atom. This is a balance on the deployed path, **not** FP64 replay or evidence that precision caused the failure.

**Numerics: 24/24 passed**, including all 12 perturbed contacts. Across both arms, maximum absolute errors vs Gate 1 FP64 were 3.8542e−8 eV/atom, 1.4053e−7 eV/Å force RMS, 1.203e−8 eV/Å³ stress, 1.2107e−8 eV/Å net force per atom and 3.0021e−8 eV/Å signed force bias. Largest force-component and six-stress finite-difference discrepancies were 4.28823e−7 eV/Å and 1.20785e−8 eV/Å³. Both rotation and reflection passed. These checks use the geometry and MatPES head, not the geometry file's reference labels.

## Undamped 10 ps gate

Signed physical change at maximum absolute excursion in meV/atom @ step, followed by the **first** step above 0.020 in absolute value. Only B0-44 on STO-40 passed. Each separate run began at the original start; the first 201 reported changes matched the short run exactly at printed precision.

| Fit | STO-40 peak @ step | First over | Si12O4 peak @ step | First over |
|---|---:|---:|---:|---:|
| B0-42 | −0.055648777 @7342 | 1321 | +0.12385867 @1313 | 1307 |
| H-42 | +0.086406329 @7572 | 588 | +0.073457203 @7937 | 2302 |
| B0-43 | −0.078029679 @3002 | 537 | −0.31622191 @9360 | 130 |
| H-43 | −0.079577027 @2546 | 372 | −0.35674172 @7758 | 445 |
| B0-44 | +0.012626878 @6877 | — | −0.054051843 @6160 | 403 |
| H-44 | +0.061307441 @9990 | 386 | −0.052481652 @7829 | 5307 |

Sampling only every 250 steps would miss four of eleven failures: B0-42 and B0-44 on Si12O4, H-42 on Si12O4 and H-44 on STO-40. Using just the final energy would miss nine. H-43 on Si12O4 reached 2,260 K from a 300 K start. A low short-run excursion does not establish a stable phase.

## Reproduction

Guarded leeloo RTX 4000 Ada, driver 595.99.02, CUDA 13.2.86. Build the [legacy driver](../../tools/loup_f_md/README.md) from `13a2f5dbd61542e650b87d086d3b5614290f43fa` with `make -C tools/loup_f_md ARCH=sm_89 NVCC=/path/to/nvcc`. Under `/mnt/homes/zwingel`, use `loup-f3r-hybrid/runs/<fit>/final.loupf` verified against `fit.json` and `epoch-4.loupf`. Use `loup-f-experts/exp1/sto-40.xyz` or `loup-f-tensor/sy1/panel/Si12O4.xyz` as `xyz`. For each pair, inside the workstation GPU guard with a unique output path:

```bash
bin=build/loup_f_md/sm_89/loup_f_md
a=(--ckpt "$ckpt" --head matpes --xyz "$xyz" --frame 0 --skin 0.5)
"$bin" "${a[@]}" --mode check
"$bin" "${a[@]}" --mode check --contact 0.8
"$bin" "${a[@]}" --mode nve --integrator verlet --dt-fs 1 --temp 300 --seed 42 \
  --steps 200 --every 1 --trajectory "$out/nve.xyz"
```

Verified `LOUPFV35` / `LOUPFV40`, `[S2] Bond joint=0` / `1` and FP32 graph dispatch. Positions and velocities at step zero matched across all six fits per geometry. Recomputing `1000 × ((pred_PE_eV + KE_eV) − (PE₀ + KE₀)) / N` from all 2,412 full-precision ExtXYZ endpoints reproduced the driver changes and peaks at printed precision.

For the 10 ps runs replace `--steps 200` with `--steps 10000`, omit `--trajectory` and keep `--every 1`. All 120,012 `dE_meV_at` records were retained. Absolute maxima agreed with `max_abs_meV_at` and exit status (2 for failed gate, 0 for pass). Do not reconstruct these changes from the lower-precision printed PE and KE. Logs, short trajectories, input and binary digests: `loup-f3r-md/joint-13a2f5dbd6/`, `ten-receipt.sha256` SHA-256 `d9b2e4079ecfa8fb563bf843e97e21c7599e55a6d0bbeab68b5b48b92daea8c3`.
