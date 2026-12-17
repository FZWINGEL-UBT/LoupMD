# What moved the physical energy at 1 fs?

Use the **recorded** velocity-Verlet trajectory, not the difference between two independently integrated runs. The diagnostic recomputes FP64 potential energies and forces with the same F3R checkpoint and head at each recorded position. It never advances an FP64 trajectory, edits velocities or corrects the observed energy.

## Measured short control: narrow R6, eight training updates

**Both starts already crossed the physical limit by step 33.** This is a 40 fs smoke diagnosis (`NOT_10PS`), not qualification, a 10 ps drift forecast, or evidence about a production-width fit. The common initial coordinates and velocities were identical (distorted STO-40, MatPES head, 300 K, seed 42, 0.5 Å skin); each path was replayed on its own recorded coordinates.

Signed cumulative contributions at the raw peak (step 33, meV/atom):

| Driver forces | Raw | Quadrature | Boundary | Kick | Readout | Closure |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | −0.0457277815663 | −0.1067690405672 | +0.0610368423179 | +0.0000428076750 | −0.0000383909921 | +6.43e−14 |
| FP64 | −0.0457321938576 | −0.1067689693328 | +0.0610367754726 | +1.70e−15 | +2.84e−12 | −2.07e−13 |

The large negative quadrature defect is only partly cancelled by the positive endpoint term. **The integration contribution alone exceeds 0.020 meV/atom on both paths.** FP32 kick and readout differences nearly cancel here; neither explains this excursion. The maximum stepwise kinetic identity residual was 5.71e−14 meV/atom or less. The FP64 force RMS difference from fixed-image replay was 4.17e−16 eV/Å despite three driver list builds. The final raw excursions were −0.0412369350443 and −0.0412619576842, respectively. The original FP32 log's peak magnitude 0.0457160757797 differed from FP64 by 0.0000161180779, but that file saved only steps 0 and 40. The FP32 row above is a **fresh** `--every 1` run, not an interpolation or attribution to the sparse run.

The initial FP64 Hessian has 60 negative modes among 117 internal modes (minimum −0.68446 eV/Å²/u, highest real frequency 11.6293 THz). Relative stencil change 1.44e−6, asymmetry 3.40e−7. The local saddle extrapolation overflows FP64; there is no finite quadratic peak to report. This does not diagnose the stability of an equilibrated phase or compare the MatPES head with the geometry file's QE labels.

Reproduction identifiers (SHA-256): leeloo, unshared RTX 4000 Ada, CUDA 13.2 `sm_89`, source base `114488cf30`, guarded probe `deb8461e8c1ac2be5e06bc45971f8e277a0cee788d04e32cf65408cf67851cc3`. Trained EMA `93abcc3a6d10475baca074161fb2b35e3891254555d33844ae2aa77926bd944b`, geometry `c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451`, every-step FP32 `5773100dd7262aa9f3f638ae352ecadd01f54babffcf5a2af75a66c7968ad652` and FP64 `26286718b54924f7c99439129f4b3a6cd7408426553ffcb6676089b542cc8b7c`.

## Reproduce

From the LoupMD tree, set `CUDA` and `arch` for the target. Build the diagnostic with the same compiler, standard library and engine object as the driver. The CPU check needs CUDA headers but runs without a GPU.

```bash
CUDA=/usr/local/cuda-13.3
arch=sm_120
bin=build/loup_f3r_md/$arch
make -C tools/loup_f3r_md NVCC="$CUDA/bin/nvcc" ARCH="$arch" loup_f3r_md
"$CUDA/bin/nvcc" -O3 -std=c++17 -arch="$arch" --expt-relaxed-constexpr -Iinclude -Isrc \
  tools/loup_f3r_physics/probe.cu "$bin/engine.o" -ldl -o "$bin/probe"
g++ -O2 -std=c++17 -I"$CUDA/include" tools/loup_f3r_physics/check.cpp -o "$bin/check_work"
"$bin/check_work"
```

Run the following inside the GPU guard. Set `ckpt` to **trained** EMA weights and `sto40` to the distorted periodic starting geometry. Keep the trajectory, checkpoint digest, driver log and head together; the trajectory alone does not identify the checkpoint. A 10-step smoke checks the plumbing only. For a real gate use 10,000 steps, a fresh trajectory path per start and the agreed panel of seeds. Retain the trajectory even if the driver returns 2 (physical failure).

```bash
"$bin/loup_f3r_md" --ckpt "$ckpt" --head matpes --xyz "$sto40" --mode nve \
  --precision fp32 --temp 300 --seed 42 --steps 10 --every 1 --trajectory nve.xyz
"$bin/probe" --work "$ckpt" matpes nve.xyz
OPENBLAS_NUM_THREADS=1 python3 tools/loup_f_md/harmonic.py --native "$bin/probe" \
  --ckpt "$ckpt" --head matpes --xyz "$sto40" --frame 0 --seeds 42
```

The `--work` JSON reports the signed decomposition at the **raw** absolute peak and final step, maximum residuals, and an ordinary least-squares slope with intercept over all endpoints. Only `max_abs_meV_at` is tested against 0.020 meV/atom, unrounded, at exactly 10,000 steps. `NOT_10PS` is inconclusive, never a pass. Exit 1 indicates an invalid diagnostic, 2 a failed 10 ps peak, 0 a complete diagnostic without a failed gate. A pass refers only to the supplied run, not to the checkpoint as a whole.

## Reading the balance

The trajectory must start at zero and contain every endpoint, with fixed species order and periodic lattice. Distances are unwrapped Å, forces eV/Å and masses u. Divide `velocity_A_fs` by $h=0.09822694788464063$ (one fs in internal time) for the kinetic energy. Both the half-kick drift and final velocities are checked component by component, independently of the reported kinetic energy.

For one step let $T(F)=(F_0+F_1)\cdot(x_1-x_0)/2$ and $B(F)=h^2\sum_i (|F_{1i}|^2-|F_{0i}|^2)/(8m_i)$. Expanding the kinetic energies on each side of the common drift velocity gives $\Delta K=T(F)+B(F)$ exactly. For cumulative quantities from step zero, a star denotes FP64 at the **same positions**:

| JSON term (meV/atom) | Meaning before multiplying by 1000/N |
|---|---|
| `raw` | Recorded $\Delta(U+K)$, not detrended or recentered |
| `quadrature` | $\Delta U^*+\sum T(F^*)$, reference force trapezoid defect |
| `boundary` | $\sum B(F^*)$, the reference squared-force endpoint term |
| `kick` | $\sum [T(F)-T(F^*)+B(F)-B(F^*)]$, effect of the applied force differences |
| `readout` | $\Delta U-\Delta U^*$, change in potential readout error |
| `closure` | `raw` minus the four signed contributions |

`quadrature + boundary` is the integration contribution along this path assuming a conservative reference. It is not a forecast of the divergence of a separate FP64 run. `force_signed_eV_A` averages $(F-F^*)\,\mathrm{sign}(F^*)$ over all components and endpoints. The CPU check uses the exact discrete normal-mode solution of an unequal-mass spring, including independently perturbed force and energy constants, and checks rejection of malformed endpoints.

The reference graph uses exhaustive host lattice-image enumeration at the initial geometry, including distinct periodic copies and self images. With each displacement strictly below 2 Å, no relative displacement can reach 4 Å; the fixed list extends the physical cutoff by 4 Å plus roundoff margin. The engine applies its actual cutoff on every evaluation. Exceeding the displacement bound aborts the diagnostic, not the driver's physical test.

The [local quadratic diagnostic](../../tools/loup_f_md/harmonic.py) uses two FP64 force stencils (±0.0001 and ±0.0002 Å) around the initial structure, with its own fixed superset. It retains the nonzero initial force, removes three translations and uses the driver's 300 K initial velocities. Negative curvature signals a saddle; extrapolating such a local potential can diverge. Neither stiffness, the quadratic excursion, positive-mode projections, nor the endpoint identity is a substitute for nonlinear physical NVE. See the [small-cell precedent](../loup_f/PRETRAINING_LONG.md#fixed-step-conservation-audit).
