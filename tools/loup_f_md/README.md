# Loup-F trained CUDA evaluation and fixed-cell MD

This standalone executable uses EMA weights, not a random model. The banner distinguishes LOUPFV3 (ZBL 0 off, 1 legacy) from LOUPFV4 (ZBL 2 shifted). It does not install a training or inference API into `loupmd`. Use an analytic S1-B P14 Reg0 or Reg1 checkpoint, a named head, and one fully periodic extended XYZ record. Use `--frame N` (zero-based) for a multi-record file. The checkpoint vocabulary can include inactive species; an 83-element vocabulary does not require an 83-element simulation. Use only supported P14 architectures without collective or tail terms. Unsupported layouts and missing heads are errors.

From the worktree root, build for the device architecture with the CUDA compiler on PATH:

```sh
make -C tools/loup_f_md ARCH=sm_89 NVCC="$(command -v nvcc)" all census
bin=build/loup_f_md/sm_89/loup_f_md
```

Run **each** command under the required GPU reservation/idle guard. Replace `matpes` with the exact checkpoint head, e.g. `omat24` or `dft`, and supply the matching geometry.

```sh
"$bin" --ckpt model.loupf --head matpes --xyz nominal.xyz --mode eval
"$bin" --ckpt model.loupf --head matpes --xyz nominal.xyz --mode check
"$bin" --ckpt model.loupf --head matpes --xyz close.xyz --mode check
"$bin" --ckpt model.loupf --head matpes --xyz nominal.xyz --mode nve --temp 300 --dt-fs 1 --steps 10000 --every 250
"$bin" --ckpt model.loupf --head matpes --xyz nominal.xyz --mode heat --temp 300 --end-temp 5000 --damp-fs 100 --dt-fs 1 --steps 10000 --every 250
```

`eval` prints total energy (eV), forces (eV/Å) and tensile-positive configurational stress (eV/Å³, **xx yy zz xy xz yz**, not ASE's six-element order). `check` compares this full potential, including E0 and ZBL, against the Gate 1 FP64 primal with the same EMA parameters. This is numerical parity, **not** a fit score against the labels. Limits use three times the Gate 1 FP32 error with absolute floors (energy per atom and per-component force RMS: 1e-5; maximum stress: 1e-7). `F_signed` is the mean force error projected onto the sign of each reference component, so systematic shrinkage is negative. The finite differences differentiate FP64 total energy along the largest-magnitude force component and six homogeneous strains. The two O(3) checks transform the lattice and positions, comparing energy, rotated forces and rotated stress for a reflection and a proper rotation. The two FP32 evaluations get twice the single-evaluation limits. For a real short-contact probe pass its own file without any perturbation. Optional `--contact 0.8` instead **modifies** the shortest distinct-atom bond of the input cell for a separate diagnostic.

`nve` and `heat` are independent starts from the specified frame. The former uses FP64 velocity Verlet, the latter a Langevin target-temperature ramp. `--every` sets the reporting interval only. `min_A` is the sampled nearest separation; `closest_A` covers all steps. `MSD_A2` and `fraction_gt_1A` describe displacement from the starting configuration, not a thermodynamic melting criterion. Examine measured `T_K`, close encounters and potential energy as well as disorder; a completed heating run does not exclude collapse.

Heating also reports `closest_pair`, the atom indices (zero-based), and the step at the closest sampled periodic separation, including the initial frame. This identifies one pair if several tie.

## Optional two-stage NVE

`--mode nve` defaults to `--integrator verlet`. Only NVE accepts `--integrator`. To compare the two-stage minimum-norm integrator on exactly the same physical time grid, use:

```sh
"$bin" --ckpt model.loupf --head dft --xyz valid.xyz --frame 0 --mode nve --integrator 2mn --dt-fs 1 --temp 300 --steps 10000 --every 250
```

For physical step `h`, the kick-first palindrome is `K(λh) D(h/2) K((1−2λ)h) D(h/2) K(λh)`, where `K` changes velocity by force divided by mass times duration, and `D` advances position at fixed velocity. `λ = 0.1931833275037836`. See [Omelyan, Mryglod & Folk, Phys. Rev. E **65**, 056706 (2002)](https://doi.org/10.1103/PhysRevE.65.056706), [Eqs. (13) and (16)](https://arxiv.org/abs/cond-mat/0110438). This symmetric second-order splitting is not two half-sized Verlet steps. It needs **two new full force evaluations per step** (20,001 including initialization here), checking the neighbor list after both drifts. `min_A` includes both stages, while PE, KE and all energy statistics use only full-step states after the final kick. No energy correction is applied. `2mn_peak10ps` uses the same threshold below, but **cannot pass the required Verlet gate** (`verlet_gate10ps=NOT_RUN`).

For an isolated numerical check, append `integrator-test` to the build command above. This builds but does not run `build/loup_f_md/sm_89/test_integrator`. Run it under the same GPU guard. It compares the native steps with an analytic oscillator, checks energy excursion and second-order convergence, and reverses the trajectory.

## NVE: peak excursion is not drift

For each step including the start, let `dE = 1000 * ((PE + KE) - (PE + KE)_initial) / N` in meV/atom. `final_meV_at` is the signed endpoint. `max_abs_meV_at` is the largest absolute excursion at **any step**, not just printed steps. The 10 ps gate passes only if this peak is at most **0.02 meV/atom**. A short run reports `NOT_10PS`, never a gate pass. `fitted_meV_at_ps` is the least-squares slope of dE versus time over all samples in meV/atom/ps; `fitted_meV_at` is that slope times the simulated duration. Neither a small fitted drift nor a small endpoint overrides a failed peak gate. Exit status 2 denotes a failed numerical or peak gate; status 1 reports an input or runtime error.

## Trained-checkpoint checks and physical limits

With the commands above (default seed 42, skin 0.5 Å, graph enabled), the two STO-QE specialists on validation frame 0 and the two seed-42 32k Reg1 checkpoints on their respective validation probes passed E/F/stress parity, finite differences and O(3). The separate unmodified real contacts also passed: MatPES record 40 (H₁₆, 0.707 Å) and OMat24 record 355 (H₄In₂Sn₄, 0.859 Å). Record numbers below refer to the original validation sets, **one-based**; a single-record export uses `--frame 0`.

| 10 ps probe | Fitted drift (meV/atom/ps) | Fitted total (meV/atom) | Peak (meV/atom) | Final NVE K | Final heat K | Heat MSD (Å²) | Heat minimum (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|
| STO-QE Reg0 | +0.000286 | +0.00286 | 0.02335 | 328 | 5551 | 20.23 | 0.740 |
| STO-QE Reg1 | +0.000282 | +0.00282 | 0.03052 | 302 | 5479 | 67.54 | 0.783 |
| MatPES 195 Si₁₂O₄ | −0.002303 | −0.02303 | 0.36485 | 2728 | 6147 | 247.36 | 1.027 |
| OMat24 81 Cd₄Se₁₂ | +0.0000456 | +0.000456 | 0.03566 | 2596 | 6552 | 61.86 | 1.953 |

**All four failed the 0.02 peak gate.** Both broad probes heated and disordered even without a thermostat. STO-QE reached sub-ångström contacts during heating, with Reg0 dropping below its starting potential energy. These small, single-start trajectories establish neither stable production dynamics nor a melting temperature.
