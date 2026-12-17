# Loup-F3R numerical qualification

Build from the LoupMD worktree root with `make -C tools/loup_f3r_md check ARCH=sm_86 NVCC=/path/to/nvcc`, substituting the target architecture. This **only builds** `build/loup_f3r_md/sm_86/check`. Run each invocation through the workstation GPU guard (or the local WSL GPU reservation for short non-timing smoke checks). For example, on trillian:

```sh
# For the NFS CUDA 13.2 toolchain export NVCC_CCBIN=/usr/bin/g++ before make.
check=build/loup_f3r_md/sm_86/check
guard=/mnt/homes/zwingel/loupmd-s140-20261119/gpu_guard.py
python3 "$guard" "$check" --variant 6
python3 "$guard" "$check" --variant 6 --full
python3 "$guard" "$check" --checkpoint "$model" --head matpes
python3 "$guard" "$check" --checkpoint "$model" --head matpes --xyz "$geometry" --frame 0
```

* Without a checkpoint, `--variant 1` through `--variant 6` select one arm; omitting it checks all six. `--full` selects production widths instead of the narrow smoke configuration. These use reproducible initialized parameters and are **numerical diagnostics only**.
* A native checkpoint determines the arm, widths, cutoff, species and heads. Select the head explicitly for multi-head files. Run the synthetic suite **and** the separate geometry invocation on each trained checkpoint to be qualified. `--frame` is zero-based. The ExtXYZ geometry, species and lattice are used, not reference labels: e.g. a MatPES-head numerical check on SrTiO₃ is not a comparison to QE. Include a short-contact geometry.
* Require exit status 0 and final line `F3R numerical checks PASS`. A busy guard (75) is not a pass. Retain the command, output, source revision, executable and checkpoint digests, hardware, precision, head, geometry digest and frame index. These checks do not certify generalization, stability, drift, performance or release readiness.

## What the gates measure

1. Compare production FP64 energy to the independent host `oracle` and differentiate oracle energies with a centered sixth-order stencil. Synthetic cells check **every** Cartesian force and all six homogeneous deformation components, including skew, repeated and self images. Force is `−dE/dx`; strain is `+dE/dε` in `xx yy zz xy xz yz` order with a single shear, no factor of two. Both coordinates and Cartesian image vectors deform. Constant per-head offsets are removed only when differencing. The real-geometry gate checks the largest force component and all six strains, with a neighbor skin throughout the stencil.
2. Test zero parameters, no atoms, isolated atoms, an octahedral shell, a disconnected fragment, a sub-ångström pair, cutoff crossings with and without a skin, translation, atom permutation, unit-cell rewrapping, a dense proper rotation and an improper rotation. A separate singular test collapses an existing edge to zero separation and requires nonfinite outputs and gradient rejection. Transform forces as vectors and strain as a symmetric rank-two tensor. There is **no transverse bond-frame gauge** in the Cartesian harmonic implementation; an independent roll knob does not exist.
3. For each layout block differentiate **primal** FP64 E, F and strain projections along an active coordinate and an independent dense sign vector. Check CUDA graph replay against direct evaluation before the sweep. Compare to separate dual reverse calls, test their combined VJP and verify gradient accumulation. Report and reject dead blocks; individual rows for absent elements and inactive heads are not required to respond. Compare the entire mixed gradient to FP32 block by block. The seeded forces differ at the two ends of a bond; the strain seed includes all three shears.
4. Change one terminal of a four-atom chain without changing the opposite terminal's first two shells. R1 must give no remote force response; R2–R6 must respond in both directions. Zero each applicable dynamic or joint operator family without changing shared weights and require an actual change in forces. Also compare R5/R6 to an oracle control that keeps the joint weights but removes both directional projectors. Bilinearity then reduces the joint sum to `CG(A_i, sum_j w_ij B_j)`. Require a resolved energy difference with all other operators intact.
5. In a C3 bridge at 6 Å cutoff, the axial sites are at z = −4, 0, 4 Å and equal-species triangles of radius 2 Å at z = ±7 Å (scale all lengths with cutoff). Compare the sum of terminal force torques to the negative oracle phase derivative, check equal and opposite torques and 120° periodicity. The scalar controls R1/R2 must not see the phase. R3–R6 must resolve a nonzero torque. The independent oracle masks sender orders `|m|>2` on the axial bonds only; phase dependence must then vanish. This diagnoses information flow, not a fit to a prescribed torsional energy.

## Tolerances

The synthetic FP64 checks follow [Gate 1](../loup_f_gate1/loup_f_train.cu): force and strain FD errors ≤ `1e-6 × max(1e-6, |FD|)`, parameter FD errors ≤ `1e-6 × max(1e-4, |FD|)`, net force norm ≤ `1e-13`, and symmetry errors ≤ `1e-12`. The FP32 mixed L2 error for each block must be ≤ `5e-4 × ||g64|| + 1e-7`.

For [MD parity](../loup_f_md/check.cuh) there is no separate independent FP32 baseline for this family. Instead of using the implementation as its own 3× yardstick, enforce the absolute floors: `1e-5 eV/atom` energy, `1e-5 eV/Å` force RMS and net force per atom, and `1e-7 eV/Å³` maximum stress error. Report `mean((F32−F64) sign(F64))` alongside RMS. Real-frame force and stress FD use the larger of `1e-6` relative and respectively five and two times those absolute force and stress floors.
