# Independent recipe-loss qualification: V44 and MIRAP-S

**PASS** on two trained smoke EMAs with the native header released in `1c10e9fae67cb036cbacb5829ed4df9b593eeb38`. This qualifies the packed **loss and gradients**, not a training outcome, optimizer choice, fit ceiling or MD result. The [checker](../../tools/loup_f3r_screen/s29_check.cu) does not update weights. It evaluates a separate host FP64 objective on physical labels, and differentiates the trained **primal** by finite differences without invoking the device loss to form the reference.

## What the reductions mean

[Wu et al., Supplement S1H, Eq. S29 and Table S1](https://arxiv.org/abs/2612.16718) use per-atom absolute energy error, Euclidean force error per labelled atom and the mean of the six absolute virial errors per atom. Our P loss is **batch size B times** that labelled mean, preserving the trainer's sum convention. The frozen frame weight (including head weight) multiplies the numerator once; labelled counts are not weighted. An empty channel contributes zero. The predicted strain derivative is `+Vσ`, while the paper virial is `−Vσ`. The independent oracle converts prediction and target to the latter before differencing; the CUDA dual uses half each shear derivative because both symmetric entries act on displacements.

| Loss | E/F/W coefficients | Shape | Force denominator | Six-component units | All-label fixture loss |
|---|---|---|---|---|---:|
| C | 1/20/100 | squared | 12 sites per frame | stress | 1.15022901981 |
| W | 20/20/5 | squared | 12 sites per frame | stress | 1.59711550915 |
| R | 1/20/100 | absolute/vector norm | 12 sites per frame | stress | 8.99038078193 |
| N | 1/20/100 | squared | labelled atoms / B | virial per atom | 3.61295200893 |
| P | 20/20/5 | absolute/vector norm | labelled atoms / B | virial per atom | 26.8323580249 |

Squared force terms average the three Cartesian squares; the vector norm has **no** division by three. N and P also scale energy and virial by B divided by their respective labelled frame counts. C is the loss for O and A, P for X; those variants differ in optimizer settings, not reductions. Six more combinations exercised actual-frame-size force denominators, frame reductions with virial/atom, and global reductions with stress, each with squared and absolute shapes.

## Results

Per architecture: 46 synthetic loss comparisons, 2,898 individual output-seed finite differences, 59 trained loss comparisons, 52 trained parameter-direction comparisons, 26 FP32/FP64 gradient comparisons and 33 eager/graph comparisons. The five named recipes test E, F and W separately and jointly; the six additional combinations test the joint gradient. Each parameter comparison perturbs **all** coefficients along one of two deterministic directions; these are not one-at-a-time parameter checks.

| Largest error | V44 | MIRAP-S | Gate |
|---|---:|---:|---:|
| Direct loss / direct seed FD | 4.57e−16 / 6.35e−12 | 4.57e−16 / 6.35e−12 | <1e−12 / 1e−8 |
| Trained loss | 1.50e−14 | 1.77e−14 | <1e−11 |
| Trained parameter FD | 7.81e−9 | 6.49e−10 | <1e−6 |
| FP32 gradient relative L2 | 1.19e−6 | 2.42e−6 | L2 error <5e−4 × reference norm + 1e−7 |
| Absolute mean sign-aligned FP32 error | 1.35e−8 | 2.79e−8 | diagnostic |
| Graph loss / gradient | 7.11e−15 / 7.11e−14 | 7.11e−15 / 1.43e−13 | <1e−11 / 1e−10 |

Direct and trained loss errors and direct seed errors divide by `max(1, |reference|)`. Parameter FD divides by `max(1e−4, |FD|)`. Both use central Richardson differences (h = 1/1024 for output components and 1e−3 in parameter norm). Graph entries are absolute maxima. The trained fixtures use two heads, 2/5/7 atoms, unequal volumes and weights, a 0.8 Å contact, full E0 and pair terms and fixed synthetic residuals. Graph replay keeps the shapes fixed but changes counts from `(3,14,3)` to `(2,9,1)` to `(2,9,0)`, changes a weight, reverses frame order and poisons the gradient buffer. The trainer itself uses eager launches.

The direct fixture uses cubic side lengths 4/8/16 and weights 0.25/1.375/0.875. It also checks missing channels, entirely unlabelled batches, invalid volume and a zero-weight frame. Exact matches gave zero subgradients. At residual magnitude 2⁻³⁸ the expected P seeds `−2.5`, `15/14`, `5/48` (energy, one force component, one shear) matched exactly. Non-axis-aligned rotation preserved loss and transformed force seeds to within 1.39e−15. Rescaling lengths ×2 and energies ×8 (forces ×4, stress unchanged), compensating coefficients by the appropriate power, left the loss unchanged. Batch duplication doubled it to within 2.14e−14.

## Reproduction

Use the released F3R tree with this checker and `ace_checks.cuh`. The measured `tools/loup_f_gate1/loup_f_model.cuh` SHA-256 `bd2de67b48d975d7a46715e2c637fed7540f9f54f6a053c86603072d2ce44ae7` matches the published `loup-f3r-kernel/recipe/source.tar` (`0f5059c569692700f60605d52b6342b2d24e8d2acd982f0115676784ada86261`). The reduced archive alone omits MD test headers; the run used `include/`, `src/` and `tools/loup_f_md/` from V46 `da894189d2` for geometry helpers. `--default-stream per-thread` is required for capture. Both sm86 and sm89 compiled (36/46 registers for FP32/FP64 loss, no local or stack storage); only sm86 ran this checker. Exclusive trillian RTX A4000, driver 595.99.02; fresh idle guard 0/0, zero compute applications, 1 MiB used. Exit 0.

```sh
C=/mnt/homes/zwingel
. "$C/loup-f-experts/exp1/guard_idle.sh"
loupf_scale_setup "$PWD/qa"
export LOUP_CACHE_DIR="$LOUPF_SCRATCH/plan" TZ=Europe/Berlin
mkdir -p "$LOUP_CACHE_DIR"
nvcc -O3 -std=c++17 -arch=sm_86 --default-stream per-thread --expt-relaxed-constexpr \
  -Iinclude -Isrc -DLOUPF_F64 tools/loup_f3r_screen/s29_check.cu -ldl -o s29_check86
# Only after explicit exclusive release:
guard_idle_once || exit 75
python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" ./s29_check86 \
  "$C/loup-f3r-kernel/backbone45/qa/B/final.loupf" "$C/loup-f3r-kernel/mirap46/qa/M/final.loupf"
```

| Artifact under `/mnt/homes/zwingel` | SHA-256 |
|---|---|
| `loup-f3r-kernel/backbone45/qa/B/final.loupf` | `18a2e8f3866cc9ba2268dbcd028953d1f620af5a3623fac8b5b37149114c2f47` |
| `loup-f3r-kernel/mirap46/qa/M/final.loupf` | `46d8169dc81566cf9234fcc96294cb8b82d28dcde5be42e553db7f0d8a3ce092` |
| `loup-f3r-check/s29/bin/s29_check86` | `eddc9df19035c7040977958b5ca48da8368bb6511365a96cee29b27812ac2fec` |
| `loup-f3r-check/s29/qa3/logs/s29_check.out` | `abfdb44c94b7d297cb1f4c43f30132c151d8bfdff00e00ebaf02bd1f8a208036` |
