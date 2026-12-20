# MIRAP-S: independent packed numerical acceptance

**PASS on the native seed-42 smoke EMA**, not an E24 result, a DFT comparison, a speed measurement or an MD stability verdict. This checks the two-head, 83-species [MT treatment](MT.md) against [Wu et al., S1A–C,F and Table S2](https://arxiv.org/abs/2612.16718) and the [public conventions](https://github.com/mushroomfire/mirap/tree/9b81c2d8af5326608e497a0806b9d60fa9388264). The [public-weight parity test](../../tools/loup_f3r_screen/mirap_public.cu) at `6197bf9193` separately passed 12/12 MDAPY cases. Folded author coefficients are **not** the trainable FiLM checkpoint used here.

## Evidence

[The CPU oracle](../../tools/loup_f3r_screen/mirap_oracle.cuh) enumerates translates via reciprocal plane distances, evaluates neighbor-species FiLM before folding, computes real harmonics by associated Legendre recurrence and constructs each signed coupling by spherical quadrature. It builds all 119 invariants and applies the checkpoint's fixed S12 transform, then evaluates eight affine maps separately before each SiLU. It does not call native descriptor, compiled coefficient, merged-network or force routines. Frozen E0 cancels from the differences; GPUMD ZBL is checked separately, including the implementation's inverse screening factor 2.134563. Both E0 and S12 were unchanged from the start.

| Check | Largest observed discrepancy | Acceptance |
|---|---:|---:|
| CPU vs native FP64: raw 100 moments / 119 features | 6.22e−15 / 6.22e−15 | each <1e−11 |
| Gate probabilities / learned energy / ZBL energy | 5.55e−17 / 4.22e−15 / 4.26e−14 | <1e−12 / 1e−11 / 1e−11 |
| 94 independent coordinate and homogeneous-strain slopes, learned / core | 2.39e−8 / 5.30e−10 scaled | each <1e−6 |
| 1,128 parameter directions × loss-component comparisons | 3.64e−9 scaled, expert 3 W2, F | <1e−6 |
| 564 FP32 vs FP64 block gradients | 1.24e−4 relative L2, angular β row 32, F | error L2 ≤5e−4 × reference L2 + 1e−7 |
| Net learned force norm | 1.99e−15 eV/Å | <1e−13 |
| Rotation, reflection, permutation with image shift: E / F / W | 7.11e−15 / 6.77e−15 / 7.99e−15 | <1e−12 / 1e−12 / 1e−11 |
| Independent vs heterogeneous packed gradients / graph vs eager gradients | 2.66e−15 / 3.11e−15 | each <1e−11 |

`W` is ∂E/∂strain (eV), ordered xx, yy, zz, xy, xz, yz. Strain transforms **both** positions and lattice. Slopes use central Richardson differences with h = 4e−4 Å, 8e−5 strain and 1e−3 parameter norm, respectively. Errors divide by max(|FD|, floor); floors are 1e−6 learned geometry, 1 core, 1e−4 parameter. The largest absolute mean sign-aligned FP32 error was 9.94e−6 (nonlinear readout row 8, F). No gate was relaxed for small derivatives.

- Geometry: asymmetric seven-site O/Ti/Si/Sr cell (42 self-image edges), STO40 and Si12O4 at nominal separations and with a shortest distinct pair moved to 0.8 Å. All Cartesian components for seven sites, strongest learned-force component for each larger cell, all six strain components throughout. A 5.47 Å Si/O dimer isolates the radial-only shell; at 6.2 Å it has no edges and exactly zero F and W. Selecting just q117 or q118 yielded nonzero slopes −0.0079103 and +0.0662217 with exactly zero upstream parameter gradients.
- The 345,926 coefficients form a disjoint cover: 94 active blocks plus the inactive species/head rows per seven-site case. Both halves of every active block must have nonzero gradients for each independent E, F and S loss. Two directions per block compare native mixed derivatives to finite differences of the **primal** loss using fixed synthetic residuals. MatPES uses the nominal case, OMat24 the contact case. Unrepresented rows had exactly zero gradient in both precisions. This is not a claim that every element was present in these fixtures.
- Equal initial experts and zero readouts gave exactly zero learned energy, F, W and upstream gradients; both readouts received all three loss signals. After fitting, the smallest pairwise maximum expert-weight differences were 0.03050 and 0.02965 for layers 1 and 2. Changing to a uniform gate moved forces by up to 0.01453 and 0.05700 eV/Å on the two seven-site inputs. Muting the type embedding, either readout, radial or angular FiLM, either low-rank correction, channel mixing or probes independently changed both F and W. The minimum gate weight/bias gradient norm across the three loss components and both cases was 2.48e−5.
- Doubling the periodic cell at fixed composition preserved α exactly; max errors against doubled E, repeated F and doubled W were 1.33e−15, 2.11e−15 and 5.11e−15. Different compositions changed α by 0.03001. Both pack orders, unequal lengths, an edge-free neighbor frame and a zero-weight contact frame reproduced independent results. A captured packed forward/loss/mixed reverse graph replayed after swapping compositions and heads in-place, poisoning the merged cache first. Both replays matched eager α exactly. This is **not** additivity across different compositions under a single gate.

## Reproduction

Use the released V46 native code `da894189d2d45de6cbf7261fff67054e0c37bb0c` with [mirap_check.cu](../../tools/loup_f3r_screen/mirap_check.cu), `mirap_oracle.cuh` and the existing `ace_checks.cuh`. The measured `candidate2.tar` SHA-256 `e8132cb8cc29636d1aac4b10fea113e47b337d4d8d298fa621376726ae1ea5b6` matched the released `source.tar` code (`7b7f565058765536a69ae468c71bc1394054420a246bc06fe9635cea31463f65`). Build under a private workstation scratch area; `--default-stream per-thread` is required for capture. The guarded run used coraline RTX A4000, driver 595.99.02, CUDA 13.2.86, 0/0 utilization, zero compute applications and 1 MiB used. No MMA instructions were found in the checker; MIRAP kernel peak register count 210.

```sh
C=/mnt/homes/zwingel
. "$C/loup-f-experts/exp1/guard_idle.sh"
loupf_scale_setup "$PWD/qa"
export LOUP_CACHE_DIR="$LOUPF_SCRATCH/plan" TZ=Europe/Berlin
mkdir -p "$LOUP_CACHE_DIR"
nvcc -O3 -std=c++17 -arch=sm_86 --default-stream per-thread --expt-relaxed-constexpr \
  -Iinclude -Isrc -DLOUPF_F64 tools/loup_f3r_screen/mirap_check.cu -ldl -o mirap_check
M=$C/loup-f3r-kernel/mirap46/qa/M
# Only with explicit exclusive release:
guard_idle_once || exit 75
python3 -B "$C/loupmd-s140-20261119/gpu_guard.py" ./mirap_check \
  "$M/epoch-0.loupf" "$M/final.loupf" "$C/loup-f-experts/exp1/sto-40.xyz" \
  "$C/loup-f-tensor/sy1/panel/Si12O4.xyz"
```

| SHA-256 | Artifact under `/mnt/homes/zwingel` |
|---|---|
| `a576cb679bebc2a0393f786fca995486290698df4dcfa51216851cf675494b9d` | `loup-f3r-kernel/mirap46/qa/M/epoch-0.loupf` |
| `46d8169dc81566cf9234fcc96294cb8b82d28dcde5be42e553db7f0d8a3ce092` | `loup-f3r-kernel/mirap46/qa/M/final.loupf` |
| `c0dfe67a42de4157464fd7f14c83511bfa84bf3de3db088a3330bc1738a5f451` | `loup-f-experts/exp1/sto-40.xyz` |
| `aa61b2446b117c86dcea7107756dd76b8ea43df8d2798d66810219976b81dfbf` | `loup-f-tensor/sy1/panel/Si12O4.xyz` |
| `a81ed95cd6c9b9e411a3444a72cdef8c6a5144c1b39455d2ba7d30a8921574f5` | `loup-f3r-check/mirap46/sm86/bin/mirap_check` |
| `64f4525042a45090dfb0285ddb3962356e9f6a00eb961483cd034b352c31c2b1` | `loup-f3r-check/mirap46/qa3/logs/mirap_check.out` |
