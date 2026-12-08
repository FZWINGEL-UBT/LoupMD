# Exact angular-cache replay for the water student

The calibrated four-radial water student can retain its deployed force predictions while running a shorter MD step. In a six-run interleaved comparison on an RTX 5060 Ti, the final build averaged **14.432 ns/atom-step**, versus **15.211** for the same weights in the ordinary table engine and **14.924** for the original s23n05w fast reference. Each measurement used 331,776 atoms, a 30-step warmup and 300 timed 1 fs steps. [Interleaved timing and measured allocations](results/allocation_timing.json)

| Water student and engine | Whole MD, ns/atom-step | Force with skin lists, ns/atom-step |
|---|---:|---:|
| Original s23n05w | 14.8864, 14.9621 | 11.7219, 11.7175 |
| Calibrated four-radial, ordinary table engine | 15.2237, 15.1980 | 12.0778, 12.0867 |
| Same calibrated weights, input cache with replay | 14.4512, 14.4122 | 11.3174, 11.3100 |

On all 30 water validation cells, the ordinary and replayed calibrated models made bitwise-identical predictions for **58,320 force components**. Both scored **32.4032 meV/Å** against the teacher, compared with **33.4614 meV/Å** for the original s23n05w. The frame-total energy differences per atom had 0.0233 meV/atom RMS and 0.0482 maximum. Repeating the ordinary engine on the same cells gave 0.0264 RMS and 0.0965 maximum. A single FP32 step at these frame energies of roughly −449,600 eV is 0.03125 eV total, or 0.0482 meV/atom. [Full validation and per-frame energies](results/validation.json)

The archived 60-cell test also gave identical forces on **116,640 components**. The calibrated model scored **32.5269 meV/Å** versus **33.4321 meV/Å** for s23n05w. Its largest absolute component error was 240.49 meV/Å, compared with 202.42 for s23n05w. Replay energy differences from the ordinary calibrated engine were 0.0257 meV/atom RMS and 0.0965 maximum. A second ordinary run gave 0.0278 RMS and 0.0965 maximum. [Test results and per-frame energies](results/test.json) · [Raw split logs](results/prediction_logs.zip)

In the final six-run block, both replay trajectories started at 287.46 K and ended at 287.19 K. Their energy changes were 0.0029 and 0.0031 meV/atom over 300 steps. These endpoint checks cover 0.3 ps. Before shrinking the allocation, two independent blocks measured ordinary/replay means of **15.2511/14.4256** and **15.1993/14.4271** ns/atom-step in opposite orders. A third pilot block interleaved the s23n05w anchor. [Forward order](results/abba.json) · [Reverse order](results/baab.json) · [Pilot with s23n05w](results/anchored.json) · [Raw MD logs](results/whole_md_logs.zip)

## What changes in the force call

For each receiver species and each harmonic component, the first layer has eight input density values from two sender species and four radial functions. It projects them through a species-specific matrix with 32 columns. The forward pass needs these projections for quadratic and cubic invariants. The ordinary engine also writes all 32 projections, rounded to FP16, for its later reverse pass.

The replay engine saves the eight original inputs in exactly the high/low FP16 representation that DG2 feeds to its tensor cores. The reverse pass applies the same packed weights, executes the same multiply and accumulation instructions, and rounds each projection to FP16 at the original boundary. Every learned coefficient, local feature, and energy derivative keeps its original definition. The three vector and five quadrupole components require 256 bytes of stored information per atom, compared with 512 bytes before. The reverse pass spends 64 additional `m16n8k16` instructions per 16-atom tile. [CUDA dispatch](replay.cu) · [Forward and reverse kernels](replay.patch)

For 331,776 atoms the two projection buffers request **81 MiB together**, down from **162 MiB**. The host chooses their lengths with the same shape check that dispatches the kernels. The independent CUDA free-memory readings around these two allocations fell by 84 MiB in both replay runs and 164 MiB in both ordinary-table runs. These are measurements of workspace allocation. Hardware DRAM traffic was not profiled. Compute Sanitizer’s memcheck reported zero errors on a full 648-atom force call, including padding to 768 atoms. [Allocator](allocation.patch) · [Allocation records](results/allocation_timing.json) · [Memcheck log](results/memcheck.log)

On the original four-radial student, the calibrated four-radial student and the eight-radial Wave 15 student, the receiver-specific maps had full input rank at each of angular orders zero, one and two. The quadratic terms in the hidden preactivations also had zero common nullity for each receiver and angular order. Dropping another raw linear direction would therefore change at least one hidden preactivation for some density input.

The scalar map can be composed directly with the standardized first hidden layer. On 2,592 actual water environments the FP64 scalar preactivation changed by at most 1.6 × 10⁻¹⁴, and its raw-density adjoint by at most 2.0 × 10⁻¹³. The 40-feature compact hidden input still pads to 48 on this tensor-core path. The measured timings above cover the angular-cache change alone. [Ranks and numerical checks](results/rank_check.json) · [CPU evaluation](rank_check.py)

## Weights and reproduction

Use the compressed table checkpoint with its matching four-by-eight radial sidecar. The original s23n05w reference uses its conventional basis. [Calibrated checkpoint](../../bond-student/weights/water_radial4_calibrated_table.loupt) · [Required radial sidecar](../../bond-student/weights/water_radial4_basis.txt) · [Original checkpoint](../../bond-student/weights/water_s23n05w_original.loupt)

Run the following from the repository root in Linux or WSL with GNU patch, Python 3.10+ and CUDA with cuBLAS and `sm_120` support. The build creates a temporary copy of the repository source and applies the first-layer table, replay and allocation patches. The measured checkout included earlier Wave 15 dispatch changes in two source files. On a clean checkout the build reconstructs that baseline in its temporary directory from the recorded revision. The compact file's internal native benchmark reference uses the ordinary basis. The force-dump comparisons from `verify.py` evaluate the learned table against the teacher and the matching deployed control. [Source revision and hashes](source_revision.json) · [Clean-build manifest](results/build.json) · [GPU and driver](results/gpu.txt)

```bash
PKG="$PWD/plans/probe-density-student/replay"
OUT="$PWD/.tmp_o/reproduce-input-replay"
python3 "$PKG/build.py" --out "$OUT" --arch sm_120 --jobs 2
GPU_GATE=/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py
WATER="$PWD/.tmp_o/ws_hub/water_data"
python3 "$GPU_GATE" run --purpose 'water replay validation' --wait-minutes 180 -- \
  python3 "$PKG/verify.py" compare --bin "$OUT" --xyz "$WATER/valid.xyz" --out "$OUT/valid"
python3 "$GPU_GATE" run --purpose 'water replay test' --wait-minutes 180 -- \
  python3 "$PKG/verify.py" compare --bin "$OUT" --xyz "$WATER/teacher-test.xyz" --out "$OUT/test"
python3 "$GPU_GATE" run --purpose 'interleaved water MD' --wait-minutes 180 --quiet -- \
  python3 "$PKG/verify.py" timing --bin "$OUT" --xyz "$WATER/valid.xyz" --out "$OUT/md"
python3 "$GPU_GATE" run --purpose 'water replay memcheck' --wait-minutes 180 -- \
  python3 "$PKG/verify.py" memcheck --bin "$OUT" --xyz "$WATER/valid.xyz" --out "$OUT/memcheck"
```

The validation and archived teacher-test inputs each contain 648-atom periodic water cells. The MD fixture replicates validation cell 0 eight times along each axis. `verify.py` records SHA-256 hashes of the binaries, input geometry, checkpoint and sidecar, and writes the force and energy comparisons or complete timing records to each output directory. With NumPy installed, `python3 "$PKG/rank_check.py" --xyz "$WATER/valid.xyz" --out "$OUT/ranks.json"` reproduces the separate linear-rank and scalar-fold checks.

The default build uses 32 stored bits per density value, split across the two original DG2 half-precision operands. Optional `--packed-bits 8`, `12` and `16` generate approximate models using symmetric input precision in forward and reverse. Their accuracy and timings must be evaluated separately. For repeated builds, pass the same `--cache DIR` to reuse objects keyed by source contents, compile flags and compiler version. [Packed kernel generator](../packed_replay.py)
