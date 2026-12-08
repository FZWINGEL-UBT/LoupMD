# Four-channel water radial engine

The private DG2 evaluator deploys a compact, ordinary NB4 water checkpoint with four learned radial functions. Supply the checkpoint and its matching basis together. Each of the four rows in the text sidecar contains eight whitespace-separated coefficients in the original Chebyshev order. A row's dot product with the original eight radial values gives one learned radial value. The cutoff envelope and distance warp come from the checkpoint.

At model load, the evaluator mixes the eight basis values and their radial derivatives at 65 knots. The resulting 64 cubic Hermite segments occupy the existing four-channel table. The packed first-layer forward kernel and its force pass both read this table. The measured configuration uses H and O, `L=2`, `C=16`, `K2=K3=8`, `H=32`, zero layer-0 channels and a B2-R second layer.

## Build

From the repository root in WSL or Linux, use Python 3.10+, GNU patch, and CUDA with cuBLAS and support for the requested architecture. These commands produce the research engine and a stock-forward control with the same force-output instrumentation. Compilation uses a temporary copy of the repository source.

```bash
PACKAGE=plans/bond-student/diagnostics/radial-engine
OUT="$PWD/.tmp_o/radial-engine"
python3 "$PACKAGE/build.py" --out "$OUT" --arch sm_120 --jobs 2
```

The command builds every required object from source. For repeated builds, pass `--cache DIR` to reuse objects keyed by source contents, compile flags and compiler version. Pass `--nvcc PATH` to select a CUDA toolkit.

## Compare forces

The packaged weights include a compact checkpoint, its basis, and the equivalent NB8 checkpoint with the mixing matrix multiplied into its first-layer weights. Set `VALID` to the labelled water extxyz. The command below uses the project's local GPU reservation and measures four held-out cells.

```bash
GPU_GATE=/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py
WEIGHTS="$PWD/plans/bond-student/weights"
COMPACT="$WEIGHTS/water_radial4_table.loupt"
BASIS="$WEIGHTS/water_radial4_basis.txt"
DENSE="$WEIGHTS/water_radial4_dense.loupt"
python3 "$GPU_GATE" run --purpose "four-channel water force comparison" --wait-minutes 180 -- \
  python3 "$PACKAGE/compare.py" --engine "$OUT/rank4_ws" --weights "$COMPACT" --basis "$BASIS" \
    --control-engine "$OUT/stock_probe" --control-weights "$DENSE" \
    --xyz "$VALID" --frames 0 7 21 29 --out "$OUT/learned-comparison.json"
```

Omit `--frames` to evaluate the entire input. The report gives component RMS and maximum force errors against the teacher, the dense FP32 student and dense DG2. For the identity control, pass `water_s23n05w_original.loupt` from the weights directory for both checkpoints and `$PACKAGE/identity4.txt` as the sidecar.

The clean build gave the following component RMSE on the four validation cells of 648 atoms each. The identity row uses the same original s23 checkpoint in both engines. The learned row uses the paired packaged rank-four and dense checkpoints. [Per-frame energies, maximum errors and input hashes](verification.json)

| Basis | Table vs control DG2 (meV/Å) | Table vs control FP32 (meV/Å) | Table vs teacher (meV/Å) | Control DG2 vs teacher (meV/Å) |
|---|---:|---:|---:|---:|
| Identity | 2.584 | 4.167 | 34.217 | 34.177 |
| Learned | 1.703 | 1.561 | 33.421 | 33.493 |

## Time whole MD

Use the 331,776-atom water workload with the 30 warmup steps used for the matched fast reference. Set `VALID`, `COMPACT` and `BASIS` as above.

```bash
python3 "$GPU_GATE" run --quiet --purpose "four-channel water whole MD" --wait-minutes 180 -- \
  env LOUPT_WS=1 LOUPT_WS_LITE=1 LOUPT_WS_DG=2 LOUPT_WS_RANK4="$BASIS" \
      LOUPT_WS_MD=1 LOUPT_WS_MD_PART=2 LOUPT_WS_MD_GRAPH=1 LOUPT_WS_MD_STEPS=300 \
      LOUPT_WS_MD_WARM=30 LOUPT_WS_MD_DT=1 LOUPT_WS_MD_TEMP=300 \
      LOUPT_WS_MD_SKIN=2.50 LOUPT_WS_MD_L2SKIN=0.85 LOUPT_WS_MD_L1SKIN=0.40 \
      "$OUT/rank4_ws" --train "$VALID" --load "$COMPACT" --bench 8,8,8 --bench-steps 10
```

`RESULT_WS_MD.whole_md_ns` gives ns per atom-step including integration and list rebuilds. The generic `check: E frame` runs before WS loads the learned radial table. At that point the native trainer interprets the compact weights with the ordinary four Chebyshev functions, which can give a very large energy. The later `ws dev` uses that same native reference. `compare.py` reports the deployed component errors against the equivalent dense model and teacher. Its `frame_energies_eV` records the compact table, dense DG2, dense FP32 and ordinary-basis native energies separately.
