# Wave15 angular replay reproduction

This source package builds the high-accuracy water checkpoint's ordinary engine and its FP16 angular-input replay. Wave15 has eight radial functions, H and O sender channels, and an equivariant gate. Each lane stores the leading halves of **all sixteen** radial inputs. Forward and reverse use the same rounded inputs. The eight angular components therefore carry **256 bytes per atom**. This implementation keeps the ordinary two-bank allocation of **512 bytes per atom**. The calibrated four-radial checkpoint uses a different representation. [NB8 header changes](nb8.patch) · [Wave15 wrapper](wave.cu)

The corrected reverse wrapper first launches the native equivariant gate adjoint, then the DG2 kernel. The gate uses 128 threads for 128 receiver atoms per block. The DG2 launch uses 128 threads for 64 atoms. The forward equivariant gate keeps its native layer-two dispatch. An initial diagnostic wrapper omitted the gate adjoint and produced invalid force predictions. The reported failure motivated this correction. The main study records GPU qualification for the selected binary. [Study results](../README.md)

The portable build gave **18.3972 meV/Å** for the ordinary model and **18.4998** for FP16 replay on the same six prespecified cells. On the full archived test the corresponding checkpoint scores were **18.767 and 18.887**, with whole-MD means of **38.992 and 38.699 ns/atom-step** in the pilot block. The 10 ps NVE endpoint changes were larger at both temperatures for the compressed high-accuracy model. [Portable six-cell check](../results/wave-portable.json) · [Full pilot results](../results/wave.json)

## Build on Linux or WSL

The build uses Python 3, GNU patch, Git, an NVIDIA CUDA compiler and cuBLAS. It stages the baseline from the repository, applies the radial and replay patches, and checks both generated header hashes against the archived Wave15 sources. A fresh build works without an object cache. Pass `--cache DIR` to reuse objects keyed by normalized sources, flags and compiler version. The default `sm_120` target matches the local RTX 5060 Ti. Compilation and linking run on the CPU. [Build source](build.py) · [Shared source staging](../replay/build.py) · [Compiled source hashes](build.json)

```bash
WAVE="$PWD/plans/probe-density-student/wave"
OUT="$PWD/.tmp_o/reproduce-wave15-fp16"
python3 -B "$WAVE/build.py" --check-sources
python3 -B "$WAVE/build.py" --out "$OUT" --arch sm_120 --jobs 2
```

The verification program runs `stock_probe` and `replay` with `water_wave15_deployed_fit.loupt`. It selects the native DG2 dispatch, clears inherited radial-sidecar overrides, checks both Wave15 dispatch messages, and verifies the allocated bank size. It calculates teacher force error and the direct FP16-versus-stock force difference separately. Existing output directories are rejected so every comparison reads fresh dumps. [Wave15 checkpoint](../../bond-student/weights/water_wave15_deployed_fit.loupt) · [Verification source](verify.py)

```bash
WATER="$PWD/.tmp_o/ws_hub/water_data"
GATE=/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py
python3 "$GATE" run --purpose 'Wave15 six-cell force screen' --wait-minutes 180 -- \
  python3 -B "$WAVE/verify.py" compare --bin "$OUT" --xyz "$WATER/valid.xyz" \
    --frames 0 5 11 17 23 29 --out "$OUT/six"
python3 "$GATE" run --purpose 'Wave15 validation forces' --wait-minutes 180 -- \
  python3 -B "$WAVE/verify.py" compare --bin "$OUT" --xyz "$WATER/valid.xyz" --out "$OUT/valid"
python3 "$GATE" run --purpose 'Wave15 teacher-test forces' --wait-minutes 180 -- \
  python3 -B "$WAVE/verify.py" compare --bin "$OUT" --xyz "$WATER/teacher-test.xyz" --out "$OUT/test"
python3 "$GATE" run --purpose 'Wave15 whole MD' --wait-minutes 180 -- \
  python3 -B "$WAVE/verify.py" timing --bin "$OUT" --xyz "$WATER/valid.xyz" --out "$OUT/timing"
```

The original split fixtures contain 648 atoms per frame. The timing command repeats validation cell 0 eight times along each axis and runs stock–FP16–FP16–stock, with 30 warmup and 300 timed 1 fs NVE steps. Every result records the input, checkpoint and executable hashes. The fresh fixture can be passed independently to `compare`. [GPU study](../README.md)
