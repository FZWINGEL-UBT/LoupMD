#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=$(realpath ../../src/train/loupt)
if [[ -d measured/src/train/loupt ]];then src=$(realpath measured/src/train/loupt);fi
obj=../design_wave15/obj
if [[ -s obj/main.o && "${1:-}" != --clean ]]; then
    obj=obj
elif [[ ! -s "$obj/main.o" || "${1:-}" == --clean ]]; then
    bash build.sh --clean
    obj=obj
fi
python3 prepare_md.py "$src"
nvcc=/usr/local/cuda/bin/nvcc
opt=(-O3 -std=c++17 -arch=sm_120 -DLOUPT_WS_USE_E4=1 -I"$src")
"$nvcc" "${opt[@]}" -DLOUPT_NO_TC -DLOUPT_ENABLE_WS -DLOUPT_WS_SPLIT --split-compile=2 -c native/loupt.cu -o md_main.o > main.log 2>&1 &
p0=$!
"$nvcc" "${opt[@]}" -DLOUPT_WS_SPLIT -DLOUPT_WS_PART=6 --split-compile=2 -c native/part.cu -o part.o > part.log 2>&1 &
p1=$!
"$nvcc" "${opt[@]}" -DLOUPT_WS_PART=7 -c md_impl.cu -o md_impl.o > impl.log 2>&1 || { cat impl.log; exit 1; }
wait "$p0" || { tail -30 main.log; exit 1; }
wait "$p1" || { tail -30 part.log; exit 1; }
"$nvcc" -arch=sm_120 md_main.o part.o md_impl.o "$obj"/ws_{0,1,2,3,4,5}.o -lcublas -o bench_md
