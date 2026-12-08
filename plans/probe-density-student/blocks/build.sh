#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=../../src/train/loupt
if [[ -d measured/src/train/loupt ]];then src=measured/src/train/loupt;fi
obj=../design_wave15/obj
if [[ ! -s "$obj/main.o" || "${1:-}" == --clean ]]; then
    obj=obj
    mkdir -p "$obj"
    /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 -DLOUPT_WS_USE_E4=1 -DLOUPT_NO_TC -DLOUPT_ENABLE_WS -DLOUPT_WS_SPLIT -c "$src/loupt.cu" -o "$obj/main.o"
    for p in {0..6}; do
        /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 -DLOUPT_WS_USE_E4=1 -DLOUPT_WS_SPLIT -DLOUPT_WS_PART="$p" -c "$src/loupt_ws_part.cu" -o "$obj/ws_$p.o"
    done
else
    cmp "$src/loupt_ws.cuh" ../design_wave15/src/train/loupt/loupt_ws.cuh
fi
nvcc=/usr/local/cuda/bin/nvcc
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DLOUPT_WS_USE_E4=1 -DLOUPT_WS_PART=7 -I"$src" -Xptxas=-v -c blocks.cu -o blocks.o > compile.log 2>&1 || { tail -30 compile.log; exit 1; }
"$nvcc" -arch=sm_120 blocks.o "$obj/main.o" "$obj"/ws_*.o -Xlinker=--wrap=_ZN5loupt2ws16ws_launch_l2_fwdERKNS0_11WsLaunchCtxE -lcublas -o bench
