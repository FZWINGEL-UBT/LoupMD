#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(realpath ../..)
base=$PWD/combined
native_src="$root/src/train"
if [[ -d measured/src/train/loupt ]];then native_src=$(realpath measured/src/train);fi
mkdir -p "$base/src/train/loupt" "$base/src/train/lrsk" "$base/native"
for f in "$native_src"/loupt/*.{cu,cuh,hpp}; do [[ -f "$f" ]] && sed 's/\r$//' "$f" > "$base/src/train/loupt/$(basename "$f")"; done
cp "$native_src/lrsk/lrsk_full_soap.cuh" "$base/src/train/lrsk/"
patch --batch --forward -d "$base" -p1 -i "$root/plans/bond-student/diagnostics/radial-engine/radial-engine.patch" > "$base/patch.log"
patch --batch --forward -d "$base" -p1 -i "$root/plans/probe-density-student/replay/allocation.patch" >> "$base/patch.log"
src="$base/src/train/loupt"
python3 prepare_md.py "$src" "$base/native"
nvcc=/usr/local/cuda/bin/nvcc
opt=(-O3 -std=c++17 -arch=sm_120 -DLOUPT_WS_USE_E4=1)
"$nvcc" "${opt[@]}" -I"$src" -DLOUPT_NO_TC -DLOUPT_ENABLE_WS -DLOUPT_WS_SPLIT --split-compile=2 -c "$base/native/loupt.cu" -o "$base/main.o" > "$base/main.log" 2>&1 &
p0=$!
"$nvcc" "${opt[@]}" -I"$native_src/loupt" -DLOUPT_WS_PART=7 -c md_impl.cu -o "$base/impl.o" > "$base/impl.log" 2>&1 || { tail "$base/impl.log"; exit 1; }
p2=../design_rank4/engine/ws_2.o
replay=../design_dec5_exact/replay.o
if [[ ! -s "$p2" || "${1:-}" == --clean ]];then
    "$nvcc" "${opt[@]}" -DLOUPT_WS_SPLIT -DLOUPT_WS_PART=2 -c "$src/loupt_ws_part.cu" -o "$base/p2.o"
    p2="$base/p2.o"
fi
if [[ ! -s "$replay" || "${1:-}" == --clean ]] || ! nm -g "$replay" | grep ' T loupt_exact_cache$' >/dev/null;then
    re="$base/replay"
    mkdir -p "$re/src/train/loupt"
    cp "$src"/loupt_ws{,_tc}.cuh "$re/src/train/loupt/"
    cp "$root/plans/probe-density-student/replay/replay.cu" "$re/src/train/loupt/"
    patch --batch --forward -d "$re" -p1 -i "$root/plans/probe-density-student/replay/replay.patch"
    "$nvcc" "${opt[@]}" -DLOUPT_WS_PART=2 -c "$re/src/train/loupt/replay.cu" -o "$base/replay.o"
    replay="$base/replay.o"
fi
wait "$p0" || { tail "$base/main.log"; exit 1; }
obj=../design_wave15/obj
if [[ -s obj/ws_0.o ]];then obj=obj;fi
for ((i=0;i<220;++i));do [[ -s bench_md && -s part.o ]] && break; sleep 2;done
test -s bench_md
"$nvcc" -arch=sm_120 "$base/main.o" part.o "$base/impl.o" "$p2" "$replay" "$obj"/ws_{0,1,3,4,5}.o -Xlinker --wrap=_ZN5loupt2ws19ws_launch_l1_fwd_r1ERKNS0_11WsLaunchCtxE -Xlinker --wrap=_ZN5loupt2ws15ws_launch_l1_dgERKNS0_11WsLaunchCtxE -lcublas -o bench_combo
