#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
src="$repo/plans/probe-density-student"
work="$repo/.tmp_o/design_probe_density"
prior="$repo/.tmp_o/design_dec5_exact"
engine="$repo/.tmp_o/design_rank4/engine"
obj="$repo/.tmp_o/design_wave15/obj"
fwd=_ZN5loupt2ws19ws_launch_l1_fwd_r1ERKNS0_11WsLaunchCtxE
dg=_ZN5loupt2ws15ws_launch_l1_dgERKNS0_11WsLaunchCtxE
nvcc=/usr/local/cuda/bin/nvcc
bits="$1"
dest="$work/packed$bits"
if [[ "$bits" == wave ]]; then
    python3 "$src/wave_replay.py" "$prior" "$dest"
else
    python3 "$src/packed_replay.py" "$prior" "$dest" "$bits"
fi
cd "$dest"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DLOUPT_WS_USE_E4=1 -DLOUPT_WS_PART=2 -c replay.cu -o replay.o
"$nvcc" -arch=sm_120 replay.o "$engine"/{main,ws_2}.o "$obj"/ws_{0,1,3,4,5,6}.o -Xlinker --wrap="$fwd" -Xlinker --wrap="$dg" -lcublas -o replay
