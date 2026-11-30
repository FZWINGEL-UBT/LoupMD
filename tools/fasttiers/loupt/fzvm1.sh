#!/bin/bash
# Loup-T fused one-layer force pass on the A100: correctness against the unfused pass (float64 and float32, small
# replicas, beside the screen), then its time at ~330K atoms for every one-layer shape of the screen (screen held).
set -uo pipefail
TAG=${1:-fz1}
W=/content/w
O=$W/out/$TAG
mkdir -p $O
exec > >(tee -a $O/fz.log) 2>&1
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
cd $W/lt
echo "=== $(date +%T) build"
$NVCC -O3 -std=c++17 -arch=sm_80 src/train/loupt/loupt.cu -lcublas -o $O/loupt_f32 2>&1 | grep -E "rror" | head -30 &
$NVCC -O3 -std=c++17 -arch=sm_80 -DLOUPT_F64 src/train/loupt/loupt.cu -lcublas -o $O/loupt_f64 2>&1 | grep -E "rror" | head -30 &
wait %1 %2
DW=$W/data/water
DS=$W/data/sto
WZ="--z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0"
echo "=== $(date +%T) correctness (beside the screen)"
for b in f64 f32; do
    B=$O/loupt_$b
    echo "--- $b"
    $B --train $DW/valid.xyz $WZ --rc 4.0 --bench 2,2,2 --bench-steps 2 2>&1 | grep -E "^bench:|fused check|rror"
    $B --train $DW/valid.xyz $WZ --rc 4.0 --C 64 --K2 32 --K3 8 --bench 2,2,2 --bench-steps 2 2>&1 | grep -E "^bench:|fused check|rror"
    $B --train $DW/close_test.xyz $WZ --rc 4.5 --K3 8 --softnorm 0 --bench 1,2,2 --bench-steps 2 2>&1 | grep -E "^bench:|fused check|rror"
    $B --train $DS/valid.xyz --rc 4.6 --lmax 3 --K3 8 --bench 2,1,2 --bench-steps 2 2>&1 | grep -E "^bench:|fused check|rror"
    $B --train $DS/valid.xyz --rc 4.0 --lmax 1 --C 64 --H 128 --bench 2,1,2 --bench-steps 2 2>&1 | grep -E "^bench:|fused check|rror"
done
SCRM=$W/out/scr1/m
stopper() {
    while [ ! -f $O/DONE ]; do pkill -STOP -f "$SCRM" 2>/dev/null; sleep 1; done
    pkill -CONT -f "$SCRM" 2>/dev/null
}
stopper &
SP=$!
sleep 8
echo "=== $(date +%T) timing, screen held; GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm --format=csv,noheader)"
B=$O/loupt_f32
run() {
    local nm=$1; shift
    timeout 600 $B "$@" --name $nm 2>&1 | grep -E "^force pass|^fused|^RESULT|rror" | sed "s/^/[$nm] /"
}
for rc in 3.6 4.0 4.5; do for c in 32 64; do for n3 in 0 8; do
    run w_r${rc}_none_C${c}_n${n3} --train $DW/valid.xyz $WZ --lmax 2 --rc $rc --C $c --K2 $((c / 2)) --K3 $n3 --H 64 --bench 8,8,8
done; done; done
for rc in 4.0 4.6; do for L in 2 3; do for c in 32 64; do for n3 in 0 8; do
    run s_r${rc}_L${L}_none_C${c}_n${n3} --train $DS/valid.xyz --rc $rc --lmax $L --C $c --K2 $((c / 2)) --K3 $n3 --H 64 --bench 10,10,10
done; done; done; done
echo "=== $(date +%T) end; GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm --format=csv,noheader)"
touch $O/DONE
wait $SP
echo "=== $(date +%T) screen released"
