#!/bin/bash
# Loup-T fused one-layer force pass, round 2: the stack-free build (unrolled edge loops). Waits for fz1, then
# float64 gradient checks (loupt_kernels.cuh changed), fused correctness (f64, f32), timing of a subset of shapes
# with the screen held (first shape repeated at the end), and an ncu profile of two shapes.
set -uo pipefail
TAG=${1:-fz2}
W=/content/w
O=$W/out/$TAG
mkdir -p $O
exec > >(tee -a $O/fz.log) 2>&1
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
echo "=== $(date +%T) waiting for fz1"
while [ ! -f $W/out/fz1/DONE ]; do sleep 10; done
sleep 15
cd $W/lt
echo "=== $(date +%T) build"
$NVCC -O3 -std=c++17 -arch=sm_80 -Xptxas -v src/train/loupt/loupt.cu -lcublas -o $O/loupt_f32 > $O/build_f32.txt 2>&1 &
$NVCC -O3 -std=c++17 -arch=sm_80 -DLOUPT_F64 src/train/loupt/loupt.cu -lcublas -o $O/loupt_f64 > $O/build_f64.txt 2>&1 &
wait %1 %2
grep -E "rror" $O/build_f32.txt $O/build_f64.txt | head -20
grep -A2 "kf_l1" $O/build_f32.txt | grep -E "stack|registers" | head -12
DW=$W/data/water
DS=$W/data/sto
WZ="--z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0"
B64=$O/loupt_f64
gc() { echo "=== $(date +%T) gradcheck $1"; shift; timeout 900 $B64 --gradcheck "$@" 2>&1 | grep -v "^  F\[\|^  Vir\[" | grep -E "worst|PASS|FAIL" | tail -6; }
gc "water nu3 + B2-E" --train $DW/train_aug.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --K3 4 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16 --gc-h 1e-4
gc "water close B2-E" --train $DW/close_test.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16 --gc-h 1e-4
gc "sto lmax3 nu3 + B2-E" --train $DS/train.xyz --rc 4.6 --lmax 3 --C 16 --K2 8 --K3 4 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16 --gc-h 1e-4
echo "=== $(date +%T) fused correctness (beside the screen)"
for b in f64 f32; do
    B=$O/loupt_$b
    echo "--- $b"
    $B --train $DW/valid.xyz $WZ --rc 4.0 --bench 2,2,2 --bench-steps 2 2>&1 | grep -E "fused check|rror"
    $B --train $DW/valid.xyz $WZ --rc 4.0 --C 64 --K2 32 --K3 8 --bench 2,2,2 --bench-steps 2 2>&1 | grep -E "fused check|rror"
    $B --train $DW/close_test.xyz $WZ --rc 4.5 --K3 8 --softnorm 0 --bench 1,2,2 --bench-steps 2 2>&1 | grep -E "fused check|rror"
    $B --train $DS/valid.xyz --rc 4.6 --lmax 3 --K3 8 --bench 2,1,2 --bench-steps 2 2>&1 | grep -E "fused check|rror"
    $B --train $DS/valid.xyz --rc 4.0 --lmax 1 --C 64 --H 128 --bench 2,1,2 --bench-steps 2 2>&1 | grep -E "fused check|rror"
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
w() { run w_r$1_none_C$2_n$3 --train $DW/valid.xyz $WZ --lmax 2 --rc $1 --C $2 --K2 $(($2 / 2)) --K3 $3 --H 64 --bench 8,8,8; }
s() { run s_r$1_L$2_none_C$3_n$4 --train $DS/valid.xyz --rc $1 --lmax $2 --C $3 --K2 $(($3 / 2)) --K3 $4 --H 64 --bench 10,10,10; }
w 3.6 32 0
w 4.0 32 0
w 4.5 32 0
w 4.0 32 8
w 4.0 64 0
w 4.0 64 8
s 4.0 2 32 0
s 4.6 2 32 0
s 4.6 3 32 0
s 4.6 3 64 8
w 3.6 32 0
NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu 2>/dev/null || true)
if [ -n "$NCU" ]; then
    echo "=== $(date +%T) ncu ($NCU)"
    timeout 900 $NCU --set full -k regex:kf_l1 -c 1 $B --train $DW/valid.xyz $WZ --lmax 2 --rc 4.0 --C 32 --K2 16 --K3 0 --H 64 --bench 8,8,8 --bench-steps 2 > $O/ncu_w40.txt 2>&1
    echo "ncu water exit $?"
    timeout 900 $NCU --set full -k regex:kf_l1 -c 1 $B --train $DS/valid.xyz --rc 4.6 --lmax 3 --C 32 --K2 16 --K3 0 --H 64 --bench 10,10,10 --bench-steps 2 > $O/ncu_s46L3.txt 2>&1
    echo "ncu sto exit $?"
    grep -E "Duration|Registers Per|Achieved Occupancy|Theoretical Occupancy|Compute \(SM\) Throughput|Memory Throughput|Local|Block Limit|Warp Cycles Per Issued|Executed Ipc A|Stall" $O/ncu_w40.txt | head -40
else
    echo "=== no ncu"
fi
echo "=== $(date +%T) end; GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm --format=csv,noheader)"
touch $O/DONE
wait $SP
echo "=== $(date +%T) screen released"
