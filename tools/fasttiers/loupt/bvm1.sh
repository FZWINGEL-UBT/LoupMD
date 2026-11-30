#!/bin/bash
# Loup-T force-pass cost on the A100 (the trainer's own unfused cuBLAS path, float32, --bench): every screened shape at
# ~330K atoms (water 8x8x8 x 648, sto 10x10x10 x 320). The screen's trainers (scr1) are held with SIGSTOP meanwhile.
set -uo pipefail
TAG=${1:-bn1}
W=/content/w
O=$W/out/$TAG
mkdir -p $O
exec > >(tee -a $O/bn.log) 2>&1
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
cd $W/lt
echo "=== $(date +%T) build"
$NVCC -O3 -std=c++17 -arch=sm_80 src/train/loupt/loupt.cu -lcublas -o $O/loupt_f32 2>&1 | grep -E "rror" | head -30
B=$O/loupt_f32
DW=$W/data/water
DS=$W/data/sto
SCRM=$W/out/scr1/m
stopper() {
    while [ ! -f $O/DONE ]; do pkill -STOP -f "$SCRM" 2>/dev/null; sleep 1; done
    pkill -CONT -f "$SCRM" 2>/dev/null
}
stopper &
SP=$!
sleep 8
echo "=== $(date +%T) screen held; GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm --format=csv,noheader)"
l2() {
    case $1 in
        none) echo "" ;;
        S) echo "--layer2 S --Cm 16 --H2 32" ;;
        E) echo "--layer2 E --Cm 16 --C2 32 --K2e 16 --H2 32" ;;
    esac
}
run() {
    local nm=$1; shift
    timeout 600 $B "$@" --name $nm 2>&1 | grep -E "^bench:|^check:|^force pass|^RESULT|rror" | sed "s/^/[$nm] /"
}
for rc in 3.6 4.0 4.5; do for v in none S E; do for c in 32 64; do for n3 in 0 8; do
    run w_r${rc}_${v}_C${c}_n${n3} --train $DW/valid.xyz --z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 --lmax 2 --rc $rc --C $c \
        --K2 $((c / 2)) --K3 $n3 --H 64 $(l2 $v) --bench 8,8,8
done; done; done; done
for rc in 4.0 4.6; do for L in 2 3; do for v in none S E; do for c in 32 64; do for n3 in 0 8; do
    run s_r${rc}_L${L}_${v}_C${c}_n${n3} --train $DS/valid.xyz --rc $rc --lmax $L --C $c --K2 $((c / 2)) --K3 $n3 --H 64 $(l2 $v) \
        --bench 10,10,10
done; done; done; done; done
echo "=== $(date +%T) end; GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm --format=csv,noheader)"
touch $O/DONE
wait $SP
echo "=== $(date +%T) screen released"
