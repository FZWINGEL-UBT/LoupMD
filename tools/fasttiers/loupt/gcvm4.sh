#!/bin/bash
# Loup-T trainer on the A100 VM: float64 gradient checks, round 4 (centred node energies; B2-E)
set -uo pipefail
TAG=${1:-gc4}
W=/content/w
O=$W/out/$TAG
mkdir -p $O
exec > >(tee -a $O/gc.log) 2>&1
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
cd $W/lt
echo "=== $(date +%T) build"
$NVCC -O3 -std=c++17 -arch=sm_80 -DLOUPT_F64 src/train/loupt/loupt.cu -lcublas -o $O/loupt_f64 2>&1 | grep -E "rror" | head -30
B=$O/loupt_f64
DW=$W/data/water
DS=$W/data/sto
WZ="--z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0"
run() { echo "=== $(date +%T) $1"; shift; timeout 900 "$B" --gradcheck "$@" 2>&1 | grep -v "^  F\[\|^  Vir\[" | tail -40; echo "exit ${PIPESTATUS[0]}"; }
run "water L1 all" --train $DW/train_aug.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --H 32
run "water nu3 + B2-S" --train $DW/train_aug.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --K3 4 --H 32 --layer2 S --Cm 8 --H2 16
run "water close (switch) nu3 + B2-S" --train $DW/close_test.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --K3 4 --H 32 --layer2 S --Cm 8 --H2 16
run "water nu3 + B2-E" --train $DW/train_aug.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --K3 4 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16
run "water close (switch) B2-E" --train $DW/close_test.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16
run "sto lmax3 nu3 + B2-E" --train $DS/train.xyz --rc 4.6 --lmax 3 --C 16 --K2 8 --K3 4 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16
run "sto lmax1 B2-E softnorm off" --train $DS/train.xyz --rc 4.6 --lmax 1 --C 16 --K2 8 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16 --softnorm 0
echo "=== $(date +%T) end"
touch $O/DONE
