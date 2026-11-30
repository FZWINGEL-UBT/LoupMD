#!/bin/bash
# Loup-T trainer on the A100 VM: float32 smoke trainings (per-epoch time, losses fall, metrics sane)
# Holds off while ft4 times its bundles (its log shows "speed:" and no DONE yet).
set -uo pipefail
TAG=${1:-sm1}
W=/content/w
O=$W/out/$TAG
mkdir -p $O
exec > >(tee -a $O/sm.log) 2>&1
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
cd $W/lt
echo "=== $(date +%T) build"
$NVCC -O3 -std=c++17 -arch=sm_80 src/train/loupt/loupt.cu -lcublas -o $O/loupt_f32 2>&1 | grep -E "rror" | head -30
$NVCC -O3 -std=c++17 -arch=sm_80 -DLOUPT_F64 src/train/loupt/loupt.cu -lcublas -o $O/loupt_f64 2>&1 | grep -E "rror" | head -30
B=$O/loupt_f32
DW=$W/data/water
DS=$W/data/sto
hold() {
    while grep -q "speed:" $W/out/ft4/ft4.log 2>/dev/null && [ ! -f $W/out/ft4/DONE ]; do sleep 30; done
}
WAT="--train $DW/train_aug.xyz --valid $DW/valid.xyz --test $DW/teacher-test.xyz --extra close=$DW/close_test.xyz \
 --w-stress 30 --w-ei 1 --mol-loss 18 --weight-decay 1e-4 --lmax 2 --nb 8 --kappa 16 --a0 0.05 --bs 4 --lr-final 1e-4 \
 --soap-every 8 --warp 2.0 --lr-peak 0.008 --scale-exclude-regime close --z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 \
 --regime-weight close=0.03"
STO="--train $DS/train.xyz --valid $DS/valid.xyz --test $DS/teacher-test.xyz \
 --w-stress 40 --w-ei 1 --weight-decay 2e-4 --nb 8 --kappa 6.0 --a0 0.05 --bs 4 --lr-peak 0.01 --lr-final 5e-5 \
 --soap-every 8 --warp 0.0"
run() { hold; echo "=== $(date +%T) $1"; shift; timeout 3600 "$@" 2>&1 | tail -25; echo "exit ${PIPESTATUS[0]}"; }
run "water L1 C32 rc4.0, 20 ep" $B $WAT --rc 4.0 --C 32 --K2 16 --H 64 --epochs 20 --print-every 2 --out $O/m --name wl1
run "water L1 C32 rc4.0 f64, 2 ep (f32 vs f64 timing/agreement)" $O/loupt_f64 $WAT --rc 4.0 --C 32 --K2 16 --H 64 --epochs 2 --print-every 1 --out $O/m --name wl1d
run "water B2-S C32 rc4.0, 20 ep" $B $WAT --rc 4.0 --C 32 --K2 16 --H 64 --layer2 S --Cm 16 --H2 32 --epochs 20 --print-every 2 --out $O/m --name wbs
run "water nu3 B2-E C32 rc4.0, 20 ep" $B $WAT --rc 4.0 --C 32 --K2 16 --K3 8 --H 64 --layer2 E --Cm 16 --C2 32 --K2e 16 --H2 32 --epochs 20 --print-every 2 --out $O/m --name wbe
run "sto L1 C32 rc4.6 lmax2, 20 ep" $B $STO --rc 4.6 --lmax 2 --C 32 --K2 16 --H 64 --epochs 20 --print-every 2 --out $O/m --name sl1
run "sto B2-E C32 rc4.6 lmax3, 20 ep" $B $STO --rc 4.6 --lmax 3 --C 32 --K2 16 --H 64 --layer2 E --Cm 16 --C2 32 --K2e 16 --H2 32 --epochs 20 --print-every 2 --out $O/m --name sbe
echo "=== $(date +%T) end"
touch $O/DONE
