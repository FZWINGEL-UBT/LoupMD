#!/bin/bash
# Loup-T trainer on the A100 VM: float64 gradient checks, round 5 (water noise floor: larger parameter steps)
set -uo pipefail
TAG=${1:-gc5}
W=/content/w
O=$W/out/$TAG
mkdir -p $O
exec > >(tee -a $O/gc.log) 2>&1
B=$W/out/gc4/loupt_f64
DW=$W/data/water
WZ="--z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0"
run() { echo "=== $(date +%T) $1"; shift; timeout 900 "$B" --gradcheck "$@" 2>&1 | grep -v "^  F\[\|^  Vir\[" | grep -E "rel|worst|PASS|FAIL|loss weights" | tail -40; echo "exit ${PIPESTATUS[0]}"; }
E="--train $DW/train_aug.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --K3 4 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16"
C="--train $DW/close_test.xyz $WZ --rc 4.0 --lmax 2 --C 16 --K2 8 --H 32 --layer2 E --Cm 8 --C2 8 --K2e 4 --H2 16"
run "water nu3 + B2-E, h 1e-5" $E --gc-h 1e-5
run "water nu3 + B2-E, h 1e-4" $E --gc-h 1e-4
run "water close B2-E, h 1e-4" $C --gc-h 1e-4
run "water nu3 + B2-E, h 1e-6 again (repeatability)" $E
echo "=== $(date +%T) end"
touch $O/DONE
