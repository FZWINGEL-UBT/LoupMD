#!/bin/bash
# Loup-T phase-1 screen on the Colab A100 (plans/fast-student-redesign.md 7.1, every variant; owner 30 Nov).
#   native (src/train/loupt, float32): water r_c 3.6/4.0/4.5 x layer 2 none/S/E x C 32/64 x nu3 off/on, 400 epochs;
#                                      sto  r_c 4.0/4.6 x lmax 2/3 x layer 2 none/S/E x C 32/64 x nu3 off/on, 150 epochs
#   B2-Q (LR-SK trainer, r_max2 = r_max): water r_c 3.6/4.0/4.5 x taper 16,16,16 / 32,32,32 (no field), 400 epochs;
#                                      sto r_c 4.0/4.6 x lmax 2/3 (field on), 150 epochs
# Our trainers are paused (SIGSTOP) while ft4 times its bundles, and none starts then.
set -uo pipefail
TAG=${1:-scr1}
W=/content/w
O=$W/out/$TAG
M=$O/m
mkdir -p $M
exec > >(tee -a $O/scr.log) 2>&1
cp $W/out/sm1/loupt_f32 $W/out/sm1/loupt_f64 $O/
B=$O/loupt_f32
DW=$W/data/water
DS=$W/data/sto
PY=python3
NVL=$($PY -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13", "lib"))' 2>/dev/null)
export LD_LIBRARY_PATH=$W/lib/rt:${NVL:+$NVL:}/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export LOUP_LRSK_FT_LIB=$W/lib/trainer/libloup_lrsk_full_train_v3.so
export LOUP_LRSK_TRAIN_LIB=$LOUP_LRSK_FT_LIB
export PYTHONDONTWRITEBYTECODE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

ft4_speed() { grep -q "speed:" $W/out/ft4/ft4.log 2>/dev/null && [ ! -f $W/out/ft4/DONE ]; }
hold() { while ft4_speed; do sleep 10; done; }
pauser() {
    local st=0
    while [ ! -f $O/DONE ]; do
        if ft4_speed; then
            pkill -STOP -f "$M" 2>/dev/null
            [ $st = 0 ] && { echo "=== $(date +%T) paused for ft4's speed phase"; st=1; }
        elif [ $st = 1 ]; then
            pkill -CONT -f "$M" 2>/dev/null; echo "=== $(date +%T) resumed"; st=0
        fi
        sleep 3
    done
}
pauser &
PAUSER=$!

# --- float32 against float64 on the same (initial) weights
for spec in "water|--train $DW/train_aug.xyz --valid $DW/valid.xyz --z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 --rc 4.0 --K3 8 --layer2 E" \
            "sto|--train $DS/train.xyz --valid $DS/valid.xyz --rc 4.6 --lmax 3 --K3 8 --layer2 E"; do
    nm=${spec%%|*}; a=${spec#*|}
    for b in f32 f64; do
        echo "=== $(date +%T) same weights, $nm, $b"
        $O/loupt_$b $a --epochs 0 --out $O/same --name ${nm}_$b 2>&1 | grep -E "\[valid\]|\[train\]"
    done
done

WAT="--train $DW/train_aug.xyz --valid $DW/valid.xyz --test $DW/teacher-test.xyz --extra close=$DW/close_test.xyz \
 --w-stress 30 --w-ei 1 --mol-loss 18 --weight-decay 1e-4 --lmax 2 --nb 8 --kappa 16 --a0 0.05 --bs 4 --lr-final 1e-4 \
 --soap-every 8 --warp 2.0 --lr-peak 0.008 --scale-exclude-regime close --z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 \
 --regime-weight close=0.03 --epochs 400 --print-every 50"
STO="--train $DS/train.xyz --valid $DS/valid.xyz --test $DS/teacher-test.xyz \
 --w-stress 40 --w-ei 1 --weight-decay 2e-4 --nb 8 --kappa 6.0 --a0 0.05 --bs 4 --lr-peak 0.01 --lr-final 5e-5 \
 --soap-every 8 --warp 0.0 --epochs 150 --print-every 25"
QWBASE="--train $DW/train_aug.xyz --valid $DW/valid.xyz --test $DW/teacher-test.xyz --extra-eval close_test=$DW/close_test.xyz \
  --w-stress 30.0 --w-ei 1.0 --mol-key mol_id --mol-loss 18.0 --w-lr-reg 1e-4 --rad-smooth 0.0 --wd-ro 0.0 \
  --weight-decay 1e-4 --lmax 2 --n-base 8 --n-base2 8 --sym --pair-mlp-width 0 --kappa 16.0 --a0 0.05 \
  --field-mlp-width 32 --batch-size 4 --lr-final 1e-4 --soap-every 8 --readout-depth 1 --readout-width 64 \
  --radial-warp 2.0 --epochs 400 --lr-peak 0.008 --scale-exclude-regime close --z-c 2.0 \
  --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 --regime-weight close=0.03 --seed 21 --lfeat 2 --c0 2 --c1 2 --c2 0 \
  --sw-mp --mp-cap 32.0 --ef-cap 32.0"
QSBASE="--train $DS/train.xyz --valid $DS/valid.xyz --test $DS/teacher-test.xyz --w-stress 40.0 --w-ei 1.0 \
  --w-lr-reg 1e-4 --rad-smooth 1e-4 --wd-ro 5e-4 --weight-decay 2e-4 --n-base 8 --n-base2 4 --sym --pair-mlp-width 0 \
  --kappa 6.0 --a0 0.05 --field-mlp-width 32 --batch-size 4 --lr-peak 0.01 --lr-final 5e-5 --soap-every 8 \
  --readout-depth 1 --readout-width 64 --radial-warp 0.0 --epochs 150 --seed 1 --lfeat 1 \
  --c0 4 --c1 4 --c2 0 --pol-field --pol-gram --sw-mp --mp-cap 4.0 --ef-cap 4.0"

l2() {  # layer-2 flags
    case $1 in
        none) echo "" ;;
        S) echo "--layer2 S --Cm 16 --H2 32" ;;
        E) echo "--layer2 E --Cm 16 --C2 32 --K2e 16 --H2 32" ;;
    esac
}
NAT=()
for rc in 3.6 4.0 4.5; do for v in none S E; do for c in 32 64; do for n3 in 0 8; do
    NAT+=("w_r${rc}_${v}_C${c}_n${n3}|$WAT --rc $rc --C $c --K2 $((c / 2)) --K3 $n3 --H 64 $(l2 $v)")
done; done; done; done
for rc in 4.0 4.6; do for L in 2 3; do for v in none S E; do for c in 32 64; do for n3 in 0 8; do
    NAT+=("s_r${rc}_L${L}_${v}_C${c}_n${n3}|$STO --rc $rc --lmax $L --C $c --K2 $((c / 2)) --K3 $n3 --H 64 $(l2 $v)")
done; done; done; done; done
QQ=()
for rc in 3.6 4.0 4.5; do for t in 16 32; do
    QQ+=("w_r${rc}_Q_C${t}|$QWBASE --taper $t,$t,$t --r-max $rc --r-max2 $rc")
done; done
QQ+=("s_r4.0_L2_Q|$QSBASE --lmax 2 --taper 16,16,16 --r-max 4.0 --r-max2 4.0")
QQ+=("s_r4.6_L2_Q|$QSBASE --lmax 2 --taper 16,16,16 --r-max 4.6 --r-max2 4.6")
QQ+=("s_r4.0_L3_Q|$QSBASE --lmax 3 --taper 16,16,12,8 --r-max 4.0 --r-max2 4.0")
QQ+=("s_r4.6_L3_Q|$QSBASE --lmax 3 --taper 16,16,12,8 --r-max 4.6 --r-max2 4.6")
echo "=== $(date +%T) ${#NAT[@]} native runs, ${#QQ[@]} B2-Q runs"

queue() {  # kind P items...
    local kind=$1 P=$2; shift 2
    local pids=()
    for it in "$@"; do
        local nm=${it%%|*} a=${it#*|}
        [ -f $M/$nm.done ] && continue
        hold
        while [ $(jobs -rp | wc -l) -ge $P ]; do sleep 2; done
        hold
        if [ $kind = nat ]; then
            ( timeout 14400 $B $a --out $M --name $nm > $M/$nm.log 2>&1; e=$?
              grep "^RESULT" $M/$nm.log | sed "s/^RESULT //" >> $O/results.jsonl
              echo "$(date +%T) $nm exit $e $(grep -oE 'trained in [0-9.]+ s \([0-9.]+ s/epoch\)' $M/$nm.log) $(grep -oE '\[valid\] E=[0-9.]+ meV/atom F=[0-9.]+' $M/$nm.log)"
              touch $M/$nm.done ) &
        else
            mkdir -p $M/$nm
            ( cd $M/$nm && PYTHONPATH=$W/tpy timeout 14400 $PY -u $W/tpy/lrsk_full_trainer_zbl.py --name $nm --out-dir $M/$nm $a \
                > $M/$nm/train.log 2>&1; e=$?
              echo "$(date +%T) $nm exit $e $(grep -E '\] F=' $M/$nm/train.log | tail -4 | tr '\n' ' ' | cut -c1-300)"
              touch $M/$nm.done ) &
        fi
        pids+=($!)
    done
    wait "${pids[@]}"
}
queue q 2 "${QQ[@]}" &
QP=$!
queue nat 2 "${NAT[@]}" &
NP=$!
wait $QP $NP
echo "=== $(date +%T) end"
touch $O/DONE
kill $PAUSER 2>/dev/null
tar -czf $W/out_${TAG}.tgz --exclude="*.loupt" -C $W/out $TAG 2>/dev/null
