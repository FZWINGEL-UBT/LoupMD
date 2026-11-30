#!/usr/bin/env bash
# Edge-lean presets on the Colab A100, after ft3.sh (plans/fast-tiers.md). The step census showed that the L1 and
# LR-SK edge kernels cost edges x (lmax + 1)^2 x n_base and not channels, so route 1's channel cuts bought little.
# These keep the deployed students' channels and cut only cutoffs (and lmax for SrTiO3):
#   WE1 : water_zG's recipe, 16,16,16, lfeat 2, c 2,2, r 3.9 / 4.6
#   WE2 : the same at WLb's cutoffs, r 3.7 / 4.6 (WLb: 8,8,8, lfeat 1)
#   WE3 : the same at r 3.7 / 4.2
#   SE1 : sto_final's recipe at SLb's lmax 2 and cutoff 4.0, channels 16,16,16, c 4,4 (SLb: 12,8,8, c 2,2)
# then the checks of ftjob.sh: engine vs PyTorch, accuracy, MD, blocks, sustained NVE against W0 / WLb and S0d / SLb.
# usage: ft4.sh [tag]
set -u
W=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-ft4}
OUT=$W/out/$TAG
mkdir -p "$OUT"
exec > >(tee -a "$OUT/ft4.log") 2>&1
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
echo "=== $(date '+%T') waiting for out/ft3/DONE"
while [ ! -f "$W/out/ft3/DONE" ]; do sleep 30; done
NVL=$($PY -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13", "lib"))' 2>/dev/null)
export LD_LIBRARY_PATH=$W/lib/rt:${NVL:+$NVL:}/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
[ -f "$NVL/libnvrtc.so.13" ] && export LOUP_NVRTC=$NVL/libnvrtc.so.13
export LOUP_LRSK_FT_LIB=$W/lib/trainer/libloup_lrsk_full_train_v3.so
export LOUP_LRSK_TRAIN_LIB=$LOUP_LRSK_FT_LIB
export LOUP_LIB=$W/lib/libloupmd.so
export PYTHONPATH=$W/py
DW=$W/data/water
DS=$W/data/sto
B=$W/bundles
FB="$PY -u $W/ftbench.py"
fresh() { LOUP_CACHE_DIR=$(mktemp -d) "$@"; }
snap() { tar -czf "$W/out_${TAG}_partial.tgz" -C "$W/out" "$TAG" 2>/dev/null; }

WBASE="--train $DW/train_aug.xyz --valid $DW/valid.xyz --test $DW/teacher-test.xyz --extra-eval close_test=$DW/close_test.xyz \
  --w-stress 30.0 --w-ei 1.0 --mol-key mol_id --mol-loss 18.0 --w-lr-reg 1e-4 --rad-smooth 0.0 --wd-ro 0.0 \
  --weight-decay 1e-4 --lmax 2 --n-base 8 --n-base2 8 --sym --pair-mlp-width 0 --kappa 16.0 --a0 0.05 \
  --field-mlp-width 32 --batch-size 4 --lr-final 1e-4 --soap-every 8 --readout-depth 1 --readout-width 64 \
  --radial-warp 2.0 --epochs 1200 --lr-peak 0.008 --scale-exclude-regime close --z-c 2.0 \
  --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 --regime-weight close=0.03 --seed 21 --lfeat 2 --taper 16,16,16 --c0 2 --c1 2 --c2 0 \
  --pol-field --pol-gram --sw-mp --mp-cap 32.0 --ef-cap 32.0"
SBASE="--train $DS/train.xyz --valid $DS/valid.xyz --test $DS/teacher-test.xyz --w-stress 40.0 --w-ei 1.0 \
  --w-lr-reg 1e-4 --rad-smooth 1e-4 --wd-ro 5e-4 --weight-decay 2e-4 --n-base 8 --n-base2 4 --sym --pair-mlp-width 0 \
  --kappa 6.0 --a0 0.05 --field-mlp-width 32 --batch-size 4 --lr-peak 0.01 --lr-final 5e-5 --soap-every 8 \
  --readout-depth 1 --readout-width 64 --radial-warp 0.0 --epochs 300 --seed 1 --lfeat 1 \
  --c0 4 --c1 4 --c2 0 --pol-field --pol-gram --sw-mp --mp-cap 4.0 --ef-cap 4.0"
declare -A FL=(
    [WE1]="$WBASE --r-max 3.9 --r-max2 4.6"
    [WE2]="$WBASE --r-max 3.7 --r-max2 4.6"
    [WE3]="$WBASE --r-max 3.7 --r-max2 4.2"
    [SE1]="$SBASE --lmax 2 --taper 16,16,16 --r-max 4.0 --r-max2 4.0"
)
ORDER=(WE1 WE2 WE3 SE1)
PIDS=()
echo "=== $(date '+%T') training"
for v in "${ORDER[@]}"; do
    mkdir -p "$OUT/train/$v"
    ( PYTHONPATH=$W/tpy $PY -u "$W/tpy/lrsk_full_trainer_zbl.py" --name "$v" --out-dir "$OUT/train/$v" ${FL[$v]} \
        > "$OUT/train/$v/train.log" 2>&1; echo "$(date '+%T') $v exit $?" ) &
    PIDS+=($!)
    sleep 20
done
wait "${PIDS[@]}"  # not a plain wait: it would also wait for the tee of the log (exec > >(tee ...)) and hang
for v in "${ORDER[@]}"; do echo "--- $v"; grep -E "\] F=|Saved|Error|Traceback" "$OUT/train/$v/train.log" | tail -5; done
snap

echo "=== $(date '+%T') export and engine check"
CHK=()
for v in "${ORDER[@]}"; do
    p=$OUT/train/$v/$v.pt
    [ -f "$p" ] || { echo "$v: no checkpoint"; continue; }
    $PY -m loupmd.export.ilmlip --checkpoint "$p" --output "$B/$v.loup" 2>&1 | tail -1
    CHK+=("$v=$p:$B/$v.loup")
    [ "${v:0:1}" = S ] && CHK[-1]="${CHK[-1]}@$DS/valid.xyz"
done
$PY -u "$W/check_split.py" "$OUT/chk" "$DW/valid.xyz" "${CHK[@]}" 2>&1 | grep -v -i warn \
    | tee "$OUT/check.log" | grep -E "engine full vs" | cut -c1-200
cp "$B"/WE*.loup "$B"/SE1.loup "$OUT/" 2>/dev/null
snap

echo "=== $(date '+%T') accuracy, MD, blocks"
for v in WE1 WE2 WE3; do
    [ -f "$B/$v.loup" ] || continue
    fresh $FB eval --bundle "$B/$v.loup" --set valid="$DW/valid.xyz" test="$DW/teacher-test.xyz" \
        close="$DW/close_test.xyz" --out "$OUT/eval.jsonl" 2>&1 | grep -v -i warn
    fresh $FB md --bundle "$B/$v.loup" --sys water --equil-ps 2 --nve-ps 10 --out "$OUT/md.jsonl" 2>&1 \
        | grep -v -i warn | cut -c1-300
    fresh $FB md --bundle "$B/$v.loup" --sys water --dt 1.0 --equil-ps 2 --nve-ps 10 --tag dt1.0 \
        --out "$OUT/md.jsonl" 2>&1 | grep -v -i warn | cut -c1-300
    fresh $FB blocks --bundle "$B/$v.loup" --sys water --blocks 20 --ps 2 --out "$OUT/blocks.jsonl" 2>&1 | grep -v -i warn
done
if [ -f "$B/SE1.loup" ]; then
    fresh $FB eval --bundle "$B/SE1.loup" --set valid="$DS/valid.xyz" test="$DS/teacher-test.xyz" \
        --out "$OUT/eval.jsonl" 2>&1 | grep -v -i warn
    fresh $FB md --bundle "$B/SE1.loup" --sys sto --equil-ps 2 --nve-ps 10 --out "$OUT/md.jsonl" 2>&1 | grep -v -i warn \
        | cut -c1-300
    fresh $FB md --bundle "$B/SE1.loup" --sys sto --temp 900 --equil-ps 2 --nve-ps 5 --tag hot --out "$OUT/md.jsonl" \
        2>&1 | grep -v -i warn | cut -c1-300
    fresh $FB blocks --bundle "$B/SE1.loup" --sys sto --temp 900 --blocks 10 --ps 2 --out "$OUT/blocks.jsonl" 2>&1 \
        | grep -v -i warn
fi
snap

echo "=== $(date '+%T') speed: sustained NVE, dt 1e-4, baseline first and last, two rounds in opposite order"
speed_set() {  # sys n bundles...
    local s=$1 n=$2; shift 2
    local fw=("$@") rv=()
    for ((i = ${#fw[@]} - 1; i >= 0; i--)); do rv+=("${fw[$i]}"); done
    for v in "${fw[@]}" "${fw[0]}" "${rv[@]}"; do
        [ -f "$B/$v.loup" ] || continue
        fresh $FB speed --bundle "$B/$v.loup" --sys "$s" --n "$n" --steps 300 --warm 60 --sustain 3.0 \
            --out "$OUT/speed.jsonl" 2>&1 | grep -v -i warn | cut -c1-260
        nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader
    done
}
speed_set water 331776 W0 WLb WE1 WE2 WE3
speed_set sto 320000 S0d SLb SE1
echo "=== $(date '+%T') end"
touch "$OUT/DONE"
tar -czf "$W/out_$TAG.tgz" -C "$W/out" "$TAG"
