#!/usr/bin/env bash
# FACTO-inspired variants (arXiv 2611.03276) on the Colab A100, after ftjob.sh and ftprof.sh (plans/fast-tiers.md):
#   WP  : water_zG's recipe without the polarisation field (the LR block as a plain factorised pair reduction,
#         q and p on atoms, no Phi / E field, no field MLP), cutoffs 4.2 / 5.8
#   WS  : water_zG with one shared cutoff for both interactions, 4.6 / 4.6 (FACTO: one geometry, reused by all blocks)
#   WPS : both
#   SP  : sto_final's recipe without the polarisation field (its cutoffs are already shared, 4.6 / 4.6)
# then the same checks as ftjob.sh: engine vs PyTorch, accuracy, MD, blocks, sustained NVE against W0 / S0d.
# usage: ft2.sh [tag]
set -u
W=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-ft2}
OUT=$W/out/$TAG
mkdir -p "$OUT"
exec > >(tee -a "$OUT/ft2.log") 2>&1
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
echo "=== $(date '+%T') waiting for out/prof/DONE"
while [ ! -f "$W/out/prof/DONE" ]; do sleep 30; done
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
  --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 --regime-weight close=0.03 --seed 21 --lfeat 2 --taper 16,16,16 --c0 2 --c1 2 --c2 0"
SBASE="--train $DS/train.xyz --valid $DS/valid.xyz --test $DS/teacher-test.xyz --w-stress 40.0 --w-ei 1.0 \
  --w-lr-reg 1e-4 --rad-smooth 1e-4 --wd-ro 5e-4 --weight-decay 2e-4 --n-base 8 --n-base2 4 --sym --pair-mlp-width 0 \
  --kappa 6.0 --a0 0.05 --field-mlp-width 32 --batch-size 4 --lr-peak 0.01 --lr-final 5e-5 --soap-every 8 \
  --readout-depth 1 --readout-width 64 --radial-warp 0.0 --epochs 300 --seed 1 --lmax 3 --lfeat 1 --taper 16,16,12,8 \
  --c0 4 --c1 4 --c2 0 --r-max 4.6 --r-max2 4.6"
declare -A FL=(
    [WP]="$WBASE --sw-mp --mp-cap 32.0 --r-max 4.2 --r-max2 5.8"
    [WS]="$WBASE --pol-field --pol-gram --sw-mp --mp-cap 32.0 --ef-cap 32.0 --r-max 4.6 --r-max2 4.6"
    [WPS]="$WBASE --sw-mp --mp-cap 32.0 --r-max 4.6 --r-max2 4.6"
    [SP]="$SBASE --sw-mp --mp-cap 4.0"
)
ORDER=(WP WS WPS SP)
echo "=== $(date '+%T') training"
for v in "${ORDER[@]}"; do
    mkdir -p "$OUT/train/$v"
    ( PYTHONPATH=$W/tpy $PY -u "$W/tpy/lrsk_full_trainer_zbl.py" --name "$v" --out-dir "$OUT/train/$v" ${FL[$v]} \
        > "$OUT/train/$v/train.log" 2>&1; echo "$(date '+%T') $v exit $?" ) &
    sleep 20
done
wait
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
cp "$B"/WP*.loup "$B"/WS.loup "$B"/SP.loup "$OUT/" 2>/dev/null
snap

echo "=== $(date '+%T') accuracy, MD, blocks"
for v in WP WS WPS; do
    [ -f "$B/$v.loup" ] || continue
    fresh $FB eval --bundle "$B/$v.loup" --set valid="$DW/valid.xyz" test="$DW/teacher-test.xyz" \
        close="$DW/close_test.xyz" --out "$OUT/eval.jsonl" 2>&1 | grep -v -i warn
    fresh $FB md --bundle "$B/$v.loup" --sys water --equil-ps 2 --nve-ps 10 --out "$OUT/md.jsonl" 2>&1 \
        | grep -v -i warn | cut -c1-300
    fresh $FB blocks --bundle "$B/$v.loup" --sys water --blocks 20 --ps 2 --out "$OUT/blocks.jsonl" 2>&1 | grep -v -i warn
done
if [ -f "$B/SP.loup" ]; then
    fresh $FB eval --bundle "$B/SP.loup" --set valid="$DS/valid.xyz" test="$DS/teacher-test.xyz" --out "$OUT/eval.jsonl" \
        2>&1 | grep -v -i warn
    fresh $FB md --bundle "$B/SP.loup" --sys sto --equil-ps 2 --nve-ps 10 --out "$OUT/md.jsonl" 2>&1 | grep -v -i warn \
        | cut -c1-300
    fresh $FB md --bundle "$B/SP.loup" --sys sto --temp 900 --equil-ps 2 --nve-ps 5 --tag hot --out "$OUT/md.jsonl" 2>&1 \
        | grep -v -i warn | cut -c1-300
    fresh $FB blocks --bundle "$B/SP.loup" --sys sto --temp 900 --blocks 10 --ps 2 --out "$OUT/blocks.jsonl" 2>&1 \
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
speed_set water 5184 W0 WP WS WPS
speed_set sto 5000 S0d SP
speed_set water 331776 W0 WP WS WPS
speed_set sto 320000 S0d SP
echo "=== $(date '+%T') end"
touch "$OUT/DONE"
tar -czf "$W/out_$TAG.tgz" -C "$W/out" "$TAG"
