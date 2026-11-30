#!/usr/bin/env bash
# Fast-tier probe on one Colab A100 (plans/fast-tiers.md): engine checks of the split bundles, impulse MTS on the
# deployed students, 12 students trained with the water_zG / sto_final recipes (lighter presets and one-layer
# students), their accuracy, MD observables and stability, and the sustained NVE step against the baselines.
# usage: ftjob.sh <tag>        (from /content/w; the watcher stops at out/<tag>/DONE)
set -u
W=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-ft}
OUT=$W/out/$TAG
mkdir -p "$OUT"
exec > >(tee -a "$OUT/ftjob.log") 2>&1
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
ph() { echo "=== $(date '+%T') $*"; }
snap() { tar -czf "$W/out_${TAG}_partial.tgz" -C "$W/out" . 2>/dev/null; }
ph "start; torch $($PY -c 'import torch; print(torch.__version__, torch.version.cuda)')"
TV=$($PY -c 'import torch; print(torch.__version__)')
echo "torch==$TV" > "$OUT/constraints.txt"
$PY -m pip install -q -c "$OUT/constraints.txt" mace-torch==0.3.16 matscipy > "$OUT/pip.log" 2>&1 || {
    echo "pip with constraints failed; mace-torch without dependencies"
    $PY -m pip install -q --no-deps mace-torch==0.3.16 >> "$OUT/pip.log" 2>&1
    $PY -m pip install -q e3nn==0.4.4 opt_einsum opt_einsum_fx ase torch-ema prettytable matscipy h5py torchmetrics \
        python-hostlist configargparse GitPython pyyaml tqdm lmdb orjson >> "$OUT/pip.log" 2>&1
}
echo "torch after pip: $($PY -c 'import torch; print(torch.__version__)')"
NVL=$($PY -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13", "lib"))' 2>/dev/null)
export LD_LIBRARY_PATH=$W/lib/rt:${NVL:+$NVL:}/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
[ -f "$NVL/libnvrtc.so.13" ] && export LOUP_NVRTC=$NVL/libnvrtc.so.13
export LOUP_LRSK_FT_LIB=$W/lib/trainer/libloup_lrsk_full_train_v3.so
export LOUP_LRSK_TRAIN_LIB=$LOUP_LRSK_FT_LIB
export LOUP_LIB=$W/lib/libloupmd.so
export PYTHONPATH=$W/py
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit --format=csv,noheader | tee "$OUT/gpu.txt"
DW=$W/data/water
DS=$W/data/sto
ST=$W/students
B=$W/bundles
mkdir -p "$B"
cp "$ST"/*.loup "$B/"
FB="$PY -u $W/ftbench.py"
fresh() { LOUP_CACHE_DIR=$(mktemp -d) "$@"; }

if [ "${TAG#smoke}" != "$TAG" ]; then  # every command once at a tiny size, before the full job
    ph "smoke"
    $PY -u "$W/check_split.py" "$OUT/chk" "$DW/valid.xyz" W0="$ST/W0.pt:$ST/W0.loup" \
        S0d="$ST/S0d.pt:$ST/S0d.loup@$DS/valid.xyz" 2>&1 | grep -v -i warn
    fresh $FB eval --bundle "$ST/W0.loup" --set valid="$DW/valid.xyz" close="$DW/close_test.xyz" --out "$OUT/eval.jsonl"
    fresh $FB eval --bundle "$ST/S0d.loup" --set valid="$DS/valid.xyz" --out "$OUT/eval.jsonl"
    fresh $FB md --bundle "$ST/W0.loup" --sys water --n 648 --equil-ps 0.2 --nve-ps 0.5 --rdf-every-fs 100 \
        --out "$OUT/md.jsonl" | cut -c1-400
    fresh $FB md --bundle "$ST/S0d.loup" --sys sto --n 320 --temp 900 --equil-ps 0.2 --nve-ps 0.5 --rdf-every-fs 100 \
        --tag hot --out "$OUT/md.jsonl" | cut -c1-400
    fresh $FB blocks --bundle "$ST/S0d.loup" --sys sto --n 320 --temp 900 --blocks 2 --ps 0.2 --out "$OUT/blocks.jsonl"
    fresh $FB mts --pt "$ST/W0.pt" --bundle "$ST/W0.loup" --sys water --n 648 --ps 0.2 --equil-ps 0.1 \
        --runs 1:0.5,3:0.5 --diag-fs 10 --rdf-every-fs 50 --work "$OUT/mts" --out "$OUT/mts.jsonl" | cut -c1-400
    fresh $FB speed --bundle "$ST/W0.loup" --sys water --n 5184 --steps 100 --warm 20 --sustain 0.3 --out "$OUT/speed.jsonl"
    fresh $FB speed --bundle "$OUT/mts/W0_F.loup" --sys water --n 5184 --steps 100 --warm 20 --sustain 0.3 \
        --out "$OUT/speed.jsonl"
    ph "smoke: one-layer training, 2 epochs"
    mkdir -p "$OUT/w1"
    PYTHONPATH=$W/tpy $PY -u "$W/tpy/lrsk_full_trainer_zbl.py" --name W1s --out-dir "$OUT/w1" \
        --train "$DW/train_aug.xyz" --valid "$DW/valid.xyz" --test "$DW/valid.xyz" --mol-key mol_id --mol-loss 18.0 --lmax 2 --lfeat 1 \
        --taper 8,8,8 --n-base 8 --n-base2 8 --c0 0 --c1 0 --c2 0 --r-max 4.0 --r-max2 0.5 --radial-warp 2.0 \
        --z-c 2.0 --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 --regime-weight close=0.03 --scale-exclude-regime close \
        --soap-every 8 --epochs 2 > "$OUT/w1/train.log" 2>&1
    echo "exit $?"; tail -4 "$OUT/w1/train.log"
    $PY -u "$W/check_split.py" "$OUT/w1chk" "$DW/valid.xyz" W1s="$OUT/w1/W1s.pt" 2>&1 | grep -v -i warn
    ph "smoke end"
    touch "$OUT/DONE"
    exit 0
fi

# 1. the split bundles through the engine against the float64 PyTorch students
ph "check_split (deployed students)"
$PY -u "$W/check_split.py" "$OUT/chk" "$DW/valid.xyz" W0="$ST/W0.pt:$ST/W0.loup" \
    S0d="$ST/S0d.pt:$ST/S0d.loup@$DS/valid.xyz" 2>&1 | grep -v -i warn | tee "$OUT/check_split.log"
cp "$OUT/chk"/W0_F.loup "$OUT/chk"/S0d_F.loup "$B/" 2>/dev/null
snap

# 2. impulse MTS on the deployed students (5,184 water / 5,000 sto atoms, 10 ps each run), and plain Verlet at the
#    time steps that cost the same per simulated ps
ph "mts"
fresh $FB mts --pt "$ST/W0.pt" --bundle "$B/W0.loup" --sys water --ps 10 --equil-ps 2 \
    --runs 1:0.5,2:0.5,3:0.5,4:0.5,1:0.67,1:0.75,1:1.0,1:1.5,1:2.0 --work "$OUT/mts" --out "$OUT/mts.jsonl" 2>&1 | grep -v -i warn \
    | cut -c1-400
fresh $FB mts --pt "$ST/S0d.pt" --bundle "$B/S0d.loup" --sys sto --ps 10 --equil-ps 2 \
    --runs 1:1,2:1,3:1,4:1,1:1.25,1:1.4,1:2,1:3,1:4 --work "$OUT/mts" --out "$OUT/mts.jsonl" 2>&1 | grep -v -i warn | cut -c1-400
snap

# 3. students
WBASE="--train $DW/train_aug.xyz --valid $DW/valid.xyz --test $DW/teacher-test.xyz --extra-eval close_test=$DW/close_test.xyz \
  --w-stress 30.0 --w-ei 1.0 --mol-key mol_id --mol-loss 18.0 --w-lr-reg 1e-4 --rad-smooth 0.0 --wd-ro 0.0 \
  --weight-decay 1e-4 --lmax 2 --n-base 8 --n-base2 8 --sym --pair-mlp-width 0 --kappa 16.0 --a0 0.05 \
  --field-mlp-width 32 --batch-size 4 --lr-final 1e-4 --soap-every 8 --readout-depth 1 --readout-width 64 \
  --radial-warp 2.0 --epochs 1200 --lr-peak 0.008 --scale-exclude-regime close --z-c 2.0 \
  --rs-pair 1-1=1.1,1-8=0.8,8-8=2.0 --regime-weight close=0.03"
WLR="--pol-field --pol-gram --sw-mp --mp-cap 32.0 --ef-cap 32.0 --c2 0"
SBASE="--train $DS/train.xyz --valid $DS/valid.xyz --test $DS/teacher-test.xyz --w-stress 40.0 --w-ei 1.0 \
  --w-lr-reg 1e-4 --rad-smooth 1e-4 --wd-ro 5e-4 --weight-decay 2e-4 --n-base 8 --n-base2 4 --sym --pair-mlp-width 0 \
  --kappa 6.0 --a0 0.05 --field-mlp-width 32 --batch-size 4 --lr-peak 0.01 --lr-final 5e-5 --soap-every 8 \
  --readout-depth 1 --readout-width 64 --radial-warp 0.0 --epochs 300 --seed 1"
SLR="--pol-field --pol-gram --sw-mp --mp-cap 4.0 --ef-cap 4.0 --c2 0"
ONE="--c0 0 --c1 0 --c2 0 --r-max2 0.5"   # one layer: no charges, no dipoles, no pair edges (plans/fast-tiers.md)
declare -A FL=(
    [W0b]="$WBASE $WLR --seed 22 --lfeat 2 --taper 16,16,16 --c0 2 --c1 2 --r-max 4.2 --r-max2 5.8"
    [WLa]="$WBASE $WLR --seed 21 --lfeat 2 --taper 12,8,8 --c0 2 --c1 2 --r-max 3.9 --r-max2 5.0"
    [WLb]="$WBASE $WLR --seed 21 --lfeat 1 --taper 8,8,8 --c0 2 --c1 2 --r-max 3.7 --r-max2 4.6"
    [W1a]="$WBASE $ONE --seed 21 --lfeat 2 --taper 16,16,16 --r-max 5.5"
    [W1b]="$WBASE $ONE --seed 21 --lfeat 2 --taper 16,16,16 --r-max 4.5"
    [W1c]="$WBASE $ONE --seed 21 --lfeat 1 --taper 8,8,8 --r-max 4.0"
    [S0]="$SBASE $SLR --lmax 3 --lfeat 1 --taper 16,16,12,8 --c0 4 --c1 4 --r-max 4.6 --r-max2 4.6"
    [SLa]="$SBASE $SLR --lmax 2 --lfeat 1 --taper 16,12,8 --c0 4 --c1 4 --r-max 4.2 --r-max2 4.2"
    [SLb]="$SBASE $SLR --lmax 2 --lfeat 1 --taper 12,8,8 --c0 2 --c1 2 --r-max 4.0 --r-max2 4.0"
    [S1a]="$SBASE $ONE --lmax 3 --lfeat 1 --taper 16,16,12,8 --r-max 5.5"
    [S1b]="$SBASE $ONE --lmax 3 --lfeat 1 --taper 16,16,12,8 --r-max 4.4"
    [S1c]="$SBASE $ONE --lmax 2 --lfeat 1 --taper 12,8,8 --r-max 4.0"
)
ONE_LAYER=(W1a W1b W1c S1a S1b S1c)
train() {  # name [extra flags]
    local v=$1; shift
    mkdir -p "$OUT/train/$v"
    PYTHONPATH=$W/tpy $PY -u "$W/tpy/lrsk_full_trainer_zbl.py" --name "$v" --out-dir "$OUT/train/$v" ${FL[$v]} "$@" \
        > "$OUT/train/$v/train.log" 2>&1
    echo "$(date '+%T') $v exit $? $(grep -E 'elapsed' "$OUT/train/$v/train.log" | tail -1)"
}
ph "gradcheck"
PYTHONPATH=$W/tpy $PY -u "$W/tpy/lrsk_full_trainer_zbl.py" --gradcheck > "$OUT/gradcheck.log" 2>&1
grep -E "ALL FP64 GRADCHECKS PASSED|FAIL" "$OUT/gradcheck.log" | tail -3

ph "one-layer smoke (2 epochs, W1c and S1c shapes)"
for v in W1c S1c; do
    mkdir -p "$OUT/smoke/$v"
    PYTHONPATH=$W/tpy $PY -u "$W/tpy/lrsk_full_trainer_zbl.py" --name "${v}_smoke" --out-dir "$OUT/smoke/$v" ${FL[$v]} \
        --epochs 2 > "$OUT/smoke/$v/train.log" 2>&1
    echo "$v smoke exit $?"; tail -3 "$OUT/smoke/$v/train.log"
done
$PY -u "$W/check_split.py" "$OUT/smoke/chk" "$DW/valid.xyz" W1c_smoke="$OUT/smoke/W1c/W1c_smoke.pt" \
    S1c_smoke="$OUT/smoke/S1c/S1c_smoke.pt@$DS/valid.xyz" 2>&1 | grep -v -i warn | tee "$OUT/smoke_check.log"
snap

ph "training (at most 7 at once)"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
ORDER=(W0b WLa WLb W1a S0 SLa SLb S1a S1b S1c W1b W1c)
for v in "${ORDER[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge 7 ]; do wait -n; done
    train "$v" &
    sleep 20
done
( while sleep 300; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; done ) &
MON=$!
wait $(jobs -rp | grep -v "^$MON$")
kill $MON 2>/dev/null
for v in "${ORDER[@]}"; do
    echo "--- $v"; grep -E "\] F=|elapsed|Saved|Error|error|Traceback" "$OUT/train/$v/train.log" | tail -6
done
snap

ph "export"
CHK=()
for v in "${ORDER[@]}"; do
    p=$OUT/train/$v/$v.pt
    [ -f "$p" ] || { echo "$v: no checkpoint"; continue; }
    if [[ " ${ONE_LAYER[*]} " == *" $v "* ]]; then
        $PY "$W/ftools.py" one_layer "$p" "$OUT/train/$v/${v}_1L.pt" "$B/$v.loup" 2>&1 | grep -v -i warn | tail -1
        CHK+=("$v=$p")
    else
        $PY -m loupmd.export.ilmlip --checkpoint "$p" --output "$B/$v.loup" 2>&1 | tail -1
        CHK+=("$v=$p:$B/$v.loup")
    fi
    [ "${v:0:1}" = S ] && CHK[-1]="${CHK[-1]}@$DS/valid.xyz"
done
ls -la "$B"
$PY -u "$W/check_split.py" "$OUT/chk_trained" "$DW/valid.xyz" "${CHK[@]}" 2>&1 | grep -v -i warn \
    | tee "$OUT/check_trained.log" | grep -E "engine (F|full) vs" | cut -c1-200
cp "$B"/*.loup "$OUT/" 2>/dev/null
snap

ph "accuracy (engine)"
WB=(W0 W0b WLa WLb W1a W1b W1c)
SB=(S0d S0 SLa SLb S1a S1b S1c)
for v in "${WB[@]}"; do
    [ -f "$B/$v.loup" ] && fresh $FB eval --bundle "$B/$v.loup" --set valid="$DW/valid.xyz" \
        test="$DW/teacher-test.xyz" close="$DW/close_test.xyz" --out "$OUT/eval.jsonl" 2>&1 | grep -v -i warn
done
for v in "${SB[@]}"; do
    [ -f "$B/$v.loup" ] && fresh $FB eval --bundle "$B/$v.loup" --set valid="$DS/valid.xyz" \
        test="$DS/teacher-test.xyz" --out "$OUT/eval.jsonl" 2>&1 | grep -v -i warn
done
snap

ph "MD observables and stability"
for v in "${WB[@]}"; do
    [ -f "$B/$v.loup" ] || continue
    fresh $FB md --bundle "$B/$v.loup" --sys water --equil-ps 2 --nve-ps 10 --out "$OUT/md.jsonl" 2>&1 \
        | grep -v -i warn | cut -c1-300
    fresh $FB blocks --bundle "$B/$v.loup" --sys water --blocks 20 --ps 2 --out "$OUT/blocks.jsonl" 2>&1 \
        | grep -v -i warn
done
for v in "${SB[@]}"; do
    [ -f "$B/$v.loup" ] || continue
    fresh $FB md --bundle "$B/$v.loup" --sys sto --equil-ps 2 --nve-ps 10 --out "$OUT/md.jsonl" 2>&1 \
        | grep -v -i warn | cut -c1-300
    fresh $FB md --bundle "$B/$v.loup" --sys sto --temp 900 --equil-ps 2 --nve-ps 5 --tag hot --out "$OUT/md.jsonl" \
        2>&1 | grep -v -i warn | cut -c1-300
    fresh $FB blocks --bundle "$B/$v.loup" --sys sto --temp 900 --blocks 10 --ps 2 --out "$OUT/blocks.jsonl" 2>&1 \
        | grep -v -i warn
done
snap

ph "speed: sustained NVE, dt 1e-4, fresh plan cache per run; baseline first and last, two rounds in opposite order"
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
WS=(W0 W0_F WLa WLb W1a W1b W1c)
SS=(S0d S0d_F SLa SLb S1a S1b S1c)
speed_set water 5184 "${WS[@]}"
speed_set sto 5000 "${SS[@]}"
snap
speed_set water 331776 "${WS[@]}"
snap
speed_set sto 320000 "${SS[@]}"

ph "end"
touch "$OUT/DONE"
tar -czf "$W/out_$TAG.tgz" -C "$W/out" .
