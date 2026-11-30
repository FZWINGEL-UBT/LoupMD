#!/usr/bin/env bash
# Time-step headroom of the lighter students on the Colab A100, after ft2.sh (plans/fast-tiers.md): route 2 showed
# water_zG holding energy at 1.0 fs and sto_final at 2-3 fs; does that hold for the lighter and one-layer students,
# and what does a step cost at that dt with list rebuilds? Waits for out/ft2/DONE, then
#   (1) NVE drift and RDF at the larger dt (water 1.0 fs; SrTiO3 2.0 and 3.0 fs at 300 K, 2.0 fs at 900 K),
#   (2) stability blocks at that dt (water 20 x 2 ps at 300 K; SrTiO3 10 x 2 ps at 900 K, 2.0 fs),
#   (3) the sustained NVE step at that dt at ~320K atoms (2,000 warm-up steps, list rebuilds included).
# usage: ft3.sh [tag]
set -u
W=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-ft3}
OUT=$W/out/$TAG
mkdir -p "$OUT"
exec > >(tee -a "$OUT/ft3.log") 2>&1
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
echo "=== $(date '+%T') waiting for out/ft2/DONE"
while [ ! -f "$W/out/ft2/DONE" ]; do sleep 30; done
NVL=$($PY -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13", "lib"))' 2>/dev/null)
export LD_LIBRARY_PATH=$W/lib/rt:${NVL:+$NVL:}/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
[ -f "$NVL/libnvrtc.so.13" ] && export LOUP_NVRTC=$NVL/libnvrtc.so.13
export LOUP_LIB=$W/lib/libloupmd.so
export PYTHONPATH=$W/py
B=$W/bundles
FB="$PY -u $W/ftbench.py"
fresh() { LOUP_CACHE_DIR=$(mktemp -d) "$@"; }
WAT=(W0 WLa WLb W1a W1b W1c WP WS WPS)
STO=(S0d SLa SLb S1a S1b SP)

echo "=== $(date '+%T') MD at the larger dt"
for v in "${WAT[@]}"; do
    [ -f "$B/$v.loup" ] || continue
    fresh $FB md --bundle "$B/$v.loup" --sys water --dt 1.0 --equil-ps 2 --nve-ps 10 --tag dt1.0 \
        --out "$OUT/md.jsonl" 2>&1 | grep -v -i warn | cut -c1-300
done
for v in "${STO[@]}"; do
    [ -f "$B/$v.loup" ] || continue
    for dt in 2.0 3.0; do
        fresh $FB md --bundle "$B/$v.loup" --sys sto --dt $dt --equil-ps 2 --nve-ps 10 --tag dt$dt \
            --out "$OUT/md.jsonl" 2>&1 | grep -v -i warn | cut -c1-300
    done
    fresh $FB md --bundle "$B/$v.loup" --sys sto --temp 900 --dt 2.0 --equil-ps 2 --nve-ps 5 --tag hot_dt2.0 \
        --out "$OUT/md.jsonl" 2>&1 | grep -v -i warn | cut -c1-300
done

echo "=== $(date '+%T') blocks at the larger dt"
for v in "${WAT[@]}"; do
    [ -f "$B/$v.loup" ] || continue
    fresh $FB blocks --bundle "$B/$v.loup" --sys water --dt 1.0 --blocks 20 --ps 2 --out "$OUT/blocks.jsonl" 2>&1 \
        | grep -v -i warn
done
for v in "${STO[@]}"; do
    [ -f "$B/$v.loup" ] || continue
    fresh $FB blocks --bundle "$B/$v.loup" --sys sto --temp 900 --dt 2.0 --blocks 10 --ps 2 --out "$OUT/blocks.jsonl" \
        2>&1 | grep -v -i warn
done

echo "=== $(date '+%T') speed at the larger dt (~320K atoms, 2,000 warm-up steps, rebuilds included)"
spd() {  # bundle sys n dt
    [ -f "$B/$1.loup" ] || return
    fresh $FB speed --bundle "$B/$1.loup" --sys "$2" --n "$3" --dt "$4" --steps 300 --warm 2000 --sustain 3.0 \
        --tag "dt$4" --out "$OUT/speed.jsonl" 2>&1 | grep -v -i warn | cut -c1-260
    nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader
}
for v in W0 WLa WLb W1b WP WS WPS W0; do spd $v water 331776 1.0; done
for v in S0d SLa SLb S1b SP S0d; do spd $v sto 320000 2.0; done
spd S0d sto 320000 3.0
echo "=== $(date '+%T') end"
touch "$OUT/DONE"
tar -czf "$W/out_$TAG.tgz" -C "$W/out" "$TAG"
