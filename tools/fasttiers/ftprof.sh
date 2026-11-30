#!/usr/bin/env bash
# Step anatomy on the Colab A100 after ftjob.sh (plans/fast-tiers.md): waits for out/ft/DONE, then for the deployed
# students (W0 = water_zG, S0d = sto_final) and the smallest one-layer students (W1c, S1c), at the bench size and
# ~320K atoms, at dt 1e-4 fs (no list rebuilds: the speed runs' setting) and at the MD time step (0.5 fs water, 1 fs
# sto): (1) a kernel census under nsys (--cuda-graph-trace=node), kernels grouped by role (ftprof.py), and (2) the
# sustained NVE step without a profiler at both time steps. usage: ftprof.sh [tag]
set -u
W=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-prof}
OUT=$W/out/$TAG
RAW=$W/prof_raw
mkdir -p "$OUT" "$RAW"
exec > >(tee -a "$OUT/ftprof.log") 2>&1
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
echo "=== $(date '+%T') waiting for out/ft/DONE"
while [ ! -f "$W/out/ft/DONE" ]; do sleep 30; done
sleep 60
NVL=$($PY -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13", "lib"))' 2>/dev/null)
export LD_LIBRARY_PATH=$W/lib/rt:${NVL:+$NVL:}/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
[ -f "$NVL/libnvrtc.so.13" ] && export LOUP_NVRTC=$NVL/libnvrtc.so.13
export LOUP_LIB=$W/lib/libloupmd.so
export PYTHONPATH=$W/py
B=$W/bundles
nsys --version
echo "=== $(date '+%T') start"
census() {  # bundle sys n dt warm steps
    local v=$1 s=$2 n=$3 dt=$4 warm=$5 steps=$6
    [ -f "$B/$v.loup" ] || { echo "$v: no bundle"; return; }
    local name=${v}_${s}_${n}_dt${dt}
    LOUP_CACHE_DIR=$(mktemp -d) nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi \
        --capture-range-end=stop --sample=none --cpuctxsw=none -f true -o "$RAW/$name" \
        $PY -u "$W/ftprof.py" run --bundle "$B/$v.loup" --sys "$s" --n "$n" --dt "$dt" --warm "$warm" \
        --steps "$steps" > "$OUT/$name.meta" 2>&1
    nsys export --type sqlite -f true -o "$RAW/$name.sqlite" "$RAW/$name.nsys-rep" > /dev/null 2>&1
    $PY "$W/ftprof.py" parse "$RAW/$name.sqlite" "$steps" "$OUT/$name.meta" "$OUT/$name.json" 2>&1 | grep -v -i warn
}
speed() {  # bundle sys n dt
    [ -f "$B/$1.loup" ] || return
    LOUP_CACHE_DIR=$(mktemp -d) $PY -u "$W/ftbench.py" speed --bundle "$B/$1.loup" --sys "$2" --n "$3" --dt "$4" \
        --steps 300 --warm 60 --sustain 3.0 --tag "dt$4" --out "$OUT/speed.jsonl" 2>&1 | grep -v -i warn | cut -c1-200
}
for cfg in "W0 water 0.5" "W1c water 0.5" "S0d sto 1.0" "S1c sto 1.0"; do
    set -- $cfg
    v=$1; s=$2; dt=$3
    if [ "$s" = water ]; then small=5184; big=331776; else small=5000; big=320000; fi
    census "$v" "$s" "$small" 0.0001 300 500
    census "$v" "$s" "$small" "$dt" 2000 500
    census "$v" "$s" "$big" 0.0001 300 300
    census "$v" "$s" "$big" "$dt" 2000 300
    speed "$v" "$s" "$small" 0.0001
    speed "$v" "$s" "$small" "$dt"
    speed "$v" "$s" "$big" 0.0001
    speed "$v" "$s" "$big" "$dt"
done
$PY "$W/ftprof.py" table "$OUT"/*.json > "$OUT/table.md" 2>&1
cat "$OUT/table.md"
echo "=== $(date '+%T') end"
touch "$OUT/DONE"
