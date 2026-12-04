#!/bin/bash
# Build the Loup-T trainer (2 Dec 2026; the one-unit build of every engine took ~40 min locally).
#
#   build.sh train OUT [nvcc flags...]   trainer only (-DLOUPT_NO_TC: training, --gradcheck, the trainer's own force
#                                        pass); what screening jobs need. ~25 s.
#   build.sh ws    OUT [nvcc flags...]   trainer + LOUPT_WS zero-atomic engine only (-DLOUPT_NO_TC -DLOUPT_ENABLE_WS); ~45 s.
#   build.sh bench OUT [nvcc flags...]   + the V16 engine for --bench, its layout shapes in 8 units compiled in parallel.
#   build.sh full  OUT [nvcc flags...]   + the older engines (kt_l1, B2-S / E / V / VT / VT16 / P) in the main unit (slow).
#
# ARCH (default sm_120), NVCC (default /usr/local/cuda/bin/nvcc), JOBS (default nproc) from the environment. Extra flags
# go to every unit: -DLOUPT_F64, -DLOUPT_MAXL=4 (train only), -DLOUPT_V16_ALL (every V16 variant), -Xptxas -v, ...
#
# 3 Dec 2026, build time:
#   SHAPE=L,S,C0,CV,NB,NB0,NB2   bench / full: only that V16 layout shape (-DLOUPT_V16_SHAPE), e.g. SHAPE=2,3,1,4,4,3,4
#                                for SrTiO3 c0 1 lmax 2; other shapes are then not available to --bench.
#   The V16 part objects are cached in LOUPT_OBJ_CACHE (default ~/.cache/loupt_obj), keyed by the compiler, the flags and
#   the contents of every header here (not loupt.cu, which the parts do not include): an edit to loupt.cu alone rebuilds
#   only the main unit. LOUPT_OBJ_CACHE=off disables it.
set -euo pipefail
mode=${1:?"usage: build.sh train|bench|full OUT [nvcc flags]"}
out=${2:?"usage: build.sh train|bench|full OUT [nvcc flags]"}
shift 2
here=$(cd "$(dirname "$0")" && pwd)
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
ARCH=${ARCH:-sm_120}
JOBS=${JOBS:-$(nproc)}
base=(-O3 -std=c++17 -arch="$ARCH" "$@")
if [ -n "${SHAPE:-}" ]; then
    IFS=, read -r -a sh <<< "$SHAPE"
    [ ${#sh[@]} = 7 ] || { echo "build.sh: SHAPE needs seven numbers L,S,C0,CV,NB,NB0,NB2" >&2; exit 2; }
    for k in 0 1 2 3 4 5 6; do base+=("-DLOUPT_V16_SHAPE_$k=${sh[$k]}"); done
fi
CACHE=${LOUPT_OBJ_CACHE:-$HOME/.cache/loupt_obj}
t0=$(date +%s)
case "$mode" in
    train)
    "$NVCC" "${base[@]}" -DLOUPT_NO_TC --split-compile="$JOBS" "$here/loupt.cu" -lcublas -o "$out"
    ;;
ws)
    obj=$(mktemp -d "${TMPDIR:-/tmp}/loupt_ws_build.XXXXXX")
    trap 'rm -rf "$obj"' EXIT
    pids=()
    key=""
    if [ "$CACHE" != off ]; then
        key=$( { "$NVCC" --version; printf '%s\n' "${base[@]}"; cat "$here"/loupt_ws.cuh "$here"/loupt_ws_tc.cuh "$here"/loupt_ws_l1v.cuh "$here"/loupt_ws_part.cu; } | sha256sum | cut -c1-24)
        mkdir -p "$CACHE"
    fi
    nbuild=0
    psplit=$(( JOBS / 8 > 1 ? JOBS / 8 : 1 ))
    for p in 0 1 2 3 4 5 6; do
        if [ -n "$key" ] && [ -f "$CACHE/ws_${key}_$p.o" ]; then
            cp "$CACHE/ws_${key}_$p.o" "$obj/ws_$p.o"; : > "$obj/ws_$p.log"
            continue
        fi
        nbuild=$((nbuild + 1))
        ( "$NVCC" "${base[@]}" -DLOUPT_WS_SPLIT -DLOUPT_WS_PART=$p --split-compile=$psplit -c "$here/loupt_ws_part.cu" -o "$obj/ws_$p.o" > "$obj/ws_$p.log" 2>&1 \
          && if [ -n "$key" ]; then cp "$obj/ws_$p.o" "$CACHE/ws_${key}_$p.o.tmp$$" && mv "$CACHE/ws_${key}_$p.o.tmp$$" "$CACHE/ws_${key}_$p.o"; fi ) &
        pids+=($!)
    done
    echo "build.sh ws: $nbuild of 7 WS parts to compile (cache ${key:-off})"
    split=$(( JOBS > nbuild ? JOBS - nbuild : 1 ))
    "$NVCC" "${base[@]}" -DLOUPT_NO_TC -DLOUPT_ENABLE_WS -DLOUPT_WS_SPLIT --split-compile=$split -c "$here/loupt.cu" -o "$obj/main.o" > "$obj/main.log" 2>&1 &
    pids+=($!)
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    cat "$obj"/main.log "$obj"/ws_*.log
    [ $fail = 0 ] || { echo "build.sh ws: a unit failed" >&2; exit 1; }
    "$NVCC" -arch="$ARCH" "$obj"/main.o "$obj"/ws_*.o -lcublas -o "$out"
    ;;
bench|full)
    obj=$(mktemp -d "${TMPDIR:-/tmp}/loupt_build.XXXXXX")
    trap 'rm -rf "$obj"' EXIT
    mainflags=(-DLOUPT_V16_SPLIT)
    [ "$mode" = bench ] && mainflags+=(-DLOUPT_ONLY_B2V -DLOUPT_ONLY_B2VT16)  # with both, no older engine is built
    pids=()
    key=""
    if [ "$CACHE" != off ]; then
        key=$( { "$NVCC" --version; printf '%s\n' "${base[@]}"; cat "$here"/loupt_host.hpp "$here"/loupt_kernels.cuh "$here"/loupt_fused.cuh "$here"/loupt_tc*.cuh "$here"/loupt_v16*.cuh "$here"/loupt_v16_part.cu; } | sha256sum | cut -c1-24)
        mkdir -p "$CACHE"
    fi
    nbuild=0
    for p in 0 1 2 3 4 5 6 7; do
        if [ -n "$key" ] && [ -f "$CACHE/v16_${key}_$p.o" ]; then
            cp "$CACHE/v16_${key}_$p.o" "$obj/v16_$p.o"; : > "$obj/v16_$p.log"
            continue
        fi
        nbuild=$((nbuild + 1))
        ( "$NVCC" "${base[@]}" -DLOUPT_V16_PART=$p -c "$here/loupt_v16_part.cu" -o "$obj/v16_$p.o" > "$obj/v16_$p.log" 2>&1 \
          && if [ -n "$key" ]; then cp "$obj/v16_$p.o" "$CACHE/v16_${key}_$p.o.tmp$$" && mv "$CACHE/v16_${key}_$p.o.tmp$$" "$CACHE/v16_${key}_$p.o"; fi ) &
        pids+=($!)
    done
    echo "build.sh: $nbuild of 8 V16 parts to compile (cache ${key:-off})"
    split=$(( JOBS > nbuild ? JOBS - nbuild : 1 ))
    "$NVCC" "${base[@]}" "${mainflags[@]}" --split-compile=$split -c "$here/loupt.cu" -o "$obj/main.o" > "$obj/main.log" 2>&1 &
    pids+=($!)
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    cat "$obj"/main.log "$obj"/v16_*.log
    [ $fail = 0 ] || { echo "build.sh: a unit failed" >&2; exit 1; }
    "$NVCC" -arch="$ARCH" "$obj"/main.o "$obj"/v16_*.o -lcublas -o "$out"
    ;;
*) echo "build.sh: mode is train, bench or full" >&2; exit 2 ;;
esac
echo "build.sh $mode: $out in $(( $(date +%s) - t0 )) s"
