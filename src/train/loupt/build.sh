#!/bin/bash
# Build the Loup-T trainer (2 Dec 2026; the one-unit build of every engine took ~40 min locally).
#
#   build.sh train OUT [nvcc flags...]   trainer only (-DLOUPT_NO_TC: training, --gradcheck, the trainer's own force
#                                        pass); what screening jobs need. ~25 s.
#   build.sh bench OUT [nvcc flags...]   + the V16 engine for --bench, its layout shapes in 8 units compiled in parallel.
#   build.sh full  OUT [nvcc flags...]   + the older engines (kt_l1, B2-S / E / V / VT / VT16 / P) in the main unit (slow).
#
# ARCH (default sm_120), NVCC (default /usr/local/cuda/bin/nvcc), JOBS (default nproc) from the environment. Extra flags
# go to every unit: -DLOUPT_F64, -DLOUPT_MAXL=4 (train only), -DLOUPT_V16_ALL (every V16 variant), -Xptxas -v, ...
set -euo pipefail
mode=${1:?"usage: build.sh train|bench|full OUT [nvcc flags]"}
out=${2:?"usage: build.sh train|bench|full OUT [nvcc flags]"}
shift 2
here=$(cd "$(dirname "$0")" && pwd)
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
ARCH=${ARCH:-sm_120}
JOBS=${JOBS:-$(nproc)}
base=(-O3 -std=c++17 -arch="$ARCH" "$@")
t0=$(date +%s)
case "$mode" in
train)
    "$NVCC" "${base[@]}" -DLOUPT_NO_TC --split-compile="$JOBS" "$here/loupt.cu" -lcublas -o "$out"
    ;;
bench|full)
    obj=$(mktemp -d "${TMPDIR:-/tmp}/loupt_build.XXXXXX")
    trap 'rm -rf "$obj"' EXIT
    mainflags=(-DLOUPT_V16_SPLIT)
    [ "$mode" = bench ] && mainflags+=(-DLOUPT_ONLY_B2V -DLOUPT_ONLY_B2VT16)  # with both, no older engine is built
    pids=()
    for p in 0 1 2 3 4 5 6 7; do
        "$NVCC" "${base[@]}" -DLOUPT_V16_PART=$p -c "$here/loupt_v16_part.cu" -o "$obj/v16_$p.o" > "$obj/v16_$p.log" 2>&1 &
        pids+=($!)
    done
    split=$(( JOBS > 8 ? JOBS - 8 : 1 ))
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
