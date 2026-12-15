#!/usr/bin/env bash
# Loup-F Gate 0 — workstation ABBA runner (tonight's UBT runs).
#
# Runs ON a workstation (leto/leeloo/murphy: sm_89, trillian/coraline: sm_86).
# Contracts:
#   * ALL files (sources copied in, build artefacts, caches, logs) live under
#     /mnt/homes/zwingel/loup-f-gate0/ — nothing is written anywhere else.
#     TMPDIR / CUDA_CACHE_PATH / XDG_CACHE_HOME are redirected under ROOT.
#   * Auto-detects GPU name + compute capability (8.9 -> sm_89, 8.6 -> sm_86,
#     8.0 -> sm_80, 9.0 -> sm_90, others derived by stripping the dot).
#   * Refuses to run on a busy GPU: utilization.gpu is sampled twice, 2 s
#     apart; if either sample is >= UTIL_MAX (default 90%) the run aborts
#     (exit 75). Both samples record utilization, memory, clocks, power,
#     and the active compute apps, so shared-machine runs stay auditable.
#   * Builds gate0a_b2p14, gate0b_s1_dual, gate0c_split_nve via the peer
#     Makefile (`make all NVCC=... ARCH=... CUOBJDUMP=...`, with NVCC pinned
#     to /mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/nvcc
#     and ARCH auto-detected above) in a PER-ARCHITECTURE isolated build
#     tree $ROOT/build/$ARCH/ (the clean SRC_DIR tree is copied there and
#     `make clean`ed first). This is critical on shared NFS: sm_89 and
#     sm_86 hosts NEVER clobber each other's binaries, and same-arch hosts
#     safely reuse the same build dir. Runs `make census` (cuobjdump
#     --dump-resource-usage, STACK=0 asserted by the Makefile), then
#     `./gate0a_b2p14 --smoke`, `./gate0c_split_nve --smoke`, etc., then
#     `./gate0a_b2p14 --bench --seconds "$BENCH_SECONDS"` and
#     `./gate0b_s1_dual --bench --seconds "$BENCH_SECONDS"` for sustained
#     >= 3 s mirrored ABBA timing for Gate 0A and Gate 0B. A complete
#     timestamped log is saved under $ROOT/logs/.
#
# Usage (from the workstation, after syncing this directory's sources):
#   rsync -a tools/loup_f_gate0/ <host>:/mnt/homes/zwingel/loup-f-gate0/src/
#   ssh <host> /mnt/homes/zwingel/loup-f-gate0/src/run_ws_abba.sh
#   run_ws_abba.sh [--bench-seconds N] [--util-max PCT] [--skip-busy-check]
#                  [--only gate0a_b2p14,gate0b_s1_dual]
#
# Binary CLI (exact, per gate0-cuda-engineer):
#   gate0a_b2p14    [--smoke | --bench] [--seconds <f>] [--sw arith|prod]
#                   --bench = internal sustained mirrored A-B-B-A.
#   gate0b_s1_dual  [--smoke | --bench] [--seconds <f>]
#                   --bench = internal sustained mirrored A-B-B-A.
#   gate0c_split_nve [--smoke] [--steps <N>] [--buggy-no-inward-skin]
#                   (no --bench; default --smoke runs exact + buggy control)
# The Makefile is the build/census interface (`all`, `census`, `clean`;
# vars NVCC, CUOBJDUMP, ARCH) — this runner never invokes nvcc directly.
#
# Env overrides: SRC_DIR, NVCC, CUOBJDUMP, ARCH, BENCH_SECONDS (default 5,
# min 3), UTIL_MAX (default 90), SKIP_BUSY_CHECK=1, ONLY (comma list).
# ROOT is fixed by owner rule and cannot be moved off
# /mnt/homes/zwingel/loup-f-gate0, and SRC_DIR must live under it.

set -uo pipefail

ROOT_FIXED="/mnt/homes/zwingel/loup-f-gate0"
ROOT="${ROOT:-$ROOT_FIXED}"
NVCC_DEFAULT="/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/nvcc"
BENCH_SECONDS="${BENCH_SECONDS:-5}"
UTIL_MAX="${UTIL_MAX:-90}"
SKIP_BUSY_CHECK="${SKIP_BUSY_CHECK:-0}"
ONLY="${ONLY:-}"

BINARIES=(gate0a_b2p14 gate0b_s1_dual gate0c_split_nve)
BENCH_BINARIES=(gate0a_b2p14 gate0b_s1_dual)

die() { echo "[FATAL] $*" >&2; exit 1; }
refuse_busy() { echo "[REFUSE] $*" >&2; exit 75; }

usage() {
    sed -n '2,45p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --bench-seconds) BENCH_SECONDS="${2:?--bench-seconds needs a value}"; shift 2 ;;
            --bench-seconds=*) BENCH_SECONDS="${1#*=}"; shift ;;
            --util-max) UTIL_MAX="${2:?--util-max needs a value}"; shift 2 ;;
            --util-max=*) UTIL_MAX="${1#*=}"; shift ;;
            --skip-busy-check) SKIP_BUSY_CHECK=1; shift ;;
            --only) ONLY="${2:?--only needs a value}"; shift 2 ;;
            --only=*) ONLY="${1#*=}"; shift ;;
            -h|--help) usage; exit 0 ;;
            *) die "unknown argument: $1 (try --help)" ;;
        esac
    done
}

# Is binary $1 selected by ONLY (empty ONLY = all)?
selected() {
    [ -z "$ONLY" ] && return 0
    case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac
}

detect_src_dir() {
    if [ -n "${SRC_DIR:-}" ]; then echo "$SRC_DIR"; return; fi
    local here
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    local cand
    for cand in "$here" "$ROOT/src" "$ROOT/tools/loup_f_gate0" "$ROOT"; do
        if ls "$cand"/gate0a_b2p14.cu "$cand"/gate0a_b2p14.cpp >/dev/null 2>&1 \
           || grep -q '^gate0a_b2p14:' "$cand/Makefile" 2>/dev/null; then
            echo "$cand"; return
        fi
    done
    die "no Gate 0 sources found (looked in script dir, $ROOT/src, $ROOT/tools/loup_f_gate0, $ROOT); sync tools/loup_f_gate0/ to $ROOT/src or set SRC_DIR"
}

gpu_snapshot() {
    # $1 = label; records util/mem/clocks/power + compute apps (never fails).
    echo "--- GPU snapshot ($1): $(date '+%Y-%m-%d %H:%M:%S %Z') ---"
    nvidia-smi --query-gpu=name,compute_cap,utilization.gpu,memory.used,memory.free,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu \
        --format=csv,noheader 2>&1 || echo "(nvidia-smi GPU query failed)"
    echo "compute apps (pid, process, used_memory):"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 || true
    echo "top CPU processes:"
    ps -eo pid,user,pcpu,pmem,comm --sort=-pcpu 2>/dev/null | head -n 8 || true
}

gpu_util_now() {
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
        | tr -d ' \r' | head -n 1
}

check_not_busy() {
    if [ "$SKIP_BUSY_CHECK" = "1" ]; then
        echo "[WARN] busy-check skipped via SKIP_BUSY_CHECK/--skip-busy-check"
        gpu_snapshot "busy-check skipped"
        return 0
    fi
    local u1 u2
    gpu_snapshot "busy-check sample 1"
    u1="$(gpu_util_now)"
    sleep 2
    gpu_snapshot "busy-check sample 2"
    u2="$(gpu_util_now)"
    [ -n "$u1" ] && [ -n "$u2" ] || refuse_busy "could not read GPU utilization (u1='$u1' u2='$u2'); refusing to guess"
    echo "utilization samples: ${u1}% , ${u2}% (threshold < ${UTIL_MAX}%)"
    if [ "$u1" -ge "$UTIL_MAX" ] || [ "$u2" -ge "$UTIL_MAX" ]; then
        refuse_busy "GPU busy (${u1}% / ${u2}% >= ${UTIL_MAX}%); not crowding a shared workstation — retry when free"
    fi
}

arch_from_cap() {
    case "$1" in
        8.9) echo sm_89 ;;
        8.6) echo sm_86 ;;
        8.0) echo sm_80 ;;
        9.0) echo sm_90 ;;
        *)   echo "sm_$(echo "$1" | tr -d '.')" ;;
    esac
}

setup_env() {
    mkdir -p "$ROOT/build" "$ROOT/logs" "$ROOT/tmp" "$ROOT/cuda-cache" "$ROOT/cache" \
        || die "cannot create directories under $ROOT"
    export TMPDIR="$ROOT/tmp"
    export CUDA_CACHE_PATH="$ROOT/cuda-cache"
    export XDG_CACHE_HOME="$ROOT/cache"
    NVCC="${NVCC:-$NVCC_DEFAULT}"
    [ -x "$NVCC" ] || die "nvcc toolchain not executable: $NVCC (set NVCC=... to override)"
    CUOBJDUMP="${CUOBJDUMP:-$(dirname "$NVCC")/cuobjdump}"
    [ -x "$CUOBJDUMP" ] || die "cuobjdump not executable: $CUOBJDUMP (needed for make census; set CUOBJDUMP=... to override)"
    # The shared conda toolchain nvcc (13.2) MUST pair with its own gcc/g++
    # 13.4 from the same bin/: with the workstations' system gcc 11.4 the
    # conda sysroot headers fail (`_Float32 is undefined`, 100 errors).
    # Prepend the toolchain bin so nvcc finds gcc13/g++13 (verified on
    # leto/trillian 2026-12-15: sm_89 + sm_86 all+census PASS, 0 errors).
    case ":$PATH:" in
        *":$(dirname "$NVCC"):"*) ;;
        *) export PATH="$(dirname "$NVCC"):$PATH" ;;
    esac
    echo "host gcc: $(gcc --version 2>&1 | head -n 1) | host g++: $(g++ --version 2>&1 | head -n 1)"
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not on PATH"
    case "$BENCH_SECONDS" in ''|*[!0-9]*) die "BENCH_SECONDS must be an integer, got '$BENCH_SECONDS'" ;; esac
    if [ "$BENCH_SECONDS" -lt 3 ]; then
        die "BENCH_SECONDS=$BENCH_SECONDS violates the sustained >= 3 s rule; use >= 3"
    fi
}

prepare_build_dir() {
    # Per-arch isolated build tree under shared NFS: copy the clean SRC_DIR
    # tree to $ROOT/build/$ARCH/, then `make clean` there so no binary built
    # for another arch (or host) can leak into this arch's runs. Sets the
    # global BUILD_DIR used by compile/census/smoke/bench below.
    local src_dir="$1" arch="$2"
    BUILD_DIR="$ROOT/build/$arch"
    case "$BUILD_DIR" in
        "$src_dir"|"$src_dir"/*) die "BUILD_DIR=$BUILD_DIR is inside SRC_DIR=$src_dir; refusing recursive copy" ;;
    esac
    mkdir -p "$BUILD_DIR" || die "cannot create $BUILD_DIR"
    echo "=== prepare build dir: cp -a $src_dir/. -> $BUILD_DIR/ (ARCH=$arch) ==="
    cp -a "$src_dir"/. "$BUILD_DIR"/ || die "copy $src_dir -> $BUILD_DIR failed"
    make -C "$BUILD_DIR" clean NVCC="$NVCC" CUOBJDUMP="$CUOBJDUMP" ARCH="$arch" 2>&1 \
        || die "make clean in $BUILD_DIR failed"
    echo "BUILD_DIR=$BUILD_DIR"
    ls -la "$BUILD_DIR" 2>&1 | head -n 40
}

compile_one() {
    # Exact peer Makefile interface: target <name>, vars NVCC/CUOBJDUMP/ARCH.
    # Builds ONLY inside the per-arch BUILD_DIR (never in SRC_DIR).
    local name="$1" arch="$2"
    local built="$BUILD_DIR/$name"
    echo "=== compile $name (make ARCH=$arch NVCC=$NVCC, build=$BUILD_DIR) ==="
    [ -f "$BUILD_DIR/Makefile" ] || die "no Makefile in $BUILD_DIR; sync the full tools/loup_f_gate0/ tree to $ROOT/src first"
    grep -q "^${name}:" "$BUILD_DIR/Makefile" || die "Makefile in $BUILD_DIR has no target '$name:'"
    make -C "$BUILD_DIR" "$name" NVCC="$NVCC" CUOBJDUMP="$CUOBJDUMP" ARCH="$arch" 2>&1 \
        || die "make $name failed (NVCC=$NVCC ARCH=$arch)"
    [ -x "$built" ] || die "make $name produced no executable at $built"
    echo "built: $built"
}

run_with_fallback() {
    # $1 = binary, $2 = display stage, rest = primary args (no -- fallback here).
    local bin="$1" stage="$2"; shift 2
    echo "=== $stage: $bin $* ==="
    "$bin" "$@" || return $?
}

run_census() {
    # Exact peer interface: `make census` runs cuobjdump --dump-resource-usage
    # on all three binaries and asserts STACK=0 for the 0A/0B production
    # kernels (fp64_ref exempt). Census is a Makefile stage, not a binary CLI.
    # Runs in the per-arch BUILD_DIR so it censuses THIS arch's binaries.
    local build_dir="$1" arch="$2"
    echo "=== census: make -C $build_dir census ARCH=$arch ==="
    make -C "$build_dir" census NVCC="$NVCC" CUOBJDUMP="$CUOBJDUMP" ARCH="$arch" 2>&1 \
        || die "make census failed (cuobjdump STACK=0 gate)"
}

bench_one() {
    # Exact peer CLI: gate0a_b2p14/gate0b_s1_dual --bench performs the
    # sustained mirrored A-B-B-A timing internally (default 3.0 s/block);
    # --seconds <f> (space form) sets seconds per block. No --side selector.
    local bin="$1"
    echo "=== bench: $bin --bench --seconds $BENCH_SECONDS (internal mirrored A-B-B-A, sustained >= ${BENCH_SECONDS}s/block) ==="
    "$bin" --bench --seconds "$BENCH_SECONDS" || die "bench failed for $bin"
}

main() {
    parse_args "$@"
    [ "$ROOT" = "$ROOT_FIXED" ] || die "ROOT=$ROOT violates owner rule; all files must stay under $ROOT_FIXED"
    local ts host log_file started
    host="$(hostname)"
    if [ -n "${LOUP_F_GATE0_LOG:-}" ]; then
        log_file="$LOUP_F_GATE0_LOG"
    else
        ts="$(date '+%Y%m%d-%H%M%S')"
        log_file="$ROOT/logs/run-${ts}-${host}-loup-f-gate0.log"
    fi
    mkdir -p "$(dirname "$log_file")" || die "cannot create log dir under $ROOT"
    started="$(date '+%s')"

    # Everything from here is captured to the timestamped log via tee in the
    # pipeline below (see bottom of script); this function body is the run.
    echo "################################################################"
    echo "# Loup-F Gate 0 workstation runner"
    echo "# host:      $host"
    echo "# started:   $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "# root:      $ROOT"
    echo "# bench_seconds=$BENCH_SECONDS util_max=$UTIL_MAX only='${ONLY:-}'"
    echo "################################################################"

    setup_env
    local src_dir; src_dir="$(detect_src_dir)"
    case "$src_dir" in
        "$ROOT"|"$ROOT"/*) ;;
        *) die "SRC_DIR=$src_dir is outside $ROOT; all files must stay under $ROOT_FIXED (sync sources there or set SRC_DIR under it)" ;;
    esac
    echo "SRC_DIR=$src_dir"
    echo "--- nvcc ---"; "$NVCC" --version 2>&1 | head -n 4
    echo "--- cuobjdump ---"; ls -l "$CUOBJDUMP" 2>&1; "$CUOBJDUMP" --version 2>&1 | head -n 2 || true
    echo "--- df $ROOT ---"; df -h "$ROOT" 2>&1 || true
    echo "--- sources ---"; ls -la "$src_dir" 2>&1 | head -n 60

    local gpu_name gpu_cap arch
    gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | sed 's/^ *//;s/ *$//')"
    gpu_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' \r')"
    [ -n "$gpu_cap" ] || die "could not detect compute_cap via nvidia-smi"
    arch="${ARCH:-$(arch_from_cap "$gpu_cap")}"
    echo "GPU: $gpu_name (compute_cap $gpu_cap) -> ARCH=$arch"
    case "$arch" in sm_*) ;; *) die "ARCH must look like sm_XX, got '$arch'" ;; esac

    check_not_busy

    prepare_build_dir "$src_dir" "$arch"

    local name
    for name in "${BINARIES[@]}"; do
        selected "$name" || { echo "--- skip $name (not in ONLY=$ONLY) ---"; continue; }
        compile_one "$name" "$arch"
    done

    # Census is a single Makefile stage over all built binaries (STACK=0).
    # With --only subsets it still censuses whatever `make census` builds;
    # that is intentional — the census gate is cheap and whole-suite.
    run_census "$BUILD_DIR" "$arch"

    for name in "${BINARIES[@]}"; do
        selected "$name" || continue
        # Exact CLIs: ./gate0a_b2p14 --smoke, ./gate0b_s1_dual --smoke,
        # ./gate0c_split_nve --smoke (0C default: exact inward-skin 10 ps
        # NVE + buggy control). Binaries live in the per-arch BUILD_DIR.
        run_with_fallback "$BUILD_DIR/$name" "smoke" --smoke \
            || die "smoke failed for $name"
    done

    for name in "${BENCH_BINARIES[@]}"; do
        selected "$name" || continue
        bench_one "$BUILD_DIR/$name"
    done

    gpu_snapshot "post-run"

    local elapsed=$(( $(date '+%s') - started ))
    echo "################################################################"
    echo "# RESULT: PASS host=$host gpu='$gpu_name' cap=$gpu_cap arch=$arch elapsed=${elapsed}s"
    echo "# log: $log_file"
    echo "# binaries: $BUILD_DIR/{${BINARIES[*]}}"
    echo "################################################################"
}

# Capture the whole run (including early refusals after log setup) to the
# timestamped log. The log path is created here first and passed via env.
# ROOT is validated BEFORE any mkdir so a bad ROOT writes nothing at all.
if [ "$ROOT" != "$ROOT_FIXED" ]; then
    echo "[FATAL] ROOT=$ROOT violates owner rule; all files must stay under $ROOT_FIXED" >&2
    exit 1
fi
TS_EARLY="$(date '+%Y%m%d-%H%M%S')"
LOG_EARLY="$ROOT/logs/run-${TS_EARLY}-$(hostname)-loup-f-gate0.log"
mkdir -p "$(dirname "$LOG_EARLY")" 2>/dev/null || true
export LOUP_F_GATE0_LOG="$LOG_EARLY"
main "$@" 2>&1 | tee -a "$LOG_EARLY"
exit "${PIPESTATUS[0]}"
