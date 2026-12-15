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
#   * Compiles gate0a_b2p14, gate0b_s1_dual, gate0c_split_nve with
#     /mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/nvcc,
#     runs `census`, then `--smoke`, then `--bench` sustained >= 3 s mirrored
#     ABBA timing for Gate 0A and Gate 0B. A complete timestamped log is
#     saved under $ROOT/logs/.
#
# Usage (from the workstation, after syncing this directory's sources):
#   rsync -a tools/loup_f_gate0/ <host>:/mnt/homes/zwingel/loup-f-gate0/src/
#   ssh <host> /mnt/homes/zwingel/loup-f-gate0/src/run_ws_abba.sh
#   run_ws_abba.sh [--bench-seconds N] [--util-max PCT] [--skip-busy-check]
#                  [--only gate0a_b2p14,gate0b_s1_dual]
#
# Binary CLI probe: before benching, each binary's `--help` output is logged
# and inspected. If it advertises a side selector (`--side`), the runner
# drives the mirrored ABBA sequence A B B A itself; otherwise `--bench` is
# expected to perform the mirrored ABBA timing internally. `census` falls
# back to `--census` if the bare form is rejected. Set GATE0_BENCH_STYLE=
# internal|side to force one behaviour.
#
# Env overrides: SRC_DIR, NVCC, ARCH, BENCH_SECONDS (default 5, min 3),
# UTIL_MAX (default 90), SKIP_BUSY_CHECK=1, ONLY (comma list),
# GATE0_BENCH_STYLE. ROOT is fixed by owner rule and cannot be moved off
# /mnt/homes/zwingel/loup-f-gate0.

set -uo pipefail

ROOT_FIXED="/mnt/homes/zwingel/loup-f-gate0"
ROOT="${ROOT:-$ROOT_FIXED}"
NVCC_DEFAULT="/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/nvcc"
BENCH_SECONDS="${BENCH_SECONDS:-5}"
UTIL_MAX="${UTIL_MAX:-90}"
SKIP_BUSY_CHECK="${SKIP_BUSY_CHECK:-0}"
ONLY="${ONLY:-}"
GATE0_BENCH_STYLE="${GATE0_BENCH_STYLE:-auto}"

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
    mkdir -p "$ROOT/bin" "$ROOT/build" "$ROOT/logs" "$ROOT/tmp" "$ROOT/cuda-cache" "$ROOT/cache" \
        || die "cannot create directories under $ROOT"
    export TMPDIR="$ROOT/tmp"
    export CUDA_CACHE_PATH="$ROOT/cuda-cache"
    export XDG_CACHE_HOME="$ROOT/cache"
    NVCC="${NVCC:-$NVCC_DEFAULT}"
    [ -x "$NVCC" ] || die "nvcc toolchain not executable: $NVCC (set NVCC=... to override)"
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not on PATH"
    case "$BENCH_SECONDS" in ''|*[!0-9]*) die "BENCH_SECONDS must be an integer, got '$BENCH_SECONDS'" ;; esac
    if [ "$BENCH_SECONDS" -lt 3 ]; then
        die "BENCH_SECONDS=$BENCH_SECONDS violates the sustained >= 3 s rule; use >= 3"
    fi
}

compile_one() {
    local name="$1" src_dir="$2" arch="$3" cc="${3#sm_}"
    local out="$ROOT/bin/$name"
    echo "=== compile $name (arch=$arch, src=$src_dir) ==="
    if [ -f "$src_dir/$name.cu" ] || [ -f "$src_dir/$name.cpp" ]; then
        local src="$src_dir/$name.cu"; [ -f "$src" ] || src="$src_dir/$name.cpp"
        # shellcheck disable=SC2086
        "$NVCC" -O3 -std=c++17 -gencode "arch=compute_${cc},code=$arch" \
            -I"$src_dir" -I"$src_dir/src" -Xptxas -v \
            "$src" -o "$out" 2>&1 || die "nvcc failed for $name ($src)"
    elif [ -f "$src_dir/Makefile" ] && grep -q "^${name}:" "$src_dir/Makefile"; then
        echo "no $name.cu in $src_dir; using Makefile target with NVCC=... ARCH=... placement"
        mkdir -p "$ROOT/build/$name"
        cp -a "$src_dir"/. "$ROOT/build/$name"/ 2>/dev/null || true
        make -C "$ROOT/build/$name" "$name" NVCC="$NVCC" ARCH="$arch" 2>&1 \
            || die "make failed for $name"
        local built=""
        for cand in "$ROOT/build/$name/$name" "$ROOT/build/$name/bin/$name" "$ROOT/build/$name/build/$name"; do
            [ -x "$cand" ] && built="$cand" && break
        done
        [ -n "$built" ] || die "Makefile target $name produced no executable under $ROOT/build/$name"
        cp "$built" "$out"
    else
        die "no source for $name: expected $src_dir/$name.cu or a Makefile target in $src_dir/Makefile"
    fi
    [ -x "$out" ] || die "compiled binary missing/not executable: $out"
    echo "built: $out"
}

run_with_fallback() {
    # $1 = binary, $2 = display stage, rest = primary args (no -- fallback here).
    local bin="$1" stage="$2"; shift 2
    echo "=== $stage: $bin $* ==="
    "$bin" "$@" || return $?
}

run_census() {
    local bin="$1"
    echo "=== census: $bin census ==="
    if "$bin" census; then return 0; fi
    echo "[WARN] '$bin census' exited non-zero; retrying with --census"
    "$bin" --census || die "census failed for $bin (both 'census' and '--census')"
}

bench_one() {
    local bin="$1"
    echo "=== bench: $bin (sustained ${BENCH_SECONDS}s per side, mirrored ABBA) ==="
    local help_out style="$GATE0_BENCH_STYLE"
    help_out="$("$bin" --help 2>&1 || true)"
    echo "--- $bin --help (probed) ---"; echo "$help_out"
    local secs_arg=""
    if echo "$help_out" | grep -qiE -- '--(seconds|bench-seconds|duration|secs)[= ]'; then
        case "$(echo "$help_out" | grep -oiE -- '--(bench-seconds|seconds|duration|secs)' | head -n 1)" in
            --bench-seconds) secs_arg="--bench-seconds=$BENCH_SECONDS" ;;
            --seconds)       secs_arg="--seconds=$BENCH_SECONDS" ;;
            --duration)      secs_arg="--duration=$BENCH_SECONDS" ;;
            --secs)          secs_arg="--secs=$BENCH_SECONDS" ;;
        esac
        # shellcheck disable=SC2086
        [ -n "$secs_arg" ] && echo "detected seconds selector: $secs_arg"
    fi
    if [ "$style" = "auto" ]; then
        if echo "$help_out" | grep -q -- '--side'; then style="side"; else style="internal"; fi
    fi
    case "$style" in
        side)
            local s
            for s in A B B A; do
                echo "--- ABBA side $s: LOUP_F_GATE0_SIDE=$s $bin --bench --side=$s $secs_arg ---"
                LOUP_F_GATE0_SIDE="$s" "$bin" --bench "--side=$s" $secs_arg \
                    || die "bench side $s failed for $bin"
            done
            ;;
        internal)
            echo "--- internal ABBA: $bin --bench $secs_arg (binary performs mirrored ABBA, sustained >= ${BENCH_SECONDS}s) ---"
            # shellcheck disable=SC2086
            "$bin" --bench $secs_arg || die "bench failed for $bin"
            ;;
        *) die "GATE0_BENCH_STYLE must be auto|internal|side, got '$GATE0_BENCH_STYLE'" ;;
    esac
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
    echo "# bench_seconds=$BENCH_SECONDS util_max=$UTIL_MAX only='${ONLY:-}' bench_style=$GATE0_BENCH_STYLE"
    echo "################################################################"

    setup_env
    local src_dir; src_dir="$(detect_src_dir)"
    echo "SRC_DIR=$src_dir"
    echo "--- nvcc ---"; "$NVCC" --version 2>&1 | head -n 4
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

    local name
    for name in "${BINARIES[@]}"; do
        selected "$name" || { echo "--- skip $name (not in ONLY=$ONLY) ---"; continue; }
        compile_one "$name" "$src_dir" "$arch"
    done

    for name in "${BINARIES[@]}"; do
        selected "$name" || continue
        run_census "$ROOT/bin/$name"
        run_with_fallback "$ROOT/bin/$name" "smoke" --smoke \
            || die "smoke failed for $name"
    done

    for name in "${BENCH_BINARIES[@]}"; do
        selected "$name" || continue
        bench_one "$ROOT/bin/$name"
    done

    gpu_snapshot "post-run"

    local elapsed=$(( $(date '+%s') - started ))
    echo "################################################################"
    echo "# RESULT: PASS host=$host gpu='$gpu_name' cap=$gpu_cap arch=$arch elapsed=${elapsed}s"
    echo "# log: $log_file"
    echo "# binaries: $ROOT/bin/{${BINARIES[*]}}"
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
