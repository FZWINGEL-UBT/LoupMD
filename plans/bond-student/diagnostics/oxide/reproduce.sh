#!/usr/bin/env bash
# Private STO reproduction. The build lives under OXIDE_OUTPUT.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
output=${OXIDE_OUTPUT:-"$repo/.tmp_o/oxide-reproduction"}
mkdir -p "$output"
output=$(cd "$output" && pwd)
revision=f184ee2f66cbb7c8ff3fa1cafae73efcab36faf0
data=${STO_DATA:-"$repo/.tmp_o/ws_hub/data/sto"}
py=${PYTHON:-python3}

if [[ ${1:-} == prepare-filter ]]; then
    "$py" "$here/recondition.py" "$here/checkpoints/s21n20.loupt" "$data/train.xyz" "$output/s21n20-proj2.loupt"
    exit
fi

if [[ ${1:-} == build ]]; then
    sources=(src/train/loupt/loupt.cu src/train/loupt/loupt_host.hpp
             src/train/loupt/loupt_kernels.cuh src/train/loupt/loupt_fused.cuh
             src/train/lrsk/lrsk_full_soap.cuh)
    git_args=(-C "$repo")
    if [[ -f "$repo/.git" ]] && ! git -C "$repo" rev-parse --git-dir >/dev/null 2>&1; then
        # Windows worktree .git files can contain a drive path when used from WSL.
        gitdir=$(sed -n 's/^gitdir: //p' "$repo/.git" | tr -d '\r')
        git_args=(--git-dir "$(wslpath -u "$gitdir")" --work-tree "$repo")
    fi
    git "${git_args[@]}" archive "$revision" "${sources[@]}" | tar -xf - -C "$output"
    patch --batch --forward -p1 -d "$output/src/train" <"$here/short_contacts.patch"
    nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
    for precision in f32 f64; do
        flags=()
        [[ "$precision" != f64 ]] || flags=(-DLOUPT_F64)
        "$nvcc" -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_120}" --split-compile=4 -DLOUPT_NO_TC "${flags[@]}" \
            "$output/src/train/loupt/loupt.cu" -lcublas -o "$output/$precision"
    done
    "$py" "$here/prepare_oxygen.py" "$here/checkpoints/s21n20.loupt" "$output/s21n20-oo.loupt"
    for fixture in fresh-75031 first-train ramp-init; do
        gzip -dc "$here/$fixture.xyz.gz" >"$output/$fixture.xyz"
    done
    exit
fi

if [[ ${1:-} != _reserved ]]; then
    queue=${GPU_QUEUE:-/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py}
    python3 "$queue" run --purpose "Loup-T oxide reproduction $*" --wait-minutes 180 -- bash "$here/reproduce.sh" _reserved "$@"
    exit
fi
shift
action=${1:?expected eval, ramp, fd or make-fresh}
if [[ "$action" == check ]]; then
    bash "$here/reproduce.sh" _reserved fd "${2:?model}"
    bash "$here/reproduce.sh" _reserved eval "$2"
    exit
fi
if [[ "$action" == make-fresh ]]; then
    teacher_py=${TEACHER_PYTHON:-/home/fzwin/environments/mace_cueq_latest/bin/python}
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    export LOUPMD_MODELS=${LOUPMD_MODELS:-/home/fzwin/models}
    export LOUP_LIB=${LOUP_LIB:-"$repo/.tmp_o/md_ramp/libloupmd_teacher.so"}
    cd "$repo"
    "$teacher_py" -m loupgym.distill.frames --split valid --output "$output/regenerated-75031.xyz" \
        --teacher mh1 --teacher-head omat_pbe --seed 75031 --target-K 4000 --hot-K 5000 \
        --target-frames 8 --hot-frames 8 --replicas 1 --burn-in 500 --stride 25 --strain 0.01 --shear 0.01 --rattle-A 0.03
    exit
fi
case_name=${2:?expected model name}
export STO_CAP_WIDTH=0 STO_CAP_OFFSET=0 STO_OO_CAP=0
case "$case_name" in
    s21n20|s22n36|s20n19|s20n20) checkpoint="$here/checkpoints/$case_name.loupt" ;;
    s21n20-proj2) checkpoint="$output/s21n20-proj2.loupt" ;;
    s21n20-cation|s22n36-cation) checkpoint="$here/checkpoints/${case_name%-cation}.loupt"; export STO_CAP_WIDTH=0.1 ;;
    s21n20-oo-cap-only) checkpoint="$here/checkpoints/s21n20.loupt"; export STO_CAP_WIDTH=0.1 STO_OO_CAP=1 ;;
    s21n20-oo-core-only) checkpoint="$output/s21n20-oo.loupt"; export STO_CAP_WIDTH=0.1 ;;
    s21n20-oo) checkpoint="$output/s21n20-oo.loupt"; export STO_CAP_WIDTH=0.1 STO_OO_CAP=1 ;;
    *) echo "Unknown checkpoint case $case_name" >&2; exit 2 ;;
esac
result="$output/$case_name"
mkdir -p "$result"
case "$action" in
    eval)
        args=(--extra "fresh=$output/fresh-75031.xyz")
        for pair in hot:m43_r8_ei.extxyz confirm:m43_r6_ei.extxyz; do
            file="${STO_HOT_DATA:-$repo/.tmp_o/md_ramp/gen}/${pair#*:}"
            if [[ -f "$file" ]]; then args+=(--extra "${pair%%:*}=$file"); fi
        done
        "$output/f32" --load "$checkpoint" --train "$data/train.xyz" --valid "$data/valid.xyz" \
            --test "$data/teacher-test.xyz" "${args[@]}" --epochs 0 --w-stress 40 --name "$case_name" --out "$result/eval"
        ;;
    ramp)
        seed=${3:?expected seed 1, 2 or 3}
        STO_TRACE_PREFIX="$result/trace-$seed" "$output/f32" --load "$checkpoint" --train "$output/first-train.xyz" \
            --md-init "$output/ramp-init.xyz" --md-frame 0 --md-temp 900 --md-ramp 5000 --md-friction 0.01 \
            --md-dt 1 --md-ps 4 --md-blocks 2 --md-seed "$seed"
        ;;
    fd)
        if [[ -z "${PYTHON:-}" ]] && ! "$py" -c 'import numpy' 2>/dev/null; then
            py=${TEACHER_PYTHON:-/home/fzwin/environments/mace_cueq_latest/bin/python}
        fi
        "$py" "$here/finite_difference.py" prepare "$case_name" "$result/fd"
        STO_CAP_DUMP="$result/fd/prediction.f64" "$output/f64" --load "$checkpoint" --train "$output/first-train.xyz" \
            --max-train 1 --valid "$result/fd/test.xyz" --epochs 0 --name fd --out "$result/fd/eval"
        "$py" "$here/finite_difference.py" score "$case_name" "$result/fd"
        ;;
    *) echo "Unknown action $action" >&2; exit 2 ;;
esac
