#!/bin/bash
# Build LoupMD's MD engine library for AMD GPUs (ROCm / HIP) from the same single-source CUDA/HIP files.
#   tools/build_hip.sh                         # libloupmd.so for gfx90a (MI200), gfx942 (MI300), gfx1100 (RDNA3)
#   tools/build_hip.sh --wheel                 # build/wheel-hip/libloupmd.so for the dual-backend wheel
#   tools/build_hip.sh --census                # offline VGPR / scratch census per target architecture
#   tools/build_hip.sh label-lib               # strict FP32 convolution-table teacher library
#   HIP_ARCH=gfx942 tools/build_hip.sh         # single target (e.g., MI300)
# Objects and libraries: build/hip/<targets-joined-by-hyphen>/; load from Python via
# LOUP_ARCH=<that folder name>, LOUP_GPU=hip, or LOUP_LIB=<path>.
# Training libraries live in the companion LoupGYM repository (https://github.com/FZWINGEL-UBT/LoupGYM).
set -euo pipefail
cd "$(dirname "$0")/.."

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$ROCM_PATH/bin:$PATH"
HIP_ARCH="${HIP_ARCH:-gfx90a,gfx942,gfx1100}"
JOBS="${JOBS:-12}"

targets=()
for arg in "$@"; do
  case "$arg" in
    --all)
      targets+=(hip-all)
      ;;
    --wheel)
      targets+=(wheel-hip-lib)
      ;;
    --census)
      targets+=(hip-census)
      ;;
    *)
      targets+=("$arg")
      ;;
  esac
done

exec make -j"$JOBS" GPU=hip ROCM_PATH="$ROCM_PATH" HIP_ARCH="$HIP_ARCH" "${targets[@]}"
