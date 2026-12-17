#!/usr/bin/env bash
# NFS deployment. Run after the workstation idle checks. Each invocation gets
# a fresh plan/cache directory and runs in the foreground under the GPU guard.
# loupmd-0.0.10 wheel unzipped in mace/; Python 3.12 from loup-f2-refs.
# Isolated --no-deps --target jax/ overlay: jax, jaxlib, jax-cuda13-plugin,
# jax-cuda13-pjrt 0.11.2; cuequivariance, cuequivariance-jax,
# cuequivariance-ops-cu13, cuequivariance-ops-jax-cu13 0.12.0; einops 0.8.2,
# ml-dtypes 0.7.0, opt-einsum 3.4.0, tqdm 4.67.3, nvidia-ml-py 13.615.71,
# platformdirs 4.9.4. CUDA libraries are read-only workstation dependencies.
set -euo pipefail
z=/mnt/homes/zwingel
w=$z/loup-f2-md
r=$z/loup-f2-refs
tc=$z/benchmark-loup-20261112/prefix/toolchain
nv=$z/environments/mace_cueq_latest/lib/python3.10/site-packages/nvidia
script=$(realpath "$0")
cd "$w"
run=$(mktemp -d "$w/run.XXXXXXXX")
export HOME=$run TMPDIR=$run TMP=$run TEMP=$run XDG_CACHE_HOME=$run/cache CUDA_CACHE_PATH=$run/cuda
export LOUPMD_CACHE=$run/loupmd LOUP_CACHE_DIR=$run/plans LOUP_LIB=$w/mace/loupmd/_lib/libloupmd.so
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=$w/jax:$w/mace:$r/tools/loup_f_gate1 CUDA_HOME=$tc PATH=$tc/bin:$PATH
export LD_LIBRARY_PATH=$tc/lib:$tc/nvvm/lib64:$nv/cudnn/lib:$nv/nccl/lib:$nv/nvshmem/lib:$nv/cu13/lib:$w/jax/cuequivariance_ops/lib
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$tc" XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$LOUP_CACHE_DIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
python=$r/.venv/bin/python
if [[ ${1:-} == GRACE-* ]]; then
    # ASL research use. Overlay: grace-runtime-cuda12==0.1.4 and nvidia-cublas-cu12==12.9.1.4.
    python=$r/extended/.grace/bin/python
    export PYTHONPATH=$r/extended/gpu:$r/extended/tools/loup_f_gate1
    export GRACE_RUNTIME_STRICT=1 LD_LIBRARY_PATH=$r/extended/gpu/nvidia/cublas/lib
elif [[ ${1:-} == DPA4C-* ]]; then
    # Official external checkpoint export only; no Loup model uses this ABI.
    python=$r/.dp/bin/python
    dp=$r/dp-release-gpu
    inc=$tc/targets/x86_64-linux/include
    export PYTHONPATH=$dp/lib:$dp/deps:$r/extended/tools/loup_f_gate1
    export LD_LIBRARY_PATH=$r/.dp/lib:$nv/cusparselt/lib:$nv/cudnn/lib:$nv/nccl/lib:$nv/nvshmem/lib:$nv/cu13/lib:$tc/lib:$tc/nvvm/lib64
    export CPATH=$inc:$inc/cccl LIBRARY_PATH=$tc/lib PATH=$r/.dp/bin:$PATH
    export TORCHINDUCTOR_CACHE_DIR=$run/inductor TRITON_CACHE_DIR=$run/triton TORCH_EXTENSIONS_DIR=$run/extensions
    export DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
    if [[ -f $dp/aot89/libdp_cuda89.so ]]; then
        export DP_CUDA_OPERATORS=$dp/aot89/libdp_cuda89.so
    fi
fi
cmd=("$python" -u "${script%/*}/benchmark_reference.py" --inputs "$w/inputs")
if [[ ${1:-} == --prepare ]]; then
    export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
    exec "${cmd[@]}" --prepare
fi
export JAX_PLATFORMS=cuda,cpu
if [[ -n ${LOUP_F_NVML_TRACE:-} ]]; then
    # Only the sampler sees the JAX overlay's NVML binding. Never mix
    # the reference engine's Python environment with another runtime.
    cmd=("$r/.venv/bin/python" -I -c
         'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name="__main__")'
         "$w/jax" "${script%/*}/benchmark_memory.py" "$LOUP_F_NVML_TRACE" "${cmd[@]}")
fi
exec /usr/bin/python3 "$z/loupmd-s140-20261119/gpu_guard.py" "${cmd[@]}" "$@"
