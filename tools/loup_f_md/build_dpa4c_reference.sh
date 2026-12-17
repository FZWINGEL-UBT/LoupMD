#!/usr/bin/env bash
# Li et al., arXiv:2608.19041. Build only the missing GPU operators for
# released-checkpoint inference. Run on a workstation CPU, in the same NFS
# layout as benchmark_reference.sh. No CUDA device or network access needed.
# Source: https://pypi.org/project/deepmd-kit/3.2.1/#files (unmodified sdist).
set -euo pipefail
z=/mnt/homes/zwingel
r=$z/loup-f2-refs
tc=$z/benchmark-loup-20261112/prefix/toolchain
cd "$r/dp-release-gpu"
t=$PWD/lib/torch
d=$r/.dp/lib/python3.12/site-packages/deepmd/lib
export HOME=$PWD TMPDIR=$PWD TMP=$PWD TEMP=$PWD CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH=$tc/bin:$PATH LD_LIBRARY_PATH=$r/.dp/lib:$t/lib:$d:$tc/lib
archive=$PWD/deepmd_kit-3.2.1.tar.gz
echo "75556c29c353dfbcaa90a12ef19301e907966fb852906bb12ca32bb4ea6ce119  $archive" | sha256sum -c -
# Never overwrite a working deployment or pick up objects from another build.
out=${1:-aot89}
[[ $out =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
mkdir "$out"
cd "$out"
export TMPDIR=$PWD TMP=$PWD TEMP=$PWD
tar -xzf "$archive" deepmd_kit-3.2.1/source
src=$PWD/deepmd_kit-3.2.1/source/op/pt
# Use the release's type dispatch and explicit-instantiation shards; omit
# target properties, which require the full DeepMD CMake build graph.
sed -n '/^  set(DPA4C_GRAPH_COMPRESS_KERNEL_SRC /,/^  unset(DPA4C_GENERATED_DIR)/p' "$src/CMakeLists.txt" |
    sed -e "s@\${CMAKE_CURRENT_SOURCE_DIR}@$src@g;s@configure_file(dpa4c/@configure_file($src/dpa4c/@g" \
        -e '/^  set_property($/,/domain_exchange.h")/d' -e '/^      set_property($/,/)/d' >generate.cmake
cmake -P generate.cmake
shopt -s nullglob
shards=(dpa4c/*.cu)
[[ ${#shards[@]} == 18 ]] || { echo "unexpected shard count: ${#shards[@]}" >&2; exit 1; }
all=("$src"/dpa4c/graph_compress.cu "$src"/graph_fitting.cu "$src"/edge_force_virial.cu
     "$src"/long_range/{direct_sum.cu,mesh_sum.cu,latent_charge_sum.cu,domain_exchange.cc} "${shards[@]}")
export src t tc
build_one() {
    local f=$1 b=${1##*/}
    local inc=$tc/targets/x86_64-linux/include
    local opts=(-I"$src/../../lib/include" -I"$src" -I"$t/include" -I"$t/include/torch/csrc/api/include"
                -I"$inc" -I"$inc/cccl" -D_GLIBCXX_USE_CXX11_ABI=1 -DDEEPMD_TORCH_HAS_CUDA -O3 -std=c++17)
    if [[ $f == *.cc ]]; then
        g++ -fPIC "${opts[@]}" -c "$f" -o "$b.o"
    else
        if [[ $f == *dpa4c/* || $f == */direct_sum.cu ]]; then opts+=(--use_fast_math); fi
        nvcc --expt-relaxed-constexpr -Xcompiler=-fPIC -arch=sm_89 "${opts[@]}" -c "$f" -o "$b.o"
    fi
}
export -f build_one
printf '%s\0' "${all[@]}" | xargs -0 -P 6 -n 1 bash -ec 'build_one "$1"' --
g++ -shared -o libdp_cuda89.so ./*.o -Wl,--no-undefined -Wl,-rpath,"$t/lib:$d:$tc/lib" \
    -L"$t/lib" -L"$d" -L"$tc/lib" -ldeepmd_op_pt -ldeepmd -ltorch -ltorch_cpu -ltorch_cuda \
    -lc10_cuda -lc10 -lcudart -lcublasLt -lcufft
sha256sum libdp_cuda89.so
