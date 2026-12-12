#!/usr/bin/env bash
# The LoupMD dual-backend wheel (PLAN.md S2-T02):
#   - NVIDIA CUDA library (loupmd/_lib/libloupmd.so) for compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0,
#     built in a CUDA 13.3.0 image on Rocky Linux 8 (glibc 2.28).
#   - AMD ROCm/HIP library (loupmd/_lib/hip/libloupmd.so) for gfx90a (MI200), gfx942 (MI300), and gfx1100 (RDNA3),
#     built in a ROCm 7.2.4 image on Rocky Linux 8 (glibc 2.28, GCC 8.5 libstdc++).
# Tagged py3-none-manylinux_2_28_x86_64.
#
#   tools/release/build_wheel.sh [OUT_DIR]          the wheel lands in OUT_DIR (default: dist/)
#
# The tree that is built is `git archive` of a commit: nothing uncommitted is in the wheel.
#   LOUPMD_WHEEL_REF        the commit (default HEAD)
#   LOUPMD_WHEEL_IMAGE      the CUDA build image's name (default loupmd-wheel-build:cuda13.3.0-rocky8; built on
#                           first use from tools/release/Dockerfile.wheel)
#   LOUPMD_WHEEL_ROCM_IMAGE the ROCm build image's name (default loupmd-wheel-build:rocm7.2.4-rocky8; built on
#                           first use from tools/release/Dockerfile.wheel-rocm)
#   LOUPMD_WHEEL_ARCHS      the CUDA compute capabilities, for a quick build (e.g. "89 120"; default: all six)
#   LOUPMD_WHEEL_HIP_ARCH   the AMD ROCm targets (default "gfx90a,gfx942,gfx1100")
#   LOUPMD_WHEEL_SKIP_HIP   set to 1 to skip the ROCm/HIP stage and build a CUDA-only wheel
#   LOUPMD_WHEEL_JOBS       the number of make jobs in each container (default 6)
#   LOUPMD_WHEEL_MAX_BYTES  the largest wheel the build accepts (default 100000000, PyPI's limit per file)
#   DOCKER                  the docker command (default docker)
# Needs docker and git; neither a GPU nor a CUDA/ROCm toolkit on the host. Runs in Git Bash on Windows too.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
# Git Bash: with the path conversion off (below) git.exe does not take /d/...; D:/... serves bash, git and docker.
if command -v cygpath > /dev/null 2>&1; then root=$(cygpath -m "$root"); fi
out=${1:-$root/dist}
ref=${LOUPMD_WHEEL_REF:-HEAD}
image=${LOUPMD_WHEEL_IMAGE:-loupmd-wheel-build:cuda13.3.0-rocky8}
rocm_image=${LOUPMD_WHEEL_ROCM_IMAGE:-loupmd-wheel-build:rocm7.2.4-rocky8}
hip_arch=${LOUPMD_WHEEL_HIP_ARCH:-gfx90a,gfx942,gfx1100}
skip_hip=${LOUPMD_WHEEL_SKIP_HIP:-0}
jobs=${LOUPMD_WHEEL_JOBS:-6}
docker=${DOCKER:-docker}

# Git Bash rewrites arguments that look like paths; the container's paths must stay as they are, and the host's
# paths go to docker in the host's own form.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
native() { if command -v cygpath > /dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }

commit=$(git -C "$root" rev-parse --verify "$ref^{commit}")
echo "building the wheel of $commit"

hip_name=""
cuda_name="loupmd-wheel-$$"
hip_tmp=""
cleanup() {
    [ -n "$hip_name" ] && "$docker" rm -f "$hip_name" > /dev/null 2>&1 || true
    "$docker" rm -f "$cuda_name" > /dev/null 2>&1 || true
    [ -n "$hip_tmp" ] && rm -rf "$hip_tmp" > /dev/null 2>&1 || true
}
trap cleanup EXIT

hip_mount=()
if [ "$skip_hip" != "1" ]; then
    echo "--- stage 1/2: building ROCm/HIP libloupmd.so ($hip_arch) in $rocm_image"
    "$docker" build -q -t "$rocm_image" -f "$(native "$here/Dockerfile.wheel-rocm")" "$(native "$here")" > /dev/null
    hip_name="loupmd-wheel-hip-$$"
    IFS= read -r -d '' hip_script <<'HIP_EOF' || true
mkdir -p /work && tar -x -C /work && cd /work
echo "hipcc $(hipcc --version | head -1), glibc $(ldd --version | head -1 | grep -o '[0-9.]*$'), $(python3.11 --version)"
start=$(date +%s)
make -j"${LOUPMD_WHEEL_JOBS:-6}" GPU=hip HIP_ARCH="$HIP_ARCH" wheel-hip-lib > build-hip-lib.log 2>&1 || { tail -40 build-hip-lib.log; exit 1; }
echo "HIP library built in $(( $(date +%s) - start )) s"
python3.11 - build/wheel-hip/libloupmd.so "$HIP_ARCH" <<'PY'
import os
import re
import subprocess
import sys

lib, arch_spec = sys.argv[1], sys.argv[2]
archs = [a for a in re.split(r"[,\s]+", arch_spec.strip()) if a]
data = open(lib, "rb").read()
print(f"{os.path.basename(lib)} (HIP), {len(data)} bytes:")
for arch in archs:
    marker = f"amdgcn-amd-amdhsa--{arch}".encode()
    count = data.count(marker)
    print(f"  {arch}: {count} code object(s)")
    if count <= 0:
        sys.exit(f"no AMD code object for {arch} in {lib}")

limits = {"GLIBC": (2, 28), "GLIBCXX": (3, 4, 25), "CXXABI": (1, 3, 11)}
table = subprocess.run(["objdump", "-T", lib], capture_output=True, text=True, check=True).stdout
worst = {}
for family, version in re.findall(r"\b(GLIBC|GLIBCXX|CXXABI)_([0-9.]+)", table):
    worst[family] = max(worst.get(family, ()), tuple(int(part) for part in version.split(".")))
for family, limit in limits.items():
    found = worst.get(family, ())
    print(f"  {family}: needs up to {'.'.join(map(str, found)) or 'nothing'}, manylinux_2_28 allows {'.'.join(map(str, limit))}")
    if found > limit:
        sys.exit(f"{lib} needs {family}_{'.'.join(map(str, found))}")
p_out = subprocess.run(["objdump", "-p", lib], capture_output=True, text=True, check=True).stdout
needed = re.findall(r"NEEDED\s+(\S+)", p_out)
runpaths = re.findall(r"(?:RUNPATH|RPATH)\s+(\S+)", p_out)
print("  needs:", " ".join(needed))
print("  runpath:", " ".join(runpaths) or "none")
for rp in runpaths:
    if re.search(r"/opt/rocm-\d", rp):
        sys.exit(f"{lib} leaks version-pinned ROCm RUNPATH: {rp}")
PY
HIP_EOF
    git -C "$root" archive --format=tar "$commit" | "$docker" run -i --name "$hip_name" \
        -e HIP_ARCH="$hip_arch" -e LOUPMD_WHEEL_JOBS="$jobs" "$rocm_image" \
        bash -euo pipefail -c "$hip_script"
    hip_tmp=$(mktemp -d "${TMPDIR:-/tmp}/loupmd-hip-XXXXXX")
    "$docker" cp "$hip_name:/work/build/wheel-hip/libloupmd.so" "$(native "$hip_tmp/libloupmd.so")"
    hip_mount=(-v "$(native "$hip_tmp"):/hip_libs:ro" -e WHEEL_HIP_ARCHS="$hip_arch")
else
    echo "--- stage 1/2: skipped (LOUPMD_WHEEL_SKIP_HIP=1)"
fi

echo "--- stage 2/2: building CUDA libloupmd.so and packaging wheel in $image"
"$docker" build -q -t "$image" -f "$(native "$here/Dockerfile.wheel")" "$(native "$here")" > /dev/null
git -C "$root" archive --format=tar "$commit" | "$docker" run -i --name "$cuda_name" \
    ${hip_mount[@]+"${hip_mount[@]}"} \
    -e WHEEL_ARCHS="${LOUPMD_WHEEL_ARCHS:-}" -e LOUPMD_WHEEL_JOBS="$jobs" \
    -e LOUPMD_WHEEL_MAX_BYTES="${LOUPMD_WHEEL_MAX_BYTES:-}" "$image" \
    bash -euo pipefail -c 'mkdir -p /work && tar -x -C /work && cd /work && bash tools/release/wheel_in_container.sh'
mkdir -p "$out"
"$docker" cp "$cuda_name:/work/dist/." "$(native "$out")"
echo "in $out:"
ls -l "$out" | grep "\.whl$"
