#!/usr/bin/env bash
# Inside the CUDA build image, in a copy of the source tree (tools/release/build_wheel.sh starts it): the
# multi-architecture CUDA engine library, the optional prebuilt ROCm/HIP engine library mounted at /hip_libs,
# the package's _lib folder, the wheel, and the checks of PLAN.md S2-T02.
# WHEEL_ARCHS narrows the CUDA compute capabilities (default: the Makefile's six); LOUPMD_WHEEL_JOBS the make jobs.
set -euo pipefail
set +u; source /opt/rh/gcc-toolset-13/enable; set -u       # its script reads unset variables
export PATH=/usr/local/cuda/bin:$PATH
echo "nvcc $(nvcc --version | grep -o 'V[0-9][0-9.]*'), g++ $(g++ -dumpfullversion), glibc $(ldd --version | head -1 | grep -o '[0-9.]*$'), $(python3.11 --version)"

# build_wheel.sh always passes WHEEL_ARCHS, empty for the default: an empty value in the environment would replace
# the Makefile's list and nvcc would compile for its own default architecture.
archs=()
if [ -n "${WHEEL_ARCHS:-}" ]; then archs=("WHEEL_ARCHS=$WHEEL_ARCHS"); else unset WHEEL_ARCHS; fi
threads=()
if [ -n "${LOUPMD_WHEEL_THREADS:-}" ]; then threads=("WHEEL_THREADS=$LOUPMD_WHEEL_THREADS"); fi
cache_salt="cuda|$(nvcc --version | grep -o 'V[0-9][0-9.]*')|archs=${WHEEL_ARCHS:-default}"
if [ -d /obj_cache ] && [ -f tools/release/obj_cache.py ]; then
    python3.11 tools/release/obj_cache.py restore /obj_cache build/wheel "$cache_salt"
fi
start=$(date +%s)
make -j"${LOUPMD_WHEEL_JOBS:-6}" wheel-lib "${archs[@]}" "${threads[@]}" > build-lib.log 2>&1 || { tail -30 build-lib.log; exit 1; }
echo "CUDA library built in $(( $(date +%s) - start )) s"
if [ -d /obj_cache ] && [ -f tools/release/obj_cache.py ]; then
    python3.11 tools/release/obj_cache.py save /obj_cache build/wheel "$cache_salt"
fi

# What the package ships beside its modules (pyproject.toml, package-data): the CUDA library, the optional AMD
# ROCm/HIP library (_lib/hip/), the tensor-core kernel files, the kernel manifest, and what `loupmd build-kernels`
# compiles a plugin from.
lib=loupmd/_lib
mkdir -p "$lib/cubins" "$lib/kernel-src"
cp build/wheel/libloupmd.so "$lib/"
cp cubins/*.cubin "$lib/cubins/"
cp src/generated_generic_manifest.json "$lib/"
cp src/kernel_plugin.h src/generated_generic.cuh src/generated_sh16.cuh \
   src/gpu_compat.cuh src/gpu_api.hpp src/hip_cub_compat.cuh \
   src/kernels_common.cuh codegen/gen_generic.py "$lib/kernel-src/"

# When HIP runs in parallel with CUDA, wait for its sentinel before staging libloupmd.so.
if [ "${WAIT_FOR_HIP:-0}" = "1" ]; then
    echo "waiting for parallel ROCm/HIP build..."
    while [ ! -f /hip_libs/.done ] && [ ! -f /hip_libs/.fail ]; do sleep 1; done
    if [ -f /hip_libs/.fail ]; then
        echo "error: parallel ROCm/HIP build failed"
        exit 1
    fi
fi

hip_libs=()
if [ -f /hip_libs/libloupmd.so ]; then
    mkdir -p "$lib/hip"
    cp /hip_libs/libloupmd.so "$lib/hip/libloupmd.so"
    hip_libs=("$lib/hip/libloupmd.so")
    echo "staged ROCm/HIP library: $(stat -c %s "$lib/hip/libloupmd.so") bytes, sha256 $(sha256sum "$lib/hip/libloupmd.so" | cut -c1-16)"
fi

python3.11 -m build --wheel --no-isolation --outdir dist . > build-wheel.log 2>&1 || { tail -30 build-wheel.log; exit 1; }
python3.11 -m wheel tags --platform-tag manylinux_2_28_x86_64 --remove dist/*.whl > /dev/null
wheel=$(ls dist/*.whl)
echo "wheel $(basename "$wheel"), $(stat -c %s "$wheel") bytes, CUDA library sha256 $(sha256sum "$lib/libloupmd.so" | cut -c1-16)"
# PyPI takes files of up to 100 MB unless the project's limit was raised; LOUPMD_WHEEL_MAX_BYTES names a raised one.
max_bytes=${LOUPMD_WHEEL_MAX_BYTES:-100000000}
if [ "$(stat -c %s "$wheel")" -gt "$max_bytes" ]; then
    echo "error: the wheel is larger than $max_bytes bytes, PyPI's limit per file (set LOUPMD_WHEEL_MAX_BYTES if the"
    echo "project's limit was raised)"
    exit 1
fi

# ---- checks ----
for arch in ${WHEEL_ARCHS:-80 86 89 90 100 120}; do
    count=$(cuobjdump -lelf "$lib/libloupmd.so" | grep -c "sm_$arch" || true)
    echo "sm_$arch: $count ELF images in libloupmd.so (CUDA)"
    [ "$count" -gt 0 ] || { echo "no code for sm_$arch in $lib/libloupmd.so"; exit 1; }
done

# The newest symbol versions each library asks of the system: manylinux_2_28 allows glibc up to 2.28 and
# libstdc++ of GCC 8 (GLIBCXX_3.4.25, CXXABI_1.3.11). auditwheel's verdict is printed after it.
python3.11 - "$wheel" "$lib/libloupmd.so" ${hip_libs[@]+"${hip_libs[@]}"} <<'PY'
import os
import re
import subprocess
import sys
import zipfile

wheel, libs = sys.argv[1], sys.argv[2:]
limits = {"GLIBC": (2, 28), "GLIBCXX": (3, 4, 25), "CXXABI": (1, 3, 11)}
has_hip = any("/hip/" in lib.replace("\\", "/") for lib in libs)

for lib in libs:
    is_hip = "/hip/" in lib.replace("\\", "/")
    label = f"{os.path.basename(lib)} ({'HIP' if is_hip else 'CUDA'})"
    table = subprocess.run(["objdump", "-T", lib], capture_output=True, text=True, check=True).stdout
    worst = {}
    for family, version in re.findall(r"\b(GLIBC|GLIBCXX|CXXABI)_([0-9.]+)", table):
        worst[family] = max(worst.get(family, ()), tuple(int(part) for part in version.split(".")))
    print(f"{label}, {os.path.getsize(lib)} bytes:")
    for family, limit in limits.items():
        found = worst.get(family, ())
        print(f"  {family}: needs up to {'.'.join(map(str, found)) or 'nothing'}, manylinux_2_28 allows {'.'.join(map(str, limit))}")
        if found > limit:
            sys.exit(f"{lib} needs {family}_{'.'.join(map(str, found))}")
    p_out = subprocess.run(["objdump", "-p", lib], capture_output=True, text=True, check=True).stdout
    needed = re.findall(r"NEEDED\s+(\S+)", p_out)
    print("  needs:", " ".join(needed))
    if is_hip:
        runpaths = re.findall(r"(?:RUNPATH|RPATH)\s+(\S+)", p_out)
        print("  runpath:", " ".join(runpaths) or "none")
        for rp in runpaths:
            if re.search(r"/opt/rocm-\d", rp):
                sys.exit(f"{lib} leaks version-pinned ROCm RUNPATH: {rp}")
        arch_spec = os.environ.get("WHEEL_HIP_ARCHS") or "gfx90a,gfx942,gfx1100"
        archs = [a for a in re.split(r"[,\s]+", arch_spec.strip()) if a]
        data = open(lib, "rb").read()
        for arch in archs:
            marker = f"amdgcn-amd-amdhsa--{arch}".encode()
            count = data.count(marker)
            print(f"  {arch}: {count} code object(s)")
            if count <= 0:
                sys.exit(f"no AMD code object for {arch} in {lib}")

names = zipfile.ZipFile(wheel).namelist()
must = [
    "loupmd/_lib/libloupmd.so",
    "loupmd/_lib/generated_generic_manifest.json",
    "loupmd/_lib/kernel-src/gen_generic.py",
    "loupmd/_lib/kernel-src/kernel_plugin.h",
    "loupmd/_lib/kernel-src/generated_generic.cuh",
    "loupmd/_lib/kernel-src/generated_sh16.cuh",
    "loupmd/_lib/kernel-src/gpu_compat.cuh",
    "loupmd/_lib/kernel-src/gpu_api.hpp",
    "loupmd/_lib/kernel-src/hip_cub_compat.cuh",
    "loupmd/_lib/kernel-src/kernels_common.cuh",
    "loupmd/_lib/cubins/tf32x3_hyb_sm120.cubin",
    "loupmd/bench/reference.json",
    "loupmd/bench/structures/water_216.extxyz",
    "loupmd/export/_vendor/VERSION",
    "loupmd/data/d3_tables.npz",
]
if has_hip:
    must.append("loupmd/_lib/hip/libloupmd.so")

missing = [name for name in must if name not in names]
stray = [name for name in names if name.startswith(("tests/", "tools/", "src/", "codegen/", "docs/", "loupgym/"))]
print(f"{len(names)} files in the wheel; missing: {missing or 'none'}; outside the package: {stray or 'none'}")
if missing or stray:
    sys.exit("the wheel's contents are not as planned")
meta = zipfile.ZipFile(wheel).read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
tags = zipfile.ZipFile(wheel).read(next(n for n in names if n.endswith(".dist-info/WHEEL"))).decode()
print(" | ".join(line for line in meta.splitlines() if line.startswith(("Name:", "Version:", "Requires-Dist:"))))
print(" | ".join(line for line in tags.splitlines() if line.startswith(("Tag:", "Root-Is-Purelib:"))))
PY
echo "--- auditwheel show (the CUDA and ROCm runtime libraries come from the NVIDIA wheels / system ROCm, not from this wheel)"
python3.11 -m auditwheel show "$wheel" 2>&1 | sed -n 1,25p || true
