"""CPU unit tests for AMD ROCm/HIP build tooling, GPU discovery, library loading, doctor, gen_product, and static audit.

Runs entirely on CPU with mocked CLI/library probes — requires no GPU and no compiled shared libraries.
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path

import pytest

from loupmd import _core, _gpu, bench, kernels, runtime
from loupmd.bench import protocol
from loupmd.cli import doctor
from loupmd.errors import LoupError
from loupmd.export import gen_product
from loupgym import _lib as gym_lib

ROOT = Path(__file__).resolve().parents[2]


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("check_rocm_port", ROOT / "tools" / "check_rocm_port.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_rocm_port"] = module
    spec.loader.exec_module(module)
    return module


def _make_fake_elf64_so(path: Path, needed: bytes) -> None:
    """Write a minimal valid ELF64 shared object containing ``needed`` in its ``.dynstr`` section."""
    # Layout: [0..64) ELF header, [64..256) 3 section headers (null, SHT_DYNAMIC, SHT_STRTAB), [256..) .dynstr
    dynstr = b"\x00" + needed + b"\x00"
    shoff = 64
    shentsize = 64
    shnum = 3
    str_off = shoff + shentsize * shnum

    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        3,          # ET_DYN
        62,         # EM_X86_64
        1,          # EV_CURRENT
        0,          # e_entry
        0,          # e_phoff
        shoff,      # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        0,          # e_phentsize
        0,          # e_phnum
        shentsize,  # e_shentsize
        shnum,      # e_shnum
        2,          # e_shstrndx
    )
    sh_null = b"\x00" * 64
    # sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize
    sh_dyn = struct.pack("<IIQQQQIIQQ", 0, 6, 0, 0, 0, 0, 2, 0, 8, 16)
    sh_str = struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, str_off, len(dynstr), 0, 0, 1, 0)
    path.write_bytes(ehdr + sh_null + sh_dyn + sh_str + dynstr)


# ----------------------------------------------------------------------------------- amd-smi / rocm-smi parsing

def test_parse_amd_smi_json_list_and_wrapped_formats():
    sample_list = json.dumps([
        {
            "gpu": 0,
            "asic": {"market_name": "AMD Instinct MI300X", "target_graphics_version": "gfx942"},
            "driver": {"version": "6.10.5"},
            "vram": {"size": {"value": 196608, "unit": "MB"}},
            "usage": {"gfx_activity": {"value": 12, "unit": "%"}},
        },
        {
            "gpu": 1,
            "asic": {"market_name": "AMD Instinct MI250X", "target_graphics_version": "gfx90a:sramecc+:xnack-"},
            "driver": {"version": "6.10.5"},
            "vram": {"size": {"value": 64, "unit": "GB"}},
            "usage": {"gfx_activity": {"value": 0, "unit": "%"}},
        },
    ])
    parsed = _gpu.parse_amd_smi_json(sample_list)
    assert len(parsed) == 2
    assert parsed[0] == {
        "index": 0,
        "name": "AMD Instinct MI300X",
        "arch": "gfx942",
        "driver": "6.10.5",
        "vram_mb": 196608.0,
        "utilization_percent": 12,
        "vendor": "amd",
    }
    assert parsed[1]["arch"] == "gfx90a"
    assert parsed[1]["vram_mb"] == pytest.approx(65536.0)

    wrapped = json.dumps({"gpu_data": [{"gpu": 0, "name": "Radeon RX 7900 XTX", "gfx_version": "gfx1100"}]})
    parsed_w = _gpu.parse_amd_smi_json(wrapped)
    assert parsed_w[0]["name"] == "Radeon RX 7900 XTX"
    assert parsed_w[0]["arch"] == "gfx1100"


def test_parse_rocm_smi_json_and_csv():
    rocm_json = json.dumps({
        "card1": {
            "Card Series": "AMD Instinct MI210",
            "GFX Version": "gfx90a",
            "VRAM Total Memory (B)": "68702699520",
            "GPU use (%)": "45",
        },
        "card0": {
            "Card Series": "AMD Instinct MI300X",
            "GFX Version": "gfx942",
            "VRAM Total Memory (B)": "206158430208",
            "GPU use (%)": "0",
        },
        "system": {"Driver version": "6.8.5"},
    })
    parsed = _gpu.parse_rocm_smi_json(rocm_json)
    assert [g["index"] for g in parsed] == [0, 1]
    assert parsed[0]["name"] == "AMD Instinct MI300X" and parsed[0]["driver"] == "6.8.5"
    assert parsed[0]["arch"] == "gfx942" and parsed[0]["utilization_percent"] == 0
    assert parsed[0]["vram_mb"] == pytest.approx(206158430208 / (1024 * 1024), rel=1e-3)
    assert parsed[1]["utilization_percent"] == 45

    rocm_csv = (
        "device,Card series,GFX Version,Driver version,GPU use (%),VRAM Total Memory (B)\n"
        "card0,AMD Radeon PRO W7900,gfx1100,6.10.2,7,51539607552\n"
    )
    parsed_csv = _gpu.parse_rocm_smi_csv(rocm_csv)
    assert len(parsed_csv) == 1
    assert parsed_csv[0]["name"] == "AMD Radeon PRO W7900"
    assert parsed_csv[0]["arch"] == "gfx1100"
    assert parsed_csv[0]["utilization_percent"] == 7
    assert parsed_csv[0]["vram_mb"] == pytest.approx(49152.0)


def test_parse_amd_smi_processes_json_and_bench_fallback(monkeypatch):
    proc_json = json.dumps([
        {
            "gpu": 0,
            "process_list": [
                {"pid": 1234, "name": "python3", "memory_usage": {"vram_mem": {"value": 4096, "unit": "MB"}}},
            ],
        },
        {"gpu": 1, "process_list": [{"pid": 9999, "name": "lmp", "memory_usage": {"vram_mem": {"value": 512, "unit": "MB"}}}]},
    ])
    procs = _gpu.parse_amd_smi_processes_json(proc_json, device=0)
    assert procs == [{"pid": 1234, "name": "python3", "memory": "4096 MiB"}]

    monkeypatch.setattr(bench, "_nvidia_smi", lambda: None)
    monkeypatch.setattr(bench, "_amd_smi", lambda: "/opt/rocm/bin/amd-smi")
    monkeypatch.setattr(bench, "_rocm_smi", lambda: None)
    monkeypatch.setattr(_gpu, "query_amd_gpus", lambda: [
        {"index": 0, "name": "AMD Instinct MI300X", "arch": "gfx942", "driver": "6.10.5", "vram_mb": 196608.0,
         "utilization_percent": 3, "vendor": "amd", "rocm_version": "7.2.4"}
    ])
    monkeypatch.setattr(_gpu, "query_amd_processes", lambda device=0: procs)
    monkeypatch.setattr(_gpu, "query_amd_utilisation", lambda device=0: 3)
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)

    desc = bench.gpu_description(0)
    assert desc == {"name": "AMD Instinct MI300X", "compute_capability": "gfx942", "driver": "6.10.5"}
    assert bench.gpu_processes(0) == procs
    assert bench.gpu_utilisation(0) == 3

    row = protocol.row_from_blocks("SrTiO3 6x6x6", 1080, [2.0, 2.1], protocol.PROTOCOLS["quick"], 300.0)
    rec = protocol.make_record(
        [row], protocol.PROTOCOLS["quick"], "quick", desc,
        {"label": "omat0-medium", "file": "m.model", "sha256": "a" * 64, "head": None},
        "0.0.8+deadbeef", "0.0.8",
    )
    assert protocol.validate_record(rec) == []


def test_query_amd_gpus_fallback_from_amd_smi_to_rocm_smi(monkeypatch):
    monkeypatch.setattr(_gpu, "amd_smi", lambda: None)
    monkeypatch.setattr(_gpu, "rocm_smi", lambda: "/opt/rocm/bin/rocm-smi")
    monkeypatch.setattr(_gpu, "rocm_version", lambda: "7.2.4")

    def fake_run(cmd, **kw):
        if "--json" in cmd:
            return types.SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"card0": {"Card Series": "AMD Instinct MI300X", "GFX Version": "gfx942"}}),
                stderr="",
            )
        return types.SimpleNamespace(returncode=1, stdout="", stderr="err")

    monkeypatch.setattr(_gpu.subprocess, "run", fake_run)
    gpus = _gpu.query_amd_gpus()
    assert len(gpus) == 1
    assert gpus[0]["name"] == "AMD Instinct MI300X"
    assert gpus[0]["driver"] == "ROCm 7.2.4"
    assert gpus[0]["rocm_version"] == "7.2.4"


# ----------------------------------------------------------------------------------- HIP library discovery & FFT

def test_core_library_path_and_backend_detection(tmp_path, monkeypatch):
    pkg = tmp_path / "loupmd"
    pkg.mkdir()
    hip_dir = tmp_path / "build" / "hip" / "gfx90a-gfx942-gfx1100"
    hip_dir.mkdir(parents=True)
    hip_lib = hip_dir / "libloupmd.so"
    _make_fake_elf64_so(hip_lib, b"libamdhip64.so.7\x00libhipblas.so.3")

    census_dir = tmp_path / "build" / "hip" / "census-gfx90a"
    census_dir.mkdir(parents=True)
    (census_dir / "libloupmd.so").write_bytes(b"")

    monkeypatch.setattr(_core, "_PACKAGE", pkg)
    monkeypatch.setattr(_core, "_LIB", None)
    monkeypatch.setattr(_core, "_LIB_PATH", None)
    monkeypatch.delenv("LOUP_LIB", raising=False)
    monkeypatch.delenv("LOUP_ARCH", raising=False)
    monkeypatch.delenv("LOUP_GPU", raising=False)

    # Auto-probe finds build/hip/<arch>/libloupmd.so (ignoring census-*) when no CUDA lib exists
    assert _core.library_path() == hip_lib
    assert _core.detect_library_backend(path=hip_lib) == "hip"
    assert _core.detect_library_backend(hip_lib) == "hip"

    # Explicit LOUP_ARCH (both hyphen and comma forms)
    single = tmp_path / "build" / "hip" / "gfx942" / "libloupmd.so"
    single.parent.mkdir(parents=True)
    single.write_bytes(b"")
    monkeypatch.setenv("LOUP_ARCH", "gfx942")
    assert _core.library_path() == single
    monkeypatch.setenv("LOUP_ARCH", "gfx90a,gfx942,gfx1100")
    assert _core.library_path() == hip_lib

    # C symbol loup_gpu_backend() wins when present on a loaded handle
    class FakeHandle:
        def loup_gpu_backend(self):
            return b"hip"

    assert _core.detect_library_backend(lib=FakeHandle()) == "hip"

    # ELF64 CUDA binary detected cleanly as "cuda"
    cuda_lib = tmp_path / "libloupmd.so"
    _make_fake_elf64_so(cuda_lib, b"libcudart.so.13\x00libcublas.so.13")
    assert _core.detect_library_backend(path=cuda_lib) == "cuda"


def test_ensure_fft_loads_hipfft_when_backend_is_hip(tmp_path, monkeypatch):
    rocm_lib = tmp_path / "rocm" / "lib"
    rocm_lib.mkdir(parents=True)
    hipfft = rocm_lib / "libhipfft.so.0"
    hipfft.write_bytes(b"")

    tried = []

    def fake_cdll(name, mode=0):
        tried.append(str(name))
        if str(name) == str(hipfft):
            return object()
        raise OSError(f"cannot open {name}")

    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    assert _core.ensure_fft is _core.ensure_cufft
    assert _core.ensure_cufft(backend="hip") is True
    assert str(hipfft) in tried
    assert not any("libcufft" in t for t in tried)


def test_loupgym_discovers_hip_training_libraries(tmp_path, monkeypatch):
    hip_dir = tmp_path / "build" / "hip" / "gfx90a-gfx942-gfx1100"
    hip_dir.mkdir(parents=True)
    for name in ("libloupmd_ft.so", "libloup_lrsk_full_train_v3.so", "libloupstrain.so"):
        (hip_dir / name).write_bytes(b"")

    monkeypatch.setattr(gym_lib, "_PKG_DIR", tmp_path / "loupgym")
    monkeypatch.setattr(gym_lib, "_REPO_ROOT", tmp_path)
    for var in ("LOUP_FT_LIB", "LOUP_LRSK_FT_LIB", "LOUP_STRAIN_LIB", "LOUP_LIB", "LOUP_GPU"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("LOUP_ARCH", "gfx90a-gfx942-gfx1100")
    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == hip_dir / "libloupmd_ft.so"
    assert (
        gym_lib.find_native_lib("libloup_lrsk_full_train_v3.so", env_var="LOUP_LRSK_FT_LIB")
        == hip_dir / "libloup_lrsk_full_train_v3.so"
    )
    assert gym_lib.find_native_lib("libloupstrain.so", env_var="LOUP_STRAIN_LIB") == hip_dir / "libloupstrain.so"

    # Also resolves via LOUP_LIB sibling directory when LOUP_ARCH is unset
    monkeypatch.delenv("LOUP_ARCH")
    monkeypatch.setenv("LOUP_LIB", str(hip_dir / "libloupmd.so"))
    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == hip_dir / "libloupmd_ft.so"


# ----------------------------------------------------------------------------------- runtime_info & doctor on ROCm

def test_runtime_info_reports_hip_backend_and_amd_gpu(tmp_path, monkeypatch):
    hip_lib = tmp_path / "build" / "hip" / "gfx942" / "libloupmd.so"
    hip_lib.parent.mkdir(parents=True)
    hip_lib.write_bytes(b"")

    monkeypatch.setattr(_core, "_LIB", None)
    monkeypatch.setattr(_core, "_LIB_PATH", None)
    monkeypatch.setattr(_core, "library_path", lambda: hip_lib)
    monkeypatch.setattr(_core, "library_version", lambda: "0.0.8+abcdef0123456789")
    monkeypatch.setattr(_gpu, "rocm_version", lambda: "7.2.4")
    monkeypatch.setattr(_gpu, "query_amd_gpus", lambda: [
        {"index": 0, "name": "AMD Instinct MI300X", "arch": "gfx942", "driver": "6.10.5", "vram_mb": 196608.0,
         "utilization_percent": 5, "vendor": "amd", "rocm_version": "7.2.4"}
    ])
    monkeypatch.setattr(runtime, "_loaded", lambda part: "/opt/rocm/lib/libamdhip64.so.7" if part == "libamdhip64" else None)

    info = runtime.runtime_info()
    assert info.backend == "hip"
    assert info.rocm_version == "7.2.4"
    assert info.cuda_runtime == "/opt/rocm/lib/libamdhip64.so.7"
    assert len(info.gpus) == 1 and info.gpus[0].vendor == "amd" and info.gpus[0].compute_capability == "gfx942"
    text = str(info)
    assert "[hip]" in text and "HIP runtime: /opt/rocm/lib/libamdhip64.so.7 (ROCm 7.2.4)" in text
    assert "GPU 0: AMD Instinct MI300X, arch gfx942, driver 6.10.5" in text


def test_doctor_checks_rocm_libraries_on_amd_gpu(tmp_path, monkeypatch):
    hip_lib = tmp_path / "build" / "hip" / "gfx942" / "libloupmd.so"
    hip_lib.parent.mkdir(parents=True)
    hip_lib.write_bytes(b"")

    checked_rocm = []
    monkeypatch.setattr(doctor, "probe_gpus", lambda: (_ for _ in ()).throw(OSError("nvidia-smi missing")))
    monkeypatch.setattr(doctor, "probe_amd_gpus", lambda: [
        {"index": 0, "name": "AMD Instinct MI300X", "arch": "gfx942", "driver": "6.10.5", "vram_mb": 196608.0,
         "utilization_percent": 0, "vendor": "amd", "rocm_version": "7.2.4"}
    ])
    monkeypatch.setattr(doctor, "probe_rocm_runtime_library", lambda name: checked_rocm.append(name))
    monkeypatch.setattr(doctor, "probe_library", lambda: (hip_lib, "0.0.8+abcdef0123456789"))
    monkeypatch.setattr(doctor, "probe_module", lambda name: True)
    monkeypatch.setenv("LOUPMD_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("LOUPMD_MODELS", str(tmp_path / "models"))

    checks = doctor.run_checks(hashes=False)
    assert checked_rocm == list(doctor.ROCM_RUNTIME_LIBRARIES)
    assert not [c for c in checks if c.status == doctor.FAIL]
    assert not [c for c in checks if "tensor-core" in c.what]
    assert any("ROCm runtime library libhipfft.so" in c.what and c.status == doctor.OK for c in checks)

    # Missing libhiprtc.so fails with a ROCm fix hint
    def missing_rtc(name):
        if name == "libhiprtc.so":
            raise OSError("libhiprtc.so: cannot open shared object file")

    monkeypatch.setattr(doctor, "probe_rocm_runtime_library", missing_rtc)
    failed = [c for c in doctor.run_checks(hashes=False) if c.status == doctor.FAIL]
    assert [c.what for c in failed] == ["ROCm runtime library libhiprtc.so"]
    assert "ROCm 7.2+" in failed[0].fix


# ----------------------------------------------------------------------------------- gen_product & static audit

def test_gen_product_emits_zero_raw_warp_primitives(monkeypatch):
    from loupmd.export._vendor.fastmace.kernels.cuda import sc_factored

    monkeypatch.setitem(sys.modules, "loupmd.export._fastmace", types.SimpleNamespace(sc_factored=sc_factored))
    audit = _load_audit_module()

    prog = sc_factored.Program(16)
    n0 = prog.mul(-1, -1)
    n1 = prog.dot(((-2, -2), (-3, -3), (-4, -4)))

    # lmax_out = 0 (exercises gprod_fwd, gprod_bwd, gprod_ro1_fused, gprod_ro1s_fused, gprod_ro1c_fused, fwdc, bwdc)
    src0, lo0 = gen_product.emit_product("test0", prog, [{0: n0}, {0: n1}], (16, 2, 1, None), dm_half=True)
    assert lo0 == 0
    assert "loup_shfl_xor32(" in src0
    assert "loup_shfl_xor16_low(" in src0
    assert audit.RAW_WARP_RE.findall(src0) == []

    # lmax_out = 1 (exercises vector outputs)
    src1, lo1 = gen_product.emit_product("test1", prog, [{0: n0, 1: -2, 2: -3, 3: -4}], (16, 1, 4, None))
    assert lo1 == 1
    assert "loup_shfl_xor32(" in src1
    assert audit.RAW_WARP_RE.findall(src1) == []

    # Static audit of gen_product.py itself must be clean
    assert audit.audit_file(ROOT / "loupmd" / "export" / "gen_product.py", root=ROOT) == []


def test_check_rocm_port_rules_and_cli(tmp_path):
    audit = _load_audit_module()

    # Clean file with guarded CUDA include, guarded PTX asm, and warp strings in comments/strings
    clean = tmp_path / "clean.cu"
    clean.write_text(
        '#include "gpu_api.hpp"\n'
        '#if !defined(LOUP_HIP)\n'
        '#include <cublasLt.h>\n'
        '__device__ void f() { asm volatile("nop;"); }\n'
        '#endif\n'
        '#ifdef LOUP_HIP\n'
        '__device__ int g(int x) { return loup_shfl_xor32(x, 1); }\n'
        '#else\n'
        '#include <cuda_runtime.h>\n'
        '#ifdef __CUDA_ARCH__\n'
        '__device__ void h() { __asm__ volatile("nop;"); }\n'
        '#endif\n'
        '#endif\n'
        '// comment mentioning __shfl_xor_sync and warpSize and asm\n'
        'const char* msg = "warpSize __syncwarp __ballot_sync";\n',
        encoding="utf-8",
    )
    assert audit.audit_file(clean, root=tmp_path) == []
    assert audit.main([str(clean)]) == 0

    # Bad file violating all three rules
    bad = tmp_path / "bad.cu"
    bad.write_text(
        "#include <cuda_runtime.h>\n"
        "__device__ int k(int x) {\n"
        "  int y = __shfl_xor_sync(0xffffffffu, x, 1);\n"
        "  int w = warpSize;\n"
        "  __syncwarp();\n"
        '  asm volatile("bar.sync 1, 128;");\n'
        "  return y + w;\n"
        "}\n",
        encoding="utf-8",
    )
    findings = audit.audit_file(bad, root=tmp_path)
    rules = {f.rule for f in findings}
    assert rules == {"raw-cuda-include", "raw-warp-primitive", "unguarded-asm-wmma"}
    assert audit.main([str(bad)]) == 1

    # Portability layer headers are exempt
    assert audit.audit_cpp_text("#include <cuda_runtime.h>\nint x = warpSize;\n", "src/gpu_compat.cuh") == []
    assert audit.audit_cpp_text("#include <cublas_v2.h>\n", "src/gpu_api.hpp") == []


# ----------------------------------------------------------------------------------- dual-backend wheel & hipcc plugins

def test_core_dual_backend_wheel_auto_selection(tmp_path, monkeypatch):
    pkg = tmp_path / "loupmd"
    shipped_cuda = pkg / "_lib" / "libloupmd.so"
    shipped_hip = pkg / "_lib" / "hip" / "libloupmd.so"
    shipped_hip.parent.mkdir(parents=True)
    shipped_cuda.write_bytes(b"")
    shipped_hip.write_bytes(b"")

    build_hip = tmp_path / "build" / "hip" / "gfx942" / "libloupmd.so"
    build_hip.parent.mkdir(parents=True)
    build_hip.write_bytes(b"")

    monkeypatch.setattr(_core, "_PACKAGE", pkg)
    monkeypatch.setattr(_core, "_LIB", None)
    monkeypatch.setattr(_core, "_LIB_PATH", None)
    for var in ("LOUP_LIB", "LOUP_GPU", "LOUP_ARCH"):
        monkeypatch.delenv(var, raising=False)

    # Auto: NVIDIA present -> CUDA shipped lib
    monkeypatch.setattr(_core, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(_core, "_has_rocm_gpu", lambda: True)
    assert _core.library_path() == shipped_cuda

    # Auto: no NVIDIA + ROCm present -> HIP shipped lib
    monkeypatch.setattr(_core, "_has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(_core, "_has_rocm_gpu", lambda: True)
    assert _core.library_path() == shipped_hip
    assert _core.detect_library_backend(shipped_hip) == "hip"

    # Auto: neither GPU present -> fallback to CUDA shipped lib
    monkeypatch.setattr(_core, "_has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(_core, "_has_rocm_gpu", lambda: False)
    assert _core.library_path() == shipped_cuda

    # Explicit LOUP_GPU=hip and LOUP_GPU=rocm select shipped HIP lib even if NVIDIA is present
    monkeypatch.setattr(_core, "_has_nvidia_gpu", lambda: True)
    for val in ("hip", "rocm"):
        monkeypatch.setenv("LOUP_GPU", val)
        assert _core.library_path() == shipped_hip

    # Explicit LOUP_ARCH=gfx* checks build/hip/<arch>/ first, then _lib/hip/
    monkeypatch.delenv("LOUP_GPU")
    monkeypatch.setenv("LOUP_ARCH", "gfx942")
    assert _core.library_path() == build_hip
    monkeypatch.setenv("LOUP_ARCH", "gfx90a")
    assert _core.library_path() == shipped_hip

    # Explicit LOUP_GPU=cuda overrides AMD ROCm detection
    monkeypatch.delenv("LOUP_ARCH")
    monkeypatch.setattr(_core, "_has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(_core, "_has_rocm_gpu", lambda: True)
    monkeypatch.setenv("LOUP_GPU", "cuda")
    assert _core.library_path() == shipped_cuda

    # Explicit LOUP_LIB always wins
    custom = tmp_path / "custom.so"
    custom.write_bytes(b"")
    monkeypatch.setenv("LOUP_GPU", "hip")
    monkeypatch.setenv("LOUP_LIB", str(custom))
    assert _core.library_path() == custom


def test_loupgym_dual_backend_wheel_selection_and_preloads(tmp_path, monkeypatch):
    pkg = tmp_path / "loupgym"
    (pkg / "_lib" / "hip").mkdir(parents=True)
    names = ("libloupmd_ft.so", "libloup_lrsk_full_train_v3.so", "libloupstrain.so")
    for name in names:
        (pkg / "_lib" / name).write_bytes(b"")
        (pkg / "_lib" / "hip" / name).write_bytes(b"")

    preloads = []
    monkeypatch.setattr(_core, "_preload_nvidia_libs", lambda: preloads.append("nvidia"))
    monkeypatch.setattr(_core, "_preload_rocm_libs", lambda: preloads.append("rocm"))
    monkeypatch.setattr(gym_lib, "_PKG_DIR", pkg)
    monkeypatch.setattr(gym_lib, "_REPO_ROOT", tmp_path)
    for var in ("LOUP_FT_LIB", "LOUP_LRSK_FT_LIB", "LOUP_STRAIN_LIB", "LOUP_LIB", "LOUP_ARCH", "LOUP_GPU"):
        monkeypatch.delenv(var, raising=False)

    # Auto on NVIDIA: picks _lib/<name> and preloads NVIDIA libs
    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(gym_lib, "_has_rocm_gpu", lambda: False)
    for name in names:
        preloads.clear()
        assert gym_lib.find_native_lib(name) == pkg / "_lib" / name
        assert preloads == ["nvidia"]

    # Auto on AMD ROCm: picks _lib/hip/<name> and preloads ROCm libs
    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(gym_lib, "_has_rocm_gpu", lambda: True)
    for name in names:
        preloads.clear()
        assert gym_lib.find_native_lib(name) == pkg / "_lib" / "hip" / name
        assert preloads == ["rocm"]
        preloads.clear()
        assert gym_lib.shipped_lib(name) == pkg / "_lib" / "hip" / name
        assert preloads == ["rocm"]

    # Explicit LOUP_GPU=rocm overrides NVIDIA presence; LOUP_GPU=cuda overrides ROCm presence
    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setenv("LOUP_GPU", "rocm")
    preloads.clear()
    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == pkg / "_lib" / "hip" / "libloupmd_ft.so"
    assert preloads == ["rocm"]

    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(gym_lib, "_has_rocm_gpu", lambda: True)
    monkeypatch.setenv("LOUP_GPU", "cuda")
    preloads.clear()
    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == pkg / "_lib" / "libloupmd_ft.so"
    assert preloads == ["nvidia"]


def test_kernels_headers_and_hipcc_plugin_build(tmp_path, monkeypatch):
    assert {"gpu_compat.cuh", "gpu_api.hpp", "hip_cub_compat.cuh", "kernels_common.cuh", "kernel_plugin.h"} <= set(
        kernels._HEADERS
    )
    headers_dir, gen_path = kernels.kernel_sources()
    assert (headers_dir / "gpu_compat.cuh").is_file() and gen_path.is_file()

    model = tmp_path / "custom.model"
    model.write_bytes(b"not a model")
    calls = []

    def fake_run(cmd, **kw):
        calls.append([str(c) for c in cmd])
        if "--plugin" in cmd:
            scratch = Path(cmd[-1])
            cu = scratch / "loupmd-kernels-cccccccccccccccc.cu"
            cu.write_text("// hip plugin\n", encoding="utf-8")
            return types.SimpleNamespace(returncode=0, stdout=f"plugin cccccccccccccccc 0 29 {cu}\n", stderr="")
        Path(cmd[-1]).write_bytes(b"\x7fELF hip plugin")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(kernels, "find_hipcc", lambda environ=None: "/opt/rocm/bin/hipcc")
    env = {"LOUPMD_CACHE": str(tmp_path / "cache"), "ROCM_PATH": "/opt/rocm", "PATH": ""}
    res = kernels.build_plugins(model, arch="gfx942", environ=env, run=fake_run, log=lambda *_: None)
    assert res == [("cccccccccccccccc", tmp_path / "cache" / "lib" / "loupmd-kernels-cccccccccccccccc.so", True)]
    hip_cmd = calls[1]
    assert hip_cmd[0] == "/opt/rocm/bin/hipcc"
    assert "-x" in hip_cmd and hip_cmd[hip_cmd.index("-x") + 1] == "hip"
    assert "-DLOUP_HIP" in hip_cmd and "--offload-arch=gfx942" in hip_cmd
    assert "-shared" in hip_cmd and "-lamdhip64" in hip_cmd and "--cudart" not in hip_cmd

    # Auto-HIP when active library backend is HIP and --arch is omitted
    calls.clear()
    monkeypatch.setattr(_core, "library_backend", lambda: "hip")
    monkeypatch.setattr(kernels, "hip_architecture", lambda: "gfx90a")
    res2 = kernels.build_plugins(model, arch=None, force=True, environ=env, run=fake_run, log=lambda *_: None)
    assert res2[0][2] is True and "--offload-arch=gfx90a" in calls[1]

    # Failure reports hipcc clearly
    def fake_fail(cmd, **kw):
        if "--plugin" in cmd:
            return fake_run(cmd, **kw)
        return types.SimpleNamespace(returncode=1, stdout="", stderr="hipcc: error: syntax error")

    with pytest.raises(LoupError, match="hipcc failed on the kernels of signature cccccccccccccccc"):
        kernels.build_plugins(model, arch="gfx942", force=True, environ=env, run=fake_fail, log=lambda *_: None)
