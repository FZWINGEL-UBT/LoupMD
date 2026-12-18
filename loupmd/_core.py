"""ctypes binding of libloupmd's C interface (include/loupmd.h).

Nothing here imports torch. A failed library call raises ``BackendError`` with the library's own message
(``loup_last_error``); an argument the binding refuses before the library reads it raises ``InputError``.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import BackendError, InputError

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int_p = ctypes.POINTER(ctypes.c_int)

ABI_VERSION = 1  # LOUP_ABI_VERSION of include/loupmd.h this binding is written against
TILED_STATE_SLOTS = 64  # the integrator state block of loup_tiled_set_state / loup_tiled_get_state


class LoupDeviceIO(ctypes.Structure):
    """include/loupmd.h's LoupDeviceIO: device pointers and strides of the caller's position and force arrays."""
    _fields_ = [
        ("n_rows", ctypes.c_int),
        ("positions", ctypes.c_void_p),
        ("pos_row_stride", ctypes.c_longlong),
        ("pos_comp_stride", ctypes.c_longlong),
        ("ids", ctypes.c_void_p),
        ("forces", ctypes.c_void_p),
        ("f_row_stride", ctypes.c_longlong),
        ("f_comp_stride", ctypes.c_longlong),
        ("atom_energy", ctypes.c_void_p),
        ("flags", ctypes.c_int),
    ]


LOUP_IO_ENERGY, LOUP_IO_VIRIAL = 1, 2


class LoupMDStats(ctypes.Structure):
    _fields_ = [
        ("step_ms", ctypes.c_double),
        ("rebuilds", ctypes.c_int),
        ("final_potential_energy_ev", ctypes.c_double),
        ("final_kinetic_energy_ev", ctypes.c_double),
        ("final_temperature_k", ctypes.c_double),
        ("dangerous_builds", ctypes.c_int),
        ("tune_ms", ctypes.c_double),
        ("pipelined_steps", ctypes.c_int),
    ]


class LoupInfo(ctypes.Structure):
    _fields_ = [
        ("abi", ctypes.c_int),
        ("compute_capability", ctypes.c_int),
        ("n_layers", ctypes.c_int),
        ("has_long_range", ctypes.c_int),
        ("specialised", ctypes.c_int),
        ("n_species", ctypes.c_int),
        ("r_max", ctypes.c_double),
        ("gpu_name", ctypes.c_char * 64),
        ("kernel_signature", ctypes.c_char * 160),
    ]


# Integrator kinds and cell modes of include/loupmd.h.
LOUP_NVE, LOUP_LANGEVIN, LOUP_CSVR, LOUP_NHC = 0, 1, 2, 3
LOUP_BERENDSEN_NVT, LOUP_BERENDSEN_NPT, LOUP_BAOAB_NPT, LOUP_MTK_NPT, LOUP_BAOAB, LOUP_BAOAB_PRESS_NPT = 4, 5, 6, 7, 8, 9
LOUP_CELL_HYDROSTATIC, LOUP_CELL_FULL = 0, 1


class LoupIntegrator(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("kind", ctypes.c_int),
        ("dt_fs", ctypes.c_double),
        ("temp_k", ctypes.c_double),
        ("temp_rate_k_per_step", ctypes.c_double),
        ("friction_per_fs", ctypes.c_double),
        ("tau_t_fs", ctypes.c_double),
        ("mass_temp_k", ctypes.c_double),
        ("pressure_gpa", ctypes.c_double),
        ("tau_p_fs", ctypes.c_double),
        ("compressibility_per_gpa", ctypes.c_double),
        ("chain_length", ctypes.c_int),
        ("chain_loops", ctypes.c_int),
        ("p_chain_length", ctypes.c_int),
        ("p_chain_loops", ctypes.c_int),
        ("cell_mode", ctypes.c_int),
        ("cell_mask", ctypes.c_int * 3),
        ("fix_com", ctypes.c_int),
        ("thermo_every", ctypes.c_int),
        ("seed", ctypes.c_ulonglong),
    ]


LOUP_EXEC_AUTO, LOUP_EXEC_WHOLE, LOUP_EXEC_TILED, LOUP_EXEC_WAVEFRONT = 0, 1, 2, 3
LOUP_EVAL_STRESS, LOUP_EVAL_ENERGY_ONLY, LOUP_EVAL_PER_ATOM = 1, 2, 4
LOUP_ERR_UNSUPPORTED = -2


LOUP_MIN_LBFGS = 0


class LoupMinimizer(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("kind", ctypes.c_int),
        ("fmax_ev_a", ctypes.c_double),
        ("maxstep_a", ctypes.c_double),
        ("memory", ctypes.c_int),
        ("reserved", ctypes.c_int),
        ("damping", ctypes.c_double),
        ("alpha", ctypes.c_double),
    ]


class LoupMinStats(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.c_int),
        ("converged", ctypes.c_int),
        ("total_steps", ctypes.c_int),
        ("rebuilds", ctypes.c_int),
        ("force_passes", ctypes.c_int),
        ("repeated_passes", ctypes.c_int),
        ("max_force_ev_a", ctypes.c_double),
        ("potential_energy_ev", ctypes.c_double),
        ("force_ms", ctypes.c_double),
        ("optimizer_ms", ctypes.c_double),
    ]


class LoupThermoRow(ctypes.Structure):
    _fields_ = [
        ("step", ctypes.c_longlong),
        ("e_pot", ctypes.c_double),
        ("e_kin", ctypes.c_double),
        ("temp_k", ctypes.c_double),
        ("pressure_gpa", ctypes.c_double),
        ("volume_a3", ctypes.c_double),
        ("conserved", ctypes.c_double),
    ]


THERMO_DTYPE = np.dtype([("step", "<i8"), ("e_pot", "<f8"), ("e_kin", "<f8"), ("temp_k", "<f8"),
                         ("pressure_gpa", "<f8"), ("volume_a3", "<f8"), ("conserved", "<f8")])


class LoupMemoryPlan(ctypes.Structure):
    _fields_ = [
        ("whole_bytes", ctypes.c_size_t),
        ("tiled_global_bytes", ctypes.c_size_t),
        ("tile_workspace_bytes", ctypes.c_size_t),
        ("free_bytes", ctypes.c_size_t),
        ("receivers", ctypes.c_int),
        ("mode", ctypes.c_int),
        ("host_lists", ctypes.c_int),
        ("host_bytes", ctypes.c_size_t),
        ("host_state", ctypes.c_int),
    ]


@dataclass(frozen=True)
class MemoryPlan:
    """Device memory a system would take (``loup_plan_memory``), in bytes."""

    whole_bytes: int
    tiled_global_bytes: int
    tile_workspace_bytes: int
    free_bytes: int
    receivers: int
    mode: int               # LOUP_EXEC_WHOLE: fits whole; LOUP_EXEC_TILED: needs the capacity mode
    host_lists: bool = False  # the tiled plan keeps the tile lists' edges in pinned host memory (O31)
    host_bytes: int = 0       # the pinned host memory that takes (lists and layer state)
    host_state: bool = False  # the tiled plan keeps the layer outputs and their gradients in host memory too (O32)


class LoupExecution(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("receivers", ctypes.c_int),
        ("tiles", ctypes.c_longlong),
        ("budget_bytes", ctypes.c_size_t),
        ("peak_bytes", ctypes.c_size_t),
        ("lists_kept", ctypes.c_int),
        ("list_builds", ctypes.c_longlong),
        ("host_lists", ctypes.c_int),
        ("host_state", ctypes.c_int),
    ]


@dataclass(frozen=True)
class Execution:
    """How the last tiled call ran (``loup_get_execution``): its cap, tiles and device memory."""

    mode: int
    receivers: int
    tiles: int
    budget_bytes: int       # device memory free for the call when it began (the handle's own buffers included)
    peak_bytes: int         # the call's device peak: budget less the least memory free during the call
    lists_kept: bool = False  # the call kept the previous call's tile lists (no atom moved skin/2 since they were built)
    list_builds: int = 0      # tiled calls of this engine that built their tile lists
    host_lists: bool = False  # the call read its tile lists' edges from pinned host memory (O31)
    host_state: bool = False  # the call kept its layer outputs and gradients in pinned host memory (O32)


def integrator(kind: int, dt_fs: float = 1.0, **fields) -> LoupIntegrator:
    """A ``LoupIntegrator`` with ``size`` set and every field not named left at zero."""
    it = LoupIntegrator()
    it.size = ctypes.sizeof(LoupIntegrator)
    it.kind = int(kind)
    it.dt_fs = float(dt_fs)
    for name, value in fields.items():
        if name == "cell_mask":
            it.cell_mask = (ctypes.c_int * 3)(*[int(v) for v in value])
        elif name in ("size", "kind", "dt_fs") or name not in {f[0] for f in LoupIntegrator._fields_}:
            raise InputError(f"LoupIntegrator has no settable field {name!r}")
        else:
            setattr(it, name, value)
    return it


@dataclass(frozen=True)
class EngineInfo:
    """What an engine handle runs (``loup_get_info``)."""

    abi: int
    compute_capability: int   # of the handle's GPU, major * 10 + minor
    n_layers: int
    has_long_range: bool
    specialised: bool         # always False: the kernels specialised to MACE-OMAT-0 medium were retired
    n_species: int
    r_max: float              # A
    gpu_name: str
    kernel_signature: str


_LIB = None
_LIB_PATH: Path | None = None
_PACKAGE = Path(__file__).resolve().parent


def _normalize_arch_tag(arch: str) -> str:
    return "-".join(part for part in arch.replace(",", " ").split() if part)


def _hip_lib_candidates(root: Path, filename: str = "libloupmd.so") -> list[Path]:
    """HIP-built copies of ``filename`` under ``root/build/hip/<arch>/``, preferring full multi-arch builds over
    ``*-label`` or ``census-*`` directories."""
    hip_dir = root / "build" / "hip"
    if not hip_dir.is_dir():
        return []
    primary, secondary = [], []
    for cand in sorted(hip_dir.glob(f"*/{filename}")):
        tag = cand.parent.name
        if tag.startswith("census-") or tag.endswith("-label"):
            secondary.append(cand)
        else:
            primary.append(cand)
    return primary + secondary


def _has_nvidia_gpu() -> bool:
    """True when an NVIDIA GPU / WSL DirectX GPU interface or working nvidia-smi is present."""
    if os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/dxg"):
        return True
    from . import _gpu

    if _gpu.nvidia_smi() is None:
        return False
    try:
        return bool(_gpu.query_gpus())
    except OSError:
        return False


def _has_rocm_gpu() -> bool:
    """True when an AMD ROCm/KFD device or working amd-smi / rocm-smi is present."""
    if os.path.exists("/dev/kfd"):
        return True
    from . import _gpu

    return _gpu.has_amd_gpu()


def _prefer_hip_backend() -> bool:
    gpu_env = (os.environ.get("LOUP_GPU") or "").strip().lower()
    if gpu_env in ("hip", "rocm"):
        return True
    if gpu_env == "cuda":
        return False
    arch_env = (os.environ.get("LOUP_ARCH") or "").strip().lower()
    if arch_env.startswith("gfx"):
        return True
    if _has_nvidia_gpu():
        return False
    return _has_rocm_gpu()


def library_path() -> Path:
    """The library this process uses: ``LOUP_LIB`` if set; else explicit ``LOUP_GPU`` / ``LOUP_ARCH`` preference
    across checkout builds and dual-backend wheel libraries (``_lib/hip/libloupmd.so`` vs ``_lib/libloupmd.so``);
    else auto-selection preferring CUDA when NVIDIA hardware is present, HIP when AMD ROCm hardware is present,
    and CUDA as the fallback."""
    override = os.environ.get("LOUP_LIB")
    if override:
        return Path(override)

    gpu_env = (os.environ.get("LOUP_GPU") or "").strip().lower()
    arch_env = (os.environ.get("LOUP_ARCH") or "").strip()
    shipped_cuda = _PACKAGE / "_lib" / "libloupmd.so"
    shipped_hip = _PACKAGE / "_lib" / "hip" / "libloupmd.so"
    checkout = _PACKAGE.parent / "libloupmd.so"
    hip_cands = _hip_lib_candidates(_PACKAGE.parent, "libloupmd.so")

    if gpu_env in ("hip", "rocm") or arch_env.lower().startswith("gfx"):
        if arch_env:
            tag = _normalize_arch_tag(arch_env)
            arch_hip = _PACKAGE.parent / "build" / "hip" / tag / "libloupmd.so"
            if arch_hip.is_file():
                return arch_hip
        if shipped_hip.is_file():
            return shipped_hip
        if hip_cands:
            return hip_cands[0]
        if arch_env:
            return _PACKAGE.parent / "build" / "hip" / _normalize_arch_tag(arch_env) / "libloupmd.so"
        return shipped_hip if (_PACKAGE / "_lib").is_dir() else _PACKAGE.parent / "build" / "hip" / "gfx90a-gfx942-gfx1100" / "libloupmd.so"

    if arch_env:
        tag = _normalize_arch_tag(arch_env)
        cuda_cand = _PACKAGE.parent / "build" / tag / "libloupmd.so"
        hip_cand = _PACKAGE.parent / "build" / "hip" / tag / "libloupmd.so"
        if tag.startswith("sm_") or gpu_env == "cuda":
            return cuda_cand if cuda_cand.is_file() or not hip_cand.is_file() else hip_cand
        return hip_cand if hip_cand.is_file() or not cuda_cand.is_file() else cuda_cand

    if gpu_env == "cuda":
        return shipped_cuda if shipped_cuda.is_file() else checkout

    # Auto selection: prefer CUDA if NVIDIA present, else HIP if AMD ROCm present, else fallback to CUDA.
    if _has_nvidia_gpu():
        if shipped_cuda.is_file():
            return shipped_cuda
        if checkout.is_file():
            return checkout
        if hip_cands:
            return hip_cands[0]
        return checkout

    if _has_rocm_gpu():
        if shipped_hip.is_file():
            return shipped_hip
        if hip_cands:
            return hip_cands[0]
        return shipped_cuda if shipped_cuda.is_file() else checkout

    if shipped_cuda.is_file():
        return shipped_cuda
    if checkout.is_file():
        return checkout
    if hip_cands:
        return hip_cands[0]
    if shipped_hip.is_file():
        return shipped_hip
    return checkout


def _elf_is_hip(path: Path) -> bool | None:
    """Inspect an ELF64 shared library's ``.dynstr`` for ``libamdhip64.so`` / ``libhipblas.so`` without loading."""
    import struct

    try:
        with open(path, "rb") as fp:
            hdr = fp.read(64)
            if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                return None
            e_shoff = struct.unpack_from("<Q", hdr, 40)[0]
            e_shentsize, e_shnum = struct.unpack_from("<HH", hdr, 58)
            if not e_shoff or e_shentsize < 64 or e_shnum == 0 or e_shnum > 4096:
                return None
            fp.seek(e_shoff)
            sh_table = fp.read(e_shentsize * e_shnum)
            if len(sh_table) < e_shentsize * e_shnum:
                return None
            dynstr_idx = None
            for i in range(e_shnum):
                off = i * e_shentsize
                sh_type = struct.unpack_from("<I", sh_table, off + 4)[0]
                if sh_type == 6:  # SHT_DYNAMIC
                    dynstr_idx = struct.unpack_from("<I", sh_table, off + 40)[0]
                    break
            if dynstr_idx is None or dynstr_idx >= e_shnum:
                return None
            ds_off = dynstr_idx * e_shentsize
            str_offset, str_size = struct.unpack_from("<QQ", sh_table, ds_off + 24)
            if str_size == 0 or str_size > (4 << 20):
                return None
            fp.seek(str_offset)
            dynstr = fp.read(str_size)
    except OSError:
        return None
    if b"libamdhip64.so" in dynstr or b"libhipblas.so" in dynstr:
        return True
    if b"libcudart.so" in dynstr or b"libcublas.so" in dynstr:
        return False
    return None


def detect_library_backend(lib=None, path: Path | None = None) -> str:
    """Return ``'hip'`` or ``'cuda'`` for the loaded library handle or shared object path (safe fallback)."""
    if path is None and isinstance(lib, (str, os.PathLike)):
        path = Path(lib)
        lib = None
    handle = lib
    if handle is None and _LIB is not None and (path is None or _LIB_PATH is None or Path(path) == _LIB_PATH):
        handle = _LIB
    if handle is not None and hasattr(handle, "loup_gpu_backend"):
        try:
            fn = handle.loup_gpu_backend
            fn.argtypes = []
            fn.restype = ctypes.c_char_p
            raw = fn()
            if raw:
                val = raw.decode("ascii", errors="replace").strip().lower()
                if val in ("hip", "cuda"):
                    return val
        except (AttributeError, OSError, ctypes.ArgumentError):
            pass
    so_path = Path(path) if path is not None else library_path()
    elf_hip = _elf_is_hip(so_path)
    if elf_hip is not None:
        return "hip" if elf_hip else "cuda"
    parts = [p.lower() for p in so_path.parts]
    if "hip" in parts and ("build" in parts or "_lib" in parts):
        return "hip"
    if (os.environ.get("LOUP_GPU") or "").strip().lower() in ("hip", "rocm"):
        return "hip"
    return "cuda"


def library_backend() -> str:
    """GPU backend (``'cuda'`` or ``'hip'``) of the active ``libloupmd.so``."""
    return detect_library_backend()


def _preload_nvidia_libs():
    """cuBLAS and the CUDA runtime from the nvidia pip wheels, for when they are not on the loader path."""
    import importlib.util

    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return
    for base in spec.submodule_search_locations:
        for sub in ("cu13/lib", "cublas/lib", "cuda_runtime/lib"):
            for name in ("libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13",
                         "libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"):
                f = Path(base) / sub / name
                if f.exists():
                    try:
                        ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


def _preload_rocm_libs():
    """HIP runtime and hipBLAS from ``${ROCM_PATH:-/opt/rocm}/lib``, for when they are not on the loader path."""
    roots = []
    env = os.environ.get("ROCM_PATH")
    if env:
        roots.append(Path(env))
    default = Path("/opt/rocm")
    if default not in roots:
        roots.append(default)
    for root in roots:
        libdir = root / "lib"
        if not libdir.is_dir():
            continue
        for name in ("libamdhip64.so", "libhipblas.so"):
            f = libdir / name
            if f.exists():
                try:
                    ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def ensure_hipfft() -> bool:
    """Make hipFFT loadable by name for mesh FFTs under ROCm/HIP (``libhipfft.so.0`` / ``libhipfft.so``)."""
    for name in ("libhipfft.so.0", "libhipfft.so"):
        try:
            ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
            return True
        except OSError:
            pass
    roots = []
    env = os.environ.get("ROCM_PATH")
    if env:
        roots.append(Path(env))
    default = Path("/opt/rocm")
    if default not in roots:
        roots.append(default)
    for root in roots:
        for name in ("libhipfft.so.0", "libhipfft.so"):
            f = root / "lib" / name
            if f.exists():
                try:
                    ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
                    return True
                except OSError:
                    pass
    return False


def ensure_cufft(backend: str | None = None) -> bool:
    """Make cuFFT (or hipFFT under ROCm/HIP) loadable by its name for mesh FFTs (PLAN.md D79: the library opens it
    with dlopen when a mesh is first made). False when not found."""
    be = backend or library_backend()
    if be == "hip":
        return ensure_hipfft()
    import importlib.util

    for name in ("libcufft.so.12", "libcufft.so.13"):
        try:
            ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
            return True
        except OSError:
            pass
    spec = importlib.util.find_spec("nvidia")
    for base in (spec.submodule_search_locations or []) if spec is not None else []:
        for sub in ("cu13/lib", "cufft/lib"):
            for name in ("libcufft.so.12", "libcufft.so.13"):
                f = Path(base) / sub / name
                if f.exists():
                    try:
                        ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
                        return True
                    except OSError:
                        pass
    return False


ensure_fft = ensure_cufft


def _load_lib():
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB
    so_path = library_path()
    try:
        lib = ctypes.CDLL(str(so_path))
    except OSError:
        if detect_library_backend(path=so_path) == "hip":
            _preload_rocm_libs()
        else:
            _preload_nvidia_libs()
        try:
            lib = ctypes.CDLL(str(so_path))
        except OSError as exc:
            raise BackendError(f"cannot load {so_path}", why=str(exc),
                               next_step="Build the library with `make` (or `tools/build_hip.sh` for ROCm), or point "
                                         "LOUP_LIB at a build.") from None
    # The interface version first: nothing else of a library of another version is touched.
    abi = 0  # a build older than the version call
    if hasattr(lib, "loup_abi_version"):
        lib.loup_abi_version.argtypes = []
        lib.loup_abi_version.restype = ctypes.c_int
        abi = int(lib.loup_abi_version())
    if abi != ABI_VERSION:
        raise BackendError(
            f"{so_path} has C interface version {abi}, and this loupmd package needs version {ABI_VERSION}",
            why="the library and the Python package come from different builds",
            next_step="Rebuild the library from this source tree (`make`), or unset LOUP_LIB.")
    try:
        _bind(lib)
    except AttributeError as exc:  # a symbol of this binding is missing: an older build of the same version
        raise BackendError(
            f"{so_path} lacks a call this loupmd package uses ({exc})",
            why="the library was built from an older source tree than the Python package",
            next_step="Rebuild the library from this source tree (`make`), or unset LOUP_LIB.") from None
    _LIB = lib
    _LIB_PATH = Path(so_path)
    return lib


def _bind(lib):
    """Argument and result types of every call the package uses."""
    lib.loup_version.argtypes = []
    lib.loup_version.restype = ctypes.c_char_p
    lib.loup_last_error.argtypes = [ctypes.c_void_p]
    lib.loup_last_error.restype = ctypes.c_char_p
    lib.loup_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(LoupInfo)]
    lib.loup_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(LoupIntegrator), ctypes.c_int,
                             ctypes.POINTER(LoupMDStats)]
    lib.loup_export_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.POINTER(ctypes.c_size_t)]
    lib.loup_import_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.loup_plan_memory.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.POINTER(LoupMemoryPlan)]
    lib.loup_read_thermo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.loup_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.loup_create.restype = ctypes.c_void_p
    lib.loup_destroy.argtypes = [ctypes.c_void_p]
    lib.loup_destroy.restype = None
    lib.loup_set_system.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_int_p, _c_double_p, ctypes.c_double]
    lib.loup_evaluate.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, ctypes.c_int, _c_double_p, _c_double_p,
                                  _c_double_p]
    lib.loup_set_state.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, _c_double_p]
    lib.loup_set_fixed_atoms.argtypes = [ctypes.c_void_p, _c_int_p]
    lib.loup_set_fixed_atoms.restype = ctypes.c_int
    lib.loup_evaluate2.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, ctypes.c_int, _c_double_p, _c_double_p,
                                   _c_double_p, _c_double_p]
    lib.loup_run_nve.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.POINTER(LoupMDStats)]
    lib.loup_run_langevin.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                      ctypes.c_double, ctypes.c_ulonglong, ctypes.POINTER(LoupMDStats)]
    lib.loup_get_state.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, _c_double_p, _c_double_p]
    lib.loup_profile_force.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, _c_double_p]
    lib.loup_minimize.argtypes = [ctypes.c_void_p, ctypes.POINTER(LoupMinimizer), ctypes.c_int,
                                  ctypes.POINTER(LoupMinStats)]
    lib.loup_minimize.restype = ctypes.c_int
    lib.loup_get_step_displacement.argtypes = [ctypes.c_void_p, _c_double_p]
    lib.loup_get_step_displacement.restype = ctypes.c_int
    lib.loup_set_cell.argtypes = [ctypes.c_void_p, _c_double_p, ctypes.c_int]
    lib.loup_set_cell.restype = ctypes.c_int
    lib.loup_get_cell.argtypes = [ctypes.c_void_p, _c_double_p]
    lib.loup_get_cell.restype = ctypes.c_int
    lib.loup_set_reference_volume.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.loup_set_reference_volume.restype = ctypes.c_int
    lib.loup_debug_csvr_noise.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_int,
                                          ctypes.c_int, _c_double_p, _c_double_p]
    lib.loup_debug_csvr_noise.restype = ctypes.c_int
    lib.loup_compute_device.argtypes = [ctypes.c_void_p, ctypes.POINTER(LoupDeviceIO), _c_double_p, ctypes.c_void_p,
                                        _c_double_p, _c_double_p]
    lib.loup_compute_device.restype = ctypes.c_int
    lib.loup_cutoff.argtypes = [ctypes.c_void_p]
    lib.loup_cutoff.restype = ctypes.c_double
    lib.loup_species.argtypes = [ctypes.c_void_p, _c_int_p, ctypes.c_int]
    lib.loup_species.restype = ctypes.c_int
    lib.loup_set_evaluate_ahead.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.loup_set_evaluate_ahead.restype = ctypes.c_int
    lib.loup_get_charges.argtypes = [ctypes.c_void_p, _c_double_p]
    lib.loup_get_charges.restype = ctypes.c_int
    lib.loup_get_charges_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.loup_get_charges_device.restype = ctypes.c_int
    lib.loup_set_external_field.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, _c_double_p]
    lib.loup_set_external_field.restype = ctypes.c_int
    lib.loup_get_external_field_adjoint.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p]
    lib.loup_get_external_field_adjoint.restype = ctypes.c_int
    for name in ("loup_set_system", "loup_evaluate", "loup_set_state", "loup_run_nve", "loup_run_langevin",
                 "loup_get_state", "loup_profile_force", "loup_get_info", "loup_run", "loup_export_state",
                 "loup_import_state", "loup_plan_memory", "loup_read_thermo", "loup_evaluate2"):
        getattr(lib, name).restype = ctypes.c_int
    if hasattr(lib, "loup_gpu_backend"):
        lib.loup_gpu_backend.argtypes = []
        lib.loup_gpu_backend.restype = ctypes.c_char_p


def library_version() -> str:
    """``loup_version()`` of the loaded library: the release, ``+``, and 16 hex digits identifying the build."""
    return _load_lib().loup_version().decode("ascii")


def last_error(handle=None) -> str:
    """The library's message for the last failed call on ``handle``; without a handle, this thread's last failed
    create. Empty if that call succeeded."""
    text = _load_lib().loup_last_error(handle)
    return text.decode("utf-8", errors="replace") if text else ""


def _fail(call: str, handle=None):
    raise BackendError(last_error(handle) or f"{call}: failed without a message", call=call)


def _array(x, shape: tuple, name: str) -> np.ndarray:
    """``x`` as a C-contiguous float64 array of exactly ``shape``. The library reads and writes by the atom count
    it holds, so a wrong shape here would be an out-of-bounds access there: refuse it instead."""
    a = np.ascontiguousarray(x, dtype=np.float64)
    if a.shape != shape:
        raise InputError(f"{name} has shape {a.shape}, expected {shape}")
    return a


def _ptr(a):
    return a.ctypes.data_as(_c_double_p) if a is not None else None


class LoupEngine:
    """One engine handle: a bundle on one GPU, then a system, then single points or MD."""

    def __init__(self, loup_path: str | Path, device_id: int = 0):
        from . import cache, kernels

        self._lib = _load_lib()
        cache.engine_plan_environment()                       # GEMM plan files under $LOUPMD_CACHE when it is set
        self._n = 0
        self.dispersion = None      # the resolved Dispersion record set_dispersion installed
        os.environ[kernels.PLUGIN_PATH_VARIABLE] = kernels.plugin_search_path()   # where the engine finds plugins
        if os.environ.get("LOUP_POLAR_KSPACE") != "direct":
            # After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 5-6 and Sec. II.A: MACE-POLAR-1's
            # k-space on a cuFFT/hipFFT mesh (ERSTREAM_IDEAS.md items 1-2) is constructed inside loup_create for both
            # LOUP_POLAR_KSPACE=mesh and the default auto mode. Preload cuFFT/hipFFT with RTLD_GLOBAL before
            # loup_create so wheel-installed nvidia-cufft is visible to dlopen; returns False silently if absent.
            ensure_cufft()
        self._h = self._lib.loup_create(os.fsencode(str(loup_path)), int(device_id))
        if not self._h:
            _fail("loup_create")

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.loup_destroy(self._h)
            self._h = None

    def last_error(self) -> str:
        return last_error(self._h)

    def info(self) -> EngineInfo:
        raw = LoupInfo()
        self._check(self._lib.loup_get_info(self._h, ctypes.byref(raw)), "loup_get_info")
        return EngineInfo(
            abi=raw.abi, compute_capability=raw.compute_capability, n_layers=raw.n_layers,
            has_long_range=bool(raw.has_long_range), specialised=bool(raw.specialised), n_species=raw.n_species,
            r_max=raw.r_max, gpu_name=raw.gpu_name.decode("utf-8", errors="replace"),
            kernel_signature=raw.kernel_signature.decode("ascii", errors="replace"))

    def _check(self, rc: int, call: str):
        if rc != 0:
            _fail(call, self._h)

    def set_system(self, atomic_numbers, masses_amu=None, skin: float = 0.5):
        z = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
        if z.ndim != 1:
            raise InputError(f"atomic_numbers has shape {z.shape}, expected (n_atoms,)")
        n = int(z.shape[0])
        m = _array(masses_amu, (n,), "masses_amu") if masses_amu is not None else np.ones(n, dtype=np.float64)
        self._check(self._lib.loup_set_system(self._h, n, z.ctypes.data_as(_c_int_p), _ptr(m), float(skin)),
                    "loup_set_system")
        self._n = n  # only now: a rejected call keeps the previous system, and later calls size their arrays by it

    def evaluate(self, positions, cell, compute_stress: bool = True):
        pos = _array(positions, (self._n, 3), "positions")
        cel = _array(cell, (3, 3), "cell")
        energy = ctypes.c_double()
        forces = np.empty((self._n, 3), dtype=np.float64)
        stress = np.empty((3, 3), dtype=np.float64) if compute_stress else None
        self._check(self._lib.loup_evaluate(self._h, _ptr(pos), _ptr(cel), 1 if compute_stress else 0,
                                            ctypes.byref(energy), _ptr(forces), _ptr(stress)), "loup_evaluate")
        return float(energy.value), forces, stress

    def set_evaluate_ahead(self, on: bool = True) -> None:
        """Queue each next ``evaluate`` call's force pass ahead of the call (``loup_set_evaluate_ahead``). Only for a
        process whose sole GPU work between ``evaluate`` calls is this engine's: with it on, other GPU work in
        between (another engine being set up, PyTorch, a device-wide synchronisation) can wait forever."""
        self._check(self._lib.loup_set_evaluate_ahead(self._h, 1 if on else 0), "loup_set_evaluate_ahead")

    def cutoff(self) -> float:
        """The model's cutoff radius in A."""
        return float(self._lib.loup_cutoff(self._h))

    def species(self) -> list:
        """The atomic numbers of the bundle's species."""
        zs = (ctypes.c_int * 128)()
        n = self._lib.loup_species(self._h, zs, 128)
        return [int(zs[i]) for i in range(min(n, 128))]

    def compute_device(self, positions_ptr: int, cell, forces_ptr: int = 0, ids_ptr: int = 0, pos_strides=(3, 1),
                       f_strides=(3, 1), stream: int = 0, energy: bool = True, virial: bool = False):
        """One force evaluation on arrays that live on the GPU (``loup_compute_device``; the call of the LAMMPS
        Kokkos pair style).

        ``positions_ptr`` / ``forces_ptr`` / ``ids_ptr`` are device addresses (e.g. ``tensor.data_ptr()`` of CUDA
        float64 / int32 tensors of this engine's device); the strides are (row, component) in elements. Forces are
        added to the caller's array. ``stream`` is a ``cudaStream_t`` as an integer (0: the default stream).
        Returns (energy in eV or None, virial [xx, yy, zz, xy, xz, yz] in eV or None); without ``energy`` and
        ``virial`` the call returns before the forces are there, and work queued on ``stream`` afterwards waits
        for them."""
        cel = _array(cell, (3, 3), "cell")
        io = LoupDeviceIO(self._n, positions_ptr, pos_strides[0], pos_strides[1], ids_ptr or None,
                          forces_ptr or None, f_strides[0], f_strides[1], None,
                          (LOUP_IO_ENERGY if energy else 0) | (LOUP_IO_VIRIAL if virial else 0))
        e = ctypes.c_double()
        v = (ctypes.c_double * 6)()
        self._check(self._lib.loup_compute_device(self._h, ctypes.byref(io), _ptr(cel), stream or None,
                                                  ctypes.byref(e), v), "loup_compute_device")
        return (float(e.value) if energy else None), (np.array(v[:]) if virial else None)

    def evaluate_tiled(self, atomic_numbers, positions, cell, receivers: int, skin: float = 0.5,
                       compute_stress: bool = True, out_forces=None):
        """``loup_evaluate_tiled``: energy, forces and stress of a periodic system evaluated tile by tile (plan
        task S5-T03): at most ``receivers`` local atoms per tile, 0 for the cap of the memory plan. Returns
        ``(energy, forces, stress, tiles)``; stress is ``None`` without ``compute_stress`` (the sweeps then skip the
        virial). The handle then holds the last tile's domain: call ``set_system`` before other calls. A library
        older than the public name has the same call as ``loup_debug_evaluate_tiled``."""
        lib = self._lib
        n = len(atomic_numbers)
        name = "loup_evaluate_tiled" if hasattr(lib, "loup_evaluate_tiled") else "loup_debug_evaluate_tiled"
        call = getattr(lib, name)
        call.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_int_p, _c_double_p, _c_double_p, ctypes.c_int,
                         ctypes.c_double, _c_double_p, _c_double_p, _c_double_p, ctypes.POINTER(ctypes.c_longlong)]
        z = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
        pos = _array(positions, (n, 3), "positions")
        cel = _array(cell, (3, 3), "cell")
        energy, tiles = ctypes.c_double(), ctypes.c_longlong()
        if (out_forces is not None and isinstance(out_forces, np.ndarray)
                and out_forces.shape == (n, 3) and out_forces.dtype == np.float64
                and out_forces.flags["C_CONTIGUOUS"]):
            forces = out_forces
        else:
            forces = np.empty((n, 3), dtype=np.float64)
        stress = np.empty((3, 3), dtype=np.float64) if compute_stress else None
        self._check(call(self._h, n, z.ctypes.data_as(_c_int_p), _ptr(pos), _ptr(cel), int(receivers), float(skin),
                         ctypes.byref(energy), _ptr(forces), _ptr(stress), ctypes.byref(tiles)), name)
        return float(energy.value), forces, stress, int(tiles.value)

    def has_host_integrator(self) -> bool:
        return hasattr(self._lib, "loup_host_langevin_half1")

    def host_langevin_half1(self, x, v, f, m, fixed, dt, c1, c2, c3_fac, c5_fac, fr, kbt2fr,
                            fix_com, total_mass, seed, noise_step):
        fn = self._lib.loup_host_langevin_half1
        fn.argtypes = [ctypes.c_longlong, _c_double_p, _c_double_p, _c_double_p, _c_double_p,
                       ctypes.POINTER(ctypes.c_ubyte), ctypes.c_double, ctypes.c_double, ctypes.c_double,
                       ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                       ctypes.c_double, ctypes.c_longlong, ctypes.c_longlong, _c_double_p, _c_double_p]
        fn.restype = ctypes.c_int
        fx_p = (np.ascontiguousarray(fixed, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
                if fixed is not None else ctypes.POINTER(ctypes.c_ubyte)())
        com_rv = np.zeros(3, dtype=np.float64)
        max_disp = ctypes.c_double(0.0)
        rc = fn(len(m), _ptr(x), _ptr(v), _ptr(f), _ptr(m), fx_p,
                float(dt), float(c1), float(c2), float(c3_fac), float(c5_fac), float(fr), float(kbt2fr),
                1 if fix_com else 0, float(total_mass), int(seed), int(noise_step),
                _ptr(com_rv), ctypes.byref(max_disp))
        if rc != 0:
            raise BackendError("loup_host_langevin_half1 failed", call="loup_host_langevin_half1")
        return com_rv, float(max_disp.value)

    def host_langevin_half2(self, v, f, m, fixed, c1, c2, c3_fac, c5_fac, fr, kbt2fr,
                            fix_com, total_mass, com_rv, seed, noise_step, need_ekin=True):
        fn = self._lib.loup_host_langevin_half2
        fn.argtypes = [ctypes.c_longlong, _c_double_p, _c_double_p, _c_double_p,
                       ctypes.POINTER(ctypes.c_ubyte), ctypes.c_double, ctypes.c_double, ctypes.c_double,
                       ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
                       _c_double_p, ctypes.c_longlong, ctypes.c_longlong, _c_double_p]
        fn.restype = ctypes.c_int
        fx_p = (np.ascontiguousarray(fixed, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
                if fixed is not None else ctypes.POINTER(ctypes.c_ubyte)())
        ekin = ctypes.c_double(0.0)
        rc = fn(len(m), _ptr(v), _ptr(f), _ptr(m), fx_p,
                float(c1), float(c2), float(c3_fac), float(c5_fac), float(fr), float(kbt2fr),
                1 if fix_com else 0, float(total_mass), _ptr(com_rv), int(seed), int(noise_step),
                ctypes.byref(ekin) if need_ekin else _c_double_p())
        if rc != 0:
            raise BackendError("loup_host_langevin_half2 failed", call="loup_host_langevin_half2")
        return float(ekin.value)

    def host_verlet_half1(self, x, v, f, m, fixed, dt):
        fn = self._lib.loup_host_verlet_half1
        fn.argtypes = [ctypes.c_longlong, _c_double_p, _c_double_p, _c_double_p, _c_double_p,
                       ctypes.POINTER(ctypes.c_ubyte), ctypes.c_double, _c_double_p]
        fn.restype = ctypes.c_int
        fx_p = (np.ascontiguousarray(fixed, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
                if fixed is not None else ctypes.POINTER(ctypes.c_ubyte)())
        max_disp = ctypes.c_double(0.0)
        rc = fn(len(m), _ptr(x), _ptr(v), _ptr(f), _ptr(m), fx_p, float(dt), ctypes.byref(max_disp))
        if rc != 0:
            raise BackendError("loup_host_verlet_half1 failed", call="loup_host_verlet_half1")
        return float(max_disp.value)

    def host_verlet_half2(self, v, f, m, fixed, dt, need_ekin=True):
        fn = self._lib.loup_host_verlet_half2
        fn.argtypes = [ctypes.c_longlong, _c_double_p, _c_double_p, _c_double_p,
                       ctypes.POINTER(ctypes.c_ubyte), ctypes.c_double, _c_double_p]
        fn.restype = ctypes.c_int
        fx_p = (np.ascontiguousarray(fixed, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
                if fixed is not None else ctypes.POINTER(ctypes.c_ubyte)())
        ekin = ctypes.c_double(0.0)
        rc = fn(len(m), _ptr(v), _ptr(f), _ptr(m), fx_p, float(dt),
                ctypes.byref(ekin) if need_ekin else _c_double_p())
        if rc != 0:
            raise BackendError("loup_host_verlet_half2 failed", call="loup_host_verlet_half2")
        return float(ekin.value)

    def born_charges(self, positions, cell, atomic_numbers=None, receivers: int | None = None, skin: float = 0.5,
                     atoms=None, frame: str = "given", asr: str = "none"):
        """Born effective charges of a long-range model (MACE-POLAR-1): ``loup_born_charges`` on the system of
        ``set_system``, or with ``receivers`` (0: the memory plan's cap) ``loup_born_charges_tiled`` in tiled calls on
        ``atomic_numbers``. After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 7 (ERSTREAM_IDEAS.md item
        3): ``Z[i, a, b] = d mu_a / d r_ib`` with ``mu = sum_j (q_j d_j + p_j)`` from the model's final charges and
        atomic dipoles, every dependence differentiated, no scale fitted.

        ``frame="given"`` (default): ``d_j`` is the position as passed, so ``Z`` is the derivative of MACE's
        ``dipole`` output: seven force passes in all, the sum rule exact. A single atom's ``Z`` depends on which
        images the positions name (a charge one cell length from its neighbour counts at that distance), but the sum
        over a sublattice of a crystal, divided by the number of cells, is the zone-centre Born charge that DFPT
        reports, independent of the images wherever every site is centrosymmetric (rock salt, cubic perovskites).
        ``frame="atom"``: ``d_j`` is the minimum image of ``r_j - r_i``, atom i's own frame, so no image choice enters
        (an isolated atom's displacement); three force passes per atom, ``atoms`` (indices) limits them to some.
        POLAR-1's charge equilibration answers a single atom's move across the whole cell, so this frame does not
        converge with the cell size (POLAR-1-S NaCl: Na 0.62, 0.57, 0.34 e at 64, 216, 512 atoms) and its sum rule is
        off by 0.05-0.14 e per atom; ``asr="simple"`` spreads that deviation evenly over the atoms (every atom formed:
        ``atoms`` must be None), as phonon codes do with DFPT charges.

        Returns ``(Z [m, 3, 3] in e, charges [n, 4] (q, p_x, p_y, p_z), dipole [3] in e A, asr_deviation)``, the last
        ``sum_i Z_i - Q I`` [3, 3] before any correction, or None when ``atoms`` picks a subset. A seeded pass whose
        adjoints leave binary16's range drops the engine's two-half FP16 GEMMs, as a non-finite evaluation does. Not
        part of the MD loop."""
        lib = self._lib
        frames = {"atom": 0, "given": 1}
        if frame not in frames:
            raise InputError(f"frame must be 'atom' or 'given', got {frame!r}")
        if asr not in ("none", "simple"):
            raise InputError(f"asr must be 'none' or 'simple', got {asr!r}")
        if asr != "none" and atoms is not None:
            raise InputError("asr='simple' needs every atom's Z (atoms=None)")
        cel = _array(cell, (3, 3), "cell")
        if receivers is None:
            n = self._n
        else:
            if atomic_numbers is None:
                raise InputError("born_charges with receivers needs atomic_numbers (the tiled call's system)")
            z = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
            n = int(z.shape[0])
        pos = _array(positions, (n, 3), "positions")
        if atoms is None:
            sel, m, sel_p = None, n, None
        else:
            sel = np.ascontiguousarray(np.atleast_1d(atoms), dtype=np.int32)
            if sel.ndim != 1 or sel.size == 0 or sel.min() < 0 or sel.max() >= n:
                raise InputError(f"atoms must be indices in [0, {n})")
            m, sel_p = int(sel.size), sel.ctypes.data_as(_c_int_p)
        z_out, q_out, mu = np.empty((m, 3, 3)), np.empty((n, 4)), np.empty(3)
        if receivers is None:
            lib.loup_born_charges.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, ctypes.c_int, ctypes.c_int,
                                              _c_int_p, _c_double_p, _c_double_p, _c_double_p]
            self._check(lib.loup_born_charges(self._h, _ptr(pos), _ptr(cel), frames[frame], m if sel is not None else 0,
                                              sel_p, _ptr(z_out), _ptr(q_out), _ptr(mu)), "loup_born_charges")
        else:
            lib.loup_born_charges_tiled.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_int_p, _c_double_p, _c_double_p,
                                                    ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                                                    _c_int_p, _c_double_p, _c_double_p, _c_double_p]
            self._check(lib.loup_born_charges_tiled(self._h, n, z.ctypes.data_as(_c_int_p), _ptr(pos), _ptr(cel),
                                                    int(receivers), float(skin), frames[frame],
                                                    m if sel is not None else 0, sel_p, _ptr(z_out), _ptr(q_out),
                                                    _ptr(mu)), "loup_born_charges_tiled")
        dev = None
        if sel is None:
            dev = z_out.sum(axis=0) - q_out[:, 0].sum() * np.eye(3)
            if asr == "simple":
                z_out -= dev / n
        return z_out, q_out, mu, dev

    def charge_gradients(self, positions, cell, seeds, atomic_numbers=None, receivers: int | None = None,
                         skin: float = 0.5):
        """``loup_charge_gradients`` (``_tiled`` with ``receivers``): for seeds ``[k, n, 4]`` (weights of q, p_x, p_y,
        p_z per atom) the gradients ``[k, n, 3]`` of each weighted sum of the final charges and atomic dipoles, with
        the weights held fixed, and the charges ``[n, 4]``. ERSTREAM_IDEAS.md item 3."""
        lib = self._lib
        cel = _array(cell, (3, 3), "cell")
        if receivers is None:
            n = self._n
        else:
            if atomic_numbers is None:
                raise InputError("charge_gradients with receivers needs atomic_numbers")
            z = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
            n = int(z.shape[0])
        pos = _array(positions, (n, 3), "positions")
        s = np.ascontiguousarray(seeds, dtype=np.float64).reshape(-1, n, 4)
        k = s.shape[0]
        grads, q = np.empty((k, n, 3)), np.empty((n, 4))
        if receivers is None:
            lib.loup_charge_gradients.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, ctypes.c_int,
                                                  _c_double_p, _c_double_p, _c_double_p]
            self._check(lib.loup_charge_gradients(self._h, _ptr(pos), _ptr(cel), k, _ptr(s), _ptr(grads), _ptr(q)),
                        "loup_charge_gradients")
        else:
            lib.loup_charge_gradients_tiled.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_int_p, _c_double_p,
                                                        _c_double_p, ctypes.c_int, ctypes.c_double, ctypes.c_int,
                                                        _c_double_p, _c_double_p, _c_double_p]
            self._check(lib.loup_charge_gradients_tiled(self._h, n, z.ctypes.data_as(_c_int_p), _ptr(pos), _ptr(cel),
                                                        int(receivers), float(skin), k, _ptr(s), _ptr(grads),
                                                        _ptr(q)), "loup_charge_gradients_tiled")
        return grads, q

    def get_charges(self) -> np.ndarray:
        """Zero-extra-pass readout of the final atomic multipoles ``[n_atoms, 4]`` as ``(q, p_x, p_y, p_z)``
        in ``e`` and ``e A`` (caller atom order) resident on the GPU after any ``evaluate``, ``run`` or
        ``compute_device`` on a MACE-POLAR-1 model (Batatia et al. 2026, arXiv:2602.19411)."""
        out = np.empty((self._n, 4), dtype=np.float64)
        self._check(self._lib.loup_get_charges(self._h, _ptr(out)), "loup_get_charges")
        return out

    def get_charges_device(self, out_ptr: int, stream: int = 0) -> None:
        """Async device-resident readout of the final atomic multipoles ``[n_atoms, 4]`` as ``(q, p_x, p_y, p_z)``
        (float64, caller atom order) into device buffer ``out_ptr`` on CUDA ``stream``."""
        self._check(self._lib.loup_get_charges_device(self._h, ctypes.c_void_p(int(out_ptr)), stream or None),
                    "loup_get_charges_device")

    def set_external_field(self, phi_ext, grad_phi_ext=None, hess_phi_ext=None) -> None:
        """Set an inhomogeneous external electrostatic potential and field for MACE-POLAR-1 (Batatia et al. 2026,
        arXiv:2602.19411), in caller atom order, Cartesian ``(x, y, z)``, units ``(V, V/A, V/A^2)``:

        - ``phi_ext``: ``[n_atoms, 2]`` Gaussian-smeared external potential for the two probe widths ``sigma_f``;
          passing ``None`` clears the external field and restores the zero-overhead default path.
        - ``grad_phi_ext``: ``[n_atoms, 2, 3]`` gradient ``nabla phi_ext = -E_ext``.
        - ``hess_phi_ext``: optional ``[n_atoms, 2, 6]`` symmetric Hessian ``(xx, xy, xz, yy, yz, zz)`` for exact
          conservative nuclear forces.
        """
        if phi_ext is None:
            self.clear_external_field()
            return
        if grad_phi_ext is None:
            raise InputError("grad_phi_ext must be provided when phi_ext is set")
        phi = _array(phi_ext, (self._n, 2), "phi_ext")
        grad = _array(grad_phi_ext, (self._n, 2, 3), "grad_phi_ext")
        hess = _array(hess_phi_ext, (self._n, 2, 6), "hess_phi_ext") if hess_phi_ext is not None else None
        self._check(self._lib.loup_set_external_field(self._h, _ptr(phi), _ptr(grad), _ptr(hess)),
                    "loup_set_external_field")

    def clear_external_field(self) -> None:
        """Clear any active external electrostatic field and restore the zero-overhead default MACE-POLAR-1 path."""
        self._check(self._lib.loup_set_external_field(self._h, None, None, None), "loup_set_external_field")

    def get_external_field_adjoint(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact total energy derivatives ``(dE/dphi_ext [n_atoms, 2], dE/dgrad_phi_ext [n_atoms, 2, 3])`` in ``e``
        and ``e A`` (caller atom order, Cartesian ``x, y, z``) from the last MACE-POLAR-1 evaluation with an external
        field active, including both direct multipole-field coupling and the non-variational neural feature adjoint."""
        dphi = np.empty((self._n, 2), dtype=np.float64)
        dgrad = np.empty((self._n, 2, 3), dtype=np.float64)
        self._check(self._lib.loup_get_external_field_adjoint(self._h, _ptr(dphi), _ptr(dgrad)),
                    "loup_get_external_field_adjoint")
        return dphi, dgrad

    def has_tiled_md(self) -> bool:
        """Whether the library has the tiled MD loop on the device (``loup_tiled_run``, PLAN.md O31)."""
        return hasattr(self._lib, "loup_tiled_run")

    def tiled_set_state(self, atomic_numbers, masses_amu, positions, velocities, cell, fixed=None, receivers: int = 0,
                        skin: float = 0.5, noise_step: int = 0, int_state=None, int_state_kind: int = -1):
        """``loup_tiled_set_state``: the tiled trajectory's system and state on the device (velocities in A per
        ASE time unit). ``int_state`` (64 doubles) restores an integrator's state block. With ``positions`` and
        ``velocities`` both ``None`` the device state stays and only its thermo step count starts anew."""
        lib = self._lib
        lib.loup_tiled_set_state.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_int_p, _c_double_p, _c_double_p,
                                             _c_double_p, _c_double_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                                             ctypes.c_ulonglong, _c_double_p, ctypes.c_int]
        z = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
        n = int(z.shape[0])
        m = _array(masses_amu, (n,), "masses_amu")
        pos = _array(positions, (n, 3), "positions") if positions is not None else None
        vel = _array(velocities, (n, 3), "velocities") if velocities is not None else None
        cel = _array(cell, (3, 3), "cell")
        fx = None
        if fixed is not None:
            fx = np.ascontiguousarray(np.asarray(fixed, dtype=bool), dtype=np.uint8)
            if fx.shape != (n,):
                raise InputError(f"fixed has shape {fx.shape}, expected ({n},)")
        ist = _array(int_state, (TILED_STATE_SLOTS,), "int_state") if int_state is not None else None
        self._check(lib.loup_tiled_set_state(self._h, n, z.ctypes.data_as(_c_int_p), _ptr(m), _ptr(pos), _ptr(vel),
                                             _ptr(cel), fx.ctypes.data if fx is not None else None, int(receivers),
                                             float(skin), int(noise_step), _ptr(ist), int(int_state_kind)),
                    "loup_tiled_set_state")
        self._tiled_n = n

    def tiled_run(self, n_steps: int, it: LoupIntegrator, max_rows: int = 0):
        """``loup_tiled_run``: ``n_steps`` steps on the device. Returns ``(stats, rows, max_step_A)``, rows a
        ``THERMO_DTYPE`` array (empty unless ``it.thermo_every`` and ``max_rows`` are set), max_step_A the longest
        step an atom took."""
        lib = self._lib
        lib.loup_tiled_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(LoupIntegrator), ctypes.c_int,
                                       ctypes.POINTER(LoupMDStats), ctypes.c_void_p, ctypes.c_int,
                                       ctypes.POINTER(ctypes.c_int), _c_double_p]
        st = LoupMDStats()
        rows = np.zeros(max(int(max_rows), 0), dtype=THERMO_DTYPE)
        n, step = ctypes.c_int(), ctypes.c_double()
        self._check(lib.loup_tiled_run(self._h, ctypes.byref(it), int(n_steps), ctypes.byref(st),
                                       rows.ctypes.data if len(rows) else None, len(rows), ctypes.byref(n),
                                       ctypes.byref(step)), "loup_tiled_run")
        return st, rows[: n.value], float(step.value)

    def tiled_get_state(self):
        """``loup_tiled_get_state``: ``(positions, velocities, forces, energy, noise_step, int_state,
        int_state_kind)``."""
        lib = self._lib
        lib.loup_tiled_get_state.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, _c_double_p, _c_double_p,
                                             ctypes.POINTER(ctypes.c_ulonglong), _c_double_p,
                                             ctypes.POINTER(ctypes.c_int)]
        n = self._tiled_n
        pos, vel, frc = (np.empty((n, 3), dtype=np.float64) for _ in range(3))
        ist = np.empty(TILED_STATE_SLOTS, dtype=np.float64)
        en, step, kind = ctypes.c_double(), ctypes.c_ulonglong(), ctypes.c_int()
        self._check(lib.loup_tiled_get_state(self._h, _ptr(pos), _ptr(vel), _ptr(frc), ctypes.byref(en),
                                             ctypes.byref(step), _ptr(ist), ctypes.byref(kind)),
                    "loup_tiled_get_state")
        return pos, vel, frc, float(en.value), int(step.value), ist, int(kind.value)

    def has_tiled_barostats(self) -> bool:
        """Whether the library's tiled MD runs the barostats (``loup_tiled_get_cell``, LAMMPS_TILED_PLAN.md LT6
        (a)): older libraries keep the cell fixed in tiled mode."""
        return hasattr(self._lib, "loup_tiled_get_cell")

    def tiled_get_cell(self) -> np.ndarray:
        """``loup_tiled_get_cell``: the tiled MD's cell (rows), as a barostat left it."""
        lib = self._lib
        lib.loup_tiled_get_cell.argtypes = [ctypes.c_void_p, _c_double_p]
        out = np.empty((3, 3), dtype=np.float64)
        self._check(lib.loup_tiled_get_cell(self._h, _ptr(out)), "loup_tiled_get_cell")
        return out

    def set_execution(self, mode: int, receivers: int = 0, memory_fraction: float = 0.9):
        """``loup_set_execution``: the mode (``LOUP_EXEC_*``), a receiver cap (0: from the memory plan) and the
        fraction of free device memory the plan may use."""
        lib = self._lib
        lib.loup_set_execution.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double]
        self._check(lib.loup_set_execution(self._h, int(mode), int(receivers), float(memory_fraction)),
                    "loup_set_execution")

    def plan_execution(self, atomic_numbers, positions, cell, skin: float = 0.5) -> MemoryPlan:
        """``loup_plan_execution``: whole or tiled, and the receiver cap, for this system under the handle's
        execution settings. A probe tile measures the workspace; the handle then holds it (call ``set_system``
        before other calls)."""
        lib = self._lib
        lib.loup_plan_execution.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_int_p, _c_double_p, _c_double_p,
                                            ctypes.c_double, ctypes.POINTER(LoupMemoryPlan)]
        n = len(atomic_numbers)
        z = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
        pos = _array(positions, (n, 3), "positions")
        cel = _array(cell, (3, 3), "cell")
        raw = LoupMemoryPlan()
        self._check(lib.loup_plan_execution(self._h, n, z.ctypes.data_as(_c_int_p), _ptr(pos), _ptr(cel),
                                            float(skin), ctypes.byref(raw)), "loup_plan_execution")
        return MemoryPlan(raw.whole_bytes, raw.tiled_global_bytes, raw.tile_workspace_bytes, raw.free_bytes,
                          raw.receivers, raw.mode, bool(raw.host_lists), raw.host_bytes,
                          bool(raw.host_state))

    def last_execution(self) -> Execution:
        """``loup_get_execution``: the cap, tiles and device memory of the last tiled call."""
        lib = self._lib
        lib.loup_get_execution.argtypes = [ctypes.c_void_p, ctypes.POINTER(LoupExecution)]
        raw = LoupExecution()
        self._check(lib.loup_get_execution(self._h, ctypes.byref(raw)), "loup_get_execution")
        return Execution(raw.mode, raw.receivers, raw.tiles, raw.budget_bytes, raw.peak_bytes, bool(raw.lists_kept),
                         raw.list_builds, bool(raw.host_lists), bool(raw.host_state))

    def evaluate_energy(self, positions, cell) -> float:
        """The energy alone, from a pass without gradients (``LOUP_EVAL_ENERGY_ONLY``). The forces on the device
        are not those of these positions afterwards."""
        pos = _array(positions, (self._n, 3), "positions")
        cel = _array(cell, (3, 3), "cell")
        energy = ctypes.c_double()
        self._check(self._lib.loup_evaluate2(self._h, _ptr(pos), _ptr(cel), LOUP_EVAL_ENERGY_ONLY,
                                             ctypes.byref(energy), None, None, None), "loup_evaluate2")
        return float(energy.value)

    def evaluate_per_atom(self, positions, cell, compute_stress: bool = False):
        """Energy, forces, stress (or ``None``) and the per-atom energies [n] (``LOUP_EVAL_PER_ATOM``): each atom's
        MACE node energy plus its E0. The energy is their sum (an energy-only pass; it differs from ``evaluate``'s
        in float32 rounding), forces and stress are ``evaluate``'s. Generic kernels and short-range models only. The
        forces on the device are not those of these positions afterwards."""
        pos = _array(positions, (self._n, 3), "positions")
        cel = _array(cell, (3, 3), "cell")
        energy = ctypes.c_double()
        forces = np.zeros((self._n, 3))
        stress = np.zeros((3, 3)) if compute_stress else None
        atom = np.zeros(self._n)
        flags = LOUP_EVAL_PER_ATOM | (LOUP_EVAL_STRESS if compute_stress else 0)
        self._check(self._lib.loup_evaluate2(self._h, _ptr(pos), _ptr(cel), flags, ctypes.byref(energy),
                                             _ptr(forces), _ptr(stress), _ptr(atom)), "loup_evaluate2")
        return float(energy.value), forces, stress, atom

    def _feature_calls(self):
        """The library with the two calls of the per-atom node features bound; bound here, at first use, so that a
        library built before them still loads for everything else."""
        lib = self._lib
        if not (hasattr(lib, "loup_feature_width") and hasattr(lib, "loup_evaluate_features")):
            raise BackendError("this libloupmd has no per-atom node features (loup_evaluate_features)",
                               why="the library was built from an older source tree than the Python package",
                               next_step="Rebuild the library from this source tree (`make`), or unset LOUP_LIB.")
        lib.loup_feature_width.argtypes = [ctypes.c_void_p, _c_int_p, ctypes.c_int]
        lib.loup_feature_width.restype = ctypes.c_int
        lib.loup_evaluate_features.argtypes = [ctypes.c_void_p, _c_double_p, _c_double_p, _c_double_p]
        lib.loup_evaluate_features.restype = ctypes.c_int
        return lib

    def feature_widths(self) -> list[int]:
        """Each layer's count of per-atom node features (``loup_feature_width``): the scalar channels of its output
        node features, in the order :meth:`evaluate_features` concatenates them. Refused (``BackendError``) for the
        ILMLIP students and long-range models."""
        lib = self._feature_calls()
        n_layers = max(1, int(self.info().n_layers))
        widths = (ctypes.c_int * n_layers)()
        total = int(lib.loup_feature_width(self._h, widths, n_layers))
        if total < 0:
            _fail("loup_feature_width", self._h)
        out = [int(w) for w in widths]
        if sum(out) != total:
            raise BackendError(f"loup_feature_width: the layers' widths {out} do not add up to {total}",
                               call="loup_feature_width")
        return out

    def evaluate_features(self, positions, cell) -> np.ndarray:
        """Per-atom node features [n_atoms, width] (``loup_evaluate_features``): every layer's invariant (l = 0)
        node features, layer 0's first, as mace-torch's ``MACECalculator.get_descriptors(atoms,
        invariants_only=True)``. One extra energy-only pass; the forces on the device are not those of these
        positions afterwards."""
        lib = self._feature_calls()
        pos = _array(positions, (self._n, 3), "positions")
        cel = _array(cell, (3, 3), "cell")
        width = int(lib.loup_feature_width(self._h, None, 0))
        if width < 0:
            _fail("loup_feature_width", self._h)
        out = np.zeros((self._n, width))
        self._check(lib.loup_evaluate_features(self._h, _ptr(pos), _ptr(cel), _ptr(out)), "loup_evaluate_features")
        return out

    def set_state(self, positions, velocities, cell):
        pos = _array(positions, (self._n, 3), "positions")
        vel = _array(velocities, (self._n, 3), "velocities") if velocities is not None else None
        cel = _array(cell, (3, 3), "cell")
        self._check(self._lib.loup_set_state(self._h, _ptr(pos), _ptr(vel), _ptr(cel)), "loup_set_state")

    def set_fixed_atoms(self, fixed=None):
        """Hold atoms in place (ASE's ``FixAtoms``): ``fixed`` is a mask of length ``n_atoms`` or ``None`` to free
        all. Fixed atoms keep their positions, have zero velocity and get no thermostat noise; the temperatures the
        engine reports count ``3 (N - n_fixed)`` degrees of freedom."""
        if fixed is None:
            self._check(self._lib.loup_set_fixed_atoms(self._h, None), "loup_set_fixed_atoms")
            return
        mask = np.ascontiguousarray(np.asarray(fixed, dtype=bool), dtype=np.int32)
        if mask.shape != (self._n,):
            raise InputError(f"fixed has shape {mask.shape}, expected ({self._n},)")
        self._check(self._lib.loup_set_fixed_atoms(self._h, mask.ctypes.data_as(_c_int_p)), "loup_set_fixed_atoms")

    def set_dispersion(self, record=None):
        """Add the D3 pair term of a resolved :class:`loupmd.dispersion.Dispersion` to every force evaluation, MD
        step and energy-only call of this engine (``None`` removes it). Needs a periodic cell. A library built
        before PLAN.md task S6-D04 is refused."""
        from . import _d3

        if not hasattr(self._lib, "loup_set_dispersion"):
            raise BackendError("the library has no dispersion term", why="it was built before PLAN.md task S6-D04",
                               next_step="Rebuild the library from this source tree (`make`).")
        self._lib.loup_set_dispersion.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self._lib.loup_set_dispersion.restype = ctypes.c_int
        if record is None:
            self._check(self._lib.loup_set_dispersion(self._h, None, None), "loup_set_dispersion")
            self.dispersion = None
            return
        settings = _d3.settings(record)
        t = _d3.tables()
        tables = _d3.LoupD3Tables(t["nref"].ctypes.data_as(_c_int_p), *(t[k].ctypes.data_as(_c_double_p) for k in
                                                                         ("cnref", "rcov", "r2r4", "c6ref", "r0ab")))
        self._check(self._lib.loup_set_dispersion(self._h, ctypes.byref(settings), ctypes.byref(tables)),
                    "loup_set_dispersion")
        self.dispersion = record

    def run(self, n_steps: int, it: LoupIntegrator) -> LoupMDStats:
        """``n_steps`` steps of the integrator ``it`` (see ``integrator``)."""
        st = LoupMDStats()
        self._check(self._lib.loup_run(self._h, ctypes.byref(it), int(n_steps), ctypes.byref(st)), "loup_run")
        return st

    def run_nve(self, n_steps: int, dt_fs: float = 1.0) -> LoupMDStats:
        st = LoupMDStats()
        self._check(self._lib.loup_run_nve(self._h, int(n_steps), float(dt_fs), ctypes.byref(st)), "loup_run_nve")
        return st

    def run_langevin(self, n_steps: int, dt_fs: float = 1.0, temp_k: float = 300.0,
                     friction_per_fs: float = 0.01, seed: int = 1) -> LoupMDStats:
        st = LoupMDStats()
        self._check(self._lib.loup_run_langevin(self._h, int(n_steps), float(dt_fs), float(temp_k),
                                                float(friction_per_fs), int(seed), ctypes.byref(st)),
                    "loup_run_langevin")
        return st

    def get_state(self):
        pos = np.empty((self._n, 3), dtype=np.float64)
        vel = np.empty((self._n, 3), dtype=np.float64)
        frc = np.empty((self._n, 3), dtype=np.float64)
        en = ctypes.c_double()
        self._check(self._lib.loup_get_state(self._h, _ptr(pos), _ptr(vel), _ptr(frc), ctypes.byref(en)),
                    "loup_get_state")
        return pos, vel, frc, float(en.value)

    def debug_csvr_noise(self, seed: int, first_step: int, n_steps: int, ndof: int):
        """Testing only: the standard normal and the chi-square variate (``ndof - 1`` degrees of freedom) CSVR
        draws in each of ``n_steps`` steps from ``first_step`` on, as two arrays."""
        normal = np.empty(int(n_steps), dtype=np.float64)
        chi2 = np.empty(int(n_steps), dtype=np.float64)
        self._check(self._lib.loup_debug_csvr_noise(self._h, int(seed), int(first_step), int(n_steps), int(ndof),
                                                    _ptr(normal), _ptr(chi2)), "loup_debug_csvr_noise")
        return normal, chi2

    def minimize(self, max_steps: int, fmax: float = 0.05, maxstep_A: float = 0.2, memory: int = 100,
                 damping: float = 1.0, alpha: float = 70.0) -> LoupMinStats:
        """Up to ``max_steps`` LBFGS steps on the device from the positions on the handle (ASE's LBFGS without
        line search), stopping when the largest force on a free atom is below ``fmax`` (eV/A). A call with the
        same settings continues the relaxation of the one before; ``max_steps=0`` only evaluates. ``get_state``
        reads the positions, forces and energy."""
        settings = LoupMinimizer(size=ctypes.sizeof(LoupMinimizer), kind=LOUP_MIN_LBFGS, fmax_ev_a=float(fmax),
                                 maxstep_a=float(maxstep_A), memory=int(memory), damping=float(damping),
                                 alpha=float(alpha))
        stats = LoupMinStats()
        self._check(self._lib.loup_minimize(self._h, ctypes.byref(settings), int(max_steps), ctypes.byref(stats)),
                    "loup_minimize")
        return stats

    def set_cell(self, cell, scale_atoms: bool = True):
        """A new cell (3 x 3, rows are the cell vectors, in A) for the positions on the handle; with
        ``scale_atoms`` the atoms keep their fractional coordinates, as ASE's ``set_cell(scale_atoms=True)``.
        Velocities stay; forces are those of the old cell until the next evaluation or run."""
        cel = _array(cell, (3, 3), "cell")
        self._check(self._lib.loup_set_cell(self._h, _ptr(cel), 1 if scale_atoms else 0), "loup_set_cell")

    def get_cell(self) -> np.ndarray:
        """The cell of the positions on the handle: the one last given, or where a variable-cell run took it."""
        out = np.empty((3, 3), dtype=np.float64)
        self._check(self._lib.loup_get_cell(self._h, _ptr(out)), "loup_get_cell")
        return out

    def set_reference_volume(self, volume_A3: float):
        """The volume the cell limits of a variable-cell run refer to (``set_state`` sets it to the volume it is
        given; a resumed run passes the first run's)."""
        self._check(self._lib.loup_set_reference_volume(self._h, float(volume_A3)), "loup_set_reference_volume")

    def step_displacement(self) -> float:
        """The largest distance in A an atom moved in one MD step lately (the displacement tracker's two windows):
        what the neighbour skin has to cover for the pipelined loop, which runs while four times this is below
        half the skin."""
        out = ctypes.c_double()
        self._check(self._lib.loup_get_step_displacement(self._h, ctypes.byref(out)), "loup_get_step_displacement")
        return float(out.value)

    def thermo_pending(self) -> int:
        """Unread rows in the device's thermo buffer."""
        n = ctypes.c_int()
        self._check(self._lib.loup_read_thermo(self._h, None, 0, ctypes.byref(n)), "loup_read_thermo")
        return n.value

    def read_thermo(self, max_rows: int | None = None) -> np.ndarray:
        """The oldest unread thermo rows (all of them by default) as a structured array (``THERMO_DTYPE``); they
        leave the device's buffer."""
        want = self.thermo_pending() if max_rows is None else int(max_rows)
        out = np.zeros(max(want, 0), dtype=THERMO_DTYPE)
        n = ctypes.c_int()
        self._check(self._lib.loup_read_thermo(self._h, out.ctypes.data if want > 0 else None, want, ctypes.byref(n)),
                    "loup_read_thermo")
        return out[: n.value]

    def plan_memory(self, n_atoms: int, edges_per_atom: float = 0.0) -> MemoryPlan:
        """Device memory for ``n_atoms`` of the current material, scaled from the current system's buffers.
        ``edges_per_atom`` defaults to the current system's."""
        raw = LoupMemoryPlan()
        self._check(self._lib.loup_plan_memory(self._h, int(n_atoms), float(edges_per_atom), ctypes.byref(raw)),
                    "loup_plan_memory")
        return MemoryPlan(raw.whole_bytes, raw.tiled_global_bytes, raw.tile_workspace_bytes, raw.free_bytes,
                          raw.receivers, raw.mode, bool(raw.host_lists), raw.host_bytes,
                          bool(raw.host_state))

    def export_state(self) -> bytes:
        """Positions, velocities, cell, step counter and displacement tracker as one versioned block of bytes."""
        size = ctypes.c_size_t()
        self._check(self._lib.loup_export_state(self._h, None, 0, ctypes.byref(size)), "loup_export_state")
        buf = ctypes.create_string_buffer(size.value)
        self._check(self._lib.loup_export_state(self._h, buf, size.value, ctypes.byref(size)), "loup_export_state")
        return buf.raw[: size.value]

    def import_state(self, blob: bytes):
        """Restore a block from ``export_state`` on a handle that holds the same system."""
        blob = bytes(blob)
        self._check(self._lib.loup_import_state(self._h, blob, len(blob)), "loup_import_state")

    def profile_force(self, warmup: int = 50, n_calls: int = 200) -> float:
        us = ctypes.c_double()
        self._check(self._lib.loup_profile_force(self._h, int(warmup), int(n_calls), ctypes.byref(us)),
                    "loup_profile_force")
        return float(us.value)
