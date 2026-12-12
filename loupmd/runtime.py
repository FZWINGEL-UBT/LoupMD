"""``loupmd.runtime_info()``: what this process runs on (package, library, CUDA/ROCm runtime, GPUs)."""
from __future__ import annotations

import platform
from dataclasses import dataclass

from . import _core, _gpu
from .errors import LoupError


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    compute_capability: str      # "12.0" on CUDA, or "gfx942" on ROCm/HIP
    driver: str
    vendor: str = "nvidia"
    vram_mb: float | None = None
    utilization_percent: int | None = None


@dataclass(frozen=True)
class RuntimeInfo:
    """A frozen record; ``print`` shows it as a few lines."""

    version: str                 # the loupmd package
    abi_version: int             # the C interface version this package binds
    library: str                 # the libloupmd.so this process uses (LOUP_LIB, LOUP_ARCH, the package's, or a checkout's)
    library_version: str | None  # loup_version(): release + build id; None when the library did not load
    library_error: str | None    # why it did not load
    cuda_runtime: str | None     # the libcudart (or libamdhip64 on HIP) this process loaded, once the library is loaded
    gpus: tuple                  # of GpuInfo
    gpu_error: str | None        # why no GPU is listed
    python: str
    backend: str = "cuda"        # "cuda" or "hip"
    rocm_version: str | None = None

    def __str__(self):
        lines = [f"loupmd {self.version} (C interface {self.abi_version}), Python {self.python}"]
        if self.library_version is not None:
            lines.append(f"library {self.library_version} ({self.library}) [{self.backend}]")
            if self.backend == "hip":
                rocm_note = f" (ROCm {self.rocm_version})" if self.rocm_version else ""
                lines.append(f"HIP runtime: {self.cuda_runtime or 'not found among the loaded libraries'}{rocm_note}")
            else:
                lines.append(f"CUDA runtime: {self.cuda_runtime or 'not found among the loaded libraries'}")
        else:
            lines.append(f"library not loaded: {self.library_error}")
        for gpu in self.gpus:
            if gpu.vendor == "amd":
                extra = []
                if gpu.vram_mb is not None:
                    extra.append(f"VRAM {gpu.vram_mb / 1024.0:.1f} GiB")
                if gpu.utilization_percent is not None:
                    extra.append(f"util {gpu.utilization_percent}%")
                suffix = f", {', '.join(extra)}" if extra else ""
                lines.append(f"GPU {gpu.index}: {gpu.name}, arch {gpu.compute_capability}, driver {gpu.driver}{suffix}")
            else:
                lines.append(f"GPU {gpu.index}: {gpu.name}, compute capability {gpu.compute_capability}, driver "
                             f"{gpu.driver}")
        if not self.gpus:
            lines.append(f"no GPU found: {self.gpu_error}")
        return "\n".join(lines)


def _loaded(part):
    """Path of the first shared library loaded into this process whose name contains ``part`` (Linux)."""
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                if part in line:
                    return line.split(None, 5)[-1].strip()
    except OSError:
        pass
    return None


def _amd_gpu_infos(raw_gpus) -> tuple[GpuInfo, ...]:
    return tuple(
        GpuInfo(
            index=int(g["index"]),
            name=str(g["name"]),
            compute_capability=str(g.get("arch") or "rocm"),
            driver=str(g.get("driver") or "unknown"),
            vendor="amd",
            vram_mb=g.get("vram_mb"),
            utilization_percent=g.get("utilization_percent"),
        )
        for g in raw_gpus
    )


def runtime_info() -> RuntimeInfo:
    """Load the library if it is not loaded yet and describe the runtime. Never raises for a missing GPU or
    library: both are reported in the record (``loupmd doctor`` says how to fix them)."""
    from . import __version__

    library_version = library_error = None
    try:
        library_version = _core.library_version()
    except LoupError as exc:
        library_error = str(exc).replace("\n", "; ")
    so_path = _core.library_path()
    backend = _core.detect_library_backend(path=so_path)
    rocm_ver = _gpu.rocm_version() if backend == "hip" else None

    gpus, gpu_error = (), None
    if backend == "hip":
        try:
            amd = _gpu.query_amd_gpus()
            if amd:
                gpus = _amd_gpu_infos(amd)
                if rocm_ver is None:
                    rocm_ver = amd[0].get("rocm_version")
            else:
                gpu_error = "amd-smi / rocm-smi lists no AMD GPU"
        except (OSError, ValueError) as exc:
            gpu_error = str(exc)
    else:
        try:
            gpus = tuple(GpuInfo(index, name, f"{cap // 10}.{cap % 10}", driver)
                         for index, (name, driver, cap) in enumerate(_gpu.query_gpus()))
            if not gpus:
                gpu_error = "nvidia-smi lists none"
        except (OSError, ValueError) as exc:
            gpu_error = str(exc)
        if not gpus and (_gpu.amd_smi() is not None or _gpu.rocm_smi() is not None):
            try:
                amd = _gpu.query_amd_gpus()
                if amd:
                    gpus = _amd_gpu_infos(amd)
                    gpu_error = None
                    rocm_ver = amd[0].get("rocm_version") or _gpu.rocm_version()
            except (OSError, ValueError):
                pass

    runtime_lib = None
    if library_version is not None:
        runtime_lib = _loaded("libamdhip64") if backend == "hip" else _loaded("libcudart")
    return RuntimeInfo(version=__version__, abi_version=_core.ABI_VERSION, library=str(so_path),
                       library_version=library_version, library_error=library_error,
                       cuda_runtime=runtime_lib, gpus=gpus, gpu_error=gpu_error,
                       python=platform.python_version(), backend=backend, rocm_version=rocm_ver)
