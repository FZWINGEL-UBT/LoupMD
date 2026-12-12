"""Shared native CUDA/HIP library discovery (and optional dev auto-build) for LoupGYM."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent


def _normalize_arch_tag(arch: str) -> str:
    return "-".join(part for part in arch.replace(",", " ").split() if part)


def _hip_build_candidates(repo_root: Path, filename: str) -> list[Path]:
    hip_dir = repo_root / "build" / "hip"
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
    try:
        from loupmd import _core

        return _core._has_nvidia_gpu()
    except Exception:
        return os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/dxg")


def _has_rocm_gpu() -> bool:
    try:
        from loupmd import _core

        return _core._has_rocm_gpu()
    except Exception:
        return os.path.exists("/dev/kfd")


def _prefer_hip() -> bool:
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


def shipped_lib(filename: str, *, backend: str | None = None) -> Path | None:
    """The wheel's copy of a training library (``loupgym/_lib`` for CUDA, ``loupgym/_lib/hip`` for ROCm/HIP),
    or ``None``.

    Preloads ROCm runtime libraries when returning a shipped HIP library, and NVIDIA wheel runtime libraries when
    returning a shipped CUDA library.
    """
    from loupmd import _core

    hip_path = _PKG_DIR / "_lib" / "hip" / filename
    cuda_path = _PKG_DIR / "_lib" / filename
    gpu_env = (os.environ.get("LOUP_GPU") or "").strip().lower()

    if backend == "hip":
        if hip_path.is_file():
            _core._preload_rocm_libs()
            return hip_path
        return None
    if backend == "cuda":
        if cuda_path.is_file():
            _core._preload_nvidia_libs()
            return cuda_path
        return None

    if _prefer_hip():
        if hip_path.is_file():
            _core._preload_rocm_libs()
            return hip_path
        if gpu_env in ("hip", "rocm"):
            return None
    if cuda_path.is_file():
        _core._preload_nvidia_libs()
        return cuda_path
    if gpu_env != "cuda" and hip_path.is_file():
        _core._preload_rocm_libs()
        return hip_path
    return None


def load_native_cdll(path: Path):
    """Load a LoupGYM shared library, preloading ROCm or NVIDIA runtime libraries if the loader needs help."""
    import ctypes

    try:
        return ctypes.CDLL(str(path))
    except OSError:
        from loupmd import _core

        if _core.detect_library_backend(path=path) == "hip":
            _core._preload_rocm_libs()
        else:
            _core._preload_nvidia_libs()
        return ctypes.CDLL(str(path))


def find_native_lib(
    filename: str,
    *,
    env_var: str | None = None,
    make_target: str | None = None,
    auto_build: bool = False,
    extra_candidates: tuple[Path, ...] = (),
) -> Path:
    """Locate a compiled LoupGYM ``.so`` across env override, ``LOUP_ARCH`` / ``LOUP_LIB``, dual-backend wheel
    ``_lib/`` (and ``_lib/hip/``), repo root, ``build/sm_*/``, and ``build/hip/*/``."""
    if env_var:
        env_p = os.environ.get(env_var)
        if env_p:
            p = Path(env_p)
            if p.is_file():
                return p

    gpu_env = (os.environ.get("LOUP_GPU") or "").strip().lower()
    arch_env = (os.environ.get("LOUP_ARCH") or "").strip()
    loup_lib_env = (os.environ.get("LOUP_LIB") or "").strip()
    hip_cands = _hip_build_candidates(_REPO_ROOT, filename)
    cuda_checkout_cands = [
        _REPO_ROOT / filename,
        _REPO_ROOT / "build" / filename,
        *sorted((_REPO_ROOT / "build").glob(f"sm_*/{filename}"), reverse=True),
    ]

    # Explicit HIP request via LOUP_GPU=hip|rocm or LOUP_ARCH=gfx*
    if gpu_env in ("hip", "rocm") or arch_env.lower().startswith("gfx"):
        if arch_env:
            arch_hip = _REPO_ROOT / "build" / "hip" / _normalize_arch_tag(arch_env) / filename
            if arch_hip.is_file():
                return arch_hip
        if loup_lib_env:
            sib = Path(loup_lib_env).parent / filename
            if sib.is_file():
                return sib
        shipped_h = shipped_lib(filename, backend="hip")
        if shipped_h is not None:
            return shipped_h
        for c in (*hip_cands, *extra_candidates):
            if c.is_file():
                return c
    else:
        if arch_env:
            tag = _normalize_arch_tag(arch_env)
            arch_order = (
                (_REPO_ROOT / "build" / tag / filename, _REPO_ROOT / "build" / "hip" / tag / filename)
                if (tag.startswith("sm_") or gpu_env == "cuda")
                else (_REPO_ROOT / "build" / "hip" / tag / filename, _REPO_ROOT / "build" / tag / filename)
            )
            for c in arch_order:
                if c.is_file():
                    return c

        if loup_lib_env:
            sib = Path(loup_lib_env).parent / filename
            if sib.is_file():
                return sib

        if gpu_env == "cuda":
            shipped_c = shipped_lib(filename, backend="cuda")
            if shipped_c is not None:
                return shipped_c
            for c in (*cuda_checkout_cands, *extra_candidates):
                if c.is_file():
                    return c
        elif not _has_nvidia_gpu() and _has_rocm_gpu():
            shipped_h = shipped_lib(filename, backend="hip")
            if shipped_h is not None:
                return shipped_h
            for c in hip_cands:
                if c.is_file():
                    return c
            shipped_c = shipped_lib(filename, backend="cuda")
            if shipped_c is not None:
                return shipped_c
            for c in (*cuda_checkout_cands, *extra_candidates):
                if c.is_file():
                    return c
        else:
            shipped_c = shipped_lib(filename, backend="cuda")
            if shipped_c is not None:
                return shipped_c
            for c in (*cuda_checkout_cands, *hip_cands):
                if c.is_file():
                    return c
            shipped_h = shipped_lib(filename, backend="hip")
            if shipped_h is not None:
                return shipped_h
            for c in extra_candidates:
                if c.is_file():
                    return c

    prefer_hip = _prefer_hip()
    if auto_build and make_target and (_REPO_ROOT / "Makefile").is_file():
        cmd = ["make"]
        if prefer_hip:
            cmd.append("GPU=hip")
            if arch_env and not arch_env.lower().startswith("sm_"):
                cmd.append(f"HIP_ARCH={arch_env.replace('-', ',')}")
        cmd.append(make_target)
        res = subprocess.run(cmd, cwd=str(_REPO_ROOT), check=False, capture_output=True, text=True)
        for c in (
            *_hip_build_candidates(_REPO_ROOT, filename),
            _REPO_ROOT / filename,
            _REPO_ROOT / "build" / filename,
            *sorted((_REPO_ROOT / "build").glob(f"sm_*/{filename}"), reverse=True),
        ):
            if c.is_file():
                return c
        raise FileNotFoundError(
            f"Could not build {filename} via `{' '.join(cmd)}`.\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )

    hint = f" Build it with `make {make_target}` (or `make GPU=hip {make_target}` for ROCm)." if make_target else ""
    raise FileNotFoundError(f"Native library {filename} not found.{hint}")
