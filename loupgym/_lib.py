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


def _prefer_hip() -> bool:
    gpu_env = (os.environ.get("LOUP_GPU") or "").strip().lower()
    if gpu_env == "hip":
        return True
    if gpu_env == "cuda":
        return False
    arch_env = (os.environ.get("LOUP_ARCH") or "").strip().lower()
    if arch_env.startswith("gfx"):
        return True
    try:
        from loupmd import _gpu

        return _gpu.nvidia_smi() is None and _gpu.has_amd_gpu()
    except Exception:
        return False


def shipped_lib(filename: str) -> Path | None:
    """The wheel's copy of a training library (``loupgym/_lib``, tools/release/wheel_in_container.sh), or None.

    The wheel's libraries need the CUDA runtime and cuBLAS of the NVIDIA wheels that loupmd depends on, which the
    loader does not find by itself: they are preloaded here as loupmd preloads them for its own library.
    """
    path = _PKG_DIR / "_lib" / filename
    if not path.is_file():
        return None
    from loupmd._core import _preload_nvidia_libs

    _preload_nvidia_libs()
    return path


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
    """Locate a compiled LoupGYM ``.so`` across env override, ``LOUP_ARCH`` / ``LOUP_LIB``, wheel ``_lib/``,
    repo root, ``build/sm_*/``, and ``build/hip/*/``."""
    candidates: list[Path] = []
    if env_var:
        env_p = os.environ.get(env_var)
        if env_p:
            candidates.append(Path(env_p))

    arch_env = (os.environ.get("LOUP_ARCH") or "").strip()
    if arch_env:
        tag = _normalize_arch_tag(arch_env)
        if tag.startswith("sm_"):
            candidates.append(_REPO_ROOT / "build" / tag / filename)
            candidates.append(_REPO_ROOT / "build" / "hip" / tag / filename)
        else:
            candidates.append(_REPO_ROOT / "build" / "hip" / tag / filename)
            candidates.append(_REPO_ROOT / "build" / tag / filename)

    loup_lib_env = (os.environ.get("LOUP_LIB") or "").strip()
    if loup_lib_env:
        candidates.append(Path(loup_lib_env).parent / filename)

    prefer_hip = _prefer_hip()
    hip_cands = _hip_build_candidates(_REPO_ROOT, filename)
    if prefer_hip:
        candidates.extend(hip_cands)

    shipped = shipped_lib(filename)
    if shipped is not None:
        candidates.append(shipped)
    candidates.extend([
        _REPO_ROOT / filename,
        _REPO_ROOT / "build" / filename,
    ])
    candidates.extend(sorted((_REPO_ROOT / "build").glob(f"sm_*/{filename}"), reverse=True))
    if not prefer_hip:
        candidates.extend(hip_cands)
    candidates.extend(extra_candidates)

    for c in candidates:
        if c.is_file():
            return c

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
