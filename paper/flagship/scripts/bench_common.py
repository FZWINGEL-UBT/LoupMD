"""Shared utilities for the Path A LoupMD flagship benchmark and validation suite.

Provides:
- Pinned foundation model registry (filenames, SHA-256 digests, heads, model types).
- Reproducible structure fingerprinting and .npz/.extxyz bundle I/O (positions + velocities).
- Strict hardware/software provenance collection (GPU, driver, CUDA, CPU, RAM, wheel/lib SHA-256).
- Exclusive-GPU verification and background NVML telemetry (real per-process peak VRAM,
  whole-device peak VRAM, SM clocks, power draw, temperature, foreign PID audit).
- Real peak host RSS (Linux /proc/self/status VmHWM + ru_maxrss) and available RAM guards.
- Statistical aggregation (median, IQR, Student-t 95% CI) and unit conversions.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- paths & models

SCRIPTS_DIR = Path(__file__).resolve().parent
FLAGSHIP_DIR = SCRIPTS_DIR.parent
DEFAULT_STRUCTURES_DIR = FLAGSHIP_DIR / "structures"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    sha256: str
    head: str | None
    model_type: str  # "MACE" or "PolarMACE"
    charge: int | None = None
    spin_multiplicity: int | None = None
    default_system: str = "srtio3_5000"
    symmetrix_xl_supported: bool = True
    symmetrix_xl_lammps_supported: bool = True
    symmetrix_latest_supported: bool = True
    symmetrix_latest_style: str = "foundation"  # "foundation", "polar", or "none"
    openequivariance_supported: bool = True
    is_long_range: bool = False


MODELS: dict[str, ModelSpec] = {
    "omat0-medium": ModelSpec(
        key="omat0-medium",
        filename="mace-omat-0-medium.model",
        sha256="d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a",
        head=None,
        model_type="MACE",
        default_system="srtio3_5000",
        symmetrix_xl_supported=True,
        symmetrix_xl_lammps_supported=True,
        symmetrix_latest_supported=True,
        symmetrix_latest_style="foundation",
    ),
    "omat0-small": ModelSpec(
        key="omat0-small",
        filename="mace-omat-0-small.model",
        sha256="0abfde07862cf1e93b8b4d03cb702f29ce9c344ff2fc4de2ec0d7166d6c113a5",
        head="omat_pbe",
        model_type="MACE",
        default_system="srtio3_5000",
        symmetrix_xl_supported=True,
        symmetrix_xl_lammps_supported=True,
        symmetrix_latest_supported=True,
        symmetrix_latest_style="foundation",
    ),
    "mh1-omat": ModelSpec(
        key="mh1-omat",
        filename="mace-mh-1.model",
        sha256="a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47",
        head="omat_pbe",
        model_type="MACE",
        default_system="srtio3_5000",
        symmetrix_xl_supported=True,
        symmetrix_xl_lammps_supported=False,
        symmetrix_latest_supported=True,
        symmetrix_latest_style="foundation",
    ),
    "off24-medium": ModelSpec(
        key="off24-medium",
        filename="MACE-OFF24_medium.model",
        sha256="e5ccf5837f685899811a68754e7c994393bfd1a81720393b03c643b46c70bc69",
        head=None,
        model_type="MACE",
        default_system="water_5184",
        symmetrix_xl_supported=True,
        symmetrix_xl_lammps_supported=True,
        symmetrix_latest_supported=True,
        symmetrix_latest_style="foundation",
    ),
    "polar1-s": ModelSpec(
        key="polar1-s",
        filename="MACE-POLAR-1-S.model",
        sha256="e4495612037b3b3312633182882a38a694ecac9ea0be2b9889ac0b2a84a99510",
        head=None,
        model_type="PolarMACE",
        default_system="water_5184",
        symmetrix_xl_supported=False,
        symmetrix_xl_lammps_supported=False,
        symmetrix_latest_supported=False,  # wcwitt/symmetrix f82a0952 extract_mace_polar asserts 2 layers (POLAR-1-M only)
        symmetrix_latest_style="none",
        is_long_range=True,
    ),
    "polar1-m": ModelSpec(
        key="polar1-m",
        filename="MACE-POLAR-1-M.model",
        sha256="fab8b8713c832f31a2a853aaa22fd638be8a369cbf5095e6b3e982a18d10e93a",
        head=None,
        model_type="PolarMACE",
        default_system="water_5184",
        symmetrix_xl_supported=False,
        symmetrix_xl_lammps_supported=False,
        symmetrix_latest_supported=True,
        symmetrix_latest_style="polar",
        is_long_range=True,
    ),
    "polar1-l": ModelSpec(
        key="polar1-l",
        filename="MACE-POLAR-1-L.model",
        sha256="9f65f8dc6ddaff1d631e299cb531376a7da5e68d1bef04f34a2d5073d5ef114b",
        head=None,
        model_type="PolarMACE",
        default_system="water_5184",
        symmetrix_xl_supported=False,
        symmetrix_xl_lammps_supported=False,
        symmetrix_latest_supported=False,  # wcwitt/symmetrix f82a0952 extract_mace_polar asserts 2 layers (POLAR-1-M only)
        symmetrix_latest_style="none",
        is_long_range=True,
    ),
    "omol0-xl": ModelSpec(
        key="omol0-xl",
        filename="MACE-omol-0-extra-large-1024.model",
        sha256="9b64b4fd5153ca578c694abc57806d8111050de6ff652e695c9b525bc4d36469",
        head="omol",
        model_type="MACE",
        charge=0,
        spin_multiplicity=1,
        default_system="water_648",
        symmetrix_xl_supported=False,
        symmetrix_xl_lammps_supported=False,
        symmetrix_latest_supported=False,
        symmetrix_latest_style="none",
    ),
}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_model_path(model_key: str, model_dirs: list[Path] | None = None, verify: bool = True) -> Path:
    if model_key not in MODELS:
        raise ValueError(f"Unknown model key {model_key!r}; valid keys: {sorted(MODELS)}")
    spec = MODELS[model_key]
    search_dirs: list[Path] = []
    if model_dirs:
        search_dirs.extend(Path(d) for d in model_dirs)
    env_dir = os.environ.get("LOUPMD_MODELS")
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.extend([
        Path("/home/fzwin/models"),
        Path("/mnt/homes/zwingel/loupmd-paper-v0011/models"),
        Path("/mnt/homes/zwingel/ResearchModule/Models"),
        Path.home() / "models",
    ])
    for d in search_dirs:
        candidate = d / spec.filename
        if candidate.is_file():
            if verify:
                actual = sha256_file(candidate)
                if actual != spec.sha256:
                    raise ValueError(
                        f"SHA-256 mismatch for {candidate}: got {actual}, expected {spec.sha256}"
                    )
            return candidate
    tried = ", ".join(str(d / spec.filename) for d in search_dirs)
    raise FileNotFoundError(f"Checkpoint for {model_key!r} not found. Tried: {tried}")


# --------------------------------------------------------------------------- structure I/O

def structure_fingerprint(atoms) -> str:
    """Deterministic SHA-256 covering numbers, positions, velocities (if any), cell, and pbc."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(atoms.positions, dtype=np.float64).tobytes())
    vel = atoms.get_velocities()
    if vel is None:
        vel = np.zeros_like(atoms.positions, dtype=np.float64)
    h.update(np.ascontiguousarray(vel, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(atoms.cell.array, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(atoms.pbc, dtype=np.int8).tobytes())
    return h.hexdigest()


def positions_fingerprint(atoms) -> str:
    """Deterministic SHA-256 covering numbers, positions, cell, and pbc (ignoring velocities)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(atoms.positions, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(atoms.cell.array, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(atoms.pbc, dtype=np.int8).tobytes())
    return h.hexdigest()


def compute_temperature_K(atoms, fixcm: bool = True) -> float:
    from ase import units

    vel = atoms.get_velocities()
    if vel is None:
        return 0.0
    masses = atoms.get_masses()
    ke_ev = 0.5 * float(np.sum(masses[:, None] * (vel * vel)))
    dof = max(1, 3 * len(atoms) - (3 if fixcm else 0))
    return float(2.0 * ke_ev / (dof * units.kB))


def compute_density_g_cm3(atoms) -> float:
    vol_a3 = abs(float(atoms.get_volume()))
    if vol_a3 <= 0.0:
        return 0.0
    mass_amu = float(atoms.get_masses().sum())
    # 1 amu / A^3 = 1.66053906660 g/cm^3
    return mass_amu * 1.66053906660 / vol_a3


def save_structure_bundle(
    stem_path: Path,
    atoms,
    metadata: dict[str, Any] | None = None,
    write_extxyz: bool = True,
) -> dict[str, Any]:
    """Save exact float64 .npz (positions + velocities + cell + numbers + masses) and optional .extxyz."""
    from ase.io import write as ase_write

    stem_path = Path(stem_path)
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = stem_path.with_suffix(".npz")
    xyz_path = stem_path.with_suffix(".extxyz")

    vel = atoms.get_velocities()
    if vel is None:
        vel = np.zeros_like(atoms.positions, dtype=np.float64)
    np.savez(
        npz_path,
        numbers=np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int32),
        positions=np.ascontiguousarray(atoms.positions, dtype=np.float64),
        velocities=np.ascontiguousarray(vel, dtype=np.float64),
        masses=np.ascontiguousarray(atoms.get_masses(), dtype=np.float64),
        cell=np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
        pbc=np.ascontiguousarray(atoms.pbc, dtype=np.bool_),
        metadata_json=np.array(json.dumps(metadata or {}, sort_keys=True)),
    )
    info = {
        "npz": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "natoms": int(len(atoms)),
        "formula": atoms.get_chemical_formula(),
        "cell_lengths_A": [float(x) for x in atoms.cell.lengths()],
        "volume_A3": float(abs(atoms.get_volume())),
        "density_g_cm3": float(compute_density_g_cm3(atoms)),
        "temperature_K": float(compute_temperature_K(atoms, fixcm=True)),
        "fingerprint": structure_fingerprint(atoms),
        "positions_fingerprint": positions_fingerprint(atoms),
    }
    if write_extxyz:
        at_out = atoms.copy()
        at_out.set_velocities(vel)
        ase_write(xyz_path, at_out, format="extxyz")
        info["extxyz"] = xyz_path.name
        info["extxyz_sha256"] = sha256_file(xyz_path)
    if metadata:
        info["metadata"] = metadata
    return info


def load_structure_bundle(path: Path | str, expected_sha256: str | None = None):
    """Load an ase.Atoms with exact float64 positions, velocities, masses, and cell from .npz or .extxyz."""
    from ase import Atoms
    from ase.io import read as ase_read

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Structure file not found: {path}")
    actual_sha = sha256_file(path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual_sha} != {expected_sha256}")

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            atoms = Atoms(
                numbers=np.asarray(z["numbers"], dtype=np.int32),
                positions=np.asarray(z["positions"], dtype=np.float64),
                cell=np.asarray(z["cell"], dtype=np.float64),
                pbc=tuple(bool(x) for x in z["pbc"]),
            )
            if "masses" in z:
                atoms.set_masses(np.asarray(z["masses"], dtype=np.float64))
            if "velocities" in z:
                atoms.set_velocities(np.asarray(z["velocities"], dtype=np.float64))
    else:
        atoms = ase_read(path)
        atoms.set_pbc(True)
    return atoms, actual_sha


def resolve_structure_path(name_or_path: str, structures_dir: Path = DEFAULT_STRUCTURES_DIR) -> Path:
    p = Path(name_or_path)
    if p.is_file():
        return p
    for suffix in (".npz", ".extxyz"):
        cand = Path(structures_dir) / f"{name_or_path}{suffix}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Structure {name_or_path!r} not found as file or under {structures_dir}. "
        f"Run prep_structures.py first."
    )


# --------------------------------------------------------------------------- env, RAM, RSS

def prepare_worker_env(
    base_env: dict[str, str] | None = None,
    *,
    omp_threads: int = 4,
    omp_proc_bind: str = "spread",
    omp_places: str = "threads",
    gpu_index: int | None = None,
    symmetrix_jit_dir: str | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["OMP_PROC_BIND"] = str(omp_proc_bind)
    env["OMP_PLACES"] = str(omp_places)
    env["MKL_NUM_THREADS"] = str(omp_threads)
    env["OPENBLAS_NUM_THREADS"] = str(omp_threads)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    env.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if symmetrix_jit_dir is not None:
        env["SYMMETRIX_JIT_CACHE"] = symmetrix_jit_dir
    if extra:
        for k, v in extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    return env


def ensure_private_symmetrix_jit_dir() -> str:
    """Return a mode-700 local RAM-only directory for Symmetrix-XL's NVRTC JIT cache.

    Respects an already-configured SYMMETRIX_JIT_CACHE; otherwise creates a transient
    /dev/shm/<user>-symxl-jit-<pid> (mode 0700) with mandatory atexit cleanup.
    """
    existing = os.environ.get("SYMMETRIX_JIT_CACHE")
    if existing:
        p = Path(existing)
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
        return str(p)
    import atexit

    user = os.environ.get("USER") or str(os.getuid())
    pid = os.getpid()
    for base in (Path("/dev/shm"), Path(tempfile.gettempdir())):
        if base.is_dir():
            cand = base / f"{user}-symxl-jit-{pid}"
            try:
                cand.mkdir(mode=0o700, exist_ok=True)
                os.chmod(cand, 0o700)
                atexit.register(shutil.rmtree, str(cand), True)
                return str(cand)
            except OSError:
                continue
    cand_str = tempfile.mkdtemp(prefix="symxl-jit-")
    os.chmod(cand_str, 0o700)
    atexit.register(shutil.rmtree, cand_str, True)
    return cand_str


def host_peak_rss_gib() -> dict[str, float | None]:
    vmhwm_gib = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                vmhwm_gib = int(line.split()[1]) / (1024.0 * 1024.0)
                break
    except OSError:
        pass
    ru_maxrss_gib = None
    children_maxrss_gib = None
    try:
        # On Linux ru_maxrss is in KiB; on macOS it is in bytes.
        scale = (1024.0 * 1024.0) if sys.platform.startswith("linux") else (1024.0 ** 3)
        ru_maxrss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
        c_raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        children_maxrss_gib = (c_raw / scale) if c_raw > 0 else None
    except Exception:
        pass
    vals = [v for v in (vmhwm_gib, ru_maxrss_gib, children_maxrss_gib) if v is not None]
    return {
        "vmhwm_gib": vmhwm_gib,
        "ru_maxrss_gib": ru_maxrss_gib,
        "children_maxrss_gib": children_maxrss_gib,
        "host_peak_rss_gib": max(vals) if vals else None,
    }


def host_ram_gib() -> dict[str, float | None]:
    total_gib = None
    avail_gib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total_gib = int(line.split()[1]) / (1024.0 * 1024.0)
            elif line.startswith("MemAvailable:"):
                avail_gib = int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return {"total_gib": total_gib, "available_gib": avail_gib}


# --------------------------------------------------------------------------- NVML & GPU checks

def _resolve_physical_gpu_index(logical_index: int = 0) -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        parts = [p.strip() for p in cvd.split(",") if p.strip()]
        if logical_index < len(parts) and parts[logical_index].isdigit():
            return int(parts[logical_index])
    return int(logical_index)


def _query_nvidia_smi_gpu(physical_index: int) -> dict[str, Any]:
    fields = [
        "name", "uuid", "compute_cap", "memory.total", "memory.used",
        "driver_version", "clocks.current.sm", "clocks.max.sm",
        "power.draw", "temperature.gpu", "utilization.gpu",
    ]
    cmd = [
        "nvidia-smi",
        "-i", str(physical_index),
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, timeout=15).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]

    def _flt(x: str) -> float | None:
        try:
            return float(x)
        except (ValueError, TypeError):
            return None

    return {
        "gpu_name": parts[0],
        "gpu_uuid": parts[1],
        "compute_cap": parts[2],
        "vram_total_mib": _flt(parts[3]),
        "vram_total_gib": (_flt(parts[3]) / 1024.0) if _flt(parts[3]) is not None else None,
        "vram_used_mib": _flt(parts[4]),
        "driver_version": parts[5],
        "sm_clock_mhz": _flt(parts[6]),
        "sm_clock_max_mhz": _flt(parts[7]),
        "power_w": _flt(parts[8]),
        "gpu_temp_c": _flt(parts[9]),
        "gpu_util_pct": _flt(parts[10]),
    }


def _query_nvidia_smi_apps(gpu_uuid: str | None = None) -> list[tuple[int, float]]:
    cmd = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=15).strip()
    except Exception:
        return []
    apps: list[tuple[int, float]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        if gpu_uuid and parts[0] != gpu_uuid:
            continue
        try:
            pid = int(parts[1])
            mem = float(parts[2]) if parts[2] not in ("", "[N/A]", "N/A") else 0.0
            apps.append((pid, mem))
        except ValueError:
            continue
    return apps


def _descendant_pids(root_pid: int) -> set[int]:
    pids = {root_pid}
    try:
        proc = Path("/proc")
        children: dict[int, list[int]] = {}
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
                children.setdefault(ppid, []).append(int(entry.name))
            except OSError:
                continue
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            for ch in children.get(cur, ()):
                if ch not in pids:
                    pids.add(ch)
                    stack.append(ch)
    except Exception:
        pass
    return pids


def check_gpu_exclusive(gpu_index: int = 0, allow_busy: bool = False, allowed_pids: set[int] | None = None) -> dict[str, Any]:
    """Verify zero competing GPU compute processes via NVML / nvidia-smi."""
    phys = _resolve_physical_gpu_index(gpu_index)
    allowed = set(allowed_pids or set()) | _descendant_pids(os.getpid())
    info: dict[str, Any] = {"physical_gpu_index": phys, "competing_apps": [], "gpu_util_pct": None}

    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(phys)
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            info["gpu_util_pct"] = int(util.gpu)
            info["backend"] = "pynvml"
            for pr in procs:
                if int(pr.pid) not in allowed:
                    used = getattr(pr, "usedGpuMemory", None)
                    used_mib = (float(used) / (1024.0 * 1024.0)) if isinstance(used, int) and used > 0 else None
                    info["competing_apps"].append({"pid": int(pr.pid), "used_mib": used_mib})
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        g = _query_nvidia_smi_gpu(phys)
        info["gpu_util_pct"] = g.get("gpu_util_pct")
        info["backend"] = "nvidia-smi"
        for pid, mem in _query_nvidia_smi_apps(g.get("gpu_uuid")):
            if pid not in allowed:
                info["competing_apps"].append({"pid": pid, "used_mib": mem})

    busy = bool(info["competing_apps"]) or (
        info["gpu_util_pct"] is not None and float(info["gpu_util_pct"]) > 15.0
    )
    info["exclusive_ok"] = not busy
    if busy and not allow_busy:
        raise RuntimeError(
            f"GPU {phys} is NOT exclusive! util={info['gpu_util_pct']}%, "
            f"competing_apps={info['competing_apps']}. Pass --allow-busy only for non-timing debugging."
        )
    return info


class NvmlMonitor:
    """Background GPU telemetry poller recording real peak NVML VRAM, clocks, power, and foreign PIDs."""

    def __init__(self, gpu_index: int = 0, track_pid: int | None = None, interval_s: float = 0.03):
        self.physical_index = _resolve_physical_gpu_index(gpu_index)
        self.track_pid = os.getpid() if track_pid is None else int(track_pid)
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._backend = "none"
        self._gpu_uuid: str | None = None
        self.samples = 0
        self.baseline_device_mib: float | None = None
        self.peak_process_mib: float = 0.0
        self.peak_device_mib: float = 0.0
        self.sm_clocks: list[float] = []
        self.powers: list[float] = []
        self.temps: list[float] = []
        self.competing_pids: set[int] = set()

    def _poll_pynvml(self, pynvml, handle) -> None:
        tracked = _descendant_pids(self.track_pid)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        dev_mib = float(mem.used) / (1024.0 * 1024.0)
        if self.baseline_device_mib is None:
            self.baseline_device_mib = dev_mib
        self.peak_device_mib = max(self.peak_device_mib, dev_mib)

        proc_mib = 0.0
        for pr in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            pid = int(pr.pid)
            if pid in tracked:
                used = getattr(pr, "usedGpuMemory", None)
                if isinstance(used, int) and used > 0:
                    proc_mib += float(used) / (1024.0 * 1024.0)
            else:
                self.competing_pids.add(pid)
        if proc_mib > 0.0:
            self.peak_process_mib = max(self.peak_process_mib, proc_mib)
        try:
            clk = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
            self.sm_clocks.append(clk)
        except Exception:
            pass
        try:
            pw = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            self.powers.append(pw)
        except Exception:
            pass
        try:
            tc = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            self.temps.append(tc)
        except Exception:
            pass
        self.samples += 1

    def _poll_smi(self) -> None:
        tracked = _descendant_pids(self.track_pid)
        g = _query_nvidia_smi_gpu(self.physical_index)
        self._gpu_uuid = g.get("gpu_uuid")
        dev_mib = g.get("vram_used_mib")
        if dev_mib is not None:
            if self.baseline_device_mib is None:
                self.baseline_device_mib = dev_mib
            self.peak_device_mib = max(self.peak_device_mib, dev_mib)
        proc_mib = 0.0
        for pid, mem in _query_nvidia_smi_apps(self._gpu_uuid):
            if pid in tracked:
                proc_mib += mem
            else:
                self.competing_pids.add(pid)
        if proc_mib > 0.0:
            self.peak_process_mib = max(self.peak_process_mib, proc_mib)
        if g.get("sm_clock_mhz") is not None:
            self.sm_clocks.append(float(g["sm_clock_mhz"]))
        if g.get("power_w") is not None:
            self.powers.append(float(g["power_w"]))
        if g.get("gpu_temp_c") is not None:
            self.temps.append(float(g["gpu_temp_c"]))
        self.samples += 1

    def _run(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.physical_index)
            self._backend = "pynvml"
            try:
                while not self._stop.is_set():
                    try:
                        self._poll_pynvml(pynvml, handle)
                    except Exception:
                        pass
                    self._stop.wait(self.interval_s)
                try:
                    self._poll_pynvml(pynvml, handle)
                except Exception:
                    pass
            finally:
                pynvml.nvmlShutdown()
            return
        except Exception:
            pass

        self._backend = "nvidia-smi"
        smi_interval = max(self.interval_s, 0.12)
        while not self._stop.is_set():
            try:
                self._poll_smi()
            except Exception:
                pass
            self._stop.wait(smi_interval)
        try:
            self._poll_smi()
        except Exception:
            pass

    def start(self) -> "NvmlMonitor":
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="nvml-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        delta_dev_mib = (
            max(0.0, self.peak_device_mib - self.baseline_device_mib)
            if self.baseline_device_mib is not None
            else None
        )
        # On WSL2 or MIG, per-process usedGpuMemory can be unavailable (0); fall back cleanly while preserving both.
        eff_peak_mib = self.peak_process_mib if self.peak_process_mib > 0.0 else self.peak_device_mib
        return {
            "nvml_backend": self._backend,
            "nvml_samples": self.samples,
            "nvml_baseline_device_mib": self.baseline_device_mib,
            "nvml_peak_process_mib": self.peak_process_mib if self.peak_process_mib > 0.0 else None,
            "nvml_peak_process_gib": (self.peak_process_mib / 1024.0) if self.peak_process_mib > 0.0 else None,
            "nvml_peak_device_mib": self.peak_device_mib if self.peak_device_mib > 0.0 else None,
            "nvml_peak_device_gib": (self.peak_device_mib / 1024.0) if self.peak_device_mib > 0.0 else None,
            "nvml_delta_device_gib": (delta_dev_mib / 1024.0) if delta_dev_mib is not None else None,
            "nvml_peak_gib": (eff_peak_mib / 1024.0) if eff_peak_mib > 0.0 else None,
            "sm_clock_mhz_median": statistics.median(self.sm_clocks) if self.sm_clocks else None,
            "sm_clock_mhz_min": min(self.sm_clocks) if self.sm_clocks else None,
            "sm_clock_mhz_max": max(self.sm_clocks) if self.sm_clocks else None,
            "power_w_median": statistics.median(self.powers) if self.powers else None,
            "power_w_max": max(self.powers) if self.powers else None,
            "gpu_temp_c_max": max(self.temps) if self.temps else None,
            "competing_pids_seen": sorted(self.competing_pids),
        }

    def __enter__(self) -> "NvmlMonitor":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


# --------------------------------------------------------------------------- hardware & software provenance

def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _cuda_driver_version() -> str | None:
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True, timeout=15)
        for line in out.splitlines():
            if "CUDA Version:" in line:
                return line.split("CUDA Version:", 1)[1].strip().split()[0]
    except Exception:
        pass
    return None


def collect_hardware_metadata(gpu_index: int = 0) -> dict[str, Any]:
    phys = _resolve_physical_gpu_index(gpu_index)
    ram = host_ram_gib()
    meta: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "host_ram_total_gib": ram["total_gib"],
        "host_ram_available_gib": ram["available_gib"],
        "physical_gpu_index": phys,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "omp_proc_bind": os.environ.get("OMP_PROC_BIND"),
        "cuda_driver_version": _cuda_driver_version(),
    }
    try:
        g = _query_nvidia_smi_gpu(phys)
        meta.update({
            "gpu_name": g["gpu_name"],
            "gpu_uuid": g["gpu_uuid"],
            "compute_cap": g["compute_cap"],
            "vram_total_gib": g["vram_total_gib"],
            "driver_version": g["driver_version"],
            "sm_clock_max_mhz": g["sm_clock_max_mhz"],
        })
    except Exception as exc:
        meta["gpu_query_error"] = str(exc)
    return meta


def _pkg_version(name: str) -> str | None:
    try:
        import importlib.metadata as md

        return md.version(name)
    except Exception:
        return None


def collect_software_metadata(
    engine_name: str,
    *,
    wheel_path: str | None = None,
    wheel_sha256: str | None = None,
    git_sha: str | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "engine": engine_name,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "ase_version": _pkg_version("ase"),
        "matscipy_version": _pkg_version("matscipy"),
        "vesin_version": _pkg_version("vesin"),
    }
    if engine_name.startswith("loupmd"):
        try:
            import loupmd as lm

            lib_path = lm.library_path()
            meta["loupmd_version"] = getattr(lm, "__version__", None)
            meta["loupmd_library_version"] = lm.library_version() if hasattr(lm, "library_version") else None
            meta["loupmd_library_path"] = str(lib_path) if lib_path else None
            meta["loupmd_library_sha256"] = sha256_file(lib_path) if lib_path and Path(lib_path).is_file() else None
            if hasattr(lm, "runtime_info"):
                try:
                    meta["loupmd_runtime_info"] = repr(lm.runtime_info())[:600]
                except Exception:
                    pass
        except Exception as exc:
            meta["loupmd_import_error"] = str(exc)
        if wheel_path and Path(wheel_path).is_file():
            meta["loupmd_wheel_path"] = str(wheel_path)
            meta["loupmd_wheel_sha256"] = sha256_file(wheel_path)
        elif wheel_sha256:
            meta["loupmd_wheel_sha256"] = wheel_sha256
        if git_sha:
            meta["loupmd_git_sha"] = git_sha
        meta["torch_installed"] = _pkg_version("torch") is not None

    if engine_name.startswith(("mace", "oeq")):
        try:
            import torch

            meta["torch_version"] = torch.__version__
            meta["torch_cuda"] = torch.version.cuda
            meta["allow_tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
            meta["allow_tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)
        except Exception:
            pass
        meta["mace_torch_version"] = _pkg_version("mace-torch")
        meta["cuequivariance_version"] = _pkg_version("cuequivariance")
        meta["cuequivariance_torch_version"] = _pkg_version("cuequivariance-torch")
        meta["openequivariance_version"] = _pkg_version("openequivariance")

    if engine_name.startswith("symmetrix"):
        meta["symmetrix_pkg_version"] = _pkg_version("symmetrix")
        try:
            import symmetrix

            meta["symmetrix_version"] = getattr(symmetrix, "__version__", None)
            meta["symmetrix_file"] = getattr(symmetrix, "__file__", None)
        except Exception as exc:
            meta["symmetrix_import_error"] = str(exc)
    return meta


# --------------------------------------------------------------------------- statistics & helpers

# Two-sided Student-t 95% critical values t_{0.975, df}
_T_CRIT_95 = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    20: 2.0860, 25: 2.0595, 30: 2.0423,
}


def _t_crit(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 30:
        return 1.96
    keys = sorted(_T_CRIT_95)
    for k in keys:
        if k >= df:
            return _T_CRIT_95[k]
    return 1.96


def summarize_samples(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {
            "n": 0, "median": None, "mean": None, "std": None,
            "q25": None, "q75": None, "iqr": None,
            "min": None, "max": None, "ci95_low": None, "ci95_high": None,
            "values": [],
        }
    arr = np.asarray(clean, dtype=np.float64)
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    half_ci = _t_crit(n - 1) * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "median": med,
        "mean": mean,
        "std": std,
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_low": mean - half_ci,
        "ci95_high": mean + half_ci,
        "values": clean,
    }


def ms_to_us_per_atom(ms_per_step: float, n_atoms: int) -> float:
    return float(ms_per_step) * 1000.0 / float(n_atoms)


def ms_to_ns_per_day(ms_per_step: float, dt_fs: float) -> float:
    if ms_per_step <= 0.0:
        return 0.0
    return float(dt_fs) * 86.4 / float(ms_per_step)


def is_oom_error(msg: str) -> bool:
    m = msg.lower()
    return any(
        tok in m
        for tok in (
            "out of memory",
            "cudaerrormemoryallocation",
            "hipoutofmemory",
            "memoryerror",
            "failed to allocate",
            "capacityerror",
            "cannot allocate memory",
            "std::bad_alloc",
            "not enough memory",
            "unable to allocate",
            "kokkos::cuda::allocation",
            "exceeds the 32-bit csr",
            "exceeds the 32-bit topology",
        )
    )


def atomic_write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def extract_loup_execution(sim_or_engine) -> dict[str, Any]:
    """Extract clean JSON-serializable execution/planner metadata from a LoupMD Simulation or Engine."""
    out: dict[str, Any] = {}
    exec_dict = getattr(sim_or_engine, "execution", None)
    if isinstance(exec_dict, dict):
        out["mode"] = exec_dict.get("mode")
        out["receivers"] = exec_dict.get("receivers")
        plan = exec_dict.get("plan")
        if plan is not None:
            out["plan"] = {
                "whole_bytes": getattr(plan, "whole_bytes", None),
                "tiled_global_bytes": getattr(plan, "tiled_global_bytes", None),
                "tile_workspace_bytes": getattr(plan, "tile_workspace_bytes", None),
                "free_bytes": getattr(plan, "free_bytes", None),
                "receivers": getattr(plan, "receivers", None),
                "mode_int": getattr(plan, "mode", None),
                "host_lists": getattr(plan, "host_lists", None),
                "host_bytes": getattr(plan, "host_bytes", None),
                "host_state": getattr(plan, "host_state", None),
            }
    eng = getattr(sim_or_engine, "_engine", sim_or_engine)
    if hasattr(eng, "last_execution"):
        try:
            le = eng.last_execution()
            out["last_execution"] = {
                "mode_int": getattr(le, "mode", None),
                "receivers": getattr(le, "receivers", None),
                "tiles": getattr(le, "tiles", None),
                "budget_bytes": getattr(le, "budget_bytes", None),
                "peak_bytes": getattr(le, "peak_bytes", None),
                "lists_kept": getattr(le, "lists_kept", None),
                "list_builds": getattr(le, "list_builds", None),
                "host_lists": getattr(le, "host_lists", None),
                "host_state": getattr(le, "host_state", None),
            }
        except Exception:
            pass
    if hasattr(eng, "wavefront"):
        out["tiled_wavefront"] = bool(getattr(eng, "wavefront"))
    if hasattr(eng, "tiles"):
        out["tiled_tiles"] = int(getattr(eng, "tiles"))
    if hasattr(eng, "integrator_on"):
        out["integrator_on"] = getattr(eng, "integrator_on")
    if hasattr(eng, "info"):
        try:
            info = eng.info() if callable(eng.info) else eng.info
            out["engine_info"] = repr(info)[:500]
        except Exception:
            pass
    return out


def ensure_symmetrix_json(
    model_key: str,
    model_path: Path,
    cache_dir: Path,
    symmetrix_python: str | None = None,
) -> Path:
    """Ensure a Symmetrix-XL compact JSON exists for model_key, converting once if needed."""
    spec = MODELS[model_key]
    if not spec.symmetrix_xl_supported:
        raise ValueError(f"Model {model_key!r} is not supported by Symmetrix-XL")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    head_tag = f"-{spec.head}" if spec.head else ""
    out_json = cache_dir / f"{model_key}{head_tag}.symxl.json"
    if out_json.is_file() and out_json.stat().st_size > 1024:
        return out_json

    py = Path(symmetrix_python or sys.executable)
    extractor = py.parent / "symmetrix_extract_mace"
    if extractor.is_file():
        cmd = [str(extractor), "--model", str(model_path), "--output", str(out_json)]
        if spec.head:
            cmd.extend(["--head", spec.head])
    else:
        cmd = [
            str(py), "-m", "symmetrix.tools.extract_mace",
            "--model", str(model_path), "--output", str(out_json),
        ]
        if spec.head:
            cmd.extend(["--head", spec.head])
    subprocess.run(cmd, check=True)
    if not out_json.is_file():
        raise RuntimeError(f"Symmetrix-XL extraction did not create {out_json}")
    return out_json


def resolve_symmetrix_latest_json(
    model_key: str,
    species: list[str],
    model_path: Path,
    json_dir: Path,
    symmetrix_extract_python: str | None = None,
) -> Path:
    """Resolve (or extract via symmetrix_extract_mace) a per-(model, species) wcwitt/symmetrix JSON."""
    spec = MODELS[model_key]
    if not spec.symmetrix_latest_supported:
        raise ValueError(f"Model {model_key!r} is not supported by wcwitt/symmetrix LAMMPS")
    sp_sorted = sorted(set(species))
    sp_tag = "-".join(sp_sorted)
    json_dir = Path(json_dir)
    json_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        json_dir / f"{model_key}-{sp_tag}.sym.json",
        json_dir / f"{model_key}-{sp_tag}.json",
        Path("/mnt/homes/zwingel/loupmd-paper-v0011/symmetrix-latest/models") / f"{model_key}-{sp_tag}.sym.json",
    ]
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 1024:
            return cand

    out_json = candidates[0]
    if not symmetrix_extract_python:
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Pre-extracted wcwitt/symmetrix JSON not found for {model_key} ({sp_sorted}). "
            f"Tried: {tried}. Pass --symmetrix-latest-json-dir or --symmetrix-extract-python."
        )
    py = Path(symmetrix_extract_python)
    extractor = py.parent / "symmetrix_extract_mace"
    if extractor.is_file():
        cmd = [str(extractor), "--model", str(model_path), "--output", str(out_json),
               "--chemical-symbols", *sp_sorted]
    else:
        cmd = [str(py), "-m", "symmetrix.cli.extract_mace", "--model", str(model_path),
               "--output", str(out_json), "--chemical-symbols", *sp_sorted]
    if spec.head:
        cmd.extend(["--head", spec.head])
    subprocess.run(cmd, check=True)
    if not out_json.is_file():
        raise RuntimeError(f"wcwitt/symmetrix extraction did not create {out_json}")
    return out_json


def write_lammps_data_with_velocities(path: Path, atoms, species_order: list[str]) -> None:
    """Write a LAMMPS metal-units data file with exact float64 300 K Velocities (A/ps)."""
    from ase import units
    from ase.io import write as ase_write

    ase_write(path, atoms, format="lammps-data", atom_style="atomic", masses=True, specorder=species_order)
    vel_ase = atoms.get_velocities()
    if vel_ase is not None:
        # ASE velocity unit is A / t_ASE; 1 ps = 1000 * units.fs t_ASE -> vel_A_per_ps = vel_ase * (1000 * units.fs)
        vel_a_per_ps = np.asarray(vel_ase, dtype=np.float64) * (1000.0 * units.fs)
        lines = ["\nVelocities\n\n"]
        for idx, (vx, vy, vz) in enumerate(vel_a_per_ps, start=1):
            lines.append(f"{idx} {vx:.12g} {vy:.12g} {vz:.12g}\n")
        with open(path, "a") as fh:
            fh.writelines(lines)


def symmetrix_latest_pair_style(model_key: str, *, mixed: bool = False, direct: bool = False) -> str:
    """Return the exact fastest wcwitt/symmetrix (f82a0952) LAMMPS pair_style string for -sf kk."""
    spec = MODELS[model_key]
    if spec.symmetrix_latest_style == "polar":
        parts = ["symmetrix/mace/polar/cuda"]
        q = 0 if spec.charge is None else int(spec.charge)
        s = 1 if spec.spin_multiplicity is None else int(spec.spin_multiplicity)
        parts.extend(["charge", str(q), "spin", str(s)])
        if direct:
            parts.append("direct")
        if mixed:
            parts.append("float32-mixed")
        return " ".join(parts)
    if spec.symmetrix_latest_style == "foundation":
        style = "symmetrix/mace/foundation/float32-mixed" if mixed else "symmetrix/mace/foundation/float32"
        return f"{style} no_domain_decomposition"
    raise ValueError(f"No wcwitt/symmetrix LAMMPS pair_style for {model_key!r}")
