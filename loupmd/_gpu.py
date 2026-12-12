"""What nvidia-smi, amd-smi or rocm-smi says about the GPUs. Used by ``runtime_info``, ``loupmd doctor`` and
``loupmd bench``; imports nothing of the package and needs neither the library nor torch."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

_WSL_PATH = "/usr/lib/wsl/lib/nvidia-smi"      # where WSL2 puts it; not always on the PATH


def nvidia_smi():
    """The nvidia-smi executable, or ``None``."""
    exe = shutil.which("nvidia-smi")
    if exe is None and os.path.isfile(_WSL_PATH):
        exe = _WSL_PATH
    return exe


def _rocm_roots():
    roots = []
    env = os.environ.get("ROCM_PATH")
    if env:
        roots.append(Path(env))
    default = Path("/opt/rocm")
    if default not in roots:
        roots.append(default)
    return roots


def amd_smi():
    """The amd-smi executable, or ``None``."""
    exe = shutil.which("amd-smi")
    if exe is not None:
        return exe
    for root in _rocm_roots():
        cand = root / "bin" / "amd-smi"
        if cand.is_file():
            return str(cand)
    return None


def rocm_smi():
    """The rocm-smi executable, or ``None``."""
    exe = shutil.which("rocm-smi")
    if exe is not None:
        return exe
    for root in _rocm_roots():
        cand = root / "bin" / "rocm-smi"
        if cand.is_file():
            return str(cand)
    return None


def rocm_version() -> str | None:
    """Installed ROCm version string (e.g. ``'7.2.4'``) from ``${ROCM_PATH:-/opt/rocm}/.info/version*``, or ``None``."""
    for root in _rocm_roots():
        for name in ("version-rocm", "version"):
            info = root / ".info" / name
            if info.is_file():
                try:
                    raw = info.read_text(encoding="utf-8", errors="replace").strip().splitlines()[0].strip()
                    if raw:
                        return raw.split("-")[0]
                except OSError:
                    pass
    return None


def query_gpus():
    """``[(name, driver, compute capability as major * 10 + minor)]``, one per NVIDIA GPU in index order. Raises
    ``OSError`` when nvidia-smi is missing or fails."""
    exe = nvidia_smi()
    if exe is None:
        raise OSError("nvidia-smi was not found on the PATH")
    try:
        done = subprocess.run([exe, "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30)
    except subprocess.SubprocessError as exc:
        raise OSError(f"nvidia-smi did not answer: {exc}") from None
    if done.returncode != 0:
        raise OSError((done.stderr or done.stdout).strip() or f"nvidia-smi ended with status {done.returncode}")
    gpus = []
    for line in done.stdout.strip().splitlines():
        name, driver, cap = [part.strip() for part in line.split(",")]
        major, _, minor = cap.partition(".")
        gpus.append((name, driver, int(major) * 10 + int(minor or 0)))
    return gpus


def _parse_int(value) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value))
    if isinstance(value, dict):
        return _parse_int(value.get("value"))
    m = re.search(r"-?\d+", str(value))
    return int(m.group(0)) if m else None


def _parse_mb(value, unit: str | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, dict):
        return _parse_mb(value.get("value", value.get("total")), value.get("unit"))
    s = str(value).strip()
    if not s or s.upper() in ("N/A", "NA", "NONE"):
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s)
    if not m:
        return None
    num = float(m.group(1))
    u = (unit or s[m.end():]).strip().lower()
    if u in ("b", "byte", "bytes"):
        return round(num / (1024.0 * 1024.0), 1)
    if u in ("kb", "kib"):
        return round(num / 1024.0, 1)
    if u in ("gb", "gib"):
        return round(num * 1024.0, 1)
    return round(num, 1)


def _norm_gfx(raw) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    m = re.search(r"gfx[0-9a-zA-Z]+", s)
    return m.group(0) if m else (s if s.upper() not in ("N/A", "NA", "UNKNOWN") else None)


def parse_amd_smi_json(text: str) -> list[dict]:
    """Parse ``amd-smi static --json``, ``amd-smi list --json``, or ``amd-smi metric --json`` stdout.

    Returns a list of dicts with keys ``index``, ``name``, ``arch``, ``driver``, ``vram_mb``,
    ``utilization_percent``, and ``vendor`` (``'amd'``).
    """
    data = json.loads(text)
    if isinstance(data, dict):
        items = data.get("gpu_data") or data.get("gpus") or data.get("devices") or []
    elif isinstance(data, list):
        items = data
    else:
        items = []

    out = []
    for pos, entry in enumerate(items):
        if not isinstance(entry, dict):
            continue
        idx = _parse_int(entry.get("gpu"))
        if idx is None:
            idx = pos
        asic = entry.get("asic") if isinstance(entry.get("asic"), dict) else {}
        driver_d = entry.get("driver") if isinstance(entry.get("driver"), dict) else {}
        vram_d = entry.get("vram") if isinstance(entry.get("vram"), dict) else {}
        usage_d = entry.get("usage") if isinstance(entry.get("usage"), dict) else {}
        mem_d = entry.get("mem_usage") if isinstance(entry.get("mem_usage"), dict) else {}

        name = (
            asic.get("market_name")
            or entry.get("market_name")
            or entry.get("name")
            or asic.get("name")
            or "AMD GPU"
        )
        arch = _norm_gfx(
            asic.get("target_graphics_version")
            or asic.get("gfx_version")
            or entry.get("target_graphics_version")
            or entry.get("gfx_version")
            or entry.get("arch")
        )
        driver = str(driver_d.get("version") or entry.get("driver_version") or entry.get("driver") or "unknown")
        vram_mb = _parse_mb(
            vram_d.get("size")
            or vram_d.get("total")
            or mem_d.get("total_vram")
            or entry.get("vram_total")
        )
        util = _parse_int(
            usage_d.get("gfx_activity")
            if "gfx_activity" in usage_d
            else entry.get("gfx_activity", entry.get("gpu_use"))
        )
        out.append({
            "index": idx,
            "name": str(name).strip(),
            "arch": arch,
            "driver": driver.strip(),
            "vram_mb": vram_mb,
            "utilization_percent": util,
            "vendor": "amd",
        })
    out.sort(key=lambda g: g["index"])
    return out


def parse_rocm_smi_json(text: str) -> list[dict]:
    """Parse ``rocm-smi --showproductname --showdriverversion --showmeminfo vram --showuse --json`` stdout."""
    data = json.loads(text)
    if not isinstance(data, dict):
        return []
    sys_info = data.get("system") if isinstance(data.get("system"), dict) else {}
    sys_driver = str(sys_info.get("Driver version") or sys_info.get("driver_version") or "").strip()

    cards = []
    for key, val in data.items():
        m = re.fullmatch(r"card(\d+)", str(key).strip().lower())
        if not m or not isinstance(val, dict):
            continue
        idx = int(m.group(1))
        name = (
            val.get("Card Series")
            or val.get("Card series")
            or val.get("Card Model")
            or val.get("Card model")
            or val.get("Product Name")
            or "AMD GPU"
        )
        arch = _norm_gfx(
            val.get("GFX Version")
            or val.get("GFX version")
            or val.get("Target graphics version")
            or val.get("SKU")
        )
        driver = str(val.get("Driver version") or val.get("Driver Version") or sys_driver or "unknown").strip()
        vram_raw = val.get("VRAM Total Memory (B)")
        vram_mb = _parse_mb(vram_raw, "B") if vram_raw is not None else _parse_mb(val.get("VRAM Total Memory (MB)"), "MB")
        util = _parse_int(val.get("GPU use (%)"))
        cards.append({
            "index": idx,
            "name": str(name).strip(),
            "arch": arch,
            "driver": driver,
            "vram_mb": vram_mb,
            "utilization_percent": util,
            "vendor": "amd",
        })
    cards.sort(key=lambda g: g["index"])
    return cards


def parse_rocm_smi_csv(text: str) -> list[dict]:
    """Parse ``rocm-smi --showproductname --showuse --showmeminfo vram --csv`` stdout."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("=")]
    if not lines:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if not reader.fieldnames:
        return []
    out = []
    for pos, row in enumerate(reader):
        norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
        dev = norm.get("device", "")
        m = re.search(r"(\d+)", dev)
        idx = int(m.group(1)) if m else pos
        name = norm.get("card series") or norm.get("card model") or norm.get("product name") or "AMD GPU"
        arch = _norm_gfx(norm.get("gfx version") or norm.get("target graphics version"))
        driver = norm.get("driver version") or "unknown"
        if "vram total memory (b)" in norm:
            vram_mb = _parse_mb(norm["vram total memory (b)"], "B")
        else:
            vram_mb = _parse_mb(norm.get("vram total memory (mb)"), "MB")
        util = _parse_int(norm.get("gpu use (%)"))
        out.append({
            "index": idx,
            "name": name,
            "arch": arch,
            "driver": driver,
            "vram_mb": vram_mb,
            "utilization_percent": util,
            "vendor": "amd",
        })
    out.sort(key=lambda g: g["index"])
    return out


def parse_amd_smi_processes_json(text: str, device: int = 0) -> list[dict]:
    """Parse ``amd-smi process --json`` stdout into ``[{"pid", "name", "memory"}]`` for ``device``."""
    data = json.loads(text)
    if isinstance(data, dict):
        items = data.get("gpu_data") or data.get("process_list") or []
    elif isinstance(data, list):
        items = data
    else:
        items = []
    out = []
    for pos, entry in enumerate(items):
        if not isinstance(entry, dict):
            continue
        idx = _parse_int(entry.get("gpu"))
        if idx is None:
            idx = pos
        if idx != device:
            continue
        procs = entry.get("process_list") or entry.get("processes") or []
        for proc in procs:
            if not isinstance(proc, dict):
                continue
            pid = _parse_int(proc.get("pid"))
            if pid is None:
                continue
            name = str(proc.get("name") or proc.get("process_name") or "unknown")
            mem = proc.get("memory_usage") or proc.get("mem_usage") or {}
            vram = _parse_mb(mem.get("vram_mem") if isinstance(mem, dict) else mem)
            mem_str = f"{int(round(vram))} MiB" if vram is not None else "[N/A]"
            out.append({"pid": pid, "name": name, "memory": mem_str})
    return out


def _run_tool(cmd: list[str]) -> str | None:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 and done.stdout.strip() else None


def query_amd_gpus() -> list[dict]:
    """Query AMD GPUs via ``amd-smi`` or ``rocm-smi``. Raises ``OSError`` when neither tool finds any GPU."""
    ver = rocm_version()
    exe = amd_smi()
    if exe is not None:
        raw = _run_tool([exe, "static", "--json"])
        if raw:
            try:
                gpus = parse_amd_smi_json(raw)
                if gpus:
                    metric_raw = _run_tool([exe, "metric", "-u", "--json"])
                    if metric_raw:
                        try:
                            by_idx = {g["index"]: g["utilization_percent"] for g in parse_amd_smi_json(metric_raw)}
                            for g in gpus:
                                if g["utilization_percent"] is None and g["index"] in by_idx:
                                    g["utilization_percent"] = by_idx[g["index"]]
                        except (ValueError, KeyError):
                            pass
                    for g in gpus:
                        g["rocm_version"] = ver
                        if g["driver"] == "unknown" and ver:
                            g["driver"] = f"ROCm {ver}"
                    return gpus
            except (ValueError, KeyError):
                pass
        raw = _run_tool([exe, "list", "--json"])
        if raw:
            try:
                gpus = parse_amd_smi_json(raw)
                if gpus:
                    for g in gpus:
                        g["rocm_version"] = ver
                        if g["driver"] == "unknown" and ver:
                            g["driver"] = f"ROCm {ver}"
                    return gpus
            except (ValueError, KeyError):
                pass

    rocm = rocm_smi()
    if rocm is not None:
        raw = _run_tool([rocm, "--showproductname", "--showdriverversion", "--showmeminfo", "vram", "--showuse", "--json"])
        if raw:
            try:
                gpus = parse_rocm_smi_json(raw)
                if gpus:
                    for g in gpus:
                        g["rocm_version"] = ver
                        if g["driver"] == "unknown" and ver:
                            g["driver"] = f"ROCm {ver}"
                    return gpus
            except (ValueError, KeyError):
                pass
        raw = _run_tool([rocm, "--showproductname", "--showuse", "--showmeminfo", "vram", "--csv"])
        if raw:
            gpus = parse_rocm_smi_csv(raw)
            if gpus:
                for g in gpus:
                    g["rocm_version"] = ver
                    if g["driver"] == "unknown" and ver:
                        g["driver"] = f"ROCm {ver}"
                return gpus

    if exe is None and rocm is None:
        raise OSError("neither amd-smi nor rocm-smi was found on the PATH")
    raise OSError("amd-smi / rocm-smi reported no AMD GPUs")


def query_amd_processes(device: int = 0) -> list[dict]:
    """Compute processes on an AMD GPU via ``amd-smi process --json``."""
    exe = amd_smi()
    if exe is not None:
        raw = _run_tool([exe, "process", "--json"])
        if raw:
            try:
                return parse_amd_smi_processes_json(raw, device=device)
            except (ValueError, KeyError):
                pass
    return []


def query_amd_utilisation(device: int = 0) -> int | None:
    """Single GPU utilisation reading (percent) for an AMD GPU, or ``None``."""
    exe = amd_smi()
    if exe is not None:
        raw = _run_tool([exe, "metric", "-g", str(device), "-u", "--json"])
        if raw:
            try:
                for g in parse_amd_smi_json(raw):
                    if g["index"] == device and g["utilization_percent"] is not None:
                        return g["utilization_percent"]
            except (ValueError, KeyError):
                pass
    rocm = rocm_smi()
    if rocm is not None:
        raw = _run_tool([rocm, "-d", str(device), "--showuse", "--json"])
        if raw:
            try:
                for g in parse_rocm_smi_json(raw):
                    if g["index"] == device and g["utilization_percent"] is not None:
                        return g["utilization_percent"]
            except (ValueError, KeyError):
                pass
    return None


def has_amd_gpu() -> bool:
    """True when ``amd-smi`` or ``rocm-smi`` reports at least one AMD GPU."""
    if amd_smi() is None and rocm_smi() is None:
        return False
    try:
        return bool(query_amd_gpus())
    except OSError:
        return False
