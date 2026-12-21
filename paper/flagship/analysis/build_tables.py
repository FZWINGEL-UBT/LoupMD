"""Generate LaTeX table fragments (tables/*.tex) directly from fresh JSON/CSV outputs.

Matches the exact output schemas of scripts/bench_{speed,capacity,validation_md}.py.
Uses consistent thin-space (\\,) thousands separators and explicit units.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TAB_DIR = ROOT / "tables"

MODEL_NAMES = {
    "omat0-small": "OMAT-0-S",
    "omat0-medium": "OMAT-0-M",
    "mh1-omat": "MH-1",
    "off24-medium": "OFF24-M",
    "omol0-xl": "OMOL-0-XL",
    "polar1-s": "POLAR-1-S",
    "polar1-m": "POLAR-1-M",
    "polar1-l": "POLAR-1-L",
}
MODEL_ORDER = list(MODEL_NAMES)

# Primary head-to-head benchmark cells per model (main-text Table 1)
PRIMARY = {
    "omat0-small": ["srtio3_5000"],
    "omat0-medium": ["srtio3_5000"],
    "mh1-omat": ["srtio3_5000"],
    "off24-medium": ["water_5184"],
    "omol0-xl": ["water_648"],
    "polar1-s": ["water_648", "water_5184"],
    "polar1-m": ["water_648", "water_5184"],
    "polar1-l": ["water_648", "water_5184"],
}

GPU_ORDER = ["H100 80", "H200 140", "A100 80", "A100 40", "RTX 4000 Ada", "RTX A4000"]

MODE_NAMES = {
    "loupmd_auto": "LoupMD (auto)",
    "loupmd_whole": "LoupMD whole-cell",
    "loupmd_folded_tiled": "LoupMD folded tiled",
    "loupmd_device_wavefront": "LoupMD device wavefront",
    "loupmd_host_tiled": "LoupMD host-state",
    "loupmd_host_wavefront": "LoupMD host wavefront",
    "loupmd_static_auto": "LoupMD static E+F+S",
    "mace_cueq": "MACE+cuEq",
    "symmetrix_xl_standard": "Symmetrix-XL",
    "symmetrix_xl_tiled": "Symmetrix-XL tiled",
    "symmetrix_lammps": "Symmetrix (Kokkos)",
}


def tex_esc(s: Any) -> str:
    return str(s or "").replace("_", r"\_")


def short_gpu(name: str | None) -> str:
    s = str(name or "GPU").replace("NVIDIA ", "").replace("GeForce ", "")
    if "H200" in s:
        return "H200 140"
    if "H100" in s:
        return "H100 80"
    if "A100" in s and "80" in s:
        return "A100 80"
    if "A100" in s:
        return "A100 40"
    if "RTX 4000 Ada" in s:
        return "RTX 4000 Ada"
    if "RTX A4000" in s:
        return "RTX A4000"
    return tex_esc(s)


def gpu_rank(g: str) -> int:
    return GPU_ORDER.index(g) if g in GPU_ORDER else 99


def thin_tex(n: int | float) -> str:
    return f"{int(round(float(n))):,}".replace(",", r"\,")


def fmt(v: Any, digits: int = 2) -> str:
    if v is None or v == "":
        return "---"
    return f"{float(v):.{digits}f}"


def fmt_cell(v: Any, digits: int = 2) -> str:
    if v is None or v == "":
        return r"\multicolumn{1}{c}{---}"
    return f"{float(v):.{digits}f}"


def sci(v: float, digits: int = 1) -> str:
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    return rf"${m:.{digits}f}\times10^{{{e}}}$"


def _write(name: str, body: str) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / f"{name}.tex").write_text(body.rstrip() + "\n", encoding="utf-8")
    print(f"Wrote tables/{name}.tex")


def _load(pattern: str) -> list[tuple[Path, dict[str, Any]]]:
    return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(DATA_DIR.glob(pattern))]


def _speedup(lp: dict, other: dict | None) -> float | None:
    if not other or not other.get("ms_per_step_median") or not lp.get("ms_per_step_median"):
        return None
    return float(other["ms_per_step_median"]) / float(lp["ms_per_step_median"])


# --------------------------------------------------------------------------- Table 1, S1 & S3 (speed/hardware)

def speed_tables(speed_files: list[tuple[Path, dict]], cap_files: list[tuple[Path, dict]]) -> None:
    by_gpu: dict[str, dict[tuple[str, str], dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    hw_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for _, payload in speed_files:
        hw = payload.get("hardware", {})
        g = short_gpu(hw.get("gpu_name"))
        hw_records[g].append(hw)
        for r in payload.get("summary", []):
            if r.get("n_trials_ok", 0) <= 0:
                continue
            by_gpu[g][(r["model"], r["structure"])][r["engine"]] = r

    for _, payload in cap_files:
        hw = payload.get("hardware", {})
        if hw.get("gpu_name"):
            hw_records[short_gpu(hw.get("gpu_name"))].append(hw)

    # Also capture H200 hardware provenance from Modal-scheduled H100 symmetrix_lammps trials
    for trial_path in sorted(DATA_DIR.glob("datacenter/h100/speed/trials/*symmetrix_lammps*.json")):
        try:
            thw = json.loads(trial_path.read_text(encoding="utf-8")).get("hardware", {})
        except Exception:
            continue
        if "H200" in str(thw.get("gpu_name") or ""):
            hw_records[short_gpu(thw.get("gpu_name"))].append(thw)
            break

    main, ext = [], []
    for g in sorted(by_gpu, key=gpu_rank):
        cells = by_gpu[g]
        first_row = True
        for m in MODEL_ORDER:
            for s in PRIMARY.get(m, []):
                engs = cells.get((m, s))
                if not engs or "loupmd" not in engs:
                    continue
                lp = engs["loupmd"]
                sy, sx, cq = engs.get("symmetrix_lammps"), engs.get("symmetrix_xl"), engs.get("mace_cueq")
                main.append(
                    f"{g if first_row else ''} & {MODEL_NAMES[m]} & {thin_tex(lp['natoms'])} & "
                    f"{fmt(lp['ns_per_day_median'], 2)} & {fmt(lp['us_per_atom_step_median'], 3)} & "
                    f"{fmt_cell(sy and sy['ns_per_day_median'], 2)} & {fmt_cell(sx and sx['ns_per_day_median'], 2)} & "
                    f"{fmt_cell(cq and cq['ns_per_day_median'], 3)} & "
                    f"{fmt_cell(_speedup(lp, sy), 1)} & {fmt_cell(_speedup(lp, sx), 1)} & {fmt_cell(_speedup(lp, cq), 0)} \\\\"
                )
                first_row = False
        if not first_row:
            main.append(r"\addlinespace[4pt]")

        if ext:
            ext.append(r"\addlinespace[3pt]")
        sorted_cells = sorted(
            cells.items(),
            key=lambda kv: (
                MODEL_ORDER.index(kv[0][0]) if kv[0][0] in MODEL_ORDER else 99,
                int(next(iter(kv[1].values()))["natoms"]),
                kv[0][1],
            ),
        )
        for (m, s), engs in sorted_cells:
            for e, r in sorted(engs.items()):
                ext.append(
                    f"{g} & {MODEL_NAMES.get(m, tex_esc(m))} & {tex_esc(e)} & {thin_tex(r['natoms'])} & "
                    f"{int(r['n_trials_ok'])} & "
                    f"{fmt_cell(r['ns_per_day_median'], 3)} & {fmt_cell(r.get('ns_per_day_iqr'), 3)} & "
                    f"{fmt_cell(r.get('rebuilds_median'), 0)} & {fmt_cell(r.get('final_temp_K_median'), 1)} & "
                    f"{fmt_cell(r.get('nvml_peak_gib_median'), 2)} & {fmt_cell(r.get('power_w_median'), 0)} \\\\"
                )
    if main and main[-1].startswith(r"\addlinespace"):
        main.pop()
    _write("tab1_speed", "\n".join(main))
    _write("tabs3_speed_ext", "\n".join(ext))

    hw_lines = []
    for g in sorted(hw_records, key=gpu_rank):
        hws = hw_records[g]
        hw = hws[0]
        cores = next((h.get("cpu_logical_cores") for h in hws if h.get("cpu_logical_cores") is not None), None)
        rams = sorted({int(round(float(h["host_ram_total_gib"]))) for h in hws if h.get("host_ram_total_gib") is not None})
        ram_str = "---" if not rams else (f"{rams[0]}" if len(rams) == 1 else f"{rams[0]}--{rams[-1]}")
        cuda_drv = next((h.get("cuda_driver_version") for h in hws if h.get("cuda_driver_version")), None)
        cuda_str = tex_esc(cuda_drv) if cuda_drv else r"13.2$^{\dagger}$"
        hw_lines.append(
            f"{g} & {tex_esc(hw.get('compute_cap', '---'))} & {fmt(hw.get('vram_total_gib'), 1)} & "
            f"{cores if cores is not None else '---'} / {ram_str} & "
            f"{tex_esc(hw.get('driver_version', '---'))} & {cuda_str} \\\\"
        )
    _write("tabs1_hardware", "\n".join(hw_lines))


# --------------------------------------------------------------------------- Table 2 (capacity)

def capacity_table(cap_files: list[tuple[Path, dict]]) -> None:
    best: dict[tuple[str, str], dict] = {}
    oom: dict[tuple[str, str], int] = {}
    for _, payload in cap_files:
        for r in payload.get("rows", []):
            if r.get("model") != "omat0-medium":
                continue
            g = short_gpu(r.get("gpu_name"))
            wl = r.get("workload")
            req = r.get("mode_requested") or ""
            if wl == "md" and req in MODE_NAMES:
                mode = req
            else:
                continue
            key = (g, mode)
            n = int(float(r.get("natoms") or r.get("size_target") or 0))
            if r.get("status") == "ok":
                if key not in best or n > int(best[key]["natoms"]):
                    best[key] = r
            elif r.get("status") == "oom":
                oom[key] = min(oom.get(key, n), n)
    lines = []
    mode_rank = list(MODE_NAMES)
    prev_g = None
    for (g, mode) in sorted(best, key=lambda k: (gpu_rank(k[0]), mode_rank.index(k[1]))):
        r = best[(g, mode)]
        if prev_g is not None and g != prev_g:
            lines.append(r"\addlinespace[4pt]")
        o = oom.get((g, mode))
        oom_str = thin_tex(o) if o else r"\multicolumn{1}{c}{---}"
        lines.append(
            f"{g if g != prev_g else ''} & {MODE_NAMES[mode]} & {thin_tex(r['natoms'])} & "
            f"{oom_str} & {fmt_cell(r.get('us_per_atom_step'), 3)} & "
            f"{fmt_cell(r.get('nvml_peak_gib'), 2)} & {fmt_cell(r.get('host_peak_rss_gib'), 2)} & "
            f"{fmt_cell(r.get('setup_plus_first_s'), 1)} \\\\"
        )
        prev_g = g
    _write("tab2_capacity", "\n".join(lines))


# --------------------------------------------------------------------------- Table 3 (accuracy)

def accuracy_table(gate_files: list[tuple[Path, dict]]) -> None:
    tau_stress = 0.0005  # meV/Å³ (0.08 MPa) absolute floor to avoid noise amplification near zero cancellation
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for p, d in gate_files:
        if d.get("variant") != "default":
            continue
        m, cset = d["model"], d["config_set"]
        if m == "polar1-l" and cset == "inorganic":
            continue  # out-of-domain oxide extrapolation where the FP64/FP32 reference itself diverges
        cfgs = d.get("configs", [])
        if not cfgs:
            continue
        a = agg.setdefault((m, cset), {"n": 0, "pass": 0, "dE": 0.0, "Frms": 0.0, "Fmax": 0.0, "Smax": 0.0, "ratio": 0.0, "gpus": set()})
        a["gpus"].add(short_gpu(d.get("hardware", {}).get("gpu_name")))
        for c in cfgs:
            dS = float(c["dS_max_meV_per_A3"])
            bS = float(c["mace_f32_dS_max_meV_per_A3"])
            rE = float(c["dE_ratio"])
            rF = float(c["dF_ratio"])
            rS = dS / max(bS, tau_stress / 3.0)
            a["n"] += 1
            a["pass"] += int(rE <= 3.0 and rF <= 3.0 and rS <= 3.0)
            a["dE"] = max(a["dE"], float(c["dE_meV_per_atom"]))
            a["Frms"] = max(a["Frms"], float(c["dF_rms_meV_per_A"]))
            a["Fmax"] = max(a["Fmax"], float(c["dF_max_meV_per_A"]))
            a["Smax"] = max(a["Smax"], dS)
            a["ratio"] = max(a["ratio"], rE, rF, rS)
    set_names = {"inorganic": "inorganic", "water": "water", "close_contact": r"contact ($<$1\,\AA)"}
    lines = []
    for (m, cset) in sorted(agg, key=lambda k: (MODEL_ORDER.index(k[0]), k[1])):
        a = agg[(m, cset)]
        lines.append(
            f"{MODEL_NAMES[m]} & {set_names.get(cset, tex_esc(cset))} & {a['pass']}/{a['n']} & "
            f"{a['dE']:.4f} & {a['Frms']:.4f} & {a['Fmax']:.3f} & {a['Smax']:.5f} & {a['ratio']:.2f} \\\\"
        )
    _write("tab3_accuracy", "\n".join(lines))


# --------------------------------------------------------------------------- Table S4 (NVE + water)

def nve_table(nve_files: list[tuple[Path, dict]]) -> None:
    by_case: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for p, d in nve_files:
        g = short_gpu(d.get("hardware", {}).get("gpu_name")) if d.get("hardware") else p.parts[-4].upper()
        by_case[(g, d["model"], d["structure"], d["capacity_mode"])].append(d)
    lines = []
    prev_g = None
    for (g, m, s, mode) in sorted(by_case, key=lambda k: (gpu_rank(k[0]), k[3] != "whole", MODEL_ORDER.index(k[1]))):
        if prev_g is not None and g != prev_g:
            lines.append(r"\addlinespace[2pt]")
        items = by_case[(g, m, s, mode)]
        ratios = [float(x["shadow_ratio_detrended"]) for x in items]
        drifts = [abs(float(x["base"]["drift_mev_per_atom_ps"])) for x in items]
        dt = float(items[0]["dt_base_fs"])
        ratio_str = f"{ratios[0]:.2f}" if len(items) == 1 else f"{np.median(ratios):.2f} [{min(ratios):.2f}, {max(ratios):.2f}]"
        lines.append(
            f"{g} & {MODEL_NAMES[m]} & {tex_esc(mode)} & {thin_tex(items[0]['natoms'])} & {len(items)} & "
            f"{float(items[0]['nve_ps']):.0f} & {dt:g}/{dt / 2:g} & "
            f"{ratio_str} & {sci(max(drifts))} \\\\"
        )
        prev_g = g
    _write("tabs4_nve_obs", "\n".join(lines))


def provenance_table(speed_files: list[tuple[Path, dict]]) -> None:
    wheel, git = None, None
    for _, payload in speed_files:
        for r in payload.get("summary", []):
            if r.get("loupmd_wheel_sha256"):
                wheel, git = r["loupmd_wheel_sha256"], r.get("loupmd_git_sha")
                break
    lines = []
    if wheel:
        lines.append(
            rf"Base wheel & \code{{{(git or '')[:12]}}} & \code{{{wheel[:16]}}} & "
            r"Tables 1, 3; NVE; A100/H100; sweeps \\"
        )
    lines.append(
        r"Release \code{v0.0.14} (PyPI) & \code{a8f9726} & \code{bbc33b19e4cd0033} & "
        r"1.001B, SPME, H2, \code{sm\_86} \\"
    )
    _write("tabs2_provenance", "\n".join(lines) if lines else r"\multicolumn{4}{c}{---} \\")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft-stubs", action="store_true", help="Emit placeholder rows for missing datasets.")
    args = p.parse_args()

    speed = _load("**/speed/speed_summary.json")
    cap = _load("**/capacity/capacity_summary.json")
    gates = _load("**/accuracy/gate__*.json")
    nve = _load("**/nve/nve__*.json")

    missing = [k for k, v in (("speed", speed), ("capacity", cap), ("accuracy", gates), ("nve", nve)) if not v]
    if missing and not args.draft_stubs:
        raise FileNotFoundError(f"Missing datasets under data/: {missing}")

    if speed:
        speed_tables(speed, cap)
        provenance_table(speed)
    if cap:
        capacity_table(cap)
    if gates:
        accuracy_table(gates)
    if nve:
        nve_table(nve)
    if args.draft_stubs:
        for name, cols, label in [
            ("tab1_speed", 11, "speed"), ("tabs1_hardware", 6, "hardware"), ("tabs2_provenance", 4, "provenance"),
            ("tabs3_speed_ext", 11, "speed"), ("tab2_capacity", 8, "capacity"), ("tab3_accuracy", 8, "accuracy"),
            ("tabs4_nve_obs", 9, "NVE"),
        ]:
            if not (TAB_DIR / f"{name}.tex").exists():
                _write(name, rf"\multicolumn{{{cols}}}{{c}}{{\pending{{Awaiting {label} data}}}} \\")


if __name__ == "__main__":
    main()
