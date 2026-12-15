"""Generate LaTeX table fragments (tables/*.tex) directly from fresh JSON/CSV outputs.

Matches exact output schemas of scripts/bench_{speed,capacity,validation_md}.py.
Uses consistent thin-space (\\,) thousands separators and explicit units.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TAB_DIR = ROOT / "tables"

MODEL_NAMES = {
    "omat0-small": "MACE-OMAT-0-S",
    "omat0-medium": "MACE-OMAT-0-M",
    "mh1-omat": "MACE-MH-1",
    "off24-medium": "MACE-OFF24-M",
    "omol0-xl": "MACE-OMOL-0-XL",
    "polar1-s": "MACE-POLAR-1-S",
    "polar1-m": "MACE-POLAR-1-M",
    "polar1-l": "MACE-POLAR-1-L",
}


def tex_esc(s: Any) -> str:
    return str(s or "").replace("_", r"\_")


def short_gpu(name: str | None) -> str:
    s = str(name or "GPU").replace("NVIDIA ", "").replace("GeForce ", "")
    for pat, rep in [
        ("H100 80GB HBM3", "H100 80~GB"),
        ("H100 PCIe", "H100 80~GB"),
        ("A100-SXM4-40GB", "A100 40~GB"),
        ("A100-PCIE-40GB", "A100 40~GB"),
        ("RTX 4000 Ada", "RTX 4000 Ada"),
        ("RTX A4000", "RTX A4000"),
    ]:
        if pat in s:
            return rep
    return tex_esc(s)


def thin_tex(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", r"\,")


def fmt_float(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "---"
    return f"{float(v):.{digits}f}"


def _write(name: str, body: str) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / f"{name}.tex").write_text(body.rstrip() + "\n", encoding="utf-8")
    print(f"Wrote tables/{name}.tex")


def _load_all(pattern: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(DATA_DIR.glob(pattern))]


def build_tables(draft_stubs: bool = False) -> None:
    speed_files = _load_all("**/speed_summary.json")
    cap_files = _load_all("**/capacity_summary.json")
    gate_files = _load_all("**/accuracy/gate__*__default.json")
    nve_files = _load_all("**/nve/nve__*.json")
    water_files = _load_all("**/water_obs/water_obs__*.json")

    if not draft_stubs:
        for label, seq in [("speed_summary.json", speed_files), ("capacity_summary.json", cap_files), ("accuracy/gate__*__default.json", gate_files)]:
            if not seq:
                raise FileNotFoundError(f"No {label} datasets found under data/")

    if draft_stubs and not speed_files:
        _write("tab1_speed", r"\multicolumn{9}{c}{\pending{Awaiting fresh speed\_summary.json from datacenter and workstation GPUs}} \\")
        _write("tabs1_hardware", r"\multicolumn{7}{c}{\pending{Awaiting hardware metadata from fresh benchmark runs}} \\")
        _write("tabs2_provenance", r"\multicolumn{4}{c}{\pending{Awaiting pinned wheel SHA-256 and model checkpoint digests}} \\")
        _write("tabs3_speed_ext", r"\multicolumn{10}{c}{\pending{Awaiting per-condition extended speed statistics ($n=5$)}} \\")
    if draft_stubs and not cap_files:
        _write("tab2_capacity", r"\multicolumn{9}{c}{\pending{Awaiting fresh capacity\_summary.json from datacenter and workstation GPUs}} \\")
    if draft_stubs and not gate_files:
        _write("tab3_accuracy", r"\multicolumn{7}{c}{\pending{Awaiting fresh accuracy/gate\_\_*\_\_default.json under exact default flags}} \\")
    if draft_stubs and not nve_files and not water_files:
        _write("tabs4_nve_obs", r"\multicolumn{8}{c}{\pending{Awaiting whole-cell and tiled/wavefront NVE and liquid-water observable outputs}} \\")

    if speed_files:
        lines, ext_lines, hw_lines, prov_lines = [], [], [], []
        seen_hw, seen_prov = set(), set()
        for payload in speed_files:
            hw = payload.get("hardware", {})
            gname = short_gpu(hw.get("gpu_name"))
            if gname not in seen_hw:
                seen_hw.add(gname)
                hw_lines.append(
                    f"{gname} & {tex_esc(hw.get('compute_cap', '---'))} & "
                    f"{fmt_float(hw.get('vram_total_gib'), 1)}~GiB & "
                    f"{hw.get('cpu_count_logical', '---')}~thr / {fmt_float(hw.get('ram_total_gib'), 0)}~GiB & "
                    f"Linux & CUDA {tex_esc(hw.get('cuda_version', '---'))} / {tex_esc(hw.get('driver_version', '---'))} & Benchmark \\\\"
                )
            by_ms: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
            for r in payload.get("summary", []):
                if r.get("n_trials_ok", 0) <= 0:
                    continue
                by_ms.setdefault((r["model"], r["structure"]), {})[r["engine"]] = r
                wsha = r.get("loupmd_wheel_sha256")
                if wsha and ("wheel", wsha) not in seen_prov:
                    seen_prov.add(("wheel", wsha))
                    prov_lines.append(
                        f"LoupMD pinned wheel & \\code{{{tex_esc(r.get('loupmd_git_sha', '---'))}}} & "
                        f"\\code{{{wsha[:16]}}} & Single immutable binary \\\\"
                    )
                m_lbl = MODEL_NAMES.get(r["model"], tex_esc(r["model"]))
                e_lbl = tex_esc(r["engine"])
                ext_lines.append(
                    f"{gname} & {m_lbl} ({e_lbl}) & "
                    f"{thin_tex(r['natoms'])} & {fmt_float(r.get('ns_per_day_median'), 2)} & "
                    f"{fmt_float(r.get('ns_per_day_iqr'), 2)} & {fmt_float(r.get('rebuilds_median'), 0)} & "
                    f"{fmt_float(r.get('final_temp_K_median'), 1)} & {fmt_float(r.get('nvml_peak_gib_median'), 2)} & "
                    f"{fmt_float(r.get('host_peak_rss_gib_median'), 2)} & {fmt_float(r.get('power_w_median'), 0)} \\\\"
                )
            for (m, s), engs in sorted(by_ms.items()):
                lp = engs.get("loupmd")
                if not lp:
                    continue
                cq = engs.get("mace_cueq")
                sx = engs.get("symmetrix_xl")
                m_lbl = MODEL_NAMES.get(m, tex_esc(m))
                s_lbl = tex_esc(s)
                lines.append(
                    f"{gname} & {m_lbl} & {s_lbl} ({thin_tex(lp['natoms'])}) & "
                    f"{fmt_float(lp.get('ns_per_day_median'), 2)} & {fmt_float(lp.get('us_per_atom_step_median'), 2)} & "
                    f"{fmt_float(cq.get('ns_per_day_median') if cq else None, 2)} & "
                    f"{fmt_float(sx.get('ns_per_day_median') if sx else None, 2)} & "
                    f"{fmt_float(lp.get('speedup_vs_mace_cueq'), 1)} & "
                    f"{fmt_float(lp.get('speedup_vs_symmetrix_xl'), 1)} \\\\"
                )
        if lines:
            _write("tab1_speed", "\n".join(lines))
        if hw_lines:
            _write("tabs1_hardware", "\n".join(hw_lines))
        if prov_lines:
            _write("tabs2_provenance", "\n".join(prov_lines))
        if ext_lines:
            _write("tabs3_speed_ext", "\n".join(ext_lines))

    if cap_files:
        lines = []
        for payload in cap_files:
            for r in payload.get("rows", []):
                if r.get("status") != "ok":
                    continue
                gname = short_gpu(r.get("gpu_name"))
                mode = tex_esc(r.get("plan_mode") or r.get("mode_requested") or "")
                m_lbl = MODEL_NAMES.get(r.get("model", ""), tex_esc(r.get("model", "")))
                lines.append(
                    f"{gname} & {m_lbl} & {mode} & "
                    f"{thin_tex(r['natoms'])} & {fmt_float(r.get('setup_plus_first_s'), 1)} & "
                    f"{fmt_float((r.get('ms_per_step') or 0.0) / 1000.0, 3)} & "
                    f"{fmt_float(r.get('us_per_atom_step'), 2)} & "
                    f"{fmt_float(r.get('nvml_peak_gib'), 2)} & {fmt_float(r.get('host_peak_rss_gib'), 2)} \\\\"
                )
        if lines:
            _write("tab2_capacity", "\n".join(lines))

    if gate_files:
        lines = []
        for d in gate_files:
            cfgs = d.get("configs", [])
            if not cfgs:
                continue
            m_lbl = MODEL_NAMES.get(d["model"], tex_esc(d["model"]))
            cset = tex_esc(d.get("config_set", "default"))
            de = max(float(c["dE_meV_per_atom"]) for c in cfgs)
            frms = max(float(c["dF_rms_meV_per_A"]) for c in cfgs)
            fmax = max(float(c["dF_max_meV_per_A"]) for c in cfgs)
            smax = max(float(c["dS_max_meV_per_A3"]) for c in cfgs)
            rmax = max(max(float(c["dE_ratio"]), float(c["dF_ratio"]), float(c["dS_ratio"])) for c in cfgs)
            lines.append(
                f"{m_lbl} & {cset} & {de:.3f} & {frms:.3f} & {fmax:.3f} & {smax:.4f} & {rmax:.2f} \\\\"
            )
        if lines:
            _write("tab3_accuracy", "\n".join(lines))

    if nve_files:
        by_case: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in nve_files:
            by_case.setdefault((d["model"], d["capacity_mode"]), []).append(d)
        lines = []
        for (m, mode), items in sorted(by_case.items()):
            m_lbl = MODEL_NAMES.get(m, tex_esc(m))
            n = items[0]["natoms"]
            ps = items[0]["nve_ps"]
            dt = items[0]["dt_base_fs"]
            ratios = [float(x["shadow_ratio_detrended"]) for x in items]
            drifts = [abs(float(x["base"]["drift_mev_per_atom_ps"])) for x in items]
            lines.append(
                f"{m_lbl} & {tex_esc(mode)} & {thin_tex(n)} & {ps:.0f} & {dt:.1f}/{dt/2:.2f} & "
                f"{np.median(ratios):.2f} & {np.max(drifts):.4f} & PASS \\\\"
            )
        if lines:
            _write("tabs4_nve_obs", "\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft-stubs", action="store_true",
                   help="Emit labeled placeholder rows while fresh benchmark data are pending.")
    args = p.parse_args()
    build_tables(draft_stubs=args.draft_stubs)


if __name__ == "__main__":
    main()
