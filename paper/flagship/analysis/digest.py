"""Print a compact, verbatim digest of every landed benchmark dataset under data/.

Used only to read off exact numbers for prose; never edits data.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def rd_csv(p: Path) -> list[dict[str, str]]:
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x, d=3):
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "-"


def speed() -> None:
    print("=" * 30, "SPEED", "=" * 30)
    for p in sorted(DATA.glob("**/speed/speed_summary.csv")):
        print(f"--- {p.relative_to(DATA)}")
        for r in rd_csv(p):
            ok = r.get("n_trials_ok")
            print(
                f"{r['model']:13s} {r['structure']:12s} {r['natoms']:>6s} {r['engine']:22s} ok={ok} "
                f"ms={f(r.get('ms_per_step_median'),4)} us/at={f(r.get('us_per_atom_step_median'),4)} "
                f"ns/d={f(r.get('ns_per_day_median'),3)} iqr={f(r.get('ns_per_day_iqr'),3)} "
                f"spCuEq={f(r.get('speedup_vs_mace_cueq'),2)} spSXL={f(r.get('speedup_vs_symmetrix_xl'),2)} "
                f"spSym={f(r.get('speedup_vs_symmetrix_lammps'),2)} reb={r.get('rebuilds_median')} "
                f"T={f(r.get('final_temp_K_median'),1)} vram={f(r.get('nvml_peak_gib_median'),2)} "
                f"err={(r.get('last_error') or '')[:60]}"
            )


def capacity() -> None:
    print("=" * 30, "CAPACITY", "=" * 30)
    for p in sorted(DATA.glob("**/capacity/capacity_summary.csv")):
        print(f"--- {p.relative_to(DATA)}")
        rows = rd_csv(p)
        groups = defaultdict(list)
        for r in rows:
            groups[(r["model"], r["mode_requested"], r["workload"])].append(r)
        for (m, mode, wl), items in sorted(groups.items()):
            items.sort(key=lambda r: int(float(r.get("natoms") or r.get("size_target") or 0)))
            oks = [r for r in items if r["status"] == "ok"]
            bad = [r for r in items if r["status"] != "ok"]
            mx = oks[-1] if oks else None
            print(
                f"{m:13s} {mode:26s} {wl:6s} n_ok={len(oks)} max_ok="
                f"{mx['natoms'] if mx else '-'} us/at={f(mx and mx.get('us_per_atom_step'),3)} "
                f"vram={f(mx and mx.get('nvml_peak_gib'),2)} rss={f(mx and mx.get('host_peak_rss_gib'),2)} "
                f"setup={f(mx and mx.get('setup_plus_first_s'),1)} plan={mx and mx.get('plan_mode')} "
                f"hs={mx and mx.get('executed_host_state')} wf={mx and mx.get('executed_wavefront')} "
                f"fails={[ (b.get('natoms') or b.get('size_target'), b['status']) for b in bad][:4]}"
            )
            if m == "omat0-medium" and mode == "loupmd_auto":
                for r in oks:
                    print(
                        f"    N={r['natoms']:>10s} us/at={f(r.get('us_per_atom_step'),3)} "
                        f"ns/d={f(r.get('ns_per_day'),4)} vram={f(r.get('nvml_peak_gib'),2)} "
                        f"rss={f(r.get('host_peak_rss_gib'),2)} plan={r.get('plan_mode')} "
                        f"hs={r.get('executed_host_state')} hl={r.get('executed_host_lists')} "
                        f"wf={r.get('executed_wavefront')} cap={r.get('receivers')} tiles={r.get('tiles')} "
                        f"setup={f(r.get('setup_plus_first_s'),1)} wl={wl}"
                    )
    for p in sorted(DATA.glob("**/capacity/orientation_summary.csv")):
        print(f"--- {p.relative_to(DATA)}")
        for r in rd_csv(p):
            print(
                f"{r['geometry']:20s} {r['axis_order']:5s} occ_first={r['is_occupied_span_first']} "
                f"box_first={r['is_longest_box_first']} mode={r['mode_executed']} L0={f(r['rotated_L0_A'],1)} "
                f"S0={f(r['rotated_S0_A'],1)} tiles={r['tiles']} vram={f(r['nvml_peak_gib'],3)} "
                f"int={f(r['internal_peak_gib'],3)} ms={f(r['steady_call_ms'],1)} st={r['status']}"
            )


def accuracy() -> None:
    print("=" * 30, "ACCURACY", "=" * 30)
    for p in sorted(DATA.glob("**/accuracy/gate__*.json")):
        d = json.loads(p.read_text())
        c = d.get("configs", [])
        if not c:
            continue
        print(
            f"{p.parent.parent.parent.name:5s} {d['model']:13s} {d['config_set']:13s} {d['variant']:9s} "
            f"pass={d['all_passed']} n={len(c)} dE={max(x['dE_meV_per_atom'] for x in c):.4f} "
            f"Frms={max(x['dF_rms_meV_per_A'] for x in c):.4f} Fmax={max(x['dF_max_meV_per_A'] for x in c):.4f} "
            f"Smax={max(x['dS_max_meV_per_A3'] for x in c):.5f} "
            f"rE={max(x['dE_ratio'] for x in c):.2f} rF={max(x['dF_ratio'] for x in c):.2f} "
            f"rS={max(x['dS_ratio'] for x in c):.2f} "
            f"Fbias={max(abs(x['dF_mean_signed_meV_per_A']) for x in c):.5f} "
            f"fails={[x['config'] for x in c if not x['passed_3x_gate']]}"
        )
    for p in sorted(DATA.glob("**/accuracy/refs/polar*.meta.json")):
        d = json.loads(p.read_text())
        rep = d.get("polar_upstream_stress_bug_fd") or []
        if rep:
            mx = max(r["upstream_autograd_vs_fd_max_eV_A3"] for r in rep)
            conv = [r["fd_h_convergence_max_eV_A3"] for r in rep if r.get("fd_h_convergence_max_eV_A3") is not None]
            print(f"FDBUG {p.parent.parent.parent.parent.name} {p.stem}: max|autograd-FD|={mx:.4e} eV/A3 conv={conv}")


def nve() -> None:
    print("=" * 30, "NVE", "=" * 30)
    for p in sorted(DATA.glob("**/nve/nve__*.json")):
        d = json.loads(p.read_text())
        b, h = d["base"], d["half"]
        print(
            f"{p.parts[-4]:5s} {d['model']:13s} {d['structure']:12s} {d['capacity_mode']:9s} s={d['seed']} "
            f"dt={d['dt_base_fs']} ps={d['nve_ps']} ratio_det={d['shadow_ratio_detrended']:.3f} "
            f"ratio_raw={d['shadow_ratio_raw']:.3f} drift={b['drift_mev_per_atom_ps']:.2e}/{h['drift_mev_per_atom_ps']:.2e} "
            f"std={b['std_etot_detrended_mev_per_atom']:.2e}/{h['std_etot_detrended_mev_per_atom']:.2e} "
            f"T={b['mean_temp_K']:.1f} reb={b['rebuilds']}/{h['rebuilds']} dang={b['dangerous_builds']} "
            f"ms={b['ms_per_step']:.3f}"
        )


def water() -> None:
    print("=" * 30, "WATER / LARGE", "=" * 30)
    for p in sorted(DATA.glob("**/water_obs/water_obs__*.json")):
        d = json.loads(p.read_text())
        keys = [
            "model", "npt_ps", "npt_discard_ps", "prod_ps", "density_mean_g_cm3", "density_sem_g_cm3",
            "g_OO_first_peak_r_A", "g_OO_first_peak_height", "g_OO_first_min_r_A", "g_OO_coordination_number",
            "D_PBC_1e9_m2_s", "D_PBC_sem_1e9_m2_s", "D_inf_1e9_m2_s", "prod_mean_temp_K", "prod_drift_mev_per_atom_ps",
        ]
        print(p.relative_to(DATA), {k: d.get(k) for k in keys})
    for p in sorted(DATA.glob("**/large_md/large_md__*.json")):
        d = json.loads(p.read_text())
        keys = [
            "model", "natoms", "ensemble", "capacity_mode", "total_ps", "dt_fs", "ms_per_step", "ns_per_day",
            "rebuilds", "mean_temp_K", "final_temp_K", "drift_mev_per_atom_ps", "nvml_peak_gib", "host_peak_rss_gib",
        ]
        print(p.relative_to(DATA), {k: d.get(k) for k in keys})


if __name__ == "__main__":
    speed()
    capacity()
    accuracy()
    nve()
    water()
