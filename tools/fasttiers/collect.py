"""Tables for plans/fast-tiers.md from an ftjob.sh output folder (eval / md / blocks / mts / speed JSONL).

usage: python collect.py OUT_DIR   (prints Markdown)
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = {"water": "W0", "sto": "S0d"}
ORDER = ["W0", "W0b", "W0_F", "WLa", "WLb", "W1a", "W1b", "W1c", "S0d", "S0", "S0d_F", "SLa", "SLb", "S1a", "S1b", "S1c"]


def rows(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def key(b):
    return ORDER.index(b) if b in ORDER else 99


def f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def rdf_delta(a, b):
    """max |g_a - g_b| and the integral of |g_a - g_b| dr over the pairs both have (same bins)."""
    if not a or not b or "rdf" not in a or "rdf" not in b:
        return None, None
    r = np.array(a["rdf_r"])
    dr = r[1] - r[0]
    mx, integ = 0.0, 0.0
    for k in a["rdf"]:
        if k in b["rdf"]:
            d = np.abs(np.array(a["rdf"][k]) - np.array(b["rdf"][k]))
            mx = max(mx, float(d.max()))
            integ = max(integ, float(d.sum() * dr))
    return mx, integ


def peak(res, pair):
    if not res or "rdf" not in res or pair not in res["rdf"]:
        return None, None
    r, g = np.array(res["rdf_r"]), np.array(res["rdf"][pair])
    i = int(np.argmax(g))
    return float(r[i]), float(g[i])


def main():
    o = Path(sys.argv[1])
    print("### Accuracy (engine, held-out frames)\n")
    ev = rows(o / "eval.jsonl")
    print("| Student | set | frames | E RMSE meV/atom | E RMSE centred | F RMSE meV/A | F max err eV/A | S RMSE meV/A^3 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(ev, key=lambda r: (key(r["bundle"]), r["set"])):
        print(f"| {r['bundle']} | {r['set']} | {r['frames']} | {f(r['E_rmse_meV_at'], 2)} | {f(r['E_rmse_centred_meV_at'], 2)} "
              f"| {f(r['F_rmse_meV_A'])} | {f(r['F_maxerr_eV_A'], 2)} | {f(r.get('S_rmse_meV_A3'), 3)} |")

    print("\n### MD (NVE after Langevin equilibration; RDF difference against the baseline)\n")
    md = rows(o / "md.jsonl")
    base = {}
    for r in md:
        if r["bundle"] == BASE[r["sys"]]:
            base[(r["sys"], r.get("tag", ""))] = r
    print("| Student | sys | T K | N | dt fs | NVE ps | blown at | drift meV/atom/ps | E_tot std meV/atom | T mean | "
          "max dg | int dg dr | first peak (pair: r, g) |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in sorted(md, key=lambda r: (r["sys"], r.get("tag", ""), key(r["bundle"]))):
        b = base.get((r["sys"], r.get("tag", "")))
        mx, integ = rdf_delta(r, b) if b is not r else (0.0, 0.0)
        pair = "O-H" if r["sys"] == "water" else "Ti-O"
        pr, pg = peak(r, pair)
        print(f"| {r['bundle']} | {r['sys']} | {f(r.get('T'), 0)} | {r['N']} | {r['dt']} | {r['nve_ps']} | "
              f"{r.get('blown_at_step') or '-'} | {f(r.get('drift_meV_at_ps'), 3)} | {f(r.get('E_tot_std_meV_at'), 3)} | "
              f"{f(r.get('T_mean'), 0)} | {f(mx, 3)} | {f(integ, 3)} | {pair}: {f(pr, 2)}, {f(pg, 2)} |")

    print("\n### Stability blocks (Langevin, fresh velocities per block)\n")
    print("| Student | sys | N | T K | blocks x ps | blown | onsets (steps) |")
    print("| --- | --- | ---: | ---: | --- | ---: | --- |")
    for r in sorted(rows(o / "blocks.jsonl"), key=lambda r: (r["sys"], key(r["bundle"]))):
        print(f"| {r['bundle']} | {r['sys']} | {r['N']} | {r['T']:.0f} | {r['blocks']} x {r['ps']} | {r['blown']} | "
              f"{r['onsets'] or '-'} |")

    print("\n### Impulse MTS (PyTorch integrator, engine forces)\n")
    mts = rows(o / "mts.jsonl")
    ref = {}
    for r in mts:
        if r["M"] == 1 and (r["sys"] not in ref or r["dt"] < ref[r["sys"]]["dt"]):
            ref[r["sys"]] = r
    print("| Student | M | dt fs | outer dt fs | ps | blown at | drift meV/atom/ps | E_tot std meV/atom | T mean | max dg vs M=1 | "
          "int dg dr |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in mts:
        b = ref.get(r["sys"])
        mx, integ = rdf_delta(r, b) if b is not r else (0.0, 0.0)
        print(f"| {r['bundle']} | {r['M']} | {r['dt']} | {r['outer_dt']} | {r['ps']} | {r.get('blown_at_step') or '-'} | "
              f"{f(r.get('drift_meV_at_ps'), 3)} | {f(r.get('E_tot_std_meV_at'), 3)} | {f(r.get('T_mean'), 0)} | "
              f"{f(mx, 3)} | {f(integ, 3)} |")

    print("\n### Sustained NVE step (dt 1e-4 fs, fresh plan cache per run)\n")
    sp = rows(o / "speed.jsonl")
    g = defaultdict(list)
    for r in sp:
        g[(r["sys"], r["N"], r["bundle"])].append(r["sus_ns_at"])
    print("| sys | N | Student | runs | ns/atom-step (median) | spread % | x faster than baseline |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
    med = {k: statistics.median(v) for k, v in g.items()}
    for (s, n, b) in sorted(g, key=lambda k: (k[0], k[1], key(k[2]))):
        v = g[(s, n, b)]
        bm = med.get((s, n, BASE[s]))
        sprd = (max(v) - min(v)) / statistics.median(v) * 100 if len(v) > 1 else 0.0
        print(f"| {s} | {n} | {b} | {len(v)} | {med[(s, n, b)]:.2f} | {sprd:.1f} | "
              f"{(bm / med[(s, n, b)]) if bm else float('nan'):.2f} |")
    print("\nImpulse MTS cost per step from these (C_full + (M - 1) C_F) / M (an estimate built from measured parts):\n")
    print("| sys | N | M | ns/atom-step | x faster than baseline at the same dt |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for (s, n, b) in sorted(g):
        if b != BASE[s] or (s, n, f"{b}_F") not in med:
            continue
        cf, cF = med[(s, n, b)], med[(s, n, f"{b}_F")]
        for M in (2, 3, 4):
            c = (cf + (M - 1) * cF) / M
            print(f"| {s} | {n} | {M} | {c:.2f} | {cf / c:.2f} |")


if __name__ == "__main__":
    main()
