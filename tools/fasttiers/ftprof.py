"""Where an MD step's GPU time goes (plans/fast-tiers.md): the model's kernels against the neighbour list, the
per-step graph building, the integrator and the engine's glue.

  ftprof.py run --bundle B --sys water|sto --n N --dt FS [--warm 2000] [--steps 400]
      warm up at dt, then one cudaProfilerApi range of `steps` NVE steps (run under nsys --capture-range=cudaProfilerApi
      --cuda-graph-trace=node); prints one JSON line (rebuilds in the range, wall ms per step under the profiler).
  ftprof.py parse REP.sqlite STEPS META.json OUT.json
      per-kernel sums (tools/dev/student_census.py parse_trace) plus the grouping below.
  ftprof.py table OUT.json...    Markdown table of the groups.

Groups, by kernel name (the source file that defines it): neighbour-list rebuild (neighbors.cu / engine.cu list build),
skin check and step guards, per-step graph building (the active-edge compaction from the Verlet list), integrator,
engine glue (publication, results), GEMMs, ZBL, and the rest of the model (ilmlip*.cu).
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

GROUPS = [  # first match wins
    ("neighbour-list rebuild", r"wrap_and_bin|scatter_bins|count_neighbors|fill_neighbors|nl_commit|nl_reset|nl_cmp|"
                               r"max_degree|sum_degrees|sort_gather_rows|atom_order_keys|gather_rows_f64|rebuild_gate|"
                               r"copy_ints|nl_bin|nl_count|nl_fill|mark_ghost"),
    ("skin check, guards", r"check_skin|max_disp|max_displacement|strain_disp|rest_guard|guard_step"),
    ("graph building (active edges)", r"compact_active|compute_and_count_active|scatter_active_edges"),
    ("integrator", r"nve_|langevin_|kinetic_|momentum_|thermo_|scale_velocities|baoab|csvr|nhc_|mtk_|berendsen|"
                   r"rotate_step_disp"),
    ("engine glue", r"burst_|publish|results_out|io_gather|io_scatter"),
    ("scan / sort (cub)", r"cub::|DeviceScan|DeviceRadixSort|DeviceReduce|DeviceSelect"),
    ("model: GEMMs", r"gemm|cutlass|cublas|ampere_|sm80_|sm90_|tf32|xmma|gemv|splitK|splitk|Kernel2"),
    ("model: ZBL", r"zbl"),
]
MODEL_REST = "model: other kernels"


def group_of(name):
    base = name
    for g, rx in GROUPS:
        if re.search(rx, base):
            return g
    return MODEL_REST


def cmd_run(argv):
    import argparse
    import ctypes
    import numpy as np
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ftbench as fb
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--sys", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--warm", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=400)
    a = ap.parse_args(argv)
    T, _, skin, _ = fb.SYS[a.sys]
    at = fb.make_cell(a.sys, a.n)
    MaxwellBoltzmannDistribution(at, temperature_K=T, rng=np.random.default_rng(42))
    pos, vel, cell, Z, ms = fb.arrays(at)
    eng = fb.engine(a.bundle)
    eng.set_system(Z, ms, skin=skin)
    eng.set_state(pos, vel, cell)
    w = eng.run_nve(a.warm, dt_fs=a.dt)
    rt = ctypes.CDLL("libcudart.so.13")
    rt.cudaDeviceSynchronize()
    rt.cudaProfilerStart()
    t0 = time.perf_counter()
    st = eng.run_nve(a.steps, dt_fs=a.dt)
    rt.cudaDeviceSynchronize()
    wall = time.perf_counter() - t0
    rt.cudaProfilerStop()
    print(json.dumps(dict(kind="prof_run", bundle=Path(a.bundle).stem, sys=a.sys, N=len(at), dt=a.dt, skin=skin,
                          warm=a.warm, warm_rebuilds=w.rebuilds, steps=a.steps, rebuilds=st.rebuilds,
                          wall_ms_per_step_profiled=wall * 1e3 / a.steps, T_end=st.final_temperature_k)), flush=True)


def cmd_parse(rep, steps, meta, out):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from student_census import parse_trace
    r = parse_trace(rep, int(steps))
    m = json.loads([s for s in Path(meta).read_text().splitlines() if s.startswith('{"kind": "prof_run"')][-1])
    groups = {}
    for k in r["kernels"]:
        g = group_of(k["name"])
        d = groups.setdefault(g, dict(ms_per_step=0.0, launches_per_step=0.0, top=[]))
        d["ms_per_step"] += k["sum_ms_per_step"]
        d["launches_per_step"] += k["launches_per_step"]
        d["top"].append((k["name"][:120], round(k["sum_ms_per_step"], 5)))
    for d in groups.values():
        d["top"] = sorted(d["top"], key=lambda t: -t[1])[:6]
    res = dict(meta=m, kernel_sum_ms_per_step=r["kernel_sum_ms_per_step"],
               kernel_union_ms_per_step=r["kernel_union_ms_per_step"],
               gap_ms_per_step=r["inter_kernel_gap_ms_per_step"], launches_per_step=r["launches_per_step"],
               groups=groups, kernels=r["kernels"][:60])
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("meta", "kernel_sum_ms_per_step", "gap_ms_per_step")}))
    for g, d in sorted(groups.items(), key=lambda t: -t[1]["ms_per_step"]):
        print(f"  {g:32s} {d['ms_per_step'] * 1e6 / m['N']:8.3f} ns/atom-step  "
              f"{100 * d['ms_per_step'] / r['kernel_sum_ms_per_step']:5.1f}%  {d['launches_per_step']:7.2f} launches")


def cmd_table(paths):
    order = [g for g, _ in GROUPS[:6]] + ["model: GEMMs", "model: ZBL", MODEL_REST]
    rows = [json.loads(Path(p).read_text()) for p in paths]
    hdr = ["bundle", "N", "dt fs", "rebuild every", "kernel sum ns/atom", "gaps ns/atom"] + order + ["model share"]
    print("| " + " | ".join(hdr) + " |")
    print("| " + " | ".join(["---"] * 3 + ["---:"] * (len(hdr) - 3)) + " |")
    for r in rows:
        m, n = r["meta"], r["meta"]["N"]
        reb = f"{m['steps'] / m['rebuilds']:.0f} steps" if m["rebuilds"] else "never"
        cells = [m["bundle"], str(n), f"{m['dt']:g}", reb, f"{r['kernel_sum_ms_per_step'] * 1e6 / n:.2f}",
                 f"{r['gap_ms_per_step'] * 1e6 / n:.2f}"]
        for g in order:
            ms = r["groups"].get(g, {}).get("ms_per_step", 0.0)
            cells.append(f"{ms * 1e6 / n:.2f} ({100 * ms / r['kernel_sum_ms_per_step']:.0f}%)")
        model = sum(r["groups"].get(g, {}).get("ms_per_step", 0.0) for g in order if g.startswith("model"))
        cells.append(f"{100 * model / r['kernel_sum_ms_per_step']:.0f}%")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "run":
        cmd_run(sys.argv[2:])
    elif c == "parse":
        cmd_parse(*sys.argv[2:6])
    elif c == "table":
        cmd_table(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
