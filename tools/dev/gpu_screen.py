#!/usr/bin/env python3
"""Per-GPU screen of the engine's GPU-dependent defaults: MD step time of each configuration (a set of LOUP_*
switches) against the GPU's defaults, on prepared bundles, every run in a process of its own with an empty plan
folder, in A B ... B A order.

  python gpu_screen.py prepare OUT_DIR            export the cases' bundles and structures (needs torch + mace)
  python gpu_screen.py run CASE_DIR OUT.jsonl [--rounds 2] [--cases a,b] [--configs x,y] [--steps 256]
  python gpu_screen.py child BUNDLE STRUCTURE.extxyz STEPS      (one timing; what `run` starts)
  python gpu_screen.py summary OUT.jsonl [...]

`run` needs only loupmd (a wheel install) and the case folder: no torch, no MACE checkpoints. The configurations
are each switch set to the value this GPU does not take by default (DEFAULTS mirrors src/engine.cu, generic.cu,
polar.cu at the time of writing), the tensor-core cubins this GPU could load, and "tuned_all" / "plain_all" (every
GPU-gated switch on / off). A configuration whose switches equal the GPU's defaults is skipped (base covers it).
Accuracy is not checked here: a configuration adopted for a GPU is gated with tools/dev/test_gate.py there.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# (label, model file, head, system, long-range[, MD steps per timed block; default --steps])
CASES = [
    ("omat0m_sto", "mace-omat-0-medium.model", None, "srtio3", False),
    ("omat0m_nbcl5", "mace-omat-0-medium.model", None, "nbcl5", False),
    ("omat0s_sto", "mace-omat-0-small.model", None, "srtio3", False),
    ("mp0b3_sto", "mace-mp-0b3-medium.model", None, "srtio3", False),
    ("mh1_nbcl5", "mace-mh-1.model", "matpes_r2scan", "nbcl5", False),
    ("off23m_water", "MACE-OFF23_medium.model", None, "water", False),
    ("off23l_water216", "MACE-OFF23_large.model", None, "water216", False),
    ("polar1m_nacl216", "MACE-POLAR-1-M.model", None, "nacl216", True),
    # MACE-POLAR-1 beyond NaCl216 (plans/exact-kernels-a-c.md step 1): the screens of 9 December timed only that cell
    ("polar1m_nbcl5", "MACE-POLAR-1-M.model", None, "nbcl5", True),
    ("polar1m_nacl4096", "MACE-POLAR-1-M.model", None, "nacl4096", True, 64),
    ("polar1m_nacl13824", "MACE-POLAR-1-M.model", None, "nacl13824", True, 32),
    ("polar1s_nacl216", "MACE-POLAR-1-S.model", None, "nacl216", True),
    ("polar1s_nacl4096", "MACE-POLAR-1-S.model", None, "nacl4096", True, 64),
    ("polar1l_nacl216", "MACE-POLAR-1-L.model", None, "nacl216", True),
    ("polar1l_nacl4096", "MACE-POLAR-1-L.model", None, "nacl4096", True, 64),
]

TUNED_CC = {120, 89, 86}
TUNED_GENERIC = TUNED_CC | {80}
FOLDS = {120, 80, 86, 89}
NB_GROUPS = {120, 80, 89, 86, 100}
POLAR_FOLD = {120, 80, 86, 89, 90, 100}
POLAR_H2_LR = {120, 80, 86, 89}  # the head's part of LOUP_POLAR_H2 (P.h2_row, src/polar.cu)
POLAR_H2_BB = {120, 86, 89}  # the backbone's (GenericModel::setup_polar_h2, src/generic.cu; since 11 Dec)
POLAR_MESH_FP32 = {120, 86, 89}  # the FP32 k-space mesh (src/polar.cu; since 11 Dec)


def defaults(cc: int, lr: bool) -> dict[str, str]:
    """The value each GPU-gated switch takes on compute capability ``cc`` (major * 10 + minor) by default."""
    on = lambda b: "1" if b else "0"  # noqa: E731
    d = {
        "LOUP_W2T_HALF": on(cc in TUNED_GENERIC and not lr),
        "LOUP_LIN_HALF": on(cc in TUNED_GENERIC | {90, 100} and not lr),
        "LOUP_W2F_HALF": on(cc in TUNED_GENERIC and not lr),
        "LOUP_SPECIES_TABLES": on(cc in (TUNED_GENERIC if lr else FOLDS)),
        "LOUP_CONV_TUNE": on(cc in (TUNED_CC if lr else TUNED_GENERIC)),
        "LOUP_OWN_EXT": on(cc in TUNED_CC or (lr and cc in (90, 100))),
        "LOUP_NB_GROUPS": on(cc in NB_GROUPS),
        "LOUP_GATE_FWD_L1": "0",
        "LOUP_GATE_FWD_L0": "1" if cc in TUNED_CC else "2",
        "LOUP_NL_ONEPASS": "0",
    }
    if lr:  # LOUP_POLAR_H2's two parts; a long-range model takes W2T / W2F halves only at 1 with the backbone's on
        d["LOUP_POLAR_H2_LR"] = on(cc in POLAR_H2_LR)
        d["LOUP_POLAR_H2_BB"] = on(cc in POLAR_H2_BB)
        d["LOUP_POLAR_FOLD"] = on(cc in POLAR_FOLD)
        d["LOUP_POLAR_MESH_FP32"] = on(cc in POLAR_MESH_FP32)
        d["LOUP_POLAR_HFOLD"] = "3" if cc in TUNED_GENERIC else "0"
    else:  # the chain fold: short-range models only
        d["LOUP_CHAIN_FOLD"] = on(cc in FOLDS | {90, 100})
    return d


def flips(cc: int, lr: bool) -> dict[str, dict[str, str]]:
    """Each switch at its other value(s); tuned_all / plain_all."""
    d = defaults(cc, lr)
    out = {}
    for k, v in d.items():
        alts = {"LOUP_GATE_FWD_L1": ["0", "1", "2"], "LOUP_GATE_FWD_L0": ["1", "2"],
                "LOUP_POLAR_HFOLD": ["0", "3"]}.get(k, ["0", "1"])
        for a in alts:
            if a != v:
                out[f"{k.removeprefix('LOUP_').lower()}={a}"] = {k: a}
    tuned = {k: ("3" if k == "LOUP_POLAR_HFOLD" else "1") for k in d if k != "LOUP_NL_ONEPASS"}
    tuned["LOUP_GATE_FWD_L0"] = "1"
    plain = {k: ("2" if k == "LOUP_GATE_FWD_L0" else "0") for k in d}
    for name, cfg in (("tuned_all", tuned), ("plain_all", plain)):
        if any(d.get(k) != v for k, v in cfg.items()):
            out[name] = cfg
    if lr:  # LOUP_POLAR_H2's four combinations and the row threshold (default 128) of the parts that are on
        for lr_on in "01":
            for bb_on in "01":
                cfg = {"LOUP_POLAR_H2_LR": lr_on, "LOUP_POLAR_H2_BB": bb_on}
                if any(d[k] != v for k, v in cfg.items()) and {**d, **cfg} not in [{**d, **o} for o in out.values()]:
                    out[f"polar_h2_lr{lr_on}_bb{bb_on}"] = cfg
        for mm in ("512", "2048"):
            if "1" in (d["LOUP_POLAR_H2_LR"], d["LOUP_POLAR_H2_BB"]):
                out[f"polar_h2_minm={mm}"] = {"LOUP_POLAR_H2_MINM": mm}
            out[f"polar_h2_both_minm={mm}"] = {"LOUP_POLAR_H2_LR": "1", "LOUP_POLAR_H2_BB": "1",
                                               "LOUP_POLAR_H2_MINM": mm}
    return out


def cubin_configs(cc: int, cubins: Path) -> dict[str, dict[str, str]]:
    """The tensor-core GEMM cubins this GPU can load besides its default one, and none at all."""
    names = {80: ["tf32x3_hyb_sm80.cubin", "gemm_tc_hyb_sm80.cubin"], 86: ["tf32x3_hyb_sm80.cubin", "gemm_tc_hyb_sm80.cubin"],
             89: ["tf32x3_hyb_sm80.cubin", "gemm_tc_hyb_sm80.cubin"],
             90: ["tf32x3_hyb_sm90.cubin", "gemm_tc_hyb_sm90.cubin"],
             100: ["gemm_tc_hyb_sm100.cubin", "gemm_tc_hyb_sm100_t3.cubin"],
             120: ["tf32x3_hyb_sm120.cubin", "gemm_tc_hyb_sm120.cubin"]}.get(cc, [])
    default = {80: "gemm_tc_hyb_sm80.cubin", 90: "tf32x3_hyb_sm90.cubin", 100: "gemm_tc_hyb_sm100.cubin",
               120: "tf32x3_hyb_sm120.cubin"}.get(cc, "tf32x3_hyb_sm80.cubin")
    out = {"no_hybrid": {"LOUP_NO_HYBRID": "1"}}
    for n in names:
        if n != default and (cubins / n).is_file():
            out[f"cubin={n.removesuffix('.cubin')}"] = {"LOUP_HYBRID_CUBIN": str(cubins / n)}
    return out


def gpu_info() -> dict:
    q = "name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"],
                       capture_output=True, text=True)
    vals = [v.strip() for v in r.stdout.strip().split(",")]
    keys = q.split(",")
    info = dict(zip(keys, vals))
    info["cc"] = int(round(float(info.get("compute_cap", "0")) * 10))
    return info


# ----------------------------------------------------------------------------------------------------------- child
def child(bundle: str, structure: str, steps: int) -> None:
    import numpy as np
    from ase.io import read
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    from loupmd import LoupEngine

    at = read(structure)
    MaxwellBoltzmannDistribution(at, temperature_K=300.0, rng=np.random.default_rng(42))
    eng = LoupEngine(bundle, device_id=0)
    eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=0.5)
    eng.set_state(at.positions, at.get_velocities(), at.cell.array)
    t0 = time.perf_counter()
    eng.run_langevin(100, dt_fs=1.0, temp_k=300.0, friction_per_fs=0.01, seed=1)
    warm_s = time.perf_counter() - t0
    samples = _clock_sampler()
    runs = [eng.run_langevin(steps, dt_fs=1.0, temp_k=300.0, friction_per_fs=0.01, seed=b + 2) for b in range(6)]
    clocks = samples()
    T = runs[-1].final_temperature_k
    print(json.dumps({"ms": statistics.median(r.step_ms for r in runs), "ms_runs": [r.step_ms for r in runs],
                      "T": T, "stable": bool(np.isfinite(T) and T < 3000), "n_atoms": len(at), "warm_s": warm_s,
                      "rebuilds": sum(r.rebuilds for r in runs), **clocks}))


def _clock_sampler():
    """SM clock and power during the timed runs, sampled by NVML in a thread (empty without pynvml)."""
    try:
        import threading

        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        return lambda: {}
    sm, pw, stop = [], [], threading.Event()

    def loop():
        while not stop.is_set():
            try:
                sm.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
                pw.append(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0)
            except Exception:
                pass
            stop.wait(0.2)

    th = threading.Thread(target=loop, daemon=True)
    th.start()

    def done():
        stop.set()
        th.join()
        if not sm:
            return {}
        return {"sm_mhz": statistics.median(sm), "power_w": statistics.median(pw)}

    return done


# ------------------------------------------------------------------------------------------------------------- run
def run(case_dir: Path, out: Path, rounds: int, only_cases, only_configs, steps: int) -> None:
    manifest = json.loads((case_dir / "cases.json").read_text())
    info = gpu_info()
    cc = info["cc"]
    lib = os.environ.get("LOUP_LIB", "")
    print(f"GPU {info.get('name')} cc {cc}; library {lib or '(package)'}", flush=True)
    for case in manifest["cases"]:
        if only_cases and case["label"] not in only_cases:
            continue
        case_steps = int(case.get("steps") or steps)
        configs = {"base": {}}
        configs.update(flips(cc, case["lr"]))
        configs.update(cubin_configs(cc, case_dir / "cubins"))
        if only_configs:
            configs = {k: v for k, v in configs.items() if k == "base" or k in only_configs}
        names = list(configs)
        for r in range(rounds):
            order = names if r % 2 == 0 else names[::-1]
            for name in order:
                env = dict(os.environ)
                env.update(configs[name])
                with tempfile.TemporaryDirectory(prefix="loup_screen_") as cache:
                    env["LOUP_CACHE_DIR"] = cache
                    t0 = time.time()
                    p = subprocess.run([sys.executable, __file__, "child", str(case_dir / case["bundle"]),
                                        str(case_dir / case["structure"]), str(case_steps)],
                                       env=env, capture_output=True, text=True, timeout=1800)
                row = {"gpu": info.get("name"), "cc": cc, "case": case["label"], "config": name,
                       "env": configs[name], "round": r, "wall_s": round(time.time() - t0, 1),
                       "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
                try:
                    row.update(json.loads(p.stdout.strip().splitlines()[-1]))
                except (IndexError, json.JSONDecodeError):
                    row["error"] = (p.stderr or p.stdout)[-1500:]
                with out.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"{case['label']:18s} {name:32s} r{r} "
                      + (f"{row['ms']:8.3f} ms/step {row.get('sm_mhz', '-')} MHz" if "ms" in row else "ERROR"),
                      flush=True)


def summary(paths: list[Path]) -> None:
    rows = [json.loads(line) for p in paths for line in p.read_text().splitlines() if line.strip()]
    by = {}
    for r in rows:
        if "ms" in r and r.get("stable", True):
            by.setdefault((r["gpu"], r["case"]), {}).setdefault(r["config"], []).append(r["ms"])
    for (gpu, case), cfgs in sorted(by.items()):
        base = statistics.median(cfgs.get("base", [float("nan")]))
        print(f"\n{gpu} / {case}: base {base:.3f} ms/step (n {len(cfgs.get('base', []))})")
        for name, v in sorted(cfgs.items(), key=lambda kv: statistics.median(kv[1])):
            if name != "base":
                m = statistics.median(v)
                print(f"  {name:34s} {m:8.3f}  {m / base:6.3f}  n {len(v)}  spread {max(v) / min(v) - 1:.3f}")
    errs = [r for r in rows if "error" in r]
    for r in errs:
        print(f"ERROR {r['gpu']} {r['case']} {r['config']}: {r['error'][-300:]}")


# --------------------------------------------------------------------------------------------------------- prepare
def prepare(out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ase.io import write

    import bench_family as bf
    from loupmd import ensure_loup_bundle

    models = Path(os.environ.get("LOUPMD_MODELS", "~/models")).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for label, model, head, system, lr, *rest in CASES:
        at = bf.system(system)
        sfile = f"{system}.extxyz"
        if not (out / sfile).exists():
            write(out / sfile, at, format="extxyz")
        b = Path(ensure_loup_bundle(str(models / model), at.get_atomic_numbers().tolist(), head=head))
        dst = out / f"{label}.loup"
        dst.write_bytes(b.read_bytes())
        cases.append({"label": label, "model": model, "head": head, "system": system, "lr": lr,
                      "bundle": dst.name, "structure": sfile, "n_atoms": len(at),
                      **({"steps": rest[0]} if rest else {})})
        print(f"{label}: {model} {system} {len(at)} atoms -> {dst.name}", flush=True)
    (out / "cases.json").write_text(json.dumps({"cases": cases}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("out", type=Path)
    p = sub.add_parser("run")
    p.add_argument("case_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--cases", default="")
    p.add_argument("--configs", default="")
    p.add_argument("--steps", type=int, default=256)
    p = sub.add_parser("child")
    p.add_argument("bundle")
    p.add_argument("structure")
    p.add_argument("steps", type=int)
    p = sub.add_parser("summary")
    p.add_argument("paths", type=Path, nargs="+")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.out)
    elif a.cmd == "run":
        run(a.case_dir, a.out, a.rounds, set(filter(None, a.cases.split(","))),
            set(filter(None, a.configs.split(","))), a.steps)
    elif a.cmd == "child":
        child(a.bundle, a.structure, a.steps)
    else:
        summary(a.paths)


if __name__ == "__main__":
    main()
