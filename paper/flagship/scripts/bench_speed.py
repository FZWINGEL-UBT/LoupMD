#!/usr/bin/env python3
"""Head-to-head moving 300 K Langevin MD throughput shootout for the Path A LoupMD paper.

Architecture:
  - Orchestrator mode (default): runs interleaved fresh-subprocess trials (n = 5 repeats by default)
    across models, systems, and engines (each in its own isolated venv), enforcing exclusive GPU
    ownership, OMP_NUM_THREADS=4, OMP_PROC_BIND=spread, identical 300 K starting structures pinned
    by SHA-256, sustained >= 3.0 s measurement windows, real NVML peak VRAM, real VmHWM host RSS,
    SM clocks, power draw, rebuild counts, and final temperature.
  - Worker mode (--worker): executes a single isolated trial inside the requested engine's Python
    environment and writes one trial JSON atomically.

Outputs:
  <outdir>/trials/<model>__<system>__<engine>__rep<k>.json
  <outdir>/speed_summary.json
  <outdir>/speed_summary.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_common as bc  # noqa: E402

# Default Path A shootout matrix: (model_key, structure_name, default_dt_fs)
DEFAULT_MATRIX: list[tuple[str, str, float]] = [
    ("omat0-medium", "srtio3_5000", 1.0),
    ("omat0-small", "srtio3_5000", 1.0),
    ("mh1-omat", "srtio3_5000", 1.0),
    ("off24-medium", "water_5184", 0.5),
    ("polar1-s", "water_648", 0.5),
    ("polar1-s", "water_5184", 0.5),
    ("polar1-s", "water_13824", 0.5),
    ("polar1-m", "water_648", 0.5),
    ("polar1-m", "water_5184", 0.5),
    ("polar1-m", "water_13824", 0.5),
    ("polar1-l", "water_648", 0.5),
    ("polar1-l", "water_5184", 0.5),
    ("polar1-l", "water_13824", 0.5),
    ("omol0-xl", "water_648", 0.5),
]

ALL_ENGINES = (
    "loupmd",
    "loupmd_ase",
    "loupmd_direct",
    "loupmd_spme_fp64",
    "loupmd_spme_fp32",
    "mace_cueq",
    "symmetrix_lammps",
    "symmetrix_lammps_direct",
    "symmetrix_lammps_mixed",
    "symmetrix_xl",
    "symmetrix_xl_lammps",
    "mace_oeq",
)


def _engine_applicable(engine: str, model_key: str) -> tuple[bool, str]:
    spec = bc.MODELS[model_key]
    if engine in ("loupmd_direct", "loupmd_spme_fp64", "loupmd_spme_fp32"):
        if not spec.is_long_range:
            return False, "POLAR k-space variant only applies to MACE-POLAR models"
    if engine == "symmetrix_lammps_direct":
        if not spec.is_long_range or not spec.symmetrix_latest_supported:
            return False, f"symmetrix_lammps_direct only applies to MACE-POLAR models"
    if engine in ("symmetrix_lammps", "symmetrix_lammps_mixed"):
        if not spec.symmetrix_latest_supported:
            return False, f"wcwitt/symmetrix LAMMPS does not support {model_key}"
    if engine == "symmetrix_xl":
        if not spec.symmetrix_xl_supported:
            return False, f"Symmetrix-XL does not support {model_key}"
    if engine == "symmetrix_xl_lammps":
        if not spec.symmetrix_xl_lammps_supported:
            return False, f"Symmetrix-XL LAMMPS pair style does not support {model_key}"
    if engine == "mace_oeq":
        if not spec.openequivariance_supported:
            return False, f"OpenEquivariance not configured for {model_key}"
    return True, ""


def _loupmd_variant_env(engine: str) -> dict[str, str]:
    # Shipped default 'loupmd' MUST NOT set any LOUP_POLAR_* or LOUP_TILE_* overrides!
    if engine == "loupmd_direct":
        return {"LOUP_POLAR_KSPACE": "direct"}
    if engine == "loupmd_spme_fp64":
        return {"LOUP_POLAR_KSPACE": "mesh", "LOUP_POLAR_MESH_FP32": "0"}
    if engine == "loupmd_spme_fp32":
        return {"LOUP_POLAR_KSPACE": "mesh", "LOUP_POLAR_MESH_FP32": "1"}
    return {}


# --------------------------------------------------------------------------- worker implementations

def _compute_step_counts(
    probe_ms_per_step: float,
    min_steps: int,
    min_window_s: float,
    max_window_s: float,
) -> int:
    if probe_ms_per_step <= 0.0 or not math.isfinite(probe_ms_per_step):
        return min_steps
    needed_for_window = int(math.ceil((min_window_s * 1000.0) / probe_ms_per_step))
    steps = max(min_steps, needed_for_window)
    # Prevent extremely slow competitors (>200 ms/step) from burning hours while still guaranteeing >= min_window_s
    max_steps = max(10, int(math.floor((max_window_s * 1000.0) / probe_ms_per_step)))
    if steps > max_steps:
        steps = max(max_steps, needed_for_window)
    return max(5, steps)


def _run_loupmd_native(args, atoms, spec: bc.ModelSpec, ckpt: Path, rec: dict[str, Any]) -> None:
    import loupmd as lm

    t0 = time.perf_counter()
    ff = lm.load(
        str(ckpt),
        head=spec.head,
        sha256=spec.sha256,
        charge=spec.charge,
        spin_multiplicity=spec.spin_multiplicity,
    )
    integrator = lm.integrators.Langevin(
        timestep_fs=args.dt_fs,
        temperature_K=args.temperature_K,
        friction_per_fs=args.friction_per_fs,
        fixcm=True,
    )
    sim = lm.Simulation(
        atoms,
        ff,
        integrator=integrator,
        output=None,
        seed=args.seed,
        skin=args.skin_A,
        capacity="auto",
    )
    sim.start()
    rec["setup_s"] = time.perf_counter() - t0
    rec["loupmd_setup_s"] = float(sim.setup_s) if sim.setup_s is not None else None
    rec["execution"] = bc.extract_loup_execution(sim)

    # Probe 5 steps first so very slow large cells can adapt warmup cleanly
    t_p0 = time.perf_counter()
    probe = sim.run(steps=5)
    probe_ms = (time.perf_counter() - t_p0) * 1000.0 / 5.0
    rem_warm = max(5, min(args.warmup_steps - 5, int(math.floor((args.max_warmup_s * 1000.0) / max(probe_ms, 0.1)))))
    t_w0 = time.perf_counter()
    warm = sim.run(steps=rem_warm)
    rec["warmup_steps"] = 5 + rem_warm
    rec["warmup_s"] = (time.perf_counter() - t_w0) + (t_w0 - t_p0)
    rec["warmup_rebuilds"] = int(probe.rebuilds + warm.rebuilds)
    est_ms = (time.perf_counter() - t_w0) * 1000.0 / max(rem_warm, 1)

    meas_steps = _compute_step_counts(est_ms, args.min_steps, args.min_window_s, args.max_meas_s)
    t_m0 = time.perf_counter()
    summary = sim.run(steps=meas_steps)
    wall_s = time.perf_counter() - t_m0

    # If the wall time still fell slightly below min_window_s (e.g. faster after warmup), extend cleanly
    total_steps = meas_steps
    total_rebuilds = int(summary.rebuilds)
    total_dangerous = int(summary.dangerous_builds)
    if wall_s < args.min_window_s:
        extra_steps = max(
            50,
            int(math.ceil((args.min_window_s - wall_s) * 1.15 / max(wall_s / total_steps, 1e-6))),
        )
        t_m1 = time.perf_counter()
        summary2 = sim.run(steps=extra_steps)
        wall_s += time.perf_counter() - t_m1
        total_steps += extra_steps
        total_rebuilds += int(summary2.rebuilds)
        total_dangerous += int(summary2.dangerous_builds)
        summary = summary2

    final_atoms = sim.atoms
    t_final = float(summary.final_temperature_K)
    ms_per_step = (wall_s * 1000.0) / total_steps
    rec.update({
        "meas_steps": total_steps,
        "meas_wall_s": wall_s,
        "ms_per_step": ms_per_step,
        "engine_ms_per_step": float(summary.ms_per_step),
        "us_per_atom_step": bc.ms_to_us_per_atom(ms_per_step, len(atoms)),
        "ns_per_day": bc.ms_to_ns_per_day(ms_per_step, args.dt_fs),
        "rebuilds": total_rebuilds,
        "dangerous_builds": total_dangerous,
        "pipelined_steps": int(summary.pipelined_steps),
        "final_temperature_K": t_final,
        "final_potential_energy_eV": float(final_atoms.get_potential_energy()),
        "sustained_window_ok": bool(wall_s >= args.min_window_s),
        "temp_in_290_310_K": bool(290.0 <= t_final <= 310.0),
        "execution_after": bc.extract_loup_execution(sim),
    })
    sim.close()


def _run_ase_langevin_loop(
    args,
    atoms,
    calc,
    rec: dict[str, Any],
    *,
    sync_fn=None,
    nl_timer: dict[str, float] | None = None,
    rebuilds_fn=None,
) -> None:
    from ase import units
    from ase.md.langevin import Langevin

    atoms = atoms.copy()
    atoms.calc = calc
    dyn = Langevin(
        atoms,
        timestep=args.dt_fs * units.fs,
        temperature_K=args.temperature_K,
        friction=args.friction_per_fs / units.fs,
        fixcm=True,
        rng=np.random.default_rng(args.seed),
    )

    # First force call + 5-step probe
    t_p0 = time.perf_counter()
    dyn.run(5)
    if sync_fn:
        sync_fn()
    probe_s = time.perf_counter() - t_p0
    probe_ms = probe_s * 1000.0 / 5.0

    rem_warm = max(5, min(args.warmup_steps - 5, int(math.floor((args.max_warmup_s * 1000.0) / max(probe_ms, 0.1)))))
    t_w0 = time.perf_counter()
    dyn.run(rem_warm)
    if sync_fn:
        sync_fn()
    warm_rem_s = time.perf_counter() - t_w0
    rec["warmup_steps"] = 5 + rem_warm
    rec["warmup_s"] = probe_s + warm_rem_s
    est_ms = (warm_rem_s * 1000.0) / max(rem_warm, 1)

    meas_steps = _compute_step_counts(est_ms, args.min_steps, args.min_window_s, args.max_meas_s)
    if nl_timer is not None:
        nl_timer["nl_s"] = 0.0
        nl_timer["nl_calls"] = 0
        nl_timer["force_s"] = 0.0
    reb0 = rebuilds_fn() if rebuilds_fn else None

    t_m0 = time.perf_counter()
    dyn.run(meas_steps)
    if sync_fn:
        sync_fn()
    wall_s = time.perf_counter() - t_m0

    total_steps = meas_steps
    if wall_s < args.min_window_s:
        extra_steps = max(
            20,
            int(math.ceil((args.min_window_s - wall_s) * 1.15 / max(wall_s / total_steps, 1e-6))),
        )
        t_m1 = time.perf_counter()
        dyn.run(extra_steps)
        if sync_fn:
            sync_fn()
        wall_s += time.perf_counter() - t_m1
        total_steps += extra_steps

    reb1 = rebuilds_fn() if rebuilds_fn else None
    t_final = bc.compute_temperature_K(atoms, fixcm=True)
    ms_per_step = (wall_s * 1000.0) / total_steps
    rec.update({
        "meas_steps": total_steps,
        "meas_wall_s": wall_s,
        "ms_per_step": ms_per_step,
        "us_per_atom_step": bc.ms_to_us_per_atom(ms_per_step, len(atoms)),
        "ns_per_day": bc.ms_to_ns_per_day(ms_per_step, args.dt_fs),
        "rebuilds": (int(reb1 - reb0) if (reb0 is not None and reb1 is not None) else None),
        "final_temperature_K": t_final,
        "sustained_window_ok": bool(wall_s >= args.min_window_s),
        "temp_in_290_310_K": bool(290.0 <= t_final <= 310.0),
    })
    if nl_timer is not None and total_steps > 0:
        rec["nl_calls"] = int(nl_timer["nl_calls"])
        rec["nl_ms_per_step"] = (nl_timer["nl_s"] * 1000.0) / total_steps
        rec["force_gpu_ms_per_step"] = max(0.0, (nl_timer["force_s"] - nl_timer["nl_s"]) * 1000.0 / total_steps)
        rec["ase_overhead_ms_per_step"] = max(0.0, ms_per_step - (nl_timer["force_s"] * 1000.0 / total_steps))
        if rec["rebuilds"] is None:
            rec["rebuilds"] = int(nl_timer["nl_calls"])


def _run_loupmd_ase(args, atoms, spec: bc.ModelSpec, ckpt: Path, rec: dict[str, Any]) -> None:
    import loupmd as lm

    t0 = time.perf_counter()
    ff = lm.load(
        str(ckpt),
        head=spec.head,
        sha256=spec.sha256,
        charge=spec.charge,
        spin_multiplicity=spec.spin_multiplicity,
    )
    calc = lm.calc(ff, skin=args.skin_A)
    rec["setup_s"] = time.perf_counter() - t0
    _run_ase_langevin_loop(args, atoms, calc, rec)


def _run_mace_torch(args, atoms, spec: bc.ModelSpec, ckpt: Path, rec: dict[str, Any], *, backend: str) -> None:
    import torch
    import mace.data.neighborhood as mace_nb
    from mace.calculators import MACECalculator

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is not available; refusing silent CPU fallback")

    if spec.charge is not None:
        atoms.info["charge"] = int(spec.charge)
    if spec.spin_multiplicity is not None:
        atoms.info["spin"] = int(spec.spin_multiplicity)

    nl_timer = {"nl_s": 0.0, "nl_calls": 0, "force_s": 0.0}
    orig_get_nb = mace_nb.get_neighborhood

    def timed_get_nb(*a, **kw):
        t0 = time.perf_counter()
        res = orig_get_nb(*a, **kw)
        nl_timer["nl_s"] += time.perf_counter() - t0
        nl_timer["nl_calls"] += 1
        return res

    mace_nb.get_neighborhood = timed_get_nb
    # Also patch imported reference inside mace.data.atomic_data / calculators if present
    for mod_name in ("mace.data.atomic_data", "mace.calculators.mace"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "get_neighborhood"):
            setattr(mod, "get_neighborhood", timed_get_nb)

    t0 = time.perf_counter()
    kw: dict[str, Any] = {
        "model_paths": str(ckpt),
        "device": "cuda",
        "default_dtype": "float32",
        "model_type": spec.model_type,
        "enable_cueq": (backend == "cueq"),
        "enable_oeq": (backend == "oeq"),
    }
    if spec.head:
        kw["head"] = spec.head
    calc = MACECalculator(**kw)
    torch.cuda.synchronize()
    rec["setup_s"] = time.perf_counter() - t0
    rec["mace_backend"] = backend
    rec["neighbor_list_impl"] = "matscipy"

    orig_calc = calc.calculate

    def timed_calculate(*a, **kw):
        t_c0 = time.perf_counter()
        res = orig_calc(*a, **kw)
        torch.cuda.synchronize()
        nl_timer["force_s"] += time.perf_counter() - t_c0
        return res

    calc.calculate = timed_calculate
    torch.cuda.reset_peak_memory_stats()

    try:
        _run_ase_langevin_loop(args, atoms, calc, rec, sync_fn=torch.cuda.synchronize, nl_timer=nl_timer)
        rec["torch_peak_alloc_gib"] = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
        rec["torch_peak_reserved_gib"] = float(torch.cuda.max_memory_reserved()) / (1024.0 ** 3)
    finally:
        mace_nb.get_neighborhood = orig_get_nb


def _run_symmetrix_xl(args, atoms, spec: bc.ModelSpec, ckpt: Path, rec: dict[str, Any]) -> None:
    import inspect
    import symmetrix
    from symmetrix import Symmetrix

    model_json = Path(args.symmetrix_json) if args.symmetrix_json else bc.ensure_symmetrix_json(
        args.model, ckpt, Path(args.symmetrix_cache_dir), symmetrix_python=sys.executable
    )
    t0 = time.perf_counter()
    kw: dict[str, Any] = {
        "dtype": "float32",
        "streamed_edges": "direct",
        "execution_profile": "speed",
        "neighbor_skin": args.skin_A,
    }
    if "use_kokkos" in inspect.signature(Symmetrix.__init__).parameters:
        kw["use_kokkos"] = True
    if spec.head:
        kw["head"] = spec.head
    try:
        calc = Symmetrix(str(model_json), **kw)
    except ValueError as exc:
        if "head" in kw and "does not identify a prediction head" in str(exc):
            kw.pop("head")
            calc = Symmetrix(str(model_json), **kw)
        else:
            raise
    rec["setup_s"] = time.perf_counter() - t0
    rec["symmetrix_json"] = str(model_json)
    rec["symmetrix_version"] = getattr(symmetrix, "__version__", None)

    nl_timer = {"nl_s": 0.0, "nl_calls": 0, "force_s": 0.0}
    orig_calc = calc.calculate

    def timed_calculate(*a, **kw):
        t_c0 = time.perf_counter()
        res = orig_calc(*a, **kw)
        nl_timer["force_s"] += time.perf_counter() - t_c0
        return res

    calc.calculate = timed_calculate
    _run_ase_langevin_loop(args, atoms, calc, rec, nl_timer=nl_timer)
    for attr in ("jit_status", "jit_reason", "jit_artifact_id", "jit_variant_id", "execution_plan", "low_memory_policy"):
        rec[f"symmetrix_{attr}"] = str(getattr(calc, attr, None))


def _write_lammps_data_with_velocities(path: Path, atoms, species_order: list[str]) -> None:
    bc.write_lammps_data_with_velocities(path, atoms, species_order)


def _lammps_lib_env(lmp_bin: Path) -> dict[str, str]:
    env = dict(os.environ)
    prefix = lmp_bin.resolve().parent.parent
    extra_libs = [str(p) for p in (prefix / "lib", prefix / "lib64") if p.is_dir()]
    if extra_libs:
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([cur] if cur else []))
    return env


def _run_symmetrix_latest_lammps(
    args,
    atoms,
    spec: bc.ModelSpec,
    ckpt: Path,
    rec: dict[str, Any],
    *,
    mixed: bool = False,
    direct: bool = False,
) -> None:
    """Run newest wcwitt/symmetrix (f82a0952) Kokkos CUDA LAMMPS moving 300 K Langevin MD."""
    if not args.lmp_sym_bin or not Path(args.lmp_sym_bin).is_file():
        raise FileNotFoundError(f"wcwitt/symmetrix LAMMPS binary not found (--lmp-sym-bin): {args.lmp_sym_bin}")
    lmp_bin = Path(args.lmp_sym_bin)
    species_order = sorted(set(atoms.get_chemical_symbols()))
    model_json = (
        Path(args.symmetrix_latest_json)
        if args.symmetrix_latest_json
        else bc.resolve_symmetrix_latest_json(
            args.model,
            species_order,
            ckpt,
            Path(args.symmetrix_latest_json_dir),
            symmetrix_extract_python=args.symmetrix_extract_python,
        )
    )
    pair_style = bc.symmetrix_latest_pair_style(args.model, mixed=mixed, direct=direct)
    dt_ps = args.dt_fs / 1000.0
    damp_ps = 1.0 / (args.friction_per_fs * 1000.0)
    probe_steps = 20
    max_meas_steps = max(args.min_steps, 50000)

    with tempfile.TemporaryDirectory(prefix="sym_latest_lmp_", dir=str(args.out.parent)) as tmpdir:
        tmp = Path(tmpdir)
        data_file = tmp / "start.data"
        in_file = tmp / "run.in"
        log_file = tmp / "lammps.log"
        _write_lammps_data_with_velocities(data_file, atoms, species_order)

        in_text = "\n".join([
            "timer           timeout 24:00:00",
            "units           metal",
            "atom_style      atomic/kk",
            "atom_modify     map yes sort 0 0.0",
            "boundary        p p p",
            "package         kokkos neigh half newton on",
            "newton          on",
            f"read_data       {data_file}",
            f"pair_style      {pair_style}",
            f"pair_coeff      * * {model_json} {' '.join(species_order)}",
            f"neighbor        {args.skin_A} bin",
            "neigh_modify    every 1 delay 0 check yes",
            f"timestep        {dt_ps}",
            "fix             1 all nve",
            f"fix             2 all langevin {args.temperature_K} {args.temperature_K} {damp_ps} {args.seed} zero yes",
            "thermo          0",
            "thermo_style    custom step atoms pe ke temp",
            "thermo_modify   lost error flush yes format float %.12g",
            "run             0 post no",
            'print           "INIT_TEMP $(temp:%.8g)"',
            f"run             {args.warmup_steps} post no",
            'print           "WARMUP_DONE step=$(step:%.0f) temp=$(temp:%.8g)"',
            # Adaptive probe inside the same process so the measured run lasts >= min_window_s AND >= min_steps
            "variable        t0 equal $(timeremain)",
            f"run             {probe_steps} post no",
            "variable        t1 equal $(timeremain)",
            "variable        dt_probe equal ${t0}-${t1}",
            "variable        dt_safe equal (${dt_probe}>0.0005)*${dt_probe}+(${dt_probe}<=0.0005)*0.0005",
            f"variable        need equal ceil({args.min_window_s * 1.15}*{probe_steps}/${{dt_safe}})",
            f"variable        n1 equal (${{need}}>{args.min_steps})*${{need}}+(${{need}}<={args.min_steps})*{args.min_steps}",
            f"variable        nmax equal ceil({args.max_meas_s}*{probe_steps}/${{dt_safe}})",
            "variable        nmax2 equal (${nmax}>10)*${nmax}+(${nmax}<=10)*10",
            "variable        ncap equal (${nmax2}>${need})*${nmax2}+(${nmax2}<=${need})*${need}",
            f"variable        n2 equal (${{n1}}<${{ncap}})*${{n1}}+(${{n1}}>=${{ncap}})*${{ncap}}",
            f"variable        nmeas equal (${{n2}}<{max_meas_steps})*${{n2}}+(${{n2}}>={max_meas_steps})*{max_meas_steps}",
            "variable        nmeas_int format nmeas %.0f",
            'print           "MEAS_STEPS ${nmeas_int} PROBE_S $(v_dt_probe:%.6g)"',
            "run             ${nmeas_int}",
            'print           "FINAL_TEMP $(temp:%.8g) FINAL_PE $(pe:%.12g)"',
        ]) + "\n"
        in_file.write_text(in_text)

        omp_t = int(os.environ.get("OMP_NUM_THREADS", "4"))
        cmd = [
            str(lmp_bin),
            "-k", "on", "g", "1", "t", str(omp_t),
            "-sf", "kk",
            "-pk", "kokkos", "neigh", "half", "newton", "on",
            "-echo", "none",
            "-log", str(log_file),
            "-screen", "none",
            "-in", str(in_file),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=_lammps_lib_env(lmp_bin), capture_output=True, text=True)
        total_s = time.perf_counter() - t0
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "")[-1000:]
            if log_file.is_file():
                err_tail = log_file.read_text(errors="replace")[-1000:] + "\n" + err_tail
            raise RuntimeError(f"lmp_sym exited {proc.returncode}: {err_tail}")

        log_txt = log_file.read_text(errors="replace")
        loop_matches = re.findall(r"Loop time of ([0-9.eE+-]+) on \d+ procs for (\d+) steps", log_txt)
        if not loop_matches:
            raise RuntimeError("Could not parse Loop time from lmp_sym log")
        wall_s = float(loop_matches[-1][0])
        steps_ran = int(loop_matches[-1][1])
        init_t_m = re.findall(r"INIT_TEMP ([0-9.eE+-]+)", log_txt)
        temp_m = re.findall(r"FINAL_TEMP ([0-9.eE+-]+)", log_txt)
        pe_m = re.findall(r"FINAL_PE ([0-9.eE+-]+)", log_txt)
        nb_m = re.findall(r"Neighbor list builds = (\d+)", log_txt)
        dang_m = re.findall(r"Dangerous builds = (\d+)", log_txt)
        t_final = float(temp_m[-1]) if temp_m else float("nan")
        ms_per_step = (wall_s * 1000.0) / steps_ran
        rec.update({
            "setup_s": max(0.0, total_s - wall_s),
            "warmup_steps": args.warmup_steps + probe_steps,
            "meas_steps": steps_ran,
            "meas_wall_s": wall_s,
            "ms_per_step": ms_per_step,
            "us_per_atom_step": bc.ms_to_us_per_atom(ms_per_step, len(atoms)),
            "ns_per_day": bc.ms_to_ns_per_day(ms_per_step, args.dt_fs),
            "rebuilds": int(nb_m[-1]) if nb_m else None,
            "dangerous_builds": int(dang_m[-1]) if dang_m else None,
            "lammps_init_temperature_K": float(init_t_m[-1]) if init_t_m else None,
            "final_temperature_K": t_final,
            "final_potential_energy_eV": float(pe_m[-1]) if pe_m else None,
            "sustained_window_ok": bool(wall_s >= args.min_window_s),
            "temp_in_290_310_K": bool(290.0 <= t_final <= 310.0),
            "symmetrix_latest_pair_style": pair_style,
            "symmetrix_latest_json": str(model_json),
            "symmetrix_latest_lmp_bin": str(lmp_bin),
            "symmetrix_latest_lmp_sha256": bc.sha256_file(lmp_bin),
            "symmetrix_latest_commit": args.symmetrix_latest_commit,
        })


def _run_symmetrix_xl_lammps(args, atoms, spec: bc.ModelSpec, ckpt: Path, rec: dict[str, Any]) -> None:
    if not args.lmp_bin or not Path(args.lmp_bin).is_file():
        raise FileNotFoundError(f"LAMMPS binary not found (--lmp-bin): {args.lmp_bin}")
    model_json = Path(args.symmetrix_json) if args.symmetrix_json else bc.ensure_symmetrix_json(
        args.model, ckpt, Path(args.symmetrix_cache_dir), symmetrix_python=args.symmetrix_python
    )
    species_order = sorted(set(atoms.get_chemical_symbols()))
    dt_ps = args.dt_fs / 1000.0
    damp_ps = 1.0 / (args.friction_per_fs * 1000.0)

    # Probe JIT device artifact arguments if available
    jit_args = ""
    if args.symmetrix_python:
        prep_bin = Path(args.symmetrix_python).parent / "symmetrix_prepare_jit_device_artifact"
        if prep_bin.is_file():
            r = subprocess.run(
                [str(prep_bin), "--model", str(model_json), "--precision", "float32", "--lammps-arguments"],
                capture_output=True, text=True,
            )
            if r.returncode == 0:
                jit_args = r.stdout.strip()

    with tempfile.TemporaryDirectory(prefix="sxl_lmp_", dir=str(args.out.parent)) as tmpdir:
        tmp = Path(tmpdir)
        data_file = tmp / "start.data"
        in_file = tmp / "run.in"
        log_file = tmp / "lammps.log"
        _write_lammps_data_with_velocities(data_file, atoms, species_order)

        # Conservative step count ensuring >= 3s for fast systems (override via --min-steps)
        meas_steps = max(args.min_steps, 500)
        in_text = "\n".join([
            "units           metal",
            "atom_style      atomic/kk",
            "atom_modify     map yes sort 0 0.0",
            "boundary        p p p",
            "package         kokkos neigh half newton on",
            "newton          on",
            f"read_data       {data_file}",
            f"pair_style      symmetrix/mace/float32/kk no_domain_decomposition streamed_edges direct profile speed {jit_args}",
            f"pair_coeff      * * {model_json} {' '.join(species_order)}",
            f"neighbor        {args.skin_A} bin",
            "neigh_modify    every 1 delay 0 check yes",
            f"timestep        {dt_ps}",
            "fix             1 all nve",
            f"fix             2 all langevin {args.temperature_K} {args.temperature_K} {damp_ps} {args.seed} zero yes",
            f"thermo          {meas_steps}",
            "thermo_style    custom step pe ke temp",
            f"run             {args.warmup_steps} post no",
            'print           "WARMUP_DONE"',
            f"run             {meas_steps}",
            'print           "FINAL_TEMP $(temp:%.8g)"',
        ]) + "\n"
        in_file.write_text(in_text)

        cmd = [
            str(args.lmp_bin),
            "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "neigh", "half", "newton", "on",
            "-log", str(log_file), "-screen", "none", "-in", str(in_file),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        total_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"LAMMPS exited {proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}")
        log_txt = log_file.read_text(errors="replace")
        loop_matches = re.findall(r"Loop time of ([0-9.eE+-]+) on \d+ procs for (\d+) steps", log_txt)
        if not loop_matches:
            raise RuntimeError("Could not parse Loop time from LAMMPS log")
        wall_s = float(loop_matches[-1][0])
        steps_ran = int(loop_matches[-1][1])
        temp_m = re.findall(r"FINAL_TEMP ([0-9.eE+-]+)", log_txt)
        t_final = float(temp_m[-1]) if temp_m else float("nan")
        reb_m = re.findall(r"Total # of neighbors.*?\n.*?Dangerous builds = (\d+)", log_txt, re.S)
        nb_m = re.findall(r"Neighbor list builds = (\d+)", log_txt)
        ms_per_step = (wall_s * 1000.0) / steps_ran
        rec.update({
            "setup_s": max(0.0, total_s - wall_s),
            "warmup_steps": args.warmup_steps,
            "meas_steps": steps_ran,
            "meas_wall_s": wall_s,
            "ms_per_step": ms_per_step,
            "us_per_atom_step": bc.ms_to_us_per_atom(ms_per_step, len(atoms)),
            "ns_per_day": bc.ms_to_ns_per_day(ms_per_step, args.dt_fs),
            "rebuilds": int(nb_m[-1]) if nb_m else None,
            "dangerous_builds": int(reb_m[-1]) if reb_m else None,
            "final_temperature_K": t_final,
            "sustained_window_ok": bool(wall_s >= args.min_window_s),
            "temp_in_290_310_K": bool(290.0 <= t_final <= 310.0),
            "symmetrix_json": str(model_json),
            "symmetrix_jit_args": jit_args,
        })


def run_worker(args) -> int:
    spec = bc.MODELS[args.model]
    struct_path = bc.resolve_structure_path(args.structure, args.structures_dir)
    ckpt = bc.resolve_model_path(args.model, model_dirs=args.model_dir, verify=True)

    rec: dict[str, Any] = {
        "benchmark": "speed_shootout",
        "model": args.model,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": spec.sha256,
        "head": spec.head,
        "model_type": spec.model_type,
        "structure": args.structure,
        "structure_path": str(struct_path),
        "engine": args.engine,
        "repeat": args.repeat,
        "dt_fs": args.dt_fs,
        "temperature_K": args.temperature_K,
        "friction_per_fs": args.friction_per_fs,
        "skin_A": args.skin_A,
        "seed": args.seed,
        "hardware": bc.collect_hardware_metadata(args.gpu),
        "software": bc.collect_software_metadata(
            args.engine,
            wheel_path=args.wheel_path,
            wheel_sha256=args.wheel_sha256,
            git_sha=args.git_sha,
        ),
        "status": "started",
    }
    bc.atomic_write_json(args.out, rec)

    try:
        rec["gpu_exclusive_pre"] = bc.check_gpu_exclusive(args.gpu, allow_busy=args.allow_busy)
        atoms, struct_sha = bc.load_structure_bundle(struct_path)
        rec["structure_sha256"] = struct_sha
        rec["natoms"] = int(len(atoms))
        rec["structure_fingerprint"] = bc.structure_fingerprint(atoms)
        rec["initial_temperature_K"] = bc.compute_temperature_K(atoms, fixcm=True)
        rec["density_g_cm3"] = bc.compute_density_g_cm3(atoms)

        monitor = bc.NvmlMonitor(gpu_index=args.gpu, track_pid=os.getpid(), interval_s=0.03)
        monitor.start()
        try:
            if args.engine in ("loupmd", "loupmd_direct", "loupmd_spme_fp64", "loupmd_spme_fp32"):
                _run_loupmd_native(args, atoms, spec, ckpt, rec)
            elif args.engine == "loupmd_ase":
                _run_loupmd_ase(args, atoms, spec, ckpt, rec)
            elif args.engine == "mace_cueq":
                _run_mace_torch(args, atoms, spec, ckpt, rec, backend="cueq")
            elif args.engine == "mace_oeq":
                _run_mace_torch(args, atoms, spec, ckpt, rec, backend="oeq")
            elif args.engine == "symmetrix_lammps":
                _run_symmetrix_latest_lammps(args, atoms, spec, ckpt, rec, mixed=False, direct=False)
            elif args.engine == "symmetrix_lammps_direct":
                _run_symmetrix_latest_lammps(args, atoms, spec, ckpt, rec, mixed=False, direct=True)
            elif args.engine == "symmetrix_lammps_mixed":
                _run_symmetrix_latest_lammps(args, atoms, spec, ckpt, rec, mixed=True, direct=False)
            elif args.engine == "symmetrix_xl":
                _run_symmetrix_xl(args, atoms, spec, ckpt, rec)
            elif args.engine == "symmetrix_xl_lammps":
                _run_symmetrix_xl_lammps(args, atoms, spec, ckpt, rec)
            else:
                raise ValueError(f"Unknown engine {args.engine!r}")
        finally:
            rec["nvml"] = monitor.stop()
            rec["host_rss"] = bc.host_peak_rss_gib()

        rec["nvml_peak_gib"] = rec["nvml"]["nvml_peak_gib"]
        rec["host_peak_rss_gib"] = rec["host_rss"]["host_peak_rss_gib"]
        rec["sm_clock_mhz_median"] = rec["nvml"]["sm_clock_mhz_median"]
        rec["power_w_median"] = rec["nvml"]["power_w_median"]
        rec["gpu_exclusive_ok"] = len(rec["nvml"]["competing_pids_seen"]) == 0
        if not rec["gpu_exclusive_ok"] and not args.allow_busy:
            rec["status"] = "contaminated"
            rec["error"] = f"Competing GPU PIDs appeared during measurement: {rec['nvml']['competing_pids_seen']}"
        else:
            rec["status"] = "ok"
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        rec["status"] = "oom" if bc.is_oom_error(msg) else "error"
        rec["error"] = msg[:1200]
        rec["traceback"] = traceback.format_exc()[-3000:]
        rec["host_rss"] = bc.host_peak_rss_gib()
        rec["host_peak_rss_gib"] = rec["host_rss"]["host_peak_rss_gib"]

    bc.atomic_write_json(args.out, rec)
    summary_line = {
        "model": rec["model"],
        "structure": rec["structure"],
        "engine": rec["engine"],
        "rep": rec["repeat"],
        "status": rec["status"],
        "ms_step": round(rec["ms_per_step"], 4) if rec.get("ms_per_step") else None,
        "ns_day": round(rec["ns_per_day"], 2) if rec.get("ns_per_day") else None,
        "vram_gib": round(rec["nvml_peak_gib"], 3) if rec.get("nvml_peak_gib") else None,
        "T_K": round(rec["final_temperature_K"], 1) if rec.get("final_temperature_K") else None,
        "error": rec.get("error", "")[:120] if rec["status"] != "ok" else "",
    }
    print(json.dumps(summary_line), flush=True)
    return 0 if rec["status"] == "ok" else 1


# --------------------------------------------------------------------------- orchestrator

def _select_python(engine: str, args) -> str | None:
    if engine.startswith(("loupmd", "symmetrix_lammps")):
        return args.loupmd_python or sys.executable
    if engine == "mace_cueq":
        return args.mace_python
    if engine == "mace_oeq":
        return args.oeq_python
    if engine.startswith("symmetrix_xl"):
        return args.symmetrix_python
    return None


def _aggregate_results(trials_dir: Path, outdir: Path, hw_meta: dict[str, Any]) -> None:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    all_trials: list[dict[str, Any]] = []
    for p in sorted(trials_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        all_trials.append(d)
        key = (d.get("model", ""), d.get("structure", ""), d.get("engine", ""))
        grouped.setdefault(key, []).append(d)

    summary_rows: list[dict[str, Any]] = []
    # Index baseline medians per (model, structure) for speedup columns
    medians_ms: dict[tuple[str, str, str], float] = {}

    for (model, structure, engine), items in sorted(grouped.items()):
        ok_items = [x for x in items if x.get("status") == "ok"]
        ms_stats = bc.summarize_samples([x["ms_per_step"] for x in ok_items if x.get("ms_per_step") is not None])
        if ms_stats["median"] is not None:
            medians_ms[(model, structure, engine)] = ms_stats["median"]

    for (model, structure, engine), items in sorted(grouped.items()):
        ok_items = [x for x in items if x.get("status") == "ok"]
        sample0 = ok_items[0] if ok_items else items[0]
        ms_s = bc.summarize_samples([x["ms_per_step"] for x in ok_items if x.get("ms_per_step") is not None])
        us_s = bc.summarize_samples([x["us_per_atom_step"] for x in ok_items if x.get("us_per_atom_step") is not None])
        ns_s = bc.summarize_samples([x["ns_per_day"] for x in ok_items if x.get("ns_per_day") is not None])
        vram_s = bc.summarize_samples([x["nvml_peak_gib"] for x in ok_items if x.get("nvml_peak_gib") is not None])
        rss_s = bc.summarize_samples([x["host_peak_rss_gib"] for x in ok_items if x.get("host_peak_rss_gib") is not None])
        clk_s = bc.summarize_samples([x["sm_clock_mhz_median"] for x in ok_items if x.get("sm_clock_mhz_median") is not None])
        pwr_s = bc.summarize_samples([x["power_w_median"] for x in ok_items if x.get("power_w_median") is not None])
        temp_s = bc.summarize_samples([x["final_temperature_K"] for x in ok_items if x.get("final_temperature_K") is not None])
        reb_s = bc.summarize_samples([x["rebuilds"] for x in ok_items if x.get("rebuilds") is not None])
        nl_s = bc.summarize_samples([x["nl_ms_per_step"] for x in ok_items if x.get("nl_ms_per_step") is not None])
        fgpu_s = bc.summarize_samples([x["force_gpu_ms_per_step"] for x in ok_items if x.get("force_gpu_ms_per_step") is not None])

        my_ms = ms_s["median"]
        cueq_ms = medians_ms.get((model, structure, "mace_cueq"))
        sxl_ms = medians_ms.get((model, structure, "symmetrix_xl"))
        sym_lmp_ms = medians_ms.get((model, structure, "symmetrix_lammps"))
        row = {
            "gpu_name": hw_meta.get("gpu_name"),
            "compute_cap": hw_meta.get("compute_cap"),
            "model": model,
            "structure": structure,
            "natoms": sample0.get("natoms"),
            "dt_fs": sample0.get("dt_fs"),
            "engine": engine,
            "n_trials_total": len(items),
            "n_trials_ok": len(ok_items),
            "ms_per_step_median": ms_s["median"],
            "ms_per_step_iqr": ms_s["iqr"],
            "ms_per_step_ci95_low": ms_s["ci95_low"],
            "ms_per_step_ci95_high": ms_s["ci95_high"],
            "us_per_atom_step_median": us_s["median"],
            "us_per_atom_step_iqr": us_s["iqr"],
            "ns_per_day_median": ns_s["median"],
            "ns_per_day_iqr": ns_s["iqr"],
            "ns_per_day_ci95_low": ns_s["ci95_low"],
            "ns_per_day_ci95_high": ns_s["ci95_high"],
            "speedup_vs_mace_cueq": (cueq_ms / my_ms) if (my_ms and cueq_ms) else None,
            "speedup_vs_symmetrix_lammps": (sym_lmp_ms / my_ms) if (my_ms and sym_lmp_ms) else None,
            "speedup_vs_symmetrix_xl": (sxl_ms / my_ms) if (my_ms and sxl_ms) else None,
            "nl_ms_per_step_median": nl_s["median"],
            "force_gpu_ms_per_step_median": fgpu_s["median"],
            "rebuilds_median": reb_s["median"],
            "final_temp_K_median": temp_s["median"],
            "nvml_peak_gib_median": vram_s["median"],
            "host_peak_rss_gib_median": rss_s["median"],
            "sm_clock_mhz_median": clk_s["median"],
            "power_w_median": pwr_s["median"],
            "loupmd_wheel_sha256": sample0.get("software", {}).get("loupmd_wheel_sha256"),
            "loupmd_git_sha": sample0.get("software", {}).get("loupmd_git_sha"),
            "structure_sha256": sample0.get("structure_sha256"),
            "last_error": None if ok_items else sample0.get("error"),
        }
        summary_rows.append(row)

    bc.atomic_write_json(
        outdir / "speed_summary.json",
        {
            "hardware": hw_meta,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "summary": summary_rows,
            "n_trials_parsed": len(all_trials),
        },
    )
    if summary_rows:
        bc.write_csv(outdir / "speed_summary.csv", summary_rows)


def run_orchestrator(args) -> int:
    outdir = Path(args.outdir)
    trials_dir = outdir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    hw_meta = bc.collect_hardware_metadata(args.gpu)

    # Filter matrix
    selected_models = set(args.models) if args.models else None
    selected_structs = set(args.systems) if args.systems else None
    cells: list[tuple[str, str, float]] = []
    if args.custom_cell:
        for spec_str in args.custom_cell:
            m, s, *rest = spec_str.split(":")
            dt = float(rest[0]) if rest else (0.5 if "water" in s else 1.0)
            cells.append((m, s, dt))
    else:
        for m, s, dt in DEFAULT_MATRIX:
            if selected_models and m not in selected_models:
                continue
            if selected_structs and s not in selected_structs:
                continue
            cells.append((m, s, args.dt_fs_override if args.dt_fs_override else dt))

    engines = list(args.engines)
    sym_jit_dir = bc.ensure_private_symmetrix_jit_dir() if any(e.startswith("symmetrix_xl") for e in engines) else None
    sym_cache_dir = Path(args.symmetrix_cache_dir)

    print(
        f"[speed] GPU: {hw_meta.get('gpu_name')} (cc {hw_meta.get('compute_cap')}, "
        f"{hw_meta.get('vram_total_gib', 0):.1f} GiB) | cells={len(cells)} | engines={engines} | repeats={args.repeats}",
        flush=True,
    )

    for model_key, struct_name, dt_fs in cells:
        # Resolve active engines for this (model, structure) cell
        cell_engines: list[tuple[str, str]] = []
        for eng in engines:
            ok, reason = _engine_applicable(eng, model_key)
            if not ok:
                continue
            py = _select_python(eng, args)
            if not py:
                continue
            if eng == "symmetrix_xl_lammps" and not args.lmp_bin:
                continue
            if eng.startswith("symmetrix_lammps") and not args.lmp_sym_bin:
                continue
            cell_engines.append((eng, py))

        if not cell_engines:
            continue

        # Interleave engines across repeats for this cell so clock/thermal drift cancels out
        oom_engines: set[str] = set()
        for rep in range(args.repeats):
            # Alternate engine order on odd repeats for ABBA-like symmetry
            ordered = cell_engines if (rep % 2 == 0) else list(reversed(cell_engines))
            for eng, py in ordered:
                if eng in oom_engines:
                    continue
                trial_json = trials_dir / f"{model_key}__{struct_name}__{eng}__rep{rep}.json"
                if args.resume and trial_json.is_file():
                    try:
                        prev = json.loads(trial_json.read_text())
                        if prev.get("status") == "ok":
                            print(f"[speed] SKIP (done) {trial_json.name}", flush=True)
                            continue
                    except Exception:
                        pass

                cmd = [
                    py, str(Path(__file__).resolve()),
                    "--worker",
                    "--model", model_key,
                    "--structure", struct_name,
                    "--structures-dir", str(args.structures_dir),
                    "--engine", eng,
                    "--repeat", str(rep),
                    "--dt-fs", str(dt_fs),
                    "--temperature-K", str(args.temperature_K),
                    "--friction-per-fs", str(args.friction_per_fs),
                    "--skin-A", str(args.skin_A),
                    "--warmup-steps", str(args.warmup_steps),
                    "--min-steps", str(args.min_steps),
                    "--min-window-s", str(args.min_window_s),
                    "--max-warmup-s", str(args.max_warmup_s),
                    "--max-meas-s", str(args.max_meas_s),
                    "--seed", str(args.seed + rep),
                    "--gpu", str(args.gpu),
                    "--out", str(trial_json),
                    "--symmetrix-cache-dir", str(sym_cache_dir),
                ]
                for md in args.model_dir:
                    cmd.extend(["--model-dir", str(md)])
                if args.wheel_path:
                    cmd.extend(["--wheel-path", args.wheel_path])
                if args.wheel_sha256:
                    cmd.extend(["--wheel-sha256", args.wheel_sha256])
                if args.git_sha:
                    cmd.extend(["--git-sha", args.git_sha])
                if args.allow_busy:
                    cmd.append("--allow-busy")
                if args.lmp_bin:
                    cmd.extend(["--lmp-bin", args.lmp_bin])
                if args.lmp_sym_bin:
                    cmd.extend(["--lmp-sym-bin", args.lmp_sym_bin])
                if args.symmetrix_latest_json_dir:
                    cmd.extend(["--symmetrix-latest-json-dir", str(args.symmetrix_latest_json_dir)])
                if args.symmetrix_extract_python:
                    cmd.extend(["--symmetrix-extract-python", args.symmetrix_extract_python])
                if args.symmetrix_latest_commit:
                    cmd.extend(["--symmetrix-latest-commit", args.symmetrix_latest_commit])
                if args.symmetrix_python:
                    cmd.extend(["--symmetrix-python", args.symmetrix_python])

                extra_env = _loupmd_variant_env(eng)
                worker_env = bc.prepare_worker_env(
                    omp_threads=args.omp_threads,
                    omp_proc_bind=args.omp_proc_bind,
                    gpu_index=args.gpu,
                    symmetrix_jit_dir=sym_jit_dir if eng.startswith("symmetrix_xl") else None,
                    extra=extra_env,
                )

                if args.dry_run:
                    print(f"[dry-run] {model_key} {struct_name} {eng} rep={rep} dt={dt_fs} env={extra_env}", flush=True)
                    continue

                print(f"[speed] RUN {model_key} {struct_name} {eng} rep={rep} (dt={dt_fs} fs) ...", flush=True)
                try:
                    proc = subprocess.run(cmd, env=worker_env, timeout=args.trial_timeout_s)
                    if proc.returncode != 0 and trial_json.is_file():
                        d = json.loads(trial_json.read_text())
                        if d.get("status") == "oom":
                            oom_engines.add(eng)
                except subprocess.TimeoutExpired:
                    bc.atomic_write_json(trial_json, {
                        "model": model_key, "structure": struct_name, "engine": eng, "repeat": rep,
                        "status": "timeout", "error": f"Exceeded {args.trial_timeout_s} s timeout",
                    })
                time.sleep(1.0)

        if not args.dry_run:
            _aggregate_results(trials_dir, outdir, hw_meta)

    if not args.dry_run:
        _aggregate_results(trials_dir, outdir, hw_meta)
        print(f"[speed] Summary written to {outdir / 'speed_summary.csv'}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Path A head-to-head moving 300 K MD throughput shootout.")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--outdir", type=Path, default=Path("results_speed"))
    ap.add_argument("--structures-dir", type=Path, default=bc.DEFAULT_STRUCTURES_DIR)
    ap.add_argument("--model-dir", type=Path, action="append", default=[])
    ap.add_argument("--models", nargs="+", choices=sorted(bc.MODELS), help="Filter models from default matrix")
    ap.add_argument("--systems", nargs="+", help="Filter structures (e.g. srtio3_5000 water_5184)")
    ap.add_argument("--custom-cell", action="append", default=[],
                    help="Explicit cell model:structure[:dt_fs] (overrides default matrix)")
    ap.add_argument("--engines", nargs="+", choices=ALL_ENGINES,
                    default=["loupmd", "loupmd_direct", "loupmd_spme_fp64", "loupmd_spme_fp32",
                             "symmetrix_lammps", "mace_cueq", "symmetrix_xl"])
    ap.add_argument("--loupmd-python", help="Python executable for LoupMD venv (default: current python)")
    ap.add_argument("--mace-python", help="Python executable for MACE+cuEquivariance venv")
    ap.add_argument("--oeq-python", help="Python executable for MACE+OpenEquivariance venv")
    ap.add_argument("--symmetrix-python", help="Python executable for Symmetrix-XL venv")
    ap.add_argument("--symmetrix-json", help="Explicit pre-converted Symmetrix-XL JSON (worker only)")
    ap.add_argument("--symmetrix-cache-dir", type=Path, default=Path("symmetrix_json_cache"))
    ap.add_argument("--lmp-bin", help="Optional LAMMPS Kokkos binary for symmetrix_xl_lammps")
    ap.add_argument("--lmp-sym-bin", help="LAMMPS Kokkos CUDA binary built with newest wcwitt/symmetrix (f82a0952)")
    ap.add_argument("--symmetrix-latest-json-dir", type=Path,
                    default=Path("/mnt/homes/zwingel/loupmd-paper-v0011/symmetrix-latest/models"),
                    help="Directory holding pre-extracted per-(model,species) wcwitt/symmetrix .sym.json files")
    ap.add_argument("--symmetrix-latest-json", help="Explicit wcwitt/symmetrix JSON path (worker only)")
    ap.add_argument("--symmetrix-extract-python", help="Optional Python with symmetrix_extract_mace (no cueq)")
    ap.add_argument("--symmetrix-latest-commit", default="f82a095252e4a43e789e4a486f6f560ce5a2f4ba")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--min-steps", type=int, default=200)
    ap.add_argument("--min-window-s", type=float, default=3.0)
    ap.add_argument("--max-warmup-s", type=float, default=20.0)
    ap.add_argument("--max-meas-s", type=float, default=45.0)
    ap.add_argument("--dt-fs-override", type=float, default=None, help="Force a single dt_fs across all cells")
    ap.add_argument("--temperature-K", type=float, default=300.0)
    ap.add_argument("--friction-per-fs", type=float, default=0.01)
    ap.add_argument("--skin-A", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--omp-threads", type=int, default=4)
    ap.add_argument("--omp-proc-bind", default="spread")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--trial-timeout-s", type=int, default=900)
    ap.add_argument("--wheel-path", help="Path to installed LoupMD wheel (SHA-256 logged)")
    ap.add_argument("--wheel-sha256", help="Expected/recorded LoupMD wheel SHA-256")
    ap.add_argument("--git-sha", help="LoupMD commit SHA to record in metadata")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed status=ok trials")
    ap.add_argument("--allow-busy", action="store_true", help="Allow non-exclusive GPU (debugging only)")
    ap.add_argument("--dry-run", action="store_true")
    # Worker-only flags
    ap.add_argument("--model", help=argparse.SUPPRESS)
    ap.add_argument("--structure", help=argparse.SUPPRESS)
    ap.add_argument("--engine", help=argparse.SUPPRESS)
    ap.add_argument("--repeat", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--dt-fs", type=float, default=1.0, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.worker:
        return run_worker(args)
    return run_orchestrator(args)


if __name__ == "__main__":
    sys.exit(main())
