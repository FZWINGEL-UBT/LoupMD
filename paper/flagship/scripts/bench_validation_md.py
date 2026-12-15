#!/usr/bin/env python3
"""Path A Default-Path Accuracy, Upstream MACE-POLAR Stress FD Verification, Paired-Timestep
Whole + Tiled/Wavefront NVE Conservation, Liquid Water 300 K Observables, and Large-Scale
Moving Tiled/Wavefront MD Stability.

Subcommands:
  accuracy   Default-path 3x accuracy gate vs FP64 MACE reference (all models including fixed
             POLAR-1-L, plus direct vs SPME FP64 vs SPME FP32 and FD strain verification of
             the upstream MACE-POLAR-1 stress bug). Uses clean two-venv isolation: --mace-python
             generates FP64/FP32 references, --loupmd-python evaluates LoupMD with zero PyTorch.
  nve        Paired-timestep (dt vs dt/2, 3 seeds, 20-50 ps) NVE conservation for BOTH whole-cell
             (OMAT-0, MH-1, OFF24, POLAR-1-M SPME default) AND tiled/wavefront modes.
  water_obs  300 K liquid water (216 H2O = 648 atoms) scientific MD observables for OFF24-medium
             and POLAR-1-M (SPME default): 120 ps NPT (BAOAB, 1 bar) density + 200 ps NVE
             production for O-O / O-H / H-H RDFs g(r) and Einstein MSD self-diffusion D.
  large_md   200k-1M atom SrTiO3 moving 5-10 ps tiled/wavefront MD stability on 1 GPU, recording
             T(t), E_pot(t), E_kin(t), E_tot(t), rebuilds, and real NVML peak VRAM.
  all        Run all 4 validation suites sequentially.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_common as bc  # noqa: E402
import bench_capacity as bcap  # noqa: E402
import prep_structures as ps  # noqa: E402

# LoupMD 3x gate floors (exact match to loupmd/config.py)
GATE_FACTOR = 3.0
GATE_ENERGY_FLOOR_MEV_PER_ATOM = 0.01
GATE_FORCE_FLOOR_EV_PER_A = 1e-5
GATE_STRESS_FLOOR_EV_PER_A3 = 1e-7

# Default models for each accuracy set
INORGANIC_MODELS = ("omat0-medium", "omat0-small", "mh1-omat", "polar1-s", "polar1-m", "polar1-l")
WATER_MODELS = ("off24-medium", "polar1-s", "polar1-m", "polar1-l", "omol0-xl")


# --------------------------------------------------------------------------- self-built gate configs

def build_self_built_gate_configs(set_name: str, structures_dir: Path, seed: int = 20261215) -> list[tuple[str, Any]]:
    """Build deterministic self-built strained & rattled accuracy-gate structures (ZERO MP CIFs)."""
    from ase import Atoms
    from ase.build import bulk

    rng = np.random.default_rng(seed)

    def deform_and_rattle(bases, schedule):
        out = []
        for name, base in bases:
            for k, (strain, rattle) in enumerate(schedule):
                at = base.copy()
                F = np.eye(3) + strain * np.array([
                    [1.0, 0.10, -0.05],
                    [0.10, 0.80, 0.07],
                    [-0.05, 0.07, 1.20],
                ])
                at.set_cell(at.cell.array @ F.T, scale_atoms=True)
                at.positions = at.positions + rng.normal(0.0, rattle, size=at.positions.shape)
                out.append((f"{name}_c{k}", at))
        return out

    if set_name == "inorganic":
        sto = ps.build_srtio3_unit(3.905).repeat((3, 3, 3))  # 135 atoms
        nacl = bulk("NaCl", "rocksalt", a=5.640, cubic=True).repeat((2, 2, 2))  # 64 atoms
        nanbo3 = Atoms(
            symbols=["Na", "Nb", "O", "O", "O"],
            scaled_positions=[
                (0.0, 0.0, 0.0), (0.5, 0.5, 0.5),
                (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
            ],
            cell=[3.91, 3.91, 3.91],
            pbc=True,
        ).repeat((3, 3, 3))  # 135 atoms
        si = bulk("Si", "diamond", a=5.431, cubic=True).repeat((3, 3, 3))  # 216 atoms
        bases = [("SrTiO3_135", sto), ("NaCl_64", nacl), ("NaNbO3_135", nanbo3), ("Si_216", si)]
        return deform_and_rattle(bases, [(0.02, 0.05), (-0.015, 0.08)])

    if set_name == "water":
        w648_path = bc.resolve_structure_path("water_648", structures_dir)
        w648, _ = bc.load_structure_bundle(w648_path)
        # Also include a compact 64-molecule (192-atom) self-built liquid box for fast CPU FP64 refs
        w192 = ps._pack_water_box(64, density_g_cm3=1.0, seed=seed + 77)
        bases = [("water_192", w192), ("water_648", w648)]
        return deform_and_rattle(bases, [(0.01, 0.02), (-0.008, 0.04)])

    if set_name == "close_contact":
        # Close-contact (< 1.0 A) robustness cell (Rule 7) on SrTiO3 and water
        sto = ps.build_srtio3_unit(3.905).repeat((2, 2, 2))
        sto.positions[0] += np.array([0.45, 0.45, 0.0])  # brings Sr-O closer (~1.3 A -> push an O-O to 0.95 A)
        # Specifically move two O atoms to 0.95 A separation
        o_idx = np.where(sto.numbers == 8)[0]
        vec = sto.positions[o_idx[1]] - sto.positions[o_idx[0]]
        vec /= max(np.linalg.norm(vec), 1e-8)
        sto.positions[o_idx[1]] = sto.positions[o_idx[0]] + 0.95 * vec
        return [("SrTiO3_close_0.95A", sto)]

    raise ValueError(f"Unknown accuracy config set {set_name!r}")


# --------------------------------------------------------------------------- MACE FP64/FP32 reference worker

@contextmanager
def _frozen_polar_kset(cutoff, cell):
    """Freeze integer reciprocal indices during central-difference strain FD for PolarMACE."""
    import torch
    import mace.modules.extensions as extensions

    original = extensions.compute_k_vectors_flat
    cell_t = torch.as_tensor(np.asarray(cell), dtype=cutoff.dtype, device=cutoff.device)[None]
    recip = 2.0 * np.pi * torch.linalg.inv(cell_t.transpose(-1, -2))
    with torch.no_grad():
        vecs, _, batch, zero = original(cutoff, cell_t, recip)
        indices = (vecs @ torch.linalg.inv(recip[0])).round()

    def fixed(cutoff_, cell_vectors, r_cell_vectors):
        v = indices @ r_cell_vectors[0]
        return v, (v * v).sum(-1), batch, zero

    with patch.object(extensions, "compute_k_vectors_flat", fixed):
        yield len(indices)


def _compute_polar_fd_stress(calc64, atoms, h: float = 1e-5) -> np.ndarray:
    """Exact central-difference symmetric strain derivative of PolarMACE FP64 energy."""
    volume = atoms.get_volume()
    stress = np.zeros((3, 3), dtype=np.float64)

    def eval_e(eps):
        at = atoms.copy()
        F = np.eye(3) + eps
        at.set_cell(atoms.cell.array @ F, scale_atoms=False)
        at.positions = atoms.positions @ F
        at.calc = calc64
        return float(at.get_potential_energy())

    with _frozen_polar_kset(calc64.models[0].kspace_cutoff, atoms.cell.array):
        for i in range(3):
            for j in range(i, 3):
                eps = np.zeros((3, 3), dtype=np.float64)
                eps[i, j] = eps[j, i] = h
                val = (eval_e(eps) - eval_e(-eps)) / (2.0 * h * volume * (1.0 if i == j else 2.0))
                stress[i, j] = stress[j, i] = val
    return stress


def run_ref_worker(args) -> int:
    """Compute and cache FP64 & FP32 MACE references (plus PolarMACE FD stress verification)."""
    import torch
    from mace.calculators import MACECalculator

    spec = bc.MODELS[args.model]
    ckpt = bc.resolve_model_path(args.model, model_dirs=args.model_dir, verify=True)
    configs = build_self_built_gate_configs(args.config_set, args.structures_dir, seed=args.seed)

    # Disable TF32 so FP32 reference is strict IEEE float32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = args.ref_device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"

    kw_base: dict[str, Any] = {"model_paths": str(ckpt), "device": dev, "model_type": spec.model_type}
    if spec.head:
        kw_base["head"] = spec.head

    calc64 = MACECalculator(default_dtype="float64", **kw_base)
    calc32 = MACECalculator(default_dtype="float32", **kw_base)

    arrays: dict[str, Any] = {
        "config_names": np.array([name for name, _ in configs]),
        "ref_device": np.array(dev),
        "model_key": np.array(args.model),
    }
    fd_bug_report: list[dict[str, Any]] = []

    for i, (name, at) in enumerate(configs):
        a = at.copy()
        if spec.charge is not None:
            a.info["charge"] = int(spec.charge)
        if spec.spin_multiplicity is not None:
            a.info["spin"] = int(spec.spin_multiplicity)
        arrays[f"numbers_{i}"] = np.asarray(a.get_atomic_numbers(), dtype=np.int32)
        arrays[f"positions_{i}"] = np.asarray(a.positions, dtype=np.float64)
        arrays[f"cell_{i}"] = np.asarray(a.cell.array, dtype=np.float64)
        arrays[f"pbc_{i}"] = np.asarray(a.pbc, dtype=np.bool_)

        a.calc = calc64
        e64 = float(a.get_potential_energy())
        f64 = np.asarray(a.get_forces(), dtype=np.float64)
        s64_autograd = np.asarray(a.get_stress(voigt=False), dtype=np.float64)

        a.calc = calc32
        e32 = float(a.get_potential_energy())
        f32 = np.asarray(a.get_forces(), dtype=np.float64)
        s32_autograd = np.asarray(a.get_stress(voigt=False), dtype=np.float64)

        s64_true = s64_autograd
        if spec.is_long_range:
            # Verify upstream MACE-POLAR-1 stress bug via multi-h central-difference FD
            s_fd_1e5 = _compute_polar_fd_stress(calc64, a, h=1e-5)
            s64_true = s_fd_1e5
            if i == 0:
                s_fd_3e5 = _compute_polar_fd_stress(calc64, a, h=3e-5)
                fd_conv = float(np.max(np.abs(s_fd_1e5 - s_fd_3e5)))
            else:
                fd_conv = None
            upstream_err_ev_a3 = float(np.max(np.abs(s64_autograd - s_fd_1e5)))
            upstream_err_gpa = upstream_err_ev_a3 * 160.2176634
            fd_bug_report.append({
                "config": name,
                "natoms": int(len(a)),
                "upstream_autograd_vs_fd_max_eV_A3": upstream_err_ev_a3,
                "upstream_autograd_vs_fd_max_GPa": upstream_err_gpa,
                "fd_h_convergence_max_eV_A3": fd_conv,
            })

        arrays[f"e64_{i}"] = np.array(e64, dtype=np.float64)
        arrays[f"f64_{i}"] = f64
        arrays[f"s64_{i}"] = s64_true
        arrays[f"s64_autograd_{i}"] = s64_autograd
        arrays[f"e32_{i}"] = np.array(e32, dtype=np.float64)
        arrays[f"f32_{i}"] = f32
        arrays[f"s32_{i}"] = s32_autograd

    args.ref_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.ref_file, **arrays)
    bc.atomic_write_json(
        args.ref_file.with_suffix(".meta.json"),
        {
            "model": args.model,
            "config_set": args.config_set,
            "ref_device": dev,
            "software": bc.collect_software_metadata("mace_cueq"),
            "polar_upstream_stress_bug_fd": fd_bug_report,
        },
    )
    print(f"[ref] Saved {len(configs)} configs for {args.model}/{args.config_set} -> {args.ref_file}", flush=True)
    return 0


def run_loupmd_gate_worker(args) -> int:
    """Evaluate LoupMD (ZERO PyTorch!) against saved FP64/FP32 reference .npz."""
    import loupmd as lm
    from ase import Atoms

    spec = bc.MODELS[args.model]
    ckpt = bc.resolve_model_path(args.model, model_dirs=args.model_dir, verify=True)
    z = np.load(args.ref_file, allow_pickle=False)
    names = [str(x) for x in z["config_names"]]

    ff = lm.load(
        str(ckpt),
        head=spec.head,
        sha256=spec.sha256,
        charge=spec.charge,
        spin_multiplicity=spec.spin_multiplicity,
    )

    rows: list[dict[str, Any]] = []
    all_pass = True

    for i, name in enumerate(names):
        at = Atoms(
            numbers=np.asarray(z[f"numbers_{i}"], dtype=np.int32),
            positions=np.asarray(z[f"positions_{i}"], dtype=np.float64),
            cell=np.asarray(z[f"cell_{i}"], dtype=np.float64),
            pbc=tuple(bool(x) for x in z[f"pbc_{i}"]),
        )
        eng = ff.new_engine(at, skin=0.5)
        e_lm, f_lm, s_lm = eng.evaluate(at.positions, at.cell.array, compute_stress=True)
        if hasattr(eng, "close"):
            eng.close()

        e64 = float(z[f"e64_{i}"])
        f64 = np.asarray(z[f"f64_{i}"], dtype=np.float64)
        s64 = np.asarray(z[f"s64_{i}"], dtype=np.float64)
        e32 = float(z[f"e32_{i}"])
        f32 = np.asarray(z[f"f32_{i}"], dtype=np.float64)
        s32 = np.asarray(z[f"s32_{i}"], dtype=np.float64)
        s64_auto = np.asarray(z[f"s64_autograd_{i}"], dtype=np.float64)

        n = len(at)
        de_lm_mev = abs(float(e_lm) - e64) * 1000.0 / n
        de_32_mev = abs(e32 - e64) * 1000.0 / n
        df_vec = np.asarray(f_lm, dtype=np.float64) - f64
        df_lm_max = float(np.max(np.abs(df_vec)))
        df_lm_rms = float(np.sqrt(np.mean(df_vec ** 2)))
        df_lm_mean_signed = float(np.mean(df_vec))  # tensor-core bias check
        df_32_vec = f32 - f64
        df_32_max = float(np.max(np.abs(df_32_vec)))
        df_32_rms = float(np.sqrt(np.mean(df_32_vec ** 2)))

        ds_lm = np.asarray(s_lm, dtype=np.float64) - s64
        ds_lm_max = float(np.max(np.abs(ds_lm)))
        ds_lm_rms = float(np.sqrt(np.mean(ds_lm ** 2)))
        # For PolarMACE, MACE FP32 autograd stress carries the upstream bug; use |s32 - s64_auto| as FP32 roundoff yardstick
        ds_32_ref = (s32 - s64_auto) if spec.is_long_range else (s32 - s64)
        ds_32_max = float(np.max(np.abs(ds_32_ref)))

        e_tol = max(GATE_FACTOR * de_32_mev, GATE_ENERGY_FLOOR_MEV_PER_ATOM)
        f_tol = max(GATE_FACTOR * df_32_max, GATE_FORCE_FLOOR_EV_PER_A)
        s_tol = max(GATE_FACTOR * ds_32_max, GATE_STRESS_FLOOR_EV_PER_A3)

        e_ratio = de_lm_mev / max(de_32_mev, GATE_ENERGY_FLOOR_MEV_PER_ATOM / GATE_FACTOR)
        f_ratio = df_lm_max / max(df_32_max, GATE_FORCE_FLOOR_EV_PER_A / GATE_FACTOR)
        s_ratio = ds_lm_max / max(ds_32_max, GATE_STRESS_FLOOR_EV_PER_A3 / GATE_FACTOR)

        passed = (de_lm_mev <= e_tol) and (df_lm_max <= f_tol) and (ds_lm_max <= s_tol)
        if not passed:
            all_pass = False

        rows.append({
            "model": args.model,
            "variant": args.variant,
            "config_set": args.config_set,
            "config": name,
            "natoms": int(n),
            "dE_meV_per_atom": de_lm_mev,
            "mace_f32_dE_meV_per_atom": de_32_mev,
            "dE_ratio": e_ratio,
            "dF_max_meV_per_A": df_lm_max * 1000.0,
            "dF_rms_meV_per_A": df_lm_rms * 1000.0,
            "dF_mean_signed_meV_per_A": df_lm_mean_signed * 1000.0,
            "mace_f32_dF_max_meV_per_A": df_32_max * 1000.0,
            "mace_f32_dF_rms_meV_per_A": df_32_rms * 1000.0,
            "dF_ratio": f_ratio,
            "dS_max_meV_per_A3": ds_lm_max * 1000.0,
            "dS_rms_meV_per_A3": ds_lm_rms * 1000.0,
            "mace_f32_dS_max_meV_per_A3": ds_32_max * 1000.0,
            "dS_ratio": s_ratio,
            "passed_3x_gate": bool(passed),
        })

    out = {
        "benchmark": "accuracy_gate",
        "model": args.model,
        "variant": args.variant,
        "config_set": args.config_set,
        "all_passed": all_pass,
        "hardware": bc.collect_hardware_metadata(args.gpu),
        "software": bc.collect_software_metadata(
            "loupmd", wheel_path=args.wheel_path, wheel_sha256=args.wheel_sha256, git_sha=args.git_sha
        ),
        "configs": rows,
    }
    bc.atomic_write_json(args.out, out)
    worst_f = max(r["dF_max_meV_per_A"] for r in rows)
    worst_fr = max(r["dF_ratio"] for r in rows)
    print(json.dumps({
        "model": args.model, "variant": args.variant, "set": args.config_set,
        "pass": all_pass, "worst_dF_meV_A": round(worst_f, 4), "worst_F_ratio": round(worst_fr, 3),
    }), flush=True)
    return 0


# --------------------------------------------------------------------------- paired-timestep NVE

def _run_nve_single(
    ff,
    atoms,
    *,
    dt_fs: float,
    total_ps: float,
    capacity_mode: str,
    receivers: int | None,
    sample_every_fs: float,
    skin_A: float,
    gpu_index: int,
) -> dict[str, Any]:
    import loupmd as lm
    from loupmd.config import CapacityConfig

    n_steps = int(round((total_ps * 1000.0) / dt_fs))
    sample_every = max(1, int(round(sample_every_fs / dt_fs)))
    cap_cfg = CapacityConfig(mode=capacity_mode, receivers=receivers if receivers and receivers > 0 else None)

    monitor = bc.NvmlMonitor(gpu_index=gpu_index, track_pid=os.getpid(), interval_s=0.05)
    monitor.start()
    try:
        sim = lm.Simulation(
            atoms,
            ff,
            integrator=lm.integrators.NVE(timestep_fs=dt_fs, fixcm=True),
            output=None,
            skin=skin_A,
            capacity=cap_cfg,
        )
        sim.start()
        exec_pre = bc.extract_loup_execution(sim)

        times_ps = [0.0]
        at0 = sim.atoms
        e_pot = [float(at0.get_potential_energy())]
        e_kin = [float(at0.get_kinetic_energy())]
        temps = [bc.compute_temperature_K(at0, fixcm=True)]
        rebuilds = 0
        dangerous = 0
        steps_done = 0
        t_wall0 = time.perf_counter()

        while steps_done < n_steps:
            chunk = min(sample_every, n_steps - steps_done)
            summary = sim.run(steps=chunk)
            steps_done += chunk
            rebuilds += int(summary.rebuilds)
            dangerous += int(summary.dangerous_builds)
            cur = sim.atoms
            times_ps.append(steps_done * dt_fs / 1000.0)
            e_pot.append(float(cur.get_potential_energy()))
            e_kin.append(float(cur.get_kinetic_energy()))
            temps.append(float(summary.final_temperature_K))

        wall_s = time.perf_counter() - t_wall0
        exec_post = bc.extract_loup_execution(sim)
        sim.close()
    finally:
        nvml = monitor.stop()
        rss = bc.host_peak_rss_gib()

    t_arr = np.asarray(times_ps, dtype=np.float64)
    ep_arr = np.asarray(e_pot, dtype=np.float64)
    ek_arr = np.asarray(e_kin, dtype=np.float64)
    et_arr = ep_arr + ek_arr
    et_mev_atom = (et_arr - et_arr[0]) * 1000.0 / float(len(atoms))
    slope = float(np.polyfit(t_arr, et_mev_atom, 1)[0])
    detrended = et_mev_atom - (slope * t_arr + np.mean(et_mev_atom - slope * t_arr))
    std_raw = float(np.std(et_mev_atom, ddof=1))
    std_detrended = float(np.std(detrended, ddof=1))
    return {
        "dt_fs": dt_fs,
        "total_ps": total_ps,
        "n_steps": n_steps,
        "wall_s": wall_s,
        "ms_per_step": wall_s * 1000.0 / n_steps,
        "rebuilds": rebuilds,
        "dangerous_builds": dangerous,
        "drift_mev_per_atom_ps": slope,
        "std_etot_mev_per_atom": std_raw,
        "std_etot_detrended_mev_per_atom": std_detrended,
        "mean_temp_K": float(np.mean(temps)),
        "final_temp_K": float(temps[-1]),
        "nvml_peak_gib": nvml["nvml_peak_gib"],
        "host_peak_rss_gib": rss["host_peak_rss_gib"],
        "execution_pre": exec_pre,
        "execution_post": exec_post,
        "_series": {
            "t_ps": t_arr,
            "e_pot_eV": ep_arr,
            "e_kin_eV": ek_arr,
            "e_tot_eV": et_arr,
            "temp_K": np.asarray(temps, dtype=np.float64),
        },
    }


def run_nve_worker(args) -> int:
    import loupmd as lm

    spec = bc.MODELS[args.model]
    ckpt = bc.resolve_model_path(args.model, model_dirs=args.model_dir, verify=True)
    struct_path = bc.resolve_structure_path(args.structure, args.structures_dir)
    base_atoms, struct_sha = bc.load_structure_bundle(struct_path)

    ff = lm.load(
        str(ckpt),
        head=spec.head,
        sha256=spec.sha256,
        charge=spec.charge,
        spin_multiplicity=spec.spin_multiplicity,
    )

    # Brief 1 ps NVT equilibration per seed so each seed starts from an independent equilibrated 300 K microstate
    eq_atoms = base_atoms.copy()
    ps.set_exact_300k_velocities(eq_atoms, temperature_K=300.0, seed=args.seed)
    eq_steps = max(200, int(round((args.eq_ps * 1000.0) / args.dt_fs)))
    sim_eq = lm.Simulation(
        eq_atoms,
        ff,
        integrator=lm.integrators.Langevin(timestep_fs=args.dt_fs, temperature_K=300.0, friction_per_fs=0.01, fixcm=True),
        output=None,
        seed=args.seed,
        skin=0.5,
        capacity="auto",
    )
    sim_eq.start()
    sim_eq.run(steps=eq_steps)
    start_atoms = sim_eq.atoms.copy()
    sim_eq.close()

    cap_mode = args.capacity_mode
    res_base = _run_nve_single(
        ff, start_atoms, dt_fs=args.dt_fs, total_ps=args.nve_ps,
        capacity_mode=cap_mode, receivers=args.receivers,
        sample_every_fs=args.sample_every_fs, skin_A=0.5, gpu_index=args.gpu,
    )
    res_half = _run_nve_single(
        ff, start_atoms, dt_fs=args.dt_fs / 2.0, total_ps=args.nve_ps,
        capacity_mode=cap_mode, receivers=args.receivers,
        sample_every_fs=args.sample_every_fs, skin_A=0.5, gpu_index=args.gpu,
    )

    series_path = args.out.with_suffix(".series.npz")
    np.savez(
        series_path,
        **{f"base_{k}": v for k, v in res_base.pop("_series").items()},
        **{f"half_{k}": v for k, v in res_half.pop("_series").items()},
    )
    ratio_raw = res_base["std_etot_mev_per_atom"] / max(res_half["std_etot_mev_per_atom"], 1e-12)
    ratio_detrend = (
        res_base["std_etot_detrended_mev_per_atom"]
        / max(res_half["std_etot_detrended_mev_per_atom"], 1e-12)
    )
    out = {
        "benchmark": "paired_nve",
        "model": args.model,
        "structure": args.structure,
        "structure_sha256": struct_sha,
        "natoms": int(len(start_atoms)),
        "capacity_mode": cap_mode,
        "receivers": args.receivers,
        "seed": args.seed,
        "dt_base_fs": args.dt_fs,
        "dt_half_fs": args.dt_fs / 2.0,
        "nve_ps": args.nve_ps,
        "shadow_ratio_raw": ratio_raw,
        "shadow_ratio_detrended": ratio_detrend,
        "base": res_base,
        "half": res_half,
        "series_file": series_path.name,
        "hardware": bc.collect_hardware_metadata(args.gpu),
        "software": bc.collect_software_metadata(
            "loupmd", wheel_path=args.wheel_path, wheel_sha256=args.wheel_sha256, git_sha=args.git_sha
        ),
        "status": "ok",
    }
    bc.atomic_write_json(args.out, out)
    print(json.dumps({
        "model": args.model, "mode": cap_mode, "seed": args.seed,
        "drift_base": round(res_base["drift_mev_per_atom_ps"], 5),
        "drift_half": round(res_half["drift_mev_per_atom_ps"], 5),
        "shadow_ratio": round(ratio_detrend, 3),
    }), flush=True)
    return 0


# --------------------------------------------------------------------------- liquid water observables

def compute_water_rdfs(
    frames_pos: np.ndarray,
    numbers: np.ndarray,
    box_L: float,
    r_max: float = 9.0,
    dr: float = 0.02,
) -> dict[str, Any]:
    """Compute O-O, O-H, and H-H radial distribution functions g(r) averaged over trajectory frames."""
    n_frames = len(frames_pos)
    n_bins = int(math.floor(r_max / dr))
    edges = np.linspace(0.0, n_bins * dr, n_bins + 1)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    vol = box_L ** 3

    o_idx = np.where(numbers == 8)[0]
    h_idx = np.where(numbers == 1)[0]
    n_o, n_h = len(o_idx), len(h_idx)

    hist_oo = np.zeros(n_bins, dtype=np.float64)
    hist_oh = np.zeros(n_bins, dtype=np.float64)
    hist_hh = np.zeros(n_bins, dtype=np.float64)

    for f in range(n_frames):
        pos = frames_pos[f]
        po = pos[o_idx]
        ph = pos[h_idx]

        # O-O
        dv = po[:, None, :] - po[None, :, :]
        dv -= box_L * np.round(dv / box_L)
        d = np.sqrt(np.sum(dv * dv, axis=-1))
        d_oo = d[np.triu_indices(n_o, k=1)]
        hist_oo += 2.0 * np.histogram(d_oo, bins=edges)[0]

        # O-H
        dv = po[:, None, :] - ph[None, :, :]
        dv -= box_L * np.round(dv / box_L)
        d_oh = np.sqrt(np.sum(dv * dv, axis=-1)).ravel()
        hist_oh += np.histogram(d_oh, bins=edges)[0]

        # H-H
        dv = ph[:, None, :] - ph[None, :, :]
        dv -= box_L * np.round(dv / box_L)
        d = np.sqrt(np.sum(dv * dv, axis=-1))
        d_hh = d[np.triu_indices(n_h, k=1)]
        hist_hh += 2.0 * np.histogram(d_hh, bins=edges)[0]

    g_oo = hist_oo / (n_frames * n_o * (n_o / vol) * shell_vol)
    g_oh = hist_oh / (n_frames * n_o * (n_h / vol) * shell_vol)
    g_hh = hist_hh / (n_frames * n_h * (n_h / vol) * shell_vol)

    # First O-O peak & first minimum -> coordination number
    peak_mask = (r_centers >= 2.4) & (r_centers <= 3.3)
    i_peak = int(np.where(peak_mask)[0][np.argmax(g_oo[peak_mask])])
    min_mask = (r_centers > r_centers[i_peak]) & (r_centers <= 4.0)
    i_min = int(np.where(min_mask)[0][np.argmin(g_oo[min_mask])])
    coord_mask = r_centers <= r_centers[i_min]
    n_coord = float(4.0 * np.pi * (n_o / vol) * np.trapezoid(
        (r_centers[coord_mask] ** 2) * g_oo[coord_mask], r_centers[coord_mask]
    )) if hasattr(np, "trapezoid") else float(4.0 * np.pi * (n_o / vol) * np.trapz(
        (r_centers[coord_mask] ** 2) * g_oo[coord_mask], r_centers[coord_mask]
    ))

    return {
        "r_A": r_centers,
        "g_OO": g_oo,
        "g_OH": g_oh,
        "g_HH": g_hh,
        "g_OO_first_peak_r_A": float(r_centers[i_peak]),
        "g_OO_first_peak_height": float(g_oo[i_peak]),
        "g_OO_first_min_r_A": float(r_centers[i_min]),
        "g_OO_first_min_height": float(g_oo[i_min]),
        "g_OO_coordination_number": n_coord,
    }


def compute_msd_diffusion(
    unwrapped_o_pos: np.ndarray,
    frame_dt_ps: float,
    box_L: float,
    temperature_K: float = 300.0,
    fit_start_ps: float = 5.0,
    fit_end_ps: float = 25.0,
) -> dict[str, Any]:
    """Compute oxygen MSD(t) via FFT/multi-origin averaging, Einstein D_PBC, and Yeh-Hummer D_inf."""
    n_frames, n_o, _ = unwrapped_o_pos.shape
    max_lag = min(n_frames // 2, int(round(max(fit_end_ps * 1.5, 30.0) / frame_dt_ps)))
    lags_ps = np.arange(max_lag + 1, dtype=np.float64) * frame_dt_ps
    msd = np.zeros(max_lag + 1, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        diff = unwrapped_o_pos[lag:] - unwrapped_o_pos[:-lag]
        msd[lag] = float(np.mean(np.sum(diff * diff, axis=-1)))

    # Fit window [fit_start_ps, min(fit_end_ps, lags_ps[-1])]
    f_end = min(fit_end_ps, float(lags_ps[-1]))
    f_start = min(fit_start_ps, 0.25 * f_end)
    mask = (lags_ps >= f_start) & (lags_ps <= f_end)
    slope_a2_per_ps = float(np.polyfit(lags_ps[mask], msd[mask], 1)[0])
    # 1 A^2 / ps = 1e-8 m^2 / s = 1e-4 cm^2 / s = 0.1 * 10^-9 m^2 / s
    d_pbc_a2_ps = slope_a2_per_ps / 6.0
    d_pbc_1e9_m2_s = d_pbc_a2_ps * 10.0  # 1 A^2/ps = 1e-8 m^2/s = 10 x 10^-9 m^2/s

    # Block-split SEM across 4 trajectory chunks
    block_d = []
    chunk = n_frames // 4
    if chunk > max(10, int(round(f_end / frame_dt_ps))):
        for b in range(4):
            sub = unwrapped_o_pos[b * chunk : (b + 1) * chunk]
            b_max = min(len(sub) // 2, int(round(f_end / frame_dt_ps)))
            b_lags = np.arange(b_max + 1, dtype=np.float64) * frame_dt_ps
            b_msd = np.zeros(b_max + 1, dtype=np.float64)
            for lag in range(1, b_max + 1):
                df = sub[lag:] - sub[:-lag]
                b_msd[lag] = float(np.mean(np.sum(df * df, axis=-1)))
            bm = (b_lags >= f_start) & (b_lags <= min(f_end, b_lags[-1]))
            if np.sum(bm) >= 3:
                block_d.append(float(np.polyfit(b_lags[bm], b_msd[bm], 1)[0]) / 6.0 * 10.0)
    d_sem = (float(np.std(block_d, ddof=1)) / math.sqrt(len(block_d))) if len(block_d) >= 2 else None

    # Yeh-Hummer (JPCB 108, 15873, 2004) finite-size correction: dD = k_B T * xi / (6 pi eta L)
    # Using experimental water viscosity eta = 0.89e-3 Pa s at 300 K, xi = 2.837297
    kb_si = 1.380649e-23
    eta_si = 0.89e-3
    L_m = box_L * 1e-10
    delta_d_yh_1e9_m2_s = (kb_si * temperature_K * 2.837297 / (6.0 * math.pi * eta_si * L_m)) * 1e9

    return {
        "lags_ps": lags_ps,
        "msd_A2": msd,
        "fit_window_ps": [f_start, f_end],
        "D_PBC_1e9_m2_s": d_pbc_1e9_m2_s,
        "D_PBC_sem_1e9_m2_s": d_sem,
        "D_YH_correction_1e9_m2_s": delta_d_yh_1e9_m2_s,
        "D_inf_1e9_m2_s": d_pbc_1e9_m2_s + delta_d_yh_1e9_m2_s,
    }


def run_water_obs_worker(args) -> int:
    import loupmd as lm

    spec = bc.MODELS[args.model]
    ckpt = bc.resolve_model_path(args.model, model_dirs=args.model_dir, verify=True)
    struct_path = bc.resolve_structure_path("water_648", args.structures_dir)
    atoms, struct_sha = bc.load_structure_bundle(struct_path)

    ff = lm.load(str(ckpt), head=spec.head, sha256=spec.sha256)
    dt_fs = 0.5

    # --- Stage A: NPT equilibration & density measurement (BAOAB / LangevinBAOAB, 1 bar = 0.0001 GPa, 300 K)
    npt_steps = int(round((args.npt_ps * 1000.0) / dt_fs))
    npt_sample_steps = max(1, int(round(50.0 / dt_fs)))  # sample every 50 fs
    sim_npt = lm.Simulation(
        atoms,
        ff,
        integrator=lm.integrators.LangevinBAOAB(
            timestep_fs=dt_fs,
            temperature_K=300.0,
            friction_per_fs=0.005,
            pressure_GPa=0.0001,  # 1 bar = 1e-4 GPa
            barostat_tau_fs=1000.0,
            cell_mode="hydrostatic",
        ),
        output=None,
        seed=args.seed,
        skin=0.5,
        capacity="auto",
    )
    sim_npt.start()
    npt_t, npt_rho, npt_vol, npt_T = [], [], [], []
    done = 0
    t0_npt = time.perf_counter()
    while done < npt_steps:
        ch = min(npt_sample_steps, npt_steps - done)
        s = sim_npt.run(steps=ch)
        done += ch
        cur = sim_npt.atoms
        npt_t.append(done * dt_fs / 1000.0)
        npt_rho.append(bc.compute_density_g_cm3(cur))
        npt_vol.append(float(cur.get_volume()))
        npt_T.append(float(s.final_temperature_K))
    npt_wall_s = time.perf_counter() - t0_npt
    eq_atoms = sim_npt.atoms.copy()
    sim_npt.close()

    npt_t_arr = np.asarray(npt_t, dtype=np.float64)
    npt_rho_arr = np.asarray(npt_rho, dtype=np.float64)
    npt_vol_arr = np.asarray(npt_vol, dtype=np.float64)
    discard_ps = min(args.npt_discard_ps, 0.4 * args.npt_ps)
    prod_mask = npt_t_arr >= discard_ps
    rho_mean = float(np.mean(npt_rho_arr[prod_mask]))
    rho_std = float(np.std(npt_rho_arr[prod_mask], ddof=1))
    # 4-block SEM for correlated density series
    rho_prod = npt_rho_arr[prod_mask]
    blocks = np.array_split(rho_prod, 4)
    rho_sem = float(np.std([np.mean(b) for b in blocks], ddof=1) / math.sqrt(4))
    mean_vol = float(np.mean(npt_vol_arr[prod_mask]))
    L_eq = mean_vol ** (1.0 / 3.0)

    # Rescale box smoothly to exact equilibrium density L_eq, run 10 ps NVT thermalization, then NVE production
    eq_atoms.set_cell([L_eq, L_eq, L_eq], scale_atoms=True)
    nvt_eq_steps = int(round((args.nvt_eq_ps * 1000.0) / dt_fs))
    sim_nvt = lm.Simulation(
        eq_atoms,
        ff,
        integrator=lm.integrators.CSVR(timestep_fs=dt_fs, temperature_K=300.0, tau_fs=100.0, fixcm=True),
        output=None,
        seed=args.seed + 10,
        skin=0.5,
        capacity="auto",
    )
    sim_nvt.start()
    sim_nvt.run(steps=nvt_eq_steps)
    prod_start = sim_nvt.atoms.copy()
    sim_nvt.close()

    # --- Stage B: NVE production for unperturbed RDF + Einstein MSD diffusion
    prod_steps = int(round((args.prod_ps * 1000.0) / dt_fs))
    frame_every_steps = max(1, int(round(args.frame_every_fs / dt_fs)))
    frame_dt_ps = (frame_every_steps * dt_fs) / 1000.0
    sim_prod = lm.Simulation(
        prod_start,
        ff,
        integrator=lm.integrators.NVE(timestep_fs=dt_fs, fixcm=True),
        output=None,
        skin=0.5,
        capacity="auto",
    )
    sim_prod.start()
    numbers = np.asarray(prod_start.get_atomic_numbers(), dtype=np.int32)
    o_idx = np.where(numbers == 8)[0]

    n_frames = prod_steps // frame_every_steps + 1
    frames_pos = np.empty((n_frames, len(prod_start), 3), dtype=np.float64)
    unwrapped_o = np.empty((n_frames, len(o_idx), 3), dtype=np.float64)
    prod_t, prod_etot, prod_T = [], [], []

    cur = sim_prod.atoms
    frames_pos[0] = cur.positions
    unwrapped_o[0] = cur.positions[o_idx]
    prod_t.append(0.0)
    prod_etot.append(float(cur.get_potential_energy() + cur.get_kinetic_energy()))
    prod_T.append(bc.compute_temperature_K(cur, fixcm=True))

    t0_prod = time.perf_counter()
    for f_idx in range(1, n_frames):
        s = sim_prod.run(steps=frame_every_steps)
        cur = sim_prod.atoms
        pos_now = cur.positions
        frames_pos[f_idx] = pos_now
        # Unwrap oxygen displacements via minimum image between consecutive 20-fs frames
        prev_wrapped = frames_pos[f_idx - 1, o_idx]
        d_step = pos_now[o_idx] - prev_wrapped
        d_step -= L_eq * np.round(d_step / L_eq)
        unwrapped_o[f_idx] = unwrapped_o[f_idx - 1] + d_step
        prod_t.append(f_idx * frame_dt_ps)
        prod_etot.append(float(cur.get_potential_energy() + cur.get_kinetic_energy()))
        prod_T.append(float(s.final_temperature_K))
    prod_wall_s = time.perf_counter() - t0_prod
    sim_prod.close()

    # Subsample up to 1,000 evenly-spaced frames for RDF to keep post-processing fast (~2 s)
    rdf_stride = max(1, n_frames // 1000)
    rdf = compute_water_rdfs(frames_pos[::rdf_stride], numbers, L_eq)
    diff = compute_msd_diffusion(unwrapped_o, frame_dt_ps, L_eq, temperature_K=float(np.mean(prod_T)))

    et_mev = (np.asarray(prod_etot) - prod_etot[0]) * 1000.0 / len(prod_start)
    prod_drift = float(np.polyfit(np.asarray(prod_t), et_mev, 1)[0])

    curves_path = args.out.with_suffix(".curves.npz")
    np.savez(
        curves_path,
        npt_t_ps=npt_t_arr,
        npt_density_g_cm3=npt_rho_arr,
        npt_temp_K=np.asarray(npt_T, dtype=np.float64),
        prod_t_ps=np.asarray(prod_t, dtype=np.float64),
        prod_etot_eV=np.asarray(prod_etot, dtype=np.float64),
        prod_temp_K=np.asarray(prod_T, dtype=np.float64),
        r_A=rdf["r_A"],
        g_OO=rdf["g_OO"],
        g_OH=rdf["g_OH"],
        g_HH=rdf["g_HH"],
        msd_lags_ps=diff["lags_ps"],
        msd_A2=diff["msd_A2"],
    )

    out = {
        "benchmark": "water_observables",
        "model": args.model,
        "structure": "water_648",
        "structure_sha256": struct_sha,
        "natoms": int(len(prod_start)),
        "dt_fs": dt_fs,
        "npt_ps": args.npt_ps,
        "npt_discard_ps": discard_ps,
        "npt_wall_s": npt_wall_s,
        "density_mean_g_cm3": rho_mean,
        "density_std_g_cm3": rho_std,
        "density_sem_g_cm3": rho_sem,
        "L_eq_A": L_eq,
        "prod_ps": args.prod_ps,
        "prod_wall_s": prod_wall_s,
        "prod_mean_temp_K": float(np.mean(prod_T)),
        "prod_drift_mev_per_atom_ps": prod_drift,
        "g_OO_first_peak_r_A": rdf["g_OO_first_peak_r_A"],
        "g_OO_first_peak_height": rdf["g_OO_first_peak_height"],
        "g_OO_first_min_r_A": rdf["g_OO_first_min_r_A"],
        "g_OO_coordination_number": rdf["g_OO_coordination_number"],
        "D_PBC_1e9_m2_s": diff["D_PBC_1e9_m2_s"],
        "D_PBC_sem_1e9_m2_s": diff["D_PBC_sem_1e9_m2_s"],
        "D_YH_correction_1e9_m2_s": diff["D_YH_correction_1e9_m2_s"],
        "D_inf_1e9_m2_s": diff["D_inf_1e9_m2_s"],
        "curves_file": curves_path.name,
        "hardware": bc.collect_hardware_metadata(args.gpu),
        "software": bc.collect_software_metadata(
            "loupmd", wheel_path=args.wheel_path, wheel_sha256=args.wheel_sha256, git_sha=args.git_sha
        ),
        "status": "ok",
    }
    bc.atomic_write_json(args.out, out)
    print(json.dumps({
        "model": args.model,
        "rho": round(rho_mean, 4),
        "gOO_r1": round(rdf["g_OO_first_peak_r_A"], 3),
        "gOO_h1": round(rdf["g_OO_first_peak_height"], 3),
        "D_PBC": round(diff["D_PBC_1e9_m2_s"], 3),
        "D_inf": round(diff["D_inf_1e9_m2_s"], 3),
    }), flush=True)
    return 0


# --------------------------------------------------------------------------- large-scale moving MD stability

def run_large_md_worker(args) -> int:
    import loupmd as lm
    from loupmd.config import CapacityConfig

    spec = bc.MODELS[args.model]
    ckpt = bc.resolve_model_path(args.model, model_dirs=args.model_dir, verify=True)
    atoms, rep, dt_fs = bcap.build_scaled_system(
        args.system, args.large_atoms, args.structures_dir, temperature_K=300.0, seed=args.seed
    )
    ff = lm.load(str(ckpt), head=spec.head, sha256=spec.sha256)
    cap_cfg = CapacityConfig(
        mode=args.capacity_mode,
        receivers=args.receivers if args.receivers and args.receivers > 0 else None,
    )
    n_steps = int(round((args.large_ps * 1000.0) / dt_fs))
    sample_every = max(10, int(round(50.0 / dt_fs)))

    monitor = bc.NvmlMonitor(gpu_index=args.gpu, track_pid=os.getpid(), interval_s=0.1)
    monitor.start()
    try:
        integ = (
            lm.integrators.NVE(timestep_fs=dt_fs, fixcm=True)
            if args.large_ensemble == "nve"
            else lm.integrators.Langevin(timestep_fs=dt_fs, temperature_K=300.0, friction_per_fs=0.01, fixcm=True)
        )
        sim = lm.Simulation(
            atoms, ff, integrator=integ, output=None, seed=args.seed, skin=0.5, capacity=cap_cfg
        )
        t0 = time.perf_counter()
        sim.start()
        setup_s = time.perf_counter() - t0
        exec_pre = bc.extract_loup_execution(sim)

        t_ps, ep, ek, temp = [0.0], [], [], []
        at0 = sim.atoms
        ep.append(float(at0.get_potential_energy()))
        ek.append(float(at0.get_kinetic_energy()))
        temp.append(bc.compute_temperature_K(at0, fixcm=True))
        rebuilds = 0
        dangerous = 0
        done = 0
        t_run0 = time.perf_counter()
        while done < n_steps:
            ch = min(sample_every, n_steps - done)
            s = sim.run(steps=ch)
            done += ch
            rebuilds += int(s.rebuilds)
            dangerous += int(s.dangerous_builds)
            cur = sim.atoms
            t_ps.append(done * dt_fs / 1000.0)
            ep.append(float(cur.get_potential_energy()))
            ek.append(float(cur.get_kinetic_energy()))
            temp.append(float(s.final_temperature_K))
        wall_s = time.perf_counter() - t_run0
        exec_post = bc.extract_loup_execution(sim)
        sim.close()
    finally:
        nvml = monitor.stop()
        rss = bc.host_peak_rss_gib()

    t_arr = np.asarray(t_ps, dtype=np.float64)
    ep_arr = np.asarray(ep, dtype=np.float64)
    ek_arr = np.asarray(ek, dtype=np.float64)
    et_arr = ep_arr + ek_arr
    et_mev = (et_arr - et_arr[0]) * 1000.0 / len(atoms)
    drift = float(np.polyfit(t_arr, et_mev, 1)[0])
    ms_step = (wall_s * 1000.0) / n_steps

    series_path = args.out.with_suffix(".series.npz")
    np.savez(series_path, t_ps=t_arr, e_pot_eV=ep_arr, e_kin_eV=ek_arr, e_tot_eV=et_arr, temp_K=np.asarray(temp))
    out = {
        "benchmark": "large_scale_md_stability",
        "model": args.model,
        "system": args.system,
        "natoms": int(len(atoms)),
        "repeat": rep,
        "ensemble": args.large_ensemble,
        "capacity_mode": args.capacity_mode,
        "dt_fs": dt_fs,
        "total_ps": args.large_ps,
        "n_steps": n_steps,
        "setup_s": setup_s,
        "wall_s": wall_s,
        "ms_per_step": ms_step,
        "us_per_atom_step": bc.ms_to_us_per_atom(ms_step, len(atoms)),
        "ns_per_day": bc.ms_to_ns_per_day(ms_step, dt_fs),
        "rebuilds": rebuilds,
        "dangerous_builds": dangerous,
        "mean_temp_K": float(np.mean(temp)),
        "final_temp_K": float(temp[-1]),
        "drift_mev_per_atom_ps": drift,
        "nvml_peak_gib": nvml["nvml_peak_gib"],
        "host_peak_rss_gib": rss["host_peak_rss_gib"],
        "execution_pre": exec_pre,
        "execution_post": exec_post,
        "series_file": series_path.name,
        "hardware": bc.collect_hardware_metadata(args.gpu),
        "software": bc.collect_software_metadata(
            "loupmd", wheel_path=args.wheel_path, wheel_sha256=args.wheel_sha256, git_sha=args.git_sha
        ),
        "status": "ok",
    }
    bc.atomic_write_json(args.out, out)
    print(json.dumps({
        "model": args.model, "natoms": int(len(atoms)), "ps": args.large_ps,
        "ms_step": round(ms_step, 2), "rebuilds": rebuilds,
        "T_final": round(float(temp[-1]), 1), "vram_gib": round(nvml["nvml_peak_gib"] or 0.0, 3),
    }), flush=True)
    return 0


# --------------------------------------------------------------------------- orchestrator

def run_orchestrator(args) -> int:
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    lm_py = args.loupmd_python or sys.executable
    mace_py = args.mace_python
    tasks = ["accuracy", "nve", "water_obs", "large_md"] if args.task == "all" else [args.task]

    def base_flags() -> list[str]:
        fl = [
            "--structures-dir", str(args.structures_dir),
            "--gpu", str(args.gpu),
        ]
        for md in args.model_dir:
            fl.extend(["--model-dir", str(md)])
        if args.wheel_path:
            fl.extend(["--wheel-path", args.wheel_path])
        if args.wheel_sha256:
            fl.extend(["--wheel-sha256", args.wheel_sha256])
        if args.git_sha:
            fl.extend(["--git-sha", args.git_sha])
        return fl

    if "accuracy" in tasks:
        if not mace_py:
            raise SystemExit("--mace-python is required for accuracy task (FP64/FP32 reference)")
        acc_dir = outdir / "accuracy"
        refs_dir = acc_dir / "refs"
        acc_dir.mkdir(parents=True, exist_ok=True)
        models_to_gate = list(args.models) if args.models else list(dict.fromkeys(INORGANIC_MODELS + WATER_MODELS))
        all_rows = []
        for m in models_to_gate:
            sets_for_m = []
            if m in INORGANIC_MODELS:
                sets_for_m.append("inorganic")
            if m in WATER_MODELS:
                sets_for_m.append("water")
            if m == "omat0-medium":
                sets_for_m.append("close_contact")
            if not sets_for_m:
                sets_for_m = ["inorganic"]
            variants = [("default", {})]
            if bc.MODELS[m].is_long_range:
                variants.extend([
                    ("direct", {"LOUP_POLAR_KSPACE": "direct"}),
                    ("spme_fp64", {"LOUP_POLAR_KSPACE": "mesh", "LOUP_POLAR_MESH_FP32": "0"}),
                    ("spme_fp32", {"LOUP_POLAR_KSPACE": "mesh", "LOUP_POLAR_MESH_FP32": "1"}),
                ])
            for cset in sets_for_m:
                ref_file = refs_dir / f"{m}__{cset}.npz"
                if not ref_file.is_file() or not args.resume:
                    cmd_ref = [
                        mace_py, str(Path(__file__).resolve()),
                        "--worker-kind", "ref",
                        "--model", m,
                        "--config-set", cset,
                        "--ref-device", args.ref_device,
                        "--ref-file", str(ref_file),
                        "--seed", str(args.seed),
                        *base_flags(),
                    ]
                    if args.dry_run:
                        print(f"[dry-run] ref {m} {cset}", flush=True)
                    else:
                        print(f"[acc] Computing FP64/FP32 reference for {m} ({cset}) ...", flush=True)
                        subprocess.run(cmd_ref, env=bc.prepare_worker_env(gpu_index=args.gpu), check=True)
                for vname, venv in variants:
                    out_json = acc_dir / f"gate__{m}__{cset}__{vname}.json"
                    if args.resume and out_json.is_file():
                        d = json.loads(out_json.read_text())
                        all_rows.extend(d.get("configs", []))
                        continue
                    cmd_lm = [
                        lm_py, str(Path(__file__).resolve()),
                        "--worker-kind", "gate",
                        "--model", m,
                        "--config-set", cset,
                        "--variant", vname,
                        "--ref-file", str(ref_file),
                        "--out", str(out_json),
                        *base_flags(),
                    ]
                    if args.dry_run:
                        print(f"[dry-run] gate {m} {cset} {vname} env={venv}", flush=True)
                    else:
                        subprocess.run(cmd_lm, env=bc.prepare_worker_env(gpu_index=args.gpu, extra=venv), check=True)
                        d = json.loads(out_json.read_text())
                        all_rows.extend(d.get("configs", []))
        if not args.dry_run and all_rows:
            bc.write_csv(acc_dir / "accuracy_summary.csv", all_rows)

    if "nve" in tasks:
        nve_dir = outdir / "nve"
        nve_dir.mkdir(parents=True, exist_ok=True)
        # Paired-timestep NVE matrix covering BOTH whole-cell AND tiled/wavefront modes
        nve_cases = [
            ("omat0-medium", "srtio3_5000", 1.0, "whole", 0, {}),
            ("mh1-omat", "srtio3_5000", 1.0, "whole", 0, {}),
            ("off24-medium", "water_648", 0.5, "whole", 0, {}),
            ("polar1-m", "water_648", 0.5, "whole", 0, {}),
            ("omat0-medium", "srtio3_5000", 1.0, "tiled", 1024, {"LOUP_TILE_WAVEFRONT": "0", "LOUP_TILE_HOST_STATE": "0"}),
            ("omat0-medium", "srtio3_5000", 1.0, "wavefront", 1024, {"LOUP_TILE_WAVEFRONT": "1", "LOUP_TILE_HOST_STATE": "0"}),
            ("off24-medium", "water_5184", 0.5, "wavefront", 1024, {"LOUP_TILE_WAVEFRONT": "1", "LOUP_TILE_HOST_STATE": "0"}),
        ]
        if args.models:
            nve_cases = [c for c in nve_cases if c[0] in args.models]
        summary_rows = []
        for m, struct, dt_fs, cap_mode, recv, extra_env in nve_cases:
            for seed in args.nve_seeds:
                out_json = nve_dir / f"nve__{m}__{struct}__{cap_mode}__s{seed}.json"
                if args.resume and out_json.is_file():
                    d = json.loads(out_json.read_text())
                else:
                    cmd = [
                        lm_py, str(Path(__file__).resolve()),
                        "--worker-kind", "nve",
                        "--model", m,
                        "--structure", struct,
                        "--dt-fs", str(dt_fs),
                        "--nve-ps", str(args.nve_ps),
                        "--eq-ps", str(args.eq_ps),
                        "--sample-every-fs", str(args.sample_every_fs),
                        "--capacity-mode", cap_mode,
                        "--receivers", str(recv),
                        "--seed", str(seed),
                        "--out", str(out_json),
                        *base_flags(),
                    ]
                    if args.dry_run:
                        print(f"[dry-run] nve {m} {struct} {cap_mode} seed={seed} env={extra_env}", flush=True)
                        continue
                    print(f"[nve] RUN {m} {struct} {cap_mode} seed={seed} ({args.nve_ps} ps) ...", flush=True)
                    subprocess.run(cmd, env=bc.prepare_worker_env(gpu_index=args.gpu, extra=extra_env), check=True)
                    d = json.loads(out_json.read_text())
                summary_rows.append({
                    "model": m, "structure": struct, "capacity_mode": cap_mode, "seed": seed,
                    "dt_base_fs": dt_fs, "nve_ps": args.nve_ps,
                    "drift_base_meV_atom_ps": d["base"]["drift_mev_per_atom_ps"],
                    "drift_half_meV_atom_ps": d["half"]["drift_mev_per_atom_ps"],
                    "std_base_meV_atom": d["base"]["std_etot_detrended_mev_per_atom"],
                    "std_half_meV_atom": d["half"]["std_etot_detrended_mev_per_atom"],
                    "shadow_ratio_detrended": d["shadow_ratio_detrended"],
                    "rebuilds_base": d["base"]["rebuilds"],
                    "rebuilds_half": d["half"]["rebuilds"],
                })
        if not args.dry_run and summary_rows:
            bc.write_csv(nve_dir / "nve_summary.csv", summary_rows)

    if "water_obs" in tasks:
        wdir = outdir / "water_obs"
        wdir.mkdir(parents=True, exist_ok=True)
        w_models = [m for m in (args.models or ["off24-medium", "polar1-m"]) if m in WATER_MODELS]
        rows = []
        for m in w_models:
            out_json = wdir / f"water_obs__{m}.json"
            if args.resume and out_json.is_file():
                d = json.loads(out_json.read_text())
            else:
                cmd = [
                    lm_py, str(Path(__file__).resolve()),
                    "--worker-kind", "water_obs",
                    "--model", m,
                    "--npt-ps", str(args.npt_ps),
                    "--npt-discard-ps", str(args.npt_discard_ps),
                    "--nvt-eq-ps", str(args.nvt_eq_ps),
                    "--prod-ps", str(args.prod_ps),
                    "--frame-every-fs", str(args.frame_every_fs),
                    "--seed", str(args.seed),
                    "--out", str(out_json),
                    *base_flags(),
                ]
                if args.dry_run:
                    print(f"[dry-run] water_obs {m} npt={args.npt_ps}ps prod={args.prod_ps}ps", flush=True)
                    continue
                print(f"[water_obs] RUN {m} (NPT {args.npt_ps} ps + NVE {args.prod_ps} ps) ...", flush=True)
                subprocess.run(cmd, env=bc.prepare_worker_env(gpu_index=args.gpu), check=True)
                d = json.loads(out_json.read_text())
            rows.append({
                k: d.get(k) for k in (
                    "model", "density_mean_g_cm3", "density_sem_g_cm3", "L_eq_A",
                    "g_OO_first_peak_r_A", "g_OO_first_peak_height", "g_OO_coordination_number",
                    "D_PBC_1e9_m2_s", "D_PBC_sem_1e9_m2_s", "D_inf_1e9_m2_s",
                    "prod_mean_temp_K", "prod_drift_mev_per_atom_ps",
                )
            })
        if not args.dry_run and rows:
            bc.write_csv(wdir / "water_obs_summary.csv", rows)

    if "large_md" in tasks:
        ldir = outdir / "large_md"
        ldir.mkdir(parents=True, exist_ok=True)
        l_model = (args.models[0] if args.models else "omat0-medium")
        out_json = ldir / f"large_md__{l_model}__{args.system}__{args.large_atoms}__{args.capacity_mode}.json"
        cmd = [
            lm_py, str(Path(__file__).resolve()),
            "--worker-kind", "large_md",
            "--model", l_model,
            "--system", args.system,
            "--large-atoms", str(args.large_atoms),
            "--large-ps", str(args.large_ps),
            "--large-ensemble", args.large_ensemble,
            "--capacity-mode", args.capacity_mode,
            "--receivers", str(args.receivers),
            "--seed", str(args.seed),
            "--out", str(out_json),
            *base_flags(),
        ]
        if args.dry_run:
            print(f"[dry-run] large_md {l_model} N~{args.large_atoms:,} {args.large_ps}ps", flush=True)
        else:
            print(f"[large_md] RUN {l_model} {args.system} N~{args.large_atoms:,} ({args.large_ps} ps) ...", flush=True)
            subprocess.run(cmd, env=bc.prepare_worker_env(gpu_index=args.gpu), check=True)

    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Path A accuracy, paired NVE, water observables, and large MD stability.")
    ap.add_argument("--task", choices=["accuracy", "nve", "water_obs", "large_md", "all"], default="all")
    ap.add_argument("--worker-kind", choices=["ref", "gate", "nve", "water_obs", "large_md"], help=argparse.SUPPRESS)
    ap.add_argument("--outdir", type=Path, default=Path("results_validation"))
    ap.add_argument("--structures-dir", type=Path, default=bc.DEFAULT_STRUCTURES_DIR)
    ap.add_argument("--model-dir", type=Path, action="append", default=[])
    ap.add_argument("--models", nargs="+", choices=sorted(bc.MODELS))
    ap.add_argument("--loupmd-python", help="LoupMD venv Python (zero PyTorch)")
    ap.add_argument("--mace-python", help="MACE+torch venv Python (for FP64/FP32 accuracy references)")
    ap.add_argument("--ref-device", default="auto", choices=["auto", "cuda", "cpu"])
    # NVE parameters
    ap.add_argument("--nve-ps", type=float, default=20.0)
    ap.add_argument("--eq-ps", type=float, default=1.0)
    ap.add_argument("--sample-every-fs", type=float, default=20.0)
    ap.add_argument("--nve-seeds", nargs="+", type=int, default=[11, 23, 37])
    # Water observables parameters
    ap.add_argument("--npt-ps", type=float, default=120.0)
    ap.add_argument("--npt-discard-ps", type=float, default=40.0)
    ap.add_argument("--nvt-eq-ps", type=float, default=10.0)
    ap.add_argument("--prod-ps", type=float, default=200.0)
    ap.add_argument("--frame-every-fs", type=float, default=20.0)
    # Large MD stability parameters
    ap.add_argument("--system", default="srtio3", choices=["srtio3", "nacl", "water"])
    ap.add_argument("--large-atoms", type=int, default=250_000)
    ap.add_argument("--large-ps", type=float, default=5.0)
    ap.add_argument("--large-ensemble", choices=["nve", "langevin"], default="nve")
    ap.add_argument("--capacity-mode", choices=["auto", "whole", "tiled", "wavefront"], default="auto")
    ap.add_argument("--receivers", type=int, default=0)
    # Common metadata & controls
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--wheel-path")
    ap.add_argument("--wheel-sha256")
    ap.add_argument("--git-sha")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    # Worker-only args
    ap.add_argument("--model", help=argparse.SUPPRESS)
    ap.add_argument("--structure", help=argparse.SUPPRESS)
    ap.add_argument("--config-set", help=argparse.SUPPRESS)
    ap.add_argument("--variant", default="default", help=argparse.SUPPRESS)
    ap.add_argument("--ref-file", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--dt-fs", type=float, default=1.0, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.worker_kind == "ref":
        return run_ref_worker(args)
    if args.worker_kind == "gate":
        return run_loupmd_gate_worker(args)
    if args.worker_kind == "nve":
        return run_nve_worker(args)
    if args.worker_kind == "water_obs":
        return run_water_obs_worker(args)
    if args.worker_kind == "large_md":
        return run_large_md_worker(args)
    return run_orchestrator(args)


if __name__ == "__main__":
    sys.exit(main())
