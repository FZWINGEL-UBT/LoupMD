#!/usr/bin/env python3
"""Single-GPU atom capacity scaling ladder & live GPU orientation-screening benchmark.

Covers:
1. Scaling Ladder (1k -> 10k -> 100k -> 1M -> 5M -> 10M -> 26.8M -> 50M+ atoms):
   - Compares MACE+cuEquivariance (exact OOM ceiling), Symmetrix-XL (standard & fixed-workspace
     tiled OOM ceilings), and LoupMD across ALL execution tiers:
       * loupmd_auto             (default automatic plan_execution_impl dispatch)
       * loupmd_whole            (whole-cell GPU evaluation)
       * loupmd_folded_tiled     (device folded plain tiling)
       * loupmd_device_wavefront (device wavefront row pool)
       * loupmd_host_tiled       (plain aliased host state + host lists)
       * loupmd_host_wavefront   (host wavefront row pool + host lists)
   - Measures BOTH moving 300 K MD AND static energy+forces+stress in isolated fresh subprocesses.
   - Records first-call setup time, steady-state ms/step, us/atom-step, ns/day, real NVML peak
     VRAM, real host peak RSS (VmHWM / ru_maxrss), internal engine peak bytes, and exact planner
     mode selected.
   - Checks available host RAM before giant allocations so VMs/workstations never hit Linux OOM.
2. Live GPU Orientation-Screening Validation (--orientation-test):
   - Tests all 6 SO(3) axis permutations of an anisotropic vacuum slab and periodic rod live on GPU,
     recording occupied spans S_i = L_i - max_gap_i, naive longest-box-edge vs occupied-span choice,
     real NVML peak VRAM, internal engine peak bytes, tiles, mode, and step time.

Outputs:
  <outdir>/trials/*.json
  <outdir>/capacity_summary.json, <outdir>/capacity_summary.csv
  <outdir>/orientation_summary.json, <outdir>/orientation_summary.csv (when --orientation-test)
"""
from __future__ import annotations

import argparse
import itertools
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
import prep_structures as ps  # noqa: E402

DEFAULT_SIZES = [
    1_000, 5_000, 10_000, 50_000, 100_000, 250_000, 500_000,
    1_000_000, 2_500_000, 5_000_000, 10_000_000, 26_796_875, 50_000_000,
]

CAPACITY_MODES = (
    "loupmd_auto",
    "loupmd_whole",
    "loupmd_folded_tiled",
    "loupmd_device_wavefront",
    "loupmd_host_tiled",
    "loupmd_host_wavefront",
    "mace_cueq",
    "symmetrix_lammps",
    "symmetrix_lammps_mixed",
    "symmetrix_xl_standard",
    "symmetrix_xl_tiled",
)

# Conservative host-RAM budget estimates (bytes/atom) to prevent Linux OOM kills on 83/250 GiB hosts
EST_HOST_BYTES_PER_ATOM = {
    "loupmd_auto": 1350,
    "loupmd_whole": 400,
    "loupmd_folded_tiled": 800,
    "loupmd_device_wavefront": 800,
    "loupmd_host_tiled": 3200,
    "loupmd_host_wavefront": 1350,
    "mace_cueq": 1200,
    "symmetrix_lammps": 800,
    "symmetrix_lammps_mixed": 800,
    "symmetrix_xl_standard": 1000,
    "symmetrix_xl_tiled": 1000,
}


# --------------------------------------------------------------------------- scalable self-built structures

def _choose_cubic_repeat(unit_lengths: np.ndarray, n_unit: int, target_atoms: int) -> tuple[int, int, int]:
    cells = max(1.0, float(target_atoms) / float(n_unit))
    edge = (cells * float(np.prod(unit_lengths))) ** (1.0 / 3.0)
    ranges = [
        range(max(1, int(math.floor(edge / L)) - 2), int(math.ceil(edge / L)) + 3)
        for L in unit_lengths
    ]
    best = None
    for rep in itertools.product(*ranges):
        n = n_unit * rep[0] * rep[1] * rep[2]
        edges = [rep[i] * unit_lengths[i] for i in range(3)]
        score = abs(n - target_atoms) / max(1, target_atoms) + 0.25 * (max(edges) / min(edges) - 1.0)
        if best is None or score < best[0]:
            best = (score, rep)
    return best[1]  # type: ignore[index]


def build_scaled_system(
    system: str,
    target_atoms: int,
    structures_dir: Path,
    *,
    temperature_K: float = 300.0,
    seed: int = 20261215,
):
    """Build a self-contained ~target_atoms 300 K structure rapidly (block-replicated above 500k)."""
    from ase import Atoms, units

    if system == "srtio3":
        unit = ps.build_srtio3_unit()
        rattle = 0.04
        dt_fs = 1.0
    elif system == "nacl":
        unit = ps.build_nacl_unit()
        rattle = 0.05
        dt_fs = 1.0
    elif system == "water":
        w648_path = bc.resolve_structure_path("water_648", structures_dir)
        unit, _ = bc.load_structure_bundle(w648_path)
        rattle = 0.0
        dt_fs = 0.5
    else:
        raise ValueError(f"Unknown capacity system {system!r}; use srtio3, nacl, or water")

    lengths = np.diag(unit.cell.array)
    if target_atoms <= 2_000_000:
        rep = _choose_cubic_repeat(lengths, len(unit), target_atoms)
        atoms = unit.repeat(rep)
        rng = np.random.default_rng(seed)
        if rattle > 0.0:
            atoms.positions += rng.normal(0.0, rattle, size=atoms.positions.shape)
            atoms.wrap()
        ps.set_exact_300k_velocities(atoms, temperature_K=temperature_K, seed=seed + 100)
        return atoms, list(rep), dt_fs

    # Above 2M atoms: replicate a thermalized ~100k-250k block to keep Python build time ~1-2 s
    # and peak Python memory minimal (single contiguous allocation).
    block_target = 100_000 if system != "water" else 17_496
    block_rep = _choose_cubic_repeat(lengths, len(unit), block_target)
    block = unit.repeat(block_rep)
    rng = np.random.default_rng(seed)
    if rattle > 0.0:
        block.positions += rng.normal(0.0, rattle, size=block.positions.shape)
        block.wrap()
    ps.set_exact_300k_velocities(block, temperature_K=temperature_K, seed=seed + 100)

    # Exact cubic tile replication for 26,796,875 SrTiO3 (175^3 * 5) if requested
    if system == "srtio3" and target_atoms == 26_796_875:
        # 175 = 25 * 7 -> build 25x25x25 block (78,125 atoms) then repeat (7, 7, 7) = 26,796,875!
        block = unit.repeat((25, 25, 25))
        block.positions += rng.normal(0.0, rattle, size=block.positions.shape)
        block.wrap()
        ps.set_exact_300k_velocities(block, temperature_K=temperature_K, seed=seed + 100)
        outer_rep = (7, 7, 7)
    else:
        block_lengths = np.diag(block.cell.array)
        outer_rep = _choose_cubic_repeat(block_lengths, len(block), target_atoms)

    # Manual NumPy tiling avoids ASE intermediate copies when N >= 10M
    nx, ny, nz = outer_rep
    n_blk = len(block)
    n_tot = n_blk * nx * ny * nz
    b_cell = np.diag(block.cell.array)
    b_pos = np.asarray(block.positions, dtype=np.float64)
    b_vel = np.asarray(block.get_velocities(), dtype=np.float64)
    b_num = np.asarray(block.get_atomic_numbers(), dtype=np.int32)
    b_mass = np.asarray(block.get_masses(), dtype=np.float64)

    pos = np.empty((n_tot, 3), dtype=np.float64)
    vel = np.empty((n_tot, 3), dtype=np.float64)
    nums = np.tile(b_num, nx * ny * nz)
    masses = np.tile(b_mass, nx * ny * nz)

    offset = 0
    for ix in range(nx):
        sx = ix * b_cell[0]
        for iy in range(ny):
            sy = iy * b_cell[1]
            for iz in range(nz):
                sz = iz * b_cell[2]
                sl = slice(offset, offset + n_blk)
                pos[sl, 0] = b_pos[:, 0] + sx
                pos[sl, 1] = b_pos[:, 1] + sy
                pos[sl, 2] = b_pos[:, 2] + sz
                vel[sl] = b_vel
                offset += n_blk

    big = Atoms(
        numbers=nums,
        positions=pos,
        cell=[nx * b_cell[0], ny * b_cell[1], nz * b_cell[2]],
        pbc=True,
    )
    big.set_masses(masses)
    big.set_velocities(vel)
    return big, [list(block_rep), list(outer_rep)], dt_fs


# --------------------------------------------------------------------------- LoupMD mode config

def _loupmd_mode_config(mode_key: str) -> tuple[str, dict[str, str]]:
    """Return (CapacityConfig.mode, extra_env) for each LoupMD capacity tier."""
    if mode_key == "loupmd_auto":
        return "auto", {}
    if mode_key == "loupmd_whole":
        return "whole", {}
    if mode_key == "loupmd_folded_tiled":
        return "tiled", {
            "LOUP_TILE_WAVEFRONT": "0",
            "LOUP_TILE_HOST_STATE": "0",
            "LOUP_TILE_HOST_LISTS": "0",
            "LOUP_TILE_FOLD": "1",
        }
    if mode_key == "loupmd_device_wavefront":
        return "wavefront", {
            "LOUP_TILE_WAVEFRONT": "1",
            "LOUP_TILE_HOST_STATE": "0",
            "LOUP_TILE_HOST_LISTS": "0",
        }
    if mode_key == "loupmd_host_tiled":
        return "tiled", {
            "LOUP_TILE_WAVEFRONT": "0",
            "LOUP_TILE_HOST_STATE": "1",
            "LOUP_TILE_HOST_LISTS": "1",
        }
    if mode_key == "loupmd_host_wavefront":
        return "wavefront", {
            "LOUP_TILE_WAVEFRONT": "1",
            "LOUP_TILE_HOST_STATE": "1",
            "LOUP_TILE_HOST_LISTS": "1",
        }
    raise ValueError(f"Unknown LoupMD mode key {mode_key!r}")


# --------------------------------------------------------------------------- capacity worker

def _step_counts_for_size(n_atoms: int, workload: str) -> tuple[int, int]:
    if workload == "static":
        if n_atoms < 250_000:
            return 2, 5
        if n_atoms < 5_000_000:
            return 1, 3
        return 1, 2
    # Moving MD
    if n_atoms < 100_000:
        return 25, 100
    if n_atoms < 1_000_000:
        return 10, 50
    if n_atoms < 10_000_000:
        return 2, 10
    return 1, 5


def _run_capacity_loupmd(args, atoms, dt_fs: float, spec: bc.ModelSpec, ckpt: Path, rec: dict[str, Any]) -> None:
    import loupmd as lm
    from loupmd.config import CapacityConfig

    cap_mode, _ = _loupmd_mode_config(args.mode)
    cap_cfg = CapacityConfig(
        mode=cap_mode,
        memory_fraction=args.memory_fraction,
        receivers=args.receivers if args.receivers and args.receivers > 0 else None,
    )
    t_setup0 = time.perf_counter()
    ff = lm.load(
        str(ckpt),
        head=spec.head,
        sha256=spec.sha256,
        charge=spec.charge,
        spin_multiplicity=spec.spin_multiplicity,
    )

    warmups, samples = _step_counts_for_size(len(atoms), args.workload)
    if args.override_steps:
        samples = args.override_steps
    if args.override_warmups is not None:
        warmups = args.override_warmups

    if args.workload == "static":
        eng = ff.new_engine(atoms, skin=args.skin_A, capacity=cap_cfg)
        rec["engine_create_s"] = time.perf_counter() - t_setup0
        rec["execution_plan"] = bc.extract_loup_execution(ff)
        pos, cell = atoms.positions, atoms.cell.array
        times = []
        last_e, last_s = None, None
        for i in range(warmups + samples):
            t0 = time.perf_counter()
            e, f, s = eng.evaluate(pos, cell, compute_stress=True)
            dt_call = time.perf_counter() - t0
            times.append(dt_call)
            last_e, last_s = float(e), s
            if i == 0:
                rec["first_call_s"] = dt_call
                rec["setup_plus_first_s"] = time.perf_counter() - t_setup0
        meas = times[warmups:]
        med_s = statistics.median(meas)
        rec.update({
            "warmups": warmups,
            "samples": samples,
            "call_times_s": times,
            "ms_per_step": med_s * 1000.0,
            "us_per_atom_step": bc.ms_to_us_per_atom(med_s * 1000.0, len(atoms)),
            "ns_per_day": bc.ms_to_ns_per_day(med_s * 1000.0, dt_fs),
            "energy_eV": last_e,
            "stress_computed": last_s is not None,
            "execution_after": bc.extract_loup_execution(eng),
        })
        le = rec["execution_after"].get("last_execution") or {}
        if le.get("peak_bytes"):
            rec["internal_peak_gib"] = float(le["peak_bytes"]) / (1024.0 ** 3)
        if hasattr(eng, "close"):
            eng.close()
        return

    # Moving 300 K MD
    sim = lm.Simulation(
        atoms,
        ff,
        integrator=lm.integrators.Langevin(
            timestep_fs=dt_fs,
            temperature_K=args.temperature_K,
            friction_per_fs=0.01,
            fixcm=True,
        ),
        output=None,
        seed=args.seed,
        skin=args.skin_A,
        capacity=cap_cfg,
    )
    sim.start()
    rec["setup_plus_first_s"] = time.perf_counter() - t_setup0
    rec["loupmd_setup_s"] = float(sim.setup_s) if sim.setup_s is not None else None
    rec["execution_plan"] = bc.extract_loup_execution(sim)

    if warmups > 0:
        t_w0 = time.perf_counter()
        w_sum = sim.run(steps=warmups)
        rec["warmup_s"] = time.perf_counter() - t_w0
        rec["warmup_rebuilds"] = int(w_sum.rebuilds)
    else:
        rec["warmup_s"] = 0.0

    t_m0 = time.perf_counter()
    summary = sim.run(steps=samples)
    wall_s = time.perf_counter() - t_m0

    # Ensure >= 3 s window for smaller systems (< 250k atoms)
    total_steps = samples
    total_rebuilds = int(summary.rebuilds)
    if len(atoms) < 250_000 and wall_s < 3.0 and not args.override_steps:
        extra = max(20, int(math.ceil((3.0 - wall_s) * 1.15 / max(wall_s / total_steps, 1e-6))))
        t_m1 = time.perf_counter()
        sum2 = sim.run(steps=extra)
        wall_s += time.perf_counter() - t_m1
        total_steps += extra
        total_rebuilds += int(sum2.rebuilds)
        summary = sum2

    ms_per_step = (wall_s * 1000.0) / total_steps
    rec.update({
        "warmups": warmups,
        "samples": total_steps,
        "meas_wall_s": wall_s,
        "ms_per_step": ms_per_step,
        "engine_ms_per_step": float(summary.ms_per_step),
        "us_per_atom_step": bc.ms_to_us_per_atom(ms_per_step, len(atoms)),
        "ns_per_day": bc.ms_to_ns_per_day(ms_per_step, dt_fs),
        "rebuilds": total_rebuilds,
        "final_temperature_K": float(summary.final_temperature_K),
        "execution_after": bc.extract_loup_execution(sim),
    })
    le = rec["execution_after"].get("last_execution") or {}
    if le.get("peak_bytes"):
        rec["internal_peak_gib"] = float(le["peak_bytes"]) / (1024.0 ** 3)
    sim.close()


def _run_capacity_mace(args, atoms, dt_fs: float, spec: bc.ModelSpec, ckpt: Path, rec: dict[str, Any]) -> None:
    import torch
    from ase import units
    from ase.calculators.calculator import all_changes
    from ase.md.langevin import Langevin
    from mace.calculators import MACECalculator

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available for MACE+cuEquivariance")
    t0 = time.perf_counter()
    kw: dict[str, Any] = {
        "model_paths": str(ckpt),
        "device": "cuda",
        "default_dtype": "float32",
        "model_type": spec.model_type,
        "enable_cueq": True,
    }
    if spec.head:
        kw["head"] = spec.head
    calc = MACECalculator(**kw)
    torch.cuda.synchronize()
    rec["engine_create_s"] = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()

    warmups, samples = _step_counts_for_size(len(atoms), args.workload)
    if args.override_steps:
        samples = args.override_steps
    if args.override_warmups is not None:
        warmups = args.override_warmups

    if args.workload == "static":
        times = []
        for i in range(warmups + samples):
            tc = time.perf_counter()
            calc.calculate(atoms, properties=["energy", "forces", "stress"], system_changes=all_changes)
            torch.cuda.synchronize()
            dt_c = time.perf_counter() - tc
            times.append(dt_c)
            if i == 0:
                rec["first_call_s"] = dt_c
                rec["setup_plus_first_s"] = time.perf_counter() - t0
        med_s = statistics.median(times[warmups:])
        rec.update({
            "warmups": warmups,
            "samples": samples,
            "call_times_s": times,
            "ms_per_step": med_s * 1000.0,
            "us_per_atom_step": bc.ms_to_us_per_atom(med_s * 1000.0, len(atoms)),
            "ns_per_day": bc.ms_to_ns_per_day(med_s * 1000.0, dt_fs),
            "torch_peak_alloc_gib": float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3),
            "torch_peak_reserved_gib": float(torch.cuda.max_memory_reserved()) / (1024.0 ** 3),
        })
        return

    atoms = atoms.copy()
    atoms.calc = calc
    dyn = Langevin(
        atoms,
        timestep=dt_fs * units.fs,
        temperature_K=args.temperature_K,
        friction=0.01 / units.fs,
        fixcm=True,
        rng=np.random.default_rng(args.seed),
    )
    tw0 = time.perf_counter()
    dyn.run(max(1, min(warmups, 10)))
    torch.cuda.synchronize()
    rec["warmup_s"] = time.perf_counter() - tw0
    rec["setup_plus_first_s"] = time.perf_counter() - t0

    meas_steps = min(samples, 50)
    tm0 = time.perf_counter()
    dyn.run(meas_steps)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - tm0
    ms_per_step = (wall_s * 1000.0) / meas_steps
    rec.update({
        "warmups": max(1, min(warmups, 10)),
        "samples": meas_steps,
        "meas_wall_s": wall_s,
        "ms_per_step": ms_per_step,
        "us_per_atom_step": bc.ms_to_us_per_atom(ms_per_step, len(atoms)),
        "ns_per_day": bc.ms_to_ns_per_day(ms_per_step, dt_fs),
        "final_temperature_K": bc.compute_temperature_K(atoms, fixcm=True),
        "torch_peak_alloc_gib": float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3),
        "torch_peak_reserved_gib": float(torch.cuda.max_memory_reserved()) / (1024.0 ** 3),
    })


def _run_capacity_symmetrix(args, atoms, dt_fs: float, spec: bc.ModelSpec, ckpt: Path, rec: dict[str, Any]) -> None:
    import inspect
    from ase import units
    from ase.calculators.calculator import all_changes
    from ase.md.langevin import Langevin
    from symmetrix import Symmetrix

    model_json = bc.ensure_symmetrix_json(
        args.model, ckpt, Path(args.symmetrix_cache_dir), symmetrix_python=sys.executable
    )
    allow_tiled = args.mode == "symmetrix_xl_tiled"
    t0 = time.perf_counter()
    kw: dict[str, Any] = {
        "dtype": "float32",
        "streamed_edges": "direct",
        "execution_profile": "capacity",
        "allow_fixed_workspace": allow_tiled,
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
    rec["engine_create_s"] = time.perf_counter() - t0
    rec["symmetrix_json"] = str(model_json)

    warmups, samples = _step_counts_for_size(len(atoms), args.workload)
    if args.override_steps:
        samples = args.override_steps
    if args.override_warmups is not None:
        warmups = args.override_warmups

    if args.workload == "static":
        times = []
        for i in range(warmups + samples):
            tc = time.perf_counter()
            calc.calculate(atoms, properties=["energy", "forces", "stress"], system_changes=all_changes)
            dt_c = time.perf_counter() - tc
            times.append(dt_c)
            if i == 0:
                rec["first_call_s"] = dt_c
                rec["setup_plus_first_s"] = time.perf_counter() - t0
        med_s = statistics.median(times[warmups:])
        rec.update({
            "warmups": warmups,
            "samples": samples,
            "call_times_s": times,
            "ms_per_step": med_s * 1000.0,
            "us_per_atom_step": bc.ms_to_us_per_atom(med_s * 1000.0, len(atoms)),
            "ns_per_day": bc.ms_to_ns_per_day(med_s * 1000.0, dt_fs),
        })
    else:
        atoms = atoms.copy()
        atoms.calc = calc
        dyn = Langevin(
            atoms,
            timestep=dt_fs * units.fs,
            temperature_K=args.temperature_K,
            friction=0.01 / units.fs,
            fixcm=True,
            rng=np.random.default_rng(args.seed),
        )
        w_n = max(1, min(warmups, 10))
        tw0 = time.perf_counter()
        dyn.run(w_n)
        rec["warmup_s"] = time.perf_counter() - tw0
        rec["setup_plus_first_s"] = time.perf_counter() - t0
        m_n = min(samples, 50)
        tm0 = time.perf_counter()
        dyn.run(m_n)
        wall_s = time.perf_counter() - tm0
        ms_per_step = (wall_s * 1000.0) / m_n
        rec.update({
            "warmups": w_n,
            "samples": m_n,
            "meas_wall_s": wall_s,
            "ms_per_step": ms_per_step,
            "us_per_atom_step": bc.ms_to_us_per_atom(ms_per_step, len(atoms)),
            "ns_per_day": bc.ms_to_ns_per_day(ms_per_step, dt_fs),
            "final_temperature_K": bc.compute_temperature_K(atoms, fixcm=True),
        })

    for attr in ("jit_status", "execution_plan", "low_memory_policy"):
        rec[f"symmetrix_{attr}"] = str(getattr(calc, attr, None))


def _run_capacity_symmetrix_lammps(
    args,
    atoms,
    dt_fs: float,
    spec: bc.ModelSpec,
    ckpt: Path,
    rec: dict[str, Any],
    *,
    mixed: bool = False,
) -> None:
    """Whole-cell capacity sweep for newest wcwitt/symmetrix (f82a0952) Kokkos CUDA LAMMPS."""
    if not args.lmp_sym_bin or not Path(args.lmp_sym_bin).is_file():
        raise FileNotFoundError(f"wcwitt/symmetrix LAMMPS binary not found (--lmp-sym-bin): {args.lmp_sym_bin}")
    lmp_bin = Path(args.lmp_sym_bin)
    species_order = sorted(set(atoms.get_chemical_symbols()))
    model_json = bc.resolve_symmetrix_latest_json(
        args.model,
        species_order,
        ckpt,
        Path(args.symmetrix_latest_json_dir),
        symmetrix_extract_python=args.symmetrix_extract_python,
    )
    pair_style = bc.symmetrix_latest_pair_style(args.model, mixed=mixed, direct=False)
    dt_ps = dt_fs / 1000.0
    damp_ps = 0.1  # friction_per_fs = 0.01 -> tau = 100 fs = 0.1 ps
    warmups, samples = _step_counts_for_size(len(atoms), args.workload)
    if args.override_steps:
        samples = args.override_steps
    if args.override_warmups is not None:
        warmups = args.override_warmups

    # Avoid writing multi-GB text data files above 500k atoms: write a ~100k block and replicate inside LAMMPS
    use_replicate = len(atoms) > 500_000 and isinstance(rec.get("repeat"), list) and len(rec["repeat"]) == 2
    rep_xyz = (1, 1, 1)
    if use_replicate:
        blk_rep, outer_rep = rec["repeat"]
        rep_xyz = tuple(int(x) for x in outer_rep)
        n_blk = len(atoms) // math.prod(rep_xyz)
        data_atoms = atoms[:n_blk].copy()
        blk_cell = atoms.cell.array.copy()
        blk_cell[0] /= rep_xyz[0]
        blk_cell[1] /= rep_xyz[1]
        blk_cell[2] /= rep_xyz[2]
        data_atoms.set_cell(blk_cell, scale_atoms=False)
    else:
        data_atoms = atoms

    prefix = lmp_bin.resolve().parent.parent
    env = dict(os.environ)
    extra_libs = [str(p) for p in (prefix / "lib", prefix / "lib64") if p.is_dir()]
    if extra_libs:
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([cur] if cur else []))

    with tempfile.TemporaryDirectory(prefix="sym_cap_lmp_", dir=str(args.out.parent)) as tmpdir:
        tmp = Path(tmpdir)
        data_file = tmp / "start.data"
        in_file = tmp / "run.in"
        log_file = tmp / "lammps.log"
        bc.write_lammps_data_with_velocities(data_file, data_atoms, species_order)

        lines = [
            "timer           timeout 24:00:00",
            "units           metal",
            "atom_style      atomic/kk",
            "atom_modify     map yes sort 0 0.0",
            "boundary        p p p",
            "package         kokkos neigh half newton on",
            "newton          on",
            f"read_data       {data_file}",
        ]
        if rep_xyz != (1, 1, 1):
            lines.append(f"replicate       {rep_xyz[0]} {rep_xyz[1]} {rep_xyz[2]} bbox")
        lines.extend([
            f"pair_style      {pair_style}",
            f"pair_coeff      * * {model_json} {' '.join(species_order)}",
            f"neighbor        {args.skin_A} bin",
            "neigh_modify    every 1 delay 0 check yes",
            f"timestep        {dt_ps}",
            "thermo          0",
            "thermo_style    custom step atoms pe ke temp",
            "thermo_modify   lost error flush yes format float %.12g",
        ])
        if args.workload == "static":
            # Static energy + forces + virial stress via run 0 calls
            lines.append("compute         vir all pressure NULL virial")
            lines.append("thermo_style    custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]")
            lines.append("variable        t0 equal $(timeremain)")
            lines.append("run             0 post no")
            lines.append("variable        t1 equal $(timeremain)")
            lines.append("variable        t_first equal ${t0}-${t1}")
            lines.append('print           "FIRST_CALL_S $(v_t_first:%.8g) PE $(pe:%.12g)"')
            for _ in range(max(0, warmups - 1)):
                lines.append("run             0 post no")
            lines.append("variable        tm0 equal $(timeremain)")
            for _ in range(samples):
                lines.append("run             0 post no")
            lines.append("variable        tm1 equal $(timeremain)")
            lines.append("variable        t_meas equal ${tm0}-${tm1}")
            lines.append('print           "STATIC_MEAS_S $(v_t_meas:%.8g)"')
        else:
            lines.extend([
                "fix             1 all nve",
                f"fix             2 all langevin {args.temperature_K} {args.temperature_K} {damp_ps} {args.seed} zero yes",
                f"run             {warmups} post no",
                f"run             {samples}",
                'print           "FINAL_TEMP $(temp:%.8g) FINAL_PE $(pe:%.12g)"',
            ])
        in_file.write_text("\n".join(lines) + "\n")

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
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        total_s = time.perf_counter() - t0
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "")[-1000:]
            if log_file.is_file():
                err_tail = log_file.read_text(errors="replace")[-1000:] + "\n" + err_tail
            raise RuntimeError(f"lmp_sym exited {proc.returncode}: {err_tail}")

        log_txt = log_file.read_text(errors="replace")
        rec["symmetrix_latest_pair_style"] = pair_style
        rec["symmetrix_latest_json"] = str(model_json)
        rec["symmetrix_latest_lmp_bin"] = str(lmp_bin)
        rec["symmetrix_latest_commit"] = args.symmetrix_latest_commit

        if args.workload == "static":
            m_first = re.findall(r"FIRST_CALL_S ([0-9.eE+-]+) PE ([0-9.eE+-]+)", log_txt)
            m_meas = re.findall(r"STATIC_MEAS_S ([0-9.eE+-]+)", log_txt)
            if not m_meas:
                raise RuntimeError("Could not parse STATIC_MEAS_S from lmp_sym log")
            first_s = float(m_first[-1][0]) if m_first else None
            meas_s = float(m_meas[-1])
            ms_step = (meas_s * 1000.0) / max(1, samples)
            rec.update({
                "warmups": warmups,
                "samples": samples,
                "first_call_s": first_s,
                "setup_plus_first_s": max(0.0, total_s - meas_s),
                "ms_per_step": ms_step,
                "us_per_atom_step": bc.ms_to_us_per_atom(ms_step, len(atoms)),
                "ns_per_day": bc.ms_to_ns_per_day(ms_step, dt_fs),
                "energy_eV": float(m_first[-1][1]) if m_first else None,
                "stress_computed": True,
            })
        else:
            loop_matches = re.findall(r"Loop time of ([0-9.eE+-]+) on \d+ procs for (\d+) steps", log_txt)
            if not loop_matches:
                raise RuntimeError("Could not parse Loop time from lmp_sym log")
            wall_s = float(loop_matches[-1][0])
            steps_ran = int(loop_matches[-1][1])
            temp_m = re.findall(r"FINAL_TEMP ([0-9.eE+-]+)", log_txt)
            nb_m = re.findall(r"Neighbor list builds = (\d+)", log_txt)
            ms_step = (wall_s * 1000.0) / steps_ran
            rec.update({
                "warmups": warmups,
                "samples": steps_ran,
                "setup_plus_first_s": max(0.0, total_s - wall_s),
                "meas_wall_s": wall_s,
                "ms_per_step": ms_step,
                "us_per_atom_step": bc.ms_to_us_per_atom(ms_step, len(atoms)),
                "ns_per_day": bc.ms_to_ns_per_day(ms_step, dt_fs),
                "rebuilds": int(nb_m[-1]) if nb_m else None,
                "final_temperature_K": float(temp_m[-1]) if temp_m else None,
            })


# --------------------------------------------------------------------------- live GPU orientation screening

def periodic_occupied_span(coords_1d: np.ndarray, L: float) -> float:
    """Closed-form periodic occupied span S = L - max_gap on circle [0, L)."""
    x = np.sort(np.mod(coords_1d, L))
    if len(x) <= 1:
        return 0.0
    gaps = np.empty(len(x), dtype=np.float64)
    gaps[:-1] = x[1:] - x[:-1]
    gaps[-1] = (x[0] + L) - x[-1]
    return float(L - np.max(gaps))


def apply_proper_axis_permutation(atoms, perm: tuple[int, int, int]):
    """Apply proper rotation Q in SO(3) (det Q = +1) permuting orthorhombic axes to perm."""
    from ase import Atoms

    Q = np.eye(3, dtype=np.float64)[list(perm)]
    if np.linalg.det(Q) < 0:
        Q[2] *= -1.0
    cell = atoms.cell.array
    new_cell = np.diag(np.abs(np.diag(Q @ cell @ Q.T)))
    new_pos = atoms.positions @ Q.T
    # Wrap into [0, L_i)
    L = np.diag(new_cell)
    new_pos = np.mod(new_pos, L[None, :])
    rot = Atoms(
        numbers=atoms.get_atomic_numbers().copy(),
        positions=new_pos,
        cell=new_cell,
        pbc=True,
    )
    rot.set_masses(atoms.get_masses().copy())
    vel = atoms.get_velocities()
    if vel is not None:
        rot.set_velocities(vel @ Q.T)
    return rot


def run_orientation_worker(args) -> int:
    import loupmd as lm
    from loupmd.config import CapacityConfig

    spec = bc.MODELS[args.model]
    ckpt = bc.resolve_model_path(args.model, model_dirs=args.model_dir, verify=True)
    perm = tuple(int(c) for c in args.perm.split(","))
    order_str = "".join("abc"[i] for i in perm)

    rec: dict[str, Any] = {
        "benchmark": "orientation_screening",
        "geometry": args.geometry,
        "axis_order": order_str,
        "perm": list(perm),
        "model": args.model,
        "mode": args.mode,
        "receivers": args.receivers,
        "hardware": bc.collect_hardware_metadata(args.gpu),
        "software": bc.collect_software_metadata(
            "loupmd", wheel_path=args.wheel_path, wheel_sha256=args.wheel_sha256, git_sha=args.git_sha
        ),
        "status": "started",
    }
    bc.atomic_write_json(args.out, rec)

    try:
        rec["gpu_exclusive_pre"] = bc.check_gpu_exclusive(args.gpu, allow_busy=args.allow_busy)
        if args.geometry == "slab":
            nx, ny, nz = (int(v) for v in args.slab_repeat.split(","))
            base = ps.build_srtio3_vacuum_slab(nx=nx, ny=ny, nz=nz, vacuum_A=args.slab_vacuum_A)
        elif args.geometry == "rod":
            nx, ny, nz = (int(v) for v in args.rod_repeat.split(","))
            base = ps.build_srtio3_rod(nx=nx, ny=ny, nz=nz)
        else:
            p = bc.resolve_structure_path(args.geometry, args.structures_dir)
            base, _ = bc.load_structure_bundle(p)

        L_base = np.diag(base.cell.array)
        S_base = [periodic_occupied_span(base.positions[:, i], float(L_base[i])) for i in range(3)]
        atoms = apply_proper_axis_permutation(base, perm)
        L_rot = np.diag(atoms.cell.array)
        S_rot = [periodic_occupied_span(atoms.positions[:, i], float(L_rot[i])) for i in range(3)]

        best_span_axis = "abc"[int(np.argmax(S_base))]
        longest_box_axis = "abc"[int(np.argmax(L_base))]
        rec.update({
            "natoms": int(len(atoms)),
            "base_cell_lengths_A": [float(x) for x in L_base],
            "base_occupied_spans_A": [float(x) for x in S_base],
            "rotated_cell_lengths_A": [float(x) for x in L_rot],
            "rotated_occupied_spans_A": [float(x) for x in S_rot],
            "best_occupied_span_axis": best_span_axis,
            "longest_box_axis": longest_box_axis,
            "is_occupied_span_first": (order_str[0] == best_span_axis),
            "is_longest_box_first": (order_str[0] == longest_box_axis),
        })

        cap_mode, _ = _loupmd_mode_config(args.mode)
        cap_cfg = CapacityConfig(
            mode=cap_mode,
            memory_fraction=args.memory_fraction,
            receivers=args.receivers if args.receivers and args.receivers > 0 else None,
        )

        monitor = bc.NvmlMonitor(gpu_index=args.gpu, track_pid=os.getpid(), interval_s=0.025)
        monitor.start()
        try:
            t0 = time.perf_counter()
            ff = lm.load(str(ckpt), head=spec.head, sha256=spec.sha256)
            eng = ff.new_engine(atoms, skin=args.skin_A, capacity=cap_cfg)
            pos, cell = atoms.positions, atoms.cell.array
            t_c0 = time.perf_counter()
            e, f, s = eng.evaluate(pos, cell, compute_stress=True)
            first_s = time.perf_counter() - t_c0
            steady_times = []
            for _ in range(3):
                tc = time.perf_counter()
                eng.evaluate(pos, cell, compute_stress=True)
                steady_times.append(time.perf_counter() - tc)
            rec.update({
                "setup_plus_first_s": time.perf_counter() - t0,
                "first_call_s": first_s,
                "steady_call_ms": statistics.median(steady_times) * 1000.0,
                "energy_eV": float(e),
                "execution": bc.extract_loup_execution(eng),
            })
            le = rec["execution"].get("last_execution") or {}
            rec["tiles"] = le.get("tiles")
            rec["mode_executed"] = "wavefront" if rec["execution"].get("tiled_wavefront") else cap_mode
            rec["internal_peak_gib"] = (float(le["peak_bytes"]) / (1024.0 ** 3)) if le.get("peak_bytes") else None
            if hasattr(eng, "close"):
                eng.close()
        finally:
            rec["nvml"] = monitor.stop()
            rec["host_rss"] = bc.host_peak_rss_gib()

        rec["nvml_peak_gib"] = rec["nvml"]["nvml_peak_gib"]
        rec["host_peak_rss_gib"] = rec["host_rss"]["host_peak_rss_gib"]
        rec["status"] = "ok"
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        rec["status"] = "oom" if bc.is_oom_error(msg) else "error"
        rec["error"] = msg[:1200]
        rec["traceback"] = traceback.format_exc()[-2500:]
        rec["host_rss"] = bc.host_peak_rss_gib()
        rec["host_peak_rss_gib"] = rec["host_rss"]["host_peak_rss_gib"]

    bc.atomic_write_json(args.out, rec)
    print(json.dumps({
        "geometry": rec["geometry"],
        "order": rec["axis_order"],
        "mode": rec.get("mode_executed", rec["mode"]),
        "status": rec["status"],
        "tiles": rec.get("tiles"),
        "nvml_gib": round(rec["nvml_peak_gib"], 3) if rec.get("nvml_peak_gib") else None,
        "internal_gib": round(rec["internal_peak_gib"], 3) if rec.get("internal_peak_gib") else None,
        "rss_gib": round(rec["host_peak_rss_gib"], 3) if rec.get("host_peak_rss_gib") else None,
        "ms": round(rec["steady_call_ms"], 1) if rec.get("steady_call_ms") else None,
    }), flush=True)
    return 0 if rec["status"] == "ok" else 1


# --------------------------------------------------------------------------- capacity worker entry

def run_capacity_worker(args) -> int:
    if args.orientation_worker:
        return run_orientation_worker(args)

    spec = bc.MODELS[args.model]
    ckpt = bc.resolve_model_path(args.model, model_dirs=args.model_dir, verify=True)

    rec: dict[str, Any] = {
        "benchmark": "capacity_scaling",
        "model": args.model,
        "system": args.system,
        "size_target": args.size_target,
        "mode": args.mode,
        "workload": args.workload,
        "skin_A": args.skin_A,
        "receivers_requested": args.receivers,
        "memory_fraction": args.memory_fraction,
        "hardware": bc.collect_hardware_metadata(args.gpu),
        "software": bc.collect_software_metadata(
            args.mode, wheel_path=args.wheel_path, wheel_sha256=args.wheel_sha256, git_sha=args.git_sha
        ),
        "status": "started",
    }
    bc.atomic_write_json(args.out, rec)

    try:
        # Pre-flight host RAM safety guard
        ram = bc.host_ram_gib()
        est_gib = (args.size_target * EST_HOST_BYTES_PER_ATOM.get(args.mode, 1500)) / (1024.0 ** 3)
        avail_gib = ram.get("available_gib")
        rec["host_ram_available_pre_gib"] = avail_gib
        rec["est_host_ram_gib"] = est_gib
        if avail_gib is not None and (avail_gib - est_gib < args.min_free_ram_gib):
            rec["status"] = "skipped_host_ram"
            rec["error"] = (
                f"Estimated host RAM {est_gib:.1f} GiB leaves < {args.min_free_ram_gib:.1f} GiB "
                f"free out of {avail_gib:.1f} GiB available"
            )
            bc.atomic_write_json(args.out, rec)
            print(json.dumps({"mode": args.mode, "size": args.size_target, "status": rec["status"]}), flush=True)
            return 0

        rec["gpu_exclusive_pre"] = bc.check_gpu_exclusive(args.gpu, allow_busy=args.allow_busy)

        t_build0 = time.perf_counter()
        atoms, rep, dt_fs = build_scaled_system(
            args.system, args.size_target, args.structures_dir, temperature_K=args.temperature_K, seed=args.seed
        )
        rec["build_structure_s"] = time.perf_counter() - t_build0
        rec["natoms"] = int(len(atoms))
        rec["repeat"] = rep
        rec["dt_fs"] = dt_fs
        rec["cell_lengths_A"] = [float(x) for x in atoms.cell.lengths()]

        monitor = bc.NvmlMonitor(gpu_index=args.gpu, track_pid=os.getpid(), interval_s=0.04)
        monitor.start()
        try:
            if args.mode.startswith("loupmd_"):
                _run_capacity_loupmd(args, atoms, dt_fs, spec, ckpt, rec)
            elif args.mode == "mace_cueq":
                _run_capacity_mace(args, atoms, dt_fs, spec, ckpt, rec)
            elif args.mode == "symmetrix_lammps":
                _run_capacity_symmetrix_lammps(args, atoms, dt_fs, spec, ckpt, rec, mixed=False)
            elif args.mode == "symmetrix_lammps_mixed":
                _run_capacity_symmetrix_lammps(args, atoms, dt_fs, spec, ckpt, rec, mixed=True)
            elif args.mode.startswith("symmetrix_xl_"):
                _run_capacity_symmetrix(args, atoms, dt_fs, spec, ckpt, rec)
            else:
                raise ValueError(f"Unknown mode {args.mode!r}")
        finally:
            rec["nvml"] = monitor.stop()
            rec["host_rss"] = bc.host_peak_rss_gib()

        rec["nvml_peak_gib"] = rec["nvml"]["nvml_peak_gib"]
        rec["host_peak_rss_gib"] = rec["host_rss"]["host_peak_rss_gib"]
        rec["sm_clock_mhz_median"] = rec["nvml"]["sm_clock_mhz_median"]
        rec["power_w_median"] = rec["nvml"]["power_w_median"]
        rec["gpu_exclusive_ok"] = len(rec["nvml"]["competing_pids_seen"]) == 0
        rec["status"] = "ok"
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        rec["status"] = "oom" if bc.is_oom_error(msg) else "error"
        rec["error"] = msg[:1200]
        rec["traceback"] = traceback.format_exc()[-3000:]
        rec["host_rss"] = bc.host_peak_rss_gib()
        rec["host_peak_rss_gib"] = rec["host_rss"]["host_peak_rss_gib"]

    bc.atomic_write_json(args.out, rec)
    print(json.dumps({
        "model": rec["model"],
        "system": rec["system"],
        "natoms": rec.get("natoms", rec["size_target"]),
        "mode": rec["mode"],
        "workload": rec["workload"],
        "status": rec["status"],
        "us_at": round(rec["us_per_atom_step"], 3) if rec.get("us_per_atom_step") else None,
        "vram_gib": round(rec["nvml_peak_gib"], 3) if rec.get("nvml_peak_gib") else None,
        "rss_gib": round(rec["host_peak_rss_gib"], 3) if rec.get("host_peak_rss_gib") else None,
        "error": rec.get("error", "")[:100] if rec["status"] != "ok" else "",
    }), flush=True)
    return 0 if rec["status"] == "ok" else 1


# --------------------------------------------------------------------------- orchestrator

def _mode_python(mode: str, args) -> str | None:
    if mode.startswith(("loupmd_", "symmetrix_lammps")):
        return args.loupmd_python or sys.executable
    if mode == "mace_cueq":
        return args.mace_python
    if mode.startswith("symmetrix_xl_"):
        return args.symmetrix_python
    return None


def _aggregate_capacity(trials_dir: Path, outdir: Path, hw_meta: dict[str, Any]) -> None:
    rows = []
    for p in sorted(trials_dir.glob("cap__*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        exec_after = d.get("execution_after") or {}
        exec_plan = d.get("execution_plan") or {}
        le = exec_after.get("last_execution") or {}
        pl = exec_plan.get("plan") or {}
        rows.append({
            "gpu_name": hw_meta.get("gpu_name"),
            "compute_cap": hw_meta.get("compute_cap"),
            "vram_total_gib": hw_meta.get("vram_total_gib"),
            "model": d.get("model"),
            "system": d.get("system"),
            "size_target": d.get("size_target"),
            "natoms": d.get("natoms"),
            "mode_requested": d.get("mode"),
            "workload": d.get("workload"),
            "status": d.get("status"),
            "plan_mode": exec_plan.get("mode"),
            "executed_wavefront": exec_after.get("tiled_wavefront"),
            "executed_host_lists": le.get("host_lists", pl.get("host_lists")),
            "executed_host_state": le.get("host_state", pl.get("host_state")),
            "receivers": le.get("receivers", exec_plan.get("receivers")),
            "tiles": le.get("tiles", exec_after.get("tiled_tiles")),
            "setup_plus_first_s": d.get("setup_plus_first_s"),
            "ms_per_step": d.get("ms_per_step"),
            "us_per_atom_step": d.get("us_per_atom_step"),
            "ns_per_day": d.get("ns_per_day"),
            "rebuilds": d.get("rebuilds"),
            "final_temp_K": d.get("final_temperature_K"),
            "nvml_peak_gib": d.get("nvml_peak_gib"),
            "internal_peak_gib": d.get("internal_peak_gib"),
            "host_peak_rss_gib": d.get("host_peak_rss_gib"),
            "sm_clock_mhz": d.get("sm_clock_mhz_median"),
            "power_w": d.get("power_w_median"),
            "error": d.get("error"),
        })
    bc.atomic_write_json(outdir / "capacity_summary.json", {"hardware": hw_meta, "rows": rows})
    if rows:
        bc.write_csv(outdir / "capacity_summary.csv", rows)


def _aggregate_orientation(trials_dir: Path, outdir: Path, hw_meta: dict[str, Any]) -> None:
    rows = []
    for p in sorted(trials_dir.glob("orient__*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        rows.append({
            "gpu_name": hw_meta.get("gpu_name"),
            "model": d.get("model"),
            "geometry": d.get("geometry"),
            "natoms": d.get("natoms"),
            "mode_requested": d.get("mode"),
            "mode_executed": d.get("mode_executed"),
            "receivers": d.get("receivers"),
            "axis_order": d.get("axis_order"),
            "is_occupied_span_first": d.get("is_occupied_span_first"),
            "is_longest_box_first": d.get("is_longest_box_first"),
            "rotated_L0_A": (d.get("rotated_cell_lengths_A") or [None])[0],
            "rotated_S0_A": (d.get("rotated_occupied_spans_A") or [None])[0],
            "tiles": d.get("tiles"),
            "status": d.get("status"),
            "nvml_peak_gib": d.get("nvml_peak_gib"),
            "internal_peak_gib": d.get("internal_peak_gib"),
            "host_peak_rss_gib": d.get("host_peak_rss_gib"),
            "setup_plus_first_s": d.get("setup_plus_first_s"),
            "steady_call_ms": d.get("steady_call_ms"),
            "error": d.get("error"),
        })
    bc.atomic_write_json(outdir / "orientation_summary.json", {"hardware": hw_meta, "rows": rows})
    if rows:
        bc.write_csv(outdir / "orientation_summary.csv", rows)


def run_orchestrator(args) -> int:
    outdir = Path(args.outdir)
    trials_dir = outdir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    hw_meta = bc.collect_hardware_metadata(args.gpu)
    sym_jit_dir = bc.ensure_private_symmetrix_jit_dir() if any(m.startswith("symmetrix_xl") for m in args.modes) else None

    if not args.orientation_only:
        for model_key in args.models:
            spec = bc.MODELS[model_key]
            for system in args.systems:
                for workload in args.workloads:
                    for mode in args.modes:
                        py = _mode_python(mode, args)
                        if not py:
                            continue
                        if mode.startswith("symmetrix_xl_") and not spec.symmetrix_xl_supported:
                            continue
                        if mode.startswith("symmetrix_lammps"):
                            if not spec.symmetrix_latest_supported or not args.lmp_sym_bin:
                                continue
                        if spec.is_long_range and mode not in (
                            "loupmd_auto", "loupmd_whole", "mace_cueq", "symmetrix_lammps", "symmetrix_lammps_mixed"
                        ):
                            continue

                        extra_env = _loupmd_mode_config(mode)[1] if mode.startswith("loupmd_") else {}
                        for size in sorted(args.sizes):
                            out_json = trials_dir / f"cap__{model_key}__{system}__{workload}__{mode}__{size}.json"
                            if args.resume and out_json.is_file():
                                prev = json.loads(out_json.read_text())
                                if prev.get("status") in ("ok", "oom", "skipped_host_ram"):
                                    print(f"[cap] SKIP ({prev['status']}) {out_json.name}", flush=True)
                                    if prev.get("status") in ("oom", "skipped_host_ram"):
                                        break
                                    continue

                            cmd = [
                                py, str(Path(__file__).resolve()),
                                "--worker",
                                "--model", model_key,
                                "--system", system,
                                "--size-target", str(size),
                                "--mode", mode,
                                "--workload", workload,
                                "--structures-dir", str(args.structures_dir),
                                "--skin-A", str(args.skin_A),
                                "--memory-fraction", str(args.memory_fraction),
                                "--temperature-K", str(args.temperature_K),
                                "--seed", str(args.seed),
                                "--gpu", str(args.gpu),
                                "--min-free-ram-gib", str(args.min_free_ram_gib),
                                "--symmetrix-cache-dir", str(args.symmetrix_cache_dir),
                                "--out", str(out_json),
                            ]
                            for md in args.model_dir:
                                cmd.extend(["--model-dir", str(md)])
                            if args.receivers:
                                cmd.extend(["--receivers", str(args.receivers)])
                            if args.override_steps:
                                cmd.extend(["--override-steps", str(args.override_steps)])
                            if args.override_warmups is not None:
                                cmd.extend(["--override-warmups", str(args.override_warmups)])
                            if args.wheel_path:
                                cmd.extend(["--wheel-path", args.wheel_path])
                            if args.wheel_sha256:
                                cmd.extend(["--wheel-sha256", args.wheel_sha256])
                            if args.git_sha:
                                cmd.extend(["--git-sha", args.git_sha])
                            if args.lmp_sym_bin:
                                cmd.extend(["--lmp-sym-bin", args.lmp_sym_bin])
                            if args.symmetrix_latest_json_dir:
                                cmd.extend(["--symmetrix-latest-json-dir", str(args.symmetrix_latest_json_dir)])
                            if args.symmetrix_extract_python:
                                cmd.extend(["--symmetrix-extract-python", args.symmetrix_extract_python])
                            if args.symmetrix_latest_commit:
                                cmd.extend(["--symmetrix-latest-commit", args.symmetrix_latest_commit])
                            if args.allow_busy:
                                cmd.append("--allow-busy")

                            w_env = bc.prepare_worker_env(
                                omp_threads=args.omp_threads,
                                omp_proc_bind=args.omp_proc_bind,
                                gpu_index=args.gpu,
                                symmetrix_jit_dir=sym_jit_dir if mode.startswith("symmetrix_xl") else None,
                                extra=extra_env,
                            )

                            if args.dry_run:
                                print(f"[dry-run] cap {model_key} {system} {workload} {mode} N~{size:,} env={extra_env}", flush=True)
                                continue

                            print(f"[cap] RUN {model_key} {system} {workload} {mode} N~{size:,} ...", flush=True)
                            try:
                                proc = subprocess.run(cmd, env=w_env, timeout=args.trial_timeout_s)
                            except subprocess.TimeoutExpired:
                                bc.atomic_write_json(out_json, {
                                    "model": model_key, "system": system, "size_target": size,
                                    "mode": mode, "workload": workload, "status": "timeout",
                                    "error": f"Exceeded {args.trial_timeout_s} s timeout",
                                })
                                break

                            _aggregate_capacity(trials_dir, outdir, hw_meta)
                            if out_json.is_file():
                                status = json.loads(out_json.read_text()).get("status")
                                if status in ("oom", "skipped_host_ram", "timeout"):
                                    print(f"[cap] STOP ladder for {mode} at N~{size:,} (status={status})", flush=True)
                                    break
                            elif proc.returncode != 0:
                                # Hard crash (e.g. SIGKILL OOM)
                                bc.atomic_write_json(out_json, {
                                    "model": model_key, "system": system, "size_target": size,
                                    "mode": mode, "workload": workload, "status": "oom",
                                    "error": f"Worker exited with code {proc.returncode} (no JSON; likely OOM/SIGKILL)",
                                })
                                _aggregate_capacity(trials_dir, outdir, hw_meta)
                                break
                            time.sleep(1.0)

    if args.orientation_test or args.orientation_only:
        py = args.loupmd_python or sys.executable
        orient_model = args.models[0]
        for geom in args.orientation_geometries:
            for omode in args.orientation_modes:
                extra_env = _loupmd_mode_config(omode)[1]
                for perm in itertools.permutations((0, 1, 2)):
                    order_str = "".join("abc"[i] for i in perm)
                    out_json = trials_dir / f"orient__{orient_model}__{geom}__{omode}__{order_str}.json"
                    if args.resume and out_json.is_file():
                        if json.loads(out_json.read_text()).get("status") == "ok":
                            continue
                    cmd = [
                        py, str(Path(__file__).resolve()),
                        "--worker", "--orientation-worker",
                        "--model", orient_model,
                        "--geometry", geom,
                        "--perm", ",".join(map(str, perm)),
                        "--mode", omode,
                        "--receivers", str(args.orientation_receivers),
                        "--slab-repeat", args.slab_repeat,
                        "--slab-vacuum-A", str(args.slab_vacuum_A),
                        "--rod-repeat", args.rod_repeat,
                        "--structures-dir", str(args.structures_dir),
                        "--skin-A", str(args.skin_A),
                        "--memory-fraction", str(args.memory_fraction),
                        "--gpu", str(args.gpu),
                        "--out", str(out_json),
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

                    w_env = bc.prepare_worker_env(
                        omp_threads=args.omp_threads,
                        omp_proc_bind=args.omp_proc_bind,
                        gpu_index=args.gpu,
                        extra=extra_env,
                    )
                    if args.dry_run:
                        print(f"[dry-run] orient {orient_model} {geom} {omode} order={order_str}", flush=True)
                        continue
                    print(f"[orient] RUN {orient_model} {geom} {omode} order={order_str} ...", flush=True)
                    subprocess.run(cmd, env=w_env, timeout=args.trial_timeout_s)
                    _aggregate_orientation(trials_dir, outdir, hw_meta)
                    time.sleep(0.5)

    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Path A single-GPU capacity scaling & orientation benchmark.")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--orientation-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--outdir", type=Path, default=Path("results_capacity"))
    ap.add_argument("--structures-dir", type=Path, default=bc.DEFAULT_STRUCTURES_DIR)
    ap.add_argument("--model-dir", type=Path, action="append", default=[])
    ap.add_argument("--models", nargs="+", choices=sorted(bc.MODELS), default=["omat0-medium"])
    ap.add_argument("--systems", nargs="+", choices=["srtio3", "nacl", "water"], default=["srtio3"])
    ap.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    ap.add_argument("--workloads", nargs="+", choices=["md", "static"], default=["md", "static"])
    ap.add_argument("--modes", nargs="+", choices=CAPACITY_MODES,
                    default=["loupmd_auto", "loupmd_whole", "loupmd_folded_tiled", "loupmd_device_wavefront",
                             "loupmd_host_tiled", "loupmd_host_wavefront", "mace_cueq",
                             "symmetrix_lammps", "symmetrix_xl_standard", "symmetrix_xl_tiled"])
    ap.add_argument("--loupmd-python", help="LoupMD venv Python")
    ap.add_argument("--mace-python", help="MACE+cuEquivariance venv Python")
    ap.add_argument("--symmetrix-python", help="Symmetrix-XL venv Python")
    ap.add_argument("--symmetrix-cache-dir", type=Path, default=Path("symmetrix_json_cache"))
    ap.add_argument("--lmp-sym-bin", help="LAMMPS Kokkos CUDA binary built with newest wcwitt/symmetrix (f82a0952)")
    ap.add_argument("--symmetrix-latest-json-dir", type=Path,
                    default=Path("/mnt/homes/zwingel/loupmd-paper-v0011/symmetrix-latest/models"))
    ap.add_argument("--symmetrix-extract-python", help="Optional Python with symmetrix_extract_mace (no cueq)")
    ap.add_argument("--symmetrix-latest-commit", default="f82a095252e4a43e789e4a486f6f560ce5a2f4ba")
    ap.add_argument("--receivers", type=int, default=0, help="Explicit LoupMD receiver cap (0 = planner default)")
    ap.add_argument("--memory-fraction", type=float, default=0.9)
    ap.add_argument("--skin-A", type=float, default=0.5)
    ap.add_argument("--temperature-K", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--override-warmups", type=int, default=None)
    ap.add_argument("--override-steps", type=int, default=None)
    ap.add_argument("--min-free-ram-gib", type=float, default=8.0,
                    help="Safety reserve (GiB) to avoid host Linux OOM killer on giant cells")
    ap.add_argument("--omp-threads", type=int, default=4)
    ap.add_argument("--omp-proc-bind", default="spread")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--trial-timeout-s", type=int, default=3600)
    ap.add_argument("--wheel-path", help="Installed LoupMD wheel path")
    ap.add_argument("--wheel-sha256", help="Installed LoupMD wheel SHA-256")
    ap.add_argument("--git-sha", help="LoupMD commit SHA")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-busy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    # Orientation screening options
    ap.add_argument("--orientation-test", action="store_true", help="Also run live GPU slab & rod orientation test")
    ap.add_argument("--orientation-only", action="store_true", help="Run ONLY the live GPU orientation test")
    ap.add_argument("--orientation-geometries", nargs="+", default=["slab", "rod"])
    ap.add_argument("--orientation-modes", nargs="+", default=["loupmd_device_wavefront", "loupmd_auto"])
    ap.add_argument("--orientation-receivers", type=int, default=4096)
    ap.add_argument("--slab-repeat", default="40,30,10", help="nx,ny,nz perovskite cells for slab (60k atoms)")
    ap.add_argument("--slab-vacuum-A", type=float, default=220.0)
    ap.add_argument("--rod-repeat", default="160,10,10", help="nx,ny,nz perovskite cells for rod (80k atoms)")
    # Worker-only
    ap.add_argument("--model", help=argparse.SUPPRESS)
    ap.add_argument("--system", help=argparse.SUPPRESS)
    ap.add_argument("--size-target", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--mode", help=argparse.SUPPRESS)
    ap.add_argument("--workload", help=argparse.SUPPRESS)
    ap.add_argument("--geometry", help=argparse.SUPPRESS)
    ap.add_argument("--perm", help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.worker:
        return run_capacity_worker(args)
    return run_orchestrator(args)


if __name__ == "__main__":
    sys.exit(main())
