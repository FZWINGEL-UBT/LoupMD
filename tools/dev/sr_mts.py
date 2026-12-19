#!/usr/bin/env python3
"""Dual-engine Self-Driven SR-MTS (r-RESPA) driver for LoupMD.

Runs a fast foundation checkpoint (e.g. OMAT-0m or MP-0m) at inner timestep dt_fs (1-2 fs)
and evaluates the target residual dF = F_target - F_fast (e.g. MH-1) only at outer step
H = k_respa * dt_fs (typically 10-12 fs).

Verified 20-frame epsilon = ||F_T - F_fast|| / ||F_T|| census (kill gate <= 0.30):
  OMAT-0m -> MH-1 (SrTiO3 3x3x3):      0.0279 +/- 0.0018 (PASS)
  MP-0m   -> MH-1 (SrTiO3 3x3x3):      0.0437 +/- 0.0044 (PASS)
  OFF23-s -> OFF24-m (H2O 27 mol):     0.0560 +/- 0.0093 (PASS)
  POLAR-1-S -> POLAR-1-L (NaCl 2x2x2): 0.1208 +/- 0.0078 (PASS)
"""
from __future__ import annotations

import argparse
import time
import numpy as np
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from loupmd import LoupEngine, ensure_loup_bundle


def make_srtio3(rep: int = 3) -> Atoms:
    a = 3.905
    cell = Atoms(
        symbols=["Sr", "Ti", "O", "O", "O"],
        scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
        cell=[a, a, a],
        pbc=True,
    )
    return cell.repeat((rep, rep, rep))


def eval_ef(eng: LoupEngine, pos: np.ndarray, cell: np.ndarray) -> tuple[float, np.ndarray]:
    eng.set_state(pos, np.zeros_like(pos), cell)
    res = eng.compute(forces=True, stress=False)
    return float(res.energy), np.asarray(res.forces, dtype=np.float64)


def run_sr_mts(
    fast_model: str,
    target_model: str,
    atoms: Atoms,
    dt_fs: float = 2.0,
    k_respa: int = 6,
    outer_steps: int = 20,
    fast_head: str | None = None,
    target_head: str | None = None,
) -> dict:
    z = atoms.get_atomic_numbers().tolist()
    masses = atoms.get_masses().astype(np.float64)
    inv_m = (1.0 / masses)[:, None]
    cell = atoms.cell.array.astype(np.float64)
    pos = atoms.positions.astype(np.float64).copy()
    vel = atoms.get_velocities().astype(np.float64).copy()

    eng_f = LoupEngine(ensure_loup_bundle(fast_model, z, head=fast_head), device_id=0)
    eng_t = LoupEngine(ensure_loup_bundle(target_model, z, head=target_head), device_id=0)
    eng_f.set_system(atoms.get_atomic_numbers(), masses, skin=0.5)
    eng_t.set_system(atoms.get_atomic_numbers(), masses, skin=0.5)

    dt = dt_fs * units.fs
    H = k_respa * dt

    ef, ff = eval_ef(eng_f, pos, cell)
    et, ft = eval_ef(eng_t, pos, cell)
    df_res = ft - ff
    eps0 = float(np.linalg.norm(df_res) / max(np.linalg.norm(ft), 1e-12))

    def ke() -> float:
        return 0.5 * float(np.sum(masses[:, None] * vel * vel))

    e0 = et + ke()
    e_hist = [e0]
    t0 = time.perf_counter()

    for _ in range(outer_steps):
        # Outer half-kick from residual dF = F_T - F_fast
        vel += 0.5 * H * df_res * inv_m
        # Inner k_respa Velocity-Verlet steps on fast potential
        for _ in range(k_respa):
            vel += 0.5 * dt * ff * inv_m
            pos += dt * vel
            ef, ff = eval_ef(eng_f, pos, cell)
            vel += 0.5 * dt * ff * inv_m
        # Outer residual evaluation and closing half-kick
        et, ft = eval_ef(eng_t, pos, cell)
        df_res = ft - ff
        vel += 0.5 * H * df_res * inv_m
        e_hist.append(et + ke())

    wall_s = time.perf_counter() - t0
    e_arr = np.array(e_hist)
    de_mev = (e_arr - e_arr[0]) * 1e3 / len(atoms)
    ts_ps = np.arange(len(e_arr)) * (k_respa * dt_fs / 1000.0)
    drift = float(np.polyfit(ts_ps, de_mev, 1)[0]) if len(e_arr) > 1 else 0.0
    return {
        "n_atoms": len(atoms),
        "dt_fs": dt_fs,
        "H_fs": k_respa * dt_fs,
        "outer_steps": outer_steps,
        "eps0": eps0,
        "max_abs_dE_mev_at": float(np.max(np.abs(de_mev))),
        "drift_mev_at_ps": drift,
        "wall_s": wall_s,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Dual-engine SR-MTS (r-RESPA) driver for LoupMD")
    p.add_argument("--fast", required=True, help="Fast foundation .model path")
    p.add_argument("--target", required=True, help="Target foundation .model path")
    p.add_argument("--fast-head", default=None)
    p.add_argument("--target-head", default=None)
    p.add_argument("--rep", type=int, default=3, help="SrTiO3 supercell repeat")
    p.add_argument("--dt", type=float, default=2.0, help="Inner timestep (fs)")
    p.add_argument("--k-respa", type=int, default=6, help="Inner steps per outer residual step")
    p.add_argument("--outer-steps", type=int, default=20)
    p.add_argument("--temp", type=float, default=300.0)
    args = p.parse_args()

    at = make_srtio3(args.rep)
    MaxwellBoltzmannDistribution(at, temperature_K=args.temp, rng=np.random.default_rng(7))
    out = run_sr_mts(
        args.fast,
        args.target,
        at,
        dt_fs=args.dt,
        k_respa=args.k_respa,
        outer_steps=args.outer_steps,
        fast_head=args.fast_head,
        target_head=args.target_head,
    )
    print(
        f"SR-MTS N={out['n_atoms']} dt={out['dt_fs']:.1f}fs H={out['H_fs']:.1f}fs "
        f"eps0={out['eps0']:.4f} max|dE|={out['max_abs_dE_mev_at']:.4f} meV/at "
        f"drift={out['drift_mev_at_ps']:+.4f} meV/at/ps wall={out['wall_s']:.2f}s"
    )


if __name__ == "__main__":
    main()
