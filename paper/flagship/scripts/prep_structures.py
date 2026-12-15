#!/usr/bin/env python3
"""Generate self-built, 300 K thermalized shared starting structures for the Path A benchmarks.

ZERO Materials Project CIFs are used. Every structure is constructed directly from crystallographic
definitions (ase.build / cubic perovskite) or a self-contained flexible liquid water builder
(SPC/Fw Packmol-style random packing + Langevin thermalization at 300 K and ~1.00 g/cm^3), with
optional GPU equilibration via LoupMD (--equilibrate-loupmd) so all engines start from the exact
same 300 K positions & velocities pinned by SHA-256.

Outputs under --outdir (default: paper/flagship/structures/):
  - srtio3_unit.{npz,extxyz}       : 5-atom cubic perovskite unit cell (a = 3.905 A)
  - srtio3_5000.{npz,extxyz}       : 10x10x10 cubic SrTiO3 (5,000 atoms, 300 K)
  - nacl_4096.{npz,extxyz}         : 8x8x8 conventional rock-salt NaCl (4,096 atoms, 300 K)
  - water_648.{npz,extxyz}         : 216 H2O liquid box (648 atoms, 1.000 g/cm^3, 300 K)
  - water_5184.{npz,extxyz}        : 1,728 H2O liquid box (5,184 atoms, 1.000 g/cm^3, 300 K)
  - water_13824.{npz,extxyz}       : 4,608 H2O liquid box (13,824 atoms, 1.000 g/cm^3, 300 K)
  - srtio3_slab_60000.{npz,extxyz} : 40x30x10 SrTiO3 vacuum slab (60,000 atoms, vacuum along c)
  - srtio3_rod_80000.{npz,extxyz}  : 160x10x10 SrTiO3 rod (80,000 atoms, long axis along a)
  - manifest.json + SHA256SUMS
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_common as bc  # noqa: E402

# Molecular mass of H2O in amu (consistent with ASE standard atomic weights: O=15.999, H=1.008)
AMU_PER_A3_TO_G_CM3 = 1.66053906660


# --------------------------------------------------------------------------- crystal builders

def build_srtio3_unit(a: float = 3.905) -> Atoms:
    """5-atom cubic perovskite SrTiO3 unit cell (space group Pm-3m, a = 3.905 A)."""
    return Atoms(
        symbols=["Sr", "Ti", "O", "O", "O"],
        scaled_positions=[
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.0),
            (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5),
        ],
        cell=[a, a, a],
        pbc=True,
    )


def build_nacl_unit(a: float = 5.640) -> Atoms:
    """8-atom conventional cubic rock-salt NaCl unit cell (ase.build, zero MP CIFs)."""
    return bulk("NaCl", "rocksalt", a=a, cubic=True)


def set_exact_300k_velocities(atoms: Atoms, temperature_K: float = 300.0, seed: int = 20261215) -> None:
    """Assign Maxwell-Boltzmann velocities with zero COM drift and exact target kinetic temperature."""
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K, rng=rng)
    Stationary(atoms, preserve_temperature=False)
    vel = atoms.get_velocities()
    masses = atoms.get_masses()
    ke_cur = 0.5 * float(np.sum(masses[:, None] * (vel * vel)))
    dof = max(1, 3 * len(atoms) - 3)
    ke_target = 0.5 * dof * units.kB * float(temperature_K)
    if ke_cur > 0.0:
        vel *= math.sqrt(ke_target / ke_cur)
        atoms.set_velocities(vel)


def build_thermal_crystal(
    unit_atoms: Atoms,
    repeat: tuple[int, int, int],
    *,
    rattle_A: float,
    temperature_K: float = 300.0,
    seed: int = 20261215,
) -> Atoms:
    atoms = unit_atoms.repeat(repeat)
    rng = np.random.default_rng(seed)
    if rattle_A > 0.0:
        atoms.positions = atoms.positions + rng.normal(0.0, rattle_A, size=atoms.positions.shape)
    atoms.wrap()
    set_exact_300k_velocities(atoms, temperature_K=temperature_K, seed=seed + 1000)
    return atoms


# --------------------------------------------------------------------------- self-built liquid water

def _random_rotation_matrices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n uniform SO(3) rotation matrices via unit quaternions (Shoemake 1992)."""
    u1 = rng.random(n)
    u2 = rng.random(n) * (2.0 * np.pi)
    u3 = rng.random(n) * (2.0 * np.pi)
    sq1 = np.sqrt(1.0 - u1)
    sq2 = np.sqrt(u1)
    w = sq1 * np.sin(u2)
    x = sq1 * np.cos(u2)
    y = sq2 * np.sin(u3)
    z = sq2 * np.cos(u3)
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - z * w)
    R[:, 0, 2] = 2.0 * (x * z + y * w)
    R[:, 1, 0] = 2.0 * (x * y + z * w)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - x * w)
    R[:, 2, 0] = 2.0 * (x * z - y * w)
    R[:, 2, 1] = 2.0 * (y * z + x * w)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _pack_water_box(n_mol: int, density_g_cm3: float = 1.0, seed: int = 20261215) -> Atoms:
    """Self-contained Packmol-style cubic liquid water box at exact target density."""
    h2o_mass = float(Atoms("OH2").get_masses().sum())
    vol_a3 = n_mol * h2o_mass * AMU_PER_A3_TO_G_CM3 / density_g_cm3
    box_L = vol_a3 ** (1.0 / 3.0)

    m = int(math.ceil(n_mol ** (1.0 / 3.0)))
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij"), axis=-1).reshape(-1, 3)
    chosen = rng.choice(len(grid), size=n_mol, replace=False)
    chosen.sort()
    spacing = box_L / m
    centers = (grid[chosen] + 0.5) * spacing
    # Small random jitter keeping O-O spacing well above 2.6 A
    jitter = min(0.18, max(0.0, 0.25 * (spacing - 2.70)))
    if jitter > 0.0:
        centers += rng.uniform(-jitter, jitter, size=centers.shape)

    # Local H2O geometry (TIP3P / SPC/Fw equilibrium: r_OH = 0.9572 A, angle = 104.52 deg)
    r_oh = 0.9572
    half_ang = math.radians(104.52 / 2.0)
    h1_local = np.array([r_oh * math.sin(half_ang), r_oh * math.cos(half_ang), 0.0])
    h2_local = np.array([-r_oh * math.sin(half_ang), r_oh * math.cos(half_ang), 0.0])
    R = _random_rotation_matrices(n_mol, rng)

    pos = np.empty((3 * n_mol, 3), dtype=np.float64)
    pos[0::3] = centers
    pos[1::3] = centers + R @ h1_local
    pos[2::3] = centers + R @ h2_local
    symbols = ["O", "H", "H"] * n_mol
    atoms = Atoms(symbols=symbols, positions=pos, cell=[box_L, box_L, box_L], pbc=True)
    atoms.wrap()
    return atoms


def _spcfw_forces_216(pos: np.ndarray, box_L: float) -> tuple[float, np.ndarray]:
    """Vectorized SPC/Fw flexible water forcefield (Wu, Tepper, Voth, JCP 124, 024503, 2006)
    with Wolf-damped electrostatics for fast CPU liquid pre-equilibration of 216-molecule boxes."""
    n_atoms = len(pos)
    n_mol = n_atoms // 3
    forces = np.zeros_like(pos)
    energy = 0.0

    # --- Intramolecular O-H bonds (k_b = 45.92 eV/A^2, r0 = 1.012 A in SPC/Fw; use 0.97 A for MACE-like OH)
    r0 = 0.970
    k_b = 45.92  # eV / A^2 (1/2 k_b (r - r0)^2)
    o_pos = pos[0::3]
    h1_pos = pos[1::3]
    h2_pos = pos[2::3]
    d1 = h1_pos - o_pos
    d1 -= box_L * np.round(d1 / box_L)
    d2 = h2_pos - o_pos
    d2 -= box_L * np.round(d2 / box_L)
    r1 = np.linalg.norm(d1, axis=1)
    r2 = np.linalg.norm(d2, axis=1)
    u1 = d1 / r1[:, None]
    u2 = d2 / r2[:, None]
    energy += 0.5 * k_b * float(np.sum((r1 - r0) ** 2 + (r2 - r0) ** 2))
    f_b1 = -k_b * (r1 - r0)[:, None] * u1
    f_b2 = -k_b * (r2 - r0)[:, None] * u2
    forces[1::3] += f_b1
    forces[2::3] += f_b2
    forces[0::3] -= f_b1 + f_b2

    # --- Intramolecular H-O-H angle (theta0 = 104.52 deg, k_a = 3.29 eV/rad^2)
    theta0 = math.radians(104.52)
    k_a = 3.29
    cos_t = np.clip(np.sum(u1 * u2, axis=1), -0.999999, 0.999999)
    theta = np.arccos(cos_t)
    sin_t = np.maximum(np.sin(theta), 1e-6)
    dE_dth = k_a * (theta - theta0)
    energy += 0.5 * k_a * float(np.sum((theta - theta0) ** 2))
    # d(theta)/d(d1) = -(u2 - cos_t * u1) / (r1 * sin_t)
    f_a1 = (dE_dth / (r1 * sin_t))[:, None] * (u2 - cos_t[:, None] * u1)
    f_a2 = (dE_dth / (r2 * sin_t))[:, None] * (u1 - cos_t[:, None] * u2)
    forces[1::3] += f_a1
    forces[2::3] += f_a2
    forces[0::3] -= f_a1 + f_a2

    # --- Intermolecular O-O Lennard-Jones (sigma = 3.1655 A, eps = 0.006739 eV, r_cut = 8.5 A)
    sigma = 3.1655
    eps = 0.006739
    rcut = min(8.5, 0.48 * box_L)
    rcut2 = rcut * rcut
    rij = o_pos[:, None, :] - o_pos[None, :, :]
    rij -= box_L * np.round(rij / box_L)
    r2_oo = np.sum(rij * rij, axis=-1)
    mask = (r2_oo > 1e-8) & (r2_oo < rcut2)
    ii, jj = np.where(np.triu(mask, k=1))
    if len(ii) > 0:
        dvec = rij[ii, jj]
        dist2 = np.maximum(r2_oo[ii, jj], 2.25)  # floor at 1.5 A to avoid overflow during first step
        inv_r2 = 1.0 / dist2
        sr2 = (sigma * sigma) * inv_r2
        sr6 = sr2 * sr2 * sr2
        sr12 = sr6 * sr6
        energy += float(np.sum(4.0 * eps * (sr12 - sr6)))
        fscal = 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2
        fvec = fscal[:, None] * dvec
        np.add.at(forces, 3 * ii, fvec)
        np.add.at(forces, 3 * jj, -fvec)

    # --- Intermolecular shifted-force Wolf Coulomb (q_O = -0.82, q_H = +0.41, alpha = 0.22 A^-1)
    ke_coul = 14.399645  # e^2 / (4 pi eps0) in eV * A
    q = np.tile(np.array([-0.82, 0.41, 0.41], dtype=np.float64), n_mol)
    alpha = 0.22
    erfc_rc = math.erfc(alpha * rcut)
    exp_rc = math.exp(-(alpha * rcut) ** 2)
    f_shift_coeff = erfc_rc / (rcut * rcut) + 2.0 * alpha / (math.sqrt(math.pi) * rcut) * exp_rc

    d_all = pos[:, None, :] - pos[None, :, :]
    d_all -= box_L * np.round(d_all / box_L)
    r2_all = np.sum(d_all * d_all, axis=-1)
    mol_idx = np.arange(n_atoms) // 3
    inter = (mol_idx[:, None] != mol_idx[None, :]) & (r2_all < rcut2) & (r2_all > 1e-8)
    ai, aj = np.where(np.triu(inter, k=1))
    if len(ai) > 0:
        dv = d_all[ai, aj]
        r = np.sqrt(np.maximum(r2_all[ai, aj], 1.0))
        qq = ke_coul * q[ai] * q[aj]
        # Fast rational approximation for erfc(x) (Abramowitz & Stegun 7.1.26, max err 1.5e-7)
        x = alpha * r
        t = 1.0 / (1.0 + 0.3275911 * x)
        poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        expx2 = np.exp(-x * x)
        erfc_x = poly * expx2
        v_pair = qq * (erfc_x / r - erfc_rc / rcut)
        energy += float(np.sum(v_pair))
        f_mag = qq * (erfc_x / (r * r) + 2.0 * alpha / (math.sqrt(math.pi) * r) * expx2 - f_shift_coeff)
        fv = (f_mag / r)[:, None] * dv
        np.add.at(forces, ai, fv)
        np.add.at(forces, aj, -fv)
        # Soft intermolecular H-H and O-H steric guard if closer than 1.5 A
        close = r < 1.55
        if np.any(close):
            ci, cj = ai[close], aj[close]
            rc = r[close]
            fc = (15.0 * (1.55 - rc) / rc)[:, None] * dv[close]
            np.add.at(forces, ci, fc)
            np.add.at(forces, cj, -fc)

    return energy, forces


def build_liquid_water_648(
    density_g_cm3: float = 1.0,
    temperature_K: float = 300.0,
    n_steps: int = 800,
    seed: int = 20261215,
) -> Atoms:
    """Build and CPU-thermalize a 216-molecule (648-atom) liquid water box at 300 K, ~1.00 g/cm^3."""
    atoms = _pack_water_box(216, density_g_cm3=density_g_cm3, seed=seed)
    box_L = float(atoms.cell[0, 0])
    pos = atoms.positions.copy()
    masses = atoms.get_masses()[:, None]
    set_exact_300k_velocities(atoms, temperature_K=temperature_K, seed=seed + 11)
    vel = atoms.get_velocities().copy()

    # Fast BAOAB Langevin integration in SPC/Fw (~1.5 ms/step -> ~1.2 s for 800 steps)
    dt = 0.5 * units.fs
    gamma = 0.02 / units.fs  # strong damping for rapid liquid equilibration (tau = 50 fs)
    c1 = math.exp(-gamma * dt)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
    sigma_v = np.sqrt(units.kB * temperature_K / masses)
    rng = np.random.default_rng(seed + 99)

    _, forces = _spcfw_forces_216(pos, box_L)
    for _ in range(n_steps):
        vel += 0.5 * dt * forces / masses
        pos += 0.5 * dt * vel
        vel = c1 * vel + c2 * sigma_v * rng.standard_normal(vel.shape)
        vel -= (masses * vel).sum(axis=0, keepdims=True) / masses.sum()
        pos += 0.5 * dt * vel
        pos %= box_L
        _, forces = _spcfw_forces_216(pos, box_L)
        vel += 0.5 * dt * forces / masses

    atoms.positions = pos
    # Keep every H2O molecule intact (whole relative to its oxygen, oxygen wrapped into [0, box_L))
    o_w = np.mod(atoms.positions[0::3], box_L)
    for h_off in (1, 2):
        dh = atoms.positions[h_off::3] - o_w
        dh -= box_L * np.round(dh / box_L)
        atoms.positions[h_off::3] = o_w + dh
    atoms.positions[0::3] = o_w
    atoms.set_velocities(vel)
    # Rescale velocities cleanly to exact 300.0 K with zero COM drift
    set_exact_300k_velocities(atoms, temperature_K=temperature_K, seed=seed + 202)
    return atoms


def _unwrap_water_molecules(atoms: Atoms) -> Atoms:
    """Ensure every H2O (O, H, H) triple is intact (unwrapped relative to O, with O in [0, L))."""
    out = atoms.copy()
    L = np.diag(out.cell.array)
    pos = out.positions.copy()
    o_pos = np.mod(pos[0::3], L[None, :])
    pos[0::3] = o_pos
    for h_off in (1, 2):
        dh = pos[h_off::3] - o_pos
        dh -= L[None, :] * np.round(dh / L[None, :])
        pos[h_off::3] = o_pos + dh
    out.positions = pos
    return out


def build_liquid_water_large(
    n_mol: int,
    water_648: Atoms,
    *,
    density_g_cm3: float = 1.0,
    temperature_K: float = 300.0,
    seed: int = 20261215,
) -> Atoms:
    """Build larger liquid water boxes (5,184 or 13,824 atoms) without MP/external files.

    - If n_mol == 216 * k^3 (e.g. 1,728 = 216 * 8 -> 5,184 atoms), unwraps molecules whole first,
      replicates the equilibrated water_648 box cleanly, and assigns fresh independent 300 K
      velocities + mild rigid-molecule decorrelation jitter.
    - For arbitrary n_mol (e.g. 4,608 -> 13,824 atoms), packs into a cubic 1.000 g/cm^3 box
      with SO(3) orientations + cell-list O-O and intermolecular H-H/O-H clash removal.
    """
    if n_mol % 216 == 0:
        factor = round((n_mol // 216) ** (1.0 / 3.0))
        if 216 * (factor ** 3) == n_mol:
            whole = _unwrap_water_molecules(water_648)
            atoms = whole.repeat((factor, factor, factor))
            # Mild rigid-molecule decorrelation jitter so periodic replicas aren't identical
            rng = np.random.default_rng(seed)
            pos = atoms.positions.reshape(-1, 3, 3)
            pos += rng.normal(0.0, 0.015, size=(len(pos), 1, 3))
            atoms.positions = pos.reshape(-1, 3)
            atoms = _unwrap_water_molecules(atoms)
            set_exact_300k_velocities(atoms, temperature_K=temperature_K, seed=seed + 500)
            return atoms

    # General cubic packing (e.g. 4,608 molecules = 13,824 atoms) with fast cell-list clash removal
    atoms = _pack_water_box(n_mol, density_g_cm3=density_g_cm3, seed=seed)
    atoms = _unwrap_water_molecules(atoms)
    box_L = float(atoms.cell[0, 0])
    pos = atoms.positions.copy()
    o_pos = pos[0::3]
    rng = np.random.default_rng(seed + 42)
    r_oh = 0.9572
    half_ang = math.radians(104.52 / 2.0)
    h1_local = np.array([r_oh * math.sin(half_ang), r_oh * math.cos(half_ang), 0.0])
    h2_local = np.array([-r_oh * math.sin(half_ang), r_oh * math.cos(half_ang), 0.0])

    # Phase 1: cell-list O-O steric relaxation (pushes any O-O < 2.82 A apart smoothly)
    n_cell = max(3, int(math.floor(box_L / 3.2)))
    for _ in range(25):
        cell_idx = np.floor((o_pos % box_L) / (box_L / n_cell)).astype(np.int64) % n_cell
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for idx, c in enumerate(cell_idx):
            buckets.setdefault((int(c[0]), int(c[1]), int(c[2])), []).append(idx)
        disp = np.zeros_like(o_pos)
        max_push = 0.0
        for (cx, cy, cz), ids_a in buckets.items():
            a_arr = np.asarray(ids_a, dtype=np.int64)
            pa = o_pos[a_arr]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = ((cx + dx) % n_cell, (cy + dy) % n_cell, (cz + dz) % n_cell)
                        ids_b = buckets.get(nb)
                        if not ids_b or nb < (cx, cy, cz):
                            continue
                        b_arr = np.asarray(ids_b, dtype=np.int64)
                        pb = o_pos[b_arr]
                        dv = pa[:, None, :] - pb[None, :, :]
                        dv -= box_L * np.round(dv / box_L)
                        d2 = np.sum(dv * dv, axis=-1)
                        if nb == (cx, cy, cz):
                            mask = np.triu((d2 > 1e-10) & (d2 < 2.82 * 2.82), k=1)
                        else:
                            mask = (d2 > 1e-10) & (d2 < 2.82 * 2.82)
                        ii, jj = np.where(mask)
                        if len(ii) == 0:
                            continue
                        dist = np.sqrt(d2[ii, jj])
                        push = 0.25 * (2.82 - dist)
                        max_push = max(max_push, float(push.max()))
                        step = (push / dist)[:, None] * dv[ii, jj]
                        np.add.at(disp, a_arr[ii], step)
                        np.add.at(disp, b_arr[jj], -step)
        if max_push < 1e-3:
            break
        o_pos += disp
        pos[0::3] += disp
        pos[1::3] += disp
        pos[2::3] += disp

    # Phase 2: re-orient any molecule with intermolecular H-H < 1.65 A or intermolecular O-H < 1.65 A
    for _ in range(30):
        cell_idx = np.floor((pos[0::3] % box_L) / (box_L / n_cell)).astype(np.int64) % n_cell
        buckets = {}
        for idx, c in enumerate(cell_idx):
            buckets.setdefault((int(c[0]), int(c[1]), int(c[2])), []).append(idx)
        clashing: set[int] = set()
        for (cx, cy, cz), ids_a in buckets.items():
            a_mols = np.asarray(ids_a, dtype=np.int64)
            pa = pos.reshape(-1, 3, 3)[a_mols]  # (na, 3, 3)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = ((cx + dx) % n_cell, (cy + dy) % n_cell, (cz + dz) % n_cell)
                        ids_b = buckets.get(nb)
                        if not ids_b or nb < (cx, cy, cz):
                            continue
                        b_mols = np.asarray(ids_b, dtype=np.int64)
                        pb = pos.reshape(-1, 3, 3)[b_mols]  # (nb, 3, 3)
                        # Check all 3x3 atom pairs between different molecules
                        dv = pa[:, None, :, None, :] - pb[None, :, None, :, :]  # (na, nb, 3, 3, 3)
                        dv -= box_L * np.round(dv / box_L)
                        d2 = np.sum(dv * dv, axis=-1)  # (na, nb, 3, 3)
                        min_d2 = d2.min(axis=(2, 3))  # (na, nb)
                        if nb == (cx, cy, cz):
                            np.fill_diagonal(min_d2, 99.0)
                        ci, cj = np.where(min_d2 < 1.65 * 1.65)
                        for idx_a, idx_b in zip(ci.tolist(), cj.tolist()):
                            clashing.add(int(a_mols[idx_a]))
                            clashing.add(int(b_mols[idx_b]))
        if not clashing:
            break
        c_list = sorted(clashing)
        R_new = _random_rotation_matrices(len(c_list), rng)
        for k, mol_id in enumerate(c_list):
            oc = pos[3 * mol_id]
            pos[3 * mol_id + 1] = oc + R_new[k] @ h1_local
            pos[3 * mol_id + 2] = oc + R_new[k] @ h2_local

    atoms.positions = pos
    atoms = _unwrap_water_molecules(atoms)
    set_exact_300k_velocities(atoms, temperature_K=temperature_K, seed=seed + 700)
    return atoms


# --------------------------------------------------------------------------- anisotropic geometries

def build_srtio3_vacuum_slab(
    nx: int = 40,
    ny: int = 30,
    nz: int = 10,
    vacuum_A: float = 220.0,
    rattle_A: float = 0.03,
    temperature_K: float = 300.0,
    seed: int = 20261221,
) -> Atoms:
    """Anisotropic SrTiO3 vacuum slab: longest cell axis is c (with vacuum), longest OCCUPIED span is a.

    Designed for live GPU occupied-span orientation validation: naive longest-box-edge sorting puts
    the vacuum-padded axis c first, whereas occupied-span screening S_i = L_i - max_gap_i puts a first.
    """
    a = 3.905
    slab = build_srtio3_unit(a).repeat((nx, ny, nz))
    rng = np.random.default_rng(seed)
    if rattle_A > 0.0:
        slab.positions += rng.normal(0.0, rattle_A, size=slab.positions.shape)
    # Center slab along z inside [0, Lz + vacuum_A]
    cell = slab.cell.array.copy()
    slab_thickness = cell[2, 2]
    total_z = slab_thickness + vacuum_A
    cell[2, 2] = total_z
    slab.set_cell(cell, scale_atoms=False)
    slab.positions[:, 2] = (slab.positions[:, 2] % slab_thickness) + 0.5 * vacuum_A
    slab.positions[:, 0] %= cell[0, 0]
    slab.positions[:, 1] %= cell[1, 1]
    set_exact_300k_velocities(slab, temperature_K=temperature_K, seed=seed + 100)
    return slab


def build_srtio3_rod(
    nx: int = 160,
    ny: int = 10,
    nz: int = 10,
    rattle_A: float = 0.03,
    temperature_K: float = 300.0,
    seed: int = 20261222,
) -> Atoms:
    """Periodic anisotropic SrTiO3 rod (long axis a >> b = c) for live GPU wavefront orientation checks."""
    return build_thermal_crystal(
        build_srtio3_unit(),
        (nx, ny, nz),
        rattle_A=rattle_A,
        temperature_K=temperature_K,
        seed=seed,
    )


# --------------------------------------------------------------------------- quality checks

def check_min_distances(atoms: Atoms, max_check_atoms: int = 2000) -> dict[str, float]:
    """Verify absence of unphysical close contacts (exact full check for <=max_check_atoms,
    or fast spatial-hash cell-list check for larger systems)."""
    pos = atoms.positions
    cell = atoms.cell.array
    lengths = np.diag(cell)
    n = len(atoms)
    cutoff = 3.0
    n_cell = np.maximum(3, np.floor(lengths / cutoff).astype(np.int64))
    c_size = lengths / n_cell
    idx_cell = np.floor((pos % lengths) / c_size).astype(np.int64) % n_cell
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i, c in enumerate(idx_cell):
        buckets.setdefault((int(c[0]), int(c[1]), int(c[2])), []).append(i)

    min_all = float("inf")
    min_oo = float("inf")
    min_oh = float("inf")
    min_hh = float("inf")
    nums = atoms.get_atomic_numbers()

    for key, ids_a in buckets.items():
        cx, cy, cz = key
        a_arr = np.asarray(ids_a, dtype=np.int64)
        pa = pos[a_arr]
        na = nums[a_arr]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nb = ((cx + dx) % int(n_cell[0]), (cy + dy) % int(n_cell[1]), (cz + dz) % int(n_cell[2]))
                    ids_b = buckets.get(nb)
                    if not ids_b or nb < key:
                        continue
                    b_arr = np.asarray(ids_b, dtype=np.int64)
                    pb = pos[b_arr]
                    dv = pa[:, None, :] - pb[None, :, :]
                    dv -= lengths * np.round(dv / lengths)
                    d2 = np.sum(dv * dv, axis=-1)
                    if nb == key:
                        d2 = np.where(np.triu(np.ones_like(d2, dtype=bool), k=1), d2, np.inf)
                    m = float(np.sqrt(np.min(d2)))
                    if m < min_all:
                        min_all = m
                    if set(np.unique(nums)).issubset({1, 8}):
                        nb_z = nums[b_arr]
                        oo_mask = (na[:, None] == 8) & (nb_z[None, :] == 8)
                        oh_mask = ((na[:, None] == 8) & (nb_z[None, :] == 1)) | ((na[:, None] == 1) & (nb_z[None, :] == 8))
                        hh_mask = (na[:, None] == 1) & (nb_z[None, :] == 1)
                        if np.any(oo_mask):
                            min_oo = min(min_oo, float(np.sqrt(np.min(np.where(oo_mask, d2, np.inf)))))
                        if np.any(oh_mask):
                            min_oh = min(min_oh, float(np.sqrt(np.min(np.where(oh_mask, d2, np.inf)))))
                        if np.any(hh_mask):
                            min_hh = min(min_hh, float(np.sqrt(np.min(np.where(hh_mask, d2, np.inf)))))

    res = {"min_dist_A": min_all}
    if math.isfinite(min_oo):
        res["min_OO_A"] = min_oo
    if math.isfinite(min_oh):
        res["min_OH_A"] = min_oh
    if math.isfinite(min_hh):
        res["min_HH_A"] = min_hh
    return res


def equilibrate_with_loupmd(
    atoms: Atoms,
    model_key: str,
    model_dirs: list[Path],
    *,
    steps: int = 2000,
    dt_fs: float = 0.5,
    temperature_K: float = 300.0,
    friction_per_fs: float = 0.01,
    seed: int = 20261215,
) -> tuple[Atoms, dict[str, Any]]:
    """Run genuine GPU 300 K Langevin equilibration via LoupMD and return final thermalized Atoms."""
    import loupmd as lm

    spec = bc.MODELS[model_key]
    ckpt = bc.resolve_model_path(model_key, model_dirs=model_dirs, verify=True)
    ff = lm.load(
        str(ckpt),
        head=spec.head,
        sha256=spec.sha256,
        charge=spec.charge,
        spin_multiplicity=spec.spin_multiplicity,
    )
    sim = lm.Simulation(
        atoms,
        ff,
        integrator=lm.integrators.Langevin(
            timestep_fs=dt_fs,
            temperature_K=temperature_K,
            friction_per_fs=friction_per_fs,
        ),
        output=None,
        seed=seed,
        skin=0.5,
        capacity="auto",
    )
    sim.start()
    summary = sim.run(steps=steps)
    out = sim.atoms.copy()
    info = {
        "equilibrated_with": f"loupmd:{lm.__version__}:{model_key}",
        "eq_steps": steps,
        "eq_dt_fs": dt_fs,
        "eq_final_T_K": float(summary.final_temperature_K),
        "eq_rebuilds": int(summary.rebuilds),
    }
    sim.close()
    return out, info


# --------------------------------------------------------------------------- CLI

def main() -> int:
    ap = argparse.ArgumentParser(description="Build and pin shared 300 K benchmark structures (zero MP CIFs).")
    ap.add_argument("--outdir", type=Path, default=bc.DEFAULT_STRUCTURES_DIR)
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--water-cpu-steps", type=int, default=800,
                    help="SPC/Fw CPU Langevin pre-equilibration steps for water_648 (default 800)")
    ap.add_argument("--equilibrate-loupmd", action="store_true",
                    help="Run short GPU Langevin 300 K equilibration on SrTiO3/NaCl/water via LoupMD")
    ap.add_argument("--model-dir", type=Path, action="append", default=[],
                    help="Directory containing MACE .model checkpoints (used with --equilibrate-loupmd)")
    ap.add_argument("--eq-steps-solid", type=int, default=1000, help="GPU eq steps for solids (dt=1.0 fs -> 1 ps)")
    ap.add_argument("--eq-steps-water", type=int, default=2000, help="GPU eq steps for water (dt=0.5 fs -> 1 ps)")
    ap.add_argument("--no-large-extxyz", action="store_true",
                    help="Skip .extxyz for >20k atom geometries (still writes exact float64 .npz)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    args.outdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "temperature_K": args.temperature,
        "seed": args.seed,
        "gpu_equilibrated": bool(args.equilibrate_loupmd),
        "source_policy": "self-built only (zero Materials Project CIFs)",
        "structures": {},
    }

    def record(name: str, atoms: Atoms, meta: dict[str, Any], check_dist: bool = True, write_xyz: bool = True):
        if check_dist:
            meta["distances"] = check_min_distances(atoms)
            if meta["distances"]["min_dist_A"] < 0.80:
                raise RuntimeError(f"{name}: unphysical close contact {meta['distances']}")
        entry = bc.save_structure_bundle(args.outdir / name, atoms, metadata=meta, write_extxyz=write_xyz)
        manifest["structures"][name] = entry
        dist_str = f"min_d={meta['distances']['min_dist_A']:.3f} A" if check_dist else "unit"
        print(
            f"[prep] {name:<18} N={entry['natoms']:>7,}  rho={entry['density_g_cm3']:.4f} g/cm3  "
            f"T={entry['temperature_K']:6.2f} K  {dist_str}  fp={entry['fingerprint'][:12]}",
            flush=True,
        )

    # 1. Unit cells for arbitrary replication
    sto_unit = build_srtio3_unit()
    record("srtio3_unit", sto_unit, {"kind": "unit_cell", "a_A": 3.905, "spacegroup": "Pm-3m"}, check_dist=False)

    nacl_unit = build_nacl_unit()
    record("nacl_unit", nacl_unit, {"kind": "unit_cell", "a_A": 5.640, "spacegroup": "Fm-3m"}, check_dist=False)

    # 2. SrTiO3 5,000 atoms (10x10x10)
    sto_5000 = build_thermal_crystal(sto_unit, (10, 10, 10), rattle_A=0.04, temperature_K=args.temperature, seed=args.seed)
    meta_sto = {"kind": "bulk_perovskite", "repeat": [10, 10, 10], "rattle_A": 0.04}
    if args.equilibrate_loupmd:
        sto_5000, eq_info = equilibrate_with_loupmd(
            sto_5000, "omat0-medium", args.model_dir, steps=args.eq_steps_solid, dt_fs=1.0,
            temperature_K=args.temperature, seed=args.seed,
        )
        meta_sto.update(eq_info)
    record("srtio3_5000", sto_5000, meta_sto)

    # 3. NaCl 4,096 atoms (8x8x8 conventional)
    nacl_4096 = build_thermal_crystal(nacl_unit, (8, 8, 8), rattle_A=0.05, temperature_K=args.temperature, seed=args.seed + 1)
    meta_nacl = {"kind": "bulk_rocksalt", "repeat": [8, 8, 8], "rattle_A": 0.05}
    if args.equilibrate_loupmd:
        nacl_4096, eq_info = equilibrate_with_loupmd(
            nacl_4096, "omat0-medium", args.model_dir, steps=args.eq_steps_solid, dt_fs=1.0,
            temperature_K=args.temperature, seed=args.seed + 1,
        )
        meta_nacl.update(eq_info)
    record("nacl_4096", nacl_4096, meta_nacl)

    # 4. Liquid H2O: 648 (216 mol), 5,184 (1,728 mol), 13,824 (4,608 mol) at 1.000 g/cm^3, 300 K
    water_648 = build_liquid_water_648(
        density_g_cm3=1.0, temperature_K=args.temperature, n_steps=args.water_cpu_steps, seed=args.seed + 2
    )
    meta_w648 = {"kind": "liquid_water", "molecules": 216, "target_density_g_cm3": 1.0, "cpu_spcfw_steps": args.water_cpu_steps}
    if args.equilibrate_loupmd:
        water_648, eq_info = equilibrate_with_loupmd(
            water_648, "off24-medium", args.model_dir, steps=args.eq_steps_water, dt_fs=0.5,
            temperature_K=args.temperature, seed=args.seed + 2,
        )
        meta_w648.update(eq_info)
    record("water_648", water_648, meta_w648)

    water_5184 = build_liquid_water_large(
        1728, water_648, density_g_cm3=1.0, temperature_K=args.temperature, seed=args.seed + 3
    )
    meta_w5184 = {"kind": "liquid_water", "molecules": 1728, "target_density_g_cm3": 1.0}
    if args.equilibrate_loupmd:
        water_5184, eq_info = equilibrate_with_loupmd(
            water_5184, "off24-medium", args.model_dir, steps=max(400, args.eq_steps_water // 4), dt_fs=0.5,
            temperature_K=args.temperature, seed=args.seed + 3,
        )
        meta_w5184.update(eq_info)
    record("water_5184", water_5184, meta_w5184)

    water_13824 = build_liquid_water_large(
        4608, water_648, density_g_cm3=1.0, temperature_K=args.temperature, seed=args.seed + 4
    )
    meta_w13824 = {"kind": "liquid_water", "molecules": 4608, "target_density_g_cm3": 1.0}
    if args.equilibrate_loupmd:
        water_13824, eq_info = equilibrate_with_loupmd(
            water_13824, "off24-medium", args.model_dir, steps=max(200, args.eq_steps_water // 8), dt_fs=0.5,
            temperature_K=args.temperature, seed=args.seed + 4,
        )
        meta_w13824.update(eq_info)
    record("water_13824", water_13824, meta_w13824)

    # 5. Anisotropic vacuum slab & rod for live GPU orientation-screening validation
    slab = build_srtio3_vacuum_slab(
        nx=40, ny=30, nz=10, vacuum_A=220.0, rattle_A=0.03, temperature_K=args.temperature, seed=args.seed + 10
    )
    record(
        "srtio3_slab_60000",
        slab,
        {"kind": "vacuum_slab", "repeat": [40, 30, 10], "vacuum_A": 220.0, "occupied_span_A": [156.2, 117.15, 39.05]},
        write_xyz=not args.no_large_extxyz,
    )

    rod = build_srtio3_rod(
        nx=160, ny=10, nz=10, rattle_A=0.03, temperature_K=args.temperature, seed=args.seed + 11
    )
    record(
        "srtio3_rod_80000",
        rod,
        {"kind": "periodic_rod", "repeat": [160, 10, 10]},
        write_xyz=not args.no_large_extxyz,
    )

    # Write manifest + SHA256SUMS
    manifest["elapsed_s"] = round(time.perf_counter() - t_start, 3)
    bc.atomic_write_json(args.outdir / "manifest.json", manifest)

    lines = []
    for name, entry in sorted(manifest["structures"].items()):
        lines.append(f"{entry['npz_sha256']}  {entry['npz']}")
        if "extxyz" in entry:
            lines.append(f"{entry['extxyz_sha256']}  {entry['extxyz']}")
    (args.outdir / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"[prep] Done in {manifest['elapsed_s']:.2f} s -> {args.outdir / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
