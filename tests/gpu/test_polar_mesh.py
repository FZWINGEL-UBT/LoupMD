"""MACE-POLAR-1's k-space on a smooth-PME mesh (LOUP_POLAR_KSPACE=mesh) against the direct k sum.

After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 5-6: the long-range term of learned charges on an
FP64 cuFFT mesh (ERSTREAM_IDEAS.md item 1), or an FP32 one (LOUP_POLAR_MESH_FP32, default on 12.0 / 8.9 / 8.6). The mesh keeps the direct sum's k-vectors (masked at kcut), so the two
paths differ by the mesh's interpolation error and the direct sum's float32 phases only.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from ase.build import bulk
from gpu_support import find_model

from loupmd import LoupEngine, ensure_loup_bundle
from loupmd.errors import BackendError

MODEL = "MACE-POLAR-1-S.model"
KEYS = ("LOUP_POLAR_KSPACE", "LOUP_POLAR_MESH_SPACING", "LOUP_POLAR_PME_ORDER", "LOUP_POLAR_MESH_FP32")


def _engine(bundle, **env):
    saved = {k: os.environ.pop(k, None) for k in KEYS}
    os.environ.update(env)
    try:
        return LoupEngine(bundle, device_id=0)
    finally:
        for k in KEYS:
            os.environ.pop(k, None)
            if saved[k] is not None:
                os.environ[k] = saved[k]


def _cells():
    rng = np.random.default_rng(7)
    cubic = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((3, 3, 3))
    sheared = cubic.copy()
    F = np.eye(3) + np.array([[0.02, 0.03, -0.01], [0.0, -0.015, 0.02], [0.01, 0.0, 0.025]])
    sheared.set_cell(sheared.cell.array @ F.T, scale_atoms=True)
    out = []
    for name, at in (("cubic", cubic), ("sheared", sheared)):
        at = at.copy()
        at.positions += rng.normal(0.0, 0.06, at.positions.shape)
        out.append((name, at))
    return out


@pytest.mark.parametrize("name,atoms", _cells(), ids=[c[0] for c in _cells()])
def test_the_mesh_matches_the_direct_k_sum(name, atoms):
    zs = sorted(set(atoms.get_atomic_numbers().tolist()))
    bundle = ensure_loup_bundle(find_model(MODEL), zs)
    res = {}
    for side, env in (("direct", {"LOUP_POLAR_KSPACE": "direct"}),
                      ("mesh", {"LOUP_POLAR_KSPACE": "mesh", "LOUP_POLAR_MESH_FP32": "0"})):
        eng = _engine(bundle, **env)
        eng.set_system(atoms.get_atomic_numbers(), atoms.get_masses(), skin=0.5)
        res[side] = eng.evaluate(atoms.positions, atoms.cell.array, compute_stress=True)
        del eng
    (e0, f0, s0), (e1, f1, s1) = res["direct"], res["mesh"]
    n = len(atoms)
    assert abs(e1 - e0) / n < 1e-6                                   # eV/atom (measured 3e-8)
    assert np.abs(f1 - f0).max() < 2e-5                              # eV/A (measured 1e-6)
    assert np.abs(np.asarray(s1) - np.asarray(s0)).max() < 1e-7      # eV/A^3 (measured 5e-9)


@pytest.mark.parametrize("name,atoms", _cells(), ids=[c[0] for c in _cells()])
def test_the_fp32_mesh_matches_the_direct_k_sum_and_the_fp64_mesh(name, atoms):
    """LOUP_POLAR_MESH_FP32=1: a float grid, float spreads and R2C / C2R transforms (owner, 11 December 2026: FP32
    if it passes the 3x gate). Held to the FP64 mesh's own bounds against the direct sum."""
    zs = sorted(set(atoms.get_atomic_numbers().tolist()))
    bundle = ensure_loup_bundle(find_model(MODEL), zs)
    res = {}
    for side, env in (("direct", {"LOUP_POLAR_KSPACE": "direct"}),
                      ("mesh64", {"LOUP_POLAR_KSPACE": "mesh", "LOUP_POLAR_MESH_FP32": "0"}),
                      ("mesh32", {"LOUP_POLAR_KSPACE": "mesh", "LOUP_POLAR_MESH_FP32": "1"})):
        eng = _engine(bundle, **env)
        eng.set_system(atoms.get_atomic_numbers(), atoms.get_masses(), skin=0.5)
        res[side] = eng.evaluate(atoms.positions, atoms.cell.array, compute_stress=True)
        del eng
    n = len(atoms)
    for ref in ("direct", "mesh64"):
        e0, f0, s0 = res[ref]
        e1, f1, s1 = res["mesh32"]
        de, df = abs(e1 - e0) / n, np.abs(f1 - f0).max()
        ds = np.abs(np.asarray(s1) - np.asarray(s0)).max()
        print(f"{name} mesh32 vs {ref}: dE/N {de:.2e} eV, max dF {df:.2e} eV/A, max dS {ds:.2e} eV/A^3")
        assert de < 1e-6
        assert df < 2e-5
        assert ds < 1e-7


@pytest.mark.parametrize("fp32", ["0", "1"])
def test_forces_without_stress_match_forces_with_it(fp32):
    """The reverse spreads and transforms the charges only for the radial virial (the fields' receiver term comes from
    the derivatives the forward gather kept): a forces-only call must give the same forces as one with stress."""
    name, atoms = _cells()[1]
    zs = sorted(set(atoms.get_atomic_numbers().tolist()))
    bundle = ensure_loup_bundle(find_model(MODEL), zs)
    eng = _engine(bundle, LOUP_POLAR_KSPACE="mesh", LOUP_POLAR_MESH_FP32=fp32)
    eng.set_system(atoms.get_atomic_numbers(), atoms.get_masses(), skin=0.5)
    e0, f0, _ = eng.evaluate(atoms.positions, atoms.cell.array, compute_stress=True)
    e1, f1, _ = eng.evaluate(atoms.positions, atoms.cell.array, compute_stress=False)
    df = np.abs(f1 - f0).max()
    print(f"{name} FP32={fp32} forces-only vs with stress: max dF {df:.2e} eV/A")
    assert abs(e1 - e0) / len(atoms) < 1e-7
    assert df < 2e-6                                                 # run-to-run noise ~1e-6


def test_the_mesh_follows_a_cell_change_on_the_same_engine():
    _, at = _cells()[0]
    zs = sorted(set(at.get_atomic_numbers().tolist()))
    bundle = ensure_loup_bundle(find_model(MODEL), zs)
    eng = _engine(bundle, LOUP_POLAR_KSPACE="mesh")
    eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=0.5)
    eng.evaluate(at.positions, at.cell.array, compute_stress=True)
    cell = at.cell.array * 1.004
    pos = at.positions * 1.004
    reused = eng.evaluate(pos, cell, compute_stress=True)
    fresh = _engine(bundle, LOUP_POLAR_KSPACE="mesh")
    fresh.set_system(at.get_atomic_numbers(), at.get_masses(), skin=0.5)
    ref = fresh.evaluate(pos, cell, compute_stress=True)
    assert abs(reused[0] - ref[0]) / len(at) < 1e-6
    assert np.abs(reused[1] - ref[1]).max() < 1e-5


@pytest.mark.parametrize("env,reason", [
    ({"LOUP_POLAR_KSPACE": "fft"}, "LOUP_POLAR_KSPACE must be auto, direct or mesh"),
    ({"LOUP_POLAR_KSPACE": "mesh", "LOUP_POLAR_PME_ORDER": "5"}, "LOUP_POLAR_PME_ORDER must be 4, 6, 8 or 10"),
], ids=["kspace", "order"])
def test_bad_mesh_settings_are_refused_at_load(env, reason):
    _, at = _cells()[0]
    bundle = ensure_loup_bundle(find_model(MODEL), sorted(set(at.get_atomic_numbers().tolist())))
    with pytest.raises(BackendError, match=reason):
        _engine(bundle, **env)


def test_auto_times_both_paths_and_keeps_the_one_it_names(capfd):
    """LOUP_POLAR_KSPACE=auto (the default): the first call times one features pass per path at the system's size,
    names its pick under LOUP_DEBUG_POLAR_KSPACE=1, and gives that path's result."""
    _, at = _cells()[0]
    bundle = ensure_loup_bundle(find_model(MODEL), sorted(set(at.get_atomic_numbers().tolist())))
    os.environ["LOUP_DEBUG_POLAR_KSPACE"] = "1"
    try:
        eng = _engine(bundle)
        eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=0.5)
        got = eng.evaluate(at.positions, at.cell.array, compute_stress=True)
        del eng
    finally:
        os.environ.pop("LOUP_DEBUG_POLAR_KSPACE", None)
    err = capfd.readouterr().err
    line = [ln for ln in err.splitlines() if "POLAR k-space auto at" in ln]
    assert len(line) == 1, err
    pick = line[0].rsplit(": ", 1)[1].strip()
    assert pick in ("direct", "mesh")
    eng = _engine(bundle, LOUP_POLAR_KSPACE=pick)
    eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=0.5)
    ref = eng.evaluate(at.positions, at.cell.array, compute_stress=True)
    assert abs(got[0] - ref[0]) / len(at) < 1e-6
    assert np.abs(got[1] - ref[1]).max() < 2e-5
