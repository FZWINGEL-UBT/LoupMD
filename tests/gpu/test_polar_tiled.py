"""MACE-POLAR-1 in the tiled call: the message-passing layers tile by tile, the long-range part as one whole-system head
between the forward and the backward sweeps.

After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Sec. II.A, Algorithm 1 (ERSTREAM_IDEAS.md item 2): a forward
sweep per layer keeps each layer's output, the long-range head runs once on the whole system (its SCF, Fukui
equilibration and k-space are global), and the backward sweeps replay each layer with the head's dE/dh as the adjoint.
Energy, forces and stress must be the whole-system call's on the same k-space path. Every test skips when its model
file is absent.
"""
from __future__ import annotations

import gc
import os

import numpy as np
import pytest
from ase.build import bulk
from gpu_support import find_model

from loupmd import LoupEngine, _core, ensure_loup_bundle

KEYS = ("LOUP_POLAR_KSPACE", "LOUP_POLAR_HFOLD", "LOUP_TILE_HOST_STATE", "LOUP_DEBUG_TILE_TIMES",
        "LOUP_POLAR_CHUNK")
SKIN = 0.5


def _set_env(env):
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)


@pytest.fixture(autouse=True)
def _restore_env():
    saved = {k: os.environ.get(k) for k in KEYS}
    yield
    for k, v in saved.items():
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v


def _nacl():
    """NaCl 4x4x4 (512 atoms), displaced and sheared: 8 tiles of 100 receivers."""
    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((4, 4, 4))
    at.positions += np.random.default_rng(3).normal(0.0, 0.05, at.positions.shape)
    F = np.eye(3) + np.array([[0.01, 0.004, 0.0], [0.0, -0.006, 0.003], [0.002, 0.0, 0.008]])
    at.set_cell(at.cell.array @ F.T, scale_atoms=True)
    return at


def _whole(bundle, at, env):
    _set_env(env)
    eng = LoupEngine(bundle)
    try:
        eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=SKIN)
        return eng.evaluate(at.positions, at.cell.array, compute_stress=True)
    finally:
        del eng
        gc.collect()


def _tiled(bundle, at, env, receivers=100):
    _set_env(env)
    eng = LoupEngine(bundle)
    try:
        return eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, receivers, skin=SKIN)
    finally:
        del eng
        gc.collect()


def _diff(a, b, n):
    return abs(a[0] - b[0]) / n, np.abs(a[1] - b[1]).max(), np.abs(np.asarray(a[2]) - np.asarray(b[2])).max()


CASES = [  # model, k-space, hidden fold (LOUP_POLAR_HFOLD: 0 off, 3 both degrees on any GPU)
    ("S", "direct", "0"), ("S", "mesh", "0"),
    ("M", "direct", "0"), ("M", "mesh", "3"), ("M", "direct", "3"),
    ("L", "direct", "0"), ("L", "mesh", "3"), ("L", "direct", "3"),
]


@pytest.mark.parametrize("model,kspace,hfold", CASES, ids=[f"{m}-{k}-hfold{f}" for m, k, f in CASES])
def test_tiled_polar_gives_the_whole_system_result(model, kspace, hfold):
    """Measured on the 5060 Ti (30 November 2026, queue pid 88135): dE <= 1.5e-7 eV/atom, dF <= 5.0e-6 eV/A
    (POLAR-1-S; M and L <= 1.2e-6), dS <= 3.3e-8 eV/A^3: float32 rounding of other GEMM row counts."""
    at = _nacl()
    bundle = ensure_loup_bundle(find_model(f"MACE-POLAR-1-{model}.model"), [11, 17])
    env = {"LOUP_POLAR_KSPACE": kspace, "LOUP_POLAR_HFOLD": hfold}
    ref = _whole(bundle, at, env)
    e, f, s, tiles = _tiled(bundle, at, env)
    assert tiles >= 8
    de, df, ds = _diff((e, f, s), ref, len(at))
    print(f"tiled POLAR-1-{model} {kspace} hfold {hfold}: {tiles} tiles, dE {de:.2e} eV/atom, dF {df:.2e} eV/A, "
          f"dS {ds:.2e} eV/A^3")
    assert de < 1e-6
    assert df < 2e-5
    assert ds < 2e-7


def test_the_tiled_head_tunes_its_k_space_and_carries_the_fold(capfd):
    """Unset LOUP_POLAR_KSPACE (auto): the head times both k-space paths at the whole system's size and keeps the
    faster; the result is the whole-system call's on that path. The fold's further input (POLAR-1-L, layer 2 reads
    layer 0's degree 2) is carried between the sweeps."""
    at = _nacl()
    bundle = ensure_loup_bundle(find_model("MACE-POLAR-1-L.model"), [11, 17])
    os.environ["LOUP_DEBUG_POLAR_KSPACE"] = "1"
    try:
        e, f, s, _ = _tiled(bundle, at, {"LOUP_POLAR_HFOLD": "3", "LOUP_DEBUG_TILE_TIMES": "1"})
    finally:
        os.environ.pop("LOUP_DEBUG_POLAR_KSPACE", None)
    err = capfd.readouterr().err
    assert "layer 2 also reads layer 0's degree 2" in err
    line = [ln for ln in err.splitlines() if f"POLAR k-space auto at {len(at)} atoms" in ln]
    assert len(line) == 1, err
    pick = line[0].rsplit(": ", 1)[1].strip()
    ref = _whole(bundle, at, {"LOUP_POLAR_KSPACE": pick, "LOUP_POLAR_HFOLD": "3"})
    de, df, ds = _diff((e, f, s), ref, len(at))
    assert de < 1e-6 and df < 2e-5 and ds < 2e-7


def test_a_tiled_call_on_a_kept_workspace_follows_new_positions():
    """The kept tile state (same cell, atoms within skin / 2) and the head's kept long-range system give a fresh
    engine's result."""
    at = _nacl()
    bundle = ensure_loup_bundle(find_model("MACE-POLAR-1-M.model"), [11, 17])
    env = {"LOUP_POLAR_KSPACE": "mesh"}
    moved = at.positions + np.random.default_rng(9).normal(0.0, 0.02, at.positions.shape)
    _set_env(env)
    eng = LoupEngine(bundle)
    eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, 100, skin=SKIN)
    kept = eng.evaluate_tiled(at.numbers, moved, at.cell.array, 100, skin=SKIN)
    del eng
    gc.collect()
    moved_at = at.copy()
    moved_at.positions = moved
    fresh = _tiled(bundle, moved_at, env)
    de, df, ds = _diff(kept[:3], fresh[:3], len(at))
    assert de < 1e-6 and df < 2e-5 and ds < 2e-7


HS_CASES = [("S", "direct", "0"), ("M", "mesh", "3"), ("L", "direct", "3")]


@pytest.mark.parametrize("host_state", ["0", "1"])
@pytest.mark.parametrize("model,kspace,hfold", HS_CASES, ids=[f"{m}-{k}-hfold{f}" for m, k, f in HS_CASES])
def test_the_head_in_chunks_gives_the_whole_system_result(model, kspace, hfold, host_state):
    """tiled-modes list 2 item 1, LOUP_POLAR_CHUNK=96: the head's per-row work (each SCF step's mixing, readout MLP
    and their reverse, the electron energy) in chunks of 96 rows, the last one 32; the reverse of a step recomputes
    its chunk's forward. The SCF's sums, the k-space and the degree-l blocks stay whole-system."""
    at = _nacl()
    bundle = ensure_loup_bundle(find_model(f"MACE-POLAR-1-{model}.model"), [11, 17])
    env = {"LOUP_POLAR_KSPACE": kspace, "LOUP_POLAR_HFOLD": hfold}
    ref = _whole(bundle, at, env)
    _set_env({**env, "LOUP_POLAR_CHUNK": "96", "LOUP_TILE_HOST_STATE": host_state})
    eng = LoupEngine(bundle)
    try:
        first = eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, 100, skin=SKIN)
        again = eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, 100, skin=SKIN)
    finally:
        del eng
        gc.collect()
    assert first[3] >= 8
    for got in (first, again):
        de, df, ds = _diff(got[:3], ref, len(at))
        print(f"chunked head POLAR-1-{model} {kspace} hfold {hfold} host state {host_state}: dE {de:.2e} eV/atom, "
              f"dF {df:.2e} eV/A, dS {ds:.2e} eV/A^3")
        assert de < 1e-6 and df < 2e-5 and ds < 2e-7


@pytest.mark.parametrize("model,kspace,hfold", HS_CASES, ids=[f"{m}-{k}-hfold{f}" for m, k, f in HS_CASES])
def test_the_host_state_gives_the_whole_system_result(model, kspace, hfold):
    """LOUP_TILE_HOST_STATE=1: every layer's output and gradient in mapped pinned host memory; the sweeps copy their
    rows in and out, the head reads and writes them over the bus in the host rows' order (its positions gathered, its
    forces scattered back), and POLAR-1-L's fold input (layer 2 reads layer 0's degree 2) comes from the host rows.
    Two calls: the second on the kept state."""
    at = _nacl()
    bundle = ensure_loup_bundle(find_model(f"MACE-POLAR-1-{model}.model"), [11, 17])
    env = {"LOUP_POLAR_KSPACE": kspace, "LOUP_POLAR_HFOLD": hfold}
    ref = _whole(bundle, at, env)
    _set_env({**env, "LOUP_TILE_HOST_STATE": "1"})
    eng = LoupEngine(bundle)
    try:
        first = eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, 100, skin=SKIN)
        again = eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, 100, skin=SKIN)
        ex = eng.last_execution()
    finally:
        del eng
        gc.collect()
    assert ex.host_state and ex.lists_kept and first[3] >= 8
    for got in (first, again):
        de, df, ds = _diff(got[:3], ref, len(at))
        print(f"host state POLAR-1-{model} {kspace} hfold {hfold}: dE {de:.2e} eV/atom, dF {df:.2e} eV/A, "
              f"dS {ds:.2e} eV/A^3")
        assert de < 1e-6 and df < 2e-5 and ds < 2e-7


def test_the_wavefront_mode_runs_the_barrier_order():
    """A long-range model's wavefront mode runs the tiled call's order around the head (which reads every atom's rows
    of every layer at once, so no row pool could shrink): the plan and the call are tiled, the result the whole
    system's. POLAR-1-S has three layers, which the short-range wavefront refuses."""
    at = _nacl()
    bundle = ensure_loup_bundle(find_model("MACE-POLAR-1-S.model"), [11, 17])
    env = {"LOUP_POLAR_KSPACE": "direct"}
    ref = _whole(bundle, at, env)
    _set_env(env)
    eng = LoupEngine(bundle)
    try:
        eng.set_execution(_core.LOUP_EXEC_WAVEFRONT, 100)
        plan = eng.plan_execution(at.numbers, at.positions, at.cell.array, skin=SKIN)
        e, f, s, tiles = eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, 100, skin=SKIN)
        ex = eng.last_execution()
    finally:
        del eng
        gc.collect()
    assert plan.mode == _core.LOUP_EXEC_TILED and ex.mode == _core.LOUP_EXEC_TILED and tiles >= 8
    de, df, ds = _diff((e, f, s), ref, len(at))
    assert de < 1e-6 and df < 2e-5 and ds < 2e-7


@pytest.mark.parametrize("host_state,chunk", [("0", ""), ("1", ""), ("0", "1000")])
def test_the_tiled_polar_plan_is_the_calls_device_peak(host_state, chunk):
    """The plan counts the head's whole-system buffers (PolarLR's per-atom rows, its k-space and mesh), every layer's
    output and gradient (or with the host state the head's row-order arrays), and the tile workspace: within 6% of a
    kept call's peak (POLAR-1-M, NaCl 8,000 atoms at a quarter of the card, so several tiles)."""
    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((10, 10, 10))
    at.positions += np.random.default_rng(1).normal(0.0, 0.04, at.positions.shape)
    bundle = ensure_loup_bundle(find_model("MACE-POLAR-1-M.model"), [11, 17])
    _set_env({"LOUP_TILE_HOST_STATE": host_state, **({"LOUP_POLAR_CHUNK": chunk} if chunk else {})})
    eng = LoupEngine(bundle)
    try:
        eng.set_execution(_core.LOUP_EXEC_TILED, 0, 0.25)
        plan = eng.plan_execution(at.numbers, at.positions, at.cell.array, skin=SKIN)
        eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, 0, skin=SKIN, compute_stress=False)
        _, _, _, tiles = eng.evaluate_tiled(at.numbers, at.positions, at.cell.array, 0, skin=SKIN,
                                            compute_stress=False)
        ex = eng.last_execution()
    finally:
        del eng
        gc.collect()
    predicted = plan.tiled_global_bytes + plan.tile_workspace_bytes
    print(f"tiled POLAR-1-M plan 8,000 atoms, host state {host_state}, chunk {chunk or 0}: cap {plan.receivers}, "
          f"{tiles} tiles, plan "
          f"{predicted / 1e6:.0f} MB, peak {ex.peak_bytes / 1e6:.0f} MB of {ex.budget_bytes / 1e6:.0f} MB")
    assert tiles >= 2
    assert plan.host_state == ex.host_state == (host_state == "1")
    assert abs(predicted - ex.peak_bytes) < 0.06 * ex.peak_bytes, (predicted, ex.peak_bytes)


def test_a_tiled_polar_simulation_follows_the_whole_systems_nve_trajectory():
    """lm.Simulation with capacity 'tiled' (the tiled MD loop, loup_tiled_run) on POLAR-1-S against the whole system's
    device loop: 20 steps of 1 fs from 300 K stay together to float32 force rounding. The default capacity 'auto' plans
    the cell (it fits whole) and runs the whole system."""
    import loupmd
    from gpu_support import maxwell_velocities
    from loupmd import integrators
    from loupmd.config import CapacityConfig

    at = _nacl()
    at.set_velocities(maxwell_velocities(at, 300.0, seed=6))
    _set_env({})
    ff = loupmd.load(find_model("MACE-POLAR-1-S.model"), trusted=True)
    nve = integrators.NVE(timestep_fs=1.0, fixcm=False)
    sims = {}
    for name, cap in (("whole", "whole"), ("auto", "auto"), ("tiled", CapacityConfig(mode="tiled", receivers=100))):
        sim = loupmd.Simulation(at, ff, integrator=nve, seed=1, skin=SKIN, capacity=cap)
        sim.run(steps=20)
        sims[name] = (sim.execution["mode"], sim.atoms)
        sim.close()
        del sim
        gc.collect()
    (mode_w, whole), (mode_a, auto), (mode_t, tiled) = sims["whole"], sims["auto"], sims["tiled"]
    dx = np.abs(tiled.positions - whole.positions).max()
    de = abs(tiled.get_potential_energy() - whole.get_potential_energy()) / len(at)
    print(f"tiled POLAR-1-S Simulation vs whole, 20 NVE steps: dx {dx:.2e} A, dE {de:.2e} eV/atom")
    assert (mode_w, mode_a, mode_t) == ("whole", "whole", "tiled")
    assert np.abs(auto.positions - whole.positions).max() <= 1e-5
    assert dx <= 1e-5 and de <= 1e-6
