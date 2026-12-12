"""Short reverse edge tiles must preserve each edge, including partial warps and periodic images."""
import numpy as np
import pytest
from gpu_support import find_model, maxwell_velocities, srtio3

from loupmd import LoupEngine, ensure_loup_bundle


@pytest.mark.parametrize("rep", [1, 2, 3])
@pytest.mark.parametrize("mh1", [False, True])
def test_small_edge_tiles(sto_bundle, monkeypatch, capfd, rep, mh1):
    bundle = (ensure_loup_bundle(find_model("mace-mh-1.model"), [8, 22, 38], head="matpes_r2scan")
              if mh1 else sto_bundle)
    monkeypatch.setenv("LOUP_CONV_TUNE", "0")
    monkeypatch.setenv("LOUP_JIT", "0")
    monkeypatch.setenv("LOUP_DEBUG_SPLINE", "1")
    atoms = srtio3(rep)
    atoms.rattle(0.04, seed=13)
    velocity = maxwell_velocities(atoms, 300, 11)

    def simulate(enable):
        monkeypatch.setenv("LOUP_SMALL_EDGE_TILES", str(enable))
        eng = LoupEngine(bundle)
        eng.set_system(atoms.numbers, atoms.get_masses(), skin=0.25)
        capfd.readouterr()
        e, f, s = eng.evaluate(atoms.positions, atoms.cell.array, compute_stress=True)
        assert ("small-cell reverse, layer 0" in capfd.readouterr().err) == bool(enable)
        eng.set_state(atoms.positions, velocity, atoms.cell.array)
        stats = eng.run_nve(24, 1.0)
        assert stats.dangerous_builds == 0 and np.isfinite(stats.final_temperature_k)
        return e / len(atoms), f, s, eng.get_state()[0]

    for a, b, tol in zip(simulate(0), simulate(1), (2e-6, 2e-5, 2e-7, 2e-5)):
        assert np.max(np.abs(a - b)) < tol
