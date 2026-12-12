"""Exercise the wide receiver and matrix kernels on the production-size shapes."""
import numpy as np
import pytest
from gpu_support import find_model, maxwell_velocities, srtio3

from loupmd import LoupEngine, ensure_loup_bundle


@pytest.mark.parametrize("mh1", [False, True])
@pytest.mark.parametrize("expand", [False, True])
def test_large_convolution(sto_bundle, monkeypatch, mh1, expand):
    bundle = (ensure_loup_bundle(find_model("mace-mh-1.model"), [8, 22, 38], head="matpes_r2scan")
              if mh1 else sto_bundle)
    atoms = srtio3(10)
    atoms.rattle(0.04, seed=13)
    velocity = maxwell_velocities(atoms, 300, 11)
    monkeypatch.setenv("LOUP_CONV_TUNE", "0")
    monkeypatch.setenv("LOUP_CONV_FWD_VARIANT", "1")
    monkeypatch.setenv("LOUP_SMALL_EDGE_TILES", "0")

    def simulate(enable):
        monkeypatch.setenv("LOUP_CONV_PLANES", str(enable))
        monkeypatch.setenv("LOUP_CONV_EXPAND", str(int(expand and enable)))
        monkeypatch.setenv("LOUP_GATE_FWD_L1", "2" if enable else "0")
        monkeypatch.setenv("LOUP_H2_WIDE", str(enable))
        eng = LoupEngine(bundle)
        eng.set_system(atoms.numbers, atoms.get_masses(), skin=0.25)
        e, f, s = eng.evaluate(atoms.positions, atoms.cell.array, compute_stress=True)
        eng.set_state(atoms.positions, velocity, atoms.cell.array)
        stats = eng.run_nve(12, 1.0)
        assert stats.dangerous_builds == 0 and np.isfinite(stats.final_temperature_k)
        return e / len(atoms), f, s, eng.get_state()[0]

    for a, b, tol in zip(simulate(0), simulate(1), (2e-6, 2e-5, 2e-7, 2e-5)):
        assert np.max(np.abs(a - b)) < tol
