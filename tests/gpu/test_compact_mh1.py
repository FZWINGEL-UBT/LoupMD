"""Exercise a compact trained MH-1 bundle on the normal force and MD paths."""
import numpy as np
from ase.build import bulk
from gpu_support import find_model, maxwell_velocities

from loupmd import LoupEngine, ensure_loup_bundle
from loupmd.export.bundle import read_bundle
from loupmd.export.compact_radial import compact_radial


def test_compact_mh1_against_original(tmp_path):
    source = ensure_loup_bundle(find_model("mace-mh-1.model"), [11, 17], head="matpes_r2scan")
    output = tmp_path / "small.loup"
    value, slope = compact_radial(source, output)
    assert max(value, slope) <= 1e-7
    meta, small = read_bundle(output)
    old, full = read_bundle(source)
    assert old["L0.J"] == "66" and meta["L0.J"] == "65"
    np.testing.assert_array_equal(small["L0.spline"][:, :, -1], full["L0.spline"][:, :, -1])
    assert small["L0.first_C0_0"].shape[0] == 128
    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((3, 3, 3))
    at.rattle(0.04, seed=7)
    v = maxwell_velocities(at, 300, 9)

    def evaluate(bundle):
        eng = LoupEngine(bundle)
        eng.set_system(at.numbers, at.get_masses(), skin=0.5)
        e, f, s = eng.evaluate(at.positions, at.cell.array, compute_stress=True)
        eng.set_state(at.positions, v, at.cell.array)
        stats = eng.run_nve(24, 1.0)
        assert stats.dangerous_builds == 0
        assert np.isfinite(stats.final_temperature_k)
        return e / len(at), f, s, eng.get_state()[0]

    for a, b, tol in zip(evaluate(source), evaluate(output), (1e-6, 1e-5, 1e-7, 2e-5)):
        assert np.max(np.abs(a - b)) < tol
