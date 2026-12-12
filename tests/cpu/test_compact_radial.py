"""Algebra and failure modes of the optional first-layer transform."""
import numpy as np
import pytest

from loupmd.export.bundle import read_bundle, write_bundle
from loupmd.export.compact_radial import _controls, compact_radial


def test_controls_cover_interior_curvature_and_physical_slopes():
    # r(1-r) vanishes at both ends yet has a nonzero interior maximum.
    table = np.zeros((1, 2, 1, 4), dtype=np.float32)
    table[..., 1:3] = [1, -1]
    value, slope = _controls(table, np.array([4.0, 7.0]))
    np.testing.assert_allclose(value[:, 0, 0, 0], [0, 1 / 3, 1 / 3, 0])
    np.testing.assert_allclose(slope[:, 0, :, 0], [[4, 7], [0, 0], [-4, -7]])


def _basis_fixture(path, redundant):
    # Independent indicator polynomials for 65 intervals. A repeated column
    # can be folded exactly. A full-rank set must fail the bound.
    meta = {"arch": "generic", "model_class": "ScaleShiftMACE", "S": 1,
            "L0.kind": 4, "L0.first_hidden": 1, "L0.C_msg": 512, "L0.J": 66, "L0.pair_sym": 0}
    table = np.zeros((1, 65, 66, 4), dtype=np.float32)
    table[0, :, :65, 1] = np.eye(65)
    if redundant:
        table[0, :, 5] = table[0, :, 3] * 0.125
    table[0, :, 65, 0] = np.arange(65)
    tensors = {"L0.spline": table, "L0.grid": np.array([[0, 6, 65]], dtype=np.float32)}
    for degree in range(4):
        tensors[f"L0.first_C0_{degree}"] = np.eye(65, dtype=np.float32) * (degree + 1)
    write_bundle(path, meta, tensors)
    return tensors


def test_folds_weights_and_keeps_density_and_source(tmp_path):
    source, output = tmp_path / "source.loup", tmp_path / "small.loup"
    data = _basis_fixture(source, redundant=True)
    before = source.read_bytes()
    assert max(compact_radial(source, output)) < 1e-12
    meta, small = read_bundle(output)
    assert meta["L0.J"] == "65"
    np.testing.assert_array_equal(small["L0.spline"][:, :, -1], data["L0.spline"][:, :, -1])
    for degree in range(4):
        key = f"L0.first_C0_{degree}"
        np.testing.assert_allclose(small["L0.spline"][0, :, :64, 1] @ small[key],
                                   data["L0.spline"][0, :, :65, 1] @ data[key], atol=1e-12)
    for existing in (source, output):
        with pytest.raises(ValueError, match="new output"):
            compact_radial(source, existing)
    assert source.read_bytes() == before


def test_refuses_independent_columns_without_creating_output(tmp_path):
    source, output = tmp_path / "source.loup", tmp_path / "small.loup"
    _basis_fixture(source, redundant=False)
    with pytest.raises(ValueError, match="exceeds"):
        compact_radial(source, output)
    assert not output.exists()
