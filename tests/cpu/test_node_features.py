"""Per-atom node features in Python: ``ForceField.features`` on the fake engine, and ``LoupEngine.feature_widths`` /
``evaluate_features`` on a stand-in for the library's two calls (shapes, the caller's row order, refusals)."""
from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from fake_core import SpringEngine

import loupmd
from loupmd import _core
from loupmd.errors import BackendError, InputError, PlanRefused


@pytest.fixture
def force_field(tmp_path):
    checkpoint = tmp_path / "some.model"
    checkpoint.write_bytes(b"never unpickled here")

    def ensure_bundle(model_path, numbers, head=None, charge=None, spin_multiplicity=None, environ=None):
        return model_path.with_name("bundle-" + "-".join(map(str, numbers)) + ".loup")

    return loupmd.load(str(checkpoint), trusted=True, engine_factory=SpringEngine, ensure_bundle=ensure_bundle,
                       probe=lambda path: None)


def _nacl():
    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 1, 1))
    at.positions += np.random.default_rng(4).normal(0.0, 0.05, at.positions.shape)
    return at


def test_force_field_features_shape_and_layers(force_field):
    at = _nacl()
    feats = force_field.features(at)
    assert feats.shape == (len(at), sum(SpringEngine.FEATURE_WIDTHS))
    np.testing.assert_array_equal(feats[:, 0], at.numbers)
    layers = force_field.features(at, per_layer=True)
    assert [a.shape for a in layers] == [(len(at), w) for w in SpringEngine.FEATURE_WIDTHS]
    np.testing.assert_array_equal(np.concatenate(layers, axis=1), feats)
    assert force_field.engine.log.count("evaluate_features") == 2 and not force_field.engine.forces_current


def test_force_field_features_follow_the_atoms(force_field):
    at = _nacl()
    order = np.random.default_rng(1).permutation(len(at))
    feats = force_field.features(at)
    shuffled = force_field.features(at[order])
    np.testing.assert_allclose(shuffled, feats[order])


def test_force_field_features_refuse_an_open_cell(force_field):
    at = _nacl()
    at.pbc = (True, True, False)
    with pytest.raises(PlanRefused, match="periodic in all three directions"):
        force_field.features(at)


class FakeFeatureLib:
    """The two calls as the library has them: widths per layer into the int array, features [n, width] row-major."""

    def __init__(self, widths, n, rc=0):
        self.widths, self.n, self.rc, self.calls = list(widths), n, rc, []
        lib = self

        def feature_width(handle, out, max_layers):
            lib.calls.append(("width", max_layers))
            if lib.rc:
                return -1
            for t in range(min(len(lib.widths), max_layers)):
                out[t] = lib.widths[t]
            return sum(lib.widths)

        def evaluate_features(handle, pos, cell, out):
            lib.calls.append(("features",))
            if lib.rc:
                return lib.rc
            width = sum(lib.widths)
            for i in range(lib.n):
                for j in range(width):
                    out[i * width + j] = 100.0 * i + j + pos[3 * i]
            return 0

        self.loup_feature_width = feature_width
        self.loup_evaluate_features = evaluate_features


class Info:
    def __init__(self, n_layers):
        self.n_layers = n_layers


def _engine(lib, n, n_layers):
    eng = object.__new__(_core.LoupEngine)
    eng._lib, eng._h, eng._n = lib, None, n
    eng.info = lambda: Info(n_layers)
    return eng


def test_loup_engine_features_shapes():
    n, widths = 4, [5, 3]
    lib = FakeFeatureLib(widths, n)
    eng = _engine(lib, n, 2)
    assert eng.feature_widths() == widths
    pos = np.arange(3 * n, dtype=float).reshape(n, 3)
    feats = eng.evaluate_features(pos, np.eye(3) * 10.0)
    assert feats.shape == (n, 8) and feats.dtype == np.float64
    expect = 100.0 * np.arange(n)[:, None] + np.arange(8)[None, :] + pos[:, :1]
    np.testing.assert_array_equal(feats, expect)
    assert lib.loup_evaluate_features.argtypes[-1] is _core._c_double_p    # bound at first use


def test_loup_engine_features_refusals(monkeypatch):
    eng = _engine(FakeFeatureLib([4, 4], 2), 2, 1)            # info's layer count below the library's: 4 != 8
    with pytest.raises(BackendError, match="do not add up"):
        eng.feature_widths()
    with pytest.raises(InputError, match="positions has shape"):
        eng.evaluate_features(np.zeros((3, 3)), np.eye(3))
    monkeypatch.setattr(_core, "last_error", lambda handle=None: "per-atom node features are not built for long-range "
                                                                  "models (MACE-POLAR-1)")
    eng._lib.rc = -1
    with pytest.raises(BackendError, match="long-range"):
        eng.feature_widths()
    with pytest.raises(BackendError, match="long-range"):
        eng.evaluate_features(np.zeros((2, 3)), np.eye(3))
    old = _engine(object(), 2, 2)                                 # a library built before the calls
    with pytest.raises(BackendError, match="no per-atom node features"):
        old.evaluate_features(np.zeros((2, 3)), np.eye(3))


def test_spring_engine_features_mirror_the_engine():
    eng = SpringEngine("b.loup")
    at = _nacl()
    eng.set_system(at.numbers, at.get_masses())
    feats = eng.evaluate_features(at.positions, at.cell.array)
    assert feats.shape == (len(at), sum(eng.feature_widths())) and eng.log == ["evaluate_features"]
