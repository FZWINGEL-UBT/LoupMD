"""Per-atom node features (``loup_feature_width`` / ``loup_evaluate_features``; ``LoupEngine.feature_widths`` /
``evaluate_features``; ``ForceField.features``): every layer's invariant (l = 0) node features of a generic MACE
model, against mace-torch's ``MACECalculator.get_descriptors(atoms, invariants_only=True)`` in float64 on the CPU,
their invariances, the self-images of a small cell, the refusals, and the force pass and the MD after the call.
Every test creates an engine and skips when its model file is absent."""
from __future__ import annotations

import numpy as np
import pytest
from gpu_support import find_model, maxwell_velocities, srtio3, unfolded

import loupmd
from loupmd import BackendError, LoupEngine, ensure_loup_bundle


def _oxide(seed=7):
    """SrTiO3 2x2x2, rattled and strained (triclinic)."""
    at = srtio3(2)
    at.positions += np.random.default_rng(seed).normal(0.0, 0.06, at.positions.shape)
    strain = np.array([[1.02, 0.01, 0.0], [0.0, 0.985, 0.015], [0.005, 0.0, 1.01]])
    at.set_cell(at.cell.array @ strain, scale_atoms=True)
    return at


def _ethanol(box=24.0):
    """A molecule in a periodic box wider than the cutoff on every side: the reference is MACE with pbc=False."""
    from ase.build import molecule

    at = molecule("CH3CH2OH")
    at.positions += np.random.default_rng(3).normal(0.0, 0.03, at.positions.shape)
    at.set_cell([box, box, box])
    at.center()
    at.pbc = True
    return at


def _nacl():
    from ase.build import bulk

    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 2, 2))
    at.positions += np.random.default_rng(21).normal(0.0, 0.05, at.positions.shape)
    return at


def _engine(model, atoms, head=None):
    path = find_model(model)
    eng = LoupEngine(ensure_loup_bundle(path, sorted(set(atoms.get_atomic_numbers().tolist())), head=head))
    eng.set_system(atoms.get_atomic_numbers(), atoms.get_masses())
    return eng, path


def _descriptors(path, atoms, head=None, periodic=True):
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=path, device="cpu", default_dtype="float64", **({"head": head} if head else {}))
    ref = atoms.copy()
    if not periodic:
        ref.pbc = False
    return np.asarray(calc.get_descriptors(ref, invariants_only=True), dtype=float), int(calc.models[0].num_interactions)


def _layer_dev(a, b, widths):
    """Per layer: (max |a - b| / max |b|, rms(a - b) / rms(b))."""
    out, o = [], 0
    for w in widths:
        d, r = a[:, o:o + w] - b[:, o:o + w], b[:, o:o + w]
        out.append((float(np.abs(d).max() / np.abs(r).max()), float(np.sqrt((d ** 2).mean() / (r ** 2).mean()))))
        o += w
    return out


# (model, head, structure, periodic reference): the layer kinds 4 (MH-1), 2 / 3 (OMAT-0), 1 / 1 with species
# self-connections (MPtrj 2022.9: its terminal layer runs the compact fused product + readout kernel, so the features
# recompute that layer with the dense projections and product) and 0 / 1 (OFF24, a molecule)
CASES = [
    ("mace-omat-0-medium.model", None, _oxide, True),
    ("mace-mh-1.model", "omat_pbe", _oxide, True),
    ("MACE_MPtrj_2022.9.model", None, _oxide, True),
    ("MACE-OFF24_medium.model", None, _ethanol, False),
]
IDS = ["omat0-medium", "mh1", "mptrj", "off24-medium-ethanol"]


@pytest.mark.parametrize("model,head,structure,periodic", CASES, ids=IDS)
def test_features_match_maces_descriptors(model, head, structure, periodic):
    """Engine float32 against MACE float64. Measured on SrTiO3 40 / 320 atoms, NaCl 64, water 648 and ethanol
    (1 December 2026): max |dev| / max |ref| per layer 3e-7 to 1.8e-5 (MH-1's second layer the largest, 3 to 5 times
    MACE float32's own; the others at MACE float32's), rms 1e-7 to 3e-6, alike for every engine switch."""
    at = structure()
    eng, path = _engine(model, at, head)
    widths = eng.feature_widths()
    feats = eng.evaluate_features(at.positions, at.cell.array)
    ref, n_layers = _descriptors(path, at, head, periodic)
    assert len(widths) == n_layers and feats.shape == ref.shape == (len(at), sum(widths))
    for t, (worst, rms) in enumerate(_layer_dev(feats, ref, widths)):
        print(f"{model} layer {t} ({widths[t]} features): max dev / max ref {worst:.2e}, rms {rms:.2e}")
        assert worst <= 5e-5 and rms <= 1e-5, (t, worst, rms)


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def test_features_are_invariant_and_follow_the_atoms_order(sto_engine):
    """A rotated cell (positions and cell vectors), a translated and wrapped one, and a permutation of the atoms
    give the same features, rows permuted with the atoms: float32 rounding of another order of operations."""
    eng = sto_engine
    at = _oxide()
    eng.set_system(at.get_atomic_numbers(), at.get_masses())
    base = eng.evaluate_features(at.positions, at.cell.array)
    scale = np.abs(base).max()
    rot = _rotation(11)
    rotated = eng.evaluate_features(at.positions @ rot.T, at.cell.array @ rot.T)
    moved = at.copy()
    moved.positions += np.array([1.7, -2.3, 0.9])
    moved.wrap()
    translated = eng.evaluate_features(moved.positions, moved.cell.array)
    order = np.random.default_rng(5).permutation(len(at))
    shuffled = at[order]
    eng.set_system(shuffled.get_atomic_numbers(), shuffled.get_masses())
    permuted = eng.evaluate_features(shuffled.positions, shuffled.cell.array)
    for name, f in (("rotated", rotated), ("translated", translated), ("permuted", permuted[np.argsort(order)])):
        dev = np.abs(f - base).max() / scale
        print(f"{name}: max dev / max {dev:.1e}")
        assert dev <= 5e-6, (name, dev)


def test_small_cell_self_images_give_the_features_of_its_supercell(sto_engine):
    """A 5-atom SrTiO3 cell (3.9 A, under the cutoff: every atom sees images of itself) and its 2x2x2 supercell:
    each copy of an atom has that atom's features."""
    eng = sto_engine
    cell = srtio3(1)
    cell.positions += np.random.default_rng(2).normal(0.0, 0.05, cell.positions.shape)
    eng.set_system(cell.get_atomic_numbers(), cell.get_masses())
    small = eng.evaluate_features(cell.positions, cell.cell.array)
    big = cell.repeat((2, 2, 2))
    eng.set_system(big.get_atomic_numbers(), big.get_masses())
    feats = eng.evaluate_features(big.positions, big.cell.array)
    dev = np.abs(feats - np.tile(small, (8, 1))).max() / np.abs(small).max()
    print(f"5-atom cell against its 2x2x2 supercell: max dev / max {dev:.1e}")
    assert dev <= 5e-6


def test_molecule_features_do_not_depend_on_the_box():
    at = _ethanol(24.0)
    eng, _ = _engine("MACE-OFF24_medium.model", at)
    a = eng.evaluate_features(at.positions, at.cell.array)
    wide = _ethanol(36.0)
    b = eng.evaluate_features(wide.positions, wide.cell.array)
    assert np.abs(a - b).max() <= 5e-6 * np.abs(a).max()


def test_features_do_not_depend_on_the_fold(sto_bundle):
    """The fold (default) and LOUP_CHAIN_FOLD=0, whose layer outputs the plain path forms."""
    at = _oxide()
    eng = LoupEngine(sto_bundle)
    eng.set_system(at.get_atomic_numbers(), at.get_masses())
    folded = eng.evaluate_features(at.positions, at.cell.array)
    del eng
    with unfolded():
        plain = LoupEngine(sto_bundle)
    plain.set_system(at.get_atomic_numbers(), at.get_masses())
    unfolded_f = plain.evaluate_features(at.positions, at.cell.array)
    assert np.abs(folded - unfolded_f).max() <= 1e-5 * np.abs(folded).max()


def test_features_leave_evaluate_and_md_correct(sto_engine, capfd, monkeypatch):
    """The plain call before and after the features call agree; a run after it starts with a force pass of its own
    (the features' energy-only pass left the device forces stale)."""
    monkeypatch.setenv("LOUP_DEBUG_GRAPHS", "1")
    eng = sto_engine
    at = _oxide()
    eng.set_system(at.get_atomic_numbers(), at.get_masses())
    e0, f0, s0 = eng.evaluate(at.positions, at.cell.array)
    _, f_rep, _ = eng.evaluate(at.positions, at.cell.array)
    feats = eng.evaluate_features(at.positions, at.cell.array)
    e1, f1, s1 = eng.evaluate(at.positions, at.cell.array)
    assert np.isfinite(feats).all()
    assert abs(e1 - e0) <= 1e-6 * abs(e0)
    assert np.abs(f1 - f0).max() <= max(4.0 * np.abs(f_rep - f0).max(), 4e-7 * np.abs(f0).max())
    eng.set_state(at.positions, maxwell_velocities(at, 300.0, 3), at.cell.array)
    eng.evaluate_features(at.positions, at.cell.array)
    capfd.readouterr()
    st = eng.run_nve(5, 1.0)
    assert capfd.readouterr().err.count("loupmd: initial force pass") == 1
    assert np.isfinite(st.final_temperature_k)


def test_force_field_features(model_path):
    ff = loupmd.load(model_path, trusted=True)
    at = _oxide()
    feats = ff.features(at)
    layers = ff.features(at, per_layer=True)
    assert feats.shape[0] == len(at) and len(layers) == ff.engine.info().n_layers
    assert np.array_equal(np.concatenate(layers, axis=1), feats)


def test_features_are_refused_for_long_range_models():
    at = _nacl()
    eng, _ = _engine("MACE-POLAR-1-S.model", at)
    for call in (eng.feature_widths, lambda: eng.evaluate_features(at.positions, at.cell.array)):
        with pytest.raises(BackendError, match="not built for long-range models"):
            call()


def test_features_are_refused_without_a_whole_system(sto_bundle):
    at = srtio3(3)
    eng = LoupEngine(sto_bundle)
    with pytest.raises(BackendError, match="no system is set"):
        eng.evaluate_features(np.zeros((0, 3)), np.eye(3))
    eng.evaluate_tiled(at.get_atomic_numbers(), at.positions, at.cell.array, receivers=64)
    with pytest.raises(BackendError, match="open domain"):    # the handle holds the last tile's domain
        eng.evaluate_features(np.zeros((0, 3)), np.eye(3))
    eng.set_system(at.get_atomic_numbers(), at.get_masses())
    assert eng.evaluate_features(at.positions, at.cell.array).shape == (len(at), sum(eng.feature_widths()))
