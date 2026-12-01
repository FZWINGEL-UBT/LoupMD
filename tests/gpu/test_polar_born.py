"""Born effective charges of MACE-POLAR-1 (``LoupEngine.born_charges``, ``loup_born_charges[_tiled]``).

After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 7 (ERSTREAM_IDEAS.md item 3): Z*_{i,ab} = d mu_a /
d r_ib from the model's final charges and atomic dipoles, every dependence differentiated by seeded backward passes.
Checked against MACE's float64 autograd of its own `dipole` (frame "given"), finite differences of the atom-frame
dipole computed from the engine's charges (frame "atom"), the sum rule, image invariance, subsets, and the tiled call
(device and host state) against the whole system. Every test skips when its model file is absent.
"""
from __future__ import annotations

import gc
import os

import numpy as np
import pytest
from ase.build import bulk
from gpu_support import find_model

from loupmd import LoupEngine, ensure_loup_bundle

SKIN = 0.5


@pytest.fixture(autouse=True)
def _restore_env():
    saved = os.environ.get("LOUP_TILE_HOST_STATE")
    yield
    os.environ.pop("LOUP_TILE_HOST_STATE", None)
    if saved is not None:
        os.environ["LOUP_TILE_HOST_STATE"] = saved


def _nacl(rep=2, rattle=0.08):
    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((rep, rep, rep))
    at.positions += np.random.default_rng(3).normal(0.0, rattle, at.positions.shape)
    F = np.eye(3) + np.array([[0.01, 0.004, 0.0], [0.0, -0.006, 0.003], [0.002, 0.0, 0.008]])
    at.set_cell(at.cell.array @ F.T, scale_atoms=True)
    return at


def _engine(model, at):
    bundle = ensure_loup_bundle(find_model(f"MACE-POLAR-1-{model}.model"), [11, 17])
    eng = LoupEngine(bundle)
    eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=SKIN)
    return eng


def _done(eng):
    del eng
    gc.collect()


@pytest.mark.parametrize("model", ["S", "M"])
def test_the_given_frame_is_maces_dipole_derivative(model):
    """Frame "given" against MACE float64 autograd of `dipole` on the CPU (NaCl 64 atoms). Measured on the 5060 Ti
    (1 December 2026): dZ 1.2e-6 e (S), 2.7e-6 e (M), sum rule 4.5e-8."""
    torch = pytest.importorskip("torch")
    calc_mod = pytest.importorskip("mace.calculators")
    at = _nacl()
    path = find_model(f"MACE-POLAR-1-{model}.model")
    calc = calc_mod.MACECalculator(model_paths=path, device="cpu", default_dtype="float64")
    d = calc._atoms_to_batch(at.copy()).to_dict()
    d["positions"].requires_grad_(True)
    out = calc.models[0](d, compute_force=False, compute_stress=False, training=True)
    mu = out["dipole"].reshape(3)
    zm = np.stack([torch.autograd.grad(mu[a], d["positions"], retain_graph=True)[0].numpy() for a in range(3)], 1)
    del calc, d, out
    gc.collect()
    eng = _engine(model, at)
    try:
        z, q, mu_e, dev = eng.born_charges(at.positions, at.cell.array, frame="given")
    finally:
        _done(eng)
    dz = np.abs(z - zm).max()
    print(f"POLAR-1-{model} given: dZ vs MACE f64 {dz:.2e} e, |Z|max {np.abs(z).max():.3f}, sum rule "
          f"{np.abs(dev).max():.2e}, dmu {np.abs(mu_e - mu.detach().numpy()).max():.2e}")
    assert dz < 5e-5
    assert np.abs(dev).max() < 1e-5
    assert np.abs(mu_e - mu.detach().numpy()).max() < 1e-4


def test_a_seeded_pass_beyond_binary16_falls_back_to_fp32_gemms():
    """SrTiO3 3x3x3 (rattled 0.005 A), POLAR-1-S: a seed of the positions drives a backward adjoint beyond the two-half
    GEMMs' binary16 range (single Born charges up to 32 e); the engine drops them and runs every pass again on FP32
    GEMMs. Measured on the 5060 Ti (1 December 2026): dZ 3.8e-4 e against MACE float64, |Z|max 32.2, sum rule
    7e-6."""
    from ase import Atoms

    torch = pytest.importorskip("torch")
    calc_mod = pytest.importorskip("mace.calculators")
    unit = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 cell=np.eye(3) * 3.905, pbc=True)
    at = unit.repeat((3, 3, 3))
    at.positions += np.random.default_rng(1).normal(0.0, 0.005, at.positions.shape)
    path = find_model("MACE-POLAR-1-S.model")
    eng = LoupEngine(ensure_loup_bundle(path, [8, 22, 38]))
    try:
        eng.set_system(at.get_atomic_numbers(), at.get_masses(), skin=SKIN)
        z, _, _, dev = eng.born_charges(at.positions, at.cell.array, frame="given")
    finally:
        _done(eng)
    calc = calc_mod.MACECalculator(model_paths=path, device="cpu", default_dtype="float64")
    d = calc._atoms_to_batch(at.copy()).to_dict()
    d["positions"].requires_grad_(True)
    mu = calc.models[0](d, compute_force=False, compute_stress=False, training=True)["dipole"].reshape(3)
    zm = np.stack([torch.autograd.grad(mu[a], d["positions"], retain_graph=True)[0].numpy() for a in range(3)], 1)
    dz = np.abs(z - zm).max()
    print(f"SrTiO3 POLAR-1-S given: dZ vs MACE f64 {dz:.2e} e, |Z|max {np.abs(zm).max():.1f}, sum rule "
          f"{np.abs(dev).max():.1e}")
    assert dz < 2e-3
    assert np.abs(dev).max() < 1e-4


def _atom_dipole(eng, pos, cell, i, images):
    """mu_i = sum_j q_j (r_j - r_i - images_j) + p_j from the engine's charges at `pos`, with the images of the
    minimum image at the undisplaced positions: in a rock-salt supercell pairs sit at half a cell length, where a
    step of h would flip the nearest image."""
    _, c = eng.charge_gradients(pos, cell, np.zeros((0, len(pos), 4)))
    return c[:, 0] @ (pos - pos[i] - images) + c[:, 1:].sum(0)


def _images(pos, cell, i):
    """The lattice vectors that bring r_j - r_i to its nearest image (as the engine: the rounded fractional
    coordinates, then the nearest of the 27 neighbouring images, for sheared cells)."""
    d = pos - pos[i]
    base = np.round(d @ np.linalg.inv(cell))
    shifts = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], dtype=float)
    cand = d[:, None, :] - (base[:, None, :] + shifts[None]) @ cell
    k = np.argmin((cand ** 2).sum(-1), axis=1)
    return (base + shifts[k]) @ cell


def test_the_atom_frame_is_the_finite_difference_of_the_atoms_own_dipole():
    """Frame "atom" against central differences (h = 0.01 A) of mu_i, two atoms (NaCl 64, POLAR-1-S); the cell is
    neutral, so the frame's own motion adds nothing. Measured on the 5060 Ti (1 December 2026): see the print."""
    at = _nacl()
    eng = _engine("S", at)
    try:
        sel = [0, 5]
        z, q, _, dev = eng.born_charges(at.positions, at.cell.array, atoms=sel, frame="atom")
        assert dev is None
        assert abs(q[:, 0].sum()) < 1e-4
        h, worst = 1e-2, 0.0
        for s, i in enumerate(sel):
            images = _images(at.positions, at.cell.array, i)
            for b in range(3):
                mus = []
                for sg in (1, -1):
                    p = at.positions.copy()
                    p[i, b] += sg * h
                    mus.append(_atom_dipole(eng, p, at.cell.array, i, images))
                worst = max(worst, np.abs((mus[0] - mus[1]) / (2 * h) - z[s, :, b]).max())
    finally:
        _done(eng)
    print(f"atom frame vs FD (h {h}): max dZ {worst:.2e} e, |Z|max {np.abs(z).max():.3f}")
    assert worst < 5e-3


def test_the_atom_frame_ignores_image_choice_and_subsets_are_rows_of_the_whole():
    """Moving an atom by a lattice vector changes "given" by tenths of an e, the atom frame not at all; a subset's
    rows equal the full call's; asr="simple" leaves the sum at Q I."""
    at = _nacl()
    eng = _engine("S", at)
    try:
        cell = at.cell.array
        z, q, _, dev = eng.born_charges(at.positions, cell, frame="atom")
        zg = eng.born_charges(at.positions, cell, frame="given")[0]
        p = at.positions.copy()
        p[7] += cell[0]
        z2 = eng.born_charges(p, cell, frame="atom")[0]
        zg2 = eng.born_charges(p, cell, frame="given")[0]
        zs = eng.born_charges(at.positions, cell, atoms=[3, 7, 40], frame="atom")[0]
        za = eng.born_charges(at.positions, cell, asr="simple", frame="atom")[0]
    finally:
        _done(eng)
    di, dg, dsub = np.abs(z2 - z).max(), np.abs(zg2 - zg).max(), np.abs(zs - z[[3, 7, 40]]).max()
    asr_after = np.abs(za.sum(0) - q[:, 0].sum() * np.eye(3)).max()
    print(f"image shift: atom frame dZ {di:.2e}, given dZ {dg:.2e}; subset dZ {dsub:.2e}; sum rule "
          f"{np.abs(dev).max():.3f} -> {asr_after:.2e} (simple); diag mean Na "
          f"{np.trace(z[at.numbers == 11].mean(0)) / 3:.3f} Cl {np.trace(z[at.numbers == 17].mean(0)) / 3:.3f}")
    assert di < 1e-4
    assert dg > 1e-2
    assert dsub < 1e-5
    assert asr_after < 1e-5


@pytest.mark.parametrize("host_state", ["0", "1"])
def test_tiled_born_charges_give_the_whole_system_result(host_state):
    """NaCl 512 atoms, POLAR-1-S, tiles of 100 receivers, device and host state: four atoms' Z in the atom frame and
    every atom's in the given frame against the whole system."""
    at = _nacl(rep=4, rattle=0.05)
    sel = [0, 1, 200, 511]
    eng = _engine("S", at)
    try:
        z, q, mu, _ = eng.born_charges(at.positions, at.cell.array, atoms=sel, frame="atom")
        zg = eng.born_charges(at.positions, at.cell.array, frame="given")[0]
    finally:
        _done(eng)
    os.environ["LOUP_TILE_HOST_STATE"] = host_state
    eng = LoupEngine(ensure_loup_bundle(find_model("MACE-POLAR-1-S.model"), [11, 17]))
    try:
        zt, qt, mut, _ = eng.born_charges(at.positions, at.cell.array, at.numbers, receivers=100, skin=SKIN, atoms=sel,
                                       frame="atom")
        zgt = eng.born_charges(at.positions, at.cell.array, at.numbers, receivers=100, skin=SKIN, frame="given")[0]
    finally:
        _done(eng)
    dz, dzg, dq = np.abs(zt - z).max(), np.abs(zgt - zg).max(), np.abs(qt - q).max()
    print(f"tiled host state {host_state}: atom dZ {dz:.2e}, given dZ {dzg:.2e}, dq {dq:.2e}, "
          f"dmu {np.abs(mut - mu).max():.2e}")
    assert dz < 1e-4
    assert dzg < 1e-4
    assert dq < 1e-5


def test_sublattice_sums_of_the_given_frame_are_the_zone_centre_charges():
    """Perfect rock salt (primitive cell repeated 3x and 4x), POLAR-1-M: each sublattice's summed Z per cell is the
    zone-centre Born charge, the same at both sizes and isotropic, the two summing to zero. Measured on the 5060 Ti
    (1 December 2026): Na +0.770, Cl -0.770 at 3^3, 4^3 and 5^3 (q 0.753)."""
    unit = bulk("NaCl", "rocksalt", a=5.64)
    per_size = []
    for rep in (3, 4):
        at = unit.repeat((rep, rep, rep))
        eng = _engine("M", at)
        try:
            z, q, _, dev = eng.born_charges(at.positions, at.cell.array)
        finally:
            _done(eng)
        site = np.arange(len(at)) % 2
        per_size.append(np.array([z[site == s].sum(0) / rep ** 3 for s in range(2)]))
        assert np.abs(dev).max() < 1e-5
    a, b = per_size
    print(f"zone-centre Z (M): Na {np.diag(a[0]).round(4)}, Cl {np.diag(a[1]).round(4)}; 3^3 vs 4^3 "
          f"{np.abs(a - b).max():.1e}")
    assert np.abs(a - b).max() < 1e-4
    assert np.abs(a[0] - a[0][0, 0] * np.eye(3)).max() < 1e-4
    assert abs(a[0][0, 0] + a[1][0, 0]) < 1e-4
