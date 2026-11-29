"""Close-contact frames and per-pair ZBL radii of ``loupgym distill`` (``loupgym.distill.contacts`` and the options
that carry them into the student and the trainer). The teacher is a soft pair potential; torch-only parts skip
without torch."""
from __future__ import annotations

import dataclasses
import json
import math
import sys
import types

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list

from loupgym.distill import contacts as C
from loupmd.errors import InputError


# ------------------------------------------------------------------------------------------------- fixtures
class _PairEngine:
    """E = 1/2 sum_ij phi(d_ij) over ordered pairs within 3 A, phi = amp exp(-2 d) / d; per-atom energies."""

    def __init__(self, atoms, amp):
        self.at = atoms.copy()
        self.amp = float(amp)

    def _eval(self, pos, cell):
        a = self.at
        a.positions = np.asarray(pos, dtype=np.float64)
        a.cell = np.asarray(cell, dtype=np.float64)
        i, j, d, D = neighbor_list("ijdD", a, 3.0)
        phi = self.amp * np.exp(-2.0 * d) / d
        dphi = self.amp * (-2.0 * np.exp(-2.0 * d) / d - np.exp(-2.0 * d) / d ** 2)
        ei = 0.5 * np.bincount(i, weights=phi, minlength=len(a))
        f = np.zeros((len(a), 3))
        np.add.at(f, i, (dphi / d)[:, None] * D)
        return float(ei.sum()), f, np.eye(3) * 1e-3, ei

    def evaluate_per_atom(self, pos, cell, compute_stress=True):
        return self._eval(pos, cell)

    def evaluate(self, pos, cell, compute_stress=True):
        return self._eval(pos, cell)[:3]


class _PairTeacher:
    r_max_A = 3.0
    long_range = False

    def __init__(self, amp=1.0):
        self.amp = amp
        self.engine = None
        self._system = None

    def engine_for(self, atoms, skin=0.5):
        return _PairEngine(atoms, self.amp)


def _rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def _water_box(seed=0, n=3, a=3.2):
    """n^3 rigid waters, random orientations, on a grid of spacing a (periodic), with mol_id."""
    rng = np.random.default_rng(seed)
    w = molecule("H2O")
    rel = w.positions - w.positions[0]
    pos, num, mid = [], [], []
    k = 0
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                c = a * (np.array([ix, iy, iz]) + 0.5) + rng.normal(0.0, 0.05, 3)
                pos.extend(c + rel @ _rot(rng).T)
                num.extend(w.numbers)
                mid.extend([k] * len(w))
                k += 1
    at = Atoms(numbers=num, positions=pos, cell=[n * a] * 3, pbc=True)
    at.arrays["mol_id"] = np.asarray(mid, dtype=np.int64)
    return at


def _waters(n_frames=3):
    return [_water_box(seed=s) for s in range(n_frames)]


def _labelled(frames, amp=1.0):
    from loupgym.data import label_frames_with_teacher

    return label_frames_with_teacher(frames, _PairTeacher(amp), per_atom=True, weight=1.0)


def _mic_d(at, a, b):
    return float(np.linalg.norm(C._mic(at, at.positions[b] - at.positions[a])))


# ------------------------------------------------------------------------------------------------- kinds
def test_default_kinds_follow_the_closest_pairs_of_the_data():
    frames = _waters()
    mins = C.data_minima(frames)
    kinds = C.default_contact_kinds(frames)
    assert {k.name for k in kinds} == {"inter:H-H", "inter:H-O", "inter:O-O", "bond:H-O", "angle:H-H"}
    lo_frac = {"inter:H-H": 0.45, "inter:H-O": 0.45, "inter:O-O": 0.76, "bond:H-O": 0.82, "angle:H-H": 0.78}
    for k in kinds:
        hi = 1.02 * mins[(k.mode, k.za, k.zb)]
        assert k.hi == pytest.approx(hi, abs=1e-4)
        assert k.lo == pytest.approx(lo_frac[k.name] * hi, abs=1e-4)
        assert k.za <= k.zb
    # intermolecular kinds share 3/4 of the sites (pairs with H twice the O-O share), bonds and angles 1/4 (2:3)
    w = {k.name: k.weight for k in kinds}
    assert w == pytest.approx({"inter:H-H": 0.3, "inter:H-O": 0.3, "inter:O-O": 0.15, "bond:H-O": 0.1,
                               "angle:H-H": 0.15})
    assert C.contact_floors(kinds) == pytest.approx(
        {(k.za, k.zb): 0.92 * k.lo for k in kinds if k.mode == "inter"})


def test_a_system_without_molecules_gets_intermolecular_kinds_only():
    ar = bulk("Ar", "fcc", a=5.26, cubic=True).repeat(2)
    kinds = C.default_contact_kinds([ar])
    assert [(k.name, k.weight) for k in kinds] == [("inter:Ar-Ar", 1.0)]
    nn = 5.26 / math.sqrt(2.0)
    assert kinds[0].hi == pytest.approx(1.02 * nn, abs=1e-3)
    out, rep = C.make_contact_frames([ar], _PairTeacher(), 3, kinds=kinds, sites_per_frame=2, site_sep=3.0, seed=4)
    assert len(out) == 3 and rep["frames"] == 3
    for f in out:
        for s in json.loads(f.info["contact_sites"]):
            assert s["kind"] == "inter:Ar-Ar"
            assert kinds[0].lo - 1e-9 <= _mic_d(f, *s["atoms"]) <= kinds[0].hi + 1e-9


def test_contact_ranges_parse_and_apply():
    r = C.parse_contact_ranges(["inter:O-O=1.8:2.4", "H-O=0.7:1.45,angle:1-1=1.0:1.3"])
    assert r == {"inter:O-O": (1.8, 2.4), "inter:H-O": (0.7, 1.45), "angle:H-H": (1.0, 1.3)}
    assert C.parse_contact_ranges("bond:O-H=0.75:0.9") == {"bond:H-O": (0.75, 0.9)}
    assert C.parse_contact_ranges({"O-O": (1.9, 2.3)}) == {"inter:O-O": (1.9, 2.3)}
    assert C.parse_contact_ranges(None) == {} and C.parse_contact_ranges([]) == {}
    for bad in ("O-O=2.4:1.8", "O-O=0:1", "twist:O-O=1:2", "O-O=1.5", "Xx-O=1:2", "O-O=a:b", "O=1:2"):
        with pytest.raises(InputError):
            C.parse_contact_ranges([bad])

    kinds = C.default_contact_kinds(_waters(1))
    got = {k.name: k for k in C.apply_contact_ranges(kinds, r)}
    assert (got["inter:O-O"].lo, got["inter:O-O"].hi) == (1.8, 2.4)
    assert (got["angle:H-H"].lo, got["angle:H-H"].hi) == (1.0, 1.3)
    k0 = {k.name: k for k in kinds}
    assert got["bond:H-O"] == k0["bond:H-O"] and got["inter:H-O"].weight == k0["inter:H-O"].weight
    with pytest.raises(InputError, match="no pair in the training data"):
        C.apply_contact_ranges(kinds, {"inter:C-O": (1.0, 2.0)})


# ------------------------------------------------------------------------------------------------- ZBL radii
def test_zbl_radii_parse():
    els = (1, 8)
    for spec in (None, "covalent", "default", "", " Covalent "):
        assert C.parse_zbl_radii(spec, els) is None
    assert C.parse_zbl_radii("data", els) == "data"
    assert C.parse_zbl_radii("H-H=1.1,O-H=0.8,8-8=2.0", els) == {(1, 1): 1.1, (1, 8): 0.8, (8, 8): 2.0}
    assert C.parse_zbl_radii({"O-H": 0.8}, els) == {(1, 8): 0.8}
    assert C.parse_zbl_radii({(8, 1): 0.8}, els) == {(1, 8): 0.8}
    for bad in ("C-H=1.0", "O-H=-1", "O-H=0", "O-H=nan", "O-H", "O-H=x", "O=1"):
        with pytest.raises(InputError):
            C.parse_zbl_radii(bad, els)
    with pytest.raises(InputError):
        C.parse_zbl_radii(1.0, els)


def test_zbl_radii_from_data_stay_below_the_closest_pairs():
    frames = _waters()
    mins = C.data_minima(frames)
    rs = C.zbl_radii_from_data(frames, (1, 8))
    assert set(rs) == {(1, 1), (1, 8), (8, 8)}
    for (za, zb), r in rs.items():
        default = 0.65 * (covalent_radii[za] + covalent_radii[zb])
        assert r == pytest.approx(round(max(0.85 * mins[("any", za, zb)], default), 4))
        assert default - 1e-9 <= r < mins[("any", za, zb)]
    # elements outside the list are left out
    assert set(C.zbl_radii_from_data(frames, (8,))) == {(8, 8)}


# ------------------------------------------------------------------------------------------------- frames
def test_contact_frames_are_labelled_tagged_and_in_range():
    bases = _waters()
    before = [b.positions.copy() for b in bases]
    kinds = C.default_contact_kinds(bases)
    by_name = {k.name: k for k in kinds}
    floors = C.contact_floors(kinds)
    out, rep = C.make_contact_frames(bases, _PairTeacher(), 8, kinds=kinds, sites_per_frame=3, site_sep=3.0,
                                     seed=1, tag="train")
    assert len(out) == 8 and rep["frames"] == 8 and rep["requested"] == 8
    assert rep["rejected"] == {"teacher_hole": 0, "force": 0, "no_site": 0}
    assert sum(v["n"] for v in rep["sites"].values()) == sum(len(json.loads(f.info["contact_sites"])) for f in out)
    for b, p in zip(bases, before):
        np.testing.assert_array_equal(b.positions, p)          # the bases are not moved
    teacher = _PairTeacher()
    for n, f in enumerate(out):
        assert f.info["regime"] == C.REGIME == "close"
        assert f.info["frame_id"] == f"train-close-{n:04d}"
        base = bases[int(f.info["contact_base"])]
        np.testing.assert_array_equal(f.arrays["mol_id"], base.arrays["mol_id"])
        np.testing.assert_array_equal(f.numbers, base.numbers)
        assert f.arrays["REF_forces"].shape == (len(f), 3) and "REF_ei" in f.arrays
        assert np.asarray(f.info["REF_stress"]).shape == (3, 3)
        e_f = teacher.engine_for(f).evaluate(f.positions, f.cell.array)[0]
        e_b = teacher.engine_for(base).evaluate(base.positions, base.cell.array)[0]
        assert f.info["REF_energy"] == pytest.approx(e_f)
        assert f.info["contact_dE"] == pytest.approx(e_f - e_b)
        sites = json.loads(f.info["contact_sites"])
        assert 1 <= len(sites) <= 3
        site_pairs = set()
        mid = f.arrays["mol_id"]
        for s in sites:
            a, b = s["atoms"]
            k = by_name[s["kind"]]
            d = _mic_d(f, a, b)
            assert d == pytest.approx(s["d"], abs=1e-4)
            assert k.lo - 1e-9 <= d <= k.hi + 1e-9
            assert sorted((int(f.numbers[a]), int(f.numbers[b]))) == [k.za, k.zb]
            assert (mid[a] != mid[b]) == (k.mode == "inter")
            site_pairs.add(frozenset((a, b)))
        # no other intermolecular pair ends below its floor
        i, j, d = neighbor_list("ijd", f, 3.0)
        for ii, jj, dd in zip(i, j, d):
            if ii < jj and mid[ii] != mid[jj] and frozenset((int(ii), int(jj))) not in site_pairs:
                assert dd >= C._floor(floors, f.numbers[ii], f.numbers[jj]) - 1e-9


def test_contact_frames_follow_the_seed():
    bases = _waters(2)
    kinds = C.default_contact_kinds(bases)
    kw = dict(kinds=kinds, sites_per_frame=2, site_sep=3.0)
    a, _ = C.make_contact_frames(bases, _PairTeacher(), 4, seed=7, **kw)
    b, _ = C.make_contact_frames(bases, _PairTeacher(), 4, seed=7, **kw)
    c, _ = C.make_contact_frames(bases, _PairTeacher(), 4, seed=8, **kw)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.positions, y.positions)
        assert x.info["contact_sites"] == y.info["contact_sites"]
    assert any(not np.array_equal(x.positions, z.positions) for x, z in zip(a, c))


def test_teacher_holes_and_large_forces_are_rejected():
    bases = _waters(2)
    kinds = C.default_contact_kinds(bases)
    kw = dict(kinds=kinds, sites_per_frame=3, site_sep=3.0, seed=3, max_tries=6)
    out, rep = C.make_contact_frames(bases, _PairTeacher(amp=-50.0), 4, **kw)    # contacts fall into a well
    assert out == [] and rep["frames"] == 0
    assert rep["rejected"]["teacher_hole"] >= 1
    assert sum(rep["rejected"].values()) == 6 and rep["rejected"]["force"] == 0
    out, rep = C.make_contact_frames(bases, _PairTeacher(), 4, f_max=1e-6, **kw)
    assert out == [] and rep["rejected"]["force"] >= 1 and rep["rejected"]["teacher_hole"] == 0
    # a hole threshold the frames pass
    out, rep = C.make_contact_frames(bases, _PairTeacher(amp=-50.0), 2, e_hole=-1e9, **{**kw, "max_tries": 40})
    assert len(out) == 2 and all(f.info["contact_dE"] < 0 for f in out)


def test_contact_frames_refuse_bad_input():
    bases = _waters(1)
    kinds = C.default_contact_kinds(bases)
    assert C.make_contact_frames(bases, _PairTeacher(), 0, kinds=kinds) == ([], {"frames": 0})
    with pytest.raises(InputError):
        C.make_contact_frames([], _PairTeacher(), 2, kinds=kinds)
    with pytest.raises(InputError):
        C.make_contact_frames(bases, _PairTeacher(), 2, kinds=[])
    with pytest.raises(InputError):
        C.make_contact_frames(bases, _PairTeacher(), 2, kinds=kinds, sites_per_frame=0)
    with pytest.raises(InputError):
        C.make_contact_frames(bases, _PairTeacher(), 2, kinds=[dataclasses.replace(k, weight=0.0) for k in kinds])


# ------------------------------------------------------------------------------------------------- command line
def _distill_argv(*extra):
    return ["distill", "--teacher", "t.model", "--trusted", "--md-data", "w.xyz", "-o", "out", *extra]


def test_cli_short_range_flags_default_to_the_old_behaviour():
    from loupgym.cli import build_parser

    a = build_parser().parse_args(_distill_argv())
    assert (a.contact_frames, a.contact_weight, a.contact_sites, a.contact_range, a.zbl_switch, a.zbl_radii) == \
        (0, 0.03, 3, None, 10.0, "covalent")
    a = build_parser().parse_args(_distill_argv(
        "--contact-frames", "240", "--contact-weight", "0.05", "--contact-sites", "2",
        "--contact-range", "inter:O-O=1.8:2.4", "--contact-range", "H-O=0.7:1.45",
        "--zbl-switch", "2", "--zbl-radii", "H-H=1.1,O-H=0.8,O-O=2.0"))
    assert (a.contact_frames, a.contact_weight, a.contact_sites, a.zbl_switch) == (240, 0.05, 2, 2.0)
    assert a.contact_range == ["inter:O-O=1.8:2.4", "H-O=0.7:1.45"]
    assert a.zbl_radii == "H-H=1.1,O-H=0.8,O-O=2.0"


def test_cli_passes_the_short_range_options_to_auto_distill(monkeypatch):
    from loupgym.cli import build_parser
    from loupgym.cli import distill as cli_distill

    seen = {}

    def fake_auto_distill(**kw):
        seen.update(kw)
        return types.SimpleNamespace(gate_passed=True, md_parity_passed=True)

    fake = types.ModuleType("loupgym.distill.auto")
    fake.auto_distill = fake_auto_distill
    monkeypatch.setitem(sys.modules, "loupgym.distill.auto", fake)
    args = build_parser().parse_args(_distill_argv(
        "--contact-frames", "12", "--contact-range", "inter:O-O=1.8:2.4", "--zbl-switch", "2", "--zbl-radii", "data"))
    assert cli_distill.run(args) == 0
    assert (seen["contact_frames"], seen["contact_weight"], seen["contact_sites"]) == (12, 0.03, 3)
    assert seen["contact_ranges"] == ["inter:O-O=1.8:2.4"]
    assert (seen["zbl_switch_ev"], seen["zbl_radii"]) == (2.0, "data")
    seen.clear()
    assert cli_distill.run(build_parser().parse_args(_distill_argv())) == 0
    assert (seen["contact_frames"], seen["contact_ranges"], seen["zbl_switch_ev"], seen["zbl_radii"]) == \
        (0, None, 10.0, "covalent")


# ------------------------------------------------------------------------------------------------- student, trainer
def _torch(monkeypatch):
    # e3nn loads its constants with torch.load at import: torch >= 2.6 needs this, as loupmd._probe sets it
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    torch = pytest.importorskip("torch")
    pytest.importorskip("e3nn")
    return torch


def test_student_zbl_radii_default_and_per_pair(monkeypatch):
    _torch(monkeypatch)
    from loupgym.distill.fast_lrsk import FastLRSKStudent, default_zbl_radii

    rc = np.array([covalent_radii[1], covalent_radii[8]])
    np.testing.assert_allclose(default_zbl_radii([1, 8]), 0.65 * (rc[:, None] + rc[None, :]))
    m = FastLRSKStudent([1, 8])
    np.testing.assert_allclose(m.rs_pair.detach().cpu().numpy().reshape(2, 2), default_zbl_radii([1, 8]))
    assert m.z_c == 10.0
    m = FastLRSKStudent([1, 8], z_c=2.0, rs_pair={(8, 1): 0.8, (1, 1): 1.1})
    rs = m.rs_pair.detach().cpu().double().numpy().reshape(2, 2)
    np.testing.assert_allclose(rs, [[1.1, 0.8], [0.8, default_zbl_radii([8])[0, 0]]], rtol=1e-6)
    assert m.z_c == 2.0
    for bad in ({(1, 6): 1.0}, {(1, 1): 0.0}, {(1, 8): float("nan")}):
        with pytest.raises(ValueError):
            FastLRSKStudent([1, 8], rs_pair=bad)


def test_student_spec_carries_zbl_radii_and_switch(monkeypatch):
    _torch(monkeypatch)
    from loupgym.distill.analyze import StudentSpec, analyze_system, build_student_from_spec, propose_candidates

    frames = _labelled(_waters(2))
    profile = analyze_system(frames, elements=(1, 8))
    cands = propose_candidates(profile, speed_preset="fast50")
    assert cands and all(c.rs_pair is None and c.z_c == 10.0 for c in cands)   # defaults unchanged
    assert StudentSpec.__dataclass_fields__["rs_pair"].default is None
    spec = dataclasses.replace(cands[-1], z_c=2.0, rs_pair=((1, 1, 1.1), (1, 8, 0.8), (8, 8, 2.0)))
    m = build_student_from_spec(spec, profile)
    np.testing.assert_allclose(m.rs_pair.detach().cpu().double().numpy(), [1.1, 0.8, 0.8, 2.0], rtol=1e-6)
    assert m.z_c == 2.0


def test_training_items_put_contact_frames_after_the_training_frames(monkeypatch):
    _torch(monkeypatch)
    from loupgym.distill.cuda_trainer import assemble_training_items

    train = _labelled(_waters(2))
    kinds = C.default_contact_kinds(train)
    contacts, _ = C.make_contact_frames(train, _PairTeacher(), 3, kinds=kinds, site_sep=3.0, seed=2)
    e0 = {1: 0.0, 8: 0.0}
    items, n_base, has_stress = assemble_training_items(train, None, 0.03, (1, 8), 3.0, e0)
    assert (len(items), n_base, has_stress) == (2, 2, True)
    items, n_base, has_stress = assemble_training_items(train, contacts, 0.05, (1, 8), 3.0, e0)
    assert (len(items), n_base, has_stress) == (5, 2, True)
    assert [it.weight for it in items] == pytest.approx([1.0, 1.0, 0.05, 0.05, 0.05])
    assert float(items[2].energy[0]) == pytest.approx(contacts[0].info["REF_energy"])
    for w in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            assemble_training_items(train, contacts, w, (1, 8), 3.0, e0)
    no_ei = [f.copy() for f in contacts]
    for f in no_ei:
        del f.arrays["REF_ei"]
    with pytest.raises(ValueError, match="REF_ei"):
        assemble_training_items(train, no_ei, 0.03, (1, 8), 3.0, e0)


def test_molecular_loss_scales_ignore_the_contact_frames(monkeypatch):
    torch = _torch(monkeypatch)
    from loupgym.distill.cuda_trainer import _build_mol_geom_list

    train = _labelled(_waters(2))
    contacts, _ = C.make_contact_frames(train, _PairTeacher(), 2, kinds=C.default_contact_kinds(train),
                                        site_sep=3.0, seed=5)
    rng = np.random.default_rng(0)
    for f in contacts:
        f.arrays["REF_forces"] = f.arrays["REF_forces"] + rng.normal(0.0, 30.0, f.arrays["REF_forces"].shape)
    dev = torch.device("cpu")
    geom0, net0, tq0 = _build_mol_geom_list(train, dev)
    geom1, net1, tq1 = _build_mol_geom_list(list(train) + contacts, dev, n_scale=len(train))
    geom2, net2, tq2 = _build_mol_geom_list(list(train) + contacts, dev)
    assert len(geom1) == 4 and all(g is not None for g in geom1)
    assert (net1, tq1) == pytest.approx((net0, tq0))
    assert net2 != pytest.approx(net0, rel=0.5)          # counted, the noisy contact forces would move it


def test_auto_distill_short_range_plumbing(monkeypatch, tmp_path):
    _torch(monkeypatch)
    A = pytest.importorskip("loupgym.distill.auto")
    import loupmd.forcefield as lff

    calls = {"train": [], "cands": [], "built": [], "ckpt": []}
    monkeypatch.setattr(A.models, "trusted_checkpoint", lambda name, **k: (str(name), "0" * 64, None))
    monkeypatch.setattr(lff, "ForceField", lambda *a, **k: _PairTeacher())

    def feasible(raw, *a, **k):
        calls["cands"].append(list(raw))
        return [(raw[0], 0.1)]

    def build(spec, profile):
        calls["built"].append(spec)
        return types.SimpleNamespace(energy_scale=1.0)

    def train(model, train_frames, val_frames, zs, **kw):
        calls["train"].append(kw)
        return {"best_val_f_mev": 1.0, "train_s": 0.0}

    monkeypatch.setattr(A, "select_speed_feasible_candidates", feasible)
    monkeypatch.setattr(A, "build_student_from_spec", build)
    monkeypatch.setattr(A, "train_student_cuda", train)
    monkeypatch.setattr(A, "build_graph_items", lambda frames, *a, **k: (list(frames), None, False))
    monkeypatch.setattr(A, "eval_model_splits", lambda *a, **k: {"f_mev": 1.0, "e_mev": 0.1})
    monkeypatch.setattr(A, "save_student_checkpoint", lambda m, p, extra_args=None: calls["ckpt"].append(extra_args))
    monkeypatch.setattr(A, "export_ilmlip_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(A, "_verify_bundle_gate_and_md", lambda *a, **k: (True, True, 0.1, {}))
    frames = _waters(12)
    kw = dict(teacher="t.model", trusted=True, md_data=frames, budget="quick", epochs=3, verbose=False)

    res = A.auto_distill(output=tmp_path / "plain", **kw)
    assert all(c.z_c == 10.0 and c.rs_pair is None for c in calls["cands"][-1])
    assert calls["built"][-1].z_c == 10.0 and calls["built"][-1].rs_pair is None
    assert calls["train"] and all(t["contact_frames"] == [] for t in calls["train"])
    assert calls["ckpt"][-1]["distill_contact_frames"] == 0 and calls["ckpt"][-1]["distill_contact_weight"] is None
    sr = res.report["short_range"]
    assert sr == {"zbl_switch_ev": 10.0, "zbl_radii": "covalent", "contacts": None, "contact_test_metrics": None}
    assert not (tmp_path / "plain" / "contact_frames.extxyz").exists()

    calls["train"].clear()
    res = A.auto_distill(output=tmp_path / "sr", contact_frames=6, contact_weight=0.05, contact_sites=2,
                         contact_ranges=["inter:O-O=2.2:2.6"], zbl_switch_ev=2.0, zbl_radii="H-H=1.1,O-H=0.8", **kw)
    rs = ((1, 1, 1.1), (1, 8, 0.8))
    assert all(c.z_c == 2.0 and c.rs_pair == rs for c in calls["cands"][-1])
    assert calls["built"][-1].z_c == 2.0 and calls["built"][-1].rs_pair == rs
    t = calls["train"][-1]
    assert len(t["contact_frames"]) == 6 and t["contact_weight"] == 0.05
    assert all(f.info["regime"] == "close" for f in t["contact_frames"])
    assert calls["ckpt"][-1] == {"distill_teacher": "t.model", "distill_contact_frames": 6,
                                 "distill_contact_weight": 0.05}
    sr = res.report["short_range"]
    assert sr["zbl_switch_ev"] == 2.0 and sr["zbl_radii"] == "H-H=1.1,H-O=0.8"
    assert sr["contacts"]["train"]["frames"] == 6 and sr["contacts"]["weight"] == 0.05
    oo = next(k for k in sr["contacts"]["train"]["kinds"] if k["name"] == "inter:O-O")
    assert (oo["lo"], oo["hi"]) == (2.2, 2.6)
    assert sr["contact_test_metrics"] == {"f_mev": 1.0, "e_mev": 0.1}
    from ase.io import read

    assert len(read(tmp_path / "sr" / "contact_frames.extxyz", ":")) == 6
    assert len(read(tmp_path / "sr" / "contact_test.extxyz", ":")) >= 1
    json.dumps(res.report, default=str)

    res = A.auto_distill(output=tmp_path / "data", zbl_radii="data", **kw)
    rs = calls["built"][-1].rs_pair
    assert [(a, b) for a, b, _ in rs] == [(1, 1), (1, 8), (8, 8)]
    assert all(c.rs_pair == rs and c.z_c == 10.0 for c in calls["cands"][-1])
    assert res.report["short_range"]["zbl_radii"] == A._radii_text(rs)


def test_auto_distill_refuses_bad_short_range_options(monkeypatch):
    _torch(monkeypatch)
    A = pytest.importorskip("loupgym.distill.auto")
    ok = dict(teacher="t", contact_frames=0, contact_weight=0.03, contact_sites=3, zbl_switch_ev=10.0)
    A._check_short_range_options(**ok)
    A._check_short_range_options(**{**ok, "teacher": None})          # no contact frames: no teacher needed
    for bad, msg in (({"contact_frames": 4, "teacher": None}, "teacher"), ({"contact_frames": -1}, "count"),
                     ({"contact_weight": 0.0}, "weight"), ({"contact_weight": float("nan")}, "weight"),
                     ({"contact_sites": 0}, "sites"), ({"zbl_switch_ev": 0.0}, "switch"),
                     ({"zbl_switch_ev": float("inf")}, "switch")):
        with pytest.raises(InputError, match=msg):
            A._check_short_range_options(**{**ok, **bad})
    frames = _waters(1)
    assert A._resolve_zbl_radii("covalent", frames, (1, 8)) is None
    assert A._resolve_zbl_radii("O-H=0.8", frames, (1, 8)) == ((1, 8, 0.8),)
    data = A._resolve_zbl_radii("data", frames, (1, 8))
    assert data == tuple((a, b, r) for (a, b), r in sorted(C.zbl_radii_from_data(frames, (1, 8)).items()))
    assert A._radii_text(data).count("=") == 3 and A._radii_text(None) == ""
